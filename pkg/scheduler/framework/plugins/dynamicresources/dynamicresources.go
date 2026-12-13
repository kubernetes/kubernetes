/*
Copyright 2022 The Kubernetes Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package dynamicresources

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"slices"
	"strings"
	"sync"
	"time"

	v1 "k8s.io/api/core/v1"
	resourceapi "k8s.io/api/resource/v1"
	schedulingapi "k8s.io/api/scheduling/v1beta1"
	apiequality "k8s.io/apimachinery/pkg/api/equality"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	apimeta "k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/diff"
	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/tools/cache"
	"k8s.io/client-go/util/retry"
	"k8s.io/component-helpers/nodedeclaredfeatures/features/draoptionalnodeoperations"
	"k8s.io/component-helpers/scheduling/corev1/nodeaffinity"
	draapi "k8s.io/dynamic-resource-allocation/api"
	"k8s.io/dynamic-resource-allocation/cel"
	"k8s.io/dynamic-resource-allocation/resourceclaim"
	"k8s.io/dynamic-resource-allocation/structured"
	"k8s.io/klog/v2"
	fwk "k8s.io/kube-scheduler/framework"
	"k8s.io/kubernetes/pkg/scheduler/apis/config"
	"k8s.io/kubernetes/pkg/scheduler/apis/config/validation"
	"k8s.io/kubernetes/pkg/scheduler/framework"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/feature"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/helper"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/names"
	schedmetrics "k8s.io/kubernetes/pkg/scheduler/metrics"
	schedutil "k8s.io/kubernetes/pkg/scheduler/util"
	"k8s.io/utils/ptr"
)

const (
	// Name is the name of the plugin used in Registry and configurations.
	Name = names.DynamicResources

	stateKey fwk.StateKey = Name
)

// The state is initialized in PreFilter phase. Because we save the pointer in
// fwk.CycleState, in the later phases we don't need to call Write method
// to update the value
type stateData struct {
	// A copy of all claims for the Pod (i.e. 1:1 match with
	// pod.Spec.ResourceClaims), initially with the status from the start
	// of the scheduling cycle. Each claim instance is read-only because it
	// might come from the informer cache. The instances get replaced when
	// the plugin itself successfully does an Update.
	//
	// When the DRAExtendedResource feature is enabled, the special ResourceClaim
	// which represents extended resource requests is also stored here.
	// The plugin code should treat this field as a black box and only
	// access it via its methods, in particular:
	// - The all method can be used to iterate over all claims, including
	//   the special one.
	// - The allUserClaims method excludes the special one.
	//
	// Empty if the Pod has no claims and no special claim for extended
	// resources backed by DRA, in which case the plugin has no work to do for
	// the Pod.
	claims claimStore

	// draExtendedResource stores data for extended resources backed by DRA.
	// It will remain empty when the DRAExtendedResource feature is disabled.
	draExtendedResource draExtendedResource

	// Allocator handles claims with structured parameters, which is all of them nowadays.
	allocator structured.Allocator

	// extraNodeAllocatableResources points to the state that all plugins share in CycleState
	// under framework.ExtraNodeAllocatableResourcesStateKey. This plugin owns the entries that
	// it records there.
	extraNodeAllocatableResources *framework.ExtraNodeAllocatableResourcesState

	// staleExtraNodeAllocatableResources is true if the pod status has extra node
	// allocatable resources in PreFilter. The pod is not bound yet, so a failed attempt left them,
	// and PreBind must patch the field: with the entries of this attempt, or by clearing it.
	staleExtraNodeAllocatableResources bool

	// preemption holds the cycle-wide DRA preemption state (KEP-5690),
	// including the PreFilter snapshot and cached Filter results. Nil unless
	// DRAPreemption is enabled and the pod has claims.
	preemption *preemptionData

	// preBindSucceeded records that PreBind succeeded when DRAPreemption is
	// enabled. When true, Unreserve leaves claims allocated because a failed
	// Bind call may still have bound the pod on the API server.
	preBindSucceeded bool

	// claimBeingAllocated records that PreFilter rejected the pod because
	// another pod is allocating one of its claims when DRAPreemption is
	// enabled. PostFilter uses it to skip DefaultPreemption.
	claimBeingAllocated bool

	// mutex must be locked while accessing any of the fields below.
	mutex sync.Mutex

	// The indices of all claims that:
	// - are allocated
	// - were not available on at least one node
	//
	// Set in parallel during Filter, so write access there must be
	// protected by the mutex. Used by PostFilter.
	unavailableClaims sets.Set[int]

	// informationsForClaim has one entry for each claim in claims.
	informationsForClaim []informationForClaim

	// nodeAllocations caches the result of Filter for the nodes, its key is node name.
	nodeAllocations map[string]nodeAllocation

	// claimHasNodeAllocatableMappedDevice stores whether a claim's allocation is mapped.
	// A claim is mapped if it is allocated a device that models a node-allocatable
	// resource (like cpu, memory) via the NodeAllocatableResources.Mapping field in the
	// Device spec inside the ResourceSlice.
	// This map is used in the Filter phase to prevent sharing these mapped claims across pods.
	// Populated in PreFilter and read in Filter.
	claimHasNodeAllocatableMappedDevice map[types.UID]bool

	// nodeAllocatableSlices has the ResourceSlices with devices that have node allocatable resources, keyed by pool name.
	// The driver picks the pool name, usually the node name for node-local devices, so pools of different drivers
	// can share a name. Populated in PreFilter and read in Filter.
	nodeAllocatableSlices map[string][]*draapi.ResourceSlice
}

// Clone returns d without copying, so all CycleState clones share one
// stateData. Mutable per-clone state lives in a separate CycleState entry,
// preemptionSimulationState in preemption.go.
func (d *stateData) Clone() fwk.StateData {
	return d
}

// This state is persisted in the PodGroup CycleState. Because we save the
// pointer in fwk.CycleState, in the later phases we don't need to call Write
// method to update the value.
type podGroupStateData struct {
	// pendingAllocations stores the UIDs of ResourceClaims that are currently
	// pending for *this* PodGroup scheduling cycle, mapped to the set of Pod UIDs of
	// the pods sharing the pending allocation. The DRAManager continues to
	// track inter-cycle sharing of pending allocations, including the
	// allocations themselves and how many Pods are sharing them.
	//
	// It does not need to be protected by a lock because a PodGroup's
	// CycleState is only available during synchronous scheduling phases and is
	// cleared before asynchronous phases begin.
	pendingAllocations map[types.UID]sets.Set[types.UID]

	// podsStateData stores the stateData of each pod in the PodGroup.
	podsStateData map[types.NamespacedName]*stateData
}

func (d *podGroupStateData) Clone() fwk.StateData {
	return d
}

// A leaf's CycleState ends before the next leaf is evaluated. The root
// cycle tracks both pending allocations shared by sibling gangs and the
// allocated claims that PostFilter may have to release after a failed bind.
type compositeClaimKey struct {
	consumer resourceapi.ResourceClaimConsumerReference
	claimUID types.UID
}

type compositeClaim struct {
	claim *resourceapi.ResourceClaim
	pods  sets.Set[types.UID]
}

type compositeClaims map[compositeClaimKey]compositeClaim

func (c compositeClaims) Clone() fwk.StateData { return c }

const compositeClaimsKey = stateKey + "/composite"

func getCompositeClaims(root fwk.PodGroupCycleState) (compositeClaims, error) {
	data, err := root.Read(compositeClaimsKey)
	if errors.Is(err, fwk.ErrNotFound) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	return data.(compositeClaims), nil
}

func (d *podGroupStateData) shareClaim(group fwk.PodGroupCycleState, consumer resourceapi.ResourceClaimConsumerReference, claim *resourceapi.ResourceClaim) error {
	for group.GetParentPlacementCycleState() != nil {
		group = group.GetParentPlacementCycleState().GetPodGroupCycleState()
	}
	shared, err := getCompositeClaims(group)
	if err != nil {
		return err
	}
	if shared == nil {
		shared = make(compositeClaims)
		group.Write(compositeClaimsKey, shared)
	}
	key := compositeClaimKey{consumer, claim.UID}
	entry, found := shared[key]
	if !found {
		entry = compositeClaim{claim: claim, pods: sets.New[types.UID]()}
		shared[key] = entry
	}
	d.pendingAllocations[claim.UID] = entry.pods
	return nil
}

type informationForClaim struct {
	// Node selector based on the claim status if allocated.
	availableOnNodes *nodeaffinity.NodeSelector

	// Set by Reserve, published by PreBind, empty if nothing had to be allocated.
	// May be set by PreFilter if this allocation was made by a previous Pod's
	// Reserve but not yet published in PreBind.
	allocation *resourceapi.AllocationResult
}

// nodeAllocation holds the allocation results and extended resource claim per node.
type nodeAllocation struct {
	// allocationResults has the allocation results, matching the order of
	// claims which had to be allocated.
	allocationResults []resourceapi.AllocationResult
	// extendedResourceClaim has the special claim for extended resource backed by DRA
	// created during Filter for the nodes.
	extendedResourceClaim *resourceapi.ResourceClaim
	// containerResourceRequestMappings has the container, extended resource, and device request mappings
	// calculated at the Filter phase, and used at the PreBind phase.
	containerResourceRequestMappings []v1.ContainerExtendedResourceRequest
}

// DynamicResources is a plugin that ensures that ResourceClaims are allocated.
type DynamicResources struct {
	fts            feature.Features
	filterTimeout  time.Duration
	bindingTimeout time.Duration
	fh             fwk.Handle
	clientset      kubernetes.Interface
	celCache       *cel.Cache
	draManager     fwk.SharedDRAManager
	podIndexer     cache.Indexer
	// preemptionTracker is nil when DRAPreemption is disabled or draManager is
	// not a DefaultDRAManager.
	preemptionTracker *preemptionTracker
}

const (
	// podResourceClaimIndex is the name of the index function which indexes pods by
	// the ResourceClaims that they reference. The key for looking up pods is "<namespace>/<name>".
	podResourceClaimIndex = "schedulerPodResourceClaim"
)

var (
	ErrDeviceBindingTimeout = errors.New("device binding timeout")
	ErrDeviceBindingFailed  = errors.New("device binding failed")
)

// New initializes a new plugin and returns it.
func New(ctx context.Context, plArgs runtime.Object, fh fwk.Handle, fts feature.Features) (fwk.Plugin, error) {
	args, ok := plArgs.(*config.DynamicResourcesArgs)
	if !ok {
		return nil, fmt.Errorf("got args of type %T, want *DynamicResourcesArgs", plArgs)
	}
	if err := validation.ValidateDynamicResourcesArgs(nil, args, fts); err != nil {
		return nil, err
	}

	pl := &DynamicResources{
		fts:           fts,
		filterTimeout: ptr.Deref(args.FilterTimeout, metav1.Duration{}).Duration,
		bindingTimeout: ptr.Deref(
			args.BindingTimeout,
			metav1.Duration{Duration: config.DynamicResourcesBindingTimeoutDefault},
		).Duration,
		fh:        fh,
		clientset: fh.ClientSet(),
		// This is a LRU cache for compiled CEL expressions. The most
		// recent 10 of them get reused across different scheduling
		// cycles.
		celCache: cel.NewCache(10, cel.Features{
			EnableConsumableCapacity: fts.EnableDRAConsumableCapacity,
			EnableListTypeAttributes: fts.EnableDRAListTypeAttributes,
		}),
		draManager: fh.SharedDRAManager(),
	}

	if fts.EnableSchedulerPreQueueingHints {
		// Set up pod indexer for PreQueueingHint to look up pods by claim.
		// Profiles share the pod informer, so they also share one index:
		// AddIndexers fails for the later profiles because it already exists.
		podInformer := fh.SharedInformerFactory().Core().V1().Pods().Informer()
		if err := podInformer.AddIndexers(cache.Indexers{podResourceClaimIndex: podResourceClaimIndexFunc}); err != nil {
			if _, exists := podInformer.GetIndexer().GetIndexers()[podResourceClaimIndex]; !exists {
				return nil, fmt.Errorf("failed to add pod resource claim indexer: %w", err)
			}
		}
		pl.podIndexer = podInformer.GetIndexer()
	}
	if fts.EnableDRAPreemption {
		// Shared across all scheduler profiles via DefaultDRAManager.
		if manager, ok := pl.draManager.(*DefaultDRAManager); ok {
			pl.preemptionTracker = manager.preemptionTracker
		}
	}

	return pl, nil
}

var _ fwk.PreEnqueuePlugin = &DynamicResources{}
var _ fwk.PreFilterPlugin = &DynamicResources{}
var _ fwk.FilterPlugin = &DynamicResources{}
var _ fwk.PostFilterPlugin = &DynamicResources{}
var _ fwk.PodGroupPostFilterPlugin = &DynamicResources{}
var _ fwk.ScorePlugin = &DynamicResources{}
var _ fwk.ReservePlugin = &DynamicResources{}
var _ fwk.EnqueueExtensions = &DynamicResources{}
var _ fwk.PreBindPlugin = &DynamicResources{}
var _ fwk.SignPlugin = &DynamicResources{}

// Name returns name of the plugin. It is used in logs, etc.
func (pl *DynamicResources) Name() string {
	return Name
}

// Because it isn't simple to determine if DRA claims are single host or more complex,
// we exclude any pod with a DRA claim from signatures. We should improve this.
// See https://github.com/kubernetes/kubernetes/issues/134986
func (pl *DynamicResources) SignPod(ctx context.Context, pod *v1.Pod) ([]fwk.SignFragment, *fwk.Status) {
	if len(pod.Spec.ResourceClaims) > 0 {
		return nil, fwk.NewStatus(fwk.Unschedulable, "pods with dra resource claims are not signable")
	}
	return nil, nil
}

// EventsToRegister returns the possible events that may make a Pod
// failed by this plugin schedulable.
func (pl *DynamicResources) EventsToRegister(_ context.Context) ([]fwk.ClusterEventWithHint, error) {
	// preQueueingHint needs the pod index, which only exists with SchedulerPreQueueingHints.
	var claimPreQueueingHint fwk.PreQueueingHintFn
	if pl.fts.EnableSchedulerPreQueueingHints {
		claimPreQueueingHint = pl.preQueueingHint
	}
	events := []fwk.ClusterEventWithHint{
		// A resource might depend on node labels for topology filtering.
		// A new or updated node may make pods schedulable.
		{Event: fwk.ClusterEvent{Resource: fwk.Node, ActionType: fwk.Add | fwk.UpdateNodeLabel | fwk.UpdateNodeAllocatable}},
		// Allocation is tracked in ResourceClaims, so any changes may make the pods schedulable.
		{Event: fwk.ClusterEvent{Resource: fwk.ResourceClaim, ActionType: fwk.Add | fwk.Update | fwk.Delete}, QueueingHintFn: pl.isSchedulableAfterClaimChange, PreQueueingHintFn: claimPreQueueingHint},
		// Adding the ResourceClaim name to the pod status makes pods waiting for their ResourceClaim schedulable.
		{Event: fwk.ClusterEvent{Resource: fwk.TargetPod, ActionType: fwk.UpdatePodGeneratedResourceClaim}, QueueingHintFn: pl.isSchedulableAfterTargetPodUpdate},
		// A pod might be waiting for a class to get created or modified.
		{Event: fwk.ClusterEvent{Resource: fwk.DeviceClass, ActionType: fwk.Add | fwk.Update}},
		// Adding or updating a ResourceSlice might make a pod schedulable because new resources became available.
		{Event: fwk.ClusterEvent{Resource: fwk.ResourceSlice, ActionType: fwk.Add | fwk.Update}},
	}
	if pl.fts.EnableDRANodeAllocatableResources {
		// TODO(pravk03): Pods rejected because their node allocatable resources do not fit are not
		// requeued on assigned pod delete or scale down, because doing that would wake up all the pods
		// waiting for DRA devices, which could affect performance.
		// See https://github.com/kubernetes/kubernetes/issues/144130.
		events = append(events,
			fwk.ClusterEventWithHint{Event: fwk.ClusterEvent{Resource: fwk.TargetPod, ActionType: fwk.UpdatePodScaleDown}})
	}
	if pl.fts.EnableDRAOptionalNodeOperations {
		// Devices with SkipNodeOperations require nodes to declare DRAOptionalNodeOperations,
		// which happens after a kubelet upgrade or enabling the feature gate on the kubelet.
		events = append(events, fwk.ClusterEventWithHint{
			Event:          fwk.ClusterEvent{Resource: fwk.Node, ActionType: fwk.UpdateNodeDeclaredFeature},
			QueueingHintFn: pl.isSchedulableAfterNodeDeclaredFeaturesChange,
		})
	}
	if pl.fts.EnableDRAPreemption {
		// Wake nominated preemptors on victim deletion and pods waiting on
		// forgotten assumed pods; see isSchedulableAfterAssignedPodDeleted.
		events = append(events, fwk.ClusterEventWithHint{Event: fwk.ClusterEvent{Resource: fwk.AssignedPod, ActionType: fwk.Delete}, QueueingHintFn: pl.isSchedulableAfterAssignedPodDeleted})
	}

	return events, nil
}

// isSchedulableAfterNodeDeclaredFeaturesChange requeues pods only when a node
// starts declaring DRAOptionalNodeOperations; other feature changes or removals
// cannot unblock a pod rejected by DynamicResources.
func (pl *DynamicResources) isSchedulableAfterNodeDeclaredFeaturesChange(logger klog.Logger, pod *v1.Pod, oldObj, newObj interface{}) (fwk.QueueingHint, error) {
	originalNode, modifiedNode, err := schedutil.As[*v1.Node](oldObj, newObj)
	if err != nil {
		// Shouldn't happen.
		return fwk.Queue, fmt.Errorf("unexpected object in isSchedulableAfterNodeDeclaredFeaturesChange: %w", err)
	}

	declares := func(node *v1.Node) bool {
		return node != nil && slices.Contains(node.Status.DeclaredFeatures, draoptionalnodeoperations.DRAOptionalNodeOperationsFeatureGate)
	}
	if declares(originalNode) || !declares(modifiedNode) {
		logger.V(6).Info("node did not start declaring DRAOptionalNodeOperations", "pod", klog.KObj(pod), "node", klog.KObj(modifiedNode))
		return fwk.QueueSkip, nil
	}

	logger.V(5).Info("node started declaring DRAOptionalNodeOperations, pod might be schedulable now", "pod", klog.KObj(pod), "node", klog.KObj(modifiedNode))
	return fwk.Queue, nil
}

// PreEnqueue checks if there are known reasons why a pod currently cannot be
// scheduled. When this fails, one of the registered events can trigger another
// attempt.
func (pl *DynamicResources) PreEnqueue(ctx context.Context, pod *v1.Pod) (status *fwk.Status) {
	if err := pl.foreachPodResourceClaim(pod, nil); err != nil {
		return statusUnschedulableAndUnresolvable(klog.FromContext(ctx), err.Error())
	}
	return nil
}

// podResourceClaimIndexFunc is an index function that returns ResourceClaim keys
// (namespace/name) for any ResourceClaim referenced by a pod.
// Extended resource claims in pod.Status.ExtendedResourceClaimStatus are
// intentionally not indexed because the scheduler creates them during PreBind
// and never waits for their creation.
func podResourceClaimIndexFunc(obj interface{}) ([]string, error) {
	pod, ok := obj.(*v1.Pod)
	if !ok || len(pod.Spec.ResourceClaims) == 0 {
		// An index function that returns an error panics the informer, so we
		// tolerate an unexpected object type by indexing it under no keys.
		//
		// Return early without allocating the slice when there are no
		// resource claims.
		return nil, nil
	}
	keys := make([]string, 0, len(pod.Spec.ResourceClaims))
	for _, podClaim := range pod.Spec.ResourceClaims {
		claimName, _, err := resourceclaim.Name(pod, &podClaim)
		if err != nil || claimName == nil {
			continue
		}
		// Duplicates are fine for the indexer.
		keys = append(keys, pod.Namespace+"/"+*claimName)
	}
	return keys, nil
}

// preQueueingHint returns the pods affected by a ResourceClaim event.
func (pl *DynamicResources) preQueueingHint(logger klog.Logger, oldObj, newObj interface{}) (fwk.PreQueueingHintResult, error) {
	if oldObj != nil && newObj != nil {
		if oldClaim, ok := oldObj.(*resourceapi.ResourceClaim); ok {
			if newClaim, ok := newObj.(*resourceapi.ResourceClaim); ok {
				// Deallocation frees resources that may make other pods schedulable.
				if oldClaim.Status.Allocation != nil && newClaim.Status.Allocation == nil {
					return fwk.PreQueueingHintResult{AllPods: true}, nil
				}
			}
		}
	}

	// Deletion of an allocated claim frees resources that may make other pods schedulable.
	if newObj == nil && oldObj != nil {
		if oldClaim, ok := oldObj.(*resourceapi.ResourceClaim); ok {
			if oldClaim.Status.Allocation != nil {
				return fwk.PreQueueingHintResult{AllPods: true}, nil
			}
		}
	}

	obj := newObj
	if obj == nil {
		obj = oldObj
	}
	claim, ok := obj.(*resourceapi.ResourceClaim)
	if !ok {
		// Unexpected object type: we can't identify the affected pods, so
		// conservatively evaluate all of them rather than returning an error.
		return fwk.PreQueueingHintResult{AllPods: true}, nil
	}
	objs, err := pl.podIndexer.ByIndex(podResourceClaimIndex, claim.Namespace+"/"+claim.Name)
	if err != nil {
		return fwk.PreQueueingHintResult{}, fmt.Errorf("failed to look up pods by claim %s/%s: %w", claim.Namespace, claim.Name, err)
	}
	pods := make([]types.NamespacedName, 0, len(objs))
	for _, obj := range objs {
		// The indexer only ever stores *v1.Pod, so the cast always succeeds;
		// the check is defensive.
		if pod, ok := obj.(*v1.Pod); ok {
			pods = append(pods, types.NamespacedName{Name: pod.Name, Namespace: pod.Namespace})
		}
	}
	return fwk.PreQueueingHintResult{Pods: pods}, nil
}

// isSchedulableAfterClaimChange is invoked for add and update claim events reported by
// an informer. It checks whether that change made a previously unschedulable
// pod schedulable. It errs on the side of letting a pod scheduling attempt
// happen.
func (pl *DynamicResources) isSchedulableAfterClaimChange(logger klog.Logger, pod *v1.Pod, oldObj, newObj interface{}) (fwk.QueueingHint, error) {
	if newObj == nil {
		if _, ok := (oldObj).(cache.DeletedFinalStateUnknown); ok {
			// Normally we should have seen an update event where the allocation got removed.
			// In that case, the deleted object will have no allocation and we could skip queuing. However,
			// here we are told that the final state of the deleted ResourceClaim is unknown, so
			// the content of the ResourceClaim is unknown. It might not even be available at all.
			// We could have missed the updates which add and remove the allocation, so play it safe
			// and check pending pods.
			logger.V(6).Info("claim with structured parameters got deleted, final state unknown")
			return fwk.Queue, nil
		}
	}

	originalClaim, modifiedClaim, err := schedutil.As[*resourceapi.ResourceClaim](oldObj, newObj)
	if err != nil {
		// Shouldn't happen.
		return fwk.Queue, fmt.Errorf("unexpected object in isSchedulableAfterClaimChange: %w", err)
	}

	if modifiedClaim == nil {
		// ResourceClaim deleted, final state is known (checked above)
		// In this case we expect the allocation to be nil, but checking is cheap,
		// so let's make sure.
		//
		// Note that this relies on not missing the "allocation removed" update event.
		// With normal informers, that could be missed because "allocation added"
		// and "allocation removed" could be joined into a single update event
		// which then looks like an unrelated change (allocation nil before and after).
		// But we use an assume cache and should be the only entity which adds
		// the allocation, so we are guaranteed to not miss the "allocation added"
		// event and thus will also see the "allocation removed".
		if originalClaim.Status.Allocation == nil {
			logger.V(6).Info("claim with structured parameters got deleted, had no allocation")
			return fwk.QueueSkip, nil
		}
		// This is unusual and should not happen in practice.
		logger.V(6).Info("claim with structured parameters got deleted, had an allocation")
		return fwk.Queue, nil
	}

	usesClaim := false
	if err := pl.foreachPodResourceClaim(pod, func(_ string, claim *resourceapi.ResourceClaim) {
		if claim.UID == modifiedClaim.UID {
			usesClaim = true
		}
	}); err != nil {
		// This is not an unexpected error: we know that
		// foreachPodResourceClaim only returns errors for "not
		// schedulable".
		if loggerV := logger.V(6); loggerV.Enabled() {
			owner := metav1.GetControllerOf(modifiedClaim)
			loggerV.Info("pod is not schedulable after resource claim change", "pod", klog.KObj(pod), "claim", klog.KObj(modifiedClaim), "claimOwner", owner, "reason", err.Error())
		}
		return fwk.QueueSkip, nil
	}

	if originalClaim != nil &&
		originalClaim.Status.Allocation != nil &&
		modifiedClaim.Status.Allocation == nil {
		// A claim with structured parameters was deallocated. This might have made
		// resources available for other pods.
		logger.V(6).Info("claim with structured parameters got deallocated", "pod", klog.KObj(pod), "claim", klog.KObj(modifiedClaim))
		return fwk.Queue, nil
	}

	if !usesClaim {
		// This was not the claim the pod was waiting for.
		logger.V(6).Info("unrelated claim got modified", "pod", klog.KObj(pod), "claim", klog.KObj(modifiedClaim))
		return fwk.QueueSkip, nil
	}

	if originalClaim == nil {
		logger.V(5).Info("claim for pod got created", "pod", klog.KObj(pod), "claim", klog.KObj(modifiedClaim))
		return fwk.Queue, nil
	}

	// Modifications may or may not be relevant. If the entire
	// status is as before, then something else must have changed
	// and we don't care. What happens in practice is that the
	// resource driver adds the finalizer.
	if apiequality.Semantic.DeepEqual(&originalClaim.Status, &modifiedClaim.Status) {
		if loggerV := logger.V(7); loggerV.Enabled() {
			// Log more information.
			loggerV.Info("claim for pod got modified where the pod doesn't care", "pod", klog.KObj(pod), "claim", klog.KObj(modifiedClaim), "diff", diff.Diff(originalClaim, modifiedClaim))
		} else {
			logger.V(6).Info("claim for pod got modified where the pod doesn't care", "pod", klog.KObj(pod), "claim", klog.KObj(modifiedClaim))
		}
		return fwk.QueueSkip, nil
	}

	logger.V(5).Info("status of claim for pod got updated", "pod", klog.KObj(pod), "claim", klog.KObj(modifiedClaim))
	return fwk.Queue, nil
}

// isSchedulableAfterTargetPodUpdate is invoked for update pod events reported by
// an informer. It checks whether that change adds the ResourceClaim(s) that the
// pod has been waiting for.
func (pl *DynamicResources) isSchedulableAfterTargetPodUpdate(logger klog.Logger, pod *v1.Pod, oldObj, newObj interface{}) (fwk.QueueingHint, error) {
	_, modifiedPod, err := schedutil.As[*v1.Pod](nil, newObj)
	if err != nil {
		// Shouldn't happen.
		return fwk.Queue, fmt.Errorf("unexpected object in isSchedulableAfterTargetPodUpdate: %w", err)
	}

	if err := pl.foreachPodResourceClaim(modifiedPod, nil); err != nil {
		// This is not an unexpected error: we know that
		// foreachPodResourceClaim only returns errors for "not
		// schedulable".
		logger.V(6).Info("pod is not schedulable after being updated", "pod", klog.KObj(pod))
		return fwk.QueueSkip, nil
	}

	logger.V(5).Info("pod got updated and is schedulable", "pod", klog.KObj(pod))
	return fwk.Queue, nil
}

// Resolve each claim and its consumer together. A template with a name-only
// status is skipped, so a claim's index in the store can differ from its
// index in pod.Spec.ResourceClaims.
func (pl *DynamicResources) podResourceClaims(pod *v1.Pod) ([]*resourceapi.ResourceClaim, []resourceapi.ResourceClaimConsumerReference, error) {
	if len(pod.Spec.ResourceClaims) == 0 {
		return nil, nil, nil
	}
	if !pl.fts.EnableDRAWorkloadResourceClaims {
		for _, status := range pod.Status.ResourceClaimStatuses {
			if status.CompositePodGroupUID != nil {
				return nil, nil, fmt.Errorf("Pod %s/%s has a CompositePodGroup claim %q but DRAWorkloadResourceClaims is disabled", pod.Namespace, pod.Name, status.Name)
			}
		}
	}
	podGroup, err := pl.getPodGroupSnapshot(pod)
	if err != nil {
		return nil, nil, err
	}

	claims := make([]*resourceapi.ResourceClaim, 0, len(pod.Spec.ResourceClaims))
	var bindings []resourceapi.ResourceClaimConsumerReference
	for i := range pod.Spec.ResourceClaims {
		ref := &pod.Spec.ResourceClaims[i]
		claim, err := pl.podResourceClaim(pod, ref)
		if err != nil {
			return nil, nil, err
		}
		if claim != nil {
			claims = append(claims, claim)
		}
		if podGroup == nil {
			// claimStore defaults to a Pod reservation.
			continue
		}
		// A skipped template also needs to agree with the group snapshot.
		consumer, update, err := resourceclaim.ResolveBinding(pod, podGroup, ref, pl.getCompositeSnapshot)
		if err != nil {
			return nil, nil, err
		}
		if !pl.fts.EnableDRAWorkloadResourceClaims && resourceclaim.IsCompositeConsumer(consumer) {
			return nil, nil, fmt.Errorf("Pod %s/%s inherits claim %q but DRAWorkloadResourceClaims is disabled", pod.Namespace, pod.Name, ref.Name)
		}
		if update != nil {
			return nil, nil, fmt.Errorf("waiting for Pod %s/%s to reference claim %q of CompositePodGroup %q", pod.Namespace, pod.Name, ref.Name, consumer.Name)
		}
		if claim == nil || !pl.fts.EnableDRAWorkloadResourceClaims {
			continue
		}
		if bindings == nil {
			bindings = make([]resourceapi.ResourceClaimConsumerReference, 0, len(pod.Spec.ResourceClaims)-i)
		}
		bindings = append(bindings, consumer)
	}
	return claims, bindings, nil
}

// foreachPodResourceClaim checks that each ResourceClaim for the pod exists.
// It calls an optional handler for those claims that it finds.
func (pl *DynamicResources) foreachPodResourceClaim(pod *v1.Pod, cb func(podResourceName string, claim *resourceapi.ResourceClaim)) error {
	for i := range pod.Spec.ResourceClaims {
		ref := &pod.Spec.ResourceClaims[i]
		claim, err := pl.podResourceClaim(pod, ref)
		if err != nil {
			return err
		}
		if claim != nil && cb != nil {
			cb(ref.Name, claim)
		}
	}
	return nil
}

// podResourceClaim returns a read-only cache entry or nil for a skipped template.
func (pl *DynamicResources) podResourceClaim(pod *v1.Pod, ref *v1.PodResourceClaim) (*resourceapi.ResourceClaim, error) {
	name, mustCheckOwner, err := resourceclaim.Name(pod, ref)
	if err != nil || name == nil {
		return nil, err
	}
	claim, err := pl.draManager.ResourceClaims().Get(pod.Namespace, *name)
	if err != nil {
		return nil, err
	}
	if claim.DeletionTimestamp != nil {
		return nil, fmt.Errorf("resourceclaim %q is being deleted", claim.Name)
	}
	if mustCheckOwner {
		if err := resourceclaim.IsForPod(pod, claim, pl.fts.EnableDRAWorkloadResourceClaims); err != nil {
			return nil, err
		}
	}
	return claim, nil
}

// PreFilter invoked at the prefilter extension point to check if pod has all
// immediate claims bound. UnschedulableAndUnresolvable is returned if
// the pod cannot be scheduled at the moment on any node.
func (pl *DynamicResources) PreFilter(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodes []fwk.NodeInfo) (*fwk.PreFilterResult, *fwk.Status) {
	logger := klog.FromContext(ctx)

	// If the pod does not reference any claim, we don't need to do
	// anything for it. We just initialize an empty state to record that
	// observation for the other functions. This gets updated below
	// if we get that far.
	s := &stateData{
		nodeAllocations: make(map[string]nodeAllocation),
	}
	state.Write(stateKey, s)

	podGroupState, err := getOrCreatePodGroupStateData(state)
	if err != nil {
		return nil, statusError(logger, err)
	}
	// If podGroupState exists add pod's state to it, so it can be use in PodGroupPostFilter.
	if podGroupState != nil {
		if podGroupState.podsStateData == nil {
			podGroupState.podsStateData = make(map[types.NamespacedName]*stateData)
		}
		podGroupState.podsStateData[types.NamespacedName{Namespace: pod.Namespace, Name: pod.Name}] = s
	}

	userClaims, claimBindings, err := pl.podResourceClaims(pod)
	if err != nil {
		return nil, statusUnschedulableAndUnresolvable(logger, err.Error())
	}
	logger.V(5).Info("pod resource claims", "pod", klog.KObj(pod), "resourceclaims", klog.KObjSlice(userClaims))
	extendedResourceClaim, status := pl.preFilterExtendedResources(pod, logger, s)
	if status != nil {
		return nil, status
	}
	claims := newClaimStore(userClaims, extendedResourceClaim, claimBindings)

	// Set before the Skip below, because a pod without claims in this attempt still needs PreBind
	// to clear stale entries.
	if pl.fts.EnableDRANodeAllocatableResources {
		s.extraNodeAllocatableResources = framework.GetOrCreateExtraNodeAllocatableResourcesState(state)
		// Ideally, the pod status has no entries in PreFilter. But an earlier attempt may have written
		// them in PreBind and then failed. Such entries are marked as stale and cleared in PreBind(),
		// or in PostFilter() if the pod is unschedulable. The entries of a bound pod are not stale.
		s.staleExtraNodeAllocatableResources = (pod.Spec.NodeName == "" && len(pod.Status.ExtraNodeAllocatableResources) > 0)
	}

	// This check covers user and extended ResourceClaim.
	if claims.empty() {
		return nil, fwk.NewStatus(fwk.Skip)
	}

	// Counts all claims which the scheduler needs to allocate itself.
	numClaimsToAllocate := 0
	s.informationsForClaim = make([]informationForClaim, claims.len())
	for index, claim := range claims.all() {
		if claim.Status.Allocation != nil &&
			!resourceclaim.CanBeReserved(claim) &&
			!resourceclaim.IsReservedForPod(pod, claim, pl.fts.EnableDRAWorkloadResourceClaims) {
			// Resource is in use. The pod has to wait.
			return nil, statusUnschedulableAndUnresolvable(logger, "resourceclaim in use", "pod", klog.KObj(pod), "resourceclaim", klog.KObj(claim))
		}

		if binding := claims.getBinding(index, pod); podGroupState != nil && resourceclaim.IsCompositeConsumer(binding) {
			if err := podGroupState.shareClaim(state.GetPodGroupCycleState(), binding, claim); err != nil {
				return nil, statusError(logger, err)
			}
		}

		if claim.Status.Allocation != nil {
			nodeSelector, err := nodeSelectorFromAllocation(claim.Status.Allocation)
			if err != nil {
				return nil, statusError(logger, err)
			}
			s.informationsForClaim[index].availableOnNodes = nodeSelector
		} else {
			numClaimsToAllocate++

			// Gang scheduling works by waiting for all Pods in a gang to
			// succeed through the Reserve phase, then binding all of the Pods.
			// Since a claim's allocation is not recorded in [stateData.claims]
			// until PreBind, we look for a pending allocation made in Reserve
			// here to avoid blocking this Pod on waiting for the allocation to
			// complete.
			//
			// Claims with pending allocations are considered "unallocated" in
			// that the claim's Status.Allocation needs to be populated. Claims
			// with pending allocations are not input to the allocator, though
			// we numClaimsToAllocate increment to create an allocator anyway to
			// signal that some claims need their status updated in PreBind.
			if podGroupState != nil && len(podGroupState.pendingAllocations[claim.UID]) > 0 {
				if pendingAllocation := pl.draManager.ResourceClaims().GetPendingAllocation(claim.UID); pendingAllocation != nil {
					s.informationsForClaim[index].allocation = pendingAllocation
					nodeSelector, err := nodeSelectorFromAllocation(pendingAllocation)
					if err != nil {
						return nil, statusError(logger, err)
					}
					s.informationsForClaim[index].availableOnNodes = nodeSelector
					logger.V(5).Info("reusing pending allocation", "pod", klog.KObj(pod), "resourceclaim", klog.KObj(claim), "uid", claim.UID, "allocation", klog.Format(pendingAllocation))
					continue
				}
			}

			// Allocation in flight? Better wait for that
			// to finish, see inFlightAllocations
			// documentation for details.
			if pl.draManager.ResourceClaims().GetPendingAllocation(claim.UID) != nil {
				if pl.fts.EnableDRAPreemption {
					s.claimBeingAllocated = true
				}
				return nil, statusUnschedulableAndUnresolvable(logger, fmt.Sprintf("resource claim %s is in the process of being allocated", klog.KObj(claim)))
			}

			// Continue without validating the special claim for extended resource backed by DRA.
			// For the claim template, it is not allocated yet at this point, and it does not have a spec.
			// For the claim from prior scheduling cycle, leave it to Filter Phase to validate.
			if claim == extendedResourceClaim {
				continue
			}

			// Check all requests and device classes. If a class
			// does not exist, scheduling cannot proceed, no matter
			// how the claim is being allocated.
			//
			// When using a control plane controller, a class might
			// have a node filter. This is useful for trimming the
			// initial set of potential nodes before we ask the
			// driver(s) for information about the specific pod.
			for _, request := range claim.Spec.Devices.Requests {
				// The requirements differ depending on whether the request has a list of
				// alternative subrequests defined in the firstAvailable field.
				switch {
				case request.Exactly != nil:
					if status := pl.validateDeviceClass(logger, request.Exactly.DeviceClassName, request.Name); status != nil {
						return nil, status
					}
				case len(request.FirstAvailable) > 0:
					if !pl.fts.EnableDRAPrioritizedList {
						return nil, statusUnschedulableAndUnresolvable(logger, fmt.Sprintf("resource claim %s, request %s: has subrequests, but the DRAPrioritizedList feature is disabled", klog.KObj(claim), request.Name))
					}
					for _, subRequest := range request.FirstAvailable {
						qualRequestName := strings.Join([]string{request.Name, subRequest.Name}, "/")
						if status := pl.validateDeviceClass(logger, subRequest.DeviceClassName, qualRequestName); status != nil {
							return nil, status
						}
					}
				default:
					return nil, statusUnschedulableAndUnresolvable(logger, fmt.Sprintf("resource claim %s, request %s: unknown request type", klog.KObj(claim), request.Name))
				}
			}
		}
	}

	var resourceSlices []*draapi.ResourceSlice
	// Pre-compute whether each claim has a node-allocatable mapped device.
	// This is stored in CycleState and used during the Filter phase to determine
	// whether a pod is sharing a direct mapped claim from another pod.
	if pl.fts.EnableDRANodeAllocatableResources {
		var err error
		if resourceSlices, err = pl.draManager.ResourceSlices().ListWithDeviceTaintRules(); err != nil {
			return nil, statusError(logger, err)
		}
		// TODO(pravk03): This scans all ResourceSlices for every pod with claims. Keep the index up to date from
		// ResourceSlice events instead.
		s.nodeAllocatableSlices = nodeAllocatableSlicesByPool(resourceSlices)
		s.claimHasNodeAllocatableMappedDevice = make(map[types.UID]bool)
		for index, claim := range claims.all() {
			allocation := claim.Status.Allocation
			if allocation == nil {
				// If the claim is not yet committed to the API server (no claim.Status.Allocation),
				// we must check if there is a pending allocation from a previous pod in this
				// scheduling cycle.
				allocation = s.informationsForClaim[index].allocation
			}
			if allocation != nil {
				s.claimHasNodeAllocatableMappedDevice[claim.UID] = allocationHasNodeAllocatableMapping(allocation, s.nodeAllocatableSlices)
			}
		}
	}

	var allocatedState *structured.AllocatedState
	if numClaimsToAllocate > 0 {
		if loggerV := logger.V(5); loggerV.Enabled() {
			claimsToAllocate := make([]*resourceapi.ResourceClaim, 0, claims.len())
			for _, claim := range claims.toAllocate() {
				claimsToAllocate = append(claimsToAllocate, claim)
			}
			loggerV.Info("Preparing allocation with structured parameters", "pod", klog.KObj(pod), "resourceclaims", klog.KObjSlice(claimsToAllocate))
		}

		// Doing this over and over again for each pod could be avoided
		// by setting the allocator up once and then keeping it up-to-date
		// as changes are observed.
		//
		// But that would cause problems for using the plugin in the
		// Cluster Autoscaler. If this step here turns out to be
		// expensive, we may have to maintain and update state more
		// persistently.
		//
		// Claims (and thus their devices) are treated as "allocated" if they are in the assume cache
		// or currently their allocation is in-flight. This does not change
		// during filtering, so we can determine that once.
		//
		// This might have to be retried in the unlikely case that some concurrent modification made
		// the result invalid.
		err = wait.PollUntilContextTimeout(ctx, time.Microsecond, 5*time.Second, true /* immediate */, func(context.Context) (bool, error) {
			if pl.fts.EnableDRAConsumableCapacity {
				allocatedState, err = pl.draManager.ResourceClaims().GatherAllocatedState()
				if err != nil {
					if errors.Is(err, errClaimTrackerConcurrentModification) {
						logger.V(6).Info("Conflicting modification during GatherAllocatedState, trying again")
						return false, nil
					}
					return false, err
				}
				if allocatedState == nil {
					return false, errors.New("nil allocated state")
				}
				// Done.
				return true, nil
			} else {
				allocatedDevices, err := pl.draManager.ResourceClaims().ListAllAllocatedDevices()
				if err != nil {
					if errors.Is(err, errClaimTrackerConcurrentModification) {
						logger.V(6).Info("Conflicting modification during ListAllAllocatedDevices, trying again")
						return false, nil
					}
					return false, err
				}
				allocatedState = &structured.AllocatedState{
					AllocatedDevices:         allocatedDevices,
					AllocatedSharedDeviceIDs: sets.New[structured.DeviceID](),
					AggregatedCapacity:       structured.NewConsumedCapacityCollection(),
				}
				// Done.
				return true, nil
			}
		})
		if err != nil {
			return nil, statusError(logger, fmt.Errorf("gather allocation state: %w", err))
		}
		if resourceSlices == nil {
			resourceSlices, err = pl.draManager.ResourceSlices().ListWithDeviceTaintRules()
			if err != nil {
				return nil, statusError(logger, err)
			}
		}
		features := AllocatorFeatures(pl.fts)
		allocator, err := structured.NewAllocator(ctx, features, *allocatedState, pl.draManager.DeviceClasses(), resourceSlices, pl.celCache)
		if err != nil {
			return nil, statusError(logger, err)
		}
		s.allocator = allocator
	}
	s.claims = claims
	if pl.fts.EnableDRAPreemption {
		s.preemption = pl.newPreemptionData(pod, &s.claims, allocatedState, resourceSlices)
		state.Write(preemptionSimulationStateKey, &preemptionSimulationState{})
	}
	return nil, nil
}

func AllocatorFeatures(fts feature.Features) structured.Features {
	return structured.Features{
		AdminAccess:              fts.EnableDRAAdminAccess,
		PrioritizedList:          fts.EnableDRAPrioritizedList,
		PartitionableDevices:     fts.EnableDRAPartitionableDevices,
		DeviceTaints:             fts.EnableDRADeviceTaints,
		DeviceBindingAndStatus:   fts.EnableDRADeviceBindingConditions && fts.EnableDRAResourceClaimDeviceStatus,
		ConsumableCapacity:       fts.EnableDRAConsumableCapacity,
		FractionalCapacityRange:  fts.EnableDRAFractionalCapacityRange,
		ListTypeAttributes:       fts.EnableDRAListTypeAttributes,
		OptionalNodeOperations:   fts.EnableDRAOptionalNodeOperations,
		DerivedAttributes:        fts.EnableDRADerivedAttributes,
		CompatibilityGroups:      fts.EnableDRADeviceCompatibilityGroups,
		SharedConsumableCapacity: fts.EnableDRASharedConsumableCapacity,
	}
}

func (pl *DynamicResources) validateDeviceClass(logger klog.Logger, deviceClassName, requestName string) *fwk.Status {
	if deviceClassName == "" {
		return statusError(logger, fmt.Errorf("request %s: unsupported request type", requestName))
	}

	_, err := pl.draManager.DeviceClasses().Get(deviceClassName)
	if err != nil {
		// If the class cannot be retrieved, allocation cannot proceed.
		if apierrors.IsNotFound(err) {
			// Here we mark the pod as "unschedulable", so it'll sleep in
			// the unscheduleable queue until a DeviceClass event occurs.
			return statusUnschedulableAndUnresolvable(logger, fmt.Sprintf("request %s: device class %s does not exist", requestName, deviceClassName))
		}
	}
	return nil
}

func getStateData(cs fwk.CycleState) (*stateData, error) {
	state, err := cs.Read(stateKey)
	if err != nil {
		return nil, err
	}
	s, ok := state.(*stateData)
	if !ok {
		return nil, errors.New("unable to convert state into stateData")
	}
	return s, nil
}

func getPodGroupStateDataFromPodGroupCycleState(pgState fwk.PodGroupCycleState) (*podGroupStateData, error) {
	if pgState == nil {
		return nil, nil
	}
	state, err := pgState.Read(stateKey)
	if err != nil {
		return nil, err
	}
	s, ok := state.(*podGroupStateData)
	if !ok {
		return nil, errors.New("state is not podGroupStateData")
	}
	return s, nil
}

func getPodGroupStateData(cs fwk.CycleState) (*podGroupStateData, error) {
	// This is nil if the GenericWorkload feature is disabled, the Pod does not
	// belong to a PodGroup, or the PodGroup is in the asynchronous binding phase.
	podGroupCycleState := cs.GetPodGroupCycleState()
	return getPodGroupStateDataFromPodGroupCycleState(podGroupCycleState)
}

func getOrCreatePodGroupStateData(cs fwk.CycleState) (*podGroupStateData, error) {
	podGroupState, err := getPodGroupStateData(cs)
	if errors.Is(err, fwk.ErrNotFound) {
		podGroupCycleState := cs.GetPodGroupCycleState()
		if podGroupCycleState == nil {
			// This should never happen since [getPodGroupStateData] only returns
			// [fwk.ErrNotFound] after [fwk.CycleState.GetPodGroupCycleState]
			// already returns non-nil.
			return nil, err
		}
		podGroupState := &podGroupStateData{
			pendingAllocations: make(map[types.UID]sets.Set[types.UID]),
			podsStateData:      make(map[types.NamespacedName]*stateData),
		}
		podGroupCycleState.Write(stateKey, podGroupState)
		return podGroupState, nil
	}
	return podGroupState, err
}

// Filter invoked at the filter extension point.
// It evaluates if a pod can fit due to the resources it requests,
// for both allocated and unallocated claims.
//
// For claims that are bound, then it checks that the node affinity is
// satisfied by the given node.
//
// For claims that are unbound, it checks whether the claim might get allocated
// for the node.
func (pl *DynamicResources) Filter(ctx context.Context, cs fwk.CycleState, pod *v1.Pod, nodeInfo fwk.NodeInfo) *fwk.Status {
	state, err := getStateData(cs)
	if err != nil {
		return statusError(klog.FromContext(ctx), err)
	}
	if state.claims.empty() {
		return nil
	}

	var podGroupState *podGroupStateData
	if pl.fts.EnableDRANodeAllocatableResources {
		var err error
		podGroupState, err = getPodGroupStateData(cs)
		if err != nil {
			return statusError(klog.FromContext(ctx), err)
		}
	}

	logger := klog.FromContext(ctx)
	node := nodeInfo.Node()
	if pl.fts.EnableDRANodeAllocatableResources && state.extraNodeAllocatableResources != nil {
		state.extraNodeAllocatableResources.Set(node.Name, Name, nil)
	}
	nodeExtendedResourceClaim, containerResourceRequestMappings, status := pl.filterExtendedResources(state, pod, nodeInfo, logger)
	if status != nil {
		return status
	}
	// The pod has no user claim, it may have extended resource claim that is satisfied by device plugin.
	// Then there is nothing left to do for this plugin.
	if nodeExtendedResourceClaim == nil && state.claims.noUserClaim() {
		return nil
	}

	var sim *preemptionSimulationState
	var holds *nodeHolds
	if state.preemption != nil {
		sim = getPreemptionSimulationState(cs)
		holds = pl.holdsOnNode(sim, node.Name)
	}
	var unavailableClaims []int
	numDeallocating := 0
	for index, claim := range state.claims.all() {
		logger.V(10).Info("filtering based on resource claims of the pod", "pod", klog.KObj(pod), "node", klog.KObj(node), "resourceclaim", klog.KObj(claim))

		// This node selector only gets set if the claim is allocated.
		if nodeSelector := state.informationsForClaim[index].availableOnNodes; nodeSelector != nil && !nodeSelector.Match(node) {
			logger.V(5).Info("allocation's node selector does not match", "pod", klog.KObj(pod), "node", klog.KObj(node), "resourceclaim", klog.KObj(claim))
			unavailableClaims = append(unavailableClaims, index)
			continue
		}

		// Reject a tracked victim claim awaiting deallocation so it isn't
		// reserved again; PostFilter deallocates it if unused. Because alpha
		// only tracks pod-owned claims (see AssumeVictim), this mainly catches
		// a PreBind-preempted victim requeued after Unreserve failed to
		// deallocate its claim.
		if claim.Status.Allocation != nil && pl.isVictimClaimSettling(claim) {
			logger.V(5).Info("claim of preempted pods is being deallocated", "pod", klog.KObj(pod), "node", klog.KObj(node), "resourceclaim", klog.KObj(claim))
			unavailableClaims = append(unavailableClaims, index)
			numDeallocating++
			continue
		}

		// The claim is allocated, check whether it requires DRAOptionalNodeOperations feature on the node.
		if allocationResultRequiresDRAOptionalNodeOperations(claim.Status.Allocation) && !slices.Contains(node.Status.DeclaredFeatures, draoptionalnodeoperations.DRAOptionalNodeOperationsFeatureGate) {
			logger.V(5).Info("allocation's device requires DRAOptionalNodeOperations feature, but node lacks it", "pod", klog.KObj(pod), "node", klog.KObj(node), "resourceclaim", klog.KObj(claim))
			unavailableClaims = append(unavailableClaims, index)
			continue
		}

		// The claim is allocated, check whether it is ready for binding.
		if claim.Status.Allocation != nil && pl.fts.EnableDRADeviceBindingConditions && pl.fts.EnableDRAResourceClaimDeviceStatus {
			ready, err := pl.isClaimReadyForBinding(claim)
			// If the claim is not ready yet (ready false, no error) and binding has timed out
			// or binding has failed (err non-nil), then the scheduler should consider deallocating this
			// claim in PostFilter to unblock trying other devices.
			if err != nil {
				logger.V(5).Info("Claim failed binding conditions check", "pod", klog.KObj(pod), "node", klog.KObj(node), "resourceclaim", klog.KObj(claim), "err", err)
				unavailableClaims = append(unavailableClaims, index)
			} else if !ready && pl.isClaimTimeout(claim) {
				logger.V(5).Info("Claim timed out waiting for binding conditions", "pod", klog.KObj(pod), "node", klog.KObj(node), "resourceclaim", klog.KObj(claim))
				unavailableClaims = append(unavailableClaims, index)
			}
		}

		// Check if it's a node-allocatable resource claim that is already allocated.
		if pl.fts.EnableDRANodeAllocatableResources {
			allocation := claim.Status.Allocation
			if allocation == nil {
				// Check if there is a pending allocation from a previous pod in this cycle.
				allocation = state.informationsForClaim[index].allocation
			}
			if allocation == nil {
				// Not allocated yet, and no pending allocation. Skip.
				continue
			}
			status := pl.validateNodeAllocatableDRAClaimSharing(pod, claim, state, podGroupState, nodeInfo)
			if status != nil {
				return status
			}
		}
	}
	// Use allocator to check the node and cache the result in case that the node is picked.
	var allocations []resourceapi.AllocationResult
	var extraNodeAllocatableResources []v1.ExtraNodeAllocatableResource
	allocationsMap := make(map[types.UID]*resourceapi.AllocationResult)
	var simulated *simulatedResult
	if state.allocator != nil {
		allocCtx := ctx
		if loggerV := logger.V(5); loggerV.Enabled() {
			allocCtx = klog.NewContext(allocCtx, klog.LoggerWithValues(logger, "node", klog.KObj(node)))
		}

		// Apply timeout to the operation?
		if pl.fts.EnableDRASchedulerFilterTimeout && pl.filterTimeout > 0 {
			c, cancel := context.WithTimeout(allocCtx, pl.filterTimeout)
			defer cancel()
			allocCtx = c
		}

		// Check which claims need to be allocated.
		//
		// This replaces the special ResourceClaim for extended resources with one
		// matching the node.
		claimsToAllocate := make([]*resourceapi.ResourceClaim, 0, state.claims.len())
		// pendingResult holds pending allocations that were made for a previous
		// Pod in Reserve, but before that allocation is recorded in the status
		// by PreBind.
		var pendingResult []resourceapi.AllocationResult
		// numToAllocate is the number of claims needing an allocation.
		// freshPositions[i] and pendingPositions[i] record where claimsToAllocate[i]
		// and pendingResult[i] belong in that list of claims, in claim order.
		numToAllocate := 0
		var freshPositions, pendingPositions []int
		extendedResourceClaim := state.claims.extendedResourceClaim()
		for index, claim := range state.claims.toAllocate() {
			position := numToAllocate
			numToAllocate++
			if claim == extendedResourceClaim && nodeExtendedResourceClaim != nil {
				claim = nodeExtendedResourceClaim
			}
			if pendingAlloc := state.informationsForClaim[index].allocation; pendingAlloc != nil {
				if allocationResultRequiresDRAOptionalNodeOperations(pendingAlloc) && !slices.Contains(node.Status.DeclaredFeatures, draoptionalnodeoperations.DRAOptionalNodeOperationsFeatureGate) {
					logger.V(5).Info("allocation's device requires DRAOptionalNodeOperations feature, but node lacks it", "pod", klog.KObj(pod), "node", klog.KObj(node), "resourceclaim", klog.KObj(claim))
					return statusUnschedulableAndUnresolvable(logger, fmt.Sprintf("resource claim %s allocation requires DRAOptionalNodeOperations feature on the node", klog.KObj(claim)), "pod", klog.KObj(pod), "node", klog.KObj(node), "resourceclaim", klog.KObj(claim))
				}
				pendingResult = append(pendingResult, *pendingAlloc)
				pendingPositions = append(pendingPositions, position)
				allocationsMap[claim.UID] = state.informationsForClaim[index].allocation
				continue
			}
			claimsToAllocate = append(claimsToAllocate, claim)
			freshPositions = append(freshPositions, position)
		}
		// Allocate against cs's simulated victim releases and device holds,
		// reusing pass 1's cached result when holds is nil so Reserve keeps it.
		allocationResult, allocatedState, err := pl.allocate(allocCtx, state, sim, holds, node, claimsToAllocate)
		switch {
		case errors.Is(err, context.DeadlineExceeded):
			// Timeouts are potentially transient. Return Error
			// so the pod retries via backoff instead of sitting in the
			// unschedulable queue waiting for a cluster event.
			//
			// The timeout might be caused by ResourceSlices for the node,
			// so including the node name may help with diagnosing the failure.
			return statusError(logger, fmt.Errorf("node %s: timed out trying to allocate devices", node.Name), "pod", klog.KObj(pod), "node", klog.KObj(node), "resourceclaims", klog.KObjSlice(claimsToAllocate))
		case errors.Is(err, structured.ErrFailedAllocationOnNode):
			// Not a fatal error, allocation on other nodes may proceed.
			// The error is only surfaced if allocation fails on all nodes.
			//
			// Allocate returns this error whenever allocation fails and any
			// pool on the node (even from an unrelated driver) is invalid or
			// incomplete, so preempting a victim in a healthy pool may still
			// let the pod fit.
			if len(unavailableClaims) == 0 && pl.preemptionMightHelp(state, pod, nodeInfo, allocatedState) {
				return statusPreemptionMightHelp(logger, err.Error(), "pod", klog.KObj(pod), "node", klog.KObj(node))
			}
			return statusUnschedulableAndUnresolvable(logger, err.Error(), "pod", klog.KObj(pod), "node", klog.KObj(node))
		case ctx.Err() != nil:
			return statusUnschedulableAndUnresolvable(logger, fmt.Sprintf("asked by caller to stop allocating devices: %v", context.Cause(ctx)), "pod", klog.KObj(pod), "node", klog.KObj(node), "resourceclaims", klog.KObjSlice(claimsToAllocate))
		case err != nil:
			// This should only fail if there is something wrong with the claim or class.
			// Return an error to abort scheduling of it.
			//
			// This will cause retries. It would be slightly nicer to mark it as unschedulable
			// *and* abort scheduling. Then only cluster event for updating the claim or class
			// with the broken CEL expression would trigger rescheduling.
			//
			// But we cannot do both. As this shouldn't occur often, aborting like this is
			// better than the more complicated alternative (return Unschedulable here, remember
			// the error, then later raise it again later if needed).
			return statusError(logger, err, "pod", klog.KObj(pod), "node", klog.KObj(node), "resourceclaims", klog.KObjSlice(claimsToAllocate))
		}
		// Check for exact length just to be sure. In practice this is all-or-nothing.
		if len(allocationResult) != len(claimsToAllocate) {
			if len(unavailableClaims) == 0 && pl.preemptionMightHelp(state, pod, nodeInfo, allocatedState) {
				return statusPreemptionMightHelp(logger, "cannot allocate all claims", "pod", klog.KObj(pod), "node", klog.KObj(node), "resourceclaims", klog.KObjSlice(claimsToAllocate))
			}
			return statusUnschedulableAndUnresolvable(logger, "cannot allocate all claims", "pod", klog.KObj(pod), "node", klog.KObj(node), "resourceclaims", klog.KObjSlice(claimsToAllocate))
		}

		if sim != nil {
			simulated = &simulatedResult{
				allocationResults: allocationResult,
				heldClaims:        newHeldClaims(claimsToAllocate, allocationResult, extendedResourceClaim, nodeExtendedResourceClaim),
			}
		}

		// Reserve and Score consume these results by claim position, so they
		// must be stored in claim order. Grouping fresh and pending results
		// instead would assign them to the wrong claims when the two kinds
		// are mixed.
		allocations = make([]resourceapi.AllocationResult, numToAllocate)
		for i, claim := range claimsToAllocate {
			allocations[freshPositions[i]] = allocationResult[i]
			allocationsMap[claim.UID] = &allocations[freshPositions[i]]
		}
		for i, result := range pendingResult {
			allocations[pendingPositions[i]] = result
		}
	}

	if pl.fts.EnableDRANodeAllocatableResources && len(unavailableClaims) == 0 {
		var status *fwk.Status
		extraNodeAllocatableResources, status = pl.calculateAndCheckNodeAllocatableResources(ctx, state, pod, nodeInfo, allocationsMap, containerResourceRequestMappings)
		if status != nil {
			return status
		}
	}

	// Only record results when Filter succeeds on this node.
	if simulated != nil && len(unavailableClaims) == 0 {
		state.preemption.simulatedResults.store(sim, node.Name, simulated)
	}

	// Store information in state while holding the mutex.
	if state.allocator != nil || len(unavailableClaims) > 0 {
		state.mutex.Lock()
		defer state.mutex.Unlock()
	}

	if len(unavailableClaims) > 0 {
		// Remember all unavailable claims. This might be observed
		// concurrently, so we have to lock the state before writing.

		if state.unavailableClaims == nil {
			state.unavailableClaims = sets.New[int]()
		}

		for _, index := range unavailableClaims {
			state.unavailableClaims.Insert(index)
		}

		if numDeallocating == len(unavailableClaims) {
			return statusUnschedulableAndUnresolvable(logger, "resourceclaim of preempted pods is being deallocated", "pod", klog.KObj(pod))
		}
		return statusUnschedulableAndUnresolvable(logger, "resourceclaim not available on the node", "pod", klog.KObj(pod))
	}

	if state.allocator != nil {
		state.nodeAllocations[node.Name] = nodeAllocation{
			allocationResults:                allocations,
			extendedResourceClaim:            nodeExtendedResourceClaim,
			containerResourceRequestMappings: containerResourceRequestMappings,
		}
	}

	if pl.fts.EnableDRANodeAllocatableResources && state.extraNodeAllocatableResources != nil && len(extraNodeAllocatableResources) > 0 {
		state.extraNodeAllocatableResources.Set(node.Name, Name, extraNodeAllocatableResources)
	}

	return nil
}

// PostFilter checks whether there are allocated claims that could get
// deallocated to help get the Pod schedulable. If yes, it picks one and
// requests its deallocation. This only gets called when filtering found no
// suitable node.
func (pl *DynamicResources) PostFilter(ctx context.Context, cs fwk.CycleState, pod *v1.Pod, _ fwk.NodeToStatusReader) (*fwk.PostFilterResult, *fwk.Status) {
	logger := klog.FromContext(ctx)

	// Stale entries are charged to quota while the pod is unschedulable. Clearing them is an API call in the
	// scheduling cycle, which is undesired but acceptable because only a failed attempt leaves them.
	if pl.fts.EnableDRANodeAllocatableResources && len(pod.Status.ExtraNodeAllocatableResources) > 0 {
		if err := pl.clearExtraNodeAllocatableResources(ctx, pod); err != nil {
			logger.Error(err, "Failed to clear stale ExtraNodeAllocatableResources", "pod", klog.KObj(pod))
		}
	}

	state, err := getStateData(cs)
	if err != nil {
		return nil, statusError(logger, err)
	}
	if state.claimBeingAllocated {
		// Return UnschedulableAndUnresolvable to skip DefaultPreemption.
		// Preemption cannot help while another pod is allocating the claim,
		// and DefaultPreemption would clear any existing nomination, dropping
		// its hold and PodEligibleToPreempt gating. The claim update or the
		// other pod's deletion will requeue this pod.
		return nil, fwk.NewStatus(fwk.UnschedulableAndUnresolvable, "ResourceClaim is being allocated for another pod")
	}
	// If a Pod doesn't have any resource claims attached to it, there is no need for further processing.
	// Thus we provide a fast path for this case to avoid unnecessary computations.
	if state.claims.empty() {
		logger.V(5).Info("No new claims to deallocate", "pod", klog.KObj(pod))
		return nil, fwk.NewStatus(fwk.Unschedulable)
	}

	foundClaim, status := pl.deallocateOrDeletePodClaims(ctx, pod, state)
	if !foundClaim {
		foundClaim, status = pl.deallocateVictimClaims(ctx, pod, state)
	}
	if foundClaim && status.Code() == fwk.Unschedulable && state.preemption != nil {
		// Return UnschedulableAndUnresolvable to short-circuit later PostFilter
		// plugins (DefaultPreemption) for this cycle. CycleState still reflects
		// the claim's stale allocation, and once the claim update triggers a new
		// cycle the pod may fit elsewhere without preemption.
		return nil, fwk.NewStatus(fwk.UnschedulableAndUnresolvable, status.Reasons()...)
	}
	return nil, status
}

func (pl *DynamicResources) deallocateOrDeletePodClaims(ctx context.Context, pod *v1.Pod, state *stateData) (bool, *fwk.Status) {
	logger := klog.FromContext(ctx)

	extendedResourceClaim := state.claims.extendedResourceClaim()
	// Iterating over a map is random. This is intentional here, we want to
	// pick one claim randomly because there is no better heuristic.
	for index := range state.unavailableClaims {
		claim := state.claims.get(index)
		if claim == extendedResourceClaim {
			if extendedResourceClaim != nil && !isSpecialClaimName(extendedResourceClaim.Name) {
				break
			}
			continue
		}

		if !reservedForOthers(claim, pod.UID) {
			logger.V(5).Info("Deallocation of ResourceClaim", "pod", klog.KObj(pod), "resourceclaim", klog.KObj(claim))
			if _, err := pl.deallocateClaim(ctx, claim); err != nil {
				return true, statusError(logger, err)
			}
			return true, fwk.NewStatus(fwk.Unschedulable, "deallocation of ResourceClaim completed")
		}
	}

	if extendedResourceClaim != nil && !isSpecialClaimName(extendedResourceClaim.Name) {
		// If the special resource claim for extended resource backed by DRA
		// is reserved or allocated at prior scheduling cycle, then it should be deleted.
		extendedResourceClaim := extendedResourceClaim.DeepCopy()
		if err := pl.deleteClaim(ctx, extendedResourceClaim); err != nil {
			return true, statusError(logger, err)
		}
		return true, fwk.NewStatus(fwk.Unschedulable, "deletion of ResourceClaim completed")
	}

	return false, fwk.NewStatus(fwk.Unschedulable)
}

// deallocateClaim clears the allocation and the reservations of claim. The
// update fails if claim is outdated.
func (pl *DynamicResources) deallocateClaim(ctx context.Context, claim *resourceapi.ResourceClaim) (*resourceapi.ResourceClaim, error) {
	claim = claim.DeepCopy()
	claim.Status.ReservedFor = nil
	claim.Status.Allocation = nil
	claim.Status.Devices = nil
	return pl.clientset.ResourceV1().ResourceClaims(claim.Namespace).UpdateStatus(ctx, claim, metav1.UpdateOptions{})
}

// PodGroupPostFilter checks whether there are allocated claims that could get
// deallocated/deleted/unreserved to help get the PodGroup schedulable.
// This only gets called when pod group cycle could not find a placement for PodGroup.
func (pl *DynamicResources) PodGroupPostFilter(
	ctx context.Context,
	state fwk.PodGroupCycleState,
	pgInfo fwk.PodGroupInfo,
	_ fwk.PodGroupSchedulingFunc,
) (*fwk.PodGroupPostFilterResult, *fwk.Status) {
	logger := klog.FromContext(ctx)

	for _, pod := range pgInfo.GetAllUnscheduledPods() {
		if pl.fts.EnableDRANodeAllocatableResources && len(pod.Status.ExtraNodeAllocatableResources) > 0 {
			if err := pl.clearExtraNodeAllocatableResources(ctx, pod); err != nil {
				logger.Error(err, "Failed to clear stale ExtraNodeAllocatableResources", "pod", klog.KObj(pod))
			}
		}
	}

	if pgInfo.GetType() == fwk.CompositePodGroupKeyType {
		if pl.fts.EnableDRAWorkloadResourceClaims && pl.fts.EnableCompositePodGroup &&
			pl.fts.EnableDRADeviceBindingConditions && pl.fts.EnableDRAResourceClaimDeviceStatus {
			if err := pl.deallocateFailedCompositeClaim(ctx, state); err != nil {
				return nil, statusError(logger, err)
			}
		}
		return nil, fwk.NewStatus(fwk.Unschedulable)
	}

	if pl.fts.EnableTopologyAwareWorkloadScheduling && pgInfo.GetPodGroup() != nil && pgInfo.GetPodGroup().Spec.SchedulingConstraints != nil {
		logger.V(5).Info("DRA PodGroupPostFilter is not supporting topology-aware workloads", "podGroup", pgInfo.GetName())
		return nil, fwk.NewStatus(fwk.Unschedulable)
	}

	podGroupState, err := getPodGroupStateDataFromPodGroupCycleState(state)
	if err != nil {
		return nil, statusError(logger, err)
	}

	unreservePodGroup := false
	// 1. Process pod-level claims deallocations/deletions.
	// This mimics running PostFilter for each of the pods in pod group.
	if podGroupState != nil && len(podGroupState.podsStateData) > 0 {
		for _, pod := range pgInfo.GetAllUnscheduledPods() {
			podState := podGroupState.podsStateData[types.NamespacedName{Namespace: pod.GetNamespace(), Name: pod.GetName()}]
			if podState == nil {
				continue
			}
			foundClaim, status := pl.deallocateOrDeletePodClaims(ctx, pod, podState)
			if !foundClaim {
				foundClaim, status = pl.deallocateVictimClaims(ctx, pod, podState)
			}
			if status.IsError() {
				return nil, status
			}
			if !foundClaim {
				// If we make it here we know that not all pods of the PodGroup could be scheduled.
				unreservePodGroup = true
			}
		}
	}

	// 2. If at least one pod with claims did not deallocate/delete, try to unreserve PodGroup claims.
	if unreservePodGroup && pl.fts.EnableDRAWorkloadResourceClaims && len(pgInfo.GetAllUnscheduledPods()) > 0 {
		// To let the scheduler try to find new devices in case binding the current allocation
		// failed in some previous cycle, deallocate any PodGroup-scoped claims
		// unavailable on all nodes and remove the PodGroup from all its claims' status.reservedFor.
		// Note that more Pods may exist than a PodGroup's minCount, but performing
		// a cleanup after a previous cycle is safe as long as there are no assumed
		// nor assigned pods yet.
		status := pl.deallocatePodGroupClaims(ctx, podGroupState, pgInfo.GetAllUnscheduledPods()[0])
		if status != nil {
			return nil, status
		}
	}

	return nil, fwk.NewStatus(fwk.Unschedulable, "deallocation and deletion of ResourceClaims completed")
}

// A PreBind failure can leave a reservation in the API after every sibling
// has been unreserved. Retry one failed allocation per cycle, just as for
// a leaf PodGroup. A placement failure alone does not invalidate a device.
func (pl *DynamicResources) deallocateFailedCompositeClaim(ctx context.Context, root fwk.PodGroupCycleState) error {
	shared, err := getCompositeClaims(root)
	if err != nil {
		return err
	}
	groups := pl.fh.PodGroupManager()
claims:
	for key, entry := range shared {
		claim := entry.claim
		if claim.Status.Allocation == nil || len(claim.Status.ReservedFor) != 1 || claim.Status.ReservedFor[0] != key.consumer {
			continue
		}
		ready, err := pl.isClaimReadyForBinding(claim)
		if err == nil && (ready || !pl.isClaimTimeout(claim)) {
			continue
		}
		// The current placement omits already scheduled siblings. Check the
		// entire declaring subtree in the live cache, including assumed Pods.
		group, err := groups.CompositePodGroups().Get(claim.Namespace, key.consumer.Name)
		if err != nil {
			return err
		}
		if resourceclaim.CompositeConsumer(group) != key.consumer {
			continue
		}
		for leaf, err := range helper.GetPodGroupStates(groups, fwk.CompositePodGroupKey(group.Namespace, group.Name)) {
			if err != nil {
				return err
			}
			// Inheritance is opt-in. A running sibling may use a different
			// claim or no devices at all.
			for _, pod := range leaf.ScheduledPods() {
				for name := range resourceclaim.PodClaims(pod) {
					if name == claim.Name {
						continue claims
					}
				}
			}
		}
		_, err = pl.deallocateClaim(ctx, claim)
		return err
	}
	return nil
}

func (pl *DynamicResources) deallocatePodGroupClaims(ctx context.Context, state *podGroupStateData, pod *v1.Pod) *fwk.Status {
	if pod.Spec.SchedulingGroup == nil || pod.Spec.SchedulingGroup.PodGroupName == nil {
		return nil
	}

	logger := klog.FromContext(ctx)

	// The podGroupState lister is based on the live cache and does not consider
	// pods assumed within the PodGroup scheduling cycle, but the ones that
	// happened before or outside the scheduling cycle. We use it to check
	// whether there were no assumed or assigned pods that would use the
	// ResourceClaim.
	podGroupState, err := pl.fh.PodGroupManager().PodGroupStates().Get(pod.Namespace, *pod.Spec.SchedulingGroup.PodGroupName)
	if err != nil {
		return statusError(logger, err)
	}
	// Since this is part of the synchronous PodGroup scheduling cycle, we
	// know that if the PodGroup is inactive, then it will stay inactive, so
	// it is safe to deallocate its claims.
	//
	// If this state is not updated yet and says the PodGroup is active when
	// it actually isn't, then a future scheduling cycle will eventually
	// read the updated state and deallocate a claim.
	if podGroupState.ScheduledPodsCount() > 0 {
		return nil
	}
	podGroup, err := pl.getPodGroupSnapshot(pod)
	if err != nil {
		return statusError(logger, err)
	}

	// Iterating over a map is random. This is intentional here, we want to
	// pick one claim randomly because there is no better heuristic.
	for _, podState := range state.podsStateData {
		for index := range podState.unavailableClaims {
			claim := podState.claims.get(index)

			reservedForNobody := len(claim.Status.ReservedFor) == 0
			reservedForOnlyThisPodGroup := podGroup != nil &&
				len(claim.Status.ReservedFor) == 1 &&
				claim.Status.ReservedFor[0].UID == podGroup.UID

			if reservedForNobody || reservedForOnlyThisPodGroup {
				claim := claim.DeepCopy()
				claim.Status.ReservedFor = nil
				claim.Status.Allocation = nil
				claim.Status.Devices = nil
				logger.V(5).Info("Deallocation of PodGroup ResourceClaim", "pod", klog.KObj(pod), "podgroup", klog.KObj(podGroup), "resourceclaim", klog.KObj(claim))
				if _, err := pl.clientset.ResourceV1().ResourceClaims(claim.Namespace).UpdateStatus(ctx, claim, metav1.UpdateOptions{}); err != nil {
					return statusError(logger, err)
				}
				return fwk.NewStatus(fwk.Unschedulable, "deallocation of PodGroup ResourceClaim completed")
			}
		}
	}

	for _, podGroupClaim := range podGroup.Spec.ResourceClaims {
		claimName, mustCheckOwner, err := resourceclaim.NameFromPodGroup(podGroup, &podGroupClaim)
		if err != nil {
			return statusError(logger, err)
		}
		if claimName == nil {
			continue
		}
		claim, err := pl.draManager.ResourceClaims().Get(podGroup.Namespace, *claimName)
		if err != nil {
			return statusError(logger, err)
		}
		if mustCheckOwner {
			if err := resourceclaim.IsForPodGroup(podGroup, claim); err != nil {
				continue
			}
		}

		if claim.Status.Allocation != nil {
			if resourceclaim.IsReservedForPod(pod, claim, pl.fts.EnableDRAWorkloadResourceClaims) {
				// Remove PodGroup from ReservedFor. A strategic-merge-patch is used
				// because that allows removing an individual entry without having
				// the latest ResourceClaim.
				patch := fmt.Sprintf(`{"metadata": {"uid": %q}, "status": { "reservedFor": [ {"$patch": "delete", "uid": %q} ] }}`,
					claim.UID,
					podGroup.UID,
				)
				logger.V(5).Info("postfilter unreserved claim", "resourceclaim", klog.KObj(claim), "pod", klog.KObj(pod), "podgroup", klog.KObj(podGroup))
				claim, err := pl.clientset.ResourceV1().ResourceClaims(claim.Namespace).Patch(ctx, claim.Name, types.StrategicMergePatchType, []byte(patch), metav1.PatchOptions{}, "status")
				if err != nil {
					// We will get here again when pod scheduling is retried.
					logger.Error(err, "postfilter unreserving claim", "resourceclaim", klog.KObj(claim))
					continue
				} else {
					return statusUnschedulableAndUnresolvable(logger, "ResourceClaim unreserved for PodGroup")
				}
			}
		}
	}

	return nil
}

func (pl *DynamicResources) Score(ctx context.Context, cs fwk.CycleState, pod *v1.Pod, nodeInfo fwk.NodeInfo) (int64, *fwk.Status) {
	if !pl.fts.EnableDRAPrioritizedList {
		return 0, nil
	}
	logger := klog.FromContext(ctx)

	state, err := getStateData(cs)
	if err != nil {
		return 0, statusError(logger, err)
	}

	// If there are no claims, no need to do anything.
	if state.claims.empty() {
		return 0, nil
	}

	allocations, found := state.nodeAllocations[nodeInfo.Node().Name]
	if !found {
		return 0, nil
	}

	score, err := computeScore(state.claims.all(), allocations)
	if err != nil {
		return 0, statusError(logger, err)
	}
	return score, nil
}

func computeScore(iterator iter.Seq2[int, *resourceapi.ResourceClaim], allocations nodeAllocation) (int64, error) {
	var score int64
	unallocatedIndex := 0
	for _, claim := range iterator {
		// Collect the names for all allocated subrequests.
		allocatedSubRequests := sets.New[string]()

		var allocation *resourceapi.AllocationResult
		// The allocation for a claim can be in two places:
		// 1. For claims allocated in a previous cycle (e.g. PodGroup claims), the allocation
		//    is already in claim.Status.Allocation.
		// 2. For claims allocated in this cycle (in Filter), the allocation is in
		//    allocations.allocationResults.
		// Since we iterate over all claims, we must check both and maintain a separate index
		// for claims that needed allocation in this cycle.
		if claim.Status.Allocation != nil {
			allocation = claim.Status.Allocation
		} else {
			if unallocatedIndex >= len(allocations.allocationResults) {
				return 0, fmt.Errorf("number of allocations %d is smaller than number of claims needing allocation", len(allocations.allocationResults))
			}
			allocation = &allocations.allocationResults[unallocatedIndex]
			unallocatedIndex++
		}

		for _, res := range allocation.Devices.Results {
			request := res.Request
			if resourceclaim.IsSubRequestRef(request) {
				allocatedSubRequests.Insert(request)
			}
		}

		for _, req := range claim.Spec.Devices.Requests {
			if req.Exactly != nil {
				continue
			}
			for i, subReq := range req.FirstAvailable {
				subRequestRef := resourceclaim.CreateSubRequestRef(req.Name, subReq.Name)
				if allocatedSubRequests.Has(subRequestRef) {
					score += int64(resourceapi.FirstAvailableDeviceRequestMaxSize - i)
				}
			}
		}
	}
	return score, nil
}

func (pl *DynamicResources) ScoreExtensions() fwk.ScoreExtensions {
	return pl
}

func (pl *DynamicResources) NormalizeScore(ctx context.Context, cs fwk.CycleState, pod *v1.Pod, scores fwk.NodeScoreList) *fwk.Status {
	return helper.DefaultNormalizeScore(fwk.MaxNodeScore, false, scores)
}

// Reserve reserves claims for the pod.
func (pl *DynamicResources) Reserve(ctx context.Context, cs fwk.CycleState, pod *v1.Pod, nodeName string) (status *fwk.Status) {
	state, err := getStateData(cs)
	if err != nil {
		return statusError(klog.FromContext(ctx), err)
	}
	if state.claims.empty() {
		return nil
	}

	logger := klog.FromContext(ctx)

	podGroupState, err := getPodGroupStateData(cs)
	if err != nil {
		return statusError(logger, err)
	}

	numClaimsWithAllocator := 0
	for _, claim := range state.claims.all() {
		if claim.Status.Allocation != nil {
			// Allocated, but perhaps not reserved yet. We checked in PreFilter that
			// the pod could reserve the claim. Instead of reserving here by
			// updating the ResourceClaim status, we assume that reserving
			// will work and only do it for real during binding. If it fails at
			// that time, some other pod was faster and we have to try again.

			continue
		}

		numClaimsWithAllocator++
	}

	if numClaimsWithAllocator == 0 {
		// Nothing left to do.
		return nil
	}
	extendedResourceClaim := state.claims.extendedResourceClaim()
	numClaimsToAllocate := 0
	needToAllocateUserClaims := false
	for _, claim := range state.claims.toAllocate() {
		numClaimsToAllocate++
		if claim != extendedResourceClaim {
			needToAllocateUserClaims = true
		}
	}

	// Prepare allocation of claims handled by the schedulder.
	if state.allocator != nil {
		// Entries in these two slices match each other.
		allocations, ok := state.nodeAllocations[nodeName]
		if !ok || len(allocations.allocationResults) == 0 {
			// This can happen only when claimsToAllocate has a single special claim template for extended resource backed by DRA,
			// But it is satisfied by the node with device plugin, hence no DRA allocation.
			if !needToAllocateUserClaims {
				return nil
			}

			// We checked before that the node is suitable. This shouldn't have failed,
			// so treat this as an error.
			return statusError(logger, errors.New("claim allocation not found for node"))
		}

		// Sanity check: do we have results for all pending claims?
		if len(allocations.allocationResults) != numClaimsToAllocate ||
			len(allocations.allocationResults) != numClaimsWithAllocator {
			return statusError(logger, fmt.Errorf("internal error, have %d allocations, %d claims to allocate, want %d claims", len(allocations.allocationResults), numClaimsToAllocate, numClaimsWithAllocator))
		}

		allocIndex := 0
		for index, claim := range state.claims.toAllocate() {
			// The index returned is the original index in the underlying claim store, it
			// may not be sequentially numbered (e.g. 0, 1, 2 ...).
			allocation := &allocations.allocationResults[allocIndex]
			state.informationsForClaim[index].allocation = allocation

			if claim == extendedResourceClaim {
				// replace the special claim template for extended
				// resource backed by DRA with the real instantiated claim.
				claim = allocations.extendedResourceClaim
			}

			// Strictly speaking, we don't need to store the full modified object.
			// The allocation would be enough. The full object is useful for
			// debugging, testing and the allocator, so let's make it realistic.
			claim = claim.DeepCopy()
			if !slices.Contains(claim.Finalizers, resourceapi.Finalizer) {
				claim.Finalizers = append(claim.Finalizers, resourceapi.Finalizer)
			}
			claim.Status.Allocation = allocation
			if pl.preemptionTracker != nil {
				// Clear any stale victim-claim entry before signaling the new
				// pending allocation, for example from a victim canceled before
				// PreBind persisted its allocation. Otherwise, reallocating the
				// same devices would match that entry and block preemption on
				// the node until the pod terminates.
				pl.preemptionTracker.forgetVictimClaim(claim.UID, nil)
			}
			err := pl.draManager.ResourceClaims().SignalClaimPendingAllocation(claim.UID, claim)
			if err != nil {
				return statusError(logger, fmt.Errorf("internal error, couldn't signal allocation for claim %s: %w", claim.Name, err))
			}
			logger.V(5).Info("Reserved resource in allocation result", "claim", klog.KObj(claim), "uid", claim.UID, "resourceVersion", claim.ResourceVersion, "allocation", klog.Format(allocation))
			allocIndex++

			if podGroupState != nil {
				if _, ok := podGroupState.pendingAllocations[claim.UID]; !ok {
					podGroupState.pendingAllocations[claim.UID] = sets.New[types.UID]()
				}
				podGroupState.pendingAllocations[claim.UID].Insert(pod.UID)
			}
		}
	}

	return nil
}

// Unreserve clears the ReservedFor field for all claims, or, when DRAPreemption
// is enabled and PreBind didn't succeed, deallocates claims that this cycle
// allocated and reserved solely for pod (see deallocateUnreservedClaim).
// It's idempotent, and does nothing if no state found for the given pod.
func (pl *DynamicResources) Unreserve(ctx context.Context, cs fwk.CycleState, pod *v1.Pod, nodeName string) {
	state, err := getStateData(cs)
	if err != nil {
		return
	}
	if state.claims.empty() {
		return
	}
	podGroupState, err := getPodGroupStateData(cs)
	if err != nil {
		return
	}

	logger := klog.FromContext(ctx)

	// we process user claims here first, extendedResourceClaim if any is handled below.
	for index, claim := range state.claims.allUserClaims() {
		// If allocation was in-flight, then it might not be anymore if no pods
		// still need the pending allocation. The allocation is not removed
		// until the last Pod sharing it is Bound or Unreserved.
		//
		// The assume cache is not restored. Reserve does not modify it and
		// PreBind only assumes claims returned by the API server. The informer
		// copy can be older than such a claim because the assume cache ignores
		// informer events whose ResourceVersion is not newer than the assumed
		// claim, so restoring could drop an allocation stored by PreBind of
		// this or another Pod sharing the claim and make its devices look free.
		if deleted := pl.draManager.ResourceClaims().MaybeRemoveClaimPendingAllocation(claim.UID, false); deleted {
			logger.V(5).Info("Released resource in allocation result", "claim", klog.KObj(claim), "uid", claim.UID, "resourceVersion", claim.ResourceVersion, "allocation", klog.Format(claim.Status.Allocation))
			// If this is a victim claim, preemptionTracker keeps it because
			// PreBind may have stored the allocation although its request
			// failed. If not, victimClaimSettling prunes the entry of the
			// unallocated claim.

			// If we are currently asynchronously Binding Pods in a PodGroup,
			// then the pendingAllocations set does not need to be updated. New
			// PodGroup scheduling cycles will start with an empty set and not
			// share pending allocations started in *this* cycle until Unreserve
			// completes for all the Pods sharing that pending allocation and
			// they can be Reserved again in another cycle.
			if podGroupState != nil {
				if resourceclaim.IsCompositeConsumer(state.claims.getBinding(index, pod)) {
					// The winning placement is reserved again without PreFilter.
					// Keep its link to the set shared with sibling gangs.
					clear(podGroupState.pendingAllocations[claim.UID])
				} else {
					delete(podGroupState.pendingAllocations, claim.UID)
				}
			}
		}

		// Ignore claims reserved for the PodGroup because other Pods in the
		// group may still need this claim. The PodGroup may be unreserved and
		// deallocated (in api-server) in the next scheduling cycle if the
		// PodGroup is not schedulable (in PostFilter) and not used yet.
		if claim.Status.Allocation != nil &&
			resourceclaim.IsReservedForPod(pod, claim, false /* acceptPodGroupReservation */) {
			// informationsForClaim has an allocation only if this cycle
			// allocated the claim. Once PreBind succeeds, a failed Bind call
			// may still have bound the pod on the API server and kubelet may
			// use the devices, so leave them allocated. A victim canceled after
			// DynamicResources.PreBind, for example in a later PreBind plugin,
			// keeps its claim tracked and deallocates it in PostFilter.
			if pl.fts.EnableDRAPreemption && !state.preBindSucceeded && state.informationsForClaim[index].allocation != nil &&
				pl.deallocateUnreservedClaim(ctx, pod, claim) {
				continue
			}
			// Remove pod from ReservedFor. A strategic-merge-patch is used
			// because that allows removing an individual entry without having
			// the latest ResourceClaim.
			patch := fmt.Sprintf(`{"metadata": {"uid": %q}, "status": { "reservedFor": [ {"$patch": "delete", "uid": %q} ] }}`,
				claim.UID,
				pod.UID,
			)
			logger.V(5).Info("unreserve", "resourceclaim", klog.KObj(claim), "pod", klog.KObj(pod))
			claim, err := pl.clientset.ResourceV1().ResourceClaims(claim.Namespace).Patch(ctx, claim.Name, types.StrategicMergePatchType, []byte(patch), metav1.PatchOptions{}, "status")
			if err != nil {
				// We will get here again when pod scheduling is retried.
				logger.Error(err, "unreserve", "resourceclaim", klog.KObj(claim))
			}
		}
	}
	pl.unreserveExtendedResourceClaim(ctx, pod, state)

	// Extra node allocatable resources are not cleared here, because the pod may be bound even if Bind
	// failed. The next scheduling attempt replaces or clears them.
}

// deallocateUnreservedClaim deallocates a claim allocated in pod's current
// cycle if pod is still its sole consumer; on conflict or shared use it returns
// false so Unreserve falls back to removing pod from ReservedFor.
//
// Removing pod from ReservedFor alone would leave devices allocated because
// the ResourceClaim controller only deallocates when it removes the last
// consumer itself, and a victim canceled in PreBind may not reach PostFilter
// (deallocateVictimClaims) promptly or at all. For non-preemption failures,
// pod's next attempt simply allocates again.
func (pl *DynamicResources) deallocateUnreservedClaim(ctx context.Context, pod *v1.Pod, claim *resourceapi.ResourceClaim) bool {
	if pl.inPodGroup(pod) {
		// Other pods of the PodGroup may share the allocation.
		return false
	}
	latest, err := pl.draManager.ResourceClaims().Get(claim.Namespace, claim.Name)
	if err != nil || latest.UID != claim.UID || latest.Status.Allocation == nil ||
		len(latest.Status.ReservedFor) != 1 || latest.Status.ReservedFor[0].UID != pod.UID {
		return false
	}
	logger := klog.FromContext(ctx)
	updated, err := pl.deallocateClaim(ctx, latest)
	if err != nil {
		logger.V(5).Info("Deallocation of ResourceClaim in Unreserve failed", "pod", klog.KObj(pod), "resourceclaim", klog.KObj(claim), "err", err)
		return false
	}
	logger.V(5).Info("Deallocated ResourceClaim in Unreserve", "pod", klog.KObj(pod), "resourceclaim", klog.KObj(claim))
	// Assume the deallocated claim immediately so the next scheduling cycle and
	// PodEligibleToPreempt observe the freed devices before the informer catches up.
	if err := pl.draManager.ResourceClaims().AssumeClaimAfterAPICall(updated); err != nil {
		logger.V(5).Info("Claim not stored in assume cache", "err", err, "resourceclaim", klog.KObj(updated))
	}
	return true
}

// PreBind gets called in a separate goroutine after it has been determined
// that the pod should get bound to this node. Because Reserve did not actually
// reserve claims, we need to do it now. For claims with the builtin controller,
// we also handle the allocation.
//
// If anything fails, we return an error and
// the pod will have to go into the backoff queue. The scheduler will call
// Unreserve as part of the error handling.
func (pl *DynamicResources) PreBind(ctx context.Context, cs fwk.CycleState, pod *v1.Pod, nodeName string) (retStatus *fwk.Status) {
	state, err := getStateData(cs)
	if err != nil {
		return statusError(klog.FromContext(ctx), err)
	}
	if pl.fts.EnableDRAPreemption {
		defer func() {
			state.preBindSucceeded = retStatus.IsSuccess()
		}()
	}
	if state.claims.empty() && !state.staleExtraNodeAllocatableResources {
		return nil
	}

	logger := klog.FromContext(ctx)

	// Stale entries must not stay in the status of the bound pod.
	if state.staleExtraNodeAllocatableResources && len(state.extraNodeAllocatableResources.GetFromPlugin(nodeName, Name)) == 0 {
		err := state.extraNodeAllocatableResources.UpdatePersisted(nodeName, Name, func(persisted []v1.ExtraNodeAllocatableResource) error {
			// Another plugin's write already replaced the stale entries.
			if len(persisted) > 0 {
				return nil
			}
			return pl.clearExtraNodeAllocatableResources(ctx, pod)
		})
		if err != nil {
			return statusError(logger, err)
		}
	}

	// ResourceQuota can reject a patch with extra node allocatable resources, and claims allocated before
	// the rejection would keep their devices.
	// TODO(pravk03): patch before bindClaim for all pods, once stale pod status can be cleared.
	// See https://github.com/kubernetes/kubernetes/issues/143533.
	patchPodStatusBeforeClaimAllocation := pl.fts.EnableDRANodeAllocatableResources && state.extraNodeAllocatableResources != nil &&
		len(state.extraNodeAllocatableResources.GetFromPlugin(nodeName, Name)) > 0
	if patchPodStatusBeforeClaimAllocation {
		extendedResourceClaim := state.claims.extendedResourceClaim()
		// The patch names the extended resource claim, so it is created first. Unreserve deletes it if a
		// later step fails.
		if extendedResourceClaim != nil && isSpecialClaimName(extendedResourceClaim.Name) {
			if _, err := pl.createExtendedResourceClaim(ctx, pod, nodeName, state); err != nil {
				return statusError(logger, err)
			}
		}
		if status := pl.patchPodStatus(ctx, pod, nodeName, state); status != nil {
			return status
		}
	}

	for index, claim := range state.claims.all() {
		if !resourceclaim.IsReservedForPod(pod, claim, pl.fts.EnableDRAWorkloadResourceClaims) {
			claim, successCleanup, err := pl.bindClaim(ctx, state, index, pod, nodeName)
			if err != nil {
				return statusError(logger, err)
			}
			defer func() {
				if retStatus.IsSuccess() && successCleanup != nil {
					successCleanup()
				}
			}()
			// Updated here such that Unreserve can work with patched claim.
			state.claims.set(index, claim)
		}
	}

	if !patchPodStatusBeforeClaimAllocation {
		if status := pl.patchPodStatus(ctx, pod, nodeName, state); status != nil {
			return status
		}
	}

	if !pl.fts.EnableDRADeviceBindingConditions || !pl.fts.EnableDRAResourceClaimDeviceStatus {
		// If we don't have binding conditions, we can return early.
		// The claim is now reserved for the pod and the scheduler can proceed with binding.
		return nil
	}

	// We need to check if the device is attached to the node.
	needToWait := hasBindingConditions(state)

	// If no device needs to be prepared, we can return early.
	if !needToWait {
		return nil
	}

	// We need to wait for the device to be attached to the node.
	pl.fh.EventRecorder().WithLogger(logger).Eventf(pod, nil, v1.EventTypeNormal, "BindingConditionsPending", "Scheduling", "waiting for binding conditions for device on node %s", nodeName)
	// START: Record start time for metrics duration calculation
	start := time.Now()
	err = wait.PollUntilContextTimeout(ctx, 5*time.Second, pl.bindingTimeout, true,
		func(ctx context.Context) (bool, error) {
			return pl.isPodReadyForBinding(state, pod)
		})
	// GOAL: Calculate duration since start for metrics recording
	duration := time.Since(start)
	if errors.Is(err, context.DeadlineExceeded) {
		err = fmt.Errorf("%w: %w", ErrDeviceBindingTimeout, err)
	}

	// Determine status label based on error
	statusLabel := schedmetrics.BindingConditionsStatusSuccess
	switch {
	case err == nil:
		logger.V(5).Info("BindingConditions is met",
			"pod", klog.KObj(pod),
			"node", nodeName,
			"devices", bindingConditionsStatusFormatter{state, statusLabel},
		)
		// keep success
	case errors.Is(err, ErrDeviceBindingTimeout):
		statusLabel = schedmetrics.BindingConditionsStatusTimeout
	case errors.Is(err, ErrDeviceBindingFailed):
		statusLabel = schedmetrics.BindingConditionsStatusFailed
	default:
		statusLabel = schedmetrics.BindingConditionsStatusError
	}

	// Record metrics for binding conditions outcome (success/failure/timeout/error)
	profileLabel := pl.fh.ProfileName()
	for _, claim := range state.claims.all() {
		if claim.Status.Allocation == nil {
			continue
		}
		for _, res := range claim.Status.Allocation.Devices.Results {
			schedmetrics.DRABindingConditionsPreBindDuration.
				WithLabelValues(profileLabel, res.Driver, statusLabel).
				Observe(duration.Seconds())
		}

		// Count scheduling attempts that used devices with BindingConditions.
		for _, bcStatus := range listBindingConditionsStatus(claim) {
			schedmetrics.DRABindingConditionsAllocationsTotal.
				WithLabelValues(profileLabel, bcStatus.Driver, statusLabel).
				Inc()
		}
	}

	if err != nil {
		// Returning an error here causes another scheduling attempt.
		// In that next attempt, PreFilter will detect the timeout or
		// error and try to recover.
		return statusError(logger, err, "devices", formatBCStatusOneLine(getBindingConditionsStatusForStatus(state, statusLabel)))
	}

	// If we get here, we know that reserving the claim for
	// the pod worked and we can proceed with binding it.
	return nil
}

// patchPodStatus updates the pod's status with ExtendedResourceClaimStatus and/or
// ExtraNodeAllocatableResources in a single API call.
func (pl *DynamicResources) patchPodStatus(
	ctx context.Context,
	pod *v1.Pod,
	nodeName string,
	state *stateData,
) *fwk.Status {
	logger := klog.FromContext(ctx)
	extendedClaimStatus, err := pl.extendedResourceClaimStatus(pod, nodeName, state)
	if err != nil {
		return statusError(logger, err)
	}
	draExtraNodeAllocatableResources, err := pl.draExtraNodeAllocatableResourcesStatus(ctx, pod, nodeName, state)
	if err != nil {
		return statusError(logger, err)
	}
	if len(draExtraNodeAllocatableResources) == 0 && extendedClaimStatus == nil {
		return nil
	}

	baseStatus := pod.Status.DeepCopy()
	targetStatus := pod.Status.DeepCopy()

	if extendedClaimStatus != nil {
		baseStatus.ExtendedResourceClaimStatus = nil
		targetStatus.ExtendedResourceClaimStatus = extendedClaimStatus
	}

	if len(draExtraNodeAllocatableResources) == 0 {
		if err := schedutil.PatchPodStatus(ctx, pl.clientset, pod.Name, pod.Namespace, baseStatus, targetStatus); err != nil {
			return statusError(logger, fmt.Errorf("updating pod %s/%s status: %w", pod.Namespace, pod.Name, err))
		}
		return nil
	}

	// The incoming 'pod' is from the scheduler cache and would have ExtraNodeAllocatableResources
	// pre-populated in the assume phase without persisting to the API server.
	// schedutil.PatchPodStatus skips patching if the old and new status are identical.
	// To ensure the status is persisted to the API server we clear it in the baseStatus, forcing a patch.
	baseStatus.ExtraNodeAllocatableResources = nil
	// PreBind can run in parallel with other plugins that may write the field too, so the merged list is
	// built and patched inside UpdatePersisted which serializes the plugin updates.
	err = state.extraNodeAllocatableResources.UpdatePersisted(nodeName, Name, func(persisted []v1.ExtraNodeAllocatableResource) error {
		targetStatus.ExtraNodeAllocatableResources = framework.MergeExtraNodeAllocatableResources(persisted, draExtraNodeAllocatableResources)
		return schedutil.PatchPodStatus(ctx, pl.clientset, pod.Name, pod.Namespace, baseStatus, targetStatus)
	})
	if err != nil {
		return statusError(logger, fmt.Errorf("updating pod %s/%s status: %w", pod.Namespace, pod.Name, err))
	}
	logger.V(5).Info("Patched pod status with ExtraNodeAllocatableResources", "pod", klog.KObj(pod), "status", targetStatus.ExtraNodeAllocatableResources)
	return nil
}

// PreBindPreFlight is called before PreBind, and determines whether PreBind is going to do something for this pod, or not.
// It just checks state.claims to determine whether there are any claims and hence the plugin has to handle them at PreBind.
func (pl *DynamicResources) PreBindPreFlight(ctx context.Context, cs fwk.CycleState, p *v1.Pod, nodeName string) (*fwk.PreBindPreFlightResult, *fwk.Status) {
	result := &fwk.PreBindPreFlightResult{AllowParallel: true}
	state, err := getStateData(cs)
	if err != nil {
		return result, statusError(klog.FromContext(ctx), err)
	}
	if state.claims.empty() && !state.staleExtraNodeAllocatableResources {
		return result, fwk.NewStatus(fwk.Skip)
	}
	return result, nil
}

// createExtendedResourceClaim creates the extended resource claim in the API server and tracks it
// in the state from now on, so that bindClaim does not create it again and Unreserve deletes it.
func (pl *DynamicResources) createExtendedResourceClaim(ctx context.Context, pod *v1.Pod, nodeName string, state *stateData) (*resourceapi.ResourceClaim, error) {
	claim, err := pl.createExtendedResourceClaimInAPI(ctx, pod, nodeName, state)
	if err != nil {
		return nil, err
	}
	if err := state.claims.updateExtendedResourceClaim(claim); err != nil {
		return nil, fmt.Errorf("internal error: update extended ResourceClaim: %w", err)
	}
	return claim, nil
}

// bindClaim gets called by PreBind for claim which is not reserved for the pod yet.
// It might not even be allocated. bindClaim then ensures that the allocation
// and reservation are recorded. This finishes the work started in Reserve.
// Returns the updated claim, a function which (if not nil) should run when the
// pod has been successfully bound, and an error if one occurred.
func (pl *DynamicResources) bindClaim(ctx context.Context, state *stateData, index int, pod *v1.Pod, nodeName string) (*resourceapi.ResourceClaim, func(), error) {
	logger := klog.FromContext(ctx)
	claim := state.claims.get(index)
	binding := state.claims.getBinding(index, pod)
	allocation := state.informationsForClaim[index].allocation
	claimUID := claim.UID
	isExtendedResourceClaim := false
	if claim == state.claims.extendedResourceClaim() {
		// extended resource requests satisfied by device plugin
		if allocation == nil && claim.Spec.Devices.Requests == nil {
			return claim, nil, nil
		}
		isExtendedResourceClaim = true
		// Reserve keyed the pending allocation by the UID from PreFilter, which PreBind may have replaced.
		claimUID = state.claims.getInitialExtendedResourceClaimUID()
	}
	claimUIDs := []types.UID{claimUID}
	resourceClaimModified := false
	var resourceVersion string
	defer func() {
		// Creating the claim may have failed.
		claimUID := types.UID("")
		if claim != nil {
			resourceVersion = claim.ResourceVersion
			claimUID = claim.UID
		}

		// The scheduler was handling allocation. Now that has
		// completed, either successfully or with a failure.

		if resourceClaimModified {
			if isExtendedResourceClaim {
				pl.waitForExtendedClaimInAssumeCache(ctx, claim)
			} else {
				// This can fail, but only for reasons that are okay (concurrent delete or update).
				// Shouldn't happen in this case.
				if err := pl.draManager.ResourceClaims().AssumeClaimAfterAPICall(claim); err != nil {
					logger.V(5).Info("Claim not stored in assume cache", "err", err, "claim", klog.KObj(claim), "uid", claimUID, "resourceVersion", resourceVersion)
				} else {
					logger.V(5).Info("Claim stored in assume cache", "claim", klog.KObj(claim), "uid", claimUID, "resourceVersion", resourceVersion)
				}
			}
		}
	}()

	// This logic is deferred to the end of [DynamicResources.PreBind] and runs
	// only when that will return a successful status. It removes any
	// allocations from in-flight which were bound successfully.
	prebindSuccessCleanup := func() {
		if allocation != nil {
			for _, claimUID := range claimUIDs {
				if deleted := pl.draManager.ResourceClaims().MaybeRemoveClaimPendingAllocation(claimUID, true); deleted {
					// Since PodGroup cycle state is not set during asynchronous
					// binding, pendingAllocations does not need to be updated.
					// New PodGroup scheduling cycles will start
					// with an empty set and not share pending allocations
					// started in *this* cycle until Unreserve completes for all
					// the Pods sharing that pending allocation and they can be
					// Reserved again in another cycle.
					logger.V(5).Info("Removed claim from in-flight claims", "claim", klog.KObj(claim), "uid", claimUID, "resourceVersion", resourceVersion, "allocation", klog.Format(allocation))
				}
			}
		}
	}

	// Create the special claim for extended resource backed by DRA, unless PreBind already created it
	// before patching the pod status. Then it no longer has the special name.
	if isExtendedResourceClaim && isSpecialClaimName(claim.Name) {
		var err error
		claim, err = pl.createExtendedResourceClaim(ctx, pod, nodeName, state)
		if err != nil {
			return nil, nil, err
		}

		resourceClaimModified = true
	}

	logger.V(5).Info("preparing claim status update", "claim", klog.KObj(state.claims.get(index)), "allocation", klog.Format(allocation))

	// We may run into a ResourceVersion conflict because there may be some
	// benign concurrent changes. In that case we get the latest claim and
	// try again.
	//
	// claim is never modified in place and only gets replaced by objects
	// returned by the API server, so the deferred assume only stores what
	// was actually written.
	refreshClaim := false
	retryErr := retry.RetryOnConflict(retry.DefaultRetry, func() error {
		if refreshClaim {
			updatedClaim, err := pl.clientset.ResourceV1().ResourceClaims(claim.Namespace).Get(ctx, claim.Name, metav1.GetOptions{})
			if err != nil {
				return fmt.Errorf("get updated claim %s after conflict: %w", klog.KObj(claim), err)
			}
			logger.V(5).Info("retrying update after conflict", "claim", klog.KObj(claim))
			claim = updatedClaim
		} else {
			// All future retries must get a new claim first.
			refreshClaim = true
		}

		if claim.DeletionTimestamp != nil {
			return fmt.Errorf("claim %s got deleted in the meantime", klog.KObj(claim))
		}

		// A claim can be reallocated on another node without changing its UID.
		// On conflict, validate the allocation even if our reservation is absent.
		if resourceclaim.IsCompositeConsumer(binding) {
			if err := checkCompositeAllocation(claim, state.claims.get(index), allocation); err != nil {
				return err
			}
			if slices.Contains(claim.Status.ReservedFor, binding) {
				// A sibling already stored this allocation and reservation.
				return nil
			}
		}

		// Do we need to store an allocation result from Reserve?
		if allocation != nil {
			if claim.Status.Allocation != nil {
				return fmt.Errorf("claim %s got allocated elsewhere in the meantime", klog.KObj(claim))
			}

			// The finalizer needs to be added in a normal update.
			// If we were interrupted in the past, it might already be set and we simply continue.
			if !slices.Contains(claim.Finalizers, resourceapi.Finalizer) {
				withFinalizer := claim.DeepCopy()
				withFinalizer.Finalizers = append(withFinalizer.Finalizers, resourceapi.Finalizer)
				updatedClaim, err := pl.clientset.ResourceV1().ResourceClaims(claim.Namespace).Update(ctx, withFinalizer, metav1.UpdateOptions{})
				if err != nil {
					return fmt.Errorf("add finalizer to claim %s: %w", klog.KObj(claim), err)
				}
				claim = updatedClaim
			}
		}

		update := claim.DeepCopy()
		if allocation != nil {
			update.Status.Allocation = allocation
		}
		// We can simply try to add the pod here without checking
		// preconditions. The apiserver will tell us with a
		// non-conflict error if this isn't possible.
		update.Status.ReservedFor = append(update.Status.ReservedFor, binding)
		if pl.fts.EnableDRADeviceBindingConditions &&
			pl.fts.EnableDRAResourceClaimDeviceStatus {
			// Once the feature gate checks get removed, this code can be moved into an else branch
			// for `if allocation != nil` above. For now it is kept here to avoid changing normal
			// behavior.
			if update.Status.Allocation == nil {
				return fmt.Errorf("claim %s got deallocated elsewhere in the meantime", klog.KObj(claim))
			}
			if update.Status.Allocation.AllocationTimestamp == nil {
				if resourceclaim.IsCompositeConsumer(binding) {
					// Siblings may still be reading the pending allocation in PreBind.
					result := *update.Status.Allocation
					update.Status.Allocation = &result
				}
				update.Status.Allocation.AllocationTimestamp = &metav1.Time{Time: time.Now()}
			}
		}
		updatedClaim, err := pl.clientset.ResourceV1().ResourceClaims(claim.Namespace).UpdateStatus(ctx, update, metav1.UpdateOptions{})
		if err != nil {
			if allocation != nil {
				return fmt.Errorf("add allocation and reservation to claim %s: %w", klog.KObj(claim), err)
			}
			return fmt.Errorf("add reservation to claim %s: %w", klog.KObj(claim), err)
		}
		claim = updatedClaim
		resourceClaimModified = true
		return nil
	})

	if retryErr != nil {
		return nil, nil, retryErr
	}

	logger.V(5).Info("reserved", "pod", klog.KObj(pod), "node", nodeName, "resourceclaim", klog.Format(claim))

	return claim, prebindSuccessCleanup, nil
}

// A sibling may have persisted the pending allocation while we were binding.
// A different allocation must go through Filter again, even for the same UID.
func checkCompositeAllocation(current, original *resourceapi.ResourceClaim, pending *resourceapi.AllocationResult) error {
	if current.UID != original.UID {
		return fmt.Errorf("claim %s was replaced during binding", klog.KObj(current))
	}
	expected := original.Status.Allocation
	if pending != nil {
		if current.Status.Allocation == nil {
			return nil // This Pod can still publish the pending allocation.
		}
		expected = pending
	}
	if current.Status.Allocation != nil && expected != nil {
		// The first successful PreBind sets the timestamp.
		got := *current.Status.Allocation
		got.AllocationTimestamp = expected.AllocationTimestamp
		if apiequality.Semantic.DeepEqual(&got, expected) {
			return nil
		}
	}
	return fmt.Errorf("claim %s allocation changed during binding", klog.KObj(current))
}

// allocationResultRequiresDRAOptionalNodeOperations checks whether an allocation result
// has any allocated device that specifies SkipNodeOperations.
func allocationResultRequiresDRAOptionalNodeOperations(alloc *resourceapi.AllocationResult) bool {
	if alloc == nil {
		return false
	}
	for _, result := range alloc.Devices.Results {
		if len(result.SkipNodeOperations) > 0 {
			return true
		}
	}
	return false
}

// isClaimReadyForBinding checks whether a given resource claim is
// ready for binding.
// It returns an error if the claim is not ready for binding.
// It returns true if (and only if) all binding conditions are true,
// and no binding failure conditions are true,
// which includes the case that there are no binding conditions.
func (pl *DynamicResources) isClaimReadyForBinding(claim *resourceapi.ResourceClaim) (bool, error) {
	if claim.Status.Allocation == nil {
		return false, nil
	}
	for _, deviceRequest := range claim.Status.Allocation.Devices.Results {
		if len(deviceRequest.BindingConditions) == 0 {
			continue
		}
		deviceStatus := getAllocatedDeviceStatus(claim, &deviceRequest)
		if deviceStatus == nil {
			return false, nil
		}
		for _, cond := range deviceRequest.BindingFailureConditions {
			failedCond := apimeta.FindStatusCondition(deviceStatus.Conditions, cond)
			if failedCond != nil && failedCond.Status == metav1.ConditionTrue {
				return false, fmt.Errorf("%w: claim=%s, reason=%s, message=%q",
					ErrDeviceBindingFailed,
					claim.Name,
					failedCond.Reason,
					failedCond.Message)
			}
		}
		for _, cond := range deviceRequest.BindingConditions {
			if !apimeta.IsStatusConditionTrue(deviceStatus.Conditions, cond) {
				return false, nil
			}
		}
	}
	return true, nil
}

// isClaimTimeout checks whether a given resource claim has
// reached the binding timeout.
// It returns true if the binding timeout is reached.
// It returns false if the binding timeout is not reached.
func (pl *DynamicResources) isClaimTimeout(claim *resourceapi.ResourceClaim) bool {
	if !pl.fts.EnableDRADeviceBindingConditions || !pl.fts.EnableDRAResourceClaimDeviceStatus {
		return false
	}
	if claim.Status.Allocation == nil || claim.Status.Allocation.AllocationTimestamp == nil {
		return false
	}
	// check if the binding timeout is reached
	for _, deviceRequest := range claim.Status.Allocation.Devices.Results {
		if deviceRequest.BindingConditions == nil {
			continue
		}
		if claim.Status.Allocation.AllocationTimestamp.Add(pl.bindingTimeout).Before(time.Now()) {
			return true
		}
	}
	return false
}

// isPodReadyForBinding checks the binding status of devices within the given state claims.
// It returns true if (and only if) all binding conditions are true,
// and no binding failure conditions are true,
// which includes the case when there are no binding conditions.
// It returns an error if any binding failure condition is set.
func (pl *DynamicResources) isPodReadyForBinding(state *stateData, pod *v1.Pod) (bool, error) {
	for claimIndex, previous := range state.claims.all() {
		claim, err := pl.draManager.ResourceClaims().Get(previous.Namespace, previous.Name)
		if err != nil {
			return false, err
		}
		if binding := state.claims.getBinding(claimIndex, pod); claim != previous && resourceclaim.IsCompositeConsumer(binding) {
			if err := checkCompositeAllocation(claim, previous, nil); err != nil {
				return false, err
			}
			if !slices.Contains(claim.Status.ReservedFor, binding) {
				return false, fmt.Errorf("claim %s is no longer reserved for CompositePodGroup %q", klog.KObj(claim), binding.Name)
			}
		}
		state.claims.set(claimIndex, claim)
		ready, err := pl.isClaimReadyForBinding(claim)
		if err != nil {
			return false, err
		}
		if !ready {
			if pl.isClaimTimeout(claim) {
				return false, fmt.Errorf("%w: claim=%s", ErrDeviceBindingTimeout, claim.Name)
			}
			return false, nil
		}
	}
	return true, nil
}

func (pl *DynamicResources) getCompositeSnapshot(namespace, name string) (*schedulingapi.CompositePodGroup, error) {
	if !pl.fts.EnableCompositePodGroup {
		return nil, fmt.Errorf("cannot resolve claims of CompositePodGroup %s/%s when CompositePodGroup is disabled", namespace, name)
	}
	return pl.fh.SnapshotSharedLister().CompositePodGroups().Get(namespace, name)
}

func (pl *DynamicResources) getPodGroupSnapshot(pod *v1.Pod) (*schedulingapi.PodGroup, error) {
	if !pl.fts.EnableDRAWorkloadResourceClaims && !pl.fts.EnableCompositePodGroup {
		return nil, nil
	}
	if pod.Spec.SchedulingGroup == nil || pod.Spec.SchedulingGroup.PodGroupName == nil {
		return nil, nil
	}
	return pl.fh.SnapshotSharedLister().PodGroups().Get(pod.Namespace, *pod.Spec.SchedulingGroup.PodGroupName)
}

// hasBindingConditions checks whether any of the claims in the state
// has binding conditions.
// It returns true if at least one claim has binding conditions.
// It returns false if no claim has binding conditions.
func hasBindingConditions(state *stateData) bool {
	for _, claim := range state.claims.all() {
		if claim.Status.Allocation == nil {
			continue
		}
		for _, device := range claim.Status.Allocation.Devices.Results {
			if len(device.BindingConditions) > 0 {
				return true
			}
		}
	}
	return false
}

// statusUnschedulableAndUnresolvable ensures that there is a log message associated with the
// line where the status originated.
func statusUnschedulableAndUnresolvable(logger klog.Logger, reason string, kv ...interface{}) *fwk.Status {
	if loggerV := logger.V(5); loggerV.Enabled() {
		helper, loggerV := loggerV.WithCallStackHelper()
		helper()
		kv = append(kv, "reason", reason)
		// nolint: logcheck // warns because it cannot check key/values
		loggerV.Info("pod unschedulable", kv...)
	}
	return fwk.NewStatus(fwk.UnschedulableAndUnresolvable, reason)
}

// statusPreemptionMightHelp is like statusUnschedulableAndUnresolvable, but
// returns Unschedulable so that DefaultPreemption evaluates the node.
func statusPreemptionMightHelp(logger klog.Logger, reason string, kv ...interface{}) *fwk.Status {
	if loggerV := logger.V(5); loggerV.Enabled() {
		helper, loggerV := loggerV.WithCallStackHelper()
		helper()
		kv = append(kv, "reason", reason)
		// nolint: logcheck // warns because it cannot check key/values
		loggerV.Info("pod unschedulable, preemption might help", kv...)
	}
	return fwk.NewStatus(fwk.Unschedulable, reason)
}

// statusError ensures that there is a log message associated with the
// line where the error originated.
func statusError(logger klog.Logger, err error, kv ...interface{}) *fwk.Status {
	if loggerV := logger.V(5); loggerV.Enabled() {
		helper, loggerV := loggerV.WithCallStackHelper()
		helper()
		// nolint: logcheck // warns because it cannot check key/values
		loggerV.Error(err, "dynamic resource plugin failed", kv...)
	}
	return fwk.AsStatus(err)
}

func getAllocatedDeviceStatus(claim *resourceapi.ResourceClaim, deviceRequest *resourceapi.DeviceRequestAllocationResult) *resourceapi.AllocatedDeviceStatus {
	for _, device := range claim.Status.Devices {
		if deviceRequest.Device == device.Device && deviceRequest.Driver == device.Driver && deviceRequest.Pool == device.Pool {
			return &device
		}
	}
	return nil
}

// bindingConditionsStatusFormatter implements fmt.Stringer for lazy evaluation of device status formatting.
// This avoids expensive processing when logging is disabled.
type bindingConditionsStatusFormatter struct {
	state       *stateData
	statusLabel string
}

func (d bindingConditionsStatusFormatter) String() string {
	return formatBCStatusOneLine(getBindingConditionsStatusForStatus(d.state, d.statusLabel))
}

// BindingConditionsStatus is a compact per-device summary for BindingConditions logging.
type BindingConditionsStatus struct {
	Driver  string   `json:"driver"`
	Pool    string   `json:"pool"`
	Device  string   `json:"device"`
	Pending []string `json:"pending,omitempty"`
	Failed  []string `json:"failed,omitempty"` // only failure conditions that are true
}

// listBindingConditionsStatus inspects ONE claim and returns a summary per allocated device
// that has BindingConditions.
// - Pending: BindingConditions that are not yet true (or all conditions if device status is missing)
// - Failed: BindingFailureConditions that are true
func listBindingConditionsStatus(claim *resourceapi.ResourceClaim) []BindingConditionsStatus {
	if claim == nil || claim.Status.Allocation == nil {
		return nil
	}

	var out []BindingConditionsStatus
	for _, res := range claim.Status.Allocation.Devices.Results {
		if len(res.BindingConditions) == 0 {
			continue
		}

		sum := BindingConditionsStatus{
			Driver: res.Driver,
			Pool:   res.Pool,
			Device: res.Device,
		}

		ds := getAllocatedDeviceStatus(claim, &res)
		if ds == nil {
			// No status yet => all BindingConditions are pending.
			sum.Pending = append(sum.Pending, res.BindingConditions...)
			out = append(out, sum)
			continue
		}

		// Failed conditions that are true.
		for _, c := range res.BindingFailureConditions {
			if apimeta.IsStatusConditionTrue(ds.Conditions, c) {
				sum.Failed = append(sum.Failed, c)
			}
		}

		// Pending conditions: those not yet true.
		for _, c := range res.BindingConditions {
			if !apimeta.IsStatusConditionTrue(ds.Conditions, c) {
				sum.Pending = append(sum.Pending, c)
			}
		}

		out = append(out, sum)
	}

	return out
}

// getBindingConditionsStatusForStatus selects which devices to log across ALL claims in the state.
func getBindingConditionsStatusForStatus(state *stateData, statusLabel string) []BindingConditionsStatus {
	var out []BindingConditionsStatus
	for _, claim := range state.claims.all() {
		for _, s := range listBindingConditionsStatus(claim) {
			switch statusLabel {
			case schedmetrics.BindingConditionsStatusSuccess:
				// success: show all BC devices
				if len(s.Failed) == 0 && len(s.Pending) == 0 {
					out = append(out, s)
				}
			case schedmetrics.BindingConditionsStatusFailed:
				// failure: only devices that have at least one failure condition true
				if len(s.Failed) > 0 {
					out = append(out, BindingConditionsStatus{
						Driver: s.Driver,
						Pool:   s.Pool,
						Device: s.Device,
						Failed: append([]string(nil), s.Failed...),
					})
				}

			case schedmetrics.BindingConditionsStatusTimeout:
				// timeout/error: only devices still pending, and not failed
				if len(s.Pending) > 0 && len(s.Failed) == 0 {
					out = append(out, s)
				}

			default:
				// Treat unknown like timeout/error
				if len(s.Pending) > 0 && len(s.Failed) == 0 {
					out = append(out, s)
				}
			}
		}
	}
	return out
}

// formatBCStatusOneLine formats the selected devices into a single log-friendly line.
func formatBCStatusOneLine(devs []BindingConditionsStatus) string {
	if len(devs) == 0 {
		return ""
	}
	parts := make([]string, 0, len(devs))
	for _, d := range devs {
		base := fmt.Sprintf("<driver=%s, pool=%s> %s", d.Driver, d.Pool, d.Device)
		if len(d.Failed) > 0 {
			base += fmt.Sprintf(" failed=[%s]", strings.Join(d.Failed, ","))
		}
		if len(d.Pending) > 0 {
			base += fmt.Sprintf(" pending=[%s]", strings.Join(d.Pending, ","))
		}
		parts = append(parts, base)
	}
	return strings.Join(parts, "; ")
}

// nodeSelectorFromAllocation returns a NodeSelector for the given allocation,
// or nil if the allocation has no NodeSelector (meaning available on all nodes).
func nodeSelectorFromAllocation(allocation *resourceapi.AllocationResult) (*nodeaffinity.NodeSelector, error) {
	if allocation.NodeSelector == nil {
		return nil, nil
	}
	return nodeaffinity.NewNodeSelector(allocation.NodeSelector)
}
