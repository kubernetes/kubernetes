/*
Copyright 2025 The Kubernetes Authors.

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

package allocation

import (
	"cmp"
	"context"
	"path/filepath"
	"slices"
	"sync"
	"time"

	v1 "k8s.io/api/core/v1"
	apiequality "k8s.io/apimachinery/pkg/api/equality"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/client-go/tools/record"
	resourcehelper "k8s.io/component-helpers/resource"
	"k8s.io/klog/v2"
	podutil "k8s.io/kubernetes/pkg/api/v1/pod"
	v1qos "k8s.io/kubernetes/pkg/apis/core/v1/helper/qos"
	"k8s.io/kubernetes/pkg/features"
	"k8s.io/kubernetes/pkg/kubelet/allocation/state"
	"k8s.io/kubernetes/pkg/kubelet/config"
	"k8s.io/kubernetes/pkg/kubelet/events"
	"k8s.io/kubernetes/pkg/kubelet/lifecycle"
	"k8s.io/kubernetes/pkg/kubelet/metrics"
	"k8s.io/kubernetes/pkg/kubelet/status"
)

// podStatusManagerStateFile is the file name where status manager stores its state
const (
	allocatedPodsStateFile = "allocated_pods_state"

	initialRetryDelay = 30 * time.Second
	retryDelay        = 3 * time.Minute

	TriggerReasonPodResized          = "pod_resized"
	TriggerReasonPodUpdated          = "pod_updated"
	TriggerReasonPodsAdded           = "pods_added"
	TriggerReasonPodsRemoved         = "pods_removed"
	TriggerReasonPodTerminated       = "pod_terminated"
	TriggerReasonNodeCapacityChanged = "node_capacity_changed"

	triggerReasonPeriodic = "periodic_retry"
)

// AllocationManager tracks pod resource allocations.
type Manager interface {
	// GetContainerResourceAllocation returns the AllocatedResources value for the container
	GetContainerResourceAllocation(podUID types.UID, containerName string) (v1.ResourceRequirements, bool)

	// GetPodLevelResourceAllocation returns the AllocatedResources value for the container
	GetPodLevelResourceAllocation(podUID types.UID) (*v1.ResourceRequirements, bool)

	// UpdatePodFromAllocation returns the pod as it is allocated, and whether a change to a
	// field that is gated on allocation is pending. Callers must not mutate the returned pod.
	UpdatePodFromAllocation(pod *v1.Pod) (*v1.Pod, bool)

	// GetAllocatedPod returns the pod as it is allocated without running a DeepEqual check
	// for whether a gated change is pending, and the generation of the allocation (0 if unknown).
	// Callers must not mutate the returned pod.
	GetAllocatedPod(pod *v1.Pod) (*v1.Pod, int64)

	// SetAllocatedPod checkpoints the allocation for a pod, including its generation.
	SetAllocatedPod(logger klog.Logger, allocatedPod *v1.Pod) error

	// AddPodAdmitHandlers adds the admit handlers to the allocation manager.
	// TODO: See if we can remove this and just add them in the allocation manager constructor.
	AddPodAdmitHandlers(handlers lifecycle.PodAdmitHandlers)

	// AddPod checks if a pod can be admitted. If so, it admits the pod and updates the allocation.
	// The function returns a boolean value indicating whether the pod
	// can be admitted, a brief single-word reason and a message explaining why
	// the pod cannot be admitted.
	// allocatedPods should represent the pods that have already been admitted, along with their
	// admitted (allocated) resources.
	AddPod(ctx context.Context, activePods []*v1.Pod, pod *v1.Pod) (ok bool, reason, message string)

	// RemovePod removes any stored state for the given pod UID.
	RemovePod(logger klog.Logger, uid types.UID)

	// RemoveOrphanedPods removes the stored state for any pods not included in the set of remaining pods.
	RemoveOrphanedPods(remainingPods sets.Set[types.UID])

	// Run starts the allocation manager. This is currently only used to handle periodic retry of
	// pending allocations.
	Run(ctx context.Context)

	// PushPendingAllocation queues a pod with a pending allocation request for later reevaluation.
	PushPendingAllocation(logger klog.Logger, uid types.UID)

	// HasPendingAllocations returns whether there are currently any pending allocations.
	HasPendingAllocations() bool

	// RetryPendingAllocations retries all pending allocations.
	RetryPendingAllocations(ctx context.Context, trigger string)

	// HasPodAllocatedResources returns whether a pod has been allocated resources.
	HasPodAllocatedResources(podUID types.UID) bool

	// GetAllocatedPods returns all active pods with their allocated resources.
	GetAllocatedPods() []*v1.Pod
}

// PodProvider is the subset of Kubelet methods the allocation manager depends on.
type PodProvider interface {
	GetActivePods() []*v1.Pod
	GetPodByUID(types.UID) (*v1.Pod, bool)
	IsPodTerminatingOrTerminal(*v1.Pod) bool
	ResetContainerBackoff(*v1.Pod, *v1.Container)
	SyncPodNow(ctx context.Context, pod *v1.Pod)
}

type manager struct {
	allocated state.State

	admitHandlers lifecycle.PodAdmitHandlers
	statusManager status.Manager
	sourcesReady  config.SourcesReady

	ticker      *time.Ticker
	podProvider PodProvider

	allocationMutex            sync.Mutex
	podsWithPendingAllocations []types.UID

	recorder record.EventRecorderLogger
}

func NewManager(checkpointDirectory string,
	statusManager status.Manager,
	podProvider PodProvider,
	sourcesReady config.SourcesReady,
	recorder record.EventRecorderLogger,
	logger klog.Logger,
) Manager {
	return &manager{
		allocated: newStateImpl(logger, checkpointDirectory, allocatedPodsStateFile),

		statusManager: statusManager,
		admitHandlers: lifecycle.PodAdmitHandlers{},
		sourcesReady:  sourcesReady,

		ticker:      time.NewTicker(initialRetryDelay),
		podProvider: podProvider,
		recorder:    recorder,
	}
}

func newStateImpl(logger klog.Logger, checkpointDirectory, checkpointName string) state.State {
	stateImpl, err := state.NewStateCheckpoint(logger, checkpointDirectory, checkpointName, nil)
	if err != nil {
		// This is a critical, non-recoverable failure.
		logger.Error(err, "Failed to initialize allocation checkpoint manager",
			"checkpointPath", filepath.Join(checkpointDirectory, checkpointName))
		panic(err)
	}

	return stateImpl
}

// NewInMemoryManager returns an allocation manager that doesn't persist state.
// For testing purposes only!
func NewInMemoryManager(
	logger klog.Logger,
	statusManager status.Manager,
	podProvider PodProvider,
	sourcesReady config.SourcesReady,
	recorder record.EventRecorderLogger,
) Manager {
	return &manager{
		allocated: state.NewStateMemory(logger, nil, nil),

		statusManager: statusManager,
		admitHandlers: lifecycle.PodAdmitHandlers{},
		sourcesReady:  sourcesReady,

		ticker:      time.NewTicker(initialRetryDelay),
		podProvider: podProvider,
		recorder:    recorder,
	}
}

func (m *manager) Run(ctx context.Context) {
	// Start a goroutine to periodically check for pending allocations and process them if needed.
	go func() {
		logger := klog.FromContext(ctx)
		for {
			select {
			case <-m.ticker.C:
				successfulAllocations := m.retryPendingAllocations(ctx, triggerReasonPeriodic)
				for _, po := range successfulAllocations {
					logger.Info("Successfully retried allocation after timeout", "pod", klog.KObj(po))
				}
			case <-ctx.Done():
				m.ticker.Stop()
				return
			}
		}
	}()
}

func (m *manager) RetryPendingAllocations(ctx context.Context, trigger string) {
	m.retryPendingAllocations(ctx, trigger)
}

func (m *manager) retryPendingAllocations(ctx context.Context, trigger string) []*v1.Pod {
	logger := klog.FromContext(ctx)
	m.allocationMutex.Lock()
	defer m.allocationMutex.Unlock()

	if !m.sourcesReady.AllReady() {
		logger.V(4).Info("Skipping evaluation of pending allocations; sources are not ready")
		m.ticker.Reset(initialRetryDelay)
		return nil
	}

	m.ticker.Reset(retryDelay)

	var newPendingAllocations []types.UID
	var successfulAllocations []*v1.Pod

	// Retry all pending allocations.
	// TODO: Retry each allocation based on the type of its rejection: transient rejections with
	// backoff, resource shortages when resources are freed, and blocked rejections when the
	// state they depend on changes (such as node conditions, node shutdown, or device plugin
	// registration). Keep the periodic retry only as a fallback.
	for _, uid := range m.podsWithPendingAllocations {
		pod, found := m.podProvider.GetPodByUID(uid)
		if !found {
			logger.V(4).Info("Pod not found; removing from pending allocations", "podUID", uid)
			continue
		}

		oldResizeStatus := m.statusManager.GetPodResizeConditions(uid)
		// The pod may have started terminating after its allocation was queued.
		if m.podProvider.IsPodTerminatingOrTerminal(pod) {
			logger.V(4).Info("Pod is terminating or terminal; removing from pending allocations", "pod", klog.KObj(pod))
			m.statusManager.ClearPodResizePendingCondition(uid, metrics.DeferredResizeResolutionTerminated)
			if !apiequality.Semantic.DeepEqual(oldResizeStatus, m.statusManager.GetPodResizeConditions(uid)) {
				m.podProvider.SyncPodNow(ctx, pod)
			}
			continue
		}

		isDeferred := m.statusManager.IsPodResizeDeferred(uid)

		result, allocated, err := m.handlePendingAllocation(ctx, pod)
		switch {
		case err != nil:
			logger.Error(err, "Failed to handle pending pod allocation", "pod", klog.KObj(pod))
			newPendingAllocations = append(newPendingAllocations, uid)
		case !result.Admit && result.RejectionType == lifecycle.RejectionInfeasible:
			logger.V(4).Info("Pod allocation is infeasible", "pod", klog.KObj(pod))
		case !result.Admit:
			logger.V(4).Info("Pod allocation is deferred; will reevaluate later", "pod", klog.KObj(pod))
			newPendingAllocations = append(newPendingAllocations, uid)
		default:
			logger.V(4).Info("Pod allocation successfully updated", "pod", klog.KObj(pod))
			// TODO: Non-resize rejections are still marked Deferred or Infeasible under the
			// PodResizePending condition when DynamicContainers or DynamicNodeLocalEphemeralVolumes
			// is enabled; revisit how non-resize allocation rejections are reported.
			if allocated {
				successfulAllocations = append(successfulAllocations, pod)
				if isDeferred {
					metrics.PodDeferredAcceptedResizes.WithLabelValues(trigger).Inc()
				}
			}
		}

		// If the pod resize status has changed or SchedulerEvaluationCompleted needs to be cleared,
		// trigger a pod sync to update the pod status.
		newResizeStatus := m.statusManager.GetPodResizeConditions(uid)
		if allocated || !apiequality.Semantic.DeepEqual(oldResizeStatus, newResizeStatus) || m.statusManager.ShouldClearSchedulerEvaluationCompleted(uid) {
			m.podProvider.SyncPodNow(ctx, pod)
		}
	}

	m.podsWithPendingAllocations = newPendingAllocations
	return successfulAllocations
}

func (m *manager) PushPendingAllocation(logger klog.Logger, uid types.UID) {
	m.allocationMutex.Lock()
	defer m.allocationMutex.Unlock()

	if slices.Contains(m.podsWithPendingAllocations, uid) {
		// Pod is already in the pending allocations queue.
		return
	}

	// Add the pod to the pending allocations list and sort by priority.
	m.podsWithPendingAllocations = append(m.podsWithPendingAllocations, uid)
	m.sortPendingAllocations(logger)
}

// sortPendingAllocations sorts the list of pending allocations:
// - First, prioritizing allocations that do not increase requests.
// - Second, based on the pod's PriorityClass.
// - Third, prioritizing pods that can preempt over PreemptNever pods (when InPlacePodVerticalScalingSchedulerPreemption is enabled).
// - Fourth, based on the pod's QoS class.
// - Last, prioritizing allocations that have been in the deferred state the longest.
func (m *manager) sortPendingAllocations(logger klog.Logger) {
	var pendingPods []*v1.Pod
	for _, uid := range m.podsWithPendingAllocations {
		pod, found := m.podProvider.GetPodByUID(uid)
		if !found {
			logger.V(4).Info("Pod not found; removing from pending allocations", "podUID", uid)
			continue
		}
		pendingPods = append(pendingPods, pod)
	}

	slices.SortFunc(pendingPods, func(firstPod, secondPod *v1.Pod) int {
		// First, resizes that don't increase requests will be prioritized.
		// These resizes are expected to always succeed.
		firstPodIncreasing := m.isResizeIncreasingRequests(firstPod)
		secondPodIncreasing := m.isResizeIncreasingRequests(secondPod)
		if !firstPodIncreasing {
			return -1
		}
		if !secondPodIncreasing {
			return 1
		}

		// Second, pods with a higher PriorityClass will be prioritized.
		firstPodPriority := int32(0)
		if firstPod.Spec.Priority != nil {
			firstPodPriority = *firstPod.Spec.Priority
		}
		secondPodPriority := int32(0)
		if secondPod.Spec.Priority != nil {
			secondPodPriority = *secondPod.Spec.Priority
		}
		if firstPodPriority > secondPodPriority {
			return -1
		}
		if secondPodPriority > firstPodPriority {
			return 1
		}

		// Third, prioritize pods eligible to preempt over PreemptNever pods so a pod that preempted
		// lower-priority victims to free node capacity isn't jumped by an equal-priority PreemptNever pod.
		if utilfeature.DefaultFeatureGate.Enabled(features.InPlacePodVerticalScalingSchedulerPreemption) {
			firstNeverPreempts := firstPod.Spec.PreemptionPolicy != nil && *firstPod.Spec.PreemptionPolicy == v1.PreemptNever
			secondNeverPreempts := secondPod.Spec.PreemptionPolicy != nil && *secondPod.Spec.PreemptionPolicy == v1.PreemptNever
			if !firstNeverPreempts && secondNeverPreempts {
				return -1
			}
			if firstNeverPreempts && !secondNeverPreempts {
				return 1
			}
		}

		// Fourth, pods with a higher QoS class will be prioritized, where guaranteed > burstable.
		// Best effort pods don't have resource requests or limits, so we don't need to consider them here.
		firstPodQOS := v1qos.GetPodQOS(firstPod)
		secondPodQOS := v1qos.GetPodQOS(secondPod)
		if firstPodQOS == v1.PodQOSGuaranteed && secondPodQOS != v1.PodQOSGuaranteed {
			return -1
		}
		if secondPodQOS == v1.PodQOSGuaranteed && firstPodQOS != v1.PodQOSGuaranteed {
			return 1
		}

		// If all else is the same, resize requests that have been pending longer will be
		// evaluated first.
		var firstPodLastTransitionTime *metav1.Time
		firstPodResizeConditions := m.statusManager.GetPodResizeConditions(firstPod.UID)
		for _, c := range firstPodResizeConditions {
			if c.Type == v1.PodResizePending {
				firstPodLastTransitionTime = &c.LastTransitionTime
			}
		}
		var secondPodLastTransitionTime *metav1.Time
		secondPodResizeConditions := m.statusManager.GetPodResizeConditions(secondPod.UID)
		for _, c := range secondPodResizeConditions {
			if c.Type == v1.PodResizePending {
				secondPodLastTransitionTime = &c.LastTransitionTime
			}
		}
		if firstPodLastTransitionTime == nil {
			return 1
		}
		if secondPodLastTransitionTime == nil {
			return -1
		}
		if firstPodLastTransitionTime.Before(secondPodLastTransitionTime) {
			return -1
		}
		return 1
	})

	m.podsWithPendingAllocations = make([]types.UID, len(pendingPods))
	for i, pod := range pendingPods {
		m.podsWithPendingAllocations[i] = pod.UID
	}
}

// isResizeIncreasingRequests returns true if any of the resource requests are increasing.
func (m *manager) isResizeIncreasingRequests(pod *v1.Pod) bool {
	allocatedPod, updated := m.UpdatePodFromAllocation(pod)
	if !updated {
		return false
	}

	opts := resourcehelper.PodResourcesOptions{
		SkipPodLevelResources:            !utilfeature.DefaultFeatureGate.Enabled(features.PodLevelResources),
		UseExtraNodeAllocatableResources: utilfeature.DefaultFeatureGate.Enabled(features.DRANodeAllocatableResources),
	}
	oldRequest := resourcehelper.PodRequests(allocatedPod, opts)
	newRequest := resourcehelper.PodRequests(pod, opts)

	return newRequest.Memory().Cmp(*oldRequest.Memory()) > 0 ||
		newRequest.Cpu().Cmp(*oldRequest.Cpu()) > 0
}

func (m *manager) HasPendingAllocations() bool {
	m.allocationMutex.Lock()
	defer m.allocationMutex.Unlock()

	return len(m.podsWithPendingAllocations) > 0
}

// GetContainerResourceAllocation returns the last checkpointed AllocatedResources values
// If checkpoint manager has not been initialized, it returns nil, false
func (m *manager) GetContainerResourceAllocation(podUID types.UID, containerName string) (v1.ResourceRequirements, bool) {
	return m.allocated.GetContainerResources(podUID, containerName)
}

// GetPodLevelResourceAllocation returns the last checkpointed AllocatedResources values
// If checkpoint manager has not been initialized, it returns nil, false
func (m *manager) GetPodLevelResourceAllocation(podUID types.UID) (*v1.ResourceRequirements, bool) {
	return m.allocated.GetPodLevelResources(podUID)
}

// UpdatePodFromAllocation returns the pod as it is allocated, and whether a change to a
// field that is gated on allocation is pending. Callers must not mutate the returned pod.
//
// Pod spec fields are either:
//   - passthrough: they take effect as soon as they change in the pod, e.g. tolerations.
//   - gated on allocation: they take their allocated value, so that a change only takes effect once it is
//     allocated (admitted and checkpointed). Probe-only changes to a container can be allocated
//     independently when another container's update is pending.
//   - immutable fields: they are classified as 'gated on allocation' too, since which value they take then does
//     not matter, and this requires fewer changes as we make more fields mutable over time.
//
// The allocated pod is the stored pod, with only the passthrough fields copied from the pod, so a
// change is pending when it differs from the pod. A new PodSpec or Container field has to be
// classified in TestUpdatePodFromAllocationFieldClassification, which makes it explicit which of the
// two it is.
//
// Pods migrated from a V1 checkpoint only have their resources until they are added again, so for
// them those resources are overlaid onto the pod instead, and only a change to them can be pending.
func (m *manager) UpdatePodFromAllocation(pod *v1.Pod) (*v1.Pod, bool) {
	allocatedPod, _ := m.getAllocatedPod(pod)
	if allocatedPod == pod {
		return pod, false
	}
	// The passthrough fields have the same value in both specs by now, so only a gated field can
	// make them differ.
	if apiequality.Semantic.DeepEqual(&pod.Spec, &allocatedPod.Spec) {
		return pod, false
	}
	return allocatedPod, true
}

// GetAllocatedPod returns the pod as it is allocated without running a DeepEqual check
// for whether a gated change is pending, and the generation of the allocation (0 if unknown), from
// the same read of the allocation. Callers must not mutate the returned pod.
func (m *manager) GetAllocatedPod(pod *v1.Pod) (*v1.Pod, int64) {
	return m.getAllocatedPod(pod)
}

func (m *manager) getAllocatedPod(pod *v1.Pod) (*v1.Pod, int64) {
	if pod == nil {
		return nil, 0
	}

	allocated, ok := m.allocated.GetPodReadOnly(pod.UID)
	if !ok {
		return pod, 0
	}

	// TODO: Remove in v1.39 when the V1 checkpoint format is no longer supported (see migrateV1ToV2).
	if state.IsMigratedFromV1(allocated) {
		updated, _ := state.UpdatePodFromV1(pod, allocated)
		return updated, allocated.Generation
	}

	result := *pod
	result.Spec = allocated.Spec
	copyPassthroughFields(&result.Spec, &pod.Spec)
	return &result, allocated.Generation
}

// copyPassthroughFields sets the fields of spec that take effect as soon as they change in the pod
// to their values in desired.
func copyPassthroughFields(spec, desired *v1.PodSpec) {
	spec.ActiveDeadlineSeconds = desired.ActiveDeadlineSeconds
	spec.Tolerations = desired.Tolerations
	spec.TerminationGracePeriodSeconds = desired.TerminationGracePeriodSeconds
	spec.EphemeralContainers = desired.EphemeralContainers
	if !utilfeature.DefaultFeatureGate.Enabled(features.DynamicContainers) {
		spec.Containers = copyImages(spec.Containers, desired.Containers)
		spec.InitContainers = copyImages(spec.InitContainers, desired.InitContainers)
	}
}

// copyImages returns containers with each container's image set to the one of the container with
// the same name in desired, cloning the slice only if an image differs so stored read-only slices
// are not mutated in place.
func copyImages(containers, desired []v1.Container) []v1.Container {
	cloned := false
	for i := range containers {
		for j := range desired {
			if desired[j].Name == containers[i].Name {
				if desired[j].Image != containers[i].Image {
					if !cloned {
						containers = slices.Clone(containers)
						cloned = true
					}
					containers[i].Image = desired[j].Image
				}
				break
			}
		}
	}
	return containers
}

// HasPodAllocatedResources returns whether a pod has been allocated resources.
func (m *manager) HasPodAllocatedResources(podUID types.UID) bool {
	return m.allocated.HasPod(podUID)
}

// SetAllocatedPod checkpoints the allocation for a pod
func (m *manager) SetAllocatedPod(logger klog.Logger, pod *v1.Pod) error {
	return m.allocated.SetPod(logger, pod)
}

func (m *manager) AddPodAdmitHandlers(handlers lifecycle.PodAdmitHandlers) {
	for _, a := range handlers {
		m.admitHandlers.AddPodAdmitHandler(a)
	}
}

func (m *manager) AddPod(ctx context.Context, activePods []*v1.Pod, pod *v1.Pod) (bool, string, string) {
	logger := klog.FromContext(ctx)
	m.allocationMutex.Lock()
	defer m.allocationMutex.Unlock()

	// To handle kubelet restarts, test pod admissibility using AllocatedResources values
	// (for cpu & memory) from checkpoint store. If found, that is the source of truth.
	pod, pending := m.UpdatePodFromAllocation(pod)

	// Check if we can admit the pod; if so, update the allocation.
	allocatedPods := slices.DeleteFunc(m.getAllocatedPods(activePods), func(p *v1.Pod) bool { return p.UID == pod.UID })
	result := m.canAdmitPod(ctx, &lifecycle.PodAdmitAttributes{
		Pod:       pod,
		OtherPods: allocatedPods,
		Operation: lifecycle.AddOperation,
	})

	if result.Admit {
		// On a kubelet restart, the pod is admitted again as it was allocated, so keep the generation
		// it was allocated at rather than that of a newer change that may still be pending. If that
		// generation wasn't recorded and a change is pending, it stays unknown.
		var generation int64
		if allocated, ok := m.allocated.GetPodReadOnly(pod.UID); ok {
			generation = allocated.Generation
		}
		if generation == 0 && !pending {
			generation = pod.Generation
		}
		if generation != pod.Generation {
			allocatedPod := *pod
			allocatedPod.Generation = generation
			pod = &allocatedPod
		}
		// Checkpoint the resource values at which the Pod has been admitted or resized.
		if err := m.SetAllocatedPod(logger, pod); err != nil {
			// TODO(vinaykul,InPlacePodVerticalScaling): Can we recover from this in some way? Investigate
			logger.Error(err, "SetPodAllocation failed", "pod", klog.KObj(pod))
		}
	}

	return result.Admit, result.Reason, result.Message
}

func (m *manager) RemovePod(logger klog.Logger, uid types.UID) {
	if err := m.allocated.RemovePod(logger, uid); err != nil {
		// If the deletion fails, it will be retried by RemoveOrphanedPods, so we can safely ignore the error.
		logger.V(3).Info("Failed to delete pod allocation", "podUID", uid, "err", err)
	}
}

func (m *manager) RemoveOrphanedPods(remainingPods sets.Set[types.UID]) {
	m.allocated.RemoveOrphanedPods(remainingPods)
}

// handlePendingAllocation tries to allocate the pending changes of the pod. It returns the admission
// result of the changes, which admits the pod if no changes remain pending, and whether the
// allocation was updated.
func (m *manager) handlePendingAllocation(ctx context.Context, pod *v1.Pod) (lifecycle.PodAdmitResult, bool, error) {
	logger := klog.FromContext(ctx)
	allocatedPod, generation := m.GetAllocatedPod(pod)
	if apiequality.Semantic.DeepEqual(&pod.Spec, &allocatedPod.Spec) {
		// Desired resources == allocated resources. Pod allocation does not need to be updated.
		m.statusManager.ClearPodResizePendingCondition(pod.UID, metrics.DeferredResizeResolutionReverted)
		return lifecycle.PodAdmitResult{Admit: true}, false, nil
	}

	containerResizeRequested := isContainerResizeRequested(pod, allocatedPod)
	podResizeRequested := isPodResizeRequested(pod, allocatedPod)
	resizeRequested := containerResizeRequested || podResizeRequested || IsMemoryBackedVolumeResizeRequested(pod, allocatedPod)
	dynamicContainers := utilfeature.DefaultFeatureGate.Enabled(features.DynamicContainers)
	dynamicVolumes := utilfeature.DefaultFeatureGate.Enabled(features.DynamicNodeLocalEphemeralVolumes)
	if !resizeRequested && !dynamicContainers && !dynamicVolumes {
		m.statusManager.ClearPodResizePendingCondition(pod.UID, metrics.DeferredResizeResolutionReverted)
	}

	// Desired pod != allocated pod. Can we update the allocation to the desired pod?
	allocatedPods := slices.DeleteFunc(m.getAllocatedPods(m.podProvider.GetActivePods()), func(p *v1.Pod) bool { return p.UID == pod.UID })
	attrs := &lifecycle.PodAdmitAttributes{
		Pod:       pod,
		OtherPods: allocatedPods,
		Operation: lifecycle.UpdateOperation,
		Update: &lifecycle.PodUpdate{
			AllocatedPod: allocatedPod,
			Resize:       resizeRequested,
		},
	}
	result, err := m.admitAndCheckpoint(ctx, attrs)
	if err != nil {
		return lifecycle.PodAdmitResult{}, false, err
	}
	if result.Admit {
		resolution := metrics.DeferredResizeResolutionAccepted
		if !resizeRequested {
			// Any resize that was pending has been reverted, even if other changes were allocated.
			resolution = metrics.DeferredResizeResolutionReverted
		}
		m.statusManager.ClearPodResizePendingCondition(pod.UID, resolution)
		if resizeRequested {
			if _, started := m.statusManager.SetPodResizeInProgressCondition(pod.UID, "", "", pod.Generation); started {
				msg := events.PodResizeStartedMsg(logger, pod, pod.Generation)
				m.recorder.WithLogger(logger).Eventf(pod, v1.EventTypeNormal, events.ResizeStarted, "%s", msg)
			}
		}
		return result, true, nil
	}

	// With DynamicContainers or DynamicNodeLocalEphemeralVolumes, a blocked change that isn't a
	// resize (e.g. an image update, adding a container without resources, or a dynamic volume
	// change) is reported too, so that it doesn't go unnoticed.
	// TODO(KEP-5972): Revisit reporting blocked changes that aren't resizes as PodResizePending.
	// TODO(KEP-6395): Also report rejected dynamic volume changes (e.g. by NodeDeclaredFeatures
	// when DynamicNodeLocalEphemeralVolumes is disabled), and revisit reporting non-resize changes
	// as PodResizePending.
	if resizeRequested || dynamicContainers || dynamicVolumes {
		// TODO: Distinguish resource shortages, which scheduler preemption can resolve, from other
		// deferred rejections in the pod status.
		reason := v1.PodReasonDeferred
		if result.RejectionType == lifecycle.RejectionInfeasible {
			reason = v1.PodReasonInfeasible
			// podResizesAdmitHandler counts its own rejections with a more specific reason.
			if resizeRequested && result.Reason != v1.PodReasonInfeasible {
				recordInfeasibleResize(result.Reason, containerResizeRequested, podResizeRequested)
			}
		}
		if m.statusManager.SetPodResizePendingCondition(pod.UID, reason, result.Message, pod.Generation) {
			eventType := events.ResizeDeferred
			if reason == v1.PodReasonInfeasible {
				eventType = events.ResizeInfeasible
			}
			msg := events.PodResizePendingMsg(logger, pod, result.Reason, result.Message, pod.Generation)
			m.recorder.WithLogger(logger).Eventf(pod, v1.EventTypeWarning, eventType, "%s", msg)
		}
		if result.RejectionType == lifecycle.RejectionResourceShortage {
			m.statusManager.ClearSchedulerEvaluationCompletedCondition(pod.UID)
		}
	}

	if utilfeature.DefaultFeatureGate.Enabled(features.MutableContainerProbes) {
		if candidate := independentProbeUpdate(allocatedPod, pod); candidate != nil {
			// The remaining changes are still pending. Keep the last fully allocated
			// generation and report the original rejection even if probes can advance.
			candidate.Generation = generation
			probes, err := m.admitAndCheckpoint(ctx, &lifecycle.PodAdmitAttributes{
				Pod:       candidate,
				OtherPods: allocatedPods,
				Operation: lifecycle.UpdateOperation,
				Update:    &lifecycle.PodUpdate{AllocatedPod: allocatedPod},
			})
			return result, probes.Admit, err
		}
	}
	return result, false, nil
}

func (m *manager) admitAndCheckpoint(ctx context.Context, attrs *lifecycle.PodAdmitAttributes) (lifecycle.PodAdmitResult, error) {
	outcome := lifecycle.AdmitFailure
	defer func() { m.completeAdmit(ctx, attrs, outcome) }()
	result := m.canAdmitPod(ctx, attrs)
	if !result.Admit {
		return result, nil
	}
	if err := m.SetAllocatedPod(klog.FromContext(ctx), attrs.Pod); err != nil {
		return lifecycle.PodAdmitResult{}, err
	}
	outcome = lifecycle.AdmitSuccess
	if utilfeature.DefaultFeatureGate.Enabled(features.MutableContainerProbes) {
		for pair := range podutil.ContainerPairs(attrs.Pod, attrs.Update.AllocatedPod, podutil.Containers|podutil.InitContainers) {
			if pair.Old == nil || pair.New == nil {
				continue
			}
			if !apiequality.Semantic.DeepEqual(pair.New.LivenessProbe, pair.Old.LivenessProbe) ||
				!apiequality.Semantic.DeepEqual(pair.New.StartupProbe, pair.Old.StartupProbe) {
				m.podProvider.ResetContainerBackoff(attrs.Pod, pair.New)
			}
		}
	}
	return result, nil
}

// independentProbeUpdate keeps probes intended for a pending image or resource
// change together with that change, without blocking other containers' probes.
func independentProbeUpdate(allocated, desired *v1.Pod) *v1.Pod {
	candidate := *allocated
	candidate.Spec.Containers = slices.Clone(allocated.Spec.Containers)
	candidate.Spec.InitContainers = slices.Clone(allocated.Spec.InitContainers)
	for pair := range podutil.ContainerPairs(desired, &candidate, podutil.Containers|podutil.InitContainers) {
		if pair.Old == nil || pair.New == nil {
			continue
		}
		c := *pair.Old
		c.LivenessProbe = pair.New.LivenessProbe
		c.ReadinessProbe = pair.New.ReadinessProbe
		c.StartupProbe = pair.New.StartupProbe
		if apiequality.Semantic.DeepEqual(&c, pair.New) {
			*pair.Old = c
		}
	}
	if apiequality.Semantic.DeepEqual(&candidate.Spec, &allocated.Spec) || apiequality.Semantic.DeepEqual(&candidate.Spec, &desired.Spec) {
		return nil
	}
	return &candidate
}

func containerHasResources(c *v1.Container) bool {
	return len(c.Resources.Requests) > 0 || len(c.Resources.Limits) > 0
}

// isPodResizeRequested returns whether the desired pod asks for a change to its pod-level resources.
func isPodResizeRequested(desired, allocated *v1.Pod) bool {
	return !apiequality.Semantic.DeepEqual(desired.Spec.Resources, allocated.Spec.Resources)
}

// isContainerResizeRequested returns whether the desired pod asks for a change to the resources of
// its containers. With DynamicContainers, adding or removing a main container that has resources is
// a container resize too.
func isContainerResizeRequested(desired, allocated *v1.Pod) bool {
	// TODO(KEP-5972): Report rejected container additions and removals (e.g. by NodeDeclaredFeatures
	// when DynamicContainers is disabled) as PodResizePending, and consider classifying them as
	// resizes only when the effective pod-level resources change. The add/remove constraints (swap,
	// exclusive CPU/memory) must move out of the resize-gated admission path first.
	dynamicContainers := utilfeature.DefaultFeatureGate.Enabled(features.DynamicContainers)
	for pair := range podutil.ContainerPairs(desired, allocated, podutil.InitContainers|podutil.Containers) {
		if pair.New != nil && pair.Old != nil {
			if !apiequality.Semantic.DeepEqual(pair.New.Resources, pair.Old.Resources) {
				return true
			}
		} else if dynamicContainers && containerHasResources(cmp.Or(pair.New, pair.Old)) {
			// The container was added or removed.
			return true
		}
	}
	return false
}

// canAdmitPod determines if a pod can be admitted, and gives a reason if it
// cannot. If any handler rejects, the pod is rejected. A pod add stops at the
// first rejection. A pod update stops at the first infeasible rejection, but
// otherwise keeps consulting the remaining handlers in dry run and returns the
// rejection with the highest rejection type.
func (m *manager) canAdmitPod(ctx context.Context, attrs *lifecycle.PodAdmitAttributes) lifecycle.PodAdmitResult {
	logger := klog.FromContext(ctx)

	var rejection *lifecycle.PodAdmitResult
	for _, podAdmitHandler := range m.admitHandlers {
		if rejection != nil {
			// A rejected new pod is rejected for good, so its rejection type is unused. Consulting
			// more handlers would only run side effects, such as preemption or resource
			// allocation, for a pod that won't be admitted anyway. An infeasible update rejection
			// can't be outranked.
			if attrs.Operation != lifecycle.UpdateOperation || rejection.RejectionType == lifecycle.RejectionInfeasible {
				break
			}
			if !attrs.DryRun {
				dryRunAttrs := *attrs
				dryRunAttrs.DryRun = true
				attrs = &dryRunAttrs
			}
		}
		if result := podAdmitHandler.Admit(ctx, attrs); !result.Admit && (rejection == nil || result.RejectionType > rejection.RejectionType) {
			rejection = &result
		}
	}
	if rejection != nil {
		logger.Info("Pod admission denied", "podUID", attrs.Pod.UID, "pod", klog.KObj(attrs.Pod), "reason", rejection.Reason, "message", rejection.Message, "rejectionType", rejection.RejectionType, "operation", attrs.Operation)
		return *rejection
	}

	return lifecycle.PodAdmitResult{Admit: true}
}

// completeAdmit completes the admission in every admit handler that implements
// lifecycle.PodAdmitTransactionalHandler, whether its Admit was called, called in
// dry run, or not called.
func (m *manager) completeAdmit(ctx context.Context, attrs *lifecycle.PodAdmitAttributes, result lifecycle.AdmitResult) {
	for _, podAdmitHandler := range m.admitHandlers {
		if tx, ok := podAdmitHandler.(lifecycle.PodAdmitTransactionalHandler); ok {
			tx.CompleteAdmit(ctx, attrs, result)
		}
	}
}

func (m *manager) getAllocatedPods(activePods []*v1.Pod) []*v1.Pod {
	allocatedPods := make([]*v1.Pod, 0, len(activePods))
	for _, pod := range activePods {
		// Filter out pods that don't yet have an allocation, which will filter pods that
		// are potentially going to be denied at admission.
		if m.HasPodAllocatedResources(pod.UID) {
			allocatedPod, _ := m.UpdatePodFromAllocation(pod)
			allocatedPods = append(allocatedPods, allocatedPod)
		}
	}
	return allocatedPods
}

func (m *manager) GetAllocatedPods() []*v1.Pod {
	return m.getAllocatedPods(m.podProvider.GetActivePods())
}

func IsResizableContainer(container *v1.Container, containerType podutil.ContainerType) bool {
	switch containerType {
	case podutil.InitContainers:
		return utilfeature.DefaultFeatureGate.Enabled(features.InPlacePodVerticalScalingInitContainers) || podutil.IsRestartableInitContainer(container)
	case podutil.Containers:
		return true
	default:
		return false
	}
}

func VolHasMemoryBackedEmptyDir(vol *v1.Volume) bool {
	return vol != nil && vol.EmptyDir != nil && vol.EmptyDir.Medium == v1.StorageMediumMemory
}

func PodHasMemoryBackedEmptyDir(pod *v1.Pod) bool {
	if pod == nil {
		return false
	}
	for i := range pod.Spec.Volumes {
		if VolHasMemoryBackedEmptyDir(&pod.Spec.Volumes[i]) {
			return true
		}
	}
	return false
}

func VolHasMemoryBackedEmptyDirSizeLimit(vol *v1.Volume) bool {
	return VolHasMemoryBackedEmptyDir(vol) && vol.EmptyDir.SizeLimit != nil && !vol.EmptyDir.SizeLimit.IsZero()
}
