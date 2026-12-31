/*
Copyright 2017 The Kubernetes Authors.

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

// This file contains structures that implement scheduling queue types.
// Scheduling queues hold entities (which can be pods or pod groups) waiting to be scheduled. This file implements a
// priority queue which has two sub queues and a additional data structure,
// namely: activeQ, backoffQ and unschedulableEntities.
// - activeQ holds entities that are being considered for scheduling.
// - backoffQ holds entities that moved from unschedulableEntities and will move to
//   activeQ when their backoff periods complete.
// - unschedulableEntities holds entities that were already attempted for scheduling and
//   are currently determined to be unschedulable.

package queue

import (
	"context"
	"errors"
	"fmt"
	"math/rand"
	"sync"
	"time"

	v1 "k8s.io/api/core/v1"
	schedulingv1beta1 "k8s.io/api/scheduling/v1beta1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	utilruntime "k8s.io/apimachinery/pkg/util/runtime"
	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/apimachinery/pkg/util/wait"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/client-go/informers"
	listersv1 "k8s.io/client-go/listers/core/v1"
	"k8s.io/component-helpers/resource"
	corev1helpers "k8s.io/component-helpers/scheduling/corev1"
	"k8s.io/klog/v2"
	fwk "k8s.io/kube-scheduler/framework"
	"k8s.io/kubernetes/pkg/features"
	"k8s.io/kubernetes/pkg/scheduler/backend/heap"
	"k8s.io/kubernetes/pkg/scheduler/framework"
	apicalls "k8s.io/kubernetes/pkg/scheduler/framework/api_calls"
	"k8s.io/kubernetes/pkg/scheduler/metrics"
	"k8s.io/kubernetes/pkg/scheduler/util"
	"k8s.io/utils/clock"
)

const (
	// DefaultPodMaxInUnschedulablePodsDuration is the default value for the maximum
	// time a pod can stay in unschedulableEntities. If a pod stays in unschedulableEntities
	// for longer than this value, the pod will be moved from unschedulableEntities to
	// backoffQ or activeQ. If this value is empty, the default value (5min)
	// will be used.
	DefaultPodMaxInUnschedulablePodsDuration time.Duration = 5 * time.Minute
	// Scheduling queue names
	activeQ        = "Active"
	backoffQ       = "Backoff"
	unschedulableQ = "Unschedulable"

	preEnqueue = "PreEnqueue"
)

const (
	// DefaultPodInitialBackoffDuration is the default value for the initial backoff duration
	// for unschedulable pods. To change the default podInitialBackoffDurationSeconds used by the
	// scheduler, update the ComponentConfig value in defaults.go
	DefaultPodInitialBackoffDuration time.Duration = 1 * time.Second
	// DefaultPodMaxBackoffDuration is the default value for the max backoff duration
	// for unschedulable pods. To change the default podMaxBackoffDurationSeconds used by the
	// scheduler, update the ComponentConfig value in defaults.go
	DefaultPodMaxBackoffDuration time.Duration = 10 * time.Second
)

// PreEnqueueCheck is a function type. It's used to build functions that
// run against an entity and the caller can choose to enqueue or skip the entity
// by the checking result.
type PreEnqueueCheck func(entity framework.QueuedEntityInfo) bool

// PodSigner creates a scheduling signature for a pod that represents its scheduling requirements.
// The signature is used by the opportunistic batching feature (KEP-5598) to reuse scheduling decisions.
// Returns nil if the pod is "unsignable" (some plugins cannot create a stable signature for it).
type PodSigner func(ctx context.Context, pod *v1.Pod) fwk.PodSignature

// SchedulingQueue is an interface for a queue to store pods waiting to be scheduled.
// The interface follows a pattern similar to cache.FIFO and cache.Heap and
// makes it easy to use those data structures as a SchedulingQueue.
type SchedulingQueue interface {
	fwk.PodNominator
	framework.NominatedNodeNameGetter
	Add(ctx context.Context, pod *v1.Pod)
	// Activate moves the given pods to activeQ.
	// If a pod isn't found in unschedulableEntities or backoffQ and it's in-flight,
	// the wildcard event is registered so that the pod will be requeued when it comes back.
	// But, if a pod isn't found in unschedulableEntities or backoffQ and it's not in-flight (i.e., completely unknown pod),
	// Activate would ignore the pod.
	Activate(logger klog.Logger, pods map[string]*v1.Pod)
	// AddUnschedulablePodIfNotPresent adds an unschedulable pod back to scheduling queue.
	// The podSchedulingCycle represents the current scheduling cycle number which can be
	// returned by calling SchedulingCycle().
	// It skips requeueing (returning nil) if the pod has been deleted or already assigned
	// to a node (unless awaiting deferred-resize evaluation), and returns ErrPodSuperseded
	// if the pod was recreated with a different UID.
	AddUnschedulablePodIfNotPresent(ctx context.Context, pInfo *framework.QueuedPodInfo, podSchedulingCycle int64) error
	// AddAttemptedPodGroupIfNeeded adds an attempted pod group back to scheduling queue.
	// If there are no pending pods, it will not add the pod group back to the queue.
	// Should be called synchronously to the pod group scheduling cycle.
	// If the pod group scheduling succeeded, the remaining pods of the pod group will be
	// requeued directly to the active queue instead of backoff.
	// If there were unschedulable pods remaining, the pod group will preserve its timestamp,
	// to trigger preemption immediately after the current cycle, unless a higher priority
	// pod or pod group comes in between.
	AddAttemptedPodGroupIfNeeded(logger klog.Logger, pgInfo *framework.QueuedPodGroupInfo, schedulingCycle int64, status *fwk.Status) error
	// SchedulingCycle returns the current number of scheduling cycle which is
	// cached by scheduling queue. Normally, incrementing this number whenever
	// a pod is popped (e.g. called Pop()) is enough.
	SchedulingCycle() int64
	// Pop removes the head of the queue and returns it. It blocks if the
	// queue is empty and waits until a new item is added to the queue.
	Pop(logger klog.Logger) (framework.QueuedEntityInfo, error)
	// Done must be called for pod returned by Pop. This allows the queue to
	// keep track of which pods are currently being processed.
	Done(types.UID)
	Update(ctx context.Context, oldPod, newPod *v1.Pod)
	Delete(logger klog.Logger, pod *v1.Pod)
	// ClearNominationForAssumedPod removes the nomination of an assumed pod after
	// Reserve and Permit succeeded.
	ClearNominationForAssumedPod(logger klog.Logger, assumedPod *v1.Pod)
	// Important Note: preCheck shouldn't include anything that depends on the in-tree plugins' logic.
	// (e.g., filter Pods based on added/updated Node's capacity, etc.)
	MoveAllToActiveOrBackoffQueue(logger klog.Logger, event fwk.ClusterEvent, oldObj, newObj interface{}, preCheck PreEnqueueCheck)
	// AddGenericPodGroup adds a PodGroup or CompositePodGroup object to the queue,
	// requeuing all pods associated with the group.
	AddGenericPodGroup(logger klog.Logger, gpg *fwk.GenericPodGroup)
	// UpdateGenericPodGroup updates an existing PodGroup or CompositePodGroup object in the queue.
	UpdateGenericPodGroup(logger klog.Logger, gpg *fwk.GenericPodGroup)
	// DeleteGenericPodGroup removes a PodGroup or CompositePodGroup object from the queue.
	DeleteGenericPodGroup(logger klog.Logger, gpg *fwk.GenericPodGroup)

	// Close closes the SchedulingQueue so that the goroutine which is
	// waiting to pop items can exit gracefully.
	Close()
	// Run starts the goroutines managing the queue.
	Run(logger klog.Logger)

	// PatchPodStatus handles the pod status update by sending an update API call through API dispatcher.
	// This method should be used only if the SchedulerAsyncAPICalls feature gate is enabled.
	PatchPodStatus(pod *v1.Pod, conditions []*v1.PodCondition, nominatingInfo *fwk.NominatingInfo) (<-chan error, error)

	// The following functions are supposed to be used only for testing or debugging.
	GetPodGroup(name, namespace string) (*framework.QueuedPodGroupInfo, bool)
	GetPod(ctx context.Context, name, namespace string, schedulingGroup *v1.PodSchedulingGroup) (*framework.QueuedPodInfo, bool)
	PendingPods() ([]*v1.Pod, string)
	InFlightPods() []*v1.Pod
	PodsInActiveQ() []*v1.Pod
	// PodsInBackoffQ returns all the Pods in the backoffQ.
	PodsInBackoffQ() []*v1.Pod
	UnschedulablePods() []*v1.Pod
	// pendingPodGroupPods stores all pending pods
	// that wait for their corresponding pod group to be requeued.
	PendingPodGroupPods() []*v1.Pod
	// IncompletePodGroupPodsPods returns all the pods belonging to pod groups
	// waiting for their API objects (PodGroups) to be observed.
	IncompletePodGroupPodsPods() []*v1.Pod
}

// NewSchedulingQueue initializes a priority queue as a new scheduling queue.
func NewSchedulingQueue(
	lessFn fwk.LessFunc,
	informerFactory informers.SharedInformerFactory,
	opts ...Option) SchedulingQueue {
	return NewPriorityQueue(lessFn, informerFactory, opts...)
}

// PriorityQueue implements a scheduling queue.
// The head of PriorityQueue is the highest priority pending entity (pod or pod group). This structure
// has two sub queues and an additional data structure, namely: activeQ,
// backoffQ and unschedulableEntities.
//   - activeQ holds pods or pod groups that are being considered for scheduling.
//   - backoffQ holds pods or pod groups that moved from unschedulableEntities and will move to
//     activeQ when their backoff periods complete.
//   - unschedulableEntities holds pods or pod groups that were already attempted for scheduling and
//     are currently determined to be unschedulable.
//
// For handling PodGroups, the PriorityQueue is extended with following structures:
//   - incompletePodGroupPods: stores pod infos that wait for their corresponding PodGroup or the parent CompositePodGroup object to be observed.
//   - pendingPodGroupPods: stores all pending pods that wait for their corresponding in-flight pod group to be requeued.
//   - workloadForest: workloadForest maintains a consistent view of observed GenericPodGroup objects (either PodGroup or CompositePodGroup).
//
// These additional structures ensure the following lifecycle invariants for a Pod and its corresponding PodGroup are met:
//  1. Incomplete: A Pod is placed in `incompletePodGroupPods` iff its root PodGroup is NOT present in the `workloadForest`.
//  2. Queued: Otherwise, if the PodGroup is not currently in-flight, the Pod is encapsulated within a QueuedPodGroupInfo,
//     residing in `activeQ`, `backoffQ`, or `unschedulableEntities`.
//  3. In-flight: If the PodGroup is currently in-flight (popped from the queue and being evaluated),
//     newly arriving Pods are placed in `pendingPodGroupPods` to wait for the PodGroup to be requeued.
type PriorityQueue struct {
	*nominator
	// nominationChangeHandler is called by processNominationChangesUnlocked.
	nominationChangeHandler NominationChangeHandler

	stop  chan struct{}
	clock clock.WithTicker

	// lock takes precedence and should be taken first,
	// before any other locks in the queue (activeQueue.lock or backoffQueue.lock or nominator.nLock).
	// Correct locking order is: lock > activeQueue.lock > backoffQueue.lock > nominator.nLock.
	lock sync.RWMutex

	// the maximum time a pod can stay in the unschedulableEntities.
	podMaxInUnschedulablePodsDuration time.Duration

	activeQ  activeQueuer
	backoffQ backoffQueuer
	// unschedulableEntities holds pods and pod groups that have been tried and determined unschedulable.
	unschedulableEntities *unschedulableEntities
	// pendingPodGroupPods stores all pending pods that wait for their corresponding pod group to be requeued.
	// It should be only used when GenericWorkload feature is enabled.
	pendingPodGroupPods *podGroupMemberPods
	// incompletePodGroupPods stores pod infos that wait for their corresponding PodGroup or the parent CompositePodGroup object to be observed.
	// It should be only used when GenericWorkload feature is enabled.
	incompletePodGroupPods *podGroupMemberPods

	// workloadForest maintains a consistent view of observed GenericPodGroup objects (either PodGroup or CompositePodGroup).
	// It ensures that scheduling queue invariants are preserved, independent of
	// asynchronous updates happening in the scheduler cache.
	// Outside of the scheduling queue, cache should be used as the source of truth.
	// It should be only used when GenericWorkload feature is enabled.
	workloadForest *workloadForest

	// preEnqueuePluginMap is keyed with profile and plugin name, valued with registered preEnqueue plugins.
	preEnqueuePluginMap map[string]map[string]fwk.PreEnqueuePlugin
	// resizePreEnqueuePluginMap is the subset of preEnqueuePluginMap relevant to deferred pod resizes.
	resizePreEnqueuePluginMap map[string]map[string]fwk.PreEnqueuePlugin
	// queueingHintMap is keyed with profile name, valued with registered queueing hint functions.
	queueingHintMap QueueingHintMapPerProfile
	// pluginToEventsMap shows which plugin is interested in which events.
	pluginToEventsMap map[string][]fwk.ClusterEvent

	nsLister listersv1.NamespaceLister

	metricsRecorder *metrics.MetricAsyncRecorder
	// pluginMetricsSamplePercent is the percentage of plugin metrics to be sampled.
	pluginMetricsSamplePercent int

	// apiDispatcher is used for the methods that are expected to send API calls.
	// It's non-nil only if the SchedulerAsyncAPICalls feature gate is enabled.
	apiDispatcher fwk.APIDispatcher

	// podSigners maps a profile name to a signing function for that profile.
	podSigners map[string]PodSigner

	// isPopFromBackoffQEnabled indicates whether the feature gate SchedulerPopFromBackoffQ is enabled.
	isPopFromBackoffQEnabled bool
	// isGenericWorkloadEnabled indicates whether the feature gate GenericWorkload is enabled.
	isGenericWorkloadEnabled bool
	// isOpportunisticBatchingEnabled indicates whether the OpportunisticBatching feature gate is enabled.
	isOpportunisticBatchingEnabled bool
	// isInPlacePodVerticalScalingSchedulerPreemptionEnabled indicates whether the feature gate InPlacePodVerticalScalingSchedulerPreemption is enabled.
	isInPlacePodVerticalScalingSchedulerPreemptionEnabled bool
	// isPreQueueingHintsEnabled indicates whether the SchedulerPreQueueingHints feature gate is enabled.
	isPreQueueingHintsEnabled bool
}

// QueueingHintFunction is the wrapper of QueueingHintFn that has PluginName.
type QueueingHintFunction struct {
	PluginName        string
	QueueingHintFn    fwk.QueueingHintFn
	PreQueueingHintFn fwk.PreQueueingHintFn
}

// clusterEvent has the event and involved objects.
type clusterEvent struct {
	event fwk.ClusterEvent
	// oldObj is the object that involved this event.
	oldObj interface{}
	// newObj is the object that involved this event.
	newObj interface{}
}

type priorityQueueOptions struct {
	clock                             clock.WithTicker
	podInitialBackoffDuration         time.Duration
	podMaxBackoffDuration             time.Duration
	podMaxInUnschedulablePodsDuration time.Duration
	podLister                         listersv1.PodLister
	metricsRecorder                   *metrics.MetricAsyncRecorder
	pluginMetricsSamplePercent        int
	preEnqueuePluginMap               map[string]map[string]fwk.PreEnqueuePlugin
	resizePreEnqueuePluginMap         map[string]map[string]fwk.PreEnqueuePlugin
	queueingHintMap                   QueueingHintMapPerProfile
	apiDispatcher                     fwk.APIDispatcher
	podSigners                        map[string]PodSigner
	nominationChangeHandler           NominationChangeHandler
}

// NominationChangeHandler gets called for every change of the node that a
// pod is nominated to in memory, while the queue is locked. It returns
// events for resources which became available because of the change. It
// doesn't get called for pods of pod groups, whose nominations the queue
// doesn't track in memory.
type NominationChangeHandler func(logger klog.Logger, pod *v1.Pod, oldNodeName, newNodeName string) []framework.NominationEvent

// Option configures a PriorityQueue
type Option func(*priorityQueueOptions)

// WithNominationChangeHandler sets the function which gets called for every
// change of the node that a pod is nominated to in memory.
func WithNominationChangeHandler(handler NominationChangeHandler) Option {
	return func(o *priorityQueueOptions) {
		o.nominationChangeHandler = handler
	}
}

// WithClock sets clock for PriorityQueue, the default clock is clock.RealClock.
func WithClock(clock clock.WithTicker) Option {
	return func(o *priorityQueueOptions) {
		o.clock = clock
	}
}

// WithPodInitialBackoffDuration sets pod initial backoff duration for PriorityQueue.
func WithPodInitialBackoffDuration(duration time.Duration) Option {
	return func(o *priorityQueueOptions) {
		o.podInitialBackoffDuration = duration
	}
}

// WithPodMaxBackoffDuration sets pod max backoff duration for PriorityQueue.
func WithPodMaxBackoffDuration(duration time.Duration) Option {
	return func(o *priorityQueueOptions) {
		o.podMaxBackoffDuration = duration
	}
}

// WithPodLister sets pod lister for PriorityQueue.
func WithPodLister(pl listersv1.PodLister) Option {
	return func(o *priorityQueueOptions) {
		o.podLister = pl
	}
}

// WithPodMaxInUnschedulablePodsDuration sets podMaxInUnschedulablePodsDuration for PriorityQueue.
func WithPodMaxInUnschedulablePodsDuration(duration time.Duration) Option {
	return func(o *priorityQueueOptions) {
		o.podMaxInUnschedulablePodsDuration = duration
	}
}

// QueueingHintMapPerProfile is keyed with profile name, valued with queueing hint map registered for the profile.
type QueueingHintMapPerProfile map[string]QueueingHintMap

// QueueingHintMap is keyed with ClusterEvent, valued with queueing hint functions registered for the event.
type QueueingHintMap map[fwk.ClusterEvent][]*QueueingHintFunction

// WithQueueingHintMapPerProfile sets queueingHintMap for PriorityQueue.
func WithQueueingHintMapPerProfile(m QueueingHintMapPerProfile) Option {
	return func(o *priorityQueueOptions) {
		o.queueingHintMap = m
	}
}

// WithPreEnqueuePluginMap sets preEnqueuePluginMap for PriorityQueue.
func WithPreEnqueuePluginMap(m map[string]map[string]fwk.PreEnqueuePlugin) Option {
	return func(o *priorityQueueOptions) {
		o.preEnqueuePluginMap = m
	}
}

// WithResizePreEnqueuePluginMap sets resizePreEnqueuePluginMap for PriorityQueue.
func WithResizePreEnqueuePluginMap(m map[string]map[string]fwk.PreEnqueuePlugin) Option {
	return func(o *priorityQueueOptions) {
		o.resizePreEnqueuePluginMap = m
	}
}

// WithMetricsRecorder sets metrics recorder.
func WithMetricsRecorder(recorder *metrics.MetricAsyncRecorder) Option {
	return func(o *priorityQueueOptions) {
		o.metricsRecorder = recorder
	}
}

// WithPluginMetricsSamplePercent sets the percentage of plugin metrics to be sampled.
func WithPluginMetricsSamplePercent(percent int) Option {
	return func(o *priorityQueueOptions) {
		o.pluginMetricsSamplePercent = percent
	}
}

// WithAPIDispatcher sets the API dispatcher.
func WithAPIDispatcher(apiDispatcher fwk.APIDispatcher) Option {
	return func(o *priorityQueueOptions) {
		o.apiDispatcher = apiDispatcher
	}
}

// WithPodSigners sets the pod signing functions per scheduler profile.
// Each profile can have its own signing function for computing pod signatures.
// Pod signatures enable opportunistic batching (KEP-5598) by allowing the scheduler
// to cache and reuse filtering/scoring results for identical pods.
func WithPodSigners(signers map[string]PodSigner) Option {
	return func(o *priorityQueueOptions) {
		o.podSigners = signers
	}
}

var defaultPriorityQueueOptions = priorityQueueOptions{
	clock:                             clock.RealClock{},
	podInitialBackoffDuration:         DefaultPodInitialBackoffDuration,
	podMaxBackoffDuration:             DefaultPodMaxBackoffDuration,
	podMaxInUnschedulablePodsDuration: DefaultPodMaxInUnschedulablePodsDuration,
}

// Making sure that PriorityQueue implements SchedulingQueue.
var _ SchedulingQueue = &PriorityQueue{}
var _ framework.NominatedNodeNameGetter = &PriorityQueue{}

// newQueuedPodInfoForLookup builds a QueuedPodInfo object for a lookup in the queue.
func newQueuedPodInfoForLookup(pod *v1.Pod, plugins ...string) *framework.QueuedPodInfo {
	// Since this is only used for a lookup in the queue, we only need to set the Pod,
	// and so we avoid creating a full PodInfo, which is expensive to instantiate frequently.
	return &framework.QueuedPodInfo{
		PodInfo: &framework.PodInfo{Pod: pod},
		QueueingParams: framework.QueueingParams{
			UnschedulablePlugins: sets.New(plugins...),
		},
	}
}

// newQueuedPodGroupInfoFromRootLookup builds a QueuedPodGroupInfo object for lookup.
// It assumes that the given rootLookup actually refers to a root in the workload forest
// and therefore never returns nil.
func (p *PriorityQueue) newQueuedPodGroupInfoFromRootLookup(logger klog.Logger, pInfos []*framework.QueuedPodInfo, rootLookup *framework.QueuedPodGroupInfo) *framework.QueuedPodGroupInfo {
	rootInfo := p.workloadForest.buildQueuedPodGroupInfo(logger, rootLookup)
	if rootInfo == nil {
		// This should never happen as rootLookup is guaranteed to be a root in the workload forest.
		return nil
	}
	// pInfos come in no particular order, so the root takes the earliest timestamps among them.
	for i, pInfo := range pInfos {
		rootInfo.AddPod(pInfo)
		if ts := pInfo.GetTimestamp(); i == 0 || ts.Before(rootInfo.GetTimestamp()) {
			rootInfo.QueueingParams.Timestamp = ts
		}
		if ts := pInfo.GetInitialAttemptTimestamp(); ts != nil && (rootInfo.GetInitialAttemptTimestamp() == nil || ts.Before(*rootInfo.GetInitialAttemptTimestamp())) {
			rootInfo.QueueingParams.InitialAttemptTimestamp = ts
		}
	}
	return rootInfo
}

// NewPriorityQueue creates a PriorityQueue object.
func NewPriorityQueue(
	lessFn fwk.LessFunc,
	informerFactory informers.SharedInformerFactory,
	opts ...Option,
) *PriorityQueue {
	options := defaultPriorityQueueOptions
	if options.podLister == nil {
		options.podLister = informerFactory.Core().V1().Pods().Lister()
	}
	for _, opt := range opts {
		opt(&options)
	}

	isPopFromBackoffQEnabled := utilfeature.DefaultFeatureGate.Enabled(features.SchedulerPopFromBackoffQ)
	isGenericWorkloadEnabled := utilfeature.DefaultFeatureGate.Enabled(features.GenericWorkload)
	isOpportunisticBatchingEnabled := utilfeature.DefaultFeatureGate.Enabled(features.OpportunisticBatching)
	isCompositePodGroupEnabled := utilfeature.DefaultFeatureGate.Enabled(features.CompositePodGroup)
	isInPlacePodVerticalScalingSchedulerPreemptionEnabled := utilfeature.DefaultFeatureGate.Enabled(features.InPlacePodVerticalScalingSchedulerPreemption)
	isPreQueueingHintsEnabled := utilfeature.DefaultFeatureGate.Enabled(features.SchedulerPreQueueingHints)
	lessConverted := convertLessFn(lessFn)

	backoffQ := newBackoffQueue(options.clock, options.podInitialBackoffDuration, options.podMaxBackoffDuration, lessConverted, isPopFromBackoffQEnabled)
	pq := &PriorityQueue{
		clock:                             options.clock,
		stop:                              make(chan struct{}),
		podMaxInUnschedulablePodsDuration: options.podMaxInUnschedulablePodsDuration,
		backoffQ:                          backoffQ,
		unschedulableEntities:             newUnschedulableEntities(metrics.NewUnschedulableEntitiesRecorder(), metrics.NewGatedEntitiesRecorder()),
		pendingPodGroupPods:               newPodGroupMemberPods(metrics.PendingPodGroupPods()),
		incompletePodGroupPods:            newPodGroupMemberPods(metrics.IncompletePodGroupPods()),
		workloadForest:                    newWorkloadForest(isCompositePodGroupEnabled),
		preEnqueuePluginMap:               options.preEnqueuePluginMap,
		resizePreEnqueuePluginMap:         options.resizePreEnqueuePluginMap,
		queueingHintMap:                   options.queueingHintMap,
		pluginToEventsMap:                 buildEventMap(options.queueingHintMap),
		metricsRecorder:                   options.metricsRecorder,
		pluginMetricsSamplePercent:        options.pluginMetricsSamplePercent,
		apiDispatcher:                     options.apiDispatcher,
		podSigners:                        options.podSigners,
		isPopFromBackoffQEnabled:          isPopFromBackoffQEnabled,
		isGenericWorkloadEnabled:          isGenericWorkloadEnabled,
		isOpportunisticBatchingEnabled:    isOpportunisticBatchingEnabled,
		isInPlacePodVerticalScalingSchedulerPreemptionEnabled: isInPlacePodVerticalScalingSchedulerPreemptionEnabled,
		isPreQueueingHintsEnabled:                             isPreQueueingHintsEnabled,
	}
	var backoffQPopper backoffQPopper
	if isPopFromBackoffQEnabled {
		backoffQPopper = backoffQ
	}
	pq.activeQ = newActiveQueue(heap.NewWithRecorder(queuedEntityKeyFunc, heap.LessFunc[framework.QueuedEntityInfo](lessConverted), metrics.NewActiveEntitiesRecorder()), options.metricsRecorder, backoffQPopper)
	pq.nsLister = informerFactory.Core().V1().Namespaces().Lister()
	pq.nominator = newPodNominator(options.podLister, utilfeature.DefaultFeatureGate.Enabled(features.DRAPreemption), isGenericWorkloadEnabled)
	pq.nominationChangeHandler = options.nominationChangeHandler

	return pq
}

// ConvertLessFn wraps fwk.LessFunc and converts it to take framework.QueuedEntityInfo as arguments.
func convertLessFn(lessFn fwk.LessFunc) func(entity1, entity2 framework.QueuedEntityInfo) bool {
	return func(entity1, entity2 framework.QueuedEntityInfo) bool {
		return lessFn(entity1.(fwk.QueuedEntityInfo), entity2.(fwk.QueuedEntityInfo))
	}
}

func buildEventMap(qHintMap QueueingHintMapPerProfile) map[string][]fwk.ClusterEvent {
	eventMap := make(map[string][]fwk.ClusterEvent)

	for _, hintMap := range qHintMap {
		for event, qHints := range hintMap {
			for _, qHint := range qHints {
				eventMap[qHint.PluginName] = append(eventMap[qHint.PluginName], event)
			}
		}
	}

	return eventMap
}

// Run starts the goroutine to pump from backoffQ to activeQ
func (p *PriorityQueue) Run(logger klog.Logger) {
	go p.backoffQ.waitUntilAlignedWithOrderingWindow(func() {
		p.flushBackoffQCompleted(logger)
	}, p.stop)
	ctx := klog.NewContext(wait.ContextForChannel(p.stop), logger)
	go wait.UntilWithContext(ctx, func(ctx context.Context) {
		p.flushUnschedulableEntitiesLeftover(klog.FromContext(ctx))
	}, 30*time.Second)
}

// queueingStrategy indicates how the scheduling queue should enqueue the Pod from unschedulable pod pool.
type queueingStrategy int

const (
	// queueSkip indicates that the scheduling queue should skip requeuing the Pod to activeQ/backoffQ.
	queueSkip queueingStrategy = iota
	// queueAfterBackoff indicates that the scheduling queue should requeue the Pod after backoff is completed.
	queueAfterBackoff
	// queueImmediately indicates that the scheduling queue should skip backoff and requeue the Pod immediately to activeQ.
	queueImmediately
)

// isEventOfInterest returns true if the event is of interest by some plugins.
func (p *PriorityQueue) isEventOfInterest(logger klog.Logger, event fwk.ClusterEvent) bool {
	if framework.ClusterEventIsWildCard(event) {
		// Wildcard event moves Pods that failed with any plugins.
		return true
	}

	for _, hintMap := range p.queueingHintMap {
		for eventToMatch := range hintMap {
			if framework.MatchClusterEvents(eventToMatch, event) {
				// This event is interested by some plugins.
				return true
			}
		}
	}

	logger.V(6).Info("receive an event that isn't interested by any enabled plugins", "event", event)

	return false
}

// isPodGroupMember returns true if the pod is a member of a pod group.
// Callers must pass a Pod with populated Status.Conditions (not a partial lookup skeleton) so deferred resize pods are detected.
func (p *PriorityQueue) isPodGroupMember(pod *v1.Pod) bool {
	if !p.isGenericWorkloadEnabled || pod.Spec.SchedulingGroup == nil {
		return false
	}
	if p.isInPlacePodVerticalScalingSchedulerPreemptionEnabled && len(pod.Spec.NodeName) > 0 && resource.IsPodResizeDeferred(pod) {
		// Deferred resize pods must be queued and evaluated individually rather than as a pod group because they are
		// already running on assigned nodes and undergo atomic individual resource adjustments rather than group gang-scheduling.
		return false
	}
	return true
}

// isEntityWorthRequeuing calls isPodWorthRequeuing for all pods belonging to the entity and returns the highest queueing strategy.
func (p *PriorityQueue) isEntityWorthRequeuing(logger klog.Logger, entity framework.QueuedEntityInfo, event fwk.ClusterEvent, oldObj, newObj interface{}, hintKeys *preQueueingHintPodKeys) queueingStrategy {
	// For pod groups, if any pod is worth requeuing, the whole group is worth it.
	// But we should prioritize higher strategies.
	bestStrategy := queueSkip
	hasPending := entity.HasPodsWithPendingPlugins()
	// For a gated entity, PreEnqueue stops at the first gated pod and subsequent members
	// added to the group are not evaluated by PreEnqueue, leaving them without rejector plugins.
	// Skip such pods so they don't trigger a requeue via the "no failed plugins" fallback,
	// unless no pod in the group is gated (e.g. the gated pod was deleted).
	var sawGatedPod, sawPodWithoutRejectors bool
	for pInfo := range entity.ForEachPodInfo() {
		if pInfo.Gated() {
			sawGatedPod = true
		}
		if len(pInfo.UnschedulablePlugins) == 0 && len(pInfo.PendingPlugins) == 0 {
			sawPodWithoutRejectors = true
			if entity.Gated() {
				continue
			}
		}
		strategy := p.isPodWorthRequeuing(logger, pInfo, event, oldObj, newObj, hintKeys)
		if strategy > bestStrategy {
			bestStrategy = strategy
		}
		if bestStrategy == queueImmediately {
			return bestStrategy
		}
		// If no pods have pending plugins, the best strategy is queueAfterBackoff.
		if !hasPending && bestStrategy == queueAfterBackoff {
			return bestStrategy
		}
	}
	// If the gated pod was deleted from the group, no pod is actually gating the entity anymore,
	// so any skipped pod without rejector plugins should still trigger a requeue.
	if entity.Gated() && !sawGatedPod && sawPodWithoutRejectors {
		return queueAfterBackoff
	}
	return bestStrategy
}

// isPodWorthRequeuing calls QueueingHintFn of only plugins registered in pInfo.unschedulablePlugins and pInfo.PendingPlugins.
//
// If any of pInfo.PendingPlugins return Queue,
// the scheduling queue is supposed to enqueue this Pod to activeQ, skipping backoffQ.
// If any of pInfo.unschedulablePlugins return Queue,
// the scheduling queue is supposed to enqueue this Pod to activeQ/backoffQ depending on the remaining backoff time of the Pod.
func (p *PriorityQueue) isPodWorthRequeuing(logger klog.Logger, pInfo *framework.QueuedPodInfo, event fwk.ClusterEvent, oldObj, newObj interface{}, hintKeys *preQueueingHintPodKeys) queueingStrategy {
	rejectorPlugins := pInfo.UnschedulablePlugins.Union(pInfo.PendingPlugins)
	if rejectorPlugins.Len() == 0 {
		logger.V(6).Info("Worth requeuing because no failed plugins", "pod", klog.KObj(pInfo.Pod))
		return queueAfterBackoff
	}

	if framework.ClusterEventIsWildCard(event) {
		// If the wildcard event has a Pod in newObj,
		// that indicates that the event wants to be effective for the Pod only.
		// Specifically, EventForceActivate could have a target Pod in newObj.
		if newObj != nil {
			if pod, ok := newObj.(*v1.Pod); !ok || pod.UID != pInfo.Pod.UID {
				// This wildcard event is not for this Pod.
				if ok {
					logger.V(6).Info("Not worth requeuing because the event is wildcard, but for another pod", "pod", klog.KObj(pInfo.Pod), "event", event.Label(), "newObj", klog.KObj(pod))
				}
				return queueSkip
			}
		}

		// If the wildcard event is special one as someone wants to force all Pods to move to activeQ/backoffQ.
		// We return queueAfterBackoff in this case, while resetting all blocked plugins.
		logger.V(6).Info("Worth requeuing because the event is wildcard", "pod", klog.KObj(pInfo.Pod), "event", event.Label())
		return queueAfterBackoff
	}

	hintMap, ok := p.queueingHintMap[pInfo.Pod.Spec.SchedulerName]
	if !ok {
		// shouldn't reach here unless bug.
		utilruntime.HandleErrorWithLogger(logger, nil, "No QueueingHintMap is registered for this profile", "profile", pInfo.Pod.Spec.SchedulerName, "pod", klog.KObj(pInfo.Pod))
		return queueAfterBackoff
	}

	pod := pInfo.Pod
	podNN := types.NamespacedName{Name: pod.Name, Namespace: pod.Namespace}
	queueStrategy := queueSkip
	for eventToMatch, hintfns := range hintMap {
		if !framework.MatchClusterEvents(eventToMatch, event) {
			continue
		}

		for _, hintfn := range hintfns {
			if !rejectorPlugins.Has(hintfn.PluginName) {
				// skip if it's not hintfn from rejectorPlugins.
				continue
			}
			// Per-plugin PreQueueingHint narrowing: skip this plugin's QueueingHintFn
			// if the pod wasn't identified by this plugin's PreQueueingHintFn.
			if hintKeys != nil {
				if pluginPods, ok := hintKeys.perPlugin[hintfn.PluginName]; ok {
					if !pluginPods.Has(podNN) {
						continue
					}
				}
			}

			start := time.Now()
			hint, err := hintfn.QueueingHintFn(logger, pod, oldObj, newObj)
			if err != nil {
				// If the QueueingHintFn returned an error, we should treat the event as Queue so that we can prevent
				// the Pod from being stuck in the unschedulable pod pool.
				oldObjMeta, newObjMeta, asErr := util.As[klog.KMetadata](oldObj, newObj)
				if asErr != nil {
					utilruntime.HandleErrorWithLogger(logger, err, "QueueingHintFn returns error", "event", event, "plugin", hintfn.PluginName, "pod", klog.KObj(pod))
				} else {
					utilruntime.HandleErrorWithLogger(logger, err, "QueueingHintFn returns error", "event", event, "plugin", hintfn.PluginName, "pod", klog.KObj(pod), "oldObj", klog.KObj(oldObjMeta), "newObj", klog.KObj(newObjMeta))
				}
				hint = fwk.Queue
			}
			p.metricsRecorder.ObserveQueueingHintDurationAsync(hintfn.PluginName, event.Label(), queueingHintToLabel(hint, err), metrics.SinceInSeconds(start))

			if hint == fwk.QueueSkip {
				continue
			}

			if pInfo.PendingPlugins.Has(hintfn.PluginName) {
				// interprets Queue from the Pending plugin as queueImmediately.
				// We can return immediately because queueImmediately is the highest priority.
				return queueImmediately
			}

			// interprets Queue from the unschedulable plugin as queueAfterBackoff.

			if pInfo.PendingPlugins.Len() == 0 {
				// We can return immediately because no Pending plugins, which only can make queueImmediately, registered in this Pod,
				// and queueAfterBackoff is the second highest priority.
				return queueAfterBackoff
			}

			// We can't return immediately because there are some Pending plugins registered in this Pod.
			// We need to check if those plugins return Queue or not and if they do, we return queueImmediately.
			queueStrategy = queueAfterBackoff
		}
	}

	return queueStrategy
}

// queueingHintToLabel converts a hint and an error from QHint to a label string.
func queueingHintToLabel(hint fwk.QueueingHint, err error) string {
	if err != nil {
		return metrics.QueueingHintResultError
	}

	switch hint {
	case fwk.Queue:
		return metrics.QueueingHintResultQueue
	case fwk.QueueSkip:
		return metrics.QueueingHintResultQueueSkip
	}

	// Shouldn't reach here.
	return ""
}

// runPreEnqueuePlugins iterates PreEnqueue function in each registered PreEnqueuePlugin,
// and updates entity.GatingPlugin and entity.UnschedulablePlugins.
// Note: we need to associate the failed plugin to `entity`, so that the entity can be moved back
// to activeQ by related cluster event.
func (p *PriorityQueue) runPreEnqueuePlugins(ctx context.Context, entity framework.QueuedEntityInfo) {
	// Run PreEnqueue plugins for each pod until the first gets gated.
	// Breaking after the first gated pod is sufficient,
	// because in case of pod groups, this specific pod has to be ungated before ungating the group.
	// Gating conditions for other pods, even if caused by different plugins,
	// will be handled in later runs.
	//
	// Note: As a consequence, the `unschedulable_pods` metric will only reflect the gating
	// reason of the first gated pod in the group rather than all gated members simultaneously.
	// However, the group is still accurately tracked in `pending_pods{queue="gated"}` /
	// `pending_entities`, and gating reasons for subsequent pods will be recorded in later
	// passes once preceding pods are ungated.
	for pInfo := range entity.ForEachPodInfo() {
		p.runPreEnqueuePluginsForPod(ctx, pInfo)
		if pInfo.Gated() {
			// If any pod is gated, the whole entity is gated.
			// Otherwise, such gated pod would have to be put in a separate entity object
			// and tracked individually, complicating the flow.
			//
			// Copying the gating plugin info only from a single pod is sufficient,
			// because if the entity is a pod group, all pods should be ungated before the entire pod group can be ungated,
			// including this pod.
			entity.SetGatingPlugin(pInfo.QueueingParams.GatingPlugin, pInfo.QueueingParams.GatingPluginEvents)
			return
		}
	}
	// If no pod is gated, clear the gating plugin info from the entity.
	entity.SetGatingPlugin("", nil)
}

func (p *PriorityQueue) runPreEnqueuePluginsForPod(ctx context.Context, pInfo *framework.QueuedPodInfo) {
	var s *fwk.Status
	pod := pInfo.Pod
	startTime := p.clock.Now()
	defer func() {
		metrics.FrameworkExtensionPointDuration.WithLabelValues(preEnqueue, s.Code().String(), pod.Spec.SchedulerName).Observe(metrics.SinceInSeconds(startTime))
	}()

	plugins := p.preEnqueuePluginMap[pod.Spec.SchedulerName]
	if p.isInPlacePodVerticalScalingSchedulerPreemptionEnabled && len(pod.Spec.NodeName) > 0 && resource.IsPodResizeDeferred(pod) {
		// As in the scheduling cycle, irrelevant plugins sit out a resize.
		plugins = p.resizePreEnqueuePluginMap[pod.Spec.SchedulerName]
	}

	shouldRecordMetric := rand.Intn(100) < p.pluginMetricsSamplePercent
	gatingPlugin := pInfo.GatingPlugin
	if gatingPlugin != "" {
		if pl, ok := plugins[gatingPlugin]; ok {
			// Run the gating plugin first
			s = p.runPreEnqueuePlugin(ctx, pl, pInfo, shouldRecordMetric)
			if !s.IsSuccess() {
				// No need to iterate other plugins
				return
			}
		}
	}

	for _, pl := range plugins {
		if gatingPlugin != "" && pl.Name() == gatingPlugin {
			// should be run already above.
			continue
		}
		s = p.runPreEnqueuePlugin(ctx, pl, pInfo, shouldRecordMetric)
		if !s.IsSuccess() {
			// No need to iterate other plugins
			return
		}
	}
	// all plugins passed
	pInfo.GatingPlugin = ""
}

// runPreEnqueuePlugin runs the PreEnqueue plugin and update pInfo's fields accordingly if needed.
func (p *PriorityQueue) runPreEnqueuePlugin(ctx context.Context, pl fwk.PreEnqueuePlugin, pInfo *framework.QueuedPodInfo, shouldRecordMetric bool) *fwk.Status {
	pod := pInfo.Pod
	startTime := p.clock.Now()
	s := pl.PreEnqueue(ctx, pod)
	if shouldRecordMetric {
		p.metricsRecorder.ObservePluginDurationAsync(preEnqueue, pl.Name(), s.Code().String(), p.clock.Since(startTime).Seconds())
	}
	if s.IsSuccess() {
		// No need to change GatingPlugin; it's overwritten by the next PreEnqueue plugin if they gate this pod, or it's overwritten with an empty string if all PreEnqueue plugins pass.
		return s
	}
	// Only increment metric and insert if not already incremented for this plugin
	if !pInfo.IsResize() && !pInfo.UnschedulablePlugins.Has(pl.Name()) && !pInfo.PendingPlugins.Has(pl.Name()) {
		metrics.UnschedulableReason(pl.Name(), pod.Spec.SchedulerName).Inc()
	}
	if pInfo.UnschedulablePlugins == nil {
		pInfo.UnschedulablePlugins = sets.New[string]()
	}
	pInfo.UnschedulablePlugins.Insert(pl.Name())
	pInfo.GatingPlugin = pl.Name()
	pInfo.GatingPluginEvents = p.pluginToEventsMap[pInfo.GatingPlugin]
	if s.Code() == fwk.Error {
		utilruntime.HandleErrorWithContext(ctx, s.AsError(), "Unexpected error running PreEnqueue plugin", "pod", klog.KObj(pod), "plugin", pl.Name())
	} else {
		klog.FromContext(ctx).V(4).Info("Status after running PreEnqueue plugin", "pod", klog.KObj(pod), "plugin", pl.Name(), "status", s)
	}

	return s
}

// AddNominatedPod adds the given pod to the nominator.
// It locks the PriorityQueue to make sure it won't race with any other method.
func (p *PriorityQueue) AddNominatedPod(logger klog.Logger, pi fwk.PodInfo, nominatingInfo *fwk.NominatingInfo) {
	p.lock.Lock()
	defer p.lock.Unlock()
	p.nominator.addNominatedPod(logger, pi, nominatingInfo)
	p.processNominationChangesUnlocked(logger)
}

// processNominationChangesUnlocked drains pending nomination changes from
// p.nominator (recorded only for pods tracked in memory) and requeues
// unschedulable pods with priority <= priority(pod):
//  1. It calls p.nominationChangeHandler so plugins update held resources, and
//     dispatches the returned events to the queue.
//  2. When a previous nomination ends or moves to another node, it emits
//     EventAssignedPodDelete. If the scheduler assumed the pod on oldNodeName,
//     it skips EventAssignedPodDelete because the scheduler cache now accounts
//     for those node resources.
//
// The pod whose nomination changed is requeued as well, like when the event
// handlers emit EventAssignedPodDelete for a changed nominated node name.
//
// NOTE: The caller must hold p.lock, and must not hold the activeQ, backoffQ,
// or nominator locks.
func (p *PriorityQueue) processNominationChangesUnlocked(logger klog.Logger) {
	for _, change := range p.nominator.popAllChanges() {
		priority := corev1helpers.PodPriority(change.pod)
		preCheck := func(entity framework.QueuedEntityInfo) bool {
			return entity.GetPriority() <= priority
		}
		if p.nominationChangeHandler != nil {
			for _, event := range p.nominationChangeHandler(logger, change.pod, change.oldNodeName, change.newNodeName) {
				p.moveAllToActiveOrBackoffQueue(logger, event.Event, event.OldObj, event.NewObj, preCheck)
			}
		}
		// A pod that was assumed on its nominated node, or nominated to the
		// same node again, keeps the node resources that it occupied there.
		if change.oldNodeName == "" || change.oldNodeName == change.newNodeName ||
			(change.newNodeName == "" && change.pod.Spec.NodeName == change.oldNodeName) {
			continue
		}
		// Queueing hints for AssignedPod/Delete must see an unassigned pod
		// with the nomination that ended, like for a deleted nominated pod.
		// A pod assumed on another node has that node in Spec.NodeName, and
		// hints would take it for a pod deleted from that node.
		oldPod := change.pod
		if oldPod.Spec.NodeName != "" || oldPod.Status.NominatedNodeName != change.oldNodeName {
			podCopy := *change.pod
			podCopy.Spec.NodeName = ""
			podCopy.Status.NominatedNodeName = change.oldNodeName
			oldPod = &podCopy
		}
		p.moveAllToActiveOrBackoffQueue(logger, framework.EventAssignedPodDelete, oldPod, nil, preCheck)
	}
}

// moveToActiveQ tries to add the entity to the active queue.
// If the entity doesn't pass PreEnqueue plugins, it gets added to unschedulableEntities instead.
// movesFromBackoffQ should be set to true, if the entity directly moves from the backoffQ, so the PreEnqueue call can be skipped.
// strategy is the previous queuing strategy of the entity. Having a nil strategy indicates that the entity is newly added to
// scheduler queue, and causes incoming entity metrics to be incremented unconditionally.
// Otherwise the strategy allows metric recording to check if the entity actually moved between queues or not, to avoid double-counting in metrics.
// It returns a boolean flag to indicate whether the entity is added successfully.
// Entity should be removed from the backoffQ before calling moveToActiveQ.
// Note: it does not signal the Pop() method to wake up,
// so the caller is responsible for calling activeQ.broadcast() after executing this method.
func (p *PriorityQueue) moveToActiveQ(logger klog.Logger, entity framework.QueuedEntityInfo, event string, movesFromBackoffQ bool, strategy *queueingStrategy) bool {
	gatedBefore := entity.Gated()
	// If SchedulerPopFromBackoffQ feature gate is enabled,
	// PreEnqueue plugins were called when the entity was added to the backoffQ.
	// Don't need to repeat it here when the entity is directly moved from the backoffQ.
	skipPreEnqueue := p.isPopFromBackoffQEnabled && movesFromBackoffQ
	if !skipPreEnqueue {
		p.runPreEnqueuePlugins(context.Background(), entity)
	}

	if entity.Gated() {
		if p.unschedulableEntities.get(entity) == nil {
			logger.V(5).Info("Entity moved to an internal scheduling queue, because it is gated", "type", entity.Type(), "entity", klog.KObj(entity), "event", event, "queue", unschedulableQ)
		}
		// Clearing WasFlushedFromUnschedulable is typically done on scheduling failure, but in case the flushed pod was gated, it never attempts scheduling.
		// We clear it here to ensure it's not set the next time the pod is woken up by a non-flush event.
		entity.SetWasFlushedFromUnschedulable(false)
		p.unschedulableEntities.addOrUpdate(entity, gatedBefore, event, strategy)
		// Entity not moved to activeQ.
		return false
	}
	now := p.clock.Now()
	entity.SetInitialAttemptTimestamp(now)
	p.unschedulableEntities.delete(entity, gatedBefore)

	p.activeQ.add(logger, entity, event, strategy)
	// Pod successfully moved to activeQ.
	return true
}

// moveToBackoffQ tries to add the entity to the backoff queue.
// If SchedulerPopFromBackoffQ feature gate is enabled and the entity doesn't pass PreEnqueue plugins, it gets added to unschedulableEntities instead.
// strategy is the previous queuing strategy of the entity. Having a nil strategy indicates that the entity is newly added to
// scheduler queue, and causes incoming entity metrics to be incremented unconditionally.
// Otherwise the strategy allows metric recording to check if the entity actually moved between queues or not, to avoid double-counting in metrics.
// It returns a boolean flag to indicate whether the entity is added successfully.
func (p *PriorityQueue) moveToBackoffQ(logger klog.Logger, entity framework.QueuedEntityInfo, event string, strategy *queueingStrategy) bool {
	gatedBefore := entity.Gated()
	// If SchedulerPopFromBackoffQ feature gate is enabled,
	// PreEnqueue plugins are called on inserting entities to the backoffQ,
	// not to call them again on popping out.
	if p.isPopFromBackoffQEnabled {
		p.runPreEnqueuePlugins(context.Background(), entity)
		if entity.Gated() {
			if uInfo := p.unschedulableEntities.get(entity); uInfo == nil {
				logger.V(5).Info("Entity moved to an internal scheduling queue, because it is gated", "type", entity.Type(), "entity", klog.KObj(entity), "event", event, "queue", unschedulableQ)
			}
			// Clearing WasFlushedFromUnschedulable is typically done on scheduling failure, but in case the flushed pod was gated, it never attempts scheduling.
			// We clear it here to ensure it's not set the next time the pod is woken up by a non-flush event.
			entity.SetWasFlushedFromUnschedulable(false)
			p.unschedulableEntities.addOrUpdate(entity, gatedBefore, event, strategy)
			return false
		}
	}
	p.unschedulableEntities.delete(entity, gatedBefore)

	p.backoffQ.add(logger, entity, event, strategy)
	return true
}

// DeleteNominatedPodIfExists deletes <pod> from nominatedPods.
func (p *PriorityQueue) DeleteNominatedPodIfExists(pod *v1.Pod) {
	// fwk.PodNominator does not pass a logger.
	p.deleteNominatedPodIfExists(klog.TODO(), pod, false /* assumed */)
}

// ClearNominationForAssumedPod removes the nomination of an assumed pod after
// Reserve and Permit succeeded.
func (p *PriorityQueue) ClearNominationForAssumedPod(logger klog.Logger, assumedPod *v1.Pod) {
	p.deleteNominatedPodIfExists(logger, assumedPod, true /* assumed */)
}

func (p *PriorityQueue) deleteNominatedPodIfExists(logger klog.Logger, pod *v1.Pod, assumed bool) {
	if !p.nominator.TracksNominationInMemory(pod) {
		// No nomination change is recorded, so p.lock is not needed.
		p.nominator.deleteNominatedPodIfExists(pod, false /* assumed */)
		return
	}
	if !p.nominator.isNominated(pod.UID) {
		// Most assumed pods were never nominated. Return before acquiring
		// p.lock, which event handlers hold while they iterate over the
		// unschedulable pods, to avoid blocking the scheduling goroutine.
		return
	}
	p.lock.Lock()
	defer p.lock.Unlock()
	p.nominator.deleteNominatedPodIfExists(pod, assumed)
	p.processNominationChangesUnlocked(logger)
}

// UpdateNominatedPod replaces the pod object of a nomination. The nomination
// changes if the nominated node name of the pod changed. Methods that already
// hold p.lock must call p.nominator.UpdateNominatedPod instead.
func (p *PriorityQueue) UpdateNominatedPod(logger klog.Logger, oldPod *v1.Pod, newPodInfo fwk.PodInfo) {
	if !p.nominator.TracksNominationInMemory(oldPod) {
		// No nomination change is recorded, so p.lock is not needed.
		p.nominator.UpdateNominatedPod(logger, oldPod, newPodInfo)
		return
	}
	p.lock.Lock()
	defer p.lock.Unlock()
	p.nominator.UpdateNominatedPod(logger, oldPod, newPodInfo)
	p.processNominationChangesUnlocked(logger)
}

// Add adds a pod to the active queue. It should be called only when a new pod
// is added so there is no chance the pod is already in active/unschedulable/backoff queues
func (p *PriorityQueue) Add(ctx context.Context, pod *v1.Pod) {
	p.lock.Lock()
	defer p.lock.Unlock()

	p.addPod(ctx, pod)
	p.processNominationChangesUnlocked(klog.FromContext(ctx))
}

// addPod adds a pod to the active queue, unless it's a pod group member,
// in which case it's added to its queued pod group.
func (p *PriorityQueue) addPod(ctx context.Context, pod *v1.Pod) {
	logger := klog.FromContext(ctx)
	pInfo := p.newQueuedPodInfo(ctx, pod)
	// addNominatedPod is called here unconditionally to ensure that the nomination of the added pod
	// (even if gated, and thus not entering activeQ) is properly recorded in the nominator.
	// Furthermore, this must be called before moveToActiveQ to prevent a potential data race,
	// where an active scheduler loop could pop and process the pod before its nomination is recorded.
	p.nominator.addNominatedPod(logger, pInfo.PodInfo, nil)
	if p.isPodGroupMember(pod) {
		p.addPodGroupMember(logger, pInfo)
		return
	}
	event := framework.EventUnscheduledPodAdd.Label()
	if pInfo.IsResize() {
		event = framework.AssignedPodResize
	}
	if added := p.moveToActiveQ(logger, pInfo, event, false, nil); added {
		p.activeQ.broadcast()
	}
}

// addPodGroupMember adds pInfo as a member of its pod group into the scheduling queue.
func (p *PriorityQueue) addPodGroupMember(logger klog.Logger, pInfo *framework.QueuedPodInfo) {
	rootInfoLookup, hasRoot := p.workloadForest.getRootLookupInfoForPod(logger, pInfo.Pod)
	if !hasRoot {
		// If the PodGroup object cannot be fetched, the pod cannot be scheduled.
		// It should be put into incompletePodGroupPods waiting for the pod group to be observed.
		p.incompletePodGroupPods.add(pInfo)
		logger.V(5).Info("Pod with pod group added to incompletePodGroupPods, waiting for one or more parent pod group objects to be observed", "podGroup", pInfo.Pod.Spec.SchedulingGroup.PodGroupName, "pod", klog.KObj(pInfo))
		return
	}
	p.addPodGroupMembers(logger, rootInfoLookup, []*framework.QueuedPodInfo{pInfo})
}

// addPodGroupMembers adds pInfos into the scheduling queue as members of the root group
// identified by rootInfoLookup. All pInfos have to belong to that root.
// The root is put into the queue only after all pInfos were added to it,
// so Pop never returns the root with only a part of pInfos.
// If the root is in flight (it's the last popped entity), pInfos are put into pendingPodGroupPods instead
// and join the root when it's requeued.
func (p *PriorityQueue) addPodGroupMembers(logger klog.Logger, rootInfoLookup *framework.QueuedPodGroupInfo, pInfos []*framework.QueuedPodInfo) {
	if len(pInfos) == 0 {
		return
	}
	// Get the pod references for the logs before the root is put into the queue. Once it's there,
	// it can be popped and its pods can be modified by the scheduling cycle while this goroutine logs them.
	podRefs := make([]klog.ObjectRef, 0, len(pInfos))
	for _, pInfo := range pInfos {
		podRefs = append(podRefs, klog.KObj(pInfo))
	}

	// If the root podgroup is in a queue, add all member pods to rootInfo before it gets popped.
	if entity, strategy := p.deleteFromAnyQueue(rootInfoLookup); entity != nil {
		// The root is out of the queues until it's requeued below, so the pods are added to it atomically.
		rootInfo := entity.(*framework.QueuedPodGroupInfo)
		for _, pInfo := range pInfos {
			rootInfo.AddPod(pInfo)
		}
		queue := p.requeueEntityWithQueueingStrategy(logger, rootInfo, strategy, framework.EventUnscheduledPodAdd.Label())
		if queue == activeQ || (p.isPopFromBackoffQEnabled && queue == backoffQ) {
			p.activeQ.broadcast()
		}
		logger.V(5).Info("Pods added to existing root group info", "rootType", rootInfoLookup.Type(), "root", klog.KObj(rootInfoLookup), "pods", podRefs, "queue", queue)
		return
	}

	if p.activeQ.isLastPoppedEntity(rootInfoLookup) {
		for _, pInfo := range pInfos {
			p.pendingPodGroupPods.add(pInfo)
		}
		logger.V(5).Info("Pods added to pending pod group pods, waiting for their root group to be requeued", "rootType", rootInfoLookup.Type(), "root", klog.KObj(rootInfoLookup), "pods", podRefs)
		return
	}

	// Create a new group as these are the first member pods in the queue.
	rootInfo := p.newQueuedPodGroupInfoFromRootLookup(logger, pInfos, rootInfoLookup)
	if added := p.moveToActiveQ(logger, rootInfo, framework.EventUnscheduledPodAdd.Label(), false, nil); added {
		p.activeQ.broadcast()
	}
	logger.V(5).Info("Pods were added to root group as the first member pods", "rootType", rootInfoLookup.Type(), "root", klog.KObj(rootInfoLookup), "pods", podRefs)
}

// deleteFromAnyQueue deletes an entity from any queue it may be in and returns
// the entity and the queueing strategy (matching the queue where the entity was found).
// If the entity is not found, it returns nil entity.
func (p *PriorityQueue) deleteFromAnyQueue(entityLookup framework.QueuedEntityInfo) (framework.QueuedEntityInfo, queueingStrategy) {
	if entity := p.activeQ.delete(entityLookup); entity != nil {
		return entity, queueImmediately
	}
	if entity := p.backoffQ.delete(entityLookup); entity != nil {
		return entity, queueAfterBackoff
	}
	if entity := p.unschedulableEntities.get(entityLookup); entity != nil {
		p.unschedulableEntities.delete(entity, entity.Gated())
		return entity, queueSkip
	}
	return nil, queueSkip
}

// Activate moves the given pods to activeQ.
// If a pod isn't found in unschedulableEntities or backoffQ and it's in-flight,
// the wildcard event is registered so that the pod will be requeued when it comes back.
// But, if a pod isn't found in unschedulableEntities or backoffQ and it's not in-flight (i.e., completely unknown pod),
// Activate would ignore the pod.
// If activating a pod that is a member of a pod group, the whole root pod group or composite pod group is activated.
func (p *PriorityQueue) Activate(logger klog.Logger, pods map[string]*v1.Pod) {
	p.lock.Lock()
	defer p.lock.Unlock()

	activated := false
	for _, pod := range pods {
		var entityLookup framework.QueuedEntityInfo
		if p.isPodGroupMember(pod) {
			var hasRoot bool
			entityLookup, hasRoot = p.workloadForest.getRootLookupInfoForPod(logger, pod)
			if !hasRoot {
				continue
			}
		} else {
			entityLookup = newQueuedPodInfoForLookup(pod)
		}
		if p.activate(logger, entityLookup) {
			activated = true
			continue
		}

		// If this pod is in-flight, register the activation event so that the pod will be requeued when it comes back.
		// Specifically in the in-tree plugins, this is for the scenario with the preemption plugin
		// where the async preemption API calls are all done or fail at some point before the Pod comes back to the queue.
		p.activeQ.addEventsIfPodInFlight(nil, pod, []fwk.ClusterEvent{framework.EventForceActivate})
	}

	if activated {
		p.activeQ.broadcast()
	}
}

func (p *PriorityQueue) activate(logger klog.Logger, entityLookup framework.QueuedEntityInfo) bool {
	var entity framework.QueuedEntityInfo
	var movesFromBackoffQ bool
	// Verify if the entity is present in unschedulableEntities or backoffQ.
	if entity = p.unschedulableEntities.get(entityLookup); entity == nil {
		// Entity may be present in the backoffQ. Try to delete the entity from the backoffQ now
		// to make sure it won't be popped from the backoffQ just before moving it to the activeQ.
		if entity = p.backoffQ.delete(entityLookup); entity == nil {
			// Entity is not present in the backoffQ. Don't activate it.
			return false
		}
		movesFromBackoffQ = true
	}

	if entity == nil {
		// Redundant safe check. We shouldn't reach here.
		utilruntime.HandleErrorWithLogger(logger, nil, "Internal error: cannot obtain entity")
		return false
	}

	return p.moveToActiveQ(logger, entity, framework.ForceActivate, movesFromBackoffQ, nil)
}

// SchedulingCycle returns current scheduling cycle.
func (p *PriorityQueue) SchedulingCycle() int64 {
	return p.activeQ.schedulingCycle()
}

// determineSchedulingHintForInFlightPod looks at the unschedulable plugins of the given Pod
// and determines the scheduling hint for this Pod while checking the events that happened during in-flight.
func (p *PriorityQueue) determineSchedulingHintForInFlightPod(logger klog.Logger, pInfo *framework.QueuedPodInfo) queueingStrategy {
	if len(pInfo.UnschedulablePlugins) == 0 && len(pInfo.PendingPlugins) == 0 {
		// No failed plugins are associated with this Pod.
		// Meaning something unusual (a temporal failure on kube-apiserver, etc) happened and this Pod gets moved back to the queue.
		// In this case, we should retry scheduling it because this Pod may not be retried until the next flush.
		return queueAfterBackoff
	}

	events, err := p.activeQ.clusterEventsForPod(logger, pInfo)
	if err != nil {
		utilruntime.HandleErrorWithLogger(logger, err, "Error getting cluster events for pod", "pod", klog.KObj(pInfo.Pod))
		return queueAfterBackoff
	}

	// check if there is an event that makes this Pod schedulable based on pInfo.UnschedulablePlugins.
	queueingStrategy := queueSkip
	for _, e := range events {
		logger.V(5).Info("Checking event for in-flight pod", "pod", klog.KObj(pInfo.Pod), "event", e.event.Label())

		switch p.isPodWorthRequeuing(logger, pInfo, e.event, e.oldObj, e.newObj, nil) {
		case queueSkip:
			continue
		case queueImmediately:
			// queueImmediately is the highest priority.
			// No need to go through the rest of the events.
			return queueImmediately
		case queueAfterBackoff:
			// replace schedulingHint with queueAfterBackoff
			queueingStrategy = queueAfterBackoff
			if pInfo.PendingPlugins.Len() == 0 {
				// We can return immediately because no Pending plugins, which only can make queueImmediately, registered in this Pod,
				// and queueAfterBackoff is the second highest priority.
				return queueAfterBackoff
			}
		}
	}
	return queueingStrategy
}

// AddUnschedulablePodIfNotPresent inserts a pod that cannot be scheduled into
// the queue, unless it is already in the queue or no longer eligible for requeueing.
// Pods that were deleted (NotFound) or already assigned to a node (unless awaiting
// deferred-resize evaluation) are dropped with nil error, and pods recreated with a
// different UID are rejected with ErrPodSuperseded.
func (p *PriorityQueue) AddUnschedulablePodIfNotPresent(ctx context.Context, pInfo *framework.QueuedPodInfo, podSchedulingCycle int64) error {
	p.lock.Lock()
	defer p.lock.Unlock()
	logger := klog.FromContext(ctx)
	// In any case, this Pod will be moved back to the queue and we should call Done.
	calledDone := false
	defer func() {
		if !calledDone {
			p.Done(pInfo.Pod.UID)
		}
	}()

	pod := pInfo.Pod
	clearNomination := func() {
		// Use the private nominator helper while holding p.lock; calling public
		// DeleteNominatedPodIfExists would re-acquire p.lock and deadlock under DRAPreemption.
		p.nominator.deleteNominatedPodIfExists(pod, false /* assumed */)
		p.processNominationChangesUnlocked(logger)
	}
	livePod, err := p.getLivePod(logger, pod)
	switch {
	case errors.Is(err, ErrPodSuperseded):
		clearNomination()
		return ErrPodSuperseded
	case apierrors.IsNotFound(err):
		logger.V(2).Info("Pod no longer exists in podLister, skipping requeue", "pod", klog.KObj(pod), "uid", pod.UID)
		clearNomination()
		return nil
	case err != nil:
		// Fail open on unexpected lister errors so transient failures never drop a live Pod.
		utilruntime.HandleErrorWithLogger(logger, err, "Failed to get pod from podLister, continuing requeue", "pod", klog.KObj(pod))
	default:
		// Skip requeueing pods already assigned to a node (e.g., extender timeout),
		// except bound pods with a pending deferred resize still awaiting scheduler evaluation.
		isLivePodDeferredResize := p.isInPlacePodVerticalScalingSchedulerPreemptionEnabled && resource.IsPodResizeDeferred(livePod) && !util.IsPodResizeSchedulerEvaluationCompleted(livePod)
		if len(livePod.Spec.NodeName) != 0 && !isLivePodDeferredResize {
			logger.V(2).Info("Pod is already assigned to a node in podLister, skipping requeue", "pod", klog.KObj(pod), "node", livePod.Spec.NodeName)
			clearNomination()
			return nil
		}
	}
	if p.unschedulableEntities.get(pInfo) != nil {
		return fmt.Errorf("Pod %v is already present in unschedulable queue", klog.KObj(pod))
	}

	if p.activeQ.has(pInfo) {
		return fmt.Errorf("Pod %v is already present in the active queue", klog.KObj(pod))
	}
	if p.backoffQ.has(pInfo) {
		return fmt.Errorf("Pod %v is already present in the backoff queue", klog.KObj(pod))
	}

	if len(pInfo.UnschedulablePlugins) == 0 && len(pInfo.PendingPlugins) == 0 {
		// This Pod came back because of some unexpected errors (e.g., a network issue).
		pInfo.ConsecutiveErrorsCount++
	} else {
		// This Pod is rejected by some plugins, not coming back due to unexpected errors (e.g., a network issue)
		pInfo.UnschedulableCount++
		// We should reset the error count because the error is gone.
		pInfo.ConsecutiveErrorsCount = 0
	}
	// Refresh the timestamp since the pod is re-added.
	pInfo.Timestamp = p.clock.Now()
	// We changed ConsecutiveErrorsCount or UnschedulableCount plus Timestamp, and now the calculated backoff time should be different,
	// removing the cached backoff time.
	pInfo.BackoffExpiration = time.Time{}
	// Clear the flush flag since the pod is returning to the queue after a scheduling attempt.
	pInfo.WasFlushedFromUnschedulable = false
	pInfo.FlushTimestamp = time.Time{}
	pInfo.PodSignature = p.signPod(ctx, pod)

	if p.isPodGroupMember(pod) {
		// Done has to be called before adding the unschedulable pod group member.
		// Otherwise, a race can happen when the pod is added to an active pod group,
		// and the Pop sees the pod being not Done'd.
		p.Done(pInfo.Pod.UID)
		calledDone = true
		// When the pod is a pod group member, process it in that context.
		p.addUnschedulablePodGroupMember(logger, pInfo)
		return nil
	}

	p.activeQ.clearPoppedEntity()
	rejectorPlugins := pInfo.UnschedulablePlugins.Union(pInfo.PendingPlugins)
	if !pInfo.IsResize() {
		for plugin := range rejectorPlugins {
			metrics.UnschedulableReason(plugin, pInfo.Pod.Spec.SchedulerName).Inc()
		}
	}

	// We check whether this Pod may change its scheduling result by any of events that happened during scheduling.
	schedulingHint := p.determineSchedulingHintForInFlightPod(logger, pInfo)

	// Done has to be called before requeueing the pod. Otherwise, a race can happen
	// when the pod is re-added to activeQ/backoffQ and a concurrent Pop picks it up
	// before Done is called: Pop finds the UID still in inFlightPods and silently
	// discards the pod, causing it to be permanently lost from the queue.
	// The same reasoning applies to pod group members above.
	p.Done(pInfo.Pod.UID)
	calledDone = true

	// In this case, we try to requeue this Pod to activeQ/backoffQ.
	queue := p.requeueEntityWithQueueingStrategy(logger, pInfo, schedulingHint, framework.ScheduleAttemptFailure)
	logger.V(3).Info("Pod moved to an internal scheduling queue", "pod", klog.KObj(pod), "event", framework.ScheduleAttemptFailure, "queue", queue, "schedulingCycle", podSchedulingCycle, "hint", schedulingHint, "unschedulable plugins", rejectorPlugins)
	if queue == activeQ || (p.isPopFromBackoffQEnabled && queue == backoffQ) {
		// When the Pod is moved to activeQ, need to let p.cond know so that the Pod will be pop()ed out.
		p.activeQ.broadcast()
	}

	return nil
}

// addUnschedulablePodGroupMember adds pInfo as a member of its pod group into the scheduling queue.
func (p *PriorityQueue) addUnschedulablePodGroupMember(logger klog.Logger, pInfo *framework.QueuedPodInfo) {
	rejectorPlugins := pInfo.UnschedulablePlugins.Union(pInfo.PendingPlugins)
	for plugin := range rejectorPlugins {
		metrics.UnschedulableReason(plugin, pInfo.Pod.Spec.SchedulerName).Inc()
	}

	// Pod should be just re-added to the scheduling queue, because the queued pod group
	// can be in any state. addPodGroupMember handles all possible cases.
	p.addPodGroupMember(logger, pInfo)
}

// AddAttemptedPodGroupIfNeeded adds an attempted pod group back to scheduling queue.
// If there are no pending pods, it will not add the pod group back to the queue.
// Should be called synchronously to the pod group scheduling cycle.
// If the pod group scheduling succeeded, the remaining pods of the pod group will be
// requeued directly to the active queue instead of backoff.
// If there were unschedulable pods remaining, the pod group will preserve its timestamp,
// to trigger preemption immediately after the current cycle, unless a higher priority
// pod or pod group comes in between.
func (p *PriorityQueue) AddAttemptedPodGroupIfNeeded(logger klog.Logger, pgInfo *framework.QueuedPodGroupInfo, schedulingCycle int64, status *fwk.Status) error {
	p.lock.Lock()
	defer p.lock.Unlock()

	if p.unschedulableEntities.get(pgInfo) != nil {
		return fmt.Errorf("pod group %v is already present in unschedulable queue", klog.KObj(pgInfo))
	}

	if p.activeQ.has(pgInfo) {
		return fmt.Errorf("pod group %v is already present in the active queue", klog.KObj(pgInfo))
	}
	if p.backoffQ.has(pgInfo) {
		return fmt.Errorf("pod group %v is already present in the backoff queue", klog.KObj(pgInfo))
	}

	p.activeQ.clearPoppedEntity()
	// Get the pending pods and put them into the pod group.
	var pendingPods []*framework.QueuedPodInfo
	for _, leafPodGroup := range p.workloadForest.getLeafPodGroups(logger, pgInfo) {
		pods := p.pendingPodGroupPods.clear(leafPodGroup.Namespace, leafPodGroup.Name)
		pendingPods = append(pendingPods, pods...)
	}
	if len(pendingPods) == 0 {
		// No pending pods, nothing to requeue.
		return nil
	}
	// hadUnschedulableOrErrorPods is true if at least one pod of the pod group in this scheduling cycle was unschedulable or had an error.
	hadUnschedulableOrErrorPods := hasIntersection(pgInfo, pendingPods)

	rootInfo := p.workloadForest.buildQueuedPodGroupInfo(logger, pgInfo)
	if rootInfo == nil {
		// This case shouldn't happen, because if the pod group was removed,
		// pods should be put in the incompletePodGroupPods first, making pendingPods empty.
		for _, pInfo := range pendingPods {
			p.incompletePodGroupPods.add(pInfo)
		}
		logger.Error(nil, "Root group no longer exists on requeue attempt, decomposed and moved pods to incompletePodGroupPods", "rootType", pgInfo.Type(), "root", klog.KObj(pgInfo))
		return nil
	}

	for _, pInfo := range pendingPods {
		rootInfo.AddPod(pInfo)
	}
	rootInfo.QueueingParams = pgInfo.QueueingParams
	pgInfo = rootInfo

	requeueWithoutBackoff := false
	preserveTimestamp := false

	if status.IsSuccess() {
		// If the scheduling attempt of the pod group succeeded, requeue remaining pods directly to active queue.
		requeueWithoutBackoff = true
		// If there are remaining unschedulable or error pods, preserve timestamp, so that subsequent
		// scheduling attempt triggers preemption immediately for the podgroup.
		preserveTimestamp = hadUnschedulableOrErrorPods
		// We should reset the error and unschedulable count, because the scheduling was successful.
		pgInfo.ConsecutiveErrorsCount = 0
		pgInfo.UnschedulableCount = 0
	} else if status.IsRejected() {
		// This Pod group is rejected by some plugins, not coming back due to unexpected errors (e.g., a network issue).
		pgInfo.UnschedulableCount++
		// We should reset the error count because the error is gone.
		pgInfo.ConsecutiveErrorsCount = 0
		// We changed ConsecutiveErrorsCount or UnschedulableCount plus Timestamp, and now
		// the calculated backoff time should be different, removing the cached backoff time.
		pgInfo.BackoffExpiration = time.Time{}
	} else {
		// This Pod group came back because of some unexpected errors (e.g., a network issue).
		pgInfo.ConsecutiveErrorsCount++
		// We changed ConsecutiveErrorsCount or UnschedulableCount plus Timestamp, and now
		// the calculated backoff time should be different, removing the cached backoff time.
		pgInfo.BackoffExpiration = time.Time{}
	}

	if !preserveTimestamp {
		pgInfo.Timestamp = p.clock.Now()
	}

	// Clear the flush flag since the pod is returning to the queue after a scheduling attempt.
	pgInfo.WasFlushedFromUnschedulable = false
	pgInfo.FlushTimestamp = time.Time{}

	rejectorPlugins := pgInfo.UnschedulablePlugins.Union(pgInfo.PendingPlugins)

	// Try to requeue this pod group to activeQ or backoffQ.
	// If the PreEnqueue fails for this pod group, it will be moved to the unschedulableEntities.
	// Get the log values before moving to activeQ, because accessing these values later can race with scheduling cycle.
	rootType, rootRef := rootInfo.Type(), klog.KObj(rootInfo)
	queue := unschedulableQ
	if !requeueWithoutBackoff && p.backoffQ.isEntityBackingoff(pgInfo) {
		if added := p.moveToBackoffQ(logger, pgInfo, framework.ScheduleAttemptFailure, nil); added {
			queue = backoffQ
		}
	} else {
		if added := p.moveToActiveQ(logger, pgInfo, framework.ScheduleAttemptFailure, false, nil); added {
			queue = activeQ
		}
	}
	logger.V(3).Info("Pod group moved to an internal scheduling queue", "rootType", rootType, "root", rootRef, "event", framework.ScheduleAttemptFailure, "queue", queue, "schedulingCycle", schedulingCycle, "unschedulable plugins", rejectorPlugins)
	if queue == activeQ || (p.isPopFromBackoffQEnabled && queue == backoffQ) {
		// When the Pod group is moved to activeQ, need to let p.cond know so that the Pod will be pop()ed out.
		p.activeQ.broadcast()
	}

	return nil
}

// hasIntersection returns true if any pod in slice is queued in pgInfo.
func hasIntersection(pgInfo *framework.QueuedPodGroupInfo, slice []*framework.QueuedPodInfo) bool {
	uids := sets.New[types.UID]()
	for pInfo := range pgInfo.ForEachPodInfo() {
		uids.Insert(pInfo.Pod.UID)
	}

	for _, pInfo := range slice {
		if uids.Has(pInfo.Pod.UID) {
			return true
		}
	}
	return false
}

// flushBackoffQCompleted Moves all pods from backoffQ which have completed backoff in to activeQ
func (p *PriorityQueue) flushBackoffQCompleted(logger klog.Logger) {
	p.lock.Lock()
	defer p.lock.Unlock()
	activated := false
	podsCompletedBackoff := p.backoffQ.popAllBackoffCompleted(logger)
	for _, pInfo := range podsCompletedBackoff {
		if added := p.moveToActiveQ(logger, pInfo, framework.BackoffComplete, true, nil); added {
			activated = true
		}
	}
	if activated {
		p.activeQ.broadcast()
	}
}

// flushUnschedulableEntitiesLeftover moves entities which stay in unschedulableEntities
// longer than podMaxInUnschedulablePodsDuration to backoffQ or activeQ.
func (p *PriorityQueue) flushUnschedulableEntitiesLeftover(logger klog.Logger) {
	p.lock.Lock()
	defer p.lock.Unlock()

	var entitiesToMove []framework.QueuedEntityInfo
	currentTime := p.clock.Now()
	for _, entity := range p.unschedulableEntities.entityInfoMap {
		lastScheduleTime := entity.GetTimestamp()
		if flushTime := entity.GetFlushTimestamp(); flushTime.After(lastScheduleTime) {
			lastScheduleTime = flushTime
		}
		// TODO(macsko): Once the PodGroups support queueing hints, we may want to extend the max duration for PodGroups.
		if currentTime.Sub(lastScheduleTime) > p.podMaxInUnschedulablePodsDuration {
			entity.SetWasFlushedFromUnschedulable(true)
			entity.SetFlushTimestamp(currentTime)
			entitiesToMove = append(entitiesToMove, entity)
		}
	}

	if len(entitiesToMove) > 0 {
		p.moveEntitiesToActiveOrBackoffQueue(logger, entitiesToMove, framework.EventUnschedulableTimeout, nil, nil, nil)
	}
}

// Pop removes the head of the active queue and returns it. It blocks if the
// activeQ is empty and waits until a new item is added to the queue. It
// increments scheduling cycle when a pod is popped.
// Note: This method should NOT be locked by the p.lock at any moment,
// as it would lead to scheduling throughput degradation.
func (p *PriorityQueue) Pop(logger klog.Logger) (framework.QueuedEntityInfo, error) {
	return p.activeQ.pop(logger)
}

// Done must be called for pod returned by Pop. This allows the queue to
// keep track of which pods are currently being processed.
func (p *PriorityQueue) Done(pod types.UID) {
	p.activeQ.done(pod)
}

func (p *PriorityQueue) InFlightPods() []*v1.Pod {
	return p.activeQ.listInFlightPods()
}

// Update updates a pod in the active or backoff queue if present. Otherwise, it removes
// the entity from the unschedulable queue if pod is updated in a way that it may
// become schedulable and adds the updated one to the active queue.
// If pod is not present in any of the queues, it is added to the active queue.
func (p *PriorityQueue) Update(ctx context.Context, oldPod, newPod *v1.Pod) {
	p.lock.Lock()
	defer p.lock.Unlock()

	p.updatePod(ctx, oldPod, newPod)
	p.processNominationChangesUnlocked(klog.FromContext(ctx))
}

func (p *PriorityQueue) updatePod(ctx context.Context, oldPod, newPod *v1.Pod) {
	logger := klog.FromContext(ctx)
	if _, err := p.getLivePod(logger, newPod); errors.Is(err, ErrPodSuperseded) {
		// Update() calls processNominationChangesUnlocked after updatePod returns.
		p.nominator.deleteNominatedPodIfExists(oldPod, false /* assumed */)
		return
	}

	// Because the pod itself is being updated here, events are associated with the resource TargetPod.
	events := framework.PodSchedulingPropertiesChange(newPod, oldPod, true)

	var entityLookup framework.QueuedEntityInfo
	if p.isPodGroupMember(oldPod) {
		var hasRoot bool
		entityLookup, hasRoot = p.workloadForest.getRootLookupInfoForPod(logger, oldPod)
		if !hasRoot {
			if pInfo := p.incompletePodGroupPods.update(newPod); pInfo != nil {
				p.nominator.UpdateNominatedPod(logger, oldPod, pInfo.PodInfo)
				pInfo.PodSignature = p.signPod(ctx, newPod)
			}
			return
		}
	} else {
		entityLookup = newQueuedPodInfoForLookup(oldPod)
	}

	updated := false
	inFlight := false
	// Run the following code under the activeQ lock to make sure that in the meantime entity is not popped from either activeQ or backoffQ.
	// This way, the event will be registered or the entity will be updated consistently.
	// Locking only the part of Update method is sufficient, because in the other part the entity is in the unschedulableEntities,
	// which is protected by p.lock anyway.
	p.activeQ.underLock(func(unlockedActiveQ unlockedActiveQueuer) {
		// The inflight pod will be requeued using the latest version from the informer cache, which matches what the event delivers.
		// Record this Pod update because
		// this update may make the Pod schedulable in case it gets rejected and comes back to the queue.
		// We can clean it up once we change updatePodInSchedulingQueue to call MoveAllToActiveOrBackoffQueue.
		// See https://github.com/kubernetes/kubernetes/pull/125578#discussion_r1648338033 for more context.
		if exists := unlockedActiveQ.addEventsIfPodInFlight(oldPod, newPod, events); exists {
			logger.V(6).Info("The pod doesn't need to be queued for now because it's being scheduled and will be queued back if necessary", "pod", klog.KObj(newPod))
			updated = true
			inFlight = true
			return
		}
		// If the entity is already in the active queue, just update the pod there.
		if pInfo := unlockedActiveQ.update(newPod, entityLookup); pInfo != nil {
			p.nominator.UpdateNominatedPod(logger, oldPod, pInfo.PodInfo)
			pInfo.PodSignature = p.signPod(ctx, newPod)
			updated = true
			return
		}

		// If the entity is in the backoff queue, update the pod there.
		if pInfo := p.backoffQ.update(newPod, entityLookup); pInfo != nil {
			p.nominator.UpdateNominatedPod(logger, oldPod, pInfo.PodInfo)
			pInfo.PodSignature = p.signPod(ctx, newPod)
			updated = true
			return
		}
	})

	if inFlight && p.nominator.TracksNominationInMemory(newPod) && nominatedNodeName(oldPod) != nominatedNodeName(newPod) {
		// The pod object of an in-flight pod is not kept in any queue, but a
		// changed nominated node name must still reach the nominator. Otherwise
		// a nomination that was cleared or moved through the API, for example
		// by preemption for another pod, would stay in memory if the scheduling
		// cycle of the pod fails without a new nomination.
		p.nominator.UpdateNominatedPod(logger, oldPod, &framework.PodInfo{Pod: newPod})
	}

	if updated {
		return
	}

	// If the pod is in the unschedulable queue, updating it may make it schedulable.
	if entity := p.unschedulableEntities.get(entityLookup); entity != nil {
		pInfo, err := entity.Update(newPod)
		if err != nil {
			logger.Error(err, "Failed to update pod in an entity", "type", entity.Type(), "entity", klog.KObj(entity), "pod", klog.KObj(newPod))
			// Handle this case gracefully by adding the newPod to the queue.
			p.addPod(ctx, newPod)
			return
		}
		p.nominator.UpdateNominatedPod(logger, oldPod, pInfo.PodInfo)
		pInfo.PodSignature = p.signPod(ctx, newPod)

		// When unscheduled Pods are updated, we check with QueueingHint
		// whether the update may make the entities schedulable.
		// Plugins have to implement a QueueingHint for Pod/Update event
		// if the rejection from them could be resolved by updating unscheduled Pods itself.
		// One update can produce several events. Take the strongest hint across all of them and requeue once:
		// requeueing per event would re-evaluate an entity that has already left unschedulableEntities.
		strategy, event := queueSkip, ""
		for _, evt := range events {
			if hint := p.isEntityWorthRequeuing(logger, entity, evt, oldPod, newPod, nil); hint > strategy {
				strategy, event = hint, evt.Label()
			}
			if strategy == queueImmediately {
				break
			}
		}

		// Capture the entity type and reference before requeueing. Once the entity is added to activeQ,
		// it can be popped and processed before this goroutine logs the update. The scheduling cycle can
		// then mutate fields accessed by Type and KObj.
		entityType, entityRef := entity.Type(), klog.KObj(entity)
		queue := p.requeueEntityWithQueueingStrategy(logger, entity, strategy, event)

		if queue != unschedulableQ {
			logger.V(5).Info("Entity moved to an internal scheduling queue because the Pod is updated", "type", entityType, "entity", entityRef, "pod", klog.KObj(newPod), "event", event, "queue", queue)
		}
		if queue == activeQ || (p.isPopFromBackoffQEnabled && queue == backoffQ) {
			p.activeQ.broadcast()
		}
		return
	}

	if p.isPodGroupMember(newPod) {
		if pInfo := p.pendingPodGroupPods.update(newPod); pInfo != nil {
			p.nominator.UpdateNominatedPod(logger, oldPod, pInfo.PodInfo)
			pInfo.PodSignature = p.signPod(ctx, newPod)
			return
		}
	}
	// If the entity is not in any of the queues, we add it.
	p.addPod(ctx, newPod)
}

// decreaseUnschedulableReasonMetric decreases the metrics for the rejector plugins
// which are both UnschedulablePlugins and PendingPlugins.
func decreaseUnschedulableReasonMetric(entity framework.QueuedEntityInfo) {
	for pInfo := range entity.ForEachPodInfo() {
		if pInfo.IsResize() {
			continue
		}
		for plugin := range pInfo.UnschedulablePlugins.Union(pInfo.PendingPlugins) {
			metrics.UnschedulableReason(plugin, pInfo.Pod.Spec.SchedulerName).Dec()
		}
	}
}

// Delete deletes the entity from activeQ, backoffQ or unschedulableEntities.
// It assumes the pod is only in one structure.
func (p *PriorityQueue) Delete(logger klog.Logger, pod *v1.Pod) {
	p.lock.Lock()
	defer p.lock.Unlock()

	p.nominator.deleteNominatedPodIfExists(pod, false /* assumed */)
	if p.isPodGroupMember(pod) {
		p.deletePodGroupMember(logger, pod)
	} else {
		p.deletePod(pod)
	}
	p.processNominationChangesUnlocked(logger)
}

// deletePodGroupMember removes a pod from its pod group in the queue.
// If the pod group is empty after removal, the pod group is removed from the queue.
func (p *PriorityQueue) deletePodGroupMember(logger klog.Logger, pod *v1.Pod) {
	rootInfoLookup, hasRoot := p.workloadForest.getRootLookupInfoForPod(logger, pod)
	if !hasRoot {
		pInfo := p.incompletePodGroupPods.delete(pod)
		if pInfo == nil {
			return
		}
		// Drop metric for deleted pod.
		for plugin := range pInfo.UnschedulablePlugins.Union(pInfo.PendingPlugins) {
			metrics.UnschedulableReason(plugin, pInfo.Pod.Spec.SchedulerName).Dec()
		}
		logger.V(5).Info("Pod deleted from incompletePodGroupPods", "pod", klog.KObj(pInfo), "podGroup", pInfo.Pod.Spec.SchedulingGroup.PodGroupName)
		return
	}

	entity, strategy := p.deleteFromAnyQueue(rootInfoLookup)
	if entity == nil {
		pInfo := p.pendingPodGroupPods.delete(pod)
		if pInfo == nil {
			return
		}

		logger.V(5).Info("Pod belonging to a root group got deleted from pending pod group info", "rootType", rootInfoLookup.Type(), "root", klog.KObj(rootInfoLookup), "pod", klog.KObj(pInfo))
		// Drop metric for deleted pod.
		for plugin := range pInfo.UnschedulablePlugins.Union(pInfo.PendingPlugins) {
			metrics.UnschedulableReason(plugin, pInfo.Pod.Spec.SchedulerName).Dec()
		}
		return
	}
	pgInfo := entity.(*framework.QueuedPodGroupInfo)

	pInfo := pgInfo.RemovePod(pod)
	if pInfo != nil {
		// Drop metric for deleted pod.
		for plugin := range pInfo.UnschedulablePlugins.Union(pInfo.PendingPlugins) {
			metrics.UnschedulableReason(plugin, pInfo.Pod.Spec.SchedulerName).Dec()
		}
		logger.V(5).Info("Pod deleted from existing root group info", "rootType", pgInfo.Type(), "root", klog.KObj(pgInfo), "pod", klog.KObj(pInfo))
	}
	if !pgInfo.HasQueuedPodInfos() {
		// The pod group is empty, so don't add it back to any queue.
		return
	}

	queue := p.requeueEntityWithQueueingStrategy(logger, pgInfo, strategy, framework.EventUnscheduledPodAdd.Label())
	if queue == activeQ || (p.isPopFromBackoffQEnabled && queue == backoffQ) {
		p.activeQ.broadcast()
	}
}

// ErrPodSuperseded is returned by AddUnschedulablePodIfNotPresent when the Pod that finished
// this scheduling attempt is no longer the Pod that owns its namespace/name.
var ErrPodSuperseded = errors.New("pod was recreated during its scheduling attempt")

// getLivePod looks up pod in podLister and checks whether pod still owns its
// namespace/name. It returns ErrPodSuperseded if podLister holds a different UID,
// or any error returned by podLister (such as NotFound).
//
// Callers must hold p.lock. Because the informer updates its indexer before
// invoking queue Add/Delete handlers (which also acquire p.lock), once a Pod is
// deleted or recreated in the indexer this lookup observes the updated state under p.lock.
func (p *PriorityQueue) getLivePod(logger klog.Logger, pod *v1.Pod) (*v1.Pod, error) {
	livePod, err := p.podLister.Pods(pod.Namespace).Get(pod.Name)
	if err != nil {
		return nil, err
	}
	if livePod.UID != pod.UID {
		logger.V(2).Info("Pod was recreated with a different UID, ignoring stale queue operation for the previous instance",
			"pod", klog.KObj(pod), "staleUID", pod.UID, "currentUID", livePod.UID)
		return nil, ErrPodSuperseded
	}
	return livePod, nil
}

// deletePod removes an individual pod from the queue.
func (p *PriorityQueue) deletePod(pod *v1.Pod) {
	pInfoLookup := newQueuedPodInfoForLookup(pod)

	// Check activeQ
	if entity := p.activeQ.delete(pInfoLookup); entity != nil {
		// Drop metric for deleted pod.
		decreaseUnschedulableReasonMetric(entity)
		return
	}

	// Check backoffQ
	if entity := p.backoffQ.delete(pInfoLookup); entity != nil {
		// Drop metric for deleted pod.
		decreaseUnschedulableReasonMetric(entity)
		return
	}

	// Check unschedulableEntities
	if entity := p.unschedulableEntities.get(pInfoLookup); entity != nil {
		p.unschedulableEntities.delete(entity, entity.Gated())
		// Drop metric for deleted pod.
		decreaseUnschedulableReasonMetric(entity)
	}
}

// AddGenericPodGroup adds a PodGroup or CompositePodGroup object to the queue,
// requeuing all pods associated with the group.
func (p *PriorityQueue) AddGenericPodGroup(logger klog.Logger, gpg *fwk.GenericPodGroup) {
	p.lock.Lock()
	defer p.lock.Unlock()

	p.workloadForest.addGenericPodGroup(gpg)

	rootInfoLookup, hasRoot := p.workloadForest.getRootLookupInfo(logger, gpg.GetKey())
	if !hasRoot {
		// If the root does not exist, then pods should stay in the incompletePodGroupPods.
		return
	}

	p.activeQ.underLock(func(unlockedActiveQ unlockedActiveQueuer) {
		entity := p.getEntityFromAnyQueue(unlockedActiveQ, rootInfoLookup)
		if entity == nil {
			return
		}
		// This can only happen when the root is a CompositePodGroup.
		// It's not possible for regular PodGroup to be present in the queue as a root, when the Add event comes.
		rootInfo := entity.(*framework.QueuedPodGroupInfo)
		subtree := p.workloadForest.buildPodGroupInfo(logger, gpg, sets.New[fwk.EntityKey]())
		rootInfo.AddSubtree(subtree)
		logger.V(5).Info("New group added to the existing root group", "rootType", rootInfo.Type(), "root", klog.KObj(rootInfo), "groupType", gpg.GetType(), "group", klog.KObj(gpg))
	})

	pgs := p.workloadForest.getLeafPodGroups(logger, rootInfoLookup)
	var pInfos []*framework.QueuedPodInfo
	for _, pg := range pgs {
		pInfos = append(pInfos, p.incompletePodGroupPods.clear(pg.Namespace, pg.Name)...)
	}

	// Pods removed from incompletePodGroupPods have to be added to the root in a single step.
	// Adding them one by one would let Pop take the root before the remaining pods join it.
	p.addPodGroupMembers(logger, rootInfoLookup, pInfos)
	logger.V(5).Info("New group was added to the root group and its pods were attempted to be moved from incompletePodGroupPods to the queue", "rootType", rootInfoLookup.Type(), "root", klog.KObj(rootInfoLookup), "groupType", gpg.GetType(), "group", klog.KObj(gpg), "podsLen", len(pInfos))
}

// UpdateGenericPodGroup updates an existing PodGroup or CompositePodGroup object in the queue.
func (p *PriorityQueue) UpdateGenericPodGroup(logger klog.Logger, gpg *fwk.GenericPodGroup) {
	p.lock.Lock()
	defer p.lock.Unlock()

	p.workloadForest.updateGenericPodGroup(gpg)
	rootInfoLookup, hasRoot := p.workloadForest.getRootLookupInfo(logger, gpg.GetKey())
	if !hasRoot {
		return
	}

	p.activeQ.underLock(func(unlockedActiveQ unlockedActiveQueuer) {
		entity := p.getEntityFromAnyQueue(unlockedActiveQ, rootInfoLookup)
		if entity == nil {
			return
		}
		rootInfo := entity.(*framework.QueuedPodGroupInfo)
		rootInfo.UpdateGenericPodGroup(gpg)
		logger.V(5).Info("Group in the scheduling queue was updated for the root group", "rootType", rootInfo.Type(), "root", klog.KObj(rootInfo), "groupType", gpg.GetType(), "group", klog.KObj(gpg))
	})
}

// DeleteGenericPodGroup removes a PodGroup or CompositePodGroup object from the queue.
func (p *PriorityQueue) DeleteGenericPodGroup(logger klog.Logger, gpg *fwk.GenericPodGroup) {
	p.lock.Lock()
	defer p.lock.Unlock()

	rootInfoLookup, hadRoot := p.workloadForest.getRootLookupInfo(logger, gpg.GetKey())
	if !hadRoot {
		p.workloadForest.deleteGenericPodGroup(gpg)
		return
	}
	leafPGs := p.workloadForest.getLeafPodGroups(logger, rootInfoLookup)
	p.workloadForest.deleteGenericPodGroup(gpg)

	entity, strategy := p.deleteFromAnyQueue(rootInfoLookup)
	if entity == nil {
		if !p.activeQ.isLastPoppedEntity(rootInfoLookup) {
			// Root PodGroup/CompositePodGroup isn't pending or enqueued.
			// No pods are tracked for that group in the queue,
			// because in such case they are either scheduled or the group has no pods left.
			return
		}
		// Get the pending pods and move them to incompletePodGroupPods, if no root exists.
		var pendingPods []*framework.QueuedPodInfo
		for _, pg := range leafPGs {
			pendingPods = append(pendingPods, p.pendingPodGroupPods.clear(pg.Namespace, pg.Name)...)
		}
		if len(pendingPods) == 0 {
			// No pending pods, nothing to move.
			return
		}
		for _, pInfo := range pendingPods {
			_, staysPending := p.workloadForest.getRootLookupInfoForPod(logger, pInfo.Pod)
			if staysPending {
				p.pendingPodGroupPods.add(pInfo)
			} else {
				p.incompletePodGroupPods.add(pInfo)
			}
		}
		logger.V(5).Info("Group deleted from the root group, enqueued pending pods to incompletePodGroupPods", "rootType", rootInfoLookup.Type(), "root", klog.KObj(rootInfoLookup), "groupType", gpg.GetType(), "group", klog.KObj(gpg), "pods", len(pendingPods))
		return
	}

	rootInfo := entity.(*framework.QueuedPodGroupInfo)
	removedPods := rootInfo.RemoveGenericPodGroup(gpg)
	for _, pInfo := range removedPods {
		p.incompletePodGroupPods.add(pInfo)
	}

	logger.V(5).Info("Group deleted from root group, decomposed and enqueued pods to incompletePodGroupPods", "rootType", rootInfo.Type(), "root", klog.KObj(rootInfo), "groupType", gpg.GetType(), "group", klog.KObj(gpg), "pods", len(removedPods))
	if !rootInfo.HasQueuedPodInfos() {
		return
	}

	queue := p.requeueEntityWithQueueingStrategy(logger, rootInfo, strategy, framework.EventUnscheduledPodUpdate.Label())
	if queue == activeQ || (p.isPopFromBackoffQEnabled && queue == backoffQ) {
		p.activeQ.broadcast()
	}
}

// NOTE: this function assumes a lock has been acquired in the caller.
// moveAllToActiveOrBackoffQueue moves all pods from unschedulableEntities to activeQ or backoffQ.
// This function adds all pods and then signals the condition variable to ensure that
// if Pop() is waiting for an entity, it receives the signal after all the pods are in the
// queue and the head is the highest priority pod.
func (p *PriorityQueue) moveAllToActiveOrBackoffQueue(logger klog.Logger, event fwk.ClusterEvent, oldObj, newObj interface{}, preCheck PreEnqueueCheck) {
	if !p.isEventOfInterest(logger, event) {
		// No plugin is interested in this event.
		// Return early before iterating all entities in unschedulableEntities for preCheck.
		return
	}

	entities, hintKeys := p.collectEntitiesToEvaluate(logger, event, oldObj, newObj, preCheck)
	p.moveEntitiesToActiveOrBackoffQueue(logger, entities, event, oldObj, newObj, hintKeys)
}

// collectEntitiesToEvaluate determines which unschedulable entities should be evaluated
// for requeueing based on the event. If PreQueueingHintFns narrow the set, only targeted
// entities are returned; otherwise all entities passing preCheck are returned.
//
// NOTE: this function assumes lock has been acquired in caller
func (p *PriorityQueue) collectEntitiesToEvaluate(logger klog.Logger, event fwk.ClusterEvent, oldObj, newObj interface{}, preCheck PreEnqueueCheck) ([]framework.QueuedEntityInfo, *preQueueingHintPodKeys) {
	hintKeys := p.runPreQueueingHintPlugins(logger, event, oldObj, newObj)

	if hintKeys != nil && !hintKeys.evaluateAllPods {
		logger.V(5).Info("PreQueueingHint narrowed pod set", "candidates", hintKeys.candidatePods.Len(), "total", len(p.unschedulableEntities.entityInfoMap))
		// Directly look up entities for pods identified by PreQueueingHint.
		entities := make([]framework.QueuedEntityInfo, 0, hintKeys.candidatePods.Len())
		seen := make(map[string]bool)
		for nn := range hintKeys.candidatePods {
			entityKey := fwk.PodKey(nn.Namespace, nn.Name).String()
			if entity, exists := p.unschedulableEntities.entityInfoMap[entityKey]; exists {
				if preCheck == nil || preCheck(entity) {
					entities = append(entities, entity)
				}
				continue
			}
			// If not found as standalone pod, check if it belongs to a group hierarchy.
			if !p.isGenericWorkloadEnabled {
				continue
			}
			pod, err := p.podLister.Pods(nn.Namespace).Get(nn.Name)
			if err != nil {
				if apierrors.IsNotFound(err) {
					logger.V(5).Info("Pod from PreQueueingHint not found in podLister during group lookup", "pod", nn)
				} else {
					utilruntime.HandleErrorWithLogger(logger, err, "Failed to get pod for group lookup", "pod", nn)
				}
				continue
			}
			if !p.isPodGroupMember(pod) {
				continue
			}
			rootLookup, hasRoot := p.workloadForest.getRootLookupInfoForPod(logger, pod)
			if !hasRoot {
				continue
			}
			// rootLookup has the same key as the stored entity, so dedup before the lookup.
			rootKey := queuedEntityKeyFunc(rootLookup)
			if seen[rootKey] {
				continue
			}
			seen[rootKey] = true
			entity := p.unschedulableEntities.get(rootLookup)
			if entity == nil {
				continue
			}
			if preCheck == nil || preCheck(entity) {
				entities = append(entities, entity)
			}
		}
		return entities, hintKeys
	}

	// No narrowing — evaluate all unschedulable entities.
	entities := make([]framework.QueuedEntityInfo, 0, len(p.unschedulableEntities.entityInfoMap))
	for _, entity := range p.unschedulableEntities.entityInfoMap {
		if preCheck == nil || preCheck(entity) {
			entities = append(entities, entity)
		}
	}
	return entities, hintKeys
}

// MoveAllToActiveOrBackoffQueue moves all pods from unschedulableEntities to activeQ or backoffQ.
// This function adds all pods and then signals the condition variable to ensure that
// if Pop() is waiting for an item, it receives the signal after all the pods are in the
// queue and the head is the highest priority pod.
func (p *PriorityQueue) MoveAllToActiveOrBackoffQueue(logger klog.Logger, event fwk.ClusterEvent, oldObj, newObj interface{}, preCheck PreEnqueueCheck) {
	p.lock.Lock()
	defer p.lock.Unlock()
	p.moveAllToActiveOrBackoffQueue(logger, event, oldObj, newObj, preCheck)
}

// requeueEntityWithQueueingStrategy tries to requeue entity to activeQ, backoffQ or unschedulable pod pool based on schedulingHint.
// It returns the queue name entity goes.
//
// NOTE: this function assumes lock has been acquired in caller
func (p *PriorityQueue) requeueEntityWithQueueingStrategy(logger klog.Logger, entity framework.QueuedEntityInfo, strategy queueingStrategy, event string) string {
	if strategy == queueSkip {
		// Current Gate status is required for already exisiting entities. For new entities, this parameter is ignored/unused by addPod/addPodGroup.
		p.unschedulableEntities.addOrUpdate(entity, entity.Gated(), event, &strategy)
		return unschedulableQ
	}

	// Entity might have completed its backoff time while being in unschedulableEntities,
	// so we should check isEntityBackingoff before moving the entity to backoffQ.
	if strategy == queueAfterBackoff && p.backoffQ.isEntityBackingoff(entity) {
		if added := p.moveToBackoffQ(logger, entity, event, &strategy); added {
			return backoffQ
		}
		return unschedulableQ
	}

	// Reach here if schedulingHint is QueueImmediately, or schedulingHint is Queue but the entity is not backing off.
	if added := p.moveToActiveQ(logger, entity, event, false, &strategy); added {
		return activeQ
	}
	// Entity is gated. We don't have to push it back to unschedulable queue, because moveToActiveQ should already have done that.
	return unschedulableQ
}

// NOTE: this function assumes lock has been acquired in caller
func (p *PriorityQueue) moveEntitiesToActiveOrBackoffQueue(logger klog.Logger, entityInfoList []framework.QueuedEntityInfo, event fwk.ClusterEvent, oldObj, newObj interface{}, hintKeys *preQueueingHintPodKeys) {
	if !p.isEventOfInterest(logger, event) {
		// No plugin is interested in this event.
		return
	}

	activated := false
	for _, entity := range entityInfoList {
		// As an optimization, we avoid re-evaluating gated entities for events unrelated to their gating plugin.
		// However, wildcard events (e.g., periodic flushes) always trigger re-evaluation to entities pods don't
		// get stuck due to incomplete or incorrect queueing hints.
		if entity.Gated() && !framework.ClusterEventIsWildCard(event) && !framework.MatchAnyClusterEvent(event, entity.GetGatingPluginEvents()) {
			// This event doesn't interest the gating plugin of this Pod,
			// which means this event never moves this Pod to activeQ.
			continue
		}

		schedulingHint := p.isEntityWorthRequeuing(logger, entity, event, oldObj, newObj, hintKeys)
		if schedulingHint == queueSkip {
			// QueueingHintFn determined that this entity isn't worth putting to activeQ or backoffQ by this event.
			logger.V(5).Info("Event is not making entity schedulable", "type", entity.Type(), "entity", entity, "event", event.Label())
			continue
		}

		p.unschedulableEntities.delete(entity, entity.Gated())
		queue := p.requeueEntityWithQueueingStrategy(logger, entity, schedulingHint, event.Label())
		if queue == activeQ || (p.isPopFromBackoffQEnabled && queue == backoffQ) {
			activated = true
		}
	}

	// AddUnschedulablePodIfNotPresent might get called for in-flight Pods later, and in
	// AddUnschedulablePodIfNotPresent we need to know whether events were
	// observed while scheduling them.
	if added := p.activeQ.addEventIfAnyInFlight(oldObj, newObj, event); added {
		logger.V(5).Info("Event received while entities are in flight", "event", event.Label())
	}

	if activated {
		p.activeQ.broadcast()
	}
}

// PodsInActiveQ returns all the Pods in the activeQ.
func (p *PriorityQueue) PodsInActiveQ() []*v1.Pod {
	return p.activeQ.list()
}

// PodsInBackoffQ returns all the Pods in the backoffQ.
func (p *PriorityQueue) PodsInBackoffQ() []*v1.Pod {
	return p.backoffQ.list()
}

// UnschedulablePods returns all the pods in unschedulable state.
func (p *PriorityQueue) UnschedulablePods() []*v1.Pod {
	p.lock.RLock()
	defer p.lock.RUnlock()
	var result []*v1.Pod
	for _, entity := range p.unschedulableEntities.entityInfoMap {
		for pInfo := range entity.ForEachPodInfo() {
			result = append(result, pInfo.Pod)
		}
	}
	return result
}

// PendingPodGroupPods returns all the pending pods waiting for their pod groups.
func (p *PriorityQueue) PendingPodGroupPods() []*v1.Pod {
	p.lock.RLock()
	defer p.lock.RUnlock()
	return p.pendingPodGroupPods.list()
}

// IncompletePodGroupPodsPods returns all the pending pods in incompletePodGroupPods.
// It should be used only in the tests.
func (p *PriorityQueue) IncompletePodGroupPodsPods() []*v1.Pod {
	p.lock.RLock()
	defer p.lock.RUnlock()
	return p.incompletePodGroupPods.list()
}

// GetPod searches for a pod in the activeQ, backoffQ, and unschedulableEntities.
func (p *PriorityQueue) GetPod(ctx context.Context, name, namespace string, schedulingGroup *v1.PodSchedulingGroup) (*framework.QueuedPodInfo, bool) {
	p.lock.RLock()
	defer p.lock.RUnlock()

	pod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      name,
			Namespace: namespace,
		},
		Spec: v1.PodSpec{
			SchedulingGroup: schedulingGroup,
		},
	}
	var pInfo *framework.QueuedPodInfo
	p.activeQ.underRLock(func(unlockedActiveQ unlockedActiveQueueReader) {
		pInfo = p.getPod(klog.FromContext(ctx), pod, unlockedActiveQ)
	})
	return pInfo, pInfo != nil
}

// GetPodGroup searches for a pod group in the activeQ, backoffQ, and unschedulableEntities.
// This function is only used for testing.
func (p *PriorityQueue) GetPodGroup(name, namespace string) (*framework.QueuedPodGroupInfo, bool) {
	p.lock.RLock()
	defer p.lock.RUnlock()

	pgInfo := &framework.QueuedPodGroupInfo{
		PodGroupInfo: &framework.PodGroupInfo{
			GenericPodGroup: fwk.NewGenericPodGroup(&schedulingv1beta1.PodGroup{
				ObjectMeta: metav1.ObjectMeta{
					Namespace: namespace,
					Name:      name,
				},
			}),
		},
	}
	var foundPGInfo *framework.QueuedPodGroupInfo
	p.activeQ.underRLock(func(unlockedActiveQ unlockedActiveQueueReader) {
		entity := p.getEntityFromAnyQueue(unlockedActiveQ, pgInfo)
		if entity != nil {
			if pg, ok := entity.(*framework.QueuedPodGroupInfo); ok {
				foundPGInfo = pg
			}
		}
	})
	return foundPGInfo, foundPGInfo != nil
}

func (p *PriorityQueue) getPod(logger klog.Logger, podLookup *v1.Pod, unlockedActiveQ unlockedActiveQueueReader) *framework.QueuedPodInfo {
	var entityLookup framework.QueuedEntityInfo
	if p.isPodGroupMember(podLookup) {
		var hasRoot bool
		entityLookup, hasRoot = p.workloadForest.getRootLookupInfoForPod(logger, podLookup)
		if !hasRoot {
			return p.incompletePodGroupPods.get(podLookup)
		}
	} else {
		entityLookup = newQueuedPodInfoForLookup(podLookup)
	}

	entity := p.getEntityFromAnyQueue(unlockedActiveQ, entityLookup)
	if entity == nil {
		if !p.isPodGroupMember(podLookup) {
			return nil
		}
		return p.pendingPodGroupPods.get(podLookup)
	}
	for pInfo := range entity.ForEachPodInfo() {
		if pInfo.Pod.Name == podLookup.Name && pInfo.Pod.Namespace == podLookup.Namespace {
			return pInfo
		}
	}
	return nil
}

var pendingPodsSummary = "activeQ:%v; backoffQ:%v; unschedulableEntities:%v"
var pendingPodsExtendedSummary = "activeQ:%v; backoffQ:%v; unschedulableEntities:%v; pendingPodGroupMemberPods:%v; incompletePodGroupPods:%v"

// PendingPods returns all the pending pods in the queue; accompanied by a debugging string
// recording showing the number of pods in each queue respectively.
// This function is used for debugging purposes in the scheduler cache dumper and comparer.
func (p *PriorityQueue) PendingPods() ([]*v1.Pod, string) {
	p.lock.RLock()
	defer p.lock.RUnlock()
	result := p.PodsInActiveQ()
	activeQLen := len(result)
	backoffQPods := p.PodsInBackoffQ()
	backoffQLen := len(backoffQPods)
	result = append(result, backoffQPods...)
	unschedulablePodsLen := 0
	for _, entity := range p.unschedulableEntities.entityInfoMap {
		for pInfo := range entity.ForEachPodInfo() {
			result = append(result, pInfo.Pod)
			unschedulablePodsLen++
		}
	}
	if !p.isGenericWorkloadEnabled {
		return result, fmt.Sprintf(pendingPodsSummary, activeQLen, backoffQLen, unschedulablePodsLen)
	}
	incompletePodGroupPodsPodsLen := p.incompletePodGroupPods.len()
	result = append(result, p.incompletePodGroupPods.list()...)
	pendingPodGroupPodsLen := p.pendingPodGroupPods.len()
	result = append(result, p.pendingPodGroupPods.list()...)
	return result, fmt.Sprintf(pendingPodsExtendedSummary, activeQLen, backoffQLen, unschedulablePodsLen, pendingPodGroupPodsLen, incompletePodGroupPodsPodsLen)
}

// PatchPodStatus handles the pod status update by sending an update API call through API dispatcher.
// This method should be used only if the SchedulerAsyncAPICalls feature gate is enabled.
func (p *PriorityQueue) PatchPodStatus(pod *v1.Pod, conditions []*v1.PodCondition, nominatingInfo *fwk.NominatingInfo) (<-chan error, error) {
	// Don't store anything in the cache. This might be extended in the next releases.
	onFinish := make(chan error, 1)
	err := p.apiDispatcher.Add(apicalls.Implementations.PodStatusPatch(pod, conditions, nominatingInfo), fwk.APICallOptions{
		OnFinish: onFinish,
	})
	if fwk.IsUnexpectedError(err) {
		return onFinish, err
	}
	return onFinish, nil
}

// Note: this function assumes the caller locks both p.lock.RLock and p.activeQ.getLock().RLock.
func (p *PriorityQueue) nominatedPodToInfo(logger klog.Logger, np podRef, unlockedActiveQ unlockedActiveQueueReader) *framework.PodInfo {
	pod := np.toPod()
	pInfo := p.getPod(logger, pod, unlockedActiveQ)
	if pInfo != nil {
		return pInfo.PodInfo
	}
	if p.nominator.TracksNominationInMemory(pod) {
		// An in-flight pod is not in any queue. Without the pod object that
		// it was popped with, callers would see a pod with priority 0.
		if inFlightPod := unlockedActiveQ.getInFlightPod(np.uid); inFlightPod != nil {
			// The error is ignored for the same reason as in
			// handleSchedulingFailure: affinity terms may be invalid.
			podInfo, _ := framework.NewPodInfo(inFlightPod)
			return podInfo
		}
	}
	return &framework.PodInfo{Pod: pod}
}

// getEntityFromAnyQueue returns an entity from the activeQ, backoffQ, or unschedulableEntities.
// Returns nil if the entity is not found in any queue.
// The appropriate metric for the entity is also returned.
// Note: In case the caller modifies the size of the entity, it should update the queue metric itself to match the new size.
func (p *PriorityQueue) getEntityFromAnyQueue(unlockedActiveQ unlockedActiveQueueReader, entityLookup framework.QueuedEntityInfo) framework.QueuedEntityInfo {
	existing, ok := unlockedActiveQ.get(entityLookup)
	if ok {
		return existing
	}
	existing, ok = p.backoffQ.get(entityLookup)
	if ok {
		return existing
	}
	if existing = p.unschedulableEntities.get(entityLookup); existing != nil {
		if existing.Gated() {
			return existing
		}
		return existing
	}
	return nil
}

// Close closes the priority queue.
func (p *PriorityQueue) Close() {
	p.lock.Lock()
	defer p.lock.Unlock()
	close(p.stop)
	p.activeQ.close()
	p.activeQ.broadcast()
}

// NominatedPodsForNode returns a copy of pods that are nominated to run on the given node,
// but they are waiting for other pods to be removed from the node.
// CAUTION: Make sure you don't call this function while taking any queue's lock in any scenario.
func (p *PriorityQueue) NominatedPodsForNode(logger klog.Logger, nodeName string) []fwk.PodInfo {
	p.lock.RLock()
	defer p.lock.RUnlock()
	nominatedPods := p.nominator.nominatedPodsForNode(nodeName)
	if len(nominatedPods) == 0 {
		return []fwk.PodInfo{}
	}
	pods := make([]fwk.PodInfo, len(nominatedPods))
	p.activeQ.underRLock(func(unlockedActiveQ unlockedActiveQueueReader) {
		for i, np := range nominatedPods {
			pods[i] = p.nominatedPodToInfo(logger, np, unlockedActiveQ).DeepCopy()
		}
	})
	return pods
}

// signPod computes the scheduling signature for the given pod when OpportunisticBatching is enabled.
// The signature is used to cache and reuse scheduling results for identical pods.
func (p *PriorityQueue) signPod(ctx context.Context, pod *v1.Pod) fwk.PodSignature {
	if !p.isOpportunisticBatchingEnabled {
		return nil
	}

	if p.podSigners == nil {
		return nil
	}

	signer, ok := p.podSigners[pod.Spec.SchedulerName]
	if !ok {
		utilruntime.HandleErrorWithContext(ctx, nil, "No signer registered for scheduler profile", "pod", klog.KObj(pod), "schedulerName", pod.Spec.SchedulerName)
		return nil
	}

	return signer(ctx, pod)
}

// newQueuedPodInfo builds a QueuedPodInfo object.
func (p *PriorityQueue) newQueuedPodInfo(ctx context.Context, pod *v1.Pod, plugins ...string) *framework.QueuedPodInfo {
	now := p.clock.Now()
	// ignore this err since apiserver doesn't properly validate affinity terms
	// and we can't fix the validation for backwards compatibility.
	podInfo, _ := framework.NewPodInfo(pod)
	return &framework.QueuedPodInfo{
		PodInfo: podInfo,
		QueueingParams: framework.QueueingParams{
			Timestamp:               now,
			InitialAttemptTimestamp: nil,
			UnschedulablePlugins:    sets.New(plugins...),
		},
		PodSignature: p.signPod(ctx, pod),
	}
}

// recordIncomingEntitiesMetrics records incoming queue metrics for pod-level and entity-level (individual pod or podgroup).
// 'strategy' is the previous queuing strategy, helps determine if the entity moved into a different
// queue or newly added to correctly maintain incoming entities metrics.
// If strategy is 'nil' it means that entity is newly added.
// If queue label defined by previous strategy is different from next queue label, it means that entity moved into a different queue.
// In both cases, we increment the incoming entities metric for the new queue.
func recordIncomingEntitiesMetrics(targetQueueLabel string, entity framework.QueuedEntityInfo, event string, strategy *queueingStrategy) {
	metrics.SchedulerQueueIncomingPods.WithLabelValues(targetQueueLabel, event).Add(float64(entity.Size()))

	if strategy == nil || targetQueueLabel != strategyToQueueLabel(*strategy) {
		metrics.SchedulerQueueIncomingEntities.WithLabelValues(targetQueueLabel, event, metrics.EntityTypeToLabel(entity.Type())).Inc()
	}
}

// strategyToQueueLabel maps previous queueingStrategy to the queue label (used for metrics) where an entity was present.
func strategyToQueueLabel(strategy queueingStrategy) string {
	switch strategy {
	case queueImmediately:
		return "active"
	case queueAfterBackoff:
		return "backoff"
	default:
		return "unschedulable"
	}
}

// queuedEntityKeyFunc returns a unique key for a queued entity based on its type, namespace, and name.
func queuedEntityKeyFunc(obj framework.QueuedEntityInfo) string {
	return fmt.Sprintf("%s/%s/%s", obj.Type(), obj.GetNamespace(), obj.GetName())
}

func podKey(pod *v1.Pod) fwk.EntityKey {
	return fwk.PodKey(pod.Namespace, pod.Name)
}

func podGroupKeyForPod(pod *v1.Pod) fwk.EntityKey {
	return fwk.PodGroupKey(pod.Namespace, *pod.Spec.SchedulingGroup.PodGroupName)
}

// preQueueingHintPodKeys holds the result of running PreQueueingHintFns for an event.
// candidatePods is the union of all pods that any plugin wants to re-evaluate.
type preQueueingHintPodKeys struct {
	candidatePods sets.Set[types.NamespacedName]
	perPlugin     map[string]sets.Set[types.NamespacedName]
	// evaluateAllPods indicates at least one plugin wants to evaluate all pods
	evaluateAllPods bool
}

// runPreQueueingHintPlugins runs all registered PreQueueingHintFns for the given event
// and returns a narrowed set of pod keys to evaluate.
//
// NOTE: this function assumes lock has been acquired in caller
func (p *PriorityQueue) runPreQueueingHintPlugins(logger klog.Logger, event fwk.ClusterEvent, oldObj, newObj interface{}) *preQueueingHintPodKeys {
	if !p.isPreQueueingHintsEnabled {
		return nil
	}
	if oldObj == nil && newObj == nil {
		return nil
	}
	if framework.ClusterEventIsWildCard(event) {
		return nil
	}
	result := &preQueueingHintPodKeys{
		perPlugin: make(map[string]sets.Set[types.NamespacedName]),
	}
	// A plugin can have several registrations matching this event, in one or more
	// profiles. If any of them needs all pods, none of its hints may be narrowed.
	allPodsPlugins := sets.New[string]()
	for _, hintMap := range p.queueingHintMap {
		for eventToMatch, hintfns := range hintMap {
			if !framework.MatchClusterEvents(eventToMatch, event) {
				continue
			}
			for _, hintfn := range hintfns {
				if hintfn.PreQueueingHintFn == nil {
					// If current plugin doesn't register PreQueueingHints, we will treat it as AllPods
					result.evaluateAllPods = true
					allPodsPlugins.Insert(hintfn.PluginName)
					continue
				}
				hintResult, err := hintfn.PreQueueingHintFn(logger, oldObj, newObj)
				if err != nil {
					// We will set evaluateAllPods to true but still continue to evaluate other fns
					// because we can still skip pods for other plugins
					utilruntime.HandleErrorWithLogger(logger, err, "PreQueueingHintFn failed, falling back to evaluate all pods", "plugin", hintfn.PluginName)
					p.metricsRecorder.ObserveCounterAsync(metrics.PreQueueingHintEvaluations, 1, hintfn.PluginName, metrics.PreQueueingHintResultPreQFnError)
					result.evaluateAllPods = true
					allPodsPlugins.Insert(hintfn.PluginName)
					continue
				}
				if hintResult.AllPods {
					// This plugin wants all pods evaluated; we cannot narrow.
					// Same here, we still continue to evaluate other plugins' PreQHints.
					p.metricsRecorder.ObserveCounterAsync(metrics.PreQueueingHintEvaluations, 1, hintfn.PluginName, metrics.PreQueueingHintResultAllPods)
					result.evaluateAllPods = true
					allPodsPlugins.Insert(hintfn.PluginName)
					continue
				}
				p.metricsRecorder.ObserveCounterAsync(metrics.PreQueueingHintEvaluations, 1, hintfn.PluginName, metrics.PreQueueingHintResultNarrowed)
				keys := sets.New(hintResult.Pods...)
				if existing, ok := result.perPlugin[hintfn.PluginName]; ok {
					result.perPlugin[hintfn.PluginName] = existing.Union(keys)
				} else {
					result.perPlugin[hintfn.PluginName] = keys
				}
				if result.candidatePods == nil {
					result.candidatePods = keys
				} else {
					result.candidatePods = result.candidatePods.Union(keys)
				}
			}
		}
	}
	for name := range allPodsPlugins {
		delete(result.perPlugin, name)
	}
	if result.candidatePods == nil && !result.evaluateAllPods {
		return nil
	}
	return result
}
