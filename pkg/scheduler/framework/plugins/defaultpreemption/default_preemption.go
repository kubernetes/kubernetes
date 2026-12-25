/*
Copyright 2020 The Kubernetes Authors.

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

package defaultpreemption

import (
	"context"
	"fmt"
	"math/rand"
	"slices"
	"sort"

	v1 "k8s.io/api/core/v1"
	policy "k8s.io/api/policy/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	resourcehelper "k8s.io/component-helpers/resource"
	corev1helpers "k8s.io/component-helpers/scheduling/corev1"
	"k8s.io/klog/v2"
	extenderv1 "k8s.io/kube-scheduler/extender/v1"
	fwk "k8s.io/kube-scheduler/framework"
	"k8s.io/kubernetes/pkg/scheduler/apis/config"
	"k8s.io/kubernetes/pkg/scheduler/apis/config/validation"
	"k8s.io/kubernetes/pkg/scheduler/framework"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/feature"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/names"
	"k8s.io/kubernetes/pkg/scheduler/framework/preemption"
	"k8s.io/kubernetes/pkg/scheduler/metrics"
)

const (
	// Name of the plugin used in the plugin registry and configurations.
	Name = names.DefaultPreemption

	// reserveStateKey is the key in CycleState to DefaultPreemption data recorded in Reserve.
	reserveStateKey = "Reserve" + Name
)

// IsEligiblePodFunc is a function which may be assigned to the DefaultPreemption plugin.
// This may implement rules/filtering around preemption eligibility, which is in addition to
// the internal requirement that the victim has lower priority than the preemptor pod.
// Any customizations should always allow system services to preempt normal pods, to avoid
// problems if system pods are unable to find space.
//
// For PodGroup victims, this function is called once per affected node: nodeInfo reflects
// that specific node, while victim always represents the entire PodGroup across all its nodes.
// The victim is eligible only if the function returns true for every affected node.
type IsEligiblePodFunc func(nodeInfo fwk.NodeInfo, victim preemption.Victim, preemptor *v1.Pod) bool

// MoreImportantVictimFunc is a function which may be assigned to the DefaultPreemption plugin.
// Implementations should return true if the first victim is more important than the second victim
// and the second one should be considered for preemption before the first one.
// For performance reasons, the search for nodes eligible for preemption is done by omitting all
// eligible victims from a node then checking whether the preemptor fits on the node without them,
// before adding back victims (starting from the most important) that still fit with the preemptor.
// The default behavior is to not consider pod affinity between the preemptor and the victims,
// as affinity between pods that are eligible to preempt each other isn't recommended.
type MoreImportantVictimFunc func(victim1, victim2 preemption.Victim) bool

type podGroupEvaluator interface {
	Preempt(ctx context.Context, pgInfo fwk.PodGroupInfo, podGroupSchedulingFunc fwk.PodGroupSchedulingFunc) (*fwk.PodGroupPostFilterResult, *fwk.Status)
}

// DefaultPreemption is a PostFilter plugin implements the preemption logic.
type DefaultPreemption struct {
	fh   fwk.Handle
	fts  feature.Features
	args config.DefaultPreemptionArgs

	Executor          fwk.PreemptionExecutor
	Evaluator         *preemption.Evaluator
	pgLister          fwk.PodGroupLister
	podGroupEvaluator podGroupEvaluator
	// rankInvalidator is told when condemning or reprieving victims changes what RankNodes
	// would return. It is nil when the handle doesn't track node ranks.
	rankInvalidator framework.NodeRankInvalidator

	// IsEligiblePod returns whether a victim (individual pod/pod group) is allowed to be preempted by a preemptor pod.
	// This filtering is in addition to the internal requirement that the victim pod have lower
	// priority than the preemptor pod. Any customizations should always allow system services
	// to preempt normal pods, to avoid problems if system pods are unable to find space.
	IsEligiblePod IsEligiblePodFunc

	// MoreImportantVictim is used to sort eligible victims in-place in descending order of highest to
	// lowest importance. Victims with higher importance are less likely to be preempted.
	//
	// By default, potential preemption victims are evaluated using a cascading set of rules. The system prioritizes based on
	// priority first, always deferring to higher-priority victims.
	// If GenericWorkload is disabled, it simply falls back to prioritizing older victims. However,
	// if WAP is enabled, it factors in the victim type by favoring PodGroups over standalone Pods. When comparing multiple PodGroups,
	// it prioritizes those with larger group sizes, ultimately using the start time as the final tiebreaker.
	MoreImportantVictim MoreImportantVictimFunc
}

var _ fwk.PostFilterPlugin = &DefaultPreemption{}
var _ fwk.PreEnqueuePlugin = &DefaultPreemption{}
var _ fwk.PodGroupPostFilterPlugin = &DefaultPreemption{}
var _ framework.RankNodesPlugin = &DefaultPreemption{}
var _ fwk.ReservePlugin = &DefaultPreemption{}
var _ fwk.RelevancePlugin = &DefaultPreemption{}
var _ fwk.SignPlugin = &DefaultPreemption{}

// Name returns name of the plugin. It is used in logs, etc.
func (pl *DefaultPreemption) Name() string {
	return Name
}

// SignPod implements fwk.SignPlugin for RankNodes. Node ranks depend on
// PodGroupPreemptionState rather than individual preemptor pod attributes.
func (pl *DefaultPreemption) SignPod(_ context.Context, _ *v1.Pod) ([]fwk.SignFragment, *fwk.Status) {
	return nil, nil
}

// IsRelevantForPodResize returns true to indicate that DefaultPreemption is relevant for pod resizes,
// as it evaluates and executes preemption on the pod's node to make room for the deferred resize.
func (pl *DefaultPreemption) IsRelevantForPodResize() bool {
	return true
}

// New initializes a new plugin and returns it. The plugin type is retained to allow modification.
func New(ctx context.Context, dpArgs runtime.Object, fh fwk.Handle, fts feature.Features) (*DefaultPreemption, error) {
	args, ok := dpArgs.(*config.DefaultPreemptionArgs)
	if !ok {
		return nil, fmt.Errorf("got args of type %T, want *DefaultPreemptionArgs", dpArgs)
	}
	if err := validation.ValidateDefaultPreemptionArgs(nil, args); err != nil {
		return nil, err
	}

	pl := DefaultPreemption{
		fh:       fh,
		fts:      fts,
		args:     *args,
		Executor: fh.PreemptionManager().Executor(),
	}
	pl.Evaluator = preemption.NewEvaluator(Name, fh, &pl, pl.fts)

	if pl.fts.EnableGenericWorkload {
		pl.pgLister = fh.PodGroupManager().PodGroups()
		pl.podGroupEvaluator = preemption.NewPodGroupEvaluator(fh)
		var ok bool
		if pl.rankInvalidator, ok = fh.(framework.NodeRankInvalidator); !ok {
			klog.FromContext(ctx).Info("The framework handle doesn't implement NodeRankInvalidator, so changed node ranks can't be reported to it. Opportunistic batching may reuse outdated ranks in PodGroupPostFilter", "plugin", Name)
		}
	}

	// Default behavior: No additional filtering, beyond the internal requirement that the victim
	// has lower priority than the preemptor.
	pl.IsEligiblePod = func(nodeInfo fwk.NodeInfo, victim preemption.Victim, preemptor *v1.Pod) bool {
		return true
	}

	// Default behavior, defines the order for victims sorting. The order is:
	// 1. Higher Priority.
	// 2. Workload Type: CompositePodGroup > PodGroup > Individual Pod.
	// 3. For individual Pods: Older StartTime (longer runtime).
	// 4. For Group types: Larger Group Size, then Older StartTime.
	pl.MoreImportantVictim = preemption.MoreImportantVictim

	return &pl, nil
}

// PostFilter invoked at the postFilter extension point.
func (pl *DefaultPreemption) PostFilter(ctx context.Context, state fwk.CycleState, pod *v1.Pod, m fwk.NodeToStatusReader) (*fwk.PostFilterResult, *fwk.Status) {
	defer func() {
		if pl.fts.EnableInPlacePodVerticalScalingSchedulerPreemption && resourcehelper.IsPodResizeDeferred(pod) {
			metrics.ResizePreemptionAttempts.Inc()
		} else {
			metrics.PreemptionAttempts.Inc()
		}
	}()

	result, status := pl.Evaluator.Preempt(ctx, state, pod, m)
	msg := status.Message()
	if len(msg) > 0 {
		return result, fwk.NewStatus(status.Code(), "preemption: "+msg)
	}
	return result, status
}

func (pl *DefaultPreemption) PreEnqueue(ctx context.Context, p *v1.Pod) *fwk.Status {
	if !pl.fts.EnableAsyncPreemption {
		return nil
	}
	// A deferred resize preempts as an individual pod (see PriorityQueue.isPodGroupMember),
	// so its preemption is tracked under the pod's UID, not the group's.
	isResize := pl.fts.EnableInPlacePodVerticalScalingSchedulerPreemption && resourcehelper.IsPodResizeDeferred(p)
	if p.Spec.SchedulingGroup != nil && pl.fts.EnableGenericWorkload && !isResize {
		var rootUID types.UID
		if !pl.fts.EnableCompositePodGroup {
			pg, err := pl.pgLister.Get(p.Namespace, *p.Spec.SchedulingGroup.PodGroupName)
			// If the pg is not found do not block the pod. It's not a default preemption responsibility
			// to block pods from pod group without pg from entering the queue.
			if err != nil {
				return nil
			}
			rootUID = pg.GetUID()
		} else {
			// If the root group cannot be resolved, do not block the pod. It's not a default preemption responsibility
			// to block pods from a pod group whose root group is missing from entering the queue.
			podGroupKey := fwk.PodGroupKey(p.Namespace, *p.Spec.SchedulingGroup.PodGroupName)
			root, err := pl.fh.PodGroupManager().FindRootGroup(podGroupKey)
			if err != nil || root == nil {
				return nil
			}
			rootUID = root.GetUID()
		}
		if pl.Executor.IsPodGroupRunningPreemption(rootUID) {
			return fwk.NewStatus(fwk.UnschedulableAndUnresolvable, "waiting for the preemption for this pod group to be finished")
		}
		return nil
	}

	if pl.Executor.IsPodRunningPreemption(p.GetUID()) {
		return fwk.NewStatus(fwk.UnschedulableAndUnresolvable, "waiting for the preemption for this pod to be finished")
	}
	return nil
}

// EventsToRegister returns the possible events that may make a Pod
// failed by this plugin schedulable.
func (pl *DefaultPreemption) EventsToRegister(_ context.Context) ([]fwk.ClusterEventWithHint, error) {
	if pl.fts.EnableAsyncPreemption {
		return []fwk.ClusterEventWithHint{
			// We need to register the event to tell the scheduling queue that the pod could be un-gated after some Pods' deletion.
			{Event: fwk.ClusterEvent{Resource: fwk.AssignedPod, ActionType: fwk.Delete}, QueueingHintFn: pl.isPodSchedulableAfterAssignedPodDeletion},
		}, nil
	}

	// When the async preemption is disabled, PreEnqueue always returns nil, and hence pods never get rejected by this plugin.
	return nil, nil
}

// isPodSchedulableAfterAssignedPodDeletion returns the queueing hint for the pod after the assigned pod deletion event,
// which always return Skip.
// The default preemption plugin is a bit tricky;
// the pods rejected by it are the ones that have run/are running the preemption asynchronously.
// And, those pods should always have the other plugins in pInfo.UnschedulablePlugins
// which failure will be resolved by the preemption.
// The reason why we return Skip here is that the preemption plugin should not make the decision of when to requeueing Pods,
// and rather, those plugins should be responsible for that.
func (pl *DefaultPreemption) isPodSchedulableAfterAssignedPodDeletion(logger klog.Logger, pod *v1.Pod, oldObj, newObj interface{}) (fwk.QueueingHint, error) {
	return fwk.QueueSkip, nil
}

// calculateNumCandidates returns the number of candidates the FindCandidates
// method must produce from dry running based on the constraints given by
// <minCandidateNodesPercentage> and <minCandidateNodesAbsolute>. The number of
// candidates returned will never be greater than <numNodes>.
func (pl *DefaultPreemption) calculateNumCandidates(numNodes int32) int32 {
	n := (numNodes * pl.args.MinCandidateNodesPercentage) / 100
	if n < pl.args.MinCandidateNodesAbsolute {
		n = pl.args.MinCandidateNodesAbsolute
	}
	if n > numNodes {
		n = numNodes
	}
	return n
}

// getOffsetRand is a dedicated random source for GetOffsetAndNumCandidates calls.
// It defaults to rand.Int31n, but is a package variable so it can be overridden to make unit tests deterministic.
var getOffsetRand = rand.Int31n

// GetOffsetAndNumCandidates chooses a random offset and calculates the number
// of candidates that should be shortlisted for dry running preemption.
func (pl *DefaultPreemption) GetOffsetAndNumCandidates(numNodes int32) (int32, int32) {
	return getOffsetRand(numNodes), pl.calculateNumCandidates(numNodes)
}

// This function is not applicable for out-of-tree preemption plugins that exercise
// different preemption candidates on the same nominated node.
func (pl *DefaultPreemption) CandidatesToVictimsMap(candidates []fwk.PreemptionCandidate) map[string]*extenderv1.Victims {
	m := make(map[string]*extenderv1.Victims, len(candidates))
	for _, c := range candidates {
		m[c.Name()] = c.Victims()
	}
	return m
}

// SelectVictimsOnNode finds the minimum set of pods that should be preempted to make enough room for the preemptor to be
// scheduled on the node represented by nodeInfo (the "main node").
//
// On entry, nodeInfo represents only the main node. If the candidate victims include a PodGroup that spans additional nodes,
// SelectVictimsOnNode discovers those nodes from victim.AffectedNodes() during the removal pass and extends its internal nameToNode map
// accordingly, so PreFilterExtension hooks can run against them. See also the block comment inside the function body for the
// NodeInfo-mutation contract across main vs. remote nodes.
func (pl *DefaultPreemption) SelectVictimsOnNode(
	ctx context.Context,
	cycleState fwk.CycleState,
	preemptor *v1.Pod,
	nodeInfo fwk.NodeInfo,
	allPossibleVictims []*preemption.DomainVictim,
	pdbs []*policy.PodDisruptionBudget) ([]*v1.Pod, int, *fwk.Status) {
	logger := klog.FromContext(ctx)
	// Within a single SelectVictimsOnNode evaluation we mutate NodeInfo only for the main node (the node we are trying to fit the preemptor onto).
	// Filter plugins are re-run against mainNode below via RunFilterPluginsWithNominatedPods, so they must see the post-removal state
	// of mainNode reflected in NodeInfo.
	//
	// For remote nodes that are only affected because a PodGroup victim has members there, we deliberately do NOT mutate their NodeInfo.
	// Instead we invoke PreFilterExtension Remove/AddPod with the remote NodeInfo so that plugins can update any CycleState they keep
	// about those pods (e.g. topology spread skew, pod affinity counters). Plugins that read remote NodeInfo directly during Filter
	// (rather than CycleState) will observe stale state for those nodes; this is acceptable because we only run the Filter pass
	// against mainNode here.
	mainNodeName := nodeInfo.Node().Name
	nameToNode := map[string]fwk.NodeInfo{mainNodeName: nodeInfo}

	removeVictim := func(dv *preemption.DomainVictim) error {
		for _, pi := range dv.Pods() {
			nodeInfo := nameToNode[pi.GetPod().Spec.NodeName]
			// See the block comment in SelectVictimsOnNode: only mainNode's NodeInfo
			// is mutated; remote nodes go through PreFilterExtension only.
			if pi.GetPod().Spec.NodeName == mainNodeName {
				if err := nodeInfo.RemovePod(logger, pi.GetPod()); err != nil {
					return err
				}
			}
			status := pl.fh.RunPreFilterExtensionRemovePod(ctx, cycleState, preemptor, pi, nodeInfo)
			if !status.IsSuccess() {
				return status.AsError()
			}
		}

		return nil
	}
	addVictim := func(pu *preemption.DomainVictim) error {
		for _, pi := range pu.Pods() {
			nodeInfo := nameToNode[pi.GetPod().Spec.NodeName]
			// See the block comment in SelectVictimsOnNode: only mainNode's NodeInfo
			// is mutated; remote nodes go through PreFilterExtension only.
			if pi.GetPod().Spec.NodeName == mainNodeName {
				nodeInfo.AddPodInfo(pi)
			}
			status := pl.fh.RunPreFilterExtensionAddPod(ctx, cycleState, preemptor, pi, nodeInfo)
			if !status.IsSuccess() {
				return status.AsError()
			}
		}

		return nil
	}

	var potentialVictims []*preemption.DomainVictim
	for _, victim := range allPossibleVictims {
		if pl.isPreemptionAllowedAcrossAllVictimNodes(victim, preemptor) {
			potentialVictims = append(potentialVictims, victim)
		}
	}

	// No preemption victims found for incoming preemptor, and so we don't need to evaluate the node again since its state didn't change.
	if len(potentialVictims) == 0 {
		if pl.fts.EnableInPlacePodVerticalScalingSchedulerPreemption && resourcehelper.IsPodResizeDeferred(preemptor) {
			return nil, 0, fwk.NewStatus(fwk.UnschedulableAndUnresolvable, "No preemption victims found for pod resize")
		}
		return nil, 0, fwk.NewStatus(fwk.UnschedulableAndUnresolvable, "No preemption victims found for incoming pod")
	}

	// As the first step, remove all victims eligible for preemption from the node.
	for _, victim := range potentialVictims {
		// If a Victim is a PodGroup spanning multiple nodes, some affected nodes
		// might not be in the nameToNode map yet. We add them to ensure
		// they are considered during preemption.
		for name, nodeInfo := range victim.AffectedNodes() {
			if _, ok := nameToNode[name]; !ok {
				nameToNode[name] = nodeInfo
			}
		}
		if err := removeVictim(victim); err != nil {
			return nil, 0, fwk.AsStatus(err)
		}
	}

	// If the preemptor does not fit after removing all the eligible victims,
	// we are almost done and this node is not suitable for preemption. The only
	// condition that we could check is if the preemptor is failing to schedule due to
	// inter-pod affinity to one or more victims, but we have decided not to
	// support this case for performance reasons. Having affinity to lower
	// importance (priority) pods is not a recommended configuration anyway.
	if status := pl.fh.RunFilterPluginsWithNominatedPods(ctx, cycleState, preemptor, nodeInfo); !status.IsSuccess() {
		return nil, 0, status
	}

	// Sort potentialVictims by descending importance, which ensures reprieve of
	// higher importance victims first.
	sort.Slice(potentialVictims, func(i, j int) bool {
		return pl.MoreImportantVictim(potentialVictims[i], potentialVictims[j])
	})

	// Try to reprieve as many pods as possible. We first try to reprieve the PDB
	// violating victims and then other non-violating ones. In both cases, we start
	// from the highest importance victims.
	violatingVictims, nonViolatingVictims := preemption.FilterVictimsWithPDBViolation(potentialVictims, pdbs)
	var victims []*preemption.DomainVictim
	reprieveVictim := func(v *preemption.DomainVictim) (bool, error) {
		if err := addVictim(v); err != nil {
			return false, err
		}

		status := pl.fh.RunFilterPluginsWithNominatedPods(ctx, cycleState, preemptor, nodeInfo)
		fits := status.IsSuccess()
		if !fits {
			if err := removeVictim(v); err != nil {
				return false, err
			}
			victims = append(victims, v)
			if loggerV := logger.V(5); loggerV.Enabled() {
				var pods []klog.ObjectRef
				for _, p := range v.Pods() {
					pods = append(pods, klog.KObj(p.GetPod()))
				}
				loggerV.Info("Pods are potential preemption victims on node", "pods", pods, "node", mainNodeName)
			}
		}

		return fits, nil
	}

	numViolatingVictim := 0
	for _, violatingVictim := range violatingVictims {
		if fits, err := reprieveVictim(violatingVictim.Victim); err != nil {
			return nil, 0, fwk.AsStatus(err)
		} else if !fits {
			numViolatingVictim += violatingVictim.ViolateCount
		}
	}

	// Now we try to reprieve non-violating victims. Between two same-priority
	// standalone victims, the one whose replacement cannot reschedule elsewhere
	// is reprieved first (kubernetes/kubernetes#141227), so a hard-pinned victim
	// is only evicted when a reschedulable victim alone cannot make room.
	pl.sortVictimsForReprieve(logger, nonViolatingVictims)
	for _, v := range nonViolatingVictims {
		if _, err := reprieveVictim(v); err != nil {
			return nil, 0, fwk.AsStatus(err)
		}
	}

	// Sort victims after reprieving pods to keep the victims sorted in order of importance from high to low.
	if len(violatingVictims) != 0 && len(nonViolatingVictims) != 0 {
		sort.Slice(victims, func(i, j int) bool { return pl.MoreImportantVictim(victims[i], victims[j]) })
	}
	var victimPods []*v1.Pod
	for _, vi := range victims {
		for _, pi := range vi.Pods() {
			victimPods = append(victimPods, pi.GetPod())
		}
	}

	return victimPods, numViolatingVictim, nil
}

// sortVictimsForReprieve orders victims for the reprieve pass, most important
// first. It follows MoreImportantVictim, except that between two same-priority
// standalone pods it prefers the one whose replacement cannot reschedule
// elsewhere: when either victim alone is enough for the preemptor, sparing the
// hard-pinned victim lets its replacement stay put, while the reschedulable
// victim's replacement can start on another node. Evicting the pinned victim
// instead leaves its replacement permanently unschedulable, because
// same-priority pods cannot preempt each other and its only legal node stays
// occupied. Victims of different priority, group victims and victims whose
// recoverability cannot be told apart keep the age-based ordering unchanged.
func (pl *DefaultPreemption) sortVictimsForReprieve(logger klog.Logger, victims []*preemption.DomainVictim) {
	// The ordering can only change when at least two same-priority standalone
	// pods compete for the reprieve pass. Skip the snapshot listing otherwise,
	// so the common case stays on the plain importance ordering.
	standaloneByPriority := make(map[int32]int, len(victims))
	needsRecoverability := false
	for _, dv := range victims {
		if dv.Type() != fwk.PodKeyType || len(dv.Pods()) != 1 {
			continue
		}
		standaloneByPriority[dv.Priority()]++
		if standaloneByPriority[dv.Priority()] > 1 {
			needsRecoverability = true
			break
		}
	}
	if !needsRecoverability {
		return
	}

	pinned := pl.pinnedVictims(logger, victims)
	sort.Slice(victims, func(i, j int) bool {
		vi, vj := victims[i].Victim, victims[j].Victim
		if vi.Priority() == vj.Priority() && vi.Type() == fwk.PodKeyType && vj.Type() == fwk.PodKeyType {
			pi, pj := pinned[victims[i]], pinned[victims[j]]
			if pi != pj {
				return pi
			}
		}
		return pl.MoreImportantVictim(vi, vj)
	})
}

// pinnedVictims reports, for each standalone-pod victim, whether its replacement
// can only run on the pod's current node. Group victims are not classified.
func (pl *DefaultPreemption) pinnedVictims(logger klog.Logger, victims []*preemption.DomainVictim) map[*preemption.DomainVictim]bool {
	pinned := make(map[*preemption.DomainVictim]bool, len(victims))
	nodeInfos, err := pl.fh.SnapshotSharedLister().NodeInfos().List()
	if err != nil {
		logger.Error(err, "Failed to list nodes for recoverability-aware victim ordering; falling back to the default ordering")
		return pinned
	}
	nodes := make([]*v1.Node, 0, len(nodeInfos))
	for _, nodeInfo := range nodeInfos {
		nodes = append(nodes, nodeInfo.Node())
	}
	for _, dv := range victims {
		if dv.Type() != fwk.PodKeyType || len(dv.Pods()) != 1 {
			continue
		}
		pod := dv.Pods()[0].GetPod()
		pinned[dv] = !preemption.CanRescheduleElsewhere(logger, pod, pod.Spec.NodeName, nodes, pl.fts.EnableTaintTolerationComparisonOperators)
	}
	return pinned
}

// PodEligibleToPreemptOthers returns one bool and one string. The bool
// indicates whether this pod should be considered for preempting other pods or
// not. The string includes the reason if this pod isn't eligible.
// There're several reasons:
//  1. The pod has a preemptionPolicy of Never.
//  2. The pod has already preempted other pods and the victims are in their graceful termination period.
//     Currently we check the node that is nominated for this pod (or the assigned node for a deferred
//     in-place resize pod), and as long as there are terminating pods on this node, we don't attempt to
//     preempt more pods.
//  3. A plugin implementing framework.VictimExtensions reports that resources freed by
//     an earlier preemption are still being reclaimed.
func (pl *DefaultPreemption) PodEligibleToPreemptOthers(ctx context.Context, pod *v1.Pod, nominatedNodeStatus *fwk.Status) (bool, string) {
	if pod.Spec.PreemptionPolicy != nil && *pod.Spec.PreemptionPolicy == v1.PreemptNever {
		return false, "not eligible due to preemptionPolicy=Never."
	}

	nodeInfos := pl.fh.MutableSnapshotSharedLister().NodeInfos()
	nomNodeName := preemption.NominatedNodeName(pl.fh, pod)
	isResize := pl.fts.EnableInPlacePodVerticalScalingSchedulerPreemption && len(pod.Spec.NodeName) > 0 && resourcehelper.IsPodResizeDeferred(pod)
	targetNodeName := nomNodeName
	if isResize {
		// Deferred resize pods are already bound to a node. Check their assigned node (even if a
		// stale NominatedNodeName remains) so they do not trigger another round of preemption while
		// previously preempted victims on that node are still terminating.
		targetNodeName = pod.Spec.NodeName
	} else if len(nomNodeName) > 0 {
		// If the pod's nominated node is considered as UnschedulableAndUnresolvable by the filters,
		// then the pod should be considered for preempting again.
		if nominatedNodeStatus.Code() == fwk.UnschedulableAndUnresolvable {
			return true, ""
		}
	}

	if len(targetNodeName) > 0 {
		if nodeInfo, _ := nodeInfos.Get(targetNodeName); nodeInfo != nil {
			for _, p := range nodeInfo.GetPods() {
				victim := preemption.NewPodVictim(p)
				if pl.isPreemptionAllowed(nodeInfo, victim, pod) && preemption.PodTerminatingByPreemption(p.GetPod()) {
					if isResize {
						return false, "not eligible due to a terminating pod on the assigned node."
					}
					// There is a terminating pod on the nominated node.
					return false, "not eligible due to a terminating pod on the nominated node."
				}
			}
		}
	}

	// VictimExtensions also runs with an empty nomNodeName because plugins can
	// track pending resource release that is not tied to a single node.
	if runner, ok := pl.fh.(framework.VictimExtensionsRunner); ok {
		if eligible, reason := runner.RunVictimExtensionsPodEligibleToPreempt(ctx, pod, nomNodeName); !eligible {
			return false, reason
		}
	}
	return true, ""
}

// isPreemptionAllowed returns whether the "victim" residing on "nodeInfo" can be preempted by the preemptor pod
func (pl *DefaultPreemption) isPreemptionAllowed(nodeInfo fwk.NodeInfo, victim preemption.Victim, preemptor *v1.Pod) bool {
	// The victim must have lower priority than the pod, in addition to any filtering implemented by IsEligiblePod
	return victim.Priority() < corev1helpers.PodPriority(preemptor) && pl.IsEligiblePod(nodeInfo, victim, preemptor)
}

// OrderedScoreFuncs returns a list of ordered score functions to select preferable node where victims will be preempted.
func (pl *DefaultPreemption) OrderedScoreFuncs(ctx context.Context, nodesToVictims map[string]*extenderv1.Victims) []func(node string) int64 {
	return nil
}

// isPreemptionAllowedAcrossAllVictimNodes returns whether the victim can be preempted on all its affected nodes.
func (pl *DefaultPreemption) isPreemptionAllowedAcrossAllVictimNodes(victim *preemption.DomainVictim, preemptor *v1.Pod) bool {
	if victim.Priority() >= corev1helpers.PodPriority(preemptor) {
		return false
	}

	for _, nodeInfo := range victim.AffectedNodes() {
		if !pl.IsEligiblePod(nodeInfo, victim, preemptor) {
			return false
		}
	}

	return true
}

// PodGroupPostFilter runs a default preemption for the pod group.
func (pl *DefaultPreemption) PodGroupPostFilter(ctx context.Context, _ fwk.PodGroupCycleState, pgInfo fwk.PodGroupInfo, pgSchedulingFunc fwk.PodGroupSchedulingFunc) (postFilterResult *fwk.PodGroupPostFilterResult, status *fwk.Status) {
	defer func() {
		metrics.WorkloadPreemptionAttempts.WithLabelValues(metrics.EntityTypeToLabel(pgInfo.GetType()), status.Code().String()).Inc()
	}()

	mutableLister := pl.fh.MutableSnapshotSharedLister()
	err := mutableLister.StartMutations()
	if err != nil {
		return nil, fwk.AsStatus(fmt.Errorf("pod group preemption: failed to start mutations: %w", err))
	}
	defer func() {
		if err := mutableLister.EndMutations(); err != nil {
			status = fwk.AsStatus(fmt.Errorf("pod group preemption: failed to end mutations: %w", err))
		}
	}()

	res, status := pl.podGroupEvaluator.Preempt(ctx, pgInfo, pgSchedulingFunc)
	msg := status.Message()
	if len(msg) > 0 {
		return res, fwk.NewStatus(status.Code(), "pod group preemption: "+msg)
	}
	return res, status
}

// reserveState tracks victims condemned by a specific pod during Reserve.
type reserveState struct {
	// condemnedByPod records only the delta victims newly condemned by this pod,
	// so Unreserve rolls back only this pod's condemnations without disturbing
	// victims condemned by earlier pods in the PodGroup.
	condemnedByPod []fwk.PreemptionVictim
}

func (s *reserveState) Clone() fwk.StateData {
	return s
}

// RankNodes orders candidate nodes by preemption cost during Workload-Aware Preemption scheduling cycles.
// It assigns Rank 0 to nodes that require zero new preemptions (either naturally free capacity
// or space freed up by already-condemned victims) and ranks remaining nodes starting from 1 by victim cost.
// When cycleState has no PodGroupPreemptionState or nodes is empty, it returns (nil, fwk.NewStatus(fwk.Skip)).
func (pl *DefaultPreemption) RankNodes(ctx context.Context, cycleState fwk.CycleState, pod *v1.Pod, nodes []fwk.NodeInfo) ([]framework.NodeWithRank, *fwk.Status) {
	preemptionState, err := preemption.GetPodGroupPreemptionState(cycleState)
	if err != nil {
		return nil, fwk.AsStatus(err)
	}
	if preemptionState == nil || len(nodes) == 0 {
		return nil, fwk.NewStatus(fwk.Skip)
	}

	type nodeVictimEval struct {
		nodeInfo fwk.NodeInfo
		victims  []fwk.PreemptionVictim
	}
	rankedNodes := make([]framework.NodeWithRank, 0, len(nodes))
	evals := make([]nodeVictimEval, 0, len(nodes))
	for _, nodeInfo := range nodes {
		victims := pl.computeDeltaVictimsOnNode(nodeInfo.Node().Name, preemptionState)
		if len(victims) == 0 {
			rankedNodes = append(rankedNodes, framework.NodeWithRank{
				NodeInfo: nodeInfo,
				Rank:     0,
			})
			continue
		}
		evals = append(evals, nodeVictimEval{
			nodeInfo: nodeInfo,
			victims:  victims,
		})
	}

	preemptionManager := pl.fh.PreemptionManager()
	slices.SortStableFunc(evals, func(a, b nodeVictimEval) int {
		return preemptionManager.CompareVictimSets(ctx, a.victims, b.victims)
	})

	rank := 0
	for i := range evals {
		if i == 0 || preemptionManager.CompareVictimSets(ctx, evals[i-1].victims, evals[i].victims) != 0 {
			rank++
		}
		rankedNodes = append(rankedNodes, framework.NodeWithRank{
			NodeInfo: evals[i].nodeInfo,
			Rank:     rank,
		})
	}

	return rankedNodes, nil
}

// Reserve records newly condemned victims when a pod in a PodGroup is tentatively assumed on nodeName.
func (pl *DefaultPreemption) Reserve(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeName string) *fwk.Status {
	preemptionState, err := preemption.GetPodGroupPreemptionState(state)
	if err != nil {
		return fwk.AsStatus(err)
	}
	if preemptionState == nil {
		return nil
	}
	if victims := pl.computeDeltaVictimsOnNode(nodeName, preemptionState); len(victims) > 0 {
		state.Write(reserveStateKey, &reserveState{condemnedByPod: victims})
		preemptionState.AddCondemned(victims)
		// Condemning a victim changes the preemption cost, and with it the rank, of every node
		// it has pods on. Only a change of other nodes than nodeName has to be reported.
		if pl.rankInvalidator != nil && hasPodsOnOtherNodes(victims, nodeName) {
			pl.rankInvalidator.InvalidateNodeRanks()
		}
	}
	return nil
}

// Unreserve rolls back condemned victims recorded by Reserve if the pod assumption is reverted.
func (pl *DefaultPreemption) Unreserve(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeName string) {
	preemptionState, err := preemption.GetPodGroupPreemptionState(state)
	if err != nil {
		klog.FromContext(ctx).Error(err, "Failed to read PodGroupPreemptionState from cycleState", "pod", klog.KObj(pod), "node", nodeName)
		return
	}
	if preemptionState == nil {
		return
	}
	c, err := state.Read(reserveStateKey)
	if err != nil {
		return
	}
	s, ok := c.(*reserveState)
	if !ok {
		return
	}
	if len(s.condemnedByPod) > 0 {
		preemptionState.RemoveCondemned(s.condemnedByPod)
		s.condemnedByPod = nil
		// Unlike Reserve, Unreserve isn't limited to the pod that was scheduled last,
		// so a change of the rank of nodeName has to be reported as well.
		if pl.rankInvalidator != nil {
			pl.rankInvalidator.InvalidateNodeRanks()
		}
	}
}

// hasPodsOnOtherNodes tells whether any of the victims has a pod on a node other than nodeName,
// which takes a PodGroup or CompositePodGroup victim.
func hasPodsOnOtherNodes(victims []fwk.PreemptionVictim, nodeName string) bool {
	for _, v := range victims {
		for _, pi := range v.Pods() {
			if pi.GetPod().Spec.NodeName != nodeName {
				return true
			}
		}
	}
	return false
}

// computeDeltaVictimsOnNode returns the surviving victims on nodeName that would be
// newly condemned if a preemptor pod is placed on it, sorted from least to most preferred for preemption.
//
// TODO(#142718): Currently, this returns all surviving victims on nodeName without checking
// whether the preemptor pod already fits alongside some or all of them (because all potential
// victims in the domain were removed from the snapshot before running the inner scheduling cycle).
// While selectVictimsOnDomain still reprieves unnecessary victims after the inner cycle finishes,
// returning all surviving victims here can overestimate a partially occupied node's victim cost
// during RankNodes and Reserve. In a follow-up, we should greedily reprieve surviving
// victims on nodeName from least to most preferred for preemption (re-adding each victim to a cloned NodeInfo
// and running Filter plugins via RunFilterPluginsWithNominatedPods) and return only the minimal
// subset of surviving victims whose removal is actually required for the preemptor pod to fit.
func (pl *DefaultPreemption) computeDeltaVictimsOnNode(nodeName string, preemptionState *preemption.PodGroupPreemptionState) []fwk.PreemptionVictim {
	return preemptionState.SurvivingVictimsOnNode(nodeName)
}
