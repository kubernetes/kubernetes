/*
Copyright The Kubernetes Authors.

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

package scheduler

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sync"
	"sync/atomic"
	"time"

	v1 "k8s.io/api/core/v1"
	utilruntime "k8s.io/apimachinery/pkg/util/runtime"
	"k8s.io/apimachinery/pkg/util/sets"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	compresource "k8s.io/component-helpers/resource"
	"k8s.io/klog/v2"
	fwk "k8s.io/kube-scheduler/framework"
	"k8s.io/kubernetes/pkg/features"
	schedulerapi "k8s.io/kubernetes/pkg/scheduler/apis/config"
	internalcache "k8s.io/kubernetes/pkg/scheduler/backend/cache"
	"k8s.io/kubernetes/pkg/scheduler/framework"
	"k8s.io/kubernetes/pkg/scheduler/framework/parallelize"
	"k8s.io/kubernetes/pkg/scheduler/metrics"
	utiltrace "k8s.io/utils/trace"
)

// SchedulingAlgorithm encapsulates the state and logic required for the in-memory
// part of a scheduling attempt. It provides methods to select a node for a pod
// (filter, score, extenders) and assume the resulting placement in the scheduler's
// cache and snapshot. It does not interact with the scheduling queue, run binding,
// or handle scheduling failures - those responsibilities remain with the Scheduler.
//
// A SchedulingAlgorithm instance is stateful: it advances nextStartNodeIndex
// between calls and mutates the shared node snapshot when assuming and
// forgetting pods. It is not safe for concurrent use, so scheduling cycles
// sharing an instance have to be serialized by the caller.
type SchedulingAlgorithm struct {
	// nodeInfoSnapshot is the point-in-time view of cluster nodes used during
	// filtering and scoring. During pod group scheduling, tentative placements
	// mutate this snapshot directly so subsequent pods in the group observe them
	// without modifying the live cache before placement is found for the whole pod group.
	nodeInfoSnapshot *internalcache.Snapshot

	// cache is the scheduler's live cache. Successful placements are assumed here
	// immediately so subsequent scheduling cycles account for allocated resources
	// without waiting for asynchronous binding to complete against the apiserver.
	cache internalcache.Cache

	// percentageOfNodesToScore is the default percentage of total cluster nodes to
	// find during filtering before proceeding to scoring. It acts as an algorithm-level
	// fallback when a scheduling profile does not configure its own threshold,
	// preventing exhaustive scans in large clusters.
	percentageOfNodesToScore int32

	// firstFit skips scoring and, when no extender filters are configured, stops
	// filtering at the first feasible node (ignoring percentageOfNodesToScore).
	firstFit bool

	// cycleProvider reports the current scheduling cycle counter. It is used by
	// opportunistic batching to key and reuse scoring state and node hints strictly
	// across consecutive cycles.
	cycleProvider func() int64

	// nextStartNodeIndex is the starting index in the node list for the next filter
	// pass. Advancing this across scheduling cycles distributes evaluations uniformly
	// across all nodes when percentageOfNodesToScore halts the search early.
	nextStartNodeIndex int
}

type AlgorithmOption func(*SchedulingAlgorithm)

// WithAlgorithmPercentageOfNodesToScore sets how many nodes the algorithm should evaluate
// while filtering, as a percentage of all nodes: once the number of evaluated nodes reaches the set value and
// at least N feasible nodes are found (where N is calculated by numFeasibleNodesToFind),
// the search stops, and those are the nodes that go on to scoring.
// If percentageOfNodesToScore is set on scheduler profile level, the value in profile will be used
// instead of the global percentageOfNodesToScore value.
// If percentageOfNodesToScore is set to 0, scheduler will use an adaptive algorithm to calculate a percentage
// value to use; the larger the cluster, the lower the result value.
// If the limit of nodes to score is reached but the number of feasible nodes found is lower than the value
// from numFeasibleNodesToFind, the filtering of subsequent nodes will continue.
func WithAlgorithmPercentageOfNodesToScore(percentage int32) AlgorithmOption {
	return func(a *SchedulingAlgorithm) {
		a.percentageOfNodesToScore = percentage
	}
}

// WithFirstFit makes every scheduling attempt skip scoring and, when no extender filters are
// configured, stop at the first feasible node Filter finds (ignoring percentageOfNodesToScore).
// When extender filters are configured, Filter still collects candidate nodes according to
// percentageOfNodesToScore before filtering through extenders. FindAllNodesThatFitPod still
// evaluates every node.
func WithFirstFit() AlgorithmOption {
	return func(a *SchedulingAlgorithm) {
		a.firstFit = true
	}
}

// WithCurrentCycleProvider supplies the function reporting the scheduling cycle the
// algorithm is running in. Only opportunistic batching consumes it: the batch keys
// its cached scoring state by cycle number and reuses that state only across
// consecutive cycles. Without this option the algorithm does not batch at all,
// rather than batching against a synthetic counter that would make unrelated pods
// look consecutive.
func WithCurrentCycleProvider(cycleProvider func() int64) AlgorithmOption {
	return func(a *SchedulingAlgorithm) {
		a.cycleProvider = cycleProvider
	}
}

// NewSchedulingAlgorithm creates a scheduling algorithm operating on the given snapshot and cache.
func NewSchedulingAlgorithm(snapshot *internalcache.Snapshot, cache internalcache.Cache,
	opts ...AlgorithmOption) (*SchedulingAlgorithm, error) {
	if snapshot == nil {
		return nil, errors.New("snapshot is required")

	}
	if cache == nil {
		return nil, errors.New("cache is required")
	}

	a := &SchedulingAlgorithm{
		nodeInfoSnapshot:         snapshot,
		cache:                    cache,
		percentageOfNodesToScore: schedulerapi.DefaultPercentageOfNodesToScore,
	}
	for _, opt := range opts {
		opt(a)
	}
	return a, nil
}

// opportunisticBatchingEnabled reports whether opportunistic batching can run. It needs the
// feature gate, a cycle provider (batch state is keyed by scheduling cycle, so without a real
// counter the batch cannot tell consecutive cycles apart), and batching not to be disabled on
// the framework.
func (a *SchedulingAlgorithm) opportunisticBatchingEnabled(schedFramework framework.Framework) bool {
	return a.cycleProvider != nil && utilfeature.DefaultFeatureGate.Enabled(features.OpportunisticBatching) && !schedFramework.IsBatchingDisabled()
}

// cachesScheduleResults reports whether opportunistic batching is going to keep the nodes found
// for the pod for the pods that follow. Pods without a signature never start a batch, and neither
// does firstFit, which skips scoring.
func (a *SchedulingAlgorithm) cachesScheduleResults(schedFramework framework.Framework, podInfo *framework.QueuedPodInfo) bool {
	return !a.firstFit && podInfo.PodSignature != nil && a.opportunisticBatchingEnabled(schedFramework)
}

// SchedulePod runs PreFilter, Filter, filter extenders and Score, and returns the
// selected node. It returns a *framework.FitError when no node fits — running
// PostFilter (preemption) and requeueing in response is the caller's job:
// preemption mutates cluster state and stays with Scheduler.
func (a *SchedulingAlgorithm) SchedulePod(ctx context.Context, schedFramework framework.Framework, state fwk.CycleState, podInfo *framework.QueuedPodInfo) (result ScheduleResult, err error) {
	pod := podInfo.Pod
	trace := utiltrace.New("Scheduling", utiltrace.Field{Key: "namespace", Value: pod.Namespace}, utiltrace.Field{Key: "name", Value: pod.Name})
	defer trace.LogIfLong(100 * time.Millisecond)

	if a.nodeInfoSnapshot.NumNodesInPlacement() == 0 {
		return result, ErrNoNodesAvailable
	}

	// A pod that seeds a batch may keep the nodes of all ranks for the pods that follow,
	// unless recent rank-invalidated flushes caused the batch to back off.
	cacheResults := a.cachesScheduleResults(schedFramework, podInfo)
	fit, err := a.findNodesThatFitPod(ctx, schedFramework, state, podInfo, cacheResults)
	if err != nil {
		return result, err
	}
	feasibleNodes, diagnosis, nodeHint := fit.nodes, fit.diagnosis, fit.nodeHint
	trace.Step("Computing predicates done")

	if len(feasibleNodes) == 0 {
		return result, &framework.FitError{
			Pod:         pod,
			NumAllNodes: a.nodeInfoSnapshot.NumNodesInPlacement(),
			Diagnosis:   *diagnosis,
		}
	}

	// When only one node after predicate, or when firstFit is enabled, skip scoring.
	if len(feasibleNodes) == 1 || a.firstFit {
		bestNode := feasibleNodes[0]
		for _, n := range feasibleNodes[1:] {
			if n.Rank < bestNode.Rank {
				bestNode = n
			}
		}
		node := bestNode.NodeInfo.Node().Name
		if a.opportunisticBatchingEnabled(schedFramework) {
			schedFramework.StoreScheduleResults(ctx, podInfo.PodSignature, nodeHint, node, nil, a.cycleProvider())
		}
		return ScheduleResult{
			SuggestedHost:  node,
			EvaluatedNodes: len(feasibleNodes) + diagnosis.NodeToStatus.Len(),
			FeasibleNodes:  len(feasibleNodes),
		}, nil
	}

	// The pod goes to a node of the lowest rank. Nodes of the other ranks are only
	// worth scoring when they are kept for caching.
	nodesToScore := feasibleNodes
	if fit.ranked && !fit.keepHigherRanks {
		nodesToScore = lowestRankNodes(feasibleNodes)
	}
	priorityList, err := prioritizeNodes(ctx, schedFramework, state, pod, nodesToScore)
	if err != nil {
		return result, err
	}

	sortedPrioritizedNodes := sortScoredNodes(priorityList, nodesToScore, fit.ranked)
	node := sortedPrioritizedNodes.Pop().Name
	trace.Step("Prioritizing done")

	if a.opportunisticBatchingEnabled(schedFramework) {
		schedFramework.StoreScheduleResults(ctx, podInfo.PodSignature, nodeHint, node, sortedPrioritizedNodes, a.cycleProvider())
	}

	return ScheduleResult{
		SuggestedHost:  node,
		EvaluatedNodes: len(feasibleNodes) + diagnosis.NodeToStatus.Len(),
		FeasibleNodes:  len(feasibleNodes),
	}, nil
}

// lowestRankNodes returns the nodes that have the lowest, i.e. the best, rank.
func lowestRankNodes(nodes []framework.NodeWithRank) []framework.NodeWithRank {
	minRank, shared := nodes[0].Rank, true
	for _, n := range nodes[1:] {
		if n.Rank != minRank {
			minRank, shared = min(minRank, n.Rank), false
		}
	}
	if shared {
		return nodes
	}
	lowest := make([]framework.NodeWithRank, 0, len(nodes))
	for _, n := range nodes {
		if n.Rank == minRank {
			lowest = append(lowest, n)
		}
	}
	return lowest
}

// sortScoredNodes orders the scored nodes by rank when ranked, and by score within a rank.
// scores[i] has to be the scores of nodes[i].
func sortScoredNodes(scores []fwk.NodePluginScores, nodes []framework.NodeWithRank, ranked bool) framework.SortedScoredNodes {
	if !ranked {
		return framework.NewSortedScoredNodes(scores)
	}
	ranks := make([]int, len(nodes))
	for i, n := range nodes {
		ranks[i] = n.Rank
	}
	return framework.NewSortedRankedNodes(scores, ranks)
}

// preFilterOutcome captures the state and intermediate results produced while running
// PreFilter plugins for a pod. It aggregates node candidates and plugin diagnoses so
// downstream candidate selection and filtering can proceed without re-evaluating cluster
// snapshots or dropping diagnostic context needed for preemption.
type preFilterOutcome struct {
	// result is the optional node subset returned by PreFilter plugins. When non-nil
	// and containing a specific node set, getCandidateNodes restricts filter evaluations
	// to only these nodes instead of scanning the full cluster snapshot.
	result *fwk.PreFilterResult

	// allNodes holds the complete list of nodes in the placement snapshot prior to
	// plugin narrowing. The algorithm retains this full set so it can accurately
	// advance nextStartNodeIndex across cycles to prevent node starvation.
	allNodes []fwk.NodeInfo

	// diagnosis accumulates rejection reasons, messages, and plugin failure statuses
	// encountered during PreFilter. It is propagated to the caller and preemption
	// logic if no candidate nodes fit the pod.
	diagnosis *framework.Diagnosis
}

// prefilterNodes runs PreFilter plugins against the current cluster placement snapshot and captures
// the outcome for downstream filtering.
//
// It retains the complete snapshot node list so nextStartNodeIndex can advance uniformly across
// cycles even if PreFilter restricts candidate nodes. When a plugin explicitly rejects the pod,
// the rejection status is broadcast across all absent nodes in Diagnosis.NodeToStatus so preemption
// (PostFilter) has the necessary diagnostic context without triggering a full filter pass.
func (a *SchedulingAlgorithm) prefilterNodes(ctx context.Context, schedFramework framework.Framework, state fwk.CycleState, pod *v1.Pod) (preFilterOutcome, *fwk.Status) {
	logger := klog.FromContext(ctx)
	diagnosis := framework.Diagnosis{
		NodeToStatus: framework.NewDefaultNodeToStatus(),
	}
	prefilterOutcome := preFilterOutcome{
		diagnosis: &diagnosis,
	}
	allNodes, err := a.nodeInfoSnapshot.ListNodesInPlacement()
	prefilterOutcome.allNodes = allNodes
	if err != nil {
		return prefilterOutcome, fwk.AsStatus(err)
	}
	if len(allNodes) == 0 {
		return prefilterOutcome, nil
	}

	// Run "prefilter" plugins.
	preRes, s, unscheduledPlugins := schedFramework.RunPreFilterPlugins(ctx, state, pod)
	prefilterOutcome.result = preRes
	diagnosis.UnschedulablePlugins = unscheduledPlugins

	if s.IsSuccess() {
		return prefilterOutcome, nil
	}

	if !s.IsRejected() {
		return prefilterOutcome, s
	}

	// All nodes in NodeToStatus will have the same status so that they can be handled in the preemption.
	diagnosis.NodeToStatus.SetAbsentNodesStatus(s)

	// Record the messages from PreFilter in Diagnosis.PreFilterMsg.
	msg := s.Message()
	diagnosis.PreFilterMsg = msg
	logger.V(5).Info("Status after running PreFilter plugins for pod", "pod", klog.KObj(pod), "status", msg)
	diagnosis.AddPluginStatus(s)
	return prefilterOutcome, s

}

// getCandidateNodes derives the subset of nodes to evaluate in Filter from the PreFilter outcome.
//
// When PreFilter plugins return a restricted set of node names, each name is validated against
// the placement snapshot to prevent invalid or out-of-placement references from entering parallel
// filter workers. Any cluster nodes omitted by PreFilter are marked UnschedulableAndUnresolvable
// in Diagnosis.NodeToStatus so preemption avoids attempting unresolvable evictions on them.
func (a *SchedulingAlgorithm) getCandidateNodes(preFilterOutcome preFilterOutcome) []fwk.NodeInfo {
	preRes := preFilterOutcome.result
	if preRes.AllNodes() {
		return preFilterOutcome.allNodes
	}

	diagnosis := preFilterOutcome.diagnosis
	nodes := make([]fwk.NodeInfo, 0, len(preRes.NodeNames))
	for nodeName := range preRes.NodeNames {
		// PreRes may return nodeName(s) which do not exist; we verify
		// node exists in the Snapshot within the selected placement.
		if nodeInfo, err := a.nodeInfoSnapshot.GetNodeInPlacement(nodeName); err == nil {
			nodes = append(nodes, nodeInfo)
		}
	}
	diagnosis.NodeToStatus.SetAbsentNodesStatus(fwk.NewStatus(fwk.UnschedulableAndUnresolvable, fmt.Sprintf("node(s) didn't satisfy plugin(s) %v", sets.List(diagnosis.UnschedulablePlugins))))

	return nodes
}

// filterWithExtenders filters candidate nodes through configured extenders.

// Because external extenders lack event-driven requeueing hooks (EnqueueExtensions), any extender
// rejection that reduces the feasible set adds framework.ExtenderName to Diagnosis.UnschedulablePlugins.
// This ensures unschedulable pods are retried on any cluster event rather than waiting for plugin-specific
// triggers.
func (a *SchedulingAlgorithm) filterWithExtenders(ctx context.Context, schedFramework framework.Framework, pod *v1.Pod, feasibleNodes []framework.NodeWithRank, diagnosis *framework.Diagnosis) ([]framework.NodeWithRank, error) {
	feasibleNodesAfterExtender, err := findNodesThatPassExtenders(ctx, schedFramework.Extenders(), pod, feasibleNodes, diagnosis.NodeToStatus)
	if err != nil {
		return nil, err
	}
	if len(feasibleNodesAfterExtender) != len(feasibleNodes) {
		// Extenders filtered out some nodes.
		//
		// Extender doesn't support any kind of requeueing feature like EnqueueExtensions in the scheduling framework.
		// When Extenders reject some Nodes and the pod ends up being unschedulable,
		// we put fwk.ExtenderName to pInfo.UnschedulablePlugins.
		// This Pod will be requeued from unschedulable pod pool to activeQ/backoffQ
		// by any kind of cluster events.
		// https://github.com/kubernetes/kubernetes/issues/122019
		if diagnosis.UnschedulablePlugins == nil {
			diagnosis.UnschedulablePlugins = sets.New[string]()
		}
		diagnosis.UnschedulablePlugins.Insert(framework.ExtenderName)
	}

	return feasibleNodesAfterExtender, nil
}

// podFit is what findNodesThatFitPod found out about a pod.
type podFit struct {
	// nodes passed the filter plugins and the filter extenders.
	nodes []framework.NodeWithRank
	// ranked tells whether a RankNodes plugin ordered nodes.
	ranked bool
	// keepHigherRanks tells whether nodes behind the lowest feasible rank were kept for caching.
	keepHigherRanks bool
	// diagnosis tells why the other nodes were rejected.
	diagnosis *framework.Diagnosis
	// nodeHint is the node that opportunistic batching suggested for the pod, if any.
	nodeHint string
}

// findNodesThatFitPod filters the nodes to find the ones that fit the pod based on the framework
// filter plugins and filter extenders. With cacheResults, the nodes that RankNodes plugins rank
// behind the lowest feasible rank are kept as well unless opportunistic batching has backed off.
func (a *SchedulingAlgorithm) findNodesThatFitPod(ctx context.Context, schedFramework framework.Framework, state fwk.CycleState, podInfo *framework.QueuedPodInfo, cacheResults bool) (podFit, error) {
	pod := podInfo.Pod
	preFilterOutcome, status := a.prefilterNodes(ctx, schedFramework, state, pod)
	fit := podFit{diagnosis: preFilterOutcome.diagnosis}
	if !status.IsSuccess() {
		if status.IsRejected() {
			return fit, nil
		}
		return fit, status.AsError()
	}

	if a.opportunisticBatchingEnabled(schedFramework) {
		// We get the node hint even if we have a nominated name for simplicity, but we could potentially avoid it
		// in this scenario in the future.
		fit.nodeHint = schedFramework.GetNodeHint(ctx, pod, podInfo.PodSignature, state, a.cycleProvider())
	}

	// "NominatedNodeName" can potentially be set in a previous scheduling cycle as a result of preemption.
	// This node is likely the only candidate that will fit the pod, and hence we try it first before iterating over all nodes.
	// We take the same tack for hinted nodes from the batch module.
	// With DRAPreemption enabled, NominatedNodeName reads the nomination from PodNominator so
	// lagging pod objects do not ignore or drop held DRA devices; when disabled, it returns
	// pod.Status.NominatedNodeName.
	nominatedNodeName := schedFramework.NominatedNodeName(pod)
	if len(nominatedNodeName) > 0 || len(fit.nodeHint) > 0 {
		feasibleNodes, err := a.evaluateNominatedNode(ctx, pod, schedFramework, state, nominatedNodeName, fit.nodeHint, fit.diagnosis)
		if err != nil {
			utilruntime.HandleErrorWithContext(ctx, err, "Evaluation failed on nominated node", "pod", klog.KObj(pod), "node", nominatedNodeName)
		}
		// Nominated node passes all the filters, scheduler is good to assign this node to the pod.
		if len(feasibleNodes) != 0 {
			fit.nodes = feasibleNodes
			return fit, nil
		}
	}

	nodes := a.getCandidateNodes(preFilterOutcome)
	if len(nodes) == 0 {
		return fit, nil
	}

	// Evaluate after GetNodeHint so a threshold-crossing rank_invalidated flush
	// backs off immediately for this pod.
	keepHigherRanks := cacheResults && schedFramework.BatchKeepsHigherRanks()

	// The budget is computed from the candidate list, which PreFilter may have narrowed —
	// not from allNodes.
	numNodesToFind := a.numNodesToFind(schedFramework, int32(len(nodes)))
	feasibleNodes, ranked, err := a.findNodesThatPassFilters(ctx, schedFramework, state, pod, fit.diagnosis, nodes, numNodesToFind, true /* allowRankNodes */, keepHigherRanks)
	// always try to update the a.nextStartNodeIndex regardless of whether an error has occurred
	// this is helpful to make sure that all the nodes have a chance to be searched
	processedNodes := len(feasibleNodes) + fit.diagnosis.NodeToStatus.Len()
	if len(preFilterOutcome.allNodes) > 0 {
		a.nextStartNodeIndex = (a.nextStartNodeIndex + processedNodes) % len(preFilterOutcome.allNodes)
	}
	if err != nil {
		return fit, err
	}

	feasibleNodes, err = a.filterWithExtenders(ctx, schedFramework, pod, feasibleNodes, fit.diagnosis)
	if err != nil {
		return fit, err
	}
	fit.nodes, fit.ranked, fit.keepHigherRanks = feasibleNodes, ranked, keepHigherRanks
	return fit, nil
}

// evaluateNominatedNode checks whether the pod fits its nominated node, or the
// hinted node if nominatedNodeName is empty.
func (a *SchedulingAlgorithm) evaluateNominatedNode(ctx context.Context, pod *v1.Pod, schedFramework framework.Framework, state fwk.CycleState, nominatedNodeName, nodeHint string, diagnosis *framework.Diagnosis) ([]framework.NodeWithRank, error) {
	// In the future we could potentially use the hint if the nominated node failed.
	// https://github.com/kubernetes/kubernetes/issues/135163
	nnn := nominatedNodeName
	if len(nnn) == 0 {
		nnn = nodeHint
	}

	nodeInfo, err := a.nodeInfoSnapshot.GetNodeInPlacement(nnn)
	if err != nil {
		if _, err := a.nodeInfoSnapshot.Get(nnn); err != nil {
			return nil, err
		}
		// It's not an error if NNN is in the cluster but not in the placement.
		// This can happen during the pod group placement scheduling cycle, where we simulate multiple potential placements.
		logger := klog.FromContext(ctx)
		logger.V(4).Info("Pod's nominated node is present in the cluster but not available in the current placement", "pod", klog.KObj(pod), "node", nnn)
		return nil, nil
	}
	node := []fwk.NodeInfo{nodeInfo}
	feasibleNodes, _, err := a.findNodesThatPassFilters(ctx, schedFramework, state, pod, diagnosis, node, int32(len(node)), false /* allowRankNodes */, false /* keepHigherRanks */)
	if err != nil {
		return nil, err
	}

	feasibleNodes, err = findNodesThatPassExtenders(ctx, schedFramework.Extenders(), pod, feasibleNodes, diagnosis.NodeToStatus)
	if err != nil {
		return nil, err
	}

	return feasibleNodes, nil
}

// findNodesThatPassFilters finds the nodes that fit the filter plugins and reports whether
// a RankNodes plugin ordered the evaluated candidates.
// With allowRankNodes, nodes are evaluated in the order of RankNodes plugins, if any of them ranks
// nodes for the pod. The search then ends with the lowest rank that has a feasible node, unless
// keepHigherRanks asks to go on until numNodesToFind nodes are found.
func (a *SchedulingAlgorithm) findNodesThatPassFilters(
	ctx context.Context,
	schedFramework framework.Framework,
	state fwk.CycleState,
	pod *v1.Pod,
	diagnosis *framework.Diagnosis,
	nodes []fwk.NodeInfo,
	numNodesToFind int32,
	allowRankNodes bool,
	keepHigherRanks bool) ([]framework.NodeWithRank, bool, error) {
	numAllNodes := len(nodes)
	if numAllNodes == 0 {
		return nil, false, nil
	}

	var rankedNodes []framework.NodeWithRank
	if allowRankNodes && state.IsPodGroupSchedulingCycle() && numAllNodes > 1 {
		// TODO(#142718): Avoid O(N) allocation of rotatedNodes when RankNodes is skipped.
		rotatedNodes := make([]fwk.NodeInfo, numAllNodes)
		for i := range nodes {
			rotatedNodes[i] = nodes[(a.nextStartNodeIndex+i)%numAllNodes]
		}
		var status *fwk.Status
		rankedNodes, status = schedFramework.RunRankNodesPlugins(ctx, state, pod, rotatedNodes)
		if !status.IsSuccess() {
			return nil, false, status.AsError()
		}
		if len(rankedNodes) > 0 {
			numAllNodes = len(rankedNodes)
		}
	}
	ordered := len(rankedNodes) > 0
	getRankedNode := func(i int) framework.NodeWithRank {
		if ordered {
			return rankedNodes[i]
		}
		return framework.NodeWithRank{NodeInfo: nodes[(a.nextStartNodeIndex+i)%numAllNodes]}
	}

	if !schedFramework.HasFilterPlugins() {
		feasibleNodes := make([]framework.NodeWithRank, numNodesToFind)
		for i := range feasibleNodes {
			feasibleNodes[i] = getRankedNode(i)
		}
		return feasibleNodes, ordered, nil
	}

	errCh := parallelize.NewResultChannel[error]()
	// Extenders may still reject every node of the lowest rank.
	stopOnHigherRank := ordered && !keepHigherRanks && !hasExtenderFilters(schedFramework)
	ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(errors.New("findNodesThatPassFilters has completed"))

	coordinator := newNodeFilterCoordinator(cancel, getRankedNode, numAllNodes, numNodesToFind, ordered, stopOnHigherRank, diagnosis)
	checkNode := func(i int) {
		i, rankedNode, ok := coordinator.nextNode(i)
		if !ok {
			return
		}
		status := schedFramework.RunFilterPluginsWithNominatedPods(ctx, state, pod, rankedNode.NodeInfo)
		if status.Code() == fwk.Error {
			errCh.SendWithCancel(status.AsError(), func() {
				cancel(errors.New("some other Filter operation failed"))
			})
			return
		}
		coordinator.recordResult(i, rankedNode, status)
	}

	beginCheckNode := time.Now()
	statusCode := fwk.Success
	defer func() {
		// We record Filter extension point latency here instead of in framework.go because framework.RunFilterPlugins
		// function is called for each node, whereas we want to have an overall latency for all nodes per scheduling cycle.
		// Note that this latency also includes latency for `addNominatedPods`, which calls framework.RunPreFilterAddPod.
		metrics.FrameworkExtensionPointDuration.WithLabelValues(metrics.Filter, statusCode.String(), schedFramework.ProfileName()).Observe(metrics.SinceInSeconds(beginCheckNode))
	}()

	// Stops searching for more nodes once the configured number of feasible nodes
	// are found or once higher-rank nodes are reached after finding a feasible lower-rank node.
	schedFramework.Parallelizer().Until(ctx, numAllNodes, checkNode, metrics.Filter)
	if err := errCh.Receive(); err != nil {
		statusCode = fwk.Error
		return coordinator.feasibleNodes, ordered, err
	}
	return coordinator.feasibleNodes, ordered, nil
}

type nodeFilterResult struct {
	done   bool
	status *fwk.Status
}

// nodeFilterCoordinator coordinates parallel node filtering.
// When ordered is true, workers claim indices sequentially via nextNode and record results out of
// order, while commitReadyLocked drains completed results in contiguous index and rank order.
// When ordered is false, recordResult commits each node result immediately without waiting for
// earlier indices.
type nodeFilterCoordinator struct {
	cancel           context.CancelCauseFunc
	getRankedNode    func(int) framework.NodeWithRank
	numAllNodes      int
	numNodesToFind   int32
	ordered          bool
	stopOnHigherRank bool

	nextNodeIndex   atomic.Int32
	minFeasibleRank atomic.Int64

	lock          sync.Mutex
	committedIdx  int
	results       []nodeFilterResult
	feasibleNodes []framework.NodeWithRank
	diagnosis     *framework.Diagnosis
}

func newNodeFilterCoordinator(
	cancel context.CancelCauseFunc,
	getRankedNode func(int) framework.NodeWithRank,
	numAllNodes int,
	numNodesToFind int32,
	ordered bool,
	stopOnHigherRank bool,
	diagnosis *framework.Diagnosis,
) *nodeFilterCoordinator {
	var results []nodeFilterResult
	if ordered {
		results = make([]nodeFilterResult, numAllNodes)
	}
	c := &nodeFilterCoordinator{
		cancel:           cancel,
		getRankedNode:    getRankedNode,
		numAllNodes:      numAllNodes,
		numNodesToFind:   numNodesToFind,
		ordered:          ordered,
		stopOnHigherRank: stopOnHigherRank,
		results:          results,
		feasibleNodes:    make([]framework.NodeWithRank, 0, numNodesToFind),
		diagnosis:        diagnosis,
	}
	c.minFeasibleRank.Store(math.MaxInt64)
	return c
}

func (c *nodeFilterCoordinator) nextNode(i int) (int, framework.NodeWithRank, bool) {
	if !c.ordered {
		return i, c.getRankedNode(i), true
	}
	// Parallelizer().Until dispatches work in static chunks, so when ordered is true we
	// ignore its chunked index and claim sequential indices via nextNodeIndex.
	i = int(c.nextNodeIndex.Add(1) - 1)
	rankedNode := c.getRankedNode(i)
	if int64(rankedNode.Rank) > c.minFeasibleRank.Load() {
		// Do not cancel ctx here: earlier nodes (< i) with lower or equal rank may
		// still be running Filter plugins that treat ctx cancellation as Unschedulable.
		return 0, framework.NodeWithRank{}, false
	}
	return i, rankedNode, true
}

func (c *nodeFilterCoordinator) recordResult(i int, rankedNode framework.NodeWithRank, status *fwk.Status) {
	c.lock.Lock()
	defer c.lock.Unlock()

	if !c.ordered {
		c.commitNodeLocked(rankedNode, status)
		return
	}
	if c.stopOnHigherRank && status.IsSuccess() && int64(rankedNode.Rank) < c.minFeasibleRank.Load() {
		c.minFeasibleRank.Store(int64(rankedNode.Rank))
	}
	c.results[i] = nodeFilterResult{done: true, status: status}
	c.commitReadyLocked()
}

func (c *nodeFilterCoordinator) commitReadyLocked() {
	for c.committedIdx < c.numAllNodes && int32(len(c.feasibleNodes)) < c.numNodesToFind {
		rankedCandidate := c.getRankedNode(c.committedIdx)
		if int64(rankedCandidate.Rank) > c.minFeasibleRank.Load() {
			c.cancel(errors.New("findNodesThatPassFilters has found feasible nodes of lower rank"))
			return
		}
		res := c.results[c.committedIdx]
		if !res.done {
			return
		}
		c.committedIdx++
		c.commitNodeLocked(rankedCandidate, res.status)
	}
}

func (c *nodeFilterCoordinator) commitNodeLocked(rankedCandidate framework.NodeWithRank, status *fwk.Status) {
	if status.IsSuccess() {
		if int32(len(c.feasibleNodes)) < c.numNodesToFind {
			c.feasibleNodes = append(c.feasibleNodes, rankedCandidate)
			if int32(len(c.feasibleNodes)) >= c.numNodesToFind {
				c.cancel(errors.New("findNodesThatPassFilters has found enough nodes"))
			}
		}
	} else {
		c.diagnosis.NodeToStatus.Set(rankedCandidate.NodeInfo.Node().Name, status)
		c.diagnosis.AddPluginStatus(status)
	}
}

// numNodesToFind decides how many feasible nodes Filter should collect, following
// kube-scheduler's percentageOfNodesToScore policy. When no extenders filter nodes and scoring is
// either unconfigured or skipped via firstFit, there is no use for a second candidate, so one is enough.
func (a *SchedulingAlgorithm) numNodesToFind(schedFramework framework.Framework, numAllNodes int32) int32 {
	if numAllNodes == 0 {
		return 0
	}

	if !hasExtenderFilters(schedFramework) && (a.firstFit || !hasScoring(schedFramework)) {
		return 1
	}
	return a.numFeasibleNodesToFind(schedFramework.PercentageOfNodesToScore(), numAllNodes)
}

// numFeasibleNodesToFind returns the number of feasible nodes that once found, the scheduler stops
// its search for more feasible nodes.
func (a *SchedulingAlgorithm) numFeasibleNodesToFind(percentageOfNodesToScore *int32, numAllNodes int32) (numNodes int32) {
	if numAllNodes < minFeasibleNodesToFind {
		return numAllNodes
	}

	// Use profile percentageOfNodesToScore if it's set. Otherwise, use global percentageOfNodesToScore.
	var percentage int32
	if percentageOfNodesToScore != nil {
		percentage = *percentageOfNodesToScore
	} else {
		percentage = a.percentageOfNodesToScore
	}

	if percentage == 0 {
		percentage = max(int32(50)-numAllNodes/125, minFeasibleNodesPercentageToFind)
	}

	numNodes = numAllNodes * percentage / 100
	if numNodes < minFeasibleNodesToFind {
		return minFeasibleNodesToFind
	}

	return numNodes
}

// prepareAssumedPod returns the copy of podInfo that will be recorded as assumed (bound).
// It doesn't modify the podInfo object in cache - the caller is responsible for storing the result.
func (a *SchedulingAlgorithm) prepareAssumedPod(state fwk.CycleState, podInfo *framework.QueuedPodInfo, host string) *framework.QueuedPodInfo {

	assumedPodInfo := podInfo.DeepCopy()
	assumedPodInfo.Pod.Spec.NodeName = host
	if utilfeature.DefaultFeatureGate.Enabled(features.DRANodeAllocatableResources) {
		// If DRANodeAllocatableResources is enabled, copy the calculated node allocatable resource claim status
		// from the cycle state to the assumed pod's status. This ensures that the scheduler's
		// cached version of the pod reflects the node allocatable resources allocated
		// for this scheduling cycle, making this information available for NodeInfo cache update.
		// Any potential ExtraNodeAllocatableResources from a previously failed scheduling attempt is overwritten.
		// This field is not explicitly cleared as the Pod object is reconstructed in handleSchedulingFailure()
		// before re-queueing.
		assumedPodInfo.Pod.Status.ExtraNodeAllocatableResources = framework.GetExtraNodeAllocatableResources(state, host)
	}
	return assumedPodInfo
}

// reserve runs Reserve plugins for the assumed pod and converts plugin rejections
// into a single-node FitError.
func (a *SchedulingAlgorithm) reserve(ctx context.Context, state fwk.CycleState,
	schedFramework framework.Framework, assumedPodInfo *framework.QueuedPodInfo,
	origPod *v1.Pod, host string) *fwk.Status {
	if status := schedFramework.RunReservePluginsReserve(ctx, state, assumedPodInfo.Pod, host); !status.IsSuccess() {
		if status.IsRejected() {
			fitErr := &framework.FitError{
				NumAllNodes: 1,
				Pod:         origPod,
				Diagnosis: framework.Diagnosis{
					NodeToStatus: framework.NewDefaultNodeToStatus(),
				},
			}
			fitErr.Diagnosis.NodeToStatus.Set(host, status)
			fitErr.Diagnosis.AddPluginStatus(status)
			return fwk.NewStatus(status.Code()).WithError(fitErr)
		}
		return status
	}
	return nil
}

// FindAllNodesThatFitPod evaluates all placement nodes without early-exit shortcuts
// so callers inspecting cluster capacity or running custom batching receive exhaustive results.
func (a *SchedulingAlgorithm) FindAllNodesThatFitPod(ctx context.Context, state fwk.CycleState, schedFramework framework.Framework, podInfo *framework.QueuedPodInfo) ([]fwk.NodeInfo, *framework.Diagnosis, error) {
	pod := podInfo.Pod
	preFilterOutcome, status := a.prefilterNodes(ctx, schedFramework, state, pod)
	diagnosis := preFilterOutcome.diagnosis
	if !status.IsSuccess() {
		if status.IsRejected() {
			return nil, diagnosis, nil
		}
		return nil, diagnosis, status.AsError()
	}

	nodes := a.getCandidateNodes(preFilterOutcome)
	if len(nodes) == 0 {
		return nil, diagnosis, nil
	}

	rankedFeasibleNodes, _, err := a.findNodesThatPassFilters(ctx, schedFramework, state, pod, diagnosis, nodes, int32(len(nodes)), false /* allowRankNodes */, false /* keepHigherRanks */)
	if err != nil {
		return nil, diagnosis, err
	}
	rankedFeasibleNodes, err = a.filterWithExtenders(ctx, schedFramework, pod, rankedFeasibleNodes, diagnosis)
	if err != nil {
		return nil, diagnosis, err
	}
	feasibleNodes := make([]fwk.NodeInfo, len(rankedFeasibleNodes))
	for i, n := range rankedFeasibleNodes {
		feasibleNodes[i] = n.NodeInfo
	}
	return feasibleNodes, diagnosis, nil
}

// AssumeAndReserveInCache assumes the pod into the scheduler cache and runs Reserve plugins.
// If Reserve plugins fail, the assumption is rolled back from the cache.
func (a *SchedulingAlgorithm) AssumeAndReserveInCache(ctx context.Context, state fwk.CycleState,
	schedFramework framework.Framework, podInfo *framework.QueuedPodInfo,
	scheduleResult ScheduleResult) (*framework.QueuedPodInfo, *fwk.Status) {

	if utilfeature.DefaultFeatureGate.Enabled(features.InPlacePodVerticalScalingSchedulerPreemption) && compresource.IsPodResizeDeferred(podInfo.Pod) {
		// A deferred resize pod is already bound, and the cache already counts its resources.
		return podInfo.DeepCopy(), nil
	}
	logger := klog.FromContext(ctx)
	host := scheduleResult.SuggestedHost
	assumedPodInfo := a.prepareAssumedPod(state, podInfo, host)
	if err := a.cache.AssumePod(logger, assumedPodInfo.Pod); err != nil {
		logger.Error(err, "Scheduler cache AssumePod failed")
		return assumedPodInfo, fwk.AsStatus(err)
	}
	// When in-memory nomination tracking is active, keep the nomination until
	// Reserve and Permit succeed in prepareForBindingCycle (or clear it on failure).
	if !schedFramework.TracksNominationInMemory(assumedPodInfo.Pod) {
		schedFramework.DeleteNominatedPodIfExists(assumedPodInfo.Pod)
	}

	if status := a.reserve(ctx, state, schedFramework, assumedPodInfo, podInfo.Pod, host); !status.IsSuccess() {
		if err := a.UnreserveAndForgetFromCache(ctx, state, schedFramework, assumedPodInfo, host); err != nil {
			utilruntime.HandleErrorWithContext(ctx, err, "UnreserveAndForgetFromCache failed")
		}
		return assumedPodInfo, status
	}
	return assumedPodInfo, nil
}

// UnreserveAndForgetFromCache runs Unreserve plugins and forgets the pod from the scheduler cache.
func (a *SchedulingAlgorithm) UnreserveAndForgetFromCache(ctx context.Context, state fwk.CycleState,
	schedFramework framework.Framework, assumedPodInfo *framework.QueuedPodInfo, nodeName string) error {

	if utilfeature.DefaultFeatureGate.Enabled(features.InPlacePodVerticalScalingSchedulerPreemption) && compresource.IsPodResizeDeferred(assumedPodInfo.Pod) {
		// AssumeAndReserveInCache neither assumed nor reserved a deferred resize pod.
		return nil
	}
	logger := klog.FromContext(ctx)
	schedFramework.RunReservePluginsUnreserve(ctx, state, assumedPodInfo.Pod, nodeName)
	// No nomination restore here: a pod that fails after a cache assume goes back
	// through handleSchedulingFailure, which re-adds the nomination itself.
	return a.cache.ForgetPod(logger, assumedPodInfo.Pod)
}

// AssumeAndReserveInSnapshot assumes the pod into the transient node snapshot and runs Reserve plugins.
// On success, it returns a nil status and a non-nil revert function to roll back the assumption and
// reservation from the snapshot if needed. On failure, any partial assumption or reservation is rolled
// back internally and the returned revert function is nil.
//
// This method mutates shared snapshot structures (nodeInfoSnapshot) without internal mutex locks.
// It is not thread-safe; concurrent calls on the same snapshot are unsupported and callers must ensure
// exclusive access.
func (a *SchedulingAlgorithm) AssumeAndReserveInSnapshot(ctx context.Context, state fwk.CycleState,
	schedFramework framework.Framework, podInfo *framework.QueuedPodInfo,
	scheduleResult ScheduleResult) (*fwk.Status, func()) {

	logger := klog.FromContext(ctx)
	host := scheduleResult.SuggestedHost

	assumedPodInfo := a.prepareAssumedPod(state, podInfo, host)
	if err := a.nodeInfoSnapshot.AssumePod(assumedPodInfo.PodInfo); err != nil {
		logger.Error(err, "Scheduler snapshot AssumePod failed")
		return fwk.AsStatus(err), nil
	}
	schedFramework.DeleteNominatedPodIfExists(assumedPodInfo.Pod)

	revert := func() {
		if err := a.unreserveAndForgetFromSnapshot(ctx, state, schedFramework, assumedPodInfo, host); err != nil {
			utilruntime.HandleErrorWithContext(ctx, err, "ForgetPod failed")
		}
	}
	if status := a.reserve(ctx, state, schedFramework, assumedPodInfo, podInfo.Pod, host); !status.IsSuccess() {
		revert()
		return status, nil
	}
	return nil, revert
}

// unreserveAndForgetFromSnapshot runs Unreserve plugins, forgets the pod from the node snapshot,
// and restores any existing pod nomination.
//
// This method mutates shared snapshot structures (nodeInfoSnapshot) without internal mutex locks.
// It is not thread-safe; concurrent calls on the same snapshot are unsupported.
func (a *SchedulingAlgorithm) unreserveAndForgetFromSnapshot(ctx context.Context, state fwk.CycleState,
	schedFramework framework.Framework, assumedPodInfo *framework.QueuedPodInfo, nodeName string) error {

	logger := klog.FromContext(ctx)
	schedFramework.RunReservePluginsUnreserve(ctx, state, assumedPodInfo.Pod, nodeName)
	if err := a.nodeInfoSnapshot.ForgetPod(logger, assumedPodInfo.Pod); err != nil {
		return err
	}
	if assumedPodInfo.Pod.Status.NominatedNodeName != "" {
		// The assume removed the nomination; reverting a tentative assume restores it.
		schedFramework.AddNominatedPod(logger, assumedPodInfo.PodInfo, &fwk.NominatingInfo{
			NominatedNodeName: assumedPodInfo.Pod.Status.NominatedNodeName,
			NominatingMode:    fwk.ModeOverride,
		})
	}
	return nil
}
