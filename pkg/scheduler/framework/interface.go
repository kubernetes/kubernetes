/*
Copyright 2019 The Kubernetes Authors.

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

// This file defines the scheduling framework plugin interfaces.

package framework

import (
	"context"
	"sync"
	"time"

	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/util/sets"
	fwk "k8s.io/kube-scheduler/framework"
	"k8s.io/kubernetes/pkg/scheduler/apis/config"
)

// NodeToStatus contains the statuses of the Nodes where the incoming Pod was not schedulable.
type NodeToStatus struct {
	// nodeToStatus contains specific statuses of the nodes.
	nodeToStatus map[string]*fwk.Status
	// absentNodesStatus defines a status for all nodes that are absent in nodeToStatus map.
	// By default, all absent nodes are UnschedulableAndUnresolvable.
	absentNodesStatus *fwk.Status
}

// NewDefaultNodeToStatus creates NodeToStatus without any node in the map.
// The absentNodesStatus is set by default to UnschedulableAndUnresolvable.
func NewDefaultNodeToStatus() *NodeToStatus {
	return NewNodeToStatus(make(map[string]*fwk.Status), fwk.NewStatus(fwk.UnschedulableAndUnresolvable))
}

// NewNodeToStatus creates NodeToStatus initialized with given nodeToStatus and absentNodesStatus.
func NewNodeToStatus(nodeToStatus map[string]*fwk.Status, absentNodesStatus *fwk.Status) *NodeToStatus {
	return &NodeToStatus{
		nodeToStatus:      nodeToStatus,
		absentNodesStatus: absentNodesStatus,
	}
}

// Get returns the status for given nodeName. If the node is not in the map, the absentNodesStatus is returned.
func (m *NodeToStatus) Get(nodeName string) *fwk.Status {
	if status, ok := m.nodeToStatus[nodeName]; ok {
		return status
	}
	return m.absentNodesStatus
}

// Set sets status for given nodeName.
func (m *NodeToStatus) Set(nodeName string, status *fwk.Status) {
	m.nodeToStatus[nodeName] = status
}

// Len returns length of nodeToStatus map. It is not aware of number of absent nodes.
func (m *NodeToStatus) Len() int {
	return len(m.nodeToStatus)
}

// AbsentNodesStatus returns absentNodesStatus value.
func (m *NodeToStatus) AbsentNodesStatus() *fwk.Status {
	return m.absentNodesStatus
}

// SetAbsentNodesStatus sets absentNodesStatus value.
func (m *NodeToStatus) SetAbsentNodesStatus(status *fwk.Status) {
	m.absentNodesStatus = status
}

// ForEachExplicitNode runs fn for each node which status is explicitly set.
// Imporatant note, it runs the fn only for nodes with a status explicitly registered,
// and hence may not run the fn for all existing nodes.
// For example, if PreFilter rejects all Nodes, the scheduler would NOT set a failure status to every Node,
// but set a failure status as AbsentNodesStatus.
// You're supposed to get a status from AbsentNodesStatus(), and consider all other nodes that are rejected by them.
func (m *NodeToStatus) ForEachExplicitNode(fn func(nodeName string, status *fwk.Status)) {
	for nodeName, status := range m.nodeToStatus {
		fn(nodeName, status)
	}
}

// NodesForStatusCode returns a list of NodeInfos for the nodes that matches a given status code.
// If the absentNodesStatus matches the code, all existing nodes are fetched using nodeLister
// and filtered using NodeToStatus.Get.
// If the absentNodesStatus doesn't match the code, nodeToStatus map is used to create a list of nodes
// and nodeLister.Get is used to obtain NodeInfo for each.
func (m *NodeToStatus) NodesForStatusCode(nodeLister fwk.NodeInfoLister, code fwk.Code) ([]fwk.NodeInfo, error) {
	var resultNodes []fwk.NodeInfo

	if m.AbsentNodesStatus().Code() == code {
		allNodes, err := nodeLister.List()
		if err != nil {
			return nil, err
		}
		if m.Len() == 0 {
			// All nodes are absent and status code is matching, so can return all nodes.
			return allNodes, nil
		}
		// Need to find all the nodes that are absent or have a matching code using the allNodes.
		for _, node := range allNodes {
			nodeName := node.Node().Name
			if status := m.Get(nodeName); status.Code() == code {
				resultNodes = append(resultNodes, node)
			}
		}
		return resultNodes, nil
	}

	m.ForEachExplicitNode(func(nodeName string, status *fwk.Status) {
		if status.Code() == code {
			if nodeInfo, err := nodeLister.Get(nodeName); err == nil {
				resultNodes = append(resultNodes, nodeInfo)
			}
		}
	})

	return resultNodes, nil
}

// PodsToActivateKey is a reserved state key for stashing pods.
// If the stashed pods are present in unschedulableEntities or backoffQ，they will be
// activated (i.e., moved to activeQ) in two phases:
// - end of a scheduling cycle if it succeeds (will be cleared from `PodsToActivate` if activated)
// - end of a binding cycle if it succeeds
var PodsToActivateKey fwk.StateKey = "kubernetes.io/pods-to-activate"

// PodsToActivate stores pods to be activated.
type PodsToActivate struct {
	sync.Mutex
	// Map is keyed with namespaced pod name, and valued with the pod.
	Map map[string]*v1.Pod
}

// Clone just returns the same state.
func (s *PodsToActivate) Clone() fwk.StateData {
	return s
}

// NewPodsToActivate instantiates a PodsToActivate object.
func NewPodsToActivate() *PodsToActivate {
	return &PodsToActivate{Map: make(map[string]*v1.Pod)}
}

// SortedScoredNodes is a list of scored nodes, returned from scheduling.
type SortedScoredNodes interface {
	Pop() fwk.NodePluginScores
	Len() int
	// Ranked reports whether the nodes are ordered by node rank first.
	Ranked() bool
	// TopRanked returns the name and rank of the next node Pop would return,
	// or ok=false if the list is empty or not ranked.
	TopRanked() (nodeName string, rank int, ok bool)
	// LastPoppedRank returns the rank of the node most recently returned by Pop,
	// if that node was nodeName and the list is ranked.
	LastPoppedRank(nodeName string) (int, bool)
	// UnorderedList returns all nodes in heap-internal order (not sorted by score).
	UnorderedList() []fwk.NodePluginScores
	// UnorderedRanks returns the ranks corresponding to UnorderedList in the same
	// heap-internal order, or nil if the nodes are not ranked.
	UnorderedRanks() []int
}

// NodeWithRank associates a NodeInfo with a non-negative integer rank.
// Lower rank values represent better nodes (rank 0 is best).
type NodeWithRank struct {
	NodeInfo fwk.NodeInfo
	Rank     int
}

// RankNodesPlugin is an interface for plugins that rank candidate nodes
// before Filter during PodGroup scheduling cycles.
type RankNodesPlugin interface {
	fwk.Plugin
	// RankNodes ranks the given nodes for the pod. Nodes should be returned
	// ordered by non-decreasing Rank (0 is best). If the plugin does not wish
	// to rank nodes for this cycle, it may return a Skip status.
	//
	// Opportunistic batching reuses the order for the following pods of the cycle, which
	// puts four requirements on the plugin:
	//   - it must implement fwk.SignPlugin so that pods whose attributes lead to different
	//     node orders do not share a signature (or are marked unsignable);
	//   - returning Skip leaves the batch unranked (ignoring rank invalidations), so whether
	//     RankNodes skips or ranks must not change across pods sharing a signature in the
	//     same PodGroup scheduling cycle;
	//   - whether a node ranks before, after or equal to another one must not depend on
	//     the other nodes passed in the same call, so that a subset can be ranked again
	//     on its own;
	//   - whenever the rank of a node changes, the plugin has to report it through
	//     NodeRankInvalidator (InvalidateNodeRank when only one node's rank changed,
	//     or InvalidateNodeRanks otherwise).
	RankNodes(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodes []fwk.NodeInfo) ([]NodeWithRank, *fwk.Status)
}

// NominationEvent describes resources which became available, as the
// informer would report it if a pod had released them, for example a
// ResourceClaim update which removes an allocation.
//
// TODO(KEP-5690): before beta, address two gaps of these synthetic events:
//   - OldObj and NewObj are fabricated API objects which the scheduling queue
//     passes to the queueing hints of all plugins registered for the event,
//     out of sync with the informers. Use a dedicated ClusterEvent for
//     nominations (with the pod and the node name) instead, or route a
//     NominationEvent only to the plugin which returned it.
//   - The scheduling queue moves pods for these events synchronously, while
//     it is locked, also in the scheduling goroutine. Only the state updates
//     of AddNomination and RemoveNomination need to be synchronous; moving
//     pods, which scans all unschedulable pods, should happen outside of it.
type NominationEvent struct {
	Event  fwk.ClusterEvent
	OldObj any
	NewObj any
}

// NominationChangeResult is what a plugin returns when a nomination got
// added, replaced or removed.
type NominationChangeResult struct {
	// Events describe resources which became available because of the
	// change. The scheduler lets pods with lower or equal priority than the
	// nominated pod retry with them, like after a real release of those
	// resources.
	Events []NominationEvent
}

// NominationExtensions is an optional interface for plugins which keep
// in-memory state about the resources that a pod is going to get on the node
// which the PodNominator nominates it to, like devices which preemption freed
// for the pod. A change of the nominated node is a removal followed by an
// addition. A nomination to the same node again, by a PostFilter plugin, is
// an addition which replaces the previous one.
//
// When a nominated pod gets assumed, its nomination only ends once Reserve
// and Permit let it through, so plugins can compare the resources of the
// nomination with what the pod reserved and return events only for resources
// which the pod does not keep. If Reserve or Permit reject the pod, the
// nomination ends when it gets cleared afterwards, after Unreserve. Assumed
// pods are accounted for by Reserve and Unreserve, as usual.
//
// None of these calls applies nominations for scheduling. That is left to
// PreFilterExtensions: the framework calls AddPod for the nominated pods
// with priority >= priority(pod) (excluding pod itself), and plugins apply
// the nomination of such a pod there.
//
// PrepareNomination runs on the scheduling goroutine after PostFilter (while
// CycleState is still live) when a failed scheduling cycle nominates a node.
// AddNomination and RemoveNomination run under PriorityQueue.lock, from any
// goroutine, when PodNominator adds, replaces, or removes a nomination (in
// FailureHandler, prepareForBindingCycle, or informer handlers). All three
// methods must stay fast, and AddNomination and RemoveNomination must not call
// back into the scheduling queue or the API server.
//
// Pods of pod groups and shared claims are not supported yet: none of these
// get called for a pod of a pod group, whose nomination a pod group
// scheduling cycle removes and restores for every placement which it tries.
//
// The interface is internal to kube-scheduler and only used when the
// DRAPreemption feature gate is enabled. It may change or move into the
// framework before KEP-5690 graduates.
type NominationExtensions interface {
	fwk.Plugin
	// PrepareNomination is called after PostFilter when a failed scheduling
	// cycle nominates pod to nodeName, while the CycleState of the cycle is
	// still live. It extracts and returns opaque nomination data (or nil) for
	// pod on nodeName outside PriorityQueue.lock; like AddNomination and
	// RemoveNomination, it runs synchronously and must stay fast.
	//
	// If PodNominator commits that nomination right afterwards, the framework
	// passes this value as nominationData to AddNomination of the same plugin;
	// otherwise it drops the value, for example if the pod got deleted. It
	// exists because the PodNominator doesn't have the CycleState. It may go
	// away once nominations carry the information which a cycle selected
	// besides the node, which may be more than resources, e.g. a topology
	// placement.
	//
	// PrepareNomination must not change the state of the plugin: when the
	// framework drops the value, the plugin gets neither an AddNomination nor
	// a RemoveNomination call to clean up.
	PrepareNomination(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeName string) any
	// AddNomination is called when pod got nominated to nodeName.
	// nominationData is the opaque nomination data that PrepareNomination
	// returned for this nomination, nil if nothing was prepared for it, for
	// example for nominations read from the API. Each value returned by
	// PrepareNomination gets passed at most once.
	//
	// If the pod was nominated to nodeName already, plugins replace the
	// previous nomination and return events for its resources which the new
	// one doesn't keep, like RemoveNomination.
	AddNomination(ctx context.Context, pod *v1.Pod, nodeName string, nominationData any) NominationChangeResult
	// RemoveNomination is called when the nomination of pod to nodeName
	// ended, including when the pod got assumed, bound or deleted. Plugins
	// return events for the resources of the nomination which become
	// available, as if a pod using them got removed, e.g. ResourceClaim
	// updates which clear the allocation, and drop it.
	//
	// When the nomination ends because the pod got assumed and Reserve and
	// Permit succeeded, pod.Spec.NodeName is the node that the pod is assumed
	// on, so plugins can compare the nomination with what the pod reserved
	// there. Otherwise pod.Spec.NodeName is empty.
	RemoveNomination(ctx context.Context, pod *v1.Pod, nodeName string) NominationChangeResult
}

// NominationExtensionsRunner runs the NominationExtensions of the plugins of
// a profile. All methods are no-ops when no plugin implements them, and for
// pods of pod groups.
type NominationExtensionsRunner interface {
	// RunNominationExtensionsPrepareNomination calls PrepareNomination of all
	// plugins and buffers the returned nomination data for pod on nodeName
	// until AddNomination consumes it or done is called.
	RunNominationExtensionsPrepareNomination(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeName string) (done func())
	// RunNominationExtensionsAddNomination calls AddNomination of all plugins,
	// passing each plugin its pending nomination data for pod on nodeName (if
	// any), and returns all emitted events.
	RunNominationExtensionsAddNomination(ctx context.Context, pod *v1.Pod, nodeName string) []NominationEvent
	// RunNominationExtensionsRemoveNomination calls RemoveNomination of all
	// plugins and returns all emitted events.
	RunNominationExtensionsRemoveNomination(ctx context.Context, pod *v1.Pod, nodeName string) []NominationEvent
}

// VictimExtensions is an optional interface for plugins which manage
// resources that preempted pods release asynchronously, after the pods are
// gone, for example ResourceClaims which the resourceclaim controller
// deallocates.
//
// Tracking victims is independent of nominations and of which pod preempted
// them: the plugins only use it to keep pods from starting another
// preemption while resources released by an earlier one are still being
// reclaimed. Victims are not treated as removed in later scheduling cycles
// or preemption simulations.
//
// The interface is internal to kube-scheduler and only used when the
// DRAPreemption feature gate is enabled. It may change or move into the
// framework before KEP-5690 graduates.
type VictimExtensions interface {
	fwk.Plugin
	// AssumeVictim is called once the preemption of victim is under way: the
	// API call which deletes it succeeded, it got rejected in memory, or its
	// deletion had started already. Plugins track what the victim releases
	// asynchronously until it got released. Victims whose preemption failed
	// are not reported, so nothing needs to be undone. A preemptor which
	// preempts asynchronously doesn't get scheduled again before
	// AssumeVictim was called for its victims whose preemption is under way.
	//
	// It may be called concurrently, also after the scheduling cycle which
	// selected the victim ended, and more than once for the same victim (for
	// example, when a later preemption selects an already-terminating
	// victim). Plugin implementations must therefore be idempotent.
	//
	// When it is called, the victim may be gone already (the delete call
	// returned NotFound), and what it released asynchronously may have been
	// released already, too. Plugins must therefore check the current state
	// of those resources instead of only waiting for future informer events.
	AssumeVictim(ctx context.Context, victim *v1.Pod)
	// PodEligibleToPreempt reports whether pod may start another preemption,
	// or whether resources released by an earlier preemption on
	// nominatedNodeName are still being reclaimed. nominatedNodeName is the
	// node the pod is currently nominated to, if any. If not eligible, the
	// string explains why.
	PodEligibleToPreempt(ctx context.Context, pod *v1.Pod, nominatedNodeName string) (bool, string)
}

// VictimExtensionsRunner runs the VictimExtensions of the plugins of a
// profile. All methods are no-ops when no plugin implements them.
type VictimExtensionsRunner interface {
	// RunVictimExtensionsAssumeVictim calls AssumeVictim of all plugins.
	RunVictimExtensionsAssumeVictim(ctx context.Context, victim *v1.Pod)
	// RunVictimExtensionsPodEligibleToPreempt returns the result of the
	// first plugin which reports that the pod is not eligible.
	RunVictimExtensionsPodEligibleToPreempt(ctx context.Context, pod *v1.Pod, nominatedNodeName string) (bool, string)
}

// NominatedNodeNameGetter provides the nominated node of a pod as the
// PodNominator knows it. The scheduling queue implements it as the
// PodNominator of kube-scheduler, and Framework implements it by delegating
// to its PodNominator.
//
// The interface is internal to kube-scheduler.
type NominatedNodeNameGetter interface {
	// NominatedNodeName returns the node that pod is nominated to. If the
	// DRAPreemption feature gate is enabled and pod is not a pod of a pod
	// group, it returns the nomination in the PodNominator, which the
	// scheduler sets or clears before it patches the pod. Otherwise it
	// returns pod.Status.NominatedNodeName.
	NominatedNodeName(pod *v1.Pod) string
	// TracksNominationInMemory reports whether the PodNominator tracks the
	// nomination of pod in memory: the DRAPreemption feature gate is enabled
	// and pod is not a pod of a pod group. For such a pod, the scheduling
	// queue requeues the pods blocked by the nomination when it ends, and the
	// nomination of the assumed pod is kept until Reserve and Permit succeed.
	TracksNominationInMemory(pod *v1.Pod) bool
}

// NodeRankInvalidator is implemented by the handle that the framework passes to plugins.
// It lets a plugin report that the order returned by a RankNodesPlugin no longer holds,
// typically from Reserve or Unreserve, where the state that the ranks are derived from changes.
// The framework then stops reusing cached ranks that no longer hold.
type NodeRankInvalidator interface {
	// InvalidateNodeRanks reports that the ranks of multiple or unspecified nodes may have changed.
	// It is safe for concurrent use.
	InvalidateNodeRanks()
	// InvalidateNodeRank reports that the rank of nodeName alone may have changed.
	// If nodeName is the node chosen for the previous pod, opportunistic batching can still
	// reuse the remaining cached candidates, re-ranking only when nodeName remains feasible.
	// It is safe for concurrent use.
	InvalidateNodeRank(nodeName string)
}

// Framework manages the set of plugins in use by the scheduling framework.
// Configured plugins are called at specified points in a scheduling context.
type Framework interface {
	fwk.Handle
	NominatedNodeNameGetter
	NominationExtensionsRunner
	VictimExtensionsRunner
	NodeRankInvalidator

	// PreEnqueuePlugins returns the registered preEnqueue plugins.
	PreEnqueuePlugins() []fwk.PreEnqueuePlugin

	// EnqueueExtensions returns the registered Enqueue extensions.
	EnqueueExtensions() []fwk.EnqueueExtensions

	// QueueSortFunc returns the function to sort pods in scheduling queue
	QueueSortFunc() fwk.LessFunc

	// SignPod creates a scheduling signature for a given pod, if possible. Two pods with the same signature
	// should get the same feasibility and scores for any given set of nodes even after one of them gets assigned. If some plugins
	// are unable to create a signature, the pod may be "unsignable" which disables results caching
	// and gang scheduling optimizations.
	// See https://github.com/kubernetes/enhancements/tree/master/keps/sig-scheduling/5598-opportunistic-batching
	SignPod(ctx context.Context, pod *v1.Pod) fwk.PodSignature

	// RunRankNodesPlugins runs the set of configured RankNodes plugins.
	// It returns the ranked nodes from the first plugin that returns a Success status,
	// or a non-success Status if any plugin returns a status other than Success or Skip.
	// If no plugin ranks the nodes (e.g., all return Skip or none are configured),
	// it returns a nil slice and a nil Status.
	RunRankNodesPlugins(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodes []fwk.NodeInfo) ([]NodeWithRank, *fwk.Status)

	// RunPreFilterPlugins runs the set of configured PreFilter plugins. It returns
	// *fwk.Status and its code is set to non-success if any of the plugins returns
	// anything but Success. If a non-success status is returned, then the scheduling
	// cycle is aborted.
	// It also returns a PreFilterResult, which may influence what or how many nodes to
	// evaluate downstream.
	// The third returns value contains PreFilter plugin that rejected some or all Nodes with PreFilterResult.
	// But, note that it doesn't contain any plugin when a plugin rejects this Pod with non-success status,
	// not with PreFilterResult.
	RunPreFilterPlugins(ctx context.Context, state fwk.CycleState, pod *v1.Pod) (*fwk.PreFilterResult, *fwk.Status, sets.Set[string])

	// RunPostFilterPlugins runs the set of configured PostFilter plugins.
	// PostFilter plugins can either be informational, in which case should be configured
	// to execute first and return Unschedulable status, or ones that try to change the
	// cluster state to make the pod potentially schedulable in a future scheduling cycle.
	RunPostFilterPlugins(ctx context.Context, state fwk.CycleState, pod *v1.Pod, filteredNodeStatusMap fwk.NodeToStatusReader) (*fwk.PostFilterResult, *fwk.Status)

	// GetNodeHint returns a "node hint" for a given pod. A node hint is the name of a node provided by the batching code when information
	// from the previous scheduling cycle can be reused for this cycle.
	// If the batching code cannot provide a hint, the function returns "".
	// See git.k8s.io/enhancements/keps/sig-scheduling/5598-opportunistic-batching
	GetNodeHint(ctx context.Context, pod *v1.Pod, signature fwk.PodSignature, state fwk.CycleState, cycleCount int64) string

	// StoreScheduleResults stores the results after we have sorted and filtered nodes.
	StoreScheduleResults(ctx context.Context, signature fwk.PodSignature, hintedNode, chosenNode string, otherNodes SortedScoredNodes, cycleCount int64)

	// FlushBatch drops any cached batching state without counting a cache flush metric,
	// for when the caller switches to scheduling pods against another view of the cluster
	// (such as a narrowed placement) or reverts tentative reservations from a failed evaluation.
	FlushBatch()

	// BatchKeepsHigherRanks reports whether a pod seeding a batch should keep feasible
	// nodes beyond the lowest rank. It returns false when opportunistic batching is
	// unavailable or has backed off after consecutive zero-hit ranked batch flushes
	// (rank_invalidated, pod_incompatible, or pod_nominated within a PodGroup scheduling cycle).
	BatchKeepsHigherRanks() bool

	// RunRawScorePlugins runs only the Score() phase of each active scoring plugin for a single node,
	// without NormalizeScore or weighting and returns pre-NormalizeScore values.
	RunRawScorePlugins(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeInfo fwk.NodeInfo) ([]fwk.PluginScore, *fwk.Status)

	// NormalizeScores runs NormalizeScore() and applies weights for the given nodes, using
	// their RawScores as input. It updates Scores and TotalScore in-place on each NodePluginScores.
	NormalizeScores(ctx context.Context, state fwk.CycleState, pod *v1.Pod, scores []fwk.NodePluginScores) *fwk.Status

	// RunPlacementGeneratePlugins runs the set of configured PlacementGenerate plugins.
	// It returns the combined list of generated Placements.
	RunPlacementGeneratePlugins(ctx context.Context, state fwk.PodGroupCycleState, podGroup fwk.PodGroupInfo, nodes []fwk.NodeInfo) ([]*fwk.Placement, *fwk.Status)

	// RunPreBindPlugins runs the set of configured PreBind plugins. It returns
	// *fwk.Status and its code is set to non-success if any of the plugins returns
	// anything but Success. If the Status code is "Unschedulable", it is
	// considered as a scheduling check failure, otherwise, it is considered as an
	// internal error. In either case the pod is not going to be bound.
	RunPreBindPlugins(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeName string) *fwk.Status

	// RunPreBindPreFlights runs the set of configured PreBindPreFlight functions from PreBind plugins.
	// It returns immediately if any of the plugins returns a non-skip status.
	RunPreBindPreFlights(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeName string) *fwk.Status

	// RunPostBindPlugins runs the set of configured PostBind plugins.
	RunPostBindPlugins(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeName string)

	// RunPermitPlugins runs the set of configured Permit plugins. If any of these
	// plugins returns a status other than "Success" or "Wait", it does not continue
	// running the remaining plugins and returns an error. Otherwise, if any of the
	// plugins returns "Wait", then this function will construct the pluginsWaitTime and return status with "Wait" code.
	// This function itself will NOT create a waiting pod object and the caller should call AddWaitingPod method to do this.
	RunPermitPlugins(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeName string) (pluginsWaitTime map[string]time.Duration, status *fwk.Status)

	// RunPlacementFeasiblePlugins runs the set of configured PlacementFeasible plugins.
	// The only other valid statuses are Wait and Unschedulable.
	// If any plugin returns invalid status, the result will be Error and the remaining plugins won't be invoked.
	// Otherwise, if at least 1 plugin returns Unschedulable, the remaining plugins won't be invoked and the result will be Unschedulable. The placement will remain eligible for preemption.
	// Otherwise, if at least 1 plugin returns Wait, the remaining plugins will be invoked and the result will be Wait.
	RunPlacementFeasiblePlugins(ctx context.Context, placementCycleState fwk.PlacementCycleState, podGroupInfo fwk.PodGroupInfo, placementProgress fwk.PlacementProgress) *fwk.Status

	// AddWaitingPod creates a waiting pod instance and adds it to the framework.
	// It takes the pluginsWaitTime map returned by the RunPermitPlugins.
	// Pod will remain waiting pod for the minimum duration returned by the Permit plugins.
	// This method should only be called when RunPermitPlugins returns a Wait status and WaitOnPermit is expected to execute soon.
	AddWaitingPod(pod *v1.Pod, pluginsWaitTime map[string]time.Duration)

	// WillWaitOnPermit returns whether this pod will wait on permit by checking if the pod is a waiting pod.
	WillWaitOnPermit(ctx context.Context, pod *v1.Pod) bool

	// WaitOnPermit will block, if the pod is a waiting pod, until the waiting pod is rejected or allowed.
	WaitOnPermit(ctx context.Context, pod *v1.Pod) *fwk.Status

	// RunBindPlugins runs the set of configured Bind plugins. A Bind plugin may choose
	// whether or not to handle the given Pod. If a Bind plugin chooses to skip the
	// binding, it should return code=5("skip") status. Otherwise, it should return "Error"
	// or "Success". If none of the plugins handled binding, RunBindPlugins returns
	// code=5("skip") status.
	RunBindPlugins(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeName string) *fwk.Status

	// RunPlacementScorePlugins runs the set of configured placement scoring plugins.
	// It returns a list that stores scores from each plugin and total score for each Placement.
	// It also returns *Status, which is set to non-success if any of the plugins returns
	// a non-success status.
	// Each PlacementCycleState is passed to ScorePlacement for the PodGroupAssignments at the same index.
	RunPlacementScorePlugins(ctx context.Context, state fwk.PodGroupCycleState, podGroupInfo fwk.PodGroupInfo, placements []*fwk.PodGroupAssignments, placementStates []fwk.PlacementCycleState) (ns []fwk.PlacementPluginScores, status *fwk.Status)

	// RunPodGroupPostFilterPlugins runs the set of configured PodGroupPostFilter plugins.
	RunPodGroupPostFilterPlugins(ctx context.Context, state *CycleState, podGroupInfo fwk.PodGroupInfo, pgSchedulingFunc fwk.PodGroupSchedulingFunc) (*fwk.PodGroupPostFilterResult, *fwk.Status)

	// HasFilterPlugins returns true if at least one Filter plugin is defined.
	HasFilterPlugins() bool

	// HasPostFilterPlugins returns true if at least one PostFilter plugin is defined.
	HasPostFilterPlugins() bool

	// HasScorePlugins returns true if at least one Score plugin is defined.
	HasScorePlugins() bool

	// HasPlacementScorePlugins returns true if at least one PlacementScore plugin is defined.
	HasPlacementScorePlugins() bool

	// PodGroupPostFilterPlugins returns registered PodGroupPostFilter plugins.
	PodGroupPostFilterPlugins() []fwk.PodGroupPostFilterPlugin

	// ListPlugins returns a map of extension point name to list of configured Plugins.
	ListPlugins() *config.Plugins

	// PercentageOfNodesToScore returns percentageOfNodesToScore associated to a profile.
	PercentageOfNodesToScore() *int32

	// PercentageOfPlacementsToScore returns percentageOfPlacementsToScore associated to a profile.
	PercentageOfPlacementsToScore() *int32

	// SetPodNominator sets the PodNominator
	SetPodNominator(nominator fwk.PodNominator)
	// SetPodActivator sets the PodActivator
	SetPodActivator(activator fwk.PodActivator)
	// SetAPICacher sets the APICacher
	SetAPICacher(apiCacher fwk.APICacher)

	// Close calls Close method of each plugin.
	Close() error
}

func NewPostFilterResultWithNominatedNode(name string) *fwk.PostFilterResult {
	return &fwk.PostFilterResult{
		NominatingInfo: &fwk.NominatingInfo{
			NominatedNodeName: name,
			NominatingMode:    fwk.ModeOverride,
		},
	}
}

// IsRelevantForPodResize reports whether the plugin runs for a pod with a deferred resize:
// only plugins that implement fwk.RelevancePlugin and return true do.
func IsRelevantForPodResize(pl fwk.Plugin) bool {
	rp, ok := pl.(fwk.RelevancePlugin)
	return ok && rp.IsRelevantForPodResize()
}
