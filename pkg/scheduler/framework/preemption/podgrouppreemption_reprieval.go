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

package preemption

import (
	"context"
	"errors"
	"slices"
	"strings"

	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/klog/v2"
	fwk "k8s.io/kube-scheduler/framework"
	"k8s.io/kubernetes/pkg/features"
	"k8s.io/kubernetes/pkg/scheduler/framework"
)

// reprieveResult is the outcome of reprieving the potential victims of a pod group preemption.
type reprieveResult struct {
	// victimsToPreempt are the victims that could not be reprieved, from the most to the least important one.
	victimsToPreempt []fwk.PreemptionVictim
	// numViolatingVictims is the total number of PDB violations of victimsToPreempt.
	numViolatingVictims int
	// stats describe the work done by the reprieval. They are only used for logging and tests.
	stats reprieveStats
}

// reprieveStats count how victims were reprieved or rejected.
type reprieveStats struct {
	// globalAssignments and topologyAssignments are the numbers of proposed assignments with ScopeGlobal
	// and ScopeTopology.
	globalAssignments   int
	topologyAssignments int
	// skipped is the number of victims reprieved without running any plugin because no
	// proposed assignment of a preemptor pod could be affected by them.
	skipped int
	// probeRejected is the number of victims rejected by the read-only node-local probe.
	probeRejected int
	// evaluated is the number of victims for which the PreFilterExtensions, Filter and Reserve pipeline ran.
	evaluated int
	// evaluatedAssignments is the total number of proposed assignments the pipeline ran for.
	evaluatedAssignments int
	// widenedVictims is the number of victims whose required anti-affinity selected proposed assignments.
	widenedVictims int
}

// reprieveVictimsFunc reprieves victims in selectVictimsOnDomain.
// Tests replace it with a reference implementation that evaluates every proposed assignment for every victim.
var reprieveVictimsFunc = (*PodGroupEvaluator).reprieveVictims

// reprieveVictims tries to reprieve each potential victim, from the most to the least important one,
// keeping it if all proposed assignments of the preemptor pods remain feasible with it.
//
// Evaluating every assignment for every victim costs O(victims * assignments) plugin runs, while most victims
// can affect only a few assignments. Using the SchedulingScope that the framework computed for every preemptor
// pod in PreFilter, it re-evaluates only the assignments a victim can affect:
//
//  1. the assignments on nodes that host pods of the victim,
//  2. the ScopeTopology assignments that share a topology domain with a node hosting pods of the victim,
//  3. the ScopeGlobal assignments,
//  4. the assignments in the topology domains of the required anti-affinity terms of the victim's pods.
//     Preemptor pods computed their scopes in PreFilter with all victims removed, so their scopes can't include
//     a victim whose anti-affinity matches them,
//  5. and the earlier assignments on the nodes of the above ones, so that their NodeInfos are exact.
//
// The selected assignments run the full PreFilterExtensions, Filter, assume and Reserve pipeline in scheduling
// order, exactly as when evaluating all of them, and the victim is kept only if all of them pass. Skipping the
// remaining assignments doesn't change any outcome:
//   - The Filter result of an assignment that the victim can't affect is the same with and without the victim.
//     With the victims reprieved so far it is feasible: each reprieval re-evaluated the assignments that the
//     reprieved victim could affect, and the other ones are, by induction, as feasible as in the scheduling cycle
//     that proposed them.
//   - The CycleState of a skipped assignment misses PreFilterExtensions updates for the victim's pods. They only
//     concern topology domains that don't contain the node of the assignment, which its Filter never reads, also
//     when a later victim selects it.
//   - The snapshot misses the pods of a victim on nodes without selected assignments. A scope only allows plugins
//     to observe pods outside of the evaluated node through their CycleState, and PodGroupPostFilter restores the
//     snapshot after preemption.
//
// When the selection includes assignments that are not node-local, PreFilterExtensions run for every selected
// assignment and every pod of the victim. Before that, the node-local probe Filter plugins run for the assignments
// on the nodes hosting the victim's pods, on the same NodeInfos the pipeline would use. These plugins have no
// PreFilterExtensions and no Reserve, so their result can't differ in the pipeline, and a probe failure rejects
// the victim without running other plugins.
func (ev *PodGroupEvaluator) reprieveVictims(ctx context.Context, potentialVictims []fwk.PreemptionVictim, assignments []fwk.ProposedAssignment, reprieveFilter fwk.ReprieveFilter) (*reprieveResult, error) {
	logger := klog.FromContext(ctx)
	snapshot := ev.Handle.MutableSnapshotSharedLister()
	index, err := newReprieveScopeIndex(snapshot.NodeInfos(), assignments)
	if err != nil {
		return nil, err
	}
	r := &victimReprieval{
		ctx:            ctx,
		logger:         logger,
		handle:         ev.Handle,
		snapshot:       snapshot,
		reprieveFilter: reprieveFilter,
		index:          index,
		stats: reprieveStats{
			globalAssignments:   len(index.global),
			topologyAssignments: index.topologyAssignments,
		},
	}
	result := &reprieveResult{}
	// The victims are ordered from the least to the most important one, so iterate in reverse to reprieve
	// the most important victims first.
	for _, v := range slices.Backward(potentialVictims) {
		fits, err := r.reprieve(v)
		if err != nil {
			return nil, err
		}
		if !fits {
			result.victimsToPreempt = append(result.victimsToPreempt, v)
			result.numViolatingVictims += v.NumPDBViolations()
		}
	}
	result.stats = r.stats
	if loggerV := logger.V(5); loggerV.Enabled() {
		loggerV.Info("Reprieved preemption victims", "victims", len(potentialVictims), "preempted", len(result.victimsToPreempt),
			"assignments", len(assignments), "globalAssignments", r.stats.globalAssignments, "topologyAssignments", r.stats.topologyAssignments,
			"skippedVictims", r.stats.skipped, "probeRejectedVictims", r.stats.probeRejected, "evaluatedVictims", r.stats.evaluated,
			"evaluatedAssignments", r.stats.evaluatedAssignments, "widenedVictims", r.stats.widenedVictims)
	}
	return result, nil
}

// victimReprieval reprieves victims one by one, evaluating only the proposed assignments that they can affect.
type victimReprieval struct {
	ctx            context.Context
	logger         klog.Logger
	handle         fwk.Handle
	snapshot       fwk.MutableSnapshotSharedLister
	reprieveFilter fwk.ReprieveFilter
	index          *reprieveScopeIndex
	stats          reprieveStats
}

// reprieve returns true if the victim can be kept because every proposed assignment it can affect stays feasible.
// On success, the victim's pods that can affect the proposed assignments stay in the snapshot and in their
// CycleStates. On failure, the snapshot and CycleStates are restored.
func (r *victimReprieval) reprieve(v fwk.PreemptionVictim) (fits bool, err error) {
	ok, err := r.reprieveFilter.ShouldAttemptReprieval(r.ctx, v)
	if err != nil || !ok {
		return false, err
	}
	widened, err := r.index.selectAssignments(v)
	if err != nil {
		return false, err
	}
	if widened {
		r.stats.widenedVictims++
	}
	selected := r.index.selected
	if len(selected) == 0 {
		r.stats.skipped++
		return true, r.reprieveFilter.OnVictimReprieved(r.ctx, v)
	}

	// When all selected assignments are node-local, only the victim's pods on their nodes can affect them.
	allPods := widened || !r.index.allNodeLocal(selected)
	probed := false
	if allPods && len(r.index.overlapNodes) > 0 {
		if err := r.updateOverlapPods(v, r.snapshot.AddPod); err != nil {
			return false, err
		}
		ok, err := r.probe()
		if err != nil {
			return false, err
		}
		if !ok {
			r.stats.probeRejected++
			r.logRejected(v)
			return false, r.updateOverlapPods(v, func(pi fwk.PodInfo, nodeName string) error {
				return r.snapshot.RemovePod(r.logger, pi.GetPod(), nodeName)
			})
		}
		probed = true
	}
	r.stats.evaluated++
	r.stats.evaluatedAssignments += len(selected)

	for _, pi := range v.Pods() {
		nodeName := pi.GetPod().Spec.NodeName
		onOverlapNode := r.index.isOverlapNode(nodeName)
		if !allPods && !onOverlapNode {
			continue
		}
		nodeInfo, err := r.snapshot.NodeInfos().Get(nodeName)
		if err != nil {
			return false, err
		}
		// The probe already added the pods on overlap nodes, and AddPod updates nodeInfo in place.
		if !probed || !onOverlapNode {
			if err := r.snapshot.AddPod(pi, nodeName); err != nil {
				return false, err
			}
		}
		for _, i := range selected {
			assignment := r.index.assignments[i]
			if status := r.handle.RunPreFilterExtensionAddPod(r.ctx, assignment.GetCycleState(), assignment.GetPod(), pi, nodeInfo); !status.IsSuccess() {
				return false, status.AsError()
			}
		}
	}

	var cleanupFns []func() error
	defer func() {
		for i := len(cleanupFns) - 1; i >= 0; i-- {
			if cleanupErr := cleanupFns[i](); cleanupErr != nil {
				err = errors.Join(err, cleanupErr)
			}
		}
	}()
	for _, i := range selected {
		assignment := r.index.assignments[i]
		nodeName := assignment.GetNodeName()
		nodeInfo, err := r.snapshot.NodeInfos().Get(nodeName)
		if err != nil {
			return false, err
		}
		if status := r.handle.RunFilterPluginsWithNominatedPods(r.ctx, assignment.GetCycleState(), assignment.GetPod(), nodeInfo); !status.IsSuccess() {
			if err := r.removeVictimPods(v, allPods, selected); err != nil {
				return false, err
			}
			r.logRejected(v)
			return false, nil
		}
		// Assume the preemptor pod and reserve its resources, as in the scheduling cycle. The CycleStates of
		// later preemptor pods already account for it.
		podInfo, err := assumedPreemptorPodInfo(assignment)
		if err != nil {
			return false, err
		}
		if err := r.snapshot.AddPod(podInfo, nodeName); err != nil {
			return false, err
		}
		r.handle.RunReservePluginsReserve(r.ctx, assignment.GetCycleState(), assignment.GetPod(), nodeName)
		cleanupFns = append(cleanupFns, func() error {
			r.handle.RunReservePluginsUnreserve(r.ctx, assignment.GetCycleState(), assignment.GetPod(), nodeName)
			return r.snapshot.RemovePod(r.logger, assignment.GetPod(), nodeName)
		})
	}
	if err := r.reprieveFilter.OnVictimReprieved(r.ctx, v); err != nil {
		return false, err
	}
	return true, nil
}

// updateOverlapPods calls update for the victim's pods on nodes with proposed assignments.
func (r *victimReprieval) updateOverlapPods(v fwk.PreemptionVictim, update func(pi fwk.PodInfo, nodeName string) error) error {
	for _, pi := range v.Pods() {
		if nodeName := pi.GetPod().Spec.NodeName; r.index.isOverlapNode(nodeName) {
			if err := update(pi, nodeName); err != nil {
				return err
			}
		}
	}
	return nil
}

// removeVictimPods reverts adding the victim's pods to the snapshot and to the CycleStates of the selected assignments.
func (r *victimReprieval) removeVictimPods(v fwk.PreemptionVictim, allPods bool, selected []int) error {
	for _, pi := range v.Pods() {
		nodeName := pi.GetPod().Spec.NodeName
		if !allPods && !r.index.isOverlapNode(nodeName) {
			continue
		}
		nodeInfo, err := r.snapshot.NodeInfos().Get(nodeName)
		if err != nil {
			return err
		}
		if err := r.snapshot.RemovePod(r.logger, pi.GetPod(), nodeName); err != nil {
			return err
		}
		for _, i := range selected {
			assignment := r.index.assignments[i]
			if status := r.handle.RunPreFilterExtensionRemovePod(r.ctx, assignment.GetCycleState(), assignment.GetPod(), pi, nodeInfo); !status.IsSuccess() {
				return status.AsError()
			}
		}
	}
	return nil
}

// probe runs the node-local probe Filter plugins for the proposed assignments on the nodes hosting the victim's
// pods, which must already be in the snapshot. Earlier preemptor pods on the same node are assumed as in the full
// pipeline, so if the probe fails, the full pipeline fails too.
func (r *victimReprieval) probe() (bool, error) {
	for _, id := range r.index.overlapNodes {
		ok, err := r.probeNode(r.index.nodeNames[id], r.index.assignmentsOnNode[id])
		if err != nil || !ok {
			return false, err
		}
	}
	return true, nil
}

func (r *victimReprieval) probeNode(nodeName string, onNode []int) (ok bool, err error) {
	nodeInfo, err := r.snapshot.NodeInfos().Get(nodeName)
	if err != nil {
		return false, err
	}
	assumed := 0
	defer func() {
		for _, i := range onNode[:assumed] {
			if removeErr := r.snapshot.RemovePod(r.logger, r.index.assignments[i].GetPod(), nodeName); removeErr != nil {
				err = errors.Join(err, removeErr)
			}
		}
	}()
	for k, i := range onNode {
		assignment := r.index.assignments[i]
		if status := r.handle.RunNodeLocalProbeFilterPlugins(r.ctx, assignment.GetCycleState(), assignment.GetPod(), nodeInfo); !status.IsSuccess() {
			return false, nil
		}
		if k == len(onNode)-1 {
			break
		}
		podInfo, err := assumedPreemptorPodInfo(assignment)
		if err != nil {
			return false, err
		}
		if err := r.snapshot.AddPod(podInfo, nodeName); err != nil {
			return false, err
		}
		assumed++
	}
	return true, nil
}

func (r *victimReprieval) logRejected(v fwk.PreemptionVictim) {
	if l := r.logger.V(6); l.Enabled() {
		l.Info("Pods are potential preemption victims", "pods", toPodNames(v.Pods()))
	}
}

func toPodNames(pods []fwk.PodInfo) string {
	names := make([]string, len(pods))
	for i, p := range pods {
		names[i] = p.GetPod().Namespace + "/" + p.GetPod().Name
	}
	return strings.Join(names, ",")
}

// assumedPreemptorPodInfo returns the PodInfo to add to the snapshot when assuming the preemptor pod of a
// proposed assignment, so that NodeInfo accounts for the pod as in the scheduling cycle.
func assumedPreemptorPodInfo(assignment fwk.ProposedAssignment) (fwk.PodInfo, error) {
	if utilfeature.DefaultFeatureGate.Enabled(features.DRANodeAllocatableResources) {
		// The pod's extra node allocatable resources for the node are only in the cycle state.
		if extraResources := framework.GetExtraNodeAllocatableResources(assignment.GetCycleState(), assignment.GetNodeName()); len(extraResources) > 0 {
			assumedPod := assignment.GetPod().DeepCopy()
			// As for the assumed pod, so NodeInfo counts the entries, which it ignores on unbound pods.
			assumedPod.Spec.NodeName = assignment.GetNodeName()
			assumedPod.Status.ExtraNodeAllocatableResources = extraResources
			return framework.NewPodInfo(assumedPod)
		}
	}
	return assignment.GetPodInfo(), nil
}

// reprieveScopeIndex indexes the proposed assignments of preemptor pods by what can affect them according
// to their SchedulingScope, and selects the assignments that a victim can affect.
type reprieveScopeIndex struct {
	nodeInfos fwk.NodeInfoLister
	// assignments are the proposed assignments in scheduling order.
	assignments []fwk.ProposedAssignment
	// scopes[i] is the SchedulingScope of assignments[i].
	scopes []fwk.SchedulingScope
	// nodeIDs[i] is the index in nodeNames of the node of assignments[i].
	nodeIDs []int
	// nodeNames are the distinct nodes of the assignments.
	nodeNames []string
	// nodeIDByName maps the names in nodeNames to their indexes.
	nodeIDByName map[string]int
	// assignmentsOnNode[id] are the indexes of the assignments on nodeNames[id], in scheduling order.
	assignmentsOnNode [][]int
	// global are the indexes of the ScopeGlobal assignments.
	global []int
	// topologyAssignments is the number of ScopeTopology assignments.
	topologyAssignments int
	// topology maps a topology key and a label value to the indexes of the ScopeTopology assignments
	// whose topology keys include the key and whose node has the label value for the key.
	topology map[string]map[string][]int
	// byLabel maps a label key and value to the indexes of all assignments whose node has the label.
	// It is built lazily for the topology keys of the victims' required anti-affinity terms.
	byLabel map[string]map[string][]int

	// The selection for the current victim. Epoch-based marks make the cost of selecting proportional
	// to the number of selected assignments instead of to the number of all assignments.
	epoch         uint32
	selectedMark  []uint32
	overlapMark   []uint32
	closureMark   []uint32
	closureMaxIdx []int
	// selected are the indexes of the selected assignments, in scheduling order.
	selected []int
	// overlapNodes are the ids of the nodes with assignments that host pods of the current victim.
	overlapNodes []int
	closureNodes []int
}

func newReprieveScopeIndex(nodeInfos fwk.NodeInfoLister, assignments []fwk.ProposedAssignment) (*reprieveScopeIndex, error) {
	index := &reprieveScopeIndex{
		nodeInfos:    nodeInfos,
		assignments:  assignments,
		scopes:       make([]fwk.SchedulingScope, len(assignments)),
		nodeIDs:      make([]int, len(assignments)),
		nodeIDByName: make(map[string]int, len(assignments)),
		selectedMark: make([]uint32, len(assignments)),
	}
	for i, assignment := range assignments {
		nodeName := assignment.GetNodeName()
		id, ok := index.nodeIDByName[nodeName]
		if !ok {
			id = len(index.nodeNames)
			index.nodeIDByName[nodeName] = id
			index.nodeNames = append(index.nodeNames, nodeName)
			index.assignmentsOnNode = append(index.assignmentsOnNode, nil)
		}
		index.nodeIDs[i] = id
		index.assignmentsOnNode[id] = append(index.assignmentsOnNode[id], i)

		scope := assignment.GetCycleState().GetSchedulingScope()
		index.scopes[i] = scope
		switch {
		case scope.IsGlobal():
			index.global = append(index.global, i)
		case scope.Kind == fwk.ScopeTopology:
			index.topologyAssignments++
			labels, err := index.nodeLabels(nodeName)
			if err != nil {
				return nil, err
			}
			for key := range scope.TopologyKeys {
				value, ok := labels[key]
				if !ok {
					// Only pods on the node itself can affect the assignment through this key.
					continue
				}
				if index.topology == nil {
					index.topology = make(map[string]map[string][]int)
				}
				values := index.topology[key]
				if values == nil {
					values = make(map[string][]int)
					index.topology[key] = values
				}
				values[value] = append(values[value], i)
			}
		}
	}
	index.overlapMark = make([]uint32, len(index.nodeNames))
	index.closureMark = make([]uint32, len(index.nodeNames))
	index.closureMaxIdx = make([]int, len(index.nodeNames))
	return index, nil
}

func (index *reprieveScopeIndex) nodeLabels(nodeName string) (map[string]string, error) {
	nodeInfo, err := index.nodeInfos.Get(nodeName)
	if err != nil {
		return nil, err
	}
	return nodeInfo.Node().Labels, nil
}

// assignmentsWithLabel returns the indexes of the assignments whose node has the label key=value.
func (index *reprieveScopeIndex) assignmentsWithLabel(key, value string) ([]int, error) {
	values, ok := index.byLabel[key]
	if !ok {
		values = make(map[string][]int)
		for id, nodeName := range index.nodeNames {
			labels, err := index.nodeLabels(nodeName)
			if err != nil {
				return nil, err
			}
			if v, ok := labels[key]; ok {
				values[v] = append(values[v], index.assignmentsOnNode[id]...)
			}
		}
		if index.byLabel == nil {
			index.byLabel = make(map[string]map[string][]int)
		}
		index.byLabel[key] = values
	}
	return values[value], nil
}

// selectAssignments selects the assignments that the victim can affect into index.selected, and the nodes with
// assignments that host the victim's pods into index.overlapNodes. It returns true if the required anti-affinity
// of the victim's pods selected any assignment, in which case pods of the victim on other nodes can affect them.
func (index *reprieveScopeIndex) selectAssignments(v fwk.PreemptionVictim) (widened bool, err error) {
	index.epoch++
	if index.epoch == 0 {
		clear(index.selectedMark)
		clear(index.overlapMark)
		clear(index.closureMark)
		index.epoch = 1
	}
	index.selected = index.selected[:0]
	index.overlapNodes = index.overlapNodes[:0]
	index.closureNodes = index.closureNodes[:0]

	for _, pi := range v.Pods() {
		nodeName := pi.GetPod().Spec.NodeName
		if id, ok := index.nodeIDByName[nodeName]; ok && index.overlapMark[id] != index.epoch {
			index.overlapMark[id] = index.epoch
			index.overlapNodes = append(index.overlapNodes, id)
			index.selectAll(index.assignmentsOnNode[id])
		}
		antiAffinityTerms := pi.GetRequiredAntiAffinityTerms()
		if len(index.topology) == 0 && len(antiAffinityTerms) == 0 {
			continue
		}
		labels, err := index.nodeLabels(nodeName)
		if err != nil {
			return false, err
		}
		for key, values := range index.topology {
			if value, ok := labels[key]; ok {
				index.selectAll(values[value])
			}
		}
		for _, term := range antiAffinityTerms {
			value, ok := labels[term.TopologyKey]
			if !ok {
				continue
			}
			inDomain, err := index.assignmentsWithLabel(term.TopologyKey, value)
			if err != nil {
				return false, err
			}
			if len(inDomain) > 0 {
				widened = true
				index.selectAll(inDomain)
			}
		}
	}
	index.selectAll(index.global)

	// Evaluating an assignment requires the earlier assignments on its node to be assumed.
	affected := len(index.selected)
	for _, i := range index.selected[:affected] {
		id := index.nodeIDs[i]
		if index.closureMark[id] != index.epoch {
			index.closureMark[id] = index.epoch
			index.closureMaxIdx[id] = i
			index.closureNodes = append(index.closureNodes, id)
		} else if i > index.closureMaxIdx[id] {
			index.closureMaxIdx[id] = i
		}
	}
	for _, id := range index.closureNodes {
		for _, i := range index.assignmentsOnNode[id] {
			if i > index.closureMaxIdx[id] {
				break
			}
			index.selectOne(i)
		}
	}
	slices.Sort(index.selected)
	return widened, nil
}

func (index *reprieveScopeIndex) selectAll(indexes []int) {
	for _, i := range indexes {
		index.selectOne(i)
	}
}

func (index *reprieveScopeIndex) selectOne(i int) {
	if index.selectedMark[i] != index.epoch {
		index.selectedMark[i] = index.epoch
		index.selected = append(index.selected, i)
	}
}

// isOverlapNode returns true if the node has proposed assignments and hosts pods of the current victim.
func (index *reprieveScopeIndex) isOverlapNode(nodeName string) bool {
	id, ok := index.nodeIDByName[nodeName]
	return ok && index.overlapMark[id] == index.epoch
}

func (index *reprieveScopeIndex) allNodeLocal(indexes []int) bool {
	for _, i := range indexes {
		if !index.scopes[i].IsNodeLocal() {
			return false
		}
	}
	return true
}
