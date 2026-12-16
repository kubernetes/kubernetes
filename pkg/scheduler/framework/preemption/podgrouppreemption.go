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
	"fmt"
	"time"

	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/names"
	"k8s.io/kubernetes/pkg/scheduler/metrics"

	"k8s.io/klog/v2"
	extenderv1 "k8s.io/kube-scheduler/extender/v1"
	fwk "k8s.io/kube-scheduler/framework"
)

// PodGroupEvaluator is a preemption evaluator that knows how to run
// preemption where a preemptor is a pod group across the whole cluster.
type PodGroupEvaluator struct {
	Handle fwk.Handle
}

func NewPodGroupEvaluator(fh fwk.Handle) *PodGroupEvaluator {
	evaluator := &PodGroupEvaluator{
		Handle: fh,
	}
	return evaluator
}

// evaluate determines the victims for preemption, without actuation.
func (ev *PodGroupEvaluator) evaluate(ctx context.Context, preemptorType fwk.EntityKeyType, potentialVictims []fwk.PreemptionVictim, podGroupSchedulingFunc fwk.PodGroupSchedulingFunc) (res *selectVictimsResult, status *fwk.Status) {
	startTime := time.Now()
	defer func() {
		metrics.PreemptionEvaluationDuration.WithLabelValues(metrics.EntityTypeToLabel(preemptorType), status.Code().String(), metrics.OperationInitialPlacement).Observe(metrics.SinceInSeconds(startTime))
	}()

	return ev.selectVictimsOnDomain(ctx, potentialVictims, podGroupSchedulingFunc)
}

// Preempt implements the preemption logic where the preemptor is a pod group.
// in order to make enough room for the pod group to be scheduled.
// It returns PodGroupPreemptorResult which contains the mapping of nominated nodes
// for each pod in the pod group, and a status of the whole preemption process.
// The preemption logic modifies the NodeInfo provided by a Handle
// podGroupSchedulingFunc is a function that will be run to check feasibility of a pod group
// scheduling after modifying the node state.
// It is called only once, after all victims are removed from NodeInfos.
// Then the logic tries to reprieve as many victims as possible with preemptor
// pods assumed in their place.
// The caller is expected to backup the NodeInfo before calling this function
// And rollback the state to the backup after function is finished.
func (ev *PodGroupEvaluator) Preempt(ctx context.Context, pgInfo fwk.PodGroupInfo, podGroupSchedulingFunc fwk.PodGroupSchedulingFunc) (*fwk.PodGroupPostFilterResult, *fwk.Status) {
	preemptionManager := ev.Handle.PreemptionManager()

	if preemptionManager.Executor().IsPodGroupWaitingForVictims(pgInfo) {
		return &fwk.PodGroupPostFilterResult{NominatingInfos: buildCurrentNominatingInfos(pgInfo)}, fwk.NewStatus(fwk.Success, "ongoing preemption on nominated nodes")
	}

	victims, status := preemptionManager.GenerateVictims(ctx, pgInfo)
	if !status.IsSuccess() {
		return nil, status
	}
	// No preemption victims found for incoming preemptor.
	if len(victims) == 0 {
		return nil, fwk.NewStatus(fwk.Unschedulable, "No preemption victims found for incoming preemptor")
	}

	res, status := ev.evaluate(ctx, pgInfo.GetType(), victims, podGroupSchedulingFunc)
	if !status.IsSuccess() {
		return nil, status
	}
	preemptorNodes := sets.New[string]()
	for _, ni := range res.nominatedNodeNames {
		preemptorNodes.Insert(ni.NominatedNodeName)
	}
	candidate := newCandidate(res.victims, "cluster", res.disruptions, preemptorNodes.UnsortedList()...)
	status = preemptionManager.Executor().ActuatePodGroupPreemption(ctx, candidate, pgInfo, names.DefaultPreemption)
	if status.IsSuccess() {
		status = fwk.NewStatus(fwk.Success, fmt.Sprintf("found a placement for podgroup, preempting %d victims", len(res.victims.Pods)))
	}
	return &fwk.PodGroupPostFilterResult{NominatingInfos: res.nominatedNodeNames}, status
}

type selectVictimsResult struct {
	nominatedNodeNames map[types.NamespacedName]*fwk.NominatingInfo
	// disruptions should only be used for metrics.
	disruptions map[fwk.EntityKeyType]int
	victims     *extenderv1.Victims
}

// selectVictimsOnDomain selects a set of victims that can be removed
// in order to make enough room for the preemptor to be scheduled.
// It prioritizes victims that are not protected by a PDB.
func (ev *PodGroupEvaluator) selectVictimsOnDomain(
	ctx context.Context,
	potentialVictims []fwk.PreemptionVictim,
	podGroupSchedulingFunc fwk.PodGroupSchedulingFunc) (*selectVictimsResult, *fwk.Status) {
	logger := klog.FromContext(ctx)

	mutableLister := ev.Handle.MutableSnapshotSharedLister()

	// removePods removes all victims from the snapshot.
	// This is called before the podGroupSchedulingFunc so it does not have
	// to update any cycle states as podGroupSchedulingFunc creates empty CycleStates
	// and fills them by running PreFilter plugins for preemptor pods.
	removePods := func(v fwk.PreemptionVictim) error {
		for _, pi := range v.Pods() {
			if err := mutableLister.RemovePod(logger, pi.GetPod(), pi.GetPod().Spec.NodeName); err != nil {
				return err
			}
		}
		return nil
	}

	for _, victim := range potentialVictims {
		if err := removePods(victim); err != nil {
			return nil, fwk.AsStatus(err)
		}
	}

	innerState := ev.Handle.NewPodGroupCycleState()
	NewPodGroupPreemptionState(potentialVictims).WriteToPodGroupCycleState(innerState)
	// If the scheduling failed after removing all potential victims, return the status.
	podGroupAssignments, status := podGroupSchedulingFunc(ctx, innerState)
	// ProposedAssignments retains per-pod CycleStates that reference innerState during reprieveVictim,
	// so delete PodGroupPreemptionStateKey once the inner scheduling pass completes.
	innerState.Delete(PodGroupPreemptionStateKey)
	if !status.IsSuccess() {
		return nil, status
	}

	validAssignment := make([]fwk.ProposedAssignment, 0, len(podGroupAssignments.ProposedAssignments))

	// Prepare podInfos for each of the assigned preemptor pods
	for _, assignment := range podGroupAssignments.ProposedAssignments {
		if assignment.GetNodeName() != "" {
			validAssignment = append(validAssignment, assignment)
		}
	}

	reprieveFilter := ev.Handle.PreemptionManager().NewReprieveFilter(ctx, potentialVictims)
	if reprieveFilter == nil {
		return nil, fwk.NewStatus(fwk.Error, "got nil reprieve filter")
	}
	// Try to reprieve as many victims as possible. Each victim is reprieved as a single unit if the
	// reprieveFilter allows it and the proposed assignments of the preemptor pods stay feasible with it.
	// Preemptor pods are evaluated in the same order as in the scheduling cycle, using the CycleStates
	// it computed on the cluster without victims. The CycleState of the Nth preemptor pod was created with:
	// - all previous preemptor pods assumed and reserved
	// - no knowledge of upcoming preemptor pods
	reprieved, err := reprieveVictimsFunc(ev, ctx, potentialVictims, validAssignment, reprieveFilter)
	if err != nil {
		return nil, fwk.AsStatus(err)
	}
	disruptions := make(map[fwk.EntityKeyType]int)
	var podsToPreempt []*v1.Pod
	for _, v := range reprieved.victimsToPreempt {
		disruptions[v.Type()]++
		for _, pi := range v.Pods() {
			podsToPreempt = append(podsToPreempt, pi.GetPod())
		}
	}

	v := &extenderv1.Victims{
		Pods:             podsToPreempt,
		NumPDBViolations: int64(reprieved.numViolatingVictims),
	}
	n := make(map[types.NamespacedName]*fwk.NominatingInfo)
	for _, p := range validAssignment {
		pod := p.GetPod()
		podKey := types.NamespacedName{Namespace: pod.Namespace, Name: pod.Name}
		n[podKey] = &fwk.NominatingInfo{
			NominatingMode:    fwk.ModeOverride,
			NominatedNodeName: p.GetNodeName(),
		}
	}

	return &selectVictimsResult{
		nominatedNodeNames: n,
		victims:            v,
		disruptions:        disruptions,
	}, nil
}

// buildCurrentNominatingInfos builds a map of nominating infos based on
// currently set NNN for the preemptor pods
func buildCurrentNominatingInfos(preemptor fwk.PodGroupInfo) map[types.NamespacedName]*fwk.NominatingInfo {
	n := make(map[types.NamespacedName]*fwk.NominatingInfo)
	for _, pod := range preemptor.GetAllUnscheduledPods() {
		podKey := types.NamespacedName{Namespace: pod.Namespace, Name: pod.Name}
		n[podKey] = &fwk.NominatingInfo{
			NominatingMode:    fwk.ModeOverride,
			NominatedNodeName: pod.Status.NominatedNodeName,
		}
	}
	return n
}
