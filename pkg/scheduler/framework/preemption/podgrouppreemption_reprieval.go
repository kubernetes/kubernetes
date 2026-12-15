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
}

// reprieveVictims tries to reprieve each potential victim, from the most to the least important one,
// keeping it if all proposed assignments of the preemptor pods remain feasible with it.
func (ev *PodGroupEvaluator) reprieveVictims(ctx context.Context, potentialVictims []fwk.PreemptionVictim, assignments []fwk.ProposedAssignment, reprieveFilter fwk.ReprieveFilter) (*reprieveResult, error) {
	logger := klog.FromContext(ctx)
	snapshot := ev.Handle.MutableSnapshotSharedLister()
	r := &victimReprieval{
		ctx:            ctx,
		logger:         logger,
		handle:         ev.Handle,
		snapshot:       snapshot,
		reprieveFilter: reprieveFilter,
		assignments:    assignments,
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
	return result, nil
}

// victimReprieval reprieves victims one by one.
type victimReprieval struct {
	ctx            context.Context
	logger         klog.Logger
	handle         fwk.Handle
	snapshot       fwk.MutableSnapshotSharedLister
	reprieveFilter fwk.ReprieveFilter
	// assignments are the proposed assignments of the preemptor pods, in scheduling order.
	assignments []fwk.ProposedAssignment
}

// reprieve returns true if the victim can be kept because every proposed assignment stays feasible.
// On success, the victim's pods stay in the snapshot and in the CycleStates of the proposed assignments.
// On failure, the snapshot and CycleStates are restored.
func (r *victimReprieval) reprieve(v fwk.PreemptionVictim) (fits bool, err error) {
	ok, err := r.reprieveFilter.ShouldAttemptReprieval(r.ctx, v)
	if err != nil || !ok {
		return false, err
	}

	for _, pi := range v.Pods() {
		nodeName := pi.GetPod().Spec.NodeName
		nodeInfo, err := r.snapshot.NodeInfos().Get(nodeName)
		if err != nil {
			return false, err
		}
		// AddPod updates nodeInfo in place.
		if err := r.snapshot.AddPod(pi, nodeName); err != nil {
			return false, err
		}
		for _, assignment := range r.assignments {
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
	for _, assignment := range r.assignments {
		nodeName := assignment.GetNodeName()
		nodeInfo, err := r.snapshot.NodeInfos().Get(nodeName)
		if err != nil {
			return false, err
		}
		if status := r.handle.RunFilterPluginsWithNominatedPods(r.ctx, assignment.GetCycleState(), assignment.GetPod(), nodeInfo); !status.IsSuccess() {
			if err := r.removeVictimPods(v); err != nil {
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

// removeVictimPods reverts adding the victim's pods to the snapshot and to the CycleStates of the proposed assignments.
func (r *victimReprieval) removeVictimPods(v fwk.PreemptionVictim) error {
	for _, pi := range v.Pods() {
		nodeName := pi.GetPod().Spec.NodeName
		nodeInfo, err := r.snapshot.NodeInfos().Get(nodeName)
		if err != nil {
			return err
		}
		if err := r.snapshot.RemovePod(r.logger, pi.GetPod(), nodeName); err != nil {
			return err
		}
		for _, assignment := range r.assignments {
			if status := r.handle.RunPreFilterExtensionRemovePod(r.ctx, assignment.GetCycleState(), assignment.GetPod(), pi, nodeInfo); !status.IsSuccess() {
				return status.AsError()
			}
		}
	}
	return nil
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
