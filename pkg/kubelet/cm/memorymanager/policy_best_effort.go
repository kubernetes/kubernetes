/*
Copyright 2024 The Kubernetes Authors.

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

package memorymanager

import (
	"context"

	cadvisorapi "github.com/google/cadvisor/lib/model"

	v1 "k8s.io/api/core/v1"

	"k8s.io/klog/v2"
	"k8s.io/kubernetes/pkg/kubelet/cm/memorymanager/state"
	"k8s.io/kubernetes/pkg/kubelet/cm/topologymanager"
	"k8s.io/kubernetes/pkg/kubelet/lifecycle"
)

// On Windows we want to use the same logic as the StaticPolicy to compute the memory topology hints
// but unlike linux based systems, on Windows systems numa nodes cannot be directly assigned or guaranteed via Windows APIs
// (windows scheduler will use the numa node that is closest to the cpu assigned therefor respecting the numa node assignment as a best effort). Because of this we don't want to have users specify "StaticPolicy" for the memory manager
// policy via kubelet configuration. Instead we want to use the "BestEffort" policy which will use the same logic as the StaticPolicy
// and doing so will reduce code duplication.
const policyTypeBestEffort policyType = "BestEffort"

// bestEffortPolicy is implementation of the policy interface for the BestEffort policy
type bestEffortPolicy struct {
	static *staticPolicy
	// affinity is the same Store used by the static policy, but typed as an
	// AuthoritativeStore so the policy can ask whether a container's hint is
	// authoritative (Windows: the container follows the CPU manager's NUMA
	// decision) and therefore must not be extended to additional NUMA nodes.
	affinity topologymanager.AuthoritativeStore
}

var _ Policy = &bestEffortPolicy{}

func NewPolicyBestEffort(logger klog.Logger, machineInfo *cadvisorapi.MachineInfo, reserved systemReservedMemory, affinity topologymanager.AuthoritativeStore) (Policy, error) {
	p, err := NewPolicyStatic(logger, machineInfo, reserved, affinity, StaticPolicyOptions{})

	if err != nil {
		return nil, err
	}

	return &bestEffortPolicy{
		static:   p.(*staticPolicy),
		affinity: affinity,
	}, nil
}

func (p *bestEffortPolicy) Name() string {
	return string(policyTypeBestEffort)
}

func (p *bestEffortPolicy) Start(logger klog.Logger, s state.State) error {
	return p.static.Start(logger, s)
}

func (p *bestEffortPolicy) Allocate(ctx context.Context, s state.State, pod *v1.Pod, container *v1.Container, operation lifecycle.Operation) (rerr error) {
	// On Windows the container follows the CPU manager's NUMA decision when its
	// affinity hint is authoritative (it owns exclusive CPUs). In that case the
	// static policy must not extend the hint to additional NUMA nodes (memory
	// placement follows CPU affinity), so signal that through skipExtend before
	// delegating. Otherwise the static policy extends the hint as usual.
	p.static.skipExtend = p.affinity.IsHintAuthoritative(string(pod.UID), container.Name)
	return p.static.Allocate(ctx, s, pod, container, operation)
}

func (p *bestEffortPolicy) RemoveContainer(logger klog.Logger, s state.State, podUID string, containerName string) {
	p.static.RemoveContainer(logger, s, podUID, containerName)
}

func (p *bestEffortPolicy) GetPodTopologyHints(_ klog.Logger, _ state.State, _ *v1.Pod, _ lifecycle.Operation) map[string][]topologymanager.TopologyHint {
	// Pod-level resources are not supported on Windows.
	return nil
}

func (p *bestEffortPolicy) GetTopologyHints(logger klog.Logger, s state.State, pod *v1.Pod, container *v1.Container, operation lifecycle.Operation) map[string][]topologymanager.TopologyHint {
	return p.static.GetTopologyHints(logger, s, pod, container, operation)
}

func (p *bestEffortPolicy) GetAllocatableMemory(s state.State) []state.Block {
	return p.static.GetAllocatableMemory(s)
}

func (p *bestEffortPolicy) AllocatePod(_ klog.Logger, _ state.State, _ *v1.Pod, _ lifecycle.Operation) error {
	// Pod-level resources are not supported on Windows.
	return nil
}

// CanAllocateExclusively reports whether the policy supports exclusive memory assignment.
func (p *bestEffortPolicy) CanAllocateExclusively() bool {
	return false
}
