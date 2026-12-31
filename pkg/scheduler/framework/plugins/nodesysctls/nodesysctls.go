/*
Copyright 2026 The Kubernetes Authors.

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

// Package nodesysctls implements a scheduler filter that matches the sysctls
// requested by a pod against the allowlist reported by each node.
package nodesysctls

import (
	"context"
	"fmt"
	"reflect"
	"slices"

	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/klog/v2"
	fwk "k8s.io/kube-scheduler/framework"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/feature"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/names"
	"k8s.io/kubernetes/pkg/scheduler/util"
	sysctlutil "k8s.io/kubernetes/pkg/util/sysctl"
)

const (
	// Name is the name of the plugin used in the plugin registry and configurations.
	Name = names.NodeSysctls
	// preFilterStateKey is the key in CycleState used to store the pod's sysctls.
	preFilterStateKey fwk.StateKey = "PreFilter" + Name
	// errReasonUnsatisfiedSysctls is the status reason given when a node's
	// allowlist does not permit the pod's sysctls.
	errReasonUnsatisfiedSysctls = "node(s) don't allow the requested sysctls"
)

// preFilterState is computed at PreFilter and used at Filter.
type preFilterState struct {
	sysctls     []string
	hostNetwork bool
	hostIPC     bool
	hostUsers   bool
}

// Clone implements StateData.
func (s *preFilterState) Clone() fwk.StateData {
	return s
}

// NodeSysctls is a filter plugin that checks whether a node allows the sysctls
// requested by a pod.
type NodeSysctls struct {
	enabled bool
}

var _ fwk.PreFilterPlugin = &NodeSysctls{}
var _ fwk.FilterPlugin = &NodeSysctls{}
var _ fwk.EnqueueExtensions = &NodeSysctls{}

// Name returns the name of the plugin.
func (pl *NodeSysctls) Name() string {
	return Name
}

// New initializes a new plugin and returns it.
func New(_ context.Context, _ runtime.Object, _ fwk.Handle, fts feature.Features) (fwk.Plugin, error) {
	return &NodeSysctls{enabled: fts.EnableNodeSysctlAllowlist}, nil
}

// PreFilter records the sysctls requested by the pod.
func (pl *NodeSysctls) PreFilter(_ context.Context, cycleState fwk.CycleState, pod *v1.Pod, _ []fwk.NodeInfo) (*fwk.PreFilterResult, *fwk.Status) {
	if !pl.enabled {
		return nil, fwk.NewStatus(fwk.Skip)
	}
	if pod.Spec.SecurityContext == nil || len(pod.Spec.SecurityContext.Sysctls) == 0 {
		return nil, fwk.NewStatus(fwk.Skip)
	}
	state := &preFilterState{
		hostNetwork: pod.Spec.HostNetwork,
		hostIPC:     pod.Spec.HostIPC,
		hostUsers:   pod.Spec.HostUsers == nil || *pod.Spec.HostUsers,
	}
	for _, s := range pod.Spec.SecurityContext.Sysctls {
		state.sysctls = append(state.sysctls, s.Name)
	}
	cycleState.Write(preFilterStateKey, state)
	return nil, nil
}

// PreFilterExtensions returns pre-filter extensions, pod add and remove.
func (pl *NodeSysctls) PreFilterExtensions() fwk.PreFilterExtensions {
	return nil
}

// Filter checks whether the node allows all sysctls requested by the pod.
func (pl *NodeSysctls) Filter(_ context.Context, cycleState fwk.CycleState, pod *v1.Pod, nodeInfo fwk.NodeInfo) *fwk.Status {
	if !pl.enabled {
		return nil
	}
	state, err := getPreFilterState(cycleState)
	if err != nil {
		return fwk.AsStatus(err)
	}
	node := nodeInfo.Node()
	if node == nil {
		return fwk.AsStatus(fmt.Errorf("node not found"))
	}
	return checkNodeSysctls(node, state)
}

func checkNodeSysctls(node *v1.Node, state *preFilterState) *fwk.Status {
	if node.Status.SysctlAllowlist == nil {
		// The kubelet has not reported an allowlist (e.g. an older kubelet or
		// the feature is disabled). Preserve existing scheduling behavior.
		return nil
	}
	allowlist, err := sysctlutil.NewAllowlist(node.Status.SysctlAllowlist)
	if err != nil {
		return fwk.AsStatus(fmt.Errorf("invalid sysctl allowlist on node %s: %w", node.Name, err))
	}
	for _, sysctl := range state.sysctls {
		if err := allowlist.Validate(sysctl, state.hostNetwork, state.hostIPC, state.hostUsers); err != nil {
			return fwk.NewStatus(fwk.UnschedulableAndUnresolvable, errReasonUnsatisfiedSysctls)
		}
	}
	return nil
}

// EventsToRegister returns events that may make a pod schedulable.
func (pl *NodeSysctls) EventsToRegister(_ context.Context) ([]fwk.ClusterEventWithHint, error) {
	if !pl.enabled {
		return nil, nil
	}
	return []fwk.ClusterEventWithHint{
		{
			Event:          fwk.ClusterEvent{Resource: fwk.Node, ActionType: fwk.Add | fwk.UpdateNodeSysctlAllowlist},
			QueueingHintFn: pl.isSchedulableAfterNodeChange,
		},
		{
			Event:          fwk.ClusterEvent{Resource: fwk.TargetPod, ActionType: fwk.Update},
			QueueingHintFn: pl.isSchedulableAfterTargetPodUpdate,
		},
	}, nil
}

func (pl *NodeSysctls) isSchedulableAfterNodeChange(logger klog.Logger, pod *v1.Pod, oldObj, newObj interface{}) (fwk.QueueingHint, error) {
	oldNode, newNode, err := util.As[*v1.Node](oldObj, newObj)
	if err != nil {
		return fwk.Queue, err
	}
	if slices.Equal(oldNode.Status.SysctlAllowlist, newNode.Status.SysctlAllowlist) {
		return fwk.QueueSkip, nil
	}
	state, err := preFilterStateForPod(pod)
	if err != nil {
		return fwk.Queue, err
	}
	if state == nil {
		return fwk.QueueSkip, nil
	}
	if checkNodeSysctls(newNode, state) == nil {
		return fwk.Queue, nil
	}
	return fwk.QueueSkip, nil
}

func (pl *NodeSysctls) isSchedulableAfterTargetPodUpdate(logger klog.Logger, pod *v1.Pod, oldObj, newObj interface{}) (fwk.QueueingHint, error) {
	oldPod, newPod, err := util.As[*v1.Pod](oldObj, newObj)
	if err != nil {
		return fwk.Queue, err
	}
	oldState, err := preFilterStateForPod(oldPod)
	if err != nil {
		return fwk.Queue, err
	}
	newState, err := preFilterStateForPod(newPod)
	if err != nil {
		return fwk.Queue, err
	}
	if reflect.DeepEqual(oldState, newState) {
		return fwk.QueueSkip, nil
	}
	return fwk.Queue, nil
}

func preFilterStateForPod(pod *v1.Pod) (*preFilterState, error) {
	if pod.Spec.SecurityContext == nil || len(pod.Spec.SecurityContext.Sysctls) == 0 {
		return nil, nil
	}
	state := &preFilterState{
		hostNetwork: pod.Spec.HostNetwork,
		hostIPC:     pod.Spec.HostIPC,
		hostUsers:   pod.Spec.HostUsers == nil || *pod.Spec.HostUsers,
	}
	for _, s := range pod.Spec.SecurityContext.Sysctls {
		state.sysctls = append(state.sysctls, s.Name)
	}
	return state, nil
}

func getPreFilterState(cycleState fwk.CycleState) (*preFilterState, error) {
	c, err := cycleState.Read(preFilterStateKey)
	if err != nil {
		return nil, fmt.Errorf("error reading %q from cycle-state: %w", preFilterStateKey, err)
	}
	s, ok := c.(*preFilterState)
	if !ok {
		return nil, fmt.Errorf("invalid PreFilter state, got type %T, expected *preFilterState", c)
	}
	return s, nil
}
