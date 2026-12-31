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

package nodesysctls

import (
	"context"
	"testing"

	v1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/klog/v2/ktesting"
	fwk "k8s.io/kube-scheduler/framework"
	"k8s.io/kubernetes/pkg/scheduler/framework"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/feature"
)

func newTestPlugin(t *testing.T, enabled bool) *NodeSysctls {
	t.Helper()
	plugin, err := New(context.Background(), nil, nil, feature.Features{EnableNodeSysctlAllowlist: enabled})
	if err != nil {
		t.Fatalf("New() returned unexpected error: %v", err)
	}
	return plugin.(*NodeSysctls)
}

func podWithSysctls(sysctls ...v1.Sysctl) *v1.Pod {
	return &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: "test-pod", Namespace: "default"},
		Spec: v1.PodSpec{
			SecurityContext: &v1.PodSecurityContext{Sysctls: sysctls},
		},
	}
}

func nodeWithAllowlist(name string, allowlist []string) *v1.Node {
	return &v1.Node{
		ObjectMeta: metav1.ObjectMeta{Name: name},
		Status:     v1.NodeStatus{SysctlAllowlist: allowlist},
	}
}

func TestPreFilter(t *testing.T) {
	_, ctx := ktesting.NewTestContext(t)
	tests := []struct {
		name       string
		enabled    bool
		pod        *v1.Pod
		wantStatus *fwk.Status
	}{
		{
			name:       "plugin disabled",
			enabled:    false,
			pod:        podWithSysctls(v1.Sysctl{Name: "kernel.msgmax"}),
			wantStatus: fwk.NewStatus(fwk.Skip),
		},
		{
			name:       "no sysctls",
			enabled:    true,
			pod:        &v1.Pod{},
			wantStatus: fwk.NewStatus(fwk.Skip),
		},
		{
			name:    "sysctls present",
			enabled: true,
			pod:     podWithSysctls(v1.Sysctl{Name: "kernel.msgmax"}),
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			pl := newTestPlugin(t, tc.enabled)
			state := framework.NewCycleState()
			_, status := pl.PreFilter(ctx, state, tc.pod, nil)
			if status.Code() != tc.wantStatus.Code() {
				t.Fatalf("PreFilter() status code = %v, want %v", status.Code(), tc.wantStatus.Code())
			}
		})
	}
}

func TestFilter(t *testing.T) {
	_, ctx := ktesting.NewTestContext(t)
	tests := []struct {
		name       string
		enabled    bool
		pod        *v1.Pod
		node       *v1.Node
		wantStatus *fwk.Status
	}{
		{
			name:    "plugin disabled",
			enabled: false,
			pod:     podWithSysctls(v1.Sysctl{Name: "kernel.msgmax"}),
			node:    nodeWithAllowlist("node-1", []string{"kernel.msgmax"}),
		},
		{
			name:    "node has not reported allowlist",
			enabled: true,
			pod:     podWithSysctls(v1.Sysctl{Name: "kernel.msgmax"}),
			node:    nodeWithAllowlist("node-1", nil),
		},
		{
			name:    "node allows sysctl",
			enabled: true,
			pod:     podWithSysctls(v1.Sysctl{Name: "kernel.msgmax"}),
			node:    nodeWithAllowlist("node-1", []string{"kernel.msgmax", "kernel.sem"}),
		},
		{
			name:       "node does not allow sysctl",
			enabled:    true,
			pod:        podWithSysctls(v1.Sysctl{Name: "kernel.msgmax"}),
			node:       nodeWithAllowlist("node-1", []string{"kernel.sem"}),
			wantStatus: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, errReasonUnsatisfiedSysctls),
		},
		{
			name:    "host network rejects net sysctl",
			enabled: true,
			pod: func() *v1.Pod {
				pod := podWithSysctls(v1.Sysctl{Name: "net.ipv4.ip_local_port_range"})
				pod.Spec.HostNetwork = true
				return pod
			}(),
			node:       nodeWithAllowlist("node-1", []string{"net.ipv4.ip_local_port_range"}),
			wantStatus: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, errReasonUnsatisfiedSysctls),
		},
		{
			name:    "host users false allows user namespace sysctl",
			enabled: true,
			pod: func() *v1.Pod {
				pod := podWithSysctls(v1.Sysctl{Name: "user.max_user_namespaces"})
				hostUsers := false
				pod.Spec.HostUsers = &hostUsers
				return pod
			}(),
			node: nodeWithAllowlist("node-1", []string{"user.max_user_namespaces"}),
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			pl := newTestPlugin(t, tc.enabled)
			state := framework.NewCycleState()
			_, preStatus := pl.PreFilter(ctx, state, tc.pod, nil)
			if preStatus != nil && preStatus.Code() == fwk.Error {
				t.Fatalf("PreFilter() returned error: %v", preStatus)
			}
			nodeInfo := framework.NewNodeInfo()
			nodeInfo.SetNode(tc.node)
			status := pl.Filter(ctx, state, tc.pod, nodeInfo)
			if status.Code() != tc.wantStatus.Code() {
				t.Fatalf("Filter() status code = %v, want %v", status.Code(), tc.wantStatus.Code())
			}
			if tc.wantStatus != nil && status.Message() != tc.wantStatus.Message() {
				t.Fatalf("Filter() message = %q, want %q", status.Message(), tc.wantStatus.Message())
			}
		})
	}
}
