//go:build windows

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

package allocation

import (
	"testing"

	"github.com/stretchr/testify/assert"

	v1 "k8s.io/api/core/v1"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	"k8s.io/kubernetes/pkg/features"
)

func TestIsInPlacePodVerticalScalingAllowedWindows(t *testing.T) {
	hostProcessTrue := true
	hostProcessFalse := false
	tests := []struct {
		name        string
		windowsGate bool
		pod         *v1.Pod
		wantAllowed bool
		wantReason  string
		wantMsg     string
	}{
		{
			name:        "Windows gate disabled",
			windowsGate: false,
			pod:         &v1.Pod{},
			wantReason:  "windows_gate_off",
		},
		{
			name:        "Windows gate enabled for process-isolated pod",
			windowsGate: true,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{{
						Name: "app",
						SecurityContext: &v1.SecurityContext{
							WindowsOptions: &v1.WindowsSecurityContextOptions{HostProcess: &hostProcessFalse},
						},
					}},
				},
			},
			wantAllowed: true,
		},
		{
			name:        "pod-level HostProcess is infeasible",
			windowsGate: true,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					SecurityContext: &v1.PodSecurityContext{
						WindowsOptions: &v1.WindowsSecurityContextOptions{HostProcess: &hostProcessTrue},
					},
					Containers: []v1.Container{{Name: "app"}},
				},
			},
			wantReason: "windows_host_process",
			wantMsg:    "HostProcess",
		},
		{
			name:        "pod-level HostProcess without containers is infeasible",
			windowsGate: true,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					SecurityContext: &v1.PodSecurityContext{
						WindowsOptions: &v1.WindowsSecurityContextOptions{HostProcess: &hostProcessTrue},
					},
				},
			},
			wantReason: "windows_host_process",
			wantMsg:    "HostProcess",
		},
		{
			name:        "container-level HostProcess is infeasible",
			windowsGate: true,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{{
						Name: "app",
						SecurityContext: &v1.SecurityContext{
							WindowsOptions: &v1.WindowsSecurityContextOptions{HostProcess: &hostProcessTrue},
						},
					}},
				},
			},
			wantReason: "windows_host_process",
			wantMsg:    "HostProcess",
		},
		{
			name:        "init container HostProcess is infeasible",
			windowsGate: true,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					InitContainers: []v1.Container{{
						Name: "init",
						SecurityContext: &v1.SecurityContext{
							WindowsOptions: &v1.WindowsSecurityContextOptions{HostProcess: &hostProcessTrue},
						},
					}},
					Containers: []v1.Container{{Name: "app"}},
				},
			},
			wantReason: "windows_host_process",
			wantMsg:    "HostProcess",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.WindowsInPlacePodResize, tt.windowsGate)

			allowed, msg, reason := IsInPlacePodVerticalScalingAllowed(tt.pod)
			assert.Equal(t, tt.wantAllowed, allowed)
			assert.Equal(t, tt.wantReason, reason)
			if tt.wantMsg != "" {
				assert.Contains(t, msg, tt.wantMsg)
			}
		})
	}
}

func TestIsInPlacePodLevelResourcesVerticalScalingAllowedWindows(t *testing.T) {
	allowed, _, reason := IsInPlacePodLevelResourcesVerticalScalingAllowed(&v1.Pod{})
	assert.False(t, allowed)
	assert.Equal(t, "windows", reason)
}
