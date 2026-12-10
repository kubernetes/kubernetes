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

package mutablecontainerprobes

import (
	"testing"

	v1 "k8s.io/api/core/v1"
	"k8s.io/component-helpers/nodedeclaredfeatures/types"
	"k8s.io/utils/ptr"
)

func TestInferProbeRequirements(t *testing.T) {
	probe := &v1.Probe{PeriodSeconds: 10}
	oldSpec := &v1.PodSpec{
		Containers: []v1.Container{
			{Name: "app", LivenessProbe: probe},
			{Name: "other"},
		},
		InitContainers: []v1.Container{
			{Name: "init"},
			{Name: "sidecar", RestartPolicy: ptr.To(v1.ContainerRestartPolicyAlways), StartupProbe: probe},
		},
	}
	if Feature.InferForScheduling(&types.PodInfo{Spec: oldSpec}) {
		t.Fatal("a pod created with probes should be schedulable without MutableContainerProbes")
	}

	for _, tc := range []struct {
		name   string
		update func(*v1.PodSpec)
		want   bool
	}{
		{"add readiness", func(s *v1.PodSpec) { s.Containers[1].ReadinessProbe = probe }, true},
		{"modify liveness", func(s *v1.PodSpec) { s.Containers[0].LivenessProbe.PeriodSeconds++ }, true},
		{"remove sidecar startup", func(s *v1.PodSpec) { s.InitContainers[1].StartupProbe = nil }, true},
		{"unchanged probes", func(s *v1.PodSpec) { s.Containers[0].Image = "updated" }, false},
		{"container replacement", func(s *v1.PodSpec) {
			s.Containers[0] = v1.Container{Name: "replacement", StartupProbe: probe}
		}, false},
		{"reorder", func(s *v1.PodSpec) {
			s.Containers[1], s.Containers[0] = s.Containers[0], s.Containers[1]
		}, false},
		{"reorder and remove probe", func(s *v1.PodSpec) {
			s.Containers[1], s.Containers[0] = s.Containers[0], s.Containers[1]
			s.Containers[1].LivenessProbe = nil
		}, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			newSpec := oldSpec.DeepCopy()
			tc.update(newSpec)
			got := Feature.InferForUpdate(&types.PodInfo{Spec: oldSpec}, &types.PodInfo{Spec: newSpec})
			if got != tc.want {
				t.Errorf("InferForUpdate() = %t, want %t", got, tc.want)
			}
		})
	}
}
