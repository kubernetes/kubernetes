//go:build windows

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

package eviction

import (
	"testing"

	"github.com/stretchr/testify/assert"
	v1 "k8s.io/api/core/v1"
	statsapi "k8s.io/kubelet/pkg/apis/stats/v1alpha1"
	"k8s.io/utils/ptr"
)

func TestWindowsPodMemoryUsage(t *testing.T) {
	workingSet := uint64(100)
	container := statsapi.ContainerStats{Memory: &statsapi.MemoryStats{UsageBytes: ptr.To[uint64](200)}}
	legacy := statsapi.ContainerStats{Memory: &statsapi.MemoryStats{WorkingSetBytes: &workingSet}}
	for _, tc := range []struct {
		name       string
		commit     *uint64
		containers []statsapi.ContainerStats
		want       int64
	}{
		{"includes sandbox overhead", ptr.To[uint64](450), []statsapi.ContainerStats{container, container}, 450},
		{"sandbox only", ptr.To[uint64](10), []statsapi.ContainerStats{container}, 100},
		{"partial sum", ptr.To[uint64](300), []statsapi.ContainerStats{container, container}, 100},
		{"missing container commit", ptr.To[uint64](300), []statsapi.ContainerStats{container, legacy}, 100},
		{"missing container memory", ptr.To[uint64](300), []statsapi.ContainerStats{container, {}}, 100},
		{"missing pod commit", nil, []statsapi.ContainerStats{container}, 100},
		{"measured zero", ptr.To[uint64](0), nil, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			stats := &statsapi.PodStats{
				Memory:     &statsapi.MemoryStats{UsageBytes: tc.commit, WorkingSetBytes: &workingSet},
				Containers: tc.containers,
			}
			assert.Equal(t, tc.want, memoryUsage(stats).Value())
		})
	}
}

func TestWindowsEvictionMessageMissingMemory(t *testing.T) {
	pod := newPod("pod", defaultPriority, nil, nil)
	stats := newPodStats(pod, 0)
	workingSet := uint64(300 << 20)
	for _, c := range []statsapi.ContainerStats{
		{Name: "commit-only", Memory: &statsapi.MemoryStats{UsageBytes: ptr.To[uint64](400 << 20)}},
		{Name: "legacy", Memory: &statsapi.MemoryStats{WorkingSetBytes: &workingSet}},
		{Name: "zero", Memory: &statsapi.MemoryStats{UsageBytes: ptr.To[uint64](0), WorkingSetBytes: &workingSet}},
		{Name: "missing"},
	} {
		pod.Spec.Containers = append(pod.Spec.Containers, newContainer(c.Name, newResourceList("", "256Mi", ""), nil))
		stats.Containers = append(stats.Containers, c)
	}
	_, annotations := evictionMessage(v1.ResourceMemory, pod, cachedStatsFunc([]statsapi.PodStats{stats}), nil, nil)
	assert.Equal(t, "commit-only,legacy", annotations[OffendingContainersKey])
	assert.Equal(t, "400Mi,300Mi", annotations[OffendingContainersUsageKey])
}
