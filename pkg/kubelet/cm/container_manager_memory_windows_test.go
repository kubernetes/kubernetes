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

package cm

import (
	"testing"

	"github.com/stretchr/testify/assert"

	v1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	"k8s.io/klog/v2"
	"k8s.io/klog/v2/ktesting"
	podresourcesapi "k8s.io/kubelet/pkg/apis/podresources/v1"
	kubefeatures "k8s.io/kubernetes/pkg/features"
	"k8s.io/kubernetes/pkg/kubelet/cm/memorymanager"
	memorymanagerstate "k8s.io/kubernetes/pkg/kubelet/cm/memorymanager/state"
	cmqos "k8s.io/kubernetes/pkg/kubelet/cm/qos"
)

type windowsTestMemoryManager struct {
	memorymanager.Manager
	containerMemory   map[string][]memorymanagerstate.Block
	podMemory         map[string][]memorymanagerstate.Block
	allocatableMemory []memorymanagerstate.Block
	isolationLevels   map[string]cmqos.ResourceIsolationLevel
}

func (m *windowsTestMemoryManager) GetMemory(_ klog.Logger, podUID, containerName string) []memorymanagerstate.Block {
	return m.containerMemory[podUID+"/"+containerName]
}

func (m *windowsTestMemoryManager) GetPodMemory(_ klog.Logger, podUID string) []memorymanagerstate.Block {
	return m.podMemory[podUID]
}

func (m *windowsTestMemoryManager) GetAllocatableMemory(_ klog.Logger) []memorymanagerstate.Block {
	return m.allocatableMemory
}

func (m *windowsTestMemoryManager) GetResourceIsolationLevel(pod *v1.Pod, container *v1.Container) cmqos.ResourceIsolationLevel {
	key := string(pod.UID) + "/" + container.Name
	if level, ok := m.isolationLevels[key]; ok {
		return level
	}
	return cmqos.ResourceIsolationHost
}

func TestGetMemoryWindows(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	pod := &v1.Pod{ObjectMeta: metav1.ObjectMeta{UID: "pod-1"}}
	container := &v1.Container{Name: "c1"}

	blocks := []memorymanagerstate.Block{
		{
			NUMAAffinity: []int{0, 1},
			Type:         v1.ResourceMemory,
			Size:         1024 * 1024 * 1024,
		},
	}
	expected := []*podresourcesapi.ContainerMemory{
		{
			MemoryType: string(v1.ResourceMemory),
			Size:       1024 * 1024 * 1024,
			Topology: &podresourcesapi.TopologyInfo{
				Nodes: []*podresourcesapi.NUMANode{{ID: 0}, {ID: 1}},
			},
		},
	}

	testCases := []struct {
		name               string
		featureGateEnabled bool
		memoryManager      memorymanager.Manager
		expected           []*podresourcesapi.ContainerMemory
	}{
		{
			name:               "feature gate disabled returns nil",
			featureGateEnabled: false,
			memoryManager: &windowsTestMemoryManager{
				containerMemory: map[string][]memorymanagerstate.Block{"pod-1/c1": blocks},
				isolationLevels: map[string]cmqos.ResourceIsolationLevel{"pod-1/c1": cmqos.ResourceIsolationContainer},
			},
			expected: nil,
		},
		{
			name:               "nil memoryManager returns empty slice",
			featureGateEnabled: true,
			memoryManager:      nil,
			expected:           []*podresourcesapi.ContainerMemory{},
		},
		{
			name:               "container isolation returns allocated blocks",
			featureGateEnabled: true,
			memoryManager: &windowsTestMemoryManager{
				containerMemory: map[string][]memorymanagerstate.Block{"pod-1/c1": blocks},
				isolationLevels: map[string]cmqos.ResourceIsolationLevel{"pod-1/c1": cmqos.ResourceIsolationContainer},
			},
			expected: expected,
		},
		{
			name:               "pod isolation returns empty slice",
			featureGateEnabled: true,
			memoryManager: &windowsTestMemoryManager{
				containerMemory: map[string][]memorymanagerstate.Block{"pod-1/c1": blocks},
				isolationLevels: map[string]cmqos.ResourceIsolationLevel{"pod-1/c1": cmqos.ResourceIsolationPod},
			},
			expected: []*podresourcesapi.ContainerMemory{},
		},
		{
			name:               "host isolation returns empty slice",
			featureGateEnabled: true,
			memoryManager: &windowsTestMemoryManager{
				containerMemory: map[string][]memorymanagerstate.Block{"pod-1/c1": blocks},
				isolationLevels: map[string]cmqos.ResourceIsolationLevel{"pod-1/c1": cmqos.ResourceIsolationHost},
			},
			expected: []*podresourcesapi.ContainerMemory{},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, kubefeatures.WindowsCPUAndMemoryAffinity, tc.featureGateEnabled)
			cm := &containerManagerImpl{memoryManager: tc.memoryManager}
			got := cm.GetMemory(logger, pod, container)
			assert.Equal(t, tc.expected, got)
		})
	}
}

func TestGetPodMemoryWindows(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	blocks := []memorymanagerstate.Block{
		{
			NUMAAffinity: []int{0},
			Type:         v1.ResourceMemory,
			Size:         2 * 1024 * 1024 * 1024,
		},
	}

	testCases := []struct {
		name               string
		featureGateEnabled bool
		memoryManager      memorymanager.Manager
	}{
		{
			name:               "feature gate disabled returns nil",
			featureGateEnabled: false,
			memoryManager: &windowsTestMemoryManager{
				podMemory: map[string][]memorymanagerstate.Block{"pod-1": blocks},
			},
		},
		{
			name:               "feature gate enabled with nil memoryManager returns nil",
			featureGateEnabled: true,
			memoryManager:      nil,
		},
		{
			name:               "feature gate enabled with pod memory blocks still returns nil",
			featureGateEnabled: true,
			memoryManager: &windowsTestMemoryManager{
				podMemory: map[string][]memorymanagerstate.Block{"pod-1": blocks},
			},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, kubefeatures.WindowsCPUAndMemoryAffinity, tc.featureGateEnabled)
			cm := &containerManagerImpl{memoryManager: tc.memoryManager}
			got := cm.GetPodMemory(logger, "pod-1")
			assert.Nil(t, got)
		})
	}
}

func TestGetAllocatableMemoryWindows(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	blocks := []memorymanagerstate.Block{
		{
			NUMAAffinity: []int{0},
			Type:         v1.ResourceMemory,
			Size:         4 * 1024 * 1024 * 1024,
		},
		{
			NUMAAffinity: []int{1},
			Type:         v1.ResourceMemory,
			Size:         4 * 1024 * 1024 * 1024,
		},
	}
	expected := []*podresourcesapi.ContainerMemory{
		{
			MemoryType: string(v1.ResourceMemory),
			Size:       4 * 1024 * 1024 * 1024,
			Topology: &podresourcesapi.TopologyInfo{
				Nodes: []*podresourcesapi.NUMANode{{ID: 0}},
			},
		},
		{
			MemoryType: string(v1.ResourceMemory),
			Size:       4 * 1024 * 1024 * 1024,
			Topology: &podresourcesapi.TopologyInfo{
				Nodes: []*podresourcesapi.NUMANode{{ID: 1}},
			},
		},
	}

	testCases := []struct {
		name               string
		featureGateEnabled bool
		memoryManager      memorymanager.Manager
		expected           []*podresourcesapi.ContainerMemory
	}{
		{
			name:               "feature gate disabled returns nil",
			featureGateEnabled: false,
			memoryManager:      &windowsTestMemoryManager{allocatableMemory: blocks},
			expected:           nil,
		},
		{
			name:               "nil memoryManager returns empty slice",
			featureGateEnabled: true,
			memoryManager:      nil,
			expected:           []*podresourcesapi.ContainerMemory{},
		},
		{
			name:               "returns allocatable memory blocks",
			featureGateEnabled: true,
			memoryManager:      &windowsTestMemoryManager{allocatableMemory: blocks},
			expected:           expected,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, kubefeatures.WindowsCPUAndMemoryAffinity, tc.featureGateEnabled)
			cm := &containerManagerImpl{memoryManager: tc.memoryManager}
			got := cm.GetAllocatableMemory(logger)
			assert.Equal(t, tc.expected, got)
		})
	}
}
