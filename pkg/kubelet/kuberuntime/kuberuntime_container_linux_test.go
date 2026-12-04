//go:build linux

/*
Copyright 2018 The Kubernetes Authors.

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

package kuberuntime

import (
	"context"
	"fmt"
	"math"
	"os"
	"reflect"
	"strconv"
	"testing"
	"time"

	libcontainercgroups "github.com/opencontainers/cgroups"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"
	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/apimachinery/pkg/util/version"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/client-go/tools/record"
	"k8s.io/component-base/featuregate"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	internalapi "k8s.io/cri-api/pkg/apis"
	runtimeapi "k8s.io/cri-api/pkg/apis/runtime/v1"
	"k8s.io/ktesting"
	"k8s.io/kubernetes/pkg/apis/scheduling"
	"k8s.io/kubernetes/pkg/features"
	kubeletconfiginternal "k8s.io/kubernetes/pkg/kubelet/apis/config"
	"k8s.io/kubernetes/pkg/kubelet/cm"
	cmtesting "k8s.io/kubernetes/pkg/kubelet/cm/testing"
	kubecontainer "k8s.io/kubernetes/pkg/kubelet/container"
	"k8s.io/kubernetes/pkg/kubelet/types"
	"k8s.io/utils/cpuset"
	"k8s.io/utils/ptr"
)

func makeExpectedConfig(_ *testing.T, tCtx context.Context, m *kubeGenericRuntimeManager, pod *v1.Pod, containerIndex int, enforceMemoryQoS bool) *runtimeapi.ContainerConfig {
	container := &pod.Spec.Containers[containerIndex]
	podIP := ""
	restartCount := 0
	opts, _, _ := m.runtimeHelper.GenerateRunContainerOptions(tCtx, pod, container, podIP, []string{podIP}, nil)
	containerLogsPath := buildContainerLogsPath(container.Name, restartCount)
	stopsignal := getContainerConfigStopSignal(container)
	restartCountUint32 := uint32(restartCount)
	envs := make([]*runtimeapi.KeyValue, len(opts.Envs))

	l, _ := m.generateLinuxContainerConfig(tCtx, container, pod, new(int64), "", nil, enforceMemoryQoS)

	expectedConfig := &runtimeapi.ContainerConfig{
		Metadata: &runtimeapi.ContainerMetadata{
			Name:    container.Name,
			Attempt: restartCountUint32,
		},
		Image:       &runtimeapi.ImageSpec{Image: container.Image, UserSpecifiedImage: container.Image},
		Command:     container.Command,
		Args:        []string(nil),
		WorkingDir:  container.WorkingDir,
		Labels:      newContainerLabels(container, pod),
		Annotations: newContainerAnnotations(tCtx, container, pod, restartCount, opts),
		Devices:     makeDevices(opts),
		Mounts:      m.makeMounts(opts, container),
		LogPath:     containerLogsPath,
		Stdin:       container.Stdin,
		StdinOnce:   container.StdinOnce,
		Tty:         container.TTY,
		Linux:       l,
		Envs:        envs,
		CDIDevices:  makeCDIDevices(opts),
	}
	if stopsignal != nil {
		expectedConfig.StopSignal = *stopsignal
	}
	return expectedConfig
}

func TestGenerateContainerConfig(t *testing.T) {
	tCtx := ktesting.Init(t)
	_, imageService, m, err := createTestRuntimeManager(tCtx)
	assert.NoError(t, err)

	runAsUser := int64(1000)
	runAsGroup := int64(2000)
	pod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			UID:       "12345678",
			Name:      "bar",
			Namespace: "new",
		},
		Spec: v1.PodSpec{
			Containers: []v1.Container{
				{
					Name:            "foo",
					Image:           "busybox",
					ImagePullPolicy: v1.PullIfNotPresent,
					Command:         []string{"testCommand"},
					WorkingDir:      "testWorkingDir",
					SecurityContext: &v1.SecurityContext{
						RunAsUser:  &runAsUser,
						RunAsGroup: &runAsGroup,
					},
				},
			},
		},
	}

	enforceMemoryQoS := utilfeature.DefaultFeatureGate.Enabled(features.MemoryQoS) && isCgroup2UnifiedMode()
	expectedConfig := makeExpectedConfig(t, tCtx, m, pod, 0, enforceMemoryQoS)
	containerConfig, _, err := m.generateContainerConfig(tCtx, &pod.Spec.Containers[0], pod, 0, "", pod.Spec.Containers[0].Image, []string{}, nil, nil)
	assert.NoError(t, err)
	assert.Equal(t, expectedConfig, containerConfig, "generate container config for kubelet runtime v1.")
	assert.Equal(t, runAsUser, containerConfig.GetLinux().GetSecurityContext().GetRunAsUser().GetValue(), "RunAsUser should be set")
	assert.Equal(t, runAsGroup, containerConfig.GetLinux().GetSecurityContext().GetRunAsGroup().GetValue(), "RunAsGroup should be set")

	runAsRoot := int64(0)
	runAsNonRootTrue := true
	podWithContainerSecurityContext := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			UID:       "12345678",
			Name:      "bar",
			Namespace: "new",
		},
		Spec: v1.PodSpec{
			Containers: []v1.Container{
				{
					Name:            "foo",
					Image:           "busybox",
					ImagePullPolicy: v1.PullIfNotPresent,
					Command:         []string{"testCommand"},
					WorkingDir:      "testWorkingDir",
					SecurityContext: &v1.SecurityContext{
						RunAsNonRoot: &runAsNonRootTrue,
						RunAsUser:    &runAsRoot,
					},
				},
			},
		},
	}

	_, _, err = m.generateContainerConfig(tCtx, &podWithContainerSecurityContext.Spec.Containers[0], podWithContainerSecurityContext, 0, "", podWithContainerSecurityContext.Spec.Containers[0].Image, []string{}, nil, nil)
	assert.Error(t, err)

	imageID, _ := imageService.PullImage(tCtx, &runtimeapi.ImageSpec{Image: "busybox"}, nil, nil)
	resp, _ := imageService.ImageStatus(tCtx, &runtimeapi.ImageSpec{Image: imageID}, false)

	resp.Image.Uid = nil
	resp.Image.Username = "test"

	podWithContainerSecurityContext.Spec.Containers[0].SecurityContext.RunAsUser = nil
	podWithContainerSecurityContext.Spec.Containers[0].SecurityContext.RunAsNonRoot = &runAsNonRootTrue

	_, _, err = m.generateContainerConfig(tCtx, &podWithContainerSecurityContext.Spec.Containers[0], podWithContainerSecurityContext, 0, "", podWithContainerSecurityContext.Spec.Containers[0].Image, []string{}, nil, nil)
	assert.Error(t, err, "RunAsNonRoot should fail for non-numeric username")
}

func TestGenerateLinuxContainerConfigResources(t *testing.T) {
	tCtx := ktesting.Init(t)
	_, _, m, err := createTestRuntimeManager(tCtx)
	m.cpuCFSQuota = true

	assert.NoError(t, err)

	tests := []struct {
		name               string
		containerResources v1.ResourceRequirements
		podResources       *v1.ResourceRequirements
		cpuSets            map[string]cpuset.CPUSet
		enableFeatures     map[featuregate.Feature]bool
		expected           *runtimeapi.LinuxContainerResources
	}{
		{
			name: "Request 128M/1C, Limit 256M/3C",
			containerResources: v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceMemory: resource.MustParse("128Mi"),
					v1.ResourceCPU:    resource.MustParse("1"),
				},
				Limits: v1.ResourceList{
					v1.ResourceMemory: resource.MustParse("256Mi"),
					v1.ResourceCPU:    resource.MustParse("3"),
				},
			},
			expected: &runtimeapi.LinuxContainerResources{
				CpuPeriod:          100000,
				CpuQuota:           300000,
				CpuShares:          1024,
				MemoryLimitInBytes: 256 * 1024 * 1024,
			},
		},
		{
			name: "Request 128M/2C, No Limit",
			containerResources: v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceMemory: resource.MustParse("128Mi"),
					v1.ResourceCPU:    resource.MustParse("2"),
				},
			},
			expected: &runtimeapi.LinuxContainerResources{
				CpuPeriod:          100000,
				CpuQuota:           0,
				CpuShares:          2048,
				MemoryLimitInBytes: 0,
			},
		},
		{
			name: "Container Level Request 128M/1C, Pod Level Limit 256M/3C",
			containerResources: v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceMemory: resource.MustParse("128Mi"),
					v1.ResourceCPU:    resource.MustParse("1"),
				},
			},
			podResources: &v1.ResourceRequirements{
				Limits: v1.ResourceList{
					v1.ResourceMemory: resource.MustParse("256Mi"),
					v1.ResourceCPU:    resource.MustParse("3"),
				},
			},
			enableFeatures: map[featuregate.Feature]bool{
				features.PodLevelResources: true,
			},
			expected: &runtimeapi.LinuxContainerResources{
				CpuPeriod:          100000,
				CpuQuota:           300000,
				CpuShares:          1024,
				MemoryLimitInBytes: 256 * 1024 * 1024,
			},
		},
		// The implementation of ContainerManager (containerManagerImpl) and its internal
		// cpuManager field are not accessible from outside the cm package. Not possible
		// to create a real containerManagerImpl and inject our mock CPU sets into it,
		// so we are not able to test the disabled quota (-1). Only quota enabled tests were added.
		{
			name: "No exclusive CPUs, cpu quota disabled",
			containerResources: v1.ResourceRequirements{
				Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
				Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
			},
			cpuSets: map[string]cpuset.CPUSet{},
			expected: &runtimeapi.LinuxContainerResources{
				CpuPeriod: 100000,
				CpuQuota:  100000,
				CpuShares: 1024,
			},
		},
		{
			name: "PodLevelResourceManagers enabled, Exclusive CPUs, Guaranteed container, non integer CPUs",
			podResources: &v1.ResourceRequirements{
				Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
				Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
			},
			containerResources: v1.ResourceRequirements{
				Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("500m")},
				Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("500m")},
			},
			cpuSets: map[string]cpuset.CPUSet{},
			enableFeatures: map[featuregate.Feature]bool{
				features.PodLevelResources:        true,
				features.PodLevelResourceManagers: true,
			},
			expected: &runtimeapi.LinuxContainerResources{
				CpuPeriod: 100000,
				CpuQuota:  50000,
				CpuShares: 512,
			},
		},
		{
			name: "PodLevelResourceManagers enabled, Exclusive CPUs, non-Guaranteed container",
			podResources: &v1.ResourceRequirements{
				Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
				Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
			},
			containerResources: v1.ResourceRequirements{
				Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
				Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
			},
			cpuSets: map[string]cpuset.CPUSet{},
			enableFeatures: map[featuregate.Feature]bool{
				features.PodLevelResources:        true,
				features.PodLevelResourceManagers: true,
			},
			expected: &runtimeapi.LinuxContainerResources{
				CpuPeriod: 100000,
				CpuQuota:  200000,
				CpuShares: 1024,
			},
		},
		{
			name: "PodLevelResourceManagers disabled, Exclusive CPUs, Guaranteed container",
			podResources: &v1.ResourceRequirements{
				Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
				Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
			},
			containerResources: v1.ResourceRequirements{
				Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("100Mi")},
				Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("100Mi")},
			},
			cpuSets: map[string]cpuset.CPUSet{},
			enableFeatures: map[featuregate.Feature]bool{
				features.PodLevelResources:        true,
				features.PodLevelResourceManagers: false,
			},
			expected: &runtimeapi.LinuxContainerResources{
				CpuPeriod:          100000,
				CpuQuota:           100000,
				CpuShares:          1024,
				MemoryLimitInBytes: 100 * 1024 * 1024,
			},
		},
		{
			name: "PodLevelResourceManagers disabled, Exclusive CPUs, Non Guaranteed container",
			podResources: &v1.ResourceRequirements{
				Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
				Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
			},
			containerResources: v1.ResourceRequirements{},
			cpuSets:            map[string]cpuset.CPUSet{},
			enableFeatures: map[featuregate.Feature]bool{
				features.PodLevelResources:        true,
				features.PodLevelResourceManagers: false,
			},
			expected: &runtimeapi.LinuxContainerResources{
				CpuPeriod: 100000,
				CpuQuota:  200000,
				CpuShares: 2048,
			},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			pod := &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID:       "12345678",
					Name:      "bar",
					Namespace: "new",
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name:            "foo",
							Image:           "busybox",
							ImagePullPolicy: v1.PullIfNotPresent,
							Command:         []string{"testCommand"},
							WorkingDir:      "testWorkingDir",
							Resources:       test.containerResources,
						},
					},
				},
			}

			for feature, enabled := range test.enableFeatures {
				featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, feature, enabled)

				if feature == features.PodLevelResources && test.podResources != nil {
					pod.Spec.Resources = test.podResources
				}
			}

			linuxConfig, err := m.generateLinuxContainerConfig(tCtx, &pod.Spec.Containers[0], pod, new(int64), "", nil, false)
			require.NoError(t, err)

			assert.Equal(t, test.expected.CpuPeriod, linuxConfig.GetResources().CpuPeriod, test.name)
			assert.Equal(t, test.expected.CpuQuota, linuxConfig.GetResources().CpuQuota, test.name)
			assert.Equal(t, test.expected.CpuShares, linuxConfig.GetResources().CpuShares, test.name)
			assert.Equal(t, test.expected.MemoryLimitInBytes, linuxConfig.GetResources().MemoryLimitInBytes, test.name)
		})
	}
}

func TestCalculateLinuxResources(t *testing.T) {
	tCtx := ktesting.Init(t)
	_, _, m, err := createTestRuntimeManager(tCtx)
	m.cpuCFSQuota = true

	assert.NoError(t, err)

	generateResourceQuantity := func(str string) *resource.Quantity {
		quantity := resource.MustParse(str)
		return &quantity
	}

	tests := []struct {
		name                 string
		cpuReq               *resource.Quantity
		cpuLim               *resource.Quantity
		memLim               *resource.Quantity
		expected             *runtimeapi.LinuxContainerResources
		cgroupVersion        CgroupVersion
		singleProcessOOMKill bool
		hasExclusiveCPUs     bool
	}{
		{
			name:   "Request128MBLimit256MB",
			cpuReq: generateResourceQuantity("1"),
			cpuLim: generateResourceQuantity("2"),
			memLim: generateResourceQuantity("128Mi"),
			expected: &runtimeapi.LinuxContainerResources{
				CpuPeriod:          100000,
				CpuQuota:           200000,
				CpuShares:          1024,
				MemoryLimitInBytes: 134217728,
			},
			cgroupVersion: cgroupV1,
		},
		{
			name:   "RequestNoMemory",
			cpuReq: generateResourceQuantity("2"),
			cpuLim: generateResourceQuantity("8"),
			memLim: generateResourceQuantity("0"),
			expected: &runtimeapi.LinuxContainerResources{
				CpuPeriod:          100000,
				CpuQuota:           800000,
				CpuShares:          2048,
				MemoryLimitInBytes: 0,
			},
			cgroupVersion: cgroupV1,
		},
		{
			name:   "RequestNilCPU",
			cpuLim: generateResourceQuantity("2"),
			memLim: generateResourceQuantity("0"),
			expected: &runtimeapi.LinuxContainerResources{
				CpuPeriod:          100000,
				CpuQuota:           200000,
				CpuShares:          2048,
				MemoryLimitInBytes: 0,
			},
			cgroupVersion: cgroupV1,
		},
		{
			name:   "RequestZeroCPU",
			cpuReq: generateResourceQuantity("0"),
			cpuLim: generateResourceQuantity("2"),
			memLim: generateResourceQuantity("0"),
			expected: &runtimeapi.LinuxContainerResources{
				CpuPeriod:          100000,
				CpuQuota:           200000,
				CpuShares:          2,
				MemoryLimitInBytes: 0,
			},
			cgroupVersion: cgroupV1,
		},
		{
			name:   "Request128MBLimit256MB",
			cpuReq: generateResourceQuantity("1"),
			cpuLim: generateResourceQuantity("2"),
			memLim: generateResourceQuantity("128Mi"),
			expected: &runtimeapi.LinuxContainerResources{
				CpuPeriod:          100000,
				CpuQuota:           200000,
				CpuShares:          1024,
				MemoryLimitInBytes: 134217728,
				Unified:            map[string]string{"memory.oom.group": "1"},
			},
			cgroupVersion: cgroupV2,
		},
		{
			name:   "Request128MBLimit256MBSingleProcess",
			cpuReq: generateResourceQuantity("1"),
			cpuLim: generateResourceQuantity("2"),
			memLim: generateResourceQuantity("128Mi"),
			expected: &runtimeapi.LinuxContainerResources{
				CpuPeriod:          100000,
				CpuQuota:           200000,
				CpuShares:          1024,
				MemoryLimitInBytes: 134217728,
			},
			cgroupVersion:        cgroupV2,
			singleProcessOOMKill: true,
		},
		{
			name:   "RequestNoMemory",
			cpuReq: generateResourceQuantity("2"),
			cpuLim: generateResourceQuantity("8"),
			memLim: generateResourceQuantity("0"),
			expected: &runtimeapi.LinuxContainerResources{
				CpuPeriod:          100000,
				CpuQuota:           800000,
				CpuShares:          2048,
				MemoryLimitInBytes: 0,
				Unified:            map[string]string{"memory.oom.group": "1"},
			},
			cgroupVersion: cgroupV2,
		},
		{
			name:   "RequestNilCPU",
			cpuLim: generateResourceQuantity("2"),
			memLim: generateResourceQuantity("0"),
			expected: &runtimeapi.LinuxContainerResources{
				CpuPeriod:          100000,
				CpuQuota:           200000,
				CpuShares:          2048,
				MemoryLimitInBytes: 0,
				Unified:            map[string]string{"memory.oom.group": "1"},
			},
			cgroupVersion: cgroupV2,
		},
		{
			name:   "RequestZeroCPU",
			cpuReq: generateResourceQuantity("0"),
			cpuLim: generateResourceQuantity("2"),
			memLim: generateResourceQuantity("0"),
			expected: &runtimeapi.LinuxContainerResources{
				CpuPeriod:          100000,
				CpuQuota:           200000,
				CpuShares:          2,
				MemoryLimitInBytes: 0,
				Unified:            map[string]string{"memory.oom.group": "1"},
			},
			cgroupVersion: cgroupV2,
		},
		{
			name:   "RequestExclusiveCPU",
			cpuReq: generateResourceQuantity("2"),
			cpuLim: generateResourceQuantity("2"),
			memLim: generateResourceQuantity("0"),
			expected: &runtimeapi.LinuxContainerResources{
				CpuPeriod:          100000,
				CpuQuota:           -1,
				CpuShares:          2048,
				MemoryLimitInBytes: 0,
				Unified:            map[string]string{"memory.oom.group": "1"},
			},
			cgroupVersion:    cgroupV2,
			hasExclusiveCPUs: true,
		},
	}
	for _, test := range tests {
		setCgroupVersionDuringTest(test.cgroupVersion)
		m.singleProcessOOMKill = ptr.To(test.singleProcessOOMKill)
		linuxContainerResources := m.calculateLinuxResources(test.cpuReq, test.cpuLim, test.memLim, test.hasExclusiveCPUs)
		assert.Equal(t, test.expected, linuxContainerResources)
	}
}

func TestGenerateContainerConfigWithMemoryQoSEnforced(t *testing.T) {
	tCtx := ktesting.Init(t)
	_, _, m, err := createTestRuntimeManager(tCtx)
	assert.NoError(t, err)
	m.memoryThrottlingFactor = new(float64(0.9))

	pageSize := int64(os.Getpagesize())
	memoryNodeAllocatable := resource.MustParse(fakeNodeAllocatableMemory)

	calculateMemoryHigh := func(reqVal, limVal int64) int64 {
		return int64(math.Floor(float64(reqVal)+
			(float64(limVal)-float64(reqVal))*float64(*m.memoryThrottlingFactor))/float64(pageSize)) * pageSize
	}

	podRequestMemory := resource.MustParse("128Mi")
	pod1LimitMemory := resource.MustParse("256Mi")
	pod1 := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			UID:       "12345678",
			Name:      "bar",
			Namespace: "new",
		},
		Spec: v1.PodSpec{
			Containers: []v1.Container{
				{
					Name:            "foo",
					Image:           "busybox",
					ImagePullPolicy: v1.PullIfNotPresent,
					Command:         []string{"testCommand"},
					WorkingDir:      "testWorkingDir",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceMemory: podRequestMemory,
						},
						Limits: v1.ResourceList{
							v1.ResourceMemory: pod1LimitMemory,
						},
					},
				},
			},
		},
	}

	pod2 := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			UID:       "12345678-nolimit",
			Name:      "bar-nolimit",
			Namespace: "new",
		},
		Spec: v1.PodSpec{
			Containers: []v1.Container{
				{
					Name:            "foo",
					Image:           "busybox",
					ImagePullPolicy: v1.PullIfNotPresent,
					Command:         []string{"testCommand"},
					WorkingDir:      "testWorkingDir",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceMemory: podRequestMemory,
						},
					},
				},
			},
		},
	}

	// BestEffort: no memory request or limit (kubernetes/kubernetes#137685).
	pod3 := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			UID:       "87654321",
			Name:      "besteffort",
			Namespace: "new",
		},
		Spec: v1.PodSpec{
			Containers: []v1.Container{
				{
					Name:            "foo",
					Image:           "busybox",
					ImagePullPolicy: v1.PullIfNotPresent,
					Command:         []string{"testCommand"},
					WorkingDir:      "testWorkingDir",
				},
			},
		},
	}

	// Guaranteed pod (256Mi requests, 256Mi limits) - Non-DRA
	pod4 := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			UID:       "12345678-guaranteed",
			Name:      "bar-guaranteed",
			Namespace: "new",
		},
		Spec: v1.PodSpec{
			Containers: []v1.Container{
				{
					Name:            "foo",
					Image:           "busybox",
					ImagePullPolicy: v1.PullIfNotPresent,
					Command:         []string{"testCommand"},
					WorkingDir:      "testWorkingDir",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("256Mi"),
							v1.ResourceCPU:    resource.MustParse("1"),
						},
						Limits: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("256Mi"),
							v1.ResourceCPU:    resource.MustParse("1"),
						},
					},
				},
			},
		},
	}

	// Burstable + 256Mi DRA Memory (DRA version of pod1)
	pod5 := pod1.DeepCopy()
	pod5.Status = v1.PodStatus{
		ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
			{
				ContainerName: "",
				Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("256Mi")},
				Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("256Mi")},
			},
			{
				ContainerName: "foo",
				Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("256Mi")},
			},
		},
	}

	// BestEffort + 256Mi DRA Memory (DRA version of pod3)
	pod6 := pod3.DeepCopy()
	pod6.Status = v1.PodStatus{
		ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
			{
				ContainerName: "",
				Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("256Mi")},
				Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("256Mi")},
			},
			{
				ContainerName: "foo",
				Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("256Mi")},
			},
		},
	}

	// Guaranteed + 256Mi DRA Memory (DRA version of pod4)
	pod7 := pod4.DeepCopy()
	pod7.Status = v1.PodStatus{
		ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
			{
				ContainerName: "",
				Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("256Mi")},
				Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("256Mi")},
			},
			{
				ContainerName: "foo",
				Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("256Mi")},
			},
		},
	}

	// Burstable with DRA and missing limits in spec (DRA version of pod2)
	pod8 := pod2.DeepCopy()
	pod8.Status = v1.PodStatus{
		ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
			{
				ContainerName: "",
				Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("256Mi")},
				Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("256Mi")},
			},
			{
				ContainerName: "foo",
				Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("256Mi")},
			},
		},
	}

	// Burstable + 256Mi DRA Memory, 64Mi of it per-container overhead (DRA version of pod1)
	pod9 := pod1.DeepCopy()
	pod9.Status = v1.PodStatus{
		ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
			{
				ContainerName: "",
				Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("256Mi")},
				Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("256Mi")},
			},
			{
				ContainerName: "foo",
				Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("64Mi")},
				Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("256Mi")},
			},
		},
	}

	// BestEffort with 64Mi per-container DRA overhead.
	pod10 := pod9.DeepCopy()
	pod10.Spec.Containers[0].Resources = v1.ResourceRequirements{}

	type expectedResult struct {
		memoryMin  int64 // set to -1 if skipped for the pod
		memoryLow  int64 // set to -1 if skipped for the pod
		memoryHigh int64 // set to -1 if skipped for the pod
	}

	tests := []struct {
		name               string
		pod                *v1.Pod
		policy             kubeletconfiginternal.MemoryReservationPolicy
		draNodeAllocatable bool
		expected           *expectedResult
	}{
		{
			name:               "Burstable pod (128Mi requests, 256Mi limits) - set memory.high based on limits",
			pod:                pod1,
			policy:             kubeletconfiginternal.TieredReservationMemoryReservationPolicy,
			draNodeAllocatable: false,
			expected: &expectedResult{
				memoryMin:  -1,
				memoryLow:  128 * 1024 * 1024,
				memoryHigh: calculateMemoryHigh(128*1024*1024, 256*1024*1024),
			},
		},
		{
			name:               "Burstable pod (128Mi requests, no limits) - set memory.high based on node capacity",
			pod:                pod2,
			policy:             kubeletconfiginternal.TieredReservationMemoryReservationPolicy,
			draNodeAllocatable: false,
			expected: &expectedResult{
				memoryMin:  -1,
				memoryLow:  128 * 1024 * 1024,
				memoryHigh: calculateMemoryHigh(128*1024*1024, memoryNodeAllocatable.Value()),
			},
		},
		{
			name:               "BestEffort pod - set memory.high based on node capacity",
			pod:                pod3,
			policy:             kubeletconfiginternal.TieredReservationMemoryReservationPolicy,
			draNodeAllocatable: false,
			expected: &expectedResult{
				memoryMin:  0,
				memoryLow:  0,
				memoryHigh: calculateMemoryHigh(0, memoryNodeAllocatable.Value()),
			},
		},
		{
			name:               "Guaranteed pod (256Mi requests, 256Mi limits) - skip setting memory.high",
			pod:                pod4,
			policy:             kubeletconfiginternal.TieredReservationMemoryReservationPolicy,
			draNodeAllocatable: false,
			expected: &expectedResult{
				memoryMin:  256 * 1024 * 1024,
				memoryLow:  -1, // -1 is used to indicate that the setting is omitted
				memoryHigh: -1, // -1 is used to indicate that the setting is omitted
			},
		},
		{
			name:               "Burstable pod with DRA (128Mi requests, 256Mi limits + 256Mi DRA) - set memory.high based on DRA-inflated limits",
			pod:                pod5,
			policy:             kubeletconfiginternal.TieredReservationMemoryReservationPolicy,
			draNodeAllocatable: true,
			expected: &expectedResult{
				memoryMin:  -1,
				memoryLow:  128 * 1024 * 1024,
				memoryHigh: calculateMemoryHigh(128*1024*1024, 512*1024*1024),
			},
		},
		{
			name:               "BestEffort pod with DRA (no requests, no limits + 256Mi DRA) - set memory.high based on node capacity",
			pod:                pod6,
			policy:             kubeletconfiginternal.TieredReservationMemoryReservationPolicy,
			draNodeAllocatable: true,
			expected: &expectedResult{
				memoryMin:  0,
				memoryLow:  0,
				memoryHigh: calculateMemoryHigh(0, memoryNodeAllocatable.Value()),
			},
		},
		{
			name:               "Guaranteed pod with DRA (256Mi requests, 256Mi limits + 256Mi DRA) - skip setting memory.high",
			pod:                pod7,
			policy:             kubeletconfiginternal.TieredReservationMemoryReservationPolicy,
			draNodeAllocatable: true,
			expected: &expectedResult{
				memoryMin:  256 * 1024 * 1024,
				memoryLow:  -1, // -1 is used to indicate that the setting is omitted
				memoryHigh: -1, // -1 is used to indicate that the setting is omitted
			},
		},
		{
			name:               "Burstable pod with DRA (128Mi requests, no limits + 256Mi DRA) - set memory.high based on node capacity",
			pod:                pod8,
			policy:             kubeletconfiginternal.TieredReservationMemoryReservationPolicy,
			draNodeAllocatable: true,
			expected: &expectedResult{
				memoryMin:  -1,
				memoryLow:  128 * 1024 * 1024,
				memoryHigh: calculateMemoryHigh(128*1024*1024, memoryNodeAllocatable.Value()),
			},
		},
		{
			name:               "Burstable pod with DRA (128Mi requests + 64Mi DRA, 256Mi limits + 256Mi DRA) - set memory.low and memory.high based on DRA-inflated requests and limits",
			pod:                pod9,
			policy:             kubeletconfiginternal.TieredReservationMemoryReservationPolicy,
			draNodeAllocatable: true,
			expected: &expectedResult{
				memoryMin:  -1,
				memoryLow:  192 * 1024 * 1024,
				memoryHigh: calculateMemoryHigh(192*1024*1024, 512*1024*1024),
			},
		},
		{
			name:   "Burstable pod with soft reservation",
			pod:    pod1,
			policy: kubeletconfiginternal.SoftMemoryReservationPolicy,
			expected: &expectedResult{
				memoryMin:  -1,
				memoryLow:  128 * 1024 * 1024,
				memoryHigh: calculateMemoryHigh(128*1024*1024, 256*1024*1024),
			},
		},
		{
			name:   "Guaranteed pod with soft reservation",
			pod:    pod4,
			policy: kubeletconfiginternal.SoftMemoryReservationPolicy,
			expected: &expectedResult{
				memoryMin:  -1,
				memoryLow:  256 * 1024 * 1024,
				memoryHigh: -1,
			},
		},
		{
			name:   "Burstable pod with hard reservation",
			pod:    pod1,
			policy: kubeletconfiginternal.HardMemoryReservationPolicy,
			expected: &expectedResult{
				memoryMin:  128 * 1024 * 1024,
				memoryLow:  -1,
				memoryHigh: calculateMemoryHigh(128*1024*1024, 256*1024*1024),
			},
		},
		{
			name:   "Guaranteed pod with hard reservation",
			pod:    pod4,
			policy: kubeletconfiginternal.HardMemoryReservationPolicy,
			expected: &expectedResult{
				memoryMin:  256 * 1024 * 1024,
				memoryLow:  -1,
				memoryHigh: -1,
			},
		},
		{
			name:               "BestEffort pod with DRA requests and soft reservation",
			pod:                pod10,
			policy:             kubeletconfiginternal.SoftMemoryReservationPolicy,
			draNodeAllocatable: true,
			expected: &expectedResult{
				memoryMin:  0,
				memoryLow:  0,
				memoryHigh: calculateMemoryHigh(64*1024*1024, memoryNodeAllocatable.Value()),
			},
		},
		{
			name:               "BestEffort pod with DRA requests and hard reservation",
			pod:                pod10,
			policy:             kubeletconfiginternal.HardMemoryReservationPolicy,
			draNodeAllocatable: true,
			expected: &expectedResult{
				memoryMin:  0,
				memoryLow:  0,
				memoryHigh: calculateMemoryHigh(64*1024*1024, memoryNodeAllocatable.Value()),
			},
		},
		{
			name:               "BestEffort pod with DRA requests preserves tiered reservation behavior",
			pod:                pod10,
			policy:             kubeletconfiginternal.TieredReservationMemoryReservationPolicy,
			draNodeAllocatable: true,
			expected: &expectedResult{
				memoryMin:  -1,
				memoryLow:  64 * 1024 * 1024,
				memoryHigh: calculateMemoryHigh(64*1024*1024, memoryNodeAllocatable.Value()),
			},
		},
	}

	for _, test := range tests {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DRANodeAllocatableResources, test.draNodeAllocatable)
		m.memoryReservationPolicy = test.policy
		linuxConfig, err := m.generateLinuxContainerConfig(tCtx, &test.pod.Spec.Containers[0], test.pod, new(int64), "", nil, true)
		assert.NoError(t, err)

		unified := linuxConfig.GetResources().GetUnified()

		if test.expected.memoryMin == -1 {
			_, exists := unified["memory.min"]
			assert.False(t, exists, test.name)
		} else {
			assert.Equal(t, strconv.FormatInt(test.expected.memoryMin, 10), unified["memory.min"], test.name)
		}

		if test.expected.memoryLow == -1 {
			_, exists := unified["memory.low"]
			assert.False(t, exists, test.name)
		} else {
			assert.Equal(t, strconv.FormatInt(test.expected.memoryLow, 10), unified["memory.low"], test.name)
		}

		if test.expected.memoryHigh == -1 {
			_, exists := unified["memory.high"]
			assert.False(t, exists, test.name)
		} else {
			assert.Equal(t, strconv.FormatInt(test.expected.memoryHigh, 10), unified["memory.high"], test.name)
		}
	}
}

func TestGenerateContainerConfigMemoryHighNotSetWhenThrottlingFactorNil(t *testing.T) {
	tCtx := ktesting.Init(t)
	_, _, m, err := createTestRuntimeManager(tCtx)
	require.NoError(t, err)
	m.memoryReservationPolicy = kubeletconfiginternal.TieredReservationMemoryReservationPolicy
	m.memoryThrottlingFactor = nil

	pod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			UID:       "12345678",
			Name:      "bar",
			Namespace: "new",
		},
		Spec: v1.PodSpec{
			Containers: []v1.Container{
				{
					Name:            "foo",
					Image:           "busybox",
					ImagePullPolicy: v1.PullIfNotPresent,
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("128Mi")},
						Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("256Mi")},
					},
				},
			},
		},
	}

	linuxConfig, err := m.generateLinuxContainerConfig(tCtx, &pod.Spec.Containers[0], pod, new(int64), "", nil, true)
	require.NoError(t, err)
	unified := linuxConfig.GetResources().GetUnified()
	assert.Equal(t, strconv.FormatInt(128*1024*1024, 10), unified["memory.low"],
		"memory.low should still be set for burstable pod with TieredReservation")
	_, hasMemoryHigh := unified["memory.high"]
	assert.False(t, hasMemoryHigh, "memory.high should not be set when memoryThrottlingFactor is nil")
}

func TestGenerateContainerConfigDefaultNilThrottlingFactor(t *testing.T) {
	tCtx := ktesting.Init(t)
	_, _, m, err := createTestRuntimeManager(tCtx)
	require.NoError(t, err)
	m.memoryReservationPolicy = kubeletconfiginternal.NoneMemoryReservationPolicy

	pod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			UID:       "12345678",
			Name:      "bar",
			Namespace: "new",
		},
		Spec: v1.PodSpec{
			Containers: []v1.Container{
				{
					Name:            "foo",
					Image:           "busybox",
					ImagePullPolicy: v1.PullIfNotPresent,
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("128Mi")},
						Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("256Mi")},
					},
				},
			},
		},
	}

	linuxConfig, err := m.generateLinuxContainerConfig(tCtx, &pod.Spec.Containers[0], pod, new(int64), "", nil, true)
	require.NoError(t, err)
	unified := linuxConfig.GetResources().GetUnified()
	assert.Equal(t, "0", unified["memory.min"],
		"memory.min should be 0 with NoneMemoryReservationPolicy")
	assert.Equal(t, "0", unified["memory.low"],
		"memory.low should be 0 with NoneMemoryReservationPolicy")
	_, hasMemoryHigh := unified["memory.high"]
	assert.False(t, hasMemoryHigh,
		"memory.high should not be set when memoryThrottlingFactor is nil")
}

func TestGenerateContainerConfigMemoryQoSPolicyNone(t *testing.T) {
	tCtx := ktesting.Init(t)
	_, _, m, err := createTestRuntimeManager(tCtx)
	require.NoError(t, err)
	m.memoryReservationPolicy = kubeletconfiginternal.NoneMemoryReservationPolicy
	m.memoryThrottlingFactor = new(float64(0.9))

	podRequestMemory := resource.MustParse("128Mi")
	podLimitMemory := resource.MustParse("256Mi")
	pod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			UID:       "12345678",
			Name:      "bar",
			Namespace: "new",
		},
		Spec: v1.PodSpec{
			Containers: []v1.Container{
				{
					Name:            "foo",
					Image:           "busybox",
					ImagePullPolicy: v1.PullIfNotPresent,
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceMemory: podRequestMemory},
						Limits:   v1.ResourceList{v1.ResourceMemory: podLimitMemory},
					},
				},
			},
		},
	}

	linuxConfig, err := m.generateLinuxContainerConfig(tCtx, &pod.Spec.Containers[0], pod, new(int64), "", nil, true)
	require.NoError(t, err)
	assert.Equal(t, "0", linuxConfig.GetResources().GetUnified()["memory.min"])
	assert.NotEmpty(t, linuxConfig.GetResources().GetUnified()["memory.high"])
}

func TestMemoryHighClearedWhenMemoryQoSDisabled(t *testing.T) {
	tCtx := ktesting.Init(t)
	_, _, m, err := createTestRuntimeManager(tCtx)
	require.NoError(t, err)
	m.memoryReservationPolicy = kubeletconfiginternal.TieredReservationMemoryReservationPolicy
	m.memoryThrottlingFactor = new(float64(0.9))

	setCgroupVersionDuringTest(cgroupV2)
	t.Cleanup(func() {
		setCgroupVersionDuringTest(cgroupV1)
	})

	pod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			UID:       "12345678",
			Name:      "bar",
			Namespace: "new",
		},
		Spec: v1.PodSpec{
			Containers: []v1.Container{
				{
					Name:  "foo",
					Image: "busybox",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("128Mi")},
						Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("256Mi")},
					},
				},
			},
		},
	}

	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.MemoryQoS, true)
	enabledResources := m.generateContainerResources(tCtx, pod, &pod.Spec.Containers[0])
	require.NotNil(t, enabledResources)
	memoryHigh := enabledResources.GetLinux().GetUnified()["memory.high"]
	assert.NotEmpty(t, memoryHigh, "memory.high should be set when MemoryQoS is enabled and memoryThrottlingFactor is non-nil")
	assert.NotEqual(t, "max", memoryHigh, "memory.high should not be 'max' when MemoryQoS is enabled and memoryThrottlingFactor is non-nil")

	m.memoryThrottlingFactor = nil
	nilFactorResources := m.generateContainerResources(tCtx, pod, &pod.Spec.Containers[0])
	require.NotNil(t, nilFactorResources)
	_, hasMemoryHigh := nilFactorResources.GetLinux().GetUnified()["memory.high"]
	assert.False(t, hasMemoryHigh,
		"memory.high should not be set when memoryThrottlingFactor is nil")

	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.MemoryQoS, false)
	disabledResources := m.generateContainerResources(tCtx, pod, &pod.Spec.Containers[0])
	require.NotNil(t, disabledResources)
	assert.Equal(t, "max", disabledResources.GetLinux().GetUnified()["memory.high"],
		"memory.high should be 'max' when MemoryQoS is disabled on cgroup v2")
}

func TestGetHugepageLimitsFromResources(t *testing.T) {
	tCtx := ktesting.Init(t)
	var baseHugepage []*runtimeapi.HugepageLimit

	// For each page size, limit to 0.
	for _, pageSize := range libcontainercgroups.HugePageSizes() {
		baseHugepage = append(baseHugepage, &runtimeapi.HugepageLimit{
			PageSize: pageSize,
			Limit:    uint64(0),
		})
	}

	tests := []struct {
		name                     string
		podResources             v1.ResourceRequirements
		resources                v1.ResourceRequirements
		expected                 []*runtimeapi.HugepageLimit
		podLevelResourcesEnabled bool
	}{
		{
			name: "Success2MB",
			resources: v1.ResourceRequirements{
				Limits: v1.ResourceList{
					"hugepages-2Mi": resource.MustParse("2Mi"),
				},
			},
			expected: []*runtimeapi.HugepageLimit{
				{
					PageSize: "2MB",
					Limit:    2097152,
				},
			},
		},
		{
			name: "Success1GB",
			resources: v1.ResourceRequirements{
				Limits: v1.ResourceList{
					"hugepages-1Gi": resource.MustParse("2Gi"),
				},
			},
			expected: []*runtimeapi.HugepageLimit{
				{
					PageSize: "1GB",
					Limit:    2147483648,
				},
			},
		},
		{
			name: "Skip2MB",
			resources: v1.ResourceRequirements{
				Limits: v1.ResourceList{
					"hugepages-2MB": resource.MustParse("2Mi"),
				},
			},
			expected: []*runtimeapi.HugepageLimit{
				{
					PageSize: "2MB",
					Limit:    0,
				},
			},
		},
		{
			name: "Skip1GB",
			resources: v1.ResourceRequirements{
				Limits: v1.ResourceList{
					"hugepages-1GB": resource.MustParse("2Gi"),
				},
			},
			expected: []*runtimeapi.HugepageLimit{
				{
					PageSize: "1GB",
					Limit:    0,
				},
			},
		},
		{
			name: "Success2MBand1GB",
			resources: v1.ResourceRequirements{
				Limits: v1.ResourceList{
					"hugepages-2Mi": resource.MustParse("2Mi"),
					"hugepages-1Gi": resource.MustParse("2Gi"),
				},
			},
			expected: []*runtimeapi.HugepageLimit{
				{
					PageSize: "2MB",
					Limit:    2097152,
				},
				{
					PageSize: "1GB",
					Limit:    2147483648,
				},
			},
		},
		{
			name: "Skip2MBand1GB",
			resources: v1.ResourceRequirements{
				Limits: v1.ResourceList{
					"hugepages-2MB": resource.MustParse("2Mi"),
					"hugepages-1GB": resource.MustParse("2Gi"),
				},
			},
			expected: []*runtimeapi.HugepageLimit{
				{
					PageSize: "2MB",
					Limit:    0,
				},
				{
					PageSize: "1GB",
					Limit:    0,
				},
			},
		},
		// Pod level hugepage set 2MB, Container level hugepage unset
		{
			name: "PodLevel2MB",
			podResources: v1.ResourceRequirements{
				Limits: v1.ResourceList{
					"hugepages-2Mi": resource.MustParse("2Mi"),
				},
			},
			resources: v1.ResourceRequirements{},
			expected: []*runtimeapi.HugepageLimit{
				{
					PageSize: "2MB",
					Limit:    2097152,
				},
			},
			podLevelResourcesEnabled: true,
		},
		// Pod level hugepage set 1GB, Container level hugepage unset
		{
			name: "PodLevel1GB",
			podResources: v1.ResourceRequirements{
				Limits: v1.ResourceList{
					"hugepages-1Gi": resource.MustParse("2Gi"),
				},
			},
			resources: v1.ResourceRequirements{},
			expected: []*runtimeapi.HugepageLimit{
				{
					PageSize: "1GB",
					Limit:    2147483648,
				},
			},
			podLevelResourcesEnabled: true,
		},
		// Pod level hugepage set 2MB 1GB, Container level hugepage unset
		{
			name: "PodLevel2MBand1GB",
			podResources: v1.ResourceRequirements{
				Limits: v1.ResourceList{
					"hugepages-2Mi": resource.MustParse("2Mi"),
					"hugepages-1Gi": resource.MustParse("2Gi"),
				},
			},
			resources: v1.ResourceRequirements{},
			expected: []*runtimeapi.HugepageLimit{
				{
					PageSize: "2MB",
					Limit:    2097152,
				},
				{
					PageSize: "1GB",
					Limit:    2147483648,
				},
			},
			podLevelResourcesEnabled: true,
		},
		// Pod level hugepage set 2MB, Container level hugepage set
		{
			name: "PodLevel2MBContainerLevel2MB",
			podResources: v1.ResourceRequirements{
				Limits: v1.ResourceList{
					"hugepages-2Mi": resource.MustParse("4Mi"),
				},
			},
			resources: v1.ResourceRequirements{
				Limits: v1.ResourceList{
					"hugepages-2Mi": resource.MustParse("2Mi"),
				},
			},
			expected: []*runtimeapi.HugepageLimit{
				{
					PageSize: "2MB",
					Limit:    2097152,
				},
			},
			podLevelResourcesEnabled: true,
		},
		// Pod level hugepage set 1GB, Container level hugepage set
		{
			name: "PodLevel1GBContainerLevel1GB",
			podResources: v1.ResourceRequirements{
				Limits: v1.ResourceList{
					"hugepages-1Gi": resource.MustParse("4Gi"),
				},
			},
			resources: v1.ResourceRequirements{
				Limits: v1.ResourceList{
					"hugepages-1Gi": resource.MustParse("2Gi"),
				},
			},
			expected: []*runtimeapi.HugepageLimit{
				{
					PageSize: "1GB",
					Limit:    2147483648,
				},
			},
			podLevelResourcesEnabled: true,
		},
		// Pod level hugepage set 2MB 1GB, Container level hugepage set
		{
			name: "PodLevel2MBand1GBContainerLevel2MBand1GB",
			podResources: v1.ResourceRequirements{
				Limits: v1.ResourceList{
					"hugepages-2Mi": resource.MustParse("4Mi"),
					"hugepages-1Gi": resource.MustParse("4Gi"),
				},
			},
			resources: v1.ResourceRequirements{
				Limits: v1.ResourceList{
					"hugepages-2Mi": resource.MustParse("2Mi"),
					"hugepages-1Gi": resource.MustParse("2Gi"),
				},
			},
			expected: []*runtimeapi.HugepageLimit{
				{
					PageSize: "2MB",
					Limit:    2097152,
				},
				{
					PageSize: "1GB",
					Limit:    2147483648,
				},
			},
			podLevelResourcesEnabled: true,
		},
	}

	for _, test := range tests {
		// Validate if machine supports hugepage size that used in test case.
		machineHugepageSupport := true
		for _, hugepageLimit := range test.expected {
			hugepageSupport := false
			for _, pageSize := range libcontainercgroups.HugePageSizes() {
				if pageSize == hugepageLimit.PageSize {
					hugepageSupport = true
					break
				}
			}

			if !hugepageSupport {
				machineHugepageSupport = false
				break
			}
		}

		// Case of machine can't support hugepage size
		if !machineHugepageSupport {
			continue
		}

		expectedHugepages := baseHugepage
		for _, hugepage := range test.expected {
			for _, expectedHugepage := range expectedHugepages {
				if expectedHugepage.PageSize == hugepage.PageSize {
					expectedHugepage.Limit = hugepage.Limit
				}
			}
		}

		t.Run(test.name, func(t *testing.T) {
			testPod := &v1.Pod{}
			if !test.podLevelResourcesEnabled {
				featuregatetesting.SetFeatureGateEmulationVersionDuringTest(t, utilfeature.DefaultFeatureGate, version.MustParse("1.37"))
			}
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.PodLevelResources, test.podLevelResourcesEnabled)
			if test.podLevelResourcesEnabled {
				testPod.Spec.Resources = &test.podResources
			}

			results := GetHugepageLimitsFromResources(tCtx, testPod, test.resources, nil)
			if !reflect.DeepEqual(expectedHugepages, results) {
				t.Errorf("%s test failed. Expected %v but got %v", test.name, expectedHugepages, results)
			}
		})

		for _, hugepage := range baseHugepage {
			hugepage.Limit = uint64(0)
		}
	}
}

func TestGenerateLinuxContainerConfigNamespaces(t *testing.T) {
	tCtx := ktesting.Init(t)
	_, _, m, err := createTestRuntimeManager(tCtx)
	if err != nil {
		t.Fatalf("error creating test RuntimeManager: %v", err)
	}

	for _, tc := range []struct {
		name             string
		pod              *v1.Pod
		target           *kubecontainer.ContainerID
		want             *runtimeapi.NamespaceOption
		cgroupnsDisabled bool
	}{
		{
			"Default namespaces",
			&v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{Name: "test"},
					},
				},
			},
			nil,
			&runtimeapi.NamespaceOption{
				Pid: runtimeapi.NamespaceMode_CONTAINER,
			},
			false,
		},
		{
			"PID Namespace POD",
			&v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{Name: "test"},
					},
					ShareProcessNamespace: &[]bool{true}[0],
				},
			},
			nil,
			&runtimeapi.NamespaceOption{
				Pid: runtimeapi.NamespaceMode_POD,
			},
			false,
		},
		{
			"PID Namespace TARGET",
			&v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{Name: "test"},
					},
				},
			},
			&kubecontainer.ContainerID{Type: "docker", ID: "really-long-id-string"},
			&runtimeapi.NamespaceOption{
				Pid:      runtimeapi.NamespaceMode_TARGET,
				TargetId: "really-long-id-string",
			},
			false,
		},
		{
			"Cgroup Namespace NODE",
			&v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{Name: "test", HostCgroupNamespace: new(true)},
					},
				},
			},
			nil,
			&runtimeapi.NamespaceOption{
				Pid:             runtimeapi.NamespaceMode_CONTAINER,
				CgroupnsOptions: &runtimeapi.CgroupNamespace{Mode: runtimeapi.NamespaceMode_NODE},
			},
			false,
		},
		{
			"Cgroup Namespace CONTAINER",
			&v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{Name: "test", HostCgroupNamespace: new(false)},
					},
				},
			},
			nil,
			&runtimeapi.NamespaceOption{
				Pid:             runtimeapi.NamespaceMode_CONTAINER,
				CgroupnsOptions: &runtimeapi.CgroupNamespace{Mode: runtimeapi.NamespaceMode_CONTAINER},
			},
			false,
		},
		{
			"Cgroup Namespace with the feature gate disabled",
			&v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{Name: "test", HostCgroupNamespace: new(true)},
					},
				},
			},
			nil,
			&runtimeapi.NamespaceOption{
				Pid: runtimeapi.NamespaceMode_CONTAINER,
			},
			true,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.CgroupNamespacesSupport, !tc.cgroupnsDisabled)
			got, err := m.generateLinuxContainerConfig(tCtx, &tc.pod.Spec.Containers[0], tc.pod, nil, "", tc.target, false)
			assert.NoError(t, err)
			if !proto.Equal(tc.want, got.SecurityContext.NamespaceOptions) {
				t.Errorf("%v: want %q, got %q", t.Name(), tc.want, got.SecurityContext.NamespaceOptions)
			}
		})
	}
}

var (
	supplementalGroupsPolicyUnSupported = v1.SupplementalGroupsPolicy("UnSupported")
	supplementalGroupsPolicyMerge       = v1.SupplementalGroupsPolicyMerge
	supplementalGroupsPolicyStrict      = v1.SupplementalGroupsPolicyStrict
)

func TestGenerateLinuxConfigSupplementalGroupsPolicy(t *testing.T) {
	tCtx := ktesting.Init(t)
	_, _, m, err := createTestRuntimeManager(tCtx)
	if err != nil {
		t.Fatalf("error creating test RuntimeManager: %v", err)
	}

	containerName := "test"
	for _, tc := range []struct {
		name           string
		pod            *v1.Pod
		expected       runtimeapi.SupplementalGroupsPolicy
		expectErr      bool
		expectedErrMsg string
	}{{
		name: "Merge SupplementalGroupsPolicy should convert to Merge",
		pod: &v1.Pod{
			Spec: v1.PodSpec{
				SecurityContext: &v1.PodSecurityContext{
					SupplementalGroupsPolicy: &supplementalGroupsPolicyMerge,
				},
				Containers: []v1.Container{
					{Name: containerName},
				},
			},
		},
		expected: runtimeapi.SupplementalGroupsPolicy_Merge,
	}, {
		name: "Strict SupplementalGroupsPolicy should convert to Strict",
		pod: &v1.Pod{
			Spec: v1.PodSpec{
				SecurityContext: &v1.PodSecurityContext{
					SupplementalGroupsPolicy: &supplementalGroupsPolicyStrict,
				},
				Containers: []v1.Container{
					{Name: containerName},
				},
			},
		},
		expected: runtimeapi.SupplementalGroupsPolicy_Strict,
	}, {
		name: "nil SupplementalGroupsPolicy should convert to Merge",
		pod: &v1.Pod{
			Spec: v1.PodSpec{
				SecurityContext: &v1.PodSecurityContext{},
				Containers: []v1.Container{
					{Name: containerName},
				},
			},
		},
		expected: runtimeapi.SupplementalGroupsPolicy_Merge,
	}, {
		name: "unsupported SupplementalGroupsPolicy should raise an error",
		pod: &v1.Pod{
			Spec: v1.PodSpec{
				SecurityContext: &v1.PodSecurityContext{
					SupplementalGroupsPolicy: &supplementalGroupsPolicyUnSupported,
				},
				Containers: []v1.Container{
					{Name: containerName},
				},
			},
		},
		expectErr:      true,
		expectedErrMsg: "unsupported supplementalGroupsPolicy: UnSupported",
	},
	} {
		t.Run(tc.name, func(t *testing.T) {
			actual, err := m.generateLinuxContainerConfig(tCtx, &tc.pod.Spec.Containers[0], tc.pod, nil, "", nil, false)
			if !tc.expectErr {
				assert.Emptyf(t, err, "Unexpected error")
				assert.EqualValuesf(t, tc.expected, actual.SecurityContext.SupplementalGroupsPolicy, "SupplementalGroupPolicy for %s", tc.name)
			} else {
				assert.NotEmpty(t, err, "Unexpected success")
				assert.Empty(t, actual, "Unexpected non empty value")
				assert.ErrorContainsf(t, err, tc.expectedErrMsg, "Error for %s", tc.name)
			}
		})
	}
}

func TestGenerateLinuxContainerResources(t *testing.T) {
	tCtx := ktesting.Init(t)
	_, _, m, err := createTestRuntimeManager(tCtx)
	assert.NoError(t, err)
	m.machineInfo.MemoryCapacity = 17179860387 // 16GB

	pod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			UID:       "12345678",
			Name:      "foo",
			Namespace: "bar",
		},
		Spec: v1.PodSpec{
			Containers: []v1.Container{
				{
					Name:  "c1",
					Image: "busybox",
				},
			},
		},
	}

	for _, tc := range []struct {
		name                 string
		limits               v1.ResourceList
		requests             v1.ResourceList
		singleProcessOOMKill bool
		expected             *runtimeapi.LinuxContainerResources
		cgroupVersion        CgroupVersion
	}{
		{
			"requests & limits, cpu & memory, guaranteed qos",
			v1.ResourceList{v1.ResourceCPU: resource.MustParse("250m"), v1.ResourceMemory: resource.MustParse("500Mi")},
			v1.ResourceList{v1.ResourceCPU: resource.MustParse("250m"), v1.ResourceMemory: resource.MustParse("500Mi")},
			true,
			&runtimeapi.LinuxContainerResources{CpuShares: 256, MemoryLimitInBytes: 524288000, OomScoreAdj: -997},
			cgroupV1,
		},
		{
			"requests & limits, cpu & memory, burstable qos",
			v1.ResourceList{v1.ResourceCPU: resource.MustParse("500m"), v1.ResourceMemory: resource.MustParse("750Mi")},
			v1.ResourceList{v1.ResourceCPU: resource.MustParse("250m"), v1.ResourceMemory: resource.MustParse("500Mi")},
			true,
			&runtimeapi.LinuxContainerResources{CpuShares: 256, MemoryLimitInBytes: 786432000, OomScoreAdj: 970},
			cgroupV1,
		},
		{
			"best-effort qos",
			nil,
			nil,
			true,
			&runtimeapi.LinuxContainerResources{CpuShares: 2, OomScoreAdj: 1000},
			cgroupV1,
		},
		{
			"requests & limits, cpu & memory, guaranteed qos",
			v1.ResourceList{v1.ResourceCPU: resource.MustParse("250m"), v1.ResourceMemory: resource.MustParse("500Mi")},
			v1.ResourceList{v1.ResourceCPU: resource.MustParse("250m"), v1.ResourceMemory: resource.MustParse("500Mi")},
			false,
			&runtimeapi.LinuxContainerResources{CpuShares: 256, MemoryLimitInBytes: 524288000, OomScoreAdj: -997, Unified: map[string]string{"memory.oom.group": "1", "memory.high": "max"}},
			cgroupV2,
		},
		{
			"requests & limits, cpu & memory, burstable qos",
			v1.ResourceList{v1.ResourceCPU: resource.MustParse("500m"), v1.ResourceMemory: resource.MustParse("750Mi")},
			v1.ResourceList{v1.ResourceCPU: resource.MustParse("250m"), v1.ResourceMemory: resource.MustParse("500Mi")},
			false,
			&runtimeapi.LinuxContainerResources{CpuShares: 256, MemoryLimitInBytes: 786432000, OomScoreAdj: 970, Unified: map[string]string{"memory.oom.group": "1", "memory.high": "max"}},
			cgroupV2,
		},
		{
			"best-effort qos",
			nil,
			nil,
			false,
			&runtimeapi.LinuxContainerResources{CpuShares: 2, OomScoreAdj: 1000, Unified: map[string]string{"memory.oom.group": "1", "memory.high": "max"}},
			cgroupV2,
		},
	} {
		t.Run(fmt.Sprintf("cgroup%s:%s", tc.cgroupVersion, tc.name), func(t *testing.T) {
			setCgroupVersionDuringTest(tc.cgroupVersion)
			m.getSwapControllerAvailable = func() bool { return false }

			pod.Spec.Containers[0].Resources = v1.ResourceRequirements{Limits: tc.limits, Requests: tc.requests}

			m.singleProcessOOMKill = ptr.To(tc.singleProcessOOMKill)

			resources := m.generateLinuxContainerResources(tCtx, pod, &pod.Spec.Containers[0], false)
			tc.expected.HugepageLimits = resources.HugepageLimits
			assert.Equal(t, tc.expected, resources)
		})
	}
}

func TestGenerateLinuxContainerResourcesWithDRA(t *testing.T) {
	tCtx := ktesting.Init(t)
	_, _, m, err := createTestRuntimeManager(tCtx)
	require.NoError(t, err)
	const Mi = int64(1024 * 1024)
	const Gi = int64(1024 * 1024 * 1024)
	m.machineInfo.MemoryCapacity = uint64(16 * Gi) // 16GB
	m.cpuCFSQuota = true

	tests := []struct {
		name                          string
		draNodeAllocatable            bool
		podLevelResources             bool
		podLimits                     v1.ResourceList
		podRequests                   v1.ResourceList
		containerLimits               v1.ResourceList
		containerRequests             v1.ResourceList
		actuatedContainerLimits       v1.ResourceList
		backfilledContainerRequests   v1.ResourceList
		extraNodeAllocatableResources []v1.ExtraNodeAllocatableResource
		expectedCPUShares             int64
		expectedCPUQuota              int64
		expectedMemoryLimit           int64
		expectedHugepages             map[string]uint64
	}{
		{
			name:               "feature gate DRANodeAllocatableResources disabled",
			draNodeAllocatable: false,
			containerLimits:    v1.ResourceList{v1.ResourceCPU: resource.MustParse("2"), v1.ResourceMemory: resource.MustParse("500Mi"), "hugepages-2Mi": resource.MustParse("2Mi")},
			extraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("300Mi"), "hugepages-2Mi": resource.MustParse("2Mi")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("300Mi"), "hugepages-2Mi": resource.MustParse("2Mi")},
				},
				{
					ContainerName: "c1",
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("300Mi"), "hugepages-2Mi": resource.MustParse("2Mi")},
				},
			},
			expectedCPUShares:   int64(cm.MilliCPUToShares(2 * 1000)),       // spec 2 CPUs (requests omitted defaults to limits)
			expectedCPUQuota:    cm.MilliCPUToQuota(2*1000, cm.QuotaPeriod), // spec 2 CPUs
			expectedMemoryLimit: 500 * Mi,                                   // spec 500Mi
			expectedHugepages:   map[string]uint64{"2MB": uint64(2 * Mi)},   // spec 2Mi
		},
		{
			name:               "explicit container spec limits + DRA allocations",
			draNodeAllocatable: true,
			containerRequests:  v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("300Mi")},
			containerLimits:    v1.ResourceList{v1.ResourceCPU: resource.MustParse("2"), v1.ResourceMemory: resource.MustParse("500Mi"), "hugepages-2Mi": resource.MustParse("2Mi")},
			extraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("300Mi"), "hugepages-2Mi": resource.MustParse("2Mi")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("300Mi"), "hugepages-2Mi": resource.MustParse("2Mi")},
				},
				{
					ContainerName: "c1",
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("300Mi"), "hugepages-2Mi": resource.MustParse("2Mi")},
				},
			},
			expectedCPUShares:   int64(cm.MilliCPUToShares(1 * 1000)),           // spec 1 CPU (does not include DRA)
			expectedCPUQuota:    cm.MilliCPUToQuota((2+1)*1000, cm.QuotaPeriod), // spec 2 CPUs + DRA 1 CPU
			expectedMemoryLimit: (500 + 300) * Mi,                               // spec 500Mi + DRA 300Mi
			expectedHugepages:   map[string]uint64{"2MB": uint64((2 + 2) * Mi)}, // spec 2Mi + DRA 2Mi
		},
		{
			name:               "container limits omitted + pod level resource limits set + DRA allocations",
			draNodeAllocatable: true,
			podLevelResources:  true,
			podLimits:          v1.ResourceList{v1.ResourceCPU: resource.MustParse("4"), v1.ResourceMemory: resource.MustParse("1Gi"), "hugepages-2Mi": resource.MustParse("4Mi")},
			extraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("300Mi"), "hugepages-2Mi": resource.MustParse("2Mi")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("300Mi"), "hugepages-2Mi": resource.MustParse("2Mi")},
				},
				{
					ContainerName: "c1",
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("300Mi"), "hugepages-2Mi": resource.MustParse("2Mi")},
				},
			},
			expectedCPUShares:   int64(cm.MilliCPUToShares(4 * 1000)),       // pod spec 4 CPUs (no container requests, fallbacks to pod level, DRA does not change the behavior)
			expectedCPUQuota:    cm.MilliCPUToQuota(4*1000, cm.QuotaPeriod), // pod spec 4 CPUs (no container limit, falls back to pod limit, DRA does not change the behavior)
			expectedMemoryLimit: 1 * Gi,                                     // pod spec 1Gi
			expectedHugepages:   map[string]uint64{"2MB": uint64(4 * Mi)},   // inherits pod spec 4Mi
		},
		{
			name:               "container limits omitted + pod level limits omitted + DRA allocations",
			draNodeAllocatable: true,
			extraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("300Mi"), "hugepages-2Mi": resource.MustParse("2Mi")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("300Mi"), "hugepages-2Mi": resource.MustParse("2Mi")},
				},
				{
					ContainerName: "c1",
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("300Mi"), "hugepages-2Mi": resource.MustParse("2Mi")},
				},
			},
			expectedCPUShares:   int64(cm.MilliCPUToShares(0)),            // default, DRA does not change the behavior when spec values are omitted
			expectedCPUQuota:    0,                                        // default, DRA does not change the behavior when spec values are omitted
			expectedMemoryLimit: 0,                                        // default, DRA does not change the behavior when spec values are omitted
			expectedHugepages:   map[string]uint64{"2MB": uint64(2 * Mi)}, // with hugepages, we do not fallback to default and use DRA even when spec values are omitted
		},
		{
			name:                "container limits specified + no DRA allocations",
			draNodeAllocatable:  true,
			containerLimits:     v1.ResourceList{v1.ResourceCPU: resource.MustParse("2"), v1.ResourceMemory: resource.MustParse("500Mi"), "hugepages-2Mi": resource.MustParse("2Mi")},
			expectedCPUShares:   int64(cm.MilliCPUToShares(2 * 1000)),       // spec 2 CPUs, requests omitted defaults to limits
			expectedCPUQuota:    cm.MilliCPUToQuota(2*1000, cm.QuotaPeriod), // spec 2 CPUs
			expectedMemoryLimit: 500 * Mi,                                   // spec 500Mi
			expectedHugepages:   map[string]uint64{"2MB": uint64(2 * Mi)},   // spec 2Mi
		},
		{
			name:                "container limits omitted + pod level resource limits set + no DRA allocations (no inflation fallback)",
			draNodeAllocatable:  true,
			podLevelResources:   true,
			podLimits:           v1.ResourceList{v1.ResourceCPU: resource.MustParse("4"), v1.ResourceMemory: resource.MustParse("1Gi"), "hugepages-2Mi": resource.MustParse("4Mi")},
			expectedCPUShares:   int64(cm.MilliCPUToShares(4 * 1000)),       // pod spec 4 CPUs
			expectedCPUQuota:    cm.MilliCPUToQuota(4*1000, cm.QuotaPeriod), // pod spec 4 CPUs
			expectedMemoryLimit: 1 * Gi,                                     // pod spec 1Gi
			expectedHugepages:   map[string]uint64{"2MB": uint64(4 * Mi)},   // pod spec 4Mi
		},
		{
			name:                "container limits omitted + pod level limits omitted + no DRA allocations (default disallowed/unlimited)",
			draNodeAllocatable:  true,
			expectedCPUShares:   int64(cm.MilliCPUToShares(0)), // defaults to MinShares
			expectedCPUQuota:    0,
			expectedMemoryLimit: 0,
			expectedHugepages:   map[string]uint64{"2MB": 0}, // defaults to 0
		},
		{
			name:               "multiple claims for the same resource",
			draNodeAllocatable: true,
			containerLimits:    v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
			extraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("3")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("3")},
				},
				{
					ContainerName: "c1",
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("3")},
				},
			},
			expectedCPUShares:   int64(cm.MilliCPUToShares(2 * 1000)),             // since request is omitted in the spec, we fallback to setting it to spec limit (without DRA inflated values)
			expectedCPUQuota:    cm.MilliCPUToQuota((2+1+2)*1000, cm.QuotaPeriod), // spec 2 CPUs + DRA claim1 1 CPU + DRA claim2 2 CPUs
			expectedMemoryLimit: 0,
			expectedHugepages:   map[string]uint64{"2MB": 0},
		},
		{
			name:               "per-pod and per-container DRA overhead",
			draNodeAllocatable: true,
			containerLimits:    v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
			extraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("3")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("3")},
				},
				{
					ContainerName: "c1",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("3")},
				},
			},
			expectedCPUShares:   int64(cm.MilliCPUToShares((1 + 2) * 1000)),       // spec 1 CPU + DRA per-container 2 CPUs
			expectedCPUQuota:    cm.MilliCPUToQuota((1+1+2)*1000, cm.QuotaPeriod), // spec 1 CPU + DRA per-pod 1 CPU + DRA per-container 2 CPUs
			expectedMemoryLimit: 0,
			expectedHugepages:   map[string]uint64{"2MB": 0},
		},
		{
			name:               "combined mapping and overhead DRA allocations",
			draNodeAllocatable: true,
			containerLimits:    v1.ResourceList{v1.ResourceCPU: resource.MustParse("2"), v1.ResourceMemory: resource.MustParse("500Mi")},
			extraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("4"), v1.ResourceMemory: resource.MustParse("600Mi")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("4"), v1.ResourceMemory: resource.MustParse("600Mi")},
				},
				{
					ContainerName: "c1",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("2"), v1.ResourceMemory: resource.MustParse("200Mi")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("4"), v1.ResourceMemory: resource.MustParse("600Mi")},
				},
			},
			expectedCPUShares:   int64(cm.MilliCPUToShares((2 + 2) * 1000)),         // spec 2 CPUs (requests omitted defaults to limits) + DRA per-container 2 CPUs
			expectedCPUQuota:    cm.MilliCPUToQuota((2+1+1+2)*1000, cm.QuotaPeriod), // spec 2 CPU + DRA mapping 1 CPU + DRA per-pod 1 CPU + DRA per-container 2 CPU
			expectedMemoryLimit: (500 + 300 + 100 + 200) * Mi,
			expectedHugepages:   map[string]uint64{"2MB": 0},
		},
		{
			name:               "explicit container spec requests + per-container DRA overhead",
			draNodeAllocatable: true,
			containerRequests:  v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
			containerLimits:    v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
			extraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("3")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("3")},
				},
				{
					ContainerName: "c1",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("3")},
				},
			},
			expectedCPUShares:   int64(cm.MilliCPUToShares((1 + 2) * 1000)),       // spec 1 CPU + DRA per-container 2 CPUs
			expectedCPUQuota:    cm.MilliCPUToQuota((2+1+2)*1000, cm.QuotaPeriod), // spec 2 CPUs + DRA per-pod 1 CPU + DRA per-container 2 CPUs
			expectedMemoryLimit: 0,
			expectedHugepages:   map[string]uint64{"2MB": 0},
		},
		{
			name:               "container requests and limits omitted + per-container DRA overhead",
			draNodeAllocatable: true,
			extraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("3")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("3")},
				},
				{
					ContainerName: "c1",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("3")},
				},
			},
			expectedCPUShares:   int64(cm.MilliCPUToShares(2 * 1000)), // DRA per-container 2 CPUs, an omitted request is zero
			expectedCPUQuota:    0,                                    // default, DRA does not change the behavior when spec limits are omitted
			expectedMemoryLimit: 0,
			expectedHugepages:   map[string]uint64{"2MB": 0},
		},
		{
			name:               "hugepages omitted at container level + pod level limits set + DRA allocations",
			draNodeAllocatable: true,
			podLevelResources:  true,
			podLimits:          v1.ResourceList{"hugepages-2Mi": resource.MustParse("4Mi")},
			extraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{"hugepages-2Mi": resource.MustParse("2Mi")},
					Limits:        v1.ResourceList{"hugepages-2Mi": resource.MustParse("2Mi")},
				},
				{
					ContainerName: "c1",
					Limits:        v1.ResourceList{"hugepages-2Mi": resource.MustParse("2Mi")},
				},
			},
			expectedCPUShares:   int64(cm.MilliCPUToShares(0)),
			expectedCPUQuota:    0,
			expectedMemoryLimit: 0,
			expectedHugepages:   map[string]uint64{"2MB": uint64(4 * Mi)}, // inherits pod spec 4Mi
		},
		{
			name:               "hugepages omitted at pod and container level + pod level cpu/memory limits set + DRA allocations",
			draNodeAllocatable: true,
			podLevelResources:  true,
			podLimits:          v1.ResourceList{v1.ResourceCPU: resource.MustParse("4"), v1.ResourceMemory: resource.MustParse("1Gi")},
			extraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{"hugepages-2Mi": resource.MustParse("2Mi")},
					Limits:        v1.ResourceList{"hugepages-2Mi": resource.MustParse("2Mi")},
				},
				{
					ContainerName: "c1",
					Limits:        v1.ResourceList{"hugepages-2Mi": resource.MustParse("2Mi")},
				},
			},
			expectedCPUShares:   int64(cm.MilliCPUToShares(4 * 1000)),
			expectedCPUQuota:    cm.MilliCPUToQuota(4*1000, cm.QuotaPeriod),
			expectedMemoryLimit: 1 * Gi,
			expectedHugepages:   map[string]uint64{"2MB": uint64(2 * Mi)}, // pod level has no hugepage limit to inherit, so the DRA allocation must be set to allow allocation
		},
		{
			name:               "hugepages at pod level + container level + DRA allocations",
			draNodeAllocatable: true,
			podLevelResources:  true,
			podLimits:          v1.ResourceList{"hugepages-2Mi": resource.MustParse("4Mi")},
			containerLimits:    v1.ResourceList{"hugepages-2Mi": resource.MustParse("2Mi")},
			extraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{"hugepages-2Mi": resource.MustParse("1Mi")},
					Limits:        v1.ResourceList{"hugepages-2Mi": resource.MustParse("1Mi")},
				},
				{
					ContainerName: "c1",
					Limits:        v1.ResourceList{"hugepages-2Mi": resource.MustParse("1Mi")},
				},
			},
			expectedCPUShares:   int64(cm.MilliCPUToShares(0)),
			expectedCPUQuota:    0,
			expectedMemoryLimit: 0,
			expectedHugepages:   map[string]uint64{"2MB": uint64((2 + 1) * Mi)}, // spec 2Mi + DRA 1Mi
		},
		{
			name:               "hugepages omitted at pod and container level + DRA allocations",
			draNodeAllocatable: true,
			extraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{"hugepages-2Mi": resource.MustParse("2Mi")},
					Limits:        v1.ResourceList{"hugepages-2Mi": resource.MustParse("2Mi")},
				},
				{
					ContainerName: "c1",
					Limits:        v1.ResourceList{"hugepages-2Mi": resource.MustParse("2Mi")},
				},
			},
			expectedCPUShares:   int64(cm.MilliCPUToShares(0)),
			expectedCPUQuota:    0,
			expectedMemoryLimit: 0,
			expectedHugepages:   map[string]uint64{"2MB": uint64(2 * Mi)}, // gets DRA 2Mi even though hugepage limit is missing in spec. This is to allow allocation.
		},
		{
			name:               "DRA allocations not added to container cgroup limits when container limits are omitted in the original spec, even when actuated values are different after resize",
			draNodeAllocatable: true,
			podLevelResources:  true,
			podLimits:          v1.ResourceList{v1.ResourceCPU: resource.MustParse("4"), v1.ResourceMemory: resource.MustParse("1Gi")},
			containerLimits:    nil, // Omitted in original spec
			actuatedContainerLimits: v1.ResourceList{ // Set to pod level values in the actuated state
				v1.ResourceCPU:    resource.MustParse("4"),
				v1.ResourceMemory: resource.MustParse("1Gi"),
			},
			extraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("300Mi"), "hugepages-2Mi": resource.MustParse("2Mi")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("300Mi"), "hugepages-2Mi": resource.MustParse("2Mi")},
				},
				{
					ContainerName: "c1",
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("300Mi"), "hugepages-2Mi": resource.MustParse("2Mi")},
				},
			},
			expectedCPUShares:   int64(cm.MilliCPUToShares(4 * 1000)),
			expectedCPUQuota:    cm.MilliCPUToQuota(4*1000, cm.QuotaPeriod), // pod spec 4 CPUs (DRA is not added because limits were originally omitted in container spec)
			expectedMemoryLimit: 1 * Gi,                                     // pod spec 1Gi (DRA is not added because limits were originally omitted in container spec)
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if !tc.podLevelResources {
				featuregatetesting.SetFeatureGateEmulationVersionDuringTest(t, utilfeature.DefaultFeatureGate, version.MustParse("1.37"))
			}
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DRANodeAllocatableResources, tc.draNodeAllocatable)
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.PodLevelResources, tc.podLevelResources)

			pod := &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID:       "12345678",
					Name:      "foo",
					Namespace: "bar",
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name:  "c1",
							Image: "busybox",
							Resources: v1.ResourceRequirements{
								Requests: tc.containerRequests,
								Limits:   tc.containerLimits,
							},
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: tc.extraNodeAllocatableResources,
				},
			}

			if tc.podLevelResources {
				pod.Spec.Resources = &v1.ResourceRequirements{
					Limits:   tc.podLimits,
					Requests: tc.podRequests,
				}
			}

			setCgroupVersionDuringTest(cgroupV2)
			m.getSwapControllerAvailable = func() bool { return false }
			m.singleProcessOOMKill = new(false)

			containerArg := &pod.Spec.Containers[0]
			if tc.actuatedContainerLimits != nil || tc.backfilledContainerRequests != nil {
				containerArg = containerArg.DeepCopy()
				if tc.actuatedContainerLimits != nil {
					containerArg.Resources.Limits = tc.actuatedContainerLimits
				}
				if tc.backfilledContainerRequests != nil {
					containerArg.Resources.Requests = tc.backfilledContainerRequests
				}
			}
			resources := m.generateLinuxContainerResources(tCtx, pod, containerArg, false)

			assert.Equal(t, tc.expectedCPUShares, resources.CpuShares)
			assert.Equal(t, tc.expectedCPUQuota, resources.CpuQuota)
			assert.Equal(t, tc.expectedMemoryLimit, resources.MemoryLimitInBytes)

			supportedSizes := make(map[string]bool)
			for _, size := range libcontainercgroups.HugePageSizes() {
				supportedSizes[size] = true
			}

			for pageSize, expectedLimit := range tc.expectedHugepages {
				if !supportedSizes[pageSize] {
					t.Logf("Skipping assertion for unsupported hugepage size %q on this machine", pageSize)
					continue
				}
				var actualLimit uint64
				found := false
				for _, limit := range resources.HugepageLimits {
					if limit.PageSize == pageSize {
						actualLimit = limit.Limit
						found = true
						break
					}
				}
				assert.True(t, found, "Expected page size %q not found in hugepage limits", pageSize)
				assert.Equal(t, expectedLimit, actualLimit, "Page size %q limit mismatch", pageSize)
			}
		})
	}
}

func TestGetContainerSwapBehavior(t *testing.T) {
	tCtx := ktesting.Init(t)
	_, _, m, err := createTestRuntimeManager(tCtx)
	require.NoError(t, err)
	pod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			UID:       "12345678",
			Name:      "foo",
			Namespace: "bar",
		},
		Spec: v1.PodSpec{
			Containers: []v1.Container{
				{
					Name: "c1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
						Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
					},
				},
			},
		},
		Status: v1.PodStatus{},
	}
	tests := []struct {
		name                      string
		configuredMemorySwap      types.SwapBehavior
		isSwapControllerAvailable bool
		cgroupVersion             CgroupVersion
		isCriticalPod             bool
		qosClass                  v1.PodQOSClass
		containerResourceOverride func(container *v1.Container)
		expected                  types.SwapBehavior
	}{
		{
			name:                 "NoSwap, user set NoSwap behavior",
			configuredMemorySwap: types.NoSwap,
			expected:             types.NoSwap,
		},
		{
			name:                      "NoSwap, swap controller unavailable",
			configuredMemorySwap:      types.LimitedSwap,
			isSwapControllerAvailable: false,
			expected:                  types.NoSwap,
		},
		{
			name:                      "NoSwap, cgroup v1",
			configuredMemorySwap:      types.LimitedSwap,
			isSwapControllerAvailable: true,
			cgroupVersion:             cgroupV1,
			expected:                  types.NoSwap,
		},
		{
			name:                      "NoSwap, qos is Best-Effort",
			configuredMemorySwap:      types.LimitedSwap,
			isSwapControllerAvailable: true,
			cgroupVersion:             cgroupV2,
			qosClass:                  v1.PodQOSBestEffort,
			expected:                  types.NoSwap,
		},
		{
			name:                      "NoSwap, qos is Guaranteed",
			configuredMemorySwap:      types.LimitedSwap,
			isSwapControllerAvailable: true,
			cgroupVersion:             cgroupV2,
			qosClass:                  v1.PodQOSGuaranteed,
			expected:                  types.NoSwap,
		},
		{
			name:                      "NoSwap, zero memory",
			configuredMemorySwap:      types.LimitedSwap,
			isSwapControllerAvailable: true,
			cgroupVersion:             cgroupV2,
			qosClass:                  v1.PodQOSBurstable,
			containerResourceOverride: func(c *v1.Container) {
				c.Resources.Requests = v1.ResourceList{
					v1.ResourceMemory: resource.MustParse("0"),
				}
				c.Resources.Limits = v1.ResourceList{
					v1.ResourceMemory: resource.MustParse("0"),
				}
			},
			expected: types.NoSwap,
		},
		{
			name:                      "NoSwap, memory request equal to limit",
			configuredMemorySwap:      types.LimitedSwap,
			isSwapControllerAvailable: true,
			cgroupVersion:             cgroupV2,
			qosClass:                  v1.PodQOSBurstable,
			containerResourceOverride: func(c *v1.Container) {
				c.Resources.Requests = v1.ResourceList{
					v1.ResourceMemory: resource.MustParse("100Mi"),
				}
				c.Resources.Limits = v1.ResourceList{
					v1.ResourceMemory: resource.MustParse("100Mi"),
				}
			},
			expected: types.NoSwap,
		},
		{
			name:                      "LimitedSwap, cgroup v2",
			configuredMemorySwap:      types.LimitedSwap,
			isSwapControllerAvailable: true,
			cgroupVersion:             cgroupV2,
			qosClass:                  v1.PodQOSBurstable,
			expected:                  types.LimitedSwap,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m.memorySwapBehavior = string(tt.configuredMemorySwap)
			setCgroupVersionDuringTest(tt.cgroupVersion)
			m.getSwapControllerAvailable = func() bool { return tt.isSwapControllerAvailable }
			testpod := pod.DeepCopy()
			testpod.Status.QOSClass = tt.qosClass
			if tt.containerResourceOverride != nil {
				tt.containerResourceOverride(&testpod.Spec.Containers[0])
			}
			assert.Equal(t, tt.expected, m.GetContainerSwapBehavior(testpod, &testpod.Spec.Containers[0]))
		})
	}
}

func TestGenerateLinuxContainerResourcesWithSwap(t *testing.T) {
	tCtx := ktesting.Init(t)
	_, _, m, err := createTestRuntimeManager(tCtx)
	assert.NoError(t, err)
	m.machineInfo.MemoryCapacity = 42949672960 // 40Gb == 40 * 1024^3
	m.machineInfo.SwapCapacity = 5368709120    // 5Gb == 5 * 1024^3

	pod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			UID:       "12345678",
			Name:      "foo",
			Namespace: "bar",
		},
		Spec: v1.PodSpec{
			Containers: []v1.Container{
				{
					Name: "c1",
				},
				{
					Name: "c2",
				},
			},
		},
		Status: v1.PodStatus{},
	}

	expectSwapDisabled := func(cgroupVersion CgroupVersion, resources ...*runtimeapi.LinuxContainerResources) {
		const msg = "container is expected to not have swap configured"

		for _, r := range resources {
			switch cgroupVersion {
			case cgroupV1:
				assert.Equal(t, int64(0), r.MemorySwapLimitInBytes, msg)
			case cgroupV2:
				assert.NotContains(t, r.Unified, cm.Cgroup2MaxSwapFilename, msg)
			}
		}
	}

	expectNoSwap := func(cgroupVersion CgroupVersion, resources ...*runtimeapi.LinuxContainerResources) {
		const msg = "container is expected to not have swap access"

		for _, r := range resources {
			switch cgroupVersion {
			case cgroupV1:
				assert.Equal(t, r.MemoryLimitInBytes, r.MemorySwapLimitInBytes, msg)
			case cgroupV2:
				assert.Equal(t, "0", r.Unified[cm.Cgroup2MaxSwapFilename], msg)
			}
		}
	}

	expectSwap := func(cgroupVersion CgroupVersion, swapBytesExpected int64, resources *runtimeapi.LinuxContainerResources) {
		msg := fmt.Sprintf("container swap is expected to be limited by %d bytes", swapBytesExpected)

		switch cgroupVersion {
		case cgroupV1:
			assert.Equal(t, resources.MemoryLimitInBytes+swapBytesExpected, resources.MemorySwapLimitInBytes, msg)
		case cgroupV2:
			assert.Equal(t, fmt.Sprintf("%d", swapBytesExpected), resources.Unified[cm.Cgroup2MaxSwapFilename], msg)
		}
	}

	calcSwapForBurstablePods := func(containerMemoryRequest int64) int64 {
		swapSize, err := cm.CalcSwapForBurstablePods(containerMemoryRequest, int64(m.machineInfo.MemoryCapacity), int64(m.machineInfo.SwapCapacity))
		assert.NoError(t, err)

		return swapSize
	}

	for _, tc := range []struct {
		name                        string
		cgroupVersion               CgroupVersion
		qosClass                    v1.PodQOSClass
		swapDisabledOnNode          bool
		swapBehavior                types.SwapBehavior
		addContainerWithoutRequests bool
		addGuaranteedContainer      bool
		isCriticalPod               bool
	}{
		// With cgroup v1
		{
			name:          "cgroups v1, LimitedSwap, Burstable QoS",
			cgroupVersion: cgroupV1,
			qosClass:      v1.PodQOSBurstable,
			swapBehavior:  types.LimitedSwap,
		},
		{
			name:          "cgroups v1, LimitedSwap, Best-effort QoS",
			cgroupVersion: cgroupV1,
			qosClass:      v1.PodQOSBestEffort,
			swapBehavior:  types.LimitedSwap,
		},

		// With no swapBehavior, NoSwap should be the default
		{
			name:          "With no swapBehavior - NoSwap should be the default",
			cgroupVersion: cgroupV2,
			qosClass:      v1.PodQOSBestEffort,
			swapBehavior:  "",
		},

		// With Guaranteed and Best-effort QoS
		{
			name:          "Best-effort QoS, cgroups v2, NoSwap",
			cgroupVersion: cgroupV2,
			qosClass:      v1.PodQOSBestEffort,
			swapBehavior:  "NoSwap",
		},
		{
			name:          "Best-effort QoS, cgroups v2, LimitedSwap",
			cgroupVersion: cgroupV2,
			qosClass:      v1.PodQOSBurstable,
			swapBehavior:  types.LimitedSwap,
		},
		{
			name:          "Guaranteed QoS, cgroups v2, LimitedSwap",
			cgroupVersion: cgroupV2,
			qosClass:      v1.PodQOSGuaranteed,
			swapBehavior:  types.LimitedSwap,
		},

		// With a "guaranteed" container (when memory requests equal to limits)
		{
			name:                        "Burstable QoS, cgroups v2, LimitedSwap, with a guaranteed container",
			cgroupVersion:               cgroupV2,
			qosClass:                    v1.PodQOSBurstable,
			swapBehavior:                types.LimitedSwap,
			addContainerWithoutRequests: false,
			addGuaranteedContainer:      true,
		},

		// Swap is expected to be allocated
		{
			name:                        "Burstable QoS, cgroups v2, LimitedSwap",
			cgroupVersion:               cgroupV2,
			qosClass:                    v1.PodQOSBurstable,
			swapBehavior:                types.LimitedSwap,
			addContainerWithoutRequests: false,
			addGuaranteedContainer:      false,
		},
		{
			name:                        "Burstable QoS, cgroups v2, LimitedSwap, with a container with no requests",
			cgroupVersion:               cgroupV2,
			qosClass:                    v1.PodQOSBurstable,
			swapBehavior:                types.LimitedSwap,
			addContainerWithoutRequests: true,
			addGuaranteedContainer:      false,
		},
		// All the above examples with Swap disabled on node
		{
			name:               "Swap disabled on node, cgroups v1, LimitedSwap, Burstable QoS",
			swapDisabledOnNode: true,
			cgroupVersion:      cgroupV1,
			qosClass:           v1.PodQOSBurstable,
			swapBehavior:       types.LimitedSwap,
		},
		{
			name:               "Swap disabled on node, cgroups v1, LimitedSwap, Best-effort QoS",
			swapDisabledOnNode: true,
			cgroupVersion:      cgroupV1,
			qosClass:           v1.PodQOSBestEffort,
			swapBehavior:       types.LimitedSwap,
		},

		// With no swapBehavior, NoSwap should be the default
		{
			name:               "Swap disabled on node, With no swapBehavior - NoSwap should be the default",
			swapDisabledOnNode: true,
			cgroupVersion:      cgroupV2,
			qosClass:           v1.PodQOSBestEffort,
			swapBehavior:       "",
		},

		// With Guaranteed and Best-effort QoS
		{
			name:               "Swap disabled on node, Best-effort QoS, cgroups v2, LimitedSwap",
			swapDisabledOnNode: true,
			cgroupVersion:      cgroupV2,
			qosClass:           v1.PodQOSBurstable,
			swapBehavior:       types.LimitedSwap,
		},
		{
			name:               "Swap disabled on node, Guaranteed QoS, cgroups v2, LimitedSwap",
			swapDisabledOnNode: true,
			cgroupVersion:      cgroupV2,
			qosClass:           v1.PodQOSGuaranteed,
			swapBehavior:       types.LimitedSwap,
		},

		// With a "guaranteed" container (when memory requests equal to limits)
		{
			name:                        "Swap disabled on node, Burstable QoS, cgroups v2, LimitedSwap, with a guaranteed container",
			swapDisabledOnNode:          true,
			cgroupVersion:               cgroupV2,
			qosClass:                    v1.PodQOSBurstable,
			swapBehavior:                types.LimitedSwap,
			addContainerWithoutRequests: false,
			addGuaranteedContainer:      true,
		},

		// Swap is expected to be allocated
		{
			name:                        "Swap disabled on node, Burstable QoS, cgroups v2, LimitedSwap",
			swapDisabledOnNode:          true,
			cgroupVersion:               cgroupV2,
			qosClass:                    v1.PodQOSBurstable,
			swapBehavior:                types.LimitedSwap,
			addContainerWithoutRequests: false,
			addGuaranteedContainer:      false,
		},
		{
			name:                        "Swap disabled on node, Burstable QoS, cgroups v2, LimitedSwap, with a container with no requests",
			swapDisabledOnNode:          true,
			cgroupVersion:               cgroupV2,
			qosClass:                    v1.PodQOSBurstable,
			swapBehavior:                types.LimitedSwap,
			addContainerWithoutRequests: true,
			addGuaranteedContainer:      false,
		},

		// When the pod is considered critical, disallow swap access
		{
			name:          "Best-effort QoS, cgroups v2, LimitedSwap, critical pod",
			cgroupVersion: cgroupV2,
			qosClass:      v1.PodQOSBurstable,
			swapBehavior:  types.LimitedSwap,
			isCriticalPod: true,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			setCgroupVersionDuringTest(tc.cgroupVersion)
			m.getSwapControllerAvailable = func() bool { return !tc.swapDisabledOnNode }
			m.memorySwapBehavior = string(tc.swapBehavior)

			var resourceReqsC1, resourceReqsC2 v1.ResourceRequirements
			switch tc.qosClass {
			case v1.PodQOSBurstable:
				resourceReqsC1 = v1.ResourceRequirements{
					Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
				}

				if !tc.addContainerWithoutRequests {
					resourceReqsC2 = v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
					}

					if tc.addGuaranteedContainer {
						resourceReqsC2.Limits = v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")}
					}
				}
			case v1.PodQOSGuaranteed:
				resourceReqsC1 = v1.ResourceRequirements{
					Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi"), v1.ResourceCPU: resource.MustParse("1")},
					Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi"), v1.ResourceCPU: resource.MustParse("1")},
				}
				resourceReqsC2 = v1.ResourceRequirements{
					Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi"), v1.ResourceCPU: resource.MustParse("1")},
					Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi"), v1.ResourceCPU: resource.MustParse("1")},
				}
			}
			pod.Spec.Containers[0].Resources = resourceReqsC1
			pod.Spec.Containers[1].Resources = resourceReqsC2

			if tc.isCriticalPod {
				pod.Spec.Priority = ptr.To(scheduling.SystemCriticalPriority)
				assert.True(t, types.IsCriticalPod(pod), "pod is expected to be critical")
			}

			resourcesC1 := m.generateLinuxContainerResources(tCtx, pod, &pod.Spec.Containers[0], false)
			resourcesC2 := m.generateLinuxContainerResources(tCtx, pod, &pod.Spec.Containers[1], false)

			if tc.swapDisabledOnNode {
				expectSwapDisabled(tc.cgroupVersion, resourcesC1, resourcesC2)
				return
			}

			if tc.isCriticalPod || tc.cgroupVersion == cgroupV1 || (tc.swapBehavior == types.LimitedSwap && tc.qosClass != v1.PodQOSBurstable) {
				expectNoSwap(tc.cgroupVersion, resourcesC1, resourcesC2)
				return
			}

			if tc.swapBehavior == types.NoSwap || tc.swapBehavior == "" {
				expectNoSwap(tc.cgroupVersion, resourcesC1, resourcesC2)
				return
			}

			c1ExpectedSwap := calcSwapForBurstablePods(resourceReqsC1.Requests.Memory().Value())
			c2ExpectedSwap := int64(0)
			if !tc.addContainerWithoutRequests && !tc.addGuaranteedContainer {
				c2ExpectedSwap = calcSwapForBurstablePods(resourceReqsC2.Requests.Memory().Value())
			}

			expectSwap(tc.cgroupVersion, c1ExpectedSwap, resourcesC1)
			expectSwap(tc.cgroupVersion, c2ExpectedSwap, resourcesC2)
		})
	}
}

func TestGenerateLinuxContainerResourcesWithPodLevelSwap(t *testing.T) {
	tCtx := ktesting.Init(t)
	_, _, m, err := createTestRuntimeManager(tCtx)
	require.NoError(t, err)
	m.machineInfo.MemoryCapacity = 42949672960 // 40Gi
	m.machineInfo.SwapCapacity = 5368709120    // 5Gi

	swapForReq := func(req string) string {
		q := resource.MustParse(req)
		swapBytes, err := cm.CalcSwapForBurstablePods(q.Value(), int64(m.machineInfo.MemoryCapacity), int64(m.machineInfo.SwapCapacity))
		require.NoError(t, err)
		return strconv.FormatInt(swapBytes, 10)
	}

	tests := []struct {
		name               string
		plrEnabled         bool
		swapBehavior       types.SwapBehavior
		cgroupVersion      CgroupVersion
		swapDisabledOnNode bool
		pod                *v1.Pod
		expectedBehavior   map[string]types.SwapBehavior
		expectedSwapMax    map[string]string
	}{
		{
			name:          "Case 1a: pod-level resources only (req < lim) sets container memory.swap.max to max",
			plrEnabled:    true,
			swapBehavior:  types.LimitedSwap,
			cgroupVersion: cgroupV2,
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{UID: "plr-case1a", Name: "pod", Namespace: "ns"},
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
						Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("4Gi")},
					},
					Containers: []v1.Container{{Name: "c1"}, {Name: "c2"}},
				},
			},
			expectedBehavior: map[string]types.SwapBehavior{
				"c1": types.LimitedSwap,
				"c2": types.LimitedSwap,
			},
			expectedSwapMax: map[string]string{
				"c1": cm.Cgroup2MaxSwapLimit,
				"c2": cm.Cgroup2MaxSwapLimit,
			},
		},
		{
			name:          "Case 1b: pod-level memory request only (no memory limit) sets container memory.swap.max to max",
			plrEnabled:    true,
			swapBehavior:  types.LimitedSwap,
			cgroupVersion: cgroupV2,
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{UID: "plr-case1b", Name: "pod", Namespace: "ns"},
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
					},
					Containers: []v1.Container{{Name: "c1"}},
				},
			},
			expectedBehavior: map[string]types.SwapBehavior{
				"c1": types.LimitedSwap,
			},
			expectedSwapMax: map[string]string{
				"c1": cm.Cgroup2MaxSwapLimit,
			},
		},
		{
			name:          "Case 2: mixed pod with sum of container requests < pod request",
			plrEnabled:    true,
			swapBehavior:  types.LimitedSwap,
			cgroupVersion: cgroupV2,
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{UID: "plr-case2", Name: "pod", Namespace: "ns"},
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("4Gi")},
						Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("8Gi")},
					},
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
								Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("3Gi")},
							},
						},
						{Name: "c2"},
						{
							Name: "c3",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
							},
						},
					},
				},
			},
			expectedBehavior: map[string]types.SwapBehavior{
				"c1": types.LimitedSwap,
				"c2": types.LimitedSwap,
				"c3": types.LimitedSwap,
			},
			expectedSwapMax: map[string]string{
				"c1": swapForReq("2Gi"),
				"c2": cm.Cgroup2MaxSwapLimit,
				"c3": swapForReq("1Gi"),
			},
		},
		{
			name:          "Case 3: mixed pod with sum of container requests == pod request",
			plrEnabled:    true,
			swapBehavior:  types.LimitedSwap,
			cgroupVersion: cgroupV2,
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{UID: "plr-case3", Name: "pod", Namespace: "ns"},
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("4Gi")},
						Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("8Gi")},
					},
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("4Gi")},
								Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("6Gi")},
							},
						},
						{Name: "c2"},
					},
				},
			},
			expectedBehavior: map[string]types.SwapBehavior{
				"c1": types.LimitedSwap,
				"c2": types.LimitedSwap,
			},
			expectedSwapMax: map[string]string{
				"c1": swapForReq("4Gi"),
				"c2": cm.Cgroup2MaxSwapLimit,
			},
		},
		{
			name:          "Case 4: container opt-out (request == limit or un-defaulted limit only) inside eligible pod",
			plrEnabled:    true,
			swapBehavior:  types.LimitedSwap,
			cgroupVersion: cgroupV2,
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{UID: "plr-case4", Name: "pod", Namespace: "ns"},
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("6Gi")},
						Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("10Gi")},
					},
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
								Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
							},
						},
						{
							Name: "c2-limit-only",
							Resources: v1.ResourceRequirements{
								Limits: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
							},
						},
						{Name: "c3"},
					},
				},
			},
			expectedBehavior: map[string]types.SwapBehavior{
				"c1":            types.NoSwap,
				"c2-limit-only": types.NoSwap,
				"c3":            types.LimitedSwap,
			},
			expectedSwapMax: map[string]string{
				"c1":            "0",
				"c2-limit-only": "0",
				"c3":            cm.Cgroup2MaxSwapLimit,
			},
		},
		{
			name:          "Case 5: regular, sidecar, init, and ephemeral containers",
			plrEnabled:    true,
			swapBehavior:  types.LimitedSwap,
			cgroupVersion: cgroupV2,
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{UID: "plr-case5", Name: "pod", Namespace: "ns"},
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("4Gi")},
						Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("8Gi")},
					},
					InitContainers: []v1.Container{
						{
							Name: "init-no-res",
						},
						{
							Name: "init-burstable",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("512Mi")},
								Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
							},
						},
						{
							Name: "init-guaranteed",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
								Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
							},
						},
						{
							Name:          "sidecar-burstable",
							RestartPolicy: ptr.To(v1.ContainerRestartPolicyAlways),
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
								Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
							},
						},
						{
							Name:          "sidecar-no-res",
							RestartPolicy: ptr.To(v1.ContainerRestartPolicyAlways),
						},
						{
							Name:          "sidecar-guaranteed",
							RestartPolicy: ptr.To(v1.ContainerRestartPolicyAlways),
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
								Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
							},
						},
					},
					Containers: []v1.Container{
						{Name: "app"},
					},
					EphemeralContainers: []v1.EphemeralContainer{
						{
							EphemeralContainerCommon: v1.EphemeralContainerCommon{
								Name: "debugger",
							},
						},
					},
				},
			},
			expectedBehavior: map[string]types.SwapBehavior{
				"init-no-res":        types.LimitedSwap,
				"init-burstable":     types.LimitedSwap,
				"init-guaranteed":    types.NoSwap,
				"sidecar-burstable":  types.LimitedSwap,
				"sidecar-no-res":     types.LimitedSwap,
				"sidecar-guaranteed": types.NoSwap,
				"app":                types.LimitedSwap,
				"debugger":           types.NoSwap,
			},
			expectedSwapMax: map[string]string{
				"init-no-res":        cm.Cgroup2MaxSwapLimit,
				"init-burstable":     swapForReq("512Mi"),
				"init-guaranteed":    "0",
				"sidecar-burstable":  swapForReq("1Gi"),
				"sidecar-no-res":     cm.Cgroup2MaxSwapLimit,
				"sidecar-guaranteed": "0",
				"app":                cm.Cgroup2MaxSwapLimit,
				"debugger":           "0",
			},
		},
		{
			name:          "Case 6: Burstable pod with CPU req < lim and PodMemoryRequest == PodMemoryLimit disables swap",
			plrEnabled:    true,
			swapBehavior:  types.LimitedSwap,
			cgroupVersion: cgroupV2,
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{UID: "plr-case6", Name: "pod", Namespace: "ns"},
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("1"),
							v1.ResourceMemory: resource.MustParse("4Gi"),
						},
						Limits: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("2"),
							v1.ResourceMemory: resource.MustParse("4Gi"),
						},
					},
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
								Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
							},
						},
						{Name: "c2"},
					},
				},
			},
			expectedBehavior: map[string]types.SwapBehavior{
				"c1": types.NoSwap,
				"c2": types.NoSwap,
			},
			expectedSwapMax: map[string]string{
				"c1": "0",
				"c2": "0",
			},
		},
		{
			name:          "pod-level CPU only with no memory anywhere disables swap on all containers",
			plrEnabled:    true,
			swapBehavior:  types.LimitedSwap,
			cgroupVersion: cgroupV2,
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{UID: "plr-cpu-no-mem", Name: "pod", Namespace: "ns"},
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("500m")},
						Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
					},
					Containers: []v1.Container{{Name: "c1"}, {Name: "c2"}},
				},
			},
			expectedBehavior: map[string]types.SwapBehavior{
				"c1": types.NoSwap,
				"c2": types.NoSwap,
			},
			expectedSwapMax: map[string]string{
				"c1": "0",
				"c2": "0",
			},
		},
		{
			name:          "pod-level CPU with container c1 req < lim and c2 unbounded sets c2 to max",
			plrEnabled:    true,
			swapBehavior:  types.LimitedSwap,
			cgroupVersion: cgroupV2,
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{UID: "plr-cpu-ctr-mem-defaulted", Name: "pod", Namespace: "ns"},
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("500m"),
							v1.ResourceMemory: resource.MustParse("1Gi"),
						},
						Limits: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
					},
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
								Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
							},
						},
						{Name: "c2"},
					},
				},
			},
			expectedBehavior: map[string]types.SwapBehavior{
				"c1": types.LimitedSwap,
				"c2": types.LimitedSwap,
			},
			expectedSwapMax: map[string]string{
				"c1": swapForReq("1Gi"),
				"c2": cm.Cgroup2MaxSwapLimit,
			},
		},
		{
			name:          "pod-level CPU (no pod memory request) with c1 req == lim and c2 unbounded sets both to 0",
			plrEnabled:    true,
			swapBehavior:  types.LimitedSwap,
			cgroupVersion: cgroupV2,
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{UID: "plr-cpu-c1-guar-c2-unbounded", Name: "pod", Namespace: "ns"},
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("500m")},
						Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
					},
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
								Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
							},
						},
						{Name: "c2"},
					},
				},
			},
			expectedBehavior: map[string]types.SwapBehavior{
				"c1": types.NoSwap,
				"c2": types.NoSwap,
			},
			expectedSwapMax: map[string]string{
				"c1": "0",
				"c2": "0",
			},
		},
		{
			name:          "pod-level CPU with single container req == lim sets container to 0",
			plrEnabled:    true,
			swapBehavior:  types.LimitedSwap,
			cgroupVersion: cgroupV2,
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{UID: "plr-cpu-c1-guar-only", Name: "pod", Namespace: "ns"},
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("500m")},
						Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
					},
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
								Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
							},
						},
					},
				},
			},
			expectedBehavior: map[string]types.SwapBehavior{
				"c1": types.NoSwap,
			},
			expectedSwapMax: map[string]string{
				"c1": "0",
			},
		},
		{
			name:          "container-only pod (pod.spec.resources unset) preserves KEP-2400 behavior with c2 at 0",
			plrEnabled:    true,
			swapBehavior:  types.LimitedSwap,
			cgroupVersion: cgroupV2,
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{UID: "ctr-only-burstable", Name: "pod", Namespace: "ns"},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
								Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
							},
						},
						{Name: "c2"},
					},
				},
			},
			expectedBehavior: map[string]types.SwapBehavior{
				"c1": types.LimitedSwap,
				"c2": types.NoSwap,
			},
			expectedSwapMax: map[string]string{
				"c1": swapForReq("1Gi"),
				"c2": "0",
			},
		},
		{
			name:          "container-only pod with larger Guaranteed init container preserves Burstable app swap",
			plrEnabled:    true,
			swapBehavior:  types.LimitedSwap,
			cgroupVersion: cgroupV2,
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{UID: "ctr-only-guar-init", Name: "pod", Namespace: "ns"},
				Spec: v1.PodSpec{
					InitContainers: []v1.Container{
						{
							Name: "init1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
								Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
							},
						},
					},
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
								Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
							},
						},
					},
				},
			},
			expectedBehavior: map[string]types.SwapBehavior{
				"init1": types.NoSwap,
				"c1":    types.LimitedSwap,
			},
			expectedSwapMax: map[string]string{
				"init1": "0",
				"c1":    swapForReq("1Gi"),
			},
		},
		{
			name:          "critical Burstable pod with pod-level resources disables swap",
			plrEnabled:    true,
			swapBehavior:  types.LimitedSwap,
			cgroupVersion: cgroupV2,
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{UID: "plr-critical", Name: "pod", Namespace: "ns"},
				Spec: v1.PodSpec{
					Priority: new(int32(2000001000)),
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
						Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("4Gi")},
					},
					Containers: []v1.Container{{Name: "c1"}},
				},
			},
			expectedBehavior: map[string]types.SwapBehavior{
				"c1": types.NoSwap,
			},
			expectedSwapMax: map[string]string{
				"c1": "0",
			},
		},
		{
			name:          "NoSwap sets all containers to 0 even when pod-level memory request < limit",
			plrEnabled:    true,
			swapBehavior:  types.NoSwap,
			cgroupVersion: cgroupV2,
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{UID: "plr-noswap", Name: "pod", Namespace: "ns"},
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
						Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("4Gi")},
					},
					Containers: []v1.Container{{Name: "c1"}},
				},
			},
			expectedBehavior: map[string]types.SwapBehavior{
				"c1": types.NoSwap,
			},
			expectedSwapMax: map[string]string{
				"c1": "0",
			},
		},
		{
			name:               "swap controller unavailable on node falls back to NoSwap without Unified swap entry",
			plrEnabled:         true,
			swapBehavior:       types.LimitedSwap,
			cgroupVersion:      cgroupV2,
			swapDisabledOnNode: true,
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{UID: "plr-no-swap-ctrl", Name: "pod", Namespace: "ns"},
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
						Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("4Gi")},
					},
					Containers: []v1.Container{{Name: "c1"}},
				},
			},
			expectedBehavior: map[string]types.SwapBehavior{
				"c1": types.NoSwap,
			},
			expectedSwapMax: map[string]string{
				"c1": "",
			},
		},
		{
			name:          "cgroup v1 falls back to NoSwap without Unified swap entry",
			plrEnabled:    true,
			swapBehavior:  types.LimitedSwap,
			cgroupVersion: cgroupV1,
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{UID: "plr-cgroupv1", Name: "pod", Namespace: "ns"},
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
						Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("4Gi")},
					},
					Containers: []v1.Container{{Name: "c1"}},
				},
			},
			expectedBehavior: map[string]types.SwapBehavior{
				"c1": types.NoSwap,
			},
			expectedSwapMax: map[string]string{
				"c1": "",
			},
		},
		{
			name:          "PodLevelResources gate disabled falls back to container-level KEP-2400 behavior",
			plrEnabled:    false,
			swapBehavior:  types.LimitedSwap,
			cgroupVersion: cgroupV2,
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{UID: "plr-disabled", Name: "pod", Namespace: "ns"},
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
						Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("4Gi")},
					},
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
								Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
							},
						},
						{Name: "c2"},
					},
				},
			},
			expectedBehavior: map[string]types.SwapBehavior{
				"c1": types.LimitedSwap,
				"c2": types.NoSwap,
			},
			expectedSwapMax: map[string]string{
				"c1": swapForReq("1Gi"),
				"c2": "0",
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if !tc.plrEnabled {
				featuregatetesting.SetFeatureGateEmulationVersionDuringTest(t, utilfeature.DefaultFeatureGate, version.MustParse("1.37"))
			}
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.PodLevelResources, tc.plrEnabled)
			setCgroupVersionDuringTest(tc.cgroupVersion)
			m.getSwapControllerAvailable = func() bool { return !tc.swapDisabledOnNode }
			m.memorySwapBehavior = string(tc.swapBehavior)

			checkContainer := func(ctr *v1.Container) {
				require.Equal(t, tc.expectedBehavior[ctr.Name], m.GetContainerSwapBehavior(tc.pod, ctr), "GetContainerSwapBehavior(%s)", ctr.Name)
				lcr := m.generateLinuxContainerResources(tCtx, tc.pod, ctr, false)
				require.Equal(t, tc.expectedSwapMax[ctr.Name], lcr.Unified[cm.Cgroup2MaxSwapFilename], "memory.swap.max(%s)", ctr.Name)

				// Also verify that a synthetic resize container copy (where updatePodContainerResources
				// populates an omitted container memory limit from pod.Spec.Resources.Limits[memory])
				// produces the exact same swap behavior and memory.swap.max value.
				if tc.plrEnabled && tc.pod.Spec.Resources != nil &&
					!tc.pod.Spec.Resources.Limits.Memory().IsZero() &&
					ctr.Resources.Limits.Memory().IsZero() {
					resizedCtr := ctr.DeepCopy()
					if resizedCtr.Resources.Limits == nil {
						resizedCtr.Resources.Limits = v1.ResourceList{}
					}
					if resizedCtr.Resources.Requests == nil {
						resizedCtr.Resources.Requests = v1.ResourceList{}
					}
					resizedCtr.Resources.Limits[v1.ResourceMemory] = *tc.pod.Spec.Resources.Limits.Memory()
					resizedCtr.Resources.Requests[v1.ResourceMemory] = *resource.NewQuantity(ctr.Resources.Requests.Memory().Value(), resource.BinarySI)
					require.Equal(t, tc.expectedBehavior[ctr.Name], m.GetContainerSwapBehavior(tc.pod, resizedCtr), "GetContainerSwapBehavior(resized %s)", ctr.Name)
					resizedLcr := m.generateLinuxContainerResources(tCtx, tc.pod, resizedCtr, false)
					require.Equal(t, tc.expectedSwapMax[ctr.Name], resizedLcr.Unified[cm.Cgroup2MaxSwapFilename], "memory.swap.max(resized %s)", ctr.Name)
				}
			}

			for i := range tc.pod.Spec.InitContainers {
				checkContainer(&tc.pod.Spec.InitContainers[i])
			}
			for i := range tc.pod.Spec.Containers {
				checkContainer(&tc.pod.Spec.Containers[i])
			}
			for i := range tc.pod.Spec.EphemeralContainers {
				ec := (*v1.Container)(&tc.pod.Spec.EphemeralContainers[i].EphemeralContainerCommon)
				checkContainer(ec)
			}
		})
	}
}

func TestGenerateUpdatePodSandboxResourcesRequest(t *testing.T) {
	tCtx := ktesting.Init(t)
	_, _, m, err := createTestRuntimeManager(tCtx)
	require.NoError(t, err)

	podRequestCPU := resource.MustParse("400m")
	podLimitCPU := resource.MustParse("800m")
	podRequestMemory := resource.MustParse("128Mi")
	podLimitMemory := resource.MustParse("256Mi")
	podOverheadCPU := resource.MustParse("100m")
	podOverheadMemory := resource.MustParse("64Mi")
	enforceCPULimits := true
	m.cpuCFSQuota = true

	for _, tc := range []struct {
		name             string
		qosClass         v1.PodQOSClass
		pod              *v1.Pod
		sandboxID        string
		enforceCPULimits bool
	}{
		// Best effort pod (no resources defined)
		{
			name:             "Best effort",
			qosClass:         v1.PodQOSBestEffort,
			enforceCPULimits: enforceCPULimits,
			sandboxID:        "1",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "foo",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{},
								Limits:   v1.ResourceList{},
							},
						},
					},
					Overhead: v1.ResourceList{},
				},
			},
		},
		{
			name:             "Best effort with overhead",
			qosClass:         v1.PodQOSBestEffort,
			enforceCPULimits: enforceCPULimits,
			sandboxID:        "2",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "foo",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{},
								Limits:   v1.ResourceList{},
							},
						},
					},
					Overhead: v1.ResourceList{
						v1.ResourceCPU:    podOverheadCPU,
						v1.ResourceMemory: podOverheadMemory,
					},
				},
			},
		},
		// Guaranteed pod
		{
			name:             "Guaranteed",
			qosClass:         v1.PodQOSGuaranteed,
			enforceCPULimits: enforceCPULimits,
			sandboxID:        "3",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "foo",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    podRequestCPU,
									v1.ResourceMemory: podLimitMemory,
								},
								Limits: v1.ResourceList{
									v1.ResourceCPU:    podRequestCPU,
									v1.ResourceMemory: podLimitMemory,
								},
							},
						},
					},
				},
			},
		},
		{
			name:             "Guaranteed with overhead",
			qosClass:         v1.PodQOSGuaranteed,
			enforceCPULimits: enforceCPULimits,
			sandboxID:        "4",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "foo",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    podRequestCPU,
									v1.ResourceMemory: podLimitMemory,
								},
								Limits: v1.ResourceList{
									v1.ResourceCPU:    podRequestCPU,
									v1.ResourceMemory: podLimitMemory,
								},
							},
						},
					},
					Overhead: v1.ResourceList{
						v1.ResourceCPU:    podOverheadCPU,
						v1.ResourceMemory: podOverheadMemory,
					},
				},
			},
		},
		// Burstable pods that leave some resources unspecified (e.g. only CPU/Mem requests)
		{
			name:             "Burstable only cpu",
			qosClass:         v1.PodQOSBurstable,
			enforceCPULimits: enforceCPULimits,
			sandboxID:        "5",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "foo",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU: podRequestCPU,
								},
								Limits: v1.ResourceList{
									v1.ResourceCPU: podLimitCPU,
								},
							},
						},
					},
				},
			},
		},
		{
			name:             "Burstable only cpu with overhead",
			qosClass:         v1.PodQOSBurstable,
			enforceCPULimits: enforceCPULimits,
			sandboxID:        "6",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "foo",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU: podRequestCPU,
								},
								Limits: v1.ResourceList{
									v1.ResourceCPU: podLimitCPU,
								},
							},
						},
					},
					Overhead: v1.ResourceList{
						v1.ResourceCPU: podOverheadCPU,
					},
				},
			},
		},
		{
			name:             "Burstable only memory",
			qosClass:         v1.PodQOSBurstable,
			enforceCPULimits: enforceCPULimits,
			sandboxID:        "7",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "foo",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceMemory: podRequestMemory,
								},
								Limits: v1.ResourceList{
									v1.ResourceMemory: podLimitMemory,
								},
							},
						},
					},
				},
			},
		},
		{
			name:             "Burstable only memory with overhead",
			qosClass:         v1.PodQOSBurstable,
			enforceCPULimits: enforceCPULimits,
			sandboxID:        "8",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "foo",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceMemory: podRequestMemory,
								},
								Limits: v1.ResourceList{
									v1.ResourceMemory: podLimitMemory,
								},
							},
						},
					},
					Overhead: v1.ResourceList{
						v1.ResourceMemory: podOverheadMemory,
					},
				},
			},
		},
		// With init container
		{
			name:             "Pod with init container",
			qosClass:         v1.PodQOSGuaranteed,
			enforceCPULimits: enforceCPULimits,
			sandboxID:        "9",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					InitContainers: []v1.Container{
						{
							Name: "init",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    podOverheadCPU,
									v1.ResourceMemory: podOverheadMemory,
								},
								Limits: v1.ResourceList{
									v1.ResourceCPU:    podOverheadCPU,
									v1.ResourceMemory: podOverheadMemory,
								},
							},
						},
					},
					Containers: []v1.Container{
						{
							Name: "foo",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    podRequestCPU,
									v1.ResourceMemory: podLimitMemory,
								},
								Limits: v1.ResourceList{
									v1.ResourceCPU:    podRequestCPU,
									v1.ResourceMemory: podLimitMemory,
								},
							},
						},
					},
				},
			},
		},
		{
			name:             "Pod with init container and overhead",
			qosClass:         v1.PodQOSGuaranteed,
			enforceCPULimits: enforceCPULimits,
			sandboxID:        "10",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					InitContainers: []v1.Container{
						{
							Name: "init",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    podOverheadCPU,
									v1.ResourceMemory: podOverheadMemory,
								},
								Limits: v1.ResourceList{
									v1.ResourceCPU:    podOverheadCPU,
									v1.ResourceMemory: podOverheadMemory,
								},
							},
						},
					},
					Containers: []v1.Container{
						{
							Name: "foo",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    podRequestCPU,
									v1.ResourceMemory: podLimitMemory,
								},
								Limits: v1.ResourceList{
									v1.ResourceCPU:    podRequestCPU,
									v1.ResourceMemory: podLimitMemory,
								},
							},
						},
					},
					Overhead: v1.ResourceList{
						v1.ResourceCPU:    podOverheadCPU,
						v1.ResourceMemory: podOverheadMemory,
					},
				},
			},
		},
		// With a sidecar container
		{
			name:             "Pod with sidecar container",
			qosClass:         v1.PodQOSBurstable,
			enforceCPULimits: enforceCPULimits,
			sandboxID:        "11",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "foo",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    podRequestCPU,
									v1.ResourceMemory: podRequestMemory,
								},
								Limits: v1.ResourceList{
									v1.ResourceCPU:    podLimitCPU,
									v1.ResourceMemory: podLimitMemory,
								},
							},
						},
						{
							Name: "bar",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    podRequestCPU,
									v1.ResourceMemory: podRequestMemory,
								},
								Limits: v1.ResourceList{
									v1.ResourceCPU:    podLimitCPU,
									v1.ResourceMemory: podLimitMemory,
								},
							},
						},
					},
				},
			},
		},
		{
			name:             "Pod with sidecar container and overhead",
			qosClass:         v1.PodQOSBurstable,
			enforceCPULimits: enforceCPULimits,
			sandboxID:        "11",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "foo",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    podRequestCPU,
									v1.ResourceMemory: podRequestMemory,
								},
								Limits: v1.ResourceList{
									v1.ResourceCPU:    podLimitCPU,
									v1.ResourceMemory: podLimitMemory,
								},
							},
						},
						{
							Name: "bar",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    podRequestCPU,
									v1.ResourceMemory: podRequestMemory,
								},
								Limits: v1.ResourceList{
									v1.ResourceCPU:    podLimitCPU,
									v1.ResourceMemory: podLimitMemory,
								},
							},
						},
					},
					Overhead: v1.ResourceList{
						v1.ResourceCPU:    podOverheadCPU,
						v1.ResourceMemory: podOverheadMemory,
					},
				},
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			expectedLcr := m.calculateSandboxResources(tCtx, tc.pod)
			expectedLcrOverhead := m.convertOverheadToLinuxResources(tc.pod)

			podResourcesCfg := cm.ResourceConfigForPod(tc.pod, tc.enforceCPULimits, uint64((m.cpuCFSQuotaPeriod.Duration)/time.Microsecond), false, kubeletconfiginternal.NoneMemoryReservationPolicy)
			assert.NotNil(t, podResourcesCfg, "podResourcesCfg is expected to be not nil")

			if podResourcesCfg.CPUPeriod == nil {
				expectedLcr.CpuPeriod = 0
			}

			updatePodSandboxRequest := m.generateUpdatePodSandboxResourcesRequest("123", tc.pod, podResourcesCfg, cm.EffectivePodResources(tc.pod))
			assert.NotNil(t, updatePodSandboxRequest, "updatePodSandboxRequest is expected to be not nil")

			assert.Equal(t, expectedLcr, updatePodSandboxRequest.Resources, "expectedLcr need to be equal then updatePodSandboxRequest.Resources")
			assert.Equal(t, expectedLcrOverhead, updatePodSandboxRequest.Overhead, "expectedLcrOverhead need to be equal then updatePodSandboxRequest.Overhead")
		})
	}
}

func TestUpdatePodSandboxCPUOverhead(t *testing.T) {
	for _, tc := range []struct {
		name         string
		cpu          string
		overhead     string
		disableQuota bool
		podLevel     bool
		wantShares   int64
		wantQuota    int64
	}{
		{name: "capped shares", cpu: "300", overhead: "100", wantShares: 262144, wantQuota: 30000000},
		{name: "minimum quota", cpu: "1m", overhead: "1m", wantShares: 2, wantQuota: 1000},
		{name: "quota at minimum", cpu: "10m", overhead: "1m", wantShares: 10, wantQuota: 1000},
		{name: "small overhead", cpu: "100m", overhead: "1m", wantShares: 102, wantQuota: 10000},
		{name: "rounded shares", cpu: "200m", overhead: "100m", wantShares: 204, wantQuota: 20000},
		{name: "disabled quota", cpu: "100m", overhead: "1m", disableQuota: true, wantShares: 102, wantQuota: -1},
		{name: "pod level resources", cpu: "300", overhead: "100", podLevel: true, wantShares: 262144, wantQuota: 30000000},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tCtx := ktesting.Init(t)
			_, _, m, err := createTestRuntimeManager(tCtx)
			require.NoError(t, err)
			m.cpuCFSQuota = !tc.disableQuota
			resources := v1.ResourceRequirements{
				Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse(tc.cpu)},
				Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse(tc.cpu)},
			}
			pod := &v1.Pod{Spec: v1.PodSpec{
				Containers: []v1.Container{{Name: "app", Resources: resources}},
				Overhead:   v1.ResourceList{v1.ResourceCPU: resource.MustParse(tc.overhead)},
			}}
			if tc.podLevel {
				pod.Spec.Resources = resources.DeepCopy()
				pod.Spec.Containers[0].Resources = v1.ResourceRequirements{}
			}
			originalPod := pod.DeepCopy()
			cfg := cm.ResourceConfigForPod(pod, m.cpuCFSQuota, 100000, false, kubeletconfiginternal.NoneMemoryReservationPolicy)
			originalShares, originalQuota := *cfg.CPUShares, *cfg.CPUQuota
			got := m.generateUpdatePodSandboxResourcesRequest("sandbox", pod, cfg, cm.EffectivePodResources(pod))
			assert.Equal(t, tc.wantShares, got.Resources.CpuShares)
			assert.Equal(t, tc.wantQuota, got.Resources.CpuQuota)
			if !tc.disableQuota {
				assert.Equal(t, m.calculateSandboxResources(tCtx, pod), got.Resources)
			}
			assert.Equal(t, m.convertOverheadToLinuxResources(pod), got.Overhead)
			assert.Equal(t, originalShares, *cfg.CPUShares)
			assert.Equal(t, originalQuota, *cfg.CPUQuota)
			assert.Equal(t, originalPod, pod)
		})
	}
}

func TestUpdatePodSandboxResources(t *testing.T) {
	tCtx := ktesting.Init(t)
	fakeRuntime, _, m, errCreate := createTestRuntimeManager(tCtx)
	require.NoError(t, errCreate)
	pod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			UID:       "12345678",
			Name:      "bar",
			Namespace: "new",
		},
		Spec: v1.PodSpec{
			Containers: []v1.Container{
				{
					Name:            "foo",
					Image:           "busybox",
					ImagePullPolicy: v1.PullIfNotPresent,
				},
			},
		},
	}

	// Create fake sandbox and container
	fakeSandbox, fakeContainers := makeAndSetFakePod(tCtx, m, fakeRuntime, pod)
	assert.Len(t, fakeContainers, 1)

	runtimePod, err := m.GetPod(tCtx, pod.UID)
	require.NoError(t, err)
	_, _, err = m.getPodContainerStatuses(tCtx, runtimePod, "")
	require.NoError(t, err)

	resourceConfig := &cm.ResourceConfig{}

	err = m.updatePodSandboxResources(tCtx, fakeSandbox.Id, pod, resourceConfig, cm.EffectivePodResources(pod))
	require.NoError(t, err)

	// Verify sandbox is updated
	assert.Contains(t, fakeRuntime.Called, "UpdatePodSandboxResources")
}

type CgroupVersion string

const (
	cgroupV1 CgroupVersion = "v1"
	cgroupV2 CgroupVersion = "v2"
)

func setCgroupVersionDuringTest(version CgroupVersion) {
	isCgroup2UnifiedMode = func() bool {
		return version == cgroupV2
	}
}

func TestContainerMemoryHighSkippedWithPodLevelResources(t *testing.T) {
	tCtx := ktesting.Init(t)
	_, _, m, err := createTestRuntimeManager(tCtx)
	require.NoError(t, err)
	setCgroupVersionDuringTest(cgroupV2)
	m.memoryThrottlingFactor = new(float64(0.9))
	m.memoryReservationPolicy = kubeletconfiginternal.NoneMemoryReservationPolicy

	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.MemoryQoS, true)
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.PodLevelResources, true)

	containerRequest := resource.MustParse("256Mi")
	containerLimit := resource.MustParse("512Mi")
	podLimitMemory := resource.MustParse("1Gi")

	pod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			UID:       "12345678",
			Name:      "pod-level-test",
			Namespace: "test",
		},
		Spec: v1.PodSpec{
			Resources: &v1.ResourceRequirements{
				Limits: v1.ResourceList{
					v1.ResourceMemory: podLimitMemory,
				},
			},
			Containers: []v1.Container{
				{
					Name:  "c1-with-limit",
					Image: "busybox",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceMemory: containerRequest,
							v1.ResourceCPU:    resource.MustParse("100m"),
						},
						Limits: v1.ResourceList{
							v1.ResourceMemory: containerLimit,
							v1.ResourceCPU:    resource.MustParse("200m"),
						},
					},
				},
				{
					Name:  "c2-no-limit",
					Image: "busybox",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceMemory: containerRequest,
							v1.ResourceCPU:    resource.MustParse("100m"),
						},
					},
				},
			},
		},
	}

	t.Run("container with own limit gets per-container memory.high", func(t *testing.T) {
		lcr := m.generateLinuxContainerResources(tCtx, pod, &pod.Spec.Containers[0], true)
		pageSize := int64(os.Getpagesize())
		expectedHigh := int64(math.Floor(
			float64(containerRequest.Value())+
				(float64(containerLimit.Value())-float64(containerRequest.Value()))*0.9)/float64(pageSize)) * pageSize
		actualHigh, ok := lcr.Unified[cm.Cgroup2MemoryHigh]
		assert.True(t, ok, "memory.high should be set for container with own limit")
		assert.Equal(t, strconv.FormatInt(expectedHigh, 10), actualHigh)
	})

	t.Run("container without limit skips memory.high (pod-level handles it)", func(t *testing.T) {
		lcr := m.generateLinuxContainerResources(tCtx, pod, &pod.Spec.Containers[1], true)
		_, ok := lcr.Unified[cm.Cgroup2MemoryHigh]
		assert.False(t, ok, "memory.high should NOT be set on container without own limit when PodLevelResources is active")
	})

	t.Run("cpu-only pod-level resources does not skip container memory.high", func(t *testing.T) {
		cpuOnlyPod := &v1.Pod{
			ObjectMeta: metav1.ObjectMeta{UID: "cpu-only", Name: "cpu-only-test", Namespace: "test"},
			Spec: v1.PodSpec{
				Resources: &v1.ResourceRequirements{
					Limits: v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
				},
				Containers: []v1.Container{{
					Name: "c1", Image: "busybox",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceMemory: containerRequest,
							v1.ResourceCPU:    resource.MustParse("100m"),
						},
					},
				}},
			},
		}
		lcr := m.generateLinuxContainerResources(tCtx, cpuOnlyPod, &cpuOnlyPod.Spec.Containers[0], true)
		_, ok := lcr.Unified[cm.Cgroup2MemoryHigh]
		assert.True(t, ok, "memory.high should be set via node-allocatable fallback when pod has CPU-only resources")
	})

	// Pod is Guaranteed via pod-level req==limit, but container req!=limit:
	// memory.high is gated by the container's own req vs limit, not the pod's QoS class.
	t.Run("guaranteed pod with container req!=limit sets container memory.high", func(t *testing.T) {
		guaranteedPod := &v1.Pod{
			ObjectMeta: metav1.ObjectMeta{
				UID:       "12345678",
				Name:      "guaranteed-test",
				Namespace: "test",
			},
			Spec: v1.PodSpec{
				Resources: &v1.ResourceRequirements{
					Requests: v1.ResourceList{
						v1.ResourceMemory: resource.MustParse("1Gi"),
						v1.ResourceCPU:    resource.MustParse("1"),
					},
					Limits: v1.ResourceList{
						v1.ResourceMemory: resource.MustParse("1Gi"),
						v1.ResourceCPU:    resource.MustParse("1"),
					},
				},
				Containers: []v1.Container{
					{
						Name:  "c1",
						Image: "busybox",
						Resources: v1.ResourceRequirements{
							Requests: v1.ResourceList{
								v1.ResourceMemory: containerRequest,
							},
							Limits: v1.ResourceList{
								v1.ResourceMemory: containerLimit,
							},
						},
					},
				},
			},
		}
		lcr := m.generateLinuxContainerResources(tCtx, guaranteedPod, &guaranteedPod.Spec.Containers[0], true)
		pageSize := int64(os.Getpagesize())
		expectedHigh := int64(math.Floor(
			float64(containerRequest.Value())+
				(float64(containerLimit.Value())-float64(containerRequest.Value()))*0.9)/float64(pageSize)) * pageSize
		actualHigh, ok := lcr.Unified[cm.Cgroup2MemoryHigh]
		assert.True(t, ok, "memory.high should be set when container req!=limit")
		assert.Equal(t, strconv.FormatInt(expectedHigh, 10), actualHigh)
	})

	// memory.high is skipped when container memory req==limit regardless of pod QoS class.
	t.Run("burstable pod with container memory req==limit skips memory.high", func(t *testing.T) {
		burstablePod := &v1.Pod{
			ObjectMeta: metav1.ObjectMeta{
				UID:       "12345678",
				Name:      "burstable-test",
				Namespace: "test",
			},
			Spec: v1.PodSpec{
				Containers: []v1.Container{
					{
						Name:  "c1",
						Image: "busybox",
						Resources: v1.ResourceRequirements{
							Requests: v1.ResourceList{
								v1.ResourceMemory: containerRequest,
							},
							Limits: v1.ResourceList{
								v1.ResourceMemory: containerRequest,
							},
						},
					},
				},
			},
		}
		lcr := m.generateLinuxContainerResources(tCtx, burstablePod, &burstablePod.Spec.Containers[0], true)
		_, ok := lcr.Unified[cm.Cgroup2MemoryHigh]
		assert.False(t, ok, "memory.high should NOT be set when container memory req==limit, even if pod is Burstable")
	})
}
func TestConfigureContainerSwapResourcesWorkloadControlled(t *testing.T) {
	tCtx := ktesting.Init(t)
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.WorkloadControlledSwap, true)
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.PodLevelResources, true)

	_, _, m, err := createTestRuntimeManager(tCtx)
	require.NoError(t, err)
	m.machineInfo.MemoryCapacity = 42949672960 // 40Gi
	m.machineInfo.SwapCapacity = 5368709120    // 5Gi

	t.Run("WorkloadControlledSwap mode enforces explicit container and pod swap limits", func(t *testing.T) {
		setCgroupVersionDuringTest(cgroupV2)
		m.getSwapControllerAvailable = func() bool { return true }
		m.memorySwapBehavior = string(types.WorkloadControlledSwap)
		fakeRecorder := record.NewFakeRecorder(10)
		m.recorder = fakeRecorder

		pod := &v1.Pod{
			Spec: v1.PodSpec{
				Resources: &v1.ResourceRequirements{
					Limits: v1.ResourceList{v1.ResourceSwap: resource.MustParse("512Mi")},
				},
				Containers: []v1.Container{
					{
						Name: "c-explicit",
						Resources: v1.ResourceRequirements{
							Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
							Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi"), v1.ResourceSwap: resource.MustParse("256Mi")},
						},
					},
					{
						Name: "c-inherits-pod",
						Resources: v1.ResourceRequirements{
							Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
						},
					},
				},
			},
		}

		res0 := m.generateLinuxContainerResources(tCtx, pod, &pod.Spec.Containers[0], false)
		res1 := m.generateLinuxContainerResources(tCtx, pod, &pod.Spec.Containers[1], false)
		assert.Equal(t, strconv.FormatInt(256*1024*1024, 10), res0.Unified[cm.Cgroup2MaxSwapFilename])
		assert.Equal(t, strconv.FormatInt(512*1024*1024, 10), res1.Unified[cm.Cgroup2MaxSwapFilename])
		assert.Empty(t, fakeRecorder.Events)
	})

	t.Run("NoSwap node emits SwapLimitNotEnforced on creation and suppresses on resize", func(t *testing.T) {
		setCgroupVersionDuringTest(cgroupV2)
		m.getSwapControllerAvailable = func() bool { return true }
		m.memorySwapBehavior = string(types.NoSwap)
		fakeRecorder := record.NewFakeRecorder(10)
		m.recorder = kubecontainer.FilterEventRecorder(fakeRecorder)

		pod := &v1.Pod{
			ObjectMeta: metav1.ObjectMeta{
				Name:      "test-pod",
				Namespace: "default",
				UID:       "12345",
			},
			Spec: v1.PodSpec{
				Containers: []v1.Container{
					{
						Name: "c-swap",
						Resources: v1.ResourceRequirements{
							Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("512Mi")},
							Limits:   v1.ResourceList{v1.ResourceSwap: resource.MustParse("256Mi")},
						},
					},
				},
			},
		}

		// Container creation passes &pod.Spec.Containers[0] -> emits SwapLimitNotEnforced once.
		resCreate := m.generateLinuxContainerResources(tCtx, pod, &pod.Spec.Containers[0], false)
		assert.Equal(t, "0", resCreate.Unified[cm.Cgroup2MaxSwapFilename])
		require.Len(t, fakeRecorder.Events, 1)
		event := <-fakeRecorder.Events
		assert.Contains(t, event, "SwapLimitNotEnforced")

		// In-place resize passes a synthetic container copy -> must not emit duplicate SwapLimitNotEnforced.
		syntheticContainer := pod.Spec.Containers[0]
		resResize := m.generateLinuxContainerResources(tCtx, pod, &syntheticContainer, false)
		assert.Equal(t, "0", resResize.Unified[cm.Cgroup2MaxSwapFilename])
		assert.Empty(t, fakeRecorder.Events)
	})
}

func TestValidateCgroupNamespaceMountMode(t *testing.T) {
	for _, tc := range []struct {
		name        string
		mode        *runtimeapi.NamespaceMode
		mountMode   runtimeapi.CgroupMountMode
		privileged  bool
		expectedErr bool
	}{
		{name: "default", mountMode: runtimeapi.CgroupMountMode_CGROUP_MOUNT_MODE_READ_WRITE},
		{name: "CONTAINER, READ_WRITE", mode: ptr.To(runtimeapi.NamespaceMode_CONTAINER), mountMode: runtimeapi.CgroupMountMode_CGROUP_MOUNT_MODE_READ_WRITE},
		{name: "NODE, unspecified", mode: ptr.To(runtimeapi.NamespaceMode_NODE)},
		{name: "NODE, READ_ONLY", mode: ptr.To(runtimeapi.NamespaceMode_NODE), mountMode: runtimeapi.CgroupMountMode_CGROUP_MOUNT_MODE_READ_ONLY},
		{name: "NODE, READ_WRITE, privileged", mode: ptr.To(runtimeapi.NamespaceMode_NODE), mountMode: runtimeapi.CgroupMountMode_CGROUP_MOUNT_MODE_READ_WRITE, privileged: true},
		{name: "NODE, READ_WRITE, non-privileged", mode: ptr.To(runtimeapi.NamespaceMode_NODE), mountMode: runtimeapi.CgroupMountMode_CGROUP_MOUNT_MODE_READ_WRITE, expectedErr: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			sc := &runtimeapi.LinuxContainerSecurityContext{
				NamespaceOptions: &runtimeapi.NamespaceOption{},
				CgroupMountMode:  tc.mountMode,
				Privileged:       tc.privileged,
			}
			if tc.mode != nil {
				sc.NamespaceOptions.CgroupnsOptions = &runtimeapi.CgroupNamespace{Mode: *tc.mode}
			}
			err := validateCgroupNamespaceMountMode("test", sc)
			if tc.expectedErr {
				assert.EqualError(t, err, `container "test" must be privileged to use a read-write cgroup mount with the host cgroup namespace`)
			} else {
				assert.NoError(t, err)
			}
		})
	}
}

type sandboxCPUUpdateRecorder struct {
	internalapi.RuntimeService
	updates []*runtimeapi.UpdatePodSandboxResourcesRequest
}

func (r *sandboxCPUUpdateRecorder) UpdatePodSandboxResources(ctx context.Context, req *runtimeapi.UpdatePodSandboxResourcesRequest) (*runtimeapi.UpdatePodSandboxResourcesResponse, error) {
	r.updates = append(r.updates, req)
	return r.RuntimeService.UpdatePodSandboxResources(ctx, req)
}

func TestPodResizeCPUOverheadRollback(t *testing.T) {
	for _, tc := range []struct {
		name             string
		failCgroupUpdate bool
		missingRecord    bool
		memoryOnly       bool
	}{
		{name: "successful resize"},
		{name: "rollback", failCgroupUpdate: true},
		{name: "missing actuated record", missingRecord: true},
		{name: "rollback with memory-only checkpoint", memoryOnly: true, failCgroupUpdate: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tCtx := ktesting.Init(t)
			_, _, m, err := createTestRuntimeManager(tCtx)
			require.NoError(t, err)
			m.cpuCFSQuota = true
			recorder := &sandboxCPUUpdateRecorder{RuntimeService: m.runtimeService}
			m.runtimeService = recorder
			pod := &v1.Pod{ObjectMeta: metav1.ObjectMeta{UID: "pod"}, Spec: v1.PodSpec{
				Containers: []v1.Container{{Name: "app"}},
				Resources: &v1.ResourceRequirements{
					Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("200m")},
					Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("200m")},
				},
				Overhead: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1m")},
			}}
			oldResources := &v1.ResourceRequirements{
				Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("100m")},
				Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("100m")},
			}
			if tc.memoryOnly {
				oldResources = &v1.ResourceRequirements{
					Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("64Mi")},
					Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("128Mi")},
				}
			}
			if !tc.missingRecord {
				require.NoError(t, m.actuatedState.SetPodLevelResources(tCtx.Logger(), pod.UID, oldResources))
			}
			mockCM := cmtesting.NewMockContainerManager(t)
			mockPCM := cmtesting.NewMockPodContainerManager(t)
			m.containerManager = mockCM
			mockCM.EXPECT().NewPodContainerManager().Return(mockPCM)
			mockCM.EXPECT().PodHasExclusiveCPUs(mock.Anything, pod).Return(false).Maybe()
			mockPCM.EXPECT().GetPodCgroupConfig(pod, v1.ResourceMemory).Return(&cm.ResourceConfig{}, nil)
			mockPCM.EXPECT().GetPodCgroupConfig(pod, v1.ResourceCPU).Return(&cm.ResourceConfig{
				CPUShares: new(cm.MilliCPUToShares(101)),
				CPUQuota:  ptr.To[int64](10100), CPUPeriod: ptr.To[uint64](100000),
			}, nil)
			if tc.failCgroupUpdate {
				mockPCM.EXPECT().SetPodCgroupConfig(mock.Anything, pod, mock.Anything).Return(fmt.Errorf("cgroup update failed")).Once()
			} else {
				mockPCM.EXPECT().SetPodCgroupConfig(mock.Anything, pod, mock.Anything).Return(nil).Twice()
			}
			result := m.doPodResizeAction(tCtx, pod, &kubecontainer.PodStatus{}, podActions{
				SandboxID: "sandbox", PodCgroupResourcesToUpdate: sets.New(v1.ResourceCPU),
			})
			require.Len(t, recorder.updates, 2)
			assert.Equal(t, int64(20000), recorder.updates[0].Resources.CpuQuota)
			assert.Equal(t, int64(102), recorder.updates[0].Resources.CpuShares)
			if tc.failCgroupUpdate {
				require.Error(t, result.Error)
				assert.Equal(t, int64(10000), recorder.updates[1].Resources.CpuQuota)
				assert.Equal(t, int64(102), recorder.updates[1].Resources.CpuShares)
				actuated, found := m.actuatedState.GetPodLevelResources(pod.UID)
				require.True(t, found)
				assert.Equal(t, oldResources, actuated)
			} else {
				require.NoError(t, result.Error)
				assert.Equal(t, int64(20000), recorder.updates[1].Resources.CpuQuota)
				assert.Equal(t, int64(204), recorder.updates[1].Resources.CpuShares)
			}
		})
	}
}
