//go:build windows

/*
Copyright 2022 The Kubernetes Authors.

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
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/tools/record"
	runtimeapi "k8s.io/cri-api/pkg/apis/runtime/v1"
	"k8s.io/ktesting"
	statsapi "k8s.io/kubelet/pkg/apis/stats/v1alpha1"
	kubelettypes "k8s.io/kubelet/pkg/types"
	podutil "k8s.io/kubernetes/pkg/api/v1/pod"
	"k8s.io/kubernetes/pkg/kubelet/cm"
	kubecontainer "k8s.io/kubernetes/pkg/kubelet/container"
	containertest "k8s.io/kubernetes/pkg/kubelet/container/testing"
	kubeletevents "k8s.io/kubernetes/pkg/kubelet/events"
	"k8s.io/kubernetes/pkg/kubelet/winstats"
)

func TestApplyPlatformSpecificContainerConfig(t *testing.T) {
	tCtx := ktesting.Init(t)
	_, _, fakeRuntimeSvc, err := createTestRuntimeManager(tCtx)
	require.NoError(t, err)

	containerConfig := &runtimeapi.ContainerConfig{}

	resources := v1.ResourceRequirements{
		Requests: v1.ResourceList{
			v1.ResourceMemory: resource.MustParse("128Mi"),
			v1.ResourceCPU:    resource.MustParse("1"),
		},
		Limits: v1.ResourceList{
			v1.ResourceMemory: resource.MustParse("256Mi"),
			v1.ResourceCPU:    resource.MustParse("3"),
		},
	}

	gmsaCredSpecName := "gmsa spec name"
	gmsaCredSpec := "credential spec"
	username := "ContainerAdministrator"
	asHostProcess := true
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
					Resources:       resources,
					SecurityContext: &v1.SecurityContext{
						WindowsOptions: &v1.WindowsSecurityContextOptions{
							GMSACredentialSpecName: &gmsaCredSpecName,
							GMSACredentialSpec:     &gmsaCredSpec,
							RunAsUserName:          &username,
							HostProcess:            &asHostProcess,
						},
					},
				},
			},
		},
	}

	err = fakeRuntimeSvc.applyPlatformSpecificContainerConfig(tCtx, containerConfig, &pod.Spec.Containers[0], pod, new(int64), "foo", nil)
	require.NoError(t, err)

	limit := int64(3000)
	expectedCpuMax := 10 * limit / int64(winstats.ProcessorCount())
	// Above, we're setting the limit to 3 CPUs. But we can't expect more than 100% of the CPUs
	// we have. (e.g.: if we only have 2 CPUs, we can't have 150% CPU max).
	if expectedCpuMax > 10000 {
		expectedCpuMax = 10000
	}
	expectedWindowsConfig := &runtimeapi.WindowsContainerConfig{
		Resources: &runtimeapi.WindowsContainerResources{
			CpuMaximum:         expectedCpuMax,
			MemoryLimitInBytes: 256 * 1024 * 1024,
		},
		SecurityContext: &runtimeapi.WindowsContainerSecurityContext{
			CredentialSpec: gmsaCredSpec,
			RunAsUsername:  "ContainerAdministrator",
			HostProcess:    true,
		},
	}
	assert.Equal(t, expectedWindowsConfig, containerConfig.Windows)
}

func TestCalculateCPUMaximum(t *testing.T) {
	tests := []struct {
		name     string
		cpuLimit resource.Quantity
		cpuCount int64
		want     int64
	}{
		{
			name:     "max range when same amount",
			cpuLimit: resource.MustParse("1"),
			cpuCount: 1,
			want:     10000,
		},
		{
			name:     "percentage calculation is working as intended",
			cpuLimit: resource.MustParse("94"),
			cpuCount: 96,
			want:     9791,
		},
		{
			name:     "half range when half amount",
			cpuLimit: resource.MustParse("1"),
			cpuCount: 2,
			want:     5000,
		},
		{
			name:     "max range when more requested than available",
			cpuLimit: resource.MustParse("2"),
			cpuCount: 1,
			want:     10000,
		},
		{
			name:     "min range when less than minimum",
			cpuLimit: resource.MustParse("1m"),
			cpuCount: 100,
			want:     1,
		},
		{
			// 10 * MilliValue() fits int64 up to and including this value.
			name:     "largest limit whose product fits int64",
			cpuLimit: resource.MustParse("922337203685477580m"),
			cpuCount: 4,
			want:     10000,
		},
		{
			// TODO(#141166): MilliValue() fits int64 but 10 * MilliValue() does not; must clamp to 10000.
			name:     "smallest limit whose product overflows int64",
			cpuLimit: resource.MustParse("922337203685477581m"),
			cpuCount: 4,
			want:     1,
		},
		{
			// TODO(#141166): A limit past int64 must clamp to 10000.
			name:     "limit past int64",
			cpuLimit: resource.MustParse("100E"),
			cpuCount: 4,
			want:     1,
		},
		{
			// TODO(#141166): A limit past int64 must clamp to 10000.
			name:     "limit of MaxInt64 plus one milli",
			cpuLimit: resource.MustParse("9223372036854775808m"),
			cpuCount: 4,
			want:     1,
		},
		{
			// TODO(#141166): A limit past int64 must clamp to 10000.
			name:     "limit of 2^64 plus 4000 milli",
			cpuLimit: resource.MustParse("18446744073709555616m"),
			cpuCount: 4,
			want:     1,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, calculateCPUMaximum(&tt.cpuLimit, tt.cpuCount))
		})
	}
}

func TestCalculateWindowsResources(t *testing.T) {
	// TODO: remove skip once the failing test has been fixed.
	t.Skip("Skip failing test on Windows.")

	tCtx := ktesting.Init(t)
	_, _, fakeRuntimeSvc, err := createTestRuntimeManager(tCtx)
	require.NoError(t, err)

	tests := []struct {
		name     string
		cpuLim   resource.Quantity
		memLim   resource.Quantity
		expected *runtimeapi.WindowsContainerResources
	}{
		{
			name:   "Request128MBLimit256MB",
			cpuLim: resource.MustParse("2"),
			memLim: resource.MustParse("128Mi"),
			expected: &runtimeapi.WindowsContainerResources{
				CpuMaximum:         2500,
				MemoryLimitInBytes: 134217728,
			},
		},
		{
			name:   "RequestNoMemory",
			cpuLim: resource.MustParse("8"),
			memLim: resource.MustParse("0"),
			expected: &runtimeapi.WindowsContainerResources{
				CpuMaximum:         10000,
				MemoryLimitInBytes: 0,
			},
		},
		{
			name:   "RequestZeroCPU",
			cpuLim: resource.MustParse("0"),
			memLim: resource.MustParse("128Mi"),
			expected: &runtimeapi.WindowsContainerResources{
				CpuMaximum:         1,
				MemoryLimitInBytes: 134217728,
			},
		},
	}
	for _, test := range tests {
		windowsContainerResources := fakeRuntimeSvc.calculateWindowsResources(tCtx, &test.cpuLim, &test.memLim)
		assert.Equal(t, test.expected, windowsContainerResources)
	}
}

func TestResizePodInPlacePlatformWindows(t *testing.T) {
	const mib = int64(1024 * 1024)
	newPod := func() *v1.Pod {
		return &v1.Pod{
			ObjectMeta: metav1.ObjectMeta{UID: "resize-pod", Name: "resize-pod", Namespace: "default"},
			Spec: v1.PodSpec{Containers: []v1.Container{{
				Name: "app",
				Resources: v1.ResourceRequirements{
					Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("500m"), v1.ResourceMemory: resource.MustParse("192Mi")},
					Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("256Mi")},
				},
			}}},
		}
	}
	usage220Mi := uint64(220 * mib)
	usageZero := uint64(0)
	tests := []struct {
		name          string
		currentMi     int64
		currentReqMi  int64
		desiredMi     int64
		desiredReqMi  int64
		currentCPUReq int64
		currentCPULim int64
		desiredCPUReq int64
		desiredCPULim int64
		resourceKind  v1.ResourceName
		usageBytes    *uint64
		omitStats     bool
		wantErr       string
		wantUpdate    bool
		wantMemEvent  bool
	}{
		{
			name:         "memory increase is applied and emits event",
			resourceKind: v1.ResourceMemory,
			currentMi:    128,
			currentReqMi: 128,
			desiredMi:    256,
			desiredReqMi: 256,
			usageBytes:   &usage220Mi,
			wantUpdate:   true,
			wantMemEvent: true,
		},
		{
			name:         "memory decrease below usage is rejected",
			resourceKind: v1.ResourceMemory,
			currentMi:    256,
			currentReqMi: 256,
			desiredMi:    200,
			desiredReqMi: 200,
			usageBytes:   &usage220Mi,
			wantErr:      "current usage is 230686720",
			wantUpdate:   false,
		},
		{
			name:         "memory decrease with zero usage fails closed",
			resourceKind: v1.ResourceMemory,
			currentMi:    256,
			currentReqMi: 256,
			desiredMi:    200,
			desiredReqMi: 200,
			usageBytes:   &usageZero,
			wantErr:      "missing or zero container \"app\" memory usage",
			wantUpdate:   false,
		},
		{
			name:         "memory decrease with pod stats error fails closed",
			resourceKind: v1.ResourceMemory,
			currentMi:    256,
			currentReqMi: 256,
			desiredMi:    200,
			desiredReqMi: 200,
			omitStats:    true,
			wantErr:      "unable to read memory usage for pod",
			wantUpdate:   false,
		},
		{
			name:         "memory decrease with missing container stats fails closed",
			resourceKind: v1.ResourceMemory,
			currentMi:    256,
			currentReqMi: 256,
			desiredMi:    200,
			desiredReqMi: 200,
			wantErr:      "missing or zero container \"app\" memory usage",
			wantUpdate:   false,
		},
		{
			name:         "adding memory limit to unlimited container checks usage and rejects when below usage",
			resourceKind: v1.ResourceMemory,
			currentMi:    0,
			currentReqMi: 128,
			desiredMi:    200,
			desiredReqMi: 200,
			usageBytes:   &usage220Mi,
			wantErr:      "current usage is 230686720",
			wantUpdate:   false,
		},
		{
			name:         "adding memory limit to unlimited container succeeds above usage",
			resourceKind: v1.ResourceMemory,
			currentMi:    0,
			currentReqMi: 128,
			desiredMi:    256,
			desiredReqMi: 256,
			usageBytes:   &usage220Mi,
			wantUpdate:   true,
			wantMemEvent: true,
		},
		{
			name:         "removing memory limit is rejected",
			resourceKind: v1.ResourceMemory,
			currentMi:    256,
			currentReqMi: 256,
			desiredMi:    0,
			desiredReqMi: 256,
			usageBytes:   &usage220Mi,
			wantErr:      "cannot remove memory limit",
			wantUpdate:   false,
		},
		{
			name:         "memory requests-only resize skips CRI UpdateContainerResources",
			resourceKind: v1.ResourceMemory,
			currentMi:    256,
			currentReqMi: 128,
			desiredMi:    256,
			desiredReqMi: 192,
			omitStats:    true,
			wantUpdate:   false,
			wantMemEvent: false,
		},
		{
			name:          "CPU limit resize succeeds without stats",
			resourceKind:  v1.ResourceCPU,
			currentMi:     256,
			currentReqMi:  192,
			desiredMi:     256,
			desiredReqMi:  192,
			currentCPUReq: 500,
			currentCPULim: 1000,
			desiredCPUReq: 750,
			desiredCPULim: 1500,
			omitStats:     true,
			wantUpdate:    true,
		},
		{
			name:          "CPU requests-only resize skips CRI UpdateContainerResources",
			resourceKind:  v1.ResourceCPU,
			currentMi:     256,
			currentReqMi:  192,
			desiredMi:     256,
			desiredReqMi:  192,
			currentCPUReq: 500,
			currentCPULim: 1000,
			desiredCPUReq: 750,
			desiredCPULim: 1000,
			omitStats:     true,
			wantUpdate:    false,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tCtx := ktesting.Init(t)
			recorder := record.NewFakeRecorder(10)
			fakeRuntime, _, m, err := createTestRuntimeManager(tCtx, withRecorder(recorder))
			require.NoError(t, err)
			helper := &containertest.FakeRuntimeHelper{}
			if !tt.omitStats {
				if tt.usageBytes != nil {
					helper.PodStats = map[types.UID]*statsapi.PodStats{
						"resize-pod": {Containers: []statsapi.ContainerStats{{Name: "app", Memory: &statsapi.MemoryStats{UsageBytes: tt.usageBytes}}}},
					}
				} else {
					helper.PodStats = map[types.UID]*statsapi.PodStats{
						"resize-pod": {Containers: []statsapi.ContainerStats{}},
					}
				}
			}
			m.runtimeHelper = helper
			pod := newPod()
			if tt.desiredMi > 0 {
				pod.Spec.Containers[0].Resources.Limits[v1.ResourceMemory] = *resource.NewQuantity(tt.desiredMi*mib, resource.BinarySI)
			} else {
				delete(pod.Spec.Containers[0].Resources.Limits, v1.ResourceMemory)
			}
			pod.Spec.Containers[0].Resources.Requests[v1.ResourceMemory] = *resource.NewQuantity(tt.desiredReqMi*mib, resource.BinarySI)
			if tt.resourceKind == v1.ResourceCPU {
				pod.Spec.Containers[0].Resources.Requests[v1.ResourceCPU] = *resource.NewMilliQuantity(tt.desiredCPUReq, resource.DecimalSI)
				pod.Spec.Containers[0].Resources.Limits[v1.ResourceCPU] = *resource.NewMilliQuantity(tt.desiredCPULim, resource.DecimalSI)
			}
			// Seed stale pod-level actuated resources to verify resizePodInPlacePlatform updates them.
			require.NoError(t, m.actuatedState.SetPodLevelResources(tCtx.Logger(), pod.UID, &v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("100m"),
					v1.ResourceMemory: resource.MustParse("64Mi"),
				},
			}))

			_, containers := makeAndSetFakePod(tCtx, m, fakeRuntime, pod)
			require.Len(t, containers, 1)
			var containerID kubecontainer.ContainerID
			for id := range fakeRuntime.Containers {
				containerID = kubecontainer.ContainerID{Type: "testRuntime", ID: id}
				break
			}
			require.NotEmpty(t, containerID.ID)
			fakeRuntime.Called = []string{}

			updates := map[v1.ResourceName][]containerToUpdateInfo{}
			if tt.resourceKind == v1.ResourceCPU {
				updates[v1.ResourceCPU] = []containerToUpdateInfo{{
					container:                 &pod.Spec.Containers[0],
					kubeContainerID:           containerID,
					containerType:             podutil.Containers,
					currentContainerResources: &resourceRequirements{cpuLimit: tt.currentCPULim, cpuRequest: tt.currentCPUReq, memoryLimit: tt.currentMi * mib, memoryRequest: tt.currentReqMi * mib},
					desiredContainerResources: resourceRequirements{cpuLimit: tt.desiredCPULim, cpuRequest: tt.desiredCPUReq, memoryLimit: tt.desiredMi * mib, memoryRequest: tt.desiredReqMi * mib},
				}}
			} else {
				updates[v1.ResourceMemory] = []containerToUpdateInfo{{
					container:                 &pod.Spec.Containers[0],
					kubeContainerID:           containerID,
					containerType:             podutil.Containers,
					currentContainerResources: &resourceRequirements{cpuLimit: 1000, cpuRequest: 500, memoryLimit: tt.currentMi * mib, memoryRequest: tt.currentReqMi * mib},
					desiredContainerResources: resourceRequirements{cpuLimit: 1000, cpuRequest: 500, memoryLimit: tt.desiredMi * mib, memoryRequest: tt.desiredReqMi * mib},
				}}
			}
			handled, err := m.resizePodInPlacePlatform(tCtx, pod, &kubecontainer.PodStatus{}, podActions{ContainersToUpdate: updates})
			require.True(t, handled)
			if tt.wantErr != "" {
				require.ErrorContains(t, err, tt.wantErr)
			} else {
				require.NoError(t, err)
				// Verify pod-level actuated resources were updated so PodResizeInProgress clears.
				assert.False(t, m.isPodLevelResourcesResizeInProgress(pod, &kubecontainer.PodStatus{}))
				gotPodRes, ok := m.actuatedState.GetPodLevelResources(pod.UID)
				require.True(t, ok)
				assert.Equal(t, cm.EffectivePodResources(pod), gotPodRes)

				gotContainerRes, ok := m.actuatedState.GetContainerResources(pod.UID, "app")
				require.True(t, ok)
				if tt.resourceKind == v1.ResourceCPU {
					assert.Equal(t, tt.desiredCPUReq, gotContainerRes.Requests.Cpu().MilliValue())
					assert.Equal(t, tt.desiredCPULim, gotContainerRes.Limits.Cpu().MilliValue())
				} else {
					assert.Equal(t, tt.desiredReqMi*mib, gotContainerRes.Requests.Memory().Value())
					assert.Equal(t, tt.desiredMi*mib, gotContainerRes.Limits.Memory().Value())
				}
			}
			assert.Equal(t, tt.wantUpdate, slices.Contains(fakeRuntime.Called, "UpdateContainerResources"))
			if tt.wantUpdate {
				c, ok := fakeRuntime.Containers[containerID.ID]
				require.True(t, ok)
				require.NotNil(t, c.Resources)
				require.NotNil(t, c.Resources.Windows)
				assert.Equal(t, tt.desiredMi*mib, c.Resources.Windows.MemoryLimitInBytes)
			}
			var events []string
			for len(recorder.Events) > 0 {
				events = append(events, <-recorder.Events)
			}
			hasMemEvent := false
			for _, ev := range events {
				if strings.Contains(ev, kubeletevents.WindowsMemoryLimitApplied) {
					hasMemEvent = true
					break
				}
			}
			assert.Equal(t, tt.wantMemEvent, hasMemEvent, "events: %v", events)
		})
	}
}

func TestToKubeContainerStatusWindowsBackfillsCPUAndMemoryRequests(t *testing.T) {
	tCtx := ktesting.Init(t)
	_, _, m, err := createTestRuntimeManager(tCtx)
	require.NoError(t, err)

	const (
		podUID types.UID = "win-pod-uid"
		cName            = "app"
	)
	require.NoError(t, m.actuatedState.SetContainerResources(tCtx.Logger(), podUID, cName, podutil.Containers, v1.ResourceRequirements{
		Requests: v1.ResourceList{
			v1.ResourceCPU:    resource.MustParse("750m"),
			v1.ResourceMemory: resource.MustParse("192Mi"),
		},
		Limits: v1.ResourceList{
			v1.ResourceCPU:    resource.MustParse("1500m"),
			v1.ResourceMemory: resource.MustParse("256Mi"),
		},
	}))

	status := &runtimeapi.ContainerStatus{
		Id:       "win-container-id",
		Metadata: &runtimeapi.ContainerMetadata{Name: cName, Attempt: 1},
		Image:    &runtimeapi.ImageSpec{Image: "nanoserver"},
		State:    runtimeapi.ContainerState_CONTAINER_RUNNING,
		Labels: map[string]string{
			kubelettypes.KubernetesPodNameLabel:       "win-pod",
			kubelettypes.KubernetesPodNamespaceLabel:  "default",
			kubelettypes.KubernetesPodUIDLabel:        string(podUID),
			kubelettypes.KubernetesContainerNameLabel: cName,
		},
		Resources: &runtimeapi.ContainerResources{
			Windows: &runtimeapi.WindowsContainerResources{
				CpuMaximum:         2500,
				MemoryLimitInBytes: 256 * 1024 * 1024,
			},
		},
	}

	got := m.toKubeContainerStatus(tCtx, podUID, status, "containerd")
	require.NotNil(t, got.Resources)
	require.NotNil(t, got.Resources.CPURequest)
	require.NotNil(t, got.Resources.MemoryRequest)
	assert.Equal(t, int64(750), got.Resources.CPURequest.MilliValue())
	assert.Equal(t, int64(192*1024*1024), got.Resources.MemoryRequest.Value())
	require.NotNil(t, got.Resources.MemoryLimit)
	assert.Equal(t, int64(256*1024*1024), got.Resources.MemoryLimit.Value())
}
