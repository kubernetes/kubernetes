/*
Copyright 2017 The Kubernetes Authors.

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

package kubelet

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/ktesting"
	podutil "k8s.io/kubernetes/pkg/api/v1/pod"
	kubecontainer "k8s.io/kubernetes/pkg/kubelet/container"
	"k8s.io/kubernetes/pkg/kubelet/winstats"
	"k8s.io/kubernetes/pkg/volume/util/hostutil"
	"k8s.io/kubernetes/pkg/volume/util/subpath"
)

func TestMakeMountsWindows(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	// TODO: remove skip once the failing test has been fixed.
	t.Skip("Skip failing test on Windows.")
	container := v1.Container{
		VolumeMounts: []v1.VolumeMount{
			{
				MountPath: "c:/etc/hosts",
				Name:      "disk",
				ReadOnly:  false,
			},
			{
				MountPath: "c:/mnt/path3",
				Name:      "disk",
				ReadOnly:  true,
			},
			{
				MountPath: "c:/mnt/path4",
				Name:      "disk4",
				ReadOnly:  false,
			},
			{
				MountPath: "c:/mnt/path5",
				Name:      "disk5",
				ReadOnly:  false,
			},
			{
				MountPath: `\mnt\path6`,
				Name:      "disk6",
				ReadOnly:  false,
			},
			{
				MountPath: `/mnt/path7`,
				Name:      "disk7",
				ReadOnly:  false,
			},
			{
				MountPath: `\\.\pipe\pipe1`,
				Name:      "pipe1",
				ReadOnly:  false,
			},
		},
	}

	podVolumes := kubecontainer.VolumeMap{
		"disk":  kubecontainer.VolumeInfo{Mounter: &stubVolume{path: "c:/mnt/disk"}},
		"disk4": kubecontainer.VolumeInfo{Mounter: &stubVolume{path: "c:/mnt/host"}},
		"disk5": kubecontainer.VolumeInfo{Mounter: &stubVolume{path: "c:/var/lib/kubelet/podID/volumes/empty/disk5"}},
		"disk6": kubecontainer.VolumeInfo{Mounter: &stubVolume{path: `/mnt/disk6`}},
		"disk7": kubecontainer.VolumeInfo{Mounter: &stubVolume{path: `\mnt\disk7`}},
		"pipe1": kubecontainer.VolumeInfo{Mounter: &stubVolume{path: `\\.\pipe\pipe1`}},
	}

	pod := v1.Pod{
		Spec: v1.PodSpec{
			HostNetwork: true,
		},
	}

	fhu := hostutil.NewFakeHostUtil(nil)
	fsp := &subpath.FakeSubpath{}
	podDir, err := os.MkdirTemp("", "test-rotate-logs")
	require.NoError(t, err)
	defer os.RemoveAll(podDir)
	mounts, _, err := makeMounts(logger, &pod, podDir, &container, "fakepodname", "", []string{""}, podVolumes, fhu, fsp, nil, false, nil)
	require.NoError(t, err)

	expectedMounts := []kubecontainer.Mount{
		{
			Name:           "disk",
			ContainerPath:  "c:/etc/hosts",
			HostPath:       "c:/mnt/disk",
			ReadOnly:       false,
			SELinuxRelabel: false,
		},
		{
			Name:           "disk",
			ContainerPath:  "c:/mnt/path3",
			HostPath:       "c:/mnt/disk",
			ReadOnly:       true,
			SELinuxRelabel: false,
		},
		{
			Name:           "disk4",
			ContainerPath:  "c:/mnt/path4",
			HostPath:       "c:/mnt/host",
			ReadOnly:       false,
			SELinuxRelabel: false,
		},
		{
			Name:           "disk5",
			ContainerPath:  "c:/mnt/path5",
			HostPath:       "c:/var/lib/kubelet/podID/volumes/empty/disk5",
			ReadOnly:       false,
			SELinuxRelabel: false,
		},
		{
			Name:           "disk6",
			ContainerPath:  `c:\mnt\path6`,
			HostPath:       `c:/mnt/disk6`,
			ReadOnly:       false,
			SELinuxRelabel: false,
		},
		{
			Name:           "disk7",
			ContainerPath:  `c:/mnt/path7`,
			HostPath:       `c:\mnt\disk7`,
			ReadOnly:       false,
			SELinuxRelabel: false,
		},
		{
			Name:           "pipe1",
			ContainerPath:  `\\.\pipe\pipe1`,
			HostPath:       `\\.\pipe\pipe1`,
			ReadOnly:       false,
			SELinuxRelabel: false,
		},
		{
			Name:           "k8s-managed-etc-hosts",
			ContainerPath:  `C:\Windows\System32\drivers\etc\hosts`,
			HostPath:       filepath.Join(podDir, "etc-hosts"),
			ReadOnly:       false,
			SELinuxRelabel: true,
		},
	}
	assert.Equal(t, expectedMounts, mounts, "mounts of container %+v", container)
}

func TestWindowsCPULimitEqualAfterRoundTrip(t *testing.T) {
	tests := []struct {
		name      string
		allocated int64
		readback  int64
		cpuCount  int64
		want      bool
	}{
		{name: "1500m truncates to 1499m on 16 cores", allocated: 1500, readback: 1499, cpuCount: 16, want: true},
		{name: "exact value matches", allocated: 1000, readback: 1000, cpuCount: 4, want: true},
		{name: "distinct readback does not match", allocated: 1500, readback: 1000, cpuCount: 16, want: false},
		{name: "clamped above 10000 matches full node capacity", allocated: 32000, readback: 16000, cpuCount: 16, want: true},
		{name: "zero allocated returns false", allocated: 0, readback: 0, cpuCount: 16, want: false},
		{name: "zero cpuCount returns false", allocated: 1500, readback: 1499, cpuCount: 0, want: false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, windowsCPULimitEqualAfterRoundTrip(tc.allocated, tc.readback, tc.cpuCount))
		})
	}
}

func TestConvertContainerStatusResourcesWindowsCPURoundTrip(t *testing.T) {
	tCtx := ktesting.Init(t)
	cpuCount := int64(winstats.ProcessorCount())
	// Find an allocated milliCPU whose Windows CpuMaximum round-trip truncates (or falls back to exact on 1/2/5/10-core hosts).
	allocatedMilli := int64(1500)
	for candidate := int64(1001); candidate <= 2000; candidate++ {
		cpuMax := 10 * candidate / cpuCount
		if cpuMax >= 1 && cpuMax <= 10000 && cpuMax*cpuCount/10 != candidate {
			allocatedMilli = candidate
			break
		}
	}
	cpuMax := 10 * allocatedMilli / cpuCount
	if cpuMax < 1 {
		cpuMax = 1
	} else if cpuMax > 10000 {
		cpuMax = 10000
	}
	readbackMilli := cpuMax * cpuCount / 10

	testKubelet := newTestKubelet(t, false)
	defer testKubelet.Cleanup()

	pod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{UID: "win-cpu-roundtrip", Name: "win-cpu-roundtrip", Namespace: "default"},
		Spec: v1.PodSpec{
			Containers: []v1.Container{{
				Name: "app",
				Resources: v1.ResourceRequirements{
					Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(500, resource.DecimalSI)},
					Limits:   v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(allocatedMilli, resource.DecimalSI)},
				},
			}},
		},
	}
	podStatus := &kubecontainer.PodStatus{
		ID:        pod.UID,
		Name:      pod.Name,
		Namespace: pod.Namespace,
		ContainerStatuses: []*kubecontainer.Status{{
			Name:  "app",
			ID:    kubecontainer.ContainerID{Type: "containerd", ID: "app-id"},
			State: kubecontainer.ContainerStateRunning,
			Resources: &kubecontainer.ContainerResources{
				CPURequest: resource.NewMilliQuantity(500, resource.DecimalSI),
				CPULimit:   resource.NewMilliQuantity(readbackMilli, resource.DecimalSI),
			},
		}},
	}

	statuses := testKubelet.kubelet.convertToAPIContainerStatuses(tCtx, pod, podStatus, nil, pod.Spec.Containers, nil, false, podutil.Containers, false)
	require.Len(t, statuses, 1)
	require.NotNil(t, statuses[0].Resources)
	assert.Equal(t, allocatedMilli, statuses[0].Resources.Limits.Cpu().MilliValue())
}
