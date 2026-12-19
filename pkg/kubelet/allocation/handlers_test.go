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

package allocation

import (
	goruntime "runtime"
	"testing"

	"github.com/stretchr/testify/assert"

	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	"k8s.io/kubernetes/pkg/features"
	"k8s.io/kubernetes/pkg/kubelet/cm"
	containertest "k8s.io/kubernetes/pkg/kubelet/container/testing"
	kubetypes "k8s.io/kubernetes/pkg/kubelet/types"
)

// swapBehaviorRuntime lets a test return different swap behaviors for the
// desired and allocated pods, which the shared FakeRuntime (keyed by container
// name only) cannot express.
type swapBehaviorRuntime struct {
	*containertest.FakeRuntime
	behaviorFn func(pod *v1.Pod, c *v1.Container) kubetypes.SwapBehavior
}

func (r *swapBehaviorRuntime) GetContainerSwapBehavior(pod *v1.Pod, c *v1.Container) kubetypes.SwapBehavior {
	return r.behaviorFn(pod, c)
}

func TestDisallowResizeForSwappableContainers(t *testing.T) {
	const desiredMarker = "desired"
	mkPod := func(marker string, memReq, memLim, swap string, restartOnMemory bool) *v1.Pod {
		c := v1.Container{Name: "c", Resources: v1.ResourceRequirements{
			Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse(memReq)},
			Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse(memLim)},
		}}
		if swap != "" {
			c.Resources.Limits[v1.ResourceSwap] = resource.MustParse(swap)
		}
		if restartOnMemory {
			c.ResizePolicy = []v1.ContainerResizePolicy{{ResourceName: v1.ResourceMemory, RestartPolicy: v1.RestartContainer}}
		}
		return &v1.Pod{
			ObjectMeta: metav1.ObjectMeta{Name: "p", Annotations: map[string]string{"marker": marker}},
			Spec:       v1.PodSpec{Containers: []v1.Container{c}},
		}
	}
	// Mirrors GetContainerSwapBehavior on a LimitedSwap node: NoSwap once
	// requests.memory == limits.memory.
	limitedSwapNode := func(pod *v1.Pod, c *v1.Container) kubetypes.SwapBehavior {
		if c == nil {
			return kubetypes.LimitedSwap
		}
		if c.Resources.Requests.Memory().Cmp(*c.Resources.Limits.Memory()) == 0 {
			return kubetypes.NoSwap
		}
		return kubetypes.LimitedSwap
	}
	// Mirrors GetContainerSwapBehavior on a WorkloadControlledSwap node: only
	// containers with a swap limit at container or pod level are swap-enabled.
	workloadControlledNode := func(pod *v1.Pod, c *v1.Container) kubetypes.SwapBehavior {
		if c != nil && !cm.HasExplicitSwapLimit(pod, c) {
			return kubetypes.NoSwap
		}
		return kubetypes.WorkloadControlledSwap
	}
	noSwapNode := func(*v1.Pod, *v1.Container) kubetypes.SwapBehavior {
		return kubetypes.NoSwap
	}
	withPodSwap := func(pod *v1.Pod, swap string) *v1.Pod {
		pod.Spec.Resources = &v1.ResourceRequirements{
			Limits: v1.ResourceList{v1.ResourceSwap: resource.MustParse(swap)},
		}
		return pod
	}
	withPodMemory := func(pod *v1.Pod, request, limit string) *v1.Pod {
		if pod.Spec.Resources == nil {
			pod.Spec.Resources = &v1.ResourceRequirements{Limits: v1.ResourceList{}}
		}
		pod.Spec.Resources.Requests = v1.ResourceList{v1.ResourceMemory: resource.MustParse(request)}
		pod.Spec.Resources.Limits[v1.ResourceMemory] = resource.MustParse(limit)
		return pod
	}
	withExtraContainer := func(pod *v1.Pod, swap string) *v1.Pod {
		c := v1.Container{Name: "extra", Resources: v1.ResourceRequirements{
			Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("64Mi")},
		}}
		if swap != "" {
			c.Resources.Limits = v1.ResourceList{v1.ResourceSwap: resource.MustParse(swap)}
		}
		pod.Spec.Containers = append(pod.Spec.Containers, c)
		return pod
	}
	withInitContainerSwap := func(pod *v1.Pod, swap string, restartable bool) *v1.Pod {
		ic := v1.Container{Name: "init", Resources: v1.ResourceRequirements{
			Limits: v1.ResourceList{v1.ResourceSwap: resource.MustParse(swap)},
		}}
		if restartable {
			ic.RestartPolicy = new(v1.ContainerRestartPolicyAlways)
		}
		pod.Spec.InitContainers = []v1.Container{ic}
		return pod
	}

	for _, tc := range []struct {
		name       string
		gate       bool
		behavior   func(*v1.Pod, *v1.Container) kubetypes.SwapBehavior
		allocated  *v1.Pod
		desired    *v1.Pod
		disallowed bool
	}{
		{
			name: "gate off: LimitedSwap memory request change is infeasible (legacy)",
			gate: false, behavior: limitedSwapNode,
			allocated: mkPod("", "1Gi", "4Gi", "", false), desired: mkPod(desiredMarker, "2Gi", "4Gi", "", false),
			disallowed: true,
		},
		{
			name: "gate on: LimitedSwap memory request change flows (validated swap delta)",
			gate: true, behavior: limitedSwapNode,
			allocated: mkPod("", "1Gi", "4Gi", "", false), desired: mkPod(desiredMarker, "2Gi", "4Gi", "", false),
			disallowed: false,
		},
		{
			name: "gate on: LimitedSwap memory request decrease is admitted (usage checked at actuation)",
			gate: true, behavior: limitedSwapNode,
			allocated: mkPod("", "4Gi", "8Gi", "", false), desired: mkPod(desiredMarker, "1Gi", "8Gi", "", false),
			disallowed: false,
		},
		{
			name: "gate on: LimitedSwap recalculating to 0 (request == limit) stays infeasible",
			gate: true, behavior: limitedSwapNode,
			allocated: mkPod("", "1Gi", "4Gi", "", false), desired: mkPod(desiredMarker, "4Gi", "4Gi", "", false),
			disallowed: true,
		},
		{
			name: "gate on: LimitedSwap limit-only resize recalculating to 0 (request == limit) is infeasible",
			gate: true, behavior: limitedSwapNode,
			allocated: mkPod("", "1Gi", "4Gi", "", false), desired: mkPod(desiredMarker, "1Gi", "1Gi", "", false),
			disallowed: true,
		},
		{
			name: "gate on: explicit limits.swap opts out of the recalculation rule",
			gate: true, behavior: limitedSwapNode,
			allocated: mkPod("", "1Gi", "4Gi", "256Mi", false), desired: mkPod(desiredMarker, "4Gi", "4Gi", "256Mi", false),
			disallowed: false,
		},
		{
			name: "gate on: RestartContainer memory policy bypasses the rule",
			gate: true, behavior: limitedSwapNode,
			allocated: mkPod("", "1Gi", "4Gi", "", true), desired: mkPod(desiredMarker, "4Gi", "4Gi", "", true),
			disallowed: false,
		},
		{
			name: "gate on: WorkloadControlledSwap node never blocks",
			gate: true, behavior: workloadControlledNode,
			allocated: mkPod("", "1Gi", "4Gi", "", false), desired: mkPod(desiredMarker, "4Gi", "4Gi", "", false),
			disallowed: false,
		},
		{
			name: "gate on: unchanged memory request is never evaluated",
			gate: true, behavior: limitedSwapNode,
			allocated: mkPod("", "1Gi", "4Gi", "", false), desired: mkPod(desiredMarker, "1Gi", "8Gi", "", false),
			disallowed: false,
		},
		{
			name: "gate on: container swap limit resize on NoSwap node is infeasible",
			gate: true, behavior: noSwapNode,
			allocated: mkPod("", "1Gi", "4Gi", "256Mi", false), desired: mkPod(desiredMarker, "1Gi", "4Gi", "512Mi", false),
			disallowed: true,
		},
		{
			name: "gate on: container swap limit resize on WorkloadControlledSwap node is allowed",
			gate: true, behavior: workloadControlledNode,
			allocated: mkPod("", "1Gi", "4Gi", "256Mi", false), desired: mkPod(desiredMarker, "1Gi", "4Gi", "512Mi", false),
			disallowed: false,
		},
		{
			name: "gate on: pod-level swap limit resize on NoSwap node is infeasible",
			gate: true, behavior: noSwapNode,
			allocated:  withPodSwap(mkPod("", "1Gi", "4Gi", "", false), "1Gi"),
			desired:    withPodSwap(mkPod(desiredMarker, "1Gi", "4Gi", "", false), "2Gi"),
			disallowed: true,
		},
		{
			name: "gate on: pod-level swap limit resize on WorkloadControlledSwap node is allowed",
			gate: true, behavior: workloadControlledNode,
			allocated:  withPodSwap(mkPod("", "1Gi", "4Gi", "", false), "1Gi"),
			desired:    withPodSwap(mkPod(desiredMarker, "1Gi", "4Gi", "", false), "2Gi"),
			disallowed: false,
		},
		{
			name: "gate on: init container swap limit resize on NoSwap node is infeasible",
			gate: true, behavior: noSwapNode,
			allocated:  withInitContainerSwap(mkPod("", "1Gi", "4Gi", "", false), "256Mi", false),
			desired:    withInitContainerSwap(mkPod(desiredMarker, "1Gi", "4Gi", "", false), "512Mi", false),
			disallowed: true,
		},
		{
			name: "gate on: sidecar swap limit resize on NoSwap node is infeasible",
			gate: true, behavior: noSwapNode,
			allocated:  withInitContainerSwap(mkPod("", "1Gi", "4Gi", "", false), "256Mi", true),
			desired:    withInitContainerSwap(mkPod(desiredMarker, "1Gi", "4Gi", "", false), "512Mi", true),
			disallowed: true,
		},
		{
			name: "gate off: pod-level memory request change with LimitedSwap is infeasible",
			gate: false, behavior: limitedSwapNode,
			allocated:  withPodMemory(mkPod("", "1Gi", "4Gi", "", false), "1Gi", "4Gi"),
			desired:    withPodMemory(mkPod(desiredMarker, "1Gi", "4Gi", "", false), "2Gi", "4Gi"),
			disallowed: true,
		},
		{
			name: "gate on: pod-level memory request change with LimitedSwap is infeasible",
			gate: true, behavior: limitedSwapNode,
			allocated:  withPodMemory(mkPod("", "1Gi", "4Gi", "", false), "1Gi", "4Gi"),
			desired:    withPodMemory(mkPod(desiredMarker, "1Gi", "4Gi", "", false), "2Gi", "4Gi"),
			disallowed: true,
		},
		{
			name: "gate on: pod-level memory request change with pod-level limits.swap is allowed",
			gate: true, behavior: limitedSwapNode,
			allocated:  withPodMemory(withPodSwap(mkPod("", "1Gi", "4Gi", "", false), "1Gi"), "1Gi", "4Gi"),
			desired:    withPodMemory(withPodSwap(mkPod(desiredMarker, "1Gi", "4Gi", "", false), "1Gi"), "2Gi", "4Gi"),
			disallowed: false,
		},
		{
			name: "gate on: adding a pod-level limits.swap on a LimitedSwap node is allowed",
			gate: true, behavior: limitedSwapNode,
			allocated:  withPodMemory(mkPod("", "1Gi", "4Gi", "", false), "1Gi", "4Gi"),
			desired:    withPodMemory(withPodSwap(mkPod(desiredMarker, "1Gi", "4Gi", "", false), "1Gi"), "1Gi", "4Gi"),
			disallowed: false,
		},
		{
			name: "gate on: pod-level memory request change on WorkloadControlledSwap node is allowed",
			gate: true, behavior: workloadControlledNode,
			allocated:  withPodMemory(mkPod("", "1Gi", "4Gi", "256Mi", false), "1Gi", "4Gi"),
			desired:    withPodMemory(mkPod(desiredMarker, "1Gi", "4Gi", "256Mi", false), "2Gi", "4Gi"),
			disallowed: false,
		},
		{
			name: "gate on: adding a container without swap on WorkloadControlledSwap node is allowed",
			gate: true, behavior: workloadControlledNode,
			allocated:  mkPod("", "1Gi", "4Gi", "256Mi", false),
			desired:    withExtraContainer(mkPod(desiredMarker, "1Gi", "4Gi", "256Mi", false), ""),
			disallowed: false,
		},
		{
			name: "gate on: removing a container without swap on WorkloadControlledSwap node is allowed",
			gate: true, behavior: workloadControlledNode,
			allocated:  withExtraContainer(mkPod("", "1Gi", "4Gi", "256Mi", false), ""),
			desired:    mkPod(desiredMarker, "1Gi", "4Gi", "256Mi", false),
			disallowed: false,
		},
		{
			name: "gate on: adding a container with limits.swap on WorkloadControlledSwap node is infeasible",
			gate: true, behavior: workloadControlledNode,
			allocated:  mkPod("", "1Gi", "4Gi", "", false),
			desired:    withExtraContainer(mkPod(desiredMarker, "1Gi", "4Gi", "", false), "128Mi"),
			disallowed: true,
		},
		{
			name: "gate on: adding a container under pod-level limits.swap on WorkloadControlledSwap node is infeasible",
			gate: true, behavior: workloadControlledNode,
			allocated:  withPodSwap(mkPod("", "1Gi", "4Gi", "", false), "1Gi"),
			desired:    withExtraContainer(withPodSwap(mkPod(desiredMarker, "1Gi", "4Gi", "", false), "1Gi"), ""),
			disallowed: true,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.WorkloadControlledSwap, tc.gate)
			rt := &swapBehaviorRuntime{FakeRuntime: &containertest.FakeRuntime{}, behaviorFn: tc.behavior}
			disallowed, msg := disallowResizeForSwappableContainers(rt, tc.desired, tc.allocated)
			assert.Equal(t, tc.disallowed, disallowed, "disallowed (msg=%q)", msg)
			if disallowed {
				assert.NotEmpty(t, msg)
			}
		})
	}
}

func TestDisallowResizeForMemoryBackedVolumes(t *testing.T) {
	mkPod := func(sizeLimit string) *v1.Pod {
		q := resource.MustParse(sizeLimit)
		return &v1.Pod{
			ObjectMeta: metav1.ObjectMeta{Name: "p"},
			Spec: v1.PodSpec{
				Volumes: []v1.Volume{{
					Name: "mem-vol",
					VolumeSource: v1.VolumeSource{
						EmptyDir: &v1.EmptyDirVolumeSource{
							Medium:    v1.StorageMediumMemory,
							SizeLimit: &q,
						},
					},
				}},
			},
		}
	}

	allocated := mkPod("100Mi")
	desired := mkPod("200Mi")

	t.Run("gate disabled rejects resize", func(t *testing.T) {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodVerticalScalingMemoryBackedVolumes, false)
		disallowed, _, reason := disallowResizeForMemoryBackedVolumes(desired, allocated, 2)
		assert.True(t, disallowed)
		assert.Equal(t, "memory_volume_resize_gate_off", reason)
	})

	t.Run("gate enabled on Windows or cgroups v1", func(t *testing.T) {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodVerticalScalingMemoryBackedVolumes, true)
		disallowed, msg, reason := disallowResizeForMemoryBackedVolumes(desired, allocated, 0)
		if goruntime.GOOS == "windows" {
			assert.True(t, disallowed)
			assert.Equal(t, "windows", reason)
			assert.Contains(t, msg, "Windows")
		} else {
			assert.False(t, disallowed)
		}

		disallowedV1, _, reasonV1 := disallowResizeForMemoryBackedVolumes(desired, allocated, 1)
		assert.True(t, disallowedV1)
		if goruntime.GOOS == "windows" {
			assert.Equal(t, "windows", reasonV1)
		} else {
			assert.Equal(t, "cgroups_v1_unsupported", reasonV1)
		}
	})
}
