//go:build linux

/*
Copyright 2015 The Kubernetes Authors.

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
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"testing"
	"time"

	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	"k8s.io/apimachinery/pkg/util/version"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	"k8s.io/klog/v2/ktesting"
	"k8s.io/kubernetes/pkg/apis/scheduling"
	pkgfeatures "k8s.io/kubernetes/pkg/features"
	kubeletconfig "k8s.io/kubernetes/pkg/kubelet/apis/config"
	kubetypes "k8s.io/kubernetes/pkg/kubelet/types"
	"k8s.io/utils/ptr"
)

func TestResourceConfigForPod(t *testing.T) {
	const Mi = int64(1024 * 1024)
	const Gi = int64(1024 * 1024 * 1024)
	defaultQuotaPeriod := uint64(100 * time.Millisecond / time.Microsecond) // in microseconds
	tunedQuotaPeriod := uint64(5 * time.Millisecond / time.Microsecond)     // in microseconds
	tunedQuota := int64(1 * time.Millisecond / time.Microsecond)

	minShares := uint64(MinShares)
	burstableShares := MilliCPUToShares(100)
	memoryQuantity := resource.MustParse("200Mi")
	burstableMemory := memoryQuantity.Value()
	burstablePartialShares := MilliCPUToShares(200)
	burstableQuota := MilliCPUToQuota(200, int64(defaultQuotaPeriod))
	guaranteedShares := MilliCPUToShares(100)
	guaranteedQuota := MilliCPUToQuota(100, int64(defaultQuotaPeriod))
	guaranteedTunedQuota := MilliCPUToQuota(100, int64(tunedQuotaPeriod))
	memoryQuantity = resource.MustParse("100Mi")
	cpuNoLimit := int64(-1)
	guaranteedMemory := memoryQuantity.Value()
	testCases := []struct {
		description                        string
		pod                                *v1.Pod
		expected                           *ResourceConfig
		enforceCPULimits                   bool
		quotaPeriod                        uint64 // in microseconds
		podLevelResourcesEnabled           bool
		draNodeAllocatableResourcesEnabled bool
	}{
		{
			description: "besteffort",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Resources: getResourceRequirements(getResourceList("", ""), getResourceList("", "")),
						},
					},
				},
			},
			enforceCPULimits: true,
			quotaPeriod:      defaultQuotaPeriod,
			expected:         &ResourceConfig{CPUShares: &minShares},
		},
		{
			description: "burstable-no-limits",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Resources: getResourceRequirements(getResourceList("100m", "100Mi"), getResourceList("", "")),
						},
					},
				},
			},
			enforceCPULimits: true,
			quotaPeriod:      defaultQuotaPeriod,
			expected:         &ResourceConfig{CPUShares: &burstableShares},
		},
		{
			description: "burstable-with-limits",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Resources: getResourceRequirements(getResourceList("100m", "100Mi"), getResourceList("200m", "200Mi")),
						},
					},
				},
			},
			enforceCPULimits: true,
			quotaPeriod:      defaultQuotaPeriod,
			expected:         &ResourceConfig{CPUShares: &burstableShares, CPUQuota: &burstableQuota, CPUPeriod: &defaultQuotaPeriod, Memory: &burstableMemory},
		},
		{
			description: "burstable-with-limits-no-cpu-enforcement",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Resources: getResourceRequirements(getResourceList("100m", "100Mi"), getResourceList("200m", "200Mi")),
						},
					},
				},
			},
			enforceCPULimits: false,
			quotaPeriod:      defaultQuotaPeriod,
			expected:         &ResourceConfig{CPUShares: &burstableShares, CPUQuota: &cpuNoLimit, CPUPeriod: &defaultQuotaPeriod, Memory: &burstableMemory},
		},
		{
			description: "burstable-partial-limits",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Resources: getResourceRequirements(getResourceList("100m", "100Mi"), getResourceList("200m", "200Mi")),
						},
						{
							Resources: getResourceRequirements(getResourceList("100m", "100Mi"), getResourceList("", "")),
						},
					},
				},
			},
			enforceCPULimits: true,
			quotaPeriod:      defaultQuotaPeriod,
			expected:         &ResourceConfig{CPUShares: &burstablePartialShares},
		},
		{
			description: "burstable-with-limits-with-tuned-quota",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Resources: getResourceRequirements(getResourceList("100m", "100Mi"), getResourceList("200m", "200Mi")),
						},
					},
				},
			},
			enforceCPULimits: true,
			quotaPeriod:      tunedQuotaPeriod,
			expected:         &ResourceConfig{CPUShares: &burstableShares, CPUQuota: &tunedQuota, CPUPeriod: &tunedQuotaPeriod, Memory: &burstableMemory},
		},
		{
			description: "burstable-with-limits-no-cpu-enforcement-with-tuned-quota",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Resources: getResourceRequirements(getResourceList("100m", "100Mi"), getResourceList("200m", "200Mi")),
						},
					},
				},
			},
			enforceCPULimits: false,
			quotaPeriod:      tunedQuotaPeriod,
			expected:         &ResourceConfig{CPUShares: &burstableShares, CPUQuota: &cpuNoLimit, CPUPeriod: &tunedQuotaPeriod, Memory: &burstableMemory},
		},
		{
			description: "burstable-partial-limits-with-tuned-quota",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Resources: getResourceRequirements(getResourceList("100m", "100Mi"), getResourceList("200m", "200Mi")),
						},
						{
							Resources: getResourceRequirements(getResourceList("100m", "100Mi"), getResourceList("", "")),
						},
					},
				},
			},
			enforceCPULimits: true,
			quotaPeriod:      tunedQuotaPeriod,
			expected:         &ResourceConfig{CPUShares: &burstablePartialShares},
		},
		{
			description: "guaranteed",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Resources: getResourceRequirements(getResourceList("100m", "100Mi"), getResourceList("100m", "100Mi")),
						},
					},
				},
			},
			enforceCPULimits: true,
			quotaPeriod:      defaultQuotaPeriod,
			expected:         &ResourceConfig{CPUShares: &guaranteedShares, CPUQuota: &guaranteedQuota, CPUPeriod: &defaultQuotaPeriod, Memory: &guaranteedMemory},
		},
		{
			description: "guaranteed-no-cpu-enforcement",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Resources: getResourceRequirements(getResourceList("100m", "100Mi"), getResourceList("100m", "100Mi")),
						},
					},
				},
			},
			enforceCPULimits: false,
			quotaPeriod:      defaultQuotaPeriod,
			expected:         &ResourceConfig{CPUShares: &guaranteedShares, CPUQuota: &cpuNoLimit, CPUPeriod: &defaultQuotaPeriod, Memory: &guaranteedMemory},
		},
		{
			description: "guaranteed-with-tuned-quota",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Resources: getResourceRequirements(getResourceList("100m", "100Mi"), getResourceList("100m", "100Mi")),
						},
					},
				},
			},
			enforceCPULimits: true,
			quotaPeriod:      tunedQuotaPeriod,
			expected:         &ResourceConfig{CPUShares: &guaranteedShares, CPUQuota: &guaranteedTunedQuota, CPUPeriod: &tunedQuotaPeriod, Memory: &guaranteedMemory},
		},
		{
			description: "guaranteed-no-cpu-enforcement-with-tuned-quota",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Resources: getResourceRequirements(getResourceList("100m", "100Mi"), getResourceList("100m", "100Mi")),
						},
					},
				},
			},
			enforceCPULimits: false,
			quotaPeriod:      tunedQuotaPeriod,
			expected:         &ResourceConfig{CPUShares: &guaranteedShares, CPUQuota: &cpuNoLimit, CPUPeriod: &tunedQuotaPeriod, Memory: &guaranteedMemory},
		},
		{
			description: "burstable-partial-limits-with-init-containers",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Resources: getResourceRequirements(getResourceList("100m", "100m"), getResourceList("100m", "100Mi")),
						},
						{
							Resources: getResourceRequirements(getResourceList("100m", "100m"), getResourceList("", "")),
						},
					},
					InitContainers: []v1.Container{
						{
							Resources: getResourceRequirements(getResourceList("100m", "100m"), getResourceList("100m", "100Mi")),
						},
						{
							Resources: getResourceRequirements(getResourceList("100m", "100m"), getResourceList("", "")),
						},
					},
				},
			},
			enforceCPULimits: true,
			quotaPeriod:      tunedQuotaPeriod,
			expected:         &ResourceConfig{CPUShares: &burstablePartialShares},
		},
		{
			description: "besteffort-with-pod-level-resources-enabled",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: getResourceList("", ""),
						Limits:   getResourceList("", ""),
					},
					Containers: []v1.Container{
						{
							Resources: getResourceRequirements(getResourceList("", ""), getResourceList("", "")),
						},
					},
				},
			},
			podLevelResourcesEnabled: true,
			enforceCPULimits:         true,
			quotaPeriod:              defaultQuotaPeriod,
			expected:                 &ResourceConfig{CPUShares: &minShares},
		},
		{
			description: "burstable-with-pod-level-requests",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: getResourceList("100m", "100Mi"),
					},
					Containers: []v1.Container{
						{
							Name: "Container with no resources",
						},
					},
				},
			},
			podLevelResourcesEnabled: true,
			enforceCPULimits:         true,
			quotaPeriod:              defaultQuotaPeriod,
			expected:                 &ResourceConfig{CPUShares: &burstableShares},
		},
		{
			description: "burstable-with-pod-and-container-level-requests",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: getResourceList("100m", "100Mi"),
					},
					Containers: []v1.Container{
						{
							Name:      "Container with resources",
							Resources: getResourceRequirements(getResourceList("10m", "50Mi"), getResourceList("", "")),
						},
					},
				},
			},
			podLevelResourcesEnabled: true,
			enforceCPULimits:         true,
			quotaPeriod:              defaultQuotaPeriod,
			expected:                 &ResourceConfig{CPUShares: &burstableShares},
		},
		{
			description: "burstable-with-pod-level-resources",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: getResourceList("100m", "100Mi"),
						Limits:   getResourceList("200m", "200Mi"),
					},
					Containers: []v1.Container{
						{
							Name: "Container with no resources",
						},
					},
				},
			},
			podLevelResourcesEnabled: true,
			enforceCPULimits:         true,
			quotaPeriod:              defaultQuotaPeriod,
			expected:                 &ResourceConfig{CPUShares: &burstableShares, CPUQuota: &burstableQuota, CPUPeriod: &defaultQuotaPeriod, Memory: &burstableMemory},
		},
		{
			description: "burstable-with-pod-and-container-level-resources",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: getResourceList("100m", "100Mi"),
						Limits:   getResourceList("200m", "200Mi"),
					},
					Containers: []v1.Container{
						{
							Name:      "Container with resources",
							Resources: getResourceRequirements(getResourceList("10m", "50Mi"), getResourceList("50m", "100Mi")),
						},
					},
				},
			},
			podLevelResourcesEnabled: true,
			enforceCPULimits:         true,
			quotaPeriod:              defaultQuotaPeriod,
			expected:                 &ResourceConfig{CPUShares: &burstableShares, CPUQuota: &burstableQuota, CPUPeriod: &defaultQuotaPeriod, Memory: &burstableMemory},
		},
		{
			description: "burstable-with-partial-pod-level-resources-limits",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: getResourceList("200m", "300Mi"),
					},
					Containers: []v1.Container{
						{
							Name:      "Container with guaranteed resources",
							Resources: getResourceRequirements(getResourceList("200m", "200Mi"), getResourceList("200m", "200Mi")),
						},
					},
				},
			},
			podLevelResourcesEnabled: true,
			enforceCPULimits:         true,
			quotaPeriod:              defaultQuotaPeriod,
			expected:                 &ResourceConfig{CPUShares: &burstablePartialShares, CPUQuota: &burstableQuota, CPUPeriod: &defaultQuotaPeriod, Memory: &burstableMemory},
		},
		{
			description: "guaranteed-with-pod-level-resources",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: getResourceList("100m", "100Mi"),
						Limits:   getResourceList("100m", "100Mi"),
					},
					Containers: []v1.Container{
						{
							Name: "Container with no resources",
						},
					},
				},
			},
			podLevelResourcesEnabled: true,
			enforceCPULimits:         true,
			quotaPeriod:              defaultQuotaPeriod,
			expected:                 &ResourceConfig{CPUShares: &guaranteedShares, CPUQuota: &guaranteedQuota, CPUPeriod: &defaultQuotaPeriod, Memory: &guaranteedMemory},
		},
		{
			description: "guaranteed-with-pod-and-container-level-resources",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: getResourceList("100m", "100Mi"),
						Limits:   getResourceList("100m", "100Mi"),
					},
					Containers: []v1.Container{
						{
							Name:      "Container with resources",
							Resources: getResourceRequirements(getResourceList("10m", "50Mi"), getResourceList("50m", "100Mi")),
						},
					},
				},
			},
			podLevelResourcesEnabled: true,
			enforceCPULimits:         true,
			quotaPeriod:              defaultQuotaPeriod,
			expected:                 &ResourceConfig{CPUShares: &guaranteedShares, CPUQuota: &guaranteedQuota, CPUPeriod: &defaultQuotaPeriod, Memory: &guaranteedMemory},
		},
		{
			description: "guaranteed-pod-level-resources-with-init-containers",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: getResourceList("100m", "100Mi"),
						Limits:   getResourceList("100m", "100Mi"),
					},
					Containers: []v1.Container{
						{
							Name:      "Container with resources",
							Resources: getResourceRequirements(getResourceList("10m", "50Mi"), getResourceList("50m", "50Mi")),
						},
					},
					InitContainers: []v1.Container{
						{
							Name:      "Container with resources",
							Resources: getResourceRequirements(getResourceList("10m", "50Mi"), getResourceList("50m", "50Mi")),
						},
					},
				},
			},
			podLevelResourcesEnabled: true,
			enforceCPULimits:         true,
			quotaPeriod:              defaultQuotaPeriod,
			expected:                 &ResourceConfig{CPUShares: &guaranteedShares, CPUQuota: &guaranteedQuota, CPUPeriod: &defaultQuotaPeriod, Memory: &guaranteedMemory},
		},
		{
			description: "burstable-with-dra-direct-claims",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Resources: getResourceRequirements(
								getResourceList("1", "200Mi"), // requests
								getResourceList("3", "500Mi"), // limits
							),
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
						},
						{
							ContainerName: "c1",
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
						},
					},
				},
			},
			draNodeAllocatableResourcesEnabled: true,
			enforceCPULimits:                   true,
			quotaPeriod:                        defaultQuotaPeriod,
			// CPUShares: c1 request (1) + direct claim (2)
			// CPUQuota: c1 limit (3) + direct claim (2)
			expected: &ResourceConfig{CPUShares: new(MilliCPUToShares((1 + 2) * 1000)), CPUQuota: new(MilliCPUToQuota((3+2)*1000, int64(defaultQuotaPeriod))), CPUPeriod: &defaultQuotaPeriod, Memory: new(500 * Mi)},
		},
		{
			description: "burstable-with-dra-overhead-claims",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: getResourceRequirements(
								getResourceList("1", "200Mi"), // requests
								getResourceList("3", "500Mi"), // limits
							),
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("400Mi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("400Mi")},
						},
						{
							ContainerName: "c1",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("100Mi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("400Mi")},
						},
					},
				},
			},
			draNodeAllocatableResourcesEnabled: true,
			enforceCPULimits:                   true,
			quotaPeriod:                        defaultQuotaPeriod,
			// Memory: c1 limit (500) + perPodRef overhead (300) + perContainerRef overhead * 1 container (100 * 1)
			expected: &ResourceConfig{CPUShares: new(MilliCPUToShares(1 * 1000)), CPUQuota: new(MilliCPUToQuota(3*1000, int64(defaultQuotaPeriod))), CPUPeriod: &defaultQuotaPeriod, Memory: new((500 + 300 + 100) * Mi)},
		},
		{
			description: "burstable-with-dra-combined-mapping-and-overhead-claims",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: getResourceRequirements(
								getResourceList("1", "200Mi"), // requests
								getResourceList("3", "500Mi"), // limits
							),
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("4500m"), v1.ResourceMemory: resource.MustParse("500Mi")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("4500m"), v1.ResourceMemory: resource.MustParse("500Mi")},
						},
						{
							ContainerName: "c1",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("1500m"), v1.ResourceMemory: resource.MustParse("100Mi")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("4500m"), v1.ResourceMemory: resource.MustParse("500Mi")},
						},
					},
				},
			},
			draNodeAllocatableResourcesEnabled: true,
			enforceCPULimits:                   true,
			quotaPeriod:                        defaultQuotaPeriod,
			// CPUShares: c1 request (1) + mapping (2) + overhead PerPod (1) + overhead PerContainer (1.5) = 5.5 CPUs
			// CPUQuota: c1 limit (3) + mapping (2) + overhead PerPod (1) + overhead PerContainer (1.5) = 7.5 CPUs
			// Memory: c1 limit (500) + mapping (100) + overhead PerPod (300) + overhead PerContainer (100) = 1000 Mi
			expected: &ResourceConfig{
				CPUShares: new(MilliCPUToShares(5500)),
				CPUQuota:  new(MilliCPUToQuota(7500, int64(defaultQuotaPeriod))),
				CPUPeriod: &defaultQuotaPeriod,
				Memory:    new(1000 * Mi),
			},
		},
		{
			description: "burstable-with-dra-init-only-percontainer-overhead-claim",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					InitContainers: []v1.Container{
						{
							Name: "ic1",
							Resources: getResourceRequirements(
								getResourceList("500m", "100Mi"), // requests
								getResourceList("1", "200Mi"),    // limits
							),
						},
					},
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: getResourceRequirements(
								getResourceList("1", "200Mi"), // requests
								getResourceList("2", "400Mi"), // limits
							),
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("1500m"), v1.ResourceMemory: resource.MustParse("200Mi")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("1500m"), v1.ResourceMemory: resource.MustParse("200Mi")},
						},
						{
							ContainerName: "ic1",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("2"), v1.ResourceMemory: resource.MustParse("300Mi")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("2"), v1.ResourceMemory: resource.MustParse("300Mi")},
						},
					},
				},
			},
			draNodeAllocatableResourcesEnabled: true,
			enforceCPULimits:                   true,
			quotaPeriod:                        defaultQuotaPeriod,
			// The pod level entry has what ic1's PerContainer overhead (2 CPUs, 300Mi) adds to the peak of
			// the spec requests, in its requests and limits:
			// max(c1 (1), ic1 (0.5) + 2) - max(c1 (1), ic1 (0.5)) = 1.5 CPUs
			// max(c1 (200), ic1 (100) + 300) - max(c1 (200), ic1 (100)) = 200 Mi
			// CPUShares: max(c1 request (1), ic1 request (0.5)) + 1.5 = 2.5 CPUs
			// CPUQuota: max(c1 limit (2), ic1 limit (1)) + 1.5 = 3.5 CPUs
			// Memory: max(c1 limit (400), ic1 limit (200)) + 200 = 600 Mi
			expected: &ResourceConfig{
				CPUShares: new(MilliCPUToShares(2500)),
				CPUQuota:  new(MilliCPUToQuota(3500, int64(defaultQuotaPeriod))),
				CPUPeriod: &defaultQuotaPeriod,
				Memory:    new(600 * Mi),
			},
		},
		{
			description: "burstable-with-dra-feature-gate-disabled",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Resources: getResourceRequirements(
								getResourceList("1", "200Mi"), // requests
								getResourceList("3", "500Mi"), // limits
							),
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
						},
						{
							ContainerName: "c1",
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
						},
					},
				},
			},
			draNodeAllocatableResourcesEnabled: false,
			enforceCPULimits:                   true,
			quotaPeriod:                        defaultQuotaPeriod,
			// DRA values not added
			expected: &ResourceConfig{CPUShares: new(MilliCPUToShares(1 * 1000)), CPUQuota: new(MilliCPUToQuota(3*1000, int64(defaultQuotaPeriod))), CPUPeriod: &defaultQuotaPeriod, Memory: new(500 * Mi)},
		},
		{
			description: "burstable-with-dra-hugepages-only",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Resources: getResourceRequirements(
								getResourceList("1", "200Mi"), // requests
								getResourceList("3", "500Mi"), // limits
							),
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceName(v1.ResourceHugePagesPrefix + "1Gi"): resource.MustParse("2Gi")},
							Limits:        v1.ResourceList{v1.ResourceName(v1.ResourceHugePagesPrefix + "1Gi"): resource.MustParse("2Gi")},
						},
						{
							ContainerName: "c1",
							Limits:        v1.ResourceList{v1.ResourceName(v1.ResourceHugePagesPrefix + "1Gi"): resource.MustParse("2Gi")},
						},
					},
				},
			},
			draNodeAllocatableResourcesEnabled: true,
			enforceCPULimits:                   true,
			quotaPeriod:                        defaultQuotaPeriod,
			expected: &ResourceConfig{
				CPUShares: new(MilliCPUToShares(1 * 1000)),
				CPUQuota:  new(MilliCPUToQuota(3*1000, int64(defaultQuotaPeriod))),
				CPUPeriod: &defaultQuotaPeriod,
				Memory:    ptr.To(500 * Mi),
				HugePageLimit: map[int64]int64{
					// HugePageLimit: DRA claim hugepage allocation of 2 x 1Gi
					1 * Gi: 2 * Gi,
				},
			},
		},
		{
			description: "burstable-with-dra-and-pod-level-resources",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: getResourceList("4", "600Mi"),
						Limits:   getResourceList("8", "900Mi"),
					},
					Containers: []v1.Container{
						{
							Name: "c1",
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("2"), v1.ResourceMemory: resource.MustParse("300Mi")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("2"), v1.ResourceMemory: resource.MustParse("300Mi")},
						},
						{
							ContainerName: "c1",
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("2"), v1.ResourceMemory: resource.MustParse("300Mi")},
						},
					},
				},
			},
			podLevelResourcesEnabled:           true,
			draNodeAllocatableResourcesEnabled: true,
			enforceCPULimits:                   true,
			quotaPeriod:                        defaultQuotaPeriod,
			// pod-level resources override DRA CPU/Memory
			expected: &ResourceConfig{
				CPUShares: new(MilliCPUToShares(4 * 1000)),
				CPUQuota:  new(MilliCPUToQuota(8*1000, int64(defaultQuotaPeriod))),
				CPUPeriod: &defaultQuotaPeriod,
				Memory:    ptr.To(900 * Mi),
			},
		},
		{
			description: "burstable-with-multiple-dra-claims",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: getResourceRequirements(
								getResourceList("100m", "200Mi"), // requests
								getResourceList("300m", "500Mi"), // limits
							),
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("300m")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("300m")},
						},
						{
							ContainerName: "c1",
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("300m")},
						},
					},
				},
			},
			draNodeAllocatableResourcesEnabled: true,
			enforceCPULimits:                   true,
			quotaPeriod:                        defaultQuotaPeriod,
			// CPUShares: c1 request (100) + claim 1 CPU (100) + claim 2 CPU (200)
			// CPUQuota: c1 limit (300) + claim 1 CPU (100) + claim 2 CPU (200)
			expected: &ResourceConfig{
				CPUShares: new(MilliCPUToShares(100 + 100 + 200)),
				CPUQuota:  new(MilliCPUToQuota(300+100+200, int64(defaultQuotaPeriod))),
				CPUPeriod: &defaultQuotaPeriod,
				Memory:    ptr.To(500 * Mi),
			},
		},
		{
			description: "burstable-with-multiple-containers-referencing-overhead-claim",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: getResourceRequirements(
								getResourceList("100m", "200Mi"), // requests
								getResourceList("300m", "500Mi"), // limits
							),
						},
						{
							Name: "c2",
							Resources: getResourceRequirements(
								getResourceList("200m", "300Mi"), // requests
								getResourceList("400m", "600Mi"), // limits
							),
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("400Mi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("400Mi")},
						},
						{
							ContainerName: "c1",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("100Mi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("300Mi")},
						},
						{
							ContainerName: "c2",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("100Mi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("300Mi")},
						},
					},
				},
			},
			draNodeAllocatableResourcesEnabled: true,
			enforceCPULimits:                   true,
			quotaPeriod:                        defaultQuotaPeriod,
			expected: &ResourceConfig{
				CPUShares: new(MilliCPUToShares(100 + 200)),
				CPUQuota:  new(MilliCPUToQuota(300+400, int64(defaultQuotaPeriod))),
				CPUPeriod: &defaultQuotaPeriod,
				// Memory: c1 limit (500) + c2 limit (600) + perPodRef (200) + perContainerRef * 2 containers (100 * 2)
				Memory: ptr.To((500 + 600 + 200 + 100*2) * Mi),
			},
		},
		{
			description: "burstable-with-direct-claim-shared-by-two-containers",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: getResourceRequirements(
								getResourceList("1", "200Mi"), // requests
								getResourceList("3", "500Mi"), // limits
							),
						},
						{
							Name: "c2",
							Resources: getResourceRequirements(
								getResourceList("2", "300Mi"), // requests
								getResourceList("4", "600Mi"), // limits
							),
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("2"), v1.ResourceMemory: resource.MustParse("400Mi")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("2"), v1.ResourceMemory: resource.MustParse("400Mi")},
						},
						{
							ContainerName: "c1",
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("2"), v1.ResourceMemory: resource.MustParse("400Mi")},
						},
						{
							ContainerName: "c2",
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("2"), v1.ResourceMemory: resource.MustParse("400Mi")},
						},
					},
				},
			},
			draNodeAllocatableResourcesEnabled: true,
			enforceCPULimits:                   true,
			quotaPeriod:                        defaultQuotaPeriod,
			expected: &ResourceConfig{
				// CPUShares: c1 request (1) + c2 request (2) + direct claim CPU (2) (shared direct resources are not multiplied)
				CPUShares: new(MilliCPUToShares((1 + 2 + 2) * 1000)),
				// CPUQuota: c1 limit (3) + c2 limit (4) + direct claim CPU (2)
				CPUQuota:  new(MilliCPUToQuota((3+4+2)*1000, int64(defaultQuotaPeriod))),
				CPUPeriod: &defaultQuotaPeriod,
				// Memory: c1 limit (500) + c2 limit (600) + direct claim memory (400)
				Memory: ptr.To((500 + 600 + 400) * Mi),
			},
		},
		{
			description: "besteffort-with-dra-direct-claims",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "c1",
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("2"), v1.ResourceMemory: resource.MustParse("400Mi")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("2"), v1.ResourceMemory: resource.MustParse("400Mi")},
						},
						{
							ContainerName: "c1",
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("2"), v1.ResourceMemory: resource.MustParse("400Mi")},
						},
					},
				},
			},
			draNodeAllocatableResourcesEnabled: true,
			enforceCPULimits:                   true,
			quotaPeriod:                        defaultQuotaPeriod,
			// set min shares with DRA and without spec requests
			expected: &ResourceConfig{
				CPUShares: new(uint64(MinShares)),
				Memory:    nil,
			},
		},
		{
			description: "guaranteed-with-dra-direct-claims",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: getResourceRequirements(
								getResourceList("1", "300Mi"), // requests
								getResourceList("1", "300Mi"), // limits
							),
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("2"), v1.ResourceMemory: resource.MustParse("400Mi")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("2"), v1.ResourceMemory: resource.MustParse("400Mi")},
						},
						{
							ContainerName: "c1",
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("2"), v1.ResourceMemory: resource.MustParse("400Mi")},
						},
					},
				},
			},
			draNodeAllocatableResourcesEnabled: true,
			enforceCPULimits:                   true,
			quotaPeriod:                        defaultQuotaPeriod,
			expected: &ResourceConfig{
				// CPUShares: c1 request (1) + direct claim CPU (2)
				CPUShares: new(MilliCPUToShares((1 + 2) * 1000)),
				// CPUQuota: c1 limit (1) + direct claim CPU (2)
				CPUQuota:  new(MilliCPUToQuota((1+2)*1000, int64(defaultQuotaPeriod))),
				CPUPeriod: &defaultQuotaPeriod,
				// Memory: c1 limit (300) + direct claim memory (400)
				Memory: ptr.To((300 + 400) * Mi),
			},
		},
	}

	for _, testCase := range testCases {
		t.Run(testCase.description, func(t *testing.T) {
			if !testCase.podLevelResourcesEnabled {
				featuregatetesting.SetFeatureGateEmulationVersionDuringTest(t, utilfeature.DefaultFeatureGate, version.MustParse("1.37"))
			}
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.PodLevelResources, testCase.podLevelResourcesEnabled)
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.DRANodeAllocatableResources, testCase.draNodeAllocatableResourcesEnabled)
			actual := ResourceConfigForPod(testCase.pod, testCase.enforceCPULimits, testCase.quotaPeriod, false, kubeletconfig.NoneMemoryReservationPolicy)
			if !reflect.DeepEqual(actual.CPUPeriod, testCase.expected.CPUPeriod) {
				t.Errorf("cpu period not as expected. Expected: %v, Actual:%v", *testCase.expected.CPUPeriod, *actual.CPUPeriod)
			}
			if !reflect.DeepEqual(actual.CPUQuota, testCase.expected.CPUQuota) {
				t.Errorf("cpu quota not as expected. Expected: %v, Actual:%v", *testCase.expected.CPUQuota, *actual.CPUQuota)
			}
			if !reflect.DeepEqual(actual.CPUShares, testCase.expected.CPUShares) {
				t.Errorf("cpu shares not as expected. Expected: %v, Actual:%v", *testCase.expected.CPUShares, *actual.CPUShares)
			}
			if !reflect.DeepEqual(actual.Memory, testCase.expected.Memory) {
				t.Errorf("memory not as expected. Expected: %v, Actual:%v", *testCase.expected.Memory, *actual.Memory)
			}
			if len(testCase.expected.HugePageLimit) > 0 || len(actual.HugePageLimit) > 0 {
				if !reflect.DeepEqual(actual.HugePageLimit, testCase.expected.HugePageLimit) {
					t.Errorf("hugepage limit not as expected. Expected: %v, Actual:%v", testCase.expected.HugePageLimit, actual.HugePageLimit)
				}
			}
		})
	}
}

func TestMilliCPUToQuota(t *testing.T) {
	testCases := []struct {
		input  int64
		quota  int64
		period uint64
	}{
		{
			input:  int64(0),
			quota:  int64(0),
			period: uint64(0),
		},
		{
			input:  int64(5),
			quota:  int64(1000),
			period: uint64(100000),
		},
		{
			input:  int64(9),
			quota:  int64(1000),
			period: uint64(100000),
		},
		{
			input:  int64(10),
			quota:  int64(1000),
			period: uint64(100000),
		},
		{
			input:  int64(200),
			quota:  int64(20000),
			period: uint64(100000),
		},
		{
			input:  int64(500),
			quota:  int64(50000),
			period: uint64(100000),
		},
		{
			input:  int64(1000),
			quota:  int64(100000),
			period: uint64(100000),
		},
		{
			input:  int64(1500),
			quota:  int64(150000),
			period: uint64(100000),
		},
	}
	for _, testCase := range testCases {
		quota := MilliCPUToQuota(testCase.input, int64(testCase.period))
		if quota != testCase.quota {
			t.Errorf("Input %v and %v, expected quota %v, but got quota %v", testCase.input, testCase.period, testCase.quota, quota)
		}
	}
}

func TestHugePageLimits(t *testing.T) {
	Mi := int64(1024 * 1024)
	type inputStruct struct {
		key   string
		input string
	}

	testCases := []struct {
		name     string
		inputs   []inputStruct
		expected map[int64]int64
	}{
		{
			name: "no valid hugepages",
			inputs: []inputStruct{
				{
					key:   "2Mi",
					input: "128",
				},
			},
			expected: map[int64]int64{},
		},
		{
			name: "2Mi only",
			inputs: []inputStruct{
				{
					key:   v1.ResourceHugePagesPrefix + "2Mi",
					input: "128",
				},
			},
			expected: map[int64]int64{2 * Mi: 128},
		},
		{
			name: "2Mi and 4Mi",
			inputs: []inputStruct{
				{
					key:   v1.ResourceHugePagesPrefix + "2Mi",
					input: "128",
				},
				{
					key:   v1.ResourceHugePagesPrefix + strconv.FormatInt(2*Mi, 10),
					input: "256",
				},
				{
					key:   v1.ResourceHugePagesPrefix + "4Mi",
					input: "512",
				},
				{
					key:   "4Mi",
					input: "1024",
				},
			},
			expected: map[int64]int64{2 * Mi: 384, 4 * Mi: 512},
		},
	}

	for _, testcase := range testCases {
		t.Run(testcase.name, func(t *testing.T) {
			resourceList := v1.ResourceList{}

			for _, input := range testcase.inputs {
				value, err := resource.ParseQuantity(input.input)
				if err != nil {
					t.Fatalf("error in parsing hugepages, value: %s", input.input)
				} else {
					resourceList[v1.ResourceName(input.key)] = value
				}
			}

			resultValue := HugePageLimits(resourceList)

			if !reflect.DeepEqual(testcase.expected, resultValue) {
				t.Errorf("unexpected result for HugePageLimits(), expected: %v, actual: %v", testcase.expected, resultValue)
			}

			// ensure ResourceConfigForPod uses HugePageLimits correctly internally
			p := v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Resources: v1.ResourceRequirements{
								Requests: resourceList,
							},
						},
					},
				},
			}
			resultValuePod := ResourceConfigForPod(&p, false, 0, false, kubeletconfig.NoneMemoryReservationPolicy)
			if !reflect.DeepEqual(testcase.expected, resultValuePod.HugePageLimit) {
				t.Errorf("unexpected result for ResourceConfigForPod(), expected: %v, actual: %v", testcase.expected, resultValuePod)
			}
		})
	}
}

func TestResourceConfigForPodWithEnforceMemoryQoS(t *testing.T) {
	defaultQuotaPeriod := uint64(100 * time.Millisecond / time.Microsecond) // in microseconds
	tunedQuotaPeriod := uint64(5 * time.Millisecond / time.Microsecond)     // in microseconds

	minShares := uint64(MinShares)
	burstableShares := MilliCPUToShares(100)
	memoryQuantity := resource.MustParse("200Mi")
	burstableMemory := memoryQuantity.Value()
	burstablePartialShares := MilliCPUToShares(200)
	burstableQuota := MilliCPUToQuota(200, int64(defaultQuotaPeriod))
	guaranteedShares := MilliCPUToShares(100)
	guaranteedQuota := MilliCPUToQuota(100, int64(defaultQuotaPeriod))
	guaranteedTunedQuota := MilliCPUToQuota(100, int64(tunedQuotaPeriod))
	memoryQuantity = resource.MustParse("100Mi")
	cpuNoLimit := int64(-1)
	guaranteedMemory := memoryQuantity.Value()
	testCases := map[string]struct {
		pod              *v1.Pod
		expected         *ResourceConfig
		enforceCPULimits bool
		quotaPeriod      uint64 // in microseconds
		policy           kubeletconfig.MemoryReservationPolicy
	}{
		"besteffort": {
			policy: kubeletconfig.TieredReservationMemoryReservationPolicy,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Resources: getResourceRequirements(getResourceList("", ""), getResourceList("", "")),
						},
					},
				},
			},
			enforceCPULimits: true,
			quotaPeriod:      defaultQuotaPeriod,
			expected:         &ResourceConfig{CPUShares: &minShares},
		},
		"burstable-no-limits": {
			policy: kubeletconfig.TieredReservationMemoryReservationPolicy,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Resources: getResourceRequirements(getResourceList("100m", "100Mi"), getResourceList("", "")),
						},
					},
				},
			},
			enforceCPULimits: true,
			quotaPeriod:      defaultQuotaPeriod,
			expected:         &ResourceConfig{CPUShares: &burstableShares, Unified: map[string]string{"memory.low": "104857600"}},
		},
		"burstable-with-limits": {
			policy: kubeletconfig.TieredReservationMemoryReservationPolicy,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Resources: getResourceRequirements(getResourceList("100m", "100Mi"), getResourceList("200m", "200Mi")),
						},
					},
				},
			},
			enforceCPULimits: true,
			quotaPeriod:      defaultQuotaPeriod,
			expected:         &ResourceConfig{CPUShares: &burstableShares, CPUQuota: &burstableQuota, CPUPeriod: &defaultQuotaPeriod, Memory: &burstableMemory, Unified: map[string]string{"memory.low": "104857600"}},
		},
		"burstable-with-limits-no-cpu-enforcement": {
			policy: kubeletconfig.TieredReservationMemoryReservationPolicy,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Resources: getResourceRequirements(getResourceList("100m", "100Mi"), getResourceList("200m", "200Mi")),
						},
					},
				},
			},
			enforceCPULimits: false,
			quotaPeriod:      defaultQuotaPeriod,
			expected:         &ResourceConfig{CPUShares: &burstableShares, CPUQuota: &cpuNoLimit, CPUPeriod: &defaultQuotaPeriod, Memory: &burstableMemory, Unified: map[string]string{"memory.low": "104857600"}},
		},
		"burstable-partial-limits": {
			policy: kubeletconfig.TieredReservationMemoryReservationPolicy,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Resources: getResourceRequirements(getResourceList("100m", "100Mi"), getResourceList("200m", "200Mi")),
						},
						{
							Resources: getResourceRequirements(getResourceList("100m", "100Mi"), getResourceList("", "")),
						},
					},
				},
			},
			enforceCPULimits: true,
			quotaPeriod:      defaultQuotaPeriod,
			expected:         &ResourceConfig{CPUShares: &burstablePartialShares, Unified: map[string]string{"memory.low": "209715200"}},
		},
		"burstable-with-limits-with-tuned-quota": {
			policy: kubeletconfig.TieredReservationMemoryReservationPolicy,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Resources: getResourceRequirements(getResourceList("100m", "100Mi"), getResourceList("200m", "200Mi")),
						},
					},
				},
			},
			enforceCPULimits: true,
			quotaPeriod:      tunedQuotaPeriod,
			expected:         &ResourceConfig{CPUShares: &burstableShares, CPUQuota: &burstableQuota, CPUPeriod: &tunedQuotaPeriod, Memory: &burstableMemory, Unified: map[string]string{"memory.low": "104857600"}},
		},
		"burstable-with-limits-no-cpu-enforcement-with-tuned-quota": {
			policy: kubeletconfig.TieredReservationMemoryReservationPolicy,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Resources: getResourceRequirements(getResourceList("100m", "100Mi"), getResourceList("200m", "200Mi")),
						},
					},
				},
			},
			enforceCPULimits: false,
			quotaPeriod:      tunedQuotaPeriod,
			expected:         &ResourceConfig{CPUShares: &burstableShares, CPUQuota: &cpuNoLimit, CPUPeriod: &tunedQuotaPeriod, Memory: &burstableMemory, Unified: map[string]string{"memory.low": "104857600"}},
		},
		"burstable-partial-limits-with-tuned-quota": {
			policy: kubeletconfig.TieredReservationMemoryReservationPolicy,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Resources: getResourceRequirements(getResourceList("100m", "100Mi"), getResourceList("200m", "200Mi")),
						},
						{
							Resources: getResourceRequirements(getResourceList("100m", "100Mi"), getResourceList("", "")),
						},
					},
				},
			},
			enforceCPULimits: true,
			quotaPeriod:      tunedQuotaPeriod,
			expected:         &ResourceConfig{CPUShares: &burstablePartialShares, Unified: map[string]string{"memory.low": "209715200"}},
		},
		"guaranteed": {
			policy: kubeletconfig.TieredReservationMemoryReservationPolicy,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Resources: getResourceRequirements(getResourceList("100m", "100Mi"), getResourceList("100m", "100Mi")),
						},
					},
				},
			},
			enforceCPULimits: true,
			quotaPeriod:      defaultQuotaPeriod,
			expected:         &ResourceConfig{CPUShares: &guaranteedShares, CPUQuota: &guaranteedQuota, CPUPeriod: &defaultQuotaPeriod, Memory: &guaranteedMemory, Unified: map[string]string{"memory.min": "104857600"}},
		},
		"guaranteed-no-cpu-enforcement": {
			policy: kubeletconfig.TieredReservationMemoryReservationPolicy,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Resources: getResourceRequirements(getResourceList("100m", "100Mi"), getResourceList("100m", "100Mi")),
						},
					},
				},
			},
			enforceCPULimits: false,
			quotaPeriod:      defaultQuotaPeriod,
			expected:         &ResourceConfig{CPUShares: &guaranteedShares, CPUQuota: &cpuNoLimit, CPUPeriod: &defaultQuotaPeriod, Memory: &guaranteedMemory, Unified: map[string]string{"memory.min": "104857600"}},
		},
		"guaranteed-with-tuned-quota": {
			policy: kubeletconfig.TieredReservationMemoryReservationPolicy,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Resources: getResourceRequirements(getResourceList("100m", "100Mi"), getResourceList("100m", "100Mi")),
						},
					},
				},
			},
			enforceCPULimits: true,
			quotaPeriod:      tunedQuotaPeriod,
			expected:         &ResourceConfig{CPUShares: &guaranteedShares, CPUQuota: &guaranteedTunedQuota, CPUPeriod: &tunedQuotaPeriod, Memory: &guaranteedMemory, Unified: map[string]string{"memory.min": "104857600"}},
		},
		"guaranteed-no-cpu-enforcement-with-tuned-quota": {
			policy: kubeletconfig.TieredReservationMemoryReservationPolicy,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Resources: getResourceRequirements(getResourceList("100m", "100Mi"), getResourceList("100m", "100Mi")),
						},
					},
				},
			},
			enforceCPULimits: false,
			quotaPeriod:      tunedQuotaPeriod,
			expected:         &ResourceConfig{CPUShares: &guaranteedShares, CPUQuota: &cpuNoLimit, CPUPeriod: &tunedQuotaPeriod, Memory: &guaranteedMemory, Unified: map[string]string{"memory.min": "104857600"}},
		},
		"soft-besteffort": {
			pod:      &v1.Pod{Spec: v1.PodSpec{Containers: []v1.Container{{}}}},
			expected: &ResourceConfig{},
			policy:   kubeletconfig.SoftMemoryReservationPolicy,
		},
		"hard-besteffort": {
			pod:      &v1.Pod{Spec: v1.PodSpec{Containers: []v1.Container{{}}}},
			expected: &ResourceConfig{},
			policy:   kubeletconfig.HardMemoryReservationPolicy,
		},
		"soft-besteffort-with-overhead": {
			pod: &v1.Pod{Spec: v1.PodSpec{
				Containers: []v1.Container{{}},
				Overhead:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("32Mi")},
			}},
			expected: &ResourceConfig{},
			policy:   kubeletconfig.SoftMemoryReservationPolicy,
		},
		"hard-besteffort-with-overhead": {
			pod: &v1.Pod{Spec: v1.PodSpec{
				Containers: []v1.Container{{}},
				Overhead:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("32Mi")},
			}},
			expected: &ResourceConfig{},
			policy:   kubeletconfig.HardMemoryReservationPolicy,
		},
		"tiered-besteffort-with-overhead": {
			pod: &v1.Pod{Spec: v1.PodSpec{
				Containers: []v1.Container{{}},
				Overhead:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("32Mi")},
			}},
			expected: &ResourceConfig{Unified: map[string]string{Cgroup2MemoryLow: "33554432"}},
			policy:   kubeletconfig.TieredReservationMemoryReservationPolicy,
		},
		"soft-burstable": {
			pod:      &v1.Pod{Spec: v1.PodSpec{Containers: []v1.Container{{Resources: getResourceRequirements(getResourceList("100m", "100Mi"), getResourceList("200m", "200Mi"))}}}},
			expected: &ResourceConfig{Unified: map[string]string{Cgroup2MemoryLow: "104857600"}},
			policy:   kubeletconfig.SoftMemoryReservationPolicy,
		},
		"hard-burstable": {
			pod:      &v1.Pod{Spec: v1.PodSpec{Containers: []v1.Container{{Resources: getResourceRequirements(getResourceList("100m", "100Mi"), getResourceList("200m", "200Mi"))}}}},
			expected: &ResourceConfig{Unified: map[string]string{Cgroup2MemoryMin: "104857600"}},
			policy:   kubeletconfig.HardMemoryReservationPolicy,
		},
		"soft-guaranteed": {
			pod:      &v1.Pod{Spec: v1.PodSpec{Containers: []v1.Container{{Resources: getResourceRequirements(getResourceList("100m", "100Mi"), getResourceList("100m", "100Mi"))}}}},
			expected: &ResourceConfig{Unified: map[string]string{Cgroup2MemoryLow: "104857600"}},
			policy:   kubeletconfig.SoftMemoryReservationPolicy,
		},
		"hard-guaranteed": {
			pod:      &v1.Pod{Spec: v1.PodSpec{Containers: []v1.Container{{Resources: getResourceRequirements(getResourceList("100m", "100Mi"), getResourceList("100m", "100Mi"))}}}},
			expected: &ResourceConfig{Unified: map[string]string{Cgroup2MemoryMin: "104857600"}},
			policy:   kubeletconfig.HardMemoryReservationPolicy,
		},
	}

	for testName, testCase := range testCases {
		actual := ResourceConfigForPod(testCase.pod, testCase.enforceCPULimits, testCase.quotaPeriod, true, testCase.policy)
		if !reflect.DeepEqual(actual.Unified, testCase.expected.Unified) {
			t.Errorf("unexpected result, test: %v, expected unified %v, got %v", testName, testCase.expected.Unified, actual.Unified)
		}
	}
}

func TestApplyPodLevelMemoryHigh(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.PodLevelResources, true)

	t.Run("cpu-only pod-level resources does not set memory.high", func(t *testing.T) {
		pod := &v1.Pod{
			Spec: v1.PodSpec{
				Resources: &v1.ResourceRequirements{
					Limits: v1.ResourceList{
						v1.ResourceCPU: resource.MustParse("2"),
					},
				},
				Containers: []v1.Container{
					{Resources: getResourceRequirements(getResourceList("100m", "100Mi"), getResourceList("200m", ""))},
				},
			},
		}
		rc := &ResourceConfig{}
		ApplyPodLevelMemoryHigh(pod, rc, 0.9)
		if rc.Unified != nil {
			t.Errorf("expected no Unified map, got %v", rc.Unified)
		}
	})

	// Overhead is included via PodResourcesOptions{ExcludeOverhead: false} (the default).
	t.Run("pod overhead is included in memory.high calculation", func(t *testing.T) {
		pod := &v1.Pod{
			Spec: v1.PodSpec{
				Overhead: v1.ResourceList{
					v1.ResourceMemory: resource.MustParse("64Mi"),
				},
				Resources: &v1.ResourceRequirements{
					Requests: v1.ResourceList{
						v1.ResourceMemory: resource.MustParse("128Mi"),
						v1.ResourceCPU:    resource.MustParse("1"),
					},
					Limits: v1.ResourceList{
						v1.ResourceMemory: resource.MustParse("256Mi"),
						v1.ResourceCPU:    resource.MustParse("1"),
					},
				},
				Containers: []v1.Container{
					{Resources: getResourceRequirements(getResourceList("1", "128Mi"), getResourceList("1", "256Mi"))},
				},
			},
		}
		rc := &ResourceConfig{}
		ApplyPodLevelMemoryHigh(pod, rc, 0.9)
		if rc.Unified == nil {
			t.Fatal("expected Unified map to be set")
		}
		// Without overhead: request=128Mi, limit=256Mi → memory.high based on 128Mi..256Mi
		rcNoOverhead := &ResourceConfig{}
		podNoOverhead := pod.DeepCopy()
		podNoOverhead.Spec.Overhead = nil
		ApplyPodLevelMemoryHigh(podNoOverhead, rcNoOverhead, 0.9)
		if rcNoOverhead.Unified == nil {
			t.Fatal("expected Unified map without overhead")
		}
		withOverhead, _ := strconv.ParseInt(rc.Unified[Cgroup2MemoryHigh], 10, 64)
		withoutOverhead, _ := strconv.ParseInt(rcNoOverhead.Unified[Cgroup2MemoryHigh], 10, 64)
		if withOverhead <= withoutOverhead {
			t.Errorf("memory.high with overhead (%d) should be greater than without overhead (%d)",
				withOverhead, withoutOverhead)
		}
	})

	t.Run("mixed declared/undeclared memory limits does not set memory.high", func(t *testing.T) {
		pod := &v1.Pod{
			Spec: v1.PodSpec{
				Resources: &v1.ResourceRequirements{
					Limits: v1.ResourceList{
						v1.ResourceCPU: resource.MustParse("2"),
					},
				},
				Containers: []v1.Container{
					{Resources: getResourceRequirements(getResourceList("100m", "100Mi"), getResourceList("200m", "200Mi"))},
					{Resources: getResourceRequirements(getResourceList("100m", "100Mi"), getResourceList("", ""))},
				},
			},
		}
		rc := &ResourceConfig{}
		ApplyPodLevelMemoryHigh(pod, rc, 0.9)
		if rc.Unified != nil {
			t.Errorf("expected no Unified map for mixed limits, got %v", rc.Unified)
		}
	})

	t.Run("extra node allocatable resources are included in memory.high calculation", func(t *testing.T) {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.DRANodeAllocatableResources, true)
		pod := &v1.Pod{
			Spec: v1.PodSpec{
				Resources: &v1.ResourceRequirements{
					Limits: v1.ResourceList{
						v1.ResourceMemory: resource.MustParse("512Mi"),
						v1.ResourceCPU:    resource.MustParse("1"),
					},
				},
				Containers: []v1.Container{
					{
						Name:      "c1",
						Resources: getResourceRequirements(getResourceList("1", "128Mi"), getResourceList("1", "512Mi")),
					},
				},
			},
			Status: v1.PodStatus{
				ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
					{
						ContainerName: "",
						Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("192Mi")},
						Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("192Mi")},
					},
					{
						ContainerName: "c1",
						Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("192Mi")},
					},
				},
			},
		}
		rc := &ResourceConfig{}
		ApplyPodLevelMemoryHigh(pod, rc, 0.9)
		if rc.Unified == nil {
			t.Fatal("expected Unified map to be set")
		}
		// Total request = 128Mi (container) + 128Mi (mapping) + 64Mi (overhead) = 320Mi
		// Total limit = 512Mi (pod-level limit covers DRA overhead)
		want := memoryHighForPod(320*1024*1024, 512*1024*1024, 0.9)
		if got := rc.Unified[Cgroup2MemoryHigh]; got != want {
			t.Errorf("Cgroup2MemoryHigh = %q, want %q", got, want)
		}
	})
}

func TestCPUSharesEqualAfterV2RoundTrip(t *testing.T) {
	testCases := []struct {
		name            string
		allocatedShares uint64
		readbackShares  uint64
		expected        bool
	}{
		{
			// 50m -> shares=51 -> weight=2 -> shares=28
			name:            "matches lossy cgroup v2 readback for 50m",
			allocatedShares: MilliCPUToShares(50),
			readbackShares:  28,
			expected:        true,
		},
		{
			name:            "does not match nearby non-roundtrip readback",
			allocatedShares: MilliCPUToShares(50),
			readbackShares:  27,
			expected:        false,
		},
		{
			// 100m -> shares=102 -> weight=4 -> shares=80
			name:            "matches lossy cgroup v2 readback for 100m",
			allocatedShares: MilliCPUToShares(100),
			readbackShares:  80,
			expected:        true,
		},
		{
			name:            "does not match identity when conversion is lossy",
			allocatedShares: MilliCPUToShares(100),
			readbackShares:  MilliCPUToShares(100),
			expected:        false,
		},
		{
			name:            "does not match unrelated higher readback",
			allocatedShares: MilliCPUToShares(50),
			readbackShares:  MilliCPUToShares(100),
			expected:        false,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got := CPUSharesEqualAfterV2RoundTrip(tc.allocatedShares, tc.readbackShares)
			if got != tc.expected {
				t.Fatalf("CPUSharesEqualAfterV2RoundTrip(%d, %d) = %t, want %t",
					tc.allocatedShares, tc.readbackShares, got, tc.expected)
			}
		})
	}
}

func TestIsPodEligibleForSwap(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.PodLevelResources, true)

	gi := int64(1024 * 1024 * 1024)
	mi := int64(1024 * 1024)

	testCases := []struct {
		name            string
		pod             *v1.Pod
		plrEnabled      *bool
		expectedElig    bool
		expectedRequest int64
	}{
		{
			name:         "nil pod is ineligible",
			pod:          nil,
			expectedElig: false,
		},
		{
			name:         "BestEffort pod is ineligible",
			pod:          &v1.Pod{Spec: v1.PodSpec{Containers: []v1.Container{{Name: "c1"}}}},
			expectedElig: false,
		},
		{
			name: "Guaranteed pod with pod-level resources is ineligible",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: getResourceList("1", "2Gi"),
						Limits:   getResourceList("1", "2Gi"),
					},
					Containers: []v1.Container{{Name: "c1"}},
				},
			},
			expectedElig: false,
		},
		{
			name: "critical Burstable pod is ineligible",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Priority: ptr.To(scheduling.SystemCriticalPriority),
					Resources: &v1.ResourceRequirements{
						Requests: getResourceList("", "2Gi"),
						Limits:   getResourceList("", "4Gi"),
					},
					Containers: []v1.Container{{Name: "c1"}},
				},
			},
			expectedElig: false,
		},
		{
			name: "Burstable CPU-only pod with zero memory request is ineligible",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Overhead: v1.ResourceList{v1.ResourceMemory: resource.MustParse("64Mi")},
					Resources: &v1.ResourceRequirements{
						Requests: getResourceList("500m", ""),
						Limits:   getResourceList("1", ""),
					},
					Containers: []v1.Container{{Name: "c1"}},
				},
			},
			expectedElig: false,
		},
		{
			name: "Case 1a: pod-level resources only with req < lim is eligible and excludes overhead",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Overhead: v1.ResourceList{v1.ResourceMemory: resource.MustParse("64Mi")},
					Resources: &v1.ResourceRequirements{
						Requests: getResourceList("", "2Gi"),
						Limits:   getResourceList("", "4Gi"),
					},
					Containers: []v1.Container{{Name: "c1"}, {Name: "c2"}},
				},
			},
			expectedElig:    true,
			expectedRequest: 2 * gi,
		},
		{
			name: "Case 1b: pod-level memory request without memory limit is eligible",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: getResourceList("", "2Gi"),
					},
					Containers: []v1.Container{{Name: "c1"}},
				},
			},
			expectedElig:    true,
			expectedRequest: 2 * gi,
		},
		{
			name: "Case 2: mixed pod uses pod-level memory request",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: getResourceList("", "4Gi"),
						Limits:   getResourceList("", "8Gi"),
					},
					Containers: []v1.Container{
						{Name: "c1", Resources: getResourceRequirements(getResourceList("", "2Gi"), getResourceList("", "3Gi"))},
						{Name: "c2"},
					},
				},
			},
			expectedElig:    true,
			expectedRequest: 4 * gi,
		},
		{
			name: "container-only pod aggregates container memory requests",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{Name: "c1", Resources: getResourceRequirements(getResourceList("", "500Mi"), getResourceList("", ""))},
						{Name: "c2"},
					},
				},
			},
			expectedElig:    true,
			expectedRequest: 500 * mi,
		},
		{
			name: "pod-level CPU with container c1 req == lim and c2 unbounded is eligible via aggregated request",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: getResourceList("500m", ""),
						Limits:   getResourceList("1", ""),
					},
					Containers: []v1.Container{
						{Name: "c1", Resources: getResourceRequirements(getResourceList("", "2Gi"), getResourceList("", "2Gi"))},
						{Name: "c2"},
					},
				},
			},
			expectedElig:    true,
			expectedRequest: 2 * gi,
		},
		{
			name: "pod-level CPU with single container req == lim is ineligible because aggregated PodMemoryRequest == PodMemoryLimit",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: getResourceList("500m", ""),
						Limits:   getResourceList("1", ""),
					},
					Containers: []v1.Container{
						{Name: "c1", Resources: getResourceRequirements(getResourceList("", "2Gi"), getResourceList("", "2Gi"))},
					},
				},
			},
			expectedElig: false,
		},
		{
			name: "Case 6: Burstable pod via CPU where PodMemoryRequest == PodMemoryLimit is ineligible",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: getResourceList("1", "4Gi"),
						Limits:   getResourceList("2", "4Gi"),
					},
					Containers: []v1.Container{
						{Name: "c1", Resources: getResourceRequirements(getResourceList("", "1Gi"), getResourceList("", "2Gi"))},
					},
				},
			},
			expectedElig: false,
		},
		{
			name: "PodLevelResources disabled ignores pod.spec.resources",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: getResourceList("", "4Gi"),
						Limits:   getResourceList("", "8Gi"),
					},
					Containers: []v1.Container{
						{Name: "c1", Resources: getResourceRequirements(getResourceList("", "1Gi"), getResourceList("", "2Gi"))},
					},
				},
			},
			plrEnabled:      new(false),
			expectedElig:    true,
			expectedRequest: 1 * gi,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			if tc.plrEnabled != nil {
				if !*tc.plrEnabled {
					featuregatetesting.SetFeatureGateEmulationVersionDuringTest(t, utilfeature.DefaultFeatureGate, version.MustParse("1.37"))
				}
				featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.PodLevelResources, *tc.plrEnabled)
			}
			elig, req := IsPodEligibleForSwap(tc.pod)
			if elig != tc.expectedElig || req != tc.expectedRequest {
				t.Fatalf("IsPodEligibleForSwap() = (%t, %d), want (%t, %d)", elig, req, tc.expectedElig, tc.expectedRequest)
			}
		})
	}
}

func TestApplyPodLevelSwapConfig(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	const (
		gi                   = 1024 * 1024 * 1024
		nodeMem        int64 = 40 * gi
		nodeSwap       int64 = 5 * gi
		expectedSwap2G int64 = (2 * gi * 5 * gi) / (40 * gi)
		expectedSwap4G int64 = (4 * gi * 5 * gi) / (40 * gi)
		expectedSwap6G int64 = (6 * gi * 5 * gi) / (40 * gi)
	)

	burstablePod2Gi := &v1.Pod{
		Spec: v1.PodSpec{
			Resources: &v1.ResourceRequirements{
				Requests: getResourceList("", "2Gi"),
				Limits:   getResourceList("", "4Gi"),
			},
			Containers: []v1.Container{{Name: "c1"}},
		},
	}
	containerOnlyPod := &v1.Pod{
		Spec: v1.PodSpec{
			Containers: []v1.Container{
				{Name: "c1", Resources: getResourceRequirements(getResourceList("", "2Gi"), getResourceList("", "4Gi"))},
			},
		},
	}

	testCases := []struct {
		name                    string
		plrEnabled              bool
		pod                     *v1.Pod
		initialUnified          map[string]string
		swapBehavior            kubetypes.SwapBehavior
		nodeTotalMemory         int64
		totalPodsSwapAvailable  int64
		isCgroup2               bool
		swapControllerAvailable bool
		expectedUnified         map[string]string
	}{
		{
			name:                    "PodLevelResources disabled leaves Unified untouched",
			plrEnabled:              false,
			pod:                     burstablePod2Gi,
			swapBehavior:            kubetypes.LimitedSwap,
			nodeTotalMemory:         nodeMem,
			totalPodsSwapAvailable:  nodeSwap,
			isCgroup2:               true,
			swapControllerAvailable: true,
			expectedUnified:         nil,
		},
		{
			name:                    "nil pod leaves Unified untouched",
			plrEnabled:              true,
			pod:                     nil,
			swapBehavior:            kubetypes.LimitedSwap,
			nodeTotalMemory:         nodeMem,
			totalPodsSwapAvailable:  nodeSwap,
			isCgroup2:               true,
			swapControllerAvailable: true,
			expectedUnified:         nil,
		},
		{
			name:       "container-only pod (pod.spec.resources nil) leaves Unified untouched",
			plrEnabled: true,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{Name: "c1", Resources: getResourceRequirements(getResourceList("", "2Gi"), getResourceList("", "4Gi"))},
					},
				},
			},
			swapBehavior:            kubetypes.LimitedSwap,
			nodeTotalMemory:         nodeMem,
			totalPodsSwapAvailable:  nodeSwap,
			isCgroup2:               true,
			swapControllerAvailable: true,
			expectedUnified:         nil,
		},
		{
			name:       "container-only pod with empty pod.spec.resources leaves Unified untouched",
			plrEnabled: true,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{},
					Containers: []v1.Container{
						{Name: "c1", Resources: getResourceRequirements(getResourceList("", "2Gi"), getResourceList("", "4Gi"))},
					},
				},
			},
			swapBehavior:            kubetypes.LimitedSwap,
			nodeTotalMemory:         nodeMem,
			totalPodsSwapAvailable:  nodeSwap,
			isCgroup2:               true,
			swapControllerAvailable: true,
			expectedUnified:         nil,
		},
		{
			name:       "pod-level CPU only with no memory anywhere sets pod memory.swap.max to 0",
			plrEnabled: true,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: getResourceList("500m", ""),
						Limits:   getResourceList("1", ""),
					},
					Containers: []v1.Container{{Name: "c1"}},
				},
			},
			swapBehavior:            kubetypes.LimitedSwap,
			nodeTotalMemory:         nodeMem,
			totalPodsSwapAvailable:  nodeSwap,
			isCgroup2:               true,
			swapControllerAvailable: true,
			expectedUnified:         map[string]string{Cgroup2MaxSwapFilename: "0"},
		},
		{
			name:       "pod-level CPU with c1 req == lim and c2 unbounded gets PodSwapLimit from aggregated memory request",
			plrEnabled: true,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: getResourceList("500m", ""),
						Limits:   getResourceList("1", ""),
					},
					Containers: []v1.Container{
						{Name: "c1", Resources: getResourceRequirements(getResourceList("", "2Gi"), getResourceList("", "2Gi"))},
						{Name: "c2"},
					},
				},
			},
			swapBehavior:            kubetypes.LimitedSwap,
			nodeTotalMemory:         nodeMem,
			totalPodsSwapAvailable:  nodeSwap,
			isCgroup2:               true,
			swapControllerAvailable: true,
			expectedUnified:         map[string]string{Cgroup2MaxSwapFilename: strconv.FormatInt(expectedSwap2G, 10)},
		},
		{
			name:       "pod-level CPU with single container req == lim sets pod memory.swap.max to 0",
			plrEnabled: true,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: getResourceList("500m", ""),
						Limits:   getResourceList("1", ""),
					},
					Containers: []v1.Container{
						{Name: "c1", Resources: getResourceRequirements(getResourceList("", "2Gi"), getResourceList("", "2Gi"))},
					},
				},
			},
			swapBehavior:            kubetypes.LimitedSwap,
			nodeTotalMemory:         nodeMem,
			totalPodsSwapAvailable:  nodeSwap,
			isCgroup2:               true,
			swapControllerAvailable: true,
			expectedUnified:         map[string]string{Cgroup2MaxSwapFilename: "0"},
		},
		{
			name:       "Guaranteed pod with pod-level resources sets pod memory.swap.max to 0",
			plrEnabled: true,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: getResourceList("1", "2Gi"),
						Limits:   getResourceList("1", "2Gi"),
					},
					Containers: []v1.Container{{Name: "c1"}},
				},
			},
			swapBehavior:            kubetypes.LimitedSwap,
			nodeTotalMemory:         nodeMem,
			totalPodsSwapAvailable:  nodeSwap,
			isCgroup2:               true,
			swapControllerAvailable: true,
			expectedUnified:         map[string]string{Cgroup2MaxSwapFilename: "0"},
		},
		{
			name:       "critical Burstable pod with pod-level resources sets pod memory.swap.max to 0",
			plrEnabled: true,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Priority: ptr.To(scheduling.SystemCriticalPriority),
					Resources: &v1.ResourceRequirements{
						Requests: getResourceList("", "2Gi"),
						Limits:   getResourceList("", "4Gi"),
					},
					Containers: []v1.Container{{Name: "c1"}},
				},
			},
			swapBehavior:            kubetypes.LimitedSwap,
			nodeTotalMemory:         nodeMem,
			totalPodsSwapAvailable:  nodeSwap,
			isCgroup2:               true,
			swapControllerAvailable: true,
			expectedUnified:         map[string]string{Cgroup2MaxSwapFilename: "0"},
		},
		{
			name:                    "cgroup v1 leaves Unified untouched",
			plrEnabled:              true,
			pod:                     burstablePod2Gi,
			swapBehavior:            kubetypes.LimitedSwap,
			nodeTotalMemory:         nodeMem,
			totalPodsSwapAvailable:  nodeSwap,
			isCgroup2:               false,
			swapControllerAvailable: true,
			expectedUnified:         nil,
		},
		{
			name:                    "swap controller unavailable leaves Unified untouched",
			plrEnabled:              true,
			pod:                     burstablePod2Gi,
			swapBehavior:            kubetypes.LimitedSwap,
			nodeTotalMemory:         nodeMem,
			totalPodsSwapAvailable:  nodeSwap,
			isCgroup2:               true,
			swapControllerAvailable: false,
			expectedUnified:         nil,
		},
		{
			name:                    "NoSwap sets pod memory.swap.max to 0",
			plrEnabled:              true,
			pod:                     burstablePod2Gi,
			swapBehavior:            kubetypes.NoSwap,
			nodeTotalMemory:         nodeMem,
			totalPodsSwapAvailable:  nodeSwap,
			isCgroup2:               true,
			swapControllerAvailable: true,
			expectedUnified:         map[string]string{Cgroup2MaxSwapFilename: "0"},
		},
		{
			name:                    "empty SwapBehavior defaults to NoSwap (0)",
			plrEnabled:              true,
			pod:                     burstablePod2Gi,
			swapBehavior:            "",
			nodeTotalMemory:         nodeMem,
			totalPodsSwapAvailable:  nodeSwap,
			isCgroup2:               true,
			swapControllerAvailable: true,
			expectedUnified:         map[string]string{Cgroup2MaxSwapFilename: "0"},
		},
		{
			name:                    "NoSwap sets pod memory.swap.max to 0 on container-only pod",
			plrEnabled:              true,
			pod:                     containerOnlyPod,
			swapBehavior:            kubetypes.NoSwap,
			nodeTotalMemory:         nodeMem,
			totalPodsSwapAvailable:  nodeSwap,
			isCgroup2:               true,
			swapControllerAvailable: true,
			expectedUnified:         map[string]string{Cgroup2MaxSwapFilename: "0"},
		},
		{
			name:                    "empty SwapBehavior sets pod memory.swap.max to 0 on container-only pod",
			plrEnabled:              true,
			pod:                     containerOnlyPod,
			swapBehavior:            "",
			nodeTotalMemory:         nodeMem,
			totalPodsSwapAvailable:  nodeSwap,
			isCgroup2:               true,
			swapControllerAvailable: true,
			expectedUnified:         map[string]string{Cgroup2MaxSwapFilename: "0"},
		},
		{
			name:                    "NoSwap with PodLevelResources disabled sets pod memory.swap.max to 0",
			plrEnabled:              false,
			pod:                     burstablePod2Gi,
			swapBehavior:            kubetypes.NoSwap,
			nodeTotalMemory:         nodeMem,
			totalPodsSwapAvailable:  nodeSwap,
			isCgroup2:               true,
			swapControllerAvailable: true,
			expectedUnified:         map[string]string{Cgroup2MaxSwapFilename: "0"},
		},
		{
			name:                    "NoSwap on container-only pod preserves MemoryQoS keys",
			plrEnabled:              true,
			pod:                     containerOnlyPod,
			initialUnified:          map[string]string{Cgroup2MemoryLow: "2147483648"},
			swapBehavior:            kubetypes.NoSwap,
			nodeTotalMemory:         nodeMem,
			totalPodsSwapAvailable:  nodeSwap,
			isCgroup2:               true,
			swapControllerAvailable: true,
			expectedUnified: map[string]string{
				Cgroup2MemoryLow:       "2147483648",
				Cgroup2MaxSwapFilename: "0",
			},
		},
		{
			name:                    "NoSwap on container-only pod with cgroup v1 leaves Unified untouched",
			plrEnabled:              true,
			pod:                     containerOnlyPod,
			swapBehavior:            kubetypes.NoSwap,
			nodeTotalMemory:         nodeMem,
			totalPodsSwapAvailable:  nodeSwap,
			isCgroup2:               false,
			swapControllerAvailable: true,
			expectedUnified:         nil,
		},
		{
			name:                    "NoSwap on container-only pod without swap controller leaves Unified untouched",
			plrEnabled:              true,
			pod:                     containerOnlyPod,
			swapBehavior:            kubetypes.NoSwap,
			nodeTotalMemory:         nodeMem,
			totalPodsSwapAvailable:  nodeSwap,
			isCgroup2:               true,
			swapControllerAvailable: false,
			expectedUnified:         nil,
		},
		{
			name:                    "WorkloadControlledSwap on container-only pod leaves Unified untouched",
			plrEnabled:              true,
			pod:                     containerOnlyPod,
			swapBehavior:            kubetypes.WorkloadControlledSwap,
			nodeTotalMemory:         nodeMem,
			totalPodsSwapAvailable:  nodeSwap,
			isCgroup2:               true,
			swapControllerAvailable: true,
			expectedUnified:         nil,
		},
		{
			name:                    "Case 1: pod-only Burstable pod gets proportional PodSwapLimit",
			plrEnabled:              true,
			pod:                     burstablePod2Gi,
			swapBehavior:            kubetypes.LimitedSwap,
			nodeTotalMemory:         nodeMem,
			totalPodsSwapAvailable:  nodeSwap,
			isCgroup2:               true,
			swapControllerAvailable: true,
			expectedUnified:         map[string]string{Cgroup2MaxSwapFilename: strconv.FormatInt(expectedSwap2G, 10)},
		},
		{
			name:       "Case 2 & 3: mixed pod gets PodSwapLimit proportional to pod-level request and preserves MemoryQoS keys",
			plrEnabled: true,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: getResourceList("", "4Gi"),
						Limits:   getResourceList("", "8Gi"),
					},
					Containers: []v1.Container{
						{Name: "c1", Resources: getResourceRequirements(getResourceList("", "2Gi"), getResourceList("", "3Gi"))},
						{Name: "c2"},
					},
				},
			},
			initialUnified:          map[string]string{Cgroup2MemoryLow: "4294967296"},
			swapBehavior:            kubetypes.LimitedSwap,
			nodeTotalMemory:         nodeMem,
			totalPodsSwapAvailable:  nodeSwap,
			isCgroup2:               true,
			swapControllerAvailable: true,
			expectedUnified: map[string]string{
				Cgroup2MemoryLow:       "4294967296",
				Cgroup2MaxSwapFilename: strconv.FormatInt(expectedSwap4G, 10),
			},
		},
		{
			name:       "Case 4: container opt-out keeps pod cgroup swap proportional to full pod request",
			plrEnabled: true,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: getResourceList("", "6Gi"),
						Limits:   getResourceList("", "10Gi"),
					},
					Containers: []v1.Container{
						{Name: "c1", Resources: getResourceRequirements(getResourceList("", "2Gi"), getResourceList("", "2Gi"))},
						{Name: "c2"},
					},
				},
			},
			swapBehavior:            kubetypes.LimitedSwap,
			nodeTotalMemory:         nodeMem,
			totalPodsSwapAvailable:  nodeSwap,
			isCgroup2:               true,
			swapControllerAvailable: true,
			expectedUnified:         map[string]string{Cgroup2MaxSwapFilename: strconv.FormatInt(expectedSwap6G, 10)},
		},
		{
			name:       "Case 6: Burstable pod with PodMemoryRequest == PodMemoryLimit sets pod memory.swap.max to 0",
			plrEnabled: true,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: getResourceList("1", "4Gi"),
						Limits:   getResourceList("2", "4Gi"),
					},
					Containers: []v1.Container{
						{Name: "c1", Resources: getResourceRequirements(getResourceList("", "1Gi"), getResourceList("", "2Gi"))},
					},
				},
			},
			swapBehavior:            kubetypes.LimitedSwap,
			nodeTotalMemory:         nodeMem,
			totalPodsSwapAvailable:  nodeSwap,
			isCgroup2:               true,
			swapControllerAvailable: true,
			expectedUnified:         map[string]string{Cgroup2MaxSwapFilename: "0"},
		},
		{
			name:                    "calculation error (zero node memory) falls back to 0",
			plrEnabled:              true,
			pod:                     burstablePod2Gi,
			swapBehavior:            kubetypes.LimitedSwap,
			nodeTotalMemory:         0,
			totalPodsSwapAvailable:  nodeSwap,
			isCgroup2:               true,
			swapControllerAvailable: true,
			expectedUnified:         map[string]string{Cgroup2MaxSwapFilename: "0"},
		},
		{
			name:                    "calculation error (pod memory request exceeds node memory) falls back to 0",
			plrEnabled:              true,
			pod:                     burstablePod2Gi,
			swapBehavior:            kubetypes.LimitedSwap,
			nodeTotalMemory:         1 * gi,
			totalPodsSwapAvailable:  nodeSwap,
			isCgroup2:               true,
			swapControllerAvailable: true,
			expectedUnified:         map[string]string{Cgroup2MaxSwapFilename: "0"},
		},
	}

	t.Run("nil ResourceConfig is a no-op", func(t *testing.T) {
		ApplyPodLevelSwapConfig(logger, burstablePod2Gi, nil, kubetypes.LimitedSwap, nodeMem, nodeSwap, true, true)
	})

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			if !tc.plrEnabled {
				featuregatetesting.SetFeatureGateEmulationVersionDuringTest(t, utilfeature.DefaultFeatureGate, version.MustParse("1.37"))
			}
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.PodLevelResources, tc.plrEnabled)
			rc := &ResourceConfig{Unified: tc.initialUnified}
			ApplyPodLevelSwapConfig(logger, tc.pod, rc, tc.swapBehavior, tc.nodeTotalMemory, tc.totalPodsSwapAvailable, tc.isCgroup2, tc.swapControllerAvailable)
			if !reflect.DeepEqual(rc.Unified, tc.expectedUnified) {
				t.Fatalf("rc.Unified = %v, want %v", rc.Unified, tc.expectedUnified)
			}
		})
	}
}

func TestIsContainerEligibleForSwap(t *testing.T) {
	testCases := []struct {
		name       string
		plrEnabled bool
		pod        *v1.Pod
		container  *v1.Container
		expected   bool
	}{
		{
			name:       "nil container is ineligible",
			plrEnabled: true,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: getResourceList("", "1Gi"),
						Limits:   getResourceList("", "2Gi"),
					},
					Containers: []v1.Container{{Name: "c1"}},
				},
			},
			container: nil,
			expected:  false,
		},
		{
			name:       "Guaranteed pod container is ineligible",
			plrEnabled: true,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: getResourceList("1", "2Gi"),
						Limits:   getResourceList("1", "2Gi"),
					},
					Containers: []v1.Container{{Name: "c1"}},
				},
			},
			container: &v1.Container{Name: "c1"},
			expected:  false,
		},
		{
			name:       "resource-less container in eligible PLR pod is eligible",
			plrEnabled: true,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: getResourceList("", "1Gi"),
						Limits:   getResourceList("", "2Gi"),
					},
					Containers: []v1.Container{{Name: "c1"}},
				},
			},
			container: &v1.Container{Name: "c1"},
			expected:  true,
		},
		{
			name:       "resource-less container in pod without pod-level memory request is ineligible",
			plrEnabled: true,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Limits: getResourceList("", "4Gi"),
					},
					Containers: []v1.Container{
						{Name: "c1", Resources: getResourceRequirements(getResourceList("", "1Gi"), getResourceList("", "2Gi"))},
						{Name: "c2"},
					},
				},
			},
			container: &v1.Container{Name: "c2"},
			expected:  false,
		},
		{
			name:       "resource-less container in container-only pod is ineligible",
			plrEnabled: true,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{Name: "c1", Resources: getResourceRequirements(getResourceList("", "1Gi"), getResourceList("", "2Gi"))},
						{Name: "c2"},
					},
				},
			},
			container: &v1.Container{Name: "c2"},
			expected:  false,
		},
		{
			name:       "container with request == limit in eligible PLR pod is ineligible",
			plrEnabled: true,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: getResourceList("", "2Gi"),
						Limits:   getResourceList("", "4Gi"),
					},
					Containers: []v1.Container{
						{Name: "c1", Resources: getResourceRequirements(getResourceList("", "1Gi"), getResourceList("", "1Gi"))},
					},
				},
			},
			container: &v1.Container{Name: "c1", Resources: getResourceRequirements(getResourceList("", "1Gi"), getResourceList("", "1Gi"))},
			expected:  false,
		},
		{
			name:       "ephemeral container in eligible PLR pod is ineligible",
			plrEnabled: true,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: getResourceList("", "2Gi"),
						Limits:   getResourceList("", "4Gi"),
					},
					Containers: []v1.Container{{Name: "c1"}},
					EphemeralContainers: []v1.EphemeralContainer{
						{EphemeralContainerCommon: v1.EphemeralContainerCommon{Name: "debug"}},
					},
				},
			},
			container: &v1.Container{Name: "debug"},
			expected:  false,
		},
		{
			name:       "synthetic resize container with inherited pod memory limit for resource-less container in pod.Spec remains eligible",
			plrEnabled: true,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: getResourceList("100m", "1Gi"),
						Limits:   getResourceList("200m", "2Gi"),
					},
					Containers: []v1.Container{
						{
							Name:      "c1",
							Resources: getResourceRequirements(getResourceList("100m", ""), getResourceList("200m", "")),
						},
					},
				},
			},
			// Simulates updatePodContainerResources populating Limits[memory] from pod.Spec.Resources.Limits[memory]
			// while Requests[memory] is 0.
			container: &v1.Container{
				Name:      "c1",
				Resources: getResourceRequirements(getResourceList("150m", "0"), getResourceList("200m", "2Gi")),
			},
			expected: true,
		},
		{
			name:       "synthetic resize initContainer with inherited pod memory limit for resource-less sidecar in pod.Spec remains eligible",
			plrEnabled: true,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: getResourceList("100m", "1Gi"),
						Limits:   getResourceList("200m", "2Gi"),
					},
					InitContainers: []v1.Container{
						{
							Name:      "sidecar",
							Resources: getResourceRequirements(getResourceList("50m", ""), getResourceList("100m", "")),
						},
					},
					Containers: []v1.Container{{Name: "c1"}},
				},
			},
			container: &v1.Container{
				Name:      "sidecar",
				Resources: getResourceRequirements(getResourceList("75m", "0"), getResourceList("100m", "2Gi")),
			},
			expected: true,
		},
		{
			name:       "Case 6: container with req < lim in Burstable pod where PodMemoryRequest == PodMemoryLimit is ineligible",
			plrEnabled: true,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: getResourceList("1", "4Gi"),
						Limits:   getResourceList("2", "4Gi"),
					},
					Containers: []v1.Container{
						{Name: "c1", Resources: getResourceRequirements(getResourceList("", "1Gi"), getResourceList("", "2Gi"))},
					},
				},
			},
			container: &v1.Container{Name: "c1", Resources: getResourceRequirements(getResourceList("", "1Gi"), getResourceList("", "2Gi"))},
			expected:  false,
		},
		{
			name:       "resource-less container when PodLevelResources feature gate is disabled is ineligible",
			plrEnabled: false,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: getResourceList("", "1Gi"),
						Limits:   getResourceList("", "2Gi"),
					},
					Containers: []v1.Container{
						{Name: "c1", Resources: getResourceRequirements(getResourceList("", "512Mi"), getResourceList("", "1Gi"))},
						{Name: "c2"},
					},
				},
			},
			container: &v1.Container{Name: "c2"},
			expected:  false,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			if !tc.plrEnabled {
				featuregatetesting.SetFeatureGateEmulationVersionDuringTest(t, utilfeature.DefaultFeatureGate, version.MustParse("1.37"))
			}
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.PodLevelResources, tc.plrEnabled)
			if got := IsContainerEligibleForSwap(tc.pod, tc.container); got != tc.expected {
				t.Fatalf("IsContainerEligibleForSwap() = %t, want %t", got, tc.expected)
			}
		})
	}
}

func TestCheckSwapControllerAvailability(t *testing.T) {
	testCases := []struct {
		name      string
		isCgroup2 bool
		setup     func(t *testing.T, cgroupRoot string) string
		expected  bool
	}{
		{
			name:      "cgroup v1 swap controller file present returns true",
			isCgroup2: false,
			setup: func(t *testing.T, cgroupRoot string) string {
				memDir := filepath.Join(cgroupRoot, "memory")
				if err := os.MkdirAll(memDir, 0755); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(filepath.Join(memDir, "memory.memsw.limit_in_bytes"), []byte("max\n"), 0644); err != nil {
					t.Fatal(err)
				}
				return ""
			},
			expected: true,
		},
		{
			name:      "cgroup v1 swap controller file missing returns false",
			isCgroup2: false,
			setup: func(t *testing.T, cgroupRoot string) string {
				return ""
			},
			expected: false,
		},
		{
			name:      "cgroup v2 swap controller file present in self cgroup returns true",
			isCgroup2: true,
			setup: func(t *testing.T, cgroupRoot string) string {
				selfDir := filepath.Join(cgroupRoot, "kubelet.slice")
				if err := os.MkdirAll(selfDir, 0755); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(filepath.Join(selfDir, Cgroup2MaxSwapFilename), []byte("max\n"), 0644); err != nil {
					t.Fatal(err)
				}
				procFile := filepath.Join(t.TempDir(), "cgroup")
				if err := os.WriteFile(procFile, []byte("0::/kubelet.slice\n"), 0644); err != nil {
					t.Fatal(err)
				}
				return procFile
			},
			expected: true,
		},
		{
			name:      "cgroup v2 swap controller file missing in self cgroup returns false",
			isCgroup2: true,
			setup: func(t *testing.T, cgroupRoot string) string {
				selfDir := filepath.Join(cgroupRoot, "kubelet.slice")
				if err := os.MkdirAll(selfDir, 0755); err != nil {
					t.Fatal(err)
				}
				procFile := filepath.Join(t.TempDir(), "cgroup")
				if err := os.WriteFile(procFile, []byte("0::/kubelet.slice\n"), 0644); err != nil {
					t.Fatal(err)
				}
				return procFile
			},
			expected: false,
		},
		{
			name:      "cgroup v2 missing proc cgroup file returns false",
			isCgroup2: true,
			setup: func(t *testing.T, cgroupRoot string) string {
				return filepath.Join(t.TempDir(), "nonexistent")
			},
			expected: false,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			cgroupRoot := t.TempDir()
			procCgroupPath := tc.setup(t, cgroupRoot)
			if got := checkSwapControllerAvailability(ctx, tc.isCgroup2, cgroupRoot, procCgroupPath); got != tc.expected {
				t.Fatalf("checkSwapControllerAvailability() = %t, want %t", got, tc.expected)
			}
		})
	}
}

func TestResourceConfigForPodSwap(t *testing.T) {
	pod := &v1.Pod{
		Spec: v1.PodSpec{
			Resources: &v1.ResourceRequirements{
				Limits: v1.ResourceList{
					v1.ResourceMemory: resource.MustParse("1Gi"),
					v1.ResourceSwap:   resource.MustParse("512Mi"),
				},
			},
			Containers: []v1.Container{
				{Resources: getResourceRequirements(getResourceList("100m", "512Mi"), getResourceList("200m", "1Gi"))},
			},
		},
	}

	t.Run("sets memory.swap.max when PodLevelResources and WorkloadControlledSwap are enabled", func(t *testing.T) {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.PodLevelResources, true)
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.WorkloadControlledSwap, true)

		rc := ResourceConfigForPod(pod, true, QuotaPeriod, false, kubeletconfig.NoneMemoryReservationPolicy)
		expected := strconv.FormatInt(512*1024*1024, 10)
		if got := rc.Unified[Cgroup2MaxSwapFilename]; got != expected {
			t.Fatalf("expected Unified[%q] = %q, got %q", Cgroup2MaxSwapFilename, expected, got)
		}
	})

	t.Run("omits memory.swap.max when WorkloadControlledSwap is disabled", func(t *testing.T) {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.PodLevelResources, true)
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.WorkloadControlledSwap, false)

		rc := ResourceConfigForPod(pod, true, QuotaPeriod, false, kubeletconfig.NoneMemoryReservationPolicy)
		if _, found := rc.Unified[Cgroup2MaxSwapFilename]; found {
			t.Fatalf("expected Unified[%q] to be omitted when WorkloadControlledSwap is disabled, got %v", Cgroup2MaxSwapFilename, rc.Unified)
		}
	})

	t.Run("podContainerManager strips memory.swap.max on NoSwap or missing swap controller", func(t *testing.T) {
		pcmNoSwap := &podContainerManagerImpl{memorySwapBehavior: "NoSwap", getSwapControllerAvailable: func() bool { return true }}
		if pcmNoSwap.isNodeSwapEnabled() {
			t.Fatalf("expected isNodeSwapEnabled() == false when memorySwapBehavior is NoSwap")
		}

		pcmSwapNoController := &podContainerManagerImpl{memorySwapBehavior: "WorkloadControlledSwap", getSwapControllerAvailable: func() bool { return false }}
		if pcmSwapNoController.isNodeSwapEnabled() {
			t.Fatalf("expected isNodeSwapEnabled() == false when swap controller is unavailable")
		}
	})
}
