/*
Copyright 2024 The Kubernetes Authors.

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

package resource

import (
	"testing"

	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/equality"
	"k8s.io/apimachinery/pkg/api/resource"
	"k8s.io/apimachinery/pkg/util/diff"
	"k8s.io/utils/ptr"
)

func TestPodRequestsAndLimits(t *testing.T) {
	cases := []struct {
		pod              *v1.Pod
		cName            string
		expectedRequests v1.ResourceList
		expectedLimits   v1.ResourceList
	}{
		{
			cName:            "just-limit-no-overhead",
			pod:              getPod("foo", podResources{cpuLimit: "9"}),
			expectedRequests: v1.ResourceList{},
			expectedLimits: v1.ResourceList{
				v1.ResourceName(v1.ResourceCPU): resource.MustParse("9"),
			},
		},
		{
			cName: "just-overhead",
			pod:   getPod("foo", podResources{cpuOverhead: "5", memoryOverhead: "5"}),
			expectedRequests: v1.ResourceList{
				v1.ResourceName(v1.ResourceCPU):    resource.MustParse("5"),
				v1.ResourceName(v1.ResourceMemory): resource.MustParse("5"),
			},
			expectedLimits: v1.ResourceList{},
		},
		{
			cName: "req-and-overhead",
			pod:   getPod("foo", podResources{cpuRequest: "1", memoryRequest: "10", cpuOverhead: "5", memoryOverhead: "5"}),
			expectedRequests: v1.ResourceList{
				v1.ResourceName(v1.ResourceCPU):    resource.MustParse("6"),
				v1.ResourceName(v1.ResourceMemory): resource.MustParse("15"),
			},
			expectedLimits: v1.ResourceList{},
		},
		{
			cName: "all-req-lim-and-overhead",
			pod:   getPod("foo", podResources{cpuRequest: "1", cpuLimit: "2", memoryRequest: "10", memoryLimit: "12", cpuOverhead: "5", memoryOverhead: "5"}),
			expectedRequests: v1.ResourceList{
				v1.ResourceName(v1.ResourceCPU):    resource.MustParse("6"),
				v1.ResourceName(v1.ResourceMemory): resource.MustParse("15"),
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceName(v1.ResourceCPU):    resource.MustParse("7"),
				v1.ResourceName(v1.ResourceMemory): resource.MustParse("17"),
			},
		},
		{
			cName: "req-some-lim-and-overhead",
			pod:   getPod("foo", podResources{cpuRequest: "1", cpuLimit: "2", memoryRequest: "10", cpuOverhead: "5", memoryOverhead: "5"}),
			expectedRequests: v1.ResourceList{
				v1.ResourceName(v1.ResourceCPU):    resource.MustParse("6"),
				v1.ResourceName(v1.ResourceMemory): resource.MustParse("15"),
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceName(v1.ResourceCPU): resource.MustParse("7"),
			},
		},
	}
	for idx, tc := range cases {
		resRequests := PodRequests(tc.pod, PodResourcesOptions{})
		resLimits := PodLimits(tc.pod, PodResourcesOptions{})

		if !equality.Semantic.DeepEqual(tc.expectedRequests, resRequests) {
			t.Errorf("test case failure[%d]: %v, requests:\n expected:\t%v\ngot\t\t%v", idx, tc.cName, tc.expectedRequests, resRequests)
		}

		if !equality.Semantic.DeepEqual(tc.expectedLimits, resLimits) {
			t.Errorf("test case failure[%d]: %v, limits:\n expected:\t%v\ngot\t\t%v", idx, tc.cName, tc.expectedLimits, resLimits)
		}
	}
}

func TestPodRequestsAndLimitsWithoutOverhead(t *testing.T) {
	cases := []struct {
		pod              *v1.Pod
		name             string
		expectedRequests v1.ResourceList
		expectedLimits   v1.ResourceList
	}{
		{
			name: "two container no overhead - should just be sum of containers",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "foobar",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceName(v1.ResourceCPU):    resource.MustParse("1"),
									v1.ResourceName(v1.ResourceMemory): resource.MustParse("5"),
								},
								Limits: v1.ResourceList{
									v1.ResourceName(v1.ResourceCPU):    resource.MustParse("2"),
									v1.ResourceName(v1.ResourceMemory): resource.MustParse("10"),
								},
							},
						},
						{
							Name: "foobar2",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceName(v1.ResourceCPU):    resource.MustParse("4"),
									v1.ResourceName(v1.ResourceMemory): resource.MustParse("12"),
								},
								Limits: v1.ResourceList{
									v1.ResourceName(v1.ResourceCPU):    resource.MustParse("8"),
									v1.ResourceName(v1.ResourceMemory): resource.MustParse("24"),
								},
							},
						},
					},
				},
			},
			expectedRequests: v1.ResourceList{
				v1.ResourceName(v1.ResourceCPU):    resource.MustParse("5"),
				v1.ResourceName(v1.ResourceMemory): resource.MustParse("17"),
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceName(v1.ResourceCPU):    resource.MustParse("10"),
				v1.ResourceName(v1.ResourceMemory): resource.MustParse("34"),
			},
		},
		{
			name: "two container with overhead - shouldn't consider overhead",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Overhead: v1.ResourceList{
						v1.ResourceName(v1.ResourceCPU):    resource.MustParse("3"),
						v1.ResourceName(v1.ResourceMemory): resource.MustParse("8"),
					},
					Containers: []v1.Container{
						{
							Name: "foobar",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceName(v1.ResourceCPU):    resource.MustParse("1"),
									v1.ResourceName(v1.ResourceMemory): resource.MustParse("5"),
								},
								Limits: v1.ResourceList{
									v1.ResourceName(v1.ResourceCPU):    resource.MustParse("2"),
									v1.ResourceName(v1.ResourceMemory): resource.MustParse("10"),
								},
							},
						},
						{
							Name: "foobar2",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceName(v1.ResourceCPU):    resource.MustParse("4"),
									v1.ResourceName(v1.ResourceMemory): resource.MustParse("12"),
								},
								Limits: v1.ResourceList{
									v1.ResourceName(v1.ResourceCPU):    resource.MustParse("8"),
									v1.ResourceName(v1.ResourceMemory): resource.MustParse("24"),
								},
							},
						},
					},
				},
			},
			expectedRequests: v1.ResourceList{
				v1.ResourceName(v1.ResourceCPU):    resource.MustParse("5"),
				v1.ResourceName(v1.ResourceMemory): resource.MustParse("17"),
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceName(v1.ResourceCPU):    resource.MustParse("10"),
				v1.ResourceName(v1.ResourceMemory): resource.MustParse("34"),
			},
		},
		{
			name: "two container with overhead, massive init - should just be the largest init",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Overhead: v1.ResourceList{
						v1.ResourceName(v1.ResourceCPU):    resource.MustParse("3"),
						v1.ResourceName(v1.ResourceMemory): resource.MustParse("8"),
					},
					Containers: []v1.Container{
						{
							Name: "foobar",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceName(v1.ResourceCPU):    resource.MustParse("1"),
									v1.ResourceName(v1.ResourceMemory): resource.MustParse("5"),
								},
								Limits: v1.ResourceList{
									v1.ResourceName(v1.ResourceCPU):    resource.MustParse("2"),
									v1.ResourceName(v1.ResourceMemory): resource.MustParse("10"),
								},
							},
						},
						{
							Name: "foobar2",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceName(v1.ResourceCPU):    resource.MustParse("4"),
									v1.ResourceName(v1.ResourceMemory): resource.MustParse("12"),
								},
								Limits: v1.ResourceList{
									v1.ResourceName(v1.ResourceCPU):    resource.MustParse("8"),
									v1.ResourceName(v1.ResourceMemory): resource.MustParse("24"),
								},
							},
						},
					},
					InitContainers: []v1.Container{
						{
							Name: "small-init",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceName(v1.ResourceCPU):    resource.MustParse("1"),
									v1.ResourceName(v1.ResourceMemory): resource.MustParse("5"),
								},
								Limits: v1.ResourceList{
									v1.ResourceName(v1.ResourceCPU):    resource.MustParse("1"),
									v1.ResourceName(v1.ResourceMemory): resource.MustParse("5"),
								},
							},
						},
						{
							Name: "big-init",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceName(v1.ResourceCPU):    resource.MustParse("40"),
									v1.ResourceName(v1.ResourceMemory): resource.MustParse("120"),
								},
								Limits: v1.ResourceList{
									v1.ResourceName(v1.ResourceCPU):    resource.MustParse("80"),
									v1.ResourceName(v1.ResourceMemory): resource.MustParse("240"),
								},
							},
						},
					},
				},
			},
			expectedRequests: v1.ResourceList{
				v1.ResourceName(v1.ResourceCPU):    resource.MustParse("40"),
				v1.ResourceName(v1.ResourceMemory): resource.MustParse("120"),
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceName(v1.ResourceCPU):    resource.MustParse("80"),
				v1.ResourceName(v1.ResourceMemory): resource.MustParse("240"),
			},
		},
	}
	for idx, tc := range cases {
		resRequests := PodRequests(tc.pod, PodResourcesOptions{ExcludeOverhead: true})
		resLimits := PodLimits(tc.pod, PodResourcesOptions{ExcludeOverhead: true})

		if !equality.Semantic.DeepEqual(tc.expectedRequests, resRequests) {
			t.Errorf("test case failure[%d]: %v, requests:\n expected:\t%v\ngot\t\t%v", idx, tc.name, tc.expectedRequests, resRequests)
		}

		if !equality.Semantic.DeepEqual(tc.expectedLimits, resLimits) {
			t.Errorf("test case failure[%d]: %v, limits:\n expected:\t%v\ngot\t\t%v", idx, tc.name, tc.expectedLimits, resLimits)
		}
	}
}

func TestPodResourceRequests(t *testing.T) {
	restartAlways := v1.ContainerRestartPolicyAlways
	testCases := []struct {
		description           string
		options               PodResourcesOptions
		overhead              v1.ResourceList
		podResizeStatus       []v1.PodCondition
		initContainers        []v1.Container
		initContainerStatuses []v1.ContainerStatus
		containers            []v1.Container
		containerStatus       []v1.ContainerStatus
		expectedRequests      v1.ResourceList
	}{
		{
			description: "nil options, larger init container",
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("4"),
			},
			initContainers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("4"),
						},
					},
				},
			},
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("1"),
						},
					},
				},
			},
		},
		{
			description: "nil options, larger containers",
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("5"),
			},
			initContainers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("2"),
						},
					},
				},
			},
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("2"),
						},
					},
				},
				{
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("3"),
						},
					},
				},
			},
		},
		{
			description: "pod overhead excluded",
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("5"),
			},
			options: PodResourcesOptions{
				ExcludeOverhead: true,
			},
			overhead: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("1"),
			},
			initContainers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("2"),
						},
					},
				},
			},
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("2"),
						},
					},
				},
				{
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("3"),
						},
					},
				},
			},
		},
		{
			description: "pod overhead included",
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("6"),
				v1.ResourceMemory: resource.MustParse("1Gi"),
			},
			overhead: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("1"),
				v1.ResourceMemory: resource.MustParse("1Gi"),
			},
			initContainers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("2"),
						},
						Limits: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("2"),
						},
					},
				},
			},
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("2"),
						},
					},
				},
				{
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("3"),
						},
					},
				},
			},
		},
		{
			description: "resized, infeasible",
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("2"),
			},
			podResizeStatus: []v1.PodCondition{{
				Type:   v1.PodResizePending,
				Status: v1.ConditionTrue,
				Reason: v1.PodReasonInfeasible,
			}},
			options: PodResourcesOptions{UseStatusResources: true},
			containers: []v1.Container{
				{
					Name: "container-1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("4"),
						},
					},
				},
			},
			containerStatus: []v1.ContainerStatus{
				{
					Name: "container-1",
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("2"),
						},
					},
				},
			},
		},
		{
			description: "resized, infeasible & in-progress",
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("4"),
			},
			podResizeStatus: []v1.PodCondition{{
				Type:   v1.PodResizePending,
				Status: v1.ConditionTrue,
				Reason: v1.PodReasonInfeasible,
			}},
			options: PodResourcesOptions{UseStatusResources: true},
			containers: []v1.Container{
				{
					Name: "container-1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("6"),
						},
					},
				},
			},
			containerStatus: []v1.ContainerStatus{
				{
					Name: "container-1",
					AllocatedResources: v1.ResourceList{
						v1.ResourceCPU: resource.MustParse("4"),
					},
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("2"),
						},
					},
				},
			},
		},
		{
			description: "resized, no resize status",
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("4"),
			},
			options: PodResourcesOptions{UseStatusResources: true},
			containers: []v1.Container{
				{
					Name: "container-1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("4"),
						},
					},
				},
			},
			containerStatus: []v1.ContainerStatus{
				{
					Name: "container-1",
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("2"),
						},
					},
				},
			},
		},
		{
			description: "resized: per-resource 3-way maximum",
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("30m"),
				v1.ResourceMemory: resource.MustParse("30M"),
				// Note: EphemeralStorage is not resizable, but that doesn't matter for the purposes of this test.
				v1.ResourceEphemeralStorage: resource.MustParse("30G"),
			},
			options: PodResourcesOptions{UseStatusResources: true},
			containers: []v1.Container{
				{
					Name: "container-1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU:              resource.MustParse("30m"),
							v1.ResourceMemory:           resource.MustParse("20M"),
							v1.ResourceEphemeralStorage: resource.MustParse("10G"),
						},
					},
				},
			},
			containerStatus: []v1.ContainerStatus{
				{
					Name: "container-1",
					AllocatedResources: v1.ResourceList{
						v1.ResourceCPU:              resource.MustParse("20m"),
						v1.ResourceMemory:           resource.MustParse("10M"),
						v1.ResourceEphemeralStorage: resource.MustParse("30G"),
					},
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU:              resource.MustParse("10m"),
							v1.ResourceMemory:           resource.MustParse("30M"),
							v1.ResourceEphemeralStorage: resource.MustParse("20G"),
						},
					},
				},
			},
		},
		{
			description: "resized, infeasible, but don't use status",
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("4"),
			},
			podResizeStatus: []v1.PodCondition{{
				Type:   v1.PodResizePending,
				Status: v1.ConditionTrue,
				Reason: v1.PodReasonInfeasible,
			}},
			options: PodResourcesOptions{UseStatusResources: false},
			containers: []v1.Container{
				{
					Name: "container-1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("4"),
						},
					},
				},
			},
			containerStatus: []v1.ContainerStatus{
				{
					Name: "container-1",
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("2"),
						},
					},
				},
			},
		},
		{
			description: "resized, restartable init container, infeasible",
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("2"),
			},
			podResizeStatus: []v1.PodCondition{{
				Type:   v1.PodResizePending,
				Status: v1.ConditionTrue,
				Reason: v1.PodReasonInfeasible,
			}},
			options: PodResourcesOptions{UseStatusResources: true},
			initContainers: []v1.Container{
				{
					Name:          "restartable-init-1",
					RestartPolicy: &restartAlways,
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("4"),
						},
					},
				},
			},
			initContainerStatuses: []v1.ContainerStatus{
				{
					Name: "restartable-init-1",
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("2"),
						},
					},
				},
			},
		},
		{
			description: "resized, restartable init container, no resize status",
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("4"),
			},
			options: PodResourcesOptions{UseStatusResources: true},
			initContainers: []v1.Container{
				{
					Name:          "restartable-init-1",
					RestartPolicy: &restartAlways,
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("4"),
						},
					},
				},
			},
			initContainerStatuses: []v1.ContainerStatus{
				{
					Name: "restartable-init-1",
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("2"),
						},
					},
				},
			},
		},
		{
			description: "resized, restartable init container, infeasible, but don't use status",
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("4"),
			},
			podResizeStatus: []v1.PodCondition{{
				Type:   v1.PodResizePending,
				Status: v1.ConditionTrue,
				Reason: v1.PodReasonInfeasible,
			}},
			options: PodResourcesOptions{UseStatusResources: false},
			initContainers: []v1.Container{
				{
					Name:          "restartable-init-1",
					RestartPolicy: &restartAlways,
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("4"),
						},
					},
				},
			},
			initContainerStatuses: []v1.ContainerStatus{
				{
					Name: "restartable-init-1",
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("2"),
						},
					},
				},
			},
		},
		{
			description: "restartable init container",
			expectedRequests: v1.ResourceList{
				// restartable init + regular container
				v1.ResourceCPU: resource.MustParse("2"),
			},
			initContainers: []v1.Container{
				{
					Name:          "restartable-init-1",
					RestartPolicy: &restartAlways,
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("1"),
						},
					},
				},
			},
			containers: []v1.Container{
				{
					Name: "container-1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("1"),
						},
					},
				},
			},
		},
		{
			description: "multiple restartable init containers",
			expectedRequests: v1.ResourceList{
				// max(5, restartable init containers(3+2+1) + regular(1)) = 7
				v1.ResourceCPU: resource.MustParse("7"),
			},
			initContainers: []v1.Container{
				{
					Name: "init-1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("5"),
						},
					},
				},
				{
					Name:          "restartable-init-1",
					RestartPolicy: &restartAlways,
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("1"),
						},
					},
				},
				{
					Name:          "restartable-init-2",
					RestartPolicy: &restartAlways,
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("2"),
						},
					},
				},
				{
					Name:          "restartable-init-3",
					RestartPolicy: &restartAlways,
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("3"),
						},
					},
				},
			},
			containers: []v1.Container{
				{
					Name: "container-1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("1"),
						},
					},
				},
			},
		},
		{
			description: "multiple restartable and regular init containers",
			expectedRequests: v1.ResourceList{
				// init-2 requires 5 + the previously running restartable init
				// containers(1+2) = 8, the restartable init container that starts
				// after it doesn't count
				v1.ResourceCPU: resource.MustParse("8"),
			},
			initContainers: []v1.Container{
				{
					Name: "init-1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("5"),
						},
					},
				},
				{
					Name:          "restartable-init-1",
					RestartPolicy: &restartAlways,
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("1"),
						},
					},
				},
				{
					Name:          "restartable-init-2",
					RestartPolicy: &restartAlways,
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("2"),
						},
					},
				},
				{
					Name: "init-2",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("5"),
						},
					},
				},
				{
					Name:          "restartable-init-3",
					RestartPolicy: &restartAlways,
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("3"),
						},
					},
				},
			},
			containers: []v1.Container{
				{
					Name: "container-1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("1"),
						},
					},
				},
			},
		},
		{
			description: "restartable-init, init and regular",
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("210"),
			},
			initContainers: []v1.Container{
				{
					Name:          "restartable-init-1",
					RestartPolicy: &restartAlways,
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("10"),
						},
					},
				},
				{
					Name: "init-1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("200"),
						},
					},
				},
			},
			containers: []v1.Container{
				{
					Name: "container-1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("100"),
						},
					},
				},
			},
		},
		{
			description: "aggregate request resolves max of sums instead of sum of maxes",
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("3"),
			},
			options: PodResourcesOptions{UseStatusResources: true},
			containers: []v1.Container{
				{
					Name: "c1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("1"),
						},
					},
				},
				{
					Name: "c2",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("2"),
						},
					},
				},
			},
			containerStatus: []v1.ContainerStatus{
				{
					Name: "c1",
					AllocatedResources: v1.ResourceList{
						v1.ResourceCPU: resource.MustParse("2"),
					},
				},
				{
					Name: "c2",
					AllocatedResources: v1.ResourceList{
						v1.ResourceCPU: resource.MustParse("1"),
					},
				},
			},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.description, func(t *testing.T) {
			p := &v1.Pod{
				Spec: v1.PodSpec{
					Containers:     tc.containers,
					InitContainers: tc.initContainers,
					Overhead:       tc.overhead,
				},
				Status: v1.PodStatus{
					ContainerStatuses:     tc.containerStatus,
					InitContainerStatuses: tc.initContainerStatuses,
					Conditions:            tc.podResizeStatus,
				},
			}
			populatePodStatusResourcesForTest(p)
			request := PodRequests(p, tc.options)
			if !equality.Semantic.DeepEqual(request, tc.expectedRequests) {
				t.Errorf("got=%v, want=%v, diff=%s", request, tc.expectedRequests, diff.Diff(request, tc.expectedRequests))
			}
		})
	}
}

func TestPodResourceRequestsReuse(t *testing.T) {
	expectedRequests := v1.ResourceList{
		v1.ResourceCPU: resource.MustParse("1"),
	}
	p := &v1.Pod{
		Spec: v1.PodSpec{
			Containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Requests: expectedRequests,
					},
				},
			},
		},
	}

	opts := PodResourcesOptions{
		Reuse: v1.ResourceList{
			v1.ResourceCPU: resource.MustParse("25"),
		},
	}
	requests := PodRequests(p, opts)

	if !equality.Semantic.DeepEqual(requests, expectedRequests) {
		t.Errorf("got=%v, want=%v, diff=%s", requests, expectedRequests, diff.Diff(requests, expectedRequests))
	}

	// should re-use the maps we passed in
	if !equality.Semantic.DeepEqual(opts.Reuse, expectedRequests) {
		t.Errorf("got=%v, want=%v, diff=%s", requests, expectedRequests, diff.Diff(opts.Reuse, expectedRequests))
	}
}

func TestPodResourceLimits(t *testing.T) {
	restartAlways := v1.ContainerRestartPolicyAlways
	testCases := []struct {
		description           string
		options               PodResourcesOptions
		overhead              v1.ResourceList
		podLevelResources     *v1.ResourceRequirements
		initContainers        []v1.Container
		initContainerStatuses []v1.ContainerStatus
		containers            []v1.Container
		containerStatuses     []v1.ContainerStatus
		expectedLimits        v1.ResourceList
	}{
		{
			description: "nil options, larger init container",
			expectedLimits: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("4"),
			},
			initContainers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("4"),
						},
					},
				},
			},
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("1"),
						},
					},
				},
			},
		},
		{
			description: "nil options, larger containers",
			expectedLimits: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("5"),
			},
			initContainers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("2"),
						},
					},
				},
			},
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("2"),
						},
					},
				},
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("3"),
						},
					},
				},
			},
		},
		{
			description: "pod overhead excluded",
			expectedLimits: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("5"),
			},
			options: PodResourcesOptions{
				ExcludeOverhead: true,
			},
			overhead: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("1"),
			},
			initContainers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("2"),
						},
					},
				},
			},
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("2"),
						},
					},
				},
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("3"),
						},
					},
				},
			},
		},
		{
			description: "pod overhead included",
			overhead: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("1"),
				v1.ResourceMemory: resource.MustParse("1Gi"),
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("6"),
				// overhead is only added to non-zero limits, so there will be no expected memory limit
			},
			initContainers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("2"),
						},
					},
				},
			},
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("2"),
						},
					},
				},
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("3"),
						},
					},
				},
			},
		},
		{
			description:    "no limited containers should result in no limits for the pod",
			expectedLimits: v1.ResourceList{},
			initContainers: []v1.Container{},
			containers: []v1.Container{
				{
					// Unlimited container
				},
			},
		},
		{
			description:    "aggregate does not contain cpu and memory limits when they are omitted in one container",
			expectedLimits: v1.ResourceList{},
			initContainers: []v1.Container{},
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("2"),
							v1.ResourceMemory: resource.MustParse("2Gi"),
						},
					},
				},
				{
					// Unlimited container
				},
			},
		},
		{
			description:    "aggregate does not contain cpu and memory limits when they are omitted in one init container",
			expectedLimits: v1.ResourceList{},
			initContainers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("2"),
							v1.ResourceMemory: resource.MustParse("2Gi"),
						},
					},
				},
				{
					// Unlimited init container
				},
			},
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("1"),
							v1.ResourceMemory: resource.MustParse("1Gi"),
						},
					},
				},
			},
		},
		{
			description: "restartable init container",
			expectedLimits: v1.ResourceList{
				// restartable init + regular container
				v1.ResourceCPU: resource.MustParse("2"),
			},
			initContainers: []v1.Container{
				{
					Name:          "restartable-init-1",
					RestartPolicy: &restartAlways,
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("1"),
						},
					},
				},
			},
			containers: []v1.Container{
				{
					Name: "container-1",
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("1"),
						},
					},
				},
			},
		},
		{
			description: "multiple restartable init containers",
			expectedLimits: v1.ResourceList{
				// max(5, restartable init containers(3+2+1) + regular(1)) = 7
				v1.ResourceCPU: resource.MustParse("7"),
			},
			initContainers: []v1.Container{
				{
					Name: "init-1",
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("5"),
						},
					},
				},
				{
					Name:          "restartable-init-1",
					RestartPolicy: &restartAlways,
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("1"),
						},
					},
				},
				{
					Name:          "restartable-init-2",
					RestartPolicy: &restartAlways,
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("2"),
						},
					},
				},
				{
					Name:          "restartable-init-3",
					RestartPolicy: &restartAlways,
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("3"),
						},
					},
				},
			},
			containers: []v1.Container{
				{
					Name: "container-1",
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("1"),
						},
					},
				},
			},
		},
		{
			description: "multiple restartable and regular init containers",
			expectedLimits: v1.ResourceList{
				// init-2 requires 5 + the previously running restartable init
				// containers(1+2) = 8, the restartable init container that starts
				// after it doesn't count
				v1.ResourceCPU: resource.MustParse("8"),
			},
			initContainers: []v1.Container{
				{
					Name: "init-1",
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("5"),
						},
					},
				},
				{
					Name:          "restartable-init-1",
					RestartPolicy: &restartAlways,
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("1"),
						},
					},
				},
				{
					Name:          "restartable-init-2",
					RestartPolicy: &restartAlways,
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("2"),
						},
					},
				},
				{
					Name: "init-2",
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("5"),
						},
					},
				},
				{
					Name:          "restartable-init-3",
					RestartPolicy: &restartAlways,
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("3"),
						},
					},
				},
			},
			containers: []v1.Container{
				{
					Name: "container-1",
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("1"),
						},
					},
				},
			},
		},
		{
			description: "restartable-init, init and regular",
			expectedLimits: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("210"),
			},
			initContainers: []v1.Container{
				{
					Name:          "restartable-init-1",
					RestartPolicy: &restartAlways,
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("10"),
						},
					},
				},
				{
					Name: "init-1",
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("200"),
						},
					},
				},
			},
			containers: []v1.Container{
				{
					Name: "container-1",
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("100"),
						},
					},
				},
			},
		},
		{
			description: "pod scaled up",
			expectedLimits: v1.ResourceList{
				v1.ResourceMemory: resource.MustParse("2Gi"),
			},
			options: PodResourcesOptions{UseStatusResources: true},
			containers: []v1.Container{
				{
					Name: "container-1",
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("2Gi"),
						},
					},
				},
			},
			containerStatuses: []v1.ContainerStatus{
				{
					Name: "container-1",
					Resources: &v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("1Gi"),
						},
					},
				},
			},
		},
		{
			description: "pod scaled down",
			expectedLimits: v1.ResourceList{
				v1.ResourceMemory: resource.MustParse("2Gi"),
			},
			options: PodResourcesOptions{UseStatusResources: true},
			containers: []v1.Container{
				{
					Name: "container-1",
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("1Gi"),
						},
					},
				},
			},
			containerStatuses: []v1.ContainerStatus{
				{
					Name: "container-1",
					Resources: &v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("2Gi"),
						},
					},
				},
			},
		},
		{
			description: "pod scaled down, don't use status",
			expectedLimits: v1.ResourceList{
				v1.ResourceMemory: resource.MustParse("1Gi"),
			},
			options: PodResourcesOptions{UseStatusResources: false},
			containers: []v1.Container{
				{
					Name: "container-1",
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("1Gi"),
						},
					},
				},
			},
			containerStatuses: []v1.ContainerStatus{
				{
					Name: "container-1",
					Resources: &v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("2Gi"),
						},
					},
				},
			},
		},
		{
			description: "pod scaled up with restartable init containers",
			expectedLimits: v1.ResourceList{
				v1.ResourceMemory: resource.MustParse("2Gi"),
			},
			options: PodResourcesOptions{UseStatusResources: true},
			initContainers: []v1.Container{
				{
					Name:          "restartable-init-1",
					RestartPolicy: &restartAlways,
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("2Gi"),
						},
					},
				},
			},
			initContainerStatuses: []v1.ContainerStatus{
				{
					Name: "restartable-init-1",
					Resources: &v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("1Gi"),
						},
					},
				},
			},
		},
		{
			description: "pod scaled down with restartable init containers",
			expectedLimits: v1.ResourceList{
				v1.ResourceMemory: resource.MustParse("2Gi"),
			},
			options: PodResourcesOptions{UseStatusResources: true},
			initContainers: []v1.Container{
				{
					Name:          "restartable-init-1",
					RestartPolicy: &restartAlways,
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("1Gi"),
						},
					},
				},
			},
			initContainerStatuses: []v1.ContainerStatus{
				{
					Name: "restartable-init-1",
					Resources: &v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("2Gi"),
						},
					},
				},
			},
		},
		{
			description: "pod scaled down with restartable init containers, don't use status",
			expectedLimits: v1.ResourceList{
				v1.ResourceMemory: resource.MustParse("1Gi"),
			},
			options: PodResourcesOptions{UseStatusResources: false},
			initContainers: []v1.Container{
				{
					Name:          "restartable-init-1",
					RestartPolicy: &restartAlways,
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("1Gi"),
						},
					},
				},
			},
			initContainerStatuses: []v1.ContainerStatus{
				{
					Name: "restartable-init-1",
					Resources: &v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("2Gi"),
						},
					},
				},
			},
		},
		{
			description: "aggregate limit resolves max of sums instead of sum of maxes",
			expectedLimits: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("3"),
			},
			options: PodResourcesOptions{UseStatusResources: true},
			containers: []v1.Container{
				{
					Name: "c1",
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
					},
				},
				{
					Name: "c2",
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
					},
				},
			},
			containerStatuses: []v1.ContainerStatus{
				{
					Name: "c1",
					Resources: &v1.ResourceRequirements{
						Limits: v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
					},
				},
				{
					Name: "c2",
					Resources: &v1.ResourceRequirements{
						Limits: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
					},
				},
			},
		},
		{
			description: "aggregate contains ephemeral-storage limit when limit is omitted in one container",
			containers: []v1.Container{
				{Resources: v1.ResourceRequirements{Limits: v1.ResourceList{v1.ResourceEphemeralStorage: resource.MustParse("1Gi")}}},
				{Resources: v1.ResourceRequirements{Limits: v1.ResourceList{}}},
			},
			expectedLimits: v1.ResourceList{v1.ResourceEphemeralStorage: resource.MustParse("1Gi")},
		},
		{
			description: "aggregate contains hugepages limit when limit is omitted in one container, which contributes zero",
			containers: []v1.Container{
				{Resources: v1.ResourceRequirements{Limits: v1.ResourceList{"hugepages-2Mi": resource.MustParse("2Mi")}}},
				{Resources: v1.ResourceRequirements{Limits: v1.ResourceList{}}},
			},
			expectedLimits: v1.ResourceList{"hugepages-2Mi": resource.MustParse("2Mi")},
		},
		{
			description: "aggregate contains extended resource limit when limit is omitted in one container, which contributes zero",
			containers: []v1.Container{
				{Resources: v1.ResourceRequirements{Limits: v1.ResourceList{"example.com/gpu": resource.MustParse("1")}}},
				{Resources: v1.ResourceRequirements{Limits: v1.ResourceList{}}},
			},
			expectedLimits: v1.ResourceList{"example.com/gpu": resource.MustParse("1")},
		},
		{
			description:       "aggregate contains pod-level cpu limit when limit is omitted in one container",
			podLevelResources: &v1.ResourceRequirements{Limits: v1.ResourceList{v1.ResourceCPU: resource.MustParse("4")}},
			containers: []v1.Container{
				{Resources: v1.ResourceRequirements{Limits: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")}}},
				{Resources: v1.ResourceRequirements{Limits: v1.ResourceList{}}},
			},
			expectedLimits: v1.ResourceList{v1.ResourceCPU: resource.MustParse("4")},
		},
		{
			description: "aggregate does not contain cpu limit or its overhead when limit is omitted in one container",
			overhead: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("100m"),
				v1.ResourceMemory: resource.MustParse("64Mi"),
			},
			containers: []v1.Container{
				{Resources: v1.ResourceRequirements{Limits: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("1"),
					v1.ResourceMemory: resource.MustParse("1Gi"),
				}}},
				{Resources: v1.ResourceRequirements{Limits: v1.ResourceList{
					v1.ResourceMemory: resource.MustParse("1Gi"),
				}}},
			},
			expectedLimits: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2112Mi")},
		},
		{
			description: "aggregate does not contain cpu limit when limit is omitted in a restartable init container",
			initContainers: []v1.Container{
				{
					RestartPolicy: &restartAlways,
					Resources:     v1.ResourceRequirements{Limits: v1.ResourceList{}},
				},
			},
			containers: []v1.Container{
				{Resources: v1.ResourceRequirements{Limits: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")}}},
			},
			expectedLimits: v1.ResourceList{},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.description, func(t *testing.T) {
			p := &v1.Pod{
				Spec: v1.PodSpec{
					Containers:     tc.containers,
					InitContainers: tc.initContainers,
					Overhead:       tc.overhead,
					Resources:      tc.podLevelResources,
				},
				Status: v1.PodStatus{
					ContainerStatuses:     tc.containerStatuses,
					InitContainerStatuses: tc.initContainerStatuses,
				},
			}
			populatePodStatusResourcesForTest(p)
			limits := PodLimits(p, tc.options)
			if !equality.Semantic.DeepEqual(limits, tc.expectedLimits) {
				t.Errorf("got=%v, want=%v, diff=%s", limits, tc.expectedLimits, diff.Diff(limits, tc.expectedLimits))
			}
		})
	}
}

func TestIsPodLevelResourcesSet(t *testing.T) {
	testCases := []struct {
		name         string
		podResources *v1.ResourceRequirements
		expected     bool
	}{
		{
			name:     "nil resources struct",
			expected: false,
		},
		{
			name:         "empty resources struct",
			podResources: &v1.ResourceRequirements{},
			expected:     false,
		},
		{
			name: "only unsupported resource requests set",
			podResources: &v1.ResourceRequirements{
				Requests: v1.ResourceList{v1.ResourceEphemeralStorage: resource.MustParse("1Mi")},
			},
			expected: false,
		},
		{
			name: "only unsupported resource limits set",
			podResources: &v1.ResourceRequirements{
				Limits: v1.ResourceList{v1.ResourceEphemeralStorage: resource.MustParse("1Mi")},
			},
			expected: false,
		},
		{
			name: "unsupported and suported resources requests set",
			podResources: &v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceEphemeralStorage: resource.MustParse("1Mi"),
					v1.ResourceCPU:              resource.MustParse("1m"),
				},
			},
			expected: true,
		},
		{
			name: "unsupported and suported resources limits set",
			podResources: &v1.ResourceRequirements{
				Limits: v1.ResourceList{
					v1.ResourceEphemeralStorage: resource.MustParse("1Mi"),
					v1.ResourceCPU:              resource.MustParse("1m"),
				},
			},
			expected: true,
		},
		{
			// pids is limit-only and not a supported pod-level resource: on its
			// own it must not flip a pod onto pod-level resource code paths
			// (QOS, quota, cgroup cpu/memory computations).
			name: "only limit-only resource (pids) limits set",
			podResources: &v1.ResourceRequirements{
				Limits: v1.ResourceList{v1.ResourcePID: resource.MustParse("2048")},
			},
			expected: false,
		},
		{
			name: "limit-only resource (pids) alongside supported resource limits set",
			podResources: &v1.ResourceRequirements{
				Limits: v1.ResourceList{
					v1.ResourcePID: resource.MustParse("2048"),
					v1.ResourceCPU: resource.MustParse("1m"),
				},
			},
			expected: true,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			testPod := &v1.Pod{Spec: v1.PodSpec{Resources: tc.podResources}}
			if got := IsPodLevelResourcesSet(testPod); got != tc.expected {
				t.Errorf("got=%t, want=%t", got, tc.expected)
			}
		})
	}

}

func TestPodResourcesWithPIDLimit(t *testing.T) {
	// pids is limit-only and non-accountable: it must never surface in the
	// PodRequests/PodLimits aggregation helpers, whether it is the only
	// pod-level entry or set alongside cpu/memory.
	containerResources := v1.ResourceRequirements{
		Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("100m")},
		Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("100m")},
	}

	testCases := []struct {
		name            string
		podResources    *v1.ResourceRequirements
		expectedCPULims string
	}{
		{
			name: "pids-only pod-level limits",
			podResources: &v1.ResourceRequirements{
				Limits: v1.ResourceList{v1.ResourcePID: resource.MustParse("2048")},
			},
			expectedCPULims: "100m", // aggregated from containers; pod-level branch not taken
		},
		{
			name: "pids alongside pod-level cpu limits",
			podResources: &v1.ResourceRequirements{
				Limits: v1.ResourceList{
					v1.ResourceCPU: resource.MustParse("200m"),
					v1.ResourcePID: resource.MustParse("2048"),
				},
			},
			expectedCPULims: "200m", // pod-level limit wins; pids still excluded
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			pod := &v1.Pod{
				Spec: v1.PodSpec{
					Resources:  tc.podResources,
					Containers: []v1.Container{{Name: "c1", Resources: containerResources}},
				},
			}

			requests := PodRequests(pod, PodResourcesOptions{})
			if _, ok := requests[v1.ResourcePID]; ok {
				t.Errorf("PodRequests must never contain pids, got: %v", requests)
			}

			limits := PodLimits(pod, PodResourcesOptions{})
			if _, ok := limits[v1.ResourcePID]; ok {
				t.Errorf("PodLimits must not contain the limit-only pids resource, got: %v", limits)
			}
			if cpu := limits[v1.ResourceCPU]; cpu.String() != tc.expectedCPULims {
				t.Errorf("expected cpu limit %s, got %s", tc.expectedCPULims, cpu.String())
			}
		})
	}
}

func TestIsPodLevelLimitsSet(t *testing.T) {
	testCases := []struct {
		name         string
		podResources *v1.ResourceRequirements
		expected     bool
	}{
		{
			name:     "nil resources struct",
			expected: false,
		},
		{
			name:         "empty resources struct",
			podResources: &v1.ResourceRequirements{},
			expected:     false,
		},
		{
			name: "only resource requests set",
			podResources: &v1.ResourceRequirements{
				Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("100Mi")},
			},
			expected: false,
		},
		{
			name: "only unsupported resource limits set",
			podResources: &v1.ResourceRequirements{
				Limits: v1.ResourceList{v1.ResourceEphemeralStorage: resource.MustParse("1Mi")},
			},
			expected: false,
		},
		{
			name: "unsupported and suported resources limits set",
			podResources: &v1.ResourceRequirements{
				Limits: v1.ResourceList{
					v1.ResourceEphemeralStorage: resource.MustParse("1Mi"),
					v1.ResourceCPU:              resource.MustParse("1m"),
				},
			},
			expected: true,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			testPod := &v1.Pod{Spec: v1.PodSpec{Resources: tc.podResources}}
			if got := IsPodLevelLimitsSet(testPod); got != tc.expected {
				t.Errorf("got=%t, want=%t", got, tc.expected)
			}
		})
	}

}

func TestPodLevelResourceRequests(t *testing.T) {
	restartAlways := v1.ContainerRestartPolicyAlways
	testCases := []struct {
		name             string
		opts             PodResourcesOptions
		podResources     v1.ResourceRequirements
		overhead         v1.ResourceList
		initContainers   []v1.Container
		containers       []v1.Container
		statusRequests   *v1.ResourceRequirements
		allocated        v1.ResourceList
		conditions       []v1.PodCondition
		expectedRequests v1.ResourceList
	}{
		{
			name:             "nil",
			expectedRequests: v1.ResourceList{},
		},
		{
			name:             "pod level memory resource with SkipPodLevelResources true",
			podResources:     v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Mi")}},
			opts:             PodResourcesOptions{SkipPodLevelResources: true},
			expectedRequests: v1.ResourceList{},
		},
		{
			name:             "pod level memory resource with SkipPodLevelResources false",
			podResources:     v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Mi")}},
			opts:             PodResourcesOptions{SkipPodLevelResources: false},
			expectedRequests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Mi")},
		},
		{
			name:         "pod level memory and container level cpu resources with SkipPodLevelResources false",
			podResources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Mi")}},
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("2m")}},
				},
			},
			opts:             PodResourcesOptions{SkipPodLevelResources: false},
			expectedRequests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Mi"), v1.ResourceCPU: resource.MustParse("2m")},
		},
		{
			name:         "pod level unsupported resources set at both pod-level and container-level with SkipPodLevelResources false",
			podResources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceStorage: resource.MustParse("2Mi")}},
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceStorage: resource.MustParse("3Mi")}},
				},
			},
			opts:             PodResourcesOptions{SkipPodLevelResources: false},
			expectedRequests: v1.ResourceList{v1.ResourceStorage: resource.MustParse("3Mi")},
		},
		{
			name:         "pod level unsupported resources set at pod-level with SkipPodLevelResources false",
			podResources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceStorage: resource.MustParse("2Mi")}},
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("3Mi")}},
				},
			},
			opts:             PodResourcesOptions{SkipPodLevelResources: false},
			expectedRequests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("3Mi")},
		},
		{
			name: "only container level resources set with SkipPodLevelResources false",
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("3Mi"),
							v1.ResourceCPU:    resource.MustParse("2m"),
						},
					},
				},
			},
			opts:             PodResourcesOptions{SkipPodLevelResources: false},
			expectedRequests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("3Mi"), v1.ResourceCPU: resource.MustParse("2m")},
		},
		{
			name: "both container-level and pod-level resources set with SkipPodLevelResources false",
			podResources: v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceMemory: resource.MustParse("6Mi"),
					v1.ResourceCPU:    resource.MustParse("8m"),
				},
			},
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("3Mi"),
							v1.ResourceCPU:    resource.MustParse("2m"),
						},
					},
				},
			},
			opts:             PodResourcesOptions{SkipPodLevelResources: false},
			expectedRequests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("6Mi"), v1.ResourceCPU: resource.MustParse("8m")},
		},
		{
			name: "container-level resources and init container set with SkipPodLevelResources false",
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("3Mi"),
							v1.ResourceCPU:    resource.MustParse("2m"),
						},
					},
				},
			},
			initContainers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("5Mi"),
							v1.ResourceCPU:    resource.MustParse("4m"),
						},
					},
				},
			},
			opts:             PodResourcesOptions{SkipPodLevelResources: false},
			expectedRequests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("5Mi"), v1.ResourceCPU: resource.MustParse("4m")},
		},
		{
			name: "container-level resources and init container set with SkipPodLevelResources false",
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("3Mi"),
							v1.ResourceCPU:    resource.MustParse("2m"),
						},
					},
				},
			},
			initContainers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("5Mi"),
							v1.ResourceCPU:    resource.MustParse("4m"),
						},
					},
				},
			},
			opts:             PodResourcesOptions{SkipPodLevelResources: true},
			expectedRequests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("5Mi"), v1.ResourceCPU: resource.MustParse("4m")},
		},
		{
			name: "container-level resources and sidecar container set with SkipPodLevelResources false",
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("3Mi"),
							v1.ResourceCPU:    resource.MustParse("2m"),
						},
					},
				},
			},
			initContainers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("5Mi"),
							v1.ResourceCPU:    resource.MustParse("4m"),
						},
					},
					RestartPolicy: &restartAlways,
				},
			},
			opts:             PodResourcesOptions{SkipPodLevelResources: false},
			expectedRequests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("8Mi"), v1.ResourceCPU: resource.MustParse("6m")},
		},
		{
			name: "container-level resources, init and sidecar container set with SkipPodLevelResources false",
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("3Mi"),
							v1.ResourceCPU:    resource.MustParse("2m"),
						},
					},
				},
			},
			initContainers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("5Mi"),
							v1.ResourceCPU:    resource.MustParse("4m"),
						},
					},
					RestartPolicy: &restartAlways,
				},
				{
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("6Mi"),
							v1.ResourceCPU:    resource.MustParse("8m"),
						},
					},
				},
			},
			opts:             PodResourcesOptions{SkipPodLevelResources: false},
			expectedRequests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("11Mi"), v1.ResourceCPU: resource.MustParse("12m")},
		},
		{
			name: "pod-level resources, container-level resources, init and sidecar container set with SkipPodLevelResources false",
			podResources: v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceMemory: resource.MustParse("15Mi"),
					v1.ResourceCPU:    resource.MustParse("18m"),
				},
			},
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("3Mi"),
							v1.ResourceCPU:    resource.MustParse("2m"),
						},
					},
				},
			},
			initContainers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("5Mi"),
							v1.ResourceCPU:    resource.MustParse("4m"),
						},
					},
					RestartPolicy: &restartAlways,
				},
				{
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("6Mi"),
							v1.ResourceCPU:    resource.MustParse("8m"),
						},
					},
				},
			},
			opts:             PodResourcesOptions{SkipPodLevelResources: false},
			expectedRequests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("15Mi"), v1.ResourceCPU: resource.MustParse("18m")},
		},
		{
			name: "pod-level resources, hugepage request/limit single page size",
			podResources: v1.ResourceRequirements{
				Limits: v1.ResourceList{
					v1.ResourceHugePagesPrefix + "2Mi": resource.MustParse("2Mi"),
				},
				Requests: v1.ResourceList{
					v1.ResourceMemory:                  resource.MustParse("10Mi"),
					v1.ResourceHugePagesPrefix + "2Mi": resource.MustParse("2Mi"),
				},
			},
			opts:             PodResourcesOptions{SkipPodLevelResources: false},
			expectedRequests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("10Mi"), v1.ResourceHugePagesPrefix + "2Mi": resource.MustParse("2Mi")},
		},
		{
			name: "pod-level resources, hugepage request/limit multiple page sizes",
			podResources: v1.ResourceRequirements{
				Limits: v1.ResourceList{
					v1.ResourceHugePagesPrefix + "2Mi": resource.MustParse("2Mi"),
					v1.ResourceHugePagesPrefix + "1Gi": resource.MustParse("1Gi"),
				},
				Requests: v1.ResourceList{
					v1.ResourceCPU:                     resource.MustParse("1"),
					v1.ResourceHugePagesPrefix + "2Mi": resource.MustParse("2Mi"),
					v1.ResourceHugePagesPrefix + "1Gi": resource.MustParse("1Gi"),
				},
			},
			opts:             PodResourcesOptions{SkipPodLevelResources: false},
			expectedRequests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceHugePagesPrefix + "2Mi": resource.MustParse("2Mi"), v1.ResourceHugePagesPrefix + "1Gi": resource.MustParse("1Gi")},
		},
		{
			name: "pod-level resources, container-level resources, hugepage request/limit single page size",
			podResources: v1.ResourceRequirements{
				Limits: v1.ResourceList{
					v1.ResourceHugePagesPrefix + "2Mi": resource.MustParse("10Mi"),
				},
				Requests: v1.ResourceList{
					v1.ResourceCPU:                     resource.MustParse("1"),
					v1.ResourceHugePagesPrefix + "2Mi": resource.MustParse("10Mi"),
				},
			},
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceHugePagesPrefix + "2Mi": resource.MustParse("6Mi"),
						},
						Requests: v1.ResourceList{
							v1.ResourceHugePagesPrefix + "2Mi": resource.MustParse("6Mi"),
						},
					},
				},
			},
			opts:             PodResourcesOptions{SkipPodLevelResources: false},
			expectedRequests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceHugePagesPrefix + "2Mi": resource.MustParse("10Mi")},
		},
		{
			name: "pod-level resources, container-level resources, hugepage request/limit multiple page sizes",
			podResources: v1.ResourceRequirements{
				Limits: v1.ResourceList{
					v1.ResourceHugePagesPrefix + "2Mi": resource.MustParse("10Mi"),
					v1.ResourceHugePagesPrefix + "1Gi": resource.MustParse("2Gi"),
				},
				Requests: v1.ResourceList{
					v1.ResourceCPU:                     resource.MustParse("1"),
					v1.ResourceHugePagesPrefix + "2Mi": resource.MustParse("10Mi"),
					v1.ResourceHugePagesPrefix + "1Gi": resource.MustParse("2Gi"),
				},
			},
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceHugePagesPrefix + "1Gi": resource.MustParse("2Gi"),
						},
						Requests: v1.ResourceList{
							v1.ResourceCPU:                     resource.MustParse("1"),
							v1.ResourceHugePagesPrefix + "1Gi": resource.MustParse("2Gi"),
						},
					},
				},
			},
			opts:             PodResourcesOptions{SkipPodLevelResources: false},
			expectedRequests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceHugePagesPrefix + "2Mi": resource.MustParse("10Mi"), v1.ResourceHugePagesPrefix + "1Gi": resource.MustParse("2Gi")},
		},
		{
			name: "pod-level resources, container-level resources, hugepage request/limit multiple page sizes between pod-level and container-level",
			podResources: v1.ResourceRequirements{
				Limits: v1.ResourceList{
					v1.ResourceHugePagesPrefix + "2Mi": resource.MustParse("10Mi"),
				},
				Requests: v1.ResourceList{
					v1.ResourceCPU:                     resource.MustParse("1"),
					v1.ResourceHugePagesPrefix + "2Mi": resource.MustParse("10Mi"),
				},
			},
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceHugePagesPrefix + "1Gi": resource.MustParse("1Gi"),
						},
						Requests: v1.ResourceList{
							v1.ResourceMemory:                  resource.MustParse("4Mi"),
							v1.ResourceHugePagesPrefix + "1Gi": resource.MustParse("1Gi"),
						},
					},
				},
			},
			opts:             PodResourcesOptions{SkipPodLevelResources: false},
			expectedRequests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("4Mi"), v1.ResourceHugePagesPrefix + "2Mi": resource.MustParse("10Mi"), v1.ResourceHugePagesPrefix + "1Gi": resource.MustParse("1Gi")},
		},
		{
			name: "status resources include overhead for all pod-level resources",
			opts: PodResourcesOptions{
				UseStatusResources: true,
				InPlacePodLevelResourcesVerticalScalingEnabled: true,
			},
			podResources: v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("1"),
					v1.ResourceMemory: resource.MustParse("100Mi"),
				},
			},
			overhead: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("100m"),
				v1.ResourceMemory: resource.MustParse("10Mi"),
			},
			statusRequests: &v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("1100m"),
					v1.ResourceMemory: resource.MustParse("110Mi"),
				},
			},
			allocated: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("1100m"),
				v1.ResourceMemory: resource.MustParse("110Mi"),
			},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("1100m"),
				v1.ResourceMemory: resource.MustParse("110Mi"),
			},
		},
		{
			name: "status resources include overhead for only one pod-level resource",
			opts: PodResourcesOptions{
				UseStatusResources: true,
				InPlacePodLevelResourcesVerticalScalingEnabled: true,
			},
			podResources: v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("1"),
					v1.ResourceMemory: resource.MustParse("100Mi"),
				},
			},
			overhead: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("100m"),
				v1.ResourceMemory: resource.MustParse("10Mi"),
			},
			statusRequests: &v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceCPU: resource.MustParse("1100m"),
				},
			},
			allocated: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("1100m"),
			},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("1100m"),
				v1.ResourceMemory: resource.MustParse("110Mi"),
			},
		},
		{
			name: "allocated resources include overhead when status requests do not",
			opts: PodResourcesOptions{
				UseStatusResources: true,
				InPlacePodLevelResourcesVerticalScalingEnabled: true,
			},
			podResources: v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("1"),
					v1.ResourceMemory: resource.MustParse("100Mi"),
				},
			},
			overhead: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("100m"),
				v1.ResourceMemory: resource.MustParse("10Mi"),
			},
			statusRequests: &v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("1"),
					v1.ResourceMemory: resource.MustParse("100Mi"),
				},
			},
			allocated: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("1100m"),
				v1.ResourceMemory: resource.MustParse("110Mi"),
			},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("1100m"),
				v1.ResourceMemory: resource.MustParse("110Mi"),
			},
		},
		{
			name: "allocated resources include stale overhead during resize",
			opts: PodResourcesOptions{
				UseStatusResources: true,
				InPlacePodLevelResourcesVerticalScalingEnabled: true,
			},
			podResources: v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("1"),
					v1.ResourceMemory: resource.MustParse("100Mi"),
				},
			},
			overhead: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("100m"),
				v1.ResourceMemory: resource.MustParse("10Mi"),
			},
			statusRequests: &v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("1"),
					v1.ResourceMemory: resource.MustParse("100Mi"),
				},
			},
			allocated: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("1050m"),
				v1.ResourceMemory: resource.MustParse("105Mi"),
			},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("1100m"),
				v1.ResourceMemory: resource.MustParse("110Mi"),
			},
		},
		{
			name: "status requests - spec is highest (2 CPU, 200Mi mem)",
			opts: PodResourcesOptions{
				UseStatusResources: true,
				InPlacePodLevelResourcesVerticalScalingEnabled: true,
			},
			podResources: v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("2"),
					v1.ResourceMemory: resource.MustParse("200Mi"),
				},
			},
			overhead: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("100m"),
				v1.ResourceMemory: resource.MustParse("50Mi"),
			},
			statusRequests: &v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("1100m"),
					v1.ResourceMemory: resource.MustParse("100Mi"),
				},
			},
			allocated: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("1100m"),
				v1.ResourceMemory: resource.MustParse("100Mi"),
			},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("2100m"),
				v1.ResourceMemory: resource.MustParse("250Mi"),
			},
		},
		{
			name: "status requests - allocated is highest",
			opts: PodResourcesOptions{
				UseStatusResources: true,
				InPlacePodLevelResourcesVerticalScalingEnabled: true,
			},
			podResources: v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("1"),
					v1.ResourceMemory: resource.MustParse("100Mi"),
				},
			},
			overhead: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("100m"),
				v1.ResourceMemory: resource.MustParse("50Mi"),
			},
			statusRequests: &v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("2100m"),
					v1.ResourceMemory: resource.MustParse("250Mi"),
				},
			},
			allocated: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("3100m"),
				v1.ResourceMemory: resource.MustParse("350Mi"),
			},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("3100m"),
				v1.ResourceMemory: resource.MustParse("350Mi"),
			},
		},
		{
			name: "status requests - actual status requests is highest",
			opts: PodResourcesOptions{
				UseStatusResources: true,
				InPlacePodLevelResourcesVerticalScalingEnabled: true,
			},
			podResources: v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("1"),
					v1.ResourceMemory: resource.MustParse("100Mi"),
				},
			},
			overhead: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("100m"),
				v1.ResourceMemory: resource.MustParse("50Mi"),
			},
			statusRequests: &v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("4100m"),
					v1.ResourceMemory: resource.MustParse("450Mi"),
				},
			},
			allocated: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("2100m"),
				v1.ResourceMemory: resource.MustParse("250Mi"),
			},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("4100m"),
				v1.ResourceMemory: resource.MustParse("450Mi"),
			},
		},
		{
			name: "status requests - status resources unset",
			opts: PodResourcesOptions{
				UseStatusResources: true,
				InPlacePodLevelResourcesVerticalScalingEnabled: true,
			},
			podResources: v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("2"),
					v1.ResourceMemory: resource.MustParse("200Mi"),
				},
			},
			overhead: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("100m"),
				v1.ResourceMemory: resource.MustParse("50Mi"),
			},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("2100m"),
				v1.ResourceMemory: resource.MustParse("250Mi"),
			},
		},
		{
			name: "status requests - status.resources nil, status.allocatedResources set",
			opts: PodResourcesOptions{
				UseStatusResources: true,
				InPlacePodLevelResourcesVerticalScalingEnabled: true,
			},
			podResources: v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("2"),
					v1.ResourceMemory: resource.MustParse("200Mi"),
				},
			},
			overhead: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("100m"),
				v1.ResourceMemory: resource.MustParse("50Mi"),
			},
			allocated: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("3100m"),
				v1.ResourceMemory: resource.MustParse("350Mi"),
			},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("3100m"),
				v1.ResourceMemory: resource.MustParse("350Mi"),
			},
		},
		{
			name: "status requests - infeasible resize",
			opts: PodResourcesOptions{
				UseStatusResources: true,
				InPlacePodLevelResourcesVerticalScalingEnabled: true,
			},
			podResources: v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("10"),
					v1.ResourceMemory: resource.MustParse("1000Mi"),
				},
			},
			overhead: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("100m"),
				v1.ResourceMemory: resource.MustParse("50Mi"),
			},
			statusRequests: &v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("2100m"),
					v1.ResourceMemory: resource.MustParse("250Mi"),
				},
			},
			allocated: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("2100m"),
				v1.ResourceMemory: resource.MustParse("250Mi"),
			},
			conditions: []v1.PodCondition{
				{
					Type:   v1.PodResizePending,
					Status: v1.ConditionTrue,
					Reason: v1.PodReasonInfeasible,
				},
			},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("2100m"),
				v1.ResourceMemory: resource.MustParse("250Mi"),
			},
		},
		{
			name: "status requests with overhead when pod-level spec is unset",
			opts: PodResourcesOptions{
				UseStatusResources: true,
				InPlacePodLevelResourcesVerticalScalingEnabled: true,
			},
			podResources: v1.ResourceRequirements{},
			overhead: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("100m"),
				v1.ResourceMemory: resource.MustParse("10Mi"),
			},
			containers: []v1.Container{
				{
					Name: "c1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("1"),
							v1.ResourceMemory: resource.MustParse("100Mi"),
						},
					},
				},
			},
			statusRequests: &v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("1100m"),
					v1.ResourceMemory: resource.MustParse("110Mi"),
				},
			},
			allocated: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("2100m"),
				v1.ResourceMemory: resource.MustParse("210Mi"),
			},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("2100m"),
				v1.ResourceMemory: resource.MustParse("210Mi"),
			},
		},
		{
			name: "status requests with overhead excluded",
			opts: PodResourcesOptions{
				UseStatusResources: true,
				InPlacePodLevelResourcesVerticalScalingEnabled: true,
				ExcludeOverhead: true,
			},
			podResources: v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceCPU: resource.MustParse("1"),
				},
			},
			overhead: v1.ResourceList{
				v1.ResourceCPU:              resource.MustParse("100m"),
				v1.ResourceMemory:           resource.MustParse("50Mi"),
				v1.ResourceEphemeralStorage: resource.MustParse("1Gi"),
			},
			containers: []v1.Container{
				{
					Name: "c1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("200Mi"),
						},
					},
				},
			},
			statusRequests: &v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceCPU: resource.MustParse("2100m"),
				},
			},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("2"),
				v1.ResourceMemory: resource.MustParse("200Mi"),
			},
		},
		{
			name: "status requests with non-pod-level overhead resource",
			opts: PodResourcesOptions{
				UseStatusResources: true,
				InPlacePodLevelResourcesVerticalScalingEnabled: true,
			},
			podResources: v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("1"),
					v1.ResourceMemory: resource.MustParse("1Gi"),
				},
			},
			overhead: v1.ResourceList{
				v1.ResourceCPU:              resource.MustParse("100m"),
				v1.ResourceMemory:           resource.MustParse("64Mi"),
				v1.ResourceEphemeralStorage: resource.MustParse("512Mi"),
			},
			containers: []v1.Container{
				{
					Name: "c1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceEphemeralStorage: resource.MustParse("1Gi"),
						},
					},
				},
			},
			statusRequests: &v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceCPU:              resource.MustParse("1100m"),
					v1.ResourceMemory:           resource.MustParse("1088Mi"),
					v1.ResourceEphemeralStorage: resource.MustParse("1536Mi"),
				},
			},
			allocated: v1.ResourceList{
				v1.ResourceCPU:              resource.MustParse("1100m"),
				v1.ResourceMemory:           resource.MustParse("1088Mi"),
				v1.ResourceEphemeralStorage: resource.MustParse("1536Mi"),
			},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU:              resource.MustParse("1100m"),
				v1.ResourceMemory:           resource.MustParse("1088Mi"),
				v1.ResourceEphemeralStorage: resource.MustParse("1536Mi"),
			},
		},
		{
			name: "status requests with overhead when pod-level spec is unset and actuated exceeds allocated",
			opts: PodResourcesOptions{
				UseStatusResources: true,
				InPlacePodLevelResourcesVerticalScalingEnabled: true,
			},
			podResources: v1.ResourceRequirements{},
			overhead: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("100m"),
				v1.ResourceMemory: resource.MustParse("10Mi"),
			},
			containers: []v1.Container{
				{
					Name: "c1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("1"),
							v1.ResourceMemory: resource.MustParse("100Mi"),
						},
					},
				},
			},
			statusRequests: &v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("2100m"),
					v1.ResourceMemory: resource.MustParse("210Mi"),
				},
			},
			allocated: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("1100m"),
				v1.ResourceMemory: resource.MustParse("110Mi"),
			},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("2100m"),
				v1.ResourceMemory: resource.MustParse("210Mi"),
			},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			pod := getPodLevelResourcesPod(tc.podResources, tc.overhead, tc.containers, tc.initContainers)
			if tc.statusRequests != nil {
				pod.Status.Resources = tc.statusRequests
			}
			if tc.allocated != nil {
				pod.Status.AllocatedResources = tc.allocated
			}
			if len(tc.conditions) > 0 {
				pod.Status.Conditions = tc.conditions
			}
			podReqs := PodRequests(pod, tc.opts)
			if !equality.Semantic.DeepEqual(podReqs, tc.expectedRequests) {
				t.Errorf("got=%v, want=%v, diff=%s", podReqs, tc.expectedRequests, diff.Diff(podReqs, tc.expectedRequests))
			}
		})
	}
}

func TestPodLevelResourceLimits(t *testing.T) {
	restartAlways := v1.ContainerRestartPolicyAlways
	testCases := []struct {
		name            string
		opts            PodResourcesOptions
		podResources    v1.ResourceRequirements
		overhead        v1.ResourceList
		initContainers  []v1.Container
		containers      []v1.Container
		statusResources *v1.ResourceRequirements
		allocated       v1.ResourceList
		conditions      []v1.PodCondition
		expectedLimits  v1.ResourceList
	}{
		{
			name:           "nil",
			expectedLimits: v1.ResourceList{},
		},
		{
			name:           "pod level memory resource limit with SkipPodLevelResources true",
			podResources:   v1.ResourceRequirements{Limits: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Mi")}},
			opts:           PodResourcesOptions{SkipPodLevelResources: true},
			expectedLimits: v1.ResourceList{},
		},
		{
			name:           "pod level memory resource limit with SkipPodLevelResources false",
			podResources:   v1.ResourceRequirements{Limits: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Mi")}},
			opts:           PodResourcesOptions{SkipPodLevelResources: false},
			expectedLimits: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Mi")},
		},
		{
			name:         "pod level memory and container level cpu resource limits with SkipPodLevelResources false",
			podResources: v1.ResourceRequirements{Limits: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Mi")}},
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{Limits: v1.ResourceList{v1.ResourceCPU: resource.MustParse("2m")}},
				},
			},
			opts:           PodResourcesOptions{SkipPodLevelResources: false},
			expectedLimits: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Mi"), v1.ResourceCPU: resource.MustParse("2m")},
		},
		{
			name:         "pod level unsupported resource limits set at both pod-level and container-level with SkipPodLevelResources false",
			podResources: v1.ResourceRequirements{Limits: v1.ResourceList{v1.ResourceStorage: resource.MustParse("2Mi")}},
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{Limits: v1.ResourceList{v1.ResourceStorage: resource.MustParse("3Mi")}},
				},
			},
			opts:           PodResourcesOptions{SkipPodLevelResources: false},
			expectedLimits: v1.ResourceList{v1.ResourceStorage: resource.MustParse("3Mi")},
		},
		{
			name:         "pod level unsupported resource limits set at pod-level with SkipPodLevelResources false",
			podResources: v1.ResourceRequirements{Limits: v1.ResourceList{v1.ResourceStorage: resource.MustParse("2Mi")}},
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{Limits: v1.ResourceList{v1.ResourceMemory: resource.MustParse("3Mi")}},
				},
			},
			opts:           PodResourcesOptions{SkipPodLevelResources: false},
			expectedLimits: v1.ResourceList{v1.ResourceMemory: resource.MustParse("3Mi")},
		},
		{
			name: "only container level resource limits set with SkipPodLevelResources false",
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("3Mi"),
							v1.ResourceCPU:    resource.MustParse("2m"),
						},
					},
				},
			},
			opts:           PodResourcesOptions{SkipPodLevelResources: false},
			expectedLimits: v1.ResourceList{v1.ResourceMemory: resource.MustParse("3Mi"), v1.ResourceCPU: resource.MustParse("2m")},
		},
		{
			name: "both container-level and pod-level resource limits set with SkipPodLevelResources false",
			podResources: v1.ResourceRequirements{
				Limits: v1.ResourceList{
					v1.ResourceMemory: resource.MustParse("6Mi"),
					v1.ResourceCPU:    resource.MustParse("8m"),
				},
			},
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("3Mi"),
							v1.ResourceCPU:    resource.MustParse("2m"),
						},
					},
				},
			},
			opts:           PodResourcesOptions{SkipPodLevelResources: false},
			expectedLimits: v1.ResourceList{v1.ResourceMemory: resource.MustParse("6Mi"), v1.ResourceCPU: resource.MustParse("8m")},
		},
		{
			name: "container-level resource limits and init container set with SkipPodLevelResources false",
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("3Mi"),
							v1.ResourceCPU:    resource.MustParse("2m"),
						},
					},
				},
			},
			initContainers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("5Mi"),
							v1.ResourceCPU:    resource.MustParse("4m"),
						},
					},
				},
			},
			opts:           PodResourcesOptions{SkipPodLevelResources: false},
			expectedLimits: v1.ResourceList{v1.ResourceMemory: resource.MustParse("5Mi"), v1.ResourceCPU: resource.MustParse("4m")},
		},
		{
			name: "container-level resource limits and init container set with SkipPodLevelResources true",
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("3Mi"),
							v1.ResourceCPU:    resource.MustParse("2m"),
						},
					},
				},
			},
			initContainers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("5Mi"),
							v1.ResourceCPU:    resource.MustParse("4m"),
						},
					},
				},
			},
			opts:           PodResourcesOptions{SkipPodLevelResources: true},
			expectedLimits: v1.ResourceList{v1.ResourceMemory: resource.MustParse("5Mi"), v1.ResourceCPU: resource.MustParse("4m")},
		},
		{
			name: "container-level resource limits and sidecar container set with SkipPodLevelResources false",
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("3Mi"),
							v1.ResourceCPU:    resource.MustParse("2m"),
						},
					},
				},
			},
			initContainers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("5Mi"),
							v1.ResourceCPU:    resource.MustParse("4m"),
						},
					},
					RestartPolicy: &restartAlways,
				},
			},
			opts:           PodResourcesOptions{SkipPodLevelResources: false},
			expectedLimits: v1.ResourceList{v1.ResourceMemory: resource.MustParse("8Mi"), v1.ResourceCPU: resource.MustParse("6m")},
		},
		{
			name: "container-level resource limits, init and sidecar container set with SkipPodLevelResources false",
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("3Mi"),
							v1.ResourceCPU:    resource.MustParse("2m"),
						},
					},
				},
			},
			initContainers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("5Mi"),
							v1.ResourceCPU:    resource.MustParse("4m"),
						},
					},
					RestartPolicy: &restartAlways,
				},
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("6Mi"),
							v1.ResourceCPU:    resource.MustParse("8m"),
						},
					},
				},
			},
			opts:           PodResourcesOptions{SkipPodLevelResources: false},
			expectedLimits: v1.ResourceList{v1.ResourceMemory: resource.MustParse("11Mi"), v1.ResourceCPU: resource.MustParse("12m")},
		},
		{
			name: "pod-level resource limits, container-level limits, init and sidecar container set with SkipPodLevelResources false",
			podResources: v1.ResourceRequirements{
				Limits: v1.ResourceList{
					v1.ResourceMemory: resource.MustParse("15Mi"),
					v1.ResourceCPU:    resource.MustParse("18m"),
				},
			},
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("3Mi"),
							v1.ResourceCPU:    resource.MustParse("2m"),
						},
					},
				},
			},
			initContainers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("5Mi"),
							v1.ResourceCPU:    resource.MustParse("4m"),
						},
					},
					RestartPolicy: &restartAlways,
				},
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("6Mi"),
							v1.ResourceCPU:    resource.MustParse("8m"),
						},
					},
				},
			},
			opts:           PodResourcesOptions{SkipPodLevelResources: false},
			expectedLimits: v1.ResourceList{v1.ResourceMemory: resource.MustParse("15Mi"), v1.ResourceCPU: resource.MustParse("18m")},
		},
		{
			name: "pod-level resource limits, hugepage limit single page size",
			podResources: v1.ResourceRequirements{
				Limits: v1.ResourceList{
					v1.ResourceMemory:                  resource.MustParse("10Mi"),
					v1.ResourceHugePagesPrefix + "2Mi": resource.MustParse("2Mi"),
				},
			},
			opts:           PodResourcesOptions{SkipPodLevelResources: false},
			expectedLimits: v1.ResourceList{v1.ResourceMemory: resource.MustParse("10Mi"), v1.ResourceHugePagesPrefix + "2Mi": resource.MustParse("2Mi")},
		},
		{
			name: "pod-level resource limits, hugepage limit multiple page sizes",
			podResources: v1.ResourceRequirements{
				Limits: v1.ResourceList{
					v1.ResourceCPU:                     resource.MustParse("1"),
					v1.ResourceHugePagesPrefix + "2Mi": resource.MustParse("2Mi"),
					v1.ResourceHugePagesPrefix + "1Gi": resource.MustParse("1Gi"),
				},
			},
			opts:           PodResourcesOptions{SkipPodLevelResources: false},
			expectedLimits: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceHugePagesPrefix + "2Mi": resource.MustParse("2Mi"), v1.ResourceHugePagesPrefix + "1Gi": resource.MustParse("1Gi")},
		},
		{
			name: "pod-level resource limits, container-level limits, hugepage limit single page size",
			podResources: v1.ResourceRequirements{
				Limits: v1.ResourceList{
					v1.ResourceCPU:                     resource.MustParse("1"),
					v1.ResourceHugePagesPrefix + "2Mi": resource.MustParse("10Mi"),
				},
			},
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceHugePagesPrefix + "2Mi": resource.MustParse("6Mi"),
						},
					},
				},
			},
			opts:           PodResourcesOptions{SkipPodLevelResources: false},
			expectedLimits: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceHugePagesPrefix + "2Mi": resource.MustParse("10Mi")},
		},
		{
			name: "pod-level resource limits, container-level limits, hugepage limit multiple page sizes",
			podResources: v1.ResourceRequirements{
				Limits: v1.ResourceList{
					v1.ResourceCPU:                     resource.MustParse("1"),
					v1.ResourceHugePagesPrefix + "2Mi": resource.MustParse("10Mi"),
					v1.ResourceHugePagesPrefix + "1Gi": resource.MustParse("2Gi"),
				},
			},
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceCPU:                     resource.MustParse("1"),
							v1.ResourceHugePagesPrefix + "1Gi": resource.MustParse("2Gi"),
						},
					},
				},
			},
			opts:           PodResourcesOptions{SkipPodLevelResources: false},
			expectedLimits: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceHugePagesPrefix + "2Mi": resource.MustParse("10Mi"), v1.ResourceHugePagesPrefix + "1Gi": resource.MustParse("2Gi")},
		},
		{
			name: "pod-level resource limits, container-level limits, hugepage limit multiple page sizes between pod-level and container-level",
			podResources: v1.ResourceRequirements{
				Limits: v1.ResourceList{
					v1.ResourceCPU:                     resource.MustParse("1"),
					v1.ResourceHugePagesPrefix + "2Mi": resource.MustParse("10Mi"),
				},
			},
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceMemory:                  resource.MustParse("4Mi"),
							v1.ResourceHugePagesPrefix + "1Gi": resource.MustParse("1Gi"),
						},
					},
				},
			},
			opts:           PodResourcesOptions{SkipPodLevelResources: false},
			expectedLimits: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("4Mi"), v1.ResourceHugePagesPrefix + "2Mi": resource.MustParse("10Mi"), v1.ResourceHugePagesPrefix + "1Gi": resource.MustParse("1Gi")},
		},
		{
			name: "status limits include overhead for all pod-level resources",
			opts: PodResourcesOptions{
				UseStatusResources: true,
				InPlacePodLevelResourcesVerticalScalingEnabled: true,
			},
			podResources: v1.ResourceRequirements{
				Limits: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("1"),
					v1.ResourceMemory: resource.MustParse("100Mi"),
				},
			},
			overhead: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("100m"),
				v1.ResourceMemory: resource.MustParse("10Mi"),
			},
			statusResources: &v1.ResourceRequirements{
				Limits: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("1100m"),
					v1.ResourceMemory: resource.MustParse("110Mi"),
				},
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("1100m"),
				v1.ResourceMemory: resource.MustParse("110Mi"),
			},
		},
		{
			name: "status limits include overhead for only one pod-level resource",
			opts: PodResourcesOptions{
				UseStatusResources: true,
				InPlacePodLevelResourcesVerticalScalingEnabled: true,
			},
			podResources: v1.ResourceRequirements{
				Limits: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("1"),
					v1.ResourceMemory: resource.MustParse("100Mi"),
				},
			},
			overhead: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("100m"),
				v1.ResourceMemory: resource.MustParse("10Mi"),
			},
			statusResources: &v1.ResourceRequirements{
				Limits: v1.ResourceList{
					v1.ResourceCPU: resource.MustParse("1100m"),
				},
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("1100m"),
				v1.ResourceMemory: resource.MustParse("110Mi"),
			},
		},
		{
			name: "status limits - spec is highest (2 CPU, 200Mi mem)",
			opts: PodResourcesOptions{
				UseStatusResources: true,
				InPlacePodLevelResourcesVerticalScalingEnabled: true,
			},
			podResources: v1.ResourceRequirements{
				Limits: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("2"),
					v1.ResourceMemory: resource.MustParse("200Mi"),
				},
			},
			overhead: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("100m"),
				v1.ResourceMemory: resource.MustParse("50Mi"),
			},
			statusResources: &v1.ResourceRequirements{
				Limits: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("1100m"),
					v1.ResourceMemory: resource.MustParse("100Mi"),
				},
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("2100m"),
				v1.ResourceMemory: resource.MustParse("250Mi"),
			},
		},
		{
			name: "status limits - actual status limits is highest",
			opts: PodResourcesOptions{
				UseStatusResources: true,
				InPlacePodLevelResourcesVerticalScalingEnabled: true,
			},
			podResources: v1.ResourceRequirements{
				Limits: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("1"),
					v1.ResourceMemory: resource.MustParse("100Mi"),
				},
			},
			overhead: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("100m"),
				v1.ResourceMemory: resource.MustParse("50Mi"),
			},
			statusResources: &v1.ResourceRequirements{
				Limits: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("3100m"),
					v1.ResourceMemory: resource.MustParse("350Mi"),
				},
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("3100m"),
				v1.ResourceMemory: resource.MustParse("350Mi"),
			},
		},
		{
			name: "status limits - status resources unset",
			opts: PodResourcesOptions{
				UseStatusResources: true,
				InPlacePodLevelResourcesVerticalScalingEnabled: true,
			},
			podResources: v1.ResourceRequirements{
				Limits: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("2"),
					v1.ResourceMemory: resource.MustParse("200Mi"),
				},
			},
			overhead: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("100m"),
				v1.ResourceMemory: resource.MustParse("50Mi"),
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("2100m"),
				v1.ResourceMemory: resource.MustParse("250Mi"),
			},
		},
		{
			name: "status limits - allocated is highest (ignored by limits)",
			opts: PodResourcesOptions{
				UseStatusResources: true,
				InPlacePodLevelResourcesVerticalScalingEnabled: true,
			},
			podResources: v1.ResourceRequirements{
				Limits: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("1"),
					v1.ResourceMemory: resource.MustParse("100Mi"),
				},
			},
			overhead: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("100m"),
				v1.ResourceMemory: resource.MustParse("50Mi"),
			},
			statusResources: &v1.ResourceRequirements{
				Limits: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("2100m"),
					v1.ResourceMemory: resource.MustParse("200Mi"),
				},
			},
			allocated: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("5100m"),
				v1.ResourceMemory: resource.MustParse("500Mi"),
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("2100m"),
				v1.ResourceMemory: resource.MustParse("200Mi"),
			},
		},
		{
			name: "status limits - status.resources nil, status.allocatedResources set",
			opts: PodResourcesOptions{
				UseStatusResources: true,
				InPlacePodLevelResourcesVerticalScalingEnabled: true,
			},
			podResources: v1.ResourceRequirements{
				Limits: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("4"),
					v1.ResourceMemory: resource.MustParse("400Mi"),
				},
			},
			overhead: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("100m"),
				v1.ResourceMemory: resource.MustParse("50Mi"),
			},
			allocated: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("3100m"),
				v1.ResourceMemory: resource.MustParse("350Mi"),
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("4100m"),
				v1.ResourceMemory: resource.MustParse("450Mi"),
			},
		},
		{
			name: "status limits - infeasible resize",
			opts: PodResourcesOptions{
				UseStatusResources: true,
				InPlacePodLevelResourcesVerticalScalingEnabled: true,
			},
			podResources: v1.ResourceRequirements{
				Limits: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("10"),
					v1.ResourceMemory: resource.MustParse("1000Mi"),
				},
			},
			overhead: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("100m"),
				v1.ResourceMemory: resource.MustParse("50Mi"),
			},
			statusResources: &v1.ResourceRequirements{
				Limits: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("4100m"),
					v1.ResourceMemory: resource.MustParse("450Mi"),
				},
			},
			conditions: []v1.PodCondition{
				{
					Type:   v1.PodResizePending,
					Status: v1.ConditionTrue,
					Reason: v1.PodReasonInfeasible,
				},
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("4100m"),
				v1.ResourceMemory: resource.MustParse("450Mi"),
			},
		},
		{
			name: "status limits with overhead when pod-level spec is unset",
			opts: PodResourcesOptions{
				UseStatusResources: true,
				InPlacePodLevelResourcesVerticalScalingEnabled: true,
			},
			podResources: v1.ResourceRequirements{},
			overhead: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("100m"),
				v1.ResourceMemory: resource.MustParse("10Mi"),
			},
			containers: []v1.Container{
				{
					Name: "c1",
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("1"),
							v1.ResourceMemory: resource.MustParse("100Mi"),
						},
					},
				},
			},
			statusResources: &v1.ResourceRequirements{
				Limits: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("1100m"),
					v1.ResourceMemory: resource.MustParse("110Mi"),
				},
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("1100m"),
				v1.ResourceMemory: resource.MustParse("110Mi"),
			},
		},
		{
			name: "status limits with overhead excluded",
			opts: PodResourcesOptions{
				UseStatusResources: true,
				InPlacePodLevelResourcesVerticalScalingEnabled: true,
				ExcludeOverhead: true,
			},
			podResources: v1.ResourceRequirements{
				Limits: v1.ResourceList{
					v1.ResourceCPU: resource.MustParse("1"),
				},
			},
			overhead: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("100m"),
				v1.ResourceMemory: resource.MustParse("50Mi"),
			},
			containers: []v1.Container{
				{
					Name: "c1",
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("200Mi"),
						},
					},
				},
			},
			statusResources: &v1.ResourceRequirements{
				Limits: v1.ResourceList{
					v1.ResourceCPU: resource.MustParse("2100m"),
				},
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("2"),
				v1.ResourceMemory: resource.MustParse("200Mi"),
			},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			pod := getPodLevelResourcesPod(tc.podResources, tc.overhead, tc.containers, tc.initContainers)
			if tc.statusResources != nil {
				pod.Status.Resources = tc.statusResources
			}
			if tc.allocated != nil {
				pod.Status.AllocatedResources = tc.allocated
			}
			if len(tc.conditions) > 0 {
				pod.Status.Conditions = tc.conditions
			}
			podLimits := PodLimits(pod, tc.opts)
			if !equality.Semantic.DeepEqual(podLimits, tc.expectedLimits) {
				t.Errorf("got=%v, want=%v, diff=%s", podLimits, tc.expectedLimits, diff.Diff(podLimits, tc.expectedLimits))
			}
		})
	}
}

func TestIsSupportedPodLevelResource(t *testing.T) {
	testCases := []struct {
		name     string
		resource v1.ResourceName
		expected bool
	}{
		{
			name:     v1.ResourceCPU.String(),
			resource: v1.ResourceCPU,
			expected: true,
		},
		{
			name:     v1.ResourceMemory.String(),
			resource: v1.ResourceMemory,
			expected: true,
		},
		{
			name:     v1.ResourceEphemeralStorage.String(),
			resource: v1.ResourceEphemeralStorage,
			expected: false,
		},
		{
			name:     v1.ResourceHugePagesPrefix + "2Mi",
			resource: v1.ResourceHugePagesPrefix + "2Mi",
			expected: true,
		},
		{
			name:     v1.ResourceHugePagesPrefix + "1Gi",
			resource: v1.ResourceHugePagesPrefix + "1Gi",
			expected: true,
		},
		{
			// pids is limit-only and deliberately not a supported pod-level
			// resource, so it never feeds pod-level accounting.
			name:     v1.ResourcePID.String(),
			resource: v1.ResourcePID,
			expected: false,
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			if got := IsSupportedPodLevelResource(tc.resource); got != tc.expected {
				t.Errorf("Supported pod level resource %s: got=%t, want=%t", tc.resource.String(), got, tc.expected)
			}
		})
	}
}

func TestIsLimitOnlyResource(t *testing.T) {
	testCases := []struct {
		resource v1.ResourceName
		expected bool
	}{
		{resource: v1.ResourcePID, expected: true},
		{resource: v1.ResourceCPU, expected: false},
		{resource: v1.ResourceMemory, expected: false},
		{resource: v1.ResourceEphemeralStorage, expected: false},
		{resource: v1.ResourceHugePagesPrefix + "2Mi", expected: false},
	}
	for _, tc := range testCases {
		t.Run(tc.resource.String(), func(t *testing.T) {
			if got := IsLimitOnlyResource(tc.resource); got != tc.expected {
				t.Errorf("IsLimitOnlyResource(%s): got=%t, want=%t", tc.resource, got, tc.expected)
			}
			if tc.expected && IsSupportedPodLevelResource(tc.resource) {
				t.Errorf("limit-only resource %s must not be a supported pod-level resource", tc.resource)
			}
		})
	}
}

var hugePageResource1Gi = v1.ResourceName(v1.ResourceHugePagesPrefix + "1Gi")

func TestPodRequestsAndLimitsWithDRA(t *testing.T) {
	testCases := []struct {
		description      string
		pod              *v1.Pod
		options          PodResourcesOptions
		expectedRequests v1.ResourceList
		expectedLimits   v1.ResourceList
	}{
		{
			description: "No claims",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Limits: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: resource.MustParse("1Gi"),
								},
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: resource.MustParse("1Gi"),
								},
							},
						},
					},
				},
			},
			options: PodResourcesOptions{UseExtraNodeAllocatableResources: true},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("100m"),
				v1.ResourceMemory: resource.MustParse("1Gi"),
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("100m"),
				v1.ResourceMemory: resource.MustParse("1Gi"),
			},
		},
		{
			description: "Single claim on one container",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Limits: v1.ResourceList{
									v1.ResourceCPU:      resource.MustParse("100m"),
									v1.ResourceMemory:   resource.MustParse("1Gi"),
									hugePageResource1Gi: resource.MustParse("2"),
								},
								Requests: v1.ResourceList{
									v1.ResourceCPU:      resource.MustParse("100m"),
									v1.ResourceMemory:   resource.MustParse("1Gi"),
									hugePageResource1Gi: resource.MustParse("2"),
								},
								Claims: []v1.ResourceClaim{
									{Name: "claim-1"},
								},
							},
						},
					},
					ResourceClaims: []v1.PodResourceClaim{
						{
							Name:              "claim-1",
							ResourceClaimName: ptr.To("node-allocatable-claim-1"),
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("50m"), hugePageResource1Gi: resource.MustParse("1")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("50m"), hugePageResource1Gi: resource.MustParse("1")},
						},
						{
							ContainerName: "c1",
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("50m"), hugePageResource1Gi: resource.MustParse("1")},
						},
					},
				},
			},
			options: PodResourcesOptions{UseExtraNodeAllocatableResources: true},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU:      resource.MustParse("150m"), // 100m + 50m
				v1.ResourceMemory:   resource.MustParse("1Gi"),
				hugePageResource1Gi: resource.MustParse("3"), // 2 + 1
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceCPU:      resource.MustParse("150m"),
				v1.ResourceMemory:   resource.MustParse("1Gi"),
				hugePageResource1Gi: resource.MustParse("3"),
			},
		},
		{
			description: "Multiple claims on one container",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: resource.MustParse("1Gi"),
								},
								Claims: []v1.ResourceClaim{
									{Name: "claim-1"},
									{Name: "claim-2"},
								},
							},
						},
					},
					ResourceClaims: []v1.PodResourceClaim{
						{
							Name:              "claim-1",
							ResourceClaimName: ptr.To("node-allocatable-claim-1"),
						},
						{
							Name:              "claim-2",
							ResourceClaimName: ptr.To("node-allocatable-claim-2"),
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("75m"), v1.ResourceMemory: resource.MustParse("512Mi")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("75m"), v1.ResourceMemory: resource.MustParse("512Mi")},
						},
						{
							ContainerName: "c1",
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("75m"), v1.ResourceMemory: resource.MustParse("512Mi")},
						},
					},
				},
			},
			options: PodResourcesOptions{UseExtraNodeAllocatableResources: true},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("175m"),  // 100m + 50m + 25m
				v1.ResourceMemory: resource.MustParse("1.5Gi"), // 1Gi + 512Mi
			},
		},
		{
			description: "Same claim referenced in multiple containers",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("100m")},
								Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("100m")},
								Claims: []v1.ResourceClaim{
									{Name: "claim-1"},
								},
							},
						},
						{
							Name: "c2",
							Resources: v1.ResourceRequirements{
								Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("200m")},
								Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("200m")},
								Claims: []v1.ResourceClaim{
									{Name: "claim-1"},
								},
							},
						},
					},
					ResourceClaims: []v1.PodResourceClaim{
						{
							Name:              "claim-1",
							ResourceClaimName: ptr.To("node-allocatable-claim-1"),
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("50m")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("50m")},
						},
						{
							ContainerName: "c1",
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("50m")},
						},
						{
							ContainerName: "c2",
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("50m")},
						},
					},
				},
			},
			options: PodResourcesOptions{UseExtraNodeAllocatableResources: true},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("350m"), // 100m + 200m + 50m (claim counted once)
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("350m"), // 100m + 200m + 50m
			},
		},
		{
			description: "Different claims on multiple containers",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:      resource.MustParse("100m"),
									hugePageResource1Gi: resource.MustParse("1"),
								},
								Claims: []v1.ResourceClaim{
									{Name: "claim-1"},
								},
							},
						},
						{
							Name: "c2",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:      resource.MustParse("200m"),
									v1.ResourceMemory:   resource.MustParse("1Gi"),
									hugePageResource1Gi: resource.MustParse("2"),
								},
								Claims: []v1.ResourceClaim{
									{Name: "claim-2"},
								},
							},
						},
					},
					ResourceClaims: []v1.PodResourceClaim{
						{
							Name:              "claim-1",
							ResourceClaimName: ptr.To("node-allocatable-claim-1"),
						},
						{
							Name:              "claim-2",
							ResourceClaimName: ptr.To("node-allocatable-claim-2"),
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("75m"), v1.ResourceMemory: resource.MustParse("512Mi"), hugePageResource1Gi: resource.MustParse("3")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("75m"), v1.ResourceMemory: resource.MustParse("512Mi"), hugePageResource1Gi: resource.MustParse("3")},
						},
						{
							ContainerName: "c1",
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("50m"), hugePageResource1Gi: resource.MustParse("1")},
						},
						{
							ContainerName: "c2",
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("25m"), v1.ResourceMemory: resource.MustParse("512Mi"), hugePageResource1Gi: resource.MustParse("2")},
						},
					},
				},
			},
			options: PodResourcesOptions{UseExtraNodeAllocatableResources: true},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU:      resource.MustParse("375m"),  // 100m + 200m + 50m + 25m
				v1.ResourceMemory:   resource.MustParse("1.5Gi"), // 1Gi + 1Gi + 1Gi + 512Mi
				hugePageResource1Gi: resource.MustParse("6"),     // 1 + 2 + 1 + 2
			},
		},
		{
			description: "Claim on init container",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					InitContainers: []v1.Container{
						{
							Name: "ic1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("100m")},
								Claims: []v1.ResourceClaim{
									{Name: "claim-1"},
								},
							},
						},
					},
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("50m")},
							},
						},
					},
					ResourceClaims: []v1.PodResourceClaim{
						{
							Name:              "claim-1",
							ResourceClaimName: ptr.To("node-allocatable-claim"),
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("25m")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("25m")},
						},
						{
							ContainerName: "ic1",
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("25m")},
						},
					},
				},
			},
			options: PodResourcesOptions{UseExtraNodeAllocatableResources: true},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("125m"), // max(100m, 50m) + 25m
			},
		},
		{
			description: "UseExtraNodeAllocatableResources flag disabled",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Limits: v1.ResourceList{
									v1.ResourceCPU: resource.MustParse("100m"),
								},
								Requests: v1.ResourceList{
									v1.ResourceCPU: resource.MustParse("100m"),
								},
								Claims: []v1.ResourceClaim{
									{Name: "claim-1"},
								},
							},
						},
					},
					ResourceClaims: []v1.PodResourceClaim{
						{
							Name:              "claim-1",
							ResourceClaimName: ptr.To("node-allocatable-claim"),
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("50m")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("50m")},
						},
						{
							ContainerName: "c1",
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("50m")},
						},
					},
				},
			},
			options: PodResourcesOptions{UseExtraNodeAllocatableResources: false},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("100m"),
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("100m"),
			},
		},
		{
			description: "Pod Level Resources overrides the claim request/limit",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("2"),
						},
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("2"),
						},
					},
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Limits: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("1"),
									v1.ResourceMemory: resource.MustParse("1Gi"),
								},
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("1"),
									v1.ResourceMemory: resource.MustParse("1Gi"),
								},
							},
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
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
				},
			},
			options: PodResourcesOptions{UseExtraNodeAllocatableResources: true, SkipPodLevelResources: false},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("2"),   // Pod level resource should not be overridden by claim request (3)
				v1.ResourceMemory: resource.MustParse("1Gi"), // Container level resource should be included
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("2"),
				v1.ResourceMemory: resource.MustParse("1Gi"),
			},
		},
		{
			description: "Pod with DRA claim specifying Overhead mapping",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Limits: v1.ResourceList{
									v1.ResourceMemory: resource.MustParse("1Gi"),
								},
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: resource.MustParse("1Gi"),
								},
							},
						},
						{
							Name: "c2",
							Resources: v1.ResourceRequirements{
								Limits: v1.ResourceList{
									v1.ResourceMemory: resource.MustParse("1Gi"),
								},
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: resource.MustParse("1Gi"),
								},
							},
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("2024Mi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("2024Mi")},
						},
						{
							ContainerName: "c1",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1524Mi")},
						},
						{
							ContainerName: "c2",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1524Mi")},
						},
					},
				},
			},
			options: PodResourcesOptions{UseExtraNodeAllocatableResources: true},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("200m"),
				v1.ResourceMemory: resource.MustParse("4072Mi"), // 1Gi (c1) + 1Gi (c2) + 1Gi (flat pod overhead) + 2 * 500Mi (container overhead) = 4072Mi
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceMemory: resource.MustParse("4072Mi"), // 1Gi (c1) + 1Gi (c2) + 1Gi (flat pod overhead) + 2 * 500Mi (container overhead) = 4072Mi
			},
		},
		{
			description: "Pod with DRA claim specifying both Mapping and Overhead mapping",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Limits: v1.ResourceList{
									v1.ResourceMemory: resource.MustParse("1Gi"),
								},
								Requests: v1.ResourceList{
									v1.ResourceMemory: resource.MustParse("1Gi"),
								},
								Claims: []v1.ResourceClaim{
									{Name: "claim-1"},
								},
							},
						},
						{
							Name: "c2",
							Resources: v1.ResourceRequirements{
								Limits: v1.ResourceList{
									v1.ResourceMemory: resource.MustParse("1Gi"),
								},
								Requests: v1.ResourceList{
									v1.ResourceMemory: resource.MustParse("1Gi"),
								},
								Claims: []v1.ResourceClaim{
									{Name: "claim-1"},
								},
							},
						},
					},
					ResourceClaims: []v1.PodResourceClaim{
						{
							Name:              "claim-1",
							ResourceClaimName: new("node-allocatable-claim-1"),
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("4072Mi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("4072Mi")},
						},
						{
							ContainerName: "c1",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("3572Mi")},
						},
						{
							ContainerName: "c2",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("3572Mi")},
						},
					},
				},
			},
			options: PodResourcesOptions{UseExtraNodeAllocatableResources: true},
			expectedRequests: v1.ResourceList{
				v1.ResourceMemory: resource.MustParse("6120Mi"),
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceMemory: resource.MustParse("6120Mi"),
			},
		},
		{
			description: "Pod with DRA claim specifying Overhead mapping, PerPod only",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Limits: v1.ResourceList{
									v1.ResourceMemory: resource.MustParse("1Gi"),
								},
								Requests: v1.ResourceList{
									v1.ResourceMemory: resource.MustParse("1Gi"),
								},
							},
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
						},
						{
							ContainerName: "c1",
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
						},
					},
				},
			},
			options: PodResourcesOptions{UseExtraNodeAllocatableResources: true},
			expectedRequests: v1.ResourceList{
				v1.ResourceMemory: resource.MustParse("2Gi"), // 1Gi (c1) + 1Gi (flat pod overhead) = 2Gi
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceMemory: resource.MustParse("2Gi"), // 1Gi (c1) + 1Gi (flat pod overhead) = 2Gi
			},
		},
		{
			description: "Pod with DRA claim specifying Overhead mapping, PerContainer only",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Limits: v1.ResourceList{
									v1.ResourceMemory: resource.MustParse("1Gi"),
								},
								Requests: v1.ResourceList{
									v1.ResourceMemory: resource.MustParse("1Gi"),
								},
							},
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
						},
						{
							ContainerName: "c1",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
						},
					},
				},
			},
			options: PodResourcesOptions{UseExtraNodeAllocatableResources: true},
			expectedRequests: v1.ResourceList{
				v1.ResourceMemory: resource.MustParse("1524Mi"), // 1Gi (c1) + 500Mi (container overhead) = 1524Mi
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceMemory: resource.MustParse("1524Mi"), // 1Gi (c1) + 500Mi (container overhead) = 1524Mi
			},
		},
		{
			description: "Pod with unreferenced DRA claim specifying Mapping",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Limits: v1.ResourceList{
									v1.ResourceMemory: resource.MustParse("1Gi"),
								},
								Requests: v1.ResourceList{
									v1.ResourceMemory: resource.MustParse("1Gi"),
								},
							},
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
						},
					},
				},
			},
			options: PodResourcesOptions{UseExtraNodeAllocatableResources: true},
			expectedRequests: v1.ResourceList{
				v1.ResourceMemory: resource.MustParse("3Gi"), // 1Gi (c1) + 2Gi (unreferenced mapping) = 3Gi
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceMemory: resource.MustParse("3Gi"), // 1Gi (c1) + 2Gi (unreferenced mapping) = 3Gi
			},
		},
		{
			description: "Pod with unreferenced DRA claim specifying Overhead mapping",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Limits: v1.ResourceList{
									v1.ResourceMemory: resource.MustParse("1Gi"),
								},
								Requests: v1.ResourceList{
									v1.ResourceMemory: resource.MustParse("1Gi"),
								},
							},
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
						},
					},
				},
			},
			options: PodResourcesOptions{UseExtraNodeAllocatableResources: true},
			expectedRequests: v1.ResourceList{
				v1.ResourceMemory: resource.MustParse("2Gi"), // 1Gi (c1) + 1Gi (PerPod) + 0 * 500Mi (PerContainer) = 2Gi
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceMemory: resource.MustParse("2Gi"), // 1Gi (c1) + 1Gi (PerPod) + 0 * 500Mi (PerContainer) = 2Gi
			},
		},
		{
			description: "Pod with unreferenced DRA claim specifying Overhead mapping, PerContainer only",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Limits: v1.ResourceList{
									v1.ResourceMemory: resource.MustParse("1Gi"),
								},
								Requests: v1.ResourceList{
									v1.ResourceMemory: resource.MustParse("1Gi"),
								},
							},
						},
					},
				},
				Status: v1.PodStatus{},
			},
			options: PodResourcesOptions{UseExtraNodeAllocatableResources: true},
			expectedRequests: v1.ResourceList{
				v1.ResourceMemory: resource.MustParse("1Gi"), // 1Gi (c1) + 0 * 500Mi = 1Gi
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceMemory: resource.MustParse("1Gi"), // 1Gi (c1) + 0 * 500Mi = 1Gi
			},
		},
		{
			description: "shared DRA claim + memory resize (spec != status) + UseStatusResources",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")}, // resized down from 2Gi
								Claims: []v1.ResourceClaim{
									{Name: "shared-mem-claim-ref"},
								},
							},
						},
						{
							Name: "c2",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
								Claims: []v1.ResourceClaim{
									{Name: "shared-mem-claim-ref"},
								},
							},
						},
					},
					ResourceClaims: []v1.PodResourceClaim{
						{
							Name:              "shared-mem-claim-ref",
							ResourceClaimName: new("shared-mem-claim"),
						},
					},
				},
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						{
							Name: "c1",
							Resources: &v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")}, // old actuated limit
							},
							AllocatedResources: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")}, // new allocated limit
						},
						{
							Name: "c2",
							Resources: &v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
							},
							AllocatedResources: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
						},
					},
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("6Gi")},
					},
					AllocatedResources: v1.ResourceList{v1.ResourceMemory: resource.MustParse("5Gi")},
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
						},
						{
							ContainerName: "c1",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
						},
						{
							ContainerName: "c2",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
						},
					},
				},
			},
			options: PodResourcesOptions{
				UseExtraNodeAllocatableResources:               true,
				UseStatusResources:                             true,
				InPlacePodLevelResourcesVerticalScalingEnabled: true,
			},
			expectedRequests: v1.ResourceList{
				v1.ResourceMemory: resource.MustParse("6Gi"), // c1 max(spec: 1Gi, allocated: 1Gi, actuated: 2Gi) = 2Gi + c2 2Gi + 2 containers * 1Gi DRA claim = 6Gi
			},
		},
		{
			description: "Pod Level Resources for CPU + shared DRA claims + UseStatusResources",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("3")},
					},
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
								Claims: []v1.ResourceClaim{
									{Name: "shared-cpu-claim-ref"},
									{Name: "shared-mem-claim-ref"},
								},
							},
						},
						{
							Name: "c2",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
								Claims: []v1.ResourceClaim{
									{Name: "shared-cpu-claim-ref"},
									{Name: "shared-mem-claim-ref"},
								},
							},
						},
					},
					ResourceClaims: []v1.PodResourceClaim{
						{
							Name:              "shared-cpu-claim-ref",
							ResourceClaimName: new("shared-cpu-claim"),
						},
						{
							Name:              "shared-mem-claim-ref",
							ResourceClaimName: new("shared-mem-claim"),
						},
					},
				},
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						{
							Name: "c1",
							Resources: &v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
							},
							AllocatedResources: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
						},
						{
							Name: "c2",
							Resources: &v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
							},
							AllocatedResources: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
						},
					},
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("3"), v1.ResourceMemory: resource.MustParse("5Gi")}, // CPU pod level spec = 3; Mem spec + DRA = 5Gi
					},
					AllocatedResources: v1.ResourceList{v1.ResourceCPU: resource.MustParse("3"), v1.ResourceMemory: resource.MustParse("5Gi")},
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("2Gi")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("2Gi")},
						},
						{
							ContainerName: "c1",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("1Gi")},
						},
						{
							ContainerName: "c2",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("1Gi")},
						},
					},
				},
			},
			options: PodResourcesOptions{
				UseExtraNodeAllocatableResources:               true,
				UseStatusResources:                             true,
				InPlacePodLevelResourcesVerticalScalingEnabled: true,
			},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("3"),
				v1.ResourceMemory: resource.MustParse("5Gi"),
			},
		},
		{
			description: "Pod Level Resources + shared DRA claim during resize (spec != status) + UseStatusResources",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("4")}, // resized up from 3
					},
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
								Claims: []v1.ResourceClaim{
									{Name: "shared-cpu-claim-ref"},
									{Name: "shared-mem-claim-ref"},
								},
							},
						},
						{
							Name: "c2",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
								Claims: []v1.ResourceClaim{
									{Name: "shared-cpu-claim-ref"},
									{Name: "shared-mem-claim-ref"},
								},
							},
						},
					},
					ResourceClaims: []v1.PodResourceClaim{
						{
							Name:              "shared-cpu-claim-ref",
							ResourceClaimName: new("shared-cpu-claim"),
						},
						{
							Name:              "shared-mem-claim-ref",
							ResourceClaimName: new("shared-mem-claim"),
						},
					},
				},
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						{
							Name: "c1",
							Resources: &v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
							},
							AllocatedResources: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
						},
						{
							Name: "c2",
							Resources: &v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
							},
							AllocatedResources: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
						},
					},
					Resources: &v1.ResourceRequirements{
						// deviates from spec - old CPU allocated status = 3
						Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("3"), v1.ResourceMemory: resource.MustParse("5Gi")},
					},
					AllocatedResources: v1.ResourceList{v1.ResourceCPU: resource.MustParse("3"), v1.ResourceMemory: resource.MustParse("5Gi")},
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("2Gi")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("2Gi")},
						},
						{
							ContainerName: "c1",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("1Gi")},
						},
						{
							ContainerName: "c2",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("1Gi")},
						},
					},
				},
			},
			options: PodResourcesOptions{
				UseExtraNodeAllocatableResources:               true,
				UseStatusResources:                             true,
				InPlacePodLevelResourcesVerticalScalingEnabled: true,
			},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("4"),
				v1.ResourceMemory: resource.MustParse("5Gi"),
			},
		},
		{
			description: "Pod Level Resources (CPU limits only) with shared DRA claim and UseStatusResources",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Limits: v1.ResourceList{v1.ResourceCPU: resource.MustParse("3")},
					},
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Limits: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
								Claims: []v1.ResourceClaim{
									{Name: "shared-cpu-claim-ref"},
									{Name: "shared-mem-claim-ref"},
								},
							},
						},
						{
							Name: "c2",
							Resources: v1.ResourceRequirements{
								Limits: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
								Claims: []v1.ResourceClaim{
									{Name: "shared-cpu-claim-ref"},
									{Name: "shared-mem-claim-ref"},
								},
							},
						},
					},
					ResourceClaims: []v1.PodResourceClaim{
						{
							Name:              "shared-cpu-claim-ref",
							ResourceClaimName: new("shared-cpu-claim"),
						},
						{
							Name:              "shared-mem-claim-ref",
							ResourceClaimName: new("shared-mem-claim"),
						},
					},
				},
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						{
							Name: "c1",
							Resources: &v1.ResourceRequirements{
								Limits: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
							},
						},
						{
							Name: "c2",
							Resources: &v1.ResourceRequirements{
								Limits: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
							},
						},
					},
					Resources: &v1.ResourceRequirements{
						Limits: v1.ResourceList{v1.ResourceCPU: resource.MustParse("3"), v1.ResourceMemory: resource.MustParse("5Gi")},
					},
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("2Gi")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("2Gi")},
						},
						{
							ContainerName: "c1",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("1Gi")},
						},
						{
							ContainerName: "c2",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("1Gi")},
						},
					},
				},
			},
			options: PodResourcesOptions{
				UseExtraNodeAllocatableResources:               true,
				UseStatusResources:                             true,
				InPlacePodLevelResourcesVerticalScalingEnabled: true,
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("3"),
				v1.ResourceMemory: resource.MustParse("5Gi"),
			},
		},
		{
			description: "Pod Level Resources (CPU limits only) with shared DRA claim during resize and UseStatusResources",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Limits: v1.ResourceList{v1.ResourceCPU: resource.MustParse("4")},
					},
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Limits: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
								Claims: []v1.ResourceClaim{
									{Name: "shared-cpu-claim-ref"},
									{Name: "shared-mem-claim-ref"},
								},
							},
						},
						{
							Name: "c2",
							Resources: v1.ResourceRequirements{
								Limits: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
								Claims: []v1.ResourceClaim{
									{Name: "shared-cpu-claim-ref"},
									{Name: "shared-mem-claim-ref"},
								},
							},
						},
					},
					ResourceClaims: []v1.PodResourceClaim{
						{
							Name:              "shared-cpu-claim-ref",
							ResourceClaimName: new("shared-cpu-claim"),
						},
						{
							Name:              "shared-mem-claim-ref",
							ResourceClaimName: new("shared-mem-claim"),
						},
					},
				},
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						{
							Name: "c1",
							Resources: &v1.ResourceRequirements{
								Limits: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
							},
						},
						{
							Name: "c2",
							Resources: &v1.ResourceRequirements{
								Limits: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
							},
						},
					},
					Resources: &v1.ResourceRequirements{
						Limits: v1.ResourceList{v1.ResourceCPU: resource.MustParse("3"), v1.ResourceMemory: resource.MustParse("5Gi")}, // old CPU allocated status = 3
					},
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("2Gi")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("2Gi")},
						},
						{
							ContainerName: "c1",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("1Gi")},
						},
						{
							ContainerName: "c2",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("1Gi")},
						},
					},
				},
			},
			options: PodResourcesOptions{
				UseExtraNodeAllocatableResources:               true,
				UseStatusResources:                             true,
				InPlacePodLevelResourcesVerticalScalingEnabled: true,
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("4"),
				v1.ResourceMemory: resource.MustParse("5Gi"),
			},
		},
		{
			description: "Container Level Resources with shared DRA claim during memory limit resize and UseStatusResources",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Limits: v1.ResourceList{v1.ResourceMemory: resource.MustParse("4Gi")}, // resized up from 2Gi
								Claims: []v1.ResourceClaim{
									{Name: "shared-mem-claim-ref"},
								},
							},
						},
						{
							Name: "c2",
							Resources: v1.ResourceRequirements{
								Limits: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
								Claims: []v1.ResourceClaim{
									{Name: "shared-mem-claim-ref"},
								},
							},
						},
					},
					ResourceClaims: []v1.PodResourceClaim{
						{
							Name:              "shared-mem-claim-ref",
							ResourceClaimName: new("shared-mem-claim"),
						},
					},
				},
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						{
							Name: "c1",
							Resources: &v1.ResourceRequirements{
								Limits: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")}, // old actuated limit
							},
						},
						{
							Name: "c2",
							Resources: &v1.ResourceRequirements{
								Limits: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
							},
						},
					},
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
						},
						{
							ContainerName: "c1",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
						},
						{
							ContainerName: "c2",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
						},
					},
				},
			},
			options: PodResourcesOptions{
				UseExtraNodeAllocatableResources:               true,
				UseStatusResources:                             true,
				InPlacePodLevelResourcesVerticalScalingEnabled: false, // container level resize!
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceMemory: resource.MustParse("8Gi"), // c1 max(Spec: 4Gi, Actuated: 2Gi) = 4Gi + c2 2Gi = 6Gi + 2 containers * 1Gi DRA = 8Gi
			},
		},
		{
			description: "Container Level Resources + shared DRA claim during memory resize + UseStatusResources",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("4Gi")}, // resized up from 2Gi
								Claims: []v1.ResourceClaim{
									{Name: "shared-mem-claim-ref"},
								},
							},
						},
						{
							Name: "c2",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
								Claims: []v1.ResourceClaim{
									{Name: "shared-mem-claim-ref"},
								},
							},
						},
					},
					ResourceClaims: []v1.PodResourceClaim{
						{
							Name:              "shared-mem-claim-ref",
							ResourceClaimName: new("shared-mem-claim"),
						},
					},
				},
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						{
							Name: "c1",
							Resources: &v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")}, // old actuated request
							},
							AllocatedResources: v1.ResourceList{v1.ResourceMemory: resource.MustParse("4Gi")}, // new allocated request
						},
						{
							Name: "c2",
							Resources: &v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
							},
							AllocatedResources: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
						},
					},
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
						},
						{
							ContainerName: "c1",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
						},
						{
							ContainerName: "c2",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
						},
					},
				},
			},
			options: PodResourcesOptions{
				UseExtraNodeAllocatableResources:               true,
				UseStatusResources:                             true,
				InPlacePodLevelResourcesVerticalScalingEnabled: false, // container level resize!
			},
			expectedRequests: v1.ResourceList{
				v1.ResourceMemory: resource.MustParse("8Gi"), // c1 max(spec: 4Gi, allocated: 4Gi, actuated: 2Gi) = 4Gi + c2 2Gi = 6Gi + 2 containers * 1Gi DRA = 8Gi
			},
		},
		{
			description: "DRA cpu/memory not added to limits when container limits are omitted",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: resource.MustParse("1Gi"),
								},
								Claims: []v1.ResourceClaim{
									{Name: "claim-1"},
								},
							},
						},
					},
					ResourceClaims: []v1.PodResourceClaim{
						{
							Name:              "claim-1",
							ResourceClaimName: new("node-allocatable-claim-1"),
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("50m"), v1.ResourceMemory: resource.MustParse("512Mi")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("50m"), v1.ResourceMemory: resource.MustParse("512Mi")},
						},
						{
							ContainerName: "c1",
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("50m"), v1.ResourceMemory: resource.MustParse("512Mi")},
						},
					},
				},
			},
			options: PodResourcesOptions{UseExtraNodeAllocatableResources: true},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("150m"),   // 100m + 50m DRA
				v1.ResourceMemory: resource.MustParse("1536Mi"), // 1Gi + 512Mi DRA
			},
			expectedLimits: v1.ResourceList{}, // no container limits declared, DRA is not added to limits
		},
		{
			description: "DRA hugepages added to limits even when container limits are omitted",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU: resource.MustParse("100m"),
								},
								Claims: []v1.ResourceClaim{
									{Name: "claim-1"},
								},
							},
						},
					},
					ResourceClaims: []v1.PodResourceClaim{
						{
							Name:              "claim-1",
							ResourceClaimName: new("node-allocatable-claim-1"),
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{hugePageResource1Gi: resource.MustParse("1")},
							Limits:        v1.ResourceList{hugePageResource1Gi: resource.MustParse("1")},
						},
						{
							ContainerName: "c1",
							Limits:        v1.ResourceList{hugePageResource1Gi: resource.MustParse("1")},
						},
					},
				},
			},
			options: PodResourcesOptions{UseExtraNodeAllocatableResources: true},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU:      resource.MustParse("100m"),
				hugePageResource1Gi: resource.MustParse("1"),
			},
			expectedLimits: v1.ResourceList{
				hugePageResource1Gi: resource.MustParse("1"), // hugepages are added even without declared limits
			},
		},
		{
			description: "Mapping claim referenced only by init container is always accounted toward pod resources",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					InitContainers: []v1.Container{
						{
							Name: "ic1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("100m")},
							},
						},
					},
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("200m")},
							},
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("25m")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("25m")},
						},
						{
							ContainerName: "ic1",
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("25m")},
						},
					},
				},
			},
			options: PodResourcesOptions{UseExtraNodeAllocatableResources: true},
			expectedRequests: v1.ResourceList{
				// Claim resource quantity is fully accounted.
				// Total quantity: max(100m, 200m) + 25m.
				v1.ResourceCPU: resource.MustParse("225m"),
			},
		},
		{
			description: "Overhead claim with perContainer referenced only by init container is added to the pod peak, main container dominates",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					InitContainers: []v1.Container{
						{
							Name: "ic1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("512Mi")},
							},
						},
					},
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
							},
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
						},
						{
							ContainerName: "ic1",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
						},
					},
				},
			},
			options: PodResourcesOptions{UseExtraNodeAllocatableResources: true},
			expectedRequests: v1.ResourceList{
				// The pod level entry is added to the spec peak: max(512Mi, 2Gi) + 500Mi = 2548Mi.
				v1.ResourceMemory: resource.MustParse("2548Mi"),
			},
		},
		{
			description: "Overhead claim with perContainer referenced only by init container is added to the pod peak, init container dominates",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					InitContainers: []v1.Container{
						{
							Name: "ic1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
							},
						},
					},
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
							},
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
						},
						{
							ContainerName: "ic1",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
						},
					},
				},
			},
			options: PodResourcesOptions{UseExtraNodeAllocatableResources: true},
			expectedRequests: v1.ResourceList{
				v1.ResourceMemory: resource.MustParse("2548Mi"), // max(2Gi, 1Gi) + 500Mi = 2548Mi
			},
		},
		{
			description: "Mapping and Overhead claim shared by init and main container are added to the pod peak",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					InitContainers: []v1.Container{
						{
							Name: "ic1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("200Mi")},
							},
						},
					},
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
							},
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("2036Mi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("2036Mi")},
						},
						{
							ContainerName: "ic1",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("2036Mi")},
						},
						{
							ContainerName: "c1",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("2036Mi")},
						},
					},
				},
			},
			options: PodResourcesOptions{UseExtraNodeAllocatableResources: true},
			expectedRequests: v1.ResourceList{
				// The pod level entry (Mapping 512Mi, PerPod 1Gi and the PerContainer shares at their peak
				// 500Mi) is added to the spec peak: max(200Mi, 1Gi) + 2036Mi = 3060Mi.
				v1.ResourceMemory: resource.MustParse("3060Mi"),
			},
		},
		{
			description: "Overhead claim with perContainer referenced by two init containers counts once in the pod level entry",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					InitContainers: []v1.Container{
						{
							Name: "ic1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
							},
						},
						{
							Name: "ic2",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("600Mi")},
							},
						},
					},
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("300Mi")},
							},
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
						},
						{
							ContainerName: "ic1",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
						},
						{
							ContainerName: "ic2",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
						},
					},
				},
			},
			options: PodResourcesOptions{UseExtraNodeAllocatableResources: true},
			expectedRequests: v1.ResourceList{
				// The pod level entry counts the init containers' PerContainer shares at their peak (500Mi)
				// and is added to the spec peak: max(1Gi, 600Mi, 300Mi) + 500Mi = 1524Mi.
				v1.ResourceMemory: resource.MustParse("1524Mi"),
			},
		},
		{
			description: "Overhead claim with perContainer referenced by an earlier init container is added to the pod peak",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					InitContainers: []v1.Container{
						{
							Name: "ic1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("100Mi")},
							},
						},
						{
							Name: "ic2",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
							},
						},
					},
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("300Mi")},
							},
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
						},
						{
							ContainerName: "ic1",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
						},
					},
				},
			},
			options: PodResourcesOptions{UseExtraNodeAllocatableResources: true},
			expectedRequests: v1.ResourceList{
				// The pod level entry is added to the spec peak: max(100Mi, 1Gi, 300Mi) + 500Mi = 1524Mi.
				v1.ResourceMemory: resource.MustParse("1524Mi"),
			},
		},
		{
			description: "Overhead claims with perContainer referenced by the same init container are summed in the pod level entry",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					InitContainers: []v1.Container{
						{
							Name: "ic1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("100Mi")},
							},
						},
					},
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
							},
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
						},
						{
							ContainerName: "ic1",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
						},
					},
				},
			},
			options: PodResourcesOptions{UseExtraNodeAllocatableResources: true},
			expectedRequests: v1.ResourceList{
				// The pod level entry holds both claims (300Mi + 200Mi) and is added to the spec peak:
				// max(100Mi, 500Mi) + 500Mi = 1000Mi.
				v1.ResourceMemory: resource.MustParse("1000Mi"),
			},
		},
		{
			description: "Overhead claim with perContainer referenced by restartable init container is always accounted toward pod resources",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					InitContainers: []v1.Container{
						{
							Name:          "ic1",
							RestartPolicy: ptr.To(v1.ContainerRestartPolicyAlways),
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("512Mi")},
							},
						},
					},
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
							},
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
						},
						{
							ContainerName: "ic1",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
						},
					},
				},
			},
			options: PodResourcesOptions{UseExtraNodeAllocatableResources: true},
			expectedRequests: v1.ResourceList{
				// A restartable init container runs for the pod's lifetime:
				// 1Gi (c1) + 512Mi (ic1 sidecar) + 500Mi (PerContainer) = 2036Mi.
				v1.ResourceMemory: resource.MustParse("2036Mi"),
			},
		},
		{
			description: "Overhead claim with perContainer referenced by main container is added to the pod peak, init container dominates",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					InitContainers: []v1.Container{
						{
							Name: "ic1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
							},
						},
					},
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("300Mi")},
							},
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
						},
						{
							ContainerName: "c1",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
						},
					},
				},
			},
			options: PodResourcesOptions{UseExtraNodeAllocatableResources: true},
			expectedRequests: v1.ResourceList{
				// The pod level entry is added to the spec peak: max(2Gi, 300Mi) + 500Mi = 2548Mi.
				v1.ResourceMemory: resource.MustParse("2548Mi"),
			},
		},
		{
			description: "Overhead claim with perContainer referenced by restartable init container is added to the pod peak, earlier init container dominates",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					InitContainers: []v1.Container{
						{
							Name: "ic1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
							},
						},
						{
							Name:          "ic2",
							RestartPolicy: ptr.To(v1.ContainerRestartPolicyAlways),
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("200Mi")},
							},
						},
					},
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("300Mi")},
							},
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
						},
						{
							ContainerName: "ic2",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
						},
					},
				},
			},
			options: PodResourcesOptions{UseExtraNodeAllocatableResources: true},
			expectedRequests: v1.ResourceList{
				// The pod level entry is added to the spec peak: max(1Gi, 300Mi + 200Mi) + 500Mi = 1524Mi.
				v1.ResourceMemory: resource.MustParse("1524Mi"),
			},
		},
		{
			description: "Overhead claim with perContainer referenced only by init container is dropped from limits when a container leaves the limit undeclared",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					InitContainers: []v1.Container{
						{
							Name: "ic1",
							Resources: v1.ResourceRequirements{
								Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("256Mi")},
								Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("100m")},
							},
						},
					},
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Limits: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("200m"),
									v1.ResourceMemory: resource.MustParse("1Gi"),
								},
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("200m"),
									v1.ResourceMemory: resource.MustParse("1Gi"),
								},
							},
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("500m")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("500m")},
						},
						{
							ContainerName: "ic1",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("500m")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("500m")},
						},
					},
				},
			},
			options: PodResourcesOptions{UseExtraNodeAllocatableResources: true},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("700m"), // max(100m, 200m) + 500m
				v1.ResourceMemory: resource.MustParse("1Gi"),
			},
			// cpu is not declared by ic1, so it is omitted along with the pod level entry.
			expectedLimits: v1.ResourceList{
				v1.ResourceMemory: resource.MustParse("1Gi"), // max(1Gi, 256Mi)
			},
		},
		{
			description: "Overhead claim with perContainer referenced only by init container is added to the requests and limits when every container declares the limit",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					InitContainers: []v1.Container{
						{
							Name: "ic1",
							Resources: v1.ResourceRequirements{
								Limits: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: resource.MustParse("256Mi"),
								},
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: resource.MustParse("256Mi"),
								},
							},
						},
					},
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Limits: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("200m"),
									v1.ResourceMemory: resource.MustParse("1Gi"),
								},
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("200m"),
									v1.ResourceMemory: resource.MustParse("1Gi"),
								},
							},
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("500m")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("500m")},
						},
						{
							ContainerName: "ic1",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("500m")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("500m")},
						},
					},
				},
			},
			options: PodResourcesOptions{UseExtraNodeAllocatableResources: true},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("700m"), // max(100m, 200m) + 500m
				v1.ResourceMemory: resource.MustParse("1Gi"),
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("700m"), // max(100m, 200m) + 500m
				v1.ResourceMemory: resource.MustParse("1Gi"),
			},
		},
		{
			description: "Overhead claim with perContainer referenced only by init container is added to the peak on the container status resize path",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					InitContainers: []v1.Container{
						{
							Name: "ic1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("100Mi")},
							},
						},
					},
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("200Mi")},
							},
						},
					},
				},
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						{
							Name:               "ic1",
							AllocatedResources: v1.ResourceList{v1.ResourceMemory: resource.MustParse("100Mi")},
							Resources: &v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("100Mi")},
							},
						},
					},
					ContainerStatuses: []v1.ContainerStatus{
						{
							Name:               "c1",
							AllocatedResources: v1.ResourceList{v1.ResourceMemory: resource.MustParse("200Mi")},
							Resources: &v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("200Mi")},
							},
						},
					},
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
						},
						{
							ContainerName: "ic1",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
						},
					},
				},
			},
			options: PodResourcesOptions{UseStatusResources: true, UseExtraNodeAllocatableResources: true},
			// actuated carries no extra resources, so spec and allocated win: max(200Mi, 100Mi) + 500Mi.
			expectedRequests: v1.ResourceList{
				v1.ResourceMemory: resource.MustParse("700Mi"),
			},
		},
		{
			description: "Hugepages overhead claim with perContainer referenced only by init container counts towards limits even when limits are not declared",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					InitContainers: []v1.Container{
						{
							Name: "ic1",
						},
					},
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Limits:   v1.ResourceList{hugePageResource1Gi: resource.MustParse("2")},
								Requests: v1.ResourceList{hugePageResource1Gi: resource.MustParse("2")},
							},
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{hugePageResource1Gi: resource.MustParse("3")},
							Limits:        v1.ResourceList{hugePageResource1Gi: resource.MustParse("3")},
						},
						{
							ContainerName: "ic1",
							Requests:      v1.ResourceList{hugePageResource1Gi: resource.MustParse("3")},
							Limits:        v1.ResourceList{hugePageResource1Gi: resource.MustParse("3")},
						},
					},
				},
			},
			options: PodResourcesOptions{UseExtraNodeAllocatableResources: true},
			expectedRequests: v1.ResourceList{
				hugePageResource1Gi: resource.MustParse("5"), // max(0, 2) + 3
			},
			// The container limits still cap ic1 at 3 and c1 at 2.
			expectedLimits: v1.ResourceList{
				hugePageResource1Gi: resource.MustParse("5"), // max(0, 2) + 3
			},
		},
		{
			description: "Pod level entry is the total for the pod, including the container entries",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
							},
						},
						{
							Name: "c2",
							Resources: v1.ResourceRequirements{
								Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
								Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
							},
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("3Gi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("3Gi")},
						},
						{
							ContainerName: "c1",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("512Mi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1536Mi")},
						},
						{
							ContainerName: "c2",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("512Mi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1536Mi")},
						},
					},
				},
			},
			options: PodResourcesOptions{UseExtraNodeAllocatableResources: true},
			// 1Gi (c1) + 1Gi (c2) + 3Gi (pod level entry). The container entries are part of the
			// pod level entry, so they are not added again.
			expectedRequests: v1.ResourceList{
				v1.ResourceMemory: resource.MustParse("5Gi"),
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceMemory: resource.MustParse("5Gi"),
			},
		},
		{
			description: "Pod level entry without requests",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("100m")},
								Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("200m")},
							},
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
						},
						{
							ContainerName: "c1",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("0")},
						},
					},
				},
			},
			options: PodResourcesOptions{UseExtraNodeAllocatableResources: true},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("100m"),
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("1200m"), // 200m + 1 from the pod level entry
			},
		},
		{
			description: "Ephemeral-storage mapping without a container ephemeral-storage limit does not create a pod limit",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceEphemeralStorage: resource.MustParse("100Mi")},
							},
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceEphemeralStorage: resource.MustParse("500Mi")},
							Limits:        v1.ResourceList{v1.ResourceEphemeralStorage: resource.MustParse("500Mi")},
						},
						{
							ContainerName: "c1",
							Limits:        v1.ResourceList{v1.ResourceEphemeralStorage: resource.MustParse("500Mi")},
						},
					},
				},
			},
			options: PodResourcesOptions{UseExtraNodeAllocatableResources: true},
			expectedRequests: v1.ResourceList{
				v1.ResourceEphemeralStorage: resource.MustParse("600Mi"), // 100Mi + 500Mi
			},
			expectedLimits: v1.ResourceList{},
		},
		{
			description: "Ephemeral-storage per-container overhead without a container ephemeral-storage limit does not create a pod limit",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceEphemeralStorage: resource.MustParse("100Mi")},
							},
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceEphemeralStorage: resource.MustParse("500Mi")},
							Limits:        v1.ResourceList{v1.ResourceEphemeralStorage: resource.MustParse("500Mi")},
						},
						{
							ContainerName: "c1",
							Requests:      v1.ResourceList{v1.ResourceEphemeralStorage: resource.MustParse("500Mi")},
							Limits:        v1.ResourceList{v1.ResourceEphemeralStorage: resource.MustParse("500Mi")},
						},
					},
				},
			},
			options: PodResourcesOptions{UseExtraNodeAllocatableResources: true},
			expectedRequests: v1.ResourceList{
				v1.ResourceEphemeralStorage: resource.MustParse("600Mi"), // 100Mi + 500Mi
			},
			expectedLimits: v1.ResourceList{},
		},
		{
			description: "Ephemeral-storage mapping on a container without a limit adds to the limit of another container",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Limits: v1.ResourceList{v1.ResourceEphemeralStorage: resource.MustParse("1Gi")},
							},
						},
						{
							Name: "c2",
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceEphemeralStorage: resource.MustParse("500Mi")},
							Limits:        v1.ResourceList{v1.ResourceEphemeralStorage: resource.MustParse("500Mi")},
						},
						{
							ContainerName: "c2",
							Limits:        v1.ResourceList{v1.ResourceEphemeralStorage: resource.MustParse("500Mi")},
						},
					},
				},
			},
			options: PodResourcesOptions{UseExtraNodeAllocatableResources: true},
			// Partially set ephemeral-storage limits are summed, unlike cpu and memory.
			expectedLimits: v1.ResourceList{
				v1.ResourceEphemeralStorage: resource.MustParse("1524Mi"), // 1Gi + 500Mi
			},
		}}

	for _, tc := range testCases {
		t.Run(tc.description, func(t *testing.T) {
			if tc.expectedRequests != nil {
				requests := PodRequests(tc.pod, tc.options)
				if !equality.Semantic.DeepEqual(requests, tc.expectedRequests) {
					t.Errorf("PodRequests() mismatch (-want +got):\n%s", diff.Diff(tc.expectedRequests, requests))
				}
			}
			if tc.expectedLimits != nil {
				limits := PodLimits(tc.pod, tc.options)
				if !equality.Semantic.DeepEqual(limits, tc.expectedLimits) {
					t.Errorf("PodLimits() mismatch (-want +got):\n%s", diff.Diff(tc.expectedLimits, limits))
				}
			}
		})
	}
}
func TestAggregateContainerRequestsAndLimits(t *testing.T) {
	restartAlways := v1.ContainerRestartPolicyAlways
	cases := []struct {
		options               PodResourcesOptions
		containers            []v1.Container
		containerStatuses     []v1.ContainerStatus
		initContainers        []v1.Container
		initContainerStatuses []v1.ContainerStatus
		podAllocatedResources v1.ResourceList
		podResources          *v1.ResourceRequirements
		name                  string
		expectedRequests      v1.ResourceList
		expectedLimits        v1.ResourceList
	}{
		{
			name: "one container with limits",
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{v1.ResourceName(v1.ResourceCPU): resource.MustParse("9")},
					},
				},
			},
			expectedRequests: v1.ResourceList{},
			expectedLimits: v1.ResourceList{
				v1.ResourceName(v1.ResourceCPU): resource.MustParse("9"),
			},
		},
		{
			name: "aggregate contains memory limit but not cpu limit when cpu limit is omitted in one container",
			containers: []v1.Container{
				{Resources: v1.ResourceRequirements{Limits: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("2"),
					v1.ResourceMemory: resource.MustParse("1Gi"),
				}}},
				{Resources: v1.ResourceRequirements{Limits: v1.ResourceList{
					v1.ResourceMemory: resource.MustParse("1Gi"),
				}}},
			},
			expectedRequests: v1.ResourceList{},
			expectedLimits: v1.ResourceList{
				v1.ResourceMemory: resource.MustParse("2Gi"),
			},
		},
		{
			name: "aggregate does not contain both cpu and memory limits when they are zero in one container",
			containers: []v1.Container{
				{Resources: v1.ResourceRequirements{Limits: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("1"),
					v1.ResourceMemory: resource.MustParse("1Gi"),
				}}},
				{Resources: v1.ResourceRequirements{Limits: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("0"),
					v1.ResourceMemory: resource.MustParse("0"),
				}}},
			},
			expectedRequests: v1.ResourceList{},
			expectedLimits:   v1.ResourceList{},
		},
		{
			name: "two containers with limits",
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{v1.ResourceName(v1.ResourceCPU): resource.MustParse("9")},
					},
				},
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{v1.ResourceName(v1.ResourceCPU): resource.MustParse("9")},
					},
				},
			},
			expectedRequests: v1.ResourceList{},
			expectedLimits: v1.ResourceList{
				v1.ResourceName(v1.ResourceCPU): resource.MustParse("18"),
			},
		},
		{
			name: "one container with requests",
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceName(v1.ResourceCPU): resource.MustParse("9")},
					},
				},
			},
			expectedRequests: v1.ResourceList{
				v1.ResourceName(v1.ResourceCPU): resource.MustParse("9"),
			},
			expectedLimits: v1.ResourceList{},
		},
		{
			name: "two containers with requests",
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceName(v1.ResourceCPU): resource.MustParse("9")},
					},
				},
				{
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceName(v1.ResourceCPU): resource.MustParse("9")},
					},
				},
			},
			expectedRequests: v1.ResourceList{
				v1.ResourceName(v1.ResourceCPU): resource.MustParse("18"),
			},
			expectedLimits: v1.ResourceList{},
		},
		{
			name: "regular and init containers with requests",
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceName(v1.ResourceCPU): resource.MustParse("9")},
					},
				},
			},
			initContainers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceName(v1.ResourceCPU): resource.MustParse("9")},
					},
				},
			},
			expectedRequests: v1.ResourceList{
				v1.ResourceName(v1.ResourceCPU): resource.MustParse("9"),
			},
			expectedLimits: v1.ResourceList{},
		},
		{
			name: "regular, init and sidecar containers with requests",
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceName(v1.ResourceCPU): resource.MustParse("9")},
					},
				},
			},
			initContainers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceName(v1.ResourceCPU): resource.MustParse("8")},
					},
					RestartPolicy: &restartAlways,
				},
				{
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceName(v1.ResourceCPU): resource.MustParse("6")},
					},
				},
			},
			expectedRequests: v1.ResourceList{
				v1.ResourceName(v1.ResourceCPU): resource.MustParse("17"),
			},
			expectedLimits: v1.ResourceList{},
		},
		{
			name: "regular and init containers with limits",
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{v1.ResourceName(v1.ResourceCPU): resource.MustParse("9")},
					},
				},
			},
			initContainers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{v1.ResourceName(v1.ResourceCPU): resource.MustParse("9")},
					},
				},
			},
			expectedRequests: v1.ResourceList{},
			expectedLimits: v1.ResourceList{
				v1.ResourceName(v1.ResourceCPU): resource.MustParse("9"),
			},
		},
		{
			name: "regular, init and sidecar containers with limits",
			containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{v1.ResourceName(v1.ResourceCPU): resource.MustParse("9")},
					},
				},
			},
			initContainers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{v1.ResourceName(v1.ResourceCPU): resource.MustParse("8")},
					},
					RestartPolicy: &restartAlways,
				},
				{
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{v1.ResourceName(v1.ResourceCPU): resource.MustParse("6")},
					},
				},
			},
			expectedRequests: v1.ResourceList{},
			expectedLimits: v1.ResourceList{
				v1.ResourceName(v1.ResourceCPU): resource.MustParse("17"),
			},
		},
		{
			name:    "regularcontainers with empty requests, but status with non-empty requests",
			options: PodResourcesOptions{UseStatusResources: true},
			containers: []v1.Container{
				{
					Name:      "container-1",
					Resources: v1.ResourceRequirements{},
				},
			},
			containerStatuses: []v1.ContainerStatus{
				{
					Name: "container-1",
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("2"),
						},
					},
				},
			},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("2"),
			},
			expectedLimits: v1.ResourceList{},
		},
		{
			name:    "always-restart init containers with empty requests, but status with non-empty requests",
			options: PodResourcesOptions{UseStatusResources: true},
			initContainers: []v1.Container{
				{
					Name:          "container-1",
					RestartPolicy: ptr.To[v1.ContainerRestartPolicy](v1.ContainerRestartPolicyAlways),
					Resources:     v1.ResourceRequirements{},
				},
			},
			initContainerStatuses: []v1.ContainerStatus{
				{
					Name: "container-1",
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("2"),
						},
					},
				},
			},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("2"),
			},
			expectedLimits: v1.ResourceList{},
		},
		{
			name:    "aggregate container request resolves max of sums instead of sum of maxes",
			options: PodResourcesOptions{UseStatusResources: true},
			containers: []v1.Container{
				{
					Name: "c1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
					},
				},
				{
					Name: "c2",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
					},
				},
			},
			containerStatuses: []v1.ContainerStatus{
				{
					Name:               "c1",
					AllocatedResources: v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
				},
				{
					Name:               "c2",
					AllocatedResources: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
				},
			},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("3"),
			},
			expectedLimits: v1.ResourceList{},
		},
		{
			name:    "aggregate container limit resolves max of sums instead of sum of maxes",
			options: PodResourcesOptions{UseStatusResources: true},
			containers: []v1.Container{
				{
					Name: "c1",
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
					},
				},
				{
					Name: "c2",
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
					},
				},
			},
			containerStatuses: []v1.ContainerStatus{
				{
					Name: "c1",
					Resources: &v1.ResourceRequirements{
						Limits: v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
					},
				},
				{
					Name: "c2",
					Resources: &v1.ResourceRequirements{
						Limits: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
					},
				},
			},
			expectedRequests: v1.ResourceList{},
			expectedLimits: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("3"),
			},
		},
		{
			name: "aggregate container request/limit resolves directly from pod status when PLR vertical scaling enabled",
			options: PodResourcesOptions{
				UseStatusResources: true,
				InPlacePodLevelResourcesVerticalScalingEnabled: true,
			},
			containers: []v1.Container{
				{
					Name: "c1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
						Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
					},
				},
			},
			podAllocatedResources: v1.ResourceList{v1.ResourceCPU: resource.MustParse("4")},
			podResources: &v1.ResourceRequirements{
				Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("3")},
				Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("5")},
			},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("4"),
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("5"),
			},
		},
		{
			name: "falls back to container status aggregation when PLR vertical scaling enabled but podAllocatedResources is nil",
			options: PodResourcesOptions{
				UseStatusResources: true,
				InPlacePodLevelResourcesVerticalScalingEnabled: true,
			},
			containers: []v1.Container{
				{
					Name: "c1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
						Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
					},
				},
			},
			containerStatuses: []v1.ContainerStatus{
				{
					Name:               "c1",
					AllocatedResources: v1.ResourceList{v1.ResourceCPU: resource.MustParse("6")},
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("5")},
						Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("7")},
					},
				},
			},
			podAllocatedResources: nil,
			podResources: &v1.ResourceRequirements{
				Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("3")},
				Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("7")},
			},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("6"),
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("7"),
			},
		},
		{
			name: "falls back to container status aggregation when PLR vertical scaling enabled but podResources is nil",
			options: PodResourcesOptions{
				UseStatusResources: true,
				InPlacePodLevelResourcesVerticalScalingEnabled: true,
			},
			containers: []v1.Container{
				{
					Name: "c1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
						Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
					},
				},
			},
			containerStatuses: []v1.ContainerStatus{
				{
					Name:               "c1",
					AllocatedResources: v1.ResourceList{v1.ResourceCPU: resource.MustParse("6")},
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("5")},
						Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("8")},
					},
				},
			},
			podAllocatedResources: v1.ResourceList{v1.ResourceCPU: resource.MustParse("6")},
			podResources:          nil,
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("6"),
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("8"),
			},
		},
	}

	for idx, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			testPod := &v1.Pod{
				Spec: v1.PodSpec{Containers: tc.containers, InitContainers: tc.initContainers},
				Status: v1.PodStatus{
					ContainerStatuses:     tc.containerStatuses,
					InitContainerStatuses: tc.initContainerStatuses,
					AllocatedResources:    tc.podAllocatedResources,
					Resources:             tc.podResources,
				},
			}
			resRequests := AggregateContainerRequests(testPod, tc.options)
			resLimits := AggregateContainerLimits(testPod, tc.options)

			if !equality.Semantic.DeepEqual(tc.expectedRequests, resRequests) {
				t.Errorf("test case failure[%d]: %v, requests:\n expected:\t%v\ngot\t\t%v", idx, tc.name, tc.expectedRequests, resRequests)
			}

			if !equality.Semantic.DeepEqual(tc.expectedLimits, resLimits) {
				t.Errorf("test case failure[%d]: %v, limits:\n expected:\t%v\ngot\t\t%v", idx, tc.name, tc.expectedLimits, resLimits)
			}
		})
	}
}

type podResources struct {
	cpuRequest, cpuLimit, memoryRequest, memoryLimit, cpuOverhead, memoryOverhead string
}

func getPodLevelResourcesPod(podResources v1.ResourceRequirements, overhead v1.ResourceList, containers, initContainers []v1.Container) *v1.Pod {
	return &v1.Pod{
		Spec: v1.PodSpec{
			Resources:      &podResources,
			Containers:     containers,
			InitContainers: initContainers,
			Overhead:       overhead,
		},
	}
}

// TODO(ndixita): refactor to re-use getPodResourcesPod()
func getPod(cname string, resources podResources) *v1.Pod {
	r := v1.ResourceRequirements{
		Limits:   make(v1.ResourceList),
		Requests: make(v1.ResourceList),
	}

	overhead := make(v1.ResourceList)

	if resources.cpuLimit != "" {
		r.Limits[v1.ResourceCPU] = resource.MustParse(resources.cpuLimit)
	}
	if resources.memoryLimit != "" {
		r.Limits[v1.ResourceMemory] = resource.MustParse(resources.memoryLimit)
	}
	if resources.cpuRequest != "" {
		r.Requests[v1.ResourceCPU] = resource.MustParse(resources.cpuRequest)
	}
	if resources.memoryRequest != "" {
		r.Requests[v1.ResourceMemory] = resource.MustParse(resources.memoryRequest)
	}
	if resources.cpuOverhead != "" {
		overhead[v1.ResourceCPU] = resource.MustParse(resources.cpuOverhead)
	}
	if resources.memoryOverhead != "" {
		overhead[v1.ResourceMemory] = resource.MustParse(resources.memoryOverhead)
	}

	return &v1.Pod{
		Spec: v1.PodSpec{
			Containers: []v1.Container{
				{
					Name:      cname,
					Resources: r,
				},
			},
			InitContainers: []v1.Container{
				{
					Name:      "init-" + cname,
					Resources: r,
				},
			},
			Overhead: overhead,
		},
	}
}

func TestPodResourceLimitsWithSharedDRAClaims(t *testing.T) {
	testPod := &v1.Pod{
		Spec: v1.PodSpec{
			Containers: []v1.Container{
				{
					Name: "c1",
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("2Gi"),
						},
					},
				},
				{
					Name: "c2",
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("2Gi"),
						},
					},
				},
			},
		},
		Status: v1.PodStatus{
			ContainerStatuses: []v1.ContainerStatus{
				{
					Name: "c1",
					Resources: &v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("5Gi"), // 2Gi Spec + 3Gi DRA
						},
					},
				},
				{
					Name: "c2",
					Resources: &v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("5Gi"), // 2Gi Spec + 3Gi DRA
						},
					},
				},
			},
			ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("6Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("6Gi")},
				},
				{
					ContainerName: "c1",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("3Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("3Gi")},
				},
				{
					ContainerName: "c2",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("3Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("3Gi")},
				},
			},
		},
	}

	// 1. Without UseStatusResources:
	// Spec aggregate = 2Gi (c1) + 2Gi (c2) = 4Gi.
	// Unique DRA overhead = 2 containers * 3Gi = 6Gi.
	// Expected limits = 4Gi + 6Gi = 10Gi.
	limitsNoStatus := PodLimits(testPod, PodResourcesOptions{
		UseExtraNodeAllocatableResources: true,
		UseStatusResources:               false,
	})
	expectedNoStatus := v1.ResourceList{
		v1.ResourceMemory: resource.MustParse("10Gi"),
	}
	if diff := diff.Diff(expectedNoStatus, limitsNoStatus); diff != "" {
		t.Errorf("PodLimits without status mismatch (-want +got):\n%s", diff)
	}

	// 2. With UseStatusResources (no resize transition):
	// Pod status resources limit = 10Gi (deduplicated sum populated by Kubelet status generator).
	// Expected limits = max(Spec + DRA: 10Gi, status.Resources.Limits: 10Gi) = 10Gi.
	testPodWithStatus := testPod.DeepCopy()
	testPodWithStatus.Status.Resources = &v1.ResourceRequirements{
		Limits: v1.ResourceList{
			v1.ResourceMemory: resource.MustParse("10Gi"),
		},
	}
	limitsWithStatus := PodLimits(testPodWithStatus, PodResourcesOptions{
		UseExtraNodeAllocatableResources:               true,
		UseStatusResources:                             true,
		InPlacePodLevelResourcesVerticalScalingEnabled: true,
	})
	expectedWithStatus := v1.ResourceList{
		v1.ResourceMemory: resource.MustParse("10Gi"),
	}
	if diff := diff.Diff(expectedWithStatus, limitsWithStatus); diff != "" {
		t.Errorf("PodLimits with status mismatch (-want +got):\n%s", diff)
	}

	// 3. With UseStatusResources (concurrent resize transition: c1 limit resize up 2Gi -> 3Gi):
	// Spec aggregate = 3Gi (c1) + 2Gi (c2) = 5Gi.
	// Unique DRA overhead = 6Gi.
	// Baseline limit = 5Gi + 6Gi = 11Gi.
	// status limits (populated by Kubelet) = 10Gi.
	// Expected limits = max(11Gi, 10Gi) = 11Gi.
	testPodResize := testPod.DeepCopy()
	testPodResize.Spec.Containers[0].Resources.Limits[v1.ResourceMemory] = resource.MustParse("3Gi")
	testPodResize.Status.Resources = &v1.ResourceRequirements{
		Limits: v1.ResourceList{
			v1.ResourceMemory: resource.MustParse("10Gi"),
		},
	}
	limitsResize := PodLimits(testPodResize, PodResourcesOptions{
		UseExtraNodeAllocatableResources:               true,
		UseStatusResources:                             true,
		InPlacePodLevelResourcesVerticalScalingEnabled: true,
	})
	expectedResize := v1.ResourceList{
		v1.ResourceMemory: resource.MustParse("11Gi"),
	}
	if diff := diff.Diff(expectedResize, limitsResize); diff != "" {
		t.Errorf("PodLimits resize mismatch (-want +got):\n%s", diff)
	}
}

func TestPodResourceRequestsWithSharedDRAClaims(t *testing.T) {
	testPod := &v1.Pod{
		Spec: v1.PodSpec{
			Containers: []v1.Container{
				{
					Name: "c1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("2Gi"),
						},
						Claims: []v1.ResourceClaim{
							{Name: "shared-claim-ref"},
						},
					},
				},
				{
					Name: "c2",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("2Gi"),
						},
						Claims: []v1.ResourceClaim{
							{Name: "shared-claim-ref"},
						},
					},
				},
			},
			ResourceClaims: []v1.PodResourceClaim{
				{
					Name:              "shared-claim-ref",
					ResourceClaimName: new("shared-claim"),
				},
			},
		},
		Status: v1.PodStatus{
			ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("6Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("6Gi")},
				},
				{
					ContainerName: "c1",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("3Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("3Gi")},
				},
				{
					ContainerName: "c2",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("3Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("3Gi")},
				},
			},
		},
	}

	// 1. Without UseStatusResources:
	// Spec aggregate = 2Gi (c1) + 2Gi (c2) = 4Gi.
	// Unique DRA overhead = 2 containers * 3Gi = 6Gi.
	// Expected requests = 4Gi + 6Gi = 10Gi.
	requestsNoStatus := PodRequests(testPod, PodResourcesOptions{
		UseExtraNodeAllocatableResources: true,
		UseStatusResources:               false,
	})
	expectedNoStatus := v1.ResourceList{
		v1.ResourceMemory: resource.MustParse("10Gi"),
	}
	if diff := diff.Diff(expectedNoStatus, requestsNoStatus); diff != "" {
		t.Errorf("PodRequests without status mismatch (-want +got):\n%s", diff)
	}

	// 2. With UseStatusResources (no resize transition):
	// Pod status resources requests = 10Gi (deduplicated sum populated by Kubelet status generator).
	// Expected requests = max(Spec + DRA: 10Gi, status.Resources.Requests: 10Gi) = 10Gi.
	testPodWithStatus := testPod.DeepCopy()
	testPodWithStatus.Status.Resources = &v1.ResourceRequirements{
		Requests: v1.ResourceList{
			v1.ResourceMemory: resource.MustParse("10Gi"),
		},
	}
	testPodWithStatus.Status.AllocatedResources = v1.ResourceList{
		v1.ResourceMemory: resource.MustParse("10Gi"),
	}
	requestsWithStatus := PodRequests(testPodWithStatus, PodResourcesOptions{
		UseExtraNodeAllocatableResources:               true,
		UseStatusResources:                             true,
		InPlacePodLevelResourcesVerticalScalingEnabled: true,
	})
	expectedWithStatus := v1.ResourceList{
		v1.ResourceMemory: resource.MustParse("10Gi"),
	}
	if diff := diff.Diff(expectedWithStatus, requestsWithStatus); diff != "" {
		t.Errorf("PodRequests with status mismatch (-want +got):\n%s", diff)
	}

	// 3. With UseStatusResources (concurrent resize transition: c1 requests resize up 2Gi -> 3Gi):
	// Spec aggregate = 3Gi (c1) + 2Gi (c2) = 5Gi.
	// Unique DRA overhead = 6Gi.
	// Baseline requests = 5Gi + 6Gi = 11Gi.
	// status requests (populated by Kubelet) = 10Gi.
	// Expected requests = max(11Gi, 10Gi) = 11Gi.
	testPodResize := testPod.DeepCopy()
	testPodResize.Spec.Containers[0].Resources.Requests[v1.ResourceMemory] = resource.MustParse("3Gi")
	testPodResize.Status.Resources = &v1.ResourceRequirements{
		Requests: v1.ResourceList{
			v1.ResourceMemory: resource.MustParse("10Gi"),
		},
	}
	testPodResize.Status.AllocatedResources = v1.ResourceList{
		v1.ResourceMemory: resource.MustParse("10Gi"),
	}
	requestsResize := PodRequests(testPodResize, PodResourcesOptions{
		UseExtraNodeAllocatableResources:               true,
		UseStatusResources:                             true,
		InPlacePodLevelResourcesVerticalScalingEnabled: true,
	})
	expectedResize := v1.ResourceList{
		v1.ResourceMemory: resource.MustParse("11Gi"),
	}
	if diff := diff.Diff(expectedResize, requestsResize); diff != "" {
		t.Errorf("PodRequests resize mismatch (-want +got):\n%s", diff)
	}
}

func populatePodStatusResourcesForTest(pod *v1.Pod) {
	if pod.Status.Resources != nil {
		return
	}

	pod.Status.Resources = &v1.ResourceRequirements{
		Requests: make(v1.ResourceList),
		Limits:   make(v1.ResourceList),
	}
	pod.Status.AllocatedResources = make(v1.ResourceList)

	for _, cs := range pod.Status.ContainerStatuses {
		if cs.Resources != nil {
			addResourceList(pod.Status.Resources.Requests, cs.Resources.Requests)
			addResourceList(pod.Status.Resources.Limits, cs.Resources.Limits)
		}
		if len(cs.AllocatedResources) > 0 {
			addResourceList(pod.Status.AllocatedResources, cs.AllocatedResources)
		}
	}
	for _, cs := range pod.Status.InitContainerStatuses {
		if cs.Resources != nil {
			addResourceList(pod.Status.Resources.Requests, cs.Resources.Requests)
			addResourceList(pod.Status.Resources.Limits, cs.Resources.Limits)
		}
		if len(cs.AllocatedResources) > 0 {
			addResourceList(pod.Status.AllocatedResources, cs.AllocatedResources)
		}
	}
}

func TestGetExtraNodeAllocatableResourcesLimits(t *testing.T) {
	testCases := []struct {
		description   string
		pod           *v1.Pod
		containerName string
		expected      v1.ResourceList
	}{
		{
			description:   "no claims",
			containerName: "c1",
			pod: &v1.Pod{
				Status: v1.PodStatus{},
			},
			expected: make(v1.ResourceList),
		},
		{
			description:   "unreferenced claims",
			containerName: "c1",
			pod: &v1.Pod{
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
						},
						{
							ContainerName: "c2",
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
						},
					},
				},
			},
			expected: make(v1.ResourceList),
		},
		{
			description:   "referenced direct claims",
			containerName: "c1",
			pod: &v1.Pod{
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
			expected: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("2"),
			},
		},
		{
			description:   "referenced overhead claim PerPod only",
			containerName: "c1",
			pod: &v1.Pod{
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("3Gi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("3Gi")},
						},
						{
							ContainerName: "c1",
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("3Gi")},
						},
					},
				},
			},
			expected: v1.ResourceList{
				v1.ResourceMemory: resource.MustParse("3Gi"),
			},
		},
		{
			description:   "referenced overhead claim PerContainer only",
			containerName: "c1",
			pod: &v1.Pod{
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
						},
						{
							ContainerName: "c1",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
						},
					},
				},
			},
			expected: v1.ResourceList{
				v1.ResourceMemory: resource.MustParse("1Gi"),
			},
		},
		{
			description:   "referenced overhead claim both PerPod and PerContainer",
			containerName: "c1",
			pod: &v1.Pod{
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("4Gi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("4Gi")},
						},
						{
							ContainerName: "c1",
							Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
							Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("4Gi")},
						},
					},
				},
			},
			expected: v1.ResourceList{
				v1.ResourceMemory: resource.MustParse("4Gi"),
			},
		},
		{
			description:   "referenced claim with both mapping and overhead",
			containerName: "c1",
			pod: &v1.Pod{
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("3500m")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("3500m")},
						},
						{
							ContainerName: "c1",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("500m")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("3500m")},
						},
					},
				},
			},
			expected: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("3500m"),
			},
		},
		{
			description:   "multiple claims referenced by same container",
			containerName: "c1",
			pod: &v1.Pod{
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("2Gi")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("2Gi")},
						},
						{
							ContainerName: "c1",
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("2Gi")},
						},
					},
				},
			},
			expected: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("1"),
				v1.ResourceMemory: resource.MustParse("2Gi"),
			},
		},
		{
			description:   "multiple claims aggregating same resource type",
			containerName: "c1",
			pod: &v1.Pod{
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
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
				},
			},
			expected: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("3"),
			},
		},
		{
			description:   "empty container name returns the pod level entry",
			containerName: "",
			pod: &v1.Pod{
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("3")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("3")},
						},
						{
							ContainerName: "c1",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
						},
					},
				},
			},
			expected: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("3"),
			},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.description, func(t *testing.T) {
			res := GetExtraNodeAllocatableResourcesLimits(tc.pod, tc.containerName)
			if !equality.Semantic.DeepEqual(res, tc.expected) {
				t.Errorf("expected=%v, got=%v", tc.expected, res)
			}
		})
	}
}

func TestGetPodScopedExtraNodeAllocatableResourcesRequests(t *testing.T) {
	// c1 and c2 use one device: 300m mapping, 50m perPod and 25m perContainer overhead.
	sharedDevicePod := &v1.Pod{
		Spec: v1.PodSpec{Containers: []v1.Container{{Name: "c1"}, {Name: "c2"}}},
		Status: v1.PodStatus{
			ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("400m")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("400m")},
				},
				{
					ContainerName: "c1",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("25m")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("375m")},
				},
				{
					ContainerName: "c2",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("25m")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("375m")},
				},
			},
		},
	}
	// c1 uses a device with 2 cpus mapping, c2 a device with 1 cpu mapping.
	separateDevicesPod := &v1.Pod{
		Spec: v1.PodSpec{Containers: []v1.Container{{Name: "c1"}, {Name: "c2"}}},
		Status: v1.PodStatus{
			ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("3")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("3")},
				},
				{
					ContainerName: "c1",
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
				},
				{
					ContainerName: "c2",
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
				},
			},
		},
	}
	// The init container's 1 cpu perContainer overhead is its peak, so the pod level entry has 1 cpu
	// for the container entries and 2 cpus mapping of c1's device.
	initContainerPod := &v1.Pod{
		Spec: v1.PodSpec{
			InitContainers: []v1.Container{{Name: "init1"}},
			Containers:     []v1.Container{{Name: "c1"}},
		},
		Status: v1.PodStatus{
			ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("3")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("3")},
				},
				{
					ContainerName: "init1",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
				},
				{
					ContainerName: "c1",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("500m")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("2500m")},
				},
			},
		},
	}

	testCases := []struct {
		description   string
		pod           *v1.Pod
		containerName string
		expected      v1.ResourceList
	}{
		{
			description: "no entries",
			pod:         &v1.Pod{},
			expected:    v1.ResourceList{},
		},
		{
			description: "device shared by two containers, pod",
			pod:         sharedDevicePod,
			expected:    v1.ResourceList{v1.ResourceCPU: resource.MustParse("350m")},
		},
		{
			description:   "device shared by two containers, container",
			pod:           sharedDevicePod,
			containerName: "c1",
			expected:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("350m")},
		},
		{
			description: "separate devices, pod",
			pod:         separateDevicesPod,
			expected:    v1.ResourceList{v1.ResourceCPU: resource.MustParse("3")},
		},
		{
			description:   "separate devices, container",
			pod:           separateDevicesPod,
			containerName: "c2",
			expected:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
		},
		{
			description:   "container without an entry",
			pod:           separateDevicesPod,
			containerName: "c3",
			expected:      v1.ResourceList{},
		},
		{
			description: "non-restartable init container entry does not count",
			pod:         initContainerPod,
			expected:    v1.ResourceList{v1.ResourceCPU: resource.MustParse("2500m")},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.description, func(t *testing.T) {
			res := GetPodScopedExtraNodeAllocatableResourcesRequests(tc.pod, tc.containerName)
			if !equality.Semantic.DeepEqual(res, tc.expected) {
				t.Errorf("expected=%v, got=%v", tc.expected, res)
			}
		})
	}
}

func TestAggregateContainerRequestsFromSource(t *testing.T) {
	restartAlways := v1.ContainerRestartPolicyAlways
	memory := func(quantity string) v1.ResourceList {
		return v1.ResourceList{v1.ResourceMemory: resource.MustParse(quantity)}
	}
	testCases := []struct {
		description    string
		initContainers []v1.Container
		containers     []v1.Container
		source         map[string]v1.ResourceList
		expected       v1.ResourceList
	}{
		{
			description: "containers without an entry count as zero",
			containers:  []v1.Container{{Name: "c1"}, {Name: "c2"}},
			source:      map[string]v1.ResourceList{"c1": memory("1Gi")},
			expected:    memory("1Gi"),
		},
		{
			description: "spec requests are not used",
			containers:  []v1.Container{{Name: "c1", Resources: v1.ResourceRequirements{Requests: memory("4Gi")}}},
			source:      map[string]v1.ResourceList{"c1": memory("1Gi")},
			expected:    memory("1Gi"),
		},
		{
			description:    "regular containers and sidecars add up",
			initContainers: []v1.Container{{Name: "s1", RestartPolicy: &restartAlways}},
			containers:     []v1.Container{{Name: "c1"}, {Name: "c2"}},
			source:         map[string]v1.ResourceList{"s1": memory("512Mi"), "c1": memory("1Gi"), "c2": memory("1Gi")},
			expected:       memory("2560Mi"),
		},
		{
			description:    "init containers count one at a time, at their peak",
			initContainers: []v1.Container{{Name: "ic1"}, {Name: "ic2"}},
			containers:     []v1.Container{{Name: "c1"}},
			source:         map[string]v1.ResourceList{"ic1": memory("2Gi"), "ic2": memory("2Gi"), "c1": memory("1Gi")},
			expected:       memory("2Gi"), // max(2Gi, 2Gi, 1Gi)
		},
		{
			description:    "init container counts with the sidecars started before it",
			initContainers: []v1.Container{{Name: "s1", RestartPolicy: &restartAlways}, {Name: "ic1"}},
			containers:     []v1.Container{{Name: "c1"}},
			source:         map[string]v1.ResourceList{"s1": memory("1Gi"), "ic1": memory("2Gi"), "c1": memory("1Gi")},
			expected:       memory("3Gi"), // max(1Gi + 2Gi, 1Gi + 1Gi)
		},
		{
			description:    "init container does not count with the sidecars started after it",
			initContainers: []v1.Container{{Name: "ic1"}, {Name: "s1", RestartPolicy: &restartAlways}},
			containers:     []v1.Container{{Name: "c1"}},
			source:         map[string]v1.ResourceList{"ic1": memory("2Gi"), "s1": memory("1Gi"), "c1": memory("512Mi")},
			expected:       memory("2Gi"), // max(2Gi, 1Gi + 512Mi)
		},
	}

	for _, tc := range testCases {
		t.Run(tc.description, func(t *testing.T) {
			pod := &v1.Pod{Spec: v1.PodSpec{InitContainers: tc.initContainers, Containers: tc.containers}}
			res := AggregateContainerRequestsFromSource(pod, tc.source)
			if !equality.Semantic.DeepEqual(res, tc.expected) {
				t.Errorf("expected=%v, got=%v", tc.expected, res)
			}
		})
	}
}

func TestPodRequestsAndLimitsVerticalScalingWrappers(t *testing.T) {
	cases := []struct {
		name             string
		pod              *v1.Pod
		opts             PodResourcesOptions
		expectedRequests v1.ResourceList
		expectedLimits   v1.ResourceList
	}{
		{
			name: "pod level requests/limits with PLR vertical scaling enabled and status populated",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
						Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("4")},
					},
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
								Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
							},
						},
					},
				},
				Status: v1.PodStatus{
					AllocatedResources: v1.ResourceList{v1.ResourceCPU: resource.MustParse("3")},
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("3.5")},
						Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("5")},
					},
				},
			},
			opts: PodResourcesOptions{
				UseStatusResources: true,
				InPlacePodLevelResourcesVerticalScalingEnabled: true,
			},
			expectedRequests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("3.5")},
			expectedLimits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("5")},
		},
		{
			name: "pod level requests/limits with PLR vertical scaling enabled, status.resources nil, status.allocatedResources set",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
						Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("4")},
					},
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
								Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
							},
						},
					},
				},
				Status: v1.PodStatus{
					AllocatedResources: v1.ResourceList{v1.ResourceCPU: resource.MustParse("3")},
				},
			},
			opts: PodResourcesOptions{
				UseStatusResources: true,
				InPlacePodLevelResourcesVerticalScalingEnabled: true,
			},
			expectedRequests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("3")},
			expectedLimits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("4")},
		},
		{
			name: "pod level requests/limits with PLR vertical scaling enabled and infeasible resize",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("10")},
						Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("20")},
					},
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
								Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
							},
						},
					},
				},
				Status: v1.PodStatus{
					Conditions: []v1.PodCondition{
						{
							Type:   v1.PodResizePending,
							Status: v1.ConditionTrue,
							Reason: v1.PodReasonInfeasible,
						},
					},
					AllocatedResources: v1.ResourceList{v1.ResourceCPU: resource.MustParse("3")},
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("4")},
						Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("8")},
					},
				},
			},
			opts: PodResourcesOptions{
				UseStatusResources: true,
				InPlacePodLevelResourcesVerticalScalingEnabled: true,
			},
			expectedRequests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("4")},
			expectedLimits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("8")},
		},
		{
			name: "container limits aggregation with infeasible resize",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Limits: v1.ResourceList{v1.ResourceCPU: resource.MustParse("10")},
							},
						},
					},
				},
				Status: v1.PodStatus{
					Conditions: []v1.PodCondition{
						{
							Type:   v1.PodResizePending,
							Status: v1.ConditionTrue,
							Reason: v1.PodReasonInfeasible,
						},
					},
					ContainerStatuses: []v1.ContainerStatus{
						{
							Name: "c1",
							Resources: &v1.ResourceRequirements{
								Limits: v1.ResourceList{v1.ResourceCPU: resource.MustParse("6")},
							},
						},
					},
				},
			},
			opts: PodResourcesOptions{
				UseStatusResources: true,
			},
			expectedRequests: v1.ResourceList{},
			expectedLimits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("6")},
		},
		{
			name: "non missing container requests applied to init container",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					InitContainers: []v1.Container{
						{
							Name: "i1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
							},
						},
					},
				},
			},
			opts: PodResourcesOptions{
				NonMissingContainerRequests: v1.ResourceList{
					v1.ResourceMemory: resource.MustParse("100Mi"),
				},
			},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("1"),
				v1.ResourceMemory: resource.MustParse("100Mi"),
			},
			expectedLimits: v1.ResourceList{},
		},
		{
			name: "non missing container requests applied to regular container",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
							},
						},
					},
				},
			},
			opts: PodResourcesOptions{
				NonMissingContainerRequests: v1.ResourceList{
					v1.ResourceMemory: resource.MustParse("100Mi"),
				},
			},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("1"),
				v1.ResourceMemory: resource.MustParse("100Mi"),
			},
			expectedLimits: v1.ResourceList{},
		},
		{
			name: "pod level requests/limits with PLR vertical scaling enabled, overhead set, and status populated",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Overhead: v1.ResourceList{
						v1.ResourceCPU:    resource.MustParse("1"),
						v1.ResourceMemory: resource.MustParse("500Mi"),
					},
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("2"),
							v1.ResourceMemory: resource.MustParse("2Gi"),
						},
						Limits: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("4"),
							v1.ResourceMemory: resource.MustParse("4Gi"),
						},
					},
				},
				Status: v1.PodStatus{
					AllocatedResources: v1.ResourceList{
						v1.ResourceCPU:    resource.MustParse("3"),
						v1.ResourceMemory: resource.MustParse("2.5Gi"),
					},
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("3"),
							v1.ResourceMemory: resource.MustParse("2.5Gi"),
						},
						Limits: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("5"),
							v1.ResourceMemory: resource.MustParse("4.5Gi"),
						},
					},
				},
			},
			opts: PodResourcesOptions{
				UseStatusResources: true,
				InPlacePodLevelResourcesVerticalScalingEnabled: true,
			},
			expectedRequests: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("3"),
				v1.ResourceMemory: resource.MustParse("2.5Gi"),
			},
			expectedLimits: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("5"),
				v1.ResourceMemory: resource.MustParse("4.5Gi"),
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			gotReqs := PodRequests(tc.pod, tc.opts)
			if !equality.Semantic.DeepEqual(gotReqs, tc.expectedRequests) {
				t.Errorf("PodRequests() mismatch (-want +got):\n%s", diff.Diff(tc.expectedRequests, gotReqs))
			}
			gotLimits := PodLimits(tc.pod, tc.opts)
			if !equality.Semantic.DeepEqual(gotLimits, tc.expectedLimits) {
				t.Errorf("PodLimits() mismatch (-want +got):\n%s", diff.Diff(tc.expectedLimits, gotLimits))
			}
		})
	}
}

func TestResizeConditionsAndSupportedResources(t *testing.T) {
	pod := &v1.Pod{
		Status: v1.PodStatus{
			Conditions: []v1.PodCondition{
				{
					Type:   v1.PodResizePending,
					Status: v1.ConditionTrue,
					Reason: v1.PodReasonDeferred,
				},
			},
		},
	}
	if !IsPodResizeDeferred(pod) {
		t.Errorf("expected IsPodResizeDeferred to be true")
	}
	if IsPodResizeInfeasible(pod) {
		t.Errorf("expected IsPodResizeInfeasible to be false")
	}
	pod.Status.Conditions[0].Reason = "Other"
	if IsPodResizeDeferred(pod) {
		t.Errorf("expected IsPodResizeDeferred to be false")
	}

	if !SupportedPodLevelResources().Has(v1.ResourceCPU) {
		t.Errorf("expected SupportedPodLevelResources to contain CPU")
	}
}

func TestPodResourcesRunningRemovedContainers(t *testing.T) {
	resources := func(cpu, memory string) v1.ResourceList {
		return v1.ResourceList{v1.ResourceCPU: resource.MustParse(cpu), v1.ResourceMemory: resource.MustParse(memory)}
	}
	running := v1.ContainerState{Running: &v1.ContainerStateRunning{}}
	newPod := func(removed ...v1.ContainerStatus) *v1.Pod {
		return &v1.Pod{
			Spec: v1.PodSpec{
				Containers: []v1.Container{{
					Name:      "c",
					Resources: v1.ResourceRequirements{Requests: resources("1", "1Gi"), Limits: resources("2", "2Gi")},
				}},
			},
			Status: v1.PodStatus{
				ContainerStatuses: append([]v1.ContainerStatus{{Name: "c", State: running}}, removed...),
			},
		}
	}
	removedStatus := func(state v1.ContainerState, limits v1.ResourceList) v1.ContainerStatus {
		return v1.ContainerStatus{
			Name:      "removed",
			State:     state,
			Resources: &v1.ResourceRequirements{Requests: resources("500m", "512Mi"), Limits: limits},
		}
	}
	useStatus := PodResourcesOptions{UseStatusResources: true}
	// The scheduler wrote the entries from the spec before "removed" was removed.
	memory := func(quantity string) v1.ResourceList {
		return v1.ResourceList{v1.ResourceMemory: resource.MustParse(quantity)}
	}
	removedOverhead := []v1.ExtraNodeAllocatableResource{
		{Requests: memory("512Mi"), Limits: memory("512Mi")},
		{ContainerName: "removed", Requests: memory("512Mi"), Limits: memory("512Mi")},
	}

	cases := []struct {
		name             string
		pod              *v1.Pod
		opts             PodResourcesOptions
		expectedRequests v1.ResourceList
		expectedLimits   v1.ResourceList
	}{
		{
			name:             "running removed container is counted",
			pod:              newPod(removedStatus(running, resources("1", "1Gi"))),
			opts:             useStatus,
			expectedRequests: resources("1500m", "1536Mi"),
			expectedLimits:   resources("3", "3Gi"),
		},
		{
			name: "terminated removed container is not counted",
			pod: newPod(removedStatus(v1.ContainerState{Terminated: &v1.ContainerStateTerminated{}},
				resources("1", "1Gi"))),
			opts:             useStatus,
			expectedRequests: resources("1", "1Gi"),
			expectedLimits:   resources("2", "2Gi"),
		},
		{
			name:             "waiting removed container is not counted",
			pod:              newPod(removedStatus(v1.ContainerState{Waiting: &v1.ContainerStateWaiting{}}, resources("1", "1Gi"))),
			opts:             useStatus,
			expectedRequests: resources("1", "1Gi"),
			expectedLimits:   resources("2", "2Gi"),
		},
		{
			name:             "running removed container is not counted without UseStatusResources",
			pod:              newPod(removedStatus(running, resources("1", "1Gi"))),
			opts:             PodResourcesOptions{},
			expectedRequests: resources("1", "1Gi"),
			expectedLimits:   resources("2", "2Gi"),
		},
		{
			name: "per-container DRA overhead of a running removed container is counted",
			pod: func() *v1.Pod {
				pod := newPod(removedStatus(running, resources("1", "1Gi")))
				pod.Status.ContainerStatuses[1].Resources.Requests = resources("500m", "64Mi")
				pod.Status.ExtraNodeAllocatableResources = removedOverhead
				return pod
			}(),
			opts:             PodResourcesOptions{UseStatusResources: true, UseExtraNodeAllocatableResources: true},
			expectedRequests: resources("1500m", "1536Mi"),
			expectedLimits:   resources("3", "3Gi"),
		},
		{
			// The pod entry is written once by the scheduler, so it still has the overhead.
			name: "per-container DRA overhead of a terminated removed container stays in the pod entry",
			pod: func() *v1.Pod {
				pod := newPod(removedStatus(v1.ContainerState{Terminated: &v1.ContainerStateTerminated{}}, resources("1", "1Gi")))
				pod.Status.ExtraNodeAllocatableResources = removedOverhead
				return pod
			}(),
			opts:             PodResourcesOptions{UseStatusResources: true, UseExtraNodeAllocatableResources: true},
			expectedRequests: resources("1", "1536Mi"),
			expectedLimits:   resources("2", "2560Mi"),
		},
		{
			name: "pod-level resources override running removed containers",
			pod: func() *v1.Pod {
				pod := newPod(removedStatus(running, resources("1", "1Gi")))
				pod.Spec.Resources = &v1.ResourceRequirements{Requests: resources("2", "2Gi"), Limits: resources("4", "4Gi")}
				return pod
			}(),
			opts:             useStatus,
			expectedRequests: resources("2", "2Gi"),
			expectedLimits:   resources("4", "4Gi"),
		},
		{
			name: "pod-level status resources are used as reported",
			pod: func() *v1.Pod {
				pod := newPod(removedStatus(running, resources("1", "1Gi")))
				pod.Status.AllocatedResources = resources("1", "1Gi")
				pod.Status.Resources = &v1.ResourceRequirements{Requests: resources("1200m", "1Gi"), Limits: resources("2", "2Gi")}
				return pod
			}(),
			opts: PodResourcesOptions{
				UseStatusResources: true,
				InPlacePodLevelResourcesVerticalScalingEnabled: true,
			},
			expectedRequests: resources("1200m", "1Gi"),
			expectedLimits:   resources("2", "2Gi"),
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if requests := PodRequests(tc.pod, tc.opts); !equality.Semantic.DeepEqual(tc.expectedRequests, requests) {
				t.Errorf("unexpected requests: %s", diff.Diff(tc.expectedRequests, requests))
			}
			if limits := PodLimits(tc.pod, tc.opts); !equality.Semantic.DeepEqual(tc.expectedLimits, limits) {
				t.Errorf("unexpected limits: %s", diff.Diff(tc.expectedLimits, limits))
			}
		})
	}
}

func TestContainerStatusPairs(t *testing.T) {
	containers := func(names ...string) []v1.Container {
		var cs []v1.Container
		for _, n := range names {
			cs = append(cs, v1.Container{Name: n})
		}
		return cs
	}
	statuses := func(names ...string) []v1.ContainerStatus {
		var ss []v1.ContainerStatus
		for _, n := range names {
			ss = append(ss, v1.ContainerStatus{Name: n, State: v1.ContainerState{Running: &v1.ContainerStateRunning{}}})
		}
		return ss
	}
	cases := []struct {
		name       string
		containers []v1.Container
		statuses   []v1.ContainerStatus
		expected   []string
	}{
		{
			name:       "statuses in a different order",
			containers: containers("a", "b", "c"),
			statuses:   statuses("c", "a", "b"),
			expected:   []string{"a/a", "b/b", "c/c"},
		},
		{
			name:       "containers without statuses",
			containers: containers("a", "b"),
			statuses:   statuses("b"),
			expected:   []string{"a/", "b/b"},
		},
		{
			name:       "statuses without containers",
			containers: containers("a", "c"),
			statuses:   statuses("a", "b", "c", "d"),
			expected:   []string{"a/a", "c/c", "/b", "/d"},
		},
		{
			name:       "statuses of containers that aren't running and match no container",
			containers: containers("a"),
			statuses: func() []v1.ContainerStatus {
				ss := statuses("a", "b", "c", "d")
				ss[1].State = v1.ContainerState{Terminated: &v1.ContainerStateTerminated{}}
				ss[2].State = v1.ContainerState{Waiting: &v1.ContainerStateWaiting{}}
				return ss
			}(),
			expected: []string{"a/a", "/d"},
		},
		{
			name:     "no containers",
			statuses: statuses("a"),
			expected: []string{"/a"},
		},
		{
			name:       "no statuses",
			containers: containers("a"),
			expected:   []string{"a/"},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var actual []string
			for pair := range containerStatusPairs(tc.containers, tc.statuses) {
				var c, s string
				if pair.container != nil {
					c = pair.container.Name
				}
				if pair.status != nil {
					s = pair.status.Name
				}
				actual = append(actual, c+"/"+s)
			}
			if !equality.Semantic.DeepEqual(tc.expected, actual) {
				t.Errorf("unexpected pairs: %s", diff.Diff(tc.expected, actual))
			}
		})
	}

	cs, ss := containers("a", "b", "c"), statuses("c", "b", "d")
	allocs := testing.AllocsPerRun(100, func() {
		for pair := range containerStatusPairs(cs, ss) {
			_ = pair
		}
	})
	if allocs != 0 {
		t.Errorf("expected no allocations, got %v", allocs)
	}
}

func TestLimitOnlyResources(t *testing.T) {
	for _, res := range []v1.ResourceName{v1.ResourceSwap} {
		if !IsLimitOnlyResource(res) {
			t.Errorf("expected IsLimitOnlyResource(%q) to be true", res)
		}
		if IsSupportedPodLevelResource(res) {
			t.Errorf("expected IsSupportedPodLevelResource(%q) to be false (disjoint from limitOnlyResources)", res)
		}
	}

	podWithOnlySwapLimits := &v1.Pod{
		Spec: v1.PodSpec{
			Resources: &v1.ResourceRequirements{
				Limits: v1.ResourceList{
					v1.ResourceSwap: resource.MustParse("2Gi"),
				},
			},
			InitContainers: []v1.Container{
				{
					Name: "init-1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("50m"),
							v1.ResourceMemory: resource.MustParse("128Mi"),
						},
						Limits: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("50m"),
							v1.ResourceMemory: resource.MustParse("128Mi"),
							v1.ResourceSwap:   resource.MustParse("512Mi"),
						},
					},
				},
			},
			Containers: []v1.Container{
				{
					Name: "c1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("100m"),
							v1.ResourceMemory: resource.MustParse("256Mi"),
						},
						Limits: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("100m"),
							v1.ResourceMemory: resource.MustParse("256Mi"),
							v1.ResourceSwap:   resource.MustParse("1Gi"),
						},
					},
				},
			},
		},
	}

	if IsPodLevelResourcesSet(podWithOnlySwapLimits) {
		t.Errorf("expected IsPodLevelResourcesSet to be false when only limitOnlyResources are set on pod.Spec.Resources")
	}
	if IsPodLevelLimitsSet(podWithOnlySwapLimits) {
		t.Errorf("expected IsPodLevelLimitsSet to be false when only limitOnlyResources are set on pod.Spec.Resources.Limits")
	}

	gotReqs := PodRequests(podWithOnlySwapLimits, PodResourcesOptions{})
	wantReqs := v1.ResourceList{
		v1.ResourceCPU:    resource.MustParse("100m"),
		v1.ResourceMemory: resource.MustParse("256Mi"),
	}
	if !equality.Semantic.DeepEqual(gotReqs, wantReqs) {
		t.Errorf("PodRequests() mismatch (-want +got):\n%s", diff.Diff(wantReqs, gotReqs))
	}

	gotLimits := PodLimits(podWithOnlySwapLimits, PodResourcesOptions{})
	wantLimits := v1.ResourceList{
		v1.ResourceCPU:    resource.MustParse("100m"),
		v1.ResourceMemory: resource.MustParse("256Mi"),
	}
	if !equality.Semantic.DeepEqual(gotLimits, wantLimits) {
		t.Errorf("PodLimits() mismatch (-want +got):\n%s", diff.Diff(wantLimits, gotLimits))
	}
}

func TestPodRequestsAllocationsAndNonMissingEdgeCases(t *testing.T) {
	sidecarPolicy := v1.ContainerRestartPolicyAlways
	pod := &v1.Pod{
		Spec: v1.PodSpec{
			InitContainers: []v1.Container{
				{Name: "init-0"},
				{Name: "sidecar-1", RestartPolicy: &sidecarPolicy},
				{Name: "init-2"},
			},
			Containers: []v1.Container{
				{Name: "app-1"},
				{Name: "app-2"},
				{Name: "app-3", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("0")}}},
			},
		},
		Status: v1.PodStatus{
			ContainerStatuses: []v1.ContainerStatus{
				{Name: "app-1", AllocatedResources: v1.ResourceList{}},
			},
		},
	}
	opts := PodResourcesOptions{
		UseStatusResources: true,
		NonMissingContainerRequests: v1.ResourceList{
			v1.ResourceCPU:    resource.MustParse("100m"),
			v1.ResourceMemory: resource.MustParse("128Mi"),
		},
	}
	for limitOnly := range limitOnlyResources {
		opts.NonMissingContainerRequests[limitOnly] = resource.MustParse("1")
	}

	got := PodRequests(pod, opts)
	want := v1.ResourceList{
		v1.ResourceCPU:    resource.MustParse("300m"),
		v1.ResourceMemory: resource.MustParse("512Mi"),
	}
	if !equality.Semantic.DeepEqual(got, want) {
		t.Errorf("PodRequests() mismatch (-want +got):\n%s", diff.Diff(want, got))
	}

	// Verify SkipContainerLevelResources honors opts.Reuse with 0 allocations.
	reuseSkip := v1.ResourceList{v1.ResourceCPU: resource.MustParse("999m")}
	gotSkip := PodRequests(pod, PodResourcesOptions{
		SkipContainerLevelResources: true,
		Reuse:                       reuseSkip,
	})
	if len(gotSkip) != 0 {
		t.Errorf("expected empty ResourceList with SkipContainerLevelResources, got %v", gotSkip)
	}
	gotSkip[v1.ResourceCPU] = resource.MustParse("1m")
	if _, ok := reuseSkip[v1.ResourceCPU]; !ok {
		t.Errorf("expected PodRequests with SkipContainerLevelResources to return opts.Reuse map")
	}

	simplePod := &v1.Pod{
		Spec: v1.PodSpec{
			Containers: []v1.Container{
				{Name: "c1", Resources: v1.ResourceRequirements{Limits: v1.ResourceList{v1.ResourceCPU: resource.MustParse("200m"), v1.ResourceMemory: resource.MustParse("256Mi")}}},
				{Name: "c2", Resources: v1.ResourceRequirements{Limits: v1.ResourceList{v1.ResourceCPU: resource.MustParse("200m"), v1.ResourceMemory: resource.MustParse("256Mi")}}},
			},
		},
		Status: v1.PodStatus{
			ContainerStatuses: []v1.ContainerStatus{{Name: "c1"}},
		},
	}
	reuse := make(v1.ResourceList, 4)
	allocs := testing.AllocsPerRun(100, func() {
		o := opts
		o.Reuse = reuse
		_ = PodRequests(simplePod, o)
		_ = PodLimits(simplePod, PodResourcesOptions{UseStatusResources: true, Reuse: reuse})
		_ = PodRequests(simplePod, PodResourcesOptions{SkipContainerLevelResources: true, Reuse: reuse})
	})
	if allocs != 0 {
		t.Errorf("expected 0 allocations with Reuse, got %v", allocs)
	}
}

func BenchmarkPodRequests(b *testing.B) {
	sidecarPolicy := v1.ContainerRestartPolicyAlways
	pod := &v1.Pod{
		Spec: v1.PodSpec{
			InitContainers: []v1.Container{
				{
					Name: "init-1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("100m"),
							v1.ResourceMemory: resource.MustParse("128Mi"),
						},
					},
				},
				{
					Name:          "sidecar-1",
					RestartPolicy: &sidecarPolicy,
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("50m"),
							v1.ResourceMemory: resource.MustParse("64Mi"),
						},
					},
				},
			},
			Containers: []v1.Container{
				{
					Name: "app-1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("500m"),
							v1.ResourceMemory: resource.MustParse("512Mi"),
						},
					},
				},
				{
					Name: "app-2",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("250m"),
							v1.ResourceMemory: resource.MustParse("256Mi"),
						},
					},
				},
			},
			Overhead: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("50m"),
				v1.ResourceMemory: resource.MustParse("64Mi"),
			},
		},
	}

	b.Run("Default", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			reqs := PodRequests(pod, PodResourcesOptions{})
			if len(reqs) == 0 {
				b.Fatal("empty requests")
			}
		}
	})
	b.Run("WithNonMissingAndStatus", func(b *testing.B) {
		opts := PodResourcesOptions{
			UseStatusResources: true,
			NonMissingContainerRequests: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("100m"),
				v1.ResourceMemory: resource.MustParse("128Mi"),
			},
		}
		b.ReportAllocs()
		for b.Loop() {
			reqs := PodRequests(pod, opts)
			if len(reqs) == 0 {
				b.Fatal("empty requests")
			}
		}
	})
}
