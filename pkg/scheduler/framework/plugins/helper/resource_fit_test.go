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

package helper

import (
	"testing"

	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	"k8s.io/apimachinery/pkg/util/sets"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	"k8s.io/kubernetes/pkg/features"
	"k8s.io/kubernetes/pkg/scheduler/framework"
)

func TestPodInfoWithAllocatedResources(t *testing.T) {
	pod := &v1.Pod{
		Spec: v1.PodSpec{
			NodeName: "node1",
			Resources: &v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceCPU: resource.MustParse("200m"),
				},
			},
			InitContainers: []v1.Container{
				{
					Name: "init",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("300m"),
						},
					},
				},
			},
			Containers: []v1.Container{
				{
					Name: "app",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("400m"),
							v1.ResourceMemory: resource.MustParse("400Mi"),
						},
					},
				},
			},
		},
		Status: v1.PodStatus{
			// Status.AllocatedResources includes a memory entry not present in Spec.Resources.Requests.
			AllocatedResources: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("100m"),
				v1.ResourceMemory: resource.MustParse("999Mi"),
			},
			InitContainerStatuses: []v1.ContainerStatus{
				{
					Name: "init",
					AllocatedResources: v1.ResourceList{
						v1.ResourceCPU: resource.MustParse("50m"),
					},
				},
			},
			ContainerStatuses: []v1.ContainerStatus{
				{
					Name: "app",
					AllocatedResources: v1.ResourceList{
						v1.ResourceCPU:    resource.MustParse("75m"),
						v1.ResourceMemory: resource.MustParse("100Mi"),
					},
				},
			},
		},
	}

	pi, err := framework.NewPodInfo(pod)
	if err != nil {
		t.Fatal(err)
	}

	gotPI := podInfoWithAllocatedResources(pi)
	gotPod := gotPI.GetPod()

	if got := gotPod.Spec.Resources.Requests[v1.ResourceCPU]; !got.Equal(resource.MustParse("100m")) {
		t.Errorf("expected pod-level CPU request 100m, got %s", got.String())
	}
	if _, exists := gotPod.Spec.Resources.Requests[v1.ResourceMemory]; exists {
		t.Errorf("expected pod-level Requests not to gain keys absent from original Spec.Resources.Requests")
	}
	if got := gotPod.Spec.InitContainers[0].Resources.Requests[v1.ResourceCPU]; !got.Equal(resource.MustParse("50m")) {
		t.Errorf("expected init container CPU request 50m, got %s", got.String())
	}
	if got := gotPod.Spec.Containers[0].Resources.Requests[v1.ResourceCPU]; !got.Equal(resource.MustParse("75m")) {
		t.Errorf("expected app container CPU request 75m, got %s", got.String())
	}
	if orig := pi.GetPod().Spec.Resources.Requests[v1.ResourceCPU]; !orig.Equal(resource.MustParse("200m")) {
		t.Errorf("expected original PodInfo not to be mutated, got %s", orig.String())
	}

	t.Run("CalculateResource does not double-count Overhead with Status.Resources", func(t *testing.T) {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.PodLevelResources, true)
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodLevelResourcesVerticalScaling, true)

		mem100Mi := resource.MustParse("100Mi")
		mem150Mi := resource.MustParse("150Mi")
		mem200Mi := resource.MustParse("200Mi")
		mem250Mi := resource.MustParse("250Mi")
		mem300Mi := resource.MustParse("300Mi")
		mem50Mi := resource.MustParse("50Mi")

		for _, tc := range []struct {
			name    string
			pod     *v1.Pod
			wantCPU int64
			wantMem int64
		}{
			{
				name:    "container-level requests",
				wantCPU: 150,
				wantMem: mem150Mi.Value(),
				pod: &v1.Pod{
					Spec: v1.PodSpec{
						NodeName: "node1",
						Overhead: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("50m"),
							v1.ResourceMemory: mem50Mi,
						},
						Containers: []v1.Container{{
							Name: "app",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("300m"),
									v1.ResourceMemory: mem300Mi,
								},
							},
						}},
					},
					Status: v1.PodStatus{
						// Kubelet populates pod-level status aggregates with Overhead included.
						AllocatedResources: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("150m"),
							v1.ResourceMemory: mem150Mi,
						},
						Resources: &v1.ResourceRequirements{
							Requests: v1.ResourceList{
								v1.ResourceCPU:    resource.MustParse("150m"),
								v1.ResourceMemory: mem150Mi,
							},
						},
						ContainerStatuses: []v1.ContainerStatus{{
							Name: "app",
							AllocatedResources: v1.ResourceList{
								v1.ResourceCPU:    resource.MustParse("100m"),
								v1.ResourceMemory: mem100Mi,
							},
							Resources: &v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: mem100Mi,
								},
							},
						}},
					},
				},
			},
			{
				name:    "container-level requests with larger actual status requests",
				wantCPU: 250,
				wantMem: mem250Mi.Value(),
				pod: &v1.Pod{
					Spec: v1.PodSpec{
						NodeName: "node1",
						Overhead: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("50m"),
							v1.ResourceMemory: mem50Mi,
						},
						Containers: []v1.Container{{
							Name: "app",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("300m"),
									v1.ResourceMemory: mem300Mi,
								},
							},
						}},
					},
					Status: v1.PodStatus{
						AllocatedResources: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("150m"),
							v1.ResourceMemory: mem150Mi,
						},
						Resources: &v1.ResourceRequirements{
							Requests: v1.ResourceList{
								v1.ResourceCPU:    resource.MustParse("250m"),
								v1.ResourceMemory: mem250Mi,
							},
						},
						ContainerStatuses: []v1.ContainerStatus{{
							Name: "app",
							AllocatedResources: v1.ResourceList{
								v1.ResourceCPU:    resource.MustParse("100m"),
								v1.ResourceMemory: mem100Mi,
							},
							Resources: &v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("200m"),
									v1.ResourceMemory: mem200Mi,
								},
							},
						}},
					},
				},
			},
			{
				name:    "pod-level requests",
				wantCPU: 150,
				wantMem: mem150Mi.Value(),
				pod: &v1.Pod{
					Spec: v1.PodSpec{
						NodeName: "node1",
						Overhead: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("50m"),
							v1.ResourceMemory: mem50Mi,
						},
						Resources: &v1.ResourceRequirements{
							Requests: v1.ResourceList{
								v1.ResourceCPU:    resource.MustParse("300m"),
								v1.ResourceMemory: mem300Mi,
							},
						},
						Containers: []v1.Container{{Name: "app"}},
					},
					Status: v1.PodStatus{
						AllocatedResources: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("150m"),
							v1.ResourceMemory: mem150Mi,
						},
						Resources: &v1.ResourceRequirements{
							Requests: v1.ResourceList{
								v1.ResourceCPU:    resource.MustParse("150m"),
								v1.ResourceMemory: mem150Mi,
							},
						},
					},
				},
			},
			{
				// Status.Resources.Requests (250m = 200m actual + 50m overhead) exceeds
				// Status.AllocatedResources (150m = 100m allocated + 50m overhead) during a
				// downsize; overhead must only be subtracted once from Status.Resources.Requests.
				name:    "pod-level requests with larger actual status requests",
				wantCPU: 250,
				wantMem: mem250Mi.Value(),
				pod: &v1.Pod{
					Spec: v1.PodSpec{
						NodeName: "node1",
						Overhead: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("50m"),
							v1.ResourceMemory: mem50Mi,
						},
						Resources: &v1.ResourceRequirements{
							Requests: v1.ResourceList{
								v1.ResourceCPU:    resource.MustParse("500m"),
								v1.ResourceMemory: mem300Mi,
							},
						},
						Containers: []v1.Container{{Name: "app"}},
					},
					Status: v1.PodStatus{
						AllocatedResources: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("150m"),
							v1.ResourceMemory: mem150Mi,
						},
						Resources: &v1.ResourceRequirements{
							Requests: v1.ResourceList{
								v1.ResourceCPU:    resource.MustParse("250m"),
								v1.ResourceMemory: mem250Mi,
							},
						},
					},
				},
			},
			{
				name:    "pod-level requests with larger allocated than actual status requests",
				wantCPU: 250,
				wantMem: mem250Mi.Value(),
				pod: &v1.Pod{
					Spec: v1.PodSpec{
						NodeName: "node1",
						Overhead: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("50m"),
							v1.ResourceMemory: mem50Mi,
						},
						Resources: &v1.ResourceRequirements{
							Requests: v1.ResourceList{
								v1.ResourceCPU:    resource.MustParse("500m"),
								v1.ResourceMemory: mem300Mi,
							},
						},
						Containers: []v1.Container{{Name: "app"}},
					},
					Status: v1.PodStatus{
						AllocatedResources: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("250m"),
							v1.ResourceMemory: mem250Mi,
						},
						Resources: &v1.ResourceRequirements{
							Requests: v1.ResourceList{
								v1.ResourceCPU:    resource.MustParse("150m"),
								v1.ResourceMemory: mem150Mi,
							},
						},
					},
				},
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				podInfo, err := framework.NewPodInfo(tc.pod)
				if err != nil {
					t.Fatal(err)
				}
				gotRes := podInfoWithAllocatedResources(podInfo).CalculateResource().Resource
				if gotRes.GetMilliCPU() != tc.wantCPU {
					t.Errorf("MilliCPU = %d, want %d", gotRes.GetMilliCPU(), tc.wantCPU)
				}
				if gotRes.GetMemory() != tc.wantMem {
					t.Errorf("Memory = %d, want %d", gotRes.GetMemory(), tc.wantMem)
				}
			})
		}
	})

	t.Run("running container with nil AllocatedResources clears newly added desired requests", func(t *testing.T) {
		mem200Mi := resource.MustParse("200Mi")
		podWithNilRunningAlloc := &v1.Pod{
			Spec: v1.PodSpec{
				NodeName: "node1",
				InitContainers: []v1.Container{{
					Name: "waiting-init",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("50m"),
						},
					},
				}},
				Containers: []v1.Container{
					{
						Name: "burstable",
						Resources: v1.ResourceRequirements{
							Requests: v1.ResourceList{
								v1.ResourceCPU:    resource.MustParse("100m"),
								v1.ResourceMemory: mem200Mi,
							},
						},
					},
					{
						// Started with no requests; deferred resize added 500m CPU and 500Mi memory.
						Name: "formerly-besteffort",
						Resources: v1.ResourceRequirements{
							Requests: v1.ResourceList{
								v1.ResourceCPU:    resource.MustParse("500m"),
								v1.ResourceMemory: resource.MustParse("500Mi"),
							},
						},
					},
				},
			},
			Status: v1.PodStatus{
				InitContainerStatuses: []v1.ContainerStatus{{
					Name:  "waiting-init",
					State: v1.ContainerState{Waiting: &v1.ContainerStateWaiting{}},
				}},
				ContainerStatuses: []v1.ContainerStatus{
					{
						Name:  "burstable",
						State: v1.ContainerState{Running: &v1.ContainerStateRunning{}},
						AllocatedResources: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("100m"),
							v1.ResourceMemory: mem200Mi,
						},
					},
					{
						Name:  "formerly-besteffort",
						State: v1.ContainerState{Running: &v1.ContainerStateRunning{}},
					},
				},
			},
		}

		podInfo, err := framework.NewPodInfo(podWithNilRunningAlloc)
		if err != nil {
			t.Fatal(err)
		}
		gotPI := podInfoWithAllocatedResources(podInfo)
		if got := gotPI.GetPod().Spec.InitContainers[0].Resources.Requests[v1.ResourceCPU]; !got.Equal(resource.MustParse("50m")) {
			t.Errorf("non-running init container CPU = %s, want 50m", got.String())
		}
		gotRes := gotPI.CalculateResource().Resource
		if gotRes.GetMilliCPU() != 100 {
			t.Errorf("MilliCPU = %d, want 100", gotRes.GetMilliCPU())
		}
		if gotRes.GetMemory() != mem200Mi.Value() {
			t.Errorf("Memory = %d, want %d", gotRes.GetMemory(), mem200Mi.Value())
		}
	})
}

func TestFitsRequestIgnoredExtendedResources(t *testing.T) {
	nodeInfo := framework.NewNodeInfo()
	nodeInfo.SetNode(&v1.Node{
		Status: v1.NodeStatus{
			Allocatable: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("4"),
				v1.ResourceMemory: resource.MustParse("8Gi"),
				v1.ResourcePods:   resource.MustParse("10"),
			},
		},
	})

	tests := []struct {
		name             string
		resourceName     v1.ResourceName
		ignoredResources sets.Set[string]
		ignoredGroups    sets.Set[string]
		wantIgnored      bool
	}{
		{
			name:         "extended resource not ignored with nil ignore sets",
			resourceName: "example.com/gpu",
			wantIgnored:  false,
		},
		{
			name:             "extended resource not ignored with empty ignore sets",
			resourceName:     "example.com/gpu",
			ignoredResources: sets.New[string](),
			ignoredGroups:    sets.New[string](),
			wantIgnored:      false,
		},
		{
			name:             "extended resource not ignored with non-matching ignore sets",
			resourceName:     "example.com/gpu",
			ignoredResources: sets.New("example.com/tpu"),
			ignoredGroups:    sets.New("other.io"),
			wantIgnored:      false,
		},
		{
			name:             "extended resource ignored via ignoredExtendedResources",
			resourceName:     "example.com/gpu",
			ignoredResources: sets.New("example.com/gpu"),
			wantIgnored:      true,
		},
		{
			name:          "extended resource ignored via ignoredResourceGroups",
			resourceName:  "example.com/gpu",
			ignoredGroups: sets.New("example.com"),
			wantIgnored:   true,
		},
		{
			name:             "kubernetes.io resource matching ignoredExtendedResources is not skipped",
			resourceName:     "kubernetes.io/something",
			ignoredResources: sets.New("kubernetes.io/something"),
			wantIgnored:      false,
		},
		{
			name:          "kubernetes.io resource matching ignoredResourceGroups is not skipped",
			resourceName:  "kubernetes.io/something",
			ignoredGroups: sets.New("kubernetes.io"),
			wantIgnored:   false,
		},
		{
			name:          "subdomain.kubernetes.io resource matching ignoredResourceGroups is not skipped",
			resourceName:  "subdomain.kubernetes.io/something",
			ignoredGroups: sets.New("subdomain.kubernetes.io"),
			wantIgnored:   false,
		},
		{
			name:             "hugepages resource matching ignoredExtendedResources is not skipped",
			resourceName:     v1.ResourceHugePagesPrefix + "2Mi",
			ignoredResources: sets.New(v1.ResourceHugePagesPrefix + "2Mi"),
			wantIgnored:      false,
		},
		{
			name:          "hugepages resource matching ignoredResourceGroups is not skipped",
			resourceName:  v1.ResourceHugePagesPrefix + "2Mi",
			ignoredGroups: sets.New(v1.ResourceHugePagesPrefix + "2Mi"),
			wantIgnored:   false,
		},
		{
			name:          "requests-prefixed resource matching ignoredResourceGroups is not skipped",
			resourceName:  "requests.example.com/gpu",
			ignoredGroups: sets.New("requests.example.com"),
			wantIgnored:   false,
		},
		{
			name:             "malformed two-slash resource matching ignoredExtendedResources is not skipped",
			resourceName:     "example.com/a/b",
			ignoredResources: sets.New("example.com/a/b"),
			wantIgnored:      false,
		},
		{
			name:          "malformed two-slash resource matching ignoredResourceGroups is not skipped",
			resourceName:  "example.com/a/b",
			ignoredGroups: sets.New("example.com"),
			wantIgnored:   false,
		},
		{
			name:             "malformed leading-slash resource matching ignoredExtendedResources is not skipped",
			resourceName:     "/gpu",
			ignoredResources: sets.New("/gpu"),
			wantIgnored:      false,
		},
		{
			name:          "malformed leading-slash resource matching ignoredResourceGroups is not skipped",
			resourceName:  "/gpu",
			ignoredGroups: sets.New(""),
			wantIgnored:   false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			podRequest := &framework.Resource{
				ScalarResources: map[v1.ResourceName]int64{
					tc.resourceName: 1,
				},
			}
			got := FitsRequest(podRequest, nodeInfo, tc.ignoredResources, tc.ignoredGroups, nil, ResourceRequestsOptions{}, nil)
			if tc.wantIgnored {
				if len(got) != 0 {
					t.Errorf("expected resource %q to be ignored, got insufficient resources: %+v", tc.resourceName, got)
				}
				return
			}
			if len(got) != 1 || got[0].ResourceName != tc.resourceName {
				t.Errorf("expected insufficient resource %q, got: %+v", tc.resourceName, got)
			}
		})
	}
}

func BenchmarkFitsRequest(b *testing.B) {
	nodeInfo := framework.NewNodeInfo()
	nodeInfo.SetNode(&v1.Node{
		Status: v1.NodeStatus{
			Allocatable: v1.ResourceList{
				v1.ResourceCPU:                   resource.MustParse("16"),
				v1.ResourceMemory:                resource.MustParse("64Gi"),
				v1.ResourcePods:                  resource.MustParse("110"),
				v1.ResourceName("example.com/a"): resource.MustParse("8"),
				v1.ResourceName("example.com/b"): resource.MustParse("8"),
			},
		},
	})
	podRequest := &framework.Resource{
		MilliCPU: 1000,
		Memory:   1 << 30,
		ScalarResources: map[v1.ResourceName]int64{
			"example.com/a": 1,
			"example.com/b": 1,
		},
	}
	pod := &v1.Pod{}
	opts := ResourceRequestsOptions{}

	benchmarks := []struct {
		name             string
		ignoredResources sets.Set[string]
		ignoredGroups    sets.Set[string]
	}{
		{
			name:             "EmptyIgnoreSets",
			ignoredResources: sets.New[string](),
			ignoredGroups:    sets.New[string](),
		},
		{
			name:             "NonMatchingIgnoredExtendedResources",
			ignoredResources: sets.New("example.com/c"),
		},
		{
			name:             "MatchingIgnoredExtendedResources",
			ignoredResources: sets.New("example.com/a"),
		},
		{
			name:          "NonMatchingIgnoredResourceGroups",
			ignoredGroups: sets.New("other.io"),
		},
		{
			name:          "MatchingIgnoredResourceGroups",
			ignoredGroups: sets.New("example.com"),
		},
	}

	for _, bm := range benchmarks {
		b.Run(bm.name, func(b *testing.B) {
			for b.Loop() {
				if got := FitsRequest(podRequest, nodeInfo, bm.ignoredResources, bm.ignoredGroups, nil, opts, pod); len(got) != 0 {
					b.Fatalf("expected pod to fit, got %+v", got)
				}
			}
		})
	}
}
