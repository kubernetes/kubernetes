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

package scheduling

import (
	"testing"

	schedulingv1beta1 "k8s.io/api/scheduling/v1beta1"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	"k8s.io/kubernetes/pkg/features"
)

func TestGetPodGroupTemplateByName(t *testing.T) {
	topLevelWorkload := &schedulingv1beta1.Workload{
		Spec: schedulingv1beta1.WorkloadSpec{
			PodGroupTemplates: []schedulingv1beta1.PodGroupTemplate{
				{
					Name: "leader",
					SchedulingPolicy: schedulingv1beta1.PodGroupSchedulingPolicy{
						Gang: &schedulingv1beta1.GangSchedulingPolicy{MinCount: 1},
					},
				},
				{
					Name: "workers",
					SchedulingPolicy: schedulingv1beta1.PodGroupSchedulingPolicy{
						Gang: &schedulingv1beta1.GangSchedulingPolicy{MinCount: 4},
					},
				},
			},
		},
	}

	singleLevelCompositeWorkload := &schedulingv1beta1.Workload{
		Spec: schedulingv1beta1.WorkloadSpec{
			CompositePodGroupTemplates: []schedulingv1beta1.CompositePodGroupTemplate{
				{
					Name: "root-composite",
					PodGroupTemplates: []schedulingv1beta1.PodGroupTemplate{
						{
							Name: "workers",
							SchedulingPolicy: schedulingv1beta1.PodGroupSchedulingPolicy{
								Gang: &schedulingv1beta1.GangSchedulingPolicy{MinCount: 8},
							},
						},
					},
				},
			},
		},
	}

	mixedCompositeWorkload := &schedulingv1beta1.Workload{
		Spec: schedulingv1beta1.WorkloadSpec{
			CompositePodGroupTemplates: []schedulingv1beta1.CompositePodGroupTemplate{
				{
					Name: "root-composite",
					PodGroupTemplates: []schedulingv1beta1.PodGroupTemplate{
						{
							Name: "direct-leader",
							SchedulingPolicy: schedulingv1beta1.PodGroupSchedulingPolicy{
								Gang: &schedulingv1beta1.GangSchedulingPolicy{MinCount: 1},
							},
						},
						{
							Name: "direct-workers",
							SchedulingPolicy: schedulingv1beta1.PodGroupSchedulingPolicy{
								Gang: &schedulingv1beta1.GangSchedulingPolicy{MinCount: 6},
							},
						},
					},
					CompositePodGroupTemplates: []schedulingv1beta1.CompositePodGroupTemplate{
						{
							Name: "child-composite-a",
							PodGroupTemplates: []schedulingv1beta1.PodGroupTemplate{
								{
									Name: "child-a-workers",
									SchedulingPolicy: schedulingv1beta1.PodGroupSchedulingPolicy{
										Gang: &schedulingv1beta1.GangSchedulingPolicy{MinCount: 3},
									},
								},
							},
						},
						{
							Name: "child-composite-b",
							PodGroupTemplates: []schedulingv1beta1.PodGroupTemplate{
								{
									Name: "child-b-workers",
									SchedulingPolicy: schedulingv1beta1.PodGroupSchedulingPolicy{
										Gang: &schedulingv1beta1.GangSchedulingPolicy{MinCount: 5},
									},
								},
							},
						},
					},
				},
			},
		},
	}

	deepCompositeWorkload := &schedulingv1beta1.Workload{
		Spec: schedulingv1beta1.WorkloadSpec{
			CompositePodGroupTemplates: []schedulingv1beta1.CompositePodGroupTemplate{
				{
					Name: "branch-a",
					CompositePodGroupTemplates: []schedulingv1beta1.CompositePodGroupTemplate{
						{
							Name: "mid-a",
							PodGroupTemplates: []schedulingv1beta1.PodGroupTemplate{
								{
									Name: "leaf-a",
									SchedulingPolicy: schedulingv1beta1.PodGroupSchedulingPolicy{
										Gang: &schedulingv1beta1.GangSchedulingPolicy{MinCount: 2},
									},
								},
							},
						},
					},
				},
				{
					Name: "branch-b",
					CompositePodGroupTemplates: []schedulingv1beta1.CompositePodGroupTemplate{
						{
							Name: "mid-b",
							CompositePodGroupTemplates: []schedulingv1beta1.CompositePodGroupTemplate{
								{
									Name: "inner-b",
									PodGroupTemplates: []schedulingv1beta1.PodGroupTemplate{
										{
											Name: "deep-workers",
											SchedulingPolicy: schedulingv1beta1.PodGroupSchedulingPolicy{
												Gang: &schedulingv1beta1.GangSchedulingPolicy{MinCount: 16},
											},
										},
									},
								},
							},
						},
					},
				},
			},
		},
	}

	testCases := map[string]struct {
		workload          *schedulingv1beta1.Workload
		templateName      string
		compositePodGroup bool
		wantFound         bool
		wantMinCount      int32
	}{
		"top-level template found with CompositePodGroup enabled": {
			workload:          topLevelWorkload,
			templateName:      "workers",
			compositePodGroup: true,
			wantFound:         true,
			wantMinCount:      4,
		},
		"top-level template found with CompositePodGroup disabled": {
			workload:          topLevelWorkload,
			templateName:      "workers",
			compositePodGroup: false,
			wantFound:         true,
			wantMinCount:      4,
		},
		"leaf template in CompositePodGroupTemplate found with gate enabled": {
			workload:          singleLevelCompositeWorkload,
			templateName:      "workers",
			compositePodGroup: true,
			wantFound:         true,
			wantMinCount:      8,
		},
		"leaf template in CompositePodGroupTemplate not found with gate disabled": {
			workload:          singleLevelCompositeWorkload,
			templateName:      "workers",
			compositePodGroup: false,
			wantFound:         false,
		},
		"non-first direct leaf template in CompositePodGroupTemplate found": {
			workload:          mixedCompositeWorkload,
			templateName:      "direct-workers",
			compositePodGroup: true,
			wantFound:         true,
			wantMinCount:      6,
		},
		"leaf template in sibling child CompositePodGroupTemplate found when direct leaves exist": {
			workload:          mixedCompositeWorkload,
			templateName:      "child-b-workers",
			compositePodGroup: true,
			wantFound:         true,
			wantMinCount:      5,
		},
		"deeply nested leaf template found with gate enabled": {
			workload:          deepCompositeWorkload,
			templateName:      "deep-workers",
			compositePodGroup: true,
			wantFound:         true,
			wantMinCount:      16,
		},
		"deeply nested leaf template not found with gate disabled": {
			workload:          deepCompositeWorkload,
			templateName:      "deep-workers",
			compositePodGroup: false,
			wantFound:         false,
		},
		"top-level CompositePodGroupTemplate name is not matched": {
			workload:          deepCompositeWorkload,
			templateName:      "branch-b",
			compositePodGroup: true,
			wantFound:         false,
		},
		"nested CompositePodGroupTemplate name is not matched": {
			workload:          deepCompositeWorkload,
			templateName:      "inner-b",
			compositePodGroup: true,
			wantFound:         false,
		},
		"missing template name in top-level workload": {
			workload:          topLevelWorkload,
			templateName:      "missing",
			compositePodGroup: true,
			wantFound:         false,
		},
		"missing template name in composite workload": {
			workload:          deepCompositeWorkload,
			templateName:      "missing",
			compositePodGroup: true,
			wantFound:         false,
		},
		"empty workload returns nil": {
			workload:          &schedulingv1beta1.Workload{},
			templateName:      "workers",
			compositePodGroup: true,
			wantFound:         false,
		},
		"nil workload returns nil": {
			workload:          nil,
			templateName:      "workers",
			compositePodGroup: true,
			wantFound:         false,
		},
	}

	for name, tc := range testCases {
		t.Run(name, func(t *testing.T) {
			if tc.compositePodGroup {
				featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
					features.GenericWorkload:                 true,
					features.TopologyAwareWorkloadScheduling: true,
					features.CompositePodGroup:               true,
				})
			} else {
				featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
					features.CompositePodGroup: false,
				})
			}

			got := GetPodGroupTemplateByName(tc.workload, tc.templateName)
			if !tc.wantFound {
				if got != nil {
					t.Fatalf("GetPodGroupTemplateByName(%q) = %+v, want nil", tc.templateName, got)
				}
				return
			}
			if got == nil {
				t.Fatalf("GetPodGroupTemplateByName(%q) = nil, want non-nil", tc.templateName)
			}
			if got.Name != tc.templateName {
				t.Errorf("template name = %q, want %q", got.Name, tc.templateName)
			}
			if got.SchedulingPolicy.Gang == nil || got.SchedulingPolicy.Gang.MinCount != tc.wantMinCount {
				t.Errorf("template gang minCount = %+v, want %d", got.SchedulingPolicy.Gang, tc.wantMinCount)
			}
		})
	}
}
