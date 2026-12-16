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

package workloadbuilder

import (
	"maps"
	"slices"
	"testing"

	schedulingv1beta1 "k8s.io/api/scheduling/v1beta1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/utils/ptr"
)

func gangWorkload() *schedulingv1beta1.Workload {
	return &schedulingv1beta1.Workload{
		ObjectMeta: metav1.ObjectMeta{Name: "job-abc", Namespace: "training"},
		Spec: schedulingv1beta1.WorkloadSpec{
			PodGroupTemplates: []schedulingv1beta1.PodGroupTemplate{
				{
					Name:             "workers",
					SchedulingPolicy: schedulingv1beta1.PodGroupSchedulingPolicy{Gang: &schedulingv1beta1.GangSchedulingPolicy{MinCount: 4}},
					SchedulingConstraints: &schedulingv1beta1.PodGroupSchedulingConstraints{
						Topology: []schedulingv1beta1.TopologyConstraint{{Key: "topology.kubernetes.io/zone"}},
					},
					DisruptionMode:    &schedulingv1beta1.DisruptionMode{All: &schedulingv1beta1.AllDisruptionMode{}},
					ResourceClaims:    []schedulingv1beta1.PodGroupResourceClaim{{Name: "gpu", ResourceClaimName: new("shared-gpu")}},
					PriorityClassName: "high",
					Priority:          ptr.To[int32](1000),
					PreemptionPolicy:  new(schedulingv1beta1.PreemptNever),
				},
			},
		},
	}
}

func TestNewPodGroup(t *testing.T) {
	tests := []struct {
		name         string
		workload     *schedulingv1beta1.Workload
		pickTemplate func(*schedulingv1beta1.Workload) *schedulingv1beta1.PodGroupTemplate
		podGroupName string
		owners       []metav1.OwnerReference
		verify       func(t *testing.T, wl *schedulingv1beta1.Workload, pg *schedulingv1beta1.PodGroup)
	}{
		{
			name:     "materializes every field from the template",
			workload: gangWorkload(),
			pickTemplate: func(wl *schedulingv1beta1.Workload) *schedulingv1beta1.PodGroupTemplate {
				return &wl.Spec.PodGroupTemplates[0]
			},
			podGroupName: "job-abc-workers-xyz",
			owners: []metav1.OwnerReference{
				{APIVersion: "batch/v1", Kind: "Job", Name: "job", Controller: new(true)},
				{APIVersion: "scheduling.k8s.io/v1alpha3", Kind: "Workload", Name: "job-abc"},
			},
			verify: func(t *testing.T, _ *schedulingv1beta1.Workload, pg *schedulingv1beta1.PodGroup) {
				if pg.Name != "job-abc-workers-xyz" {
					t.Errorf("unexpected name: %q", pg.Name)
				}
				if pg.Namespace != "training" {
					t.Errorf("expected namespace inherited from workload, got %q", pg.Namespace)
				}
				if len(pg.OwnerReferences) != 2 {
					t.Errorf("expected 2 owner references, got %d", len(pg.OwnerReferences))
				}
				ref := pg.Spec.WorkloadRef
				if ref == nil || ref.WorkloadName != "job-abc" || ref.TemplateName != "workers" {
					t.Errorf("unexpected template ref: %+v", ref)
				}
				if pg.Spec.SchedulingPolicy.Gang == nil || pg.Spec.SchedulingPolicy.Gang.MinCount != 4 {
					t.Error("expected gang policy with MinCount=4 copied from template")
				}
				if pg.Spec.SchedulingConstraints == nil || len(pg.Spec.SchedulingConstraints.Topology) != 1 {
					t.Error("expected topology constraint copied from template")
				}
				if pg.Spec.DisruptionMode == nil || pg.Spec.DisruptionMode.All == nil {
					t.Error("expected All disruption mode copied from template")
				}
				if len(pg.Spec.ResourceClaims) != 1 || pg.Spec.ResourceClaims[0].Name != "gpu" {
					t.Error("expected resource claim copied from template")
				}
				if pg.Spec.PriorityClassName != "high" {
					t.Errorf("expected priorityClassName copied, got %q", pg.Spec.PriorityClassName)
				}
				if pg.Spec.Priority == nil || *pg.Spec.Priority != 1000 {
					t.Error("expected priority copied from template")
				}
				if pg.Spec.PreemptionPolicy == nil || *pg.Spec.PreemptionPolicy != schedulingv1beta1.PreemptNever {
					t.Error("expected preemptionPolicy copied from template")
				}
			},
		},
		{
			name: "leaves preemptionPolicy unset when the template omits it",
			workload: func() *schedulingv1beta1.Workload {
				wl := gangWorkload()
				wl.Spec.PodGroupTemplates[0].PreemptionPolicy = nil
				return wl
			}(),
			pickTemplate: func(wl *schedulingv1beta1.Workload) *schedulingv1beta1.PodGroupTemplate {
				return &wl.Spec.PodGroupTemplates[0]
			},
			podGroupName: "pg",
			verify: func(t *testing.T, _ *schedulingv1beta1.Workload, pg *schedulingv1beta1.PodGroup) {
				// Priority admission resolves it from the PriorityClass.
				if pg.Spec.PreemptionPolicy != nil {
					t.Errorf("expected preemptionPolicy left unset, got %q", *pg.Spec.PreemptionPolicy)
				}
			},
		},
		{
			name:     "does not alias the workload template",
			workload: gangWorkload(),
			pickTemplate: func(wl *schedulingv1beta1.Workload) *schedulingv1beta1.PodGroupTemplate {
				return &wl.Spec.PodGroupTemplates[0]
			},
			podGroupName: "pg",
			verify: func(t *testing.T, wl *schedulingv1beta1.Workload, pg *schedulingv1beta1.PodGroup) {
				// Mutating the PodGroup must not leak back into the template.
				pg.Spec.SchedulingPolicy.Gang.MinCount = 99
				pg.Spec.SchedulingConstraints.Topology[0].Key = "changed"
				pg.Spec.ResourceClaims[0].Name = "changed"
				*pg.Spec.Priority = 1
				*pg.Spec.PreemptionPolicy = schedulingv1beta1.PreemptLowerPriority

				tmpl := wl.Spec.PodGroupTemplates[0]
				if tmpl.SchedulingPolicy.Gang.MinCount != 4 {
					t.Error("template MinCount mutated through the PodGroup")
				}
				if tmpl.SchedulingConstraints.Topology[0].Key != "topology.kubernetes.io/zone" {
					t.Error("template topology mutated through the PodGroup")
				}
				if tmpl.ResourceClaims[0].Name != "gpu" {
					t.Error("template resource claim mutated through the PodGroup")
				}
				if *tmpl.Priority != 1000 {
					t.Error("template priority mutated through the PodGroup")
				}
				if *tmpl.PreemptionPolicy != schedulingv1beta1.PreemptNever {
					t.Error("template preemptionPolicy mutated through the PodGroup")
				}
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			pg := newPodGroup(tt.workload, tt.pickTemplate(tt.workload), tt.podGroupName, tt.owners)
			tt.verify(t, tt.workload, pg)
		})
	}
}

func compositeWorkload() *schedulingv1beta1.Workload {
	return &schedulingv1beta1.Workload{
		ObjectMeta: metav1.ObjectMeta{Name: "job-abc", Namespace: "training"},
		Spec: schedulingv1beta1.WorkloadSpec{
			CompositePodGroupTemplates: []schedulingv1beta1.CompositePodGroupTemplate{
				{
					Name:              "top",
					SchedulingPolicy:  schedulingv1beta1.CompositePodGroupSchedulingPolicy{Gang: &schedulingv1beta1.CompositeGangSchedulingPolicy{MinGroupCount: 2}},
					PriorityClassName: "high",
					Priority:          ptr.To[int32](1000),
					PreemptionPolicy:  new(schedulingv1beta1.PreemptNever),
					CompositePodGroupTemplates: []schedulingv1beta1.CompositePodGroupTemplate{
						{
							Name:             "nested",
							SchedulingPolicy: schedulingv1beta1.CompositePodGroupSchedulingPolicy{Basic: &schedulingv1beta1.CompositeBasicSchedulingPolicy{}},
						},
					},
				},
			},
		},
	}
}

func TestNewCompositePodGroup(t *testing.T) {
	owners := []metav1.OwnerReference{{APIVersion: "batch/v1", Kind: "Job", Name: "job", UID: "job-uid"}}
	tests := []struct {
		name         string
		workload     *schedulingv1beta1.Workload
		pickTemplate func(*schedulingv1beta1.Workload) *schedulingv1beta1.CompositePodGroupTemplate
		cpgName      string
		owners       []metav1.OwnerReference

		verify func(t *testing.T, wl *schedulingv1beta1.Workload, cpg *schedulingv1beta1.CompositePodGroup)
	}{
		{
			name:     "materializes a top-level composite template",
			workload: compositeWorkload(),
			pickTemplate: func(wl *schedulingv1beta1.Workload) *schedulingv1beta1.CompositePodGroupTemplate {
				return &wl.Spec.CompositePodGroupTemplates[0]
			},
			cpgName: "job-abc-top-xyz",
			owners:  owners,
			verify: func(t *testing.T, wl *schedulingv1beta1.Workload, cpg *schedulingv1beta1.CompositePodGroup) {
				if cpg.Name != "job-abc-top-xyz" {
					t.Errorf("unexpected name: %q", cpg.Name)
				}
				if cpg.Namespace != wl.Namespace {
					t.Errorf("expected namespace %q, got %q", wl.Namespace, cpg.Namespace)
				}
				if len(cpg.OwnerReferences) != 1 || cpg.OwnerReferences[0].Name != "job" {
					t.Errorf("expected single job ownerReference, got %+v", cpg.OwnerReferences)
				}
				if cpg.Spec.WorkloadRef == nil || cpg.Spec.WorkloadRef.WorkloadName != wl.Name || cpg.Spec.WorkloadRef.TemplateName != "top" {
					t.Errorf("unexpected workloadRef: %+v", cpg.Spec.WorkloadRef)
				}
				if cpg.Spec.SchedulingPolicy.Gang == nil || cpg.Spec.SchedulingPolicy.Gang.MinGroupCount != 2 {
					t.Error("expected gang policy with MinGroupCount=2 copied from template")
				}
				if cpg.Spec.PriorityClassName != "high" {
					t.Errorf("expected priorityClassName copied, got %q", cpg.Spec.PriorityClassName)
				}
				if cpg.Spec.Priority == nil || *cpg.Spec.Priority != 1000 {
					t.Error("expected priority copied from template")
				}
				if cpg.Spec.PreemptionPolicy == nil || *cpg.Spec.PreemptionPolicy != schedulingv1beta1.PreemptNever {
					t.Error("expected preemptionPolicy copied from template")
				}
			},
		},
		{
			name:     "materializes a nested composite template",
			workload: compositeWorkload(),
			pickTemplate: func(wl *schedulingv1beta1.Workload) *schedulingv1beta1.CompositePodGroupTemplate {
				return &wl.Spec.CompositePodGroupTemplates[0].CompositePodGroupTemplates[0]
			},
			cpgName: "job-abc-nested-xyz",
			verify: func(t *testing.T, _ *schedulingv1beta1.Workload, cpg *schedulingv1beta1.CompositePodGroup) {

				if cpg.Spec.SchedulingPolicy.Basic == nil {
					t.Error("expected basic policy copied from the nested template")
				}
				if cpg.Spec.PreemptionPolicy != nil {
					t.Errorf("expected preemptionPolicy left unset, got %q", *cpg.Spec.PreemptionPolicy)
				}
			},
		},
		{
			name:     "omits ownerReferences when none are configured",
			workload: compositeWorkload(),
			pickTemplate: func(wl *schedulingv1beta1.Workload) *schedulingv1beta1.CompositePodGroupTemplate {
				return &wl.Spec.CompositePodGroupTemplates[0]
			},
			cpgName: "cpg",
			verify: func(t *testing.T, _ *schedulingv1beta1.Workload, cpg *schedulingv1beta1.CompositePodGroup) {
				if cpg.OwnerReferences != nil {
					t.Errorf("expected no ownerReferences, got %+v", cpg.OwnerReferences)
				}
			},
		},
		{
			name:     "does not alias the workload template",
			workload: compositeWorkload(),
			pickTemplate: func(wl *schedulingv1beta1.Workload) *schedulingv1beta1.CompositePodGroupTemplate {
				return &wl.Spec.CompositePodGroupTemplates[0]
			},
			cpgName: "cpg",
			verify: func(t *testing.T, wl *schedulingv1beta1.Workload, cpg *schedulingv1beta1.CompositePodGroup) {
				// Mutating the CompositePodGroup must not leak back into the template.
				cpg.Spec.SchedulingPolicy.Gang.MinGroupCount = 99
				*cpg.Spec.Priority = 1
				*cpg.Spec.PreemptionPolicy = schedulingv1beta1.PreemptLowerPriority

				tmpl := wl.Spec.CompositePodGroupTemplates[0]
				if tmpl.SchedulingPolicy.Gang.MinGroupCount != 2 {
					t.Error("template MinGroupCount mutated through the CompositePodGroup")
				}
				if *tmpl.Priority != 1000 {
					t.Error("template priority mutated through the CompositePodGroup")
				}
				if *tmpl.PreemptionPolicy != schedulingv1beta1.PreemptNever {
					t.Error("template preemptionPolicy mutated through the CompositePodGroup")
				}
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cpg := newCompositePodGroup(tt.workload, tt.pickTemplate(tt.workload), tt.cpgName, tt.owners)
			tt.verify(t, tt.workload, cpg)
		})
	}
}

func TestIndexAndNamesPodGroupTemplates(t *testing.T) {
	tests := []struct {
		name      string
		workload  *schedulingv1beta1.Workload
		wantNames []string
		notInIdx  []string
	}{
		{
			name:     "empty workload",
			workload: &schedulingv1beta1.Workload{},
		},
		{
			name:      "top-level leaf templates only",
			workload:  gangWorkload(),
			wantNames: []string{"workers"},
		},
		{
			name: "composite workload with sibling and deeply nested leaf templates",
			workload: &schedulingv1beta1.Workload{
				Spec: schedulingv1beta1.WorkloadSpec{
					CompositePodGroupTemplates: []schedulingv1beta1.CompositePodGroupTemplate{
						{
							Name: "cpg-root",
							PodGroupTemplates: []schedulingv1beta1.PodGroupTemplate{
								{Name: "leaf-direct-a"},
								{Name: "leaf-direct-b"},
							},
							CompositePodGroupTemplates: []schedulingv1beta1.CompositePodGroupTemplate{
								{
									Name: "cpg-mid-a",
									PodGroupTemplates: []schedulingv1beta1.PodGroupTemplate{
										{Name: "leaf-mid-a"},
									},
									CompositePodGroupTemplates: []schedulingv1beta1.CompositePodGroupTemplate{
										{
											Name: "cpg-deep",
											PodGroupTemplates: []schedulingv1beta1.PodGroupTemplate{
												{Name: "leaf-deep"},
											},
										},
									},
								},
								{
									Name: "cpg-mid-b",
									PodGroupTemplates: []schedulingv1beta1.PodGroupTemplate{
										{Name: "leaf-mid-b"},
									},
								},
							},
						},
					},
				},
			},
			wantNames: []string{"leaf-direct-a", "leaf-direct-b", "leaf-mid-a", "leaf-deep", "leaf-mid-b"},
			notInIdx:  []string{"cpg-root", "cpg-mid-a", "cpg-deep", "cpg-mid-b"},
		},
		{
			name: "multiple top-level composite templates",
			workload: &schedulingv1beta1.Workload{
				Spec: schedulingv1beta1.WorkloadSpec{
					CompositePodGroupTemplates: []schedulingv1beta1.CompositePodGroupTemplate{
						{
							Name: "cpg-a",
							PodGroupTemplates: []schedulingv1beta1.PodGroupTemplate{
								{Name: "leaf-a"},
							},
							CompositePodGroupTemplates: []schedulingv1beta1.CompositePodGroupTemplate{
								{
									Name: "cpg-a-nested",
									PodGroupTemplates: []schedulingv1beta1.PodGroupTemplate{
										{Name: "leaf-a-nested"},
									},
								},
							},
						},
						{
							Name: "cpg-b",
							PodGroupTemplates: []schedulingv1beta1.PodGroupTemplate{
								{Name: "leaf-b"},
							},
						},
					},
				},
			},
			wantNames: []string{"leaf-a", "leaf-a-nested", "leaf-b"},
			notInIdx:  []string{"cpg-a", "cpg-a-nested", "cpg-b"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			index := indexPodGroupTemplates(tt.workload)
			if index == nil {
				t.Fatal("expected non-nil index map")
			}
			if len(index) != len(tt.wantNames) {
				t.Fatalf("expected %d indexed templates, got %d (%v)", len(tt.wantNames), len(index), slices.Sorted(maps.Keys(index)))
			}
			for _, name := range tt.wantNames {
				tmpl, ok := index[name]
				if !ok || tmpl == nil || tmpl.Name != name {
					t.Errorf("expected leaf template %q in index, got %+v", name, tmpl)
				}
			}
			for _, excluded := range tt.notInIdx {
				if _, ok := index[excluded]; ok {
					t.Errorf("composite template %q must not appear in podGroupTemplate index", excluded)
				}
			}

			gotNames := podGroupTemplateNames(tt.workload)
			if !slices.Equal(gotNames, tt.wantNames) {
				t.Errorf("podGroupTemplateNames() = %v, want %v", gotNames, tt.wantNames)
			}
		})
	}
}
