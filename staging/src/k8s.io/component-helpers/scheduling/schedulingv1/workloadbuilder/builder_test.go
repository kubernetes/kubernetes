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
	"reflect"
	"strings"
	"testing"

	schedulingv1 "k8s.io/api/scheduling/v1"
	schedulingv1beta1 "k8s.io/api/scheduling/v1beta1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/util/validation/field"
	"k8s.io/klog/v2/ktesting"
	"k8s.io/utils/ptr"
)

func TestBuildWorkload(t *testing.T) {
	// Tracks whether the empty-leaf-name case's callback ran, proving the name
	// check short-circuits before callbacks.
	emptyNameCallbackRan := false
	tests := []struct {
		name    string
		root    *WorkloadItem
		owner   *metav1.OwnerReference
		wantErr bool
		verify  func(t *testing.T, wl *schedulingv1beta1.Workload, root *WorkloadItem)
	}{
		{
			name: "basic policy",
			root: &WorkloadItem{
				Name:          "test-job",
				DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Basic: &BasicSchedulingPolicy{}}},
			},
			verify: func(t *testing.T, wl *schedulingv1beta1.Workload, _ *WorkloadItem) {
				if len(wl.Spec.PodGroupTemplates) != 1 {
					t.Fatalf("expected 1 template, got %d", len(wl.Spec.PodGroupTemplates))
				}
				tmpl := wl.Spec.PodGroupTemplates[0]
				if tmpl.SchedulingPolicy.Basic == nil {
					t.Error("expected Basic policy to be set")
				}
				if tmpl.SchedulingPolicy.Gang != nil {
					t.Error("Gang policy should not be set")
				}
			},
		},
		{
			name: "gang policy from default",
			root: &WorkloadItem{
				Name:          "gang-job",
				DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Gang: &GangSchedulingPolicy{MinCount: ptr.To[int32](4)}}},
			},
			verify: func(t *testing.T, wl *schedulingv1beta1.Workload, _ *WorkloadItem) {
				gang := wl.Spec.PodGroupTemplates[0].SchedulingPolicy.Gang
				if gang == nil {
					t.Fatal("expected Gang policy")
				}
				if gang.MinCount != 4 {
					t.Errorf("expected MinCount=4, got %d", gang.MinCount)
				}
			},
		},
		{
			name: "gang minCount defaulted by callback",
			root: &WorkloadItem{
				Name:          "gang-job",
				DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Basic: &BasicSchedulingPolicy{}}},
				Input:         WorkloadInput{Policy: PolicyInput{PodGroupData: &schedulingv1.WorkloadPodGroupSchedulingPolicy{Gang: &schedulingv1.WorkloadPodGroupGangSchedulingPolicy{}}}},
				Callbacks:     []SchedulingConfigFunc{defaultGangMinCount(8)},
			},
			verify: func(t *testing.T, wl *schedulingv1beta1.Workload, _ *WorkloadItem) {
				gang := wl.Spec.PodGroupTemplates[0].SchedulingPolicy.Gang
				if gang == nil {
					t.Fatal("expected Gang policy")
				}
				if gang.MinCount != 8 {
					t.Errorf("expected MinCount=8 (from callback), got %d", gang.MinCount)
				}
			},
		},
		{
			name: "user gang overrides default basic",
			root: &WorkloadItem{
				Name:          "override-job",
				DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Basic: &BasicSchedulingPolicy{}}},
				Input:         WorkloadInput{Policy: PolicyInput{PodGroupData: gangData(2)}},
			},
			verify: func(t *testing.T, wl *schedulingv1beta1.Workload, _ *WorkloadItem) {
				gang := wl.Spec.PodGroupTemplates[0].SchedulingPolicy.Gang
				if gang == nil {
					t.Fatal("expected Gang policy from user override")
				}
				if gang.MinCount != 2 {
					t.Errorf("expected user MinCount=2, got %d", gang.MinCount)
				}
			},
		},
		{
			name: "field-by-field merge of default and user config",
			root: &WorkloadItem{
				Name: "merge-job",
				DefaultConfig: &SchedulingConfig{
					Policy:         &SchedulingPolicy{Basic: &BasicSchedulingPolicy{}},
					DisruptionMode: &DisruptionMode{Single: &SingleDisruptionMode{}},
				},
				Input: WorkloadInput{
					Constraints: ConstraintsInput{PodGroupData: &schedulingv1.WorkloadPodGroupSchedulingConstraints{
						Topology: []schedulingv1.WorkloadTopologyConstraint{{Key: "topology.kubernetes.io/zone"}},
					}},
				},
			},
			verify: func(t *testing.T, wl *schedulingv1beta1.Workload, _ *WorkloadItem) {
				tmpl := wl.Spec.PodGroupTemplates[0]
				if tmpl.SchedulingPolicy.Basic == nil {
					t.Error("expected default Basic policy to survive the merge")
				}
				if tmpl.DisruptionMode == nil || tmpl.DisruptionMode.Single == nil {
					t.Error("expected default Single disruption mode to survive the merge")
				}
				if tmpl.SchedulingConstraints == nil || len(tmpl.SchedulingConstraints.Topology) != 1 {
					t.Error("expected user-provided topology constraint")
				}
			},
		},
		{
			name: "topology constraints",
			root: &WorkloadItem{
				Name:          "topo-job",
				DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Basic: &BasicSchedulingPolicy{}}},
				Input: WorkloadInput{
					Constraints: ConstraintsInput{PodGroupData: &schedulingv1.WorkloadPodGroupSchedulingConstraints{
						Topology: []schedulingv1.WorkloadTopologyConstraint{{Key: "topology.kubernetes.io/zone"}},
					}},
				},
			},
			verify: func(t *testing.T, wl *schedulingv1beta1.Workload, _ *WorkloadItem) {
				tmpl := wl.Spec.PodGroupTemplates[0]
				if tmpl.SchedulingConstraints == nil || len(tmpl.SchedulingConstraints.Topology) != 1 {
					t.Fatal("expected 1 topology constraint")
				}
				if tmpl.SchedulingConstraints.Topology[0].Key != "topology.kubernetes.io/zone" {
					t.Errorf("unexpected topology key: %s", tmpl.SchedulingConstraints.Topology[0].Key)
				}
			},
		},
		{
			name: "disruption mode all",
			root: &WorkloadItem{
				Name:          "disruption-job",
				DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Gang: &GangSchedulingPolicy{MinCount: ptr.To[int32](2)}}},
				Input:         WorkloadInput{DisruptionMode: DisruptionModeInput{PodGroupData: &schedulingv1.WorkloadPodGroupDisruptionMode{All: &schedulingv1.WorkloadPodGroupAllDisruptionMode{}}}},
			},
			verify: func(t *testing.T, wl *schedulingv1beta1.Workload, _ *WorkloadItem) {
				tmpl := wl.Spec.PodGroupTemplates[0]
				if tmpl.DisruptionMode == nil || tmpl.DisruptionMode.All == nil {
					t.Error("expected All disruption mode")
				}
			},
		},
		{
			name: "resource claims",
			root: &WorkloadItem{
				Name:          "dra-job",
				DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Basic: &BasicSchedulingPolicy{}}},
				Input: WorkloadInput{
					ResourceClaims: ResourceClaimsInput{PodGroupData: []schedulingv1.WorkloadPodGroupResourceClaim{{Name: "gpu", ResourceClaimName: new("my-claim")}}},
				},
			},
			verify: func(t *testing.T, wl *schedulingv1beta1.Workload, _ *WorkloadItem) {
				tmpl := wl.Spec.PodGroupTemplates[0]
				if len(tmpl.ResourceClaims) != 1 {
					t.Fatalf("expected 1 resource claim, got %d", len(tmpl.ResourceClaims))
				}
				if tmpl.ResourceClaims[0].Name != "gpu" {
					t.Errorf("expected claim name 'gpu', got %q", tmpl.ResourceClaims[0].Name)
				}
			},
		},
		{
			name: "priorityClassName propagates to template",
			root: &WorkloadItem{
				Name: "prio-job",
				DefaultConfig: &SchedulingConfig{
					Policy:            &SchedulingPolicy{Basic: &BasicSchedulingPolicy{}},
					PriorityClassName: "system-node-critical",
				},
			},
			verify: func(t *testing.T, wl *schedulingv1beta1.Workload, _ *WorkloadItem) {
				if got := wl.Spec.PodGroupTemplates[0].PriorityClassName; got != "system-node-critical" {
					t.Errorf("expected priorityClassName copied to template, got %q", got)
				}
			},
		},
		{
			name: "owner reference and controllerRef parse APIGroup",
			root: &WorkloadItem{
				Name:          "owned-job",
				DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Basic: &BasicSchedulingPolicy{}}},
			},
			owner: &metav1.OwnerReference{
				APIVersion: "batch/v1",
				Kind:       "Job",
				Name:       "my-job",
				UID:        "abc-123",
			},
			verify: func(t *testing.T, wl *schedulingv1beta1.Workload, _ *WorkloadItem) {
				if len(wl.OwnerReferences) != 1 {
					t.Fatalf("expected 1 owner reference, got %d", len(wl.OwnerReferences))
				}
				if wl.OwnerReferences[0].Name != "my-job" {
					t.Errorf("expected owner name 'my-job', got %q", wl.OwnerReferences[0].Name)
				}
				if wl.Spec.ControllerRef == nil || wl.Spec.ControllerRef.Name != "my-job" {
					t.Fatal("expected controllerRef to be set")
				}
				if wl.Spec.ControllerRef.APIGroup != "batch" || wl.Spec.ControllerRef.Kind != "Job" {
					t.Errorf("unexpected controllerRef: %+v", wl.Spec.ControllerRef)
				}
			},
		},
		{
			name: "empty leaf name fails before resolution and callbacks",
			root: &WorkloadItem{
				Name:  "",
				Input: WorkloadInput{Policy: PolicyInput{PodGroupData: &schedulingv1.WorkloadPodGroupSchedulingPolicy{Basic: &schedulingv1.WorkloadPodGroupBasicSchedulingPolicy{}}}},
				Callbacks: []SchedulingConfigFunc{
					func(*SchedulingConfig) {
						emptyNameCallbackRan = true
					},
				},
			},
			wantErr: true,
			verify: func(t *testing.T, _ *schedulingv1beta1.Workload, root *WorkloadItem) {
				if emptyNameCallbackRan {
					t.Error("callback ran despite empty name; the name check should short-circuit before resolution and callbacks")
				}
			},
		},
		{
			name: "nil configs default to basic",
			root: &WorkloadItem{Name: "bare"},
			verify: func(t *testing.T, wl *schedulingv1beta1.Workload, _ *WorkloadItem) {
				if wl.Spec.PodGroupTemplates[0].SchedulingPolicy.Basic == nil {
					t.Error("expected default Basic policy when no config is provided")
				}
			},
		},
		{
			name: "callback performs arbitrary adjustment",
			root: &WorkloadItem{
				Name:          "adjusted",
				DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Gang: &GangSchedulingPolicy{MinCount: ptr.To[int32](4)}}},
				Callbacks: []SchedulingConfigFunc{
					func(cfg *SchedulingConfig) {
						if g := cfg.Policy.Gang; g != nil && g.MinCount != nil {
							*g.MinCount *= 3
						}
					},
				},
			},
			verify: func(t *testing.T, wl *schedulingv1beta1.Workload, _ *WorkloadItem) {
				if got := wl.Spec.PodGroupTemplates[0].SchedulingPolicy.Gang.MinCount; got != 12 {
					t.Errorf("expected callback-adjusted MinCount=12, got %d", got)
				}
			},
		},
		{
			name: "resolution does not mutate caller inputs",
			root: &WorkloadItem{
				Name:      "gang-job",
				Input:     WorkloadInput{Policy: PolicyInput{PodGroupData: &schedulingv1.WorkloadPodGroupSchedulingPolicy{Gang: &schedulingv1.WorkloadPodGroupGangSchedulingPolicy{}}}},
				Callbacks: []SchedulingConfigFunc{defaultGangMinCount(16)},
			},
			verify: func(t *testing.T, wl *schedulingv1beta1.Workload, root *WorkloadItem) {
				if root.Input.Policy.PodGroupData.Gang.MinCount != nil {
					t.Errorf("callback mutated the caller's Input; MinCount should remain nil, got %d", *root.Input.Policy.PodGroupData.Gang.MinCount)
				}
				gang := wl.Spec.PodGroupTemplates[0].SchedulingPolicy.Gang
				if gang == nil {
					t.Fatal("expected compiled Gang policy to carry the defaulted MinCount")
				}
				if gang.MinCount != 16 {
					t.Errorf("expected compiled MinCount=16, got %d", gang.MinCount)
				}
			},
		},
		{
			name: "gang missing minCount fails",
			root: &WorkloadItem{
				Name:  "gang-job",
				Input: WorkloadInput{Policy: PolicyInput{PodGroupData: &schedulingv1.WorkloadPodGroupSchedulingPolicy{Gang: &schedulingv1.WorkloadPodGroupGangSchedulingPolicy{}}}},
			},
			wantErr: true,
		},
		{
			name: "composite root compiles into a composite template with leaf children",
			root: &WorkloadItem{
				Name:          "cpg-root",
				DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Basic: &BasicSchedulingPolicy{}}},
				Children: []*WorkloadItem{
					{Name: "workers", DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Gang: &GangSchedulingPolicy{MinCount: ptr.To[int32](4)}}}},
					{Name: "ps", DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Basic: &BasicSchedulingPolicy{}}}},
				},
			},
			verify: func(t *testing.T, wl *schedulingv1beta1.Workload, _ *WorkloadItem) {
				if len(wl.Spec.PodGroupTemplates) != 0 {
					t.Errorf("expected no top-level PodGroupTemplates for a composite root, got %d", len(wl.Spec.PodGroupTemplates))
				}
				if len(wl.Spec.CompositePodGroupTemplates) != 1 {
					t.Fatalf("expected 1 composite template, got %d", len(wl.Spec.CompositePodGroupTemplates))
				}
				cpg := wl.Spec.CompositePodGroupTemplates[0]
				if cpg.Name != "cpg-root" {
					t.Errorf("expected composite template name 'cpg-root', got %q", cpg.Name)
				}
				if cpg.SchedulingPolicy.Basic == nil {
					t.Errorf("expected composite Basic policy, got %+v", cpg.SchedulingPolicy)
				}
				if len(cpg.PodGroupTemplates) != 2 {
					t.Fatalf("expected 2 child PodGroupTemplates, got %d", len(cpg.PodGroupTemplates))
				}
				if cpg.PodGroupTemplates[0].SchedulingPolicy.Gang == nil || cpg.PodGroupTemplates[0].SchedulingPolicy.Gang.MinCount != 4 {
					t.Error("expected first child to carry Gang MinCount=4")
				}
				if cpg.PodGroupTemplates[1].SchedulingPolicy.Basic == nil {
					t.Error("expected second child to carry Basic policy")
				}
			},
		},
		{
			name: "composite gang minGroupCount from user input",
			root: &WorkloadItem{
				Name:  "cpg-root",
				Input: WorkloadInput{Policy: PolicyInput{CompositePodGroupData: &schedulingv1.WorkloadCompositePodGroupSchedulingPolicy{Gang: &schedulingv1.WorkloadCompositePodGroupGangSchedulingPolicy{MinGroupCount: ptr.To[int32](3)}}}},
				Children: []*WorkloadItem{
					{Name: "workers", DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Gang: &GangSchedulingPolicy{MinCount: ptr.To[int32](2)}}}},
				},
			},
			verify: func(t *testing.T, wl *schedulingv1beta1.Workload, _ *WorkloadItem) {
				cpg := wl.Spec.CompositePodGroupTemplates[0]
				if cpg.SchedulingPolicy.Gang == nil || cpg.SchedulingPolicy.Gang.MinGroupCount != 3 {
					t.Errorf("expected composite Gang MinGroupCount=3 from user input, got %+v", cpg.SchedulingPolicy)
				}
			},
		},
		{
			name: "composite constraints and disruption mode compile onto the composite template",
			root: &WorkloadItem{
				Name:          "cpg-root",
				DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Gang: &GangSchedulingPolicy{MinCount: ptr.To[int32](1)}}},
				Input: WorkloadInput{
					Constraints: ConstraintsInput{CompositePodGroupData: &schedulingv1.WorkloadCompositePodGroupSchedulingConstraints{
						Topology: []schedulingv1.WorkloadTopologyConstraint{{Key: "topology.kubernetes.io/zone"}},
					}},
					DisruptionMode: DisruptionModeInput{CompositePodGroupData: &schedulingv1.WorkloadCompositePodGroupDisruptionMode{All: &schedulingv1.WorkloadCompositePodGroupAllDisruptionMode{}}},
				},
				Children: []*WorkloadItem{
					{
						Name: "workers",
						DefaultConfig: &SchedulingConfig{
							Policy:         &SchedulingPolicy{Gang: &GangSchedulingPolicy{MinCount: ptr.To[int32](2)}},
							DisruptionMode: &DisruptionMode{All: &AllDisruptionMode{}},
						},
					},
				},
			},
			verify: func(t *testing.T, wl *schedulingv1beta1.Workload, _ *WorkloadItem) {
				cpg := wl.Spec.CompositePodGroupTemplates[0]
				if cpg.SchedulingConstraints == nil || len(cpg.SchedulingConstraints.Topology) != 1 ||
					cpg.SchedulingConstraints.Topology[0].Key != "topology.kubernetes.io/zone" {
					t.Errorf("expected composite topology constraint to compile, got %+v", cpg.SchedulingConstraints)
				}
				if cpg.DisruptionMode == nil || cpg.DisruptionMode.All == nil {
					t.Errorf("expected composite All disruption mode to compile, got %+v", cpg.DisruptionMode)
				}
			},
		},
		{
			name: "composite defaults to basic policy",
			root: &WorkloadItem{
				Name: "cpg-root",
				Children: []*WorkloadItem{
					{Name: "workers", DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Basic: &BasicSchedulingPolicy{}}}},
				},
			},
			verify: func(t *testing.T, wl *schedulingv1beta1.Workload, _ *WorkloadItem) {
				cpg := wl.Spec.CompositePodGroupTemplates[0]
				if cpg.SchedulingPolicy.Basic == nil {
					t.Error("expected composite to default to Basic policy when no config is provided")
				}
			},
		},
		{
			name: "nested composite compiles recursively",
			root: &WorkloadItem{
				Name:          "cpg-root",
				DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Basic: &BasicSchedulingPolicy{}}},
				Children: []*WorkloadItem{
					{
						Name:          "inner",
						DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Gang: &GangSchedulingPolicy{MinCount: ptr.To[int32](2)}}},
						Children: []*WorkloadItem{
							{Name: "workers", DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Gang: &GangSchedulingPolicy{MinCount: ptr.To[int32](2)}}}},
						},
					},
				},
			},
			verify: func(t *testing.T, wl *schedulingv1beta1.Workload, _ *WorkloadItem) {
				cpg := wl.Spec.CompositePodGroupTemplates[0]
				if len(cpg.CompositePodGroupTemplates) != 1 {
					t.Fatalf("expected 1 nested composite template, got %d", len(cpg.CompositePodGroupTemplates))
				}
				inner := cpg.CompositePodGroupTemplates[0]
				if inner.Name != "inner" || inner.SchedulingPolicy.Gang == nil || inner.SchedulingPolicy.Gang.MinGroupCount != 2 {
					t.Errorf("unexpected nested composite: %+v", inner)
				}
				if len(inner.PodGroupTemplates) != 1 || inner.PodGroupTemplates[0].Name != "workers" {
					t.Errorf("expected nested composite to own the leaf child, got %+v", inner.PodGroupTemplates)
				}
			},
		},
		{
			name: "composite gang missing minGroupCount fails",
			root: &WorkloadItem{
				Name:  "cpg-root",
				Input: WorkloadInput{Policy: PolicyInput{CompositePodGroupData: &schedulingv1.WorkloadCompositePodGroupSchedulingPolicy{Gang: &schedulingv1.WorkloadCompositePodGroupGangSchedulingPolicy{}}}},
				Children: []*WorkloadItem{
					{Name: "workers", DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Basic: &BasicSchedulingPolicy{}}}},
				},
			},
			wantErr: true,
		},
		{
			name: "composite policy set together with a leaf building block fails the input union",
			root: &WorkloadItem{
				Name: "cpg-root",
				Input: WorkloadInput{
					Policy:         PolicyInput{CompositePodGroupData: &schedulingv1.WorkloadCompositePodGroupSchedulingPolicy{Gang: &schedulingv1.WorkloadCompositePodGroupGangSchedulingPolicy{MinGroupCount: ptr.To[int32](2)}}},
					DisruptionMode: DisruptionModeInput{PodGroupData: &schedulingv1.WorkloadPodGroupDisruptionMode{Single: &schedulingv1.WorkloadPodGroupSingleDisruptionMode{}}},
				},
				Children: []*WorkloadItem{
					{Name: "workers", DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Basic: &BasicSchedulingPolicy{}}}},
				},
			},
			wantErr: true,
		},
		{
			name: "composite with a nil child fails",
			root: &WorkloadItem{
				Name:          "cpg-root",
				DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Basic: &BasicSchedulingPolicy{}}},
				Children:      []*WorkloadItem{nil},
			},
			wantErr: true,
		},
		{
			name: "composite child with empty name fails",
			root: &WorkloadItem{
				Name:          "cpg-root",
				DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Basic: &BasicSchedulingPolicy{}}},
				Children: []*WorkloadItem{
					{Name: "", DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Basic: &BasicSchedulingPolicy{}}}},
				},
			},
			wantErr: true,
		},
		{
			name: "duplicate template names across the tree fail",
			root: &WorkloadItem{
				Name:          "cpg-root",
				DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Basic: &BasicSchedulingPolicy{}}},
				Children: []*WorkloadItem{
					{Name: "workers", DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Basic: &BasicSchedulingPolicy{}}}},
					{Name: "workers", DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Basic: &BasicSchedulingPolicy{}}}},
				},
			},
			wantErr: true,
		},
		{
			name: "tree at maximum depth succeeds",
			root: &WorkloadItem{
				Name:          "cpg-1",
				DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Basic: &BasicSchedulingPolicy{}}},
				Children: []*WorkloadItem{
					{
						Name:          "cpg-2",
						DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Basic: &BasicSchedulingPolicy{}}},
						Children: []*WorkloadItem{
							{
								Name:          "cpg-3",
								DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Basic: &BasicSchedulingPolicy{}}},
								Children: []*WorkloadItem{
									{
										Name:          "cpg-4",
										DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Basic: &BasicSchedulingPolicy{}}},
										Children: []*WorkloadItem{
											{Name: "leaf", DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Basic: &BasicSchedulingPolicy{}}}},
										},
									},
								},
							},
						},
					},
				},
			},
		},
		{
			name: "tree exceeding maximum depth fails",
			root: &WorkloadItem{
				Name:          "cpg-1",
				DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Basic: &BasicSchedulingPolicy{}}},
				Children: []*WorkloadItem{
					{
						Name:          "cpg-2",
						DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Basic: &BasicSchedulingPolicy{}}},
						Children: []*WorkloadItem{
							{
								Name:          "cpg-3",
								DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Basic: &BasicSchedulingPolicy{}}},
								Children: []*WorkloadItem{
									{
										Name:          "cpg-4",
										DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Basic: &BasicSchedulingPolicy{}}},
										Children: []*WorkloadItem{
											{
												Name:          "cpg-5",
												DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Basic: &BasicSchedulingPolicy{}}},
												Children: []*WorkloadItem{
													{Name: "leaf", DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Basic: &BasicSchedulingPolicy{}}}},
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
			wantErr: true,
		},
		{
			name: "composite item exceeding maximum leaf children fails",
			root: &WorkloadItem{
				Name:          "cpg-root",
				DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Basic: &BasicSchedulingPolicy{}}},
				Children: []*WorkloadItem{
					{Name: "leaf-1"},
					{Name: "leaf-2"},
					{Name: "leaf-3"},
					{Name: "leaf-4"},
					{Name: "leaf-5"},
					{Name: "leaf-6"},
					{Name: "leaf-7"},
					{Name: "leaf-8"},
					{Name: "leaf-9"},
				},
			},
			wantErr: true,
		},
		{
			name: "composite item exceeding maximum composite children fails",
			root: &WorkloadItem{
				Name:          "cpg-root",
				DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Basic: &BasicSchedulingPolicy{}}},
				Children: []*WorkloadItem{
					{Name: "cpg-1", Children: []*WorkloadItem{{Name: "leaf-1"}}},
					{Name: "cpg-2", Children: []*WorkloadItem{{Name: "leaf-2"}}},
					{Name: "cpg-3", Children: []*WorkloadItem{{Name: "leaf-3"}}},
					{Name: "cpg-4", Children: []*WorkloadItem{{Name: "leaf-4"}}},
					{Name: "cpg-5", Children: []*WorkloadItem{{Name: "leaf-5"}}},
					{Name: "cpg-6", Children: []*WorkloadItem{{Name: "leaf-6"}}},
					{Name: "cpg-7", Children: []*WorkloadItem{{Name: "leaf-7"}}},
					{Name: "cpg-8", Children: []*WorkloadItem{{Name: "leaf-8"}}},
					{Name: "cpg-9", Children: []*WorkloadItem{{Name: "leaf-9"}}},
				},
			},
			wantErr: true,
		},
		{
			name:    "nil root fails",
			root:    nil,
			wantErr: true,
		},
		{
			name: "missing owner returns error",
			root: &WorkloadItem{
				Name:          "job",
				DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Basic: &BasicSchedulingPolicy{}}},
			},
			owner:   nil,
			wantErr: true,
		},
		{
			name: "owner apiVersion that fails to parse returns error",
			root: &WorkloadItem{
				Name:          "job",
				DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Basic: &BasicSchedulingPolicy{}}},
			},
			owner: &metav1.OwnerReference{
				APIVersion: "batch/v1/extra",
				Kind:       "Job",
				Name:       "my-job",
				UID:        "abc-123",
			},
			wantErr: true,
		},
	}

	dummyOwner := &metav1.OwnerReference{
		APIVersion: "batch/v1",
		Kind:       "Job",
		Name:       "test-job",
		UID:        "12345",
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			owner := tt.owner
			if owner == nil && tt.name != "missing owner returns error" {
				owner = dummyOwner
			}
			wl, err := NewBuilder(tt.root, BuildOptions{Name: "wl", Namespace: "ns", Owner: owner}).BuildWorkload()
			if tt.wantErr {
				if err == nil {
					t.Fatal("expected error, got nil")
				}
			} else if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if tt.verify != nil {
				tt.verify(t, wl, tt.root)
			}
		})
	}
}

func TestResolveSchedulingConfigMergesEveryField(t *testing.T) {
	defaultConfig := &SchedulingConfig{
		Policy:            &SchedulingPolicy{Basic: &BasicSchedulingPolicy{}},
		Constraints:       &SchedulingConstraints{Topology: []schedulingv1.WorkloadTopologyConstraint{{Key: "topology.kubernetes.io/zone"}}},
		DisruptionMode:    &DisruptionMode{Single: &SingleDisruptionMode{}},
		ResourceClaims:    []ResourceClaim{{Name: "default-claim", ResourceClaimName: new("default")}},
		PriorityClassName: "default-priority",
	}
	userInput := WorkloadInput{
		Policy: PolicyInput{PodGroupData: &schedulingv1.WorkloadPodGroupSchedulingPolicy{Gang: &schedulingv1.WorkloadPodGroupGangSchedulingPolicy{MinCount: ptr.To[int32](4)}}},
		Constraints: ConstraintsInput{PodGroupData: &schedulingv1.WorkloadPodGroupSchedulingConstraints{
			Topology: []schedulingv1.WorkloadTopologyConstraint{{Key: "topology.kubernetes.io/region"}},
		}},
		DisruptionMode: DisruptionModeInput{PodGroupData: &schedulingv1.WorkloadPodGroupDisruptionMode{All: &schedulingv1.WorkloadPodGroupAllDisruptionMode{}}},
		ResourceClaims: ResourceClaimsInput{PodGroupData: []schedulingv1.WorkloadPodGroupResourceClaim{{Name: "user-claim", ResourceClaimName: new("user")}}},
	}

	// WorkloadInput carries no priorityClassName, so the resolved config keeps
	// the default's value while every other field is overridden by the input.
	expectedConfig := &SchedulingConfig{
		Policy: &SchedulingPolicy{Gang: &GangSchedulingPolicy{MinCount: ptr.To[int32](4)}},
		Constraints: &SchedulingConstraints{
			Topology: []schedulingv1.WorkloadTopologyConstraint{{Key: "topology.kubernetes.io/region"}},
		},
		DisruptionMode:    &DisruptionMode{All: &AllDisruptionMode{}},
		ResourceClaims:    []ResourceClaim{{Name: "user-claim", ResourceClaimName: new("user")}},
		PriorityClassName: "default-priority",
	}

	// Both fixtures must set every field to a non-zero value; otherwise the
	// override assertion below cannot distinguish a copied field from an ignored
	// one. A field added to SchedulingConfig without updating these fixtures trips
	// here first.
	cfgType := reflect.TypeFor[SchedulingConfig]()
	defVal := reflect.ValueOf(*defaultConfig)
	expectedVal := reflect.ValueOf(*expectedConfig)
	for i := 0; i < cfgType.NumField(); i++ {
		name := cfgType.Field(i).Name
		if defVal.Field(i).IsZero() {
			t.Fatalf("defaultConfig fixture leaves SchedulingConfig.%s unset; populate it so this test stays exhaustive", name)
		}
		if expectedVal.Field(i).IsZero() {
			t.Fatalf("expectedConfig fixture leaves SchedulingConfig.%s unset; populate it so this test stays exhaustive", name)
		}
	}

	item := &WorkloadItem{Name: "job", DefaultConfig: defaultConfig, Input: userInput}
	resolved := resolveSchedulingConfig(item)

	if !reflect.DeepEqual(resolved, expectedConfig) {
		t.Errorf("resolved config does not match expected; a field is likely missing from resolveSchedulingConfig's merge\n resolved: %+v\n expected: %+v", resolved, expectedConfig)
	}
}

func TestNewBuilder(t *testing.T) {
	item := createGangWorkloadItem()
	opts := BuildOptions{Name: "wl", Namespace: "ns", Owner: jobOwner()}

	b := NewBuilder(item, opts)
	if b.root != item {
		t.Errorf("root not stored: got %p want %p", b.root, item)
	}
	if b.opts.Name != "wl" || b.opts.Namespace != "ns" || b.opts.Owner == nil {
		t.Errorf("opts not stored: %+v", b.opts)
	}
	if b.workload != nil {
		t.Error("workload should be nil before BuildWorkload")
	}
}

func TestBuilderBuildWorkload(t *testing.T) {
	t.Run("compiles identity and controllerRef", func(t *testing.T) {
		b := NewBuilder(createGangWorkloadItem(), BuildOptions{Name: "wl", Namespace: "ns", Owner: jobOwner()})
		wl, err := b.BuildWorkload()
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if wl.Name != "wl" || wl.Namespace != "ns" {
			t.Errorf("unexpected identity: %s/%s", wl.Namespace, wl.Name)
		}
		if len(wl.OwnerReferences) != 1 || wl.OwnerReferences[0].Name != "job" {
			t.Errorf("expected single job ownerReference, got %+v", wl.OwnerReferences)
		}
		if wl.Spec.ControllerRef == nil ||
			wl.Spec.ControllerRef.APIGroup != "batch" ||
			wl.Spec.ControllerRef.Kind != "Job" ||
			wl.Spec.ControllerRef.Name != "job" {
			t.Errorf("unexpected controllerRef: %+v", wl.Spec.ControllerRef)
		}
		if len(wl.Spec.PodGroupTemplates) != 1 || wl.Spec.PodGroupTemplates[0].Name != "pgt-0" {
			t.Errorf("expected single template pgt-0, got %+v", wl.Spec.PodGroupTemplates)
		}
	})

	t.Run("caches the compiled workload", func(t *testing.T) {
		b := NewBuilder(createGangWorkloadItem(), BuildOptions{Name: "wl", Namespace: "ns", Owner: jobOwner()})
		first, err := b.BuildWorkload()
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		second, err := b.BuildWorkload()
		if err != nil {
			t.Fatalf("unexpected error on second call: %v", err)
		}
		if first != second {
			t.Error("expected BuildWorkload to return the cached workload on repeat calls")
		}
	})

	t.Run("errors are returned and nothing is cached", func(t *testing.T) {
		tests := []struct {
			name string
			b    *Builder
		}{
			{
				name: "nil root",
				b:    NewBuilder(nil, BuildOptions{Name: "wl", Namespace: "ns", Owner: jobOwner()}),
			},
			{
				name: "missing owner",
				b:    NewBuilder(createGangWorkloadItem(), BuildOptions{Name: "wl", Namespace: "ns"}),
			},
		}
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				wl, err := tt.b.BuildWorkload()
				if err == nil {
					t.Fatal("expected error, got nil")
				}
				if wl != nil {
					t.Errorf("expected nil workload on error, got %+v", wl)
				}
				if tt.b.workload != nil {
					t.Error("failed build must not populate the cache")
				}
			})
		}
	})
}

func TestBuilderNewPodGroup(t *testing.T) {
	t.Run("requires a workload first", func(t *testing.T) {
		b := NewBuilder(createGangWorkloadItem(), BuildOptions{Name: "wl", Namespace: "ns", Owner: jobOwner()})
		_, err := b.NewPodGroup("pg", "pgt-0")
		if err == nil {
			t.Fatal("expected error when neither BuildWorkload nor NewBuilderFromExistingWorkload has run")
		}
		if !strings.Contains(err.Error(), "call BuildWorkload or use NewBuilderFromExistingWorkload") {
			t.Errorf("unexpected error: %v", err)
		}
	})

	t.Run("materializes from the compiled template owned by the configured owner", func(t *testing.T) {
		b := NewBuilder(createGangWorkloadItem(), BuildOptions{Name: "wl", Namespace: "ns", Owner: jobOwner()})
		if _, err := b.BuildWorkload(); err != nil {
			t.Fatalf("unexpected build error: %v", err)
		}
		pg, err := b.NewPodGroup("pg", "pgt-0")
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if pg.Name != "pg" || pg.Namespace != "ns" {
			t.Errorf("unexpected identity: %s/%s", pg.Namespace, pg.Name)
		}
		if len(pg.OwnerReferences) != 1 || pg.OwnerReferences[0].Name != "job" {
			t.Errorf("expected single job ownerReference from opts.Owner, got %+v", pg.OwnerReferences)
		}
		if pg.Spec.WorkloadRef == nil ||
			pg.Spec.WorkloadRef.WorkloadName != "wl" ||
			pg.Spec.WorkloadRef.TemplateName != "pgt-0" {
			t.Errorf("unexpected workloadRef: %+v", pg.Spec.WorkloadRef)
		}
	})

	t.Run("omits ownerReferences when no owner is configured", func(t *testing.T) {
		// build() requires an owner, so compile with one, then clear it to
		// exercise the ownerless NewPodGroup path against the cached workload.
		b := NewBuilder(createGangWorkloadItem(), BuildOptions{Name: "wl", Namespace: "ns", Owner: jobOwner()})
		if _, err := b.BuildWorkload(); err != nil {
			t.Fatalf("unexpected build error: %v", err)
		}
		b.opts.Owner = nil
		pg, err := b.NewPodGroup("pg", "pgt-0")
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if len(pg.OwnerReferences) != 0 {
			t.Errorf("expected no ownerReferences, got %+v", pg.OwnerReferences)
		}
	})

	t.Run("errors on unknown template", func(t *testing.T) {
		b := NewBuilder(createGangWorkloadItem(), BuildOptions{Name: "wl", Namespace: "ns", Owner: jobOwner()})
		if _, err := b.BuildWorkload(); err != nil {
			t.Fatalf("unexpected build error: %v", err)
		}
		if _, err := b.NewPodGroup("pg", "missing"); err == nil {
			t.Error("expected error for unknown template name")
		}
	})

	t.Run("resolves direct and deeply nested leaf templates in a compiled composite workload", func(t *testing.T) {
		root := &WorkloadItem{
			Name: "cpgt-0",
			DefaultConfig: &SchedulingConfig{
				Policy:            &SchedulingPolicy{Gang: &GangSchedulingPolicy{MinCount: ptr.To[int32](2)}},
				PriorityClassName: "high",
			},
			Children: []*WorkloadItem{
				{
					Name: "pgt-direct",
					DefaultConfig: &SchedulingConfig{
						Policy:            &SchedulingPolicy{Gang: &GangSchedulingPolicy{MinCount: ptr.To[int32](2)}},
						Constraints:       &SchedulingConstraints{Topology: []schedulingv1.WorkloadTopologyConstraint{{Key: "topology.kubernetes.io/zone"}}},
						ResourceClaims:    []ResourceClaim{{Name: "gpu", ResourceClaimName: new("direct-gpu")}},
						PriorityClassName: "high",
					},
				},
				{
					Name: "cpgt-1",
					DefaultConfig: &SchedulingConfig{
						Policy:            &SchedulingPolicy{Gang: &GangSchedulingPolicy{MinCount: ptr.To[int32](1)}},
						PriorityClassName: "high",
					},
					Children: []*WorkloadItem{
						{
							Name: "cpgt-2",
							DefaultConfig: &SchedulingConfig{
								Policy:            &SchedulingPolicy{Gang: &GangSchedulingPolicy{MinCount: ptr.To[int32](1)}},
								PriorityClassName: "high",
							},
							Children: []*WorkloadItem{
								{
									Name: "pgt-deep",
									DefaultConfig: &SchedulingConfig{
										Policy:            &SchedulingPolicy{Gang: &GangSchedulingPolicy{MinCount: ptr.To[int32](5)}},
										DisruptionMode:    &DisruptionMode{All: &AllDisruptionMode{}},
										PriorityClassName: "high",
									},
								},
							},
						},
					},
				},
			},
		}

		b := NewBuilder(root, BuildOptions{Name: "wl", Namespace: "ns", Owner: jobOwner()})
		if _, err := b.BuildWorkload(); err != nil {
			t.Fatalf("unexpected build error: %v", err)
		}

		direct, err := b.NewPodGroup("pg-direct", "pgt-direct")
		if err != nil {
			t.Fatalf("unexpected error resolving direct child leaf template: %v", err)
		}
		if direct.Name != "pg-direct" || direct.Namespace != "ns" {
			t.Errorf("unexpected identity: %s/%s", direct.Namespace, direct.Name)
		}
		if len(direct.OwnerReferences) != 1 || direct.OwnerReferences[0].Name != "job" {
			t.Errorf("expected single job ownerReference, got %+v", direct.OwnerReferences)
		}
		if direct.Spec.WorkloadRef == nil || direct.Spec.WorkloadRef.WorkloadName != "wl" || direct.Spec.WorkloadRef.TemplateName != "pgt-direct" {
			t.Errorf("unexpected workloadRef: %+v", direct.Spec.WorkloadRef)
		}
		if direct.Spec.SchedulingPolicy.Gang == nil || direct.Spec.SchedulingPolicy.Gang.MinCount != 2 {
			t.Errorf("expected gang MinCount=2, got %+v", direct.Spec.SchedulingPolicy)
		}
		if direct.Spec.SchedulingConstraints == nil || len(direct.Spec.SchedulingConstraints.Topology) != 1 ||
			direct.Spec.SchedulingConstraints.Topology[0].Key != "topology.kubernetes.io/zone" {
			t.Errorf("expected topology constraint copied, got %+v", direct.Spec.SchedulingConstraints)
		}
		if len(direct.Spec.ResourceClaims) != 1 || direct.Spec.ResourceClaims[0].Name != "gpu" {
			t.Errorf("expected resource claim copied, got %+v", direct.Spec.ResourceClaims)
		}
		if direct.Spec.PriorityClassName != "high" {
			t.Errorf("expected priorityClassName %q, got %q", "high", direct.Spec.PriorityClassName)
		}

		deep, err := b.NewPodGroup("pg-deep", "pgt-deep")
		if err != nil {
			t.Fatalf("unexpected error resolving deeply nested leaf template: %v", err)
		}
		if deep.Name != "pg-deep" || deep.Namespace != "ns" {
			t.Errorf("unexpected identity: %s/%s", deep.Namespace, deep.Name)
		}
		if deep.Spec.WorkloadRef == nil || deep.Spec.WorkloadRef.WorkloadName != "wl" || deep.Spec.WorkloadRef.TemplateName != "pgt-deep" {
			t.Errorf("unexpected workloadRef: %+v", deep.Spec.WorkloadRef)
		}
		if deep.Spec.SchedulingPolicy.Gang == nil || deep.Spec.SchedulingPolicy.Gang.MinCount != 5 {
			t.Errorf("expected gang MinCount=5, got %+v", deep.Spec.SchedulingPolicy)
		}
		if deep.Spec.DisruptionMode == nil || deep.Spec.DisruptionMode.All == nil {
			t.Errorf("expected All disruption mode copied, got %+v", deep.Spec.DisruptionMode)
		}
		if deep.Spec.PriorityClassName != "high" {
			t.Errorf("expected priorityClassName %q, got %q", "high", deep.Spec.PriorityClassName)
		}
	})

	t.Run("does not match composite template names and lists nested leaf names", func(t *testing.T) {
		b := NewBuilder(createCompositeWorkloadItem(), BuildOptions{Name: "wl", Namespace: "ns", Owner: jobOwner()})
		if _, err := b.BuildWorkload(); err != nil {
			t.Fatalf("unexpected build error: %v", err)
		}
		for _, cpgName := range []string{"cpgt-0", "cpgt-1"} {
			_, err := b.NewPodGroup("pg", cpgName)
			if err == nil {
				t.Fatalf("expected error for composite template name %q, got nil", cpgName)
			}
			if !strings.Contains(err.Error(), "(have [pgt-0 pgt-1])") {
				t.Errorf("expected error for %q to list nested leaf templates, got: %v", cpgName, err)
			}
		}
	})

	t.Run("errors on unknown template in a composite workload with nested leaf names", func(t *testing.T) {
		b := NewBuilder(createCompositeWorkloadItem(), BuildOptions{Name: "wl", Namespace: "ns", Owner: jobOwner()})
		if _, err := b.BuildWorkload(); err != nil {
			t.Fatalf("unexpected build error: %v", err)
		}
		_, err := b.NewPodGroup("pg", "missing")
		if err == nil {
			t.Fatal("expected error for unknown template name")
		}
		if !strings.Contains(err.Error(), "(have [pgt-0 pgt-1])") {
			t.Errorf("expected error to list nested leaf templates, got: %v", err)
		}
	})

	t.Run("builds the template index once and reuses it across calls", func(t *testing.T) {
		b := NewBuilder(createGangWorkloadItem(), BuildOptions{Name: "wl", Namespace: "ns", Owner: jobOwner()})
		if _, err := b.BuildWorkload(); err != nil {
			t.Fatalf("unexpected build error: %v", err)
		}
		if _, err := b.NewPodGroup("pg-1", "pgt-0"); err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		first := b.podGroupTemplateIndex
		if first == nil {
			t.Fatal("expected the template index to be built on first use")
		}
		if _, err := b.NewPodGroup("pg-2", "pgt-0"); err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if reflect.ValueOf(b.podGroupTemplateIndex).Pointer() != reflect.ValueOf(first).Pointer() {
			t.Error("expected the template index to be reused, not rebuilt on the second call")
		}
	})
}

func TestBuilderNewCompositePodGroup(t *testing.T) {
	t.Run("requires a workload first", func(t *testing.T) {
		b := NewBuilder(createCompositeWorkloadItem(), BuildOptions{Name: "wl", Namespace: "ns", Owner: jobOwner()})
		_, err := b.NewCompositePodGroup("cpg", "cpgt-0")
		if err == nil {
			t.Fatal("expected error when neither BuildWorkload nor NewBuilderFromExistingWorkload has run")
		}
		if !strings.Contains(err.Error(), "call BuildWorkload or use NewBuilderFromExistingWorkload") {
			t.Errorf("unexpected error: %v", err)
		}
	})

	t.Run("materializes from the compiled composite template owned by the configured owner", func(t *testing.T) {
		b := NewBuilder(createCompositeWorkloadItem(), BuildOptions{Name: "wl", Namespace: "ns", Owner: jobOwner()})
		if _, err := b.BuildWorkload(); err != nil {
			t.Fatalf("unexpected build error: %v", err)
		}
		cpg, err := b.NewCompositePodGroup("cpg", "cpgt-0")
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		if cpg.Spec.SchedulingPolicy.Gang == nil ||
			cpg.Spec.SchedulingPolicy.Gang.MinGroupCount != 2 {
			t.Errorf("expected composite Gang policy with MinGroupCount=2 copied from template, got %+v", cpg.Spec.SchedulingPolicy)
		}
		if len(cpg.OwnerReferences) != 1 ||
			cpg.OwnerReferences[0].Name != "job" {
			t.Errorf("expected single job ownerReference, got %+v", cpg.OwnerReferences)
		}
	})

	t.Run("omits ownerReferences when no owner is configured", func(t *testing.T) {
		b := NewBuilder(createCompositeWorkloadItem(), BuildOptions{Name: "wl", Namespace: "ns", Owner: jobOwner()})
		if _, err := b.BuildWorkload(); err != nil {
			t.Fatalf("unexpected build error: %v", err)
		}
		b.opts.Owner = nil
		_, err := b.NewCompositePodGroup("cpg", "cpgt-0")
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

	})

	t.Run("resolves a nested composite template through the recursive index", func(t *testing.T) {
		b := NewBuilder(createCompositeWorkloadItem(), BuildOptions{Name: "wl", Namespace: "ns", Owner: jobOwner()})
		if _, err := b.BuildWorkload(); err != nil {
			t.Fatalf("unexpected build error: %v", err)
		}
		_, err := b.NewCompositePodGroup("cpg", "cpgt-1")
		if err != nil {
			t.Fatalf("unexpected error resolving nested composite template: %v", err)
		}

	})

	t.Run("errors on unknown template", func(t *testing.T) {
		b := NewBuilder(createCompositeWorkloadItem(), BuildOptions{Name: "wl", Namespace: "ns", Owner: jobOwner()})
		if _, err := b.BuildWorkload(); err != nil {
			t.Fatalf("unexpected build error: %v", err)
		}
		if _, err := b.NewCompositePodGroup("cpg", "missing"); err == nil {
			t.Error("expected error for unknown composite template name")
		}
	})

	t.Run("builds the composite template index once and reuses it across calls", func(t *testing.T) {
		b := NewBuilder(createCompositeWorkloadItem(), BuildOptions{Name: "wl", Namespace: "ns", Owner: jobOwner()})
		if _, err := b.BuildWorkload(); err != nil {
			t.Fatalf("unexpected build error: %v", err)
		}
		if _, err := b.NewCompositePodGroup("cpg-1", "cpgt-0"); err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		first := b.compositePodGroupTemplateIndex
		if first == nil {
			t.Fatal("expected the composite template index to be built on first use")
		}
		if _, err := b.NewCompositePodGroup("cpg-2", "cpgt-1"); err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if reflect.ValueOf(b.compositePodGroupTemplateIndex).Pointer() != reflect.ValueOf(first).Pointer() {
			t.Error("expected the composite template index to be reused, not rebuilt on the second call")
		}
	})
}

func TestNewBuilderFromExistingWorkload(t *testing.T) {
	_, ctx := ktesting.NewTestContext(t)
	t.Run("materializes from the supplied workload without BuildWorkload", func(t *testing.T) {
		b := NewBuilderFromExistingWorkload(existingWorkload(), BuildOptions{Owner: jobOwner()})
		pg, err := b.NewPodGroup("pg", "pgt-0")
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if pg.Name != "pg" || pg.Namespace != "ns" {
			t.Errorf("unexpected identity: %s/%s", pg.Namespace, pg.Name)
		}
		if len(pg.OwnerReferences) != 1 || pg.OwnerReferences[0].Name != "job" {
			t.Errorf("expected single job ownerReference, got %+v", pg.OwnerReferences)
		}
		// Fields the builder never sets must be copied from the supplied template.
		if pg.Spec.PriorityClassName != "high-priority" {
			t.Errorf("expected priorityClassName copied, got %q", pg.Spec.PriorityClassName)
		}
		if pg.Spec.Priority == nil || *pg.Spec.Priority != 1000 {
			t.Errorf("expected priority copied, got %v", pg.Spec.Priority)
		}
		if pg.Spec.PreemptionPolicy == nil || *pg.Spec.PreemptionPolicy != schedulingv1beta1.PreemptNever {
			t.Errorf("expected preemptionPolicy copied, got %v", pg.Spec.PreemptionPolicy)
		}
		if pg.Spec.WorkloadRef == nil || pg.Spec.WorkloadRef.WorkloadName != "parent-wl" {
			t.Errorf("unexpected workloadRef: %+v", pg.Spec.WorkloadRef)
		}
	})

	t.Run("BuildWorkload is refused in existing mode", func(t *testing.T) {
		b := NewBuilderFromExistingWorkload(existingWorkload(), BuildOptions{Name: "wl", Namespace: "ns", Owner: jobOwner()})
		_, err := b.BuildWorkload()
		if err == nil {
			t.Fatal("expected BuildWorkload to be refused for a builder created from an existing Workload")
		}
		if !strings.Contains(err.Error(), "not available on a Builder created from an existing Workload") {
			t.Errorf("unexpected error: %v", err)
		}
	})

	t.Run("Validate is refused in existing mode", func(t *testing.T) {
		b := NewBuilderFromExistingWorkload(existingWorkload(), BuildOptions{Owner: jobOwner()})
		errs := b.Validate(ctx, ValidationInput{})
		if len(errs) != 1 {
			t.Fatalf("expected exactly one validation error, got %v", errs)
		}
		if errs[0].Type != field.ErrorTypeInternal {
			t.Errorf("expected an internal error, got %s: %v", errs[0].Type, errs[0])
		}
	})

	t.Run("errors on unknown template", func(t *testing.T) {
		b := NewBuilderFromExistingWorkload(existingWorkload(), BuildOptions{Owner: jobOwner()})
		if _, err := b.NewPodGroup("pg", "missing"); err == nil {
			t.Error("expected error for unknown template name")
		}
	})

	t.Run("materializes a nested leaf template from an existing composite workload", func(t *testing.T) {
		b := NewBuilderFromExistingWorkload(existingCompositeWorkload(), BuildOptions{Owner: jobOwner()})
		pg, err := b.NewPodGroup("pg-nested", "pgt-1")
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if pg.Name != "pg-nested" || pg.Namespace != "ns" {
			t.Errorf("unexpected identity: %s/%s", pg.Namespace, pg.Name)
		}
		if len(pg.OwnerReferences) != 1 || pg.OwnerReferences[0].Name != "job" {
			t.Errorf("expected single job ownerReference, got %+v", pg.OwnerReferences)
		}
		if pg.Spec.WorkloadRef == nil || pg.Spec.WorkloadRef.WorkloadName != "parent-composite-wl" || pg.Spec.WorkloadRef.TemplateName != "pgt-1" {
			t.Errorf("unexpected workloadRef: %+v", pg.Spec.WorkloadRef)
		}
		if pg.Spec.SchedulingPolicy.Gang == nil || pg.Spec.SchedulingPolicy.Gang.MinCount != 6 {
			t.Errorf("expected gang MinCount=6 copied, got %+v", pg.Spec.SchedulingPolicy)
		}
		if pg.Spec.SchedulingConstraints == nil || len(pg.Spec.SchedulingConstraints.Topology) != 1 ||
			pg.Spec.SchedulingConstraints.Topology[0].Key != "topology.kubernetes.io/zone" {
			t.Errorf("expected topology constraint copied, got %+v", pg.Spec.SchedulingConstraints)
		}
		if pg.Spec.DisruptionMode == nil || pg.Spec.DisruptionMode.All == nil {
			t.Errorf("expected All disruption mode copied, got %+v", pg.Spec.DisruptionMode)
		}
		if len(pg.Spec.ResourceClaims) != 1 || pg.Spec.ResourceClaims[0].Name != "gpu" {
			t.Errorf("expected resource claim copied, got %+v", pg.Spec.ResourceClaims)
		}
		if pg.Spec.PriorityClassName != "high-priority" {
			t.Errorf("expected priorityClassName copied, got %q", pg.Spec.PriorityClassName)
		}
		if pg.Spec.Priority == nil || *pg.Spec.Priority != 1000 {
			t.Errorf("expected priority copied, got %v", pg.Spec.Priority)
		}
		if pg.Spec.PreemptionPolicy == nil || *pg.Spec.PreemptionPolicy != schedulingv1beta1.PreemptNever {
			t.Errorf("expected preemptionPolicy copied, got %v", pg.Spec.PreemptionPolicy)
		}
		if _, err := b.NewPodGroup("pg-cpg", "cpgt-0"); err == nil || !strings.Contains(err.Error(), "(have [pgt-0 pgt-1])") {
			t.Errorf("expected composite template name to fail listing nested leaf names, got: %v", err)
		}
	})
}

func jobOwner() *metav1.OwnerReference {
	return &metav1.OwnerReference{APIVersion: "batch/v1", Kind: "Job", Name: "job", UID: "job-uid"}
}

func createGangWorkloadItem() *WorkloadItem {
	return &WorkloadItem{
		Name:  "pgt-0",
		Input: WorkloadInput{Policy: PolicyInput{PodGroupData: gangData(3)}},
	}
}

func createCompositeWorkloadItem() *WorkloadItem {
	// cpgt-0 owns both a leaf child (pgt-0) and a nested composite child,
	// so the composite template index must recurse to find cpgt-1.
	return &WorkloadItem{
		Name:          "cpgt-0",
		DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Gang: &GangSchedulingPolicy{MinCount: ptr.To[int32](2)}}},
		Children: []*WorkloadItem{
			{Name: "pgt-0", DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Gang: &GangSchedulingPolicy{MinCount: ptr.To[int32](2)}}}},
			{
				Name:          "cpgt-1",
				DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Gang: &GangSchedulingPolicy{MinCount: ptr.To[int32](2)}}},
				Children: []*WorkloadItem{
					{Name: "pgt-1", DefaultConfig: &SchedulingConfig{Policy: &SchedulingPolicy{Gang: &GangSchedulingPolicy{MinCount: ptr.To[int32](2)}}}},
				},
			},
		},
	}
}

func existingWorkload() *schedulingv1beta1.Workload {
	return &schedulingv1beta1.Workload{
		ObjectMeta: metav1.ObjectMeta{Name: "parent-wl", Namespace: "ns", UID: "wl-uid"},
		Spec: schedulingv1beta1.WorkloadSpec{
			PodGroupTemplates: []schedulingv1beta1.PodGroupTemplate{{
				Name:              "pgt-0",
				SchedulingPolicy:  schedulingv1beta1.PodGroupSchedulingPolicy{Gang: &schedulingv1beta1.GangSchedulingPolicy{MinCount: 4}},
				PriorityClassName: "high-priority",
				Priority:          ptr.To[int32](1000),
				PreemptionPolicy:  new(schedulingv1beta1.PreemptNever),
			}},
		},
	}
}

func existingCompositeWorkload() *schedulingv1beta1.Workload {
	return &schedulingv1beta1.Workload{
		ObjectMeta: metav1.ObjectMeta{Name: "parent-composite-wl", Namespace: "ns", UID: "wl-uid"},
		Spec: schedulingv1beta1.WorkloadSpec{
			CompositePodGroupTemplates: []schedulingv1beta1.CompositePodGroupTemplate{{
				Name:             "cpgt-0",
				SchedulingPolicy: schedulingv1beta1.CompositePodGroupSchedulingPolicy{Gang: &schedulingv1beta1.CompositeGangSchedulingPolicy{MinGroupCount: 2}},
				PodGroupTemplates: []schedulingv1beta1.PodGroupTemplate{{
					Name:             "pgt-0",
					SchedulingPolicy: schedulingv1beta1.PodGroupSchedulingPolicy{Gang: &schedulingv1beta1.GangSchedulingPolicy{MinCount: 2}},
				}},
				CompositePodGroupTemplates: []schedulingv1beta1.CompositePodGroupTemplate{{
					Name:             "cpgt-1",
					SchedulingPolicy: schedulingv1beta1.CompositePodGroupSchedulingPolicy{Gang: &schedulingv1beta1.CompositeGangSchedulingPolicy{MinGroupCount: 1}},
					PodGroupTemplates: []schedulingv1beta1.PodGroupTemplate{{
						Name:             "pgt-1",
						SchedulingPolicy: schedulingv1beta1.PodGroupSchedulingPolicy{Gang: &schedulingv1beta1.GangSchedulingPolicy{MinCount: 6}},
						SchedulingConstraints: &schedulingv1beta1.PodGroupSchedulingConstraints{
							Topology: []schedulingv1beta1.TopologyConstraint{{Key: "topology.kubernetes.io/zone"}},
						},
						DisruptionMode:    &schedulingv1beta1.DisruptionMode{All: &schedulingv1beta1.AllDisruptionMode{}},
						ResourceClaims:    []schedulingv1beta1.PodGroupResourceClaim{{Name: "gpu", ResourceClaimName: new("shared-gpu")}},
						PriorityClassName: "high-priority",
						Priority:          ptr.To[int32](1000),
						PreemptionPolicy:  new(schedulingv1beta1.PreemptNever),
					}},
				}},
			}},
		},
	}
}

func defaultGangMinCount(n int32) SchedulingConfigFunc {
	return func(cfg *SchedulingConfig) {
		p := cfg.Policy
		if p != nil && p.Gang != nil && p.Gang.MinCount == nil {
			p.Gang.MinCount = new(n)
		}
	}
}
