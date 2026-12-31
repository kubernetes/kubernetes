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

package node

import (
	"context"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/fields"
	"k8s.io/apimachinery/pkg/labels"
	utilversion "k8s.io/apimachinery/pkg/util/version"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	apitesting "k8s.io/kubernetes/pkg/api/testing"
	api "k8s.io/kubernetes/pkg/apis/core"
	"k8s.io/kubernetes/pkg/features"
	// ensure types are installed
	_ "k8s.io/kubernetes/pkg/apis/core/install"
)

func TestNodeStatusDeclaredFeaturesOnKubeletDowngrade(t *testing.T) {
	declaredFeatures := []string{"RestartAllContainersOnContainerExits"}
	tests := []struct {
		name       string
		oldVersion string
		newVersion string
		features   []string
		want       []string
	}{
		{"downgrade to alpha", "v1.37.0", "v1.35.11", declaredFeatures, nil},
		{"downgrade to beta", "v1.37.0", "v1.36.7", declaredFeatures, nil},
		{"downgrade before field existed", "v1.37.0", "v1.34.0", declaredFeatures, nil},
		{"downgrade to GA", "v1.38.0", "v1.37.0", declaredFeatures, declaredFeatures},
		{"same version", "v1.36.7", "v1.36.7", declaredFeatures, declaredFeatures},
		{"upgrade", "v1.35.11", "v1.36.7", declaredFeatures, declaredFeatures},
		{"invalid version", "v1.37.0", "unknown", declaredFeatures, declaredFeatures},
		{"changed declarations", "v1.37.0", "v1.36.7", []string{"OtherFeature"}, []string{"OtherFeature"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			oldNode := &api.Node{Status: api.NodeStatus{
				NodeInfo:         api.NodeSystemInfo{KubeletVersion: tt.oldVersion},
				DeclaredFeatures: declaredFeatures,
			}}
			newNode := oldNode.DeepCopy()
			newNode.Status.NodeInfo.KubeletVersion = tt.newVersion
			newNode.Status.DeclaredFeatures = tt.features

			StatusStrategy.PrepareForUpdate(context.Background(), newNode, oldNode)

			if diff := cmp.Diff(tt.want, newNode.Status.DeclaredFeatures); diff != "" {
				t.Errorf("unexpected declared features (-want +got):\n%s", diff)
			}
		})
	}
}

func TestMatchNode(t *testing.T) {
	testFieldMap := map[bool][]fields.Set{
		true: {
			{"metadata.name": "foo"},
		},
		false: {
			{"foo": "bar"},
		},
	}

	for expectedResult, fieldSet := range testFieldMap {
		for _, field := range fieldSet {
			m := MatchNode(labels.Everything(), field.AsSelector())
			_, matchesSingle := m.MatchesSingle()
			if e, a := expectedResult, matchesSingle; e != a {
				t.Errorf("%+v: expected %v, got %v", fieldSet, e, a)
			}
		}
	}
}

func TestSelectableFieldLabelConversions(t *testing.T) {
	apitesting.TestSelectableFieldLabelConversionsOfKind(t,
		"v1",
		"Node",
		NodeToSelectableFields(&api.Node{}),
		nil,
	)
}

// helper creates a NodeNode with a set of PodCIDRs, Spec.ConfigSource, Status.Config
func makeNode(podCIDRs []string, addSpecDynamicConfig bool, addStatusDynamicConfig bool) *api.Node {
	node := &api.Node{
		Spec: api.NodeSpec{
			PodCIDRs: podCIDRs,
		},
	}
	if addSpecDynamicConfig {
		node.Spec.ConfigSource = &api.NodeConfigSource{}
	}
	if addStatusDynamicConfig {
		node.Status = api.NodeStatus{
			Config: &api.NodeConfigStatus{},
		}
	}

	return node
}

func TestDropFields(t *testing.T) {
	testCases := []struct {
		name        string
		node        *api.Node
		oldNode     *api.Node
		compareNode *api.Node
	}{
		{
			name:        "nil pod cidrs",
			node:        makeNode(nil, false, false),
			oldNode:     nil,
			compareNode: makeNode(nil, false, false),
		},
		{
			name:        "empty pod ips",
			node:        makeNode([]string{}, false, false),
			oldNode:     nil,
			compareNode: makeNode([]string{}, false, false),
		},
		{
			name:        "single family ipv6",
			node:        makeNode([]string{"2000::/10"}, false, false),
			compareNode: makeNode([]string{"2000::/10"}, false, false),
		},
		{
			name:        "single family ipv4",
			node:        makeNode([]string{"10.0.0.0/8"}, false, false),
			compareNode: makeNode([]string{"10.0.0.0/8"}, false, false),
		},
		{
			name:        "dualstack 4-6",
			node:        makeNode([]string{"10.0.0.0/8", "2000::/10"}, false, false),
			compareNode: makeNode([]string{"10.0.0.0/8", "2000::/10"}, false, false),
		},
		{
			name:        "dualstack 6-4",
			node:        makeNode([]string{"2000::/10", "10.0.0.0/8"}, false, false),
			compareNode: makeNode([]string{"2000::/10", "10.0.0.0/8"}, false, false),
		},
		{
			name:        "new with no Spec.ConfigSource and no Status.Config",
			node:        makeNode(nil, false, false),
			oldNode:     nil,
			compareNode: makeNode(nil, false, false),
		},
		{
			name:        "new with Spec.ConfigSource and no Status.Config",
			node:        makeNode(nil, true, false),
			oldNode:     nil,
			compareNode: makeNode(nil, false, false),
		},
		{
			name:        "new with Spec.ConfigSource and Status.Config",
			node:        makeNode(nil, true, true),
			oldNode:     nil,
			compareNode: makeNode(nil, false, false),
		},
		{
			name:        "update with Spec.ConfigSource and Status.Config (old has none)",
			node:        makeNode(nil, true, true),
			oldNode:     makeNode(nil, false, false),
			compareNode: makeNode(nil, false, true),
		},
		{
			name:        "update with Spec.ConfigSource and Status.Config (old has them)",
			node:        makeNode(nil, true, true),
			oldNode:     makeNode(nil, true, true),
			compareNode: makeNode(nil, true, true),
		},
		{
			name:        "update with Spec.ConfigSource and Status.Config (old has Status.Config)",
			node:        makeNode(nil, true, true),
			oldNode:     makeNode(nil, false, true),
			compareNode: makeNode(nil, false, true),
		},
	}

	for _, tc := range testCases {
		func() {
			dropDisabledFields(tc.node, tc.oldNode)

			old := tc.oldNode.DeepCopy()
			// old node  should never be changed
			if !reflect.DeepEqual(tc.oldNode, old) {
				t.Errorf("%v: old node changed: %v", tc.name, cmp.Diff(tc.oldNode, old))
			}

			if !reflect.DeepEqual(tc.node, tc.compareNode) {
				t.Errorf("%v: unexpected node spec: %v", tc.name, cmp.Diff(tc.node, tc.compareNode))
			}
		}()
	}
}
func TestValidateUpdate(t *testing.T) {
	tests := []struct {
		oldNode api.Node
		node    api.Node
		valid   bool
	}{
		{api.Node{
			ObjectMeta: metav1.ObjectMeta{
				Name: "hugepage-change-values-from-0",
			},
			Status: api.NodeStatus{
				Capacity: api.ResourceList{
					api.ResourceName("hugepages-2Mi"): resource.MustParse("0"),
					api.ResourceName("hugepages-1Gi"): resource.MustParse("2Gi"),
				},
			},
		}, api.Node{
			ObjectMeta: metav1.ObjectMeta{
				Name: "hugepage-change-values-from-0",
			},
			Status: api.NodeStatus{
				Capacity: api.ResourceList{
					api.ResourceName("hugepages-2Mi"): resource.MustParse("2Gi"),
					api.ResourceName("hugepages-1Gi"): resource.MustParse("2Gi"),
				},
			},
		}, true},
		{api.Node{
			ObjectMeta: metav1.ObjectMeta{
				Name: "hugepage-change-values",
			},
			Status: api.NodeStatus{
				Capacity: api.ResourceList{
					api.ResourceName("hugepages-2Mi"): resource.MustParse("1Gi"),
					api.ResourceName("hugepages-1Gi"): resource.MustParse("2Gi"),
				},
			},
		}, api.Node{
			ObjectMeta: metav1.ObjectMeta{
				Name: "hugepage-change-values",
			},
			Status: api.NodeStatus{
				Capacity: api.ResourceList{
					api.ResourceName("hugepages-2Mi"): resource.MustParse("2Gi"),
					api.ResourceName("hugepages-1Gi"): resource.MustParse("2Gi"),
				},
			},
		}, true},
	}
	for i, test := range tests {
		test.node.ObjectMeta.ResourceVersion = "1"
		errs := (nodeStrategy{}).ValidateUpdate(context.Background(), &test.node, &test.oldNode)
		if test.valid && len(errs) > 0 {
			t.Errorf("%d: Unexpected error: %v", i, errs)
			t.Logf("%#v vs %#v", test.oldNode.ObjectMeta, test.node.ObjectMeta)
		}
		if !test.valid && len(errs) == 0 {
			t.Errorf("%d: Unexpected non-error", i)
		}
	}
}
func TestValidate(t *testing.T) {
	tests := []struct {
		node  api.Node
		valid bool
	}{
		{api.Node{
			ObjectMeta: metav1.ObjectMeta{
				Name: "one-hugepage-size",
			},
			Status: api.NodeStatus{
				Capacity: api.ResourceList{
					api.ResourceCPU:                   resource.MustParse("100"),
					api.ResourceMemory:                resource.MustParse("10000"),
					api.ResourceName("hugepages-2Mi"): resource.MustParse("0"),
					api.ResourceName("hugepages-1Gi"): resource.MustParse("2Gi"),
				},
			},
		}, true},
		{api.Node{
			ObjectMeta: metav1.ObjectMeta{
				Name: "multiple-hugepage-sizes",
			},
			Status: api.NodeStatus{
				Capacity: api.ResourceList{
					api.ResourceCPU:                   resource.MustParse("100"),
					api.ResourceMemory:                resource.MustParse("10000"),
					api.ResourceName("hugepages-2Mi"): resource.MustParse("2Gi"),
					api.ResourceName("hugepages-1Gi"): resource.MustParse("2Gi"),
				},
			},
		}, true},
	}
	for i, test := range tests {
		test.node.ObjectMeta.ResourceVersion = "1"
		errs := (nodeStrategy{}).Validate(context.Background(), &test.node)
		if test.valid && len(errs) > 0 {
			t.Errorf("%d: Unexpected error: %v", i, errs)
		}
		if !test.valid && len(errs) == 0 {
			t.Errorf("%d: Unexpected non-error", i)
		}
	}
}

func TestWarningOnUpdateAndCreate(t *testing.T) {
	tests := []struct {
		oldNode     api.Node
		node        api.Node
		warningText string
	}{
		{
			api.Node{},
			api.Node{},
			"",
		},
		{
			api.Node{},
			//nolint:staticcheck // ignore deprecation warning
			api.Node{Spec: api.NodeSpec{ConfigSource: &api.NodeConfigSource{}}},
			"spec.configSource",
		},
		{
			//nolint:staticcheck // ignore deprecation warning
			api.Node{Spec: api.NodeSpec{ConfigSource: &api.NodeConfigSource{}}},
			//nolint:staticcheck // ignore deprecation warning
			api.Node{Spec: api.NodeSpec{ConfigSource: &api.NodeConfigSource{}}},
			"spec.configSource",
		},
		{
			//nolint:staticcheck // ignore deprecation warning
			api.Node{Spec: api.NodeSpec{ConfigSource: &api.NodeConfigSource{}}},
			api.Node{},
			"",
		},
		{
			api.Node{},
			api.Node{Spec: api.NodeSpec{DoNotUseExternalID: "externalID"}},
			"spec.externalID",
		},
		{
			api.Node{Spec: api.NodeSpec{DoNotUseExternalID: "externalID"}},
			api.Node{Spec: api.NodeSpec{DoNotUseExternalID: "externalID"}},
			"spec.externalID",
		},
		{
			api.Node{Spec: api.NodeSpec{DoNotUseExternalID: "externalID"}},
			api.Node{},
			"",
		},
		{
			api.Node{},
			api.Node{Spec: api.NodeSpec{PodCIDRs: []string{"10.0.1.0/24", "fd00::/64"}}},
			"",
		},
		{
			api.Node{},
			api.Node{Spec: api.NodeSpec{PodCIDRs: []string{"010.000.001.000/24", "fd00::/64"}}},
			"spec.podCIDRs[0]",
		},
		{
			api.Node{},
			api.Node{Spec: api.NodeSpec{PodCIDRs: []string{"10.0.1.0/24", "fd00::1234/64"}}},
			"spec.podCIDRs[1]",
		},
		{
			api.Node{Spec: api.NodeSpec{PodCIDRs: []string{"010.000.001.000/24", "fd00::1234/64"}}},
			api.Node{Spec: api.NodeSpec{PodCIDRs: []string{"10.0.1.0/24", "fd00::/64"}}},
			"",
		},
	}
	for i, test := range tests {
		warnings := (nodeStrategy{}).WarningsOnUpdate(context.Background(), &test.node, &test.oldNode)
		if (test.warningText != "" && len(warnings) != 1) || (test.warningText == "" && len(warnings) != 0) {
			t.Errorf("%d: Unexpected warnings count: %v", i, warnings)
			t.Logf("%#v vs %#v", test.oldNode.ObjectMeta, test.node.ObjectMeta)
		} else if test.warningText != "" && !strings.Contains(warnings[0], test.warningText) {
			t.Errorf("%d: Wrong warning message: %v", i, warnings[0])
		}

		warnings = (nodeStrategy{}).WarningsOnCreate(context.Background(), &test.node)
		if (test.warningText != "" && len(warnings) != 1) || (test.warningText == "" && len(warnings) != 0) {
			t.Errorf("%d: Unexpected warnings count: %v", i, warnings)
			t.Logf("%#v vs %#v", test.oldNode.ObjectMeta, test.node.ObjectMeta)
		} else if test.warningText != "" && !strings.Contains(warnings[0], test.warningText) {
			t.Errorf("%d: Wrong warning message: %v", i, warnings[0])
		}
	}
}

func TestDropNodeDeclaredFeaturesFieldDuringCreate(t *testing.T) {
	testCases := []struct {
		name               string
		featureGateEnabled bool
		initialNode        *api.Node
		expectedNode       *api.Node
	}{
		{
			name:               "feature gate disabled, field present",
			featureGateEnabled: false,
			initialNode: &api.Node{
				Status: api.NodeStatus{
					DeclaredFeatures: []string{"TestFeature"},
				},
			},
			expectedNode: &api.Node{
				Status: api.NodeStatus{
					DeclaredFeatures: nil,
				},
			},
		},
		{
			name:               "feature gate enabled, field present",
			featureGateEnabled: true,
			initialNode: &api.Node{
				Status: api.NodeStatus{
					DeclaredFeatures: []string{"TestFeature"},
				},
			},
			expectedNode: &api.Node{
				Status: api.NodeStatus{
					DeclaredFeatures: []string{"TestFeature"},
				},
			},
		},
		{
			name:               "feature gate disabled, field absent",
			featureGateEnabled: false,
			initialNode: &api.Node{
				Status: api.NodeStatus{},
			},
			expectedNode: &api.Node{
				Status: api.NodeStatus{},
			},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			if !tc.featureGateEnabled {
				featuregatetesting.SetFeatureGateEmulationVersionDuringTest(t, utilfeature.DefaultFeatureGate, utilversion.MustParse("1.36"))
				featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.NodeDeclaredFeatures, false)
			}

			nodeCreate := tc.initialNode.DeepCopy()
			Strategy.PrepareForCreate(context.TODO(), nodeCreate)
			if !slices.Equal(tc.expectedNode.Status.DeclaredFeatures, nodeCreate.Status.DeclaredFeatures) {
				t.Fatalf("PrepareForCreate: expected %v, got %v", tc.expectedNode.Status.DeclaredFeatures, nodeCreate.Status.DeclaredFeatures)
			}
		})
	}
}

func TestDropNodeDeclaredFeaturesFieldDuringUpdate(t *testing.T) {
	testCases := []struct {
		name               string
		featureGateEnabled bool
		oldNode            *api.Node
		newNode            *api.Node
		expectedNode       *api.Node
	}{
		{
			name:               "feature gate disabled, field not removed if in-use",
			featureGateEnabled: false,
			oldNode: &api.Node{
				Status: api.NodeStatus{
					DeclaredFeatures: []string{"TestFeature"},
				},
			},
			newNode: &api.Node{
				Status: api.NodeStatus{
					DeclaredFeatures: []string{"TestFeature"},
				},
			},
			expectedNode: &api.Node{
				Status: api.NodeStatus{
					DeclaredFeatures: []string{"TestFeature"},
				},
			},
		},
		{
			name:               "feature gate disabled, field reset if not in-use",
			featureGateEnabled: false,
			oldNode: &api.Node{
				Status: api.NodeStatus{
					DeclaredFeatures: nil,
				},
			},
			newNode: &api.Node{
				Status: api.NodeStatus{
					DeclaredFeatures: []string{"TestFeature"},
				},
			},
			expectedNode: &api.Node{
				Status: api.NodeStatus{
					DeclaredFeatures: nil,
				},
			},
		},
		{
			name:               "feature gate enabled, field not removed",
			featureGateEnabled: true,
			oldNode: &api.Node{
				Status: api.NodeStatus{
					DeclaredFeatures: []string{"TestFeature"},
				},
			},
			newNode: &api.Node{
				Status: api.NodeStatus{
					DeclaredFeatures: []string{"TestFeature"},
				},
			},
			expectedNode: &api.Node{
				Status: api.NodeStatus{
					DeclaredFeatures: []string{"TestFeature"},
				},
			},
		},
		{
			name:               "feature gate enabled, status copied from old node",
			featureGateEnabled: true,
			oldNode: &api.Node{
				Status: api.NodeStatus{
					DeclaredFeatures: []string{"TestFeature"},
				},
			},
			newNode: &api.Node{
				Status: api.NodeStatus{
					DeclaredFeatures: nil,
				},
			},
			expectedNode: &api.Node{
				Status: api.NodeStatus{
					DeclaredFeatures: []string{"TestFeature"},
				},
			},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			if !tc.featureGateEnabled {
				featuregatetesting.SetFeatureGateEmulationVersionDuringTest(t, utilfeature.DefaultFeatureGate, utilversion.MustParse("1.36"))
				featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.NodeDeclaredFeatures, false)
			}

			newNode := tc.newNode.DeepCopy()
			Strategy.PrepareForUpdate(context.TODO(), newNode, tc.oldNode)
			if !slices.Equal(tc.expectedNode.Status.DeclaredFeatures, newNode.Status.DeclaredFeatures) {
				t.Fatalf("PrepareForUpdate: expected %v, got %v", tc.expectedNode.Status.DeclaredFeatures, newNode.Status.DeclaredFeatures)
			}
		})
	}
}

func TestDropPodPreemptionPolicy(t *testing.T) {
	nodeWithPolicy := func() *api.Node {
		return &api.Node{
			Spec: api.NodeSpec{
				PodPreemptionPolicy: &api.NodePodPreemptionPolicy{
					DisableResizePreemption: []string{"o1"},
				},
			},
		}
	}
	nodeWithoutPolicy := func() *api.Node {
		return &api.Node{
			Spec: api.NodeSpec{},
		}
	}
	nodeWithEmptyPolicy := func() *api.Node {
		return &api.Node{
			Spec: api.NodeSpec{
				PodPreemptionPolicy: &api.NodePodPreemptionPolicy{
					DisableResizePreemption: []string{},
				},
			},
		}
	}

	testCases := []struct {
		name               string
		featureGateEnabled bool
		newNode            *api.Node
		oldNode            *api.Node
		expectedNode       *api.Node
	}{
		{
			name:               "feature gate disabled, create node with policy -> drop policy",
			featureGateEnabled: false,
			newNode:            nodeWithPolicy(),
			oldNode:            nil,
			expectedNode:       nodeWithoutPolicy(),
		},
		{
			name:               "feature gate disabled, update node with policy (old had no policy) -> drop policy",
			featureGateEnabled: false,
			newNode:            nodeWithPolicy(),
			oldNode:            nodeWithoutPolicy(),
			expectedNode:       nodeWithoutPolicy(),
		},
		{
			name:               "feature gate disabled, update node with policy (old had policy) -> keep policy",
			featureGateEnabled: false,
			newNode:            nodeWithPolicy(),
			oldNode:            nodeWithPolicy(),
			expectedNode:       nodeWithPolicy(),
		},
		{
			name:               "feature gate disabled, update node with empty policy (old had empty policy) -> keep policy",
			featureGateEnabled: false,
			newNode:            nodeWithEmptyPolicy(),
			oldNode:            nodeWithEmptyPolicy(),
			expectedNode:       nodeWithEmptyPolicy(),
		},
		{
			name:               "feature gate enabled, create node with policy -> keep policy",
			featureGateEnabled: true,
			newNode:            nodeWithPolicy(),
			oldNode:            nil,
			expectedNode:       nodeWithPolicy(),
		},
		{
			name:               "feature gate enabled, update node with policy (old had no policy) -> keep policy",
			featureGateEnabled: true,
			newNode:            nodeWithPolicy(),
			oldNode:            nodeWithoutPolicy(),
			expectedNode:       nodeWithPolicy(),
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodVerticalScalingSchedulerPreemption, tc.featureGateEnabled)

			newNode := tc.newNode.DeepCopy()
			if tc.oldNode == nil {
				Strategy.PrepareForCreate(context.TODO(), newNode)
			} else {
				Strategy.PrepareForUpdate(context.TODO(), newNode, tc.oldNode)
			}

			if diff := cmp.Diff(tc.expectedNode.Spec.PodPreemptionPolicy, newNode.Spec.PodPreemptionPolicy); diff != "" {
				t.Fatalf("unexpected podPreemptionPolicy (-want, +got):\n%s", diff)
			}
		})
	}
}

func TestDropRuntimeHandlerCgroupNamespaces(t *testing.T) {
	nodeWith := func(cgroupNamespaces *bool) *api.Node {
		return &api.Node{
			ObjectMeta: metav1.ObjectMeta{Name: "node", ResourceVersion: "1"},
			Status: api.NodeStatus{
				RuntimeHandlers: []api.NodeRuntimeHandler{{
					Name: "runc",
					Features: &api.NodeRuntimeHandlerFeatures{
						RecursiveReadOnlyMounts: new(true),
						UserNamespaces:          new(true),
						CgroupNamespaces:        cgroupNamespaces,
					},
				}},
			},
		}
	}

	testCases := []struct {
		name               string
		featureGateEnabled bool
		oldNode            *api.Node
		newNode            *api.Node
		expected           *bool
	}{
		{
			name:               "feature gate enabled, create",
			featureGateEnabled: true,
			newNode:            nodeWith(new(true)),
			expected:           new(true),
		},
		{
			name:               "feature gate disabled, create",
			featureGateEnabled: false,
			newNode:            nodeWith(new(true)),
			expected:           nil,
		},
		{
			name:               "feature gate disabled, update, not in use",
			featureGateEnabled: false,
			oldNode:            nodeWith(nil),
			newNode:            nodeWith(new(true)),
			expected:           nil,
		},
		{
			name:               "feature gate disabled, update, in use",
			featureGateEnabled: false,
			oldNode:            nodeWith(new(false)),
			newNode:            nodeWith(new(true)),
			expected:           new(true),
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.CgroupNamespacesSupport, tc.featureGateEnabled)

			check := func(t *testing.T, node *api.Node) {
				t.Helper()
				features := node.Status.RuntimeHandlers[0].Features
				if diff := cmp.Diff(tc.expected, features.CgroupNamespaces); diff != "" {
					t.Errorf("unexpected cgroupNamespaces (-want, +got):\n%s", diff)
				}
				if !*features.RecursiveReadOnlyMounts || !*features.UserNamespaces {
					t.Errorf("unrelated features must not be dropped: %+v", features)
				}
			}

			newNode := tc.newNode.DeepCopy()
			if tc.oldNode == nil {
				Strategy.PrepareForCreate(context.TODO(), newNode)
				check(t, newNode)
				return
			}
			StatusStrategy.PrepareForUpdate(context.TODO(), newNode, tc.oldNode)
			check(t, newNode)
		})
	}
}
