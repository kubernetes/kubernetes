/*
Copyright 2018 The Kubernetes Authors.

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

package cache

import (
	"fmt"
	"maps"
	"slices"

	"sort"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"

	v1 "k8s.io/api/core/v1"
	schedulingv1beta1 "k8s.io/api/scheduling/v1beta1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/util/sets"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	"k8s.io/klog/v2"
	"k8s.io/klog/v2/ktesting"
	fwk "k8s.io/kube-scheduler/framework"
	"k8s.io/kubernetes/pkg/features"
	"k8s.io/kubernetes/pkg/scheduler/framework"
	st "k8s.io/kubernetes/pkg/scheduler/testing"
)

const mb int64 = 1024 * 1024

func TestGetNodeImageStates(t *testing.T) {
	tests := []struct {
		node              *v1.Node
		imageExistenceMap map[string]sets.Set[string]
		expected          map[string]*fwk.ImageStateSummary
	}{
		{
			node: &v1.Node{
				ObjectMeta: metav1.ObjectMeta{Name: "node-0"},
				Status: v1.NodeStatus{
					Images: []v1.ContainerImage{
						{
							Names: []string{
								"gcr.io/10:v1",
							},
							SizeBytes: int64(10 * mb),
						},
						{
							Names: []string{
								"gcr.io/200:v1",
							},
							SizeBytes: int64(200 * mb),
						},
					},
				},
			},
			imageExistenceMap: map[string]sets.Set[string]{
				"gcr.io/10:v1":  sets.New("node-0", "node-1"),
				"gcr.io/200:v1": sets.New("node-0"),
			},
			expected: map[string]*fwk.ImageStateSummary{
				"gcr.io/10:v1": {
					Size:     int64(10 * mb),
					NumNodes: 2,
				},
				"gcr.io/200:v1": {
					Size:     int64(200 * mb),
					NumNodes: 1,
				},
			},
		},
		{
			node: &v1.Node{
				ObjectMeta: metav1.ObjectMeta{Name: "node-0"},
				Status:     v1.NodeStatus{},
			},
			imageExistenceMap: map[string]sets.Set[string]{
				"gcr.io/10:v1":  sets.New("node-1"),
				"gcr.io/200:v1": sets.New[string](),
			},
			expected: map[string]*fwk.ImageStateSummary{},
		},
	}

	for i, test := range tests {
		t.Run(fmt.Sprintf("case_%d", i), func(t *testing.T) {
			imageStates := getNodeImageStates(test.node, test.imageExistenceMap)
			if diff := cmp.Diff(test.expected, imageStates); diff != "" {
				t.Errorf("Unexpected imageStates (-want, +got):\n%s", diff)
			}
		})
	}
}

func TestCreateImageExistenceMap(t *testing.T) {
	tests := []struct {
		nodes    []*v1.Node
		expected map[string]sets.Set[string]
	}{
		{
			nodes: []*v1.Node{
				{
					ObjectMeta: metav1.ObjectMeta{Name: "node-0"},
					Status: v1.NodeStatus{
						Images: []v1.ContainerImage{
							{
								Names: []string{
									"gcr.io/10:v1",
								},
								SizeBytes: int64(10 * mb),
							},
						},
					},
				},
				{
					ObjectMeta: metav1.ObjectMeta{Name: "node-1"},
					Status: v1.NodeStatus{
						Images: []v1.ContainerImage{
							{
								Names: []string{
									"gcr.io/10:v1",
								},
								SizeBytes: int64(10 * mb),
							},
							{
								Names: []string{
									"gcr.io/200:v1",
								},
								SizeBytes: int64(200 * mb),
							},
						},
					},
				},
			},
			expected: map[string]sets.Set[string]{
				"gcr.io/10:v1":  sets.New("node-0", "node-1"),
				"gcr.io/200:v1": sets.New("node-1"),
			},
		},
		{
			nodes: []*v1.Node{
				{
					ObjectMeta: metav1.ObjectMeta{Name: "node-0"},
					Status:     v1.NodeStatus{},
				},
				{
					ObjectMeta: metav1.ObjectMeta{Name: "node-1"},
					Status: v1.NodeStatus{
						Images: []v1.ContainerImage{
							{
								Names: []string{
									"gcr.io/10:v1",
								},
								SizeBytes: int64(10 * mb),
							},
							{
								Names: []string{
									"gcr.io/200:v1",
								},
								SizeBytes: int64(200 * mb),
							},
						},
					},
				},
			},
			expected: map[string]sets.Set[string]{
				"gcr.io/10:v1":  sets.New("node-1"),
				"gcr.io/200:v1": sets.New("node-1"),
			},
		},
	}

	for i, test := range tests {
		t.Run(fmt.Sprintf("case_%d", i), func(t *testing.T) {
			imageMap := createImageExistenceMap(test.nodes)
			if diff := cmp.Diff(test.expected, imageMap); diff != "" {
				t.Errorf("Unexpected imageMap (-want, +got):\n%s", diff)
			}
		})
	}
}

func TestNewSnapshot(t *testing.T) {
	podWithAnnotations := st.MakePod().Name("foo").Namespace("ns").Node("node-1").Annotations(map[string]string{"custom": "annotation"}).Obj()
	podWithPort := st.MakePod().Name("foo").Namespace("foo").Node("node-0").ContainerPort([]v1.ContainerPort{{HostPort: 8080}}).Obj()
	podWithAntiAffitiny := st.MakePod().Name("baz").Namespace("ns").PodAntiAffinity("another", &metav1.LabelSelector{MatchLabels: map[string]string{"another": "label"}}, st.PodAntiAffinityWithRequiredReq).Node("node-0").Obj()
	podWithHostScopedAntiAffinity := st.MakePod().Name("host-scoped-aa").Namespace("ns").PodAntiAffinity(v1.LabelHostname, &metav1.LabelSelector{MatchLabels: map[string]string{"foo": "bar"}}, st.PodAntiAffinityWithRequiredReq).Node("node-0").Obj()
	podWithMixedAntiAffinity := st.MakePod().Name("mixed-aa").Namespace("ns").PodAntiAffinity(v1.LabelHostname, &metav1.LabelSelector{MatchLabels: map[string]string{"foo": "bar"}}, st.PodAntiAffinityWithRequiredReq).PodAntiAffinity("zone", &metav1.LabelSelector{MatchLabels: map[string]string{"baz": "qux"}}, st.PodAntiAffinityWithRequiredReq).Node("node-0").Obj()
	podsWithAffitiny := []*v1.Pod{
		st.MakePod().Name("bar").Namespace("ns").PodAffinity("baz", &metav1.LabelSelector{MatchLabels: map[string]string{"baz": "qux"}}, st.PodAffinityWithRequiredReq).Node("node-2").Obj(),
		st.MakePod().Name("bar").Namespace("ns").PodAffinity("key", &metav1.LabelSelector{MatchLabels: map[string]string{"key": "value"}}, st.PodAffinityWithRequiredReq).Node("node-0").Obj(),
	}
	podsWithPVCs := []*v1.Pod{
		st.MakePod().Name("foo").Namespace("foo").Node("node-0").PVC("pvc0").Obj(),
		st.MakePod().Name("bar").Namespace("bar").Node("node-1").PVC("pvc1").Obj(),
		st.MakePod().Name("baz").Namespace("baz").Node("node-2").PVC("pvc2").Obj(),
		st.MakePod().Name("bak").Namespace("baz").Node("node-2").PVC("pvc2").Obj(),
	}
	testCases := []struct {
		name                                      string
		pods                                      []*v1.Pod
		nodes                                     []*v1.Node
		expectedNodesInfos                        []*framework.NodeInfo
		expectedNumNodes                          int
		expectedPodsWithAffinity                  int
		expectedPodsWithAntiAffinity              int
		expectedPodsWithNonHostScopedAntiAffinity int
		expectedUsedPVCCounts                     map[string]int
	}{
		{
			name:                  "no pods no nodes",
			pods:                  nil,
			nodes:                 nil,
			expectedUsedPVCCounts: map[string]int{},
		},
		{
			name: "single pod single node",
			pods: []*v1.Pod{
				podWithPort,
			},
			nodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "node-0"}},
			},
			expectedNodesInfos: []*framework.NodeInfo{
				{
					Pods: []fwk.PodInfo{
						&framework.PodInfo{Pod: podWithPort},
					},
				},
			},
			expectedNumNodes:      1,
			expectedUsedPVCCounts: map[string]int{},
		},
		{
			name: "multiple nodes, pods with PVCs",
			pods: podsWithPVCs,
			nodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "node-0"}},
				{ObjectMeta: metav1.ObjectMeta{Name: "node-1"}},
				{ObjectMeta: metav1.ObjectMeta{Name: "node-2"}},
			},
			expectedNodesInfos: []*framework.NodeInfo{
				{
					Pods: []fwk.PodInfo{
						&framework.PodInfo{Pod: podsWithPVCs[0]},
					},
				},
				{
					Pods: []fwk.PodInfo{
						&framework.PodInfo{Pod: podsWithPVCs[1]},
					},
				},
				{
					Pods: []fwk.PodInfo{
						&framework.PodInfo{Pod: podsWithPVCs[2]},
					},
				},
			},
			expectedNumNodes:      3,
			expectedUsedPVCCounts: map[string]int{"foo/pvc0": 1, "bar/pvc1": 1, "baz/pvc2": 2},
		},
		{
			name: "multiple nodes, pod with affinity",
			pods: []*v1.Pod{
				podWithAnnotations,
				podsWithAffitiny[0],
			},
			nodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "node-0"}},
				{ObjectMeta: metav1.ObjectMeta{Name: "node-1"}},
				{ObjectMeta: metav1.ObjectMeta{Name: "node-2", Labels: map[string]string{"baz": "qux"}}},
			},
			expectedNodesInfos: []*framework.NodeInfo{
				{
					Pods: []fwk.PodInfo{},
				},
				{
					Pods: []fwk.PodInfo{
						&framework.PodInfo{Pod: podWithAnnotations},
					},
				},
				{
					Pods: []fwk.PodInfo{
						&framework.PodInfo{
							Pod: podsWithAffitiny[0],
							RequiredAffinityTerms: []fwk.AffinityTerm{
								{
									Namespaces:        sets.New("ns"),
									Selector:          labels.SelectorFromSet(map[string]string{"baz": "qux"}),
									TopologyKey:       "baz",
									NamespaceSelector: labels.Nothing(),
								},
							},
						},
					},
				},
			},
			expectedNumNodes:         3,
			expectedPodsWithAffinity: 1,
			expectedUsedPVCCounts:    map[string]int{},
		},
		{
			name: "multiple nodes, pod with affinity, pod with anti-affinity",
			pods: []*v1.Pod{
				podsWithAffitiny[1],
				podWithAntiAffitiny,
			},
			nodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "node-0", Labels: map[string]string{"key": "value"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "node-1", Labels: map[string]string{"another": "label"}}},
			},
			expectedNodesInfos: []*framework.NodeInfo{
				{
					Pods: []fwk.PodInfo{
						&framework.PodInfo{
							Pod: podsWithAffitiny[1],
							RequiredAffinityTerms: []fwk.AffinityTerm{
								{
									Namespaces:        sets.New("ns"),
									Selector:          labels.SelectorFromSet(map[string]string{"key": "value"}),
									TopologyKey:       "key",
									NamespaceSelector: labels.Nothing(),
								},
							},
						},
						&framework.PodInfo{
							Pod: podWithAntiAffitiny,
							RequiredAntiAffinityTerms: []fwk.AffinityTerm{
								{
									Namespaces:        sets.New("ns"),
									Selector:          labels.SelectorFromSet(map[string]string{"another": "label"}),
									TopologyKey:       "another",
									NamespaceSelector: labels.Nothing(),
								},
							},
						},
					},
				},
				{
					Pods: []fwk.PodInfo{},
				},
			},
			expectedNumNodes:                          2,
			expectedPodsWithAffinity:                  1,
			expectedPodsWithAntiAffinity:              1,
			expectedPodsWithNonHostScopedAntiAffinity: 1,
			expectedUsedPVCCounts:                     map[string]int{},
		},
		{
			name: "multiple nodes, pod with host-scoped anti-affinity",
			pods: []*v1.Pod{
				podWithHostScopedAntiAffinity,
			},
			nodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "node-0", Labels: map[string]string{"foo": "bar"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "node-1"}},
			},
			expectedNodesInfos: []*framework.NodeInfo{
				{
					Pods: []fwk.PodInfo{
						&framework.PodInfo{
							Pod: podWithHostScopedAntiAffinity,
							RequiredAntiAffinityTerms: []fwk.AffinityTerm{
								{
									Namespaces:        sets.New("ns"),
									Selector:          labels.SelectorFromSet(map[string]string{"foo": "bar"}),
									TopologyKey:       v1.LabelHostname,
									NamespaceSelector: labels.Nothing(),
								},
							},
						},
					},
				},
				{
					Pods: []fwk.PodInfo{},
				},
			},
			expectedNumNodes:                          2,
			expectedPodsWithAffinity:                  1,
			expectedPodsWithAntiAffinity:              1,
			expectedPodsWithNonHostScopedAntiAffinity: 0,
			expectedUsedPVCCounts:                     map[string]int{},
		},
		{
			name: "multiple nodes, pod with mixed anti-affinity",
			pods: []*v1.Pod{
				podWithMixedAntiAffinity,
			},
			nodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "node-0", Labels: map[string]string{"foo": "bar", "baz": "qux"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "node-1"}},
			},
			expectedNodesInfos: []*framework.NodeInfo{
				{
					Pods: []fwk.PodInfo{
						&framework.PodInfo{
							Pod: podWithMixedAntiAffinity,
							RequiredAntiAffinityTerms: []fwk.AffinityTerm{
								{
									Namespaces:        sets.New("ns"),
									Selector:          labels.SelectorFromSet(map[string]string{"foo": "bar"}),
									TopologyKey:       v1.LabelHostname,
									NamespaceSelector: labels.Nothing(),
								},
								{
									Namespaces:        sets.New("ns"),
									Selector:          labels.SelectorFromSet(map[string]string{"baz": "qux"}),
									TopologyKey:       "zone",
									NamespaceSelector: labels.Nothing(),
								},
							},
						},
					},
				},
				{
					Pods: []fwk.PodInfo{},
				},
			},
			expectedNumNodes:                          2,
			expectedPodsWithAffinity:                  1,
			expectedPodsWithAntiAffinity:              1,
			expectedPodsWithNonHostScopedAntiAffinity: 1,
			expectedUsedPVCCounts:                     map[string]int{},
		},
	}

	for _, fastPathEnabled := range []bool{true, false} {
		for _, test := range testCases {
			t.Run(fmt.Sprintf("%s/fastPath=%v", test.name, fastPathEnabled), func(t *testing.T) {
				featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
					features.InterPodAffinityHostnameFastPath: fastPathEnabled,
				})

				snapshot := NewSnapshot(test.pods, test.nodes)

				if test.expectedNumNodes != snapshot.NumNodesInPlacement() {
					t.Errorf("unexpected number of nodes, want: %v, got: %v", test.expectedNumNodes, snapshot.NumNodesInPlacement())
				}

				for i, node := range test.nodes {
					info, err := snapshot.Get(node.Name)
					if err != nil {
						t.Errorf("unexpected error but got %s", err)
					}
					if info == nil {
						t.Error("node infos should not be nil")
					}
					for j := range test.expectedNodesInfos[i].Pods {
						if diff := cmp.Diff(test.expectedNodesInfos[i].Pods[j], info.GetPods()[j], cmpopts.IgnoreUnexported(framework.PodInfo{})); diff != "" {
							t.Errorf("Unexpected PodInfo (-want +got):\n%s", diff)
						}
					}
				}

				affinityList, err := snapshot.HavePodsWithAffinityList()
				if err != nil {
					t.Errorf("unexpected error but got %s", err)
				}
				if test.expectedPodsWithAffinity != len(affinityList) {
					t.Errorf("unexpected affinityList number, want: %v, got: %v", test.expectedPodsWithAffinity, len(affinityList))
				}

				antiAffinityList, err := snapshot.HavePodsWithRequiredAntiAffinityList()
				if err != nil {
					t.Errorf("unexpected error but got %s", err)
				}
				if test.expectedPodsWithAntiAffinity != len(antiAffinityList) {
					t.Errorf("unexpected antiAffinityList number, want: %v, got: %v", test.expectedPodsWithAntiAffinity, len(antiAffinityList))
				}
				nonHostScopedAntiAffinityList, err := snapshot.HavePodsWithRequiredNonHostScopedAntiAffinityList()
				if err != nil {
					t.Errorf("unexpected error but got %s", err)
				}
				expectedNonHostScopedCount := test.expectedPodsWithNonHostScopedAntiAffinity
				if !fastPathEnabled {
					expectedNonHostScopedCount = 0
				}
				if expectedNonHostScopedCount != len(nonHostScopedAntiAffinityList) {
					t.Errorf("unexpected nonHostScopedAntiAffinityList number, want: %v, got: %v", expectedNonHostScopedCount, len(nonHostScopedAntiAffinityList))
				}

				for key := range test.expectedUsedPVCCounts {
					if !snapshot.IsPVCUsedByPods(key) {
						t.Errorf("unexpected IsPVCUsedByPods for %s, want: true, got: false", key)
					}
				}

				if diff := cmp.Diff(test.expectedUsedPVCCounts, snapshot.usedPVCRefCounts); diff != "" {
					t.Errorf("Unexpected usedPVCSet (-want +got):\n%s", diff)
				}
			})
		}
	}
}

// TestNewSnapshotNodeOrder checks the order of NewSnapshot's node lists.
func TestNewSnapshotNodeOrder(t *testing.T) {
	selector := &metav1.LabelSelector{MatchLabels: map[string]string{"app": "a"}}
	noAffinityPod := func(name, nodeName string) *v1.Pod {
		return st.MakePod().Name(name).Namespace("ns").Node(nodeName).Obj()
	}
	affinityPod := func(name, nodeName string) *v1.Pod {
		return st.MakePod().Name(name).Namespace("ns").Node(nodeName).PodAffinity("zone", selector, st.PodAffinityWithRequiredReq).Obj()
	}
	antiAffinityPod := func(name, nodeName string) *v1.Pod {
		return st.MakePod().Name(name).Namespace("ns").Node(nodeName).PodAntiAffinity("zone", selector, st.PodAntiAffinityWithRequiredReq).Obj()
	}
	hostScopedAntiAffinityPod := func(name, nodeName string) *v1.Pod {
		return st.MakePod().Name(name).Namespace("ns").Node(nodeName).PodAntiAffinity(v1.LabelHostname, selector, st.PodAntiAffinityWithRequiredReq).Obj()
	}
	pods := []*v1.Pod{
		antiAffinityPod("p1", "missing-b"),
		noAffinityPod("p2", ""),
		antiAffinityPod("p3", "node-a"),
		noAffinityPod("p4", "missing-a"),
		affinityPod("p5", "node-c"),
		antiAffinityPod("p6", "node-d"),
		noAffinityPod("p7", "missing-b"),
		hostScopedAntiAffinityPod("p8", "node-e"),
		hostScopedAntiAffinityPod("p9", "missing-a"),
	}
	var nodes []*v1.Node
	for _, name := range []string{"node-c", "node-a", "node-e", "node-a", "node-d"} {
		nodes = append(nodes, st.MakeNode().Name(name).Obj())
	}

	for _, fastPathEnabled := range []bool{true, false} {
		t.Run(fmt.Sprintf("fastPath=%v", fastPathEnabled), func(t *testing.T) {
			featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
				features.InterPodAffinityHostnameFastPath: fastPathEnabled,
			})
			names := func(list []fwk.NodeInfo, err error) []string {
				t.Helper()
				if err != nil {
					t.Fatal(err)
				}
				var got []string
				for _, nodeInfo := range list {
					if nodeInfo.Node() != nil {
						got = append(got, nodeInfo.Node().Name)
					} else {
						got = append(got, "nodeless:"+nodeInfo.GetPods()[0].GetPod().Spec.NodeName)
					}
				}
				return got
			}
			// p8 and p9 only have host-scoped anti-affinity, so node-e and missing-a are
			// on the anti-affinity list but not on the non-host-scoped one.
			wantNonHostScopedAntiAffinity := []string{"node-a", "node-d", "nodeless:missing-b"}
			if !fastPathEnabled {
				// The non-host-scoped list is empty when the feature gate is disabled.
				wantNonHostScopedAntiAffinity = nil
			}

			lister := NewSnapshot(pods, nodes).NodeInfos()
			for _, list := range []struct {
				name      string
				got, want []string
			}{
				{
					name: "List",
					got:  names(lister.List()),
					want: []string{"node-c", "node-a", "node-e", "node-d", "nodeless:missing-b", "nodeless:", "nodeless:missing-a"},
				},
				{
					name: "HavePodsWithAffinityList",
					got:  names(lister.HavePodsWithAffinityList()),
					want: []string{"node-c", "node-a", "node-e", "node-d", "nodeless:missing-b", "nodeless:missing-a"},
				},
				{
					name: "HavePodsWithRequiredAntiAffinityList",
					got:  names(lister.HavePodsWithRequiredAntiAffinityList()),
					want: []string{"node-a", "node-e", "node-d", "nodeless:missing-b", "nodeless:missing-a"},
				},
				{
					name: "HavePodsWithRequiredNonHostScopedAntiAffinityList",
					got:  names(lister.HavePodsWithRequiredNonHostScopedAntiAffinityList()),
					want: wantNonHostScopedAntiAffinity,
				},
			} {
				if diff := cmp.Diff(list.want, list.got); diff != "" {
					t.Errorf("%s: unexpected node order (-want +got):\n%s", list.name, diff)
				}
			}
		})
	}
}

func TestSnapshot_AssumeForget(t *testing.T) {
	node1 := st.MakeNode().Name("node-1").Obj()
	node2 := st.MakeNode().Name("node-2").Obj()

	pod1 := st.MakePod().Name("pod-1").UID("pod-1").Node("node-1").Obj()
	pod2 := st.MakePod().Name("pod-2").UID("pod-2").Node("node-1").Obj()
	pod3 := st.MakePod().Name("pod-3").UID("pod-3").Node("node-2").Obj()
	podOnWrongNode := st.MakePod().Name("pod-x").UID("pod-x").Node("node-x").Obj()

	pod2Info, _ := framework.NewPodInfo(pod2)
	pod3Info, _ := framework.NewPodInfo(pod3)
	podOnWrongNodeInfo, _ := framework.NewPodInfo(podOnWrongNode)

	tests := []struct {
		name                string
		initialPods         []*v1.Pod
		initialNodes        []*v1.Node
		podsToAssume        []*framework.PodInfo
		podsToForget        []*v1.Pod
		forgetAll           bool
		expectAssumeErr     bool
		expectForgetErr     bool
		expectedPodsOnNodes map[string]sets.Set[string]
	}{
		{
			name:         "assume a pod successfully",
			initialPods:  []*v1.Pod{pod1},
			initialNodes: []*v1.Node{node1, node2},
			podsToAssume: []*framework.PodInfo{pod2Info, pod3Info},
			expectedPodsOnNodes: map[string]sets.Set[string]{
				"node-1": sets.New("pod-1", "pod-2"),
				"node-2": sets.New("pod-3"),
			},
		},
		{
			name:         "assume a pod on a non-existing node",
			initialPods:  []*v1.Pod{pod1},
			initialNodes: []*v1.Node{node1},
			podsToAssume: []*framework.PodInfo{podOnWrongNodeInfo},
		},
		{
			name:         "forget a pod successfully",
			initialPods:  []*v1.Pod{pod1},
			initialNodes: []*v1.Node{node1, node2},
			podsToAssume: []*framework.PodInfo{pod2Info, pod3Info},
			podsToForget: []*v1.Pod{pod2},
			expectedPodsOnNodes: map[string]sets.Set[string]{
				"node-1": sets.New("pod-1"),
				"node-2": sets.New("pod-3"),
			},
		},
		{
			name:            "forget a pod that was not assumed",
			initialPods:     []*v1.Pod{pod1},
			initialNodes:    []*v1.Node{node1, node2},
			podsToForget:    []*v1.Pod{pod2},
			expectForgetErr: true,
		},
		{
			name:         "forget all assumed pods",
			initialPods:  []*v1.Pod{pod1},
			initialNodes: []*v1.Node{node1, node2},
			podsToAssume: []*framework.PodInfo{pod2Info, pod3Info},
			forgetAll:    true,
			expectedPodsOnNodes: map[string]sets.Set[string]{
				"node-1": sets.New("pod-1"),
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			logger, _ := ktesting.NewTestContext(t)

			snapshot := NewSnapshot(tt.initialPods, tt.initialNodes)

			for _, p := range tt.podsToAssume {
				err := snapshot.AssumePod(p)
				if tt.expectAssumeErr {
					if err == nil {
						t.Fatalf("Expected AssumePod to fail but is hasn't")
					}
					return
				}
				if err != nil {
					t.Fatalf("Failed to assume pod %q: %v", p.Pod.Name, err)
				}
			}

			if tt.forgetAll {
				snapshot.forgetAllAssumedPods(logger)
				if len(snapshot.assumedPodStates) != 0 {
					t.Errorf("Expected assumedPodStates to be empty, but has %d pods", len(snapshot.assumedPodStates))
				}
			} else {
				for _, p := range tt.podsToForget {
					err := snapshot.ForgetPod(logger, p)
					if tt.expectForgetErr {
						if err == nil {
							t.Fatalf("Expected ForgetPod to fail but is hasn't")
						}
						return
					}
					if err != nil {
						t.Fatalf("Failed to forget pod %q: %v", p.Name, err)
					}
				}
			}

			nodeInfos, err := snapshot.List()
			if err != nil {
				t.Fatalf("Failed to list snapshotted nodes: %v", err)
			}
			for nodeName, expectedPods := range tt.expectedPodsOnNodes {
				nodeInfo, err := snapshot.Get(nodeName)
				if err != nil {
					t.Fatalf("Failed to get node %q from snapshot: %v", nodeName, err)
				}
				gotPods := nodeInfo.GetPods()
				if len(expectedPods) != len(gotPods) {
					t.Errorf("Unexpected number of pods on node %q: want %d, got %d", nodeName, len(expectedPods), len(gotPods))
				}
				for _, p := range nodeInfo.GetPods() {
					podName := p.GetPod().Name
					if !expectedPods.Has(podName) {
						t.Errorf("Unexpected pod %q on node %q", podName, nodeName)
					}
				}
				// Safety check that nodeInfoList's pods were also updated.
				for _, nInfo := range nodeInfos {
					if nInfo.Node().Name == nodeInfo.Node().Name {
						if diff := cmp.Diff(nodeInfo.GetPods(), nInfo.GetPods(), cmpopts.IgnoreUnexported(framework.PodInfo{})); diff != "" {
							t.Errorf("Unexpected nodeInfo state in nodeInfoList (-want +got):\n%s", diff)
						}
					}
				}
			}
		})
	}
}

func TestSnapshot_AssumeForgetAffinityAndPVC(t *testing.T) {
	node1 := st.MakeNode().Name("node-1").Obj()
	node2 := st.MakeNode().Name("node-2").Obj()

	affinityPod := st.MakePod().Name("affinity-pod").UID("affinity-pod").Node("node-1").
		PodAffinity("zone", &metav1.LabelSelector{MatchLabels: map[string]string{"foo": "bar"}}, st.PodAffinityWithRequiredReq).Obj()
	affinityPod2 := st.MakePod().Name("affinity-pod-2").UID("affinity-pod-2").Node("node-1").
		PodAffinity("zone", &metav1.LabelSelector{MatchLabels: map[string]string{"foo": "bar"}}, st.PodAffinityWithRequiredReq).Obj()
	antiAffinityPod := st.MakePod().Name("anti-affinity-pod").UID("anti-affinity-pod").Node("node-1").
		PodAntiAffinity("zone", &metav1.LabelSelector{MatchLabels: map[string]string{"foo": "bar"}}, st.PodAntiAffinityWithRequiredReq).Obj()
	antiAffinityPod2 := st.MakePod().Name("anti-affinity-pod-2").UID("anti-affinity-pod-2").Node("node-1").
		PodAntiAffinity("zone", &metav1.LabelSelector{MatchLabels: map[string]string{"foo": "bar"}}, st.PodAntiAffinityWithRequiredReq).Obj()
	bothPod := st.MakePod().Name("both-pod").UID("both-pod").Node("node-2").
		PodAffinity("zone", &metav1.LabelSelector{MatchLabels: map[string]string{"foo": "bar"}}, st.PodAffinityWithRequiredReq).
		PodAntiAffinity("zone", &metav1.LabelSelector{MatchLabels: map[string]string{"baz": "qux"}}, st.PodAntiAffinityWithRequiredReq).Obj()
	hostScopedAntiAffinityPod := st.MakePod().Name("host-scoped-aa").UID("host-scoped-aa").Node("node-1").
		PodAntiAffinity(v1.LabelHostname, &metav1.LabelSelector{MatchLabels: map[string]string{"foo": "bar"}}, st.PodAntiAffinityWithRequiredReq).Obj()
	mixedAntiAffinityPod := st.MakePod().Name("mixed-aa").UID("mixed-aa").Node("node-2").
		PodAntiAffinity(v1.LabelHostname, &metav1.LabelSelector{MatchLabels: map[string]string{"foo": "bar"}}, st.PodAntiAffinityWithRequiredReq).
		PodAntiAffinity("zone", &metav1.LabelSelector{MatchLabels: map[string]string{"baz": "qux"}}, st.PodAntiAffinityWithRequiredReq).Obj()
	pvcPod := st.MakePod().Name("pvc-pod").UID("pvc-pod").Namespace("ns").Node("node-1").PVC("my-pvc").Obj()
	// pvcPod2 references the same PVC as pvcPod on the same node, to exercise the
	// shared-PVC reference-counting path.
	pvcPod2 := st.MakePod().Name("pvc-pod-2").UID("pvc-pod-2").Namespace("ns").Node("node-1").PVC("my-pvc").Obj()
	mixedVolumePod := st.MakePod().Name("mixed-pod").UID("mixed-pod").Namespace("ns").Node("node-1").
		PVC("tracked-pvc").
		Volume(v1.Volume{Name: "empty", VolumeSource: v1.VolumeSource{EmptyDir: &v1.EmptyDirVolumeSource{}}}).
		Volume(v1.Volume{Name: "cm", VolumeSource: v1.VolumeSource{ConfigMap: &v1.ConfigMapVolumeSource{}}}).Obj()

	// Pods that are already part of the snapshot (passed to NewSnapshot, not
	// assumed). ForgetPod must never revert the indexes they contributed.
	preexistingAffinityPod := st.MakePod().Name("pre-affinity-pod").UID("pre-affinity-pod").Node("node-2").
		PodAffinity("zone", &metav1.LabelSelector{MatchLabels: map[string]string{"foo": "bar"}}, st.PodAffinityWithRequiredReq).Obj()
	preexistingAntiAffinityPod := st.MakePod().Name("pre-anti-pod").UID("pre-anti-pod").Node("node-2").
		PodAntiAffinity("zone", &metav1.LabelSelector{MatchLabels: map[string]string{"foo": "bar"}}, st.PodAntiAffinityWithRequiredReq).Obj()
	preexistingPVCPod := st.MakePod().Name("pre-pvc-pod").UID("pre-pvc-pod").Namespace("ns").Node("node-2").PVC("pre-pvc").Obj()
	// affinityPodNode2 is assumed onto node-2, which already hosts a pod with
	// affinity terms, to exercise the "no double-append" path.
	affinityPodNode2 := st.MakePod().Name("affinity-pod-n2").UID("affinity-pod-n2").Node("node-2").
		PodAffinity("zone", &metav1.LabelSelector{MatchLabels: map[string]string{"foo": "bar"}}, st.PodAffinityWithRequiredReq).Obj()
	// sharedPVCPod is assumed onto node-1 but references the same PVC as the
	// pre-existing preexistingPVCPod.
	sharedPVCPod := st.MakePod().Name("shared-pvc-pod").UID("shared-pvc-pod").Namespace("ns").Node("node-1").PVC("pre-pvc").Obj()

	mustPodInfo := func(pod *v1.Pod) *framework.PodInfo {
		podInfo, err := framework.NewPodInfo(pod)
		if err != nil {
			t.Fatalf("Failed to build PodInfo for %q: %v", pod.Name, err)
		}
		return podInfo
	}

	tests := []struct {
		name string
		// initialPods are part of the snapshot from the start (passed to
		// NewSnapshot). They are not assumed and must survive ForgetPod.
		initialPods  []*v1.Pod
		podsToAssume []*v1.Pod
		podsToForget []*v1.Pod
		// forgetAll calls forgetAllAssumedPods instead of forgetting podsToForget
		// one by one. It exercises the LIFO revert of all leftover assumed pods.
		forgetAll                         bool
		expectedAffinity                  sets.Set[string]
		expectedAntiAffinity              sets.Set[string]
		expectedNonHostScopedAntiAffinity sets.Set[string]
		expectedUsedPVCRefCounts          map[string]int
	}{
		{
			name:             "assume pod with required affinity",
			podsToAssume:     []*v1.Pod{affinityPod},
			expectedAffinity: sets.New("node-1"),
		},
		{
			name:         "assume pod with required anti-affinity",
			podsToAssume: []*v1.Pod{antiAffinityPod},
			// A pod declaring anti-affinity also counts as having affinity terms.
			expectedAffinity:                  sets.New("node-1"),
			expectedAntiAffinity:              sets.New("node-1"),
			expectedNonHostScopedAntiAffinity: sets.New("node-1"),
		},
		{
			name:                     "assume pod with a PVC volume",
			podsToAssume:             []*v1.Pod{pvcPod},
			expectedUsedPVCRefCounts: map[string]int{"ns/my-pvc": 1},
		},
		{
			name:         "forget pod with affinity returns to baseline",
			podsToAssume: []*v1.Pod{affinityPod},
			podsToForget: []*v1.Pod{affinityPod},
		},
		{
			name:         "forget pod with anti-affinity returns to baseline",
			podsToAssume: []*v1.Pod{antiAffinityPod},
			podsToForget: []*v1.Pod{antiAffinityPod},
		},
		{
			name:         "forget pod with PVC returns to baseline",
			podsToAssume: []*v1.Pod{pvcPod},
			podsToForget: []*v1.Pod{pvcPod},
		},
		{
			// AssumePod/ForgetPod are documented as LIFO, so we forget the
			// pod assumed last; node-1 must remain in the list because the
			// first pod still has affinity terms.
			name:             "two pods with affinity on the same node, forget the last assumed",
			podsToAssume:     []*v1.Pod{affinityPod, affinityPod2},
			podsToForget:     []*v1.Pod{affinityPod2},
			expectedAffinity: sets.New("node-1"),
		},
		{
			// Forgetting both assumed pods (in reverse order) must return the
			// affinity list to its empty baseline.
			name:         "two pods with affinity on the same node, forget both returns to baseline",
			podsToAssume: []*v1.Pod{affinityPod, affinityPod2},
			podsToForget: []*v1.Pod{affinityPod2, affinityPod},
		},
		{
			// Same as the affinity case above, but for required anti-affinity:
			// node-1 must remain in both lists because the first pod still has
			// (anti-)affinity terms.
			name:                              "two pods with anti-affinity on the same node, forget the last assumed",
			podsToAssume:                      []*v1.Pod{antiAffinityPod, antiAffinityPod2},
			podsToForget:                      []*v1.Pod{antiAffinityPod2},
			expectedAffinity:                  sets.New("node-1"),
			expectedAntiAffinity:              sets.New("node-1"),
			expectedNonHostScopedAntiAffinity: sets.New("node-1"),
		},
		{
			name:         "two pods with anti-affinity on the same node, forget both returns to baseline",
			podsToAssume: []*v1.Pod{antiAffinityPod, antiAffinityPod2},
			podsToForget: []*v1.Pod{antiAffinityPod2, antiAffinityPod},
		},
		{
			// Same as above, but for a PVC shared by two pods on the same node:
			// the key must remain tracked until the last referencing pod is
			// forgotten.
			name:                     "two pods sharing a PVC on the same node, forget the last assumed",
			podsToAssume:             []*v1.Pod{pvcPod, pvcPod2},
			podsToForget:             []*v1.Pod{pvcPod2},
			expectedUsedPVCRefCounts: map[string]int{"ns/my-pvc": 1},
		},
		{
			name:         "two pods sharing a PVC on the same node, forget both returns to baseline",
			podsToAssume: []*v1.Pod{pvcPod, pvcPod2},
			podsToForget: []*v1.Pod{pvcPod2, pvcPod},
		},
		{
			// forgetAllAssumedPods must revert every leftover assumed pod in
			// reverse assume order. Several pods are assumed across two nodes with
			// affinity, anti-affinity and a shared PVC; after forgetting them all
			// the snapshot must return to its empty baseline.
			name:         "forget all assumed pods returns to baseline",
			podsToAssume: []*v1.Pod{affinityPod, bothPod, pvcPod, pvcPod2},
			forgetAll:    true,
		},
		{
			name:                 "assume pod with host-scoped anti-affinity",
			podsToAssume:         []*v1.Pod{hostScopedAntiAffinityPod},
			expectedAffinity:     sets.New("node-1"),
			expectedAntiAffinity: sets.New("node-1"),
		},
		{
			name:         "forget pod with host-scoped anti-affinity returns to baseline",
			podsToAssume: []*v1.Pod{hostScopedAntiAffinityPod},
			podsToForget: []*v1.Pod{hostScopedAntiAffinityPod},
		},
		{
			name:                              "assume pod with mixed anti-affinity",
			podsToAssume:                      []*v1.Pod{mixedAntiAffinityPod},
			expectedAffinity:                  sets.New("node-2"),
			expectedAntiAffinity:              sets.New("node-2"),
			expectedNonHostScopedAntiAffinity: sets.New("node-2"),
		},
		{
			name:         "forget pod with mixed anti-affinity returns to baseline",
			podsToAssume: []*v1.Pod{mixedAntiAffinityPod},
			podsToForget: []*v1.Pod{mixedAntiAffinityPod},
		},
		{
			name:                              "pod with both affinity and anti-affinity terms",
			podsToAssume:                      []*v1.Pod{bothPod},
			expectedAffinity:                  sets.New("node-2"),
			expectedAntiAffinity:              sets.New("node-2"),
			expectedNonHostScopedAntiAffinity: sets.New("node-2"),
		},
		{
			name:                     "pod with mixed volumes only tracks the PVC",
			podsToAssume:             []*v1.Pod{mixedVolumePod},
			expectedUsedPVCRefCounts: map[string]int{"ns/tracked-pvc": 1},
		},
		{
			// node-2 already hosts a pod with affinity terms, so assuming
			// another one must not append node-2 to the list a second time.
			name:             "assume affinity pod on a node that already has affinity pods",
			initialPods:      []*v1.Pod{preexistingAffinityPod},
			podsToAssume:     []*v1.Pod{affinityPodNode2},
			expectedAffinity: sets.New("node-2"),
		},
		{
			// Forgetting the assumed pod must keep node-2 in the list because
			// the pre-existing pod still declares affinity terms.
			name:             "forget assumed pod keeps the pre-existing affinity entry",
			initialPods:      []*v1.Pod{preexistingAffinityPod},
			podsToAssume:     []*v1.Pod{affinityPodNode2},
			podsToForget:     []*v1.Pod{affinityPodNode2},
			expectedAffinity: sets.New("node-2"),
		},
		{
			// The assumed pod shares a PVC with a pre-existing pod, so the key
			// is already tracked; ForgetPod must not drop it.
			name:                     "forget assumed pod keeps a PVC shared with a pre-existing pod",
			initialPods:              []*v1.Pod{preexistingPVCPod},
			podsToAssume:             []*v1.Pod{sharedPVCPod},
			podsToForget:             []*v1.Pod{sharedPVCPod},
			expectedUsedPVCRefCounts: map[string]int{"ns/pre-pvc": 1},
		},
		{
			// Pre-existing affinity, anti-affinity and PVC state on node-2,
			// plus several pods assumed onto node-1 and partially forgotten in
			// reverse order. node-1 must appear in the affinity list exactly
			// once even though two assumed pods declare affinity terms there.
			name:                              "pre-existing state with multiple assume and partial forget",
			initialPods:                       []*v1.Pod{preexistingAffinityPod, preexistingAntiAffinityPod, preexistingPVCPod},
			podsToAssume:                      []*v1.Pod{affinityPod, pvcPod, antiAffinityPod},
			podsToForget:                      []*v1.Pod{antiAffinityPod, pvcPod},
			expectedAffinity:                  sets.New("node-1", "node-2"),
			expectedAntiAffinity:              sets.New("node-2"),
			expectedNonHostScopedAntiAffinity: sets.New("node-2"),
			expectedUsedPVCRefCounts:          map[string]int{"ns/pre-pvc": 1},
		},
	}

	for _, fastPathEnabled := range []bool{true, false} {
		for _, tt := range tests {
			t.Run(fmt.Sprintf("%s/fastPath=%v", tt.name, fastPathEnabled), func(t *testing.T) {
				logger, _ := ktesting.NewTestContext(t)
				featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
					features.InterPodAffinityHostnameFastPath: fastPathEnabled,
				})
				snapshot := NewSnapshot(tt.initialPods, []*v1.Node{node1, node2})

				for _, p := range tt.podsToAssume {
					if err := snapshot.AssumePod(mustPodInfo(p)); err != nil {
						t.Fatalf("Failed to assume pod %q: %v", p.Name, err)
					}
				}
				if tt.forgetAll {
					snapshot.forgetAllAssumedPods(logger)
					if len(snapshot.assumedPodStates) != 0 {
						t.Errorf("Expected assumedPodStates to be empty after forgetAll, but has %d entries", len(snapshot.assumedPodStates))
					}
					if len(snapshot.assumedPodKeys) != 0 {
						t.Errorf("Expected assumedPodKeys to be empty after forgetAll, but has %d entries", len(snapshot.assumedPodKeys))
					}
				} else {
					for _, p := range tt.podsToForget {
						if err := snapshot.ForgetPod(logger, p); err != nil {
							t.Fatalf("Failed to forget pod %q: %v", p.Name, err)
						}
					}
				}

				affinityList, err := snapshot.HavePodsWithAffinityList()
				if err != nil {
					t.Fatalf("HavePodsWithAffinityList failed: %v", err)
				}
				gotAffinity := sets.New[string]()
				for _, n := range affinityList {
					gotAffinity.Insert(n.Node().Name)
				}
				wantAffinity := tt.expectedAffinity
				if wantAffinity == nil {
					wantAffinity = sets.New[string]()
				}
				if diff := cmp.Diff(wantAffinity, gotAffinity); diff != "" {
					t.Errorf("Unexpected affinity node list (-want +got):\n%s", diff)
				}

				antiAffinityList, err := snapshot.HavePodsWithRequiredAntiAffinityList()
				if err != nil {
					t.Fatalf("HavePodsWithRequiredAntiAffinityList failed: %v", err)
				}
				gotAntiAffinity := sets.New[string]()
				for _, n := range antiAffinityList {
					gotAntiAffinity.Insert(n.Node().Name)
				}
				wantAntiAffinity := tt.expectedAntiAffinity
				if wantAntiAffinity == nil {
					wantAntiAffinity = sets.New[string]()
				}
				if diff := cmp.Diff(wantAntiAffinity, gotAntiAffinity); diff != "" {
					t.Errorf("Unexpected anti-affinity node list (-want +got):\n%s", diff)
				}

				nonHostScopedAntiAffinityList, err := snapshot.HavePodsWithRequiredNonHostScopedAntiAffinityList()
				if err != nil {
					t.Fatalf("HavePodsWithRequiredNonHostScopedAntiAffinityList failed: %v", err)
				}
				gotNonHostScopedAntiAffinity := sets.New[string]()
				for _, n := range nonHostScopedAntiAffinityList {
					gotNonHostScopedAntiAffinity.Insert(n.Node().Name)
				}
				wantNonHostScopedAntiAffinity := tt.expectedNonHostScopedAntiAffinity
				if wantNonHostScopedAntiAffinity == nil || !fastPathEnabled {
					wantNonHostScopedAntiAffinity = sets.New[string]()
				}
				if diff := cmp.Diff(wantNonHostScopedAntiAffinity, gotNonHostScopedAntiAffinity); diff != "" {
					t.Errorf("Unexpected non-host-scoped anti-affinity node list (-want +got):\n%s", diff)
				}

				wantPVC := tt.expectedUsedPVCRefCounts
				if wantPVC == nil {
					wantPVC = map[string]int{}
				}
				if diff := cmp.Diff(wantPVC, snapshot.usedPVCRefCounts); diff != "" {
					t.Errorf("Unexpected usedPVCRefCounts (-want +got):\n%s", diff)
				}
			})
		}
	}
}

func TestSnapshot_Placement(t *testing.T) {
	tt := []struct {
		name           string
		initialNodes   []string
		placementNodes []string
		testFn         func(t *testing.T, snapshot *Snapshot, placement *fwk.Placement)
	}{
		{
			name:           "When placement is not set, nodes in placement are same as nodes in snapshot",
			initialNodes:   []string{"n1", "n2", "n3"},
			placementNodes: []string{}, // unused
			testFn: func(t *testing.T, snapshot *Snapshot, placement *fwk.Placement) {
				// We intentionally don't use snapshot.AssumePlacement here
				numNodes := snapshot.NumNodesInPlacement()
				if numNodes != 3 {
					t.Errorf("unexpected number of nodes from NumNodesInPlacement, want: %v, got: %v", 3, numNodes)
				}
				nodes, err := snapshot.ListNodesInPlacement()
				if err != nil {
					t.Fatalf("unexpected error from ListNodesInPlacement %v", err)
				}
				if len(nodes) != 3 {
					t.Errorf("unexpected number of nodes from ListNodesInPlacement, want: %v, got: %v", 3, len(nodes))
				}
				_, err = snapshot.GetNodeInPlacement("n1")
				if err != nil {
					t.Errorf("expected GetNodeInPlacement to find node but instead got unexpected error %v", err)
				}
			},
		},
		{
			name:           "When placement is set, nodes in placement are the nodes from the provided placement",
			initialNodes:   []string{"n1", "n2", "n3"},
			placementNodes: []string{"n2", "n3"},
			testFn: func(t *testing.T, snapshot *Snapshot, placement *fwk.Placement) {
				err := snapshot.AssumePlacement(placement)
				if err != nil {
					t.Fatalf("got unexpected error from AssumePlacement %v", err)
				}
				numNodes := snapshot.NumNodesInPlacement()
				if numNodes != 2 {
					t.Errorf("unexpected number of nodes from NumNodesInPlacement, want: %v, got: %v", 2, numNodes)
				}
				nodes, err := snapshot.ListNodesInPlacement()
				if err != nil {
					t.Fatalf("unexpected error from ListNodesInPlacement %v", err)
				}
				if len(nodes) != 2 {
					t.Errorf("unexpected number of nodes from ListNodesInPlacement, want: %v, got: %v", 2, len(nodes))
				}
				_, err = snapshot.GetNodeInPlacement("n1")
				if err == nil {
					t.Errorf("expected GetNodeInPlacement not to find node but instead got nil error")
				}
				_, err = snapshot.GetNodeInPlacement("n3")
				if err != nil {
					t.Errorf("expected GetNodeInPlacement to find node but instead got unexpected error %v", err)
				}
			},
		},
		{
			name:           "When placement is set, List and Get are not affected and still use snapshot nodes",
			initialNodes:   []string{"n1", "n2", "n3"},
			placementNodes: []string{"n2", "n3"},
			testFn: func(t *testing.T, snapshot *Snapshot, placement *fwk.Placement) {
				err := snapshot.AssumePlacement(placement)
				if err != nil {
					t.Fatalf("got unexpected error from AssumePlacement %v", err)
				}
				nodes, err := snapshot.List()
				if err != nil {
					t.Fatalf("unexpected error from List %v", err)
				}
				if len(nodes) != 3 {
					t.Errorf("unexpected number of nodes from ListNodesInPlacement, want: %v, got: %v", 3, len(nodes))
				}
				_, err = snapshot.Get("n1")
				if err != nil {
					t.Errorf("expected Get to find node but instead got unexpected error %v", err)
				}
			},
		},
		{
			name:           "When placement is cleared through ForgetPlacement, nodes in placement are same as nodes in snapshot",
			initialNodes:   []string{"n1", "n2", "n3"},
			placementNodes: []string{"n2", "n3"},
			testFn: func(t *testing.T, snapshot *Snapshot, placement *fwk.Placement) {
				err := snapshot.AssumePlacement(placement)
				if err != nil {
					t.Fatalf("got unexpected error from AssumePlacement %v", err)
				}
				snapshot.ForgetPlacement()
				numNodes := snapshot.NumNodesInPlacement()
				if numNodes != 3 {
					t.Errorf("unexpected number of nodes from NumNodesInPlacement, want: %v, got: %v", 3, numNodes)
				}
				nodes, err := snapshot.ListNodesInPlacement()
				if err != nil {
					t.Fatalf("unexpected error from ListNodesInPlacement %v", err)
				}
				if len(nodes) != 3 {
					t.Errorf("unexpected number of nodes from ListNodesInPlacement, want: %v, got: %v", 3, len(nodes))
				}
				_, err = snapshot.GetNodeInPlacement("n1")
				if err != nil {
					t.Errorf("expected GetNodeInPlacement to find node but instead got unexpected error %v", err)
				}
			},
		},
		{
			name:           "When placement uses nodes that point to a different instance than snapshot, AssumePlacement returns error and placement is not set",
			initialNodes:   []string{"n1", "n2", "n3"},
			placementNodes: []string{"n2"},
			testFn: func(t *testing.T, snapshot *Snapshot, placement *fwk.Placement) {
				placement.Nodes[0] = placement.Nodes[0].Snapshot()
				err := snapshot.AssumePlacement(placement)
				if err == nil {
					t.Fatalf("expected AssumePlacement to return error due to no match between placement and snapshot node instance but got nil")
				}
				// ensure the placement is cleared
				numNodes := snapshot.NumNodesInPlacement()
				if numNodes != 3 {
					t.Errorf("unexpected number of nodes from NumNodesInPlacement, want: %v, got: %v", 3, numNodes)
				}
				nodes, err := snapshot.ListNodesInPlacement()
				if err != nil {
					t.Fatalf("unexpected error from ListNodesInPlacement %v", err)
				}
				if len(nodes) != 3 {
					t.Errorf("unexpected number of nodes from ListNodesInPlacement, want: %v, got: %v", 3, len(nodes))
				}
				_, err = snapshot.GetNodeInPlacement("n1")
				if err != nil {
					t.Errorf("expected GetNodeInPlacement to find node but instead got unexpected error %v", err)
				}
			},
		},
		{
			name:           "When placement is set, the effect of AssumePod is visible in nodes in placement",
			initialNodes:   []string{"n1", "n2", "n3"},
			placementNodes: []string{"n2"},
			testFn: func(t *testing.T, snapshot *Snapshot, placement *fwk.Placement) {
				err := snapshot.AssumePlacement(placement)
				if err != nil {
					t.Fatalf("unexpected error from AssumePlacement %v", err)
				}
				pod := st.MakePod().Name("pod-1").UID("pod-1").Node("n2").Obj()
				podInfo, err := framework.NewPodInfo(pod)
				if err != nil {
					t.Fatalf("unexpected error from NewPodInfo %v", err)
				}
				err = snapshot.AssumePod(podInfo)
				if err != nil {
					t.Fatalf("unexpected error from AssumePod: %v", err)
				}
				nodes, err := snapshot.ListNodesInPlacement()
				if err != nil {
					t.Fatalf("unexpected error from ListNodesInPlacement %v", err)
				}
				if len(nodes) != 1 {
					t.Fatalf("unexpected number of nodes from ListNodesInPlacement, want: %v, got: %v", 1, len(nodes))
				}
				node, err := snapshot.GetNodeInPlacement("n2")
				if err != nil {
					t.Fatalf("expected GetNodeInPlacement to find node but instead got unexpected error %v", err)
				}
				if nodes[0] != node {
					t.Errorf("node from ListNodesInPlacement is not the same instance as from GetNodeInPlacement")
				}
				snapshotNode, err := snapshot.Get("n2")
				if err != nil {
					t.Fatalf("expected Get to find node but instead of unexpected error: %v", err)
				}
				if snapshotNode != node {
					t.Fatalf("node from Get is not the same instance as from GetNodeInPlacement")
				}
				pods := node.GetPods()
				if len(pods) != 1 {
					t.Fatalf("unexpected number of pods on node, want: %v, got: %v", 1, len(pods))
				}
				if diff := cmp.Diff(podInfo, pods[0], cmpopts.IgnoreUnexported(framework.PodInfo{})); diff != "" {
					t.Errorf("pod from placement is not equal to pod from snapshot (-want +got):\n%s", diff)
				}
			},
		},
	}
	for _, tc := range tt {
		t.Run(tc.name, func(t *testing.T) {
			initialNodes := []*v1.Node{}
			for _, n := range tc.initialNodes {
				initialNodes = append(initialNodes, &v1.Node{ObjectMeta: metav1.ObjectMeta{Name: n}})
			}

			snapshot := NewSnapshot([]*v1.Pod{}, initialNodes)
			placementNodes := []fwk.NodeInfo{}
			for _, n := range tc.placementNodes {
				node, ok := snapshot.nodeInfoMap[n]
				if !ok {
					node = framework.NewNodeInfo()
					node.SetNode(&v1.Node{ObjectMeta: metav1.ObjectMeta{Name: n}})
				}
				placementNodes = append(placementNodes, node)
			}

			tc.testFn(t, snapshot, &fwk.Placement{
				Nodes: placementNodes,
			})
		})
	}
}

func TestSnapshot_Mutations(t *testing.T) {
	podWithAffinity := st.MakePod().Name("p-aff").Namespace("ns").UID("p-aff").PodAffinity("key", &metav1.LabelSelector{MatchLabels: map[string]string{"key": "value"}}, st.PodAffinityWithRequiredReq).Node("node-1").Obj()
	podWithAntiAffinity := st.MakePod().Name("p-anti").Namespace("ns").UID("p-anti").PodAntiAffinity("key", &metav1.LabelSelector{MatchLabels: map[string]string{"key": "value"}}, st.PodAntiAffinityWithRequiredReq).Node("node-1").Obj()

	tests := []struct {
		name           string
		initialPods    []*v1.Pod
		initialNodes   []*v1.Node
		modifySnapshot func(klog.Logger, *Snapshot)
	}{
		{
			name: "Modify NodeInfo (Add Pod)",
			initialNodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "node-1"}},
			},
			modifySnapshot: func(_ klog.Logger, s *Snapshot) {
				node := s.nodeInfoMap["node-1"]
				pod := st.MakePod().Name("p1").Node("node-1").Obj()
				node.AddPod(pod)
			},
		},
		{
			name: "Modify havePodsWithAffinityNodeInfoList (Add)",
			initialNodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "node-1", Labels: map[string]string{"key": "value"}}},
			},
			modifySnapshot: func(_ klog.Logger, s *Snapshot) {
				node := s.nodeInfoMap["node-1"]
				node.AddPod(podWithAffinity)
				s.havePodsWithAffinityNodeInfoList = append(s.havePodsWithAffinityNodeInfoList, node)
			},
		},
		{
			name: "Modify havePodsWithRequiredAntiAffinityNodeInfoList (Remove)",
			initialPods: []*v1.Pod{
				podWithAntiAffinity,
			},
			initialNodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "node-1", Labels: map[string]string{"key": "value"}}},
			},
			modifySnapshot: func(logger klog.Logger, s *Snapshot) {
				node := s.nodeInfoMap["node-1"]
				if err := node.RemovePod(logger, podWithAntiAffinity); err != nil {
					t.Fatalf("Failed to remove pod: %v", err)
				}
				s.havePodsWithRequiredAntiAffinityNodeInfoList = []fwk.NodeInfo{}
			},
		},
		{
			name: "Modify havePodsWithRequiredNonHostScopedAntiAffinityNodeInfoList (Remove)",
			initialPods: []*v1.Pod{
				podWithAntiAffinity,
			},
			initialNodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "node-1", Labels: map[string]string{"key": "value"}}},
			},
			modifySnapshot: func(logger klog.Logger, s *Snapshot) {
				node := s.nodeInfoMap["node-1"]
				if err := node.RemovePod(logger, podWithAntiAffinity); err != nil {
					t.Fatalf("Failed to remove pod: %v", err)
				}
				s.havePodsWithRequiredNonHostScopedAntiAffinityNodeInfoList = []fwk.NodeInfo{}
			},
		},
		{
			name: "Modify nodeInfoList directly",
			initialNodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "node-1"}},
				{ObjectMeta: metav1.ObjectMeta{Name: "node-2"}},
			},
			modifySnapshot: func(_ klog.Logger, s *Snapshot) {
				// Reverse the list
				s.nodeInfoList[0], s.nodeInfoList[1] = s.nodeInfoList[1], s.nodeInfoList[0]
			},
		},
		{
			name: "Modify usedPVCRefCounts (Add/Modify)",
			initialPods: []*v1.Pod{
				st.MakePod().Name("p1").Namespace("ns").Node("node-1").PVC("pvc-1").Obj(),
			},
			initialNodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "node-1"}},
			},
			modifySnapshot: func(_ klog.Logger, s *Snapshot) {
				s.usedPVCRefCounts["ns/pvc-1"]++
				s.usedPVCRefCounts["ns/pvc-2"] = 1
			},
		},
		{
			name: "Modify usedPVCRefCounts (Remove)",
			initialPods: []*v1.Pod{
				st.MakePod().Name("p1").Namespace("ns").Node("node-1").PVC("pvc-1").Obj(),
			},
			initialNodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "node-1"}},
			},
			modifySnapshot: func(_ klog.Logger, s *Snapshot) {
				delete(s.usedPVCRefCounts, "ns/pvc-1")
			},
		},
	}

	for _, interPodAffinityHostnameFastPathEnabled := range []bool{true, false} {
		for _, tt := range tests {
			t.Run(fmt.Sprintf("%s/InterPodAffinityHostnameFastPath=%v", tt.name, interPodAffinityHostnameFastPathEnabled), func(t *testing.T) {
				logger, _ := ktesting.NewTestContext(t)
				featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InterPodAffinityHostnameFastPath, interPodAffinityHostnameFastPathEnabled)
				s := NewSnapshot(tt.initialPods, tt.initialNodes)

				// Store original state for deep verification
				origNodeInfoMap, origNodeInfoList, origAffinityList, origAntiAffinityList, origUsedPVCRefCounts, origPGStates, origNonHostScopedAntiAffinityList := simplifySnapshot(s)

				err := s.StartMutations()
				if err != nil {
					t.Fatalf("failed to prepare a backup")
				}
				tt.modifySnapshot(logger, s)
				err = s.EndMutations()
				if err != nil {
					t.Fatalf("failed to restore a backup")
				}

				// Get state after for verification
				postRestoreNodeInfoMap, postRestoreNodeInfoList, postRestoreAffinityList, postRestoreAntiAffinityList, postRestoreUsedPVCRefCounts, postRestorePGStates, postRestoreNonHostScopedAntiAffinityList := simplifySnapshot(s)

				if diff := cmp.Diff(origNodeInfoMap, postRestoreNodeInfoMap); diff != "" {
					t.Errorf("nodeInfoMap mismatch (-want +got):\n%s", diff)
				}
				if diff := cmp.Diff(origNodeInfoList, postRestoreNodeInfoList); diff != "" {
					t.Errorf("nodeInfoList mismatch (-want +got):\n%s", diff)
				}
				if diff := cmp.Diff(origAffinityList, postRestoreAffinityList); diff != "" {
					t.Errorf("havePodsWithAffinityNodeInfoList mismatch (-want +got):\n%s", diff)
				}
				if diff := cmp.Diff(origAntiAffinityList, postRestoreAntiAffinityList); diff != "" {
					t.Errorf("havePodsWithRequiredAntiAffinityNodeInfoList mismatch (-want +got):\n%s", diff)
				}
				if diff := cmp.Diff(origUsedPVCRefCounts, postRestoreUsedPVCRefCounts); diff != "" {
					t.Errorf("usedPVCRefCounts mismatch (-want +got):\n%s", diff)
				}
				if diff := cmp.Diff(origPGStates, postRestorePGStates); diff != "" {
					t.Errorf("podGroupStates mismatch (-want +got):\n%s", diff)
				}
				if diff := cmp.Diff(origNonHostScopedAntiAffinityList, postRestoreNonHostScopedAntiAffinityList); diff != "" {
					t.Errorf("havePodsWithRequiredNonHostScopedAntiAffinityNodeInfoList mismatch (-want +got):\n%s", diff)
				}
			})
		}
	}
}

// simplifySnapshot for comparison in unit tests
func simplifySnapshot(s *Snapshot) (map[string][]string, []string, []string, []string, map[string]int, map[string][]string, []string) {
	nodeInfoMap := make(map[string][]string)
	var nodeInfoList []string
	var affinityList []string
	var antiAffinityList []string
	usedPVCRefCounts := make(map[string]int)
	pgStates := make(map[string][]string)
	var nonHostScopedAntiAffinityList []string
	for _, nodeInfo := range s.nodeInfoMap {
		for _, p := range nodeInfo.GetPods() {
			nodeInfoMap[nodeInfo.Node().Name] = append(nodeInfoMap[nodeInfo.Node().Name], p.GetPod().Name)
		}
	}
	for _, nodeInfo := range s.nodeInfoList {
		nodeInfoList = append(nodeInfoList, nodeInfo.Node().Name)
	}
	for _, nodeInfo := range s.havePodsWithAffinityNodeInfoList {
		affinityList = append(affinityList, nodeInfo.Node().Name)
	}
	for _, nodeInfo := range s.havePodsWithRequiredAntiAffinityNodeInfoList {
		antiAffinityList = append(antiAffinityList, nodeInfo.Node().Name)
	}
	maps.Copy(usedPVCRefCounts, s.usedPVCRefCounts)

	if s.genericWorkloadEnabled {
		for key, pgs := range s.podGroupStates {
			var podNames []string
			for _, p := range pgs.ScheduledPods() {
				podNames = append(podNames, p.Name)
			}
			sort.Strings(podNames)
			pgStates[key.String()] = podNames
		}
	}

	for _, nodeInfo := range s.havePodsWithRequiredNonHostScopedAntiAffinityNodeInfoList {
		nonHostScopedAntiAffinityList = append(nonHostScopedAntiAffinityList, nodeInfo.Node().Name)
	}
	return nodeInfoMap, nodeInfoList, affinityList, antiAffinityList, usedPVCRefCounts, pgStates, nonHostScopedAntiAffinityList
}

func TestSnapshot_MultipleMutations(t *testing.T) {
	s := NewSnapshot(nil, nil)

	err := s.StartMutations()
	if err != nil {
		t.Fatalf("failed to start mutations: %v", err)
	}

	err = s.StartMutations()
	if err == nil {
		t.Fatalf("expected error when stacking mutations, got nil")
	}

	expectedErr := "cannot stack mutations"
	if err.Error() != expectedErr {
		t.Errorf("expected error %q, got %q", expectedErr, err.Error())
	}

	// End the previous mutations, and now it should work again
	err = s.EndMutations()
	if err != nil {
		t.Fatalf("failed to end mutations: %v", err)
	}

	err = s.StartMutations()
	if err != nil {
		t.Fatalf("failed to start mutations after ending: %v", err)
	}
}

func TestSnapshot_EndMutationsWithoutStartMutations(t *testing.T) {
	s := NewSnapshot(nil, nil)

	err := s.EndMutations()
	if err == nil {
		t.Fatalf("expected error when not starting mutations, got nil")
	}

	expectedErr := "no mutation session started"
	if err.Error() != expectedErr {
		t.Errorf("expected error %q, got %q", expectedErr, err.Error())
	}
}

func TestSnapshot_CreateUsedPVCRefCounts(t *testing.T) {
	tests := []struct {
		name                string
		nodeInfoMap         map[string]*framework.NodeInfo
		expectedPVCRefCount map[string]int
	}{
		{
			name:                "empty map should generate empty counts",
			nodeInfoMap:         map[string]*framework.NodeInfo{},
			expectedPVCRefCount: map[string]int{},
		},
		{
			name: "1 single node with one PVC should produce a ref count of 1",
			nodeInfoMap: map[string]*framework.NodeInfo{
				"test-node-1": {
					PVCRefCounts: map[string]int{
						"test-pvc-1": 1,
					},
				},
			},
			expectedPVCRefCount: map[string]int{
				"test-pvc-1": 1,
			},
		},
		{
			name: "2 nodes sharing the same PVC should accumulate ref count to 2",
			nodeInfoMap: map[string]*framework.NodeInfo{
				"test-node-1": {
					PVCRefCounts: map[string]int{
						"test-pvc-1": 1,
					},
				},
				"test-node-2": {
					PVCRefCounts: map[string]int{
						"test-pvc-1": 1,
					},
				},
			},
			expectedPVCRefCount: map[string]int{
				"test-pvc-1": 2,
			},
		},
		{
			name: "2 nodes with mixed shared and unique PVCs should produce correct ref counts",
			nodeInfoMap: map[string]*framework.NodeInfo{
				"test-node-1": {
					PVCRefCounts: map[string]int{
						"test-pvc-1": 1,
						"test-pvc-2": 1,
					},
				},
				"test-node-2": {
					PVCRefCounts: map[string]int{
						"test-pvc-1": 1,
						"test-pvc-3": 1,
					},
				},
			},
			expectedPVCRefCount: map[string]int{
				"test-pvc-1": 2,
				"test-pvc-2": 1,
				"test-pvc-3": 1,
			},
		},
		{
			name: "2 nodes with per-node PVC counts greater than one should sum across nodes",
			nodeInfoMap: map[string]*framework.NodeInfo{
				"test-node-1": {
					PVCRefCounts: map[string]int{
						"test-pvc-1": 1,
						"test-pvc-2": 2,
						"test-pvc-3": 1,
					},
				},
				"test-node-2": {
					PVCRefCounts: map[string]int{
						"test-pvc-1": 1,
						"test-pvc-2": 1,
						"test-pvc-3": 2,
					},
				},
			},
			expectedPVCRefCount: map[string]int{
				"test-pvc-1": 2,
				"test-pvc-2": 3,
				"test-pvc-3": 3,
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			actual := createUsedPVCRefCounts(tt.nodeInfoMap)
			if diff := cmp.Diff(actual, tt.expectedPVCRefCount); diff != "" {
				t.Errorf("Unexpected pvcRefCount (-want, +got):\n%s", diff)
			}
		})
	}
}

func TestSnapshot_AddRemovePodWithoutMutations(t *testing.T) {
	node := st.MakeNode().Name("node-1").Obj()
	pod := st.MakePod().Name("p1").Node("node-1").Obj()
	podInfo, _ := framework.NewPodInfo(pod)

	tests := []struct {
		name        string
		podToAdd    *framework.PodInfo
		podToRemove *v1.Pod
	}{
		{
			name:     "AddPod without mutation session should fail",
			podToAdd: podInfo,
		},
		{
			name:        "RemovePod without mutation session should fail",
			podToRemove: pod,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			logger, _ := ktesting.NewTestContext(t)
			s := NewSnapshot([]*v1.Pod{pod}, []*v1.Node{node})
			var err error
			if tt.podToAdd != nil {
				err = s.AddPod(tt.podToAdd, tt.podToAdd.Pod.Spec.NodeName)
			}
			if tt.podToRemove != nil {
				err = s.RemovePod(logger, tt.podToRemove, tt.podToRemove.Spec.NodeName)
			}
			if err == nil {
				t.Fatalf("expected error, got nil")
			}
		})
	}
}

// snapshotContent is a comparable view of the snapshot data that adding and removing a pod maintains.
type snapshotContent struct {
	// The lists are sorted, so that the comparison ignores the order but still sees duplicates.
	podsOnNode                   map[string][]string
	nodesWithAffinity            []string
	nodesWithAntiAffinity        []string
	nodesWithNonHostAntiAffinity []string
	usedPVCRefCounts             map[string]int
	scheduledPodGroupPods        map[string][]string
	nodeGenerations              map[string]int64
}

func snapshotContentOf(s *Snapshot) snapshotContent {
	nodeInfoMap, _, affinityList, antiAffinityList, usedPVCRefCounts, pgStates, nonHostScopedAntiAffinityList := simplifySnapshot(s)
	slices.Sort(affinityList)
	slices.Sort(antiAffinityList)
	slices.Sort(nonHostScopedAntiAffinityList)
	for _, podNames := range nodeInfoMap {
		slices.Sort(podNames)
	}
	content := snapshotContent{
		podsOnNode:                   nodeInfoMap,
		nodesWithAffinity:            affinityList,
		nodesWithAntiAffinity:        antiAffinityList,
		nodesWithNonHostAntiAffinity: nonHostScopedAntiAffinityList,
		usedPVCRefCounts:             usedPVCRefCounts,
		scheduledPodGroupPods:        pgStates,
		nodeGenerations:              make(map[string]int64),
	}
	for nodeName, nodeInfo := range s.nodeInfoMap {
		content.nodeGenerations[nodeName] = nodeInfo.Generation
	}
	return content
}

// TestSnapshot_AddRemovePodOutsideMutations verifies AddPodOutsideMutations and RemovePodOutsideMutations:
// the generation of the NodeInfo stays the same, a mutation session that is started afterwards keeps the change,
// and the opposite operation reverts the change.
func TestSnapshot_AddRemovePodOutsideMutations(t *testing.T) {
	pgName := "pg-1"
	plainPod := st.MakePod().Name("p-plain").Namespace("ns").UID("p-plain").Node("node-1").Obj()
	podWithAffinity := st.MakePod().Name("p-aff").Namespace("ns").UID("p-aff").PodAffinity("key", &metav1.LabelSelector{MatchLabels: map[string]string{"key": "value"}}, st.PodAffinityWithRequiredReq).Node("node-1").Obj()
	otherPodWithAffinity := st.MakePod().Name("p-aff-2").Namespace("ns").UID("p-aff-2").PodAffinity("key", &metav1.LabelSelector{MatchLabels: map[string]string{"key": "value"}}, st.PodAffinityWithRequiredReq).Node("node-2").Obj()
	podWithAntiAffinity := st.MakePod().Name("p-anti").Namespace("ns").UID("p-anti").PodAntiAffinity("key", &metav1.LabelSelector{MatchLabels: map[string]string{"key": "value"}}, st.PodAntiAffinityWithRequiredReq).Node("node-1").Obj()
	podWithPVC := st.MakePod().Name("p-pvc").Namespace("ns").UID("p-pvc").PVC("pvc-1").Node("node-1").Obj()
	otherPodWithPVC := st.MakePod().Name("p-pvc-2").Namespace("ns").UID("p-pvc-2").PVC("pvc-1").Node("node-2").Obj()
	podInGroup := st.MakePod().Name("p-pg").Namespace("ns").UID("p-pg").PodGroupName(pgName).Node("node-1").Obj()
	podInUnknownGroup := st.MakePod().Name("p-pg-unknown").Namespace("ns").UID("p-pg-unknown").PodGroupName("unknown-pg").Node("node-1").Obj()
	nodes := []*v1.Node{st.MakeNode().Name("node-1").Obj(), st.MakeNode().Name("node-2").Obj()}
	podGroups := []*schedulingv1beta1.PodGroup{st.MakePodGroup().Name(pgName).Namespace("ns").Obj()}

	tests := []struct {
		name        string
		initialPods []*v1.Pod
		pod         *v1.Pod
		// removeFirst tells that the pod is one of initialPods: it is removed and then added back.
		// Otherwise, it is added and then removed.
		removeFirst bool
	}{
		{
			name:        "remove and add back a plain pod",
			initialPods: []*v1.Pod{plainPod},
			pod:         plainPod,
			removeFirst: true,
		},
		{
			name:        "remove and add back the only pod with affinity on the node",
			initialPods: []*v1.Pod{plainPod, podWithAffinity},
			pod:         podWithAffinity,
			removeFirst: true,
		},
		{
			name:        "remove and add back the only pod with affinity on one of two nodes with affinity",
			initialPods: []*v1.Pod{podWithAffinity, otherPodWithAffinity},
			pod:         podWithAffinity,
			removeFirst: true,
		},
		{
			name:        "remove and add back the only pod with anti-affinity on the node",
			initialPods: []*v1.Pod{plainPod, podWithAntiAffinity},
			pod:         podWithAntiAffinity,
			removeFirst: true,
		},
		{
			name:        "remove and add back the only user of a PVC",
			initialPods: []*v1.Pod{podWithPVC},
			pod:         podWithPVC,
			removeFirst: true,
		},
		{
			name:        "remove and add back one of two users of a PVC",
			initialPods: []*v1.Pod{podWithPVC, otherPodWithPVC},
			pod:         podWithPVC,
			removeFirst: true,
		},
		{
			name:        "remove and add back a pod group member",
			initialPods: []*v1.Pod{plainPod, podInGroup},
			pod:         podInGroup,
			removeFirst: true,
		},
		{
			name:        "add and remove a pod with affinity",
			initialPods: []*v1.Pod{plainPod},
			pod:         podWithAffinity,
		},
		{
			name:        "add and remove a pod with anti-affinity",
			initialPods: []*v1.Pod{plainPod},
			pod:         podWithAntiAffinity,
		},
		{
			name:        "add and remove a user of a PVC",
			initialPods: []*v1.Pod{otherPodWithPVC},
			pod:         podWithPVC,
		},
		{
			name:        "add and remove a pod group member",
			initialPods: []*v1.Pod{plainPod},
			pod:         podInGroup,
		},
		{
			name:        "add and remove a pod of a pod group that the snapshot does not have",
			initialPods: []*v1.Pod{plainPod},
			pod:         podInUnknownGroup,
		},
	}

	for _, fastPathEnabled := range []bool{true, false} {
		for _, tt := range tests {
			t.Run(fmt.Sprintf("%s/fastPath=%v", tt.name, fastPathEnabled), func(t *testing.T) {
				logger, _ := ktesting.NewTestContext(t)
				featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
					features.GenericWorkload:                  true,
					features.InterPodAffinityHostnameFastPath: fastPathEnabled,
				})
				s := NewTestSnapshotWithPodGroups(tt.initialPods, nodes, podGroups, nil)
				nodeName := tt.pod.Spec.NodeName
				podInfo, err := framework.NewPodInfo(tt.pod)
				if err != nil {
					t.Fatalf("failed to create pod info: %v", err)
				}
				add := func(inSession bool) error {
					if inSession {
						return s.AddPod(podInfo, nodeName)
					}
					return s.AddPodOutsideMutations(podInfo)
				}
				remove := func(inSession bool) error {
					if inSession {
						return s.RemovePod(logger, tt.pod, nodeName)
					}
					return s.RemovePodOutsideMutations(logger, tt.pod)
				}
				change, revert := add, remove
				if tt.removeFirst {
					change, revert = remove, add
				}

				original := snapshotContentOf(s)

				if err := change(false); err != nil {
					t.Fatalf("unexpected error changing the snapshot outside of a mutation session: %v", err)
				}
				changed := snapshotContentOf(s)
				if diff := cmp.Diff(original.nodeGenerations, changed.nodeGenerations); diff != "" {
					t.Errorf("NodeInfo generations changed (-want +got):\n%s", diff)
				}
				if diff := cmp.Diff(original.podsOnNode, changed.podsOnNode); diff == "" {
					t.Errorf("expected the pods of node %s to change", nodeName)
				}

				// A mutation session that is started afterwards works on the changed snapshot.
				// It restores the changed state, not the original one.
				if err := s.StartMutations(); err != nil {
					t.Fatalf("failed to start mutation: %v", err)
				}
				if diff := cmp.Diff(changed, snapshotContentOf(s), cmp.AllowUnexported(snapshotContent{})); diff != "" {
					t.Errorf("snapshot does not match the changed state in the mutation session (-want +got):\n%s", diff)
				}
				if err := revert(false); err == nil {
					t.Errorf("expected an error from the outside-of-session operation in a mutation session, got nil")
				}
				if err := revert(true); err != nil {
					t.Fatalf("unexpected error changing the snapshot in a mutation session: %v", err)
				}
				if err := s.EndMutations(); err != nil {
					t.Fatalf("failed to end mutation: %v", err)
				}
				if diff := cmp.Diff(changed, snapshotContentOf(s), cmp.AllowUnexported(snapshotContent{})); diff != "" {
					t.Errorf("snapshot does not match the changed state after the mutation session (-want +got):\n%s", diff)
				}

				// The opposite operation reverts the change.
				if err := revert(false); err != nil {
					t.Fatalf("unexpected error reverting the change outside of a mutation session: %v", err)
				}
				if diff := cmp.Diff(original, snapshotContentOf(s), cmp.AllowUnexported(snapshotContent{})); diff != "" {
					t.Errorf("snapshot does not match the original state after the revert (-want +got):\n%s", diff)
				}
			})
		}
	}
}

// TestSnapshot_AddRemovePodOutsideMutationsErrors verifies that AddPodOutsideMutations and
// RemovePodOutsideMutations return an error for an input they cannot handle, and leave the snapshot as it was.
func TestSnapshot_AddRemovePodOutsideMutationsErrors(t *testing.T) {
	const unknownNode = "unknown-node"
	makePod := func(name, uid, nodeName string) *v1.Pod {
		return st.MakePod().Name(name).Namespace("ns").UID(uid).PodAffinity("key", &metav1.LabelSelector{MatchLabels: map[string]string{"key": "value"}}, st.PodAffinityWithRequiredReq).PVC("pvc-1").Node(nodeName).Obj()
	}
	podOnUnknownNode := makePod("p-aff", "p-aff", unknownNode)

	tests := []struct {
		name string
		// initialPods are the pods of the snapshot. NewSnapshot creates a NodeInfo without a Node
		// for a pod whose node is not one of the nodes of the snapshot.
		initialPods []*v1.Pod
		nodeName    string
		podToAdd    *v1.Pod
		// podToRemove is optional.
		podToRemove *v1.Pod
	}{
		{
			name:        "the snapshot does not have the node",
			nodeName:    unknownNode,
			podToAdd:    makePod("p-aff-2", "p-aff-2", unknownNode),
			podToRemove: podOnUnknownNode,
		},
		{
			name:        "the snapshot has a NodeInfo without a Node",
			initialPods: []*v1.Pod{podOnUnknownNode},
			nodeName:    unknownNode,
			podToAdd:    makePod("p-aff-2", "p-aff-2", unknownNode),
			podToRemove: podOnUnknownNode,
		},
		{
			// The node comes from the pod, so a pod without one cannot be placed.
			name:        "the pod is not bound to a node",
			nodeName:    "node-1",
			podToAdd:    makePod("p-aff-2", "p-aff-2", ""),
			podToRemove: makePod("p-aff-3", "p-aff-3", ""),
		},
		{
			// RemovePodOutsideMutations could not remove such a pod afterwards.
			name:     "the pod to add has no UID",
			nodeName: "node-1",
			podToAdd: makePod("p-aff", "", "node-1"),
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			logger, _ := ktesting.NewTestContext(t)
			s := NewSnapshot(tt.initialPods, []*v1.Node{st.MakeNode().Name("node-1").Obj()})
			// snapshotContentOf cannot be used here, as it needs every NodeInfo to have a Node.
			podsOnNode := func() int {
				if nodeInfo, ok := s.nodeInfoMap[tt.nodeName]; ok {
					return len(nodeInfo.Pods)
				}
				return 0
			}
			wantNodeInfos, wantPods := len(s.nodeInfoMap), podsOnNode()
			wantAffinityNodes := len(s.havePodsWithAffinityNodeInfoList)
			wantUsedPVCRefCounts := maps.Clone(s.usedPVCRefCounts)

			podInfo, err := framework.NewPodInfo(tt.podToAdd)
			if err != nil {
				t.Fatalf("failed to create pod info: %v", err)
			}
			if err := s.AddPodOutsideMutations(podInfo); err == nil {
				t.Errorf("expected an error adding a pod, got nil")
			}
			if tt.podToRemove != nil {
				if err := s.RemovePodOutsideMutations(logger, tt.podToRemove); err == nil {
					t.Errorf("expected an error removing a pod, got nil")
				}
			}

			if got := len(s.nodeInfoMap); got != wantNodeInfos {
				t.Errorf("expected %d NodeInfos in the snapshot, got %d", wantNodeInfos, got)
			}
			if got := podsOnNode(); got != wantPods {
				t.Errorf("expected %d pods on node %s, got %d", wantPods, tt.nodeName, got)
			}
			if got := len(s.havePodsWithAffinityNodeInfoList); got != wantAffinityNodes {
				t.Errorf("expected %d nodes in the affinity list, got %d", wantAffinityNodes, got)
			}
			if diff := cmp.Diff(wantUsedPVCRefCounts, s.usedPVCRefCounts); diff != "" {
				t.Errorf("usedPVCRefCounts changed (-want +got):\n%s", diff)
			}
		})
	}
}

// TestSnapshot_AddRemoveAssumedPodOutsideMutations verifies that AddPodOutsideMutations and
// RemovePodOutsideMutations refuse a pod that AssumePod added, so that ForgetPod can still revert it.
func TestSnapshot_AddRemoveAssumedPodOutsideMutations(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	plainPod := st.MakePod().Name("p-plain").Namespace("ns").UID("p-plain").Node("node-1").Obj()
	assumedPod := st.MakePod().Name("p-assumed").Namespace("ns").UID("p-assumed").PodAffinity("key", &metav1.LabelSelector{MatchLabels: map[string]string{"key": "value"}}, st.PodAffinityWithRequiredReq).PVC("pvc-1").Node("node-1").Obj()
	s := NewSnapshot([]*v1.Pod{plainPod}, []*v1.Node{st.MakeNode().Name("node-1").Obj()})
	original := snapshotContentOf(s)

	podInfo, err := framework.NewPodInfo(assumedPod)
	if err != nil {
		t.Fatalf("failed to create pod info: %v", err)
	}
	if err := s.AssumePod(podInfo); err != nil {
		t.Fatalf("failed to assume the pod: %v", err)
	}
	assumed := snapshotContentOf(s)

	if err := s.AddPodOutsideMutations(podInfo); err == nil {
		t.Errorf("expected an error adding an assumed pod, got nil")
	}
	if err := s.RemovePodOutsideMutations(logger, assumedPod); err == nil {
		t.Errorf("expected an error removing an assumed pod, got nil")
	}
	if diff := cmp.Diff(assumed, snapshotContentOf(s), cmp.AllowUnexported(snapshotContent{})); diff != "" {
		t.Errorf("snapshot changed after the failed operations (-want +got):\n%s", diff)
	}

	if err := s.ForgetPod(logger, assumedPod); err != nil {
		t.Fatalf("failed to forget the pod: %v", err)
	}
	if diff := cmp.Diff(original, snapshotContentOf(s), cmp.AllowUnexported(snapshotContent{})); diff != "" {
		t.Errorf("snapshot does not match the original state after ForgetPod (-want +got):\n%s", diff)
	}
}

func TestSnapshot_AddRemovePod(t *testing.T) {
	podWithAffinity := st.MakePod().Name("p-aff").Namespace("ns").UID("p-aff").PodAffinity("key", &metav1.LabelSelector{MatchLabels: map[string]string{"key": "value"}}, st.PodAffinityWithRequiredReq).Node("node-1").Obj()
	podWithAntiAffinity := st.MakePod().Name("p-anti").Namespace("ns").UID("p-anti").PodAntiAffinity("key", &metav1.LabelSelector{MatchLabels: map[string]string{"key": "value"}}, st.PodAntiAffinityWithRequiredReq).Node("node-1").Obj()
	podWithHostScopedAntiAffinity := st.MakePod().Name("p-anti-host").Namespace("ns").UID("p-anti-host").PodAntiAffinity(v1.LabelHostname, &metav1.LabelSelector{MatchLabels: map[string]string{"key": "value"}}, st.PodAntiAffinityWithRequiredReq).Node("node-1").Obj()
	podWithPVC := st.MakePod().Name("p-pvc").Namespace("ns").UID("p-pvc").PVC("pvc-1").Node("node-1").Obj()

	type operation struct {
		opType    string // "add" or "remove"
		pod       *v1.Pod
		nodeName  string // optional, defaults to pod.Spec.NodeName if empty
		expectErr bool
	}

	tests := []struct {
		name                            string
		initialPods                     []*v1.Pod
		initialNodes                    []*v1.Node
		initialPodGroups                []*schedulingv1beta1.PodGroup
		operations                      []operation
		expectedAffinityNodeNames       sets.Set[string]
		expectedAntiAffNodeNames        sets.Set[string]
		expectedNonHostAntiAffNodeNames sets.Set[string]
		expectedPVCCount                map[string]int
		expectedPodsOnNode              map[string][]string
		expectedMissingNodes            []string
		expectedPodGroups               map[string][]string
		// inSessionOnly tells that the operations work only in a mutation session,
		// because they add a pod to a node that the snapshot does not have.
		inSessionOnly bool
	}{
		{
			name:                      "AddPod with affinity",
			initialNodes:              []*v1.Node{st.MakeNode().Name("node-1").Obj()},
			operations:                []operation{{opType: "add", pod: podWithAffinity}},
			expectedAffinityNodeNames: sets.New("node-1"),
			expectedPodsOnNode:        map[string][]string{"node-1": {"p-aff"}},
		},
		{
			name:                            "AddPod with anti-affinity",
			initialNodes:                    []*v1.Node{st.MakeNode().Name("node-1").Obj()},
			operations:                      []operation{{opType: "add", pod: podWithAntiAffinity}},
			expectedAffinityNodeNames:       sets.New("node-1"),
			expectedAntiAffNodeNames:        sets.New("node-1"),
			expectedNonHostAntiAffNodeNames: sets.New("node-1"),
			expectedPodsOnNode:              map[string][]string{"node-1": {"p-anti"}},
		},
		{
			name:               "AddPod with PVC updates usedPVCRefCounts",
			initialNodes:       []*v1.Node{st.MakeNode().Name("node-1").Obj()},
			operations:         []operation{{opType: "add", pod: podWithPVC}},
			expectedPVCCount:   map[string]int{"ns/pvc-1": 1},
			expectedPodsOnNode: map[string][]string{"node-1": {"p-pvc"}},
		},
		{
			name:               "RemovePod removes node from affinity list",
			initialNodes:       []*v1.Node{st.MakeNode().Name("node-1").Obj()},
			initialPods:        []*v1.Pod{podWithAffinity},
			operations:         []operation{{opType: "remove", pod: podWithAffinity}},
			expectedPodsOnNode: map[string][]string{"node-1": {}},
		},
		{
			name:               "RemovePod removes node from anti-affinity list",
			initialNodes:       []*v1.Node{st.MakeNode().Name("node-1").Obj()},
			initialPods:        []*v1.Pod{podWithAntiAffinity},
			operations:         []operation{{opType: "remove", pod: podWithAntiAffinity}},
			expectedPodsOnNode: map[string][]string{"node-1": {}},
		},
		{
			name:               "RemovePod with PVC updates usedPVCRefCounts",
			initialNodes:       []*v1.Node{st.MakeNode().Name("node-1").Obj()},
			initialPods:        []*v1.Pod{podWithPVC},
			operations:         []operation{{opType: "remove", pod: podWithPVC}},
			expectedPVCCount:   map[string]int{},
			expectedPodsOnNode: map[string][]string{"node-1": {}},
		},
		{
			name: "Multiple nodes and pods",
			initialNodes: []*v1.Node{
				st.MakeNode().Name("node-1").Obj(),
				st.MakeNode().Name("node-2").Obj(),
			},
			initialPods: []*v1.Pod{
				st.MakePod().Name("p1").UID("p1").Node("node-1").Obj(),
			},
			operations: []operation{
				{opType: "add", pod: st.MakePod().Name("p2").UID("p2").Node("node-2").Obj()},
				{opType: "add", pod: podWithAffinity},
				{opType: "remove", pod: st.MakePod().Name("p1").UID("p1").Node("node-1").Obj()},
			},
			expectedAffinityNodeNames: sets.New("node-1"),
			expectedPodsOnNode: map[string][]string{
				"node-1": {"p-aff"},
				"node-2": {"p2"},
			},
		},
		{
			name:         "AddPod, RemovePod, AddPod sequence",
			initialNodes: []*v1.Node{st.MakeNode().Name("node-1").Obj()},
			operations: []operation{
				{opType: "add", pod: podWithAffinity},
				{opType: "remove", pod: podWithAffinity},
				{opType: "add", pod: podWithAffinity},
			},
			expectedAffinityNodeNames: sets.New("node-1"),
			expectedPodsOnNode:        map[string][]string{"node-1": {"p-aff"}},
		},
		{
			name:         "Remove non-existent pod",
			initialNodes: []*v1.Node{st.MakeNode().Name("node-1").Obj()},
			initialPods:  []*v1.Pod{},
			operations: []operation{
				{opType: "remove", pod: podWithAffinity, expectErr: true},
			},
			expectedPodsOnNode: map[string][]string{"node-1": {}},
		},
		{
			name:                            "AddPod with host-scoped anti-affinity",
			initialNodes:                    []*v1.Node{st.MakeNode().Name("node-1").Obj()},
			operations:                      []operation{{opType: "add", pod: podWithHostScopedAntiAffinity}},
			expectedAffinityNodeNames:       sets.New("node-1"),
			expectedAntiAffNodeNames:        sets.New("node-1"),
			expectedNonHostAntiAffNodeNames: sets.New[string](),
			expectedPodsOnNode:              map[string][]string{"node-1": {"p-anti-host"}},
		},
		{
			name:                            "AddPod with anti-affinity, initial host-scoped anti-affinity",
			initialNodes:                    []*v1.Node{st.MakeNode().Name("node-1").Obj()},
			initialPods:                     []*v1.Pod{podWithHostScopedAntiAffinity},
			operations:                      []operation{{opType: "add", pod: podWithAntiAffinity}},
			expectedAffinityNodeNames:       sets.New("node-1"),
			expectedAntiAffNodeNames:        sets.New("node-1"),
			expectedNonHostAntiAffNodeNames: sets.New("node-1"),
			expectedPodsOnNode:              map[string][]string{"node-1": {"p-anti-host", "p-anti"}},
		},
		{
			name:                            "AddPod with host-scoped anti-affinity, initial affinity",
			initialNodes:                    []*v1.Node{st.MakeNode().Name("node-1").Obj()},
			initialPods:                     []*v1.Pod{podWithAffinity},
			operations:                      []operation{{opType: "add", pod: podWithHostScopedAntiAffinity}},
			expectedAffinityNodeNames:       sets.New("node-1"),
			expectedAntiAffNodeNames:        sets.New("node-1"),
			expectedNonHostAntiAffNodeNames: sets.New[string](),
			expectedPodsOnNode:              map[string][]string{"node-1": {"p-aff", "p-anti-host"}},
		},
		{
			name:                            "RemovePod with anti-affinity, leaving initial host-scoped anti-affinity",
			initialNodes:                    []*v1.Node{st.MakeNode().Name("node-1").Obj()},
			initialPods:                     []*v1.Pod{podWithAntiAffinity, podWithHostScopedAntiAffinity},
			operations:                      []operation{{opType: "remove", pod: podWithAntiAffinity}},
			expectedAffinityNodeNames:       sets.New("node-1"),
			expectedAntiAffNodeNames:        sets.New("node-1"),
			expectedNonHostAntiAffNodeNames: sets.New[string](),
			expectedPodsOnNode:              map[string][]string{"node-1": {"p-anti-host"}},
		},
		{
			name:         "Remove pod from non-existent node",
			initialNodes: []*v1.Node{st.MakeNode().Name("node-1").Obj()},
			initialPods:  []*v1.Pod{},
			operations: []operation{
				{opType: "remove", pod: podWithAffinity, nodeName: "non-existent-node", expectErr: true},
			},
			expectedPodsOnNode: map[string][]string{"node-1": {}},
		},
		{
			name:         "Node lifecycle: temp node created and deleted",
			initialNodes: []*v1.Node{st.MakeNode().Name("real-node").Obj()},
			initialPods:  []*v1.Pod{},
			// AddPodOutsideMutations returns an error for temp-node, because the snapshot does not have it.
			inSessionOnly: true,
			operations: []operation{
				{opType: "add", pod: st.MakePod().Name("p-real").UID("uid-real").Node("real-node").Obj()},
				{opType: "add", pod: st.MakePod().Name("p-temp").UID("uid-temp").Node("temp-node").Obj()},
				{opType: "remove", pod: st.MakePod().Name("p-real").UID("uid-real").Node("real-node").Obj()},
				{opType: "remove", pod: st.MakePod().Name("p-temp").UID("uid-temp").Node("temp-node").Obj()},
			},
			expectedPodsOnNode: map[string][]string{
				"real-node": {},
			},
			expectedMissingNodes: []string{"temp-node"},
		},
		{
			name:         "Partial removal of affinity pods",
			initialNodes: []*v1.Node{st.MakeNode().Name("node-1").Obj()},
			initialPods:  []*v1.Pod{},
			operations: []operation{
				{opType: "add", pod: st.MakePod().Name("p-aff-1").UID("uid-1").PodAffinity("key", &metav1.LabelSelector{MatchLabels: map[string]string{"key": "value"}}, st.PodAffinityWithRequiredReq).Node("node-1").Obj()},
				{opType: "add", pod: st.MakePod().Name("p-aff-2").UID("uid-2").PodAffinity("key", &metav1.LabelSelector{MatchLabels: map[string]string{"key": "value"}}, st.PodAffinityWithRequiredReq).Node("node-1").Obj()},
				{opType: "remove", pod: st.MakePod().Name("p-aff-1").UID("uid-1").PodAffinity("key", &metav1.LabelSelector{MatchLabels: map[string]string{"key": "value"}}, st.PodAffinityWithRequiredReq).Node("node-1").Obj()},
			},
			expectedAffinityNodeNames: sets.New("node-1"),
			expectedPodsOnNode:        map[string][]string{"node-1": {"p-aff-2"}},
		},
		{
			name:         "Shared PVC reference counting",
			initialNodes: []*v1.Node{st.MakeNode().Name("node-1").Obj(), st.MakeNode().Name("node-2").Obj()},
			initialPods:  []*v1.Pod{},
			operations: []operation{
				{opType: "add", pod: st.MakePod().Name("p-pvc-1").UID("uid-1").Namespace("ns").PVC("shared-pvc").Node("node-1").Obj()},
				{opType: "add", pod: st.MakePod().Name("p-pvc-2").UID("uid-2").Namespace("ns").PVC("shared-pvc").Node("node-2").Obj()},
				{opType: "remove", pod: st.MakePod().Name("p-pvc-1").UID("uid-1").Namespace("ns").PVC("shared-pvc").Node("node-1").Obj()},
			},
			expectedPVCCount: map[string]int{"ns/shared-pvc": 1},
		},
		{
			name: "Affinity list middle removal",
			initialNodes: []*v1.Node{
				st.MakeNode().Name("node-1").Obj(),
				st.MakeNode().Name("node-2").Obj(),
				st.MakeNode().Name("node-3").Obj(),
			},
			initialPods: []*v1.Pod{},
			operations: []operation{
				{opType: "add", pod: st.MakePod().Name("p-aff-1").UID("uid-1").PodAffinity("k", &metav1.LabelSelector{}, st.PodAffinityWithRequiredReq).Node("node-1").Obj()},
				{opType: "add", pod: st.MakePod().Name("p-aff-2").UID("uid-2").PodAffinity("k", &metav1.LabelSelector{}, st.PodAffinityWithRequiredReq).Node("node-2").Obj()},
				{opType: "add", pod: st.MakePod().Name("p-aff-3").UID("uid-3").PodAffinity("k", &metav1.LabelSelector{}, st.PodAffinityWithRequiredReq).Node("node-3").Obj()},
				{opType: "remove", pod: st.MakePod().Name("p-aff-2").UID("uid-2").PodAffinity("k", &metav1.LabelSelector{}, st.PodAffinityWithRequiredReq).Node("node-2").Obj()},
			},
			expectedAffinityNodeNames: sets.New("node-1", "node-3"),
			expectedPodsOnNode: map[string][]string{
				"node-1": {"p-aff-1"},
				"node-3": {"p-aff-3"},
			},
		},
		{
			name:             "PodGroup state updates",
			initialNodes:     []*v1.Node{st.MakeNode().Name("node-1").Obj(), st.MakeNode().Name("node-2").Obj()},
			initialPods:      []*v1.Pod{},
			initialPodGroups: []*schedulingv1beta1.PodGroup{st.MakePodGroup().Name("pg1").Namespace("ns").Obj()},
			operations: []operation{
				{opType: "add", pod: st.MakePod().Name("p1").UID("uid-1").Namespace("ns").PodGroupName("pg1").Node("node-1").Obj()},
				{opType: "add", pod: st.MakePod().Name("p2").UID("uid-2").Namespace("ns").PodGroupName("pg1").Node("node-2").Obj()},
				{opType: "remove", pod: st.MakePod().Name("p1").UID("uid-1").Namespace("ns").PodGroupName("pg1").Node("node-1").Obj()},
			},
			expectedPodsOnNode: map[string][]string{
				"node-2": {"p2"},
			},
			expectedPodGroups: map[string][]string{
				"podgroup/ns/pg1": {"p2"},
			},
		},
		{
			name:         "PodGroup state is created for a pod added before its PodGroup",
			initialNodes: []*v1.Node{st.MakeNode().Name("node-1").Obj()},
			initialPods:  []*v1.Pod{},
			operations: []operation{
				{opType: "add", pod: st.MakePod().Name("p1").UID("uid-1").Namespace("ns").PodGroupName("pg1").Node("node-1").Obj()},
			},
			expectedPodGroups: map[string][]string{
				"podgroup/ns/pg1": {"p1"},
			},
		},
		{
			name:         "PodGroup state without a PodGroup is deleted with its last pod",
			initialNodes: []*v1.Node{st.MakeNode().Name("node-1").Obj()},
			initialPods:  []*v1.Pod{st.MakePod().Name("p1").UID("uid-1").Namespace("ns").PodGroupName("pg1").Node("node-1").Obj()},
			operations: []operation{
				{opType: "remove", pod: st.MakePod().Name("p1").UID("uid-1").Namespace("ns").PodGroupName("pg1").Node("node-1").Obj()},
			},
			expectedPodGroups: map[string][]string{},
		},
		{
			name:             "PodGroup state with a PodGroup is kept without pods",
			initialNodes:     []*v1.Node{st.MakeNode().Name("node-1").Obj()},
			initialPods:      []*v1.Pod{st.MakePod().Name("p1").UID("uid-1").Namespace("ns").PodGroupName("pg1").Node("node-1").Obj()},
			initialPodGroups: []*schedulingv1beta1.PodGroup{st.MakePodGroup().Name("pg1").Namespace("ns").Obj()},
			operations: []operation{
				{opType: "remove", pod: st.MakePod().Name("p1").UID("uid-1").Namespace("ns").PodGroupName("pg1").Node("node-1").Obj()},
			},
			expectedPodGroups: map[string][]string{
				"podgroup/ns/pg1": nil,
			},
		},
	}

	type testMode struct {
		fastPathEnabled bool
		// inSession tells whether the operations run inside a mutation session, through AddPod and RemovePod,
		// or outside of it, through AddPodOutsideMutations and RemovePodOutsideMutations.
		// They have to change the snapshot in the same way in both cases.
		inSession bool
	}
	modes := []testMode{
		{fastPathEnabled: true, inSession: true},
		{fastPathEnabled: false, inSession: true},
		{fastPathEnabled: true, inSession: false},
		{fastPathEnabled: false, inSession: false},
	}
	for _, mode := range modes {
		fastPathEnabled, inSession := mode.fastPathEnabled, mode.inSession
		for _, tt := range tests {
			if tt.inSessionOnly && !inSession {
				continue
			}
			t.Run(fmt.Sprintf("%s/fastPath=%v/inSession=%v", tt.name, fastPathEnabled, inSession), func(t *testing.T) {
				logger, _ := ktesting.NewTestContext(t)
				featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
					features.GenericWorkload:                  true,
					features.InterPodAffinityHostnameFastPath: fastPathEnabled,
				})
				s := NewTestSnapshotWithPodGroups(tt.initialPods, tt.initialNodes, tt.initialPodGroups, nil)

				// Store original state for deep verification
				origNodeInfoMap, origNodeInfoList, origAffinityList, origAntiAffinityList, origUsedPVCRefCounts, origPGStates, origNonHostScopedAntiAffinityList := simplifySnapshot(s)

				if inSession {
					if err := s.StartMutations(); err != nil {
						t.Fatalf("failed to start mutation: %v", err)
					}
				}

				for _, op := range tt.operations {
					nodeName := op.nodeName
					if nodeName == "" {
						nodeName = op.pod.Spec.NodeName
					}
					switch op.opType {
					case "add":
						podInfo, _ := framework.NewPodInfo(op.pod)
						var err error
						if inSession {
							err = s.AddPod(podInfo, nodeName)
						} else {
							err = s.AddPodOutsideMutations(podInfo)
						}
						if op.expectErr {
							if err == nil {
								t.Fatalf("expected error adding pod, got nil")
							}
						} else if err != nil {
							t.Fatalf("unexpected error adding pod: %v", err)
						}
					case "remove":
						var err error
						if inSession {
							err = s.RemovePod(logger, op.pod, nodeName)
						} else {
							err = s.RemovePodOutsideMutations(logger, op.pod)
						}
						if op.expectErr {
							if err == nil {
								t.Fatalf("expected error removing pod, got nil")
							}
						} else if err != nil {
							t.Fatalf("unexpected error removing pod: %v", err)
						}
					default:
						t.Fatalf("unknown operation type %q", op.opType)
					}
				}

				if tt.expectedMissingNodes != nil {
					for _, nodeName := range tt.expectedMissingNodes {
						_, err := s.Get(nodeName)
						if err == nil {
							t.Errorf("expected node %s to be missing, but it exists", nodeName)
						}
					}
				}

				// Verify state during mutation
				affNodes, _ := s.HavePodsWithAffinityList()
				gotAffinityNames := sets.New[string]()
				for _, n := range affNodes {
					gotAffinityNames.Insert(n.Node().Name)
				}
				wantAffinityNames := tt.expectedAffinityNodeNames
				if wantAffinityNames == nil {
					wantAffinityNames = sets.New[string]()
				}
				if diff := cmp.Diff(wantAffinityNames, gotAffinityNames); diff != "" {
					t.Errorf("Unexpected affinity node list (-want +got):\n%s", diff)
				}

				antiAffNodes, _ := s.HavePodsWithRequiredAntiAffinityList()
				gotAntiAffNames := sets.New[string]()
				for _, n := range antiAffNodes {
					gotAntiAffNames.Insert(n.Node().Name)
				}
				wantAntiAffNames := tt.expectedAntiAffNodeNames
				if wantAntiAffNames == nil {
					wantAntiAffNames = sets.New[string]()
				}
				if diff := cmp.Diff(wantAntiAffNames, gotAntiAffNames); diff != "" {
					t.Errorf("Unexpected anti-affinity node list (-want +got):\n%s", diff)
				}

				nonHostAntiAffNodes, _ := s.HavePodsWithRequiredNonHostScopedAntiAffinityList()
				gotNonHostAntiAffNames := sets.New[string]()
				for _, n := range nonHostAntiAffNodes {
					gotNonHostAntiAffNames.Insert(n.Node().Name)
				}
				wantNonHostAntiAffNames := tt.expectedNonHostAntiAffNodeNames
				if wantNonHostAntiAffNames == nil || !fastPathEnabled {
					wantNonHostAntiAffNames = sets.New[string]()
				}
				if diff := cmp.Diff(wantNonHostAntiAffNames, gotNonHostAntiAffNames); diff != "" {
					t.Errorf("Unexpected non-host-scoped anti-affinity node list (-want +got):\n%s", diff)
				}

				if tt.expectedPVCCount != nil {
					if diff := cmp.Diff(tt.expectedPVCCount, s.usedPVCRefCounts); diff != "" {
						t.Errorf("usedPVCRefCounts mismatch (-want +got):\n%s", diff)
					}
				}

				if tt.expectedPodGroups != nil {
					_, _, _, _, _, gotPGStates, _ := simplifySnapshot(s)
					if diff := cmp.Diff(tt.expectedPodGroups, gotPGStates); diff != "" {
						t.Errorf("podGroupStates mismatch (-want +got):\n%s", diff)
					}
				}

				// Verify visibility in Get()
				if tt.expectedPodsOnNode != nil {
					for nodeName, expectedPods := range tt.expectedPodsOnNode {
						nodeInfo, err := s.Get(nodeName)
						if err != nil {
							t.Fatalf("unexpected error getting node %s: %v", nodeName, err)
						}
						podsOnNode := make([]string, 0, len(nodeInfo.GetPods()))
						for _, p := range nodeInfo.GetPods() {
							podsOnNode = append(podsOnNode, p.GetPod().Name)
						}
						expectedPodsSet := sets.New(expectedPods...)
						podsOnNodeSet := sets.New(podsOnNode...)
						if diff := cmp.Diff(expectedPodsSet, podsOnNodeSet); diff != "" {
							t.Errorf("unexpected pods on node %s: (-want +got):\n%s", nodeName, diff)
						}
					}
				}

				if !inSession {
					// Nothing reverts the operations outside of a mutation session.
					return
				}

				if err := s.EndMutations(); err != nil {
					t.Fatalf("failed to end mutation: %v", err)
				}

				// Verify state is reverted
				postRestoreNodeInfoMap, postRestoreNodeInfoList, postRestoreAffinityList, postRestoreAntiAffinityList, postRestoreUsedPVCRefCounts, postRestorePGStates, postRestoreNonHostScopedAntiAffinityList := simplifySnapshot(s)

				if diff := cmp.Diff(origNodeInfoMap, postRestoreNodeInfoMap); diff != "" {
					t.Errorf("nodeInfoMap mismatch (-want +got):\n%s", diff)
				}
				if diff := cmp.Diff(origNodeInfoList, postRestoreNodeInfoList); diff != "" {
					t.Errorf("nodeInfoList mismatch (-want +got):\n%s", diff)
				}
				if diff := cmp.Diff(origAffinityList, postRestoreAffinityList); diff != "" {
					t.Errorf("havePodsWithAffinityNodeInfoList mismatch (-want +got):\n%s", diff)
				}
				if diff := cmp.Diff(origAntiAffinityList, postRestoreAntiAffinityList); diff != "" {
					t.Errorf("havePodsWithRequiredAntiAffinityNodeInfoList mismatch (-want +got):\n%s", diff)
				}
				if diff := cmp.Diff(origUsedPVCRefCounts, postRestoreUsedPVCRefCounts); diff != "" {
					t.Errorf("usedPVCRefCounts mismatch (-want +got):\n%s", diff)
				}
				if diff := cmp.Diff(origPGStates, postRestorePGStates); diff != "" {
					t.Errorf("podGroupStates mismatch (-want +got):\n%s", diff)
				}
				if diff := cmp.Diff(origNonHostScopedAntiAffinityList, postRestoreNonHostScopedAntiAffinityList); diff != "" {
					t.Errorf("havePodsWithRequiredNonHostScopedAntiAffinityNodeInfoList mismatch (-want +got):\n%s", diff)
				}
			})
		}
	}
}

func TestSnapshot_HavePodsWithRequiredNonHostScopedAntiAffinityList(t *testing.T) {
	podWithNonHostScopedAntiAffinity := st.MakePod().Name("pod-1").UID("pod-1").Namespace("ns").
		PodAntiAffinityExists("label", "zone", st.PodAntiAffinityWithRequiredReq).Node("node-1").Obj()
	podWithHostScopedAntiAffinity := st.MakePod().Name("pod-2").UID("pod-2").Namespace("ns").
		PodAntiAffinityExists("label", v1.LabelHostname, st.PodAntiAffinityWithRequiredReq).Node("node-1").Obj()
	podWithoutAntiAffinity := st.MakePod().Name("pod-3").UID("pod-3").Namespace("ns").Node("node-2").Obj()
	node1 := st.MakeNode().Name("node-1").Obj()
	node2 := st.MakeNode().Name("node-2").Obj()

	testCases := []struct {
		name                                      string
		pods                                      []*v1.Pod
		nodes                                     []*v1.Node
		expectedNodesWithHostnameFastpathEnabled  sets.Set[string]
		expectedNodesWithHostnameFastpathDisabled sets.Set[string]
	}{
		{
			name:                                     "2 nodes, 1 has pod with non-host-scoped AA",
			pods:                                     []*v1.Pod{podWithNonHostScopedAntiAffinity, podWithHostScopedAntiAffinity, podWithoutAntiAffinity},
			nodes:                                    []*v1.Node{node1, node2},
			expectedNodesWithHostnameFastpathEnabled: sets.New("node-1"),
			expectedNodesWithHostnameFastpathDisabled: sets.New[string](),
		},
		{
			name:                                     "1 node, 1 pod with host-scoped AA",
			pods:                                     []*v1.Pod{podWithHostScopedAntiAffinity},
			nodes:                                    []*v1.Node{node1},
			expectedNodesWithHostnameFastpathEnabled: sets.New[string](),
			expectedNodesWithHostnameFastpathDisabled: sets.New[string](),
		},
		{
			name:                                     "1 node, no pods",
			pods:                                     []*v1.Pod{},
			nodes:                                    []*v1.Node{node1},
			expectedNodesWithHostnameFastpathEnabled: sets.New[string](),
			expectedNodesWithHostnameFastpathDisabled: sets.New[string](),
		},
	}

	for _, tc := range testCases {
		for _, interPodAffinityHostnameFastPathEnabled := range []bool{true, false} {
			t.Run(fmt.Sprintf("%s/InterPodAffinityHostnameFastPath=%v", tc.name, interPodAffinityHostnameFastPathEnabled), func(t *testing.T) {
				featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InterPodAffinityHostnameFastPath, interPodAffinityHostnameFastPathEnabled)
				snapshot := NewSnapshot(tc.pods, tc.nodes)
				antiAffinityList, err := snapshot.HavePodsWithRequiredNonHostScopedAntiAffinityList()
				if err != nil {
					t.Fatalf("HavePodsWithRequiredNonHostScopedAntiAffinityList failed: %v", err)
				}

				expectedNodes := tc.expectedNodesWithHostnameFastpathDisabled
				if interPodAffinityHostnameFastPathEnabled {
					expectedNodes = tc.expectedNodesWithHostnameFastpathEnabled
				}

				gotNodes := sets.New[string]()
				for _, info := range antiAffinityList {
					gotNodes.Insert(info.Node().Name)
				}

				if diff := cmp.Diff(expectedNodes, gotNodes); diff != "" {
					t.Errorf("Unexpected nodes (-want, +got):\n%s", diff)
				}
			})
		}
	}
}

func TestSnapshot_AddGenericPodGroups(t *testing.T) {
	pg1 := st.MakePodGroup().Name("pg1").Namespace("ns1").ParentCompositePodGroup("cpgMid").Obj()
	pg2 := st.MakePodGroup().Name("pg2").Namespace("ns1").ParentCompositePodGroup("cpgRoot").Obj()
	pgStandalone := st.MakePodGroup().Name("pgStandalone").Namespace("ns1").Obj()
	cpgMid := st.MakeCompositePodGroup().Name("cpgMid").Namespace("ns1").ParentCompositePodGroup("cpgRoot").Obj()
	cpgRoot := st.MakeCompositePodGroup().Name("cpgRoot").Namespace("ns1").Obj()

	pg1Key := fwk.PodGroupKey("ns1", "pg1")
	pg2Key := fwk.PodGroupKey("ns1", "pg2")
	pgStandaloneKey := fwk.PodGroupKey("ns1", "pgStandalone")
	cpgMidKey := fwk.CompositePodGroupKey("ns1", "cpgMid")
	cpgRootKey := fwk.CompositePodGroupKey("ns1", "cpgRoot")

	podInPG1 := st.MakePod().Name("p1").Namespace("ns1").UID("p1").PodGroupName("pg1").Obj()

	tests := []struct {
		name                     string
		compositePodGroupEnabled bool
		initialPods              []*v1.Pod
		initialPGs               []*schedulingv1beta1.PodGroup
		initialCPGs              []*schedulingv1beta1.CompositePodGroup
		gpgsToAdd                []*fwk.GenericPodGroup
		wantErr                  bool
		wantPGs                  map[fwk.EntityKey]*schedulingv1beta1.PodGroup
		wantCPGs                 map[fwk.EntityKey]*schedulingv1beta1.CompositePodGroup
		wantChildren             map[fwk.EntityKey]sets.Set[fwk.EntityKey]
		wantPGPodCounts          map[fwk.EntityKey]int
	}{
		{
			name:                     "add podGroup with parent (parent ahead of child)",
			compositePodGroupEnabled: true,
			gpgsToAdd: []*fwk.GenericPodGroup{
				fwk.NewGenericCompositePodGroup(cpgRoot),
				fwk.NewGenericPodGroup(pg2),
			},
			wantPGs: map[fwk.EntityKey]*schedulingv1beta1.PodGroup{
				pg2Key: pg2,
			},
			wantCPGs: map[fwk.EntityKey]*schedulingv1beta1.CompositePodGroup{
				cpgRootKey: cpgRoot,
			},
			wantChildren: map[fwk.EntityKey]sets.Set[fwk.EntityKey]{
				cpgRootKey: sets.New(pg2Key),
			},
		},
		{
			name:                     "add podGroups when parent is added after the child",
			compositePodGroupEnabled: true,
			gpgsToAdd: []*fwk.GenericPodGroup{
				fwk.NewGenericPodGroup(pg1),
				fwk.NewGenericCompositePodGroup(cpgMid),
				fwk.NewGenericCompositePodGroup(cpgRoot),
			},
			wantPGs: map[fwk.EntityKey]*schedulingv1beta1.PodGroup{
				pg1Key: pg1,
			},
			wantCPGs: map[fwk.EntityKey]*schedulingv1beta1.CompositePodGroup{
				cpgMidKey:  cpgMid,
				cpgRootKey: cpgRoot,
			},
			wantChildren: map[fwk.EntityKey]sets.Set[fwk.EntityKey]{
				cpgRootKey: sets.New(cpgMidKey),
				cpgMidKey:  sets.New(pg1Key),
			},
		},
		{
			name:                     "add podGroup when state already exists from member pods",
			compositePodGroupEnabled: true,
			initialPods:              []*v1.Pod{podInPG1},
			gpgsToAdd: []*fwk.GenericPodGroup{
				fwk.NewGenericPodGroup(pg1),
				fwk.NewGenericCompositePodGroup(cpgMid),
			},
			wantPGs: map[fwk.EntityKey]*schedulingv1beta1.PodGroup{
				pg1Key: pg1,
			},
			wantCPGs: map[fwk.EntityKey]*schedulingv1beta1.CompositePodGroup{
				cpgMidKey: cpgMid,
			},
			wantChildren: map[fwk.EntityKey]sets.Set[fwk.EntityKey]{
				cpgMidKey:  sets.New(pg1Key),
				cpgRootKey: sets.New(cpgMidKey),
			},
			wantPGPodCounts: map[fwk.EntityKey]int{
				pg1Key: 1,
			},
		},
		{
			name:                     "adding existing podGroup fails",
			compositePodGroupEnabled: true,
			initialPGs:               []*schedulingv1beta1.PodGroup{pgStandalone},
			gpgsToAdd: []*fwk.GenericPodGroup{
				fwk.NewGenericPodGroup(pgStandalone), // already exists
			},
			wantErr: true,
			wantPGs: map[fwk.EntityKey]*schedulingv1beta1.PodGroup{
				pgStandaloneKey: pgStandalone,
			},
			wantCPGs:     map[fwk.EntityKey]*schedulingv1beta1.CompositePodGroup{},
			wantChildren: map[fwk.EntityKey]sets.Set[fwk.EntityKey]{},
		},
		{
			name:                     "adding existing compositePodGroup fails",
			compositePodGroupEnabled: true,
			initialCPGs:              []*schedulingv1beta1.CompositePodGroup{cpgRoot},
			gpgsToAdd: []*fwk.GenericPodGroup{
				fwk.NewGenericCompositePodGroup(cpgRoot), // already exists
			},
			wantErr: true,
			wantPGs: map[fwk.EntityKey]*schedulingv1beta1.PodGroup{},
			wantCPGs: map[fwk.EntityKey]*schedulingv1beta1.CompositePodGroup{
				cpgRootKey: cpgRoot,
			},
			wantChildren: map[fwk.EntityKey]sets.Set[fwk.EntityKey]{},
		},
		{
			name:                     "add podGroups when compositePodGroupEnabled is false skips parent-child linking",
			compositePodGroupEnabled: false,
			gpgsToAdd: []*fwk.GenericPodGroup{
				fwk.NewGenericPodGroup(pg1),
				fwk.NewGenericCompositePodGroup(cpgMid),
				fwk.NewGenericCompositePodGroup(cpgRoot),
			},
			wantPGs: map[fwk.EntityKey]*schedulingv1beta1.PodGroup{
				pg1Key: pg1,
			},
			wantCPGs: map[fwk.EntityKey]*schedulingv1beta1.CompositePodGroup{
				cpgMidKey:  cpgMid,
				cpgRootKey: cpgRoot,
			},
			wantChildren: map[fwk.EntityKey]sets.Set[fwk.EntityKey]{},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
				features.GenericWorkload:                 true,
				features.TopologyAwareWorkloadScheduling: tt.compositePodGroupEnabled,
				features.CompositePodGroup:               tt.compositePodGroupEnabled,
			})

			s := NewTestSnapshotWithPodGroups(tt.initialPods, nil, tt.initialPGs, tt.initialCPGs)
			s.compositePodGroupEnabled = tt.compositePodGroupEnabled

			for _, gpg := range tt.gpgsToAdd {
				err := s.AddGenericPodGroup(gpg)
				if (err != nil) != tt.wantErr {
					t.Fatalf("AddGenericPodGroups() error = %v, wantErr %v", err, tt.wantErr)
				}
			}

			gotPGs := make(map[fwk.EntityKey]*schedulingv1beta1.PodGroup)
			for k, pgs := range s.podGroupStates {
				if pgs.podGroup != nil {
					gotPGs[k] = pgs.podGroup
				}
				if pgs.AllPodsCount() != tt.wantPGPodCounts[k] {
					t.Errorf("PodGroup %s AllPodsCount() = %d, want %d", k, pgs.AllPodsCount(), tt.wantPGPodCounts[k])
				}
			}

			gotCPGs := make(map[fwk.EntityKey]*schedulingv1beta1.CompositePodGroup)
			gotChildren := make(map[fwk.EntityKey]sets.Set[fwk.EntityKey])
			for k, cpgs := range s.compositePodGroupStates {
				if cpgs.compositePodGroup != nil {
					gotCPGs[k] = cpgs.compositePodGroup
				}
				if len(cpgs.children) > 0 {
					gotChildren[k] = cpgs.children
				}
			}

			if diff := cmp.Diff(tt.wantPGs, gotPGs); diff != "" {
				t.Errorf("Unexpected podGroups (-want, +got):\n%s", diff)
			}
			if diff := cmp.Diff(tt.wantCPGs, gotCPGs); diff != "" {
				t.Errorf("Unexpected compositePodGroups (-want, +got):\n%s", diff)
			}
			if diff := cmp.Diff(tt.wantChildren, gotChildren); diff != "" {
				t.Errorf("Unexpected children (-want, +got):\n%s", diff)
			}
		})
	}
}

func TestSnapshot_RemoveGenericPodGroup(t *testing.T) {
	pgLeaf := st.MakePodGroup().Name("pgLeaf").Namespace("ns1").ParentCompositePodGroup("cpgMid").Obj()
	pgDirect := st.MakePodGroup().Name("pgDirect").Namespace("ns1").ParentCompositePodGroup("cpgRoot").Obj()
	cpgMid := st.MakeCompositePodGroup().Name("cpgMid").Namespace("ns1").ParentCompositePodGroup("cpgRoot").Obj()
	cpgRoot := st.MakeCompositePodGroup().Name("cpgRoot").Namespace("ns1").Obj()

	pgLeafKey := fwk.PodGroupKey("ns1", "pgLeaf")
	pgDirectKey := fwk.PodGroupKey("ns1", "pgDirect")
	cpgMidKey := fwk.CompositePodGroupKey("ns1", "cpgMid")
	cpgRootKey := fwk.CompositePodGroupKey("ns1", "cpgRoot")

	podInPGLeaf := st.MakePod().Name("pLeaf").Namespace("ns1").UID("pLeaf").PodGroupName("pgLeaf").Obj()

	tests := []struct {
		name                     string
		compositePodGroupEnabled bool
		initialPods              []*v1.Pod
		initialGPGs              []*fwk.GenericPodGroup
		gpgToRemove              *fwk.GenericPodGroup
		wantErr                  bool
		wantPGs                  map[fwk.EntityKey]*schedulingv1beta1.PodGroup
		wantCPGs                 map[fwk.EntityKey]*schedulingv1beta1.CompositePodGroup
		wantChildren             map[fwk.EntityKey]sets.Set[fwk.EntityKey]
		wantPGStatesExist        sets.Set[fwk.EntityKey]
		wantCPGStatesExist       sets.Set[fwk.EntityKey]
	}{
		{
			name:                     "remove non-existing podGroup returns error",
			compositePodGroupEnabled: true,
			initialGPGs: []*fwk.GenericPodGroup{
				fwk.NewGenericPodGroup(pgDirect),
				fwk.NewGenericCompositePodGroup(cpgRoot),
			},
			gpgToRemove: fwk.NewGenericPodGroup(pgLeaf),
			wantErr:     true,
			wantPGs: map[fwk.EntityKey]*schedulingv1beta1.PodGroup{
				pgDirectKey: pgDirect,
			},
			wantCPGs: map[fwk.EntityKey]*schedulingv1beta1.CompositePodGroup{
				cpgRootKey: cpgRoot,
			},
			wantChildren: map[fwk.EntityKey]sets.Set[fwk.EntityKey]{
				cpgRootKey: sets.New(pgDirectKey),
			},
		},
		{
			name:                     "remove non-existing compositePodGroup returns error",
			compositePodGroupEnabled: true,
			initialGPGs: []*fwk.GenericPodGroup{
				fwk.NewGenericPodGroup(pgDirect),
				fwk.NewGenericCompositePodGroup(cpgRoot),
			},
			gpgToRemove: fwk.NewGenericCompositePodGroup(cpgMid),
			wantErr:     true,
			wantPGs: map[fwk.EntityKey]*schedulingv1beta1.PodGroup{
				pgDirectKey: pgDirect,
			},
			wantCPGs: map[fwk.EntityKey]*schedulingv1beta1.CompositePodGroup{
				cpgRootKey: cpgRoot,
			},
			wantChildren: map[fwk.EntityKey]sets.Set[fwk.EntityKey]{
				cpgRootKey: sets.New(pgDirectKey),
			},
		},
		{
			name:                     "remove podGroup with parent removes it from parent's children list",
			compositePodGroupEnabled: true,
			initialGPGs: []*fwk.GenericPodGroup{
				fwk.NewGenericPodGroup(pgLeaf),
				fwk.NewGenericPodGroup(pgDirect),
				fwk.NewGenericCompositePodGroup(cpgMid),
				fwk.NewGenericCompositePodGroup(cpgRoot),
			},
			gpgToRemove: fwk.NewGenericPodGroup(pgDirect),
			wantErr:     false,
			wantPGs: map[fwk.EntityKey]*schedulingv1beta1.PodGroup{
				pgLeafKey: pgLeaf,
			},
			wantCPGs: map[fwk.EntityKey]*schedulingv1beta1.CompositePodGroup{
				cpgMidKey:  cpgMid,
				cpgRootKey: cpgRoot,
			},
			wantChildren: map[fwk.EntityKey]sets.Set[fwk.EntityKey]{
				cpgRootKey: sets.New(cpgMidKey),
				cpgMidKey:  sets.New(pgLeafKey),
			},
			wantPGStatesExist:  sets.New(pgLeafKey),
			wantCPGStatesExist: sets.New(cpgMidKey, cpgRootKey),
		},
		{
			name:                     "remove middle compositePodGroup removes it from parent's children list without losing its own children",
			compositePodGroupEnabled: true,
			initialGPGs: []*fwk.GenericPodGroup{
				fwk.NewGenericPodGroup(pgLeaf),
				fwk.NewGenericCompositePodGroup(cpgMid),
				fwk.NewGenericCompositePodGroup(cpgRoot),
			},
			gpgToRemove: fwk.NewGenericCompositePodGroup(cpgMid),
			wantErr:     false,
			wantPGs: map[fwk.EntityKey]*schedulingv1beta1.PodGroup{
				pgLeafKey: pgLeaf,
			},
			wantCPGs: map[fwk.EntityKey]*schedulingv1beta1.CompositePodGroup{
				cpgRootKey: cpgRoot,
			},
			wantChildren: map[fwk.EntityKey]sets.Set[fwk.EntityKey]{
				cpgMidKey: sets.New(pgLeafKey),
			},
			wantPGStatesExist:  sets.New(pgLeafKey),
			wantCPGStatesExist: sets.New(cpgMidKey, cpgRootKey),
		},
		{
			name:                     "remove podGroup with member pods retains podGroupStateSnapshot without API object",
			compositePodGroupEnabled: true,
			initialPods:              []*v1.Pod{podInPGLeaf},
			initialGPGs: []*fwk.GenericPodGroup{
				fwk.NewGenericPodGroup(pgLeaf),
				fwk.NewGenericCompositePodGroup(cpgMid),
			},
			gpgToRemove: fwk.NewGenericPodGroup(pgLeaf),
			wantErr:     false,
			wantPGs:     map[fwk.EntityKey]*schedulingv1beta1.PodGroup{},
			wantCPGs: map[fwk.EntityKey]*schedulingv1beta1.CompositePodGroup{
				cpgMidKey: cpgMid,
			},
			wantChildren: map[fwk.EntityKey]sets.Set[fwk.EntityKey]{
				cpgRootKey: sets.New(cpgMidKey),
			},
			wantPGStatesExist:  sets.New(pgLeafKey),
			wantCPGStatesExist: sets.New(cpgMidKey, cpgRootKey),
		},
		{
			name:                     "remove podGroup when compositePodGroupEnabled is false",
			compositePodGroupEnabled: false,
			initialGPGs: []*fwk.GenericPodGroup{
				fwk.NewGenericPodGroup(pgDirect),
				fwk.NewGenericCompositePodGroup(cpgRoot),
			},
			gpgToRemove: fwk.NewGenericPodGroup(pgDirect),
			wantErr:     false,
			wantPGs:     map[fwk.EntityKey]*schedulingv1beta1.PodGroup{},
			wantCPGs: map[fwk.EntityKey]*schedulingv1beta1.CompositePodGroup{
				cpgRootKey: cpgRoot,
			},
			wantChildren:       map[fwk.EntityKey]sets.Set[fwk.EntityKey]{},
			wantPGStatesExist:  sets.New[fwk.EntityKey](),
			wantCPGStatesExist: sets.New(cpgRootKey),
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
				features.GenericWorkload:                 true,
				features.TopologyAwareWorkloadScheduling: tt.compositePodGroupEnabled,
				features.CompositePodGroup:               tt.compositePodGroupEnabled,
			})

			s := NewEmptySnapshot()
			s.genericWorkloadEnabled = true
			s.compositePodGroupEnabled = tt.compositePodGroupEnabled
			if len(tt.initialPods) > 0 {
				s.podGroupStates = createPodGroupStates(tt.initialPods)
			}
			for _, gpg := range tt.initialGPGs {
				if err := s.AddGenericPodGroup(gpg); err != nil {
					t.Fatalf("Setup AddGenericPodGroups() failed: %v", err)
				}
			}

			err := s.RemoveGenericPodGroup(tt.gpgToRemove)
			if (err != nil) != tt.wantErr {
				t.Fatalf("RemoveGenericPodGroup() error = %v, wantErr %v", err, tt.wantErr)
			}

			gotPGs := make(map[fwk.EntityKey]*schedulingv1beta1.PodGroup)
			gotPGStatesExist := sets.New[fwk.EntityKey]()
			for k, pgs := range s.podGroupStates {
				gotPGStatesExist.Insert(k)
				if pgs.podGroup != nil {
					gotPGs[k] = pgs.podGroup
				}
			}

			gotCPGs := make(map[fwk.EntityKey]*schedulingv1beta1.CompositePodGroup)
			gotChildren := make(map[fwk.EntityKey]sets.Set[fwk.EntityKey])
			gotCPGStatesExist := sets.New[fwk.EntityKey]()
			for k, cpgs := range s.compositePodGroupStates {
				gotCPGStatesExist.Insert(k)
				if cpgs.compositePodGroup != nil {
					gotCPGs[k] = cpgs.compositePodGroup
				}
				if len(cpgs.children) > 0 {
					gotChildren[k] = cpgs.children
				}
			}

			if diff := cmp.Diff(tt.wantPGs, gotPGs); diff != "" {
				t.Errorf("Unexpected podGroups (-want, +got):\n%s", diff)
			}
			if diff := cmp.Diff(tt.wantCPGs, gotCPGs); diff != "" {
				t.Errorf("Unexpected compositePodGroups (-want, +got):\n%s", diff)
			}
			if diff := cmp.Diff(tt.wantChildren, gotChildren); diff != "" {
				t.Errorf("Unexpected children (-want, +got):\n%s", diff)
			}
			if tt.wantPGStatesExist != nil {
				if diff := cmp.Diff(tt.wantPGStatesExist, gotPGStatesExist); diff != "" {
					t.Errorf("Unexpected podGroupStates keys (-want, +got):\n%s", diff)
				}
			}
			if tt.wantCPGStatesExist != nil {
				if diff := cmp.Diff(tt.wantCPGStatesExist, gotCPGStatesExist); diff != "" {
					t.Errorf("Unexpected compositePodGroupStates keys (-want, +got):\n%s", diff)
				}
			}
		})
	}
}

func TestSnapshot_PodGroupMembers(t *testing.T) {
	makePod := func(name, podGroup string) *v1.Pod {
		return st.MakePod().Namespace("ns").Name(name).UID(name).PodGroupName(podGroup).Obj()
	}
	makeAssignedPod := func(name, podGroup string) *v1.Pod {
		return st.MakePod().Namespace("ns").Name(name).UID(name).PodGroupName(podGroup).Node("node1").Obj()
	}
	// withLabel adds a label to the pod, e.g. to update the pod without binding it.
	withLabel := func(pod *v1.Pod) *v1.Pod {
		pod.Labels = map[string]string{"foo": "bar"}
		return pod
	}
	makePG := func(name string) *schedulingv1beta1.PodGroup {
		return st.MakePodGroup().Namespace("ns").Name(name).Obj()
	}
	// makePGState returns a pod group state with the given PodGroup object (nil for none) and pods.
	makePGState := func(pg *schedulingv1beta1.PodGroup, pods ...*v1.Pod) *podGroupStateSnapshot {
		pgs := &podGroupStateSnapshot{podGroupStateData: newPodGroupStateData()}
		pgs.podGroup = pg
		for _, pod := range pods {
			pgs.addPod(pod)
		}
		return pgs
	}

	tests := []struct {
		name                   string
		disableGenericWorkload bool
		initialPods            []*v1.Pod
		initialPodGroups       []*schedulingv1beta1.PodGroup
		action                 func(s *Snapshot) error
		wantErr                bool
		// wantPodGroupStates maps pod group names to their expected states.
		wantPodGroupStates map[string]*podGroupStateSnapshot
	}{
		{
			name:             "add unscheduled pod to existing pod group state",
			initialPodGroups: []*schedulingv1beta1.PodGroup{makePG("pg1")},
			action: func(s *Snapshot) error {
				return s.AddPodGroupMember(makePod("p1", "pg1"))
			},
			wantPodGroupStates: map[string]*podGroupStateSnapshot{
				"pg1": makePGState(makePG("pg1"), makePod("p1", "pg1")),
			},
		},
		{
			name:        "add assigned pod to pod group state without PodGroup object",
			initialPods: []*v1.Pod{makePod("p1", "pg1")},
			action: func(s *Snapshot) error {
				return s.AddPodGroupMember(makeAssignedPod("p2", "pg1"))
			},
			wantPodGroupStates: map[string]*podGroupStateSnapshot{
				"pg1": makePGState(nil, makePod("p1", "pg1"), makeAssignedPod("p2", "pg1")),
			},
		},
		{
			name: "add pod creates missing pod group state",
			action: func(s *Snapshot) error {
				return s.AddPodGroupMember(makePod("p1", "pg1"))
			},
			wantPodGroupStates: map[string]*podGroupStateSnapshot{
				"pg1": makePGState(nil, makePod("p1", "pg1")),
			},
		},
		{
			name:             "add pod already in its pod group state returns error",
			initialPods:      []*v1.Pod{makePod("p1", "pg1")},
			initialPodGroups: []*schedulingv1beta1.PodGroup{makePG("pg1")},
			action: func(s *Snapshot) error {
				return s.AddPodGroupMember(makeAssignedPod("p1", "pg1"))
			},
			wantErr: true,
			wantPodGroupStates: map[string]*podGroupStateSnapshot{
				"pg1": makePGState(makePG("pg1"), makePod("p1", "pg1")),
			},
		},
		{
			name:             "add pod with empty UID returns error",
			initialPodGroups: []*schedulingv1beta1.PodGroup{makePG("pg1")},
			action: func(s *Snapshot) error {
				return s.AddPodGroupMember(st.MakePod().Namespace("ns").Name("p1").PodGroupName("pg1").Obj())
			},
			wantErr: true,
			wantPodGroupStates: map[string]*podGroupStateSnapshot{
				"pg1": makePGState(makePG("pg1")),
			},
		},
		{
			name:             "add pod without pod group returns error",
			initialPodGroups: []*schedulingv1beta1.PodGroup{makePG("pg1")},
			action: func(s *Snapshot) error {
				return s.AddPodGroupMember(st.MakePod().Namespace("ns").Name("p1").UID("p1").Obj())
			},
			wantErr: true,
			wantPodGroupStates: map[string]*podGroupStateSnapshot{
				"pg1": makePGState(makePG("pg1")),
			},
		},
		{
			name:                   "add pod with GenericWorkload disabled returns error",
			disableGenericWorkload: true,
			initialPodGroups:       []*schedulingv1beta1.PodGroup{makePG("pg1")},
			action: func(s *Snapshot) error {
				return s.AddPodGroupMember(makePod("p1", "pg1"))
			},
			wantErr: true,
			wantPodGroupStates: map[string]*podGroupStateSnapshot{
				"pg1": makePGState(makePG("pg1")),
			},
		},
		{
			name:             "update binds unscheduled pod",
			initialPods:      []*v1.Pod{makePod("p1", "pg1"), makePod("p2", "pg1")},
			initialPodGroups: []*schedulingv1beta1.PodGroup{makePG("pg1")},
			action: func(s *Snapshot) error {
				return s.UpdatePodGroupMember(makePod("p1", "pg1"), makeAssignedPod("p1", "pg1"))
			},
			wantPodGroupStates: map[string]*podGroupStateSnapshot{
				"pg1": makePGState(makePG("pg1"), makeAssignedPod("p1", "pg1"), makePod("p2", "pg1")),
			},
		},
		{
			name:             "update unscheduled pod without binding",
			initialPods:      []*v1.Pod{makePod("p1", "pg1")},
			initialPodGroups: []*schedulingv1beta1.PodGroup{makePG("pg1")},
			action: func(s *Snapshot) error {
				return s.UpdatePodGroupMember(makePod("p1", "pg1"), withLabel(makePod("p1", "pg1")))
			},
			wantPodGroupStates: map[string]*podGroupStateSnapshot{
				"pg1": makePGState(makePG("pg1"), withLabel(makePod("p1", "pg1"))),
			},
		},
		{
			name:             "update assigned pod",
			initialPods:      []*v1.Pod{makeAssignedPod("p1", "pg1")},
			initialPodGroups: []*schedulingv1beta1.PodGroup{makePG("pg1")},
			action: func(s *Snapshot) error {
				return s.UpdatePodGroupMember(makeAssignedPod("p1", "pg1"), withLabel(makeAssignedPod("p1", "pg1")))
			},
			wantPodGroupStates: map[string]*podGroupStateSnapshot{
				"pg1": makePGState(makePG("pg1"), withLabel(makeAssignedPod("p1", "pg1"))),
			},
		},
		{
			name:             "update with old pod of a different pod returns error",
			initialPods:      []*v1.Pod{makePod("p1", "pg1"), makePod("p2", "pg1")},
			initialPodGroups: []*schedulingv1beta1.PodGroup{makePG("pg1")},
			action: func(s *Snapshot) error {
				return s.UpdatePodGroupMember(makePod("p2", "pg1"), makeAssignedPod("p1", "pg1"))
			},
			wantErr: true,
			wantPodGroupStates: map[string]*podGroupStateSnapshot{
				"pg1": makePGState(makePG("pg1"), makePod("p1", "pg1"), makePod("p2", "pg1")),
			},
		},
		{
			name:             "update with old pod of another pod group returns error",
			initialPods:      []*v1.Pod{makePod("p1", "pg2")},
			initialPodGroups: []*schedulingv1beta1.PodGroup{makePG("pg1"), makePG("pg2")},
			action: func(s *Snapshot) error {
				return s.UpdatePodGroupMember(makePod("p1", "pg1"), makeAssignedPod("p1", "pg2"))
			},
			wantErr: true,
			wantPodGroupStates: map[string]*podGroupStateSnapshot{
				"pg1": makePGState(makePG("pg1")),
				"pg2": makePGState(makePG("pg2"), makePod("p1", "pg2")),
			},
		},
		{
			name:             "update with old pod node not matching stored pod returns error",
			initialPods:      []*v1.Pod{makePod("p1", "pg1")},
			initialPodGroups: []*schedulingv1beta1.PodGroup{makePG("pg1")},
			action: func(s *Snapshot) error {
				return s.UpdatePodGroupMember(makeAssignedPod("p1", "pg1"), withLabel(makeAssignedPod("p1", "pg1")))
			},
			wantErr: true,
			wantPodGroupStates: map[string]*podGroupStateSnapshot{
				"pg1": makePGState(makePG("pg1"), makePod("p1", "pg1")),
			},
		},
		{
			name:             "update unbinding assigned pod returns error",
			initialPods:      []*v1.Pod{makeAssignedPod("p1", "pg1")},
			initialPodGroups: []*schedulingv1beta1.PodGroup{makePG("pg1")},
			action: func(s *Snapshot) error {
				return s.UpdatePodGroupMember(makeAssignedPod("p1", "pg1"), makePod("p1", "pg1"))
			},
			wantErr: true,
			wantPodGroupStates: map[string]*podGroupStateSnapshot{
				"pg1": makePGState(makePG("pg1"), makeAssignedPod("p1", "pg1")),
			},
		},
		{
			name:             "update moving assigned pod to another node returns error",
			initialPods:      []*v1.Pod{makeAssignedPod("p1", "pg1")},
			initialPodGroups: []*schedulingv1beta1.PodGroup{makePG("pg1")},
			action: func(s *Snapshot) error {
				movedPod := st.MakePod().Namespace("ns").Name("p1").UID("p1").PodGroupName("pg1").Node("node2").Obj()
				return s.UpdatePodGroupMember(makeAssignedPod("p1", "pg1"), movedPod)
			},
			wantErr: true,
			wantPodGroupStates: map[string]*podGroupStateSnapshot{
				"pg1": makePGState(makePG("pg1"), makeAssignedPod("p1", "pg1")),
			},
		},
		{
			name:             "update pod missing from its pod group state returns error",
			initialPods:      []*v1.Pod{makePod("p1", "pg1")},
			initialPodGroups: []*schedulingv1beta1.PodGroup{makePG("pg1")},
			action: func(s *Snapshot) error {
				return s.UpdatePodGroupMember(makePod("p2", "pg1"), makeAssignedPod("p2", "pg1"))
			},
			wantErr: true,
			wantPodGroupStates: map[string]*podGroupStateSnapshot{
				"pg1": makePGState(makePG("pg1"), makePod("p1", "pg1")),
			},
		},
		{
			name:             "update moving pod to another pod group returns error",
			initialPods:      []*v1.Pod{makePod("p1", "pg1")},
			initialPodGroups: []*schedulingv1beta1.PodGroup{makePG("pg1"), makePG("pg2")},
			action: func(s *Snapshot) error {
				return s.UpdatePodGroupMember(makePod("p1", "pg1"), makePod("p1", "pg2"))
			},
			wantErr: true,
			wantPodGroupStates: map[string]*podGroupStateSnapshot{
				"pg1": makePGState(makePG("pg1"), makePod("p1", "pg1")),
				"pg2": makePGState(makePG("pg2")),
			},
		},
		{
			name:                   "update pod with GenericWorkload disabled returns error",
			disableGenericWorkload: true,
			initialPods:            []*v1.Pod{makePod("p1", "pg1")},
			initialPodGroups:       []*schedulingv1beta1.PodGroup{makePG("pg1")},
			action: func(s *Snapshot) error {
				return s.UpdatePodGroupMember(makePod("p1", "pg1"), makeAssignedPod("p1", "pg1"))
			},
			wantErr: true,
			wantPodGroupStates: map[string]*podGroupStateSnapshot{
				"pg1": makePGState(makePG("pg1"), makePod("p1", "pg1")),
			},
		},
		{
			name:             "remove pod keeps pod group state with remaining pods",
			initialPods:      []*v1.Pod{makePod("p1", "pg1"), makePod("p2", "pg1")},
			initialPodGroups: []*schedulingv1beta1.PodGroup{makePG("pg1")},
			action: func(s *Snapshot) error {
				return s.RemovePodGroupMember(makePod("p1", "pg1"))
			},
			wantPodGroupStates: map[string]*podGroupStateSnapshot{
				"pg1": makePGState(makePG("pg1"), makePod("p2", "pg1")),
			},
		},
		{
			name:             "remove assigned pod",
			initialPods:      []*v1.Pod{makeAssignedPod("p1", "pg1"), makePod("p2", "pg1")},
			initialPodGroups: []*schedulingv1beta1.PodGroup{makePG("pg1")},
			action: func(s *Snapshot) error {
				return s.RemovePodGroupMember(makeAssignedPod("p1", "pg1"))
			},
			wantPodGroupStates: map[string]*podGroupStateSnapshot{
				"pg1": makePGState(makePG("pg1"), makePod("p2", "pg1")),
			},
		},
		{
			name:             "remove last pod keeps pod group state with PodGroup object",
			initialPods:      []*v1.Pod{makePod("p1", "pg1")},
			initialPodGroups: []*schedulingv1beta1.PodGroup{makePG("pg1")},
			action: func(s *Snapshot) error {
				return s.RemovePodGroupMember(makePod("p1", "pg1"))
			},
			wantPodGroupStates: map[string]*podGroupStateSnapshot{
				"pg1": makePGState(makePG("pg1")),
			},
		},
		{
			name:        "remove last pod deletes pod group state without PodGroup object",
			initialPods: []*v1.Pod{makePod("p1", "pg1"), makePod("p2", "pg2")},
			action: func(s *Snapshot) error {
				return s.RemovePodGroupMember(makePod("p1", "pg1"))
			},
			wantPodGroupStates: map[string]*podGroupStateSnapshot{
				"pg2": makePGState(nil, makePod("p2", "pg2")),
			},
		},
		{
			name:             "remove pod missing from its pod group state returns error",
			initialPods:      []*v1.Pod{makePod("p1", "pg1")},
			initialPodGroups: []*schedulingv1beta1.PodGroup{makePG("pg1")},
			action: func(s *Snapshot) error {
				return s.RemovePodGroupMember(makePod("p2", "pg1"))
			},
			wantErr: true,
			wantPodGroupStates: map[string]*podGroupStateSnapshot{
				"pg1": makePGState(makePG("pg1"), makePod("p1", "pg1")),
			},
		},
		{
			name:             "remove pod of unknown pod group returns error",
			initialPods:      []*v1.Pod{makePod("p1", "pg1")},
			initialPodGroups: []*schedulingv1beta1.PodGroup{makePG("pg1")},
			action: func(s *Snapshot) error {
				return s.RemovePodGroupMember(makePod("p2", "pg2"))
			},
			wantErr: true,
			wantPodGroupStates: map[string]*podGroupStateSnapshot{
				"pg1": makePGState(makePG("pg1"), makePod("p1", "pg1")),
			},
		},
		{
			name:                   "remove pod with GenericWorkload disabled returns error",
			disableGenericWorkload: true,
			initialPods:            []*v1.Pod{makePod("p1", "pg1")},
			initialPodGroups:       []*schedulingv1beta1.PodGroup{makePG("pg1")},
			action: func(s *Snapshot) error {
				return s.RemovePodGroupMember(makePod("p1", "pg1"))
			},
			wantErr: true,
			wantPodGroupStates: map[string]*podGroupStateSnapshot{
				"pg1": makePGState(makePG("pg1"), makePod("p1", "pg1")),
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.GenericWorkload, true)
			s := NewTestSnapshotWithPodGroups(tt.initialPods, nil, tt.initialPodGroups, nil)
			// Disable GenericWorkload only after the initial pod group states are created from the pods.
			s.genericWorkloadEnabled = !tt.disableGenericWorkload

			err := tt.action(s)
			if (err != nil) != tt.wantErr {
				t.Fatalf("Unexpected error: %v, wantErr: %v", err, tt.wantErr)
			}

			want := make(map[fwk.EntityKey]*podGroupStateSnapshot, len(tt.wantPodGroupStates))
			for name, pgs := range tt.wantPodGroupStates {
				want[fwk.PodGroupKey("ns", name)] = pgs
			}
			if diff := cmp.Diff(want, s.podGroupStates, podGroupStateCmpOpts...); diff != "" {
				t.Errorf("Unexpected pod group states (-want, +got):\n%s", diff)
			}
		})
	}
}
