/*
Copyright 2019 The Kubernetes Authors.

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

package interpodaffinity

import (
	"context"
	"fmt"
	"testing"

	"github.com/google/go-cmp/cmp"

	v1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	"k8s.io/klog/v2/ktesting"
	fwk "k8s.io/kube-scheduler/framework"
	"k8s.io/kubernetes/pkg/features"
	"k8s.io/kubernetes/pkg/scheduler/apis/config"
	"k8s.io/kubernetes/pkg/scheduler/backend/cache"
	"k8s.io/kubernetes/pkg/scheduler/framework"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/feature"
	plugintesting "k8s.io/kubernetes/pkg/scheduler/framework/plugins/testing"
	schedruntime "k8s.io/kubernetes/pkg/scheduler/framework/runtime"
	"k8s.io/kubernetes/pkg/scheduler/metrics"
	st "k8s.io/kubernetes/pkg/scheduler/testing"
)

const defaultNamespace = ""

var preFilterStateCmpOpts = []cmp.Option{
	cmp.AllowUnexported(preFilterState{}, framework.PodInfo{}),
}

func init() {
	metrics.Register()
}

func createPodWithAffinityTerms(namespace, nodeName string, labels map[string]string, affinity, antiAffinity []v1.PodAffinityTerm) *v1.Pod {
	return &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Labels:    labels,
			Namespace: namespace,
		},
		Spec: v1.PodSpec{
			NodeName: nodeName,
			Affinity: &v1.Affinity{
				PodAffinity: &v1.PodAffinity{
					RequiredDuringSchedulingIgnoredDuringExecution: affinity,
				},
				PodAntiAffinity: &v1.PodAntiAffinity{
					RequiredDuringSchedulingIgnoredDuringExecution: antiAffinity,
				},
			},
		},
	}
}

func makeNodeWithLabels(name string, labels map[string]string) *v1.Node {
	return st.MakeNode().Name(name).Labels(labels).Obj()
}

func makeScheduledPodWithLabels(namespace, node string, labels map[string]string) *v1.Pod {
	return st.MakePod().Namespace(namespace).Labels(labels).Node(node).Obj()
}

func TestRequiredAffinitySingleNode(t *testing.T) {
	podLabel := map[string]string{"service": "securityscan"}
	pod := makeScheduledPodWithLabels(defaultNamespace, "node1", podLabel)

	labels1 := map[string]string{
		"region": "r1",
		"zone":   "z11",
	}
	podLabel2 := map[string]string{"security": "S1"}
	node1 := *makeNodeWithLabels("node1", labels1)

	tests := []struct {
		pod                 *v1.Pod
		pods                []*v1.Pod
		node                *v1.Node
		name                string
		wantPreFilterStatus *fwk.Status
		wantFilterStatus    *fwk.Status
	}{
		{
			name:                "A pod that has no required pod affinity scheduling rules can schedule onto a node with no existing pods",
			pod:                 new(v1.Pod),
			node:                &node1,
			wantPreFilterStatus: fwk.NewStatus(fwk.Skip),
		},
		{
			name: "satisfies with requiredDuringSchedulingIgnoredDuringExecution in PodAffinity using In operator that matches the existing pod",
			pod:  st.MakePod().Namespace(defaultNamespace).Labels(podLabel2).PodAffinityIn("service", "region", []string{"securityscan", "value2"}, st.PodAffinityWithRequiredReq).Obj(),
			pods: []*v1.Pod{pod},
			node: &node1,
		},
		{
			name: "satisfies the pod with requiredDuringSchedulingIgnoredDuringExecution in PodAffinity using not in operator in labelSelector that matches the existing pod",
			pod:  st.MakePod().Namespace(defaultNamespace).Labels(podLabel2).PodAffinityNotIn("service", "region", []string{"securityscan3", "value3"}, st.PodAffinityWithRequiredReq).Obj(),
			pods: []*v1.Pod{pod},
			node: &node1,
		},
		{
			name: "Does not satisfy the PodAffinity with labelSelector because of diff Namespace",
			pod: createPodWithAffinityTerms(defaultNamespace, "", podLabel2,
				[]v1.PodAffinityTerm{
					{
						LabelSelector: &metav1.LabelSelector{
							MatchExpressions: []metav1.LabelSelectorRequirement{
								{
									Key:      "service",
									Operator: metav1.LabelSelectorOpIn,
									Values:   []string{"securityscan", "value2"},
								},
							},
						},
						Namespaces: []string{"DiffNameSpace"},
					},
				}, nil),
			pods: []*v1.Pod{makeScheduledPodWithLabels("ns", "node1", map[string]string{"service": "securityscan"})},
			node: &node1,
			wantFilterStatus: fwk.NewStatus(
				fwk.UnschedulableAndUnresolvable,
				ErrReasonAffinityRulesNotMatch,
			),
		},
		{
			name: "Doesn't satisfy the PodAffinity because of unmatching labelSelector with the existing pod",
			pod:  st.MakePod().Namespace(defaultNamespace).Labels(podLabel).PodAffinityIn("service", "", []string{"antivirusscan", "value2"}, st.PodAffinityWithRequiredReq).Obj(),
			pods: []*v1.Pod{pod},
			node: &node1,
			wantFilterStatus: fwk.NewStatus(
				fwk.UnschedulableAndUnresolvable,
				ErrReasonAffinityRulesNotMatch,
			),
		},
		{
			name: "satisfies the PodAffinity with different label Operators in multiple RequiredDuringSchedulingIgnoredDuringExecution ",
			pod: createPodWithAffinityTerms(defaultNamespace, "", podLabel2,
				[]v1.PodAffinityTerm{
					{
						LabelSelector: &metav1.LabelSelector{
							MatchExpressions: []metav1.LabelSelectorRequirement{
								{
									Key:      "service",
									Operator: metav1.LabelSelectorOpExists,
								}, {
									Key:      "wrongkey",
									Operator: metav1.LabelSelectorOpDoesNotExist,
								},
							},
						},
						TopologyKey: "region",
					}, {
						LabelSelector: &metav1.LabelSelector{
							MatchExpressions: []metav1.LabelSelectorRequirement{
								{
									Key:      "service",
									Operator: metav1.LabelSelectorOpIn,
									Values:   []string{"securityscan"},
								}, {
									Key:      "service",
									Operator: metav1.LabelSelectorOpNotIn,
									Values:   []string{"WrongValue"},
								},
							},
						},
						TopologyKey: "region",
					},
				}, nil),
			pods: []*v1.Pod{pod},
			node: &node1,
		},
		{
			name: "The labelSelector requirements(items of matchExpressions) are ANDed, the pod cannot schedule onto the node because one of the matchExpression item don't match.",
			pod: createPodWithAffinityTerms(defaultNamespace, "", podLabel2,
				[]v1.PodAffinityTerm{
					{
						LabelSelector: &metav1.LabelSelector{
							MatchExpressions: []metav1.LabelSelectorRequirement{
								{
									Key:      "service",
									Operator: metav1.LabelSelectorOpExists,
								}, {
									Key:      "wrongkey",
									Operator: metav1.LabelSelectorOpDoesNotExist,
								},
							},
						},
						TopologyKey: "region",
					}, {
						LabelSelector: &metav1.LabelSelector{
							MatchExpressions: []metav1.LabelSelectorRequirement{
								{
									Key:      "service",
									Operator: metav1.LabelSelectorOpIn,
									Values:   []string{"securityscan2"},
								}, {
									Key:      "service",
									Operator: metav1.LabelSelectorOpNotIn,
									Values:   []string{"WrongValue"},
								},
							},
						},
						TopologyKey: "region",
					},
				}, nil),
			pods: []*v1.Pod{pod},
			node: &node1,
			wantFilterStatus: fwk.NewStatus(
				fwk.UnschedulableAndUnresolvable,
				ErrReasonAffinityRulesNotMatch,
			),
		},
		{
			name: "satisfies the PodAffinity and PodAntiAffinity with the existing pod",
			pod: st.MakePod().Namespace(defaultNamespace).Labels(podLabel2).
				PodAffinityIn("service", "region", []string{"securityscan", "value2"}, st.PodAffinityWithRequiredReq).
				PodAntiAffinityIn("service", "node", []string{"antivirusscan", "value2"}, st.PodAntiAffinityWithRequiredReq).Obj(),
			pods: []*v1.Pod{pod},
			node: &node1,
		},
		{
			name: "satisfies the PodAffinity and PodAntiAffinity and PodAntiAffinity symmetry with the existing pod",
			pod: st.MakePod().Namespace(defaultNamespace).Labels(podLabel2).
				PodAffinityIn("service", "region", []string{"securityscan", "value2"}, st.PodAffinityWithRequiredReq).
				PodAntiAffinityIn("service", "node", []string{"antivirusscan", "value2"}, st.PodAntiAffinityWithRequiredReq).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Namespace(defaultNamespace).Node("node1").Labels(podLabel).
					PodAntiAffinityIn("service", "node", []string{"antivirusscan", "value2"}, st.PodAntiAffinityWithRequiredReq).Obj(),
			},
			node: &node1,
		},
		{
			name: "satisfies the PodAffinity but doesn't satisfy the PodAntiAffinity with the existing pod",
			pod: st.MakePod().Namespace(defaultNamespace).Labels(podLabel2).
				PodAffinityIn("service", "region", []string{"securityscan", "value2"}, st.PodAffinityWithRequiredReq).
				PodAntiAffinityIn("service", "zone", []string{"securityscan", "value2"}, st.PodAntiAffinityWithRequiredReq).Obj(),
			pods: []*v1.Pod{pod},
			node: &node1,
			wantFilterStatus: fwk.NewStatus(
				fwk.Unschedulable,
				ErrReasonAntiAffinityRulesNotMatch,
			),
		},
		{
			name: "satisfies the PodAffinity and PodAntiAffinity but doesn't satisfy PodAntiAffinity symmetry with the existing pod",
			pod: st.MakePod().Namespace(defaultNamespace).Labels(podLabel).
				PodAffinityIn("service", "region", []string{"securityscan", "value2"}, st.PodAffinityWithRequiredReq).
				PodAntiAffinityIn("service", "node", []string{"antivirusscan", "value2"}, st.PodAntiAffinityWithRequiredReq).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Namespace(defaultNamespace).Labels(podLabel).Node("node1").PodAntiAffinityIn("service", "zone", []string{"securityscan", "value2"}, st.PodAntiAffinityWithRequiredReq).Obj(),
			},
			node: &node1,
			wantFilterStatus: fwk.NewStatus(
				fwk.Unschedulable,
				ErrReasonExistingAntiAffinityRulesNotMatch,
			),
		},
		{
			name: "pod matches its own Label in PodAffinity and that matches the existing pod Labels",
			pod: st.MakePod().Namespace(defaultNamespace).Labels(podLabel).
				PodAffinityNotIn("service", "region", []string{"securityscan", "value2"}, st.PodAffinityWithRequiredReq).Obj(),
			pods: []*v1.Pod{makeScheduledPodWithLabels(defaultNamespace, "node2", map[string]string{"service": "securityscan"})},
			node: &node1,
			wantFilterStatus: fwk.NewStatus(
				fwk.UnschedulableAndUnresolvable,
				ErrReasonAffinityRulesNotMatch,
			),
		},
		{
			name: "verify that PodAntiAffinity from existing pod is respected when pod has no AntiAffinity constraints. doesn't satisfy PodAntiAffinity symmetry with the existing pod",
			pod:  st.MakePod().Labels(podLabel).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Namespace(defaultNamespace).Node("node1").Labels(podLabel).
					PodAntiAffinityIn("service", "zone", []string{"securityscan", "value2"}, st.PodAntiAffinityWithRequiredReq).Obj(),
			},
			node: &node1,
			wantFilterStatus: fwk.NewStatus(
				fwk.Unschedulable,
				ErrReasonExistingAntiAffinityRulesNotMatch,
			),
		},
		{
			name: "verify that PodAntiAffinity from existing pod is respected when pod has no AntiAffinity constraints. satisfy PodAntiAffinity symmetry with the existing pod",
			pod:  st.MakePod().Labels(podLabel).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Namespace(defaultNamespace).Node("node1").Labels(podLabel).
					PodAntiAffinityNotIn("service", "zone", []string{"securityscan", "value2"}, st.PodAntiAffinityWithRequiredReq).Obj(),
			},
			node:                &node1,
			wantPreFilterStatus: fwk.NewStatus(fwk.Skip),
		},
		{
			name: "satisfies the PodAntiAffinity with existing pod but doesn't satisfy PodAntiAffinity symmetry with incoming pod",
			pod: st.MakePod().Namespace(defaultNamespace).Labels(podLabel).
				PodAntiAffinityExists("service", "region", st.PodAntiAffinityWithRequiredReq).
				PodAntiAffinityExists("security", "region", st.PodAntiAffinityWithRequiredReq).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Namespace(defaultNamespace).Node("node1").Labels(podLabel2).
					PodAntiAffinityExists("security", "zone", st.PodAntiAffinityWithRequiredReq).Obj(),
			},
			node: &node1,
			wantFilterStatus: fwk.NewStatus(
				fwk.Unschedulable,
				ErrReasonAntiAffinityRulesNotMatch,
			),
		},
		{
			name: "PodAntiAffinity symmetry check a1: incoming pod and existing pod partially match each other on AffinityTerms",
			pod: st.MakePod().Namespace(defaultNamespace).Labels(podLabel).
				PodAntiAffinityExists("service", "zone", st.PodAntiAffinityWithRequiredReq).
				PodAntiAffinityExists("security", "zone", st.PodAntiAffinityWithRequiredReq).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Namespace(defaultNamespace).Node("node1").Labels(podLabel2).
					PodAntiAffinityExists("security", "zone", st.PodAntiAffinityWithRequiredReq).Obj(),
			},
			node: &node1,
			wantFilterStatus: fwk.NewStatus(
				fwk.Unschedulable,
				ErrReasonAntiAffinityRulesNotMatch,
			),
		},
		{
			name: "PodAntiAffinity symmetry check a2: incoming pod and existing pod partially match each other on AffinityTerms",
			pod: st.MakePod().Namespace(defaultNamespace).Labels(podLabel2).
				PodAntiAffinityExists("security", "zone", st.PodAntiAffinityWithRequiredReq).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Namespace(defaultNamespace).Node("node1").Labels(podLabel).
					PodAntiAffinityExists("service", "zone", st.PodAntiAffinityWithRequiredReq).
					PodAntiAffinityExists("security", "zone", st.PodAntiAffinityWithRequiredReq).Obj(),
			},
			node: &node1,
			wantFilterStatus: fwk.NewStatus(
				fwk.Unschedulable,
				ErrReasonExistingAntiAffinityRulesNotMatch,
			),
		},
		{
			name: "PodAntiAffinity symmetry check b1: incoming pod and existing pod partially match each other on AffinityTerms",
			pod: st.MakePod().Namespace(defaultNamespace).Labels(map[string]string{"abc": "", "xyz": ""}).
				PodAntiAffinityExists("abc", "zone", st.PodAntiAffinityWithRequiredReq).
				PodAntiAffinityExists("def", "zone", st.PodAntiAffinityWithRequiredReq).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Namespace(defaultNamespace).Node("node1").Labels(map[string]string{"def": "", "xyz": ""}).
					PodAntiAffinityExists("abc", "zone", st.PodAntiAffinityWithRequiredReq).
					PodAntiAffinityExists("def", "zone", st.PodAntiAffinityWithRequiredReq).Obj(),
			},
			node: &node1,
			wantFilterStatus: fwk.NewStatus(
				fwk.Unschedulable,
				ErrReasonAntiAffinityRulesNotMatch,
			),
		},
		{
			name: "PodAntiAffinity symmetry check b2: incoming pod and existing pod partially match each other on AffinityTerms",
			pod: st.MakePod().Namespace(defaultNamespace).Labels(map[string]string{"def": "", "xyz": ""}).
				PodAntiAffinityExists("abc", "zone", st.PodAntiAffinityWithRequiredReq).
				PodAntiAffinityExists("def", "zone", st.PodAntiAffinityWithRequiredReq).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Namespace(defaultNamespace).Node("node1").Labels(map[string]string{"abc": "", "xyz": ""}).
					PodAntiAffinityExists("abc", "zone", st.PodAntiAffinityWithRequiredReq).
					PodAntiAffinityExists("def", "zone", st.PodAntiAffinityWithRequiredReq).Obj(),
			},
			node: &node1,
			wantFilterStatus: fwk.NewStatus(
				fwk.Unschedulable,
				ErrReasonAntiAffinityRulesNotMatch,
			),
		},
		{
			name: "PodAffinity fails PreFilter with an invalid affinity label syntax",
			pod: st.MakePod().Namespace(defaultNamespace).Labels(podLabel).
				PodAffinityIn("service", "region", []string{"{{.bad-value.}}"}, st.PodAffinityWithRequiredReq).
				PodAffinityIn("service", "node", []string{"antivirusscan", "value2"}, st.PodAffinityWithRequiredReq).Obj(),
			node: &node1,
			wantPreFilterStatus: fwk.NewStatus(
				fwk.UnschedulableAndUnresolvable,
				`parsing pod: requiredAffinityTerms: values[0][service]: Invalid value: "{{.bad-value.}}": a valid label must be an empty string or consist of alphanumeric characters, '-', '_' or '.', and must start and end with an alphanumeric character (e.g. 'MyValue',  or 'my_value',  or '12345', regex used for validation is '(([A-Za-z0-9][-A-Za-z0-9_.]*)?[A-Za-z0-9])?')`,
			),
		},
		{
			name: "PodAntiAffinity fails PreFilter with an invalid antiaffinity label syntax",
			pod: st.MakePod().Namespace(defaultNamespace).Labels(podLabel).
				PodAffinityIn("service", "region", []string{"foo"}, st.PodAffinityWithRequiredReq).
				PodAffinityIn("service", "node", []string{"{{.bad-value.}}"}, st.PodAffinityWithRequiredReq).Obj(),
			node: &node1,
			wantPreFilterStatus: fwk.NewStatus(
				fwk.UnschedulableAndUnresolvable,
				`parsing pod: requiredAffinityTerms: values[0][service]: Invalid value: "{{.bad-value.}}": a valid label must be an empty string or consist of alphanumeric characters, '-', '_' or '.', and must start and end with an alphanumeric character (e.g. 'MyValue',  or 'my_value',  or '12345', regex used for validation is '(([A-Za-z0-9][-A-Za-z0-9_.]*)?[A-Za-z0-9])?')`,
			),
		},
		{
			name: "affinity with NamespaceSelector",
			pod: createPodWithAffinityTerms(defaultNamespace, "", podLabel2,
				[]v1.PodAffinityTerm{
					{
						LabelSelector: &metav1.LabelSelector{
							MatchExpressions: []metav1.LabelSelectorRequirement{
								{
									Key:      "service",
									Operator: metav1.LabelSelectorOpIn,
									Values:   []string{"securityscan", "value2"},
								},
							},
						},
						NamespaceSelector: &metav1.LabelSelector{
							MatchExpressions: []metav1.LabelSelectorRequirement{
								{
									Key:      "team",
									Operator: metav1.LabelSelectorOpIn,
									Values:   []string{"team1"},
								},
							},
						},
						TopologyKey: "region",
					},
				}, nil),
			pods: []*v1.Pod{makeScheduledPodWithLabels("subteam1.team1", "node1", podLabel)},
			node: &node1,
		},
		{
			name: "affinity with non-matching NamespaceSelector",
			pod: createPodWithAffinityTerms(defaultNamespace, "", podLabel2,
				[]v1.PodAffinityTerm{
					{
						LabelSelector: &metav1.LabelSelector{
							MatchExpressions: []metav1.LabelSelectorRequirement{
								{
									Key:      "service",
									Operator: metav1.LabelSelectorOpIn,
									Values:   []string{"securityscan", "value2"},
								},
							},
						},
						NamespaceSelector: &metav1.LabelSelector{
							MatchExpressions: []metav1.LabelSelectorRequirement{
								{
									Key:      "team",
									Operator: metav1.LabelSelectorOpIn,
									Values:   []string{"team1"},
								},
							},
						},
						TopologyKey: "region",
					},
				}, nil),
			pods: []*v1.Pod{makeScheduledPodWithLabels("subteam1.team2", "node1", podLabel)},
			node: &node1,
			wantFilterStatus: fwk.NewStatus(
				fwk.UnschedulableAndUnresolvable,
				ErrReasonAffinityRulesNotMatch,
			),
		},
		{
			name: "anti-affinity with matching NamespaceSelector",
			pod: createPodWithAffinityTerms("subteam1.team1", "", podLabel2, nil,
				[]v1.PodAffinityTerm{
					{
						LabelSelector: &metav1.LabelSelector{
							MatchExpressions: []metav1.LabelSelectorRequirement{
								{
									Key:      "service",
									Operator: metav1.LabelSelectorOpIn,
									Values:   []string{"securityscan", "value2"},
								},
							},
						},
						NamespaceSelector: &metav1.LabelSelector{
							MatchExpressions: []metav1.LabelSelectorRequirement{
								{
									Key:      "team",
									Operator: metav1.LabelSelectorOpIn,
									Values:   []string{"team1"},
								},
							},
						},
						TopologyKey: "zone",
					},
				}),
			pods: []*v1.Pod{makeScheduledPodWithLabels("subteam2.team1", "node1", podLabel)},
			node: &node1,
			wantFilterStatus: fwk.NewStatus(
				fwk.Unschedulable,
				ErrReasonAntiAffinityRulesNotMatch,
			),
		},
		{
			name: "anti-affinity with matching all NamespaceSelector",
			pod: createPodWithAffinityTerms("subteam1.team1", "", podLabel2, nil,
				[]v1.PodAffinityTerm{
					{
						LabelSelector: &metav1.LabelSelector{
							MatchExpressions: []metav1.LabelSelectorRequirement{
								{
									Key:      "service",
									Operator: metav1.LabelSelectorOpIn,
									Values:   []string{"securityscan", "value2"},
								},
							},
						},
						NamespaceSelector: &metav1.LabelSelector{},
						TopologyKey:       "zone",
					},
				}),
			pods: []*v1.Pod{makeScheduledPodWithLabels("subteam2.team1", "node1", podLabel)},
			node: &node1,
			wantFilterStatus: fwk.NewStatus(
				fwk.Unschedulable,
				ErrReasonAntiAffinityRulesNotMatch,
			),
		},
		{
			name: "anti-affinity with non-matching NamespaceSelector",
			pod: createPodWithAffinityTerms("subteam1.team1", "", podLabel2, nil,
				[]v1.PodAffinityTerm{
					{
						LabelSelector: &metav1.LabelSelector{
							MatchExpressions: []metav1.LabelSelectorRequirement{
								{
									Key:      "service",
									Operator: metav1.LabelSelectorOpIn,
									Values:   []string{"securityscan", "value2"},
								},
							},
						},
						NamespaceSelector: &metav1.LabelSelector{
							MatchExpressions: []metav1.LabelSelectorRequirement{
								{
									Key:      "team",
									Operator: metav1.LabelSelectorOpIn,
									Values:   []string{"team1"},
								},
							},
						},
						TopologyKey: "zone",
					},
				}),
			pods: []*v1.Pod{makeScheduledPodWithLabels("subteam1.team2", "node1", podLabel)},
			node: &node1,
		},
	}

	for _, interPodAffinityHostnameFastPathEnabled := range []bool{true, false} {
		for _, test := range tests {
			t.Run(fmt.Sprintf("%s/InterPodAffinityHostnameFastPath=%v", test.name, interPodAffinityHostnameFastPathEnabled), func(t *testing.T) {
				featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InterPodAffinityHostnameFastPath, interPodAffinityHostnameFastPathEnabled)

				_, ctx := ktesting.NewTestContext(t)
				ctx, cancel := context.WithCancel(ctx)
				defer cancel()
				snapshot := cache.NewSnapshot(test.pods, []*v1.Node{test.node})
				nodeInfos, err := snapshot.NodeInfos().List()
				if err != nil {
					t.Fatal(err)
				}
				p := plugintesting.SetupPluginWithInformers(ctx, t, schedruntime.FactoryAdapter(feature.Features{EnableInterPodAffinityHostnameFastPath: interPodAffinityHostnameFastPathEnabled}, New), &config.InterPodAffinityArgs{}, snapshot, namespaces)
				state := framework.NewCycleState()
				_, preFilterStatus := p.(fwk.PreFilterPlugin).PreFilter(ctx, state, test.pod, nodeInfos)
				if diff := cmp.Diff(test.wantPreFilterStatus, preFilterStatus); diff != "" {
					t.Errorf("PreFilter: status does not match (-want,+got):\n%s", diff)
				}
				if !preFilterStatus.IsSuccess() {
					return
				}

				nodeInfo := mustGetNodeInfo(t, snapshot, test.node.Name)
				gotStatus := p.(fwk.FilterPlugin).Filter(ctx, state, test.pod, nodeInfo)
				if diff := cmp.Diff(test.wantFilterStatus, gotStatus); diff != "" {
					t.Errorf("Filter: status does not match (-want,+got):\n%s", diff)
				}
			})
		}
	}
}

func TestRequiredAffinityMultipleNodes(t *testing.T) {
	podLabelA := map[string]string{
		"foo": "bar",
	}
	labelRgChina := map[string]string{
		"region": "China",
	}
	labelRgChinaAzAz1 := map[string]string{
		"region": "China",
		"az":     "az1",
	}
	labelRgIndia := map[string]string{
		"region": "India",
	}

	tests := []struct {
		pod                 *v1.Pod
		pods                []*v1.Pod
		nodes               []*v1.Node
		wantFilterStatuses  []*fwk.Status
		wantPreFilterStatus *fwk.Status
		name                string
	}{
		{
			pod: st.MakePod().Namespace(defaultNamespace).PodAffinityIn("foo", "region", []string{"bar"}, st.PodAffinityWithRequiredReq).Obj(),
			pods: []*v1.Pod{
				makeScheduledPodWithLabels(defaultNamespace, "node1", podLabelA),
			},
			nodes: []*v1.Node{
				makeNodeWithLabels("node1", labelRgChina),
				makeNodeWithLabels("node2", labelRgChinaAzAz1),
				makeNodeWithLabels("node3", labelRgIndia),
			},
			wantFilterStatuses: []*fwk.Status{
				nil,
				nil,
				fwk.NewStatus(
					fwk.UnschedulableAndUnresolvable,
					ErrReasonAffinityRulesNotMatch,
				),
			},
			name: "A pod can be scheduled onto all the nodes that have the same topology key & label value with one of them has an existing pod that matches the affinity rules",
		},
		{
			pod: st.MakePod().Namespace(defaultNamespace).Labels(map[string]string{"foo": "bar", "service": "securityscan"}).
				PodAffinityIn("foo", "zone", []string{"bar"}, st.PodAffinityWithRequiredReq).
				PodAffinityIn("service", "zone", []string{"securityscan"}, st.PodAffinityWithRequiredReq).Obj(),
			pods: []*v1.Pod{
				makeScheduledPodWithLabels(defaultNamespace, "nodeA", map[string]string{"foo": "bar"}),
			},
			nodes: []*v1.Node{
				makeNodeWithLabels("nodeA", map[string]string{"zone": "az1", "hostname": "h1"}),
				makeNodeWithLabels("nodeB", map[string]string{"zone": "az2", "hostname": "h2"}),
			},
			wantFilterStatuses: []*fwk.Status{nil, nil},
			name: "The affinity rule is to schedule all of the pods of this collection to the same zone. The first pod of the collection " +
				"should not be blocked from being scheduled onto any node, even there's no existing pod that matches the rule anywhere.",
		},
		{
			pod: st.MakePod().Namespace(defaultNamespace).Labels(map[string]string{"foo": "bar", "service": "securityscan"}).
				PodAffinityIn("foo", "zone", []string{"bar"}, st.PodAffinityWithRequiredReq).
				PodAffinityIn("service", "zone", []string{"securityscan"}, st.PodAffinityWithRequiredReq).Obj(),
			pods: []*v1.Pod{
				makeScheduledPodWithLabels(defaultNamespace, "nodeA", map[string]string{"foo": "bar"}),
			},
			nodes: []*v1.Node{
				makeNodeWithLabels("nodeA", map[string]string{"zoneLabel": "az1", "hostname": "h1"}),
				makeNodeWithLabels("nodeB", map[string]string{"zoneLabel": "az2", "hostname": "h2"}),
			},
			wantFilterStatuses: []*fwk.Status{
				fwk.NewStatus(
					fwk.UnschedulableAndUnresolvable,
					ErrReasonAffinityRulesNotMatch,
				),
				fwk.NewStatus(
					fwk.UnschedulableAndUnresolvable,
					ErrReasonAffinityRulesNotMatch,
				),
			},
			name: "The first pod of the collection can only be scheduled on nodes labelled with the requested topology keys",
		},
		{
			pod: st.MakePod().Namespace(defaultNamespace).PodAntiAffinityIn("foo", "region", []string{"abc"}, st.PodAntiAffinityWithRequiredReq).Obj(),
			pods: []*v1.Pod{
				makeScheduledPodWithLabels(defaultNamespace, "nodeA", map[string]string{"foo": "abc"}),
			},
			nodes: []*v1.Node{
				makeNodeWithLabels("nodeA", map[string]string{"region": "r1", "hostname": "nodeA"}),
				makeNodeWithLabels("nodeB", map[string]string{"region": "r1", "hostname": "nodeB"}),
			},
			wantFilterStatuses: []*fwk.Status{
				fwk.NewStatus(
					fwk.Unschedulable,
					ErrReasonAntiAffinityRulesNotMatch,
				),
				fwk.NewStatus(
					fwk.Unschedulable,
					ErrReasonAntiAffinityRulesNotMatch,
				),
			},
			name: "NodeA and nodeB have same topologyKey and label value. NodeA has an existing pod that matches the inter pod affinity rule. The pod can not be scheduled onto nodeA and nodeB.",
		},
		{
			pod: st.MakePod().Namespace(defaultNamespace).PodAntiAffinityIn("foo", "region", []string{"abc"}, st.PodAntiAffinityWithRequiredReq).
				PodAntiAffinityIn("service", "zone", []string{"securityscan"}, st.PodAntiAffinityWithRequiredReq).Obj(),
			pods: []*v1.Pod{
				makeScheduledPodWithLabels(defaultNamespace, "nodeA", map[string]string{"foo": "abc", "service": "securityscan"}),
			},
			nodes: []*v1.Node{
				makeNodeWithLabels("nodeA", map[string]string{"region": "r1", "zone": "z1", "hostname": "nodeA"}),
				makeNodeWithLabels("nodeB", map[string]string{"region": "r1", "zone": "z2", "hostname": "nodeB"}),
			},
			wantFilterStatuses: []*fwk.Status{
				fwk.NewStatus(
					fwk.Unschedulable,
					ErrReasonAntiAffinityRulesNotMatch,
				),
				fwk.NewStatus(
					fwk.Unschedulable,
					ErrReasonAntiAffinityRulesNotMatch,
				),
			},
			name: "This test ensures that anti-affinity matches a pod when any term of the anti-affinity rule matches a pod.",
		},
		{
			pod: st.MakePod().Namespace(defaultNamespace).PodAntiAffinityIn("foo", "region", []string{"abc"}, st.PodAntiAffinityWithRequiredReq).Obj(),
			pods: []*v1.Pod{
				makeScheduledPodWithLabels(defaultNamespace, "nodeA", map[string]string{"foo": "abc"}),
			},
			nodes: []*v1.Node{
				makeNodeWithLabels("nodeA", labelRgChina),
				makeNodeWithLabels("nodeB", labelRgChinaAzAz1),
				makeNodeWithLabels("nodeC", labelRgIndia),
			},
			wantFilterStatuses: []*fwk.Status{
				fwk.NewStatus(
					fwk.Unschedulable,
					ErrReasonAntiAffinityRulesNotMatch,
				),
				fwk.NewStatus(
					fwk.Unschedulable,
					ErrReasonAntiAffinityRulesNotMatch,
				),
				nil,
			},
			name: "NodeA and nodeB have same topologyKey and label value. NodeA has an existing pod that matches the inter pod affinity rule. The pod can not be scheduled onto nodeA and nodeB but can be scheduled onto nodeC",
		},
		{
			pod: st.MakePod().Namespace("NS1").Labels(map[string]string{"foo": "123"}).PodAntiAffinityIn("foo", "region", []string{"bar"}, st.PodAntiAffinityWithRequiredReq).Obj(),
			pods: []*v1.Pod{
				makeScheduledPodWithLabels("NS1", "nodeA", map[string]string{"foo": "bar"}),
				st.MakePod().Node("nodeC").Namespace("NS2").PodAntiAffinityIn("foo", "region", []string{"123"}, st.PodAntiAffinityWithRequiredReq).Obj(),
			},
			nodes: []*v1.Node{
				makeNodeWithLabels("nodeA", labelRgChina),
				makeNodeWithLabels("nodeB", labelRgChinaAzAz1),
				makeNodeWithLabels("nodeC", labelRgIndia),
			},
			wantFilterStatuses: []*fwk.Status{
				fwk.NewStatus(
					fwk.Unschedulable,
					ErrReasonAntiAffinityRulesNotMatch,
				),
				fwk.NewStatus(
					fwk.Unschedulable,
					ErrReasonAntiAffinityRulesNotMatch,
				),
				nil,
			},
			name: "NodeA and nodeB have same topologyKey and label value. NodeA has an existing pod that matches the inter pod affinity rule. The pod can not be scheduled onto nodeA, nodeB, but can be scheduled onto nodeC (NodeC has an existing pod that match the inter pod affinity rule but in different namespace)",
		},
		{
			pod: st.MakePod().Label("foo", "").Obj(),
			pods: []*v1.Pod{
				st.MakePod().Node("nodeA").Namespace(defaultNamespace).PodAntiAffinityExists("foo", "invalid-node-label", st.PodAntiAffinityWithRequiredReq).Obj(),
			},
			nodes: []*v1.Node{
				makeNodeWithLabels("nodeA", map[string]string{"region": "r1", "zone": "z1", "hostname": "nodeA"}),
				makeNodeWithLabels("nodeB", map[string]string{"region": "r1", "zone": "z1", "hostname": "nodeB"}),
			},
			wantPreFilterStatus: fwk.NewStatus(fwk.Skip),
			wantFilterStatuses:  []*fwk.Status{nil, nil},
			name:                "Test existing pod's anti-affinity: if an existing pod has a term with invalid topologyKey, labelSelector of the term is firstly checked, and then topologyKey of the term is also checked",
		},
		{
			pod: st.MakePod().Node("nodeA").Namespace(defaultNamespace).PodAntiAffinityExists("foo", "invalid-node-label", st.PodAntiAffinityWithRequiredReq).Obj(),
			pods: []*v1.Pod{
				makeScheduledPodWithLabels(defaultNamespace, "nodeA", map[string]string{"foo": ""}),
			},
			nodes: []*v1.Node{
				makeNodeWithLabels("nodeA", map[string]string{"region": "r1", "zone": "z1", "hostname": "nodeA"}),
				makeNodeWithLabels("nodeB", map[string]string{"region": "r1", "zone": "z1", "hostname": "nodeB"}),
			},
			wantFilterStatuses: []*fwk.Status{nil, nil},
			name:               "Test incoming pod's anti-affinity: even if labelSelector matches, we still check if topologyKey matches",
		},
		{
			pod: st.MakePod().Label("foo", "").Label("bar", "").Obj(),
			pods: []*v1.Pod{
				st.MakePod().Node("nodeA").Namespace(defaultNamespace).PodAntiAffinityExists("foo", "zone", st.PodAntiAffinityWithRequiredReq).Obj(),
				st.MakePod().Node("nodeA").Namespace(defaultNamespace).PodAntiAffinityExists("bar", "region", st.PodAntiAffinityWithRequiredReq).Obj(),
			},
			nodes: []*v1.Node{
				makeNodeWithLabels("nodeA", map[string]string{"region": "r1", "zone": "z1", "hostname": "nodeA"}),
				makeNodeWithLabels("nodeB", map[string]string{"region": "r1", "zone": "z2", "hostname": "nodeB"}),
			},
			wantFilterStatuses: []*fwk.Status{
				fwk.NewStatus(
					fwk.Unschedulable,
					ErrReasonExistingAntiAffinityRulesNotMatch,
				),
				fwk.NewStatus(
					fwk.Unschedulable,
					ErrReasonExistingAntiAffinityRulesNotMatch,
				),
			},
			name: "Test existing pod's anti-affinity: incoming pod wouldn't considered as a fit as it violates each existingPod's terms on all nodes",
		},
		{
			pod: st.MakePod().Namespace(defaultNamespace).PodAntiAffinityExists("foo", "zone", st.PodAntiAffinityWithRequiredReq).
				PodAntiAffinityExists("bar", "region", st.PodAntiAffinityWithRequiredReq).Obj(),
			pods: []*v1.Pod{
				makeScheduledPodWithLabels(defaultNamespace, "nodeA", map[string]string{"foo": ""}),
				makeScheduledPodWithLabels(defaultNamespace, "nodeB", map[string]string{"bar": ""}),
			},
			nodes: []*v1.Node{
				makeNodeWithLabels("nodeA", map[string]string{"region": "r1", "zone": "z1", "hostname": "nodeA"}),
				makeNodeWithLabels("nodeB", map[string]string{"region": "r1", "zone": "z2", "hostname": "nodeB"}),
			},
			wantFilterStatuses: []*fwk.Status{
				fwk.NewStatus(
					fwk.Unschedulable,
					ErrReasonAntiAffinityRulesNotMatch,
				),
				fwk.NewStatus(
					fwk.Unschedulable,
					ErrReasonAntiAffinityRulesNotMatch,
				),
			},
			name: "Test incoming pod's anti-affinity: incoming pod wouldn't considered as a fit as it at least violates one anti-affinity rule of existingPod",
		},
		{
			pod: st.MakePod().Label("foo", "").Label("bar", "").Obj(),
			pods: []*v1.Pod{
				st.MakePod().Node("nodeA").Namespace(defaultNamespace).PodAntiAffinityExists("foo", "invalid-node-label", st.PodAntiAffinityWithRequiredReq).
					PodAntiAffinityExists("bar", "zone", st.PodAntiAffinityWithRequiredReq).Obj(),
			},
			nodes: []*v1.Node{
				makeNodeWithLabels("nodeA", map[string]string{"region": "r1", "zone": "z1", "hostname": "nodeA"}),
				makeNodeWithLabels("nodeB", map[string]string{"region": "r1", "zone": "z2", "hostname": "nodeB"}),
			},
			wantFilterStatuses: []*fwk.Status{
				fwk.NewStatus(
					fwk.Unschedulable,
					ErrReasonExistingAntiAffinityRulesNotMatch,
				),
				nil,
			},
			name: "Test existing pod's anti-affinity: only when labelSelector and topologyKey both match, it's counted as a single term match - case when one term has invalid topologyKey",
		},
		{
			pod: st.MakePod().Namespace(defaultNamespace).PodAntiAffinityExists("foo", "invalid-node-label", st.PodAntiAffinityWithRequiredReq).
				PodAntiAffinityExists("bar", "zone", st.PodAntiAffinityWithRequiredReq).Obj(),
			pods: []*v1.Pod{
				makeScheduledPodWithLabels(defaultNamespace, "nodeA", map[string]string{"foo": "", "bar": ""}),
			},
			nodes: []*v1.Node{
				makeNodeWithLabels("nodeA", map[string]string{"region": "r1", "zone": "z1", "hostname": "nodeA"}),
				makeNodeWithLabels("nodeB", map[string]string{"region": "r1", "zone": "z2", "hostname": "nodeB"}),
			},
			wantFilterStatuses: []*fwk.Status{
				fwk.NewStatus(
					fwk.Unschedulable,
					ErrReasonAntiAffinityRulesNotMatch,
				),
				nil,
			},
			name: "Test incoming pod's anti-affinity: only when labelSelector and topologyKey both match, it's counted as a single term match - case when one term has invalid topologyKey",
		},
		{
			pod: st.MakePod().Label("foo", "").Label("bar", "").Obj(),
			pods: []*v1.Pod{
				st.MakePod().Namespace(defaultNamespace).Node("nodeA").PodAntiAffinityExists("foo", "region", st.PodAntiAffinityWithRequiredReq).
					PodAntiAffinityExists("bar", "zone", st.PodAntiAffinityWithRequiredReq).Obj(),
			},
			nodes: []*v1.Node{
				makeNodeWithLabels("nodeA", map[string]string{"region": "r1", "zone": "z1", "hostname": "nodeA"}),
				makeNodeWithLabels("nodeB", map[string]string{"region": "r1", "zone": "z2", "hostname": "nodeB"}),
			},
			wantFilterStatuses: []*fwk.Status{
				fwk.NewStatus(
					fwk.Unschedulable,
					ErrReasonExistingAntiAffinityRulesNotMatch,
				),
				fwk.NewStatus(
					fwk.Unschedulable,
					ErrReasonExistingAntiAffinityRulesNotMatch,
				),
			},
			name: "Test existing pod's anti-affinity: only when labelSelector and topologyKey both match, it's counted as a single term match - case when all terms have valid topologyKey",
		},
		{
			pod: st.MakePod().Namespace(defaultNamespace).PodAntiAffinityExists("foo", "region", st.PodAntiAffinityWithRequiredReq).
				PodAntiAffinityExists("bar", "zone", st.PodAntiAffinityWithRequiredReq).Obj(),
			pods: []*v1.Pod{
				makeScheduledPodWithLabels(defaultNamespace, "nodeA", map[string]string{"foo": "", "bar": ""}),
			},
			nodes: []*v1.Node{
				makeNodeWithLabels("nodeA", map[string]string{"region": "r1", "zone": "z1", "hostname": "nodeA"}),
				makeNodeWithLabels("nodeB", map[string]string{"region": "r1", "zone": "z2", "hostname": "nodeB"}),
			},
			wantFilterStatuses: []*fwk.Status{
				fwk.NewStatus(
					fwk.Unschedulable,
					ErrReasonAntiAffinityRulesNotMatch,
				),
				fwk.NewStatus(
					fwk.Unschedulable,
					ErrReasonAntiAffinityRulesNotMatch,
				),
			},
			name: "Test incoming pod's anti-affinity: only when labelSelector and topologyKey both match, it's counted as a single term match - case when all terms have valid topologyKey",
		},
		{
			pod: st.MakePod().Label("foo", "").Label("bar", "").Obj(),
			pods: []*v1.Pod{
				st.MakePod().Node("nodeA").Namespace(defaultNamespace).PodAntiAffinityExists("foo", "zone", st.PodAntiAffinityWithRequiredReq).
					PodAntiAffinityExists("labelA", "zone", st.PodAntiAffinityWithRequiredReq).Obj(),
				st.MakePod().Node("nodeB").Namespace(defaultNamespace).PodAntiAffinityExists("bar", "zone", st.PodAntiAffinityWithRequiredReq).
					PodAntiAffinityExists("labelB", "zone", st.PodAntiAffinityWithRequiredReq).Obj(),
			},
			nodes: []*v1.Node{
				makeNodeWithLabels("nodeA", map[string]string{"region": "r1", "zone": "z1", "hostname": "nodeA"}),
				makeNodeWithLabels("nodeB", map[string]string{"region": "r1", "zone": "z2", "hostname": "nodeB"}),
				makeNodeWithLabels("nodeC", map[string]string{"region": "r1", "zone": "z3", "hostname": "nodeC"}),
			},
			wantFilterStatuses: []*fwk.Status{
				fwk.NewStatus(
					fwk.Unschedulable,
					ErrReasonExistingAntiAffinityRulesNotMatch,
				),
				fwk.NewStatus(
					fwk.Unschedulable,
					ErrReasonExistingAntiAffinityRulesNotMatch,
				),
				nil,
			},
			name: "Test existing pod's anti-affinity: existingPod on nodeA and nodeB has at least one anti-affinity term matches incoming pod, so incoming pod can only be scheduled to nodeC",
		},
		{
			pod: st.MakePod().Namespace(defaultNamespace).PodAffinityExists("foo", "region", st.PodAffinityWithRequiredReq).
				PodAffinityExists("bar", "zone", st.PodAffinityWithRequiredReq).Obj(),
			pods: []*v1.Pod{
				makeScheduledPodWithLabels(defaultNamespace, "nodeA", map[string]string{"foo": "", "bar": ""}),
			},
			nodes: []*v1.Node{
				makeNodeWithLabels("nodeA", map[string]string{"region": "r1", "zone": "z1", "hostname": "nodeA"}),
				makeNodeWithLabels("nodeB", map[string]string{"region": "r1", "zone": "z1", "hostname": "nodeB"}),
			},
			wantFilterStatuses: []*fwk.Status{nil, nil},
			name:               "Test incoming pod's affinity: firstly check if all affinityTerms match, and then check if all topologyKeys match",
		},
		{
			pod: st.MakePod().Namespace(defaultNamespace).PodAffinityExists("foo", "region", st.PodAffinityWithRequiredReq).
				PodAffinityExists("bar", "zone", st.PodAffinityWithRequiredReq).Obj(),
			pods: []*v1.Pod{
				makeScheduledPodWithLabels(defaultNamespace, "nodeA", map[string]string{"foo": ""}),
				makeScheduledPodWithLabels(defaultNamespace, "nodeB", map[string]string{"bar": ""}),
			},
			nodes: []*v1.Node{
				makeNodeWithLabels("nodeA", map[string]string{"region": "r1", "zone": "z1", "hostname": "nodeA"}),
				makeNodeWithLabels("nodeB", map[string]string{"region": "r1", "zone": "z2", "hostname": "nodeB"}),
			},
			wantFilterStatuses: []*fwk.Status{
				fwk.NewStatus(
					fwk.UnschedulableAndUnresolvable,
					ErrReasonAffinityRulesNotMatch,
				),
				fwk.NewStatus(
					fwk.UnschedulableAndUnresolvable,
					ErrReasonAffinityRulesNotMatch,
				),
			},
			name: "Test incoming pod's affinity: firstly check if all affinityTerms match, and then check if all topologyKeys match, and the match logic should be satisfied on the same pod",
		},
		{
			pod: st.MakePod().Namespace(defaultNamespace).PodAffinityExists("foo", v1.LabelHostname, st.PodAffinityWithRequiredReq).Obj(),
			pods: []*v1.Pod{
				makeScheduledPodWithLabels(defaultNamespace, "nodeA", map[string]string{"foo": ""}),
			},
			nodes: []*v1.Node{
				makeNodeWithLabels("nodeA", map[string]string{v1.LabelHostname: "nodeA"}),
				makeNodeWithLabels("nodeB", map[string]string{v1.LabelHostname: "nodeB"}),
			},
			wantFilterStatuses: []*fwk.Status{
				// Result for nodeA: Schedulable
				nil,
				// Result for nodeB: Unschedulable
				fwk.NewStatus(
					fwk.UnschedulableAndUnresolvable,
					ErrReasonAffinityRulesNotMatch,
				),
			},
			name: "Test incoming pod's host-scoped affinity (fast path)",
		},
		{
			pod: st.MakePod().Namespace(defaultNamespace).PodAntiAffinityExists("foo", v1.LabelHostname, st.PodAntiAffinityWithRequiredReq).Obj(),
			pods: []*v1.Pod{
				makeScheduledPodWithLabels(defaultNamespace, "nodeA", map[string]string{"foo": ""}),
			},
			nodes: []*v1.Node{
				makeNodeWithLabels("nodeA", map[string]string{v1.LabelHostname: "nodeA"}),
				makeNodeWithLabels("nodeB", map[string]string{v1.LabelHostname: "nodeB"}),
			},
			wantFilterStatuses: []*fwk.Status{
				// Result for nodeA: Unschedulable
				fwk.NewStatus(
					fwk.Unschedulable,
					ErrReasonAntiAffinityRulesNotMatch,
				),
				// Result for nodeB: Schedulable
				nil,
			},
			name: "Test incoming pod's host-scoped anti-affinity (fast path)",
		},
	}

	for _, interPodAffinityHostnameFastPathEnabled := range []bool{true, false} {
		for indexTest, test := range tests {
			t.Run(fmt.Sprintf("%s/InterPodAffinityHostnameFastPath=%v", test.name, interPodAffinityHostnameFastPathEnabled), func(t *testing.T) {
				featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InterPodAffinityHostnameFastPath, interPodAffinityHostnameFastPathEnabled)

				_, ctx := ktesting.NewTestContext(t)
				ctx, cancel := context.WithCancel(ctx)
				defer cancel()
				snapshot := cache.NewSnapshot(test.pods, test.nodes)
				nodeInfos, err := snapshot.NodeInfos().List()
				if err != nil {
					t.Fatal(err)
				}
				p := plugintesting.SetupPluginWithInformers(ctx, t, schedruntime.FactoryAdapter(feature.Features{EnableInterPodAffinityHostnameFastPath: interPodAffinityHostnameFastPathEnabled}, New), &config.InterPodAffinityArgs{}, snapshot,
					[]runtime.Object{
						&v1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "NS1"}},
					})
				state := framework.NewCycleState()
				_, preFilterStatus := p.(fwk.PreFilterPlugin).PreFilter(ctx, state, test.pod, nodeInfos)
				if diff := cmp.Diff(test.wantPreFilterStatus, preFilterStatus); diff != "" {
					t.Errorf("PreFilter: status does not match (-want,+got):\n%s", diff)
				}
				if preFilterStatus.IsSkip() {
					return
				}
				for indexNode, node := range test.nodes {
					nodeInfo := mustGetNodeInfo(t, snapshot, node.Name)
					gotStatus := p.(fwk.FilterPlugin).Filter(ctx, state, test.pod, nodeInfo)
					if diff := cmp.Diff(test.wantFilterStatuses[indexNode], gotStatus); diff != "" {
						t.Errorf("index: %d: Filter: status does not match (-want,+got):\n%s", indexTest, diff)
					}
				}
			})
		}
	}
}

func TestPreFilterDisabled(t *testing.T) {
	pod := &v1.Pod{}
	nodeInfo := framework.NewNodeInfo()
	node := v1.Node{}
	nodeInfo.SetNode(&node)
	_, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	p := plugintesting.SetupPluginWithInformers(ctx, t, schedruntime.FactoryAdapter(feature.Features{}, New), &config.InterPodAffinityArgs{}, cache.NewEmptySnapshot(), nil)
	cycleState := framework.NewCycleState()
	gotStatus := p.(fwk.FilterPlugin).Filter(ctx, cycleState, pod, nodeInfo)
	wantStatus := fwk.AsStatus(fwk.ErrNotFound)
	if diff := cmp.Diff(gotStatus, wantStatus); diff != "" {
		t.Errorf("Status does not match (-want,+got):\n%s", diff)
	}
}

func TestPreFilterStateAddRemovePod(t *testing.T) {
	var label1 = map[string]string{
		"region": "r1",
		"zone":   "z11",
	}
	var label2 = map[string]string{
		"region": "r1",
		"zone":   "z12",
	}
	var label3 = map[string]string{
		"region": "r2",
		"zone":   "z21",
	}
	selector1 := map[string]string{"foo": "bar"}
	antiAffinityFooBar := &v1.PodAntiAffinity{
		RequiredDuringSchedulingIgnoredDuringExecution: []v1.PodAffinityTerm{
			{
				LabelSelector: &metav1.LabelSelector{
					MatchExpressions: []metav1.LabelSelectorRequirement{
						{
							Key:      "foo",
							Operator: metav1.LabelSelectorOpIn,
							Values:   []string{"bar"},
						},
					},
				},
				TopologyKey: "region",
			},
		},
	}
	antiAffinityComplex := &v1.PodAntiAffinity{
		RequiredDuringSchedulingIgnoredDuringExecution: []v1.PodAffinityTerm{
			{
				LabelSelector: &metav1.LabelSelector{
					MatchExpressions: []metav1.LabelSelectorRequirement{
						{
							Key:      "foo",
							Operator: metav1.LabelSelectorOpIn,
							Values:   []string{"bar", "buzz"},
						},
					},
				},
				TopologyKey: "region",
			},
			{
				LabelSelector: &metav1.LabelSelector{
					MatchExpressions: []metav1.LabelSelectorRequirement{
						{
							Key:      "service",
							Operator: metav1.LabelSelectorOpNotIn,
							Values:   []string{"bar", "security", "test"},
						},
					},
				},
				TopologyKey: "zone",
			},
		},
	}
	affinityComplex := &v1.PodAffinity{
		RequiredDuringSchedulingIgnoredDuringExecution: []v1.PodAffinityTerm{
			{
				LabelSelector: &metav1.LabelSelector{
					MatchExpressions: []metav1.LabelSelectorRequirement{
						{
							Key:      "foo",
							Operator: metav1.LabelSelectorOpIn,
							Values:   []string{"bar", "buzz"},
						},
					},
				},
				TopologyKey: "region",
			},
			{
				LabelSelector: &metav1.LabelSelector{
					MatchExpressions: []metav1.LabelSelectorRequirement{
						{
							Key:      "service",
							Operator: metav1.LabelSelectorOpNotIn,
							Values:   []string{"bar", "security", "test"},
						},
					},
				},
				TopologyKey: "zone",
			},
		},
	}

	tests := []struct {
		name                 string
		pendingPod           *v1.Pod
		addedPod             *v1.Pod
		existingPods         []*v1.Pod
		nodes                []*v1.Node
		expectedAntiAffinity topologyToMatchedTermCount
		expectedAffinity     topologyToMatchedTermCount
	}{
		{
			name: "preFilterState anti-affinity terms are updated correctly after adding and removing a pod",
			pendingPod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{Name: "pending", Labels: selector1},
				Spec: v1.PodSpec{
					Affinity: &v1.Affinity{
						PodAntiAffinity: antiAffinityFooBar,
					},
				},
			},
			existingPods: []*v1.Pod{
				makeScheduledPodWithLabels(defaultNamespace, "nodeA", selector1),
				{ObjectMeta: metav1.ObjectMeta{Name: "p2"},
					Spec: v1.PodSpec{
						NodeName: "nodeC",
						Affinity: &v1.Affinity{
							PodAntiAffinity: antiAffinityFooBar,
						},
					},
				},
			},
			addedPod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{Name: "addedPod", Labels: selector1},
				Spec: v1.PodSpec{
					NodeName: "nodeB",
					Affinity: &v1.Affinity{
						PodAntiAffinity: antiAffinityFooBar,
					},
				},
			},
			nodes: []*v1.Node{
				makeNodeWithLabels("nodeA", label1),
				makeNodeWithLabels("nodeB", label2),
				makeNodeWithLabels("nodeC", label3),
			},
			expectedAntiAffinity: topologyToMatchedTermCount{
				{key: "region", value: "r1"}: 2,
			},
			expectedAffinity: topologyToMatchedTermCount{},
		},
		{
			name: "preFilterState anti-affinity terms are updated correctly after adding and removing a pod",
			pendingPod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{Name: "pending", Labels: selector1},
				Spec: v1.PodSpec{
					Affinity: &v1.Affinity{
						PodAntiAffinity: antiAffinityComplex,
					},
				},
			},
			existingPods: []*v1.Pod{
				makeScheduledPodWithLabels(defaultNamespace, "nodeA", selector1),
				{ObjectMeta: metav1.ObjectMeta{Name: "p2"},
					Spec: v1.PodSpec{
						NodeName: "nodeC",
						Affinity: &v1.Affinity{
							PodAntiAffinity: antiAffinityFooBar,
						},
					},
				},
			},
			addedPod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{Name: "addedPod", Labels: selector1},
				Spec: v1.PodSpec{
					NodeName: "nodeA",
					Affinity: &v1.Affinity{
						PodAntiAffinity: antiAffinityComplex,
					},
				},
			},
			nodes: []*v1.Node{
				makeNodeWithLabels("nodeA", label1),
				makeNodeWithLabels("nodeB", label2),
				makeNodeWithLabels("nodeC", label3),
			},
			expectedAntiAffinity: topologyToMatchedTermCount{
				{key: "region", value: "r1"}: 2,
				{key: "zone", value: "z11"}:  2,
				{key: "zone", value: "z21"}:  1,
			},
			expectedAffinity: topologyToMatchedTermCount{},
		},
		{
			name: "preFilterState matching pod affinity and anti-affinity are updated correctly after adding and removing a pod",
			pendingPod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{Name: "pending", Labels: selector1},
				Spec: v1.PodSpec{
					Affinity: &v1.Affinity{
						PodAffinity: affinityComplex,
					},
				},
			},
			existingPods: []*v1.Pod{
				makeScheduledPodWithLabels(defaultNamespace, "nodeA", selector1),
				{ObjectMeta: metav1.ObjectMeta{Name: "p2"},
					Spec: v1.PodSpec{
						NodeName: "nodeC",
						Affinity: &v1.Affinity{
							PodAntiAffinity: antiAffinityFooBar,
							PodAffinity:     affinityComplex,
						},
					},
				},
			},
			addedPod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{Name: "addedPod", Labels: selector1},
				Spec: v1.PodSpec{
					NodeName: "nodeA",
					Affinity: &v1.Affinity{
						PodAntiAffinity: antiAffinityComplex,
					},
				},
			},
			nodes: []*v1.Node{
				makeNodeWithLabels("nodeA", label1),
				makeNodeWithLabels("nodeB", label2),
				makeNodeWithLabels("nodeC", label3),
			},
			expectedAntiAffinity: topologyToMatchedTermCount{},
			expectedAffinity: topologyToMatchedTermCount{
				{key: "region", value: "r1"}: 2,
				{key: "zone", value: "z11"}:  2,
			},
		},
		{
			name: "preFilterState anti-affinity terms with both hostname and non-hostname are updated correctly after adding and removing a pod",
			pendingPod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{Name: "pending", Labels: selector1},
				Spec: v1.PodSpec{
					Affinity: &v1.Affinity{
						PodAntiAffinity: antiAffinityFooBar,
					},
				},
			},
			existingPods: []*v1.Pod{makeScheduledPodWithLabels(defaultNamespace, "nodeA", selector1)},
			addedPod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{Name: "addedPod", Labels: selector1},
				Spec: v1.PodSpec{
					NodeName: "nodeA",
					Affinity: &v1.Affinity{
						PodAntiAffinity: &v1.PodAntiAffinity{
							RequiredDuringSchedulingIgnoredDuringExecution: []v1.PodAffinityTerm{
								{
									LabelSelector: &metav1.LabelSelector{
										MatchExpressions: []metav1.LabelSelectorRequirement{
											{
												Key:      "foo",
												Operator: metav1.LabelSelectorOpIn,
												Values:   []string{"bar"},
											},
										},
									},
									TopologyKey: "region",
								},
								{
									LabelSelector: &metav1.LabelSelector{
										MatchExpressions: []metav1.LabelSelectorRequirement{
											{
												Key:      "foo",
												Operator: metav1.LabelSelectorOpIn,
												Values:   []string{"bar"},
											},
										},
									},
									TopologyKey: v1.LabelHostname,
								},
							},
						},
					},
				},
			},
			nodes: []*v1.Node{
				makeNodeWithLabels("nodeA", map[string]string{"region": "r1", "zone": "z11", v1.LabelHostname: "nodeA"}),
				makeNodeWithLabels("nodeB", map[string]string{"region": "r1", "zone": "z12", v1.LabelHostname: "nodeB"}),
			},
			expectedAntiAffinity: topologyToMatchedTermCount{
				{key: "region", value: "r1"}: 2,
			},
			expectedAffinity: topologyToMatchedTermCount{},
		},
	}

	for _, interPodAffinityHostnameFastPathEnabled := range []bool{true, false} {
		for _, test := range tests {
			t.Run(fmt.Sprintf("%s/InterPodAffinityHostnameFastPath=%v", test.name, interPodAffinityHostnameFastPathEnabled), func(t *testing.T) {
				featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InterPodAffinityHostnameFastPath, interPodAffinityHostnameFastPathEnabled)

				// getMeta creates predicate meta data given the list of pods.
				getState := func(pods []*v1.Pod) (*InterPodAffinity, fwk.CycleState, *preFilterState, *cache.Snapshot) {
					snapshot := cache.NewSnapshot(pods, test.nodes)
					_, ctx := ktesting.NewTestContext(t)
					ctx, cancel := context.WithCancel(ctx)
					defer cancel()
					nodeInfos, err := snapshot.NodeInfos().List()
					if err != nil {
						t.Fatal(err)
					}
					p := plugintesting.SetupPluginWithInformers(ctx, t, schedruntime.FactoryAdapter(feature.Features{EnableInterPodAffinityHostnameFastPath: interPodAffinityHostnameFastPathEnabled}, New), &config.InterPodAffinityArgs{}, snapshot, nil)
					cycleState := framework.NewCycleState()
					_, preFilterStatus := p.(fwk.PreFilterPlugin).PreFilter(ctx, cycleState, test.pendingPod, nodeInfos)
					if !preFilterStatus.IsSuccess() {
						t.Errorf("prefilter failed with status: %v", preFilterStatus)
					}

					state, err := getPreFilterState(cycleState)
					if err != nil {
						t.Errorf("failed to get preFilterState from cycleState: %v", err)
					}

					return p.(*InterPodAffinity), cycleState, state, snapshot
				}

				_, ctx := ktesting.NewTestContext(t)
				// allPodsState is the state produced when all pods, including test.addedPod are given to prefilter.
				_, _, allPodsState, _ := getState(append(test.existingPods, test.addedPod))

				// state is produced for test.existingPods (without test.addedPod).
				ipa, cycleState, state, snapshot := getState(test.existingPods)
				// clone the state so that we can compare it later when performing Remove.
				originalState := state.Clone()

				// Add test.addedPod to state1 and verify it is equal to allPodsState.
				nodeInfo := mustGetNodeInfo(t, snapshot, test.addedPod.Spec.NodeName)
				if err := ipa.AddPod(ctx, cycleState, test.pendingPod, mustNewPodInfo(t, test.addedPod), nodeInfo); err != nil {
					t.Errorf("error adding pod to meta: %v", err)
				}

				newState, err := getPreFilterState(cycleState)
				if err != nil {
					t.Errorf("failed to get preFilterState from cycleState: %v", err)
				}

				if diff := cmp.Diff(test.expectedAntiAffinity, newState.clusterWideAntiAffinityCounts); diff != "" {
					t.Errorf("State is not equal (-want,+got):\n%s", diff)
				}

				if diff := cmp.Diff(test.expectedAffinity, newState.clusterWideAffinityCounts); diff != "" {
					t.Errorf("State is not equal (-want,+got):\n%s", diff)
				}

				if diff := cmp.Diff(allPodsState, state, preFilterStateCmpOpts...); diff != "" {
					t.Errorf("State is not equal (-want,+got):\n%s", diff)
				}

				// Remove the added pod pod and make sure it is equal to the original state.
				if err := ipa.RemovePod(ctx, cycleState, test.pendingPod, mustNewPodInfo(t, test.addedPod), nodeInfo); err != nil {
					t.Errorf("error removing pod from meta: %v", err)
				}
				if diff := cmp.Diff(originalState, state, preFilterStateCmpOpts...); diff != "" {
					t.Errorf("State is not equal (-want,+got):\n%s", diff)
				}

				// Test pure RemovePod: start with allPodsState, remove addedPod, and verify it equals originalState.
				ipa2, cycleState2, state2, snapshot2 := getState(append(test.existingPods, test.addedPod))
				nodeInfo2 := mustGetNodeInfo(t, snapshot2, test.addedPod.Spec.NodeName)
				if err := ipa2.RemovePod(ctx, cycleState2, test.pendingPod, mustNewPodInfo(t, test.addedPod), nodeInfo2); err != nil {
					t.Errorf("error removing pod from meta: %v", err)
				}
				if diff := cmp.Diff(originalState, state2, preFilterStateCmpOpts...); diff != "" {
					t.Errorf("State after pure RemovePod is not equal to originalState (-want,+got):\n%s", diff)
				}
			})
		}
	}
}

func TestPreFilterStateClone(t *testing.T) {
	source := &preFilterState{
		existingClusterWideAntiAffinityCounts: topologyToMatchedTermCount{
			{key: "name", value: "node1"}: 1,
			{key: "name", value: "node2"}: 1,
		},
		clusterWideAffinityCounts: topologyToMatchedTermCount{
			{key: "name", value: "nodeA"}: 1,
			{key: "name", value: "nodeC"}: 2,
		},
		clusterWideAntiAffinityCounts: topologyToMatchedTermCount{
			{key: "name", value: "nodeN"}: 3,
			{key: "name", value: "nodeM"}: 1,
		},
	}

	clone := source.Clone()
	if clone == source {
		t.Errorf("Clone returned the exact same object!")
	}
	if diff := cmp.Diff(source, clone, preFilterStateCmpOpts...); diff != "" {
		t.Errorf("Copy is not equal to source! (-want,+got):\n%s", diff)
	}
}

// TestGetTPMapMatchingIncomingAffinityAntiAffinity tests against method getTPMapMatchingIncomingAffinityAntiAffinity
// on Anti Affinity cases
func TestGetTPMapMatchingIncomingAffinityAntiAffinity(t *testing.T) {
	newPod := func(labels ...string) *v1.Pod {
		pod := st.MakePod().Name("normal").Node("nodeA")
		for _, l := range labels {
			pod.Label(l, "")
		}
		return pod.Obj()
	}
	normalPodA := newPod("aaa")
	normalPodB := newPod("bbb")
	normalPodAB := newPod("aaa", "bbb")
	nodeA := makeNodeWithLabels("nodeA", map[string]string{v1.LabelHostname: "nodeA"})

	tests := []struct {
		name                    string
		existingPods            []*v1.Pod
		nodes                   []*v1.Node
		pod                     *v1.Pod
		wantAffinityPodsMap     topologyToMatchedTermCount
		wantAntiAffinityPodsMap topologyToMatchedTermCount
	}{
		{
			name:                    "nil test",
			nodes:                   []*v1.Node{nodeA},
			pod:                     st.MakePod().Name("aaa-normal").Obj(),
			wantAffinityPodsMap:     make(topologyToMatchedTermCount),
			wantAntiAffinityPodsMap: make(topologyToMatchedTermCount),
		},
		{
			name:                    "incoming pod without affinity/anti-affinity causes a no-op",
			existingPods:            []*v1.Pod{normalPodA},
			nodes:                   []*v1.Node{nodeA},
			pod:                     st.MakePod().Name("aaa-normal").Obj(),
			wantAffinityPodsMap:     make(topologyToMatchedTermCount),
			wantAntiAffinityPodsMap: make(topologyToMatchedTermCount),
		},
		{
			name:         "no pod has label that violates incoming pod's affinity and anti-affinity",
			existingPods: []*v1.Pod{normalPodB},
			nodes:        []*v1.Node{nodeA},
			pod: st.MakePod().Name("aaa-anti").PodAffinityExists("aaa", v1.LabelHostname, st.PodAffinityWithRequiredReq).
				PodAntiAffinityExists("aaa", v1.LabelHostname, st.PodAntiAffinityWithRequiredReq).Obj(),
			wantAffinityPodsMap:     make(topologyToMatchedTermCount),
			wantAntiAffinityPodsMap: make(topologyToMatchedTermCount),
		},
		{
			name:         "existing pod matches incoming pod's affinity and anti-affinity - single term case",
			existingPods: []*v1.Pod{normalPodA},
			nodes:        []*v1.Node{nodeA},
			pod: st.MakePod().Name("affi-antiaffi").PodAffinityExists("aaa", v1.LabelHostname, st.PodAffinityWithRequiredReq).
				PodAntiAffinityExists("aaa", v1.LabelHostname, st.PodAntiAffinityWithRequiredReq).Obj(),
			wantAffinityPodsMap: topologyToMatchedTermCount{
				{key: v1.LabelHostname, value: "nodeA"}: 1,
			},
			wantAntiAffinityPodsMap: topologyToMatchedTermCount{
				{key: v1.LabelHostname, value: "nodeA"}: 1,
			},
		},
		{
			name:         "existing pod matches incoming pod's affinity and anti-affinity - multiple terms case",
			existingPods: []*v1.Pod{normalPodAB},
			nodes:        []*v1.Node{nodeA},
			pod: st.MakePod().Name("affi-antiaffi").PodAffinityExists("aaa", v1.LabelHostname, st.PodAffinityWithRequiredReq).
				PodAffinityExists("bbb", v1.LabelHostname, st.PodAffinityWithRequiredReq).PodAntiAffinityExists("aaa", v1.LabelHostname, st.PodAntiAffinityWithRequiredReq).Obj(),
			wantAffinityPodsMap: topologyToMatchedTermCount{
				{key: v1.LabelHostname, value: "nodeA"}: 2, // 2 one for each term.
			},
			wantAntiAffinityPodsMap: topologyToMatchedTermCount{
				{key: v1.LabelHostname, value: "nodeA"}: 1,
			},
		},
		{
			name:         "existing pod not match incoming pod's affinity but matches anti-affinity",
			existingPods: []*v1.Pod{normalPodA},
			nodes:        []*v1.Node{nodeA},
			pod: st.MakePod().Name("affi-antiaffi").PodAffinityExists("aaa", v1.LabelHostname, st.PodAffinityWithRequiredReq).
				PodAffinityExists("bbb", v1.LabelHostname, st.PodAffinityWithRequiredReq).
				PodAntiAffinityExists("aaa", v1.LabelHostname, st.PodAntiAffinityWithRequiredReq).
				PodAntiAffinityExists("bbb", v1.LabelHostname, st.PodAntiAffinityWithRequiredReq).Obj(),
			wantAffinityPodsMap: make(topologyToMatchedTermCount),
			wantAntiAffinityPodsMap: topologyToMatchedTermCount{
				{key: v1.LabelHostname, value: "nodeA"}: 1,
			},
		},
		{
			name:         "incoming pod's anti-affinity has more than one term - existing pod violates partial term - case 1",
			existingPods: []*v1.Pod{normalPodAB},
			nodes:        []*v1.Node{nodeA},
			pod: st.MakePod().Name("anaffi-antiaffiti").PodAffinityExists("aaa", v1.LabelHostname, st.PodAffinityWithRequiredReq).
				PodAffinityExists("ccc", v1.LabelHostname, st.PodAffinityWithRequiredReq).
				PodAntiAffinityExists("aaa", v1.LabelHostname, st.PodAntiAffinityWithRequiredReq).
				PodAntiAffinityExists("ccc", v1.LabelHostname, st.PodAntiAffinityWithRequiredReq).Obj(),
			wantAffinityPodsMap: make(topologyToMatchedTermCount),
			wantAntiAffinityPodsMap: topologyToMatchedTermCount{
				{key: v1.LabelHostname, value: "nodeA"}: 1,
			},
		},
		{
			name:         "incoming pod's anti-affinity has more than one term - existing pod violates partial term - case 2",
			existingPods: []*v1.Pod{normalPodB},
			nodes:        []*v1.Node{nodeA},
			pod: st.MakePod().Name("affi-antiaffi").PodAffinityExists("aaa", v1.LabelHostname, st.PodAffinityWithRequiredReq).
				PodAffinityExists("bbb", v1.LabelHostname, st.PodAffinityWithRequiredReq).
				PodAntiAffinityExists("aaa", v1.LabelHostname, st.PodAntiAffinityWithRequiredReq).
				PodAntiAffinityExists("bbb", v1.LabelHostname, st.PodAntiAffinityWithRequiredReq).Obj(),
			wantAffinityPodsMap: make(topologyToMatchedTermCount),
			wantAntiAffinityPodsMap: topologyToMatchedTermCount{
				{key: v1.LabelHostname, value: "nodeA"}: 1,
			},
		},
	}
	for _, interPodAffinityHostnameFastPathEnabled := range []bool{true, false} {
		for _, tt := range tests {
			t.Run(fmt.Sprintf("%s/InterPodAffinityHostnameFastPath=%v", tt.name, interPodAffinityHostnameFastPathEnabled), func(t *testing.T) {
				featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InterPodAffinityHostnameFastPath, interPodAffinityHostnameFastPathEnabled)

				snapshot := cache.NewSnapshot(tt.existingPods, tt.nodes)
				l, _ := snapshot.NodeInfos().List()
				_, ctx := ktesting.NewTestContext(t)
				ctx, cancel := context.WithCancel(ctx)
				defer cancel()
				p := plugintesting.SetupPluginWithInformers(ctx, t, schedruntime.FactoryAdapter(feature.Features{EnableInterPodAffinityHostnameFastPath: interPodAffinityHostnameFastPathEnabled}, New), &config.InterPodAffinityArgs{}, snapshot, nil)
				podInfo := mustNewPodInfo(t, tt.pod)
				gotAffinityPodsMap, gotAntiAffinityPodsMap := p.(*InterPodAffinity).getIncomingAffinityAntiAffinityCounts(ctx, podInfo.GetRequiredAffinityTerms(), podInfo.GetRequiredAntiAffinityTerms(), l)
				if diff := cmp.Diff(tt.wantAffinityPodsMap, gotAffinityPodsMap); diff != "" {
					t.Errorf("Unexpected getTPMapMatchingIncomingAffinityAntiAffinity() (-want,+got):\n%s", diff)
				}
				if diff := cmp.Diff(tt.wantAntiAffinityPodsMap, gotAntiAffinityPodsMap); diff != "" {
					t.Errorf("Unexpected getTPMapMatchingIncomingAffinityAntiAffinity() (-want,+got):\n%s", diff)
				}
			})
		}
	}
}

func mustGetNodeInfo(t *testing.T, snapshot *cache.Snapshot, name string) fwk.NodeInfo {
	t.Helper()
	nodeInfo, err := snapshot.NodeInfos().Get(name)
	if err != nil {
		t.Fatal(err)
	}
	return nodeInfo
}

func mustNewPodInfo(t *testing.T, pod *v1.Pod) *framework.PodInfo {
	podInfo, err := framework.NewPodInfo(pod)
	if err != nil {
		t.Fatal(err)
	}
	return podInfo
}

func TestRemovePodHostScopedAffinityCount(t *testing.T) {
	for _, interPodAffinityHostnameFastPathEnabled := range []bool{true, false} {
		t.Run(fmt.Sprintf("InterPodAffinityHostnameFastPath=%v", interPodAffinityHostnameFastPathEnabled), func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InterPodAffinityHostnameFastPath, interPodAffinityHostnameFastPathEnabled)

			// Pending pod has self-affinity on hostname
			pendingPod := st.MakePod().Name("pending").Labels(map[string]string{"foo": "bar"}).
				PodAffinityIn("foo", v1.LabelHostname, []string{"bar"}, st.PodAffinityWithRequiredReq).Obj()

			// Existing pod on nodeA that satisfies the affinity
			existingPod := makeScheduledPodWithLabels(defaultNamespace, "nodeA", map[string]string{"foo": "bar"})

			nodes := []*v1.Node{
				makeNodeWithLabels("nodeA", map[string]string{v1.LabelHostname: "nodeA"}),
				makeNodeWithLabels("nodeB", map[string]string{v1.LabelHostname: "nodeB"}),
			}

			snapshot := cache.NewSnapshot([]*v1.Pod{existingPod}, nodes)
			_, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			nodeInfos, err := snapshot.NodeInfos().List()
			if err != nil {
				t.Fatal(err)
			}

			p := plugintesting.SetupPluginWithInformers(ctx, t, schedruntime.FactoryAdapter(feature.Features{EnableInterPodAffinityHostnameFastPath: interPodAffinityHostnameFastPathEnabled}, New), &config.InterPodAffinityArgs{}, snapshot, nil)
			cycleState := framework.NewCycleState()

			// 1. PreFilter
			_, preFilterStatus := p.(fwk.PreFilterPlugin).PreFilter(ctx, cycleState, pendingPod, nodeInfos)
			if !preFilterStatus.IsSuccess() {
				t.Fatalf("prefilter failed with status: %v", preFilterStatus)
			}

			// NodeA should succeed initially because the existing pod is there, matching the affinity
			nodeInfoA := mustGetNodeInfo(t, snapshot, "nodeA")
			statusA := p.(fwk.FilterPlugin).Filter(ctx, cycleState, pendingPod, nodeInfoA)
			if !statusA.IsSuccess() {
				t.Errorf("expected Filter to succeed on nodeA initially, but got status: %v", statusA)
			}

			// NodeB should fail initially because the first pod must land on NodeA (where the existing pod is)
			nodeInfoB := mustGetNodeInfo(t, snapshot, "nodeB")
			status := p.(fwk.FilterPlugin).Filter(ctx, cycleState, pendingPod, nodeInfoB)
			if status.IsSuccess() {
				t.Errorf("expected Filter to fail on nodeB because existing pod satisfies affinity globally, but it succeeded")
			}

			// 2. Simulate Preemption (scaledown)
			// We remove the existing pod from nodeA
			if err := p.(fwk.PreFilterExtensions).RemovePod(ctx, cycleState, pendingPod, mustNewPodInfo(t, existingPod), nodeInfoA); err != nil {
				t.Fatalf("error removing pod: %v", err)
			}

			// 3. Filter again on NodeA and NodeB
			// Now there are NO pods matching "foo: bar" globally.
			// The pending pod should satisfy self-affinity and be allowed on both NodeA and NodeB.
			statusA = p.(fwk.FilterPlugin).Filter(ctx, cycleState, pendingPod, nodeInfoA)
			if !statusA.IsSuccess() {
				t.Errorf("expected Filter to succeed on nodeA after existing pod is removed, but got status: %v", statusA)
			}

			status = p.(fwk.FilterPlugin).Filter(ctx, cycleState, pendingPod, nodeInfoB)
			if !status.IsSuccess() {
				t.Errorf("expected Filter to succeed on nodeB after existing pod is removed, but got status: %v", status)
			}
		})
	}
}

func TestMultipleAffinityTermsRequireSingleMatchingPod(t *testing.T) {
	// 1. Setup an incoming pod with TWO required pod affinity terms: "foo=bar" and "baz=qux", using the hostname topology key (required for testing the FastPath optimization)
	podWithTwoAffinityTerms := st.MakePod().Name("pod-1").Namespace("default").
		PodAffinityIn("foo", v1.LabelHostname, []string{"bar"}, st.PodAffinityWithRequiredReq).
		PodAffinityIn("baz", v1.LabelHostname, []string{"qux"}, st.PodAffinityWithRequiredReq).Obj()

	// 2. Setup existing pods to test different combinations of label matches
	// podA only matches the first term ("foo=bar")
	podA := makeScheduledPodWithLabels("default", "node-1", map[string]string{"foo": "bar"})
	// podB only matches the second term ("baz=qux")
	podB := makeScheduledPodWithLabels("default", "node-1", map[string]string{"baz": "qux"})
	// podC matches BOTH terms simultaneously
	podC := makeScheduledPodWithLabels("default", "node-3", map[string]string{"foo": "bar", "baz": "qux"})

	// 3. Create nodes to house the existing pods: node-1 (podA, podB), node-2 (empty), node-3 (podC)
	nodes := []*v1.Node{
		makeNodeWithLabels("node-1", map[string]string{v1.LabelHostname: "node-1"}),
		makeNodeWithLabels("node-2", map[string]string{v1.LabelHostname: "node-2"}),
		makeNodeWithLabels("node-3", map[string]string{v1.LabelHostname: "node-3"}),
	}

	namespaces := []runtime.Object{
		&v1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "default", Labels: map[string]string{}}},
	}

	for _, interPodAffinityHostnameFastPathEnabled := range []bool{true, false} {
		t.Run(fmt.Sprintf("InterPodAffinityHostnameFastPath=%v", interPodAffinityHostnameFastPathEnabled), func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InterPodAffinityHostnameFastPath, interPodAffinityHostnameFastPathEnabled)

			// 4. Initialize scheduler data structures and run the PreFilter phase
			_, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			snapshot := cache.NewSnapshot([]*v1.Pod{podA, podB, podC}, nodes)
			nodeInfos, err := snapshot.NodeInfos().List()
			if err != nil {
				t.Fatal(err)
			}
			p := plugintesting.SetupPluginWithInformers(ctx, t, schedruntime.FactoryAdapter(feature.Features{EnableInterPodAffinityHostnameFastPath: interPodAffinityHostnameFastPathEnabled}, New), &config.InterPodAffinityArgs{}, snapshot, namespaces)

			state := framework.NewCycleState()
			_, status := p.(fwk.PreFilterPlugin).PreFilter(ctx, state, podWithTwoAffinityTerms, nodeInfos)
			if !status.IsSuccess() && status.Code() != fwk.Skip {
				t.Fatalf("PreFilter failed: %v", status.Message())
			}

			// 5. Test node-1: SHOULD FAIL because InterPodAffinity requires a SINGLE existing pod to match ALL terms simultaneously (podA and podB only match one term each)
			nodeInfo1 := mustGetNodeInfo(t, snapshot, "node-1")
			status1 := p.(fwk.FilterPlugin).Filter(ctx, state, podWithTwoAffinityTerms, nodeInfo1)

			if status1.IsSuccess() {
				t.Errorf("Expected filtering on node-1 to FAIL (a single pod has to match all affinity terms), but got success.")
			}

			// 6. Test node-3: SHOULD SUCCEED because podC matches both terms simultaneously on this node
			nodeInfo3 := mustGetNodeInfo(t, snapshot, "node-3")
			status3 := p.(fwk.FilterPlugin).Filter(ctx, state, podWithTwoAffinityTerms, nodeInfo3)
			if !status3.IsSuccess() {
				t.Errorf("Expected filtering on node-3 to SUCCEED (podC matches both terms), but got %v", status3.Message())
			}

			// 7. Test node-2: SHOULD FAIL because the node is empty and has no pods matching the terms
			nodeInfo2 := mustGetNodeInfo(t, snapshot, "node-2")
			status2 := p.(fwk.FilterPlugin).Filter(ctx, state, podWithTwoAffinityTerms, nodeInfo2)
			if status2.IsSuccess() {
				t.Errorf("Expected filtering on node-2 to FAIL, but it SUCCEEDED")
			}

			// 8. Prepare for self-affinity test: update incoming pod itself to carry BOTH labels it requires
			podWithTwoAffinityTermsSelf := podWithTwoAffinityTerms.DeepCopy()
			podWithTwoAffinityTermsSelf.Labels = map[string]string{"foo": "bar", "baz": "qux"}

			// 9. Evaluate against a cluster snapshot WITHOUT podC to guarantee no existing pods can satisfy the terms
			snapshotSelf := cache.NewSnapshot([]*v1.Pod{podA, podB}, nodes)
			nodeInfosSelf, _ := snapshotSelf.NodeInfos().List()
			pSelf := plugintesting.SetupPluginWithInformers(ctx, t, schedruntime.FactoryAdapter(feature.Features{EnableInterPodAffinityHostnameFastPath: interPodAffinityHostnameFastPathEnabled}, New), &config.InterPodAffinityArgs{}, snapshotSelf, namespaces)

			// 10. Run self-affinity evaluation: PreFilter and Filter
			stateSelf := framework.NewCycleState()
			// PreFilter must succeed
			_, preFilterStatusSelf := pSelf.(fwk.PreFilterPlugin).PreFilter(ctx, stateSelf, podWithTwoAffinityTermsSelf, nodeInfosSelf)
			if !preFilterStatusSelf.IsSuccess() && preFilterStatusSelf.Code() != fwk.Skip {
				t.Fatalf("PreFilter failed for self-affinity: %v", preFilterStatusSelf.Message())
			}

			nodeInfo1Self := mustGetNodeInfo(t, snapshotSelf, "node-1")
			// Filter should succeed because the incoming pod satisfies its own affinity terms (self-affinity)
			filterStatusSelf := pSelf.(fwk.FilterPlugin).Filter(ctx, stateSelf, podWithTwoAffinityTermsSelf, nodeInfo1Self)
			if !filterStatusSelf.IsSuccess() {
				t.Errorf("Expected scheduling on node-1 to SUCCEED due to self-affinity, but got status: %v", filterStatusSelf)
			}
		})
	}
}

func TestFastTrackInterPodAffinity(t *testing.T) {
	for _, interPodAffinityHostnameFastPathEnabled := range []bool{true, false} {
		t.Run(fmt.Sprintf("InterPodAffinityHostnameFastPath=%v", interPodAffinityHostnameFastPathEnabled), func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InterPodAffinityHostnameFastPath, interPodAffinityHostnameFastPathEnabled)

			// Test pods have different anti-affinity rules targeting different layers of topology and namespaces
			// 1. Zone-scoped AntiAffinity: should taint entire zones if matches are found. (Testing cluster-wide anti-affinity)
			podWithZoneAntiAffinity := st.MakePod().Name("pod-1").Namespace("default").Label("app", "foo").
				PodAntiAffinityIn("app", "topology.kubernetes.io/zone", []string{"foo"}, st.PodAntiAffinityWithRequiredReq).Obj()

			// 2. Hostname-scoped AntiAffinity: should taint only specific nodes. (Testing host-scoped fast path anti-affinity)
			podWithHostAntiAffinity := st.MakePod().Name("pod-2").Namespace("default").Label("app", "bar").
				PodAntiAffinityIn("app", v1.LabelHostname, []string{"bar"}, st.PodAntiAffinityWithRequiredReq).Obj()

			// 3. Zone-scoped AntiAffinity with a complex NamespaceSelector (Testing that custom selectors remain unaffected by fast path changes)
			podWithNamespaceAntiAffinity := st.MakePod().Name("pod-3").Namespace("other").Label("app", "baz").
				PodAntiAffinityIn("app", "topology.kubernetes.io/zone", []string{"blocked"}, st.PodAntiAffinityWithRequiredReq).Obj()
			// Manually adjust the NamespaceSelector for the test since MakePod doesnt support DoesNotExist natively in a chain easily
			podWithNamespaceAntiAffinity.Spec.Affinity.PodAntiAffinity.RequiredDuringSchedulingIgnoredDuringExecution[0].NamespaceSelector = &metav1.LabelSelector{
				MatchExpressions: []metav1.LabelSelectorRequirement{
					{
						Key:      "team",
						Operator: metav1.LabelSelectorOpDoesNotExist,
					},
				},
			}

			// Background cluster pods:
			// "node-1" (zone-a) will host 'foo' and 'blocked' (in a ns with team=blue)
			podWithNoRulesFoo := makeScheduledPodWithLabels("default", "node-1", map[string]string{"app": "foo"})
			podInNsWithTeamLabel := makeScheduledPodWithLabels("blue-ns", "node-1", map[string]string{"app": "blocked", "team": "blue"})
			// "node-2" (zone-b) will host 'bar'
			podWithNoRulesBar := makeScheduledPodWithLabels("default", "node-2", map[string]string{"app": "bar"})

			nodes := []*v1.Node{
				makeNodeWithLabels("node-1", map[string]string{v1.LabelHostname: "node-1", "topology.kubernetes.io/zone": "zone-a"}),
				makeNodeWithLabels("node-2", map[string]string{v1.LabelHostname: "node-2", "topology.kubernetes.io/zone": "zone-b"}),
			}

			namespaces := []runtime.Object{
				&v1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "default", Labels: map[string]string{}}},
				&v1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "other", Labels: map[string]string{}}},
				&v1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "blue-ns", Labels: map[string]string{"team": "blue"}}},
			}

			snapshot := cache.NewSnapshot(
				[]*v1.Pod{
					podWithNoRulesFoo,
					podWithNoRulesBar,
					podInNsWithTeamLabel,
				},
				nodes,
			)
			nodeInfos, _ := snapshot.NodeInfos().List()
			_, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			p := plugintesting.SetupPluginWithInformers(ctx, t, schedruntime.FactoryAdapter(feature.Features{EnableInterPodAffinityHostnameFastPath: interPodAffinityHostnameFastPathEnabled}, New), &config.InterPodAffinityArgs{}, snapshot, namespaces)

			// 1. Zone Anti-Affinity (Cluster-Wide test):
			// podWithZoneAntiAffinity repells "app=foo" in its zone.
			state1 := framework.NewCycleState()
			_, status := p.(fwk.PreFilterPlugin).PreFilter(ctx, state1, podWithZoneAntiAffinity, nodeInfos)
			if !status.IsSuccess() && status.Code() != fwk.Skip {
				t.Fatalf("PreFilter failed: %v", status.Message())
			}

			// node-1 fails: It resides in zone-a, which contains podWithNoRulesFoo (app=foo).
			nodeInfo1 := mustGetNodeInfo(t, snapshot, "node-1")
			status1Node1 := p.(fwk.FilterPlugin).Filter(ctx, state1, podWithZoneAntiAffinity, nodeInfo1)
			if status1Node1.IsSuccess() {
				t.Errorf("Expected node-1 to be rejected (due to zone anti-affinity), but got success.")
			}

			// node-2 succeeds: It resides in zone-b, which has no pods with app=foo.
			nodeInfo2 := mustGetNodeInfo(t, snapshot, "node-2")
			status1Node2 := p.(fwk.FilterPlugin).Filter(ctx, state1, podWithZoneAntiAffinity, nodeInfo2)
			if !status1Node2.IsSuccess() {
				t.Errorf("Expected node-2 to be scheduled successfully, but got %v", status1Node2.Message())
			}

			// 2. Host Anti-Affinity (Fast Path test):
			// podWithHostAntiAffinity repells "app=bar" on its specific hostname.
			state2 := framework.NewCycleState()
			p.(fwk.PreFilterPlugin).PreFilter(ctx, state2, podWithHostAntiAffinity, nodeInfos)

			// node-1 succeeds: Only has app=foo and app=blocked, doesn't match app=bar.
			status2Node1 := p.(fwk.FilterPlugin).Filter(ctx, state2, podWithHostAntiAffinity, nodeInfo1)
			if !status2Node1.IsSuccess() {
				t.Errorf("Expected node-1 to allow host anti-affinity, got %v", status2Node1.Message())
			}

			// node-2 fails: Contains podWithNoRulesBar (app=bar) which triggers the local host-scoped anti-affinity.
			status2Node2 := p.(fwk.FilterPlugin).Filter(ctx, state2, podWithHostAntiAffinity, nodeInfo2)
			if status2Node2.IsSuccess() {
				t.Errorf("Expected node-2 to fail host anti-affinity, got success.")
			}

			// 3. Namespace Anti-Affinity (Negative matching test):
			// podWithNamespaceAntiAffinity repells "app=blocked" in ANY namespace that DOES NOT have the label "team".
			state3 := framework.NewCycleState()
			_, status = p.(fwk.PreFilterPlugin).PreFilter(ctx, state3, podWithNamespaceAntiAffinity, nodeInfos)
			if !status.IsSuccess() && status.Code() != fwk.Skip {
				t.Fatalf("PreFilter failed: %v", status.Message())
			}

			// node-1 succeeds: Even though it has podInNsWithTeamLabel (app=blocked), that pod lives in
			// the "blue-ns" namespace which DOES have a "team" label ("team=blue").
			// The anti-affinity term requires the target pod's namespace to NOT have a team label.
			status3Node1 := p.(fwk.FilterPlugin).Filter(ctx, state3, podWithNamespaceAntiAffinity, nodeInfo1)
			if !status3Node1.IsSuccess() {
				t.Errorf("Expected node-1 to allow namespace anti-affinity (since blue-ns isn't matched), got %v", status3Node1.Message())
			}
		})
	}
}

// TestExistingPodsAntiAffinityTopologyCounts exercises both iteration strategies
// through Filter, including equal sizes, with and without the hostname fast path.
func TestExistingPodsAntiAffinityTopologyCounts(t *testing.T) {
	tests := []struct {
		name   string
		labels map[string]string
		counts topologyToMatchedTermCount
		want   *fwk.Status
	}{
		{
			name:   "empty counts",
			labels: map[string]string{"zone": "a"},
		},
		{
			name:   "fewer labels with conflict",
			labels: map[string]string{"zone": "a"},
			counts: topologyToMatchedTermCount{{key: "zone", value: "a"}: 2, {key: "zone", value: "b"}: 1},
			want:   fwk.NewStatus(fwk.Unschedulable, ErrReasonExistingAntiAffinityRulesNotMatch),
		},
		{
			name:   "fewer labels without conflict",
			labels: map[string]string{"zone": "a"},
			counts: topologyToMatchedTermCount{{key: "zone", value: "b"}: 1, {key: "other", value: "a"}: 1},
		},
		{
			name:   "more labels with conflict",
			labels: map[string]string{"zone": "a", "region": "r"},
			counts: topologyToMatchedTermCount{{key: "zone", value: "a"}: 1},
			want:   fwk.NewStatus(fwk.Unschedulable, ErrReasonExistingAntiAffinityRulesNotMatch),
		},
		{
			name:   "more labels with different values",
			labels: map[string]string{"zone": "a", "region": "r"},
			counts: topologyToMatchedTermCount{{key: "zone", value: "r"}: 1},
		},
		{
			name:   "more labels missing topology key with empty value",
			labels: map[string]string{"zone": "a", "region": "r"},
			counts: topologyToMatchedTermCount{{key: "missing", value: ""}: 1},
		},
		{
			name:   "equal sizes with empty label value match",
			labels: map[string]string{"zone": ""},
			counts: topologyToMatchedTermCount{{key: "zone", value: ""}: 1},
			want:   fwk.NewStatus(fwk.Unschedulable, ErrReasonExistingAntiAffinityRulesNotMatch),
		},
		{
			name:   "equal sizes with missing topology",
			labels: map[string]string{"zone": "a"},
			counts: topologyToMatchedTermCount{{key: "region", value: "a"}: 1},
		},
		{
			name:   "equal sizes zero and negative counts",
			labels: map[string]string{"zone": "a", "region": "r"},
			counts: topologyToMatchedTermCount{{key: "zone", value: "a"}: 0, {key: "region", value: "r"}: -1},
		},
		{
			name:   "more labels zero and negative counts",
			labels: map[string]string{"zone": "a", "region": "r", "rack": "1"},
			counts: topologyToMatchedTermCount{{key: "zone", value: "a"}: 0, {key: "region", value: "r"}: -1},
		},
		{
			name:   "unlabeled node with empty topology value",
			counts: topologyToMatchedTermCount{{key: "zone", value: ""}: 1},
		},
	}
	for _, fastPath := range []bool{false, true} {
		for _, tc := range tests {
			t.Run(fmt.Sprintf("%s/hostnameFastPath=%v", tc.name, fastPath), func(t *testing.T) {
				nodeInfo := framework.NewNodeInfo()
				nodeInfo.SetNode(makeNodeWithLabels("node", tc.labels))
				state := framework.NewCycleState()
				state.Write(preFilterStateKey, &preFilterState{
					existingClusterWideAntiAffinityCounts:  tc.counts,
					enableInterPodAffinityHostnameFastPath: fastPath,
				})
				pl := &InterPodAffinity{}
				got := pl.Filter(context.Background(), state, &v1.Pod{}, nodeInfo)
				if diff := cmp.Diff(tc.want, got); diff != "" {
					t.Fatalf("Filter status mismatch (-want,+got):\n%s", diff)
				}
			})
		}
	}
}

func BenchmarkSatisfyExistingPodsAntiAffinity(b *testing.B) {
	for _, tc := range []struct{ labels, counts int }{
		{10, 100},
		{30, 5},
		{15, 15},
		{1000, 5},
		{100, 1000},
		{0, 100},
		{100, 0},
	} {
		b.Run(fmt.Sprintf("Labels%d_Counts%d", tc.labels, tc.counts), func(b *testing.B) {
			nodeLabels := make(map[string]string, tc.labels)
			for i := 0; i < tc.labels; i++ {
				nodeLabels[fmt.Sprintf("node-label-%d", i)] = "value"
			}
			nodeInfo := framework.NewNodeInfo()
			nodeInfo.SetNode(makeNodeWithLabels("node", nodeLabels))
			state := &preFilterState{existingClusterWideAntiAffinityCounts: make(topologyToMatchedTermCount, tc.counts)}
			// No topology keys match: measure the full lookup path, not an
			// iteration-order-dependent early return.
			for i := 0; i < tc.counts; i++ {
				state.existingClusterWideAntiAffinityCounts[topologyPair{key: fmt.Sprintf("anti-affinity-%d", i), value: "value"}] = 1
			}
			b.ReportAllocs()
			for b.Loop() {
				if !satisfyExistingPodsAntiAffinity(state, nodeInfo) {
					b.Fatal("unexpected anti-affinity conflict")
				}
			}
		})
	}
}

func TestExistingPodsAntiAffinityTopologySizes(t *testing.T) {
	for _, fastPath := range []bool{false, true} {
		t.Run(fmt.Sprintf("hostnameFastPath=%v", fastPath), func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InterPodAffinityHostnameFastPath, fastPath)
			_, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			existing := st.MakePod().Name("existing").Namespace(defaultNamespace).Node("source").
				PodAntiAffinityIn("app", "zone", []string{"incoming"}, st.PodAntiAffinityWithRequiredReq).
				PodAntiAffinityIn("app", "rack", []string{"incoming"}, st.PodAntiAffinityWithRequiredReq).Obj()
			incoming := st.MakePod().Name("incoming").Namespace(defaultNamespace).Label("app", "incoming").Obj()
			tests := []struct {
				name   string
				labels map[string]string
				want   *fwk.Status
			}{
				{name: "fewer-conflict", labels: map[string]string{"zone": "a"}, want: fwk.NewStatus(fwk.Unschedulable, ErrReasonExistingAntiAffinityRulesNotMatch)},
				{name: "fewer-allowed", labels: map[string]string{"zone": "b"}},
				{name: "equal-conflict", labels: map[string]string{"zone": "b", "rack": "1"}, want: fwk.NewStatus(fwk.Unschedulable, ErrReasonExistingAntiAffinityRulesNotMatch)},
				{name: "equal-allowed", labels: map[string]string{"zone": "b", "rack": "2"}},
				{name: "more-conflict", labels: map[string]string{"zone": "a", "rack": "2", "region": "r"}, want: fwk.NewStatus(fwk.Unschedulable, ErrReasonExistingAntiAffinityRulesNotMatch)},
				{name: "more-allowed", labels: map[string]string{"zone": "b", "rack": "2", "region": "r"}},
			}
			nodes := []*v1.Node{makeNodeWithLabels("source", map[string]string{"zone": "a", "rack": "1"})}
			for _, tc := range tests {
				nodes = append(nodes, makeNodeWithLabels(tc.name, tc.labels))
			}
			snapshot := cache.NewSnapshot([]*v1.Pod{existing}, nodes)
			nodeInfos, err := snapshot.NodeInfos().List()
			if err != nil {
				t.Fatal(err)
			}
			pl := plugintesting.SetupPluginWithInformers(ctx, t, schedruntime.FactoryAdapter(feature.Features{EnableInterPodAffinityHostnameFastPath: fastPath}, New), &config.InterPodAffinityArgs{}, snapshot, namespaces)
			state := framework.NewCycleState()
			_, status := pl.(fwk.PreFilterPlugin).PreFilter(ctx, state, incoming, nodeInfos)
			if !status.IsSuccess() {
				t.Fatalf("PreFilter returned %v", status)
			}
			s, err := getPreFilterState(state)
			if err != nil {
				t.Fatal(err)
			}
			if len(s.existingClusterWideAntiAffinityCounts) != 2 {
				t.Fatalf("expected two cluster-wide topology counts, got %v", s.existingClusterWideAntiAffinityCounts)
			}
			for _, tc := range tests {
				t.Run(tc.name, func(t *testing.T) {
					got := pl.(fwk.FilterPlugin).Filter(ctx, state, incoming, mustGetNodeInfo(t, snapshot, tc.name))
					if diff := cmp.Diff(tc.want, got); diff != "" {
						t.Fatalf("Filter status mismatch (-want,+got):\n%s", diff)
					}
				})
			}
		})
	}
}

func TestExistingPodsAntiAffinityPreservesHostnameConflict(t *testing.T) {
	existing := st.MakePod().Name("existing").Namespace("default").Node("node").
		PodAntiAffinityIn("app", v1.LabelHostname, []string{"incoming"}, st.PodAntiAffinityWithRequiredReq).Obj()
	nodeInfo := framework.NewNodeInfo(existing)
	nodeInfo.SetNode(makeNodeWithLabels("node", map[string]string{v1.LabelHostname: "node", "rack": "r", "zone": "a"}))

	for _, countSize := range []int{1, 4} {
		for _, app := range []string{"incoming", "other"} {
			t.Run(fmt.Sprintf("counts=%d/app=%s", countSize, app), func(t *testing.T) {
				incoming := st.MakePod().Name("incoming").Namespace("default").Label("app", app).Obj()
				podInfo, err := framework.NewPodInfo(incoming)
				if err != nil {
					t.Fatal(err)
				}
				counts := make(topologyToMatchedTermCount, countSize)
				for i := 0; i < countSize; i++ {
					counts[topologyPair{key: "zone", value: fmt.Sprintf("nonmatching-%d", i)}] = 1
				}
				state := framework.NewCycleState()
				state.Write(preFilterStateKey, &preFilterState{
					podInfo:                                podInfo,
					existingClusterWideAntiAffinityCounts:  counts,
					enableInterPodAffinityHostnameFastPath: true,
				})
				var want *fwk.Status
				if app == "incoming" {
					want = fwk.NewStatus(fwk.Unschedulable, ErrReasonExistingAntiAffinityRulesNotMatch)
				}
				pl := &InterPodAffinity{}
				if diff := cmp.Diff(want, pl.Filter(context.Background(), state, incoming, nodeInfo)); diff != "" {
					t.Fatalf("Filter status mismatch (-want,+got):\n%s", diff)
				}
			})
		}
	}
}
