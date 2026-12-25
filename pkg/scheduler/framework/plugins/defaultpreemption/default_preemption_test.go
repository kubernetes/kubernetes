/*
Copyright 2020 The Kubernetes Authors.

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

package defaultpreemption

import (
	stdcmp "cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"sort"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"

	v1 "k8s.io/api/core/v1"
	policy "k8s.io/api/policy/v1"
	"k8s.io/api/scheduling/v1beta1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/apimachinery/pkg/util/strategicpatch"
	"k8s.io/apimachinery/pkg/util/wait"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/client-go/informers"
	clientsetfake "k8s.io/client-go/kubernetes/fake"
	clienttesting "k8s.io/client-go/testing"
	"k8s.io/client-go/tools/events"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	componentmetrics "k8s.io/component-base/metrics"
	"k8s.io/component-base/metrics/testutil"
	resourcehelper "k8s.io/component-helpers/resource"
	corev1helpers "k8s.io/component-helpers/scheduling/corev1"
	"k8s.io/klog/v2"
	"k8s.io/klog/v2/ktesting"
	kubeschedulerconfigv1 "k8s.io/kube-scheduler/config/v1"
	extenderv1 "k8s.io/kube-scheduler/extender/v1"
	fwk "k8s.io/kube-scheduler/framework"
	apipod "k8s.io/kubernetes/pkg/api/v1/pod"
	"k8s.io/kubernetes/pkg/features"
	"k8s.io/kubernetes/pkg/scheduler/apis/config"
	configv1 "k8s.io/kubernetes/pkg/scheduler/apis/config/v1"
	apicache "k8s.io/kubernetes/pkg/scheduler/backend/api_cache"
	apidispatcher "k8s.io/kubernetes/pkg/scheduler/backend/api_dispatcher"
	internalcache "k8s.io/kubernetes/pkg/scheduler/backend/cache"
	internalqueue "k8s.io/kubernetes/pkg/scheduler/backend/queue"
	"k8s.io/kubernetes/pkg/scheduler/framework"
	apicalls "k8s.io/kubernetes/pkg/scheduler/framework/api_calls"
	"k8s.io/kubernetes/pkg/scheduler/framework/parallelize"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/defaultbinder"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/feature"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/interpodaffinity"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/noderesources"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/podtopologyspread"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/queuesort"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/tainttoleration"
	"k8s.io/kubernetes/pkg/scheduler/framework/preemption"
	frameworkruntime "k8s.io/kubernetes/pkg/scheduler/framework/runtime"
	"k8s.io/kubernetes/pkg/scheduler/metrics"
	st "k8s.io/kubernetes/pkg/scheduler/testing"
	tf "k8s.io/kubernetes/pkg/scheduler/testing/framework"
	"k8s.io/kubernetes/pkg/scheduler/util"
)

var (
	negPriority, lowPriority, midPriority, highPriority, veryHighPriority = int32(-100), int32(0), int32(100), int32(1000), int32(10000)

	smallRes = map[v1.ResourceName]string{
		v1.ResourceCPU:    "100m",
		v1.ResourceMemory: "100",
	}
	mediumRes = map[v1.ResourceName]string{
		v1.ResourceCPU:    "200m",
		v1.ResourceMemory: "200",
	}
	largeRes = map[v1.ResourceName]string{
		v1.ResourceCPU:    "300m",
		v1.ResourceMemory: "300",
	}
	veryLargeRes = map[v1.ResourceName]string{
		v1.ResourceCPU:    "500m",
		v1.ResourceMemory: "500",
	}

	epochTime  = metav1.NewTime(time.Unix(0, 0))
	epochTime1 = metav1.NewTime(time.Unix(0, 1))
	epochTime2 = metav1.NewTime(time.Unix(0, 2))
	epochTime3 = metav1.NewTime(time.Unix(0, 3))
	epochTime4 = metav1.NewTime(time.Unix(0, 4))
	epochTime5 = metav1.NewTime(time.Unix(0, 5))
	epochTime6 = metav1.NewTime(time.Unix(0, 6))
)

func init() {
	metrics.Register()
}

func getDefaultDefaultPreemptionArgs() *config.DefaultPreemptionArgs {
	v1dpa := &kubeschedulerconfigv1.DefaultPreemptionArgs{}
	configv1.SetDefaults_DefaultPreemptionArgs(v1dpa)
	dpa := &config.DefaultPreemptionArgs{}
	configv1.Convert_v1_DefaultPreemptionArgs_To_config_DefaultPreemptionArgs(v1dpa, dpa, nil)
	return dpa
}

var nodeResourcesFitFunc = frameworkruntime.FactoryAdapter(feature.Features{}, noderesources.NewFit)
var podTopologySpreadFunc = frameworkruntime.FactoryAdapter(feature.Features{}, podtopologyspread.New)

// TestPlugin returns Error status when trying to `AddPod` or `RemovePod` on the nodes which have the {k,v} label pair defined on the nodes.
type TestPlugin struct {
	name string
}

func newTestPlugin(_ context.Context, injArgs runtime.Object, f fwk.Handle) (fwk.Plugin, error) {
	return &TestPlugin{name: "test-plugin"}, nil
}

func (pl *TestPlugin) AddPod(ctx context.Context, state fwk.CycleState, podToSchedule *v1.Pod, podInfoToAdd fwk.PodInfo, nodeInfo fwk.NodeInfo) *fwk.Status {
	if nodeInfo.Node().GetLabels()["error"] == "true" {
		return fwk.AsStatus(fmt.Errorf("failed to add pod: %v", podToSchedule.Name))
	}
	return nil
}

func (pl *TestPlugin) RemovePod(ctx context.Context, state fwk.CycleState, podToSchedule *v1.Pod, podInfoToRemove fwk.PodInfo, nodeInfo fwk.NodeInfo) *fwk.Status {
	if nodeInfo.Node().GetLabels()["error"] == "true" {
		return fwk.AsStatus(fmt.Errorf("failed to remove pod: %v", podToSchedule.Name))
	}
	return nil
}

func (pl *TestPlugin) Name() string {
	return pl.name
}

func (pl *TestPlugin) PreFilterExtensions() fwk.PreFilterExtensions {
	return pl
}

func (pl *TestPlugin) PreFilter(ctx context.Context, state fwk.CycleState, p *v1.Pod, nodes []fwk.NodeInfo) (*fwk.PreFilterResult, *fwk.Status) {
	return nil, nil
}

func (pl *TestPlugin) Filter(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeInfo fwk.NodeInfo) *fwk.Status {
	return nil
}

// SkipOnDeferredFilterPlugin is a mock plugin that does not implement RelevancePlugin,
// used to verify that irrelevant plugins are bypassed in preemption and reprieve dry-runs.
type SkipOnDeferredFilterPlugin struct{}

func newSkipOnDeferredFilterPlugin(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
	return &SkipOnDeferredFilterPlugin{}, nil
}

func (pl *SkipOnDeferredFilterPlugin) Name() string {
	return "skip-on-deferred"
}

func (pl *SkipOnDeferredFilterPlugin) PreFilter(ctx context.Context, state fwk.CycleState, p *v1.Pod, nodes []fwk.NodeInfo) (*fwk.PreFilterResult, *fwk.Status) {
	return nil, nil
}

func (pl *SkipOnDeferredFilterPlugin) PreFilterExtensions() fwk.PreFilterExtensions {
	return nil
}

// Filter always returns Unschedulable. This method should only be reached
// and executed if the plugin was not skipped (i.e. for non-deferred pods).
func (pl *SkipOnDeferredFilterPlugin) Filter(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeInfo fwk.NodeInfo) *fwk.Status {
	return fwk.NewStatus(fwk.Unschedulable, "SkipOnDeferredFilterPlugin: always fail for non-deferred pods")
}

const (
	LabelKeyIsViolatingPDB    = "test.kubernetes.io/is-violating-pdb"
	LabelValueViolatingPDB    = "violating"
	LabelValueNonViolatingPDB = "non-violating"
)

func withContainerAllocatedResources(pod *v1.Pod, allocMap map[v1.ResourceName]string) *v1.Pod {
	res := v1.ResourceList{}
	for k, v := range allocMap {
		res[k] = resource.MustParse(v)
	}
	pod.Status.ContainerStatuses = make([]v1.ContainerStatus, len(pod.Spec.Containers))
	for i, c := range pod.Spec.Containers {
		pod.Status.ContainerStatuses[i] = v1.ContainerStatus{
			Name:               c.Name,
			AllocatedResources: res.DeepCopy(),
		}
	}
	return pod
}

func withPodAllocatedResources(pod *v1.Pod, allocMap map[v1.ResourceName]string) *v1.Pod {
	res := v1.ResourceList{}
	for k, v := range allocMap {
		res[k] = resource.MustParse(v)
	}
	pod.Status.AllocatedResources = res
	pod.Status.Resources = &v1.ResourceRequirements{Requests: res.DeepCopy()}
	return pod
}

func TestPostFilter(t *testing.T) {
	onePodRes := map[v1.ResourceName]string{v1.ResourcePods: "1"}
	nodeRes := map[v1.ResourceName]string{v1.ResourceCPU: "200m", v1.ResourceMemory: "400"}
	tests := []struct {
		name                  string
		pod                   *v1.Pod
		pods                  []*v1.Pod
		pdbs                  []*policy.PodDisruptionBudget
		nodes                 []*v1.Node
		podGroups             []*v1beta1.PodGroup
		filteredNodesStatuses *framework.NodeToStatus
		features              feature.Features
		extender              fwk.Extender
		registerPlugins       []tf.RegisterPluginFunc
		wantResult            *fwk.PostFilterResult
		wantStatus            *fwk.Status
	}{
		{
			name: "pod with higher priority can be made schedulable",
			pod:  st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Priority(highPriority).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("p1").UID("p1").Namespace(v1.NamespaceDefault).Node("node1").Obj(),
			},
			nodes: []*v1.Node{
				st.MakeNode().Name("node1").Capacity(onePodRes).Obj(),
			},
			filteredNodesStatuses: framework.NewNodeToStatus(map[string]*fwk.Status{
				"node1": fwk.NewStatus(fwk.Unschedulable),
			}, fwk.NewStatus(fwk.UnschedulableAndUnresolvable)),
			wantResult: framework.NewPostFilterResultWithNominatedNode("node1"),
			wantStatus: fwk.NewStatus(fwk.Success, "preemption: found a potential placement for pod on node node1, preempting 1 victims"),
		},
		{
			name: "pod with tied priority is still unschedulable",
			pod:  st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("p1").UID("p1").Namespace(v1.NamespaceDefault).Node("node1").Obj(),
			},
			nodes: []*v1.Node{
				st.MakeNode().Name("node1").Capacity(onePodRes).Obj(),
			},
			filteredNodesStatuses: framework.NewNodeToStatus(map[string]*fwk.Status{
				"node1": fwk.NewStatus(fwk.Unschedulable),
			}, fwk.NewStatus(fwk.UnschedulableAndUnresolvable)),
			wantResult: framework.NewPostFilterResultWithNominatedNode(""),
			wantStatus: fwk.NewStatus(fwk.Unschedulable, "preemption: 0/1 nodes are available: 1 No preemption victims found for incoming pod."),
		},
		{
			name: "preemption should respect filteredNodesStatuses",
			pod:  st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Priority(highPriority).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("p1").UID("p1").Namespace(v1.NamespaceDefault).Node("node1").Obj(),
			},
			nodes: []*v1.Node{
				st.MakeNode().Name("node1").Capacity(onePodRes).Obj(),
			},
			filteredNodesStatuses: framework.NewNodeToStatus(map[string]*fwk.Status{
				"node1": fwk.NewStatus(fwk.UnschedulableAndUnresolvable),
			}, fwk.NewStatus(fwk.UnschedulableAndUnresolvable)),
			wantResult: framework.NewPostFilterResultWithNominatedNode(""),
			wantStatus: fwk.NewStatus(fwk.Unschedulable, "preemption: 0/1 nodes are available: 1 Preemption is not helpful for scheduling."),
		},
		{
			name: "preemption should respect absent NodeToStatusReader entry meaning UnschedulableAndUnresolvable",
			pod:  st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Priority(highPriority).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("p1").UID("p1").Namespace(v1.NamespaceDefault).Node("node1").Obj(),
			},
			nodes: []*v1.Node{
				st.MakeNode().Name("node1").Capacity(onePodRes).Obj(),
			},
			filteredNodesStatuses: framework.NewDefaultNodeToStatus(),
			wantResult:            framework.NewPostFilterResultWithNominatedNode(""),
			wantStatus:            fwk.NewStatus(fwk.Unschedulable, "preemption: 0/1 nodes are available: 1 Preemption is not helpful for scheduling."),
		},
		{
			name: "pod can be made schedulable on one node",
			pod:  st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Priority(midPriority).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("p1").UID("p1").Namespace(v1.NamespaceDefault).Priority(highPriority).Node("node1").Obj(),
				st.MakePod().Name("p2").UID("p2").Namespace(v1.NamespaceDefault).Priority(lowPriority).Node("node2").Obj(),
			},
			nodes: []*v1.Node{
				st.MakeNode().Name("node1").Capacity(onePodRes).Obj(),
				st.MakeNode().Name("node2").Capacity(onePodRes).Obj(),
			},
			filteredNodesStatuses: framework.NewNodeToStatus(map[string]*fwk.Status{
				"node1": fwk.NewStatus(fwk.Unschedulable),
				"node2": fwk.NewStatus(fwk.Unschedulable),
			}, fwk.NewStatus(fwk.UnschedulableAndUnresolvable)),
			wantResult: framework.NewPostFilterResultWithNominatedNode("node2"),
			wantStatus: fwk.NewStatus(fwk.Success, "preemption: found a potential placement for pod on node node2, preempting 1 victims"),
		},
		{
			name: "pod can be made schedulable on minHighestPriority node",
			pod:  st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Priority(veryHighPriority).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("p1").UID("p1").Label(LabelKeyIsViolatingPDB, LabelValueNonViolatingPDB).Namespace(v1.NamespaceDefault).Priority(highPriority).Node("node1").Obj(),
				st.MakePod().Name("p2").UID("p2").Label(LabelKeyIsViolatingPDB, LabelValueViolatingPDB).Namespace(v1.NamespaceDefault).Priority(lowPriority).Node("node1").Obj(),
				st.MakePod().Name("p3").UID("p3").Label(LabelKeyIsViolatingPDB, LabelValueViolatingPDB).Namespace(v1.NamespaceDefault).Priority(midPriority).Node("node2").Obj(),
			},
			pdbs: []*policy.PodDisruptionBudget{
				st.MakePDB().Name("violating-pdb").Namespace(v1.NamespaceDefault).MatchLabel(LabelKeyIsViolatingPDB, LabelValueViolatingPDB).MinAvailable("100%").Obj(),
				st.MakePDB().Name("non-violating-pdb").Namespace(v1.NamespaceDefault).MatchLabel(LabelKeyIsViolatingPDB, LabelValueNonViolatingPDB).MinAvailable("0").DisruptionsAllowed(math.MaxInt32).Obj(),
			},
			nodes: []*v1.Node{
				st.MakeNode().Name("node1").Capacity(onePodRes).Obj(),
				st.MakeNode().Name("node2").Capacity(onePodRes).Obj(),
			},
			filteredNodesStatuses: framework.NewNodeToStatus(map[string]*fwk.Status{
				"node1": fwk.NewStatus(fwk.Unschedulable),
				"node2": fwk.NewStatus(fwk.Unschedulable),
			}, fwk.NewStatus(fwk.UnschedulableAndUnresolvable)),
			wantResult: framework.NewPostFilterResultWithNominatedNode("node2"),
			wantStatus: fwk.NewStatus(fwk.Success, "preemption: found a potential placement for pod on node node2, preempting 1 victims"),
		},
		{
			name: "preemption result filtered out by extenders",
			pod:  st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Priority(highPriority).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("p1").UID("p1").Namespace(v1.NamespaceDefault).Node("node1").Obj(),
				st.MakePod().Name("p2").UID("p2").Namespace(v1.NamespaceDefault).Node("node2").Obj(),
			},
			nodes: []*v1.Node{
				st.MakeNode().Name("node1").Capacity(onePodRes).Obj(),
				st.MakeNode().Name("node2").Capacity(onePodRes).Obj(),
			},
			filteredNodesStatuses: framework.NewNodeToStatus(map[string]*fwk.Status{
				"node1": fwk.NewStatus(fwk.Unschedulable),
				"node2": fwk.NewStatus(fwk.Unschedulable),
			}, fwk.NewStatus(fwk.UnschedulableAndUnresolvable)),
			extender: &tf.FakeExtender{
				ExtenderName: "FakeExtender1",
				Predicates:   []tf.FitPredicate{tf.Node1PredicateExtender},
			},
			wantResult: framework.NewPostFilterResultWithNominatedNode("node1"),
			wantStatus: fwk.NewStatus(fwk.Success, "preemption: found a potential placement for pod on node node1, preempting 1 victims"),
		},
		{
			name: "no candidate nodes found, no enough resource after removing low priority pods",
			pod:  st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Priority(highPriority).Req(largeRes).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("p1").UID("p1").Namespace(v1.NamespaceDefault).Node("node1").Obj(),
				st.MakePod().Name("p2").UID("p2").Namespace(v1.NamespaceDefault).Node("node2").Obj(),
			},
			nodes: []*v1.Node{
				st.MakeNode().Name("node1").Capacity(nodeRes).Obj(), // no enough CPU resource
				st.MakeNode().Name("node2").Capacity(nodeRes).Obj(), // no enough CPU resource
			},
			filteredNodesStatuses: framework.NewNodeToStatus(map[string]*fwk.Status{
				"node1": fwk.NewStatus(fwk.Unschedulable),
				"node2": fwk.NewStatus(fwk.Unschedulable),
			}, fwk.NewStatus(fwk.UnschedulableAndUnresolvable)),
			wantResult: framework.NewPostFilterResultWithNominatedNode(""),
			wantStatus: fwk.NewStatus(fwk.Unschedulable, "preemption: 0/2 nodes are available: 2 Insufficient cpu."),
		},
		{
			name: "no candidate nodes found with mixed reasons, no lower priority pod and no enough CPU resource",
			pod:  st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Priority(highPriority).Req(largeRes).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("p1").UID("p1").Namespace(v1.NamespaceDefault).Node("node1").Priority(highPriority).Obj(),
				st.MakePod().Name("p2").UID("p2").Namespace(v1.NamespaceDefault).Node("node2").Obj(),
				st.MakePod().Name("p3").UID("p3").Namespace(v1.NamespaceDefault).Node("node3").Priority(highPriority).Obj(),
			},
			nodes: []*v1.Node{
				st.MakeNode().Name("node1").Capacity(onePodRes).Obj(), // no pod will be preempted
				st.MakeNode().Name("node2").Capacity(nodeRes).Obj(),   // no enough CPU resource
				st.MakeNode().Name("node3").Capacity(onePodRes).Obj(), // no pod will be preempted
			},
			filteredNodesStatuses: framework.NewNodeToStatus(map[string]*fwk.Status{
				"node1": fwk.NewStatus(fwk.Unschedulable),
				"node2": fwk.NewStatus(fwk.Unschedulable),
				"node3": fwk.NewStatus(fwk.Unschedulable),
			}, fwk.NewStatus(fwk.UnschedulableAndUnresolvable)),
			wantResult: framework.NewPostFilterResultWithNominatedNode(""),
			wantStatus: fwk.NewStatus(fwk.Unschedulable, "preemption: 0/3 nodes are available: 1 Insufficient cpu, 2 No preemption victims found for incoming pod."),
		},
		{
			name: "no candidate nodes found with mixed reason, 2 UnschedulableAndUnresolvable nodes and 2 nodes don't have enough CPU resource",
			pod:  st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Priority(highPriority).Req(largeRes).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("p1").UID("p1").Namespace(v1.NamespaceDefault).Node("node1").Obj(),
				st.MakePod().Name("p2").UID("p2").Namespace(v1.NamespaceDefault).Node("node2").Obj(),
			},
			nodes: []*v1.Node{
				st.MakeNode().Name("node1").Capacity(nodeRes).Obj(),
				st.MakeNode().Name("node2").Capacity(nodeRes).Obj(),
				st.MakeNode().Name("node3").Capacity(nodeRes).Obj(),
				st.MakeNode().Name("node4").Capacity(nodeRes).Obj(),
			},
			filteredNodesStatuses: framework.NewNodeToStatus(map[string]*fwk.Status{
				"node1": fwk.NewStatus(fwk.Unschedulable),
				"node2": fwk.NewStatus(fwk.Unschedulable),
				"node4": fwk.NewStatus(fwk.UnschedulableAndUnresolvable),
			}, fwk.NewStatus(fwk.UnschedulableAndUnresolvable)),
			wantResult: framework.NewPostFilterResultWithNominatedNode(""),
			wantStatus: fwk.NewStatus(fwk.Unschedulable, "preemption: 0/4 nodes are available: 2 Insufficient cpu, 2 Preemption is not helpful for scheduling."),
		},
		{
			name: "only one node but failed with TestPlugin",
			pod:  st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Priority(highPriority).Req(largeRes).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("p1").UID("p1").Namespace(v1.NamespaceDefault).Node("node1").Obj(),
			},
			// label the node with key as "error" so that the TestPlugin will fail with error.
			nodes: []*v1.Node{st.MakeNode().Name("node1").Capacity(largeRes).Label("error", "true").Obj()},
			filteredNodesStatuses: framework.NewNodeToStatus(map[string]*fwk.Status{
				"node1": fwk.NewStatus(fwk.Unschedulable),
			}, fwk.NewStatus(fwk.UnschedulableAndUnresolvable)),
			wantResult: nil,
			wantStatus: fwk.AsStatus(errors.New("preemption: running RemovePod on PreFilter plugin \"test-plugin\": failed to remove pod: p")),
		},
		{
			name: "one failed with TestPlugin and the other pass",
			pod:  st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Priority(highPriority).Req(largeRes).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("p1").UID("p1").Namespace(v1.NamespaceDefault).Node("node1").Obj(),
				st.MakePod().Name("p2").UID("p2").Namespace(v1.NamespaceDefault).Node("node2").Req(mediumRes).Obj(),
			},
			// even though node1 will fail with error but node2 will still be returned as a valid nominated node.
			nodes: []*v1.Node{
				st.MakeNode().Name("node1").Capacity(largeRes).Label("error", "true").Obj(),
				st.MakeNode().Name("node2").Capacity(largeRes).Obj(),
			},
			filteredNodesStatuses: framework.NewNodeToStatus(map[string]*fwk.Status{
				"node1": fwk.NewStatus(fwk.Unschedulable),
				"node2": fwk.NewStatus(fwk.Unschedulable),
			}, fwk.NewStatus(fwk.UnschedulableAndUnresolvable)),
			wantResult: framework.NewPostFilterResultWithNominatedNode("node2"),
			wantStatus: fwk.NewStatus(fwk.Success, "preemption: found a potential placement for pod on node node2, preempting 1 victims"),
		},
		{
			name: "pod with SchedulingGroup with GenericWorkload and TAS disabled should preempt",
			pod:  st.MakePod().Name("p-with-podgroup").PodGroupName("foo").Priority(highPriority).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("p1").UID("p1").Namespace(v1.NamespaceDefault).Node("node1").Obj(),
			},
			nodes: []*v1.Node{
				st.MakeNode().Name("node1").Capacity(onePodRes).Obj(),
			},
			filteredNodesStatuses: framework.NewNodeToStatus(map[string]*fwk.Status{
				"node1": fwk.NewStatus(fwk.Unschedulable),
			}, fwk.NewStatus(fwk.UnschedulableAndUnresolvable)),
			features:   feature.Features{EnableGenericWorkload: false, EnableTopologyAwareWorkloadScheduling: false},
			wantResult: framework.NewPostFilterResultWithNominatedNode("node1"),
			wantStatus: fwk.NewStatus(fwk.Success, "preemption: found a potential placement for pod on node node1, preempting 1 victims"),
		},
		{
			name: "regular pod preemption counts non-victim deferred resize pods on the node at max(desired, allocated, actual)",
			pod: st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Priority(highPriority).Req(map[v1.ResourceName]string{
				v1.ResourceCPU:    "100m",
				v1.ResourceMemory: "100",
			}).Obj(),
			pods: []*v1.Pod{
				// After evicting p1, p (100m/100) would fit if p-nonvictim were counted at allocated (50m/50),
				// but a non-resize preemptor must reserve p-nonvictim's desired resize (150m/150).
				withContainerAllocatedResources(
					st.MakePod().Name("p-nonvictim").UID("p-nonvictim").Namespace(v1.NamespaceDefault).Priority(highPriority).Node("node1").Req(map[v1.ResourceName]string{
						v1.ResourceCPU:    "150m",
						v1.ResourceMemory: "150",
					}).Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj(),
					map[v1.ResourceName]string{v1.ResourceCPU: "50m", v1.ResourceMemory: "50"},
				),
				st.MakePod().Name("p1").UID("p1").Namespace(v1.NamespaceDefault).Priority(lowPriority).Node("node1").Req(map[v1.ResourceName]string{
					v1.ResourceCPU:    "50m",
					v1.ResourceMemory: "50",
				}).Obj(),
			},
			nodes: []*v1.Node{
				st.MakeNode().Name("node1").Capacity(map[v1.ResourceName]string{
					v1.ResourceCPU:    "200m",
					v1.ResourceMemory: "200",
				}).Obj(),
			},
			filteredNodesStatuses: framework.NewNodeToStatus(map[string]*fwk.Status{
				"node1": fwk.NewStatus(fwk.Unschedulable),
			}, fwk.NewStatus(fwk.UnschedulableAndUnresolvable)),
			features: feature.Features{
				EnableInPlacePodVerticalScalingSchedulerPreemption: true,
			},
			wantResult: framework.NewPostFilterResultWithNominatedNode(""),
			wantStatus: fwk.NewStatus(fwk.Unschedulable, "preemption: 0/1 nodes are available: 1 Insufficient cpu, 1 Insufficient memory."),
		},
		{
			name: "regular pod preemption counts candidate victim deferred resize pods at max(desired, allocated, actual) during reprieve",
			pod: st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Priority(highPriority).Req(map[v1.ResourceName]string{
				v1.ResourceCPU:    "100m",
				v1.ResourceMemory: "100",
			}).Obj(),
			pods: []*v1.Pod{
				// Counting victims at allocated (50m/50) would reprieve one alongside p (100m+50m <= 200m);
				// counting them at desired (150m/150) requires evicting both.
				withContainerAllocatedResources(
					st.MakePod().Name("p1").UID("p1").Namespace(v1.NamespaceDefault).Priority(lowPriority).Node("node1").Req(map[v1.ResourceName]string{
						v1.ResourceCPU:    "150m",
						v1.ResourceMemory: "150",
					}).Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj(),
					map[v1.ResourceName]string{v1.ResourceCPU: "50m", v1.ResourceMemory: "50"},
				),
				withContainerAllocatedResources(
					st.MakePod().Name("p2").UID("p2").Namespace(v1.NamespaceDefault).Priority(lowPriority).Node("node1").Req(map[v1.ResourceName]string{
						v1.ResourceCPU:    "150m",
						v1.ResourceMemory: "150",
					}).Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj(),
					map[v1.ResourceName]string{v1.ResourceCPU: "50m", v1.ResourceMemory: "50"},
				),
			},
			nodes: []*v1.Node{
				st.MakeNode().Name("node1").Capacity(map[v1.ResourceName]string{
					v1.ResourceCPU:    "200m",
					v1.ResourceMemory: "200",
				}).Obj(),
			},
			filteredNodesStatuses: framework.NewNodeToStatus(map[string]*fwk.Status{
				"node1": fwk.NewStatus(fwk.Unschedulable),
			}, fwk.NewStatus(fwk.UnschedulableAndUnresolvable)),
			features: feature.Features{
				EnableInPlacePodVerticalScalingSchedulerPreemption: true,
			},
			wantResult: framework.NewPostFilterResultWithNominatedNode("node1"),
			wantStatus: fwk.NewStatus(fwk.Success, "preemption: found a potential placement for pod on node node1, preempting 2 victims"),
		},
		{
			name: "deferred pod resize preemption success (mitigates double counting)",
			pod: st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Node("node1").Priority(highPriority).Req(map[v1.ResourceName]string{
				v1.ResourceCPU:    "200m",
				v1.ResourceMemory: "200",
			}).Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj(),
			pods: []*v1.Pod{
				// Resizing pod itself is running on node1 with cached resource requests
				st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Node("node1").Priority(highPriority).Req(map[v1.ResourceName]string{
					v1.ResourceCPU:    "200m",
					v1.ResourceMemory: "200",
				}).Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj(),
				// Victim pod to preempt
				st.MakePod().Name("p1").UID("p1").Namespace(v1.NamespaceDefault).Priority(lowPriority).Node("node1").Req(map[v1.ResourceName]string{
					v1.ResourceCPU:    "100m",
					v1.ResourceMemory: "100",
				}).Obj(),
			},
			nodes: []*v1.Node{
				st.MakeNode().Name("node1").Capacity(map[v1.ResourceName]string{
					v1.ResourceCPU:    "200m",
					v1.ResourceMemory: "200",
				}).Obj(),
			},
			filteredNodesStatuses: framework.NewNodeToStatus(map[string]*fwk.Status{
				"node1": fwk.NewStatus(fwk.Unschedulable),
			}, fwk.NewStatus(fwk.UnschedulableAndUnresolvable)),
			features: feature.Features{
				EnableInPlacePodVerticalScalingSchedulerPreemption: true,
			},
			wantResult: framework.NewPostFilterResultWithNominatedNode("node1"),
			wantStatus: fwk.NewStatus(fwk.Success, "preemption: found potential victims for pod resize on node node1, preempting 1 victims"),
		},
		{
			name: "deferred pod resize preemption success (bypasses skipped filter plugins)",
			pod: st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Node("node1").Priority(highPriority).Req(map[v1.ResourceName]string{
				v1.ResourceCPU:    "200m",
				v1.ResourceMemory: "200",
			}).Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Node("node1").Priority(highPriority).Req(map[v1.ResourceName]string{
					v1.ResourceCPU:    "200m",
					v1.ResourceMemory: "200",
				}).Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj(),
				st.MakePod().Name("p1").UID("p1").Namespace(v1.NamespaceDefault).Priority(lowPriority).Node("node1").Req(map[v1.ResourceName]string{
					v1.ResourceCPU:    "100m",
					v1.ResourceMemory: "100",
				}).Obj(),
			},
			nodes: []*v1.Node{
				st.MakeNode().Name("node1").Capacity(map[v1.ResourceName]string{
					v1.ResourceCPU:    "200m",
					v1.ResourceMemory: "200",
				}).Obj(),
			},
			filteredNodesStatuses: framework.NewNodeToStatus(map[string]*fwk.Status{
				"node1": fwk.NewStatus(fwk.Unschedulable),
			}, fwk.NewStatus(fwk.UnschedulableAndUnresolvable)),
			features: feature.Features{
				EnableInPlacePodVerticalScalingSchedulerPreemption: true,
			},
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterPluginAsExtensions("skip-on-deferred", newSkipOnDeferredFilterPlugin, "Filter", "PreFilter"),
			},
			extender: &tf.FakeExtender{
				ExtenderName:     "FakeExtender1",
				NodeCacheCapable: true,
				Predicates:       []tf.FitPredicate{tf.ErrorPredicateExtender},
			},
			wantResult: framework.NewPostFilterResultWithNominatedNode("node1"),
			wantStatus: fwk.NewStatus(fwk.Success, "preemption: found potential victims for pod resize on node node1, preempting 1 victims"),
		},
		{
			name: "deferred pod resize preemption fails because victim search is isolated to host node",
			pod: st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Node("node1").Priority(highPriority).Req(map[v1.ResourceName]string{
				v1.ResourceCPU:    "200m",
				v1.ResourceMemory: "200",
			}).Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Node("node1").Priority(highPriority).Req(map[v1.ResourceName]string{
					v1.ResourceCPU:    "200m",
					v1.ResourceMemory: "200",
				}).Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj(),
				// p2 is a low priority victim running on node2 (not the host node!)
				st.MakePod().Name("p2").UID("p2").Namespace(v1.NamespaceDefault).Priority(lowPriority).Node("node2").Req(map[v1.ResourceName]string{
					v1.ResourceCPU:    "100m",
					v1.ResourceMemory: "100",
				}).Obj(),
			},
			nodes: []*v1.Node{
				st.MakeNode().Name("node1").Capacity(map[v1.ResourceName]string{
					v1.ResourceCPU:    "200m",
					v1.ResourceMemory: "200",
				}).Obj(),
				st.MakeNode().Name("node2").Capacity(map[v1.ResourceName]string{
					v1.ResourceCPU:    "200m",
					v1.ResourceMemory: "200",
				}).Obj(),
			},
			filteredNodesStatuses: framework.NewNodeToStatus(map[string]*fwk.Status{
				"node1": fwk.NewStatus(fwk.Unschedulable),
			}, fwk.NewStatus(fwk.UnschedulableAndUnresolvable)), // node2 is absent, so it defaults to UnschedulableAndUnresolvable
			features: feature.Features{
				EnableInPlacePodVerticalScalingSchedulerPreemption: true,
			},
			extender: &tf.FakeExtender{
				ExtenderName:     "FakeExtender1",
				NodeCacheCapable: true,
				Predicates:       []tf.FitPredicate{tf.TruePredicateExtender},
			},
			wantResult: framework.NewPostFilterResultWithNominatedNode(""),
			wantStatus: fwk.NewStatus(fwk.Unschedulable, "preemption: 0/1 nodes are available: 1 No preemption victims found for pod resize."),
		},
		{
			name: "deferred pod resize preemption is not helpful when the assigned node is unresolvable",
			pod: st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Node("node1").Priority(highPriority).Req(map[v1.ResourceName]string{
				v1.ResourceCPU:    "200m",
				v1.ResourceMemory: "200",
			}).Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Node("node1").Priority(highPriority).Req(map[v1.ResourceName]string{
					v1.ResourceCPU:    "200m",
					v1.ResourceMemory: "200",
				}).Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj(),
			},
			nodes: []*v1.Node{
				st.MakeNode().Name("node1").Capacity(map[v1.ResourceName]string{
					v1.ResourceCPU:    "200m",
					v1.ResourceMemory: "200",
				}).Obj(),
				st.MakeNode().Name("node2").Capacity(map[v1.ResourceName]string{
					v1.ResourceCPU:    "200m",
					v1.ResourceMemory: "200",
				}).Obj(),
			},
			filteredNodesStatuses: framework.NewNodeToStatus(map[string]*fwk.Status{
				"node1": fwk.NewStatus(fwk.UnschedulableAndUnresolvable),
			}, fwk.NewStatus(fwk.UnschedulableAndUnresolvable)),
			features: feature.Features{
				EnableInPlacePodVerticalScalingSchedulerPreemption: true,
			},
			wantResult: framework.NewPostFilterResultWithNominatedNode(""),
			wantStatus: fwk.NewStatus(fwk.Unschedulable, "preemption: 0/1 nodes are available: 1 Preemption is not helpful for pod resize."),
		},
		{
			name: "deferred pod resize preemption reprieves victims using max(allocated, actual) (partial reprieve)",
			pod: withContainerAllocatedResources(
				st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Node("node1").Priority(highPriority).Req(map[v1.ResourceName]string{
					v1.ResourceCPU:    "100m",
					v1.ResourceMemory: "100",
				}).Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj(),
				map[v1.ResourceName]string{v1.ResourceCPU: "50m", v1.ResourceMemory: "50"},
			),
			pods: []*v1.Pod{
				withContainerAllocatedResources(
					st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Node("node1").Priority(highPriority).Req(map[v1.ResourceName]string{
						v1.ResourceCPU:    "100m",
						v1.ResourceMemory: "100",
					}).Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj(),
					map[v1.ResourceName]string{v1.ResourceCPU: "50m", v1.ResourceMemory: "50"},
				),
				// Victims p1, p2, p3 each have unfulfilled deferred resizes requesting 200m/200,
				// but only 50m/50 allocated. With max(allocated, actual), 2 of the 3 victims fit
				// alongside p (100m + 50m + 50m = 200m), so only 1 victim needs to be preempted.
				withContainerAllocatedResources(
					st.MakePod().Name("p1").UID("p1").Namespace(v1.NamespaceDefault).Priority(lowPriority).Node("node1").Req(map[v1.ResourceName]string{
						v1.ResourceCPU:    "200m",
						v1.ResourceMemory: "200",
					}).Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj(),
					map[v1.ResourceName]string{v1.ResourceCPU: "50m", v1.ResourceMemory: "50"},
				),
				withContainerAllocatedResources(
					st.MakePod().Name("p2").UID("p2").Namespace(v1.NamespaceDefault).Priority(lowPriority).Node("node1").Req(map[v1.ResourceName]string{
						v1.ResourceCPU:    "200m",
						v1.ResourceMemory: "200",
					}).Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj(),
					map[v1.ResourceName]string{v1.ResourceCPU: "50m", v1.ResourceMemory: "50"},
				),
				withContainerAllocatedResources(
					st.MakePod().Name("p3").UID("p3").Namespace(v1.NamespaceDefault).Priority(lowPriority).Node("node1").Req(map[v1.ResourceName]string{
						v1.ResourceCPU:    "200m",
						v1.ResourceMemory: "200",
					}).Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj(),
					map[v1.ResourceName]string{v1.ResourceCPU: "50m", v1.ResourceMemory: "50"},
				),
			},
			nodes: []*v1.Node{
				st.MakeNode().Name("node1").Capacity(map[v1.ResourceName]string{
					v1.ResourceCPU:    "200m",
					v1.ResourceMemory: "200",
				}).Obj(),
			},
			filteredNodesStatuses: framework.NewNodeToStatus(map[string]*fwk.Status{
				"node1": fwk.NewStatus(fwk.Unschedulable),
			}, fwk.NewStatus(fwk.UnschedulableAndUnresolvable)),
			features: feature.Features{
				EnableInPlacePodVerticalScalingSchedulerPreemption: true,
			},
			wantResult: framework.NewPostFilterResultWithNominatedNode("node1"),
			wantStatus: fwk.NewStatus(fwk.Success, "preemption: found potential victims for pod resize on node node1, preempting 1 victims"),
		},
		{
			name: "deferred pod resize preemption evaluates non-victim deferred resize pods on the node using max(allocated, actual)",
			pod: withContainerAllocatedResources(
				st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Node("node1").Priority(highPriority).Req(map[v1.ResourceName]string{
					v1.ResourceCPU:    "100m",
					v1.ResourceMemory: "100",
				}).Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj(),
				map[v1.ResourceName]string{v1.ResourceCPU: "50m", v1.ResourceMemory: "50"},
			),
			pods: []*v1.Pod{
				withContainerAllocatedResources(
					st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Node("node1").Priority(highPriority).Req(map[v1.ResourceName]string{
						v1.ResourceCPU:    "100m",
						v1.ResourceMemory: "100",
					}).Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj(),
					map[v1.ResourceName]string{v1.ResourceCPU: "50m", v1.ResourceMemory: "50"},
				),
				// p-nonvictim is an equal-priority pod (not a candidate victim) with an unfulfilled
				// deferred resize requesting 100m/100, but only 50m/50 allocated. Evaluating it at
				// max(allocated, actual) means p (100m) + p-nonvictim (50m) + 1 reprieved victim (50m)
				// fits in 200m, so p only preempts 1 victim instead of preempting a second victim on
				// behalf of p-nonvictim's desired resize.
				withContainerAllocatedResources(
					st.MakePod().Name("p-nonvictim").UID("p-nonvictim").Namespace(v1.NamespaceDefault).Priority(highPriority).Node("node1").Req(map[v1.ResourceName]string{
						v1.ResourceCPU:    "100m",
						v1.ResourceMemory: "100",
					}).Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj(),
					map[v1.ResourceName]string{v1.ResourceCPU: "50m", v1.ResourceMemory: "50"},
				),
				st.MakePod().Name("p1").UID("p1").Namespace(v1.NamespaceDefault).Priority(lowPriority).Node("node1").Req(map[v1.ResourceName]string{
					v1.ResourceCPU:    "50m",
					v1.ResourceMemory: "50",
				}).Obj(),
				st.MakePod().Name("p2").UID("p2").Namespace(v1.NamespaceDefault).Priority(lowPriority).Node("node1").Req(map[v1.ResourceName]string{
					v1.ResourceCPU:    "50m",
					v1.ResourceMemory: "50",
				}).Obj(),
			},
			nodes: []*v1.Node{
				st.MakeNode().Name("node1").Capacity(map[v1.ResourceName]string{
					v1.ResourceCPU:    "200m",
					v1.ResourceMemory: "200",
				}).Obj(),
			},
			filteredNodesStatuses: framework.NewNodeToStatus(map[string]*fwk.Status{
				"node1": fwk.NewStatus(fwk.Unschedulable),
			}, fwk.NewStatus(fwk.UnschedulableAndUnresolvable)),
			features: feature.Features{
				EnableInPlacePodVerticalScalingSchedulerPreemption: true,
			},
			wantResult: framework.NewPostFilterResultWithNominatedNode("node1"),
			wantStatus: fwk.NewStatus(fwk.Success, "preemption: found potential victims for pod resize on node node1, preempting 1 victims"),
		},
		{
			name: "deferred pod resize preemption reprieves victims with pod-level resources using max(allocated, actual)",
			pod: withContainerAllocatedResources(
				st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Node("node1").Priority(highPriority).Req(map[v1.ResourceName]string{
					v1.ResourceCPU:    "100m",
					v1.ResourceMemory: "100",
				}).Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj(),
				map[v1.ResourceName]string{v1.ResourceCPU: "50m", v1.ResourceMemory: "50"},
			),
			pods: []*v1.Pod{
				withContainerAllocatedResources(
					st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Node("node1").Priority(highPriority).Req(map[v1.ResourceName]string{
						v1.ResourceCPU:    "100m",
						v1.ResourceMemory: "100",
					}).Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj(),
					map[v1.ResourceName]string{v1.ResourceCPU: "50m", v1.ResourceMemory: "50"},
				),
				// Victims p1, p2, p3 request 200m/200 at pod level, but only 50m/50 is allocated and in use.
				// Counting them at max(allocated, actual) means 2 of the 3 victims fit back alongside p.
				withPodAllocatedResources(
					st.MakePod().Name("p1").UID("p1").Namespace(v1.NamespaceDefault).Priority(lowPriority).Node("node1").Resources(v1.ResourceRequirements{Requests: v1.ResourceList{
						v1.ResourceCPU:    resource.MustParse("200m"),
						v1.ResourceMemory: resource.MustParse("200"),
					}}).Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj(),
					map[v1.ResourceName]string{v1.ResourceCPU: "50m", v1.ResourceMemory: "50"},
				),
				withPodAllocatedResources(
					st.MakePod().Name("p2").UID("p2").Namespace(v1.NamespaceDefault).Priority(lowPriority).Node("node1").Resources(v1.ResourceRequirements{Requests: v1.ResourceList{
						v1.ResourceCPU:    resource.MustParse("200m"),
						v1.ResourceMemory: resource.MustParse("200"),
					}}).Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj(),
					map[v1.ResourceName]string{v1.ResourceCPU: "50m", v1.ResourceMemory: "50"},
				),
				withPodAllocatedResources(
					st.MakePod().Name("p3").UID("p3").Namespace(v1.NamespaceDefault).Priority(lowPriority).Node("node1").Resources(v1.ResourceRequirements{Requests: v1.ResourceList{
						v1.ResourceCPU:    resource.MustParse("200m"),
						v1.ResourceMemory: resource.MustParse("200"),
					}}).Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj(),
					map[v1.ResourceName]string{v1.ResourceCPU: "50m", v1.ResourceMemory: "50"},
				),
			},
			nodes: []*v1.Node{
				st.MakeNode().Name("node1").Capacity(map[v1.ResourceName]string{
					v1.ResourceCPU:    "200m",
					v1.ResourceMemory: "200",
				}).Obj(),
			},
			filteredNodesStatuses: framework.NewNodeToStatus(map[string]*fwk.Status{
				"node1": fwk.NewStatus(fwk.Unschedulable),
			}, fwk.NewStatus(fwk.UnschedulableAndUnresolvable)),
			features: feature.Features{
				EnablePodLevelResources:                            true,
				EnableInPlacePodVerticalScalingSchedulerPreemption: true,
			},
			wantResult: framework.NewPostFilterResultWithNominatedNode("node1"),
			wantStatus: fwk.NewStatus(fwk.Success, "preemption: found potential victims for pod resize on node node1, preempting 1 victims"),
		},
	}

	for _, asyncAPICallsEnabled := range []bool{true, false} {
		for _, tt := range tests {
			t.Run(fmt.Sprintf("%s (Async API calls enabled: %v)", tt.name, asyncAPICallsEnabled), func(t *testing.T) {
				// index the potential victim pods in the fake client so that the victims deletion logic does not fail
				podItems := []v1.Pod{}
				for _, pod := range tt.pods {
					podItems = append(podItems, *pod)
				}
				cs := clientsetfake.NewClientset(&v1.PodList{Items: podItems})
				informerFactory := informers.NewSharedInformerFactory(cs, 0)
				podInformer := informerFactory.Core().V1().Pods().Informer()
				for i := range tt.pods {
					if err := podInformer.GetStore().Add(tt.pods[i]); err != nil {
						t.Fatal(err)
					}
				}
				if err := podInformer.GetStore().Add(tt.pod); err != nil {
					t.Fatal(err)
				}
				pdbInformer := informerFactory.Policy().V1().PodDisruptionBudgets().Informer()
				for i := range tt.pdbs {
					if err := pdbInformer.GetStore().Add(tt.pdbs[i]); err != nil {
						t.Fatal(err)
					}
				}
				pgInformer := informerFactory.Scheduling().V1beta1().PodGroups().Informer()
				for i := range tt.podGroups {
					if err := pgInformer.GetStore().Add(tt.podGroups[i]); err != nil {
						t.Fatal(err)
					}
				}

				// Register NodeResourceFit as the Filter & PreFilter plugin.
				nodeResourcesFitFuncWithFeatures := frameworkruntime.FactoryAdapter(tt.features, noderesources.NewFit)
				registeredPlugins := []tf.RegisterPluginFunc{
					tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
					tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFuncWithFeatures, "Filter", "PreFilter"),
					tf.RegisterPluginAsExtensions("test-plugin", newTestPlugin, "PreFilter"),
					tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
				}
				registeredPlugins = append(registeredPlugins, tt.registerPlugins...)
				var extenders []fwk.Extender
				if tt.extender != nil {
					extenders = append(extenders, tt.extender)
				}
				logger, ctx := ktesting.NewTestContext(t)
				ctx, cancel := context.WithCancel(ctx)
				defer cancel()
				var apiDispatcher *apidispatcher.APIDispatcher
				if asyncAPICallsEnabled {
					apiDispatcher = apidispatcher.New(cs, 16, apicalls.Relevances)
					apiDispatcher.Run(logger)
					defer apiDispatcher.Close()
				}

				cache := internalcache.New(ctx, apiDispatcher, tt.features.EnableGenericWorkload, false)
				for _, podGroup := range tt.podGroups {
					cache.AddGenericPodGroup(fwk.NewGenericPodGroup(podGroup))
				}
				snapshot := internalcache.NewTestSnapshotWithPodGroups(tt.pods, tt.nodes, tt.podGroups, nil)

				schedFwk, err := tf.NewFramework(ctx, registeredPlugins, "",
					frameworkruntime.WithClientSet(cs),
					frameworkruntime.WithAPIDispatcher(apiDispatcher),
					frameworkruntime.WithEventRecorder(&events.FakeRecorder{}),
					frameworkruntime.WithInformerFactory(informerFactory),
					frameworkruntime.WithPodNominator(internalqueue.NewSchedulingQueue(nil, informerFactory)),
					frameworkruntime.WithExtenders(extenders),
					frameworkruntime.WithSnapshotSharedLister(snapshot),
					frameworkruntime.WithMutableSnapshotLister(snapshot),
					frameworkruntime.WithLogger(logger),
					frameworkruntime.WithWaitingPods(frameworkruntime.NewWaitingPodsMap()),
					frameworkruntime.WithPodsInPreBind(frameworkruntime.NewPodsInPreBindMap()),
					frameworkruntime.WithPodGroupManager(cache),
					frameworkruntime.WithPreemptionManager(func(fh fwk.Handle) fwk.PreemptionManager {
						return preemption.NewPreemptionManager(fh, tt.features)
					}),
				)
				if err != nil {
					t.Fatal(err)
				}
				if asyncAPICallsEnabled {
					schedFwk.SetAPICacher(apicache.New(nil, cache))
				}

				p, err := New(ctx, getDefaultDefaultPreemptionArgs(), schedFwk, tt.features)
				if err != nil {
					t.Fatal(err)
				}

				featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodVerticalScalingSchedulerPreemption, tt.features.EnableInPlacePodVerticalScalingSchedulerPreemption)
				state := framework.NewCycleState()
				// Ensure <state> is populated.
				if _, status, _ := schedFwk.RunPreFilterPlugins(ctx, state, tt.pod); !status.IsSuccess() {
					t.Errorf("Unexpected PreFilter Status: %v", status)
				}

				metrics.Register()
				testRegistry := componentmetrics.NewKubeRegistry()
				testRegistry.MustRegister(metrics.PreemptionAttempts, metrics.ResizePreemptionAttempts)
				preemptionAttemptsBefore, _ := testutil.GetCounterMetricValue(metrics.PreemptionAttempts)
				resizePreemptionAttemptsBefore, _ := testutil.GetCounterMetricValue(metrics.ResizePreemptionAttempts)

				gotResult, gotStatus := p.PostFilter(ctx, state, tt.pod, tt.filteredNodesStatuses)

				preemptionAttemptsAfter, _ := testutil.GetCounterMetricValue(metrics.PreemptionAttempts)
				resizePreemptionAttemptsAfter, _ := testutil.GetCounterMetricValue(metrics.ResizePreemptionAttempts)
				if tt.features.EnableInPlacePodVerticalScalingSchedulerPreemption && resourcehelper.IsPodResizeDeferred(tt.pod) {
					if diff := resizePreemptionAttemptsAfter - resizePreemptionAttemptsBefore; diff != 1 {
						t.Errorf("Expected ResizePreemptionAttempts delta to be 1, got %v", diff)
					}
					if diff := preemptionAttemptsAfter - preemptionAttemptsBefore; diff != 0 {
						t.Errorf("Expected PreemptionAttempts delta to be 0 for deferred resize pod, got %v", diff)
					}
				} else {
					if diff := preemptionAttemptsAfter - preemptionAttemptsBefore; diff != 1 {
						t.Errorf("Expected PreemptionAttempts delta to be 1, got %v", diff)
					}
					if diff := resizePreemptionAttemptsAfter - resizePreemptionAttemptsBefore; diff != 0 {
						t.Errorf("Expected ResizePreemptionAttempts delta to be 0 for initial placement pod, got %v", diff)
					}
				}

				// As we cannot compare two errors directly due to miss the equal method for how to compare two errors, so just need to compare the reasons.
				if gotStatus.Code() == fwk.Error {
					if diff := cmp.Diff(tt.wantStatus.Reasons(), gotStatus.Reasons()); diff != "" {
						t.Errorf("Unexpected status (-want, +got):\n%s", diff)
					}
				} else {
					if diff := cmp.Diff(tt.wantStatus, gotStatus); diff != "" {
						t.Errorf("Unexpected status (-want, +got):\n%s", diff)
					}
				}
				if diff := cmp.Diff(tt.wantResult, gotResult); diff != "" {
					t.Errorf("Unexpected postFilterResult (-want, +got):\n%s", diff)
				}
			})
		}
	}
}

type candidate struct {
	victims *extenderv1.Victims
	name    string
}

func TestDryRunPreemption(t *testing.T) {
	victimPodWithDRANodeAllocatable := st.MakePod().Name("victimPod").UID("p1").Node("node1").Priority(midPriority).Req(map[v1.ResourceName]string{v1.ResourceCPU: "1"}).Obj()
	victimPodWithDRANodeAllocatable.Status.ExtraNodeAllocatableResources = []v1.ExtraNodeAllocatableResource{
		{
			ContainerName: "",
			Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
			Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")},
		},
	}
	victimPodStandard := st.MakePod().Name("victimPodStandard").UID("p2").Node("node1").Priority(midPriority).Req(map[v1.ResourceName]string{v1.ResourceCPU: "1"}).Obj()
	tests := []struct {
		name                              string
		enableDRANodeAllocatableResources bool
		nodeCapacity                      map[v1.ResourceName]string
		args                              *config.DefaultPreemptionArgs
		nodeNames                         []string
		testPods                          []*v1.Pod
		initPods                          []*v1.Pod
		registerPlugins                   []tf.RegisterPluginFunc
		pdbs                              []*policy.PodDisruptionBudget
		fakeFilterRC                      fwk.Code // return code for fake filter plugin
		disableParallelism                bool
		expected                          [][]candidate
		expectedNumFilterCalled           []int32
	}{
		{
			name: "a pod that does not fit on any node",
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterFilterPlugin("FalseFilter", tf.NewFalseFilterPlugin),
			},
			nodeNames: []string{"node1", "node2"},
			testPods: []*v1.Pod{
				st.MakePod().Name("p").UID("p").Priority(highPriority).Obj(),
			},
			initPods: []*v1.Pod{
				st.MakePod().Name("p1").UID("p1").Node("node1").Priority(midPriority).Obj(),
				st.MakePod().Name("p2").UID("p2").Node("node2").Priority(midPriority).Obj(),
			},
			expected:                [][]candidate{{}},
			expectedNumFilterCalled: []int32{2},
		},
		{
			name: "a pod that fits with no preemption",
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterFilterPlugin("TrueFilter", tf.NewTrueFilterPlugin),
			},
			nodeNames: []string{"node1", "node2"},
			testPods: []*v1.Pod{
				st.MakePod().Name("p").UID("p").Priority(highPriority).Obj(),
			},
			initPods: []*v1.Pod{
				st.MakePod().Name("p1").UID("p1").Node("node1").Priority(midPriority).Obj(),
				st.MakePod().Name("p2").UID("p2").Node("node2").Priority(midPriority).Obj(),
			},
			expected:                [][]candidate{{}},
			fakeFilterRC:            fwk.Unschedulable,
			expectedNumFilterCalled: []int32{2},
		},
		{
			name: "a pod that fits on one node with no preemption",
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterFilterPlugin("MatchFilter", tf.NewMatchFilterPlugin),
			},
			nodeNames: []string{"node1", "node2"},
			testPods: []*v1.Pod{
				// Name the pod as "node1" to fit "MatchFilter" plugin.
				st.MakePod().Name("node1").UID("node1").Priority(highPriority).Obj(),
			},
			initPods: []*v1.Pod{
				st.MakePod().Name("p1").UID("p1").Node("node1").Priority(midPriority).Obj(),
				st.MakePod().Name("p2").UID("p2").Node("node2").Priority(midPriority).Obj(),
			},
			expected:                [][]candidate{{}},
			fakeFilterRC:            fwk.Unschedulable,
			expectedNumFilterCalled: []int32{2},
		},
		{
			name: "a pod that fits on both nodes when lower priority pods are preempted",
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			},
			nodeNames: []string{"node1", "node2"},
			testPods: []*v1.Pod{
				st.MakePod().Name("p").UID("p").Priority(highPriority).Req(largeRes).Obj(),
			},
			initPods: []*v1.Pod{
				st.MakePod().Name("p1").UID("p1").Node("node1").Priority(midPriority).Req(largeRes).Obj(),
				st.MakePod().Name("p2").UID("p2").Node("node2").Priority(midPriority).Req(largeRes).Obj(),
			},
			expected: [][]candidate{
				{
					candidate{
						victims: &extenderv1.Victims{
							Pods: []*v1.Pod{st.MakePod().Name("p1").UID("p1").Node("node1").Priority(midPriority).Req(largeRes).Obj()},
						},
						name: "node1",
					},
					candidate{
						victims: &extenderv1.Victims{
							Pods: []*v1.Pod{st.MakePod().Name("p2").UID("p2").Node("node2").Priority(midPriority).Req(largeRes).Obj()},
						},
						name: "node2",
					},
				},
			},
			expectedNumFilterCalled: []int32{4},
		},
		{
			name: "a pod that would fit on the nodes, but other pods running are higher priority, no preemption would happen",
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			},
			nodeNames: []string{"node1", "node2"},
			testPods: []*v1.Pod{
				st.MakePod().Name("p").UID("p").Priority(lowPriority).Req(largeRes).Obj(),
			},
			initPods: []*v1.Pod{
				st.MakePod().Name("p1").UID("p1").Node("node1").Priority(midPriority).Req(largeRes).Obj(),
				st.MakePod().Name("p2").UID("p2").Node("node2").Priority(midPriority).Req(largeRes).Obj(),
			},
			expected:                [][]candidate{{}},
			expectedNumFilterCalled: []int32{0},
		},
		{
			name: "medium priority pod is preempted, but lower priority one stays as it is small",
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			},
			nodeNames: []string{"node1", "node2"},
			testPods: []*v1.Pod{
				st.MakePod().Name("p").UID("p").Priority(highPriority).Req(largeRes).Obj(),
			},
			initPods: []*v1.Pod{
				st.MakePod().Name("p1.1").UID("p1.1").Node("node1").Priority(lowPriority).Req(smallRes).Obj(),
				st.MakePod().Name("p1.2").UID("p1.2").Node("node1").Priority(midPriority).Req(largeRes).Obj(),
				st.MakePod().Name("p2").UID("p2").Node("node2").Priority(midPriority).Req(largeRes).Obj(),
			},
			expected: [][]candidate{
				{
					candidate{
						victims: &extenderv1.Victims{
							Pods: []*v1.Pod{st.MakePod().Name("p1.2").UID("p1.2").Node("node1").Priority(midPriority).Req(largeRes).Obj()},
						},
						name: "node1",
					},
					candidate{
						victims: &extenderv1.Victims{
							Pods: []*v1.Pod{st.MakePod().Name("p2").UID("p2").Node("node2").Priority(midPriority).Req(largeRes).Obj()},
						},
						name: "node2",
					},
				},
			},
			expectedNumFilterCalled: []int32{5},
		},
		{
			name: "mixed priority pods are preempted",
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			},
			nodeNames: []string{"node1", "node2"},
			testPods: []*v1.Pod{
				st.MakePod().Name("p").UID("p").Priority(highPriority).Req(largeRes).Obj(),
			},
			initPods: []*v1.Pod{
				st.MakePod().Name("p1.1").UID("p1.1").Node("node1").Priority(midPriority).Req(smallRes).Obj(),
				st.MakePod().Name("p1.2").UID("p1.2").Node("node1").Priority(lowPriority).Req(smallRes).Obj(),
				st.MakePod().Name("p1.3").UID("p1.3").Node("node1").Priority(midPriority).Req(mediumRes).Obj(),
				st.MakePod().Name("p1.4").UID("p1.4").Node("node1").Priority(highPriority).Req(smallRes).Obj(),
				st.MakePod().Name("p2").UID("p2").Node("node2").Priority(highPriority).Req(largeRes).Obj(),
			},
			expected: [][]candidate{
				{
					candidate{
						victims: &extenderv1.Victims{
							Pods: []*v1.Pod{
								st.MakePod().Name("p1.2").UID("p1.2").Node("node1").Priority(lowPriority).Req(smallRes).Obj(),
								st.MakePod().Name("p1.3").UID("p1.3").Node("node1").Priority(midPriority).Req(mediumRes).Obj(),
							},
						},
						name: "node1",
					},
				},
			},
			expectedNumFilterCalled: []int32{4},
		},
		{
			name: "mixed priority pods are preempted, pick later StartTime one when priorities are equal",
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			},
			nodeNames: []string{"node1", "node2"},
			testPods: []*v1.Pod{
				st.MakePod().Name("p").UID("p").Priority(highPriority).Req(largeRes).Obj(),
			},
			initPods: []*v1.Pod{
				st.MakePod().Name("p1.1").UID("p1.1").Node("node1").Priority(lowPriority).Req(smallRes).StartTime(epochTime5).Obj(),
				st.MakePod().Name("p1.2").UID("p1.2").Node("node1").Priority(lowPriority).Req(smallRes).StartTime(epochTime4).Obj(),
				st.MakePod().Name("p1.3").UID("p1.3").Node("node1").Priority(midPriority).Req(mediumRes).StartTime(epochTime3).Obj(),
				st.MakePod().Name("p1.4").UID("p1.4").Node("node1").Priority(highPriority).Req(smallRes).StartTime(epochTime2).Obj(),
				st.MakePod().Name("p2").UID("p2").Node("node2").Priority(highPriority).Req(largeRes).StartTime(epochTime1).Obj(),
			},
			expected: [][]candidate{
				{
					candidate{
						victims: &extenderv1.Victims{
							Pods: []*v1.Pod{
								st.MakePod().Name("p1.1").UID("p1.1").Node("node1").Priority(lowPriority).Req(smallRes).StartTime(epochTime5).Obj(),
								st.MakePod().Name("p1.3").UID("p1.3").Node("node1").Priority(midPriority).Req(mediumRes).StartTime(epochTime3).Obj(),
							},
						},
						name: "node1",
					},
				},
			},
			expectedNumFilterCalled: []int32{4}, // no preemption would happen on node2 and no filter call is counted.
		},
		{
			name: "pod with anti-affinity is preempted",
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
				tf.RegisterPluginAsExtensions(interpodaffinity.Name, frameworkruntime.FactoryAdapter(feature.Features{}, interpodaffinity.New), "Filter", "PreFilter"),
			},
			nodeNames: []string{"node1", "node2"},
			testPods: []*v1.Pod{
				st.MakePod().Name("p").UID("p").Label("foo", "").Priority(highPriority).Req(smallRes).Obj(),
			},
			initPods: []*v1.Pod{
				st.MakePod().Name("p1.1").UID("p1.1").Node("node1").Label("foo", "").Priority(lowPriority).Req(smallRes).
					PodAntiAffinityExists("foo", "hostname", st.PodAntiAffinityWithRequiredReq).Obj(),
				st.MakePod().Name("p1.2").UID("p1.2").Node("node1").Priority(midPriority).Req(smallRes).Obj(),
				st.MakePod().Name("p1.3").UID("p1.3").Node("node1").Priority(highPriority).Req(smallRes).Obj(),
				st.MakePod().Name("p2").UID("p2").Node("node2").Priority(highPriority).Req(smallRes).Obj(),
			},
			expected: [][]candidate{
				{
					candidate{
						victims: &extenderv1.Victims{
							Pods: []*v1.Pod{
								st.MakePod().Name("p1.1").UID("p1.1").Node("node1").Label("foo", "").Priority(lowPriority).Req(smallRes).
									PodAntiAffinityExists("foo", "hostname", st.PodAntiAffinityWithRequiredReq).Obj(),
							},
						},
						name: "node1",
					},
				},
			},
			expectedNumFilterCalled: []int32{3}, // no preemption would happen on node2 and no filter call is counted.
		},
		{
			name: "preemption to resolve pod topology spread filter failure",
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterPluginAsExtensions(podtopologyspread.Name, podTopologySpreadFunc, "PreFilter", "Filter"),
			},
			nodeNames: []string{"node-a/zone1", "node-b/zone1", "node-x/zone2"},
			testPods: []*v1.Pod{
				st.MakePod().Name("p").UID("p").Label("foo", "").Priority(highPriority).
					SpreadConstraint(1, "zone", v1.DoNotSchedule, st.MakeLabelSelector().Exists("foo").Obj(), nil, nil, nil, nil).
					SpreadConstraint(1, "hostname", v1.DoNotSchedule, st.MakeLabelSelector().Exists("foo").Obj(), nil, nil, nil, nil).
					Obj(),
			},
			initPods: []*v1.Pod{
				st.MakePod().Name("pod-a1").UID("pod-a1").Node("node-a").Label("foo", "").Priority(midPriority).Obj(),
				st.MakePod().Name("pod-a2").UID("pod-a2").Node("node-a").Label("foo", "").Priority(lowPriority).Obj(),
				st.MakePod().Name("pod-b1").UID("pod-b1").Node("node-b").Label("foo", "").Priority(lowPriority).Obj(),
				st.MakePod().Name("pod-x1").UID("pod-x1").Node("node-x").Label("foo", "").Priority(highPriority).Obj(),
				st.MakePod().Name("pod-x2").UID("pod-x2").Node("node-x").Label("foo", "").Priority(highPriority).Obj(),
			},
			expected: [][]candidate{
				{
					candidate{
						victims: &extenderv1.Victims{
							Pods: []*v1.Pod{st.MakePod().Name("pod-a2").UID("pod-a2").Node("node-a").Label("foo", "").Priority(lowPriority).Obj()},
						},
						name: "node-a",
					},
					candidate{
						victims: &extenderv1.Victims{
							Pods: []*v1.Pod{st.MakePod().Name("pod-b1").UID("pod-b1").Node("node-b").Label("foo", "").Priority(lowPriority).Obj()},
						},
						name: "node-b",
					},
				},
			},
			expectedNumFilterCalled: []int32{5}, // node-a (3), node-b (2), node-x (0)
		},
		{
			name: "get Unschedulable in the preemption phase when the filter plugins filtering the nodes",
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			},
			nodeNames: []string{"node1", "node2"},
			testPods: []*v1.Pod{
				st.MakePod().Name("p").UID("p").Priority(highPriority).Req(largeRes).Obj(),
			},
			initPods: []*v1.Pod{
				st.MakePod().Name("p1").UID("p1").Node("node1").Priority(midPriority).Req(largeRes).Obj(),
				st.MakePod().Name("p2").UID("p2").Node("node2").Priority(midPriority).Req(largeRes).Obj(),
			},
			fakeFilterRC:            fwk.Unschedulable,
			expected:                [][]candidate{{}},
			expectedNumFilterCalled: []int32{2},
		},
		{
			name: "preemption with violation of same pdb",
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			},
			nodeNames: []string{"node1"},
			testPods: []*v1.Pod{
				st.MakePod().Name("p").UID("p").Priority(highPriority).Req(veryLargeRes).Obj(),
			},
			initPods: []*v1.Pod{
				st.MakePod().Name("p1.1").UID("p1.1").Node("node1").Label("app", "foo").Priority(midPriority).Req(mediumRes).Obj(),
				st.MakePod().Name("p1.2").UID("p1.2").Node("node1").Label("app", "foo").Priority(midPriority).Req(mediumRes).Obj(),
			},
			pdbs: []*policy.PodDisruptionBudget{
				{
					Spec:   policy.PodDisruptionBudgetSpec{Selector: &metav1.LabelSelector{MatchLabels: map[string]string{"app": "foo"}}},
					Status: policy.PodDisruptionBudgetStatus{DisruptionsAllowed: 1},
				},
			},
			expected: [][]candidate{
				{
					candidate{
						victims: &extenderv1.Victims{
							Pods: []*v1.Pod{
								st.MakePod().Name("p1.1").UID("p1.1").Node("node1").Label("app", "foo").Priority(midPriority).Req(mediumRes).Obj(),
								st.MakePod().Name("p1.2").UID("p1.2").Node("node1").Label("app", "foo").Priority(midPriority).Req(mediumRes).Obj(),
							},
							NumPDBViolations: 1,
						},
						name: "node1",
					},
				},
			},
			expectedNumFilterCalled: []int32{3},
		},
		{
			name: "preemption with violation of the pdb with pod whose eviction was processed, the victim doesn't belong to DisruptedPods",
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			},
			nodeNames: []string{"node1"},
			testPods: []*v1.Pod{
				st.MakePod().Name("p").UID("p").Priority(highPriority).Req(veryLargeRes).Obj(),
			},
			initPods: []*v1.Pod{
				st.MakePod().Name("p1.1").UID("p1.1").Node("node1").Label("app", "foo").Priority(midPriority).Req(mediumRes).Obj(),
				st.MakePod().Name("p1.2").UID("p1.2").Node("node1").Label("app", "foo").Priority(midPriority).Req(mediumRes).Obj(),
			},
			pdbs: []*policy.PodDisruptionBudget{
				{
					Spec:   policy.PodDisruptionBudgetSpec{Selector: &metav1.LabelSelector{MatchLabels: map[string]string{"app": "foo"}}},
					Status: policy.PodDisruptionBudgetStatus{DisruptionsAllowed: 1, DisruptedPods: map[string]metav1.Time{"p2": {Time: time.Now()}}},
				},
			},
			expected: [][]candidate{
				{
					candidate{
						victims: &extenderv1.Victims{
							Pods: []*v1.Pod{
								st.MakePod().Name("p1.1").UID("p1.1").Node("node1").Label("app", "foo").Priority(midPriority).Req(mediumRes).Obj(),
								st.MakePod().Name("p1.2").UID("p1.2").Node("node1").Label("app", "foo").Priority(midPriority).Req(mediumRes).Obj(),
							},
							NumPDBViolations: 1,
						},
						name: "node1",
					},
				},
			},
			expectedNumFilterCalled: []int32{3},
		},
		{
			name: "preemption with violation of the pdb with pod whose eviction was processed, the victim belongs to DisruptedPods",
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			},
			nodeNames: []string{"node1"},
			testPods: []*v1.Pod{
				st.MakePod().Name("p").UID("p").Priority(highPriority).Req(veryLargeRes).Obj(),
			},
			initPods: []*v1.Pod{
				st.MakePod().Name("p1.1").UID("p1.1").Node("node1").Label("app", "foo").Priority(midPriority).Req(mediumRes).Obj(),
				st.MakePod().Name("p1.2").UID("p1.2").Node("node1").Label("app", "foo").Priority(midPriority).Req(mediumRes).Obj(),
			},
			pdbs: []*policy.PodDisruptionBudget{
				{
					Spec:   policy.PodDisruptionBudgetSpec{Selector: &metav1.LabelSelector{MatchLabels: map[string]string{"app": "foo"}}},
					Status: policy.PodDisruptionBudgetStatus{DisruptionsAllowed: 1, DisruptedPods: map[string]metav1.Time{"p1.2": {Time: time.Now()}}},
				},
			},
			expected: [][]candidate{
				{
					candidate{
						victims: &extenderv1.Victims{
							Pods: []*v1.Pod{
								st.MakePod().Name("p1.1").UID("p1.1").Node("node1").Label("app", "foo").Priority(midPriority).Req(mediumRes).Obj(),
								st.MakePod().Name("p1.2").UID("p1.2").Node("node1").Label("app", "foo").Priority(midPriority).Req(mediumRes).Obj(),
							},
							NumPDBViolations: 0,
						},
						name: "node1",
					},
				},
			},
			expectedNumFilterCalled: []int32{3},
		},
		{
			name: "preemption with violation of the pdb with pod whose eviction was processed, the victim which belongs to DisruptedPods is treated as 'nonViolating'",
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			},
			nodeNames: []string{"node1"},
			testPods: []*v1.Pod{
				st.MakePod().Name("p").UID("p").Priority(highPriority).Req(veryLargeRes).Obj(),
			},
			initPods: []*v1.Pod{
				st.MakePod().Name("p1.1").UID("p1.1").Node("node1").Label("app", "foo").Priority(midPriority).Req(mediumRes).Obj(),
				st.MakePod().Name("p1.2").UID("p1.2").Node("node1").Label("app", "foo").Priority(midPriority).Req(mediumRes).Obj(),
				st.MakePod().Name("p1.3").UID("p1.3").Node("node1").Label("app", "foo").Priority(midPriority).Req(mediumRes).Obj(),
			},
			pdbs: []*policy.PodDisruptionBudget{
				{
					Spec:   policy.PodDisruptionBudgetSpec{Selector: &metav1.LabelSelector{MatchLabels: map[string]string{"app": "foo"}}},
					Status: policy.PodDisruptionBudgetStatus{DisruptionsAllowed: 1, DisruptedPods: map[string]metav1.Time{"p1.3": {Time: time.Now()}}},
				},
			},
			expected: [][]candidate{
				{
					candidate{
						victims: &extenderv1.Victims{
							Pods: []*v1.Pod{
								st.MakePod().Name("p1.1").UID("p1.1").Node("node1").Label("app", "foo").Priority(midPriority).Req(mediumRes).Obj(),
								st.MakePod().Name("p1.2").UID("p1.2").Node("node1").Label("app", "foo").Priority(midPriority).Req(mediumRes).Obj(),
								st.MakePod().Name("p1.3").UID("p1.3").Node("node1").Label("app", "foo").Priority(midPriority).Req(mediumRes).Obj(),
							},
							NumPDBViolations: 1,
						},
						name: "node1",
					},
				},
			},
			expectedNumFilterCalled: []int32{4},
		},
		{
			name: "all nodes are possible candidates, but DefaultPreemptionArgs limits to 2",
			args: &config.DefaultPreemptionArgs{MinCandidateNodesPercentage: 40, MinCandidateNodesAbsolute: 1},
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			},
			nodeNames: []string{"node1", "node2", "node3", "node4", "node5"},
			testPods: []*v1.Pod{
				st.MakePod().Name("p").UID("p").Priority(highPriority).Req(largeRes).Obj(),
			},
			initPods: []*v1.Pod{
				st.MakePod().Name("p1").UID("p1").Node("node1").Priority(midPriority).Req(largeRes).Obj(),
				st.MakePod().Name("p2").UID("p2").Node("node2").Priority(midPriority).Req(largeRes).Obj(),
				st.MakePod().Name("p3").UID("p3").Node("node3").Priority(midPriority).Req(largeRes).Obj(),
				st.MakePod().Name("p4").UID("p4").Node("node4").Priority(midPriority).Req(largeRes).Obj(),
				st.MakePod().Name("p5").UID("p5").Node("node5").Priority(midPriority).Req(largeRes).Obj(),
			},
			disableParallelism: true,
			expected: [][]candidate{
				{
					// cycle=0 => offset=4 => node5 (yes), node1 (yes)
					candidate{
						name: "node1",
						victims: &extenderv1.Victims{
							Pods: []*v1.Pod{st.MakePod().Name("p1").UID("p1").Node("node1").Priority(midPriority).Req(largeRes).Obj()},
						},
					},
					candidate{
						name: "node5",
						victims: &extenderv1.Victims{
							Pods: []*v1.Pod{st.MakePod().Name("p5").UID("p5").Node("node5").Priority(midPriority).Req(largeRes).Obj()},
						},
					},
				},
			},
			expectedNumFilterCalled: []int32{4},
		},
		{
			name: "some nodes are not possible candidates, DefaultPreemptionArgs limits to 2",
			args: &config.DefaultPreemptionArgs{MinCandidateNodesPercentage: 40, MinCandidateNodesAbsolute: 1},
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			},
			nodeNames: []string{"node1", "node2", "node3", "node4", "node5"},
			testPods: []*v1.Pod{
				st.MakePod().Name("p").UID("p").Priority(highPriority).Req(largeRes).Obj(),
			},
			initPods: []*v1.Pod{
				st.MakePod().Name("p1").UID("p1").Node("node1").Priority(midPriority).Req(largeRes).Obj(),
				st.MakePod().Name("p2").UID("p2").Node("node2").Priority(veryHighPriority).Req(largeRes).Obj(),
				st.MakePod().Name("p3").UID("p3").Node("node3").Priority(midPriority).Req(largeRes).Obj(),
				st.MakePod().Name("p4").UID("p4").Node("node4").Priority(midPriority).Req(largeRes).Obj(),
				st.MakePod().Name("p5").UID("p5").Node("node5").Priority(veryHighPriority).Req(largeRes).Obj(),
			},
			disableParallelism: true,
			expected: [][]candidate{
				{
					// cycle=0 => offset=4 => node5 (no), node1 (yes), node2 (no), node3 (yes)
					candidate{
						name: "node1",
						victims: &extenderv1.Victims{
							Pods: []*v1.Pod{st.MakePod().Name("p1").UID("p1").Node("node1").Priority(midPriority).Req(largeRes).Obj()},
						},
					},
					candidate{
						name: "node3",
						victims: &extenderv1.Victims{
							Pods: []*v1.Pod{st.MakePod().Name("p3").UID("p3").Node("node3").Priority(midPriority).Req(largeRes).Obj()},
						},
					},
				},
			},
			expectedNumFilterCalled: []int32{4},
		},
		{
			name: "preemption offset across multiple scheduling cycles and wrap around",
			args: &config.DefaultPreemptionArgs{MinCandidateNodesPercentage: 40, MinCandidateNodesAbsolute: 1},
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			},
			nodeNames: []string{"node1", "node2", "node3", "node4", "node5"},
			testPods: []*v1.Pod{
				st.MakePod().Name("tp1").UID("tp1").Priority(highPriority).Req(largeRes).Obj(),
				st.MakePod().Name("tp2").UID("tp2").Priority(highPriority).Req(largeRes).Obj(),
				st.MakePod().Name("tp3").UID("tp3").Priority(highPriority).Req(largeRes).Obj(),
			},
			initPods: []*v1.Pod{
				st.MakePod().Name("p1").UID("p1").Node("node1").Priority(midPriority).Req(largeRes).Obj(),
				st.MakePod().Name("p2").UID("p2").Node("node2").Priority(midPriority).Req(largeRes).Obj(),
				st.MakePod().Name("p3").UID("p3").Node("node3").Priority(midPriority).Req(largeRes).Obj(),
				st.MakePod().Name("p4").UID("p4").Node("node4").Priority(midPriority).Req(largeRes).Obj(),
				st.MakePod().Name("p5").UID("p5").Node("node5").Priority(midPriority).Req(largeRes).Obj(),
			},
			disableParallelism: true,
			expected: [][]candidate{
				{
					// cycle=0 => offset=4 => node5 (yes), node1 (yes)
					candidate{
						name: "node1",
						victims: &extenderv1.Victims{
							Pods: []*v1.Pod{st.MakePod().Name("p1").UID("p1").Node("node1").Priority(midPriority).Req(largeRes).Obj()},
						},
					},
					candidate{
						name: "node5",
						victims: &extenderv1.Victims{
							Pods: []*v1.Pod{st.MakePod().Name("p5").UID("p5").Node("node5").Priority(midPriority).Req(largeRes).Obj()},
						},
					},
				},
				{
					// cycle=1 => offset=1 => node2 (yes), node3 (yes)
					candidate{
						name: "node2",
						victims: &extenderv1.Victims{
							Pods: []*v1.Pod{st.MakePod().Name("p2").UID("p2").Node("node2").Priority(midPriority).Req(largeRes).Obj()},
						},
					},
					candidate{
						name: "node3",
						victims: &extenderv1.Victims{
							Pods: []*v1.Pod{st.MakePod().Name("p3").UID("p3").Node("node3").Priority(midPriority).Req(largeRes).Obj()},
						},
					},
				},
				{
					// cycle=2 => offset=3 => node4 (yes), node5 (yes)
					candidate{
						name: "node4",
						victims: &extenderv1.Victims{
							Pods: []*v1.Pod{st.MakePod().Name("p4").UID("p4").Node("node4").Priority(midPriority).Req(largeRes).Obj()},
						},
					},
					candidate{
						name: "node5",
						victims: &extenderv1.Victims{
							Pods: []*v1.Pod{st.MakePod().Name("p5").UID("p5").Node("node5").Priority(midPriority).Req(largeRes).Obj()},
						},
					},
				},
			},
			expectedNumFilterCalled: []int32{4, 4, 4},
		},
		{
			name: "preemption looks past numCandidates until a non-PDB violating node is found",
			args: &config.DefaultPreemptionArgs{MinCandidateNodesPercentage: 40, MinCandidateNodesAbsolute: 2},
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			},
			nodeNames: []string{"node1", "node2", "node3", "node4", "node5"},
			testPods: []*v1.Pod{
				st.MakePod().Name("p").UID("p").Priority(highPriority).Req(largeRes).Obj(),
			},
			initPods: []*v1.Pod{
				st.MakePod().Name("p1").UID("p1").Node("node1").Label("app", "foo").Priority(midPriority).Req(largeRes).Obj(),
				st.MakePod().Name("p2").UID("p2").Node("node2").Label("app", "foo").Priority(midPriority).Req(largeRes).Obj(),
				st.MakePod().Name("p3").UID("p3").Node("node3").Priority(midPriority).Req(largeRes).Obj(),
				st.MakePod().Name("p4").UID("p4").Node("node4").Priority(midPriority).Req(largeRes).Obj(),
				st.MakePod().Name("p5").UID("p5").Node("node5").Label("app", "foo").Priority(midPriority).Req(largeRes).Obj(),
			},
			pdbs: []*policy.PodDisruptionBudget{
				{
					Spec:   policy.PodDisruptionBudgetSpec{Selector: &metav1.LabelSelector{MatchLabels: map[string]string{"app": "foo"}}},
					Status: policy.PodDisruptionBudgetStatus{DisruptionsAllowed: 0},
				},
			},
			disableParallelism: true,
			expected: [][]candidate{
				{
					// Even though the DefaultPreemptionArgs constraints suggest that the
					// minimum number of candidates is 2, we get three candidates here
					// because we're okay with being a little over (in production, if a
					// non-PDB violating candidate isn't found close to the offset, the
					// number of additional candidates returned will be at most
					// approximately equal to the parallelism in dryRunPreemption).
					// cycle=0 => offset=4 => node5 (yes, pdb), node1 (yes, pdb), node2 (no, pdb), node3 (yes)
					candidate{
						name: "node1",
						victims: &extenderv1.Victims{
							Pods:             []*v1.Pod{st.MakePod().Name("p1").UID("p1").Node("node1").Label("app", "foo").Priority(midPriority).Req(largeRes).Obj()},
							NumPDBViolations: 1,
						},
					},
					candidate{
						name: "node3",
						victims: &extenderv1.Victims{
							Pods: []*v1.Pod{st.MakePod().Name("p3").UID("p3").Node("node3").Priority(midPriority).Req(largeRes).Obj()},
						},
					},
					candidate{
						name: "node5",
						victims: &extenderv1.Victims{
							Pods:             []*v1.Pod{st.MakePod().Name("p5").UID("p5").Node("node5").Label("app", "foo").Priority(midPriority).Req(largeRes).Obj()},
							NumPDBViolations: 1,
						},
					},
				},
			},
			expectedNumFilterCalled: []int32{8},
		},
		{
			name:                              "Preemption with DRA Node Allocatable: victim pod has DRA, preemptor does not",
			enableDRANodeAllocatableResources: true,
			nodeCapacity:                      map[v1.ResourceName]string{v1.ResourceCPU: "5", v1.ResourceMemory: "500"},
			nodeNames:                         []string{"node1"},
			testPods: []*v1.Pod{
				st.MakePod().Name("p").UID("p").Priority(highPriority).Req(map[v1.ResourceName]string{v1.ResourceCPU: "3"}).Obj(),
			},
			// victimPodWithDRANodeAllocatable consumes 3 CPUs (out of the 5 CPUs on the node) - 1 through standard request and 2 through DRA claim
			initPods: []*v1.Pod{victimPodWithDRANodeAllocatable},
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			},
			expected: [][]candidate{
				{
					candidate{
						name: "node1",
						victims: &extenderv1.Victims{
							Pods: []*v1.Pod{victimPodWithDRANodeAllocatable},
						},
					},
				},
			},
			// Filter is called 2 times:
			// 1. To check if the preemptor fits on the simulated node after evicting the victim.
			// 2. To check if the preemptor still fits when the victim is reprieved (added back).
			expectedNumFilterCalled: []int32{2},
		},
		{
			name:                              "Preemption with DRA Node Allocatable: victim pod has DRA but feature gate is disabled",
			enableDRANodeAllocatableResources: false,
			nodeCapacity:                      map[v1.ResourceName]string{v1.ResourceCPU: "5", v1.ResourceMemory: "500"},
			nodeNames:                         []string{"node1"},
			testPods: []*v1.Pod{
				st.MakePod().Name("p").UID("p").Priority(highPriority).Req(map[v1.ResourceName]string{v1.ResourceCPU: "3"}).Obj(),
			},
			initPods: []*v1.Pod{victimPodWithDRANodeAllocatable},
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			},
			// Since feature gate is disabled, DRA footprint (2 CPUs) is ignored.
			// Remaining capacity with victim reprieved = 5 - 1 = 4 CPUs.
			// Preemptor (3 CPUs) fits, so reprieve check succeeds.
			// No candidates are returned since the preemptor can schedule via reprieve (no eviction needed).
			expected: [][]candidate{
				{},
			},
			expectedNumFilterCalled: []int32{2},
		},
		{
			name:                              "Preemption with DRA Node Allocatable: two victims, one with DRA is evicted, standard one is reprieved",
			enableDRANodeAllocatableResources: true,
			nodeCapacity:                      map[v1.ResourceName]string{v1.ResourceCPU: "5", v1.ResourceMemory: "500"},
			nodeNames:                         []string{"node1"},
			testPods: []*v1.Pod{
				st.MakePod().Name("p").UID("p").Priority(highPriority).Req(map[v1.ResourceName]string{v1.ResourceCPU: "3"}).Obj(),
			},
			initPods: []*v1.Pod{
				victimPodWithDRANodeAllocatable, // 1 CPU standard + 2 CPU DRA = 3 CPU total
				victimPodStandard,               // 1 CPU standard
			},
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			},
			// Reprieve victimPodStandard (1 CPU): requested = 1, remaining = 4. Preemptor fits. Reprieved!
			// Reprieve victimPodWithDRANodeAllocatable (3 CPU): requested = 3 + 1 (standard) = 4, remaining = 1. Preemptor does not fit. Not reprieved!
			// So only victimPodWithDRANodeAllocatable is evicted.
			expected: [][]candidate{
				{
					candidate{
						name: "node1",
						victims: &extenderv1.Victims{
							Pods: []*v1.Pod{victimPodWithDRANodeAllocatable},
						},
					},
				},
			},
			// Filter is called 3 times:
			// 1. To check if the preemptor fits on the simulated node after evicting both victims.
			// 2. To check if the preemptor still fits when the standard victim is reprieved (added back).
			// 3. To check if the preemptor still fits when the DRA victim is reprieved (added back).
			expectedNumFilterCalled: []int32{3},
		},
	}

	labelKeys := []string{"hostname", "zone", "region"}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DRANodeAllocatableResources, tt.enableDRANodeAllocatableResources)
			nodes := make([]*v1.Node, len(tt.nodeNames))
			fakeFilterRCMap := make(map[string]fwk.Code, len(tt.nodeNames))
			for i, nodeName := range tt.nodeNames {
				capacity := veryLargeRes
				if tt.nodeCapacity != nil {
					capacity = tt.nodeCapacity
				}
				nodeWrapper := st.MakeNode().Capacity(capacity)
				// Split node name by '/' to form labels in a format of
				// {"hostname": tpKeys[0], "zone": tpKeys[1], "region": tpKeys[2]}
				tpKeys := strings.Split(nodeName, "/")
				nodeWrapper.Name(tpKeys[0])
				for i, labelVal := range strings.Split(nodeName, "/") {
					nodeWrapper.Label(labelKeys[i], labelVal)
				}
				nodes[i] = nodeWrapper.Obj()
				fakeFilterRCMap[nodeName] = tt.fakeFilterRC
			}
			snapshot := internalcache.NewSnapshot(tt.initPods, nodes)

			// For each test, register a FakeFilterPlugin along with essential plugins and tt.registerPlugins.
			fakePlugin := tf.FakeFilterPlugin{
				FailedNodeReturnCodeMap: fakeFilterRCMap,
			}
			registeredPlugins := append([]tf.RegisterPluginFunc{
				tf.RegisterFilterPlugin(
					"FakeFilter",
					func(_ context.Context, _ runtime.Object, fh fwk.Handle) (fwk.Plugin, error) {
						return &fakePlugin, nil
					},
				)},
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			)
			registeredPlugins = append(registeredPlugins, tt.registerPlugins...)
			var objs []runtime.Object
			for _, p := range append(tt.testPods, tt.initPods...) {
				objs = append(objs, p)
			}
			for _, n := range nodes {
				objs = append(objs, n)
			}
			informerFactory := informers.NewSharedInformerFactory(clientsetfake.NewClientset(objs...), 0)
			parallelism := parallelize.DefaultParallelism
			if tt.disableParallelism {
				// We need disableParallelism because of the non-deterministic nature
				// of the results of tests that set custom minCandidateNodesPercentage
				// or minCandidateNodesAbsolute. This is only done in a handful of tests.
				parallelism = 1
			}

			logger, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			fwk, err := tf.NewFramework(
				ctx,
				registeredPlugins, "",
				frameworkruntime.WithPodNominator(internalqueue.NewSchedulingQueue(nil, informerFactory)),
				frameworkruntime.WithSnapshotSharedLister(snapshot),
				frameworkruntime.WithMutableSnapshotLister(snapshot),
				frameworkruntime.WithInformerFactory(informerFactory),
				frameworkruntime.WithParallelism(parallelism),
				frameworkruntime.WithLogger(logger),
				frameworkruntime.WithPreemptionManager(func(fh fwk.Handle) fwk.PreemptionManager {
					return preemption.NewPreemptionManager(fh, feature.Features{})
				}),
			)
			if err != nil {
				t.Fatal(err)
			}

			nodeInfos, err := snapshot.NodeInfos().List()
			if err != nil {
				t.Fatal(err)
			}

			if tt.args == nil {
				tt.args = getDefaultDefaultPreemptionArgs()
			}
			pl, err := New(ctx, tt.args, fwk, feature.Features{})
			if err != nil {
				t.Fatal(err)
			}

			// Using 4 as a seed source to test getOffsetAndNumCandidates() deterministically.
			// However, we need to do it after informerFactory.WaitforCacheSync() which might
			// set a seed.
			getOffsetRand = rand.New(rand.NewSource(4)).Int31n
			var prevNumFilterCalled int32
			for cycle, pod := range tt.testPods {
				state := framework.NewCycleState()
				// Some tests rely on PreFilter plugin to compute its CycleState.
				if _, status, _ := fwk.RunPreFilterPlugins(ctx, state, pod); !status.IsSuccess() {
					t.Errorf("cycle %d: Unexpected PreFilter Status: %v", cycle, status)
				}
				offset, numCandidates := pl.GetOffsetAndNumCandidates(int32(len(nodeInfos)))
				got, _, _ := pl.Evaluator.DryRunPreemption(ctx, state, pod, nodeInfos, tt.pdbs, offset, numCandidates)
				// Sort the values (inner victims) and the candidate itself (by its NominatedNodeName).
				for i := range got {
					victims := got[i].Victims().Pods
					sort.Slice(victims, func(i, j int) bool {
						return victims[i].Name < victims[j].Name
					})
				}
				sort.Slice(got, func(i, j int) bool {
					return got[i].Name() < got[j].Name()
				})
				candidates := []candidate{}
				for i := range got {
					candidates = append(candidates, candidate{victims: got[i].Victims(), name: got[i].Name()})
				}
				if fakePlugin.NumFilterCalled-prevNumFilterCalled != tt.expectedNumFilterCalled[cycle] {
					t.Errorf("cycle %d: got NumFilterCalled=%d, want %d", cycle, fakePlugin.NumFilterCalled-prevNumFilterCalled, tt.expectedNumFilterCalled[cycle])
				}
				prevNumFilterCalled = fakePlugin.NumFilterCalled
				if diff := cmp.Diff(tt.expected[cycle], candidates, cmp.AllowUnexported(candidate{})); diff != "" {
					t.Errorf("cycle %d: unexpected candidates (-want, +got): %s", cycle, diff)
				}
			}
		})
	}
}

func TestSelectBestCandidate(t *testing.T) {
	tests := []struct {
		name           string
		registerPlugin tf.RegisterPluginFunc
		nodeNames      []string
		pod            *v1.Pod
		pods           []*v1.Pod
		expected       []string // any of the items is valid
	}{
		{
			name:           "a pod that fits on both nodes when lower priority pods are preempted",
			registerPlugin: tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			nodeNames:      []string{"node1", "node2"},
			pod:            st.MakePod().Name("p").UID("p").Priority(highPriority).Req(largeRes).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("p1").UID("p1").Node("node1").Priority(midPriority).Req(largeRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("p2").UID("p2").Node("node2").Priority(midPriority).Req(largeRes).StartTime(epochTime).Obj(),
			},
			expected: []string{"node1", "node2"},
		},
		{
			name:           "node with min highest priority pod is picked",
			registerPlugin: tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			nodeNames:      []string{"node1", "node2", "node3"},
			pod:            st.MakePod().Name("p").UID("p").Priority(highPriority).Req(veryLargeRes).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("p1.1").UID("p1.1").Node("node1").Priority(midPriority).Req(mediumRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("p1.2").UID("p1.2").Node("node1").Priority(midPriority).Req(largeRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("p2.1").UID("p2.1").Node("node2").Priority(midPriority).Req(mediumRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("p2.2").UID("p2.2").Node("node2").Priority(lowPriority).Req(mediumRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("p3.1").UID("p3.1").Node("node3").Priority(lowPriority).Req(mediumRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("p3.2").UID("p3.2").Node("node3").Priority(lowPriority).Req(mediumRes).StartTime(epochTime).Obj(),
			},
			expected: []string{"node3"},
		},
		{
			name:           "when highest priorities are the same, minimum sum of priorities is picked",
			registerPlugin: tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			nodeNames:      []string{"node1", "node2", "node3"},
			pod:            st.MakePod().Name("p").UID("p").Priority(highPriority).Req(veryLargeRes).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("p1.1").UID("p1.1").Node("node1").Priority(midPriority).Req(mediumRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("p1.2").UID("p1.2").Node("node1").Priority(midPriority).Req(largeRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("p2.1").UID("p2.1").Node("node2").Priority(midPriority).Req(largeRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("p2.2").UID("p2.2").Node("node2").Priority(lowPriority).Req(mediumRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("p3.1").UID("p3.1").Node("node3").Priority(midPriority).Req(mediumRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("p3.2").UID("p3.2").Node("node3").Priority(midPriority).Req(mediumRes).StartTime(epochTime).Obj(),
			},
			expected: []string{"node2"},
		},
		{
			name:           "when highest priority and sum are the same, minimum number of pods is picked",
			registerPlugin: tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			nodeNames:      []string{"node1", "node2", "node3"},
			pod:            st.MakePod().Name("p").UID("p").Priority(highPriority).Req(veryLargeRes).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("p1.1").UID("p1.1").Node("node1").Priority(midPriority).Req(smallRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("p1.2").UID("p1.2").Node("node1").Priority(negPriority).Req(smallRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("p1.3").UID("p1.3").Node("node1").Priority(midPriority).Req(smallRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("p1.4").UID("p1.4").Node("node1").Priority(negPriority).Req(smallRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("p2.1").UID("p2.1").Node("node2").Priority(midPriority).Req(largeRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("p2.2").UID("p2.2").Node("node2").Priority(negPriority).Req(mediumRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("p3.1").UID("p3.1").Node("node3").Priority(midPriority).Req(mediumRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("p3.2").UID("p3.2").Node("node3").Priority(negPriority).Req(smallRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("p3.3").UID("p3.3").Node("node3").Priority(lowPriority).Req(smallRes).StartTime(epochTime).Obj(),
			},
			expected: []string{"node2"},
		},
		{
			// pickOneNodeForPreemption adjusts pod priorities when finding the sum of the victims. This
			// test ensures that the logic works correctly.
			name:           "sum of adjusted priorities is considered",
			registerPlugin: tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			nodeNames:      []string{"node1", "node2", "node3"},
			pod:            st.MakePod().Name("p").UID("p").Priority(highPriority).Req(veryLargeRes).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("p1.1").UID("p1.1").Node("node1").Priority(midPriority).Req(smallRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("p1.2").UID("p1.2").Node("node1").Priority(negPriority).Req(smallRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("p1.3").UID("p1.3").Node("node1").Priority(negPriority).Req(smallRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("p2.1").UID("p2.1").Node("node2").Priority(midPriority).Req(largeRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("p2.2").UID("p2.2").Node("node2").Priority(negPriority).Req(mediumRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("p3.1").UID("p3.1").Node("node3").Priority(midPriority).Req(mediumRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("p3.2").UID("p3.2").Node("node3").Priority(negPriority).Req(smallRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("p3.3").UID("p3.3").Node("node3").Priority(lowPriority).Req(smallRes).StartTime(epochTime).Obj(),
			},
			expected: []string{"node2"},
		},
		{
			name:           "non-overlapping lowest high priority, sum priorities, and number of pods",
			registerPlugin: tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			nodeNames:      []string{"node1", "node2", "node3", "node4"},
			pod:            st.MakePod().Name("p").UID("p").Priority(veryHighPriority).Req(veryLargeRes).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("p1.1").UID("p1.1").Node("node1").Priority(midPriority).Req(smallRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("p1.2").UID("p1.2").Node("node1").Priority(lowPriority).Req(smallRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("p1.3").UID("p1.3").Node("node1").Priority(lowPriority).Req(smallRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("p2.1").UID("p2.1").Node("node2").Priority(highPriority).Req(largeRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("p3.1").UID("p3.1").Node("node3").Priority(midPriority).Req(mediumRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("p3.2").UID("p3.2").Node("node3").Priority(lowPriority).Req(smallRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("p3.3").UID("p3.3").Node("node3").Priority(lowPriority).Req(smallRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("p3.4").UID("p3.4").Node("node3").Priority(lowPriority).Req(mediumRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("p4.1").UID("p4.1").Node("node4").Priority(midPriority).Req(mediumRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("p4.2").UID("p4.2").Node("node4").Priority(midPriority).Req(smallRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("p4.3").UID("p4.3").Node("node4").Priority(midPriority).Req(smallRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("p4.4").UID("p4.4").Node("node4").Priority(negPriority).Req(smallRes).StartTime(epochTime).Obj(),
			},
			expected: []string{"node1"},
		},
		{
			name:           "same priority, same number of victims, different start time for each node's pod",
			registerPlugin: tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			nodeNames:      []string{"node1", "node2", "node3"},
			pod:            st.MakePod().Name("p").UID("p").Priority(highPriority).Req(veryLargeRes).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("p1.1").UID("p1.1").Node("node1").Priority(midPriority).Req(mediumRes).StartTime(epochTime2).Obj(),
				st.MakePod().Name("p1.2").UID("p1.2").Node("node1").Priority(midPriority).Req(mediumRes).StartTime(epochTime2).Obj(),
				st.MakePod().Name("p2.1").UID("p2.1").Node("node2").Priority(midPriority).Req(mediumRes).StartTime(epochTime3).Obj(),
				st.MakePod().Name("p2.2").UID("p2.2").Node("node2").Priority(midPriority).Req(mediumRes).StartTime(epochTime3).Obj(),
				st.MakePod().Name("p3.1").UID("p3.1").Node("node3").Priority(midPriority).Req(mediumRes).StartTime(epochTime1).Obj(),
				st.MakePod().Name("p3.2").UID("p3.2").Node("node3").Priority(midPriority).Req(mediumRes).StartTime(epochTime1).Obj(),
			},
			expected: []string{"node2"},
		},
		{
			name:           "same priority, same number of victims, different start time for all pods",
			registerPlugin: tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			nodeNames:      []string{"node1", "node2", "node3"},
			pod:            st.MakePod().Name("p").UID("p").Priority(highPriority).Req(veryLargeRes).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("p1.1").UID("p1.1").Node("node1").Priority(midPriority).Req(mediumRes).StartTime(epochTime4).Obj(),
				st.MakePod().Name("p1.2").UID("p1.2").Node("node1").Priority(midPriority).Req(mediumRes).StartTime(epochTime2).Obj(),
				st.MakePod().Name("p2.1").UID("p2.1").Node("node2").Priority(midPriority).Req(mediumRes).StartTime(epochTime5).Obj(),
				st.MakePod().Name("p2.2").UID("p2.2").Node("node2").Priority(midPriority).Req(mediumRes).StartTime(epochTime1).Obj(),
				st.MakePod().Name("p3.1").UID("p3.1").Node("node3").Priority(midPriority).Req(mediumRes).StartTime(epochTime3).Obj(),
				st.MakePod().Name("p3.2").UID("p3.2").Node("node3").Priority(midPriority).Req(mediumRes).StartTime(epochTime6).Obj(),
			},
			expected: []string{"node3"},
		},
		{
			name:           "different priority, same number of victims, different start time for all pods",
			registerPlugin: tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			nodeNames:      []string{"node1", "node2", "node3"},
			pod:            st.MakePod().Name("p").UID("p").Priority(highPriority).Req(veryLargeRes).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("p1.1").UID("p1.1").Node("node1").Priority(lowPriority).Req(mediumRes).StartTime(epochTime4).Obj(),
				st.MakePod().Name("p1.2").UID("p1.2").Node("node1").Priority(midPriority).Req(mediumRes).StartTime(epochTime2).Obj(),
				st.MakePod().Name("p2.1").UID("p2.1").Node("node2").Priority(midPriority).Req(mediumRes).StartTime(epochTime6).Obj(),
				st.MakePod().Name("p2.2").UID("p2.2").Node("node2").Priority(lowPriority).Req(mediumRes).StartTime(epochTime1).Obj(),
				st.MakePod().Name("p3.1").UID("p3.1").Node("node3").Priority(lowPriority).Req(mediumRes).StartTime(epochTime3).Obj(),
				st.MakePod().Name("p3.2").UID("p3.2").Node("node3").Priority(midPriority).Req(mediumRes).StartTime(epochTime5).Obj(),
			},
			expected: []string{"node2"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			getOffsetRand = rand.New(rand.NewSource(4)).Int31n
			nodes := make([]*v1.Node, len(tt.nodeNames))
			for i, nodeName := range tt.nodeNames {
				nodes[i] = st.MakeNode().Name(nodeName).Capacity(veryLargeRes).Obj()
			}

			var objs []runtime.Object
			objs = append(objs, tt.pod)
			for _, pod := range tt.pods {
				objs = append(objs, pod)
			}
			cs := clientsetfake.NewClientset(objs...)
			informerFactory := informers.NewSharedInformerFactory(cs, 0)
			snapshot := internalcache.NewSnapshot(tt.pods, nodes)
			logger, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			fwk, err := tf.NewFramework(
				ctx,
				[]tf.RegisterPluginFunc{
					tt.registerPlugin,
					tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
					tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
				},
				"",
				frameworkruntime.WithPodNominator(internalqueue.NewSchedulingQueue(nil, informerFactory)),
				frameworkruntime.WithSnapshotSharedLister(snapshot),
				frameworkruntime.WithMutableSnapshotLister(snapshot),
				frameworkruntime.WithInformerFactory(informerFactory),
				frameworkruntime.WithLogger(logger),
				frameworkruntime.WithPreemptionManager(func(fh fwk.Handle) fwk.PreemptionManager {
					return preemption.NewPreemptionManager(fh, feature.Features{})
				}),
			)
			if err != nil {
				t.Fatal(err)
			}
			nodeInfos, err := fwk.SnapshotSharedLister().NodeInfos().List()
			if err != nil {
				t.Fatal(err)
			}

			state := framework.NewCycleState()
			// Some tests rely on PreFilter plugin to compute its CycleState.
			if _, status, _ := fwk.RunPreFilterPlugins(ctx, state, tt.pod); !status.IsSuccess() {
				t.Errorf("Unexpected PreFilter Status: %v", status)
			}

			pl, err := New(ctx, getDefaultDefaultPreemptionArgs(), fwk, feature.Features{})
			if err != nil {
				t.Fatal(err)
			}
			offset, numCandidates := pl.GetOffsetAndNumCandidates(int32(len(nodeInfos)))
			candidates, _, _ := pl.Evaluator.DryRunPreemption(ctx, state, tt.pod, nodeInfos, nil, offset, numCandidates)
			s := pl.Evaluator.SelectCandidate(ctx, candidates)
			if s == nil || len(s.Name()) == 0 {
				t.Fatalf("expected any node in %v, but candidate is missing", tt.expected)
			}
			found := false
			for _, nodeName := range tt.expected {
				if nodeName == s.Name() {
					found = true
					break
				}
			}
			if !found {
				t.Errorf("expect any node in %v, but got %v", tt.expected, s.Name())
			}
		})
	}
}

func TestCustomSelection(t *testing.T) {
	victimLabelsAreEligible := func(key, val string) IsEligiblePodFunc {
		return func(nodeInfo fwk.NodeInfo, victim preemption.Victim, preemptor *v1.Pod) bool {
			for _, pod := range victim.Pods() {
				pval, ok := pod.GetPod().Labels[key]
				if !ok {
					return false
				}
				if pval != val {
					return false
				}
			}
			return true
		}
	}
	nodeNameIsEligible := func(name string) IsEligiblePodFunc {
		return func(nodeInfo fwk.NodeInfo, victim preemption.Victim, preemptor *v1.Pod) bool {
			return nodeInfo.Node().Name == name
		}
	}
	priorityBelowThresholdCannotPreempt := func(minPreempting int32) IsEligiblePodFunc {
		return func(nodeInfo fwk.NodeInfo, victim preemption.Victim, preemptor *v1.Pod) bool {
			return corev1helpers.PodPriority(preemptor) >= minPreempting
		}
	}
	priorityAboveThresholdCannotBePreempted := func(maxPreemptible int32) IsEligiblePodFunc {
		return func(nodeInfo fwk.NodeInfo, victim preemption.Victim, preemptor *v1.Pod) bool {
			return victim.Priority() <= maxPreemptible
		}
	}

	tests := []struct {
		name               string
		eligiblePods       IsEligiblePodFunc
		nodeNames          []string
		pod                *v1.Pod
		pods               []*v1.Pod
		podGroups          []*v1beta1.PodGroup
		compositePodGroups []*v1beta1.CompositePodGroup
		features           feature.Features
		expected           map[string][]string
	}{
		{
			name:         "filter for matching pod label: high priority",
			eligiblePods: victimLabelsAreEligible("preemptible", "yes"),
			nodeNames:    []string{"node1", "node2", "node3", "node4"},
			pod:          st.MakePod().Name("p1").UID("p1").Priority(highPriority).Req(largeRes).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("v1").UID("v1").Label("preemptible", "no").Node("node1").Priority(midPriority).Req(largeRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v2").UID("v2").Label("preemptible", "yes").Node("node2").Priority(midPriority).Req(largeRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v3").UID("v3").Label("preemptible", "yes").Node("node3").Priority(lowPriority).Req(largeRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v4").UID("v4").Node("node4").Priority(lowPriority).Req(largeRes).StartTime(epochTime).Obj(),
			},
			expected: map[string][]string{"node2": {"v2"}, "node3": {"v3"}},
		},
		{
			name:         "filter for matching pod label: mid priority",
			eligiblePods: victimLabelsAreEligible("preemptible", "yes"),
			nodeNames:    []string{"node1", "node2", "node3", "node4"},
			pod:          st.MakePod().Name("p2").UID("p2").Priority(midPriority).Req(largeRes).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("v1").UID("v1").Label("preemptible", "no").Node("node1").Priority(midPriority).Req(largeRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v2").UID("v2").Label("preemptible", "yes").Node("node2").Priority(midPriority).Req(largeRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v3").UID("v3").Label("preemptible", "yes").Node("node3").Priority(lowPriority).Req(largeRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v4").UID("v4").Node("node4").Priority(lowPriority).Req(largeRes).StartTime(epochTime).Obj(),
			},
			expected: map[string][]string{"node3": {"v3"}},
		},
		{
			name:         "filter for matching pod label: low priority",
			eligiblePods: victimLabelsAreEligible("preemptible", "yes"),
			nodeNames:    []string{"node1", "node2", "node3", "node4"},
			pod:          st.MakePod().Name("p3").UID("p3").Priority(lowPriority).Req(largeRes).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("v1").UID("v1").Label("preemptible", "no").Node("node1").Priority(midPriority).Req(largeRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v2").UID("v2").Label("preemptible", "yes").Node("node2").Priority(midPriority).Req(largeRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v3").UID("v3").Label("preemptible", "yes").Node("node3").Priority(lowPriority).Req(largeRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v4").UID("v4").Node("node4").Priority(lowPriority).Req(largeRes).StartTime(epochTime).Obj(),
			},
			expected: map[string][]string{},
		},
		{
			name:         "filter for matching victim node: high priority",
			eligiblePods: nodeNameIsEligible("node1"),
			nodeNames:    []string{"node1", "node2", "node3"},
			pod:          st.MakePod().Name("p3").UID("p3").Priority(highPriority).Req(largeRes).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("v1").UID("v1").Node("node1").Priority(highPriority).Req(mediumRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v2").UID("v2").Node("node1").Priority(midPriority).Req(smallRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v3").UID("v3").Node("node1").Priority(lowPriority).Req(smallRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v4").UID("v4").Node("node2").Priority(midPriority).Req(largeRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v5").UID("v5").Node("node3").Priority(lowPriority).Req(largeRes).StartTime(epochTime).Obj(),
			},
			expected: map[string][]string{"node1": {"v2", "v3"}},
		},
		{
			name:         "filter for matching victim node: mid priority",
			eligiblePods: nodeNameIsEligible("node1"),
			nodeNames:    []string{"node1", "node2", "node3"},
			pod:          st.MakePod().Name("p3").UID("p3").Priority(midPriority).Req(largeRes).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("v1").UID("v1").Node("node1").Priority(highPriority).Req(smallRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v2").UID("v2").Node("node1").Priority(midPriority).Req(smallRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v3").UID("v3").Node("node1").Priority(lowPriority).Req(smallRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v4").UID("v4").Node("node2").Priority(midPriority).Req(largeRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v5").UID("v5").Node("node3").Priority(lowPriority).Req(largeRes).StartTime(epochTime).Obj(),
			},
			expected: map[string][]string{"node1": {"v3"}},
		},
		{
			name:         "filter for matching victim node: low priority",
			eligiblePods: nodeNameIsEligible("node1"),
			nodeNames:    []string{"node1", "node2", "node3"},
			pod:          st.MakePod().Name("p3").UID("p3").Priority(lowPriority).Req(largeRes).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("v1").UID("v1").Node("node1").Priority(highPriority).Req(smallRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v2").UID("v2").Node("node1").Priority(midPriority).Req(smallRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v3").UID("v3").Node("node1").Priority(lowPriority).Req(smallRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v4").UID("v4").Node("node2").Priority(midPriority).Req(largeRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v5").UID("v5").Node("node3").Priority(lowPriority).Req(largeRes).StartTime(epochTime).Obj(),
			},
			expected: map[string][]string{},
		},
		{
			name:         "only pods at or above specified priority can preempted: high priority",
			eligiblePods: priorityBelowThresholdCannotPreempt(highPriority),
			nodeNames:    []string{"node1", "node2", "node3"},
			pod:          st.MakePod().Name("p1").UID("p1").Priority(highPriority).Req(largeRes).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("v1").UID("v1").Node("node1").Priority(highPriority).Req(largeRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v2").UID("v2").Node("node2").Priority(midPriority).Req(largeRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v3").UID("v3").Node("node3").Priority(lowPriority).Req(largeRes).StartTime(epochTime).Obj(),
			},
			// highPriority can preempt anything, but not other highPriority
			expected: map[string][]string{"node2": {"v2"}, "node3": {"v3"}},
		},
		{
			name:         "only pods at or above specified priority can preempted: mid priority",
			eligiblePods: priorityBelowThresholdCannotPreempt(highPriority),
			nodeNames:    []string{"node1", "node2", "node3"},
			pod:          st.MakePod().Name("p2").UID("p2").Priority(midPriority).Req(largeRes).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("v1").UID("v1").Node("node1").Priority(highPriority).Req(largeRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v2").UID("v2").Node("node2").Priority(midPriority).Req(largeRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v3").UID("v3").Node("node3").Priority(lowPriority).Req(largeRes).StartTime(epochTime).Obj(),
			},
			// midPriority can't preempt anything
			expected: map[string][]string{},
		},
		{
			name:         "only pods at or below specified priority can be preempted: high priority",
			eligiblePods: priorityAboveThresholdCannotBePreempted(midPriority),
			nodeNames:    []string{"node1", "node2", "node3"},
			pod:          st.MakePod().Name("p1").UID("p1").Priority(highPriority).Req(largeRes).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("v1").UID("v1").Node("node1").Priority(highPriority).Req(largeRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v2").UID("v2").Node("node2").Priority(midPriority).Req(largeRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v3").UID("v3").Node("node3").Priority(lowPriority).Req(largeRes).StartTime(epochTime).Obj(),
			},
			// the lowPriority and midPriority pods can be preempted but not the highPriority pod
			expected: map[string][]string{"node2": {"v2"}, "node3": {"v3"}},
		},
		{
			name:         "filter for matching pod group: all affected nodes eligible",
			eligiblePods: victimLabelsAreEligible("preemptible", "yes"),
			nodeNames:    []string{"node1", "node2"},
			pod:          st.MakePod().Name("p1").UID("p1").Namespace(v1.NamespaceDefault).Priority(highPriority).Req(largeRes).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("v1").UID("v1").Namespace(v1.NamespaceDefault).Node("node1").Label("preemptible", "yes").PodGroupName("pg1").Priority(lowPriority).Req(largeRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v2").UID("v2").Namespace(v1.NamespaceDefault).Node("node2").Label("preemptible", "yes").PodGroupName("pg1").Priority(lowPriority).Req(largeRes).StartTime(epochTime).Obj(),
			},
			podGroups: []*v1beta1.PodGroup{
				st.MakePodGroup().Name("pg1").UID("pg1").Namespace(v1.NamespaceDefault).DisruptionModeAll().Obj(),
			},
			features: feature.Features{EnableGenericWorkload: true},
			expected: map[string][]string{"node1": {"v1", "v2"}, "node2": {"v1", "v2"}},
		},
		{
			name:         "filter for matching pod group: one node ineligible rejects entire pod group",
			eligiblePods: nodeNameIsEligible("node1"),
			nodeNames:    []string{"node1", "node2"},
			pod:          st.MakePod().Name("p1").UID("p1").Namespace(v1.NamespaceDefault).Priority(highPriority).Req(largeRes).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("v1").UID("v1").Namespace(v1.NamespaceDefault).Node("node1").PodGroupName("pg1").Priority(lowPriority).Req(smallRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v2").UID("v2").Namespace(v1.NamespaceDefault).Node("node2").PodGroupName("pg1").Priority(lowPriority).Req(smallRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v3").UID("v3").Namespace(v1.NamespaceDefault).Node("node1").Priority(midPriority).Req(largeRes).StartTime(epochTime).Obj(),
			},
			podGroups: []*v1beta1.PodGroup{
				st.MakePodGroup().Name("pg1").UID("pg1").Namespace(v1.NamespaceDefault).DisruptionModeAll().Obj(),
			},
			features: feature.Features{EnableGenericWorkload: true},
			expected: map[string][]string{"node1": {"v3"}},
		},
		{
			name:         "filter for matching composite pod group: all affected nodes eligible",
			eligiblePods: victimLabelsAreEligible("preemptible", "yes"),
			nodeNames:    []string{"node1", "node2"},
			pod:          st.MakePod().Name("p1").UID("p1").Namespace(v1.NamespaceDefault).Priority(highPriority).Req(largeRes).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("v1").UID("v1").Namespace(v1.NamespaceDefault).Node("node1").Label("preemptible", "yes").PodGroupName("pg1").Priority(lowPriority).Req(largeRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v2").UID("v2").Namespace(v1.NamespaceDefault).Node("node2").Label("preemptible", "yes").PodGroupName("pg2").Priority(lowPriority).Req(largeRes).StartTime(epochTime).Obj(),
			},
			podGroups: []*v1beta1.PodGroup{
				st.MakePodGroup().Name("pg1").UID("pg1").Namespace(v1.NamespaceDefault).ParentCompositePodGroup("cpg1").Priority(lowPriority).Obj(),
				st.MakePodGroup().Name("pg2").UID("pg2").Namespace(v1.NamespaceDefault).ParentCompositePodGroup("cpg1").Priority(lowPriority).Obj(),
			},
			compositePodGroups: []*v1beta1.CompositePodGroup{
				st.MakeCompositePodGroup().Name("cpg1").UID("cpg1").Namespace(v1.NamespaceDefault).DisruptionModeAll().Priority(lowPriority).Obj(),
			},
			features: feature.Features{EnableGenericWorkload: true, EnableCompositePodGroup: true},
			expected: map[string][]string{"node1": {"v1", "v2"}, "node2": {"v1", "v2"}},
		},
		{
			name:         "filter for matching composite pod group: one node ineligible rejects entire composite pod group",
			eligiblePods: nodeNameIsEligible("node1"),
			nodeNames:    []string{"node1", "node2"},
			pod:          st.MakePod().Name("p1").UID("p1").Namespace(v1.NamespaceDefault).Priority(highPriority).Req(largeRes).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("v1").UID("v1").Namespace(v1.NamespaceDefault).Node("node1").PodGroupName("pg1").Priority(lowPriority).Req(smallRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v2").UID("v2").Namespace(v1.NamespaceDefault).Node("node2").PodGroupName("pg2").Priority(lowPriority).Req(smallRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v3").UID("v3").Namespace(v1.NamespaceDefault).Node("node1").Priority(midPriority).Req(largeRes).StartTime(epochTime).Obj(),
			},
			podGroups: []*v1beta1.PodGroup{
				st.MakePodGroup().Name("pg1").UID("pg1").Namespace(v1.NamespaceDefault).ParentCompositePodGroup("cpg1").Priority(lowPriority).Obj(),
				st.MakePodGroup().Name("pg2").UID("pg2").Namespace(v1.NamespaceDefault).ParentCompositePodGroup("cpg1").Priority(lowPriority).Obj(),
			},
			compositePodGroups: []*v1beta1.CompositePodGroup{
				st.MakeCompositePodGroup().Name("cpg1").UID("cpg1").Namespace(v1.NamespaceDefault).DisruptionModeAll().Priority(lowPriority).Obj(),
			},
			features: feature.Features{EnableGenericWorkload: true, EnableCompositePodGroup: true},
			expected: map[string][]string{"node1": {"v3"}},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate,
				featuregatetesting.FeatureOverrides{
					features.GenericWorkload:                 tt.features.EnableGenericWorkload,
					features.TopologyAwareWorkloadScheduling: tt.features.EnableCompositePodGroup,
					features.CompositePodGroup:               tt.features.EnableCompositePodGroup,
				})
			nodes := make([]*v1.Node, len(tt.nodeNames))
			for i, nodeName := range tt.nodeNames {
				nodes[i] = st.MakeNode().Name(nodeName).Capacity(veryLargeRes).Obj()
			}

			var objs []runtime.Object
			objs = append(objs, tt.pod)
			for _, pod := range tt.pods {
				objs = append(objs, pod)
			}
			for _, pg := range tt.podGroups {
				objs = append(objs, pg)
			}
			for _, cpg := range tt.compositePodGroups {
				objs = append(objs, cpg)
			}
			for _, node := range nodes {
				objs = append(objs, node)
			}
			cs := clientsetfake.NewClientset(objs...)
			informerFactory := informers.NewSharedInformerFactory(cs, 0)
			_ = informerFactory.Scheduling().V1beta1().PodGroups().Informer()
			_ = informerFactory.Scheduling().V1beta1().CompositePodGroups().Informer()
			logger, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			informerFactory.StartWithContext(ctx)
			informerFactory.WaitForCacheSyncWithContext(ctx)
			cache := internalcache.New(ctx, nil, tt.features.EnableGenericWorkload, tt.features.EnableCompositePodGroup)
			for _, pg := range tt.podGroups {
				cache.AddGenericPodGroup(fwk.NewGenericPodGroup(pg))
			}
			for _, cpg := range tt.compositePodGroups {
				cache.AddGenericPodGroup(fwk.NewGenericCompositePodGroup(cpg))
			}
			snapshot := internalcache.NewTestSnapshotWithPodGroups(tt.pods, nodes, tt.podGroups, tt.compositePodGroups)
			schedFwk, err := tf.NewFramework(
				ctx,
				[]tf.RegisterPluginFunc{
					tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
					tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
					tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
				},
				"",
				frameworkruntime.WithPodNominator(internalqueue.NewSchedulingQueue(nil, informerFactory)),
				frameworkruntime.WithSnapshotSharedLister(snapshot),
				frameworkruntime.WithMutableSnapshotLister(snapshot),
				frameworkruntime.WithInformerFactory(informerFactory),
				frameworkruntime.WithLogger(logger),
				frameworkruntime.WithPodGroupManager(cache),
				frameworkruntime.WithPreemptionManager(func(fh fwk.Handle) fwk.PreemptionManager {
					return preemption.NewPreemptionManager(fh, tt.features)
				}),
			)
			if err != nil {
				t.Fatal(err)
			}

			state := framework.NewCycleState()
			// Some tests rely on PreFilter plugin to compute its CycleState.
			if _, status, _ := schedFwk.RunPreFilterPlugins(ctx, state, tt.pod); !status.IsSuccess() {
				t.Errorf("Unexpected PreFilter Status: %v", status)
			}
			nodeInfos, err := snapshot.NodeInfos().List()
			if err != nil {
				t.Fatal(err)
			}

			pl, err := New(ctx, getDefaultDefaultPreemptionArgs(), schedFwk, tt.features)
			if err != nil {
				t.Fatal(err)
			}
			// Override eligibility logic
			if tt.eligiblePods != nil {
				pl.IsEligiblePod = tt.eligiblePods
			}
			offset, numCandidates := pl.GetOffsetAndNumCandidates(int32(len(nodeInfos)))
			candidates, _, _ := pl.Evaluator.DryRunPreemption(ctx, state, tt.pod, nodeInfos, nil, offset, numCandidates)
			// check that the candidates match what's expected
			if len(tt.expected) != len(candidates) {
				candidateNames := []string{}
				for _, c := range candidates {
					candidateNames = append(candidateNames, c.Name())
				}
				t.Fatalf("expected %d candidates (%+v) but got %d: %+v", len(tt.expected), tt.expected, len(candidates), candidateNames)
			}
			for len(candidates) > 0 {
				selected := pl.Evaluator.SelectCandidate(ctx, candidates)

				expectVictims, ok := tt.expected[selected.Name()]
				if !ok {
					t.Fatalf("got unexpected candidate %+v, when expected is %+v", selected, tt.expected)
				}

				gotVictims := []string{}
				for _, p := range selected.Victims().Pods {
					gotVictims = append(gotVictims, p.Name)
				}
				sort.Strings(gotVictims)
				sort.Strings(expectVictims)
				if diff := cmp.Diff(expectVictims, gotVictims); diff != "" {
					t.Errorf("Unexpected victims on node %s (-want,+got):\n%s", selected.Name(), diff)
				}

				// remove selected from candidates
				notSelected := []fwk.PreemptionCandidate{}
				for _, c := range candidates {
					if c.Name() != selected.Name() {
						notSelected = append(notSelected, c)
					}
				}
				candidates = notSelected
			}
		})
	}
}

func TestCustomOrdering(t *testing.T) {
	isGroup := func(v preemption.Victim) bool {
		return v.Pods()[0].GetPod().Spec.SchedulingGroup != nil
	}
	// Two arbitrary examples of custom selection ordering to check that they behave as expected
	orderByOldestStart := func(pod1, pod2 *v1.Pod) bool {
		return util.GetPodStartTime(pod1).Before(util.GetPodStartTime(pod2))
	}
	orderByOldestStartVictim := func(vi1, vi2 preemption.Victim) bool {

		sort.Slice(vi1.Pods(), func(i, j int) bool {
			return orderByOldestStart(vi1.Pods()[i].GetPod(), vi1.Pods()[j].GetPod())
		})
		sort.Slice(vi2.Pods(), func(i, j int) bool {
			return orderByOldestStart(vi2.Pods()[i].GetPod(), vi2.Pods()[j].GetPod())
		})

		return util.GetPodStartTime(vi1.Pods()[0].GetPod()).Before(util.GetPodStartTime(vi2.Pods()[0].GetPod()))
	}
	orderByPodNameVictim := func(vi1, vi2 preemption.Victim) bool {
		sort.Slice(vi1.Pods(), func(i, j int) bool {
			return vi1.Pods()[i].GetPod().Name < vi1.Pods()[j].GetPod().Name
		})
		sort.Slice(vi2.Pods(), func(i, j int) bool {
			return vi2.Pods()[i].GetPod().Name < vi2.Pods()[j].GetPod().Name
		})
		return vi1.Pods()[0].GetPod().Name < vi2.Pods()[0].GetPod().Name
	}
	orderByStandaloneOverPodGroupVictim := func(vi1, vi2 preemption.Victim) bool {
		sort.Slice(vi1.Pods(), func(i, j int) bool {
			return vi1.Pods()[i].GetPod().Name < vi1.Pods()[j].GetPod().Name
		})
		sort.Slice(vi2.Pods(), func(i, j int) bool {
			return vi2.Pods()[i].GetPod().Name < vi2.Pods()[j].GetPod().Name
		})
		if isGroup(vi1) != isGroup(vi2) {
			return !isGroup(vi1)
		}
		return preemption.MoreImportantVictim(vi1, vi2)
	}
	orderBySmallerPodGroupOverLargerVictim := func(vi1, vi2 preemption.Victim) bool {
		sort.Slice(vi1.Pods(), func(i, j int) bool {
			return vi1.Pods()[i].GetPod().Name < vi1.Pods()[j].GetPod().Name
		})
		sort.Slice(vi2.Pods(), func(i, j int) bool {
			return vi2.Pods()[i].GetPod().Name < vi2.Pods()[j].GetPod().Name
		})
		if isGroup(vi1) && isGroup(vi2) && len(vi1.Pods()) != len(vi2.Pods()) {
			return len(vi1.Pods()) < len(vi2.Pods())
		}
		return preemption.MoreImportantVictim(vi1, vi2)
	}
	orderByPodGroupNameVictim := func(vi1, vi2 preemption.Victim) bool {
		sort.Slice(vi1.Pods(), func(i, j int) bool {
			return vi1.Pods()[i].GetPod().Name < vi1.Pods()[j].GetPod().Name
		})
		sort.Slice(vi2.Pods(), func(i, j int) bool {
			return vi2.Pods()[i].GetPod().Name < vi2.Pods()[j].GetPod().Name
		})
		if isGroup(vi1) && isGroup(vi2) {
			pg1 := vi1.Pods()[0].GetPod().Spec.SchedulingGroup.PodGroupName
			pg2 := vi2.Pods()[0].GetPod().Spec.SchedulingGroup.PodGroupName
			if pg1 != nil && pg2 != nil && *pg1 != *pg2 {
				return *pg1 < *pg2
			}
		}
		return preemption.MoreImportantVictim(vi1, vi2)
	}

	tests := []struct {
		name               string
		orderVictims       MoreImportantVictimFunc
		nodeNames          []string
		preemptor          *v1.Pod
		pods               []*v1.Pod
		podGroups          []*v1beta1.PodGroup
		compositePodGroups []*v1beta1.CompositePodGroup
		features           feature.Features
		expectedPods       []string
	}{
		{
			name:         "select newest pods",
			orderVictims: orderByOldestStartVictim,
			nodeNames:    []string{"node1"},
			preemptor:    st.MakePod().Name("p2").UID("p2").Priority(highPriority).Req(largeRes).Obj(),
			// size victims to require at least two to be preempted
			pods: []*v1.Pod{
				st.MakePod().Name("v1").UID("v1").Node("node1").Priority(lowPriority).Req(mediumRes).StartTime(epochTime2).Obj(),
				st.MakePod().Name("v2").UID("v2").Node("node1").Priority(lowPriority).Req(mediumRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v3").UID("v3").Node("node1").Priority(lowPriority).Req(mediumRes).StartTime(epochTime1).Obj(),
			},
			features: feature.Features{EnableGenericWorkload: true},
			// the two newest pods (v1, v3) are selected; v2 (oldest) is reprieved
			expectedPods: []string{"v3", "v1"},
		},
		{
			name:         "select alphabetically-last pods",
			orderVictims: orderByPodNameVictim,
			nodeNames:    []string{"node1"},
			preemptor:    st.MakePod().Name("p2").UID("p2").Priority(highPriority).Req(largeRes).Obj(),
			// size victims to require at least two to be preempted
			pods: []*v1.Pod{
				st.MakePod().Name("foo").UID("v1").Node("node1").Priority(lowPriority).Req(mediumRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("bar").UID("v2").Node("node1").Priority(lowPriority).Req(mediumRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("baz").UID("v3").Node("node1").Priority(midPriority).Req(mediumRes).StartTime(epochTime).Obj(),
			},
			features: feature.Features{EnableGenericWorkload: true},
			// the last pods in alphabetic order are selected, despite one with higher priority
			expectedPods: []string{"baz", "foo"},
		},
		{
			name:         "select pod group over standalone pod due to custom ordering",
			orderVictims: orderByStandaloneOverPodGroupVictim,
			nodeNames:    []string{"node1"},
			preemptor:    st.MakePod().Name("p2").UID("p2").Namespace(v1.NamespaceDefault).Priority(highPriority).Req(largeRes).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("v1").UID("v1").Namespace(v1.NamespaceDefault).Node("node1").Priority(lowPriority).Req(mediumRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v2").UID("v2").Namespace(v1.NamespaceDefault).Node("node1").PodGroupName("pg1").Priority(lowPriority).Req(smallRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v3").UID("v3").Namespace(v1.NamespaceDefault).Node("node1").PodGroupName("pg1").Priority(lowPriority).Req(smallRes).StartTime(epochTime).Obj(),
			},
			podGroups: []*v1beta1.PodGroup{
				st.MakePodGroup().Name("pg1").UID("pg1").Namespace(v1.NamespaceDefault).DisruptionModeAll().Obj(),
			},
			features: feature.Features{EnableGenericWorkload: true},
			// v1 (standalone) is reprieved because it is more important than pg1 in this custom ordering; pg1 pods (v2, v3) are selected
			expectedPods: []string{"v2", "v3"},
		},
		{
			name:         "select larger pod group over smaller pod group due to custom ordering",
			orderVictims: orderBySmallerPodGroupOverLargerVictim,
			nodeNames:    []string{"node1"},
			preemptor:    st.MakePod().Name("p2").UID("p2").Namespace(v1.NamespaceDefault).Priority(highPriority).Req(largeRes).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("v1").UID("v1").Namespace(v1.NamespaceDefault).Node("node1").PodGroupName("pg-small").Priority(lowPriority).Req(smallRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v2").UID("v2").Namespace(v1.NamespaceDefault).Node("node1").PodGroupName("pg-large").Priority(lowPriority).Req(smallRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v3").UID("v3").Namespace(v1.NamespaceDefault).Node("node1").PodGroupName("pg-large").Priority(lowPriority).Req(smallRes).StartTime(epochTime).Obj(),
			},
			podGroups: []*v1beta1.PodGroup{
				st.MakePodGroup().Name("pg-small").UID("pg-small").Namespace(v1.NamespaceDefault).DisruptionModeAll().Obj(),
				st.MakePodGroup().Name("pg-large").UID("pg-large").Namespace(v1.NamespaceDefault).DisruptionModeAll().Obj(),
			},
			features: feature.Features{EnableGenericWorkload: true},
			// pg-small is reprieved because smaller groups are more important in this custom ordering; pg-large pods (v2, v3) are selected
			expectedPods: []string{"v2", "v3"},
		},
		{
			name:         "select pod group by name alphabetically due to custom ordering",
			orderVictims: orderByPodGroupNameVictim,
			nodeNames:    []string{"node1"},
			preemptor:    st.MakePod().Name("p2").UID("p2").Namespace(v1.NamespaceDefault).Priority(highPriority).Req(largeRes).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("v1").UID("v1").Namespace(v1.NamespaceDefault).Node("node1").PodGroupName("pg-a").Priority(lowPriority).Req(mediumRes).StartTime(epochTime1).Obj(),
				st.MakePod().Name("v2").UID("v2").Namespace(v1.NamespaceDefault).Node("node1").PodGroupName("pg-z").Priority(lowPriority).Req(mediumRes).StartTime(epochTime).Obj(),
			},
			podGroups: []*v1beta1.PodGroup{
				st.MakePodGroup().Name("pg-a").UID("pg-a").Namespace(v1.NamespaceDefault).DisruptionModeAll().Obj(),
				st.MakePodGroup().Name("pg-z").UID("pg-z").Namespace(v1.NamespaceDefault).DisruptionModeAll().Obj(),
			},
			features: feature.Features{EnableGenericWorkload: true},
			// pg-a is reprieved because it is alphabetically earlier; pg-z pod (v2) is selected
			expectedPods: []string{"v2"},
		},
		{
			name:         "select composite pod group over standalone pod due to custom ordering",
			orderVictims: orderByStandaloneOverPodGroupVictim,
			nodeNames:    []string{"node1"},
			preemptor:    st.MakePod().Name("p2").UID("p2").Namespace(v1.NamespaceDefault).Priority(highPriority).Req(largeRes).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("v1").UID("v1").Namespace(v1.NamespaceDefault).Node("node1").Priority(lowPriority).Req(mediumRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v2").UID("v2").Namespace(v1.NamespaceDefault).Node("node1").PodGroupName("pg1").Priority(lowPriority).Req(smallRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v3").UID("v3").Namespace(v1.NamespaceDefault).Node("node1").PodGroupName("pg2").Priority(lowPriority).Req(smallRes).StartTime(epochTime).Obj(),
			},
			podGroups: []*v1beta1.PodGroup{
				st.MakePodGroup().Name("pg1").UID("pg1").Namespace(v1.NamespaceDefault).ParentCompositePodGroup("cpg1").Priority(lowPriority).Obj(),
				st.MakePodGroup().Name("pg2").UID("pg2").Namespace(v1.NamespaceDefault).ParentCompositePodGroup("cpg1").Priority(lowPriority).Obj(),
			},
			compositePodGroups: []*v1beta1.CompositePodGroup{
				st.MakeCompositePodGroup().Name("cpg1").UID("cpg1").Namespace(v1.NamespaceDefault).DisruptionModeAll().Priority(lowPriority).Obj(),
			},
			features:     feature.Features{EnableGenericWorkload: true, EnableCompositePodGroup: true},
			expectedPods: []string{"v2", "v3"},
		},
		{
			name:         "select larger composite pod group over smaller composite pod group due to custom ordering",
			orderVictims: orderBySmallerPodGroupOverLargerVictim,
			nodeNames:    []string{"node1"},
			preemptor:    st.MakePod().Name("p2").UID("p2").Namespace(v1.NamespaceDefault).Priority(highPriority).Req(largeRes).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("v1").UID("v1").Namespace(v1.NamespaceDefault).Node("node1").PodGroupName("pg-small").Priority(lowPriority).Req(smallRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v2").UID("v2").Namespace(v1.NamespaceDefault).Node("node1").PodGroupName("pg-large1").Priority(lowPriority).Req(smallRes).StartTime(epochTime).Obj(),
				st.MakePod().Name("v3").UID("v3").Namespace(v1.NamespaceDefault).Node("node1").PodGroupName("pg-large2").Priority(lowPriority).Req(smallRes).StartTime(epochTime).Obj(),
			},
			podGroups: []*v1beta1.PodGroup{
				st.MakePodGroup().Name("pg-small").UID("pg-small").Namespace(v1.NamespaceDefault).ParentCompositePodGroup("cpg-small").Priority(lowPriority).Obj(),
				st.MakePodGroup().Name("pg-large1").UID("pg-large1").Namespace(v1.NamespaceDefault).ParentCompositePodGroup("cpg-large").Priority(lowPriority).Obj(),
				st.MakePodGroup().Name("pg-large2").UID("pg-large2").Namespace(v1.NamespaceDefault).ParentCompositePodGroup("cpg-large").Priority(lowPriority).Obj(),
			},
			compositePodGroups: []*v1beta1.CompositePodGroup{
				st.MakeCompositePodGroup().Name("cpg-small").UID("cpg-small").Namespace(v1.NamespaceDefault).DisruptionModeAll().Priority(lowPriority).Obj(),
				st.MakeCompositePodGroup().Name("cpg-large").UID("cpg-large").Namespace(v1.NamespaceDefault).DisruptionModeAll().Priority(lowPriority).Obj(),
			},
			features:     feature.Features{EnableGenericWorkload: true, EnableCompositePodGroup: true},
			expectedPods: []string{"v2", "v3"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate,
				featuregatetesting.FeatureOverrides{
					features.GenericWorkload:                 tt.features.EnableGenericWorkload,
					features.TopologyAwareWorkloadScheduling: tt.features.EnableCompositePodGroup,
					features.CompositePodGroup:               tt.features.EnableCompositePodGroup,
				})
			logger, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			nodes := make([]*v1.Node, len(tt.nodeNames))
			for i, nodeName := range tt.nodeNames {
				nodes[i] = st.MakeNode().Name(nodeName).Capacity(veryLargeRes).Obj()
			}

			var objs []runtime.Object
			objs = append(objs, tt.preemptor)
			for _, pod := range tt.pods {
				objs = append(objs, pod)
			}
			for _, pg := range tt.podGroups {
				objs = append(objs, pg)
			}
			for _, cpg := range tt.compositePodGroups {
				objs = append(objs, cpg)
			}
			cs := clientsetfake.NewClientset(objs...)
			informerFactory := informers.NewSharedInformerFactory(cs, 0)
			_ = informerFactory.Scheduling().V1beta1().PodGroups().Informer()
			_ = informerFactory.Scheduling().V1beta1().CompositePodGroups().Informer()
			informerFactory.StartWithContext(ctx)
			informerFactory.WaitForCacheSyncWithContext(ctx)
			snapshot := internalcache.NewTestSnapshotWithPodGroups(tt.pods, nodes, tt.podGroups, tt.compositePodGroups)

			cache := internalcache.New(ctx, nil, tt.features.EnableGenericWorkload, tt.features.EnableCompositePodGroup)
			for _, pg := range tt.podGroups {
				cache.AddGenericPodGroup(fwk.NewGenericPodGroup(pg))
			}
			for _, cpg := range tt.compositePodGroups {
				cache.AddGenericPodGroup(fwk.NewGenericCompositePodGroup(cpg))
			}

			fwk, err := tf.NewFramework(
				ctx,
				[]tf.RegisterPluginFunc{
					tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
					tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
					tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
				},
				"",
				frameworkruntime.WithPodNominator(internalqueue.NewSchedulingQueue(nil, informerFactory)),
				frameworkruntime.WithSnapshotSharedLister(snapshot),
				frameworkruntime.WithMutableSnapshotLister(snapshot),
				frameworkruntime.WithInformerFactory(informerFactory),
				frameworkruntime.WithLogger(logger),
				frameworkruntime.WithPodGroupManager(cache),
				frameworkruntime.WithPreemptionManager(func(fh fwk.Handle) fwk.PreemptionManager {
					return preemption.NewPreemptionManager(fh, tt.features)
				}),
			)
			if err != nil {
				t.Fatal(err)
			}

			state := framework.NewCycleState()
			// Some tests rely on PreFilter plugin to compute its CycleState.
			if _, status, _ := fwk.RunPreFilterPlugins(ctx, state, tt.preemptor); !status.IsSuccess() {
				t.Errorf("Unexpected PreFilter Status: %v", status)
			}
			nodeInfos, err := snapshot.NodeInfos().List()
			if err != nil {
				t.Fatal(err)
			}

			pl, err := New(ctx, getDefaultDefaultPreemptionArgs(), fwk, tt.features)
			if err != nil {
				t.Fatal(err)
			}
			// Override ordering logic
			if tt.orderVictims != nil {
				pl.MoreImportantVictim = tt.orderVictims
			}
			offset, numCandidates := pl.GetOffsetAndNumCandidates(int32(len(nodeInfos)))
			candidates, _, _ := pl.Evaluator.DryRunPreemption(ctx, state, tt.preemptor, nodeInfos, nil, offset, numCandidates)
			if len(candidates) != 1 {
				t.Fatalf("expected exactly one node but got %+v", candidates)
			}
			podNames := []string{}
			for _, p := range candidates[0].Victims().Pods {
				podNames = append(podNames, p.Name)
			}
			// For PodGroups / CompositePodGroups, the order of pods within a group is indeterminate due to map iteration in ScheduledPods().
			// For standalone pods, MoreImportantVictim establishes a deterministic order that must be preserved.
			if len(tt.podGroups) > 0 || len(tt.compositePodGroups) > 0 {
				sort.Strings(podNames)
				sort.Strings(tt.expectedPods)
			}
			if diff := cmp.Diff(tt.expectedPods, podNames); diff != "" {
				t.Errorf("expect pods %+v, but got pods %+v", tt.expectedPods, podNames)
			}
		})
	}
}

func TestPodEligibleToPreemptOthers(t *testing.T) {
	tests := []struct {
		name                string
		pod                 *v1.Pod
		pods                []*v1.Pod
		podGroups           []*v1beta1.PodGroup
		compositePodGroups  []*v1beta1.CompositePodGroup
		nodes               []string
		features            feature.Features
		nominatedNodeStatus *fwk.Status
		// nominationExtensions, if set, is enabled as a plugin with framework.VictimExtensions.
		nominationExtensions *tf.FakeNominationExtensionsPlugin
		expected             bool
		expectedReason       string
		expectedCalls        []string
	}{
		{
			name:                "Pod with nominated node",
			pod:                 st.MakePod().Name("p_with_nominated_node").UID("p").Priority(highPriority).NominatedNodeName("node1").Obj(),
			pods:                []*v1.Pod{st.MakePod().Name("p1").UID("p1").Priority(lowPriority).Node("node1").Terminating().Obj()},
			nodes:               []string{"node1"},
			nominatedNodeStatus: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, tainttoleration.ErrReasonNotMatch),
			expected:            true,
		},
		{
			name:                "Pod without nominated node",
			pod:                 st.MakePod().Name("p_without_nominated_node").UID("p").Priority(highPriority).Obj(),
			pods:                []*v1.Pod{},
			nodes:               []string{},
			nominatedNodeStatus: nil,
			expected:            true,
		},
		{
			name:                "Pod with 'PreemptNever' preemption policy",
			pod:                 st.MakePod().Name("p_with_preempt_never_policy").UID("p").Priority(highPriority).PreemptionPolicy(v1.PreemptNever).Obj(),
			pods:                []*v1.Pod{},
			nodes:               []string{},
			nominatedNodeStatus: nil,
			expected:            false,
		},
		{
			name: "preemption victim pod terminating, as indicated by the dedicated DisruptionTarget condition",
			pod:  st.MakePod().Name("p_with_nominated_node").UID("p").Priority(highPriority).NominatedNodeName("node1").Obj(),
			pods: []*v1.Pod{st.MakePod().Name("p1").UID("p1").Priority(lowPriority).Node("node1").Terminating().
				Condition(v1.DisruptionTarget, v1.ConditionTrue, v1.PodReasonPreemptionByScheduler).Obj()},
			nodes:    []string{"node1"},
			expected: false,
		},
		{
			name: "pod terminating by preemption on the nominated node with higher priority than the preemptor",
			pod:  st.MakePod().Name("p_with_nominated_node").UID("p").Priority(highPriority).NominatedNodeName("node1").Obj(),
			pods: []*v1.Pod{st.MakePod().Name("p1").UID("p1").Priority(veryHighPriority).Node("node1").Terminating().
				Condition(v1.DisruptionTarget, v1.ConditionTrue, v1.PodReasonPreemptionByScheduler).Obj()},
			nodes:    []string{"node1"},
			expected: true,
		},
		{
			name: "pod terminating by preemption on the nominated node with the same priority as the preemptor",
			pod:  st.MakePod().Name("p_with_nominated_node").UID("p").Priority(highPriority).NominatedNodeName("node1").Obj(),
			pods: []*v1.Pod{st.MakePod().Name("p1").UID("p1").Priority(highPriority).Node("node1").Terminating().
				Condition(v1.DisruptionTarget, v1.ConditionTrue, v1.PodReasonPreemptionByScheduler).Obj()},
			nodes:    []string{"node1"},
			expected: true,
		},
		{
			name:     "non-victim Pods terminating",
			pod:      st.MakePod().Name("p_with_nominated_node").UID("p").Priority(highPriority).NominatedNodeName("node1").Obj(),
			pods:     []*v1.Pod{st.MakePod().Name("p1").UID("p1").Priority(lowPriority).Node("node1").Terminating().Obj()},
			nodes:    []string{"node1"},
			expected: true,
		},
		{
			name: "Preemptor with SchedulingGroup, terminating victim is judged by its own priority, which matches its PodGroup's",
			pod:  st.MakePod().Name("p").UID("p").Namespace("ns1").Priority(highPriority).PodGroupName("pg1").NominatedNodeName("node1").Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("v1").UID("v1").Namespace("ns2").Node("node1").Priority(lowPriority).PodGroupName("pg1").Terminating().
					Condition(v1.DisruptionTarget, v1.ConditionTrue, v1.PodReasonPreemptionByScheduler).Obj(),
			},
			podGroups: []*v1beta1.PodGroup{
				st.MakePodGroup().Name("pg1").UID("pg1").Namespace("ns2").Priority(lowPriority).Obj(),
			},
			nodes:    []string{"node1"},
			features: feature.Features{EnableGenericWorkload: true},
			expected: false,
		},
		{
			name: "deferred resize pod: lower-priority preemption victim terminating on assigned node",
			pod: st.MakePod().Name("p").UID("p").Node("node1").Priority(highPriority).
				Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("v1").UID("v1").Node("node1").Priority(lowPriority).Terminating().
					Condition(v1.DisruptionTarget, v1.ConditionTrue, v1.PodReasonPreemptionByScheduler).Obj(),
			},
			nodes:    []string{"node1"},
			features: feature.Features{EnableInPlacePodVerticalScalingSchedulerPreemption: true},
			expected: false,
		},
		{
			name: "deferred resize pod: higher-priority pod terminating by preemption on assigned node",
			pod: st.MakePod().Name("p").UID("p").Node("node1").Priority(midPriority).
				Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("v1").UID("v1").Node("node1").Priority(highPriority).Terminating().
					Condition(v1.DisruptionTarget, v1.ConditionTrue, v1.PodReasonPreemptionByScheduler).Obj(),
			},
			nodes:    []string{"node1"},
			features: feature.Features{EnableInPlacePodVerticalScalingSchedulerPreemption: true},
			expected: true,
		},
		{
			name: "deferred resize pod: lower-priority pod terminating for non-preemption reason on assigned node",
			pod: st.MakePod().Name("p").UID("p").Node("node1").Priority(highPriority).
				Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("v1").UID("v1").Node("node1").Priority(lowPriority).Terminating().Obj(),
			},
			nodes:    []string{"node1"},
			features: feature.Features{EnableInPlacePodVerticalScalingSchedulerPreemption: true},
			expected: true,
		},
		{
			name: "deferred resize pod: no terminating pods on assigned node",
			pod: st.MakePod().Name("p").UID("p").Node("node1").Priority(highPriority).
				Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("v1").UID("v1").Node("node1").Priority(lowPriority).Obj(),
			},
			nodes:    []string{"node1"},
			features: feature.Features{EnableInPlacePodVerticalScalingSchedulerPreemption: true},
			expected: true,
		},
		{
			name: "deferred resize pod with stale nominatedNodeName: checks assigned node instead of nominated node",
			pod: st.MakePod().Name("p").UID("p").Node("node1").NominatedNodeName("node2").Priority(highPriority).
				Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("v1").UID("v1").Node("node1").Priority(lowPriority).Terminating().
					Condition(v1.DisruptionTarget, v1.ConditionTrue, v1.PodReasonPreemptionByScheduler).Obj(),
			},
			nodes:               []string{"node1", "node2"},
			nominatedNodeStatus: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, "pod assigned to different node"),
			features:            feature.Features{EnableInPlacePodVerticalScalingSchedulerPreemption: true},
			expected:            false,
		},
		{
			name:                 "VictimExtensions not eligible with nominated node",
			pod:                  st.MakePod().Name("p").UID("p").Priority(highPriority).NominatedNodeName("node1").Obj(),
			nodes:                []string{"node1"},
			features:             feature.Features{EnableDRAPreemption: true},
			nominatedNodeStatus:  fwk.NewStatus(fwk.Unschedulable),
			nominationExtensions: &tf.FakeNominationExtensionsPlugin{NotEligibleReason: "still reclaiming"},
			expected:             false,
			expectedReason:       "still reclaiming",
			expectedCalls:        []string{"PodEligibleToPreempt p node1"},
		},
		{
			name:                 "VictimExtensions not eligible without nominated node",
			pod:                  st.MakePod().Name("p").UID("p").Priority(highPriority).Obj(),
			features:             feature.Features{EnableDRAPreemption: true},
			nominationExtensions: &tf.FakeNominationExtensionsPlugin{NotEligibleReason: "still reclaiming"},
			expected:             false,
			expectedReason:       "still reclaiming",
			expectedCalls:        []string{"PodEligibleToPreempt p "},
		},
		{
			name:                 "VictimExtensions eligible",
			pod:                  st.MakePod().Name("p").UID("p").Priority(highPriority).NominatedNodeName("node1").Obj(),
			nodes:                []string{"node1"},
			features:             feature.Features{EnableDRAPreemption: true},
			nominatedNodeStatus:  fwk.NewStatus(fwk.Unschedulable),
			nominationExtensions: &tf.FakeNominationExtensionsPlugin{},
			expected:             true,
			expectedCalls:        []string{"PodEligibleToPreempt p node1"},
		},
		{
			name:                 "VictimExtensions not asked when the nominated node is unresolvable",
			pod:                  st.MakePod().Name("p").UID("p").Priority(highPriority).NominatedNodeName("node1").Obj(),
			nodes:                []string{"node1"},
			features:             feature.Features{EnableDRAPreemption: true},
			nominatedNodeStatus:  fwk.NewStatus(fwk.UnschedulableAndUnresolvable),
			nominationExtensions: &tf.FakeNominationExtensionsPlugin{NotEligibleReason: "still reclaiming"},
			expected:             true,
		},
		{
			name:                 "VictimExtensions not asked with DRAPreemption disabled",
			pod:                  st.MakePod().Name("p").UID("p").Priority(highPriority).NominatedNodeName("node1").Obj(),
			nodes:                []string{"node1"},
			nominatedNodeStatus:  fwk.NewStatus(fwk.Unschedulable),
			nominationExtensions: &tf.FakeNominationExtensionsPlugin{NotEligibleReason: "still reclaiming"},
			expected:             true,
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate,
				featuregatetesting.FeatureOverrides{
					features.GenericWorkload:                              test.features.EnableGenericWorkload,
					features.TopologyAwareWorkloadScheduling:              test.features.EnableCompositePodGroup,
					features.CompositePodGroup:                            test.features.EnableCompositePodGroup,
					features.InPlacePodVerticalScalingSchedulerPreemption: test.features.EnableInPlacePodVerticalScalingSchedulerPreemption,
					features.DRAPreemption:                                test.features.EnableDRAPreemption,
				})
			logger, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			var nodes []*v1.Node
			for _, n := range test.nodes {
				nodes = append(nodes, st.MakeNode().Name(n).Obj())
			}
			var objs []runtime.Object
			objs = append(objs, test.pod)
			for _, pod := range test.pods {
				objs = append(objs, pod)
			}
			for _, pg := range test.podGroups {
				objs = append(objs, pg)
			}
			for _, cpg := range test.compositePodGroups {
				objs = append(objs, cpg)
			}
			cs := clientsetfake.NewClientset(objs...)
			informerFactory := informers.NewSharedInformerFactory(cs, 0)
			_ = informerFactory.Scheduling().V1beta1().PodGroups().Informer()
			_ = informerFactory.Scheduling().V1beta1().CompositePodGroups().Informer()
			informerFactory.StartWithContext(ctx)
			informerFactory.WaitForCacheSyncWithContext(ctx)
			registeredPlugins := []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			}
			if test.nominationExtensions != nil {
				registeredPlugins = append(registeredPlugins,
					tf.RegisterPreFilterPlugin(test.nominationExtensions.Name(), tf.NewFakeNominationExtensionsPlugin(test.nominationExtensions)))
			}
			cache := internalcache.New(ctx, nil, test.features.EnableGenericWorkload, test.features.EnableCompositePodGroup)
			for _, pg := range test.podGroups {
				cache.AddGenericPodGroup(fwk.NewGenericPodGroup(pg))
			}
			for _, cpg := range test.compositePodGroups {
				cache.AddGenericPodGroup(fwk.NewGenericCompositePodGroup(cpg))
			}
			snapshot := internalcache.NewTestSnapshotWithPodGroups(test.pods, nodes, test.podGroups, test.compositePodGroups)
			f, err := tf.NewFramework(ctx, registeredPlugins, "",
				frameworkruntime.WithSnapshotSharedLister(snapshot),
				frameworkruntime.WithMutableSnapshotLister(snapshot),
				frameworkruntime.WithClientSet(cs),
				frameworkruntime.WithInformerFactory(informerFactory),
				frameworkruntime.WithLogger(logger),
				frameworkruntime.WithPodGroupManager(cache),
				frameworkruntime.WithPreemptionManager(func(fh fwk.Handle) fwk.PreemptionManager {
					return preemption.NewPreemptionManager(fh, test.features)
				}),
			)
			if err != nil {
				t.Fatal(err)
			}
			pl, err := New(ctx, getDefaultDefaultPreemptionArgs(), f, test.features)
			if err != nil {
				t.Fatal(err)
			}
			got, reason := pl.PodEligibleToPreemptOthers(ctx, test.pod, test.nominatedNodeStatus)
			if got != test.expected {
				t.Errorf("expected %t, got %t for pod: %s", test.expected, got, test.pod.Name)
			}
			if test.expectedReason != "" && reason != test.expectedReason {
				t.Errorf("expected reason %q, got %q", test.expectedReason, reason)
			}
			if test.nominationExtensions != nil {
				if diff := cmp.Diff(test.expectedCalls, test.nominationExtensions.Calls()); diff != "" {
					t.Errorf("unexpected VictimExtensions calls (-want, +got):\n%s", diff)
				}
			}
		})
	}
}

func TestPreempt(t *testing.T) {
	metrics.Register()
	tests := []struct {
		name           string
		preemptor      *v1.Pod
		pods           []*v1.Pod
		extenders      []*tf.FakeExtender
		nodeNames      []string
		registerPlugin tf.RegisterPluginFunc
		want           *fwk.PostFilterResult
		expectedPods   []string // list of preempted pods
	}{
		{
			name:      "basic preemption logic",
			preemptor: st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Priority(highPriority).Req(veryLargeRes).PreemptionPolicy(v1.PreemptLowerPriority).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("p1.1").UID("p1.1").Node("node1").Priority(lowPriority).Req(smallRes).Obj(),
				st.MakePod().Name("p1.2").UID("p1.2").Node("node1").Priority(lowPriority).Req(smallRes).Obj(),
				st.MakePod().Name("p2.1").UID("p2.1").Node("node2").Priority(highPriority).Req(largeRes).Obj(),
				st.MakePod().Name("p3.1").UID("p3.1").Node("node3").Priority(midPriority).Req(mediumRes).Obj(),
			},
			nodeNames:      []string{"node1", "node2", "node3"},
			registerPlugin: tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			want:           framework.NewPostFilterResultWithNominatedNode("node1"),
			expectedPods:   []string{"p1.1", "p1.2"},
		},
		{
			name: "preemption for topology spread constraints",
			preemptor: st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Label("foo", "").Priority(highPriority).
				SpreadConstraint(1, "zone", v1.DoNotSchedule, st.MakeLabelSelector().Exists("foo").Obj(), nil, nil, nil, nil).
				SpreadConstraint(1, "hostname", v1.DoNotSchedule, st.MakeLabelSelector().Exists("foo").Obj(), nil, nil, nil, nil).
				Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("p-a1").UID("p-a1").Namespace(v1.NamespaceDefault).Node("node-a").Label("foo", "").Priority(highPriority).Obj(),
				st.MakePod().Name("p-a2").UID("p-a2").Namespace(v1.NamespaceDefault).Node("node-a").Label("foo", "").Priority(highPriority).Obj(),
				st.MakePod().Name("p-b1").UID("p-b1").Namespace(v1.NamespaceDefault).Node("node-b").Label("foo", "").Priority(lowPriority).Obj(),
				st.MakePod().Name("p-x1").UID("p-x1").Namespace(v1.NamespaceDefault).Node("node-x").Label("foo", "").Priority(highPriority).Obj(),
				st.MakePod().Name("p-x2").UID("p-x2").Namespace(v1.NamespaceDefault).Node("node-x").Label("foo", "").Priority(highPriority).Obj(),
			},
			nodeNames:      []string{"node-a/zone1", "node-b/zone1", "node-x/zone2"},
			registerPlugin: tf.RegisterPluginAsExtensions(podtopologyspread.Name, podTopologySpreadFunc, "PreFilter", "Filter"),
			want:           framework.NewPostFilterResultWithNominatedNode("node-b"),
			expectedPods:   []string{"p-b1"},
		},
		{
			name:      "Scheduler extenders allow only node1, otherwise node3 would have been chosen",
			preemptor: st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Priority(highPriority).Req(veryLargeRes).PreemptionPolicy(v1.PreemptLowerPriority).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("p1.1").UID("p1.1").Namespace(v1.NamespaceDefault).Node("node1").Priority(midPriority).Req(smallRes).Obj(),
				st.MakePod().Name("p1.2").UID("p1.2").Namespace(v1.NamespaceDefault).Node("node1").Priority(lowPriority).Req(smallRes).Obj(),
				st.MakePod().Name("p2.1").UID("p2.1").Namespace(v1.NamespaceDefault).Node("node3").Priority(midPriority).Req(largeRes).Obj(),
			},
			nodeNames: []string{"node1", "node2", "node3"},
			extenders: []*tf.FakeExtender{
				{
					ExtenderName: "FakeExtender1",
					Predicates:   []tf.FitPredicate{tf.TruePredicateExtender},
				},
				{
					ExtenderName: "FakeExtender2",
					Predicates:   []tf.FitPredicate{tf.Node1PredicateExtender},
				},
			},
			registerPlugin: tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			want:           framework.NewPostFilterResultWithNominatedNode("node1"),
			expectedPods:   []string{"p1.1", "p1.2"},
		},
		{
			name:      "Scheduler extenders do not allow any preemption",
			preemptor: st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Priority(highPriority).Req(veryLargeRes).PreemptionPolicy(v1.PreemptLowerPriority).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("p1.1").UID("p1.1").Namespace(v1.NamespaceDefault).Node("node1").Priority(midPriority).Req(smallRes).Obj(),
				st.MakePod().Name("p1.2").UID("p1.2").Namespace(v1.NamespaceDefault).Node("node1").Priority(lowPriority).Req(smallRes).Obj(),
				st.MakePod().Name("p2.1").UID("p2.1").Namespace(v1.NamespaceDefault).Node("node2").Priority(midPriority).Req(largeRes).Obj(),
			},
			nodeNames: []string{"node1", "node2", "node3"},
			extenders: []*tf.FakeExtender{
				{
					ExtenderName: "FakeExtender1",
					Predicates:   []tf.FitPredicate{tf.FalsePredicateExtender},
				},
			},
			registerPlugin: tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			want:           nil,
			expectedPods:   []string{},
		},
		{
			name:      "Scheduler extenders do not allow any preemption but plugins allow",
			preemptor: st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Priority(highPriority).Req(smallRes).PreemptionPolicy(v1.PreemptLowerPriority).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("p1.1").UID("p1.1").Namespace(v1.NamespaceDefault).Node("node1").Priority(midPriority).Req(smallRes).Obj(),
			},
			nodeNames: []string{"node1"},
			extenders: []*tf.FakeExtender{
				{
					ExtenderName: "FakeExtender1",
					Predicates:   []tf.FitPredicate{tf.FalsePredicateExtender},
				},
			},
			registerPlugin: tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			want:           nil,
			expectedPods:   []string{},
		},
		{
			name:      "in-tree filters fit without victims but extender ProcessPreemption still preempts",
			preemptor: st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Priority(highPriority).Req(smallRes).PreemptionPolicy(v1.PreemptLowerPriority).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("p1.1").UID("p1.1").Namespace(v1.NamespaceDefault).Node("node1").Priority(midPriority).Req(smallRes).Obj(),
			},
			nodeNames: []string{"node1"},
			extenders: []*tf.FakeExtender{
				{
					ExtenderName:     "FakeExtender1",
					NodeCacheCapable: true,
					Predicates:       []tf.FitPredicate{tf.OccupiedNodePredicateExtender},
				},
			},
			registerPlugin: tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			want:           framework.NewPostFilterResultWithNominatedNode("node1"),
			expectedPods:   []string{"p1.1"},
		},
		{
			name:      "One scheduler extender allows only node1, the other returns error but ignorable. Only node1 would be chosen",
			preemptor: st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Priority(highPriority).Req(veryLargeRes).PreemptionPolicy(v1.PreemptLowerPriority).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("p1.1").UID("p1.1").Namespace(v1.NamespaceDefault).Node("node1").Priority(midPriority).Req(smallRes).Obj(),
				st.MakePod().Name("p1.2").UID("p1.2").Namespace(v1.NamespaceDefault).Node("node1").Priority(lowPriority).Req(smallRes).Obj(),
				st.MakePod().Name("p2.1").UID("p2.1").Namespace(v1.NamespaceDefault).Node("node2").Priority(midPriority).Req(largeRes).Obj(),
			},
			nodeNames: []string{"node1", "node2", "node3"},
			extenders: []*tf.FakeExtender{
				{
					Predicates:   []tf.FitPredicate{tf.ErrorPredicateExtender},
					Ignorable:    true,
					ExtenderName: "FakeExtender1",
				},
				{
					Predicates:   []tf.FitPredicate{tf.Node1PredicateExtender},
					ExtenderName: "FakeExtender2",
				},
			},
			registerPlugin: tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			want:           framework.NewPostFilterResultWithNominatedNode("node1"),
			expectedPods:   []string{"p1.1", "p1.2"},
		},
		{
			name:      "One scheduler extender allows only node1, but it is not interested in given pod, otherwise node1 would have been chosen",
			preemptor: st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Priority(highPriority).Req(veryLargeRes).PreemptionPolicy(v1.PreemptLowerPriority).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("p1.1").UID("p1.1").Namespace(v1.NamespaceDefault).Node("node1").Priority(midPriority).Req(smallRes).Obj(),
				st.MakePod().Name("p1.2").UID("p1.2").Namespace(v1.NamespaceDefault).Node("node1").Priority(lowPriority).Req(smallRes).Obj(),
				st.MakePod().Name("p2.1").UID("p2.1").Namespace(v1.NamespaceDefault).Node("node2").Priority(midPriority).Req(largeRes).Obj(),
			},
			nodeNames: []string{"node1", "node2"},
			extenders: []*tf.FakeExtender{
				{
					ExtenderName: "FakeExtender1",
					Predicates:   []tf.FitPredicate{tf.Node1PredicateExtender},
					UnInterested: true,
				},
				{
					ExtenderName: "FakeExtender2",
					Predicates:   []tf.FitPredicate{tf.TruePredicateExtender},
				},
			},
			registerPlugin: tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			// sum of priorities of all victims on node1 is larger than node2, node2 is chosen.
			want:         framework.NewPostFilterResultWithNominatedNode("node2"),
			expectedPods: []string{"p2.1"},
		},
		{
			name:      "no preempting in pod",
			preemptor: st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Priority(highPriority).Req(veryLargeRes).PreemptionPolicy(v1.PreemptNever).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("p1.1").UID("p1.1").Namespace(v1.NamespaceDefault).Node("node1").Priority(lowPriority).Req(smallRes).Obj(),
				st.MakePod().Name("p1.2").UID("p1.2").Namespace(v1.NamespaceDefault).Node("node1").Priority(lowPriority).Req(smallRes).Obj(),
				st.MakePod().Name("p2.1").UID("p2.1").Namespace(v1.NamespaceDefault).Node("node2").Priority(highPriority).Req(largeRes).Obj(),
				st.MakePod().Name("p3.1").UID("p3.1").Namespace(v1.NamespaceDefault).Node("node3").Priority(midPriority).Req(mediumRes).Obj(),
			},
			nodeNames:      []string{"node1", "node2", "node3"},
			registerPlugin: tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			want:           nil,
			expectedPods:   nil,
		},
		{
			name:      "PreemptionPolicy is nil",
			preemptor: st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Priority(highPriority).Req(veryLargeRes).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("p1.1").UID("p1.1").Namespace(v1.NamespaceDefault).Node("node1").Priority(lowPriority).Req(smallRes).Obj(),
				st.MakePod().Name("p1.2").UID("p1.2").Namespace(v1.NamespaceDefault).Node("node1").Priority(lowPriority).Req(smallRes).Obj(),
				st.MakePod().Name("p2.1").UID("p2.1").Namespace(v1.NamespaceDefault).Node("node2").Priority(highPriority).Req(largeRes).Obj(),
				st.MakePod().Name("p3.1").UID("p3.1").Namespace(v1.NamespaceDefault).Node("node3").Priority(midPriority).Req(mediumRes).Obj(),
			},
			nodeNames:      []string{"node1", "node2", "node3"},
			registerPlugin: tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			want:           framework.NewPostFilterResultWithNominatedNode("node1"),
			expectedPods:   []string{"p1.1", "p1.2"},
		},
	}

	labelKeys := []string{"hostname", "zone", "region"}
	for _, asyncPreemptionEnabled := range []bool{true, false} {
		for _, asyncAPICallsEnabled := range []bool{true, false} {
			for _, test := range tests {
				t.Run(fmt.Sprintf("%s (Async preemption enabled: %v, Async API calls enabled: %v)", test.name, asyncPreemptionEnabled, asyncAPICallsEnabled), func(t *testing.T) {
					featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.SchedulerAsyncPreemption, asyncPreemptionEnabled)
					client := clientsetfake.NewClientset()
					informerFactory := informers.NewSharedInformerFactory(client, 0)
					podInformer := informerFactory.Core().V1().Pods().Informer()
					testPreemptor := test.preemptor.DeepCopy()
					var testPods []*v1.Pod
					for _, pod := range test.pods {
						testPods = append(testPods, pod.DeepCopy())
					}

					if err := podInformer.GetStore().Add(testPreemptor); err != nil {
						t.Fatalf("Failed to add test pod %s: %v", testPreemptor.Name, err)
					}
					for i := range testPods {
						if err := podInformer.GetStore().Add(testPods[i]); err != nil {
							t.Fatalf("Failed to add test pod %s: %v", testPods[i], err)
						}
					}

					// Need to protect deletedPodNames and patchedPodNames to prevent DATA RACE panic.
					var mu sync.RWMutex
					deletedPodNames := sets.New[string]()
					patchedPodNames := sets.New[string]()
					patchedPods := []*v1.Pod{}
					client.PrependReactor("patch", "pods", func(action clienttesting.Action) (bool, runtime.Object, error) {
						patchAction := action.(clienttesting.PatchAction)
						podName := patchAction.GetName()
						namespace := patchAction.GetNamespace()
						patch := patchAction.GetPatch()
						pod, err := informerFactory.Core().V1().Pods().Lister().Pods(namespace).Get(podName)
						if err != nil {
							t.Fatalf("Failed to get the original pod %s/%s before patching: %v\n", namespace, podName, err)
						}
						marshalledPod, err := json.Marshal(pod)
						if err != nil {
							t.Fatalf("Failed to marshal the original pod %s/%s: %v", namespace, podName, err)
						}
						updated, err := strategicpatch.StrategicMergePatch(marshalledPod, patch, v1.Pod{})
						if err != nil {
							t.Fatalf("Failed to apply strategic merge patch %q on pod %#v: %v", patch, marshalledPod, err)
						}
						updatedPod := &v1.Pod{}
						if err := json.Unmarshal(updated, updatedPod); err != nil {
							t.Fatalf("Failed to unmarshal updated pod %q: %v", updated, err)
						}
						patchedPods = append(patchedPods, updatedPod)
						mu.Lock()
						defer mu.Unlock()
						patchedPodNames.Insert(podName)
						return true, nil, nil
					})
					client.PrependReactor("delete", "pods", func(action clienttesting.Action) (bool, runtime.Object, error) {
						mu.Lock()
						defer mu.Unlock()
						deletedPodNames.Insert(action.(clienttesting.DeleteAction).GetName())
						return true, nil, nil
					})

					logger, ctx := ktesting.NewTestContext(t)
					ctx, cancel := context.WithCancel(ctx)
					defer cancel()

					waitingPods := frameworkruntime.NewWaitingPodsMap()

					var apiDispatcher *apidispatcher.APIDispatcher
					if asyncAPICallsEnabled {
						apiDispatcher = apidispatcher.New(client, 16, apicalls.Relevances)
						apiDispatcher.Run(logger)
						defer apiDispatcher.Close()
					}

					cache := internalcache.New(ctx, apiDispatcher, false, false)
					for _, pod := range testPods {
						if err := cache.AddPod(logger, pod.DeepCopy()); err != nil {
							t.Fatalf("Failed to add pod %s: %v", pod.Name, err)
						}
					}
					cachedNodeInfoMap := map[string]*framework.NodeInfo{}
					nodes := make([]*v1.Node, len(test.nodeNames))
					for i, name := range test.nodeNames {
						node := st.MakeNode().Name(name).Capacity(veryLargeRes).Obj()
						// Split node name by '/' to form labels in a format of
						// {"hostname": node.Name[0], "zone": node.Name[1], "region": node.Name[2]}
						node.Labels = make(map[string]string)
						for i, label := range strings.Split(node.Name, "/") {
							node.Labels[labelKeys[i]] = label
						}
						node.Name = node.Labels["hostname"]
						t.Logf("node is added: %v. labels: %#v", node.Name, node.Labels)
						cache.AddNode(logger, node)
						nodes[i] = node

						// Set nodeInfo to extenders to mock extenders' cache for preemption.
						cachedNodeInfo := framework.NewNodeInfo()
						cachedNodeInfo.SetNode(node)
						cachedNodeInfoMap[node.Name] = cachedNodeInfo
					}
					for _, pod := range testPods {
						if ni, ok := cachedNodeInfoMap[pod.Spec.NodeName]; ok {
							ni.AddPod(pod)
						}
					}
					var extenders []fwk.Extender
					for _, extender := range test.extenders {
						// Set nodeInfoMap as extenders cached node information.
						extender.CachedNodeNameToInfo = cachedNodeInfoMap
						extenders = append(extenders, extender)
					}
					snapshot := internalcache.NewSnapshot(testPods, nodes)
					schedFramework, err := tf.NewFramework(
						ctx,
						[]tf.RegisterPluginFunc{
							test.registerPlugin,
							tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
							tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
						},
						"",
						frameworkruntime.WithClientSet(client),
						frameworkruntime.WithAPIDispatcher(apiDispatcher),
						frameworkruntime.WithEventRecorder(&events.FakeRecorder{}),
						frameworkruntime.WithExtenders(extenders),
						frameworkruntime.WithPodNominator(internalqueue.NewSchedulingQueue(nil, informerFactory)),
						frameworkruntime.WithSnapshotSharedLister(snapshot),
						frameworkruntime.WithMutableSnapshotLister(snapshot),
						frameworkruntime.WithInformerFactory(informerFactory),
						frameworkruntime.WithWaitingPods(waitingPods),
						frameworkruntime.WithPodsInPreBind(frameworkruntime.NewPodsInPreBindMap()),
						frameworkruntime.WithLogger(logger),
						frameworkruntime.WithPodActivator(&fakePodActivator{}),
						frameworkruntime.WithPreemptionManager(func(fh fwk.Handle) fwk.PreemptionManager {
							return preemption.NewPreemptionManager(fh, feature.NewSchedulerFeaturesFromGates(utilfeature.DefaultFeatureGate))
						}),
					)
					if err != nil {
						t.Fatal(err)
					}
					if asyncAPICallsEnabled {
						schedFramework.SetAPICacher(apicache.New(nil, cache))
					}

					cycleState := framework.NewCycleState()
					if _, s, _ := schedFramework.RunPreFilterPlugins(ctx, cycleState, testPreemptor); !s.IsSuccess() {
						t.Errorf("Unexpected preFilterStatus: %v", s)
					}

					// Call preempt and check the expected results.
					features := feature.Features{
						EnableAsyncPreemption: asyncPreemptionEnabled,
					}
					pl, err := New(ctx, getDefaultDefaultPreemptionArgs(), schedFramework, features)
					if err != nil {
						t.Fatal(err)
					}

					// so that these nodes are eligible for preemption, we set their status
					// to Unschedulable.

					nodeToStatusMap := framework.NewDefaultNodeToStatus()
					for _, n := range nodes {
						nodeToStatusMap.Set(n.Name, fwk.NewStatus(fwk.Unschedulable))
					}
					res, status := pl.Evaluator.Preempt(ctx, cycleState, test.preemptor, nodeToStatusMap)
					if !status.IsSuccess() && !status.IsRejected() {
						t.Errorf("unexpected error in preemption: %v", status.AsError())
					}
					if diff := cmp.Diff(test.want, res); diff != "" {
						t.Errorf("Unexpected status (-want, +got):\n%s", diff)
					}

					if asyncPreemptionEnabled {
						// Wait for the pod to be deleted.
						if err := wait.PollUntilContextTimeout(ctx, time.Millisecond*200, wait.ForeverTestTimeout, false, func(ctx context.Context) (bool, error) {
							mu.RLock()
							defer mu.RUnlock()
							return len(deletedPodNames) == len(test.expectedPods), nil
						}); err != nil {
							t.Errorf("expected %v pods to be deleted, got %v.", len(test.expectedPods), len(deletedPodNames))
						}
					} else {
						mu.RLock()
						// If async preemption is disabled, the pod should be deleted immediately.
						if len(deletedPodNames) != len(test.expectedPods) {
							t.Errorf("expected %v pods to be deleted, got %v.", len(test.expectedPods), len(deletedPodNames))
						}
						mu.RUnlock()
					}

					mu.RLock()
					if diff := cmp.Diff(sets.List(patchedPodNames), sets.List(deletedPodNames)); diff != "" {
						t.Errorf("unexpected difference in the set of patched and deleted pods: %s", diff)
					}

					// Make sure that the DisruptionTarget condition has been added to the pod status
					for _, patchedPod := range patchedPods {
						expectedPodCondition := &v1.PodCondition{
							Type:    v1.DisruptionTarget,
							Status:  v1.ConditionTrue,
							Reason:  v1.PodReasonPreemptionByScheduler,
							Message: fmt.Sprintf("%s: preempting to accommodate a higher priority pod", patchedPod.Spec.SchedulerName),
						}

						_, condition := apipod.GetPodCondition(&patchedPod.Status, v1.DisruptionTarget)
						if diff := cmp.Diff(condition, expectedPodCondition, cmpopts.IgnoreFields(v1.PodCondition{}, "LastTransitionTime")); diff != "" {
							t.Fatalf("unexpected difference in the pod %q DisruptionTarget condition: %s", patchedPod.Name, diff)
						}
					}

					for victimName := range deletedPodNames {
						found := false
						for _, expPod := range test.expectedPods {
							if expPod == victimName {
								found = true
								break
							}
						}
						if !found {
							t.Errorf("pod %v is not expected to be a victim.", victimName)
						}
					}

					if res != nil && res.NominatingInfo != nil {
						test.preemptor.Status.NominatedNodeName = res.NominatedNodeName
					}
					// Manually set the deleted Pods' deletionTimestamp to non-nil.
					for _, pod := range testPods {
						if deletedPodNames.Has(pod.Name) {
							now := metav1.Now()
							pod.DeletionTimestamp = &now
							deletedPodNames.Delete(pod.Name)
						}
					}
					mu.RUnlock()

					// Call preempt again and make sure it doesn't preempt any more pods.
					res, status = pl.Evaluator.Preempt(ctx, framework.NewCycleState(), test.preemptor, framework.NewDefaultNodeToStatus())
					if !status.IsSuccess() && !status.IsRejected() {
						t.Errorf("unexpected error in preemption: %v", status.AsError())
					}
					if res != nil && res.NominatingInfo != nil && len(deletedPodNames) > 0 {
						t.Errorf("didn't expect any more preemption. Node %v is selected for preemption.", res.NominatedNodeName)
					}
				})
			}
		}
	}
}

// TestPreemptNominatedInMemory checks that with the DRAPreemption feature
// gate, preemption treats a pod as nominated to the node which the scheduler
// nominated it to in memory, whatever the informer shows: the pod must not
// preempt again while its victims are terminating on that node, but may
// preempt once the scheduler cleared that nomination, and plugins with
// VictimExtensions get asked about that node. Without the gate, only the pod
// object counts.
func TestPreemptNominatedInMemory(t *testing.T) {
	terminatingVictim := st.MakePod().Name("v").UID("v").Namespace(v1.NamespaceDefault).Node("node1").Priority(lowPriority).Req(largeRes).
		Terminating().Condition(v1.DisruptionTarget, v1.ConditionTrue, v1.PodReasonPreemptionByScheduler).Obj()
	runningVictim := st.MakePod().Name("v").UID("v").Namespace(v1.NamespaceDefault).Node("node1").Priority(lowPriority).Req(largeRes).Obj()
	const notEligible = "not eligible due to a terminating pod on the nominated node."

	for _, tc := range []struct {
		name          string
		draPreemption bool
		// podNominatedNodeName is what the informer shows for the preemptor.
		podNominatedNodeName string
		// nominations is what the scheduler set in memory, in this order.
		nominations []string
		// victimRunning means that the victim of the earlier preemption on
		// node1 is not terminating yet.
		victimRunning bool
		// notEligibleReason is what the plugin with VictimExtensions
		// reports, eligible if empty.
		notEligibleReason string
		// wantMessage is why the pod must not preempt, empty if it may.
		wantMessage string
		wantCalls   []string
	}{
		{
			name:          "nominated-in-memory",
			draPreemption: true,
			nominations:   []string{"node1"},
			wantMessage:   notEligible,
		},
		{
			name:        "nominated-in-memory-without-DRAPreemption",
			nominations: []string{"node1"},
		},
		{
			name:                 "cleared-in-memory",
			draPreemption:        true,
			podNominatedNodeName: "node1",
			nominations:          []string{"node1", ""},
			// Plugins get the cleared nomination in memory, not node1, and
			// learn about the victim, which is terminating already.
			wantCalls: []string{"PodEligibleToPreempt default/p ", "AssumeVictim default/v"},
		},
		{
			name:                 "cleared-in-memory-without-DRAPreemption",
			podNominatedNodeName: "node1",
			nominations:          []string{"node1", ""},
			wantMessage:          notEligible,
		},
		{
			name:              "victim-extensions-not-eligible",
			draPreemption:     true,
			nominations:       []string{"node1"},
			victimRunning:     true,
			notEligibleReason: "still reclaiming",
			wantMessage:       "still reclaiming",
			wantCalls:         []string{"PodEligibleToPreempt default/p node1"},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
				features.SchedulerAsyncPreemption: false,
				features.DRAPreemption:            tc.draPreemption,
			})
			logger, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			victim := terminatingVictim
			if tc.victimRunning {
				victim = runningVictim
			}
			nominationExtensions := &tf.FakeNominationExtensionsPlugin{NotEligibleReason: tc.notEligibleReason}
			preemptor := st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Priority(highPriority).Req(veryLargeRes).
				NominatedNodeName(tc.podNominatedNodeName).Obj()
			test := newPreemptOnNodeTest(ctx, t, clientsetfake.NewClientset(victim.DeepCopy()), preemptor, victim,
				tf.RegisterPreFilterPlugin(nominationExtensions.Name(), tf.NewFakeNominationExtensionsPlugin(nominationExtensions)))
			preemptorInfo, err := framework.NewPodInfo(preemptor)
			if err != nil {
				t.Fatal(err)
			}
			for _, nodeName := range tc.nominations {
				test.queue.AddNominatedPod(logger, preemptorInfo, &fwk.NominatingInfo{NominatingMode: fwk.ModeOverride, NominatedNodeName: nodeName})
			}

			_, status := test.plugin.Evaluator.Preempt(ctx, test.cycleState, preemptor, test.nodeToStatus)
			if tc.wantMessage == "" {
				if !status.IsSuccess() {
					t.Errorf("Unexpected preemption status: %v", status)
				}
			} else if status.Code() != fwk.Unschedulable || status.Message() != tc.wantMessage {
				t.Errorf("Unexpected preemption status: %v, want Unschedulable with %q", status, tc.wantMessage)
			}
			if diff := cmp.Diff(tc.wantCalls, nominationExtensions.Calls()); diff != "" {
				t.Errorf("Unexpected calls (-want, +got):\n%s", diff)
			}
		})
	}
}

// preemptOnNodeTest is what a test needs to let a pod preempt on a single
// node through DefaultPreemption.
type preemptOnNodeTest struct {
	plugin *DefaultPreemption
	// queue is the PodNominator of the framework.
	queue internalqueue.SchedulingQueue
	// cycleState is the CycleState of the preemptor after PreFilter.
	cycleState fwk.CycleState
	// nodeToStatus reports the node as Unschedulable.
	nodeToStatus *framework.NodeToStatus
}

// newPreemptOnNodeTest returns DefaultPreemption for preemptor in a cluster
// with node1, which runs victim. Both pods are in the pod informer. plugins
// are registered in addition to the plugins which every test needs. Feature
// gates must be set before calling it.
func newPreemptOnNodeTest(ctx context.Context, t *testing.T, client *clientsetfake.Clientset, preemptor, victim *v1.Pod, plugins ...tf.RegisterPluginFunc) *preemptOnNodeTest {
	t.Helper()

	informerFactory := informers.NewSharedInformerFactory(client, 0)
	podInformer := informerFactory.Core().V1().Pods().Informer()
	for _, pod := range []*v1.Pod{preemptor, victim} {
		if err := podInformer.GetStore().Add(pod.DeepCopy()); err != nil {
			t.Fatal(err)
		}
	}

	node := st.MakeNode().Name("node1").Capacity(veryLargeRes).Obj()
	snapshot := internalcache.NewSnapshot([]*v1.Pod{victim}, []*v1.Node{node})
	queue := internalqueue.NewSchedulingQueue(nil, informerFactory)
	schedFramework, err := tf.NewFramework(ctx,
		append([]tf.RegisterPluginFunc{
			tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
			tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
		}, plugins...),
		"",
		frameworkruntime.WithClientSet(client),
		frameworkruntime.WithEventRecorder(&events.FakeRecorder{}),
		frameworkruntime.WithPodNominator(queue),
		frameworkruntime.WithSnapshotSharedLister(snapshot),
		frameworkruntime.WithMutableSnapshotLister(snapshot),
		frameworkruntime.WithInformerFactory(informerFactory),
		frameworkruntime.WithWaitingPods(frameworkruntime.NewWaitingPodsMap()),
		frameworkruntime.WithPodsInPreBind(frameworkruntime.NewPodsInPreBindMap()),
		frameworkruntime.WithLogger(klog.FromContext(ctx)),
		frameworkruntime.WithPodActivator(&fakePodActivator{}),
		frameworkruntime.WithPreemptionManager(func(fh fwk.Handle) fwk.PreemptionManager {
			return preemption.NewPreemptionManager(fh, feature.NewSchedulerFeaturesFromGates(utilfeature.DefaultFeatureGate))
		}),
	)
	if err != nil {
		t.Fatal(err)
	}
	cycleState := framework.NewCycleState()
	if _, s, _ := schedFramework.RunPreFilterPlugins(ctx, cycleState, preemptor); !s.IsSuccess() {
		t.Fatalf("Unexpected PreFilter status: %v", s)
	}
	pl, err := New(ctx, getDefaultDefaultPreemptionArgs(), schedFramework, feature.NewSchedulerFeaturesFromGates(utilfeature.DefaultFeatureGate))
	if err != nil {
		t.Fatal(err)
	}
	nodeToStatus := framework.NewDefaultNodeToStatus()
	nodeToStatus.Set(node.Name, fwk.NewStatus(fwk.Unschedulable))
	return &preemptOnNodeTest{plugin: pl, queue: queue, cycleState: cycleState, nodeToStatus: nodeToStatus}
}

// TestPodEligibleToPreemptOthersNominatedInMemory checks that with the
// DRAPreemption feature gate, PodEligibleToPreemptOthers uses the node that
// the pod is nominated to in memory also when it is called directly with a
// pod object that does not show the nomination.
func TestPodEligibleToPreemptOthersNominatedInMemory(t *testing.T) {
	victim := st.MakePod().Name("v").UID("v").Namespace(v1.NamespaceDefault).Node("node1").Priority(lowPriority).Req(largeRes).
		Terminating().Condition(v1.DisruptionTarget, v1.ConditionTrue, v1.PodReasonPreemptionByScheduler).Obj()
	preemptor := st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Priority(highPriority).Req(veryLargeRes).Obj()

	for _, draPreemption := range []bool{false, true} {
		t.Run(fmt.Sprintf("DRAPreemption=%v", draPreemption), func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DRAPreemption, draPreemption)
			logger, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			test := newPreemptOnNodeTest(ctx, t, clientsetfake.NewClientset(victim.DeepCopy()), preemptor, victim)
			preemptorInfo, err := framework.NewPodInfo(preemptor)
			if err != nil {
				t.Fatal(err)
			}
			test.queue.AddNominatedPod(logger, preemptorInfo, &fwk.NominatingInfo{NominatingMode: fwk.ModeOverride, NominatedNodeName: "node1"})

			// The victim of the earlier preemption is terminating on node1.
			// Without the feature gate, the pod object has no nominated node.
			eligible, _ := test.plugin.PodEligibleToPreemptOthers(ctx, preemptor, test.nodeToStatus.Get("node1"))
			if eligible == draPreemption {
				t.Errorf("Pod eligible to preempt: got %v, want %v", eligible, !draPreemption)
			}
		})
	}
}

type fakePodActivator struct {
}

func (f *fakePodActivator) Activate(logger klog.Logger, pods map[string]*v1.Pod) {}

// TestPreemptVictimExtensions checks that preemption asks plugins with
// VictimExtensions whether the pod may preempt and reports victims once
// their deletion succeeded, but not when it failed. Preparing the nomination
// is up to the framework, once PostFilter nominated the pod.
func TestPreemptVictimExtensions(t *testing.T) {
	metrics.Register()
	preemptor := st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Priority(highPriority).Req(veryLargeRes).Obj()
	victim := st.MakePod().Name("v").UID("v").Namespace(v1.NamespaceDefault).Node("node1").Priority(lowPriority).Req(largeRes).Obj()
	eligibleCall := "PodEligibleToPreempt default/p "
	assumeCall := "AssumeVictim default/v"

	for _, tc := range []struct {
		name            string
		asyncPreemption bool
		deleteErr       error
		wantCalls       []string
	}{
		{
			name:      "sync",
			wantCalls: []string{eligibleCall, assumeCall},
		},
		{
			name:      "sync-failure",
			deleteErr: errors.New("injected delete error"),
			wantCalls: []string{eligibleCall},
		},
		{
			name:            "async",
			asyncPreemption: true,
			wantCalls:       []string{eligibleCall, assumeCall},
		},
		{
			name:            "async-failure",
			asyncPreemption: true,
			deleteErr:       errors.New("injected delete error"),
			wantCalls:       []string{eligibleCall},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
				features.SchedulerAsyncPreemption: tc.asyncPreemption,
				features.DRAPreemption:            true,
			})
			_, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			nominationExtensions := &tf.FakeNominationExtensionsPlugin{}
			client := clientsetfake.NewClientset()
			client.PrependReactor("patch", "pods", func(action clienttesting.Action) (bool, runtime.Object, error) {
				return true, nil, nil
			})
			deleted := make(chan []string, 1)
			client.PrependReactor("delete", "pods", func(action clienttesting.Action) (bool, runtime.Object, error) {
				deleted <- nominationExtensions.Calls()
				return true, nil, tc.deleteErr
			})
			test := newPreemptOnNodeTest(ctx, t, client, preemptor, victim,
				tf.RegisterPreFilterPlugin(nominationExtensions.Name(), tf.NewFakeNominationExtensionsPlugin(nominationExtensions)))

			if _, status := test.plugin.Evaluator.Preempt(ctx, test.cycleState, preemptor, test.nodeToStatus); status.Code() == fwk.Error && tc.deleteErr == nil {
				t.Fatalf("Unexpected preemption error: %v", status.AsError())
			}

			select {
			case callsAtDeletion := <-deleted:
				if diff := cmp.Diff([]string{eligibleCall}, callsAtDeletion); diff != "" {
					t.Errorf("Unexpected calls when the victim got deleted (-want, +got):\n%s", diff)
				}
			case <-time.After(wait.ForeverTestTimeout):
				t.Fatal("victim was not deleted")
			}
			// The victim stays in the informer, so the asynchronous
			// preemption is running until its goroutine is done.
			if err := wait.PollUntilContextTimeout(ctx, 10*time.Millisecond, wait.ForeverTestTimeout, true /* immediate */, func(context.Context) (bool, error) {
				return !test.plugin.Executor.IsPodRunningPreemption(preemptor.UID), nil
			}); err != nil {
				t.Errorf("Waiting for the end of the preemption: %v", err)
			}
			if diff := cmp.Diff(tc.wantCalls, nominationExtensions.Calls()); diff != "" {
				t.Errorf("Unexpected calls (-want, +got):\n%s", diff)
			}
		})
	}
}

type mockProposedAssignment struct {
	nodeName   string
	podInfo    fwk.PodInfo
	cycleState fwk.CycleState
}

func (pa *mockProposedAssignment) GetNodeName() string {
	return pa.nodeName
}

func (pa *mockProposedAssignment) GetPod() *v1.Pod {
	return pa.podInfo.GetPod()
}

func (pa *mockProposedAssignment) GetPodInfo() fwk.PodInfo {
	return pa.podInfo
}

func (pa *mockProposedAssignment) GetCycleState() fwk.CycleState {
	return pa.cycleState
}

func TestSelectVictimsOnNode(t *testing.T) {
	tests := []struct {
		name                       string
		nodeNames                  []string
		mainNode                   string
		initPods                   []*v1.Pod
		preemptor                  *v1.Pod
		pdbs                       []*policy.PodDisruptionBudget
		podGroups                  []*v1beta1.PodGroup
		registerPlugins            []tf.RegisterPluginFunc
		features                   feature.Features
		expectedPods               sets.Set[string]
		expectedNumViolatingVictim int
		expectedStatus             *fwk.Status
	}{
		{
			name:      "Basic: Preempt single lower priority pod",
			nodeNames: []string{"node1"},
			mainNode:  "node1",
			initPods: []*v1.Pod{
				st.MakePod().Name("victim").UID("v1").Node("node1").Priority(lowPriority).Req(largeRes).Obj(),
			},
			preemptor:                  st.MakePod().Name("p").UID("p").Priority(highPriority).Req(largeRes).Obj(),
			expectedPods:               sets.New("victim"),
			expectedNumViolatingVictim: 0,
		},
		{
			name:      "Priority: Prefer lower priority victim",
			nodeNames: []string{"node1"},
			mainNode:  "node1",
			initPods: []*v1.Pod{
				st.MakePod().Name("high-prio").UID("v3").Node("node1").Priority(highPriority).Req(smallRes).Obj(),
				st.MakePod().Name("mid-prio").UID("v2").Node("node1").Priority(midPriority).Req(smallRes).Obj(),
				st.MakePod().Name("low-prio").UID("v1").Node("node1").Priority(lowPriority).Req(smallRes).Obj(),
			},
			preemptor:                  st.MakePod().Name("p").UID("p").Priority(highPriority).Req(largeRes).Obj(),
			expectedPods:               sets.New("low-prio"),
			expectedNumViolatingVictim: 0,
		},
		{
			// Repro for kubernetes/kubernetes#141227: two same-priority victims on one node,
			// either one sufficient for the preemptor. movable-early can reschedule on node2;
			// pinned-late (nodeSelector hostname=node1) cannot. Age decides today, so the later
			// pinned pod is preempted and its replacement can never start on its only node.
			name:      "#141227 repro: later pinned victim is preempted although an earlier movable victim exists",
			nodeNames: []string{"node1", "node2"},
			mainNode:  "node1",
			initPods: []*v1.Pod{
				st.MakePod().Name("movable-early").UID("m1").Node("node1").Priority(midPriority).Req(mediumRes).StartTime(epochTime1).Obj(),
				st.MakePod().Name("pinned-late").UID("p1").Node("node1").Priority(midPriority).Req(mediumRes).StartTime(epochTime2).NodeSelector(map[string]string{"hostname": "node1"}).Obj(),
			},
			preemptor:    st.MakePod().Name("p").UID("p").Priority(highPriority).Req(largeRes).Obj(),
			expectedPods: sets.New("movable-early"),
		},
		{
			// #141227 control: when both victims can reschedule elsewhere, recoverability
			// cannot tell them apart and the age tie-break is preserved.
			name:      "#141227 control: both movable - age tie-break preserved",
			nodeNames: []string{"node1", "node2"},
			mainNode:  "node1",
			initPods: []*v1.Pod{
				st.MakePod().Name("movable-early").UID("m1").Node("node1").Priority(midPriority).Req(mediumRes).StartTime(epochTime1).Obj(),
				st.MakePod().Name("movable-late").UID("m2").Node("node1").Priority(midPriority).Req(mediumRes).StartTime(epochTime2).Obj(),
			},
			preemptor:    st.MakePod().Name("p").UID("p").Priority(highPriority).Req(largeRes).Obj(),
			expectedPods: sets.New("movable-late"),
		},
		{
			// #141227 control: when neither victim can reschedule elsewhere, evicting
			// either one leaves a stuck replacement, so the age tie-break is preserved.
			name:      "#141227 control: both pinned - age tie-break preserved",
			nodeNames: []string{"node1", "node2"},
			mainNode:  "node1",
			initPods: []*v1.Pod{
				st.MakePod().Name("pinned-early").UID("p1").Node("node1").Priority(midPriority).Req(mediumRes).StartTime(epochTime1).NodeSelector(map[string]string{"hostname": "node1"}).Obj(),
				st.MakePod().Name("pinned-late").UID("p2").Node("node1").Priority(midPriority).Req(mediumRes).StartTime(epochTime2).NodeSelector(map[string]string{"hostname": "node1"}).Obj(),
			},
			preemptor:    st.MakePod().Name("p").UID("p").Priority(highPriority).Req(largeRes).Obj(),
			expectedPods: sets.New("pinned-late"),
		},
		{
			// #141227 control: priority stays the explicit importance signal; a pinned
			// mid-priority victim is still preempted when a reschedulable high-priority
			// victim of the preemptor's space is available.
			name:      "#141227 control: priority beats recoverability",
			nodeNames: []string{"node1", "node2"},
			mainNode:  "node1",
			initPods: []*v1.Pod{
				st.MakePod().Name("movable-high").UID("m1").Node("node1").Priority(highPriority).Req(mediumRes).StartTime(epochTime2).Obj(),
				st.MakePod().Name("pinned-mid").UID("p1").Node("node1").Priority(midPriority).Req(mediumRes).StartTime(epochTime1).NodeSelector(map[string]string{"hostname": "node1"}).Obj(),
			},
			preemptor:    st.MakePod().Name("p").UID("p").Priority(veryHighPriority).Req(largeRes).Obj(),
			expectedPods: sets.New("pinned-mid"),
		},
		{
			// #141227 control: a victim pinned through required nodeAffinity (the shape
			// DaemonSet controllers generate) is treated like a nodeSelector pin; the
			// signal reads the pod's own constraints, not its owner.
			name:      "#141227 control: nodeAffinity pin - movable victim preempted",
			nodeNames: []string{"node1", "node2"},
			mainNode:  "node1",
			initPods: []*v1.Pod{
				st.MakePod().Name("movable-early").UID("m1").Node("node1").Priority(midPriority).Req(mediumRes).StartTime(epochTime1).Obj(),
				st.MakePod().Name("affinity-pinned-late").UID("p1").Node("node1").Priority(midPriority).Req(mediumRes).StartTime(epochTime2).NodeAffinityIn("hostname", []string{"node1"}, st.NodeSelectorTypeMatchExpressions).Obj(),
			},
			preemptor:    st.MakePod().Name("p").UID("p").Priority(highPriority).Req(largeRes).Obj(),
			expectedPods: sets.New("movable-early"),
		},
		{
			// #141227: with three same-priority victims where two must go, the pinned
			// victim is still spared and both reschedulable victims are preempted;
			// their replacements can start on node2, while evicting the pinned pod
			// would leave a permanently unschedulable replacement.
			name:      "#141227: two of three victims needed - pinned victim spared",
			nodeNames: []string{"node1", "node2"},
			mainNode:  "node1",
			initPods: []*v1.Pod{
				st.MakePod().Name("pinned").UID("p1").Node("node1").Priority(midPriority).Req(mediumRes).StartTime(epochTime1).NodeSelector(map[string]string{"hostname": "node1"}).Obj(),
				st.MakePod().Name("movable-old").UID("m1").Node("node1").Priority(midPriority).Req(mediumRes).StartTime(epochTime2).Obj(),
				st.MakePod().Name("movable-new").UID("m2").Node("node1").Priority(midPriority).Req(mediumRes).StartTime(epochTime3).Obj(),
			},
			preemptor:    st.MakePod().Name("p").UID("p").Priority(highPriority).Req(largeRes).Obj(),
			expectedPods: sets.New("movable-old", "movable-new"),
		},
		{
			name:      "PDB: Prefer non-violating victim with higher priority over violating victim with lower priority",
			nodeNames: []string{"node1"},
			mainNode:  "node1",
			initPods: []*v1.Pod{
				st.MakePod().Name("victim-pdb").UID("v1").Node("node1").Label("app", "foo").Priority(lowPriority).Req(mediumRes).Obj(),
				st.MakePod().Name("victim-no-pdb").UID("v2").Node("node1").Priority(midPriority).Req(mediumRes).Obj(),
			},
			pdbs: []*policy.PodDisruptionBudget{
				{
					Spec:   policy.PodDisruptionBudgetSpec{Selector: &metav1.LabelSelector{MatchLabels: map[string]string{"app": "foo"}}},
					Status: policy.PodDisruptionBudgetStatus{DisruptionsAllowed: 0},
				},
			},
			preemptor:                  st.MakePod().Name("p").UID("p").Priority(highPriority).Req(largeRes).Obj(),
			expectedPods:               sets.New("victim-no-pdb"),
			expectedNumViolatingVictim: 0,
		},
		{
			name:      "PDB: Prefer lower prioirity pod for preemption, when preemption without pdb violation is not possible",
			nodeNames: []string{"node1"},
			mainNode:  "node1",
			initPods: []*v1.Pod{
				st.MakePod().Name("v1").UID("v1").Node("node1").Label("app", "foo").Priority(lowPriority).Req(mediumRes).Obj(),
				st.MakePod().Name("v2").UID("v2").Node("node1").Label("app", "foo").Priority(midPriority).Req(mediumRes).Obj(),
			},
			pdbs: []*policy.PodDisruptionBudget{
				{
					Spec:   policy.PodDisruptionBudgetSpec{Selector: &metav1.LabelSelector{MatchLabels: map[string]string{"app": "foo"}}},
					Status: policy.PodDisruptionBudgetStatus{DisruptionsAllowed: 0},
				},
			},
			preemptor:                  st.MakePod().Name("p").UID("p").Priority(highPriority).Req(largeRes).Obj(),
			expectedPods:               sets.New("v1"),
			expectedNumViolatingVictim: 1,
		},
		{
			name:      "PDB: Victim matching multiple PDBs consumes disruptions from all of them, even when the violated PDB is listed first",
			nodeNames: []string{"node1"},
			mainNode:  "node1",
			initPods: []*v1.Pod{
				st.MakePod().Name("v-both").UID("v1").Node("node1").Label("app", "foo").Label("tier", "backend").Priority(midPriority).Req(mediumRes).Obj(),
				st.MakePod().Name("v-foo").UID("v2").Node("node1").Label("app", "foo").Priority(lowPriority).Req(mediumRes).Obj(),
			},
			pdbs: []*policy.PodDisruptionBudget{
				{
					Spec:   policy.PodDisruptionBudgetSpec{Selector: &metav1.LabelSelector{MatchLabels: map[string]string{"tier": "backend"}}},
					Status: policy.PodDisruptionBudgetStatus{DisruptionsAllowed: 0},
				},
				{
					Spec:   policy.PodDisruptionBudgetSpec{Selector: &metav1.LabelSelector{MatchLabels: map[string]string{"app": "foo"}}},
					Status: policy.PodDisruptionBudgetStatus{DisruptionsAllowed: 1},
				},
			},
			preemptor:                  st.MakePod().Name("p").UID("p").Priority(highPriority).Req(veryLargeRes).Obj(),
			expectedPods:               sets.New("v-both", "v-foo"),
			expectedNumViolatingVictim: 2,
		},
		{
			name:      "Workload Aware: Atomic preemption of PodGroup",
			nodeNames: []string{"node1"},
			mainNode:  "node1",
			features:  feature.Features{EnableGenericWorkload: true},
			podGroups: []*v1beta1.PodGroup{
				st.MakePodGroup().Name("pg1").Namespace(v1.NamespaceDefault).UID("pg1").Priority(lowPriority).DisruptionModeAll().Obj(),
			},
			initPods: []*v1.Pod{
				st.MakePod().Name("g1-1").UID("g1").Namespace(v1.NamespaceDefault).Node("node1").PodGroupName("pg1").Priority(lowPriority).Req(smallRes).Obj(),
				st.MakePod().Name("g1-2").UID("g2").Namespace(v1.NamespaceDefault).Node("node1").PodGroupName("pg1").Priority(lowPriority).Req(mediumRes).Obj(),
			},
			preemptor:                  st.MakePod().Name("p").UID("p").Priority(highPriority).Req(largeRes).Obj(),
			expectedPods:               sets.New("g1-1", "g1-2"),
			expectedNumViolatingVictim: 0,
		},
		{
			name:      "Workload Aware: prefer single pod over podGroup for preemption candidate",
			nodeNames: []string{"node1"},
			mainNode:  "node1",
			features:  feature.Features{EnableGenericWorkload: true},
			podGroups: []*v1beta1.PodGroup{
				st.MakePodGroup().Name("pg1").Namespace(v1.NamespaceDefault).UID("pg1").Priority(lowPriority).DisruptionModeAll().Obj(),
			},
			initPods: []*v1.Pod{
				st.MakePod().Name("p1").UID("p1").Node("node1").Priority(lowPriority).Req(smallRes).Obj(),
				st.MakePod().Name("g1-1").UID("g1").Namespace(v1.NamespaceDefault).Node("node1").PodGroupName("pg1").Priority(lowPriority).Req(smallRes).Obj(),
				st.MakePod().Name("g1-2").UID("g2").Namespace(v1.NamespaceDefault).Node("node1").PodGroupName("pg1").Priority(lowPriority).Req(smallRes).Obj(),
			},
			preemptor:                  st.MakePod().Name("p").UID("p").Priority(highPriority).Req(largeRes).Obj(),
			expectedPods:               sets.New("p1"),
			expectedNumViolatingVictim: 0,
		},
		{
			name:      "Workload Aware: preempt lower priority pod group instead of higher priority single pod",
			nodeNames: []string{"node1"},
			mainNode:  "node1",
			features:  feature.Features{EnableGenericWorkload: true},
			podGroups: []*v1beta1.PodGroup{
				st.MakePodGroup().Name("pg1").Namespace(v1.NamespaceDefault).UID("pg1").Priority(lowPriority).DisruptionModeAll().Obj(),
			},
			initPods: []*v1.Pod{
				st.MakePod().Name("p1").UID("p1").Node("node1").Priority(highPriority).Req(mediumRes).Obj(),
				st.MakePod().Name("g1-1").UID("g1").Namespace(v1.NamespaceDefault).Node("node1").PodGroupName("pg1").Priority(lowPriority).Req(mediumRes).Obj(),
			},
			preemptor:                  st.MakePod().Name("p").UID("p").Priority(veryHighPriority).Req(largeRes).Obj(),
			expectedPods:               sets.New("g1-1"),
			expectedNumViolatingVictim: 0,
		},
		{
			name:      "Workload Aware: preempt lower priority single pod instead of higher priority pod group",
			nodeNames: []string{"node1"},
			mainNode:  "node1",
			features:  feature.Features{EnableGenericWorkload: true},
			podGroups: []*v1beta1.PodGroup{
				st.MakePodGroup().Name("pg1").Namespace(v1.NamespaceDefault).UID("pg1").Priority(highPriority).DisruptionModeAll().Obj(),
			},
			initPods: []*v1.Pod{
				st.MakePod().Name("p1").UID("p1").Node("node1").Priority(lowPriority).Req(mediumRes).Obj(),
				st.MakePod().Name("g1-1").UID("g1").Namespace(v1.NamespaceDefault).Node("node1").PodGroupName("pg1").Priority(highPriority).Req(mediumRes).Obj(),
			},
			preemptor:                  st.MakePod().Name("p").UID("p").Priority(veryHighPriority).Req(largeRes).Obj(),
			expectedPods:               sets.New("p1"),
			expectedNumViolatingVictim: 0,
		},
		{
			name:      "Workload Aware: PDB: PodGroup as victim with 2 PDB violations",
			nodeNames: []string{"node1"},
			mainNode:  "node1",
			features:  feature.Features{EnableGenericWorkload: true},
			podGroups: []*v1beta1.PodGroup{
				st.MakePodGroup().Name("pg1").Namespace(v1.NamespaceDefault).UID("pg1").Priority(lowPriority).DisruptionModeAll().Obj(),
			},
			initPods: []*v1.Pod{
				st.MakePod().Name("g1-1").UID("g1").Namespace(v1.NamespaceDefault).Node("node1").Label("app", "foo").PodGroupName("pg1").Priority(lowPriority).Req(mediumRes).Obj(),
				st.MakePod().Name("g1-2").UID("g2").Namespace(v1.NamespaceDefault).Node("node1").Label("app", "foo").PodGroupName("pg1").Priority(lowPriority).Req(mediumRes).Obj(),
			},
			pdbs: []*policy.PodDisruptionBudget{
				{
					ObjectMeta: metav1.ObjectMeta{Namespace: v1.NamespaceDefault},
					Spec:       policy.PodDisruptionBudgetSpec{Selector: &metav1.LabelSelector{MatchLabels: map[string]string{"app": "foo"}}},
					Status:     policy.PodDisruptionBudgetStatus{DisruptionsAllowed: 0},
				},
			},
			preemptor:                  st.MakePod().Name("p").UID("p").Priority(highPriority).Req(largeRes).Obj(),
			expectedPods:               sets.New("g1-1", "g1-2"),
			expectedNumViolatingVictim: 2,
		},
		{
			name:      "Workload Aware: PDB: Prefer non-violating PodGroup over lower-priority violating PodGroup (DisruptionModeAll)",
			nodeNames: []string{"node1"},
			mainNode:  "node1",
			features:  feature.Features{EnableGenericWorkload: true},
			podGroups: []*v1beta1.PodGroup{
				st.MakePodGroup().Name("pg-violating").Namespace(v1.NamespaceDefault).UID("pg-violating").Priority(lowPriority).DisruptionModeAll().Obj(),
				st.MakePodGroup().Name("pg-non-violating").Namespace(v1.NamespaceDefault).UID("pg-non-violating").Priority(midPriority).DisruptionModeAll().Obj(),
			},
			initPods: []*v1.Pod{
				st.MakePod().Name("g1-1").UID("g1-1").Namespace(v1.NamespaceDefault).Node("node1").Label("app", "foo").PodGroupName("pg-violating").Priority(lowPriority).Req(mediumRes).Obj(),
				st.MakePod().Name("g2-1").UID("g2-1").Namespace(v1.NamespaceDefault).Node("node1").PodGroupName("pg-non-violating").Priority(midPriority).Req(mediumRes).Obj(),
			},
			pdbs: []*policy.PodDisruptionBudget{
				{
					ObjectMeta: metav1.ObjectMeta{Namespace: v1.NamespaceDefault},
					Spec:       policy.PodDisruptionBudgetSpec{Selector: &metav1.LabelSelector{MatchLabels: map[string]string{"app": "foo"}}},
					Status:     policy.PodDisruptionBudgetStatus{DisruptionsAllowed: 0},
				},
			},
			preemptor:                  st.MakePod().Name("p").UID("p").Priority(highPriority).Req(largeRes).Obj(),
			expectedPods:               sets.New("g2-1"),
			expectedNumViolatingVictim: 0,
		},
		{
			name:      "Workload Aware: PDB: Prefer non-violating PodGroup over lower-priority violating PodGroup (DisruptionModeSingle)",
			nodeNames: []string{"node1"},
			mainNode:  "node1",
			features:  feature.Features{EnableGenericWorkload: true},
			podGroups: []*v1beta1.PodGroup{
				st.MakePodGroup().Name("pg-violating").Namespace(v1.NamespaceDefault).UID("pg-violating").Priority(lowPriority).DisruptionModeSingle().Obj(),
				st.MakePodGroup().Name("pg-non-violating").Namespace(v1.NamespaceDefault).UID("pg-non-violating").Priority(midPriority).DisruptionModeSingle().Obj(),
			},
			initPods: []*v1.Pod{
				st.MakePod().Name("g1-1").UID("g1-1").Namespace(v1.NamespaceDefault).Node("node1").Label("app", "foo").PodGroupName("pg-violating").Priority(lowPriority).Req(mediumRes).Obj(),
				st.MakePod().Name("g2-1").UID("g2-1").Namespace(v1.NamespaceDefault).Node("node1").PodGroupName("pg-non-violating").Priority(midPriority).Req(mediumRes).Obj(),
			},
			pdbs: []*policy.PodDisruptionBudget{
				{
					ObjectMeta: metav1.ObjectMeta{Namespace: v1.NamespaceDefault},
					Spec:       policy.PodDisruptionBudgetSpec{Selector: &metav1.LabelSelector{MatchLabels: map[string]string{"app": "foo"}}},
					Status:     policy.PodDisruptionBudgetStatus{DisruptionsAllowed: 0},
				},
			},
			preemptor:                  st.MakePod().Name("p").UID("p").Priority(highPriority).Req(largeRes).Obj(),
			expectedPods:               sets.New("g2-1"),
			expectedNumViolatingVictim: 0,
		},
		{
			name:      "Failure: Cannot preempt the victim with higher priority",
			nodeNames: []string{"node1"},
			mainNode:  "node1",
			initPods: []*v1.Pod{
				st.MakePod().Name("victim").UID("v1").Node("node1").Priority(highPriority).Obj(),
			},
			preemptor:                  st.MakePod().Name("p").UID("p").Priority(midPriority).Obj(),
			expectedPods:               nil,
			expectedNumViolatingVictim: 0,
			expectedStatus:             fwk.NewStatus(fwk.UnschedulableAndUnresolvable),
		},
		{
			name:                       "Failure: Cannot preempt if node is empty",
			nodeNames:                  []string{"node1"},
			mainNode:                   "node1",
			initPods:                   []*v1.Pod{},
			preemptor:                  st.MakePod().Name("p").UID("p").Priority(midPriority).Obj(),
			expectedPods:               nil,
			expectedNumViolatingVictim: 0,
			expectedStatus:             fwk.NewStatus(fwk.UnschedulableAndUnresolvable),
		},
		{
			name:      "Cross-node PodGroup: zone anti-affinity blocks reprieve via PreFilterExtension on node-a",
			nodeNames: []string{"node-a/zone1", "node-b/zone1"},
			mainNode:  "node-a",
			features:  feature.Features{EnableGenericWorkload: true},
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterPluginAsExtensions(interpodaffinity.Name, frameworkruntime.FactoryAdapter(feature.Features{}, interpodaffinity.New), "Filter", "PreFilter"),
			},
			podGroups: []*v1beta1.PodGroup{
				st.MakePodGroup().Name("pg1").Namespace(v1.NamespaceDefault).UID("pg1").Priority(lowPriority).DisruptionModeAll().Obj(),
			},
			initPods: []*v1.Pod{
				st.MakePod().Name("pod-x").UID("pod-x").Namespace(v1.NamespaceDefault).Node("node-a").PodGroupName("pg1").Priority(lowPriority).Obj(),
				st.MakePod().Name("pod-y").UID("pod-y").Namespace(v1.NamespaceDefault).Node("node-b").Label("foo", "").PodGroupName("pg1").Priority(lowPriority).Obj(),
			},
			preemptor: st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Priority(highPriority).
				PodAntiAffinityExists("foo", "zone", st.PodAntiAffinityWithRequiredReq).Obj(),
			expectedPods:               sets.New("pod-x", "pod-y"),
			expectedNumViolatingVictim: 0,
		},
		{
			name:      "Cross-node PodGroup: zone anti-affinity blocks reprieve via PreFilterExtension on node-b",
			nodeNames: []string{"node-a/zone1", "node-b/zone1"},
			mainNode:  "node-b",
			features:  feature.Features{EnableGenericWorkload: true},
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterPluginAsExtensions(interpodaffinity.Name, frameworkruntime.FactoryAdapter(feature.Features{}, interpodaffinity.New), "Filter", "PreFilter"),
			},
			podGroups: []*v1beta1.PodGroup{
				st.MakePodGroup().Name("pg1").Namespace(v1.NamespaceDefault).UID("pg1").Priority(lowPriority).DisruptionModeAll().Obj(),
			},
			initPods: []*v1.Pod{
				st.MakePod().Name("pod-x").UID("pod-x").Namespace(v1.NamespaceDefault).Node("node-a").PodGroupName("pg1").Priority(lowPriority).Obj(),
				st.MakePod().Name("pod-y").UID("pod-y").Namespace(v1.NamespaceDefault).Node("node-b").Label("foo", "").PodGroupName("pg1").Priority(lowPriority).Obj(),
			},
			preemptor: st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Priority(highPriority).
				PodAntiAffinityExists("foo", "zone", st.PodAntiAffinityWithRequiredReq).Obj(),
			expectedPods:               sets.New("pod-x", "pod-y"),
			expectedNumViolatingVictim: 0,
		},
		{
			name:      "Cross-node PodGroup: zone anti-affinity reprieve succeeds when remote pod lacks constraint label (negative control)",
			nodeNames: []string{"node-a/zone1", "node-b/zone1"},
			mainNode:  "node-a",
			features:  feature.Features{EnableGenericWorkload: true},
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterPluginAsExtensions(interpodaffinity.Name, frameworkruntime.FactoryAdapter(feature.Features{}, interpodaffinity.New), "Filter", "PreFilter"),
			},
			podGroups: []*v1beta1.PodGroup{
				st.MakePodGroup().Name("pg1").Namespace(v1.NamespaceDefault).UID("pg1").Priority(lowPriority).DisruptionModeAll().Obj(),
			},
			initPods: []*v1.Pod{
				st.MakePod().Name("pod-x").UID("pod-x").Namespace(v1.NamespaceDefault).Node("node-a").PodGroupName("pg1").Priority(lowPriority).Obj(),
				st.MakePod().Name("pod-y").UID("pod-y").Namespace(v1.NamespaceDefault).Node("node-b").PodGroupName("pg1").Priority(lowPriority).Obj(),
			},
			preemptor: st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Priority(highPriority).
				PodAntiAffinityExists("foo", "zone", st.PodAntiAffinityWithRequiredReq).Obj(),
			expectedPods:               nil,
			expectedNumViolatingVictim: 0,
		},
		{
			name:      "Cross-node PodGroup: topology spread blocks reprieve via PreFilterExtension on node-a",
			nodeNames: []string{"node-a/zone1", "node-b/zone1", "node-c/zone2"},
			mainNode:  "node-a",
			features:  feature.Features{EnableGenericWorkload: true},
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterPluginAsExtensions(podtopologyspread.Name, podTopologySpreadFunc, "PreFilter", "Filter"),
			},
			podGroups: []*v1beta1.PodGroup{
				st.MakePodGroup().Name("pg1").Namespace(v1.NamespaceDefault).UID("pg1").Priority(lowPriority).DisruptionModeAll().Obj(),
			},
			initPods: []*v1.Pod{
				st.MakePod().Name("pod-a").UID("pod-a").Namespace(v1.NamespaceDefault).Node("node-a").Label("foo", "").PodGroupName("pg1").Priority(lowPriority).Obj(),
				st.MakePod().Name("pod-b").UID("pod-b").Namespace(v1.NamespaceDefault).Node("node-b").Label("foo", "").PodGroupName("pg1").Priority(lowPriority).Obj(),
				st.MakePod().Name("pod-c").UID("pod-c").Namespace(v1.NamespaceDefault).Node("node-c").Label("foo", "").Priority(veryHighPriority).Obj(),
			},
			preemptor: st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Label("foo", "").Priority(highPriority).
				SpreadConstraint(1, "zone", v1.DoNotSchedule, st.MakeLabelSelector().Exists("foo").Obj(), nil, nil, nil, nil).Obj(),
			expectedPods:               sets.New("pod-a", "pod-b"),
			expectedNumViolatingVictim: 0,
		},
		{
			name:      "Cross-node PodGroup: topology spread blocks reprieve via PreFilterExtension on node-c",
			nodeNames: []string{"node-a/zone1", "node-b/zone1", "node-c/zone2"},
			mainNode:  "node-c",
			features:  feature.Features{EnableGenericWorkload: true},
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterPluginAsExtensions(podtopologyspread.Name, podTopologySpreadFunc, "PreFilter", "Filter"),
			},
			podGroups: []*v1beta1.PodGroup{
				st.MakePodGroup().Name("pg1").Namespace(v1.NamespaceDefault).UID("pg1").Priority(lowPriority).DisruptionModeAll().Obj(),
			},
			initPods: []*v1.Pod{
				st.MakePod().Name("pod-a").UID("pod-a").Namespace(v1.NamespaceDefault).Node("node-a").Label("foo", "").PodGroupName("pg1").Priority(lowPriority).Obj(),
				st.MakePod().Name("pod-b").UID("pod-b").Namespace(v1.NamespaceDefault).Node("node-b").Label("foo", "").PodGroupName("pg1").Priority(lowPriority).Obj(),
				st.MakePod().Name("pod-c").UID("pod-c").Namespace(v1.NamespaceDefault).Node("node-c").Label("foo", "").Priority(veryHighPriority).Obj(),
			},
			preemptor: st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Label("foo", "").Priority(highPriority).
				SpreadConstraint(1, "zone", v1.DoNotSchedule, st.MakeLabelSelector().Exists("foo").Obj(), nil, nil, nil, nil).Obj(),
			expectedPods:               nil,
			expectedNumViolatingVictim: 0,
			expectedStatus:             fwk.NewStatus(fwk.UnschedulableAndUnresolvable),
		},
		{
			name:      "Cross-node PodGroup: whole pod group across multiple nodes expected to be preempted",
			nodeNames: []string{"node-a", "node-b"},
			mainNode:  "node-a",
			features:  feature.Features{EnableGenericWorkload: true},
			podGroups: []*v1beta1.PodGroup{
				st.MakePodGroup().Name("pg1").Namespace(v1.NamespaceDefault).UID("pg1").Priority(lowPriority).DisruptionModeAll().Obj(),
			},
			initPods: []*v1.Pod{
				st.MakePod().Name("pod-a").UID("pod-a").Namespace(v1.NamespaceDefault).Node("node-a").PodGroupName("pg1").Priority(lowPriority).Req(largeRes).Obj(),
				st.MakePod().Name("pod-b").UID("pod-b").Namespace(v1.NamespaceDefault).Node("node-b").PodGroupName("pg1").Priority(lowPriority).Req(largeRes).Obj(),
			},
			preemptor:                  st.MakePod().Name("p").UID("p").Priority(highPriority).Req(largeRes).Obj(),
			expectedPods:               sets.New("pod-a", "pod-b"),
			expectedNumViolatingVictim: 0,
		},
	}

	labelKeys := []string{"hostname", "zone", "region"}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.GenericWorkload, tt.features.EnableGenericWorkload)
			nodes := make([]*v1.Node, len(tt.nodeNames))
			fakeFilterRCMap := make(map[string]fwk.Code, len(tt.nodeNames))
			for i, nodeName := range tt.nodeNames {
				nodeWrapper := st.MakeNode().Capacity(veryLargeRes)
				tpKeys := strings.Split(nodeName, "/")
				nodeWrapper.Name(tpKeys[0])
				for i, labelVal := range strings.Split(nodeName, "/") {
					nodeWrapper.Label(labelKeys[i], labelVal)
				}
				nodes[i] = nodeWrapper.Obj()
			}

			fakePlugin := tf.FakeFilterPlugin{
				FailedNodeReturnCodeMap: fakeFilterRCMap,
			}
			registeredPlugins := append([]tf.RegisterPluginFunc{
				tf.RegisterFilterPlugin(
					"FakeFilter",
					func(_ context.Context, _ runtime.Object, fh fwk.Handle) (fwk.Plugin, error) {
						return &fakePlugin, nil
					},
				)},
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
				tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			)
			registeredPlugins = append(registeredPlugins, tt.registerPlugins...)

			var objs []runtime.Object
			objs = append(objs, tt.preemptor)
			for _, n := range nodes {
				objs = append(objs, n)
			}
			for _, pg := range tt.podGroups {
				objs = append(objs, pg)
			}
			informerFactory := informers.NewSharedInformerFactory(clientsetfake.NewClientset(objs...), 0)
			parallelism := parallelize.DefaultParallelism

			logger, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			cache := internalcache.New(ctx, nil, tt.features.EnableGenericWorkload, false /* CompositePodGroup */)
			for _, pg := range tt.podGroups {
				cache.AddGenericPodGroup(fwk.NewGenericPodGroup(pg))
			}
			snapshot := internalcache.NewTestSnapshotWithPodGroups(tt.initPods, nodes, tt.podGroups, nil)

			testingFwk, err := tf.NewFramework(
				ctx,
				registeredPlugins, "",
				frameworkruntime.WithPodNominator(internalqueue.NewSchedulingQueue(nil, informerFactory)),
				frameworkruntime.WithSnapshotSharedLister(snapshot),
				frameworkruntime.WithMutableSnapshotLister(snapshot),
				frameworkruntime.WithInformerFactory(informerFactory),
				frameworkruntime.WithParallelism(parallelism),
				frameworkruntime.WithLogger(logger),
				frameworkruntime.WithPodGroupManager(cache),
				frameworkruntime.WithPreemptionManager(func(fh fwk.Handle) fwk.PreemptionManager {
					return preemption.NewPreemptionManager(fh, tt.features)
				}),
			)
			if err != nil {
				t.Fatal(err)
			}

			cycleState := framework.NewCycleState()
			if _, status, _ := testingFwk.RunPreFilterPlugins(ctx, cycleState, tt.preemptor); !status.IsSuccess() {
				t.Errorf("Unexpected PreFilter Status: %v", status)
			}

			pl, err := New(ctx, getDefaultDefaultPreemptionArgs(), testingFwk, tt.features)
			if err != nil {
				t.Fatal(err)
			}

			informerFactory.StartWithContext(ctx)
			informerFactory.WaitForCacheSyncWithContext(ctx)

			mainNodeInfo, err := snapshot.NodeInfos().Get(tt.mainNode)
			if err != nil {
				t.Fatal(err)
			}

			allPossibleVictims, err := pl.Evaluator.GetVictimsOnNode(ctx, mainNodeInfo)
			if err != nil {
				t.Fatal(err)
			}

			gotPods, gotNumViolating, gotStatus := pl.SelectVictimsOnNode(ctx, cycleState.Clone(), tt.preemptor, mainNodeInfo, allPossibleVictims, tt.pdbs)

			wantStatus := tt.expectedStatus
			wantCode := wantStatus.Code()
			gotCode := gotStatus.Code()

			if gotCode != wantCode {
				t.Errorf("Status mismatch. Want %v, Got %v", wantCode, gotCode)
			}

			if wantCode != fwk.Success {
				return
			}

			if gotNumViolating != tt.expectedNumViolatingVictim {
				t.Errorf("Violating victim count mismatch. Want %d, Got %d", tt.expectedNumViolatingVictim, gotNumViolating)
			}

			gotNames := sets.New[string]()
			for _, p := range gotPods {
				gotNames.Insert(p.Name)
			}

			if diff := cmp.Diff(tt.expectedPods, gotNames); diff != "" {
				t.Errorf("Victims mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestPreEnqueue(t *testing.T) {
	onePodRes := map[v1.ResourceName]string{v1.ResourcePods: "1"}

	podP := st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Priority(highPriority).Obj()
	podPOther := st.MakePod().Name("p_other").UID("p_other").Namespace(v1.NamespaceDefault).Priority(highPriority).Obj()

	podPGroup1 := st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).PodGroupName("pg1").Priority(highPriority).Obj()
	podPOtherGroup1 := st.MakePod().Name("p_other").UID("p_other").Namespace(v1.NamespaceDefault).PodGroupName("pg1").Priority(highPriority).Obj()
	podPOtherGroup2 := st.MakePod().Name("p_other").UID("p_other").Namespace(v1.NamespaceDefault).PodGroupName("pg2").Priority(highPriority).Obj()
	podPOtherGroupMissing := st.MakePod().Name("p_other").UID("p_other").Namespace(v1.NamespaceDefault).PodGroupName("pg_missing").Priority(highPriority).Obj()

	pg1 := st.MakePodGroup().Name("pg1").UID("pg1").Namespace(v1.NamespaceDefault).Priority(highPriority).Obj()
	pg2 := st.MakePodGroup().Name("pg2").UID("pg2").Namespace(v1.NamespaceDefault).Priority(highPriority).Obj()

	pg1WithParentCpg1 := st.MakePodGroup().Name("pg1").UID("pg1").Namespace(v1.NamespaceDefault).ParentCompositePodGroup("cpg1").Priority(highPriority).Obj()
	pg2WithParentCpg1 := st.MakePodGroup().Name("pg2").UID("pg2").Namespace(v1.NamespaceDefault).ParentCompositePodGroup("cpg1").Priority(highPriority).Obj()
	pg2WithParentCpg2 := st.MakePodGroup().Name("pg2").UID("pg2").Namespace(v1.NamespaceDefault).ParentCompositePodGroup("cpg2").Priority(highPriority).Obj()
	pg1WithParentMissing := st.MakePodGroup().Name("pg1").UID("pg1").Namespace(v1.NamespaceDefault).ParentCompositePodGroup("cpg_missing").Priority(highPriority).Obj()

	cpg1 := st.MakeCompositePodGroup().Name("cpg1").UID("cpg1").Namespace(v1.NamespaceDefault).Priority(highPriority).Obj()
	cpg2 := st.MakeCompositePodGroup().Name("cpg2").UID("cpg2").Namespace(v1.NamespaceDefault).Priority(highPriority).Obj()

	rootCpg := st.MakeCompositePodGroup().Name("root-cpg").UID("root-cpg").Namespace(v1.NamespaceDefault).Priority(highPriority).Obj()
	childCpg1 := st.MakeCompositePodGroup().Name("child-cpg1").UID("child-cpg1").Namespace(v1.NamespaceDefault).ParentCompositePodGroup("root-cpg").Priority(highPriority).Obj()
	childCpg2 := st.MakeCompositePodGroup().Name("child-cpg2").UID("child-cpg2").Namespace(v1.NamespaceDefault).ParentCompositePodGroup("root-cpg").Priority(highPriority).Obj()
	childCpgMissingRoot := st.MakeCompositePodGroup().Name("child-cpg-missing").UID("child-cpg-missing").Namespace(v1.NamespaceDefault).ParentCompositePodGroup("missing-root").Priority(highPriority).Obj()

	pg1WithNestedCpg := st.MakePodGroup().Name("pg1").UID("pg1").Namespace(v1.NamespaceDefault).ParentCompositePodGroup("child-cpg1").Priority(highPriority).Obj()
	pg2WithNestedCpg := st.MakePodGroup().Name("pg2").UID("pg2").Namespace(v1.NamespaceDefault).ParentCompositePodGroup("child-cpg2").Priority(highPriority).Obj()
	pgWithIntermediateMissing := st.MakePodGroup().Name("pg1").UID("pg1").Namespace(v1.NamespaceDefault).ParentCompositePodGroup("child-cpg-missing").Priority(highPriority).Obj()

	tests := []struct {
		name                   string
		podToTriggerPreemption *v1.Pod
		podToCheck             *v1.Pod
		pgInfo                 *framework.PodGroupInfo
		extraPgInfos           []*framework.PodGroupInfo
		features               feature.Features
		wantStatus             *fwk.Status
	}{
		{
			name:                   "AsyncPreemption disabled, returns nil",
			podToTriggerPreemption: podP,
			podToCheck:             podP,
			features:               feature.Features{EnableAsyncPreemption: false},
			wantStatus:             nil,
		},
		{
			name:                   "AsyncPreemption enabled, same pod, returns UnschedulableAndUnresolvable",
			podToTriggerPreemption: podP,
			podToCheck:             podP,
			features:               feature.Features{EnableAsyncPreemption: true},
			wantStatus:             fwk.NewStatus(fwk.UnschedulableAndUnresolvable, "waiting for the preemption for this pod to be finished"),
		},
		{
			name:                   "AsyncPreemption enabled, different pod, returns nil",
			podToTriggerPreemption: podP,
			podToCheck:             podPOther,
			features:               feature.Features{EnableAsyncPreemption: true},
			wantStatus:             nil,
		},
		{
			name:                   "GenericWorkload enabled, pod in same PodGroup, returns UnschedulableAndUnresolvable",
			podToTriggerPreemption: podPGroup1,
			podToCheck:             podPOtherGroup1,
			pgInfo:                 tf.NewLeafPodGroupInfo(pg1, podPGroup1),
			features:               feature.Features{EnableAsyncPreemption: true, EnableGenericWorkload: true},
			wantStatus:             fwk.NewStatus(fwk.UnschedulableAndUnresolvable, "waiting for the preemption for this pod group to be finished"),
		},
		{
			name:                   "GenericWorkload disabled, pod in same PodGroup, returns nil",
			podToTriggerPreemption: podPGroup1,
			podToCheck:             podPOtherGroup1,
			pgInfo:                 tf.NewLeafPodGroupInfo(st.MakePodGroup().Name("pg1").UID("pg1").Namespace(v1.NamespaceDefault).Obj(), podPGroup1),
			features:               feature.Features{EnableAsyncPreemption: true, EnableGenericWorkload: false},
			wantStatus:             nil,
		},
		{
			name:                   "GenericWorkload enabled, pod in different PodGroup, returns nil",
			podToTriggerPreemption: podPGroup1,
			podToCheck:             podPOtherGroup2,
			pgInfo:                 tf.NewLeafPodGroupInfo(pg1, podPGroup1),
			extraPgInfos:           []*framework.PodGroupInfo{tf.NewLeafPodGroupInfo(pg2)},
			features:               feature.Features{EnableAsyncPreemption: true, EnableGenericWorkload: true},
			wantStatus:             nil,
		},
		{
			name:                   "GenericWorkload enabled, pod group not found, returns nil",
			podToTriggerPreemption: podPGroup1,
			podToCheck:             podPOtherGroupMissing,
			pgInfo:                 tf.NewLeafPodGroupInfo(pg1, podPGroup1),
			features:               feature.Features{EnableAsyncPreemption: true, EnableGenericWorkload: true},
			wantStatus:             nil,
		},
		{
			name:                   "CompositePodGroup enabled, pod in different leaf PodGroup but same root CompositePodGroup, returns UnschedulableAndUnresolvable",
			podToTriggerPreemption: podPGroup1,
			podToCheck:             podPOtherGroup2,
			pgInfo: tf.NewCompositePodGroupInfo(cpg1,
				tf.NewLeafPodGroupInfo(pg1WithParentCpg1, podPGroup1),
				tf.NewLeafPodGroupInfo(pg2WithParentCpg1),
			),
			features:   feature.Features{EnableAsyncPreemption: true, EnableGenericWorkload: true, EnableCompositePodGroup: true},
			wantStatus: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, "waiting for the preemption for this pod group to be finished"),
		},
		{
			name:                   "CompositePodGroup enabled, pod in different leaf PodGroup and different root CompositePodGroup, returns nil",
			podToTriggerPreemption: podPGroup1,
			podToCheck:             podPOtherGroup2,
			pgInfo: tf.NewCompositePodGroupInfo(cpg1,
				tf.NewLeafPodGroupInfo(pg1WithParentCpg1, podPGroup1),
			),
			extraPgInfos: []*framework.PodGroupInfo{
				tf.NewCompositePodGroupInfo(cpg2,
					tf.NewLeafPodGroupInfo(pg2WithParentCpg2),
				),
			},
			features:   feature.Features{EnableAsyncPreemption: true, EnableGenericWorkload: true, EnableCompositePodGroup: true},
			wantStatus: nil,
		},
		{
			name:                   "CompositePodGroup disabled, pod in different leaf PodGroup but same root CompositePodGroup, returns nil",
			podToTriggerPreemption: podPGroup1,
			podToCheck:             podPOtherGroup2,
			pgInfo: tf.NewCompositePodGroupInfo(cpg1,
				tf.NewLeafPodGroupInfo(pg1WithParentCpg1, podPGroup1),
				tf.NewLeafPodGroupInfo(pg2WithParentCpg1),
			),
			features:   feature.Features{EnableAsyncPreemption: true, EnableGenericWorkload: true, EnableCompositePodGroup: false},
			wantStatus: nil,
		},
		{
			name:                   "CompositePodGroup enabled, parent CompositePodGroup is missing, returns nil",
			podToTriggerPreemption: podPGroup1,
			podToCheck:             podPOtherGroup1,
			pgInfo:                 tf.NewLeafPodGroupInfo(pg1WithParentMissing, podPGroup1),
			features:               feature.Features{EnableAsyncPreemption: true, EnableGenericWorkload: true, EnableCompositePodGroup: true},
			wantStatus:             nil,
		},
		{
			name:                   "CompositePodGroup enabled, pod in different leaf PodGroup under multi-level CompositePodGroup hierarchy, returns UnschedulableAndUnresolvable",
			podToTriggerPreemption: podPGroup1,
			podToCheck:             podPOtherGroup2,
			pgInfo: tf.NewCompositePodGroupInfo(rootCpg,
				tf.NewCompositePodGroupInfo(childCpg1,
					tf.NewLeafPodGroupInfo(pg1WithNestedCpg, podPGroup1),
				),
				tf.NewCompositePodGroupInfo(childCpg2,
					tf.NewLeafPodGroupInfo(pg2WithNestedCpg),
				),
			),
			features:   feature.Features{EnableAsyncPreemption: true, EnableGenericWorkload: true, EnableCompositePodGroup: true},
			wantStatus: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, "waiting for the preemption for this pod group to be finished"),
		},
		{
			name:                   "CompositePodGroup enabled, intermediate parent CompositePodGroup missing, returns nil",
			podToTriggerPreemption: podPGroup1,
			podToCheck:             podPOtherGroup1,
			pgInfo: tf.NewCompositePodGroupInfo(childCpgMissingRoot,
				tf.NewLeafPodGroupInfo(pgWithIntermediateMissing, podPGroup1),
			),
			features:   feature.Features{EnableAsyncPreemption: true, EnableGenericWorkload: true, EnableCompositePodGroup: true},
			wantStatus: nil,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
				features.GenericWorkload:                 tt.features.EnableGenericWorkload,
				features.TopologyAwareWorkloadScheduling: tt.features.EnableCompositePodGroup,
				features.CompositePodGroup:               tt.features.EnableCompositePodGroup,
			})
			pods := []*v1.Pod{
				st.MakePod().Name("p1").UID("p1").Namespace(v1.NamespaceDefault).Node("node1").Obj(),
			}
			filteredNodesStatuses := framework.NewNodeToStatus(map[string]*fwk.Status{
				"node1": fwk.NewStatus(fwk.Unschedulable),
			}, fwk.NewStatus(fwk.UnschedulableAndUnresolvable))

			podItems := []v1.Pod{}
			for _, pod := range pods {
				podItems = append(podItems, *pod)
			}
			cs := clientsetfake.NewClientset(&v1.PodList{Items: podItems})
			informerFactory := informers.NewSharedInformerFactory(cs, 0)
			podInformer := informerFactory.Core().V1().Pods().Informer()
			if err := podInformer.GetStore().Add(tt.podToTriggerPreemption); err != nil {
				t.Fatal(err)
			}
			for i := range pods {
				if err := podInformer.GetStore().Add(pods[i]); err != nil {
					t.Fatal(err)
				}
			}

			var allPgs []*v1beta1.PodGroup
			var allCpgs []*v1beta1.CompositePodGroup

			if tt.pgInfo != nil {
				pgs, cpgs := extractGroups(tt.pgInfo)
				allPgs = append(allPgs, pgs...)
				allCpgs = append(allCpgs, cpgs...)
			}
			for _, extra := range tt.extraPgInfos {
				pgs, cpgs := extractGroups(extra)
				allPgs = append(allPgs, pgs...)
				allCpgs = append(allCpgs, cpgs...)
			}

			pgInformer := informerFactory.Scheduling().V1beta1().PodGroups().Informer()
			for _, pg := range allPgs {
				if err := pgInformer.GetStore().Add(pg); err != nil {
					t.Fatal(err)
				}
			}
			cpgInformer := informerFactory.Scheduling().V1beta1().CompositePodGroups().Informer()
			for _, cpg := range allCpgs {
				if err := cpgInformer.GetStore().Add(cpg); err != nil {
					t.Fatal(err)
				}
			}

			registeredPlugins := []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			}
			logger, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			cache := internalcache.New(ctx, nil, tt.features.EnableGenericWorkload, tt.features.EnableCompositePodGroup)
			for _, podGroup := range allPgs {
				cache.AddGenericPodGroup(fwk.NewGenericPodGroup(podGroup))
			}
			for _, cpg := range allCpgs {
				cache.AddGenericPodGroup(fwk.NewGenericCompositePodGroup(cpg))
			}

			snapshot := internalcache.NewTestSnapshotWithPodGroups(pods, []*v1.Node{st.MakeNode().Name("node1").Capacity(onePodRes).Obj()}, allPgs, allCpgs)

			schedFwk, err := tf.NewFramework(ctx, registeredPlugins, "",
				frameworkruntime.WithClientSet(cs),
				frameworkruntime.WithEventRecorder(&events.FakeRecorder{}),
				frameworkruntime.WithInformerFactory(informerFactory),
				frameworkruntime.WithPodNominator(internalqueue.NewSchedulingQueue(nil, informerFactory)),
				frameworkruntime.WithSnapshotSharedLister(snapshot),
				frameworkruntime.WithMutableSnapshotLister(snapshot),
				frameworkruntime.WithLogger(logger),
				frameworkruntime.WithWaitingPods(frameworkruntime.NewWaitingPodsMap()),
				frameworkruntime.WithPodsInPreBind(frameworkruntime.NewPodsInPreBindMap()),
				frameworkruntime.WithPodGroupManager(cache),
				frameworkruntime.WithPreemptionManager(func(fh fwk.Handle) fwk.PreemptionManager {
					return preemption.NewPreemptionManager(fh, tt.features)
				}),
			)
			if err != nil {
				t.Fatal(err)
			}

			p, err := New(ctx, getDefaultDefaultPreemptionArgs(), schedFwk, tt.features)
			if err != nil {
				t.Fatal(err)
			}

			finishPreemption := make(chan struct{})

			executor := p.Executor.(*preemption.Executor)
			executor.PreemptPod = func(ctx context.Context, c fwk.PreemptionCandidate, preemptor preemption.ExecutorPreemptor, victim *v1.Pod, pluginName string) (bool, error) {
				if !tt.features.EnableAsyncPreemption {
					return true, nil
				}
				<-finishPreemption
				return true, nil
			}

			// Fill the cycle state
			state := framework.NewCycleState()
			if _, status, _ := schedFwk.RunPreFilterPlugins(ctx, state, tt.podToTriggerPreemption); !status.IsSuccess() {
				t.Errorf("Unexpected PreFilter Status: %v", status)
			}

			// Trigger preemption. Given custom PreemptPod implementation, the async preemption will not finish until
			// finishPreemption is closed.
			if tt.features.EnableGenericWorkload && tt.podToTriggerPreemption.Spec.SchedulingGroup != nil && tt.pgInfo != nil {
				var pgSchedulingFunc fwk.PodGroupSchedulingFunc = func(_ context.Context, _ fwk.PodGroupCycleState) (*fwk.PodGroupAssignments, *fwk.Status) {
					nodeInfo, _ := schedFwk.SnapshotSharedLister().NodeInfos().Get("node1")
					if len(nodeInfo.GetPods()) == 0 {
						triggerPodInfo, _ := framework.NewPodInfo(tt.podToTriggerPreemption)
						checkPodInfo, _ := framework.NewPodInfo(tt.podToCheck)
						return &fwk.PodGroupAssignments{
							ProposedAssignments: []fwk.ProposedAssignment{
								&mockProposedAssignment{
									podInfo:    triggerPodInfo,
									nodeName:   "node1",
									cycleState: framework.NewCycleState(),
								},
								&mockProposedAssignment{
									podInfo:    checkPodInfo,
									nodeName:   "node1",
									cycleState: framework.NewCycleState(),
								},
							},
						}, fwk.NewStatus(fwk.Success)
					}
					return nil, fwk.NewStatus(fwk.Unschedulable, "need to preempt")
				}
				p.PodGroupPostFilter(ctx, state, tt.pgInfo, pgSchedulingFunc)
			} else {
				p.PostFilter(ctx, state, tt.podToTriggerPreemption, filteredNodesStatuses)
			}

			status := p.PreEnqueue(ctx, tt.podToCheck)
			close(finishPreemption)

			if diff := cmp.Diff(tt.wantStatus, status); diff != "" {
				t.Errorf("Unexpected status (-want, +got):\n%s", diff)
			}
		})
	}
}

func TestPreEnqueue_DeferredResizePodGroupMember(t *testing.T) {
	onePodRes := map[v1.ResourceName]string{v1.ResourcePods: "1"}

	pg1 := st.MakePodGroup().Name("pg1").UID("pg1").Namespace(v1.NamespaceDefault).Priority(highPriority).Obj()
	podPGroup1 := st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).PodGroupName("pg1").Priority(highPriority).Obj()
	resizePodGroup1 := st.MakePod().Name("p_resize").UID("p_resize").Namespace(v1.NamespaceDefault).Node("node1").PodGroupName("pg1").Priority(highPriority).
		Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj()

	tests := []struct {
		name                   string
		podToTriggerPreemption *v1.Pod
		podToCheck             *v1.Pod
		triggerPodGroup        bool
		features               feature.Features
		wantStatus             *fwk.Status
	}{
		{
			name:                   "resize member's own preemption in flight returns UnschedulableAndUnresolvable",
			podToTriggerPreemption: resizePodGroup1,
			podToCheck:             resizePodGroup1,
			triggerPodGroup:        false,
			features: feature.Features{
				EnableAsyncPreemption:                              true,
				EnableGenericWorkload:                              true,
				EnableInPlacePodVerticalScalingSchedulerPreemption: true,
			},
			wantStatus: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, "waiting for the preemption for this pod to be finished"),
		},
		{
			name:                   "only its group's preemption in flight returns nil",
			podToTriggerPreemption: podPGroup1,
			podToCheck:             resizePodGroup1,
			triggerPodGroup:        true,
			features: feature.Features{
				EnableAsyncPreemption:                              true,
				EnableGenericWorkload:                              true,
				EnableInPlacePodVerticalScalingSchedulerPreemption: true,
			},
			wantStatus: nil,
		},
		{
			name:                   "gate off falls back to group branch",
			podToTriggerPreemption: podPGroup1,
			podToCheck:             resizePodGroup1,
			triggerPodGroup:        true,
			features: feature.Features{
				EnableAsyncPreemption:                              true,
				EnableGenericWorkload:                              true,
				EnableInPlacePodVerticalScalingSchedulerPreemption: false,
			},
			wantStatus: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, "waiting for the preemption for this pod group to be finished"),
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
				features.GenericWorkload:                              tt.features.EnableGenericWorkload,
				features.InPlacePodVerticalScalingSchedulerPreemption: tt.features.EnableInPlacePodVerticalScalingSchedulerPreemption,
			})
			pods := []*v1.Pod{
				st.MakePod().Name("p1").UID("p1").Namespace(v1.NamespaceDefault).Node("node1").Obj(),
			}
			filteredNodesStatuses := framework.NewNodeToStatus(map[string]*fwk.Status{
				"node1": fwk.NewStatus(fwk.Unschedulable),
			}, fwk.NewStatus(fwk.UnschedulableAndUnresolvable))

			podItems := []v1.Pod{*pods[0]}
			cs := clientsetfake.NewClientset(&v1.PodList{Items: podItems})
			informerFactory := informers.NewSharedInformerFactory(cs, 0)
			podInformer := informerFactory.Core().V1().Pods().Informer()
			if err := podInformer.GetStore().Add(tt.podToTriggerPreemption); err != nil {
				t.Fatal(err)
			}
			if err := podInformer.GetStore().Add(pods[0]); err != nil {
				t.Fatal(err)
			}

			pgInfo := tf.NewLeafPodGroupInfo(pg1, podPGroup1)
			allPgs := []*v1beta1.PodGroup{pg1}
			pgInformer := informerFactory.Scheduling().V1alpha3().PodGroups().Informer()
			if err := pgInformer.GetStore().Add(pg1); err != nil {
				t.Fatal(err)
			}

			registeredPlugins := []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			}
			logger, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			cache := internalcache.New(ctx, nil, tt.features.EnableGenericWorkload, false)
			cache.AddGenericPodGroup(fwk.NewGenericPodGroup(pg1))

			snapshot := internalcache.NewTestSnapshotWithPodGroups(pods, []*v1.Node{st.MakeNode().Name("node1").Capacity(onePodRes).Obj()}, allPgs, nil)

			schedFwk, err := tf.NewFramework(ctx, registeredPlugins, "",
				frameworkruntime.WithClientSet(cs),
				frameworkruntime.WithEventRecorder(&events.FakeRecorder{}),
				frameworkruntime.WithInformerFactory(informerFactory),
				frameworkruntime.WithPodNominator(internalqueue.NewSchedulingQueue(nil, informerFactory)),
				frameworkruntime.WithSnapshotSharedLister(snapshot),
				frameworkruntime.WithMutableSnapshotLister(snapshot),
				frameworkruntime.WithLogger(logger),
				frameworkruntime.WithWaitingPods(frameworkruntime.NewWaitingPodsMap()),
				frameworkruntime.WithPodsInPreBind(frameworkruntime.NewPodsInPreBindMap()),
				frameworkruntime.WithPodGroupManager(cache),
				frameworkruntime.WithPreemptionManager(func(fh fwk.Handle) fwk.PreemptionManager {
					return preemption.NewPreemptionManager(fh, tt.features)
				}),
			)
			if err != nil {
				t.Fatal(err)
			}

			p, err := New(ctx, getDefaultDefaultPreemptionArgs(), schedFwk, tt.features)
			if err != nil {
				t.Fatal(err)
			}

			finishPreemption := make(chan struct{})
			executor := p.Executor.(*preemption.Executor)
			executor.PreemptPod = func(ctx context.Context, c fwk.PreemptionCandidate, preemptor preemption.ExecutorPreemptor, victim *v1.Pod, pluginName string) (bool, error) {
				<-finishPreemption
				return true, nil
			}

			state := framework.NewCycleState()
			if _, status, _ := schedFwk.RunPreFilterPlugins(ctx, state, tt.podToTriggerPreemption); !status.IsSuccess() {
				t.Errorf("Unexpected PreFilter Status: %v", status)
			}

			if tt.triggerPodGroup {
				var pgSchedulingFunc fwk.PodGroupSchedulingFunc = func(_ context.Context, _ fwk.PodGroupCycleState) (*fwk.PodGroupAssignments, *fwk.Status) {
					nodeInfo, _ := schedFwk.SnapshotSharedLister().NodeInfos().Get("node1")
					if len(nodeInfo.GetPods()) == 0 {
						triggerPodInfo, _ := framework.NewPodInfo(tt.podToTriggerPreemption)
						return &fwk.PodGroupAssignments{
							ProposedAssignments: []fwk.ProposedAssignment{
								&mockProposedAssignment{
									podInfo:    triggerPodInfo,
									nodeName:   "node1",
									cycleState: framework.NewCycleState(),
								},
							},
						}, fwk.NewStatus(fwk.Success)
					}
					return nil, fwk.NewStatus(fwk.Unschedulable, "need to preempt")
				}
				p.PodGroupPostFilter(ctx, state, pgInfo, pgSchedulingFunc)
			} else {
				p.PostFilter(ctx, state, tt.podToTriggerPreemption, filteredNodesStatuses)
			}

			status := p.PreEnqueue(ctx, tt.podToCheck)
			close(finishPreemption)

			if diff := cmp.Diff(tt.wantStatus, status); diff != "" {
				t.Errorf("Unexpected status (-want, +got):\n%s", diff)
			}
		})
	}
}

func TestDefaultPreemption_PodGroupPostFilter_ErrorWrapping(t *testing.T) {
	preemptorPods := []*v1.Pod{st.MakePod().Name("p").UID("p").Priority(highPriority).Obj()}

	tests := []struct {
		name                    string
		enableCompositePodGroup bool
		pgInfo                  *framework.PodGroupInfo
	}{
		{
			name:                    "PodGroup preemptor",
			enableCompositePodGroup: false,
			pgInfo:                  tf.NewLeafPodGroupInfo(st.MakePodGroup().Name("preemptor-pg").Priority(highPriority).Obj(), preemptorPods...),
		},
		{
			name:                    "CompositePodGroup preemptor",
			enableCompositePodGroup: true,
			pgInfo: tf.NewCompositePodGroupInfo(
				st.MakeCompositePodGroup().Name("cpg").Priority(highPriority).Obj(),
				tf.NewLeafPodGroupInfo(st.MakePodGroup().Name("leaf-pg").ParentCompositePodGroup("cpg").Priority(highPriority).Obj(), preemptorPods...),
			),
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
				features.GenericWorkload:                 true,
				features.TopologyAwareWorkloadScheduling: tt.enableCompositePodGroup,
				features.CompositePodGroup:               tt.enableCompositePodGroup,
			})

			logger, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			// Create a node and a pod with an empty UID to induce a raw cache failure during preemption.
			node := st.MakeNode().Name("node1").Capacity(veryLargeRes).Obj()
			invalidPod := st.MakePod().Name("pod-empty-uid").UID("").Node("node1").Priority(lowPriority).Obj()
			testPods := []*v1.Pod{invalidPod}
			nodes := []*v1.Node{node}

			pgs, cpgs := extractGroups(tt.pgInfo)

			clientObjs := []runtime.Object{invalidPod}
			for _, pg := range pgs {
				clientObjs = append(clientObjs, pg)
			}
			for _, cpg := range cpgs {
				clientObjs = append(clientObjs, cpg)
			}
			client := clientsetfake.NewClientset(clientObjs...)

			cache := internalcache.New(ctx, nil, true, tt.enableCompositePodGroup)
			for _, pg := range pgs {
				cache.AddGenericPodGroup(fwk.NewGenericPodGroup(pg))
			}
			for _, cpg := range cpgs {
				cache.AddGenericPodGroup(fwk.NewGenericCompositePodGroup(cpg))
			}

			snapshot := internalcache.NewTestSnapshotWithPodGroups(testPods, nodes, pgs, cpgs)

			informerFactory := informers.NewSharedInformerFactory(client, 0)
			registeredPlugins := []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			}

			features := feature.Features{
				EnableGenericWorkload:   true,
				EnableCompositePodGroup: tt.enableCompositePodGroup,
			}

			f, err := tf.NewFramework(ctx, registeredPlugins, "",
				frameworkruntime.WithClientSet(client),
				frameworkruntime.WithSnapshotSharedLister(snapshot),
				frameworkruntime.WithMutableSnapshotLister(snapshot),
				frameworkruntime.WithInformerFactory(informerFactory),
				frameworkruntime.WithPodNominator(internalqueue.NewSchedulingQueue(nil, informerFactory)),
				frameworkruntime.WithLogger(logger),
				frameworkruntime.WithPodGroupManager(cache),
				frameworkruntime.WithPreemptionManager(func(fh fwk.Handle) fwk.PreemptionManager {
					return preemption.NewPreemptionManager(fh, features)
				}),
			)
			if err != nil {
				t.Fatal(err)
			}
			pl, err := New(ctx, getDefaultDefaultPreemptionArgs(), f, features)
			if err != nil {
				t.Fatal(err)
			}

			mockSchedulingFunc := func(ctx context.Context, _ fwk.PodGroupCycleState) (*fwk.PodGroupAssignments, *fwk.Status) {
				return nil, fwk.NewStatus(fwk.Unschedulable)
			}

			state := framework.NewCycleState()
			_, gotStatus := pl.PodGroupPostFilter(ctx, state, tt.pgInfo, mockSchedulingFunc)

			if gotStatus.Code() != fwk.Error {
				t.Fatalf("Expected status code %v, got status: %v", fwk.Error, gotStatus)
			}

			expectedMsg := "pod group preemption: cannot get cache key for pod with empty UID"
			gotMsg := gotStatus.Message()
			if gotMsg != expectedMsg {
				t.Errorf("Expected wrapped error message %q, got %q", expectedMsg, gotMsg)
			}
		})
	}
}

func TestDefaultPreemption_PodGroupPostFilter_InvalidSnapshot(t *testing.T) {
	tests := []struct {
		name               string
		isCPG              bool
		endMutationError   error
		startMutationError error
		expectedMsg        string
	}{
		{
			name:               "PodGroup start mutation error",
			isCPG:              false,
			endMutationError:   nil,
			startMutationError: errors.New("start mutation error"),
			expectedMsg:        "pod group preemption: failed to start mutations: start mutation error",
		},
		{
			name:               "PodGroup end mutation error",
			isCPG:              false,
			endMutationError:   errors.New("end mutation error"),
			startMutationError: nil,
			expectedMsg:        "pod group preemption: failed to end mutations: end mutation error",
		},
		{
			name:               "CompositePodGroup start mutation error",
			isCPG:              true,
			endMutationError:   nil,
			startMutationError: errors.New("start mutation error"),
			expectedMsg:        "pod group preemption: failed to start mutations: start mutation error",
		},
		{
			name:               "CompositePodGroup end mutation error",
			isCPG:              true,
			endMutationError:   errors.New("end mutation error"),
			startMutationError: nil,
			expectedMsg:        "pod group preemption: failed to end mutations: end mutation error",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			logger, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			node := st.MakeNode().Name("node1").Capacity(veryLargeRes).Obj()
			pod := st.MakePod().Name("pod1").UID("pod1").Node("node1").Priority(lowPriority).Obj()
			testPods := []*v1.Pod{pod}
			nodes := []*v1.Node{node}

			var pg *v1beta1.PodGroup
			var cpg *v1beta1.CompositePodGroup
			var client *clientsetfake.Clientset
			var cache internalcache.Cache
			var snapshot *internalcache.Snapshot

			if !tt.isCPG {
				pg = st.MakePodGroup().Name("preemptor-pg-ok").Priority(highPriority).Obj()
				client = clientsetfake.NewClientset(pod, pg)
				cache = internalcache.New(ctx, nil, true, false)
				cache.AddGenericPodGroup(fwk.NewGenericPodGroup(pg))
				snapshot = internalcache.NewTestSnapshotWithPodGroups(testPods, nodes, []*v1beta1.PodGroup{pg}, nil)
			} else {
				cpg = st.MakeCompositePodGroup().Name("cpg").Priority(highPriority).Obj()
				pg = st.MakePodGroup().Name("preemptor-pg-ok").ParentCompositePodGroup(cpg.Name).Priority(highPriority).Obj()
				client = clientsetfake.NewClientset(pod)
				cache = internalcache.New(ctx, nil, true, true /* compositePodGroupEnabled */)
				snapshot = internalcache.NewTestSnapshotWithPodGroups(testPods, nodes, nil, []*v1beta1.CompositePodGroup{cpg})
			}

			informerFactory := informers.NewSharedInformerFactory(client, 0)
			registeredPlugins := []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			}

			features := feature.Features{
				EnableGenericWorkload:   true,
				EnableCompositePodGroup: tt.isCPG,
			}

			f, err := tf.NewFramework(ctx, registeredPlugins, "",
				frameworkruntime.WithClientSet(client),
				frameworkruntime.WithSnapshotSharedLister(snapshot),
				frameworkruntime.WithMutableSnapshotLister(&mockMutableSnapshotLister{MutableSnapshotSharedLister: snapshot, startMutationError: tt.startMutationError, endMutationError: tt.endMutationError}),
				frameworkruntime.WithInformerFactory(informerFactory),
				frameworkruntime.WithPodNominator(internalqueue.NewSchedulingQueue(nil, informerFactory)),
				frameworkruntime.WithLogger(logger),
				frameworkruntime.WithPodGroupManager(cache),
				frameworkruntime.WithPreemptionManager(func(fh fwk.Handle) fwk.PreemptionManager {
					return preemption.NewPreemptionManager(fh, features)
				}),
			)
			if err != nil {
				t.Fatal(err)
			}
			pl, err := New(ctx, getDefaultDefaultPreemptionArgs(), f, features)
			if err != nil {
				t.Fatal(err)
			}

			preemptorPods := []*v1.Pod{st.MakePod().Name("p").UID("p").PodGroupName(pg.Name).Priority(highPriority).Obj()}
			mockSchedulingFunc := func(ctx context.Context, _ fwk.PodGroupCycleState) (*fwk.PodGroupAssignments, *fwk.Status) {
				return nil, fwk.NewStatus(fwk.Unschedulable)
			}

			var pgInfo *framework.PodGroupInfo
			if !tt.isCPG {
				pgInfo = tf.NewLeafPodGroupInfo(pg, preemptorPods...)
			} else {
				pgInfo = tf.NewCompositePodGroupInfo(cpg, tf.NewLeafPodGroupInfo(pg, preemptorPods...))
			}
			state := framework.NewCycleState()
			_, gotStatus := pl.PodGroupPostFilter(ctx, state, pgInfo, mockSchedulingFunc)
			if gotStatus.Code() != fwk.Error {
				t.Fatalf("Expected status code %v, got status: %v", fwk.Error, gotStatus)
			}
			if gotStatus.Message() != tt.expectedMsg {
				t.Errorf("Expected error message %q, got %q", tt.expectedMsg, gotStatus.Message())
			}
		})
	}
}

func TestDefaultPreemption_PodGroupPostFilter_CompositePodGroup(t *testing.T) {
	logger, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	cpg := st.MakeCompositePodGroup().Name("cpg").Priority(highPriority).Obj()
	pgOk := st.MakePodGroup().Name("preemptor-pg-ok").ParentCompositePodGroup(cpg.Name).Priority(highPriority).Obj()
	client := clientsetfake.NewClientset(pgOk)
	informerFactory := informers.NewSharedInformerFactory(client, 0)
	registeredPlugins := []tf.RegisterPluginFunc{
		tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
		tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
	}

	cache := internalcache.New(ctx, nil, true, true /* compositePodGroupEnabled */)
	cache.AddGenericPodGroup(fwk.NewGenericPodGroup(pgOk))

	features := feature.Features{
		EnableGenericWorkload:                 true,
		EnableTopologyAwareWorkloadScheduling: true,
		EnableCompositePodGroup:               true,
	}

	snapshot := internalcache.NewEmptySnapshot()
	f, err := tf.NewFramework(ctx, registeredPlugins, "",
		frameworkruntime.WithClientSet(client),
		frameworkruntime.WithSnapshotSharedLister(snapshot),
		frameworkruntime.WithMutableSnapshotLister(snapshot),
		frameworkruntime.WithInformerFactory(informerFactory),
		frameworkruntime.WithLogger(logger),
		frameworkruntime.WithPodGroupManager(cache),
		frameworkruntime.WithPreemptionManager(func(fh fwk.Handle) fwk.PreemptionManager {
			return preemption.NewPreemptionManager(fh, features)
		}),
	)
	if err != nil {
		t.Fatal(err)
	}
	pl, err := New(ctx, getDefaultDefaultPreemptionArgs(), f, features)
	if err != nil {
		t.Fatal(err)
	}

	preemptorPods := []*v1.Pod{st.MakePod().Name("p").UID("p").PodGroupName(pgOk.Name).Priority(highPriority).Obj()}
	mockSchedulingFunc := func(ctx context.Context, _ fwk.PodGroupCycleState) (*fwk.PodGroupAssignments, *fwk.Status) {
		return nil, nil
	}

	pgInfo := tf.NewCompositePodGroupInfo(cpg, tf.NewLeafPodGroupInfo(pgOk, preemptorPods...))

	_, gotStatus := pl.PodGroupPostFilter(ctx, framework.NewCycleState(), pgInfo, mockSchedulingFunc)
	if gotStatus.Code() != fwk.Unschedulable {
		t.Fatalf("Expected status code %v, got status: %v", fwk.Unschedulable, gotStatus)
	}
	expectedMsg := "pod group preemption: No preemption victims found for incoming preemptor"
	if gotStatus.Message() != expectedMsg {
		t.Errorf("Expected error message %q, got %q", expectedMsg, gotStatus.Message())
	}
}

type mockMutableSnapshotLister struct {
	fwk.MutableSnapshotSharedLister
	startMutationError error
	endMutationError   error
}

func (m *mockMutableSnapshotLister) AddPod(podInfo fwk.PodInfo, nodeName string) error {
	return nil
}

func (m *mockMutableSnapshotLister) RemovePod(logger klog.Logger, pod *v1.Pod, nodeName string) error {
	return nil
}

func (m *mockMutableSnapshotLister) StartMutations() error {
	return m.startMutationError
}

func (m *mockMutableSnapshotLister) EndMutations() error {
	return m.endMutationError
}

type mockPodGroupEvaluator struct {
	status *fwk.Status
}

func (m *mockPodGroupEvaluator) Preempt(ctx context.Context, pgInfo fwk.PodGroupInfo, podGroupSchedulingFunc fwk.PodGroupSchedulingFunc) (*fwk.PodGroupPostFilterResult, *fwk.Status) {
	return nil, m.status
}

type mockHandle struct {
	fwk.Handle
}

func (m *mockHandle) MutableSnapshotSharedLister() fwk.MutableSnapshotSharedLister {
	return &mockMutableSnapshotLister{}
}

func TestDefaultPreemption_PodGroupPostFilter_WorkloadPreemptionAttempts(t *testing.T) {
	tests := []struct {
		name          string
		status        *fwk.Status
		isCPG         bool
		wantPreemptor string
	}{
		{
			name:          "podgroup preemption success",
			status:        fwk.NewStatus(fwk.Success),
			isCPG:         false,
			wantPreemptor: metrics.PodGroup,
		},
		{
			name:          "compositepodgroup preemption success",
			status:        fwk.NewStatus(fwk.Success),
			isCPG:         true,
			wantPreemptor: metrics.CompositePodGroup,
		},
		{
			name:          "podgroup preemption unschedulable",
			status:        fwk.NewStatus(fwk.Unschedulable),
			isCPG:         false,
			wantPreemptor: metrics.PodGroup,
		},
		{
			name:          "compositepodgroup preemption unschedulable",
			status:        fwk.NewStatus(fwk.Unschedulable),
			isCPG:         true,
			wantPreemptor: metrics.CompositePodGroup,
		},
		{
			name:          "podgroup preemption error",
			status:        fwk.NewStatus(fwk.Error),
			isCPG:         false,
			wantPreemptor: metrics.PodGroup,
		},
		{
			name:          "compositepodgroup preemption error",
			status:        fwk.NewStatus(fwk.Error),
			isCPG:         true,
			wantPreemptor: metrics.CompositePodGroup,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			testRegistry := componentmetrics.NewKubeRegistry()
			testRegistry.MustRegister(metrics.WorkloadPreemptionAttempts)

			pl := &DefaultPreemption{
				fh:                &mockHandle{},
				podGroupEvaluator: &mockPodGroupEvaluator{status: tt.status},
			}

			expectedStatus := tt.status.Code().String()
			stateBefore := captureWorkloadPreemptionAttempts(testRegistry, expectedStatus, tt.wantPreemptor)

			var pgInfo *framework.PodGroupInfo
			if tt.isCPG {
				pgInfo = tf.NewCompositePodGroupInfo(st.MakeCompositePodGroup().Obj())
			} else {
				pgInfo = tf.NewLeafPodGroupInfo(st.MakePodGroup().Obj())
			}
			pl.PodGroupPostFilter(ctx, nil, pgInfo, nil)

			stateAfter := captureWorkloadPreemptionAttempts(testRegistry, expectedStatus, tt.wantPreemptor)

			diff := stateAfter.count - stateBefore.count
			if diff != 1 {
				t.Errorf("Expected %s count delta for %s to be 1, got %d", expectedStatus, tt.wantPreemptor, diff)
			}
		})
	}
}

type workloadPreemptionAttemptsState struct {
	count uint64
}

func captureWorkloadPreemptionAttempts(g componentmetrics.Gatherer, status, preemptorType string) workloadPreemptionAttemptsState {
	state := workloadPreemptionAttemptsState{}
	if count, err := getCounterFromGatherer(g, "scheduler_workload_preemption_attempts_total", status, preemptorType); err == nil {
		state.count = count
	}
	return state
}

func getCounterFromGatherer(g componentmetrics.Gatherer, name string, resultLabelValue, preemptorType string) (uint64, error) {
	vals, err := testutil.GetCounterValuesFromGatherer(g, name, map[string]string{"preemptor": preemptorType}, "result")
	if err != nil {
		return 0, err
	}
	return uint64(vals[resultLabelValue]), nil
}

// extractGroups is an auxiliary method to extract all PodGroups and CompositePodGroups
// API objects from a PodGroupInfo, useful for setting up tests.
func extractGroups(pgInfo *framework.PodGroupInfo) ([]*v1beta1.PodGroup, []*v1beta1.CompositePodGroup) {
	var pgs []*v1beta1.PodGroup
	var cpgs []*v1beta1.CompositePodGroup

	var traverse func(info *framework.PodGroupInfo)
	traverse = func(info *framework.PodGroupInfo) {
		if info == nil {
			return
		}
		if info.PodGroup != nil {
			pgs = append(pgs, info.PodGroup)
		}
		if info.CompositePodGroup != nil {
			cpgs = append(cpgs, info.CompositePodGroup)
		}
		for _, child := range info.Children() {
			traverse(child)
		}
	}
	traverse(pgInfo)
	return pgs, cpgs
}

type fakeVictim struct {
	pods []fwk.PodInfo
}

var _ fwk.PreemptionVictim = &fakeVictim{}

func (v *fakeVictim) Pods() []fwk.PodInfo {
	return v.pods
}

func (v *fakeVictim) NumPDBViolations() int {
	return 0
}

func (v *fakeVictim) Type() fwk.EntityKeyType {
	return fwk.PodKeyType
}

type mockPreemptionManager struct {
	fwk.PreemptionManager
	fwk.PreemptionExecutor

	victims           []fwk.PreemptionVictim
	reprieveFilter    fwk.ReprieveFilter
	compareVictimSets func(set1, set2 []fwk.PreemptionVictim) int
	candidate         fwk.PreemptionCandidate
}

func (m *mockPreemptionManager) GenerateVictims(_ context.Context, pgi fwk.PodGroupInfo) ([]fwk.PreemptionVictim, *fwk.Status) {
	return m.victims, nil
}

func (m *mockPreemptionManager) Executor() fwk.PreemptionExecutor {
	return m
}

func (m *mockPreemptionManager) NewReprieveFilter(ctx context.Context, allVictims []fwk.PreemptionVictim) fwk.ReprieveFilter {
	if m.reprieveFilter != nil {
		return m.reprieveFilter
	}
	return m.PreemptionManager.NewReprieveFilter(ctx, allVictims)
}

// CompareVictimSets delegates to the custom comparator when set so tests can verify
// RankNodes against non-default victim ordering logic.
func (m *mockPreemptionManager) CompareVictimSets(ctx context.Context, set1, set2 []fwk.PreemptionVictim) int {
	if m.compareVictimSets != nil {
		return m.compareVictimSets(set1, set2)
	}
	return m.PreemptionManager.CompareVictimSets(ctx, set1, set2)
}

func (m *mockPreemptionManager) ActuatePodGroupPreemption(_ context.Context, candidate fwk.PreemptionCandidate, _ fwk.PodGroupInfo, _ string) *fwk.Status {
	m.candidate = candidate
	return nil
}

type maxReprievesFilter struct {
	remainingReprieves        int
	shouldAttemptReprievalErr error
	onReprievedErr            error
}

func (f *maxReprievesFilter) ShouldAttemptReprieval(_ context.Context, _ fwk.PreemptionVictim) (bool, error) {
	if f.shouldAttemptReprievalErr != nil {
		return false, f.shouldAttemptReprievalErr
	}
	return f.remainingReprieves > 0, nil
}

func (f *maxReprievesFilter) OnVictimReprieved(_ context.Context, _ fwk.PreemptionVictim) error {
	if f.onReprievedErr != nil {
		return f.onReprievedErr
	}
	f.remainingReprieves--
	return nil
}

func TestDefaultPreemption_PodGroupPostFilter_CustomPreemptionManager(t *testing.T) {
	featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
		features.GenericWorkload: true,
	})
	features := feature.NewSchedulerFeaturesFromGates(utilfeature.DefaultFeatureGate)

	cpuResource := func(val int) map[v1.ResourceName]string {
		return map[v1.ResourceName]string{
			v1.ResourceCPU: strconv.Itoa(val),
		}
	}

	node := st.MakeNode().Name("node1").Capacity(cpuResource(10)).Obj()
	nodes := []*v1.Node{node}

	preemptorPods := []*v1.Pod{
		st.MakePod().Name("preemptor-pod-1").UID("preemptor-pod-1").Namespace(v1.NamespaceDefault).Req(cpuResource(3)).Obj(),
		st.MakePod().Name("preemptor-pod-2").UID("preemptor-pod-2").Namespace(v1.NamespaceDefault).Req(cpuResource(3)).Obj(),
	}

	makeVictim := func(name string, cpu int) *v1.Pod {
		return st.MakePod().Name(name).UID(name).Namespace(v1.NamespaceDefault).Node("node1").Req(cpuResource(cpu)).Obj()
	}

	tests := []struct {
		name                string
		initialVictims      [][]*v1.Pod
		reprieveFilter      fwk.ReprieveFilter
		expectedVictimNames []string
		expectedStatus      *fwk.Status
	}{
		{
			name: "reprieves only the first victim",
			initialVictims: [][]*v1.Pod{
				{makeVictim("victim-1", 6)},
				{makeVictim("victim-2", 1)},
			},
			expectedVictimNames: []string{"victim-1"},
		},
		{
			name: "reprieves only the second victim",
			initialVictims: [][]*v1.Pod{
				{makeVictim("victim-1", 1)},
				{makeVictim("victim-2", 6)},
			},
			expectedVictimNames: []string{"victim-2"},
		},
		{
			name: "victim is atomic",
			initialVictims: [][]*v1.Pod{
				{makeVictim("victim-1a", 4), makeVictim("victim-1b", 4)},
			},
			expectedVictimNames: []string{"victim-1a", "victim-1b"},
		},
		{
			name: "later victim in list is reprieved first",
			initialVictims: [][]*v1.Pod{
				{makeVictim("victim-1", 4)},
				{makeVictim("victim-2", 4)},
			},
			expectedVictimNames: []string{"victim-1"},
		},
		{
			name: "large victim last, reprieves large victim, preempts two small victims",
			initialVictims: [][]*v1.Pod{
				{makeVictim("victim-small-1", 2)},
				{makeVictim("victim-small-2", 2)},
				{makeVictim("victim-large", 4)},
			},
			expectedVictimNames: []string{"victim-small-2", "victim-small-1"},
		},
		{
			name: "large victim first, reprieves two small victims, preempts large victim",
			initialVictims: [][]*v1.Pod{
				{makeVictim("victim-large", 4)},
				{makeVictim("victim-small-1", 2)},
				{makeVictim("victim-small-2", 2)},
			},
			expectedVictimNames: []string{"victim-large"},
		},
		{
			name: "custom ReprieveFilter limiting the number of reprieved victims",
			initialVictims: [][]*v1.Pod{
				{makeVictim("victim-1", 1)},
				{makeVictim("victim-2", 1)},
				{makeVictim("victim-3", 1)},
				{makeVictim("victim-4", 1)},
				{makeVictim("victim-5", 1)},
			},
			reprieveFilter:      &maxReprievesFilter{remainingReprieves: 2},
			expectedVictimNames: []string{"victim-3", "victim-2", "victim-1"},
		},
		{
			name: "no reprieveFilter doesn't limit the number of reprieved victims",
			initialVictims: [][]*v1.Pod{
				{makeVictim("victim-1", 1)},
				{makeVictim("victim-2", 1)},
				{makeVictim("victim-3", 1)},
				{makeVictim("victim-4", 1)},
				{makeVictim("victim-5", 1)},
			},
			expectedVictimNames: []string{"victim-1"},
		},
		{
			name: "error from ShouldAttemptReprieval results in error status",
			initialVictims: [][]*v1.Pod{
				{makeVictim("victim-1", 6)},
				{makeVictim("victim-2", 1)},
			},
			reprieveFilter: &maxReprievesFilter{
				shouldAttemptReprievalErr: errors.New("should attempt reprieval error"),
			},
			expectedStatus: fwk.AsStatus(errors.New("should attempt reprieval error")),
		},
		{
			name: "error from OnVictimReprieved results in error status",
			initialVictims: [][]*v1.Pod{
				{makeVictim("victim-1", 6)},
				{makeVictim("victim-2", 1)},
			},
			reprieveFilter: &maxReprievesFilter{
				remainingReprieves: 1,
				onReprievedErr:     errors.New("reprieve error"),
			},
			expectedStatus: fwk.AsStatus(errors.New("reprieve error")),
		},
		{
			name:           "empty victims results in unschedulable",
			expectedStatus: fwk.NewStatus(fwk.Unschedulable),
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			logger, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			var allPods []*v1.Pod
			for _, v := range tt.initialVictims {
				allPods = append(allPods, v...)
			}

			pg := st.MakePodGroup().Name("preemptor-pg").Namespace(v1.NamespaceDefault).Priority(highPriority).Obj()
			pgInfo := tf.NewLeafPodGroupInfo(pg, preemptorPods...)

			clientObjs := make([]runtime.Object, 0, len(allPods)+1)
			clientObjs = append(clientObjs, pg)
			for _, pod := range allPods {
				clientObjs = append(clientObjs, pod)
			}
			client := clientsetfake.NewClientset(clientObjs...)
			informerFactory := informers.NewSharedInformerFactory(client, 0)
			cache := internalcache.New(ctx, nil, true, false)
			cache.AddGenericPodGroup(fwk.NewGenericPodGroup(pg))

			snapshot := internalcache.NewTestSnapshotWithPodGroups(allPods, nodes, []*v1beta1.PodGroup{pg}, nil)

			victims := make([]fwk.PreemptionVictim, len(tt.initialVictims))
			for i, victimPods := range tt.initialVictims {
				podInfos := make([]fwk.PodInfo, len(victimPods))
				for j, pod := range victimPods {
					pi, err := framework.NewPodInfo(pod)
					if err != nil {
						t.Fatal(err)
					}
					podInfos[j] = pi
				}
				victims[i] = &fakeVictim{
					pods: podInfos,
				}
			}

			manager := &mockPreemptionManager{
				victims:        victims,
				reprieveFilter: tt.reprieveFilter,
			}
			registeredPlugins := []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
				tf.RegisterPluginAsExtensions(noderesources.Name, nodeResourcesFitFunc, "Filter", "PreFilter"),
			}

			schedFwk, err := tf.NewFramework(ctx, registeredPlugins, "",
				frameworkruntime.WithClientSet(client),
				frameworkruntime.WithSnapshotSharedLister(snapshot),
				frameworkruntime.WithMutableSnapshotLister(snapshot),
				frameworkruntime.WithInformerFactory(informerFactory),
				frameworkruntime.WithPodNominator(internalqueue.NewSchedulingQueue(nil, informerFactory)),
				frameworkruntime.WithLogger(logger),
				frameworkruntime.WithPodGroupManager(cache),
				frameworkruntime.WithPreemptionManager(func(fh fwk.Handle) fwk.PreemptionManager {
					m := preemption.NewPreemptionManager(fh, features)
					manager.PreemptionManager = m
					manager.PreemptionExecutor = m.Executor()
					return manager
				}),
			)
			if err != nil {
				t.Fatal(err)
			}

			pl, err := New(ctx, getDefaultDefaultPreemptionArgs(), schedFwk, features)
			if err != nil {
				t.Fatal(err)
			}

			outerState := framework.NewCycleState()
			schedulingFunc := func(ctx context.Context, innerState fwk.PodGroupCycleState) (*fwk.PodGroupAssignments, *fwk.Status) {
				if _, err := outerState.Read(preemption.PodGroupPreemptionStateKey); !errors.Is(err, fwk.ErrNotFound) {
					t.Errorf("expected outer PodGroupCycleState not to contain %q during schedulingFunc, got err: %v", preemption.PodGroupPreemptionStateKey, err)
				}
				if innerState == nil {
					t.Fatal("expected non-nil inner PodGroupCycleState in schedulingFunc")
				}
				if _, err := innerState.Read(preemption.PodGroupPreemptionStateKey); err != nil {
					t.Errorf("expected inner PodGroupCycleState to contain %q during schedulingFunc, got err: %v", preemption.PodGroupPreemptionStateKey, err)
				}
				var assignments []fwk.ProposedAssignment
				for _, preemptorPod := range preemptorPods {
					cs := framework.NewCycleState()
					cs.SetPodGroupCycleState(innerState)
					if _, s, _ := schedFwk.RunPreFilterPlugins(ctx, cs, preemptorPod); !s.IsSuccess() {
						return nil, s
					}
					preemptorPodInfo, _ := framework.NewPodInfo(preemptorPod)
					assignments = append(assignments, &mockProposedAssignment{
						nodeName:   node.Name,
						podInfo:    preemptorPodInfo,
						cycleState: cs,
					})
				}
				return &fwk.PodGroupAssignments{ProposedAssignments: assignments}, nil
			}

			postFilterResult, status := pl.PodGroupPostFilter(ctx, outerState, pgInfo, schedulingFunc)
			if status.Code() != tt.expectedStatus.Code() {
				t.Fatalf("Expected status %s, got %s", tt.expectedStatus.Code(), status.Code())
			}
			if !status.IsSuccess() {
				return
			}

			if manager.candidate == nil {
				t.Fatal("Expected savedCandidate to be non-nil")
			}

			candidateVictims := manager.candidate.Victims()
			if candidateVictims == nil {
				t.Fatal("Expected non-nil victims in savedCandidate")
			}
			actualVictimNames := make([]string, 0, len(candidateVictims.Pods))
			for _, pod := range candidateVictims.Pods {
				actualVictimNames = append(actualVictimNames, pod.Name)
			}
			if diff := cmp.Diff(tt.expectedVictimNames, actualVictimNames); diff != "" {
				t.Errorf("Unexpected victims (-want, +got):\n%s", diff)
			}

			for _, pod := range allPods {
				if _, err := client.CoreV1().Pods(pod.Namespace).Get(ctx, pod.Name, metav1.GetOptions{}); err != nil {
					t.Errorf("Expected pod %s to still exist in client, got error: %v", pod.Name, err)
				}
			}

			actualAssignments := map[string]string{}
			for key, nomInfo := range postFilterResult.NominatingInfos {
				actualAssignments[key.Name] = nomInfo.NominatedNodeName
			}
			expectedAssignments := map[string]string{}
			for _, preemptorPod := range preemptorPods {
				expectedAssignments[preemptorPod.Name] = node.Name
			}

			if diff := cmp.Diff(expectedAssignments, actualAssignments); diff != "" {
				t.Fatalf("Unexpected assignments (-want, +got):\n%s", diff)
			}
		})
	}
}

type testPreemptionVictim struct {
	preemption.Victim
	pdbViolations int
}

func (v *testPreemptionVictim) NumPDBViolations() int {
	return v.pdbViolations
}

type rankedNode struct {
	Node string
	Rank int
}

type podGroupPreemptionRankNodesTestCase struct {
	name                       string
	nodeNames                  []string
	victims                    []fwk.PreemptionVictim
	withoutPreemptionState     bool
	expectedRankNodesCode      fwk.Code
	expectedInitialRanked      []rankedNode
	reserveNode                string
	expectedRankedAfterReserve []rankedNode
	// reserveInvalidatesRanks tells whether Reserve reports changed node ranks, which it
	// only has to when it changes the rank of a node other than the one it reserves.
	reserveInvalidatesRanks bool
	// unreserveInvalidatesRanks tells whether Unreserve reports changed node ranks.
	unreserveInvalidatesRanks bool
}

// rankInvalidationRecorder counts the reports of changed node ranks.
type rankInvalidationRecorder struct {
	invalidations int
}

func (r *rankInvalidationRecorder) InvalidateNodeRanks() {
	r.invalidations++
}

func TestDefaultPreemption_PodGroupPreemptionRankNodes(t *testing.T) {
	makeVictim := func(priority int32, keyType fwk.EntityKeyType, pdbViolations int, pods ...*v1.Pod) fwk.PreemptionVictim {
		podInfos := make([]fwk.PodInfo, 0, len(pods))
		for _, p := range pods {
			pi, err := framework.NewPodInfo(p)
			if err != nil {
				t.Fatal(err)
			}
			podInfos = append(podInfos, pi)
		}
		v, err := preemption.NewVictim(podInfos, priority, keyType)
		if err != nil {
			t.Fatal(err)
		}
		return &testPreemptionVictim{
			Victim:        v,
			pdbViolations: pdbViolations,
		}
	}

	tests := []podGroupPreemptionRankNodesTestCase{
		{
			name:                   "normal scheduling cycle without PodGroupPreemptionState returns Skip",
			nodeNames:              []string{"node-1", "node-2"},
			withoutPreemptionState: true,
			expectedRankNodesCode:  fwk.Skip,
		},
		{
			name:      "all candidate nodes have zero victims",
			nodeNames: []string{"node-1", "node-2", "node-3"},
			expectedInitialRanked: []rankedNode{
				{Node: "node-1", Rank: 0},
				{Node: "node-2", Rank: 0},
				{Node: "node-3", Rank: 0},
			},
		},
		{
			name:      "tied victim sets (CompareVictimSets == 0) receive identical ranks and preserve input order",
			nodeNames: []string{"node-high", "node-tie-1", "node-tie-2"},
			victims: []fwk.PreemptionVictim{
				makeVictim(10, fwk.PodKeyType, 0, st.MakePod().Name("victim-tie-1").UID("victim-tie-1").Node("node-tie-1").Priority(10).Obj()),
				makeVictim(10, fwk.PodKeyType, 0, st.MakePod().Name("victim-tie-2").UID("victim-tie-2").Node("node-tie-2").Priority(10).Obj()),
				makeVictim(20, fwk.PodKeyType, 0, st.MakePod().Name("victim-high").UID("victim-high").Node("node-high").Priority(20).Obj()),
			},
			expectedInitialRanked: []rankedNode{
				{Node: "node-tie-1", Rank: 1},
				{Node: "node-tie-2", Rank: 1},
				{Node: "node-high", Rank: 2},
			},
		},
		{
			name:      "multiple victims on a single node merge PDB-violating and non-violating runs by priority",
			nodeNames: []string{"node-multi", "node-mid"},
			// In GenerateVictims order, non-violating victims precede PDB-violating victims.
			// Reversing into SurvivingVictimsOnNode places PDB-violating victim-low (priority 5)
			// before non-violating victim-high (priority 20) on node-multi; CompareVictimSets merges
			// both runs so node-multi (1 PDB violation, max priority 20) ranks after node-mid (1 PDB violation, priority 15).
			victims: []fwk.PreemptionVictim{
				makeVictim(20, fwk.PodKeyType, 0, st.MakePod().Name("victim-high").UID("victim-high").Node("node-multi").Priority(20).Obj()),
				makeVictim(5, fwk.PodKeyType, 1, st.MakePod().Name("victim-low").UID("victim-low").Node("node-multi").Priority(5).Obj()),
				makeVictim(15, fwk.PodKeyType, 1, st.MakePod().Name("victim-mid").UID("victim-mid").Node("node-mid").Priority(15).Obj()),
			},
			expectedInitialRanked: []rankedNode{
				{Node: "node-mid", Rank: 1},
				{Node: "node-multi", Rank: 2},
			},
		},
		{
			name:      "free node, standalone pod, multi-node PodGroup, and higher-priority pod with Reserve and Unreserve",
			nodeNames: []string{"node-high", "node-pg-1", "node-pg-2", "node-pod", "node-free"},
			victims: []fwk.PreemptionVictim{
				makeVictim(10, fwk.PodKeyType, 0, st.MakePod().Name("victim-pod").UID("victim-pod").Node("node-pod").Priority(10).Obj()),
				makeVictim(10, fwk.PodGroupKeyType, 0,
					st.MakePod().Name("victim-pg-1").UID("victim-pg-1").Node("node-pg-1").Priority(10).PodGroupName("pg-victim").Obj(),
					st.MakePod().Name("victim-pg-2").UID("victim-pg-2").Node("node-pg-2").Priority(10).PodGroupName("pg-victim").Obj(),
				),
				makeVictim(20, fwk.PodKeyType, 0, st.MakePod().Name("victim-high").UID("victim-high").Node("node-high").Priority(20).Obj()),
			},
			expectedInitialRanked: []rankedNode{
				{Node: "node-free", Rank: 0},
				{Node: "node-pod", Rank: 1},
				{Node: "node-pg-1", Rank: 2},
				{Node: "node-pg-2", Rank: 2},
				{Node: "node-high", Rank: 3},
			},
			reserveNode: "node-pg-1",
			expectedRankedAfterReserve: []rankedNode{
				{Node: "node-pg-1", Rank: 0},
				{Node: "node-pg-2", Rank: 0},
				{Node: "node-free", Rank: 0},
				{Node: "node-pod", Rank: 1},
				{Node: "node-high", Rank: 2},
			},
			// The PodGroup victim takes node-pg-2 along.
			reserveInvalidatesRanks:   true,
			unreserveInvalidatesRanks: true,
		},
		{
			name:      "Reserve and Unreserve on a node with a standalone pod change the rank of that node only",
			nodeNames: []string{"node-high", "node-pod", "node-free"},
			victims: []fwk.PreemptionVictim{
				makeVictim(10, fwk.PodKeyType, 0, st.MakePod().Name("victim-pod").UID("victim-pod").Node("node-pod").Priority(10).Obj()),
				makeVictim(20, fwk.PodKeyType, 0, st.MakePod().Name("victim-high").UID("victim-high").Node("node-high").Priority(20).Obj()),
			},
			expectedInitialRanked: []rankedNode{
				{Node: "node-free", Rank: 0},
				{Node: "node-pod", Rank: 1},
				{Node: "node-high", Rank: 2},
			},
			reserveNode: "node-pod",
			expectedRankedAfterReserve: []rankedNode{
				{Node: "node-pod", Rank: 0},
				{Node: "node-free", Rank: 0},
				{Node: "node-high", Rank: 1},
			},
			// Reserve has nothing to report about the node it reserves, Unreserve reports regardless.
			unreserveInvalidatesRanks: true,
		},
		{
			name:      "Reserve and Unreserve on a node whose PodGroup victim has all its pods there change the rank of that node only",
			nodeNames: []string{"node-pg", "node-free"},
			victims: []fwk.PreemptionVictim{
				makeVictim(10, fwk.PodGroupKeyType, 0,
					st.MakePod().Name("victim-pg-1").UID("victim-pg-1").Node("node-pg").Priority(10).PodGroupName("pg-victim").Obj(),
					st.MakePod().Name("victim-pg-2").UID("victim-pg-2").Node("node-pg").Priority(10).PodGroupName("pg-victim").Obj(),
				),
			},
			expectedInitialRanked: []rankedNode{
				{Node: "node-free", Rank: 0},
				{Node: "node-pg", Rank: 1},
			},
			reserveNode: "node-pg",
			expectedRankedAfterReserve: []rankedNode{
				{Node: "node-pg", Rank: 0},
				{Node: "node-free", Rank: 0},
			},
			unreserveInvalidatesRanks: true,
		},
		{
			name:      "Reserve and Unreserve on a node without victims change no rank",
			nodeNames: []string{"node-pod", "node-free"},
			victims: []fwk.PreemptionVictim{
				makeVictim(10, fwk.PodKeyType, 0, st.MakePod().Name("victim-pod").UID("victim-pod").Node("node-pod").Priority(10).Obj()),
			},
			expectedInitialRanked: []rankedNode{
				{Node: "node-free", Rank: 0},
				{Node: "node-pod", Rank: 1},
			},
			reserveNode: "node-free",
			expectedRankedAfterReserve: []rankedNode{
				{Node: "node-free", Rank: 0},
				{Node: "node-pod", Rank: 1},
			},
		},
	}

	runPodGroupPreemptionRankNodesTests(t, tests, nil)
}

func runPodGroupPreemptionRankNodesTests(
	t *testing.T,
	tests []podGroupPreemptionRankNodesTestCase,
	newPreemptionManager func(fh fwk.Handle, fts feature.Features) fwk.PreemptionManager,
) {
	if newPreemptionManager == nil {
		newPreemptionManager = preemption.NewPreemptionManager
	}
	preemptor1 := st.MakePod().Name("preemptor-1").UID("preemptor-1").Priority(100).Obj()
	preemptor2 := st.MakePod().Name("preemptor-2").UID("preemptor-2").Priority(100).Obj()

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			logger, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			nodes := make([]*v1.Node, 0, len(tt.nodeNames))
			for _, name := range tt.nodeNames {
				nodes = append(nodes, st.MakeNode().Name(name).Obj())
			}

			registeredPlugins := []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			}

			fts := feature.Features{EnableGenericWorkload: true}
			snapshot := internalcache.NewSnapshot(nil, nodes)
			client := clientsetfake.NewClientset()
			informerFactory := informers.NewSharedInformerFactory(client, 0)
			f, err := tf.NewFramework(ctx, registeredPlugins, "",
				frameworkruntime.WithClientSet(client),
				frameworkruntime.WithSnapshotSharedLister(snapshot),
				frameworkruntime.WithMutableSnapshotLister(snapshot),
				frameworkruntime.WithInformerFactory(informerFactory),
				frameworkruntime.WithLogger(logger),
				frameworkruntime.WithPodGroupManager(internalcache.New(ctx, nil, true, false)),
				frameworkruntime.WithPodNominator(internalqueue.NewSchedulingQueue(nil, informerFactory)),
				frameworkruntime.WithPreemptionManager(func(fh fwk.Handle) fwk.PreemptionManager {
					return newPreemptionManager(fh, fts)
				}),
			)
			if err != nil {
				t.Fatal(err)
			}

			pl, err := New(ctx, getDefaultDefaultPreemptionArgs(), f, fts)
			if err != nil {
				t.Fatal(err)
			}
			if pl.rankInvalidator == nil {
				t.Fatal("expected the plugin to report changed node ranks to the framework")
			}
			invalidationRecorder := &rankInvalidationRecorder{}
			pl.rankInvalidator = invalidationRecorder
			checkInvalidations := func(after string, want bool) {
				t.Helper()
				if got := invalidationRecorder.invalidations > 0; got != want {
					t.Errorf("%s reported changed node ranks: got %v, want %v", after, got, want)
				}
				invalidationRecorder.invalidations = 0
			}

			nodeInfos := make([]fwk.NodeInfo, 0, len(nodes))
			for _, n := range nodes {
				ni, err := snapshot.NodeInfos().Get(n.Name)
				if err != nil {
					t.Fatal(err)
				}
				nodeInfos = append(nodeInfos, ni)
			}

			if tt.withoutPreemptionState {
				normalState := framework.NewCycleState()
				if _, status := pl.RankNodes(ctx, normalState, preemptor1, nodeInfos); status.Code() != tt.expectedRankNodesCode {
					t.Fatalf("expected RankNodes status code %v, got %v", tt.expectedRankNodesCode, status.Code())
				}
				return
			}

			preemptState := preemption.NewPodGroupPreemptionState(tt.victims)
			pgState := framework.NewCycleState()
			preemptState.WriteToPodGroupCycleState(pgState)
			newCycleStateWithPreemption := func() fwk.CycleState {
				s := framework.NewCycleState()
				s.SetPodGroupCycleState(pgState)
				return s
			}

			rankAllNodes := func(state fwk.CycleState, pod *v1.Pod) []rankedNode {
				ranked, status := pl.RankNodes(ctx, state, pod, nodeInfos)
				if status.Code() != tt.expectedRankNodesCode {
					t.Fatalf("RankNodes status code = %v, want %v", status.Code(), tt.expectedRankNodesCode)
				}
				got := make([]rankedNode, 0, len(ranked))
				for _, nr := range ranked {
					got = append(got, rankedNode{
						Node: nr.NodeInfo.Node().Name,
						Rank: nr.Rank,
					})
				}
				return got
			}

			state1 := newCycleStateWithPreemption()
			gotInitialRanked := rankAllNodes(state1, preemptor1)
			if diff := cmp.Diff(tt.expectedInitialRanked, gotInitialRanked); diff != "" {
				t.Errorf("Initial ranked nodes mismatch (-want, +got):\n%s", diff)
			}

			if tt.reserveNode == "" {
				return
			}

			if status := pl.Reserve(ctx, state1, preemptor1, tt.reserveNode); !status.IsSuccess() {
				t.Fatalf("Reserve failed: %v", status)
			}
			checkInvalidations("Reserve", tt.reserveInvalidatesRanks)

			state2 := newCycleStateWithPreemption()
			gotAfterReserve := rankAllNodes(state2, preemptor2)
			if diff := cmp.Diff(tt.expectedRankedAfterReserve, gotAfterReserve); diff != "" {
				t.Errorf("Ranked nodes after Reserve mismatch (-want, +got):\n%s", diff)
			}

			pl.Unreserve(ctx, state1, preemptor1, tt.reserveNode)
			checkInvalidations("Unreserve", tt.unreserveInvalidatesRanks)
			state3 := newCycleStateWithPreemption()
			gotAfterUnreserve := rankAllNodes(state3, preemptor2)
			if diff := cmp.Diff(tt.expectedInitialRanked, gotAfterUnreserve); diff != "" {
				t.Errorf("Ranked nodes after Unreserve mismatch (-want, +got):\n%s", diff)
			}
		})
	}
}

func TestDefaultPreemption_PodGroupPreemptionRankNodes_CustomPreemptionManager(t *testing.T) {
	makeVictimPod := func(name, nodeName string, priority int32) *v1.Pod {
		return st.MakePod().Name(name).UID(name).Node(nodeName).Priority(priority).Obj()
	}
	makeFakeVictim := func(pods ...*v1.Pod) fwk.PreemptionVictim {
		podInfos := make([]fwk.PodInfo, 0, len(pods))
		for _, p := range pods {
			pi, err := framework.NewPodInfo(p)
			if err != nil {
				t.Fatal(err)
			}
			podInfos = append(podInfos, pi)
		}
		return &fakeVictim{pods: podInfos}
	}

	// sumPodPriorities extracts pod priorities from fwk.PreemptionVictim.Pods() so custom CompareVictimSets
	// can score fakeVictim instances without relying on the internal preemption.Victim interface.
	sumPodPriorities := func(victims []fwk.PreemptionVictim) int {
		var total int
		for _, v := range victims {
			for _, pi := range v.Pods() {
				total += int(corev1helpers.PodPriority(pi.GetPod()))
			}
		}
		return total
	}
	// compareByTotalPodPriority orders victim sets solely by total pod priority sum, diverging from
	// defaultPreemptionManager.CompareVictimSets (which requires preemption.Victim and compares max priority first).
	compareByTotalPodPriority := func(set1, set2 []fwk.PreemptionVictim) int {
		return stdcmp.Compare(sumPodPriorities(set1), sumPodPriorities(set2))
	}

	tests := []podGroupPreemptionRankNodesTestCase{
		{
			name:      "custom CompareVictimSets orders fakeVictim sets by total pod priority sum",
			nodeNames: []string{"node-single-30", "node-pair-12", "node-single-20", "node-free"},
			// Default CompareVictimSets requires preemption.Victim (panicking on fakeVictim) and ranks max-priority 12 ahead of 20.
			victims: []fwk.PreemptionVictim{
				makeFakeVictim(makeVictimPod("victim-single-30", "node-single-30", 30)),
				makeFakeVictim(makeVictimPod("victim-pair-12a", "node-pair-12", 12), makeVictimPod("victim-pair-12b", "node-pair-12", 12)),
				makeFakeVictim(makeVictimPod("victim-single-20", "node-single-20", 20)),
			},
			// Total pod priority sums: node-free (0) < node-single-20 (20) < node-pair-12 (24) < node-single-30 (30).
			expectedInitialRanked: []rankedNode{
				{Node: "node-free", Rank: 0},
				{Node: "node-single-20", Rank: 1},
				{Node: "node-pair-12", Rank: 2},
				{Node: "node-single-30", Rank: 3},
			},
		},
		{
			name:      "tied victim sets across different pod counts receive identical ranks and preserve input order",
			nodeNames: []string{"node-single-30", "node-single-20", "node-pair-10"},
			// node-single-20 (1 pod, priority 20) and node-pair-10 (2 pods, priority 10 each) both sum to 20,
			// verifying RankNodes assigns identical ranks when custom CompareVictimSets returns 0.
			victims: []fwk.PreemptionVictim{
				makeFakeVictim(makeVictimPod("victim-single-30", "node-single-30", 30)),
				makeFakeVictim(makeVictimPod("victim-single-20", "node-single-20", 20)),
				makeFakeVictim(makeVictimPod("victim-pair-10a", "node-pair-10", 10), makeVictimPod("victim-pair-10b", "node-pair-10", 10)),
			},
			expectedInitialRanked: []rankedNode{
				{Node: "node-single-20", Rank: 1},
				{Node: "node-pair-10", Rank: 1},
				{Node: "node-single-30", Rank: 2},
			},
		},
		{
			name:      "Reserve and Unreserve condemn a multi-node fakeVictim and re-rank a partially affected node",
			nodeNames: []string{"node-shared-2", "node-shared-1", "node-single-20", "node-free"},
			// node-shared-1 and node-shared-2 share a 2-pod fakeVictim (12 + 12 = 24), and node-shared-2 also hosts
			// a local priority-15 fakeVictim so its initial cost is 24 + 15 = 39 (Rank 3).
			victims: []fwk.PreemptionVictim{
				makeFakeVictim(makeVictimPod("victim-shared-1", "node-shared-1", 12), makeVictimPod("victim-shared-2", "node-shared-2", 12)),
				makeFakeVictim(makeVictimPod("victim-local-2", "node-shared-2", 15)),
				makeFakeVictim(makeVictimPod("victim-single-20", "node-single-20", 20)),
			},
			expectedInitialRanked: []rankedNode{
				{Node: "node-free", Rank: 0},
				{Node: "node-single-20", Rank: 1},
				{Node: "node-shared-1", Rank: 2},
				{Node: "node-shared-2", Rank: 3},
			},
			reserveNode: "node-shared-1",
			// Condemning the shared victim on node-shared-1 drops node-shared-1 to 0 surviving victims (Rank 0)
			// and reduces node-shared-2's surviving victim sum from 39 to 15 (Rank 1, ahead of node-single-20's 20).
			expectedRankedAfterReserve: []rankedNode{
				{Node: "node-shared-1", Rank: 0},
				{Node: "node-free", Rank: 0},
				{Node: "node-shared-2", Rank: 1},
				{Node: "node-single-20", Rank: 2},
			},
			reserveInvalidatesRanks:   true,
			unreserveInvalidatesRanks: true,
		},
	}

	runPodGroupPreemptionRankNodesTests(t, tests, func(fh fwk.Handle, fts feature.Features) fwk.PreemptionManager {
		m := preemption.NewPreemptionManager(fh, fts)
		return &mockPreemptionManager{
			PreemptionManager:  m,
			PreemptionExecutor: m.Executor(),
			compareVictimSets:  compareByTotalPodPriority,
		}
	})
}

func TestSelectVictimsOnNode_DeferredResizeAtMaxPods(t *testing.T) {
	logger, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	fts := feature.Features{
		EnableInPlacePodVerticalScalingSchedulerPreemption: true,
	}

	// Node has pod capacity of 2 and already hosts both the resizing pod and a lower-priority pod.
	// Together their resource requests (100m + 100m = 200m) fit within node capacity, so reprieve
	// must not fail with "Too many pods" or evict the lower-priority pod for pod count alone.
	node := st.MakeNode().Name("node1").Capacity(map[v1.ResourceName]string{
		v1.ResourceCPU:    "200m",
		v1.ResourceMemory: "200",
		v1.ResourcePods:   "2",
	}).Obj()

	resizingPod := st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Node("node1").Priority(highPriority).Req(map[v1.ResourceName]string{
		v1.ResourceCPU:    "100m",
		v1.ResourceMemory: "100",
	}).Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj()

	victimPod := st.MakePod().Name("p1").UID("p1").Namespace(v1.NamespaceDefault).Node("node1").Priority(lowPriority).Req(map[v1.ResourceName]string{
		v1.ResourceCPU:    "100m",
		v1.ResourceMemory: "100",
	}).Obj()

	cs := clientsetfake.NewClientset(resizingPod, victimPod, node)
	informerFactory := informers.NewSharedInformerFactory(cs, 0)
	registeredPlugins := []tf.RegisterPluginFunc{
		tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
		tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
		tf.RegisterPluginAsExtensions(noderesources.Name, frameworkruntime.FactoryAdapter(fts, noderesources.NewFit), "Filter", "PreFilter"),
	}

	cache := internalcache.New(ctx, nil, false, false)
	snapshot := internalcache.NewTestSnapshotWithPodGroups([]*v1.Pod{resizingPod, victimPod}, []*v1.Node{node}, nil, nil)

	schedFwk, err := tf.NewFramework(
		ctx,
		registeredPlugins, "",
		frameworkruntime.WithPodNominator(internalqueue.NewSchedulingQueue(nil, informerFactory)),
		frameworkruntime.WithSnapshotSharedLister(snapshot),
		frameworkruntime.WithMutableSnapshotLister(snapshot),
		frameworkruntime.WithInformerFactory(informerFactory),
		frameworkruntime.WithLogger(logger),
		frameworkruntime.WithPodGroupManager(cache),
		frameworkruntime.WithPreemptionManager(func(fh fwk.Handle) fwk.PreemptionManager {
			return preemption.NewPreemptionManager(fh, fts)
		}),
	)
	if err != nil {
		t.Fatal(err)
	}

	cycleState := framework.NewCycleState()
	if _, status, _ := schedFwk.RunPreFilterPlugins(ctx, cycleState, resizingPod); !status.IsSuccess() {
		t.Fatalf("Unexpected PreFilter status: %v", status)
	}

	pl, err := New(ctx, getDefaultDefaultPreemptionArgs(), schedFwk, fts)
	if err != nil {
		t.Fatal(err)
	}

	informerFactory.StartWithContext(ctx)
	informerFactory.WaitForCacheSyncWithContext(ctx)

	nodeInfo, err := snapshot.NodeInfos().Get("node1")
	if err != nil {
		t.Fatal(err)
	}
	allPossibleVictims, err := pl.Evaluator.GetVictimsOnNode(ctx, nodeInfo)
	if err != nil {
		t.Fatal(err)
	}

	gotPods, _, gotStatus := pl.SelectVictimsOnNode(ctx, cycleState.Clone(), resizingPod, nodeInfo, allPossibleVictims, nil)
	if !gotStatus.IsSuccess() {
		t.Fatalf("Expected SelectVictimsOnNode to succeed, got: %v", gotStatus)
	}
	if len(gotPods) != 0 {
		t.Errorf("Expected 0 victims evicted for pod count alone at max pod capacity, got: %v", gotPods)
	}
}

func TestPostFilter_ResolvedDeferredResize(t *testing.T) {
	logger, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	fts := feature.Features{
		EnableInPlacePodVerticalScalingSchedulerPreemption: true,
	}

	node := st.MakeNode().Name("node1").Capacity(map[v1.ResourceName]string{
		v1.ResourceCPU:    "200m",
		v1.ResourceMemory: "200",
	}).Obj()

	// The cycle's pod snapshot is still Deferred, but the informer lister has the resolved pod (no longer Deferred).
	cyclePod := st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Node("node1").Priority(highPriority).Req(map[v1.ResourceName]string{
		v1.ResourceCPU:    "200m",
		v1.ResourceMemory: "200",
	}).Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj()

	listerPod := st.MakePod().Name("p").UID("p").Namespace(v1.NamespaceDefault).Node("node1").Priority(highPriority).Req(map[v1.ResourceName]string{
		v1.ResourceCPU:    "100m",
		v1.ResourceMemory: "100",
	}).Obj()

	victimPod := st.MakePod().Name("p1").UID("p1").Namespace(v1.NamespaceDefault).Node("node1").Priority(lowPriority).Req(map[v1.ResourceName]string{
		v1.ResourceCPU:    "100m",
		v1.ResourceMemory: "100",
	}).Obj()

	cs := clientsetfake.NewClientset(listerPod, victimPod, node)
	informerFactory := informers.NewSharedInformerFactory(cs, 0)
	registeredPlugins := []tf.RegisterPluginFunc{
		tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
		tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
		tf.RegisterPluginAsExtensions(noderesources.Name, frameworkruntime.FactoryAdapter(fts, noderesources.NewFit), "Filter", "PreFilter"),
	}

	cache := internalcache.New(ctx, nil, false, false)
	snapshot := internalcache.NewTestSnapshotWithPodGroups([]*v1.Pod{cyclePod, victimPod}, []*v1.Node{node}, nil, nil)

	schedFwk, err := tf.NewFramework(
		ctx,
		registeredPlugins, "",
		frameworkruntime.WithClientSet(cs),
		frameworkruntime.WithEventRecorder(&events.FakeRecorder{}),
		frameworkruntime.WithPodNominator(internalqueue.NewSchedulingQueue(nil, informerFactory)),
		frameworkruntime.WithSnapshotSharedLister(snapshot),
		frameworkruntime.WithMutableSnapshotLister(snapshot),
		frameworkruntime.WithInformerFactory(informerFactory),
		frameworkruntime.WithLogger(logger),
		frameworkruntime.WithPodGroupManager(cache),
		frameworkruntime.WithPreemptionManager(func(fh fwk.Handle) fwk.PreemptionManager {
			return preemption.NewPreemptionManager(fh, fts)
		}),
	)
	if err != nil {
		t.Fatal(err)
	}

	pl, err := New(ctx, getDefaultDefaultPreemptionArgs(), schedFwk, fts)
	if err != nil {
		t.Fatal(err)
	}

	informerFactory.StartWithContext(ctx)
	informerFactory.WaitForCacheSyncWithContext(ctx)

	cycleState := framework.NewCycleState()
	if _, status, _ := schedFwk.RunPreFilterPlugins(ctx, cycleState, cyclePod); !status.IsSuccess() {
		t.Fatalf("Unexpected PreFilter status: %v", status)
	}

	filteredNodesStatuses := framework.NewNodeToStatus(map[string]*fwk.Status{
		"node1": fwk.NewStatus(fwk.Unschedulable),
	}, fwk.NewStatus(fwk.UnschedulableAndUnresolvable))

	gotResult, gotStatus := pl.PostFilter(ctx, cycleState, cyclePod, filteredNodesStatuses)
	if gotStatus.Code() != fwk.Unschedulable {
		t.Fatalf("Expected PostFilter to return Unschedulable when lister pod is resolved, got: %v", gotStatus)
	}
	if gotResult != nil {
		t.Errorf("Expected nil PostFilterResult, got: %+v", gotResult)
	}
	if _, err := cs.CoreV1().Pods(victimPod.Namespace).Get(ctx, victimPod.Name, metav1.GetOptions{}); err != nil {
		t.Errorf("Expected victim pod not to be preempted, got error: %v", err)
	}
}
