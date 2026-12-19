/*
Copyright 2014 The Kubernetes Authors.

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

package scheduler

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"regexp"
	goruntime "runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"

	v1 "k8s.io/api/core/v1"
	eventsv1 "k8s.io/api/events/v1"
	schedulingv1beta1 "k8s.io/api/scheduling/v1beta1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/apimachinery/pkg/util/validation/field"
	"k8s.io/apimachinery/pkg/util/wait"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/client-go/informers"
	clientset "k8s.io/client-go/kubernetes"
	clientsetfake "k8s.io/client-go/kubernetes/fake"
	"k8s.io/client-go/kubernetes/scheme"
	clienttesting "k8s.io/client-go/testing"
	clientcache "k8s.io/client-go/tools/cache"
	"k8s.io/client-go/tools/events"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	componentmetrics "k8s.io/component-base/metrics"
	compresource "k8s.io/component-helpers/resource"
	"k8s.io/component-helpers/storage/volume"
	"k8s.io/klog/v2"
	"k8s.io/klog/v2/ktesting"
	extenderv1 "k8s.io/kube-scheduler/extender/v1"
	fwk "k8s.io/kube-scheduler/framework"
	"k8s.io/kubernetes/pkg/features"
	schedulerapi "k8s.io/kubernetes/pkg/scheduler/apis/config"
	apicache "k8s.io/kubernetes/pkg/scheduler/backend/api_cache"
	apidispatcher "k8s.io/kubernetes/pkg/scheduler/backend/api_dispatcher"
	internalcache "k8s.io/kubernetes/pkg/scheduler/backend/cache"
	fakecache "k8s.io/kubernetes/pkg/scheduler/backend/cache/fake"
	internalqueue "k8s.io/kubernetes/pkg/scheduler/backend/queue"
	"k8s.io/kubernetes/pkg/scheduler/framework"
	apicalls "k8s.io/kubernetes/pkg/scheduler/framework/api_calls"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/defaultbinder"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/defaultpreemption"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/deferredpodscheduling"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/dynamicresources"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/feature"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/imagelocality"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/interpodaffinity"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/nodeaffinity"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/nodename"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/nodeports"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/noderesources"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/nodeunschedulable"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/podtopologyspread"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/queuesort"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/tainttoleration"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/volumebinding"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/volumerestrictions"
	"k8s.io/kubernetes/pkg/scheduler/framework/preemption"
	frameworkruntime "k8s.io/kubernetes/pkg/scheduler/framework/runtime"
	"k8s.io/kubernetes/pkg/scheduler/metrics"
	"k8s.io/kubernetes/pkg/scheduler/profile"
	st "k8s.io/kubernetes/pkg/scheduler/testing"
	tf "k8s.io/kubernetes/pkg/scheduler/testing/framework"
	schedutil "k8s.io/kubernetes/pkg/scheduler/util"
	"k8s.io/kubernetes/pkg/scheduler/util/assumecache"
	"k8s.io/utils/ptr"
)

const (
	testSchedulerName       = "test-scheduler"
	mb                int64 = 1024 * 1024
)

var (
	emptySnapshot         = internalcache.NewEmptySnapshot()
	podTopologySpreadFunc = frameworkruntime.FactoryAdapter(feature.Features{}, podtopologyspread.New)
	errPrioritize         = fmt.Errorf("priority map encounters an error")
	schedulerCmpOpts      = []cmp.Option{
		cmp.AllowUnexported(framework.NodeToStatus{}),
	}
)

type fakeExtender struct {
	isBinder          bool
	interestedPodName string
	ignorable         bool
	gotBind           bool
	errBind           bool
	isPrioritizer     bool
	isFilter          bool
}

func (f *fakeExtender) Name() string {
	return "fakeExtender"
}

func (f *fakeExtender) IsIgnorable() bool {
	return f.ignorable
}

func (f *fakeExtender) ProcessPreemption(
	_ *v1.Pod,
	_ map[string]*extenderv1.Victims,
	_ fwk.NodeInfoLister,
) (map[string]*extenderv1.Victims, error) {
	return nil, nil
}

func (f *fakeExtender) SupportsPreemption() bool {
	return false
}

func (f *fakeExtender) Filter(pod *v1.Pod, nodes []fwk.NodeInfo) ([]fwk.NodeInfo, extenderv1.FailedNodesMap, extenderv1.FailedNodesMap, error) {
	return nil, nil, nil, nil
}

func (f *fakeExtender) Prioritize(
	_ *v1.Pod,
	_ []fwk.NodeInfo,
) (hostPriorities *extenderv1.HostPriorityList, weight int64, err error) {
	return nil, 0, nil
}

func (f *fakeExtender) Bind(binding *v1.Binding) error {
	if f.isBinder {
		if f.errBind {
			return errors.New("bind error")
		}
		f.gotBind = true
		return nil
	}
	return errors.New("not a binder")
}

func (f *fakeExtender) IsBinder() bool {
	return f.isBinder
}

func (f *fakeExtender) IsInterested(pod *v1.Pod) bool {
	return pod != nil && pod.Name == f.interestedPodName
}

func (f *fakeExtender) IsPrioritizer() bool {
	return f.isPrioritizer
}

func (f *fakeExtender) IsFilter() bool {
	return f.isFilter
}

type falseMapPlugin struct{}

func newFalseMapPlugin() frameworkruntime.PluginFactory {
	return func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
		return &falseMapPlugin{}, nil
	}
}

func (pl *falseMapPlugin) Name() string {
	return "FalseMap"
}

func (pl *falseMapPlugin) Score(_ context.Context, _ fwk.CycleState, _ *v1.Pod, _ fwk.NodeInfo) (int64, *fwk.Status) {
	return 0, fwk.AsStatus(errPrioritize)
}

func (pl *falseMapPlugin) ScoreExtensions() fwk.ScoreExtensions {
	return nil
}

type numericMapPlugin struct{}

func newNumericMapPlugin() frameworkruntime.PluginFactory {
	return func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
		return &numericMapPlugin{}, nil
	}
}

func (pl *numericMapPlugin) Name() string {
	return "NumericMap"
}

func (pl *numericMapPlugin) Score(_ context.Context, _ fwk.CycleState, _ *v1.Pod, nodeInfo fwk.NodeInfo) (int64, *fwk.Status) {
	nodeName := nodeInfo.Node().Name
	score, err := strconv.Atoi(nodeName)
	if err != nil {
		return 0, fwk.NewStatus(fwk.Error, fmt.Sprintf("Error converting nodename to int: %+v", nodeName))
	}
	return int64(score), nil
}

func (pl *numericMapPlugin) ScoreExtensions() fwk.ScoreExtensions {
	return nil
}

// NewNoPodsFilterPlugin initializes a noPodsFilterPlugin and returns it.
func NewNoPodsFilterPlugin(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
	return &noPodsFilterPlugin{}, nil
}

type reverseNumericMapPlugin struct{}

func (pl *reverseNumericMapPlugin) Name() string {
	return "ReverseNumericMap"
}

func (pl *reverseNumericMapPlugin) Score(_ context.Context, _ fwk.CycleState, _ *v1.Pod, nodeInfo fwk.NodeInfo) (int64, *fwk.Status) {
	nodeName := nodeInfo.Node().Name
	score, err := strconv.Atoi(nodeName)
	if err != nil {
		return 0, fwk.NewStatus(fwk.Error, fmt.Sprintf("Error converting nodename to int: %+v", nodeName))
	}
	return int64(score), nil
}

func (pl *reverseNumericMapPlugin) ScoreExtensions() fwk.ScoreExtensions {
	return pl
}

func (pl *reverseNumericMapPlugin) NormalizeScore(_ context.Context, _ fwk.CycleState, _ *v1.Pod, nodeScores fwk.NodeScoreList) *fwk.Status {
	var maxScore float64
	minScore := math.MaxFloat64

	for _, hostPriority := range nodeScores {
		maxScore = math.Max(maxScore, float64(hostPriority.Score))
		minScore = math.Min(minScore, float64(hostPriority.Score))
	}
	for i, hostPriority := range nodeScores {
		nodeScores[i] = fwk.NodeScore{
			Name:  hostPriority.Name,
			Score: int64(maxScore + minScore - float64(hostPriority.Score)),
		}
	}
	return nil
}

func newReverseNumericMapPlugin() frameworkruntime.PluginFactory {
	return func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
		return &reverseNumericMapPlugin{}, nil
	}
}

type trueMapPlugin struct{}

func (pl *trueMapPlugin) Name() string {
	return "TrueMap"
}

func (pl *trueMapPlugin) Score(_ context.Context, _ fwk.CycleState, _ *v1.Pod, _ fwk.NodeInfo) (int64, *fwk.Status) {
	return 1, nil
}

func (pl *trueMapPlugin) ScoreExtensions() fwk.ScoreExtensions {
	return pl
}

func (pl *trueMapPlugin) NormalizeScore(_ context.Context, _ fwk.CycleState, _ *v1.Pod, nodeScores fwk.NodeScoreList) *fwk.Status {
	for _, host := range nodeScores {
		if host.Name == "" {
			return fwk.NewStatus(fwk.Error, "unexpected empty host name")
		}
	}
	return nil
}

func newTrueMapPlugin() frameworkruntime.PluginFactory {
	return func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
		return &trueMapPlugin{}, nil
	}
}

type noPodsFilterPlugin struct{}

// Name returns name of the plugin.
func (pl *noPodsFilterPlugin) Name() string {
	return "NoPodsFilter"
}

// Filter invoked at the filter extension point.
func (pl *noPodsFilterPlugin) Filter(_ context.Context, _ fwk.CycleState, pod *v1.Pod, nodeInfo fwk.NodeInfo) *fwk.Status {
	if len(nodeInfo.GetPods()) == 0 {
		return nil
	}
	return fwk.NewStatus(fwk.Unschedulable, tf.ErrReasonFake)
}

type fakeNodeSelectorArgs struct {
	NodeName string `json:"nodeName"`
}

type fakeNodeSelector struct {
	fakeNodeSelectorArgs
}

func (s *fakeNodeSelector) Name() string {
	return "FakeNodeSelector"
}

func (s *fakeNodeSelector) Filter(_ context.Context, _ fwk.CycleState, _ *v1.Pod, nodeInfo fwk.NodeInfo) *fwk.Status {
	if nodeInfo.Node().Name != s.NodeName {
		return fwk.NewStatus(fwk.UnschedulableAndUnresolvable)
	}
	return nil
}

func newFakeNodeSelector(_ context.Context, args runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
	pl := &fakeNodeSelector{}
	if err := frameworkruntime.DecodeInto(args, &pl.fakeNodeSelectorArgs); err != nil {
		return nil, err
	}
	return pl, nil
}

const (
	fakeSpecifiedNodeNameAnnotation = "fake-specified-node-name"
)

// fakeNodeSelectorDependOnPodAnnotation schedules pod to the specified one node from pod.Annotations[fakeSpecifiedNodeNameAnnotation].
type fakeNodeSelectorDependOnPodAnnotation struct{}

func (f *fakeNodeSelectorDependOnPodAnnotation) Name() string {
	return "FakeNodeSelectorDependOnPodAnnotation"
}

// Filter selects the specified one node and rejects other non-specified nodes.
func (f *fakeNodeSelectorDependOnPodAnnotation) Filter(_ context.Context, _ fwk.CycleState, pod *v1.Pod, nodeInfo fwk.NodeInfo) *fwk.Status {
	resolveNodeNameFromPodAnnotation := func(pod *v1.Pod) (string, error) {
		if pod == nil {
			return "", fmt.Errorf("empty pod")
		}
		nodeName, ok := pod.Annotations[fakeSpecifiedNodeNameAnnotation]
		if !ok {
			return "", fmt.Errorf("no specified node name on pod %s/%s annotation", pod.Namespace, pod.Name)
		}
		return nodeName, nil
	}

	nodeName, err := resolveNodeNameFromPodAnnotation(pod)
	if err != nil {
		return fwk.AsStatus(err)
	}
	if nodeInfo.Node().Name != nodeName {
		return fwk.NewStatus(fwk.UnschedulableAndUnresolvable)
	}
	return nil
}

func newFakeNodeSelectorDependOnPodAnnotation(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
	return &fakeNodeSelectorDependOnPodAnnotation{}, nil
}

var blockingPreBindStartCh = make(chan struct{}, 1)

var _ fwk.PreBindPlugin = &BlockingPreBindPlugin{}

type BlockingPreBindPlugin struct {
	handle fwk.Handle
}

func (p *BlockingPreBindPlugin) Name() string { return "BlockingPreBindPlugin" }

func (p *BlockingPreBindPlugin) PreBind(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeName string) *fwk.Status {
	go func() { blockingPreBindStartCh <- struct{}{} }()
	<-ctx.Done()
	return fwk.AsStatus(ctx.Err())
}

func (p *BlockingPreBindPlugin) PreBindPreFlight(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeName string) (*fwk.PreBindPreFlightResult, *fwk.Status) {
	return &fwk.PreBindPreFlightResult{}, nil
}

func NewBlockingPreBindPlugin(_ context.Context, _ runtime.Object, h fwk.Handle) (fwk.Plugin, error) {
	return &BlockingPreBindPlugin{handle: h}, nil
}

type TestPlugin struct {
	name string
}

var _ fwk.ScorePlugin = &TestPlugin{}
var _ fwk.FilterPlugin = &TestPlugin{}

func (t *TestPlugin) Name() string {
	return t.name
}

func (t *TestPlugin) Score(ctx context.Context, state fwk.CycleState, p *v1.Pod, nodeInfo fwk.NodeInfo) (int64, *fwk.Status) {
	return 1, nil
}

func (t *TestPlugin) ScoreExtensions() fwk.ScoreExtensions {
	return nil
}

func (t *TestPlugin) Filter(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeInfo fwk.NodeInfo) *fwk.Status {
	return nil
}

func nodeToStatusDiff(want, got *framework.NodeToStatus) string {
	if want == nil || got == nil {
		return cmp.Diff(want, got)
	}
	return cmp.Diff(*want, *got, schedulerCmpOpts...)
}

func TestSchedulerMultipleProfilesScheduling(t *testing.T) {
	nodes := []runtime.Object{
		st.MakeNode().Name("node1").UID("node1").Obj(),
		st.MakeNode().Name("node2").UID("node2").Obj(),
		st.MakeNode().Name("node3").UID("node3").Obj(),
	}
	pods := []*v1.Pod{
		st.MakePod().Name("pod1").UID("pod1").SchedulerName("match-node3").Obj(),
		st.MakePod().Name("pod2").UID("pod2").SchedulerName("match-node2").Obj(),
		st.MakePod().Name("pod3").UID("pod3").SchedulerName("match-node2").Obj(),
		st.MakePod().Name("pod4").UID("pod4").SchedulerName("match-node3").Obj(),
	}
	wantBindings := map[string]string{
		"pod1": "node3",
		"pod2": "node2",
		"pod3": "node2",
		"pod4": "node3",
	}
	wantControllers := map[string]string{
		"pod1": "match-node3",
		"pod2": "match-node2",
		"pod3": "match-node2",
		"pod4": "match-node3",
	}

	// Set up scheduler for the 3 nodes.
	// We use a fake filter that only allows one particular node. We create two
	// profiles, each with a different node in the filter configuration.
	objs := append([]runtime.Object{
		&v1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: ""}}}, nodes...)
	client := clientsetfake.NewClientset(objs...)
	broadcaster := events.NewBroadcaster(&events.EventSinkImpl{Interface: client.EventsV1()})
	_, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	informerFactory := informers.NewSharedInformerFactory(client, 0)
	sched, err := New(
		ctx,
		client,
		informerFactory,
		nil,
		profile.NewRecorderFactory(broadcaster),
		WithProfiles(
			schedulerapi.KubeSchedulerProfile{SchedulerName: "match-node2",
				Plugins: &schedulerapi.Plugins{
					Filter:    schedulerapi.PluginSet{Enabled: []schedulerapi.Plugin{{Name: "FakeNodeSelector"}}},
					QueueSort: schedulerapi.PluginSet{Enabled: []schedulerapi.Plugin{{Name: "PrioritySort"}}},
					Bind:      schedulerapi.PluginSet{Enabled: []schedulerapi.Plugin{{Name: "DefaultBinder"}}},
				},
				PluginConfig: []schedulerapi.PluginConfig{
					{
						Name: "FakeNodeSelector",
						Args: &runtime.Unknown{Raw: []byte(`{"nodeName":"node2"}`)},
					},
				},
			},
			schedulerapi.KubeSchedulerProfile{
				SchedulerName: "match-node3",
				Plugins: &schedulerapi.Plugins{
					Filter:    schedulerapi.PluginSet{Enabled: []schedulerapi.Plugin{{Name: "FakeNodeSelector"}}},
					QueueSort: schedulerapi.PluginSet{Enabled: []schedulerapi.Plugin{{Name: "PrioritySort"}}},
					Bind:      schedulerapi.PluginSet{Enabled: []schedulerapi.Plugin{{Name: "DefaultBinder"}}},
				},
				PluginConfig: []schedulerapi.PluginConfig{
					{
						Name: "FakeNodeSelector",
						Args: &runtime.Unknown{Raw: []byte(`{"nodeName":"node3"}`)},
					},
				},
			},
		),
		WithFrameworkOutOfTreeRegistry(frameworkruntime.Registry{
			"FakeNodeSelector": newFakeNodeSelector,
		}),
	)
	if err != nil {
		t.Fatal(err)
	}

	// Capture the bindings and events' controllers.
	var wg sync.WaitGroup
	wg.Add(2 * len(pods))
	bindings := make(map[string]string)
	client.PrependReactor("create", "pods", func(action clienttesting.Action) (bool, runtime.Object, error) {
		if action.GetSubresource() != "binding" {
			return false, nil, nil
		}
		binding := action.(clienttesting.CreateAction).GetObject().(*v1.Binding)
		bindings[binding.Name] = binding.Target.Name
		wg.Done()
		return true, binding, nil
	})
	controllers := make(map[string]string)
	stopFn, err := broadcaster.StartEventWatcher(func(obj runtime.Object) {
		e, ok := obj.(*eventsv1.Event)
		if !ok || e.Reason != "Scheduled" {
			return
		}
		controllers[e.Regarding.Name] = e.ReportingController
		wg.Done()
	})
	if err != nil {
		t.Fatal(err)
	}
	defer stopFn()

	// Run scheduler.
	informerFactory.StartWithContext(ctx)
	informerFactory.WaitForCacheSyncWithContext(ctx)
	if err = sched.WaitForHandlersSync(ctx); err != nil {
		t.Fatalf("Handlers failed to sync: %v: ", err)
	}
	go sched.Run(ctx)

	// Send pods to be scheduled.
	for _, p := range pods {
		_, err := client.CoreV1().Pods("").Create(ctx, p, metav1.CreateOptions{})
		if err != nil {
			t.Fatal(err)
		}
	}
	wg.Wait()

	// Verify correct bindings and reporting controllers.
	if diff := cmp.Diff(wantBindings, bindings); diff != "" {
		t.Errorf("pods were scheduled incorrectly (-want, +got):\n%s", diff)
	}
	if diff := cmp.Diff(wantControllers, controllers); diff != "" {
		t.Errorf("events were reported with wrong controllers (-want, +got):\n%s", diff)
	}
}

// TestSchedulerGuaranteeNonNilNodeInSchedulingCycle is for detecting potential panic on nil Node when iterating Nodes.
func TestSchedulerGuaranteeNonNilNodeInSchedulingCycle(t *testing.T) {
	if goruntime.GOOS == "windows" {
		// TODO: remove skip once the failing test has been fixed.
		t.Skip("Skip failing test on Windows.")
	}
	random := rand.New(rand.NewSource(time.Now().UnixNano()))
	_, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	var (
		initialNodeNumber        = 1000
		initialPodNumber         = 500
		waitSchedulingPodNumber  = 200
		deleteNodeNumberPerRound = 20
		createPodNumberPerRound  = 50

		fakeSchedulerName = "fake-scheduler"
		fakeNamespace     = "fake-namespace"

		initialNodes []runtime.Object
		initialPods  []runtime.Object
	)

	for i := 0; i < initialNodeNumber; i++ {
		nodeName := fmt.Sprintf("node%d", i)
		initialNodes = append(initialNodes, st.MakeNode().Name(nodeName).UID(nodeName).Obj())
	}
	// Randomly scatter initial pods onto nodes.
	for i := 0; i < initialPodNumber; i++ {
		podName := fmt.Sprintf("scheduled-pod%d", i)
		assignedNodeName := fmt.Sprintf("node%d", random.Intn(initialNodeNumber))
		initialPods = append(initialPods, st.MakePod().Name(podName).UID(podName).Node(assignedNodeName).Obj())
	}

	objs := []runtime.Object{&v1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: fakeNamespace}}}
	objs = append(objs, initialNodes...)
	objs = append(objs, initialPods...)
	client := clientsetfake.NewClientset(objs...)
	broadcaster := events.NewBroadcaster(&events.EventSinkImpl{Interface: client.EventsV1()})

	informerFactory := informers.NewSharedInformerFactory(client, 0)
	sched, err := New(
		ctx,
		client,
		informerFactory,
		nil,
		profile.NewRecorderFactory(broadcaster),
		WithProfiles(
			schedulerapi.KubeSchedulerProfile{SchedulerName: fakeSchedulerName,
				Plugins: &schedulerapi.Plugins{
					Filter:    schedulerapi.PluginSet{Enabled: []schedulerapi.Plugin{{Name: "FakeNodeSelectorDependOnPodAnnotation"}}},
					QueueSort: schedulerapi.PluginSet{Enabled: []schedulerapi.Plugin{{Name: "PrioritySort"}}},
					Bind:      schedulerapi.PluginSet{Enabled: []schedulerapi.Plugin{{Name: "DefaultBinder"}}},
				},
			},
		),
		WithFrameworkOutOfTreeRegistry(frameworkruntime.Registry{
			"FakeNodeSelectorDependOnPodAnnotation": newFakeNodeSelectorDependOnPodAnnotation,
		}),
	)
	if err != nil {
		t.Fatal(err)
	}

	// Run scheduler.
	informerFactory.StartWithContext(ctx)
	informerFactory.WaitForCacheSyncWithContext(ctx)
	go sched.Run(ctx)

	var deleteNodeIndex int
	deleteNodesOneRound := func() {
		for i := 0; i < deleteNodeNumberPerRound; i++ {
			if deleteNodeIndex >= initialNodeNumber {
				// all initial nodes are already deleted
				return
			}
			deleteNodeName := fmt.Sprintf("node%d", deleteNodeIndex)
			if err := client.CoreV1().Nodes().Delete(ctx, deleteNodeName, metav1.DeleteOptions{}); err != nil {
				t.Fatal(err)
			}
			deleteNodeIndex++
		}
	}
	var createPodIndex int
	createPodsOneRound := func() {
		if createPodIndex > waitSchedulingPodNumber {
			return
		}
		for i := 0; i < createPodNumberPerRound; i++ {
			podName := fmt.Sprintf("pod%d", createPodIndex)
			// Note: the node(specifiedNodeName) may already be deleted, which leads pod scheduled failed.
			specifiedNodeName := fmt.Sprintf("node%d", random.Intn(initialNodeNumber))

			waitSchedulingPod := st.MakePod().Namespace(fakeNamespace).Name(podName).UID(podName).Annotation(fakeSpecifiedNodeNameAnnotation, specifiedNodeName).SchedulerName(fakeSchedulerName).Obj()
			if _, err := client.CoreV1().Pods(fakeNamespace).Create(ctx, waitSchedulingPod, metav1.CreateOptions{}); err != nil {
				t.Fatal(err)
			}
			createPodIndex++
		}
	}

	// Following we start 2 goroutines asynchronously to detect potential racing issues:
	// 1) One is responsible for deleting several nodes in each round;
	// 2) Another is creating several pods in each round to trigger scheduling;
	// Those two goroutines will stop until ctx.Done() is called, which means all waiting pods are scheduled at least once.
	go wait.Until(deleteNodesOneRound, 10*time.Millisecond, ctx.Done())
	go wait.Until(createPodsOneRound, 9*time.Millisecond, ctx.Done())

	// Capture the events to wait all pods to be scheduled at least once.
	allWaitSchedulingPods := sets.New[string]()
	for i := 0; i < waitSchedulingPodNumber; i++ {
		allWaitSchedulingPods.Insert(fmt.Sprintf("pod%d", i))
	}
	var (
		wg sync.WaitGroup
		mu sync.Mutex
	)
	wg.Add(waitSchedulingPodNumber)
	stopFn, err := broadcaster.StartEventWatcher(func(obj runtime.Object) {
		e, ok := obj.(*eventsv1.Event)
		if !ok || (e.Reason != "Scheduled" && e.Reason != "FailedScheduling") {
			return
		}
		mu.Lock()
		if allWaitSchedulingPods.Has(e.Regarding.Name) {
			wg.Done()
			allWaitSchedulingPods.Delete(e.Regarding.Name)
		}
		mu.Unlock()
	})
	if err != nil {
		t.Fatal(err)
	}
	defer stopFn()

	wg.Wait()
}

func TestSchedulerScheduleOne(t *testing.T) {
	testNode := v1.Node{ObjectMeta: metav1.ObjectMeta{Name: "node1", UID: types.UID("node1")}}
	client := clientsetfake.NewClientset(&testNode)
	eventBroadcaster := events.NewBroadcaster(&events.EventSinkImpl{Interface: client.EventsV1()})

	scheduleResultOk := ScheduleResult{SuggestedHost: testNode.Name, EvaluatedNodes: 1, FeasibleNodes: 1}
	emptyScheduleResult := ScheduleResult{}
	fakeBinding := &v1.Binding{ObjectMeta: metav1.ObjectMeta{Name: "foo", UID: types.UID("foo")}, Target: v1.ObjectReference{Kind: "Node", Name: testNode.Name}}

	reserveErr := errors.New("reserve error")
	schedulingErr := errors.New("scheduler")
	permitErr := errors.New("permit error")
	preBindErr := errors.New("on PreBind")
	preBindPreFlightErr := errors.New("on PreBindPreFlight")
	bindingErr := errors.New("binder")

	testPod := podWithID("foo", "")
	assignedTestPod := podWithID("foo", testNode.Name)

	type podToAdmit struct {
		pluginName string
		pod        types.UID
	}

	type testItem struct {
		name                     string
		sendPod                  *v1.Pod
		registerPluginFuncs      []tf.RegisterPluginFunc
		injectBindError          error
		injectSchedulingError    error
		podToAdmit               *podToAdmit
		mockScheduleResult       ScheduleResult
		expectErrorPod           *v1.Pod
		expectForgetPod          *v1.Pod
		expectAssumedPod         *v1.Pod
		expectPodInBackoffQ      *v1.Pod
		expectPodInUnschedulable *v1.Pod
		expectError              error
		expectNominatedNodeName  string
		expectBind               *v1.Binding
		eventReason              string
		// If nil, the test case is run with both enabled and disabled
		nominatedNodeNameForExpectationEnabled *bool
		// If nil, the test case is run with both enabled and disabled
		asyncAPICallsEnabled *bool
		// If nil, the test case is run with both true and false
		scheduleAsPodGroup *bool
		// postSchedulingCycle is run after ScheduleOne function returns
		// (synchronous part of scheduling is done and binding goroutine is launched)
		// and before blocking execution on waiting for event with eventReason
		postSchedulingCycle func(context.Context, *Scheduler)
	}
	table := []testItem{
		{
			name:                  "schedule pod failed",
			sendPod:               testPod,
			injectSchedulingError: schedulingErr,
			mockScheduleResult:    scheduleResultOk,
			expectError:           schedulingErr,
			expectErrorPod:        testPod,
			expectPodInBackoffQ:   testPod,
			eventReason:           "FailedScheduling",
		},
		{
			name:    "reserve failed with status code error",
			sendPod: testPod,
			registerPluginFuncs: []tf.RegisterPluginFunc{
				tf.RegisterReservePlugin("FakeReserve", tf.NewFakeReservePlugin(fwk.AsStatus(reserveErr))),
			},
			mockScheduleResult:  scheduleResultOk,
			expectErrorPod:      assignedTestPod,
			expectForgetPod:     assignedTestPod,
			expectAssumedPod:    assignedTestPod,
			expectPodInBackoffQ: testPod,
			expectError:         fmt.Errorf(`running Reserve plugin "FakeReserve": %w`, reserveErr),
			eventReason:         "FailedScheduling",
		},
		{
			name:    "reserve failed with status code rejected",
			sendPod: testPod,
			registerPluginFuncs: []tf.RegisterPluginFunc{
				tf.RegisterReservePlugin("FakeReserve", tf.NewFakeReservePlugin(fwk.NewStatus(fwk.UnschedulableAndUnresolvable, "rejected on reserve"))),
			},
			mockScheduleResult:       scheduleResultOk,
			expectErrorPod:           assignedTestPod,
			expectForgetPod:          assignedTestPod,
			expectAssumedPod:         assignedTestPod,
			expectPodInUnschedulable: testPod,
			expectError:              makePredicateError("1 rejected on reserve"),
			eventReason:              "FailedScheduling",
		},
		{
			name:    "permit failed with status code error",
			sendPod: testPod,
			registerPluginFuncs: []tf.RegisterPluginFunc{
				tf.RegisterPermitPlugin("FakePermit", tf.NewFakePermitPlugin(fwk.AsStatus(permitErr), time.Minute)),
			},
			mockScheduleResult:  scheduleResultOk,
			expectErrorPod:      assignedTestPod,
			expectForgetPod:     assignedTestPod,
			expectAssumedPod:    assignedTestPod,
			expectPodInBackoffQ: testPod,
			expectError:         fmt.Errorf(`running Permit plugin "FakePermit": %w`, permitErr),
			eventReason:         "FailedScheduling",
		},
		{
			name:    "permit failed with status code rejected",
			sendPod: testPod,
			registerPluginFuncs: []tf.RegisterPluginFunc{
				tf.RegisterPermitPlugin("FakePermit", tf.NewFakePermitPlugin(fwk.NewStatus(fwk.Unschedulable, "rejected on permit"), time.Minute)),
			},
			mockScheduleResult:       scheduleResultOk,
			expectErrorPod:           assignedTestPod,
			expectForgetPod:          assignedTestPod,
			expectAssumedPod:         assignedTestPod,
			expectPodInUnschedulable: testPod,
			expectError:              makePredicateError("1 rejected on permit"),
			eventReason:              "FailedScheduling",
		},
		{
			name:    "nominated node name is not set, permit plugin is working, but the feature gate NominatedNodeNameForExpectation is disabled",
			sendPod: testPod,
			registerPluginFuncs: []tf.RegisterPluginFunc{
				tf.RegisterPermitPlugin("FakePermit", tf.NewFakePermitPlugin(fwk.NewStatus(fwk.Wait, "rejected on permit"), time.Minute)),
			},
			podToAdmit:                             &podToAdmit{pluginName: "FakePermit", pod: testPod.UID},
			mockScheduleResult:                     scheduleResultOk,
			nominatedNodeNameForExpectationEnabled: ptr.To(false),
			// PodGroup scheduling cycle treats Wait status from Permit as unschedulable.
			scheduleAsPodGroup: ptr.To(false),
			expectAssumedPod:   assignedTestPod,
			expectBind:         fakeBinding,
			eventReason:        "Scheduled",
		},
		{
			name:    "nominated node name is set, permit plugin is working in wait on permit phase",
			sendPod: testPod,
			registerPluginFuncs: []tf.RegisterPluginFunc{
				tf.RegisterPermitPlugin("FakePermit", tf.NewFakePermitPlugin(fwk.NewStatus(fwk.Wait, "rejected on permit"), time.Minute)),
			},
			podToAdmit:              &podToAdmit{pluginName: "FakePermit", pod: testPod.UID},
			mockScheduleResult:      scheduleResultOk,
			expectNominatedNodeName: testNode.Name,
			// Depending on the timing, if asyncAPICallsEnabled, we might miss NNN update because the nnn update is overwritten by the binding.
			// So, it's safe to run this test with asyncAPICallsEnabled = false only.
			asyncAPICallsEnabled:                   ptr.To(false),
			nominatedNodeNameForExpectationEnabled: ptr.To(true),
			// PodGroup scheduling cycle treats Wait status from Permit as unschedulable.
			scheduleAsPodGroup: ptr.To(false),
			expectAssumedPod:   assignedTestPod,
			expectBind:         fakeBinding,
			eventReason:        "Scheduled",
		},
		{
			name:    "prebindpreflight failed with status code error",
			sendPod: testPod,
			registerPluginFuncs: []tf.RegisterPluginFunc{
				tf.RegisterPreBindPlugin("FakePreBind", tf.NewFakePreBindPlugin(fwk.AsStatus(preBindPreFlightErr), nil)),
			},
			mockScheduleResult:                     scheduleResultOk,
			expectErrorPod:                         assignedTestPod,
			expectForgetPod:                        assignedTestPod,
			nominatedNodeNameForExpectationEnabled: ptr.To(true),
			expectAssumedPod:                       assignedTestPod,
			expectPodInBackoffQ:                    testPod,
			expectError:                            fmt.Errorf(`running PreBindPreFlight "FakePreBind": %w`, preBindPreFlightErr),
			eventReason:                            "FailedScheduling",
		},
		{
			name:    "prebindpreflight failed with status code unschedulable",
			sendPod: testPod,
			registerPluginFuncs: []tf.RegisterPluginFunc{
				tf.RegisterPreBindPlugin("FakePreBind", tf.NewFakePreBindPlugin(fwk.NewStatus(fwk.Unschedulable, "rejected on prebindpreflight"), nil)),
			},
			mockScheduleResult:                     scheduleResultOk,
			expectErrorPod:                         assignedTestPod,
			expectForgetPod:                        assignedTestPod,
			nominatedNodeNameForExpectationEnabled: ptr.To(true),
			expectAssumedPod:                       assignedTestPod,
			expectPodInBackoffQ:                    testPod,
			expectError:                            fmt.Errorf("PreBindPreFlight FakePreBind returned \"Unschedulable\", which is unsupported. It is supposed to return Success, Skip, or Error status"),
			eventReason:                            "FailedScheduling",
		},
		{
			name:    "prebind isn't called and nominated node name isn't set, if preflight returns skip",
			sendPod: testPod,
			registerPluginFuncs: []tf.RegisterPluginFunc{
				// Configure it to return error on prebind to make sure it's not called.
				tf.RegisterPreBindPlugin("FakePreBind", tf.NewFakePreBindPlugin(fwk.NewStatus(fwk.Skip), fwk.NewStatus(fwk.Error, "rejected on prebind"))),
			},
			mockScheduleResult:                     scheduleResultOk,
			expectAssumedPod:                       assignedTestPod,
			nominatedNodeNameForExpectationEnabled: ptr.To(true),
			expectBind:                             fakeBinding,
			eventReason:                            "Scheduled",
		},
		{
			name:    "prebind is called and nominated node name is set, if preflight returns success",
			sendPod: testPod,
			registerPluginFuncs: []tf.RegisterPluginFunc{
				tf.RegisterPreBindPlugin("FakePreBind", tf.NewFakePreBindPlugin(nil, nil)),
			},
			mockScheduleResult:                     scheduleResultOk,
			nominatedNodeNameForExpectationEnabled: ptr.To(true),
			// Depending on the timing, if asyncAPICallsEnabled, we might miss NNN update because the nnn update is overwritten by the binding.
			// So, it's safe to run this test with asyncAPICallsEnabled = false only.
			asyncAPICallsEnabled:    ptr.To(false),
			expectNominatedNodeName: testNode.Name,
			expectAssumedPod:        assignedTestPod,
			expectBind:              fakeBinding,
			eventReason:             "Scheduled",
		},
		{
			name:    "prebind failed with status code error",
			sendPod: testPod,
			registerPluginFuncs: []tf.RegisterPluginFunc{
				tf.RegisterPreBindPlugin("FakePreBind", tf.NewFakePreBindPlugin(nil, fwk.AsStatus(preBindErr))),
			},
			mockScheduleResult:                     scheduleResultOk,
			expectErrorPod:                         assignedTestPod,
			expectForgetPod:                        assignedTestPod,
			nominatedNodeNameForExpectationEnabled: ptr.To(true),
			// Depending on the timing, if asyncAPICallsEnabled, we might miss NNN update because the nnn update is overwritten by the binding.
			// So, it's safe to run this test with asyncAPICallsEnabled = false only.
			asyncAPICallsEnabled:    ptr.To(false),
			expectNominatedNodeName: testNode.Name,
			expectAssumedPod:        assignedTestPod,
			expectPodInBackoffQ:     testPod,
			expectError:             fmt.Errorf(`running PreBind plugin "FakePreBind": %w`, preBindErr),
			eventReason:             "FailedScheduling",
		},
		{
			name:    "prebind pod cancelled during prebind (external preemption)",
			sendPod: testPod,
			registerPluginFuncs: []tf.RegisterPluginFunc{
				tf.RegisterPreBindPlugin("BlockingPreBindPlugin", NewBlockingPreBindPlugin),
			},
			mockScheduleResult: scheduleResultOk,
			postSchedulingCycle: func(ctx context.Context, sched *Scheduler) {
				<-blockingPreBindStartCh // Wait for plugin to start
				// Trigger preemption from "outside"
				if bp := sched.Profiles[testSchedulerName].GetPodInPreBind(testPod.UID); bp != nil {
					bp.CancelPod("context cancelled externally")
				}
			},
			asyncAPICallsEnabled:                   ptr.To(false),
			nominatedNodeNameForExpectationEnabled: ptr.To(true),
			expectAssumedPod:                       assignedTestPod,
			expectErrorPod:                         assignedTestPod,
			expectForgetPod:                        assignedTestPod,
			expectNominatedNodeName:                "",
			expectPodInBackoffQ:                    testPod,
			expectError:                            fmt.Errorf(`running PreBind plugin "BlockingPreBindPlugin": context cancelled externally`),
			eventReason:                            "FailedScheduling",
		},
		{
			name:                "binding failed",
			sendPod:             testPod,
			injectBindError:     bindingErr,
			mockScheduleResult:  scheduleResultOk,
			expectBind:          fakeBinding,
			expectAssumedPod:    assignedTestPod,
			expectError:         fmt.Errorf("running Bind plugin %q: %w", "DefaultBinder", bindingErr),
			expectErrorPod:      assignedTestPod,
			expectForgetPod:     assignedTestPod,
			expectPodInBackoffQ: testPod,
			eventReason:         "FailedScheduling",
		},
		{
			name:               "bind assumed pod scheduled",
			sendPod:            testPod,
			mockScheduleResult: scheduleResultOk,
			expectBind:         fakeBinding,
			expectAssumedPod:   assignedTestPod,
			eventReason:        "Scheduled",
		},
		{
			name:               "deleting pod",
			sendPod:            deletingPod("foo"),
			mockScheduleResult: emptyScheduleResult,
			eventReason:        "FailedScheduling",
		},
		{
			name: "pod with existing nominated node name on scheduling error clears nomination",
			sendPod: func() *v1.Pod {
				p := podWithID("foo", "")
				p.Status.NominatedNodeName = "existing-node"
				return p
			}(),
			injectSchedulingError: schedulingErr,
			mockScheduleResult:    scheduleResultOk,
			expectError:           schedulingErr,
			expectErrorPod: func() *v1.Pod {
				p := podWithID("foo", "")
				p.Status.NominatedNodeName = "existing-node"
				return p
			}(),
			expectPodInBackoffQ: func() *v1.Pod {
				p := podWithID("foo", "")
				p.Status.NominatedNodeName = "existing-node"
				return p
			}(),
			// Depending on the timing, if asyncAPICallsEnabled, the NNN update might not be sent yet while checking the expectNominatedNodeName.
			// So, asyncAPICallsEnabled is set to false.
			// TODO(Argh4k): create a method on APIDispatcher to wait for all API calls to finish to ease testing.
			asyncAPICallsEnabled:    ptr.To(false),
			expectNominatedNodeName: "",
			eventReason:             "FailedScheduling",
		},
	}

	type schedFeatures struct {
		asyncAPICallsEnabled                   bool
		nominatedNodeNameForExpectationEnabled bool
	}

	withSchedulingGroup := func(pod *v1.Pod, group *v1.PodSchedulingGroup) *v1.Pod {
		if pod == nil {
			return nil
		}
		newPod := pod.DeepCopy()
		newPod.Spec.SchedulingGroup = group
		return newPod
	}

	testFunc := func(t *testing.T, item testItem, scheduleAsPodGroup bool, features schedFeatures) {
		logger, ctx := ktesting.NewTestContext(t)
		var gotError error
		var gotPod *v1.Pod
		var gotForgetPod *v1.Pod
		var gotAssumedPod *v1.Pod
		var gotBinding *v1.Binding
		var gotNominatingInfo *fwk.NominatingInfo

		var clientObjs []runtime.Object
		var podGroup *schedulingv1beta1.PodGroup
		if scheduleAsPodGroup {
			group := &v1.PodSchedulingGroup{
				PodGroupName: new("pg"),
			}
			// When scheduling a pod as a pod group, set scheduling group to all relevant pods.
			item.sendPod = withSchedulingGroup(item.sendPod, group)
			item.expectErrorPod = withSchedulingGroup(item.expectErrorPod, group)
			item.expectPodInBackoffQ = withSchedulingGroup(item.expectPodInBackoffQ, group)
			if item.expectPodInUnschedulable != nil {
				// Pods from a pod group skip unschedulableEntities structure and land directly in the backoffQ.
				item.expectPodInBackoffQ = withSchedulingGroup(item.expectPodInUnschedulable, group)
				item.expectPodInUnschedulable = nil
			}

			podGroup = &schedulingv1beta1.PodGroup{
				ObjectMeta: metav1.ObjectMeta{Name: "pg", Namespace: item.sendPod.Namespace},
			}
			clientObjs = []runtime.Object{item.sendPod, podGroup}
		} else {
			clientObjs = []runtime.Object{item.sendPod}
		}
		client := clientsetfake.NewClientset(clientObjs...)
		informerFactory := informers.NewSharedInformerFactory(client, 0)
		client.PrependReactor("create", "pods", func(action clienttesting.Action) (bool, runtime.Object, error) {
			if action.GetSubresource() != "binding" {
				return false, nil, nil
			}
			gotBinding = action.(clienttesting.CreateAction).GetObject().(*v1.Binding)
			return true, gotBinding, item.injectBindError
		})

		var apiDispatcher *apidispatcher.APIDispatcher
		if features.asyncAPICallsEnabled {
			apiDispatcher = apidispatcher.New(client, 16, apicalls.Relevances)
			apiDispatcher.Run(logger)
			defer apiDispatcher.Close()
		}

		internalCache := internalcache.New(ctx, apiDispatcher, scheduleAsPodGroup, false)

		if scheduleAsPodGroup {
			internalCache.AddPodGroupMember(item.sendPod)
			internalCache.AddGenericPodGroup(fwk.NewGenericPodGroup(podGroup))
		}
		cache := &fakecache.Cache{
			Cache: internalCache,
			ForgetFunc: func(pod *v1.Pod) {
				gotForgetPod = pod
			},
			AssumeFunc: func(pod *v1.Pod) {
				gotAssumedPod = pod
			},
			IsAssumedPodFunc: func(pod *v1.Pod) bool {
				if pod == nil || gotAssumedPod == nil {
					return false
				}
				return pod.UID == gotAssumedPod.UID
			},
		}
		mu := &sync.Mutex{}
		updatedNominatedNodeName := item.sendPod.Status.NominatedNodeName
		client.PrependReactor("patch", "pods", func(action clienttesting.Action) (bool, runtime.Object, error) {
			if action.GetSubresource() != "status" {
				return false, nil, nil
			}
			patchAction := action.(clienttesting.PatchAction)
			patch := patchAction.GetPatch()
			patchMap := map[string]map[string]json.RawMessage{}
			if err := json.Unmarshal(patch, &patchMap); err != nil {
				t.Fatalf("Failed to unmarshal patch %q: %v", patch, err)
			}
			statusMap, ok := patchMap["status"]
			if !ok {
				t.Fatalf("patch doesn't include status: %q", patch)
			}
			nnn, ok := statusMap["nominatedNodeName"]
			if !ok {
				return false, nil, nil
			}
			mu.Lock()
			updatedNominatedNodeName = strings.Trim(string(nnn), "\"")
			if updatedNominatedNodeName == "null" {
				// NNN has to be cleared with this patch.
				updatedNominatedNodeName = ""
			}
			mu.Unlock()
			return false, nil, nil
		})

		schedFramework, err := tf.NewFramework(ctx,
			append(item.registerPluginFuncs,
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			),
			testSchedulerName,
			frameworkruntime.WithClientSet(client),
			frameworkruntime.WithAPIDispatcher(apiDispatcher),
			frameworkruntime.WithEventRecorder(eventBroadcaster.NewRecorder(scheme.Scheme, testSchedulerName)),
			frameworkruntime.WithWaitingPods(frameworkruntime.NewWaitingPodsMap()),
			frameworkruntime.WithPodsInPreBind(frameworkruntime.NewPodsInPreBindMap()),
			frameworkruntime.WithInformerFactory(informerFactory),
		)
		if err != nil {
			t.Fatal(err)
		}

		ar := metrics.NewMetricsAsyncRecorder(10, 1*time.Second, ctx.Done())
		queue := internalqueue.NewSchedulingQueue(nil, informerFactory, internalqueue.WithMetricsRecorder(ar), internalqueue.WithAPIDispatcher(apiDispatcher))
		schedFramework.SetPodNominator(queue)
		if features.asyncAPICallsEnabled {
			schedFramework.SetAPICacher(apicache.New(queue, cache))
		}

		sched := &Scheduler{
			Cache:                                  cache,
			client:                                 client,
			NextEntity:                             queue.Pop,
			SchedulingQueue:                        queue,
			Profiles:                               profile.Map{testSchedulerName: schedFramework},
			APIDispatcher:                          apiDispatcher,
			nodeInfoSnapshot:                       internalcache.NewEmptySnapshot(),
			nominatedNodeNameForExpectationEnabled: features.nominatedNodeNameForExpectationEnabled,
		}
		initTestAlgorithm(t, sched)
		informerFactory.StartWithContext(ctx)
		informerFactory.WaitForCacheSyncWithContext(ctx)

		if scheduleAsPodGroup {
			queue.AddGenericPodGroup(logger, fwk.NewGenericPodGroup(podGroup))
		}
		queue.Add(ctx, item.sendPod)

		sched.SchedulePod = func(ctx context.Context, fwk framework.Framework, state fwk.CycleState, podInfo *framework.QueuedPodInfo) (ScheduleResult, error) {
			return item.mockScheduleResult, item.injectSchedulingError
		}
		sched.FailureHandler = func(ctx context.Context, fwk framework.Framework, p *framework.QueuedPodInfo, status *fwk.Status, ni *fwk.NominatingInfo, start time.Time) {
			gotPod = p.Pod
			gotError = status.AsError()
			gotNominatingInfo = ni

			sched.handleSchedulingFailure(ctx, fwk, p, status, ni, start)
		}
		called := make(chan struct{})
		stopFunc, err := eventBroadcaster.StartEventWatcher(func(obj runtime.Object) {
			e, _ := obj.(*eventsv1.Event)
			if e.Reason != item.eventReason {
				t.Errorf("got event %v, want %v", e.Reason, item.eventReason)
			}
			close(called)
		})
		if err != nil {
			t.Fatal(err)
		}
		sched.ScheduleOne(ctx)

		if item.postSchedulingCycle != nil {
			item.postSchedulingCycle(ctx, sched)
		}

		if item.podToAdmit != nil {
			for {
				if waitingPod := sched.Profiles[testSchedulerName].GetWaitingPod(item.podToAdmit.pod); waitingPod != nil {
					waitingPod.Allow(item.podToAdmit.pluginName)
					break
				}
			}
		}

		<-called

		// TODO(Argh4k): Re-enable this assumption for item.expectError != nil once solution to
		// https://github.com/kubernetes/kubernetes/issues/137125 is agreed upon and implemented.
		// Right now, handleSchedulingFailure does not guarantee that all updates
		// to nominated nodes will be send out as patch calls as its:
		// - refreshes pod with data from informer cache that can be not up to date
		// - with async calls enabled the previous update to NNN can still be sitting in async queue
		mu.Lock()
		// Cases with expected error are tested below
		if item.expectError == nil && item.expectNominatedNodeName != updatedNominatedNodeName {
			t.Errorf("Expected nominated node name %q, got %q", item.expectNominatedNodeName, updatedNominatedNodeName)
		}
		mu.Unlock()

		// When a pod is scheduled as a pod group, it is assumed first in the snapshot,
		// meaning that assumed and forgotten pods obtained from cache would be nil in some cases.
		// It also sometimes differently sets nodeName on an error pod,
		// which is irrelevant for the actual correctness.
		if !scheduleAsPodGroup {
			if diff := cmp.Diff(item.expectAssumedPod, gotAssumedPod); diff != "" {
				t.Errorf("Unexpected assumed pod (-want,+got):\n%s", diff)
			}
			if diff := cmp.Diff(item.expectErrorPod, gotPod); diff != "" {
				t.Errorf("Unexpected error pod (-want,+got):\n%s", diff)
			}
			if diff := cmp.Diff(item.expectForgetPod, gotForgetPod); diff != "" {
				t.Errorf("Unexpected forget pod (-want,+got):\n%s", diff)
			}
		}
		if item.expectError == nil || gotError == nil {
			if !errors.Is(gotError, item.expectError) {
				t.Errorf("Unexpected error. Wanted %v, got %v", item.expectError, gotError)
			}
		} else if item.expectError.Error() != gotError.Error() {
			t.Errorf("Unexpected error. Wanted %v, got %v", item.expectError.Error(), gotError.Error())
		}
		if item.expectError != nil {
			expectedNominatingInfo := &fwk.NominatingInfo{NominatingMode: fwk.ModeOverride, NominatedNodeName: ""}
			if diff := cmp.Diff(expectedNominatingInfo, gotNominatingInfo); diff != "" {
				t.Errorf("Unexpected nominatingInfo (-want,+got):\n%s", diff)
			}
		}
		if diff := cmp.Diff(item.expectBind, gotBinding); diff != "" {
			t.Errorf("Unexpected binding (-want,+got):\n%s", diff)
		}
		// We have to use wait here because the Pod goes to the binding cycle in some test cases
		// and the inflight pods might not be empty immediately at this point in such case.
		if err := wait.PollUntilContextTimeout(ctx, time.Millisecond*200, wait.ForeverTestTimeout, false, func(ctx context.Context) (bool, error) {
			return len(queue.InFlightPods()) == 0, nil
		}); err != nil {
			t.Errorf("in-flight pods should be always empty after SchedulingOne. It has %v Pods", len(queue.InFlightPods()))
		}
		podsInBackoffQ := queue.PodsInBackoffQ()
		if item.expectPodInBackoffQ != nil {
			if scheduleAsPodGroup {
				// For pod groups, the pod might be in pending pod group pods instead of backoffQ.
				// We can check if it's still in the scheduling queue via GetPod.
				_, ok := queue.GetPod(ctx, item.expectPodInBackoffQ.Name, item.expectPodInBackoffQ.Namespace, item.expectPodInBackoffQ.Spec.SchedulingGroup)
				if !ok {
					t.Errorf("Expected to find pod in scheduling queue, but it's not there.\nWant: %v", item.expectPodInBackoffQ)
				}
			} else if !podListContainsPod(podsInBackoffQ, item.expectPodInBackoffQ) {
				t.Errorf("Expected to find pod in backoffQ, but it's not there.\nWant: %v,\ngot: %v", item.expectPodInBackoffQ, podsInBackoffQ)
			}
		} else {
			if len(podsInBackoffQ) > 0 {
				t.Errorf("Expected backoffQ to be empty, but it's not.\nGot: %v", podsInBackoffQ)
			}
		}
		unschedulablePods := queue.UnschedulablePods()
		if item.expectPodInUnschedulable != nil {
			if !podListContainsPod(unschedulablePods, item.expectPodInUnschedulable) {
				t.Errorf("Expected to find pod in unschedulable, but it's not there.\nWant: %v,\ngot: %v", item.expectPodInUnschedulable, unschedulablePods)
			}
		} else {
			if len(unschedulablePods) > 0 {
				t.Errorf("Expected unschedulable pods to be empty, but it's not.\nGot: %v", unschedulablePods)
			}
		}
		stopFunc()
	}

	// Test with AsyncAPICalls and NominatedNodeNameForExpectation feature gates
	for _, item := range table {
		asyncAPICallsEnabled := []bool{true, false}
		if item.asyncAPICallsEnabled != nil {
			asyncAPICallsEnabled = []bool{*item.asyncAPICallsEnabled}
		}
		for _, asyncAPICallsEnabled := range asyncAPICallsEnabled {
			nominatedNodeNameForExpectationEnabled := []bool{true, false}
			if item.nominatedNodeNameForExpectationEnabled != nil {
				nominatedNodeNameForExpectationEnabled = []bool{*item.nominatedNodeNameForExpectationEnabled}
			}
			for _, nominatedNodeNameForExpectationEnabled := range nominatedNodeNameForExpectationEnabled {
				scheduleAsPodGroup := []bool{true, false}
				if item.scheduleAsPodGroup != nil {
					scheduleAsPodGroup = []bool{*item.scheduleAsPodGroup}
				}
				// Test scheduling scenarios treating the pod as individual or part of a pod group.
				for _, scheduleAsPodGroup := range scheduleAsPodGroup {
					t.Run(fmt.Sprintf("%s (AsyncAPICalls: %v, NominatedNodeNameForExpectation: %v, Schedule as PodGroup: %v)", item.name,
						asyncAPICallsEnabled, nominatedNodeNameForExpectationEnabled, scheduleAsPodGroup), func(t *testing.T) {
						if scheduleAsPodGroup {
							// When scheduling pod as a pod group, GenericWorkload feature gate has to be enabled.
							featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.GenericWorkload, true)
						}
						testFunc(t, item, scheduleAsPodGroup, schedFeatures{
							asyncAPICallsEnabled:                   asyncAPICallsEnabled,
							nominatedNodeNameForExpectationEnabled: nominatedNodeNameForExpectationEnabled,
						})
					})
				}
			}
		}
	}
}

// unreserveAndForgetFromSnapshot restores the nomination that Assume had removed, working off the
// Pod snapshot taken at Pop. It runs before the failure handler and outside the requeue path, so
// neither the UID check in handleSchedulingFailure nor the one in
// AddUnschedulablePodIfNotPresent can stop it from re-recording a nomination for a Pod that was
// deleted and recreated meanwhile. Such an entry would be permanent, because the nominator is
// keyed by UID and no future event for this name will ever carry the old one.
func TestUnreserveAndForgetSkipsNominationForRecreatedPod(t *testing.T) {
	logger, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	assumedPod := st.MakePod().Name("foo").Namespace("ns").UID("old-uid").Node("node1").NominatedNodeName("node1").SchedulerName(testSchedulerName).Obj()
	// The replacement is still pending, so the nominator's existing liveness checks - the Pod
	// exists, and it is not scheduled yet - both pass. Only the UID tells them apart.
	recreatedPod := assumedPod.DeepCopy()
	recreatedPod.UID = "new-uid"
	recreatedPod.Spec.NodeName = ""

	client := clientsetfake.NewClientset(recreatedPod)
	informerFactory := informers.NewSharedInformerFactory(client, 0)
	eventBroadcaster := events.NewBroadcaster(&events.EventSinkImpl{Interface: client.EventsV1()})

	ar := metrics.NewMetricsAsyncRecorder(10, time.Second, ctx.Done())
	queue := internalqueue.NewSchedulingQueue(nil, informerFactory, internalqueue.WithMetricsRecorder(ar))

	schedFramework, err := tf.NewFramework(ctx,
		[]tf.RegisterPluginFunc{
			tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
			tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
		},
		testSchedulerName,
		frameworkruntime.WithClientSet(client),
		frameworkruntime.WithEventRecorder(eventBroadcaster.NewRecorder(scheme.Scheme, testSchedulerName)),
		frameworkruntime.WithInformerFactory(informerFactory),
		frameworkruntime.WithPodNominator(queue),
	)
	if err != nil {
		t.Fatal(err)
	}

	snapshot := internalcache.NewEmptySnapshot()
	alg := &SchedulingAlgorithm{
		nodeInfoSnapshot: snapshot,
	}

	informerFactory.StartWithContext(ctx)
	informerFactory.WaitForCacheSyncWithContext(ctx)

	podInfo := mustNewPodInfo(t, assumedPod)
	if err := snapshot.AssumePod(podInfo); err != nil {
		t.Fatalf("AssumePod: %v", err)
	}

	state := framework.NewCycleState()
	state.SetPodGroupCycleState(state)

	if err := alg.unreserveAndForgetFromSnapshot(ctx, state, schedFramework, &framework.QueuedPodInfo{PodInfo: podInfo}, "node1"); err != nil {
		t.Fatalf("unreserveAndForgetFromSnapshot: %v", err)
	}

	if got := queue.NominatedPodsForNode(logger, "node1"); len(got) != 0 {
		t.Errorf("expected the previous instance to stay out of the nominator, got %v", got)
	}
}

func TestHandleSchedulingFailureSkipsRecreatedPod(t *testing.T) {
	tests := []struct {
		name         string
		recreatedPod *v1.Pod
	}{
		{
			name:         "recreated pod is still pending",
			recreatedPod: st.MakePod().Name("foo").Namespace("ns").UID("new-uid").SchedulerName(testSchedulerName).Obj(),
		},
		{
			// The UID check used to be nested inside the else branch of the NodeName check, so
			// a recreated Pod that had already been bound skipped it entirely. The failure
			// handler then fell through to a namespace/name-addressed status patch and stamped
			// the previous instance's PodScheduled=False onto the recreated Pod.
			name:         "recreated pod is already bound",
			recreatedPod: st.MakePod().Name("foo").Namespace("ns").UID("new-uid").Node("node1").SchedulerName(testSchedulerName).Obj(),
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			logger, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			oldPod := st.MakePod().Name("foo").Namespace("ns").UID("old-uid").NominatedNodeName("node1").SchedulerName(testSchedulerName).Obj()

			client := clientsetfake.NewClientset(oldPod)
			informerFactory := informers.NewSharedInformerFactory(client, 0)
			eventBroadcaster := events.NewBroadcaster(&events.EventSinkImpl{Interface: client.EventsV1()})

			schedFramework, err := tf.NewFramework(ctx,
				[]tf.RegisterPluginFunc{
					tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
					tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
				},
				testSchedulerName,
				frameworkruntime.WithClientSet(client),
				frameworkruntime.WithEventRecorder(eventBroadcaster.NewRecorder(scheme.Scheme, testSchedulerName)),
				frameworkruntime.WithInformerFactory(informerFactory),
			)
			if err != nil {
				t.Fatal(err)
			}

			ar := metrics.NewMetricsAsyncRecorder(10, time.Second, ctx.Done())
			queue := internalqueue.NewSchedulingQueue(nil, informerFactory, internalqueue.WithMetricsRecorder(ar))
			sched := &Scheduler{
				client:          client,
				SchedulingQueue: queue,
			}

			informerFactory.StartWithContext(ctx)
			informerFactory.WaitForCacheSyncWithContext(ctx)

			queue.Add(ctx, oldPod)
			popped, err := queue.Pop(logger)
			if err != nil {
				t.Fatalf("Pop: %v", err)
			}
			if got := queue.InFlightPods(); !podListContainsPod(got, oldPod) {
				t.Fatalf("expected popped pod to be in-flight before failure handling, got %v", got)
			}

			if err := client.CoreV1().Pods(oldPod.Namespace).Delete(ctx, oldPod.Name, metav1.DeleteOptions{}); err != nil {
				t.Fatalf("Delete old pod: %v", err)
			}
			if _, err := client.CoreV1().Pods(tt.recreatedPod.Namespace).Create(ctx, tt.recreatedPod, metav1.CreateOptions{}); err != nil {
				t.Fatalf("Create recreated pod: %v", err)
			}
			podLister := informerFactory.Core().V1().Pods().Lister()
			if err := wait.PollUntilContextTimeout(ctx, time.Millisecond, wait.ForeverTestTimeout, true, func(context.Context) (bool, error) {
				p, err := podLister.Pods(tt.recreatedPod.Namespace).Get(tt.recreatedPod.Name)
				return err == nil && p.UID == tt.recreatedPod.UID, nil
			}); err != nil {
				t.Fatalf("informer cache did not observe recreated pod: %v", err)
			}
			if got := queue.NominatedPodsForNode(logger, "node1"); len(got) != 1 || got[0].GetPod().UID != oldPod.UID {
				t.Fatalf("expected old pod to remain nominated on node1 before failure handling, got %v", got)
			}

			nominatingInfo := &fwk.NominatingInfo{NominatingMode: fwk.ModeOverride, NominatedNodeName: "node1"}
			poppedPod := popped.(*framework.QueuedPodInfo)
			sched.handleSchedulingFailure(ctx, schedFramework, poppedPod, fwk.NewStatus(fwk.Unschedulable, "no fit"), nominatingInfo, time.Now())

			if err := wait.PollUntilContextTimeout(ctx, time.Millisecond, wait.ForeverTestTimeout, false, func(context.Context) (bool, error) {
				return len(queue.InFlightPods()) == 0, nil
			}); err != nil {
				t.Fatalf("in-flight pod was not cleared: %v", queue.InFlightPods())
			}
			if got := queue.PodsInBackoffQ(); len(got) != 0 {
				t.Fatalf("expected recreated pod to stay out of backoffQ, got %v", got)
			}
			if got := queue.UnschedulablePods(); len(got) != 0 {
				t.Fatalf("expected recreated pod to stay out of unschedulablePods, got %v", got)
			}
			if got := queue.NominatedPodsForNode(logger, "node1"); len(got) != 0 {
				t.Fatalf("expected recreated pod to stay out of nominated pods, got %v", got)
			}

			updatedPod, err := client.CoreV1().Pods(tt.recreatedPod.Namespace).Get(ctx, tt.recreatedPod.Name, metav1.GetOptions{})
			if err != nil {
				t.Fatalf("Get pod: %v", err)
			}
			if diff := cmp.Diff(tt.recreatedPod.Status, updatedPod.Status); diff != "" {
				t.Fatalf("expected recreated pod status to remain unchanged (-want,+got):\n%s", diff)
			}
		})
	}
}

type onRequeueSchedulingQueue struct {
	internalqueue.SchedulingQueue
	onRequeue func()
}

func (q *onRequeueSchedulingQueue) AddUnschedulablePodIfNotPresent(ctx context.Context, pod *framework.QueuedPodInfo, podSchedulingCycle int64) error {
	if q.onRequeue != nil {
		q.onRequeue()
	}
	return q.SchedulingQueue.AddUnschedulablePodIfNotPresent(ctx, pod, podSchedulingCycle)
}

// TestHandleSchedulingFailureSkipsSupersededPodFromQueue exercises the TOCTOU window where
// the Pod is recreated after handleSchedulingFailure's podLister.Get read succeeds but before
// AddUnschedulablePodIfNotPresent acquires the queue lock.
func TestHandleSchedulingFailureSkipsSupersededPodFromQueue(t *testing.T) {
	logger, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	oldPod := st.MakePod().Name("foo").Namespace("ns").UID("old-uid").NominatedNodeName("node1").SchedulerName(testSchedulerName).Obj()
	recreatedPod := st.MakePod().Name("foo").Namespace("ns").UID("new-uid").SchedulerName(testSchedulerName).Obj()

	client := clientsetfake.NewClientset(oldPod)
	informerFactory := informers.NewSharedInformerFactory(client, 0)
	eventRecorder := events.NewFakeRecorder(10)

	schedFramework, err := tf.NewFramework(ctx,
		[]tf.RegisterPluginFunc{
			tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
			tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
		},
		testSchedulerName,
		frameworkruntime.WithClientSet(client),
		frameworkruntime.WithEventRecorder(eventRecorder),
		frameworkruntime.WithInformerFactory(informerFactory),
	)
	if err != nil {
		t.Fatal(err)
	}

	ar := metrics.NewMetricsAsyncRecorder(10, time.Second, ctx.Done())
	realQueue := internalqueue.NewSchedulingQueue(nil, informerFactory, internalqueue.WithMetricsRecorder(ar))
	wrappedQueue := &onRequeueSchedulingQueue{
		SchedulingQueue: realQueue,
		onRequeue: func() {
			// Replace oldPod in both the fake client and informer store right before
			// PriorityQueue.AddUnschedulablePodIfNotPresent acquires p.lock.
			if err := client.CoreV1().Pods(oldPod.Namespace).Delete(ctx, oldPod.Name, metav1.DeleteOptions{}); err != nil {
				t.Errorf("Delete old pod: %v", err)
			}
			if _, err := client.CoreV1().Pods(recreatedPod.Namespace).Create(ctx, recreatedPod, metav1.CreateOptions{}); err != nil {
				t.Errorf("Create recreated pod: %v", err)
			}
			if err := informerFactory.Core().V1().Pods().Informer().GetStore().Update(recreatedPod); err != nil {
				t.Errorf("store.Update recreated pod: %v", err)
			}
		},
	}
	sched := &Scheduler{
		client:          client,
		SchedulingQueue: wrappedQueue,
	}

	informerFactory.StartWithContext(ctx)
	informerFactory.WaitForCacheSyncWithContext(ctx)

	realQueue.Add(ctx, oldPod)
	popped, err := realQueue.Pop(logger)
	if err != nil {
		t.Fatalf("Pop: %v", err)
	}
	if got := realQueue.NominatedPodsForNode(logger, "node1"); len(got) != 1 || got[0].GetPod().UID != oldPod.UID {
		t.Fatalf("expected old pod to remain nominated on node1 before failure handling, got %v", got)
	}

	nominatingInfo := &fwk.NominatingInfo{NominatingMode: fwk.ModeOverride, NominatedNodeName: "node1"}
	poppedPod := popped.(*framework.QueuedPodInfo)
	sched.handleSchedulingFailure(ctx, schedFramework, poppedPod, fwk.NewStatus(fwk.Unschedulable, "no fit"), nominatingInfo, time.Now())

	if got := realQueue.InFlightPods(); len(got) != 0 {
		t.Errorf("expected in-flight pod to be cleared, got %v", got)
	}
	if got := realQueue.PodsInBackoffQ(); len(got) != 0 {
		t.Errorf("expected superseded pod to stay out of backoffQ, got %v", got)
	}
	if got := realQueue.UnschedulablePods(); len(got) != 0 {
		t.Errorf("expected superseded pod to stay out of unschedulablePods, got %v", got)
	}
	if got := realQueue.NominatedPodsForNode(logger, "node1"); len(got) != 0 {
		t.Errorf("expected superseded pod nomination to be removed, got %v", got)
	}
	select {
	case ev := <-eventRecorder.Events:
		t.Errorf("expected no FailedScheduling event for superseded pod, got %q", ev)
	default:
	}

	updatedPod, err := client.CoreV1().Pods(recreatedPod.Namespace).Get(ctx, recreatedPod.Name, metav1.GetOptions{})
	if err != nil {
		t.Fatalf("Get pod: %v", err)
	}
	if diff := cmp.Diff(recreatedPod.Status, updatedPod.Status); diff != "" {
		t.Errorf("expected recreated pod status to remain unchanged (-want,+got):\n%s", diff)
	}
}

func TestHandleSchedulingFailureForDeferredResizePod(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodVerticalScalingSchedulerPreemption, true)

	logger, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	pod := st.MakePod().Name("foo").Namespace("ns").UID("pod-uid").Node("node1").SchedulerName(testSchedulerName).Obj()
	pod.Status.Conditions = []v1.PodCondition{
		{
			Type:   v1.PodScheduled,
			Status: v1.ConditionTrue,
		},
		{
			Type:   v1.PodResizePending,
			Reason: v1.PodReasonDeferred,
		},
	}

	node := st.MakeNode().Name("node1").Obj()
	client := clientsetfake.NewClientset(pod, node)
	informerFactory := informers.NewSharedInformerFactory(client, 0)
	eventBroadcaster := events.NewBroadcaster(&events.EventSinkImpl{Interface: client.EventsV1()})

	schedFramework, err := tf.NewFramework(ctx,
		[]tf.RegisterPluginFunc{
			tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
			tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
		},
		testSchedulerName,
		frameworkruntime.WithClientSet(client),
		frameworkruntime.WithEventRecorder(eventBroadcaster.NewRecorder(scheme.Scheme, testSchedulerName)),
		frameworkruntime.WithInformerFactory(informerFactory),
	)
	if err != nil {
		t.Fatal(err)
	}

	ar := metrics.NewMetricsAsyncRecorder(10, time.Second, ctx.Done())
	queue := internalqueue.NewSchedulingQueue(nil, informerFactory, internalqueue.WithMetricsRecorder(ar))
	schedCache := internalcache.New(ctx, nil, false, false /* CompositePodGroup */)
	schedCache.AddNode(logger, node)

	sched := &Scheduler{
		client:          client,
		Cache:           schedCache,
		SchedulingQueue: queue,
		inPlacePodVerticalScalingSchedulerPreemptionEnabled: true,
	}

	informerFactory.StartWithContext(ctx)
	informerFactory.WaitForCacheSyncWithContext(ctx)

	queue.Add(ctx, pod)
	popped, err := queue.Pop(logger)
	if err != nil {
		t.Fatalf("Pop: %v", err)
	}
	poppedPod := popped.(*framework.QueuedPodInfo)

	eventCh := make(chan *eventsv1.Event, 1)
	stopFunc, err := eventBroadcaster.StartEventWatcher(func(obj runtime.Object) {
		if e, ok := obj.(*eventsv1.Event); ok {
			select {
			case eventCh <- e:
			default:
			}
		}
	})
	if err != nil {
		t.Fatal(err)
	}
	defer stopFunc()

	nominatingInfo := &fwk.NominatingInfo{NominatingMode: fwk.ModeOverride, NominatedNodeName: "node1"}
	sched.handleSchedulingFailure(ctx, schedFramework, poppedPod, fwk.NewStatus(fwk.Unschedulable, "no fit"), nominatingInfo, time.Now())

	select {
	case e := <-eventCh:
		if e.Reason != "FailedScheduling" {
			t.Errorf("expected event reason FailedScheduling, got %q", e.Reason)
		}
		if e.Type != v1.EventTypeWarning {
			t.Errorf("expected event type %q, got %q", v1.EventTypeWarning, e.Type)
		}
		if e.Note != "no fit" {
			t.Errorf("expected event note %q, got %q", "no fit", e.Note)
		}
	case <-time.After(wait.ForeverTestTimeout):
		t.Fatal("timed out waiting for FailedScheduling event")
	}

	// Assert queue status: pod should be added back to the queue
	_, found := queue.GetPod(ctx, pod.Name, pod.Namespace, nil)
	if !found {
		t.Errorf("expected pod to be in queue")
	}
	if got := queue.NominatedPodsForNode(logger, "node1"); len(got) != 0 {
		t.Errorf("expected no nominated pods in queue, got %v", got)
	}

	// Retrieve the pod from client to verify status updates
	updatedPod, err := client.CoreV1().Pods(pod.Namespace).Get(ctx, pod.Name, metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}

	// Assert PodScheduled status condition remains True
	var gotScheduledStatus v1.ConditionStatus
	for _, cond := range updatedPod.Status.Conditions {
		if cond.Type == v1.PodScheduled {
			gotScheduledStatus = cond.Status
		}
	}
	if gotScheduledStatus != v1.ConditionTrue {
		t.Errorf("expected PodScheduled condition status to remain True, got %v", gotScheduledStatus)
	}

	// Assert NominatedNodeName remains empty
	if updatedPod.Status.NominatedNodeName != "" {
		t.Errorf("expected NominatedNodeName to remain empty, got %q", updatedPod.Status.NominatedNodeName)
	}
}

func TestHandleSchedulingFailureForResolvedDeferredResize(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodVerticalScalingSchedulerPreemption, true)

	scheduled := v1.PodCondition{Type: v1.PodScheduled, Status: v1.ConditionTrue}
	deferred := v1.PodCondition{Type: v1.PodResizePending, Status: v1.ConditionTrue, Reason: v1.PodReasonDeferred}
	evaluated := v1.PodCondition{Type: v1.SchedulerEvaluationCompleted, Status: v1.ConditionTrue, Reason: v1.PodReasonDeferredPodResize}
	tests := []struct {
		name string
		// cachedConditions are the informer pod's conditions when the cycle fails.
		cachedConditions []v1.PodCondition
	}{
		{
			name:             "no longer deferred",
			cachedConditions: []v1.PodCondition{scheduled},
		},
		{
			name:             "scheduler evaluation already completed",
			cachedConditions: []v1.PodCondition{scheduled, deferred, evaluated},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			logger, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			pod := st.MakePod().Name("foo").Namespace("ns").UID("pod-uid").Node("node1").SchedulerName(testSchedulerName).
				Conditions([]v1.PodCondition{scheduled, deferred}).Obj()
			cachedPod := pod.DeepCopy()
			cachedPod.Status.Conditions = tt.cachedConditions

			node := st.MakeNode().Name("node1").Obj()
			client := clientsetfake.NewClientset(cachedPod, node)
			informerFactory := informers.NewSharedInformerFactory(client, 0)
			// FakeRecorder records synchronously, so an empty channel after the call means no event.
			recorder := events.NewFakeRecorder(1)
			schedFramework, err := tf.NewFramework(ctx,
				[]tf.RegisterPluginFunc{
					tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
					tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
				},
				testSchedulerName,
				frameworkruntime.WithClientSet(client),
				frameworkruntime.WithEventRecorder(recorder),
				frameworkruntime.WithInformerFactory(informerFactory),
			)
			if err != nil {
				t.Fatal(err)
			}

			ar := metrics.NewMetricsAsyncRecorder(10, time.Second, ctx.Done())
			queue := internalqueue.NewSchedulingQueue(nil, informerFactory, internalqueue.WithMetricsRecorder(ar))
			sched := &Scheduler{
				client:          client,
				Cache:           internalcache.New(ctx, nil, false, false /* CompositePodGroup */),
				SchedulingQueue: queue,
				inPlacePodVerticalScalingSchedulerPreemptionEnabled: true,
			}

			informerFactory.Start(ctx.Done())
			informerFactory.WaitForCacheSync(ctx.Done())

			queue.Add(ctx, pod)
			popped, err := queue.Pop(logger)
			if err != nil {
				t.Fatalf("Pop: %v", err)
			}
			nominatingInfo := &fwk.NominatingInfo{NominatingMode: fwk.ModeOverride, NominatedNodeName: "node1"}
			sched.handleSchedulingFailure(ctx, schedFramework, popped.(*framework.QueuedPodInfo), fwk.NewStatus(fwk.Unschedulable, "no fit"), nominatingInfo, time.Now())

			if _, found := queue.GetPod(ctx, pod.Name, pod.Namespace, nil); found {
				t.Error("expected the pod not to be requeued")
			}
			select {
			case e := <-recorder.Events:
				t.Errorf("unexpected event for resolved deferred resize: %s", e)
			default:
			}
			for _, action := range client.Actions() {
				if action.GetVerb() == "patch" {
					t.Errorf("unexpected patch of a running pod: %v", action)
				}
			}
		})
	}
}

func TestBindingCycleForDeferredResizeStaleGeneration(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodVerticalScalingSchedulerPreemption, true)
	logger, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	scheduled := v1.PodCondition{Type: v1.PodScheduled, Status: v1.ConditionTrue}
	deferred := v1.PodCondition{Type: v1.PodResizePending, Status: v1.ConditionTrue, Reason: v1.PodReasonDeferred}

	pod := st.MakePod().Name("foo").Namespace("ns").UID("pod-uid").Node("node1").SchedulerName(testSchedulerName).
		Conditions([]v1.PodCondition{scheduled, deferred}).Obj()
	pod.Generation = 1

	cachedPod := pod.DeepCopy()
	cachedPod.Generation = 2

	node := st.MakeNode().Name("node1").Obj()
	client := clientsetfake.NewClientset(cachedPod, node)
	informerFactory := informers.NewSharedInformerFactory(client, 0)
	recorder := events.NewFakeRecorder(10)

	fts := feature.Features{EnableInPlacePodVerticalScalingSchedulerPreemption: true}
	schedFramework, err := tf.NewFramework(ctx,
		[]tf.RegisterPluginFunc{
			tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
			tf.RegisterPluginAsExtensions(deferredpodscheduling.Name, frameworkruntime.FactoryAdapter(fts, deferredpodscheduling.New), "Bind"),
			tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
		},
		testSchedulerName,
		frameworkruntime.WithClientSet(client),
		frameworkruntime.WithEventRecorder(recorder),
		frameworkruntime.WithInformerFactory(informerFactory),
		frameworkruntime.WithWaitingPods(frameworkruntime.NewWaitingPodsMap()),
		frameworkruntime.WithPodsInPreBind(frameworkruntime.NewPodsInPreBindMap()),
	)
	if err != nil {
		t.Fatal(err)
	}

	ar := metrics.NewMetricsAsyncRecorder(10, time.Second, ctx.Done())
	queue := internalqueue.NewSchedulingQueue(nil, informerFactory, internalqueue.WithMetricsRecorder(ar))
	schedCache := internalcache.New(ctx, nil, false, false /* CompositePodGroup */)
	schedCache.AddNode(logger, node)
	if err := schedCache.AddPod(logger, cachedPod); err != nil {
		t.Fatal(err)
	}

	sched := &Scheduler{
		logger:           logger,
		client:           client,
		Cache:            schedCache,
		nodeInfoSnapshot: internalcache.NewEmptySnapshot(),
		SchedulingQueue:  queue,
		Profiles:         profile.Map{testSchedulerName: schedFramework},
		inPlacePodVerticalScalingSchedulerPreemptionEnabled: true,
	}
	sched.FailureHandler = sched.handleSchedulingFailure
	initTestAlgorithm(t, sched)

	informerFactory.Start(ctx.Done())
	informerFactory.WaitForCacheSync(ctx.Done())

	queue.Add(ctx, pod)
	popped, err := queue.Pop(logger)
	if err != nil {
		t.Fatalf("Pop: %v", err)
	}
	poppedPod := popped.(*framework.QueuedPodInfo)

	sched.runBindingCycle(ctx, framework.NewCycleState(), schedFramework, ScheduleResult{SuggestedHost: "node1"}, poppedPod, time.Now(), framework.NewPodsToActivate())

	activePods := queue.PodsInActiveQ()
	if len(activePods) != 1 || activePods[0].UID != pod.UID || activePods[0].Generation != 2 {
		t.Fatalf("expected updated pod (generation 2) in activeQ, got %+v", activePods)
	}
	if inFlight := queue.InFlightPods(); len(inFlight) != 0 {
		t.Errorf("expected no in-flight pods after stale generation handling, got %+v", inFlight)
	}
	requeued, found := queue.GetPod(ctx, pod.Name, pod.Namespace, nil)
	if !found {
		t.Fatal("expected pod to be requeued")
	}
	if requeued.ConsecutiveErrorsCount != 0 {
		t.Errorf("ConsecutiveErrorsCount = %d, want 0", requeued.ConsecutiveErrorsCount)
	}
	select {
	case evt := <-recorder.Events:
		t.Errorf("unexpected event emitted: %s", evt)
	default:
	}
	for _, action := range client.Actions() {
		if action.GetVerb() == "patch" {
			t.Errorf("unexpected status patch for stale generation: %v", action)
		}
	}
}

func TestBindingCycleForDeferredResizeConcurrentUpdate(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodVerticalScalingSchedulerPreemption, true)
	logger, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	scheduled := v1.PodCondition{Type: v1.PodScheduled, Status: v1.ConditionTrue}
	deferred := v1.PodCondition{Type: v1.PodResizePending, Status: v1.ConditionTrue, Reason: v1.PodReasonDeferred}

	pod := st.MakePod().Name("foo").Namespace("ns").UID("pod-uid").Node("node1").SchedulerName(testSchedulerName).
		Conditions([]v1.PodCondition{scheduled, deferred}).Obj()
	pod.Generation = 1

	node := st.MakeNode().Name("node1").Obj()
	client := clientsetfake.NewClientset(pod, node)
	informerFactory := informers.NewSharedInformerFactory(client, 0)
	recorder := events.NewFakeRecorder(10)

	fts := feature.Features{EnableInPlacePodVerticalScalingSchedulerPreemption: true}
	schedFramework, err := tf.NewFramework(ctx,
		[]tf.RegisterPluginFunc{
			tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
			tf.RegisterPluginAsExtensions(deferredpodscheduling.Name, frameworkruntime.FactoryAdapter(fts, deferredpodscheduling.New), "Bind"),
			tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
		},
		testSchedulerName,
		frameworkruntime.WithClientSet(client),
		frameworkruntime.WithEventRecorder(recorder),
		frameworkruntime.WithInformerFactory(informerFactory),
		frameworkruntime.WithWaitingPods(frameworkruntime.NewWaitingPodsMap()),
		frameworkruntime.WithPodsInPreBind(frameworkruntime.NewPodsInPreBindMap()),
	)
	if err != nil {
		t.Fatal(err)
	}

	ar := metrics.NewMetricsAsyncRecorder(10, time.Second, ctx.Done())
	queue := internalqueue.NewSchedulingQueue(nil, informerFactory, internalqueue.WithMetricsRecorder(ar))
	schedCache := internalcache.New(ctx, nil, false, false /* CompositePodGroup */)
	schedCache.AddNode(logger, node)
	if err := schedCache.AddPod(logger, pod); err != nil {
		t.Fatal(err)
	}

	sched := &Scheduler{
		logger:           logger,
		client:           client,
		Cache:            schedCache,
		nodeInfoSnapshot: internalcache.NewEmptySnapshot(),
		SchedulingQueue:  queue,
		Profiles:         profile.Map{testSchedulerName: schedFramework},
		inPlacePodVerticalScalingSchedulerPreemptionEnabled: true,
	}
	sched.FailureHandler = sched.handleSchedulingFailure
	initTestAlgorithm(t, sched)

	patchIntercepted := false
	client.PrependReactor("patch", "pods", func(action clienttesting.Action) (bool, runtime.Object, error) {
		patchIntercepted = true
		// Simulate a concurrent pod update arriving while DeferredPodScheduling.Bind is in progress.
		updatedPod := pod.DeepCopy()
		updatedPod.Labels = map[string]string{"updated": "true"}
		sched.updatePod(pod, updatedPod)
		if activePods := queue.PodsInActiveQ(); len(activePods) != 0 {
			t.Errorf("concurrent updatePod during Bind pushed pod into activeQ while in flight: %+v", activePods)
		}
		if inFlight := queue.InFlightPods(); len(inFlight) != 1 {
			t.Errorf("expected pod to remain in inFlightPods during Bind, got %+v", inFlight)
		}
		return false, nil, nil
	})

	informerFactory.Start(ctx.Done())
	informerFactory.WaitForCacheSync(ctx.Done())

	queue.Add(ctx, pod)
	popped, err := queue.Pop(logger)
	if err != nil {
		t.Fatalf("Pop: %v", err)
	}
	poppedPod := popped.(*framework.QueuedPodInfo)

	sched.runBindingCycle(ctx, framework.NewCycleState(), schedFramework, ScheduleResult{SuggestedHost: "node1"}, poppedPod, time.Now(), framework.NewPodsToActivate())

	if !patchIntercepted {
		t.Fatal("expected DeferredPodScheduling.Bind status patch to run")
	}
	if activePods := queue.PodsInActiveQ(); len(activePods) != 0 {
		t.Errorf("expected activeQ to be empty after Bind completed, got %+v", activePods)
	}
	if inFlight := queue.InFlightPods(); len(inFlight) != 0 {
		t.Errorf("expected no in-flight pods after Bind completed, got %+v", inFlight)
	}
	if _, found := queue.GetPod(ctx, pod.Name, pod.Namespace, nil); found {
		t.Error("expected pod not to be in any scheduling queue after Bind completed")
	}
}

type resizeRelevantPreBindPlugin struct {
	tf.FakePreBindPlugin
	preFlightCalled bool
}

func (pl *resizeRelevantPreBindPlugin) IsRelevantForPodResize() bool {
	return true
}

func (pl *resizeRelevantPreBindPlugin) PreBindPreFlight(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeName string) (*fwk.PreBindPreFlightResult, *fwk.Status) {
	pl.preFlightCalled = true
	return pl.FakePreBindPlugin.PreBindPreFlight(ctx, state, pod, nodeName)
}

func TestBindingCycleForDeferredResizeSkipsNominatedNodeName(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodVerticalScalingSchedulerPreemption, true)
	logger, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	scheduled := v1.PodCondition{Type: v1.PodScheduled, Status: v1.ConditionTrue}
	deferred := v1.PodCondition{Type: v1.PodResizePending, Status: v1.ConditionTrue, Reason: v1.PodReasonDeferred}

	pod := st.MakePod().Name("foo").Namespace("ns").UID("pod-uid").Node("node1").SchedulerName(testSchedulerName).
		Conditions([]v1.PodCondition{scheduled, deferred}).Obj()
	pod.Generation = 1

	node := st.MakeNode().Name("node1").Obj()
	client := clientsetfake.NewClientset(pod, node)
	informerFactory := informers.NewSharedInformerFactory(client, 0)
	recorder := events.NewFakeRecorder(10)

	preBindPlugin := &resizeRelevantPreBindPlugin{}
	fts := feature.Features{EnableInPlacePodVerticalScalingSchedulerPreemption: true}
	schedFramework, err := tf.NewFramework(ctx,
		[]tf.RegisterPluginFunc{
			tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
			tf.RegisterPreBindPlugin(preBindPlugin.Name(), func(context.Context, runtime.Object, fwk.Handle) (fwk.Plugin, error) {
				return preBindPlugin, nil
			}),
			tf.RegisterPluginAsExtensions(deferredpodscheduling.Name, frameworkruntime.FactoryAdapter(fts, deferredpodscheduling.New), "Bind"),
			tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
		},
		testSchedulerName,
		frameworkruntime.WithClientSet(client),
		frameworkruntime.WithEventRecorder(recorder),
		frameworkruntime.WithInformerFactory(informerFactory),
		frameworkruntime.WithWaitingPods(frameworkruntime.NewWaitingPodsMap()),
		frameworkruntime.WithPodsInPreBind(frameworkruntime.NewPodsInPreBindMap()),
	)
	if err != nil {
		t.Fatal(err)
	}

	ar := metrics.NewMetricsAsyncRecorder(10, time.Second, ctx.Done())
	queue := internalqueue.NewSchedulingQueue(nil, informerFactory, internalqueue.WithMetricsRecorder(ar))
	schedCache := internalcache.New(ctx, nil, false, false /* CompositePodGroup */)
	schedCache.AddNode(logger, node)
	if err := schedCache.AddPod(logger, pod); err != nil {
		t.Fatal(err)
	}

	sched := &Scheduler{
		logger:                                 logger,
		client:                                 client,
		Cache:                                  schedCache,
		nodeInfoSnapshot:                       internalcache.NewEmptySnapshot(),
		SchedulingQueue:                        queue,
		Profiles:                               profile.Map{testSchedulerName: schedFramework},
		nominatedNodeNameForExpectationEnabled: true,
		inPlacePodVerticalScalingSchedulerPreemptionEnabled: true,
	}
	sched.FailureHandler = sched.handleSchedulingFailure
	initTestAlgorithm(t, sched)

	informerFactory.Start(ctx.Done())
	informerFactory.WaitForCacheSync(ctx.Done())

	queue.Add(ctx, pod)
	popped, err := queue.Pop(logger)
	if err != nil {
		t.Fatalf("Pop: %v", err)
	}
	poppedPod := popped.(*framework.QueuedPodInfo)

	sched.runBindingCycle(ctx, framework.NewCycleState(), schedFramework, ScheduleResult{SuggestedHost: "node1"}, poppedPod, time.Now(), framework.NewPodsToActivate())

	if preBindPlugin.preFlightCalled {
		t.Error("expected PreBindPreFlight to be skipped for deferred resize pod")
	}
	updatedPod, err := client.CoreV1().Pods(pod.Namespace).Get(ctx, pod.Name, metav1.GetOptions{})
	if err != nil {
		t.Fatalf("Get pod: %v", err)
	}
	if updatedPod.Status.NominatedNodeName != "" {
		t.Errorf("Status.NominatedNodeName = %q, want empty", updatedPod.Status.NominatedNodeName)
	}
	if !schedutil.IsPodResizeSchedulerEvaluationCompleted(updatedPod) {
		t.Error("expected SchedulerEvaluationCompleted condition to be set")
	}
}

// callRecordingQueue records the order of the calls with which
// handleSchedulingFailure nominates a pod and adds it back to the queue.
type callRecordingQueue struct {
	internalqueue.SchedulingQueue
	calls []string
}

func (q *callRecordingQueue) AddNominatedPod(logger klog.Logger, pi fwk.PodInfo, nominatingInfo *fwk.NominatingInfo) {
	q.calls = append(q.calls, "AddNominatedPod")
	q.SchedulingQueue.AddNominatedPod(logger, pi, nominatingInfo)
}

func (q *callRecordingQueue) AddUnschedulablePodIfNotPresent(ctx context.Context, pInfo *framework.QueuedPodInfo, podSchedulingCycle int64) error {
	q.calls = append(q.calls, "AddUnschedulablePodIfNotPresent")
	return q.SchedulingQueue.AddUnschedulablePodIfNotPresent(ctx, pInfo, podSchedulingCycle)
}

// TestHandleSchedulingFailureNominatesBeforeRequeue checks that with the
// DRAPreemption feature gate, handleSchedulingFailure updates the nomination
// of the pod before it adds the pod back to the queue. In the other order, the
// scheduling goroutine can pop the pod and nominate it again before a binding
// goroutine applies the result of the failed attempt, which would overwrite
// the newer nomination.
func TestHandleSchedulingFailureNominatesBeforeRequeue(t *testing.T) {
	for _, draPreemption := range []bool{false, true} {
		t.Run(fmt.Sprintf("DRAPreemption=%v", draPreemption), func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DRAPreemption, draPreemption)
			logger, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			pod := st.MakePod().Name("foo").Namespace("ns").UID("pod-uid").SchedulerName(testSchedulerName).Obj()
			client := clientsetfake.NewClientset(pod)
			informerFactory := informers.NewSharedInformerFactory(client, 0)
			eventBroadcaster := events.NewBroadcaster(&events.EventSinkImpl{Interface: client.EventsV1()})
			ar := metrics.NewMetricsAsyncRecorder(10, time.Second, ctx.Done())
			queue := &callRecordingQueue{SchedulingQueue: internalqueue.NewSchedulingQueue(nil, informerFactory, internalqueue.WithMetricsRecorder(ar))}
			schedFramework, err := tf.NewFramework(ctx,
				[]tf.RegisterPluginFunc{
					tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
					tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
				},
				testSchedulerName,
				frameworkruntime.WithClientSet(client),
				frameworkruntime.WithEventRecorder(eventBroadcaster.NewRecorder(scheme.Scheme, testSchedulerName)),
				frameworkruntime.WithInformerFactory(informerFactory),
				frameworkruntime.WithPodNominator(queue.SchedulingQueue),
			)
			if err != nil {
				t.Fatal(err)
			}
			sched := &Scheduler{client: client, SchedulingQueue: queue}

			informerFactory.StartWithContext(ctx)
			informerFactory.WaitForCacheSyncWithContext(ctx)

			queue.Add(ctx, pod)
			popped, err := queue.Pop(logger)
			if err != nil {
				t.Fatalf("Pop: %v", err)
			}
			nominatingInfo := &fwk.NominatingInfo{NominatingMode: fwk.ModeOverride, NominatedNodeName: "node1"}
			sched.handleSchedulingFailure(ctx, schedFramework, popped.(*framework.QueuedPodInfo), fwk.NewStatus(fwk.Unschedulable, "no fit"), nominatingInfo, time.Now())

			wantCalls := []string{"AddUnschedulablePodIfNotPresent", "AddNominatedPod"}
			if draPreemption {
				wantCalls = []string{"AddNominatedPod", "AddUnschedulablePodIfNotPresent"}
			}
			if diff := cmp.Diff(wantCalls, queue.calls); diff != "" {
				t.Errorf("Unexpected order of queue calls (-want,+got):\n%s", diff)
			}
			if got := queue.NominatedPodsForNode(logger, "node1"); len(got) != 1 {
				t.Errorf("Nominated pods of node1: got %d, want 1", len(got))
			}
		})
	}
}

// TestHandleSchedulingFailureOfAssumedPodRequeuesBlockedPods checks that with
// the DRAPreemption feature gate, the pods blocked by the nomination of a pod
// are requeued when Reserve or Permit rejected that pod after it got assumed
// on its nominated node, also when the pod is not added back to the queue
// because it is gone from the informer cache.
func TestHandleSchedulingFailureOfAssumedPodRequeuesBlockedPods(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DRAPreemption, true)
	logger, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	pod := st.MakePod().Name("foo").Namespace("ns").UID("pod-uid").Priority(highPriority).SchedulerName(testSchedulerName).Obj()
	blockedPod := st.MakePod().Name("blocked").Namespace("ns").UID("blocked-uid").Priority(lowPriority).SchedulerName(testSchedulerName).Obj()
	client := clientsetfake.NewClientset(pod, blockedPod)
	informerFactory := informers.NewSharedInformerFactory(client, 0)
	podStore := informerFactory.Core().V1().Pods().Informer().GetStore()
	for _, p := range []*v1.Pod{pod, blockedPod} {
		if err := podStore.Add(p); err != nil {
			t.Fatal(err)
		}
	}
	eventBroadcaster := events.NewBroadcaster(&events.EventSinkImpl{Interface: client.EventsV1()})
	ar := metrics.NewMetricsAsyncRecorder(10, time.Second, ctx.Done())
	queueingHintMap := internalqueue.QueueingHintMapPerProfile{
		testSchedulerName: {
			framework.EventAssignedPodDelete: {
				{
					PluginName: "fooPlugin",
					QueueingHintFn: func(klog.Logger, *v1.Pod, interface{}, interface{}) (fwk.QueueingHint, error) {
						return fwk.Queue, nil
					},
				},
			},
		},
	}
	queue := internalqueue.NewSchedulingQueue(nil, informerFactory,
		internalqueue.WithMetricsRecorder(ar),
		internalqueue.WithQueueingHintMapPerProfile(queueingHintMap))
	schedFramework, err := tf.NewFramework(ctx,
		[]tf.RegisterPluginFunc{
			tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
			tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
		},
		testSchedulerName,
		frameworkruntime.WithClientSet(client),
		frameworkruntime.WithEventRecorder(eventBroadcaster.NewRecorder(scheme.Scheme, testSchedulerName)),
		frameworkruntime.WithInformerFactory(informerFactory),
		frameworkruntime.WithPodNominator(queue),
	)
	if err != nil {
		t.Fatal(err)
	}
	sched := &Scheduler{client: client, SchedulingQueue: queue}

	// blockedPod was rejected while pod was nominated to node1.
	queue.Add(ctx, blockedPod)
	popped, err := queue.Pop(logger)
	if err != nil {
		t.Fatalf("Pop: %v", err)
	}
	blockedPodInfo := popped.(*framework.QueuedPodInfo)
	blockedPodInfo.UnschedulablePlugins = sets.New("fooPlugin")
	if err := queue.AddUnschedulablePodIfNotPresent(ctx, blockedPodInfo, queue.SchedulingCycle()); err != nil {
		t.Fatalf("AddUnschedulablePodIfNotPresent: %v", err)
	}

	// pod got assumed on its nominated node, then Reserve rejected it.
	queue.Add(ctx, pod)
	popped, err = queue.Pop(logger)
	if err != nil {
		t.Fatalf("Pop: %v", err)
	}
	podInfo := popped.(*framework.QueuedPodInfo)
	queue.AddNominatedPod(logger, podInfo.PodInfo, &fwk.NominatingInfo{NominatingMode: fwk.ModeOverride, NominatedNodeName: "node1"})
	assumedPodInfo := podInfo.DeepCopy()
	assumedPodInfo.Pod.Spec.NodeName = "node1"
	// The pod got deleted in the meantime: the informer cache doesn't have
	// it anymore, but the event handler has not removed it from the queue yet.
	if err := podStore.Delete(pod); err != nil {
		t.Fatal(err)
	}

	sched.handleSchedulingFailure(ctx, schedFramework, assumedPodInfo, fwk.NewStatus(fwk.Unschedulable, "reserve rejected"), clearNominatedNode, time.Now())

	if got := queue.NominatedPodsForNode(logger, "node1"); len(got) != 0 {
		t.Errorf("Nominated pods of node1: got %d, want 0", len(got))
	}
	if got := queue.UnschedulablePods(); podListContainsPod(got, blockedPod) {
		t.Errorf("Pod blocked by the nomination was not requeued, unschedulable pods: %v", got)
	}
}

func TestHandleSchedulingFailure_PodGroupFitErrorCloned(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.GenericWorkload, true)

	logger, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	pg := st.MakePodGroup().Name("pg1").Namespace("ns").MinCount(2).Obj()
	pod1 := st.MakePod().Name("pod1").Namespace("ns").UID("uid1").PodGroupName("pg1").SchedulerName(testSchedulerName).Obj()
	pod2 := st.MakePod().Name("pod2").Namespace("ns").UID("uid2").PodGroupName("pg1").SchedulerName(testSchedulerName).Obj()

	client := clientsetfake.NewClientset(pod1, pod2)
	informerFactory := informers.NewSharedInformerFactory(client, 0)

	schedFramework, err := tf.NewFramework(ctx,
		[]tf.RegisterPluginFunc{
			tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
			tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
		},
		testSchedulerName,
		frameworkruntime.WithClientSet(client),
		frameworkruntime.WithEventRecorder(events.NewFakeRecorder(100)),
		frameworkruntime.WithInformerFactory(informerFactory),
	)
	if err != nil {
		t.Fatal(err)
	}

	ar := metrics.NewMetricsAsyncRecorder(10, time.Second, ctx.Done())
	queue := internalqueue.NewSchedulingQueue(nil, informerFactory, internalqueue.WithMetricsRecorder(ar))
	sched := &Scheduler{
		client:          client,
		SchedulingQueue: queue,
	}

	informerFactory.StartWithContext(ctx)
	informerFactory.WaitForCacheSyncWithContext(ctx)

	queue.AddGenericPodGroup(logger, fwk.NewGenericPodGroup(pg))
	queue.Add(ctx, pod1)
	queue.Add(ctx, pod2)

	entity, err := queue.Pop(logger)
	if err != nil {
		t.Fatalf("Failed to pop pod group: %v", err)
	}
	pgInfo := entity.(*framework.QueuedPodGroupInfo)

	var poppedPods []*framework.QueuedPodInfo
	for pInfo := range pgInfo.ForEachPodInfo() {
		poppedPods = append(poppedPods, pInfo)
	}
	if len(poppedPods) != 2 {
		t.Fatalf("Expected 2 popped pods, got %d", len(poppedPods))
	}

	fitError := &podGroupFitError{
		status:               fwk.NewStatus(fwk.Unschedulable, "pod group unschedulable"),
		unschedulablePlugins: sets.New("pluginA", "pluginB"),
		pendingPlugins:       sets.New("pluginC"),
	}
	status := fwk.NewStatus(fwk.Unschedulable, "gang unschedulable").WithError(fitError)

	for _, pInfo := range poppedPods {
		sched.handleSchedulingFailure(ctx, schedFramework, pInfo, status.Clone(), nil, time.Now())
	}

	queuedPod1, ok := queue.GetPod(ctx, pod1.Name, pod1.Namespace, pod1.Spec.SchedulingGroup)
	if !ok {
		t.Fatalf("Failed to get pod1 from the queue")
	}
	queuedPod2, ok := queue.GetPod(ctx, pod2.Name, pod2.Namespace, pod2.Spec.SchedulingGroup)
	if !ok {
		t.Fatalf("Failed to get pod2 from the queue")
	}

	wantUnschedulable := sets.New("pluginA", "pluginB")
	wantPending := sets.New("pluginC")

	if diff := cmp.Diff(wantUnschedulable, queuedPod1.UnschedulablePlugins); diff != "" {
		t.Fatalf("Unexpected unschedulablePlugins for pod1 (-want, +got):\n%s", diff)
	}
	if diff := cmp.Diff(wantPending, queuedPod1.PendingPlugins); diff != "" {
		t.Fatalf("Unexpected pendingPlugins for pod1 (-want, +got):\n%s", diff)
	}
	if diff := cmp.Diff(wantUnschedulable, queuedPod2.UnschedulablePlugins); diff != "" {
		t.Fatalf("Unexpected unschedulablePlugins for pod2 (-want, +got):\n%s", diff)
	}
	if diff := cmp.Diff(wantPending, queuedPod2.PendingPlugins); diff != "" {
		t.Fatalf("Unexpected pendingPlugins for pod2 (-want, +got):\n%s", diff)
	}

	// Verify mutations to each plugin sets don't propagate to others.
	queuedPod1.UnschedulablePlugins.Insert("pluginPod1")
	queuedPod1.PendingPlugins.Insert("pluginPod1")
	queuedPod2.UnschedulablePlugins.Insert("pluginPod2")
	queuedPod2.PendingPlugins.Insert("pluginPod2")
	fitError.unschedulablePlugins.Insert("pluginFit")
	fitError.pendingPlugins.Insert("pluginFit")

	if diff := cmp.Diff(sets.New("pluginA", "pluginB", "pluginPod1"), queuedPod1.UnschedulablePlugins); diff != "" {
		t.Fatalf("Unexpected unschedulablePlugins for pod1 (-want, +got):\n%s", diff)
	}
	if diff := cmp.Diff(sets.New("pluginC", "pluginPod1"), queuedPod1.PendingPlugins); diff != "" {
		t.Fatalf("Unexpected pendingPlugins for pod1 (-want, +got):\n%s", diff)
	}
	if diff := cmp.Diff(sets.New("pluginA", "pluginB", "pluginPod2"), queuedPod2.UnschedulablePlugins); diff != "" {
		t.Fatalf("Unexpected unschedulablePlugins for pod2 (-want, +got):\n%s", diff)
	}
	if diff := cmp.Diff(sets.New("pluginC", "pluginPod2"), queuedPod2.PendingPlugins); diff != "" {
		t.Fatalf("Unexpected pendingPlugins for pod2 (-want, +got):\n%s", diff)
	}
	if diff := cmp.Diff(sets.New("pluginA", "pluginB", "pluginFit"), fitError.unschedulablePlugins); diff != "" {
		t.Fatalf("Unexpected unschedulablePlugins for fitError (-want, +got):\n%s", diff)
	}
	if diff := cmp.Diff(sets.New("pluginC", "pluginFit"), fitError.pendingPlugins); diff != "" {
		t.Fatalf("Unexpected pendingPlugins for fitError (-want, +got):\n%s", diff)
	}
}

type constSigPluginConfig struct {
	name       string
	signature  []fwk.SignFragment
	status     *fwk.Status
	pluginType string
}

type constantSigPlugin struct {
	config *constSigPluginConfig
}

var _ fwk.FilterPlugin = &constantSigPlugin{}
var _ fwk.PreFilterPlugin = &constantSigPlugin{}
var _ fwk.ScorePlugin = &constantSigPlugin{}
var _ fwk.PreScorePlugin = &constantSigPlugin{}

func (pl *constantSigPlugin) Name() string {
	return pl.config.name
}

func (pl *constantSigPlugin) Filter(_ context.Context, _ fwk.CycleState, _ *v1.Pod, _ fwk.NodeInfo) *fwk.Status {
	return fwk.NewStatus(fwk.Success)
}

func (pl *constantSigPlugin) PreFilter(ctx context.Context, state fwk.CycleState, p *v1.Pod, nodes []fwk.NodeInfo) (*fwk.PreFilterResult, *fwk.Status) {
	return nil, fwk.NewStatus(fwk.Success)
}

func (pl *constantSigPlugin) PreFilterExtensions() fwk.PreFilterExtensions {
	return nil
}

func (pl *constantSigPlugin) PreScore(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodes []fwk.NodeInfo) *fwk.Status {
	return fwk.NewStatus(fwk.Success)
}

func (pl *constantSigPlugin) Score(ctx context.Context, state fwk.CycleState, p *v1.Pod, nodeInfo fwk.NodeInfo) (int64, *fwk.Status) {
	return 1, fwk.NewStatus(fwk.Success)
}

func (pl *constantSigPlugin) ScoreExtensions() fwk.ScoreExtensions {
	return nil
}

func (pl *constantSigPlugin) SignPod(_ context.Context, pod *v1.Pod) ([]fwk.SignFragment, *fwk.Status) {
	return pl.config.signature, pl.config.status
}

func newConstSigFactory(config *constSigPluginConfig) frameworkruntime.PluginFactory {
	return func(_ context.Context, _ runtime.Object, handle fwk.Handle) (fwk.Plugin, error) {
		return &constantSigPlugin{config: config}, nil
	}
}

func TestSignatures(t *testing.T) {
	table := []struct {
		name              string
		plugins           []*constSigPluginConfig
		expectedSignature []byte
	}{
		{
			name:              "no plugins",
			expectedSignature: []byte(`{"v1.Pod.Spec.SchedulerName":"test-scheduler"}`),
		},
		{
			name: "single filter",
			plugins: []*constSigPluginConfig{
				{
					name:       "ConstSig",
					signature:  []fwk.SignFragment{{Key: "test", Value: 16}},
					status:     fwk.NewStatus(fwk.Success),
					pluginType: "filter",
				},
			},
			expectedSignature: []byte(`{"test":16,"v1.Pod.Spec.SchedulerName":"test-scheduler"}`),
		},
		{
			name: "single prefilter",
			plugins: []*constSigPluginConfig{
				{
					name:       "ConstSig",
					signature:  []fwk.SignFragment{{Key: "test", Value: 16}},
					status:     fwk.NewStatus(fwk.Success),
					pluginType: "prefilter",
				},
			},
			expectedSignature: []byte(`{"test":16,"v1.Pod.Spec.SchedulerName":"test-scheduler"}`),
		},
		{
			name: "single score",
			plugins: []*constSigPluginConfig{
				{
					name:       "ConstSig",
					signature:  []fwk.SignFragment{{Key: "test", Value: 16}},
					status:     fwk.NewStatus(fwk.Success),
					pluginType: "score",
				},
			},
			expectedSignature: []byte(`{"test":16,"v1.Pod.Spec.SchedulerName":"test-scheduler"}`),
		},
		{
			name: "single prescore",
			plugins: []*constSigPluginConfig{
				{
					name:       "ConstSig",
					signature:  []fwk.SignFragment{{Key: "test", Value: 16}},
					status:     fwk.NewStatus(fwk.Success),
					pluginType: "prescore",
				},
			},
			expectedSignature: []byte(`{"test":16,"v1.Pod.Spec.SchedulerName":"test-scheduler"}`),
		},
		{
			name: "two plugins",
			plugins: []*constSigPluginConfig{
				{
					name:       "ConstSig",
					signature:  []fwk.SignFragment{{Key: "test", Value: 16}},
					status:     fwk.NewStatus(fwk.Success),
					pluginType: "filter",
				},
				{
					name:       "ConstSig2",
					signature:  []fwk.SignFragment{{Key: "test2", Value: 17}},
					status:     fwk.NewStatus(fwk.Success),
					pluginType: "score",
				},
			},
			expectedSignature: []byte(`{"test":16,"test2":17,"v1.Pod.Spec.SchedulerName":"test-scheduler"}`),
		},
		{
			name: "plugin with multiple fragments",
			plugins: []*constSigPluginConfig{
				{
					name:       "ConstSig",
					signature:  []fwk.SignFragment{{Key: "test", Value: 16}, {Key: "test2", Value: 17}},
					status:     fwk.NewStatus(fwk.Success),
					pluginType: "filter",
				},
			},
			expectedSignature: []byte(`{"test":16,"test2":17,"v1.Pod.Spec.SchedulerName":"test-scheduler"}`),
		},
		{
			name: "overlapping fragments",
			plugins: []*constSigPluginConfig{
				{
					name:       "ConstSig",
					signature:  []fwk.SignFragment{{Key: "test", Value: 16}},
					status:     fwk.NewStatus(fwk.Success),
					pluginType: "filter",
				},
				{
					name:       "ConstSig2",
					signature:  []fwk.SignFragment{{Key: "test", Value: 16}},
					status:     fwk.NewStatus(fwk.Success),
					pluginType: "score",
				},
			},
			expectedSignature: []byte(`{"test":16,"v1.Pod.Spec.SchedulerName":"test-scheduler"}`),
		},
		{
			name: "unsignable plugin",
			plugins: []*constSigPluginConfig{
				{
					name:       "ConstSig",
					status:     fwk.NewStatus(fwk.Unschedulable),
					pluginType: "filter",
				},
			},
			expectedSignature: nil,
		},
		{
			name: "error plugin",
			plugins: []*constSigPluginConfig{
				{
					name:       "ConstSig",
					status:     fwk.NewStatus(fwk.Error),
					pluginType: "filter",
				},
			},
			expectedSignature: nil,
		},
	}
	for _, item := range table {
		t.Run(item.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			snapshot := internalcache.NewSnapshot([]*v1.Pod{}, []*v1.Node{})
			informerFactory := informers.NewSharedInformerFactory(nil, 0)

			plugins := []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			}

			for _, pl := range item.plugins {
				switch pl.pluginType {
				case "filter":
					plugins = append(plugins, tf.RegisterFilterPlugin(pl.name, newConstSigFactory(pl)))
				case "prefilter":
					plugins = append(plugins, tf.RegisterPreFilterPlugin(pl.name, newConstSigFactory(pl)))
				case "score":
					plugins = append(plugins, tf.RegisterScorePlugin(pl.name, newConstSigFactory(pl), 1))
				case "prescore":
					plugins = append(plugins, tf.RegisterPreScorePlugin(pl.name, newConstSigFactory(pl)))
				}
			}

			schedFramework, err := tf.NewFramework(ctx,
				plugins,
				testSchedulerName,
				frameworkruntime.WithSnapshotSharedLister(snapshot),
				frameworkruntime.WithInformerFactory(informerFactory),
			)
			if err != nil {
				t.Fatal(err)
			}
			signature := schedFramework.SignPod(ctx, podWithID("foo", ""))
			if !bytes.Equal(signature, item.expectedSignature) {
				t.Fatal(fmt.Errorf("Test %s got signature %s, expected %s", item.name, signature, item.expectedSignature))
			}
		})
	}
}

// Tests the logic removing pods from inFlightPods after Permit (needed to fix issue https://github.com/kubernetes/kubernetes/issues/129967).
// This needs to be a separate test case, because it mocks the waitOnPermit and runPrebindPlugins functions.
func TestScheduleOneMarksPodAsProcessedBeforePreBind(t *testing.T) {
	testNode := v1.Node{ObjectMeta: metav1.ObjectMeta{Name: "node1", UID: types.UID("node1")}}
	client := clientsetfake.NewClientset(&testNode)
	eventBroadcaster := events.NewBroadcaster(&events.EventSinkImpl{Interface: client.EventsV1()})

	scheduleResultOk := ScheduleResult{SuggestedHost: testNode.Name, EvaluatedNodes: 1, FeasibleNodes: 1}
	emptyScheduleResult := ScheduleResult{}
	bindingOk := &v1.Binding{ObjectMeta: metav1.ObjectMeta{Name: "foo", UID: types.UID("foo")}, Target: v1.ObjectReference{Kind: "Node", Name: testNode.Name}}
	schedulingErr := errors.New("scheduler")
	bindingErr := errors.New("binder")
	preBindErr := errors.New("on PreBind")
	permitErr := errors.New("permit")
	waitOnPermitErr := errors.New("wait on permit")

	testPod := podWithID("foo", "")
	assignedTestPod := podWithID("foo", testNode.Name)

	table := []struct {
		name                                string
		sendPod                             *v1.Pod
		registerPluginFuncs                 []tf.RegisterPluginFunc
		injectSchedulingError               error
		injectBindError                     error
		mockScheduleResult                  ScheduleResult
		mockWaitOnPermitResult              *fwk.Status
		mockRunPreBindPluginsResult         *fwk.Status
		expectErrorPod                      *v1.Pod
		expectAssumedPod                    *v1.Pod
		expectError                         error
		expectBind                          *v1.Binding
		eventReason                         string
		expectPodIsInFlightAtFailureHandler bool
		expectPodIsInFlightAtWaitOnPermit   bool
	}{
		{
			name:               "error on permit",
			sendPod:            testPod,
			mockScheduleResult: scheduleResultOk,
			registerPluginFuncs: []tf.RegisterPluginFunc{
				tf.RegisterPermitPlugin("FakePermit", tf.NewFakePermitPlugin(fwk.AsStatus(permitErr), time.Minute)),
			},
			expectErrorPod:                      assignedTestPod,
			expectAssumedPod:                    assignedTestPod,
			expectError:                         fmt.Errorf(`running Permit plugin "FakePermit": %w`, permitErr),
			eventReason:                         "FailedScheduling",
			expectPodIsInFlightAtFailureHandler: true,
		},
		{
			name:               "pod rejected on permit",
			sendPod:            testPod,
			mockScheduleResult: scheduleResultOk,
			registerPluginFuncs: []tf.RegisterPluginFunc{
				tf.RegisterPermitPlugin("FakePermit", tf.NewFakePermitPlugin(fwk.NewStatus(fwk.Unschedulable, "on permit"), time.Minute)),
			},
			expectErrorPod:                      assignedTestPod,
			expectAssumedPod:                    assignedTestPod,
			expectError:                         makePredicateError("1 on permit"),
			eventReason:                         "FailedScheduling",
			expectPodIsInFlightAtFailureHandler: true,
		},
		{
			name:               "error on wait on permit",
			sendPod:            testPod,
			mockScheduleResult: scheduleResultOk,
			registerPluginFuncs: []tf.RegisterPluginFunc{
				tf.RegisterPermitPlugin("FakePermit", tf.NewFakePermitPlugin(fwk.NewStatus(fwk.Wait), time.Minute)),
			},
			mockWaitOnPermitResult:              fwk.AsStatus(waitOnPermitErr),
			expectErrorPod:                      assignedTestPod,
			expectAssumedPod:                    assignedTestPod,
			expectError:                         waitOnPermitErr,
			eventReason:                         "FailedScheduling",
			expectPodIsInFlightAtFailureHandler: true,
			expectPodIsInFlightAtWaitOnPermit:   true,
		},
		{
			name:               "pod rejected while wait on permit",
			sendPod:            testPod,
			mockScheduleResult: scheduleResultOk,
			registerPluginFuncs: []tf.RegisterPluginFunc{
				tf.RegisterPermitPlugin("FakePermit", tf.NewFakePermitPlugin(fwk.NewStatus(fwk.Wait), time.Minute)),
			},
			mockWaitOnPermitResult:              fwk.NewStatus(fwk.Unschedulable, "wait on permit"),
			expectErrorPod:                      assignedTestPod,
			expectAssumedPod:                    assignedTestPod,
			expectError:                         makePredicateError("1 wait on permit"),
			eventReason:                         "FailedScheduling",
			expectPodIsInFlightAtFailureHandler: true,
			expectPodIsInFlightAtWaitOnPermit:   true,
		},
		{
			name:               "error prebind pod",
			sendPod:            testPod,
			mockScheduleResult: scheduleResultOk,
			registerPluginFuncs: []tf.RegisterPluginFunc{
				tf.RegisterPreBindPlugin("FakePreBind", tf.NewFakePreBindPlugin(nil, fwk.NewStatus(fwk.Unschedulable))),
			},
			mockWaitOnPermitResult:              fwk.NewStatus(fwk.Success),
			mockRunPreBindPluginsResult:         fwk.NewStatus(fwk.Unschedulable, preBindErr.Error()),
			expectErrorPod:                      assignedTestPod,
			expectAssumedPod:                    assignedTestPod,
			expectError:                         preBindErr,
			eventReason:                         "FailedScheduling",
			expectPodIsInFlightAtFailureHandler: false,
			expectPodIsInFlightAtWaitOnPermit:   true,
		},
		{
			name:                                "bind assumed pod scheduled",
			sendPod:                             testPod,
			mockScheduleResult:                  scheduleResultOk,
			expectBind:                          bindingOk,
			expectAssumedPod:                    assignedTestPod,
			mockWaitOnPermitResult:              fwk.NewStatus(fwk.Success),
			mockRunPreBindPluginsResult:         fwk.NewStatus(fwk.Success),
			eventReason:                         "Scheduled",
			expectPodIsInFlightAtFailureHandler: false,
			expectPodIsInFlightAtWaitOnPermit:   true,
		},
		{
			name:                                "error pod failed scheduling",
			sendPod:                             testPod,
			mockScheduleResult:                  scheduleResultOk,
			injectSchedulingError:               schedulingErr,
			expectError:                         schedulingErr,
			expectErrorPod:                      testPod,
			eventReason:                         "FailedScheduling",
			expectPodIsInFlightAtFailureHandler: true,
		},
		{
			name:                                "error bind forget pod failed scheduling",
			sendPod:                             testPod,
			mockScheduleResult:                  scheduleResultOk,
			mockWaitOnPermitResult:              fwk.NewStatus(fwk.Success),
			mockRunPreBindPluginsResult:         fwk.NewStatus(fwk.Success),
			expectBind:                          bindingOk,
			expectAssumedPod:                    assignedTestPod,
			injectBindError:                     bindingErr,
			expectError:                         fmt.Errorf("running Bind plugin %q: %w", "DefaultBinder", bindingErr),
			expectErrorPod:                      assignedTestPod,
			eventReason:                         "FailedScheduling",
			expectPodIsInFlightAtFailureHandler: false,
			expectPodIsInFlightAtWaitOnPermit:   true,
		},
		{
			name:                                "deleting pod",
			sendPod:                             deletingPod("foo"),
			mockScheduleResult:                  emptyScheduleResult,
			eventReason:                         "FailedScheduling",
			expectPodIsInFlightAtFailureHandler: false,
			expectPodIsInFlightAtWaitOnPermit:   false,
		},
	}

	for _, asyncAPICallsEnabled := range []bool{true, false} {
		for _, item := range table {
			t.Run(fmt.Sprintf("%s (Async API calls enabled: %v)", item.name, asyncAPICallsEnabled), func(t *testing.T) {
				logger, ctx := ktesting.NewTestContext(t)
				var gotError error
				var gotPod *v1.Pod
				var gotAssumedPod *v1.Pod
				var gotBinding *v1.Binding
				var gotCallsToFailureHandler int
				var gotPodIsInFlightAtFailureHandler bool
				var gotPodIsInFlightAtWaitOnPermit bool
				var gotPodIsInFlightAtRunPreBindPlugins bool

				client := clientsetfake.NewClientset(item.sendPod)
				client.PrependReactor("create", "pods", func(action clienttesting.Action) (bool, runtime.Object, error) {
					if action.GetSubresource() != "binding" {
						return false, nil, nil
					}
					gotBinding = action.(clienttesting.CreateAction).GetObject().(*v1.Binding)
					return true, gotBinding, item.injectBindError
				})

				var apiDispatcher *apidispatcher.APIDispatcher
				if asyncAPICallsEnabled {
					apiDispatcher = apidispatcher.New(client, 16, apicalls.Relevances)
					apiDispatcher.Run(logger)
					defer apiDispatcher.Close()
				}

				internalCache := internalcache.New(ctx, apiDispatcher, false, false)
				cache := &fakecache.Cache{
					Cache: internalCache,
					ForgetFunc: func(pod *v1.Pod) {
					},
					AssumeFunc: func(pod *v1.Pod) {
						gotAssumedPod = pod
					},
					IsAssumedPodFunc: func(pod *v1.Pod) bool {
						if pod == nil || gotAssumedPod == nil {
							return false
						}
						return pod.UID == gotAssumedPod.UID
					},
				}

				informerFactory := informers.NewSharedInformerFactory(client, 0)
				ar := metrics.NewMetricsAsyncRecorder(10, 1*time.Second, ctx.Done())
				queue := internalqueue.NewSchedulingQueue(nil, informerFactory, internalqueue.WithMetricsRecorder(ar), internalqueue.WithAPIDispatcher(apiDispatcher))

				schedFramework, err := NewFakeFramework(
					ctx,
					queue,
					append(item.registerPluginFuncs,
						tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
						tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
					),
					testSchedulerName,
					frameworkruntime.WithClientSet(client),
					frameworkruntime.WithAPIDispatcher(apiDispatcher),
					frameworkruntime.WithEventRecorder(eventBroadcaster.NewRecorder(scheme.Scheme, testSchedulerName)),
					frameworkruntime.WithWaitingPods(frameworkruntime.NewWaitingPodsMap()),
					frameworkruntime.WithPodsInPreBind(frameworkruntime.NewPodsInPreBindMap()),
				)
				if err != nil {
					t.Fatal(err)
				}
				if asyncAPICallsEnabled {
					schedFramework.SetAPICacher(apicache.New(queue, cache))
				}

				schedFramework.waitOnPermitFn = func(_ context.Context, pod *v1.Pod) *fwk.Status {
					gotPodIsInFlightAtWaitOnPermit = podListContainsPod(schedFramework.queue.InFlightPods(), pod)
					return item.mockWaitOnPermitResult
				}
				schedFramework.runPreBindPluginsFn = func(_ context.Context, _ fwk.CycleState, pod *v1.Pod, _ string) *fwk.Status {
					gotPodIsInFlightAtRunPreBindPlugins = podListContainsPod(schedFramework.queue.InFlightPods(), pod)
					return item.mockRunPreBindPluginsResult
				}

				sched := &Scheduler{
					Cache:            cache,
					client:           client,
					NextEntity:       queue.Pop,
					SchedulingQueue:  queue,
					Profiles:         profile.Map{testSchedulerName: schedFramework},
					APIDispatcher:    apiDispatcher,
					nodeInfoSnapshot: internalcache.NewEmptySnapshot(),
				}
				initTestAlgorithm(t, sched)
				queue.Add(ctx, item.sendPod)

				sched.SchedulePod = func(ctx context.Context, fwk framework.Framework, state fwk.CycleState, podInfo *framework.QueuedPodInfo) (ScheduleResult, error) {
					return item.mockScheduleResult, item.injectSchedulingError
				}
				sched.FailureHandler = func(ctx context.Context, fwk framework.Framework, p *framework.QueuedPodInfo, status *fwk.Status, _ *fwk.NominatingInfo, _ time.Time) {
					gotCallsToFailureHandler++
					gotPodIsInFlightAtFailureHandler = podListContainsPod(queue.InFlightPods(), p.Pod)

					gotPod = p.Pod
					gotError = status.AsError()

					msg := truncateMessage(gotError.Error())
					fwk.EventRecorder().WithLogger(klog.FromContext(ctx)).Eventf(p.Pod, nil, v1.EventTypeWarning, "FailedScheduling", "Scheduling", msg)

					queue.Done(p.Pod.UID)
				}
				called := make(chan struct{})
				stopFunc, err := eventBroadcaster.StartEventWatcher(func(obj runtime.Object) {
					e, _ := obj.(*eventsv1.Event)
					if e.Reason != item.eventReason {
						t.Errorf("got event %v, want %v", e.Reason, item.eventReason)
					}
					close(called)
				})
				if err != nil {
					t.Fatal(err)
				}
				sched.nodeInfoSnapshot = internalcache.NewEmptySnapshot()
				sched.ScheduleOne(ctx)
				<-called

				if diff := cmp.Diff(item.expectAssumedPod, gotAssumedPod); diff != "" {
					t.Errorf("Unexpected assumed pod (-want,+got):\n%s", diff)
				}
				if diff := cmp.Diff(item.expectErrorPod, gotPod); diff != "" {
					t.Errorf("Unexpected error pod (-want,+got):\n%s", diff)
				}
				if item.expectError == nil || gotError == nil {
					if !errors.Is(gotError, item.expectError) {
						t.Errorf("Unexpected error. Wanted %v, got %v", item.expectError, gotError)
					}
				} else if item.expectError.Error() != gotError.Error() {
					t.Errorf("Unexpected error. Wanted %v, got %v", item.expectError.Error(), gotError.Error())
				}
				if diff := cmp.Diff(item.expectBind, gotBinding); diff != "" {
					t.Errorf("Unexpected binding (-want,+got):\n%s", diff)
				}
				if item.expectError != nil && gotCallsToFailureHandler != 1 {
					t.Errorf("expected 1 call to FailureHandlerFn, got %v", gotCallsToFailureHandler)
				}
				if item.expectError == nil && gotCallsToFailureHandler != 0 {
					t.Errorf("expected 0 calls to FailureHandlerFn, got %v", gotCallsToFailureHandler)
				}
				if item.expectPodIsInFlightAtFailureHandler != gotPodIsInFlightAtFailureHandler {
					t.Errorf("unexpected pod being in flight in FailureHandlerFn, expected %v but got %v.",
						item.expectPodIsInFlightAtFailureHandler, gotPodIsInFlightAtFailureHandler)
				}
				if item.expectPodIsInFlightAtWaitOnPermit != gotPodIsInFlightAtWaitOnPermit {
					t.Errorf("unexpected pod being in flight at start of WaitOnPermit, expected %v but got %v",
						item.expectPodIsInFlightAtWaitOnPermit, gotPodIsInFlightAtWaitOnPermit)
				}
				if gotPodIsInFlightAtRunPreBindPlugins {
					t.Errorf("unexpected pod being in flight at start of RunPreBindPlugins")
				}
				// We have to use wait here
				// because the Pod goes to the binding cycle in some test cases and the inflight pods might not be empty immediately at this point in such case.
				if err := wait.PollUntilContextTimeout(ctx, time.Millisecond*200, wait.ForeverTestTimeout, false, func(ctx context.Context) (bool, error) {
					return len(queue.InFlightPods()) == 0, nil
				}); err != nil {
					t.Errorf("in-flight pods should be always empty after SchedulingOne. It has %v Pods", len(queue.InFlightPods()))
				}
				stopFunc()
			})
		}
	}
}

// Fake Framework allows mocking calls to WaitOnPermit, RunPreBindPlugins and RunPostBindPlugins, to allow for
// simpler and more efficient testing of Scheduler's logic within the bindingCycle.
type FakeFramework struct {
	framework.Framework
	queue               internalqueue.SchedulingQueue
	waitOnPermitFn      func(context.Context, *v1.Pod) *fwk.Status
	runPreBindPluginsFn func(context.Context, fwk.CycleState, *v1.Pod, string) *fwk.Status
}

func NewFakeFramework(ctx context.Context, schedQueue internalqueue.SchedulingQueue, fns []tf.RegisterPluginFunc,
	profileName string, opts ...frameworkruntime.Option) (*FakeFramework, error) {
	fwk, err := tf.NewFramework(ctx, fns, profileName, opts...)
	if fwk != nil {
		fwk.SetPodNominator(schedQueue)
	}
	return &FakeFramework{
			Framework: fwk,
			queue:     schedQueue},
		err
}

func (ff *FakeFramework) WaitOnPermit(ctx context.Context, pod *v1.Pod) *fwk.Status {
	return ff.waitOnPermitFn(ctx, pod)
}

func (ff *FakeFramework) RunPreBindPlugins(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeName string) *fwk.Status {
	return ff.runPreBindPluginsFn(ctx, state, pod, nodeName)
}

func podListContainsPod(list []*v1.Pod, pod *v1.Pod) bool {
	for _, p := range list {
		if p.UID == pod.UID {
			return true
		}
	}
	return false
}

func TestSchedulerNoPhantomPodAfterDelete(t *testing.T) {
	for _, asyncAPICallsEnabled := range []bool{true, false} {
		t.Run(fmt.Sprintf("Async API calls enabled: %v", asyncAPICallsEnabled), func(t *testing.T) {
			logger, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			queuedPodStore := clientcache.NewFIFO(clientcache.MetaNamespaceKeyFunc)
			client := clientsetfake.NewClientset()
			bindingChan := interruptOnBind(client)

			var apiDispatcher *apidispatcher.APIDispatcher
			if asyncAPICallsEnabled {
				apiDispatcher = apidispatcher.New(client, 16, apicalls.Relevances)
				apiDispatcher.Run(logger)
				defer apiDispatcher.Close()
			}

			scache := internalcache.New(ctx, apiDispatcher, false, false)
			firstPod := podWithPort("pod.Name", "", 8080)
			node := v1.Node{ObjectMeta: metav1.ObjectMeta{Name: "node1", UID: types.UID("node1")}}
			scache.AddNode(logger, &node)
			fns := []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
				tf.RegisterPluginAsExtensions(nodeports.Name, frameworkruntime.FactoryAdapter(feature.Features{}, nodeports.New), "Filter", "PreFilter"),
			}
			scheduler, errChan := setupTestSchedulerWithOnePodOnNode(ctx, t, client, queuedPodStore, scache, apiDispatcher, firstPod, &node, bindingChan, fns...)

			// We use conflicted pod ports to incur fit predicate failure.
			secondPod := podWithPort("bar", "", 8080)
			if err := queuedPodStore.Add(secondPod); err != nil {
				t.Fatal(err)
			}
			// queuedPodStore: [bar:8080]
			// cache: [(assumed)foo:8080]

			scheduler.ScheduleOne(ctx)
			select {
			case err := <-errChan:
				expectErr := &framework.FitError{
					Pod:         secondPod,
					NumAllNodes: 1,
					Diagnosis: framework.Diagnosis{
						NodeToStatus: framework.NewNodeToStatus(map[string]*fwk.Status{
							node.Name: fwk.NewStatus(fwk.Unschedulable, nodeports.ErrReason).WithPlugin(nodeports.Name),
						}, fwk.NewStatus(fwk.UnschedulableAndUnresolvable)),
						UnschedulablePlugins: sets.New(nodeports.Name),
					},
				}
				if err == nil {
					t.Errorf("expected error %v, got nil", expectErr)
				} else if diff := cmp.Diff(expectErr, err, schedulerCmpOpts...); diff != "" {
					t.Errorf("unexpected error (-want,+got):\n%s", diff)
				}
			case <-time.After(wait.ForeverTestTimeout):
				t.Fatalf("timeout in fitting after %v", wait.ForeverTestTimeout)
			}

			// We mimic the workflow of cache behavior when a pod is removed by user.
			// Note: if the schedulernodeinfo timeout would be super short, the first pod would expire
			// and would be removed itself (without any explicit actions on schedulernodeinfo). Even in that case,
			// explicitly AddPod will as well correct the behavior.
			firstPod.Spec.NodeName = node.Name
			if err := scache.AddPod(logger, firstPod); err != nil {
				t.Fatalf("err: %v", err)
			}
			if err := scache.RemovePod(logger, firstPod); err != nil {
				t.Fatalf("err: %v", err)
			}

			if err := queuedPodStore.Add(secondPod); err != nil {
				t.Fatal(err)
			}
			scheduler.ScheduleOne(ctx)
			select {
			case b := <-bindingChan:
				expectBinding := &v1.Binding{
					ObjectMeta: metav1.ObjectMeta{Name: "bar", UID: types.UID("bar")},
					Target:     v1.ObjectReference{Kind: "Node", Name: node.Name},
				}
				if diff := cmp.Diff(expectBinding, b); diff != "" {
					t.Errorf("unexpected binding (-want,+got):\n%s", diff)
				}
			case <-time.After(wait.ForeverTestTimeout):
				t.Fatalf("timeout in binding after %v", wait.ForeverTestTimeout)
			}
		})
	}
}

func TestSchedulerFailedSchedulingReasons(t *testing.T) {
	for _, asyncAPICallsEnabled := range []bool{true, false} {
		t.Run(fmt.Sprintf("Async API calls enabled: %v", asyncAPICallsEnabled), func(t *testing.T) {
			logger, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			queuedPodStore := clientcache.NewFIFO(clientcache.MetaNamespaceKeyFunc)
			client := clientsetfake.NewClientset()

			var apiDispatcher *apidispatcher.APIDispatcher
			if asyncAPICallsEnabled {
				apiDispatcher = apidispatcher.New(client, 16, apicalls.Relevances)
				apiDispatcher.Run(logger)
				defer apiDispatcher.Close()
			}

			scache := internalcache.New(ctx, apiDispatcher, false, false)

			// Design the baseline for the pods, and we will make nodes that don't fit it later.
			var cpu = int64(4)
			var mem = int64(500)
			podWithTooBigResourceRequests := podWithResources("bar", "", v1.ResourceList{
				v1.ResourceCPU:    *(resource.NewQuantity(cpu, resource.DecimalSI)),
				v1.ResourceMemory: *(resource.NewQuantity(mem, resource.DecimalSI)),
			}, v1.ResourceList{
				v1.ResourceCPU:    *(resource.NewQuantity(cpu, resource.DecimalSI)),
				v1.ResourceMemory: *(resource.NewQuantity(mem, resource.DecimalSI)),
			})

			// create several nodes which cannot schedule the above pod
			var nodes []*v1.Node
			var objects []runtime.Object
			for i := 0; i < 100; i++ {
				uid := fmt.Sprintf("node%v", i)
				node := v1.Node{
					ObjectMeta: metav1.ObjectMeta{Name: uid, UID: types.UID(uid)},
					Status: v1.NodeStatus{
						Capacity: v1.ResourceList{
							v1.ResourceCPU:    *(resource.NewQuantity(cpu/2, resource.DecimalSI)),
							v1.ResourceMemory: *(resource.NewQuantity(mem/5, resource.DecimalSI)),
							v1.ResourcePods:   *(resource.NewQuantity(10, resource.DecimalSI)),
						},
						Allocatable: v1.ResourceList{
							v1.ResourceCPU:    *(resource.NewQuantity(cpu/2, resource.DecimalSI)),
							v1.ResourceMemory: *(resource.NewQuantity(mem/5, resource.DecimalSI)),
							v1.ResourcePods:   *(resource.NewQuantity(10, resource.DecimalSI)),
						}},
				}
				scache.AddNode(logger, &node)
				nodes = append(nodes, &node)
				objects = append(objects, &node)
			}

			// Create expected failure reasons for all the nodes. Hopefully they will get rolled up into a non-spammy summary.
			failedNodeStatues := framework.NewDefaultNodeToStatus()
			for _, node := range nodes {
				failedNodeStatues.Set(node.Name, fwk.NewStatus(
					fwk.UnschedulableAndUnresolvable,
					fmt.Sprintf("Insufficient %v", v1.ResourceCPU),
					fmt.Sprintf("Insufficient %v", v1.ResourceMemory),
				).WithPlugin(noderesources.Name))
			}
			fns := []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
				tf.RegisterPluginAsExtensions(noderesources.Name, frameworkruntime.FactoryAdapter(feature.Features{}, noderesources.NewFit), "Filter", "PreFilter"),
			}

			informerFactory := informers.NewSharedInformerFactory(clientsetfake.NewClientset(objects...), 0)
			scheduler, errChan := setupTestScheduler(ctx, t, client, queuedPodStore, scache, apiDispatcher, informerFactory, nil, fns...)

			if err := queuedPodStore.Add(podWithTooBigResourceRequests); err != nil {
				t.Fatal(err)
			}
			scheduler.ScheduleOne(ctx)
			select {
			case err := <-errChan:
				expectErr := &framework.FitError{
					Pod:         podWithTooBigResourceRequests,
					NumAllNodes: len(nodes),
					Diagnosis: framework.Diagnosis{
						NodeToStatus:         failedNodeStatues,
						UnschedulablePlugins: sets.New(noderesources.Name),
					},
				}
				if len(fmt.Sprint(expectErr)) > 150 {
					t.Errorf("message is too spammy ! %v ", len(fmt.Sprint(expectErr)))
				}
				if diff := cmp.Diff(expectErr, err, schedulerCmpOpts...); diff != "" {
					t.Errorf("Unexpected error (-want,+got):\n%s", diff)
				}
			case <-time.After(wait.ForeverTestTimeout):
				t.Fatalf("timeout after %v", wait.ForeverTestTimeout)
			}
		})
	}
}

func TestSchedulerWithVolumeBinding(t *testing.T) {
	findErr := fmt.Errorf("find err")
	assumeErr := fmt.Errorf("assume err")
	bindErr := fmt.Errorf("bind err")

	// This can be small because we wait for pod to finish scheduling first
	chanTimeout := 2 * time.Second

	table := []struct {
		name               string
		expectError        error
		expectPodBind      *v1.Binding
		expectAssumeCalled bool
		expectBindCalled   bool
		eventReason        string
		volumeBinderConfig *volumebinding.FakeVolumeBinderConfig
	}{
		{
			name: "all bound",
			volumeBinderConfig: &volumebinding.FakeVolumeBinderConfig{
				AllBound: true,
			},
			expectAssumeCalled: true,
			expectPodBind:      &v1.Binding{ObjectMeta: metav1.ObjectMeta{Name: "foo", Namespace: "foo-ns", UID: types.UID("foo")}, Target: v1.ObjectReference{Kind: "Node", Name: "node1"}},
			eventReason:        "Scheduled",
		},
		{
			name: "bound/invalid pv affinity",
			volumeBinderConfig: &volumebinding.FakeVolumeBinderConfig{
				AllBound:    true,
				FindReasons: volumebinding.ConflictReasons{volumebinding.ErrReasonNodeConflict},
			},
			eventReason: "FailedScheduling",
			expectError: makePredicateError("1 node(s) didn't match PersistentVolume's node affinity"),
		},
		{
			name: "unbound/no matches",
			volumeBinderConfig: &volumebinding.FakeVolumeBinderConfig{
				FindReasons: volumebinding.ConflictReasons{volumebinding.ErrReasonBindConflict},
			},
			eventReason: "FailedScheduling",
			expectError: makePredicateError("1 node(s) didn't find available persistent volumes to bind"),
		},
		{
			name: "bound and unbound unsatisfied",
			volumeBinderConfig: &volumebinding.FakeVolumeBinderConfig{
				FindReasons: volumebinding.ConflictReasons{volumebinding.ErrReasonBindConflict, volumebinding.ErrReasonNodeConflict},
			},
			eventReason: "FailedScheduling",
			expectError: makePredicateError("1 node(s) didn't find available persistent volumes to bind, 1 node(s) didn't match PersistentVolume's node affinity"),
		},
		{
			name:               "unbound/found matches/bind succeeds",
			volumeBinderConfig: &volumebinding.FakeVolumeBinderConfig{},
			expectAssumeCalled: true,
			expectBindCalled:   true,
			expectPodBind:      &v1.Binding{ObjectMeta: metav1.ObjectMeta{Name: "foo", Namespace: "foo-ns", UID: types.UID("foo")}, Target: v1.ObjectReference{Kind: "Node", Name: "node1"}},
			eventReason:        "Scheduled",
		},
		{
			name: "predicate error",
			volumeBinderConfig: &volumebinding.FakeVolumeBinderConfig{
				FindErr: findErr,
			},
			eventReason: "FailedScheduling",
			expectError: fmt.Errorf("running %q filter plugin: %v", volumebinding.Name, findErr),
		},
		{
			name: "assume error",
			volumeBinderConfig: &volumebinding.FakeVolumeBinderConfig{
				AssumeErr: assumeErr,
			},
			expectAssumeCalled: true,
			eventReason:        "FailedScheduling",
			expectError:        fmt.Errorf("running Reserve plugin %q: %w", volumebinding.Name, assumeErr),
		},
		{
			name: "bind error",
			volumeBinderConfig: &volumebinding.FakeVolumeBinderConfig{
				BindErr: bindErr,
			},
			expectAssumeCalled: true,
			expectBindCalled:   true,
			eventReason:        "FailedScheduling",
			expectError:        fmt.Errorf("running PreBind plugin %q: %w", volumebinding.Name, bindErr),
		},
	}

	for _, asyncAPICallsEnabled := range []bool{true, false} {
		for _, item := range table {
			t.Run(fmt.Sprintf("%s (Async API calls enabled: %v)", item.name, asyncAPICallsEnabled), func(t *testing.T) {
				_, ctx := ktesting.NewTestContext(t)
				ctx, cancel := context.WithCancel(ctx)
				defer cancel()
				fakeVolumeBinder := volumebinding.NewFakeVolumeBinder(item.volumeBinderConfig)
				client := clientsetfake.NewClientset()
				eventBroadcaster := events.NewBroadcaster(&events.EventSinkImpl{Interface: client.EventsV1()})
				s, bindingChan, errChan := setupTestSchedulerWithVolumeBinding(ctx, t, client, fakeVolumeBinder, eventBroadcaster, asyncAPICallsEnabled)
				eventChan := make(chan struct{})
				stopFunc, err := eventBroadcaster.StartEventWatcher(func(obj runtime.Object) {
					e, _ := obj.(*eventsv1.Event)
					if e, a := item.eventReason, e.Reason; e != a {
						t.Errorf("expected %v, got %v", e, a)
					}
					close(eventChan)
				})
				if err != nil {
					t.Fatal(err)
				}
				s.ScheduleOne(ctx)
				// Wait for pod to succeed or fail scheduling
				select {
				case <-eventChan:
				case <-time.After(wait.ForeverTestTimeout):
					t.Fatalf("scheduling timeout after %v", wait.ForeverTestTimeout)
				}
				stopFunc()
				// Wait for scheduling to return an error or succeed binding.
				var (
					gotErr  error
					gotBind *v1.Binding
				)
				select {
				case gotErr = <-errChan:
				case gotBind = <-bindingChan:
				case <-time.After(chanTimeout):
					t.Fatalf("did not receive pod binding or error after %v", chanTimeout)
				}
				if item.expectError != nil {
					if gotErr == nil || item.expectError.Error() != gotErr.Error() {
						t.Errorf("err \nWANT=%+v,\nGOT=%+v", item.expectError, gotErr)
					}
				} else if gotErr != nil {
					t.Errorf("err \nWANT=%+v,\nGOT=%+v", item.expectError, gotErr)
				}
				if !cmp.Equal(item.expectPodBind, gotBind) {
					t.Errorf("err \nWANT=%+v,\nGOT=%+v", item.expectPodBind, gotBind)
				}

				if item.expectAssumeCalled != fakeVolumeBinder.AssumeCalled {
					t.Errorf("expectedAssumeCall %v", item.expectAssumeCalled)
				}

				if item.expectBindCalled != fakeVolumeBinder.BindCalled {
					t.Errorf("expectedBindCall %v", item.expectBindCalled)
				}
			})
		}
	}
}

func TestSchedulerBinding(t *testing.T) {
	table := []struct {
		podName                        string
		pod                            *v1.Pod
		enableDeferredResizePreemption bool
		extenders                      []fwk.Extender
		wantBinderID                   int
		name                           string
	}{
		{
			name:    "the extender is not a binder",
			podName: "pod0",
			extenders: []fwk.Extender{
				&fakeExtender{isBinder: false, interestedPodName: "pod0"},
			},
			wantBinderID: -1, // default binding.
		},
		{
			name:    "one of the extenders is a binder and interested in pod",
			podName: "pod0",
			extenders: []fwk.Extender{
				&fakeExtender{isBinder: false, interestedPodName: "pod0"},
				&fakeExtender{isBinder: true, interestedPodName: "pod0"},
			},
			wantBinderID: 1,
		},
		{
			name:    "one of the extenders is a binder, but not interested in pod",
			podName: "pod1",
			extenders: []fwk.Extender{
				&fakeExtender{isBinder: false, interestedPodName: "pod1"},
				&fakeExtender{isBinder: true, interestedPodName: "pod0"},
			},
			wantBinderID: -1, // default binding.
		},
		{
			name:    "ignore when extender bind failed",
			podName: "pod1",
			extenders: []fwk.Extender{
				&fakeExtender{isBinder: true, errBind: true, interestedPodName: "pod1", ignorable: true},
			},
			wantBinderID: -1, // default binding.
		},
		{
			name:                           "extender binder is skipped for deferred resize pod",
			pod:                            st.MakePod().Name("pod0").UID("pod0").Node("node").Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj(),
			enableDeferredResizePreemption: true,
			extenders: []fwk.Extender{
				&fakeExtender{isBinder: true, interestedPodName: "pod0"},
			},
			wantBinderID: -2, // bound via DeferredPodScheduling.Bind (status patch), skipping both extenders and DefaultBinder.
		},
	}

	for _, asyncAPICallsEnabled := range []bool{true, false} {
		for _, test := range table {
			t.Run(fmt.Sprintf("%s (Async API calls enabled: %v)", test.name, asyncAPICallsEnabled), func(t *testing.T) {
				featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodVerticalScalingSchedulerPreemption, test.enableDeferredResizePreemption)
				pod := test.pod
				if pod == nil {
					pod = st.MakePod().Name(test.podName).Obj()
				} else {
					pod = pod.DeepCopy()
				}
				defaultBound := false
				state := framework.NewCycleState()
				client := clientsetfake.NewClientset(pod)
				client.PrependReactor("create", "pods", func(action clienttesting.Action) (bool, runtime.Object, error) {
					if action.GetSubresource() == "binding" {
						defaultBound = true
					}
					return false, nil, nil
				})
				informerFactory := informers.NewSharedInformerFactory(client, 0)
				if err := informerFactory.Core().V1().Pods().Informer().GetIndexer().Add(pod); err != nil {
					t.Fatal(err)
				}
				logger, ctx := ktesting.NewTestContext(t)
				ctx, cancel := context.WithCancel(ctx)
				defer cancel()

				var apiDispatcher *apidispatcher.APIDispatcher
				if asyncAPICallsEnabled {
					apiDispatcher = apidispatcher.New(client, 16, apicalls.Relevances)
					apiDispatcher.Run(logger)
					defer apiDispatcher.Close()
				}

				fts := feature.Features{
					EnableInPlacePodVerticalScalingSchedulerPreemption: test.enableDeferredResizePreemption,
				}
				fwk, err := tf.NewFramework(ctx,
					[]tf.RegisterPluginFunc{
						tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
						tf.RegisterBindPlugin(deferredpodscheduling.Name, frameworkruntime.FactoryAdapter(fts, deferredpodscheduling.New)),
						tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
					}, "", frameworkruntime.WithClientSet(client), frameworkruntime.WithInformerFactory(informerFactory), frameworkruntime.WithAPIDispatcher(apiDispatcher), frameworkruntime.WithEventRecorder(&events.FakeRecorder{}), frameworkruntime.WithExtenders(test.extenders))
				if err != nil {
					t.Fatal(err)
				}
				cache := internalcache.New(ctx, apiDispatcher, false, false)
				if asyncAPICallsEnabled {
					ar := metrics.NewMetricsAsyncRecorder(10, 1*time.Second, ctx.Done())
					queue := internalqueue.NewSchedulingQueue(nil, informerFactory, internalqueue.WithMetricsRecorder(ar), internalqueue.WithAPIDispatcher(apiDispatcher))
					fwk.SetAPICacher(apicache.New(queue, cache))
				}

				sched := &Scheduler{
					Cache:            cache,
					nodeInfoSnapshot: nil,
					APIDispatcher:    apiDispatcher,
					inPlacePodVerticalScalingSchedulerPreemptionEnabled: test.enableDeferredResizePreemption,
				}
				status := sched.bind(ctx, fwk, pod, "node", state)
				if !status.IsSuccess() {
					t.Error(status.AsError())
				}

				// Checking default binding.
				if wantBound := test.wantBinderID == -1; defaultBound != wantBound {
					t.Errorf("got bound with default binding: %v, want %v", defaultBound, wantBound)
				}

				// Checking extenders binding.
				for i, ext := range test.extenders {
					wantBound := i == test.wantBinderID
					if gotBound := ext.(*fakeExtender).gotBind; gotBound != wantBound {
						t.Errorf("got bound with extender #%d: %v, want %v", i, gotBound, wantBound)
					}
				}

			})
		}
	}
}

func TestUpdatePodStatus(t *testing.T) {
	tests := []struct {
		name                     string
		currentPodConditions     []v1.PodCondition
		newPodCondition          *v1.PodCondition
		currentNominatedNodeName string
		newNominatingInfo        *fwk.NominatingInfo
		patchErr                 error
		expectPatchRequest       bool
		expectedPatchDataPattern string
	}{
		{
			name:                 "Should make patch request to add pod condition when there are none currently",
			currentPodConditions: []v1.PodCondition{},
			newPodCondition: &v1.PodCondition{
				Type:               "newType",
				Status:             "newStatus",
				LastProbeTime:      metav1.NewTime(time.Date(2020, 5, 13, 1, 1, 1, 1, time.UTC)),
				LastTransitionTime: metav1.NewTime(time.Date(2020, 5, 12, 1, 1, 1, 1, time.UTC)),
				Reason:             "newReason",
				Message:            "newMessage",
			},
			expectPatchRequest:       true,
			expectedPatchDataPattern: `{"metadata":{"uid":"foo-uid"},"status":{"conditions":\[{"lastProbeTime":"2020-05-13T01:01:01Z","lastTransitionTime":".*","message":"newMessage","reason":"newReason","status":"newStatus","type":"newType"}]}}`,
		},
		{
			name: "Should make patch request to add a new pod condition when there is already one with another type",
			currentPodConditions: []v1.PodCondition{
				{
					Type:               "someOtherType",
					Status:             "someOtherTypeStatus",
					LastProbeTime:      metav1.NewTime(time.Date(2020, 5, 11, 0, 0, 0, 0, time.UTC)),
					LastTransitionTime: metav1.NewTime(time.Date(2020, 5, 10, 0, 0, 0, 0, time.UTC)),
					Reason:             "someOtherTypeReason",
					Message:            "someOtherTypeMessage",
				},
			},
			newPodCondition: &v1.PodCondition{
				Type:               "newType",
				Status:             "newStatus",
				LastProbeTime:      metav1.NewTime(time.Date(2020, 5, 13, 1, 1, 1, 1, time.UTC)),
				LastTransitionTime: metav1.NewTime(time.Date(2020, 5, 12, 1, 1, 1, 1, time.UTC)),
				Reason:             "newReason",
				Message:            "newMessage",
			},
			expectPatchRequest:       true,
			expectedPatchDataPattern: `{"metadata":{"uid":"foo-uid"},"status":{"\$setElementOrder/conditions":\[{"type":"someOtherType"},{"type":"newType"}],"conditions":\[{"lastProbeTime":"2020-05-13T01:01:01Z","lastTransitionTime":".*","message":"newMessage","reason":"newReason","status":"newStatus","type":"newType"}]}}`,
		},
		{
			name: "Should make patch request to update an existing pod condition",
			currentPodConditions: []v1.PodCondition{
				{
					Type:               "currentType",
					Status:             "currentStatus",
					LastProbeTime:      metav1.NewTime(time.Date(2020, 5, 13, 0, 0, 0, 0, time.UTC)),
					LastTransitionTime: metav1.NewTime(time.Date(2020, 5, 12, 0, 0, 0, 0, time.UTC)),
					Reason:             "currentReason",
					Message:            "currentMessage",
				},
			},
			newPodCondition: &v1.PodCondition{
				Type:               "currentType",
				Status:             "newStatus",
				LastProbeTime:      metav1.NewTime(time.Date(2020, 5, 13, 1, 1, 1, 1, time.UTC)),
				LastTransitionTime: metav1.NewTime(time.Date(2020, 5, 12, 1, 1, 1, 1, time.UTC)),
				Reason:             "newReason",
				Message:            "newMessage",
			},
			expectPatchRequest:       true,
			expectedPatchDataPattern: `{"metadata":{"uid":"foo-uid"},"status":{"\$setElementOrder/conditions":\[{"type":"currentType"}],"conditions":\[{"lastProbeTime":"2020-05-13T01:01:01Z","lastTransitionTime":".*","message":"newMessage","reason":"newReason","status":"newStatus","type":"currentType"}]}}`,
		},
		{
			name: "Should make patch request to update an existing pod condition, but the transition time should remain unchanged because the status is the same",
			currentPodConditions: []v1.PodCondition{
				{
					Type:               "currentType",
					Status:             "currentStatus",
					LastProbeTime:      metav1.NewTime(time.Date(2020, 5, 13, 0, 0, 0, 0, time.UTC)),
					LastTransitionTime: metav1.NewTime(time.Date(2020, 5, 12, 0, 0, 0, 0, time.UTC)),
					Reason:             "currentReason",
					Message:            "currentMessage",
				},
			},
			newPodCondition: &v1.PodCondition{
				Type:               "currentType",
				Status:             "currentStatus",
				LastProbeTime:      metav1.NewTime(time.Date(2020, 5, 13, 1, 1, 1, 1, time.UTC)),
				LastTransitionTime: metav1.NewTime(time.Date(2020, 5, 12, 0, 0, 0, 0, time.UTC)),
				Reason:             "newReason",
				Message:            "newMessage",
			},
			expectPatchRequest:       true,
			expectedPatchDataPattern: `{"metadata":{"uid":"foo-uid"},"status":{"\$setElementOrder/conditions":\[{"type":"currentType"}],"conditions":\[{"lastProbeTime":"2020-05-13T01:01:01Z","message":"newMessage","reason":"newReason","type":"currentType"}]}}`,
		},
		{
			name: "Should not make patch request if pod condition already exists and is identical and nominated node name is not set",
			currentPodConditions: []v1.PodCondition{
				{
					Type:               "currentType",
					Status:             "currentStatus",
					LastProbeTime:      metav1.NewTime(time.Date(2020, 5, 13, 0, 0, 0, 0, time.UTC)),
					LastTransitionTime: metav1.NewTime(time.Date(2020, 5, 12, 0, 0, 0, 0, time.UTC)),
					Reason:             "currentReason",
					Message:            "currentMessage",
				},
			},
			newPodCondition: &v1.PodCondition{
				Type:               "currentType",
				Status:             "currentStatus",
				LastProbeTime:      metav1.NewTime(time.Date(2020, 5, 13, 0, 0, 0, 0, time.UTC)),
				LastTransitionTime: metav1.NewTime(time.Date(2020, 5, 12, 0, 0, 0, 0, time.UTC)),
				Reason:             "currentReason",
				Message:            "currentMessage",
			},
			currentNominatedNodeName: "node1",
			expectPatchRequest:       false,
		},
		{
			name: "Should make patch request if pod condition already exists and is identical but nominated node name is set and different",
			currentPodConditions: []v1.PodCondition{
				{
					Type:               "currentType",
					Status:             "currentStatus",
					LastProbeTime:      metav1.NewTime(time.Date(2020, 5, 13, 0, 0, 0, 0, time.UTC)),
					LastTransitionTime: metav1.NewTime(time.Date(2020, 5, 12, 0, 0, 0, 0, time.UTC)),
					Reason:             "currentReason",
					Message:            "currentMessage",
				},
			},
			newPodCondition: &v1.PodCondition{
				Type:               "currentType",
				Status:             "currentStatus",
				LastProbeTime:      metav1.NewTime(time.Date(2020, 5, 13, 0, 0, 0, 0, time.UTC)),
				LastTransitionTime: metav1.NewTime(time.Date(2020, 5, 12, 0, 0, 0, 0, time.UTC)),
				Reason:             "currentReason",
				Message:            "currentMessage",
			},
			newNominatingInfo:        &fwk.NominatingInfo{NominatingMode: fwk.ModeOverride, NominatedNodeName: "node1"},
			expectPatchRequest:       true,
			expectedPatchDataPattern: `{"metadata":{"uid":"foo-uid"},"status":{"nominatedNodeName":"node1"}}`,
		},
		{
			name: "Should not update nominated node name when nominatingInfo is nil",
			currentPodConditions: []v1.PodCondition{
				{
					Type:               "currentType",
					Status:             "currentStatus",
					LastProbeTime:      metav1.NewTime(time.Date(2020, 5, 13, 0, 0, 0, 0, time.UTC)),
					LastTransitionTime: metav1.NewTime(time.Date(2020, 5, 12, 0, 0, 0, 0, time.UTC)),
					Reason:             "currentReason",
					Message:            "currentMessage",
				},
			},
			newPodCondition: &v1.PodCondition{
				Type:               "currentType",
				Status:             "newStatus",
				LastProbeTime:      metav1.NewTime(time.Date(2020, 5, 13, 1, 1, 1, 1, time.UTC)),
				LastTransitionTime: metav1.NewTime(time.Date(2020, 5, 12, 1, 1, 1, 1, time.UTC)),
				Reason:             "newReason",
				Message:            "newMessage",
			},
			currentNominatedNodeName: "existing-node",
			newNominatingInfo:        nil,
			expectPatchRequest:       true,
			expectedPatchDataPattern: `{"metadata":{"uid":"foo-uid"},"status":{"\$setElementOrder/conditions":\[{"type":"currentType"}],"conditions":\[{"lastProbeTime":"2020-05-13T01:01:01Z","lastTransitionTime":".*","message":"newMessage","reason":"newReason","status":"newStatus","type":"currentType"}]}}`,
		},
		{
			name: "Should not make patch request when nominatingInfo is nil and pod condition is unchanged",
			currentPodConditions: []v1.PodCondition{
				{
					Type:               "currentType",
					Status:             "currentStatus",
					LastProbeTime:      metav1.NewTime(time.Date(2020, 5, 13, 0, 0, 0, 0, time.UTC)),
					LastTransitionTime: metav1.NewTime(time.Date(2020, 5, 12, 0, 0, 0, 0, time.UTC)),
					Reason:             "currentReason",
					Message:            "currentMessage",
				},
			},
			newPodCondition: &v1.PodCondition{
				Type:               "currentType",
				Status:             "currentStatus",
				LastProbeTime:      metav1.NewTime(time.Date(2020, 5, 13, 0, 0, 0, 0, time.UTC)),
				LastTransitionTime: metav1.NewTime(time.Date(2020, 5, 12, 0, 0, 0, 0, time.UTC)),
				Reason:             "currentReason",
				Message:            "currentMessage",
			},
			currentNominatedNodeName: "existing-node",
			newNominatingInfo:        nil,
			expectPatchRequest:       false,
		},
		{
			name:                     "Should ignore NotFound error when pod is already deleted",
			newNominatingInfo:        &fwk.NominatingInfo{NominatingMode: fwk.ModeOverride, NominatedNodeName: "node1"},
			patchErr:                 apierrors.NewNotFound(v1.Resource("pods"), "foo"),
			expectPatchRequest:       true,
			expectedPatchDataPattern: `{"metadata":{"uid":"foo-uid"},"status":{"nominatedNodeName":"node1"}}`,
		},
		{
			name:              "Should ignore Invalid error on metadata.uid when pod was recreated",
			newNominatingInfo: &fwk.NominatingInfo{NominatingMode: fwk.ModeOverride, NominatedNodeName: "node1"},
			patchErr: apierrors.NewInvalid(v1.SchemeGroupVersion.WithKind("Pod").GroupKind(), "foo",
				field.ErrorList{field.Invalid(field.NewPath("metadata").Child("uid"), "foo-uid", "field is immutable")}),
			expectPatchRequest:       true,
			expectedPatchDataPattern: `{"metadata":{"uid":"foo-uid"},"status":{"nominatedNodeName":"node1"}}`,
		},
	}
	for _, asyncAPICallsEnabled := range []bool{true, false} {
		for _, test := range tests {
			t.Run(fmt.Sprintf("%s (Async API calls enabled: %v)", test.name, asyncAPICallsEnabled), func(t *testing.T) {
				actualPatchRequests := 0
				var actualPatchData string
				cs := &clientsetfake.Clientset{}
				patchCalled := make(chan struct{}, 1)
				cs.AddReactor("patch", "pods", func(action clienttesting.Action) (bool, runtime.Object, error) {
					actualPatchRequests++
					patch := action.(clienttesting.PatchAction)
					actualPatchData = string(patch.GetPatch())
					patchCalled <- struct{}{}
					if test.patchErr != nil {
						return true, nil, test.patchErr
					}
					// For this test, we don't care about the result of the patched pod, just that we got the expected
					// patch request, so just returning &v1.Pod{} here is OK because scheduler doesn't use the response.
					return true, &v1.Pod{}, nil
				})

				pod := st.MakePod().Name("foo").UID("foo-uid").NominatedNodeName(test.currentNominatedNodeName).Conditions(test.currentPodConditions).Obj()

				logger, ctx := ktesting.NewTestContext(t)
				ctx, cancel := context.WithCancel(ctx)
				defer cancel()

				var apiCacher fwk.APICacher
				if asyncAPICallsEnabled {
					apiDispatcher := apidispatcher.New(cs, 16, apicalls.Relevances)
					apiDispatcher.Run(logger)
					defer apiDispatcher.Close()

					informerFactory := informers.NewSharedInformerFactory(cs, 0)
					ar := metrics.NewMetricsAsyncRecorder(10, 1*time.Second, ctx.Done())
					queue := internalqueue.NewSchedulingQueue(nil, informerFactory, internalqueue.WithMetricsRecorder(ar), internalqueue.WithAPIDispatcher(apiDispatcher))
					apiCacher = apicache.New(queue, nil)
				}

				if err := updatePod(ctx, cs, apiCacher, pod, test.newPodCondition, test.newNominatingInfo); err != nil {
					t.Fatalf("Error calling update: %v", err)
				}

				if test.expectPatchRequest {
					select {
					case <-patchCalled:
					case <-time.After(time.Second):
						t.Fatalf("Timed out while waiting for patch to be called")
					}
					regex, err := regexp.Compile(test.expectedPatchDataPattern)
					if err != nil {
						t.Fatalf("Error compiling regexp for %v: %v", test.expectedPatchDataPattern, err)
					}
					if !regex.MatchString(actualPatchData) {
						t.Fatalf("Patch data mismatch: Actual was %v, but expected to match regexp %v", actualPatchData, test.expectedPatchDataPattern)
					}
				} else {
					select {
					case <-patchCalled:
						t.Fatalf("Expected patch not to be called, actual patch data: %v", actualPatchData)
					case <-time.After(time.Second):
					}
				}
			})
		}
	}
}

func Test_SelectHost(t *testing.T) {
	tests := []struct {
		name             string
		list             []fwk.NodePluginScores
		expectedNodeList []fwk.NodePluginScores
	}{
		{
			name: "unique properly ordered scores",
			list: []fwk.NodePluginScores{
				{Name: "node1", TotalScore: 1},
				{Name: "node2", TotalScore: 2},
			},
			expectedNodeList: []fwk.NodePluginScores{
				{Name: "node2", TotalScore: 2},
				{Name: "node1", TotalScore: 1},
			},
		},
		{
			name: "equal scores",
			list: []fwk.NodePluginScores{
				{Name: "node2.2", TotalScore: 2, Randomizer: 2},
				{Name: "node2.1", TotalScore: 2, Randomizer: 1},
				{Name: "node2.3", TotalScore: 2, Randomizer: 3},
			},
			expectedNodeList: []fwk.NodePluginScores{
				{Name: "node2.3", TotalScore: 2, Randomizer: 3},
				{Name: "node2.2", TotalScore: 2, Randomizer: 2},
				{Name: "node2.1", TotalScore: 2, Randomizer: 1},
			},
		},
		{
			name: "out of order scores",
			list: []fwk.NodePluginScores{
				{Name: "node3.1", TotalScore: 3, Randomizer: 1},
				{Name: "node2.1", TotalScore: 2},
				{Name: "node1.1", TotalScore: 1},
				{Name: "node3.2", TotalScore: 3, Randomizer: 2},
			},
			expectedNodeList: []fwk.NodePluginScores{
				{Name: "node3.2", TotalScore: 3, Randomizer: 2},
				{Name: "node3.1", TotalScore: 3, Randomizer: 1},
				{Name: "node2.1", TotalScore: 2},
				{Name: "node1.1", TotalScore: 1},
			},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			var scoreList []fwk.NodePluginScores
			h := framework.NewSortedScoredNodes(test.list)
			for range len(test.list) {
				scoreList = append(scoreList, h.Pop())
			}
			if !cmp.Equal(test.expectedNodeList, scoreList) {
				t.Errorf("Unexpected scoreList: %v", scoreList)
			}
		})
	}
}

func TestFindNodesThatPassExtenders(t *testing.T) {
	absentStatus := fwk.NewStatus(fwk.UnschedulableAndUnresolvable, "node(s) didn't satisfy plugin(s) [PreFilter]")

	tests := []struct {
		name                           string
		pod                            *v1.Pod
		enableDeferredResizePreemption bool
		extenders                      []tf.FakeExtender
		nodes                          []*v1.Node
		filteredNodesStatuses          *framework.NodeToStatus
		expectsErr                     bool
		expectedNodes                  []*v1.Node
		expectedStatuses               *framework.NodeToStatus
	}{
		{
			name: "error",
			extenders: []tf.FakeExtender{
				{
					ExtenderName: "FakeExtender1",
					Predicates:   []tf.FitPredicate{tf.ErrorPredicateExtender},
				},
			},
			nodes:                 makeNodeList([]string{"a"}),
			filteredNodesStatuses: framework.NewNodeToStatus(make(map[string]*fwk.Status), absentStatus),
			expectsErr:            true,
		},
		{
			name: "success",
			extenders: []tf.FakeExtender{
				{
					ExtenderName: "FakeExtender1",
					Predicates:   []tf.FitPredicate{tf.TruePredicateExtender},
				},
			},
			nodes:                 makeNodeList([]string{"a"}),
			filteredNodesStatuses: framework.NewNodeToStatus(make(map[string]*fwk.Status), absentStatus),
			expectsErr:            false,
			expectedNodes:         makeNodeList([]string{"a"}),
			expectedStatuses:      framework.NewNodeToStatus(make(map[string]*fwk.Status), absentStatus),
		},
		{
			name: "unschedulable",
			extenders: []tf.FakeExtender{
				{
					ExtenderName: "FakeExtender1",
					Predicates: []tf.FitPredicate{func(pod *v1.Pod, node fwk.NodeInfo) *fwk.Status {
						if node.Node().Name == "a" {
							return fwk.NewStatus(fwk.Success)
						}
						return fwk.NewStatus(fwk.Unschedulable, fmt.Sprintf("node %q is not allowed", node.Node().Name))
					}},
				},
			},
			nodes:                 makeNodeList([]string{"a", "b"}),
			filteredNodesStatuses: framework.NewNodeToStatus(make(map[string]*fwk.Status), absentStatus),
			expectsErr:            false,
			expectedNodes:         makeNodeList([]string{"a"}),
			expectedStatuses: framework.NewNodeToStatus(map[string]*fwk.Status{
				"b": fwk.NewStatus(fwk.Unschedulable, fmt.Sprintf("FakeExtender: node %q failed", "b")),
			}, absentStatus),
		},
		{
			name: "unschedulable and unresolvable",
			extenders: []tf.FakeExtender{
				{
					ExtenderName: "FakeExtender1",
					Predicates: []tf.FitPredicate{func(pod *v1.Pod, node fwk.NodeInfo) *fwk.Status {
						if node.Node().Name == "a" {
							return fwk.NewStatus(fwk.Success)
						}
						if node.Node().Name == "b" {
							return fwk.NewStatus(fwk.Unschedulable, fmt.Sprintf("node %q is not allowed", node.Node().Name))
						}
						return fwk.NewStatus(fwk.UnschedulableAndUnresolvable, fmt.Sprintf("node %q is not allowed", node.Node().Name))
					}},
				},
			},
			nodes:                 makeNodeList([]string{"a", "b", "c"}),
			filteredNodesStatuses: framework.NewNodeToStatus(make(map[string]*fwk.Status), absentStatus),
			expectsErr:            false,
			expectedNodes:         makeNodeList([]string{"a"}),
			expectedStatuses: framework.NewNodeToStatus(map[string]*fwk.Status{
				"b": fwk.NewStatus(fwk.Unschedulable, fmt.Sprintf("FakeExtender: node %q failed", "b")),
				"c": fwk.NewStatus(fwk.UnschedulableAndUnresolvable, fmt.Sprintf("FakeExtender: node %q failed and unresolvable", "c")),
			}, absentStatus),
		},
		{
			name: "extender does not overwrite the previous statuses",
			extenders: []tf.FakeExtender{
				{
					ExtenderName: "FakeExtender1",
					Predicates: []tf.FitPredicate{func(pod *v1.Pod, node fwk.NodeInfo) *fwk.Status {
						if node.Node().Name == "a" {
							return fwk.NewStatus(fwk.Success)
						}
						if node.Node().Name == "b" {
							return fwk.NewStatus(fwk.Unschedulable, fmt.Sprintf("node %q is not allowed", node.Node().Name))
						}
						return fwk.NewStatus(fwk.UnschedulableAndUnresolvable, fmt.Sprintf("node %q is not allowed", node.Node().Name))
					}},
				},
			},
			nodes: makeNodeList([]string{"a", "b"}),
			filteredNodesStatuses: framework.NewNodeToStatus(map[string]*fwk.Status{
				"c": fwk.NewStatus(fwk.Unschedulable, fmt.Sprintf("FakeFilterPlugin: node %q failed", "c")),
			}, absentStatus),
			expectsErr:    false,
			expectedNodes: makeNodeList([]string{"a"}),
			expectedStatuses: framework.NewNodeToStatus(map[string]*fwk.Status{
				"b": fwk.NewStatus(fwk.Unschedulable, fmt.Sprintf("FakeExtender: node %q failed", "b")),
				"c": fwk.NewStatus(fwk.Unschedulable, fmt.Sprintf("FakeFilterPlugin: node %q failed", "c")),
			}, absentStatus),
		},
		{
			name: "multiple extenders",
			extenders: []tf.FakeExtender{
				{
					ExtenderName: "FakeExtender1",
					Predicates: []tf.FitPredicate{func(pod *v1.Pod, node fwk.NodeInfo) *fwk.Status {
						if node.Node().Name == "a" {
							return fwk.NewStatus(fwk.Success)
						}
						if node.Node().Name == "b" {
							return fwk.NewStatus(fwk.Unschedulable, fmt.Sprintf("node %q is not allowed", node.Node().Name))
						}
						return fwk.NewStatus(fwk.UnschedulableAndUnresolvable, fmt.Sprintf("node %q is not allowed", node.Node().Name))
					}},
				},
				{
					ExtenderName: "FakeExtender1",
					Predicates: []tf.FitPredicate{func(pod *v1.Pod, node fwk.NodeInfo) *fwk.Status {
						if node.Node().Name == "a" {
							return fwk.NewStatus(fwk.Success)
						}
						return fwk.NewStatus(fwk.Unschedulable, fmt.Sprintf("node %q is not allowed", node.Node().Name))
					}},
				},
			},
			nodes:                 makeNodeList([]string{"a", "b", "c"}),
			filteredNodesStatuses: framework.NewNodeToStatus(make(map[string]*fwk.Status), absentStatus),
			expectsErr:            false,
			expectedNodes:         makeNodeList([]string{"a"}),
			expectedStatuses: framework.NewNodeToStatus(map[string]*fwk.Status{
				"b": fwk.NewStatus(fwk.Unschedulable, fmt.Sprintf("FakeExtender: node %q failed", "b")),
				"c": fwk.NewStatus(fwk.UnschedulableAndUnresolvable, fmt.Sprintf("FakeExtender: node %q failed and unresolvable", "c")),
			}, absentStatus),
		},
		{
			name:                           "extenders skipped for deferred resize pod",
			pod:                            st.MakePod().Name("1").UID("1").Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj(),
			enableDeferredResizePreemption: true,
			extenders: []tf.FakeExtender{
				{
					ExtenderName: "FakeExtender1",
					Predicates:   []tf.FitPredicate{tf.ErrorPredicateExtender},
				},
			},
			nodes:                 makeNodeList([]string{"a"}),
			filteredNodesStatuses: framework.NewNodeToStatus(make(map[string]*fwk.Status), absentStatus),
			expectsErr:            false,
			expectedNodes:         makeNodeList([]string{"a"}),
			expectedStatuses:      framework.NewNodeToStatus(make(map[string]*fwk.Status), absentStatus),
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if tt.enableDeferredResizePreemption {
				featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodVerticalScalingSchedulerPreemption, true)
			}
			_, ctx := ktesting.NewTestContext(t)
			var extenders []fwk.Extender
			for ii := range tt.extenders {
				extenders = append(extenders, &tt.extenders[ii])
			}

			pod := tt.pod
			if pod == nil {
				pod = st.MakePod().Name("1").UID("1").Obj()
			}
			nodeInfos := tf.BuildNodeInfos(tt.nodes)
			rankedNodes := make([]framework.NodeWithRank, len(nodeInfos))
			expectedRanks := make(map[string]int, len(nodeInfos))
			for i, n := range nodeInfos {
				rank := i + 1
				rankedNodes[i] = framework.NodeWithRank{NodeInfo: n, Rank: rank}
				expectedRanks[n.Node().Name] = rank
			}
			got, err := findNodesThatPassExtenders(ctx, extenders, pod, rankedNodes, tt.filteredNodesStatuses)
			nodes := make([]*v1.Node, len(got))
			for i := 0; i < len(got); i++ {
				nodes[i] = got[i].NodeInfo.Node()
			}
			if tt.expectsErr {
				if err == nil {
					t.Error("Unexpected non-error")
				}
			} else {
				if err != nil {
					t.Errorf("Unexpected error: %v", err)
				}
				if diff := cmp.Diff(tt.expectedNodes, nodes); diff != "" {
					t.Errorf("filtered nodes (-want,+got):\n%s", diff)
				}
				for _, r := range got {
					nodeName := r.NodeInfo.Node().Name
					if r.Rank != expectedRanks[nodeName] {
						t.Errorf("node %q rank = %d, want %d", nodeName, r.Rank, expectedRanks[nodeName])
					}
				}
				if diff := nodeToStatusDiff(tt.expectedStatuses, tt.filteredNodesStatuses); diff != "" {
					t.Errorf("filtered statuses (-want,+got):\n%s", diff)
				}
			}
		})
	}
}

func TestSchedulerSchedulePod(t *testing.T) {
	fts := feature.Features{
		// Feature gate(s) that are beta (enabled by default) must be explicitly set
		// to true here to match the default feature gate state.
		EnableStorageCapacityScoring: true,
	}
	tests := []struct {
		name               string
		registerPlugins    []tf.RegisterPluginFunc
		extenders          []tf.FakeExtender
		nodes              []*v1.Node
		pvcs               []v1.PersistentVolumeClaim
		pvs                []v1.PersistentVolume
		pod                *v1.Pod
		pods               []*v1.Pod
		wantNodes          sets.Set[string]
		wantEvaluatedNodes *int32
		wErr               error
	}{
		{
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterFilterPlugin("FalseFilter", tf.NewFalseFilterPlugin),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			},
			nodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "node1", Labels: map[string]string{"kubernetes.io/hostname": "node1"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "node2", Labels: map[string]string{"kubernetes.io/hostname": "node2"}}},
			},
			pod:  st.MakePod().Name("2").UID("2").Obj(),
			name: "test 1",
			wErr: &framework.FitError{
				Pod:         st.MakePod().Name("2").UID("2").Obj(),
				NumAllNodes: 2,
				Diagnosis: framework.Diagnosis{
					NodeToStatus: framework.NewNodeToStatus(map[string]*fwk.Status{
						"node1": fwk.NewStatus(fwk.Unschedulable, tf.ErrReasonFake).WithPlugin("FalseFilter"),
						"node2": fwk.NewStatus(fwk.Unschedulable, tf.ErrReasonFake).WithPlugin("FalseFilter"),
					}, fwk.NewStatus(fwk.UnschedulableAndUnresolvable)),
					UnschedulablePlugins: sets.New("FalseFilter"),
				},
			},
		},
		{
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterFilterPlugin("TrueFilter", tf.NewTrueFilterPlugin),
				tf.RegisterScorePlugin("EqualPrioritizerPlugin", tf.NewEqualPrioritizerPlugin(), 1),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			},
			nodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "node1", Labels: map[string]string{"kubernetes.io/hostname": "node1"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "node2", Labels: map[string]string{"kubernetes.io/hostname": "node2"}}},
			},
			pod:       st.MakePod().Name("ignore").UID("ignore").Obj(),
			wantNodes: sets.New("node1", "node2"),
			name:      "test 2",
			wErr:      nil,
		},
		{
			// Fits on a node where the pod ID matches the node name
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterFilterPlugin("MatchFilter", tf.NewMatchFilterPlugin),
				tf.RegisterScorePlugin("EqualPrioritizerPlugin", tf.NewEqualPrioritizerPlugin(), 1),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			},
			nodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "node1", Labels: map[string]string{"kubernetes.io/hostname": "node1"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "node2", Labels: map[string]string{"kubernetes.io/hostname": "node2"}}},
			},
			pod:       st.MakePod().Name("node2").UID("node2").Obj(),
			wantNodes: sets.New("node2"),
			name:      "test 3",
			wErr:      nil,
		},
		{
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterFilterPlugin("TrueFilter", tf.NewTrueFilterPlugin),
				tf.RegisterScorePlugin("NumericMap", newNumericMapPlugin(), 1),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			},
			nodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "3", Labels: map[string]string{"kubernetes.io/hostname": "3"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "2", Labels: map[string]string{"kubernetes.io/hostname": "2"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "1", Labels: map[string]string{"kubernetes.io/hostname": "1"}}},
			},
			pod:       st.MakePod().Name("ignore").UID("ignore").Obj(),
			wantNodes: sets.New("3"),
			name:      "test 4",
			wErr:      nil,
		},
		{
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterFilterPlugin("MatchFilter", tf.NewMatchFilterPlugin),
				tf.RegisterScorePlugin("NumericMap", newNumericMapPlugin(), 1),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			},
			nodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "3", Labels: map[string]string{"kubernetes.io/hostname": "3"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "2", Labels: map[string]string{"kubernetes.io/hostname": "2"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "1", Labels: map[string]string{"kubernetes.io/hostname": "1"}}},
			},
			pod:       st.MakePod().Name("2").UID("2").Obj(),
			wantNodes: sets.New("2"),
			name:      "test 5",
			wErr:      nil,
		},
		{
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterFilterPlugin("TrueFilter", tf.NewTrueFilterPlugin),
				tf.RegisterScorePlugin("NumericMap", newNumericMapPlugin(), 1),
				tf.RegisterScorePlugin("ReverseNumericMap", newReverseNumericMapPlugin(), 2),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			},
			nodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "3", Labels: map[string]string{"kubernetes.io/hostname": "3"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "2", Labels: map[string]string{"kubernetes.io/hostname": "2"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "1", Labels: map[string]string{"kubernetes.io/hostname": "1"}}},
			},
			pod:       st.MakePod().Name("2").UID("2").Obj(),
			wantNodes: sets.New("1"),
			name:      "test 6",
			wErr:      nil,
		},
		{
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterFilterPlugin("TrueFilter", tf.NewTrueFilterPlugin),
				tf.RegisterFilterPlugin("FalseFilter", tf.NewFalseFilterPlugin),
				tf.RegisterScorePlugin("NumericMap", newNumericMapPlugin(), 1),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			},
			nodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "3", Labels: map[string]string{"kubernetes.io/hostname": "3"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "2", Labels: map[string]string{"kubernetes.io/hostname": "2"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "1", Labels: map[string]string{"kubernetes.io/hostname": "1"}}},
			},
			pod:  st.MakePod().Name("2").UID("2").Obj(),
			name: "test 7",
			wErr: &framework.FitError{
				Pod:         st.MakePod().Name("2").UID("2").Obj(),
				NumAllNodes: 3,
				Diagnosis: framework.Diagnosis{
					NodeToStatus: framework.NewNodeToStatus(map[string]*fwk.Status{
						"3": fwk.NewStatus(fwk.Unschedulable, tf.ErrReasonFake).WithPlugin("FalseFilter"),
						"2": fwk.NewStatus(fwk.Unschedulable, tf.ErrReasonFake).WithPlugin("FalseFilter"),
						"1": fwk.NewStatus(fwk.Unschedulable, tf.ErrReasonFake).WithPlugin("FalseFilter"),
					}, fwk.NewStatus(fwk.UnschedulableAndUnresolvable)),
					UnschedulablePlugins: sets.New("FalseFilter"),
				},
			},
		},
		{
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterFilterPlugin("NoPodsFilter", NewNoPodsFilterPlugin),
				tf.RegisterFilterPlugin("MatchFilter", tf.NewMatchFilterPlugin),
				tf.RegisterScorePlugin("NumericMap", newNumericMapPlugin(), 1),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			},
			pods: []*v1.Pod{
				st.MakePod().Name("2").UID("2").Node("2").Phase(v1.PodRunning).Obj(),
			},
			pod: st.MakePod().Name("2").UID("2").Obj(),
			nodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "1", Labels: map[string]string{"kubernetes.io/hostname": "1"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "2", Labels: map[string]string{"kubernetes.io/hostname": "2"}}},
			},
			name: "test 8",
			wErr: &framework.FitError{
				Pod:         st.MakePod().Name("2").UID("2").Obj(),
				NumAllNodes: 2,
				Diagnosis: framework.Diagnosis{
					NodeToStatus: framework.NewNodeToStatus(map[string]*fwk.Status{
						"1": fwk.NewStatus(fwk.Unschedulable, tf.ErrReasonFake).WithPlugin("MatchFilter"),
						"2": fwk.NewStatus(fwk.Unschedulable, tf.ErrReasonFake).WithPlugin("NoPodsFilter"),
					}, fwk.NewStatus(fwk.UnschedulableAndUnresolvable)),
					UnschedulablePlugins: sets.New("MatchFilter", "NoPodsFilter"),
				},
			},
		},
		{
			// Pod with existing PVC
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterPreFilterPlugin(volumebinding.Name, frameworkruntime.FactoryAdapter(fts, volumebinding.New)),
				tf.RegisterFilterPlugin("TrueFilter", tf.NewTrueFilterPlugin),
				tf.RegisterScorePlugin("EqualPrioritizerPlugin", tf.NewEqualPrioritizerPlugin(), 1),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			},
			nodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "node1", Labels: map[string]string{"kubernetes.io/hostname": "node1"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "node2", Labels: map[string]string{"kubernetes.io/hostname": "node2"}}},
			},
			pvcs: []v1.PersistentVolumeClaim{
				{
					ObjectMeta: metav1.ObjectMeta{Name: "existingPVC", UID: types.UID("existingPVC"), Namespace: v1.NamespaceDefault},
					Spec:       v1.PersistentVolumeClaimSpec{VolumeName: "existingPV"},
				},
			},
			pvs: []v1.PersistentVolume{
				{ObjectMeta: metav1.ObjectMeta{Name: "existingPV"}},
			},
			pod:       st.MakePod().Name("ignore").UID("ignore").Namespace(v1.NamespaceDefault).PVC("existingPVC").Obj(),
			wantNodes: sets.New("node1", "node2"),
			name:      "existing PVC",
			wErr:      nil,
		},
		{
			// Pod with non existing PVC
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterPreFilterPlugin(volumebinding.Name, frameworkruntime.FactoryAdapter(fts, volumebinding.New)),
				tf.RegisterFilterPlugin("TrueFilter", tf.NewTrueFilterPlugin),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			},
			nodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "node1", Labels: map[string]string{"kubernetes.io/hostname": "node1"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "node2", Labels: map[string]string{"kubernetes.io/hostname": "node2"}}},
			},
			pod:  st.MakePod().Name("ignore").UID("ignore").PVC("unknownPVC").Obj(),
			name: "unknown PVC",
			wErr: &framework.FitError{
				Pod:         st.MakePod().Name("ignore").UID("ignore").PVC("unknownPVC").Obj(),
				NumAllNodes: 2,
				Diagnosis: framework.Diagnosis{
					NodeToStatus:         framework.NewNodeToStatus(make(map[string]*fwk.Status), fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `persistentvolumeclaim "unknownPVC" not found`).WithPlugin("VolumeBinding")),
					PreFilterMsg:         `persistentvolumeclaim "unknownPVC" not found`,
					UnschedulablePlugins: sets.New(volumebinding.Name),
				},
			},
		},
		{
			// Pod with deleting PVC
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterPreFilterPlugin(volumebinding.Name, frameworkruntime.FactoryAdapter(fts, volumebinding.New)),
				tf.RegisterFilterPlugin("TrueFilter", tf.NewTrueFilterPlugin),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			},
			nodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "node1", Labels: map[string]string{"kubernetes.io/hostname": "node1"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "node2", Labels: map[string]string{"kubernetes.io/hostname": "node2"}}},
			},
			pvcs: []v1.PersistentVolumeClaim{{ObjectMeta: metav1.ObjectMeta{Name: "existingPVC", UID: types.UID("existingPVC"), Namespace: v1.NamespaceDefault, DeletionTimestamp: &metav1.Time{}}}},
			pod:  st.MakePod().Name("ignore").UID("ignore").Namespace(v1.NamespaceDefault).PVC("existingPVC").Obj(),
			name: "deleted PVC",
			wErr: &framework.FitError{
				Pod:         st.MakePod().Name("ignore").UID("ignore").Namespace(v1.NamespaceDefault).PVC("existingPVC").Obj(),
				NumAllNodes: 2,
				Diagnosis: framework.Diagnosis{
					NodeToStatus:         framework.NewNodeToStatus(make(map[string]*fwk.Status), fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `persistentvolumeclaim "existingPVC" is being deleted`).WithPlugin("VolumeBinding")),
					PreFilterMsg:         `persistentvolumeclaim "existingPVC" is being deleted`,
					UnschedulablePlugins: sets.New(volumebinding.Name),
				},
			},
		},
		{
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterFilterPlugin("TrueFilter", tf.NewTrueFilterPlugin),
				tf.RegisterScorePlugin("FalseMap", newFalseMapPlugin(), 1),
				tf.RegisterScorePlugin("TrueMap", newTrueMapPlugin(), 2),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			},
			nodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "2", Labels: map[string]string{"kubernetes.io/hostname": "2"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "1", Labels: map[string]string{"kubernetes.io/hostname": "1"}}},
			},
			pod:  st.MakePod().Name("2").Obj(),
			name: "test error with priority map",
			wErr: fmt.Errorf("running Score plugins: %w", fmt.Errorf(`plugin "FalseMap" failed with: %w`, errPrioritize)),
		},
		{
			name: "test podtopologyspread plugin - 2 nodes with maxskew=1",
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterPluginAsExtensions(
					podtopologyspread.Name,
					podTopologySpreadFunc,
					"PreFilter",
					"Filter",
				),
				tf.RegisterScorePlugin("EqualPrioritizerPlugin", tf.NewEqualPrioritizerPlugin(), 1),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			},
			nodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "node1", Labels: map[string]string{"kubernetes.io/hostname": "node1"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "node2", Labels: map[string]string{"kubernetes.io/hostname": "node2"}}},
			},
			pod: st.MakePod().Name("p").UID("p").Label("foo", "").SpreadConstraint(1, "kubernetes.io/hostname", v1.DoNotSchedule, &metav1.LabelSelector{
				MatchExpressions: []metav1.LabelSelectorRequirement{
					{
						Key:      "foo",
						Operator: metav1.LabelSelectorOpExists,
					},
				},
			}, nil, nil, nil, nil).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("pod1").UID("pod1").Label("foo", "").Node("node1").Phase(v1.PodRunning).Obj(),
			},
			wantNodes: sets.New("node2"),
			wErr:      nil,
		},
		{
			name: "test podtopologyspread plugin - 3 nodes with maxskew=2",
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterPluginAsExtensions(
					podtopologyspread.Name,
					podTopologySpreadFunc,
					"PreFilter",
					"Filter",
				),
				tf.RegisterScorePlugin("EqualPrioritizerPlugin", tf.NewEqualPrioritizerPlugin(), 1),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			},
			nodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "node1", Labels: map[string]string{"kubernetes.io/hostname": "node1"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "node2", Labels: map[string]string{"kubernetes.io/hostname": "node2"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "node3", Labels: map[string]string{"kubernetes.io/hostname": "node3"}}},
			},
			pod: st.MakePod().Name("p").UID("p").Label("foo", "").SpreadConstraint(2, "kubernetes.io/hostname", v1.DoNotSchedule, &metav1.LabelSelector{
				MatchExpressions: []metav1.LabelSelectorRequirement{
					{
						Key:      "foo",
						Operator: metav1.LabelSelectorOpExists,
					},
				},
			}, nil, nil, nil, nil).Obj(),
			pods: []*v1.Pod{
				st.MakePod().Name("pod1a").UID("pod1a").Label("foo", "").Node("node1").Phase(v1.PodRunning).Obj(),
				st.MakePod().Name("pod1b").UID("pod1b").Label("foo", "").Node("node1").Phase(v1.PodRunning).Obj(),
				st.MakePod().Name("pod2").UID("pod2").Label("foo", "").Node("node2").Phase(v1.PodRunning).Obj(),
			},
			wantNodes: sets.New("node2", "node3"),
			wErr:      nil,
		},
		{
			name: "test with filter plugin returning Unschedulable status",
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterFilterPlugin(
					"FakeFilter",
					tf.NewFakeFilterPlugin(map[string]fwk.Code{"3": fwk.Unschedulable}),
				),
				tf.RegisterScorePlugin("NumericMap", newNumericMapPlugin(), 1),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			},
			nodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "3", Labels: map[string]string{"kubernetes.io/hostname": "3"}}},
			},
			pod:       st.MakePod().Name("test-filter").UID("test-filter").Obj(),
			wantNodes: nil,
			wErr: &framework.FitError{
				Pod:         st.MakePod().Name("test-filter").UID("test-filter").Obj(),
				NumAllNodes: 1,
				Diagnosis: framework.Diagnosis{
					NodeToStatus: framework.NewNodeToStatus(map[string]*fwk.Status{
						"3": fwk.NewStatus(fwk.Unschedulable, "injecting failure for pod test-filter").WithPlugin("FakeFilter"),
					}, fwk.NewStatus(fwk.UnschedulableAndUnresolvable)),
					UnschedulablePlugins: sets.New("FakeFilter"),
				},
			},
		},
		{
			name: "test with extender which filters out some Nodes",
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterFilterPlugin(
					"FakeFilter",
					tf.NewFakeFilterPlugin(map[string]fwk.Code{"3": fwk.Unschedulable}),
				),
				tf.RegisterScorePlugin("NumericMap", newNumericMapPlugin(), 1),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			},
			extenders: []tf.FakeExtender{
				{
					ExtenderName: "FakeExtender1",
					Predicates:   []tf.FitPredicate{tf.FalsePredicateExtender},
				},
			},
			nodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "1", Labels: map[string]string{"kubernetes.io/hostname": "1"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "2", Labels: map[string]string{"kubernetes.io/hostname": "2"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "3", Labels: map[string]string{"kubernetes.io/hostname": "3"}}},
			},
			pod:       st.MakePod().Name("test-filter").UID("test-filter").Obj(),
			wantNodes: nil,
			wErr: &framework.FitError{
				Pod:         st.MakePod().Name("test-filter").UID("test-filter").Obj(),
				NumAllNodes: 3,
				Diagnosis: framework.Diagnosis{
					NodeToStatus: framework.NewNodeToStatus(map[string]*fwk.Status{
						"1": fwk.NewStatus(fwk.Unschedulable, `FakeExtender: node "1" failed`),
						"2": fwk.NewStatus(fwk.Unschedulable, `FakeExtender: node "2" failed`),
						"3": fwk.NewStatus(fwk.Unschedulable, "injecting failure for pod test-filter").WithPlugin("FakeFilter"),
					}, fwk.NewStatus(fwk.UnschedulableAndUnresolvable)),
					UnschedulablePlugins: sets.New("FakeFilter", framework.ExtenderName),
				},
			},
		},
		{
			name: "test with filter plugin returning UnschedulableAndUnresolvable status",
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterFilterPlugin(
					"FakeFilter",
					tf.NewFakeFilterPlugin(map[string]fwk.Code{"3": fwk.UnschedulableAndUnresolvable}),
				),
				tf.RegisterScorePlugin("NumericMap", newNumericMapPlugin(), 1),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			},
			nodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "3", Labels: map[string]string{"kubernetes.io/hostname": "3"}}},
			},
			pod:       st.MakePod().Name("test-filter").UID("test-filter").Obj(),
			wantNodes: nil,
			wErr: &framework.FitError{
				Pod:         st.MakePod().Name("test-filter").UID("test-filter").Obj(),
				NumAllNodes: 1,
				Diagnosis: framework.Diagnosis{
					NodeToStatus: framework.NewNodeToStatus(map[string]*fwk.Status{
						"3": fwk.NewStatus(fwk.UnschedulableAndUnresolvable, "injecting failure for pod test-filter").WithPlugin("FakeFilter"),
					}, fwk.NewStatus(fwk.UnschedulableAndUnresolvable)),
					UnschedulablePlugins: sets.New("FakeFilter"),
				},
			},
		},
		{
			name: "test with partial failed filter plugin",
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterFilterPlugin(
					"FakeFilter",
					tf.NewFakeFilterPlugin(map[string]fwk.Code{"1": fwk.Unschedulable}),
				),
				tf.RegisterScorePlugin("NumericMap", newNumericMapPlugin(), 1),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			},
			nodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "1", Labels: map[string]string{"kubernetes.io/hostname": "1"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "2", Labels: map[string]string{"kubernetes.io/hostname": "2"}}},
			},
			pod:       st.MakePod().Name("test-filter").UID("test-filter").Obj(),
			wantNodes: nil,
			wErr:      nil,
		},
		{
			name: "test prefilter plugin returning Unschedulable status",
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterPreFilterPlugin(
					"FakePreFilter",
					tf.NewFakePreFilterPlugin("FakePreFilter", nil, fwk.NewStatus(fwk.UnschedulableAndUnresolvable, "injected unschedulable status")),
				),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			},
			nodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "1", Labels: map[string]string{"kubernetes.io/hostname": "1"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "2", Labels: map[string]string{"kubernetes.io/hostname": "2"}}},
			},
			pod:       st.MakePod().Name("test-prefilter").UID("test-prefilter").Obj(),
			wantNodes: nil,
			wErr: &framework.FitError{
				Pod:         st.MakePod().Name("test-prefilter").UID("test-prefilter").Obj(),
				NumAllNodes: 2,
				Diagnosis: framework.Diagnosis{
					NodeToStatus:         framework.NewNodeToStatus(make(map[string]*fwk.Status), fwk.NewStatus(fwk.UnschedulableAndUnresolvable, "injected unschedulable status").WithPlugin("FakePreFilter")),
					PreFilterMsg:         "injected unschedulable status",
					UnschedulablePlugins: sets.New("FakePreFilter"),
				},
			},
		},
		{
			name: "test prefilter plugin returning error status",
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterPreFilterPlugin(
					"FakePreFilter",
					tf.NewFakePreFilterPlugin("FakePreFilter", nil, fwk.NewStatus(fwk.Error, "injected error status")),
				),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			},
			nodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "1", Labels: map[string]string{"kubernetes.io/hostname": "1"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "2", Labels: map[string]string{"kubernetes.io/hostname": "2"}}},
			},
			pod:       st.MakePod().Name("test-prefilter").UID("test-prefilter").Obj(),
			wantNodes: nil,
			wErr:      fmt.Errorf(`running PreFilter plugin "FakePreFilter": %w`, errors.New("injected error status")),
		},
		{
			name: "test prefilter plugin returning node",
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterPreFilterPlugin(
					"FakePreFilter1",
					tf.NewFakePreFilterPlugin("FakePreFilter1", nil, nil),
				),
				tf.RegisterPreFilterPlugin(
					"FakePreFilter2",
					tf.NewFakePreFilterPlugin("FakePreFilter2", &fwk.PreFilterResult{NodeNames: sets.New("node2")}, nil),
				),
				tf.RegisterPreFilterPlugin(
					"FakePreFilter3",
					tf.NewFakePreFilterPlugin("FakePreFilter3", &fwk.PreFilterResult{NodeNames: sets.New("node1", "node2")}, nil),
				),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			},
			nodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "node1", Labels: map[string]string{"kubernetes.io/hostname": "node1"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "node2", Labels: map[string]string{"kubernetes.io/hostname": "node2"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "node3", Labels: map[string]string{"kubernetes.io/hostname": "node3"}}},
			},
			pod:       st.MakePod().Name("test-prefilter").UID("test-prefilter").Obj(),
			wantNodes: sets.New("node2"),
			// since this case has no score plugin, we'll only try to find one node in Filter stage
			wantEvaluatedNodes: ptr.To[int32](1),
		},
		{
			name: "test prefilter plugin returning non-intersecting nodes",
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterPreFilterPlugin(
					"FakePreFilter1",
					tf.NewFakePreFilterPlugin("FakePreFilter1", nil, nil),
				),
				tf.RegisterPreFilterPlugin(
					"FakePreFilter2",
					tf.NewFakePreFilterPlugin("FakePreFilter2", &fwk.PreFilterResult{NodeNames: sets.New("node2")}, nil),
				),
				tf.RegisterPreFilterPlugin(
					"FakePreFilter3",
					tf.NewFakePreFilterPlugin("FakePreFilter3", &fwk.PreFilterResult{NodeNames: sets.New("node1")}, nil),
				),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			},
			nodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "node1", Labels: map[string]string{"kubernetes.io/hostname": "node1"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "node2", Labels: map[string]string{"kubernetes.io/hostname": "node2"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "node3", Labels: map[string]string{"kubernetes.io/hostname": "node3"}}},
			},
			pod: st.MakePod().Name("test-prefilter").UID("test-prefilter").Obj(),
			wErr: &framework.FitError{
				Pod:         st.MakePod().Name("test-prefilter").UID("test-prefilter").Obj(),
				NumAllNodes: 3,
				Diagnosis: framework.Diagnosis{
					NodeToStatus:         framework.NewNodeToStatus(make(map[string]*fwk.Status), fwk.NewStatus(fwk.UnschedulableAndUnresolvable, "node(s) didn't satisfy plugin(s) [FakePreFilter2 FakePreFilter3] simultaneously")),
					UnschedulablePlugins: sets.New("FakePreFilter2", "FakePreFilter3"),
					PreFilterMsg:         "node(s) didn't satisfy plugin(s) [FakePreFilter2 FakePreFilter3] simultaneously",
				},
			},
		},
		{
			name: "test prefilter plugin returning empty node set",
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterPreFilterPlugin(
					"FakePreFilter1",
					tf.NewFakePreFilterPlugin("FakePreFilter1", nil, nil),
				),
				tf.RegisterPreFilterPlugin(
					"FakePreFilter2",
					tf.NewFakePreFilterPlugin("FakePreFilter2", &fwk.PreFilterResult{NodeNames: sets.New[string]()}, nil),
				),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			},
			nodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "node1", Labels: map[string]string{"kubernetes.io/hostname": "node1"}}},
			},
			pod: st.MakePod().Name("test-prefilter").UID("test-prefilter").Obj(),
			wErr: &framework.FitError{
				Pod:         st.MakePod().Name("test-prefilter").UID("test-prefilter").Obj(),
				NumAllNodes: 1,
				Diagnosis: framework.Diagnosis{
					NodeToStatus:         framework.NewNodeToStatus(make(map[string]*fwk.Status), fwk.NewStatus(fwk.UnschedulableAndUnresolvable, "node(s) didn't satisfy plugin FakePreFilter2")),
					UnschedulablePlugins: sets.New("FakePreFilter2"),
					PreFilterMsg:         "node(s) didn't satisfy plugin FakePreFilter2",
				},
			},
		},
		{
			name: "test some nodes are filtered out by prefilter plugin and other are filtered out by filter plugin",
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterPreFilterPlugin(
					"FakePreFilter",
					tf.NewFakePreFilterPlugin("FakePreFilter", &fwk.PreFilterResult{NodeNames: sets.New[string]("node2")}, nil),
				),
				tf.RegisterFilterPlugin(
					"FakeFilter",
					tf.NewFakeFilterPlugin(map[string]fwk.Code{"node2": fwk.Unschedulable}),
				),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			},
			nodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "node1", Labels: map[string]string{"kubernetes.io/hostname": "node1"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "node2", Labels: map[string]string{"kubernetes.io/hostname": "node2"}}},
			},
			pod: st.MakePod().Name("test-prefilter").UID("test-prefilter").Obj(),
			wErr: &framework.FitError{
				Pod:         st.MakePod().Name("test-prefilter").UID("test-prefilter").Obj(),
				NumAllNodes: 2,
				Diagnosis: framework.Diagnosis{
					NodeToStatus: framework.NewNodeToStatus(map[string]*fwk.Status{
						"node2": fwk.NewStatus(fwk.Unschedulable, "injecting failure for pod test-prefilter").WithPlugin("FakeFilter"),
					}, fwk.NewStatus(fwk.UnschedulableAndUnresolvable, "node(s) didn't satisfy plugin(s) [FakePreFilter]")),
					UnschedulablePlugins: sets.New("FakePreFilter", "FakeFilter"),
					PreFilterMsg:         "",
				},
			},
		},
		{
			name: "test prefilter plugin returning skip",
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterPreFilterPlugin(
					"FakePreFilter1",
					tf.NewFakePreFilterPlugin("FakeFilter1", nil, nil),
				),
				tf.RegisterFilterPlugin(
					"FakeFilter1",
					tf.NewFakeFilterPlugin(map[string]fwk.Code{
						"node1": fwk.Unschedulable,
					}),
				),
				tf.RegisterPluginAsExtensions("FakeFilter2", func(_ context.Context, configuration runtime.Object, f fwk.Handle) (fwk.Plugin, error) {
					return tf.FakePreFilterAndFilterPlugin{
						FakePreFilterPlugin: &tf.FakePreFilterPlugin{
							Result: nil,
							Status: fwk.NewStatus(fwk.Skip),
						},
						FakeFilterPlugin: &tf.FakeFilterPlugin{
							// This Filter plugin shouldn't be executed in the Filter extension point due to skip.
							// To confirm that, return the status code Error to all Nodes.
							FailedNodeReturnCodeMap: map[string]fwk.Code{
								"node1": fwk.Error, "node2": fwk.Error, "node3": fwk.Error,
							},
						},
					}, nil
				}, "PreFilter", "Filter"),
				tf.RegisterScorePlugin("EqualPrioritizerPlugin", tf.NewEqualPrioritizerPlugin(), 1),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			},
			nodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "node1", Labels: map[string]string{"kubernetes.io/hostname": "node1"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "node2", Labels: map[string]string{"kubernetes.io/hostname": "node2"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "node3", Labels: map[string]string{"kubernetes.io/hostname": "node3"}}},
			},
			pod:                st.MakePod().Name("test-prefilter").UID("test-prefilter").Obj(),
			wantNodes:          sets.New("node2", "node3"),
			wantEvaluatedNodes: ptr.To[int32](3),
		},
		{
			name: "test all prescore plugins return skip",
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterFilterPlugin("TrueFilter", tf.NewTrueFilterPlugin),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
				tf.RegisterPluginAsExtensions("FakePreScoreAndScorePlugin", tf.NewFakePreScoreAndScorePlugin("FakePreScoreAndScorePlugin", 0,
					fwk.NewStatus(fwk.Skip, "fake skip"),
					fwk.NewStatus(fwk.Error, "this score function shouldn't be executed because this plugin returned Skip in the PreScore"),
				), "PreScore", "Score"),
			},
			nodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "node1", Labels: map[string]string{"kubernetes.io/hostname": "node1"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "node2", Labels: map[string]string{"kubernetes.io/hostname": "node2"}}},
			},
			pod:       st.MakePod().Name("ignore").UID("ignore").Obj(),
			wantNodes: sets.New("node1", "node2"),
		},
		{
			name: "test without score plugin no extra nodes are evaluated",
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterFilterPlugin("TrueFilter", tf.NewTrueFilterPlugin),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			},
			nodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "node1", Labels: map[string]string{"kubernetes.io/hostname": "node1"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "node2", Labels: map[string]string{"kubernetes.io/hostname": "node2"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "node3", Labels: map[string]string{"kubernetes.io/hostname": "node3"}}},
			},
			pod:                st.MakePod().Name("pod1").UID("pod1").Obj(),
			wantNodes:          sets.New("node1", "node2", "node3"),
			wantEvaluatedNodes: ptr.To[int32](1),
		},
		{
			name: "test no score plugin, prefilter plugin returning 2 nodes",
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterPreFilterPlugin(
					"FakePreFilter",
					tf.NewFakePreFilterPlugin("FakePreFilter", &fwk.PreFilterResult{NodeNames: sets.New("node1", "node2")}, nil),
				),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			},
			nodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "node1", Labels: map[string]string{"kubernetes.io/hostname": "node1"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "node2", Labels: map[string]string{"kubernetes.io/hostname": "node2"}}},
				{ObjectMeta: metav1.ObjectMeta{Name: "node3", Labels: map[string]string{"kubernetes.io/hostname": "node3"}}},
			},
			pod:       st.MakePod().Name("test-prefilter").UID("test-prefilter").Obj(),
			wantNodes: sets.New("node1", "node2"),
			// since this case has no score plugin, we'll only try to find one node in Filter stage
			wantEvaluatedNodes: ptr.To[int32](1),
		},
		{
			name: "test prefilter plugin returned an invalid node",
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterPreFilterPlugin(
					"FakePreFilter",
					tf.NewFakePreFilterPlugin("FakePreFilter", &fwk.PreFilterResult{
						NodeNames: sets.New("invalid-node"),
					}, nil),
				),
				tf.RegisterFilterPlugin("TrueFilter", tf.NewTrueFilterPlugin),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			},
			nodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "1", Labels: map[string]string{"kubernetes.io/hostname": "1"}}}, {ObjectMeta: metav1.ObjectMeta{Name: "2", Labels: map[string]string{"kubernetes.io/hostname": "2"}}},
			},
			pod:       st.MakePod().Name("test-prefilter").UID("test-prefilter").Obj(),
			wantNodes: nil,
			wErr: &framework.FitError{
				Pod:         st.MakePod().Name("test-prefilter").UID("test-prefilter").Obj(),
				NumAllNodes: 2,
				Diagnosis: framework.Diagnosis{
					NodeToStatus:         framework.NewNodeToStatus(make(map[string]*fwk.Status), fwk.NewStatus(fwk.UnschedulableAndUnresolvable, "node(s) didn't satisfy plugin(s) [FakePreFilter]")),
					UnschedulablePlugins: sets.New("FakePreFilter"),
				},
			},
		},
		{
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterPreFilterPlugin(volumebinding.Name, frameworkruntime.FactoryAdapter(fts, volumebinding.New)),
				tf.RegisterFilterPlugin("TrueFilter", tf.NewTrueFilterPlugin),
				tf.RegisterScorePlugin("EqualPrioritizerPlugin", tf.NewEqualPrioritizerPlugin(), 1),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			},
			nodes: []*v1.Node{
				{ObjectMeta: metav1.ObjectMeta{Name: "node1", Labels: map[string]string{"kubernetes.io/hostname": "host1"}}},
			},
			pvcs: []v1.PersistentVolumeClaim{
				{
					ObjectMeta: metav1.ObjectMeta{Name: "PVC1", UID: types.UID("PVC1"), Namespace: v1.NamespaceDefault},
					Spec:       v1.PersistentVolumeClaimSpec{VolumeName: "PV1"},
				},
			},
			pvs: []v1.PersistentVolume{
				{
					ObjectMeta: metav1.ObjectMeta{Name: "PV1", UID: types.UID("PV1")},
					Spec: v1.PersistentVolumeSpec{
						NodeAffinity: &v1.VolumeNodeAffinity{
							Required: &v1.NodeSelector{
								NodeSelectorTerms: []v1.NodeSelectorTerm{
									{
										MatchExpressions: []v1.NodeSelectorRequirement{
											{
												Key:      "kubernetes.io/hostname",
												Operator: v1.NodeSelectorOpIn,
												Values:   []string{"host1"},
											},
										},
									},
								},
							},
						},
					},
				},
			},
			pod:       st.MakePod().Name("pod1").UID("pod1").Namespace(v1.NamespaceDefault).PVC("PVC1").Obj(),
			wantNodes: sets.New("node1"),
			name:      "hostname and nodename of the node do not match",
			wErr:      nil,
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			logger, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			cache := internalcache.New(ctx, nil, false, false)
			for _, pod := range test.pods {
				cache.AddPod(logger, pod)
			}
			var nodes []*v1.Node
			for _, node := range test.nodes {
				nodes = append(nodes, node)
				cache.AddNode(logger, node)
			}

			cs := clientsetfake.NewClientset()
			informerFactory := informers.NewSharedInformerFactory(cs, 0)
			for _, pvc := range test.pvcs {
				metav1.SetMetaDataAnnotation(&pvc.ObjectMeta, volume.AnnBindCompleted, "true")
				cs.CoreV1().PersistentVolumeClaims(pvc.Namespace).Create(ctx, &pvc, metav1.CreateOptions{})
			}
			for _, pv := range test.pvs {
				_, _ = cs.CoreV1().PersistentVolumes().Create(ctx, &pv, metav1.CreateOptions{})
			}
			snapshot := internalcache.NewSnapshot(test.pods, nodes)
			var extenders []fwk.Extender
			for ii := range test.extenders {
				extenders = append(extenders, &test.extenders[ii])
			}
			schedFramework, err := tf.NewFramework(
				ctx,
				test.registerPlugins, "",
				frameworkruntime.WithSnapshotSharedLister(snapshot),
				frameworkruntime.WithInformerFactory(informerFactory),
				frameworkruntime.WithPodNominator(internalqueue.NewSchedulingQueue(nil, informerFactory)),
				frameworkruntime.WithExtenders(extenders),
			)
			if err != nil {
				t.Fatal(err)
			}

			sched := &Scheduler{
				Cache:            cache,
				nodeInfoSnapshot: snapshot,
			}
			initTestAlgorithm(t, sched)
			sched.applyDefaultHandlers()

			informerFactory.StartWithContext(ctx)
			informerFactory.WaitForCacheSyncWithContext(ctx)

			podInfo := queuedPodInfoForPod(test.pod)
			result, err := sched.SchedulePod(ctx, schedFramework, framework.NewCycleState(), podInfo)
			if err != test.wErr {
				gotFitErr, gotOK := err.(*framework.FitError)
				wantFitErr, wantOK := test.wErr.(*framework.FitError)
				if gotOK != wantOK {
					t.Errorf("Expected err to be FitError: %v, but got %v (error: %v)", wantOK, gotOK, err)
				} else if gotOK {
					if diff := cmp.Diff(wantFitErr, gotFitErr, schedulerCmpOpts...); diff != "" {
						t.Errorf("Unexpected fitErr for map (-want, +got):\n%s", diff)
					}
					if diff := nodeToStatusDiff(wantFitErr.Diagnosis.NodeToStatus, gotFitErr.Diagnosis.NodeToStatus); diff != "" {
						t.Errorf("Unexpected nodeToStatus within fitErr for map: (-want, +got):\n%s", diff)
					}
				}
			}
			if test.wantNodes != nil && !test.wantNodes.Has(result.SuggestedHost) {
				t.Errorf("Expected: %s, got: %s", test.wantNodes, result.SuggestedHost)
			}
			wantEvaluatedNodes := len(test.nodes)
			if test.wantEvaluatedNodes != nil {
				wantEvaluatedNodes = int(*test.wantEvaluatedNodes)
			}
			if test.wErr == nil && wantEvaluatedNodes != result.EvaluatedNodes {
				t.Errorf("Expected EvaluatedNodes: %d, got: %d", wantEvaluatedNodes, result.EvaluatedNodes)
			}
		})
	}
}

func TestFindFitAllError(t *testing.T) {
	_, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	nodes := makeNodeList([]string{"3", "2", "1"})
	scheduler := makeScheduler(ctx, nodes)

	schedFramework, err := tf.NewFramework(
		ctx,
		[]tf.RegisterPluginFunc{
			tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
			tf.RegisterFilterPlugin("TrueFilter", tf.NewTrueFilterPlugin),
			tf.RegisterFilterPlugin("MatchFilter", tf.NewMatchFilterPlugin),
			tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
		},
		"",
		frameworkruntime.WithPodNominator(internalqueue.NewTestQueue(ctx, nil)),
		frameworkruntime.WithSnapshotSharedLister(scheduler.nodeInfoSnapshot),
	)
	if err != nil {
		t.Fatal(err)
	}

	podInfo := queuedPodInfoForPod(&v1.Pod{})
	_, diagnosis, _, err := scheduler.algorithm.findNodesThatFitPod(ctx, schedFramework, framework.NewCycleState(), podInfo)
	if err != nil {
		t.Errorf("unexpected error: %v", err)
	}

	expected := &framework.Diagnosis{
		NodeToStatus: framework.NewNodeToStatus(map[string]*fwk.Status{
			"1": fwk.NewStatus(fwk.Unschedulable, tf.ErrReasonFake).WithPlugin("MatchFilter"),
			"2": fwk.NewStatus(fwk.Unschedulable, tf.ErrReasonFake).WithPlugin("MatchFilter"),
			"3": fwk.NewStatus(fwk.Unschedulable, tf.ErrReasonFake).WithPlugin("MatchFilter"),
		}, fwk.NewStatus(fwk.UnschedulableAndUnresolvable)),
		UnschedulablePlugins: sets.New("MatchFilter"),
	}
	if diff := cmp.Diff(expected, diagnosis, schedulerCmpOpts...); diff != "" {
		t.Errorf("Unexpected diagnosis (-want, +got):\n%s", diff)
	}
	if diff := nodeToStatusDiff(expected.NodeToStatus, diagnosis.NodeToStatus); diff != "" {
		t.Errorf("Unexpected nodeToStatus within diagnosis: (-want, +got):\n%s", diff)
	}
}

func TestFindFitSomeError(t *testing.T) {
	_, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	nodes := makeNodeList([]string{"3", "2", "1"})
	scheduler := makeScheduler(ctx, nodes)

	fwk, err := tf.NewFramework(
		ctx,
		[]tf.RegisterPluginFunc{
			tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
			tf.RegisterFilterPlugin("TrueFilter", tf.NewTrueFilterPlugin),
			tf.RegisterFilterPlugin("MatchFilter", tf.NewMatchFilterPlugin),
			tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
		},
		"",
		frameworkruntime.WithPodNominator(internalqueue.NewTestQueue(ctx, nil)),
		frameworkruntime.WithSnapshotSharedLister(scheduler.nodeInfoSnapshot),
	)
	if err != nil {
		t.Fatal(err)
	}

	pod := st.MakePod().Name("1").UID("1").Obj()
	podInfo := queuedPodInfoForPod(pod)
	_, diagnosis, _, err := scheduler.algorithm.findNodesThatFitPod(ctx, fwk, framework.NewCycleState(), podInfo)
	if err != nil {
		t.Errorf("unexpected error: %v", err)
	}

	if diagnosis.NodeToStatus.Len() != len(nodes)-1 {
		t.Errorf("unexpected failed status map: %v", diagnosis.NodeToStatus)
	}

	if diff := cmp.Diff(sets.New("MatchFilter"), diagnosis.UnschedulablePlugins); diff != "" {
		t.Errorf("Unexpected unschedulablePlugins: (-want, +got):\n%s", diff)
	}

	for _, node := range nodes {
		if node.Name == pod.Name {
			continue
		}
		t.Run(node.Name, func(t *testing.T) {
			status := diagnosis.NodeToStatus.Get(node.Name)
			reasons := status.Reasons()
			if len(reasons) != 1 || reasons[0] != tf.ErrReasonFake {
				t.Errorf("unexpected failures: %v", reasons)
			}
		})
	}
}

func TestFindFitPredicateCallCounts(t *testing.T) {
	tests := []struct {
		name          string
		pod           *v1.Pod
		expectedCount int32
	}{
		{
			name:          "nominated pods have lower priority, predicate is called once",
			pod:           st.MakePod().Name("1").UID("1").Priority(highPriority).Obj(),
			expectedCount: 1,
		},
		{
			name:          "nominated pods have higher priority, predicate is called twice",
			pod:           st.MakePod().Name("1").UID("1").Priority(lowPriority).Obj(),
			expectedCount: 2,
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			nodes := makeNodeList([]string{"1"})

			plugin := tf.FakeFilterPlugin{}
			registerFakeFilterFunc := tf.RegisterFilterPlugin(
				"FakeFilter",
				func(_ context.Context, _ runtime.Object, fh fwk.Handle) (fwk.Plugin, error) {
					return &plugin, nil
				},
			)
			registerPlugins := []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				registerFakeFilterFunc,
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			}
			logger, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			informerFactory := informers.NewSharedInformerFactory(clientsetfake.NewClientset(), 0)
			podInformer := informerFactory.Core().V1().Pods().Informer()
			err := podInformer.GetStore().Add(test.pod)
			if err != nil {
				t.Fatalf("Error adding pod to podInformer: %s", err)
			}
			scheduler := makeScheduler(ctx, nodes)
			if err := scheduler.Cache.UpdateSnapshot(logger, scheduler.nodeInfoSnapshot); err != nil {
				t.Fatal(err)
			}
			schedFramework, err := tf.NewFramework(
				ctx,
				registerPlugins, "",
				frameworkruntime.WithPodNominator(internalqueue.NewSchedulingQueue(nil, informerFactory)),
				frameworkruntime.WithSnapshotSharedLister(scheduler.nodeInfoSnapshot),
			)
			if err != nil {
				t.Fatal(err)
			}

			podinfo, err := framework.NewPodInfo(st.MakePod().UID("nominated").Priority(midPriority).Obj())
			if err != nil {
				t.Fatal(err)
			}
			err = podInformer.GetStore().Add(podinfo.Pod)
			if err != nil {
				t.Fatalf("Error adding nominated pod to podInformer: %s", err)
			}
			schedFramework.AddNominatedPod(logger, podinfo, &fwk.NominatingInfo{NominatingMode: fwk.ModeOverride, NominatedNodeName: "1"})

			podInfo := queuedPodInfoForPod(test.pod)
			_, _, _, err = scheduler.algorithm.findNodesThatFitPod(ctx, schedFramework, framework.NewCycleState(), podInfo)
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if test.expectedCount != plugin.NumFilterCalled {
				t.Errorf("predicate was called %d times, expected is %d", plugin.NumFilterCalled, test.expectedCount)
			}
		})
	}
}

func Test_prioritizeNodes(t *testing.T) {
	imageStatus1 := []v1.ContainerImage{
		{
			Names: []string{
				"gcr.io/40:latest",
				"gcr.io/40:v1",
			},
			SizeBytes: int64(80 * mb),
		},
		{
			Names: []string{
				"gcr.io/300:latest",
				"gcr.io/300:v1",
			},
			SizeBytes: int64(300 * mb),
		},
	}

	imageStatus2 := []v1.ContainerImage{
		{
			Names: []string{
				"gcr.io/300:latest",
			},
			SizeBytes: int64(300 * mb),
		},
		{
			Names: []string{
				"gcr.io/40:latest",
				"gcr.io/40:v1",
			},
			SizeBytes: int64(80 * mb),
		},
	}

	imageStatus3 := []v1.ContainerImage{
		{
			Names: []string{
				"gcr.io/600:latest",
			},
			SizeBytes: int64(600 * mb),
		},
		{
			Names: []string{
				"gcr.io/40:latest",
			},
			SizeBytes: int64(80 * mb),
		},
		{
			Names: []string{
				"gcr.io/900:latest",
			},
			SizeBytes: int64(900 * mb),
		},
	}
	tests := []struct {
		name                           string
		pod                            *v1.Pod
		enableDeferredResizePreemption bool
		pods                           []*v1.Pod
		nodes                          []*v1.Node
		pluginRegistrations            []tf.RegisterPluginFunc
		extenders                      []tf.FakeExtender
		want                           []fwk.NodePluginScores
	}{
		{
			name:  "the score from all plugins should be recorded in PluginToNodeScores",
			pod:   &v1.Pod{},
			nodes: []*v1.Node{makeNode("node1", 1000, schedutil.DefaultMemoryRequest*10), makeNode("node2", 1000, schedutil.DefaultMemoryRequest*10)},
			pluginRegistrations: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterScorePlugin(noderesources.BalancedAllocationName, frameworkruntime.FactoryAdapter(feature.Features{}, noderesources.NewBalancedAllocation), 1),
				tf.RegisterScorePlugin("Node2Prioritizer", tf.NewNode2PrioritizerPlugin(), 1),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			},
			extenders: nil,
			want: []fwk.NodePluginScores{
				{
					Name: "node1",
					RawScores: []fwk.PluginScore{
						{
							Name:  "NodeResourcesBalancedAllocation",
							Score: 0,
						},
						{
							Name:  "Node2Prioritizer",
							Score: 10,
						},
					},
					Scores: []fwk.PluginScore{
						{
							Name:  "Node2Prioritizer",
							Score: 10,
						},
						{
							Name:  "NodeResourcesBalancedAllocation",
							Score: 0,
						},
					},
					TotalScore: 10,
				},
				{
					Name: "node2",
					RawScores: []fwk.PluginScore{
						{
							Name:  "NodeResourcesBalancedAllocation",
							Score: 0,
						},
						{
							Name:  "Node2Prioritizer",
							Score: 100,
						},
					},
					Scores: []fwk.PluginScore{
						{
							Name:  "Node2Prioritizer",
							Score: 100,
						},
						{
							Name:  "NodeResourcesBalancedAllocation",
							Score: 0,
						},
					},
					TotalScore: 100,
				},
			},
		},
		{
			name:  "the score from extender should also be recorded in PluginToNodeScores with plugin scores",
			pod:   &v1.Pod{},
			nodes: []*v1.Node{makeNode("node1", 1000, schedutil.DefaultMemoryRequest*10), makeNode("node2", 1000, schedutil.DefaultMemoryRequest*10)},
			pluginRegistrations: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterScorePlugin(noderesources.BalancedAllocationName, frameworkruntime.FactoryAdapter(feature.Features{}, noderesources.NewBalancedAllocation), 1),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			},
			extenders: []tf.FakeExtender{
				{
					ExtenderName: "FakeExtender1",
					Weight:       1,
					Prioritizers: []tf.PriorityConfig{
						{
							Weight:   3,
							Function: tf.Node1PrioritizerExtender,
						},
					},
				},
				{
					ExtenderName: "FakeExtender2",
					Weight:       1,
					Prioritizers: []tf.PriorityConfig{
						{
							Weight:   2,
							Function: tf.Node2PrioritizerExtender,
						},
					},
				},
			},
			want: []fwk.NodePluginScores{
				{
					Name: "node1",
					RawScores: []fwk.PluginScore{
						{
							Name:  "NodeResourcesBalancedAllocation",
							Score: 0,
						},
					},
					Scores: []fwk.PluginScore{
						{
							Name:  "FakeExtender1",
							Score: 300,
						},
						{
							Name:  "FakeExtender2",
							Score: 20,
						},
						{
							Name:  "NodeResourcesBalancedAllocation",
							Score: 0,
						},
					},
					TotalScore: 320,
				},
				{
					Name: "node2",
					RawScores: []fwk.PluginScore{
						{
							Name:  "NodeResourcesBalancedAllocation",
							Score: 0,
						},
					},
					Scores: []fwk.PluginScore{
						{
							Name:  "FakeExtender1",
							Score: 30,
						},
						{
							Name:  "FakeExtender2",
							Score: 200,
						},
						{
							Name:  "NodeResourcesBalancedAllocation",
							Score: 0,
						},
					},
					TotalScore: 230,
				},
			},
		},
		{
			name:  "plugin which returned skip in preScore shouldn't be executed in the score phase",
			pod:   &v1.Pod{},
			nodes: []*v1.Node{makeNode("node1", 1000, schedutil.DefaultMemoryRequest*10), makeNode("node2", 1000, schedutil.DefaultMemoryRequest*10)},
			pluginRegistrations: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterScorePlugin(noderesources.BalancedAllocationName, frameworkruntime.FactoryAdapter(feature.Features{}, noderesources.NewBalancedAllocation), 1),
				tf.RegisterScorePlugin("Node2Prioritizer", tf.NewNode2PrioritizerPlugin(), 1),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
				tf.RegisterPluginAsExtensions("FakePreScoreAndScorePlugin", tf.NewFakePreScoreAndScorePlugin("FakePreScoreAndScorePlugin", 0,
					fwk.NewStatus(fwk.Skip, "fake skip"),
					fwk.NewStatus(fwk.Error, "this score function shouldn't be executed because this plugin returned Skip in the PreScore"),
				), "PreScore", "Score"),
			},
			extenders: nil,
			want: []fwk.NodePluginScores{
				{
					Name: "node1",
					RawScores: []fwk.PluginScore{
						{
							Name:  "NodeResourcesBalancedAllocation",
							Score: 0,
						},
						{
							Name:  "Node2Prioritizer",
							Score: 10,
						},
					},
					Scores: []fwk.PluginScore{
						{
							Name:  "Node2Prioritizer",
							Score: 10,
						},
						{
							Name:  "NodeResourcesBalancedAllocation",
							Score: 0,
						},
					},
					TotalScore: 10,
				},
				{
					Name: "node2",
					RawScores: []fwk.PluginScore{
						{
							Name:  "NodeResourcesBalancedAllocation",
							Score: 0,
						},
						{
							Name:  "Node2Prioritizer",
							Score: 100,
						},
					},
					Scores: []fwk.PluginScore{
						{
							Name:  "Node2Prioritizer",
							Score: 100,
						},
						{
							Name:  "NodeResourcesBalancedAllocation",
							Score: 0,
						},
					},
					TotalScore: 100,
				},
			},
		},
		{
			name:  "all score plugins are skipped",
			pod:   &v1.Pod{},
			nodes: []*v1.Node{makeNode("node1", 1000, schedutil.DefaultMemoryRequest*10), makeNode("node2", 1000, schedutil.DefaultMemoryRequest*10)},
			pluginRegistrations: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
				tf.RegisterPluginAsExtensions("FakePreScoreAndScorePlugin", tf.NewFakePreScoreAndScorePlugin("FakePreScoreAndScorePlugin", 0,
					fwk.NewStatus(fwk.Skip, "fake skip"),
					fwk.NewStatus(fwk.Error, "this score function shouldn't be executed because this plugin returned Skip in the PreScore"),
				), "PreScore", "Score"),
			},
			extenders: nil,
			want: []fwk.NodePluginScores{
				{Name: "node1", RawScores: []fwk.PluginScore{}, Scores: []fwk.PluginScore{}},
				{Name: "node2", RawScores: []fwk.PluginScore{}, Scores: []fwk.PluginScore{}},
			},
		},
		{
			name: "the score from Image Locality plugin with image in all nodes",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Image: "gcr.io/40",
						},
					},
				},
			},
			nodes: []*v1.Node{
				makeNode("node1", 1000, schedutil.DefaultMemoryRequest*10, imageStatus1...),
				makeNode("node2", 1000, schedutil.DefaultMemoryRequest*10, imageStatus2...),
				makeNode("node3", 1000, schedutil.DefaultMemoryRequest*10, imageStatus3...),
			},
			pluginRegistrations: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterScorePlugin(imagelocality.Name, imagelocality.New, 1),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			},
			extenders: nil,
			want: []fwk.NodePluginScores{
				{
					Name: "node1",
					RawScores: []fwk.PluginScore{
						{
							Name:  "ImageLocality",
							Score: 5,
						},
					},
					Scores: []fwk.PluginScore{
						{
							Name:  "ImageLocality",
							Score: 5,
						},
					},
					TotalScore: 5,
				},
				{
					Name: "node2",
					RawScores: []fwk.PluginScore{
						{
							Name:  "ImageLocality",
							Score: 5,
						},
					},
					Scores: []fwk.PluginScore{
						{
							Name:  "ImageLocality",
							Score: 5,
						},
					},
					TotalScore: 5,
				},
				{
					Name: "node3",
					RawScores: []fwk.PluginScore{
						{
							Name:  "ImageLocality",
							Score: 5,
						},
					},
					Scores: []fwk.PluginScore{
						{
							Name:  "ImageLocality",
							Score: 5,
						},
					},
					TotalScore: 5,
				},
			},
		},
		{
			name: "the score from Image Locality plugin with image in partial nodes",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Image: "gcr.io/300",
						},
					},
				},
			},
			nodes: []*v1.Node{makeNode("node1", 1000, schedutil.DefaultMemoryRequest*10, imageStatus1...),
				makeNode("node2", 1000, schedutil.DefaultMemoryRequest*10, imageStatus2...),
				makeNode("node3", 1000, schedutil.DefaultMemoryRequest*10, imageStatus3...),
			},
			pluginRegistrations: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterScorePlugin(imagelocality.Name, imagelocality.New, 1),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			},
			extenders: nil,
			want: []fwk.NodePluginScores{
				{
					Name: "node1",
					RawScores: []fwk.PluginScore{
						{
							Name:  "ImageLocality",
							Score: 18,
						},
					},
					Scores: []fwk.PluginScore{
						{
							Name:  "ImageLocality",
							Score: 18,
						},
					},
					TotalScore: 18,
				},
				{
					Name: "node2",
					RawScores: []fwk.PluginScore{
						{
							Name:  "ImageLocality",
							Score: 18,
						},
					},
					Scores: []fwk.PluginScore{
						{
							Name:  "ImageLocality",
							Score: 18,
						},
					},
					TotalScore: 18,
				},
				{
					Name: "node3",
					RawScores: []fwk.PluginScore{
						{
							Name:  "ImageLocality",
							Score: 0,
						},
					},
					Scores: []fwk.PluginScore{
						{
							Name:  "ImageLocality",
							Score: 0,
						},
					},
					TotalScore: 0,
				},
			},
		},
		{
			name:                           "extender prioritizer is skipped for deferred resize pod",
			pod:                            st.MakePod().Node("node1").Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj(),
			enableDeferredResizePreemption: true,
			nodes:                          []*v1.Node{makeNode("node1", 1000, schedutil.DefaultMemoryRequest*10), makeNode("node2", 1000, schedutil.DefaultMemoryRequest*10)},
			pluginRegistrations: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterScorePlugin(noderesources.BalancedAllocationName, frameworkruntime.FactoryAdapter(feature.Features{}, noderesources.NewBalancedAllocation), 1),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			},
			extenders: []tf.FakeExtender{
				{
					ExtenderName: "FakeExtender1",
					Weight:       1,
					Prioritizers: []tf.PriorityConfig{
						{
							Weight:   3,
							Function: tf.Node1PrioritizerExtender,
						},
					},
				},
			},
			want: []fwk.NodePluginScores{
				{Name: "node1", RawScores: []fwk.PluginScore{}, Scores: []fwk.PluginScore{}},
				{Name: "node2", RawScores: []fwk.PluginScore{}, Scores: []fwk.PluginScore{}},
			},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			if test.enableDeferredResizePreemption {
				featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodVerticalScalingSchedulerPreemption, true)
			}
			client := clientsetfake.NewClientset()
			informerFactory := informers.NewSharedInformerFactory(client, 0)

			_, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			cache := internalcache.New(ctx, nil, false, false)
			for _, node := range test.nodes {
				cache.AddNode(klog.FromContext(ctx), node)
			}
			snapshot := internalcache.NewEmptySnapshot()
			if err := cache.UpdateSnapshot(klog.FromContext(ctx), snapshot); err != nil {
				t.Fatal(err)
			}
			var extenders []fwk.Extender
			for ii := range test.extenders {
				extenders = append(extenders, &test.extenders[ii])
			}
			schedFramework, err := tf.NewFramework(
				ctx,
				test.pluginRegistrations, "",
				frameworkruntime.WithInformerFactory(informerFactory),
				frameworkruntime.WithSnapshotSharedLister(snapshot),
				frameworkruntime.WithClientSet(client),
				frameworkruntime.WithPodNominator(internalqueue.NewSchedulingQueue(nil, informerFactory)),
				frameworkruntime.WithExtenders(extenders),
			)
			if err != nil {
				t.Fatalf("error creating framework: %+v", err)
			}

			state := framework.NewCycleState()
			nodeInfos, err := snapshot.NodeInfos().List()
			if err != nil {
				t.Fatalf("failed to list node from snapshot: %v", err)
			}
			rankedNodes := make([]framework.NodeWithRank, len(nodeInfos))
			for i, n := range nodeInfos {
				rankedNodes[i] = framework.NodeWithRank{NodeInfo: n}
			}
			nodesscores, err := prioritizeNodes(ctx, schedFramework, state, test.pod, rankedNodes)
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			for i := range nodesscores {
				nodesscores[i].Randomizer = 0
			}
			for i := range nodesscores {
				sort.Slice(nodesscores[i].Scores, func(j, k int) bool {
					return nodesscores[i].Scores[j].Name < nodesscores[i].Scores[k].Name
				})
			}

			if diff := cmp.Diff(test.want, nodesscores); diff != "" {
				t.Errorf("returned nodes scores (-want,+got):\n%s", diff)
			}
		})
	}
}

type fakeMapScorePlugin struct {
	name   string
	scores map[string]int64
}

func (pl *fakeMapScorePlugin) Name() string {
	return pl.name
}

func (pl *fakeMapScorePlugin) Score(_ context.Context, _ fwk.CycleState, _ *v1.Pod, nodeInfo fwk.NodeInfo) (int64, *fwk.Status) {
	return pl.scores[nodeInfo.Node().Name], nil
}

func (pl *fakeMapScorePlugin) ScoreExtensions() fwk.ScoreExtensions {
	return nil
}

// Verify that scores with identical TotalScore receive unique Randomizer tiebreaker
// values across successive scheduling cycles so that node selection is non-deterministic.
func Test_prioritizeNodes_TieBreaker(t *testing.T) {
	nodes := []*v1.Node{
		makeNode("node1", 1000, schedutil.DefaultMemoryRequest*10),
		makeNode("node2", 1000, schedutil.DefaultMemoryRequest*10),
		makeNode("node3", 1000, schedutil.DefaultMemoryRequest*10),
		makeNode("node4", 1000, schedutil.DefaultMemoryRequest*10),
		makeNode("node5", 1000, schedutil.DefaultMemoryRequest*10),
	}

	tests := []struct {
		name           string
		pluginScores   map[string]int64
		extenderScores map[string]int64
	}{
		{
			name:           "no score plugins or extenders",
			pluginScores:   nil,
			extenderScores: nil,
		},
		{
			name:         "score plugins only",
			pluginScores: map[string]int64{"node1": 10, "node2": 10, "node3": 10, "node4": 10, "node5": 10},
		},
		{
			name:           "extenders only",
			extenderScores: map[string]int64{"node1": 10, "node2": 10, "node3": 10, "node4": 10, "node5": 10},
		},
		{
			name: "tiebreaker between plugin and extender with complementary scores",
			pluginScores: map[string]int64{
				"node1": fwk.MaxScore,
				"node2": fwk.MaxScore * 4 / 5,
				"node3": fwk.MaxScore * 3 / 5,
				"node4": fwk.MaxScore * 1 / 5,
				"node5": 0,
			},
			extenderScores: map[string]int64{
				"node1": 0,
				"node2": extenderv1.MaxExtenderPriority * 1 / 5,
				"node3": extenderv1.MaxExtenderPriority * 2 / 5,
				"node4": extenderv1.MaxExtenderPriority * 4 / 5,
				"node5": extenderv1.MaxExtenderPriority,
			},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			client := clientsetfake.NewClientset()
			informerFactory := informers.NewSharedInformerFactory(client, 0)
			_, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			cache := internalcache.New(ctx, nil, false, false)
			for _, node := range nodes {
				cache.AddNode(klog.FromContext(ctx), node)
			}
			snapshot := internalcache.NewEmptySnapshot()
			if err := cache.UpdateSnapshot(klog.FromContext(ctx), snapshot); err != nil {
				t.Fatal(err)
			}

			pluginRegistrations := []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			}
			if test.pluginScores != nil {
				const pluginName = "FakeScorePlugin"
				pluginRegistrations = append(pluginRegistrations, tf.RegisterScorePlugin(
					pluginName,
					func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
						return &fakeMapScorePlugin{name: pluginName, scores: test.pluginScores}, nil
					},
					1,
				))
			}
			var extenders []fwk.Extender
			if test.extenderScores != nil {
				extenders = append(extenders, &tf.FakeExtender{
					ExtenderName: "FakeExtender",
					Weight:       1,
					Prioritizers: []tf.PriorityConfig{
						{
							Weight: 1,
							Function: func(_ *v1.Pod, nodes []fwk.NodeInfo) (*fwk.NodeScoreList, error) {
								result := fwk.NodeScoreList{}
								for _, node := range nodes {
									result = append(result, fwk.NodeScore{Name: node.Node().Name, Score: test.extenderScores[node.Node().Name]})
								}
								return &result, nil
							},
						},
					},
				})
			}

			schedFramework, err := tf.NewFramework(
				ctx,
				pluginRegistrations, "",
				frameworkruntime.WithInformerFactory(informerFactory),
				frameworkruntime.WithSnapshotSharedLister(snapshot),
				frameworkruntime.WithClientSet(client),
				frameworkruntime.WithExtenders(extenders),
				frameworkruntime.WithPodNominator(internalqueue.NewSchedulingQueue(nil, informerFactory)),
			)
			if err != nil {
				t.Fatalf("error creating framework: %+v", err)
			}

			nodeInfos, err := snapshot.NodeInfos().List()
			if err != nil {
				t.Fatalf("failed to list node from snapshot: %v", err)
			}
			rankedNodes := make([]framework.NodeWithRank, len(nodeInfos))
			for i, n := range nodeInfos {
				rankedNodes[i] = framework.NodeWithRank{NodeInfo: n}
			}
			selectedNodes := sets.New[string]()
			// Up to 100 iterations reduces the chance of coincidental tiebreaker repetition across 5 nodes to under (1/5)^99.
			for range 100 {
				scores, err := prioritizeNodes(ctx, schedFramework, framework.NewCycleState(), &v1.Pod{}, rankedNodes)
				if err != nil {
					t.Fatalf("unexpected error: %v", err)
				}
				h := framework.NewSortedScoredNodes(scores)
				selectedNodes.Insert(h.Pop().Name)
				if selectedNodes.Len() > 1 {
					break
				}
			}
			if selectedNodes.Len() <= 1 {
				t.Errorf("expected randomizer to select different nodes across iterations due to tiebreaking, but only selected: %v", selectedNodes)
			}
		})
	}
}

var lowPriority, midPriority, highPriority = int32(0), int32(100), int32(1000)

func TestNumFeasibleNodesToFind(t *testing.T) {
	tests := []struct {
		name              string
		globalPercentage  int32
		profilePercentage *int32
		numAllNodes       int32
		wantNumNodes      int32
	}{
		{
			name:         "not set percentageOfNodesToScore and nodes number not more than 50",
			numAllNodes:  10,
			wantNumNodes: 10,
		},
		{
			name:              "set profile percentageOfNodesToScore and nodes number not more than 50",
			profilePercentage: ptr.To[int32](40),
			numAllNodes:       10,
			wantNumNodes:      10,
		},
		{
			name:         "not set percentageOfNodesToScore and nodes number more than 50",
			numAllNodes:  1000,
			wantNumNodes: 420,
		},
		{
			name:              "set profile percentageOfNodesToScore and nodes number more than 50",
			profilePercentage: ptr.To[int32](40),
			numAllNodes:       1000,
			wantNumNodes:      400,
		},
		{
			name:              "set global and profile percentageOfNodesToScore and nodes number more than 50",
			globalPercentage:  100,
			profilePercentage: ptr.To[int32](40),
			numAllNodes:       1000,
			wantNumNodes:      400,
		},
		{
			name:             "set global percentageOfNodesToScore and nodes number more than 50",
			globalPercentage: 40,
			numAllNodes:      1000,
			wantNumNodes:     400,
		},
		{
			name:         "not set profile percentageOfNodesToScore and nodes number more than 50*125",
			numAllNodes:  6000,
			wantNumNodes: 300,
		},
		{
			name:              "set profile percentageOfNodesToScore and nodes number more than 50*125",
			profilePercentage: ptr.To[int32](40),
			numAllNodes:       6000,
			wantNumNodes:      2400,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			alg := &SchedulingAlgorithm{percentageOfNodesToScore: tt.globalPercentage}
			if gotNumNodes := alg.numFeasibleNodesToFind(tt.profilePercentage, tt.numAllNodes); gotNumNodes != tt.wantNumNodes {
				t.Errorf("SchedulingAlgorithm.numFeasibleNodesToFind() = %v, want %v", gotNumNodes, tt.wantNumNodes)
			}
		})
	}
}

func TestFairEvaluationForNodes(t *testing.T) {
	numAllNodes := 500
	nodeNames := make([]string, 0, numAllNodes)
	for i := 0; i < numAllNodes; i++ {
		nodeNames = append(nodeNames, strconv.Itoa(i))
	}
	nodes := makeNodeList(nodeNames)
	_, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	sched := makeScheduler(ctx, nodes)

	fwk, err := tf.NewFramework(
		ctx,
		[]tf.RegisterPluginFunc{
			tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
			tf.RegisterFilterPlugin("TrueFilter", tf.NewTrueFilterPlugin),
			tf.RegisterScorePlugin("EqualPrioritizerPlugin", tf.NewEqualPrioritizerPlugin(), 1),
			tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
		},
		"",
		frameworkruntime.WithPodNominator(internalqueue.NewTestQueue(ctx, nil)),
		frameworkruntime.WithSnapshotSharedLister(sched.nodeInfoSnapshot),
	)
	if err != nil {
		t.Fatal(err)
	}

	// To make numAllNodes % nodesToFind != 0
	sched.algorithm.percentageOfNodesToScore = 30
	nodesToFind := int(sched.algorithm.numFeasibleNodesToFind(fwk.PercentageOfNodesToScore(), int32(numAllNodes)))

	// Iterating over all nodes more than twice
	for i := 0; i < 2*(numAllNodes/nodesToFind+1); i++ {
		podInfo := queuedPodInfoForPod(&v1.Pod{})
		nodesThatFit, _, _, err := sched.algorithm.findNodesThatFitPod(ctx, fwk, framework.NewCycleState(), podInfo)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if len(nodesThatFit) != nodesToFind {
			t.Errorf("got %d nodes filtered, want %d", len(nodesThatFit), nodesToFind)
		}
		expectedNextStartNodeIndex := (i + 1) * nodesToFind % numAllNodes
		if sched.algorithm.nextStartNodeIndex != expectedNextStartNodeIndex {
			t.Errorf("got %d lastProcessedNodeIndex, want %d", sched.algorithm.nextStartNodeIndex, expectedNextStartNodeIndex)
		}

		// Interleave a FindAllNodesThatFitPod call between normal cycles and assert nextStartNodeIndex
		// advances exactly as if the findAll call never happened.
		allNodesThatFit, _, err := sched.algorithm.FindAllNodesThatFitPod(ctx, framework.NewCycleState(), fwk, podInfo)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if len(allNodesThatFit) != numAllNodes {
			t.Errorf("got %d nodes filtered, want %d", len(allNodesThatFit), numAllNodes)
		}
		if sched.algorithm.nextStartNodeIndex != expectedNextStartNodeIndex {
			t.Errorf("got %d lastProcessedNodeIndex, want %d", sched.algorithm.nextStartNodeIndex, expectedNextStartNodeIndex)
		}
	}
}

func TestPreferNominatedNodeFilterCallCounts(t *testing.T) {
	tests := []struct {
		name              string
		pod               *v1.Pod
		nodeReturnCodeMap map[string]fwk.Code
		expectedCount     int32
	}{
		{
			name:          "pod has the nominated node set, filter is called only once",
			pod:           st.MakePod().Name("p_with_nominated_node").UID("p").Priority(highPriority).NominatedNodeName("node1").Obj(),
			expectedCount: 1,
		},
		{
			name:          "pod without the nominated pod, filter is called for each node",
			pod:           st.MakePod().Name("p_without_nominated_node").UID("p").Priority(highPriority).Obj(),
			expectedCount: 3,
		},
		{
			name:              "nominated pod cannot pass the filter, filter is called for each node",
			pod:               st.MakePod().Name("p_with_nominated_node").UID("p").Priority(highPriority).NominatedNodeName("node1").Obj(),
			nodeReturnCodeMap: map[string]fwk.Code{"node1": fwk.Unschedulable},
			expectedCount:     4,
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			logger, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			// create three nodes in the cluster.
			nodes := makeNodeList([]string{"node1", "node2", "node3"})
			client := clientsetfake.NewClientset(test.pod)
			informerFactory := informers.NewSharedInformerFactory(client, 0)
			cache := internalcache.New(ctx, nil, false, false)
			for _, n := range nodes {
				cache.AddNode(logger, n)
			}
			plugin := tf.FakeFilterPlugin{FailedNodeReturnCodeMap: test.nodeReturnCodeMap}
			registerFakeFilterFunc := tf.RegisterFilterPlugin(
				"FakeFilter",
				func(_ context.Context, _ runtime.Object, fh fwk.Handle) (fwk.Plugin, error) {
					return &plugin, nil
				},
			)
			registerPlugins := []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				registerFakeFilterFunc,
				tf.RegisterScorePlugin("EqualPrioritizerPlugin", tf.NewEqualPrioritizerPlugin(), 1),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			}
			snapshot := internalcache.NewSnapshot(nil, nodes)
			fwk, err := tf.NewFramework(
				ctx,
				registerPlugins, "",
				frameworkruntime.WithClientSet(client),
				frameworkruntime.WithPodNominator(internalqueue.NewSchedulingQueue(nil, informerFactory)),
				frameworkruntime.WithSnapshotSharedLister(snapshot),
			)
			if err != nil {
				t.Fatal(err)
			}

			sched := &Scheduler{
				Cache:            cache,
				nodeInfoSnapshot: snapshot,
			}
			initTestAlgorithm(t, sched)
			sched.applyDefaultHandlers()

			podInfo := queuedPodInfoForPod(test.pod)
			_, _, _, err = sched.algorithm.findNodesThatFitPod(ctx, fwk, framework.NewCycleState(), podInfo)
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if test.expectedCount != plugin.NumFilterCalled {
				t.Errorf("predicate was called %d times, expected is %d", plugin.NumFilterCalled, test.expectedCount)
			}
		})
	}
}

func podWithID(id, desiredHost string) *v1.Pod {
	return st.MakePod().Name(id).UID(id).Node(desiredHost).SchedulerName(testSchedulerName).Obj()
}

func deletingPod(id string) *v1.Pod {
	return st.MakePod().Name(id).UID(id).Terminating().Node("").SchedulerName(testSchedulerName).Obj()
}

func podWithPort(id, desiredHost string, port int) *v1.Pod {
	pod := podWithID(id, desiredHost)
	pod.Spec.Containers = []v1.Container{
		{Name: "ctr", Ports: []v1.ContainerPort{{HostPort: int32(port)}}},
	}
	return pod
}

func podWithResources(id, desiredHost string, limits v1.ResourceList, requests v1.ResourceList) *v1.Pod {
	pod := podWithID(id, desiredHost)
	pod.Spec.Containers = []v1.Container{
		{Name: "ctr", Resources: v1.ResourceRequirements{Limits: limits, Requests: requests}},
	}
	return pod
}

func makeNodeList(nodeNames []string) []*v1.Node {
	result := make([]*v1.Node, 0, len(nodeNames))
	for _, nodeName := range nodeNames {
		result = append(result, &v1.Node{ObjectMeta: metav1.ObjectMeta{Name: nodeName}})
	}
	return result
}

// initTestAlgorithm initializes a Scheduler built as a struct literal the way New
// does: it builds the scheduling algorithm from the fields already set and points
// SchedulePod at it. Unlike applyDefaultHandlers it leaves FailureHandler alone,
// so it is safe for tests that install their own.
func initTestAlgorithm(t *testing.T, sched *Scheduler) {
	t.Helper()
	if err := sched.initAlgorithm(); err != nil {
		t.Fatalf("Failed to initialize scheduling algorithm: %v", err)
	}
	sched.SchedulePod = sched.algorithm.SchedulePod
}

// makeScheduler makes a simple Scheduler for testing.
func makeScheduler(ctx context.Context, nodes []*v1.Node) *Scheduler {
	logger := klog.FromContext(ctx)
	cache := internalcache.New(ctx, nil, false, false)
	for _, n := range nodes {
		cache.AddNode(logger, n)
	}

	sched := &Scheduler{
		Cache:            cache,
		nodeInfoSnapshot: emptySnapshot,
	}
	if err := sched.initAlgorithm(); err != nil {
		panic(err)
	}
	sched.SchedulePod = sched.algorithm.SchedulePod
	sched.applyDefaultHandlers()
	cache.UpdateSnapshot(logger, sched.nodeInfoSnapshot)
	return sched
}

func makeNode(node string, milliCPU, memory int64, images ...v1.ContainerImage) *v1.Node {
	return &v1.Node{
		ObjectMeta: metav1.ObjectMeta{Name: node},
		Status: v1.NodeStatus{
			Capacity: v1.ResourceList{
				v1.ResourceCPU:    *resource.NewMilliQuantity(milliCPU, resource.DecimalSI),
				v1.ResourceMemory: *resource.NewQuantity(memory, resource.BinarySI),
				"pods":            *resource.NewQuantity(100, resource.DecimalSI),
			},
			Allocatable: v1.ResourceList{

				v1.ResourceCPU:    *resource.NewMilliQuantity(milliCPU, resource.DecimalSI),
				v1.ResourceMemory: *resource.NewQuantity(memory, resource.BinarySI),
				"pods":            *resource.NewQuantity(100, resource.DecimalSI),
			},
			Images: images,
		},
	}
}

func interruptOnBind(client *clientsetfake.Clientset) chan *v1.Binding {
	bindingChan := make(chan *v1.Binding, 1)
	client.PrependReactor("create", "pods", func(action clienttesting.Action) (bool, runtime.Object, error) {
		var b *v1.Binding
		if action.GetSubresource() == "binding" {
			b := action.(clienttesting.CreateAction).GetObject().(*v1.Binding)
			bindingChan <- b
		}
		return true, b, nil
	})
	return bindingChan
}

// queuedPodStore: pods queued before processing.
// cache: scheduler cache that might contain assumed pods.
func setupTestSchedulerWithOnePodOnNode(ctx context.Context, t *testing.T, client clientset.Interface, queuedPodStore *clientcache.FIFO, scache internalcache.Cache, apiDispatcher *apidispatcher.APIDispatcher,
	pod *v1.Pod, node *v1.Node, bindingChan chan *v1.Binding, fns ...tf.RegisterPluginFunc) (*Scheduler, chan error) {
	scheduler, errChan := setupTestScheduler(ctx, t, client, queuedPodStore, scache, apiDispatcher, nil, nil, fns...)

	if err := queuedPodStore.Add(pod); err != nil {
		t.Fatal(err)
	}
	// queuedPodStore: [foo:8080]
	// cache: []

	scheduler.ScheduleOne(ctx)
	// queuedPodStore: []
	// cache: [(assumed)foo:8080]

	select {
	case b := <-bindingChan:
		expectBinding := &v1.Binding{
			ObjectMeta: metav1.ObjectMeta{Name: pod.Name, UID: types.UID(pod.Name)},
			Target:     v1.ObjectReference{Kind: "Node", Name: node.Name},
		}
		if diff := cmp.Diff(expectBinding, b); diff != "" {
			t.Errorf("Unexpected binding (-want,+got):\n%s", diff)
		}
	case <-time.After(wait.ForeverTestTimeout):
		t.Fatalf("timeout after %v", wait.ForeverTestTimeout)
	}
	return scheduler, errChan
}

// queuedPodStore: pods queued before processing.
// scache: scheduler cache that might contain assumed pods.
func setupTestScheduler(ctx context.Context, t *testing.T, client clientset.Interface, queuedPodStore *clientcache.FIFO, cache internalcache.Cache, apiDispatcher *apidispatcher.APIDispatcher,
	informerFactory informers.SharedInformerFactory, broadcaster events.EventBroadcaster, fns ...tf.RegisterPluginFunc) (*Scheduler, chan error) {

	var recorder events.EventRecorderLogger
	if broadcaster != nil {
		recorder = broadcaster.NewRecorder(scheme.Scheme, testSchedulerName)
	} else {
		recorder = &events.FakeRecorder{}
	}

	if informerFactory == nil {
		informerFactory = informers.NewSharedInformerFactory(clientsetfake.NewClientset(), 0)
	}
	schedulingQueue := internalqueue.NewTestQueueWithInformerFactory(ctx, nil, informerFactory, internalqueue.WithAPIDispatcher(apiDispatcher))
	waitingPods := frameworkruntime.NewWaitingPodsMap()
	snapshot := internalcache.NewEmptySnapshot()

	schedFramework, _ := tf.NewFramework(
		ctx,
		fns,
		testSchedulerName,
		frameworkruntime.WithClientSet(client),
		frameworkruntime.WithAPIDispatcher(apiDispatcher),
		frameworkruntime.WithEventRecorder(recorder),
		frameworkruntime.WithInformerFactory(informerFactory),
		frameworkruntime.WithPodNominator(schedulingQueue),
		frameworkruntime.WithWaitingPods(waitingPods),
		frameworkruntime.WithPodsInPreBind(frameworkruntime.NewPodsInPreBindMap()),
		frameworkruntime.WithSnapshotSharedLister(snapshot),
	)
	if apiDispatcher != nil {
		schedFramework.SetAPICacher(apicache.New(schedulingQueue, cache))
	}

	errChan := make(chan error, 1)
	sched := &Scheduler{
		Cache:            cache,
		client:           client,
		nodeInfoSnapshot: snapshot,
		NextEntity: func(logger klog.Logger) (framework.QueuedEntityInfo, error) {
			return &framework.QueuedPodInfo{PodInfo: mustNewPodInfo(t, pop(queuedPodStore).(*v1.Pod))}, nil
		},
		SchedulingQueue: schedulingQueue,
		APIDispatcher:   apiDispatcher,
		Profiles:        profile.Map{testSchedulerName: schedFramework},
	}

	initTestAlgorithm(t, sched)
	sched.FailureHandler = func(ctx context.Context, _ framework.Framework, p *framework.QueuedPodInfo, status *fwk.Status, _ *fwk.NominatingInfo, _ time.Time) {
		err := status.AsError()
		errChan <- err

		msg := truncateMessage(err.Error())
		schedFramework.EventRecorder().WithLogger(klog.FromContext(ctx)).Eventf(p.Pod, nil, v1.EventTypeWarning, "FailedScheduling", "Scheduling", msg)
	}
	return sched, errChan
}

func setupTestSchedulerWithVolumeBinding(ctx context.Context, t *testing.T, client *clientsetfake.Clientset, volumeBinder volumebinding.SchedulerVolumeBinder, broadcaster events.EventBroadcaster, asyncAPICallsEnabled bool) (*Scheduler, chan *v1.Binding, chan error) {
	if client == nil {
		client = clientsetfake.NewClientset()
	}
	logger := klog.FromContext(ctx)
	testNode := v1.Node{ObjectMeta: metav1.ObjectMeta{Name: "node1", UID: types.UID("node1")}}
	queuedPodStore := clientcache.NewFIFO(clientcache.MetaNamespaceKeyFunc)
	pod := podWithID("foo", "")
	pod.Namespace = "foo-ns"
	pod.Spec.Volumes = append(pod.Spec.Volumes, v1.Volume{Name: "testVol",
		VolumeSource: v1.VolumeSource{PersistentVolumeClaim: &v1.PersistentVolumeClaimVolumeSource{ClaimName: "testPVC"}}})
	if err := queuedPodStore.Add(pod); err != nil {
		t.Fatal(err)
	}

	testPVC := v1.PersistentVolumeClaim{ObjectMeta: metav1.ObjectMeta{Name: "testPVC", Namespace: pod.Namespace, UID: types.UID("testPVC")}}

	var apiDispatcher *apidispatcher.APIDispatcher
	if asyncAPICallsEnabled {
		apiDispatcher = apidispatcher.New(client, 16, apicalls.Relevances)
		apiDispatcher.Run(logger)
		t.Cleanup(apiDispatcher.Close)
	}

	scache := internalcache.New(ctx, apiDispatcher, false, false)
	scache.AddNode(logger, &testNode)
	informerFactory := informers.NewSharedInformerFactory(client, 0)
	pvcInformer := informerFactory.Core().V1().PersistentVolumeClaims()
	pvcInformer.Informer().GetStore().Add(&testPVC)
	if _, err := client.CoreV1().Pods(pod.Namespace).Create(ctx, pod, metav1.CreateOptions{}); err != nil {
		t.Fatalf("failed to create pod: %v", err)
	}
	if _, err := client.CoreV1().PersistentVolumeClaims(pod.Namespace).Create(ctx, &testPVC, metav1.CreateOptions{}); err != nil {
		t.Fatalf("failed to create PVC: %v", err)
	}
	if _, err := client.CoreV1().Nodes().Create(ctx, &testNode, metav1.CreateOptions{}); err != nil {
		t.Fatalf("failed to create node: %v", err)
	}
	bindingChan := interruptOnBind(client)
	fns := []tf.RegisterPluginFunc{
		tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
		tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
		tf.RegisterPluginAsExtensions(volumebinding.Name, func(ctx context.Context, plArgs runtime.Object, handle fwk.Handle) (fwk.Plugin, error) {
			plugin, err := volumebinding.New(ctx, &schedulerapi.VolumeBindingArgs{BindTimeoutSeconds: 300}, handle, feature.Features{})
			if err != nil {
				return nil, err
			}
			plugin.(*volumebinding.VolumeBinding).Binder = volumeBinder
			return plugin, nil
		}, "PreFilter", "Filter", "Reserve", "PreBind"),
	}
	s, errChan := setupTestScheduler(ctx, t, client, queuedPodStore, scache, apiDispatcher, informerFactory, broadcaster, fns...)
	return s, bindingChan, errChan
}

// This is a workaround because golint complains that errors cannot
// end with punctuation.  However, the real predicate error message does
// end with a period.
func makePredicateError(failReason string) error {
	s := fmt.Sprintf("0/1 nodes are available: %v.", failReason)
	return errors.New(s)
}

func mustNewPodInfo(t *testing.T, pod *v1.Pod) *framework.PodInfo {
	podInfo, err := framework.NewPodInfo(pod)
	if err != nil {
		t.Fatal(err)
	}
	return podInfo
}

func pop(queue clientcache.Queue) interface{} {
	obj, err := queue.Pop(func(obj interface{}, isInInitialList bool) error {
		return nil
	})
	if err != nil {
		return nil
	}
	return obj
}

func queuedPodInfoForPod(pod *v1.Pod) *framework.QueuedPodInfo {
	return &framework.QueuedPodInfo{
		PodInfo: &framework.PodInfo{
			Pod: pod,
		},
	}
}

func TestEvaluateNominatedNode(t *testing.T) {
	tests := map[string]struct {
		allNodes       []*v1.Node
		placementNodes []string
		pod            *v1.Pod
		wantNodeList   []string
		wantError      bool
	}{
		"When NNN is present in both snapshot and placement, returns node": {
			allNodes: []*v1.Node{
				st.MakeNode().Name("n1").Obj(),
				st.MakeNode().Name("n2").Obj(),
			},
			placementNodes: []string{"n1"},
			pod:            st.MakePod().NominatedNodeName("n1").Obj(),
			wantNodeList:   []string{"n1"},
		},
		"When NNN is present in snapshot but not in placement, returns success": {
			allNodes: []*v1.Node{
				st.MakeNode().Name("n1").Obj(),
				st.MakeNode().Name("n2").Obj(),
			},
			placementNodes: []string{"n1"},
			pod:            st.MakePod().NominatedNodeName("n2").Obj(),
			wantError:      false,
		},
		"When NNN is not present in snapshot, returns error": {
			allNodes: []*v1.Node{
				st.MakeNode().Name("n1").Obj(),
				st.MakeNode().Name("n2").Obj(),
			},
			placementNodes: []string{"n1"},
			pod:            st.MakePod().NominatedNodeName("n3").Obj(),
			wantError:      true,
		},
	}

	for name, tt := range tests {
		t.Run(name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			snapshot := internalcache.NewSnapshot(nil, tt.allNodes)
			placement := &fwk.Placement{}
			for _, nodeName := range tt.placementNodes {
				node, err := snapshot.Get(nodeName)
				if err != nil {
					t.Fatalf("Error getting node %s: %v", nodeName, err)
				}
				placement.Nodes = append(placement.Nodes, node)
			}
			err := snapshot.AssumePlacement(placement)
			if err != nil {
				t.Fatalf("AssumePlacement failed: %v", err)
			}
			fw, err := tf.NewFramework(
				ctx,
				[]tf.RegisterPluginFunc{
					tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
					tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
				},
				"",
				frameworkruntime.WithSnapshotSharedLister(snapshot),
			)
			if err != nil {
				t.Fatalf("NewFramework failed: %v", err)
			}
			sched := &Scheduler{
				Cache:            internalcache.New(ctx, nil, true, false),
				nodeInfoSnapshot: snapshot,
			}
			initTestAlgorithm(t, sched)

			gotNodes, err := sched.algorithm.evaluateNominatedNode(ctx, tt.pod, fw, framework.NewCycleState(), tt.pod.Status.NominatedNodeName, "", &framework.Diagnosis{})

			if (err != nil) != tt.wantError {
				t.Errorf("Unexpected error, want error: %v, got: %v", tt.wantError, err)
			}
			gotNodeNames := make([]string, len(gotNodes))
			for i, n := range gotNodes {
				gotNodeNames[i] = n.NodeInfo.Node().Name
			}
			if diff := cmp.Diff(tt.wantNodeList, gotNodeNames, cmpopts.EquateEmpty()); diff != "" {
				t.Errorf("Unexpected nodes (-want, +got):\n%s", diff)
			}
		})
	}
}

func TestScheduler_DeferredResizePluginSkipping(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DRASchedulerFilterTimeout, true)
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DRADeviceBindingConditions, true)
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DRAResourceClaimDeviceStatus, true)
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.StorageCapacityScoring, true)

	// Configure node1, an empty peer node2, and a cached deferred resize pod on node1 so that every
	// registered irrelevant PreFilter/Filter plugin rejects node1 unless skipped on the resize path.
	node1 := st.MakeNode().Name("node1").
		Label(v1.LabelHostname, "node1").
		Capacity(map[v1.ResourceName]string{
			v1.ResourcePods:   "10",
			v1.ResourceCPU:    "1",
			v1.ResourceMemory: "1Gi",
		}).
		Taints([]v1.Taint{{Key: "dedicated", Effect: v1.TaintEffectNoSchedule}}).
		Unschedulable(true).Obj()
	node2 := st.MakeNode().Name("node2").
		Label(v1.LabelHostname, "node2").
		Capacity(map[v1.ResourceName]string{
			v1.ResourcePods:   "10",
			v1.ResourceCPU:    "1",
			v1.ResourceMemory: "1Gi",
		}).Obj()
	pod := st.MakePod().Name("pod1").Namespace("ns1").UID("pod1").Node("node1").
		Label("app", "web").
		HostPort(8080).
		NodeSelector(map[string]string{"zone": "zone-a"}).
		PodAffinityExists("peer", v1.LabelHostname, st.PodAffinityWithRequiredReq).
		SpreadConstraint(1, v1.LabelHostname, v1.DoNotSchedule, st.MakeLabelSelector().Exists("app").Obj(), nil, new(v1.NodeInclusionPolicyIgnore), new(v1.NodeInclusionPolicyIgnore), nil).
		PVC("missing-pvc").
		PodResourceClaims(v1.PodResourceClaim{Name: "claim", ResourceClaimName: new("missing-claim")}).
		Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj()

	type irrelevantPlugin struct {
		name     string
		register func(fts feature.Features) tf.RegisterPluginFunc
	}
	irrelevantPlugins := []irrelevantPlugin{
		{
			name: nodeaffinity.Name,
			register: func(fts feature.Features) tf.RegisterPluginFunc {
				return tf.RegisterPluginAsExtensions(nodeaffinity.Name, frameworkruntime.FactoryAdapter(fts, nodeaffinity.New), "PreFilter", "Filter")
			},
		},
		{
			name: podtopologyspread.Name,
			register: func(fts feature.Features) tf.RegisterPluginFunc {
				return tf.RegisterPluginAsExtensions(podtopologyspread.Name, frameworkruntime.FactoryAdapter(fts, podtopologyspread.New), "PreFilter", "Filter")
			},
		},
		{
			name: nodeports.Name,
			register: func(fts feature.Features) tf.RegisterPluginFunc {
				return tf.RegisterPluginAsExtensions(nodeports.Name, frameworkruntime.FactoryAdapter(fts, nodeports.New), "PreFilter", "Filter")
			},
		},
		{
			name: volumebinding.Name,
			register: func(fts feature.Features) tf.RegisterPluginFunc {
				return tf.RegisterPluginAsExtensions(volumebinding.Name, frameworkruntime.FactoryAdapter(fts, volumebinding.New), "PreFilter", "Filter")
			},
		},
		{
			name: volumerestrictions.Name,
			register: func(fts feature.Features) tf.RegisterPluginFunc {
				return tf.RegisterPluginAsExtensions(volumerestrictions.Name, frameworkruntime.FactoryAdapter(fts, volumerestrictions.New), "PreFilter", "Filter")
			},
		},
		{
			name: interpodaffinity.Name,
			register: func(fts feature.Features) tf.RegisterPluginFunc {
				return tf.RegisterPluginAsExtensions(interpodaffinity.Name, frameworkruntime.FactoryAdapter(fts, interpodaffinity.New), "PreFilter", "Filter")
			},
		},
		{
			name: dynamicresources.Name,
			register: func(fts feature.Features) tf.RegisterPluginFunc {
				return tf.RegisterPluginAsExtensions(dynamicresources.Name, frameworkruntime.FactoryAdapter(fts, dynamicresources.New), "PreFilter", "Filter")
			},
		},
		{
			name: tainttoleration.Name,
			register: func(fts feature.Features) tf.RegisterPluginFunc {
				return tf.RegisterPluginAsExtensions(tainttoleration.Name, frameworkruntime.FactoryAdapter(fts, tainttoleration.New), "Filter")
			},
		},
		{
			name: nodeunschedulable.Name,
			register: func(fts feature.Features) tf.RegisterPluginFunc {
				return tf.RegisterPluginAsExtensions(nodeunschedulable.Name, frameworkruntime.FactoryAdapter(fts, nodeunschedulable.New), "Filter")
			},
		},
	}

	runCycle := func(t *testing.T, enableFeatureGate bool, extraPlugins ...irrelevantPlugin) (ScheduleResult, fwk.CycleState, *fwk.Status) {
		t.Helper()
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodVerticalScalingSchedulerPreemption, enableFeatureGate)

		logger, ctx := ktesting.NewTestContext(t)
		ctx, cancel := context.WithCancel(ctx)
		defer cancel()

		cache := internalcache.New(ctx, nil, false, false /* CompositePodGroup */)
		cache.AddNode(logger, node1)
		cache.AddNode(logger, node2)
		if err := cache.AddPod(logger, pod); err != nil {
			t.Fatalf("AddPod failed: %v", err)
		}
		snapshot := internalcache.NewEmptySnapshot()

		client := clientsetfake.NewClientset(pod, node1, node2)
		informerFactory := informers.NewSharedInformerFactory(client, 0)
		claimsCache := assumecache.NewAssumeCache(logger, informerFactory.Resource().V1().ResourceClaims().Informer(), "resource claim", "", nil)
		draManager := dynamicresources.NewDRAManager(ctx, claimsCache, nil, informerFactory)

		fts := feature.NewSchedulerFeaturesFromGates(utilfeature.DefaultFeatureGate)
		registerPlugins := []tf.RegisterPluginFunc{
			tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
			tf.RegisterPluginAsExtensions(nodename.Name, frameworkruntime.FactoryAdapter(fts, nodename.New), "PreFilter", "Filter"),
			tf.RegisterPluginAsExtensions(noderesources.Name, frameworkruntime.FactoryAdapter(fts, noderesources.NewFit), "PreFilter", "Filter"),
		}
		for _, p := range extraPlugins {
			registerPlugins = append(registerPlugins, p.register(fts))
		}
		if enableFeatureGate {
			registerPlugins = append(registerPlugins, tf.RegisterPluginAsExtensions(deferredpodscheduling.Name, frameworkruntime.FactoryAdapter(fts, deferredpodscheduling.New), "PreFilter", "Filter", "Bind"))
		}
		registerPlugins = append(registerPlugins, tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New))

		schedFramework, err := tf.NewFramework(
			ctx,
			registerPlugins,
			testSchedulerName,
			frameworkruntime.WithClientSet(client),
			frameworkruntime.WithSnapshotSharedLister(snapshot),
			frameworkruntime.WithInformerFactory(informerFactory),
			frameworkruntime.WithSharedDRAManager(draManager),
			frameworkruntime.WithPodNominator(internalqueue.NewSchedulingQueue(nil, informerFactory)),
		)
		if err != nil {
			t.Fatalf("NewFramework failed: %v", err)
		}

		sched := &Scheduler{
			Cache:            cache,
			nodeInfoSnapshot: snapshot,
			Profiles:         profile.Map{testSchedulerName: schedFramework},
			inPlacePodVerticalScalingSchedulerPreemptionEnabled: enableFeatureGate,
		}
		initTestAlgorithm(t, sched)

		informerFactory.StartWithContext(ctx)
		informerFactory.WaitForCacheSyncWithContext(ctx)

		state := framework.NewCycleState()
		result, _, status := sched.schedulingCycle(ctx, state, schedFramework, queuedPodInfoForPod(pod.DeepCopy()), time.Now(), framework.NewPodsToActivate())
		return result, state, status
	}

	t.Run("FG enabled: schedulingCycle skips all irrelevant PreFilter and Filter plugins", func(t *testing.T) {
		result, state, status := runCycle(t, true, irrelevantPlugins...)
		if !status.IsSuccess() {
			t.Fatalf("schedulingCycle failed for deferred resize pod: %v", status)
		}
		if result.SuggestedHost != node1.Name {
			t.Errorf("Got suggested host %q, want %q", result.SuggestedHost, node1.Name)
		}
		if skipped := state.GetSkipFilterPlugins(); len(skipped) != 0 {
			t.Errorf("Expected no plugins in SkipFilterPlugins (irrelevant plugins are excluded from the resize plugin list rather than marked skipped), got %v", skipped.UnsortedList())
		}
	})

	for _, p := range irrelevantPlugins {
		t.Run("FG disabled: "+p.name+" rejects pod when not skipped", func(t *testing.T) {
			_, _, status := runCycle(t, false, p)
			if status.Code() != fwk.Unschedulable {
				t.Fatalf("Expected status code %v from %s, got %v", fwk.Unschedulable, p.name, status)
			}
			var fitErr *framework.FitError
			if !errors.As(status.AsError(), &fitErr) {
				t.Fatalf("Expected *framework.FitError when %s rejects pod, got %T: %v", p.name, status.AsError(), status.AsError())
			}
			if !fitErr.Diagnosis.UnschedulablePlugins.Has(p.name) {
				t.Errorf("Expected %s in UnschedulablePlugins, got %v", p.name, fitErr.Diagnosis.UnschedulablePlugins.UnsortedList())
			}
		})
	}
}

func TestScheduler_DeferredResizePostFilterPluginSkipping(t *testing.T) {
	tests := []struct {
		name                                                string
		inPlacePodVerticalScalingSchedulerPreemptionEnabled bool
		expectedCode                                        fwk.Code
		expectedReasonPrefix                                string
	}{
		{
			name: "FG enabled: dynamicresources is skipped, preemption runs and fails (unschedulable)",
			inPlacePodVerticalScalingSchedulerPreemptionEnabled: true,
			expectedCode:         fwk.Unschedulable,
			expectedReasonPrefix: "preemption: ",
		},
		{
			name: "FG disabled: dynamicresources is not skipped, fails with Error (missing state)",
			inPlacePodVerticalScalingSchedulerPreemptionEnabled: false,
			expectedCode:         fwk.Error,
			expectedReasonPrefix: "not found",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodVerticalScalingSchedulerPreemption, tc.inPlacePodVerticalScalingSchedulerPreemptionEnabled)
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DRASchedulerFilterTimeout, true)
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DRADeviceBindingConditions, true)
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DRAResourceClaimDeviceStatus, true)
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.StorageCapacityScoring, true)

			logger, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			// Create a node and a deferred resize pod assigned to that node
			node := &v1.Node{ObjectMeta: metav1.ObjectMeta{Name: "node1"}}
			pod := st.MakePod().Name("pod1").Namespace("ns1").UID("pod1").Node("node1").
				Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj()

			// Setup Cache, snapshot, and informer factory
			cache := internalcache.New(ctx, nil, false, false /* CompositePodGroup */)
			cache.AddNode(logger, node)
			snapshot := internalcache.NewEmptySnapshot()
			if err := cache.UpdateSnapshot(logger, snapshot); err != nil {
				t.Fatalf("Failed to update snapshot: %v", err)
			}

			informerFactory := informers.NewSharedInformerFactory(clientsetfake.NewSimpleClientset(pod), 0)

			// Register both DynamicResources (irrelevant) and DefaultPreemption (relevant)
			fts := feature.NewSchedulerFeaturesFromGates(utilfeature.DefaultFeatureGate)
			registerPlugins := []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterPostFilterPlugin(dynamicresources.Name, frameworkruntime.FactoryAdapter(fts, dynamicresources.New)),
				tf.RegisterPostFilterPlugin(defaultpreemption.Name, frameworkruntime.FactoryAdapter(fts, defaultpreemption.New)),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			}

			schedFramework, err := tf.NewFramework(
				ctx,
				registerPlugins, "",
				frameworkruntime.WithSnapshotSharedLister(snapshot),
				frameworkruntime.WithMutableSnapshotLister(snapshot),
				frameworkruntime.WithInformerFactory(informerFactory),
				frameworkruntime.WithPreemptionManager(func(fh fwk.Handle) fwk.PreemptionManager {
					return preemption.NewPreemptionManager(fh, fts)
				}),
			)
			if err != nil {
				t.Fatalf("NewFramework failed: %v", err)
			}

			informerFactory.StartWithContext(ctx)
			informerFactory.WaitForCacheSyncWithContext(ctx)

			state := framework.NewCycleState()

			// Run PostFilter plugins directly
			_, status := schedFramework.RunPostFilterPlugins(ctx, state, pod, framework.NewDefaultNodeToStatus())

			// Verify the result
			if status.Code() != tc.expectedCode {
				t.Errorf("Expected status code %v, got %v (status: %v)", tc.expectedCode, status.Code(), status)
			}
			reasons := status.Reasons()
			if len(reasons) != 1 {
				t.Fatalf("Expected exactly 1 PostFilter reason, got %d (reasons: %v)", len(reasons), reasons)
			}
			if !strings.HasPrefix(reasons[0], tc.expectedReasonPrefix) {
				t.Errorf("Expected reason to start with %q, got %q", tc.expectedReasonPrefix, reasons[0])
			}
		})
	}
}

func TestSchedulePodWithOpportunisticBatching(t *testing.T) {
	tests := []struct {
		name                        string
		enableOpportunisticBatching bool
		wantEvaluatedNodes          int
	}{
		{
			name:                        "scheduling a pod with OpportunisticBatching enabled should evaluate one node",
			enableOpportunisticBatching: true,
			wantEvaluatedNodes:          1,
		},
		{
			name:                        "scheduling a pod with OpportunisticBatching disabled should evaluate all nodes",
			enableOpportunisticBatching: false,
			wantEvaluatedNodes:          2,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.OpportunisticBatching, tt.enableOpportunisticBatching)

			logger, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			cache := internalcache.New(ctx, nil, false, false)
			nodes := []*v1.Node{
				st.MakeNode().Name("node1").Capacity(map[v1.ResourceName]string{v1.ResourceCPU: "1"}).Obj(),
				st.MakeNode().Name("node2").Capacity(map[v1.ResourceName]string{v1.ResourceCPU: "1"}).Obj(),
			}
			for _, node := range nodes {
				cache.AddNode(logger, node)
			}

			cs := clientsetfake.NewClientset()
			informerFactory := informers.NewSharedInformerFactory(cs, 0)
			snapshot := internalcache.NewSnapshot(nil, nodes)

			registerPlugins := []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterPluginAsExtensions(noderesources.Name, frameworkruntime.FactoryAdapter(feature.Features{}, noderesources.NewFit), "PreFilter", "Filter", "Score"),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			}

			schedFramework, err := tf.NewFramework(
				ctx,
				registerPlugins, "",
				frameworkruntime.WithSnapshotSharedLister(snapshot),
				frameworkruntime.WithInformerFactory(informerFactory),
				frameworkruntime.WithPodNominator(internalqueue.NewSchedulingQueue(nil, informerFactory)),
			)
			if err != nil {
				t.Fatal(err)
			}

			sched := &Scheduler{
				Cache:            cache,
				nodeInfoSnapshot: snapshot,
				SchedulingQueue:  internalqueue.NewTestQueue(ctx, nil),
			}
			initTestAlgorithm(t, sched)
			sched.applyDefaultHandlers()

			informerFactory.StartWithContext(ctx)
			informerFactory.WaitForCacheSyncWithContext(ctx)

			// Schedule first pod.
			pod1 := st.MakePod().Name("pod1").UID("pod1").Namespace(v1.NamespaceDefault).Req(map[v1.ResourceName]string{v1.ResourceCPU: "1"}).Obj()
			sched.SchedulingQueue.Add(ctx, pod1)
			entity, err := sched.SchedulingQueue.Pop(logger)
			if err != nil {
				t.Fatalf("Pop failed: %v", err)
			}
			poppedPod := entity.(*framework.QueuedPodInfo)
			poppedPod.PodSignature = []byte("test-batch-sig")

			result, err := sched.SchedulePod(ctx, schedFramework, framework.NewCycleState(), poppedPod)
			if err != nil {
				t.Fatalf("Failed to schedule pod1: %v", err)
			}
			chosenNode := result.SuggestedHost
			if chosenNode != "node1" && chosenNode != "node2" {
				t.Fatalf("Expected pod1 to be scheduled to node1 or node2, got: %s", chosenNode)
			}

			// Add pod1 to cache on the chosenNode (occupies chosenNode) and mark queue done.
			pod1.Spec.NodeName = chosenNode
			if err := cache.AddPod(logger, pod1); err != nil {
				t.Fatalf("Failed to add pod1 to cache: %v", err)
			}
			if err := cache.UpdateSnapshot(logger, snapshot); err != nil {
				t.Fatalf("UpdateSnapshot failed: %v", err)
			}
			sched.SchedulingQueue.Done(pod1.UID)

			otherNode := "node2"
			if chosenNode == "node2" {
				otherNode = "node1"
			}

			// Schedule second pod.
			pod2 := st.MakePod().Name("pod2").UID("pod2").Namespace(v1.NamespaceDefault).Req(map[v1.ResourceName]string{v1.ResourceCPU: "1"}).Obj()
			sched.SchedulingQueue.Add(ctx, pod2)
			entity, err = sched.SchedulingQueue.Pop(logger)
			if err != nil {
				t.Fatalf("Pop failed: %v", err)
			}
			poppedPod = entity.(*framework.QueuedPodInfo)
			poppedPod.PodSignature = []byte("test-batch-sig")

			result, err = sched.SchedulePod(ctx, schedFramework, framework.NewCycleState(), poppedPod)
			if err != nil {
				t.Fatalf("Failed to schedule pod2: %v", err)
			}
			if result.SuggestedHost != otherNode {
				t.Fatalf("Expected pod2 to be scheduled to %s, got: %s", otherNode, result.SuggestedHost)
			}

			if result.EvaluatedNodes != tt.wantEvaluatedNodes {
				t.Errorf("Unexpected EvaluatedNodes for pod2, want: %d, got: %d", tt.wantEvaluatedNodes, result.EvaluatedNodes)
			}
			sched.SchedulingQueue.Done(pod2.UID)
		})
	}
}

// TestSchedulePodNominatedInMemory checks that with the DRAPreemption feature
// gate, SchedulePod tries the node that the pod is nominated to in memory
// first, also when the pod object shows no or another nominated node. Without
// the feature gate, it uses the nominated node of the pod object.
func TestSchedulePodNominatedInMemory(t *testing.T) {
	tests := []struct {
		name          string
		draPreemption bool
		// podNominatedNodeName is what the pod object shows.
		podNominatedNodeName string
		// nominations is what the scheduler set in memory, in this order.
		nominations []string
		// wantHost is checked if not empty.
		wantHost           string
		wantEvaluatedNodes int
	}{
		{
			name:               "nominated in memory, the pod object shows no nominated node",
			draPreemption:      true,
			nominations:        []string{"node2"},
			wantHost:           "node2",
			wantEvaluatedNodes: 1,
		},
		{
			name:                 "nominated in memory, the pod object shows another nominated node",
			draPreemption:        true,
			podNominatedNodeName: "node1",
			nominations:          []string{"node1", "node2"},
			wantHost:             "node2",
			wantEvaluatedNodes:   1,
		},
		{
			name:                 "nomination cleared in memory, the pod object still shows it",
			draPreemption:        true,
			podNominatedNodeName: "node1",
			nominations:          []string{"node1", ""},
			wantEvaluatedNodes:   2,
		},
		{
			name:                 "without DRAPreemption, the pod object counts",
			podNominatedNodeName: "node1",
			nominations:          []string{"node1", "node2"},
			wantHost:             "node1",
			wantEvaluatedNodes:   1,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
				features.DRAPreemption: tt.draPreemption,
				// Node hints would also replace the search through all nodes.
				features.OpportunisticBatching: false,
			})
			logger, ctx := ktesting.NewTestContext(t)

			nodes := []*v1.Node{
				st.MakeNode().Name("node1").Capacity(map[v1.ResourceName]string{v1.ResourceCPU: "1"}).Obj(),
				st.MakeNode().Name("node2").Capacity(map[v1.ResourceName]string{v1.ResourceCPU: "1"}).Obj(),
			}
			snapshot := internalcache.NewSnapshot(nil, nodes)
			informerFactory := informers.NewSharedInformerFactory(clientsetfake.NewClientset(), 0)
			queue := internalqueue.NewSchedulingQueue(nil, informerFactory)
			schedFramework, err := tf.NewFramework(
				ctx,
				[]tf.RegisterPluginFunc{
					tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
					tf.RegisterPluginAsExtensions(noderesources.Name, frameworkruntime.FactoryAdapter(feature.Features{}, noderesources.NewFit), "PreFilter", "Filter", "Score"),
					tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
				}, "",
				frameworkruntime.WithSnapshotSharedLister(snapshot),
				frameworkruntime.WithInformerFactory(informerFactory),
				frameworkruntime.WithPodNominator(queue),
			)
			if err != nil {
				t.Fatal(err)
			}
			sched := &Scheduler{
				Cache:            internalcache.New(ctx, nil, false, false),
				nodeInfoSnapshot: snapshot,
				SchedulingQueue:  queue,
			}
			initTestAlgorithm(t, sched)

			pod := st.MakePod().Name("pod").UID("pod").Namespace(v1.NamespaceDefault).Req(map[v1.ResourceName]string{v1.ResourceCPU: "1"}).
				NominatedNodeName(tt.podNominatedNodeName).Obj()
			// The nominator only accepts pods which the pod lister knows.
			if err := informerFactory.Core().V1().Pods().Informer().GetStore().Add(pod); err != nil {
				t.Fatal(err)
			}
			podInfo, err := framework.NewPodInfo(pod)
			if err != nil {
				t.Fatal(err)
			}
			for _, nodeName := range tt.nominations {
				queue.AddNominatedPod(logger, podInfo, &fwk.NominatingInfo{NominatingMode: fwk.ModeOverride, NominatedNodeName: nodeName})
			}

			result, err := sched.algorithm.SchedulePod(ctx, schedFramework, framework.NewCycleState(), &framework.QueuedPodInfo{PodInfo: podInfo})
			if err != nil {
				t.Fatalf("SchedulePod failed: %v", err)
			}
			if tt.wantHost != "" && result.SuggestedHost != tt.wantHost {
				t.Errorf("Unexpected SuggestedHost, want: %s, got: %s", tt.wantHost, result.SuggestedHost)
			}
			if result.EvaluatedNodes != tt.wantEvaluatedNodes {
				t.Errorf("Unexpected EvaluatedNodes, want: %d, got: %d", tt.wantEvaluatedNodes, result.EvaluatedNodes)
			}
		})
	}
}

func TestGetDifferentUIDPreCheck(t *testing.T) {
	targetUID := types.UID("target-pod-uid")
	otherUID := types.UID("other-pod-uid")

	targetPod := st.MakePod().Name("target-pod").UID(string(targetUID)).PodGroupName("pg-with-target").Obj()
	otherPod1 := st.MakePod().Name("other-pod1").UID(string(otherUID)).PodGroupName("pg-with-target").Obj()
	otherPod2 := st.MakePod().Name("other-pod2").UID("another-uid").PodGroupName("pg-without-target").Obj()
	otherPod3 := st.MakePod().Name("other-pod3").UID(string(otherUID)).PodGroupName("pg-without-target").Obj()

	targetPodInfo := &framework.QueuedPodInfo{PodInfo: mustNewPodInfo(t, targetPod)}
	otherPodInfo1 := &framework.QueuedPodInfo{PodInfo: mustNewPodInfo(t, otherPod1)}
	otherPodInfo2 := &framework.QueuedPodInfo{PodInfo: mustNewPodInfo(t, otherPod2)}
	otherPodInfo3 := &framework.QueuedPodInfo{PodInfo: mustNewPodInfo(t, otherPod3)}

	pgWithTarget := st.MakePodGroup().Name("pg-with-target").Obj()
	pgWithTargetPod := &framework.QueuedPodGroupInfo{
		PodGroupInfo: &framework.PodGroupInfo{
			GenericPodGroup: fwk.NewGenericPodGroup(pgWithTarget),
		},
	}
	pgWithTargetPod.AddPod(otherPodInfo1)
	pgWithTargetPod.AddPod(targetPodInfo)

	pgWithoutTarget := st.MakePodGroup().Name("pg-without-target").Obj()
	pgWithoutTargetPod := &framework.QueuedPodGroupInfo{
		PodGroupInfo: &framework.PodGroupInfo{
			GenericPodGroup: fwk.NewGenericPodGroup(pgWithoutTarget),
		},
	}
	pgWithoutTargetPod.AddPod(otherPodInfo2)
	pgWithoutTargetPod.AddPod(otherPodInfo3)

	tests := []struct {
		name     string
		entity   framework.QueuedEntityInfo
		expected bool
	}{
		{
			name:     "standalone pod matching UID is filtered out",
			entity:   targetPodInfo,
			expected: false,
		},
		{
			name:     "standalone pod not matching UID passes",
			entity:   otherPodInfo1,
			expected: true,
		},
		{
			name:     "pod group containing pod with UID is filtered out",
			entity:   pgWithTargetPod,
			expected: false,
		},
		{
			name:     "pod group not containing pod with UID passes",
			entity:   pgWithoutTargetPod,
			expected: true,
		},
	}

	preCheck := getDifferentUIDPreCheck(targetUID)
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := preCheck(tt.entity); got != tt.expected {
				t.Errorf("Unexpected getDifferentUIDPreCheck result for %s: want %v, got %v", tt.name, tt.expected, got)
			}
		})
	}
}

func TestSchedulingCycle_RefreshesDeferredResizePodFromSnapshot(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodVerticalScalingSchedulerPreemption, true)

	tests := []struct {
		name         string
		queuedPod    *v1.Pod
		cachedPod    *v1.Pod
		wantErr      bool
		wantCPU      string
		wantMilliCPU int64
	}{
		{
			name: "refreshes stale queued pod and memoized resource from cached deferred pod",
			queuedPod: st.MakePod().Name("p1").Namespace(v1.NamespaceDefault).UID("p1-uid").Node("node1").
				Req(map[v1.ResourceName]string{v1.ResourceCPU: "500m"}).
				Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj(),
			cachedPod: st.MakePod().Name("p1").Namespace(v1.NamespaceDefault).UID("p1-uid").Node("node1").
				Req(map[v1.ResourceName]string{v1.ResourceCPU: "800m"}).
				Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj(),
			wantCPU:      "800m",
			wantMilliCPU: 800,
		},
		{
			name: "fails cycle when deferred resize pod is missing from node cache snapshot",
			queuedPod: st.MakePod().Name("p1").Namespace(v1.NamespaceDefault).UID("p1-uid").Node("node1").
				Req(map[v1.ResourceName]string{v1.ResourceCPU: "500m"}).
				Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj(),
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			logger, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			node := st.MakeNode().Name("node1").Capacity(map[v1.ResourceName]string{
				v1.ResourceCPU:    "1000m",
				v1.ResourceMemory: "2Gi",
				v1.ResourcePods:   "10",
			}).Obj()

			cache := internalcache.New(ctx, nil, false, false)
			cache.AddNode(logger, node)
			var clientObjs []runtime.Object
			clientObjs = append(clientObjs, node)
			if tc.cachedPod != nil {
				if err := cache.AddPod(logger, tc.cachedPod); err != nil {
					t.Fatalf("AddPod failed: %v", err)
				}
				clientObjs = append(clientObjs, tc.cachedPod)
			}
			snapshot := internalcache.NewEmptySnapshot()

			client := clientsetfake.NewClientset(clientObjs...)
			informerFactory := informers.NewSharedInformerFactory(client, 0)
			fts := feature.NewSchedulerFeaturesFromGates(utilfeature.DefaultFeatureGate)
			registerPlugins := []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterPluginAsExtensions(nodename.Name, frameworkruntime.FactoryAdapter(fts, nodename.New), "PreFilter", "Filter"),
				tf.RegisterPluginAsExtensions(noderesources.Name, frameworkruntime.FactoryAdapter(fts, noderesources.NewFit), "PreFilter", "Filter"),
				tf.RegisterPluginAsExtensions(deferredpodscheduling.Name, frameworkruntime.FactoryAdapter(fts, deferredpodscheduling.New), "PreFilter", "Filter", "Bind"),
			}

			schedFramework, err := tf.NewFramework(
				ctx,
				registerPlugins,
				testSchedulerName,
				frameworkruntime.WithClientSet(client),
				frameworkruntime.WithSnapshotSharedLister(snapshot),
				frameworkruntime.WithInformerFactory(informerFactory),
				frameworkruntime.WithPodNominator(internalqueue.NewSchedulingQueue(nil, informerFactory)),
			)
			if err != nil {
				t.Fatalf("NewFramework failed: %v", err)
			}

			sched := &Scheduler{
				Cache:            cache,
				nodeInfoSnapshot: snapshot,
				Profiles:         profile.Map{testSchedulerName: schedFramework},
				inPlacePodVerticalScalingSchedulerPreemptionEnabled: true,
			}
			initTestAlgorithm(t, sched)

			informerFactory.Start(ctx.Done())
			informerFactory.WaitForCacheSync(ctx.Done())

			state := framework.NewCycleState()
			podInfo := queuedPodInfoForPod(tc.queuedPod)
			// Prime memoized resource calculation before refresh to verify podInfo.Update clears it.
			_ = podInfo.CalculateResource()

			_, assumedPodInfo, status := sched.schedulingCycle(ctx, state, schedFramework, podInfo, time.Now(), framework.NewPodsToActivate())
			if tc.wantErr {
				if status.IsSuccess() {
					t.Fatalf("expected schedulingCycle to fail, got success")
				}
				return
			}
			if !status.IsSuccess() {
				t.Fatalf("expected schedulingCycle to succeed, got status: %v", status)
			}
			gotCPU := assumedPodInfo.Pod.Spec.Containers[0].Resources.Requests.Cpu().String()
			if gotCPU != tc.wantCPU {
				t.Errorf("expected refreshed pod CPU request %s, got %s", tc.wantCPU, gotCPU)
			}
			if gotMilliCPU := assumedPodInfo.CalculateResource().Resource.GetMilliCPU(); gotMilliCPU != tc.wantMilliCPU {
				t.Errorf("expected refreshed podInfo CalculateResource().Resource.GetMilliCPU() %d, got %d", tc.wantMilliCPU, gotMilliCPU)
			}
			if !compresource.IsPodResizeDeferred(assumedPodInfo.Pod) {
				t.Errorf("expected refreshed pod to retain Deferred condition during scheduling cycle")
			}
		})
	}
}

func TestSchedulingCycle_DeferredResizeFitsAlongsideOtherDeferredPod(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodVerticalScalingSchedulerPreemption, true)

	logger, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	node := st.MakeNode().Name("node1").Capacity(map[v1.ResourceName]string{
		v1.ResourceCPU:    "200m",
		v1.ResourceMemory: "200",
		v1.ResourcePods:   "10",
	}).Obj()

	resizingPod := st.MakePod().Name("p").Namespace(v1.NamespaceDefault).UID("p-uid").Node("node1").
		Priority(highPriority).
		Req(map[v1.ResourceName]string{v1.ResourceCPU: "100m", v1.ResourceMemory: "100"}).
		Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj()
	resizingPod.Status.ContainerStatuses = []v1.ContainerStatus{
		{
			Name:               resizingPod.Spec.Containers[0].Name,
			AllocatedResources: v1.ResourceList{v1.ResourceCPU: resource.MustParse("50m"), v1.ResourceMemory: resource.MustParse("50")},
		},
	}

	// Another pod on node1 has an unfulfilled deferred resize requesting 200m/200,
	// but only 50m/50 allocated. NodeResourcesFit counts other deferred resize pods at
	// max(allocated, actual) (100m + 50m = 150m <= 200m), so Filter passes and the pod
	// proceeds directly to the binding cycle without entering PostFilter.
	victimPod := st.MakePod().Name("v1").Namespace(v1.NamespaceDefault).UID("v1-uid").Node("node1").
		Priority(lowPriority).
		Req(map[v1.ResourceName]string{v1.ResourceCPU: "200m", v1.ResourceMemory: "200"}).
		Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj()
	victimPod.Status.ContainerStatuses = []v1.ContainerStatus{
		{
			Name:               victimPod.Spec.Containers[0].Name,
			AllocatedResources: v1.ResourceList{v1.ResourceCPU: resource.MustParse("50m"), v1.ResourceMemory: resource.MustParse("50")},
		},
	}

	cache := internalcache.New(ctx, nil, false, false)
	cache.AddNode(logger, node)
	if err := cache.AddPod(logger, resizingPod); err != nil {
		t.Fatalf("AddPod failed: %v", err)
	}
	if err := cache.AddPod(logger, victimPod); err != nil {
		t.Fatalf("AddPod failed: %v", err)
	}
	snapshot := internalcache.NewEmptySnapshot()

	client := clientsetfake.NewClientset(resizingPod, victimPod, node)
	informerFactory := informers.NewSharedInformerFactory(client, 0)
	fts := feature.NewSchedulerFeaturesFromGates(utilfeature.DefaultFeatureGate)
	registerPlugins := []tf.RegisterPluginFunc{
		tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
		tf.RegisterPluginAsExtensions(nodename.Name, frameworkruntime.FactoryAdapter(fts, nodename.New), "PreFilter", "Filter"),
		tf.RegisterPluginAsExtensions(noderesources.Name, frameworkruntime.FactoryAdapter(fts, noderesources.NewFit), "PreFilter", "Filter"),
		tf.RegisterPostFilterPlugin(defaultpreemption.Name, frameworkruntime.FactoryAdapter(fts, defaultpreemption.New)),
		tf.RegisterPluginAsExtensions(deferredpodscheduling.Name, frameworkruntime.FactoryAdapter(fts, deferredpodscheduling.New), "PreFilter", "Filter", "Bind"),
	}

	schedFramework, err := tf.NewFramework(
		ctx,
		registerPlugins,
		testSchedulerName,
		frameworkruntime.WithClientSet(client),
		frameworkruntime.WithSnapshotSharedLister(snapshot),
		frameworkruntime.WithMutableSnapshotLister(snapshot),
		frameworkruntime.WithInformerFactory(informerFactory),
		frameworkruntime.WithPodNominator(internalqueue.NewSchedulingQueue(nil, informerFactory)),
		frameworkruntime.WithPreemptionManager(func(fh fwk.Handle) fwk.PreemptionManager {
			return preemption.NewPreemptionManager(fh, fts)
		}),
	)
	if err != nil {
		t.Fatalf("NewFramework failed: %v", err)
	}

	sched := &Scheduler{
		Cache:            cache,
		nodeInfoSnapshot: snapshot,
		Profiles:         profile.Map{testSchedulerName: schedFramework},
		inPlacePodVerticalScalingSchedulerPreemptionEnabled: true,
	}
	initTestAlgorithm(t, sched)

	informerFactory.Start(ctx.Done())
	informerFactory.WaitForCacheSync(ctx.Done())

	state := framework.NewCycleState()
	podInfo := queuedPodInfoForPod(resizingPod)

	result, assumedPodInfo, status := sched.schedulingCycle(ctx, state, schedFramework, podInfo, time.Now(), framework.NewPodsToActivate())
	if !status.IsSuccess() {
		t.Fatalf("expected schedulingCycle to succeed when all victims are reprieved, got status: %v", status)
	}
	if result.SuggestedHost != "node1" {
		t.Errorf("expected SuggestedHost node1, got %s", result.SuggestedHost)
	}
	if assumedPodInfo == nil || assumedPodInfo.Pod.UID != resizingPod.UID {
		t.Errorf("expected resizing pod to proceed through prepareForBindingCycle, got %v", assumedPodInfo)
	}
}

func TestSchedulingCycle_AlgorithmLatencyMetrics(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodVerticalScalingSchedulerPreemption, true)
	metrics.Register()

	tests := []struct {
		name                         string
		pod                          *v1.Pod
		addPodToCache                bool
		wantSchedulingAlgorithmCount uint64
		wantResizeAlgorithmCount     uint64
	}{
		{
			name: "initial placement pod observes SchedulingAlgorithmLatency and not ResizeSchedulingAlgorithmLatency",
			pod: st.MakePod().Name("p-initial").Namespace(v1.NamespaceDefault).UID("p-initial-uid").
				Req(map[v1.ResourceName]string{v1.ResourceCPU: "100m", v1.ResourceMemory: "100"}).Obj(),
			wantSchedulingAlgorithmCount: 1,
			wantResizeAlgorithmCount:     0,
		},
		{
			name: "deferred resize pod observes ResizeSchedulingAlgorithmLatency and not SchedulingAlgorithmLatency",
			pod: st.MakePod().Name("p-resize").Namespace(v1.NamespaceDefault).UID("p-resize-uid").Node("node1").
				Req(map[v1.ResourceName]string{v1.ResourceCPU: "100m", v1.ResourceMemory: "100"}).
				Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj(),
			addPodToCache:                true,
			wantSchedulingAlgorithmCount: 0,
			wantResizeAlgorithmCount:     1,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			logger, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			testRegistry := componentmetrics.NewKubeRegistry()
			testRegistry.MustRegister(metrics.SchedulingAlgorithmLatency, metrics.ResizeSchedulingAlgorithmLatency)

			node := st.MakeNode().Name("node1").Capacity(map[v1.ResourceName]string{
				v1.ResourceCPU:    "200m",
				v1.ResourceMemory: "200",
				v1.ResourcePods:   "10",
			}).Obj()

			cache := internalcache.New(ctx, nil, false, false)
			cache.AddNode(logger, node)
			if tc.addPodToCache {
				if err := cache.AddPod(logger, tc.pod); err != nil {
					t.Fatalf("AddPod failed: %v", err)
				}
			}
			snapshot := internalcache.NewEmptySnapshot()

			client := clientsetfake.NewClientset(tc.pod, node)
			informerFactory := informers.NewSharedInformerFactory(client, 0)
			fts := feature.NewSchedulerFeaturesFromGates(utilfeature.DefaultFeatureGate)
			registerPlugins := []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterPluginAsExtensions(nodename.Name, frameworkruntime.FactoryAdapter(fts, nodename.New), "PreFilter", "Filter"),
				tf.RegisterPluginAsExtensions(noderesources.Name, frameworkruntime.FactoryAdapter(fts, noderesources.NewFit), "PreFilter", "Filter"),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
				tf.RegisterPluginAsExtensions(deferredpodscheduling.Name, frameworkruntime.FactoryAdapter(fts, deferredpodscheduling.New), "PreFilter", "Filter", "Bind"),
			}

			schedFramework, err := tf.NewFramework(
				ctx,
				registerPlugins,
				testSchedulerName,
				frameworkruntime.WithClientSet(client),
				frameworkruntime.WithSnapshotSharedLister(snapshot),
				frameworkruntime.WithMutableSnapshotLister(snapshot),
				frameworkruntime.WithInformerFactory(informerFactory),
				frameworkruntime.WithPodNominator(internalqueue.NewSchedulingQueue(nil, informerFactory)),
			)
			if err != nil {
				t.Fatalf("NewFramework failed: %v", err)
			}

			sched := &Scheduler{
				Cache:            cache,
				nodeInfoSnapshot: snapshot,
				Profiles:         profile.Map{testSchedulerName: schedFramework},
				inPlacePodVerticalScalingSchedulerPreemptionEnabled: true,
			}
			initTestAlgorithm(t, sched)

			informerFactory.Start(ctx.Done())
			informerFactory.WaitForCacheSync(ctx.Done())

			getHistogramSampleCount := func(name string) uint64 {
				mfs, err := testRegistry.Gather()
				if err != nil {
					t.Fatalf("Gather() failed: %v", err)
				}
				for _, mf := range mfs {
					if mf.GetName() == name {
						var count uint64
						for _, m := range mf.GetMetric() {
							count += m.GetHistogram().GetSampleCount()
						}
						return count
					}
				}
				return 0
			}

			schedAlgoBefore := getHistogramSampleCount("scheduler_scheduling_algorithm_duration_seconds")
			resizeAlgoBefore := getHistogramSampleCount("scheduler_resize_scheduling_algorithm_duration_seconds")

			state := framework.NewCycleState()
			podInfo := queuedPodInfoForPod(tc.pod)

			_, _, status := sched.schedulingCycle(ctx, state, schedFramework, podInfo, time.Now(), framework.NewPodsToActivate())
			if !status.IsSuccess() {
				t.Fatalf("expected schedulingCycle to succeed, got status: %v", status)
			}

			schedAlgoAfter := getHistogramSampleCount("scheduler_scheduling_algorithm_duration_seconds")
			resizeAlgoAfter := getHistogramSampleCount("scheduler_resize_scheduling_algorithm_duration_seconds")

			if got := schedAlgoAfter - schedAlgoBefore; got != tc.wantSchedulingAlgorithmCount {
				t.Errorf("SchedulingAlgorithmLatency count delta = %d, want %d", got, tc.wantSchedulingAlgorithmCount)
			}
			if got := resizeAlgoAfter - resizeAlgoBefore; got != tc.wantResizeAlgorithmCount {
				t.Errorf("ResizeSchedulingAlgorithmLatency count delta = %d, want %d", got, tc.wantResizeAlgorithmCount)
			}
		})
	}
}

// histogramSampleCountAndSum returns the total sample count and sum of the
// histogram called name in the registry, across all series whose labels contain
// every entry of labels. It returns zeros if no series matches.
func histogramSampleCountAndSum(t *testing.T, registry componentmetrics.KubeRegistry, name string, labels map[string]string) (uint64, float64) {
	t.Helper()
	mfs, err := registry.Gather()
	if err != nil {
		t.Fatalf("Gather() failed: %v", err)
	}
	var count uint64
	var sum float64
	for _, mf := range mfs {
		if mf.GetName() != name {
			continue
		}
		for _, m := range mf.GetMetric() {
			got := map[string]string{}
			for _, lp := range m.GetLabel() {
				got[lp.GetName()] = lp.GetValue()
			}
			matches := true
			for k, v := range labels {
				if got[k] != v {
					matches = false
					break
				}
			}
			if !matches {
				continue
			}
			count += m.GetHistogram().GetSampleCount()
			sum += m.GetHistogram().GetSampleSum()
		}
	}
	return count, sum
}

// TestBindingCycleRecordsPodSchedulingMetrics verifies the behavior of
// scheduler_pod_scheduling_attempts and scheduler_pod_scheduling_sli_duration_seconds:
// a successful binding cycle observes the number of attempts and the e2e latency
// (labeled with the attempts, capped at "15+"), while a failed binding observes neither.
func TestBindingCycleRecordsPodSchedulingMetrics(t *testing.T) {
	metrics.Register()

	tests := []struct {
		name string
		// attempts is the number of scheduling attempts of the pod when it gets bound.
		attempts int
		// withoutInitialAttemptTimestamp unsets the initial attempt timestamp of the pod.
		withoutInitialAttemptTimestamp bool
		bindFails                      bool
		wantAttemptsLabel              string
		wantAttemptsCount              uint64
		wantAttemptsSum                float64
		wantSLICount                   uint64
	}{
		{
			name:              "scheduled on the first attempt",
			attempts:          1,
			wantAttemptsLabel: "1",
			wantAttemptsCount: 1,
			wantAttemptsSum:   1,
			wantSLICount:      1,
		},
		{
			name:              "scheduled after several attempts",
			attempts:          3,
			wantAttemptsLabel: "3",
			wantAttemptsCount: 1,
			wantAttemptsSum:   3,
			wantSLICount:      1,
		},
		{
			name:              "attempts just below the label cap",
			attempts:          14,
			wantAttemptsLabel: "14",
			wantAttemptsCount: 1,
			wantAttemptsSum:   14,
			wantSLICount:      1,
		},
		{
			name:              "attempts at the label cap are reported as 15+",
			attempts:          15,
			wantAttemptsLabel: "15+",
			wantAttemptsCount: 1,
			wantAttemptsSum:   15,
			wantSLICount:      1,
		},
		{
			name:              "attempts above the label cap are reported as 15+",
			attempts:          42,
			wantAttemptsLabel: "15+",
			wantAttemptsCount: 1,
			wantAttemptsSum:   42,
			wantSLICount:      1,
		},
		{
			name:                           "missing initial attempt timestamp skips only the SLI duration",
			attempts:                       2,
			withoutInitialAttemptTimestamp: true,
			wantAttemptsLabel:              "2",
			wantAttemptsCount:              1,
			wantAttemptsSum:                2,
			wantSLICount:                   0,
		},
		{
			name:              "failed binding observes neither metric",
			attempts:          2,
			bindFails:         true,
			wantAttemptsLabel: "2",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			logger, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			// The metrics are global and shared with other tests, so only the delta
			// between the values before and after the binding cycle is verified.
			testRegistry := componentmetrics.NewKubeRegistry()
			testRegistry.MustRegister(metrics.PodSchedulingAttempts, metrics.PodSchedulingSLIDuration)
			sliLabels := map[string]string{"attempts": tc.wantAttemptsLabel}
			attemptsCountBefore, attemptsSumBefore := histogramSampleCountAndSum(t, testRegistry, "scheduler_pod_scheduling_attempts", nil)
			sliCountBefore, sliSumBefore := histogramSampleCountAndSum(t, testRegistry, "scheduler_pod_scheduling_sli_duration_seconds", sliLabels)
			allSLICountBefore, _ := histogramSampleCountAndSum(t, testRegistry, "scheduler_pod_scheduling_sli_duration_seconds", nil)

			pod := st.MakePod().Name("p").Namespace(v1.NamespaceDefault).UID("p-uid").SchedulerName(testSchedulerName).Obj()
			node := st.MakeNode().Name("node1").Obj()
			client := clientsetfake.NewClientset(pod, node)
			if tc.bindFails {
				client.PrependReactor("create", "pods", func(action clienttesting.Action) (bool, runtime.Object, error) {
					if action.GetSubresource() != "binding" {
						return false, nil, nil
					}
					return true, nil, errors.New("binding failed")
				})
			}
			informerFactory := informers.NewSharedInformerFactory(client, 0)

			schedFramework, err := tf.NewFramework(ctx,
				[]tf.RegisterPluginFunc{
					tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
					tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
				},
				testSchedulerName,
				frameworkruntime.WithClientSet(client),
				frameworkruntime.WithEventRecorder(events.NewFakeRecorder(10)),
				frameworkruntime.WithInformerFactory(informerFactory),
				frameworkruntime.WithWaitingPods(frameworkruntime.NewWaitingPodsMap()),
				frameworkruntime.WithPodsInPreBind(frameworkruntime.NewPodsInPreBindMap()),
			)
			if err != nil {
				t.Fatalf("NewFramework failed: %v", err)
			}

			ar := metrics.NewMetricsAsyncRecorder(10, time.Second, ctx.Done())
			queue := internalqueue.NewSchedulingQueue(nil, informerFactory, internalqueue.WithMetricsRecorder(ar))
			sched := &Scheduler{
				logger:           logger,
				client:           client,
				Cache:            internalcache.New(ctx, nil, false, false),
				nodeInfoSnapshot: internalcache.NewEmptySnapshot(),
				SchedulingQueue:  queue,
				Profiles:         profile.Map{testSchedulerName: schedFramework},
			}

			// Pop the pod from the queue so that it is in flight, as it is in a real binding cycle.
			queue.Add(ctx, pod)
			popped, err := queue.Pop(logger)
			if err != nil {
				t.Fatalf("Pop: %v", err)
			}
			podInfo := popped.(*framework.QueuedPodInfo)
			podInfo.Attempts = tc.attempts
			if tc.withoutInitialAttemptTimestamp {
				podInfo.InitialAttemptTimestamp = nil
			} else {
				podInfo.InitialAttemptTimestamp = new(time.Now().Add(-2 * time.Second))
			}

			status := sched.bindingCycle(ctx, framework.NewCycleState(), schedFramework, ScheduleResult{SuggestedHost: "node1"}, podInfo, time.Now(), framework.NewPodsToActivate())
			if tc.bindFails == status.IsSuccess() {
				t.Fatalf("bindingCycle returned status %v, bindFails=%v", status, tc.bindFails)
			}

			attemptsCountAfter, attemptsSumAfter := histogramSampleCountAndSum(t, testRegistry, "scheduler_pod_scheduling_attempts", nil)
			if got := attemptsCountAfter - attemptsCountBefore; got != tc.wantAttemptsCount {
				t.Errorf("scheduler_pod_scheduling_attempts sample count delta = %d, want %d", got, tc.wantAttemptsCount)
			}
			if got := attemptsSumAfter - attemptsSumBefore; got != tc.wantAttemptsSum {
				t.Errorf("scheduler_pod_scheduling_attempts sample sum delta = %v, want %v", got, tc.wantAttemptsSum)
			}

			sliCountAfter, sliSumAfter := histogramSampleCountAndSum(t, testRegistry, "scheduler_pod_scheduling_sli_duration_seconds", sliLabels)
			allSLICountAfter, _ := histogramSampleCountAndSum(t, testRegistry, "scheduler_pod_scheduling_sli_duration_seconds", nil)
			if got := sliCountAfter - sliCountBefore; got != tc.wantSLICount {
				t.Errorf("scheduler_pod_scheduling_sli_duration_seconds{attempts=%q} sample count delta = %d, want %d", tc.wantAttemptsLabel, got, tc.wantSLICount)
			}
			// No other attempts label may be touched.
			if got := allSLICountAfter - allSLICountBefore; got != tc.wantSLICount {
				t.Errorf("scheduler_pod_scheduling_sli_duration_seconds sample count delta across all labels = %d, want %d", got, tc.wantSLICount)
			}
			// The pod entered the queue two seconds ago, so the observed latency must cover that.
			if tc.wantSLICount > 0 {
				if got := sliSumAfter - sliSumBefore; got < 1.9 {
					t.Errorf("scheduler_pod_scheduling_sli_duration_seconds{attempts=%q} sample sum delta = %v, want at least 1.9", tc.wantAttemptsLabel, got)
				}
			}
		})
	}
}

// TestRunFailureHandlerPreparesNominations checks that the nomination which
// the FailureHandler applies reaches AddNomination with what PrepareNomination
// returned for it, and that nothing is kept after the call, also when the pod
// got deleted and therefore not nominated.
func TestRunFailureHandlerPreparesNominations(t *testing.T) {
	nominated := &fwk.NominatingInfo{NominatingMode: fwk.ModeOverride, NominatedNodeName: "node1"}
	tests := []struct {
		name           string
		nominatingInfo *fwk.NominatingInfo
		deleted        bool
		wantCalls      []string
	}{
		{
			name:           "nominated by PostFilter",
			nominatingInfo: nominated,
			wantCalls: []string{
				"PrepareNomination ns/foo node1 assigned=",
				"AddNomination ns/foo node1 assigned= prepared=prepared ns/foo node1",
			},
		},
		{
			name:           "deleted",
			nominatingInfo: nominated,
			deleted:        true,
			wantCalls:      []string{"PrepareNomination ns/foo node1 assigned="},
		},
		{
			name:           "nomination cleared",
			nominatingInfo: clearNominatedNode,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DRAPreemption, true)
			logger, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			pod := st.MakePod().Name("foo").Namespace("ns").UID("foo").SchedulerName(testSchedulerName).Obj()
			client := clientsetfake.NewClientset(pod)
			if tt.deleted {
				client = clientsetfake.NewClientset()
			}
			informerFactory := informers.NewSharedInformerFactory(client, 0)
			eventBroadcaster := events.NewBroadcaster(&events.EventSinkImpl{Interface: client.EventsV1()})
			nominationExtensions := &tf.FakeNominationExtensionsPlugin{}
			schedFramework, err := tf.NewFramework(ctx,
				[]tf.RegisterPluginFunc{
					tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
					tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
					tf.RegisterPreFilterPlugin(nominationExtensions.Name(), tf.NewFakeNominationExtensionsPlugin(nominationExtensions)),
				},
				testSchedulerName,
				frameworkruntime.WithClientSet(client),
				frameworkruntime.WithEventRecorder(eventBroadcaster.NewRecorder(scheme.Scheme, testSchedulerName)),
				frameworkruntime.WithInformerFactory(informerFactory),
			)
			if err != nil {
				t.Fatal(err)
			}
			ar := metrics.NewMetricsAsyncRecorder(10, time.Second, ctx.Done())
			queue := internalqueue.NewSchedulingQueue(nil, informerFactory, internalqueue.WithMetricsRecorder(ar),
				internalqueue.WithNominationChangeHandler(newNominationChangeHandler(profile.Map{testSchedulerName: schedFramework})))
			sched := &Scheduler{client: client, SchedulingQueue: queue}
			sched.FailureHandler = sched.handleSchedulingFailure
			informerFactory.StartWithContext(ctx)
			informerFactory.WaitForCacheSyncWithContext(ctx)

			queue.Add(ctx, pod)
			popped, err := queue.Pop(logger)
			if err != nil {
				t.Fatalf("Pop: %v", err)
			}
			sched.runFailureHandler(ctx, schedFramework, framework.NewCycleState(), popped.(*framework.QueuedPodInfo), fwk.NewStatus(fwk.Unschedulable, "no fit"), tt.nominatingInfo, time.Now())
			if diff := cmp.Diff(tt.wantCalls, nominationExtensions.Calls()); diff != "" {
				t.Errorf("Unexpected NominationExtensions calls (-want,+got):\n%s", diff)
			}

			schedFramework.RunNominationExtensionsAddNomination(ctx, pod, "node1")
			calls := nominationExtensions.Calls()
			if want := "AddNomination ns/foo node1 assigned= prepared=<nil>"; calls[len(calls)-1] != want {
				t.Errorf("A later nomination got %q, want %q", calls[len(calls)-1], want)
			}
		})
	}
}
