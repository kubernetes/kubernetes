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

package preemption

import (
	"context"
	"errors"
	"fmt"
	"math/rand"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"

	v1 "k8s.io/api/core/v1"
	policy "k8s.io/api/policy/v1"
	schedulingv1beta1 "k8s.io/api/scheduling/v1beta1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/client-go/informers"
	clientsetfake "k8s.io/client-go/kubernetes/fake"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	"k8s.io/klog/v2"
	"k8s.io/klog/v2/ktesting"
	fwk "k8s.io/kube-scheduler/framework"
	"k8s.io/kubernetes/pkg/features"
	internalcache "k8s.io/kubernetes/pkg/scheduler/backend/cache"
	internalqueue "k8s.io/kubernetes/pkg/scheduler/backend/queue"
	"k8s.io/kubernetes/pkg/scheduler/framework"
	"k8s.io/kubernetes/pkg/scheduler/framework/parallelize"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/defaultbinder"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/feature"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/interpodaffinity"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/nodeports"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/noderesources"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/podtopologyspread"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/queuesort"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/tainttoleration"
	frameworkruntime "k8s.io/kubernetes/pkg/scheduler/framework/runtime"
	st "k8s.io/kubernetes/pkg/scheduler/testing"
	tf "k8s.io/kubernetes/pkg/scheduler/testing/framework"
)

const (
	reprieveTestNamespace = "default"
	reprieveTestPriority  = int32(1000)
	reprieveCounterName   = "ReprieveCounter"
	slotsPluginName       = "Slots"
	globalFilterName      = "GlobalFilter"
	slotsLabel            = "slots"
)

// reprieveVictimsLegacy re-evaluates every proposed assignment for every victim, as the reprieval did before it
// used scheduling scopes. Tests use it as the reference for reprieveVictims.
func reprieveVictimsLegacy(ev *PodGroupEvaluator, ctx context.Context, potentialVictims []fwk.PreemptionVictim, validAssignment []fwk.ProposedAssignment, reprieveFilter fwk.ReprieveFilter) (*reprieveResult, error) {
	logger := klog.FromContext(ctx)
	mutableLister := ev.Handle.MutableSnapshotSharedLister()

	addVictimPodsWithPreFilter := func(v fwk.PreemptionVictim, preemptorAssignments []fwk.ProposedAssignment) error {
		for _, pi := range v.Pods() {
			nodeInfo, err := mutableLister.NodeInfos().Get(pi.GetPod().Spec.NodeName)
			if err != nil {
				return err
			}
			if err := mutableLister.AddPod(pi, pi.GetPod().Spec.NodeName); err != nil {
				return err
			}
			for _, assignment := range preemptorAssignments {
				status := ev.Handle.RunPreFilterExtensionAddPod(ctx, assignment.GetCycleState(), assignment.GetPod(), pi, nodeInfo)
				if !status.IsSuccess() {
					return status.AsError()
				}
			}
		}
		return nil
	}

	removeVictimPodsWithPreFilter := func(v fwk.PreemptionVictim, preemptorAssignments []fwk.ProposedAssignment) error {
		for _, pi := range v.Pods() {
			nodeInfo, err := mutableLister.NodeInfos().Get(pi.GetPod().Spec.NodeName)
			if err != nil {
				return err
			}
			if err := mutableLister.RemovePod(logger, pi.GetPod(), pi.GetPod().Spec.NodeName); err != nil {
				return err
			}
			for _, assignment := range preemptorAssignments {
				status := ev.Handle.RunPreFilterExtensionRemovePod(ctx, assignment.GetCycleState(), assignment.GetPod(), pi, nodeInfo)
				if !status.IsSuccess() {
					return status.AsError()
				}
			}
		}
		return nil
	}

	reprieveVictim := func(v fwk.PreemptionVictim, preemptorAssignments []fwk.ProposedAssignment) (fits bool, err error) {
		ok, err := reprieveFilter.ShouldAttemptReprieval(ctx, v)
		if err != nil {
			return false, err
		}
		if !ok {
			return false, nil
		}
		if err = addVictimPodsWithPreFilter(v, preemptorAssignments); err != nil {
			return false, err
		}
		cleanupFns := []func() error{}
		defer func() {
			for i := len(cleanupFns) - 1; i >= 0; i-- {
				if cleanupErr := cleanupFns[i](); cleanupErr != nil {
					err = errors.Join(err, cleanupErr)
				}
			}
		}()
		for _, assignment := range preemptorAssignments {
			nodeInfo, err := mutableLister.NodeInfos().Get(assignment.GetNodeName())
			if err != nil {
				return false, err
			}
			s := ev.Handle.RunFilterPluginsWithNominatedPods(ctx, assignment.GetCycleState(), assignment.GetPod(), nodeInfo)
			if !s.IsSuccess() {
				if err = removeVictimPodsWithPreFilter(v, preemptorAssignments); err != nil {
					return false, err
				}
				return false, nil
			}
			podInfo, err := assumedPreemptorPodInfo(assignment)
			if err != nil {
				return false, err
			}
			if err = mutableLister.AddPod(podInfo, assignment.GetNodeName()); err != nil {
				return false, err
			}
			ev.Handle.RunReservePluginsReserve(ctx, assignment.GetCycleState(), assignment.GetPod(), nodeInfo.Node().GetName())
			cleanupFns = append(cleanupFns, func() error {
				ev.Handle.RunReservePluginsUnreserve(ctx, assignment.GetCycleState(), assignment.GetPod(), nodeInfo.Node().GetName())
				return mutableLister.RemovePod(logger, assignment.GetPod(), assignment.GetNodeName())
			})
		}
		if err = reprieveFilter.OnVictimReprieved(ctx, v); err != nil {
			return false, err
		}
		return true, nil
	}

	result := &reprieveResult{}
	for _, v := range slices.Backward(potentialVictims) {
		if fits, err := reprieveVictim(v, validAssignment); err != nil {
			return nil, err
		} else if !fits {
			result.victimsToPreempt = append(result.victimsToPreempt, v)
			result.numViolatingVictims += v.NumPDBViolations()
		}
	}
	return result, nil
}

// reprieveCounters records the calls made by the full reprieval pipeline.
type reprieveCounters struct {
	addPod    int
	removePod int
	reserve   int
	// filters records every Filter call as "pod@node/number of pods on the node".
	filters []string
}

// reprieveCounterPlugin is a node-local plugin that records PreFilterExtensions, Filter and Reserve calls.
// Having PreFilterExtensions and Reserve, it never runs in the node-local probe.
type reprieveCounterPlugin struct {
	counters *reprieveCounters
}

var _ fwk.ScopedPlugin = &reprieveCounterPlugin{}
var _ fwk.PreFilterPlugin = &reprieveCounterPlugin{}
var _ fwk.FilterPlugin = &reprieveCounterPlugin{}
var _ fwk.ReservePlugin = &reprieveCounterPlugin{}

func (pl *reprieveCounterPlugin) Name() string { return reprieveCounterName }

func (pl *reprieveCounterPlugin) Scope() fwk.SchedulingScope { return fwk.NodeLocalScope() }

func (pl *reprieveCounterPlugin) PreFilter(_ context.Context, _ fwk.CycleState, _ *v1.Pod, _ []fwk.NodeInfo) (*fwk.PreFilterResult, *fwk.Status) {
	return nil, nil
}

func (pl *reprieveCounterPlugin) PreFilterExtensions() fwk.PreFilterExtensions { return pl }

func (pl *reprieveCounterPlugin) AddPod(_ context.Context, _ fwk.CycleState, _ *v1.Pod, _ fwk.PodInfo, _ fwk.NodeInfo) *fwk.Status {
	pl.counters.addPod++
	return nil
}

func (pl *reprieveCounterPlugin) RemovePod(_ context.Context, _ fwk.CycleState, _ *v1.Pod, _ fwk.PodInfo, _ fwk.NodeInfo) *fwk.Status {
	pl.counters.removePod++
	return nil
}

func (pl *reprieveCounterPlugin) Filter(_ context.Context, _ fwk.CycleState, pod *v1.Pod, nodeInfo fwk.NodeInfo) *fwk.Status {
	pl.counters.filters = append(pl.counters.filters, fmt.Sprintf("%s@%s/%d", pod.Name, nodeInfo.Node().Name, len(nodeInfo.GetPods())))
	return nil
}

func (pl *reprieveCounterPlugin) Reserve(_ context.Context, _ fwk.CycleState, _ *v1.Pod, _ string) *fwk.Status {
	pl.counters.reserve++
	return nil
}

func (pl *reprieveCounterPlugin) Unreserve(_ context.Context, _ fwk.CycleState, _ *v1.Pod, _ string) {
}

// slotsPlugin is a node-local Filter plugin that fits as many pods on a node as its slots label says.
// It runs in the node-local probe.
type slotsPlugin struct{}

var _ fwk.ScopedPlugin = &slotsPlugin{}
var _ fwk.FilterPlugin = &slotsPlugin{}

func (pl *slotsPlugin) Name() string { return slotsPluginName }

func (pl *slotsPlugin) Scope() fwk.SchedulingScope { return fwk.NodeLocalScope() }

func (pl *slotsPlugin) Filter(_ context.Context, _ fwk.CycleState, _ *v1.Pod, nodeInfo fwk.NodeInfo) *fwk.Status {
	slots, err := strconv.Atoi(nodeInfo.Node().Labels[slotsLabel])
	if err != nil {
		return fwk.AsStatus(err)
	}
	if len(nodeInfo.GetPods()) >= slots {
		return fwk.NewStatus(fwk.Unschedulable, "no free slot")
	}
	return nil
}

// globalFilterPlugin accepts every pod, but it doesn't report a scope, so every pod becomes ScopeGlobal.
type globalFilterPlugin struct{}

func (pl *globalFilterPlugin) Name() string { return globalFilterName }

func (pl *globalFilterPlugin) Filter(_ context.Context, _ fwk.CycleState, _ *v1.Pod, _ fwk.NodeInfo) *fwk.Status {
	return nil
}

// recordingReprieveFilter allows a limited number of reprieves and records its calls.
type recordingReprieveFilter struct {
	remaining int
	calls     *[]string
}

func (f *recordingReprieveFilter) ShouldAttemptReprieval(_ context.Context, v fwk.PreemptionVictim) (bool, error) {
	*f.calls = append(*f.calls, "attempt "+toPodNames(v.Pods()))
	return f.remaining > 0, nil
}

func (f *recordingReprieveFilter) OnVictimReprieved(_ context.Context, v fwk.PreemptionVictim) error {
	*f.calls = append(*f.calls, "reprieved "+toPodNames(v.Pods()))
	f.remaining--
	return nil
}

func reprieveCounterPluginFunc(counters *reprieveCounters) tf.RegisterPluginFunc {
	return tf.RegisterPluginAsExtensions(reprieveCounterName, func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
		return &reprieveCounterPlugin{counters: counters}, nil
	}, "PreFilter", "Filter", "Reserve")
}

func slotsPluginFunc() tf.RegisterPluginFunc {
	return tf.RegisterFilterPlugin(slotsPluginName, func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
		return &slotsPlugin{}, nil
	})
}

func globalFilterPluginFunc() tf.RegisterPluginFunc {
	return tf.RegisterFilterPlugin(globalFilterName, func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
		return &globalFilterPlugin{}, nil
	})
}

func interPodAffinityPluginFunc(hostnameFastPath bool) tf.RegisterPluginFunc {
	fts := feature.Features{EnableInterPodAffinityHostnameFastPath: hostnameFastPath}
	return tf.RegisterPluginAsExtensions(interpodaffinity.Name, frameworkruntime.FactoryAdapter(fts, interpodaffinity.New), "PreFilter", "Filter")
}

// inTreeReprievePlugins returns the in-tree Filter plugins used by the randomized reprieval tests,
// with a node-local Reserve plugin like the one of DefaultPreemption.
func inTreeReprievePlugins(hostnameFastPath bool, counters *reprieveCounters) []tf.RegisterPluginFunc {
	fts := feature.Features{EnableInterPodAffinityHostnameFastPath: hostnameFastPath}
	return []tf.RegisterPluginFunc{
		tf.RegisterPluginAsExtensions(tainttoleration.Name, frameworkruntime.FactoryAdapter(fts, tainttoleration.New), "Filter"),
		tf.RegisterPluginAsExtensions(nodeports.Name, frameworkruntime.FactoryAdapter(fts, nodeports.New), "PreFilter", "Filter"),
		tf.RegisterPluginAsExtensions(noderesources.Name, frameworkruntime.FactoryAdapter(fts, noderesources.NewFit), "PreFilter", "Filter"),
		tf.RegisterPluginAsExtensions(podtopologyspread.Name, frameworkruntime.FactoryAdapter(fts, podtopologyspread.New), "PreFilter", "Filter"),
		interPodAffinityPluginFunc(hostnameFastPath),
		reprieveCounterPluginFunc(counters),
	}
}

// reprieveTestCase describes a pod group preemption whose preemptor pods are scheduled by running the plugins.
type reprieveTestCase struct {
	nodes      []*v1.Node
	pods       []*v1.Pod
	podGroups  []*schedulingv1beta1.PodGroup
	pdbs       []*policy.PodDisruptionBudget
	preemptors []*v1.Pod
	// candidateNodes lists, for every preemptor pod, the nodes to try in order.
	// The pod is assigned to the first one that passes Filter.
	candidateNodes [][]string
	newPlugins     func(counters *reprieveCounters) []tf.RegisterPluginFunc
	// maxReprieves limits the number of reprieved victims when it is not negative.
	maxReprieves int
	// reprieveFilterCalls records the calls of the reprieve filter when maxReprieves is not negative.
	reprieveFilterCalls *[]string
}

func (tc *reprieveTestCase) deepCopy() reprieveTestCase {
	out := *tc
	out.nodes = make([]*v1.Node, len(tc.nodes))
	for i, n := range tc.nodes {
		out.nodes[i] = n.DeepCopy()
	}
	out.pods = make([]*v1.Pod, len(tc.pods))
	for i, p := range tc.pods {
		out.pods[i] = p.DeepCopy()
	}
	out.podGroups = make([]*schedulingv1beta1.PodGroup, len(tc.podGroups))
	for i, pg := range tc.podGroups {
		out.podGroups[i] = pg.DeepCopy()
	}
	out.pdbs = make([]*policy.PodDisruptionBudget, len(tc.pdbs))
	for i, pdb := range tc.pdbs {
		out.pdbs[i] = pdb.DeepCopy()
	}
	out.preemptors = make([]*v1.Pod, len(tc.preemptors))
	for i, p := range tc.preemptors {
		out.preemptors[i] = p.DeepCopy()
	}
	return out
}

// reprieveTestOutcome is everything that pod group preemption decides.
type reprieveTestOutcome struct {
	Code fwk.Code
	// Victims are the preempted victims in the order of reprieval, each with the sorted names of its pods.
	Victims          []string
	NumPDBViolations int64
	Disruptions      map[fwk.EntityKeyType]int
	Nominations      map[string]string
}

type reprieveImpl = func(*PodGroupEvaluator, context.Context, []fwk.PreemptionVictim, []fwk.ProposedAssignment, fwk.ReprieveFilter) (*reprieveResult, error)

// runReprieveTest runs pod group preemption with the given reprieval implementation. It returns the outcome,
// the reprieval stats, and the calls recorded by reprieveCounterPlugin during the reprieval.
func runReprieveTest(t *testing.T, original reprieveTestCase, impl reprieveImpl) (reprieveTestOutcome, reprieveStats, reprieveCounters) {
	t.Helper()
	tc := original.deepCopy()
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.GenericWorkload, true)

	var stats reprieveStats
	var preempted []fwk.PreemptionVictim
	defaultReprieveVictims := reprieveVictimsFunc
	reprieveVictimsFunc = func(ev *PodGroupEvaluator, ctx context.Context, victims []fwk.PreemptionVictim, assignments []fwk.ProposedAssignment, reprieveFilter fwk.ReprieveFilter) (*reprieveResult, error) {
		result, err := impl(ev, ctx, victims, assignments, reprieveFilter)
		if result != nil {
			stats = result.stats
			preempted = result.victimsToPreempt
		}
		return result, err
	}
	defer func() {
		reprieveVictimsFunc = defaultReprieveVictims
	}()

	logger, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	var objs []runtime.Object
	for _, n := range tc.nodes {
		objs = append(objs, n)
	}
	for _, p := range append(slices.Clone(tc.pods), tc.preemptors...) {
		objs = append(objs, p)
	}
	for _, pdb := range tc.pdbs {
		objs = append(objs, pdb)
	}
	informerFactory := informers.NewSharedInformerFactory(clientsetfake.NewClientset(objs...), 0)
	snapshot := internalcache.NewTestSnapshotWithPodGroups(tc.pods, tc.nodes, tc.podGroups, nil)
	manager := &mockPreemptionManager{}
	if tc.maxReprieves >= 0 {
		calls := tc.reprieveFilterCalls
		if calls == nil {
			calls = &[]string{}
		}
		manager.reprieveFilter = &recordingReprieveFilter{remaining: tc.maxReprieves, calls: calls}
	}
	counters := &reprieveCounters{}
	registeredPlugins := append([]tf.RegisterPluginFunc{
		tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
		tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
	}, tc.newPlugins(counters)...)
	f, err := tf.NewFramework(ctx, registeredPlugins, "",
		frameworkruntime.WithPodNominator(internalqueue.NewSchedulingQueue(nil, informerFactory)),
		frameworkruntime.WithInformerFactory(informerFactory),
		frameworkruntime.WithParallelism(parallelize.DefaultParallelism),
		frameworkruntime.WithSnapshotSharedLister(snapshot),
		frameworkruntime.WithMutableSnapshotLister(snapshot),
		frameworkruntime.WithLogger(logger),
		frameworkruntime.WithPreemptionManager(func(fh fwk.Handle) fwk.PreemptionManager {
			m := NewPreemptionManager(fh, feature.NewSchedulerFeaturesFromGates(utilfeature.DefaultFeatureGate))
			manager.PreemptionManager = m
			manager.PreemptionExecutor = m.Executor()
			return manager
		}),
	)
	if err != nil {
		t.Fatal(err)
	}
	informerFactory.StartWithContext(ctx)
	informerFactory.WaitForCacheSyncWithContext(ctx)

	// schedulingFunc assigns preemptor pods like the pod group scheduling cycle: it runs PreFilter for each pod
	// with the previous pods assumed and reserved, assigns the pod to the first feasible candidate node, and
	// reverts all assumptions at the end.
	schedulingFunc := func(ctx context.Context, state fwk.PodGroupCycleState) (*fwk.PodGroupAssignments, *fwk.Status) {
		var assignments []fwk.ProposedAssignment
		defer func() {
			for _, a := range slices.Backward(assignments) {
				f.RunReservePluginsUnreserve(ctx, a.GetCycleState(), a.GetPod(), a.GetNodeName())
				if err := snapshot.RemovePod(logger, a.GetPod(), a.GetNodeName()); err != nil {
					t.Errorf("Failed to revert the assumed pod %s: %v", a.GetPod().Name, err)
				}
			}
			*counters = reprieveCounters{}
		}()
		for i, pod := range tc.preemptors {
			cycleState := framework.NewCycleState()
			cycleState.SetPodGroupCycleState(state)
			if _, status, _ := f.RunPreFilterPlugins(ctx, cycleState, pod); !status.IsSuccess() {
				return nil, fwk.NewStatus(fwk.Unschedulable, fmt.Sprintf("PreFilter rejected pod %s: %v", pod.Name, status))
			}
			nodeName := ""
			for _, candidate := range tc.candidateNodes[i] {
				nodeInfo, err := snapshot.NodeInfos().Get(candidate)
				if err != nil {
					return nil, fwk.AsStatus(err)
				}
				if f.RunFilterPluginsWithNominatedPods(ctx, cycleState, pod, nodeInfo).IsSuccess() {
					nodeName = candidate
					break
				}
			}
			if nodeName == "" {
				return nil, fwk.NewStatus(fwk.Unschedulable, fmt.Sprintf("pod %s doesn't fit any candidate node", pod.Name))
			}
			assumedPod := pod.DeepCopy()
			assumedPod.Spec.NodeName = nodeName
			podInfo, err := framework.NewPodInfo(assumedPod)
			if err != nil {
				return nil, fwk.AsStatus(err)
			}
			if err := snapshot.AddPod(podInfo, nodeName); err != nil {
				return nil, fwk.AsStatus(err)
			}
			assignments = append(assignments, &mockProposedAssignment{pod: pod, nodeName: nodeName, cycleState: cycleState})
			if status := f.RunReservePluginsReserve(ctx, cycleState, pod, nodeName); !status.IsSuccess() {
				return nil, status
			}
		}
		return &fwk.PodGroupAssignments{ProposedAssignments: slices.Clone(assignments)}, nil
	}

	preemptorGroup := st.MakePodGroup().Namespace(reprieveTestNamespace).Name("preemptor-group").UID("preemptor-group").
		MinCount(int32(len(tc.preemptors))).Priority(reprieveTestPriority).Obj()
	ev := &PodGroupEvaluator{Handle: f}
	if err := snapshot.StartMutations(); err != nil {
		t.Fatal(err)
	}
	res, status := ev.Preempt(ctx, makePodGroupPreemptor(preemptorGroup, tc.preemptors), schedulingFunc)
	if err := snapshot.EndMutations(); err != nil {
		t.Fatal(err)
	}
	if status.Code() == fwk.Error {
		t.Fatalf("Preempt failed: %v", status)
	}

	outcome := reprieveTestOutcome{Code: status.Code()}
	if status.IsSuccess() {
		// The pods of a pod group victim come from a map, so only their set is deterministic.
		for _, v := range preempted {
			var names []string
			for _, pi := range v.Pods() {
				names = append(names, pi.GetPod().Name)
			}
			slices.Sort(names)
			outcome.Victims = append(outcome.Victims, strings.Join(names, ","))
		}
		outcome.NumPDBViolations = manager.candidate.Victims().NumPDBViolations
		outcome.Disruptions = manager.candidate.NumDisruptionsByVictimType()
		outcome.Nominations = make(map[string]string)
		for key, ni := range res.NominatingInfos {
			outcome.Nominations[key.Name] = ni.NominatedNodeName
		}
	}
	return outcome, stats, *counters
}

func reprieveTestNode(name, zone string, slots int) *v1.Node {
	return st.MakeNode().Name(name).Label(v1.LabelHostname, name).Label(v1.LabelTopologyZone, zone).
		Label(slotsLabel, strconv.Itoa(slots)).Obj()
}

func reprieveTestPod(name string) *st.PodWrapper {
	return st.MakePod().Namespace(reprieveTestNamespace).Name(name).UID(name)
}

func TestReprieveVictimsWithScopes(t *testing.T) {
	slotsAndCounter := func(counters *reprieveCounters) []tf.RegisterPluginFunc {
		return []tf.RegisterPluginFunc{reprieveCounterPluginFunc(counters), slotsPluginFunc()}
	}
	withInterPodAffinity := func(hostnameFastPath bool) func(counters *reprieveCounters) []tf.RegisterPluginFunc {
		return func(counters *reprieveCounters) []tf.RegisterPluginFunc {
			return append(slotsAndCounter(counters), interPodAffinityPluginFunc(hostnameFastPath))
		}
	}
	preemptor := func(name string) *v1.Pod {
		return reprieveTestPod(name).Label("app", "p").Priority(reprieveTestPriority).Obj()
	}
	zoneAntiAffinityPreemptor := func(name string) *v1.Pod {
		return reprieveTestPod(name).Label("app", "p").Priority(reprieveTestPriority).
			PodAntiAffinityIn("app", v1.LabelTopologyZone, []string{"x"}, st.PodAntiAffinityWithRequiredReq).Obj()
	}

	tests := []struct {
		name                    string
		tc                      reprieveTestCase
		wantOutcome             reprieveTestOutcome
		wantStats               reprieveStats
		wantCounters            reprieveCounters
		wantReprieveFilterCalls []string
	}{
		{
			name: "node-local preemptors keep victims on other nodes without running plugins",
			tc: reprieveTestCase{
				nodes: []*v1.Node{reprieveTestNode("n1", "a", 1), reprieveTestNode("n2", "a", 1), reprieveTestNode("n3", "a", 1)},
				pods: []*v1.Pod{
					reprieveTestPod("v1").Node("n1").Priority(10).Obj(),
					reprieveTestPod("v2").Node("n2").Priority(20).Obj(),
					reprieveTestPod("v3").Node("n3").Priority(30).Obj(),
				},
				preemptors:     []*v1.Pod{preemptor("p0")},
				candidateNodes: [][]string{{"n1"}},
				newPlugins:     slotsAndCounter,
				maxReprieves:   -1,
			},
			wantOutcome: reprieveTestOutcome{
				Victims:     []string{"v1"},
				Disruptions: map[fwk.EntityKeyType]int{fwk.PodKeyType: 1},
				Nominations: map[string]string{"p0": "n1"},
			},
			wantStats:    reprieveStats{skipped: 2, evaluated: 1, evaluatedAssignments: 1},
			wantCounters: reprieveCounters{addPod: 1, removePod: 1, filters: []string{"p0@n1/1"}},
		},
		{
			name: "reprieve filter is consulted for victims that are kept without running plugins",
			tc: reprieveTestCase{
				nodes: []*v1.Node{reprieveTestNode("n1", "a", 1), reprieveTestNode("n2", "a", 1), reprieveTestNode("n3", "a", 1)},
				pods: []*v1.Pod{
					reprieveTestPod("v1").Node("n1").Priority(10).Obj(),
					reprieveTestPod("v2").Node("n2").Priority(20).Obj(),
					reprieveTestPod("v3").Node("n3").Priority(30).Obj(),
				},
				preemptors:          []*v1.Pod{preemptor("p0")},
				candidateNodes:      [][]string{{"n1"}},
				newPlugins:          slotsAndCounter,
				maxReprieves:        1,
				reprieveFilterCalls: &[]string{},
			},
			wantOutcome: reprieveTestOutcome{
				Victims:     []string{"v2", "v1"},
				Disruptions: map[fwk.EntityKeyType]int{fwk.PodKeyType: 2},
				Nominations: map[string]string{"p0": "n1"},
			},
			wantStats: reprieveStats{skipped: 1},
			wantReprieveFilterCalls: []string{
				"attempt default/v3", "reprieved default/v3", "attempt default/v2", "attempt default/v1",
			},
		},
		{
			name: "multi-node victim on the node of a node-local preemptor adds only its pods on that node",
			tc: reprieveTestCase{
				nodes: []*v1.Node{reprieveTestNode("n1", "a", 2), reprieveTestNode("n2", "a", 1)},
				pods: []*v1.Pod{
					reprieveTestPod("g1").Node("n1").Priority(10).PodGroupName("victim-group").Obj(),
					reprieveTestPod("g2").Node("n2").Priority(10).PodGroupName("victim-group").Obj(),
					reprieveTestPod("v3").Node("n1").Priority(5).Obj(),
				},
				podGroups: []*schedulingv1beta1.PodGroup{
					st.MakePodGroup().Namespace(reprieveTestNamespace).Name("victim-group").UID("victim-group").MinCount(2).DisruptionModeAll().Priority(10).Obj(),
				},
				preemptors:     []*v1.Pod{preemptor("p0")},
				candidateNodes: [][]string{{"n1"}},
				newPlugins:     slotsAndCounter,
				maxReprieves:   -1,
			},
			wantOutcome: reprieveTestOutcome{
				Victims:     []string{"v3"},
				Disruptions: map[fwk.EntityKeyType]int{fwk.PodKeyType: 1},
				Nominations: map[string]string{"p0": "n1"},
			},
			// Evaluating every assignment would also add g2 to the CycleState of p0.
			wantStats:    reprieveStats{evaluated: 2, evaluatedAssignments: 2},
			wantCounters: reprieveCounters{addPod: 2, removePod: 1, reserve: 1, filters: []string{"p0@n1/1", "p0@n1/2"}},
		},
		{
			name: "topology-scoped preemptor keeps victims in other zones and probes victims on its node",
			tc: reprieveTestCase{
				nodes: []*v1.Node{reprieveTestNode("n1", "a", 1), reprieveTestNode("n2", "a", 1), reprieveTestNode("n3", "b", 1)},
				pods: []*v1.Pod{
					reprieveTestPod("v1").Node("n1").Priority(10).Label("app", "y").Obj(),
					reprieveTestPod("va").Node("n2").Priority(20).Label("app", "y").Obj(),
					reprieveTestPod("vb").Node("n3").Priority(30).Label("app", "y").Obj(),
				},
				preemptors:     []*v1.Pod{zoneAntiAffinityPreemptor("p0")},
				candidateNodes: [][]string{{"n1"}},
				newPlugins:     withInterPodAffinity(true),
				maxReprieves:   -1,
			},
			wantOutcome: reprieveTestOutcome{
				Victims:     []string{"v1"},
				Disruptions: map[fwk.EntityKeyType]int{fwk.PodKeyType: 1},
				Nominations: map[string]string{"p0": "n1"},
			},
			// vb is in another zone, va is in the zone of p0, and the probe rejects v1 before PreFilterExtensions run.
			wantStats:    reprieveStats{topologyAssignments: 1, skipped: 1, evaluated: 1, probeRejected: 1, evaluatedAssignments: 1},
			wantCounters: reprieveCounters{addPod: 1, reserve: 1, filters: []string{"p0@n1/0"}},
		},
		{
			name: "global preemptor evaluates every victim",
			tc: reprieveTestCase{
				nodes: []*v1.Node{reprieveTestNode("n1", "a", 1), reprieveTestNode("n2", "a", 1), reprieveTestNode("n3", "b", 1)},
				pods: []*v1.Pod{
					reprieveTestPod("v1").Node("n1").Priority(10).Obj(),
					reprieveTestPod("v2").Node("n2").Priority(20).Obj(),
					reprieveTestPod("v3").Node("n3").Priority(30).Obj(),
				},
				preemptors:     []*v1.Pod{preemptor("p0")},
				candidateNodes: [][]string{{"n1"}},
				newPlugins: func(counters *reprieveCounters) []tf.RegisterPluginFunc {
					return append(slotsAndCounter(counters), globalFilterPluginFunc())
				},
				maxReprieves: -1,
			},
			wantOutcome: reprieveTestOutcome{
				Victims:     []string{"v1"},
				Disruptions: map[fwk.EntityKeyType]int{fwk.PodKeyType: 1},
				Nominations: map[string]string{"p0": "n1"},
			},
			wantStats:    reprieveStats{globalAssignments: 1, evaluated: 2, probeRejected: 1, evaluatedAssignments: 2},
			wantCounters: reprieveCounters{addPod: 2, reserve: 2, filters: []string{"p0@n1/0", "p0@n1/0"}},
		},
		{
			name: "probe that passes falls back to the full pipeline",
			tc: reprieveTestCase{
				nodes: []*v1.Node{reprieveTestNode("n1", "a", 2)},
				pods: []*v1.Pod{
					reprieveTestPod("vx").Node("n1").Priority(10).Label("app", "x").Obj(),
				},
				preemptors:     []*v1.Pod{zoneAntiAffinityPreemptor("p0")},
				candidateNodes: [][]string{{"n1"}},
				newPlugins:     withInterPodAffinity(true),
				maxReprieves:   -1,
			},
			wantOutcome: reprieveTestOutcome{
				Victims:     []string{"vx"},
				Disruptions: map[fwk.EntityKeyType]int{fwk.PodKeyType: 1},
				Nominations: map[string]string{"p0": "n1"},
			},
			wantStats:    reprieveStats{topologyAssignments: 1, evaluated: 1, evaluatedAssignments: 1},
			wantCounters: reprieveCounters{addPod: 1, removePod: 1, filters: []string{"p0@n1/1"}},
		},
		{
			name: "earlier node-local assignment on the node of a topology-scoped one is assumed first",
			tc: reprieveTestCase{
				nodes: []*v1.Node{reprieveTestNode("n1", "a", 3), reprieveTestNode("n2", "a", 1), reprieveTestNode("n3", "b", 1)},
				pods: []*v1.Pod{
					reprieveTestPod("vy").Node("n2").Priority(10).Label("app", "y").Obj(),
					reprieveTestPod("vz").Node("n3").Priority(20).Label("app", "y").Obj(),
				},
				preemptors:     []*v1.Pod{preemptor("p0"), zoneAntiAffinityPreemptor("p1")},
				candidateNodes: [][]string{{"n1"}, {"n1"}},
				newPlugins:     withInterPodAffinity(true),
				maxReprieves:   -1,
			},
			wantOutcome: reprieveTestOutcome{
				Disruptions: map[fwk.EntityKeyType]int{},
				Nominations: map[string]string{"p0": "n1", "p1": "n1"},
			},
			// vz is in another zone. vy shares the zone of p1, so p1 and p0 before it are evaluated, with p0 assumed.
			wantStats:    reprieveStats{topologyAssignments: 1, skipped: 1, evaluated: 1, evaluatedAssignments: 2},
			wantCounters: reprieveCounters{addPod: 2, reserve: 2, filters: []string{"p0@n1/0", "p1@n1/1"}},
		},
		{
			name: "victim whose anti-affinity matches a node-local preemptor in its zone is evaluated",
			tc: reprieveTestCase{
				nodes: []*v1.Node{reprieveTestNode("n1", "a", 1), reprieveTestNode("n2", "a", 1), reprieveTestNode("n3", "b", 1)},
				pods: []*v1.Pod{
					reprieveTestPod("vw").Node("n2").Priority(10).
						PodAntiAffinityIn("app", v1.LabelTopologyZone, []string{"p"}, st.PodAntiAffinityWithRequiredReq).Obj(),
					reprieveTestPod("vq").Node("n3").Priority(20).
						PodAntiAffinityIn("app", v1.LabelTopologyZone, []string{"p"}, st.PodAntiAffinityWithRequiredReq).Obj(),
				},
				// Hostname anti-affinity keeps InterPodAffinity active and node-local with the hostname fast path.
				preemptors: []*v1.Pod{reprieveTestPod("p0").Label("app", "p").Priority(reprieveTestPriority).
					PodAntiAffinityIn("app", v1.LabelHostname, []string{"z"}, st.PodAntiAffinityWithRequiredReq).Obj()},
				candidateNodes: [][]string{{"n1"}},
				newPlugins:     withInterPodAffinity(true),
				maxReprieves:   -1,
			},
			wantOutcome: reprieveTestOutcome{
				Victims:     []string{"vw"},
				Disruptions: map[fwk.EntityKeyType]int{fwk.PodKeyType: 1},
				Nominations: map[string]string{"p0": "n1"},
			},
			// vq's anti-affinity domain has no preemptor, so it is kept without running plugins.
			wantStats:    reprieveStats{skipped: 1, evaluated: 1, evaluatedAssignments: 1, widenedVictims: 1},
			wantCounters: reprieveCounters{addPod: 1, removePod: 1, filters: []string{"p0@n1/0"}},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var legacyFilterCalls []string
			legacyCase := tt.tc
			if tt.tc.reprieveFilterCalls != nil {
				legacyCase.reprieveFilterCalls = &legacyFilterCalls
			}
			legacy, _, _ := runReprieveTest(t, legacyCase, reprieveVictimsLegacy)
			got, stats, counters := runReprieveTest(t, tt.tc, (*PodGroupEvaluator).reprieveVictims)
			if diff := cmp.Diff(legacy, got, cmpopts.EquateEmpty()); diff != "" {
				t.Errorf("Outcome differs from evaluating every assignment (-legacy, +scoped):\n%s", diff)
			}
			if diff := cmp.Diff(tt.wantOutcome, got, cmpopts.EquateEmpty()); diff != "" {
				t.Errorf("Unexpected outcome (-want, +got):\n%s", diff)
			}
			if diff := cmp.Diff(tt.wantStats, stats, cmp.AllowUnexported(reprieveStats{})); diff != "" {
				t.Errorf("Unexpected reprieval stats (-want, +got):\n%s", diff)
			}
			if diff := cmp.Diff(tt.wantCounters, counters, cmp.AllowUnexported(reprieveCounters{}), cmpopts.EquateEmpty()); diff != "" {
				t.Errorf("Unexpected plugin calls (-want, +got):\n%s", diff)
			}
			if tt.tc.reprieveFilterCalls != nil {
				if diff := cmp.Diff(tt.wantReprieveFilterCalls, *tt.tc.reprieveFilterCalls); diff != "" {
					t.Errorf("Unexpected reprieve filter calls (-want, +got):\n%s", diff)
				}
				if diff := cmp.Diff(legacyFilterCalls, *tt.tc.reprieveFilterCalls); diff != "" {
					t.Errorf("Reprieve filter calls differ from evaluating every assignment (-legacy, +scoped):\n%s", diff)
				}
			}
		})
	}
}

// TestReprieveVictimsWithScopesMatchesLegacy compares the outcome of scope-aware reprieval with evaluating every
// proposed assignment for every victim on randomized clusters scheduled by in-tree Filter plugins.
func TestReprieveVictimsWithScopesMatchesLegacy(t *testing.T) {
	const numScenarios = 400
	var total reprieveStats
	var successful, withVictims, withReprieved, withTopology, withGlobal, withWidening int
	for seed := int64(1); seed <= numScenarios; seed++ {
		tc := randomReprieveTestCase(rand.New(rand.NewSource(seed)))
		t.Run(fmt.Sprintf("seed=%d", seed), func(t *testing.T) {
			want, _, _ := runReprieveTest(t, tc, reprieveVictimsLegacy)
			got, stats, _ := runReprieveTest(t, tc, (*PodGroupEvaluator).reprieveVictims)
			if diff := cmp.Diff(want, got, cmpopts.EquateEmpty()); diff != "" {
				t.Errorf("Outcome differs from evaluating every assignment (-legacy, +scoped):\n%s", diff)
			}
			if got.Code != fwk.Success {
				return
			}
			successful++
			if len(got.Victims) > 0 {
				withVictims++
			}
			if stats.skipped+stats.evaluated > 0 {
				withReprieved++
			}
			if stats.topologyAssignments > 0 {
				withTopology++
			}
			if stats.globalAssignments > 0 {
				withGlobal++
			}
			if stats.widenedVictims > 0 {
				withWidening++
			}
			total.globalAssignments += stats.globalAssignments
			total.topologyAssignments += stats.topologyAssignments
			total.skipped += stats.skipped
			total.probeRejected += stats.probeRejected
			total.evaluated += stats.evaluated
			total.evaluatedAssignments += stats.evaluatedAssignments
			total.widenedVictims += stats.widenedVictims
		})
	}
	t.Logf("%d of %d scenarios preempted: %d with victims, %d with reprieved victims, %d with topology-scoped, %d with global, %d with widened victims; reprieval stats: %+v",
		successful, numScenarios, withVictims, withReprieved, withTopology, withGlobal, withWidening, total)
	if total.skipped == 0 || total.probeRejected == 0 || total.evaluated == 0 || withVictims == 0 || withTopology == 0 || withGlobal == 0 || withWidening == 0 {
		t.Errorf("Randomized scenarios don't exercise every reprieval path")
	}
}

// randomReprieveTestCase returns a small cluster with low priority victims, standalone or in pod groups, some of them
// protected by a PDB, using resources, host ports and inter-pod anti-affinity, and a gang of preemptor pods that use
// resources, host ports, taint tolerations, inter-pod (anti-)affinity and topology spreading, or that are co-located
// by hostname affinity.
func randomReprieveTestCase(rng *rand.Rand) reprieveTestCase {
	hostnameFastPath := rng.Intn(2) == 0
	tc := reprieveTestCase{
		newPlugins: func(counters *reprieveCounters) []tf.RegisterPluginFunc {
			return inTreeReprievePlugins(hostnameFastPath, counters)
		},
		maxReprieves: -1,
	}
	pick := func(values ...string) string {
		return values[rng.Intn(len(values))]
	}
	topologyKey := func() string {
		return pick(v1.LabelHostname, v1.LabelTopologyZone)
	}

	numNodes := 3 + rng.Intn(6)
	numZones := 1 + rng.Intn(3)
	var nodeNames []string
	for i := range numNodes {
		name := fmt.Sprintf("node-%d", i)
		nodeNames = append(nodeNames, name)
		node := st.MakeNode().Name(name).Label(v1.LabelHostname, name).
			Label(v1.LabelTopologyZone, fmt.Sprintf("zone-%d", rng.Intn(numZones))).
			Capacity(map[v1.ResourceName]string{v1.ResourceCPU: "4", v1.ResourceMemory: "16Gi", v1.ResourcePods: "16"})
		if rng.Intn(5) == 0 {
			node.Taints([]v1.Taint{{Key: "dedicated", Value: "batch", Effect: v1.TaintEffectNoSchedule}})
		}
		tc.nodes = append(tc.nodes, node.Obj())
	}

	var groupPriorities []int32
	for g := range rng.Intn(3) {
		priority := int32(10 * (1 + rng.Intn(3)))
		groupPriorities = append(groupPriorities, priority)
		name := fmt.Sprintf("victim-group-%d", g)
		pg := st.MakePodGroup().Namespace(reprieveTestNamespace).Name(name).UID(types.UID(name)).MinCount(1).Priority(priority)
		if rng.Intn(4) == 0 {
			pg.DisruptionModeSingle()
		} else {
			pg.DisruptionModeAll()
		}
		tc.podGroups = append(tc.podGroups, pg.Obj())
	}
	for i, nodeName := range nodeNames {
		for j := range rng.Intn(4) {
			pod := reprieveTestPod(fmt.Sprintf("pod-%d-%d", i, j)).Node(nodeName).Label("app", pick("a", "b", "c")).
				Req(map[v1.ResourceName]string{v1.ResourceCPU: pick("500m", "1", "1500m", "2"), v1.ResourceMemory: "1Gi"})
			priority := int32(10 * (1 + rng.Intn(3)))
			switch {
			case rng.Intn(8) == 0:
				priority = 2 * reprieveTestPriority
			case len(groupPriorities) > 0 && rng.Intn(3) == 0:
				g := rng.Intn(len(groupPriorities))
				priority = groupPriorities[g]
				pod.PodGroupName(fmt.Sprintf("victim-group-%d", g))
			}
			pod.Priority(priority)
			if rng.Intn(4) == 0 {
				pod.HostPort(8080)
			}
			// Distinct start times keep the order of victims deterministic: without them, pod group victims
			// of equal importance are ordered by a pod that comes from a map.
			pod.StartTime(metav1.NewTime(time.Date(2026, 1, 1, 0, 0, len(tc.pods), 0, time.UTC)))
			switch rng.Intn(10) {
			case 0, 1:
				// Anti-affinity of a victim against the preemptor pods.
				pod.PodAntiAffinityIn("app", topologyKey(), []string{"p"}, st.PodAntiAffinityWithRequiredReq)
			case 2:
				pod.PodAntiAffinityIn("app", v1.LabelTopologyZone, []string{"a"}, st.PodAntiAffinityWithRequiredReq)
			}
			tc.pods = append(tc.pods, pod.Obj())
		}
	}
	if rng.Intn(3) == 0 {
		tc.pdbs = append(tc.pdbs, &policy.PodDisruptionBudget{
			ObjectMeta: metav1.ObjectMeta{Namespace: reprieveTestNamespace, Name: "pdb"},
			Spec:       policy.PodDisruptionBudgetSpec{Selector: &metav1.LabelSelector{MatchLabels: map[string]string{"app": "a"}}},
			Status:     policy.PodDisruptionBudgetStatus{DisruptionsAllowed: int32(rng.Intn(2))},
		})
	}

	newPreemptorTemplate := func() func(name string) *v1.Pod {
		cpu := pick("1", "2", "3")
		hostPort := rng.Intn(2) == 0
		antiAffinity := rng.Intn(6)
		spread := rng.Intn(5) == 0
		affinity := rng.Intn(12)
		tolerate := rng.Intn(2) == 0
		return func(name string) *v1.Pod {
			pod := reprieveTestPod(name).Label("app", "p").Priority(reprieveTestPriority).
				Req(map[v1.ResourceName]string{v1.ResourceCPU: cpu, v1.ResourceMemory: "1Gi"})
			if hostPort {
				pod.HostPort(8080)
			}
			switch antiAffinity {
			case 0:
				pod.PodAntiAffinityIn("app", v1.LabelHostname, []string{"p"}, st.PodAntiAffinityWithRequiredReq)
			case 1:
				pod.PodAntiAffinityIn("app", v1.LabelTopologyZone, []string{"p"}, st.PodAntiAffinityWithRequiredReq)
			case 2:
				pod.PodAntiAffinityIn("app", v1.LabelTopologyZone, []string{"a"}, st.PodAntiAffinityWithRequiredReq)
			}
			if spread {
				pod.SpreadConstraint(1, v1.LabelTopologyZone, v1.DoNotSchedule, st.MakeLabelSelector().In("app", []string{"p"}).Obj(), nil, nil, nil, nil)
			}
			switch affinity {
			case 0:
				pod.PodAffinityIn("app", v1.LabelHostname, []string{"b"}, st.PodAffinityWithRequiredReq)
			case 1:
				pod.PodAffinityIn("app", v1.LabelTopologyZone, []string{"p"}, st.PodAffinityWithRequiredReq)
			}
			if tolerate {
				pod.Toleration("dedicated")
			}
			return pod.Obj()
		}
	}
	// The hostname affinity of the other preemptor pods to the first one places them on its node. With the
	// hostname fast path, InterPodAffinity checks it on the NodeInfo, so evaluating them in reprieval requires
	// assuming the first preemptor pod, which only node-local plugins evaluate.
	colocatedPreemptor := func(name string, first bool) *v1.Pod {
		pod := reprieveTestPod(name).Label("app", "p").Priority(reprieveTestPriority).
			Req(map[v1.ResourceName]string{v1.ResourceCPU: "1", v1.ResourceMemory: "1Gi"})
		if !first {
			pod.PodAffinityIn("app", v1.LabelHostname, []string{"p"}, st.PodAffinityWithRequiredReq)
		}
		return pod.Obj()
	}
	template := newPreemptorTemplate()
	mixed := rng.Intn(4) == 0
	colocated := rng.Intn(4) == 0
	for i := range 2 + rng.Intn(4) {
		name := fmt.Sprintf("preemptor-%d", i)
		switch {
		case colocated:
			tc.preemptors = append(tc.preemptors, colocatedPreemptor(name, i == 0))
		case mixed:
			tc.preemptors = append(tc.preemptors, newPreemptorTemplate()(name))
		default:
			tc.preemptors = append(tc.preemptors, template(name))
		}
		order := slices.Clone(nodeNames)
		rng.Shuffle(len(order), func(a, b int) { order[a], order[b] = order[b], order[a] })
		tc.candidateNodes = append(tc.candidateNodes, order)
	}
	if rng.Intn(5) == 0 {
		tc.maxReprieves = rng.Intn(3)
	}
	return tc
}
