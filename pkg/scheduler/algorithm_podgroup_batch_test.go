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

package scheduler

import (
	"context"
	"strings"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"

	v1 "k8s.io/api/core/v1"
	schedulingv1beta1 "k8s.io/api/scheduling/v1beta1"
	"k8s.io/apimachinery/pkg/runtime"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	componentmetrics "k8s.io/component-base/metrics"
	"k8s.io/component-base/metrics/testutil"
	"k8s.io/klog/v2"
	"k8s.io/klog/v2/ktesting"
	fwk "k8s.io/kube-scheduler/framework"
	"k8s.io/kubernetes/pkg/features"
	internalcache "k8s.io/kubernetes/pkg/scheduler/backend/cache"
	internalqueue "k8s.io/kubernetes/pkg/scheduler/backend/queue"
	"k8s.io/kubernetes/pkg/scheduler/framework"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/defaultbinder"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/feature"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/gangscheduling"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/names"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/noderesources"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/queuesort"
	frameworkruntime "k8s.io/kubernetes/pkg/scheduler/framework/runtime"
	"k8s.io/kubernetes/pkg/scheduler/metrics"
	st "k8s.io/kubernetes/pkg/scheduler/testing"
	tf "k8s.io/kubernetes/pkg/scheduler/testing/framework"
)

type batchPodSpec struct {
	name          string
	group         string
	sig           fwk.PodSignature
	nominatedNode string
}

type podGroupBatchHarness struct {
	t            *testing.T
	ctx          context.Context
	logger       klog.Logger
	cache        internalcache.Cache
	snapshot     *internalcache.Snapshot
	schedFwk     framework.Framework
	alg          *SchedulingAlgorithm
	pgAlg        *PodGroupSchedulingAlgorithm
	testRegistry componentmetrics.KubeRegistry
	profileName  string
	cycle        int64
}

func newBatchMetricRegistry() componentmetrics.KubeRegistry {
	metrics.Register()
	reg := componentmetrics.NewKubeRegistry()
	reg.MustRegister(metrics.BatchAttemptStats, metrics.BatchCacheFlushed)
	return reg
}

func newPodGroupBatchHarness(t *testing.T, testRegistry componentmetrics.KubeRegistry, enableTAS, enableCPG bool, nodeNames []string, ranksByNode map[string]int, scoresByNode map[string]int64, extraPlugins ...tf.RegisterPluginFunc) *podGroupBatchHarness {
	t.Helper()
	featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
		features.GenericWorkload:                 true,
		features.TopologyAwareWorkloadScheduling: enableTAS,
		features.CompositePodGroup:               enableCPG,
		features.OpportunisticBatching:           true,
	})
	logger, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	t.Cleanup(cancel)

	cache := internalcache.New(ctx, nil, true, enableCPG)
	for _, name := range nodeNames {
		node := st.MakeNode().Name(name).UID(name).Capacity(map[v1.ResourceName]string{v1.ResourceCPU: "1"}).Obj()
		cache.AddNode(logger, node)
	}
	snapshot := internalcache.NewEmptySnapshot()

	rankAndScorePlugin := &rankNodesTestPlugin{
		name:         names.DefaultPreemption,
		ranksByNode:  ranksByNode,
		scoresByNode: scoresByNode,
	}
	rankAndScoreFactory := func(_ context.Context, _ runtime.Object, fh fwk.Handle) (fwk.Plugin, error) {
		if ranksByNode != nil {
			rankAndScorePlugin.rankInvalidator, _ = fh.(framework.NodeRankInvalidator)
		}
		return rankAndScorePlugin, nil
	}
	rankAndScoreExtensions := []string{"Score"}
	if ranksByNode != nil {
		rankAndScoreExtensions = append(rankAndScoreExtensions, "Reserve", "PodGroupPostFilter")
	}
	fts := feature.NewSchedulerFeaturesFromGates(utilfeature.DefaultFeatureGate)
	registrations := []tf.RegisterPluginFunc{
		tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
		tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
		tf.RegisterPluginAsExtensions(noderesources.Name, frameworkruntime.FactoryAdapter(fts, noderesources.NewFit), "PreFilter", "Filter"),
		tf.RegisterPluginAsExtensions(gangscheduling.Name, frameworkruntime.FactoryAdapter(fts, gangscheduling.New), "PlacementFeasible"),
		tf.RegisterPluginAsExtensionsWithWeight(rankAndScorePlugin.Name(), 1, rankAndScoreFactory, rankAndScoreExtensions...),
	}
	registrations = append(registrations, extraPlugins...)

	const profileName = "test-scheduler"
	queue := internalqueue.NewTestQueue(ctx, nil)
	schedFwk, err := tf.NewFramework(ctx, registrations, profileName,
		frameworkruntime.WithSnapshotSharedLister(snapshot),
		frameworkruntime.WithPodNominator(queue),
		frameworkruntime.WithParallelism(1),
		frameworkruntime.WithMaxBatchAge(time.Hour),
	)
	if err != nil {
		t.Fatalf("Failed to create framework: %v", err)
	}

	h := &podGroupBatchHarness{
		t:            t,
		ctx:          ctx,
		logger:       logger,
		cache:        cache,
		snapshot:     snapshot,
		schedFwk:     schedFwk,
		testRegistry: testRegistry,
		profileName:  profileName,
		cycle:        1,
	}
	alg, err := NewSchedulingAlgorithm(snapshot, cache, WithCurrentCycleProvider(func() int64 { return h.cycle }))
	if err != nil {
		t.Fatalf("Failed to create scheduling algorithm: %v", err)
	}
	h.alg = alg
	h.pgAlg = NewPodGroupAlgorithm(snapshot, alg, WithShufflePlacements(nil), WithAlgorithmPercentageOfPlacementsToScore(100))
	return h
}

func (h *podGroupBatchHarness) setupHierarchy(
	rootCPG *schedulingv1beta1.CompositePodGroup,
	cpgs []*schedulingv1beta1.CompositePodGroup,
	pgs []*schedulingv1beta1.PodGroup,
	podSpecs []batchPodSpec,
) *framework.QueuedPodGroupInfo {
	h.t.Helper()

	var allCPGs []*schedulingv1beta1.CompositePodGroup
	if rootCPG != nil {
		allCPGs = append(allCPGs, rootCPG)
		allCPGs = append(allCPGs, cpgs...)
		for _, cpg := range allCPGs {
			h.cache.AddGenericPodGroup(fwk.NewGenericCompositePodGroup(cpg))
		}
	}
	for _, pg := range pgs {
		h.cache.AddGenericPodGroup(fwk.NewGenericPodGroup(pg))
	}

	pods := make([]*v1.Pod, 0, len(podSpecs))
	sigByPod := make(map[string]fwk.PodSignature, len(podSpecs))
	for _, spec := range podSpecs {
		podWrapper := st.MakePod().Namespace("default").Name(spec.name).UID(spec.name).
			PodGroupName(spec.group).
			Req(map[v1.ResourceName]string{v1.ResourceCPU: "1"})
		if spec.nominatedNode != "" {
			podWrapper = podWrapper.NominatedNodeName(spec.nominatedNode)
		}
		pod := podWrapper.Obj()
		h.cache.AddPodGroupMember(pod)
		pods = append(pods, pod)
		sigByPod[spec.name] = spec.sig
	}

	var root *framework.QueuedPodGroupInfo
	if rootCPG != nil {
		root = buildHierarchicalQueuedPodGroupInfo(rootCPG, allCPGs, pgs, pods)
		for pInfo := range root.ForEachPodInfo() {
			pInfo.PodSignature = sigByPod[pInfo.Pod.Name]
		}
	} else {
		qInfos := make([]*framework.QueuedPodInfo, 0, len(pods))
		for _, pod := range pods {
			qInfo := queuedPodInfoForPod(pod)
			qInfo.PodSignature = sigByPod[pod.Name]
			qInfos = append(qInfos, qInfo)
		}
		root = newQueuedPodGroupInfo(&framework.PodGroupInfo{GenericPodGroup: fwk.NewGenericPodGroup(pgs[0])}, qInfos...)
	}

	h.updateSnapshot()
	return root
}

func (h *podGroupBatchHarness) updateSnapshot() {
	h.t.Helper()
	if err := h.cache.UpdateSnapshot(h.logger, h.snapshot); err != nil {
		h.t.Fatalf("Failed to update snapshot: %v", err)
	}
}

func (h *podGroupBatchHarness) bindPod(pod *v1.Pod, nodeName string) {
	h.t.Helper()
	bound := pod.DeepCopy()
	bound.Spec.NodeName = nodeName
	if err := h.cache.AddPod(h.logger, bound); err != nil {
		h.t.Fatalf("Failed to add pod %s to cache: %v", pod.Name, err)
	}
}

func (h *podGroupBatchHarness) scheduleStandalonePod(name string, sig fwk.PodSignature) (*v1.Pod, ScheduleResult) {
	h.t.Helper()
	pod := st.MakePod().Namespace("default").Name(name).UID(name).Req(map[v1.ResourceName]string{v1.ResourceCPU: "1"}).Obj()
	qInfo := queuedPodInfoForPod(pod)
	qInfo.PodSignature = sig
	res, err := h.alg.SchedulePod(h.ctx, h.schedFwk, framework.NewCycleState(), qInfo)
	if err != nil {
		h.t.Fatalf("SchedulePod for %s failed: %v", name, err)
	}
	return pod, res
}

func (h *podGroupBatchHarness) commitAndAssertNextPodHost(root *framework.QueuedPodGroupInfo, results map[fwk.EntityKey]*PodGroupScheduledResult, sig fwk.PodSignature, wantHost string) {
	h.t.Helper()
	boundAny := false
	for leafRes := range SuccessfulLeafResults(root.PodGroupInfo, results) {
		for _, podRes := range leafRes.podResults {
			if podRes.status.IsSuccess() {
				h.bindPod(podRes.podInfo.Pod, podRes.scheduleResult.SuggestedHost)
				boundAny = true
			}
		}
	}
	if boundAny {
		h.updateSnapshot()
	}
	h.cycle++
	_, nextRes := h.scheduleStandalonePod("next-pod", sig)
	if nextRes.SuggestedHost != wantHost {
		h.t.Errorf("next-pod SuggestedHost = %q, want %q", nextRes.SuggestedHost, wantHost)
	}
}

func (h *podGroupBatchHarness) resetMetrics() {
	metrics.BatchAttemptStats.Reset()
	metrics.BatchCacheFlushed.Reset()
}

func (h *podGroupBatchHarness) assertBatchStats(wantBatchedPods int64) {
	h.t.Helper()
	h.assertBatchStatsWithFlushes(wantBatchedPods, nil)
}

func (h *podGroupBatchHarness) assertBatchStatsWithFlushes(wantBatchedPods int64, wantFlushes map[string]int) {
	h.t.Helper()
	gotBatched := h.schedFwk.(interface{ TotalBatchedPods() int64 }).TotalBatchedPods()
	if gotBatched != wantBatchedPods {
		h.t.Errorf("TotalBatchedPods() = %d, want %d", gotBatched, wantBatchedPods)
	}
	assertCounterValueFromGatherer(h.t, h.testRegistry, "scheduler_batch_attempts_total", map[string]string{"profile": h.profileName}, "result", metrics.BatchAttemptHintNotUsed, 0)
	if len(wantFlushes) == 0 {
		if err := testutil.GatherAndCompare(h.testRegistry, strings.NewReader(""), "scheduler_batch_cache_flushed_total"); err != nil {
			h.t.Errorf("unexpected scheduler_batch_cache_flushed_total metric output:\n%v", err)
		}
		return
	}
	gotFlushes, err := testutil.GetCounterValuesFromGatherer(h.testRegistry, "scheduler_batch_cache_flushed_total", map[string]string{"profile": h.profileName}, "reason")
	if err != nil {
		h.t.Fatalf("failed to get scheduler_batch_cache_flushed_total: %v", err)
	}
	gotInt := make(map[string]int, len(gotFlushes))
	for reason, val := range gotFlushes {
		gotInt[reason] = int(val)
	}
	if diff := cmp.Diff(wantFlushes, gotInt); diff != "" {
		h.t.Errorf("scheduler_batch_cache_flushed_total mismatch (-want, +got):\n%s", diff)
	}
}

func collectLeafPodOutcomes(root *framework.QueuedPodGroupInfo, results map[fwk.EntityKey]*PodGroupScheduledResult) (map[string]string, []string) {
	gotHosts := make(map[string]string)
	var gotFailedPods []string
	for leafRes := range SuccessfulLeafResults(root.PodGroupInfo, results) {
		for _, podRes := range leafRes.podResults {
			if podRes.status.IsSuccess() {
				gotHosts[podRes.podInfo.Pod.Name] = podRes.scheduleResult.SuggestedHost
			} else {
				gotFailedPods = append(gotFailedPods, podRes.podInfo.Pod.Name)
			}
		}
	}
	return gotHosts, gotFailedPods
}

type rejectPodPreFilterPlugin struct {
	rejectedPods map[string]*fwk.Status
}

var _ fwk.PreFilterPlugin = &rejectPodPreFilterPlugin{}

func (p *rejectPodPreFilterPlugin) Name() string { return "RejectPodPreFilter" }

func (p *rejectPodPreFilterPlugin) PreFilter(_ context.Context, _ fwk.CycleState, pod *v1.Pod, _ []fwk.NodeInfo) (*fwk.PreFilterResult, *fwk.Status) {
	if status, ok := p.rejectedPods[pod.Name]; ok {
		return nil, status
	}
	return nil, nil
}

func (p *rejectPodPreFilterPlugin) PreFilterExtensions() fwk.PreFilterExtensions { return nil }

type rejectPodFilterPlugin struct {
	rejectedPods map[string]*fwk.Status
}

var _ fwk.FilterPlugin = &rejectPodFilterPlugin{}

func (p *rejectPodFilterPlugin) Name() string { return "RejectPodFilter" }

func (p *rejectPodFilterPlugin) Filter(_ context.Context, _ fwk.CycleState, pod *v1.Pod, _ fwk.NodeInfo) *fwk.Status {
	if status := p.rejectedPods[pod.Name]; status != nil {
		return status.Clone()
	}
	return nil
}

type rejectGroupPlacementFeasiblePlugin struct {
	targetKey         fwk.EntityKey
	rejectAtScheduled int
	status            *fwk.Status
}

var _ fwk.PlacementFeasiblePlugin = &rejectGroupPlacementFeasiblePlugin{}

func (p *rejectGroupPlacementFeasiblePlugin) Name() string { return "RejectGroupPlacementFeasible" }

func (p *rejectGroupPlacementFeasiblePlugin) PlacementFeasible(_ context.Context, _ fwk.PlacementCycleState, podGroupInfo fwk.PodGroupInfo, args fwk.PlacementProgress) *fwk.Status {
	if podGroupInfo.GetKey() == p.targetKey && args.Scheduled >= p.rejectAtScheduled {
		if p.status != nil {
			return p.status
		}
		return fwk.NewStatus(fwk.Unschedulable, "rejected by test PlacementFeasible")
	}
	return nil
}

func TestPodGroupPlacementOpportunisticBatching(t *testing.T) {
	testRegistry := newBatchMetricRegistry()

	allNodeNames := []string{"node1", "node2", "node3", "node4", "node5", "node6"}
	pgKey := fwk.PodGroupKey("default", "pg")
	pg1Key := fwk.PodGroupKey("default", "pg1")
	pg2Key := fwk.PodGroupKey("default", "pg2")
	pg3Key := fwk.PodGroupKey("default", "pg3")
	cpgKey := fwk.CompositePodGroupKey("default", "cpg")

	type childGroup struct {
		name     string
		podNames []string
	}
	pgSpec := func(name string, pods ...string) childGroup {
		return childGroup{name: name, podNames: pods}
	}

	tests := []struct {
		name string
		// seedPod schedules a pod on its own right before the PodGroup, which leaves
		// a batch of all nodes behind.
		seedPod            bool
		compositePodGroup  bool
		groups             []childGroup
		nominatedNodes     map[string]string
		ranksByNode        map[string]int
		scoresByNode       map[string]int64
		placements         map[fwk.EntityKey]map[string][]string
		placementScores    map[fwk.EntityKey]map[string]int64
		wantHosts          map[string]string
		wantBatchedPods    int64
		wantFlushes        map[string]int
		wantNextPodHost    string
		wantNextPodBatched bool
	}{
		{
			name:         "overlapping placements do not reuse batch from earlier placement",
			groups:       []childGroup{pgSpec("pg", "p1", "p2")},
			scoresByNode: map[string]int64{"node1": 50, "node2": 40, "node3": 30, "node4": 100},
			placements: map[fwk.EntityKey]map[string][]string{
				pgKey: {
					"placement1": {"node1", "node2", "node3"},
					"placement2": {"node2", "node3", "node4"},
				},
			},
			placementScores: map[fwk.EntityKey]map[string]int64{
				pgKey: {"placement1": 10, "placement2": 100},
			},
			wantHosts:       map[string]string{"p1": "node4", "p2": "node2"},
			wantBatchedPods: 2,
		},
		{
			name:         "disjoint placements with ranked nodes flush without recording rank_invalidated",
			groups:       []childGroup{pgSpec("pg", "p1", "p2")},
			ranksByNode:  map[string]int{"node1": 0, "node2": 1, "node3": 1, "node4": 0, "node5": 1, "node6": 1},
			scoresByNode: map[string]int64{"node1": 10, "node2": 90, "node3": 80, "node4": 10, "node5": 90, "node6": 80},
			placements: map[fwk.EntityKey]map[string][]string{
				pgKey: {
					"placement1": {"node1", "node2", "node3"},
					"placement2": {"node4", "node5", "node6"},
				},
			},
			placementScores: map[fwk.EntityKey]map[string]int64{
				pgKey: {"placement1": 10, "placement2": 100},
			},
			wantHosts:       map[string]string{"p1": "node4", "p2": "node5"},
			wantBatchedPods: 2,
		},
		{
			name:         "multiple all-nodes placements flush reverted batch between candidates and on exit",
			groups:       []childGroup{pgSpec("pg", "p1", "p2")},
			scoresByNode: map[string]int64{"node1": 50, "node2": 40, "node3": 30, "node4": 100, "node5": 20, "node6": 10},
			placements: map[fwk.EntityKey]map[string][]string{
				pgKey: {
					"placement1": allNodeNames,
					"placement2": allNodeNames,
				},
			},
			placementScores: map[fwk.EntityKey]map[string]int64{
				pgKey: {"placement1": 10, "placement2": 100},
			},
			wantHosts:       map[string]string{"p1": "node4", "p2": "node1"},
			wantBatchedPods: 2,
			wantNextPodHost: "node2",
		},
		{
			name:              "CompositePodGroup loser all-nodes placement flushes reverted batch",
			compositePodGroup: true,
			groups:            []childGroup{pgSpec("pg", "p1", "p2")},
			scoresByNode:      map[string]int64{"node1": 50, "node2": 40, "node3": 30, "node4": 100, "node5": 20, "node6": 10},
			placements: map[fwk.EntityKey]map[string][]string{
				cpgKey: {
					"placement1": {"node1", "node3"},
					"placement2": allNodeNames,
				},
				pgKey: {
					"all": allNodeNames,
				},
			},
			placementScores: map[fwk.EntityKey]map[string]int64{
				cpgKey: {"placement1": 100, "placement2": 10},
			},
			wantHosts:       map[string]string{"p1": "node1", "p2": "node3"},
			wantBatchedPods: 2,
			wantNextPodHost: "node4",
		},
		{
			// seed-pod takes node6 (100), leaving node1 (50) and node2 (40) at the head of
			// the all-nodes batch, ahead of outside node4 (35) and in-placement node3 (30).
			// Entry flush forces p1 to search placement1 itself (only p2 is batched), and
			// exit flush prevents next-pod from reusing placement1's cached node3 over node4.
			name:         "single narrowed placement flushes batch on entry and exit",
			seedPod:      true,
			groups:       []childGroup{pgSpec("pg", "p1", "p2")},
			scoresByNode: map[string]int64{"node1": 50, "node2": 40, "node3": 30, "node4": 35, "node5": 10, "node6": 100},
			placements: map[fwk.EntityKey]map[string][]string{
				pgKey: {
					"placement1": {"node1", "node2", "node3"},
				},
			},
			wantHosts:       map[string]string{"p1": "node1", "p2": "node2"},
			wantBatchedPods: 1,
			wantNextPodHost: "node4",
		},
		{
			name:         "batch of the previous cycle is carried into a placement of all nodes",
			seedPod:      true,
			groups:       []childGroup{pgSpec("pg", "p1", "p2")},
			scoresByNode: map[string]int64{"node1": 50, "node2": 40, "node3": 30, "node4": 20, "node5": 10, "node6": 100},
			placements: map[fwk.EntityKey]map[string][]string{
				pgKey: {
					"all": allNodeNames,
				},
			},
			wantHosts:          map[string]string{"p1": "node1", "p2": "node2"},
			wantBatchedPods:    2,
			wantNextPodHost:    "node3",
			wantNextPodBatched: true,
		},
		{
			// seed-pod takes node6 (100), leaving node1 (50) and node2 (40) at the head of
			// the all-nodes batch, ahead of outside node4 (35) and in-placement node3 (30).
			// Entry flush on cpg forces pg1's p1 to search placement1 itself, unconstrained
			// sibling pg2's p2 reuses pg1's batch without flushing (1 batched pod), and exit
			// flush on cpg prevents next-pod from reusing placement1's cached node3 over node4.
			name:              "CompositePodGroup single narrowed placement flushes on entry and exit while reusing batch across unconstrained siblings",
			seedPod:           true,
			compositePodGroup: true,
			groups:            []childGroup{pgSpec("pg1", "p1"), pgSpec("pg2", "p2")},
			scoresByNode:      map[string]int64{"node1": 50, "node2": 40, "node3": 30, "node4": 35, "node5": 10, "node6": 100},
			placements: map[fwk.EntityKey]map[string][]string{
				cpgKey: {
					"placement1": {"node1", "node2", "node3"},
				},
				pg1Key: {
					"all": allNodeNames,
				},
				pg2Key: {
					"all": allNodeNames,
				},
			},
			wantHosts:       map[string]string{"p1": "node1", "p2": "node2"},
			wantBatchedPods: 1,
			wantNextPodHost: "node4",
		},
		{
			name:              "CompositePodGroup single all-nodes placement carries batch in, across unconstrained siblings, and out",
			seedPod:           true,
			compositePodGroup: true,
			groups:            []childGroup{pgSpec("pg1", "p1"), pgSpec("pg2", "p2")},
			scoresByNode:      map[string]int64{"node1": 50, "node2": 40, "node3": 30, "node4": 20, "node5": 10, "node6": 100},
			placements: map[fwk.EntityKey]map[string][]string{
				cpgKey: {
					"all": allNodeNames,
				},
				pg1Key: {
					"all": allNodeNames,
				},
				pg2Key: {
					"all": allNodeNames,
				},
			},
			wantHosts:          map[string]string{"p1": "node1", "p2": "node2"},
			wantBatchedPods:    2,
			wantNextPodHost:    "node3",
			wantNextPodBatched: true,
		},
		{
			// seed-pod takes node6 (100), leaving [node1 (50), node2 (40), node4 (35), node3 (30), node5 (10)].
			// p1 is nominated on node2, so placement1 runs via the nominatedPlacement branch.
			// Entry flush drops the seed batch silently (no pod_nominated flush metric on p1).
			// p1 takes node2, then un-nominated p2 scans placement1, takes node1, and caches [node3].
			// Exit flush prevents next-pod from reusing node3 (30) over outside node4 (35).
			name:           "single narrowed nominated placement flushes batch on entry and exit",
			seedPod:        true,
			groups:         []childGroup{pgSpec("pg", "p1", "p2")},
			nominatedNodes: map[string]string{"p1": "node2"},
			scoresByNode:   map[string]int64{"node1": 50, "node2": 40, "node3": 30, "node4": 35, "node5": 10, "node6": 100},
			placements: map[fwk.EntityKey]map[string][]string{
				pgKey: {
					"placement1": {"node1", "node2", "node3"},
				},
			},
			wantHosts:       map[string]string{"p1": "node2", "p2": "node1"},
			wantBatchedPods: 0,
			wantNextPodHost: "node4",
		},
		{
			// seed-pod takes node6 (100), leaving [node1 (50), node2 (40), node4 (35), node3 (30), node5 (10)].
			// p1 in pg1 is nominated on node2, so cpg's placement1 runs via the nominatedPlacement branch.
			// Entry flush on cpg drops the seed batch silently (no pod_nominated flush metric on p1).
			// p1 takes node2, then unconstrained sibling pg2's p2 scans placement1, takes node1, and caches [node3].
			// Exit flush on cpg prevents next-pod from reusing node3 (30) over outside node4 (35).
			name:              "CompositePodGroup single narrowed nominated placement flushes batch on entry and exit",
			seedPod:           true,
			compositePodGroup: true,
			groups:            []childGroup{pgSpec("pg1", "p1"), pgSpec("pg2", "p2")},
			nominatedNodes:    map[string]string{"p1": "node2"},
			scoresByNode:      map[string]int64{"node1": 50, "node2": 40, "node3": 30, "node4": 35, "node5": 10, "node6": 100},
			placements: map[fwk.EntityKey]map[string][]string{
				cpgKey: {
					"placement1": {"node1", "node2", "node3"},
				},
				pg1Key: {
					"all": allNodeNames,
				},
				pg2Key: {
					"all": allNodeNames,
				},
			},
			wantHosts:       map[string]string{"p1": "node2", "p2": "node1"},
			wantBatchedPods: 0,
			wantNextPodHost: "node4",
		},
		{
			// cpg narrows to node1-node4. Unconstrained pg1 takes node1 (50) and caches
			// [node2 (40), node4 (35), node3 (30)]. Further-narrowed pg2 (node1-node3) must
			// flush on entry (so p2 is not batched from pg1's cache) and on exit (so
			// unconstrained pg3 picks node4 (35) instead of pg2's cached node3 (30)).
			name:              "CompositePodGroup further-narrowed child placement flushes on entry and exit",
			compositePodGroup: true,
			groups:            []childGroup{pgSpec("pg1", "p1"), pgSpec("pg2", "p2"), pgSpec("pg3", "p3")},
			scoresByNode:      map[string]int64{"node1": 50, "node2": 40, "node3": 30, "node4": 35},
			placements: map[fwk.EntityKey]map[string][]string{
				cpgKey: {"placement1": {"node1", "node2", "node3", "node4"}},
				pg1Key: {"all": allNodeNames},
				pg2Key: {"sub": {"node1", "node2", "node3"}},
				pg3Key: {"all": allNodeNames},
			},
			wantHosts:       map[string]string{"p1": "node1", "p2": "node2", "p3": "node4"},
			wantBatchedPods: 0,
		},
		{
			// Each composite placement narrows the nodes, so the batch is flushed on its entry
			// and exit. Within one, pg1's p1 searches the nodes and p2 is batched. Reverting
			// pg1's reservations invalidates the ranks, and unconstrained sibling pg2 does not
			// flush on entry: s1 drops pg1's ranked batch as rank_invalidated (once per composite
			// placement) and searches the nodes itself, while s2 is batched.
			name:              "CompositePodGroup with ranked nodes flushes across composite placements and on exit while unconstrained siblings drop rank-invalidated batch",
			compositePodGroup: true,
			groups:            []childGroup{pgSpec("pg1", "p1", "p2"), pgSpec("pg2", "s1", "s2")},
			ranksByNode:       map[string]int{"node1": 0, "node2": 0, "node3": 0, "node4": 0, "node5": 0, "node6": 1},
			scoresByNode:      map[string]int64{"node1": 90, "node2": 40, "node3": 30, "node4": 25, "node5": 20, "node6": 100},
			placements: map[fwk.EntityKey]map[string][]string{
				cpgKey: {
					"cpg-p1": {"node1", "node2", "node3", "node4"},
					"cpg-p2": {"node2", "node3", "node4", "node5"},
				},
				pg1Key: {
					"all": allNodeNames,
				},
				pg2Key: {
					"all": allNodeNames,
				},
			},
			placementScores: map[fwk.EntityKey]map[string]int64{
				cpgKey: {"cpg-p1": 100, "cpg-p2": 10},
			},
			wantHosts:       map[string]string{"p1": "node1", "p2": "node2", "s1": "node3", "s2": "node4"},
			wantBatchedPods: 4,
			wantFlushes:     map[string]int{metrics.BatchFlushRankInvalidated: 2},
			wantNextPodHost: "node6",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			placementPlugin := &fakePlacementPlugin{
				name:                     "FakePlacement",
				generatePlacementsResult: tt.placements,
				scorePlacementsResult:    tt.placementScores,
			}
			orderedPlacementGeneratePlugin := &orderedPlacementPlugin{placementPlugin}
			h := newPodGroupBatchHarness(t, testRegistry, true, tt.compositePodGroup, allNodeNames, tt.ranksByNode, tt.scoresByNode,
				tf.RegisterPlacementGeneratePlugin(orderedPlacementGeneratePlugin.Name(), func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
					return orderedPlacementGeneratePlugin, nil
				}),
				tf.RegisterPlacementScorePlugin(placementPlugin.Name(), func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
					return placementPlugin, nil
				}, 1),
			)

			sig := fwk.PodSignature("sig")
			var rootCPG *schedulingv1beta1.CompositePodGroup
			if tt.compositePodGroup {
				rootCPG = st.MakeCompositePodGroup().Name("cpg").Namespace("default").MinGroupCount(int32(len(tt.groups))).Obj()
			}
			pgs := make([]*schedulingv1beta1.PodGroup, 0, len(tt.groups))
			var podSpecs []batchPodSpec
			for _, g := range tt.groups {
				pgWrapper := st.MakePodGroup().Name(g.name).Namespace("default").MinCount(int32(len(g.podNames)))
				if tt.compositePodGroup {
					pgWrapper = pgWrapper.ParentCompositePodGroup("cpg")
				}
				pgs = append(pgs, pgWrapper.Obj())
				for _, name := range g.podNames {
					podSpecs = append(podSpecs, batchPodSpec{
						name:          name,
						group:         g.name,
						sig:           sig,
						nominatedNode: tt.nominatedNodes[name],
					})
				}
			}
			root := h.setupHierarchy(rootCPG, nil, pgs, podSpecs)

			if tt.seedPod {
				seedPod, seedRes := h.scheduleStandalonePod("seed-pod", sig)
				h.bindPod(seedPod, seedRes.SuggestedHost)
				h.updateSnapshot()
				h.cycle++
			}

			h.resetMetrics()

			results := h.pgAlg.RunRootSchedulingAlgorithm(h.ctx, h.schedFwk, framework.NewCycleState(), root)
			if status := results[root.GetKey()].status; !status.IsSuccess() {
				t.Fatalf("RunRootSchedulingAlgorithm failed: %v", status)
			}

			gotHosts, _ := collectLeafPodOutcomes(root, results)
			if diff := cmp.Diff(tt.wantHosts, gotHosts); diff != "" {
				t.Errorf("SuggestedHost mismatch (-want, +got):\n%s", diff)
			}
			h.assertBatchStatsWithFlushes(tt.wantBatchedPods, tt.wantFlushes)

			if tt.wantNextPodHost != "" {
				h.commitAndAssertNextPodHost(root, results, sig, tt.wantNextPodHost)
				wantTotalBatched := tt.wantBatchedPods
				if tt.wantNextPodBatched {
					wantTotalBatched++
				}
				h.assertBatchStatsWithFlushes(wantTotalBatched, tt.wantFlushes)
			}
		})
	}
}

func TestPodGroupRollbackFlushesOpportunisticBatch(t *testing.T) {
	testRegistry := newBatchMetricRegistry()

	nodeNames := []string{"node1", "node2", "node3"}
	scoresByNode := map[string]int64{"node1": 50, "node2": 40, "node3": 30}
	sigFoo := fwk.PodSignature("foo")
	sigBar := fwk.PodSignature("bar")

	rootKey := fwk.CompositePodGroupKey("default", "root")
	cpgAKey := fwk.CompositePodGroupKey("default", "cpg-a")
	cpgUnreadyKey := fwk.CompositePodGroupKey("default", "cpg-unready")
	pgAKey := fwk.PodGroupKey("default", "pg-a")
	pgA1Key := fwk.PodGroupKey("default", "pg-a1")
	pgA2Key := fwk.PodGroupKey("default", "pg-a2")
	pgBKey := fwk.PodGroupKey("default", "pg-b")

	tests := []struct {
		name              string
		enableTAS         bool
		enableCPG         bool
		rootCPG           *schedulingv1beta1.CompositePodGroup
		cpgs              []*schedulingv1beta1.CompositePodGroup
		pgs               []*schedulingv1beta1.PodGroup
		pods              []batchPodSpec
		rejectPreFilter   map[string]*fwk.Status
		rejectFeasible    *rejectGroupPlacementFeasiblePlugin
		wantGroupStatuses map[fwk.EntityKey]fwk.Code
		wantHosts         map[string]string
		wantNextPodHost   string
		wantBatchedPods   int64
	}{
		{
			// pg-a1 succeeds and pg-a2 is never evaluated; cpg-a is rejected in PlacementFeasible
			// before re-assuming pg-a1 (len(revertFns) == 0), so only compositePodGroupSchedulingDefaultAlgorithm's
			// flush clears the batch left by pg-a1.
			name:      "CompositePodGroup PlacementFeasible rejection after succeeded child flushes batch",
			enableTAS: true,
			enableCPG: true,
			rootCPG:   st.MakeCompositePodGroup().Name("root").Namespace("default").BasicPolicy().Obj(),
			cpgs: []*schedulingv1beta1.CompositePodGroup{
				st.MakeCompositePodGroup().Name("cpg-a").Namespace("default").ParentCompositePodGroup("root").MinGroupCount(2).Obj(),
			},
			pgs: []*schedulingv1beta1.PodGroup{
				st.MakePodGroup().Name("pg-a1").Namespace("default").ParentCompositePodGroup("cpg-a").MinCount(2).Obj(),
				st.MakePodGroup().Name("pg-a2").Namespace("default").ParentCompositePodGroup("cpg-a").BasicPolicy().Obj(),
				st.MakePodGroup().Name("pg-b").Namespace("default").ParentCompositePodGroup("root").BasicPolicy().Obj(),
			},
			pods: []batchPodSpec{
				{name: "pod-a1-1", group: "pg-a1", sig: sigFoo},
				{name: "pod-a1-2", group: "pg-a1", sig: sigFoo},
				{name: "pod-a2-1", group: "pg-a2", sig: sigFoo},
				{name: "pod-b-1", group: "pg-b", sig: sigFoo},
			},
			rejectFeasible: &rejectGroupPlacementFeasiblePlugin{
				targetKey:         cpgAKey,
				rejectAtScheduled: 1,
			},
			wantGroupStatuses: map[fwk.EntityKey]fwk.Code{
				rootKey: fwk.Success,
				cpgAKey: fwk.Unschedulable,
				pgA1Key: fwk.Success,
				pgBKey:  fwk.Success,
			},
			wantHosts:       map[string]string{"pod-b-1": "node1"},
			wantBatchedPods: 1,
		},
		{
			// pod-a-3 has a different signature but is rejected in PreFilter before GetNodeHint
			// can flush sigFoo's batch. Root succeeds via pg-b, so only podGroupSchedulingDefaultAlgorithm's
			// flush clears pg-a's reverted batch before pg-b runs.
			name:      "PodGroup PreFilter rejection rollback flushes batch before sibling group",
			enableTAS: true,
			enableCPG: true,
			rootCPG:   st.MakeCompositePodGroup().Name("root").Namespace("default").BasicPolicy().Obj(),
			pgs: []*schedulingv1beta1.PodGroup{
				st.MakePodGroup().Name("pg-a").Namespace("default").ParentCompositePodGroup("root").MinCount(3).Obj(),
				st.MakePodGroup().Name("pg-b").Namespace("default").ParentCompositePodGroup("root").BasicPolicy().Obj(),
			},
			pods: []batchPodSpec{
				{name: "pod-a-1", group: "pg-a", sig: sigFoo},
				{name: "pod-a-2", group: "pg-a", sig: sigFoo},
				{name: "pod-a-3", group: "pg-a", sig: sigBar},
				{name: "pod-b-1", group: "pg-b", sig: sigFoo},
			},
			rejectPreFilter: map[string]*fwk.Status{
				"pod-a-3": fwk.NewStatus(fwk.UnschedulableAndUnresolvable, "rejected in PreFilter"),
			},
			wantGroupStatuses: map[fwk.EntityKey]fwk.Code{
				rootKey: fwk.Success,
				pgAKey:  fwk.Unschedulable,
				pgBKey:  fwk.Success,
			},
			wantHosts:       map[string]string{"pod-b-1": "node1"},
			wantBatchedPods: 1,
		},
		{
			name:      "standalone PodGroup rollback with TAS disabled flushes batch before next cycle",
			enableTAS: false,
			enableCPG: false,
			pgs: []*schedulingv1beta1.PodGroup{
				st.MakePodGroup().Name("pg-a").Namespace("default").MinCount(3).Obj(),
			},
			pods: []batchPodSpec{
				{name: "pod-a-1", group: "pg-a", sig: sigFoo},
				{name: "pod-a-2", group: "pg-a", sig: sigFoo},
				{name: "pod-a-3", group: "pg-a", sig: sigBar},
			},
			rejectPreFilter: map[string]*fwk.Status{
				"pod-a-3": fwk.NewStatus(fwk.UnschedulableAndUnresolvable, "rejected in PreFilter"),
			},
			wantGroupStatuses: map[fwk.EntityKey]fwk.Code{
				pgAKey: fwk.Unschedulable,
			},
			wantNextPodHost: "node1",
			wantBatchedPods: 1,
		},
		{
			// pg-a1 succeeds and is assumed in snapshot, then pg-a2 errors in initial PlacementFeasible
			// before evaluating any pods (so pg-a2 does not flush). cpg-a's early error return must still
			// flush pg-a1's reverted batch before the next cycle.
			name:      "CompositePodGroup child error after succeeded child flushes batch",
			enableTAS: true,
			enableCPG: true,
			rootCPG:   st.MakeCompositePodGroup().Name("cpg-a").Namespace("default").MinGroupCount(2).Obj(),
			pgs: []*schedulingv1beta1.PodGroup{
				st.MakePodGroup().Name("pg-a1").Namespace("default").ParentCompositePodGroup("cpg-a").MinCount(2).Obj(),
				st.MakePodGroup().Name("pg-a2").Namespace("default").ParentCompositePodGroup("cpg-a").MinCount(1).Obj(),
			},
			pods: []batchPodSpec{
				{name: "pod-a1-1", group: "pg-a1", sig: sigFoo},
				{name: "pod-a1-2", group: "pg-a1", sig: sigFoo},
				{name: "pod-a2-1", group: "pg-a2", sig: sigFoo},
			},
			rejectFeasible: &rejectGroupPlacementFeasiblePlugin{
				targetKey:         pgA2Key,
				rejectAtScheduled: 0,
				status:            fwk.NewStatus(fwk.Error, "injected PlacementFeasible error"),
			},
			wantGroupStatuses: map[fwk.EntityKey]fwk.Code{
				cpgAKey: fwk.Error,
				pgA1Key: fwk.Success,
				pgA2Key: fwk.Error,
			},
			wantNextPodHost: "node1",
			wantBatchedPods: 1,
		},
		{
			// Children are sorted by name (pg-a1, pg-a2, pg-b). pg-a2 fails initial
			// PlacementFeasible before evaluating any pods, so it must preserve the
			// warm batch built by pg-a1 for sibling pg-b.
			name:      "unready child PodGroup rejected before evaluating pods preserves sibling batch",
			enableTAS: true,
			enableCPG: true,
			rootCPG:   st.MakeCompositePodGroup().Name("root").Namespace("default").BasicPolicy().Obj(),
			pgs: []*schedulingv1beta1.PodGroup{
				st.MakePodGroup().Name("pg-a1").Namespace("default").ParentCompositePodGroup("root").BasicPolicy().Obj(),
				st.MakePodGroup().Name("pg-a2").Namespace("default").ParentCompositePodGroup("root").MinCount(2).Obj(),
				st.MakePodGroup().Name("pg-b").Namespace("default").ParentCompositePodGroup("root").BasicPolicy().Obj(),
			},
			pods: []batchPodSpec{
				{name: "pod-a1-1", group: "pg-a1", sig: sigFoo},
				{name: "pod-a2-1", group: "pg-a2", sig: sigFoo},
				{name: "pod-b-1", group: "pg-b", sig: sigFoo},
			},
			wantGroupStatuses: map[fwk.EntityKey]fwk.Code{
				rootKey: fwk.Success,
				pgA1Key: fwk.Success,
				pgA2Key: fwk.Unschedulable,
				pgBKey:  fwk.Success,
			},
			wantHosts:       map[string]string{"pod-a1-1": "node1", "pod-b-1": "node2"},
			wantBatchedPods: 1,
		},
		{
			// cpg-unready fails initial PlacementFeasible before evaluating any children,
			// so it must preserve the warm batch built by cpg-a for sibling pg-b.
			name:      "unready child CompositePodGroup rejected before evaluating children preserves sibling batch",
			enableTAS: true,
			enableCPG: true,
			rootCPG:   st.MakeCompositePodGroup().Name("root").Namespace("default").BasicPolicy().Obj(),
			cpgs: []*schedulingv1beta1.CompositePodGroup{
				st.MakeCompositePodGroup().Name("cpg-a").Namespace("default").ParentCompositePodGroup("root").BasicPolicy().Obj(),
				st.MakeCompositePodGroup().Name("cpg-unready").Namespace("default").ParentCompositePodGroup("root").MinGroupCount(2).Obj(),
			},
			pgs: []*schedulingv1beta1.PodGroup{
				st.MakePodGroup().Name("pg-a1").Namespace("default").ParentCompositePodGroup("cpg-a").BasicPolicy().Obj(),
				st.MakePodGroup().Name("pg-a2").Namespace("default").ParentCompositePodGroup("cpg-unready").MinCount(1).Obj(),
				st.MakePodGroup().Name("pg-b").Namespace("default").ParentCompositePodGroup("root").BasicPolicy().Obj(),
			},
			pods: []batchPodSpec{
				{name: "pod-a1-1", group: "pg-a1", sig: sigFoo},
				{name: "pod-a2-1", group: "pg-a2", sig: sigFoo},
				{name: "pod-b-1", group: "pg-b", sig: sigFoo},
			},
			wantGroupStatuses: map[fwk.EntityKey]fwk.Code{
				rootKey:       fwk.Success,
				cpgAKey:       fwk.Success,
				pgA1Key:       fwk.Success,
				cpgUnreadyKey: fwk.Unschedulable,
				pgBKey:        fwk.Success,
			},
			wantHosts:       map[string]string{"pod-a1-1": "node1", "pod-b-1": "node2"},
			wantBatchedPods: 1,
		},
		{
			// pg-a2 evaluates pod-a2-1, which is rejected in PreFilter before GetNodeHint
			// and before any pod is assumed (len(revertFns) == 0). pg-a2 must preserve the
			// warm batch built by pg-a1 for sibling pg-b.
			name:      "child PodGroup rejected in PreFilter with no assumed pods preserves sibling batch",
			enableTAS: true,
			enableCPG: true,
			rootCPG:   st.MakeCompositePodGroup().Name("root").Namespace("default").BasicPolicy().Obj(),
			pgs: []*schedulingv1beta1.PodGroup{
				st.MakePodGroup().Name("pg-a1").Namespace("default").ParentCompositePodGroup("root").BasicPolicy().Obj(),
				st.MakePodGroup().Name("pg-a2").Namespace("default").ParentCompositePodGroup("root").MinCount(1).Obj(),
				st.MakePodGroup().Name("pg-b").Namespace("default").ParentCompositePodGroup("root").BasicPolicy().Obj(),
			},
			pods: []batchPodSpec{
				{name: "pod-a1-1", group: "pg-a1", sig: sigFoo},
				{name: "pod-a2-1", group: "pg-a2", sig: sigBar},
				{name: "pod-b-1", group: "pg-b", sig: sigFoo},
			},
			rejectPreFilter: map[string]*fwk.Status{
				"pod-a2-1": fwk.NewStatus(fwk.UnschedulableAndUnresolvable, "rejected in PreFilter"),
			},
			wantGroupStatuses: map[fwk.EntityKey]fwk.Code{
				rootKey: fwk.Success,
				pgA1Key: fwk.Success,
				pgA2Key: fwk.Unschedulable,
				pgBKey:  fwk.Success,
			},
			wantHosts:       map[string]string{"pod-a1-1": "node1", "pod-b-1": "node2"},
			wantBatchedPods: 1,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var extraPlugins []tf.RegisterPluginFunc
			if len(tt.rejectPreFilter) > 0 {
				preFilterPlugin := &rejectPodPreFilterPlugin{rejectedPods: tt.rejectPreFilter}
				extraPlugins = append(extraPlugins, tf.RegisterPreFilterPlugin(preFilterPlugin.Name(), func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
					return preFilterPlugin, nil
				}))
			}
			if tt.rejectFeasible != nil {
				extraPlugins = append(extraPlugins, tf.RegisterPlacementFeasiblePlugin(tt.rejectFeasible.Name(), func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
					return tt.rejectFeasible, nil
				}))
			}
			h := newPodGroupBatchHarness(t, testRegistry, tt.enableTAS, tt.enableCPG, nodeNames, nil, scoresByNode, extraPlugins...)
			root := h.setupHierarchy(tt.rootCPG, tt.cpgs, tt.pgs, tt.pods)
			h.resetMetrics()

			results := h.pgAlg.RunRootSchedulingAlgorithm(h.ctx, h.schedFwk, framework.NewCycleState(), root)
			gotGroupStatuses := make(map[fwk.EntityKey]fwk.Code, len(results))
			for key, res := range results {
				gotGroupStatuses[key] = res.status.Code()
			}
			if diff := cmp.Diff(tt.wantGroupStatuses, gotGroupStatuses); diff != "" {
				t.Fatalf("group statuses mismatch (-want, +got):\n%s", diff)
			}

			gotHosts, _ := collectLeafPodOutcomes(root, results)
			if diff := cmp.Diff(tt.wantHosts, gotHosts, cmpopts.EquateEmpty()); diff != "" {
				t.Errorf("SuggestedHost mismatch (-want, +got):\n%s", diff)
			}

			if tt.wantNextPodHost != "" {
				h.commitAndAssertNextPodHost(root, results, sigFoo, tt.wantNextPodHost)
			}

			h.assertBatchStats(tt.wantBatchedPods)
		})
	}
}

func TestPodGroupUncommittedHintOpportunisticBatch(t *testing.T) {
	testRegistry := newBatchMetricRegistry()

	nodeNames := []string{"node1", "node2", "node3"}
	scoresByNode := map[string]int64{"node1": 50, "node2": 40, "node3": 30}
	sigFoo := fwk.PodSignature("foo")

	pgA2Key := fwk.PodGroupKey("default", "pg-a2")

	tests := []struct {
		name            string
		enableTAS       bool
		enableCPG       bool
		rootCPG         *schedulingv1beta1.CompositePodGroup
		pgs             []*schedulingv1beta1.PodGroup
		pods            []batchPodSpec
		rejectFilter    map[string]*fwk.Status
		wantFailedGroup fwk.EntityKey
		wantHosts       map[string]string
		wantFailedPods  []string
		wantNextPodHost string
		wantFlushes     map[string]int
	}{
		{
			// pod-1 takes node1 (50) and caches [node2 (40), node3 (30)]. pod-2 pops
			// node2 in GetNodeHint and then fails Filter on every node without calling
			// StoreScheduleResults. pod-3 in the same Basic group must flush the stale
			// batch and pick node2 rather than skipping it for node3.
			name:      "succeeding Basic PodGroup flushes uncommitted hint before subsequent pod in same group",
			enableTAS: false,
			enableCPG: false,
			pgs: []*schedulingv1beta1.PodGroup{
				st.MakePodGroup().Name("pg-a").Namespace("default").BasicPolicy().Obj(),
			},
			pods: []batchPodSpec{
				{name: "pod-1", group: "pg-a", sig: sigFoo},
				{name: "pod-2", group: "pg-a", sig: sigFoo},
				{name: "pod-3", group: "pg-a", sig: sigFoo},
			},
			rejectFilter: map[string]*fwk.Status{
				"pod-2": fwk.NewStatus(fwk.Unschedulable, "rejected in Filter"),
			},
			wantHosts:      map[string]string{"pod-1": "node1", "pod-3": "node2"},
			wantFailedPods: []string{"pod-2"},
			wantFlushes:    map[string]int{metrics.BatchFlushPodSkipped: 1},
		},
		{
			// pod-1 satisfies MinCount(1) on node1 (50) and caches [node2 (40), node3 (30)].
			// pod-2 (the last pod in the succeeding group) pops node2 and fails Filter.
			// On the next scheduling cycle (cycleCount == lastCycle + 1), next-pod must
			// flush the uncommitted hint and pick node2 rather than skipping it for node3.
			name:      "succeeding Gang PodGroup flushes uncommitted hint from last pod before next cycle",
			enableTAS: false,
			enableCPG: false,
			pgs: []*schedulingv1beta1.PodGroup{
				st.MakePodGroup().Name("pg-a").Namespace("default").MinCount(1).Obj(),
			},
			pods: []batchPodSpec{
				{name: "pod-1", group: "pg-a", sig: sigFoo},
				{name: "pod-2", group: "pg-a", sig: sigFoo},
			},
			rejectFilter: map[string]*fwk.Status{
				"pod-2": fwk.NewStatus(fwk.Unschedulable, "rejected in Filter"),
			},
			wantHosts:       map[string]string{"pod-1": "node1"},
			wantFailedPods:  []string{"pod-2"},
			wantNextPodHost: "node2",
			wantFlushes:     map[string]int{metrics.BatchFlushPodSkipped: 1},
		},
		{
			// pg-a1 takes node1 (50) and caches [node2 (40), node3 (30)]. pg-a2 pops
			// node2 and fails Filter with no assumed pods (len(revertFns) == 0), so
			// pg-a2 does not call FlushBatch. Sibling pg-b must still flush via the
			// pending hint and pick node2 rather than skipping it for node3.
			name:      "failing PodGroup with no assumed pods flushes uncommitted hint before sibling group",
			enableTAS: true,
			enableCPG: true,
			rootCPG:   st.MakeCompositePodGroup().Name("root").Namespace("default").BasicPolicy().Obj(),
			pgs: []*schedulingv1beta1.PodGroup{
				st.MakePodGroup().Name("pg-a1").Namespace("default").ParentCompositePodGroup("root").BasicPolicy().Obj(),
				st.MakePodGroup().Name("pg-a2").Namespace("default").ParentCompositePodGroup("root").MinCount(1).Obj(),
				st.MakePodGroup().Name("pg-b").Namespace("default").ParentCompositePodGroup("root").BasicPolicy().Obj(),
			},
			pods: []batchPodSpec{
				{name: "pod-a1-1", group: "pg-a1", sig: sigFoo},
				{name: "pod-a2-1", group: "pg-a2", sig: sigFoo},
				{name: "pod-b-1", group: "pg-b", sig: sigFoo},
			},
			rejectFilter: map[string]*fwk.Status{
				"pod-a2-1": fwk.NewStatus(fwk.Unschedulable, "rejected in Filter"),
			},
			wantFailedGroup: pgA2Key,
			wantHosts:       map[string]string{"pod-a1-1": "node1", "pod-b-1": "node2"},
			wantFlushes:     map[string]int{metrics.BatchFlushPodSkipped: 1},
		},
		{
			// pg-a1 takes node1 (50) and caches [node2 (40), node3 (30)]. The last child
			// pg-a2 pops node2 and fails Filter with no assumed pods (len(revertFns) == 0),
			// while root still succeeds via pg-a1. On the next scheduling cycle
			// (cycleCount == lastCycle + 1), next-pod must flush and pick node2.
			name:      "failing last child PodGroup with no assumed pods flushes uncommitted hint before next cycle",
			enableTAS: true,
			enableCPG: true,
			rootCPG:   st.MakeCompositePodGroup().Name("root").Namespace("default").BasicPolicy().Obj(),
			pgs: []*schedulingv1beta1.PodGroup{
				st.MakePodGroup().Name("pg-a1").Namespace("default").ParentCompositePodGroup("root").BasicPolicy().Obj(),
				st.MakePodGroup().Name("pg-a2").Namespace("default").ParentCompositePodGroup("root").MinCount(1).Obj(),
			},
			pods: []batchPodSpec{
				{name: "pod-a1-1", group: "pg-a1", sig: sigFoo},
				{name: "pod-a2-1", group: "pg-a2", sig: sigFoo},
			},
			rejectFilter: map[string]*fwk.Status{
				"pod-a2-1": fwk.NewStatus(fwk.Unschedulable, "rejected in Filter"),
			},
			wantFailedGroup: pgA2Key,
			wantHosts:       map[string]string{"pod-a1-1": "node1"},
			wantNextPodHost: "node2",
			wantFlushes:     map[string]int{metrics.BatchFlushPodSkipped: 1},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			filterPlugin := &rejectPodFilterPlugin{rejectedPods: tt.rejectFilter}
			h := newPodGroupBatchHarness(t, testRegistry, tt.enableTAS, tt.enableCPG, nodeNames, nil, scoresByNode,
				tf.RegisterFilterPlugin(filterPlugin.Name(), func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
					return filterPlugin, nil
				}),
			)
			root := h.setupHierarchy(tt.rootCPG, nil, tt.pgs, tt.pods)
			h.resetMetrics()

			results := h.pgAlg.RunRootSchedulingAlgorithm(h.ctx, h.schedFwk, framework.NewCycleState(), root)
			if status := results[root.GetKey()].status; !status.IsSuccess() {
				t.Fatalf("root status = %v, want Success", status)
			}
			if tt.wantFailedGroup != (fwk.EntityKey{}) {
				if res, ok := results[tt.wantFailedGroup]; !ok || res.status.Code() != fwk.Unschedulable {
					t.Fatalf("failed group %v result = %v, want Unschedulable", tt.wantFailedGroup, res)
				}
			}

			gotHosts, gotFailedPods := collectLeafPodOutcomes(root, results)
			if diff := cmp.Diff(tt.wantHosts, gotHosts); diff != "" {
				t.Errorf("SuggestedHost mismatch (-want, +got):\n%s", diff)
			}
			if diff := cmp.Diff(tt.wantFailedPods, gotFailedPods); diff != "" {
				t.Errorf("failed pods in succeeding groups mismatch (-want, +got):\n%s", diff)
			}

			if tt.wantNextPodHost != "" {
				h.commitAndAssertNextPodHost(root, results, sigFoo, tt.wantNextPodHost)
			}

			h.assertBatchStatsWithFlushes(0, tt.wantFlushes)
		})
	}
}
