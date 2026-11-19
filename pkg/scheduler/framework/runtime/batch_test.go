/*
Copyright 2025 The Kubernetes Authors.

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

package runtime

import (
	"bytes"
	"context"
	"fmt"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	v1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	compbasemetrics "k8s.io/component-base/metrics"
	"k8s.io/component-base/metrics/testutil"
	"k8s.io/klog/v2/ktesting"
	fwk "k8s.io/kube-scheduler/framework"
	"k8s.io/kubernetes/pkg/features"
	"k8s.io/kubernetes/pkg/scheduler/apis/config"
	"k8s.io/kubernetes/pkg/scheduler/framework"
	"k8s.io/kubernetes/pkg/scheduler/metrics"
)

// nodeInfoLister declares a fwk.NodeInfo type for testing.
type nodeInfoLister []fwk.NodeInfo

// Get returns a fake node object in the fake nodes.
func (nodes nodeInfoLister) Get(nodeName string) (fwk.NodeInfo, error) {
	for _, node := range nodes {
		if node != nil && node.Node().Name == nodeName {
			return node, nil
		}
	}
	return nil, fmt.Errorf("unable to find node: %s", nodeName)
}

// List lists all nodes.
func (nodes nodeInfoLister) List() ([]fwk.NodeInfo, error) {
	return nodes, nil
}

// HavePodsWithAffinityList is supposed to list nodes with at least one pod with affinity. For the fake lister
// we just return everything.
func (nodes nodeInfoLister) HavePodsWithAffinityList() ([]fwk.NodeInfo, error) {
	return nodes, nil
}

// HavePodsWithRequiredAntiAffinityList is supposed to list nodes with at least one pod with
// required anti-affinity. For the fake lister we just return everything.
func (nodes nodeInfoLister) HavePodsWithRequiredAntiAffinityList() ([]fwk.NodeInfo, error) {
	return nodes, nil
}

// HavePodsWithRequiredNonHostScopedAntiAffinityList is supposed to list nodes with at least one pod with
// required non-host-scoped anti-affinity. For the fake lister we just return everything.
func (nodes nodeInfoLister) HavePodsWithRequiredNonHostScopedAntiAffinityList() ([]fwk.NodeInfo, error) {
	return nodes, nil
}

type sharedLister struct {
	nodes nodeInfoLister
}

func (s sharedLister) NodeInfos() fwk.NodeInfoLister {
	return s.nodes
}

type storageInfoListerContract struct{}

func (c *storageInfoListerContract) IsPVCUsedByPods(_ string) bool {
	return false
}

func (s sharedLister) StorageInfos() fwk.StorageInfoLister {
	return &storageInfoListerContract{}
}

func (s sharedLister) PodGroupStates() fwk.PodGroupStateLister {
	return nil
}

func (s sharedLister) PodGroups() fwk.PodGroupLister {
	return nil
}

func (s sharedLister) CompositePodGroupStates() fwk.CompositePodGroupStateLister {
	return nil
}

func (s sharedLister) CompositePodGroups() fwk.CompositePodGroupLister {
	return nil
}

type BatchTestPlugin struct{}

func (pl *BatchTestPlugin) Name() string {
	return "batchTest"
}

const blockingPodPrefix = 'b'

func blockingPodID(suffix string) string {
	return fmt.Sprintf("%c-%s", blockingPodPrefix, suffix)
}

const nonBlockingPodPrefix = 'a'

func nonBlockingPodID(suffix string) string {
	return fmt.Sprintf("%c-%s", nonBlockingPodPrefix, suffix)
}

// Test plugin assumes that each node can hold only one pod whose id begins with blockingPrefix. This allows
// us to construct pods that block future selves or not.
func (pl *BatchTestPlugin) Filter(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeInfo fwk.NodeInfo) *fwk.Status {
	podID := pod.GetUID()
	for _, nodePod := range nodeInfo.GetPods() {
		npid := nodePod.GetPod().GetUID()
		if podID[0] == blockingPodPrefix && npid[0] == blockingPodPrefix {
			return fwk.NewStatus(fwk.Unschedulable, "unsched")
		}
	}
	return nil
}

func newBatchTestPlugin(_ context.Context, injArgs runtime.Object, f fwk.Handle) (fwk.Plugin, error) {
	return &BatchTestPlugin{}, nil
}

func newBatchTestFramework(ctx context.Context, scorePl *configurableScorePlugin, filterPl *configurableFilterPlugin) (framework.Framework, *sharedLister, error) {
	r := Registry{
		"batchTest":     newBatchTestPlugin,
		queueSortPlugin: newQueueSortPlugin,
		bindPlugin:      newBindPlugin,
	}
	plugins := &config.Plugins{}
	profile := config.KubeSchedulerProfile{Plugins: plugins}
	profile.Plugins.QueueSort.Enabled = []config.Plugin{{Name: queueSortPlugin}}
	profile.Plugins.Bind.Enabled = []config.Plugin{{Name: bindPlugin}}
	profile.Plugins.Filter.Enabled = []config.Plugin{{Name: "batchTest"}}
	if filterPl != nil {
		r["configurableFilter"] = func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) { return filterPl, nil }
		profile.Plugins.Filter.Enabled = append(profile.Plugins.Filter.Enabled, config.Plugin{Name: "configurableFilter"})
	}
	if scorePl != nil {
		r["configurableScore"] = func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) { return scorePl, nil }
		profile.Plugins.PreScore.Enabled = []config.Plugin{{Name: "configurableScore"}}
		profile.Plugins.Score.Enabled = []config.Plugin{{Name: "configurableScore", Weight: 1}}
	}

	lister := &sharedLister{nodes: nodeInfoLister{}}

	ret, err := NewFramework(ctx, r, &profile, WithSnapshotSharedLister(lister))

	return ret, lister, err
}

type testSortedScoredNodes struct {
	Nodes    []string
	IsRanked bool
}

var _ framework.SortedScoredNodes = &testSortedScoredNodes{}

func (t *testSortedScoredNodes) Pop() fwk.NodePluginScores {
	ret := fwk.NodePluginScores{Name: t.Nodes[0]}
	t.Nodes = t.Nodes[1:]
	return ret
}

func (t *testSortedScoredNodes) Len() int {
	return len(t.Nodes)
}

func (t *testSortedScoredNodes) Ranked() bool {
	return t.IsRanked
}

func (t *testSortedScoredNodes) TopRanked() (string, int, bool) {
	if !t.IsRanked || len(t.Nodes) == 0 {
		return "", 0, false
	}
	return t.Nodes[0], 0, true
}

func (t *testSortedScoredNodes) LastPoppedRank(string) (int, bool) {
	return 0, false
}

func (t *testSortedScoredNodes) UnorderedList() []fwk.NodePluginScores {
	result := make([]fwk.NodePluginScores, len(t.Nodes))
	for i, name := range t.Nodes {
		result[i] = fwk.NodePluginScores{Name: name}
	}
	return result
}

func (t *testSortedScoredNodes) UnorderedRanks() []int {
	return nil
}

func newTestNodes(n []string) *testSortedScoredNodes {
	return &testSortedScoredNodes{Nodes: n}
}

func newRankedTestNodes(n []string) *testSortedScoredNodes {
	return &testSortedScoredNodes{Nodes: n, IsRanked: true}
}

type fakeBatchPodNominator struct {
	fwk.PodNominator
	nominatedNodeName string
}

func (n *fakeBatchPodNominator) NominatedNodeName(*v1.Pod) string {
	return n.nominatedNodeName
}

func (n *fakeBatchPodNominator) TracksNominationInMemory(*v1.Pod) bool {
	return true
}

const (
	batchAttemptsHelp        = "Counts of results when we attempt to use batching, by scheduler profile. 'no_hint' covers every pod that asked for a hint and got none, including pods that later fail to schedule. 'hint_used' and 'hint_not_used' are recorded only when a node is selected, and say whether it was the hinted one."
	batchCacheFlushedHelp    = "Counts of batch cache flushes by reason and scheduler profile. A flush is counted when an existing batch state is dropped instead of providing a hint. 'pod_skipped' means the previous pod was handled by another profile or failed to schedule, 'pod_nominated' means the pod has a nominated node, 'pod_incompatible' means the pod's signature is missing or differs from the batch's, 'expired' means the state is older than the maximum batch age, 'node_missing' means a node needed to reuse the state is no longer in the snapshot, 'rank_invalidated' means the ranks that order the nodes of the state no longer hold, and 'filter_error', 'rank_error', 'prescore_error', 'rescore_error' and 'normalize_error' mean that phase failed while rescoring."
	storeScheduleResultsHelp = "Counts of the outcomes of storing scheduling results for batching, by scheduler profile. 'stored' means the pod seeded a batch, 'pod_not_batchable' means the pod has no signature, and 'empty_list' means no other feasible nodes were left to cache. Pods that used the hinted node store nothing."
)

func resetBatchMetrics() {
	metrics.BatchAttemptStats.Reset()
	metrics.BatchCacheFlushed.Reset()
	metrics.StoreScheduleResultsTotal.Reset()
	metrics.BatchRescoreAttempts.Reset()
	metrics.BatchRescoreDuration.Reset()
	metrics.GetNodeHintDuration.Reset()
	metrics.StoreScheduleResultsDuration.Reset()
}

// batchCounterText renders the expected exposition text of a counter with a "profile" label and one more label.
func batchCounterText(name, help, profile, label string, want map[string]int) string {
	if len(want) == 0 {
		return ""
	}
	keys := make([]string, 0, len(want))
	for k := range want {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var sb strings.Builder
	fmt.Fprintf(&sb, "# HELP %s [ALPHA] %s\n# TYPE %s counter\n", name, help, name)
	for _, k := range keys {
		fmt.Fprintf(&sb, "%s{profile=%q,%s=%q} %d\n", name, profile, label, k, want[k])
	}
	return sb.String()
}

// assertBatchCounters checks batch_attempts_total, batch_cache_flushed_total and batch_rescore_attempts_total.
func assertBatchCounters(t *testing.T, profile string, attempts, flushes map[string]int, rescoreAttempts int) {
	t.Helper()
	attemptsText := batchCounterText("scheduler_batch_attempts_total", batchAttemptsHelp, profile, "result", attempts)
	if err := testutil.GatherAndCompare(metrics.GetGather(), strings.NewReader(attemptsText), "scheduler_batch_attempts_total"); err != nil {
		t.Errorf("unexpected batch_attempts_total metric output:\n%v", err)
	}
	flushText := batchCounterText("scheduler_batch_cache_flushed_total", batchCacheFlushedHelp, profile, "reason", flushes)
	if err := testutil.GatherAndCompare(metrics.GetGather(), strings.NewReader(flushText), "scheduler_batch_cache_flushed_total"); err != nil {
		t.Errorf("unexpected batch_cache_flushed_total metric output:\n%v", err)
	}
	rescoreText := ""
	if rescoreAttempts > 0 {
		rescoreText = fmt.Sprintf("# HELP scheduler_batch_rescore_attempts_total [ALPHA] Counts of rescore attempts during opportunistic batching, by scheduler profile.\n"+
			"# TYPE scheduler_batch_rescore_attempts_total counter\n"+
			"scheduler_batch_rescore_attempts_total{profile=%q} %d\n", profile, rescoreAttempts)
	}
	if err := testutil.GatherAndCompare(metrics.GetGather(), strings.NewReader(rescoreText), "scheduler_batch_rescore_attempts_total"); err != nil {
		t.Errorf("unexpected batch_rescore_attempts_total metric output:\n%v", err)
	}
}

// assertStoreResults checks store_schedule_results_total, keyed by the "result" label.
func assertStoreResults(t *testing.T, profile string, want map[string]int) {
	t.Helper()
	text := batchCounterText("scheduler_store_schedule_results_total", storeScheduleResultsHelp, profile, "result", want)
	if err := testutil.GatherAndCompare(metrics.GetGather(), strings.NewReader(text), "scheduler_store_schedule_results_total"); err != nil {
		t.Errorf("unexpected store_schedule_results_total metric output:\n%v", err)
	}
}

func assertHistogramCount(t *testing.T, name string, m compbasemetrics.ObserverMetric, want uint64) {
	t.Helper()
	got, err := testutil.GetHistogramMetricCount(m)
	if err != nil {
		t.Errorf("Failed to get %s sampleCount, err: %v", name, err)
		return
	}
	if got != want {
		t.Errorf("%s: expected %d samples, got %d", name, want, got)
	}
}

func TestBatchBasic(t *testing.T) {
	// This test first let OpportunisticBatch handle the first pod, and then see how it behaves with the second pod.
	tests := []struct {
		name                          string
		firstPodID                    string
		firstSig                      string
		firstPodScheduledSuccessfully bool
		// firstChosenNode is supposed to set only if firstPodScheduledSuccessfully is true.
		firstChosenNode string
		// firstOtherNodes is supposed to set only if firstPodScheduledSuccessfully is true.
		firstOtherNodes framework.SortedScoredNodes
		// if it's true, the test case behaves as if the pods are processed during the same PodGroup scheduling cycle.
		sameCycle bool
		// if it's true, the test case behaves as if there is another pod handled by another profile between the first and second pod.
		skipPod                    bool
		secondPodID                string
		secondPodNominatedNodeName string
		useInMemoryNomination      bool
		inMemoryNominatedNodeName  string
		secondSig                  string
		secondChosenNode           string
		secondOtherNodes           framework.SortedScoredNodes
		genericWorkloadEnabled     bool
		expectedHint               string
		expectedState              *batchState
		expectedAttempts           map[string]int
		expectedFlushes            map[string]int
		expectedStoreResults       map[string]int
	}{
		{
			name:                          "a second pod with the same signature gets a hint",
			firstPodID:                    blockingPodID("1"),
			firstSig:                      "sig",
			firstChosenNode:               "n3",
			firstOtherNodes:               newTestNodes([]string{"n1"}),
			firstPodScheduledSuccessfully: true,
			secondPodID:                   blockingPodID("2"),
			secondSig:                     "sig",
			secondChosenNode:              "n1",
			expectedHint:                  "n1",
			expectedAttempts:              map[string]int{metrics.BatchAttemptNoHint: 1, metrics.BatchAttemptHintUsed: 1},
			expectedFlushes:               nil,
			expectedStoreResults:          map[string]int{metrics.StoreResultStored: 1},
		},
		{
			name:                          "a second pod with a different signature doesn't get a hint",
			firstPodID:                    nonBlockingPodID("1"),
			firstSig:                      "sig",
			firstChosenNode:               "n3",
			firstOtherNodes:               newTestNodes([]string{"n1"}),
			firstPodScheduledSuccessfully: true,
			secondPodID:                   nonBlockingPodID("2"),
			secondSig:                     "sig2",
			secondChosenNode:              "n1",
			expectedHint:                  "",
			expectedAttempts:              map[string]int{metrics.BatchAttemptNoHint: 2},
			expectedFlushes:               map[string]int{metrics.BatchFlushPodIncompatible: 1},
			expectedStoreResults:          map[string]int{metrics.StoreResultStored: 1, metrics.StoreResultEmptyList: 1},
		},
		{
			name:                          "pod doesn't get hint if previous pod didn't scheduled",
			firstPodID:                    blockingPodID("1"),
			firstSig:                      "sig",
			firstChosenNode:               "n3",
			firstOtherNodes:               newTestNodes([]string{"n1"}),
			firstPodScheduledSuccessfully: false,
			secondPodID:                   blockingPodID("2"),
			secondSig:                     "sig",
			secondChosenNode:              "n1",
			expectedHint:                  "",
			expectedAttempts:              map[string]int{metrics.BatchAttemptNoHint: 2},
			expectedFlushes:               nil,
			expectedStoreResults:          map[string]int{metrics.StoreResultEmptyList: 1},
		},
		{
			name:                          "empty list",
			firstPodID:                    blockingPodID("1"),
			firstSig:                      "sig",
			firstChosenNode:               "n3",
			firstOtherNodes:               newTestNodes([]string{}),
			firstPodScheduledSuccessfully: true,
			secondPodID:                   blockingPodID("2"),
			secondSig:                     "sig",
			secondChosenNode:              "n4",
			expectedHint:                  "",
			expectedAttempts:              map[string]int{metrics.BatchAttemptNoHint: 2},
			expectedFlushes:               nil,
			expectedStoreResults:          map[string]int{metrics.StoreResultEmptyList: 2},
		},
		{
			name:                          "nil list",
			firstPodID:                    blockingPodID("1"),
			firstSig:                      "sig",
			firstChosenNode:               "n3",
			firstOtherNodes:               nil,
			firstPodScheduledSuccessfully: true,
			secondPodID:                   blockingPodID("2"),
			secondSig:                     "sig",
			secondChosenNode:              "n4",
			expectedHint:                  "",
			expectedAttempts:              map[string]int{metrics.BatchAttemptNoHint: 2},
			expectedFlushes:               nil,
			expectedStoreResults:          map[string]int{metrics.StoreResultEmptyList: 2},
		},
		{
			name:                          "pod doesn't get hint because the previous pod is to a different profile",
			firstPodID:                    blockingPodID("1"),
			firstSig:                      "sig",
			firstChosenNode:               "n3",
			firstOtherNodes:               newTestNodes([]string{"n1"}),
			firstPodScheduledSuccessfully: true,
			skipPod:                       true,
			secondPodID:                   blockingPodID("2"),
			secondSig:                     "sig",
			secondChosenNode:              "n1",
			expectedHint:                  "",
			expectedAttempts:              map[string]int{metrics.BatchAttemptNoHint: 2},
			expectedFlushes:               map[string]int{metrics.BatchFlushPodSkipped: 1},
			expectedStoreResults:          map[string]int{metrics.StoreResultStored: 1, metrics.StoreResultEmptyList: 1},
		},
		{
			name:                          "pod doesn't use batch from preceding pod when they are from the same cycle state, but GenericWorkload is disabled",
			firstPodID:                    blockingPodID("1"),
			firstSig:                      "sig",
			firstChosenNode:               "n3",
			firstOtherNodes:               newTestNodes([]string{"n1"}),
			firstPodScheduledSuccessfully: true,
			sameCycle:                     true,
			secondPodID:                   blockingPodID("2"),
			secondSig:                     "sig",
			secondChosenNode:              "n1",
			genericWorkloadEnabled:        false,
			expectedHint:                  "",
			expectedAttempts:              map[string]int{metrics.BatchAttemptNoHint: 2},
			expectedFlushes:               map[string]int{metrics.BatchFlushPodSkipped: 1},
			expectedStoreResults:          map[string]int{metrics.StoreResultStored: 1, metrics.StoreResultEmptyList: 1},
		},
		{
			name:                          "pod uses batch from preceding pod when they are from the same cycle state and GenericWorkload is enabled",
			firstPodID:                    blockingPodID("1"),
			firstSig:                      "sig",
			firstChosenNode:               "n3",
			firstOtherNodes:               newTestNodes([]string{"n1"}),
			firstPodScheduledSuccessfully: true,
			sameCycle:                     true,
			secondPodID:                   blockingPodID("2"),
			secondSig:                     "sig",
			secondChosenNode:              "n1",
			genericWorkloadEnabled:        true,
			expectedHint:                  "n1",
			expectedAttempts:              map[string]int{metrics.BatchAttemptNoHint: 1, metrics.BatchAttemptHintUsed: 1},
			expectedFlushes:               nil,
			expectedStoreResults:          map[string]int{metrics.StoreResultStored: 1},
		},
		{
			name:                          "pod uses batch from preceding pod and leaves remaining batch to next pod",
			firstPodID:                    blockingPodID("1"),
			firstSig:                      "sig",
			firstChosenNode:               "n3",
			firstOtherNodes:               newTestNodes([]string{"n1", "n2"}),
			firstPodScheduledSuccessfully: true,
			secondPodID:                   blockingPodID("2"),
			secondSig:                     "sig",
			secondChosenNode:              "n1",
			expectedHint:                  "n1",
			expectedState: &batchState{
				signature:   []byte("sig"),
				sortedNodes: newTestNodes([]string{"n2"}),
			},
			expectedAttempts:     map[string]int{metrics.BatchAttemptNoHint: 1, metrics.BatchAttemptHintUsed: 1},
			expectedFlushes:      nil,
			expectedStoreResults: map[string]int{metrics.StoreResultStored: 1},
		},
		{
			name:                          "a second pod with a nominated node does not get a hint",
			firstPodID:                    blockingPodID("1"),
			firstSig:                      "sig",
			firstChosenNode:               "n3",
			firstOtherNodes:               newTestNodes([]string{"n1"}),
			firstPodScheduledSuccessfully: true,
			secondPodID:                   blockingPodID("2"),
			secondPodNominatedNodeName:    "n1",
			secondSig:                     "sig",
			secondChosenNode:              "n1",
			expectedHint:                  "",
			expectedAttempts:              map[string]int{metrics.BatchAttemptNoHint: 2},
			expectedFlushes:               map[string]int{metrics.BatchFlushPodNominated: 1},
			expectedStoreResults:          map[string]int{metrics.StoreResultStored: 1, metrics.StoreResultEmptyList: 1},
		},
		{
			name:                          "a second pod nominated only in memory does not get a hint",
			firstPodID:                    blockingPodID("1"),
			firstSig:                      "sig",
			firstChosenNode:               "n3",
			firstOtherNodes:               newTestNodes([]string{"n1"}),
			firstPodScheduledSuccessfully: true,
			secondPodID:                   blockingPodID("2"),
			useInMemoryNomination:         true,
			inMemoryNominatedNodeName:     "n1",
			secondSig:                     "sig",
			secondChosenNode:              "n1",
			expectedHint:                  "",
			expectedAttempts:              map[string]int{metrics.BatchAttemptNoHint: 2},
			expectedFlushes:               map[string]int{metrics.BatchFlushPodNominated: 1},
			expectedStoreResults:          map[string]int{metrics.StoreResultStored: 1, metrics.StoreResultEmptyList: 1},
		},
		{
			name:                          "a second pod whose nomination was cleared in memory still gets a hint",
			firstPodID:                    blockingPodID("1"),
			firstSig:                      "sig",
			firstChosenNode:               "n3",
			firstOtherNodes:               newTestNodes([]string{"n1"}),
			firstPodScheduledSuccessfully: true,
			secondPodID:                   blockingPodID("2"),
			secondPodNominatedNodeName:    "n1",
			useInMemoryNomination:         true,
			inMemoryNominatedNodeName:     "",
			secondSig:                     "sig",
			secondChosenNode:              "n1",
			expectedHint:                  "n1",
			expectedAttempts:              map[string]int{metrics.BatchAttemptNoHint: 1, metrics.BatchAttemptHintUsed: 1},
			expectedFlushes:               nil,
			expectedStoreResults:          map[string]int{metrics.StoreResultStored: 1},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			resetBatchMetrics()
			testFwk, lister, err := newBatchTestFramework(ctx, nil, nil)
			if err != nil {
				t.Fatalf("Failed to create framework for testing: %v", err)
			}

			pod := &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					Name: "pod",
					UID:  types.UID(tt.firstPodID),
				},
			}

			signature := fwk.PodSignature(tt.firstSig)
			batch := newOpportunisticBatch(testFwk, tt.genericWorkloadEnabled, time.Minute)
			state := framework.NewCycleState()

			// Run the first "pod" through
			hint := batch.GetNodeHint(ctx, pod, signature, state, 1)
			if hint != "" {
				t.Fatalf("Got unexpected hint %s", hint)
			}
			if tt.firstPodScheduledSuccessfully {
				batch.StoreScheduleResults(ctx, []byte(tt.firstSig), hint, tt.firstChosenNode, tt.firstOtherNodes, 1)
			}

			var cycleCount int64 = 2
			if tt.skipPod {
				cycleCount = 3
			} else if tt.sameCycle {
				cycleCount = 1
			}

			// Run the second pod
			if tt.useInMemoryNomination {
				testFwk.SetPodNominator(&fakeBatchPodNominator{nominatedNodeName: tt.inMemoryNominatedNodeName})
			}
			pod2 := &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					Name: "pod2",
					UID:  types.UID(tt.secondPodID),
				},
				Status: v1.PodStatus{
					NominatedNodeName: tt.secondPodNominatedNodeName,
				},
			}

			lastChosenNode := framework.NewNodeInfo(pod)
			lastChosenNode.SetNode(&v1.Node{ObjectMeta: metav1.ObjectMeta{
				Name: tt.firstChosenNode,
				UID:  types.UID(tt.firstChosenNode),
			}})
			lister.nodes = nodeInfoLister{lastChosenNode}

			signature = fwk.PodSignature(tt.secondSig)
			hint = batch.GetNodeHint(ctx, pod2, signature, state, cycleCount)

			if hint != tt.expectedHint {
				t.Fatalf("Got hint '%s' expected '%s' for test '%s'", hint, tt.expectedHint, tt.name)
			}

			batch.StoreScheduleResults(ctx, []byte(tt.secondSig), hint, tt.secondChosenNode, tt.secondOtherNodes, cycleCount)

			batchEmpty := batch.state == nil || batch.state.sortedNodes == nil || batch.state.sortedNodes.Len() == 0
			expectedEmpty := tt.expectedState == nil

			if batchEmpty != expectedEmpty {
				t.Fatalf("Expected empty %t, got empty %t for %s", expectedEmpty, batchEmpty, tt.name)
			}
			if !expectedEmpty {
				if !bytes.Equal(batch.state.signature, []byte(tt.expectedState.signature)) {
					t.Fatalf("Got state signature '%s' expected '%s' for test '%s'", batch.state.signature, tt.expectedState.signature, tt.name)
				}
				nodesDiff := cmp.Diff(tt.expectedState.sortedNodes, batch.state.sortedNodes)
				if nodesDiff != "" {
					t.Fatalf("Diff between sortedNodes (-want,+got):\n%s", nodesDiff)
				}
			}

			profile := testFwk.ProfileName()
			assertBatchCounters(t, profile, tt.expectedAttempts, tt.expectedFlushes, 0)
			assertStoreResults(t, profile, tt.expectedStoreResults)

			wantHinted, wantNoHint := uint64(0), uint64(2)
			if tt.expectedHint != "" {
				wantHinted, wantNoHint = 1, 1
			}
			assertHistogramCount(t, metrics.GetNodeHintDuration.Name, metrics.GetNodeHintDuration.WithLabelValues("hint", profile), wantHinted)
			assertHistogramCount(t, metrics.GetNodeHintDuration.Name, metrics.GetNodeHintDuration.WithLabelValues("no_hint", profile), wantNoHint)

			wantStores := uint64(1)
			if tt.firstPodScheduledSuccessfully {
				wantStores += 1
			}
			assertHistogramCount(t, metrics.StoreScheduleResultsDuration.Name, metrics.StoreScheduleResultsDuration.WithLabelValues(profile), wantStores)
		})
	}
}

// preScoreStateKey is the CycleState key used by configurableScorePlugin.
const preScoreStateKey fwk.StateKey = "configurableScorePlugin/preScoreSeenNodes"

// preScoreSeenNodes records the node names passed to PreScore so NormalizeScore
// can verify it was called with the full candidate set.
type preScoreSeenNodes map[string]struct{}

func (s preScoreSeenNodes) Clone() fwk.StateData {
	clone := make(preScoreSeenNodes, len(s))
	for k := range s {
		clone[k] = struct{}{}
	}
	return clone
}

type configurableFilterPlugin struct {
	filterErr     bool
	rejectedNodes sets.Set[string]
}

func (pl *configurableFilterPlugin) Name() string { return "configurableFilter" }

func (pl *configurableFilterPlugin) Filter(_ context.Context, _ fwk.CycleState, _ *v1.Pod, nodeInfo fwk.NodeInfo) *fwk.Status {
	if pl.filterErr {
		return fwk.AsStatus(fmt.Errorf("injected filter error"))
	}
	if pl.rejectedNodes.Has(nodeInfo.Node().Name) {
		return fwk.NewStatus(fwk.Unschedulable, "rejected by configurableFilter")
	}
	return nil
}

type configurableScorePlugin struct {
	score       int64
	scoreCalls  int
	preScoreErr bool
	scoreErr    bool
	normErr     bool
}

func (pl *configurableScorePlugin) Name() string { return "configurableScore" }

func (pl *configurableScorePlugin) PreScore(_ context.Context, state fwk.CycleState, _ *v1.Pod, nodes []fwk.NodeInfo) *fwk.Status {
	if pl.preScoreErr {
		return fwk.AsStatus(fmt.Errorf("injected prescore error"))
	}
	seen := make(preScoreSeenNodes, len(nodes))
	for _, n := range nodes {
		seen[n.Node().Name] = struct{}{}
	}
	state.Write(preScoreStateKey, seen)
	return nil
}

func (pl *configurableScorePlugin) Score(_ context.Context, _ fwk.CycleState, _ *v1.Pod, _ fwk.NodeInfo) (int64, *fwk.Status) {
	pl.scoreCalls++
	if pl.scoreErr {
		return 0, fwk.AsStatus(fmt.Errorf("injected score error"))
	}
	return pl.score, nil
}

func (pl *configurableScorePlugin) ScoreExtensions() fwk.ScoreExtensions { return pl }

func (pl *configurableScorePlugin) NormalizeScore(_ context.Context, state fwk.CycleState, _ *v1.Pod, scores fwk.NodeScoreList) *fwk.Status {
	if pl.normErr {
		return fwk.AsStatus(fmt.Errorf("injected normalize error"))
	}
	c, err := state.Read(preScoreStateKey)
	if err != nil {
		return fwk.AsStatus(fmt.Errorf("NormalizeScore: missing PreScore state: %w", err))
	}
	seen := c.(preScoreSeenNodes)
	for _, score := range scores {
		if _, ok := seen[score.Name]; !ok {
			return fwk.AsStatus(fmt.Errorf("NormalizeScore called for node %q which was not passed to PreScore",
				score.Name))
		}
	}
	return nil
}

func TestBatchRescore(t *testing.T) {
	const n1CachedScore = 50 // fixed cached score for n1 across all test cases

	tests := []struct {
		name                   string
		score                  int64 // fresh score for n2 after rescore
		filterErr              bool
		preScoreErr            bool
		scoreErr               bool
		normErr                bool
		chosenNodeMissing      bool
		cachedNodeMissing      bool
		expectedHint           string
		expectedRemainingNodes []string
		wantFlushReason        string
		wantRescoreAttempts    int
	}{
		{
			name:                   "rescored node wins",
			score:                  100,
			expectedHint:           "n2",
			expectedRemainingNodes: []string{"n1"},
			wantFlushReason:        "",
			wantRescoreAttempts:    1,
		},
		{
			name:                   "rescored node loses",
			score:                  10,
			expectedHint:           "n1",
			expectedRemainingNodes: []string{"n2"},
			wantFlushReason:        "",
			wantRescoreAttempts:    1,
		},
		{
			name:                "filter error gives no hint",
			score:               100,
			filterErr:           true,
			expectedHint:        "",
			wantFlushReason:     metrics.BatchFlushFilterError,
			wantRescoreAttempts: 0,
		},
		{
			name:                "prescore error gives no hint",
			preScoreErr:         true,
			expectedHint:        "",
			wantFlushReason:     metrics.BatchFlushPreScoreError,
			wantRescoreAttempts: 1,
		},
		{
			name:                "score error gives no hint",
			scoreErr:            true,
			expectedHint:        "",
			wantFlushReason:     metrics.BatchFlushRescoreError,
			wantRescoreAttempts: 1,
		},
		{
			name:                "normalize error gives no hint",
			normErr:             true,
			expectedHint:        "",
			wantFlushReason:     metrics.BatchFlushNormalizeError,
			wantRescoreAttempts: 1,
		},
		{
			name:                "chosen node missing from lister gives no hint",
			chosenNodeMissing:   true,
			expectedHint:        "",
			wantFlushReason:     metrics.BatchFlushNodeMissing,
			wantRescoreAttempts: 0,
		},
		{
			name:                "cached node missing from lister gives no hint",
			score:               100,
			cachedNodeMissing:   true,
			expectedHint:        "",
			wantFlushReason:     metrics.BatchFlushNodeMissing,
			wantRescoreAttempts: 1,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			scorePl := &configurableScorePlugin{
				score:       tt.score,
				preScoreErr: tt.preScoreErr,
				scoreErr:    tt.scoreErr,
				normErr:     tt.normErr,
			}
			filterPl := &configurableFilterPlugin{
				filterErr: tt.filterErr,
			}
			testFwk, lister, err := newBatchTestFramework(ctx, scorePl, filterPl)
			if err != nil {
				t.Fatalf("Failed to create framework: %v", err)
			}

			// First pod: non-blocking, chosen node is n2, n1 left as other candidate.
			pod1 := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "pod1", UID: types.UID(nonBlockingPodID("1"))}}
			sig := fwk.PodSignature("sig")
			batch := newOpportunisticBatch(testFwk, false, time.Minute)

			cachedNodes := framework.NewSortedScoredNodes([]fwk.NodePluginScores{
				{Name: "n1", RawScores: []fwk.PluginScore{{Name: "configurableScore", Score: n1CachedScore}}},
			})
			batch.GetNodeHint(ctx, pod1, sig, framework.NewCycleState(), 1)
			batch.StoreScheduleResults(ctx, []byte("sig"), "", "n2", cachedNodes, 1)

			// n2 (last chosen node) must be in the lister for refreshHintCandidates
			// to proceed. n1 (cached) is omitted when cachedNodeMissing is set to
			// exercise the resolveCachedCandidates abort path.
			if !tt.chosenNodeMissing {
				n2Info := framework.NewNodeInfo(pod1)
				n2Info.SetNode(&v1.Node{ObjectMeta: metav1.ObjectMeta{Name: "n2", UID: "n2"}})
				if tt.cachedNodeMissing {
					lister.nodes = nodeInfoLister{n2Info}
				} else {
					n1Info := framework.NewNodeInfo()
					n1Info.SetNode(&v1.Node{ObjectMeta: metav1.ObjectMeta{Name: "n1", UID: "n1"}})
					lister.nodes = nodeInfoLister{n1Info, n2Info}
				}
			}

			pod2 := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "pod2", UID: types.UID(nonBlockingPodID("2"))}}
			resetBatchMetrics()
			hint := batch.GetNodeHint(ctx, pod2, sig, framework.NewCycleState(), 2)

			if hint != tt.expectedHint {
				t.Fatalf("got hint %q, expected %q", hint, tt.expectedHint)
			}

			var wantFlushes, wantAttempts map[string]int
			if tt.wantFlushReason != "" {
				wantFlushes = map[string]int{tt.wantFlushReason: 1}
			}
			if hint == "" {
				wantAttempts = map[string]int{metrics.BatchAttemptNoHint: 1}
			}
			profile := testFwk.ProfileName()
			assertBatchCounters(t, profile, wantAttempts, wantFlushes, tt.wantRescoreAttempts)
			assertHistogramCount(t, metrics.BatchRescoreDuration.Name, metrics.BatchRescoreDuration.WithLabelValues(profile), uint64(tt.wantRescoreAttempts))

			// Every flush in this test discards the state, so GetNodeHint must drop it.
			if tt.wantFlushReason != "" && batch.state != nil {
				t.Fatal("expected batch state to be dropped")
			}
			if tt.expectedRemainingNodes != nil {
				if batch.state == nil || batch.state.sortedNodes == nil {
					t.Fatal("expected non-nil batch state after hint")
				}
				if got, want := batch.state.sortedNodes.Len(), len(tt.expectedRemainingNodes); got != want {
					t.Fatalf("remaining node count: got %d, want %d", got, want)
				}
				for i, want := range tt.expectedRemainingNodes {
					if got := batch.state.sortedNodes.Pop().Name; got != want {
						t.Fatalf("remaining node[%d]: got %q, want %q", i, got, want)
					}
				}
			}
		})
	}
}

// TestBatchRescoreChain verifies a three-pod sequence where rescore fires on each
// scheduling cycle and batch state is correctly maintained throughout.
func TestBatchRescoreChain(t *testing.T) {
	_, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	const n1CachedScore = 50
	// n2 rescores to 100, always beating n1's score of 50.
	scorePl := &configurableScorePlugin{score: 100}
	testFwk, lister, err := newBatchTestFramework(ctx, scorePl, nil)
	if err != nil {
		t.Fatalf("Failed to create framework: %v", err)
	}

	sig := fwk.PodSignature("sig")
	batch := newOpportunisticBatch(testFwk, false, time.Minute)

	// Pod1: n2 chosen, n1 is stored as the only other candidate.
	pod1 := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "pod1", UID: types.UID(nonBlockingPodID("1"))}}
	otherNodes := framework.NewSortedScoredNodes([]fwk.NodePluginScores{
		{Name: "n1", RawScores: []fwk.PluginScore{{Name: "configurableScore", Score: n1CachedScore}}},
	})
	batch.GetNodeHint(ctx, pod1, sig, framework.NewCycleState(), 1)
	batch.StoreScheduleResults(ctx, []byte("sig"), "", "n2", otherNodes, 1)

	n1Info := framework.NewNodeInfo()
	n1Info.SetNode(&v1.Node{ObjectMeta: metav1.ObjectMeta{Name: "n1", UID: "n1"}})
	n2Info := framework.NewNodeInfo(pod1)
	n2Info.SetNode(&v1.Node{ObjectMeta: metav1.ObjectMeta{Name: "n2", UID: "n2"}})
	lister.nodes = nodeInfoLister{n1Info, n2Info}

	resetBatchMetrics()

	// Pod2: rescore fires (n2 still feasible), n2 wins.
	pod2 := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "pod2", UID: types.UID(nonBlockingPodID("2"))}}
	hint2 := batch.GetNodeHint(ctx, pod2, sig, framework.NewCycleState(), 2)
	if hint2 != "n2" {
		t.Fatalf("pod2: got hint %q, want %q", hint2, "n2")
	}
	batch.StoreScheduleResults(ctx, []byte("sig"), hint2, "n2", nil, 2)

	// Pod3: rescore fires again, n2 wins again.
	// n1 must remain in state for a potential pod4.
	pod3 := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "pod3", UID: types.UID(nonBlockingPodID("3"))}}
	hint3 := batch.GetNodeHint(ctx, pod3, sig, framework.NewCycleState(), 3)
	if hint3 != "n2" {
		t.Fatalf("pod3: got hint %q, want %q", hint3, "n2")
	}
	if batch.state == nil || batch.state.sortedNodes == nil || batch.state.sortedNodes.Len() != 1 {
		t.Fatal("expected 1 remaining node in state after pod3 hint")
	}
	if got := batch.state.sortedNodes.Pop().Name; got != "n1" {
		t.Fatalf("remaining node after pod3: got %q, want %q", got, "n1")
	}

	profile := testFwk.ProfileName()
	assertBatchCounters(t, profile, map[string]int{metrics.BatchAttemptHintUsed: 1}, nil, 2)
	assertHistogramCount(t, metrics.BatchRescoreDuration.Name, metrics.BatchRescoreDuration.WithLabelValues(profile), 2)
}

func TestBatchRescoreTieBreak(t *testing.T) {
	_, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	const tiedScore = 50
	scorePl := &configurableScorePlugin{score: tiedScore}
	testFwk, lister, err := newBatchTestFramework(ctx, scorePl, nil)
	if err != nil {
		t.Fatalf("Failed to create framework: %v", err)
	}

	sig := fwk.PodSignature("sig")
	batch := newOpportunisticBatch(testFwk, false, time.Minute)

	// Seed cached nodes with Randomizer=1 so this catches both leaving the
	// rescored node at 0 (n3 is starved after n1 and n2 are popped) and
	// re-rolling only the rescored or zero-valued nodes (n3 always wins).
	otherNodes := framework.NewSortedScoredNodes([]fwk.NodePluginScores{
		{Name: "n1", RawScores: []fwk.PluginScore{{Name: "configurableScore", Score: tiedScore}}, Randomizer: 1},
		{Name: "n2", RawScores: []fwk.PluginScore{{Name: "configurableScore", Score: tiedScore}}, Randomizer: 1},
	})
	batch.StoreScheduleResults(ctx, sig, "", "n3", otherNodes, 1)

	for _, name := range []string{"n1", "n2", "n3"} {
		ni := framework.NewNodeInfo()
		ni.SetNode(&v1.Node{ObjectMeta: metav1.ObjectMeta{Name: name, UID: types.UID(name)}})
		lister.nodes = append(lister.nodes, ni)
	}

	seen := sets.New[string]()
	// Probability of missing any of 3 equally likely nodes in 100 cycles is at most 3*(2/3)^100.
	for cycle := int64(2); cycle <= 101; cycle++ {
		pod := &v1.Pod{ObjectMeta: metav1.ObjectMeta{
			Name: fmt.Sprintf("pod%d", cycle),
			UID:  types.UID(nonBlockingPodID(fmt.Sprintf("%d", cycle))),
		}}
		hint := batch.GetNodeHint(ctx, pod, sig, framework.NewCycleState(), cycle)
		if hint == "" {
			t.Fatalf("cycle %d: expected non-empty hint", cycle)
		}
		seen.Insert(hint)
		batch.StoreScheduleResults(ctx, sig, hint, hint, nil, cycle)
		if seen.Len() == 3 {
			break
		}
	}
	if seen.Len() != 3 {
		t.Errorf("expected all 3 tied nodes to be hinted across rescores, got %v", sets.List(seen))
	}
}

// TestBatchMetricsOtherPaths covers the batch_attempts_total, batch_cache_flushed_total and
// store_schedule_results_total series that TestBatchBasic and TestBatchRescore can't reach through the usual flow.
func TestBatchMetricsOtherPaths(t *testing.T) {
	sig := fwk.PodSignature("sig")
	otherNodes := func() framework.SortedScoredNodes { return newTestNodes([]string{"n1"}) }
	pod := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "pod", UID: types.UID(nonBlockingPodID("1"))}}

	tests := []struct {
		name             string
		run              func(ctx context.Context, batch *OpportunisticBatch)
		wantAttempts     map[string]int
		wantFlushes      map[string]int
		wantStoreResults map[string]int
	}{
		{
			name: "hint given but a different node was chosen",
			run: func(ctx context.Context, batch *OpportunisticBatch) {
				batch.StoreScheduleResults(ctx, sig, "n1", "n2", otherNodes(), 1)
			},
			wantAttempts:     map[string]int{metrics.BatchAttemptHintNotUsed: 1},
			wantStoreResults: map[string]int{metrics.StoreResultStored: 1},
		},
		{
			name: "pod without a signature clears the state",
			run: func(ctx context.Context, batch *OpportunisticBatch) {
				batch.StoreScheduleResults(ctx, sig, "", "n2", otherNodes(), 1)
				batch.StoreScheduleResults(ctx, nil, "", "n3", otherNodes(), 2)
			},
			wantStoreResults: map[string]int{metrics.StoreResultStored: 1, metrics.StoreResultPodNotBatchable: 1},
		},
		{
			name: "pod with no other nodes clears the state",
			run: func(ctx context.Context, batch *OpportunisticBatch) {
				batch.StoreScheduleResults(ctx, sig, "", "n2", otherNodes(), 1)
				batch.StoreScheduleResults(ctx, sig, "", "n3", nil, 2)
			},
			wantStoreResults: map[string]int{metrics.StoreResultStored: 1, metrics.StoreResultEmptyList: 1},
		},
		{
			name: "pods that can't seed a batch are counted with no state",
			run: func(ctx context.Context, batch *OpportunisticBatch) {
				batch.StoreScheduleResults(ctx, nil, "", "n3", nil, 1)
				batch.StoreScheduleResults(ctx, sig, "", "n3", nil, 2)
			},
			wantStoreResults: map[string]int{metrics.StoreResultPodNotBatchable: 1, metrics.StoreResultEmptyList: 1},
		},
		{
			name: "batch state older than maxBatchAge expires",
			run: func(ctx context.Context, batch *OpportunisticBatch) {
				batch.StoreScheduleResults(ctx, sig, "", "n2", otherNodes(), 1)
				batch.state.creationTime = time.Now().Add(-2 * time.Minute)
				batch.GetNodeHint(ctx, pod, sig, framework.NewCycleState(), 2)
			},
			wantAttempts:     map[string]int{metrics.BatchAttemptNoHint: 1},
			wantFlushes:      map[string]int{metrics.BatchFlushExpired: 1},
			wantStoreResults: map[string]int{metrics.StoreResultStored: 1},
		},
		{
			name: "a flush is reported once when the following pods fail to schedule",
			run: func(ctx context.Context, batch *OpportunisticBatch) {
				batch.StoreScheduleResults(ctx, sig, "", "n2", otherNodes(), 1)
				for cycle := int64(2); cycle <= 4; cycle++ {
					batch.GetNodeHint(ctx, pod, fwk.PodSignature("other"), framework.NewCycleState(), cycle)
				}
			},
			wantAttempts:     map[string]int{metrics.BatchAttemptNoHint: 3},
			wantFlushes:      map[string]int{metrics.BatchFlushPodIncompatible: 1},
			wantStoreResults: map[string]int{metrics.StoreResultStored: 1},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			resetBatchMetrics()

			testFwk, _, err := newBatchTestFramework(ctx, nil, nil)
			if err != nil {
				t.Fatalf("Failed to create framework: %v", err)
			}
			batch := newOpportunisticBatch(testFwk, false, time.Minute)
			tt.run(ctx, batch)

			assertBatchCounters(t, testFwk.ProfileName(), tt.wantAttempts, tt.wantFlushes, 0)
			assertStoreResults(t, testFwk.ProfileName(), tt.wantStoreResults)
		})
	}
}

func TestBatchSetDisabled(t *testing.T) {
	var nilBatch *OpportunisticBatch
	nilBatch.SetDisabled(true)

	_, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	testFwk, lister, err := newBatchTestFramework(ctx, nil, nil)
	if err != nil {
		t.Fatalf("Failed to create framework: %v", err)
	}

	pod1 := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "pod1", UID: types.UID(blockingPodID("1"))}}
	pod2 := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "pod2", UID: types.UID(blockingPodID("2"))}}
	pod3 := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "pod3", UID: types.UID(blockingPodID("3"))}}
	n3Info := framework.NewNodeInfo(pod1)
	n3Info.SetNode(&v1.Node{ObjectMeta: metav1.ObjectMeta{Name: "n3", UID: "n3"}})
	lister.nodes = nodeInfoLister{n3Info}

	sig := fwk.PodSignature("sig")
	batch := newOpportunisticBatch(testFwk, true, time.Minute)
	state := framework.NewCycleState()

	// Seed batch state in cycle 1.
	batch.StoreScheduleResults(ctx, sig, "", "n3", newTestNodes([]string{"n1", "n2"}), 1)
	if batch.state == nil {
		t.Fatal("expected non-nil batch state before disabling")
	}

	// Disabling clears existing state and suppresses hints and result storage.
	batch.SetDisabled(true)
	if batch.state != nil {
		t.Fatal("expected nil batch state after SetDisabled(true)")
	}
	if hint := batch.GetNodeHint(ctx, pod2, sig, state, 1); hint != "" {
		t.Fatalf("expected empty hint while disabled, got %q", hint)
	}
	batch.StoreScheduleResults(ctx, sig, "", "n1", newTestNodes([]string{"n2"}), 1)
	if batch.state != nil {
		t.Fatal("expected StoreScheduleResults to be ignored while disabled")
	}

	// Re-enabling starts with clean state and allows subsequent cycles to batch normally.
	batch.SetDisabled(false)
	if hint := batch.GetNodeHint(ctx, pod2, sig, state, 1); hint != "" {
		t.Fatalf("expected empty hint immediately after SetDisabled(false), got %q", hint)
	}
	batch.StoreScheduleResults(ctx, sig, "", "n3", newTestNodes([]string{"n1"}), 2)
	if hint := batch.GetNodeHint(ctx, pod3, sig, state, 2); hint != "n1" {
		t.Fatalf("expected hint %q after re-enabling, got %q", "n1", hint)
	}
}

func TestBatchFlush(t *testing.T) {
	t.Run("nil receiver is a no-op", func(t *testing.T) {
		var nilBatch *OpportunisticBatch
		nilBatch.flush()
	})

	t.Run("clears state and allows re-seeding", func(t *testing.T) {
		_, ctx := ktesting.NewTestContext(t)
		ctx, cancel := context.WithCancel(ctx)
		defer cancel()
		resetBatchMetrics()

		testFwk, lister, err := newBatchTestFramework(ctx, nil, nil)
		if err != nil {
			t.Fatalf("Failed to create framework: %v", err)
		}

		pod1 := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "pod1", UID: types.UID(blockingPodID("1"))}}
		pod2 := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "pod2", UID: types.UID(blockingPodID("2"))}}
		pod3 := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "pod3", UID: types.UID(blockingPodID("3"))}}
		n3Info := framework.NewNodeInfo(pod1)
		n3Info.SetNode(&v1.Node{ObjectMeta: metav1.ObjectMeta{Name: "n3", UID: "n3"}})
		lister.nodes = nodeInfoLister{n3Info}

		sig := fwk.PodSignature("sig")
		batch := newOpportunisticBatch(testFwk, true, time.Minute)
		state := framework.NewCycleState()

		batch.StoreScheduleResults(ctx, sig, "", "n3", newTestNodes([]string{"n1", "n2"}), 1)
		if batch.stateEmpty() {
			t.Fatal("expected populated batch state before flush")
		}

		batch.flush()
		if !batch.stateEmpty() {
			t.Fatal("expected empty batch state after flush")
		}
		if batch.IsDisabled() {
			t.Fatal("expected flush to keep disabled=false")
		}
		if hint := batch.GetNodeHint(ctx, pod2, sig, state, 1); hint != "" {
			t.Fatalf("expected empty hint after flush, got %q", hint)
		}
		assertBatchCounters(t, testFwk.ProfileName(), map[string]int{metrics.BatchAttemptNoHint: 1}, nil, 0)

		// Batching remains usable after flush.
		batch.StoreScheduleResults(ctx, sig, "", "n3", newTestNodes([]string{"n1"}), 2)
		if hint := batch.GetNodeHint(ctx, pod3, sig, state, 2); hint != "n1" {
			t.Fatalf("expected hint %q after re-seeding post-flush, got %q", "n1", hint)
		}

		// Flushing also clears pending rank invalidations so a subsequent ranked batch is kept.
		pgState := framework.NewCycleState()
		pgState.SetPodGroupCycleState(framework.NewCycleState())
		for _, tc := range []struct {
			name       string
			invalidate func()
		}{
			{name: "all ranks", invalidate: batch.InvalidateNodeRanks},
			{name: "single node", invalidate: func() { batch.InvalidateNodeRank("n1") }},
		} {
			tc.invalidate()
			batch.flush()
			batch.StoreScheduleResults(ctx, sig, "", "n3", newRankedTestNodes([]string{"n1"}), 2)
			if hint := batch.GetNodeHint(ctx, pod3, sig, pgState, 2); hint != "n1" {
				t.Fatalf("after flushing %s invalidation: got hint %q, want %q", tc.name, hint, "n1")
			}
		}
	})

	t.Run("preserves disabled state", func(t *testing.T) {
		batch := newOpportunisticBatch(nil, true, time.Minute)
		batch.SetDisabled(true)
		batch.flush()
		if !batch.IsDisabled() {
			t.Fatal("expected flush to keep disabled=true")
		}
	})
}

func TestBatchUncommittedHint(t *testing.T) {
	sig := fwk.PodSignature("sig")

	tests := []struct {
		name            string
		commitSecondPod bool
		thirdPodCycle   int64
		wantThirdHint   string
		wantStateNil    bool
		wantAttempts    map[string]int
		wantFlushes     map[string]int
	}{
		{
			name:            "uncommitted hint flushes batch in same cycle",
			commitSecondPod: false,
			thirdPodCycle:   1,
			wantThirdHint:   "",
			wantStateNil:    true,
			wantAttempts:    map[string]int{metrics.BatchAttemptNoHint: 1},
			wantFlushes:     map[string]int{metrics.BatchFlushPodSkipped: 1},
		},
		{
			name:            "uncommitted hint flushes batch in next cycle",
			commitSecondPod: false,
			thirdPodCycle:   2,
			wantThirdHint:   "",
			wantStateNil:    true,
			wantAttempts:    map[string]int{metrics.BatchAttemptNoHint: 1},
			wantFlushes:     map[string]int{metrics.BatchFlushPodSkipped: 1},
		},
		{
			name:            "committed hint clears pending flag for subsequent pod in same cycle",
			commitSecondPod: true,
			thirdPodCycle:   1,
			wantThirdHint:   "n2",
			wantStateNil:    false,
			wantAttempts:    map[string]int{metrics.BatchAttemptHintUsed: 1},
			wantFlushes:     nil,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			testFwk, lister, err := newBatchTestFramework(ctx, nil, nil)
			if err != nil {
				t.Fatalf("Failed to create framework: %v", err)
			}

			pod1 := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "pod1", UID: types.UID(blockingPodID("1"))}}
			pod2 := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "pod2", UID: types.UID(blockingPodID("2"))}}
			pod3 := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "pod3", UID: types.UID(blockingPodID("3"))}}

			n3Info := framework.NewNodeInfo(pod1)
			n3Info.SetNode(&v1.Node{ObjectMeta: metav1.ObjectMeta{Name: "n3", UID: "n3"}})
			n1Info := framework.NewNodeInfo(pod2)
			n1Info.SetNode(&v1.Node{ObjectMeta: metav1.ObjectMeta{Name: "n1", UID: "n1"}})
			lister.nodes = nodeInfoLister{n3Info, n1Info}

			batch := newOpportunisticBatch(testFwk, true /* GenericWorkload */, time.Minute)
			state := framework.NewCycleState()

			// Pod 1 seeds the batch on cycle 1.
			batch.StoreScheduleResults(ctx, sig, "", "n3", newTestNodes([]string{"n1", "n2"}), 1)
			resetBatchMetrics()

			// Pod 2 pops "n1" in cycle 1.
			if hint := batch.GetNodeHint(ctx, pod2, sig, state, 1); hint != "n1" {
				t.Fatalf("pod2 hint = %q, want %q", hint, "n1")
			}
			if tt.commitSecondPod {
				batch.StoreScheduleResults(ctx, sig, "n1", "n1", nil, 1)
			}

			// Pod 3 requests a hint in tt.thirdPodCycle.
			if hint := batch.GetNodeHint(ctx, pod3, sig, state, tt.thirdPodCycle); hint != tt.wantThirdHint {
				t.Fatalf("pod3 hint = %q, want %q", hint, tt.wantThirdHint)
			}
			if gotNil := batch.state == nil; gotNil != tt.wantStateNil {
				t.Fatalf("batch.state == nil is %t, want %t", gotNil, tt.wantStateNil)
			}

			assertBatchCounters(t, testFwk.ProfileName(), tt.wantAttempts, tt.wantFlushes, 0)
		})
	}
}

// TestBatchRankInvalidation checks when invalidated ranks or cycle boundaries make the batch
// give up its state. In every case the first pod blocks n3, so the hint for the second pod
// can only be n1, the cached node.
func TestBatchRankInvalidation(t *testing.T) {
	tests := []struct {
		name string
		// ranked says whether a RankNodes plugin ordered the nodes that the first pod was scheduled on.
		ranked bool
		// ordinaryCycle runs the second pod outside a PodGroup scheduling cycle.
		ordinaryCycle bool
		// pod2Cycle is the scheduling cycle of the second pod (defaults to 1, same as pod1).
		pod2Cycle int64
		// invalidateBefore runs before the first pod is scheduled, i.e. before there is a state.
		invalidateBefore func(*OpportunisticBatch)
		// invalidate runs between the two pods.
		invalidate  func(*OpportunisticBatch)
		wantHint    string
		wantFlushes map[string]int
	}{
		{
			name:     "nothing invalidated",
			ranked:   true,
			wantHint: "n1",
		},
		{
			name:   "all ranks invalidated after the nodes were ranked",
			ranked: true,
			invalidate: func(b *OpportunisticBatch) {
				b.InvalidateNodeRanks()
			},
			wantFlushes: map[string]int{metrics.BatchFlushRankInvalidated: 1},
		},
		{
			name:   "last chosen node rank invalidated while infeasible reuses cached nodes",
			ranked: true,
			invalidate: func(b *OpportunisticBatch) {
				b.InvalidateNodeRank("n3")
			},
			wantHint: "n1",
		},
		{
			name:   "duplicate single-node invalidation on last chosen node reuses cached nodes",
			ranked: true,
			invalidate: func(b *OpportunisticBatch) {
				b.InvalidateNodeRank("n3")
				b.InvalidateNodeRank("n3")
			},
			wantHint: "n1",
		},
		{
			name:   "different node rank invalidated flushes ranked batch",
			ranked: true,
			invalidate: func(b *OpportunisticBatch) {
				b.InvalidateNodeRank("n1")
			},
			wantFlushes: map[string]int{metrics.BatchFlushRankInvalidated: 1},
		},
		{
			name:   "two distinct single-node invalidations flush ranked batch",
			ranked: true,
			invalidate: func(b *OpportunisticBatch) {
				b.InvalidateNodeRank("n3")
				b.InvalidateNodeRank("n1")
			},
			wantFlushes: map[string]int{metrics.BatchFlushRankInvalidated: 1},
		},
		{
			name:   "two distinct single-node invalidations ending with last chosen node flush ranked batch",
			ranked: true,
			invalidate: func(b *OpportunisticBatch) {
				b.InvalidateNodeRank("n1")
				b.InvalidateNodeRank("n3")
			},
			wantFlushes: map[string]int{metrics.BatchFlushRankInvalidated: 1},
		},
		{
			name:   "full invalidation followed by last chosen node invalidation flushes ranked batch",
			ranked: true,
			invalidate: func(b *OpportunisticBatch) {
				b.InvalidateNodeRanks()
				b.InvalidateNodeRank("n3")
			},
			wantFlushes: map[string]int{metrics.BatchFlushRankInvalidated: 1},
		},
		{
			name:   "empty node name invalidation escalates to flushing ranked batch",
			ranked: true,
			invalidate: func(b *OpportunisticBatch) {
				b.InvalidateNodeRank("")
			},
			wantFlushes: map[string]int{metrics.BatchFlushRankInvalidated: 1},
		},
		{
			name:          "ranks don't matter to nodes that were not ranked",
			ordinaryCycle: true,
			pod2Cycle:     2,
			invalidate: func(b *OpportunisticBatch) {
				b.InvalidateNodeRanks()
			},
			wantHint: "n1",
		},
		{
			name:   "ranks invalidated before the nodes were ranked",
			ranked: true,
			invalidateBefore: func(b *OpportunisticBatch) {
				b.InvalidateNodeRanks()
			},
			wantHint: "n1",
		},
		{
			name:   "single node rank invalidated before the nodes were ranked",
			ranked: true,
			invalidateBefore: func(b *OpportunisticBatch) {
				b.InvalidateNodeRank("n1")
			},
			wantHint: "n1",
		},
		{
			name:          "ranked batch is flushed in an ordinary cycle when last chosen node is infeasible",
			ranked:        true,
			ordinaryCycle: true,
			wantFlushes:   map[string]int{metrics.BatchFlushRankInvalidated: 1},
		},
		{
			name:        "ranked batch is flushed when cycle count changes and last chosen node is infeasible",
			ranked:      true,
			pod2Cycle:   2,
			wantFlushes: map[string]int{metrics.BatchFlushRankInvalidated: 1},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			testFwk, lister, err := newBatchTestFramework(ctx, nil, nil)
			if err != nil {
				t.Fatalf("Failed to create framework: %v", err)
			}
			batch := newOpportunisticBatch(testFwk, true, time.Minute)
			sig := fwk.PodSignature("sig")
			pod1 := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "pod1", UID: types.UID(blockingPodID("1"))}}
			pod2 := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "pod2", UID: types.UID(blockingPodID("2"))}}
			newState := func(ordinary bool) *framework.CycleState {
				s := framework.NewCycleState()
				if !ordinary {
					s.SetPodGroupCycleState(framework.NewCycleState())
				}
				return s
			}

			if tt.invalidateBefore != nil {
				tt.invalidateBefore(batch)
			}
			batch.GetNodeHint(ctx, pod1, sig, newState(false), 1)
			otherNodes := newTestNodes([]string{"n1"})
			if tt.ranked {
				otherNodes = newRankedTestNodes([]string{"n1"})
			}
			batch.StoreScheduleResults(ctx, sig, "", "n3", otherNodes, 1)
			n3Info := framework.NewNodeInfo(pod1)
			n3Info.SetNode(&v1.Node{ObjectMeta: metav1.ObjectMeta{Name: "n3", UID: "n3"}})
			lister.nodes = nodeInfoLister{n3Info}

			if tt.invalidate != nil {
				tt.invalidate(batch)
			}
			pod2Cycle := tt.pod2Cycle
			if pod2Cycle == 0 {
				pod2Cycle = 1
			}
			resetBatchMetrics()
			if hint := batch.GetNodeHint(ctx, pod2, sig, newState(tt.ordinaryCycle), pod2Cycle); hint != tt.wantHint {
				t.Fatalf("got hint %q, want %q", hint, tt.wantHint)
			}

			var wantAttempts map[string]int
			if tt.wantHint == "" {
				wantAttempts = map[string]int{metrics.BatchAttemptNoHint: 1}
				if batch.state != nil {
					t.Error("expected batch state to be dropped")
				}
			}
			assertBatchCounters(t, testFwk.ProfileName(), wantAttempts, tt.wantFlushes, 0)
		})
	}
}

const rankRescoreStateKey fwk.StateKey = "rankRescoreState"

// rankingBatchHandle ranks nodes on behalf of a framework that has no RankNodes plugin.
type rankingBatchHandle struct {
	batchHandle
	// ranks holds the rank of each node. Nil stands for RankNodes plugins that don't rank.
	ranks     map[string]int
	err       error
	calls     int
	lastNodes []string
}

func (h *rankingBatchHandle) RunRankNodesPlugins(_ context.Context, state fwk.CycleState, _ *v1.Pod, nodes []fwk.NodeInfo) ([]framework.NodeWithRank, *fwk.Status) {
	h.calls++
	h.lastNodes = make([]string, len(nodes))
	for i, n := range nodes {
		h.lastNodes[i] = n.Node().Name
	}
	state.Write(rankRescoreStateKey, preScoreSeenNodes{})
	if h.err != nil {
		return nil, fwk.AsStatus(h.err)
	}
	var ranked []framework.NodeWithRank
	for _, n := range nodes {
		if rank, ok := h.ranks[n.Node().Name]; ok {
			ranked = append(ranked, framework.NodeWithRank{NodeInfo: n, Rank: rank})
		}
	}
	sort.SliceStable(ranked, func(i, j int) bool { return ranked[i].Rank < ranked[j].Rank })
	return ranked, nil
}

// TestBatchRescoreRanked checks that the node chosen for the previous pod, when it is still feasible,
// short-circuits directly when its rank strictly beats the cached heap top, reuses cached ranks on a
// rank tie, re-ranks when its rank was invalidated, and competes with the cached nodes by rank first
// and by score second.
func TestBatchRescoreRanked(t *testing.T) {
	// The cached nodes are n1 and n3. The first pod went to n2, which stays feasible.
	const n1CachedScore, n3CachedScore = 50, 80

	tests := []struct {
		name string
		// singleCachedNode omits n3 so n1 is the sole cached candidate.
		singleCachedNode bool
		// seedRanked marks the batch seeded for pod1 as ranked.
		seedRanked bool
		// seedRanks are the initial cached ranks for n1, n2, n3 (defaults to 0 for all).
		seedRanks map[string]int
		// skipSeedPop omits Pop() when seeding so n2's initial rank is unknown to the batch.
		skipSeedPop bool
		// invalidateNode calls InvalidateNodeRank(invalidateNode) before pod2.
		invalidateNode string
		// dropSnapshotNode omits the named node from the snapshot lister before pod2.
		dropSnapshotNode    string
		ranks               map[string]int
		rankErr             error
		n2Score             int64
		wantRankCalls       int
		wantLastRankedNodes []string
		wantRescoreAttempts int
		wantScoreCalls      int
		// wantNodes are the hint followed by the nodes that remain cached, in the order they would be hinted.
		wantNodes       []string
		wantRanked      bool
		wantFlushReason string
	}{
		{
			name:                "unchanged strictly-better rank returns direct hint without rescoring or calling RankNodes",
			seedRanked:          true,
			seedRanks:           map[string]int{"n1": 1, "n2": 0, "n3": 1},
			ranks:               map[string]int{"n1": 0, "n2": 2, "n3": 0}, // must not be consulted
			n2Score:             10,
			wantRankCalls:       0,
			wantRescoreAttempts: 0,
			wantNodes:           []string{"n2", "n3", "n1"},
			wantRanked:          true,
		},
		{
			name:                "unchanged rank tied with heap top reuses cached ranks during rescore without calling RankNodes",
			seedRanked:          true,
			seedRanks:           map[string]int{"n1": 0, "n2": 0, "n3": 1},
			ranks:               map[string]int{"n1": 1, "n2": 2, "n3": 0}, // must not be consulted
			n2Score:             10,
			wantRankCalls:       0,
			wantRescoreAttempts: 1,
			wantScoreCalls:      1,
			wantNodes:           []string{"n1", "n2", "n3"},
			wantRanked:          true,
		},
		{
			name:                "unknown chosen node rank falls back to RankNodes",
			seedRanked:          true,
			skipSeedPop:         true,
			ranks:               map[string]int{"n1": 1, "n2": 0, "n3": 1},
			n2Score:             10,
			wantRankCalls:       1,
			wantRescoreAttempts: 1,
			wantScoreCalls:      1,
			wantNodes:           []string{"n2", "n3", "n1"},
			wantRanked:          true,
		},
		{
			name:                "single-node invalidation improving strictly past heap top returns direct hint with 2-node RankNodes",
			seedRanked:          true,
			seedRanks:           map[string]int{"n1": 1, "n2": 1, "n3": 2},
			invalidateNode:      "n2",
			ranks:               map[string]int{"n1": 1, "n2": 0, "n3": 2},
			n2Score:             10,
			wantRankCalls:       1,
			wantLastRankedNodes: []string{"n2", "n1"},
			wantRescoreAttempts: 0,
			wantNodes:           []string{"n2", "n1", "n3"},
			wantRanked:          true,
		},
		{
			name:                "single-node invalidation not beating heap top falls back to ranking all candidates together",
			seedRanked:          true,
			seedRanks:           map[string]int{"n1": 0, "n2": 0, "n3": 2},
			invalidateNode:      "n2",
			ranks:               map[string]int{"n1": 0, "n2": 1, "n3": 2},
			n2Score:             100,
			wantRankCalls:       2,
			wantLastRankedNodes: []string{"n1", "n3", "n2"},
			wantRescoreAttempts: 1,
			wantScoreCalls:      1,
			wantNodes:           []string{"n1", "n2", "n3"},
			wantRanked:          true,
		},
		{
			name:                "single-node invalidation tying heap top reuses cached ranks when rescoring",
			seedRanked:          true,
			seedRanks:           map[string]int{"n1": 0, "n2": 0, "n3": 2},
			invalidateNode:      "n2",
			ranks:               map[string]int{"n1": 5, "n2": 5, "n3": 0}, // different scale from cached ranks; n3 must not be consulted
			n2Score:             10,
			wantRankCalls:       1,
			wantLastRankedNodes: []string{"n2", "n1"},
			wantRescoreAttempts: 1,
			wantScoreCalls:      1,
			wantNodes:           []string{"n1", "n2", "n3"},
			wantRanked:          true,
		},
		{
			name:                "single-node invalidation tying sole cached candidate rescores instead of omitting",
			singleCachedNode:    true,
			seedRanked:          true,
			invalidateNode:      "n2",
			ranks:               map[string]int{"n1": 0, "n2": 0},
			n2Score:             100,
			wantRankCalls:       1,
			wantLastRankedNodes: []string{"n2", "n1"},
			wantRescoreAttempts: 1,
			wantScoreCalls:      1,
			wantNodes:           []string{"n2", "n1"},
			wantRanked:          true,
		},
		{
			name:                "single-node invalidation demoting past sole cached candidate omits it without rescoring",
			singleCachedNode:    true,
			seedRanked:          true,
			invalidateNode:      "n2",
			ranks:               map[string]int{"n1": 0, "n2": 1},
			n2Score:             100,
			wantRankCalls:       1,
			wantLastRankedNodes: []string{"n2", "n1"},
			wantRescoreAttempts: 0,
			wantScoreCalls:      0,
			wantNodes:           []string{"n1"},
			wantRanked:          true,
		},
		{
			name:                "single-node invalidation demoting to tie worst cached rank rescores instead of omitting",
			seedRanked:          true,
			seedRanks:           map[string]int{"n1": 0, "n2": 0, "n3": 1},
			invalidateNode:      "n2",
			ranks:               map[string]int{"n1": 0, "n2": 1, "n3": 1},
			n2Score:             100,
			wantRankCalls:       2,
			wantLastRankedNodes: []string{"n1", "n3", "n2"},
			wantRescoreAttempts: 1,
			wantScoreCalls:      1,
			wantNodes:           []string{"n1", "n2", "n3"},
			wantRanked:          true,
		},
		{
			name:                "single-node invalidation demoting past all cached ranks omits last chosen node",
			seedRanked:          true,
			seedRanks:           map[string]int{"n1": 0, "n2": 0, "n3": 1},
			invalidateNode:      "n2",
			ranks:               map[string]int{"n1": 0, "n2": 2, "n3": 1},
			n2Score:             100,
			wantRankCalls:       2,
			wantLastRankedNodes: []string{"n1", "n3", "n2"},
			wantRescoreAttempts: 1,
			wantScoreCalls:      0,
			wantNodes:           []string{"n1", "n3"},
			wantRanked:          true,
		},
		{
			name:                "unranked batch skips RankNodes in a PodGroup scheduling cycle",
			seedRanked:          false,
			ranks:               map[string]int{"n1": 0, "n2": 1, "n3": 2},
			n2Score:             100,
			wantRescoreAttempts: 1,
			wantScoreCalls:      1,
			wantNodes:           []string{"n2", "n3", "n1"},
		},
		{
			name:                "score decides when RankNodes plugins don't rank",
			seedRanked:          true,
			invalidateNode:      "n2",
			n2Score:             100,
			wantRankCalls:       1,
			wantRescoreAttempts: 1,
			wantScoreCalls:      1,
			wantNodes:           []string{"n2", "n3", "n1"},
		},
		{
			name:                "rank error gives no hint",
			seedRanked:          true,
			invalidateNode:      "n2",
			rankErr:             fmt.Errorf("injected rank error"),
			n2Score:             100,
			wantRankCalls:       1,
			wantRescoreAttempts: 0,
			wantFlushReason:     metrics.BatchFlushRankError,
		},
		{
			name:                "node without a rank gives no hint",
			seedRanked:          true,
			invalidateNode:      "n2",
			ranks:               map[string]int{"n2": 1, "n3": 0},
			n2Score:             100,
			wantRankCalls:       2,
			wantRescoreAttempts: 1,
			wantFlushReason:     metrics.BatchFlushRankError,
		},
		{
			name:                "missing top cached node on invalidated rank gives no hint",
			seedRanked:          true,
			seedRanks:           map[string]int{"n1": 1, "n2": 1, "n3": 2},
			invalidateNode:      "n2",
			dropSnapshotNode:    "n1",
			n2Score:             10,
			wantRankCalls:       0,
			wantRescoreAttempts: 0,
			wantFlushReason:     metrics.BatchFlushNodeMissing,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			scorePl := &configurableScorePlugin{score: tt.n2Score}
			testFwk, lister, err := newBatchTestFramework(ctx, scorePl, nil)
			if err != nil {
				t.Fatalf("Failed to create framework: %v", err)
			}
			handle := &rankingBatchHandle{batchHandle: testFwk, ranks: tt.ranks, err: tt.rankErr}
			batch := newOpportunisticBatch(handle, true, time.Minute)
			sig := fwk.PodSignature("sig")
			newPGState := func() *framework.CycleState {
				state := framework.NewCycleState()
				state.SetPodGroupCycleState(framework.NewCycleState())
				return state
			}

			pod1 := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "pod1", UID: types.UID(nonBlockingPodID("1"))}}
			batch.GetNodeHint(ctx, pod1, sig, newPGState(), 1)
			cachedScores := []fwk.NodePluginScores{
				{Name: "n1", TotalScore: n1CachedScore, RawScores: []fwk.PluginScore{{Name: "configurableScore", Score: n1CachedScore}}},
			}
			cachedNames := []string{"n1"}
			if !tt.singleCachedNode {
				cachedScores = append(cachedScores, fwk.NodePluginScores{
					Name: "n3", TotalScore: n3CachedScore, RawScores: []fwk.PluginScore{{Name: "configurableScore", Score: n3CachedScore}},
				})
				cachedNames = append(cachedNames, "n3")
			}
			var seedNodes framework.SortedScoredNodes
			if tt.seedRanked {
				seedRanks := tt.seedRanks
				if seedRanks == nil {
					seedRanks = map[string]int{"n1": 0, "n2": 0, "n3": 0}
				}
				cachedRanks := make([]int, len(cachedNames))
				for i, name := range cachedNames {
					cachedRanks[i] = seedRanks[name]
				}
				if tt.skipSeedPop {
					seedNodes = framework.NewSortedRankedNodes(cachedScores, cachedRanks)
				} else {
					allScores := append([]fwk.NodePluginScores{
						{Name: "n2", TotalScore: 100, RawScores: []fwk.PluginScore{{Name: "configurableScore", Score: 100}}},
					}, cachedScores...)
					allRanks := append([]int{seedRanks["n2"]}, cachedRanks...)
					seedNodes = framework.NewSortedRankedNodes(allScores, allRanks)
					if popped := seedNodes.Pop().Name; popped != "n2" {
						t.Fatalf("initial Pop() = %q, want %q", popped, "n2")
					}
				}
			} else {
				seedNodes = framework.NewSortedScoredNodes(cachedScores)
			}
			batch.StoreScheduleResults(ctx, sig, "", "n2", seedNodes, 1)

			var nodes nodeInfoLister
			for _, name := range append([]string{"n2"}, cachedNames...) {
				if name == tt.dropSnapshotNode {
					continue
				}
				nodeInfo := framework.NewNodeInfo()
				nodeInfo.SetNode(&v1.Node{ObjectMeta: metav1.ObjectMeta{Name: name, UID: types.UID(name)}})
				nodes = append(nodes, nodeInfo)
			}
			lister.nodes = nodes

			if tt.invalidateNode != "" {
				batch.InvalidateNodeRank(tt.invalidateNode)
			}
			pod2 := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "pod2", UID: types.UID(nonBlockingPodID("2"))}}
			liveState := newPGState()
			resetBatchMetrics()
			gotNodes := []string{batch.GetNodeHint(ctx, pod2, sig, liveState, 1)}
			if handle.calls != tt.wantRankCalls {
				t.Errorf("RunRankNodesPlugins was called %d times, want %d", handle.calls, tt.wantRankCalls)
			}
			if scorePl.scoreCalls != tt.wantScoreCalls {
				t.Errorf("Score was called %d times, want %d", scorePl.scoreCalls, tt.wantScoreCalls)
			}
			if tt.wantLastRankedNodes != nil {
				if diff := cmp.Diff(tt.wantLastRankedNodes, handle.lastNodes); diff != "" {
					t.Errorf("unexpected nodes passed to last RunRankNodesPlugins call (-want,+got):\n%s", diff)
				}
			}
			if _, err := liveState.Read(rankRescoreStateKey); err == nil {
				t.Error("RankNodes state write during rescore leaked into live CycleState")
			}

			var wantFlushes, wantAttempts map[string]int
			if tt.wantFlushReason != "" {
				wantFlushes = map[string]int{tt.wantFlushReason: 1}
				wantAttempts = map[string]int{metrics.BatchAttemptNoHint: 1}
				if gotNodes[0] != "" {
					t.Errorf("got hint %q, want none", gotNodes[0])
				}
				if batch.state != nil {
					t.Error("expected batch state to be dropped")
				}
			} else {
				if batch.state == nil {
					t.Fatal("expected batch state to be kept")
				}
				if got := batch.state.sortedNodes.Ranked(); got != tt.wantRanked {
					t.Errorf("batch state ranked = %v, want %v", got, tt.wantRanked)
				}
				for batch.state.sortedNodes.Len() > 0 {
					gotNodes = append(gotNodes, batch.state.sortedNodes.Pop().Name)
				}
				if diff := cmp.Diff(tt.wantNodes, gotNodes); diff != "" {
					t.Errorf("unexpected hint and remaining nodes (-want,+got):\n%s", diff)
				}
			}
			assertBatchCounters(t, testFwk.ProfileName(), wantAttempts, wantFlushes, tt.wantRescoreAttempts)
		})
	}
}

// TestBatchRescoreRankedConsecutivePods verifies that consecutive packing pods in a ranked batch
// reuse direct hints without rescoring or calling RankNodes, handle single-node promotion via a
// 2-node RankNodes check followed by direct-hint packing, and flush as pod_skipped when a direct
// hint is never committed.
func TestBatchRescoreRankedConsecutivePods(t *testing.T) {
	_, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	filterPl := &configurableFilterPlugin{rejectedNodes: sets.New[string]()}
	testFwk, lister, err := newBatchTestFramework(ctx, &configurableScorePlugin{score: 10}, filterPl)
	if err != nil {
		t.Fatalf("Failed to create framework: %v", err)
	}
	handle := &rankingBatchHandle{
		batchHandle: testFwk,
		ranks:       map[string]int{"n1": 0, "n2": 2, "n3": 0}, // must not be called during fast path (1)
	}
	batch := newOpportunisticBatch(handle, true, time.Minute)
	sig := fwk.PodSignature("sig")
	newPGState := func() *framework.CycleState {
		s := framework.NewCycleState()
		s.SetPodGroupCycleState(framework.NewCycleState())
		return s
	}

	var nodes nodeInfoLister
	for _, name := range []string{"n1", "n2", "n3"} {
		nodeInfo := framework.NewNodeInfo()
		nodeInfo.SetNode(&v1.Node{ObjectMeta: metav1.ObjectMeta{Name: name, UID: types.UID(name)}})
		nodes = append(nodes, nodeInfo)
	}
	lister.nodes = nodes

	// Pod 1 seeds with n2 at rank 0 (low score) and n1, n3 at rank 1 (high scores).
	pod1 := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "pod1", UID: types.UID(nonBlockingPodID("1"))}}
	batch.GetNodeHint(ctx, pod1, sig, newPGState(), 1)
	seedNodes := framework.NewSortedRankedNodes([]fwk.NodePluginScores{
		{Name: "n2", TotalScore: 10, RawScores: []fwk.PluginScore{{Name: "configurableScore", Score: 10}}},
		{Name: "n1", TotalScore: 50, RawScores: []fwk.PluginScore{{Name: "configurableScore", Score: 50}}},
		{Name: "n3", TotalScore: 80, RawScores: []fwk.PluginScore{{Name: "configurableScore", Score: 80}}},
	}, []int{0, 1, 1})
	chosen := seedNodes.Pop().Name
	if chosen != "n2" {
		t.Fatalf("seed Pop() = %q, want %q", chosen, "n2")
	}
	batch.StoreScheduleResults(ctx, sig, "", chosen, seedNodes, 1)

	// Pods 2 and 3 both pack onto n2 via fast path (1): 0 RankNodes calls and 0 rescore attempts.
	resetBatchMetrics()
	for _, id := range []string{"2", "3"} {
		pod := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "pod" + id, UID: types.UID(nonBlockingPodID(id))}}
		hint := batch.GetNodeHint(ctx, pod, sig, newPGState(), 1)
		if hint != "n2" {
			t.Fatalf("pod%s got hint %q, want %q", id, hint, "n2")
		}
		batch.StoreScheduleResults(ctx, sig, hint, hint, nil, 1)
	}
	if handle.calls != 0 {
		t.Errorf("RunRankNodesPlugins was called %d times, want 0", handle.calls)
	}
	assertBatchCounters(t, testFwk.ProfileName(), map[string]int{metrics.BatchAttemptHintUsed: 2}, nil, 0)

	// Reject n2 so pod 4 pops n3 (rank 1) from the untouched heap, leaving n1 (rank 1).
	filterPl.rejectedNodes.Insert("n2")
	pod4 := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "pod4", UID: types.UID(nonBlockingPodID("4"))}}
	if hint := batch.GetNodeHint(ctx, pod4, sig, newPGState(), 1); hint != "n3" {
		t.Fatalf("pod4 got hint %q, want %q", hint, "n3")
	}
	batch.StoreScheduleResults(ctx, sig, "n3", "n3", nil, 1)

	// Invalidate n3 after condemning its victim (n3 promoted to rank 0, n1 stays rank 1):
	// pod 5 hits fast path (2) (1 2-node RankNodes call on [n3, n1], 0 rescore attempts).
	handle.ranks = map[string]int{"n3": 0, "n1": 1}
	batch.InvalidateNodeRank("n3")
	resetBatchMetrics()
	pod5 := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "pod5", UID: types.UID(nonBlockingPodID("5"))}}
	if hint := batch.GetNodeHint(ctx, pod5, sig, newPGState(), 1); hint != "n3" {
		t.Fatalf("pod5 got hint %q, want %q", hint, "n3")
	}
	batch.StoreScheduleResults(ctx, sig, "n3", "n3", nil, 1)
	if handle.calls != 1 {
		t.Errorf("RunRankNodesPlugins was called %d times after pod5, want 1", handle.calls)
	}
	if diff := cmp.Diff([]string{"n3", "n1"}, handle.lastNodes); diff != "" {
		t.Errorf("unexpected nodes passed to fast-path RankNodes (-want,+got):\n%s", diff)
	}
	assertBatchCounters(t, testFwk.ProfileName(), map[string]int{metrics.BatchAttemptHintUsed: 1}, nil, 0)

	// Pod 6 stays on fast path (1) using the synthetic rank from pod 5: 0 new RankNodes calls, 0 rescores.
	resetBatchMetrics()
	pod6 := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "pod6", UID: types.UID(nonBlockingPodID("6"))}}
	if hint := batch.GetNodeHint(ctx, pod6, sig, newPGState(), 1); hint != "n3" {
		t.Fatalf("pod6 got hint %q, want %q", hint, "n3")
	}
	batch.StoreScheduleResults(ctx, sig, "n3", "n3", nil, 1)
	if handle.calls != 1 {
		t.Errorf("RunRankNodesPlugins was called %d times after pod6, want 1", handle.calls)
	}
	assertBatchCounters(t, testFwk.ProfileName(), map[string]int{metrics.BatchAttemptHintUsed: 1}, nil, 0)

	// An uncommitted direct hint leaves hintPending set and makes the next GetNodeHint flush as pod_skipped.
	resetBatchMetrics()
	pod7 := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "pod7", UID: types.UID(nonBlockingPodID("7"))}}
	if hint := batch.GetNodeHint(ctx, pod7, sig, newPGState(), 1); hint != "n3" {
		t.Fatalf("pod7 got hint %q, want %q", hint, "n3")
	}
	if !batch.state.hintPending {
		t.Fatal("expected hintPending = true after uncommitted direct hint")
	}
	pod8 := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "pod8", UID: types.UID(nonBlockingPodID("8"))}}
	if hint := batch.GetNodeHint(ctx, pod8, sig, newPGState(), 1); hint != "" {
		t.Fatalf("pod8 got hint %q, want empty after uncommitted direct hint", hint)
	}
	if batch.state != nil {
		t.Error("expected batch state to be dropped after pod_skipped flush")
	}
	assertBatchCounters(t, testFwk.ProfileName(), map[string]int{metrics.BatchAttemptNoHint: 1}, map[string]int{metrics.BatchFlushPodSkipped: 1}, 0)
}

// TestBatchRankInvalidationBackoff verifies that KeepsHigherRanks backs off after
// consecutive zero-hit ranked batch flushes (rank_invalidated, pod_incompatible, or
// pod_nominated within a PodGroup scheduling cycle) and resets on a hit, explicit flush,
// unrelated flush, or cycle change.
func TestBatchRankInvalidationBackoff(t *testing.T) {
	_, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	testFwk, lister, err := newBatchTestFramework(ctx, nil, nil)
	if err != nil {
		t.Fatalf("Failed to create framework: %v", err)
	}
	pod1 := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "pod1", UID: types.UID(blockingPodID("1"))}}
	pod2 := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "pod2", UID: types.UID(blockingPodID("2"))}}
	nominatedPod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: "nominated-pod", UID: types.UID(blockingPodID("3"))},
		Status:     v1.PodStatus{NominatedNodeName: "n1"},
	}
	n3Info := framework.NewNodeInfo(pod1)
	n3Info.SetNode(&v1.Node{ObjectMeta: metav1.ObjectMeta{Name: "n3", UID: "n3"}})
	lister.nodes = nodeInfoLister{n3Info}

	sig := fwk.PodSignature("sig")
	newPGState := func() *framework.CycleState {
		s := framework.NewCycleState()
		s.SetPodGroupCycleState(framework.NewCycleState())
		return s
	}

	seedRankedWithSig := func(b *OpportunisticBatch, podSig fwk.PodSignature, cycle int64, nodes ...string) {
		b.StoreScheduleResults(ctx, podSig, "", "n3", newRankedTestNodes(nodes), cycle)
	}
	seedRanked := func(b *OpportunisticBatch, cycle int64, nodes ...string) {
		seedRankedWithSig(b, sig, cycle, nodes...)
	}
	newBackedOffBatch := func(t *testing.T) *OpportunisticBatch {
		t.Helper()
		batch := newOpportunisticBatch(testFwk, true, time.Minute)
		for range rankedBatchBackoffThreshold {
			seedRanked(batch, 1, "n1")
			batch.InvalidateNodeRanks()
			batch.GetNodeHint(ctx, pod2, sig, newPGState(), 1)
		}
		if batch.KeepsHigherRanks() {
			t.Fatal("expected backoff to be active")
		}
		return batch
	}

	for _, tc := range []struct {
		name         string
		triggerFlush func(b *OpportunisticBatch, activeSig fwk.PodSignature, step int) (hint string, nextSig fwk.PodSignature)
	}{
		{
			name: metrics.BatchFlushRankInvalidated,
			triggerFlush: func(b *OpportunisticBatch, activeSig fwk.PodSignature, _ int) (string, fwk.PodSignature) {
				b.InvalidateNodeRanks()
				return b.GetNodeHint(ctx, pod2, activeSig, newPGState(), 1), activeSig
			},
		},
		{
			name: metrics.BatchFlushPodIncompatible,
			triggerFlush: func(b *OpportunisticBatch, _ fwk.PodSignature, step int) (string, fwk.PodSignature) {
				nextSig := fwk.PodSignature(fmt.Sprintf("sig-%d", step))
				return b.GetNodeHint(ctx, pod2, nextSig, newPGState(), 1), nextSig
			},
		},
		{
			name: metrics.BatchFlushPodNominated,
			triggerFlush: func(b *OpportunisticBatch, activeSig fwk.PodSignature, _ int) (string, fwk.PodSignature) {
				return b.GetNodeHint(ctx, nominatedPod, activeSig, newPGState(), 1), activeSig
			},
		},
	} {
		t.Run("backs off on second consecutive zero-hit "+tc.name+" flush and resets on hit", func(t *testing.T) {
			batch := newOpportunisticBatch(testFwk, true, time.Minute)
			if !batch.KeepsHigherRanks() {
				t.Fatal("expected KeepsHigherRanks() = true initially")
			}

			activeSig := sig
			// 1st zero-hit flush: still keeps higher ranks.
			seedRankedWithSig(batch, activeSig, 1, "n1", "n2")
			resetBatchMetrics()
			hint, nextSig := tc.triggerFlush(batch, activeSig, 1)
			if hint != "" {
				t.Fatalf("got hint %q, want empty after first %s flush", hint, tc.name)
			}
			assertBatchCounters(t, testFwk.ProfileName(), map[string]int{metrics.BatchAttemptNoHint: 1}, map[string]int{tc.name: 1}, 0)
			if !batch.KeepsHigherRanks() {
				t.Fatalf("expected KeepsHigherRanks() = true after a single zero-hit %s flush", tc.name)
			}
			activeSig = nextSig

			// 2nd consecutive zero-hit flush: backs off immediately.
			seedRankedWithSig(batch, activeSig, 1, "n1", "n2")
			resetBatchMetrics()
			hint, nextSig = tc.triggerFlush(batch, activeSig, 2)
			if hint != "" {
				t.Fatalf("got hint %q, want empty after second %s flush", hint, tc.name)
			}
			assertBatchCounters(t, testFwk.ProfileName(), map[string]int{metrics.BatchAttemptNoHint: 1}, map[string]int{tc.name: 1}, 0)
			if batch.KeepsHigherRanks() {
				t.Fatalf("expected KeepsHigherRanks() = false after two consecutive zero-hit %s flushes", tc.name)
			}
			activeSig = nextSig

			// Staying in the same cycle with an empty batch keeps backoff active.
			batch.StoreScheduleResults(ctx, activeSig, "", "n3", nil, 1)
			if hint := batch.GetNodeHint(ctx, pod2, activeSig, newPGState(), 1); hint != "" {
				t.Fatalf("got hint %q, want empty when batch is empty", hint)
			}
			if batch.KeepsHigherRanks() {
				t.Fatal("expected KeepsHigherRanks() = false to persist across empty batches in the same cycle")
			}

			// Caching lowest-rank nodes and getting a hit resets backoff.
			seedRankedWithSig(batch, activeSig, 1, "n1", "n2")
			hint = batch.GetNodeHint(ctx, pod2, activeSig, newPGState(), 1)
			if hint != "n1" {
				t.Fatalf("got hint %q, want %q", hint, "n1")
			}
			batch.StoreScheduleResults(ctx, activeSig, hint, hint, nil, 1)
			if !batch.KeepsHigherRanks() {
				t.Fatal("expected KeepsHigherRanks() = true after batch hit")
			}

			// Flushing a batch that already had a hit via the same trigger does not increment the streak.
			resetBatchMetrics()
			hint, _ = tc.triggerFlush(batch, activeSig, 3)
			if hint != "" {
				t.Fatalf("got hint %q, want empty after %s flush", hint, tc.name)
			}
			assertBatchCounters(t, testFwk.ProfileName(), map[string]int{metrics.BatchAttemptNoHint: 1}, map[string]int{tc.name: 1}, 0)
			if batch.consecutiveZeroHitRankedFlushes != 0 {
				t.Errorf("consecutiveZeroHitRankedFlushes = %d, want 0 after flushing a batch that had a hit", batch.consecutiveZeroHitRankedFlushes)
			}
			if !batch.KeepsHigherRanks() {
				t.Fatal("expected KeepsHigherRanks() = true")
			}
		})
	}

	t.Run("explicit flush resets backoff", func(t *testing.T) {
		batch := newBackedOffBatch(t)
		batch.flush()
		if !batch.KeepsHigherRanks() {
			t.Fatal("expected explicit flush to reset backoff")
		}
	})

	t.Run("unrelated flush reason resets backoff", func(t *testing.T) {
		batch := newBackedOffBatch(t)
		seedRanked(batch, 1, "n1")
		// Expire the state to trigger BatchFlushExpired.
		batch.state.creationTime = time.Now().Add(-2 * time.Minute)
		if hint := batch.GetNodeHint(ctx, pod2, sig, newPGState(), 1); hint != "" {
			t.Fatalf("got hint %q, want empty", hint)
		}
		if !batch.KeepsHigherRanks() {
			t.Fatal("expected expired flush to reset backoff")
		}
	})

	t.Run("cycle change or ordinary cycle resets backoff and does not increment streak", func(t *testing.T) {
		// Cycle change resets backoff even when batch state is empty.
		batch := newBackedOffBatch(t)
		if batch.state != nil {
			t.Fatal("expected empty batch state after backoff flush")
		}
		if hint := batch.GetNodeHint(ctx, pod2, sig, newPGState(), 2); hint != "" {
			t.Fatalf("got hint %q, want empty on new cycle with empty state", hint)
		}
		if batch.consecutiveZeroHitRankedFlushes != 0 {
			t.Fatalf("consecutiveZeroHitRankedFlushes = %d, want 0 after cycle change with empty state", batch.consecutiveZeroHitRankedFlushes)
		}
		if !batch.KeepsHigherRanks() {
			t.Fatal("expected cycle change with empty state to reset backoff")
		}

		// Transition to an ordinary cycle resets backoff even when batch state is empty.
		batch = newBackedOffBatch(t)
		if batch.state != nil {
			t.Fatal("expected empty batch state after backoff flush")
		}
		if hint := batch.GetNodeHint(ctx, pod2, sig, framework.NewCycleState(), 1); hint != "" {
			t.Fatalf("got hint %q, want empty in ordinary cycle with empty state", hint)
		}
		if batch.consecutiveZeroHitRankedFlushes != 0 {
			t.Fatalf("consecutiveZeroHitRankedFlushes = %d, want 0 after ordinary cycle with empty state", batch.consecutiveZeroHitRankedFlushes)
		}
		if !batch.KeepsHigherRanks() {
			t.Fatal("expected ordinary cycle with empty state to reset backoff")
		}

		// Cycle change also resets backoff when batch state is populated.
		batch = newBackedOffBatch(t)
		seedRanked(batch, 1, "n1")
		if hint := batch.GetNodeHint(ctx, pod2, sig, newPGState(), 2); hint != "" {
			t.Fatalf("got hint %q, want empty on new cycle", hint)
		}
		if batch.consecutiveZeroHitRankedFlushes != 0 {
			t.Fatalf("consecutiveZeroHitRankedFlushes = %d, want 0 after cycle change", batch.consecutiveZeroHitRankedFlushes)
		}
		if !batch.KeepsHigherRanks() {
			t.Fatal("expected cycle change to reset backoff")
		}

		// Transition to an ordinary cycle with populated state must not increment the streak.
		seedRanked(batch, 3, "n1")
		batch.GetNodeHint(ctx, pod2, sig, framework.NewCycleState(), 3)
		if batch.consecutiveZeroHitRankedFlushes != 0 {
			t.Fatalf("consecutiveZeroHitRankedFlushes = %d, want 0 after ordinary-cycle flush", batch.consecutiveZeroHitRankedFlushes)
		}
		if !batch.KeepsHigherRanks() {
			t.Fatal("expected ordinary-cycle flush not to trigger backoff")
		}

		// An unranked pod_nominated flush resets a partial zero-hit ranked flush streak.
		seedRanked(batch, 4, "n1")
		batch.InvalidateNodeRanks()
		batch.GetNodeHint(ctx, pod2, sig, newPGState(), 4)
		if batch.consecutiveZeroHitRankedFlushes != 1 {
			t.Fatalf("consecutiveZeroHitRankedFlushes = %d, want 1", batch.consecutiveZeroHitRankedFlushes)
		}
		batch.StoreScheduleResults(ctx, sig, "", "n3", newTestNodes([]string{"n1"}), 4)
		if hint := batch.GetNodeHint(ctx, nominatedPod, sig, newPGState(), 4); hint != "" {
			t.Fatalf("got hint %q, want empty for nominated pod", hint)
		}
		if batch.consecutiveZeroHitRankedFlushes != 0 {
			t.Fatalf("consecutiveZeroHitRankedFlushes = %d, want 0 after unranked pod_nominated flush", batch.consecutiveZeroHitRankedFlushes)
		}
	})
}

type podGroupPostFilterCallbackPlugin struct {
	name string
	fh   fwk.Handle
}

func (pl *podGroupPostFilterCallbackPlugin) Name() string {
	return pl.name
}

func (pl *podGroupPostFilterCallbackPlugin) PodGroupPostFilter(ctx context.Context, _ fwk.PodGroupCycleState, _ fwk.PodGroupInfo, pgSchedulingFunc fwk.PodGroupSchedulingFunc) (*fwk.PodGroupPostFilterResult, *fwk.Status) {
	if _, status := pgSchedulingFunc(ctx, pl.fh.NewPodGroupCycleState()); !status.IsSuccess() {
		return nil, status
	}
	return &fwk.PodGroupPostFilterResult{}, fwk.NewStatus(fwk.Success)
}

func TestRunPodGroupPostFilterPluginsBatching(t *testing.T) {
	for _, opportunisticBatchingEnabled := range []bool{true, false} {
		t.Run(fmt.Sprintf("OpportunisticBatching=%v", opportunisticBatchingEnabled), func(t *testing.T) {
			featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
				features.GenericWorkload:       true,
				features.OpportunisticBatching: opportunisticBatchingEnabled,
			})

			_, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			pod1 := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "pod1", UID: types.UID(blockingPodID("1"))}}
			pod2 := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "pod2", UID: types.UID(blockingPodID("2"))}}
			pod3 := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "pod3", UID: types.UID(blockingPodID("3"))}}
			n3Info := framework.NewNodeInfo(pod1)
			n3Info.SetNode(&v1.Node{ObjectMeta: metav1.ObjectMeta{Name: "n3", UID: "n3"}})
			lister := &sharedLister{nodes: nodeInfoLister{n3Info}}

			const pgPostFilterPluginName = "pgPostFilterCallback"
			r := Registry{
				"batchTest":     newBatchTestPlugin,
				queueSortPlugin: newQueueSortPlugin,
				bindPlugin:      newBindPlugin,
				pgPostFilterPluginName: func(_ context.Context, _ runtime.Object, fh fwk.Handle) (fwk.Plugin, error) {
					return &podGroupPostFilterCallbackPlugin{name: pgPostFilterPluginName, fh: fh}, nil
				},
			}
			profile := config.KubeSchedulerProfile{
				Plugins: &config.Plugins{
					QueueSort:          config.PluginSet{Enabled: []config.Plugin{{Name: queueSortPlugin}}},
					Bind:               config.PluginSet{Enabled: []config.Plugin{{Name: bindPlugin}}},
					Filter:             config.PluginSet{Enabled: []config.Plugin{{Name: "batchTest"}}},
					PodGroupPostFilter: config.PluginSet{Enabled: []config.Plugin{{Name: pgPostFilterPluginName}}},
				},
			}

			f, err := NewFramework(ctx, r, &profile, WithSnapshotSharedLister(lister))
			if err != nil {
				t.Fatalf("Failed to create framework: %v", err)
			}
			defer func() { _ = f.Close() }()

			fwkImpl := f.(*frameworkImpl)
			sig := fwk.PodSignature("sig")
			state := framework.NewCycleState()

			if opportunisticBatchingEnabled {
				if fwkImpl.batch == nil {
					t.Fatal("expected non-nil batch when OpportunisticBatching is enabled")
				}
				f.StoreScheduleResults(ctx, sig, "", "n3", newTestNodes([]string{"n1", "n2"}), 1)
				if fwkImpl.batch.state == nil {
					t.Fatal("expected non-nil batch state before RunPodGroupPostFilterPlugins")
				}
			} else if fwkImpl.batch != nil {
				t.Fatal("expected nil batch when OpportunisticBatching is disabled")
			}

			schedulingFuncCalled := false
			pgSchedulingFunc := func(ctx context.Context, _ fwk.PodGroupCycleState) (*fwk.PodGroupAssignments, *fwk.Status) {
				schedulingFuncCalled = true
				if opportunisticBatchingEnabled {
					if !fwkImpl.batch.disabled {
						t.Error("expected batch.disabled to be true inside RunPodGroupPostFilterPlugins")
					}
					if fwkImpl.batch.state != nil {
						t.Error("expected batch.state to be cleared inside RunPodGroupPostFilterPlugins")
					}
					if hint := f.GetNodeHint(ctx, pod2, sig, state, 1); hint != "" {
						t.Errorf("expected empty hint inside RunPodGroupPostFilterPlugins, got %q", hint)
					}
					f.StoreScheduleResults(ctx, sig, "", "n1", newTestNodes([]string{"n2"}), 1)
					if fwkImpl.batch.state != nil {
						t.Error("expected StoreScheduleResults to be ignored inside RunPodGroupPostFilterPlugins")
					}
				}
				return &fwk.PodGroupAssignments{}, fwk.NewStatus(fwk.Success)
			}

			_, status := f.RunPodGroupPostFilterPlugins(ctx, framework.NewCycleState(), newQueuedPodGroupInfoForTest("default", "pg").PodGroupInfo, pgSchedulingFunc)
			if !status.IsSuccess() {
				t.Fatalf("RunPodGroupPostFilterPlugins failed: %v", status)
			}
			if !schedulingFuncCalled {
				t.Fatal("expected pgSchedulingFunc to be called")
			}

			if opportunisticBatchingEnabled {
				if fwkImpl.batch.disabled {
					t.Fatal("expected batch.disabled to be restored to false after RunPodGroupPostFilterPlugins")
				}
				if hint := f.GetNodeHint(ctx, pod2, sig, state, 1); hint != "" {
					t.Fatalf("expected empty hint immediately after RunPodGroupPostFilterPlugins, got %q", hint)
				}
				f.StoreScheduleResults(ctx, sig, "", "n3", newTestNodes([]string{"n1"}), 2)
				if hint := f.GetNodeHint(ctx, pod3, sig, state, 2); hint != "n1" {
					t.Fatalf("expected hint %q after RunPodGroupPostFilterPlugins re-enables batching, got %q", "n1", hint)
				}
			}
		})
	}
}
