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

package defaultpreemption

import (
	stdcmp "cmp"
	"context"
	"fmt"
	"math/rand"
	"slices"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"

	v1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/informers"
	clientsetfake "k8s.io/client-go/kubernetes/fake"
	corev1helpers "k8s.io/component-helpers/scheduling/corev1"
	"k8s.io/klog/v2"
	"k8s.io/klog/v2/ktesting"
	fwk "k8s.io/kube-scheduler/framework"
	internalcache "k8s.io/kubernetes/pkg/scheduler/backend/cache"
	internalqueue "k8s.io/kubernetes/pkg/scheduler/backend/queue"
	"k8s.io/kubernetes/pkg/scheduler/framework"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/defaultbinder"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/feature"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/queuesort"
	"k8s.io/kubernetes/pkg/scheduler/framework/preemption"
	frameworkruntime "k8s.io/kubernetes/pkg/scheduler/framework/runtime"
	st "k8s.io/kubernetes/pkg/scheduler/testing"
	tf "k8s.io/kubernetes/pkg/scheduler/testing/framework"
)

// legacyRankNodes ranks nodes like RankNodes did before it cached node ranks: it sorts the given nodes by the cost
// of their surviving victims for every call. Tests use it as the reference for RankNodes.
func legacyRankNodes(ctx context.Context, preemptionManager fwk.PreemptionManager, preemptionState *preemption.PodGroupPreemptionState, nodes []fwk.NodeInfo) []framework.NodeWithRank {
	type nodeVictimEval struct {
		nodeInfo fwk.NodeInfo
		victims  []fwk.PreemptionVictim
	}
	rankedNodes := make([]framework.NodeWithRank, 0, len(nodes))
	evals := make([]nodeVictimEval, 0, len(nodes))
	for _, nodeInfo := range nodes {
		victims := preemptionState.SurvivingVictimsOnNode(nodeInfo.Node().Name)
		if len(victims) == 0 {
			rankedNodes = append(rankedNodes, framework.NodeWithRank{
				NodeInfo: nodeInfo,
				Rank:     0,
			})
			continue
		}
		evals = append(evals, nodeVictimEval{
			nodeInfo: nodeInfo,
			victims:  victims,
		})
	}

	slices.SortStableFunc(evals, func(a, b nodeVictimEval) int {
		return preemptionManager.CompareVictimSets(ctx, a.victims, b.victims)
	})

	rank := 0
	for i := range evals {
		if i == 0 || preemptionManager.CompareVictimSets(ctx, evals[i-1].victims, evals[i].victims) != 0 {
			rank++
		}
		rankedNodes = append(rankedNodes, framework.NodeWithRank{
			NodeInfo: evals[i].nodeInfo,
			Rank:     rank,
		})
	}
	return rankedNodes
}

func toRankedNodes(nodes []framework.NodeWithRank) []rankedNode {
	ranked := make([]rankedNode, 0, len(nodes))
	for _, n := range nodes {
		ranked = append(ranked, rankedNode{Node: n.NodeInfo.Node().Name, Rank: n.Rank})
	}
	return ranked
}

// newRankNodesTestPlugin returns a DefaultPreemption plugin whose preemption manager uses the given comparator,
// or the default CompareVictimSets when it is nil, and the NodeInfos of the given nodes.
func newRankNodesTestPlugin(ctx context.Context, t *testing.T, nodes []*v1.Node, compareVictimSets func(set1, set2 []fwk.PreemptionVictim) int) (*DefaultPreemption, fwk.PreemptionManager, []fwk.NodeInfo) {
	t.Helper()
	logger := klog.FromContext(ctx)
	fts := feature.Features{EnableGenericWorkload: true}
	snapshot := internalcache.NewSnapshot(nil, nodes)
	client := clientsetfake.NewClientset()
	informerFactory := informers.NewSharedInformerFactory(client, 0)
	manager := &mockPreemptionManager{compareVictimSets: compareVictimSets}
	f, err := tf.NewFramework(ctx, []tf.RegisterPluginFunc{
		tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
		tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
	}, "",
		frameworkruntime.WithClientSet(client),
		frameworkruntime.WithSnapshotSharedLister(snapshot),
		frameworkruntime.WithMutableSnapshotLister(snapshot),
		frameworkruntime.WithInformerFactory(informerFactory),
		frameworkruntime.WithLogger(logger),
		frameworkruntime.WithPodGroupManager(internalcache.New(ctx, nil, true, false)),
		frameworkruntime.WithPodNominator(internalqueue.NewSchedulingQueue(nil, informerFactory)),
		frameworkruntime.WithPreemptionManager(func(fh fwk.Handle) fwk.PreemptionManager {
			m := preemption.NewPreemptionManager(fh, fts)
			manager.PreemptionManager = m
			manager.PreemptionExecutor = m.Executor()
			return manager
		}),
	)
	if err != nil {
		t.Fatal(err)
	}
	pl, err := New(ctx, getDefaultDefaultPreemptionArgs(), f, fts)
	if err != nil {
		t.Fatal(err)
	}
	nodeInfos := make([]fwk.NodeInfo, 0, len(nodes))
	for _, n := range nodes {
		nodeInfo, err := snapshot.NodeInfos().Get(n.Name)
		if err != nil {
			t.Fatal(err)
		}
		nodeInfos = append(nodeInfos, nodeInfo)
	}
	return pl, manager, nodeInfos
}

func newRankNodesTestVictim(t *testing.T, priority int32, keyType fwk.EntityKeyType, pdbViolations int, pods ...*v1.Pod) *testPreemptionVictim {
	t.Helper()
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
	return &testPreemptionVictim{Victim: v, pdbViolations: pdbViolations}
}

// orderAsGenerated orders victims like GenerateVictims: non-violating victims from the least to the most
// important one, followed by PDB-violating victims from the least to the most important one.
func orderAsGenerated(victims []*testPreemptionVictim) []fwk.PreemptionVictim {
	byImportance := func(a, b *testPreemptionVictim) int {
		switch {
		case preemption.MoreImportantVictim(a, b):
			return 1
		case preemption.MoreImportantVictim(b, a):
			return -1
		default:
			return 0
		}
	}
	var nonViolating, violating []*testPreemptionVictim
	for _, v := range victims {
		if v.pdbViolations > 0 {
			violating = append(violating, v)
		} else {
			nonViolating = append(nonViolating, v)
		}
	}
	slices.SortStableFunc(nonViolating, byImportance)
	slices.SortStableFunc(violating, byImportance)
	var ordered []fwk.PreemptionVictim
	for _, v := range append(nonViolating, violating...) {
		ordered = append(ordered, v)
	}
	return ordered
}

// TestRankNodesMatchesLegacy compares RankNodes with sorting the candidate nodes on every call, across random
// victims, condemnations by Reserve, reverts by Unreserve, clones and subsets of candidate nodes.
func TestRankNodesMatchesLegacy(t *testing.T) {
	comparators := map[string]func(set1, set2 []fwk.PreemptionVictim) int{
		"default CompareVictimSets": nil,
		"total pod priority": func(set1, set2 []fwk.PreemptionVictim) int {
			sum := func(set []fwk.PreemptionVictim) int {
				total := 0
				for _, v := range set {
					for _, pi := range v.Pods() {
						total += int(corev1helpers.PodPriority(pi.GetPod()))
					}
				}
				return total
			}
			return stdcmp.Compare(sum(set1), sum(set2))
		},
	}
	preemptor := st.MakePod().Name("preemptor").UID("preemptor").Priority(1000).Obj()
	var rankCalls, sortedCalls int
	for name, compareVictimSets := range comparators {
		for seed := int64(1); seed <= 100; seed++ {
			t.Run(fmt.Sprintf("%s/seed=%d", name, seed), func(t *testing.T) {
				_, ctx := ktesting.NewTestContext(t)
				rng := rand.New(rand.NewSource(seed))
				var nodes []*v1.Node
				var nodeNames []string
				for i := range 1 + rng.Intn(25) {
					nodeNames = append(nodeNames, fmt.Sprintf("node-%d", i))
					nodes = append(nodes, st.MakeNode().Name(nodeNames[i]).Obj())
				}
				var victims []*testPreemptionVictim
				for i := range 1 + rng.Intn(30) {
					priority := int32(10 * (1 + rng.Intn(4)))
					keyType, numPods := fwk.PodKeyType, 1
					if rng.Intn(3) == 0 {
						keyType, numPods = fwk.PodGroupKeyType, 1+rng.Intn(3)
					}
					var pods []*v1.Pod
					for j := range numPods {
						podName := fmt.Sprintf("victim-%d-%d", i, j)
						pods = append(pods, st.MakePod().Name(podName).UID(podName).Node(nodeNames[rng.Intn(len(nodeNames))]).
							Priority(priority).StartTime(metav1.NewTime(time.Date(2026, 1, 1, 0, 0, rng.Intn(5), 0, time.UTC))).Obj())
					}
					pdbViolations := 0
					if rng.Intn(4) == 0 {
						pdbViolations = 1 + rng.Intn(2)
					}
					victims = append(victims, newRankNodesTestVictim(t, priority, keyType, pdbViolations, pods...))
				}

				pl, manager, nodeInfos := newRankNodesTestPlugin(ctx, t, nodes, compareVictimSets)
				preemptionState := preemption.NewPodGroupPreemptionState(orderAsGenerated(victims))
				podGroupState := framework.NewCycleState()
				preemptionState.WriteToPodGroupCycleState(podGroupState)
				newCycleState := func() fwk.CycleState {
					s := framework.NewCycleState()
					s.SetPodGroupCycleState(podGroupState)
					return s
				}
				type reservation struct {
					state    fwk.CycleState
					nodeName string
				}
				var reservations []reservation
				for step := range 40 {
					switch op := rng.Intn(10); {
					case op < 5:
						candidates := slices.Clone(nodeInfos)
						rng.Shuffle(len(candidates), func(i, j int) { candidates[i], candidates[j] = candidates[j], candidates[i] })
						candidates = candidates[:1+rng.Intn(len(candidates))]
						got, status := pl.RankNodes(ctx, newCycleState(), preemptor, candidates)
						if !status.IsSuccess() {
							t.Fatalf("Step %d: RankNodes failed: %v", step, status)
						}
						want := legacyRankNodes(ctx, manager, preemptionState, candidates)
						if diff := cmp.Diff(toRankedNodes(want), toRankedNodes(got)); diff != "" {
							t.Fatalf("Step %d: RankNodes differs from sorting the candidate nodes (-want, +got):\n%s", step, diff)
						}
						rankCalls++
						preemptionState.WithNodeRanks(func(set1, set2 []fwk.PreemptionVictim) int {
							return manager.CompareVictimSets(ctx, set1, set2)
						}, func(_ map[string]int, maxRank int) {
							if maxRank > len(candidates) {
								sortedCalls++
							}
						})
					case op < 8:
						state := newCycleState()
						nodeName := nodeNames[rng.Intn(len(nodeNames))]
						if status := pl.Reserve(ctx, state, preemptor, nodeName); !status.IsSuccess() {
							t.Fatalf("Step %d: Reserve failed: %v", step, status)
						}
						reservations = append(reservations, reservation{state: state, nodeName: nodeName})
					case op < 9:
						if len(reservations) == 0 {
							continue
						}
						i := rng.Intn(len(reservations))
						pl.Unreserve(ctx, reservations[i].state, preemptor, reservations[i].nodeName)
						reservations = slices.Delete(reservations, i, i+1)
					default:
						preemptionState = preemptionState.Clone().(*preemption.PodGroupPreemptionState)
						podGroupState = framework.NewCycleState()
						preemptionState.WriteToPodGroupCycleState(podGroupState)
						reservations = nil
					}
				}
			})
		}
	}
	if sortedCalls == 0 || sortedCalls == rankCalls {
		t.Errorf("RankNodes calls with more ranks than candidate nodes: %d of %d, want some but not all", sortedCalls, rankCalls)
	}
}

func TestRankNodesCachesRanks(t *testing.T) {
	_, ctx := ktesting.NewTestContext(t)
	newPod := func(name, nodeName string) *v1.Pod {
		return st.MakePod().Name(name).UID(name).Node(nodeName).Priority(10).Obj()
	}
	victims := []*testPreemptionVictim{
		newRankNodesTestVictim(t, 10, fwk.PodKeyType, 0, newPod("a", "node1")),
		newRankNodesTestVictim(t, 20, fwk.PodKeyType, 0, newPod("b", "node2")),
		newRankNodesTestVictim(t, 10, fwk.PodGroupKeyType, 0, newPod("c-1", "node3"), newPod("c-2", "node4")),
		newRankNodesTestVictim(t, 20, fwk.PodKeyType, 0, newPod("d", "node4")),
	}
	var nodes []*v1.Node
	for i := range 5 {
		nodes = append(nodes, st.MakeNode().Name(fmt.Sprintf("node%d", i+1)).Obj())
	}
	compareCalls := 0
	var defaultManager fwk.PreemptionManager
	pl, manager, nodeInfos := newRankNodesTestPlugin(ctx, t, nodes, func(set1, set2 []fwk.PreemptionVictim) int {
		compareCalls++
		return defaultManager.CompareVictimSets(ctx, set1, set2)
	})
	defaultManager = manager.(*mockPreemptionManager).PreemptionManager

	preemptionState := preemption.NewPodGroupPreemptionState(orderAsGenerated(victims))
	podGroupState := framework.NewCycleState()
	preemptionState.WriteToPodGroupCycleState(podGroupState)
	newCycleState := func() fwk.CycleState {
		s := framework.NewCycleState()
		s.SetPodGroupCycleState(podGroupState)
		return s
	}
	preemptor := st.MakePod().Name("preemptor").UID("preemptor").Priority(1000).Obj()
	checkRankNodes := func(t *testing.T, candidates []fwk.NodeInfo, want []rankedNode, wantRanked bool) {
		t.Helper()
		callsBefore := compareCalls
		got, status := pl.RankNodes(ctx, newCycleState(), preemptor, candidates)
		if !status.IsSuccess() {
			t.Fatalf("RankNodes failed: %v", status)
		}
		ranked := compareCalls > callsBefore
		if diff := cmp.Diff(want, toRankedNodes(got)); diff != "" {
			t.Errorf("Unexpected ranked nodes (-want, +got):\n%s", diff)
		}
		if ranked != wantRanked {
			t.Errorf("Nodes ranked again = %v, want %v", ranked, wantRanked)
		}
		if diff := cmp.Diff(toRankedNodes(legacyRankNodes(ctx, defaultManager, preemptionState, candidates)), toRankedNodes(got)); diff != "" {
			t.Errorf("RankNodes differs from sorting the candidate nodes (-want, +got):\n%s", diff)
		}
	}

	// Costs: node1 (a, priority 10) < node3 (c, priority 10, 2 pods) < node2 (b, priority 20) < node4 (c and d).
	initial := []rankedNode{{"node5", 0}, {"node1", 1}, {"node3", 2}, {"node2", 3}, {"node4", 4}}
	checkRankNodes(t, nodeInfos, initial, true)
	checkRankNodes(t, nodeInfos, initial, false)
	// Fewer candidates than ranks, so RankNodes sorts them by their cached ranks.
	checkRankNodes(t, []fwk.NodeInfo{nodeInfos[3], nodeInfos[0]}, []rankedNode{{"node1", 1}, {"node4", 2}}, false)

	// Condemning the only victim on node1 doesn't change the order of other nodes.
	if status := pl.Reserve(ctx, newCycleState(), preemptor, "node1"); !status.IsSuccess() {
		t.Fatalf("Reserve failed: %v", status)
	}
	checkRankNodes(t, nodeInfos, []rankedNode{{"node1", 0}, {"node5", 0}, {"node3", 1}, {"node2", 2}, {"node4", 3}}, false)

	// Condemning c leaves d on node4, which needs ranking the nodes again.
	reserveState := newCycleState()
	if status := pl.Reserve(ctx, reserveState, preemptor, "node3"); !status.IsSuccess() {
		t.Fatalf("Reserve failed: %v", status)
	}
	checkRankNodes(t, nodeInfos, []rankedNode{{"node1", 0}, {"node3", 0}, {"node5", 0}, {"node2", 1}, {"node4", 1}}, true)

	pl.Unreserve(ctx, reserveState, preemptor, "node3")
	checkRankNodes(t, nodeInfos, []rankedNode{{"node1", 0}, {"node5", 0}, {"node3", 1}, {"node2", 2}, {"node4", 3}}, true)
}
