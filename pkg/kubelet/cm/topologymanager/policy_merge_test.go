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

package topologymanager

import (
	"fmt"
	"math/rand"
	"testing"

	utilfeature "k8s.io/apiserver/pkg/util/feature"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	"k8s.io/component-base/metrics/testutil"
	"k8s.io/klog/v2"
	kubefeatures "k8s.io/kubernetes/pkg/features"
	"k8s.io/kubernetes/pkg/kubelet/cm/topologymanager/bitmask"
	"k8s.io/kubernetes/pkg/kubelet/metrics"
)

// scoredDimensions names the n resources of a merge and gives each a score
// weight, so that hint scores take part in the merge the way they do when a
// NUMA allocation strategy is configured.
func scoredDimensions(n int, weights []int) ([]string, map[string]int) {
	resources := make([]string, n)
	scoreWeights := make(map[string]int, n)
	for i := range resources {
		resources[i] = fmt.Sprintf("resource-%d", i)
		scoreWeights[resources[i]] = weights[i%len(weights)]
	}
	return resources, scoreWeights
}

// Keep the exhaustive traversal as an independent oracle for pruning changes.
func mergeExhaustive(merger HintMerger) TopologyHint {
	logger := klog.Background()
	defaultAffinity := merger.NUMAInfo.DefaultAffinityMask()
	permutation := make([]TopologyHint, len(merger.Hints))
	var best *TopologyHint
	var iterate func(int)
	iterate = func(dim int) {
		if dim == len(merger.Hints) {
			candidate := merger.mergePermutation(logger, defaultAffinity, permutation)
			best = merger.compare(merger.CompareNUMAAffinityMasks, best, &candidate)
			return
		}
		for _, hint := range merger.Hints[dim].hints {
			permutation[dim] = hint
			iterate(dim + 1)
		}
	}
	iterate(0)
	if best == nil {
		return TopologyHint{NUMANodeAffinity: defaultAffinity}
	}
	return *best
}

func TestHintMergerMergeEquivalentPrefixes(t *testing.T) {
	for _, tc := range []struct {
		name  string
		hints [][]TopologyHint
		want  TopologyHint
	}{
		{
			name: "nil and default affinity have different preferred continuations",
			hints: [][]TopologyHint{
				{
					{NUMANodeAffinity: NewTestBitMask(0, 1), Preferred: true, Score: 10},
					{Preferred: true, Score: 90},
				},
				{{NUMANodeAffinity: NewTestBitMask(0), Preferred: true, Score: 20}},
			},
			want: TopologyHint{NUMANodeAffinity: NewTestBitMask(0), Preferred: true, Score: 20},
		},
		{
			name: "first affinity is compared before clipping to NUMA nodes",
			hints: [][]TopologyHint{
				{
					{NUMANodeAffinity: NewTestBitMask(0, 2), Preferred: true, Score: 10},
					{NUMANodeAffinity: NewTestBitMask(0), Preferred: true, Score: 90},
				},
				{{NUMANodeAffinity: NewTestBitMask(0), Preferred: true, Score: 20}},
			},
			want: TopologyHint{NUMANodeAffinity: NewTestBitMask(0), Preferred: true, Score: 55},
		},
		{
			name: "equal non-preferred prefixes retain the first score",
			hints: [][]TopologyHint{
				{
					{NUMANodeAffinity: NewTestBitMask(0), Score: 10},
					{NUMANodeAffinity: NewTestBitMask(0), Score: 90},
				},
				{
					{NUMANodeAffinity: NewTestBitMask(0), Preferred: true, Score: 21},
					{NUMANodeAffinity: NewTestBitMask(0), Preferred: true, Score: 81},
				},
				{{Preferred: true, Score: 100}},
			},
			want: TopologyHint{NUMANodeAffinity: NewTestBitMask(0), Score: 15},
		},
		{
			name:  "empty dimension",
			hints: [][]TopologyHint{{{NUMANodeAffinity: NewTestBitMask(0), Preferred: true}}, {}},
			want:  TopologyHint{NUMANodeAffinity: NewTestBitMask(0, 1)},
		},
		{
			name: "empty intersection",
			hints: [][]TopologyHint{
				{{NUMANodeAffinity: NewTestBitMask(0), Preferred: true}},
				{{NUMANodeAffinity: NewTestBitMask(1), Preferred: true}},
			},
			want: TopologyHint{NUMANodeAffinity: NewTestBitMask(0, 1)},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			resources, weights := scoredDimensions(len(tc.hints), []int{1})
			merger := NewHintMerger(commonNUMAInfoTwoNodes(), namedHintLists(resources, tc.hints), PolicyBestEffort, PolicyOptions{NUMAScoreWeights: weights})
			got := merger.Merge(klog.Background())
			if !got.IsEqual(tc.want) || got.Score != tc.want.Score {
				t.Fatalf("expected %v, got %v", tc.want, got)
			}
		})
	}
}

func TestHintMergerMergeEquivalentToExhaustive(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, kubefeatures.TopologyManagerPolicyAlphaOptions, true)
	for _, preferClosest := range []bool{false, true} {
		for _, strategy := range []string{NUMAAllocationStrategyNone, NUMAAllocationStrategyMostAllocated, NUMAAllocationStrategyLeastAllocated} {
			t.Run(fmt.Sprintf("closest=%t/strategy=%s", preferClosest, strategy), func(t *testing.T) {
				metrics.Register()
				metrics.TopologyManagerNUMAScoreSelectionTotal.Reset()
				t.Cleanup(metrics.TopologyManagerNUMAScoreSelectionTotal.Reset)
				expectedCount := float64(0)
				r := rand.New(rand.NewSource(137700))
				// Four dimensions of up to five hints keep exhaustive traversal
				// bounded at 625 permutations. Include empty dimensions and masks,
				// nil affinities, duplicate prefixes and nodes outside the machine.
				for iteration := range 500 {
					hints := make([][]TopologyHint, r.Intn(5))
					for dim := range hints {
						for range r.Intn(6) {
							var affinity bitmask.BitMask
							if r.Intn(3) != 0 {
								var nodes []int
								for node := range 9 {
									if r.Intn(2) == 0 {
										nodes = append(nodes, node)
									}
								}
								affinity = NewTestBitMask(nodes...)
							}
							hints[dim] = append(hints[dim], TopologyHint{
								NUMANodeAffinity: affinity, Preferred: r.Intn(2) == 0, Score: int64(r.Intn(101)),
							})
						}
					}
					// Weight 0 drops a resource from the score entirely, and the
					// weights differ so that equivalent-looking prefixes can still
					// aggregate to different scores.
					resources, weights := scoredDimensions(len(hints), []int{1, 3, 0, 2})
					merger := NewHintMerger(commonNUMAInfoEightNodes(), namedHintLists(resources, hints), PolicyBestEffort, PolicyOptions{
						PreferClosestNUMA:      preferClosest,
						NUMAAllocationStrategy: strategy,
						NUMAScoreWeights:       weights,
					})
					got := merger.Merge(klog.Background())
					want := mergeExhaustive(merger)
					if !got.IsEqual(want) || got.Score != want.Score {
						t.Fatalf("iteration %d: expected %v, got %v; hints=%v", iteration, want, got, hints)
					}
					if strategy != NUMAAllocationStrategyNone {
						// Fold the same ordered candidates with the displaced comparator,
						// independently of the optimized traversal and its metric update.
						withoutStrategy := merger
						withoutStrategy.CompareNUMAAffinityMasks = merger.CompareNUMAAffinityMasksWithoutStrategy
						displaced := mergeExhaustive(withoutStrategy)
						if !want.NUMANodeAffinity.IsEqual(displaced.NUMANodeAffinity) {
							expectedCount++
						}
					}
				}
				for _, label := range []string{NUMAAllocationStrategyNone, NUMAAllocationStrategyMostAllocated, NUMAAllocationStrategyLeastAllocated} {
					wantCount := float64(0)
					if label == strategy {
						wantCount = expectedCount
					}
					count, err := testutil.GetCounterMetricValue(metrics.TopologyManagerNUMAScoreSelectionTotal.WithLabelValues(label))
					if err != nil {
						t.Fatal(err)
					}
					if count != wantCount {
						t.Errorf("%s selection counter: expected %v, got %v", label, wantCount, count)
					}
				}
			})
		}
	}
}

func repeatedAffinityMerger(nodes []int) (HintMerger, int) {
	var providerHints []TopologyHint
	bitmask.IterateBitMasks(nodes, func(mask bitmask.BitMask) {
		providerHints = append(providerHints, TopologyHint{NUMANodeAffinity: mask})
	})
	hints := [][]TopologyHint{providerHints, providerHints, providerHints, providerHints}
	return NewHintMerger(&NUMAInfo{Nodes: nodes}, unnamedHintLists(hints), PolicyBestEffort, PolicyOptions{}), len(providerHints)
}

func TestHintMergerMergeRepeatedAffinities(t *testing.T) {
	merger, maskCount := repeatedAffinityMerger([]int{0, 1, 2, 3})
	compare := merger.CompareNUMAAffinityMasks
	comparisons := 0
	merger.CompareNUMAAffinityMasks = func(current, candidate *TopologyHint) *TopologyHint {
		comparisons++
		return compare(current, candidate)
	}
	got := merger.Merge(klog.Background())
	want := TopologyHint{NUMANodeAffinity: NewTestBitMask(0)}
	if !got.IsEqual(want) {
		t.Fatalf("expected %v, got %v", want, got)
	}
	if comparisons > maskCount {
		t.Errorf("compared %d merged affinities, expected at most %d distinct masks", comparisons, maskCount)
	}
}

func BenchmarkHintMergerNoPreferred(b *testing.B) {
	for _, nodes := range [][]int{{0, 1, 2, 3}, {0, 1, 2, 3, 4, 5, 6, 7}} {
		name := "four-nodes"
		if len(nodes) == 8 {
			name = "eight-nodes"
		}
		b.Run(name, func(b *testing.B) {
			merger, _ := repeatedAffinityMerger(nodes)
			logger := klog.Background()
			b.ResetTimer()
			for b.Loop() {
				merger.Merge(logger)
			}
		})
	}
}
