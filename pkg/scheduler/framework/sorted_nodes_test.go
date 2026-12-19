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

package framework

import (
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	fwk "k8s.io/kube-scheduler/framework"
)

func TestSortedScoredNodes_Pop(t *testing.T) {
	tests := []struct {
		name     string
		input    []fwk.NodePluginScores
		expected []fwk.NodePluginScores
	}{
		{
			name:     "empty",
			input:    []fwk.NodePluginScores{},
			expected: []fwk.NodePluginScores{},
		},
		{
			name: "single node",
			input: []fwk.NodePluginScores{
				{Name: "node1", TotalScore: 5},
			},
			expected: []fwk.NodePluginScores{
				{Name: "node1", TotalScore: 5},
			},
		},
		{
			name: "descending by TotalScore",
			input: []fwk.NodePluginScores{
				{Name: "node1", TotalScore: 1},
				{Name: "node3", TotalScore: 3},
				{Name: "node2", TotalScore: 2},
			},
			expected: []fwk.NodePluginScores{
				{Name: "node3", TotalScore: 3},
				{Name: "node2", TotalScore: 2},
				{Name: "node1", TotalScore: 1},
			},
		},
		{
			name: "tie-break by Randomizer",
			input: []fwk.NodePluginScores{
				{Name: "nodeA", TotalScore: 5, Randomizer: 1},
				{Name: "nodeB", TotalScore: 5, Randomizer: 3},
				{Name: "nodeC", TotalScore: 5, Randomizer: 2},
			},
			expected: []fwk.NodePluginScores{
				{Name: "nodeB", TotalScore: 5, Randomizer: 3},
				{Name: "nodeC", TotalScore: 5, Randomizer: 2},
				{Name: "nodeA", TotalScore: 5, Randomizer: 1},
			},
		},
		{
			name: "mixed scores and tie-breaks",
			input: []fwk.NodePluginScores{
				{Name: "node3.1", TotalScore: 3, Randomizer: 1},
				{Name: "node2", TotalScore: 2},
				{Name: "node1", TotalScore: 1},
				{Name: "node3.2", TotalScore: 3, Randomizer: 2},
			},
			expected: []fwk.NodePluginScores{
				{Name: "node3.2", TotalScore: 3, Randomizer: 2},
				{Name: "node3.1", TotalScore: 3, Randomizer: 1},
				{Name: "node2", TotalScore: 2},
				{Name: "node1", TotalScore: 1},
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			s := NewSortedScoredNodes(tc.input)
			if s.Ranked() {
				t.Errorf("Ranked() = true, want false")
			}
			var got []fwk.NodePluginScores
			for s.Len() > 0 {
				got = append(got, s.Pop())
			}
			if diff := cmp.Diff(tc.expected, got, cmpopts.EquateEmpty()); diff != "" {
				t.Errorf("pop order mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestSortedRankedNodes_Pop(t *testing.T) {
	tests := []struct {
		name     string
		input    []fwk.NodePluginScores
		ranks    []int
		expected []string
	}{
		{
			name:     "empty",
			input:    []fwk.NodePluginScores{},
			ranks:    []int{},
			expected: nil,
		},
		{
			name: "nil ranks leave the order to the scores",
			input: []fwk.NodePluginScores{
				{Name: "node1", TotalScore: 1},
				{Name: "node3", TotalScore: 3},
				{Name: "node2", TotalScore: 2},
			},
			expected: []string{"node3", "node2", "node1"},
		},
		{
			name: "lower rank goes first regardless of the score",
			input: []fwk.NodePluginScores{
				{Name: "node1", TotalScore: 100},
				{Name: "node2", TotalScore: 50},
				{Name: "node3", TotalScore: 1},
			},
			ranks:    []int{2, 1, 0},
			expected: []string{"node3", "node2", "node1"},
		},
		{
			name: "score and then Randomizer order the nodes of a rank",
			input: []fwk.NodePluginScores{
				{Name: "node1", TotalScore: 5, Randomizer: 1},
				{Name: "node2", TotalScore: 100},
				{Name: "node3", TotalScore: 7},
				{Name: "node4", TotalScore: 5, Randomizer: 2},
				{Name: "node5", TotalScore: 90},
			},
			ranks:    []int{0, 1, 0, 0, 1},
			expected: []string{"node3", "node4", "node1", "node2", "node5"},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			s := NewSortedRankedNodes(tc.input, tc.ranks)
			wantRanked := tc.ranks != nil
			if got := s.Ranked(); got != wantRanked {
				t.Errorf("Ranked() = %v, want %v", got, wantRanked)
			}
			expectedRanks := make(map[string]int, len(tc.input))
			for i, n := range tc.input {
				if wantRanked {
					expectedRanks[n.Name] = tc.ranks[i]
				}
			}
			if _, ok := s.LastPoppedRank("node1"); ok {
				t.Error("LastPoppedRank() returned ok=true before any Pop")
			}
			if got := len(s.UnorderedList()); got != len(tc.input) {
				t.Errorf("len(UnorderedList()) = %d, want %d", got, len(tc.input))
			}
			assertUnorderedRanksMatch := func() {
				t.Helper()
				list := s.UnorderedList()
				ranks := s.UnorderedRanks()
				if !wantRanked {
					if ranks != nil {
						t.Errorf("UnorderedRanks() = %v, want nil for unranked nodes", ranks)
					}
					return
				}
				if ranks == nil || len(ranks) != len(list) {
					t.Fatalf("UnorderedRanks() = %v (len %d), want non-nil len %d", ranks, len(ranks), len(list))
				}
				for i, n := range list {
					if ranks[i] != expectedRanks[n.Name] {
						t.Errorf("UnorderedRanks()[%d] for %q = %d, want %d", i, n.Name, ranks[i], expectedRanks[n.Name])
					}
				}
				// Mutating the returned copy must not affect the heap.
				if len(ranks) > 0 {
					ranks[0] = -1
				}
			}
			assertUnorderedRanksMatch()
			var got []string
			for s.Len() > 0 {
				popped := s.Pop()
				got = append(got, popped.Name)
				gotRank, ok := s.LastPoppedRank(popped.Name)
				if ok != wantRanked {
					t.Errorf("LastPoppedRank(%q) ok = %v, want %v", popped.Name, ok, wantRanked)
				} else if wantRanked && gotRank != expectedRanks[popped.Name] {
					t.Errorf("LastPoppedRank(%q) = %d, want %d", popped.Name, gotRank, expectedRanks[popped.Name])
				}
				if _, ok := s.LastPoppedRank("other-node"); ok {
					t.Error("LastPoppedRank(other-node) returned ok=true, want false")
				}
				assertUnorderedRanksMatch()
			}
			if got := s.Ranked(); got != wantRanked {
				t.Errorf("Ranked() after draining = %v, want %v", got, wantRanked)
			}
			if diff := cmp.Diff(tc.expected, got); diff != "" {
				t.Errorf("pop order mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestSortedRankedNodes_TopRanked(t *testing.T) {
	t.Run("unranked non-empty returns false", func(t *testing.T) {
		s := NewSortedScoredNodes([]fwk.NodePluginScores{{Name: "node1", TotalScore: 10}})
		if name, rank, ok := s.TopRanked(); ok || name != "" || rank != 0 {
			t.Errorf("TopRanked() = (%q, %d, %v), want (\"\", 0, false)", name, rank, ok)
		}
	})

	t.Run("empty ranked returns false", func(t *testing.T) {
		s := NewSortedRankedNodes([]fwk.NodePluginScores{}, []int{})
		if name, rank, ok := s.TopRanked(); ok || name != "" || rank != 0 {
			t.Errorf("TopRanked() = (%q, %d, %v), want (\"\", 0, false)", name, rank, ok)
		}
	})

	t.Run("ranked matches each subsequent Pop until empty", func(t *testing.T) {
		s := NewSortedRankedNodes(
			[]fwk.NodePluginScores{
				{Name: "node1", TotalScore: 100},
				{Name: "node2", TotalScore: 50},
				{Name: "node3", TotalScore: 80},
				{Name: "node4", TotalScore: 10},
			},
			[]int{2, 1, 1, 0},
		)
		want := []struct {
			name string
			rank int
		}{
			{"node4", 0},
			{"node3", 1},
			{"node2", 1},
			{"node1", 2},
		}
		for _, w := range want {
			gotName, gotRank, ok := s.TopRanked()
			if !ok || gotName != w.name || gotRank != w.rank {
				t.Fatalf("TopRanked() = (%q, %d, %v), want (%q, %d, true)", gotName, gotRank, ok, w.name, w.rank)
			}
			popped := s.Pop()
			if popped.Name != gotName {
				t.Fatalf("Pop().Name = %q, want TopRanked() %q", popped.Name, gotName)
			}
		}
		if name, rank, ok := s.TopRanked(); ok || name != "" || rank != 0 {
			t.Errorf("TopRanked() after draining = (%q, %d, %v), want (\"\", 0, false)", name, rank, ok)
		}
	})
}

func TestNewSortedRankedNodes_PanicsOnLengthMismatch(t *testing.T) {
	scores := []fwk.NodePluginScores{{Name: "node1", TotalScore: 10}}
	for _, tc := range []struct {
		name  string
		ranks []int
	}{
		{name: "fewer ranks than scores", ranks: []int{}},
		{name: "more ranks than scores", ranks: []int{0, 1}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			defer func() {
				if recover() == nil {
					t.Fatal("expected NewSortedRankedNodes to panic on mismatched ranks length")
				}
			}()
			NewSortedRankedNodes(scores, tc.ranks)
		})
	}
}

func TestSortedScoredNodes_Len(t *testing.T) {
	nodes := []fwk.NodePluginScores{
		{Name: "node1", TotalScore: 10},
		{Name: "node2", TotalScore: 20},
		{Name: "node3", TotalScore: 30},
	}
	s := NewSortedScoredNodes(nodes)
	for want := len(nodes); want > 0; want-- {
		if got := s.Len(); got != want {
			t.Fatalf("Len() = %d, want %d", got, want)
		}
		s.Pop()
	}
	if got := s.Len(); got != 0 {
		t.Errorf("Len() after all pops = %d, want 0", got)
	}
}

func TestSortedScoredNodes_List(t *testing.T) {
	sortByName := cmpopts.SortSlices(func(a, b fwk.NodePluginScores) bool {
		return a.Name < b.Name
	})
	tests := []struct {
		name     string
		input    []fwk.NodePluginScores
		popCount int
		expected []fwk.NodePluginScores
	}{
		{
			name:     "empty",
			input:    []fwk.NodePluginScores{},
			expected: []fwk.NodePluginScores{},
		},
		{
			name: "all nodes before any pops",
			input: []fwk.NodePluginScores{
				{Name: "node1", TotalScore: 1},
				{Name: "node2", TotalScore: 2},
				{Name: "node3", TotalScore: 3},
			},
			expected: []fwk.NodePluginScores{
				{Name: "node1", TotalScore: 1},
				{Name: "node2", TotalScore: 2},
				{Name: "node3", TotalScore: 3},
			},
		},
		{
			name: "remaining nodes after a pop",
			input: []fwk.NodePluginScores{
				{Name: "node1", TotalScore: 1},
				{Name: "node2", TotalScore: 2},
				{Name: "node3", TotalScore: 3},
			},
			popCount: 1,
			expected: []fwk.NodePluginScores{
				{Name: "node1", TotalScore: 1},
				{Name: "node2", TotalScore: 2},
			},
		},
		{
			name: "empty after all pops",
			input: []fwk.NodePluginScores{
				{Name: "node1", TotalScore: 1},
				{Name: "node2", TotalScore: 2},
			},
			popCount: 2,
			expected: []fwk.NodePluginScores{},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			s := NewSortedScoredNodes(tc.input)
			for range tc.popCount {
				s.Pop()
			}
			got := s.UnorderedList()
			if diff := cmp.Diff(tc.expected, got, sortByName, cmpopts.EquateEmpty()); diff != "" {
				t.Errorf("List() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}
