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
	"errors"
	"fmt"
	"slices"
	"sync"

	"k8s.io/apimachinery/pkg/util/sets"
	fwk "k8s.io/kube-scheduler/framework"
)

// PodGroupPreemptionStateKey is the PodGroupCycleState key used to store PodGroupPreemptionState.
const PodGroupPreemptionStateKey fwk.StateKey = "PodGroupPreemptionState"

// PodGroupPreemptionState tracks dynamic victim eviction state across sequential
// pod scheduling attempts within a single PodGroup preemption evaluation.
type PodGroupPreemptionState struct {
	lock sync.RWMutex

	// victimsByNode maps nodeName -> list of potential PreemptionVictims that have
	// at least one pod scheduled on that node, sorted from least to most preferred for preemption.
	victimsByNode map[string][]fwk.PreemptionVictim

	// condemned tracks the set of PreemptionVictims that assumed preemptor pods require to be evicted.
	condemned sets.Set[fwk.PreemptionVictim]

	// rankCacheValid is true when nodeRanks and maxRank describe the current surviving victims.
	rankCacheValid bool
	// nodeRanks maps every node with surviving victims to the rank of their preemption cost among all nodes,
	// from 1 for the cheapest to maxRank, with equal ranks for equal costs. Nodes without surviving victims
	// are absent, which stands for rank 0.
	nodeRanks map[string]int
	maxRank   int
}

// Clone implements fwk.StateData.
// victimsByNode is read-only after initialization in NewPodGroupPreemptionState,
// so the clone shares the map, copies the mutable condemned set, and computes node ranks again when needed.
func (s *PodGroupPreemptionState) Clone() fwk.StateData {
	if s == nil {
		return nil
	}
	s.lock.RLock()
	defer s.lock.RUnlock()
	return &PodGroupPreemptionState{
		victimsByNode: s.victimsByNode,
		condemned:     s.condemned.Clone(),
	}
}

// WriteToPodGroupCycleState stores PodGroupPreemptionState in PodGroupCycleState.
func (s *PodGroupPreemptionState) WriteToPodGroupCycleState(state fwk.PodGroupCycleState) {
	if state == nil {
		return
	}
	state.Write(PodGroupPreemptionStateKey, s)
}

// GetPodGroupPreemptionState retrieves PodGroupPreemptionState from a pod's CycleState
// by walking up its PodGroupCycleState / PlacementCycleState hierarchy to the root PodGroupCycleState.
// Returns (nil, nil) if not in a PodGroup preemption cycle.
func GetPodGroupPreemptionState(state fwk.CycleState) (*PodGroupPreemptionState, error) {
	if state == nil {
		return nil, nil
	}
	for pgState := state.GetPodGroupCycleState(); pgState != nil; {
		c, err := pgState.Read(PodGroupPreemptionStateKey)
		if err == nil {
			s, ok := c.(*PodGroupPreemptionState)
			if !ok {
				return nil, fmt.Errorf("failed to convert %T to *PodGroupPreemptionState", c)
			}
			return s, nil
		}
		if !errors.Is(err, fwk.ErrNotFound) {
			return nil, fmt.Errorf("error reading %q from podGroupCycleState: %w", PodGroupPreemptionStateKey, err)
		}
		parentPlacement := pgState.GetParentPlacementCycleState()
		if parentPlacement == nil {
			break
		}
		pgState = parentPlacement.GetPodGroupCycleState()
	}
	return nil, nil
}

// NewPodGroupPreemptionState initializes dynamic victim tracking state for a PodGroup preemption cycle.
// The provided potentialVictims slice is expected to be ordered from most to least preferred for preemption
// (as returned by PreemptionManager.GenerateVictims).
func NewPodGroupPreemptionState(potentialVictims []fwk.PreemptionVictim) *PodGroupPreemptionState {
	victimsByNode := make(map[string][]fwk.PreemptionVictim)
	for _, v := range slices.Backward(potentialVictims) {
		for _, pi := range v.Pods() {
			nodeName := pi.GetPod().Spec.NodeName
			nodeVictims := victimsByNode[nodeName]
			// A PodGroup or CompositePodGroup victim can have multiple pods on the same node,
			// and duplicating it in victimsByNode[nodeName] would double-count its PDB violations
			// and victim count in CompareVictimSets.
			if len(nodeVictims) == 0 || nodeVictims[len(nodeVictims)-1] != v {
				victimsByNode[nodeName] = append(nodeVictims, v)
			}
		}
	}
	return &PodGroupPreemptionState{
		victimsByNode: victimsByNode,
		condemned:     sets.New[fwk.PreemptionVictim](),
	}
}

// SurvivingVictimsOnNode returns all potential victims on nodeName that have not yet been condemned,
// sorted from least to most preferred for preemption. The returned slice must not be mutated by callers.
func (s *PodGroupPreemptionState) SurvivingVictimsOnNode(nodeName string) []fwk.PreemptionVictim {
	s.lock.RLock()
	defer s.lock.RUnlock()
	return s.survivingVictimsOnNodeLocked(nodeName)
}

func (s *PodGroupPreemptionState) survivingVictimsOnNodeLocked(nodeName string) []fwk.PreemptionVictim {
	victims := s.victimsByNode[nodeName]
	if len(victims) == 0 || len(s.condemned) == 0 {
		return victims
	}
	// On most nodes no victim is condemned, so avoid allocating a new slice
	// unless at least one victim on this node is in s.condemned.
	for i, v := range victims {
		if s.condemned.Has(v) {
			surviving := make([]fwk.PreemptionVictim, i, len(victims)-1)
			copy(surviving, victims[:i])
			for _, v := range victims[i+1:] {
				if !s.condemned.Has(v) {
					surviving = append(surviving, v)
				}
			}
			return surviving
		}
	}
	return victims
}

// AddCondemned marks the given victims as condemned.
func (s *PodGroupPreemptionState) AddCondemned(victims []fwk.PreemptionVictim) {
	s.lock.Lock()
	defer s.lock.Unlock()
	s.condemned.Insert(victims...)
	if !s.rankCacheValid {
		return
	}
	// Condemning victims only changes the surviving victims of the nodes they run on, so the other nodes
	// keep their order. A node left without surviving victims drops to rank 0, while a node that keeps some
	// can move relative to the other nodes, which requires ranking them again.
	for _, v := range victims {
		for _, pi := range v.Pods() {
			nodeName := pi.GetPod().Spec.NodeName
			if _, ok := s.nodeRanks[nodeName]; !ok {
				continue
			}
			if s.hasSurvivingVictimsLocked(nodeName) {
				s.invalidateRanksLocked()
				return
			}
			delete(s.nodeRanks, nodeName)
		}
	}
}

// RemoveCondemned unmarks the given victims as condemned when reverting condemnation.
func (s *PodGroupPreemptionState) RemoveCondemned(victims []fwk.PreemptionVictim) {
	s.lock.Lock()
	defer s.lock.Unlock()
	s.condemned.Delete(victims...)
	s.invalidateRanksLocked()
}

// WithNodeRanks calls fn with the rank of the preemption cost of every node with surviving victims, from 1 for
// the cheapest to maxRank, with equal ranks for equal costs according to compare. Nodes without surviving victims
// are not in nodeRanks. Ranks are computed with a single sort on first use and kept up to date as victims are
// condemned, so compare must be a strict weak ordering that only depends on the compared victim sets.
// fn runs under a read lock and must neither retain nor modify nodeRanks.
func (s *PodGroupPreemptionState) WithNodeRanks(compare func(set1, set2 []fwk.PreemptionVictim) int, fn func(nodeRanks map[string]int, maxRank int)) {
	for !s.readRanks(fn) {
		s.lock.Lock()
		if !s.rankCacheValid {
			s.rankNodesLocked(compare)
		}
		s.lock.Unlock()
	}
}

// readRanks calls fn with valid node ranks and returns true, or returns false if the ranks have to be computed.
func (s *PodGroupPreemptionState) readRanks(fn func(nodeRanks map[string]int, maxRank int)) bool {
	s.lock.RLock()
	defer s.lock.RUnlock()
	if !s.rankCacheValid {
		return false
	}
	fn(s.nodeRanks, s.maxRank)
	return true
}

func (s *PodGroupPreemptionState) rankNodesLocked(compare func(set1, set2 []fwk.PreemptionVictim) int) {
	type nodeVictims struct {
		nodeName string
		victims  []fwk.PreemptionVictim
	}
	nodes := make([]nodeVictims, 0, len(s.victimsByNode))
	for nodeName := range s.victimsByNode {
		if victims := s.survivingVictimsOnNodeLocked(nodeName); len(victims) > 0 {
			nodes = append(nodes, nodeVictims{nodeName: nodeName, victims: victims})
		}
	}
	// Nodes with equal costs get equal ranks, so the sort doesn't need to be stable.
	slices.SortFunc(nodes, func(a, b nodeVictims) int {
		return compare(a.victims, b.victims)
	})
	s.nodeRanks = make(map[string]int, len(nodes))
	s.maxRank = 0
	for i := range nodes {
		if i == 0 || compare(nodes[i-1].victims, nodes[i].victims) != 0 {
			s.maxRank++
		}
		s.nodeRanks[nodes[i].nodeName] = s.maxRank
	}
	s.rankCacheValid = true
}

func (s *PodGroupPreemptionState) hasSurvivingVictimsLocked(nodeName string) bool {
	for _, v := range s.victimsByNode[nodeName] {
		if !s.condemned.Has(v) {
			return true
		}
	}
	return false
}

func (s *PodGroupPreemptionState) invalidateRanksLocked() {
	s.rankCacheValid = false
	s.nodeRanks = nil
	s.maxRank = 0
}
