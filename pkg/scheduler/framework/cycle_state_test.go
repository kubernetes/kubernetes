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

package framework

import (
	"errors"
	"fmt"
	"sync"
	"testing"

	"github.com/google/go-cmp/cmp"
	"k8s.io/apimachinery/pkg/util/sets"
	fwk "k8s.io/kube-scheduler/framework"
)

type fakeData struct {
	data string
}

func (f *fakeData) Clone() fwk.StateData {
	copy := &fakeData{
		data: f.data,
	}
	return copy
}

var key fwk.StateKey = "fakedata_key"

// createCycleStateWithFakeData creates *CycleState with fakeData.
// The given data is used in stored fakeData.
func createCycleStateWithFakeData(data string, recordPluginMetrics bool, skipAllPostFilterPlugins bool, skipPlugins ...[]string) *CycleState {
	c := NewCycleState()
	c.Write(key, &fakeData{
		data: data,
	})
	c.SetRecordPluginMetrics(recordPluginMetrics)
	if len(skipPlugins) > 0 {
		c.SetSkipFilterPlugins(sets.New(skipPlugins[0]...))
	}
	if len(skipPlugins) > 1 {
		c.SetSkipScorePlugins(sets.New(skipPlugins[1]...))
	}
	c.SetSkipAllPostFilterPlugins(skipAllPostFilterPlugins)
	return c
}

// isCycleStateEqual returns whether two CycleState, which has fakeData in storage, is equal or not.
// And if they are not equal, returns message which shows why not equal.
func isCycleStateEqual(a, b *CycleState) (bool, string) {
	if a == nil && b == nil {
		return true, ""
	}
	if a == nil || b == nil {
		return false, fmt.Sprintf("one CycleState is nil, but another one is not nil. A: %v, B: %v", a, b)
	}

	if a.recordPluginMetrics != b.recordPluginMetrics {
		return false, fmt.Sprintf("CycleState A and B have a different recordPluginMetrics. A: %v, B: %v", a.recordPluginMetrics, b.recordPluginMetrics)
	}
	if diff := cmp.Diff(a.skipFilterPlugins, b.skipFilterPlugins); diff != "" {
		return false, fmt.Sprintf("CycleState A and B have different SkipFilterPlugin sets. -wanted,+got:\n%s", diff)
	}
	if diff := cmp.Diff(a.skipScorePlugins, b.skipScorePlugins); diff != "" {
		return false, fmt.Sprintf("CycleState A and B have different SkipScorePlugins sets. -wanted,+got:\n%s", diff)
	}
	if diff := cmp.Diff(a.skipAllPostFilterPlugins, b.skipAllPostFilterPlugins); diff != "" {
		return false, fmt.Sprintf("CycleState A and B have different SkipAllPostFilterPlugins sets. -wanted,+got:\n%s", diff)
	}

	var entriesA, entriesB []cycleStateEntry
	if p := a.storage.Load(); p != nil {
		entriesA = *p
	}
	if p := b.storage.Load(); p != nil {
		entriesB = *p
	}

	for _, eA := range entriesA {
		v2, err := b.Read(eA.key)
		if err != nil {
			return false, fmt.Sprintf("CycleState B doesn't have the data which CycleState A has. key: %v, data: %v", eA.key, eA.val)
		}

		typed1, ok1 := eA.val.(*fakeData)
		typed2, ok2 := v2.(*fakeData)
		if !ok1 || !ok2 {
			return false, "CycleState has the data which is not type *fakeData."
		}

		if typed1.data != typed2.data {
			return false, fmt.Sprintf("CycleState B has a different data on key %v. A: %v, B: %v", eA.key, typed1.data, typed2.data)
		}
	}

	if len(entriesA) != len(entriesB) {
		return false, fmt.Sprintf("two Cyclestates have different numbers of data. A: %v, B: %v", len(entriesA), len(entriesB))
	}

	return true, ""
}

func TestCycleStateClone(t *testing.T) {
	tests := []struct {
		name            string
		state           *CycleState
		wantClonedState *CycleState
	}{
		{
			name:            "clone with recordPluginMetrics true",
			state:           createCycleStateWithFakeData("data", true, false),
			wantClonedState: createCycleStateWithFakeData("data", true, false),
		},
		{
			name:            "clone with recordPluginMetrics false",
			state:           createCycleStateWithFakeData("data", false, false),
			wantClonedState: createCycleStateWithFakeData("data", false, false),
		},
		{
			name:            "clone with SkipFilterPlugins",
			state:           createCycleStateWithFakeData("data", true, false, []string{"p1", "p2", "p3"}),
			wantClonedState: createCycleStateWithFakeData("data", true, false, []string{"p1", "p2", "p3"}),
		},
		{
			name:            "clone with SkipScorePlugins",
			state:           createCycleStateWithFakeData("data", false, false, []string{}, []string{"p1", "p2", "p3"}),
			wantClonedState: createCycleStateWithFakeData("data", false, false, []string{}, []string{"p1", "p2", "p3"}),
		},
		{
			name:            "clone with SkipScorePlugins and SkipFilterPlugins",
			state:           createCycleStateWithFakeData("data", true, false, []string{"p0"}, []string{"p1", "p2", "p3"}),
			wantClonedState: createCycleStateWithFakeData("data", true, false, []string{"p0"}, []string{"p1", "p2", "p3"}),
		},
		{
			name:            "clone with SkipAllPostFilterPlugins",
			state:           createCycleStateWithFakeData("data", true, true, []string{"p0"}, []string{"p1", "p2", "p3"}),
			wantClonedState: createCycleStateWithFakeData("data", true, true, []string{"p0"}, []string{"p1", "p2", "p3"}),
		},
		{
			name:            "clone with nil CycleState",
			state:           nil,
			wantClonedState: nil,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			state := tt.state
			copy := state.Clone()
			var stateCopy *CycleState
			if copy != nil {
				stateCopy = copy.(*CycleState)
			}

			if isEqual, msg := isCycleStateEqual(stateCopy, tt.wantClonedState); !isEqual {
				t.Errorf("unexpected cloned state: %v", msg)
			}

			if state == nil || stateCopy == nil {
				// not need to run the rest check in this case.
				return
			}

			stateCopy.Write(key, &fakeData{data: "modified"})
			if isEqual, _ := isCycleStateEqual(state, stateCopy); isEqual {
				t.Errorf("the change for a cloned state should not affect the original state.")
			}
		})
	}
}

func TestPlacementCycleState(t *testing.T) {
	t.Run("nil by default", func(t *testing.T) {
		state := NewCycleState()
		if state.GetPlacementCycleState() != nil {
			t.Errorf("expected nil PlacementCycleState on fresh CycleState")
		}
	})

	t.Run("set and get", func(t *testing.T) {
		state := NewCycleState()
		podGroupState := NewCycleState()
		placementState := NewCycleState()
		placementState.SetPodGroupCycleState(podGroupState)
		placementState.Write("testkey", &fakeData{data: "placementdata"})

		state.SetPlacementCycleState(placementState)

		got := state.GetPlacementCycleState()
		if got == nil {
			t.Fatal("expected non-nil PlacementCycleState after Set")
		}

		data, err := got.Read("testkey")
		if err != nil {
			t.Fatalf("unexpected error reading from PlacementCycleState: %v", err)
		}
		if data.(*fakeData).data != "placementdata" {
			t.Errorf("expected 'placementdata', got %q", data.(*fakeData).data)
		}
		if got.GetPodGroupCycleState() != podGroupState {
			t.Errorf("expected PlacementCycleState to expose its PodGroupCycleState")
		}
	})

	t.Run("set to nil clears", func(t *testing.T) {
		state := NewCycleState()
		state.SetPlacementCycleState(NewCycleState())
		state.SetPlacementCycleState(nil)

		if state.GetPlacementCycleState() != nil {
			t.Errorf("expected nil PlacementCycleState after setting to nil")
		}
	})

	t.Run("clone preserves reference", func(t *testing.T) {
		state := NewCycleState()
		state.Write(key, &fakeData{data: "pod-data"})

		placementState := NewCycleState()
		placementState.Write("pkey", &fakeData{data: "placement-data"})
		state.SetPlacementCycleState(placementState)

		cloned := state.Clone().(*CycleState)

		// The cloned state should reference the same PlacementCycleState.
		if cloned.GetPlacementCycleState() == nil {
			t.Fatal("cloned state should have non-nil PlacementCycleState")
		}

		data, err := cloned.GetPlacementCycleState().Read("pkey")
		if err != nil {
			t.Fatalf("unexpected error reading from cloned PlacementCycleState: %v", err)
		}
		if data.(*fakeData).data != "placement-data" {
			t.Errorf("expected 'placement-data', got %q", data.(*fakeData).data)
		}

		// Writes to the PlacementCycleState via the clone should be visible from the original,
		// since it's a shared reference (same as podGroupCycleState behavior).
		cloned.GetPlacementCycleState().Write("newkey", &fakeData{data: "new"})
		newData, err := state.GetPlacementCycleState().Read("newkey")
		if err != nil {
			t.Fatalf("write via clone's PlacementCycleState should be visible from original: %v", err)
		}
		if newData.(*fakeData).data != "new" {
			t.Errorf("expected 'new', got %q", newData.(*fakeData).data)
		}
	})

	t.Run("clone with nil placement state", func(t *testing.T) {
		state := NewCycleState()
		state.Write(key, &fakeData{data: "data"})
		// Do not set PlacementCycleState — leave nil.

		cloned := state.Clone().(*CycleState)
		if cloned.GetPlacementCycleState() != nil {
			t.Errorf("cloned state should have nil PlacementCycleState when original has nil")
		}
	})
}

func TestPlacementState(t *testing.T) {
	var nilState *CycleState
	if got := nilState.PlacementState(&fwk.Placement{Name: "p1"}); got != nil {
		t.Errorf("expected nil PlacementState on nil CycleState, got %v", got)
	}

	c := NewCycleState()
	if got := c.PlacementState(nil); got != nil {
		t.Errorf("expected nil for nil placement pointer, got %v", got)
	}

	// Two distinct Placement pointers with the exact same Name have independent states.
	p1 := &fwk.Placement{Name: "same"}
	p2 := &fwk.Placement{Name: "same"}

	s1 := c.PlacementState(p1)
	if s1 == nil {
		t.Fatal("expected non-nil PlacementCycleState for p1")
	}
	s1.Write(key, &fakeData{data: "v1"})

	if got := c.PlacementState(p1); got != s1 {
		t.Errorf("expected PlacementState(p1) to return the same instance, got %v", got)
	}

	s2 := c.PlacementState(p2)
	if s2 == nil || s2 == s1 {
		t.Fatalf("expected distinct PlacementCycleState for p2, got %v", s2)
	}
	if _, err := s2.Read(key); !errors.Is(err, fwk.ErrNotFound) {
		t.Errorf("expected p2 state to be isolated from p1, got err=%v", err)
	}
	s2.Write(key, &fakeData{data: "v2"})

	c.DeletePlacementStates(p1)
	if _, err := c.PlacementState(p1).Read(key); !errors.Is(err, fwk.ErrNotFound) {
		t.Errorf("expected p1 state to be empty after DeletePlacementStates, got err=%v", err)
	}
	got2, err := c.PlacementState(p2).Read(key)
	if err != nil || got2.(*fakeData).data != "v2" {
		t.Errorf("expected p2 state to remain intact after deleting p1, got %v, err=%v", got2, err)
	}
}

func TestMergePlacementStatesInto(t *testing.T) {
	tests := map[string]struct {
		sources   []map[fwk.StateKey]string
		wantData  map[fwk.StateKey]string
		wantError bool
	}{
		"disjoint keys are combined": {
			sources:  []map[fwk.StateKey]string{{"a": "va"}, {"b": "vb", "c": "vc"}},
			wantData: map[fwk.StateKey]string{"a": "va", "b": "vb", "c": "vc"},
		},
		"conflicting keys return an error without registering the destination": {
			sources:   []map[fwk.StateKey]string{{"a": "va"}, {"a": "vb"}},
			wantError: true,
		},
		"single source is cloned": {
			sources:  []map[fwk.StateKey]string{{"a": "va", "b": "vb"}},
			wantData: map[fwk.StateKey]string{"a": "va", "b": "vb"},
		},
		"missing and empty sources are skipped": {
			sources:  []map[fwk.StateKey]string{nil, {"a": "va"}, {}, {"b": "vb"}},
			wantData: map[fwk.StateKey]string{"a": "va", "b": "vb"},
		},
		"sources without state leave destination unregistered": {
			sources: []map[fwk.StateKey]string{nil, {}},
		},
		"no sources leave destination unregistered": {},
	}

	for name, tt := range tests {
		t.Run(name, func(t *testing.T) {
			c := NewCycleState()
			dst := &fwk.Placement{Name: "dst"}
			sources := make([]*fwk.Placement, 0, len(tt.sources)+1)
			var originals []*fakeData
			for i, data := range tt.sources {
				source := &fwk.Placement{Name: fmt.Sprintf("source-%d", i)}
				sources = append(sources, source)
				if data == nil {
					continue
				}
				state := c.PlacementState(source)
				for key, value := range data {
					original := &fakeData{data: value}
					originals = append(originals, original)
					state.Write(key, original)
				}
			}
			if len(sources) > 0 {
				sources = append(sources, nil)
			}

			err := c.MergePlacementStatesInto(dst, sources...)
			if (err != nil) != tt.wantError {
				t.Fatalf("MergePlacementStatesInto() error = %v, want error: %v", err, tt.wantError)
			}
			for _, original := range originals {
				original.data = "mutated"
			}

			merged := c.placementStates[dst]
			if len(tt.wantData) == 0 {
				if merged != nil {
					t.Errorf("expected destination to remain unregistered, got %v", merged)
				}
				return
			}
			if merged == nil {
				t.Fatal("expected destination state to be registered")
			}
			gotData := make(map[fwk.StateKey]string)
			if p := merged.storage.Load(); p != nil {
				for _, entry := range *p {
					gotData[entry.key] = entry.val.(*fakeData).data
				}
			}
			if diff := cmp.Diff(tt.wantData, gotData); diff != "" {
				t.Errorf("unexpected merged state (-want,+got):\n%s", diff)
			}
		})
	}
}

func TestCopyPlacementDataInto(t *testing.T) {
	c := NewCycleState()
	p := &fwk.Placement{Name: "p1"}
	original := &fakeData{data: "v"}
	c.PlacementState(p).Write(key, original)

	dst := NewCycleState()
	c.CopyPlacementDataInto(p, dst)

	original.data = "mutated"
	got, err := dst.Read(key)
	if err != nil {
		t.Fatalf("dst missing copied key: %v", err)
	}
	if got.(*fakeData).data != "v" {
		t.Errorf("copied data shares mutable state with source: got %q", got.(*fakeData).data)
	}

	// No-op checks for nil or unregistered inputs.
	c.CopyPlacementDataInto(nil, dst)
	c.CopyPlacementDataInto(&fwk.Placement{Name: "unregistered"}, dst)
	c.CopyPlacementDataInto(p, nil)
}

func TestCloneCopiesPlacementStates(t *testing.T) {
	c := NewCycleState()
	p := &fwk.Placement{Name: "p1"}
	original := &fakeData{data: "v"}
	c.PlacementState(p).Write(key, original)

	cloned := c.Clone().(*CycleState)
	original.data = "mutated"

	dst := NewCycleState()
	cloned.CopyPlacementDataInto(p, dst)
	data, err := dst.Read(key)
	if err != nil {
		t.Fatalf("cloned placement state missing key: %v", err)
	}
	if data.(*fakeData).data != "v" {
		t.Errorf("cloned placement state shares mutable data with source: got %q", data.(*fakeData).data)
	}
}

func TestCycleStateSkipMasks(t *testing.T) {
	ownerA := new(int)
	ownerB := new(int)
	c := NewCycleState()
	if _, ok := c.GetSkipFilterMask(ownerA); ok {
		t.Fatalf("expected filter mask unset initially")
	}
	if _, ok := c.GetSkipScoreMask(ownerA); ok {
		t.Fatalf("expected score mask unset initially")
	}

	c.SetSkipFilterPlugins(sets.New("f1"))
	c.SetSkipFilterMask(ownerA, 0b101)
	c.SetSkipScorePlugins(sets.New("s2"))
	c.SetSkipScoreMask(ownerA, 0b10)

	if mask, ok := c.GetSkipFilterMask(ownerA); !ok || mask != 0b101 {
		t.Fatalf("GetSkipFilterMask(ownerA) = (%b, %v), want (101, true)", mask, ok)
	}
	if mask, ok := c.GetSkipScoreMask(ownerA); !ok || mask != 0b10 {
		t.Fatalf("GetSkipScoreMask(ownerA) = (%b, %v), want (10, true)", mask, ok)
	}
	if _, ok := c.GetSkipFilterMask(ownerB); ok {
		t.Fatalf("expected GetSkipFilterMask(ownerB) = false for different framework profile")
	}
	if _, ok := c.GetSkipScoreMask(ownerB); ok {
		t.Fatalf("expected GetSkipScoreMask(ownerB) = false for different framework profile")
	}
	if _, ok := c.GetSkipFilterMask(nil); ok {
		t.Fatalf("expected GetSkipFilterMask(nil) = false")
	}

	cloned := c.Clone().(*CycleState)
	if mask, ok := cloned.GetSkipFilterMask(ownerA); !ok || mask != 0b101 {
		t.Fatalf("cloned GetSkipFilterMask(ownerA) = (%b, %v), want (101, true)", mask, ok)
	}
	if mask, ok := cloned.GetSkipScoreMask(ownerA); !ok || mask != 0b10 {
		t.Fatalf("cloned GetSkipScoreMask(ownerA) = (%b, %v), want (10, true)", mask, ok)
	}
	if _, ok := cloned.GetSkipFilterMask(ownerB); ok {
		t.Fatalf("cloned GetSkipFilterMask(ownerB) = true, want false")
	}

	c.SetSkipFilterPlugins(sets.New("f2"))
	if _, ok := c.GetSkipFilterMask(ownerA); ok {
		t.Fatalf("expected SetSkipFilterPlugins to invalidate cached filter mask")
	}
	c.SetSkipScorePlugins(sets.New("s3"))
	if _, ok := c.GetSkipScoreMask(ownerA); ok {
		t.Fatalf("expected SetSkipScorePlugins to invalidate cached score mask")
	}

	c.Write("k1", &fakeData{data: "v1"})
	if allocs := testing.AllocsPerRun(100, func() {
		_, _ = c.Read("k1")
	}); allocs != 0 {
		t.Fatalf("expected 0 allocs on CycleState.Read, got %v", allocs)
	}
}

func TestCycleStateConcurrentReadWriteDelete(t *testing.T) {
	c := NewCycleState()
	var wg sync.WaitGroup
	for g := range 8 {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			k := fwk.StateKey(fmt.Sprintf("k-%d", id))
			for i := range 100 {
				c.Write(k, &fakeData{data: fmt.Sprintf("v-%d-%d", id, i)})
				if v, err := c.Read(k); err == nil && v == nil {
					t.Errorf("read nil value for key %s", k)
				}
				if i%3 == 0 {
					c.Delete(k)
				}
			}
		}(g)
	}
	wg.Wait()
}

func BenchmarkCycleStateReadWrite(b *testing.B) {
	keys := []fwk.StateKey{"PreFilterNodeResourcesFit", "PreFilterPodTopologySpread", "PreFilterInterPodAffinity", "PreFilterVolumeBinding", "PreFilterNodeAffinity", "PreFilterNodePorts"}
	val := &fakeData{data: "state"}
	b.Run("WriteThenRead", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			c := NewCycleState()
			for _, k := range keys {
				c.Write(k, val)
			}
			for range 64 {
				for _, k := range keys {
					if _, err := c.Read(k); err != nil {
						b.Fatal(err)
					}
				}
			}
		}
	})
}
