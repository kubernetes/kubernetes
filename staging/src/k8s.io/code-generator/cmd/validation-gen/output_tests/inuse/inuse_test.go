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

package inuse

import (
	"slices"
	"testing"

	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/code-generator/cmd/validation-gen/output_tests/tags/featuregate"
)

var allRootGates = []string{
	"BoolGate",
	"InnerGate",
	"IntGate",
	"MapGate",
	"MultiLeafGate",
	"MyGate",
	"OuterGate",
	"PointerGate",
	"SharedGate",
	"StatusGate",
	"StringGate",
	"TreeGate",
}

func assertGates(t *testing.T, old *Root, wantInUse ...string) {
	t.Helper()
	gates := localSchemeBuilder.FeatureGates(&Root{})
	if !slices.Equal(gates, allRootGates) {
		t.Fatalf("FeatureGates = %v, want %v", gates, allRootGates)
	}
	var oldArg any
	if old != nil {
		oldArg = old
	}
	inUse := localSchemeBuilder.FeatureGatesInUse(oldArg)
	gotInUse := sets.New(inUse...)
	wantSet := sets.New(wantInUse...)
	if !gotInUse.Equal(wantSet) {
		t.Fatalf("inUse = %v, want %v", inUse, wantInUse)
	}
	if len(inUse) != gotInUse.Len() {
		t.Fatalf("inUse contains duplicates: %v", inUse)
	}
}

func TestFeatureGatesInUse(t *testing.T) {
	t.Run("nil oldObject yields no gates in use", func(t *testing.T) {
		assertGates(t, nil)
	})

	t.Run("empty oldObject yields no gates in use", func(t *testing.T) {
		assertGates(t, &Root{})
	})

	t.Run("scalar and pointer leaves", func(t *testing.T) {
		assertGates(t, &Root{
			Spec: RootSpec{
				Priority: new(false), // non-nil pointer to false is still in use
				Enabled:  true,
				Count:    1,
				Mode:     "fast",
			},
		}, "PointerGate", "BoolGate", "IntGate", "StringGate")
	})

	t.Run("nested gated struct pointer detects both outer and inner gates", func(t *testing.T) {
		assertGates(t, &Root{
			Spec: RootSpec{
				Nested: &Nested{},
			},
		}, "OuterGate")

		assertGates(t, &Root{
			Spec: RootSpec{
				Nested: &Nested{Detail: new("v")},
			},
		}, "OuterGate", "InnerGate")
	})

	t.Run("slices, pointer slices, and deduplication", func(t *testing.T) {
		assertGates(t, &Root{
			Spec: RootSpec{
				Requests: []Request{
					{Tags: []string{"a"}},
					{Sub: &Exactly{Items: []string{"b"}}},
				},
				PtrRequests: []*Request{
					nil,
					{Tags: []string{"c"}},
				},
			},
		}, "MultiLeafGate")
	})

	t.Run("maps and pointer maps", func(t *testing.T) {
		assertGates(t, &Root{
			Spec: RootSpec{
				RequestMap: map[string]MapItem{
					"a": {Config: new("x")},
				},
			},
		}, "MapGate")

		assertGates(t, &Root{
			Spec: RootSpec{
				RequestPtrMap: map[string]*MapItem{
					"nil": nil,
					"b":   {Config: new("y")},
				},
			},
		}, "MapGate")
	})

	t.Run("struct alias", func(t *testing.T) {
		assertGates(t, &Root{
			Spec: RootSpec{
				AliasField: ExactlyAlias{Items: []string{"z"}},
			},
		}, "MultiLeafGate")
	})

	t.Run("opaque fields are skipped", func(t *testing.T) {
		assertGates(t, &Root{
			Spec: RootSpec{
				Opaque:     &Nested{Detail: new("ignored")},
				OpaqueList: []Nested{{Detail: new("ignored")}},
			},
		})
	})

	t.Run("recursive tree type", func(t *testing.T) {
		assertGates(t, &Root{
			Spec: RootSpec{
				Tree: &TreeNode{
					Children: []*TreeNode{
						nil,
						{Label: new("leaf")},
					},
				},
			},
		}, "TreeGate")
	})

	t.Run("status and cross-subresource shared gate", func(t *testing.T) {
		assertGates(t, &Root{
			Status: RootStatus{
				Allocation: &Allocation{Device: "gpu"},
			},
		}, "StatusGate")

		assertGates(t, &Root{
			Spec: RootSpec{
				SharedEnabled: new(true),
			},
		}, "SharedGate")

		gates := localSchemeBuilder.FeatureGates(&Root{})
		if !slices.IsSorted(gates) {
			t.Fatalf("expected sorted FeatureGates, got %v", gates)
		}
	})

	t.Run("cross-package gated struct", func(t *testing.T) {
		assertGates(t, &Root{
			Spec: RootSpec{
				ForeignStruct: &featuregate.Struct{
					StringPtrField: new("val"),
				},
			},
		}, "MyGate")
	})

	t.Run("status subresource scopes status in-use", func(t *testing.T) {
		rootStatusOnly := &Root{Status: RootStatus{Allocation: &Allocation{Device: "gpu"}}}
		if got := localSchemeBuilder.FeatureGatesInUse(rootStatusOnly); !slices.Equal(got, []string{"StatusGate"}) {
			t.Fatalf("Root without /status: FeatureGatesInUse = %v, want [StatusGate]", got)
		}
		if gates := localSchemeBuilder.FeatureGates(&RootWithStatusSubresource{}); !slices.Equal(gates, allRootGates) {
			t.Fatalf("FeatureGates = %v, want %v", gates, allRootGates)
		}

		statusOnly := &RootWithStatusSubresource{
			Status: RootStatus{Allocation: &Allocation{Device: "gpu"}, SharedState: new("s")},
		}
		if got := localSchemeBuilder.FeatureGatesInUse(statusOnly); len(got) != 0 {
			t.Fatalf("FeatureGatesInUse(statusOnly) = %v, want empty", got)
		}
		if got := localSchemeBuilder.FeatureGatesInUse(statusOnly, "scale"); len(got) != 0 {
			t.Fatalf("FeatureGatesInUse(statusOnly, scale) = %v, want empty", got)
		}
		if got := localSchemeBuilder.FeatureGatesInUse(statusOnly, "status", "extra"); len(got) != 0 {
			t.Fatalf("FeatureGatesInUse(statusOnly, status, extra) = %v, want empty", got)
		}
		if got := sets.New(localSchemeBuilder.FeatureGatesInUse(statusOnly, "status")...); !got.Equal(sets.New("StatusGate", "SharedGate")) {
			t.Fatalf("FeatureGatesInUse(statusOnly, status) = %v, want [StatusGate SharedGate]", sets.List(got))
		}

		specOnly := &RootWithStatusSubresource{
			Spec: RootSpec{SharedEnabled: new(true)},
		}
		if got := localSchemeBuilder.FeatureGatesInUse(specOnly); !slices.Equal(got, []string{"SharedGate"}) {
			t.Fatalf("FeatureGatesInUse(specOnly) = %v, want [SharedGate]", got)
		}
		if got := localSchemeBuilder.FeatureGatesInUse(specOnly, "status"); !slices.Equal(got, []string{"SharedGate"}) {
			t.Fatalf("FeatureGatesInUse(specOnly, status) = %v, want [SharedGate]", got)
		}

		both := &RootWithStatusSubresource{
			Spec:   RootSpec{SharedEnabled: new(true)},
			Status: RootStatus{SharedState: new("s")},
		}
		if got := localSchemeBuilder.FeatureGatesInUse(both, "status"); !slices.Equal(got, []string{"SharedGate"}) {
			t.Fatalf("FeatureGatesInUse(both, status) = %v, want deduplicated [SharedGate]", got)
		}
	})
}
