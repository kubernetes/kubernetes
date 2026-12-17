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

package generators

import (
	"strings"
	"testing"

	"k8s.io/gengo/v2/types"
)

func TestLintFeatureGateAndDropFieldCombinations(t *testing.T) {
	cases := []struct {
		name      string
		tags      []string
		wantError bool
		wantMsgs  []string
	}{{
		name: "featureGate with inferred unlessInUse forbidden",
		tags: []string{"+k8s:featureGate=GateA", "+k8s:unlessInUse=+k8s:forbidden", "+k8s:optional"},
	}, {
		name: "featureGate with explicit unlessInUse forbidden",
		tags: []string{"+k8s:featureGate=GateA", "+k8s:unlessInUse(GateA)=+k8s:forbidden", "+k8s:optional"},
	}, {
		name: "featureGate with inferred unlessInUse dropField",
		tags: []string{"+k8s:featureGate=GateA", "+k8s:unlessInUse=+k8s:dropField", "+k8s:optional"},
	}, {
		name: "featureGate with explicit unlessInUse dropField",
		tags: []string{"+k8s:featureGate=GateA", "+k8s:unlessInUse(GateA)=+k8s:dropField", "+k8s:optional"},
	}, {
		name: "featureGate with dropField and inferred raw ifDisabled immutable",
		tags: []string{"+k8s:featureGate=GateA", "+k8s:unlessInUse=+k8s:dropField", "+k8s:ifDisabled=+k8s:immutable", "+k8s:optional"},
	}, {
		name: "featureGate with inferred raw ifDisabled immutable is allowed",
		tags: []string{"+k8s:featureGate=GateA", "+k8s:unlessInUse=+k8s:forbidden", "+k8s:ifDisabled=+k8s:immutable", "+k8s:optional"},
	}, {
		name:      "featureGate without an enforcement rule",
		tags:      []string{"+k8s:featureGate=GateA", "+k8s:optional"},
		wantError: true,
		wantMsgs:  []string{"+k8s:featureGate=GateA requires +k8s:unlessInUse=+k8s:forbidden or +k8s:unlessInUse=+k8s:dropField on the same field"},
	}, {
		name:      "featureGate with raw ifDisabled forbidden",
		tags:      []string{"+k8s:featureGate=GateA", "+k8s:ifDisabled(GateA)=+k8s:forbidden", "+k8s:optional"},
		wantError: true,
		wantMsgs:  []string{"use +k8s:unlessInUse=+k8s:forbidden instead"},
	}, {
		name:      "featureGate with inferred raw ifDisabled forbidden",
		tags:      []string{"+k8s:featureGate=GateA", "+k8s:ifDisabled=+k8s:forbidden", "+k8s:optional"},
		wantError: true,
		wantMsgs:  []string{"use +k8s:unlessInUse=+k8s:forbidden instead"},
	}, {
		name:      "featureGate on a required field",
		tags:      []string{"+k8s:featureGate=GateA", "+k8s:required"},
		wantError: true,
		wantMsgs:  []string{"+k8s:featureGate=GateA cannot be combined with +k8s:required: every create would fail while GateA is disabled"},
	}, {
		name:      "forbidden and dropField for the same gate",
		tags:      []string{"+k8s:featureGate=GateA", "+k8s:unlessInUse=+k8s:forbidden", "+k8s:unlessInUse=+k8s:dropField", "+k8s:optional"},
		wantError: true,
		wantMsgs:  []string{"+k8s:unlessInUse=+k8s:forbidden never fires: +k8s:unlessInUse=+k8s:dropField clears the field first"},
	}, {
		name:      "featureGate with immutable when not in use",
		tags:      []string{"+k8s:featureGate=GateA", "+k8s:unlessInUse=+k8s:immutable", "+k8s:optional"},
		wantError: true,
		wantMsgs:  []string{"use +k8s:ifDisabled=+k8s:immutable"},
	}, {
		name:      "explicit dropField without featureGate",
		tags:      []string{"+k8s:unlessInUse(GateA)=+k8s:dropField", "+k8s:optional"},
		wantError: true,
		wantMsgs:  []string{"+k8s:dropField requires +k8s:featureGate=GateA on the same field"},
	}, {
		name:      "inferred dropField without featureGate",
		tags:      []string{"+k8s:unlessInUse=+k8s:dropField", "+k8s:optional"},
		wantError: true,
		wantMsgs:  []string{"+k8s:unlessInUse without a feature gate argument requires +k8s:featureGate on the same field"},
	}, {
		name:      "explicit dropField mismatched gate",
		tags:      []string{"+k8s:featureGate=GateA", "+k8s:unlessInUse(GateB)=+k8s:dropField", "+k8s:optional"},
		wantError: true,
		wantMsgs:  []string{"+k8s:unlessInUse(GateB)=+k8s:dropField does not match +k8s:featureGate=GateA on the same field"},
	}, {
		name:      "two gates with explicit dropField",
		tags:      []string{"+k8s:featureGate=GateB", "+k8s:featureGate=GateA", "+k8s:unlessInUse(GateA)=+k8s:dropField", "+k8s:optional"},
		wantError: true,
		wantMsgs:  []string{"+k8s:dropField cannot be used with multiple +k8s:featureGate tags on the same field (GateA, GateB)"},
	}, {
		name:      "two gates with one enforcement rule",
		tags:      []string{"+k8s:featureGate=GateA", "+k8s:featureGate=GateB", "+k8s:unlessInUse(GateA)=+k8s:forbidden", "+k8s:optional"},
		wantError: true,
		wantMsgs:  []string{"+k8s:featureGate=GateB requires +k8s:unlessInUse(GateB)=+k8s:forbidden on the same field"},
	}, {
		name: "two gates with two forbidden rules",
		tags: []string{"+k8s:featureGate=GateA", "+k8s:featureGate=GateB", "+k8s:unlessInUse(GateA)=+k8s:forbidden", "+k8s:unlessInUse(GateB)=+k8s:forbidden", "+k8s:optional"},
	}, {
		name:      "two gates with inferred ifDisabled",
		tags:      []string{"+k8s:featureGate=GateB", "+k8s:featureGate=GateA", "+k8s:unlessInUse(GateA)=+k8s:forbidden", "+k8s:unlessInUse(GateB)=+k8s:forbidden", "+k8s:ifDisabled=+k8s:immutable", "+k8s:optional"},
		wantError: true,
		wantMsgs:  []string{"+k8s:ifDisabled without a feature gate argument cannot be used with multiple +k8s:featureGate tags on the same field (GateA, GateB)"},
	}, {
		name:      "inferred unlessInUse without featureGate",
		tags:      []string{"+k8s:unlessInUse=+k8s:forbidden", "+k8s:optional"},
		wantError: true,
		wantMsgs:  []string{"+k8s:unlessInUse without a feature gate argument requires +k8s:featureGate on the same field"},
	}, {
		name: "featureGate with alpha unlessInUse forbidden regardless of order",
		tags: []string{"+k8s:alpha=+k8s:unlessInUse=+k8s:forbidden", "+k8s:featureGate=GateA", "+k8s:optional"},
	}, {
		name:      "featureGate with forbidden under two conditions",
		tags:      []string{"+k8s:featureGate=GateA", "+k8s:unlessInUse(GateA)=+k8s:unlessInUse(GateB)=+k8s:forbidden", "+k8s:optional"},
		wantError: true,
		wantMsgs:  []string{"+k8s:featureGate=GateA requires"},
	}, {
		name: "featureGate with required when in use",
		tags: []string{"+k8s:featureGate=GateA", "+k8s:unlessInUse=+k8s:forbidden", "+k8s:ifInUse=+k8s:required", "+k8s:optional"},
	}}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			typ := testStruct("T", []types.Member{
				testField("Foo", testPtr(testType("string")), tc.tags...),
			})
			l := newLinter(testTagPrefix, lintRules(validator, testTagPrefix)...)
			if err := l.lintType(typ); err != nil {
				t.Fatalf("lintType: %v", err)
			}
			errs := l.lintErrors[typ]
			if got := len(errs) > 0; got != tc.wantError {
				t.Fatalf("lint errors = %v, wantError = %v", errs, tc.wantError)
			}
			for _, want := range tc.wantMsgs {
				found := false
				for _, err := range errs {
					if strings.Contains(err.Error(), want) {
						found = true
					}
				}
				if !found {
					t.Errorf("lint errors = %v, want one containing %q", errs, want)
				}
			}
		})
	}
}

func TestLintConsistentUnionMemberGating(t *testing.T) {
	cases := []struct {
		name      string
		members   []types.Member
		wantError bool
		wantMsg   string
	}{{
		name: "all union members gated identically",
		members: []types.Member{
			testField("FieldA", testPtr(testType("string")), "+k8s:ifInUse(GateA)=+k8s:unionMember", "+k8s:optional"),
			testField("FieldB", testPtr(testType("string")), "+k8s:ifInUse(GateA)=+k8s:unionMember", "+k8s:optional"),
		},
	}, {
		name: "one union member gated while sibling ungated",
		members: []types.Member{
			testField("FieldA", testPtr(testType("string")), "+k8s:ifInUse(GateA)=+k8s:unionMember", "+k8s:optional"),
			testField("FieldB", testPtr(testType("string")), "+k8s:unionMember", "+k8s:optional"),
		},
		wantError: true,
		wantMsg:   "inconsistent conditional tags",
	}, {
		name: "one zeroOrOneOf member gated while sibling ungated",
		members: []types.Member{
			testField("FieldA", testPtr(testType("string")), "+k8s:ifInUse(GateA)=+k8s:zeroOrOneOfMember", "+k8s:optional"),
			testField("FieldB", testPtr(testType("string")), "+k8s:zeroOrOneOfMember", "+k8s:optional"),
		},
		wantError: true,
		wantMsg:   "inconsistent conditional tags",
	}, {
		name: "separate named unions can have independent conditions",
		members: []types.Member{
			testField("A1", testPtr(testType("string")), `+k8s:ifInUse(GateA)=+k8s:unionMember(union: "u1")`, "+k8s:optional"),
			testField("A2", testPtr(testType("string")), `+k8s:ifInUse(GateA)=+k8s:unionMember(union: "u1")`, "+k8s:optional"),
			testField("B1", testPtr(testType("string")), `+k8s:unionMember(union: "u2")`, "+k8s:optional"),
			testField("B2", testPtr(testType("string")), `+k8s:unionMember(union: "u2")`, "+k8s:optional"),
		},
	}}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			typ := testStruct("T", tc.members)
			l := newLinter(testTagPrefix, lintRules(validator, testTagPrefix)...)
			if err := l.lintType(typ); err != nil {
				t.Fatalf("lintType: %v", err)
			}
			errs := l.lintErrors[typ]
			if got := len(errs) > 0; got != tc.wantError {
				t.Fatalf("lint errors = %v, wantError = %v", errs, tc.wantError)
			}
			if tc.wantMsg != "" {
				found := false
				for _, err := range errs {
					if strings.Contains(err.Error(), tc.wantMsg) {
						found = true
					}
				}
				if !found {
					t.Errorf("lint errors = %v, want one containing %q", errs, tc.wantMsg)
				}
			}
		})
	}
}

func TestFeatureGateRootsSkipsNonStructs(t *testing.T) {
	item := testStruct("Item", []types.Member{
		testField("Gated", testPtr(testType("string")), "+k8s:featureGate=SliceElemGate", "+k8s:unlessInUse=+k8s:forbidden", "+k8s:optional"),
	})
	pkg := item.Name.Package
	sliceRoot := sliceOf(item)
	sliceRoot.Name = types.Name{Package: pkg, Name: "ItemSlice"}
	mapRoot := mapOf(item)
	mapRoot.Name = types.Name{Package: pkg, Name: "ItemMap"}
	aliasSliceRoot := aliasOf("ItemSliceAlias", sliceRoot)
	aliasSliceRoot.Name = types.Name{Package: pkg, Name: "ItemSliceAlias"}

	inToOut := map[string][]string{pkg: {pkg}}
	td := NewTypeDiscoverer(validator, inToOut, testTagPrefix)
	td.initialized = true
	for _, rt := range []*types.Type{item, sliceRoot, mapRoot, aliasSliceRoot} {
		if err := td.DiscoverType(rt); err != nil {
			t.Fatalf("DiscoverType(%s): %v", rt.Name, err)
		}
	}

	g := NewGenFeatureGateInUse("zz.go", pkg, pkg, []*types.Type{sliceRoot, mapRoot, aliasSliceRoot, item}, td, inToOut, types.Name{Package: pkg, Name: "Scheme"}, true)
	roots := g.featureGateRoots()
	if len(roots) != 1 || roots[0].valueType != item {
		t.Fatalf("featureGateRoots = %v, want only struct root %v", roots, item)
	}
	for _, rt := range roots {
		if !g.Filter(nil, rt.valueType) {
			t.Fatalf("featureGateRoots returned %v which Filter rejects", rt.valueType.Name)
		}
	}
}
