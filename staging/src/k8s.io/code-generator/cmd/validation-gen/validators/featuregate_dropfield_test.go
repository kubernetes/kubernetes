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

package validators

import (
	"strings"
	"testing"

	"k8s.io/gengo/v2/codetags"
	"k8s.io/gengo/v2/types"
)

func mustParseTag(t *testing.T, s string) codetags.Tag {
	t.Helper()
	tag, err := codetags.Parse(s)
	if err != nil {
		t.Fatalf("parse %q: %v", s, err)
	}
	return tag
}

func TestFeatureGateAndDropFieldRejectWrappers(t *testing.T) {
	strPtr := &types.Type{Name: types.Name{Name: "*string"}, Kind: types.Pointer, Elem: types.String}
	iface := &types.Type{Name: types.Name{Package: "p", Name: "I"}, Kind: types.Interface}
	strct := &types.Type{
		Name:    types.Name{Package: "p", Name: "S"},
		Kind:    types.Struct,
		Members: []types.Member{{Name: "Sub", Type: strPtr, Tags: `json:"sub"`}},
	}
	strctPtr := &types.Type{Name: types.Name{Name: "*S"}, Kind: types.Pointer, Elem: strct}
	array := &types.Type{Name: types.Name{Name: "[2]string"}, Kind: types.Array, Elem: types.String, Len: 2}

	fieldCtx := func(typ *types.Type) Context {
		return Context{Scope: ScopeField, Type: typ, Member: &types.Member{Name: "Field", Type: typ}}
	}

	cases := []struct {
		name    string
		ctx     Context
		tags    []string
		wantErr string
	}{{
		name:    "featureGate under ifDisabled",
		ctx:     fieldCtx(strPtr),
		tags:    []string{"k8s:ifDisabled(GateA)=+k8s:featureGate=GateB", "k8s:optional"},
		wantErr: "+k8s:featureGate cannot be nested under +k8s:ifDisabled",
	}, {
		name:    "featureGate under unlessInUse",
		ctx:     fieldCtx(strPtr),
		tags:    []string{"k8s:unlessInUse=+k8s:featureGate=GateA", "k8s:optional"},
		wantErr: "+k8s:featureGate cannot be nested under +k8s:unlessInUse",
	}, {
		name:    "featureGate under ifInUse",
		ctx:     fieldCtx(strPtr),
		tags:    []string{"k8s:ifInUse(GateA)=+k8s:featureGate=GateB", "k8s:optional"},
		wantErr: "+k8s:featureGate cannot be nested under +k8s:ifInUse",
	}, {
		name:    "featureGate under alpha",
		ctx:     fieldCtx(strPtr),
		tags:    []string{"k8s:alpha=+k8s:featureGate=GateA", "k8s:optional"},
		wantErr: "+k8s:featureGate cannot be nested under +k8s:alpha",
	}, {
		name:    "featureGate under subfield",
		ctx:     fieldCtx(strctPtr),
		tags:    []string{"k8s:subfield(sub)=+k8s:featureGate=GateA", "k8s:optional"},
		wantErr: "+k8s:featureGate cannot be nested under +k8s:subfield",
	}, {
		name:    "featureGate under ifMode",
		ctx:     fieldCtx(strPtr),
		tags:    []string{"k8s:ifMode(x)=+k8s:featureGate=GateA", "k8s:optional"},
		wantErr: "+k8s:featureGate cannot be nested under +k8s:ifMode",
	}, {
		name:    "featureGate under alpha and ifDisabled",
		ctx:     fieldCtx(strPtr),
		tags:    []string{"k8s:alpha=+k8s:ifDisabled(GateA)=+k8s:featureGate=GateB", "k8s:optional"},
		wantErr: "+k8s:featureGate cannot be nested under +k8s:ifDisabled",
	}, {
		name:    "featureGate on an interface field",
		ctx:     fieldCtx(iface),
		tags:    []string{"k8s:featureGate=GateA", "k8s:optional"},
		wantErr: "+k8s:featureGate is not supported on fields of kind Interface",
	}, {
		name:    "featureGate on an array field",
		ctx:     fieldCtx(array),
		tags:    []string{"k8s:featureGate=GateA", "k8s:optional"},
		wantErr: "+k8s:featureGate is not supported on fields of kind Array",
	}, {
		name:    "featureGate on a non-pointer struct field",
		ctx:     fieldCtx(strct),
		tags:    []string{"k8s:featureGate=GateA", "k8s:optional"},
		wantErr: "non-pointer structs cannot use the \"k8s:featureGate\" tag",
	}, {
		name: "unlessInUse infers single featureGate for forbidden",
		ctx:  fieldCtx(strPtr),
		tags: []string{"k8s:featureGate=GateA", "k8s:unlessInUse=+k8s:forbidden", "k8s:optional"},
	}, {
		name: "ifInUse with explicit gate without featureGate",
		ctx:  fieldCtx(strPtr),
		tags: []string{"k8s:ifInUse(GateA)=+k8s:optional"},
	}, {
		name:    "unlessInUse without gate inside subfield",
		ctx:     fieldCtx(strctPtr),
		tags:    []string{"k8s:featureGate=GateA", "k8s:subfield(sub)=+k8s:unlessInUse=+k8s:forbidden", "k8s:optional"},
		wantErr: "missing required feature gate name positional argument",
	}, {
		name:    "unlessInUse with empty gate name",
		ctx:     fieldCtx(strPtr),
		tags:    []string{`k8s:unlessInUse("")=+k8s:forbidden`, "k8s:optional"},
		wantErr: "cannot be empty",
	}, {
		name: "ifDisabled infers single featureGate",
		ctx:  fieldCtx(strPtr),
		tags: []string{"k8s:featureGate=GateA", "k8s:ifDisabled=+k8s:immutable", "k8s:optional"},
	}, {
		name: "ifEnabled infers single featureGate under alpha",
		ctx:  fieldCtx(strPtr),
		tags: []string{"k8s:alpha=+k8s:ifEnabled=+k8s:optional", "k8s:featureGate=GateA"},
	}, {
		name:    "ifDisabled without gate or featureGate keeps generic error",
		ctx:     fieldCtx(strPtr),
		tags:    []string{"k8s:ifDisabled=+k8s:immutable", "k8s:optional"},
		wantErr: "missing required option name positional argument",
	}, {
		name:    "ifDisabled without gate on multi-gate field",
		ctx:     fieldCtx(strPtr),
		tags:    []string{"k8s:featureGate=GateB", "k8s:featureGate=GateA", "k8s:ifDisabled=+k8s:immutable", "k8s:optional"},
		wantErr: "+k8s:ifDisabled without a feature gate argument cannot be used with multiple +k8s:featureGate tags on the same field (GateA, GateB)",
	}, {
		name:    "ifDisabled without gate on type scope",
		ctx:     Context{Scope: ScopeType, Type: strct},
		tags:    []string{"k8s:ifDisabled=+k8s:optional"},
		wantErr: "missing required option name positional argument",
	}, {
		name:    "dropField under ifInUse",
		ctx:     fieldCtx(strPtr),
		tags:    []string{"k8s:featureGate=GateA", "k8s:ifInUse=+k8s:dropField", "k8s:optional"},
		wantErr: "+k8s:dropField can only be nested directly under +k8s:unlessInUse, not under +k8s:ifInUse",
	}, {
		name:    "dropField under ifDisabled",
		ctx:     fieldCtx(strPtr),
		tags:    []string{"k8s:featureGate=GateA", "k8s:ifDisabled(GateA)=+k8s:dropField", "k8s:optional"},
		wantErr: "+k8s:dropField can only be nested directly under +k8s:unlessInUse, not under +k8s:ifDisabled",
	}, {
		name:    "dropField under ifEnabled",
		ctx:     fieldCtx(strPtr),
		tags:    []string{"k8s:featureGate=GateA", "k8s:ifEnabled(GateA)=+k8s:dropField", "k8s:optional"},
		wantErr: "+k8s:dropField can only be nested directly under +k8s:unlessInUse, not under +k8s:ifEnabled",
	}, {
		name:    "dropField under alpha and unlessInUse",
		ctx:     fieldCtx(strPtr),
		tags:    []string{"k8s:featureGate=GateA", "k8s:alpha=+k8s:unlessInUse=+k8s:dropField", "k8s:optional"},
		wantErr: "+k8s:dropField can only be nested directly under a single top-level +k8s:unlessInUse, not under +k8s:alpha",
	}, {
		name:    "dropField under nested unlessInUse",
		ctx:     fieldCtx(strPtr),
		tags:    []string{"k8s:featureGate=GateA", "k8s:unlessInUse(GateA)=+k8s:unlessInUse(GateB)=+k8s:dropField", "k8s:optional"},
		wantErr: "+k8s:dropField can only be nested directly under a single top-level +k8s:unlessInUse",
	}, {
		name:    "dropField under subfield",
		ctx:     fieldCtx(strctPtr),
		tags:    []string{"k8s:subfield(sub)=+k8s:unlessInUse(GateA)=+k8s:dropField", "k8s:optional"},
		wantErr: "+k8s:dropField can only be nested directly under a single top-level +k8s:unlessInUse, not under +k8s:subfield",
	}, {
		name:    "bare dropField",
		ctx:     fieldCtx(strPtr),
		tags:    []string{"k8s:featureGate=GateA", "k8s:dropField", "k8s:optional"},
		wantErr: "+k8s:dropField must be nested directly under +k8s:unlessInUse",
	}, {
		name:    "dropField with argument",
		ctx:     fieldCtx(strPtr),
		tags:    []string{"k8s:featureGate=GateA", "k8s:unlessInUse=+k8s:dropField(GateA)", "k8s:optional"},
		wantErr: "unrecognized",
	}, {
		name:    "explicit unlessInUse dropField without featureGate",
		ctx:     fieldCtx(strPtr),
		tags:    []string{"k8s:unlessInUse(GateA)=+k8s:dropField", "k8s:optional"},
		wantErr: "+k8s:dropField requires +k8s:featureGate=GateA on the same field",
	}, {
		name:    "inferred unlessInUse dropField without featureGate",
		ctx:     fieldCtx(strPtr),
		tags:    []string{"k8s:unlessInUse=+k8s:dropField", "k8s:optional"},
		wantErr: "+k8s:unlessInUse without a feature gate argument requires +k8s:featureGate on the same field",
	}, {
		name:    "explicit unlessInUse dropField mismatched gate",
		ctx:     fieldCtx(strPtr),
		tags:    []string{"k8s:featureGate=GateA", "k8s:unlessInUse(GateB)=+k8s:dropField", "k8s:optional"},
		wantErr: "+k8s:unlessInUse(GateB)=+k8s:dropField does not match +k8s:featureGate=GateA on the same field",
	}, {
		name:    "explicit unlessInUse dropField with multiple featureGates",
		ctx:     fieldCtx(strPtr),
		tags:    []string{"k8s:featureGate=GateB", "k8s:featureGate=GateA", "k8s:unlessInUse(GateA)=+k8s:dropField", "k8s:optional"},
		wantErr: "+k8s:dropField cannot be used with multiple +k8s:featureGate tags on the same field (GateA, GateB)",
	}, {
		name: "featureGate with inferred unlessInUse dropField",
		ctx:  fieldCtx(strPtr),
		tags: []string{"k8s:featureGate=GateA", "k8s:unlessInUse=+k8s:dropField", "k8s:optional"},
	}, {
		name: "featureGate with explicit unlessInUse dropField",
		ctx:  fieldCtx(strPtr),
		tags: []string{"k8s:featureGate=GateA", "k8s:unlessInUse(GateA)=+k8s:dropField", "k8s:optional"},
	}, {
		name: "duplicate identical featureGate with unlessInUse dropField",
		ctx:  fieldCtx(strPtr),
		tags: []string{"k8s:featureGate=GateA", "k8s:featureGate=GateA", "k8s:unlessInUse=+k8s:dropField", "k8s:optional"},
	}}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var tags []codetags.Tag
			for _, s := range tc.tags {
				tags = append(tags, mustParseTag(t, s))
			}
			vals, err := globalRegistry.ExtractValidations(tc.ctx, tags...)
			if tc.wantErr == "" {
				if err != nil {
					t.Fatalf("ExtractValidations rejected %v: %v", tc.tags, err)
				}
				return
			}
			if err == nil {
				t.Fatalf("ExtractValidations accepted %v: gates=%v dropGate=%q", tc.tags, vals.FeatureGates, vals.DropFieldGate)
			}
			if !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("ExtractValidations error = %q, want it to contain %q", err, tc.wantErr)
			}
		})
	}
}

func TestDropFieldInfersFeatureGate(t *testing.T) {
	strPtr := &types.Type{Name: types.Name{Name: "*string"}, Kind: types.Pointer, Elem: types.String}
	ctx := Context{Scope: ScopeField, Type: strPtr, Member: &types.Member{Name: "Field", Type: strPtr}}

	vals, err := globalRegistry.ExtractValidations(ctx,
		mustParseTag(t, "k8s:unlessInUse=+k8s:dropField"),
		mustParseTag(t, "k8s:unlessInUse(GateA)=+k8s:dropField"),
		mustParseTag(t, "k8s:featureGate=GateA"),
		mustParseTag(t, "k8s:optional"))
	if err != nil {
		t.Fatalf("ExtractValidations: %v", err)
	}
	if !vals.DropField || vals.DropFieldGate != "GateA" {
		t.Fatalf("got DropField=%v DropFieldGate=%q, want true, %q", vals.DropField, vals.DropFieldGate, "GateA")
	}
}

func TestValidationsCarryDropField(t *testing.T) {
	v := Validations{DropField: true, DropFieldGate: "GateA"}
	if v.Empty() {
		t.Fatal("Empty() = true for a Validations holding only dropField")
	}
	if (&Validations{DropField: true}).Empty() {
		t.Fatal("Empty() = true for an unresolved dropField marker")
	}
	if (&Validations{DropFieldGate: "GateA"}).Empty() {
		t.Fatal("Empty() = true for a Validations holding only DropFieldGate")
	}

	c := v.Clone()
	c.DropField = false
	c.DropFieldGate = ""
	if !v.DropField || v.DropFieldGate != "GateA" {
		t.Fatalf("Clone() mutated original: %+v", v)
	}
}
