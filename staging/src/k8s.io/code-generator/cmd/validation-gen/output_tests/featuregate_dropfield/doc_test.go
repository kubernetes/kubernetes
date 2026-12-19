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

package featuregatedropfield

import (
	"encoding/json"
	"reflect"
	"slices"
	"testing"

	"k8s.io/apimachinery/pkg/api/operation"
)

func update(old *Root, subresources ...string) operation.Operation {
	opts, inUse := localSchemeBuilder.ResolveOptions(&Root{}, old, subresources...)
	return operation.Operation{
		Type:    operation.Update,
		Request: operation.Request{Subresources: subresources},
		Options: opts,
		InUse:   inUse,
	}
}

func createOp() operation.Operation {
	opts, inUse := localSchemeBuilder.ResolveOptions(&Root{}, nil)
	return operation.Operation{Type: operation.Create, Options: opts, InUse: inUse}
}

func TestBothGeneratorsRegister(t *testing.T) {
	want := []string{"ItemGate", "LoopGate", "SharedGate", "SpecStatusGate"}
	if got := localSchemeBuilder.FeatureGates(&Root{}); !slices.Equal(got, want) {
		t.Fatalf("FeatureGates = %v, want %v", got, want)
	}

	obj := &Root{Spec: RootSpec{A: new("a")}}
	if !localSchemeBuilder.DropDisabledFields(createOp(), obj) {
		t.Fatal("expected spec.a to be dropped on create with SharedGate off")
	}
	if obj.Spec.A != nil {
		t.Fatalf("spec.a = %q, want dropped", *obj.Spec.A)
	}
}

func TestDropAgreesWithInUseDetection(t *testing.T) {
	cases := []struct {
		name         string
		old, obj     *Root
		subresources []string
		kept         func(*Root) bool
	}{
		{
			name: "sibling field sharing the gate",
			old:  &Root{Spec: RootSpec{A: new("a")}},
			obj:  &Root{Spec: RootSpec{A: new("a"), B: new("b")}},
			kept: func(r *Root) bool { return r.Spec.B != nil },
		},
		{
			name: "unchanged atomic list item",
			old:  &Root{Spec: RootSpec{AtomicItems: []Item{{Name: "x", Flag: new("f")}}}},
			obj:  &Root{Spec: RootSpec{AtomicItems: []Item{{Name: "x", Flag: new("f")}}}},
			kept: func(r *Root) bool { return r.Spec.AtomicItems[0].Flag != nil },
		},
		{
			name: "set list item with a changed sibling field",
			old:  &Root{Spec: RootSpec{SetItems: []Item{{Name: "x", Flag: new("f")}}}},
			obj:  &Root{Spec: RootSpec{SetItems: []Item{{Name: "y", Flag: new("f")}}}},
			kept: func(r *Root) bool { return r.Spec.SetItems[0].Flag != nil },
		},
		{
			name: "keyed list item under a new key",
			old:  &Root{Spec: RootSpec{KeyedItems: []Item{{Name: "x", Flag: new("f")}}}},
			obj:  &Root{Spec: RootSpec{KeyedItems: []Item{{Name: "y", Flag: new("f")}}}},
			kept: func(r *Root) bool { return r.Spec.KeyedItems[0].Flag != nil },
		},
		{
			name:         "status field while the gate is in use in spec",
			old:          &Root{Spec: RootSpec{Shared: new("s")}},
			obj:          &Root{Spec: RootSpec{Shared: new("s")}, Status: RootStatus{Shared: new("t")}},
			subresources: []string{"status"},
			kept:         func(r *Root) bool { return r.Status.Shared != nil },
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if dropped := localSchemeBuilder.DropDisabledFields(update(tc.old, tc.subresources...), tc.obj); dropped || !tc.kept(tc.obj) {
				t.Fatalf("field was dropped although its gate is in use in the old object (dropped=%v)", dropped)
			}
			op := update(tc.old, tc.subresources...)
			localSchemeBuilder.Test(t).Value(tc.obj).OldValue(tc.old).Opts(op.Options).InUse(op.InUse).ExpectValid()
		})
	}
}

func TestUndeclaredSubresourceDoesNotSkipDropping(t *testing.T) {
	old := &Root{}
	obj := &Root{Spec: RootSpec{A: new("a")}}
	localSchemeBuilder.DropDisabledFields(update(old, "ephemeralcontainers"), obj)
	if obj.Spec.A != nil {
		t.Fatalf("spec.a = %q via undeclared subresource; want dropped", *obj.Spec.A)
	}
}

func TestNoOpUpdateIsIdentity(t *testing.T) {
	mk := func() *Root {
		return &Root{Spec: RootSpec{
			A:           new("a"),
			AtomicItems: []Item{{Name: "x", Flag: new("f")}},
			SetItems:    []Item{{Name: "x", Flag: new("f")}},
			KeyedItems:  []Item{{Name: "x", Flag: new("f")}},
		}}
	}
	old, obj := mk(), mk()
	dropped := localSchemeBuilder.DropDisabledFields(update(old), obj)
	if dropped || !reflect.DeepEqual(obj, old) {
		t.Fatalf("no-op update changed the object (dropped=%v):\n got  %s\n want %s", dropped, dump(obj), dump(old))
	}
}

func dump(r *Root) string {
	b, _ := json.Marshal(r)
	return string(b)
}

func TestGatedFieldInsideTypeCycle(t *testing.T) {
	inner := &Root{Spec: RootSpec{Loop: &Loop{Child: &LoopChild{Loop: &Loop{Flag: new("f")}}}}}

	if inUse := localSchemeBuilder.FeatureGatesInUse(inner); !slices.Contains(inUse, "LoopGate") {
		t.Errorf("FeatureGatesInUse = %v, want LoopGate (set on spec.loop.child.loop.flag)", inUse)
	}

	obj := &Root{Spec: RootSpec{Loop: &Loop{Flag: new("f"), Child: &LoopChild{Loop: &Loop{Flag: new("f")}}}}}
	localSchemeBuilder.DropDisabledFields(createOp(), obj)
	if obj.Spec.Loop.Flag != nil {
		t.Errorf("spec.loop.flag was not dropped")
	}
	if obj.Spec.Loop.Child.Loop.Flag != nil {
		t.Errorf("spec.loop.child.loop.flag was not dropped; the drop generator did not recurse through the cycle")
	}
}
