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

package fielddrops

import (
	"reflect"
	"testing"

	"k8s.io/apimachinery/pkg/api/operation"
)

func op(enabled ...string) operation.Operation {
	opts := map[string]bool{
		"InnerGate":       false,
		"MultiLeafGate":   false,
		"OuterGate":       false,
		"PointerLeafGate": false,
		"SharedGate":      false,
		"StatusGate":      false,
		"ValueLeafGate":   false,
	}
	for _, g := range enabled {
		opts[g] = true
	}
	return operation.Operation{Type: operation.Create, Options: opts, InUse: opts}
}

func fullRoot() *Root {
	return &Root{
		Spec: RootSpec{
			Priority: new(true),
			SharedX:  new("s"),
			Mode:     "fast",
			Requests: []Request{
				{
					Name:        "r0",
					Tolerations: []Toleration{{Key: "a"}},
					Exactly:     &Exactly{Tolerations: []Toleration{{Key: "b"}}},
				},
			},
			NamedRequests: map[string]Exactly{
				"m0": {Tolerations: []Toleration{{Key: "c"}}},
			},
			MapRequests:          []MapRequest{{Name: "a", Feature: new("f-a")}},
			PtrMapRequests:       []*MapRequest{nil, {Name: "a", Feature: new("f-a")}},
			CompositeMapRequests: []CompositeMapRequest{{NS: new("ns1"), Name: "a", Config: new("cfg")}},
			AliasedExactly:       &ExactlyAlias{Tolerations: []Toleration{{Key: "k"}}},
			SetRequests:          []MapRequest{{Name: "a", Feature: new("f-a")}},
			AtomicRequests:       []MapRequest{{Name: "a", Feature: new("f-a")}},
			NestedDrop:           &NestedDropStruct{Inner: new("in")},
		},
		Status: RootStatus{Allocation: &Allocation{Device: "d"}, SharedX: new("st")},
	}
}

func multiLeafSet(r *Root) bool {
	for _, req := range r.Spec.Requests {
		if len(req.Tolerations) > 0 || (req.Exactly != nil && len(req.Exactly.Tolerations) > 0) {
			return true
		}
	}
	for _, ex := range r.Spec.NamedRequests {
		if len(ex.Tolerations) > 0 {
			return true
		}
	}
	for _, mr := range r.Spec.MapRequests {
		if mr.Feature != nil {
			return true
		}
	}
	for _, mr := range r.Spec.PtrMapRequests {
		if mr != nil && mr.Feature != nil {
			return true
		}
	}
	for _, mr := range r.Spec.CompositeMapRequests {
		if mr.Config != nil {
			return true
		}
	}
	if r.Spec.AliasedExactly != nil && len(r.Spec.AliasedExactly.Tolerations) > 0 {
		return true
	}
	for _, mr := range r.Spec.SetRequests {
		if mr.Feature != nil {
			return true
		}
	}
	for _, mr := range r.Spec.AtomicRequests {
		if mr.Feature != nil {
			return true
		}
	}
	return false
}

func TestDropMultiLeaf(t *testing.T) {
	cases := []struct {
		name    string
		options []string
		wantSet bool
	}{
		{name: "option true keeps", options: []string{"MultiLeafGate"}, wantSet: true},
		{name: "option false drops", options: nil, wantSet: false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			obj := fullRoot()
			DropDisabledFields_Root(op(tc.options...), obj)
			if got := multiLeafSet(obj); got != tc.wantSet {
				t.Fatalf("multi-leaf fields present=%v, want %v", got, tc.wantSet)
			}
			if obj.Spec.PtrMapRequests[0] != nil {
				t.Fatal("expected nil slice element to remain nil")
			}
		})
	}
}

func TestDropValueAndPointerLeaves(t *testing.T) {
	obj := fullRoot()
	if dropped := DropDisabledFields_Root(op(), obj); !dropped {
		t.Fatal("expected dropped=true when gates disabled and fields set")
	}
	if obj.Spec.Mode != "" || obj.Spec.Priority != nil || obj.Spec.SharedX != nil || obj.Spec.NestedDrop != nil || obj.Status.Allocation != nil || obj.Status.SharedX != nil {
		t.Fatalf("expected all gated fields dropped, got %+v", obj)
	}

	allOn := op("InnerGate", "MultiLeafGate", "OuterGate", "PointerLeafGate", "SharedGate", "StatusGate", "ValueLeafGate")
	kept := fullRoot()
	if dropped := DropDisabledFields_Root(allOn, kept); dropped {
		t.Fatal("expected dropped=false when all gates are enabled")
	}
	if !reflect.DeepEqual(kept, fullRoot()) {
		t.Fatalf("expected fullRoot unchanged when all gates enabled")
	}

	if dropped := DropDisabledFields_Root(op(), &Root{}); dropped {
		t.Fatal("expected dropped=false on empty Root")
	}
}

func TestDropOpaqueAndNested(t *testing.T) {
	t.Run("opaqueType is not traversed", func(t *testing.T) {
		obj := &Root{Spec: RootSpec{OpaqueExactly: &Exactly{Tolerations: []Toleration{{Key: "k"}}}}}
		DropDisabledFields_Root(op(), obj)
		if len(obj.Spec.OpaqueExactly.Tolerations) == 0 {
			t.Fatal("expected OpaqueExactly.Tolerations to remain untouched")
		}
	})

	t.Run("outer field kept still drops disabled inner field", func(t *testing.T) {
		obj := &Root{Spec: RootSpec{NestedDrop: &NestedDropStruct{Inner: new("v")}}}
		DropDisabledFields_Root(op("OuterGate"), obj)
		if obj.Spec.NestedDrop == nil {
			t.Fatal("expected NestedDrop kept when OuterGate is true")
		}
		if obj.Spec.NestedDrop.Inner != nil {
			t.Fatalf("expected NestedDrop.Inner dropped when InnerGate is false, got %q", *obj.Spec.NestedDrop.Inner)
		}
	})
}

func TestDropPerGateInUseAndNoOpIdentity(t *testing.T) {
	oldObj := &Root{
		Spec: RootSpec{
			Priority: new(true),
			Requests: []Request{{Name: "r0", Exactly: &Exactly{Tolerations: []Toleration{{Key: "old"}}}}},
		},
	}
	newObj := fullRoot()
	newObj.Spec.Mode = "fast"
	opts, inUse := localSchemeBuilder.ResolveOptions(&Root{}, oldObj)
	localSchemeBuilder.DropDisabledFields(operation.Operation{Type: operation.Update, Options: opts, InUse: inUse}, newObj)

	if newObj.Spec.Priority == nil {
		t.Fatal("expected Priority kept when PointerLeafGate is in use")
	}
	if !multiLeafSet(newObj) || len(newObj.Spec.Requests[0].Tolerations) == 0 || len(newObj.Spec.NamedRequests["m0"].Tolerations) == 0 || newObj.Spec.AtomicRequests[0].Feature == nil {
		t.Fatal("expected all MultiLeafGate fields kept when MultiLeafGate is in use anywhere in oldObj")
	}
	if newObj.Spec.Mode != "" {
		t.Fatalf("expected Mode dropped when ValueLeafGate is not in use, got %q", newObj.Spec.Mode)
	}

	oldFull := &Root{Spec: fullRoot().Spec}
	copyFull := &Root{Spec: fullRoot().Spec}
	fullOpts, fullInUse := localSchemeBuilder.ResolveOptions(&Root{}, oldFull)
	if dropped := localSchemeBuilder.DropDisabledFields(operation.Operation{Type: operation.Update, Options: fullOpts, InUse: fullInUse}, copyFull); dropped || !reflect.DeepEqual(copyFull, oldFull) {
		t.Fatalf("no-op update changed object (dropped=%v)", dropped)
	}
}

func TestDropStatusInUseScoping(t *testing.T) {
	oldSpec := &Root{Spec: RootSpec{SharedX: new("v1")}}
	statusWrite := &Root{Spec: RootSpec{SharedX: new("v1")}, Status: RootStatus{SharedX: new("ready")}}
	statusOpts, statusInUse := localSchemeBuilder.ResolveOptions(&Root{}, oldSpec, "status")
	localSchemeBuilder.DropDisabledFields(operation.Operation{Type: operation.Update, Request: operation.Request{Subresources: []string{"status"}}, Options: statusOpts, InUse: statusInUse}, statusWrite)
	if statusWrite.Status.SharedX == nil || *statusWrite.Status.SharedX != "ready" {
		t.Fatalf("expected Status.SharedX kept when spec uses SharedGate, got %v", statusWrite.Status.SharedX)
	}

	oldStatus := &Root{Status: RootStatus{SharedX: new("ready")}}
	specWrite := &Root{Spec: RootSpec{SharedX: new("v1")}}
	rootOpts, rootInUse := localSchemeBuilder.ResolveOptions(&Root{}, oldStatus)
	localSchemeBuilder.DropDisabledFields(operation.Operation{Type: operation.Update, Options: rootOpts, InUse: rootInUse}, specWrite)
	if specWrite.Spec.SharedX != nil {
		t.Fatalf("expected Spec.SharedX dropped when only status uses SharedGate, got %q", *specWrite.Spec.SharedX)
	}
	if inUse := localSchemeBuilder.FeatureGatesInUse(oldStatus, "status"); len(inUse) != 1 || inUse[0] != "SharedGate" {
		t.Fatalf("FeatureGatesInUse(oldStatus, status) = %v, want [SharedGate]", inUse)
	}

	without := &RootWithoutStatus{Spec: RootSpec{Mode: "fast"}, Status: RootStatus{Allocation: &Allocation{Device: "d"}}}
	DropDisabledFields_RootWithoutStatus(op(), without)
	if without.Spec.Mode != "" || without.Status.Allocation != nil {
		t.Fatal("expected RootWithoutStatus fields dropped")
	}
	multi := &MultiSubresourceRoot{Spec: RootSpec{Mode: "fast"}, Status: RootStatus{Allocation: &Allocation{Device: "d"}}}
	DropDisabledFields_MultiSubresourceRoot(op(), multi)
	if multi.Spec.Mode != "" || multi.Status.Allocation != nil {
		t.Fatal("expected MultiSubresourceRoot fields dropped")
	}
	isSub := &IsSubresourceRoot{Status: RootStatus{Allocation: &Allocation{Device: "d"}}}
	DropDisabledFields_IsSubresourceRoot(op(), isSub)
	if isSub.Status.Allocation != nil {
		t.Fatal("expected IsSubresourceRoot fields dropped")
	}
}
