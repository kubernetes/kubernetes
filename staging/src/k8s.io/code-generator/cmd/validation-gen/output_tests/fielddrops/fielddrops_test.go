/*
Copyright 2026 The Kubernetes Authors.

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
	"testing"

	"k8s.io/apimachinery/pkg/api/operation"
	"k8s.io/utils/ptr"
)

// op builds a create operation with only the given gates enabled.
func op(enabled ...string) operation.Operation {
	opts := map[string]bool{
		"MultiLeafGate":   false,
		"PointerLeafGate": false,
		"StatusGate":      false,
		"ValueLeafGate":   false,
	}
	for _, g := range enabled {
		opts[g] = true
	}
	return operation.Operation{Type: operation.Create, Options: opts}
}

func fullRoot() *Root {
	return &Root{
		Spec: RootSpec{
			Priority: ptr.To(true),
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
		},
		Status: RootStatus{Allocation: &Allocation{Device: "d"}},
	}
}

func multiLeafSet(r *Root) bool {
	for _, req := range r.Spec.Requests {
		if len(req.Tolerations) > 0 {
			return true
		}
		if req.Exactly != nil && len(req.Exactly.Tolerations) > 0 {
			return true
		}
	}
	for _, ex := range r.Spec.NamedRequests {
		if len(ex.Tolerations) > 0 {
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
		{name: "option present keeps", options: []string{"MultiLeafGate"}, wantSet: true},
		{name: "option absent drops", options: nil, wantSet: false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			obj := fullRoot()
			DropDisabledFields_Root(op(tc.options...), obj, nil)
			if got := multiLeafSet(obj); got != tc.wantSet {
				t.Fatalf("tolerations present=%v, want %v", got, tc.wantSet)
			}
		})
	}
}

// TestDropRespectsOldObj verifies per-field in-use preservation on update.
func TestDropRespectsOldObj(t *testing.T) {
	oldObj := &Root{
		Spec: RootSpec{
			Priority: ptr.To(true),
			Requests: []Request{
				{
					Name:    "r0",
					Exactly: &Exactly{Tolerations: []Toleration{{Key: "old"}}},
				},
			},
		},
	}
	newObj := fullRoot()
	updateOp := op()
	updateOp.Type = operation.Update
	DropDisabledFields_Root(updateOp, newObj, oldObj)

	if newObj.Spec.Priority == nil {
		t.Fatal("expected Priority kept when set in oldObj")
	}
	if newObj.Spec.Mode != "" {
		t.Fatalf("expected Mode wiped when unset in oldObj, got %q", newObj.Spec.Mode)
	}
	if len(newObj.Spec.Requests[0].Tolerations) != 0 {
		t.Fatal("expected Requests[0].Tolerations wiped when unset in oldObj, even though Exactly.Tolerations was set")
	}
	if len(newObj.Spec.Requests[0].Exactly.Tolerations) == 0 {
		t.Fatal("expected Requests[0].Exactly.Tolerations kept when set in oldObj")
	}
	if len(newObj.Spec.NamedRequests["m0"].Tolerations) != 0 {
		t.Fatal("expected NamedRequests[m0].Tolerations wiped when unset in oldObj")
	}
}

func TestDropValueLeaf(t *testing.T) {
	obj := fullRoot()
	DropDisabledFields_Root(op(), obj, nil)
	if obj.Spec.Mode != "" {
		t.Fatalf("Mode=%q, want cleared", obj.Spec.Mode)
	}
	kept := fullRoot()
	DropDisabledFields_Root(op("ValueLeafGate"), kept, nil)
	if kept.Spec.Mode != "fast" {
		t.Fatalf("Mode=%q, want kept", kept.Spec.Mode)
	}
}

func TestDropPointerLeaf(t *testing.T) {
	obj := fullRoot()
	DropDisabledFields_Root(op(), obj, nil)
	if obj.Spec.Priority != nil {
		t.Fatal("expected Priority dropped when its option is absent")
	}
	kept := fullRoot()
	DropDisabledFields_Root(op("PointerLeafGate"), kept, nil)
	if kept.Spec.Priority == nil {
		t.Fatal("expected Priority kept when its option is present")
	}
}

// TestDropStatusScope verifies spec and status drops stay isolated.
func TestDropStatusScope(t *testing.T) {
	dropped := fullRoot()
	DropDisabledStatusFields_Root(op(), dropped, nil)
	if dropped.Status.Allocation != nil {
		t.Fatal("status entry should drop Allocation when its option is absent")
	}

	kept := fullRoot()
	DropDisabledStatusFields_Root(op("StatusGate"), kept, nil)
	if kept.Status.Allocation == nil {
		t.Fatal("status entry should keep Allocation when its option is present")
	}

	specOnly := fullRoot()
	DropDisabledFields_Root(op(), specOnly, nil)
	if specOnly.Status.Allocation == nil {
		t.Fatal("spec entry must not touch status fields")
	}
}

func TestDropSubresourcePartitioning(t *testing.T) {
	// RootWithoutStatus has no +k8s:supportsSubresource="/status", so Status is
	// dropped by DropDisabledFields_RootWithoutStatus alongside Spec.
	withoutStatus := &RootWithoutStatus{
		Spec:   RootSpec{Mode: "fast"},
		Status: RootStatus{Allocation: &Allocation{Device: "d"}},
	}
	DropDisabledFields_RootWithoutStatus(op(), withoutStatus, nil)
	if withoutStatus.Spec.Mode != "" {
		t.Fatalf("expected Spec.Mode cleared, got %q", withoutStatus.Spec.Mode)
	}
	if withoutStatus.Status.Allocation != nil {
		t.Fatal("expected Status.Allocation dropped by DropDisabledFields_RootWithoutStatus when /status is not supported")
	}

	// MultiSubresourceRoot has +k8s:supportsSubresource="/status" and "/scale",
	// so Spec and Status remain partitioned.
	multi := &MultiSubresourceRoot{
		Spec:   RootSpec{Mode: "fast"},
		Status: RootStatus{Allocation: &Allocation{Device: "d"}},
	}
	DropDisabledFields_MultiSubresourceRoot(op(), multi, nil)
	if multi.Spec.Mode != "" {
		t.Fatalf("expected MultiSubresourceRoot.Spec.Mode cleared, got %q", multi.Spec.Mode)
	}
	if multi.Status.Allocation == nil {
		t.Fatal("expected MultiSubresourceRoot.Status.Allocation untouched by spec drop")
	}
	DropDisabledStatusFields_MultiSubresourceRoot(op(), multi, nil)
	if multi.Status.Allocation != nil {
		t.Fatal("expected MultiSubresourceRoot.Status.Allocation dropped by status drop")
	}

	// IsSubresourceRoot has +k8s:isSubresource="/status", so all fields are
	// handled by DropDisabledFields_IsSubresourceRoot.
	isSub := &IsSubresourceRoot{
		Status: RootStatus{Allocation: &Allocation{Device: "d"}},
	}
	DropDisabledFields_IsSubresourceRoot(op(), isSub, nil)
	if isSub.Status.Allocation != nil {
		t.Fatal("expected IsSubresourceRoot.Status.Allocation dropped by DropDisabledFields_IsSubresourceRoot")
	}
}

func TestDropMapListCorrelation(t *testing.T) {
	updateOp := op()
	updateOp.Type = operation.Update

	t.Run("reordering", func(t *testing.T) {
		oldObj := &Root{
			Spec: RootSpec{
				MapRequests: []MapRequest{
					{Name: "a", Feature: ptr.To("f-a")},
					{Name: "b", Feature: nil},
				},
			},
		}
		newObj := &Root{
			Spec: RootSpec{
				MapRequests: []MapRequest{
					{Name: "b", Feature: ptr.To("f-b")},
					{Name: "a", Feature: ptr.To("f-a")},
				},
			},
		}
		DropDisabledFields_Root(updateOp, newObj, oldObj)
		if newObj.Spec.MapRequests[0].Feature != nil {
			t.Fatalf("expected reordered item b to drop Feature (was nil in oldObj), got %q", *newObj.Spec.MapRequests[0].Feature)
		}
		if newObj.Spec.MapRequests[1].Feature == nil || *newObj.Spec.MapRequests[1].Feature != "f-a" {
			t.Fatalf("expected reordered item a to keep Feature (was set in oldObj), got %v", newObj.Spec.MapRequests[1].Feature)
		}
	})

	t.Run("insertion", func(t *testing.T) {
		oldObj := &Root{
			Spec: RootSpec{
				MapRequests: []MapRequest{
					{Name: "b", Feature: ptr.To("f-b")},
				},
			},
		}
		newObj := &Root{
			Spec: RootSpec{
				MapRequests: []MapRequest{
					{Name: "a", Feature: ptr.To("f-a")},
					{Name: "b", Feature: ptr.To("f-b")},
				},
			},
		}
		DropDisabledFields_Root(updateOp, newObj, oldObj)
		if newObj.Spec.MapRequests[0].Feature != nil {
			t.Fatalf("expected inserted item a to drop Feature, got %q", *newObj.Spec.MapRequests[0].Feature)
		}
		if newObj.Spec.MapRequests[1].Feature == nil || *newObj.Spec.MapRequests[1].Feature != "f-b" {
			t.Fatalf("expected existing item b to keep Feature, got %v", newObj.Spec.MapRequests[1].Feature)
		}
	})

	t.Run("deletion", func(t *testing.T) {
		oldObj := &Root{
			Spec: RootSpec{
				MapRequests: []MapRequest{
					{Name: "a", Feature: nil},
					{Name: "b", Feature: ptr.To("f-b")},
				},
			},
		}
		newObj := &Root{
			Spec: RootSpec{
				MapRequests: []MapRequest{
					{Name: "b", Feature: ptr.To("f-b")},
				},
			},
		}
		DropDisabledFields_Root(updateOp, newObj, oldObj)
		if newObj.Spec.MapRequests[0].Feature == nil || *newObj.Spec.MapRequests[0].Feature != "f-b" {
			t.Fatalf("expected surviving item b to keep Feature, got %v", newObj.Spec.MapRequests[0].Feature)
		}
	})
}

func TestDropPtrMapListCorrelation(t *testing.T) {
	updateOp := op()
	updateOp.Type = operation.Update

	oldObj := &Root{
		Spec: RootSpec{
			PtrMapRequests: []*MapRequest{
				nil,
				{Name: "a", Feature: ptr.To("f-a")},
				{Name: "b", Feature: nil},
			},
		},
	}
	newObj := &Root{
		Spec: RootSpec{
			PtrMapRequests: []*MapRequest{
				{Name: "b", Feature: ptr.To("f-b")},
				nil,
				{Name: "a", Feature: ptr.To("f-a")},
			},
		},
	}
	DropDisabledFields_Root(updateOp, newObj, oldObj)
	if newObj.Spec.PtrMapRequests[0].Feature != nil {
		t.Fatalf("expected item b to drop Feature, got %q", *newObj.Spec.PtrMapRequests[0].Feature)
	}
	if newObj.Spec.PtrMapRequests[1] != nil {
		t.Fatal("expected nil element to remain nil")
	}
	if newObj.Spec.PtrMapRequests[2].Feature == nil || *newObj.Spec.PtrMapRequests[2].Feature != "f-a" {
		t.Fatalf("expected item a to keep Feature, got %v", newObj.Spec.PtrMapRequests[2].Feature)
	}
}

func TestDropCompositeAndPtrKeyMapListCorrelation(t *testing.T) {
	updateOp := op()
	updateOp.Type = operation.Update

	oldObj := &Root{
		Spec: RootSpec{
			CompositeMapRequests: []CompositeMapRequest{
				{NS: nil, Name: "shared", Config: ptr.To("nil-ns")},
				{NS: ptr.To("ns1"), Name: "shared", Config: ptr.To("ns1-cfg")},
				{NS: ptr.To("ns2"), Name: "other", Config: nil},
			},
		},
	}
	newObj := &Root{
		Spec: RootSpec{
			CompositeMapRequests: []CompositeMapRequest{
				// Matches (nil, "shared") -> keep
				{NS: nil, Name: "shared", Config: ptr.To("nil-ns")},
				// Matches ("ns1", "shared") with a distinct pointer instance -> keep
				{NS: ptr.To("ns1"), Name: "shared", Config: ptr.To("ns1-cfg")},
				// ("ns1", "other") does not match ("ns2", "other") -> drop
				{NS: ptr.To("ns1"), Name: "other", Config: ptr.To("new-cfg")},
				// (nil, "other") does not match ("ns2", "other") -> drop
				{NS: nil, Name: "other", Config: ptr.To("new-cfg-2")},
			},
		},
	}
	DropDisabledFields_Root(updateOp, newObj, oldObj)
	if newObj.Spec.CompositeMapRequests[0].Config == nil || *newObj.Spec.CompositeMapRequests[0].Config != "nil-ns" {
		t.Fatalf("expected (nil, shared) to keep Config, got %v", newObj.Spec.CompositeMapRequests[0].Config)
	}
	if newObj.Spec.CompositeMapRequests[1].Config == nil || *newObj.Spec.CompositeMapRequests[1].Config != "ns1-cfg" {
		t.Fatalf("expected (ns1, shared) to keep Config, got %v", newObj.Spec.CompositeMapRequests[1].Config)
	}
	if newObj.Spec.CompositeMapRequests[2].Config != nil {
		t.Fatalf("expected (ns1, other) to drop Config, got %q", *newObj.Spec.CompositeMapRequests[2].Config)
	}
	if newObj.Spec.CompositeMapRequests[3].Config != nil {
		t.Fatalf("expected (nil, other) to drop Config, got %q", *newObj.Spec.CompositeMapRequests[3].Config)
	}
}

func TestDropAliasOpaqueNestedAndListTypes(t *testing.T) {
	allOff := map[string]bool{
		"MultiLeafGate":   false,
		"PointerLeafGate": false,
		"StatusGate":      false,
		"ValueLeafGate":   false,
		"OuterGate":       false,
		"InnerGate":       false,
	}

	t.Run("alias delegates to underlying drop", func(t *testing.T) {
		obj := &Root{Spec: RootSpec{AliasedExactly: &ExactlyAlias{Tolerations: []Toleration{{Key: "k"}}}}}
		DropDisabledFields_Root(operation.Operation{Type: operation.Create, Options: allOff}, obj, nil)
		if len(obj.Spec.AliasedExactly.Tolerations) != 0 {
			t.Fatalf("expected AliasedExactly.Tolerations dropped, got %v", obj.Spec.AliasedExactly.Tolerations)
		}
	})

	t.Run("opaqueType is not traversed", func(t *testing.T) {
		obj := &Root{Spec: RootSpec{OpaqueExactly: &Exactly{Tolerations: []Toleration{{Key: "k"}}}}}
		DropDisabledFields_Root(operation.Operation{Type: operation.Create, Options: allOff}, obj, nil)
		if len(obj.Spec.OpaqueExactly.Tolerations) == 0 {
			t.Fatal("expected OpaqueExactly.Tolerations to remain untouched")
		}
	})

	t.Run("outer field kept still drops disabled inner field", func(t *testing.T) {
		opts := map[string]bool{
			"OuterGate": true,
			"InnerGate": false,
		}
		obj := &Root{Spec: RootSpec{NestedDrop: &NestedDropStruct{Inner: ptr.To("v")}}}
		DropDisabledFields_Root(operation.Operation{Type: operation.Create, Options: opts}, obj, nil)
		if obj.Spec.NestedDrop == nil {
			t.Fatal("expected NestedDrop kept when OuterGate is true")
		}
		if obj.Spec.NestedDrop.Inner != nil {
			t.Fatalf("expected NestedDrop.Inner dropped when InnerGate is false, got %q", *obj.Spec.NestedDrop.Inner)
		}
	})

	t.Run("listType=set correlates by value and listType=atomic does not correlate", func(t *testing.T) {
		oldObj := &Root{
			Spec: RootSpec{
				SetRequests:    []MapRequest{{Name: "a", Feature: ptr.To("f-a")}},
				AtomicRequests: []MapRequest{{Name: "a", Feature: ptr.To("f-a")}},
			},
		}
		newObj := &Root{
			Spec: RootSpec{
				SetRequests: []MapRequest{
					{Name: "b", Feature: ptr.To("f-b")},
					{Name: "a", Feature: ptr.To("f-a")},
				},
				AtomicRequests: []MapRequest{
					{Name: "a", Feature: ptr.To("f-a")},
				},
			},
		}
		DropDisabledFields_Root(operation.Operation{Type: operation.Update, Options: allOff}, newObj, oldObj)
		if newObj.Spec.SetRequests[0].Feature != nil {
			t.Fatalf("expected new set element to drop Feature, got %q", *newObj.Spec.SetRequests[0].Feature)
		}
		if newObj.Spec.SetRequests[1].Feature == nil || *newObj.Spec.SetRequests[1].Feature != "f-a" {
			t.Fatalf("expected unchanged set element to keep Feature, got %v", newObj.Spec.SetRequests[1].Feature)
		}
		if newObj.Spec.AtomicRequests[0].Feature != nil {
			t.Fatalf("expected atomic list element to drop Feature, got %q", *newObj.Spec.AtomicRequests[0].Feature)
		}
	})
}

// TestShowcaseInUseImmutableAndSpecStatusSplit demonstrates a single option
// (SharedGate) controlling both spec.sharedX and status.sharedX across "/"
// and "/status" with strategy-driven in-use detection:
//  1. When SharedGate is off and not in use, both spec.sharedX (on "/") and
//     status.sharedX (on "/status") are dropped.
//  2. When SharedGate is off and spec.sharedX is in use, keeping SharedGate=false
//     on "/" preserves spec.sharedX and enforces +k8s:immutable on mutations.
//  3. When SharedGate is off and either spec.sharedX or status.sharedX is in use,
//     the strategy can set SharedGate=true on "/status" so controllers can write
//     and update status.sharedX without dropping or immutability errors.
func TestShowcaseInUseImmutableAndSpecStatusSplit(t *testing.T) {
	ctx := t.Context()

	// Simulated strategy helper: when the feature gate is off, keep SharedGate=false
	// on "/" (so spec.sharedX is dropped on create or locked via +k8s:immutable on
	// update) and enable SharedGate=true on "/status" whenever oldObj uses the feature.
	sharedInUse := func(old *Root) bool {
		return old != nil && (old.Spec.SharedX != nil || old.Status.SharedX != nil)
	}
	optionsFor := func(gateEnabled bool, subresource string, old *Root) map[string]bool {
		sharedEnabled := gateEnabled
		if subresource == "/status" && sharedInUse(old) {
			sharedEnabled = true
		}
		return map[string]bool{
			"SharedGate":      sharedEnabled,
			"MultiLeafGate":   false,
			"PointerLeafGate": false,
			"StatusGate":      false,
			"ValueLeafGate":   false,
			"OuterGate":       false,
			"InnerGate":       false,
		}
	}

	// Case 1: Gate off and not in use -> "/" drops spec.sharedX, "/status" drops status.sharedX.
	createObj := &Root{Spec: RootSpec{SharedX: ptr.To("v1")}}
	localSchemeBuilder.DropDisabledFields(operation.Operation{
		Type:    operation.Create,
		Options: optionsFor(false, "/", nil),
	}, createObj, nil)
	if createObj.Spec.SharedX != nil {
		t.Fatalf("expected Spec.SharedX dropped on create when gate off, got %q", *createObj.Spec.SharedX)
	}

	unusedStatusUpdate := &Root{Status: RootStatus{SharedX: ptr.To("ready")}}
	localSchemeBuilder.DropDisabledFields(operation.Operation{
		Type:    operation.Update,
		Request: operation.Request{Subresources: []string{"status"}},
		Options: optionsFor(false, "/status", &Root{}),
	}, unusedStatusUpdate, &Root{})
	if unusedStatusUpdate.Status.SharedX != nil {
		t.Fatalf("expected Status.SharedX dropped on /status when not in use, got %q", *unusedStatusUpdate.Status.SharedX)
	}

	// Case 2: Gate off, spec.sharedX in use & unchanged -> "/" preserves spec.sharedX
	// (while dropping unrelated disabled fields) and passes immutable validation.
	oldSpecInUse := &Root{
		Spec: RootSpec{SharedX: ptr.To("v1")},
	}
	rootOptsOff := optionsFor(false, "/", oldSpecInUse)
	updateKeep := &Root{
		Spec: RootSpec{SharedX: ptr.To("v1"), Mode: "fast"},
	}
	localSchemeBuilder.DropDisabledFields(operation.Operation{
		Type:    operation.Update,
		Options: rootOptsOff,
	}, updateKeep, oldSpecInUse)
	if updateKeep.Spec.SharedX == nil || *updateKeep.Spec.SharedX != "v1" {
		t.Fatalf("expected Spec.SharedX preserved when in use, got %v", updateKeep.Spec.SharedX)
	}
	if updateKeep.Spec.Mode != "" {
		t.Fatalf("expected Mode dropped when unset in oldObj, got %q", updateKeep.Spec.Mode)
	}
	if errs := localSchemeBuilder.ValidateUpdate(ctx, rootOptsOff, updateKeep, oldSpecInUse); len(errs) != 0 {
		t.Fatalf("expected unchanged in-use Spec.SharedX to pass validation, got: %v", errs)
	}

	// Case 3: Gate off, spec.sharedX in use & mutated on "/" -> preserved by drop,
	// then rejected by +k8s:ifDisabled(SharedGate)=+k8s:immutable.
	updateMutate := &Root{
		Spec: RootSpec{SharedX: ptr.To("v2")},
	}
	localSchemeBuilder.DropDisabledFields(operation.Operation{
		Type:    operation.Update,
		Options: rootOptsOff,
	}, updateMutate, oldSpecInUse)
	if updateMutate.Spec.SharedX == nil || *updateMutate.Spec.SharedX != "v2" {
		t.Fatalf("expected Spec.SharedX preserved before validation, got %v", updateMutate.Spec.SharedX)
	}
	if errs := localSchemeBuilder.ValidateUpdate(ctx, rootOptsOff, updateMutate, oldSpecInUse); len(errs) == 0 {
		t.Fatal("expected mutating in-use Spec.SharedX with gate off to fail immutable validation")
	}

	// Case 4: Gate off, spec.sharedX in use -> controller writes status.sharedX on
	// "/status" where strategy sets SharedGate=true; neither dropped nor immutable.
	statusOpts := optionsFor(false, "/status", oldSpecInUse)
	statusWrite := &Root{
		Spec:   RootSpec{SharedX: ptr.To("v1")},
		Status: RootStatus{SharedX: ptr.To("ready")},
	}
	localSchemeBuilder.DropDisabledFields(operation.Operation{
		Type:    operation.Update,
		Request: operation.Request{Subresources: []string{"status"}},
		Options: statusOpts,
	}, statusWrite, oldSpecInUse)
	if statusWrite.Status.SharedX == nil || *statusWrite.Status.SharedX != "ready" {
		t.Fatalf("expected Status.SharedX kept when /status enables SharedGate, got %v", statusWrite.Status.SharedX)
	}
	if errs := localSchemeBuilder.ValidateUpdate(ctx, statusOpts, statusWrite, oldSpecInUse, "status"); len(errs) != 0 {
		t.Fatalf("expected /status write to pass validation when SharedGate enabled for /status, got: %v", errs)
	}

	// Case 5: Controller mutates an already-set status.sharedX on "/status" when
	// gate is off -> allowed because SharedGate=true disables immutability on /status.
	statusMutate := &Root{
		Spec:   RootSpec{SharedX: ptr.To("v1")},
		Status: RootStatus{SharedX: ptr.To("done")},
	}
	statusOptsUpdate := optionsFor(false, "/status", statusWrite)
	localSchemeBuilder.DropDisabledFields(operation.Operation{
		Type:    operation.Update,
		Request: operation.Request{Subresources: []string{"status"}},
		Options: statusOptsUpdate,
	}, statusMutate, statusWrite)
	if statusMutate.Status.SharedX == nil || *statusMutate.Status.SharedX != "done" {
		t.Fatalf("expected updated Status.SharedX kept on /status, got %v", statusMutate.Status.SharedX)
	}
	if errs := localSchemeBuilder.ValidateUpdate(ctx, statusOptsUpdate, statusMutate, statusWrite, "status"); len(errs) != 0 {
		t.Fatalf("expected /status mutation to pass validation when SharedGate enabled for /status, got: %v", errs)
	}
}
