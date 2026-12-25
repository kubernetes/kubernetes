/*
Copyright 2025 The Kubernetes Authors.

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

package dropfield

import (
	"testing"

	"k8s.io/apimachinery/pkg/api/operation"
	"k8s.io/apimachinery/pkg/util/validation/field"
)

func Test(t *testing.T) {
	created := &Struct{StringPtrField: new("Pod")}
	if dropped := DropDisabledFields_Struct(operation.Operation{Type: operation.Create, InUse: map[string]bool{"MyGate": false}}, created); !dropped {
		t.Fatal("expected DropDisabledFields_Struct to report dropped=true")
	}
	if created.StringPtrField != nil {
		t.Fatalf("expected StringPtrField wiped on create when not in use, got %v", *created.StringPtrField)
	}

	if dropped := DropDisabledFields_Struct(operation.Operation{Type: operation.Create, InUse: map[string]bool{"MyGate": false}}, &Struct{}); dropped {
		t.Fatal("expected DropDisabledFields_Struct to report dropped=false when already unset")
	}

	updated := &Struct{StringPtrField: new("Changed")}
	opts, inUse := localSchemeBuilder.ResolveOptions(&Struct{}, &Struct{StringPtrField: new("Pod")})
	if dropped := localSchemeBuilder.DropDisabledFields(operation.Operation{Type: operation.Update, Options: opts, InUse: inUse}, updated); dropped {
		t.Fatal("expected DropDisabledFields to report dropped=false when in use")
	}
	if updated.StringPtrField == nil || *updated.StringPtrField != "Changed" {
		t.Fatalf("expected StringPtrField preserved on update when in use, got %v", updated.StringPtrField)
	}
}

func TestDropAndFreezeWhenGateDisabled(t *testing.T) {
	old := &FreezeStruct{Mode: new("v1")}
	opts, inUse := localSchemeBuilder.ResolveOptions(&FreezeStruct{}, old)
	op := operation.Operation{Type: operation.Update, Options: opts, InUse: inUse}

	mutated := &FreezeStruct{Mode: new("v2")}
	if dropped := localSchemeBuilder.DropDisabledFields(op, mutated); dropped {
		t.Fatal("expected in-use field to be preserved before validation")
	}
	errs := localSchemeBuilder.ValidateOperation(t.Context(), op, mutated, old)
	if len(errs) != 1 || errs[0].Type != field.ErrorTypeInvalid || errs[0].Field != "mode" {
		t.Fatalf("expected immutable Invalid error on mode, got %v", errs)
	}

	unchanged := &FreezeStruct{Mode: new("v1")}
	if errs := localSchemeBuilder.ValidateOperation(t.Context(), op, unchanged, old); len(errs) != 0 {
		t.Fatalf("expected unchanged in-use update to succeed, got %v", errs)
	}
}
