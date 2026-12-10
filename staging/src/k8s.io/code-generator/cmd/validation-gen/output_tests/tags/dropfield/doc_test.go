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
	"k8s.io/utils/ptr"
)

func Test(t *testing.T) {
	st := localSchemeBuilder.Test(t)

	st.Value(&Struct{
		StringPtrField: ptr.To("Changed"),
	}).OldValue(&Struct{
		StringPtrField: ptr.To("Pod"),
	}).Opts(map[string]bool{"MyGate": true}).ExpectValid()

	st.Value(&Struct{}).Opts(map[string]bool{"MyGate": false}).ExpectValid()

	st.Value(&Struct{
		StringPtrField: ptr.To("Pod"),
	}).OldValue(&Struct{
		StringPtrField: ptr.To("Pod"),
	}).Opts(map[string]bool{"MyGate": false}).ExpectValid()

	st.Value(&Struct{
		StringPtrField: ptr.To("Changed"),
	}).OldValue(&Struct{
		StringPtrField: ptr.To("Pod"),
	}).Opts(map[string]bool{"MyGate": false}).ExpectMatches(
		field.ErrorMatcher{}.ByType().ByField(),
		field.ErrorList{
			field.Invalid(field.NewPath("stringPtrField"), "", ""),
		})

	created := &Struct{StringPtrField: ptr.To("Pod")}
	DropDisabledFields_Struct(operation.Operation{Type: operation.Create, Options: map[string]bool{"MyGate": false}}, created, nil)
	if created.StringPtrField != nil {
		t.Fatalf("expected StringPtrField wiped on create when gate disabled, got %v", *created.StringPtrField)
	}

	updated := &Struct{StringPtrField: ptr.To("Pod")}
	DropDisabledFields_Struct(operation.Operation{Type: operation.Update, Options: map[string]bool{"MyGate": false}}, updated, &Struct{StringPtrField: ptr.To("Pod")})
	if updated.StringPtrField == nil || *updated.StringPtrField != "Pod" {
		t.Fatalf("expected StringPtrField preserved on update when in use, got %v", updated.StringPtrField)
	}
}

func TestMultiGate(t *testing.T) {
	st := localSchemeBuilder.Test(t)

	st.Value(&MultiGateStruct{
		MultiGatedField: ptr.To("new"),
	}).OldValue(&MultiGateStruct{
		MultiGatedField: ptr.To("old"),
	}).Opts(map[string]bool{"GateA": true, "GateB": true}).ExpectValid()

	st.Value(&MultiGateStruct{
		MultiGatedField: ptr.To("new"),
	}).OldValue(&MultiGateStruct{
		MultiGatedField: ptr.To("old"),
	}).Opts(map[string]bool{"GateA": true, "GateB": false}).ExpectMatches(
		field.ErrorMatcher{}.ByType().ByField(),
		field.ErrorList{
			field.Invalid(field.NewPath("multiGatedField"), "", ""),
		})

	obj := &MultiGateStruct{MultiGatedField: ptr.To("val")}
	DropDisabledFields_MultiGateStruct(operation.Operation{Type: operation.Create, Options: map[string]bool{"GateA": true, "GateB": false}}, obj, nil)
	if obj.MultiGatedField != nil {
		t.Fatalf("expected MultiGatedField wiped when GateB disabled, got %v", *obj.MultiGatedField)
	}
}
