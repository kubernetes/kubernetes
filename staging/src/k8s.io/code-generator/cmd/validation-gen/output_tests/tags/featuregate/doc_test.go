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

package featuregate

import (
	"errors"
	"slices"
	"testing"

	"k8s.io/apimachinery/pkg/util/validation/field"
)

func Test(t *testing.T) {
	st := localSchemeBuilder.Test(t)

	st.Value(&Struct{
		StringPtrField: new("Pod"),
	}).InUse(map[string]bool{"MyGate": true}).ExpectValid()

	st.Value(&Struct{
		StringPtrField: new("x"),
	}).InUse(map[string]bool{"MyGate": true}).ExpectMatches(
		field.ErrorMatcher{}.ByType().ByField(),
		field.ErrorList{
			field.TooShort(field.NewPath("stringPtrField"), "", 2),
		})

	st.Value(&Struct{}).InUse(map[string]bool{"MyGate": true}).ExpectValid()

	st.Value(&Struct{}).InUse(map[string]bool{"MyGate": false}).ExpectValid()

	// When the gate is disabled, forbidden short-circuits minLength.
	st.Value(&Struct{
		StringPtrField: new("x"),
	}).InUse(map[string]bool{"MyGate": false}).ExpectMatches(
		field.ErrorMatcher{}.ByType().ByField(),
		field.ErrorList{
			field.Forbidden(field.NewPath("stringPtrField"), ""),
		})

	// Unchanged values stay valid on update when the gate is disabled.
	st.Value(&Struct{
		StringPtrField: new("Pod"),
	}).OldValue(&Struct{
		StringPtrField: new("Pod"),
	}).InUse(map[string]bool{"MyGate": false}).ExpectValid()

	st.Value(&Struct{
		StringPtrField: new("Changed"),
	}).OldValue(&Struct{
		StringPtrField: new("Pod"),
	}).InUse(map[string]bool{"MyGate": false}).ExpectMatches(
		field.ErrorMatcher{}.ByType().ByField(),
		field.ErrorList{
			field.Forbidden(field.NewPath("stringPtrField"), ""),
		})
}

func TestMultiGate(t *testing.T) {
	st := localSchemeBuilder.Test(t)

	st.Value(&MultiGateStruct{
		MultiGatedField: new("val"),
	}).InUse(map[string]bool{"GateA": true, "GateB": true}).ExpectValid()

	st.Value(&MultiGateStruct{}).InUse(map[string]bool{"GateA": true, "GateB": true}).ExpectValid()

	st.Value(&MultiGateStruct{
		MultiGatedField: new("val"),
	}).InUse(map[string]bool{"GateA": true, "GateB": false}).ExpectMatches(
		field.ErrorMatcher{}.ByType().ByField().ByDetailExact(),
		field.ErrorList{
			field.Forbidden(field.NewPath("multiGatedField"), "requires GateB"),
		})

	st.Value(&MultiGateStruct{}).InUse(map[string]bool{"GateA": false, "GateB": false}).ExpectValid()

	st.Value(&MultiGateStruct{
		MultiGatedField: new("val"),
	}).InUse(map[string]bool{"GateA": false, "GateB": false}).ExpectMatches(
		field.ErrorMatcher{}.ByType().ByField().ByDetailExact(),
		field.ErrorList{
			field.Forbidden(field.NewPath("multiGatedField"), "requires GateA"),
			field.Forbidden(field.NewPath("multiGatedField"), "requires GateB"),
		})
}

func TestTypesAndDeferredValidation(t *testing.T) {
	st := localSchemeBuilder.Test(t)
	allFalse := map[string]bool{
		"SliceGate":     false,
		"MapGate":       false,
		"ValueGate":     false,
		"StructPtrGate": false,
	}
	allTrue := map[string]bool{
		"SliceGate":     true,
		"MapGate":       true,
		"ValueGate":     true,
		"StructPtrGate": true,
	}

	st.Value(&TypesStruct{}).InUse(allFalse).ExpectValid()

	st.Value(&TypesStruct{
		SliceField:     []string{"ab"},
		MapField:       map[string]string{"k": "v"},
		ValueField:     "ok",
		StructPtrField: &InnerStruct{Name: "foo"},
	}).InUse(allTrue).ExpectValid()

	st.Value(&TypesStruct{
		SliceField:     []string{"x"},
		ValueField:     "x",
		StructPtrField: &InnerStruct{Name: "x"},
	}).InUse(allTrue).ExpectMatches(
		field.ErrorMatcher{}.ByType().ByField(),
		field.ErrorList{
			field.TooShort(field.NewPath("sliceField").Index(0), "", 2),
			field.TooShort(field.NewPath("valueField"), "", 2),
			field.TooShort(field.NewPath("structPtrField", "name"), "", 2),
		})

	st.Value(&TypesStruct{
		SliceField:     []string{"x"},
		MapField:       map[string]string{"k": "v"},
		ValueField:     "x",
		StructPtrField: &InnerStruct{Name: "x"},
	}).InUse(allFalse).ExpectMatches(
		field.ErrorMatcher{}.ByType().ByField(),
		field.ErrorList{
			field.Forbidden(field.NewPath("sliceField"), ""),
			field.Forbidden(field.NewPath("mapField"), ""),
			field.Forbidden(field.NewPath("valueField"), ""),
			field.Forbidden(field.NewPath("structPtrField"), ""),
		})

	st.Value(&TypesStruct{}).ExpectMatches(
		field.ErrorMatcher{}.ByType().ByField(),
		field.ErrorList{
			field.InternalError(field.NewPath("sliceField"), errors.New("")),
			field.InternalError(field.NewPath("mapField"), errors.New("")),
			field.InternalError(field.NewPath("valueField"), errors.New("")),
			field.InternalError(field.NewPath("structPtrField"), errors.New("")),
		})
}

func TestFeatureGatesInUse(t *testing.T) {
	gates := localSchemeBuilder.FeatureGates(&Struct{})
	if !slices.Equal(gates, []string{"MyGate"}) {
		t.Fatalf("FeatureGates: got %v, want [MyGate]", gates)
	}
	if inUse := localSchemeBuilder.FeatureGatesInUse(nil); len(inUse) != 0 {
		t.Fatalf("nil old: got %v, want empty", inUse)
	}

	inUse := localSchemeBuilder.FeatureGatesInUse(&Struct{StringPtrField: new("Pod")})
	if !slices.Equal(inUse, []string{"MyGate"}) {
		t.Fatalf("set old: got %v, want [MyGate]", inUse)
	}

	// Simulate REST option resolution when a feature gate is off but already in use.
	inUseMap := map[string]bool{}
	for _, g := range gates {
		inUseMap[g] = false
	}
	for _, g := range inUse {
		inUseMap[g] = true
	}
	localSchemeBuilder.Test(t).Value(&Struct{
		StringPtrField: new("Changed"),
	}).OldValue(&Struct{
		StringPtrField: new("Pod"),
	}).Opts(map[string]bool{"MyGate": false}).InUse(inUseMap).ExpectValid()
}

func TestFreezeAndIfInUse(t *testing.T) {
	st := localSchemeBuilder.Test(t)

	st.Value(&FreezeStruct{Mode: new("b")}).
		OldValue(&FreezeStruct{Mode: new("a")}).
		Opts(map[string]bool{"FreezeGate": false}).
		InUse(map[string]bool{"FreezeGate": true}).
		ExpectMatches(field.ErrorMatcher{}.ByType().ByField(), field.ErrorList{
			field.Invalid(field.NewPath("mode"), "", ""),
		})

	st.Value(&FreezeStruct{Mode: new("b"), Note: "ok"}).
		OldValue(&FreezeStruct{Mode: new("a")}).
		Opts(map[string]bool{"FreezeGate": true}).
		InUse(map[string]bool{"FreezeGate": true}).
		ExpectValid()

	st.Value(&FreezeStruct{Mode: new("a"), Note: "x"}).
		OldValue(&FreezeStruct{Mode: new("a")}).
		Opts(map[string]bool{"FreezeGate": false}).
		InUse(map[string]bool{"FreezeGate": true}).
		ExpectMatches(field.ErrorMatcher{}.ByType().ByField(), field.ErrorList{
			field.TooShort(field.NewPath("note"), "", 2),
		})
}

func TestIfInUseOptionalInternalErrorNotSwallowed(t *testing.T) {
	st := localSchemeBuilder.Test(t)

	// Gate defined and in use, field unset -> optional short-circuits cleanly without Required error.
	st.Value(&OptionalGateStruct{Count: 0}).
		InUse(map[string]bool{"OptionalGate": true}).
		ExpectValid()

	// Gate defined and in use, field set below minimum -> minimum error reported.
	st.Value(&OptionalGateStruct{Count: 5}).
		InUse(map[string]bool{"OptionalGate": true}).
		ExpectMatches(field.ErrorMatcher{}.ByType().ByField(), field.ErrorList{
			field.Invalid(field.NewPath("count"), nil, ""),
		})

	// Gate missing from op.InUse -> InternalError must not be swallowed by NonError short-circuit.
	st.Value(&OptionalGateStruct{Count: 0}).
		InUse(map[string]bool{}).
		ExpectMatches(field.ErrorMatcher{}.ByType().ByField(), field.ErrorList{
			field.InternalError(field.NewPath("count"), errors.New("")),
		})
}
