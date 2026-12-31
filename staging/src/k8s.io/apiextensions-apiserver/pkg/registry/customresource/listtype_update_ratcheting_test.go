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

package customresource

import (
	"context"
	"testing"

	"k8s.io/apiextensions-apiserver/pkg/apis/apiextensions"
	structuralschema "k8s.io/apiextensions-apiserver/pkg/apiserver/schema"
	"k8s.io/apiextensions-apiserver/pkg/apiserver/validation"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/utils/ptr"
)

// TestListTypeUpdateRatcheting checks that an update tolerates list type violations only in lists
// that already had one in the old object, for both the main and the status strategy.
func TestListTypeUpdateRatcheting(t *testing.T) {
	set := apiextensions.JSONSchemaProps{
		Type:      "array",
		XListType: ptr.To("set"),
		Items:     &apiextensions.JSONSchemaPropsOrArray{Schema: &apiextensions.JSONSchemaProps{Type: "string"}},
	}
	section := apiextensions.JSONSchemaProps{Type: "object", Properties: map[string]apiextensions.JSONSchemaProps{"a": set, "b": set}}
	props := &apiextensions.JSONSchemaProps{
		Type:       "object",
		Properties: map[string]apiextensions.JSONSchemaProps{"spec": section, "status": section},
	}
	structural, err := structuralschema.NewStructural(props)
	if err != nil {
		t.Fatal(err)
	}
	schemaValidator, _, err := validation.NewSchemaValidator(props)
	if err != nil {
		t.Fatal(err)
	}
	strategy := NewStrategy(nil, true, schema.GroupVersionKind{Group: "g", Version: "v1", Kind: "Foo"}, schemaValidator, nil, structural, nil, nil, nil)
	statusStrategy := NewStatusStrategy(strategy)

	strs := func(v ...interface{}) []interface{} { return v }
	object := func(section string, a, b []interface{}) *unstructured.Unstructured {
		return &unstructured.Unstructured{Object: map[string]interface{}{
			"apiVersion": "g/v1",
			"kind":       "Foo",
			"metadata":   map[string]interface{}{"name": "foo", "namespace": "default", "resourceVersion": "1"},
			section:      map[string]interface{}{"a": a, "b": b},
		}}
	}

	for _, section := range []string{"spec", "status"} {
		for _, tc := range []struct {
			name      string
			oldA      []interface{}
			newA      []interface{}
			oldB      []interface{}
			newB      []interface{}
			wantError bool
		}{
			{name: "valid old, new duplicate", oldA: strs("x"), newA: strs("x"), oldB: strs("p"), newB: strs("p", "p"), wantError: true},
			{name: "duplicate in a untouched", oldA: strs("x", "x"), newA: strs("x", "x"), oldB: strs("p"), newB: strs("q")},
			{name: "duplicate in a, new duplicate in b", oldA: strs("x", "x"), newA: strs("x", "x"), oldB: strs("p"), newB: strs("p", "p"), wantError: true},
			{name: "duplicate in a, element prepended to a", oldA: strs("x", "x"), newA: strs("z", "x", "x"), oldB: strs("p"), newB: strs("p")},
			{name: "duplicate in a and b untouched", oldA: strs("x", "x"), newA: strs("x", "x"), oldB: strs("p", "p"), newB: strs("p", "p")},
			{name: "duplicate in b fixed, still in a", oldA: strs("x", "x"), newA: strs("x", "x"), oldB: strs("p", "p"), newB: strs("p")},
		} {
			t.Run(section+"/"+tc.name, func(t *testing.T) {
				old := object(section, tc.oldA, tc.oldB)
				updated := object(section, tc.newA, tc.newB)
				var errs = strategy.ValidateUpdate(context.Background(), updated, old)
				if section == "status" {
					errs = statusStrategy.ValidateUpdate(context.Background(), updated, old)
				}
				if got := len(errs) > 0; got != tc.wantError {
					t.Errorf("want error %v, got %v", tc.wantError, errs)
				}
			})
		}
	}
}
