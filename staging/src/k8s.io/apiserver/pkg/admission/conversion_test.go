/*
Copyright 2017 The Kubernetes Authors.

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

package admission

import (
	"encoding/json"
	"reflect"
	"testing"

	"cel.dev/cel-go/common/types"
	"cel.dev/cel-go/common/types/ref"
	"cel.dev/cel-go/common/types/traits"
	"github.com/google/go-cmp/cmp"
	"github.com/stretchr/testify/require"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apiserver/pkg/apis/example"
	examplev1 "k8s.io/apiserver/pkg/apis/example/v1"
	example2v1 "k8s.io/apiserver/pkg/apis/example2/v1"
)

func initiateScheme(t *testing.T) *runtime.Scheme {
	s := runtime.NewScheme()
	require.NoError(t, example.AddToScheme(s))
	require.NoError(t, examplev1.AddToScheme(s))
	require.NoError(t, example2v1.AddToScheme(s))
	return s
}

func TestConvertToGVK(t *testing.T) {
	scheme := initiateScheme(t)
	o := NewObjectInterfacesFromScheme(scheme)
	table := map[string]struct {
		obj         runtime.Object
		gvk         schema.GroupVersionKind
		expectedObj runtime.Object
	}{
		"convert example#Pod to example/v1#Pod": {
			obj: &example.Pod{
				ObjectMeta: metav1.ObjectMeta{
					Name: "pod1",
					Labels: map[string]string{
						"key": "value",
					},
				},
				Spec: example.PodSpec{
					RestartPolicy: example.RestartPolicy("never"),
				},
			},
			gvk: examplev1.SchemeGroupVersion.WithKind("Pod"),
			expectedObj: &examplev1.Pod{
				TypeMeta: metav1.TypeMeta{
					APIVersion: "example.apiserver.k8s.io/v1",
					Kind:       "Pod",
				},
				ObjectMeta: metav1.ObjectMeta{
					Name: "pod1",
					Labels: map[string]string{
						"key": "value",
					},
				},
				Spec: examplev1.PodSpec{
					RestartPolicy: examplev1.RestartPolicy("never"),
				},
			},
		},
		"convert example#replicaset to example2/v1#replicaset": {
			obj: &example.ReplicaSet{
				ObjectMeta: metav1.ObjectMeta{
					Name: "rs1",
					Labels: map[string]string{
						"key": "value",
					},
				},
				Spec: example.ReplicaSetSpec{
					Replicas: 1,
				},
			},
			gvk: example2v1.SchemeGroupVersion.WithKind("ReplicaSet"),
			expectedObj: &example2v1.ReplicaSet{
				TypeMeta: metav1.TypeMeta{
					APIVersion: "example2.apiserver.k8s.io/v1",
					Kind:       "ReplicaSet",
				},
				ObjectMeta: metav1.ObjectMeta{
					Name: "rs1",
					Labels: map[string]string{
						"key": "value",
					},
				},
				Spec: example2v1.ReplicaSetSpec{
					Replicas: func() *int32 { var i int32 = 1; return &i }(),
				},
			},
		},
		"no conversion for Unstructured object whose gvk matches the desired gvk": {
			obj: &unstructured.Unstructured{
				Object: map[string]interface{}{
					"apiVersion": "mygroup.k8s.io/v1",
					"kind":       "Flunder",
					"data": map[string]interface{}{
						"Key": "Value",
					},
				},
			},
			gvk: schema.GroupVersionKind{Group: "mygroup.k8s.io", Version: "v1", Kind: "Flunder"},
			expectedObj: &unstructured.Unstructured{
				Object: map[string]interface{}{
					"apiVersion": "mygroup.k8s.io/v1",
					"kind":       "Flunder",
					"data": map[string]interface{}{
						"Key": "Value",
					},
				},
			},
		},
	}

	for name, test := range table {
		t.Run(name, func(t *testing.T) {
			actual, err := ConvertToGVK(test.obj, test.gvk, o)
			if err != nil {
				t.Error(err)
			}
			if !reflect.DeepEqual(actual, test.expectedObj) {
				t.Errorf("\nexpected:\n%#v\ngot:\n %#v\n", test.expectedObj, actual)
			}
		})
	}
}

// TestRuntimeSchemeConvert verifies that scheme.Convert(x, x, nil) for an unstructured x is a no-op.
// This did not use to be like that and we had to wrap scheme.Convert before.
func TestRuntimeSchemeConvert(t *testing.T) {
	scheme := initiateScheme(t)
	obj := &unstructured.Unstructured{
		Object: map[string]interface{}{
			"foo": "bar",
		},
	}
	clone := obj.DeepCopy()

	if err := scheme.Convert(obj, obj, nil); err != nil {
		t.Fatalf("unexpected convert error: %v", err)
	}
	if !reflect.DeepEqual(obj, clone) {
		t.Errorf("unexpected mutation of self-converted Unstructured: obj=%#v, clone=%#v", obj, clone)
	}
}

func TestObjectAccessors(t *testing.T) {
	scheme := initiateScheme(t)
	attrs := func(obj, oldObj runtime.Object) Attributes {
		return NewAttributesRecord(obj, oldObj, schema.GroupVersionKind{}, "", "", schema.GroupVersionResource{}, "", "", nil, false, nil)
	}
	o := NewObjectInterfacesFromScheme(scheme)
	origAttrs := attrs(
		&example.Pod{ObjectMeta: metav1.ObjectMeta{Name: "newpod"}},
		&example.Pod{ObjectMeta: metav1.ObjectMeta{Name: "oldpod"}},
	)
	v1GVK := examplev1.SchemeGroupVersion.WithKind("Pod")
	versionedAttrs, err := NewVersionedAttributes(origAttrs, v1GVK, o)
	if err != nil {
		t.Fatal(err)
	}

	wantObject := &examplev1.Pod{
		TypeMeta:   metav1.TypeMeta{Kind: "Pod", APIVersion: "example.apiserver.k8s.io/v1"},
		ObjectMeta: metav1.ObjectMeta{Name: "newpod"},
	}
	wantOldObject := &examplev1.Pod{
		TypeMeta:   metav1.TypeMeta{Kind: "Pod", APIVersion: "example.apiserver.k8s.io/v1"},
		ObjectMeta: metav1.ObjectMeta{Name: "oldpod"},
	}

	if diff := cmp.Diff(wantObject, versionedAttrs.GetObject()); diff != "" {
		t.Errorf("Unexpected GetObject() diff (-want, +got): %s", diff)
	}
	if diff := cmp.Diff(wantOldObject, versionedAttrs.GetOldObject()); diff != "" {
		t.Errorf("Unexpected GetOldObject() diff (-want, +got): %s", diff)
	}
}

func TestConvertVersionedAttributes(t *testing.T) {
	scheme := initiateScheme(t)
	o := NewObjectInterfacesFromScheme(scheme)

	gvk := func(g, v, k string) schema.GroupVersionKind {
		return schema.GroupVersionKind{Group: g, Version: v, Kind: k}
	}
	attrs := func(obj, oldObj runtime.Object) Attributes {
		return NewAttributesRecord(obj, oldObj, schema.GroupVersionKind{}, "", "", schema.GroupVersionResource{}, "", "", nil, false, nil)
	}
	u := func(data string) *unstructured.Unstructured {
		t.Helper()
		m := map[string]interface{}{}
		if err := json.Unmarshal([]byte(data), &m); err != nil {
			t.Fatal(err)
		}
		return &unstructured.Unstructured{Object: m}
	}
	testcases := []struct {
		Name          string
		Attrs         *VersionedAttributes
		GVK           schema.GroupVersionKind
		ExpectedAttrs *VersionedAttributes
	}{
		{
			Name: "noop",
			Attrs: &VersionedAttributes{
				Attributes: attrs(
					&example.Pod{ObjectMeta: metav1.ObjectMeta{Name: "newpod"}},
					&example.Pod{ObjectMeta: metav1.ObjectMeta{Name: "oldpod"}},
				),
				VersionedObject:    NewLazyObject(&examplev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "newpodversioned"}}),
				VersionedOldObject: NewLazyObject(&examplev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "oldpodversioned"}}),
				VersionedKind:      examplev1.SchemeGroupVersion.WithKind("Pod"),
				Dirty:              true,
			},
			GVK: examplev1.SchemeGroupVersion.WithKind("Pod"),
			ExpectedAttrs: &VersionedAttributes{
				Attributes: attrs(
					&example.Pod{ObjectMeta: metav1.ObjectMeta{Name: "newpod"}},
					&example.Pod{ObjectMeta: metav1.ObjectMeta{Name: "oldpod"}},
				),
				VersionedObject:    NewLazyObject(&examplev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "newpodversioned"}}),
				VersionedOldObject: NewLazyObject(&examplev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "oldpodversioned"}}),
				VersionedKind:      examplev1.SchemeGroupVersion.WithKind("Pod"),
				Dirty:              true,
			},
		},
		{
			Name: "clean, typed",
			Attrs: &VersionedAttributes{
				Attributes: attrs(
					&example.Pod{ObjectMeta: metav1.ObjectMeta{Name: "newpod"}},
					&example.Pod{ObjectMeta: metav1.ObjectMeta{Name: "oldpod"}},
				),
				VersionedObject:    NewLazyObject(&examplev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "newpodversioned"}}),
				VersionedOldObject: NewLazyObject(&examplev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "oldpodversioned"}}),
				VersionedKind:      gvk("g", "v", "k"),
			},
			GVK: examplev1.SchemeGroupVersion.WithKind("Pod"),
			ExpectedAttrs: &VersionedAttributes{
				Attributes: attrs(
					&example.Pod{ObjectMeta: metav1.ObjectMeta{Name: "newpod"}},
					&example.Pod{ObjectMeta: metav1.ObjectMeta{Name: "oldpod"}},
				),
				// name gets overwritten from converted attributes, type gets set explicitly
				VersionedObject:    NewLazyObject(&examplev1.Pod{TypeMeta: metav1.TypeMeta{APIVersion: "example.apiserver.k8s.io/v1", Kind: "Pod"}, ObjectMeta: metav1.ObjectMeta{Name: "newpod"}}),
				VersionedOldObject: NewLazyObject(&examplev1.Pod{TypeMeta: metav1.TypeMeta{APIVersion: "example.apiserver.k8s.io/v1", Kind: "Pod"}, ObjectMeta: metav1.ObjectMeta{Name: "oldpod"}}),
				VersionedKind:      examplev1.SchemeGroupVersion.WithKind("Pod"),
			},
		},
		{
			Name: "clean, unstructured",
			Attrs: &VersionedAttributes{
				Attributes: attrs(
					u(`{"apiVersion": "mygroup.k8s.io/v1","kind": "Flunder","metadata":{"name":"newobj"}}`),
					u(`{"apiVersion": "mygroup.k8s.io/v1","kind": "Flunder","metadata":{"name":"oldobj"}}`),
				),
				VersionedObject:    NewLazyObject(u(`{"apiVersion": "mygroup.k8s.io/v1","kind": "Flunder","metadata":{"name":"newobjversioned"}}`)),
				VersionedOldObject: NewLazyObject(u(`{"apiVersion": "mygroup.k8s.io/v1","kind": "Flunder","metadata":{"name":"oldobjversioned"}}`)),
				VersionedKind:      gvk("g", "v", "k"), // claim a different current version to trigger conversion
			},
			GVK: gvk("mygroup.k8s.io", "v1", "Flunder"),
			ExpectedAttrs: &VersionedAttributes{
				Attributes: attrs(
					u(`{"apiVersion": "mygroup.k8s.io/v1","kind": "Flunder","metadata":{"name":"newobj"}}`),
					u(`{"apiVersion": "mygroup.k8s.io/v1","kind": "Flunder","metadata":{"name":"oldobj"}}`),
				),
				VersionedObject:    NewLazyObject(u(`{"apiVersion": "mygroup.k8s.io/v1","kind": "Flunder","metadata":{"name":"newobj"}}`)),
				VersionedOldObject: NewLazyObject(u(`{"apiVersion": "mygroup.k8s.io/v1","kind": "Flunder","metadata":{"name":"oldobj"}}`)),
				VersionedKind:      gvk("mygroup.k8s.io", "v1", "Flunder"),
			},
		},
		{
			Name: "dirty, typed",
			Attrs: &VersionedAttributes{
				Attributes: attrs(
					&example.Pod{ObjectMeta: metav1.ObjectMeta{Name: "newpod"}},
					&example.Pod{ObjectMeta: metav1.ObjectMeta{Name: "oldpod"}},
				),
				VersionedObject:    NewLazyObject(&examplev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "newpodversioned"}}),
				VersionedOldObject: NewLazyObject(&examplev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "oldpodversioned"}}),
				VersionedKind:      gvk("g", "v", "k"), // claim a different current version to trigger conversion
				Dirty:              true,
			},
			GVK: examplev1.SchemeGroupVersion.WithKind("Pod"),
			ExpectedAttrs: &VersionedAttributes{
				Attributes: attrs(
					&example.Pod{ObjectMeta: metav1.ObjectMeta{Name: "newpodversioned"}},
					&example.Pod{ObjectMeta: metav1.ObjectMeta{Name: "oldpod"}},
				),
				// new name gets preserved from versioned object, type gets set explicitly
				VersionedObject: NewLazyObject(&examplev1.Pod{TypeMeta: metav1.TypeMeta{APIVersion: "example.apiserver.k8s.io/v1", Kind: "Pod"}, ObjectMeta: metav1.ObjectMeta{Name: "newpodversioned"}}),
				// old name gets overwritten from converted attributes, type gets set explicitly
				VersionedOldObject: NewLazyObject(&examplev1.Pod{TypeMeta: metav1.TypeMeta{APIVersion: "example.apiserver.k8s.io/v1", Kind: "Pod"}, ObjectMeta: metav1.ObjectMeta{Name: "oldpod"}}),
				VersionedKind:      examplev1.SchemeGroupVersion.WithKind("Pod"),
				Dirty:              false,
			},
		},
		{
			Name: "dirty, unstructured",
			Attrs: &VersionedAttributes{
				Attributes: attrs(
					u(`{"apiVersion": "mygroup.k8s.io/v1","kind": "Flunder","metadata":{"name":"newobj"}}`),
					u(`{"apiVersion": "mygroup.k8s.io/v1","kind": "Flunder","metadata":{"name":"oldobj"}}`),
				),
				VersionedObject:    NewLazyObject(u(`{"apiVersion": "mygroup.k8s.io/v1","kind": "Flunder","metadata":{"name":"newobjversioned"}}`)),
				VersionedOldObject: NewLazyObject(u(`{"apiVersion": "mygroup.k8s.io/v1","kind": "Flunder","metadata":{"name":"oldobjversioned"}}`)),
				VersionedKind:      gvk("g", "v", "k"), // claim a different current version to trigger conversion
				Dirty:              true,
			},
			GVK: gvk("mygroup.k8s.io", "v1", "Flunder"),
			ExpectedAttrs: &VersionedAttributes{
				Attributes: attrs(
					u(`{"apiVersion": "mygroup.k8s.io/v1","kind": "Flunder","metadata":{"name":"newobjversioned"}}`),
					u(`{"apiVersion": "mygroup.k8s.io/v1","kind": "Flunder","metadata":{"name":"oldobj"}}`),
				),
				// new name gets preserved from versioned object, type gets set explicitly
				VersionedObject: NewLazyObject(u(`{"apiVersion": "mygroup.k8s.io/v1","kind": "Flunder","metadata":{"name":"newobjversioned"}}`)),
				// old name gets overwritten from converted attributes, type gets set explicitly
				VersionedOldObject: NewLazyObject(u(`{"apiVersion": "mygroup.k8s.io/v1","kind": "Flunder","metadata":{"name":"oldobj"}}`)),
				VersionedKind:      gvk("mygroup.k8s.io", "v1", "Flunder"),
				Dirty:              false,
			},
		},
		{
			Name: "nil old object",
			Attrs: &VersionedAttributes{
				Attributes: attrs(
					&example.Pod{ObjectMeta: metav1.ObjectMeta{Name: "newpod"}},
					nil,
				),
				VersionedObject:    NewLazyObject(&examplev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "newpodversioned"}}),
				VersionedOldObject: NewLazyObject(nil),
				VersionedKind:      gvk("g", "v", "k"), // claim a different current version to trigger conversion
				Dirty:              true,
			},
			GVK: examplev1.SchemeGroupVersion.WithKind("Pod"),
			ExpectedAttrs: &VersionedAttributes{
				Attributes: attrs(
					&example.Pod{ObjectMeta: metav1.ObjectMeta{Name: "newpodversioned"}},
					nil,
				),
				// new name gets preserved from versioned object, type gets set explicitly
				VersionedObject:    NewLazyObject(&examplev1.Pod{TypeMeta: metav1.TypeMeta{APIVersion: "example.apiserver.k8s.io/v1", Kind: "Pod"}, ObjectMeta: metav1.ObjectMeta{Name: "newpodversioned"}}),
				VersionedOldObject: NewLazyObject(nil),
				VersionedKind:      examplev1.SchemeGroupVersion.WithKind("Pod"),
				Dirty:              false,
			},
		},
	}

	for _, tc := range testcases {
		t.Run(tc.Name, func(t *testing.T) {
			err := ConvertVersionedAttributes(tc.Attrs, tc.GVK, o)
			if err != nil {
				t.Fatal(err)
			}
			if e, a := tc.ExpectedAttrs.Attributes.GetObject(), tc.Attrs.Attributes.GetObject(); !reflect.DeepEqual(e, a) {
				t.Errorf("unexpected diff:\n%s", cmp.Diff(e, a))
			}
			if e, a := tc.ExpectedAttrs.Attributes.GetOldObject(), tc.Attrs.Attributes.GetOldObject(); !reflect.DeepEqual(e, a) {
				t.Errorf("unexpected diff:\n%s", cmp.Diff(e, a))
			}
			if e, a := tc.ExpectedAttrs.VersionedKind, tc.Attrs.VersionedKind; !reflect.DeepEqual(e, a) {
				t.Errorf("unexpected diff:\n%s", cmp.Diff(e, a))
			}
			if e, a := tc.ExpectedAttrs.VersionedObject, tc.Attrs.VersionedObject; !reflect.DeepEqual(e, a) {
				t.Errorf("unexpected diff:\n%s", cmp.Diff(e, a))
			}
			if e, a := tc.ExpectedAttrs.VersionedOldObject, tc.Attrs.VersionedOldObject; !reflect.DeepEqual(e, a) {
				t.Errorf("unexpected diff:\n%s", cmp.Diff(e, a))
			}
			if e, a := tc.ExpectedAttrs.Dirty, tc.Attrs.Dirty; !reflect.DeepEqual(e, a) {
				t.Errorf("unexpected diff:\n%s", cmp.Diff(e, a))
			}
		})
	}
}

func TestVersionedAttributesCELObjectsCaching(t *testing.T) {
	scheme := initiateScheme(t)
	o := NewObjectInterfacesFromScheme(scheme)

	oldRS := &example.ReplicaSet{ObjectMeta: metav1.ObjectMeta{Name: "old-rs"}}
	newRS := &example.ReplicaSet{ObjectMeta: metav1.ObjectMeta{Name: "new-rs"}}
	attrs := NewAttributesRecord(newRS, oldRS, schema.GroupVersionKind{}, "", "", schema.GroupVersionResource{}, "", "", nil, false, nil)

	t.Run("lazy evaluation and cache clear on update", func(t *testing.T) {
		vAttrs, err := NewVersionedAttributes(attrs, example2v1.SchemeGroupVersion.WithKind("ReplicaSet"), o)
		require.NoError(t, err)
		require.Nil(t, vAttrs.VersionedObject.celVal)
		require.Nil(t, vAttrs.VersionedOldObject.celVal)

		uObj, err := vAttrs.VersionedObject.CELValue()
		require.NoError(t, err)
		require.NotNil(t, uObj)
		require.Equal(t, "new-rs", getMetaName(uObj))

		uOldObj, err := vAttrs.VersionedOldObject.CELValue()
		require.NoError(t, err)
		require.NotNil(t, uOldObj)
		require.Equal(t, "old-rs", getMetaName(uOldObj))

		// 1. Update object
		updateRS := &example2v1.ReplicaSet{
			TypeMeta:   metav1.TypeMeta{APIVersion: "example2.apiserver.k8s.io/v1", Kind: "ReplicaSet"},
			ObjectMeta: metav1.ObjectMeta{Name: "updated-rs"},
		}
		vAttrs.UpdateObject(updateRS)
		// Cache is cleared on update
		require.Nil(t, vAttrs.VersionedObject.celVal)

		uObj, err = vAttrs.VersionedObject.CELValue()
		require.NoError(t, err)
		require.Equal(t, "updated-rs", getMetaName(uObj))

		// 2. Convert GVK
		targetGVK := example2v1.SchemeGroupVersion.WithKind("ReplicaSet")
		vAttrs.VersionedKind = schema.GroupVersionKind{Group: "dummy", Version: "v1", Kind: "ReplicaSet"}
		err = ConvertVersionedAttributes(vAttrs, targetGVK, o)
		require.NoError(t, err)

		uObj, err = vAttrs.VersionedObject.CELValue()
		require.NoError(t, err)
		uOldObj, err = vAttrs.VersionedOldObject.CELValue()
		require.NoError(t, err)

		require.Equal(t, "updated-rs", getMetaName(uObj))
		require.Equal(t, "example2.apiserver.k8s.io/v1", getAPIVersion(uObj))
		require.Equal(t, "old-rs", getMetaName(uOldObj))
		require.Equal(t, "example2.apiserver.k8s.io/v1", getAPIVersion(uOldObj))
	})
}

func TestLazyObjectCELValue(t *testing.T) {
	tests := []struct {
		name          string
		object        runtime.Object
		useSchemaless bool
		expectNil     bool
		expectedName  string
		expectedType  string
	}{
		{
			name:      "nil object",
			object:    nil,
			expectNil: true,
		},
		{
			name: "unstructured object",
			object: &unstructured.Unstructured{
				Object: map[string]interface{}{
					"apiVersion": "example.apiserver.k8s.io/v1",
					"kind":       "Pod",
					"metadata": map[string]interface{}{
						"name": "unstructured-pod",
					},
				},
			},
			expectedName: "unstructured-pod",
			expectedType: "map[string]interface {}",
		},
		{
			name: "typed object with UseSchemalessTypeRef",
			object: &examplev1.Pod{
				TypeMeta:   metav1.TypeMeta{APIVersion: "example.apiserver.k8s.io/v1", Kind: "Pod"},
				ObjectMeta: metav1.ObjectMeta{Name: "schemaless-pod"},
			},
			useSchemaless: true,
			expectedName:  "schemaless-pod",
			expectedType:  "v1.Pod",
		},
		{
			name: "typed object without UseSchemalessTypeRef (default unstructured conversion)",
			object: &examplev1.Pod{
				TypeMeta:   metav1.TypeMeta{APIVersion: "example.apiserver.k8s.io/v1", Kind: "Pod"},
				ObjectMeta: metav1.ObjectMeta{Name: "default-pod"},
			},
			expectedName: "default-pod",
			expectedType: "map[string]interface {}",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			l := NewLazyObject(tc.object)
			l.UseSchemalessTypeRef = tc.useSchemaless
			val, err := l.CELValue()
			require.NoError(t, err)
			if tc.expectNil {
				require.Nil(t, val)
				return
			}
			require.NotNil(t, val)
			require.Equal(t, tc.expectedName, getMetaName(val))
			require.Equal(t, tc.expectedType, reflect.TypeOf(val.Value()).String())

			// verify caching
			valCached, err := l.CELValue()
			require.NoError(t, err)
			require.Equal(t, val, valCached)
		})
	}

	t.Run("cache invalidation when Set is called", func(t *testing.T) {
		typedObj1 := &examplev1.Pod{
			TypeMeta:   metav1.TypeMeta{APIVersion: "example.apiserver.k8s.io/v1", Kind: "Pod"},
			ObjectMeta: metav1.ObjectMeta{Name: "pod-1"},
		}
		l := NewLazyObject(typedObj1)
		val, err := l.CELValue()
		require.NoError(t, err)
		require.Equal(t, "pod-1", getMetaName(val))
		require.NotNil(t, l.celVal)

		typedObj2 := &examplev1.Pod{
			TypeMeta:   metav1.TypeMeta{APIVersion: "example.apiserver.k8s.io/v1", Kind: "Pod"},
			ObjectMeta: metav1.ObjectMeta{Name: "pod-2"},
		}
		l.Set(typedObj2)
		require.Nil(t, l.celVal)

		val2, err := l.CELValue()
		require.NoError(t, err)
		require.Equal(t, "pod-2", getMetaName(val2))
	})

	t.Run("schemaless conversion with UseSchemalessTypeRef", func(t *testing.T) {
		typedObj := &examplev1.Pod{
			TypeMeta:   metav1.TypeMeta{APIVersion: "example.apiserver.k8s.io/v1", Kind: "Pod"},
			ObjectMeta: metav1.ObjectMeta{Name: "pod-schemaless-test"},
		}
		l := NewLazyObject(typedObj)
		l.UseSchemalessTypeRef = true

		val1, err := l.CELValue()
		require.NoError(t, err)
		require.Equal(t, "pod-schemaless-test", getMetaName(val1))
		require.Equal(t, "v1.Pod", reflect.TypeOf(val1.Value()).String())

		// Verify Set clears cached value and preserves UseSchemalessTypeRef
		typedObj2 := &examplev1.Pod{
			TypeMeta:   metav1.TypeMeta{APIVersion: "example.apiserver.k8s.io/v1", Kind: "Pod"},
			ObjectMeta: metav1.ObjectMeta{Name: "pod-2-schemaless"},
		}
		l.Set(typedObj2)
		require.Nil(t, l.celVal)
		require.True(t, l.UseSchemalessTypeRef)

		val2, err := l.CELValue()
		require.NoError(t, err)
		require.Equal(t, "pod-2-schemaless", getMetaName(val2))
		require.Equal(t, "v1.Pod", reflect.TypeOf(val2.Value()).String())
	})

	t.Run("cached value follows UseSchemalessTypeRef", func(t *testing.T) {
		typedObj := &examplev1.Pod{
			TypeMeta:   metav1.TypeMeta{APIVersion: "example.apiserver.k8s.io/v1", Kind: "Pod"},
			ObjectMeta: metav1.ObjectMeta{Name: "pod-switch"},
		}
		l := NewLazyObject(typedObj)
		l.UseSchemalessTypeRef = true

		val1, err := l.CELValue()
		require.NoError(t, err)
		require.Equal(t, "v1.Pod", reflect.TypeOf(val1.Value()).String())

		// Verify the schemaless value cached above is not returned once UseSchemalessTypeRef is unset
		l.UseSchemalessTypeRef = false
		val2, err := l.CELValue()
		require.NoError(t, err)
		require.Equal(t, "pod-switch", getMetaName(val2))
		require.Equal(t, "map[string]interface {}", reflect.TypeOf(val2.Value()).String())

		l.UseSchemalessTypeRef = true
		val3, err := l.CELValue()
		require.NoError(t, err)
		require.Equal(t, val1, val3)
	})
}

func getMetaName(val ref.Val) string {
	return getStringField(val, "metadata", "name")
}

func getAPIVersion(val ref.Val) string {
	return getStringField(val, "apiVersion")
}

func getStringField(val ref.Val, fields ...string) string {
	for _, field := range fields {
		if val == nil || types.IsError(val) {
			return ""
		}
		mapper, ok := val.(traits.Mapper)
		if !ok {
			return ""
		}
		val = mapper.Get(types.String(field))
	}
	if val == nil || types.IsError(val) {
		return ""
	}
	strVal, ok := val.(types.String)
	if !ok {
		return ""
	}
	return string(strVal)
}
