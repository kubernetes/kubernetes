/*
Copyright 2021 The Kubernetes Authors.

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

package printers

import (
	"io"
	"maps"

	"k8s.io/apimachinery/pkg/api/meta"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
)

// OmitManagedFieldsPrinter wraps an existing printer and omits the managed fields from the object
// before printing it.
type OmitManagedFieldsPrinter struct {
	Delegate ResourcePrinter
}

var _ ResourcePrinter = (*OmitManagedFieldsPrinter)(nil)

func omitManagedFields(o runtime.Object) runtime.Object {
	a, err := meta.Accessor(o)
	if err != nil {
		// The object is not a `metav1.Object`, ignore it.
		return o
	}
	a.SetManagedFields(nil)
	return o
}

// PrintObj copies the object and omits the managed fields from the copied object before printing it.
// Unstructured objects are copied only as far as needed to omit the field.
func (p *OmitManagedFieldsPrinter) PrintObj(obj runtime.Object, w io.Writer) error {
	switch o := obj.(type) {
	case nil:
		return p.Delegate.PrintObj(obj, w)
	case *unstructured.UnstructuredList:
		list := &unstructured.UnstructuredList{Object: o.Object, Items: make([]unstructured.Unstructured, len(o.Items))}
		for i := range o.Items {
			list.Items[i] = *withoutManagedFields(&o.Items[i])
		}
		return p.Delegate.PrintObj(list, w)
	case *unstructured.Unstructured:
		if !o.IsList() {
			return p.Delegate.PrintObj(withoutManagedFields(o), w)
		}
	}
	if meta.IsListType(obj) {
		obj = obj.DeepCopyObject()
		_ = meta.EachListItem(obj, func(item runtime.Object) error {
			omitManagedFields(item)
			return nil
		})
	} else if _, err := meta.Accessor(obj); err == nil {
		obj = omitManagedFields(obj.DeepCopyObject())
	}
	return p.Delegate.PrintObj(obj, w)
}

// withoutManagedFields returns u without metadata.managedFields. It clones only
// the maps it changes, so u is not modified.
func withoutManagedFields(u *unstructured.Unstructured) *unstructured.Unstructured {
	metadata, ok := u.Object["metadata"].(map[string]interface{})
	if !ok {
		return u
	}
	if _, ok := metadata["managedFields"]; !ok {
		return u
	}
	metadata = maps.Clone(metadata)
	delete(metadata, "managedFields")
	object := maps.Clone(u.Object)
	object["metadata"] = metadata
	return &unstructured.Unstructured{Object: object}
}
