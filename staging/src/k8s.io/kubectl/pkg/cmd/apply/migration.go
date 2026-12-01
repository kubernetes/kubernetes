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

package apply

import (
	"errors"
	"fmt"
	"slices"

	"sigs.k8s.io/structured-merge-diff/v7/fieldpath"

	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured/unstructuredscheme"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/util/managedfields"
	"k8s.io/cli-runtime/pkg/resource"
	"k8s.io/client-go/openapi3"
	"k8s.io/client-go/util/csaupgrade"
)

// PreviewMigration returns the object that a server-side apply of applied by
// fieldManager produces after kubectl migrates the client-side apply managers
// of obj. It returns obj if no migration is needed, and an error if the result
// cannot be computed locally, such as when managed fields are recorded at
// another version.
//
// obj must be the dry-run result of the apply. A dry run does not persist the
// migration, so the migration and the second apply run locally, and the
// result is sent as a dry-run update so that the server defaults and
// validates it. The update is a dry run even if helper is not.
func PreviewMigration(helper *resource.Helper, root openapi3.RootAndResources, obj runtime.Object, applied []byte, fieldManager string, force bool) (runtime.Object, error) {
	accessor, err := meta.Accessor(obj)
	if err != nil {
		return nil, err
	}
	managed := accessor.GetManagedFields()
	csaManagers := findCSAManagers(managed)
	if len(csaManagers) == 0 {
		return obj, nil
	}
	gvk := obj.GetObjectKind().GroupVersionKind()
	gv := gvk.GroupVersion()
	// The local merge cannot convert versions and would drop these managers.
	for _, entry := range managed {
		if entry.APIVersion != gv.String() {
			return nil, fmt.Errorf("managed fields recorded at %s cannot be converted to %s locally", entry.APIVersion, gv)
		}
	}
	if root == nil {
		return nil, errors.New("OpenAPI V3 is not available")
	}
	schemas, err := root.SchemasForGV(gv)
	if err != nil {
		return nil, err
	}
	tc, err := managedfields.NewTypeConverter(schemas, false)
	if err != nil {
		return nil, err
	}
	patch := &unstructured.Unstructured{}
	if err := patch.UnmarshalJSON(applied); err != nil {
		return nil, err
	}
	ignored, err := ignoredFields(tc, patch, managed, fieldManager, gv)
	if err != nil {
		return nil, err
	}
	fm, err := managedfields.NewDefaultCRDFieldManager(tc, unstructuredConvertor{}, unstructuredDefaulter{},
		unstructuredscheme.NewUnstructuredCreator(), gvk, gv, "", ignored)
	if err != nil {
		return nil, err
	}

	// Same steps as a real apply: saveLastApplyAnnotationIfNecessary,
	// migrateToSSAIfNecessary and the second apply.
	live := obj.DeepCopyObject()
	if fieldManager == fieldManagerServerSideApply {
		annotation, err := lastAppliedAnnotationObject(live, gvk)
		if err != nil {
			return nil, err
		}
		if annotation != nil {
			if live, err = fm.Apply(live, annotation, fieldManagerLastAppliedAnnotation, false); err != nil {
				return nil, fmt.Errorf("local apply: %w", err)
			}
		}
	}
	if err := csaupgrade.UpgradeManagedFields(live, csaManagers, fieldManager); err != nil {
		return nil, err
	}
	predicted, err := fm.Apply(live, patch, fieldManager, force)
	if err != nil {
		return nil, fmt.Errorf("local apply: %w", err)
	}
	predictedAccessor, err := meta.Accessor(predicted)
	if err != nil {
		return nil, err
	}

	// predicted keeps the resourceVersion of obj, so the update fails if the
	// object has changed since the apply.
	helperCopy := *helper
	result, err := helperCopy.DryRun(true).Replace(accessor.GetNamespace(), accessor.GetName(), false, predicted)
	if err != nil {
		return nil, fmt.Errorf("dry-run update: %w", err)
	}
	// The update records its own manager. Show the managed fields of the apply.
	resultAccessor, err := meta.Accessor(result)
	if err != nil {
		return nil, err
	}
	resultAccessor.SetManagedFields(predictedAccessor.GetManagedFields())
	return result, nil
}

// ignoredFields returns a filter for the fields of patch that the server left
// out of the managed fields of manager in the dry-run apply, such as status of
// a resource with a status subresource, so that the local apply ignores them
// as well. Fields that are never recorded, such as metadata.name, are filtered
// too, which has no effect.
func ignoredFields(tc managedfields.TypeConverter, patch runtime.Object, managed []metav1.ManagedFieldsEntry, manager string, gv schema.GroupVersion) (map[fieldpath.APIVersion]fieldpath.Filter, error) {
	i := slices.IndexFunc(managed, func(entry metav1.ManagedFieldsEntry) bool {
		return entry.Manager == manager && entry.Operation == metav1.ManagedFieldsOperationApply && entry.Subresource == ""
	})
	// No entry means that the server recorded no field of patch for manager.
	owned := &fieldpath.Set{}
	if i >= 0 && managed[i].FieldsV1 != nil {
		if err := owned.FromJSON(managed[i].FieldsV1.GetRawReader()); err != nil {
			return nil, err
		}
	}
	typed, err := tc.ObjectToTyped(patch)
	if err != nil {
		return nil, err
	}
	set, err := typed.ToFieldSet()
	if err != nil {
		return nil, err
	}
	return map[fieldpath.APIVersion]fieldpath.Filter{
		fieldpath.APIVersion(gv.String()): fieldpath.NewExcludeSetFilter(set.Difference(owned)),
	}, nil
}

// unstructuredConvertor only converts unstructured objects to their own
// version.
type unstructuredConvertor struct{}

func (unstructuredConvertor) Convert(in, out, context interface{}) error {
	return errors.New("conversion is not supported")
}

func (unstructuredConvertor) ConvertToVersion(in runtime.Object, target runtime.GroupVersioner) (runtime.Object, error) {
	gvk := in.GetObjectKind().GroupVersionKind()
	if kind, ok := target.KindForGroupVersionKinds([]schema.GroupVersionKind{gvk}); ok && kind == gvk {
		return in, nil
	}
	return nil, runtime.NewNotRegisteredGVKErrForTarget("unstructured", gvk, target)
}

func (unstructuredConvertor) ConvertFieldLabel(gvk schema.GroupVersionKind, label, value string) (string, string, error) {
	return label, value, nil
}

// unstructuredDefaulter does nothing; the server defaults the result.
type unstructuredDefaulter struct{}

func (unstructuredDefaulter) Default(runtime.Object) {}
