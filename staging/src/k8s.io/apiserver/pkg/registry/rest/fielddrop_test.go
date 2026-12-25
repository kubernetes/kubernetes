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

package rest

import (
	"context"
	"fmt"
	"strings"
	"testing"

	v1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/operation"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/conversion"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/util/validation/field"
	genericapirequest "k8s.io/apiserver/pkg/endpoints/request"
	"k8s.io/apiserver/pkg/features"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
)

type testPod struct {
	metav1.TypeMeta
	metav1.ObjectMeta
	RestartPolicy string
}

func (testPod) GetObjectKind() schema.ObjectKind { return schema.EmptyObjectKind }
func (p testPod) DeepCopyObject() runtime.Object {
	out := p
	out.ObjectMeta = *p.ObjectMeta.DeepCopy()
	return &out
}

func addTestPodConversions(t *testing.T, scheme *runtime.Scheme, toVersioned, toInternal *int) {
	t.Helper()
	if err := scheme.AddConversionFunc(&testPod{}, &v1.Pod{}, func(a, b interface{}, _ conversion.Scope) error {
		if toVersioned != nil {
			*toVersioned++
		}
		in, out := a.(*testPod), b.(*v1.Pod)
		out.ObjectMeta = in.ObjectMeta
		out.Spec.RestartPolicy = v1.RestartPolicy(in.RestartPolicy)
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	if err := scheme.AddConversionFunc(&v1.Pod{}, &testPod{}, func(a, b interface{}, _ conversion.Scope) error {
		if toInternal != nil {
			*toInternal++
		}
		in, out := a.(*v1.Pod), b.(*testPod)
		out.ObjectMeta = in.ObjectMeta
		out.RestartPolicy = string(in.Spec.RestartPolicy)
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}

func registerPodGate(scheme *runtime.Scheme, gate string) {
	scheme.AddFeatureGateInUseFunc(&v1.Pod{}, []string{gate}, func(_ operation.Operation, oldObject interface{}) []string {
		if oldObject.(*v1.Pod).Spec.RestartPolicy != "" {
			return []string{gate}
		}
		return nil
	})
	scheme.AddDropFieldFuncs(&v1.Pod{}, []string{gate}, func(op operation.Operation, object interface{}) bool {
		obj := object.(*v1.Pod)
		if inUse, defined := op.HasInUse(gate); defined && !inUse && obj.Spec.RestartPolicy != "" {
			obj.Spec.RestartPolicy = ""
			return true
		}
		return false
	})
}

func newPodFeatureGateScheme(t *testing.T, gate string) *runtime.Scheme {
	t.Helper()
	internalGV := schema.GroupVersion{Group: "", Version: runtime.APIVersionInternal}
	v1GV := schema.GroupVersion{Group: "", Version: "v1"}
	scheme := runtime.NewScheme()
	scheme.AddKnownTypeWithName(internalGV.WithKind("Pod"), &testPod{})
	scheme.AddKnownTypes(v1GV, &v1.Pod{})
	addTestPodConversions(t, scheme, nil, nil)
	registerPodGate(scheme, gate)
	return scheme
}

func TestFeatureGateOptionsAndDrop(t *testing.T) {
	internalGV := schema.GroupVersion{Group: "", Version: runtime.APIVersionInternal}
	v1GV := schema.GroupVersion{Group: "", Version: "v1"}
	gate := string(features.ManifestBasedAdmissionControlConfig)

	ctx := genericapirequest.WithRequestInfo(context.Background(), &genericapirequest.RequestInfo{APIGroup: "", APIVersion: "v1"})

	run := func(t *testing.T, gateOn bool, old *testPod) *testPod {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ManifestBasedAdmissionControlConfig, gateOn)
		dropper := DeclarativeFieldDropper{Scheme: newPodFeatureGateScheme(t, gate)}
		obj := &testPod{RestartPolicy: "Always"}
		var oldObj runtime.Object
		opType := operation.Create
		if old != nil {
			oldObj = old
			opType = operation.Update
		}
		if err := dropper.DropFieldsDeclaratively(ctx, obj, oldObj, opType, DeclarativeValidationConfig{}); err != nil {
			t.Fatal(err)
		}
		return obj
	}

	t.Run("gate off, not in use: option absent, field dropped", func(t *testing.T) {
		if got := run(t, false, nil); got.RestartPolicy != "" {
			t.Fatalf("expected dropped, got %q", got.RestartPolicy)
		}
	})
	t.Run("gate on: option present, field kept", func(t *testing.T) {
		if got := run(t, true, nil); got.RestartPolicy != "Always" {
			t.Fatalf("expected kept, got %q", got.RestartPolicy)
		}
	})
	t.Run("gate off, in use: option true, field kept", func(t *testing.T) {
		if got := run(t, false, &testPod{RestartPolicy: "Always"}); got.RestartPolicy != "Always" {
			t.Fatalf("expected kept (in use), got %q", got.RestartPolicy)
		}
	})
	t.Run("gate off, old object does not use the gate: field dropped", func(t *testing.T) {
		if got := run(t, false, &testPod{}); got.RestartPolicy != "" {
			t.Fatalf("expected dropped, got %q", got.RestartPolicy)
		}
	})

	t.Run("explicit config option overrides feature gate", func(t *testing.T) {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ManifestBasedAdmissionControlConfig, true)
		dropper := DeclarativeFieldDropper{Scheme: newPodFeatureGateScheme(t, gate)}
		obj := &testPod{RestartPolicy: "Always"}
		if err := dropper.DropFieldsDeclaratively(ctx, obj, nil, operation.Create, DeclarativeValidationConfig{
			Options: map[string]bool{gate: false},
		}); err != nil {
			t.Fatal(err)
		}
		if obj.RestartPolicy != "" {
			t.Fatalf("expected dropped when config option explicitly false, got %q", obj.RestartPolicy)
		}
	})

	t.Run("explicit config option overrides in use", func(t *testing.T) {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ManifestBasedAdmissionControlConfig, false)
		dropper := DeclarativeFieldDropper{Scheme: newPodFeatureGateScheme(t, gate)}
		obj := &testPod{RestartPolicy: "Always"}
		if err := dropper.DropFieldsDeclaratively(ctx, obj, &testPod{RestartPolicy: "Always"}, operation.Update, DeclarativeValidationConfig{
			Options: map[string]bool{gate: false},
		}); err != nil {
			t.Fatal(err)
		}
		if obj.RestartPolicy != "" {
			t.Fatalf("expected dropped when config option explicitly false, got %q", obj.RestartPolicy)
		}
	})

	t.Run("obj already of request version's type: field dropped, other fields kept", func(t *testing.T) {
		dropper := DeclarativeFieldDropper{Scheme: newPodFeatureGateScheme(t, gate)}
		obj := &v1.Pod{
			ObjectMeta: metav1.ObjectMeta{Labels: map[string]string{"app": "web"}},
			Spec:       v1.PodSpec{RestartPolicy: v1.RestartPolicyAlways, Containers: []v1.Container{{Name: "app"}}},
		}
		if err := dropper.DropFieldsDeclaratively(ctx, obj, nil, operation.Create, DeclarativeValidationConfig{
			Options: map[string]bool{gate: false},
		}); err != nil {
			t.Fatal(err)
		}
		if obj.Spec.RestartPolicy != "" {
			t.Fatalf("expected dropped, got %q", obj.Spec.RestartPolicy)
		}
		if obj.Labels["app"] != "web" || len(obj.Spec.Containers) != 1 || obj.Spec.Containers[0].Name != "app" {
			t.Fatalf("expected other fields kept, got labels=%v containers=%v", obj.Labels, obj.Spec.Containers)
		}
	})

	t.Run("no drop-field info registered: no drop", func(t *testing.T) {
		scheme := runtime.NewScheme()
		scheme.AddKnownTypeWithName(internalGV.WithKind("Pod"), &testPod{})
		scheme.AddKnownTypes(v1GV, &v1.Pod{})
		dropper := DeclarativeFieldDropper{Scheme: scheme}
		obj := &testPod{RestartPolicy: "Always"}
		if err := dropper.DropFieldsDeclaratively(ctx, obj, nil, operation.Create, DeclarativeValidationConfig{}); err != nil {
			t.Fatal(err)
		}
		if obj.RestartPolicy != "Always" {
			t.Fatalf("expected no-op, got %q", obj.RestartPolicy)
		}
	})

	t.Run("nil scheme: no-op", func(t *testing.T) {
		obj := &testPod{RestartPolicy: "Always"}
		if err := (DeclarativeFieldDropper{}).DropFieldsDeclaratively(ctx, obj, nil, operation.Create, DeclarativeValidationConfig{}); err != nil {
			t.Fatal(err)
		}
		if obj.RestartPolicy != "Always" {
			t.Fatalf("expected no-op, got %q", obj.RestartPolicy)
		}
	})

	t.Run("injected feature gate is consulted instead of the default", func(t *testing.T) {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ManifestBasedAdmissionControlConfig, true)
		injected := utilfeature.DefaultFeatureGate.DeepCopy()
		if err := injected.SetFromMap(map[string]bool{gate: false}); err != nil {
			t.Fatal(err)
		}
		dropper := DeclarativeFieldDropper{Scheme: newPodFeatureGateScheme(t, gate), FeatureGate: injected}
		obj := &testPod{RestartPolicy: "Always"}
		if err := dropper.DropFieldsDeclaratively(ctx, obj, nil, operation.Create, DeclarativeValidationConfig{}); err != nil {
			t.Fatal(err)
		}
		if obj.RestartPolicy != "" {
			t.Fatalf("expected dropped per injected gate, got %q", obj.RestartPolicy)
		}
	})
}

func TestDropFieldsFailsClosed(t *testing.T) {
	gate := string(features.ManifestBasedAdmissionControlConfig)
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ManifestBasedAdmissionControlConfig, false)
	v1Ctx := genericapirequest.WithRequestInfo(context.Background(), &genericapirequest.RequestInfo{APIGroup: "", APIVersion: "v1"})

	t.Run("missing request info", func(t *testing.T) {
		dropper := DeclarativeFieldDropper{Scheme: newPodFeatureGateScheme(t, gate)}
		err := dropper.DropFieldsDeclaratively(context.Background(), &testPod{RestartPolicy: "Always"}, nil, operation.Create, DeclarativeValidationConfig{})
		if err == nil || !strings.Contains(err.Error(), "requestInfo") {
			t.Fatalf("got %v, want an error about the missing requestInfo", err)
		}
	})

	t.Run("unknown object type", func(t *testing.T) {
		dropper := DeclarativeFieldDropper{Scheme: newPodFeatureGateScheme(t, gate)}
		err := dropper.DropFieldsDeclaratively(v1Ctx, &v1.ConfigMap{}, nil, operation.Create, DeclarativeValidationConfig{})
		if err == nil {
			t.Fatal("got nil, want an error for a type the scheme does not know")
		}
	})

	t.Run("conversion to the request version fails", func(t *testing.T) {
		scheme := runtime.NewScheme()
		scheme.AddKnownTypeWithName(schema.GroupVersion{Version: runtime.APIVersionInternal}.WithKind("Pod"), &testPod{})
		scheme.AddKnownTypes(schema.GroupVersion{Version: "v1"}, &v1.Pod{})
		registerPodGate(scheme, gate)
		dropper := DeclarativeFieldDropper{Scheme: scheme}
		err := dropper.DropFieldsDeclaratively(v1Ctx, &testPod{RestartPolicy: "Always"}, nil, operation.Create, DeclarativeValidationConfig{})
		if err == nil {
			t.Fatal("got nil, want a conversion error")
		}
	})

	t.Run("BeforeCreate wraps the failure in an InternalError", func(t *testing.T) {
		scheme := newPodFeatureGateScheme(t, gate)
		strategy := dropOnlyStrategy{scheme: scheme, dropper: DeclarativeFieldDropper{Scheme: scheme}}
		ctx := genericapirequest.WithNamespace(context.Background(), metav1.NamespaceNone)
		obj := &testPod{ObjectMeta: metav1.ObjectMeta{Name: "p", UID: "u"}, RestartPolicy: "Always"}
		err := BeforeCreate(strategy, ctx, obj)
		if !apierrors.IsInternalError(err) {
			t.Fatalf("got %v, want an InternalError", err)
		}
	})

	t.Run("BeforeUpdate wraps the failure in an InternalError", func(t *testing.T) {
		scheme := newPodFeatureGateScheme(t, gate)
		strategy := dropOnlyStrategy{scheme: scheme, dropper: DeclarativeFieldDropper{Scheme: scheme}}
		ctx := genericapirequest.WithNamespace(context.Background(), metav1.NamespaceNone)
		obj := &testPod{ObjectMeta: metav1.ObjectMeta{Name: "p", UID: "u", ResourceVersion: "1"}, RestartPolicy: "Always"}
		old := &testPod{ObjectMeta: metav1.ObjectMeta{Name: "p", UID: "u", ResourceVersion: "1"}}
		err := BeforeUpdate(strategy, ctx, obj, old)
		if !apierrors.IsInternalError(err) {
			t.Fatalf("got %v, want an InternalError", err)
		}
	})
}

type stubCreateUpdate struct{}

func (stubCreateUpdate) NamespaceScoped() bool                                    { return false }
func (stubCreateUpdate) GenerateName(base string) string                          { return base }
func (stubCreateUpdate) PrepareForCreate(context.Context, runtime.Object)         {}
func (stubCreateUpdate) Validate(context.Context, runtime.Object) field.ErrorList { return nil }
func (stubCreateUpdate) WarningsOnCreate(context.Context, runtime.Object) []string {
	return nil
}
func (stubCreateUpdate) Canonicalize(runtime.Object)                                      {}
func (stubCreateUpdate) AllowCreateOnUpdate(context.Context) bool                         { return false }
func (stubCreateUpdate) PrepareForUpdate(context.Context, runtime.Object, runtime.Object) {}
func (stubCreateUpdate) ValidateUpdate(context.Context, runtime.Object, runtime.Object) field.ErrorList {
	return nil
}
func (stubCreateUpdate) WarningsOnUpdate(context.Context, runtime.Object, runtime.Object) []string {
	return nil
}
func (stubCreateUpdate) AllowUnconditionalUpdate(context.Context) bool { return true }

type dropOnlyStrategy struct {
	stubCreateUpdate
	scheme  *runtime.Scheme
	dropper DeclarativeFieldDropper
}

func (s dropOnlyStrategy) ObjectKinds(obj runtime.Object) ([]schema.GroupVersionKind, bool, error) {
	return s.scheme.ObjectKinds(obj)
}
func (s dropOnlyStrategy) Recognizes(gvk schema.GroupVersionKind) bool {
	return s.scheme.Recognizes(gvk)
}
func (s dropOnlyStrategy) DropFieldsDeclaratively(ctx context.Context, obj, oldObj runtime.Object, opType operation.Type, config DeclarativeValidationConfig) error {
	return s.dropper.DropFieldsDeclaratively(ctx, obj, oldObj, opType, config)
}

type fullStrategy struct {
	stubCreateUpdate
	DeclarativeValidation
	dropper DeclarativeFieldDropper
}

func (s fullStrategy) DropFieldsDeclaratively(ctx context.Context, obj, oldObj runtime.Object, opType operation.Type, config DeclarativeValidationConfig) error {
	return s.dropper.DropFieldsDeclaratively(ctx, obj, oldObj, opType, config)
}

var (
	_ RESTCreateStrategy            = dropOnlyStrategy{}
	_ RESTUpdateStrategy            = dropOnlyStrategy{}
	_ DeclarativeDropFieldsStrategy = dropOnlyStrategy{}
	_ RESTCreateStrategy            = fullStrategy{}
	_ DeclarativeValidationStrategy = fullStrategy{}
	_ DeclarativeDropFieldsStrategy = fullStrategy{}
)

func TestBeforeCreateUpdateDropWithoutValidation(t *testing.T) {
	gate := string(features.ManifestBasedAdmissionControlConfig)
	scheme := newPodFeatureGateScheme(t, gate)
	strategy := dropOnlyStrategy{scheme: scheme, dropper: DeclarativeFieldDropper{Scheme: scheme}}

	if _, ok := interface{}(strategy).(DeclarativeDropFieldsStrategy); !ok {
		t.Fatal("dropOnlyStrategy must implement DeclarativeDropFieldsStrategy")
	}
	if _, ok := interface{}(strategy).(DeclarativeValidationStrategy); ok {
		t.Fatal("dropOnlyStrategy must NOT implement DeclarativeValidationStrategy")
	}

	ctx := genericapirequest.WithRequestInfo(context.Background(), &genericapirequest.RequestInfo{APIGroup: "", APIVersion: "v1"})
	ctx = genericapirequest.WithNamespace(ctx, metav1.NamespaceNone)
	newPod := func() *testPod {
		return &testPod{ObjectMeta: metav1.ObjectMeta{Name: "testpod", UID: "uid-1"}, RestartPolicy: "Always"}
	}

	t.Run("create gate on keeps field", func(t *testing.T) {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ManifestBasedAdmissionControlConfig, true)
		obj := newPod()
		if err := BeforeCreate(strategy, ctx, obj); err != nil {
			t.Fatal(err)
		}
		if obj.RestartPolicy != "Always" {
			t.Fatalf("RestartPolicy = %q, want kept", obj.RestartPolicy)
		}
	})
	t.Run("create gate off drops field", func(t *testing.T) {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ManifestBasedAdmissionControlConfig, false)
		obj := newPod()
		if err := BeforeCreate(strategy, ctx, obj); err != nil {
			t.Fatal(err)
		}
		if obj.RestartPolicy != "" {
			t.Fatalf("RestartPolicy = %q, want dropped", obj.RestartPolicy)
		}
	})
	t.Run("update gate off, not in use, drops field", func(t *testing.T) {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ManifestBasedAdmissionControlConfig, false)
		obj, old := newPod(), newPod()
		obj.ResourceVersion, old.ResourceVersion = "1", "1"
		old.RestartPolicy = ""
		if err := BeforeUpdate(strategy, ctx, obj, old); err != nil {
			t.Fatal(err)
		}
		if obj.RestartPolicy != "" {
			t.Fatalf("RestartPolicy = %q, want dropped", obj.RestartPolicy)
		}
	})
	t.Run("update gate off, in use, keeps field", func(t *testing.T) {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ManifestBasedAdmissionControlConfig, false)
		obj, old := newPod(), newPod()
		obj.ResourceVersion, old.ResourceVersion = "1", "1"
		if err := BeforeUpdate(strategy, ctx, obj, old); err != nil {
			t.Fatal(err)
		}
		if obj.RestartPolicy != "Always" {
			t.Fatalf("RestartPolicy = %q, want kept (in use)", obj.RestartPolicy)
		}
	})
}

func TestDropIndependentOfDeclarativeValidationGate(t *testing.T) {
	gate := string(features.ManifestBasedAdmissionControlConfig)
	scheme := newPodFeatureGateScheme(t, gate)
	strategy := fullStrategy{DeclarativeValidation: DeclarativeValidation{Scheme: scheme}, dropper: DeclarativeFieldDropper{Scheme: scheme}}

	ctx := genericapirequest.WithRequestInfo(context.Background(), &genericapirequest.RequestInfo{APIGroup: "", APIVersion: "v1"})
	ctx = genericapirequest.WithNamespace(ctx, metav1.NamespaceNone)
	newPod := func() *testPod {
		return &testPod{ObjectMeta: metav1.ObjectMeta{Name: "testpod", UID: "uid-1"}, RestartPolicy: "Always"}
	}

	for _, betaOn := range []bool{false, true} {
		t.Run(fmt.Sprintf("declarativeValidationBeta=%v: field gate off drops", betaOn), func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DeclarativeValidationBeta, betaOn)
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ManifestBasedAdmissionControlConfig, false)
			obj := newPod()
			if err := BeforeCreate(strategy, ctx, obj); err != nil {
				t.Fatal(err)
			}
			if obj.RestartPolicy != "" {
				t.Fatalf("RestartPolicy = %q, want dropped regardless of DeclarativeValidationBeta=%v", obj.RestartPolicy, betaOn)
			}
		})
		t.Run(fmt.Sprintf("declarativeValidationBeta=%v: field gate on keeps", betaOn), func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DeclarativeValidationBeta, betaOn)
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ManifestBasedAdmissionControlConfig, true)
			obj := newPod()
			if err := BeforeCreate(strategy, ctx, obj); err != nil {
				t.Fatal(err)
			}
			if obj.RestartPolicy != "Always" {
				t.Fatalf("RestartPolicy = %q, want kept regardless of DeclarativeValidationBeta=%v", obj.RestartPolicy, betaOn)
			}
		})
	}
}

func TestDropFieldsConversionCountsAndSharedOld(t *testing.T) {
	internalGV := schema.GroupVersion{Group: "", Version: runtime.APIVersionInternal}
	v1GV := schema.GroupVersion{Group: "", Version: "v1"}
	gate := string(features.ManifestBasedAdmissionControlConfig)

	newCountedScheme := func(t *testing.T, toVersioned, toInternal *int, validatedRestartPolicy *v1.RestartPolicy, validatedUID *string) *runtime.Scheme {
		t.Helper()
		scheme := runtime.NewScheme()
		scheme.AddKnownTypeWithName(internalGV.WithKind("Pod"), &testPod{})
		scheme.AddKnownTypes(v1GV, &v1.Pod{})
		addTestPodConversions(t, scheme, toVersioned, toInternal)
		registerPodGate(scheme, gate)
		scheme.AddValidationFunc((*v1.Pod)(nil), func(_ context.Context, _ operation.Operation, object, _ interface{}) field.ErrorList {
			pod := object.(*v1.Pod)
			if validatedRestartPolicy != nil {
				*validatedRestartPolicy = pod.Spec.RestartPolicy
			}
			if validatedUID != nil {
				*validatedUID = string(pod.UID)
			}
			return nil
		})
		return scheme
	}

	ctx := genericapirequest.WithRequestInfo(context.Background(), &genericapirequest.RequestInfo{APIGroup: "", APIVersion: "v1"})
	ctx = genericapirequest.WithNamespace(ctx, metav1.NamespaceNone)

	t.Run("create gate on: converts obj for drop and DV, zero back-convert", func(t *testing.T) {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ManifestBasedAdmissionControlConfig, true)
		var toVersioned, toInternal int
		var validatedPolicy v1.RestartPolicy
		scheme := newCountedScheme(t, &toVersioned, &toInternal, &validatedPolicy, nil)
		strategy := fullStrategy{DeclarativeValidation: DeclarativeValidation{Scheme: scheme}, dropper: DeclarativeFieldDropper{Scheme: scheme}}
		obj := &testPod{ObjectMeta: metav1.ObjectMeta{Name: "p", UID: "uid-1"}, RestartPolicy: "Always"}
		if err := BeforeCreate(strategy, ctx, obj); err != nil {
			t.Fatal(err)
		}
		if toVersioned != 2 || toInternal != 0 {
			t.Fatalf("conversions got toVersioned=%d toInternal=%d, want 2/0", toVersioned, toInternal)
		}
		if obj.RestartPolicy != "Always" || validatedPolicy != "Always" {
			t.Fatalf("got obj=%q validated=%q, want Always", obj.RestartPolicy, validatedPolicy)
		}
	})

	t.Run("create gate off, field unset: converts obj for drop and DV, zero back-convert", func(t *testing.T) {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ManifestBasedAdmissionControlConfig, false)
		var toVersioned, toInternal int
		scheme := newCountedScheme(t, &toVersioned, &toInternal, nil, nil)
		strategy := fullStrategy{DeclarativeValidation: DeclarativeValidation{Scheme: scheme}, dropper: DeclarativeFieldDropper{Scheme: scheme}}
		obj := &testPod{ObjectMeta: metav1.ObjectMeta{Name: "p", UID: "uid-1"}}
		if err := BeforeCreate(strategy, ctx, obj); err != nil {
			t.Fatal(err)
		}
		if toVersioned != 2 || toInternal != 0 {
			t.Fatalf("conversions got toVersioned=%d toInternal=%d, want 2/0", toVersioned, toInternal)
		}
	})

	t.Run("create gate off, field dropped: one back-convert plus the check conversion", func(t *testing.T) {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ManifestBasedAdmissionControlConfig, false)
		var toVersioned, toInternal int
		var validatedPolicy v1.RestartPolicy
		scheme := newCountedScheme(t, &toVersioned, &toInternal, &validatedPolicy, nil)
		strategy := fullStrategy{DeclarativeValidation: DeclarativeValidation{Scheme: scheme}, dropper: DeclarativeFieldDropper{Scheme: scheme}}
		obj := &testPod{ObjectMeta: metav1.ObjectMeta{Name: "p", UID: "uid-1"}, RestartPolicy: "Always"}
		if err := BeforeCreate(strategy, ctx, obj); err != nil {
			t.Fatal(err)
		}
		if toVersioned != 3 || toInternal != 1 {
			t.Fatalf("conversions got toVersioned=%d toInternal=%d, want 3/1", toVersioned, toInternal)
		}
		if obj.RestartPolicy != "" || validatedPolicy != "" {
			t.Fatalf("got obj=%q validated=%q, want empty", obj.RestartPolicy, validatedPolicy)
		}
	})

	t.Run("update gate off, in use: converts obj twice and old once, zero back-convert, preserves UID fixup", func(t *testing.T) {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ManifestBasedAdmissionControlConfig, false)
		var toVersioned, toInternal int
		var validatedPolicy v1.RestartPolicy
		var validatedUID string
		scheme := newCountedScheme(t, &toVersioned, &toInternal, &validatedPolicy, &validatedUID)
		strategy := fullStrategy{DeclarativeValidation: DeclarativeValidation{Scheme: scheme}, dropper: DeclarativeFieldDropper{Scheme: scheme}}
		obj := &testPod{ObjectMeta: metav1.ObjectMeta{Name: "p", ResourceVersion: "1"}, RestartPolicy: "Always"}
		old := &testPod{ObjectMeta: metav1.ObjectMeta{Name: "p", UID: "uid-old", ResourceVersion: "1"}, RestartPolicy: "Always"}
		if err := BeforeUpdate(strategy, ctx, obj, old); err != nil {
			t.Fatal(err)
		}
		if toVersioned != 3 || toInternal != 0 {
			t.Fatalf("conversions got toVersioned=%d toInternal=%d, want 3/0", toVersioned, toInternal)
		}
		if validatedUID != "uid-old" || obj.UID != "uid-old" {
			t.Fatalf("UID got obj=%q validated=%q, want uid-old", obj.UID, validatedUID)
		}
		if obj.RestartPolicy != "Always" || validatedPolicy != "Always" {
			t.Fatalf("got obj=%q validated=%q, want Always", obj.RestartPolicy, validatedPolicy)
		}
	})

	t.Run("update gate off, field dropped: old once, one back-convert plus the check conversion", func(t *testing.T) {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ManifestBasedAdmissionControlConfig, false)
		var toVersioned, toInternal int
		var validatedPolicy v1.RestartPolicy
		scheme := newCountedScheme(t, &toVersioned, &toInternal, &validatedPolicy, nil)
		strategy := fullStrategy{DeclarativeValidation: DeclarativeValidation{Scheme: scheme}, dropper: DeclarativeFieldDropper{Scheme: scheme}}
		obj := &testPod{ObjectMeta: metav1.ObjectMeta{Name: "p", UID: "uid-1", ResourceVersion: "1"}, RestartPolicy: "Always"}
		old := &testPod{ObjectMeta: metav1.ObjectMeta{Name: "p", UID: "uid-1", ResourceVersion: "1"}}
		if err := BeforeUpdate(strategy, ctx, obj, old); err != nil {
			t.Fatal(err)
		}
		if toVersioned != 4 || toInternal != 1 {
			t.Fatalf("conversions got toVersioned=%d toInternal=%d, want 4/1", toVersioned, toInternal)
		}
		if obj.RestartPolicy != "" || validatedPolicy != "" {
			t.Fatalf("got obj=%q validated=%q, want empty", obj.RestartPolicy, validatedPolicy)
		}
	})
}

func TestResolvedOptionsSharedBetweenDropAndValidation(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ManifestBasedAdmissionControlConfig, false)
	gate := string(features.ManifestBasedAdmissionControlConfig)
	internalGV := schema.GroupVersion{Group: "", Version: runtime.APIVersionInternal}
	v1GV := schema.GroupVersion{Group: "", Version: "v1"}

	inUseCalls := 0
	var validatedOptions, validatedInUse map[string]bool
	scheme := runtime.NewScheme()
	scheme.AddKnownTypeWithName(internalGV.WithKind("Pod"), &testPod{})
	scheme.AddKnownTypes(v1GV, &v1.Pod{})
	addTestPodConversions(t, scheme, nil, nil)
	scheme.AddFeatureGateInUseFunc(&v1.Pod{}, []string{gate}, func(_ operation.Operation, oldObject interface{}) []string {
		inUseCalls++
		if oldObject.(*v1.Pod).Spec.RestartPolicy != "" {
			return []string{gate}
		}
		return nil
	})
	scheme.AddDropFieldFuncs(&v1.Pod{}, []string{gate}, func(operation.Operation, interface{}) bool { return false })
	scheme.AddValidationFunc((*v1.Pod)(nil), func(_ context.Context, op operation.Operation, _, _ interface{}) field.ErrorList {
		validatedOptions = op.Options
		validatedInUse = op.InUse
		return nil
	})
	strategy := fullStrategy{DeclarativeValidation: DeclarativeValidation{Scheme: scheme}, dropper: DeclarativeFieldDropper{Scheme: scheme}}

	ctx := genericapirequest.WithRequestInfo(context.Background(), &genericapirequest.RequestInfo{APIGroup: "", APIVersion: "v1"})
	ctx = genericapirequest.WithNamespace(ctx, metav1.NamespaceNone)
	obj := &testPod{ObjectMeta: metav1.ObjectMeta{Name: "p", UID: "u", ResourceVersion: "1"}, RestartPolicy: "Never"}
	old := &testPod{ObjectMeta: metav1.ObjectMeta{Name: "p", UID: "u", ResourceVersion: "1"}, RestartPolicy: "Always"}
	if err := BeforeUpdate(strategy, ctx, obj, old); err != nil {
		t.Fatal(err)
	}
	if inUseCalls != 1 {
		t.Fatalf("in-use function ran %d times, want 1", inUseCalls)
	}
	if validatedOptions[gate] {
		t.Fatalf("validation ran with options %v, want raw %s=false", validatedOptions, gate)
	}
	if !validatedInUse[gate] {
		t.Fatalf("validation ran with inUse %v, want %s=true from in-use detection", validatedInUse, gate)
	}
}

type prepareOrderStrategy struct {
	fullStrategy
}

func (prepareOrderStrategy) PrepareForCreate(_ context.Context, obj runtime.Object) {
	p := obj.(*testPod)
	if p.RestartPolicy != "" {
		p.Generation++
	}
	if p.Labels == nil {
		p.Labels = map[string]string{}
	}
	p.Labels["prepared"] = "true"
}

func (prepareOrderStrategy) PrepareForUpdate(_ context.Context, obj, old runtime.Object) {
	p := obj.(*testPod)
	oldPod := old.(*testPod)
	p.DeletionTimestamp = nil
	if p.RestartPolicy != oldPod.RestartPolicy {
		p.Generation++
	}
	if p.Labels == nil {
		p.Labels = map[string]string{}
	}
	p.Labels["prepared"] = "true"
}

func TestDropBeforePrepareAndValidationSeesPrepareMutations(t *testing.T) {
	internalGV := schema.GroupVersion{Group: "", Version: runtime.APIVersionInternal}
	v1GV := schema.GroupVersion{Group: "", Version: "v1"}
	gate := string(features.ManifestBasedAdmissionControlConfig)

	newScheme := func(t *testing.T, validatedGeneration *int64, validatedPrepared *string, validatedUID *string, validatedDeletion *bool) *runtime.Scheme {
		t.Helper()
		scheme := runtime.NewScheme()
		scheme.AddKnownTypeWithName(internalGV.WithKind("Pod"), &testPod{})
		scheme.AddKnownTypes(v1GV, &v1.Pod{})
		addTestPodConversions(t, scheme, nil, nil)
		registerPodGate(scheme, gate)
		scheme.AddValidationFunc((*v1.Pod)(nil), func(_ context.Context, _ operation.Operation, object, _ interface{}) field.ErrorList {
			pod := object.(*v1.Pod)
			if validatedGeneration != nil {
				*validatedGeneration = pod.Generation
			}
			if validatedPrepared != nil {
				*validatedPrepared = pod.Labels["prepared"]
			}
			if validatedUID != nil {
				*validatedUID = string(pod.UID)
			}
			if validatedDeletion != nil {
				*validatedDeletion = !pod.DeletionTimestamp.IsZero()
			}
			return nil
		})
		return scheme
	}

	ctx := genericapirequest.WithRequestInfo(context.Background(), &genericapirequest.RequestInfo{APIGroup: "", APIVersion: "v1"})
	ctx = genericapirequest.WithNamespace(ctx, metav1.NamespaceNone)

	t.Run("BeforeCreate drops disabled field before PrepareForCreate and DV sees PrepareForCreate mutations", func(t *testing.T) {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ManifestBasedAdmissionControlConfig, false)
		var validatedGen int64
		var validatedPrepared string
		scheme := newScheme(t, &validatedGen, &validatedPrepared, nil, nil)
		strategy := prepareOrderStrategy{fullStrategy{DeclarativeValidation: DeclarativeValidation{Scheme: scheme}, dropper: DeclarativeFieldDropper{Scheme: scheme}}}
		obj := &testPod{ObjectMeta: metav1.ObjectMeta{Name: "p", UID: "uid-1"}, RestartPolicy: "Always"}
		if err := BeforeCreate(strategy, ctx, obj); err != nil {
			t.Fatal(err)
		}
		if obj.RestartPolicy != "" {
			t.Fatalf("RestartPolicy = %q, want empty", obj.RestartPolicy)
		}
		if obj.Generation != 0 || validatedGen != 0 {
			t.Fatalf("Generation got obj=%d validated=%d, want 0 (PrepareForCreate ran after drop)", obj.Generation, validatedGen)
		}
		if validatedPrepared != "true" {
			t.Fatalf("validated prepared label = %q, want true", validatedPrepared)
		}
	})

	t.Run("BeforeUpdate drops disabled field before PrepareForUpdate, keeps UID and DeletionTimestamp fixups, and DV sees PrepareForUpdate mutations", func(t *testing.T) {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ManifestBasedAdmissionControlConfig, false)
		var validatedGen int64
		var validatedPrepared, validatedUID string
		var validatedDeletion bool
		deletionTime := metav1.Now()
		scheme := newScheme(t, &validatedGen, &validatedPrepared, &validatedUID, &validatedDeletion)
		strategy := prepareOrderStrategy{fullStrategy{DeclarativeValidation: DeclarativeValidation{Scheme: scheme}, dropper: DeclarativeFieldDropper{Scheme: scheme}}}
		obj := &testPod{ObjectMeta: metav1.ObjectMeta{Name: "p", ResourceVersion: "1", Generation: 1}, RestartPolicy: "Always"}
		old := &testPod{ObjectMeta: metav1.ObjectMeta{Name: "p", UID: "uid-old", ResourceVersion: "1", Generation: 1, DeletionTimestamp: &deletionTime}}
		if err := BeforeUpdate(strategy, ctx, obj, old); err != nil {
			t.Fatal(err)
		}
		if obj.RestartPolicy != "" {
			t.Fatalf("RestartPolicy = %q, want empty", obj.RestartPolicy)
		}
		if obj.Generation != 1 || validatedGen != 1 {
			t.Fatalf("Generation got obj=%d validated=%d, want 1 (no spurious bump after drop)", obj.Generation, validatedGen)
		}
		if obj.UID != "uid-old" || validatedUID != "uid-old" {
			t.Fatalf("UID got obj=%q validated=%q, want uid-old", obj.UID, validatedUID)
		}
		if obj.DeletionTimestamp.IsZero() || !validatedDeletion {
			t.Fatalf("DeletionTimestamp lost: obj=%v validated=%v", obj.DeletionTimestamp, validatedDeletion)
		}
		if validatedPrepared != "true" {
			t.Fatalf("validated prepared label = %q, want true", validatedPrepared)
		}
	})

	t.Run("BeforeUpdate with gate on keeps field and DV sees PrepareForUpdate Generation bump", func(t *testing.T) {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ManifestBasedAdmissionControlConfig, true)
		var validatedGen int64
		var validatedPrepared string
		scheme := newScheme(t, &validatedGen, &validatedPrepared, nil, nil)
		strategy := prepareOrderStrategy{fullStrategy{DeclarativeValidation: DeclarativeValidation{Scheme: scheme}, dropper: DeclarativeFieldDropper{Scheme: scheme}}}
		obj := &testPod{ObjectMeta: metav1.ObjectMeta{Name: "p", UID: "uid-1", ResourceVersion: "1", Generation: 1}, RestartPolicy: "Always"}
		old := &testPod{ObjectMeta: metav1.ObjectMeta{Name: "p", UID: "uid-1", ResourceVersion: "1", Generation: 1}}
		if err := BeforeUpdate(strategy, ctx, obj, old); err != nil {
			t.Fatal(err)
		}
		if obj.RestartPolicy != "Always" {
			t.Fatalf("RestartPolicy = %q, want Always", obj.RestartPolicy)
		}
		if obj.Generation != 2 || validatedGen != 2 {
			t.Fatalf("Generation got obj=%d validated=%d, want 2 (DV must see PrepareForUpdate mutation)", obj.Generation, validatedGen)
		}
		if validatedPrepared != "true" {
			t.Fatalf("validated prepared label = %q, want true", validatedPrepared)
		}
	})
}
