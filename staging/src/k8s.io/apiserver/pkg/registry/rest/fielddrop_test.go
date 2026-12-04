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
	"testing"

	v1 "k8s.io/api/core/v1"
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

// TestFeatureGateOptionsAndDrop verifies the convert -> drop -> write-back
// flow.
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
		dropper.DropFieldsDeclaratively(ctx, obj, oldObj, opType, DeclarativeValidationConfig{})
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
	t.Run("gate off, in use: preserved, field kept", func(t *testing.T) {
		if got := run(t, false, &testPod{RestartPolicy: "Always"}); got.RestartPolicy != "Always" {
			t.Fatalf("expected kept (in use), got %q", got.RestartPolicy)
		}
	})

	t.Run("explicit config option overrides feature gate", func(t *testing.T) {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ManifestBasedAdmissionControlConfig, true)
		dropper := DeclarativeFieldDropper{Scheme: newPodFeatureGateScheme(t, gate)}
		obj := &testPod{RestartPolicy: "Always"}
		dropper.DropFieldsDeclaratively(ctx, obj, nil, operation.Create, DeclarativeValidationConfig{
			Options: map[string]bool{gate: false},
		})
		if obj.RestartPolicy != "" {
			t.Fatalf("expected dropped when config option explicitly false, got %q", obj.RestartPolicy)
		}
	})

	// When obj's Go type is registered for the request version,
	// UnsafeConvertToVersion returns obj itself. Converting obj back into itself
	// would wipe its labels and containers.
	t.Run("obj already of request version's type: field dropped, other fields kept", func(t *testing.T) {
		dropper := DeclarativeFieldDropper{Scheme: newPodFeatureGateScheme(t, gate)}
		obj := &v1.Pod{
			ObjectMeta: metav1.ObjectMeta{Labels: map[string]string{"app": "web"}},
			Spec:       v1.PodSpec{RestartPolicy: v1.RestartPolicyAlways, Containers: []v1.Container{{Name: "app"}}},
		}
		dropper.DropFieldsDeclaratively(ctx, obj, nil, operation.Create, DeclarativeValidationConfig{
			Options: map[string]bool{gate: false},
		})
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
		dropper.DropFieldsDeclaratively(ctx, obj, nil, operation.Create, DeclarativeValidationConfig{})
		if obj.RestartPolicy != "Always" {
			t.Fatalf("expected no-op, got %q", obj.RestartPolicy)
		}
	})
}

func newPodFeatureGateScheme(t *testing.T, gate string) *runtime.Scheme {
	t.Helper()
	internalGV := schema.GroupVersion{Group: "", Version: runtime.APIVersionInternal}
	v1GV := schema.GroupVersion{Group: "", Version: "v1"}
	scheme := runtime.NewScheme()
	scheme.AddKnownTypeWithName(internalGV.WithKind("Pod"), &testPod{})
	scheme.AddKnownTypes(v1GV, &v1.Pod{})
	if err := scheme.AddConversionFunc(&testPod{}, &v1.Pod{}, func(a, b interface{}, scope conversion.Scope) error {
		in, out := a.(*testPod), b.(*v1.Pod)
		out.ObjectMeta = in.ObjectMeta
		out.Spec.RestartPolicy = v1.RestartPolicy(in.RestartPolicy)
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	if err := scheme.AddConversionFunc(&v1.Pod{}, &testPod{}, func(a, b interface{}, scope conversion.Scope) error {
		in, out := a.(*v1.Pod), b.(*testPod)
		out.ObjectMeta = in.ObjectMeta
		out.RestartPolicy = string(in.Spec.RestartPolicy)
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	scheme.AddDropFieldFuncs(&v1.Pod{},
		[]string{gate},
		func(op operation.Operation, object, oldObject interface{}) {
			obj := object.(*v1.Pod)
			oldObj, _ := oldObject.(*v1.Pod)
			if on, defined := op.HasOption(gate); defined && !on && (oldObj == nil || oldObj.Spec.RestartPolicy == "") {
				obj.Spec.RestartPolicy = ""
			}
		})
	return scheme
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
func (s dropOnlyStrategy) DropFieldsDeclaratively(ctx context.Context, obj, oldObj runtime.Object, opType operation.Type, config DeclarativeValidationConfig) {
	s.dropper.DropFieldsDeclaratively(ctx, obj, oldObj, opType, config)
}

type fullStrategy struct {
	stubCreateUpdate
	DeclarativeValidation
	dropper DeclarativeFieldDropper
}

func (s fullStrategy) DropFieldsDeclaratively(ctx context.Context, obj, oldObj runtime.Object, opType operation.Type, config DeclarativeValidationConfig) {
	s.dropper.DropFieldsDeclaratively(ctx, obj, oldObj, opType, config)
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
