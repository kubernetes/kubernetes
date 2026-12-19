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

package testing

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"testing"

	"k8s.io/apimachinery/pkg/api/operation"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/conversion"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/test/coverage"
	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/apimachinery/pkg/util/validation/field"
	"k8s.io/apiserver/pkg/registry/rest"
	"k8s.io/apiserver/pkg/storage/names"
	"k8s.io/component-base/featuregate"
)

const testDropFieldGate featuregate.Feature = "TestAPITestingDropFieldGate"

func newTestDropFieldGate(t *testing.T) featuregate.FeatureGate {
	t.Helper()
	fg := featuregate.NewFeatureGate()
	if err := fg.Add(map[featuregate.Feature]featuregate.FeatureSpec{
		testDropFieldGate: {Default: false, PreRelease: featuregate.Alpha},
	}); err != nil {
		t.Fatal(err)
	}
	return fg
}

type widgetSpec struct {
	SharedX *string `json:"sharedX,omitempty"`
}

type widgetStatus struct {
	SharedX *string `json:"sharedX,omitempty"`
}

type widget struct {
	metav1.TypeMeta   `json:",inline"`
	metav1.ObjectMeta `json:"metadata,omitempty"`
	Spec              widgetSpec   `json:"spec,omitempty"`
	Status            widgetStatus `json:"status,omitempty"`
}

func (w *widget) DeepCopyObject() runtime.Object {
	if w == nil {
		return nil
	}
	out := new(widget)
	*out = *w
	out.ObjectMeta = *w.ObjectMeta.DeepCopy()
	if w.Spec.SharedX != nil {
		out.Spec.SharedX = new(*w.Spec.SharedX)
	}
	if w.Status.SharedX != nil {
		out.Status.SharedX = new(*w.Status.SharedX)
	}
	return out
}

type widgetV1 struct {
	metav1.TypeMeta   `json:",inline"`
	metav1.ObjectMeta `json:"metadata,omitempty"`
	Spec              widgetSpec   `json:"spec,omitempty"`
	Status            widgetStatus `json:"status,omitempty"`
}

func (w *widgetV1) DeepCopyObject() runtime.Object {
	if w == nil {
		return nil
	}
	out := new(widgetV1)
	*out = *w
	out.ObjectMeta = *w.ObjectMeta.DeepCopy()
	if w.Spec.SharedX != nil {
		out.Spec.SharedX = new(*w.Spec.SharedX)
	}
	if w.Status.SharedX != nil {
		out.Status.SharedX = new(*w.Status.SharedX)
	}
	return out
}

type widgetV1Beta1 struct {
	metav1.TypeMeta   `json:",inline"`
	metav1.ObjectMeta `json:"metadata,omitempty"`
	Spec              widgetSpec   `json:"spec,omitempty"`
	Status            widgetStatus `json:"status,omitempty"`
}

func (w *widgetV1Beta1) DeepCopyObject() runtime.Object {
	if w == nil {
		return nil
	}
	out := new(widgetV1Beta1)
	*out = *w
	out.ObjectMeta = *w.ObjectMeta.DeepCopy()
	if w.Spec.SharedX != nil {
		out.Spec.SharedX = new(*w.Spec.SharedX)
	}
	if w.Status.SharedX != nil {
		out.Status.SharedX = new(*w.Status.SharedX)
	}
	return out
}

type widgetBehavior struct {
	omitV1Beta1Drop      bool
	dontDrop             bool
	dropEvenWhenInUse    bool
	statusUnlocksSpec    bool
	modifyWhenNotDropped bool
}

func registerWidgetScheme(t *testing.T, group string, behavior widgetBehavior) *runtime.Scheme {
	t.Helper()
	s := runtime.NewScheme()
	internalGV := schema.GroupVersion{Group: group, Version: runtime.APIVersionInternal}
	v1GV := schema.GroupVersion{Group: group, Version: "v1"}
	v1beta1GV := schema.GroupVersion{Group: group, Version: "v1beta1"}

	s.AddKnownTypeWithName(internalGV.WithKind("Widget"), &widget{})
	s.AddKnownTypeWithName(v1GV.WithKind("Widget"), &widgetV1{})
	s.AddKnownTypeWithName(v1beta1GV.WithKind("Widget"), &widgetV1Beta1{})

	copySpecStatus := func(inMeta *metav1.ObjectMeta, inSpec *widgetSpec, inStatus *widgetStatus, outMeta *metav1.ObjectMeta, outSpec *widgetSpec, outStatus *widgetStatus) {
		*outMeta = *inMeta.DeepCopy()
		if inSpec.SharedX != nil {
			outSpec.SharedX = new(*inSpec.SharedX)
		} else {
			outSpec.SharedX = nil
		}
		if inStatus.SharedX != nil {
			outStatus.SharedX = new(*inStatus.SharedX)
		} else {
			outStatus.SharedX = nil
		}
	}
	mustConv := func(err error) {
		if err != nil {
			t.Fatal(err)
		}
	}
	mustConv(s.AddConversionFunc((*widget)(nil), (*widgetV1)(nil), func(a, b interface{}, _ conversion.Scope) error {
		in, out := a.(*widget), b.(*widgetV1)
		copySpecStatus(&in.ObjectMeta, &in.Spec, &in.Status, &out.ObjectMeta, &out.Spec, &out.Status)
		return nil
	}))
	mustConv(s.AddConversionFunc((*widgetV1)(nil), (*widget)(nil), func(a, b interface{}, _ conversion.Scope) error {
		in, out := a.(*widgetV1), b.(*widget)
		copySpecStatus(&in.ObjectMeta, &in.Spec, &in.Status, &out.ObjectMeta, &out.Spec, &out.Status)
		return nil
	}))
	mustConv(s.AddConversionFunc((*widget)(nil), (*widgetV1Beta1)(nil), func(a, b interface{}, _ conversion.Scope) error {
		in, out := a.(*widget), b.(*widgetV1Beta1)
		copySpecStatus(&in.ObjectMeta, &in.Spec, &in.Status, &out.ObjectMeta, &out.Spec, &out.Status)
		return nil
	}))
	mustConv(s.AddConversionFunc((*widgetV1Beta1)(nil), (*widget)(nil), func(a, b interface{}, _ conversion.Scope) error {
		in, out := a.(*widgetV1Beta1), b.(*widget)
		copySpecStatus(&in.ObjectMeta, &in.Spec, &in.Status, &out.ObjectMeta, &out.Spec, &out.Status)
		return nil
	}))

	gateName := string(testDropFieldGate)
	applyDrop := func(op operation.Operation, spec *widgetSpec, status *widgetStatus) bool {
		if behavior.dontDrop {
			return false
		}
		on, defined := op.HasInUse(gateName)
		shouldDrop := defined && !on
		dropped := false
		if spec.SharedX != nil {
			if shouldDrop {
				spec.SharedX = nil
				dropped = true
			} else if behavior.modifyWhenNotDropped {
				spec.SharedX = new("modified")
				dropped = true
			}
		}
		if status.SharedX != nil {
			if shouldDrop {
				status.SharedX = nil
				dropped = true
			} else if behavior.modifyWhenNotDropped {
				status.SharedX = new("modified")
				dropped = true
			}
		}
		return dropped
	}
	inUse := func(op operation.Operation, spec *widgetSpec, status *widgetStatus) []string {
		if behavior.dropEvenWhenInUse {
			return nil
		}
		if spec.SharedX != nil || ((op.Request.SubresourcePath() == "/status" || behavior.statusUnlocksSpec) && status.SharedX != nil) {
			return []string{gateName}
		}
		return nil
	}

	s.AddFeatureGateInUseFunc((*widgetV1)(nil), []string{gateName},
		func(op operation.Operation, oldObj interface{}) []string {
			w := oldObj.(*widgetV1)
			return inUse(op, &w.Spec, &w.Status)
		},
	)
	s.AddDropFieldFuncs((*widgetV1)(nil), []string{gateName}, func(op operation.Operation, obj interface{}) bool {
		w := obj.(*widgetV1)
		return applyDrop(op, &w.Spec, &w.Status)
	})
	s.AddValidationFunc((*widgetV1)(nil), func(context.Context, operation.Operation, interface{}, interface{}) field.ErrorList {
		return nil
	})

	s.AddFeatureGateInUseFunc((*widgetV1Beta1)(nil), []string{gateName},
		func(op operation.Operation, oldObj interface{}) []string {
			w := oldObj.(*widgetV1Beta1)
			return inUse(op, &w.Spec, &w.Status)
		},
	)
	if !behavior.omitV1Beta1Drop {
		s.AddDropFieldFuncs((*widgetV1Beta1)(nil), []string{gateName}, func(op operation.Operation, obj interface{}) bool {
			w := obj.(*widgetV1Beta1)
			return applyDrop(op, &w.Spec, &w.Status)
		})
	}
	s.AddValidationFunc((*widgetV1Beta1)(nil), func(context.Context, operation.Operation, interface{}, interface{}) field.ErrorList {
		return nil
	})

	return s
}

type widgetRootStrategy struct {
	*runtime.Scheme
	rest.DeclarativeValidation
	rest.DeclarativeFieldDropper
	names.NameGenerator
}

func (widgetRootStrategy) NamespaceScoped() bool                         { return true }
func (widgetRootStrategy) AllowCreateOnUpdate(context.Context) bool      { return false }
func (widgetRootStrategy) AllowUnconditionalUpdate(context.Context) bool { return false }
func (widgetRootStrategy) Canonicalize(runtime.Object)                   {}
func (widgetRootStrategy) WarningsOnCreate(context.Context, runtime.Object) []string {
	return nil
}
func (widgetRootStrategy) WarningsOnUpdate(context.Context, runtime.Object, runtime.Object) []string {
	return nil
}
func (widgetRootStrategy) PrepareForCreate(_ context.Context, obj runtime.Object) {
	obj.(*widget).Status = widgetStatus{}
}
func (widgetRootStrategy) PrepareForUpdate(_ context.Context, obj, old runtime.Object) {
	obj.(*widget).Status = old.(*widget).Status
}
func (widgetRootStrategy) Validate(context.Context, runtime.Object) field.ErrorList { return nil }
func (widgetRootStrategy) ValidateUpdate(context.Context, runtime.Object, runtime.Object) field.ErrorList {
	return nil
}
func (widgetRootStrategy) DeclarativeValidationConfig(context.Context, runtime.Object, runtime.Object) rest.DeclarativeValidationConfig {
	return rest.DeclarativeValidationConfig{}
}

type widgetStatusStrategy struct {
	widgetRootStrategy
}

func (widgetStatusStrategy) PrepareForUpdate(_ context.Context, obj, old runtime.Object) {
	obj.(*widget).Spec = old.(*widget).Spec
}
func (widgetStatusStrategy) ValidateUpdate(context.Context, runtime.Object, runtime.Object) field.ErrorList {
	return nil
}

type strategyWithoutDropper struct {
	rest.DeclarativeValidation
	names.NameGenerator
}

func (strategyWithoutDropper) NamespaceScoped() bool                         { return true }
func (strategyWithoutDropper) AllowCreateOnUpdate(context.Context) bool      { return false }
func (strategyWithoutDropper) AllowUnconditionalUpdate(context.Context) bool { return false }
func (strategyWithoutDropper) Canonicalize(runtime.Object)                   {}
func (strategyWithoutDropper) WarningsOnCreate(context.Context, runtime.Object) []string {
	return nil
}
func (strategyWithoutDropper) WarningsOnUpdate(context.Context, runtime.Object, runtime.Object) []string {
	return nil
}
func (strategyWithoutDropper) PrepareForCreate(context.Context, runtime.Object) {}
func (strategyWithoutDropper) PrepareForUpdate(context.Context, runtime.Object, runtime.Object) {
}
func (strategyWithoutDropper) Validate(context.Context, runtime.Object) field.ErrorList { return nil }
func (strategyWithoutDropper) ValidateUpdate(context.Context, runtime.Object, runtime.Object) field.ErrorList {
	return nil
}

func TestVerifyFeatureGatedFieldEndToEndAndCoverage(t *testing.T) {
	group := "widget-e2e.example.k8s.io"
	fg := newTestDropFieldGate(t)
	scheme := registerWidgetScheme(t, group, widgetBehavior{})
	rootStrat := widgetRootStrategy{
		Scheme:                  scheme,
		DeclarativeValidation:   rest.DeclarativeValidation{Scheme: scheme, FeatureGate: fg},
		DeclarativeFieldDropper: rest.DeclarativeFieldDropper{Scheme: scheme, FeatureGate: fg},
		NameGenerator:           names.SimpleNameGenerator,
	}
	statusStrat := widgetStatusStrategy{widgetRootStrategy: rootStrat}

	for _, ver := range []string{"v1", "v1beta1"} {
		gvk := schema.GroupVersionKind{Group: group, Version: ver, Kind: "Widget"}
		coverage.RegisterDeclaredFeatureGates(gvk, []string{string(testDropFieldGate)})
		coverage.RegisterDeclaredDropFields(gvk, coverage.FieldDropRules{
			"spec.sharedX": {{
				Subresource: "/",
				FeatureGate: string(testDropFieldGate),
			}},
			"status.sharedX": {{
				Subresource: "/status",
				FeatureGate: string(testDropFieldGate),
			}},
		})
	}

	VerifyFeatureGatedField(t, FeatureGatedFieldCase{
		Name:                "spec.sharedX",
		FeatureGate:         testDropFieldGate,
		FeatureGateRegistry: fg,
		Scheme:              scheme,
		Strategy:            rootStrat,
		NewBase:             func() runtime.Object { return &widget{} },
		SetField:            func(obj runtime.Object) { obj.(*widget).Spec.SharedX = new("v1") },
		MutateField:         func(obj runtime.Object) { obj.(*widget).Spec.SharedX = new("v2") },
		SetStatusInUse:      func(obj runtime.Object) { obj.(*widget).Status.SharedX = new("ready") },
	})

	VerifyFeatureGatedField(t, FeatureGatedFieldCase{
		Name:                "status.sharedX",
		FeatureGate:         testDropFieldGate,
		FeatureGateRegistry: fg,
		Subresources:        []string{"status"},
		Scheme:              scheme,
		Strategy:            statusStrat,
		NewBase:             func() runtime.Object { return &widget{} },
		SetField:            func(obj runtime.Object) { obj.(*widget).Status.SharedX = new("ready") },
		MutateField:         func(obj runtime.Object) { obj.(*widget).Status.SharedX = new("done") },
	})

	if err := coverage.AssertDropFieldCoverage(); err != nil {
		t.Fatalf("expected all widget drop-field coverage satisfied, got: %v", err)
	}
	if err := coverage.AssertFeatureGateCoverage(); err != nil {
		t.Fatalf("expected all widget feature-gate coverage satisfied, got: %v", err)
	}
}

type recordingTB struct {
	testing.TB
	errors   []string
	cleanups []func()
}

func (r *recordingTB) Helper() {}
func (r *recordingTB) Errorf(format string, args ...any) {
	r.errors = append(r.errors, fmt.Sprintf(format, args...))
}
func (r *recordingTB) Fatalf(format string, args ...any) {
	r.errors = append(r.errors, fmt.Sprintf(format, args...))
}
func (r *recordingTB) Error(args ...any) { r.errors = append(r.errors, fmt.Sprint(args...)) }
func (r *recordingTB) Fatal(args ...any) { r.errors = append(r.errors, fmt.Sprint(args...)) }
func (r *recordingTB) Cleanup(fn func()) { r.cleanups = append(r.cleanups, fn) }
func (r *recordingTB) Failed() bool      { return len(r.errors) > 0 }
func (r *recordingTB) runCleanups() {
	for _, cleanup := range slices.Backward(r.cleanups) {
		cleanup()
	}
}

func TestVerifyFeatureGatedFieldRejectsInvalidStrategies(t *testing.T) {
	runExpectFailure := func(t *testing.T, tc FeatureGatedFieldCase, wantSubstr string) {
		t.Helper()
		rec := &recordingTB{TB: t}
		runFeatureGatedFieldChecks(rec, tc, func(name string, fn func(testing.TB)) {
			fn(rec)
		})
		rec.runCleanups()
		if len(rec.errors) == 0 {
			t.Fatalf("expected failure containing %q, but check passed", wantSubstr)
		}
		joined := strings.Join(rec.errors, "\n")
		if !strings.Contains(joined, wantSubstr) {
			t.Fatalf("expected failure mentioning %q, got:\n%s", wantSubstr, joined)
		}
	}

	negGroup := "widget-neg.example.k8s.io"
	fg := newTestDropFieldGate(t)
	t.Run("rejects strategy without DeclarativeFieldDropper", func(t *testing.T) {
		scheme := registerWidgetScheme(t, negGroup, widgetBehavior{})
		runExpectFailure(t, FeatureGatedFieldCase{
			FeatureGate:         testDropFieldGate,
			FeatureGateRegistry: fg,
			Scheme:              scheme,
			Strategy: strategyWithoutDropper{
				DeclarativeValidation: rest.DeclarativeValidation{Scheme: scheme, FeatureGate: fg},
				NameGenerator:         names.SimpleNameGenerator,
			},
			NewBase:  func() runtime.Object { return &widget{} },
			SetField: func(obj runtime.Object) { obj.(*widget).Spec.SharedX = new("v1") },
		}, "DeclarativeDropFieldsStrategy")
	})

	t.Run("rejects missing dropfields on older version unless omitted", func(t *testing.T) {
		scheme := registerWidgetScheme(t, negGroup, widgetBehavior{omitV1Beta1Drop: true})
		strategy := widgetRootStrategy{
			Scheme:                  scheme,
			DeclarativeValidation:   rest.DeclarativeValidation{Scheme: scheme, FeatureGate: fg},
			DeclarativeFieldDropper: rest.DeclarativeFieldDropper{Scheme: scheme, FeatureGate: fg},
			NameGenerator:           names.SimpleNameGenerator,
		}
		tc := FeatureGatedFieldCase{
			FeatureGate:         testDropFieldGate,
			FeatureGateRegistry: fg,
			Scheme:              scheme,
			Strategy:            strategy,
			NewBase:             func() runtime.Object { return &widget{} },
			SetField:            func(obj runtime.Object) { obj.(*widget).Spec.SharedX = new("v1") },
			MutateField:         func(obj runtime.Object) { obj.(*widget).Spec.SharedX = new("v2") },
		}
		runExpectFailure(t, tc, "missing DropFields registration")

		tc.OmittedVersions = sets.New("v1beta1")
		VerifyFeatureGatedField(t, tc)
	})

	t.Run("rejects broken field dropper that fails to wipe", func(t *testing.T) {
		scheme := registerWidgetScheme(t, negGroup, widgetBehavior{dontDrop: true})
		strategy := widgetRootStrategy{
			Scheme:                  scheme,
			DeclarativeValidation:   rest.DeclarativeValidation{Scheme: scheme, FeatureGate: fg},
			DeclarativeFieldDropper: rest.DeclarativeFieldDropper{Scheme: scheme, FeatureGate: fg},
			NameGenerator:           names.SimpleNameGenerator,
		}
		runExpectFailure(t, FeatureGatedFieldCase{
			FeatureGate:         testDropFieldGate,
			FeatureGateRegistry: fg,
			Scheme:              scheme,
			Strategy:            strategy,
			NewBase:             func() runtime.Object { return &widget{} },
			SetField:            func(obj runtime.Object) { obj.(*widget).Spec.SharedX = new("v1") },
		}, "did not drop the gated field")
	})

	t.Run("rejects dropper that wipes in-use oldObj value", func(t *testing.T) {
		scheme := registerWidgetScheme(t, negGroup, widgetBehavior{dropEvenWhenInUse: true})
		strategy := widgetRootStrategy{
			Scheme:                  scheme,
			DeclarativeValidation:   rest.DeclarativeValidation{Scheme: scheme, FeatureGate: fg},
			DeclarativeFieldDropper: rest.DeclarativeFieldDropper{Scheme: scheme, FeatureGate: fg},
			NameGenerator:           names.SimpleNameGenerator,
		}
		runExpectFailure(t, FeatureGatedFieldCase{
			FeatureGate:         testDropFieldGate,
			FeatureGateRegistry: fg,
			Scheme:              scheme,
			Strategy:            strategy,
			NewBase:             func() runtime.Object { return &widget{} },
			SetField:            func(obj runtime.Object) { obj.(*widget).Spec.SharedX = new("v1") },
		}, "dropped the in-use field")
	})

	t.Run("rejects dropper that keeps the field but not its value", func(t *testing.T) {
		scheme := registerWidgetScheme(t, negGroup, widgetBehavior{modifyWhenNotDropped: true})
		strategy := widgetRootStrategy{
			Scheme:                  scheme,
			DeclarativeValidation:   rest.DeclarativeValidation{Scheme: scheme, FeatureGate: fg},
			DeclarativeFieldDropper: rest.DeclarativeFieldDropper{Scheme: scheme, FeatureGate: fg},
			NameGenerator:           names.SimpleNameGenerator,
		}
		runExpectFailure(t, FeatureGatedFieldCase{
			FeatureGate:         testDropFieldGate,
			FeatureGateRegistry: fg,
			Scheme:              scheme,
			Strategy:            strategy,
			NewBase:             func() runtime.Object { return &widget{} },
			SetField:            func(obj runtime.Object) { obj.(*widget).Spec.SharedX = new("v1") },
		}, "did not keep the gated field")
	})

	t.Run("rejects status in-use unlocking a spec write", func(t *testing.T) {
		scheme := registerWidgetScheme(t, negGroup, widgetBehavior{statusUnlocksSpec: true})
		strategy := widgetRootStrategy{
			Scheme:                  scheme,
			DeclarativeValidation:   rest.DeclarativeValidation{Scheme: scheme, FeatureGate: fg},
			DeclarativeFieldDropper: rest.DeclarativeFieldDropper{Scheme: scheme, FeatureGate: fg},
			NameGenerator:           names.SimpleNameGenerator,
		}
		runExpectFailure(t, FeatureGatedFieldCase{
			FeatureGate:         testDropFieldGate,
			FeatureGateRegistry: fg,
			Scheme:              scheme,
			Strategy:            strategy,
			NewBase:             func() runtime.Object { return &widget{} },
			SetField:            func(obj runtime.Object) { obj.(*widget).Spec.SharedX = new("v1") },
			SetStatusInUse:      func(obj runtime.Object) { obj.(*widget).Status.SharedX = new("ready") },
		}, "status must not unlock spec")
	})
}
