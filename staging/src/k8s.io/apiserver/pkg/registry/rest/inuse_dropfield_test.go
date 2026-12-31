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

package rest

import (
	"context"
	"errors"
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

// gatedPod maps RestartPolicy (forbidden), Hostname (dropField), and Message
// (status dropField) onto v1.Pod under one gate.
type gatedPod struct {
	metav1.TypeMeta
	metav1.ObjectMeta
	RestartPolicy string
	Hostname      string
	Message       string
}

func (gatedPod) GetObjectKind() schema.ObjectKind { return schema.EmptyObjectKind }
func (p gatedPod) DeepCopyObject() runtime.Object {
	out := p
	out.ObjectMeta = *p.ObjectMeta.DeepCopy()
	return &out
}

type gatedPodSchemeOptions struct {
	gate string
	// If false, reverse conversion skips empty fields.
	reverseOverwrites bool
	reverseErr        error
}

func newGatedPodScheme(t *testing.T, o gatedPodSchemeOptions) *runtime.Scheme {
	t.Helper()
	internalGV := schema.GroupVersion{Group: "", Version: runtime.APIVersionInternal}
	v1GV := schema.GroupVersion{Group: "", Version: "v1"}
	scheme := runtime.NewScheme()
	scheme.AddKnownTypeWithName(internalGV.WithKind("Pod"), &gatedPod{})
	scheme.AddKnownTypes(v1GV, &v1.Pod{})
	if err := scheme.AddConversionFunc(&gatedPod{}, &v1.Pod{}, func(a, b interface{}, _ conversion.Scope) error {
		in, out := a.(*gatedPod), b.(*v1.Pod)
		out.ObjectMeta = in.ObjectMeta
		out.Spec.RestartPolicy = v1.RestartPolicy(in.RestartPolicy)
		out.Spec.Hostname = in.Hostname
		out.Status.Message = in.Message
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	if err := scheme.AddConversionFunc(&v1.Pod{}, &gatedPod{}, func(a, b interface{}, _ conversion.Scope) error {
		if o.reverseErr != nil {
			return o.reverseErr
		}
		in, out := a.(*v1.Pod), b.(*gatedPod)
		out.ObjectMeta = in.ObjectMeta
		if o.reverseOverwrites || in.Spec.RestartPolicy != "" {
			out.RestartPolicy = string(in.Spec.RestartPolicy)
		}
		if o.reverseOverwrites || in.Spec.Hostname != "" {
			out.Hostname = in.Spec.Hostname
		}
		if o.reverseOverwrites || in.Status.Message != "" {
			out.Message = in.Status.Message
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}

	scheme.AddFeatureGateInUseFunc(&v1.Pod{}, []string{o.gate},
		func(op operation.Operation, oldObject interface{}) []string {
			old := oldObject.(*v1.Pod)
			if old.Spec.RestartPolicy != "" || old.Spec.Hostname != "" {
				return []string{o.gate}
			}
			if op.Request.SubresourcePath() == "/status" && old.Status.Message != "" {
				return []string{o.gate}
			}
			return nil
		})

	scheme.AddDropFieldFuncs(&v1.Pod{}, []string{o.gate}, func(op operation.Operation, object interface{}) bool {
		obj := object.(*v1.Pod)
		if inUse, defined := op.HasInUse(o.gate); !defined || inUse {
			return false
		}
		dropped := false
		if obj.Spec.Hostname != "" {
			obj.Spec.Hostname = ""
			dropped = true
		}
		if obj.Status.Message != "" {
			obj.Status.Message = ""
			dropped = true
		}
		return dropped
	})

	scheme.AddValidationFunc(&v1.Pod{}, func(_ context.Context, op operation.Operation, object, _ any) field.ErrorList {
		pod := object.(*v1.Pod)
		inUse, defined := op.HasInUse(o.gate)
		if !defined {
			return field.ErrorList{field.InternalError(nil, errors.New("undefined in-use gate "+o.gate))}
		}
		if inUse {
			return nil
		}
		if pod.Spec.RestartPolicy != "" {
			return field.ErrorList{field.Forbidden(field.NewPath("spec", "restartPolicy"), "gate disabled")}
		}
		return nil
	})
	return scheme
}

type explicitOptionsStrategy struct {
	fullStrategy
	options map[string]bool
}

func (s explicitOptionsStrategy) DeclarativeValidationConfig(context.Context, runtime.Object, runtime.Object) DeclarativeValidationConfig {
	return DeclarativeValidationConfig{Options: s.options}
}

func podMeta() metav1.ObjectMeta {
	return metav1.ObjectMeta{Name: "p", UID: "u", ResourceVersion: "1"}
}

func gatedPodCtx(subresource string) context.Context {
	ctx := genericapirequest.WithRequestInfo(context.Background(), &genericapirequest.RequestInfo{APIGroup: "", APIVersion: "v1", Subresource: subresource})
	return genericapirequest.WithNamespace(ctx, metav1.NamespaceNone)
}

func gateOff(t *testing.T) string {
	t.Helper()
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ManifestBasedAdmissionControlConfig, false)
	return string(features.ManifestBasedAdmissionControlConfig)
}

func TestDropHonorsInUseDetection(t *testing.T) {
	gate := gateOff(t)
	scheme := newGatedPodScheme(t, gatedPodSchemeOptions{gate: gate, reverseOverwrites: true})
	strategy := fullStrategy{DeclarativeValidation: DeclarativeValidation{Scheme: scheme}, dropper: DeclarativeFieldDropper{Scheme: scheme}}

	t.Run("sibling field of an in-use gate is kept on update", func(t *testing.T) {
		old := &gatedPod{ObjectMeta: podMeta(), RestartPolicy: "Always"}
		obj := &gatedPod{ObjectMeta: podMeta(), RestartPolicy: "Always", Hostname: "h"}
		if err := BeforeUpdate(strategy, gatedPodCtx(""), obj, old); err != nil {
			t.Fatalf("BeforeUpdate: %v", err)
		}
		if obj.Hostname != "h" {
			t.Fatalf("spec.hostname was dropped although %s is in use via spec.restartPolicy", gate)
		}
	})

	t.Run("status field of a gate in use in spec is kept on status update", func(t *testing.T) {
		old := &gatedPod{ObjectMeta: podMeta(), RestartPolicy: "Always"}
		obj := &gatedPod{ObjectMeta: podMeta(), RestartPolicy: "Always", Message: "ready"}
		if err := BeforeUpdate(strategy, gatedPodCtx("status"), obj, old); err != nil {
			t.Fatalf("BeforeUpdate: %v", err)
		}
		if obj.Message != "ready" {
			t.Fatalf("status.message was dropped although %s is in use via spec.restartPolicy", gate)
		}
	})

	t.Run("status field of a gate in use in status is kept on status update", func(t *testing.T) {
		old := &gatedPod{ObjectMeta: podMeta(), Message: "ready"}
		obj := &gatedPod{ObjectMeta: podMeta(), Message: "still ready"}
		if err := BeforeUpdate(strategy, gatedPodCtx("status"), obj, old); err != nil {
			t.Fatalf("BeforeUpdate: %v", err)
		}
		if obj.Message != "still ready" {
			t.Fatalf("status.message was dropped although %s is in use via status.message", gate)
		}
	})

	t.Run("field not in use is dropped and then passes validation", func(t *testing.T) {
		obj := &gatedPod{ObjectMeta: podMeta(), Hostname: "h"}
		if err := BeforeCreate(strategy, gatedPodCtx(""), obj); err != nil {
			t.Fatalf("BeforeCreate: %v", err)
		}
		if obj.Hostname != "" {
			t.Fatalf("spec.hostname = %q, want dropped", obj.Hostname)
		}
	})

	t.Run("field not in use is dropped on update when old object does not use the gate", func(t *testing.T) {
		old := &gatedPod{ObjectMeta: podMeta()}
		obj := &gatedPod{ObjectMeta: podMeta(), Hostname: "h"}
		if err := BeforeUpdate(strategy, gatedPodCtx(""), obj, old); err != nil {
			t.Fatalf("BeforeUpdate: %v", err)
		}
		if obj.Hostname != "" {
			t.Fatalf("spec.hostname = %q, want dropped", obj.Hostname)
		}
	})
}

func TestExplicitStrategyOptionWinsOverInUse(t *testing.T) {
	gate := gateOff(t)
	scheme := newGatedPodScheme(t, gatedPodSchemeOptions{gate: gate, reverseOverwrites: true})
	strategy := explicitOptionsStrategy{
		fullStrategy: fullStrategy{DeclarativeValidation: DeclarativeValidation{Scheme: scheme}, dropper: DeclarativeFieldDropper{Scheme: scheme}},
		options:      map[string]bool{gate: false},
	}

	t.Run("validation forbids the field", func(t *testing.T) {
		old := &gatedPod{ObjectMeta: podMeta(), RestartPolicy: "Always"}
		obj := &gatedPod{ObjectMeta: podMeta(), RestartPolicy: "Never"}
		err := BeforeUpdate(strategy, gatedPodCtx(""), obj, old)
		if err == nil || !strings.Contains(err.Error(), "gate disabled") {
			t.Fatalf("BeforeUpdate = %v, want the strategy's explicit %s=false to forbid spec.restartPolicy", err, gate)
		}
	})

	t.Run("dropping clears the field", func(t *testing.T) {
		old := &gatedPod{ObjectMeta: podMeta(), Hostname: "h"}
		obj := &gatedPod{ObjectMeta: podMeta(), Hostname: "h2"}
		if err := BeforeUpdate(strategy, gatedPodCtx(""), obj, old); err != nil {
			t.Fatalf("BeforeUpdate: %v", err)
		}
		if obj.Hostname != "" {
			t.Fatalf("spec.hostname = %q, want dropped per the strategy's explicit %s=false", obj.Hostname, gate)
		}
	})
}

func TestStatusInUseDoesNotUnlockSpec(t *testing.T) {
	gate := gateOff(t)
	scheme := newGatedPodScheme(t, gatedPodSchemeOptions{gate: gate, reverseOverwrites: true})
	strategy := fullStrategy{DeclarativeValidation: DeclarativeValidation{Scheme: scheme}, dropper: DeclarativeFieldDropper{Scheme: scheme}}

	t.Run("spec in use unlocks status write", func(t *testing.T) {
		old := &gatedPod{ObjectMeta: podMeta(), RestartPolicy: "Always"}
		obj := &gatedPod{ObjectMeta: podMeta(), RestartPolicy: "Always", Message: "ready"}
		if err := BeforeUpdate(strategy, gatedPodCtx("status"), obj, old); err != nil {
			t.Fatalf("BeforeUpdate: %v", err)
		}
		if obj.Message != "ready" {
			t.Fatalf("status.message = %q, want kept", obj.Message)
		}
	})

	t.Run("status in use does not unlock spec write", func(t *testing.T) {
		old := &gatedPod{ObjectMeta: podMeta(), Message: "ready"}
		obj := &gatedPod{ObjectMeta: podMeta(), Message: "ready", RestartPolicy: "Always"}
		err := BeforeUpdate(strategy, gatedPodCtx(""), obj, old)
		if err == nil || !strings.Contains(err.Error(), "gate disabled") {
			t.Fatalf("BeforeUpdate = %v, want spec.restartPolicy forbidden when %s is in use only in status", err, gate)
		}
	})

	t.Run("status in use does not stop dropping a spec field", func(t *testing.T) {
		old := &gatedPod{ObjectMeta: podMeta(), Message: "ready"}
		obj := &gatedPod{ObjectMeta: podMeta(), Message: "ready", Hostname: "h"}
		if err := BeforeUpdate(strategy, gatedPodCtx(""), obj, old); err != nil {
			t.Fatalf("BeforeUpdate: %v", err)
		}
		if obj.Hostname != "" {
			t.Fatalf("spec.hostname = %q, want dropped when %s is in use only in status", obj.Hostname, gate)
		}
	})

	t.Run("status in use counts only for the status subresource", func(t *testing.T) {
		old := &gatedPod{ObjectMeta: podMeta(), Message: "ready"}
		obj := &gatedPod{ObjectMeta: podMeta(), Message: "ready", Hostname: "h"}
		if err := BeforeUpdate(strategy, gatedPodCtx("scale"), obj, old); err != nil {
			t.Fatalf("BeforeUpdate: %v", err)
		}
		if obj.Hostname != "" {
			t.Fatalf("spec.hostname = %q, want dropped on a non-status subresource", obj.Hostname)
		}
	})
}

func TestUnregisteredGateNameDoesNotPanic(t *testing.T) {
	const gate = "NoSuchGateForTesting"
	scheme := newGatedPodScheme(t, gatedPodSchemeOptions{gate: gate, reverseOverwrites: true})

	t.Run("in-use detection", func(t *testing.T) {
		strategy := fullStrategy{DeclarativeValidation: DeclarativeValidation{Scheme: scheme}}
		obj := &gatedPod{ObjectMeta: podMeta()}
		err := BeforeCreate(strategy, gatedPodCtx(""), obj)
		if err == nil {
			t.Fatal("BeforeCreate succeeded; want an error naming the unregistered gate")
		}
		if !strings.Contains(err.Error(), gate) || strings.Contains(err.Error(), "panic") {
			t.Fatalf("BeforeCreate = %v, want an error naming %q that did not come from a recovered panic", err, gate)
		}
	})

	t.Run("field dropping", func(t *testing.T) {
		strategy := dropOnlyStrategy{scheme: scheme, dropper: DeclarativeFieldDropper{Scheme: scheme}}
		obj := &gatedPod{ObjectMeta: podMeta(), Hostname: "h"}
		defer func() {
			if r := recover(); r != nil {
				t.Fatalf("BeforeCreate panicked: %v", r)
			}
		}()
		err := BeforeCreate(strategy, gatedPodCtx(""), obj)
		if !apierrors.IsInternalError(err) || !strings.Contains(err.Error(), gate) || strings.Contains(err.Error(), "panic") {
			t.Fatalf("BeforeCreate = %v, want an InternalError naming %q that did not come from a recovered panic", err, gate)
		}
	})
}

func TestDropConversionFailureFailsClosed(t *testing.T) {
	gate := gateOff(t)
	scheme := newGatedPodScheme(t, gatedPodSchemeOptions{gate: gate, reverseOverwrites: true, reverseErr: errors.New("convert back failed")})
	strategy := dropOnlyStrategy{scheme: scheme, dropper: DeclarativeFieldDropper{Scheme: scheme}}
	obj := &gatedPod{ObjectMeta: podMeta(), Hostname: "h"}
	err := BeforeCreate(strategy, gatedPodCtx(""), obj)
	if !apierrors.IsInternalError(err) || !strings.Contains(err.Error(), "convert back failed") {
		t.Fatalf("BeforeCreate = %v, want an InternalError wrapping the convert-back failure", err)
	}
}

func TestNonOverwritingReverseConversionIsDetected(t *testing.T) {
	gate := gateOff(t)
	scheme := newGatedPodScheme(t, gatedPodSchemeOptions{gate: gate, reverseOverwrites: false})
	strategy := dropOnlyStrategy{scheme: scheme, dropper: DeclarativeFieldDropper{Scheme: scheme}}

	t.Run("drop that the reverse conversion loses fails the request", func(t *testing.T) {
		obj := &gatedPod{ObjectMeta: podMeta(), Hostname: "h"}
		err := BeforeCreate(strategy, gatedPodCtx(""), obj)
		if !apierrors.IsInternalError(err) || !strings.Contains(err.Error(), "reverse conversion") {
			t.Fatalf("BeforeCreate = %v, want an InternalError about the reverse conversion", err)
		}
	})

	t.Run("requests that drop nothing are unaffected", func(t *testing.T) {
		obj := &gatedPod{ObjectMeta: podMeta()}
		if err := BeforeCreate(strategy, gatedPodCtx(""), obj); err != nil {
			t.Fatalf("BeforeCreate: %v", err)
		}
	})
}
