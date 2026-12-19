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
	"sort"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"

	apiequality "k8s.io/apimachinery/pkg/api/equality"
	"k8s.io/apimachinery/pkg/api/meta"
	"k8s.io/apimachinery/pkg/api/operation"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/test/coverage"
	"k8s.io/apimachinery/pkg/util/sets"
	genericapirequest "k8s.io/apiserver/pkg/endpoints/request"
	"k8s.io/apiserver/pkg/registry/rest"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/component-base/featuregate"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	"k8s.io/kubernetes/pkg/api/legacyscheme"
)

var fixedTestCreationTime = metav1.Unix(1700000000, 0)

// FeatureGatedFieldCase configures a test case for VerifyFeatureGatedField.
type FeatureGatedFieldCase struct {
	// Name is the test name. If empty, the FeatureGate is used.
	Name string

	// FeatureGate is the feature gate controlling the field. This field is required.
	FeatureGate featuregate.Feature

	// Strategy is the REST strategy under test. It must implement
	// rest.RESTCreateStrategy, rest.RESTUpdateStrategy, or both, and must also
	// implement rest.DeclarativeDropFieldsStrategy unless AllowManualDrop is true.
	Strategy any

	// NewBase returns a valid object without the gated field set. This field is required.
	NewBase func() runtime.Object

	// SetField sets the gated field on obj to a valid non-zero value. This field is required.
	SetField func(obj runtime.Object)

	// MutateField optionally changes the gated field on obj to a different valid
	// value to enable mutation checks.
	MutateField func(obj runtime.Object)

	// SetStatusInUse optionally sets a status field using the same gate to verify
	// that status alone does not unlock writes to the main resource.
	SetStatusInUse func(obj runtime.Object)

	// SkipInUseCheck disables in-use update checks, for example when a strategy
	// sets the option explicitly.
	SkipInUseCheck bool

	// SkipCreate disables create checks even when Strategy implements
	// rest.RESTCreateStrategy.
	SkipCreate bool

	// Subresources is the target subresource path (for example, []string{"status"}).
	// Leave empty for the main resource.
	Subresources []string

	// APIVersions limits testing to the listed API versions. If empty, all served
	// versions registered on Scheme for the object's GroupKind are tested.
	APIVersions []string

	// OmittedVersions lists API versions where the gated field does not exist.
	OmittedVersions sets.Set[string]

	// ExtraFeatureGates sets additional feature gates needed for the test object
	// to validate.
	ExtraFeatureGates featuregatetesting.FeatureOverrides

	// AllowManualDrop allows testing strategies that still drop the field manually.
	// Declarative drop coverage is not recorded when this is true.
	AllowManualDrop bool

	// Ctx is an optional base context. RequestInfo and Namespace values are always
	// populated on top of it (except an existing RequestInfo.Resource).
	Ctx context.Context

	// Scheme overrides legacyscheme.Scheme.
	Scheme *runtime.Scheme

	// FeatureGateRegistry overrides utilfeature.DefaultFeatureGate.
	FeatureGateRegistry featuregate.FeatureGate
}

// VerifyFeatureGatedField tests a feature-gated field across served API versions
// through rest.BeforeCreate and rest.BeforeUpdate, and records declarative test
// coverage.
func VerifyFeatureGatedField(t *testing.T, tc FeatureGatedFieldCase) {
	t.Helper()
	name := tc.Name
	if name == "" {
		name = string(tc.FeatureGate)
	}
	t.Run(name, func(t *testing.T) {
		t.Helper()
		runFeatureGatedFieldChecks(t, tc, func(subName string, fn func(testing.TB)) {
			t.Run(subName, func(t *testing.T) {
				t.Helper()
				fn(t)
			})
		})
	})
}

type subtestRunner func(name string, fn func(testing.TB))

func runFeatureGatedFieldChecks(tb testing.TB, tc FeatureGatedFieldCase, runSubtest subtestRunner) {
	tb.Helper()

	if tc.FeatureGate == "" {
		tb.Fatal("FeatureGate is required")
		return
	}
	if tc.Strategy == nil {
		tb.Fatal("Strategy is required")
		return
	}
	if tc.NewBase == nil || tc.SetField == nil {
		tb.Fatal("NewBase and SetField are required")
		return
	}

	createStrategy, hasCreate := tc.Strategy.(rest.RESTCreateStrategy)
	updateStrategy, hasUpdate := tc.Strategy.(rest.RESTUpdateStrategy)
	if !hasCreate && !hasUpdate {
		tb.Fatalf("Strategy %T must implement rest.RESTCreateStrategy and/or rest.RESTUpdateStrategy", tc.Strategy)
		return
	}
	if !tc.AllowManualDrop {
		if _, ok := tc.Strategy.(rest.DeclarativeDropFieldsStrategy); !ok {
			tb.Fatalf("Strategy %T must implement rest.DeclarativeDropFieldsStrategy (embed rest.DeclarativeFieldDropper)", tc.Strategy)
			return
		}
	}

	probeBase := tc.NewBase()
	probeSet := probeBase.DeepCopyObject()
	tc.SetField(probeSet)
	if apiequality.Semantic.DeepEqual(probeBase, probeSet) {
		tb.Fatal("SetField did not modify the object returned by NewBase")
		return
	}
	if tc.MutateField != nil {
		probeMut := probeSet.DeepCopyObject()
		tc.MutateField(probeMut)
		if apiequality.Semantic.DeepEqual(probeSet, probeMut) {
			tb.Fatal("MutateField did not modify the object populated by SetField")
			return
		}
	}
	if tc.SetStatusInUse != nil {
		probeStatus := probeBase.DeepCopyObject()
		tc.SetStatusInUse(probeStatus)
		if apiequality.Semantic.DeepEqual(probeBase, probeStatus) {
			tb.Fatal("SetStatusInUse did not modify the object returned by NewBase")
			return
		}
	}

	scheme := tc.Scheme
	if scheme == nil {
		scheme = legacyscheme.Scheme
	}
	fg := tc.FeatureGateRegistry
	if fg == nil {
		fg = utilfeature.DefaultFeatureGate
	}
	if len(tc.ExtraFeatureGates) > 0 {
		featuregatetesting.SetFeatureGatesDuringTest(tb, fg, tc.ExtraFeatureGates)
	}

	gvks, _, err := scheme.ObjectKinds(probeBase)
	if err != nil || len(gvks) == 0 {
		tb.Fatalf("failed to resolve GroupKind for %T: %v", probeBase, err)
		return
	}
	gk := gvks[0].GroupKind()

	targetGVKs, err := resolveTargetGVKs(scheme, gk, tc.APIVersions)
	if err != nil {
		tb.Fatal(err)
		return
	}

	nsScoped := true
	if hasCreate {
		nsScoped = createStrategy.NamespaceScoped()
	} else {
		nsScoped = updateStrategy.NamespaceScoped()
	}

	gate := string(tc.FeatureGate)
	for _, gvk := range targetGVKs {
		if tc.OmittedVersions.Has(gvk.Version) {
			continue
		}
		runSubtest(gvk.String(), func(t testing.TB) {
			t.Helper()

			if !tc.AllowManualDrop {
				if !scheme.HasDropFields(gvk) {
					t.Errorf("%s is missing DropFields registration (missing +k8s:dropField tag or codegen)", gvk)
					return
				}
				dropOpts := slices.Collect(scheme.DropFieldOptions(gvk))
				if !slices.Contains(dropOpts, gate) {
					t.Errorf("%s DropFieldOptions %v do not reference option %q", gvk, dropOpts, gate)
					return
				}
				versioned, err := scheme.New(gvk)
				if err != nil {
					t.Errorf("failed to instantiate %s: %v", gvk, err)
					return
				}
				if !slices.Contains(slices.Collect(scheme.FeatureGates(versioned)), gate) {
					t.Errorf("%s does not register %q for in-use detection (missing +k8s:featureGate tag or codegen)", gvk, gate)
					return
				}
			}

			r := &gatedFieldRun{
				t:        t,
				tc:       tc,
				scheme:   scheme,
				fg:       fg,
				gvk:      gvk,
				nsScoped: nsScoped,
			}
			if hasCreate && !tc.SkipCreate && len(tc.Subresources) == 0 {
				r.verifyCreate(createStrategy)
			}
			if hasUpdate {
				r.verifyUpdate(updateStrategy)
			}
		})
	}
}

func resolveTargetGVKs(scheme *runtime.Scheme, gk schema.GroupKind, apiVersions []string) ([]schema.GroupVersionKind, error) {
	if len(apiVersions) > 0 {
		out := make([]schema.GroupVersionKind, 0, len(apiVersions))
		for _, v := range apiVersions {
			gvk := schema.GroupVersionKind{Group: gk.Group, Version: v, Kind: gk.Kind}
			if skippedEquivalenceGroupVersions.Has(gvk.GroupVersion().String()) {
				continue
			}
			out = append(out, gvk)
		}
		sort.Slice(out, func(i, j int) bool { return out[i].String() < out[j].String() })
		return out, nil
	}

	gvs := scheme.VersionsForGroupKind(gk)
	var out []schema.GroupVersionKind
	for _, gv := range gvs {
		if gv.Version == runtime.APIVersionInternal || skippedEquivalenceGroupVersions.Has(gv.String()) {
			continue
		}
		out = append(out, gv.WithKind(gk.Kind))
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("no served API versions found for GroupKind %s", gk)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].String() < out[j].String() })
	return out, nil
}

type gatedFieldRun struct {
	t        testing.TB
	tc       FeatureGatedFieldCase
	scheme   *runtime.Scheme
	fg       featuregate.FeatureGate
	gvk      schema.GroupVersionKind
	nsScoped bool
}

func (r *gatedFieldRun) setGate(enabled bool) {
	featuregatetesting.SetFeatureGateDuringTest(r.t, r.fg, r.tc.FeatureGate, enabled)
}

func (r *gatedFieldRun) gateState(state coverage.FeatureGateState) {
	coverage.RecordObservedFeatureGate(r.gvk, string(r.tc.FeatureGate), state)
}

func expect(baseline runtime.Object, edits ...func(runtime.Object)) runtime.Object {
	out := baseline.DeepCopyObject()
	for _, edit := range edits {
		edit(out)
	}
	return out
}

func (r *gatedFieldRun) verifyCreate(strategy rest.RESTCreateStrategy) {
	t := r.t
	t.Helper()
	tc := r.tc
	gate := tc.FeatureGate

	base, _ := cloneWithValidMeta(tc.NewBase(), nil, r.nsScoped)
	withField := base.DeepCopyObject()
	tc.SetField(withField)
	ctx := buildRequestCtx(t, tc.Ctx, r.gvk, nil, "create", r.nsScoped, base)

	create := func(obj runtime.Object) (runtime.Object, error) {
		got := obj.DeepCopyObject()
		return got, rest.BeforeCreate(strategy, ctx, got)
	}

	r.setGate(false)
	baseline, err := create(base)
	if err != nil {
		t.Fatalf("create baseline failed: %v", err)
		return
	}
	if got, err := create(withField); err != nil {
		t.Errorf("create with %s=false failed: %v", gate, err)
	} else if diff := cmp.Diff(baseline, got); diff != "" {
		t.Errorf("create with %s=false did not drop the gated field (-want +got):\n%s", gate, diff)
	} else {
		r.gateState(coverage.FeatureGateDisabled)
	}
	r.observeDrop(ctx, operation.Create, base, withField, nil)

	r.setGate(true)
	baseline, err = create(base)
	if err != nil {
		t.Fatalf("create baseline with %s=true failed: %v", gate, err)
		return
	}
	if got, err := create(withField); err != nil {
		t.Errorf("create with %s=true failed: %v", gate, err)
	} else if diff := cmp.Diff(expect(baseline, tc.SetField), got); diff != "" {
		t.Errorf("create with %s=true did not keep the gated field (-want +got):\n%s", gate, diff)
	} else {
		r.gateState(coverage.FeatureGateEnabled)
	}
	r.observeDrop(ctx, operation.Create, base, withField, nil)
}

func (r *gatedFieldRun) verifyUpdate(strategy rest.RESTUpdateStrategy) {
	t := r.t
	t.Helper()
	tc := r.tc
	gate := tc.FeatureGate
	sub := operation.Request{Subresources: tc.Subresources}.SubresourcePath()

	base, oldBase := cloneWithValidMeta(tc.NewBase(), tc.NewBase(), r.nsScoped)
	withField := base.DeepCopyObject()
	tc.SetField(withField)
	oldWithField := oldBase.DeepCopyObject()
	tc.SetField(oldWithField)
	var withMutated runtime.Object
	if tc.MutateField != nil {
		withMutated = withField.DeepCopyObject()
		tc.MutateField(withMutated)
	}
	ctx := buildRequestCtx(t, tc.Ctx, r.gvk, tc.Subresources, "update", r.nsScoped, base)

	update := func(obj, old runtime.Object) (runtime.Object, error) {
		got := obj.DeepCopyObject()
		return got, rest.BeforeUpdate(strategy, ctx, got, old.DeepCopyObject())
	}

	r.setGate(false)
	baselineDisabled, err := update(base, oldBase)
	if err != nil {
		t.Fatalf("update (%s) baseline failed: %v", sub, err)
		return
	}
	if got, err := update(withField, oldBase); err != nil {
		t.Errorf("update (%s) with %s=false and unused old object failed: %v", sub, gate, err)
	} else if diff := cmp.Diff(baselineDisabled, got); diff != "" {
		t.Errorf("update (%s) with %s=false did not drop the newly added field (-want +got):\n%s", sub, gate, diff)
	} else {
		r.gateState(coverage.FeatureGateDisabled)
	}
	r.observeDrop(ctx, operation.Update, base, withField, oldBase)

	r.setGate(true)
	baselineEnabled, err := update(base, oldBase)
	if err != nil {
		t.Fatalf("update (%s) baseline with %s=true failed: %v", sub, gate, err)
		return
	}
	if got, err := update(withField, oldBase); err != nil {
		t.Errorf("update (%s) with %s=true failed: %v", sub, gate, err)
	} else if diff := cmp.Diff(expect(baselineEnabled, tc.SetField), got); diff != "" {
		t.Errorf("update (%s) with %s=true did not keep the gated field (-want +got):\n%s", sub, gate, diff)
	} else {
		r.gateState(coverage.FeatureGateEnabled)
	}
	r.observeDrop(ctx, operation.Update, base, withField, oldBase)
	if withMutated != nil {
		if got, err := update(withMutated, oldWithField); err != nil {
			t.Errorf("update (%s) mutating the field with %s=true failed: %v", sub, gate, err)
		} else if diff := cmp.Diff(expect(baselineEnabled, tc.SetField, tc.MutateField), got); diff != "" {
			t.Errorf("update (%s) mutating the field with %s=true did not keep the new value (-want +got):\n%s", sub, gate, diff)
		}
	}

	if tc.SkipInUseCheck {
		return
	}

	r.setGate(false)
	wantInUse := expect(baselineDisabled, tc.SetField)
	if got, err := update(withField, oldWithField); err != nil {
		t.Errorf("update (%s) with %s=false and in-use old object failed: %v", sub, gate, err)
	} else if diff := cmp.Diff(wantInUse, got); diff != "" {
		t.Errorf("update (%s) with %s=false dropped the in-use field (-want +got):\n%s", sub, gate, diff)
	} else {
		r.gateState(coverage.FeatureGateInUse)
	}
	r.observeDrop(ctx, operation.Update, base, withField, oldWithField)
	if got, err := update(withField, withField); err != nil {
		t.Errorf("update (%s) with %s=false resubmitting the object unchanged failed: %v", sub, gate, err)
	} else if diff := cmp.Diff(wantInUse, got); diff != "" {
		t.Errorf("update (%s) with %s=false changed an object that was resubmitted unchanged (-want +got):\n%s", sub, gate, diff)
	}
	if withMutated != nil {
		if got, err := update(withMutated, oldWithField); err != nil {
			t.Errorf("update (%s) mutating the in-use field with %s=false failed: %v", sub, gate, err)
		} else if diff := cmp.Diff(expect(baselineDisabled, tc.SetField, tc.MutateField), got); diff != "" {
			t.Errorf("update (%s) mutating the in-use field with %s=false did not keep the new value (-want +got):\n%s", sub, gate, diff)
		}
	}

	if tc.SetStatusInUse != nil && len(tc.Subresources) == 0 {
		baseStatus := base.DeepCopyObject()
		tc.SetStatusInUse(baseStatus)
		oldStatus := oldBase.DeepCopyObject()
		tc.SetStatusInUse(oldStatus)
		withFieldStatus := withField.DeepCopyObject()
		tc.SetStatusInUse(withFieldStatus)
		baselineStatus, err := update(baseStatus, oldStatus)
		if err != nil {
			t.Fatalf("update (%s) baseline with the gate in use only in status failed: %v", sub, err)
			return
		}
		if got, err := update(withFieldStatus, oldStatus); err != nil {
			t.Errorf("update (%s) with %s=false and the gate in use only in status failed: %v", sub, gate, err)
		} else if diff := cmp.Diff(baselineStatus, got); diff != "" {
			t.Errorf("update (%s) with %s=false kept the field because the gate was in use in status; status must not unlock spec (-want +got):\n%s", sub, gate, diff)
		}
	}
}

func (r *gatedFieldRun) observeDrop(ctx context.Context, opType operation.Type, internalBase, internalObj, internalOld runtime.Object) {
	t := r.t
	t.Helper()
	if r.tc.AllowManualDrop || !r.scheme.HasDropFields(r.gvk) {
		return
	}
	vBase, ok := r.toVersion(internalBase)
	if !ok {
		return
	}
	vObj, ok := r.toVersion(internalObj)
	if !ok {
		return
	}
	var vOld runtime.Object
	if internalOld != nil {
		if vOld, ok = r.toVersion(internalOld); !ok {
			return
		}
	}
	var explicit map[string]bool
	if dvs, ok := r.tc.Strategy.(rest.DeclarativeValidationStrategy); ok {
		explicit = dvs.DeclarativeValidationConfig(ctx, internalObj, internalOld).Options
	}
	options, inUse, err := rest.ResolveFeatureGateOptions(r.scheme, r.fg, vObj, vOld, r.tc.Subresources, explicit)
	if err != nil {
		t.Errorf("resolving feature gate options for %s: %v", r.gvk, err)
		return
	}
	op := operation.Operation{
		Type:    opType,
		Request: operation.Request{Subresources: r.tc.Subresources},
		Options: options,
		InUse:   inUse,
	}
	obs := coverage.BeginDropFieldObservation(r.gvk, op.Request.SubresourcePath(), inUse, opType, vObj)
	obs.RestrictToChangedPaths(vBase)
	r.scheme.DropFields(op, vObj)
	obs.Finish(vObj)
}

func (r *gatedFieldRun) toVersion(obj runtime.Object) (runtime.Object, bool) {
	r.t.Helper()
	versioned, err := r.scheme.UnsafeConvertToVersion(obj.DeepCopyObject(), r.gvk.GroupVersion())
	if err != nil {
		r.t.Errorf("failed to convert %T to %s: %v", obj, r.gvk.GroupVersion(), err)
		return nil, false
	}
	return versioned, true
}

func cloneWithValidMeta(obj, oldObj runtime.Object, nsScoped bool) (runtime.Object, runtime.Object) {
	out := obj.DeepCopyObject()
	var oldOut runtime.Object
	if oldObj != nil {
		oldOut = oldObj.DeepCopyObject()
	}

	m, err := meta.Accessor(out)
	if err != nil {
		return out, oldOut
	}
	if m.GetName() == "" && m.GetGenerateName() == "" {
		m.SetName("test-object")
	}
	if m.GetUID() == "" {
		m.SetUID("test-uid")
	}
	if ts := m.GetCreationTimestamp(); ts.IsZero() {
		m.SetCreationTimestamp(fixedTestCreationTime)
	}
	if m.GetGeneration() == 0 {
		m.SetGeneration(1)
	}
	if m.GetResourceVersion() == "" {
		m.SetResourceVersion("1")
	}
	if nsScoped {
		if m.GetNamespace() == "" {
			m.SetNamespace(metav1.NamespaceDefault)
		}
	} else {
		m.SetNamespace("")
	}

	if oldOut != nil {
		if om, err := meta.Accessor(oldOut); err == nil {
			om.SetName(m.GetName())
			om.SetNamespace(m.GetNamespace())
			om.SetUID(m.GetUID())
			om.SetCreationTimestamp(m.GetCreationTimestamp())
			om.SetGeneration(m.GetGeneration())
			om.SetResourceVersion(m.GetResourceVersion())
		}
	}
	return out, oldOut
}

func buildRequestCtx(t testing.TB, base context.Context, gvk schema.GroupVersionKind, subresources []string, verb string, nsScoped bool, obj runtime.Object) context.Context {
	ctx := base
	if ctx == nil {
		ctx = t.Context()
	}
	ri := genericapirequest.RequestInfo{}
	if existing, ok := genericapirequest.RequestInfoFrom(ctx); ok && existing != nil {
		ri = *existing
	}
	ri.APIGroup = gvk.Group
	ri.APIVersion = gvk.Version
	ri.Subresource = strings.Join(subresources, "/")
	ri.Verb = verb
	ri.IsResourceRequest = true
	if ri.Resource == "" {
		ri.Resource = strings.ToLower(gvk.Kind) + "s"
	}
	if nsScoped {
		ns := metav1.NamespaceDefault
		if m, err := meta.Accessor(obj); err == nil && m.GetNamespace() != "" {
			ns = m.GetNamespace()
		}
		ri.Namespace = ns
		ctx = genericapirequest.WithNamespace(ctx, ns)
	} else {
		ri.Namespace = ""
		ctx = genericapirequest.WithNamespace(ctx, "")
	}
	return genericapirequest.WithRequestInfo(ctx, &ri)
}
