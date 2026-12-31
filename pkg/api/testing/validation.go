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

package testing

import (
	"bytes"
	"context"
	"reflect"
	"sort"
	"strconv"
	"strings"
	"testing"

	"sigs.k8s.io/randfill"

	"k8s.io/apimachinery/pkg/api/operation"
	"k8s.io/apimachinery/pkg/api/validate"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/test/coverage"
	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/apimachinery/pkg/util/validation/field"
	genericapirequest "k8s.io/apiserver/pkg/endpoints/request"
	"k8s.io/apiserver/pkg/features"
	"k8s.io/apiserver/pkg/registry/rest"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	validationmetrics "k8s.io/apiserver/pkg/validation"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	"k8s.io/component-base/metrics/legacyregistry"
	"k8s.io/component-base/metrics/testutil"
	"k8s.io/kubernetes/pkg/api/legacyscheme"
)

// skippedEquivalenceGroupVersions opt out of declarative validation
// (+k8s:validation-gen=false) but share an internal type with versions that do
// not. Only intentional opt-outs belong here; any other version missing
// declarative validation should fail the sweep, not be skipped.
var skippedEquivalenceGroupVersions = sets.New("extensions/v1beta1", "events.k8s.io/v1beta1")

// VerifyVersionedValidationEquivalence tests that all versions of an API return equivalent validation errors.
// It accepts optional configuration to handle path normalization across API versions where structures differ.
func VerifyVersionedValidationEquivalence(t *testing.T, obj, old runtime.Object, testConfigs ...ValidationTestConfig) {
	t.Helper()

	opts := &validationOption{}
	for _, testcfg := range testConfigs {
		testcfg(opts)
	}

	// Accumulate errors from all versioned validation, per version.
	all := map[string]field.ErrorList{}
	accumulate := func(t *testing.T, gv string, errs field.ErrorList) {
		// Skip group/versions excluded from the equivalence sweep
		// (see skippedEquivalenceGroupVersions).
		if skippedEquivalenceGroupVersions.Has(gv) {
			return
		}
		// If normalization rules are provided, apply them to the field paths of generated errors.
		// This allows comparing errors between API versions that have structural differences
		// (e.g. flattened vs nested fields).
		// We must normalize in place before sorting.
		for i := range errs {
			currentPath := errs[i].Field
			for _, rule := range opts.NormalizationRules {
				normalized := rule.Regexp.ReplaceAllString(currentPath, rule.Replacement)
				if normalized != currentPath {
					errs[i].Field = normalized
					// Apply only the first matching rule per error
					break
				}
			}
		}

		// Re-sort the error list based primarily on the normalized field paths
		// to ensure errors align correctly during index-by-index comparison,
		// regardless of their original structure.
		sort.Slice(errs, func(i, j int) bool {
			if errs[i].Field != errs[j].Field {
				return errs[i].Field < errs[j].Field
			}
			// Secondary sort by full error string for determinism when fields are equal
			return errs[i].Error() < errs[j].Error()
		})
		all[gv] = errs
	}
	// Convert versioned object to internal format before validation.
	// runtimetest.RunValidationForEachVersion requires unversioned (internal) objects as input.
	internalObj, err := convertToInternal(t, legacyscheme.Scheme, obj)
	if err != nil {
		t.Fatal(err)
	}
	if internalObj == nil {
		return
	}
	// We do fuzzing on the internal version of the object.
	// This is because custom fuzzing function are only
	// supported for internal objects.
	// Fuzz the internal object if a fuzzer is provided.
	if opts.Fuzzer != nil {
		opts.Fuzzer.Fill(internalObj)
	}
	kinds, _, err := legacyscheme.Scheme.ObjectKinds(obj)
	if err != nil {
		t.Fatal(err)
	}
	if len(kinds) == 0 {
		t.Fatalf("no kind found for %T", obj)
	}
	kind := kinds[0].Kind
	if old == nil {
		runValidationForEachVersion(t, legacyscheme.Scheme, opts.Options, internalObj, nil, accumulate, opts.IgnoreObjectConversionErrors, opts.SubResources...)
	} else {
		// Convert old versioned object to internal format before validation.
		internalOld, err := convertToInternal(t, legacyscheme.Scheme, old)
		if err != nil {
			t.Fatal(err)
		}
		if internalOld == nil {
			return
		}
		// Fuzz the internal old object if a fuzzer is provided.
		if opts.Fuzzer != nil {
			opts.Fuzzer.Fill(internalOld)
		}
		runValidationForEachVersion(t, legacyscheme.Scheme, opts.Options, internalObj, internalOld, accumulate, opts.IgnoreObjectConversionErrors, opts.SubResources...)
	}

	// Make a copy so we can modify it.
	other := map[string]field.ErrorList{}
	// Index for nicer output.
	keys := []string{}
	for k, v := range all {
		other[k] = v
		keys = append(keys, k)
	}
	sort.Strings(keys)

	// Compare each lhs to each rhs.
	for _, lk := range keys {
		lv := all[lk]
		// remove lk since to prevent comparison to itself and because this
		// iteration will compare it to any version it has not yet been
		// compared to. e.g. [1, 2, 3] vs. [1, 2, 3] yields:
		//   1 vs. 2
		//   1 vs. 3
		//   2 vs. 3
		delete(other, lk)
		// don't compare to ourself
		for _, rk := range keys {
			rv, found := other[rk]
			if !found {
				continue // done already
			}

			lGV, err := schema.ParseGroupVersion(lk)
			if err != nil {
				t.Fatal(err)
			}
			lGVK := lGV.WithKind(kind)
			rGV, err := schema.ParseGroupVersion(rk)
			if err != nil {
				t.Fatal(err)
			}
			rGVK := rGV.WithKind(kind)
			// remove items from lv that we don't expect in rk
			// shadow lv so this only applies to this loop.
			lv := omitErrorsForPaths(lv, opts.OmittedFieldPaths[rGVK])
			// remove items from rv we don't expect in lk
			rv = omitErrorsForPaths(rv, opts.OmittedFieldPaths[lGVK])

			if len(lv) != len(rv) {
				t.Errorf("different error count (%d vs. %d)\n%s: %v\n%s: %v", len(lv), len(rv), lk, fmtErrs(lv), rk, fmtErrs(rv))
				continue
			}
			next := false
			for i := range lv {
				// We don't use reflect.DeepEqual here because unversioned and versioned
				// validation might have different bad values (e.g. pointer vs value).
				// We also don't use ErrorMatcher here because it doesn't handle re-sorting
				// required after normalization in multi-error scenarios within this specific loop structure.
				l, r := lv[i], rv[i]
				// Compare field (already normalized), type, detail, and origin.
				if l.Type != r.Type || l.Field != r.Field || l.Detail != r.Detail || l.Origin != r.Origin {
					t.Errorf("different errors at index %d\n%s: %v\n%s: %v", i, lk, l.Error(), rk, r.Error())
					next = true
				}
			}
			if next {
				t.Errorf("complete error lists for context:\n%s: %v\n%s: %v", lk, fmtErrs(lv), rk, fmtErrs(rv))
				continue
			}
		}
	}
}

// omitErrorsForPaths drops errors whose field path equals, or is nested under, any of omittedFieldPaths.
func omitErrorsForPaths(errs field.ErrorList, omittedFieldPaths []string) field.ErrorList {
	var retainedErrs field.ErrorList
	for i := range errs {
		currentPath := errs[i].Field
		omitted := false
		for _, omittedFieldPath := range omittedFieldPaths {
			if currentPath == omittedFieldPath {
				omitted = true
				break
			}
			if strings.HasPrefix(currentPath, omittedFieldPath) {
				nextChar := currentPath[len(omittedFieldPath)]
				if nextChar == '.' || nextChar == '[' {
					omitted = true
					break
				}
			}
		}
		if !omitted {
			retainedErrs = append(retainedErrs, errs[i])
		}
	}
	return retainedErrs
}

// helper for nicer output
func fmtErrs(errs field.ErrorList) string {
	if len(errs) == 0 {
		return "<no errors>"
	}
	if len(errs) == 1 {
		return strconv.Quote(errs[0].Error())
	}
	buf := bytes.Buffer{}
	for _, e := range errs {
		buf.WriteString("\n\t")
		buf.WriteString(strconv.Quote(e.Error()))
	}

	return buf.String()
}

// runValidationForEachVersion validates each served version of an internal
// object.
func runValidationForEachVersion(t *testing.T, scheme *runtime.Scheme, explicit map[string]bool, unversioned, unversionedOld runtime.Object, fn func(*testing.T, string, field.ErrorList), ignoreConversionErrors bool, subresources ...string) {
	t.Helper()
	unversionedGVKs, _, err := scheme.ObjectKinds(unversioned)
	if err != nil {
		t.Fatal(err)
	}
	for _, unversionedGVK := range unversionedGVKs {
		if unversionedGVK.Version != runtime.APIVersionInternal {
			continue
		}
		for _, gv := range scheme.VersionsForGroupKind(unversionedGVK.GroupKind()) {
			if gv.Version == runtime.APIVersionInternal {
				continue
			}
			gvk := gv.WithKind(unversionedGVK.Kind)
			t.Run(gvk.String(), func(t *testing.T) {
				versioned, ok := convertInternalToGVK(t, scheme, unversioned, gvk, ignoreConversionErrors)
				if !ok {
					return
				}
				var versionedOld runtime.Object
				if unversionedOld != nil {
					versionedOld, ok = convertInternalToGVK(t, scheme, unversionedOld, gvk, ignoreConversionErrors)
					if !ok {
						return
					}
				}
				options, inUse, err := rest.ResolveFeatureGateOptions(scheme, utilfeature.DefaultFeatureGate, versioned, versionedOld, subresources, explicit)
				if err != nil {
					t.Fatalf("resolving feature gate options for %s: %v", gvk, err)
				}
				op := operation.Operation{
					Type:    operation.Create,
					Request: operation.Request{Subresources: subresources},
					Options: options,
					InUse:   inUse,
				}
				if versionedOld != nil {
					op.Type = operation.Update
				}
				fn(t, gv.String(), scheme.ValidateOperation(context.Background(), op, versioned, versionedOld))
			})
		}
	}
}

func convertInternalToGVK(t *testing.T, scheme *runtime.Scheme, unversioned runtime.Object, gvk schema.GroupVersionKind, ignoreConversionErrors bool) (runtime.Object, bool) {
	t.Helper()
	versioned, err := scheme.New(gvk)
	if err != nil {
		t.Fatal(err)
	}
	if err := scheme.Convert(unversioned, versioned, nil); err != nil {
		if ignoreConversionErrors {
			t.Skipf("Failed to convert object from internal type to %s: %v", gvk.Version, err)
			return nil, false
		}
		t.Fatal(err)
	}
	return versioned, true
}

func convertToInternal(t *testing.T, scheme *runtime.Scheme, obj runtime.Object) (runtime.Object, error) {
	t.Helper()

	gvks, _, err := scheme.ObjectKinds(obj)
	if err != nil {
		t.Fatal(err)
	}
	if len(gvks) == 0 {
		t.Fatal("no GVKs found for object")
	}
	gvk := gvks[0]
	if gvk.Version == runtime.APIVersionInternal {
		return obj, nil
	}
	gvk.Version = runtime.APIVersionInternal
	if !scheme.Recognizes(gvk) {
		t.Logf("no internal object found for GroupKind %s", gvk.GroupKind().String())
		return nil, nil
	}
	return scheme.ConvertToVersion(obj, schema.GroupVersion{Group: gvk.Group, Version: runtime.APIVersionInternal})
}

type ValidationTestConfig func(*validationOption)

// validationOptions encapsulates optional parameters for validation equivalence tests.
type validationOption struct {
	// SubResources are the subresources to validate.
	SubResources []string
	// NormalizationRules are the rules to apply to field paths before comparison.
	NormalizationRules []field.NormalizationRule

	// OmittedFieldPaths maps a GVK to field paths that do not exist in that version. When comparing
	// another version against this GVK, errors at (or nested under) these paths are dropped.
	// Paths are matched after NormalizationRules have been applied.
	OmittedFieldPaths map[schema.GroupVersionKind][]string

	// IgnoreObjectConversions skips the tests if the conversion from the internal object
	// to the versioned object fails.
	IgnoreObjectConversionErrors bool

	// Fuzzer is the fuzzer to use for generating test objects.
	Fuzzer *randfill.Filler

	// Options are the validation options to apply.
	Options map[string]bool
}

func WithOptions(options map[string]bool) ValidationTestConfig {
	return func(o *validationOption) {
		o.Options = options
	}
}

func WithSubResources(subResources ...string) ValidationTestConfig {
	return func(o *validationOption) {
		o.SubResources = subResources
	}
}

func WithNormalizationRules(rules ...field.NormalizationRule) ValidationTestConfig {
	return func(o *validationOption) {
		o.NormalizationRules = rules
	}
}

func WithOmittedFieldPaths(paths map[schema.GroupVersionKind][]string) ValidationTestConfig {
	return func(o *validationOption) {
		o.OmittedFieldPaths = paths
	}
}

func WithIgnoreObjectConversionErrors() ValidationTestConfig {
	return func(o *validationOption) {
		o.IgnoreObjectConversionErrors = true
	}
}

func WithFuzzer(fuzzer *randfill.Filler) ValidationTestConfig {
	return func(o *validationOption) {
		o.Fuzzer = fuzzer
	}
}

// VerifyValidationEquivalence provides a helper for testing the migration from
// hand-written imperative validation to declarative validation. It ensures that
// the validation logic remains consistent across enforcement modes.
//
// The function operates by running the provided validation function under three scenarios:
//  1. With DeclarativeValidation and DeclarativeValidationBeta feature gates enabled,
//     using the new declarative validation rules (Beta stage).
//  2. With DeclarativeValidation enabled and DeclarativeValidationBeta disabled,
//     using the new declarative validation rules (Standard stage).
//  3. With all declarative rules enforced (including Alpha), ensuring that the full set of
//     declarative validations is correctly implemented (testing only).
//
// It checks the errors against an expected set in each scenario.
// It compares errors by field, origin and type; all three should match to be called equivalent.
// It also make sure all versions of the given API returns equivalent errors.
func VerifyValidationEquivalence(t *testing.T, ctx context.Context, obj runtime.Object, strategy rest.RESTCreateStrategy, expectedErrs field.ErrorList, testConfigs ...ValidationTestConfig) {
	t.Helper()
	opts := &validationOption{}
	for _, testcfg := range testConfigs {
		testcfg(opts)
	}

	verifyValidationEquivalence(t, expectedErrs, func(c context.Context) field.ErrorList {
		return rest.ValidateCreate(c, obj, strategy)
	}, ctx, opts, obj)
	// Fall back to the strategy's declared options for the cross-version check, unless
	// the caller supplied its own.
	if opts.Options == nil {
		if dvs, ok := strategy.(rest.DeclarativeValidationStrategy); ok {
			testConfigs = append(testConfigs, WithOptions(dvs.DeclarativeValidationConfig(ctx, obj, nil).Options))
		}
	}
	VerifyVersionedValidationEquivalence(t, obj, nil, testConfigs...)
}

// VerifyUpdateValidationEquivalence provides a helper for testing the migration from
// hand-written imperative validation to declarative validation for update operations.
// It ensures that the validation logic remains consistent across enforcement modes.
//
// The function operates by running the provided validation function under three scenarios:
//  1. With DeclarativeValidation and DeclarativeValidationBeta feature gates enabled,
//     using the new declarative validation rules (Beta stage).
//  2. With DeclarativeValidation enabled and DeclarativeValidationBeta disabled,
//     using the new declarative validation rules (Standard stage).
//  3. With all declarative rules enforced (including Alpha), ensuring that the full set of
//     declarative validations is correctly implemented (testing only).
//
// It checks the errors against an expected set in each scenario.
// It compares errors by field, origin and type; all three should match to be called equivalent.
// It also make sure all versions of the given API returns equivalent errors.
func VerifyUpdateValidationEquivalence(t *testing.T, ctx context.Context, obj, old runtime.Object, strategy rest.RESTUpdateStrategy, expectedErrs field.ErrorList, testConfigs ...ValidationTestConfig) {
	t.Helper()
	opts := &validationOption{}
	for _, testcfg := range testConfigs {
		testcfg(opts)
	}

	verifyValidationEquivalence(t, expectedErrs, func(c context.Context) field.ErrorList {
		return rest.ValidateUpdate(c, obj, old, strategy)
	}, ctx, opts, obj)
	// Fall back to the strategy's declared options for the cross-version check, unless
	// the caller supplied its own.
	if opts.Options == nil {
		if dvs, ok := strategy.(rest.DeclarativeValidationStrategy); ok {
			testConfigs = append(testConfigs, WithOptions(dvs.DeclarativeValidationConfig(ctx, obj, old).Options))
		}
	}
	VerifyVersionedValidationEquivalence(t, obj, old, testConfigs...)
}

// VerifyValidationEquivalenceFunc is a variant of VerifyValidationEquivalence
// for callers that produce handwritten and declarative validation errors directly, rather
// than through a RESTCreateStrategy. The validate closure should return the combined
// ErrorList for (ctx, obj).
func VerifyValidationEquivalenceFunc(t *testing.T, ctx context.Context, obj runtime.Object, validate func(ctx context.Context, obj runtime.Object) field.ErrorList, expectedErrs field.ErrorList, testConfigs ...ValidationTestConfig) {
	t.Helper()
	opts := &validationOption{}
	for _, testcfg := range testConfigs {
		testcfg(opts)
	}

	verifyValidationEquivalence(t, expectedErrs, func(c context.Context) field.ErrorList {
		return validate(c, obj)
	}, ctx, opts, obj)
	VerifyVersionedValidationEquivalence(t, obj, nil, testConfigs...)
}

// VerifyUpdateValidationEquivalenceFunc is a variant of VerifyUpdateValidationEquivalence
// for callers that produce handwritten and declarative validation errors directly, rather
// than through a RESTUpdateStrategy. The validate closure should return the combined
// ErrorList for (ctx, obj, old).
func VerifyUpdateValidationEquivalenceFunc(t *testing.T, ctx context.Context, obj, old runtime.Object, validate func(ctx context.Context, obj, old runtime.Object) field.ErrorList, expectedErrs field.ErrorList, testConfigs ...ValidationTestConfig) {
	t.Helper()
	opts := &validationOption{}
	for _, testcfg := range testConfigs {
		testcfg(opts)
	}

	verifyValidationEquivalence(t, expectedErrs, func(c context.Context) field.ErrorList {
		return validate(c, obj, old)
	}, ctx, opts, obj)
	VerifyVersionedValidationEquivalence(t, obj, old, testConfigs...)
}

// verifyValidationEquivalence is a generic helper that verifies validation equivalence across declarative enforcement modes.
func verifyValidationEquivalence(t *testing.T, expectedErrs field.ErrorList, runValidations func(context.Context) field.ErrorList, ctx context.Context, opt *validationOption, obj runtime.Object) {
	t.Helper()

	// Reset metrics to ensure a clean state for mismatch checking
	legacyregistry.Reset()
	defer legacyregistry.Reset()

	// The errOutputMatcher is used to verify the output matches the expected errors in test cases.
	errOutputMatcher := field.ErrorMatcher{}.ByType().ByOrigin().ByFieldNormalized(opt.NormalizationRules)

	// 1. Declarative Validation with Beta Gate Enabled
	t.Run("with declarative validation (Beta enabled)", func(t *testing.T) {
		validationmetrics.ResetValidationMetricsInstance()
		featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
			features.DeclarativeValidationBeta: true,
		})
		errs := runValidations(ctx)

		if len(expectedErrs) > 0 {
			errOutputMatcher.Test(t, expectedErrs, errs)
		} else if len(errs) != 0 {
			t.Errorf("expected no errors, but got: %v", errs)
		}

		// Ensure no mismatches were logged/metrics incremented
		testutil.AssertVectorCount(t, "apiserver_validation_declarative_validation_mismatch_total", nil, 0)
	})

	// 2. Declarative Validation with Beta Gate Disabled
	t.Run("with declarative validation (Beta disabled)", func(t *testing.T) {
		validationmetrics.ResetValidationMetricsInstance()
		featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
			features.DeclarativeValidationBeta: false,
		})
		errs := runValidations(ctx)

		if len(expectedErrs) > 0 {
			errOutputMatcher.Test(t, expectedErrs, errs)
		} else if len(errs) != 0 {
			t.Errorf("expected no errors, but got: %v", errs)
		}

		// Ensure no mismatches were logged/metrics incremented
		testutil.AssertVectorCount(t, "apiserver_validation_declarative_validation_mismatch_total", nil, 0)
	})

	// 3. Declarative Validation with All Rules Enforced (Testing Only)
	// This sub-test ensures that all declarative validation rules (including those marked as Alpha)
	// are correctly implemented and match the expected errors. It uses a special context
	// to force enforcement of all declarative rules and filter out their handwritten counterparts.
	t.Run("with declarative validation (All Rules Enforced)", func(t *testing.T) {
		validationmetrics.ResetValidationMetricsInstance()
		// We don't strictly need to set feature gates here as the context override should force enforcement,
		// but setting them ensures a consistent environment.
		featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
			features.DeclarativeValidationBeta: true,
		})
		testCtx := validate.WithAllDeclarativeEnforcedForTest(ctx)
		allDeclarativeErrs := runValidations(testCtx)

		// Record the declarative-validation rules observed in this subtest so
		// AssertDeclarativeCoverage (in TestMain) can confirm every declared
		// rule was exercised by at least one test case.
		recordObservedRules(testCtx, obj, allDeclarativeErrs)

		// In this mode, strategy.go validation remove all hand written validations errors which are marked covered by declarative validations.
		// so we have to filter out errors which are filtered out by strategy.go.
		// This is because declarative validations do not return those errors due to short circuiting of validations at the parent node.
		filteredExpectedErrors := make(field.ErrorList, 0, len(expectedErrs))
		for _, err := range expectedErrs {
			if !err.ShortCircuitedInDeclarative {
				filteredExpectedErrors = append(filteredExpectedErrors, err)
			}
		}
		// The matcher here is more specific to ensure that errors from Alpha rules
		// are included and matched correctly.
		// This also ensure that errors are coming from the declarative validations only.
		dvErrorMatcher := errOutputMatcher.ByValidationStabilityLevel().BySource()
		if len(filteredExpectedErrors) > 0 {
			dvErrorMatcher.Test(t, filteredExpectedErrors, allDeclarativeErrs)
		} else if len(allDeclarativeErrs) != 0 {
			t.Errorf("expected no errors, but got: %v", allDeclarativeErrs)
		}

		// Ensure no mismatches were logged/metrics incremented
		testutil.AssertVectorCount(t, "apiserver_validation_declarative_validation_mismatch_total", nil, 0)
	})
}

// recordObservedRules extracts the GVK for obj (preferring the scheme's
// canonical Kind, falling back to the Go type name) and forwards every error
// to coverage.RecordObservedRules.
func recordObservedRules(ctx context.Context, obj runtime.Object, errs field.ErrorList) {
	info, ok := genericapirequest.RequestInfoFrom(ctx)
	if !ok {
		return
	}
	kind := reflect.TypeOf(obj).Elem().Name()
	if gvks, _, err := legacyscheme.Scheme.ObjectKinds(obj); err == nil && len(gvks) > 0 {
		kind = gvks[0].Kind
	}
	gvk := schema.GroupVersionKind{Group: info.APIGroup, Version: info.APIVersion, Kind: kind}
	coverage.RecordObservedRules(gvk, errs)
}
