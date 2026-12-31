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
	"bytes"
	"context"
	"fmt"
	"maps"
	"reflect"
	"regexp"
	"slices"
	"strings"
	"testing"

	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/operation"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/conversion"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/util/validation/field"
	"k8s.io/apimachinery/pkg/util/version"
	genericapirequest "k8s.io/apiserver/pkg/endpoints/request"
	"k8s.io/apiserver/pkg/features"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/apiserver/pkg/validation"
	"k8s.io/component-base/featuregate"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	"k8s.io/component-base/metrics/legacyregistry"
	"k8s.io/component-base/metrics/testutil"
	"k8s.io/klog/v2"
)

func TestValidateDeclaratively(t *testing.T) {
	valid := &Pod{
		TypeMeta: metav1.TypeMeta{
			APIVersion: "v1",
			Kind:       "Pod",
		},
		ObjectMeta: metav1.ObjectMeta{
			Name: "test",
		},
	}

	invalidRestartPolicy := &Pod{
		TypeMeta: metav1.TypeMeta{
			APIVersion: "v1",
			Kind:       "Pod",
		},
		ObjectMeta: metav1.ObjectMeta{
			Name: "test",
		},
		RestartPolicy: "INVALID",
	}

	invalidRestartPolicyErr := field.Invalid(field.NewPath("spec", "restartPolicy"), "", "Invalid value").WithOrigin("invalid-test")
	mutatedRestartPolicyErr := field.Invalid(field.NewPath("spec", "restartPolicy"), "", "Immutable field").WithOrigin("immutable-test")
	invalidStatusErr := field.Invalid(field.NewPath("status", "conditions"), "", "Invalid condition").WithOrigin("invalid-condition")
	invalidIfOptionErr := field.Invalid(field.NewPath("spec", "restartPolicy"), "", "Invalid when option is set").WithOrigin("invalid-when-option-set")
	invalidSubresourceErr := field.InternalError(nil, fmt.Errorf("unexpected error parsing subresource path: %w", fmt.Errorf("invalid subresource path: %s", "invalid/status")))

	testCases := []struct {
		name        string
		object      runtime.Object
		oldObject   runtime.Object
		subresource string
		options     map[string]bool
		expected    field.ErrorList
	}{
		{
			name:     "create",
			object:   invalidRestartPolicy,
			expected: field.ErrorList{invalidRestartPolicyErr},
		},
		{
			name:      "update",
			object:    invalidRestartPolicy,
			oldObject: valid,
			expected:  field.ErrorList{invalidRestartPolicyErr, mutatedRestartPolicyErr},
		},
		{
			name:        "update subresource with declarative validation",
			subresource: "status",
			object:      valid,
			oldObject:   valid,
			expected:    field.ErrorList{invalidStatusErr},
		},
		{
			name:        "update subresource without declarative validation",
			subresource: "scale",
			object:      valid,
			oldObject:   valid,
			expected:    field.ErrorList{}, // Expect no errors if there is no registered validation
		},
		{
			name:        "invalid subresource",
			subresource: "/invalid/status",
			object:      valid,
			oldObject:   valid,
			expected:    field.ErrorList{invalidSubresourceErr},
		},
		{
			name:     "update with option",
			options:  map[string]bool{"option1": true},
			object:   valid,
			expected: field.ErrorList{invalidIfOptionErr},
		},
	}

	ctx := context.Background()

	internalGV := schema.GroupVersion{Group: "", Version: runtime.APIVersionInternal}
	v1GV := schema.GroupVersion{Group: "", Version: "v1"}

	scheme := runtime.NewScheme()
	scheme.AddKnownTypes(internalGV, &Pod{})
	scheme.AddKnownTypes(v1GV, &v1.Pod{})

	scheme.AddValidationFunc(&v1.Pod{}, func(ctx context.Context, op operation.Operation, object, oldObject any) field.ErrorList {
		results := field.ErrorList{}
		if enabled, _ := op.HasOption("option1"); enabled {
			results = append(results, invalidIfOptionErr)
		}
		if slices.Equal(op.Request.Subresources, []string{"status"}) {
			results = append(results, invalidStatusErr)
		}
		if op.Type == operation.Update && object.(*v1.Pod).Spec.RestartPolicy != oldObject.(*v1.Pod).Spec.RestartPolicy {
			results = append(results, mutatedRestartPolicyErr)
		}
		if object.(*v1.Pod).Spec.RestartPolicy == "INVALID" {
			results = append(results, invalidRestartPolicyErr)
		}
		return results
	})
	err := scheme.AddConversionFunc(&Pod{}, &v1.Pod{}, func(a, b interface{}, scope conversion.Scope) error {
		if in, ok := a.(*Pod); ok {
			if out, ok := b.(*v1.Pod); ok {
				out.APIVersion = in.APIVersion
				out.Kind = in.Kind
				out.Spec.RestartPolicy = v1.RestartPolicy(in.RestartPolicy)
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}

	for _, tc := range testCases {
		ctx = genericapirequest.WithRequestInfo(ctx, &genericapirequest.RequestInfo{
			APIGroup:    "",
			APIVersion:  "v1",
			Subresource: tc.subresource,
		})
		t.Run(tc.name, func(t *testing.T) {

			cfg := &ValidationConfigOption{
				DeclarativeValidationConfig: DeclarativeValidationConfig{Options: tc.options},
			}
			if tc.oldObject == nil {
				cfg.OpType = operation.Create
			} else {
				cfg.OpType = operation.Update
			}
			results := runDeclarativeValidationWithRecover(ctx, scheme, tc.object, tc.oldObject, cfg)
			matcher := field.ErrorMatcher{}.ByType().ByField().ByOrigin()
			matcher.Test(t, tc.expected, results)
		})
	}
}

// Fake internal pod type, since core.Pod cannot be imported by this package
type Pod struct {
	metav1.TypeMeta   `json:""`
	metav1.ObjectMeta `json:"metadata,omitempty"`
	RestartPolicy     string `json:"restartPolicy"`
}

func (Pod) GetObjectKind() schema.ObjectKind { return schema.EmptyObjectKind }

func (p Pod) DeepCopyObject() runtime.Object {
	return &Pod{
		TypeMeta: metav1.TypeMeta{
			APIVersion: p.APIVersion,
			Kind:       p.Kind,
		},
		ObjectMeta: metav1.ObjectMeta{
			Name:      p.Name,
			Namespace: p.Namespace,
		},
		RestartPolicy: p.RestartPolicy,
	}
}

// TestGatherDeclarativeValidationMismatches tests all mismatch
// scenarios across imperative and declarative errors for
// the gatherDeclarativeValidationMismatches function
func TestGatherDeclarativeValidationMismatches(t *testing.T) {
	pathStandard := field.NewPath("spec", "standard")
	pathBeta := field.NewPath("spec", "beta")
	pathAlpha := field.NewPath("spec", "alpha")
	pathOther := field.NewPath("spec", "other")

	// Standard Errors
	errHVStandard := field.Invalid(pathStandard, "val", "impStandard").MarkCoveredByDeclarative().WithOrigin("min")
	errDVStandard := field.Invalid(pathStandard, "val", "decStandard").WithOrigin("min")

	// Beta Errors
	errHVBeta := field.Invalid(pathBeta, "val", "impBeta").MarkCoveredByDeclarative().MarkBeta().WithOrigin("min")

	// Alpha Errors
	errDVAlpha := field.Invalid(pathAlpha, "val", "decAlpha").MarkAlpha().WithOrigin("min")
	// Note: No HV Alpha by convention, so if it exists it would be a mismatch if DV is missing.
	// But we usually don't mark HV as covered for Alpha rules.

	// Normalization / Fuzzy match helpers
	errDVStandardDiffDetail := field.Invalid(pathStandard, "val", "decStandardDiffDetail").WithOrigin("min")
	errDVStandardDiffPath := field.Invalid(field.NewPath("spec", "standardAliased"), "val", "decStandard").WithOrigin("min")

	const (
		authoritativeMsg = "This difference should not affect system operation since hand written validation is authoritative."
		disableBetaMsg   = "Consider disabling the DeclarativeValidationBeta feature gate to keep data persisted in etcd consistent with prior versions of Kubernetes."
	)

	testCases := []struct {
		name                    string
		imperativeErrors        field.ErrorList
		declarativeErrors       field.ErrorList
		enforced                bool
		expectMismatches        bool
		expectDetailsContaining []string
		normalizedRules         []field.NormalizationRule
		shortCircuitMismatch    bool
	}{
		{
			name:              "No errors - no mismatch",
			imperativeErrors:  field.ErrorList{},
			declarativeErrors: field.ErrorList{},
			expectMismatches:  false,
		},
		{
			name:              "Clean match - no mismatch",
			imperativeErrors:  field.ErrorList{errHVStandard},
			declarativeErrors: field.ErrorList{errDVStandard},
			expectMismatches:  false,
		},
		{
			name:              "Mismatch: Missing DV (Standard) + Enforced -> Disable Beta Gate",
			imperativeErrors:  field.ErrorList{errHVStandard},
			declarativeErrors: field.ErrorList{},
			enforced:          true,
			expectMismatches:  true,
			expectDetailsContaining: []string{
				"unmatched error(s) found",
				"spec.standard",
				disableBetaMsg,
			},
		},
		{
			name:              "Mismatch: Extra DV (Standard) + Not Enforced -> HV Authoritative",
			imperativeErrors:  field.ErrorList{},
			declarativeErrors: field.ErrorList{errDVStandard},
			enforced:          false,
			expectMismatches:  true,
			expectDetailsContaining: []string{
				"extra error(s) found",
				"spec.standard",
				authoritativeMsg,
			},
		},
		{
			name:              "Mismatch: Missing DV (Beta) + Enforced -> Disable Beta Gate",
			imperativeErrors:  field.ErrorList{errHVBeta},
			declarativeErrors: field.ErrorList{},
			enforced:          true,
			expectMismatches:  true,
			expectDetailsContaining: []string{
				"unmatched error(s) found",
				"spec.beta",
				disableBetaMsg,
			},
		},
		{
			name:              "Mismatch: Extra DV (Alpha) + Enforced -> HV Authoritative (Override)",
			imperativeErrors:  field.ErrorList{},
			declarativeErrors: field.ErrorList{errDVAlpha},
			enforced:          true,
			expectMismatches:  true,
			expectDetailsContaining: []string{
				"extra error(s) found",
				"spec.alpha",
				authoritativeMsg,
			},
		},
		{
			name:              "Fuzzy matching (different detail) - no mismatch",
			imperativeErrors:  field.ErrorList{errHVStandard},
			declarativeErrors: field.ErrorList{errDVStandardDiffDetail},
			expectMismatches:  false,
		},
		{
			name:              "Field normalization - no mismatch",
			imperativeErrors:  field.ErrorList{errHVStandard},
			declarativeErrors: field.ErrorList{errDVStandardDiffPath},
			normalizedRules: []field.NormalizationRule{
				{
					Regexp:      regexp.MustCompile(`spec.standardAliased`),
					Replacement: "spec.standard",
				},
			},
			expectMismatches: false,
		},
		{
			name:              "Multiple mismatches - combined log info",
			imperativeErrors:  field.ErrorList{errHVBeta},
			declarativeErrors: field.ErrorList{errDVAlpha},
			enforced:          true,
			expectMismatches:  true,
			expectDetailsContaining: []string{
				"unmatched error(s) found",
				"spec.beta",
				disableBetaMsg,
				"extra error(s) found",
				"spec.alpha",
				authoritativeMsg,
			},
		},
		{
			name: "Uncovered HV error - no mismatch (ignored)",
			imperativeErrors: field.ErrorList{
				field.Invalid(pathOther, "val", "other").WithOrigin("min"),
			},
			declarativeErrors: field.ErrorList{},
			expectMismatches:  false,
		},
		{
			name: "Short-circuit match: DV parent covers HV parent and child",
			imperativeErrors: field.ErrorList{
				field.Invalid(pathStandard, "val", "immutable").MarkCoveredByDeclarative().WithOrigin("immutable"),
				field.Required(pathStandard.Child("kind"), "val").MarkCoveredByDeclarative().WithOrigin("min"),
			},
			declarativeErrors: field.ErrorList{
				func() *field.Error {
					e := field.Invalid(pathStandard, "val", "immutable").WithOrigin("immutable")
					e.ShortCircuit = true
					return e
				}(),
			},
			expectMismatches:     false,
			shortCircuitMismatch: true,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			details := gatherDeclarativeValidationMismatches(tc.imperativeErrors, tc.declarativeErrors, tc.enforced, ValidationConfigOption{
				DeclarativeValidationConfig: DeclarativeValidationConfig{
					NormalizationRules:   tc.normalizedRules,
					ShortCircuitMismatch: tc.shortCircuitMismatch,
				},
			})
			// Check if mismatches were found if expected
			if tc.expectMismatches && len(details) == 0 {
				t.Errorf("Expected mismatches but got none")
			}
			// Check if details contain expected text
			detailsStr := strings.Join(details, " ")
			for _, expectedContent := range tc.expectDetailsContaining {
				if !strings.Contains(detailsStr, expectedContent) {
					t.Errorf("Expected details to contain: %q, but they didn't.\nDetails were:\n%s",
						expectedContent, strings.Join(details, "\n"))
				}
			}
			// If we don't expect any details, make sure none provided
			if len(tc.expectDetailsContaining) == 0 && len(details) > 0 {
				t.Errorf("Expected no details, but got %d details: %v", len(details), details)
			}
		})
	}
}

// TestCompareDeclarativeErrorsAndEmitMismatches tests expected
// logging of mismatch information given match & mismatch error conditions.
func TestCompareDeclarativeErrorsAndEmitMismatches(t *testing.T) {
	replicasPath := field.NewPath("spec").Child("replicas")
	minReadySecondsPath := field.NewPath("spec").Child("minReadySeconds")

	errA := field.Invalid(replicasPath, nil, "regular error A")
	errB := field.Invalid(minReadySecondsPath, -1, "covered error B").WithOrigin("minimum")
	coveredErrB := field.Invalid(minReadySecondsPath, -1, "covered error B").WithOrigin("minimum")
	coveredErrB.CoveredByDeclarative = true

	testCases := []struct {
		name            string
		imperativeErrs  field.ErrorList
		declarativeErrs field.ErrorList
		enforced        bool
		expectLogs      bool
		expectedRegex   string
	}{
		{
			name:            "mismatched errors, log info",
			imperativeErrs:  field.ErrorList{coveredErrB},
			declarativeErrs: field.ErrorList{errA},
			enforced:        true,
			expectLogs:      true,
			// logs have a prefix of the form - E0309 21:05:33.865030 1926106 validate.go:199]
			expectedRegex: "E.*Unexpected difference between hand written validation and declarative validation error results.*Consider disabling the DeclarativeValidationBeta feature gate to keep data persisted in etcd consistent with prior versions of Kubernetes",
		},
		{
			name:            "matching errors, don't log info",
			imperativeErrs:  field.ErrorList{coveredErrB},
			declarativeErrs: field.ErrorList{errB},
			enforced:        true,
			expectLogs:      false,
			expectedRegex:   "",
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			var buf bytes.Buffer
			klog.SetOutput(&buf)
			klog.LogToStderr(false)
			defer klog.LogToStderr(true)
			ctx := context.Background()

			compareDeclarativeErrorsAndEmitMismatches(ctx, tc.imperativeErrs, tc.declarativeErrs, "test_validationIdentifier", tc.enforced, ValidationConfigOption{})

			klog.Flush()
			logOutput := buf.String()

			if tc.expectLogs {
				matched, err := regexp.MatchString(tc.expectedRegex, logOutput)
				if err != nil {
					t.Fatalf("Bad regex: %v", err)
				}
				if !matched {
					t.Errorf("Expected log output to match %q, but got:\n%s", tc.expectedRegex, logOutput)
				}
			} else if len(logOutput) > 0 {
				t.Errorf("Expected no mismatch logs, but found: %s", logOutput)
			}
		})
	}
}

func TestRunDeclarativeValidationWithRecover(t *testing.T) {
	ctx := genericapirequest.WithRequestInfo(context.Background(), &genericapirequest.RequestInfo{
		APIGroup:   "",
		APIVersion: "v1",
	})
	obj := &v1.Pod{TypeMeta: metav1.TypeMeta{APIVersion: "v1", Kind: "Pod"}}

	testCases := []struct {
		name       string
		opType     operation.Type
		oldObj     runtime.Object
		validateFn func(ctx context.Context, op operation.Operation, object, oldObject any) field.ErrorList
		wantErrs   field.ErrorList
	}{
		{
			name:   "no panic on create",
			opType: operation.Create,
			validateFn: func(context.Context, operation.Operation, any, any) field.ErrorList {
				return field.ErrorList{field.Invalid(field.NewPath("field"), "value", "reason")}
			},
			wantErrs: field.ErrorList{field.Invalid(field.NewPath("field"), "value", "reason")},
		},
		{
			name:   "panic on create returns InternalError",
			opType: operation.Create,
			validateFn: func(context.Context, operation.Operation, any, any) field.ErrorList {
				panic("test panic")
			},
			wantErrs: field.ErrorList{
				field.InternalError(nil, fmt.Errorf("panic during declarative validation: test panic")),
			},
		},
		{
			name:   "panic on update returns InternalError",
			opType: operation.Update,
			oldObj: &v1.Pod{TypeMeta: metav1.TypeMeta{APIVersion: "v1", Kind: "Pod"}},
			validateFn: func(context.Context, operation.Operation, any, any) field.ErrorList {
				panic("test update panic")
			},
			wantErrs: field.ErrorList{
				field.InternalError(nil, fmt.Errorf("panic during declarative validation: test update panic")),
			},
		},
		{
			name:   "nil return, no panic",
			opType: operation.Create,
			validateFn: func(context.Context, operation.Operation, any, any) field.ErrorList {
				return nil
			},
			wantErrs: nil,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			scheme := runtime.NewScheme()
			scheme.AddKnownTypes(schema.GroupVersion{Version: "v1"}, &v1.Pod{})
			scheme.AddValidationFunc(&v1.Pod{}, tc.validateFn)

			cfg := &ValidationConfigOption{
				ValidationIdentifier: "test_validationIdentifier",
				OpType:               tc.opType,
			}
			gotErrs := runDeclarativeValidationWithRecover(ctx, scheme, obj, tc.oldObj, cfg)

			if !equalErrorLists(gotErrs, tc.wantErrs) {
				t.Errorf("runDeclarativeValidationWithRecover() gotErrs = %#v, want %#v", gotErrs, tc.wantErrs)
			}
		})
	}
}

func TestRecordDuplicateValidationErrors(t *testing.T) {
	ctx := context.Background()

	testCases := []struct {
		name           string
		qualifiedKind  schema.GroupKind
		errs           field.ErrorList
		expectedMetric string
	}{
		{
			name:          "detect duplicates and increment metric",
			qualifiedKind: schema.GroupKind{Group: "apps", Kind: "ReplicaSet"},
			errs: field.ErrorList{
				field.Invalid(field.NewPath("spec").Child("replicas"), -1, "must be greater than or equal to 0").WithOrigin("minimum"),
				field.Invalid(field.NewPath("spec").Child("replicas"), -1, "must be greater than or equal to 0").WithOrigin("minimum"),
				field.Invalid(field.NewPath("spec").Child("selector"), &metav1.LabelSelector{MatchLabels: map[string]string{}, MatchExpressions: []metav1.LabelSelectorRequirement{}}, "empty selector is invalid for deployment"),
				field.Invalid(field.NewPath("spec").Child("selector"), &metav1.LabelSelector{MatchLabels: map[string]string{}, MatchExpressions: []metav1.LabelSelectorRequirement{}}, "empty selector is invalid for deployment"),
			},
			expectedMetric: `
			# HELP apiserver_validation_duplicate_validation_error_total [INTERNAL] Number of duplicate validation errors during validation.
			# TYPE apiserver_validation_duplicate_validation_error_total counter
			apiserver_validation_duplicate_validation_error_total 2
			`,
		},
		{
			name:          "detect duplicates with all fields but origin being equal",
			qualifiedKind: schema.GroupKind{Group: "apps", Kind: "ReplicaSet"},
			errs: field.ErrorList{
				field.Invalid(field.NewPath("spec").Child("replicas"), -1, "must be greater than or equal to 0").WithOrigin("minimum"),
				field.Invalid(field.NewPath("spec").Child("replicas"), -1, "must be greater than or equal to 0").WithOrigin("min"),
			},
			expectedMetric: `
			# HELP apiserver_validation_duplicate_validation_error_total [INTERNAL] Number of duplicate validation errors during validation.
			# TYPE apiserver_validation_duplicate_validation_error_total counter
			apiserver_validation_duplicate_validation_error_total 1
			`,
		},
		{
			name:          "no duplicates",
			qualifiedKind: schema.GroupKind{Group: "apps", Kind: "ReplicaSet"},
			errs: field.ErrorList{
				field.Invalid(field.NewPath("spec").Child("replicas"), -1, "must be greater than or equal to 0").WithOrigin("minimum"),
				field.Invalid(field.NewPath("spec").Child("selector"), &metav1.LabelSelector{MatchLabels: map[string]string{}, MatchExpressions: []metav1.LabelSelectorRequirement{}}, "empty selector is invalid for deployment"),
			},
			expectedMetric: `
			# HELP apiserver_validation_duplicate_validation_error_total [INTERNAL] Number of duplicate validation errors during validation.
			# TYPE apiserver_validation_duplicate_validation_error_total counter
			apiserver_validation_duplicate_validation_error_total 0
			`,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			defer legacyregistry.Reset()
			defer validation.ResetValidationMetricsInstance()
			RecordDuplicateValidationErrors(ctx, tc.qualifiedKind, tc.errs)

			if err := testutil.GatherAndCompare(legacyregistry.DefaultGatherer, strings.NewReader(tc.expectedMetric), "apiserver_validation_duplicate_validation_error_total"); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func equalErrorLists(a, b field.ErrorList) bool {
	// If both are nil, consider them equal
	if a == nil && b == nil {
		return true
	}
	// If one is nil and the other not, they're different
	if (a == nil && b != nil) || (a != nil && b == nil) {
		return false
	}
	// Both non-nil: do a normal DeepEqual
	return reflect.DeepEqual(a, b)
}

func TestMetricIdentifier(t *testing.T) {
	scheme := runtime.NewScheme()
	scheme.AddKnownTypes(schema.GroupVersion{Version: "v1"}, &v1.Pod{})

	testCases := []struct {
		name        string
		opType      operation.Type
		obj         runtime.Object
		scheme      *runtime.Scheme
		subresource string
		expected    string
		expectErr   bool
	}{
		{
			name:        "with subresource",
			opType:      operation.Create,
			obj:         &v1.Pod{TypeMeta: metav1.TypeMeta{Kind: "Pod"}},
			scheme:      scheme,
			subresource: "status",
			expected:    "pod_status_create",
			expectErr:   false,
		},
		{
			name:      "without subresource",
			opType:    operation.Update,
			obj:       &v1.Pod{TypeMeta: metav1.TypeMeta{Kind: "Pod"}},
			scheme:    scheme,
			expected:  "pod_update",
			expectErr: false,
		},
		{
			name:      "unknown operation",
			opType:    3, // not a valid operation.Type
			obj:       &v1.Pod{TypeMeta: metav1.TypeMeta{Kind: "Pod"}},
			scheme:    scheme,
			expected:  "pod_unknown_op",
			expectErr: true,
		},
		{
			name:      "no request info and no kind",
			opType:    operation.Create,
			obj:       nil,
			expected:  "unknown_resource_create",
			expectErr: true,
		},
		{
			name:      "known type without kind",
			opType:    operation.Update,
			obj:       &v1.Pod{},
			scheme:    scheme,
			expected:  "pod_update",
			expectErr: false,
		},
		{
			name:      "unknown type with scheme",
			opType:    operation.Create,
			obj:       &runtime.Unknown{}, // Not registered in the scheme
			scheme:    scheme,
			expected:  "unknown_resource_create",
			expectErr: true,
		},
		{
			name:      "unknown type without scheme",
			opType:    operation.Type(4),
			obj:       &runtime.Unknown{}, // Not registered in the scheme
			expected:  "unknown_resource_unknown_op",
			expectErr: true,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.Background()
			if tc.obj != nil {
				ctx = genericapirequest.WithRequestInfo(ctx, &genericapirequest.RequestInfo{
					Subresource: tc.subresource,
				})
			}

			result, err := metricIdentifier(ctx, tc.scheme, tc.obj, tc.opType)
			if (err != nil) != tc.expectErr {
				t.Errorf("expected error: %v, got: %v", tc.expectErr, err)
			}
			if result != tc.expected {
				t.Errorf("expected: %s, got: %s", tc.expected, result)
			}
		})
	}
}

func TestValidateDeclarativelyWithMigrationChecks(t *testing.T) {
	// Standard Lifecycle (Enforced by default in explicit strategy)
	// Standard HV error marked as covered. In a fully migrated state, this should be deleted from source.
	// We include it here to verify it persists (duplicate) if not deleted, rather than being implicitly filtered.
	errHVStandardCovered := field.Forbidden(field.NewPath("spec", "standard"), "imperative standard").MarkCoveredByDeclarative()
	errDVStandard := field.Forbidden(field.NewPath("spec", "standard"), "decStandard")

	// Additional Declarative (No HV counterpart)
	errDVAdditional := field.Invalid(field.NewPath("spec", "additional"), "decAdditional", "declarative additional")

	// Beta Lifecycle (Gated by DeclarativeValidationBeta).
	// The HV error carries no lifecycle marker; it is removed when a matching enforced beta DV
	// error exists. The pair shares type, field, and origin, as real HV/DV counterparts do.
	errHVBetaCovered := field.Invalid(field.NewPath("spec", "beta"), "val", "imperative beta").WithOrigin("min").MarkCoveredByDeclarative()
	errDVBeta := field.Invalid(field.NewPath("spec", "beta"), "decBeta", "declarative beta").WithOrigin("min").MarkBeta()

	// Beta Lifecycle, origin-less non-Invalid pair. Forbidden errors carry no origin, so
	// RequireOriginWhenInvalid does not apply and the pair matches on type and field alone.
	errHVBetaForbidden := field.Forbidden(field.NewPath("spec", "betaForbidden"), "imperative beta forbidden").MarkCoveredByDeclarative()
	errDVBetaForbidden := field.Forbidden(field.NewPath("spec", "betaForbidden"), "declarative beta forbidden").MarkBeta()

	// Alpha Lifecycle (Shadowed)
	// Alpha rules should NOT mark HV as covered, so HV remains authoritative.
	errHVAlpha := field.Forbidden(field.NewPath("spec", "alpha"), "imperative alpha")
	errDVAlpha := field.Invalid(field.NewPath("spec", "alpha"), "decAlpha", "declarative alpha").MarkAlpha()

	testCases := []struct {
		name              string
		dvFeatureEnabled  bool
		betaGateEnabled   bool
		imperativeErrors  field.ErrorList
		declarativeErrors field.ErrorList
		expectedErrors    field.ErrorList
		shouldPanic       bool
	}{
		{
			name:              "Feature Disabled -> Enforces Standard (HV kept+DV returned, duplicate expected if HV not deleted)",
			imperativeErrors:  field.ErrorList{errHVStandardCovered},
			declarativeErrors: field.ErrorList{errDVStandard, errDVAdditional},
			expectedErrors:    field.ErrorList{errHVStandardCovered, errDVStandard, errDVAdditional},
		},
		{
			name:              "Feature Enabled -> Enforces Standard (HV kept+DV returned, duplicate expected if HV not deleted)",
			dvFeatureEnabled:  true,
			imperativeErrors:  field.ErrorList{errHVStandardCovered},
			declarativeErrors: field.ErrorList{errDVStandard, errDVAdditional},
			expectedErrors:    field.ErrorList{errHVStandardCovered, errDVStandard, errDVAdditional},
		},
		{
			name:             "Feature Disabled, Panics -> Returns InternalError",
			imperativeErrors: field.ErrorList{errHVStandardCovered},
			shouldPanic:      true,
			// Standard HV is kept. Panic error appended.
			expectedErrors: append(field.ErrorList{errHVStandardCovered}, field.InternalError(nil, fmt.Errorf("panic during declarative validation: test panic"))),
		},
		{
			name:              "Feature Enabled, InternalError -> Returns InternalError",
			dvFeatureEnabled:  true,
			imperativeErrors:  field.ErrorList{errHVStandardCovered},
			declarativeErrors: field.ErrorList{field.InternalError(nil, fmt.Errorf("internal error"))},
			// Standard HV kept. Internal error appended.
			expectedErrors: field.ErrorList{errHVStandardCovered, field.InternalError(nil, fmt.Errorf("internal error"))},
		},
		{
			name:              "Beta Gate Enabled -> Enforces Beta (HV removed, DV returned)",
			dvFeatureEnabled:  true,
			betaGateEnabled:   true,
			imperativeErrors:  field.ErrorList{errHVBetaCovered},
			declarativeErrors: field.ErrorList{errDVBeta},
			expectedErrors:    field.ErrorList{errDVBeta},
		},
		{
			name:              "Beta Gate Disabled -> Shadows Beta (HV kept, DV hidden)",
			dvFeatureEnabled:  true,
			betaGateEnabled:   false,
			imperativeErrors:  field.ErrorList{errHVBetaCovered},
			declarativeErrors: field.ErrorList{errDVBeta},
			expectedErrors:    field.ErrorList{errHVBetaCovered},
		},
		{
			name:              "Beta Gate Enabled, declarative not emitted -> HV kept",
			dvFeatureEnabled:  true,
			betaGateEnabled:   true,
			imperativeErrors:  field.ErrorList{errHVBetaCovered},
			declarativeErrors: field.ErrorList{},
			expectedErrors:    field.ErrorList{errHVBetaCovered},
		},
		{
			name:              "Beta Gate Enabled, origin-less Forbidden -> HV removed, DV returned",
			dvFeatureEnabled:  true,
			betaGateEnabled:   true,
			imperativeErrors:  field.ErrorList{errHVBetaForbidden},
			declarativeErrors: field.ErrorList{errDVBetaForbidden},
			expectedErrors:    field.ErrorList{errDVBetaForbidden},
		},
		{
			name:              "Alpha -> Shadows Alpha (HV kept, DV hidden)",
			dvFeatureEnabled:  true,
			betaGateEnabled:   true,
			imperativeErrors:  field.ErrorList{errHVAlpha},
			declarativeErrors: field.ErrorList{errDVAlpha},
			expectedErrors:    field.ErrorList{errHVAlpha},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			// Set feature gate
			if !tc.dvFeatureEnabled {
				featuregatetesting.SetFeatureGateEmulationVersionDuringTest(t, utilfeature.DefaultFeatureGate, version.MustParse("1.35"))
			} else {
				// Only set Beta gate if we are not emulating an older version where it doesn't exist
				featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DeclarativeValidationBeta, tc.betaGateEnabled)
			}
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DeclarativeValidation, tc.dvFeatureEnabled)

			// Setup scheme for this run
			localScheme := runtime.NewScheme()
			localScheme.AddKnownTypes(schema.GroupVersion{Group: "", Version: "v1"}, &v1.Pod{})
			localScheme.AddValidationFunc(&v1.Pod{}, func(ctx context.Context, op operation.Operation, object, oldObject interface{}) field.ErrorList {
				if tc.shouldPanic {
					panic("test panic")
				}
				return tc.declarativeErrors
			})

			// Setup context
			ctx := genericapirequest.WithRequestInfo(context.Background(), &genericapirequest.RequestInfo{
				APIGroup:   "",
				APIVersion: "v1",
				Resource:   "pods",
			})

			obj := &v1.Pod{
				TypeMeta:   metav1.TypeMeta{APIVersion: "v1", Kind: "Pod"},
				ObjectMeta: metav1.ObjectMeta{Name: "test-pod"},
			}

			// Copy imperative errors because they might be modified/appended to
			inputErrs := make(field.ErrorList, len(tc.imperativeErrors))
			copy(inputErrs, tc.imperativeErrors)

			gotErrs := ValidateDeclarativelyWithMigrationChecks(ctx, localScheme, obj, nil, inputErrs, operation.Create, DeclarativeValidationConfig{})

			if !equalErrorLists(gotErrs, tc.expectedErrors) {
				t.Errorf("Expected errors: %v, got: %v", tc.expectedErrors, gotErrs)
			}
		})
	}
}

func TestValidateDeclarativelyForManifest(t *testing.T) {
	gv := schema.GroupVersion{Version: "v1"}
	scheme := runtime.NewScheme()
	scheme.AddKnownTypes(gv, &v1.Pod{})
	declarativeErr := field.Invalid(field.NewPath("spec"), nil, "declarative")
	scheme.AddValidationFunc(&v1.Pod{}, func(ctx context.Context, op operation.Operation, object, oldObject any) field.ErrorList {
		if !op.Options["TestOption"] {
			return nil
		}
		return field.ErrorList{declarativeErr}
	})
	handwrittenErr := field.Required(field.NewPath("metadata", "name"), "")
	config := DeclarativeValidationConfig{Options: map[string]bool{"TestOption": true}}

	got := ValidateDeclarativelyForManifest(context.Background(), scheme, gv, &v1.Pod{}, field.ErrorList{handwrittenErr}, config)
	want := field.ErrorList{handwrittenErr, declarativeErr}
	if !equalErrorLists(got, want) {
		t.Errorf("got %v, want %v", got, want)
	}
}

func TestValidateDeclarativelyFeatureGateInUse(t *testing.T) {
	gateFeature := features.DeclarativeValidationBeta
	gate := string(gateFeature)
	internalGV := schema.GroupVersion{Group: "", Version: runtime.APIVersionInternal}
	v1GV := schema.GroupVersion{Group: "", Version: "v1"}
	ctx := genericapirequest.WithRequestInfo(context.Background(), &genericapirequest.RequestInfo{
		APIGroup:   "",
		APIVersion: "v1",
	})
	forbiddenErr := field.Forbidden(field.NewPath("spec", "restartPolicy"), "gate disabled")

	newTestScheme := func(t *testing.T, conversions *int, lastEnabled *bool) *runtime.Scheme {
		t.Helper()
		s := runtime.NewScheme()
		s.AddKnownTypes(internalGV, &Pod{})
		s.AddKnownTypes(v1GV, &v1.Pod{})
		if err := s.AddConversionFunc(&Pod{}, &v1.Pod{}, func(a, b interface{}, scope conversion.Scope) error {
			*conversions++
			in := a.(*Pod)
			out := b.(*v1.Pod)
			out.APIVersion = in.APIVersion
			out.Kind = in.Kind
			out.Spec.RestartPolicy = v1.RestartPolicy(in.RestartPolicy)
			return nil
		}); err != nil {
			t.Fatal(err)
		}
		s.AddFeatureGateInUseFunc(&v1.Pod{}, []string{gate}, func(_ operation.Operation, oldObject interface{}) []string {
			if oldObject.(*v1.Pod).Spec.RestartPolicy != "" {
				return []string{gate}
			}
			return nil
		})
		s.AddValidationFunc(&v1.Pod{}, func(ctx context.Context, op operation.Operation, object, oldObject any) field.ErrorList {
			enabled, defined := op.HasOption(gate)
			if !defined {
				return field.ErrorList{field.InternalError(field.NewPath("spec", "restartPolicy"), fmt.Errorf("undefined option %q", gate))}
			}
			if lastEnabled != nil {
				*lastEnabled = enabled
			}
			inUse, defined := op.HasInUse(gate)
			if !defined {
				return field.ErrorList{field.InternalError(field.NewPath("spec", "restartPolicy"), fmt.Errorf("undefined in-use gate %q", gate))}
			}
			if !inUse && object.(*v1.Pod).Spec.RestartPolicy != "" {
				return field.ErrorList{forbiddenErr}
			}
			return nil
		})
		return s
	}

	t.Run("create with gate off rejects gated field with single conversion", func(t *testing.T) {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, gateFeature, false)
		conversions := 0
		s := newTestScheme(t, &conversions, nil)
		got := runDeclarativeValidationWithRecover(ctx, s, &Pod{RestartPolicy: "Always"}, nil, &ValidationConfigOption{
			OpType: operation.Create,
		})
		if !equalErrorLists(got, field.ErrorList{forbiddenErr}) {
			t.Fatalf("got %v, want %v", got, field.ErrorList{forbiddenErr})
		}
		if conversions != 1 {
			t.Fatalf("got %d conversions, want 1", conversions)
		}
	})

	t.Run("create with gate on allows gated field", func(t *testing.T) {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, gateFeature, true)
		conversions := 0
		s := newTestScheme(t, &conversions, nil)
		got := runDeclarativeValidationWithRecover(ctx, s, &Pod{RestartPolicy: "Always"}, nil, &ValidationConfigOption{
			OpType: operation.Create,
		})
		if len(got) != 0 {
			t.Fatalf("expected no errors, got %v", got)
		}
		if conversions != 1 {
			t.Fatalf("got %d conversions, want 1", conversions)
		}
	})

	t.Run("update with gate off and field not in use rejects field", func(t *testing.T) {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, gateFeature, false)
		conversions := 0
		s := newTestScheme(t, &conversions, nil)
		got := runDeclarativeValidationWithRecover(ctx, s, &Pod{RestartPolicy: "Always"}, &Pod{}, &ValidationConfigOption{
			OpType: operation.Update,
		})
		if !equalErrorLists(got, field.ErrorList{forbiddenErr}) {
			t.Fatalf("got %v, want %v", got, field.ErrorList{forbiddenErr})
		}
		if conversions != 2 {
			t.Fatalf("got %d conversions, want 2 (obj and oldObj once each)", conversions)
		}
	})

	t.Run("update with gate off and field in use marks in-use while keeping raw option false", func(t *testing.T) {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, gateFeature, false)
		conversions := 0
		rawEnabled := true
		s := newTestScheme(t, &conversions, &rawEnabled)
		got := runDeclarativeValidationWithRecover(ctx, s, &Pod{RestartPolicy: "OnFailure"}, &Pod{RestartPolicy: "Always"}, &ValidationConfigOption{
			OpType: operation.Update,
		})
		if len(got) != 0 {
			t.Fatalf("expected no errors when feature is in use, got %v", got)
		}
		if rawEnabled {
			t.Fatalf("expected raw option %q to stay false when only in use", gate)
		}
		if conversions != 2 {
			t.Fatalf("got %d conversions, want 2 (obj and oldObj once each)", conversions)
		}
	})

	t.Run("explicit config option overrides feature gate when not in use", func(t *testing.T) {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, gateFeature, true)
		conversions := 0
		s := newTestScheme(t, &conversions, nil)
		cfgOpts := map[string]bool{gate: false}
		got := runDeclarativeValidationWithRecover(ctx, s, &Pod{RestartPolicy: "Always"}, nil, &ValidationConfigOption{
			OpType:                      operation.Create,
			DeclarativeValidationConfig: DeclarativeValidationConfig{Options: cfgOpts},
		})
		if !equalErrorLists(got, field.ErrorList{forbiddenErr}) {
			t.Fatalf("got %v, want %v", got, field.ErrorList{forbiddenErr})
		}
		if cfgOpts[gate] {
			t.Fatalf("expected caller options map to remain unchanged")
		}
	})

	t.Run("explicit config option overrides in use", func(t *testing.T) {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, gateFeature, false)
		conversions := 0
		s := newTestScheme(t, &conversions, nil)
		cfgOpts := map[string]bool{gate: false}
		got := runDeclarativeValidationWithRecover(ctx, s, &Pod{RestartPolicy: "OnFailure"}, &Pod{RestartPolicy: "Always"}, &ValidationConfigOption{
			OpType:                      operation.Update,
			DeclarativeValidationConfig: DeclarativeValidationConfig{Options: cfgOpts},
		})
		if !equalErrorLists(got, field.ErrorList{forbiddenErr}) {
			t.Fatalf("got %v, want %v", got, field.ErrorList{forbiddenErr})
		}
		if cfgOpts[gate] {
			t.Fatalf("expected caller options map to remain unchanged")
		}
	})

	t.Run("unregistered gate is an internal error naming the gate, not a panic", func(t *testing.T) {
		conversions := 0
		s := newTestScheme(t, &conversions, nil)
		s.AddFeatureGateInUseFunc(&v1.Pod{}, []string{"NoSuchGateForTesting"}, func(operation.Operation, interface{}) []string { return nil })
		got := runDeclarativeValidationWithRecover(ctx, s, &Pod{}, nil, &ValidationConfigOption{OpType: operation.Create})
		if len(got) != 1 || got[0].Type != field.ErrorTypeInternal {
			t.Fatalf("got %v, want one internal error", got)
		}
		if msg := got[0].Error(); !strings.Contains(msg, "NoSuchGateForTesting") || strings.Contains(msg, "panic") {
			t.Fatalf("got %q, want an error naming the gate that is not a recovered panic", msg)
		}
	})

	t.Run("injected feature gate is consulted instead of the default", func(t *testing.T) {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, gateFeature, true)
		injected := utilfeature.DefaultFeatureGate.DeepCopy()
		if err := injected.SetFromMap(map[string]bool{gate: false}); err != nil {
			t.Fatal(err)
		}
		conversions := 0
		s := newTestScheme(t, &conversions, nil)
		strategy := DeclarativeValidation{Scheme: s, FeatureGate: injected}
		got := strategy.ValidateDeclaratively(ctx, &Pod{RestartPolicy: "Always"}, nil, nil, operation.Create, DeclarativeValidationConfig{})
		if !equalErrorLists(got, field.ErrorList{forbiddenErr}) {
			t.Fatalf("got %v, want %v", got, field.ErrorList{forbiddenErr})
		}
	})
}

func TestResolveFeatureGateOptions(t *testing.T) {
	onGate := features.DeclarativeValidationBeta
	offGate := features.ManifestBasedAdmissionControlConfig
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, onGate, true)
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, offGate, false)
	on, off := string(onGate), string(offGate)
	const unknown = "NoSuchGateForTesting"
	gvk := schema.GroupVersion{Version: "v1"}.WithKind("Pod")

	const dropOnly = "DropOnlyOption"
	newScheme := func(gates ...string) *runtime.Scheme {
		s := runtime.NewScheme()
		s.AddKnownTypeWithName(gvk, &v1.Pod{})
		s.AddFeatureGateInUseFunc(&v1.Pod{}, gates,
			func(op operation.Operation, oldObject interface{}) []string {
				old := oldObject.(*v1.Pod)
				var inUse []string
				if old.Spec.RestartPolicy != "" || (op.Request.SubresourcePath() == "/status" && old.Status.Message != "") {
					inUse = append(inUse, off)
				}
				if old.Spec.Hostname != "" {
					inUse = append(inUse, on)
				}
				return inUse
			})
		return s
	}
	withDropOptions := func(s *runtime.Scheme, options ...string) *runtime.Scheme {
		s.AddDropFieldFuncs(&v1.Pod{}, options, func(operation.Operation, interface{}) bool { return false })
		return s
	}

	oldSpecInUse := &v1.Pod{Spec: v1.PodSpec{RestartPolicy: "Always"}}
	oldStatusInUse := &v1.Pod{Status: v1.PodStatus{Message: "ready"}}

	tests := []struct {
		name         string
		scheme       *runtime.Scheme
		gates        featuregate.FeatureGate
		old          runtime.Object
		subresources []string
		explicit     map[string]bool
		want         map[string]bool
		wantInUse    map[string]bool
		wantSameMap  bool
		wantErr      string
	}{
		{
			name:      "registry defaults",
			scheme:    newScheme(on, off),
			want:      map[string]bool{on: true, off: false},
			wantInUse: map[string]bool{on: true, off: false},
		},
		{
			name:      "explicit wins over the registry",
			scheme:    newScheme(on, off),
			explicit:  map[string]bool{on: false},
			want:      map[string]bool{on: false, off: false},
			wantInUse: map[string]bool{on: false, off: false},
		},
		{
			name:      "in use in spec marks in-use without changing raw option",
			scheme:    newScheme(on, off),
			old:       oldSpecInUse,
			want:      map[string]bool{on: true, off: false},
			wantInUse: map[string]bool{on: true, off: true},
		},
		{
			name:      "explicit false wins over in use",
			scheme:    newScheme(on, off),
			old:       oldSpecInUse,
			explicit:  map[string]bool{off: false},
			want:      map[string]bool{on: true, off: false},
			wantInUse: map[string]bool{on: true, off: false},
		},
		{
			name:      "in use in status is ignored on the main resource",
			scheme:    newScheme(on, off),
			old:       oldStatusInUse,
			want:      map[string]bool{on: true, off: false},
			wantInUse: map[string]bool{on: true, off: false},
		},
		{
			name:         "in use in status is ignored on other subresources",
			scheme:       newScheme(on, off),
			old:          oldStatusInUse,
			subresources: []string{"scale"},
			want:         map[string]bool{on: true, off: false},
			wantInUse:    map[string]bool{on: true, off: false},
		},
		{
			name:         "in use in status counts on the status subresource",
			scheme:       newScheme(on, off),
			old:          oldStatusInUse,
			subresources: []string{"status"},
			want:         map[string]bool{on: true, off: false},
			wantInUse:    map[string]bool{on: true, off: true},
		},
		{
			name:         "in use in spec counts on the status subresource",
			scheme:       newScheme(on, off),
			old:          oldSpecInUse,
			subresources: []string{"status"},
			want:         map[string]bool{on: true, off: false},
			wantInUse:    map[string]bool{on: true, off: true},
		},
		{
			name:         "nested status path is not the status subresource",
			scheme:       newScheme(on, off),
			old:          oldStatusInUse,
			subresources: []string{"status", "extra"},
			want:         map[string]bool{on: true, off: false},
			wantInUse:    map[string]bool{on: true, off: false},
		},
		{
			name:      "drop options are defaulted alongside in-use gates",
			scheme:    withDropOptions(newScheme(on), off, dropOnly),
			gates:     gateWith(t, map[string]bool{dropOnly: true}),
			want:      map[string]bool{on: true, off: false, dropOnly: true},
			wantInUse: map[string]bool{on: true, off: false, dropOnly: true},
		},
		{
			name:      "drop options honor explicit values",
			scheme:    withDropOptions(newScheme(), off),
			explicit:  map[string]bool{off: true},
			want:      map[string]bool{off: true},
			wantInUse: map[string]bool{off: true},
		},
		{
			name:        "no registered gates returns the explicit map itself",
			scheme:      newScheme(),
			old:         oldSpecInUse,
			explicit:    map[string]bool{"Other": true},
			want:        map[string]bool{"Other": true},
			wantInUse:   nil,
			wantSameMap: true,
		},
		{
			name:        "all gates explicit returns the explicit map itself",
			scheme:      withDropOptions(newScheme(on, off), off),
			old:         oldSpecInUse,
			explicit:    map[string]bool{on: false, off: false},
			want:        map[string]bool{on: false, off: false},
			wantInUse:   map[string]bool{on: false, off: false},
			wantSameMap: true,
		},
		{
			name:      "nil explicit and no gates stays nil",
			scheme:    newScheme(),
			want:      nil,
			wantInUse: nil,
		},
		{
			name:    "unknown gate name is an error naming the gate",
			scheme:  newScheme(on, unknown),
			wantErr: unknown,
		},
		{
			name:      "unknown gate name set explicitly is fine",
			scheme:    newScheme(on, unknown),
			explicit:  map[string]bool{unknown: true},
			want:      map[string]bool{on: true, unknown: true},
			wantInUse: map[string]bool{on: true, unknown: true},
		},
		{
			name:    "unknown drop option is an error naming the option",
			scheme:  withDropOptions(newScheme(), unknown),
			wantErr: unknown,
		},
		{
			name:      "injected gate registry is used",
			scheme:    newScheme(on, off),
			gates:     gateWith(t, map[string]bool{on: false, off: true}),
			want:      map[string]bool{on: false, off: true},
			wantInUse: map[string]bool{on: false, off: true},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			gates := tc.gates
			if gates == nil {
				gates = utilfeature.DefaultFeatureGate
			}
			explicitBefore := maps.Clone(tc.explicit)
			got, gotInUse, err := ResolveFeatureGateOptions(tc.scheme, gates, &v1.Pod{}, tc.old, tc.subresources, tc.explicit)
			if tc.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantErr) || strings.Contains(err.Error(), "panic") {
					t.Fatalf("got err %v, want one naming %q", err, tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if !maps.Equal(got, tc.want) || (got == nil) != (tc.want == nil) {
				t.Fatalf("options: got %v, want %v", got, tc.want)
			}
			if !maps.Equal(gotInUse, tc.wantInUse) || (gotInUse == nil) != (tc.wantInUse == nil) {
				t.Fatalf("inUse: got %v, want %v", gotInUse, tc.wantInUse)
			}
			if tc.wantSameMap && reflect.ValueOf(got).Pointer() != reflect.ValueOf(tc.explicit).Pointer() {
				t.Fatal("expected the explicit map to be returned unchanged, got a copy")
			}
			if !maps.Equal(tc.explicit, explicitBefore) {
				t.Fatalf("explicit map was mutated: %v, was %v", tc.explicit, explicitBefore)
			}
		})
	}

	t.Run("skips old-object walk when no non-explicit gate is disabled", func(t *testing.T) {
		calls := 0
		s := runtime.NewScheme()
		s.AddKnownTypeWithName(gvk, &v1.Pod{})
		s.AddFeatureGateInUseFunc(&v1.Pod{}, []string{on, off},
			func(operation.Operation, interface{}) []string { calls++; return nil },
		)
		gates := gateWith(t, map[string]bool{on: true, off: true})
		if _, _, err := ResolveFeatureGateOptions(s, gates, &v1.Pod{}, oldSpecInUse, []string{"status"}, nil); err != nil {
			t.Fatal(err)
		}
		if calls != 0 {
			t.Fatalf("in-use callbacks ran %d times when all gates were enabled, want 0", calls)
		}
		gatesOff := gateWith(t, map[string]bool{on: true, off: false})
		if _, _, err := ResolveFeatureGateOptions(s, gatesOff, &v1.Pod{}, oldSpecInUse, []string{"status"}, map[string]bool{off: false}); err != nil {
			t.Fatal(err)
		}
		if calls != 0 {
			t.Fatalf("in-use callbacks ran %d times when the only disabled gate was explicit, want 0", calls)
		}
	})
}

func gateWith(t *testing.T, overrides map[string]bool) featuregate.FeatureGate {
	t.Helper()
	gates := utilfeature.DefaultFeatureGate.DeepCopy()
	known := gates.GetAll()
	for name := range overrides {
		if _, ok := known[featuregate.Feature(name)]; !ok {
			if err := gates.Add(map[featuregate.Feature]featuregate.FeatureSpec{featuregate.Feature(name): {PreRelease: featuregate.Alpha}}); err != nil {
				t.Fatal(err)
			}
		}
	}
	if err := gates.SetFromMap(overrides); err != nil {
		t.Fatal(err)
	}
	return gates
}
