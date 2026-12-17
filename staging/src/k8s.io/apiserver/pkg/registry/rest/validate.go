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
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"

	"k8s.io/apimachinery/pkg/api/operation"
	"k8s.io/apimachinery/pkg/api/validate"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/util/validation/field"
	genericapirequest "k8s.io/apiserver/pkg/endpoints/request"
	"k8s.io/apiserver/pkg/features"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	validationmetrics "k8s.io/apiserver/pkg/validation"
	"k8s.io/component-base/featuregate"
	"k8s.io/klog/v2"
)

// DeclarativeValidationStrategy defines how a strategy may opt-in to declarative validation.
//
// When strategies implements ValidateDeclaratively and handwritten validation (Validate / ValidateUpdate),
// the errors of both are merged and migration checks are performed.
type DeclarativeValidationStrategy interface {
	// ValidateDeclaratively runs declarative validation, merges the declarative validation errors with any
	// validationErrs returned from the strategy's Validate / ValidateUpdate functions (which implement hand-written validation)
	// and performs migration checks.
	ValidateDeclaratively(ctx context.Context, obj, oldObj runtime.Object, validationErrs field.ErrorList, opType operation.Type, config DeclarativeValidationConfig) field.ErrorList

	// DeclarativeValidationConfig configures declarative validation for a single request.
	DeclarativeValidationConfig(ctx context.Context, obj, oldObj runtime.Object) DeclarativeValidationConfig
}

// DeclarativeValidation is an implementation of DeclarativeValidationStrategy that
// provides a convenient way for a strategy to opt-in to declarative validation.
//
// For example:
//
//		type podStrategy struct {
//		  rest.DeclarativeValidation
//		  names.NameGenerator
//		}
//	    var Strategy = podStrategy{rest.DeclarativeValidation{Scheme: legacyscheme.Scheme}, names.SimpleNameGenerator}
//
// Once a strategy opts-in this way, any generated declarative validation code is run automatically.
type DeclarativeValidation struct {
	*runtime.Scheme
	// FeatureGate is used to look up +k8s:featureGate options not already set in
	// DeclarativeValidationConfig.Options. If nil, utilfeature.DefaultFeatureGate is used.
	FeatureGate featuregate.FeatureGate
}

func (d DeclarativeValidation) ValidateDeclaratively(ctx context.Context, obj, oldObj runtime.Object, validationErrs field.ErrorList, opType operation.Type, config DeclarativeValidationConfig) field.ErrorList {
	if d.Scheme == nil {
		validationErrs = append(validationErrs, field.InternalError(nil, fmt.Errorf("cannot validate declaratively without a scheme")))
		return validationErrs
	}
	return validateDeclarativelyWithMigrationChecks(ctx, d.Scheme, featureGateOrDefault(d.FeatureGate), obj, oldObj, validationErrs, opType, config)
}

func (d DeclarativeValidation) DeclarativeValidationConfig(ctx context.Context, obj, oldObj runtime.Object) DeclarativeValidationConfig {
	// The zero value of DeclarativeValidationConfig is the default.
	return DeclarativeValidationConfig{}
}

// DeclarativeValidationConfig holds configuration for declarative validation.
// Strategies that need to customize declarative validation behavior implement
// DeclarativeValidationConfigurer and return this struct.
type DeclarativeValidationConfig struct {
	// Options contains the validation options that declarative validation tags expect,
	// mapping option name to whether it is enabled. Every option a resource's validation
	// tags reference must be defined here; an option that is not defined is reported as an
	// internal error rather than treated as disabled. Option names often correspond to
	// feature gates. Options should not be used to track in-use feature gates.
	// Instead, use Operation.InUse.
	Options map[string]bool

	// NormalizationRules are applied to field paths when comparing
	// handwritten and declarative validation errors.
	NormalizationRules []field.NormalizationRule

	// SubresourceGVKMapper maps a subresource request to the GVK of the
	// subresource type for polymorphic subresources like /scale.
	SubresourceGVKMapper GroupVersionKindProvider

	// ShortCircuitMismatch allows a short-circuit declarative validation error for a field
	// to match with any handwritten validation error on its subfields.
	ShortCircuitMismatch bool
}

// ValidationConfigOption is the internal configuration used by
// ValidateDeclarativelyWithMigrationChecks. It is exported for use in tests.
type ValidationConfigOption struct {
	OpType               operation.Type
	ValidationIdentifier string
	DeclarativeValidationConfig
	featureGate featuregate.FeatureGate
}

// validateDeclaratively validates obj and oldObj against declarative
// validation tags defined in its Go type. It uses the API version extracted from
// ctx and the provided scheme for validation.
//
// The ctx MUST contain requestInfo, which determines the target API for
// validation. The obj is converted to the API version using the provided scheme
// before validation occurs. The scheme MUST have the declarative validation
// registered for the requested resource/subresource.
//
// Returns a field.ErrorList containing any validation errors. An internal error
// is included if requestInfo is missing from the context or if version
// conversion fails.
func validateDeclaratively(ctx context.Context, scheme *runtime.Scheme, obj, oldObj runtime.Object, o *ValidationConfigOption) field.ErrorList {
	// Find versionedGroupVersion, which identifies the API version to use for declarative validation.
	versionedGroupVersion, subresources, err := requestInfo(ctx, o.SubresourceGVKMapper)
	if err != nil {
		return field.ErrorList{field.InternalError(nil, err)}
	}
	versionedObj, err := convertToVersionCached(ctx, scheme, obj, versionedGroupVersion)
	if err != nil {
		return field.ErrorList{field.InternalError(nil, fmt.Errorf("unexpected error converting to versioned type: %w", err))}
	}
	var versionedOldObj runtime.Object
	switch o.OpType {
	case operation.Create:
	case operation.Update:
		versionedOldObj, err = convertToVersionCached(ctx, scheme, oldObj, versionedGroupVersion)
		if err != nil {
			return field.ErrorList{field.InternalError(nil, fmt.Errorf("unexpected error converting to versioned type: %w", err))}
		}
	default:
		return field.ErrorList{field.InternalError(nil, fmt.Errorf("unknown operation type: %v", o.OpType))}
	}

	options, inUse, ok := cachedResolvedOptionsFrom(ctx, scheme, versionedGroupVersion, obj, o.Options)
	if !ok {
		options, inUse, err = ResolveFeatureGateOptions(scheme, featureGateOrDefault(o.featureGate), versionedObj, versionedOldObj, subresources, o.Options)
		if err != nil {
			return field.ErrorList{field.InternalError(nil, err)}
		}
	}
	op := operation.Operation{
		Type:    o.OpType,
		Request: operation.Request{Subresources: subresources},
		Options: options,
		InUse:   inUse,
	}
	if o.OpType == operation.Create {
		return scheme.ValidateOperation(ctx, op, versionedObj, nil)
	}
	return scheme.ValidateOperation(ctx, op, versionedObj, versionedOldObj)
}

// ResolveFeatureGateOptions resolves the raw feature gate state and in-use map
// for a request. A gate is in use when it is enabled or already in use on
// versionedOldObj for subresources. Explicit entries override both maps. It
// returns an error for unknown gate names.
func ResolveFeatureGateOptions(scheme *runtime.Scheme, gates featuregate.FeatureGate, versionedObj, versionedOldObj runtime.Object, subresources []string, explicit map[string]bool) (options, inUse map[string]bool, err error) {
	hasDisabled := false
	ensureOptions := func() {
		if options == nil {
			options = maps.Clone(explicit)
			if options == nil {
				options = make(map[string]bool)
			}
		}
	}
	ensureInUse := func() {
		if inUse == nil {
			inUse = make(map[string]bool)
		}
	}
	defaultGate := func(gate string) error {
		ensureInUse()
		if _, exists := inUse[gate]; exists {
			return nil
		}
		if val, exists := explicit[gate]; exists {
			inUse[gate] = val
			return nil
		}
		ensureOptions()
		enabled, err := featureGateEnabled(gates, gate)
		if err != nil {
			return err
		}
		options[gate] = enabled
		inUse[gate] = enabled
		if !enabled {
			hasDisabled = true
		}
		return nil
	}
	for gate := range scheme.FeatureGates(versionedObj) {
		if err := defaultGate(gate); err != nil {
			return nil, nil, err
		}
	}
	if versionedObj != nil {
		if gvks, _, err := scheme.ObjectKinds(versionedObj); err == nil && len(gvks) > 0 {
			for gate := range scheme.DropFieldOptions(gvks[0]) {
				if err := defaultGate(gate); err != nil {
					return nil, nil, err
				}
			}
		}
	}
	if options == nil {
		options = explicit
	}
	// Skip inspecting the old object when all non-explicit gates are already enabled.
	if !hasDisabled {
		return options, inUse, nil
	}
	for _, gate := range scheme.FeatureGatesInUse(versionedOldObj, subresources...) {
		if _, exists := explicit[gate]; !exists {
			ensureInUse()
			inUse[gate] = true
		}
	}
	return options, inUse, nil
}

// featureGateEnabled wraps gates.Enabled to return an error for unknown gates
// instead of panicking.
func featureGateEnabled(gates featuregate.FeatureGate, gate string) (enabled bool, err error) {
	defer func() {
		if r := recover(); r != nil {
			err = fmt.Errorf("feature gate %q is not registered: %v", gate, r)
		}
	}()
	return gates.Enabled(featuregate.Feature(gate)), nil
}

func featureGateOrDefault(gates featuregate.FeatureGate) featuregate.FeatureGate {
	if gates == nil {
		return utilfeature.DefaultFeatureGate
	}
	return gates
}

func requestInfo(ctx context.Context, subresourceMapper GroupVersionKindProvider) (schema.GroupVersion, []string, error) {
	requestInfo, found := genericapirequest.RequestInfoFrom(ctx)
	if !found {
		return schema.GroupVersion{}, nil, fmt.Errorf("could not find requestInfo in context")
	}
	groupVersion := schema.GroupVersion{Group: requestInfo.APIGroup, Version: requestInfo.APIVersion}
	if subresourceMapper != nil {
		groupVersion = subresourceMapper.GroupVersionKind(groupVersion).GroupVersion()
	}
	subresources, err := parseSubresourcePath(requestInfo.Subresource)
	if err != nil {
		return schema.GroupVersion{}, nil, fmt.Errorf("unexpected error parsing subresource path: %w", err)
	}
	return groupVersion, subresources, nil

}

func parseSubresourcePath(subresourcePath string) ([]string, error) {
	if len(subresourcePath) == 0 {
		return nil, nil
	}
	parts := strings.Split(subresourcePath, "/")
	for _, part := range parts {
		if len(part) == 0 {
			return nil, fmt.Errorf("invalid subresource path: %s", subresourcePath)
		}
	}
	return parts, nil
}

// compareDeclarativeErrorsAndEmitMismatches checks for mismatches between imperative and declarative validation
// and logs + emits metrics when inconsistencies are found
func compareDeclarativeErrorsAndEmitMismatches(ctx context.Context, imperativeErrs, declarativeErrs field.ErrorList, validationIdentifier string, enforced bool, opts ValidationConfigOption) {
	logger := klog.FromContext(ctx)
	mismatchDetails := gatherDeclarativeValidationMismatches(imperativeErrs, declarativeErrs, enforced, opts)
	for _, detail := range mismatchDetails {
		// Log information about the mismatch using contextual logger
		logger.Error(nil, detail)

		// Increment the metric for the mismatch
		validationmetrics.Metrics.IncDeclarativeValidationMismatchMetric(validationIdentifier)
	}
}

// gatherDeclarativeValidationMismatches compares imperative and declarative validation errors
// and returns detailed information about any mismatches found. Errors are compared via type, field, and origin
func gatherDeclarativeValidationMismatches(imperativeErrs, declarativeErrs field.ErrorList, enforced bool, opts ValidationConfigOption) []string {
	var mismatchDetails []string
	// short circuit here to minimize allocs for usual case of 0 validation errors
	if len(imperativeErrs) == 0 && len(declarativeErrs) == 0 {
		return mismatchDetails
	}
	// default recommendation based on enforcement status
	const (
		authoritativeMsg = "This difference should not affect system operation since hand written validation is authoritative."
		disableBetaMsg   = "Consider disabling the DeclarativeValidationBeta feature gate to keep data persisted in etcd consistent with prior versions of Kubernetes."
	)

	defaultRecommendation := authoritativeMsg
	if enforced {
		defaultRecommendation = disableBetaMsg
	}

	fuzzyMatcher := field.ErrorMatcher{}.ByType().ByOrigin().RequireOriginWhenInvalid().ByFieldNormalized(opts.NormalizationRules)
	fuzzyMatcherWithShortCircuit := fuzzyMatcher.MatchAncestorShortCircuit()

	// Dedupe imperative errors using the fuzzy matcher (type, field, origin, and coveredByDeclarative flag)
	// as they are not intended and come from (buggy) duplicate validation calls.
	// Matching by CoveredByDeclarative ensures we don't deduplicate and accidentally drop generic
	// covered validations that happen to produce the same error signature as tighter semantic constraints.
	// This is necessary as without deduping we could get unmatched
	// imperative errors for cases that are correct (matching).
	dedupeMatcher := fuzzyMatcher.ByCoveredByDeclarative()
	dedupedImperativeErrs := field.ErrorList{}
	for _, err := range imperativeErrs {
		found := false
		for _, existingErr := range dedupedImperativeErrs {
			if dedupeMatcher.Matches(existingErr, err) {
				found = true
				break
			}
		}
		if !found {
			dedupedImperativeErrs = append(dedupedImperativeErrs, err)
		}
	}
	imperativeErrs = dedupedImperativeErrs

	matchedDeclarative := make([]bool, len(declarativeErrs))

	// Match each "covered" imperative error to declarative errors.
	// We use a fuzzy matching approach to find corresponding declarative errors
	// for each imperative error marked as CoveredByDeclarative.
	// They are matched with a "many:many" mapping: an imperative error can match multiple
	// declarative errors, and a declarative error can match multiple imperative errors.
	// This allows us to:
	// 1. Detect imperative errors that should have matching declarative errors but don't
	// 2. Identify extra declarative errors with no imperative counterpart
	// Both cases indicate issues with the declarative validation implementation.
	for _, iErr := range imperativeErrs {
		if !iErr.CoveredByDeclarative {
			continue
		}

		matchCount := 0

		for dIdx, dErr := range declarativeErrs {
			if fuzzyMatcher.Matches(iErr, dErr) {
				matchCount++
				matchedDeclarative[dIdx] = true
			}
		}
		// see if the error matches with a short circuited DV error.
		if opts.ShortCircuitMismatch && matchCount == 0 {
			for _, dErr := range declarativeErrs {
				if fuzzyMatcherWithShortCircuit.Matches(iErr, dErr) {
					matchCount++
					break
				}
			}
		}

		if matchCount == 0 {
			rec := defaultRecommendation
			// If the imperative error is explicitly Alpha, it is never enforced, so HV is authoritative.
			if iErr.IsAlpha() {
				rec = authoritativeMsg
			}
			mismatchDetails = append(mismatchDetails,
				fmt.Sprintf(
					"Unexpected difference between hand written validation and declarative validation error results, unmatched error(s) found %s. "+
						"This indicates an issue with declarative validation. %s",
					fuzzyMatcher.Render(iErr),
					rec,
				),
			)
		}
	}

	// Any remaining unmatched declarative errors are considered "extra"
	for dIdx, dErr := range declarativeErrs {
		if matchedDeclarative[dIdx] {
			continue
		}
		rec := defaultRecommendation
		// If the declarative error is Alpha, it is never enforced (shadowed), so HV is authoritative.
		if dErr.IsAlpha() {
			rec = authoritativeMsg
		}

		mismatchDetails = append(mismatchDetails,
			fmt.Sprintf(
				"Unexpected difference between hand written validation and declarative validation error results, extra error(s) found %s. "+
					"This indicates an issue with declarative validation. %s",
				fuzzyMatcher.Render(dErr),
				rec,
			),
		)
	}

	return mismatchDetails
}

// runDeclarativeValidationWithRecover invokes validateDeclaratively with panic recovery.
// On panic, the panic metric is incremented and an InternalError is appended to the returned errors.
func runDeclarativeValidationWithRecover(ctx context.Context, scheme *runtime.Scheme, obj, oldObj runtime.Object, o *ValidationConfigOption) (errs field.ErrorList) {
	defer func() {
		if r := recover(); r != nil {
			validationmetrics.Metrics.IncDeclarativeValidationPanicMetric(o.ValidationIdentifier)
			errs = append(errs, field.InternalError(nil, fmt.Errorf("panic during declarative validation: %v", r)))
		}
	}()
	return validateDeclaratively(ctx, scheme, obj, oldObj, o)
}

func metricIdentifier(ctx context.Context, scheme *runtime.Scheme, obj runtime.Object, opType operation.Type) (string, error) {
	var errs error
	var identifier string

	identifier = "unknown_resource"
	// Use kind for identifier.
	if obj != nil && scheme != nil {
		gvks, _, err := scheme.ObjectKinds(obj)
		if err != nil {
			errs = errors.Join(errs, err)
		}
		if len(gvks) > 0 {
			identifier = strings.ToLower(gvks[0].Kind)
		}
	}

	// Use requestInfo for subresource.
	requestInfo, found := genericapirequest.RequestInfoFrom(ctx)
	if !found {
		errs = errors.Join(errs, fmt.Errorf("could not find requestInfo in context"))
	} else if len(requestInfo.Subresource) > 0 {
		// subresource can be a path, so replace '/' with '_'
		identifier += "_" + strings.ReplaceAll(requestInfo.Subresource, "/", "_")
	}

	switch opType {
	case operation.Create:
		identifier += "_create"
	case operation.Update:
		identifier += "_update"
	default:
		errs = errors.Join(errs, fmt.Errorf("unknown operation type: %v", opType))
		identifier += "_unknown_op"
	}
	return identifier, errs
}

// ValidateDeclarativelyWithMigrationChecks executes declarative validation and implements the Validation Lifecycle strategy.
// Declarative validation is always authoritative; the lifecycle prefix on each tag controls the visible behavior:
//   - Standard (no prefix): Enforced. HV counterparts are expected to be deleted from source.
//   - Beta (+k8s:beta): Enforced when DeclarativeValidationBeta is enabled. Otherwise shadowed (HV remains authoritative).
//   - Alpha (+k8s:alpha): Always shadowed; HV remains authoritative.
//
// Mismatches between HV and DV are logged when the DeclarativeValidation gate is enabled. Only Alpha and
// Beta errors are mismatch-checked, since Standard DV errors may have no HV counterpart in new APIs.
// WithAllDeclarativeEnforcedForTest returns a copy of parent context with allDeclarativeEnforcedKey set to true.
// This is used for testing to expose all declarative validation errors and filter all handwritten validation errors
// that are covered by declarative validation, regardless of the feature gate or maturity level.
//
// NOTE: This function is intended for testing purposes only and should not be used in production code.
func WithAllDeclarativeEnforcedForTest(ctx context.Context) context.Context {
	return validate.WithAllDeclarativeEnforcedForTest(ctx)
}

// ValidateDeclarativelyWithMigrationChecks executes declarative validation and implements the Validation Lifecycle strategy.
// Declarative validation is always authoritative; the lifecycle prefix on each tag controls the visible behavior:
//   - Standard (no prefix): Enforced. HV counterparts are expected to be deleted from source.
//   - Beta (+k8s:beta): Enforced when DeclarativeValidationBeta is enabled. Otherwise shadowed (HV remains authoritative).
//   - Alpha (+k8s:alpha): Always shadowed; HV remains authoritative.
//
// Mismatches between HV and DV are logged when the DeclarativeValidation gate is enabled. Only Alpha and
// Beta errors are mismatch-checked, since Standard DV errors may have no HV counterpart in new APIs.
//
// For testing purposes, WithAllDeclarativeEnforcedForTest enforces all declarative validations regardless
// of lifecycle and filters all covered handwritten validations.
func ValidateDeclarativelyWithMigrationChecks(ctx context.Context, scheme *runtime.Scheme, obj, oldObj runtime.Object, errs field.ErrorList, opType operation.Type, config DeclarativeValidationConfig) field.ErrorList {
	return validateDeclarativelyWithMigrationChecks(ctx, scheme, utilfeature.DefaultFeatureGate, obj, oldObj, errs, opType, config)
}

func validateDeclarativelyWithMigrationChecks(ctx context.Context, scheme *runtime.Scheme, gates featuregate.FeatureGate, obj, oldObj runtime.Object, errs field.ErrorList, opType operation.Type, config DeclarativeValidationConfig) field.ErrorList {
	// These errors must be errors returned by the handwritten validation.
	errs = errs.MarkFromImperative()
	validationIdentifier, err := metricIdentifier(ctx, scheme, obj, opType)
	if err != nil {
		// Log the error, but continue with the best-effort identifier.
		klog.FromContext(ctx).Error(err, "failed to generate complete validation identifier for declarative validation")
	}

	cfg := &ValidationConfigOption{
		OpType:                      opType,
		ValidationIdentifier:        validationIdentifier,
		DeclarativeValidationConfig: config,
		featureGate:                 gates,
	}

	declarativeErrs := runDeclarativeValidationWithRecover(ctx, scheme, obj, oldObj, cfg)

	betaEnabled := utilfeature.DefaultFeatureGate.Enabled(features.DeclarativeValidationBeta)
	if utilfeature.DefaultFeatureGate.Enabled(features.DeclarativeValidation) {
		// Standard errors are authoritative and may not have handwritten counterparts (e.g., in new APIs).
		// Only Alpha and Beta errors are eligible for mismatch checking.
		var mismatchCandidateErrs field.ErrorList
		for _, err := range declarativeErrs {
			if err.IsAlpha() || err.IsBeta() {
				mismatchCandidateErrs = append(mismatchCandidateErrs, err)
			}
		}
		compareDeclarativeErrorsAndEmitMismatches(ctx, errs, mismatchCandidateErrs, validationIdentifier, betaEnabled, *cfg)
	}

	// Collect the declarative errors that are enforced (i.e. surfaced to the user) in the current mode.
	enforcedDeclarativeErrs := validate.FilterEnforcedDeclarativeErrors(ctx, declarativeErrs, betaEnabled)
	// Remove handwritten errors that are superseded by an enforced declarative counterpart.
	errs = validate.FilterCoveredHandwrittenErrors(ctx, errs, enforcedDeclarativeErrs, betaEnabled, cfg.NormalizationRules...)

	// Append the enforced declarative errors.
	errs = append(errs, enforcedDeclarativeErrs...)

	return errs
}

// ValidateDeclarativelyForManifest runs ValidateDeclarativelyWithMigrationChecks as a create, for
// objects validated outside a REST request, such as static manifests. gv is the API version whose
// declarative validation applies, and config should match the one the kind's REST strategy uses.
func ValidateDeclarativelyForManifest(ctx context.Context, scheme *runtime.Scheme, gv schema.GroupVersion, obj runtime.Object, errs field.ErrorList, config DeclarativeValidationConfig) field.ErrorList {
	ctx = genericapirequest.WithRequestInfo(ctx, &genericapirequest.RequestInfo{APIGroup: gv.Group, APIVersion: gv.Version})
	return ValidateDeclarativelyWithMigrationChecks(ctx, scheme, obj, nil, errs, operation.Create, config)
}

// RecordDuplicateValidationErrors increments a metric and log the error when duplicate validation errors are found.
func RecordDuplicateValidationErrors(ctx context.Context, qualifiedKind schema.GroupKind, errs field.ErrorList) {
	logger := klog.FromContext(ctx)
	seenErrs := make([]string, 0, len(errs))

	for _, err := range errs {
		errStr := fmt.Sprintf("%v", err)

		if slices.Contains(seenErrs, errStr) {
			logger.Info("Found duplicate validation error", "kind", qualifiedKind.String(), "error", errStr)
			validationmetrics.Metrics.IncDuplicateValidationErrorMetric()
		} else {
			seenErrs = append(seenErrs, errStr)
		}
	}
}
