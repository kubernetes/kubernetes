/*
Copyright 2022 The Kubernetes Authors.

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

package validation

import (
	"fmt"
	"math"
	"slices"
	"testing"

	apiresource "k8s.io/apimachinery/pkg/api/resource"
	"k8s.io/apimachinery/pkg/util/validation/field"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	"k8s.io/kubernetes/pkg/apis/resource"
	"k8s.io/kubernetes/pkg/features"
	"k8s.io/utils/ptr"
)

func testDeviceCapacity(value apiresource.Quantity, policy *resource.CapacityRequestPolicy) resource.DeviceCapacity {
	return resource.DeviceCapacity{
		Value:         value,
		RequestPolicy: policy,
	}
}

func testCapacityRequestPolicy(defaultValue *apiresource.Quantity,
	validValues []apiresource.Quantity,
	validRange *resource.CapacityRequestPolicyRange) *resource.CapacityRequestPolicy {
	return &resource.CapacityRequestPolicy{
		Default:     defaultValue,
		ValidValues: validValues,
		ValidRange:  validRange,
	}
}

func testValidRange(min *apiresource.Quantity, max, step *apiresource.Quantity) *resource.CapacityRequestPolicyRange {
	return &resource.CapacityRequestPolicyRange{
		Min:  min,
		Max:  max,
		Step: step,
	}
}

func TestValidateDeviceCapacity(t *testing.T) {
	oneKIAbbreviated := apiresource.MustParse("1Ki")
	oneKIUnabbreviated := apiresource.MustParse("1024")

	hundredMilli := apiresource.MustParse("100m")
	twoHundredMilli := apiresource.MustParse("200m")
	oneUnit := apiresource.MustParse("1")
	oneUnitDecimalPoint := apiresource.MustParse("1.0")
	oneKi := apiresource.MustParse("1.0Ki")
	oneKiTwoDecimals := apiresource.MustParse("1.00Ki") // 1024, spelled with one more digit
	// Not parsed, so the scales stay -1 and -2.
	oneKiScaleOne := *apiresource.NewScaledQuantity(10240, -1)  // 1024.0
	oneKiScaleTwo := *apiresource.NewScaledQuantity(102400, -2) // 1024.00
	oneE100000 := apiresource.MustParse("1e100000")
	twoE100000 := apiresource.MustParse("2e100000")

	one := apiresource.MustParse("1Gi")
	two := apiresource.MustParse("2Gi")
	maxCapacity := apiresource.MustParse("10Gi")
	overCapacity := apiresource.MustParse("20Gi")

	zero := apiresource.MustParse("0")
	zeroExtremeExponent := apiresource.MustParse("0e-2147483647") // an inf.Dec zero at scale 2147483647
	nineOne := apiresource.MustParse("9.1")
	nineFive := apiresource.MustParse("9.5")
	nineNine := apiresource.MustParse("9.9")
	onesAtLimit := slices.Repeat([]apiresource.Quantity{oneUnit}, resource.CapacityRequestPolicyDiscreteMaxOptions)
	// 1001m, 1002m, ... one more than the limit allows, all of them 2 as integers.
	tooManyFractions := make([]apiresource.Quantity, resource.CapacityRequestPolicyDiscreteMaxOptions+1)
	for i := range tooManyFractions {
		tooManyFractions[i] = *apiresource.NewMilliQuantity(int64(1001+i), apiresource.DecimalSI)
	}
	negOne := apiresource.MustParse("-1")
	maxInt64Q := *apiresource.NewQuantity(math.MaxInt64, apiresource.DecimalSI) // MaxInt64: the largest bound Value() reads faithfully
	maxInt64Plus1 := maxInt64Q.DeepCopy()                                       // MaxInt64+1: the first bound that does not fit int64
	maxInt64Plus1.Add(*apiresource.NewQuantity(1, apiresource.DecimalSI))
	twoPow64 := apiresource.MustParse("18446744073709551616") // a positive multiple of 2^64, whose Value() reads as 0
	hundredExa := apiresource.MustParse("100E")
	thousandExa := apiresource.MustParse("1000E")

	capacityField := field.NewPath("spec", "devices", "capacity")
	policyField := capacityField.Child("requestPolicy")
	validValuesField := policyField.Child("validValues")
	const orderDetail = "values must be sorted in strictly ascending order"
	// Without DRAFractionalCapacityRange the options are compared as integers.
	const integerOrderDetail = orderDetail + " when compared as integers"
	// For options that all compare equal, every entry after the first breaks the strict order.
	orderErrorsAfterFirst := func(values []apiresource.Quantity, detail string) field.ErrorList {
		var errs field.ErrorList
		for i, value := range values[1:] {
			errs = append(errs, field.Invalid(validValuesField.Index(i+1), value.String(), detail))
		}
		return errs
	}
	validRangeField := policyField.Child("validRange")

	scenarios := map[string]struct {
		capacity                    resource.DeviceCapacity
		fractionalCapacityRangeGate bool
		wantFailures                field.ErrorList
	}{
		"no-policy": {
			capacity: testDeviceCapacity(one, nil),
		},
		"policy-without-default": {
			capacity: testDeviceCapacity(one, testCapacityRequestPolicy(nil, nil, nil)),
		},
		"policy-with-valid-values-without-default": {
			capacity: testDeviceCapacity(one, testCapacityRequestPolicy(nil, []apiresource.Quantity{one}, nil)),
			wantFailures: field.ErrorList{
				field.Required(policyField.Child("default"), "required when validValues is defined"),
			},
		},
		"policy-with-valid-range-without-default": {
			capacity: testDeviceCapacity(one, testCapacityRequestPolicy(nil, nil, testValidRange(ptr.To(one), nil, nil))),
			wantFailures: field.ErrorList{
				field.Required(policyField.Child("default"), "required when validRange is defined"),
			},
		},
		"policy-with-valid-range-without-min": {
			capacity: testDeviceCapacity(one, testCapacityRequestPolicy(&one, nil, testValidRange(nil, nil, nil))),
			wantFailures: field.ErrorList{
				field.Required(validRangeField.Child("min"), "required when validRange is defined"),
			},
		},
		"valid-simple-range": {
			capacity: testDeviceCapacity(maxCapacity, testCapacityRequestPolicy(&one, nil, testValidRange(ptr.To(one), nil, nil))),
		},
		"valid-range-with-max": {
			capacity: testDeviceCapacity(maxCapacity, testCapacityRequestPolicy(&one, nil, testValidRange(ptr.To(one), ptr.To(maxCapacity), nil))),
		},
		"valid-range-with-step": {
			capacity: testDeviceCapacity(maxCapacity, testCapacityRequestPolicy(&one, nil, testValidRange(ptr.To(one), nil, ptr.To(one)))),
		},
		"valid-range-with-max-and-step": {
			capacity: testDeviceCapacity(maxCapacity, testCapacityRequestPolicy(&one, nil, testValidRange(ptr.To(one), ptr.To(maxCapacity), ptr.To(one)))),
		},
		"valid-single-option": {
			capacity: testDeviceCapacity(maxCapacity, testCapacityRequestPolicy(&one, []apiresource.Quantity{one}, nil)),
		},
		"valid-two-options": {
			capacity: testDeviceCapacity(maxCapacity, testCapacityRequestPolicy(&one, []apiresource.Quantity{one, maxCapacity}, nil)),
		},
		"default-without-policy": {
			capacity: testDeviceCapacity(maxCapacity, testCapacityRequestPolicy(&one, nil, nil)),
		},
		"more-than-one-policy": {
			capacity: testDeviceCapacity(maxCapacity, testCapacityRequestPolicy(&one,
				[]apiresource.Quantity{one}, testValidRange(ptr.To(one), nil, nil))),
			wantFailures: field.ErrorList{
				field.Forbidden(policyField, `exactly one policy can be specified, cannot specify "validValues" and "validRange" at the same time`),
			},
		},
		"invalid-options": {
			capacity: testDeviceCapacity(maxCapacity, testCapacityRequestPolicy(&one, []apiresource.Quantity{overCapacity}, nil)),
			wantFailures: field.ErrorList{
				field.Invalid(validValuesField.Index(0), "20Gi", "option is larger than capacity value: 10Gi"),
				field.Invalid(validValuesField, "1Gi", "default value is not valid according to the requestPolicy"),
			},
		},
		"valid-fractional-values": {
			// 100m (0.1), 200m (0.2), 1 are ascending, all ≤ maxCapacity
			capacity:                    testDeviceCapacity(maxCapacity, testCapacityRequestPolicy(&hundredMilli, []apiresource.Quantity{hundredMilli, twoHundredMilli, oneUnit}, nil)),
			fractionalCapacityRangeGate: true,
		},
		"zero-option-with-extreme-exponent": {
			capacity:                    testDeviceCapacity(maxCapacity, testCapacityRequestPolicy(&one, []apiresource.Quantity{zeroExtremeExponent, one}, nil)),
			fractionalCapacityRangeGate: true,
		},
		"invalid-options-duplicate": {
			capacity: testDeviceCapacity(maxCapacity, testCapacityRequestPolicy(&one, []apiresource.Quantity{one, one}, nil)),
			wantFailures: field.ErrorList{
				field.Invalid(validValuesField.Index(1), "1Gi", integerOrderDetail),
			},
		},
		"invalid-options-duplicate-normalized": {
			capacity: testDeviceCapacity(maxCapacity, testCapacityRequestPolicy(&oneKIAbbreviated, []apiresource.Quantity{oneKIAbbreviated, oneKIUnabbreviated}, nil)),
			wantFailures: field.ErrorList{
				field.Invalid(validValuesField.Index(1), "1024", integerOrderDetail),
			},
		},
		"invalid-options-duplicate-decimal-point": {
			capacity: testDeviceCapacity(maxCapacity, testCapacityRequestPolicy(&oneUnit, []apiresource.Quantity{oneUnit, oneUnitDecimalPoint}, nil)),
			wantFailures: field.ErrorList{
				field.Invalid(validValuesField.Index(1), "1", integerOrderDetail),
			},
		},
		"options-duplicate-decimal-point-fractional-gate": {
			capacity:                    testDeviceCapacity(maxCapacity, testCapacityRequestPolicy(&oneUnit, []apiresource.Quantity{oneUnit, oneUnitDecimalPoint}, nil)),
			fractionalCapacityRangeGate: true,
			wantFailures: field.ErrorList{
				field.Invalid(validValuesField.Index(1), "1", orderDetail),
			},
		},
		"options-duplicate-binary-scale-fractional-gate": {
			capacity:                    testDeviceCapacity(maxCapacity, testCapacityRequestPolicy(&oneKi, []apiresource.Quantity{oneKi, oneKiTwoDecimals}, nil)),
			fractionalCapacityRangeGate: true,
			wantFailures: field.ErrorList{
				field.Invalid(validValuesField.Index(1), "1Ki", orderDetail),
			},
		},
		"options-too-many-identical-fractional-gate": {
			capacity:                    testDeviceCapacity(maxCapacity, testCapacityRequestPolicy(&oneUnit, slices.Repeat([]apiresource.Quantity{oneUnit}, resource.CapacityRequestPolicyDiscreteMaxOptions+1), nil)),
			fractionalCapacityRangeGate: true,
			wantFailures: field.ErrorList{
				field.TooMany(validValuesField, resource.CapacityRequestPolicyDiscreteMaxOptions+1, resource.CapacityRequestPolicyDiscreteMaxOptions).WithOrigin("maxItems"),
			},
		},
		"options-duplicate-at-limit-fractional-gate": {
			capacity:                    testDeviceCapacity(maxCapacity, testCapacityRequestPolicy(&oneUnit, onesAtLimit, nil)),
			fractionalCapacityRangeGate: true,
			wantFailures:                orderErrorsAfterFirst(onesAtLimit, orderDetail),
		},
		"options-duplicate-out-of-order-fractional-gate": {
			capacity:                    testDeviceCapacity(maxCapacity, testCapacityRequestPolicy(&oneUnit, []apiresource.Quantity{oneUnit, apiresource.MustParse("2"), oneUnitDecimalPoint}, nil)),
			fractionalCapacityRangeGate: true,
			wantFailures: field.ErrorList{
				field.Invalid(validValuesField.Index(2), "1", orderDetail),
			},
		},
		"options-duplicate-different-scale-fractional-gate": {
			capacity:                    testDeviceCapacity(maxCapacity, testCapacityRequestPolicy(&oneKiScaleOne, []apiresource.Quantity{oneKiScaleOne, oneKiScaleTwo}, nil)),
			fractionalCapacityRangeGate: true,
			wantFailures: field.ErrorList{
				field.Invalid(validValuesField.Index(1), "1024", orderDetail),
			},
		},
		"options-large-exponent-fractional-gate": {
			capacity:                    testDeviceCapacity(twoE100000, testCapacityRequestPolicy(&oneE100000, []apiresource.Quantity{oneE100000, twoE100000}, nil)),
			fractionalCapacityRangeGate: true,
		},
		"options-duplicate-large-exponent-fractional-gate": {
			capacity:                    testDeviceCapacity(twoE100000, testCapacityRequestPolicy(&oneE100000, []apiresource.Quantity{oneE100000, oneE100000}, nil)),
			fractionalCapacityRangeGate: true,
			wantFailures: field.ErrorList{
				// The canonical form keeps the exponent a multiple of three.
				field.Invalid(validValuesField.Index(1), "10e99999", orderDetail),
			},
		},
		"options-round-to-same-integer": {
			// Without the gate these all read as 10, so they are not strictly ascending.
			capacity:     testDeviceCapacity(maxCapacity, testCapacityRequestPolicy(&nineFive, []apiresource.Quantity{nineOne, nineFive, nineNine}, nil)),
			wantFailures: orderErrorsAfterFirst([]apiresource.Quantity{nineOne, nineFive, nineNine}, integerOrderDetail),
		},
		"options-round-to-same-integer-at-limit": {
			capacity:     testDeviceCapacity(maxCapacity, testCapacityRequestPolicy(&tooManyFractions[0], tooManyFractions[:resource.CapacityRequestPolicyDiscreteMaxOptions], nil)),
			wantFailures: orderErrorsAfterFirst(tooManyFractions[:resource.CapacityRequestPolicyDiscreteMaxOptions], integerOrderDetail),
		},
		"options-at-limit-fractional-gate": {
			capacity:                    testDeviceCapacity(maxCapacity, testCapacityRequestPolicy(&tooManyFractions[0], tooManyFractions[:resource.CapacityRequestPolicyDiscreteMaxOptions], nil)),
			fractionalCapacityRangeGate: true,
		},
		"options-too-many-round-to-same-integer": {
			// A list that is too long only gets the size error.
			capacity: testDeviceCapacity(maxCapacity, testCapacityRequestPolicy(&tooManyFractions[0], tooManyFractions, nil)),
			wantFailures: field.ErrorList{
				field.TooMany(validValuesField, resource.CapacityRequestPolicyDiscreteMaxOptions+1, resource.CapacityRequestPolicyDiscreteMaxOptions).WithOrigin("maxItems"),
			},
		},
		"options-int64-max-and-plus-one": {
			capacity: testDeviceCapacity(maxInt64Plus1, testCapacityRequestPolicy(ptr.To(maxInt64Q), []apiresource.Quantity{maxInt64Q, maxInt64Plus1}, nil)),
		},
		"options-int64-max-and-plus-one-fractional-gate": {
			capacity:                    testDeviceCapacity(maxInt64Plus1, testCapacityRequestPolicy(ptr.To(maxInt64Q), []apiresource.Quantity{maxInt64Q, maxInt64Plus1}, nil)),
			fractionalCapacityRangeGate: true,
		},
		"options-100E-and-1000E": {
			capacity: testDeviceCapacity(thousandExa, testCapacityRequestPolicy(ptr.To(hundredExa), []apiresource.Quantity{hundredExa, thousandExa}, nil)),
		},
		"options-100E-and-1000E-fractional-gate": {
			capacity:                    testDeviceCapacity(thousandExa, testCapacityRequestPolicy(ptr.To(hundredExa), []apiresource.Quantity{hundredExa, thousandExa}, nil)),
			fractionalCapacityRangeGate: true,
		},
		// An exponent can be up to 2147483647.
		"large-exponent-valid-value": {
			capacity: testDeviceCapacity(
				apiresource.MustParse("1e2147483647"),
				testCapacityRequestPolicy(
					ptr.To(apiresource.MustParse("1e2147483646")),
					[]apiresource.Quantity{apiresource.MustParse("1e2147483646")},
					nil,
				),
			),
			fractionalCapacityRangeGate: true,
		},
		"invalid-options-unsort": {
			capacity: testDeviceCapacity(maxCapacity, testCapacityRequestPolicy(&one, []apiresource.Quantity{two, one}, nil)),
			wantFailures: field.ErrorList{
				field.Invalid(validValuesField.Index(1), one.String(), integerOrderDetail),
			},
		},
		"invalid-range-large-min-small-max": {
			capacity: testDeviceCapacity(maxCapacity, testCapacityRequestPolicy(&two, nil, testValidRange(ptr.To(overCapacity), ptr.To(one), nil))),
			wantFailures: field.ErrorList{
				field.Invalid(validRangeField.Child("min"), "20Gi", "min is larger than capacity value: 10Gi"),
				field.Invalid(validRangeField.Child("default"), "2Gi", "default is less than min: 20Gi"),
				field.Invalid(validRangeField.Child("max"), "20Gi", "min is larger than max: 1Gi"),
				field.Invalid(validRangeField.Child("default"), "2Gi", "default is more than max: 1Gi"),
			},
		},
		"invalid-range-large-max": {
			capacity: testDeviceCapacity(maxCapacity, testCapacityRequestPolicy(&one, nil, testValidRange(ptr.To(one), ptr.To(overCapacity), nil))),
			wantFailures: field.ErrorList{
				field.Invalid(validRangeField.Child("max"), "20Gi", "max is larger than capacity value: 10Gi"),
			},
		},
		"invalid-range-multiple-of-step": {
			capacity: testDeviceCapacity(maxCapacity, testCapacityRequestPolicy(&two, nil, testValidRange(ptr.To(one), ptr.To(maxCapacity), ptr.To(two)))),
			wantFailures: field.ErrorList{
				field.Invalid(validRangeField.Child("step"), "2Gi", "value is not a multiple of a given step (2Gi) from (1Gi)"),
				field.Invalid(validRangeField.Child("step"), "10Gi", "value is not a multiple of a given step (2Gi) from (1Gi)"),
			},
		},
		"range-step-multiple-of-2^64": {
			// step is a positive multiple of 2^64, whose Value() reads as 0; the
			// step-multiple check used to divide by zero on it. Reject it before that.
			capacity: testDeviceCapacity(twoPow64, testCapacityRequestPolicy(ptr.To(zero), nil, testValidRange(ptr.To(zero), nil, ptr.To(twoPow64)))),
			wantFailures: field.ErrorList{
				field.Invalid(validRangeField.Child("step"), "18446744073709551616", "must not be larger than 9223372036854775807"),
			},
		},
		"range-step-at-int64-max": {
			// MaxInt64 is the largest step Value() reads faithfully and must be accepted.
			capacity: testDeviceCapacity(maxInt64Q, testCapacityRequestPolicy(ptr.To(zero), nil, testValidRange(ptr.To(zero), nil, ptr.To(maxInt64Q)))),
		},
		"range-step-int64-max-plus-one": {
			// One past MaxInt64 is the first step that does not fit int64 and must be rejected.
			capacity: testDeviceCapacity(maxInt64Plus1, testCapacityRequestPolicy(ptr.To(zero), nil, testValidRange(ptr.To(zero), nil, ptr.To(maxInt64Plus1)))),
			wantFailures: field.ErrorList{
				field.Invalid(validRangeField.Child("step"), "9223372036854775808", "must not be larger than 9223372036854775807"),
			},
		},
		"range-negative-min-with-step": {
			// A negative min with a step reaches the int64 arithmetic, where a
			// decimal-backed negative can read back positive; reject it.
			capacity: testDeviceCapacity(maxCapacity, testCapacityRequestPolicy(ptr.To(zero), nil, testValidRange(ptr.To(negOne), nil, ptr.To(one)))),
			wantFailures: field.ErrorList{
				field.Invalid(validRangeField.Child("min"), "-1", "must be greater than or equal to 0"),
			},
		},
		"range-fractional-default-integer-range": {
			// A fractional default with an otherwise-integer range must still take the
			// milli path; the integer path rounds the default and accepts a non-multiple.
			capacity:                    testDeviceCapacity(maxCapacity, testCapacityRequestPolicy(ptr.To(hundredMilli), nil, testValidRange(ptr.To(zero), nil, ptr.To(oneUnit)))),
			fractionalCapacityRangeGate: true,
			wantFailures: field.ErrorList{
				field.Invalid(validRangeField.Child("step"), "100m", "value is not a multiple of a given step (1) from (0)"),
			},
		},
		"range-no-step-negative-bounds-accepted": {
			// With no step nothing reads the bounds as an int64, so a negative min and
			// default are accepted, consistently with the pre-existing behavior.
			capacity: testDeviceCapacity(maxCapacity, testCapacityRequestPolicy(ptr.To(negOne), nil, testValidRange(ptr.To(negOne), nil, nil))),
		},
		"valid-range-fractional-step": {
			// min=0.2, step=0.1, max=1, default=0.2, capacity=1: 0.2 = min+0*0.1, 1.0 = min+8*0.1
			capacity: testDeviceCapacity(
				apiresource.MustParse("1"),
				testCapacityRequestPolicy(
					ptr.To(apiresource.MustParse("200m")),
					nil,
					testValidRange(
						ptr.To(apiresource.MustParse("200m")),
						ptr.To(apiresource.MustParse("1")),
						ptr.To(apiresource.MustParse("100m")),
					),
				),
			),
			fractionalCapacityRangeGate: true,
		},
		"invalid-range-fractional-step-not-aligned": {
			// default=0.25 is not a multiple of 0.1 from 0.2; gate must be on for milli-arithmetic
			capacity: testDeviceCapacity(
				apiresource.MustParse("1"),
				testCapacityRequestPolicy(
					ptr.To(apiresource.MustParse("250m")),
					nil,
					testValidRange(
						ptr.To(apiresource.MustParse("200m")),
						ptr.To(apiresource.MustParse("1")),
						ptr.To(apiresource.MustParse("100m")),
					),
				),
			),
			fractionalCapacityRangeGate: true,
			wantFailures: field.ErrorList{
				field.Invalid(validRangeField.Child("step"), "250m", "value is not a multiple of a given step (100m) from (200m)"),
			},
		},
		"invalid-range-large-step": {
			capacity: testDeviceCapacity(maxCapacity, testCapacityRequestPolicy(&one, nil, testValidRange(ptr.To(one), nil, ptr.To(maxCapacity)))),
			wantFailures: field.ErrorList{
				field.Invalid(validRangeField.Child("step"), "10Gi", "one step 11Gi is larger than capacity value: 10Gi"),
			},
		},
		"binary-min-with-large-step": {
			capacity: testDeviceCapacity(
				apiresource.MustParse("2Ki"),
				testCapacityRequestPolicy(
					ptr.To(apiresource.MustParse("1Ki")),
					nil,
					testValidRange(ptr.To(apiresource.MustParse("1Ki")), nil, ptr.To(apiresource.MustParse("1e2147483646"))),
				),
			),
			wantFailures: field.ErrorList{
				field.Invalid(validRangeField.Child("step"), "1e2147483646", "one step 1000000000000000000000000000010e2147483616 is larger than capacity value: 2Ki"),
				field.Invalid(validRangeField.Child("step"), "1e2147483646", boundOverInt64Message),
			},
		},
		"binary-min-with-step-past-int64": {
			capacity: testDeviceCapacity(
				apiresource.MustParse("6Ei"),
				testCapacityRequestPolicy(
					ptr.To(apiresource.MustParse("4Ei")),
					nil,
					testValidRange(ptr.To(apiresource.MustParse("4Ei")), nil, ptr.To(apiresource.MustParse("4Ei"))),
				),
			),
			wantFailures: field.ErrorList{
				field.Invalid(validRangeField.Child("step"), "4Ei", "one step 8Ei is larger than capacity value: 6Ei"),
			},
		},
		"fractional-range-gate-disabled-valid": {
			// gate off, fractional values present — no overflow error, no milli-arithmetic alignment
			capacity: testDeviceCapacity(
				apiresource.MustParse("1"),
				testCapacityRequestPolicy(
					ptr.To(apiresource.MustParse("200m")),
					nil,
					testValidRange(
						ptr.To(apiresource.MustParse("200m")),
						ptr.To(apiresource.MustParse("1")),
						ptr.To(apiresource.MustParse("100m")),
					),
				),
			),
			// fractionalCapacityRangeGate: false (default)
		},
		"fractional-range-gate-disabled-misaligned": {
			// gate off, fractional values present — hasFractional stays false, integer arithmetic
			// treats all sub-integer values as 1, so no misalignment is detected
			capacity: testDeviceCapacity(
				apiresource.MustParse("1"),
				testCapacityRequestPolicy(
					ptr.To(apiresource.MustParse("250m")),
					nil,
					testValidRange(
						ptr.To(apiresource.MustParse("200m")),
						ptr.To(apiresource.MustParse("1")),
						ptr.To(apiresource.MustParse("100m")),
					),
				),
			),
			// fractionalCapacityRangeGate: false (default) — no errors expected
		},
		"fractional-range-overflow-min": {
			// min exceeds MaxMilliValue — rejected when gate is on and range is fractional
			capacity: testDeviceCapacity(
				apiresource.MustParse("100P"),
				testCapacityRequestPolicy(
					ptr.To(apiresource.MustParse("20P")),
					nil,
					testValidRange(ptr.To(apiresource.MustParse("10P")), nil, ptr.To(apiresource.MustParse("100m"))),
				),
			),
			fractionalCapacityRangeGate: true,
			wantFailures: field.ErrorList{
				field.Invalid(validRangeField.Child("default"), "20P", "value cannot be represented as a milli value"),
				field.Invalid(validRangeField.Child("min"), "10P", "value cannot be represented as a milli value"),
			},
		},
		"fractional-too-fine-precision": {
			capacity: testDeviceCapacity(
				apiresource.MustParse("1"),
				testCapacityRequestPolicy(
					ptr.To(apiresource.MustParse("20u")),
					nil,
					testValidRange(ptr.To(apiresource.MustParse("10u")), nil, nil),
				),
			),
			fractionalCapacityRangeGate: true,
			wantFailures: field.ErrorList{
				field.Invalid(validRangeField.Child("default"), "20u", "value cannot be represented as a milli value"),
				field.Invalid(validRangeField.Child("min"), "10u", "value cannot be represented as a milli value"),
			},
		},
		"large-exponent-default-in-range": {
			capacity: testDeviceCapacity(
				apiresource.MustParse("1e2147483647"),
				testCapacityRequestPolicy(
					ptr.To(apiresource.MustParse("1e2147483646")),
					nil,
					testValidRange(ptr.To(apiresource.MustParse("1")), nil, nil),
				),
			),
			fractionalCapacityRangeGate: true,
		},
		"zero-default-with-large-exponent": {
			capacity: testDeviceCapacity(
				apiresource.MustParse("1"),
				testCapacityRequestPolicy(
					ptr.To(apiresource.MustParse("0e2147483647")),
					nil,
					testValidRange(ptr.To(apiresource.MustParse("0")), nil, nil),
				),
			),
			fractionalCapacityRangeGate: true,
		},
	}
	for name, scenario := range scenarios {
		t.Run(name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DRAFractionalCapacityRange, scenario.fractionalCapacityRangeGate)
			errs := validateMultiAllocatableDeviceCapacity(scenario.capacity, capacityField)
			assertFailures(t, scenario.wantFailures, errs)
		})
	}
}

// TestValidValuesSpellingsOfOneValue checks that two spellings of one value count as a repeat, with DRAFractionalCapacityRange on and off.
func TestValidValuesSpellingsOfOneValue(t *testing.T) {
	for _, spellings := range [][]string{
		{"1", "1.0"},
		{"1k", "1000", "1000.0", "1e3"},
		{"1024", "1Ki"},
		{"0", "0m", "0.0", "0e0", "0e2147483647", "0e-2147483647"},
	} {
		first := apiresource.MustParse(spellings[0])
		for _, spelling := range spellings[1:] {
			for _, gate := range []bool{false, true} {
				t.Run(fmt.Sprintf("%s-%s-gate=%t", spellings[0], spelling, gate), func(t *testing.T) {
					featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DRAFractionalCapacityRange, gate)
					validValues := []apiresource.Quantity{first, apiresource.MustParse(spelling)}
					errs := validateRequestPolicyValidValues(first, apiresource.MustParse("1Mi"), validValues, field.NewPath("validValues"))
					if len(errs) != 1 || errs[0].Type != field.ErrorTypeInvalid || errs[0].Field != "validValues[1]" {
						t.Errorf("want one order error for validValues[1], got %v", errs)
					}
				})
			}
		}
	}
}

func TestIsFractionalQuantity(t *testing.T) {
	scenarios := map[string]struct {
		quantity       string
		wantFractional bool
	}{
		"integer":          {quantity: "1", wantFractional: false},
		"whole-milli":      {quantity: "1000m", wantFractional: false},
		"binary-suffix":    {quantity: "1Ki", wantFractional: false},
		"exponent":         {quantity: "1e3", wantFractional: false},
		"large-exponent":   {quantity: "1e100000", wantFractional: false},
		"decimal-fraction": {quantity: "1.5", wantFractional: true},
		"fractional-milli": {quantity: "1500m", wantFractional: true},
		"nano":             {quantity: "1n", wantFractional: true},
	}
	for name, scenario := range scenarios {
		t.Run(name, func(t *testing.T) {
			q := apiresource.MustParse(scenario.quantity)
			if got := isFractionalQuantity(q); got != scenario.wantFractional {
				t.Errorf("isFractionalQuantity(%s) = %v, want %v", scenario.quantity, got, scenario.wantFractional)
			}
			q.ToDec() //nolint:forbidigo,staticcheck // Test-only use of inf.Dec
			if got := isFractionalQuantity(q); got != scenario.wantFractional {
				t.Errorf("isFractionalQuantity(%s) with the inf.Dec backend = %v, want %v", scenario.quantity, got, scenario.wantFractional)
			}
		})
	}
}

func BenchmarkIsFractionalQuantity(b *testing.B) {
	for _, quantity := range []string{"1", "1.5", "1e100000"} {
		q := apiresource.MustParse(quantity)
		b.Run(quantity, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				isFractionalQuantity(q)
			}
		})
	}
}
