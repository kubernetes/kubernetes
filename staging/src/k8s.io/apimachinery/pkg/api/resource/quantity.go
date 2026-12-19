/*
Copyright 2014 The Kubernetes Authors.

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

package resource

import (
	"bytes"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	math "math"
	"math/big"
	"strconv"
	"strings"

	cbor "k8s.io/apimachinery/pkg/runtime/serializer/cbor/direct"

	inf "gopkg.in/inf.v0"
)

// Quantity is a fixed-point representation of a number.
// It provides convenient marshaling/unmarshaling in JSON and YAML,
// in addition to String() and AsInt64() accessors.
//
// The serialization format is:
//
// - `<quantity>`: `<signedNumber><suffix>`
//
// - `<digit>`: `0 | 1 | ... | 9`
//
// - `<digits>`: `<digit> | <digit><digits>`
//
// - `<number>`: `<digits> | <digits>.<digits> | <digits>. | .<digits>`
//
// - `<sign>`: `"+" | "-"`
//
// - `<signedNumber>`: `<number> | <sign><number>`
//
// - `<signedDigits>`: `<digits> | <sign><digits>`
//
// - `<suffix>`: `<binarySI> | <decimalExponent> | <decimalSI>`
//
// - `<binarySI>`: `Ki | Mi | Gi | Ti | Pi | Ei`
//
// - `<decimalSI>`: `n | u | m | "" | k | M | G | T | P | E`
//
// - `<decimalExponent>`: `"e" <signedDigits> | "E" <signedDigits>`
//
// Note that `<suffix>` may be empty, from the `""` case in `<decimalSI>`.
// For `<binarySI>`, 1024 = 1Ki but 1000 = 1k; I didn't choose the
// capitalization. See http://physics.nist.gov/cuu/Units/binary.html.
//
// A decimal quantity is not capped at 2^63-1 in magnitude, and no quantity is
// limited to three decimal places: "18446744073709551616" keeps its value, and
// "1.2345" keeps its precision (String reports it as "1234500u"). Parsing does
// cap a binarySI quantity, silently, at 2^63-1: "8Ei" parses as 2^63-1.
// Parsing keeps at most 29 significant digits, enough for any int64 value at
// nano precision, and rounds any precision beyond this away from zero.
// Parsing also preserves a value only down to nano, rounding a finer non-zero
// value away from zero, so "0.9n" becomes "1n". Parsing saturates the exponent
// to [-2147483647, 2147483647] after accounting for any digits after the
// decimal point, so "0.01e2147483649" keeps its value but "1e4294967297"
// parses as 1e2147483647. The int64 accessors round and may overflow on top
// of that: see Value, MilliValue and ScaledValue.
//
// When a Quantity is parsed from a string, it will remember the type of suffix
// it had, and will use the same type again when it is serialized.
//
// Before serializing, Quantity will be put in "canonical form".
// This means that Exponent/suffix will be adjusted up or down (with a
// corresponding increase or decrease in Mantissa) such that:
//
// - No precision is lost
//
// - No fractional digits will be emitted
//
// - The exponent (or suffix) is as large as possible.
//
// The sign will be omitted unless the number is negative.
//
// Examples:
//
// - 1.5 will be serialized as "1500m"
//
// - 1.5Gi will be serialized as "1536Mi"
//
// Note that the quantity will NEVER be internally represented by a
// floating point number. That is the whole point of this exercise.
//
// Non-canonical values will still parse as long as they are well formed,
// but will be re-emitted in their canonical form. (So always use canonical
// form, or don't diff.)
//
// This format is intended to make it difficult to use these numbers without
// writing some sort of special handling code in the hopes that that will
// cause implementors to also use a fixed point implementation.
//
// ---
// Quantity is a value type. Each shallow copy is independent from its source.
//
// +protobuf=true
// +protobuf.embed=string
// +protobuf.options.marshal=false
// +protobuf.options.(gogoproto.goproto_stringer)=false
// +k8s:deepcopy-gen=true
// +k8s:openapi-gen=true
// +k8s:openapi-model-package=io.k8s.apimachinery.pkg.api.resource
type Quantity struct {
	// i is the quantity in int64 scaled form, if d.Dec == nil
	i int64Amount
	// d is the quantity in inf.Dec form if d.Dec != nil
	d infDecAmount
	// s caches a Quantity's string form to avoid recalculation. Functions that
	// mutate Quantity must clear this cached string to invalidate it. Functions
	// that read the value must check if Format (an exported field) has changed,
	// since that also invalidates the cached string. If the cached string is
	// found to be invalid due to a Format change, the read function must then
	// compute a valid result and return it, but must not clear the cached
	// string, since that would lead to race conditions in read-only paths.
	s cachedString
	// Format provides access to the Format of this quantity. Format is unsafe to
	// modify concurrently with method calls from other goroutines (even to
	// read-only methods). Modifying Format is supported but discouraged and can
	// have negative performance implications since it can invalidate the cached
	// string value and force all read paths to recompute the string until
	// CacheString() is called. Consider creating a new Quantity with the desired
	// Format instead.
	// See the comment for Canonicalize for more details about Format.
	Format
}

// CanonicalValue allows a quantity amount to be converted to a string.
type CanonicalValue interface {
	// AsCanonicalBytes returns a byte array representing the string representation
	// of the value mantissa and an int32 representing its exponent in base-10. Callers may
	// pass a byte slice to the method to avoid allocations.
	AsCanonicalBytes(out []byte) ([]byte, int32)
	// AsCanonicalBase1024Bytes returns a byte array representing the string representation
	// of the value mantissa and an int32 representing its exponent in base-1024. Callers
	// may pass a byte slice to the method to avoid allocations.
	AsCanonicalBase1024Bytes(out []byte) ([]byte, int32)
}

// Format lists the three possible formattings of a quantity.
type Format string

const (
	DecimalExponent = Format("DecimalExponent") // e.g., 12e6
	BinarySI        = Format("BinarySI")        // e.g., 12Mi (12 * 2^20)
	DecimalSI       = Format("DecimalSI")       // e.g., 12M  (12 * 10^6)
)

// cachedString holds a Quantity's string form.
type cachedString struct {
	// str is the string representation.
	str string

	// format tracks the format of this string. Note that it can differ from the
	// Quantity's Format field after a caller updates the exported Format field
	// directly. If this happens, this cachedString is stale and is not used.
	format formatCode
}

// validFor reports whether this cachedString is set and still valid for a
// Quantity's current Format. This provides a read path cache invalidation check
// for a Quantity's cachedString. This does not handle invalidation of Quantity
// value changes. This must be handled by the functions that update the value by
// clearing the cachedString.
func (s cachedString) validFor(format Format) bool {
	return len(s.str) > 0 && s.format == formatCodeOf(format)
}

// assertUnreachable is called from code paths that should be unreachable,
// and is swappable for a panic when exercised from tests.
var assertUnreachable = func(msg string) {}

// formatCode identifies a Format in a compact byte representation.
type formatCode uint8

const (
	formatCodeUnknown formatCode = iota
	formatCodeDecimalExponent
	formatCodeBinarySI
	formatCodeDecimalSI
)

func formatCodeOf(format Format) formatCode {
	switch format {
	case DecimalExponent:
		return formatCodeDecimalExponent
	case BinarySI:
		return formatCodeBinarySI
	case DecimalSI:
		return formatCodeDecimalSI
	}
	return formatCodeUnknown
}

// newCachedString records str, a string form of a Quantity written for format.
func newCachedString(str string, format Format) cachedString {
	return cachedString{str: str, format: formatCodeOf(format)}
}

// MustParse turns the given string into a quantity or panics; for tests
// or other cases where you know the string is valid.
func MustParse(str string) Quantity {
	q, err := ParseQuantity(str)
	if err != nil {
		panic(fmt.Errorf("cannot parse '%v': %v", str, err))
	}
	return q
}

const (
	// splitREString is used to separate a number from its suffix; as such,
	// this is overly permissive, but that's OK-- it will be checked later.
	splitREString = "^([+-]?[0-9.]+)([eEinumkKMGTP]*[-+]?[0-9]*)$"
)

var (
	// Errors that could happen while parsing a string.
	ErrFormatWrong = errors.New("quantities must match the regular expression '" + splitREString + "'")
	ErrNumeric     = errors.New("unable to parse numeric part of quantity")
	ErrSuffix      = errors.New("unable to parse quantity's suffix")
)

// parseQuantityString is a fast scanner for quantity values. For example, given
// a string of "-1.025Ti" parseQuantityString returns:
//
// (positive: false, num: "1", denom: "025", suffix: "Ti").
//
// The return values contain the number parts, including:
//   - positive, which is false if str starts with "-".
//   - num, which represents the integer part, without leading zeros, or "0" if that leaves
//     no digits.
//   - denom, which represents the fractional part: the digits after the decimal point, or
//     "" if there are none.
//   - suffix, which represents the rest of str, such as "Ki", "m" or "e-3".
//   - defaultedNum, which is true if num was not parsed from the input and was defaulted to "0".
//
// err is ErrFormatWrong if str has characters that fit none of these parts.
func parseQuantityString(str string) (positive bool, num, denom, suffix string, defaultedNum bool, err error) {
	positive = true
	pos := 0
	end := len(str)

	// handle leading sign
	if pos < end {
		switch str[0] {
		case '-':
			positive = false
			pos++
		case '+':
			pos++
		}
	}

	// strip leading zeros
	sawZeros := false
Zeroes:
	for i := pos; ; i++ {
		if i >= end {
			defaultedNum = !sawZeros
			num = "0"
			return
		}
		switch str[i] {
		case '0':
			sawZeros = true
			pos++
		default:
			break Zeroes
		}
	}

	// extract the integer part
Num:
	for i := pos; ; i++ {
		if i >= end {
			num = str[pos:end]
			return
		}
		switch str[i] {
		case '0', '1', '2', '3', '4', '5', '6', '7', '8', '9':
		default:
			num = str[pos:i]
			pos = i
			break Num
		}
	}

	// if we stripped all numerator positions, always return 0
	if len(num) == 0 {
		defaultedNum = !sawZeros
		num = "0"
	}

	// handle a fractional part
	if pos < end && str[pos] == '.' {
		pos++
	Denom:
		for i := pos; ; i++ {
			if i >= end {
				denom = str[pos:end]
				return
			}
			switch str[i] {
			case '0', '1', '2', '3', '4', '5', '6', '7', '8', '9':
			default:
				denom = str[pos:i]
				pos = i
				break Denom
			}
		}
		// TODO: we currently allow 1.G, but we may not want to in the future.
		// if len(denom) == 0 {
		// 	err = ErrFormatWrong
		// 	return
		// }
	}

	// grab the elements of the suffix
	suffixStart := pos
	for i := pos; ; i++ {
		if i >= end {
			suffix = str[suffixStart:end]
			return
		}
		if !strings.ContainsAny(str[i:i+1], "eEinumkKMGTP") {
			pos = i
			break
		}
	}
	if pos < end {
		switch str[pos] {
		case '-', '+':
			pos++
		}
	}
Suffix:
	for i := pos; ; i++ {
		if i >= end {
			suffix = str[suffixStart:end]
			return
		}
		switch str[i] {
		case '0', '1', '2', '3', '4', '5', '6', '7', '8', '9':
		default:
			break Suffix
		}
	}
	// we encountered a non decimal in the Suffix loop, but the last character
	// was not a valid exponent
	err = ErrFormatWrong
	return
}

// ParseQuantity turns str into a Quantity, or returns an error.
func ParseQuantity(str string) (Quantity, error) {
	if len(str) == 0 {
		return Quantity{}, ErrFormatWrong
	}
	if str == "0" {
		return Quantity{Format: DecimalSI, s: newCachedString(str, DecimalSI)}, nil
	}

	positive, num, denom, suf, defaultedNum, err := parseQuantityString(str)
	if err != nil {
		return Quantity{}, err
	}

	base, parsedExponent, format, ok := quantitySuffixer.interpret(suffix(suf))
	if !ok {
		return Quantity{}, ErrSuffix
	}
	// Earlier releases narrowed the exponent to int32. An exponent too big for
	// int32 wrapped around. We track this in maybeOverflowedExponent so we can
	// preserve the error-returning behavior of earlier releases in the below parser code.
	maybeOverflowedExponent := int32(parsedExponent)
	// Saturate so scale arithmetic can't overflow. The 2x multiplier to math.MaxInt32
	// gives room for an out of range exponent that is reduced by digits after the decimal point.
	exponent := min(max(parsedExponent, math.MinInt32), 2*math.MaxInt32)
	// Earlier releases always accepted zero regardless of the exponent. We
	// track if we got a zero to more easily handle compatibility with earlier
	// releases.
	isZero := num == "0" && strings.TrimLeft(denom, "0") == ""
	if isZero {
		// To preserve the behavior of earlier releases, a zero keeps the possibly wrapped
		// exponent. A number with no digits then parses or fails as before, and a
		// zero keeps the small scale earlier releases gave it (a huge scale makes
		// AsFloat64Slow very slow).
		exponent = int64(maybeOverflowedExponent)
	}

	precision := int32(0)
	scale := int32(0)
	mantissa := int64(1)
	forceRecanonicalize := false
	switch format {
	case DecimalExponent, DecimalSI:
		// if we have a denominator, shift the entire value to the left by the number of places in the
		// denominator. We do this before we saturate.
		scale = int32(min(max(exponent-int64(len(denom)), math.MinInt32), math.MaxInt32))
		precision = maxInt64Factors - int32(len(num)+len(denom))
		// preserves compatibility with recanonicalizing integers >18 digits long, even if they are in int64 range
		forceRecanonicalize = precision <= 0
	case BinarySI:
		scale = 0
		switch {
		case exponent >= 0 && len(denom) == 0:
			// only handle positive binary numbers with the fast path
			mantissa = int64(int64(mantissa) << uint64(exponent))
			// 1Mi (2^20) has ~6 digits of decimal precision, so exponent*3/10 -1 is roughly the precision
			precision = 15 - int32(len(num)) - int32(float32(exponent)*3/10) - 1
		default:
			precision = -1
		}
	default:
		return Quantity{}, ErrFormatWrong
	}

	if precision >= 0 {
		if scale >= int32(Nano) { // fast path: build an int64Amount directly, without inf.Dec.
			// Before exponents saturated, ParseQuantity rejected "1e2147483648" but accepted
			// "1.25e2147483648". To preserve that, we reject only when
			// len(denom) == 0, where there are no digits after the decimal
			// point.
			if !Scale(maybeOverflowedExponent).canInfScale() && len(denom) == 0 {
				return Quantity{}, ErrSuffix
			}
			shifted := num + denom

			uvalue, err := strconv.ParseUint(shifted, 10, 64)
			if err == nil {
				var value int64
				signApplied := false
				inRange := false
				if uvalue <= math.MaxInt64 {
					// fits in positive int64 range
					value = int64(uvalue)
					inRange = true
				} else if !positive && uvalue == uint64(math.MaxInt64)+1 {
					// special case: absolute value of math.MinInt64
					value = math.MinInt64 // already negative, skip negation later
					signApplied = true
					inRange = true
				}
				if inRange {
					if result, ok := int64Multiply(value, int64(mantissa)); ok {
						if !positive && !signApplied {
							result = -result
						}
						// if the number is in canonical form, reuse the string
						switch format {
						case BinarySI:
							if !forceRecanonicalize && exponent%10 == 0 && (value&0x07 != 0) {
								return Quantity{i: int64Amount{value: result, scale: Scale(scale)}, Format: format, s: newCachedString(str, format)}, nil
							}
						default:
							if !forceRecanonicalize && scale%3 == 0 && !strings.HasSuffix(shifted, "000") && shifted[0] != '0' {
								return Quantity{i: int64Amount{value: result, scale: Scale(scale)}, Format: format, s: newCachedString(str, format)}, nil
							}
						}
						q := Quantity{i: int64Amount{value: result, scale: Scale(scale)}, Format: format}
						q.CacheString()
						return q, nil
					}
				}
			}
		}
	}

	// Handle a number with no digits, such as "-.Pi", as an error.
	if len(denom) == 0 && (len(num) == 0 || defaultedNum) {
		return Quantity{}, ErrNumeric
	}

	maxDigits := maxSignificantDigits
	if base == 2 {
		maxDigits = maxBinarySISignificantDigits
	}
	amount, ok := decFromDigits(positive, num, denom, maxDigits)
	if !ok {
		return Quantity{}, ErrNumeric
	}

	// So that no one but us has to think about suffixes, remove it.
	if base == 10 {
		// Keep returning this error when the narrowed exponent is math.MinInt32,
		// except for the inputs the int64 fast path above took before exponents
		// saturated: digits after the decimal point, at most 19 digits, and an
		// int64 value, as in "1.25e-2147483648".
		if !Scale(maybeOverflowedExponent).canInfScale() && !isZero {
			if _, fitsInt64 := amount.Unscaled(); len(denom) == 0 || precision < 0 || !fitsInt64 {
				return Quantity{}, ErrSuffix
			}
		}
		widenedExponentScale := widenedScale(exponent)

		// amount only contains the whole number part+fractional part at this point (with no exponent / suffix).
		// Values that kept fractional digits have scale < 0.
		// Values whose rounding dropped integer digits have scale > 0.
		// All other values have scale 0, including values whose rounding dropped all fractional digits.
		widenedAmountScale := widenInfScale(amount.Scale())

		effectiveScale, _ := narrowScale(widenedAmountScale + widenedExponentScale)
		// We ignore the fits return value and saturate to scale to math.MinInt32 or math.MaxInt32.
		effectiveInfScale, canInfScale := effectiveScale.infScale()
		if canInfScale {
			amount.SetScale(effectiveInfScale)
		} else {
			// We can only get here for a negative scale that doesn't fit. We deal with this
			// edge case by doing some rounding early. Since we haven't applied the exponent
			// yet, we figure out the scale we need to round to, so that when the
			// exponent is later set, we end with nano scale precision.

			// The exponent is negative here, and the clamp above keeps it at
			// least math.MinInt32, so the subtraction below fits.
			scaleBeforeExponent, fits := narrowScale(widenScale(Nano) - widenedExponentScale)
			if !fits {
				assertUnreachable("scaleBeforeExponent did not fit")
			}
			beforeExponentAmount, _ := infDecAmount{amount}.AsScale(scaleBeforeExponent)
			amount = beforeExponentAmount.Dec // TODO: If we add an inf.Dec asScale utility, we can avoid converting to/from infDecAmount here

			// We've reduced precision to nanos for a negative exponent number, so finally,
			// we apply the exponent by setting nano as the scale.
			amount.SetScale(nanoInfScale)
		}
	} else if base == 2 {
		// numericSuffix = 2 ** exponent
		numericSuffix := big.NewInt(1).Lsh(bigOne, uint(exponent))
		ub := amount.UnscaledBig()
		amount.SetUnscaledBig(ub.Mul(ub, numericSuffix))
	}

	// Cap at min/max bounds.
	sign := amount.Sign()
	if sign == -1 {
		amount.Neg(amount)
	}

	// This rounds non-zero values up to the minimum representable value, under the theory that
	// if you want some resources, you should get some resources, even if you asked for way too small
	// of an amount.  Arguably, this should be inf.RoundHalfUp (normal rounding), but that would have
	// the side effect of rounding values < .5n to zero.
	if v, ok := amount.Unscaled(); v != int64(0) || !ok {
		// AsScale rounds values with sub-nano digits up to the next multiple of
		// 1n without expanding larger scales into nano digits.
		rounded, _ := infDecAmount{amount}.AsScale(Nano)
		amount = rounded.Dec
	}

	// The max is just a simple cap.
	// TODO: this prevents accumulating quantities greater than int64, for instance quota across a cluster
	if format == BinarySI && amount.Cmp(maxAllowed.Dec) > 0 {
		amount.Set(maxAllowed.Dec)
	}

	if format == BinarySI && amount.Cmp(decOne) < 0 && amount.Cmp(decZero) > 0 {
		// This avoids rounding and hopefully confusion, too.
		format = DecimalSI
	}
	if sign == -1 {
		amount.Neg(amount)
	}

	q := Quantity{d: infDecAmount{amount}, Format: format}
	q.CacheString()
	return q, nil
}

// maxSignificantDigits is how many significant digits ParseQuantity keeps for a
// DecimalSI or DecimalExponent quantity. 29 digits hold the sum of two int64
// values at nano precision (20 integer digits + 9), so such a sum reads back
// unchanged after it is written. maxScaleGap uses 29 in Add and Sub for the
// same reason.
const maxSignificantDigits = 29

// maxBinarySISignificantDigits is how many significant digits ParseQuantity
// keeps in front of a BinarySI suffix. A BinarySI quantity is a whole number of
// nanos up to 2^63-1, and writing any of those in front of Ei takes at most 70
// digits.
const maxBinarySISignificantDigits = 70

// decFromDigits converts the digits of a decimal number to an inf.Dec. It keeps
// at most maxDigits significant digits and then rounds any precision finer than
// that away from zero. For example, with maxDigits 3, integerDigits "12" and
// decimalDigits "345" become 12.4, or -12.4 if positive is false.
//
// decFromDigits takes these parts of the parsed quantity string:
//   - positive, which indicates whether the number is positive or negative.
//   - integerDigits, which represents the integer part: the digits before the decimal point.
//   - decimalDigits, which represents the fractional part: the digits after the decimal point, or
//     "" if there are none.
func decFromDigits(positive bool, integerDigits, decimalDigits string, maxDigits int) (result *inf.Dec, fits bool) {
	// Process the number as a string of significantDigits (without a decimal point) until it is bounded.
	// decimalPointScale tracks the position of the decimal point.
	significantDigits := strings.TrimLeft(integerDigits+decimalDigits, "0")
	if significantDigits == "" {
		// Zero has no significant digits. Keep one 0 so SetString has a digit to parse.
		significantDigits = "0"
	}
	decimalPointScale := -widenedScale(len(decimalDigits))

	// If the number exceeds the limit, keep track of the digits dropped and increase the
	// decimalPointScale to account for the digits dropped.
	boundedSignificantDigits := significantDigits
	dropped := ""
	if len(significantDigits) > maxDigits {
		boundedSignificantDigits, dropped = significantDigits[:maxDigits], significantDigits[maxDigits:]
		decimalPointScale += widenedScale(len(dropped))
	}

	// Now that the string is bounded, create an inf.Dec from it.
	amount := new(inf.Dec)
	if _, ok := amount.UnscaledBig().SetString(boundedSignificantDigits, 10); !ok {
		// The integerDigits and decimalDigits were already successfully parsed before decFromDigits was called
		assertUnreachable("decFromDigits: digits did not parse")
		return nil, false
	}

	// If any non-zero digits were dropped, round away from zero.
	if strings.TrimLeft(dropped, "0") != "" {
		amount.UnscaledBig().Add(amount.UnscaledBig(), bigOne)
	}
	// Apply the sign
	if !positive {
		amount.Neg(amount)
	}

	// Apply the decimal point
	scale, fits := narrowScale(decimalPointScale)
	infScale, canInfScale := scale.infScale()
	if !fits || !canInfScale {
		// maxDigits limits the digits kept, not the decimalPointScale. A large number of dropped
		// digits, or digits after the decimal point, results in a decimalPointScale out of a
		// Scale's range. That takes at least 2^31 (about 2 billion) digits, a string of at least 2 GiB.
		return nil, false
	}
	amount.SetScale(infScale)
	return amount, true
}

// DeepCopy returns a deep-copy of the Quantity value.
//
// Deprecated: Quantity is now a normal value type, so a regular shallow copy can be used instead of this method. No need to update existing code, DeepCopy is not going to be removed.
//
//go:fix inline
func (q Quantity) DeepCopy() Quantity {
	return q
}

// OpenAPISchemaType is used by the kube-openapi generator when constructing
// the OpenAPI spec of this type.
//
// See: https://github.com/kubernetes/kube-openapi/tree/master/pkg/generators
func (_ Quantity) OpenAPISchemaType() []string { return []string{"string"} }

// OpenAPISchemaFormat is used by the kube-openapi generator when constructing
// the OpenAPI spec of this type.
func (_ Quantity) OpenAPISchemaFormat() string { return "" }

// OpenAPIV3OneOfTypes is used by the kube-openapi generator when constructing
// the OpenAPI v3 spec of this type.
func (Quantity) OpenAPIV3OneOfTypes() []string { return []string{"string", "number"} }

// exponentNotationBinarySIShortCircuitThreshold is Scale well all values that CanonicalizeBytes
// will serialize with a BinarySI suffix.
// 10^70 is value is well above 1024^7 (and the smallest base 10 exponent that 1024^7
// divides into evenly) but low enough that all scales below this value can safely
// be handled by CanonicalizeBytes without short-circuiting.
const exponentNotationBinarySIShortCircuitThreshold = 70

// CanonicalizeBytes returns the canonical form of q and its suffix (see comment on Quantity).
//
// Note about BinarySI:
//   - If q.Format is set to BinarySI and q.Amount represents a non-zero value between
//     -1 and +1, it will be emitted as if q.Format were DecimalSI.
//   - Otherwise, if q.Format is set to BinarySI, fractional parts of q.Amount will be
//     rounded up. (1.1i becomes 2i.)
func (q *Quantity) CanonicalizeBytes(out []byte) (result, suffix []byte) {
	if q.IsZero() {
		return zeroBytes, nil
	}

	var rounded CanonicalValue
	format := q.Format
	switch format {
	case DecimalExponent, DecimalSI:
	case BinarySI:
		if q.CmpInt64(-1024) > 0 && q.CmpInt64(1024) < 0 {
			// This avoids rounding and hopefully confusion, too.
			format = DecimalSI
		} else if q.widenedScale() >= exponentNotationBinarySIShortCircuitThreshold {
			// Short-circuit the base-1024 computation since q must be written in base1024Exponent notation.
			format = DecimalExponent
		} else {
			var exact bool
			if rounded, exact = q.AsScale(0); !exact {
				// Don't lose precision-- show as DecimalSI
				format = DecimalSI
			}
		}
	default:
		format = DecimalExponent
	}

	// TODO: If BinarySI formatting is requested but would cause rounding, upgrade to
	// one of the other formats.
	switch format {
	case DecimalExponent, DecimalSI:
		number, exponent := q.AsCanonicalBytes(out)
		suffix, ok := quantitySuffixer.constructBytes(10, exponent, format)
		if !ok {
			// DecimalSI only defines suffixes up to "E" (10^18). For a larger
			// exponent there is no suffix, so fall back to decimal exponent
			// notation ("e") instead of dropping the exponent, which would
			// silently corrupt the value (e.g. "1000E" serializing to "1").
			if suffix, ok = quantitySuffixer.constructBytes(10, exponent, DecimalExponent); !ok {
				assertUnreachable("CanonicalizeBytes: no DecimalExponent suffix")
			}
		}
		return number, suffix
	default:
		// format must be BinarySI
		number, base1024Exponent := rounded.AsCanonicalBase1024Bytes(out)
		base2Exponent := base1024Exponent * 10
		suffix, ok := quantitySuffixer.constructBytes(2, base2Exponent, format)
		if !ok && base1024Exponent != 0 {
			// A BinarySI that is below a scale of
			// exponentNotationBinarySIShortCircuitThreshold but mantissa large enough so
			// that the effective scale is above 1024^7 we still write it in decimal format.
			number, base10Exponent := rounded.AsCanonicalBytes(out)
			suffix, ok := quantitySuffixer.constructBytes(10, base10Exponent, DecimalExponent)
			if !ok {
				assertUnreachable("CanonicalizeBytes: no DecimalExponent suffix")
			}
			return number, suffix
		}
		return number, suffix
	}
}

// AsApproximateFloat64 returns a float64 representation of the quantity which
// may lose precision. If precision matter more than performance, see
// AsFloat64Slow. If the value of the quantity is outside the range of a
// float64 +Inf/-Inf will be returned.
func (q *Quantity) AsApproximateFloat64() float64 {
	var base float64
	var exponent int
	if q.d.Dec != nil {
		base, _ = big.NewFloat(0).SetInt(q.d.Dec.UnscaledBig()).Float64()
		exponent = -int(q.d.Dec.Scale())
	} else {
		base = float64(q.i.value)
		exponent = int(q.i.scale)
	}
	// Avoid 0 * Inf, which returns NaN.
	if base == 0 || exponent == 0 {
		return base
	}

	return base * math.Pow10(exponent)
}

// AsFloat64Slow returns a float64 representation of the quantity.  This is
// more precise than AsApproximateFloat64 but significantly slower.  If the
// value of the quantity is outside the range of a float64 +Inf/-Inf will be
// returned.
func (q *Quantity) AsFloat64Slow() float64 {
	scale := q.widenedScale()
	sign := q.Sign()

	// special case 0 regardless of scale
	if sign == 0 {
		return 0.0
	}

	infDec := q.internalReadOnlyDec()
	unscaledBig := new(big.Int).Set(infDec.UnscaledBig())

	// Move factors of 10 from the value into the scale.
	unscaledBig, scaleFromValue := removeBigIntFactors(unscaledBig, bigTen)
	scale += widenedScale(scaleFromValue)

	// smaller than the smallest representable non-zero float
	if scale < -324 {
		return 0.0
	}

	// outside float range limits, return +Inf/-Inf
	if scale > 309 {
		return math.Inf(sign)
	}

	var absScale int64
	if scale < 0 {
		absScale = -int64(scale)
	} else {
		absScale = int64(scale)
	}

	pow10AbsScale := big.NewInt(10)
	pow10AbsScale = pow10AbsScale.Exp(pow10AbsScale, big.NewInt(absScale), nil)

	var resultBigFloat *big.Float
	if scale > 0 {
		resultBigInt := new(big.Int).Mul(unscaledBig, pow10AbsScale)
		resultBigFloat = new(big.Float).SetInt(resultBigInt)
	} else {
		pow10AbsScaleFloat := new(big.Float).SetInt(pow10AbsScale)
		resultBigFloat = new(big.Float).SetInt(unscaledBig)
		resultBigFloat = resultBigFloat.Quo(resultBigFloat, pow10AbsScaleFloat)
	}

	result, _ := resultBigFloat.Float64()
	return result
}

// AsInt64 returns a representation of the current value as an int64 if a fast conversion
// is possible. If false is returned, callers must use the inf.Dec form of this quantity.
func (q *Quantity) AsInt64() (int64, bool) {
	if q.d.Dec != nil {
		return 0, false
	}
	return q.i.AsInt64()
}

// ToDec promotes the quantity in place to use an inf.Dec representation and returns itself.
//
// This function is unsafe to call concurrently with method calls from other
// goroutines (even to read-only methods).
//
// Deprecated: ToDec is deprecated since it exposes the internal inf.Dec representation.
// Remove all calls since Quantity promotes to inf.Dec automatically when needed.
func (q *Quantity) ToDec() *Quantity {
	if q.d.Dec == nil {
		q.d.Dec = q.i.AsDec()
		q.i = int64Amount{}
	}
	return q
}

// AsDec returns the quantity as represented by a scaled inf.Dec. The returned
// quantity is a copy to avoid accidentally modifying the original.
//
// Deprecated: AsDec is deprecated since it exposes the internal inf.Dec representation.
// Use Quantity methods directly instead, such as Cmp, Add, Sub, etc.
func (q *Quantity) AsDec() *inf.Dec {
	if q.d.Dec != nil {
		return new(inf.Dec).Set(q.d.Dec)
	}
	return q.i.AsDec()
}

// internalReadOnlyDec is AsDec without the defensive copy. This may only be
// used internally in the Quantity implementation where we can guarantee the
// returned value will not be modified.
func (q *Quantity) internalReadOnlyDec() *inf.Dec {
	if q.d.Dec != nil {
		return q.d.Dec
	}
	return q.i.AsDec()
}

// AsCanonicalBytes returns the canonical byte representation of this quantity as a mantissa
// and base 10 exponent. The out byte slice may be passed to the method to avoid an extra
// allocation.
func (q *Quantity) AsCanonicalBytes(out []byte) (result []byte, exponent int32) {
	if q.d.Dec != nil {
		return q.d.AsCanonicalBytes(out)
	}
	return q.i.AsCanonicalBytes(out)
}

// IsZero returns true if the quantity is equal to zero.
func (q *Quantity) IsZero() bool {
	if q.d.Dec != nil {
		return q.d.Dec.Sign() == 0
	}
	return q.i.value == 0
}

// Sign returns 0 if the quantity is zero, -1 if the quantity is less than zero, or 1 if the
// quantity is greater than zero.
func (q *Quantity) Sign() int {
	if q.d.Dec != nil {
		return q.d.Dec.Sign()
	}
	return q.i.Sign()
}

// AsScale returns the current value, rounded away from zero to set a minimum
// scale, and returns false if the scale resulted in a loss of precision.
//
// For example:
//   - (1.1e5).AsScale(3) returns 1.1e5, true
//   - (1.1e5).AsScale(4) returns 1.1e5, true
//   - (1.1e5).AsScale(5) returns 2e5, false
//   - (1.1e5).AsScale(6) returns 1e6, false
//   - (-1.1e5).AsScale(5) returns -2e5, false
func (q *Quantity) AsScale(scale Scale) (CanonicalValue, bool) {
	if q.d.Dec != nil {
		return q.d.AsScale(scale)
	}
	return q.i.AsScale(scale)
}

// RoundUp updates the quantity to the provided scale, ensuring that the value is at
// least 1. False is returned if the rounding operation resulted in a loss of precision.
// Negative numbers are rounded away from zero (-9 scale 1 rounds to -10).
//
// This function is unsafe to call concurrently with method calls from other
// goroutines (even to read-only methods).
func (q *Quantity) RoundUp(scale Scale) bool {
	// avoid clearing the string value if we have already calculated it
	if q.widenedScale() >= widenScale(scale) {
		return true
	}
	q.s = cachedString{}
	if q.d.Dec != nil {
		d, exact := q.d.AsScale(scale)
		q.d = d
		return exact
	}
	i, exact := q.i.AsScale(scale)
	q.i = i
	return exact
}

// widenedScale returns the base-10 scale exponent as a widenedScale.
func (q *Quantity) widenedScale() widenedScale {
	if q.d.Dec != nil {
		return q.d.widenedScale()
	}
	return q.i.widenedScale()
}

// Add adds the provide y quantity to the current value. If the current value is zero,
// the format of the quantity will be updated to the format of y.
//
// If non-zero operand values are more than 29 orders of magnitude apart, the finer-grained
// operand is rounded away from zero before the values are summed.
//
// This function is unsafe to call concurrently with method calls from other
// goroutines (even to read-only methods).
func (q *Quantity) Add(y Quantity) {
	q.s = cachedString{}
	if q.d.Dec == nil && y.d.Dec == nil {
		if q.i.value == 0 {
			q.Format = y.Format
		}
		if q.i.Add(y.i) {
			return
		}
	} else if q.IsZero() {
		q.Format = y.Format
	}
	q.ToDec()
	q.d.Dec = addDecBoundedScale(q.d.Dec, y.internalReadOnlyDec())
}

// Sub subtracts the provided quantity from the current value in place. If the current
// value is zero, the format of the quantity will be updated to the format of y.
//
// If non-zero operand values are more than 29 orders of magnitude apart, the finer-grained
// operand is rounded away from zero before the values are subtracted.
//
// This function is unsafe to call concurrently with method calls from other
// goroutines (even to read-only methods).
func (q *Quantity) Sub(y Quantity) {
	q.s = cachedString{}
	if q.IsZero() {
		q.Format = y.Format
	}
	if q.d.Dec == nil && y.d.Dec == nil && q.i.value == 0 && y.i.value == mostNegative {
		// 0 - y is exactly -y. Negating a copy of y keeps y's own scale and avoids
		// aligning it against a scale-0 zero in the inf.Dec fallback, which builds
		// 10^scale and overflows inf.Dec at the most negative scale.
		q.i = y.i
		q.Neg()
		return
	}
	if q.d.Dec == nil && y.d.Dec == nil && q.i.Sub(y.i) {
		return
	}
	q.ToDec()
	q.d.Dec = subDecBoundedScale(q.d.Dec, y.internalReadOnlyDec())
}

// Mul multiplies the provided y to the current value.
// It will return false if the result is inexact. Otherwise, it will return true.
//
// This function is unsafe to call concurrently with method calls from other
// goroutines (even to read-only methods).
func (q *Quantity) Mul(y int64) bool {
	q.s = cachedString{}
	if q.d.Dec == nil && q.i.Mul(y) {
		return true
	}
	q.ToDec()
	q.d.Dec = new(inf.Dec).Mul(q.d.Dec, inf.NewDec(y, inf.Scale(0)))
	return q.d.Dec.UnscaledBig().IsInt64()
}

// Cmp returns 0 if the quantity is equal to y, -1 if the quantity is less than y, or 1 if the
// quantity is greater than y.
// Cmp does not modify q or y.
func (q *Quantity) Cmp(y Quantity) int {
	if q.d.Dec == nil && y.d.Dec == nil {
		return q.i.Cmp(y.i)
	}
	return cmpDec(q.internalReadOnlyDec(), y.internalReadOnlyDec())
}

// CmpInt64 returns 0 if the quantity is equal to y, -1 if the quantity is less than y, or 1 if the
// quantity is greater than y.
func (q *Quantity) CmpInt64(y int64) int {
	if q.d.Dec != nil {
		return cmpDec(q.d.Dec, inf.NewDec(y, inf.Scale(0)))
	}
	return q.i.Cmp(int64Amount{value: y})
}

// Neg sets quantity to be the negative value of itself.
//
// This function is unsafe to call concurrently with method calls from other
// goroutines (even to read-only methods).
func (q *Quantity) Neg() {
	q.s = cachedString{}
	if q.d.Dec == nil {
		// -mostNegative overflows int64 and switches to inf.Dec, unless its scale
		// can't be represented there, in which case it keeps the wrapped result.
		if q.i.value != mostNegative || !q.i.scale.canInfScale() {
			q.i.value = -q.i.value
			return
		}
		q.ToDec()
	}
	q.d.Dec = new(inf.Dec).Neg(q.d.Dec)
}

// Equal checks equality of two Quantities. This is useful for testing with
// cmp.Equal.
func (q Quantity) Equal(v Quantity) bool {
	return q.Cmp(v) == 0
}

// int64QuantityExpectedBytes is the expected width in bytes of the canonical string representation
// of most Quantity values.
const int64QuantityExpectedBytes = 18

// String formats the Quantity as a string, returning the cached value if it was
// already calculated.
//
// String is an expensive operation which may get called multiple times during
// encoding, therefore [ParseQuantity] takes care to always cache the string.
// After constructing a quantity differently or when modifying an existing
// instance through math operations, [CacheString] can be called to
// cache the final result at a time when the caller owns the instance.
func (q *Quantity) String() string {
	if q == nil {
		return "<nil>"
	}
	if !q.s.validFor(q.Format) {
		result := make([]byte, 0, int64QuantityExpectedBytes)
		number, suffix := q.CanonicalizeBytes(result)
		return string(append(number, suffix...))
	}
	return q.s.str
}

// CacheString formats the Quantity as a string, same as String, but also
// caches the result on the receiver so that later calls to String don't have
// to recompute it.
//
// May only be called at times when the caller can safely mutate the instance.
//
// This function is unsafe to call concurrently with method calls from other
// goroutines (even to read-only methods).
func (q *Quantity) CacheString() string {
	if q == nil {
		return "<nil>"
	}
	s := q.s
	if !s.validFor(q.Format) {
		s = newCachedString(q.String(), q.Format)
	}
	// This intentionally *always* writes the value back:
	// it's unnecessary when it was already set, but writing anyway
	// ensures that data races related to calling CacheString
	// are more likely to be reported, regardless of the state of the instance.
	q.s = s
	return s.str
}

// MarshalJSON implements the json.Marshaller interface.
func (q Quantity) MarshalJSON() ([]byte, error) {
	if q.s.validFor(q.Format) {
		out := make([]byte, len(q.s.str)+2)
		out[0], out[len(out)-1] = '"', '"'
		copy(out[1:], q.s.str)
		return out, nil
	}
	result := make([]byte, int64QuantityExpectedBytes)
	result[0] = '"'
	number, suffix := q.CanonicalizeBytes(result[1:1])
	// if the same slice was returned to us that we passed in, avoid another allocation by copying number into
	// the source slice and returning that
	if len(number) > 0 && &number[0] == &result[1] && (len(number)+len(suffix)+2) <= int64QuantityExpectedBytes {
		number = append(number, suffix...)
		number = append(number, '"')
		return result[:1+len(number)], nil
	}
	// if CanonicalizeBytes needed more space than our slice provided, we may need to allocate again so use
	// append
	result = result[:1]
	result = append(result, number...)
	result = append(result, suffix...)
	result = append(result, '"')
	return result, nil
}

// MarshalJSONTo implements the [json/v2.MarshalerTo] interface.
func (q Quantity) MarshalJSONTo(enc *jsontext.Encoder) error {
	if q.s.validFor(q.Format) {
		return enc.WriteToken(jsontext.String(q.s.str))
	}
	result := make([]byte, int64QuantityExpectedBytes)
	result[0] = '"'
	number, suffix := q.CanonicalizeBytes(result[1:1])
	// if the same slice was returned to us that we passed in, avoid another allocation by copying number into
	// the source slice and writing that
	if len(number) > 0 && &number[0] == &result[1] && (len(number)+len(suffix)+2) <= int64QuantityExpectedBytes {
		number = append(number, suffix...)
		number = append(number, '"')
		return enc.WriteValue(result[:1+len(number)])
	}
	// if CanonicalizeBytes needed more space than our slice provided, we may need to allocate again so use
	// append
	result = result[:1]
	result = append(result, number...)
	result = append(result, suffix...)
	result = append(result, '"')
	return enc.WriteValue(result)
}

func (q Quantity) MarshalCBOR() ([]byte, error) {
	// The call to String() should never return the string "<nil>" because the receiver's
	// address will never be nil.
	return cbor.Marshal(q.String())
}

// ToUnstructured implements the value.UnstructuredConverter interface.
func (q Quantity) ToUnstructured() interface{} {
	return q.String()
}

// UnmarshalJSON implements the json.Unmarshaller interface.
// TODO: Remove support for leading/trailing whitespace
//
// This function is unsafe to call concurrently with method calls from other
// goroutines (even to read-only methods).
func (q *Quantity) UnmarshalJSON(value []byte) error {
	l := len(value)
	if l == 4 && bytes.Equal(value, []byte("null")) {
		q.Set(0)
		return nil
	}
	if l >= 2 && value[0] == '"' && value[l-1] == '"' {
		value = value[1 : l-1]
	}

	parsed, err := ParseQuantity(strings.TrimSpace(string(value)))
	if err != nil {
		return err
	}

	// This copy is safe because parsed will not be referred to again.
	*q = parsed
	return nil
}

// UnmarshalJSONFrom implements the [json/v2.UnmarshalerFrom] interface.
// It accepts the same input as UnmarshalJSON, including unquoted numbers.
//
// This function is unsafe to call concurrently with method calls from other
// goroutines (even to read-only methods).
func (q *Quantity) UnmarshalJSONFrom(dec *jsontext.Decoder) error {
	value, err := dec.ReadValue()
	if err != nil {
		return err
	}
	return q.UnmarshalJSON(value)
}

// UnmarshalCBOR implements the cbor.Unmarshaler interface.
//
// This function is unsafe to call concurrently with method calls from other
// goroutines (even to read-only methods).
func (q *Quantity) UnmarshalCBOR(value []byte) error {
	var s *string
	if err := cbor.Unmarshal(value, &s); err != nil {
		return err
	}

	if s == nil {
		q.Set(0)
		return nil
	}

	parsed, err := ParseQuantity(strings.TrimSpace(*s))
	if err != nil {
		return err
	}

	*q = parsed
	return nil
}

// NewDecimalQuantity returns a new Quantity representing the given
// value in the given format.
//
// Deprecated: NewDecimalQuantity is deprecated since it exposes the internal inf.Dec
// representation. Use NewQuantity, NewMilliQuantity, NewScaledQuantity, or ParseQuantity
// instead.
func NewDecimalQuantity(b inf.Dec, format Format) *Quantity {
	return &Quantity{
		// b is a shallow copy and shares the big.Int.abs slice from the original, so we make a defensive copy.
		d:      infDecAmount{new(inf.Dec).Set(&b)},
		Format: format,
	}
}

// NewQuantity returns a new Quantity representing the given
// value in the given format.
func NewQuantity(value int64, format Format) *Quantity {
	return &Quantity{
		i:      int64Amount{value: value},
		Format: format,
	}
}

// NewMilliQuantity returns a new Quantity representing the given
// value * 1/1000 in the given format. Note that BinarySI formatting
// will round fractional values, and will be changed to DecimalSI for
// values x where (-1 < x < 1) && (x != 0).
func NewMilliQuantity(value int64, format Format) *Quantity {
	return &Quantity{
		i:      int64Amount{value: value, scale: -3},
		Format: format,
	}
}

// NewScaledQuantity returns a new Quantity representing the given
// value * 10^scale in DecimalSI format.
func NewScaledQuantity(value int64, scale Scale) *Quantity {
	return &Quantity{
		i:      int64Amount{value: value, scale: scale},
		Format: DecimalSI,
	}
}

// Value returns the value of q rounded to an integer, away from zero. It
// saturates to math.MinInt64 or math.MaxInt64 when the value does not fit;
// call AsScaledInt64 to detect that.
func (q *Quantity) Value() int64 {
	value, _ := q.AsScaledInt64(0)
	return value
}

// MilliValue returns the value of q*1000 rounded to an integer, away from zero.
// It saturates like Value; call AsMilliInt64 to detect overflow.
func (q *Quantity) MilliValue() int64 {
	value, _ := q.AsMilliInt64()
	return value
}

// ScaledValue returns the value of q/10^scale rounded to an integer, away from
// zero. It saturates like Value; call AsScaledInt64 to detect overflow.
func (q *Quantity) ScaledValue(scale Scale) int64 {
	value, _ := q.AsScaledInt64(scale)
	return value
}

// AsScaledInt64 returns the value of q/10^scale as an int64, rounded away from
// zero. ok is false when the value overflows int64, and then value saturates to
// math.MinInt64 or math.MaxInt64. The int64 and inf.Dec backends agree for
// values both can represent; a source scale near the int32 minimum is not
// representable in inf.Dec, so calling q.ToDec() first can differ there.
func (q *Quantity) AsScaledInt64(scale Scale) (value int64, ok bool) {
	if q.d.Dec == nil {
		return q.i.AsScaledInt64(scale)
	}
	return scaledValue(q.d.Dec.UnscaledBig(), q.d.widenedScale(), widenScale(scale))
}

// AsMilliInt64 returns the value of q*1000 as an int64, rounded away from zero.
// ok is false when the value overflows int64, and then value saturates as
// AsScaledInt64 describes.
func (q *Quantity) AsMilliInt64() (value int64, ok bool) {
	return q.AsScaledInt64(Milli)
}

// Set sets q's value to be value.
//
// This function is unsafe to call concurrently with method calls from other
// goroutines (even to read-only methods).
func (q *Quantity) Set(value int64) {
	q.SetScaled(value, 0)
}

// SetMilli sets q's value to be value * 1/1000.
//
// This function is unsafe to call concurrently with method calls from other
// goroutines (even to read-only methods).
func (q *Quantity) SetMilli(value int64) {
	q.SetScaled(value, Milli)
}

// SetScaled sets q's value to be value * 10^scale
//
// This function is unsafe to call concurrently with method calls from other
// goroutines (even to read-only methods).
func (q *Quantity) SetScaled(value int64, scale Scale) {
	q.s = cachedString{}
	q.d.Dec = nil
	q.i = int64Amount{value: value, scale: scale}
}

// QuantityValue makes it possible to use a Quantity as value for a command
// line parameter.
//
// +protobuf=true
// +protobuf.embed=string
// +protobuf.options.marshal=false
// +protobuf.options.(gogoproto.goproto_stringer)=false
// +k8s:deepcopy-gen=true
// +k8s:openapi-model-package=io.k8s.apimachinery.pkg.api.resource
type QuantityValue struct {
	Quantity
}

// Set implements pflag.Value.Set and Go flag.Value.Set.
func (q *QuantityValue) Set(s string) error {
	quantity, err := ParseQuantity(s)
	if err != nil {
		return err
	}
	q.Quantity = quantity
	return nil
}

// Type implements pflag.Value.Type.
func (q QuantityValue) Type() string {
	return "quantity"
}

// QuantityPtrEqual compares two Quantity pointers and returns true if they are both nil or point to equal quantities.
func QuantityPtrEqual(a, b *Quantity) bool {
	if a == nil && b == nil {
		return true
	}
	if a == nil || b == nil {
		return false
	}
	return a.Equal(*b)
}
