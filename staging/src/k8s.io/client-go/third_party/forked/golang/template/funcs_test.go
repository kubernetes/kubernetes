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

package template

import (
	"math"
	"testing"
)

func TestCrossKindComparisons(t *testing.T) {
	big := int64(1<<53) + 1
	cases := []struct {
		name    string
		op      string
		a, b    interface{}
		want    bool
		wantErr bool
	}{
		{"float64 equals int", "==", float64(1), 1, true, false},
		{"int equals float64", "==", 1, float64(1), true, false},
		{"float32 equals int", "==", float32(1), 1, true, false},
		{"float64 equals uint", "==", float64(1), uint(1), true, false},
		{"uint equals int", "==", uint(1), 1, true, false},
		{"int equals uint", "==", 1, uint(1), true, false},
		{"negative int does not equal uint", "==", int(-1), uint(1), false, false},
		{"negative int does not equal max uint", "==", int(-1), uint64(math.MaxUint64), false, false},
		{"max int64 equals same uint64", "==", int64(math.MaxInt64), uint64(math.MaxInt64), true, false},
		{"max int64 does not equal next uint64", "==", int64(math.MaxInt64), uint64(math.MaxInt64) + 1, false, false},
		{"int64 past mantissa does not equal its float64", "==", big, float64(big), false, false},
		{"exact power of two equals float64", "==", int64(1 << 53), float64(int64(1 << 53)), true, false},
		{"float64 1.5 does not equal int 1", "==", float64(1.5), 1, false, false},
		{"NaN versus int", "==", math.NaN(), 1, false, true},
		{"int versus NaN", "==", 1, math.NaN(), false, true},
		{"+Inf does not equal int", "==", math.Inf(1), 1, false, false},
		{"-Inf does not equal int", "==", math.Inf(-1), 0, false, false},
		{"bool versus int", "==", true, 1, false, true},
		{"string versus int", "==", "1", 1, false, true},
		{"complex versus float", "==", complex64(1), float64(1), false, true},
		{"same kind int widths", "==", int32(1), int64(1), true, false},
		{"same kind float widths", "==", float32(1.5), float64(1.5), true, false},
		{"same kind NaN is not equal", "==", math.NaN(), math.NaN(), false, false},

		{"negative int is less than uint", "<", int(-1), uint(0), true, false},
		{"uint is not less than negative int", "<", uint(0), int(-1), false, false},
		{"uint is less than larger int", "<", uint(1), 2, true, false},
		{"uint is not less than smaller int", "<", uint(5), 3, false, false},
		{"zero int is not less than zero uint", "<", 0, uint(0), false, false},
		{"max int64 is less than next uint64", "<", int64(math.MaxInt64), uint64(math.MaxInt64) + 1, true, false},
		{"uint above max int64 is not less than max int64", "<", uint64(1 << 63), int64(math.MaxInt64), false, false},
		{"rounded float64 is less than the int64", "<", float64(big), big, true, false},
		{"int64 is not less than its rounded float64", "<", big, float64(big), false, false},
		{"int is less than larger float64", "<", 1, float64(1.5), true, false},
		{"float64 is not less than smaller int", "<", float64(1.5), 1, false, false},
		{"negative float is less than uint", "<", float64(-1), uint(0), true, false},
		{"-Inf is less than int", "<", math.Inf(-1), 0, true, false},
		{"+Inf is not less than int", "<", math.Inf(1), 0, false, false},
		{"int is less than +Inf", "<", 0, math.Inf(1), true, false},
		{"int is not less than -Inf", "<", 0, math.Inf(-1), false, false},
		{"NaN is not ordered with int", "<", math.NaN(), 1, false, true},
		{"bool is not ordered with int", "<", true, 1, false, true},

		{"float64 is greater than smaller int", ">", float64(2), 1, true, false},
		{"int is not greater than larger float64", ">", 1, float64(2), false, false},
		{"int64 past mantissa is greater than 2^53", ">", big, float64(int64(1 << 53)), true, false},
		{"+Inf is greater than int", ">", math.Inf(1), 1, true, false},
		{"int is not greater than +Inf", ">", 1, math.Inf(1), false, false},
		{"NaN greater than int errors", ">", math.NaN(), 1, false, true},

		{"float64 is greater or equal to same int", ">=", float64(1), 1, true, false},
		{"float64 is not greater or equal to larger int", ">=", float64(1), 2, false, false},
		{"float64 is less or equal to same int", "<=", float64(1), 1, true, false},
		{"float64 is not less or equal to smaller int", "<=", float64(2), 1, false, false},

		{"float64 is not different from same int", "!=", float64(1), 1, false, false},
		{"float64 is different from other int", "!=", float64(2), 1, true, false},
		{"NaN not-equal int errors", "!=", math.NaN(), 1, false, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := compareOp(tc.op, tc.a, tc.b)
			if tc.wantErr {
				if err == nil {
					t.Fatal("expected error")
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if got != tc.want {
				t.Fatalf("got %v want %v", got, tc.want)
			}
		})
	}
}

func TestEqualMatchesLaterNumericArgument(t *testing.T) {
	got, err := Equal(float64(1), 2, 3, 1)
	if err != nil || !got {
		t.Fatalf("got %v err %v", got, err)
	}
	got, err = Equal(float64(1), 2, 3)
	if err != nil || got {
		t.Fatalf("got %v err %v", got, err)
	}
}

func compareOp(op string, a, b interface{}) (bool, error) {
	switch op {
	case "==":
		return Equal(a, b)
	case "<":
		return Less(a, b)
	case ">":
		return Greater(a, b)
	case ">=":
		return GreaterEqual(a, b)
	case "<=":
		return LessEqual(a, b)
	case "!=":
		return NotEqual(a, b)
	default:
		panic("unknown op " + op)
	}
}
