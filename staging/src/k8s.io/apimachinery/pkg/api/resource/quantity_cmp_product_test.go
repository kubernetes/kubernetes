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

package resource

import (
	"fmt"
	"math"
	"math/big"
	"math/rand"
	"testing"

	inf "gopkg.in/inf.v0"
)

// digits formats the stored digits and exponent of q. A copy of q would share its inf.Dec.
func digits(q Quantity) string {
	c, s := q.unscaled()
	return fmt.Sprintf("%de%d", c, s)
}

// checkCmpProduct checks q against a*b and b*a, and that none of them changes.
func checkCmpProduct(t *testing.T, desc string, q, a, b Quantity, want int) {
	t.Helper()
	qWas, aWas, bWas := digits(q), digits(a), digits(b)
	if got := q.CmpProduct(a, b); got != want {
		t.Errorf("%s: (%s).CmpProduct(%s, %s) = %d, want %d", desc, q.String(), a.String(), b.String(), got, want)
	}
	if got := q.CmpProduct(b, a); got != want {
		t.Errorf("%s: (%s).CmpProduct(%s, %s) = %d, want %d", desc, q.String(), b.String(), a.String(), got, want)
	}
	if digits(q) != qWas || digits(a) != aWas || digits(b) != bWas {
		t.Errorf("%s: CmpProduct modified its operands", desc)
	}
}

func TestQuantityCmpProduct(t *testing.T) {
	testCases := []struct {
		q, a, b string
		want    int
	}{
		{"0", "0", "0", 0},
		{"0", "0", "5", 0},
		{"0", "-5", "0", 0},
		{"0", "2", "3", -1},
		{"0", "-2", "3", 1},
		{"1n", "0", "1e2147483647", 1},
		{"-1n", "1e2147483647", "0", -1},

		{"6", "2", "3", 0},
		{"-6", "-2", "3", 0},
		{"6", "-2", "-3", 0},
		{"7", "-2", "-3", 1},
		{"5", "-2", "-3", -1},
		{"-7", "2", "-3", -1},
		{"-5", "-2", "3", 1},
		{"1", "-2", "3", 1},
		{"-1", "2", "3", -1},

		{"1", "1000m", "1", 0},
		{"1000m", "1", "1", 0},
		{"1Ki", "1024", "1", 0},
		{"2Ki", "1Ki", "2", 0},
		{"1Gi", "1Mi", "1Ki", 0},
		{"1.5", "500m", "3", 0},
		{"1k", "1e2", "10", 0},
		{"1", "1n", "1G", 0},
		{"1", "1n", "999999999", 1},
		{"999999999999999999n", "1G", "1", -1},

		// float64 cannot tell these apart.
		{"18014398509481983", "9007199254740992", "2", -1},
		{"18014398509481984", "9007199254740992", "2", 0},
		{"18014398509481985", "9007199254740992", "2", 1},

		{"9223372036854775808", "4294967296", "2147483648", 0},
		{"18446744073709551616", "4294967296", "4294967296", 0},
		{"18446744073709551617", "4294967296", "4294967296", 1},
		{"-18446744073709551616", "-4294967296", "4294967296", 0},

		{"1e2147483647", "1e2147483647", "1", 0},
		{"1e2147483647", "1e2147483647", "1e2147483647", -1},
		{"1e2147483647", "1e1073741824", "1e1073741823", 0},
		{"10e2147483646", "1e1073741823", "1e1073741824", 0},
		{"1e2147483647", "1e1073741824", "1e1073741824", -1},
		{"1e2147483647", "1n", "1n", 1},
		{"1n", "1e2147483647", "1e2147483647", -1},
		{"-1e2147483647", "1e2147483647", "1e2147483647", -1},
		{"1e2147483647", "-1e2147483647", "1e2147483647", 1},
		{"1000e2147483647", "1e2147483647", "1k", 0},
		{"10000e2147483647", "1e2147483647", "1k", 1},
	}
	parse := func(s string, asDec bool) Quantity {
		q := MustParse(s)
		if asDec {
			q.ToDec()
		}
		return q
	}
	for _, tc := range testCases {
		// Every mix of int64Amount and inf.Dec operands.
		for mix := range 8 {
			q, a, b := parse(tc.q, mix&1 != 0), parse(tc.a, mix&2 != 0), parse(tc.b, mix&4 != 0)
			checkCmpProduct(t, fmt.Sprintf("mix %03b", mix), q, a, b, tc.want)
		}
	}
}

// Values that parsing cannot produce: scale math.MinInt32, an inf.Dec exponent
// of 2^31 and coefficients past 29 digits.
func TestQuantityCmpProductUnparsable(t *testing.T) {
	maxSquare := new(big.Int).Mul(big.NewInt(math.MaxInt64), big.NewInt(math.MaxInt64))
	minSquare := new(big.Int).Lsh(bigOne, 126)
	twoTo63 := new(big.Int).Lsh(bigOne, 63)
	tenTo2To31 := Quantity{d: infDecAmount{inf.NewDec(1, math.MinInt32)}, Format: DecimalSI}
	testCases := []struct {
		desc    string
		q, a, b Quantity
		want    int
	}{
		{"square of MaxInt64",
			bigDecQuantity(maxSquare, 0, DecimalSI), intQuantity(math.MaxInt64, 0, DecimalSI), intQuantity(math.MaxInt64, 0, DecimalSI), 0},
		{"one above the square of MaxInt64",
			bigDecQuantity(new(big.Int).Add(maxSquare, bigOne), 0, DecimalSI), intQuantity(math.MaxInt64, 0, DecimalSI), intQuantity(math.MaxInt64, 0, DecimalSI), 1},
		{"square of MinInt64",
			bigDecQuantity(minSquare, 0, DecimalSI), intQuantity(math.MinInt64, 0, DecimalSI), intQuantity(math.MinInt64, 0, DecimalSI), 0},
		{"one below the square of MinInt64",
			bigDecQuantity(new(big.Int).Sub(minSquare, bigOne), 0, DecimalSI), intQuantity(math.MinInt64, 0, DecimalSI), intQuantity(math.MinInt64, 0, DecimalSI), -1},
		{"scale math.MinInt32",
			intQuantity(10, math.MinInt32, DecimalSI), intQuantity(1, math.MinInt32+1, DecimalSI), intQuantity(1, 0, DecimalSI), 0},
		{"scale math.MinInt32 against a product with an inf.Dec factor",
			intQuantity(10, math.MinInt32, DecimalSI), bigDecQuantity(bigOne, 0, DecimalSI), intQuantity(1, math.MinInt32+1, DecimalSI), 0},
		{"factor at scale math.MinInt32 next to an inf.Dec factor",
			intQuantity(1, math.MinInt32+1, DecimalSI), bigDecQuantity(bigTen, 0, DecimalSI), intQuantity(1, math.MinInt32, DecimalSI), 0},
		{"scale math.MinInt32 on both sides with an inf.Dec factor",
			intQuantity(math.MinInt64, math.MinInt32, DecimalSI), bigDecQuantity(twoTo63, 0, DecimalSI), intQuantity(-1, math.MinInt32, DecimalSI), 0},
		{"scale math.MinInt32 just above a product with an inf.Dec factor",
			intQuantity(math.MinInt64, math.MinInt32, DecimalSI), bigDecQuantity(new(big.Int).Add(twoTo63, bigOne), 0, DecimalSI), intQuantity(-1, math.MinInt32, DecimalSI), 1},
		{"product scale below math.MinInt32",
			intQuantity(1, math.MinInt32, DecimalSI), intQuantity(1, math.MinInt32, DecimalSI), intQuantity(1, math.MinInt32, DecimalSI), 1},
		{"factor scales a whole int32 range apart",
			intQuantity(100, -3, DecimalSI), intQuantity(1, math.MaxInt32, DecimalSI), intQuantity(1, math.MinInt32, DecimalSI), 0},
		{"inf.Dec exponent of 2^31",
			tenTo2To31, intQuantity(1, math.MaxInt32, DecimalSI), intQuantity(10, 0, DecimalSI), 0},
		{"inf.Dec exponent of 2^31 against a smaller product",
			tenTo2To31, intQuantity(9, math.MaxInt32, DecimalSI), bigDecQuantity(bigOne, 0, DecimalSI), 1},
	}
	for _, tc := range testCases {
		checkCmpProduct(t, tc.desc, tc.q, tc.a, tc.b, tc.want)
	}
}

// CmpProduct agrees with math/big.Rat, also once the scales are shifted by
// amounts that cancel out and move them towards the ends of the int32 range.
func TestQuantityCmpProductMatchesBigRat(t *testing.T) {
	r := rand.New(rand.NewSource(142322))
	coefficient := func() *big.Int {
		switch r.Intn(5) {
		case 0:
			return big.NewInt(r.Int63n(2001) - 1000)
		case 1:
			edges := []int64{0, 1, -1, math.MaxInt64, math.MinInt64, math.MaxInt64 / 10, 1e18, -1e18}
			return big.NewInt(edges[r.Intn(len(edges))])
		case 2:
			return big.NewInt(r.Int63() - r.Int63())
		default:
			c := new(big.Int).Rand(r, new(big.Int).Lsh(bigOne, uint(1+r.Intn(200))))
			if r.Intn(2) == 0 {
				c.Neg(c)
			}
			return c
		}
	}
	quantity := func(c *big.Int, scale int64) Quantity {
		if c.IsInt64() && r.Intn(3) != 0 {
			return intQuantity(c.Int64(), Scale(scale), DecimalSI)
		}
		return bigDecQuantity(c, int(scale), DecimalSI)
	}
	rat := func(c *big.Int, scale int64) *big.Rat {
		p := new(big.Int).Exp(bigTen, big.NewInt(max(scale, -scale)), nil)
		if scale < 0 {
			return new(big.Rat).SetFrac(c, p)
		}
		return new(big.Rat).SetInt(new(big.Int).Mul(c, p))
	}
	// shift returns an s that keeps every x+s within [-math.MaxInt32, math.MaxInt32],
	// often at one end. The range is symmetric, so x = -bs also bounds bs-s.
	shift := func(xs ...int64) int64 {
		lo, hi := int64(math.MinInt64), int64(math.MaxInt64)
		for _, x := range xs {
			lo, hi = max(lo, -math.MaxInt32-x), min(hi, math.MaxInt32-x)
		}
		switch r.Intn(3) {
		case 0:
			return lo
		case 1:
			return hi
		default:
			return lo + r.Int63n(hi-lo+1)
		}
	}

	for i := range 20000 {
		ac, as := coefficient(), int64(r.Intn(61)-30)
		bc, bs := coefficient(), int64(r.Intn(61)-30)
		// q is often a*b in another form, or one unit off it.
		k := int64(r.Intn(21))
		qc := new(big.Int).Mul(ac, bc)
		qc.Mul(qc, new(big.Int).Exp(bigTen, big.NewInt(k), nil))
		qs := as + bs - k
		switch r.Intn(4) {
		case 0:
			qc.Add(qc, bigOne)
		case 1:
			qc.Sub(qc, bigOne)
		case 2:
			qc, qs = coefficient(), int64(r.Intn(61)-30)
		}
		want := rat(qc, qs).Cmp(new(big.Rat).Mul(rat(ac, as), rat(bc, bs)))

		desc := fmt.Sprintf("case %d", i)
		checkCmpProduct(t, desc, quantity(qc, qs), quantity(ac, as), quantity(bc, bs), want)
		s := shift(as, -bs)
		checkCmpProduct(t, desc+", factors shifted", quantity(qc, qs), quantity(ac, as+s), quantity(bc, bs-s), want)
		s = shift(qs, as)
		checkCmpProduct(t, desc+", q and a shifted", quantity(qc, qs+s), quantity(ac, as+s), quantity(bc, bs), want)
		if t.Failed() {
			t.FailNow()
		}
	}
}
