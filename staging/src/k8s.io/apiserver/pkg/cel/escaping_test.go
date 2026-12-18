/*
Copyright 2021 The Kubernetes Authors.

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

package cel

import (
	"fmt"
	"regexp"
	"strings"
	"testing"

	"sigs.k8s.io/randfill"
)

// TestEscaping tests that property names are escaped as expected.
func TestEscaping(t *testing.T) {
	cases := []struct {
		unescaped   string
		escaped     string
		unescapable bool
	}{
		// '.', '-', '/' and '__' are escaped since
		// CEL only allows identifiers of the form: [a-zA-Z_][a-zA-Z0-9_]*
		{unescaped: "a.a", escaped: "a__dot__a"},
		{unescaped: "a-a", escaped: "a__dash__a"},
		{unescaped: "a__a", escaped: "a__underscores__a"},
		{unescaped: "a.-/__a", escaped: "a__dot____dash____slash____underscores__a"},
		{unescaped: "a._a", escaped: "a__dot___a"},
		{unescaped: "a__.__a", escaped: "a__underscores____dot____underscores__a"},
		{unescaped: "a___a", escaped: "a__underscores___a"},
		{unescaped: "a____a", escaped: "a__underscores____underscores__a"},
		{unescaped: "a__dot__a", escaped: "a__underscores__dot__underscores__a"},
		{unescaped: "a__underscores__a", escaped: "a__underscores__underscores__underscores__a"},
		// CEL lexer RESERVED keywords must be escaped
		{unescaped: "true", escaped: "__true__"},
		{unescaped: "false", escaped: "__false__"},
		{unescaped: "null", escaped: "__null__"},
		{unescaped: "in", escaped: "__in__"},
		{unescaped: "as", escaped: "__as__"},
		{unescaped: "break", escaped: "__break__"},
		{unescaped: "const", escaped: "__const__"},
		{unescaped: "continue", escaped: "__continue__"},
		{unescaped: "else", escaped: "__else__"},
		{unescaped: "for", escaped: "__for__"},
		{unescaped: "function", escaped: "__function__"},
		{unescaped: "if", escaped: "__if__"},
		{unescaped: "import", escaped: "__import__"},
		{unescaped: "let", escaped: "__let__"},
		{unescaped: "loop", escaped: "__loop__"},
		{unescaped: "package", escaped: "__package__"},
		{unescaped: "namespace", escaped: "__namespace__"},
		{unescaped: "return", escaped: "__return__"},
		{unescaped: "var", escaped: "__var__"},
		{unescaped: "void", escaped: "__void__"},
		{unescaped: "while", escaped: "__while__"},
		// Not all property names are escapable
		{unescaped: "@", unescapable: true},
		{unescaped: "1up", unescapable: true},
		{unescaped: "👑", unescapable: true},
		// CEL macro and function names do not need to be escaped because the parser keeps identifiers in a
		// different namespace than function and  macro names.
		{unescaped: "has", escaped: "has"},
		{unescaped: "all", escaped: "all"},
		{unescaped: "exists", escaped: "exists"},
		{unescaped: "exists_one", escaped: "exists_one"},
		{unescaped: "filter", escaped: "filter"},
		{unescaped: "size", escaped: "size"},
		{unescaped: "contains", escaped: "contains"},
		{unescaped: "startsWith", escaped: "startsWith"},
		{unescaped: "endsWith", escaped: "endsWith"},
		{unescaped: "matches", escaped: "matches"},
		{unescaped: "duration", escaped: "duration"},
		{unescaped: "timestamp", escaped: "timestamp"},
		{unescaped: "getDate", escaped: "getDate"},
		{unescaped: "getDayOfMonth", escaped: "getDayOfMonth"},
		{unescaped: "getDayOfWeek", escaped: "getDayOfWeek"},
		{unescaped: "getFullYear", escaped: "getFullYear"},
		{unescaped: "getHours", escaped: "getHours"},
		{unescaped: "getMilliseconds", escaped: "getMilliseconds"},
		{unescaped: "getMinutes", escaped: "getMinutes"},
		{unescaped: "getMonth", escaped: "getMonth"},
		{unescaped: "getSeconds", escaped: "getSeconds"},
		// we don't escape a single _
		{unescaped: "_if", escaped: "_if"},
		{unescaped: "_has", escaped: "_has"},
		{unescaped: "_int", escaped: "_int"},
		{unescaped: "_anything", escaped: "_anything"},
	}

	for _, tc := range cases {
		t.Run(tc.unescaped, func(t *testing.T) {
			e, escapable := Escape(tc.unescaped)
			if tc.unescapable {
				if escapable {
					t.Errorf("Expected escapable=false, but got %t", escapable)
				}
				return
			}
			if !escapable {
				t.Fatalf("Expected escapable=true, but got %t", escapable)
			}
			if tc.escaped != e {
				t.Errorf("Expected %s to escape to %s, but got %s", tc.unescaped, tc.escaped, e)
			}

			if !validCelIdent.MatchString(e) {
				t.Errorf("Expected %s to escape to a valid CEL identifier, but got %s", tc.unescaped, e)
			}

			u, ok := Unescape(tc.escaped)
			if !ok {
				t.Fatalf("Expected %s to be escapable, but it was not", tc.escaped)
			}
			if tc.unescaped != u {
				t.Errorf("Expected %s to unescape to %s, but got %s", tc.escaped, tc.unescaped, u)
			}
		})
	}
}

func TestUnescapeMalformed(t *testing.T) {
	for _, s := range []string{"__int__extra", "__illegal__"} {
		t.Run(s, func(t *testing.T) {
			e, ok := Unescape(s)
			if ok {
				t.Fatalf("Expected %s to be unescapable, but it escaped to: %s", s, e)
			}
		})
	}
}

func TestEscapingFuzz(t *testing.T) {
	fuzzer := randfill.New()
	for i := 0; i < 1000; i++ {
		var unescaped string
		fuzzer.Fill(&unescaped)
		t.Run(fmt.Sprintf("%d - '%s'", i, unescaped), func(t *testing.T) {
			if len(unescaped) == 0 {
				return
			}
			escaped, ok := Escape(unescaped)
			if !ok {
				return
			}

			if !validCelIdent.MatchString(escaped) {
				t.Errorf("Expected %s to escape to a valid CEL identifier, but got %s", unescaped, escaped)
			}
			u, ok := Unescape(escaped)
			if !ok {
				t.Fatalf("Expected %s to be unescapable, but it was not", escaped)
			}
			if unescaped != u {
				t.Errorf("Expected %s to unescape to %s, but got %s", escaped, unescaped, u)
			}
		})
	}
}

var validCelIdent = regexp.MustCompile(`^[a-zA-Z_][a-zA-Z0-9_]*$`)

func TestCanSkipRegex(t *testing.T) {
	cases := []struct {
		unescaped        string
		canSkip          bool
		invalidCharFound bool
	}{
		{unescaped: "a.a", canSkip: false},
		{unescaped: "a-a", canSkip: false},
		{unescaped: "a__a", canSkip: false},
		{unescaped: "a.-/__a", canSkip: false},
		{unescaped: "a_a", canSkip: true},
		{unescaped: "a_a_a", canSkip: true},
		{unescaped: "@", invalidCharFound: true},
		{unescaped: "👑", invalidCharFound: true},
		// if escape keyword is detected before invalid character, invalidCharFound
		{unescaped: "/👑", canSkip: false},
	}

	for _, tc := range cases {
		t.Run(tc.unescaped, func(t *testing.T) {
			escapeCheck := skipRegexCheck(tc.unescaped)
			if escapeCheck.invalidCharFound {
				if escapeCheck.invalidCharFound != tc.invalidCharFound {
					t.Errorf("Expected input validation to be %v, but got %t", tc.invalidCharFound, escapeCheck.invalidCharFound)
				}
			} else {
				if escapeCheck.canSkipRegex != tc.canSkip {
					t.Errorf("Expected %v, but got %t", tc.canSkip, escapeCheck.canSkipRegex)
				}
			}
		})
	}
}

func TestCELReservedSymbolsNoDoubleUnderscore(t *testing.T) {
	for symbol := range celReservedSymbols {
		if strings.Contains(symbol, "__") {
			t.Errorf("CEL reserved symbol '%s' contains '__', which is not allowed as it would interfere with escaping", symbol)
		}
	}
}

func TestUnescapeEdgeCases(t *testing.T) {
	cases := []struct {
		name    string
		escaped string
		want    string
		wantOK  bool
	}{
		// Fast path: no "__" substring.
		{name: "empty", escaped: "", want: "", wantOK: true},
		{name: "single char", escaped: "a", want: "a", wantOK: true},
		{name: "plain identifier", escaped: "containers", want: "containers", wantOK: true},
		{name: "single underscore", escaped: "_", want: "_", wantOK: true},
		{name: "leading single underscore", escaped: "_if", want: "_if", wantOK: true},
		{name: "multiple single underscores", escaped: "a_b_c_d", want: "a_b_c_d", wantOK: true},
		{name: "surrounding single underscores", escaped: "_name_", want: "_name_", wantOK: true},
		// Slow path: contains "__" but no valid or invalid escape sequence matches unexpandMatcher.
		{name: "only double underscore", escaped: "__", want: "__", wantOK: true},
		{name: "triple underscore", escaped: "___", want: "___", wantOK: true},
		{name: "quadruple underscore", escaped: "____", want: "____", wantOK: true},
		{name: "single double underscore in middle", escaped: "a__b", want: "a__b", wantOK: true},
		// Slow path: valid escape sequences.
		{name: "escaped dot", escaped: "a__dot__b", want: "a.b", wantOK: true},
		{name: "escaped dash", escaped: "a__dash__b", want: "a-b", wantOK: true},
		{name: "escaped slash", escaped: "a__slash__b", want: "a/b", wantOK: true},
		{name: "escaped underscores", escaped: "a__underscores__b", want: "a__b", wantOK: true},
		{name: "escaped reserved keyword", escaped: "__namespace__", want: "namespace", wantOK: true},
		{name: "chained escapes", escaped: "app__dot__k8s__dot__io__slash__part__dash__of", want: "app.k8s.io/part-of", wantOK: true},
		// Slow path: malformed escape sequences.
		{name: "reserved with suffix", escaped: "__namespace__extra", wantOK: false},
		{name: "reserved with prefix", escaped: "prefix__namespace__", wantOK: false},
		{name: "unknown escape token", escaped: "a__bogus__b", wantOK: false},
		{name: "non-reserved keyword escape", escaped: "__int__extra", wantOK: false},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, ok := Unescape(tc.escaped)
			if ok != tc.wantOK {
				t.Fatalf("Unescape(%q) ok = %v, want %v (got %q)", tc.escaped, ok, tc.wantOK, got)
			}
			if tc.wantOK && got != tc.want {
				t.Errorf("Unescape(%q) = %q, want %q", tc.escaped, got, tc.want)
			}
		})
	}
}

func TestUnescapeFastPathAllocs(t *testing.T) {
	inputs := []string{"", "name", "metadata", "containers", "pod_spec_name", "_single"}
	for _, in := range inputs {
		allocs := testing.AllocsPerRun(100, func() {
			got, ok := Unescape(in)
			if !ok || got != in {
				t.Fatalf("Unescape(%q) = (%q, %v), want (%q, true)", in, got, ok, in)
			}
		})
		if allocs != 0 {
			t.Errorf("Unescape(%q) allocated %.1f times/op, want 0", in, allocs)
		}
	}
}

func BenchmarkUnescape(b *testing.B) {
	cases := []struct {
		name  string
		input string
	}{
		{name: "plain", input: "containers"},
		{name: "single_underscore", input: "pod_spec_name"},
		{name: "escaped_delimiter", input: "app__dot__kubernetes__dot__io__slash__name"},
		{name: "escaped_reserved", input: "__namespace__"},
	}
	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				if _, ok := Unescape(tc.input); !ok {
					b.Fatalf("unexpected Unescape failure for %q", tc.input)
				}
			}
		})
	}
}
