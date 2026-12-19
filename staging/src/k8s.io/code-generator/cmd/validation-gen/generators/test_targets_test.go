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

package generators

import (
	"bytes"
	"strings"
	"testing"

	"k8s.io/gengo/v2/generator"
	"k8s.io/gengo/v2/namer"
	"k8s.io/gengo/v2/types"
)

func TestFilterReportsDropFields(t *testing.T) {
	reports := []*report{{
		Group:   "example.k8s.io",
		Version: "v1",
		Kind:    "Widget",
		Rules: fieldRules{
			"spec.foo": {{ErrorType: "FieldValueInvalid", Origin: "immutable"}},
		},
		DropRules: fieldDropRules{
			"spec.foo": {{
				Subresource: "/",
				FeatureGate: "MyGate",
			}},
			"status.bar": {{
				Subresource: "/status",
				FeatureGate: "OtherGate",
			}},
		},
		FeatureGates: []string{"MyGate", "OtherGate"},
	}}

	allowlist := []allowlistEntry{{
		APIVersion: "example.k8s.io/v1",
		Kind:       "Widget",
		Path:       "status.bar",
		ErrorType:  "DropField",
		Origin:     "OtherGate",
		Reason:     "intentionally excluded",
	}}

	got := filterReports(reports, allowlist)
	if len(got) != 1 {
		t.Fatalf("expected 1 report, got %d", len(got))
	}
	if _, ok := got[0].DropRules["status.bar"]; ok {
		t.Fatal("expected status.bar to be filtered out by DropField allowlist entry")
	}
	if len(got[0].DropRules["spec.foo"]) != 1 {
		t.Fatalf("expected spec.foo drop rule retained, got %v", got[0].DropRules["spec.foo"])
	}
	if len(got[0].Rules["spec.foo"]) != 1 {
		t.Fatalf("expected validation rule retained when ErrorType is DropField, got %v", got[0].Rules["spec.foo"])
	}
	if len(got[0].FeatureGates) != 2 {
		t.Fatalf("expected feature gates to pass through the allowlist untouched, got %v", got[0].FeatureGates)
	}
}

func TestFilterReportsKeepsGateOnlyKinds(t *testing.T) {
	reports := []*report{{
		Group:        "example.k8s.io",
		Version:      "v1",
		Kind:         "Widget",
		FeatureGates: []string{"MyGate"},
	}}
	allowlist := []allowlistEntry{{
		APIVersion: "*/*", Kind: "*", Path: "*", ErrorType: "*", Origin: "*", Reason: "drop everything",
	}}
	if got := filterReports(reports, allowlist); len(got) != 1 || len(got[0].FeatureGates) != 1 {
		t.Fatalf("expected the gate-only report to survive filtering, got %v", got)
	}
}

func TestEmitRegisterDeclaredDropFieldsAndGates(t *testing.T) {
	rep := &report{
		Group:   "example.k8s.io",
		Version: "v1",
		Kind:    "Widget",
		DropRules: fieldDropRules{
			"spec.foo": {{
				Subresource: "/",
				FeatureGate: "SharedGate",
			}},
		},
		FeatureGates: []string{"OtherGate", "SharedGate"},
	}

	gen := newCoverageTestGen("example/pkg", "zz_generated.validations_coverage_test.go", []*report{rep}, false, nil)
	ctx := &generator.Context{
		Namers:   namer.NameSystems{"raw": gen.(*coverageTestGen).Namers(nil)["raw"]},
		Universe: types.Universe{},
	}
	var buf bytes.Buffer
	if err := gen.Init(ctx, &buf); err != nil {
		t.Fatalf("Init failed: %v", err)
	}
	out := buf.String()
	for _, want := range []string{
		"RegisterDeclaredDropFields(",
		`{Subresource: "/", FeatureGate: "SharedGate"},`,
		"RegisterDeclaredFeatureGates(",
		`[]string{"OtherGate", "SharedGate"},`,
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("expected generated output to contain %q, got:\n%s", want, out)
		}
	}
	for _, unwanted := range []string{"Immutable", "AtomicListAncestor"} {
		if strings.Contains(out, unwanted) {
			t.Fatalf("generated output still mentions %q:\n%s", unwanted, out)
		}
	}
}
