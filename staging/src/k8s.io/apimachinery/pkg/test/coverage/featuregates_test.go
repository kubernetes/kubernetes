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

package coverage

import (
	"strings"
	"testing"

	"k8s.io/apimachinery/pkg/runtime/schema"
)

func TestFeatureGateCoverage(t *testing.T) {
	resetDropCoverageForTest()
	t.Cleanup(resetDropCoverageForTest)

	gvk := schema.GroupVersionKind{Group: "example.k8s.io", Version: "v1", Kind: "Widget"}
	otherGVK := schema.GroupVersionKind{Version: "v1", Kind: "Gadget"}
	RegisterDeclaredFeatureGates(gvk, []string{"GateB", "GateA"})
	RegisterDeclaredFeatureGates(otherGVK, []string{"GateA"})

	err := AssertFeatureGateCoverage()
	if err == nil {
		t.Fatal("expected registered but unobserved gates to fail coverage")
	}
	want := strings.TrimSpace(`
3 uncovered feature gates:
v1, Kind=Gadget:
  GateA missing: enabled, disabled, in-use
example.k8s.io/v1, Kind=Widget:
  GateA missing: enabled, disabled, in-use
  GateB missing: enabled, disabled, in-use
`)
	if got := strings.TrimSpace(err.Error()); got != want {
		t.Fatalf("unexpected message:\n got: %s\nwant: %s", got, want)
	}

	RecordObservedFeatureGate(gvk, "GateA", FeatureGateEnabled)
	RecordObservedFeatureGate(gvk, "GateA", FeatureGateDisabled)
	err = AssertFeatureGateCoverage()
	if err == nil {
		t.Fatal("expected GateA to still be uncovered without in-use")
	}
	if !strings.Contains(err.Error(), "example.k8s.io/v1, Kind=Widget:\n  GateA missing: in-use\n") {
		t.Fatalf("expected only in-use missing for GateA, got: %v", err)
	}

	RecordObservedFeatureGate(gvk, "GateA", FeatureGateInUse)
	RecordObservedFeatureGate(gvk, "GateB", FeatureGateEnabled)
	RecordObservedFeatureGate(gvk, "GateB", FeatureGateDisabled)
	RecordObservedFeatureGate(gvk, "GateB", FeatureGateInUse)
	err = AssertFeatureGateCoverage()
	if err == nil || strings.Contains(err.Error(), "Widget") {
		t.Fatalf("expected only Gadget to remain uncovered, got: %v", err)
	}
	if err := AssertDeclarativeCoverage(); err == nil || !strings.Contains(err.Error(), "uncovered feature gates") {
		t.Fatalf("expected AssertDeclarativeCoverage to report the gate gap, got: %v", err)
	}

	for _, state := range []FeatureGateState{FeatureGateEnabled, FeatureGateDisabled, FeatureGateInUse} {
		RecordObservedFeatureGate(otherGVK, "GateA", state)
	}
	if err := AssertFeatureGateCoverage(); err != nil {
		t.Fatalf("expected all gates covered, got: %v", err)
	}
	if err := AssertDeclarativeCoverage(); err != nil {
		t.Fatalf("expected AssertDeclarativeCoverage to pass, got: %v", err)
	}
}

func TestFeatureGateObservationWithoutDeclarationIsIgnored(t *testing.T) {
	resetDropCoverageForTest()
	t.Cleanup(resetDropCoverageForTest)

	gvk := schema.GroupVersionKind{Group: "example.k8s.io", Version: "v1", Kind: "Widget"}
	RecordObservedFeatureGate(gvk, "UndeclaredGate", FeatureGateEnabled)
	if err := AssertFeatureGateCoverage(); err != nil {
		t.Fatalf("observing an undeclared gate must not fail coverage, got: %v", err)
	}
}
