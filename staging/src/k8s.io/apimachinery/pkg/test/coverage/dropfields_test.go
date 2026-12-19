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

	"k8s.io/apimachinery/pkg/api/operation"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/util/sets"
)

func resetDropCoverageForTest() {
	rulesMu.Lock()
	defer rulesMu.Unlock()
	declaredDropFields = sets.New[dropRuleKey]()
	observedDropFields = map[dropRuleKey]sets.Set[DropFieldOutcome]{}
	declaredFeatureGates = sets.New[featureGateKey]()
	observedFeatureGates = map[featureGateKey]sets.Set[FeatureGateState]{}
}

type sampleEmbedded struct {
	Promoted *string `json:"promoted,omitempty"`
}

type sampleItem struct {
	Name  string  `json:"name"`
	Extra *string `json:"extra,omitempty"`
}

type sampleSpec struct {
	sampleEmbedded
	Feature *string               `json:"feature,omitempty"`
	Items   []sampleItem          `json:"items,omitempty"`
	Named   map[string]sampleItem `json:"named,omitempty"`
}

type sampleStatus struct {
	Feature *string `json:"feature,omitempty"`
}

type sampleObj struct {
	Spec   sampleSpec
	Status sampleStatus
}

func fullSample() *sampleObj {
	return &sampleObj{
		Spec: sampleSpec{
			sampleEmbedded: sampleEmbedded{Promoted: new("p")},
			Feature:        new("f"),
			Items:          []sampleItem{{Name: "a", Extra: new("e")}},
			Named:          map[string]sampleItem{"k": {Name: "k", Extra: new("e")}},
		},
	}
}

func TestDropFieldCoverageLifecycle(t *testing.T) {
	resetDropCoverageForTest()
	t.Cleanup(resetDropCoverageForTest)

	gvk := schema.GroupVersionKind{Group: "example.k8s.io", Version: "v1", Kind: "Widget"}
	RegisterDeclaredDropFields(gvk, FieldDropRules{
		"Spec.feature":        {{Subresource: "/", FeatureGate: "MyGate"}},
		"Spec.items[*].extra": {{Subresource: "/", FeatureGate: "MyGate"}},
		"Spec.named[*].extra": {{Subresource: "/", FeatureGate: "MyGate"}},
		"Spec.promoted":       {{Subresource: "/", FeatureGate: "OtherGate"}},
		"Status.feature":      {{Subresource: "/status", FeatureGate: "MyGate"}},
	})
	RegisterDeclaredFeatureGates(gvk, []string{"MyGate", "OtherGate"})

	err := AssertDropFieldCoverage()
	if err == nil {
		t.Fatal("expected uncovered drop-field error before anything was observed")
	}
	for _, want := range []string{"dropped", "kept-when-enabled", "[/status] Status.feature"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("expected %q in error, got: %v", want, err)
		}
	}

	obj := fullSample()
	obs := BeginDropFieldObservation(gvk, "/", map[string]bool{"MyGate": false, "OtherGate": false}, operation.Create, obj)
	obj.Spec.Feature = nil
	obj.Spec.Items[0].Extra = nil
	obj.Spec.Named["k"] = sampleItem{Name: "k"}
	obj.Spec.Promoted = nil
	obs.Finish(obj)

	objEnabled := fullSample()
	obs = BeginDropFieldObservation(gvk, "/", map[string]bool{"MyGate": true, "OtherGate": true}, operation.Update, objEnabled)
	obs.Finish(objEnabled)

	if err := AssertDropFieldCoverage(); err == nil || !strings.Contains(err.Error(), "[/status] Status.feature") {
		t.Fatalf("expected only the status rule to be uncovered, got: %v", err)
	}

	statusDrop := &sampleObj{Status: sampleStatus{Feature: new("s")}}
	obs = BeginDropFieldObservation(gvk, "/status", map[string]bool{"MyGate": false}, operation.Update, statusDrop)
	statusDrop.Status.Feature = nil
	obs.Finish(statusDrop)

	statusKeep := &sampleObj{Status: sampleStatus{Feature: new("s")}}
	obs = BeginDropFieldObservation(gvk, "/status", map[string]bool{"MyGate": true}, operation.Update, statusKeep)
	obs.Finish(statusKeep)

	if err := AssertDropFieldCoverage(); err != nil {
		t.Fatalf("expected all drop-field rules covered, got: %v", err)
	}

	err = AssertFeatureGateCoverage()
	if err == nil {
		t.Fatal("expected feature gates to be missing the in-use state")
	}
	if strings.Contains(err.Error(), "enabled") || strings.Contains(err.Error(), "disabled") {
		t.Fatalf("drop and keep should have recorded enabled and disabled, got: %v", err)
	}
	RecordObservedFeatureGate(gvk, "MyGate", FeatureGateInUse)
	RecordObservedFeatureGate(gvk, "OtherGate", FeatureGateInUse)
	if err := AssertDeclarativeCoverage(); err != nil {
		t.Fatalf("expected AssertDeclarativeCoverage to pass, got: %v", err)
	}
}

func TestNoOpDropDoesNotSatisfyCoverage(t *testing.T) {
	resetDropCoverageForTest()
	t.Cleanup(resetDropCoverageForTest)

	gvk := schema.GroupVersionKind{Group: "example.k8s.io", Version: "v1", Kind: "Widget"}
	RegisterDeclaredDropFields(gvk, FieldDropRules{
		"Spec.feature": {{Subresource: "/", FeatureGate: "MyGate"}},
	})

	objNil := &sampleObj{}
	obs := BeginDropFieldObservation(gvk, "/", map[string]bool{"MyGate": false}, operation.Create, objNil)
	obs.Finish(objNil)

	objNotDropped := &sampleObj{Spec: sampleSpec{Feature: new("kept-by-bug")}}
	obs = BeginDropFieldObservation(gvk, "/", map[string]bool{"MyGate": false}, operation.Update, objNotDropped)
	obs.Finish(objNotDropped)

	objPartial := &sampleObj{Spec: sampleSpec{Feature: new("f"), Items: []sampleItem{{Name: "a", Extra: new("e")}, {Name: "b", Extra: new("e")}}}}
	RegisterDeclaredDropFields(gvk, FieldDropRules{"Spec.items[*].extra": {{Subresource: "/", FeatureGate: "MyGate"}}})
	obs = BeginDropFieldObservation(gvk, "/", map[string]bool{"MyGate": false}, operation.Update, objPartial)
	objPartial.Spec.Items[0].Extra = nil
	obs.Finish(objPartial)

	objUndefined := &sampleObj{Spec: sampleSpec{Feature: new("f")}}
	obs = BeginDropFieldObservation(gvk, "/", map[string]bool{}, operation.Update, objUndefined)
	objUndefined.Spec.Feature = nil
	obs.Finish(objUndefined)

	err := AssertDropFieldCoverage()
	if err == nil {
		t.Fatal("expected coverage to fail when nothing was actually dropped or kept")
	}
	for _, want := range []string{"Spec.feature (MyGate) missing: dropped, kept-when-enabled", "Spec.items[*].extra (MyGate) missing: dropped, kept-when-enabled"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("expected %q in error, got: %v", want, err)
		}
	}
	if err := AssertFeatureGateCoverage(); err != nil {
		t.Fatalf("no gates were declared, expected nil, got: %v", err)
	}
}

func TestRestrictToChangedPathsScopesRecording(t *testing.T) {
	resetDropCoverageForTest()
	t.Cleanup(resetDropCoverageForTest)

	gvk := schema.GroupVersionKind{Group: "example.k8s.io", Version: "v1", Kind: "Widget"}
	RegisterDeclaredDropFields(gvk, FieldDropRules{
		"Spec.feature":  {{Subresource: "/", FeatureGate: "FeatureGate"}},
		"Spec.promoted": {{Subresource: "/", FeatureGate: "PromotedGate"}},
	})

	baseline := &sampleObj{Spec: sampleSpec{sampleEmbedded: sampleEmbedded{Promoted: new("p")}}}
	obj := &sampleObj{Spec: sampleSpec{sampleEmbedded: sampleEmbedded{Promoted: new("p")}, Feature: new("f")}}
	options := map[string]bool{"FeatureGate": false, "PromotedGate": false}

	obs := BeginDropFieldObservation(gvk, "/", options, operation.Create, obj)
	obs.RestrictToChangedPaths(baseline)
	obj.Spec.Feature = nil
	obj.Spec.Promoted = nil
	obs.Finish(obj)

	err := AssertDropFieldCoverage()
	if err == nil {
		t.Fatal("expected spec.promoted to stay uncovered")
	}
	if !strings.Contains(err.Error(), "Spec.promoted (PromotedGate) missing: dropped, kept-when-enabled") {
		t.Errorf("expected spec.promoted fully uncovered, got: %v", err)
	}
	if strings.Contains(err.Error(), "Spec.feature (FeatureGate) missing: dropped") {
		t.Errorf("expected the drop of spec.feature to be recorded, got: %v", err)
	}
}
