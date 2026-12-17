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

package testing

import (
	"reflect"
	"slices"
	"sort"
	"testing"

	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/util/sets"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/component-base/featuregate"
	"k8s.io/kubernetes/pkg/api/legacyscheme"

	_ "k8s.io/kubernetes/pkg/features"
)

func TestDeclaredFeatureGatesAreRegistered(t *testing.T) {
	known := utilfeature.DefaultFeatureGate.DeepCopy().GetAll()
	if len(known) == 0 {
		t.Fatal("no feature gates registered; the pkg/features import is missing")
	}

	scheme := legacyscheme.Scheme
	for gvk, typ := range scheme.AllKnownTypes() {
		obj, ok := reflect.TypeAssert[runtime.Object](reflect.New(typ))
		if !ok {
			continue
		}
		for gate := range scheme.FeatureGates(obj) {
			if _, ok := known[featuregate.Feature(gate)]; !ok {
				t.Errorf("%s: +k8s:featureGate=%s names a feature gate that is not registered", gvk, gate)
			}
		}
		for gate := range scheme.DropFieldOptions(gvk) {
			if _, ok := known[featuregate.Feature(gate)]; !ok {
				t.Errorf("%s: +k8s:dropField option %s names a feature gate that is not registered", gvk, gate)
			}
		}
	}
}

// allowedAbsentFeatureGates maps each GroupKind and version to feature gates
// that cannot ever be in use at that version. This happens when none of the
// fields associated with the feature gate exist in that version.
var allowedAbsentFeatureGates = map[schema.GroupKind]map[string]sets.Set[string]{}

func TestFeatureGateRegistrationsAgreeAcrossVersions(t *testing.T) {
	scheme := legacyscheme.Scheme
	byGK := map[schema.GroupKind][]string{}
	for gvk := range scheme.AllKnownTypes() {
		if gvk.Version == runtime.APIVersionInternal {
			continue
		}
		if skippedEquivalenceGroupVersions.Has(gvk.GroupVersion().String()) {
			continue
		}
		byGK[gvk.GroupKind()] = append(byGK[gvk.GroupKind()], gvk.Version)
	}

	gks := make([]schema.GroupKind, 0, len(byGK))
	for gk, versions := range byGK {
		if len(versions) > 1 {
			sort.Strings(versions)
			byGK[gk] = versions
			gks = append(gks, gk)
		}
	}
	sort.Slice(gks, func(i, j int) bool { return gks[i].String() < gks[j].String() })

	for _, gk := range gks {
		versions := byGK[gk]
		union := sets.New[string]()
		perVersion := make(map[string]sets.Set[string], len(versions))
		for _, v := range versions {
			gvk := gk.WithVersion(v)
			obj, err := scheme.New(gvk)
			if err != nil {
				t.Fatalf("instantiate %s: %v", gvk, err)
			}
			s := sets.New(slices.Collect(scheme.FeatureGates(obj))...)
			s.Insert(slices.Collect(scheme.DropFieldOptions(gvk))...)
			perVersion[v] = s
			union.Insert(sets.List(s)...)
		}
		if union.Len() == 0 {
			continue
		}
		for _, v := range versions {
			allowed := allowedAbsentFeatureGates[gk][v]
			missing := union.Difference(perVersion[v]).Difference(allowed)
			if missing.Len() > 0 {
				t.Errorf("%s: version %s is missing feature gates %v present in other versions (%v); tag the field or add it to allowedAbsentFeatureGates",
					gk, v, sets.List(missing), versions)
			}
			for gate := range allowed {
				if perVersion[v].Has(gate) || !union.Has(gate) {
					t.Errorf("%s: stale allowedAbsentFeatureGates entry for version %s gate %s", gk, v, gate)
				}
			}
		}
	}
}
