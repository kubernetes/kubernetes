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

package internal

import (
	"testing"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/labels"
)

func TestLabelSelectorMatches(t *testing.T) {
	fooExists := []metav1.LabelSelectorRequirement{{Key: "foo", Operator: metav1.LabelSelectorOpExists}}
	fooDoesNotExist := []metav1.LabelSelectorRequirement{{Key: "foo", Operator: metav1.LabelSelectorOpDoesNotExist}}
	fooIn := []metav1.LabelSelectorRequirement{{Key: "foo", Operator: metav1.LabelSelectorOpIn, Values: []string{"bar", "baz"}}}
	fooNotIn := []metav1.LabelSelectorRequirement{{Key: "foo", Operator: metav1.LabelSelectorOpNotIn, Values: []string{"bar", "baz"}}}
	invalidOp := []metav1.LabelSelectorRequirement{{Key: "foo", Operator: "bogus"}}

	tests := []struct {
		name     string
		selector *metav1.LabelSelector
		labels   labels.Labels
		want     bool
	}{
		{"nil selector", nil, labels.Set{"foo": "bar"}, false},
		{"nil selector, nil labels", nil, nil, false},
		{"empty selector", &metav1.LabelSelector{}, labels.Set{"foo": "bar"}, true},
		{"empty selector, empty set", &metav1.LabelSelector{}, labels.Set(nil), true},
		{"empty selector, nil labels", &metav1.LabelSelector{}, nil, true},

		{"matchLabels match", &metav1.LabelSelector{MatchLabels: map[string]string{"foo": "bar"}}, labels.Set{"foo": "bar", "x": "y"}, true},
		{"matchLabels wrong value", &metav1.LabelSelector{MatchLabels: map[string]string{"foo": "bar"}}, labels.Set{"foo": "baz"}, false},
		{"matchLabels missing key", &metav1.LabelSelector{MatchLabels: map[string]string{"foo": "bar"}}, labels.Set{"x": "y"}, false},
		{"matchLabels nil labels", &metav1.LabelSelector{MatchLabels: map[string]string{"foo": "bar"}}, nil, false},
		{"matchLabels empty value", &metav1.LabelSelector{MatchLabels: map[string]string{"foo": ""}}, labels.Set{"foo": ""}, true},
		{"matchLabels empty value, missing key", &metav1.LabelSelector{MatchLabels: map[string]string{"foo": ""}}, labels.Set(nil), false},

		{"Exists match", &metav1.LabelSelector{MatchExpressions: fooExists}, labels.Set{"foo": "bar"}, true},
		{"Exists no match", &metav1.LabelSelector{MatchExpressions: fooExists}, labels.Set{"x": "y"}, false},
		{"Exists nil labels", &metav1.LabelSelector{MatchExpressions: fooExists}, nil, false},
		{"Exists invalid non-empty values", &metav1.LabelSelector{MatchExpressions: []metav1.LabelSelectorRequirement{{Key: "foo", Operator: metav1.LabelSelectorOpExists, Values: []string{"bar"}}}}, labels.Set{"foo": "bar"}, false},

		{"DoesNotExist match", &metav1.LabelSelector{MatchExpressions: fooDoesNotExist}, labels.Set{"x": "y"}, true},
		{"DoesNotExist nil labels", &metav1.LabelSelector{MatchExpressions: fooDoesNotExist}, nil, true},
		{"DoesNotExist no match", &metav1.LabelSelector{MatchExpressions: fooDoesNotExist}, labels.Set{"foo": "bar"}, false},
		{"DoesNotExist invalid non-empty values", &metav1.LabelSelector{MatchExpressions: []metav1.LabelSelectorRequirement{{Key: "foo", Operator: metav1.LabelSelectorOpDoesNotExist, Values: []string{"bar"}}}}, labels.Set{"x": "y"}, false},

		{"In match", &metav1.LabelSelector{MatchExpressions: fooIn}, labels.Set{"foo": "baz"}, true},
		{"In wrong value", &metav1.LabelSelector{MatchExpressions: fooIn}, labels.Set{"foo": "qux"}, false},
		{"In missing key", &metav1.LabelSelector{MatchExpressions: fooIn}, labels.Set{"x": "y"}, false},
		{"In nil labels", &metav1.LabelSelector{MatchExpressions: fooIn}, nil, false},
		{"In invalid empty values, key present", &metav1.LabelSelector{MatchExpressions: []metav1.LabelSelectorRequirement{{Key: "foo", Operator: metav1.LabelSelectorOpIn}}}, labels.Set{"foo": "bar"}, false},
		{"In invalid empty values, key absent", &metav1.LabelSelector{MatchExpressions: []metav1.LabelSelectorRequirement{{Key: "foo", Operator: metav1.LabelSelectorOpIn}}}, labels.Set{"x": "y"}, false},

		{"NotIn match wrong value", &metav1.LabelSelector{MatchExpressions: fooNotIn}, labels.Set{"foo": "qux"}, true},
		{"NotIn match missing key", &metav1.LabelSelector{MatchExpressions: fooNotIn}, labels.Set{"x": "y"}, true},
		{"NotIn match nil labels", &metav1.LabelSelector{MatchExpressions: fooNotIn}, nil, true},
		{"NotIn no match", &metav1.LabelSelector{MatchExpressions: fooNotIn}, labels.Set{"foo": "bar"}, false},
		{"NotIn invalid empty values, key absent", &metav1.LabelSelector{MatchExpressions: []metav1.LabelSelectorRequirement{{Key: "foo", Operator: metav1.LabelSelectorOpNotIn}}}, labels.Set{"x": "y"}, false},
		{"NotIn invalid empty values, key present", &metav1.LabelSelector{MatchExpressions: []metav1.LabelSelectorRequirement{{Key: "foo", Operator: metav1.LabelSelectorOpNotIn}}}, labels.Set{"foo": "bar"}, false},

		{"matchLabels and matchExpressions match", &metav1.LabelSelector{MatchLabels: map[string]string{"x": "y"}, MatchExpressions: fooExists}, labels.Set{"foo": "bar", "x": "y"}, true},
		{"matchLabels match, matchExpressions don't", &metav1.LabelSelector{MatchLabels: map[string]string{"x": "y"}, MatchExpressions: fooExists}, labels.Set{"x": "y"}, false},
		{"matchLabels don't, matchExpressions match", &metav1.LabelSelector{MatchLabels: map[string]string{"x": "z"}, MatchExpressions: fooExists}, labels.Set{"foo": "bar", "x": "y"}, false},

		{"invalid operator", &metav1.LabelSelector{MatchExpressions: invalidOp}, labels.Set{"foo": "bar"}, false},
		{"matchLabels match, invalid operator", &metav1.LabelSelector{MatchLabels: map[string]string{"foo": "bar"}, MatchExpressions: invalidOp}, labels.Set{"foo": "bar"}, false},
		{"invalid label value in matchLabels", &metav1.LabelSelector{MatchLabels: map[string]string{"foo": "bar baz"}}, labels.Set{"foo": "bar baz"}, false},
		{"invalid label key in matchLabels", &metav1.LabelSelector{MatchLabels: map[string]string{"bad key": "x"}}, labels.Set{"bad key": "x"}, false},
		{"invalid label value in In values", &metav1.LabelSelector{MatchExpressions: []metav1.LabelSelectorRequirement{{Key: "foo", Operator: metav1.LabelSelectorOpIn, Values: []string{"bar", "bad val"}}}}, labels.Set{"foo": "bar"}, false},
		{"invalid label key in DoesNotExist", &metav1.LabelSelector{MatchExpressions: []metav1.LabelSelectorRequirement{{Key: "bad key", Operator: metav1.LabelSelectorOpDoesNotExist}}}, labels.Set{"foo": "bar"}, false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := LabelSelectorMatches(tc.selector, tc.labels); got != tc.want {
				t.Errorf("LabelSelectorMatches() = %v, want %v", got, tc.want)
			}
			refLabels := tc.labels
			if refLabels == nil {
				refLabels = labels.Set(nil)
			}
			s, err := metav1.LabelSelectorAsSelector(tc.selector)
			if ref := err == nil && s.Matches(refLabels); ref != tc.want {
				t.Errorf("LabelSelectorAsSelector().Matches() = %v, want %v", ref, tc.want)
			}
			refNonEmpty := err == nil && !s.Empty() && s.Matches(refLabels)
			if got := NonEmptyLabelSelectorMatches(tc.selector, tc.labels); got != refNonEmpty {
				t.Errorf("NonEmptyLabelSelectorMatches() = %v, want %v", got, refNonEmpty)
			}
		})
	}
}

func TestLabelSelectorMatchesZeroAllocReject(t *testing.T) {
	var ls labels.Labels = labels.Set{"foo": "bar", "x": "y"}

	tests := []struct {
		name     string
		selector *metav1.LabelSelector
	}{
		{"matchLabels", &metav1.LabelSelector{MatchLabels: map[string]string{"foo": "other"}}},
		{"In", &metav1.LabelSelector{MatchExpressions: []metav1.LabelSelectorRequirement{{Key: "foo", Operator: metav1.LabelSelectorOpIn, Values: []string{"other"}}}}},
		{"NotIn", &metav1.LabelSelector{MatchExpressions: []metav1.LabelSelectorRequirement{{Key: "foo", Operator: metav1.LabelSelectorOpNotIn, Values: []string{"bar"}}}}},
		{"Exists", &metav1.LabelSelector{MatchExpressions: []metav1.LabelSelectorRequirement{{Key: "missing", Operator: metav1.LabelSelectorOpExists}}}},
		{"DoesNotExist", &metav1.LabelSelector{MatchExpressions: []metav1.LabelSelectorRequirement{{Key: "foo", Operator: metav1.LabelSelectorOpDoesNotExist}}}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			allocs := testing.AllocsPerRun(100, func() {
				if LabelSelectorMatches(tc.selector, ls) {
					t.Fatal("expected selector not to match")
				}
			})
			if allocs != 0 {
				t.Errorf("got %v allocs/run, want 0", allocs)
			}
		})
	}

	t.Run("NonEmptyLabelSelectorMatches/empty", func(t *testing.T) {
		empty := &metav1.LabelSelector{}
		allocs := testing.AllocsPerRun(100, func() {
			if NonEmptyLabelSelectorMatches(empty, ls) {
				t.Fatal("expected empty selector not to match")
			}
		})
		if allocs != 0 {
			t.Errorf("got %v allocs/run, want 0", allocs)
		}
	})
}
