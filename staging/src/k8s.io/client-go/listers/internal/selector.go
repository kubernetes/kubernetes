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
	"slices"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/labels"
)

// LabelSelectorMatches reports whether ps matches ls. The result is the same as
// converting ps with metav1.LabelSelectorAsSelector and calling Matches on it:
// a nil selector matches nothing, an empty selector matches everything, and an
// invalid selector matches nothing.
//
// MatchLabels and MatchExpressions are evaluated directly before ps is
// converted, so non-matching selectors are rejected without allocating.
// Surviving selectors are validated and matched via LabelSelectorAsSelector.
func LabelSelectorMatches(ps *metav1.LabelSelector, ls labels.Labels) bool {
	if ps == nil {
		return false
	}
	if ls == nil {
		ls = labels.Set(nil)
	}
	for k, v := range ps.MatchLabels {
		if val, ok := ls.Lookup(k); !ok || val != v {
			return false
		}
	}
	for _, expr := range ps.MatchExpressions {
		switch expr.Operator {
		case metav1.LabelSelectorOpIn:
			val, ok := ls.Lookup(expr.Key)
			if !ok || !slices.Contains(expr.Values, val) {
				return false
			}
		case metav1.LabelSelectorOpNotIn:
			if len(expr.Values) == 0 {
				return false
			}
			if val, ok := ls.Lookup(expr.Key); ok && slices.Contains(expr.Values, val) {
				return false
			}
		case metav1.LabelSelectorOpExists:
			if len(expr.Values) != 0 || !ls.Has(expr.Key) {
				return false
			}
		case metav1.LabelSelectorOpDoesNotExist:
			if len(expr.Values) != 0 || ls.Has(expr.Key) {
				return false
			}
		default:
			return false
		}
	}
	s, err := metav1.LabelSelectorAsSelector(ps)
	return err == nil && s.Matches(ls)
}

// NonEmptyLabelSelectorMatches reports whether ps is non-empty and matches ls.
// The result is the same as converting ps with metav1.LabelSelectorAsSelector
// and checking !s.Empty() && s.Matches(ls): a nil, empty, or invalid selector
// matches nothing.
func NonEmptyLabelSelectorMatches(ps *metav1.LabelSelector, ls labels.Labels) bool {
	if ps == nil || (len(ps.MatchLabels) == 0 && len(ps.MatchExpressions) == 0) {
		return false
	}
	return LabelSelectorMatches(ps, ls)
}
