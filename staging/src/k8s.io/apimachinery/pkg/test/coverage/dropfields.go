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
	"fmt"
	"reflect"
	"slices"
	"sort"
	"strings"

	"k8s.io/apimachinery/pkg/api/operation"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/util/sets"
)

// DropFieldOutcome identifies a field-dropping behavior tracked by coverage.
type DropFieldOutcome string

const (
	// DropFieldOutcomeDropped indicates the field was cleared from non-zero to zero.
	DropFieldOutcomeDropped DropFieldOutcome = "dropped"

	// DropFieldOutcomeKeptWhenEnabled indicates a non-zero field was kept when the
	// drop rule did not apply.
	DropFieldOutcomeKeptWhenEnabled DropFieldOutcome = "kept-when-enabled"
)

var requiredDropFieldOutcomes = []DropFieldOutcome{DropFieldOutcomeDropped, DropFieldOutcomeKeptWhenEnabled}

// DropFieldRule describes a +k8s:dropField rule declared on a field.
type DropFieldRule struct {
	// Subresource is the subresource the field is in. For example, "/" or "/status".
	Subresource string
	// FeatureGate is the gate that must be enabled or in use to keep the field.
	FeatureGate string
}

// FieldDropRules maps field path to declared drop-field rules for a single Kind.
type FieldDropRules map[string][]DropFieldRule

type dropRuleKey struct {
	gvk         schema.GroupVersionKind
	subresource string
	path        string
	featureGate string
}

var (
	declaredDropFields = sets.New[dropRuleKey]()
	observedDropFields = map[dropRuleKey]sets.Set[DropFieldOutcome]{}
)

func normalizeSubresource(sub string) string {
	if sub == "" {
		return "/"
	}
	if !strings.HasPrefix(sub, "/") {
		return "/" + sub
	}
	return sub
}

// RegisterDeclaredDropFields records the drop-field rules declared for one GVK
// by validation-gen.
func RegisterDeclaredDropFields(gvk schema.GroupVersionKind, rules FieldDropRules) {
	rulesMu.Lock()
	defer rulesMu.Unlock()
	for path, rs := range rules {
		for _, r := range rs {
			declaredDropFields.Insert(dropRuleKey{
				gvk:         gvk,
				subresource: normalizeSubresource(r.Subresource),
				path:        path,
				featureGate: r.FeatureGate,
			})
		}
	}
}

// RecordObservedDropFieldOutcome records an observed outcome for a drop-field rule.
func RecordObservedDropFieldOutcome(gvk schema.GroupVersionKind, subresource, path, featureGate string, outcome DropFieldOutcome) {
	rulesMu.Lock()
	defer rulesMu.Unlock()
	k := dropRuleKey{
		gvk:         gvk,
		subresource: normalizeSubresource(subresource),
		path:        normalizeRuntimePath(path),
		featureGate: featureGate,
	}
	recordDropOutcomeLocked(k, outcome)
}

func recordDropOutcomeLocked(k dropRuleKey, outcome DropFieldOutcome) {
	s, ok := observedDropFields[k]
	if !ok {
		s = sets.New[DropFieldOutcome]()
		observedDropFields[k] = s
	}
	s.Insert(outcome)
}

// DropFieldObserver compares an object before and after field dropping to record coverage.
type DropFieldObserver struct {
	gvk     schema.GroupVersionKind
	options map[string]bool
	entries []observedEntry
}

type observedEntry struct {
	key         dropRuleKey
	beforeCount int
}

// BeginDropFieldObservation snapshots the declared droppable fields on obj
// before DropFields runs.
func BeginDropFieldObservation(gvk schema.GroupVersionKind, subresource string, options map[string]bool, opType operation.Type, obj any) *DropFieldObserver {
	sub := normalizeSubresource(subresource)
	rulesMu.Lock()
	var entries []observedEntry
	for k := range declaredDropFields {
		if k.gvk == gvk && k.subresource == sub {
			entries = append(entries, observedEntry{key: k})
		}
	}
	rulesMu.Unlock()
	if len(entries) == 0 {
		return nil
	}
	for i := range entries {
		entries[i].beforeCount = countNonZeroAtPath(obj, entries[i].key.path)
	}
	return &DropFieldObserver{gvk: gvk, options: options, entries: entries}
}

// RestrictToChangedPaths limits coverage recording to fields that differ from
// baseline, so a test only covers the field it sets.
func (o *DropFieldObserver) RestrictToChangedPaths(baseline any) {
	if o == nil {
		return
	}
	kept := o.entries[:0]
	for _, entry := range o.entries {
		if countNonZeroAtPath(baseline, entry.key.path) != entry.beforeCount {
			kept = append(kept, entry)
		}
	}
	o.entries = kept
}

// Finish compares obj against the pre-drop snapshot and records observed drop
// outcomes and feature gate states.
func (o *DropFieldObserver) Finish(obj any) {
	if o == nil {
		return
	}
	rulesMu.Lock()
	defer rulesMu.Unlock()
	for _, entry := range o.entries {
		if entry.beforeCount == 0 {
			continue
		}
		on, defined := o.options[entry.key.featureGate]
		if !defined {
			continue
		}
		afterCount := countNonZeroAtPath(obj, entry.key.path)
		switch {
		case !on && afterCount == 0:
			recordDropOutcomeLocked(entry.key, DropFieldOutcomeDropped)
			recordFeatureGateLocked(featureGateKey{gvk: o.gvk, gate: entry.key.featureGate}, FeatureGateDisabled)
		case on && afterCount >= entry.beforeCount:
			recordDropOutcomeLocked(entry.key, DropFieldOutcomeKeptWhenEnabled)
			recordFeatureGateLocked(featureGateKey{gvk: o.gvk, gate: entry.key.featureGate}, FeatureGateEnabled)
		}
	}
}

func normalizeRuntimePath(path string) string {
	if path == nilPathString {
		return ""
	}
	return indexKeyRe.ReplaceAllString(path, "[*]")
}

// AssertDropFieldCoverage returns an error if any registered drop-field rule is
// missing a required outcome.
func AssertDropFieldCoverage() error {
	rulesMu.Lock()
	defer rulesMu.Unlock()
	if len(declaredDropFields) == 0 {
		return nil
	}

	type uncoveredDrop struct {
		key     dropRuleKey
		missing []DropFieldOutcome
	}
	var uncovered []uncoveredDrop
	for k := range declaredDropFields {
		seen := observedDropFields[k]
		var missing []DropFieldOutcome
		for _, req := range requiredDropFieldOutcomes {
			if !seen.Has(req) {
				missing = append(missing, req)
			}
		}
		if len(missing) > 0 {
			uncovered = append(uncovered, uncoveredDrop{key: k, missing: missing})
		}
	}
	if len(uncovered) == 0 {
		return nil
	}

	byGVK := map[schema.GroupVersionKind][]uncoveredDrop{}
	for _, u := range uncovered {
		byGVK[u.key.gvk] = append(byGVK[u.key.gvk], u)
	}
	gvks := make([]schema.GroupVersionKind, 0, len(byGVK))
	for gvk := range byGVK {
		gvks = append(gvks, gvk)
	}
	sortGVKs(gvks)

	var sb strings.Builder
	for _, gvk := range gvks {
		fmt.Fprintf(&sb, "%s:\n", formatGVK(gvk))
		items := byGVK[gvk]
		sort.Slice(items, func(i, j int) bool {
			if items[i].key.subresource != items[j].key.subresource {
				return items[i].key.subresource < items[j].key.subresource
			}
			if items[i].key.path != items[j].key.path {
				return items[i].key.path < items[j].key.path
			}
			return items[i].key.featureGate < items[j].key.featureGate
		})
		for _, item := range items {
			miss := make([]string, len(item.missing))
			for i, m := range item.missing {
				miss[i] = string(m)
			}
			fmt.Fprintf(&sb, "  [%s] %s (%s) missing: %s\n",
				item.key.subresource, item.key.path, item.key.featureGate, strings.Join(miss, ", "))
		}
	}
	return fmt.Errorf("%d uncovered drop-field rules:\n%s", len(uncovered), sb.String())
}

func sortGVKs(gvks []schema.GroupVersionKind) {
	sort.Slice(gvks, func(i, j int) bool {
		if gvks[i].Group != gvks[j].Group {
			return gvks[i].Group < gvks[j].Group
		}
		if gvks[i].Version != gvks[j].Version {
			return gvks[i].Version < gvks[j].Version
		}
		return gvks[i].Kind < gvks[j].Kind
	})
}

func formatGVK(gvk schema.GroupVersionKind) string {
	gv := gvk.Group + "/" + gvk.Version
	if gvk.Group == "" {
		gv = gvk.Version
	}
	return gv + ", Kind=" + gvk.Kind
}

// countNonZeroAtPath returns the number of non-zero values in root at a field
// path such as "spec.requests[*].tolerations".
func countNonZeroAtPath(root any, path string) int {
	if root == nil || path == "" {
		return 0
	}
	return countNonZeroRec(reflect.ValueOf(root), splitPath(path))
}

func splitPath(path string) []string {
	var segs []string
	i := 0
	for i < len(path) {
		switch {
		case path[i] == '.':
			i++
		case strings.HasPrefix(path[i:], "[*]"):
			segs = append(segs, "[*]")
			i += 3
		default:
			start := i
			for i < len(path) && path[i] != '.' && path[i] != '[' {
				i++
			}
			segs = append(segs, path[start:i])
		}
	}
	return segs
}

func unwrapValue(v reflect.Value) (reflect.Value, bool) {
	for v.IsValid() && (v.Kind() == reflect.Pointer || v.Kind() == reflect.Interface) {
		if v.IsNil() {
			return reflect.Value{}, false
		}
		v = v.Elem()
	}
	return v, v.IsValid()
}

func countNonZeroRec(v reflect.Value, segs []string) int {
	if len(segs) == 0 {
		return leafNonZeroCount(v)
	}
	seg := segs[0]
	rest := segs[1:]
	v, ok := unwrapValue(v)
	if !ok {
		return 0
	}
	if seg == "[*]" {
		total := 0
		switch v.Kind() {
		case reflect.Slice, reflect.Array:
			for i := 0; i < v.Len(); i++ {
				total += countNonZeroRec(v.Index(i), rest)
			}
		case reflect.Map:
			iter := v.MapRange()
			for iter.Next() {
				total += countNonZeroRec(iter.Value(), rest)
			}
		}
		return total
	}
	if v.Kind() != reflect.Struct {
		return 0
	}
	fv, ok := findStructField(v, seg)
	if !ok {
		return 0
	}
	return countNonZeroRec(fv, rest)
}

func leafNonZeroCount(v reflect.Value) int {
	if !v.IsValid() {
		return 0
	}
	switch v.Kind() {
	case reflect.Pointer, reflect.Interface:
		if v.IsNil() {
			return 0
		}
		return 1
	case reflect.Slice, reflect.Map:
		if v.Len() == 0 {
			return 0
		}
		return 1
	default:
		if v.IsZero() {
			return 0
		}
		return 1
	}
}

func jsonFieldName(sf reflect.StructField) (name string, ignored, inline bool) {
	tag := sf.Tag.Get("json")
	if tag == "-" {
		return "", true, false
	}
	parts := strings.Split(tag, ",")
	return parts[0], false, slices.Contains(parts[1:], "inline")
}

// findStructField looks up seg by JSON tag first, then Go field name, and
// finally inside embedded structs.
func findStructField(v reflect.Value, seg string) (reflect.Value, bool) {
	t := v.Type()
	for i := 0; i < t.NumField(); i++ {
		sf := t.Field(i)
		if !sf.IsExported() {
			continue
		}
		jname, ignored, _ := jsonFieldName(sf)
		if !ignored && jname == seg {
			return v.Field(i), true
		}
	}
	for i := 0; i < t.NumField(); i++ {
		sf := t.Field(i)
		if !sf.IsExported() {
			continue
		}
		jname, ignored, inline := jsonFieldName(sf)
		if !ignored && !inline && jname == "" && sf.Name == seg {
			return v.Field(i), true
		}
	}
	for i := 0; i < t.NumField(); i++ {
		sf := t.Field(i)
		jname, ignored, inline := jsonFieldName(sf)
		if !ignored && jname == "" && (sf.Anonymous || inline) {
			embedded, ok := unwrapValue(v.Field(i))
			if ok && embedded.Kind() == reflect.Struct {
				if fv, found := findStructField(embedded, seg); found {
					return fv, true
				}
			}
		}
	}
	return reflect.Value{}, false
}
