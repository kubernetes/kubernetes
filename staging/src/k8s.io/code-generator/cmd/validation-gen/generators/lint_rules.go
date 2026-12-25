/*
Copyright 2025 The Kubernetes Authors.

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
	"fmt"
	"slices"
	"strings"

	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/code-generator/cmd/validation-gen/util"
	"k8s.io/code-generator/cmd/validation-gen/validators"
	"k8s.io/gengo/v2/codetags"
	"k8s.io/gengo/v2/types"
)

func checkAlphaBetaUsage(tagPrefix string, tag codetags.Tag, isRoot bool) (string, error) {
	if tag.Name == tagPrefix+"alpha" || tag.Name == tagPrefix+"beta" {
		if !isRoot {
			return fmt.Sprintf("tag %q can't be used in between", tag.Name), nil
		}
		if tag.ValueTag == nil {
			return fmt.Sprintf("tag %q requires a validation tag as its value payload", tag.Name), nil
		}
	}

	if tag.ValueTag != nil {
		return checkAlphaBetaUsage(tagPrefix, *tag.ValueTag, false)
	}
	return "", nil
}

// alphaBetaPrefix enforces that +k8s:alpha and +k8s:beta tags are always used as prefix to
func alphaBetaPrefix(tagPrefix string) lintRule {
	return func(container *types.Type, t *types.Type, tags []codetags.Tag) (string, error) {
		for _, tag := range tags {
			// Only check alpha/beta tags or validation tags.
			if msg, err := checkAlphaBetaUsage(tagPrefix, tag, true); err != nil || msg != "" {
				return msg, err
			}
		}
		return "", nil
	}
}

// hasTag recursively checks if a tag with given name exists in the tag tree.
func hasTag(tags []codetags.Tag, name string) bool {
	for _, tag := range tags {
		if tag.Name == name {
			return true
		}
		// Also check conditional tags value
		if tag.ValueTag != nil && hasTag([]codetags.Tag{*tag.ValueTag}, name) {
			return true
		}
	}
	return false
}

// hasRequirednessTag returns true if tags contain +k8s:optional, +k8s:required, or +k8s:forbidden.
func hasRequirednessTag(tagPrefix string, tags []codetags.Tag) bool {
	return hasTag(tags, tagPrefix+"optional") || hasTag(tags, tagPrefix+"required") || hasTag(tags, tagPrefix+"forbidden")
}

// hasNonOpaqueValidationTag returns true if tags contain any registered validation tag that is not opaqueType.
func hasNonOpaqueValidationTag(extractor validators.ValidationExtractor, tagPrefix string, chainTags sets.Set[string], tags []codetags.Tag) bool {
	for _, tag := range tags {
		if tag.Name == tagPrefix+"optional" || tag.Name == tagPrefix+"opaqueType" {
			continue
		}
		if chainTags.Has(tag.Name) {
			if tag.ValueTag != nil && hasNonOpaqueValidationTag(extractor, tagPrefix, chainTags, []codetags.Tag{*tag.ValueTag}) {
				return true
			}
			continue
		}
		// Check if it's a known validation tag.
		if extractor.IsKnownTag(tag.Name) {
			return true
		}
	}
	return false
}

// requiredAndOptional checks that fields (pointers, slices, maps, arrays) with validation
// (either direct or transitive) explicitly declare +k8s:optional or +k8s:required.
func requiredAndOptional(extractor validators.ValidationExtractor, tagPrefix string) lintRule {
	requirednessHint := fmt.Sprintf("field with validation must have +%[1]soptional, +%[1]srequired or +%[1]sforbidden", tagPrefix)
	chainTags := sets.New[string]()
	for _, doc := range extractor.Docs() {
		if doc.PayloadsType == codetags.ValueTypeTag {
			chainTags.Insert(doc.Tag)
		}
	}

	type opacity struct {
		typ, key, val bool
	}

	filterTags := func(tags []codetags.Tag) []codetags.Tag {
		var filtered []codetags.Tag
		for _, tag := range tags {
			if extractor.IsKnownTag(tag.Name) {
				filtered = append(filtered, tag)
			}
		}
		return filtered
	}

	type cacheKey struct {
		t  *types.Type
		op opacity
	}
	hasValidation := make(map[cacheKey]*bool)

	// returns hasValidation, hasCycle, error
	var hasTransitiveValidation func(t *types.Type, op opacity) (bool, bool, error)
	hasTransitiveValidation = func(t *types.Type, op opacity) (bool, bool, error) {
		if op.typ {
			return false, false, nil
		}

		ck := cacheKey{t, op}
		visitedVal, visited := hasValidation[ck]
		if visited {
			if visitedVal == nil {
				return false, true, nil // cycle detected
			}
			return *visitedVal, false, nil
		}
		hasValidation[ck] = nil

		tTags, err := extractor.ExtractTags(validators.Context{Scope: validators.ScopeType, Type: t}, t.CommentLines)
		if err != nil {
			return false, false, err
		}

		typeVals, err := extractor.ExtractValidations(
			validators.Context{Scope: validators.ScopeType, Type: t},
			filterTags(tTags)...,
		)
		if err != nil {
			return false, false, err
		}

		op.typ = op.typ || typeVals.OpaqueType
		op.key = op.key || typeVals.OpaqueKeyType
		op.val = op.val || typeVals.OpaqueValType

		if op.typ {
			hasVal := false
			hasValidation[ck] = &hasVal
			return false, false, nil
		}

		if typeVals.HasEmitable() {
			hasVal := true
			hasValidation[ck] = &hasVal
			return true, false, nil
		}

		var hasVal, cycleBroken bool
		switch t.Kind {
		case types.Alias:
			hasVal, cycleBroken, err = hasTransitiveValidation(t.Underlying, op)
		case types.Slice, types.Array:
			hasVal, cycleBroken, err = hasTransitiveValidation(t.Elem, opacity{typ: op.val})
		case types.Map:
			kVal, cbKey, err := hasTransitiveValidation(t.Key, opacity{typ: op.key})
			if err != nil {
				return false, false, err
			}
			eVal, cbVal, err := hasTransitiveValidation(t.Elem, opacity{typ: op.val})
			if err != nil {
				return false, false, err
			}
			hasVal = kVal || eVal
			cycleBroken = cbKey || cbVal
		case types.Pointer:
			hasVal, cycleBroken, err = hasTransitiveValidation(t.Elem, op)
		case types.Struct:
			for i := range t.Members {
				m := &t.Members[i]
				// A ScopeField context carries the struct member it describes.
				// Validators such as requiredness read it to find the field's
				// +default tag.
				mCtx := validators.Context{Scope: validators.ScopeField, Type: m.Type, Member: m}
				mTags, err := extractor.ExtractTags(mCtx, m.CommentLines)
				if err != nil {
					return false, false, err
				}
				if hasNonOpaqueValidationTag(extractor, tagPrefix, chainTags, mTags) {
					hasVal = true
					break
				}
				fieldVals, err := extractor.ExtractValidations(mCtx, filterTags(mTags)...)
				if err != nil {
					return false, false, err
				}
				mOp := opacity{
					typ: op.typ || fieldVals.OpaqueType,
					key: op.key || fieldVals.OpaqueKeyType,
					val: op.val || fieldVals.OpaqueValType,
				}
				hv, cb, err := hasTransitiveValidation(m.Type, mOp)
				if err != nil {
					return false, false, err
				}
				cycleBroken = cycleBroken || cb
				if hv {
					hasVal = true
					break
				}
			}
		}

		if err != nil {
			return false, false, err
		}

		if !cycleBroken {
			hasValidation[ck] = &hasVal
		} else {
			delete(hasValidation, ck)
		}
		return hasVal, cycleBroken, nil
	}

	return func(container *types.Type, t *types.Type, tags []codetags.Tag) (string, error) {
		// We only care about fields in a struct. Skip if linting the struct itself.
		if container == nil || container.Kind != types.Struct || container == t {
			return "", nil
		}

		// Skip non-pointer structs (and aliases to them): their requiredness is
		// handled by nonPointerStructRequiredness.
		underlying := t
		for underlying.Kind == types.Alias {
			underlying = underlying.Underlying
		}
		if underlying.Kind == types.Struct {
			return "", nil
		}

		// Check if already has requiredness tag
		if hasRequirednessTag(tagPrefix, tags) {
			return "", nil
		}

		// Check if it has validation (direct or active transitive)
		if hasNonOpaqueValidationTag(extractor, tagPrefix, chainTags, tags) {
			return requirednessHint, nil
		}

		fieldVals, err := extractor.ExtractValidations(
			validators.Context{Scope: validators.ScopeField, Type: t},
			filterTags(tags)...,
		)
		if err != nil {
			return fmt.Sprintf("invalid validation tags: %v", err), nil
		}

		topOp := opacity{
			typ: fieldVals.OpaqueType,
			key: fieldVals.OpaqueKeyType,
			val: fieldVals.OpaqueValType,
		}

		hasTransitiveVal, _, err := hasTransitiveValidation(t, topOp)
		if err != nil {
			return fmt.Sprintf("invalid validation tags: %v", err), nil
		}

		if hasTransitiveVal {
			return requirednessHint, nil
		}

		return "", nil
	}
}

// isImplicitlyRequired returns true if a struct has a member tagged
// +k8s:required or +k8s:unionMember, directly or in a struct it contains by
// value. Such a struct rejects its own zero value, which makes a non-pointer
// field of that type required in effect.
func isImplicitlyRequired(extractor validators.ValidationExtractor, tagPrefix string, t *types.Type) (bool, error) {
	st := util.NativeType(t)
	if st.Kind != types.Struct {
		return false, nil
	}
	for _, m := range st.Members {
		mTags, err := extractor.ExtractTags(validators.Context{Scope: validators.ScopeField, Type: m.Type}, m.CommentLines)
		if err != nil {
			return false, err
		}
		if hasTag(mTags, tagPrefix+"required") || hasTag(mTags, tagPrefix+"unionMember") {
			return true, nil
		}
		// An opaque member's own validations are ignored.
		if hasTag(mTags, tagPrefix+"opaqueType") {
			continue
		}
		// Only descend by value: an unset pointer, slice or map member is nil,
		// so nothing inside it is validated. Go forbids value cycles, so this
		// terminates without cycle detection.
		if nested, err := isImplicitlyRequired(extractor, tagPrefix, m.Type); err != nil || nested {
			return nested, err
		}
	}
	return false, nil
}

// nonPointerStructRequiredness enforces that +k8s:required and +k8s:optional on
// a non-pointer struct field match the struct's implicit requiredness. Neither
// tag emits a presence check there (an unset struct is indistinguishable from a
// zero-valued one), so the field is required exactly when the struct is.
func nonPointerStructRequiredness(extractor validators.ValidationExtractor, tagPrefix string) lintRule {
	requiredTag, optionalTag := tagPrefix+"required", tagPrefix+"optional"
	return func(container *types.Type, t *types.Type, tags []codetags.Tag) (string, error) {
		// We only care about fields in a struct. Skip if linting the struct itself.
		if container == nil || container.Kind != types.Struct || container == t {
			return "", nil
		}
		if util.NativeType(t).Kind != types.Struct {
			return "", nil
		}

		isRequired, isOptional := hasTag(tags, requiredTag), hasTag(tags, optionalTag)
		if !isRequired && !isOptional {
			return "", nil
		}

		// An opaque type's validations are ignored, so nothing inside it can
		// make the field required.
		if hasTag(tags, tagPrefix+"opaqueType") {
			if isRequired {
				return fmt.Sprintf("+%s on non-pointer opaque struct %s: its validations are ignored, so the field is effectively optional", requiredTag, t.Name), nil
			}
			return "", nil
		}

		implied, err := isImplicitlyRequired(extractor, tagPrefix, t)
		if err != nil {
			return "", err
		}
		switch {
		case isRequired && !implied:
			return fmt.Sprintf("+%s on non-pointer struct %s: it has no required or union member, so the field is effectively optional", requiredTag, t.Name), nil
		case isOptional && implied:
			return fmt.Sprintf("+%s on non-pointer struct %s: it has a required or union member, so the field is effectively required", optionalTag, t.Name), nil
		}
		return "", nil
	}
}

// enumConsistency enforces +k8s:enum to be set when +enum is set.
func enumConsistency(tagPrefix string) lintRule {
	return func(container *types.Type, t *types.Type, tags []codetags.Tag) (string, error) {
		if hasTag(tags, "enum") && !hasTag(tags, tagPrefix+"enum") {
			return fmt.Sprintf("+enum requires +%senum to be set", tagPrefix), nil
		}
		return "", nil
	}
}

type gateConditionKind uint8

const (
	gateOption gateConditionKind = iota
	gateInUse
)

type gateCondition struct {
	kind   gateConditionKind
	option string
	wanted bool
}

type gatedLeaf struct {
	name       string
	conditions []gateCondition
}

type gateTags struct {
	prefix string
	gates  []string
	leaves []gatedLeaf
}

// collectGateTags gathers gate-related tags that apply to the field as a whole.
func collectGateTags(tagPrefix string, tags []codetags.Tag) gateTags {
	g := gateTags{prefix: tagPrefix}
	for _, tag := range tags {
		if tag.Name == tagPrefix+"featureGate" && tag.Value != "" && !slices.Contains(g.gates, tag.Value) {
			g.gates = append(g.gates, tag.Value)
		}
	}
	for _, tag := range tags {
		if tag.Name == tagPrefix+"featureGate" {
			continue
		}
		g.walk(tag, nil)
	}
	return g
}

func (g *gateTags) walk(tag codetags.Tag, conditions []gateCondition) {
	switch tag.Name {
	case g.prefix + "ifEnabled", g.prefix + "ifDisabled", g.prefix + "ifInUse", g.prefix + "unlessInUse":
		if tag.ValueTag == nil {
			return
		}
		opt := ""
		if arg, ok := tag.PositionalArg(); ok {
			opt = arg.Value
		} else if len(tag.Args) == 0 && len(g.gates) == 1 {
			opt = g.gates[0]
		}
		kind := gateOption
		if tag.Name == g.prefix+"ifInUse" || tag.Name == g.prefix+"unlessInUse" {
			kind = gateInUse
		}
		wanted := tag.Name == g.prefix+"ifEnabled" || tag.Name == g.prefix+"ifInUse"
		condition := gateCondition{kind: kind, option: opt, wanted: wanted}
		g.walk(*tag.ValueTag, append(slices.Clone(conditions), condition))
	case g.prefix + "alpha", g.prefix + "beta":
		if tag.ValueTag != nil {
			g.walk(*tag.ValueTag, conditions)
		}
	default:
		if tag.ValueTag == nil {
			g.leaves = append(g.leaves, gatedLeaf{name: strings.TrimPrefix(tag.Name, g.prefix), conditions: conditions})
		}
	}
}

func (g gateTags) has(name string, conditions ...gateCondition) bool {
	for _, l := range g.leaves {
		if l.name == name && slices.Equal(l.conditions, conditions) {
			return true
		}
	}
	return false
}

func (g gateTags) under(name string, c gateCondition) []gatedLeaf {
	var found []gatedLeaf
	for _, l := range g.leaves {
		if l.name == name && slices.Contains(l.conditions, c) {
			found = append(found, l)
		}
	}
	return found
}

func (c gateCondition) tagName() string {
	switch {
	case c.kind == gateInUse && c.wanted:
		return "ifInUse"
	case c.kind == gateInUse:
		return "unlessInUse"
	case c.wanted:
		return "ifEnabled"
	default:
		return "ifDisabled"
	}
}

func (g gateTags) render(l gatedLeaf) string {
	var b strings.Builder
	for _, c := range l.conditions {
		if c.option != "" {
			fmt.Fprintf(&b, "+%s%s(%s)=", g.prefix, c.tagName(), c.option)
		} else {
			fmt.Fprintf(&b, "+%s%s=", g.prefix, c.tagName())
		}
	}
	fmt.Fprintf(&b, "+%s%s", g.prefix, l.name)
	return b.String()
}

func (g gateTags) hasOmittedGate() bool {
	for _, l := range g.leaves {
		for _, c := range l.conditions {
			if c.option == "" && (c.kind == gateInUse || len(g.gates) > 1) {
				return true
			}
		}
	}
	return false
}

func (g gateTags) tagHint(tag, gate, leaf string) string {
	if len(g.gates) == 1 && g.gates[0] == gate {
		return fmt.Sprintf("+%[1]s%[2]s=+%[1]s%[3]s", g.prefix, tag, leaf)
	}
	return fmt.Sprintf("+%[1]s%[2]s(%[3]s)=+%[1]s%[4]s", g.prefix, tag, gate, leaf)
}

func (g gateTags) unlessInUseHint(gate, leaf string) string {
	return g.tagHint("unlessInUse", gate, leaf)
}

func fieldGateRule(tagPrefix string, check func(g gateTags) []string) lintRule {
	return func(container *types.Type, t *types.Type, tags []codetags.Tag) (string, error) {
		if container == nil || container.Kind != types.Struct || container == t {
			return "", nil
		}
		return strings.Join(check(collectGateTags(tagPrefix, tags)), "; "), nil
	}
}

func (g gateTags) hasDropField() bool {
	for _, l := range g.leaves {
		if l.name == "dropField" {
			return true
		}
	}
	return false
}

// featureGateNeedsEnforcement requires a field with +k8s:featureGate to be
// forbidden or dropped unless that gate is in use. Without this, a user could
// set the field when the feature gate is disabled and cause the resource to be
// detected as in-use, effectively bypassing the feature gate.
func featureGateNeedsEnforcement(tagPrefix string) lintRule {
	return fieldGateRule(tagPrefix, func(g gateTags) []string {
		if g.hasOmittedGate() {
			return nil
		}
		if len(g.gates) == 1 && g.has("dropField", gateCondition{kind: gateInUse, option: g.gates[0]}) {
			return nil
		}
		hasDrop := g.hasDropField()
		var msgs []string
		for _, gate := range g.gates {
			if g.has("forbidden", gateCondition{kind: gateInUse, option: gate}) {
				continue
			}
			if g.has("forbidden", gateCondition{kind: gateOption, option: gate}) {
				continue
			}
			if hasDrop {
				// dropFieldNeedsFeatureGate reports the multi-gate or mismatch error.
				continue
			}
			if len(g.gates) == 1 {
				msgs = append(msgs, fmt.Sprintf("+%sfeatureGate=%s requires %s or %s on the same field",
					tagPrefix, gate, g.unlessInUseHint(gate, "forbidden"), g.unlessInUseHint(gate, "dropField")))
			} else {
				msgs = append(msgs, fmt.Sprintf("+%sfeatureGate=%s requires %s on the same field",
					tagPrefix, gate, g.unlessInUseHint(gate, "forbidden")))
			}
		}
		return msgs
	})
}

func featureGateNotForbiddenWhenDisabled(tagPrefix string) lintRule {
	return fieldGateRule(tagPrefix, func(g gateTags) []string {
		var msgs []string
		for _, gate := range g.gates {
			for _, l := range g.under("forbidden", gateCondition{kind: gateOption, option: gate}) {
				msgs = append(msgs, fmt.Sprintf("%s with +%sfeatureGate=%s blocks updates to existing objects while %s is disabled; use %s instead",
					g.render(l), tagPrefix, gate, gate, g.unlessInUseHint(gate, "forbidden")))
			}
		}
		return msgs
	})
}

func featureGateNotRequired(tagPrefix string) lintRule {
	return fieldGateRule(tagPrefix, func(g gateTags) []string {
		if !g.has("required") {
			return nil
		}
		var msgs []string
		for _, gate := range g.gates {
			msgs = append(msgs, fmt.Sprintf("+%[1]sfeatureGate=%[2]s cannot be combined with +%[1]srequired: every create would fail while %[2]s is disabled", tagPrefix, gate))
		}
		return msgs
	})
}

func featureGateNotImmutableWhenNotInUse(tagPrefix string) lintRule {
	return fieldGateRule(tagPrefix, func(g gateTags) []string {
		var msgs []string
		for _, gate := range g.gates {
			for _, l := range g.under("immutable", gateCondition{kind: gateInUse, option: gate}) {
				msgs = append(msgs, fmt.Sprintf("%s never fires with +%sfeatureGate=%s: a stored value puts %s in use, so unlessInUse is skipped; use %s to freeze the field while the gate is disabled",
					g.render(l), tagPrefix, gate, gate, g.tagHint("ifDisabled", gate, "immutable")))
			}
		}
		return msgs
	})
}

func inferredGateValid(tagPrefix string) lintRule {
	return fieldGateRule(tagPrefix, func(g gateTags) []string {
		var msgs []string
		seen := sets.New[string]()
		for _, l := range g.leaves {
			for _, c := range l.conditions {
				if c.option != "" || (c.kind == gateOption && len(g.gates) == 0) {
					continue
				}
				name := tagPrefix + c.tagName()
				if seen.Has(name) {
					continue
				}
				seen.Insert(name)
				if len(g.gates) == 0 {
					msgs = append(msgs, fmt.Sprintf("+%s without a feature gate argument requires +%sfeatureGate on the same field", name, tagPrefix))
				} else {
					sorted := slices.Sorted(slices.Values(g.gates))
					msgs = append(msgs, fmt.Sprintf("+%s without a feature gate argument cannot be used with multiple +%sfeatureGate tags on the same field (%s); pass the gate name explicitly or gate the field with a single feature gate", name, tagPrefix, strings.Join(sorted, ", ")))
				}
			}
		}
		return msgs
	})
}

// consistentUnionMemberGating verifies that members belonging to the same union
// or zeroOrOneOf union share identical enclosing conditional tags (ifInUse,
// unlessInUse, ifEnabled, ifDisabled). Gating only a subset of members wraps the
// shared union check and would silently disable it for sibling members.
func consistentUnionMemberGating(tagPrefix string) lintRule {
	type unionKey struct {
		leafTag   string
		unionName string
	}
	type memberGate struct {
		fieldName string
		condKey   string
	}
	formatConds := func(conds []gateCondition) string {
		if len(conds) == 0 {
			return "unconditional"
		}
		parts := make([]string, len(conds))
		for i, c := range conds {
			if c.option != "" {
				parts[i] = fmt.Sprintf("+%s%s(%s)", tagPrefix, c.tagName(), c.option)
			} else {
				parts[i] = fmt.Sprintf("+%s%s", tagPrefix, c.tagName())
			}
		}
		return strings.Join(parts, "=")
	}
	checked := map[*types.Type]bool{}
	return func(container *types.Type, t *types.Type, _ []codetags.Tag) (string, error) {
		if container == nil || container.Kind != types.Struct || container == t || checked[container] {
			return "", nil
		}
		checked[container] = true
		seen := map[unionKey]memberGate{}
		for _, member := range container.Members {
			extracted := codetags.Extract("+", member.CommentLines)
			tagNames := make([]string, 0, len(extracted))
			for k := range extracted {
				tagNames = append(tagNames, k)
			}
			slices.Sort(tagNames)
			var mTags []codetags.Tag
			for _, name := range tagNames {
				parsed, err := codetags.ParseAll(extracted[name])
				if err != nil {
					continue
				}
				mTags = append(mTags, parsed...)
			}
			g := collectGateTags(tagPrefix, mTags)
			for _, l := range g.leaves {
				if l.name != "unionMember" && l.name != "zeroOrOneOfMember" {
					continue
				}
				condKey := formatConds(l.conditions)
				// Recover the union name from the matching leaf tag chain.
				var findLeaf func(tag codetags.Tag) *codetags.Tag
				findLeaf = func(tag codetags.Tag) *codetags.Tag {
					if tag.ValueTag != nil {
						return findLeaf(*tag.ValueTag)
					}
					if tag.Name == tagPrefix+l.name {
						return &tag
					}
					return nil
				}
				unionName := ""
				for _, mTag := range mTags {
					if leaf := findLeaf(mTag); leaf != nil {
						if arg, ok := leaf.NamedArg("union"); ok {
							unionName = arg.Value
						}
					}
				}
				uk := unionKey{leafTag: l.name, unionName: unionName}
				if prev, ok := seen[uk]; ok {
					if prev.condKey != condKey {
						return fmt.Sprintf("+%s%s members in union %q have inconsistent conditional tags (%s on %s vs %s on %s); all members must share the same condition or be unconditional",
							tagPrefix, l.name, unionName, prev.condKey, prev.fieldName, condKey, member.Name), nil
					}
				} else {
					seen[uk] = memberGate{fieldName: member.Name, condKey: condKey}
				}
			}
		}
		return "", nil
	}
}

func forbiddenAndDropField(tagPrefix string) lintRule {
	return fieldGateRule(tagPrefix, func(g gateTags) []string {
		if len(g.gates) != 1 {
			return nil
		}
		gate := g.gates[0]
		notInUse := gateCondition{kind: gateInUse, option: gate}
		if !g.has("dropField", notInUse) || !g.has("forbidden", notInUse) {
			return nil
		}
		return []string{fmt.Sprintf("%s never fires: %s clears the field first",
			g.unlessInUseHint(gate, "forbidden"), g.unlessInUseHint(gate, "dropField"))}
	})
}

// dropFieldNeedsFeatureGate requires exactly one matching +k8s:featureGate tag
// on fields using +k8s:dropField so the gate is unambiguous and existing values
// are preserved across a rollback.
func dropFieldNeedsFeatureGate(tagPrefix string) lintRule {
	return fieldGateRule(tagPrefix, func(g gateTags) []string {
		var msgs []string
		seen := sets.New[string]()
		for _, drop := range g.leaves {
			if drop.name != "dropField" || len(drop.conditions) != 1 {
				continue
			}
			c := drop.conditions[0]
			if c.kind != gateInUse || c.wanted || c.option == "" || seen.Has(c.option) {
				continue
			}
			seen.Insert(c.option)
			switch len(g.gates) {
			case 0:
				msgs = append(msgs, fmt.Sprintf("+%sdropField requires +%sfeatureGate=%s on the same field", tagPrefix, tagPrefix, c.option))
			case 1:
				if g.gates[0] != c.option {
					msgs = append(msgs, fmt.Sprintf("+%sunlessInUse(%s)=+%sdropField does not match +%sfeatureGate=%s on the same field",
						tagPrefix, c.option, tagPrefix, tagPrefix, g.gates[0]))
				}
			default:
				sorted := slices.Sorted(slices.Values(g.gates))
				msgs = append(msgs, fmt.Sprintf("+%sdropField cannot be used with multiple +%sfeatureGate tags on the same field (%s); gate the field with a single feature gate and express relationships via feature gate dependencies",
					tagPrefix, tagPrefix, strings.Join(sorted, ", ")))
			}
		}
		return msgs
	})
}

func lintRules(extractor validators.ValidationExtractor, tagPrefix string) []lintRule {
	return []lintRule{
		alphaBetaPrefix(tagPrefix),
		enumConsistency(tagPrefix),
		requiredAndOptional(extractor, tagPrefix),
		nonPointerStructRequiredness(extractor, tagPrefix),
		inferredGateValid(tagPrefix),
		featureGateNeedsEnforcement(tagPrefix),
		featureGateNotForbiddenWhenDisabled(tagPrefix),
		featureGateNotRequired(tagPrefix),
		forbiddenAndDropField(tagPrefix),
		dropFieldNeedsFeatureGate(tagPrefix),
		featureGateNotImmutableWhenNotInUse(tagPrefix),
		consistentUnionMemberGating(tagPrefix),
	}
}
