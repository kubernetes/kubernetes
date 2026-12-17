/*
Copyright 2024 The Kubernetes Authors.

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

package validators

import (
	"cmp"
	"fmt"
	"slices"
	"sort"
	"strings"
	"sync"
	"sync/atomic"

	"k8s.io/gengo/v2/codetags"
	"k8s.io/gengo/v2/generator"
)

// This is the global registry of tag validators. For simplicity this is in
// the same package as the implementations, but it should not be used directly.
var globalRegistry = &registry{}

// registry holds a list of registered tags.
type registry struct {
	lock        sync.Mutex
	initialized atomic.Bool // init() was called

	// prefix is the tag prefix, including any trailing ':', that qualifies
	// every registered tag name (e.g. "k8s:" for "+k8s:required").
	prefix string

	pending       []TagValidator          // registered, in order, until init()
	tagValidators map[string]TagValidator // keyed by qualified tag name
	tagIndex      []string                // all qualified tag names
}

func (reg *registry) addTagValidator(tv TagValidator) {
	if reg.initialized.Load() {
		panic("registry was modified after init")
	}

	reg.lock.Lock()
	defer reg.lock.Unlock()

	reg.pending = append(reg.pending, tv)
}

func (reg *registry) init(c *generator.Context, inputToOutputPkgs map[string][]string, tagPrefix string, extensions *Extensions) {
	if reg.initialized.Load() {
		panic("registry.init() was called twice")
	}

	reg.lock.Lock()
	defer reg.lock.Unlock()

	reg.prefix = tagPrefix
	cfg := Config{
		GengoContext:      c,
		TagValidator:      reg,
		InputToOutputPkgs: inputToOutputPkgs,
		TagPrefix:         tagPrefix,
		Extensions:        extensions,
	}

	reg.tagValidators = map[string]TagValidator{}
	for _, tv := range reg.pending {
		tv.Init(cfg)
		name := reg.prefix + tv.TagName()
		if _, exists := reg.tagValidators[name]; exists {
			panic(fmt.Sprintf("tag %q was registered twice", name))
		}
		switch level := tv.Docs().StabilityLevel; level {
		case TagStabilityLevelAlpha, TagStabilityLevelBeta, TagStabilityLevelStable:
			// valid
		case "":
			panic(fmt.Sprintf("tag %q is missing stability level", name))
		default:
			panic(fmt.Sprintf("tag %q has invalid stability level %q", name, level))
		}
		reg.tagValidators[name] = tv
		reg.tagIndex = append(reg.tagIndex, name)
	}
	reg.pending = nil
	sort.Strings(reg.tagIndex)

	reg.initialized.Store(true)
}

func (reg *registry) ExtractTags(_ Context, comments []string) ([]codetags.Tag, error) {
	extracted := codetags.Extract("+", comments)
	var tags []codetags.Tag
	for tagName, lines := range extracted {
		if !slices.Contains(reg.tagIndex, tagName) {
			continue
		}
		t, err := codetags.ParseAll(lines)
		if err != nil {
			return nil, fmt.Errorf("failed to parse tags: %w: %s", err, lines)
		}
		tags = append(tags, t...)
	}
	return tags, nil
}

// ExtractValidations considers the given context (e.g. a type definition) and
// evaluates registered validators.  This includes type validators (which run
// against all types) and tag validators which run only if a specific tag is
// found in the associated comment block.  Any matching validators produce zero
// or more validations, which will later be rendered by the code-generation
// logic.
func (reg *registry) ExtractValidations(context Context, tags ...codetags.Tag) (Validations, error) {
	if !reg.initialized.Load() {
		panic("registry.init() was not called")
	}

	for _, tag := range tags {
		if err := reg.checkNestedDeclarations(tag); err != nil {
			return Validations{}, err
		}
	}
	tags, err := reg.resolveInferredFeatureGates(context, tags)
	if err != nil {
		return Validations{}, err
	}

	validations, err := reg.ExtractTagValidations(context, tags...)
	if err != nil {
		return Validations{}, err
	}

	if validations.DropField {
		if err := reg.validateDropFieldTags(tags, validations); err != nil {
			return Validations{}, err
		}
	}

	return validations, nil
}

func (reg *registry) ExtractTagValidations(context Context, tags ...codetags.Tag) (Validations, error) {
	if !reg.initialized.Load() {
		panic("registry.init() was not called")
	}
	accumulatedValidations := Validations{}
	tags = reg.sortTags(tags)
	for _, tag := range tags {
		tv, ok := reg.tagValidators[tag.Name]
		if !ok {
			// Top-level tags were filtered by ExtractTags, but tags nested in
			// another tag's value are only checked here.
			return Validations{}, fmt.Errorf("unknown validation tag %q", tag.Name)
		}
		if scopes := tv.ValidScopes(); !scopes.Has(context.Scope) {
			return Validations{}, fmt.Errorf("tag %q cannot be specified on %s", tag.Name, context.Scope)
		}
		if err := typeCheck(tag, tv.Docs()); err != nil {
			return Validations{}, fmt.Errorf("tag %q: %w", tag.Name, err)
		}
		if err := reg.checkNestedDeclarations(tag); err != nil {
			return Validations{}, err
		}
		if theseValidations, err := tv.GetValidations(context, tag); err != nil {
			return Validations{}, fmt.Errorf("tag %q: %w", tag.Name, err)
		} else {
			accumulatedValidations.Add(theseValidations)
		}
	}
	return accumulatedValidations, nil
}

// resolveInferredFeatureGates fills in an omitted positional argument on
// +k8s:ifInUse, +k8s:unlessInUse, +k8s:ifEnabled, and +k8s:ifDisabled tags from
// a single sibling +k8s:featureGate tag on the same field.
func (reg *registry) resolveInferredFeatureGates(context Context, tags []codetags.Tag) ([]codetags.Tag, error) {
	if context.Scope != ScopeField {
		return tags, nil
	}
	var gates []string
	featureGate := reg.prefix + featureGateTagName
	for _, tag := range tags {
		if tag.Name == featureGate && tag.Value != "" && !slices.Contains(gates, tag.Value) {
			gates = append(gates, tag.Value)
		}
	}
	resolved := make([]codetags.Tag, len(tags))
	for i, tag := range tags {
		updated, err := reg.fillInferredFeatureGate(tag, gates)
		if err != nil {
			return nil, err
		}
		resolved[i] = updated
	}
	return resolved, nil
}

func (reg *registry) fillInferredFeatureGate(tag codetags.Tag, gates []string) (codetags.Tag, error) {
	isInUse := tag.Name == reg.prefix+ifInUseTag || tag.Name == reg.prefix+unlessInUseTag
	isOption := tag.Name == reg.prefix+ifEnabledTag || tag.Name == reg.prefix+ifDisabledTag
	switch {
	case isInUse || isOption:
		if _, hasPos := tag.PositionalArg(); !hasPos && len(tag.Args) == 0 && tag.ValueType == codetags.ValueTypeTag && tag.ValueTag != nil {
			switch len(gates) {
			case 0:
				if isInUse {
					return codetags.Tag{}, fmt.Errorf("+%s without a feature gate argument requires +%s on the same field", tag.Name, reg.prefix+featureGateTagName)
				}
				// Leave ifEnabled and ifDisabled unresolved so ifTagValidator
				// reports the standard missing option argument error.
			case 1:
				tag.Args = []codetags.Arg{{Value: gates[0], Type: codetags.ArgTypeString}}
			default:
				sorted := slices.Sorted(slices.Values(gates))
				return codetags.Tag{}, fmt.Errorf("+%s without a feature gate argument cannot be used with multiple +%s tags on the same field (%s); pass the gate name explicitly or gate the field with a single feature gate", tag.Name, reg.prefix+featureGateTagName, strings.Join(sorted, ", "))
			}
		}
	case tag.Name == reg.prefix+"alpha" || tag.Name == reg.prefix+"beta" || tag.Name == reg.prefix+"ifMode":
	default:
		return tag, nil
	}
	if tag.ValueType == codetags.ValueTypeTag && tag.ValueTag != nil {
		inner, err := reg.fillInferredFeatureGate(*tag.ValueTag, gates)
		if err != nil {
			return codetags.Tag{}, err
		}
		tag.ValueTag = &inner
	}
	return tag, nil
}

func (reg *registry) validateDropFieldTags(tags []codetags.Tag, validations Validations) error {
	dropTag := reg.prefix + dropFieldTagName
	gateTag := reg.prefix + featureGateTagName
	unlessTag := reg.prefix + unlessInUseTag
	if validations.DropFieldGate == "" {
		return fmt.Errorf("+%s must be nested directly under +%s", dropTag, unlessTag)
	}
	switch len(validations.FeatureGates) {
	case 0:
		return fmt.Errorf("+%s requires +%s=%s on the same field", dropTag, gateTag, validations.DropFieldGate)
	case 1:
		want := validations.FeatureGates[0]
		for _, tag := range tags {
			if tag.Name == dropTag {
				return fmt.Errorf("+%s must be nested directly under +%s", dropTag, unlessTag)
			}
			if tag.Name == unlessTag && tag.ValueTag != nil && tag.ValueTag.Name == dropTag {
				if arg, ok := tag.PositionalArg(); ok && arg.Value != want {
					return fmt.Errorf("+%s(%s)=+%s does not match +%s=%s on the same field", unlessTag, arg.Value, dropTag, gateTag, want)
				}
			}
		}
		return nil
	default:
		gates := slices.Sorted(slices.Values(validations.FeatureGates))
		return fmt.Errorf("+%s cannot be used with multiple +%s tags on the same field (%s); gate the field with a single feature gate and express relationships via feature gate dependencies", dropTag, gateTag, strings.Join(gates, ", "))
	}
}

// checkNestedDeclarations rejects +k8s:featureGate inside any wrapper tag, and
// +k8s:dropField anywhere other than directly under a single top-level
// +k8s:unlessInUse tag.
func (reg *registry) checkNestedDeclarations(tag codetags.Tag) error {
	featureGate := reg.prefix + featureGateTagName
	dropField := reg.prefix + dropFieldTagName
	unlessInUse := reg.prefix + unlessInUseTag
	depth := 0
	for outer := tag; outer.ValueType == codetags.ValueTypeTag && outer.ValueTag != nil; outer = *outer.ValueTag {
		switch outer.ValueTag.Name {
		case featureGate:
			return fmt.Errorf("+%s cannot be nested under +%s", featureGate, outer.Name)
		case dropField:
			if depth != 0 || outer.Name != unlessInUse {
				if outer.Name != unlessInUse {
					return fmt.Errorf("+%s can only be nested directly under +%s, not under +%s", dropField, unlessInUse, outer.Name)
				}
				return fmt.Errorf("+%s can only be nested directly under a single top-level +%s, not under +%s", dropField, unlessInUse, tag.Name)
			}
		}
		depth++
	}
	return nil
}

func (reg *registry) sortTags(tags []codetags.Tag) []codetags.Tag {
	// First sort all tags by their name, so the final output is deterministic.
	// It is important to do this before validations are generated.
	//
	// Some tags are "meta" tags which wrap other tags. For example:
	//
	//   // +k8s:validateFalse="111"
	//   // +k8s:validateFalse="222"
	//   // +k8s:ifEnabled(Foo)=+k8s:validateFalse="333"
	//
	// Tag extraction will group these by tag name. The first two are
	// instances of "k8s:validateFalse", while the third is an instance of
	// "k8s:ifEnabled".
	//
	// Without sorting, the order in which tag validators are called is not defined
	// (map iteration). This can lead to non-deterministic order of the generated
	// validations. By sorting the tags by name first, we ensure that "k8s:ifEnabled"
	// is processed before or after "k8s:validateFalse" consistently, allowing the
	// "k8s:validateFalse" tags to remain grouped together. The tags for each name
	// are processed in order of appearance, so relative ordering is preserved.
	sortedTags := make([]codetags.Tag, len(tags))
	copy(sortedTags, tags)

	slices.SortFunc(sortedTags, func(a, b codetags.Tag) int {
		return cmp.Compare(a.Name, b.Name)
	})

	return sortedTags
}

// Docs returns documentation for each tag in this registry, with each Tag
// qualified by the registry's tag prefix.
func (reg *registry) Docs() []TagDoc {
	if !reg.initialized.Load() {
		panic("registry.init() was not called")
	}
	var result []TagDoc
	for _, k := range reg.tagIndex {
		doc := reg.tagValidators[k].Docs()
		doc.Tag = k
		result = append(result, doc)
	}
	return result
}

// RegisterTagValidator must be called for TagValidator to be used by
// validation-gen. See TagValidator for more information. Registration must
// happen before InitGlobalValidator is called, typically from an init()
// function.
func RegisterTagValidator(tv TagValidator) {
	globalRegistry.addTagValidator(tv)
}

// TagValidationExtractor represents an aggregation of validator plugins.
type TagValidationExtractor interface {
	// ExtractTagValidations extracts all validations associated with the given tags.
	// Some tag validators may update internal state and then return deferred
	// validations.
	ExtractTagValidations(context Context, Tags ...codetags.Tag) (Validations, error)
}

// ValidationExtractor represents an aggregation of validator plugins.
type ValidationExtractor interface {

	// ExtractTags extracts Tags from comment lines.
	ExtractTags(context Context, comments []string) ([]codetags.Tag, error)

	// ExtractValidations considers the given context (e.g. a type definition) and
	// evaluates registered validators.  This includes type validators (which run
	// against all types) and tag validators which run only if a specific tag is
	// found in the associated comment block.  Any matching validators produce zero
	// or more validations, which will later be rendered by the code-generation
	// logic.
	ExtractValidations(context Context, Tags ...codetags.Tag) (Validations, error)

	// A ValidationExtractor is also a TagValidationExtractor.
	TagValidationExtractor

	// Docs returns documentation for each known tag.
	Docs() []TagDoc

	// Stability returns the stability level for a given tag.
	Stability(tag string) (TagStabilityLevel, error)

	// IsKnownTag returns true if the tag is a registered validation tag.
	IsKnownTag(tag string) bool
}

// Stability returns the stability level for a given tag.
func (reg *registry) Stability(tag string) (TagStabilityLevel, error) {
	if !reg.initialized.Load() {
		panic("registry.init() was not called")
	}
	tagName := strings.TrimPrefix(tag, "+")
	tv, ok := reg.tagValidators[tagName]
	if !ok {
		return "", fmt.Errorf("tag %q doesn't have stability level", tag)
	}

	if tv.Docs().StabilityLevel == "" {
		return "", fmt.Errorf("tag %q doesn't have stability level", tag)
	}
	return tv.Docs().StabilityLevel, nil
}

// IsKnownTag returns true if the tag has been registered as a validation tag.
func (reg *registry) IsKnownTag(tag string) bool {
	_, err := reg.Stability(tag)
	return err == nil
}

// IsKnownTag returns true if the given tag is a registered validation tag.
func IsKnownTag(tag string) bool {
	return globalRegistry.IsKnownTag(tag)
}

// InitGlobalValidator must be called exactly once by the main application to
// initialize and safely access the global tag registry.  Once this is called,
// no more validators may be registered.
//
// tagPrefix qualifies the name of every registered tag, e.g. "k8s:" makes the
// tag validator named "required" recognize "+k8s:required".
func InitGlobalValidator(c *generator.Context, inputToOutputPkgs map[string][]string, tagPrefix string, extensions *Extensions) ValidationExtractor {
	globalRegistry.init(c, inputToOutputPkgs, tagPrefix, extensions)
	return globalRegistry
}
