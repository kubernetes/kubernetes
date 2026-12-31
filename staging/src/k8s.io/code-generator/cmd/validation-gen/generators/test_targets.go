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
	"cmp"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"sigs.k8s.io/yaml"

	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/code-generator/cmd/validation-gen/validators"
	"k8s.io/gengo/v2/generator"
	"k8s.io/gengo/v2/namer"
	"k8s.io/gengo/v2/types"
)

// Package symbols referenced in emitted test fixtures. fmtPkgSymbols (shared
// with validation.go) covers Fprintln.
var (
	schemaPkg                  = "k8s.io/apimachinery/pkg/runtime/schema"
	schemaPkgSymbols           = mkPkgNames(schemaPkg, "GroupVersionKind")
	osPkgSymbols               = mkPkgNames("os", "Stderr", "Exit")
	testingSymbols             = mkPkgNames("testing", "M")
	runtimeTestPkg             = "k8s.io/apimachinery/pkg/test/coverage"
	runtimeRegisterSymbols     = mkPkgNames(runtimeTestPkg, "RegisterDeclaredRules", "FieldRules")
	runtimeRegisterDropSymbols = mkPkgNames(runtimeTestPkg, "RegisterDeclaredDropFields", "FieldDropRules", "DropFieldRule")
	runtimeRegisterGateSymbols = mkPkgNames(runtimeTestPkg, "RegisterDeclaredFeatureGates")
	runtimeAssertCovSymbols    = mkPkgNames(runtimeTestPkg, "AssertDeclarativeCoverage")
)

// apiVersionRe matches Kubernetes-style API versions: v1, v1alpha1, v2beta3.
// Used to detect whether an input package is a versioned API package (vs. a
// helper or main package, which we skip).
var apiVersionRe = regexp.MustCompile(`^v\d+(alpha\d+|beta\d+)?$`)

// rule is one declared field-validation error.
type rule struct {
	ErrorType string
	Origin    string
}

// dropRule is one declared +k8s:dropField rule.
type dropRule struct {
	Subresource string
	FeatureGate string
}

// fieldRules maps field path → declared rules for a single Kind.
type fieldRules map[string][]rule

// fieldDropRules maps field path to declared drop-field rules for a single Kind.
type fieldDropRules map[string][]dropRule

// report is one GVK's declared rules. Used as in-memory scaffolding while
// emitting per-Kind test fixtures; not serialized.
type report struct {
	Group        string
	Version      string
	Kind         string
	Rules        fieldRules
	DropRules    fieldDropRules
	FeatureGates []string
}

// allowlistEntry filters a declared rule out of coverage fixture generation.
// Every field is required, empty is rejected at load time so an entry can never silently overexclude.
//   - apiVersion matches by literal equality (in the "<group>/<version>" form, or just "<version>" for core or wildcard equality with "*/*")
//   - path matches by literal equality or wildcard with "*" or glob prefix with "*..."
//   - kind/errorType/origin match literally or wildcard with "*" or glob prefix with "*..."
type allowlistEntry struct {
	APIVersion string `json:"apiVersion"`
	Kind       string `json:"kind"`
	Path       string `json:"path"`
	ErrorType  string `json:"errorType"`
	Origin     string `json:"origin"`
	Reason     string `json:"reason"`
}

// groupVersion splits e.APIVersion into (group, version). "v1" → ("", "v1");
// "apps/v1" → ("apps", "v1").
func (e *allowlistEntry) groupVersion() (string, string) {
	if i := strings.IndexByte(e.APIVersion, '/'); i >= 0 {
		return e.APIVersion[:i], e.APIVersion[i+1:]
	}
	return "", e.APIVersion
}

// matches reports whether the entry filters out the given rule. apiVersion
// must match exactly or wildcard on */*; the remaining fields match by literal equality or
// wildcard with "*". Path can prefix glob match with "*...".
func (e *allowlistEntry) matches(group, version, kind, path string, rule rule) bool {
	g, v := e.groupVersion()
	return (g == "*" || g == group) &&
		(v == "*" || v == version) &&
		(e.Kind == "*" || e.Kind == kind) &&
		(e.Path == "*" || e.Path == path || (strings.HasPrefix(e.Path, "*.") && strings.HasSuffix(path, e.Path[1:]))) &&
		(e.ErrorType == "*" || e.ErrorType == rule.ErrorType) &&
		(e.Origin == "*" || e.Origin == rule.Origin)
}

// filterReports returns reports with allowlisted rules removed. Reports
// left with no rules are dropped. Returns reports unchanged if allowlist is empty.
func filterReports(reports []*report, allowlist []allowlistEntry) []*report {
	if len(allowlist) == 0 {
		return reports
	}
	out := make([]*report, 0, len(reports))
	for _, r := range reports {
		filtered := fieldRules{}
		for path, rs := range r.Rules {
			for _, rule := range rs {
				if slices.ContainsFunc(allowlist, func(e allowlistEntry) bool {
					return e.matches(r.Group, r.Version, r.Kind, path, rule)
				}) {
					continue
				}
				filtered[path] = append(filtered[path], rule)
			}
		}
		filteredDrops := fieldDropRules{}
		for path, drs := range r.DropRules {
			for _, dr := range drs {
				if slices.ContainsFunc(allowlist, func(e allowlistEntry) bool {
					return e.matches(r.Group, r.Version, r.Kind, path, rule{ErrorType: "DropField", Origin: dr.FeatureGate})
				}) {
					continue
				}
				filteredDrops[path] = append(filteredDrops[path], dr)
			}
		}
		if len(filtered) == 0 && len(filteredDrops) == 0 && len(r.FeatureGates) == 0 {
			continue
		}
		out = append(out, &report{
			Group: r.Group, Version: r.Version, Kind: r.Kind, Rules: filtered, DropRules: filteredDrops, FeatureGates: r.FeatureGates,
		})
	}
	return out
}

// loadAllowlist reads the YAML file at path. Returns nil when path is empty.
// Errors on read/parse failure or any entry missing the required reason.
func loadAllowlist(path string) ([]allowlistEntry, error) {
	if path == "" {
		return nil, nil
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("reading allowlist %q: %w", path, err)
	}
	var entries []allowlistEntry
	if err := yaml.Unmarshal(data, &entries); err != nil {
		return nil, fmt.Errorf("parsing allowlist %q: %w", path, err)
	}
	for i, e := range entries {
		for _, f := range []struct{ name, val string }{
			{"apiVersion", e.APIVersion},
			{"kind", e.Kind},
			{"path", e.Path},
			{"errorType", e.ErrorType},
			{"origin", e.Origin},
			{"reason", e.Reason},
		} {
			if strings.TrimSpace(f.val) == "" {
				return nil, fmt.Errorf("allowlist %q entry %d: %s is required (use %q to wildcard)", path, i, f.name, "*")
			}
		}
	}
	return entries, nil
}

// coverageTestGen emits test files for validation-gen coverage.
// It can emit rule registrations (init func), apiVersions variable, and TestMain.
type coverageTestGen struct {
	generator.GoGenerator
	outputPackage string
	imports       namer.ImportTracker
	reports       []*report
	emitMain      bool
	versions      []string
}

func newCoverageTestGen(outputPackage, filename string, reports []*report, emitMain bool, versions []string) generator.Generator {
	return &coverageTestGen{
		GoGenerator: generator.GoGenerator{
			OutputFilename: filename,
		},
		outputPackage: outputPackage,
		imports:       generator.NewImportTrackerForPackage(outputPackage),
		reports:       reports,
		emitMain:      emitMain,
		versions:      versions,
	}
}

func (g *coverageTestGen) Namers(*generator.Context) namer.NameSystems {
	return namer.NameSystems{"raw": namer.NewRawNamer(g.outputPackage, g.imports)}
}

func (g *coverageTestGen) Imports(*generator.Context) []string { return g.imports.ImportLines() }

func (g *coverageTestGen) Filter(*generator.Context, *types.Type) bool { return false }

func emitRegisterDeclaredRules(sw *generator.SnippetWriter, c *generator.Context, reports []*report) {
	for _, r := range reports {
		hasRules := len(r.Rules) > 0
		hasDropRules := len(r.DropRules) > 0
		hasGates := len(r.FeatureGates) > 0
		if !hasRules && !hasDropRules && !hasGates {
			continue
		}
		args := generator.Args{
			"schema":  mkSymbolArgs(c, schemaPkgSymbols),
			"runtime": mkSymbolArgs(c, runtimeRegisterSymbols),
			"drop":    mkSymbolArgs(c, runtimeRegisterDropSymbols),
			"gate":    mkSymbolArgs(c, runtimeRegisterGateSymbols),
			"group":   strconv.Quote(r.Group),
			"version": strconv.Quote(r.Version),
			"kind":    strconv.Quote(r.Kind),
			"gates":   quotedList(r.FeatureGates),
		}
		sw.Do("func init() {\n", nil)
		if hasRules {
			sw.Do("    $.runtime.RegisterDeclaredRules|raw$(\n", args)
			sw.Do("        $.schema.GroupVersionKind|raw${Group: $.group$, Version: $.version$, Kind: $.kind$},\n", args)
			sw.Do("        $.runtime.FieldRules|raw${\n", args)

			paths := make([]string, 0, len(r.Rules))
			for p := range r.Rules {
				paths = append(paths, p)
			}
			slices.Sort(paths)
			for _, path := range paths {
				rules := slices.Clone(r.Rules[path])
				slices.SortFunc(rules, func(a, b rule) int {
					if c := cmp.Compare(a.ErrorType, b.ErrorType); c != 0 {
						return c
					}
					return cmp.Compare(a.Origin, b.Origin)
				})
				sw.Do("            $.path$: {\n", generator.Args{"path": strconv.Quote(path)})
				for _, r := range rules {
					ruleArgs := generator.Args{"errorType": strconv.Quote(r.ErrorType)}
					if r.Origin != "" {
						ruleArgs["origin"] = strconv.Quote(r.Origin)
						sw.Do("                {ErrorType: $.errorType$, Origin: $.origin$},\n", ruleArgs)
					} else {
						sw.Do("                {ErrorType: $.errorType$},\n", ruleArgs)
					}
				}
				sw.Do("            },\n", nil)
			}
			sw.Do("        },\n    )\n", nil)
		}
		if hasDropRules {
			sw.Do("    $.drop.RegisterDeclaredDropFields|raw$(\n", args)
			sw.Do("        $.schema.GroupVersionKind|raw${Group: $.group$, Version: $.version$, Kind: $.kind$},\n", args)
			sw.Do("        $.drop.FieldDropRules|raw${\n", args)

			paths := make([]string, 0, len(r.DropRules))
			for p := range r.DropRules {
				paths = append(paths, p)
			}
			slices.Sort(paths)
			for _, path := range paths {
				drs := slices.Clone(r.DropRules[path])
				slices.SortFunc(drs, func(a, b dropRule) int {
					if c := cmp.Compare(a.Subresource, b.Subresource); c != 0 {
						return c
					}
					return cmp.Compare(a.FeatureGate, b.FeatureGate)
				})
				sw.Do("            $.path$: {\n", generator.Args{"path": strconv.Quote(path)})
				for _, dr := range drs {
					drArgs := generator.Args{
						"subresource": strconv.Quote(dr.Subresource),
						"gate":        strconv.Quote(dr.FeatureGate),
					}
					sw.Do("                {Subresource: $.subresource$, FeatureGate: $.gate$},\n", drArgs)
				}
				sw.Do("            },\n", nil)
			}
			sw.Do("        },\n    )\n", nil)
		}
		if hasGates {
			sw.Do("    $.gate.RegisterDeclaredFeatureGates|raw$(\n", args)
			sw.Do("        $.schema.GroupVersionKind|raw${Group: $.group$, Version: $.version$, Kind: $.kind$},\n", args)
			sw.Do("        []string{$.gates$},\n    )\n", args)
		}
		sw.Do("}\n\n", nil)
	}
}

func emitTestMain(sw *generator.SnippetWriter, c *generator.Context) {
	args := generator.Args{
		"testing": mkSymbolArgs(c, testingSymbols),
		"fmt":     mkSymbolArgs(c, fmtPkgSymbols),
		"os":      mkSymbolArgs(c, osPkgSymbols),
		"runtime": mkSymbolArgs(c, runtimeAssertCovSymbols),
	}
	sw.Do("func TestMain(m *$.testing.M|raw$) {\n", args)
	sw.Do("    code := m.Run()\n", nil)
	sw.Do("    if err := $.runtime.AssertDeclarativeCoverage|raw$(); err != nil {\n", args)
	sw.Do("        $.fmt.Fprintln|raw$($.os.Stderr|raw$, err)\n", args)
	sw.Do("        if code == 0 {\n            code = 1\n        }\n    }\n", nil)
	sw.Do("    $.os.Exit|raw$(code)\n}\n", args)
}

func (g *coverageTestGen) Init(c *generator.Context, w io.Writer) error {
	sw := generator.NewSnippetWriter(w, c, "$", "$")
	if len(g.reports) > 0 {
		emitRegisterDeclaredRules(sw, c, g.reports)
	}

	if g.emitMain {
		if len(g.versions) > 0 {
			versions := slices.Clone(g.versions)
			slices.Sort(versions)
			sw.Do("var apiVersions = []string{", nil)
			for i, v := range versions {
				if i > 0 {
					sw.Do(", ", nil)
				}
				sw.Do("$.v$", generator.Args{"v": strconv.Quote(v)})
			}
			sw.Do("}\n\n", nil)
		}
		emitTestMain(sw, c)
	}
	return sw.Error()
}

// buildReports builds coverage reports for root types that have rules, drop
// rules, or feature gates.
func buildReports(group, version string, rootTypes []*types.Type, td *typeDiscoverer, tagPrefix string, includeDropFields, includeFeatureGates bool) []*report {
	var reports []*report
	for _, t := range rootTypes {
		rules := collectRules(td.typeNodes[t])
		var dropRules fieldDropRules
		if includeDropFields {
			dropRules = collectDropFieldRules(td.typeNodes[t], tagPrefix)
		}
		var gates []string
		if includeFeatureGates {
			gates = collectFeatureGates(td.typeNodes[t])
		}
		if len(rules) == 0 && len(dropRules) == 0 && len(gates) == 0 {
			continue
		}
		reports = append(reports, &report{
			Group:        group,
			Version:      version,
			Kind:         t.Name.Name,
			Rules:        rules,
			DropRules:    dropRules,
			FeatureGates: gates,
		})
	}
	return reports
}

// collectKindReports appends a report into groupKindReports for each
// Kind in pkg with at least one declared rule.
func collectKindReports(pkg *types.Package, rootTypes []*types.Type, td *typeDiscoverer, groupKindReports map[schema.GroupKind][]*report, tagPrefix string, includeDropFields, includeFeatureGates bool) {
	// Derive (group, version) from the input package:
	//   group:   the GroupName const if defined (the established API
	//            convention); otherwise the package path as a fallback.
	//   version: the package name when it looks like an API version
	//            (vN[alphaM|betaM]); empty otherwise — testTargets uses the
	//            empty version to skip non-API packages.
	var group, version string
	if c, ok := pkg.Constants["GroupName"]; ok && c.ConstValue != nil {
		group = *c.ConstValue
	} else {
		group = pkg.Path
	}
	if apiVersionRe.MatchString(pkg.Name) {
		version = pkg.Name
	}

	for _, r := range buildReports(group, version, rootTypes, td, tagPrefix, includeDropFields, includeFeatureGates) {
		gk := schema.GroupKind{Group: group, Kind: r.Kind}
		groupKindReports[gk] = append(groupKindReports[gk], r)
	}
}

// testTargets returns one SimpleTarget per Kind in groupKindReports. Each
// target's directory is <testOutputRoot>/<short-group>/<lowercase(kind)>/
// and contains one <prefix><version>_test.go per version plus a
// shared <prefix>main_test.go. Skips Kinds with empty Version
// (non-API packages) and Kinds whose every rule is allowlisted.
func testTargets(testOutputRoot, filePrefix string, groupKindReports map[schema.GroupKind][]*report, allowlist []allowlistEntry, boilerplate []byte) []generator.Target {
	if testOutputRoot == "" || len(groupKindReports) == 0 {
		return nil
	}
	out := make([]generator.Target, 0, len(groupKindReports))
	for _, reports := range groupKindReports {
		// reports is non-empty by construction in collectReports.
		first := reports[0]
		if first.Version == "" {
			continue // not a real API package
		}
		reports = filterReports(reports, allowlist)
		if len(reports) == 0 {
			continue // every rule was allowlisted away
		}
		lowerKind := strings.ToLower(first.Kind)
		// Short group name (first DNS label) as the directory; "core" for the
		// empty legacy group — matches client-gen / informer-gen convention.
		group := first.Group
		if group == "" {
			group = "core"
		}
		pkgDir := filepath.Join(testOutputRoot, strings.Split(group, ".")[0], lowerKind)

		out = append(out, &generator.SimpleTarget{
			PkgName:       lowerKind,
			PkgPath:       pkgDir, // informational; gengo writes to PkgDir
			PkgDir:        pkgDir,
			HeaderComment: boilerplate,
			GeneratorsFunc: func(*generator.Context) []generator.Generator {
				gens := make([]generator.Generator, 0, len(reports)+1) // +1 for main_test.go
				versions := make([]string, 0, len(reports))
				for _, r := range reports {
					gens = append(gens, newCoverageTestGen(pkgDir, filePrefix+r.Version+"_test.go", []*report{r}, false, nil))
					versions = append(versions, r.Version)
				}
				gens = append(gens, newCoverageTestGen(pkgDir, filePrefix+"main_test.go", nil, true, versions))
				return gens
			}})
	}
	return out
}

// collectRules walks node's type tree and returns its declared FieldRules.
func collectRules(node *typeNode) fieldRules {
	if node == nil {
		return nil
	}
	rules := fieldRules{}
	seen := map[*typeNode]bool{}

	record := func(path string, fns []validators.FunctionGen) {
		for _, fn := range fns {
			recordRules(rules, path, fn, "")
		}
	}

	var walkNode func(*typeNode, string, bool, bool)
	var walkChild func(*childNode, string, bool, bool)
	walkNode = func(n *typeNode, path string, skipElem, skipKey bool) {
		if n == nil || seen[n] {
			return
		}
		seen[n] = true
		defer delete(seen, n)

		record(path, n.typeValidations.Functions)
		if n.valueType == nil {
			return
		}

		if n.typeValidations.OpaqueType {
			return
		}

		skipElem = skipElem || n.typeValidations.OpaqueValType
		skipKey = skipKey || n.typeValidations.OpaqueKeyType

		record(joinPath(path, "[*]"), n.typeValIterations.Functions)
		record(path, n.typeKeyIterations.Functions) // keys validate at parent path

		for _, fld := range n.fields {
			name := fld.jsonName
			if name == "" && path == "" {
				// In a root type, the generated code names an embedded
				// field after its type.
				name = fld.name
			}
			walkChild(fld, joinPath(path, name), false, false)
		}
		if n.elem != nil && !skipElem {
			walkChild(n.elem, joinPath(path, "[*]"), false, false)
		}
		if n.key != nil && !skipKey {
			walkChild(n.key, path, false, false)
		}
		if n.underlying != nil {
			walkChild(n.underlying, path, skipElem, skipKey)
		}
	}
	walkChild = func(c *childNode, path string, skipElem, skipKey bool) {
		if c == nil {
			return
		}
		record(path, c.fieldValidations.Functions)
		record(joinPath(path, "[*]"), c.fieldValIterations.Functions)
		record(path, c.fieldKeyIterations.Functions)

		if c.fieldValidations.OpaqueType {
			return
		}

		skipElem = skipElem || c.fieldValidations.OpaqueValType
		skipKey = skipKey || c.fieldValidations.OpaqueKeyType

		walkNode(c.node, path, skipElem, skipKey)
	}
	walkNode(node, "", false, false)
	return rules
}

// recordRules descends fg, accumulating Wrapper/MultiWrapperFunction
// PathFragments into suffix, and records (basePath+suffix, Rule) at each
// emitting leaf. A FunctionGen may declare multiple Emissions when the
// runtime emits errors of different types or at different path fragments
// from the same call (e.g. ValSliceUpdate with NoAddItem and NoRemoveItem).
func recordRules(rules fieldRules, basePath string, fg validators.FunctionGen, suffix string) {
	if len(fg.Emits) > 0 {
		for _, e := range fg.Emits {
			// The root fldPath is nil, so a ".name" fragment on an empty
			// basePath must not add a leading ".".
			path := strings.TrimPrefix(basePath+suffix+e.PathFragment, ".")
			rules[path] = append(rules[path], rule{
				ErrorType: string(e.Type),
				Origin:    e.Origin,
			})
		}
		return
	}
	for _, arg := range fg.Args {
		switch a := arg.(type) {
		case validators.WrapperFunction:
			recordRules(rules, basePath, a.Function, suffix+a.PathFragment)
		case validators.MultiWrapperFunction:
			for _, child := range a.Functions {
				recordRules(rules, basePath, child, suffix+a.PathFragment)
			}
		case validators.SliceLiteral:
			recordRules(rules, basePath, validators.FunctionGen{Args: a.Elements}, suffix)
		case validators.StructLiteral:
			var values []any
			for _, f := range a.Fields {
				values = append(values, f.Value)
			}
			recordRules(rules, basePath, validators.FunctionGen{Args: values}, suffix)
		}
	}
}

// joinPath joins seg onto base; empty seg is a no-op so inline-embedded
// struct fields (jsonName "") stay transparent.
func joinPath(base, seg string) string {
	if seg == "" {
		return base
	}
	if base == "" {
		return seg
	}
	if strings.HasPrefix(seg, "[") {
		return base + seg
	}
	return base + "." + seg
}

func collectDropFieldRules(node *typeNode, tagPrefix string) fieldDropRules {
	if node == nil || node.valueType == nil {
		return nil
	}
	rules := fieldDropRules{}
	seen := map[*typeNode]bool{}

	supported := supportedSubresourceTags(tagPrefix, node.valueType)
	sub, isSubresource := isSubresourceTag(tagPrefix, node.valueType)
	baseSubresource := "/"
	hasStatusSubresource := false
	if isSubresource {
		baseSubresource = sub
	} else {
		hasStatusSubresource = supported.Has("/status")
	}

	var walkNode func(*typeNode, string, string, bool)
	var walkChild func(*childNode, string, string, bool)

	walkNode = func(n *typeNode, path, subresource string, skipElem bool) {
		if n == nil || seen[n] || n.valueType == nil || n.typeValidations.OpaqueType {
			return
		}
		seen[n] = true
		defer delete(seen, n)

		skipElem = skipElem || n.typeValidations.OpaqueValType
		for _, fld := range n.fields {
			name := fld.jsonName
			if name == "" && path == "" {
				name = fld.name
			}
			fldSub := subresource
			if path == "" && hasStatusSubresource && fld.name == "Status" {
				fldSub = "/status"
			}
			walkChild(fld, joinPath(path, name), fldSub, skipElem)
		}
		if n.elem != nil && !skipElem {
			walkChild(n.elem, joinPath(path, "[*]"), subresource, false)
		}
		if n.underlying != nil {
			walkChild(n.underlying, path, subresource, skipElem)
		}
	}

	walkChild = func(c *childNode, path, subresource string, skipElem bool) {
		if c == nil {
			return
		}
		if c.fieldValidations.DropFieldGate != "" {
			rules[path] = append(rules[path], dropRule{
				Subresource: subresource,
				FeatureGate: c.fieldValidations.DropFieldGate,
			})
		}
		if c.fieldValidations.OpaqueType {
			return
		}
		skipElem = skipElem || c.fieldValidations.OpaqueValType
		walkNode(c.node, path, subresource, skipElem)
	}

	walkNode(node, "", baseSubresource, false)
	return rules
}

func collectFeatureGates(node *typeNode) []string {
	gates, _ := reachableFeatureGates(node, map[*typeNode]sets.Set[string]{}, map[*typeNode]bool{})
	if gates.Len() == 0 {
		return nil
	}
	return sets.List(gates)
}
