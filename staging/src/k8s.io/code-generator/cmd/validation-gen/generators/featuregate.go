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
	"fmt"
	"io"
	"slices"
	"strconv"
	"strings"

	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/code-generator/cmd/validation-gen/util"
	"k8s.io/gengo/v2/generator"
	"k8s.io/gengo/v2/namer"
	"k8s.io/gengo/v2/types"
	"k8s.io/klog/v2"
)

// genFeatureGateInUse produces a file with generated feature gate in-use detection functions.
type genFeatureGateInUse struct {
	generator.GoGenerator
	outputPackage     string
	inputPackage      string
	inputToOutputPkgs map[string][]string
	rootTypes         []*types.Type
	discovered        *typeDiscoverer
	imports           namer.ImportTracker
	schemeRegistry    types.Name
	emitRegisterFunc  bool
	featureGateCache  map[*typeNode]sets.Set[string]
}

// NewGenFeatureGateInUse creates a new generator for feature gate in-use detection.
func NewGenFeatureGateInUse(outputFilename, outputPackage, inputPackage string, rootTypes []*types.Type, discovered *typeDiscoverer, inputToOutputPkgs map[string][]string, schemeRegistry types.Name, emitRegisterFunc bool) *genFeatureGateInUse {
	return &genFeatureGateInUse{
		GoGenerator:       generator.GoGenerator{OutputFilename: outputFilename},
		outputPackage:     outputPackage,
		inputPackage:      inputPackage,
		inputToOutputPkgs: inputToOutputPkgs,
		rootTypes:         rootTypes,
		discovered:        discovered,
		imports:           generator.NewImportTrackerForPackage(outputPackage),
		schemeRegistry:    schemeRegistry,
		emitRegisterFunc:  emitRegisterFunc,
		featureGateCache:  map[*typeNode]sets.Set[string]{},
	}
}

func (g *genFeatureGateInUse) resolveInUseFunc(t *types.Type) types.Name {
	name := types.Name{
		Package: t.Name.Package,
		Name:    "InUse_" + t.Name.Name,
	}
	if name.Package == g.inputPackage {
		name.Package = g.outputPackage
	} else if candidates, ok := g.inputToOutputPkgs[name.Package]; ok {
		name.Package = nearestPkg(g.outputPackage, candidates)
	}
	return name
}

func (g *genFeatureGateInUse) Namers(_ *generator.Context) namer.NameSystems {
	return namer.NameSystems{
		"raw": namer.NewRawNamer(g.outputPackage, g.imports),
	}
}

func (g *genFeatureGateInUse) Imports(_ *generator.Context) (imports []string) {
	for _, line := range g.imports.ImportLines() {
		if line != g.outputPackage && !strings.HasSuffix(line, `"`+g.outputPackage+`"`) {
			imports = append(imports, line)
		}
	}
	return imports
}

func (g *genFeatureGateInUse) featureGateRoots() []*typeNode {
	var roots []*typeNode
	for _, rt := range g.rootTypes {
		if tn := g.discovered.typeNodes[rt]; tn != nil &&
			!tn.typeValidations.OpaqueType &&
			util.NativeType(tn.valueType).Kind == types.Struct &&
			g.gatesForNode(tn).Len() > 0 {
			roots = append(roots, tn)
		}
	}
	return roots
}

func (g *genFeatureGateInUse) hasFeatureGates(typesPkg *types.Package) bool {
	for _, t := range typesPkg.Types {
		if g.Filter(nil, t) {
			return true
		}
	}
	return false
}

// statusChild returns the Status field for a root type that supports the /status
// subresource. Status is only checked on /status updates so a status writer
// cannot enable a gated spec field.
func (g *genFeatureGateInUse) statusChild(tn *typeNode) *childNode {
	t := tn.valueType
	if _, isSubresource := isSubresourceTag(g.discovered.tagPrefix, t); isSubresource {
		return nil
	}
	if !supportedSubresourceTags(g.discovered.tagPrefix, t).Has("/status") {
		return nil
	}
	for _, ch := range tn.fields {
		if ch.name == "Status" {
			return ch
		}
	}
	return nil
}

func (g *genFeatureGateInUse) walkable(ch *childNode) bool {
	return ch.node != nil &&
		!ch.fieldValidations.OpaqueType && !ch.fieldValidations.OpaqueValType &&
		!ch.node.typeValidations.OpaqueType && !ch.node.typeValidations.OpaqueValType &&
		g.gatesForNode(ch.node).Len() > 0
}

func (g *genFeatureGateInUse) childHasGates(ch *childNode) bool {
	return len(ch.fieldValidations.FeatureGates) > 0 || g.walkable(ch)
}

func (g *genFeatureGateInUse) Init(c *generator.Context, w io.Writer) error {
	sw := generator.NewSnippetWriter(w, c, "$", "$")

	roots := g.featureGateRoots()
	if len(roots) == 0 || !g.emitRegisterFunc {
		return sw.Error()
	}

	scheme := c.Universe.Type(g.schemeRegistry)
	schemePtr := &types.Type{Kind: types.Pointer, Elem: scheme}

	sw.Do("func init() { localSchemeBuilder.Register(RegisterFeatureGate) }\n\n", nil)
	sw.Do("// RegisterFeatureGate adds feature-gate in-use detection support to the scheme.\n", nil)
	sw.Do("func RegisterFeatureGate(scheme $.scheme|raw$) error {\n", generator.Args{"scheme": schemePtr})
	for _, tn := range roots {
		t := tn.valueType
		ptrPrefix := "*"
		if util.IsNilableType(t) {
			ptrPrefix = ""
		}
		targs := generator.Args{
			"t":     t,
			"ptr":   ptrPrefix,
			"name":  t.Name.Name,
			"gates": quotedList(sets.List(g.gatesForNode(tn))),
		}
		sw.Do("scheme.AddFeatureGateInUseFunc(\n", nil)
		sw.Do("($.ptr$$.t|raw$)(nil),\n", targs)
		sw.Do("[]string{$.gates$},\n", targs)
		sw.Do("featureGatesInUse_$.name$,\n", targs)
		sw.Do(")\n", nil)
	}
	sw.Do("return nil\n}\n\n", nil)
	return sw.Error()
}

func (g *genFeatureGateInUse) Filter(_ *generator.Context, t *types.Type) bool {
	tn := g.discovered.typeNodes[t]
	if tn == nil || tn.typeValidations.OpaqueType || g.gatesForNode(tn).Len() == 0 {
		return false
	}
	if util.NativeType(tn.valueType).Kind != types.Struct {
		return false
	}
	return slices.Contains(g.rootTypes, t) || tn.referenced
}

func (g *genFeatureGateInUse) GenerateType(c *generator.Context, t *types.Type, w io.Writer) error {
	sw := generator.NewSnippetWriter(w, c, "$", "$")
	tn := g.discovered.typeNodes[t]

	if tn.valueType.Kind == types.Alias && tn.underlying != nil && tn.underlying.node != nil {
		underlyingType := tn.underlying.node.valueType
		underlyingFn := c.Universe.Function(g.resolveInUseFunc(underlyingType))
		sw.Do("func InUse_$.name$(obj *$.t|raw$, inUse []string) []string {\n",
			generator.Args{"name": t.Name.Name, "t": t})
		sw.Do("if obj == nil {\nreturn inUse\n}\n", nil)
		sw.Do("return $.fn|raw$((*$.u|raw$)(obj), inUse)\n",
			generator.Args{"fn": underlyingFn, "u": underlyingType})
		sw.Do("}\n\n", nil)
	} else {
		g.emitInUse(c, tn, sw)
	}

	if slices.Contains(g.rootTypes, t) {
		g.emitRootEntryPoint(c, tn, sw)
	}
	return sw.Error()
}

func (g *genFeatureGateInUse) emitRootEntryPoint(c *generator.Context, tn *typeNode, sw *generator.SnippetWriter) {
	t := tn.valueType
	opType := c.Universe.Type(types.Name{Package: operationPkg, Name: "Operation"})
	safeCast := c.Universe.Function(types.Name{Package: safePkg, Name: "Cast"})
	args := generator.Args{
		"t":        t,
		"name":     t.Name.Name,
		"op":       opType,
		"safeCast": safeCast,
	}

	status := g.statusChild(tn)
	if status == nil || !g.childHasGates(status) {
		sw.Do("func featureGatesInUse_$.name$(op $.op|raw$, oldObject interface{}) []string {\n", args)
		sw.Do("obj := $.safeCast|raw$[*$.t|raw$](oldObject)\n", args)
		sw.Do("return InUse_$.name$(obj, nil)\n}\n\n", args)
		return
	}

	sw.Do("func featureGatesInUse_$.name$(op $.op|raw$, oldObject interface{}) []string {\n", args)
	sw.Do("obj := $.safeCast|raw$[*$.t|raw$](oldObject)\n", args)
	sw.Do("if obj == nil {\nreturn nil\n}\n", nil)
	sw.Do("if op.Request.SubresourcePath() == \"/status\" {\n", nil)
	sw.Do("return InUse_$.name$(obj, nil)\n}\n", args)
	hasNonStatus := false
	for _, ch := range tn.fields {
		if ch != status && g.childHasGates(ch) {
			hasNonStatus = true
			break
		}
	}
	if !hasNonStatus {
		sw.Do("return nil\n}\n\n", nil)
		return
	}
	sw.Do("var inUse []string\n", nil)
	for _, ch := range tn.fields {
		if ch != status {
			g.emitInUseChild(c, t, ch, sw)
		}
	}
	sw.Do("return inUse\n}\n\n", nil)
}

func (g *genFeatureGateInUse) emitInUse(c *generator.Context, tn *typeNode, sw *generator.SnippetWriter) {
	t := tn.valueType
	sw.Do("func InUse_$.name$(obj *$.t|raw$, inUse []string) []string {\n", generator.Args{"name": t.Name.Name, "t": t})
	sw.Do("if obj == nil {\nreturn inUse\n}\n", nil)
	for _, ch := range tn.fields {
		g.emitInUseChild(c, t, ch, sw)
	}
	sw.Do("return inUse\n}\n\n", nil)
}

func (g *genFeatureGateInUse) emitInUseChild(c *generator.Context, t *types.Type, ch *childNode, sw *generator.SnippetWriter) {
	if len(ch.fieldValidations.FeatureGates) > 0 {
		g.emitInUseLeaf(c, t, ch, ch.fieldValidations.FeatureGates, sw)
	}
	if g.walkable(ch) {
		g.emitRecurseInUse(c, "obj."+ch.name, ch.childType, ch.node, sw, 0)
	}
}

func (g *genFeatureGateInUse) emitInUseLeaf(c *generator.Context, t *types.Type, ch *childNode, gates []string, sw *generator.SnippetWriter) {
	nt := util.NativeType(ch.childType)
	var cond string
	switch nt.Kind {
	case types.Pointer:
		cond = fmt.Sprintf("obj.%s != nil", ch.name)
	case types.Slice, types.Map:
		cond = fmt.Sprintf("len(obj.%s) > 0", ch.name)
	case types.Builtin:
		switch nt.Name.Name {
		case "bool":
			cond = fmt.Sprintf("obj.%s", ch.name)
		case "string":
			cond = fmt.Sprintf(`obj.%s != ""`, ch.name)
		default:
			cond = fmt.Sprintf("obj.%s != 0", ch.name)
		}
	default:
		klog.Fatalf("featuregate-gen: %s.%s: +k8s:featureGate is not supported on fields of kind %s (supported: pointer, slice, map, builtin)", t.Name.Name, ch.name, nt.Kind)
	}

	contains := c.Universe.Function(types.Name{Package: "slices", Name: "Contains"})
	sw.Do("if $.cond$ {\n", generator.Args{"cond": cond})
	for _, gate := range gates {
		sw.Do("if !$.contains|raw$(inUse, $.q$) {\ninUse = append(inUse, $.q$)\n}\n",
			generator.Args{"contains": contains, "q": strconv.Quote(gate)})
	}
	sw.Do("}\n", nil)
}

func (g *genFeatureGateInUse) emitRecurseInUse(c *generator.Context, expr string, t *types.Type, tn *typeNode, sw *generator.SnippetWriter, depth int) {
	if tn == nil || tn.typeValidations.OpaqueType || g.gatesForNode(tn).Len() == 0 {
		return
	}
	nt := util.NativeType(t)
	switch nt.Kind {
	case types.Struct:
		fn := c.Universe.Function(g.resolveInUseFunc(tn.valueType))
		sw.Do("inUse = $.fn|raw$(&$.expr$, inUse)\n", generator.Args{"fn": fn, "expr": expr})
	case types.Pointer:
		if nt.Elem.Kind == types.Struct {
			fn := c.Universe.Function(g.resolveInUseFunc(tn.valueType))
			sw.Do("if $.expr$ != nil {\ninUse = $.fn|raw$($.expr$, inUse)\n}\n", generator.Args{"fn": fn, "expr": expr})
		} else {
			sw.Do("if $.expr$ != nil {\n", generator.Args{"expr": expr})
			g.emitRecurseInUse(c, "*"+expr, t.Elem, tn, sw, depth+1)
			sw.Do("}\n", nil)
		}
	case types.Slice, types.Array:
		if tn.typeValidations.OpaqueValType {
			return
		}
		elemNode := tn.resolveElemNode()
		if elemNode == nil || g.gatesForNode(elemNode).Len() == 0 {
			return
		}
		idx := fmt.Sprintf("i%d", depth)
		if depth == 0 {
			idx = "i"
		}
		elemExpr := fmt.Sprintf("%s[%s]", expr, idx)
		sw.Do("for $.idx$ := range $.expr$ {\n", generator.Args{"idx": idx, "expr": expr})
		g.emitRecurseInUse(c, elemExpr, nt.Elem, elemNode, sw, depth+1)
		sw.Do("}\n", nil)
	case types.Map:
		if tn.typeValidations.OpaqueValType {
			return
		}
		elemNode := tn.resolveElemNode()
		if elemNode == nil || g.gatesForNode(elemNode).Len() == 0 {
			return
		}
		valVar := fmt.Sprintf("v%d", depth)
		if depth == 0 {
			valVar = "v"
		}
		elemType := nt.Elem
		sw.Do("for _, $.v$ := range $.expr$ {\n", generator.Args{"v": valVar, "expr": expr})
		g.emitRecurseInUse(c, valVar, elemType, elemNode, sw, depth+1)
		sw.Do("}\n", nil)
	}
}

func (g *genFeatureGateInUse) gatesForNode(tn *typeNode) sets.Set[string] {
	gates, _ := reachableFeatureGates(tn, g.featureGateCache, map[*typeNode]bool{})
	return gates
}

// reachableFeatureGates returns all +k8s:featureGate names reachable from tn.
// The returned boolean is true if traversal detected a cycle and halted.
func reachableFeatureGates(tn *typeNode, cache map[*typeNode]sets.Set[string], stack map[*typeNode]bool) (sets.Set[string], bool) {
	if tn == nil || tn.typeValidations.OpaqueType {
		return sets.New[string](), false
	}
	if cached, ok := cache[tn]; ok {
		return cached, false
	}
	if stack[tn] {
		return sets.New[string](), true
	}
	stack[tn] = true
	defer delete(stack, tn)

	result := sets.New[string]()
	cycleBroken := false
	mergeChild := func(child *typeNode) {
		gates, cb := reachableFeatureGates(child, cache, stack)
		result.Insert(gates.UnsortedList()...)
		cycleBroken = cycleBroken || cb
	}
	switch tn.valueType.Kind {
	case types.Struct:
		for _, ch := range tn.fields {
			if len(ch.fieldValidations.FeatureGates) > 0 {
				result.Insert(ch.fieldValidations.FeatureGates...)
			}
			if !ch.fieldValidations.OpaqueType && !ch.fieldValidations.OpaqueValType {
				mergeChild(ch.node)
			}
		}
	case types.Slice, types.Array, types.Map:
		if !tn.typeValidations.OpaqueValType {
			mergeChild(tn.resolveElemNode())
		}
	case types.Alias:
		if tn.underlying != nil && !tn.typeValidations.OpaqueValType {
			mergeChild(tn.underlying.node)
		}
	}
	if !cycleBroken {
		cache[tn] = result
	}
	return result, cycleBroken
}

func quotedList(items []string) string {
	quoted := make([]string, len(items))
	for i, item := range items {
		quoted[i] = strconv.Quote(item)
	}
	return strings.Join(quoted, ", ")
}
