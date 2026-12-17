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

// genDropFields produces a file with generated field-dropping functions for
// +k8s:dropField tags. Callers must populate op.InUse before calling the
// generated functions.
type genDropFields struct {
	generator.GoGenerator
	outputPackage     string
	inputPackage      string
	inputToOutputPkgs map[string][]string
	rootTypes         []*types.Type
	discovered        *typeDiscoverer
	imports           namer.ImportTracker
	schemeRegistry    types.Name
	emitRegisterFunc  bool
	tagPrefix         string
	optionsCache      map[*typeNode]sets.Set[string]
}

func NewGenDropFields(outputFilename, outputPackage, inputPackage string, rootTypes []*types.Type, discovered *typeDiscoverer, inputToOutputPkgs map[string][]string, schemeRegistry types.Name, emitRegisterFunc bool, tagPrefix string) *genDropFields {
	return &genDropFields{
		GoGenerator:       generator.GoGenerator{OutputFilename: outputFilename},
		outputPackage:     outputPackage,
		inputPackage:      inputPackage,
		inputToOutputPkgs: inputToOutputPkgs,
		rootTypes:         rootTypes,
		discovered:        discovered,
		imports:           generator.NewImportTrackerForPackage(outputPackage),
		schemeRegistry:    schemeRegistry,
		emitRegisterFunc:  emitRegisterFunc,
		tagPrefix:         tagPrefix,
		optionsCache:      map[*typeNode]sets.Set[string]{},
	}
}

func (g *genDropFields) resolveDropFunc(t *types.Type) types.Name {
	name := types.Name{
		Package: t.Name.Package,
		Name:    "DropDisabledFields_" + t.Name.Name,
	}
	if name.Package == g.inputPackage {
		name.Package = g.outputPackage
	} else if candidates, ok := g.inputToOutputPkgs[name.Package]; ok {
		name.Package = nearestPkg(g.outputPackage, candidates)
	}
	return name
}

func (g *genDropFields) Namers(_ *generator.Context) namer.NameSystems {
	return namer.NameSystems{
		"raw": namer.NewRawNamer(g.outputPackage, g.imports),
	}
}

func (g *genDropFields) Imports(_ *generator.Context) (imports []string) {
	for _, line := range g.imports.ImportLines() {
		if line != g.outputPackage && !strings.HasSuffix(line, `"`+g.outputPackage+`"`) {
			imports = append(imports, line)
		}
	}
	return imports
}

func (g *genDropFields) dropFieldRoots() []*typeNode {
	var roots []*typeNode
	for _, rt := range g.rootTypes {
		if tn := g.discovered.typeNodes[rt]; tn != nil && !tn.typeValidations.OpaqueType && g.optionsForNode(tn).Len() > 0 {
			roots = append(roots, tn)
		}
	}
	return roots
}

// hasDropFields includes non-root types because other packages may call them.
func (g *genDropFields) hasDropFields() bool {
	for t := range g.discovered.typeNodes {
		if t.Name.Package == g.inputPackage && g.Filter(nil, t) {
			return true
		}
	}
	return false
}

func (g *genDropFields) Init(c *generator.Context, w io.Writer) error {
	sw := generator.NewSnippetWriter(w, c, "$", "$")
	opType := c.Universe.Type(types.Name{Package: operationPkg, Name: "Operation"})

	if roots := g.dropFieldRoots(); len(roots) > 0 && g.emitRegisterFunc {
		scheme := c.Universe.Type(g.schemeRegistry)
		schemePtr := &types.Type{Kind: types.Pointer, Elem: scheme}

		sw.Do("func init() { localSchemeBuilder.Register(RegisterDropFields) }\n\n", nil)
		sw.Do("// RegisterDropFields adds declarative field-dropping support to the scheme.\n", nil)
		sw.Do("func RegisterDropFields(scheme $.scheme|raw$) error {\n", generator.Args{"scheme": schemePtr})
		for _, tn := range roots {
			t := tn.valueType
			ptrPrefix := "*"
			if util.IsNilableType(t) {
				ptrPrefix = ""
			}
			targs := generator.Args{
				"t":       t,
				"ptr":     ptrPrefix,
				"name":    t.Name.Name,
				"op":      opType,
				"options": quotedList(sets.List(g.optionsForNode(tn))),
			}
			sw.Do("scheme.AddDropFieldFuncs(\n", nil)
			sw.Do("($.ptr$$.t|raw$)(nil),\n", targs)
			sw.Do("[]string{$.options$},\n", targs)
			sw.Do("func(op $.op|raw$, object interface{}) bool {\n", targs)
			sw.Do("return DropDisabledFields_$.name$(op, object.($.ptr$$.t|raw$))\n", targs)
			sw.Do("},\n", nil)
			sw.Do(")\n", nil)
		}
		sw.Do("return nil\n}\n\n", nil)
	}

	sw.Do("func dropGateNotInUse(op $.op|raw$, gate string) bool {\n", generator.Args{"op": opType})
	sw.Do("inUse, defined := op.HasInUse(gate)\n", nil)
	sw.Do("return defined && !inUse\n", nil)
	sw.Do("}\n\n", nil)
	return sw.Error()
}

func (g *genDropFields) Filter(_ *generator.Context, t *types.Type) bool {
	tn := g.discovered.typeNodes[t]
	if tn == nil || tn.typeValidations.OpaqueType || g.optionsForNode(tn).Len() == 0 {
		return false
	}
	if util.NativeType(tn.valueType).Kind != types.Struct {
		return false
	}
	return slices.Contains(g.rootTypes, t) || tn.referenced
}

func (g *genDropFields) GenerateType(c *generator.Context, t *types.Type, w io.Writer) error {
	sw := generator.NewSnippetWriter(w, c, "$", "$")
	tn := g.discovered.typeNodes[t]
	opType := c.Universe.Type(types.Name{Package: operationPkg, Name: "Operation"})

	if tn.valueType.Kind == types.Alias && tn.underlying != nil && tn.underlying.node != nil {
		underlyingType := tn.underlying.node.valueType
		underlyingFn := c.Universe.Function(g.resolveDropFunc(underlyingType))
		sw.Do("func DropDisabledFields_$.name$(op $.op|raw$, obj *$.t|raw$) bool {\n",
			generator.Args{"name": t.Name.Name, "op": opType, "t": t})
		sw.Do("return $.fn|raw$(op, (*$.u|raw$)(obj))\n",
			generator.Args{"fn": underlyingFn, "u": underlyingType})
		sw.Do("}\n\n", nil)
		return sw.Error()
	}

	g.emitDropFunc(c, tn, opType, sw)
	return sw.Error()
}

func (g *genDropFields) walkable(ch *childNode) bool {
	return ch.node != nil &&
		!ch.fieldValidations.OpaqueType && !ch.fieldValidations.OpaqueValType &&
		!ch.node.typeValidations.OpaqueType && !ch.node.typeValidations.OpaqueValType &&
		g.optionsForNode(ch.node).Len() > 0
}

func (g *genDropFields) emitDropFunc(c *generator.Context, tn *typeNode, opType *types.Type, sw *generator.SnippetWriter) {
	t := tn.valueType
	sw.Do("func DropDisabledFields_$.name$(op $.op|raw$, obj *$.t|raw$) bool {\n", generator.Args{"name": t.Name.Name, "op": opType, "t": t})
	sw.Do("if obj == nil {\nreturn false\n}\n", nil)
	sw.Do("dropped := false\n", nil)
	for _, ch := range tn.fields {
		if ch.fieldValidations.DropFieldGate != "" {
			g.emitDropLeaf(t, ch, sw)
		}
		if g.walkable(ch) {
			g.emitRecurseDrop(c, t, ch, "obj."+ch.name, ch.childType, ch.node, sw, 0, "")
		}
	}
	sw.Do("return dropped\n}\n\n", nil)
}

func (g *genDropFields) emitDropLeaf(t *types.Type, ch *childNode, sw *generator.SnippetWriter) {
	nt := util.NativeType(ch.childType)
	var set, zero string
	switch nt.Kind {
	case types.Pointer:
		set = fmt.Sprintf("obj.%s != nil", ch.name)
		zero = "nil"
	case types.Slice, types.Map:
		set = fmt.Sprintf("len(obj.%s) > 0", ch.name)
		zero = "nil"
	case types.Builtin:
		zero = builtinZeroLiteral(nt)
		if nt.Name.Name == "bool" {
			set = "obj." + ch.name
		} else {
			set = fmt.Sprintf("obj.%s != %s", ch.name, zero)
		}
	default:
		klog.Fatalf("dropfield-gen: %s.%s: +%sdropField is not supported on fields of kind %s (supported: pointer, slice, map, builtin)", t.Name.Name, ch.name, g.tagPrefix, nt.Kind)
	}
	sw.Do("if $.set$ && dropGateNotInUse(op, $.gate$) {\nobj.$.f$ = $.zero$\ndropped = true\n}\n",
		generator.Args{"set": set, "gate": strconv.Quote(ch.fieldValidations.DropFieldGate), "f": ch.name, "zero": zero})
}

// emitRecurseDrop walks expr and emits drop checks for nested fields.
func (g *genDropFields) emitRecurseDrop(c *generator.Context, parent *types.Type, ch *childNode, expr string, t *types.Type, tn *typeNode, sw *generator.SnippetWriter, depth int, writeBack string) {
	if tn == nil || tn.typeValidations.OpaqueType || g.optionsForNode(tn).Len() == 0 {
		return
	}
	nt := util.NativeType(t)
	switch nt.Kind {
	case types.Struct:
		fn := c.Universe.Function(g.resolveDropFunc(tn.valueType))
		sw.Do("if $.fn|raw$(op, &$.expr$) {\n", generator.Args{"fn": fn, "expr": expr})
		if writeBack != "" {
			sw.Do("$.wb$\n", generator.Args{"wb": writeBack})
		}
		sw.Do("dropped = true\n}\n", nil)
	case types.Pointer:
		if util.NativeType(nt.Elem).Kind == types.Struct {
			fn := c.Universe.Function(g.resolveDropFunc(tn.valueType))
			sw.Do("if $.expr$ != nil {\nif $.fn|raw$(op, $.expr$) {\ndropped = true\n}\n}\n", generator.Args{"fn": fn, "expr": expr})
		} else {
			sw.Do("if $.expr$ != nil {\n", generator.Args{"expr": expr})
			g.emitRecurseDrop(c, parent, ch, "(*"+expr+")", t.Elem, tn, sw, depth+1, "")
			sw.Do("}\n", nil)
		}
	case types.Slice, types.Array:
		elemNode := tn.resolveElemNode()
		if elemNode == nil {
			klog.Fatalf("dropfield-gen: %s.%s: cannot resolve the element type of %s", parent.Name.Name, ch.name, t)
		}
		if g.optionsForNode(elemNode).Len() == 0 {
			return
		}
		idx := fmt.Sprintf("i%d", depth)
		if depth == 0 {
			idx = "i"
		}
		sw.Do("for $.idx$ := range $.expr$ {\n", generator.Args{"idx": idx, "expr": expr})
		g.emitRecurseDrop(c, parent, ch, fmt.Sprintf("%s[%s]", expr, idx), nt.Elem, elemNode, sw, depth+1, "")
		sw.Do("}\n", nil)
	case types.Map:
		elemNode := tn.resolveElemNode()
		if elemNode == nil {
			klog.Fatalf("dropfield-gen: %s.%s: cannot resolve the value type of %s", parent.Name.Name, ch.name, t)
		}
		if g.optionsForNode(elemNode).Len() == 0 {
			return
		}
		key, val := fmt.Sprintf("k%d", depth), fmt.Sprintf("v%d", depth)
		if depth == 0 {
			key, val = "k", "v"
		}
		if util.NativeType(nt.Elem).Kind != types.Struct {
			key = "_"
		}
		sw.Do("for $.k$, $.v$ := range $.expr$ {\n", generator.Args{"k": key, "v": val, "expr": expr})
		g.emitRecurseDrop(c, parent, ch, val, nt.Elem, elemNode, sw, depth+1, fmt.Sprintf("%s[%s] = %s", expr, key, val))
		sw.Do("}\n", nil)
	default:
		klog.Fatalf("dropfield-gen: %s.%s: cannot recurse into fields of kind %s", parent.Name.Name, ch.name, nt.Kind)
	}
}

func (g *genDropFields) optionsForNode(tn *typeNode) sets.Set[string] {
	opts, _ := g.optionsForNodeRec(tn, map[*typeNode]bool{})
	return opts
}

// optionsForNodeRec returns all option names reachable from tn. Similar to
// reachableFeatureGates, it does not cache partial results if it finds a cycle
// and halts.
func (g *genDropFields) optionsForNodeRec(tn *typeNode, stack map[*typeNode]bool) (sets.Set[string], bool) {
	if tn == nil || tn.typeValidations.OpaqueType {
		return sets.New[string](), false
	}
	if cached, ok := g.optionsCache[tn]; ok {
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
		opts, cb := g.optionsForNodeRec(child, stack)
		result.Insert(opts.UnsortedList()...)
		cycleBroken = cycleBroken || cb
	}
	switch tn.valueType.Kind {
	case types.Struct:
		for _, ch := range tn.fields {
			if ch.fieldValidations.DropFieldGate != "" {
				result.Insert(ch.fieldValidations.DropFieldGate)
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
		g.optionsCache[tn] = result
	}
	return result, cycleBroken
}

func builtinZeroLiteral(nt *types.Type) string {
	switch nt.Name.Name {
	case "bool":
		return "false"
	case "string":
		return `""`
	default:
		return "0"
	}
}
