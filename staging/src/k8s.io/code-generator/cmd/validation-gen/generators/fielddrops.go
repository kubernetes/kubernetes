/*
Copyright 2026 The Kubernetes Authors.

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
	"k8s.io/apimachinery/pkg/util/validation/field"
	"k8s.io/code-generator/cmd/validation-gen/util"
	"k8s.io/code-generator/cmd/validation-gen/validators"
	"k8s.io/gengo/v2/generator"
	"k8s.io/gengo/v2/namer"
	"k8s.io/gengo/v2/types"
	"k8s.io/klog/v2"
)

// genDropFields generates +k8s:dropField support into a per-package file
// and registers it with the scheme. Generated code checks op.HasOption and
// clears fields unless already set in oldObj, with no feature-package import.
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
		if tn := g.discovered.typeNodes[rt]; tn != nil && g.optionsForNode(tn).Len() > 0 {
			roots = append(roots, tn)
		}
	}
	return roots
}

// hasDropFields reports whether any root type has a +k8s:dropField field.
func (g *genDropFields) hasDropFields() bool {
	return len(g.dropFieldRoots()) > 0
}

// Init emits RegisterDropFields to register each root's options and drop function.
func (g *genDropFields) Init(c *generator.Context, w io.Writer) error {
	sw := generator.NewSnippetWriter(w, c, "$", "$")

	roots := g.dropFieldRoots()
	if len(roots) == 0 {
		return sw.Error()
	}

	opType := c.Universe.Type(types.Name{Package: operationPkg, Name: "Operation"})

	if g.emitRegisterFunc {
		scheme := c.Universe.Type(g.schemeRegistry)
		schemePtr := &types.Type{Kind: types.Pointer, Elem: scheme}
		safeCast := c.Universe.Function(types.Name{Package: safePkg, Name: "Cast"})

		sw.Do("func init() { localSchemeBuilder.Register(RegisterDropFields) }\n\n", nil)
		sw.Do("// RegisterDropFields adds declarative field-dropping support to the scheme.\n", nil)
		sw.Do("func RegisterDropFields(scheme $.scheme|raw$) error {\n", generator.Args{"scheme": schemePtr})
		for _, tn := range roots {
			t := tn.valueType
			supported, isSubresource := g.supportedSubresources(t)
			specFields, statusFields := partitionRootFields(tn, supported, isSubresource)
			hasSpec := g.optionsViaFields(specFields, nil).Len() > 0
			hasStatus := g.optionsViaFields(statusFields, nil).Len() > 0
			gates := sets.List(g.optionsForNode(tn))

			var specPaths []string
			if isSubresource {
				specPaths = supported.UnsortedList()
			} else {
				for p := range supported {
					if p != "/status" {
						specPaths = append(specPaths, p)
					}
				}
			}
			slices.Sort(specPaths)

			ptrPrefix := "*"
			if util.IsNilableType(t) {
				ptrPrefix = ""
			}

			targs := generator.Args{
				"t":         t,
				"ptr":       ptrPrefix,
				"name":      t.Name.Name,
				"op":        opType,
				"safeCast":  safeCast,
				"gates":     quotedList(gates),
				"specCases": quotedList(specPaths),
			}

			sw.Do("scheme.AddDropFieldFuncs(\n", nil)
			sw.Do("($.ptr$$.t|raw$)(nil),\n", targs)
			sw.Do("[]string{$.gates$},\n", targs)
			sw.Do("func(op $.op|raw$, object, oldObject interface{}) {\n", targs)
			sw.Do("obj := object.($.ptr$$.t|raw$)\n", targs)
			sw.Do("oldObj := $.safeCast|raw$[$.ptr$$.t|raw$](oldObject)\n", targs)
			sw.Do("switch op.Request.SubresourcePath() {\n", nil)
			if hasSpec && len(specPaths) > 0 {
				sw.Do("case $.specCases$:\nDropDisabledFields_$.name$(op, obj, oldObj)\n", targs)
			}
			if !isSubresource && supported.Has("/status") && hasStatus {
				sw.Do("case \"/status\":\nDropDisabledStatusFields_$.name$(op, obj, oldObj)\n", targs)
			}
			sw.Do("}\n},\n", nil)
			sw.Do(")\n", nil)
		}
		sw.Do("return nil\n}\n\n", nil)
	}

	sw.Do("func dropOptionMatches(op $.op|raw$, option string, wantEnabled bool) bool {\n", generator.Args{"op": opType})
	sw.Do("on, defined := op.HasOption(option)\n", nil)
	sw.Do("return defined && on == wantEnabled\n", nil)
	sw.Do("}\n\n", nil)
	return sw.Error()
}

func (g *genDropFields) Filter(_ *generator.Context, t *types.Type) bool {
	tn := g.discovered.typeNodes[t]
	if tn == nil || tn.typeValidations.OpaqueType || g.optionsForNode(tn).Len() == 0 {
		return false
	}
	if tn.valueType.Kind != types.Struct && tn.valueType.Kind != types.Alias {
		return false
	}
	return slices.Contains(g.rootTypes, t) || tn.referenced
}

func (g *genDropFields) GenerateType(c *generator.Context, t *types.Type, w io.Writer) error {
	sw := generator.NewSnippetWriter(w, c, "$", "$")
	tn := g.discovered.typeNodes[t]
	opType := c.Universe.Type(types.Name{Package: operationPkg, Name: "Operation"})

	if tn.valueType.Kind == types.Alias && tn.underlying != nil {
		underlyingType := tn.underlying.node.valueType
		underlyingFn := c.Universe.Function(g.resolveDropFunc(underlyingType))
		sw.Do("func DropDisabledFields_$.name$(op $.op|raw$, obj, oldObj *$.t|raw$) {\n",
			generator.Args{"name": t.Name.Name, "op": opType, "t": t})
		sw.Do("$.fn|raw$(op, (*$.u|raw$)(obj), (*$.u|raw$)(oldObj))\n",
			generator.Args{"fn": underlyingFn, "u": underlyingType})
		sw.Do("}\n\n", nil)
		return sw.Error()
	}

	if slices.Contains(g.rootTypes, t) {
		supported, isSubresource := g.supportedSubresources(t)
		specFields, statusFields := partitionRootFields(tn, supported, isSubresource)
		if g.optionsViaFields(specFields, nil).Len() > 0 {
			g.emitDropFunc(c, tn, "DropDisabledFields_"+t.Name.Name, specFields, opType, sw)
		}
		if g.optionsViaFields(statusFields, nil).Len() > 0 {
			g.emitDropFunc(c, tn, "DropDisabledStatusFields_"+t.Name.Name, statusFields, opType, sw)
		}
		return sw.Error()
	}

	g.emitDropFunc(c, tn, "DropDisabledFields_"+t.Name.Name, tn.fields, opType, sw)
	return sw.Error()
}

func (g *genDropFields) emitDropFunc(c *generator.Context, tn *typeNode, funcName string, fields []*childNode, opType *types.Type, sw *generator.SnippetWriter) {
	t := tn.valueType
	sw.Do("func $.fn$(op $.op|raw$, obj, oldObj *$.t|raw$) {\n", generator.Args{"fn": funcName, "op": opType, "t": t})
	sw.Do("if obj == nil {\nreturn\n}\n", nil)
	for _, ch := range fields {
		if len(ch.fieldValidations.DropFieldRules) > 0 {
			g.emitDropLeaf(t, ch, sw)
		}
		if ch.node != nil && !ch.fieldValidations.OpaqueType && !ch.fieldValidations.OpaqueValType && !ch.node.typeValidations.OpaqueType && g.optionsForNode(ch.node).Len() > 0 {
			g.emitRecurseDrop(c, t, ch, sw)
		}
	}
	sw.Do("}\n\n", nil)
}

func (g *genDropFields) emitDropLeaf(t *types.Type, ch *childNode, sw *generator.SnippetWriter) {
	cond := dropRulesConditionExpr(ch.fieldValidations.DropFieldRules)
	nt := util.NativeType(ch.childType)
	switch nt.Kind {
	case types.Pointer:
		sw.Do("if ($.cond$) && (oldObj == nil || oldObj.$.f$ == nil) {\nobj.$.f$ = nil\n}\n",
			generator.Args{"cond": cond, "f": ch.name})
	case types.Slice, types.Map:
		sw.Do("if ($.cond$) && (oldObj == nil || len(oldObj.$.f$) == 0) {\nobj.$.f$ = nil\n}\n",
			generator.Args{"cond": cond, "f": ch.name})
	case types.Builtin:
		if nt.Name.Name == "bool" {
			sw.Do("if ($.cond$) && (oldObj == nil || !oldObj.$.f$) {\nobj.$.f$ = false\n}\n",
				generator.Args{"cond": cond, "f": ch.name})
		} else {
			sw.Do("if ($.cond$) && (oldObj == nil || oldObj.$.f$ == $.zero$) {\nobj.$.f$ = $.zero$\n}\n",
				generator.Args{"cond": cond, "f": ch.name, "zero": builtinZeroLiteral(nt)})
		}
	default:
		klog.Fatalf("dropfield-gen: %s.%s: dropField is not supported on fields of kind %s (supported: pointer/slice/map/builtin)", t.Name.Name, ch.name, ch.childType.Kind)
	}
}

func (g *genDropFields) emitRecurseDrop(c *generator.Context, t *types.Type, ch *childNode, sw *generator.SnippetWriter) {
	nt := util.NativeType(ch.childType)
	switch nt.Kind {
	case types.Struct:
		elem := ch.node.valueType
		fn := c.Universe.Function(g.resolveDropFunc(elem))
		sw.Do("{\nvar oldField *$.elem|raw$\nif oldObj != nil {\noldField = &oldObj.$.f$\n}\n$.fn|raw$(op, &obj.$.f$, oldField)\n}\n",
			generator.Args{"elem": elem, "fn": fn, "f": ch.name})
	case types.Pointer:
		elem := ch.node.valueType
		fn := c.Universe.Function(g.resolveDropFunc(elem))
		sw.Do("if obj.$.f$ != nil {\nvar oldField *$.elem|raw$\nif oldObj != nil {\noldField = oldObj.$.f$\n}\n$.fn|raw$(op, obj.$.f$, oldField)\n}\n",
			generator.Args{"elem": elem, "fn": fn, "f": ch.name})
	case types.Slice:
		elemNode := ch.node.resolveElemNode()
		if elemNode == nil {
			klog.Fatalf("dropfield-gen: %s.%s: cannot resolve slice element type", t.Name.Name, ch.name)
		}
		elem := elemNode.valueType
		fn := c.Universe.Function(g.resolveDropFunc(elem))
		childName := ch.name
		if ch.jsonName != "" {
			childName = ch.jsonName
		}
		fldPath := field.NewPath(t.Name.String()).Child(childName).String()
		keyMembers := validators.ListMapKeyMembers(fldPath, ch.childType)
		semantic := validators.ListSemantic(fldPath, ch.childType)
		isPtrElem := util.NativeType(nt.Elem).Kind == types.Pointer
		if len(keyMembers) > 0 {
			matchExpr := listMapKeyMatchExpr(keyMembers, ch.name)
			if isPtrElem {
				sw.Do("for i := range obj.$.f$ {\nif obj.$.f$[i] != nil {\nvar oldElem *$.elem|raw$\nif oldObj != nil {\nfor j := range oldObj.$.f$ {\nif oldObj.$.f$[j] != nil && $.match$ {\noldElem = oldObj.$.f$[j]\nbreak\n}\n}\n}\n$.fn|raw$(op, obj.$.f$[i], oldElem)\n}\n}\n",
					generator.Args{"elem": elem, "fn": fn, "f": ch.name, "match": matchExpr})
			} else {
				sw.Do("for i := range obj.$.f$ {\nvar oldElem *$.elem|raw$\nif oldObj != nil {\nfor j := range oldObj.$.f$ {\nif $.match$ {\noldElem = &oldObj.$.f$[j]\nbreak\n}\n}\n}\n$.fn|raw$(op, &obj.$.f$[i], oldElem)\n}\n",
					generator.Args{"elem": elem, "fn": fn, "f": ch.name, "match": matchExpr})
			}
		} else if semantic == "set" {
			deepEqual := c.Universe.Function(types.Name{Package: "k8s.io/apimachinery/pkg/api/validate", Name: "SemanticDeepEqual"})
			if isPtrElem {
				sw.Do("for i := range obj.$.f$ {\nif obj.$.f$[i] != nil {\nvar oldElem *$.elem|raw$\nif oldObj != nil {\nfor j := range oldObj.$.f$ {\nif oldObj.$.f$[j] != nil && $.eq|raw$(obj.$.f$[i], oldObj.$.f$[j]) {\noldElem = oldObj.$.f$[j]\nbreak\n}\n}\n}\n$.fn|raw$(op, obj.$.f$[i], oldElem)\n}\n}\n",
					generator.Args{"elem": elem, "fn": fn, "f": ch.name, "eq": deepEqual})
			} else {
				sw.Do("for i := range obj.$.f$ {\nvar oldElem *$.elem|raw$\nif oldObj != nil {\nfor j := range oldObj.$.f$ {\nif $.eq|raw$(obj.$.f$[i], oldObj.$.f$[j]) {\noldElem = &oldObj.$.f$[j]\nbreak\n}\n}\n}\n$.fn|raw$(op, &obj.$.f$[i], oldElem)\n}\n",
					generator.Args{"elem": elem, "fn": fn, "f": ch.name, "eq": deepEqual})
			}
		} else if semantic == "atomic" {
			if isPtrElem {
				sw.Do("for i := range obj.$.f$ {\nif obj.$.f$[i] != nil {\n$.fn|raw$(op, obj.$.f$[i], nil)\n}\n}\n",
					generator.Args{"fn": fn, "f": ch.name})
			} else {
				sw.Do("for i := range obj.$.f$ {\n$.fn|raw$(op, &obj.$.f$[i], nil)\n}\n",
					generator.Args{"fn": fn, "f": ch.name})
			}
		} else if isPtrElem {
			sw.Do("for i := range obj.$.f$ {\nif obj.$.f$[i] != nil {\nvar oldElem *$.elem|raw$\nif oldObj != nil && i < len(oldObj.$.f$) {\noldElem = oldObj.$.f$[i]\n}\n$.fn|raw$(op, obj.$.f$[i], oldElem)\n}\n}\n",
				generator.Args{"elem": elem, "fn": fn, "f": ch.name})
		} else {
			sw.Do("for i := range obj.$.f$ {\nvar oldElem *$.elem|raw$\nif oldObj != nil && i < len(oldObj.$.f$) {\noldElem = &oldObj.$.f$[i]\n}\n$.fn|raw$(op, &obj.$.f$[i], oldElem)\n}\n",
				generator.Args{"elem": elem, "fn": fn, "f": ch.name})
		}
	case types.Map:
		elemNode := ch.node.resolveElemNode()
		if elemNode == nil {
			klog.Fatalf("dropfield-gen: %s.%s: cannot resolve map value type", t.Name.Name, ch.name)
		}
		elem := elemNode.valueType
		fn := c.Universe.Function(g.resolveDropFunc(elem))
		if util.NativeType(nt.Elem).Kind == types.Pointer {
			sw.Do("for k, v := range obj.$.f$ {\nif v != nil {\nvar oldElem *$.elem|raw$\nif oldObj != nil {\noldElem = oldObj.$.f$[k]\n}\n$.fn|raw$(op, v, oldElem)\n}\n}\n",
				generator.Args{"elem": elem, "fn": fn, "f": ch.name})
		} else {
			sw.Do("for k, v := range obj.$.f$ {\nvar oldElem *$.elem|raw$\nif oldObj != nil {\nif ov, ok := oldObj.$.f$[k]; ok {\noldElem = &ov\n}\n}\n$.fn|raw$(op, &v, oldElem)\nobj.$.f$[k] = v\n}\n",
				generator.Args{"elem": elem, "fn": fn, "f": ch.name})
		}
	default:
		klog.Fatalf("dropfield-gen: %s.%s: cannot recurse into %s", t.Name.Name, ch.name, ch.childType.Kind)
	}
}

func dropRulesConditionExpr(rules []validators.DropFieldRule) string {
	ruleExprs := make([]string, 0, len(rules))
	for _, r := range rules {
		parts := make([]string, 0, len(r.Options))
		for _, opt := range r.Options {
			parts = append(parts, fmt.Sprintf("dropOptionMatches(op, %s, %t)", strconv.Quote(opt.Option), opt.Enabled))
		}
		expr := strings.Join(parts, " && ")
		if len(rules) > 1 && len(parts) > 1 {
			expr = "(" + expr + ")"
		}
		ruleExprs = append(ruleExprs, expr)
	}
	return strings.Join(ruleExprs, " || ")
}

func listMapKeyMatchExpr(keyMembers []*types.Member, fieldName string) string {
	parts := make([]string, 0, len(keyMembers))
	for _, memb := range keyMembers {
		a := fmt.Sprintf("obj.%s[i].%s", fieldName, memb.Name)
		b := fmt.Sprintf("oldObj.%s[j].%s", fieldName, memb.Name)
		if memb.Type.Kind == types.Pointer {
			parts = append(parts, fmt.Sprintf("((%s == nil && %s == nil) || (%s != nil && %s != nil && *%s == *%s))", a, b, a, b, a, b))
		} else {
			parts = append(parts, fmt.Sprintf("%s == %s", a, b))
		}
	}
	return strings.Join(parts, " && ")
}

func (g *genDropFields) supportedSubresources(rootType *types.Type) (sets.Set[string], bool) {
	supported := supportedSubresourceTags(g.tagPrefix, rootType)
	subresource, isSubresource := isSubresourceTag(g.tagPrefix, rootType)
	if isSubresource {
		supported.Insert(subresource)
	} else {
		supported.Insert("/")
	}
	return supported, isSubresource
}

// partitionRootFields splits a root type into spec scope (non-Status) and status scope.
func partitionRootFields(tn *typeNode, supported sets.Set[string], isSubresource bool) (spec, status []*childNode) {
	hasStatusSubresource := !isSubresource && supported.Has("/status")
	for _, ch := range tn.fields {
		if hasStatusSubresource && ch.name == "Status" {
			status = append(status, ch)
		} else {
			spec = append(spec, ch)
		}
	}
	return spec, status
}

func (g *genDropFields) optionsViaFields(fields []*childNode, stack map[*typeNode]bool) sets.Set[string] {
	result := sets.New[string]()
	for _, ch := range fields {
		for _, r := range ch.fieldValidations.DropFieldRules {
			for _, opt := range r.Options {
				result.Insert(opt.Option)
			}
		}
		if !ch.fieldValidations.OpaqueType && !ch.fieldValidations.OpaqueValType {
			result.Insert(g.optionsForNodeRec(ch.node, stack).UnsortedList()...)
		}
	}
	return result
}

// optionsForNode returns all option names reachable from tn.
func (g *genDropFields) optionsForNode(tn *typeNode) sets.Set[string] {
	return g.optionsForNodeRec(tn, map[*typeNode]bool{})
}

func (g *genDropFields) optionsForNodeRec(tn *typeNode, stack map[*typeNode]bool) sets.Set[string] {
	if tn == nil || tn.typeValidations.OpaqueType {
		return sets.New[string]()
	}
	if cached, ok := g.optionsCache[tn]; ok {
		return cached
	}
	if stack[tn] {
		return sets.New[string]()
	}
	stack[tn] = true
	defer delete(stack, tn)

	result := sets.New[string]()
	switch tn.valueType.Kind {
	case types.Struct:
		result = g.optionsViaFields(tn.fields, stack)
	case types.Slice:
		result.Insert(g.optionsForNodeRec(tn.resolveElemNode(), stack).UnsortedList()...)
	case types.Map:
		result.Insert(g.optionsForNodeRec(tn.resolveElemNode(), stack).UnsortedList()...)
		result.Insert(g.optionsForNodeRec(tn.resolveKeyNode(), stack).UnsortedList()...)
	case types.Alias:
		if tn.underlying != nil {
			result.Insert(g.optionsForNodeRec(tn.underlying.node, stack).UnsortedList()...)
		}
	}
	g.optionsCache[tn] = result
	return result
}

func quotedList(items []string) string {
	quoted := make([]string, len(items))
	for i, item := range items {
		quoted[i] = strconv.Quote(item)
	}
	return strings.Join(quoted, ", ")
}

func builtinZeroLiteral(nt *types.Type) string {
	switch nt.Name.Name {
	case "bool":
		return "false"
	case "string":
		return `""`
	default:
		// All numeric builtins.
		return "0"
	}
}
