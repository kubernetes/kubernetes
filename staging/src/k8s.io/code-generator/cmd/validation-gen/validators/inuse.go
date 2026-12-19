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

package validators

import (
	"fmt"

	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/gengo/v2/codetags"
	"k8s.io/gengo/v2/types"
)

const (
	ifInUseTag     = "ifInUse"
	unlessInUseTag = "unlessInUse"
)

func init() {
	RegisterTagValidator(&ifInUseTagValidator{inUse: true})
	RegisterTagValidator(&ifInUseTagValidator{inUse: false})
}

type ifInUseTagValidator struct {
	inUse     bool
	prefix    string
	validator TagValidationExtractor
}

func (tv *ifInUseTagValidator) Init(cfg Config) {
	tv.prefix = cfg.TagPrefix
	tv.validator = cfg.TagValidator
}

func (tv *ifInUseTagValidator) TagName() string {
	if tv.inUse {
		return ifInUseTag
	}
	return unlessInUseTag
}

var ifInUseTagValidScopes = sets.New(ScopeType, ScopeField, ScopeListVal, ScopeMapKey, ScopeMapVal, ScopeConst)

func (*ifInUseTagValidator) ValidScopes() sets.Set[Scope] {
	return ifInUseTagValidScopes
}

var ifInUseFn = types.Name{Package: libValidationPkg, Name: "IfInUse"}

func (tv *ifInUseTagValidator) GetValidations(context Context, tag codetags.Tag) (Validations, error) {
	gateArg, ok := tag.PositionalArg()
	if !ok {
		return Validations{}, fmt.Errorf("missing required feature gate name positional argument (can only be inferred directly on fields with a single +%s%s tag)", tv.prefix, featureGateTagName)
	}
	if gateArg.Value == "" {
		return Validations{}, fmt.Errorf("feature gate name positional argument cannot be empty")
	}

	validations, err := tv.validator.ExtractTagValidations(context, *tag.ValueTag)
	if err != nil {
		return Validations{}, err
	}
	if !tv.inUse && validations.DropField {
		validations.DropFieldGate = gateArg.Value
	}

	return WrapFunctions(validations, func(fn FunctionGen, scope DeferredScope) FunctionGen {
		objType := context.Type
		if scope == ParentContext {
			objType = context.ParentType
		}
		return Function(tv.TagName(), fn.Flags, ifInUseFn, gateArg.Value, tv.inUse, WrapperFunction{Function: fn, ObjType: objType})
	}), nil
}

func (tv *ifInUseTagValidator) Docs() TagDoc {
	doc := TagDoc{
		Tag:            tv.TagName(),
		StabilityLevel: TagStabilityLevelAlpha,
		Args: []TagArgDoc{{
			Description: "<gate>",
			Type:        codetags.ArgTypeString,
			Required:    false,
		}},
		Scopes:           sets.List(ifInUseTagValidScopes),
		PayloadsType:     codetags.ValueTypeTag,
		PayloadsRequired: true,
	}
	if tv.inUse {
		doc.Description = "Declares a validation that applies only when a feature gate is in use (enabled, or already used in the stored object). The gate argument may be omitted on a field that declares a single +k8s:featureGate tag."
		doc.Payloads = []TagPayloadDoc{{
			Description: "<validation-tag>",
			Docs:        "Evaluated only when the feature gate is enabled or already in use.",
		}}
	} else {
		doc.Description = "Declares a validation that applies only when a feature gate is not in use (disabled and not used in the stored object). The gate argument may be omitted on a field that declares a single +k8s:featureGate tag."
		doc.Payloads = []TagPayloadDoc{{
			Description: "<validation-tag>",
			Docs:        "Evaluated only when the feature gate is disabled and not in use.",
		}}
	}
	return doc
}
