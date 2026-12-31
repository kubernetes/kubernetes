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
	"k8s.io/code-generator/cmd/validation-gen/util"
	"k8s.io/gengo/v2/codetags"
	"k8s.io/gengo/v2/types"
)

const featureGateTagName = "featureGate"

func init() {
	RegisterTagValidator(&featureGateTagValidator{})
}

type featureGateTagValidator struct {
	prefix string
}

func (fgtv *featureGateTagValidator) Init(cfg Config) {
	fgtv.prefix = cfg.TagPrefix
}

func (*featureGateTagValidator) TagName() string {
	return featureGateTagName
}

var featureGateTagValidScopes = sets.New(ScopeField)

func (*featureGateTagValidator) ValidScopes() sets.Set[Scope] {
	return featureGateTagValidScopes
}

func (fgtv *featureGateTagValidator) GetValidations(context Context, tag codetags.Tag) (Validations, error) {
	if tag.Value == "" {
		return Validations{}, fmt.Errorf("missing required feature gate name")
	}
	switch nt := util.NativeType(context.Type); nt.Kind {
	case types.Pointer, types.Slice, types.Map, types.Builtin:
	case types.Struct:
		return Validations{}, fmt.Errorf("non-pointer structs cannot use the %q tag", fgtv.prefix+featureGateTagName)
	default:
		return Validations{}, fmt.Errorf("+%s is not supported on fields of kind %s (supported: pointer, slice, map, builtin)", fgtv.prefix+featureGateTagName, nt.Kind)
	}

	return Validations{
		FeatureGates: []string{tag.Value},
	}, nil
}

func (fgtv *featureGateTagValidator) Docs() TagDoc {
	return TagDoc{
		Tag:            fgtv.TagName(),
		StabilityLevel: TagStabilityLevelAlpha,
		Scopes:         sets.List(fgtv.ValidScopes()),
		Description: "Declares that a field is guarded by a feature gate. A gate is in use when enabled or when any " +
			"field declaring it is set in the stored object. +k8s:ifInUse and +k8s:unlessInUse consult that in-use " +
			"state (inferring the gate name when omitted on a field with a single +k8s:featureGate tag), while " +
			"+k8s:ifEnabled and +k8s:ifDisabled reflect the raw feature gate state (also inferring the gate name when " +
			"omitted on a field with a single +k8s:featureGate tag). A field with " +
			"this tag must also carry +k8s:unlessInUse=+k8s:forbidden (or +k8s:unlessInUse(<gate>)=+k8s:forbidden " +
			"when declaring multiple gates) or +k8s:unlessInUse=+k8s:dropField (when declaring a single gate); " +
			"the linter enforces this. The tag cannot be nested in another tag, and the field must be a pointer, " +
			"slice, map or builtin.",
		Payloads: []TagPayloadDoc{{
			Description: "<gate-name>",
			Docs:        "The name of the feature gate. Multiple +k8s:featureGate tags may be specified on a field.",
		}},
		PayloadsType:     codetags.ValueTypeString,
		PayloadsRequired: true,
	}
}
