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

package validators

import (
	"fmt"

	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/code-generator/cmd/validation-gen/util"
	"k8s.io/gengo/v2/codetags"
	"k8s.io/gengo/v2/types"
)

const (
	dropFieldTagName = "dropField"
)

func init() {
	RegisterTagValidator(dropFieldTagValidator{})
}

// dropFieldTagValidator handles +k8s:ifDisabled(<option>)=+k8s:dropField declarations,
// recording a DropFieldRule so the generator can wipe the field when the option is
// disabled.
type dropFieldTagValidator struct{}

func (dropFieldTagValidator) Init(_ Config) {}

func (dropFieldTagValidator) TagName() string {
	return dropFieldTagName
}

var dropFieldTagValidScopes = sets.New(ScopeField)

func (dropFieldTagValidator) ValidScopes() sets.Set[Scope] {
	return dropFieldTagValidScopes
}

func (dropFieldTagValidator) GetValidations(context Context, tag codetags.Tag) (Validations, error) {
	if tag.Value != "" {
		return Validations{}, fmt.Errorf("+%s takes no value", dropFieldTagName)
	}
	nt := util.NativeType(context.Type)
	switch nt.Kind {
	case types.Pointer, types.Slice, types.Map, types.Builtin:
	default:
		return Validations{}, fmt.Errorf("+%s is not supported on fields of kind %s (supported: pointer, slice, map, builtin)", dropFieldTagName, nt.Kind)
	}

	return Validations{
		DropFieldRules: []DropFieldRule{{}},
	}, nil
}

func (dropFieldTagValidator) Docs() TagDoc {
	return TagDoc{
		Tag:            dropFieldTagName,
		StabilityLevel: TagStabilityLevelAlpha,
		Scopes:         sets.List(dropFieldTagValidScopes),
		Description:    "Clears (wipes) the field when its gating condition holds (e.g. via +k8s:ifDisabled(Gate)=+k8s:dropField) and the field is not already set in the old object.",
	}
}
