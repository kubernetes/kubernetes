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
	"strings"
	"testing"

	"k8s.io/gengo/v2/codetags"
	"k8s.io/gengo/v2/types"
)

func TestDropFieldValidationErrors(t *testing.T) {
	intType := &types.Type{Name: types.Name{Name: "int"}, Kind: types.Builtin}
	structType := &types.Type{Name: types.Name{Name: "S"}, Kind: types.Struct}

	t.Run("payload rejected", func(t *testing.T) {
		tv := &dropFieldTagValidator{}
		_, err := tv.GetValidations(Context{Scope: ScopeField, Type: intType}, codetags.Tag{
			Name:  dropFieldTagName,
			Value: "unexpected",
		})
		if err == nil || !strings.Contains(err.Error(), "takes no value") {
			t.Fatalf("got err=%v, want 'takes no value'", err)
		}
	})

	t.Run("non-pointer struct rejected", func(t *testing.T) {
		tv := &dropFieldTagValidator{}
		_, err := tv.GetValidations(Context{Scope: ScopeField, Type: structType}, codetags.Tag{
			Name: dropFieldTagName,
		})
		if err == nil || !strings.Contains(err.Error(), "not supported") {
			t.Fatalf("got err=%v, want 'not supported'", err)
		}
	})

	t.Run("bare dropField without unlessInUse rejected", func(t *testing.T) {
		reg := &registry{tagValidators: map[string]TagValidator{
			dropFieldTagName: &dropFieldTagValidator{},
		}}
		reg.initialized.Store(true)
		_, err := reg.ExtractValidations(Context{Scope: ScopeField, Type: intType}, codetags.Tag{
			Name: dropFieldTagName,
		})
		if err == nil || !strings.Contains(err.Error(), "must be nested directly under +unlessInUse") {
			t.Fatalf("got err=%v, want 'must be nested directly under +unlessInUse'", err)
		}
	})
}
