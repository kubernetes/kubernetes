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
	"slices"
	"strings"
	"testing"

	"k8s.io/gengo/v2/codetags"
	"k8s.io/gengo/v2/types"
)

func TestFeatureGateValidation(t *testing.T) {
	strPtrType := &types.Type{Name: types.Name{Name: "*string"}, Kind: types.Pointer, Elem: types.String}
	structType := &types.Type{Name: types.Name{Name: "S"}, Kind: types.Struct}

	t.Run("empty gate name rejected", func(t *testing.T) {
		tv := &featureGateTagValidator{prefix: "k8s:"}
		_, err := tv.GetValidations(Context{Scope: ScopeField, Type: strPtrType}, codetags.Tag{
			Name:      "k8s:featureGate",
			ValueType: codetags.ValueTypeString,
			Value:     "",
		})
		if err == nil || !strings.Contains(err.Error(), "missing required feature gate name") {
			t.Fatalf("got err=%v, want missing gate name error", err)
		}
	})

	t.Run("non-pointer struct rejected", func(t *testing.T) {
		tv := &featureGateTagValidator{prefix: "k8s:"}
		_, err := tv.GetValidations(Context{Scope: ScopeField, Type: structType}, codetags.Tag{
			Name:      "k8s:featureGate",
			ValueType: codetags.ValueTypeString,
			Value:     "MyGate",
		})
		if err == nil || !strings.Contains(err.Error(), "non-pointer structs cannot use") {
			t.Fatalf("got err=%v, want non-pointer struct error", err)
		}
	})

	t.Run("multi-gate records unique gates", func(t *testing.T) {
		ctx := Context{
			Scope:  ScopeField,
			Type:   strPtrType,
			Member: &types.Member{Name: "Field", Type: strPtrType},
		}
		vals, err := globalRegistry.ExtractValidations(ctx,
			codetags.Tag{Name: "k8s:featureGate", ValueType: codetags.ValueTypeString, Value: "GateA"},
			codetags.Tag{Name: "k8s:featureGate", ValueType: codetags.ValueTypeString, Value: "GateB"},
			codetags.Tag{Name: "k8s:featureGate", ValueType: codetags.ValueTypeString, Value: "GateA"},
			codetags.Tag{Name: "k8s:optional", ValueType: codetags.ValueTypeNone},
		)
		if err != nil {
			t.Fatalf("ExtractValidations error: %v", err)
		}
		if !slices.Equal(vals.FeatureGates, []string{"GateA", "GateB"}) {
			t.Fatalf("FeatureGates = %v, want [GateA GateB]", vals.FeatureGates)
		}
		if len(vals.Functions) != 1 || vals.Functions[0].TagName != "optional" {
			t.Fatalf("got functions %+v, want single optional function", vals.Functions)
		}
	})
}
