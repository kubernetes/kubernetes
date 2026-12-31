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

package validate

import (
	"context"
	"testing"

	"k8s.io/apimachinery/pkg/api/operation"
	"k8s.io/apimachinery/pkg/util/validation/field"
)

func TestIfInUse(t *testing.T) {
	calledErr := field.ErrorList{field.Invalid(field.NewPath("f"), "v", "called")}
	fn := func(context.Context, operation.Operation, *field.Path, string, string) field.ErrorList {
		return calledErr
	}

	cases := []struct {
		name     string
		inUseMap map[string]bool
		wantFlag bool
		wantType field.ErrorType
	}{{
		name:     "undefined returns internal error",
		wantFlag: false,
		wantType: field.ErrorTypeInternal,
	}, {
		name:     "true matches inUse=true",
		inUseMap: map[string]bool{"G": true},
		wantFlag: true,
		wantType: field.ErrorTypeInvalid,
	}, {
		name:     "false skips inUse=true",
		inUseMap: map[string]bool{"G": false},
		wantFlag: true,
	}, {
		name:     "false matches inUse=false",
		inUseMap: map[string]bool{"G": false},
		wantFlag: false,
		wantType: field.ErrorTypeInvalid,
	}, {
		name:     "true skips inUse=false",
		inUseMap: map[string]bool{"G": true},
		wantFlag: false,
	}}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			op := operation.Operation{InUse: tc.inUseMap}
			errs := IfInUse(t.Context(), op, field.NewPath("f"), "v", "", "G", tc.wantFlag, fn)
			if tc.wantType == "" {
				if len(errs) != 0 {
					t.Fatalf("got %v, want no errors", errs)
				}
				return
			}
			if len(errs) != 1 || errs[0].Type != tc.wantType {
				t.Fatalf("got %v, want 1 error of type %s", errs, tc.wantType)
			}
		})
	}
}
