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

package rollout

import (
	"testing"

	"k8s.io/cli-runtime/pkg/genericiooptions"
)

func TestUndoValidate(t *testing.T) {
	testCases := map[string]struct {
		resources  []string
		toRevision int64
		wantErr    string
	}{
		"missing resources returns error": {
			resources:  nil,
			toRevision: 0,
			wantErr:    "required resource not specified",
		},
		"negative to-revision returns error": {
			resources:  []string{"deployment/my-dep"},
			toRevision: -1,
			wantErr:    "revision must be a positive integer: -1",
		},
		"zero to-revision is valid": {
			resources:  []string{"deployment/my-dep"},
			toRevision: 0,
		},
		"positive to-revision is valid": {
			resources:  []string{"deployment/my-dep"},
			toRevision: 2,
		},
	}

	for name, tc := range testCases {
		t.Run(name, func(t *testing.T) {
			opts := NewRolloutUndoOptions(genericiooptions.NewTestIOStreamsDiscard())
			opts.Resources = tc.resources
			opts.ToRevision = tc.toRevision

			err := opts.Validate()
			if tc.wantErr != "" {
				if err == nil {
					t.Fatalf("expected error %q, got nil", tc.wantErr)
				}
				if err.Error() != tc.wantErr {
					t.Fatalf("error = %q, want %q", err.Error(), tc.wantErr)
				}
			} else if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
		})
	}
}
