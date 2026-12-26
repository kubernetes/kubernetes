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

package scale

import (
	"testing"
	"time"
)

func TestScaleValidate(t *testing.T) {
	tests := map[string]struct {
		replicas        int
		currentReplicas int
		timeout         time.Duration
		expectError     bool
	}{
		"valid zero timeout": {
			replicas:        1,
			currentReplicas: -1,
			timeout:         0,
			expectError:     false,
		},
		"valid positive timeout": {
			replicas:        2,
			currentReplicas: 1,
			timeout:         5 * time.Second,
			expectError:     false,
		},
		"invalid negative timeout": {
			replicas:        1,
			currentReplicas: -1,
			timeout:         -5 * time.Second,
			expectError:     true,
		},
		"invalid negative replicas": {
			replicas:        -1,
			currentReplicas: -1,
			timeout:         0,
			expectError:     true,
		},
		"invalid current-replicas": {
			replicas:        1,
			currentReplicas: -2,
			timeout:         0,
			expectError:     true,
		},
	}

	for name, tc := range tests {
		t.Run(name, func(t *testing.T) {
			o := &ScaleOptions{
				Replicas:        tc.replicas,
				CurrentReplicas: tc.currentReplicas,
				Timeout:         tc.timeout,
			}
			err := o.Validate()
			if tc.expectError && err == nil {
				t.Errorf("expected error, got nil")
			}
			if !tc.expectError && err != nil {
				t.Errorf("expected no error, got %v", err)
			}
		})
	}
}
