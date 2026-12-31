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

package v1

import (
	"reflect"
	"testing"
	"time"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
)

func TestSetDefaultsBootstrapToken(t *testing.T) {
	customTTL := &metav1.Duration{Duration: 30 * time.Minute}
	customUsages := []string{"signing", "authentication"}
	customGroups := []string{"system:bootstrappers:custom"}

	tests := []struct {
		name string
		bt   *BootstrapToken
		want *BootstrapToken
	}{
		{
			name: "sets defaults when fields are empty",
			bt:   &BootstrapToken{},
			want: &BootstrapToken{
				TTL:    &metav1.Duration{Duration: DefaultTokenDuration},
				Usages: DefaultTokenUsages,
				Groups: DefaultTokenGroups,
			},
		},
		{
			name: "sets defaults for empty TTL and zero-length slices",
			bt: &BootstrapToken{
				Usages: []string{},
				Groups: []string{},
			},
			want: &BootstrapToken{
				TTL:    &metav1.Duration{Duration: DefaultTokenDuration},
				Usages: DefaultTokenUsages,
				Groups: DefaultTokenGroups,
			},
		},
		{
			name: "preserves explicitly configured values",
			bt: &BootstrapToken{
				TTL:    customTTL,
				Usages: customUsages,
				Groups: customGroups,
			},
			want: &BootstrapToken{
				TTL:    customTTL,
				Usages: customUsages,
				Groups: customGroups,
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			SetDefaults_BootstrapToken(tt.bt)
			if !reflect.DeepEqual(tt.bt, tt.want) {
				t.Errorf("SetDefaults_BootstrapToken() = %#v, want %#v", tt.bt, tt.want)
			}
		})
	}
}
