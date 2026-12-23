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

package kubeadm

import "testing"

func TestGetControlPlaneImageRepository(t *testing.T) {
	tests := []struct {
		name string
		cfg  ClusterConfiguration
		want string
	}{
		{
			name: "uses the configured image repository",
			cfg: ClusterConfiguration{
				ImageRepository: "registry.example.com/images",
			},
			want: "registry.example.com/images",
		},
		{
			name: "prefers the CI image repository when set",
			cfg: ClusterConfiguration{
				ImageRepository:   "registry.example.com/images",
				CIImageRepository: "ci.example.com/images",
			},
			want: "ci.example.com/images",
		},
		{
			name: "returns empty when neither repository is configured",
			cfg:  ClusterConfiguration{},
			want: "",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.cfg.GetControlPlaneImageRepository(); got != tt.want {
				t.Errorf("GetControlPlaneImageRepository() = %q, want %q", got, tt.want)
			}
		})
	}
}
