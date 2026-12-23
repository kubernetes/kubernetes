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

import (
	"testing"
	"time"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"k8s.io/kubernetes/cmd/kubeadm/app/constants"
)

func TestSetDefaultTimeouts(t *testing.T) {
	var timeouts *Timeouts
	SetDefaultTimeouts(&timeouts)
	if timeouts == nil {
		t.Fatal("SetDefaultTimeouts() did not initialize the Timeouts struct")
	}

	tests := []struct {
		name string
		got  *metav1.Duration
		want time.Duration
	}{
		{
			name: "ControlPlaneComponentHealthCheck",
			got:  timeouts.ControlPlaneComponentHealthCheck,
			want: constants.ControlPlaneComponentHealthCheckTimeout,
		},
		{
			name: "KubeletHealthCheck",
			got:  timeouts.KubeletHealthCheck,
			want: constants.KubeletHealthCheckTimeout,
		},
		{
			name: "KubernetesAPICall",
			got:  timeouts.KubernetesAPICall,
			want: constants.KubernetesAPICallTimeout,
		},
		{
			name: "EtcdAPICall",
			got:  timeouts.EtcdAPICall,
			want: constants.EtcdAPICallTimeout,
		},
		{
			name: "TLSBootstrap",
			got:  timeouts.TLSBootstrap,
			want: constants.TLSBootstrapTimeout,
		},
		{
			name: "Discovery",
			got:  timeouts.Discovery,
			want: constants.DiscoveryTimeout,
		},
		{
			name: "UpgradeManifests",
			got:  timeouts.UpgradeManifests,
			want: constants.UpgradeManifestsTimeout,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if tt.got == nil {
				t.Fatalf("%s timeout was not initialized", tt.name)
			}
			if tt.got.Duration != tt.want {
				t.Errorf("%s timeout = %v, want %v", tt.name, tt.got.Duration, tt.want)
			}
		})
	}
}

func TestSetActiveTimeoutsCopiesInput(t *testing.T) {
	original := GetActiveTimeouts()
	if original == nil {
		t.Fatal("expected active timeouts to be initialized")
	}
	t.Cleanup(func() {
		SetActiveTimeouts(original)
	})

	input := &Timeouts{
		Discovery: &metav1.Duration{Duration: time.Minute},
	}
	SetActiveTimeouts(input)

	// Mutating the caller's value must not change the active configuration.
	input.Discovery.Duration = time.Hour

	got := GetActiveTimeouts()
	if got == nil || got.Discovery == nil {
		t.Fatal("expected active timeouts with a discovery duration")
	}
	if got.Discovery.Duration != time.Minute {
		t.Errorf("active Discovery timeout = %v, want %v", got.Discovery.Duration, time.Minute)
	}
}
