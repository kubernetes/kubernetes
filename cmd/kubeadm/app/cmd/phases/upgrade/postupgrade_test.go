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

package upgrade

import (
	"context"
	"testing"

	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	clientset "k8s.io/client-go/kubernetes"
	clientsetfake "k8s.io/client-go/kubernetes/fake"

	kubeadmconstants "k8s.io/kubernetes/cmd/kubeadm/app/constants"
)

type postUpgradeTestData struct {
	*testData
	client       clientset.Interface
	dryRun       bool
	controlPlane bool
}

func (d *postUpgradeTestData) Client() clientset.Interface {
	return d.client
}

func (d *postUpgradeTestData) DryRun() bool {
	return d.dryRun
}

func (d *postUpgradeTestData) IsControlPlaneNode() bool {
	return d.controlPlane
}

func TestRunPostUpgradeAllowsAPIServerToAccessKubeletAPI(t *testing.T) {
	tests := []struct {
		name         string
		controlPlane bool
		dryRun       bool
		wantBinding  bool
	}{
		{
			name:         "control-plane node creates the binding",
			controlPlane: true,
			wantBinding:  true,
		},
		{
			name:         "worker node skips the binding",
			controlPlane: false,
			wantBinding:  false,
		},
		{
			name:         "dry-run skips the binding",
			controlPlane: true,
			dryRun:       true,
			wantBinding:  false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			client := clientsetfake.NewSimpleClientset()
			data := &postUpgradeTestData{
				testData:     &testData{},
				client:       client,
				dryRun:       tt.dryRun,
				controlPlane: tt.controlPlane,
			}

			if err := runPostUpgrade(data); err != nil {
				t.Fatalf("runPostUpgrade() error = %v", err)
			}

			_, err := client.RbacV1().ClusterRoleBindings().Get(context.TODO(),
				kubeadmconstants.KubeletAPIAdminClusterRoleBindingName, metav1.GetOptions{})
			if tt.wantBinding && err != nil {
				t.Errorf("expected ClusterRoleBinding to be created: %v", err)
			}
			if !tt.wantBinding && !apierrors.IsNotFound(err) {
				t.Errorf("expected no ClusterRoleBinding, got error: %v", err)
			}
		})
	}
}
