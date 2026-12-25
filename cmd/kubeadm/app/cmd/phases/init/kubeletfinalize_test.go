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

package phases

import (
	"context"
	"testing"

	rbacv1 "k8s.io/api/rbac/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	clientset "k8s.io/client-go/kubernetes"
	clientsetfake "k8s.io/client-go/kubernetes/fake"

	kubeadmconstants "k8s.io/kubernetes/cmd/kubeadm/app/constants"
)

type kubeletFinalizeTestData struct {
	*testInitData
	client clientset.Interface
}

func (d *kubeletFinalizeTestData) Client() (clientset.Interface, error) {
	return d.client, nil
}

func TestRunKubeletFinalizeAllowAPIServerToAccessKubeletAPI(t *testing.T) {
	client := clientsetfake.NewSimpleClientset()
	data := &kubeletFinalizeTestData{testInitData: &testInitData{}, client: client}

	if err := runKubeletFinalizeAllowAPIServerToAccessKubeletAPI(data); err != nil {
		t.Fatalf("runKubeletFinalizeAllowAPIServerToAccessKubeletAPI() error = %v", err)
	}

	binding, err := client.RbacV1().ClusterRoleBindings().Get(context.TODO(),
		kubeadmconstants.KubeletAPIAdminClusterRoleBindingName, metav1.GetOptions{})
	if err != nil {
		t.Fatalf("expected ClusterRoleBinding to be created: %v", err)
	}
	if binding.RoleRef.Name != kubeadmconstants.KubeletAPIAdminClusterRoleName {
		t.Errorf("ClusterRoleBinding RoleRef.Name = %q, want %q",
			binding.RoleRef.Name, kubeadmconstants.KubeletAPIAdminClusterRoleName)
	}
	if len(binding.Subjects) != 1 || binding.Subjects[0].Kind != rbacv1.UserKind ||
		binding.Subjects[0].Name != kubeadmconstants.APIServerKubeletClientCertCommonName {
		t.Errorf("unexpected ClusterRoleBinding subjects: %v", binding.Subjects)
	}
}
