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

package pod

import (
	"testing"

	"github.com/onsi/gomega"

	v1 "k8s.io/api/core/v1"
	"k8s.io/kubernetes/test/e2e/framework"
)

func TestMungeSpecDNSPolicy(t *testing.T) {
	gomega.RegisterTestingT(t)
	origNodeE2E := framework.TestContext.NodeE2E
	origNodeName := framework.TestContext.NodeName
	origPrepull := framework.TestContext.PrepullImages
	t.Cleanup(func() {
		framework.TestContext.NodeE2E = origNodeE2E
		framework.TestContext.NodeName = origNodeName
		framework.TestContext.PrepullImages = origPrepull
	})

	tests := []struct {
		name      string
		nodeE2E   bool
		dnsPolicy v1.DNSPolicy
		want      v1.DNSPolicy
	}{
		{
			name:      "node e2e defaults empty policy to DNSDefault",
			nodeE2E:   true,
			dnsPolicy: "",
			want:      v1.DNSDefault,
		},
		{
			name:      "node e2e rewrites DNSClusterFirst to DNSDefault",
			nodeE2E:   true,
			dnsPolicy: v1.DNSClusterFirst,
			want:      v1.DNSDefault,
		},
		{
			name:      "node e2e rewrites DNSClusterFirstWithHostNet to DNSDefault",
			nodeE2E:   true,
			dnsPolicy: v1.DNSClusterFirstWithHostNet,
			want:      v1.DNSDefault,
		},
		{
			name:      "node e2e keeps DNSDefault",
			nodeE2E:   true,
			dnsPolicy: v1.DNSDefault,
			want:      v1.DNSDefault,
		},
		{
			name:      "node e2e preserves DNSNone",
			nodeE2E:   true,
			dnsPolicy: v1.DNSNone,
			want:      v1.DNSNone,
		},
		{
			name:      "cluster e2e leaves DNSPolicy untouched",
			nodeE2E:   false,
			dnsPolicy: v1.DNSClusterFirst,
			want:      v1.DNSClusterFirst,
		},
	}

	c := &PodClient{}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			framework.TestContext.NodeE2E = tc.nodeE2E
			framework.TestContext.NodeName = "test-node"
			framework.TestContext.PrepullImages = false

			pod := &v1.Pod{
				Spec: v1.PodSpec{
					DNSPolicy: tc.dnsPolicy,
				},
			}
			c.mungeSpec(pod)
			if pod.Spec.DNSPolicy != tc.want {
				t.Errorf("mungeSpec() DNSPolicy = %q, want %q", pod.Spec.DNSPolicy, tc.want)
			}
			if tc.nodeE2E && pod.Spec.NodeName != "test-node" {
				t.Errorf("mungeSpec() NodeName = %q, want %q", pod.Spec.NodeName, "test-node")
			}
		})
	}
}
