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

package phases

import (
	"os"
	"path/filepath"
	"testing"

	kubeletconfig "k8s.io/kubelet/config/v1beta1"
	"k8s.io/utils/ptr"

	kubeadmapi "k8s.io/kubernetes/cmd/kubeadm/app/apis/kubeadm"
	"k8s.io/kubernetes/cmd/kubeadm/app/componentconfigs"
	"k8s.io/kubernetes/cmd/kubeadm/app/constants"
)

func TestGetKubeletHealthzAddressAndPort(t *testing.T) {
	const (
		clusterAddress = "127.0.0.3"
		clusterPort    = int32(10299)
	)

	initCfg := &kubeadmapi.InitConfiguration{}
	cfg := &initCfg.ClusterConfiguration
	componentconfigs.Default(cfg, &initCfg.LocalAPIEndpoint, &initCfg.NodeRegistration)
	kubeletCfg, ok := cfg.ComponentConfigs[componentconfigs.KubeletGroup].Get().(*kubeletconfig.KubeletConfiguration)
	if !ok {
		t.Fatal("could not convert the KubeletConfiguration to a typed object")
	}
	kubeletCfg.HealthzBindAddress = clusterAddress
	kubeletCfg.HealthzPort = new(clusterPort)

	tests := []struct {
		name            string
		patchFile       string
		patch           string
		expectedAddress string
		expectedPort    int32
		expectedError   bool
	}{
		{
			name:            "no patches",
			expectedAddress: clusterAddress,
			expectedPort:    clusterPort,
		},
		{
			name:            "patch changes the healthz address and port",
			patchFile:       "kubeletconfiguration.yaml",
			patch:           "healthzBindAddress: 127.0.0.2\nhealthzPort: 10300\n",
			expectedAddress: "127.0.0.2",
			expectedPort:    10300,
		},
		{
			name:            "JSON patch replaces the healthz port with null",
			patchFile:       "kubeletconfiguration+json.json",
			patch:           `[{"op": "replace", "path": "/healthzPort", "value": null}]`,
			expectedAddress: clusterAddress,
			expectedPort:    constants.KubeletHealthzPort,
		},
		{
			name:          "patch cannot be applied",
			patchFile:     "kubeletconfiguration+json.json",
			patch:         `[{"op": "remove", "path": "/doesNotExist"}]`,
			expectedError: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var patchesDir string
			if tc.patchFile != "" {
				patchesDir = t.TempDir()
				if err := os.WriteFile(filepath.Join(patchesDir, tc.patchFile), []byte(tc.patch), 0644); err != nil {
					t.Fatalf("could not write patch file: %v", err)
				}
			}

			address, port, err := getKubeletHealthzAddressAndPort(cfg, patchesDir)
			if (err != nil) != tc.expectedError {
				t.Fatalf("expected error: %v, got: %v", tc.expectedError, err)
			}
			if address != tc.expectedAddress || port != tc.expectedPort {
				t.Errorf("expected %s:%d, got %s:%d", tc.expectedAddress, tc.expectedPort, address, port)
			}

			gotPort := ptr.Deref(kubeletCfg.HealthzPort, 0)
			if kubeletCfg.HealthzBindAddress != clusterAddress || gotPort != clusterPort {
				t.Errorf("the KubeletConfiguration in the ClusterConfiguration changed to %s:%d, expected it to stay %s:%d",
					kubeletCfg.HealthzBindAddress, gotPort, clusterAddress, clusterPort)
			}
		})
	}
}
