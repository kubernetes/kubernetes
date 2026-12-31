/*
Copyright 2018 The Kubernetes Authors.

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

package config

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"github.com/lithammer/dedent"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/utils/ptr"

	kubeadmapi "k8s.io/kubernetes/cmd/kubeadm/app/apis/kubeadm"
	kubeadmapiv1 "k8s.io/kubernetes/cmd/kubeadm/app/apis/kubeadm/v1beta4"
	"k8s.io/kubernetes/cmd/kubeadm/app/constants"
)

func TestBytesToJoinConfiguration(t *testing.T) {
	options := LoadOrDefaultConfigurationOptions{}

	validDocument := dedent.Dedent(`
apiVersion: kubeadm.k8s.io/v1beta4
kind: JoinConfiguration
nodeRegistration:
  name: node-1
  criSocket: unix:///var/run/containerd/containerd.sock
discovery:
  bootstrapToken:
    token: abcdef.1234567890123456
    apiServerEndpoint: 1.2.3.4:6443
    caCertHashes:
    - aaaa
`)
	initDocument := dedent.Dedent(`
apiVersion: kubeadm.k8s.io/v1beta4
kind: InitConfiguration
`)

	tests := []struct {
		name          string
		cfg           *kubeadmapiv1.JoinConfiguration // marshaled to JSON/YAML and fed to BytesToJoinConfiguration
		document      string                          // raw input fed to BytesToJoinConfiguration verbatim, takes precedence over cfg
		want          *kubeadmapi.JoinConfiguration
		expectedError bool
	}{
		{
			name: "Normal configuration",
			cfg: &kubeadmapiv1.JoinConfiguration{
				TypeMeta: metav1.TypeMeta{
					APIVersion: kubeadmapiv1.SchemeGroupVersion.String(),
					Kind:       constants.JoinConfigurationKind,
				},
				NodeRegistration: kubeadmapiv1.NodeRegistrationOptions{
					Name:      "node-1",
					CRISocket: "unix:///var/run/crio/crio.sock",
				},
				CACertPath: "/some/cert.crt",
				Discovery: kubeadmapiv1.Discovery{
					BootstrapToken: &kubeadmapiv1.BootstrapTokenDiscovery{
						Token:             "abcdef.1234567890123456",
						APIServerEndpoint: "1.2.3.4:6443",
						CACertHashes:      []string{"aaaa"},
					},
					TLSBootstrapToken: "abcdef.1234567890123456",
				},
			},
			want: &kubeadmapi.JoinConfiguration{
				NodeRegistration: kubeadmapi.NodeRegistrationOptions{
					Name:            "node-1",
					CRISocket:       "unix:///var/run/crio/crio.sock",
					ImagePullPolicy: "IfNotPresent",
					ImagePullSerial: ptr.To(true),
				},
				CACertPath: "/some/cert.crt",
				Discovery: kubeadmapi.Discovery{
					BootstrapToken: &kubeadmapi.BootstrapTokenDiscovery{
						Token:             "abcdef.1234567890123456",
						APIServerEndpoint: "1.2.3.4:6443",
						CACertHashes:      []string{"aaaa"},
					},
					TLSBootstrapToken: "abcdef.1234567890123456",
				},
				ControlPlane: nil,
			},
		},
		{
			name: "Only contains Discovery configuration",
			cfg: &kubeadmapiv1.JoinConfiguration{
				TypeMeta: metav1.TypeMeta{
					APIVersion: kubeadmapiv1.SchemeGroupVersion.String(),
					Kind:       constants.JoinConfigurationKind,
				},
				Discovery: kubeadmapiv1.Discovery{
					BootstrapToken: &kubeadmapiv1.BootstrapTokenDiscovery{
						Token:             "abcdef.1234567890123456",
						APIServerEndpoint: "1.2.3.4:6443",
						CACertHashes:      []string{"aaaa"},
					},
					TLSBootstrapToken: "abcdef.1234567890123456",
				},
			},
			want: &kubeadmapi.JoinConfiguration{
				NodeRegistration: kubeadmapi.NodeRegistrationOptions{
					CRISocket:       "unix:///var/run/containerd/containerd.sock",
					ImagePullPolicy: "IfNotPresent",
					ImagePullSerial: ptr.To(true),
				},
				CACertPath: "/etc/kubernetes/pki/ca.crt",
				Discovery: kubeadmapi.Discovery{
					BootstrapToken: &kubeadmapi.BootstrapTokenDiscovery{
						Token:             "abcdef.1234567890123456",
						APIServerEndpoint: "1.2.3.4:6443",
						CACertHashes:      []string{"aaaa"},
					},
					TLSBootstrapToken: "abcdef.1234567890123456",
				},
				ControlPlane: nil,
			},
		},
		{
			name:          "Invalid YAML",
			document:      "{{invalid",
			expectedError: true,
		},
		{
			name:          "Document without a GroupVersionKind",
			document:      "foo: bar",
			expectedError: true,
		},
		{
			name:          "No JoinConfiguration in the documents",
			document:      initDocument,
			expectedError: true,
		},
		{
			name:          "Deprecated API version",
			document:      strings.Replace(validDocument, kubeadmapiv1.SchemeGroupVersion.String(), "kubeadm.k8s.io/v1beta3", 1),
			expectedError: true,
		},
		{
			name:          "Undecodable document",
			document:      "apiVersion: kubeadm.k8s.io/v1beta4\nkind: JoinConfiguration\ndiscovery: invalid\n",
			expectedError: true,
		},
		{
			name:          "Invalid advertise address fails dynamic defaults",
			document:      validDocument + "controlPlane:\n  localAPIEndpoint:\n    advertiseAddress: not-an-ip\n",
			expectedError: true,
		},
		{
			name:          "Invalid node name fails validation",
			document:      strings.Replace(validDocument, "name: node-1", "name: foo bar", 1),
			expectedError: true,
		},
		{
			name:     "Unknown field is only a warning",
			document: validDocument + "unknownField: true\n",
		},
		{
			name:     "Documents of other kinds are ignored",
			document: strings.TrimSpace(initDocument) + "\n---\n" + validDocument,
		},
	}

	check := func(t *testing.T, b []byte, want *kubeadmapi.JoinConfiguration, wantErr bool) {
		t.Helper()
		got, err := BytesToJoinConfiguration(b, options)
		if (err != nil) != wantErr {
			t.Fatalf("expected error: %v, got: %v, error: %v", wantErr, err != nil, err)
		}
		if wantErr {
			if got != nil {
				t.Errorf("expected a nil config on error, got: %v", got)
			}
			return
		}
		if want == nil {
			if got == nil {
				t.Fatal("expected a non-nil config")
			}
			return
		}
		if diff := cmp.Diff(got, want, cmpopts.IgnoreFields(kubeadmapi.JoinConfiguration{}, "Timeouts"),
			cmpopts.IgnoreFields(kubeadmapi.NodeRegistrationOptions{}, "Name")); diff != "" {
			t.Errorf("unexpected diff (-want,+got):\n%s", diff)
		}
	}

	for _, tt := range tests {
		if tt.document != "" {
			t.Run(tt.name, func(t *testing.T) {
				check(t, []byte(tt.document), tt.want, tt.expectedError)
			})
			continue
		}
		for _, format := range formats {
			t.Run(fmt.Sprintf("%s_%s", tt.name, format.name), func(t *testing.T) {
				b, err := format.marshal(tt.cfg)
				if err != nil {
					t.Fatalf("Could not marshal test config: %v", err)
				}
				check(t, b, tt.want, tt.expectedError)
			})
		}
	}
}

func TestLoadJoinConfigurationFromFile(t *testing.T) {
	// Create temp folder for the test case
	tmpdir, err := os.MkdirTemp("", "")
	if err != nil {
		t.Fatalf("Couldn't create tmpdir: %v", err)
	}
	defer func() {
		if err := os.RemoveAll(tmpdir); err != nil {
			t.Fatalf("Couldn't remove tmpdir: %v", err)
		}
	}()
	filename := "kubeadmConfig"
	filePath := filepath.Join(tmpdir, filename)
	options := LoadOrDefaultConfigurationOptions{}

	tests := []struct {
		name         string
		cfgPath      string
		fileContents string
		wantErr      bool
	}{
		{
			name:    "Config file does not exists",
			cfgPath: "tmp",
			wantErr: true,
		},
		{
			name:    "Valid kubeadm config",
			cfgPath: filePath,
			fileContents: dedent.Dedent(`
apiVersion: kubeadm.k8s.io/v1beta4
discovery:
  bootstrapToken:
    apiServerEndpoint: 1.2.3.4:6443
    caCertHashes:
    - aaaa
    token: abcdef.1234567890123456
  tlsBootstrapToken: abcdef.1234567890123456
kind: JoinConfiguration`),
			wantErr: false,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if tt.cfgPath == filePath {
				err = os.WriteFile(tt.cfgPath, []byte(tt.fileContents), 0644)
				if err != nil {
					t.Fatalf("Couldn't write content to file: %v", err)
				}
				defer func() {
					if err := os.RemoveAll(filePath); err != nil {
						t.Fatalf("Couldn't remove filePath: %v", err)
					}
				}()
			}

			_, err = LoadJoinConfigurationFromFile(tt.cfgPath, options)
			if (err != nil) != tt.wantErr {
				t.Errorf("LoadJoinConfigurationFromFile() error = %v, wantErr %v", err, tt.wantErr)
			}
		})
	}
}

func TestSetJoinDynamicDefaults(t *testing.T) {
	tests := []struct {
		name           string
		cfg            *kubeadmapi.JoinConfiguration
		expectedErr    bool
		expectedTaints int
	}{
		{
			name: "worker node does not get the control-plane taint",
			cfg: &kubeadmapi.JoinConfiguration{
				NodeRegistration: kubeadmapi.NodeRegistrationOptions{
					CRISocket: "unix:///var/run/containerd/containerd.sock",
				},
			},
		},
		{
			name: "control plane node gets the control-plane taint",
			cfg: &kubeadmapi.JoinConfiguration{
				NodeRegistration: kubeadmapi.NodeRegistrationOptions{
					CRISocket: "unix:///var/run/containerd/containerd.sock",
				},
				ControlPlane: &kubeadmapi.JoinControlPlane{
					LocalAPIEndpoint: kubeadmapi.APIEndpoint{AdvertiseAddress: "10.0.0.1"},
				},
			},
			expectedTaints: 1,
		},
		{
			name: "invalid node name returns an error",
			cfg: &kubeadmapi.JoinConfiguration{
				NodeRegistration: kubeadmapi.NodeRegistrationOptions{Name: " "},
			},
			expectedErr: true,
		},
		{
			name: "invalid control plane advertise address returns an error",
			cfg: &kubeadmapi.JoinConfiguration{
				NodeRegistration: kubeadmapi.NodeRegistrationOptions{
					CRISocket: "unix:///var/run/containerd/containerd.sock",
				},
				ControlPlane: &kubeadmapi.JoinControlPlane{
					LocalAPIEndpoint: kubeadmapi.APIEndpoint{AdvertiseAddress: "not-an-ip"},
				},
			},
			expectedErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := SetJoinDynamicDefaults(tt.cfg, true)
			if (err != nil) != tt.expectedErr {
				t.Fatalf("expected error: %v, got: %v, error: %v", tt.expectedErr, err != nil, err)
			}
			if tt.expectedErr {
				return
			}
			if len(tt.cfg.NodeRegistration.Taints) != tt.expectedTaints {
				t.Errorf("expected %d taints, got %d: %v", tt.expectedTaints, len(tt.cfg.NodeRegistration.Taints), tt.cfg.NodeRegistration.Taints)
			}
		})
	}
}

func TestSetJoinControlPlaneDefaults(t *testing.T) {
	tests := []struct {
		name             string
		cfg              *kubeadmapi.JoinControlPlane
		expectedErr      bool
		expectedEndpoint string
	}{
		{
			name: "nil config is a no-op",
		},
		{
			name: "valid advertise address is preserved",
			cfg: &kubeadmapi.JoinControlPlane{
				LocalAPIEndpoint: kubeadmapi.APIEndpoint{AdvertiseAddress: "10.0.0.1"},
			},
			expectedEndpoint: "10.0.0.1",
		},
		{
			name: "invalid advertise address returns an error",
			cfg: &kubeadmapi.JoinControlPlane{
				LocalAPIEndpoint: kubeadmapi.APIEndpoint{AdvertiseAddress: "not-an-ip"},
			},
			expectedErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := SetJoinControlPlaneDefaults(tt.cfg)
			if (err != nil) != tt.expectedErr {
				t.Fatalf("expected error: %v, got: %v, error: %v", tt.expectedErr, err != nil, err)
			}
			if !tt.expectedErr && tt.cfg != nil && tt.cfg.LocalAPIEndpoint.AdvertiseAddress != tt.expectedEndpoint {
				t.Errorf("expected advertise address %q, got %q", tt.expectedEndpoint, tt.cfg.LocalAPIEndpoint.AdvertiseAddress)
			}
		})
	}
}

func TestLoadOrDefaultJoinConfiguration(t *testing.T) {
	fileContents := dedent.Dedent(`
apiVersion: kubeadm.k8s.io/v1beta4
kind: JoinConfiguration
nodeRegistration:
  name: file-node
  criSocket: unix:///var/run/containerd/containerd.sock
discovery:
  bootstrapToken:
    token: abcdef.1234567890123456
    apiServerEndpoint: 1.2.3.4:6443
    caCertHashes:
    - aaaa
`)
	cfgPath := filepath.Join(t.TempDir(), "kubeadmConfig")
	if err := os.WriteFile(cfgPath, []byte(fileContents), 0600); err != nil {
		t.Fatalf("couldn't write content to file: %v", err)
	}

	defaultCfg := func() *kubeadmapiv1.JoinConfiguration {
		return &kubeadmapiv1.JoinConfiguration{
			TypeMeta: metav1.TypeMeta{
				APIVersion: kubeadmapiv1.SchemeGroupVersion.String(),
				Kind:       constants.JoinConfigurationKind,
			},
			NodeRegistration: kubeadmapiv1.NodeRegistrationOptions{
				Name:      "default-node",
				CRISocket: "unix:///var/run/containerd/containerd.sock",
			},
			Discovery: kubeadmapiv1.Discovery{
				BootstrapToken: &kubeadmapiv1.BootstrapTokenDiscovery{
					Token:             "abcdef.1234567890123456",
					APIServerEndpoint: "1.2.3.4:6443",
					CACertHashes:      []string{"aaaa"},
				},
			},
		}
	}

	tests := []struct {
		name         string
		cfgPath      string
		expectedErr  bool
		expectedName string
	}{
		{
			name:         "default config is used when no config file is given",
			expectedName: "default-node",
		},
		{
			name:         "config file overrides the default config",
			cfgPath:      cfgPath,
			expectedName: "file-node",
		},
		{
			name:        "missing config file returns an error",
			cfgPath:     filepath.Join(t.TempDir(), "missing"),
			expectedErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg, err := LoadOrDefaultJoinConfiguration(tt.cfgPath, defaultCfg(), LoadOrDefaultConfigurationOptions{SkipCRIDetect: true})
			if (err != nil) != tt.expectedErr {
				t.Fatalf("expected error: %v, got: %v, error: %v", tt.expectedErr, err != nil, err)
			}
			if tt.expectedErr {
				if cfg != nil {
					t.Errorf("expected a nil config on error, got: %v", cfg)
				}
				return
			}
			if cfg.NodeRegistration.Name != tt.expectedName {
				t.Errorf("expected node name %q, got %q", tt.expectedName, cfg.NodeRegistration.Name)
			}
		})
	}
}

func TestDefaultedJoinConfiguration(t *testing.T) {
	tests := []struct {
		name        string
		cfg         *kubeadmapiv1.JoinConfiguration
		expectedErr bool
	}{
		{
			name: "valid config is defaulted",
			cfg: &kubeadmapiv1.JoinConfiguration{
				TypeMeta: metav1.TypeMeta{
					APIVersion: kubeadmapiv1.SchemeGroupVersion.String(),
					Kind:       constants.JoinConfigurationKind,
				},
				NodeRegistration: kubeadmapiv1.NodeRegistrationOptions{
					Name:      "node-1",
					CRISocket: "unix:///var/run/containerd/containerd.sock",
				},
				Discovery: kubeadmapiv1.Discovery{
					BootstrapToken: &kubeadmapiv1.BootstrapTokenDiscovery{
						Token:             "abcdef.1234567890123456",
						APIServerEndpoint: "1.2.3.4:6443",
						CACertHashes:      []string{"aaaa"},
					},
				},
			},
		},
		{
			name: "config without discovery fails validation",
			cfg: &kubeadmapiv1.JoinConfiguration{
				TypeMeta: metav1.TypeMeta{
					APIVersion: kubeadmapiv1.SchemeGroupVersion.String(),
					Kind:       constants.JoinConfigurationKind,
				},
				NodeRegistration: kubeadmapiv1.NodeRegistrationOptions{
					Name:      "node-1",
					CRISocket: "unix:///var/run/containerd/containerd.sock",
				},
			},
			expectedErr: true,
		},
		{
			name: "invalid control plane advertise address fails dynamic defaults",
			cfg: &kubeadmapiv1.JoinConfiguration{
				TypeMeta: metav1.TypeMeta{
					APIVersion: kubeadmapiv1.SchemeGroupVersion.String(),
					Kind:       constants.JoinConfigurationKind,
				},
				NodeRegistration: kubeadmapiv1.NodeRegistrationOptions{
					Name:      "node-1",
					CRISocket: "unix:///var/run/containerd/containerd.sock",
				},
				Discovery: kubeadmapiv1.Discovery{
					BootstrapToken: &kubeadmapiv1.BootstrapTokenDiscovery{
						Token:             "abcdef.1234567890123456",
						APIServerEndpoint: "1.2.3.4:6443",
						CACertHashes:      []string{"aaaa"},
					},
				},
				ControlPlane: &kubeadmapiv1.JoinControlPlane{
					LocalAPIEndpoint: kubeadmapiv1.APIEndpoint{AdvertiseAddress: "not-an-ip"},
				},
			},
			expectedErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg, err := DefaultedJoinConfiguration(tt.cfg, LoadOrDefaultConfigurationOptions{SkipCRIDetect: true})
			if (err != nil) != tt.expectedErr {
				t.Fatalf("expected error: %v, got: %v, error: %v", tt.expectedErr, err != nil, err)
			}
			if tt.expectedErr {
				return
			}
			if cfg.NodeRegistration.Name != "node-1" {
				t.Errorf("expected node name %q, got %q", "node-1", cfg.NodeRegistration.Name)
			}
			if cfg.CACertPath != kubeadmapiv1.DefaultCACertPath {
				t.Errorf("expected caCertPath %q, got %q", kubeadmapiv1.DefaultCACertPath, cfg.CACertPath)
			}
		})
	}
}

func TestDocumentMapToJoinConfigurationStrictErrors(t *testing.T) {
	document := dedent.Dedent(`
apiVersion: kubeadm.k8s.io/v1beta4
kind: JoinConfiguration
nodeRegistration:
  name: node-1
  criSocket: unix:///var/run/containerd/containerd.sock
discovery:
  bootstrapToken:
    token: abcdef.1234567890123456
    apiServerEndpoint: 1.2.3.4:6443
    caCertHashes:
    - aaaa
unknownField: true
`)
	gvk := schema.GroupVersionKind{
		Group:   kubeadmapiv1.GroupName,
		Version: kubeadmapiv1.SchemeGroupVersion.Version,
		Kind:    constants.JoinConfigurationKind,
	}
	gvkmap := kubeadmapi.DocumentMap{gvk: []byte(document)}

	for _, strictErrors := range []bool{false, true} {
		t.Run(fmt.Sprintf("strictErrors=%t", strictErrors), func(t *testing.T) {
			_, err := documentMapToJoinConfiguration(gvkmap, false, false, strictErrors, true)
			if strictErrors && err == nil {
				t.Fatal("expected an error for unknown fields with strictErrors=true")
			}
			if !strictErrors && err != nil {
				t.Fatalf("unexpected error with strictErrors=false: %v", err)
			}
		})
	}
}
