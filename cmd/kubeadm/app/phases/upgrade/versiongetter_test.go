/*
Copyright 2023 The Kubernetes Authors.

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
	"errors"
	"reflect"
	"strings"
	"testing"

	appsv1 "k8s.io/api/apps/v1"
	v1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/version"
	fakediscovery "k8s.io/client-go/discovery/fake"
	clientsetfake "k8s.io/client-go/kubernetes/fake"
	clienttesting "k8s.io/client-go/testing"
	componentbaseversion "k8s.io/component-base/version"

	"k8s.io/kubernetes/cmd/kubeadm/app/constants"
	kubeadmutil "k8s.io/kubernetes/cmd/kubeadm/app/util"
)

func TestKubeVersionGetterClusterVersion(t *testing.T) {
	tests := []struct {
		name               string
		version            *version.Info
		discoveryErr       error
		wantClusterVersion string
		wantParsedVersion  string
		wantErr            bool
	}{
		{
			name: "cluster version is valid",
			version: &version.Info{
				GitVersion: "1.20.0",
			},
			wantClusterVersion: "1.20.0",
			wantParsedVersion:  "1.20.0",
			wantErr:            false,
		},
		{
			name:               "cluster version is empty",
			version:            &version.Info{},
			wantClusterVersion: "",
			wantParsedVersion:  "",
			wantErr:            true,
		},
		{
			name: "cluster version is invalid",
			version: &version.Info{
				GitVersion: "invalid-version",
			},
			wantClusterVersion: "",
			wantParsedVersion:  "",
			wantErr:            true,
		},
		{
			name:               "fetching the cluster version fails",
			discoveryErr:       errors.New("couldn't get server version"),
			wantClusterVersion: "",
			wantParsedVersion:  "",
			wantErr:            true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			client := clientsetfake.NewSimpleClientset()
			client.Discovery().(*fakediscovery.FakeDiscovery).FakedServerVersion = tt.version
			if tt.discoveryErr != nil {
				client.PrependReactor("get", "version", func(clienttesting.Action) (bool, runtime.Object, error) {
					return true, nil, tt.discoveryErr
				})
			}

			g := NewKubeVersionGetter(client)
			clusterVersion, parsedVersion, err := g.ClusterVersion()

			if (err != nil) != tt.wantErr {
				t.Errorf("error = %v, wantErr = %v", err, tt.wantErr)
				return
			}
			if clusterVersion != tt.wantClusterVersion {
				t.Errorf("clusterVersion = %v, wantClusterVersion = %v", clusterVersion, tt.wantClusterVersion)
			}
			if tt.wantParsedVersion == "" {
				if parsedVersion != nil {
					t.Errorf("parsedVersion = %v, wantParsedVersion = %v", parsedVersion, tt.wantParsedVersion)
				}
			} else if parsedVersion.String() != tt.wantParsedVersion {
				t.Errorf("parsedVersion = %v, wantParsedVersion = %v", parsedVersion, tt.wantParsedVersion)
			}
		})
	}
}

func TestVersionFromCILabel(t *testing.T) {
	tests := []struct {
		name                 string
		ciVersionLabel       string
		releaseVersion       string
		offlineGetter        bool
		offlineVersion       string
		wrappedStableVersion string
		wantVersion          string
		wantParsedVersion    string
		wantErrContains      string
	}{
		{
			name:              "KubeVersionGetter: version is valid",
			ciVersionLabel:    "v1.28.1",
			wantVersion:       "v1.28.1",
			wantParsedVersion: "1.28.1",
		},
		{
			name:            "KubeVersionGetter: version is invalid",
			ciVersionLabel:  "invalid-version",
			wantErrContains: "couldn't fetch latest test version from the internet",
		},
		{
			name:            "KubeVersionGetter: version is empty",
			wantErrContains: "couldn't fetch latest test version from the internet",
		},
		{
			name:            "KubeVersionGetter: fetched version cannot be parsed",
			ciVersionLabel:  "stable",
			releaseVersion:  "not-a-semantic-version",
			wantErrContains: "couldn't parse latest test version",
		},
		{
			name:                 "OfflineVersionGetter: no version set, delegates to the wrapped getter",
			ciVersionLabel:       "stable",
			offlineGetter:        true,
			wrappedStableVersion: "v1.28.1",
			wantVersion:          "v1.28.1",
			wantParsedVersion:    "1.28.1",
		},
		{
			name:            "OfflineVersionGetter: no version set, the wrapped getter fails",
			ciVersionLabel:  "stable",
			offlineGetter:   true,
			wantErrContains: "fake error",
		},
		{
			name:              "OfflineVersionGetter: version set, the wrapped getter is not used",
			ciVersionLabel:    "stable",
			offlineGetter:     true,
			offlineVersion:    "v1.29.0",
			wantVersion:       "v1.29.0",
			wantParsedVersion: "1.29.0",
		},
		{
			name:            "OfflineVersionGetter: version set, but it is invalid",
			ciVersionLabel:  "stable",
			offlineGetter:   true,
			offlineVersion:  "invalid-version",
			wantErrContains: "couldn't parse version test version",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if tt.releaseVersion != "" {
				originalKubernetesReleaseVersion := kubeadmutil.KubernetesReleaseVersion
				t.Cleanup(func() {
					kubeadmutil.KubernetesReleaseVersion = originalKubernetesReleaseVersion
				})
				kubeadmutil.KubernetesReleaseVersion = func(string) (string, error) {
					return tt.releaseVersion, nil
				}
			}

			g := NewKubeVersionGetter(clientsetfake.NewSimpleClientset())
			if tt.offlineGetter {
				g = NewOfflineVersionGetter(&fakeVersionGetter{stableVersion: tt.wrappedStableVersion}, tt.offlineVersion)
			}

			versionStr, parsedVersion, err := g.VersionFromCILabel(tt.ciVersionLabel, "test version")
			if tt.wantErrContains != "" {
				if err == nil {
					t.Fatalf("expected an error containing %q, got nil", tt.wantErrContains)
				}
				if !strings.Contains(err.Error(), tt.wantErrContains) {
					t.Errorf("error = %v, want it to contain %q", err, tt.wantErrContains)
				}
				if versionStr != "" || parsedVersion != nil {
					t.Errorf("got (%q, %v), want (\"\", nil) on error", versionStr, parsedVersion)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if versionStr != tt.wantVersion {
				t.Errorf("versionStr = %q, want %q", versionStr, tt.wantVersion)
			}
			if parsedVersion == nil {
				t.Fatal("parsedVersion = nil, want a parsed version")
			}
			if parsedVersion.String() != tt.wantParsedVersion {
				t.Errorf("parsedVersion = %q, want %q", parsedVersion.String(), tt.wantParsedVersion)
			}
		})
	}
}

func TestKubeVersionGetterKubeletVersions(t *testing.T) {
	tests := []struct {
		name    string
		nodes   *v1.NodeList
		listErr error
		want    map[string][]string
		wantErr bool
	}{
		{
			name: "kubelet version info exists",
			nodes: &v1.NodeList{
				Items: []v1.Node{
					{
						ObjectMeta: metav1.ObjectMeta{Name: "node1"},
						Status: v1.NodeStatus{
							NodeInfo: v1.NodeSystemInfo{
								KubeletVersion: "v1.28.0",
							},
						},
					},
					{
						ObjectMeta: metav1.ObjectMeta{Name: "node2"},
						Status: v1.NodeStatus{
							NodeInfo: v1.NodeSystemInfo{
								KubeletVersion: "v1.28.1",
							},
						},
					},
					{
						ObjectMeta: metav1.ObjectMeta{Name: "node3"},
						Status: v1.NodeStatus{
							NodeInfo: v1.NodeSystemInfo{
								KubeletVersion: "v1.28.1",
							},
						},
					},
				},
			},
			want: map[string][]string{
				"v1.28.0": {"node1"},
				"v1.28.1": {"node2", "node3"},
			},
			wantErr: false,
		},
		{
			name: "kubelet version info is empty",
			nodes: &v1.NodeList{
				Items: []v1.Node{
					{
						ObjectMeta: metav1.ObjectMeta{Name: "node2"},
						Status:     v1.NodeStatus{},
					},
					{
						ObjectMeta: metav1.ObjectMeta{Name: "node3"},
						Status:     v1.NodeStatus{},
					},
				},
			},
			want: map[string][]string{
				"": {"node2", "node3"},
			},
			wantErr: false,
		},
		{
			name:    "node list is empty",
			nodes:   &v1.NodeList{},
			want:    map[string][]string{},
			wantErr: false,
		},
		{
			name:    "listing nodes fails",
			nodes:   &v1.NodeList{},
			listErr: errors.New("list nodes error"),
			wantErr: true,
		},
	}
	for _, tt := range tests {
		client := clientsetfake.NewSimpleClientset()
		t.Run(tt.name, func(t *testing.T) {
			for _, node := range tt.nodes.Items {
				err := client.Tracker().Create(schema.GroupVersionResource{Version: "v1", Resource: "nodes"}, &node, "")
				if err != nil {
					t.Fatal(err)
				}
			}
			if tt.listErr != nil {
				client.PrependReactor("list", "nodes", func(clienttesting.Action) (bool, runtime.Object, error) {
					return true, nil, tt.listErr
				})
			}
			g := NewKubeVersionGetter(client)
			got, err := g.KubeletVersions()
			if (err != nil) != tt.wantErr {
				t.Errorf("error = %v, wantErr = %v", err, tt.wantErr)
				return
			}
			if !reflect.DeepEqual(got, tt.want) {
				t.Errorf("got = %v, want = %v", got, tt.want)
			}
		})
	}
}

func TestKubeVersionGetterKubeadmVersion(t *testing.T) {
	g := NewKubeVersionGetter(clientsetfake.NewSimpleClientset())

	versionStr, parsedVersion, err := g.KubeadmVersion()
	if err != nil {
		// Unit tests are normally run without a valid build version, so parsing it fails.
		if versionStr != "" {
			t.Errorf("versionStr = %q, want an empty string on error", versionStr)
		}
		if parsedVersion != nil {
			t.Errorf("parsedVersion = %v, want nil on error", parsedVersion)
		}
		if !strings.Contains(err.Error(), "couldn't parse kubeadm version") {
			t.Errorf("error = %v, want it to contain %q", err, "couldn't parse kubeadm version")
		}
		return
	}
	if wantVersion := componentbaseversion.Get().String(); versionStr != wantVersion {
		t.Errorf("versionStr = %q, want %q", versionStr, wantVersion)
	}
	if parsedVersion == nil {
		t.Error("parsedVersion = nil, want a parsed version")
	}
}

func TestKubeVersionGetterDNSAddonVersion(t *testing.T) {
	dnsDeployment := func(name, image string) *appsv1.Deployment {
		return &appsv1.Deployment{
			ObjectMeta: metav1.ObjectMeta{
				Name:      name,
				Namespace: metav1.NamespaceSystem,
				Labels:    map[string]string{"k8s-app": "kube-dns"},
			},
			Spec: appsv1.DeploymentSpec{
				Template: v1.PodTemplateSpec{
					Spec: v1.PodSpec{
						Containers: []v1.Container{{Name: "coredns", Image: image}},
					},
				},
			},
		}
	}
	tests := []struct {
		name        string
		deployments []*appsv1.Deployment
		listErr     error
		want        string
		wantErr     bool
	}{
		{
			name: "no DNS deployment",
		},
		{
			name: "single DNS deployment",
			deployments: []*appsv1.Deployment{
				dnsDeployment("coredns", "registry.k8s.io/coredns/coredns:v1.11.1"),
			},
			want: "v1.11.1",
		},
		{
			name: "multiple DNS deployments",
			deployments: []*appsv1.Deployment{
				dnsDeployment("coredns", "registry.k8s.io/coredns/coredns:v1.11.1"),
				dnsDeployment("kube-dns", "registry.k8s.io/kube-dns/kube-dns:v1.0.0"),
			},
			wantErr: true,
		},
		{
			name:    "listing deployments fails",
			listErr: errors.New("list deployments error"),
			wantErr: true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			objs := make([]runtime.Object, 0, len(tt.deployments))
			for _, deployment := range tt.deployments {
				objs = append(objs, deployment)
			}
			client := clientsetfake.NewSimpleClientset(objs...)
			if tt.listErr != nil {
				client.PrependReactor("list", "deployments", func(clienttesting.Action) (bool, runtime.Object, error) {
					return true, nil, tt.listErr
				})
			}

			g := NewKubeVersionGetter(client)
			got, err := g.DNSAddonVersion()
			if (err != nil) != tt.wantErr {
				t.Errorf("error = %v, wantErr = %v", err, tt.wantErr)
				return
			}
			if got != tt.want {
				t.Errorf("got = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestKubeVersionGetterComponentVersions(t *testing.T) {
	controlPlanePod := func(name, nodeName, image string) *v1.Pod {
		return &v1.Pod{
			ObjectMeta: metav1.ObjectMeta{
				Name:      name,
				Namespace: metav1.NamespaceSystem,
				Labels: map[string]string{
					"component": "kube-apiserver",
					"tier":      constants.ControlPlaneTier,
				},
			},
			Spec: v1.PodSpec{
				NodeName:   nodeName,
				Containers: []v1.Container{{Name: "kube-apiserver", Image: image}},
			},
		}
	}
	tests := []struct {
		name    string
		pods    []*v1.Pod
		listErr error
		want    map[string][]string
		wantErr bool
	}{
		{
			name: "same version on multiple nodes",
			pods: []*v1.Pod{
				controlPlanePod("kube-apiserver-node1", "node1", "registry.k8s.io/kube-apiserver:v1.28.1"),
				controlPlanePod("kube-apiserver-node2", "node2", "registry.k8s.io/kube-apiserver:v1.28.1"),
			},
			want: map[string][]string{
				"v1.28.1": {"node1", "node2"},
			},
		},
		{
			name: "different versions",
			pods: []*v1.Pod{
				controlPlanePod("kube-apiserver-node1", "node1", "registry.k8s.io/kube-apiserver:v1.28.1"),
				controlPlanePod("kube-apiserver-node2", "node2", "registry.k8s.io/kube-apiserver:v1.28.2"),
			},
			want: map[string][]string{
				"v1.28.1": {"node1"},
				"v1.28.2": {"node2"},
			},
		},
		{
			name: "image tag containing build metadata",
			pods: []*v1.Pod{
				controlPlanePod("kube-apiserver-node1", "node1", "registry.k8s.io/kube-apiserver:v1.28.1_build.1"),
			},
			want: map[string][]string{
				"v1.28.1+build.1": {"node1"},
			},
		},
		{
			name: "no control plane pods",
			want: map[string][]string{},
		},
		{
			name:    "listing pods fails",
			listErr: errors.New("list pods error"),
			wantErr: true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			objs := make([]runtime.Object, 0, len(tt.pods))
			for _, pod := range tt.pods {
				objs = append(objs, pod)
			}
			client := clientsetfake.NewSimpleClientset(objs...)
			if tt.listErr != nil {
				client.PrependReactor("list", "pods", func(clienttesting.Action) (bool, runtime.Object, error) {
					return true, nil, tt.listErr
				})
			}

			g := NewKubeVersionGetter(client)
			got, err := g.ComponentVersions("kube-apiserver")
			if (err != nil) != tt.wantErr {
				t.Errorf("error = %v, wantErr = %v", err, tt.wantErr)
				return
			}
			if !reflect.DeepEqual(got, tt.want) {
				t.Errorf("got = %v, want = %v", got, tt.want)
			}
		})
	}
}
