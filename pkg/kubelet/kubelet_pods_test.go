/*
Copyright 2016 The Kubernetes Authors.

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

package kubelet

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"math"
	"os"
	"os/user"
	"path/filepath"
	"reflect"
	goruntime "runtime"
	"slices"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"
	v1 "k8s.io/api/core/v1"
	apiequality "k8s.io/apimachinery/pkg/api/equality"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/apimachinery/pkg/util/version"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	core "k8s.io/client-go/testing"
	"k8s.io/client-go/tools/record"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	"k8s.io/component-base/metrics/legacyregistry"
	"k8s.io/component-base/metrics/testutil"
	runtimeapi "k8s.io/cri-api/pkg/apis/runtime/v1"
	"k8s.io/cri-streaming/pkg/streaming/portforward"
	"k8s.io/cri-streaming/pkg/streaming/remotecommand"
	"k8s.io/klog/v2"
	"k8s.io/ktesting"
	podutil "k8s.io/kubernetes/pkg/api/v1/pod"
	_ "k8s.io/kubernetes/pkg/apis/core/install"
	"k8s.io/kubernetes/pkg/features"
	"k8s.io/kubernetes/pkg/kubelet/cm"
	cmtesting "k8s.io/kubernetes/pkg/kubelet/cm/testing"
	kubecontainer "k8s.io/kubernetes/pkg/kubelet/container"
	containertest "k8s.io/kubernetes/pkg/kubelet/container/testing"
	"k8s.io/kubernetes/pkg/kubelet/metrics"
	"k8s.io/kubernetes/pkg/kubelet/network/dns"
	"k8s.io/kubernetes/pkg/kubelet/prober"
	"k8s.io/kubernetes/pkg/kubelet/prober/results"
	"k8s.io/kubernetes/pkg/kubelet/secret"
	kubetypes "k8s.io/kubernetes/pkg/kubelet/types"
	"k8s.io/kubernetes/pkg/volume"
	volumeutil "k8s.io/kubernetes/pkg/volume/util"
	"k8s.io/kubernetes/pkg/volume/util/hostutil"
	"k8s.io/kubernetes/pkg/volume/util/subpath"
	netutils "k8s.io/utils/net"
	"k8s.io/utils/ptr"
)

var containerRestartPolicyAlways = v1.ContainerRestartPolicyAlways

func TestNodeHostsFileContent(t *testing.T) {
	testCases := []struct {
		hostsFileName            string
		hostAliases              []v1.HostAlias
		rawHostsFileContent      string
		expectedHostsFileContent string
	}{
		{
			hostsFileName: "hosts_test_file1",
			hostAliases:   []v1.HostAlias{},
			rawHostsFileContent: `# hosts file for testing.
127.0.0.1	localhost
::1	localhost ip6-localhost ip6-loopback
fe00::0	ip6-localnet
fe00::0	ip6-mcastprefix
fe00::1	ip6-allnodes
fe00::2	ip6-allrouters
123.45.67.89	some.domain
`,
			expectedHostsFileContent: `# Kubernetes-managed hosts file (host network).
# hosts file for testing.
127.0.0.1	localhost
::1	localhost ip6-localhost ip6-loopback
fe00::0	ip6-localnet
fe00::0	ip6-mcastprefix
fe00::1	ip6-allnodes
fe00::2	ip6-allrouters
123.45.67.89	some.domain
`,
		},
		{
			hostsFileName: "hosts_test_file2",
			hostAliases:   []v1.HostAlias{},
			rawHostsFileContent: `# another hosts file for testing.
127.0.0.1	localhost
::1	localhost ip6-localhost ip6-loopback
fe00::0	ip6-localnet
fe00::0	ip6-mcastprefix
fe00::1	ip6-allnodes
fe00::2	ip6-allrouters
12.34.56.78	another.domain
`,
			expectedHostsFileContent: `# Kubernetes-managed hosts file (host network).
# another hosts file for testing.
127.0.0.1	localhost
::1	localhost ip6-localhost ip6-loopback
fe00::0	ip6-localnet
fe00::0	ip6-mcastprefix
fe00::1	ip6-allnodes
fe00::2	ip6-allrouters
12.34.56.78	another.domain
`,
		},
		{
			hostsFileName: "hosts_test_file1_with_host_aliases",
			hostAliases: []v1.HostAlias{
				{IP: "123.45.67.89", Hostnames: []string{"foo", "bar", "baz"}},
			},
			rawHostsFileContent: `# hosts file for testing.
127.0.0.1	localhost
::1	localhost ip6-localhost ip6-loopback
fe00::0	ip6-localnet
fe00::0	ip6-mcastprefix
fe00::1	ip6-allnodes
fe00::2	ip6-allrouters
123.45.67.89	some.domain
`,
			expectedHostsFileContent: `# Kubernetes-managed hosts file (host network).
# hosts file for testing.
127.0.0.1	localhost
::1	localhost ip6-localhost ip6-loopback
fe00::0	ip6-localnet
fe00::0	ip6-mcastprefix
fe00::1	ip6-allnodes
fe00::2	ip6-allrouters
123.45.67.89	some.domain

# Entries added by HostAliases.
123.45.67.89	foo	bar	baz
`,
		},
		{
			hostsFileName: "hosts_test_file2_with_host_aliases",
			hostAliases: []v1.HostAlias{
				{IP: "123.45.67.89", Hostnames: []string{"foo", "bar", "baz"}},
				{IP: "45.67.89.123", Hostnames: []string{"park", "doo", "boo"}},
			},
			rawHostsFileContent: `# another hosts file for testing.
127.0.0.1	localhost
::1	localhost ip6-localhost ip6-loopback
fe00::0	ip6-localnet
fe00::0	ip6-mcastprefix
fe00::1	ip6-allnodes
fe00::2	ip6-allrouters
12.34.56.78	another.domain
`,
			expectedHostsFileContent: `# Kubernetes-managed hosts file (host network).
# another hosts file for testing.
127.0.0.1	localhost
::1	localhost ip6-localhost ip6-loopback
fe00::0	ip6-localnet
fe00::0	ip6-mcastprefix
fe00::1	ip6-allnodes
fe00::2	ip6-allrouters
12.34.56.78	another.domain

# Entries added by HostAliases.
123.45.67.89	foo	bar	baz
45.67.89.123	park	doo	boo
`,
		},
	}

	for _, testCase := range testCases {
		t.Run(testCase.hostsFileName, func(t *testing.T) {
			tmpdir, err := writeHostsFile(testCase.hostsFileName, testCase.rawHostsFileContent)
			require.NoError(t, err, "could not create a temp hosts file")
			defer os.RemoveAll(tmpdir)

			actualContent, fileReadErr := nodeHostsFileContent(filepath.Join(tmpdir, testCase.hostsFileName), testCase.hostAliases)
			require.NoError(t, fileReadErr, "could not create read hosts file")
			assert.Equal(t, testCase.expectedHostsFileContent, string(actualContent), "hosts file content not expected")
		})
	}
}

// writeHostsFile will write a hosts file into a temporary dir, and return that dir.
// Caller is responsible for deleting the dir and its contents.
func writeHostsFile(filename string, cfg string) (string, error) {
	tmpdir, err := os.MkdirTemp("", "kubelet=kubelet_pods_test.go=")
	if err != nil {
		return "", err
	}
	return tmpdir, os.WriteFile(filepath.Join(tmpdir, filename), []byte(cfg), 0644)
}

func TestManagedHostsFileContent(t *testing.T) {
	testCases := []struct {
		hostIPs         []string
		hostName        string
		hostDomainName  string
		hostAliases     []v1.HostAlias
		expectedContent string
	}{
		{
			hostIPs:     []string{"123.45.67.89"},
			hostName:    "podFoo",
			hostAliases: []v1.HostAlias{},
			expectedContent: `# Kubernetes-managed hosts file.
127.0.0.1	localhost
::1	localhost ip6-localhost ip6-loopback
fe00::0	ip6-localnet
fe00::0	ip6-mcastprefix
fe00::1	ip6-allnodes
fe00::2	ip6-allrouters
123.45.67.89	podFoo
`,
		},
		{
			hostIPs:        []string{"203.0.113.1"},
			hostName:       "podFoo",
			hostDomainName: "domainFoo",
			hostAliases:    []v1.HostAlias{},
			expectedContent: `# Kubernetes-managed hosts file.
127.0.0.1	localhost
::1	localhost ip6-localhost ip6-loopback
fe00::0	ip6-localnet
fe00::0	ip6-mcastprefix
fe00::1	ip6-allnodes
fe00::2	ip6-allrouters
203.0.113.1	podFoo.domainFoo	podFoo
`,
		},
		{
			hostIPs:        []string{"203.0.113.1"},
			hostName:       "podFoo",
			hostDomainName: "domainFoo",
			hostAliases: []v1.HostAlias{
				{IP: "123.45.67.89", Hostnames: []string{"foo", "bar", "baz"}},
			},
			expectedContent: `# Kubernetes-managed hosts file.
127.0.0.1	localhost
::1	localhost ip6-localhost ip6-loopback
fe00::0	ip6-localnet
fe00::0	ip6-mcastprefix
fe00::1	ip6-allnodes
fe00::2	ip6-allrouters
203.0.113.1	podFoo.domainFoo	podFoo

# Entries added by HostAliases.
123.45.67.89	foo	bar	baz
`,
		},
		{
			hostIPs:        []string{"203.0.113.1"},
			hostName:       "podFoo",
			hostDomainName: "domainFoo",
			hostAliases: []v1.HostAlias{
				{IP: "123.45.67.89", Hostnames: []string{"foo", "bar", "baz"}},
				{IP: "45.67.89.123", Hostnames: []string{"park", "doo", "boo"}},
			},
			expectedContent: `# Kubernetes-managed hosts file.
127.0.0.1	localhost
::1	localhost ip6-localhost ip6-loopback
fe00::0	ip6-localnet
fe00::0	ip6-mcastprefix
fe00::1	ip6-allnodes
fe00::2	ip6-allrouters
203.0.113.1	podFoo.domainFoo	podFoo

# Entries added by HostAliases.
123.45.67.89	foo	bar	baz
45.67.89.123	park	doo	boo
`,
		},
		{
			hostIPs:        []string{"203.0.113.1", "fd00::6"},
			hostName:       "podFoo",
			hostDomainName: "domainFoo",
			hostAliases:    []v1.HostAlias{},
			expectedContent: `# Kubernetes-managed hosts file.
127.0.0.1	localhost
::1	localhost ip6-localhost ip6-loopback
fe00::0	ip6-localnet
fe00::0	ip6-mcastprefix
fe00::1	ip6-allnodes
fe00::2	ip6-allrouters
203.0.113.1	podFoo.domainFoo	podFoo
fd00::6	podFoo.domainFoo	podFoo
`,
		},
	}

	for _, testCase := range testCases {
		actualContent := managedHostsFileContent(testCase.hostIPs, testCase.hostName, testCase.hostDomainName, testCase.hostAliases)
		assert.Equal(t, testCase.expectedContent, string(actualContent), "hosts file content not expected")
	}
}

func TestRunInContainerNoSuchPod(t *testing.T) {
	tCtx := ktesting.Init(t)
	testKubelet := newTestKubelet(t, false /* controllerAttachDetachEnabled */)
	defer testKubelet.Cleanup()
	kubelet := testKubelet.kubelet
	fakeRuntime := testKubelet.fakeRuntime
	fakeRuntime.PodList = []*containertest.FakePod{}

	podName := "podFoo"
	podNamespace := "nsFoo"
	containerName := "containerFoo"
	output, err := kubelet.RunInContainer(
		tCtx,
		kubecontainer.GetPodFullName(&v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: podName, Namespace: podNamespace}}),
		"",
		containerName,
		[]string{"ls"})
	assert.Error(t, err)
	assert.Nil(t, output, "output should be nil")
}

func TestRunInContainer(t *testing.T) {
	tCtx := ktesting.Init(t)
	for _, testError := range []error{nil, errors.New("bar")} {
		testKubelet := newTestKubelet(t, false /* controllerAttachDetachEnabled */)
		defer testKubelet.Cleanup()
		kubelet := testKubelet.kubelet
		fakeRuntime := testKubelet.fakeRuntime
		fakeCommandRunner := containertest.FakeContainerCommandRunner{
			Err:    testError,
			Stdout: "foo",
		}
		kubelet.runner = &fakeCommandRunner

		containerID := kubecontainer.ContainerID{Type: "test", ID: "abc1234"}
		fakeRuntime.PodList = []*containertest.FakePod{
			{Pod: &kubecontainer.Pod{
				ID:        "12345678",
				Name:      "podFoo",
				Namespace: "nsFoo",
				Containers: []*kubecontainer.Container{
					{Name: "containerFoo",
						ID: containerID,
					},
				},
			}},
		}
		cmd := []string{"ls"}
		actualOutput, err := kubelet.RunInContainer(tCtx, "podFoo_nsFoo", "", "containerFoo", cmd)
		assert.Equal(t, containerID, fakeCommandRunner.ContainerID, "(testError=%v) ID", testError)
		assert.Equal(t, cmd, fakeCommandRunner.Cmd, "(testError=%v) command", testError)
		// this isn't 100% foolproof as a bug in a real CommandRunner where it fails to copy to stdout/stderr wouldn't be caught by this test
		assert.Equal(t, "foo", string(actualOutput), "(testError=%v) output", testError)
		assert.Equal(t, testError, err, "(testError=%v) err", testError)
	}
}

type testServiceLister struct {
	services []*v1.Service
}

func (ls testServiceLister) List(labels.Selector) ([]*v1.Service, error) {
	return ls.services, nil
}

type envs []kubecontainer.EnvVar

func (e envs) Len() int {
	return len(e)
}

func (e envs) Swap(i, j int) { e[i], e[j] = e[j], e[i] }

func (e envs) Less(i, j int) bool { return e[i].Name < e[j].Name }

func buildService(name, namespace, clusterIP, protocol string, port int) *v1.Service {
	return &v1.Service{
		ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: namespace},
		Spec: v1.ServiceSpec{
			Ports: []v1.ServicePort{{
				Protocol: v1.Protocol(protocol),
				Port:     int32(port),
			}},
			ClusterIP: clusterIP,
		},
	}
}

func TestMakeEnvironmentVariables(t *testing.T) {
	tCtx := ktesting.Init(t)
	trueVal := true
	services := []*v1.Service{
		buildService("kubernetes", metav1.NamespaceDefault, "1.2.3.1", "TCP", 8081),
		buildService("test", "test1", "1.2.3.3", "TCP", 8083),
		buildService("kubernetes", "test2", "1.2.3.4", "TCP", 8084),
		buildService("test", "test2", "1.2.3.5", "TCP", 8085),
		buildService("test", "test2", "None", "TCP", 8085),
		buildService("test", "test2", "", "TCP", 8085),
		buildService("not-special", metav1.NamespaceDefault, "1.2.3.8", "TCP", 8088),
		buildService("not-special", metav1.NamespaceDefault, "None", "TCP", 8088),
		buildService("not-special", metav1.NamespaceDefault, "", "TCP", 8088),
	}

	trueValue := true
	falseValue := false
	testCases := []struct {
		name               string                 // the name of the test case
		ns                 string                 // the namespace to generate environment for
		enableServiceLinks *bool                  // enabling service links
		container          *v1.Container          // the container to use
		nilLister          bool                   // whether the lister should be nil
		staticPod          bool                   // whether the pod should be a static pod (versus an API pod)
		unsyncedServices   bool                   // whether the services should NOT be synced
		configMap          *v1.ConfigMap          // an optional ConfigMap to pull from
		secret             *v1.Secret             // an optional Secret to pull from
		podIPs             []string               // the pod IPs
		expectedEnvs       []kubecontainer.EnvVar // a set of expected environment vars
		expectedError      bool                   // does the test fail
		expectedEvent      string                 // does the test emit an event
	}{
		{
			name:               "if services aren't synced, non-static pods should fail",
			ns:                 "test1",
			enableServiceLinks: &falseValue,
			container:          &v1.Container{Env: []v1.EnvVar{}},
			nilLister:          false,
			staticPod:          false,
			unsyncedServices:   true,
			expectedEnvs:       []kubecontainer.EnvVar{},
			expectedError:      true,
		},
		{
			name:               "if services aren't synced, static pods should succeed", // if there is no service
			ns:                 "test1",
			enableServiceLinks: &falseValue,
			container:          &v1.Container{Env: []v1.EnvVar{}},
			nilLister:          false,
			staticPod:          true,
			unsyncedServices:   true,
		},
		{
			name:               "api server = Y, kubelet = Y",
			ns:                 "test1",
			enableServiceLinks: &falseValue,
			container: &v1.Container{
				Env: []v1.EnvVar{
					{Name: "FOO", Value: "BAR"},
					{Name: "TEST_SERVICE_HOST", Value: "1.2.3.3"},
					{Name: "TEST_SERVICE_PORT", Value: "8083"},
					{Name: "TEST_PORT", Value: "tcp://1.2.3.3:8083"},
					{Name: "TEST_PORT_8083_TCP", Value: "tcp://1.2.3.3:8083"},
					{Name: "TEST_PORT_8083_TCP_PROTO", Value: "tcp"},
					{Name: "TEST_PORT_8083_TCP_PORT", Value: "8083"},
					{Name: "TEST_PORT_8083_TCP_ADDR", Value: "1.2.3.3"},
				},
			},
			nilLister: false,
			expectedEnvs: []kubecontainer.EnvVar{
				{Name: "FOO", Value: "BAR"},
				{Name: "TEST_SERVICE_HOST", Value: "1.2.3.3"},
				{Name: "TEST_SERVICE_PORT", Value: "8083"},
				{Name: "TEST_PORT", Value: "tcp://1.2.3.3:8083"},
				{Name: "TEST_PORT_8083_TCP", Value: "tcp://1.2.3.3:8083"},
				{Name: "TEST_PORT_8083_TCP_PROTO", Value: "tcp"},
				{Name: "TEST_PORT_8083_TCP_PORT", Value: "8083"},
				{Name: "TEST_PORT_8083_TCP_ADDR", Value: "1.2.3.3"},
				{Name: "KUBERNETES_SERVICE_PORT", Value: "8081"},
				{Name: "KUBERNETES_SERVICE_HOST", Value: "1.2.3.1"},
				{Name: "KUBERNETES_PORT", Value: "tcp://1.2.3.1:8081"},
				{Name: "KUBERNETES_PORT_8081_TCP", Value: "tcp://1.2.3.1:8081"},
				{Name: "KUBERNETES_PORT_8081_TCP_PROTO", Value: "tcp"},
				{Name: "KUBERNETES_PORT_8081_TCP_PORT", Value: "8081"},
				{Name: "KUBERNETES_PORT_8081_TCP_ADDR", Value: "1.2.3.1"},
			},
		},
		{
			name:               "api server = Y, kubelet = N",
			ns:                 "test1",
			enableServiceLinks: &falseValue,
			container: &v1.Container{
				Env: []v1.EnvVar{
					{Name: "FOO", Value: "BAR"},
					{Name: "TEST_SERVICE_HOST", Value: "1.2.3.3"},
					{Name: "TEST_SERVICE_PORT", Value: "8083"},
					{Name: "TEST_PORT", Value: "tcp://1.2.3.3:8083"},
					{Name: "TEST_PORT_8083_TCP", Value: "tcp://1.2.3.3:8083"},
					{Name: "TEST_PORT_8083_TCP_PROTO", Value: "tcp"},
					{Name: "TEST_PORT_8083_TCP_PORT", Value: "8083"},
					{Name: "TEST_PORT_8083_TCP_ADDR", Value: "1.2.3.3"},
				},
			},
			nilLister: true,
			expectedEnvs: []kubecontainer.EnvVar{
				{Name: "FOO", Value: "BAR"},
				{Name: "TEST_SERVICE_HOST", Value: "1.2.3.3"},
				{Name: "TEST_SERVICE_PORT", Value: "8083"},
				{Name: "TEST_PORT", Value: "tcp://1.2.3.3:8083"},
				{Name: "TEST_PORT_8083_TCP", Value: "tcp://1.2.3.3:8083"},
				{Name: "TEST_PORT_8083_TCP_PROTO", Value: "tcp"},
				{Name: "TEST_PORT_8083_TCP_PORT", Value: "8083"},
				{Name: "TEST_PORT_8083_TCP_ADDR", Value: "1.2.3.3"},
			},
		},
		{
			name:               "api server = N; kubelet = Y",
			ns:                 "test1",
			enableServiceLinks: &falseValue,
			container: &v1.Container{
				Env: []v1.EnvVar{
					{Name: "FOO", Value: "BAZ"},
				},
			},
			nilLister: false,
			expectedEnvs: []kubecontainer.EnvVar{
				{Name: "FOO", Value: "BAZ"},
				{Name: "KUBERNETES_SERVICE_HOST", Value: "1.2.3.1"},
				{Name: "KUBERNETES_SERVICE_PORT", Value: "8081"},
				{Name: "KUBERNETES_PORT", Value: "tcp://1.2.3.1:8081"},
				{Name: "KUBERNETES_PORT_8081_TCP", Value: "tcp://1.2.3.1:8081"},
				{Name: "KUBERNETES_PORT_8081_TCP_PROTO", Value: "tcp"},
				{Name: "KUBERNETES_PORT_8081_TCP_PORT", Value: "8081"},
				{Name: "KUBERNETES_PORT_8081_TCP_ADDR", Value: "1.2.3.1"},
			},
		},
		{
			name:               "api server = N; kubelet = Y; service env vars",
			ns:                 "test1",
			enableServiceLinks: &trueValue,
			container: &v1.Container{
				Env: []v1.EnvVar{
					{Name: "FOO", Value: "BAZ"},
				},
			},
			nilLister: false,
			expectedEnvs: []kubecontainer.EnvVar{
				{Name: "FOO", Value: "BAZ"},
				{Name: "TEST_SERVICE_HOST", Value: "1.2.3.3"},
				{Name: "TEST_SERVICE_PORT", Value: "8083"},
				{Name: "TEST_PORT", Value: "tcp://1.2.3.3:8083"},
				{Name: "TEST_PORT_8083_TCP", Value: "tcp://1.2.3.3:8083"},
				{Name: "TEST_PORT_8083_TCP_PROTO", Value: "tcp"},
				{Name: "TEST_PORT_8083_TCP_PORT", Value: "8083"},
				{Name: "TEST_PORT_8083_TCP_ADDR", Value: "1.2.3.3"},
				{Name: "KUBERNETES_SERVICE_HOST", Value: "1.2.3.1"},
				{Name: "KUBERNETES_SERVICE_PORT", Value: "8081"},
				{Name: "KUBERNETES_PORT", Value: "tcp://1.2.3.1:8081"},
				{Name: "KUBERNETES_PORT_8081_TCP", Value: "tcp://1.2.3.1:8081"},
				{Name: "KUBERNETES_PORT_8081_TCP_PROTO", Value: "tcp"},
				{Name: "KUBERNETES_PORT_8081_TCP_PORT", Value: "8081"},
				{Name: "KUBERNETES_PORT_8081_TCP_ADDR", Value: "1.2.3.1"},
			},
		},
		{
			name:               "master service in pod ns",
			ns:                 "test2",
			enableServiceLinks: &falseValue,
			container: &v1.Container{
				Env: []v1.EnvVar{
					{Name: "FOO", Value: "ZAP"},
				},
			},
			nilLister: false,
			expectedEnvs: []kubecontainer.EnvVar{
				{Name: "FOO", Value: "ZAP"},
				{Name: "KUBERNETES_SERVICE_HOST", Value: "1.2.3.1"},
				{Name: "KUBERNETES_SERVICE_PORT", Value: "8081"},
				{Name: "KUBERNETES_PORT", Value: "tcp://1.2.3.1:8081"},
				{Name: "KUBERNETES_PORT_8081_TCP", Value: "tcp://1.2.3.1:8081"},
				{Name: "KUBERNETES_PORT_8081_TCP_PROTO", Value: "tcp"},
				{Name: "KUBERNETES_PORT_8081_TCP_PORT", Value: "8081"},
				{Name: "KUBERNETES_PORT_8081_TCP_ADDR", Value: "1.2.3.1"},
			},
		},
		{
			name:               "master service in pod ns, service env vars",
			ns:                 "test2",
			enableServiceLinks: &trueValue,
			container: &v1.Container{
				Env: []v1.EnvVar{
					{Name: "FOO", Value: "ZAP"},
				},
			},
			nilLister: false,
			expectedEnvs: []kubecontainer.EnvVar{
				{Name: "FOO", Value: "ZAP"},
				{Name: "TEST_SERVICE_HOST", Value: "1.2.3.5"},
				{Name: "TEST_SERVICE_PORT", Value: "8085"},
				{Name: "TEST_PORT", Value: "tcp://1.2.3.5:8085"},
				{Name: "TEST_PORT_8085_TCP", Value: "tcp://1.2.3.5:8085"},
				{Name: "TEST_PORT_8085_TCP_PROTO", Value: "tcp"},
				{Name: "TEST_PORT_8085_TCP_PORT", Value: "8085"},
				{Name: "TEST_PORT_8085_TCP_ADDR", Value: "1.2.3.5"},
				{Name: "KUBERNETES_SERVICE_HOST", Value: "1.2.3.4"},
				{Name: "KUBERNETES_SERVICE_PORT", Value: "8084"},
				{Name: "KUBERNETES_PORT", Value: "tcp://1.2.3.4:8084"},
				{Name: "KUBERNETES_PORT_8084_TCP", Value: "tcp://1.2.3.4:8084"},
				{Name: "KUBERNETES_PORT_8084_TCP_PROTO", Value: "tcp"},
				{Name: "KUBERNETES_PORT_8084_TCP_PORT", Value: "8084"},
				{Name: "KUBERNETES_PORT_8084_TCP_ADDR", Value: "1.2.3.4"},
			},
		},
		{
			name:               "pod in master service ns",
			ns:                 metav1.NamespaceDefault,
			enableServiceLinks: &falseValue,
			container:          &v1.Container{},
			nilLister:          false,
			expectedEnvs: []kubecontainer.EnvVar{
				{Name: "KUBERNETES_SERVICE_HOST", Value: "1.2.3.1"},
				{Name: "KUBERNETES_SERVICE_PORT", Value: "8081"},
				{Name: "KUBERNETES_PORT", Value: "tcp://1.2.3.1:8081"},
				{Name: "KUBERNETES_PORT_8081_TCP", Value: "tcp://1.2.3.1:8081"},
				{Name: "KUBERNETES_PORT_8081_TCP_PROTO", Value: "tcp"},
				{Name: "KUBERNETES_PORT_8081_TCP_PORT", Value: "8081"},
				{Name: "KUBERNETES_PORT_8081_TCP_ADDR", Value: "1.2.3.1"},
			},
		},
		{
			name:               "pod in master service ns, service env vars",
			ns:                 metav1.NamespaceDefault,
			enableServiceLinks: &trueValue,
			container:          &v1.Container{},
			nilLister:          false,
			expectedEnvs: []kubecontainer.EnvVar{
				{Name: "NOT_SPECIAL_SERVICE_HOST", Value: "1.2.3.8"},
				{Name: "NOT_SPECIAL_SERVICE_PORT", Value: "8088"},
				{Name: "NOT_SPECIAL_PORT", Value: "tcp://1.2.3.8:8088"},
				{Name: "NOT_SPECIAL_PORT_8088_TCP", Value: "tcp://1.2.3.8:8088"},
				{Name: "NOT_SPECIAL_PORT_8088_TCP_PROTO", Value: "tcp"},
				{Name: "NOT_SPECIAL_PORT_8088_TCP_PORT", Value: "8088"},
				{Name: "NOT_SPECIAL_PORT_8088_TCP_ADDR", Value: "1.2.3.8"},
				{Name: "KUBERNETES_SERVICE_HOST", Value: "1.2.3.1"},
				{Name: "KUBERNETES_SERVICE_PORT", Value: "8081"},
				{Name: "KUBERNETES_PORT", Value: "tcp://1.2.3.1:8081"},
				{Name: "KUBERNETES_PORT_8081_TCP", Value: "tcp://1.2.3.1:8081"},
				{Name: "KUBERNETES_PORT_8081_TCP_PROTO", Value: "tcp"},
				{Name: "KUBERNETES_PORT_8081_TCP_PORT", Value: "8081"},
				{Name: "KUBERNETES_PORT_8081_TCP_ADDR", Value: "1.2.3.1"},
			},
		},
		{
			name:               "downward api pod",
			ns:                 "downward-api",
			enableServiceLinks: &falseValue,
			container: &v1.Container{
				Env: []v1.EnvVar{
					{
						Name: "POD_NAME",
						ValueFrom: &v1.EnvVarSource{
							FieldRef: &v1.ObjectFieldSelector{
								APIVersion: "v1",
								FieldPath:  "metadata.name",
							},
						},
					},
					{
						Name: "POD_NAMESPACE",
						ValueFrom: &v1.EnvVarSource{
							FieldRef: &v1.ObjectFieldSelector{
								APIVersion: "v1",
								FieldPath:  "metadata.namespace",
							},
						},
					},
					{
						Name: "POD_NODE_NAME",
						ValueFrom: &v1.EnvVarSource{
							FieldRef: &v1.ObjectFieldSelector{
								APIVersion: "v1",
								FieldPath:  "spec.nodeName",
							},
						},
					},
					{
						Name: "POD_SERVICE_ACCOUNT_NAME",
						ValueFrom: &v1.EnvVarSource{
							FieldRef: &v1.ObjectFieldSelector{
								APIVersion: "v1",
								FieldPath:  "spec.serviceAccountName",
							},
						},
					},
					{
						Name: "POD_IP",
						ValueFrom: &v1.EnvVarSource{
							FieldRef: &v1.ObjectFieldSelector{
								APIVersion: "v1",
								FieldPath:  "status.podIP",
							},
						},
					},
					{
						Name: "POD_IPS",
						ValueFrom: &v1.EnvVarSource{
							FieldRef: &v1.ObjectFieldSelector{
								APIVersion: "v1",
								FieldPath:  "status.podIPs",
							},
						},
					},
					{
						Name: "HOST_IP",
						ValueFrom: &v1.EnvVarSource{
							FieldRef: &v1.ObjectFieldSelector{
								APIVersion: "v1",
								FieldPath:  "status.hostIP",
							},
						},
					},
					{
						Name: "HOST_IPS",
						ValueFrom: &v1.EnvVarSource{
							FieldRef: &v1.ObjectFieldSelector{
								APIVersion: "v1",
								FieldPath:  "status.hostIPs",
							},
						},
					},
				},
			},
			podIPs:    []string{"1.2.3.4", "fd00::6"},
			nilLister: true,
			expectedEnvs: []kubecontainer.EnvVar{
				{Name: "POD_NAME", Value: "dapi-test-pod-name"},
				{Name: "POD_NAMESPACE", Value: "downward-api"},
				{Name: "POD_NODE_NAME", Value: "node-name"},
				{Name: "POD_SERVICE_ACCOUNT_NAME", Value: "special"},
				{Name: "POD_IP", Value: "1.2.3.4"},
				{Name: "POD_IPS", Value: "1.2.3.4,fd00::6"},
				{Name: "HOST_IP", Value: testKubeletHostIP},
				{Name: "HOST_IPS", Value: testKubeletHostIP + "," + testKubeletHostIPv6},
			},
		},
		{
			name:               "env expansion",
			ns:                 "test1",
			enableServiceLinks: &falseValue,
			container: &v1.Container{
				Env: []v1.EnvVar{
					{
						Name:  "TEST_LITERAL",
						Value: "test-test-test",
					},
					{
						Name: "POD_NAME",
						ValueFrom: &v1.EnvVarSource{
							FieldRef: &v1.ObjectFieldSelector{
								APIVersion: "v1", //legacyscheme.Registry.GroupOrDie(v1.GroupName).GroupVersion.String(),
								FieldPath:  "metadata.name",
							},
						},
					},
					{
						Name:  "OUT_OF_ORDER_TEST",
						Value: "$(OUT_OF_ORDER_TARGET)",
					},
					{
						Name:  "OUT_OF_ORDER_TARGET",
						Value: "FOO",
					},
					{
						Name: "EMPTY_VAR",
					},
					{
						Name:  "EMPTY_TEST",
						Value: "foo-$(EMPTY_VAR)",
					},
					{
						Name:  "POD_NAME_TEST2",
						Value: "test2-$(POD_NAME)",
					},
					{
						Name:  "POD_NAME_TEST3",
						Value: "$(POD_NAME_TEST2)-3",
					},
					{
						Name:  "LITERAL_TEST",
						Value: "literal-$(TEST_LITERAL)",
					},
					{
						Name:  "TEST_UNDEFINED",
						Value: "$(UNDEFINED_VAR)",
					},
				},
			},
			nilLister: false,
			expectedEnvs: []kubecontainer.EnvVar{
				{
					Name:  "TEST_LITERAL",
					Value: "test-test-test",
				},
				{
					Name:  "POD_NAME",
					Value: "dapi-test-pod-name",
				},
				{
					Name:  "POD_NAME_TEST2",
					Value: "test2-dapi-test-pod-name",
				},
				{
					Name:  "POD_NAME_TEST3",
					Value: "test2-dapi-test-pod-name-3",
				},
				{
					Name:  "LITERAL_TEST",
					Value: "literal-test-test-test",
				},
				{
					Name:  "OUT_OF_ORDER_TEST",
					Value: "$(OUT_OF_ORDER_TARGET)",
				},
				{
					Name:  "OUT_OF_ORDER_TARGET",
					Value: "FOO",
				},
				{
					Name:  "TEST_UNDEFINED",
					Value: "$(UNDEFINED_VAR)",
				},
				{
					Name: "EMPTY_VAR",
				},
				{
					Name:  "EMPTY_TEST",
					Value: "foo-",
				},
				{
					Name:  "KUBERNETES_SERVICE_HOST",
					Value: "1.2.3.1",
				},
				{
					Name:  "KUBERNETES_SERVICE_PORT",
					Value: "8081",
				},
				{
					Name:  "KUBERNETES_PORT",
					Value: "tcp://1.2.3.1:8081",
				},
				{
					Name:  "KUBERNETES_PORT_8081_TCP",
					Value: "tcp://1.2.3.1:8081",
				},
				{
					Name:  "KUBERNETES_PORT_8081_TCP_PROTO",
					Value: "tcp",
				},
				{
					Name:  "KUBERNETES_PORT_8081_TCP_PORT",
					Value: "8081",
				},
				{
					Name:  "KUBERNETES_PORT_8081_TCP_ADDR",
					Value: "1.2.3.1",
				},
			},
		},
		{
			name:               "env expansion, service env vars",
			ns:                 "test1",
			enableServiceLinks: &trueValue,
			container: &v1.Container{
				Env: []v1.EnvVar{
					{
						Name:  "TEST_LITERAL",
						Value: "test-test-test",
					},
					{
						Name: "POD_NAME",
						ValueFrom: &v1.EnvVarSource{
							FieldRef: &v1.ObjectFieldSelector{
								APIVersion: "v1",
								FieldPath:  "metadata.name",
							},
						},
					},
					{
						Name:  "OUT_OF_ORDER_TEST",
						Value: "$(OUT_OF_ORDER_TARGET)",
					},
					{
						Name:  "OUT_OF_ORDER_TARGET",
						Value: "FOO",
					},
					{
						Name: "EMPTY_VAR",
					},
					{
						Name:  "EMPTY_TEST",
						Value: "foo-$(EMPTY_VAR)",
					},
					{
						Name:  "POD_NAME_TEST2",
						Value: "test2-$(POD_NAME)",
					},
					{
						Name:  "POD_NAME_TEST3",
						Value: "$(POD_NAME_TEST2)-3",
					},
					{
						Name:  "LITERAL_TEST",
						Value: "literal-$(TEST_LITERAL)",
					},
					{
						Name:  "SERVICE_VAR_TEST",
						Value: "$(TEST_SERVICE_HOST):$(TEST_SERVICE_PORT)",
					},
					{
						Name:  "TEST_UNDEFINED",
						Value: "$(UNDEFINED_VAR)",
					},
				},
			},
			nilLister: false,
			expectedEnvs: []kubecontainer.EnvVar{
				{
					Name:  "TEST_LITERAL",
					Value: "test-test-test",
				},
				{
					Name:  "POD_NAME",
					Value: "dapi-test-pod-name",
				},
				{
					Name:  "POD_NAME_TEST2",
					Value: "test2-dapi-test-pod-name",
				},
				{
					Name:  "POD_NAME_TEST3",
					Value: "test2-dapi-test-pod-name-3",
				},
				{
					Name:  "LITERAL_TEST",
					Value: "literal-test-test-test",
				},
				{
					Name:  "TEST_SERVICE_HOST",
					Value: "1.2.3.3",
				},
				{
					Name:  "TEST_SERVICE_PORT",
					Value: "8083",
				},
				{
					Name:  "TEST_PORT",
					Value: "tcp://1.2.3.3:8083",
				},
				{
					Name:  "TEST_PORT_8083_TCP",
					Value: "tcp://1.2.3.3:8083",
				},
				{
					Name:  "TEST_PORT_8083_TCP_PROTO",
					Value: "tcp",
				},
				{
					Name:  "TEST_PORT_8083_TCP_PORT",
					Value: "8083",
				},
				{
					Name:  "TEST_PORT_8083_TCP_ADDR",
					Value: "1.2.3.3",
				},
				{
					Name:  "SERVICE_VAR_TEST",
					Value: "1.2.3.3:8083",
				},
				{
					Name:  "OUT_OF_ORDER_TEST",
					Value: "$(OUT_OF_ORDER_TARGET)",
				},
				{
					Name:  "OUT_OF_ORDER_TARGET",
					Value: "FOO",
				},
				{
					Name:  "TEST_UNDEFINED",
					Value: "$(UNDEFINED_VAR)",
				},
				{
					Name: "EMPTY_VAR",
				},
				{
					Name:  "EMPTY_TEST",
					Value: "foo-",
				},
				{
					Name:  "KUBERNETES_SERVICE_HOST",
					Value: "1.2.3.1",
				},
				{
					Name:  "KUBERNETES_SERVICE_PORT",
					Value: "8081",
				},
				{
					Name:  "KUBERNETES_PORT",
					Value: "tcp://1.2.3.1:8081",
				},
				{
					Name:  "KUBERNETES_PORT_8081_TCP",
					Value: "tcp://1.2.3.1:8081",
				},
				{
					Name:  "KUBERNETES_PORT_8081_TCP_PROTO",
					Value: "tcp",
				},
				{
					Name:  "KUBERNETES_PORT_8081_TCP_PORT",
					Value: "8081",
				},
				{
					Name:  "KUBERNETES_PORT_8081_TCP_ADDR",
					Value: "1.2.3.1",
				},
			},
		},
		{
			name:               "configmapkeyref_missing_optional",
			ns:                 "test",
			enableServiceLinks: &falseValue,
			container: &v1.Container{
				Env: []v1.EnvVar{
					{
						Name: "POD_NAME",
						ValueFrom: &v1.EnvVarSource{
							ConfigMapKeyRef: &v1.ConfigMapKeySelector{
								LocalObjectReference: v1.LocalObjectReference{Name: "missing-config-map"},
								Key:                  "key",
								Optional:             &trueVal,
							},
						},
					},
				},
			},
			expectedEnvs: []kubecontainer.EnvVar{
				{Name: "KUBERNETES_SERVICE_HOST", Value: "1.2.3.1"},
				{Name: "KUBERNETES_SERVICE_PORT", Value: "8081"},
				{Name: "KUBERNETES_PORT", Value: "tcp://1.2.3.1:8081"},
				{Name: "KUBERNETES_PORT_8081_TCP", Value: "tcp://1.2.3.1:8081"},
				{Name: "KUBERNETES_PORT_8081_TCP_PROTO", Value: "tcp"},
				{Name: "KUBERNETES_PORT_8081_TCP_PORT", Value: "8081"},
				{Name: "KUBERNETES_PORT_8081_TCP_ADDR", Value: "1.2.3.1"},
			},
		},
		{
			name:               "configmapkeyref_missing_key_optional",
			ns:                 "test",
			enableServiceLinks: &falseValue,
			container: &v1.Container{
				Env: []v1.EnvVar{
					{
						Name: "POD_NAME",
						ValueFrom: &v1.EnvVarSource{
							ConfigMapKeyRef: &v1.ConfigMapKeySelector{
								LocalObjectReference: v1.LocalObjectReference{Name: "test-config-map"},
								Key:                  "key",
								Optional:             &trueVal,
							},
						},
					},
				},
			},
			nilLister: true,
			configMap: &v1.ConfigMap{
				ObjectMeta: metav1.ObjectMeta{
					Namespace: "test1",
					Name:      "test-configmap",
				},
				Data: map[string]string{
					"a": "b",
				},
			},
			expectedEnvs: nil,
		},
		{
			name:               "secretkeyref_missing_optional",
			ns:                 "test",
			enableServiceLinks: &falseValue,
			container: &v1.Container{
				Env: []v1.EnvVar{
					{
						Name: "POD_NAME",
						ValueFrom: &v1.EnvVarSource{
							SecretKeyRef: &v1.SecretKeySelector{
								LocalObjectReference: v1.LocalObjectReference{Name: "missing-secret"},
								Key:                  "key",
								Optional:             &trueVal,
							},
						},
					},
				},
			},
			expectedEnvs: []kubecontainer.EnvVar{
				{Name: "KUBERNETES_SERVICE_HOST", Value: "1.2.3.1"},
				{Name: "KUBERNETES_SERVICE_PORT", Value: "8081"},
				{Name: "KUBERNETES_PORT", Value: "tcp://1.2.3.1:8081"},
				{Name: "KUBERNETES_PORT_8081_TCP", Value: "tcp://1.2.3.1:8081"},
				{Name: "KUBERNETES_PORT_8081_TCP_PROTO", Value: "tcp"},
				{Name: "KUBERNETES_PORT_8081_TCP_PORT", Value: "8081"},
				{Name: "KUBERNETES_PORT_8081_TCP_ADDR", Value: "1.2.3.1"},
			},
		},
		{
			name:               "secretkeyref_missing_key_optional",
			ns:                 "test",
			enableServiceLinks: &falseValue,
			container: &v1.Container{
				Env: []v1.EnvVar{
					{
						Name: "POD_NAME",
						ValueFrom: &v1.EnvVarSource{
							SecretKeyRef: &v1.SecretKeySelector{
								LocalObjectReference: v1.LocalObjectReference{Name: "test-secret"},
								Key:                  "key",
								Optional:             &trueVal,
							},
						},
					},
				},
			},
			nilLister: true,
			secret: &v1.Secret{
				ObjectMeta: metav1.ObjectMeta{
					Namespace: "test1",
					Name:      "test-secret",
				},
				Data: map[string][]byte{
					"a": []byte("b"),
				},
			},
			expectedEnvs: nil,
		},
		{
			name:               "configmap",
			ns:                 "test1",
			enableServiceLinks: &falseValue,
			container: &v1.Container{
				EnvFrom: []v1.EnvFromSource{
					{
						ConfigMapRef: &v1.ConfigMapEnvSource{LocalObjectReference: v1.LocalObjectReference{Name: "test-config-map"}},
					},
					{
						Prefix:       "p_",
						ConfigMapRef: &v1.ConfigMapEnvSource{LocalObjectReference: v1.LocalObjectReference{Name: "test-config-map"}},
					},
				},
				Env: []v1.EnvVar{
					{
						Name:  "TEST_LITERAL",
						Value: "test-test-test",
					},
					{
						Name:  "EXPANSION_TEST",
						Value: "$(REPLACE_ME)",
					},
					{
						Name:  "DUPE_TEST",
						Value: "ENV_VAR",
					},
				},
			},
			nilLister: false,
			configMap: &v1.ConfigMap{
				ObjectMeta: metav1.ObjectMeta{
					Namespace: "test1",
					Name:      "test-configmap",
				},
				Data: map[string]string{
					"REPLACE_ME": "FROM_CONFIG_MAP",
					"DUPE_TEST":  "CONFIG_MAP",
				},
			},
			expectedEnvs: []kubecontainer.EnvVar{
				{
					Name:  "TEST_LITERAL",
					Value: "test-test-test",
				},
				{
					Name:  "REPLACE_ME",
					Value: "FROM_CONFIG_MAP",
				},
				{
					Name:  "EXPANSION_TEST",
					Value: "FROM_CONFIG_MAP",
				},
				{
					Name:  "DUPE_TEST",
					Value: "ENV_VAR",
				},
				{
					Name:  "p_REPLACE_ME",
					Value: "FROM_CONFIG_MAP",
				},
				{
					Name:  "p_DUPE_TEST",
					Value: "CONFIG_MAP",
				},
				{
					Name:  "KUBERNETES_SERVICE_HOST",
					Value: "1.2.3.1",
				},
				{
					Name:  "KUBERNETES_SERVICE_PORT",
					Value: "8081",
				},
				{
					Name:  "KUBERNETES_PORT",
					Value: "tcp://1.2.3.1:8081",
				},
				{
					Name:  "KUBERNETES_PORT_8081_TCP",
					Value: "tcp://1.2.3.1:8081",
				},
				{
					Name:  "KUBERNETES_PORT_8081_TCP_PROTO",
					Value: "tcp",
				},
				{
					Name:  "KUBERNETES_PORT_8081_TCP_PORT",
					Value: "8081",
				},
				{
					Name:  "KUBERNETES_PORT_8081_TCP_ADDR",
					Value: "1.2.3.1",
				},
			},
		},
		{
			name:               "configmap allow prefix to start with a digital",
			ns:                 "test1",
			enableServiceLinks: &falseValue,
			container: &v1.Container{
				EnvFrom: []v1.EnvFromSource{
					{
						ConfigMapRef: &v1.ConfigMapEnvSource{LocalObjectReference: v1.LocalObjectReference{Name: "test-config-map"}},
					},
					{
						Prefix:       "1_",
						ConfigMapRef: &v1.ConfigMapEnvSource{LocalObjectReference: v1.LocalObjectReference{Name: "test-config-map"}},
					},
				},
				Env: []v1.EnvVar{
					{
						Name:  "TEST_LITERAL",
						Value: "test-test-test",
					},
					{
						Name:  "EXPANSION_TEST",
						Value: "$(REPLACE_ME)",
					},
					{
						Name:  "DUPE_TEST",
						Value: "ENV_VAR",
					},
				},
			},
			nilLister: false,
			configMap: &v1.ConfigMap{
				ObjectMeta: metav1.ObjectMeta{
					Namespace: "test1",
					Name:      "test-configmap",
				},
				Data: map[string]string{
					"REPLACE_ME": "FROM_CONFIG_MAP",
					"DUPE_TEST":  "CONFIG_MAP",
				},
			},
			expectedEnvs: []kubecontainer.EnvVar{
				{
					Name:  "TEST_LITERAL",
					Value: "test-test-test",
				},
				{
					Name:  "REPLACE_ME",
					Value: "FROM_CONFIG_MAP",
				},
				{
					Name:  "EXPANSION_TEST",
					Value: "FROM_CONFIG_MAP",
				},
				{
					Name:  "DUPE_TEST",
					Value: "ENV_VAR",
				},
				{
					Name:  "1_REPLACE_ME",
					Value: "FROM_CONFIG_MAP",
				},
				{
					Name:  "1_DUPE_TEST",
					Value: "CONFIG_MAP",
				},
				{
					Name:  "KUBERNETES_SERVICE_HOST",
					Value: "1.2.3.1",
				},
				{
					Name:  "KUBERNETES_SERVICE_PORT",
					Value: "8081",
				},
				{
					Name:  "KUBERNETES_PORT",
					Value: "tcp://1.2.3.1:8081",
				},
				{
					Name:  "KUBERNETES_PORT_8081_TCP",
					Value: "tcp://1.2.3.1:8081",
				},
				{
					Name:  "KUBERNETES_PORT_8081_TCP_PROTO",
					Value: "tcp",
				},
				{
					Name:  "KUBERNETES_PORT_8081_TCP_PORT",
					Value: "8081",
				},
				{
					Name:  "KUBERNETES_PORT_8081_TCP_ADDR",
					Value: "1.2.3.1",
				},
			},
		},
		{
			name:               "configmap, service env vars",
			ns:                 "test1",
			enableServiceLinks: &trueValue,
			container: &v1.Container{
				EnvFrom: []v1.EnvFromSource{
					{
						ConfigMapRef: &v1.ConfigMapEnvSource{LocalObjectReference: v1.LocalObjectReference{Name: "test-config-map"}},
					},
					{
						Prefix:       "p_",
						ConfigMapRef: &v1.ConfigMapEnvSource{LocalObjectReference: v1.LocalObjectReference{Name: "test-config-map"}},
					},
				},
				Env: []v1.EnvVar{
					{
						Name:  "TEST_LITERAL",
						Value: "test-test-test",
					},
					{
						Name:  "EXPANSION_TEST",
						Value: "$(REPLACE_ME)",
					},
					{
						Name:  "DUPE_TEST",
						Value: "ENV_VAR",
					},
				},
			},
			nilLister: false,
			configMap: &v1.ConfigMap{
				ObjectMeta: metav1.ObjectMeta{
					Namespace: "test1",
					Name:      "test-configmap",
				},
				Data: map[string]string{
					"REPLACE_ME": "FROM_CONFIG_MAP",
					"DUPE_TEST":  "CONFIG_MAP",
				},
			},
			expectedEnvs: []kubecontainer.EnvVar{
				{
					Name:  "TEST_LITERAL",
					Value: "test-test-test",
				},
				{
					Name:  "TEST_SERVICE_HOST",
					Value: "1.2.3.3",
				},
				{
					Name:  "TEST_SERVICE_PORT",
					Value: "8083",
				},
				{
					Name:  "TEST_PORT",
					Value: "tcp://1.2.3.3:8083",
				},
				{
					Name:  "TEST_PORT_8083_TCP",
					Value: "tcp://1.2.3.3:8083",
				},
				{
					Name:  "TEST_PORT_8083_TCP_PROTO",
					Value: "tcp",
				},
				{
					Name:  "TEST_PORT_8083_TCP_PORT",
					Value: "8083",
				},
				{
					Name:  "TEST_PORT_8083_TCP_ADDR",
					Value: "1.2.3.3",
				},
				{
					Name:  "REPLACE_ME",
					Value: "FROM_CONFIG_MAP",
				},
				{
					Name:  "EXPANSION_TEST",
					Value: "FROM_CONFIG_MAP",
				},
				{
					Name:  "DUPE_TEST",
					Value: "ENV_VAR",
				},
				{
					Name:  "p_REPLACE_ME",
					Value: "FROM_CONFIG_MAP",
				},
				{
					Name:  "p_DUPE_TEST",
					Value: "CONFIG_MAP",
				},
				{
					Name:  "KUBERNETES_SERVICE_HOST",
					Value: "1.2.3.1",
				},
				{
					Name:  "KUBERNETES_SERVICE_PORT",
					Value: "8081",
				},
				{
					Name:  "KUBERNETES_PORT",
					Value: "tcp://1.2.3.1:8081",
				},
				{
					Name:  "KUBERNETES_PORT_8081_TCP",
					Value: "tcp://1.2.3.1:8081",
				},
				{
					Name:  "KUBERNETES_PORT_8081_TCP_PROTO",
					Value: "tcp",
				},
				{
					Name:  "KUBERNETES_PORT_8081_TCP_PORT",
					Value: "8081",
				},
				{
					Name:  "KUBERNETES_PORT_8081_TCP_ADDR",
					Value: "1.2.3.1",
				},
			},
		},
		{
			name:               "configmap_missing",
			ns:                 "test1",
			enableServiceLinks: &falseValue,
			container: &v1.Container{
				EnvFrom: []v1.EnvFromSource{
					{ConfigMapRef: &v1.ConfigMapEnvSource{LocalObjectReference: v1.LocalObjectReference{Name: "test-config-map"}}},
				},
			},
			expectedError: true,
		},
		{
			name:               "configmap_missing_optional",
			ns:                 "test",
			enableServiceLinks: &falseValue,
			container: &v1.Container{
				EnvFrom: []v1.EnvFromSource{
					{ConfigMapRef: &v1.ConfigMapEnvSource{
						Optional:             &trueVal,
						LocalObjectReference: v1.LocalObjectReference{Name: "missing-config-map"}}},
				},
			},
			expectedEnvs: []kubecontainer.EnvVar{
				{Name: "KUBERNETES_SERVICE_HOST", Value: "1.2.3.1"},
				{Name: "KUBERNETES_SERVICE_PORT", Value: "8081"},
				{Name: "KUBERNETES_PORT", Value: "tcp://1.2.3.1:8081"},
				{Name: "KUBERNETES_PORT_8081_TCP", Value: "tcp://1.2.3.1:8081"},
				{Name: "KUBERNETES_PORT_8081_TCP_PROTO", Value: "tcp"},
				{Name: "KUBERNETES_PORT_8081_TCP_PORT", Value: "8081"},
				{Name: "KUBERNETES_PORT_8081_TCP_ADDR", Value: "1.2.3.1"},
			},
		},
		{
			name:               "configmap_invalid_keys_valid",
			ns:                 "test",
			enableServiceLinks: &falseValue,
			container: &v1.Container{
				EnvFrom: []v1.EnvFromSource{
					{
						Prefix:       "p_",
						ConfigMapRef: &v1.ConfigMapEnvSource{LocalObjectReference: v1.LocalObjectReference{Name: "test-config-map"}},
					},
				},
			},
			configMap: &v1.ConfigMap{
				ObjectMeta: metav1.ObjectMeta{
					Namespace: "test1",
					Name:      "test-configmap",
				},
				Data: map[string]string{
					"1234": "abc",
				},
			},
			expectedEnvs: []kubecontainer.EnvVar{
				{
					Name:  "p_1234",
					Value: "abc",
				},
				{
					Name:  "KUBERNETES_SERVICE_HOST",
					Value: "1.2.3.1",
				},
				{
					Name:  "KUBERNETES_SERVICE_PORT",
					Value: "8081",
				},
				{
					Name:  "KUBERNETES_PORT",
					Value: "tcp://1.2.3.1:8081",
				},
				{
					Name:  "KUBERNETES_PORT_8081_TCP",
					Value: "tcp://1.2.3.1:8081",
				},
				{
					Name:  "KUBERNETES_PORT_8081_TCP_PROTO",
					Value: "tcp",
				},
				{
					Name:  "KUBERNETES_PORT_8081_TCP_PORT",
					Value: "8081",
				},
				{
					Name:  "KUBERNETES_PORT_8081_TCP_ADDR",
					Value: "1.2.3.1",
				},
			},
		},
		{
			name:               "secret",
			ns:                 "test1",
			enableServiceLinks: &falseValue,
			container: &v1.Container{
				EnvFrom: []v1.EnvFromSource{
					{
						SecretRef: &v1.SecretEnvSource{LocalObjectReference: v1.LocalObjectReference{Name: "test-secret"}},
					},
					{
						Prefix:    "p_",
						SecretRef: &v1.SecretEnvSource{LocalObjectReference: v1.LocalObjectReference{Name: "test-secret"}},
					},
				},
				Env: []v1.EnvVar{
					{
						Name:  "TEST_LITERAL",
						Value: "test-test-test",
					},
					{
						Name:  "EXPANSION_TEST",
						Value: "$(REPLACE_ME)",
					},
					{
						Name:  "DUPE_TEST",
						Value: "ENV_VAR",
					},
				},
			},
			nilLister: false,
			secret: &v1.Secret{
				ObjectMeta: metav1.ObjectMeta{
					Namespace: "test1",
					Name:      "test-secret",
				},
				Data: map[string][]byte{
					"REPLACE_ME": []byte("FROM_SECRET"),
					"DUPE_TEST":  []byte("SECRET"),
				},
			},
			expectedEnvs: []kubecontainer.EnvVar{
				{
					Name:  "TEST_LITERAL",
					Value: "test-test-test",
				},
				{
					Name:  "REPLACE_ME",
					Value: "FROM_SECRET",
				},
				{
					Name:  "EXPANSION_TEST",
					Value: "FROM_SECRET",
				},
				{
					Name:  "DUPE_TEST",
					Value: "ENV_VAR",
				},
				{
					Name:  "p_REPLACE_ME",
					Value: "FROM_SECRET",
				},
				{
					Name:  "p_DUPE_TEST",
					Value: "SECRET",
				},
				{
					Name:  "KUBERNETES_SERVICE_HOST",
					Value: "1.2.3.1",
				},
				{
					Name:  "KUBERNETES_SERVICE_PORT",
					Value: "8081",
				},
				{
					Name:  "KUBERNETES_PORT",
					Value: "tcp://1.2.3.1:8081",
				},
				{
					Name:  "KUBERNETES_PORT_8081_TCP",
					Value: "tcp://1.2.3.1:8081",
				},
				{
					Name:  "KUBERNETES_PORT_8081_TCP_PROTO",
					Value: "tcp",
				},
				{
					Name:  "KUBERNETES_PORT_8081_TCP_PORT",
					Value: "8081",
				},
				{
					Name:  "KUBERNETES_PORT_8081_TCP_ADDR",
					Value: "1.2.3.1",
				},
			},
		},
		{
			name:               "secret, service env vars",
			ns:                 "test1",
			enableServiceLinks: &trueValue,
			container: &v1.Container{
				EnvFrom: []v1.EnvFromSource{
					{
						SecretRef: &v1.SecretEnvSource{LocalObjectReference: v1.LocalObjectReference{Name: "test-secret"}},
					},
					{
						Prefix:    "p_",
						SecretRef: &v1.SecretEnvSource{LocalObjectReference: v1.LocalObjectReference{Name: "test-secret"}},
					},
				},
				Env: []v1.EnvVar{
					{
						Name:  "TEST_LITERAL",
						Value: "test-test-test",
					},
					{
						Name:  "EXPANSION_TEST",
						Value: "$(REPLACE_ME)",
					},
					{
						Name:  "DUPE_TEST",
						Value: "ENV_VAR",
					},
				},
			},
			nilLister: false,
			secret: &v1.Secret{
				ObjectMeta: metav1.ObjectMeta{
					Namespace: "test1",
					Name:      "test-secret",
				},
				Data: map[string][]byte{
					"REPLACE_ME": []byte("FROM_SECRET"),
					"DUPE_TEST":  []byte("SECRET"),
				},
			},
			expectedEnvs: []kubecontainer.EnvVar{
				{
					Name:  "TEST_LITERAL",
					Value: "test-test-test",
				},
				{
					Name:  "TEST_SERVICE_HOST",
					Value: "1.2.3.3",
				},
				{
					Name:  "TEST_SERVICE_PORT",
					Value: "8083",
				},
				{
					Name:  "TEST_PORT",
					Value: "tcp://1.2.3.3:8083",
				},
				{
					Name:  "TEST_PORT_8083_TCP",
					Value: "tcp://1.2.3.3:8083",
				},
				{
					Name:  "TEST_PORT_8083_TCP_PROTO",
					Value: "tcp",
				},
				{
					Name:  "TEST_PORT_8083_TCP_PORT",
					Value: "8083",
				},
				{
					Name:  "TEST_PORT_8083_TCP_ADDR",
					Value: "1.2.3.3",
				},
				{
					Name:  "REPLACE_ME",
					Value: "FROM_SECRET",
				},
				{
					Name:  "EXPANSION_TEST",
					Value: "FROM_SECRET",
				},
				{
					Name:  "DUPE_TEST",
					Value: "ENV_VAR",
				},
				{
					Name:  "p_REPLACE_ME",
					Value: "FROM_SECRET",
				},
				{
					Name:  "p_DUPE_TEST",
					Value: "SECRET",
				},
				{
					Name:  "KUBERNETES_SERVICE_HOST",
					Value: "1.2.3.1",
				},
				{
					Name:  "KUBERNETES_SERVICE_PORT",
					Value: "8081",
				},
				{
					Name:  "KUBERNETES_PORT",
					Value: "tcp://1.2.3.1:8081",
				},
				{
					Name:  "KUBERNETES_PORT_8081_TCP",
					Value: "tcp://1.2.3.1:8081",
				},
				{
					Name:  "KUBERNETES_PORT_8081_TCP_PROTO",
					Value: "tcp",
				},
				{
					Name:  "KUBERNETES_PORT_8081_TCP_PORT",
					Value: "8081",
				},
				{
					Name:  "KUBERNETES_PORT_8081_TCP_ADDR",
					Value: "1.2.3.1",
				},
			},
		},
		{
			name:               "secret_missing",
			ns:                 "test1",
			enableServiceLinks: &falseValue,
			container: &v1.Container{
				EnvFrom: []v1.EnvFromSource{
					{SecretRef: &v1.SecretEnvSource{LocalObjectReference: v1.LocalObjectReference{Name: "test-secret"}}},
				},
			},
			expectedError: true,
		},
		{
			name:               "secret_missing_optional",
			ns:                 "test",
			enableServiceLinks: &falseValue,
			container: &v1.Container{
				EnvFrom: []v1.EnvFromSource{
					{SecretRef: &v1.SecretEnvSource{
						LocalObjectReference: v1.LocalObjectReference{Name: "missing-secret"},
						Optional:             &trueVal}},
				},
			},
			expectedEnvs: []kubecontainer.EnvVar{
				{Name: "KUBERNETES_SERVICE_HOST", Value: "1.2.3.1"},
				{Name: "KUBERNETES_SERVICE_PORT", Value: "8081"},
				{Name: "KUBERNETES_PORT", Value: "tcp://1.2.3.1:8081"},
				{Name: "KUBERNETES_PORT_8081_TCP", Value: "tcp://1.2.3.1:8081"},
				{Name: "KUBERNETES_PORT_8081_TCP_PROTO", Value: "tcp"},
				{Name: "KUBERNETES_PORT_8081_TCP_PORT", Value: "8081"},
				{Name: "KUBERNETES_PORT_8081_TCP_ADDR", Value: "1.2.3.1"},
			},
		},
		{
			name:               "secret_invalid_keys_valid",
			ns:                 "test",
			enableServiceLinks: &falseValue,
			container: &v1.Container{
				EnvFrom: []v1.EnvFromSource{
					{
						Prefix:    "p_",
						SecretRef: &v1.SecretEnvSource{LocalObjectReference: v1.LocalObjectReference{Name: "test-secret"}},
					},
				},
			},
			secret: &v1.Secret{
				ObjectMeta: metav1.ObjectMeta{
					Namespace: "test1",
					Name:      "test-secret",
				},
				Data: map[string][]byte{
					"1234.name": []byte("abc"),
				},
			},
			expectedEnvs: []kubecontainer.EnvVar{
				{
					Name:  "p_1234.name",
					Value: "abc",
				},
				{
					Name:  "KUBERNETES_SERVICE_HOST",
					Value: "1.2.3.1",
				},
				{
					Name:  "KUBERNETES_SERVICE_PORT",
					Value: "8081",
				},
				{
					Name:  "KUBERNETES_PORT",
					Value: "tcp://1.2.3.1:8081",
				},
				{
					Name:  "KUBERNETES_PORT_8081_TCP",
					Value: "tcp://1.2.3.1:8081",
				},
				{
					Name:  "KUBERNETES_PORT_8081_TCP_PROTO",
					Value: "tcp",
				},
				{
					Name:  "KUBERNETES_PORT_8081_TCP_PORT",
					Value: "8081",
				},
				{
					Name:  "KUBERNETES_PORT_8081_TCP_ADDR",
					Value: "1.2.3.1",
				},
			},
		},
		{
			name:               "nil_enableServiceLinks",
			ns:                 "test",
			enableServiceLinks: nil,
			container: &v1.Container{
				EnvFrom: []v1.EnvFromSource{
					{
						Prefix:    "p_",
						SecretRef: &v1.SecretEnvSource{LocalObjectReference: v1.LocalObjectReference{Name: "test-secret"}},
					},
				},
			},
			secret: &v1.Secret{
				ObjectMeta: metav1.ObjectMeta{
					Namespace: "test1",
					Name:      "test-secret",
				},
				Data: map[string][]byte{
					"1234.name": []byte("abc"),
				},
			},
			expectedError: true,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			fakeRecorder := record.NewFakeRecorder(1)
			testKubelet := newTestKubelet(t, false /* controllerAttachDetachEnabled */)
			testKubelet.kubelet.recorder = fakeRecorder
			defer testKubelet.Cleanup()
			kl := testKubelet.kubelet
			if tc.nilLister {
				kl.serviceLister = nil
			} else if tc.unsyncedServices {
				kl.serviceLister = testServiceLister{}
				kl.serviceHasSynced = func() bool { return false }
			} else {
				kl.serviceLister = testServiceLister{services}
				kl.serviceHasSynced = func() bool { return true }
			}

			testKubelet.fakeKubeClient.AddReactor("get", "configmaps", func(action core.Action) (bool, runtime.Object, error) {
				var err error
				if tc.configMap == nil {
					err = apierrors.NewNotFound(action.GetResource().GroupResource(), "configmap-name")
				}
				return true, tc.configMap, err
			})
			testKubelet.fakeKubeClient.AddReactor("get", "secrets", func(action core.Action) (bool, runtime.Object, error) {
				var err error
				if tc.secret == nil {
					err = apierrors.NewNotFound(action.GetResource().GroupResource(), "secret-name")
				}
				return true, tc.secret, err
			})

			testKubelet.fakeKubeClient.AddReactor("get", "secrets", func(action core.Action) (bool, runtime.Object, error) {
				var err error
				if tc.secret == nil {
					err = errors.New("no secret defined")
				}
				return true, tc.secret, err
			})

			testPod := &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					Namespace:   tc.ns,
					Name:        "dapi-test-pod-name",
					Annotations: map[string]string{},
				},
				Spec: v1.PodSpec{
					ServiceAccountName: "special",
					NodeName:           "node-name",
					EnableServiceLinks: tc.enableServiceLinks,
				},
			}
			podIP := ""
			if len(tc.podIPs) > 0 {
				podIP = tc.podIPs[0]
			}
			if tc.staticPod {
				testPod.Annotations[kubetypes.ConfigSourceAnnotationKey] = "file"
			}

			result, err := kl.makeEnvironmentVariables(tCtx, testPod, tc.container, podIP, tc.podIPs, kubecontainer.VolumeMap{})
			select {
			case e := <-fakeRecorder.Events:
				assert.Equal(t, tc.expectedEvent, e)
			default:
				assert.Equal(t, "", tc.expectedEvent)
			}
			if tc.expectedError {
				assert.Error(t, err, tc.name)
			} else {
				assert.NoError(t, err, "[%s]", tc.name)

				sort.Sort(envs(result))
				sort.Sort(envs(tc.expectedEnvs))
				assert.Equal(t, tc.expectedEnvs, result, "[%s] env entries", tc.name)
			}
		})

	}
}

func waitingState(cName string) v1.ContainerStatus {
	return waitingStateWithReason(cName, "")
}
func waitingStateWithReason(cName, reason string) v1.ContainerStatus {
	return v1.ContainerStatus{
		Name: cName,
		State: v1.ContainerState{
			Waiting: &v1.ContainerStateWaiting{Reason: reason},
		},
	}
}
func waitingStateWithLastTermination(cName string) v1.ContainerStatus {
	return v1.ContainerStatus{
		Name: cName,
		State: v1.ContainerState{
			Waiting: &v1.ContainerStateWaiting{},
		},
		LastTerminationState: v1.ContainerState{
			Terminated: &v1.ContainerStateTerminated{
				ExitCode: 0,
			},
		},
	}
}
func waitingStateWithNonZeroTermination(cName string) v1.ContainerStatus {
	return v1.ContainerStatus{
		Name: cName,
		State: v1.ContainerState{
			Waiting: &v1.ContainerStateWaiting{},
		},
		LastTerminationState: v1.ContainerState{
			Terminated: &v1.ContainerStateTerminated{
				ExitCode: -1,
			},
		},
	}
}
func waitingStateWithRestartingAllContainers(cName string) v1.ContainerStatus {
	return v1.ContainerStatus{
		Name: cName,
		State: v1.ContainerState{
			Waiting: &v1.ContainerStateWaiting{
				Reason:  RestartingAllContainers,
				Message: "The container is removed because RestartAllContainers in place",
			},
		},
		LastTerminationState: v1.ContainerState{
			Terminated: &v1.ContainerStateTerminated{
				Reason:   RestartingAllContainers,
				Message:  "The container is removed because RestartAllContainers in place",
				ExitCode: 137,
			},
		},
	}
}
func runningState(cName string) v1.ContainerStatus {
	return v1.ContainerStatus{
		Name: cName,
		State: v1.ContainerState{
			Running: &v1.ContainerStateRunning{},
		},
	}
}
func startedState(cName string) v1.ContainerStatus {
	started := true
	return v1.ContainerStatus{
		Name: cName,
		State: v1.ContainerState{
			Running: &v1.ContainerStateRunning{},
		},
		Started: &started,
	}
}
func runningStateWithStartedAt(cName string, startedAt time.Time) v1.ContainerStatus {
	return v1.ContainerStatus{
		Name: cName,
		State: v1.ContainerState{
			Running: &v1.ContainerStateRunning{StartedAt: metav1.Time{Time: startedAt}},
		},
	}
}
func stoppedState(cName string) v1.ContainerStatus {
	return v1.ContainerStatus{
		Name: cName,
		State: v1.ContainerState{
			Terminated: &v1.ContainerStateTerminated{},
		},
	}
}
func succeededState(cName string) v1.ContainerStatus {
	return v1.ContainerStatus{
		Name: cName,
		State: v1.ContainerState{
			Terminated: &v1.ContainerStateTerminated{
				ExitCode: 0,
			},
		},
	}
}
func failedState(cName string) v1.ContainerStatus {
	return v1.ContainerStatus{
		Name: cName,
		State: v1.ContainerState{
			Terminated: &v1.ContainerStateTerminated{
				ExitCode: -1,
			},
		},
	}
}
func failedStateWithExitCode(cName string, exitCode int32) v1.ContainerStatus {
	return v1.ContainerStatus{
		Name: cName,
		State: v1.ContainerState{
			Terminated: &v1.ContainerStateTerminated{
				ExitCode: exitCode,
			},
		},
	}
}
func waitingWithLastTerminationUnknown(cName string, restartCount int32) v1.ContainerStatus {
	return v1.ContainerStatus{
		Name: cName,
		State: v1.ContainerState{
			Waiting: &v1.ContainerStateWaiting{Reason: "ContainerCreating"},
		},
		LastTerminationState: v1.ContainerState{
			Terminated: &v1.ContainerStateTerminated{
				Reason:   kubecontainer.ContainerReasonStatusUnknown,
				Message:  "The container could not be located when the pod was deleted.  The container used to be Running",
				ExitCode: 137,
			},
		},
		RestartCount: restartCount,
	}
}
func ready(status v1.ContainerStatus) v1.ContainerStatus {
	status.Ready = true
	return status
}
func withID(status v1.ContainerStatus, id string) v1.ContainerStatus {
	status.ContainerID = id
	return status
}
func withRestartCount(status v1.ContainerStatus, restartCount int32) v1.ContainerStatus {
	status.RestartCount = restartCount
	return status
}
func withLastTerminationState(status v1.ContainerStatus, lastState v1.ContainerState) v1.ContainerStatus {
	status.LastTerminationState = lastState
	return status
}

func TestPodPhaseWithRestartAlways(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	desiredState := v1.PodSpec{
		NodeName: "machine",
		Containers: []v1.Container{
			{Name: "containerA"},
			{Name: "containerB"},
		},
		RestartPolicy: v1.RestartPolicyAlways,
	}

	tests := []struct {
		pod           *v1.Pod
		podIsTerminal bool
		status        v1.PodPhase
		test          string
	}{
		{
			&v1.Pod{Spec: desiredState, Status: v1.PodStatus{}},
			false,
			v1.PodPending,
			"waiting",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
						runningState("containerB"),
					},
				},
			},
			false,
			v1.PodRunning,
			"all running",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						stoppedState("containerA"),
						stoppedState("containerB"),
					},
				},
			},
			false,
			v1.PodRunning,
			"all stopped with restart always",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						succeededState("containerA"),
						succeededState("containerB"),
					},
				},
			},
			true,
			v1.PodSucceeded,
			"all succeeded with restart always, but the pod is terminal",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						succeededState("containerA"),
						failedState("containerB"),
					},
				},
			},
			true,
			v1.PodFailed,
			"all stopped with restart always, but the pod is terminal",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
						stoppedState("containerB"),
					},
				},
			},
			false,
			v1.PodRunning,
			"mixed state #1 with restart always",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
					},
				},
			},
			false,
			v1.PodPending,
			"mixed state #2 with restart always",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
						waitingState("containerB"),
					},
				},
			},
			false,
			v1.PodPending,
			"mixed state #3 with restart always",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
						waitingStateWithLastTermination("containerB"),
					},
				},
			},
			false,
			v1.PodRunning,
			"backoff crashloop container with restart always",
		},
	}
	for _, test := range tests {
		status := getPhase(logger, test.pod, test.pod.Status.ContainerStatuses, test.podIsTerminal, false, "")
		assert.Equal(t, test.status, status, "[test %s]", test.test)
	}
}

func TestPodPhaseWithRestartAlwaysInitContainers(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	desiredState := v1.PodSpec{
		NodeName: "machine",
		InitContainers: []v1.Container{
			{Name: "containerX"},
		},
		Containers: []v1.Container{
			{Name: "containerA"},
			{Name: "containerB"},
		},
		RestartPolicy: v1.RestartPolicyAlways,
	}

	tests := []struct {
		pod    *v1.Pod
		status v1.PodPhase
		test   string
	}{
		{&v1.Pod{Spec: desiredState, Status: v1.PodStatus{}}, v1.PodPending, "empty, waiting"},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						runningState("containerX"),
					},
				},
			},
			v1.PodPending,
			"init container running",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						failedState("containerX"),
					},
				},
			},
			v1.PodPending,
			"init container terminated non-zero",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						waitingStateWithLastTermination("containerX"),
					},
				},
			},
			v1.PodPending,
			"init container waiting, terminated zero",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						waitingStateWithNonZeroTermination("containerX"),
					},
				},
			},
			v1.PodPending,
			"init container waiting, terminated non-zero",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						waitingState("containerX"),
					},
				},
			},
			v1.PodPending,
			"init container waiting, not terminated",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						succeededState("containerX"),
					},
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
						runningState("containerB"),
					},
				},
			},
			v1.PodRunning,
			"init container succeeded",
		},
	}
	for _, test := range tests {
		statusInfo := test.pod.Status.InitContainerStatuses
		statusInfo = append(statusInfo, test.pod.Status.ContainerStatuses...)
		status := getPhase(logger, test.pod, statusInfo, false, false, "")
		assert.Equal(t, test.status, status, "[test %s]", test.test)
	}
}

func TestPodPhaseWithRestartAlwaysRestartableInitContainers(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	desiredState := v1.PodSpec{
		NodeName: "machine",
		InitContainers: []v1.Container{
			{Name: "containerX", RestartPolicy: &containerRestartPolicyAlways},
		},
		Containers: []v1.Container{
			{Name: "containerA"},
			{Name: "containerB"},
		},
		RestartPolicy: v1.RestartPolicyAlways,
	}

	tests := []struct {
		pod               *v1.Pod
		podIsTerminal     bool
		podHasInitialized bool
		status            v1.PodPhase
		test              string
	}{
		{&v1.Pod{Spec: desiredState, Status: v1.PodStatus{}}, false, false, v1.PodPending, "empty, waiting"},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						runningState("containerX"),
					},
				},
			},
			false,
			false,
			v1.PodPending,
			"restartable init container running",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						stoppedState("containerX"),
					},
				},
			},
			false,
			false,
			v1.PodPending,
			"restartable init container stopped",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						waitingStateWithLastTermination("containerX"),
					},
				},
			},
			false,
			false,
			v1.PodPending,
			"restartable init container waiting, terminated zero",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						waitingStateWithNonZeroTermination("containerX"),
					},
				},
			},
			false,
			false,
			v1.PodPending,
			"restartable init container waiting, terminated non-zero",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						waitingState("containerX"),
					},
				},
			},
			false,
			false,
			v1.PodPending,
			"restartable init container waiting, not terminated",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						startedState("containerX"),
					},
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
					},
				},
			},
			false,
			true,
			v1.PodPending,
			"restartable init container started, 1/2 regular container running",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						startedState("containerX"),
					},
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
						runningState("containerB"),
					},
				},
			},
			false,
			true,
			v1.PodRunning,
			"restartable init container started, all regular containers running",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						runningState("containerX"),
					},
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
						runningState("containerB"),
					},
				},
			},
			false,
			true,
			v1.PodRunning,
			"restartable init container running, all regular containers running",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						stoppedState("containerX"),
					},
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
						runningState("containerB"),
					},
				},
			},
			false,
			true,
			v1.PodRunning,
			"restartable init container stopped, all regular containers running",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						waitingStateWithLastTermination("containerX"),
					},
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
						runningState("containerB"),
					},
				},
			},
			false,
			true,
			v1.PodRunning,
			"backoff crashloop restartable init container, all regular containers running",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						failedState("containerX"),
					},
					ContainerStatuses: []v1.ContainerStatus{
						succeededState("containerA"),
						succeededState("containerB"),
					},
				},
			},
			true,
			true,
			v1.PodSucceeded,
			"all regular containers succeeded and restartable init container failed with restart always, but the pod is terminal",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						succeededState("containerX"),
					},
					ContainerStatuses: []v1.ContainerStatus{
						succeededState("containerA"),
						succeededState("containerB"),
					},
				},
			},
			true,
			true,
			v1.PodSucceeded,
			"all regular containers succeeded and restartable init container succeeded with restart always, but the pod is terminal",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						runningState("containerX"),
					},
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
						runningState("containerB"),
					},
				},
			},
			false,
			false,
			v1.PodPending,
			"re-initializing the pod after the sandbox is recreated",
		},
	}
	for _, test := range tests {
		statusInfo := test.pod.Status.InitContainerStatuses
		statusInfo = append(statusInfo, test.pod.Status.ContainerStatuses...)
		status := getPhase(logger, test.pod, statusInfo, test.podIsTerminal, test.podHasInitialized, "")
		assert.Equal(t, test.status, status, "[test %s]", test.test)
	}
}

func TestPodPhaseWithRestartAlwaysAndPodHasRun(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	desiredState := v1.PodSpec{
		NodeName: "machine",
		InitContainers: []v1.Container{
			{Name: "containerX"},
			{Name: "containerY", RestartPolicy: &containerRestartPolicyAlways},
		},
		Containers: []v1.Container{
			{Name: "containerA"},
		},
		RestartPolicy: v1.RestartPolicyAlways,
	}

	tests := []struct {
		pod               *v1.Pod
		podHasInitialized bool
		status            v1.PodPhase
		test              string
	}{
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						runningState("containerX"),
						runningState("containerY"),
					},
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
					},
				},
			},
			false,
			v1.PodPending,
			"regular init containers, restartable init container and regular container are all running",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						runningState("containerX"),
						runningState("containerY"),
					},
					ContainerStatuses: []v1.ContainerStatus{
						stoppedState("containerA"),
					},
				},
			},
			false,
			v1.PodPending,
			"regular containers is stopped, restartable init container and regular int container are both running",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						succeededState("containerX"),
						runningState("containerY"),
					},
					ContainerStatuses: []v1.ContainerStatus{
						stoppedState("containerA"),
					},
				},
			},
			false,
			v1.PodPending,
			"re-created sandbox: regular init container is succeeded, restartable init container is running, old regular containers is stopped",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						succeededState("containerX"),
						runningState("containerY"),
					},
					ContainerStatuses: []v1.ContainerStatus{
						stoppedState("containerA"),
					},
				},
			},
			true,
			v1.PodRunning,
			"regular init container is succeeded, restartable init container is running, regular containers is stopped",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						succeededState("containerX"),
						runningState("containerY"),
					},
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
					},
				},
			},
			true,
			v1.PodRunning,
			"regular init container is succeeded, restartable init container and regular containers are both running",
		},
	}
	for _, test := range tests {
		statusInfo := test.pod.Status.InitContainerStatuses
		statusInfo = append(statusInfo, test.pod.Status.ContainerStatuses...)
		status := getPhase(logger, test.pod, statusInfo, false, test.podHasInitialized, "")
		assert.Equal(t, test.status, status, "[test %s]", test.test)
	}
}

func TestPodPhaseWithRestartNever(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	desiredState := v1.PodSpec{
		NodeName: "machine",
		Containers: []v1.Container{
			{Name: "containerA"},
			{Name: "containerB"},
		},
		RestartPolicy: v1.RestartPolicyNever,
	}

	tests := []struct {
		pod    *v1.Pod
		status v1.PodPhase
		test   string
	}{
		{&v1.Pod{Spec: desiredState, Status: v1.PodStatus{}}, v1.PodPending, "waiting"},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
						runningState("containerB"),
					},
				},
			},
			v1.PodRunning,
			"all running with restart never",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						succeededState("containerA"),
						succeededState("containerB"),
					},
				},
			},
			v1.PodSucceeded,
			"all succeeded with restart never",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						failedState("containerA"),
						failedState("containerB"),
					},
				},
			},
			v1.PodFailed,
			"all failed with restart never",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
						succeededState("containerB"),
					},
				},
			},
			v1.PodRunning,
			"mixed state #1 with restart never",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
					},
				},
			},
			v1.PodPending,
			"mixed state #2 with restart never",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
						waitingState("containerB"),
					},
				},
			},
			v1.PodPending,
			"mixed state #3 with restart never",
		},
	}
	for _, test := range tests {
		status := getPhase(logger, test.pod, test.pod.Status.ContainerStatuses, false, false, "")
		assert.Equal(t, test.status, status, "[test %s]", test.test)
	}
}

func TestPodPhaseWithRestartNeverInitContainers(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	desiredState := v1.PodSpec{
		NodeName: "machine",
		InitContainers: []v1.Container{
			{Name: "containerX"},
		},
		Containers: []v1.Container{
			{Name: "containerA"},
			{Name: "containerB"},
		},
		RestartPolicy: v1.RestartPolicyNever,
	}

	tests := []struct {
		pod    *v1.Pod
		status v1.PodPhase
		test   string
	}{
		{&v1.Pod{Spec: desiredState, Status: v1.PodStatus{}}, v1.PodPending, "empty, waiting"},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						runningState("containerX"),
					},
				},
			},
			v1.PodPending,
			"init container running",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						failedState("containerX"),
					},
				},
			},
			v1.PodFailed,
			"init container terminated non-zero",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						waitingStateWithLastTermination("containerX"),
					},
				},
			},
			v1.PodPending,
			"init container waiting, terminated zero",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						waitingStateWithNonZeroTermination("containerX"),
					},
				},
			},
			v1.PodFailed,
			"init container waiting, terminated non-zero",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						waitingState("containerX"),
					},
				},
			},
			v1.PodPending,
			"init container waiting, not terminated",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						succeededState("containerX"),
					},
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
						runningState("containerB"),
					},
				},
			},
			v1.PodRunning,
			"init container succeeded",
		},
	}
	for _, test := range tests {
		statusInfo := test.pod.Status.InitContainerStatuses
		statusInfo = append(statusInfo, test.pod.Status.ContainerStatuses...)
		status := getPhase(logger, test.pod, statusInfo, false, false, "")
		assert.Equal(t, test.status, status, "[test %s]", test.test)
	}
}

func TestPodPhaseWithRestartNeverRestartableInitContainers(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	desiredState := v1.PodSpec{
		NodeName: "machine",
		InitContainers: []v1.Container{
			{Name: "containerX", RestartPolicy: &containerRestartPolicyAlways},
		},
		Containers: []v1.Container{
			{Name: "containerA"},
			{Name: "containerB"},
		},
		RestartPolicy: v1.RestartPolicyNever,
	}

	tests := []struct {
		pod               *v1.Pod
		podHasInitialized bool
		status            v1.PodPhase
		test              string
	}{
		{&v1.Pod{Spec: desiredState, Status: v1.PodStatus{}}, false, v1.PodPending, "empty, waiting"},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						runningState("containerX"),
					},
				},
			},
			false,
			v1.PodPending,
			"restartable init container running",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						stoppedState("containerX"),
					},
				},
			},
			false,
			v1.PodPending,
			"restartable init container stopped",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						waitingStateWithLastTermination("containerX"),
					},
				},
			},
			false,
			v1.PodPending,
			"restartable init container waiting, terminated zero",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						waitingStateWithNonZeroTermination("containerX"),
					},
				},
			},
			false,
			v1.PodPending,
			"restartable init container waiting, terminated non-zero",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						waitingState("containerX"),
					},
				},
			},
			false,
			v1.PodPending,
			"restartable init container waiting, not terminated",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						startedState("containerX"),
					},
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
					},
				},
			},
			true,
			v1.PodPending,
			"restartable init container started, one main container running",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						startedState("containerX"),
					},
					ContainerStatuses: []v1.ContainerStatus{
						succeededState("containerA"),
						succeededState("containerB"),
					},
				},
			},
			true,
			v1.PodRunning,
			"restartable init container started, main containers succeeded",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						runningState("containerX"),
					},
					ContainerStatuses: []v1.ContainerStatus{
						succeededState("containerA"),
						succeededState("containerB"),
					},
				},
			},
			true,
			v1.PodRunning,
			"restartable init container re-running, main containers succeeded",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						succeededState("containerX"),
					},
					ContainerStatuses: []v1.ContainerStatus{
						succeededState("containerA"),
						succeededState("containerB"),
					},
				},
			},
			true,
			v1.PodSucceeded,
			"all containers succeeded",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						failedState("containerX"),
					},
					ContainerStatuses: []v1.ContainerStatus{
						succeededState("containerA"),
						succeededState("containerB"),
					},
				},
			},
			true,
			v1.PodSucceeded,
			"restartable init container terminated non-zero, main containers succeeded",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						waitingStateWithLastTermination("containerX"),
					},
					ContainerStatuses: []v1.ContainerStatus{
						succeededState("containerA"),
						succeededState("containerB"),
					},
				},
			},
			true,
			v1.PodSucceeded,
			"backoff crashloop restartable init container, main containers succeeded",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					InitContainerStatuses: []v1.ContainerStatus{
						waitingStateWithNonZeroTermination("containerX"),
					},
					ContainerStatuses: []v1.ContainerStatus{
						succeededState("containerA"),
						succeededState("containerB"),
					},
				},
			},
			true,
			v1.PodSucceeded,
			"backoff crashloop with non-zero restartable init container, main containers succeeded",
		},
	}
	for _, test := range tests {
		statusInfo := test.pod.Status.InitContainerStatuses
		statusInfo = append(statusInfo, test.pod.Status.ContainerStatuses...)
		status := getPhase(logger, test.pod, statusInfo, false, test.podHasInitialized, "")
		assert.Equal(t, test.status, status, "[test %s]", test.test)
	}
}

func TestPodPhaseWithRestartOnFailure(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	desiredState := v1.PodSpec{
		NodeName: "machine",
		Containers: []v1.Container{
			{Name: "containerA"},
			{Name: "containerB"},
		},
		RestartPolicy: v1.RestartPolicyOnFailure,
	}

	tests := []struct {
		pod    *v1.Pod
		status v1.PodPhase
		test   string
	}{
		{&v1.Pod{Spec: desiredState, Status: v1.PodStatus{}}, v1.PodPending, "waiting"},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
						runningState("containerB"),
					},
				},
			},
			v1.PodRunning,
			"all running with restart onfailure",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						succeededState("containerA"),
						succeededState("containerB"),
					},
				},
			},
			v1.PodSucceeded,
			"all succeeded with restart onfailure",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						failedState("containerA"),
						failedState("containerB"),
					},
				},
			},
			v1.PodRunning,
			"all failed with restart never",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
						succeededState("containerB"),
					},
				},
			},
			v1.PodRunning,
			"mixed state #1 with restart onfailure",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
					},
				},
			},
			v1.PodPending,
			"mixed state #2 with restart onfailure",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
						waitingState("containerB"),
					},
				},
			},
			v1.PodPending,
			"mixed state #3 with restart onfailure",
		},
		{
			&v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
						waitingStateWithLastTermination("containerB"),
					},
				},
			},
			v1.PodRunning,
			"backoff crashloop container with restart onfailure",
		},
	}
	for _, test := range tests {
		status := getPhase(logger, test.pod, test.pod.Status.ContainerStatuses, false, false, "")
		assert.Equal(t, test.status, status, "[test %s]", test.test)
	}
}

func TestPodPhaseWithContainerRestartPolicy(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	var (
		containerRestartPolicyAlways    = v1.ContainerRestartPolicyAlways
		containerRestartPolicyOnFailure = v1.ContainerRestartPolicyOnFailure
		containerRestartPolicyNever     = v1.ContainerRestartPolicyNever
	)
	tests := []struct {
		name          string
		spec          *v1.PodSpec
		statuses      []v1.ContainerStatus
		podIsTerminal bool
		expectedPhase v1.PodPhase
	}{
		{
			name: "container with restart policy Never failed",
			spec: &v1.PodSpec{
				Containers: []v1.Container{{
					Name:          "failed-container",
					RestartPolicy: &containerRestartPolicyNever,
				}},
				RestartPolicy: v1.RestartPolicyAlways,
			},
			statuses:      []v1.ContainerStatus{failedState("failed-container")},
			expectedPhase: v1.PodFailed,
		},
		{
			name: "container with restart policy OnFailure failed",
			spec: &v1.PodSpec{
				Containers: []v1.Container{{
					Name:          "failed-container",
					RestartPolicy: &containerRestartPolicyOnFailure,
				}},
				RestartPolicy: v1.RestartPolicyAlways,
			},
			statuses: []v1.ContainerStatus{
				failedState("failed-container"),
			},
			expectedPhase: v1.PodRunning,
		},
		{
			name: "container with restart policy Always failed",
			spec: &v1.PodSpec{
				Containers: []v1.Container{{
					Name:          "failed-container",
					RestartPolicy: &containerRestartPolicyAlways,
				}},
				RestartPolicy: v1.RestartPolicyAlways,
			},
			statuses: []v1.ContainerStatus{
				failedState("failed-container"),
			},
			expectedPhase: v1.PodRunning,
		},
		{
			name: "At least one container with restartable container-level restart policy failed",
			// Spec to simulate containerB having RestartPolicy: Always
			spec: &v1.PodSpec{
				Containers: []v1.Container{
					{
						Name:          "containerA",
						RestartPolicy: &containerRestartPolicyAlways,
					},
					{Name: "containerB"},
				},
				RestartPolicy: v1.RestartPolicyNever,
			},
			statuses: []v1.ContainerStatus{
				succeededState("containerA"),
				failedState("containerB"),
			},
			expectedPhase: v1.PodRunning,
		},
		{
			name: "All containers without restartable container-level restart policy failed",
			spec: &v1.PodSpec{
				Containers: []v1.Container{
					{
						Name:          "containerA",
						RestartPolicy: &containerRestartPolicyNever,
					},
					{
						Name:          "containerB",
						RestartPolicy: &containerRestartPolicyOnFailure,
					},
				},
				RestartPolicy: v1.RestartPolicyAlways,
			},
			statuses: []v1.ContainerStatus{
				failedState("containerA"),
				succeededState("containerB"),
			},
			expectedPhase: v1.PodFailed,
		},
		{
			name: "All containers succeeded",
			spec: &v1.PodSpec{
				Containers: []v1.Container{
					{
						Name:          "containerA",
						RestartPolicy: &containerRestartPolicyNever,
					},
					{
						Name:          "containerB",
						RestartPolicy: &containerRestartPolicyOnFailure,
					},
				},
				RestartPolicy: v1.RestartPolicyAlways,
			},
			statuses: []v1.ContainerStatus{
				succeededState("containerA"),
				succeededState("containerB"),
			},
			expectedPhase: v1.PodSucceeded,
		},
	}

	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ContainerRestartRules, true)
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			pod := &v1.Pod{
				Spec: *tc.spec,
				Status: v1.PodStatus{
					ContainerStatuses: tc.statuses,
				},
			}
			phase := getPhase(logger, pod, tc.statuses, tc.podIsTerminal, true, "")
			assert.Equal(t, tc.expectedPhase, phase)
		})
	}
}

func TestPodPhaseWithContainerRestartPolicyInitContainers(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	var (
		containerRestartPolicyAlways    = v1.ContainerRestartPolicyAlways
		containerRestartPolicyOnFailure = v1.ContainerRestartPolicyOnFailure
		containerRestartPolicyNever     = v1.ContainerRestartPolicyNever
	)
	tests := []struct {
		name          string
		spec          *v1.PodSpec
		statuses      []v1.ContainerStatus
		podIsTerminal bool
		expectedPhase v1.PodPhase
	}{
		{
			name: "init container with restart policy Never failed",
			spec: &v1.PodSpec{
				InitContainers: []v1.Container{{
					Name:          "failed-container",
					RestartPolicy: &containerRestartPolicyNever,
				}},
				Containers:    []v1.Container{{Name: "container"}},
				RestartPolicy: v1.RestartPolicyAlways,
			},
			statuses:      []v1.ContainerStatus{failedState("failed-container")},
			expectedPhase: v1.PodFailed,
		},
		{
			name: "init container with restart policy OnFailure failed",
			spec: &v1.PodSpec{
				InitContainers: []v1.Container{{
					Name:          "failed-container",
					RestartPolicy: &containerRestartPolicyOnFailure,
				}},
				Containers:    []v1.Container{{Name: "container"}},
				RestartPolicy: v1.RestartPolicyNever,
			},
			statuses: []v1.ContainerStatus{
				failedState("failed-container"),
			},
			expectedPhase: v1.PodPending,
		},
		{
			name: "container with restart policy Always failed",
			spec: &v1.PodSpec{
				InitContainers: []v1.Container{{
					Name:          "failed-container",
					RestartPolicy: &containerRestartPolicyAlways,
				}},
				Containers:    []v1.Container{{Name: "container"}},
				RestartPolicy: v1.RestartPolicyNever,
			},
			statuses: []v1.ContainerStatus{
				failedState("failed-container"),
			},
			expectedPhase: v1.PodPending,
		},
	}

	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ContainerRestartRules, true)
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			pod := &v1.Pod{
				Spec: *tc.spec,
				Status: v1.PodStatus{
					ContainerStatuses: tc.statuses,
				},
			}
			phase := getPhase(logger, pod, tc.statuses, tc.podIsTerminal, true, "")
			assert.Equal(t, tc.expectedPhase, phase)
		})
	}
}

func TestPodPhaseWithRestartAllContainers(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
		features.ContainerRestartRules:                true,
		features.NodeDeclaredFeatures:                 true,
		features.RestartAllContainersOnContainerExits: true,
	})
	var (
		containerRestartPolicyAlways = v1.ContainerRestartPolicyAlways
		containerRestartPolicyNever  = v1.ContainerRestartPolicyNever
	)

	containerWithRule := v1.Container{
		Name:          "container",
		RestartPolicy: &containerRestartPolicyNever,
		RestartPolicyRules: []v1.ContainerRestartRule{{
			Action: v1.ContainerRestartRuleActionRestartAllContainers,
			ExitCodes: &v1.ContainerRestartRuleOnExitCodes{
				Operator: v1.ContainerRestartRuleOnExitCodesOpIn,
				Values:   []int32{42},
			},
		}},
	}
	sidecarContainerWithRule := v1.Container{
		Name:          "container",
		RestartPolicy: &containerRestartPolicyAlways,
		RestartPolicyRules: []v1.ContainerRestartRule{{
			Action: v1.ContainerRestartRuleActionRestartAllContainers,
			ExitCodes: &v1.ContainerRestartRuleOnExitCodes{
				Operator: v1.ContainerRestartRuleOnExitCodesOpIn,
				Values:   []int32{42},
			},
		}},
	}

	tests := []struct {
		name          string
		spec          *v1.PodSpec
		statuses      []v1.ContainerStatus
		expectedPhase v1.PodPhase
	}{
		// Trigger RestartAllContainers
		{
			name: "regular container triggers RestartAllContainers",
			spec: &v1.PodSpec{
				Containers:    []v1.Container{containerWithRule},
				RestartPolicy: v1.RestartPolicyNever,
			},
			statuses: []v1.ContainerStatus{
				failedStateWithExitCode("container", 42),
			},
			expectedPhase: v1.PodRunning,
		},
		{
			name: "init container triggers RestartAllContainers",
			spec: &v1.PodSpec{
				InitContainers: []v1.Container{containerWithRule},
				RestartPolicy:  v1.RestartPolicyNever,
			},
			statuses: []v1.ContainerStatus{
				failedStateWithExitCode("container", 42),
				waitingState("regular"),
			},
			expectedPhase: v1.PodPending,
		},
		{
			name: "sidecar container triggers RestartAllContainers",
			spec: &v1.PodSpec{
				InitContainers: []v1.Container{sidecarContainerWithRule},
				Containers:     []v1.Container{{Name: "regular"}},
				RestartPolicy:  v1.RestartPolicyNever,
			},
			statuses: []v1.ContainerStatus{
				failedStateWithExitCode("container", 42),
				waitingState("regular"),
			},
			expectedPhase: v1.PodPending,
		},
		{
			name: "sidecar container triggers RestartAllContainers, kills another init container",
			spec: &v1.PodSpec{
				InitContainers: []v1.Container{sidecarContainerWithRule, {Name: "init"}},
				Containers:     []v1.Container{{Name: "regular"}},
				RestartPolicy:  v1.RestartPolicyNever,
			},
			statuses: []v1.ContainerStatus{
				failedStateWithExitCode("container", 42),
				waitingState("init"),
				waitingState("regular"),
			},
			expectedPhase: v1.PodPending,
		},
		// Cleanup phase
		{
			name: "regular container triggers RestartAllContainers, cleaned up",
			spec: &v1.PodSpec{
				Containers:    []v1.Container{containerWithRule},
				RestartPolicy: v1.RestartPolicyNever,
			},
			statuses: []v1.ContainerStatus{
				waitingStateWithRestartingAllContainers("container"),
			},
			expectedPhase: v1.PodRunning,
		},
		{
			name: "init container triggers RestartAllContainers, cleaned up",
			spec: &v1.PodSpec{
				InitContainers: []v1.Container{containerWithRule},
				RestartPolicy:  v1.RestartPolicyNever,
			},
			statuses: []v1.ContainerStatus{
				waitingStateWithRestartingAllContainers("container"),
				waitingState("regular"),
			},
			expectedPhase: v1.PodPending,
		},
		{
			name: "sidecar container triggers RestartAllContainers, cleaned up",
			spec: &v1.PodSpec{
				InitContainers: []v1.Container{sidecarContainerWithRule},
				Containers:     []v1.Container{{Name: "regular"}},
				RestartPolicy:  v1.RestartPolicyNever,
			},
			statuses: []v1.ContainerStatus{
				waitingStateWithRestartingAllContainers("container"),
				waitingState("regular"),
			},
			expectedPhase: v1.PodPending,
		},
		{
			name: "sidecar container triggers RestartAllContainers, kills another init container, cleaned up",
			spec: &v1.PodSpec{
				InitContainers: []v1.Container{sidecarContainerWithRule, {Name: "init"}},
				Containers:     []v1.Container{{Name: "regular"}},
				RestartPolicy:  v1.RestartPolicyNever,
			},
			statuses: []v1.ContainerStatus{
				waitingStateWithRestartingAllContainers("container"),
				waitingStateWithRestartingAllContainers("container"),
				waitingState("regular"),
			},
			expectedPhase: v1.PodPending,
		},
		// Startup phase
		{
			name: "regular container triggered RestartAllContainers; init container succeeded",
			spec: &v1.PodSpec{
				InitContainers: []v1.Container{{Name: "init"}},
				Containers:     []v1.Container{containerWithRule},
				RestartPolicy:  v1.RestartPolicyNever,
			},
			statuses: []v1.ContainerStatus{
				succeededState("init"),
				waitingStateWithRestartingAllContainers("container"),
			},
			expectedPhase: v1.PodRunning,
		},
		{
			name: "regular container triggered RestartAllContainers; init container failed",
			spec: &v1.PodSpec{
				InitContainers: []v1.Container{{Name: "init"}},
				Containers:     []v1.Container{containerWithRule},
				RestartPolicy:  v1.RestartPolicyNever,
			},
			statuses: []v1.ContainerStatus{
				failedState("init"),
				waitingStateWithRestartingAllContainers("container"),
			},
			expectedPhase: v1.PodFailed,
		},
		{
			name: "init container triggered RestartAllContainers",
			spec: &v1.PodSpec{
				InitContainers: []v1.Container{containerWithRule},
				Containers:     []v1.Container{{Name: "regular"}},
				RestartPolicy:  v1.RestartPolicyNever,
			},
			statuses: []v1.ContainerStatus{
				failedStateWithExitCode("container", 42),
				waitingState("regular"),
			},
			expectedPhase: v1.PodPending,
		},
		{
			name: "init container triggered RestartAllContainers; init container succeeds",
			spec: &v1.PodSpec{
				InitContainers: []v1.Container{containerWithRule},
				Containers:     []v1.Container{{Name: "regular"}},
				RestartPolicy:  v1.RestartPolicyNever,
			},
			statuses: []v1.ContainerStatus{
				succeededState("container"),
				waitingState("regular"),
			},
			expectedPhase: v1.PodPending,
		},
		{
			name: "sidecar container triggered RestartAllContainers kills regular container",
			spec: &v1.PodSpec{
				InitContainers: []v1.Container{sidecarContainerWithRule},
				Containers:     []v1.Container{{Name: "regular"}},
				RestartPolicy:  v1.RestartPolicyNever,
			},
			statuses: []v1.ContainerStatus{
				waitingStateWithRestartingAllContainers("container"),
				waitingStateWithRestartingAllContainers("regular"),
			},
			expectedPhase: v1.PodRunning,
		},
		{
			name: "sidecar container triggered RestartAllContainers kills regular container; sidecar running",
			spec: &v1.PodSpec{
				InitContainers: []v1.Container{sidecarContainerWithRule},
				Containers:     []v1.Container{{Name: "regular"}},
				RestartPolicy:  v1.RestartPolicyNever,
			},
			statuses: []v1.ContainerStatus{
				runningState("container"),
				waitingStateWithRestartingAllContainers("regular"),
			},
			expectedPhase: v1.PodRunning,
		},
		{
			name: "sidecar container triggered RestartAllContainers; kills init container; sidecar running",
			spec: &v1.PodSpec{
				InitContainers: []v1.Container{sidecarContainerWithRule, {Name: "init"}},
				Containers:     []v1.Container{{Name: "regular"}},
				RestartPolicy:  v1.RestartPolicyNever,
			},
			statuses: []v1.ContainerStatus{
				runningState("container"),
				waitingStateWithRestartingAllContainers("container"),
				waitingState("regular"),
			},
			expectedPhase: v1.PodPending,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			pod := &v1.Pod{
				Spec: *tc.spec,
				Status: v1.PodStatus{
					ContainerStatuses: tc.statuses,
				},
			}
			phase := getPhase(logger, pod, tc.statuses, false, true, "")
			assert.Equal(t, tc.expectedPhase, phase)
		})
	}
}

func TestPodPhaseWithDynamicContainers(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	spec := func(restartPolicy v1.RestartPolicy, names ...string) v1.PodSpec {
		s := v1.PodSpec{RestartPolicy: restartPolicy}
		for _, name := range names {
			s.Containers = append(s.Containers, v1.Container{Name: name})
		}
		return s
	}
	tests := []struct {
		name           string
		disableGate    bool
		podIsTerminal  bool
		notInitialized bool
		spec           v1.PodSpec
		statuses       []v1.ContainerStatus
		previousPhase  v1.PodPhase
		expectedPhase  v1.PodPhase
	}{{
		name:          "added container waiting in running pod",
		spec:          spec(v1.RestartPolicyAlways, "a", "added"),
		statuses:      []v1.ContainerStatus{runningState("a"), waitingState("added")},
		previousPhase: v1.PodRunning,
		expectedPhase: v1.PodRunning,
	}, {
		name:          "added container waiting after the other container succeeded",
		spec:          spec(v1.RestartPolicyNever, "a", "added"),
		statuses:      []v1.ContainerStatus{succeededState("a"), waitingState("added")},
		previousPhase: v1.PodRunning,
		expectedPhase: v1.PodRunning,
	}, {
		name:          "added container waiting in pending pod",
		spec:          spec(v1.RestartPolicyAlways, "a", "added"),
		statuses:      []v1.ContainerStatus{runningState("a"), waitingState("added")},
		previousPhase: v1.PodPending,
		expectedPhase: v1.PodPending,
	}, {
		name:          "added container waiting with gate disabled",
		disableGate:   true,
		spec:          spec(v1.RestartPolicyAlways, "a", "added"),
		statuses:      []v1.ContainerStatus{runningState("a"), waitingState("added")},
		previousPhase: v1.PodRunning,
		expectedPhase: v1.PodPending,
	}, {
		name:          "added container waiting in terminal pod",
		podIsTerminal: true,
		spec:          spec(v1.RestartPolicyNever, "a", "added"),
		statuses:      []v1.ContainerStatus{succeededState("a"), waitingState("added")},
		previousPhase: v1.PodRunning,
		expectedPhase: v1.PodPending,
	}, {
		name:           "containers waiting in recreated sandbox",
		notInitialized: true,
		spec:           spec(v1.RestartPolicyAlways, "a", "added"),
		statuses:       []v1.ContainerStatus{waitingState("a"), waitingState("added")},
		previousPhase:  v1.PodRunning,
		expectedPhase:  v1.PodPending,
	}, {
		name:          "removed container still running",
		spec:          spec(v1.RestartPolicyNever, "a"),
		statuses:      []v1.ContainerStatus{succeededState("a"), runningState("removed")},
		previousPhase: v1.PodRunning,
		expectedPhase: v1.PodRunning,
	}, {
		name:          "removed container stopped",
		spec:          spec(v1.RestartPolicyNever, "a"),
		statuses:      []v1.ContainerStatus{succeededState("a"), failedState("removed")},
		previousPhase: v1.PodRunning,
		expectedPhase: v1.PodSucceeded,
	}, {
		name:          "removed container still running with gate disabled",
		disableGate:   true,
		spec:          spec(v1.RestartPolicyNever, "a"),
		statuses:      []v1.ContainerStatus{succeededState("a"), runningState("removed")},
		previousPhase: v1.PodRunning,
		expectedPhase: v1.PodSucceeded,
	}}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DynamicContainers, !tc.disableGate)
			pod := &v1.Pod{Spec: tc.spec, Status: v1.PodStatus{ContainerStatuses: tc.statuses}}
			phase := getPhase(logger, pod, tc.statuses, tc.podIsTerminal, !tc.notInitialized, tc.previousPhase)
			assert.Equal(t, tc.expectedPhase, phase)
		})
	}
}

func TestConvertToAPIContainerStatuses(t *testing.T) {
	tCtx := ktesting.Init(t)
	desiredState := v1.PodSpec{
		NodeName: "machine",
		Containers: []v1.Container{
			{Name: "containerA"},
			{Name: "containerB"},
		},
		RestartPolicy: v1.RestartPolicyAlways,
	}
	desiredStateWithInitContainer := v1.PodSpec{
		NodeName: "machine",
		InitContainers: []v1.Container{
			{Name: "init-1"},
		},
		Containers: []v1.Container{
			{Name: "containerA"},
		},
		RestartPolicy: v1.RestartPolicyAlways,
	}
	desiredStateWithSidecarContainer := v1.PodSpec{
		NodeName: "machine",
		InitContainers: []v1.Container{
			{
				Name:          "sidecar-1",
				RestartPolicy: ptr.To(v1.ContainerRestartPolicyAlways),
			},
		},
		Containers: []v1.Container{
			{Name: "containerA"},
		},
		RestartPolicy: v1.RestartPolicyAlways,
	}
	now := metav1.Now()

	tests := []struct {
		name              string
		pod               *v1.Pod
		currentStatus     *kubecontainer.PodStatus
		previousStatus    []v1.ContainerStatus
		containers        []v1.Container
		hasInitContainers bool
		isInitContainer   bool
		podRestarting     bool
		expected          []v1.ContainerStatus
	}{
		{
			name: "no current status, with previous statuses and deletion",
			pod: &v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
						runningState("containerB"),
					},
				},
				ObjectMeta: metav1.ObjectMeta{Name: "my-pod", DeletionTimestamp: &now},
			},
			currentStatus: &kubecontainer.PodStatus{},
			previousStatus: []v1.ContainerStatus{
				runningState("containerA"),
				runningState("containerB"),
			},
			containers: desiredState.Containers,
			// no init containers
			// is not an init container
			expected: []v1.ContainerStatus{
				waitingWithLastTerminationUnknown("containerA", 0),
				waitingWithLastTerminationUnknown("containerB", 0),
			},
		},
		{
			name: "no current status, with previous statuses and no deletion",
			pod: &v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
						runningState("containerB"),
					},
				},
			},
			currentStatus: &kubecontainer.PodStatus{},
			previousStatus: []v1.ContainerStatus{
				runningState("containerA"),
				runningState("containerB"),
			},
			containers: desiredState.Containers,
			// no init containers
			// is not an init container
			expected: []v1.ContainerStatus{
				waitingWithLastTerminationUnknown("containerA", 1),
				waitingWithLastTerminationUnknown("containerB", 1),
			},
		},
		{
			name: "no current status, keeping previous restartCount",
			pod: &v1.Pod{
				Spec: desiredState,
			},
			currentStatus: &kubecontainer.PodStatus{},
			previousStatus: []v1.ContainerStatus{
				withRestartCount(failedState("containerA"), 5),
				withRestartCount(failedState("containerB"), 5),
			},
			containers: desiredState.Containers,
			// no init containers
			// is not an init container
			expected: []v1.ContainerStatus{
				withRestartCount(failedState("containerA"), 5),
				withRestartCount(failedState("containerB"), 5),
			},
		},
		{
			name: "currently running with lower restartCount; should keeping previous restartCount",
			pod: &v1.Pod{
				Spec: desiredState,
			},
			currentStatus: &kubecontainer.PodStatus{
				ContainerStatuses: []*kubecontainer.Status{{
					Name:         "containerA",
					ID:           kubecontainer.ContainerID{ID: "containerA"},
					State:        kubecontainer.ContainerStateRunning,
					RestartCount: 0,
				}, {
					Name:         "containerB",
					ID:           kubecontainer.ContainerID{ID: "containerB"},
					State:        kubecontainer.ContainerStateRunning,
					RestartCount: 0,
				}},
			},
			previousStatus: []v1.ContainerStatus{
				withRestartCount(failedState("containerA"), 5),
				withRestartCount(failedState("containerB"), 5),
			},
			containers: desiredState.Containers,
			// no init containers
			// is not an init container
			expected: []v1.ContainerStatus{
				withRestartCount(withLastTerminationState(runningState("containerA"), v1.ContainerState{
					Terminated: &v1.ContainerStateTerminated{
						ExitCode: -1,
					},
				}), 6),
				withRestartCount(withLastTerminationState(runningState("containerB"), v1.ContainerState{
					Terminated: &v1.ContainerStateTerminated{
						ExitCode: -1,
					},
				}), 6),
			},
		},
		{
			name: "preserves Started for the same running container after kubelet restart",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{{Name: "containerA"}},
				},
			},
			currentStatus: &kubecontainer.PodStatus{
				ContainerStatuses: []*kubecontainer.Status{{
					Name:  "containerA",
					ID:    kubecontainer.ContainerID{Type: "test", ID: "old"},
					State: kubecontainer.ContainerStateRunning,
				}},
			},
			previousStatus: []v1.ContainerStatus{
				withID(startedState("containerA"), "test://old"),
			},
			containers: []v1.Container{{Name: "containerA"}},
			expected: []v1.ContainerStatus{
				startedState("containerA"),
			},
		},
		{
			name: "does not preserve Started for a replacement container after kubelet restart",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{{Name: "containerA"}},
				},
			},
			currentStatus: &kubecontainer.PodStatus{
				ContainerStatuses: []*kubecontainer.Status{{
					Name:  "containerA",
					ID:    kubecontainer.ContainerID{Type: "test", ID: "new"},
					State: kubecontainer.ContainerStateRunning,
				}},
			},
			previousStatus: []v1.ContainerStatus{
				withID(startedState("containerA"), "test://old"),
			},
			containers: []v1.Container{{Name: "containerA"}},
			expected: []v1.ContainerStatus{
				runningState("containerA"),
			},
		},
		{
			name: "containerB dies and triggers RestartAllContainers in place",
			pod: &v1.Pod{
				Spec: desiredState,
			},
			currentStatus: &kubecontainer.PodStatus{
				ContainerStatuses: []*kubecontainer.Status{{
					Name:  "containerA",
					State: kubecontainer.ContainerStateRunning,
				}, {
					Name:     "containerB",
					State:    kubecontainer.ContainerStateExited,
					ExitCode: 42,
				}},
			},
			previousStatus: []v1.ContainerStatus{
				runningState("containerA"),
				runningState("containerB"),
			},
			containers:    desiredState.Containers,
			podRestarting: true,
			expected: []v1.ContainerStatus{
				runningState("containerA"),
				failedStateWithExitCode("containerB", 42),
			},
		},
		{
			name: "containerB dies and triggers RestartAllContainers in place, containerA killed",
			pod: &v1.Pod{
				Spec: desiredState,
			},
			currentStatus: &kubecontainer.PodStatus{
				ContainerStatuses: []*kubecontainer.Status{{
					Name:     "containerA",
					State:    kubecontainer.ContainerStateExited,
					ExitCode: 137,
				}},
			},
			previousStatus: []v1.ContainerStatus{
				runningState("containerA"),
				failedStateWithExitCode("containerB", 42),
			},
			containers:    desiredState.Containers,
			podRestarting: true,
			expected: []v1.ContainerStatus{
				failedStateWithExitCode("containerA", 137),
				withRestartCount(waitingStateWithRestartingAllContainers("containerB"), 1),
			},
		},
		{
			name: "containerB dies and triggers RestartAllContainers in place, containerA killed then removed",
			pod: &v1.Pod{
				Spec: desiredState,
			},
			currentStatus: &kubecontainer.PodStatus{},
			previousStatus: []v1.ContainerStatus{
				failedStateWithExitCode("containerA", 137),
				failedStateWithExitCode("containerB", 42),
			},
			containers:    desiredState.Containers,
			podRestarting: true,
			expected: []v1.ContainerStatus{
				withRestartCount(waitingStateWithRestartingAllContainers("containerA"), 1),
				withRestartCount(waitingStateWithRestartingAllContainers("containerB"), 1),
			},
		},
		{
			name: "containerB dies and triggers RestartAllContainers in place, containerA killed and removed together",
			pod: &v1.Pod{
				Spec: desiredState,
			},
			currentStatus: &kubecontainer.PodStatus{},
			previousStatus: []v1.ContainerStatus{
				runningState("containerA"),
				failedStateWithExitCode("containerB", 42),
			},
			containers:    desiredState.Containers,
			podRestarting: true,
			expected: []v1.ContainerStatus{
				withRestartCount(waitingStateWithRestartingAllContainers("containerA"), 1),
				withRestartCount(waitingStateWithRestartingAllContainers("containerB"), 1),
			},
		},
		{
			name: "containerB dies and triggers RestartAllContainers in place, containerA rerun",
			pod: &v1.Pod{
				Spec: desiredState,
			},
			currentStatus: &kubecontainer.PodStatus{
				ContainerStatuses: []*kubecontainer.Status{{
					Name:  "containerA",
					ID:    kubecontainer.ContainerID{ID: "containerA-new"},
					State: kubecontainer.ContainerStateRunning,
				}},
			},
			previousStatus: []v1.ContainerStatus{
				withRestartCount(waitingStateWithRestartingAllContainers("containerA"), 1),
				failedStateWithExitCode("containerB", 42),
			},
			containers:    desiredState.Containers,
			podRestarting: true,
			expected: []v1.ContainerStatus{
				withRestartCount(withLastTerminationState(runningState("containerA"), v1.ContainerState{
					Terminated: &v1.ContainerStateTerminated{
						Reason:   RestartingAllContainers,
						Message:  "The container is removed because RestartAllContainers in place",
						ExitCode: 137,
					},
				}), 1),
				withRestartCount(waitingStateWithRestartingAllContainers("containerB"), 1),
			},
		},
		{
			name: "containerB dies and triggers RestartAllContainers in place, containerA succeeded",
			pod: &v1.Pod{
				Spec: desiredState,
			},
			currentStatus: &kubecontainer.PodStatus{
				ContainerStatuses: []*kubecontainer.Status{{
					Name:     "containerA",
					State:    kubecontainer.ContainerStateExited,
					ExitCode: 0,
				}},
			},
			previousStatus: []v1.ContainerStatus{
				withRestartCount(runningState("containerA"), 1),
				failedStateWithExitCode("containerB", 42),
			},
			containers:    desiredState.Containers,
			podRestarting: true,
			expected: []v1.ContainerStatus{
				withRestartCount(succeededState("containerA"), 1),
				withRestartCount(waitingStateWithRestartingAllContainers("containerB"), 1),
			},
		},
		{
			name: "containerB dies and triggers RestartAllContainers in place, containerA failed",
			pod: &v1.Pod{
				Spec: desiredState,
			},
			currentStatus: &kubecontainer.PodStatus{
				ContainerStatuses: []*kubecontainer.Status{{
					Name:     "containerA",
					State:    kubecontainer.ContainerStateExited,
					ExitCode: 1,
				}},
			},
			previousStatus: []v1.ContainerStatus{
				withRestartCount(runningState("containerA"), 1),
				failedStateWithExitCode("containerB", 42),
			},
			containers:    desiredState.Containers,
			podRestarting: true,
			expected: []v1.ContainerStatus{
				withRestartCount(failedStateWithExitCode("containerA", 1), 1),
				withRestartCount(waitingStateWithRestartingAllContainers("containerB"), 1),
			},
		},
		{
			name: "Unable to get init container status from container runtime and pod has been initialized, treat it as exited normally",
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					Name: "my-pod",
				},
				Spec: desiredStateWithInitContainer,
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{},
				},
			},
			currentStatus: &kubecontainer.PodStatus{
				ContainerStatuses: []*kubecontainer.Status{
					{
						ID:        kubecontainer.ContainerID{ID: "foo"},
						Name:      "containerA",
						StartedAt: time.Unix(1, 0).UTC(),
						State:     kubecontainer.ContainerStateRunning,
					},
				},
			},
			previousStatus: []v1.ContainerStatus{},
			containers:     desiredStateWithInitContainer.InitContainers,
			expected: []v1.ContainerStatus{
				{
					Name: "init-1",
					State: v1.ContainerState{
						Terminated: &v1.ContainerStateTerminated{
							Reason:   "Completed",
							Message:  "Unable to get init container status from container runtime and pod has been initialized, treat it as exited normally",
							ExitCode: 0,
						},
					},
				},
			},
			hasInitContainers: true,
			isInitContainer:   true,
		},
		{
			name: "Unable to get sidecar container status from container runtime and pod has been initialized, sidecar container should be waiting",
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					Name: "my-pod",
				},
				Spec: desiredStateWithSidecarContainer,
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{},
				},
			},
			currentStatus: &kubecontainer.PodStatus{
				ContainerStatuses: []*kubecontainer.Status{
					{
						ID:        kubecontainer.ContainerID{ID: "foo"},
						Name:      "containerA",
						StartedAt: time.Unix(1, 0).UTC(),
						State:     kubecontainer.ContainerStateRunning,
					},
				},
			},
			previousStatus: []v1.ContainerStatus{},
			containers:     desiredStateWithSidecarContainer.InitContainers,
			expected: []v1.ContainerStatus{
				{
					Name: "sidecar-1",
					State: v1.ContainerState{
						Waiting: &v1.ContainerStateWaiting{
							Reason:  "PodInitializing",
							Message: "",
						},
					},
				},
			},
			hasInitContainers: true,
			isInitContainer:   true,
		},
	}
	featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
		features.ChangeContainerStatusOnKubeletRestart: false,
		features.ContainerRestartRules:                 true,
		features.NodeDeclaredFeatures:                  true,
		features.RestartAllContainersOnContainerExits:  true,
	})

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			testKubelet := newTestKubelet(t, false /* controllerAttachDetachEnabled */)
			defer testKubelet.Cleanup()
			kl := testKubelet.kubelet
			containerType := podutil.Containers
			if test.isInitContainer {
				containerType = podutil.InitContainers
			}
			containerStatuses := kl.convertToAPIContainerStatuses(
				tCtx,
				test.pod,
				test.currentStatus,
				test.previousStatus,
				test.containers,
				nil,
				test.hasInitContainers,
				containerType,
				test.podRestarting,
			)
			for i, status := range containerStatuses {
				// cleanup irrelevant fields
				status.ContainerID = ""
				status.Resources = nil
				if status.State.Terminated != nil {
					status.State.Terminated.ContainerID = ""
				}
				assert.Equal(t, test.expected[i], status, "[test %s]", test.name)
			}
		})
	}
}

// imageRefSpy records unexpected image status lookups.
type imageRefSpy struct {
	*containertest.FakeRuntime
	getImageRefCalls int
}

func (r *imageRefSpy) GetImageRef(ctx context.Context, image kubecontainer.ImageSpec) (string, error) {
	r.getImageRefCalls++
	return "unexpected-image-ref", nil
}

func TestConvertToAPIContainerStatusesWithImageVolumeDigest(t *testing.T) {
	tCtx := ktesting.Init(t)
	const (
		imageVolumeName      = "image-volume"
		imageVolumeMountPath = "/mock/path"
		imageVolumeRef       = "registry.k8s.io/example:1.2.3"
		imageDigest          = "sha256:abcd1234567890abcdef1234567890abcdef1234567890abcdef1234567890abcd"
		otherImageDigest     = "sha256:1234567890abcdef1234567890abcdef1234567890abcdef1234567890abcdef"
	)

	now := metav1.Now()
	newPod := func(mountPaths ...string) *v1.Pod {
		pod := &v1.Pod{
			ObjectMeta: metav1.ObjectMeta{Name: "my-pod"},
			Spec: v1.PodSpec{
				Containers: []v1.Container{{Name: "containerA"}},
				Volumes:    []v1.Volume{{Name: imageVolumeName, VolumeSource: v1.VolumeSource{Image: &v1.ImageVolumeSource{Reference: imageVolumeRef}}}},
			},
		}
		for _, mountPath := range mountPaths {
			pod.Spec.Containers[0].VolumeMounts = append(pod.Spec.Containers[0].VolumeMounts, v1.VolumeMount{Name: imageVolumeName, MountPath: mountPath})
		}
		return pod
	}
	runtimeMount := func(containerPath, imageRef string) kubecontainer.Mount {
		return kubecontainer.Mount{ContainerPath: containerPath, Image: &runtimeapi.ImageSpec{Image: imageVolumeRef, ImageRef: imageRef}}
	}
	runningStatus := func(containerID string, mounts ...kubecontainer.Mount) *kubecontainer.PodStatus {
		return &kubecontainer.PodStatus{
			ContainerStatuses: []*kubecontainer.Status{
				{
					ID:     kubecontainer.ContainerID{Type: "test", ID: containerID},
					Name:   "containerA",
					State:  kubecontainer.ContainerStateRunning,
					Image:  imageVolumeRef,
					Mounts: mounts,
				},
			},
		}
	}
	mountStatus := func(mountPath, imageRef string) v1.VolumeMountStatus {
		status := v1.VolumeMountStatus{Name: imageVolumeName, MountPath: mountPath}
		if imageRef != "" {
			status.VolumeStatus = &v1.VolumeStatus{Image: &v1.ImageVolumeStatus{ImageRef: imageRef}}
		}
		return status
	}
	previousRunning := func(containerID string, mounts ...v1.VolumeMountStatus) []v1.ContainerStatus {
		return []v1.ContainerStatus{{Name: "containerA", ContainerID: "test://" + containerID, State: v1.ContainerState{Running: &v1.ContainerStateRunning{}}, VolumeMounts: mounts}}
	}
	expectedRunning := func(containerID string, mounts ...v1.VolumeMountStatus) []v1.ContainerStatus {
		return []v1.ContainerStatus{{Name: "containerA", Image: imageVolumeRef, ContainerID: "test://" + containerID, State: v1.ContainerState{Running: &v1.ContainerStateRunning{}}, VolumeMounts: mounts, Resources: &v1.ResourceRequirements{}}}
	}
	terminated := func(containerID string, mounts ...v1.VolumeMountStatus) []v1.ContainerStatus {
		return []v1.ContainerStatus{{Name: "containerA", ContainerID: "test://" + containerID, State: v1.ContainerState{Terminated: &v1.ContainerStateTerminated{ContainerID: "test://" + containerID}}, VolumeMounts: mounts}}
	}

	tests := []struct {
		name                string
		dnlevEnabled        bool
		imageDigestDisabled bool
		initContainer       bool
		actuatedMounts      []v1.VolumeMount
		pod                 *v1.Pod
		currentStatus       *kubecontainer.PodStatus
		previousStatus      []v1.ContainerStatus
		expected            []v1.ContainerStatus
	}{
		{
			name: "with image volume - should include runtime digest in status",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					NodeName: "node123",
					Containers: []v1.Container{
						{
							Name: "containerA",
							VolumeMounts: []v1.VolumeMount{
								{
									Name:      imageVolumeName,
									MountPath: imageVolumeMountPath,
								},
							},
						},
					},
					Volumes: []v1.Volume{
						{
							Name: imageVolumeName,
							VolumeSource: v1.VolumeSource{
								Image: &v1.ImageVolumeSource{
									Reference: imageVolumeRef,
								},
							},
						},
					},
				},
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
					},
				},
				ObjectMeta: metav1.ObjectMeta{Name: "my-pod", DeletionTimestamp: &now},
			},
			currentStatus: &kubecontainer.PodStatus{
				ContainerStatuses: []*kubecontainer.Status{
					{
						ID:    kubecontainer.ContainerID{Type: "test", ID: "containerA-id"},
						Name:  "containerA",
						State: kubecontainer.ContainerStateRunning,
						Image: imageVolumeRef,
						Mounts: []kubecontainer.Mount{
							{
								ContainerPath: imageVolumeMountPath,
								Image:         &runtimeapi.ImageSpec{Image: imageVolumeRef, ImageRef: imageDigest},
							},
						},
					},
				},
			},
			previousStatus: []v1.ContainerStatus{
				func() v1.ContainerStatus {
					previousContainerA := runningState("containerA")
					previousContainerA.VolumeMounts = []v1.VolumeMountStatus{
						{
							Name:      imageVolumeName,
							MountPath: imageVolumeMountPath,
						},
					}
					return previousContainerA
				}(),
			},
			expected: []v1.ContainerStatus{
				func() v1.ContainerStatus {
					containerStatus := runningState("containerA")
					containerStatus.Image = imageVolumeRef
					containerStatus.ContainerID = "test://containerA-id"
					containerStatus.Resources = &v1.ResourceRequirements{}
					containerStatus.VolumeMounts = []v1.VolumeMountStatus{
						{
							Name:         imageVolumeName,
							MountPath:    imageVolumeMountPath,
							VolumeStatus: &v1.VolumeStatus{Image: &v1.ImageVolumeStatus{ImageRef: imageDigest}},
						},
					}
					return containerStatus
				}(),
			},
		},
		{
			name:           "with image volume - should match a relative mount path",
			pod:            newPod("mock/path"),
			currentStatus:  runningStatus("containerA-id", runtimeMount(volumeutil.MakeAbsolutePath(goruntime.GOOS, "mock/path"), imageDigest)),
			previousStatus: previousRunning("containerA-id", mountStatus("mock/path", "")),
			expected:       expectedRunning("containerA-id", mountStatus("mock/path", imageDigest)),
		},
		{
			name:           "with image volume mounted twice - should match each mount by its own path",
			pod:            newPod(imageVolumeMountPath, "/other/path"),
			currentStatus:  runningStatus("containerA-id", runtimeMount("/other/path", otherImageDigest), runtimeMount(imageVolumeMountPath, imageDigest)),
			previousStatus: previousRunning("containerA-id", mountStatus(imageVolumeMountPath, ""), mountStatus("/other/path", "")),
			expected:       expectedRunning("containerA-id", mountStatus(imageVolumeMountPath, imageDigest), mountStatus("/other/path", otherImageDigest)),
		},
		{
			name:           "with image volume - should ignore a mount with a different path",
			pod:            newPod(imageVolumeMountPath),
			currentStatus:  runningStatus("containerA-id", runtimeMount(imageVolumeMountPath+"-different", imageDigest)),
			previousStatus: previousRunning("containerA-id", mountStatus(imageVolumeMountPath, "")),
			expected:       expectedRunning("containerA-id", mountStatus(imageVolumeMountPath, "")),
		},
		{
			name:           "with image volume - should keep the digest of the same container when the runtime omits the image ref",
			pod:            newPod(imageVolumeMountPath),
			currentStatus:  runningStatus("containerA-id", runtimeMount(imageVolumeMountPath, "")),
			previousStatus: previousRunning("containerA-id", mountStatus(imageVolumeMountPath, imageDigest)),
			expected:       expectedRunning("containerA-id", mountStatus(imageVolumeMountPath, imageDigest)),
		},
		{
			name:           "with image volume - should drop the digest of a previous container when the runtime omits the image ref",
			pod:            newPod(imageVolumeMountPath),
			currentStatus:  runningStatus("containerA-new-id", runtimeMount(imageVolumeMountPath, "")),
			previousStatus: previousRunning("containerA-id", mountStatus(imageVolumeMountPath, imageDigest)),
			expected:       expectedRunning("containerA-new-id", mountStatus(imageVolumeMountPath, "")),
		},
		{
			name:           "with image volume - should keep the digest of the same container when the runtime digest is longer than the API limit",
			pod:            newPod(imageVolumeMountPath),
			currentStatus:  runningStatus("containerA-id", runtimeMount(imageVolumeMountPath, strings.Repeat("a", 257))),
			previousStatus: previousRunning("containerA-id", mountStatus(imageVolumeMountPath, imageDigest)),
			expected:       expectedRunning("containerA-id", mountStatus(imageVolumeMountPath, imageDigest)),
		},
		{
			name:           "with image volume - should report a runtime digest at the API limit for a new container",
			pod:            newPod(imageVolumeMountPath),
			currentStatus:  runningStatus("containerA-new-id", runtimeMount(imageVolumeMountPath, strings.Repeat("a", 256))),
			previousStatus: previousRunning("containerA-id", mountStatus(imageVolumeMountPath, imageDigest)),
			expected:       expectedRunning("containerA-new-id", mountStatus(imageVolumeMountPath, strings.Repeat("a", 256))),
		},
		{
			name:           "with image volume - should omit a runtime digest longer than the API limit for a new container",
			pod:            newPod(imageVolumeMountPath),
			currentStatus:  runningStatus("containerA-new-id", runtimeMount(imageVolumeMountPath, strings.Repeat("a", 257))),
			previousStatus: previousRunning("containerA-id", mountStatus(imageVolumeMountPath, imageDigest)),
			expected:       expectedRunning("containerA-new-id", mountStatus(imageVolumeMountPath, "")),
		},
		{
			name:           "with image volume - should report the runtime digest of a restarted container",
			pod:            newPod(imageVolumeMountPath),
			currentStatus:  runningStatus("containerA-new-id", runtimeMount(imageVolumeMountPath, otherImageDigest)),
			previousStatus: previousRunning("containerA-id", mountStatus(imageVolumeMountPath, imageDigest)),
			expected:       expectedRunning("containerA-new-id", mountStatus(imageVolumeMountPath, otherImageDigest)),
		},
		{
			name: "with image volume - should keep the digest when an older dead instance of the container omits the image ref",
			pod:  newPod(imageVolumeMountPath),
			currentStatus: func() *kubecontainer.PodStatus {
				podStatus := runningStatus("containerA-id", runtimeMount(imageVolumeMountPath, imageDigest))
				podStatus.ContainerStatuses[0].CreatedAt = now.Time
				podStatus.ContainerStatuses = append(podStatus.ContainerStatuses, &kubecontainer.Status{
					ID:        kubecontainer.ContainerID{Type: "test", ID: "containerA-old-id"},
					Name:      "containerA",
					State:     kubecontainer.ContainerStateExited,
					CreatedAt: now.Add(-time.Minute),
					Mounts:    []kubecontainer.Mount{runtimeMount(imageVolumeMountPath, "")},
				})
				return podStatus
			}(),
			previousStatus: previousRunning("containerA-id", mountStatus(imageVolumeMountPath, imageDigest)),
			expected: func() []v1.ContainerStatus {
				expected := expectedRunning("containerA-id", mountStatus(imageVolumeMountPath, imageDigest))
				expected[0].LastTerminationState = v1.ContainerState{Terminated: &v1.ContainerStateTerminated{ContainerID: "test://containerA-old-id"}}
				return expected
			}(),
		},
		{
			name:           "with image volume - should not report a digest without previously reported mounts",
			pod:            newPod(imageVolumeMountPath),
			currentStatus:  runningStatus("containerA-id", runtimeMount(imageVolumeMountPath, imageDigest)),
			previousStatus: previousRunning("containerA-id"),
			expected:       expectedRunning("containerA-id"),
		},
		{
			name:           "with image volume in an init container - should include runtime digest in status",
			initContainer:  true,
			pod:            newPod(imageVolumeMountPath),
			currentStatus:  runningStatus("containerA-id", runtimeMount(imageVolumeMountPath, imageDigest)),
			previousStatus: previousRunning("containerA-id", mountStatus(imageVolumeMountPath, "")),
			expected:       expectedRunning("containerA-id", mountStatus(imageVolumeMountPath, imageDigest)),
		},
		{
			name:           "with dynamic volume mounts - should include runtime digest for actuated mounts",
			dnlevEnabled:   true,
			actuatedMounts: []v1.VolumeMount{{Name: imageVolumeName, MountPath: imageVolumeMountPath}},
			pod:            newPod(imageVolumeMountPath),
			currentStatus:  runningStatus("containerA-id", runtimeMount(imageVolumeMountPath, imageDigest)),
			expected:       expectedRunning("containerA-id", mountStatus(imageVolumeMountPath, imageDigest)),
		},
		{
			name:           "with dynamic volume mounts - should replace a previously reported digest with the runtime digest",
			dnlevEnabled:   true,
			pod:            newPod(imageVolumeMountPath),
			currentStatus:  runningStatus("containerA-id", runtimeMount(imageVolumeMountPath, otherImageDigest)),
			previousStatus: previousRunning("containerA-id", mountStatus(imageVolumeMountPath, imageDigest)),
			expected:       expectedRunning("containerA-id", mountStatus(imageVolumeMountPath, otherImageDigest)),
		},
		{
			name:           "with dynamic volume mounts - should keep the digest of the same container when the runtime omits the mount",
			dnlevEnabled:   true,
			pod:            newPod(imageVolumeMountPath),
			currentStatus:  runningStatus("containerA-id"),
			previousStatus: previousRunning("containerA-id", mountStatus(imageVolumeMountPath, imageDigest)),
			expected:       expectedRunning("containerA-id", mountStatus(imageVolumeMountPath, imageDigest)),
		},
		{
			name:                "with feature gate disabled - should drop a previously reported digest",
			imageDigestDisabled: true,
			pod:                 newPod(imageVolumeMountPath),
			currentStatus:       runningStatus("containerA-id", runtimeMount(imageVolumeMountPath, imageDigest)),
			previousStatus:      previousRunning("containerA-id", mountStatus(imageVolumeMountPath, imageDigest)),
			expected:            expectedRunning("containerA-id", mountStatus(imageVolumeMountPath, "")),
		},
		{
			name:                "with feature gate disabled - should drop the digest of a terminated container without a runtime status",
			imageDigestDisabled: true,
			pod:                 newPod(imageVolumeMountPath),
			currentStatus:       &kubecontainer.PodStatus{},
			previousStatus:      terminated("containerA-id", mountStatus(imageVolumeMountPath, imageDigest)),
			expected:            terminated("containerA-id", mountStatus(imageVolumeMountPath, "")),
		},
		{
			name:                "with feature gate disabled - should drop the digest of a terminated init container without a runtime status",
			imageDigestDisabled: true,
			initContainer:       true,
			pod:                 newPod(imageVolumeMountPath),
			currentStatus:       &kubecontainer.PodStatus{},
			previousStatus:      terminated("containerA-id", mountStatus(imageVolumeMountPath, imageDigest)),
			expected:            terminated("containerA-id", mountStatus(imageVolumeMountPath, "")),
		},
		{
			name:                "with dynamic volume mounts and feature gate disabled - should drop the digest of a removed container",
			dnlevEnabled:        true,
			imageDigestDisabled: true,
			pod:                 &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "my-pod"}},
			currentStatus:       runningStatus("containerA-id", runtimeMount(imageVolumeMountPath, imageDigest)),
			previousStatus:      previousRunning("containerA-id", mountStatus(imageVolumeMountPath, imageDigest)),
			expected: func() []v1.ContainerStatus {
				expected := expectedRunning("containerA-id", mountStatus(imageVolumeMountPath, ""))
				// A container removed from the spec is no longer allocated, so it reports no resources.
				expected[0].Resources = nil
				return expected
			}(),
		},
		{
			name: "with no image volume - should not include digest in status",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					NodeName: "node123",
					Containers: []v1.Container{
						{
							Name: "containerA",
						},
					},
				},
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
					},
				},
				ObjectMeta: metav1.ObjectMeta{Name: "my-pod", DeletionTimestamp: &now},
			},
			currentStatus: &kubecontainer.PodStatus{
				ContainerStatuses: []*kubecontainer.Status{
					{
						ID:    kubecontainer.ContainerID{Type: "test", ID: "containerA-id"},
						Name:  "containerA",
						State: kubecontainer.ContainerStateRunning,
					},
				},
			},
			previousStatus: []v1.ContainerStatus{
				runningState("containerA"),
			},
			expected: []v1.ContainerStatus{
				func() v1.ContainerStatus {
					containerStatus := runningState("containerA")
					containerStatus.ContainerID = "test://containerA-id"
					containerStatus.Resources = &v1.ResourceRequirements{}
					return containerStatus
				}(),
			},
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ImageVolume, true)
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DynamicNodeLocalEphemeralVolumes, test.dnlevEnabled)
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ImageVolumeWithDigest, !test.imageDigestDisabled)

			testKubelet := newTestKubelet(t, false /* controllerAttachDetachEnabled */)
			defer testKubelet.Cleanup()
			kl := testKubelet.kubelet

			spy := &imageRefSpy{
				FakeRuntime: &containertest.FakeRuntime{},
			}
			kl.containerRuntime = spy
			pod := test.pod
			containers, containerType := pod.Spec.Containers, podutil.Containers
			if test.initContainer {
				pod = pod.DeepCopy()
				pod.Spec.InitContainers, pod.Spec.Containers = pod.Spec.Containers, nil
				containers, containerType = pod.Spec.InitContainers, podutil.InitContainers
			}
			if test.actuatedMounts != nil {
				require.NoError(t, kl.actuatedState.SetContainer(tCtx.Logger(), pod.UID, containerType, v1.Container{Name: "containerA", VolumeMounts: test.actuatedMounts}))
			}
			// Like generateAPIPodStatus, only collect image volume names while the feature is enabled.
			var imageVolumeNames sets.Set[string]
			if !test.imageDigestDisabled {
				imageVolumeNames = sets.New(imageVolumeName)
			}
			previousStatus := slices.Clone(test.previousStatus)
			for i := range previousStatus {
				previousStatus[i] = *previousStatus[i].DeepCopy()
			}

			containerStatuses := kl.convertToAPIContainerStatuses(
				tCtx,
				pod,
				test.currentStatus,
				test.previousStatus,
				containers,
				imageVolumeNames,
				len(pod.Spec.InitContainers) > 0,
				containerType,
				false,
			)
			require.Len(t, containerStatuses, len(test.expected), "[test %s]", test.name)
			for i, status := range containerStatuses {
				assert.Equal(t, test.expected[i], status, "[test %s]", test.name)
			}
			assert.Zero(t, spy.getImageRefCalls, "GetImageRef must not be called")
			assert.Equal(t, previousStatus, test.previousStatus, "previous status must not be mutated")
		})
	}
}

func TestUpdateImageVolumeDigestMissingMetric(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ImageVolumeWithDigest, true)
	_ = legacyregistry.Register(metrics.ImageVolumeDigestMissing)
	const (
		imageVolumeName = "image-volume"
		imageDigest     = "sha256:abcd1234567890abcdef1234567890abcdef1234567890abcdef1234567890abcd"
	)
	pod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: "my-pod", UID: "my-pod-uid"},
		Spec: v1.PodSpec{
			Volumes: []v1.Volume{
				{Name: imageVolumeName, VolumeSource: v1.VolumeSource{Image: &v1.ImageVolumeSource{Reference: "registry.k8s.io/example:1.2.3"}}},
				{Name: "empty-dir", VolumeSource: v1.VolumeSource{EmptyDir: &v1.EmptyDirVolumeSource{}}},
			},
		},
	}
	running := v1.ContainerState{Running: &v1.ContainerStateRunning{}}
	terminated := v1.ContainerState{Terminated: &v1.ContainerStateTerminated{}}
	containerStatuses := func(state v1.ContainerState, volumeName, imageRef string) []v1.ContainerStatus {
		mount := v1.VolumeMountStatus{Name: volumeName, MountPath: "/mnt"}
		if imageRef != "" {
			mount.VolumeStatus = &v1.VolumeStatus{Image: &v1.ImageVolumeStatus{ImageRef: imageRef}}
		}
		return []v1.ContainerStatus{{Name: "container", State: state, VolumeMounts: []v1.VolumeMountStatus{mount}}}
	}

	tests := []struct {
		name           string
		previousStatus *v1.PodStatus
		status         v1.PodStatus
		expected       float64
	}{
		{
			name:     "digest reported",
			status:   v1.PodStatus{ContainerStatuses: containerStatuses(running, imageVolumeName, imageDigest)},
			expected: 0,
		},
		{
			name:     "digest missing",
			status:   v1.PodStatus{ContainerStatuses: containerStatuses(running, imageVolumeName, "")},
			expected: 1,
		},
		{
			name: "digest missing in init and ephemeral containers",
			status: v1.PodStatus{
				InitContainerStatuses:      containerStatuses(running, imageVolumeName, ""),
				EphemeralContainerStatuses: containerStatuses(running, imageVolumeName, ""),
			},
			expected: 2,
		},
		{
			name:     "container not running",
			status:   v1.PodStatus{ContainerStatuses: containerStatuses(terminated, imageVolumeName, "")},
			expected: 0,
		},
		{
			name:     "not an image volume",
			status:   v1.PodStatus{ContainerStatuses: containerStatuses(running, "empty-dir", "")},
			expected: 0,
		},
		{
			name:           "digest reported after it was missing",
			previousStatus: &v1.PodStatus{ContainerStatuses: containerStatuses(running, imageVolumeName, "")},
			status:         v1.PodStatus{ContainerStatuses: containerStatuses(running, imageVolumeName, imageDigest)},
			expected:       0,
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			tCtx := ktesting.Init(t)
			testKubelet := newTestKubelet(t, false /* controllerAttachDetachEnabled */)
			defer testKubelet.Cleanup()
			kl := testKubelet.kubelet

			if test.previousStatus != nil {
				kl.statusManager.SetPodStatus(tCtx.Logger(), pod, *test.previousStatus)
				kl.updateImageVolumeDigestMissingMetric([]*v1.Pod{pod})
			}
			kl.statusManager.SetPodStatus(tCtx.Logger(), pod, test.status)
			kl.updateImageVolumeDigestMissingMetric([]*v1.Pod{pod})

			value, err := testutil.GetGaugeMetricValue(metrics.ImageVolumeDigestMissing)
			require.NoError(t, err)
			assert.InDelta(t, test.expected, value, 0.001)
		})
	}
}

func TestConvertToAPIContainerStatusesVolumeMounts(t *testing.T) {
	tCtx := ktesting.Init(t)
	rroDisabled := v1.RecursiveReadOnlyDisabled

	volMount1 := v1.VolumeMount{
		Name:      "vol1",
		MountPath: "/mnt/vol1",
	}
	volMount2 := v1.VolumeMount{
		Name:      "vol2",
		MountPath: "/mnt/vol2",
		ReadOnly:  true,
	}
	volMountStatus1 := v1.VolumeMountStatus{
		Name:      "vol1",
		MountPath: "/mnt/vol1",
	}
	volMountStatus2 := v1.VolumeMountStatus{
		Name:              "vol2",
		MountPath:         "/mnt/vol2",
		ReadOnly:          true,
		RecursiveReadOnly: &rroDisabled,
	}

	makePod := func(mounts []v1.VolumeMount) *v1.Pod {
		return &v1.Pod{
			ObjectMeta: metav1.ObjectMeta{Name: "my-pod", UID: "pod-uid"},
			Spec: v1.PodSpec{
				Containers: []v1.Container{
					{
						Name:         "containerA",
						Image:        "busybox",
						VolumeMounts: mounts,
					},
				},
			},
		}
	}

	tests := []struct {
		name                string
		featureGateDisabled bool
		pod                 *v1.Pod
		setActuated         bool
		actuatedMounts      []v1.VolumeMount
		currentStatus       *kubecontainer.PodStatus
		previousStatus      []v1.ContainerStatus
		expectedMounts      []v1.VolumeMountStatus
	}{
		{
			name:           "waiting container uses spec volumeMounts",
			pod:            makePod([]v1.VolumeMount{volMount1}),
			currentStatus:  &kubecontainer.PodStatus{},
			expectedMounts: []v1.VolumeMountStatus{volMountStatus1},
		},
		{
			name:           "running container without previousStatus uses actuated volumeMounts",
			pod:            makePod([]v1.VolumeMount{volMount1, volMount2}),
			setActuated:    true,
			actuatedMounts: []v1.VolumeMount{volMount1, volMount2},
			currentStatus: &kubecontainer.PodStatus{
				ContainerStatuses: []*kubecontainer.Status{
					{
						ID:    kubecontainer.ContainerID{Type: "test", ID: "c1"},
						Name:  "containerA",
						State: kubecontainer.ContainerStateRunning,
					},
				},
			},
			expectedMounts: []v1.VolumeMountStatus{volMountStatus1, volMountStatus2},
		},
		{
			name:           "running container before restart reports actuated volumeMounts instead of updated spec",
			pod:            makePod([]v1.VolumeMount{volMount1, volMount2}),
			setActuated:    true,
			actuatedMounts: []v1.VolumeMount{volMount1},
			currentStatus: &kubecontainer.PodStatus{
				ContainerStatuses: []*kubecontainer.Status{
					{
						ID:    kubecontainer.ContainerID{Type: "test", ID: "c1"},
						Name:  "containerA",
						State: kubecontainer.ContainerStateRunning,
					},
				},
			},
			previousStatus: []v1.ContainerStatus{
				{
					Name:         "containerA",
					ContainerID:  "test://c1",
					State:        v1.ContainerState{Running: &v1.ContainerStateRunning{}},
					VolumeMounts: []v1.VolumeMountStatus{volMountStatus1},
				},
			},
			expectedMounts: []v1.VolumeMountStatus{volMountStatus1},
		},
		{
			name:           "restarted container with added volumeMount updates status from actuated state",
			pod:            makePod([]v1.VolumeMount{volMount1, volMount2}),
			setActuated:    true,
			actuatedMounts: []v1.VolumeMount{volMount1, volMount2},
			currentStatus: &kubecontainer.PodStatus{
				ContainerStatuses: []*kubecontainer.Status{
					{
						ID:    kubecontainer.ContainerID{Type: "test", ID: "c2"},
						Name:  "containerA",
						State: kubecontainer.ContainerStateRunning,
					},
				},
			},
			previousStatus: []v1.ContainerStatus{
				{
					Name:         "containerA",
					ContainerID:  "test://c1",
					State:        v1.ContainerState{Running: &v1.ContainerStateRunning{}},
					VolumeMounts: []v1.VolumeMountStatus{volMountStatus1},
				},
			},
			expectedMounts: []v1.VolumeMountStatus{volMountStatus1, volMountStatus2},
		},
		{
			name:           "restarted container with all volumeMounts removed clears old volumeMounts",
			pod:            makePod(nil),
			setActuated:    true,
			actuatedMounts: nil,
			currentStatus: &kubecontainer.PodStatus{
				ContainerStatuses: []*kubecontainer.Status{
					{
						ID:    kubecontainer.ContainerID{Type: "test", ID: "c2"},
						Name:  "containerA",
						State: kubecontainer.ContainerStateRunning,
					},
				},
			},
			previousStatus: []v1.ContainerStatus{
				{
					Name:         "containerA",
					ContainerID:  "test://c1",
					State:        v1.ContainerState{Running: &v1.ContainerStateRunning{}},
					VolumeMounts: []v1.VolumeMountStatus{volMountStatus1},
				},
			},
			expectedMounts: nil,
		},
		{
			name: "container without actuated volumeMounts preserves previousStatus volumeMounts for same container ID",
			pod:  makePod([]v1.VolumeMount{volMount1}),
			currentStatus: &kubecontainer.PodStatus{
				ContainerStatuses: []*kubecontainer.Status{
					{
						ID:    kubecontainer.ContainerID{Type: "test", ID: "c1"},
						Name:  "containerA",
						State: kubecontainer.ContainerStateRunning,
					},
				},
			},
			previousStatus: []v1.ContainerStatus{
				{
					Name:         "containerA",
					ContainerID:  "test://c1",
					State:        v1.ContainerState{Running: &v1.ContainerStateRunning{}},
					VolumeMounts: []v1.VolumeMountStatus{volMountStatus1},
				},
			},
			expectedMounts: []v1.VolumeMountStatus{volMountStatus1},
		},
		{
			name:           "container starting with no volumeMounts after waiting with volumeMounts clears waiting volumeMounts",
			pod:            makePod(nil),
			setActuated:    true,
			actuatedMounts: nil,
			currentStatus: &kubecontainer.PodStatus{
				ContainerStatuses: []*kubecontainer.Status{
					{
						ID:    kubecontainer.ContainerID{Type: "test", ID: "c1"},
						Name:  "containerA",
						State: kubecontainer.ContainerStateRunning,
					},
				},
			},
			previousStatus: []v1.ContainerStatus{
				{
					Name:         "containerA",
					ContainerID:  "",
					State:        v1.ContainerState{Waiting: &v1.ContainerStateWaiting{Reason: PodInitializing}},
					VolumeMounts: []v1.VolumeMountStatus{volMountStatus1},
				},
			},
			expectedMounts: nil,
		},
		{
			name:                "feature gate disabled preserves previousStatus volumeMounts as immutable",
			featureGateDisabled: true,
			pod:                 makePod([]v1.VolumeMount{volMount1, volMount2}),
			setActuated:         true,
			actuatedMounts:      []v1.VolumeMount{volMount1, volMount2},
			currentStatus: &kubecontainer.PodStatus{
				ContainerStatuses: []*kubecontainer.Status{
					{
						ID:    kubecontainer.ContainerID{Type: "test", ID: "c2"},
						Name:  "containerA",
						State: kubecontainer.ContainerStateRunning,
					},
				},
			},
			previousStatus: []v1.ContainerStatus{
				{
					Name:         "containerA",
					ContainerID:  "test://c1",
					State:        v1.ContainerState{Running: &v1.ContainerStateRunning{}},
					VolumeMounts: []v1.VolumeMountStatus{volMountStatus1},
				},
			},
			expectedMounts: []v1.VolumeMountStatus{volMountStatus1},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DynamicNodeLocalEphemeralVolumes, !test.featureGateDisabled)
			testKubelet := newTestKubelet(t, false /* controllerAttachDetachEnabled */)
			defer testKubelet.Cleanup()
			kl := testKubelet.kubelet
			if test.setActuated {
				require.NoError(t, kl.actuatedState.SetContainer(tCtx.Logger(), test.pod.UID, podutil.Containers, v1.Container{
					Name:         "containerA",
					VolumeMounts: test.actuatedMounts,
				}))
			}

			statuses := kl.convertToAPIContainerStatuses(
				tCtx,
				test.pod,
				test.currentStatus,
				test.previousStatus,
				test.pod.Spec.Containers,
				nil,
				false,
				podutil.Containers,
				false,
			)
			require.Len(t, statuses, 1)
			assert.Equal(t, test.expectedMounts, statuses[0].VolumeMounts)
		})
	}
}

func TestConvertToAPIPodLevelResourcesStatusWithOverhead(t *testing.T) {
	featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
		features.PodLevelResources:                       true,
		features.InPlacePodLevelResourcesVerticalScaling: true,
	})

	testKubelet := newTestKubelet(t, false)
	defer testKubelet.Cleanup()
	kl := testKubelet.kubelet

	mockPCM := cmtesting.NewMockPodContainerManager(t)
	mockCM := cmtesting.NewMockContainerManager(t)
	mockCM.EXPECT().NewPodContainerManager().Return(mockPCM).Maybe()
	kl.containerManager = mockCM

	mockPCM.EXPECT().GetPodCgroupConfig(mock.Anything, v1.ResourceMemory).Return(nil, errors.New("cgroup not found")).Maybe()
	mockPCM.EXPECT().GetPodCgroupConfig(mock.Anything, v1.ResourceCPU).Return(nil, errors.New("cgroup not found")).Maybe()

	cases := []struct {
		name        string
		pod         *v1.Pod
		oldStatus   v1.PodStatus
		expectedRes *v1.ResourceRequirements
	}{
		{
			name: "running pod with overhead adds overhead to fallback requests and limits",
			pod: &v1.Pod{
				Status: v1.PodStatus{Phase: v1.PodRunning},
				Spec: v1.PodSpec{
					Overhead: v1.ResourceList{
						v1.ResourceCPU:    resource.MustParse("500m"),
						v1.ResourceMemory: resource.MustParse("200Mi"),
					},
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("1"),
							v1.ResourceMemory: resource.MustParse("1Gi"),
						},
						Limits: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("2"),
							v1.ResourceMemory: resource.MustParse("2Gi"),
						},
					},
				},
			},
			oldStatus: v1.PodStatus{Phase: v1.PodRunning},
			expectedRes: &v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("1.5"),
					v1.ResourceMemory: resource.MustParse("1224Mi"),
				},
				Limits: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("2.5"),
					v1.ResourceMemory: resource.MustParse("2248Mi"),
				},
			},
		},
		{
			name: "running pod preserves old status resources without double-adding overhead",
			pod: &v1.Pod{
				Status: v1.PodStatus{
					Phase: v1.PodRunning,
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("1.5"),
							v1.ResourceMemory: resource.MustParse("1224Mi"),
						},
						Limits: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("2.5"),
							v1.ResourceMemory: resource.MustParse("2248Mi"),
						},
					},
					AllocatedResources: v1.ResourceList{
						v1.ResourceCPU:    resource.MustParse("1.5"),
						v1.ResourceMemory: resource.MustParse("1224Mi"),
					},
				},
				Spec: v1.PodSpec{
					Overhead: v1.ResourceList{
						v1.ResourceCPU:    resource.MustParse("500m"),
						v1.ResourceMemory: resource.MustParse("200Mi"),
					},
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("1"),
							v1.ResourceMemory: resource.MustParse("1Gi"),
						},
						Limits: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("2"),
							v1.ResourceMemory: resource.MustParse("2Gi"),
						},
					},
				},
			},
			oldStatus: v1.PodStatus{
				Phase: v1.PodRunning,
				Resources: &v1.ResourceRequirements{
					Requests: v1.ResourceList{
						v1.ResourceCPU:    resource.MustParse("1.5"),
						v1.ResourceMemory: resource.MustParse("1224Mi"),
					},
					Limits: v1.ResourceList{
						v1.ResourceCPU:    resource.MustParse("2.5"),
						v1.ResourceMemory: resource.MustParse("2248Mi"),
					},
				},
			},
			expectedRes: &v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("1.5"),
					v1.ResourceMemory: resource.MustParse("1224Mi"),
				},
				Limits: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("2.5"),
					v1.ResourceMemory: resource.MustParse("2248Mi"),
				},
			},
		},
		{
			name: "running pod memory request upsize updates status to new spec value rather than preserving old status",
			pod: &v1.Pod{
				Status: v1.PodStatus{
					Phase: v1.PodRunning,
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("1224Mi"),
						},
					},
					AllocatedResources: v1.ResourceList{
						v1.ResourceMemory: resource.MustParse("1224Mi"),
					},
				},
				Spec: v1.PodSpec{
					Overhead: v1.ResourceList{
						v1.ResourceMemory: resource.MustParse("200Mi"),
					},
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("2Gi"),
						},
					},
				},
			},
			oldStatus: v1.PodStatus{
				Phase: v1.PodRunning,
				Resources: &v1.ResourceRequirements{
					Requests: v1.ResourceList{
						v1.ResourceMemory: resource.MustParse("1224Mi"),
					},
				},
			},
			expectedRes: &v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceMemory: resource.MustParse("2248Mi"),
				},
				Limits: v1.ResourceList{},
			},
		},
		{
			name: "running pod memory request downsize updates status to new spec value rather than preserving old status",
			pod: &v1.Pod{
				Status: v1.PodStatus{
					Phase: v1.PodRunning,
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("2248Mi"),
						},
					},
					AllocatedResources: v1.ResourceList{
						v1.ResourceMemory: resource.MustParse("2248Mi"),
					},
				},
				Spec: v1.PodSpec{
					Overhead: v1.ResourceList{
						v1.ResourceMemory: resource.MustParse("200Mi"),
					},
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("1Gi"),
						},
					},
				},
			},
			oldStatus: v1.PodStatus{
				Phase: v1.PodRunning,
				Resources: &v1.ResourceRequirements{
					Requests: v1.ResourceList{
						v1.ResourceMemory: resource.MustParse("2248Mi"),
					},
				},
			},
			expectedRes: &v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceMemory: resource.MustParse("1224Mi"),
				},
				Limits: v1.ResourceList{},
			},
		},
		{
			name: "running pod without memory request clears memory request from status",
			pod: &v1.Pod{
				Status: v1.PodStatus{
					Phase: v1.PodRunning,
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("1224Mi"),
						},
					},
					AllocatedResources: v1.ResourceList{
						v1.ResourceMemory: resource.MustParse("1224Mi"),
					},
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{Name: "c1"},
					},
				},
			},
			oldStatus: v1.PodStatus{
				Phase: v1.PodRunning,
				Resources: &v1.ResourceRequirements{
					Requests: v1.ResourceList{
						v1.ResourceMemory: resource.MustParse("1224Mi"),
					},
				},
			},
			expectedRes: &v1.ResourceRequirements{
				Requests: v1.ResourceList{},
				Limits:   v1.ResourceList{},
			},
		},
		{
			name: "running pod with container-level resources and overhead (spec.resources nil) adds overhead to fallback requests and limits",
			pod: &v1.Pod{
				Status: v1.PodStatus{Phase: v1.PodRunning},
				Spec: v1.PodSpec{
					Overhead: v1.ResourceList{
						v1.ResourceCPU:    resource.MustParse("500m"),
						v1.ResourceMemory: resource.MustParse("200Mi"),
					},
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("1"),
									v1.ResourceMemory: resource.MustParse("1Gi"),
								},
								Limits: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("2"),
									v1.ResourceMemory: resource.MustParse("2Gi"),
								},
							},
						},
					},
				},
			},
			oldStatus: v1.PodStatus{Phase: v1.PodRunning},
			expectedRes: &v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("1.5"),
					v1.ResourceMemory: resource.MustParse("1224Mi"),
				},
				Limits: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("2.5"),
					v1.ResourceMemory: resource.MustParse("2248Mi"),
				},
			},
		},
		{
			name: "running pod with requests and overhead but no limits does not add overhead as a limit",
			pod: &v1.Pod{
				Status: v1.PodStatus{Phase: v1.PodRunning},
				Spec: v1.PodSpec{
					Overhead: v1.ResourceList{
						v1.ResourceCPU:    resource.MustParse("500m"),
						v1.ResourceMemory: resource.MustParse("200Mi"),
					},
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("1"),
							v1.ResourceMemory: resource.MustParse("1Gi"),
						},
					},
				},
			},
			oldStatus: v1.PodStatus{Phase: v1.PodRunning},
			expectedRes: &v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("1.5"),
					v1.ResourceMemory: resource.MustParse("1224Mi"),
				},
				Limits: v1.ResourceList{},
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := kl.convertToAPIPodLevelResourcesStatus(klog.Background(), tc.pod, tc.oldStatus, tc.pod.Status.Phase)
			if !apiequality.Semantic.DeepEqual(tc.expectedRes, got) {
				t.Errorf("Unexpected resources (-want,+got):\n%s", cmp.Diff(tc.expectedRes, got))
			}
		})
	}
}

func Test_generateAPIPodStatus(t *testing.T) {
	desiredState := v1.PodSpec{
		NodeName: "machine",
		Containers: []v1.Container{
			{Name: "containerA"},
			{Name: "containerB"},
		},
		RestartPolicy: v1.RestartPolicyAlways,
	}
	sandboxReadyStatus := &kubecontainer.PodStatus{
		SandboxStatuses: []*runtimeapi.PodSandboxStatus{
			{
				Network: &runtimeapi.PodSandboxNetworkStatus{
					Ip: "10.0.0.10",
				},
				Metadata: &runtimeapi.PodSandboxMetadata{Attempt: uint32(0)},
				State:    runtimeapi.PodSandboxState_SANDBOX_READY,
			},
		},
	}
	withResources := func(cs v1.ContainerStatus) v1.ContainerStatus {
		cs.Resources = &v1.ResourceRequirements{}
		return cs
	}

	now := metav1.Now()
	normalized_now := now.Rfc3339Copy()

	tests := []struct {
		name                                           string
		pod                                            *v1.Pod
		currentStatus                                  *kubecontainer.PodStatus
		unreadyContainer                               []string
		previousStatus                                 v1.PodStatus
		isPodTerminal                                  bool
		expected                                       v1.PodStatus
		expectedPodDisruptionCondition                 *v1.PodCondition
		expectedPodReadyToStartContainersCondition     v1.PodCondition
		inPlacePodLevelResourcesVerticalScalingEnabled bool
		enableDRANodeAllocatableResources              bool
	}{
		{
			name: "pod disruption condition is copied over and the phase is set to failed when deleted",
			pod: &v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
						runningState("containerB"),
					},
					Conditions: []v1.PodCondition{{
						Type:               v1.DisruptionTarget,
						Status:             v1.ConditionTrue,
						LastTransitionTime: normalized_now,
					}},
				},
				ObjectMeta: metav1.ObjectMeta{Name: "my-pod", DeletionTimestamp: &now},
			},
			currentStatus: sandboxReadyStatus,
			previousStatus: v1.PodStatus{
				ContainerStatuses: []v1.ContainerStatus{
					runningState("containerA"),
					runningState("containerB"),
				},
				Conditions: []v1.PodCondition{{
					Type:               v1.DisruptionTarget,
					Status:             v1.ConditionTrue,
					LastTransitionTime: normalized_now,
				}},
			},
			isPodTerminal: true,
			expected: v1.PodStatus{
				Phase:    v1.PodFailed,
				HostIP:   "127.0.0.1",
				HostIPs:  []v1.HostIP{{IP: "127.0.0.1"}, {IP: "::1"}},
				QOSClass: v1.PodQOSBestEffort,
				Conditions: []v1.PodCondition{
					{Type: v1.PodInitialized, Status: v1.ConditionTrue},
					{Type: v1.PodReady, Status: v1.ConditionFalse, Reason: "PodFailed"},
					{Type: v1.ContainersReady, Status: v1.ConditionFalse, Reason: "PodFailed"},
					{Type: v1.PodScheduled, Status: v1.ConditionTrue},
				},
				ContainerStatuses: []v1.ContainerStatus{
					ready(waitingWithLastTerminationUnknown("containerA", 0)),
					ready(waitingWithLastTerminationUnknown("containerB", 0)),
				},
			},
			expectedPodDisruptionCondition: &v1.PodCondition{
				Type:               v1.DisruptionTarget,
				Status:             v1.ConditionTrue,
				LastTransitionTime: normalized_now,
			},
			expectedPodReadyToStartContainersCondition: v1.PodCondition{
				Type:   v1.PodReadyToStartContainers,
				Status: v1.ConditionTrue,
			},
		},
		{
			name: "current status ready, with previous statuses and deletion",
			pod: &v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
						runningState("containerB"),
					},
				},
				ObjectMeta: metav1.ObjectMeta{Name: "my-pod", DeletionTimestamp: &now},
			},
			currentStatus: sandboxReadyStatus,
			previousStatus: v1.PodStatus{
				ContainerStatuses: []v1.ContainerStatus{
					runningState("containerA"),
					runningState("containerB"),
				},
			},
			expected: v1.PodStatus{
				Phase:    v1.PodRunning,
				HostIP:   "127.0.0.1",
				HostIPs:  []v1.HostIP{{IP: "127.0.0.1"}, {IP: "::1"}},
				QOSClass: v1.PodQOSBestEffort,
				Conditions: []v1.PodCondition{
					{Type: v1.PodInitialized, Status: v1.ConditionTrue},
					{Type: v1.PodReady, Status: v1.ConditionTrue},
					{Type: v1.ContainersReady, Status: v1.ConditionTrue},
					{Type: v1.PodScheduled, Status: v1.ConditionTrue},
				},
				ContainerStatuses: []v1.ContainerStatus{
					ready(waitingWithLastTerminationUnknown("containerA", 0)),
					ready(waitingWithLastTerminationUnknown("containerB", 0)),
				},
			},
			expectedPodReadyToStartContainersCondition: v1.PodCondition{
				Type:   v1.PodReadyToStartContainers,
				Status: v1.ConditionTrue,
			},
		},
		{
			name: "current status ready, with previous statuses and deletion, InPlacePodLevelResourcesVerticalScaling enabled",
			pod: &v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
						runningState("containerB"),
					},
				},
				ObjectMeta: metav1.ObjectMeta{Name: "my-pod", DeletionTimestamp: &now},
			},
			currentStatus: sandboxReadyStatus,
			previousStatus: v1.PodStatus{
				ContainerStatuses: []v1.ContainerStatus{
					runningState("containerA"),
					runningState("containerB"),
				},
			},
			expected: v1.PodStatus{
				Phase:    v1.PodRunning,
				HostIP:   "127.0.0.1",
				HostIPs:  []v1.HostIP{{IP: "127.0.0.1"}, {IP: "::1"}},
				QOSClass: v1.PodQOSBestEffort,
				Conditions: []v1.PodCondition{
					{Type: v1.PodInitialized, Status: v1.ConditionTrue},
					{Type: v1.PodReady, Status: v1.ConditionTrue},
					{Type: v1.ContainersReady, Status: v1.ConditionTrue},
					{Type: v1.PodScheduled, Status: v1.ConditionTrue},
				},
				ContainerStatuses: []v1.ContainerStatus{
					ready(waitingWithLastTerminationUnknown("containerA", 0)),
					ready(waitingWithLastTerminationUnknown("containerB", 0)),
				},
				Resources: &v1.ResourceRequirements{
					Requests: v1.ResourceList{},
					Limits:   v1.ResourceList{},
				},
			},
			expectedPodReadyToStartContainersCondition: v1.PodCondition{
				Type:   v1.PodReadyToStartContainers,
				Status: v1.ConditionTrue,
			},
			inPlacePodLevelResourcesVerticalScalingEnabled: true,
		},
		{
			name: "current status ready, with previous statuses and no deletion",
			pod: &v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
						runningState("containerB"),
					},
				},
			},
			currentStatus: sandboxReadyStatus,
			previousStatus: v1.PodStatus{
				ContainerStatuses: []v1.ContainerStatus{
					runningState("containerA"),
					runningState("containerB"),
				},
			},
			expected: v1.PodStatus{
				Phase:    v1.PodRunning,
				HostIP:   "127.0.0.1",
				HostIPs:  []v1.HostIP{{IP: "127.0.0.1"}, {IP: "::1"}},
				QOSClass: v1.PodQOSBestEffort,
				Conditions: []v1.PodCondition{
					{Type: v1.PodInitialized, Status: v1.ConditionTrue},
					{Type: v1.PodReady, Status: v1.ConditionTrue},
					{Type: v1.ContainersReady, Status: v1.ConditionTrue},
					{Type: v1.PodScheduled, Status: v1.ConditionTrue},
				},
				ContainerStatuses: []v1.ContainerStatus{
					ready(waitingWithLastTerminationUnknown("containerA", 1)),
					ready(waitingWithLastTerminationUnknown("containerB", 1)),
				},
			},
			expectedPodReadyToStartContainersCondition: v1.PodCondition{
				Type:   v1.PodReadyToStartContainers,
				Status: v1.ConditionTrue,
			},
		},
		{
			name: "current status ready, with previous statuses and no deletion, InPlacePodLevelResourcesVerticalScaling enabled",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					NodeName: "machine",
					Containers: []v1.Container{
						{
							Name: "containerA",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: resource.MustParse("100Mi"),
								},
							},
						},
						{
							Name: "containerB",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("200m"),
									v1.ResourceMemory: resource.MustParse("200Mi"),
								},
							},
						},
					},
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("300m"),
							v1.ResourceMemory: resource.MustParse("300Mi"),
						},
					},
					RestartPolicy: v1.RestartPolicyAlways,
				},
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
						runningState("containerB"),
					},
				},
			},
			currentStatus: sandboxReadyStatus,
			previousStatus: v1.PodStatus{
				ContainerStatuses: []v1.ContainerStatus{
					runningState("containerA"),
					runningState("containerB"),
				},
			},
			expected: v1.PodStatus{
				Phase:    v1.PodRunning,
				HostIP:   "127.0.0.1",
				HostIPs:  []v1.HostIP{{IP: "127.0.0.1"}, {IP: "::1"}},
				QOSClass: v1.PodQOSBurstable,
				Conditions: []v1.PodCondition{
					{Type: v1.PodInitialized, Status: v1.ConditionTrue},
					{Type: v1.PodReady, Status: v1.ConditionTrue},
					{Type: v1.ContainersReady, Status: v1.ConditionTrue},
					{Type: v1.PodScheduled, Status: v1.ConditionTrue},
				},
				ContainerStatuses: []v1.ContainerStatus{
					{
						Name:  "containerA",
						State: v1.ContainerState{Waiting: &v1.ContainerStateWaiting{Reason: ContainerCreating}},
						LastTerminationState: v1.ContainerState{
							Terminated: &v1.ContainerStateTerminated{
								ExitCode: 137,
								Reason:   kubecontainer.ContainerReasonStatusUnknown,
								Message:  "The container could not be located when the pod was deleted.  The container used to be Running",
							},
						},
						Ready:        true,
						RestartCount: 1,
					},
					{
						Name:  "containerB",
						State: v1.ContainerState{Waiting: &v1.ContainerStateWaiting{Reason: ContainerCreating}},
						LastTerminationState: v1.ContainerState{
							Terminated: &v1.ContainerStateTerminated{
								ExitCode: 137,
								Reason:   kubecontainer.ContainerReasonStatusUnknown,
								Message:  "The container could not be located when the pod was deleted.  The container used to be Running",
							},
						},
						Ready:        true,
						RestartCount: 1,
					},
				},
				Resources: &v1.ResourceRequirements{
					Requests: v1.ResourceList{
						v1.ResourceCPU:    resource.MustParse("300m"),
						v1.ResourceMemory: resource.MustParse("300Mi"),
					},
					Limits: v1.ResourceList{},
				},
				AllocatedResources: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("300m"),
					v1.ResourceMemory: resource.MustParse("300Mi"),
				},
				InitContainerStatuses:      []v1.ContainerStatus{},
				EphemeralContainerStatuses: []v1.ContainerStatus{},
			},
			expectedPodReadyToStartContainersCondition: v1.PodCondition{
				Type:   v1.PodReadyToStartContainers,
				Status: v1.ConditionTrue,
			},
			inPlacePodLevelResourcesVerticalScalingEnabled: true,
		},
		{
			name: "terminal phase cannot be changed (apiserver previous is succeeded)",
			pod: &v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					Phase: v1.PodSucceeded,
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
						runningState("containerB"),
					},
				},
			},
			currentStatus: &kubecontainer.PodStatus{},
			previousStatus: v1.PodStatus{
				ContainerStatuses: []v1.ContainerStatus{
					runningState("containerA"),
					runningState("containerB"),
				},
			},
			expected: v1.PodStatus{
				Phase:    v1.PodSucceeded,
				HostIP:   "127.0.0.1",
				HostIPs:  []v1.HostIP{{IP: "127.0.0.1"}, {IP: "::1"}},
				QOSClass: v1.PodQOSBestEffort,
				Conditions: []v1.PodCondition{
					{Type: v1.PodInitialized, Status: v1.ConditionTrue, Reason: "PodCompleted"},
					{Type: v1.PodReady, Status: v1.ConditionFalse, Reason: "PodCompleted"},
					{Type: v1.ContainersReady, Status: v1.ConditionFalse, Reason: "PodCompleted"},
					{Type: v1.PodScheduled, Status: v1.ConditionTrue},
				},
				ContainerStatuses: []v1.ContainerStatus{
					ready(waitingWithLastTerminationUnknown("containerA", 1)),
					ready(waitingWithLastTerminationUnknown("containerB", 1)),
				},
			},
			expectedPodReadyToStartContainersCondition: v1.PodCondition{
				Type:    v1.PodReadyToStartContainers,
				Status:  v1.ConditionFalse,
				Reason:  kubetypes.PodSandboxNotReadyReason,
				Message: kubetypes.PodSandboxNotReadyMsgNoPodSandbox,
			},
		},
		{
			name: "terminal phase from previous status must remain terminal, restartAlways",
			pod: &v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					Phase: v1.PodRunning,
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
						runningState("containerB"),
					},
				},
			},
			currentStatus: &kubecontainer.PodStatus{},
			previousStatus: v1.PodStatus{
				Phase: v1.PodSucceeded,
				ContainerStatuses: []v1.ContainerStatus{
					runningState("containerA"),
					runningState("containerB"),
				},
				// Reason and message should be preserved
				Reason:  "Test",
				Message: "test",
			},
			expected: v1.PodStatus{
				Phase:    v1.PodSucceeded,
				HostIP:   "127.0.0.1",
				HostIPs:  []v1.HostIP{{IP: "127.0.0.1"}, {IP: "::1"}},
				QOSClass: v1.PodQOSBestEffort,
				Conditions: []v1.PodCondition{
					{Type: v1.PodInitialized, Status: v1.ConditionTrue, Reason: "PodCompleted"},
					{Type: v1.PodReady, Status: v1.ConditionFalse, Reason: "PodCompleted"},
					{Type: v1.ContainersReady, Status: v1.ConditionFalse, Reason: "PodCompleted"},
					{Type: v1.PodScheduled, Status: v1.ConditionTrue},
				},
				ContainerStatuses: []v1.ContainerStatus{
					ready(waitingWithLastTerminationUnknown("containerA", 1)),
					ready(waitingWithLastTerminationUnknown("containerB", 1)),
				},
				Reason:  "Test",
				Message: "test",
			},
			expectedPodReadyToStartContainersCondition: v1.PodCondition{
				Type:    v1.PodReadyToStartContainers,
				Status:  v1.ConditionFalse,
				Reason:  kubetypes.PodSandboxNotReadyReason,
				Message: kubetypes.PodSandboxNotReadyMsgNoPodSandbox,
			},
		},
		{
			name: "terminal phase from previous status must remain terminal, restartNever",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					NodeName: "machine",
					Containers: []v1.Container{
						{Name: "containerA"},
						{Name: "containerB"},
					},
					RestartPolicy: v1.RestartPolicyNever,
				},
				Status: v1.PodStatus{
					Phase: v1.PodRunning,
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
						runningState("containerB"),
					},
				},
			},
			currentStatus: &kubecontainer.PodStatus{},
			previousStatus: v1.PodStatus{
				Phase: v1.PodSucceeded,
				ContainerStatuses: []v1.ContainerStatus{
					succeededState("containerA"),
					succeededState("containerB"),
				},
				// Reason and message should be preserved
				Reason:  "Test",
				Message: "test",
			},
			expected: v1.PodStatus{
				Phase:    v1.PodSucceeded,
				HostIP:   "127.0.0.1",
				HostIPs:  []v1.HostIP{{IP: "127.0.0.1"}, {IP: "::1"}},
				QOSClass: v1.PodQOSBestEffort,
				Conditions: []v1.PodCondition{
					{Type: v1.PodInitialized, Status: v1.ConditionTrue, Reason: "PodCompleted"},
					{Type: v1.PodReady, Status: v1.ConditionFalse, Reason: "PodCompleted"},
					{Type: v1.ContainersReady, Status: v1.ConditionFalse, Reason: "PodCompleted"},
					{Type: v1.PodScheduled, Status: v1.ConditionTrue},
				},
				ContainerStatuses: []v1.ContainerStatus{
					ready(succeededState("containerA")),
					ready(succeededState("containerB")),
				},
				Reason:  "Test",
				Message: "test",
			},
			expectedPodReadyToStartContainersCondition: v1.PodCondition{
				Type:    v1.PodReadyToStartContainers,
				Status:  v1.ConditionFalse,
				Reason:  kubetypes.PodSandboxNotReadyReason,
				Message: kubetypes.PodSandboxNotReadyMsgNoPodSandbox,
			},
		},
		{
			name: "running can revert to pending",
			pod: &v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					Phase: v1.PodRunning,
					ContainerStatuses: []v1.ContainerStatus{
						runningState("containerA"),
						runningState("containerB"),
					},
				},
			},
			currentStatus: sandboxReadyStatus,
			previousStatus: v1.PodStatus{
				ContainerStatuses: []v1.ContainerStatus{
					waitingState("containerA"),
					waitingState("containerB"),
				},
			},
			expected: v1.PodStatus{
				Phase:    v1.PodPending,
				HostIP:   "127.0.0.1",
				HostIPs:  []v1.HostIP{{IP: "127.0.0.1"}, {IP: "::1"}},
				QOSClass: v1.PodQOSBestEffort,
				Conditions: []v1.PodCondition{
					{Type: v1.PodInitialized, Status: v1.ConditionTrue},
					{Type: v1.PodReady, Status: v1.ConditionTrue},
					{Type: v1.ContainersReady, Status: v1.ConditionTrue},
					{Type: v1.PodScheduled, Status: v1.ConditionTrue},
				},
				ContainerStatuses: []v1.ContainerStatus{
					ready(waitingStateWithReason("containerA", "ContainerCreating")),
					ready(waitingStateWithReason("containerB", "ContainerCreating")),
				},
			},
			expectedPodReadyToStartContainersCondition: v1.PodCondition{
				Type:   v1.PodReadyToStartContainers,
				Status: v1.ConditionTrue,
			},
		},
		{
			name: "reason and message are preserved when phase doesn't change",
			pod: &v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					Phase: v1.PodRunning,
					ContainerStatuses: []v1.ContainerStatus{
						waitingState("containerA"),
						waitingState("containerB"),
					},
				},
			},
			currentStatus: &kubecontainer.PodStatus{
				SandboxStatuses: sandboxReadyStatus.SandboxStatuses,
				ContainerStatuses: []*kubecontainer.Status{
					{
						ID:        kubecontainer.ContainerID{ID: "foo"},
						Name:      "containerB",
						StartedAt: time.Unix(1, 0).UTC(),
						State:     kubecontainer.ContainerStateRunning,
					},
				},
			},
			previousStatus: v1.PodStatus{
				Phase:   v1.PodPending,
				Reason:  "Test",
				Message: "test",
				ContainerStatuses: []v1.ContainerStatus{
					waitingState("containerA"),
					runningState("containerB"),
				},
			},
			expected: v1.PodStatus{
				Phase:    v1.PodPending,
				Reason:   "Test",
				Message:  "test",
				HostIP:   "127.0.0.1",
				HostIPs:  []v1.HostIP{{IP: "127.0.0.1"}, {IP: "::1"}},
				QOSClass: v1.PodQOSBestEffort,
				Conditions: []v1.PodCondition{
					{Type: v1.PodInitialized, Status: v1.ConditionTrue},
					{Type: v1.PodReady, Status: v1.ConditionTrue},
					{Type: v1.ContainersReady, Status: v1.ConditionTrue},
					{Type: v1.PodScheduled, Status: v1.ConditionTrue},
				},
				ContainerStatuses: []v1.ContainerStatus{
					ready(waitingStateWithReason("containerA", "ContainerCreating")),
					withResources(ready(withID(runningStateWithStartedAt("containerB", time.Unix(1, 0).UTC()), "://foo"))),
				},
			},
			expectedPodReadyToStartContainersCondition: v1.PodCondition{
				Type:   v1.PodReadyToStartContainers,
				Status: v1.ConditionTrue,
			},
		},
		{
			name: "reason and message are cleared when phase changes",
			pod: &v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					Phase: v1.PodPending,
					ContainerStatuses: []v1.ContainerStatus{
						waitingState("containerA"),
						waitingState("containerB"),
					},
				},
			},
			currentStatus: &kubecontainer.PodStatus{
				SandboxStatuses: sandboxReadyStatus.SandboxStatuses,
				ContainerStatuses: []*kubecontainer.Status{
					{
						ID:        kubecontainer.ContainerID{ID: "c1"},
						Name:      "containerA",
						StartedAt: time.Unix(1, 0).UTC(),
						State:     kubecontainer.ContainerStateRunning,
					},
					{
						ID:        kubecontainer.ContainerID{ID: "c2"},
						Name:      "containerB",
						StartedAt: time.Unix(2, 0).UTC(),
						State:     kubecontainer.ContainerStateRunning,
					},
				},
			},
			previousStatus: v1.PodStatus{
				Phase:   v1.PodPending,
				Reason:  "Test",
				Message: "test",
				ContainerStatuses: []v1.ContainerStatus{
					runningState("containerA"),
					runningState("containerB"),
				},
			},
			expected: v1.PodStatus{
				Phase:    v1.PodRunning,
				HostIP:   "127.0.0.1",
				HostIPs:  []v1.HostIP{{IP: "127.0.0.1"}, {IP: "::1"}},
				QOSClass: v1.PodQOSBestEffort,
				Conditions: []v1.PodCondition{
					{Type: v1.PodInitialized, Status: v1.ConditionTrue},
					{Type: v1.PodReady, Status: v1.ConditionTrue},
					{Type: v1.ContainersReady, Status: v1.ConditionTrue},
					{Type: v1.PodScheduled, Status: v1.ConditionTrue},
				},
				ContainerStatuses: []v1.ContainerStatus{
					withResources(ready(withID(runningStateWithStartedAt("containerA", time.Unix(1, 0).UTC()), "://c1"))),
					withResources(ready(withID(runningStateWithStartedAt("containerB", time.Unix(2, 0).UTC()), "://c2"))),
				},
			},
			expectedPodReadyToStartContainersCondition: v1.PodCondition{
				Type:   v1.PodReadyToStartContainers,
				Status: v1.ConditionTrue,
			},
		},
		{
			name: "InPlacePodLevelResourcesVerticalScaling enabled, pending pod",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "containerA",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: resource.MustParse("100Mi"),
								},
								Limits: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("200m"),
									v1.ResourceMemory: resource.MustParse("200Mi"),
								},
							},
						},
					},
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("100m"),
							v1.ResourceMemory: resource.MustParse("100Mi"),
						},
						Limits: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("200m"),
							v1.ResourceMemory: resource.MustParse("200Mi"),
						},
					},
				},
				Status: v1.PodStatus{
					Phase: v1.PodPending,
				},
			},
			currentStatus: sandboxReadyStatus,
			expected: v1.PodStatus{
				Phase:    v1.PodPending,
				HostIP:   "127.0.0.1",
				HostIPs:  []v1.HostIP{{IP: "127.0.0.1"}, {IP: "::1"}},
				QOSClass: v1.PodQOSBurstable,
				Conditions: []v1.PodCondition{
					{Type: v1.PodInitialized, Status: v1.ConditionTrue},
					{Type: v1.PodReady, Status: v1.ConditionTrue},
					{Type: v1.ContainersReady, Status: v1.ConditionTrue},
					{Type: v1.PodScheduled, Status: v1.ConditionTrue},
				},
				ContainerStatuses: []v1.ContainerStatus{
					{
						Name:  "containerA",
						State: v1.ContainerState{Waiting: &v1.ContainerStateWaiting{Reason: ContainerCreating}},
						Ready: true,
					},
				},
				Resources: &v1.ResourceRequirements{
					Requests: v1.ResourceList{
						v1.ResourceCPU:    resource.MustParse("100m"),
						v1.ResourceMemory: resource.MustParse("100Mi"),
					},
					Limits: v1.ResourceList{
						v1.ResourceCPU:    resource.MustParse("200m"),
						v1.ResourceMemory: resource.MustParse("200Mi"),
					},
				},
				AllocatedResources: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("100m"),
					v1.ResourceMemory: resource.MustParse("100Mi"),
				},
				InitContainerStatuses:      []v1.ContainerStatus{},
				EphemeralContainerStatuses: []v1.ContainerStatus{},
			},
			expectedPodReadyToStartContainersCondition: v1.PodCondition{
				Type:   v1.PodReadyToStartContainers,
				Status: v1.ConditionTrue,
			},
			inPlacePodLevelResourcesVerticalScalingEnabled: true,
		},
		{
			name: "InPlacePodLevelResourcesVerticalScaling enabled, partial limits omitted from status",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "containerA",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:              resource.MustParse("100m"),
									v1.ResourceMemory:           resource.MustParse("100Mi"),
									v1.ResourceEphemeralStorage: resource.MustParse("500Mi"),
								},
								Limits: v1.ResourceList{
									v1.ResourceCPU:              resource.MustParse("200m"),
									v1.ResourceMemory:           resource.MustParse("200Mi"),
									v1.ResourceEphemeralStorage: resource.MustParse("1Gi"),
								},
							},
						},
						{
							Name: "containerB",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("50m"),
									v1.ResourceMemory: resource.MustParse("50Mi"),
								},
							},
						},
					},
				},
				Status: v1.PodStatus{
					Phase: v1.PodPending,
				},
			},
			currentStatus: sandboxReadyStatus,
			expected: v1.PodStatus{
				Phase:    v1.PodPending,
				HostIP:   "127.0.0.1",
				HostIPs:  []v1.HostIP{{IP: "127.0.0.1"}, {IP: "::1"}},
				QOSClass: v1.PodQOSBurstable,
				Conditions: []v1.PodCondition{
					{Type: v1.PodInitialized, Status: v1.ConditionTrue},
					{Type: v1.PodReady, Status: v1.ConditionTrue},
					{Type: v1.ContainersReady, Status: v1.ConditionTrue},
					{Type: v1.PodScheduled, Status: v1.ConditionTrue},
				},
				ContainerStatuses: []v1.ContainerStatus{
					{
						Name:  "containerA",
						State: v1.ContainerState{Waiting: &v1.ContainerStateWaiting{Reason: ContainerCreating}},
						Ready: true,
					},
					{
						Name:  "containerB",
						State: v1.ContainerState{Waiting: &v1.ContainerStateWaiting{Reason: ContainerCreating}},
						Ready: true,
					},
				},
				Resources: &v1.ResourceRequirements{
					Requests: v1.ResourceList{
						v1.ResourceCPU:              resource.MustParse("150m"),
						v1.ResourceMemory:           resource.MustParse("150Mi"),
						v1.ResourceEphemeralStorage: resource.MustParse("500Mi"),
					},
					// cpu and memory limits are declared by only some containers, so they are omitted in status
					Limits: v1.ResourceList{
						v1.ResourceEphemeralStorage: resource.MustParse("1Gi"),
					},
				},
				AllocatedResources: v1.ResourceList{
					v1.ResourceCPU:              resource.MustParse("150m"),
					v1.ResourceMemory:           resource.MustParse("150Mi"),
					v1.ResourceEphemeralStorage: resource.MustParse("500Mi"),
				},
				InitContainerStatuses:      []v1.ContainerStatus{},
				EphemeralContainerStatuses: []v1.ContainerStatus{},
			},
			expectedPodReadyToStartContainersCondition: v1.PodCondition{
				Type:   v1.PodReadyToStartContainers,
				Status: v1.ConditionTrue,
			},
			inPlacePodLevelResourcesVerticalScalingEnabled: true,
		},
		{
			name: "InPlacePodLevelResourcesVerticalScaling enabled, partial container limits not omitted with pod level limits",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("4"),
						},
					},
					Containers: []v1.Container{
						{
							Name: "containerA",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: resource.MustParse("100Mi"),
								},
								Limits: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("200m"),
									v1.ResourceMemory: resource.MustParse("200Mi"),
								},
							},
						},
						{
							Name: "containerB",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("50m"),
									v1.ResourceMemory: resource.MustParse("50Mi"),
								},
							},
						},
					},
				},
				Status: v1.PodStatus{
					Phase: v1.PodPending,
				},
			},
			currentStatus: sandboxReadyStatus,
			expected: v1.PodStatus{
				Phase:    v1.PodPending,
				HostIP:   "127.0.0.1",
				HostIPs:  []v1.HostIP{{IP: "127.0.0.1"}, {IP: "::1"}},
				QOSClass: v1.PodQOSBurstable,
				Conditions: []v1.PodCondition{
					{Type: v1.PodInitialized, Status: v1.ConditionTrue},
					{Type: v1.PodReady, Status: v1.ConditionTrue},
					{Type: v1.ContainersReady, Status: v1.ConditionTrue},
					{Type: v1.PodScheduled, Status: v1.ConditionTrue},
				},
				ContainerStatuses: []v1.ContainerStatus{
					{
						Name:  "containerA",
						State: v1.ContainerState{Waiting: &v1.ContainerStateWaiting{Reason: ContainerCreating}},
						Ready: true,
					},
					{
						Name:  "containerB",
						State: v1.ContainerState{Waiting: &v1.ContainerStateWaiting{Reason: ContainerCreating}},
						Ready: true,
					},
				},
				// The pod-level cpu limit covers the container that omits one; the memory
				// limit is not declared by every container and is not reported.
				Resources: &v1.ResourceRequirements{
					Requests: v1.ResourceList{
						v1.ResourceCPU:    resource.MustParse("150m"),
						v1.ResourceMemory: resource.MustParse("150Mi"),
					},
					Limits: v1.ResourceList{
						v1.ResourceCPU: resource.MustParse("4"),
					},
				},
				AllocatedResources: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("150m"),
					v1.ResourceMemory: resource.MustParse("150Mi"),
				},
				InitContainerStatuses:      []v1.ContainerStatus{},
				EphemeralContainerStatuses: []v1.ContainerStatus{},
			},
			expectedPodReadyToStartContainersCondition: v1.PodCondition{
				Type:   v1.PodReadyToStartContainers,
				Status: v1.ConditionTrue,
			},
			inPlacePodLevelResourcesVerticalScalingEnabled: true,
		},
		{
			name: "InPlacePodLevelResourcesVerticalScaling enabled, running pod",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "containerA",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: resource.MustParse("100Mi"),
								},
								Limits: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("200m"),
									v1.ResourceMemory: resource.MustParse("200Mi"),
								},
							},
						},
					},
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("100m"),
							v1.ResourceMemory: resource.MustParse("100Mi"),
						},
						Limits: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("200m"),
							v1.ResourceMemory: resource.MustParse("200Mi"),
						},
					},
				},
				Status: v1.PodStatus{
					Phase: v1.PodRunning,
				},
			},
			currentStatus: &kubecontainer.PodStatus{
				SandboxStatuses: sandboxReadyStatus.SandboxStatuses,
				ContainerStatuses: []*kubecontainer.Status{
					{
						Name:  "containerA",
						ID:    kubecontainer.ContainerID{Type: "test", ID: "c1"},
						State: kubecontainer.ContainerStateRunning,
					},
				},
			},
			expected: v1.PodStatus{
				Phase:    v1.PodRunning,
				HostIP:   "127.0.0.1",
				HostIPs:  []v1.HostIP{{IP: "127.0.0.1"}, {IP: "::1"}},
				QOSClass: v1.PodQOSBurstable,
				Conditions: []v1.PodCondition{
					{Type: v1.PodInitialized, Status: v1.ConditionTrue},
					{Type: v1.PodReady, Status: v1.ConditionTrue},
					{Type: v1.ContainersReady, Status: v1.ConditionTrue},
					{Type: v1.PodScheduled, Status: v1.ConditionTrue},
				},
				ContainerStatuses: []v1.ContainerStatus{
					{
						Name:        "containerA",
						State:       v1.ContainerState{Running: &v1.ContainerStateRunning{}},
						Ready:       true,
						ContainerID: "test://c1",
						Resources: &v1.ResourceRequirements{
							Requests: v1.ResourceList{
								v1.ResourceCPU:    resource.MustParse("100m"),
								v1.ResourceMemory: resource.MustParse("100Mi"),
							},
							Limits: v1.ResourceList{
								v1.ResourceCPU:    resource.MustParse("200m"),
								v1.ResourceMemory: resource.MustParse("200Mi"),
							},
						},
						AllocatedResources: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("100m"),
							v1.ResourceMemory: resource.MustParse("100Mi"),
						},
					},
				},
				Resources: &v1.ResourceRequirements{
					Requests: v1.ResourceList{
						v1.ResourceCPU:    resource.MustParse("100m"),
						v1.ResourceMemory: resource.MustParse("100Mi"),
					},
					Limits: v1.ResourceList{
						v1.ResourceCPU:    resource.MustParse("200m"),
						v1.ResourceMemory: resource.MustParse("200Mi"),
					},
				},
				AllocatedResources: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("100m"),
					v1.ResourceMemory: resource.MustParse("100Mi"),
				},
				InitContainerStatuses:      []v1.ContainerStatus{},
				EphemeralContainerStatuses: []v1.ContainerStatus{},
			},
			expectedPodReadyToStartContainersCondition: v1.PodCondition{
				Type:   v1.PodReadyToStartContainers,
				Status: v1.ConditionTrue,
			},
			inPlacePodLevelResourcesVerticalScalingEnabled: true,
		},
		{
			name: "InPlacePodLevelResourcesVerticalScaling enabled, succeeded pod",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "containerA",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: resource.MustParse("100Mi"),
								},
							},
						},
					},
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("100m"),
							v1.ResourceMemory: resource.MustParse("100Mi"),
						},
					},
				},
				Status: v1.PodStatus{
					Phase: v1.PodSucceeded,
				},
			},
			currentStatus: &kubecontainer.PodStatus{
				SandboxStatuses: sandboxReadyStatus.SandboxStatuses,
				ContainerStatuses: []*kubecontainer.Status{
					{
						Name:     "containerA",
						ID:       kubecontainer.ContainerID{Type: "test", ID: "c1"},
						State:    kubecontainer.ContainerStateExited,
						ExitCode: 0,
					},
				},
			},
			isPodTerminal: true,
			expected: v1.PodStatus{
				Phase:    v1.PodSucceeded,
				HostIP:   "127.0.0.1",
				HostIPs:  []v1.HostIP{{IP: "127.0.0.1"}, {IP: "::1"}},
				QOSClass: v1.PodQOSBurstable,
				Conditions: []v1.PodCondition{
					{Type: v1.PodInitialized, Status: v1.ConditionTrue, Reason: "PodCompleted"},
					{Type: v1.PodReady, Status: v1.ConditionFalse, Reason: "PodCompleted"},
					{Type: v1.ContainersReady, Status: v1.ConditionFalse, Reason: "PodCompleted"},
					{Type: v1.PodScheduled, Status: v1.ConditionTrue},
				},
				ContainerStatuses: []v1.ContainerStatus{
					{
						Name:        "containerA",
						State:       v1.ContainerState{Terminated: &v1.ContainerStateTerminated{ExitCode: 0, ContainerID: "test://c1"}},
						Ready:       true,
						ContainerID: "test://c1",
						Resources: &v1.ResourceRequirements{
							Requests: v1.ResourceList{
								v1.ResourceCPU:    resource.MustParse("100m"),
								v1.ResourceMemory: resource.MustParse("100Mi"),
							},
							Limits: v1.ResourceList{},
						},
						AllocatedResources: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("100m"),
							v1.ResourceMemory: resource.MustParse("100Mi"),
						},
					},
				},
				Resources: &v1.ResourceRequirements{
					Requests: v1.ResourceList{
						v1.ResourceCPU:    resource.MustParse("100m"),
						v1.ResourceMemory: resource.MustParse("100Mi"),
					},
					Limits: v1.ResourceList{},
				},
				AllocatedResources: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("100m"),
					v1.ResourceMemory: resource.MustParse("100Mi"),
				},
				InitContainerStatuses:      []v1.ContainerStatus{},
				EphemeralContainerStatuses: []v1.ContainerStatus{},
			},
			expectedPodReadyToStartContainersCondition: v1.PodCondition{
				Type:   v1.PodReadyToStartContainers,
				Status: v1.ConditionTrue,
			},
			inPlacePodLevelResourcesVerticalScalingEnabled: true,
		},
		{
			name: "InPlacePodLevelResourcesVerticalScaling enabled, pod with init containers",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					InitContainers: []v1.Container{
						{
							Name: "initA",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: resource.MustParse("100Mi"),
								},
							},
						},
					},
					Containers: []v1.Container{
						{
							Name: "containerA",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("200m"),
									v1.ResourceMemory: resource.MustParse("200Mi"),
								},
							},
						},
					},
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("200m"),
							v1.ResourceMemory: resource.MustParse("200Mi"),
						},
					},
				},
				Status: v1.PodStatus{
					Phase: v1.PodRunning,
				},
			},
			currentStatus: &kubecontainer.PodStatus{
				SandboxStatuses: sandboxReadyStatus.SandboxStatuses,
				ContainerStatuses: []*kubecontainer.Status{
					{
						Name:     "initA",
						ID:       kubecontainer.ContainerID{Type: "test", ID: "i1"},
						State:    kubecontainer.ContainerStateExited,
						ExitCode: 0,
					},
					{
						Name:  "containerA",
						ID:    kubecontainer.ContainerID{Type: "test", ID: "c1"},
						State: kubecontainer.ContainerStateRunning,
					},
				},
			},
			expected: v1.PodStatus{
				Phase:    v1.PodRunning,
				HostIP:   "127.0.0.1",
				HostIPs:  []v1.HostIP{{IP: "127.0.0.1"}, {IP: "::1"}},
				QOSClass: v1.PodQOSBurstable,
				Conditions: []v1.PodCondition{
					{Type: v1.PodInitialized, Status: v1.ConditionTrue},
					{Type: v1.PodReady, Status: v1.ConditionTrue},
					{Type: v1.ContainersReady, Status: v1.ConditionTrue},
					{Type: v1.PodScheduled, Status: v1.ConditionTrue},
				},
				InitContainerStatuses: []v1.ContainerStatus{
					{
						Name:        "initA",
						State:       v1.ContainerState{Terminated: &v1.ContainerStateTerminated{ExitCode: 0, ContainerID: "test://i1"}},
						Ready:       false,
						ContainerID: "test://i1",
						Resources: &v1.ResourceRequirements{
							Requests: v1.ResourceList{
								v1.ResourceCPU:    resource.MustParse("100m"),
								v1.ResourceMemory: resource.MustParse("100Mi"),
							},
						},
						AllocatedResources: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("100m"),
							v1.ResourceMemory: resource.MustParse("100Mi"),
						},
					},
				},
				ContainerStatuses: []v1.ContainerStatus{
					{
						Name:        "containerA",
						State:       v1.ContainerState{Running: &v1.ContainerStateRunning{}},
						Ready:       true,
						ContainerID: "test://c1",
						Resources: &v1.ResourceRequirements{
							Requests: v1.ResourceList{
								v1.ResourceCPU:    resource.MustParse("200m"),
								v1.ResourceMemory: resource.MustParse("200Mi"),
							},
						},
						AllocatedResources: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("200m"),
							v1.ResourceMemory: resource.MustParse("200Mi"),
						},
					},
				},
				Resources: &v1.ResourceRequirements{
					Requests: v1.ResourceList{
						v1.ResourceCPU:    resource.MustParse("200m"),
						v1.ResourceMemory: resource.MustParse("200Mi"),
					},
					Limits: v1.ResourceList{},
				},
				AllocatedResources: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("200m"),
					v1.ResourceMemory: resource.MustParse("200Mi"),
				},
				EphemeralContainerStatuses: []v1.ContainerStatus{},
			},
			expectedPodReadyToStartContainersCondition: v1.PodCondition{
				Type:   v1.PodReadyToStartContainers,
				Status: v1.ConditionTrue,
			},
			inPlacePodLevelResourcesVerticalScalingEnabled: true,
		},
		{
			name: "InPlacePodLevelResourcesVerticalScaling enabled, no resources set",
			pod: &v1.Pod{
				Spec: desiredState,
				Status: v1.PodStatus{
					Phase: v1.PodRunning,
				},
			},
			currentStatus: &kubecontainer.PodStatus{
				SandboxStatuses: sandboxReadyStatus.SandboxStatuses,
				ContainerStatuses: []*kubecontainer.Status{
					{
						Name:  "containerA",
						ID:    kubecontainer.ContainerID{Type: "test", ID: "c1"},
						State: kubecontainer.ContainerStateRunning,
					},
					{
						Name:  "containerB",
						ID:    kubecontainer.ContainerID{Type: "test", ID: "c2"},
						State: kubecontainer.ContainerStateRunning,
					},
				},
			},
			expected: v1.PodStatus{
				Phase:    v1.PodRunning,
				HostIP:   "127.0.0.1",
				HostIPs:  []v1.HostIP{{IP: "127.0.0.1"}, {IP: "::1"}},
				QOSClass: v1.PodQOSBestEffort,
				Conditions: []v1.PodCondition{
					{Type: v1.PodInitialized, Status: v1.ConditionTrue},
					{Type: v1.PodReady, Status: v1.ConditionTrue},
					{Type: v1.ContainersReady, Status: v1.ConditionTrue},
					{Type: v1.PodScheduled, Status: v1.ConditionTrue},
				},
				ContainerStatuses: []v1.ContainerStatus{
					{
						Name:        "containerA",
						State:       v1.ContainerState{Running: &v1.ContainerStateRunning{}},
						Ready:       true,
						ContainerID: "test://c1",
						Resources:   &v1.ResourceRequirements{Requests: v1.ResourceList{}, Limits: v1.ResourceList{}},
					},
					{
						Name:        "containerB",
						State:       v1.ContainerState{Running: &v1.ContainerStateRunning{}},
						Ready:       true,
						ContainerID: "test://c2",
						Resources:   &v1.ResourceRequirements{Requests: v1.ResourceList{}, Limits: v1.ResourceList{}},
					},
				},
				Resources:                  &v1.ResourceRequirements{Requests: v1.ResourceList{}, Limits: v1.ResourceList{}},
				InitContainerStatuses:      []v1.ContainerStatus{},
				EphemeralContainerStatuses: []v1.ContainerStatus{},
			},
			expectedPodReadyToStartContainersCondition: v1.PodCondition{
				Type:   v1.PodReadyToStartContainers,
				Status: v1.ConditionTrue,
			},
			inPlacePodLevelResourcesVerticalScalingEnabled: true,
		},
		{
			name: "InPlacePodLevelResourcesVerticalScaling enabled, only CPU set",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "containerA",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU: resource.MustParse("100m"),
								},
							},
						},
					},
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("100m"),
						},
					},
				},
				Status: v1.PodStatus{
					Phase: v1.PodRunning,
				},
			},
			currentStatus: &kubecontainer.PodStatus{
				SandboxStatuses: sandboxReadyStatus.SandboxStatuses,
				ContainerStatuses: []*kubecontainer.Status{
					{
						Name:  "containerA",
						ID:    kubecontainer.ContainerID{Type: "test", ID: "c1"},
						State: kubecontainer.ContainerStateRunning,
					},
				},
			},
			expected: v1.PodStatus{
				Phase:    v1.PodRunning,
				HostIP:   "127.0.0.1",
				HostIPs:  []v1.HostIP{{IP: "127.0.0.1"}, {IP: "::1"}},
				QOSClass: v1.PodQOSBurstable,
				Conditions: []v1.PodCondition{
					{Type: v1.PodInitialized, Status: v1.ConditionTrue},
					{Type: v1.PodReady, Status: v1.ConditionTrue},
					{Type: v1.ContainersReady, Status: v1.ConditionTrue},
					{Type: v1.PodScheduled, Status: v1.ConditionTrue},
				},
				ContainerStatuses: []v1.ContainerStatus{
					{
						Name:        "containerA",
						State:       v1.ContainerState{Running: &v1.ContainerStateRunning{}},
						Ready:       true,
						ContainerID: "test://c1",
						Resources: &v1.ResourceRequirements{
							Requests: v1.ResourceList{
								v1.ResourceCPU: resource.MustParse("100m"),
							},
							Limits: v1.ResourceList{},
						},
						AllocatedResources: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("100m"),
						},
					},
				},
				Resources: &v1.ResourceRequirements{
					Requests: v1.ResourceList{
						v1.ResourceCPU: resource.MustParse("100m"),
					},
					Limits: v1.ResourceList{},
				},
				AllocatedResources: v1.ResourceList{
					v1.ResourceCPU: resource.MustParse("100m"),
				},
				InitContainerStatuses:      []v1.ContainerStatus{},
				EphemeralContainerStatuses: []v1.ContainerStatus{},
			},
			expectedPodReadyToStartContainersCondition: v1.PodCondition{
				Type:   v1.PodReadyToStartContainers,
				Status: v1.ConditionTrue,
			},
			inPlacePodLevelResourcesVerticalScalingEnabled: true,
		},
		{
			name: "InPlacePodLevelResourcesVerticalScaling enabled, only Memory set",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "containerA",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceMemory: resource.MustParse("100Mi"),
								},
							},
						},
					},
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("100Mi"),
						},
					},
				},
				Status: v1.PodStatus{
					Phase: v1.PodRunning,
				},
			},
			currentStatus: &kubecontainer.PodStatus{
				SandboxStatuses: sandboxReadyStatus.SandboxStatuses,
				ContainerStatuses: []*kubecontainer.Status{
					{
						Name:  "containerA",
						ID:    kubecontainer.ContainerID{Type: "test", ID: "c1"},
						State: kubecontainer.ContainerStateRunning,
					},
				},
			},
			expected: v1.PodStatus{
				Phase:    v1.PodRunning,
				HostIP:   "127.0.0.1",
				HostIPs:  []v1.HostIP{{IP: "127.0.0.1"}, {IP: "::1"}},
				QOSClass: v1.PodQOSBurstable,
				Conditions: []v1.PodCondition{
					{Type: v1.PodInitialized, Status: v1.ConditionTrue},
					{Type: v1.PodReady, Status: v1.ConditionTrue},
					{Type: v1.ContainersReady, Status: v1.ConditionTrue},
					{Type: v1.PodScheduled, Status: v1.ConditionTrue},
				},
				ContainerStatuses: []v1.ContainerStatus{
					{
						Name:        "containerA",
						State:       v1.ContainerState{Running: &v1.ContainerStateRunning{}},
						Ready:       true,
						ContainerID: "test://c1",
						Resources: &v1.ResourceRequirements{
							Requests: v1.ResourceList{
								v1.ResourceMemory: resource.MustParse("100Mi"),
							},
							Limits: v1.ResourceList{},
						},
						AllocatedResources: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("100Mi"),
						},
					},
				},
				Resources: &v1.ResourceRequirements{
					Requests: v1.ResourceList{
						v1.ResourceMemory: resource.MustParse("100Mi"),
					},
					Limits: v1.ResourceList{},
				},
				AllocatedResources: v1.ResourceList{
					v1.ResourceMemory: resource.MustParse("100Mi"),
				},
				InitContainerStatuses:      []v1.ContainerStatus{},
				EphemeralContainerStatuses: []v1.ContainerStatus{},
			},
			expectedPodReadyToStartContainersCondition: v1.PodCondition{
				Type:   v1.PodReadyToStartContainers,
				Status: v1.ConditionTrue,
			},
			inPlacePodLevelResourcesVerticalScalingEnabled: true,
		},
		{
			name: "InPlacePodLevelResourcesVerticalScaling enabled, 0 values for CPU and Memory",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "containerA",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("0"),
									v1.ResourceMemory: resource.MustParse("0"),
								},
							},
						},
					},
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("0"),
							v1.ResourceMemory: resource.MustParse("0"),
						},
					},
				},
				Status: v1.PodStatus{
					Phase: v1.PodRunning,
				},
			},
			currentStatus: &kubecontainer.PodStatus{
				SandboxStatuses: sandboxReadyStatus.SandboxStatuses,
				ContainerStatuses: []*kubecontainer.Status{
					{
						Name:  "containerA",
						ID:    kubecontainer.ContainerID{Type: "test", ID: "c1"},
						State: kubecontainer.ContainerStateRunning,
					},
				},
			},
			expected: v1.PodStatus{
				Phase:    v1.PodRunning,
				HostIP:   "127.0.0.1",
				HostIPs:  []v1.HostIP{{IP: "127.0.0.1"}, {IP: "::1"}},
				QOSClass: v1.PodQOSBestEffort,
				Conditions: []v1.PodCondition{
					{Type: v1.PodInitialized, Status: v1.ConditionTrue},
					{Type: v1.PodReady, Status: v1.ConditionTrue},
					{Type: v1.ContainersReady, Status: v1.ConditionTrue},
					{Type: v1.PodScheduled, Status: v1.ConditionTrue},
				},
				ContainerStatuses: []v1.ContainerStatus{
					{
						Name:        "containerA",
						State:       v1.ContainerState{Running: &v1.ContainerStateRunning{}},
						Ready:       true,
						ContainerID: "test://c1",
						Resources: &v1.ResourceRequirements{
							Requests: v1.ResourceList{
								v1.ResourceCPU:    resource.MustParse("0"),
								v1.ResourceMemory: resource.MustParse("0"),
							},
							Limits: v1.ResourceList{},
						},
						AllocatedResources: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("0"),
							v1.ResourceMemory: resource.MustParse("0"),
						},
					},
				},
				Resources: &v1.ResourceRequirements{
					Requests: v1.ResourceList{
						v1.ResourceCPU:    resource.MustParse("0"),
						v1.ResourceMemory: resource.MustParse("0"),
					},
					Limits: v1.ResourceList{},
				},
				AllocatedResources: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("0"),
					v1.ResourceMemory: resource.MustParse("0"),
				},
				InitContainerStatuses:      []v1.ContainerStatus{},
				EphemeralContainerStatuses: []v1.ContainerStatus{},
			},
			expectedPodReadyToStartContainersCondition: v1.PodCondition{
				Type:   v1.PodReadyToStartContainers,
				Status: v1.ConditionTrue,
			},
			inPlacePodLevelResourcesVerticalScalingEnabled: true,
		},
		{
			name: "pod status AllocatedResources includes DRA claim allocations",
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID:       "uid-dra-alloc",
					Name:      "pod-dra-alloc",
					Namespace: "foo",
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: resource.MustParse("100Mi"),
								},
							},
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("50m"), v1.ResourceMemory: resource.MustParse("50Mi")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("50m"), v1.ResourceMemory: resource.MustParse("50Mi")},
						},
					},
				},
			},
			currentStatus: sandboxReadyStatus,
			expected: v1.PodStatus{
				Phase:   v1.PodPending,
				HostIP:  "127.0.0.1",
				HostIPs: []v1.HostIP{{IP: "127.0.0.1"}, {IP: "::1"}},
				Conditions: []v1.PodCondition{
					{Type: v1.PodInitialized, Status: v1.ConditionTrue},
					{Type: v1.PodReady, Status: v1.ConditionTrue},
					{Type: v1.ContainersReady, Status: v1.ConditionTrue},
					{Type: v1.PodScheduled, Status: v1.ConditionTrue},
				},
				QOSClass: v1.PodQOSBurstable,
				ContainerStatuses: []v1.ContainerStatus{
					{
						Name: "c1",
						State: v1.ContainerState{
							Waiting: &v1.ContainerStateWaiting{Reason: "ContainerCreating"},
						},
						Ready: true,
					},
				},
				// Resources field should reflect total allocated pod level requests (standard + DRA).
				// Limits stay empty: DRA is not added to limits the containers do not declare.
				Resources: &v1.ResourceRequirements{
					Requests: v1.ResourceList{
						v1.ResourceCPU:    resource.MustParse("150m"),
						v1.ResourceMemory: resource.MustParse("150Mi"),
					},
					Limits: v1.ResourceList{},
				},
				// AllocatedResources should sum standard requests (100m, 100Mi) + DRA allocations (50m, 50Mi)
				AllocatedResources: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("150m"),
					v1.ResourceMemory: resource.MustParse("150Mi"),
				},
				InitContainerStatuses:      []v1.ContainerStatus{},
				EphemeralContainerStatuses: []v1.ContainerStatus{},
			},
			expectedPodReadyToStartContainersCondition: v1.PodCondition{
				Type:   v1.PodReadyToStartContainers,
				Status: v1.ConditionTrue,
			},
			inPlacePodLevelResourcesVerticalScalingEnabled: true,
			enableDRANodeAllocatableResources:              true,
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			logger, tCtx := ktesting.NewTestContext(t)
			if !test.inPlacePodLevelResourcesVerticalScalingEnabled {
				featuregatetesting.SetFeatureGateEmulationVersionDuringTest(t, utilfeature.DefaultFeatureGate, version.MustParse("1.37"))
			}
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodLevelResourcesVerticalScaling, test.inPlacePodLevelResourcesVerticalScalingEnabled)
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DRANodeAllocatableResources, test.enableDRANodeAllocatableResources)

			testKubelet := newTestKubelet(t, false /* controllerAttachDetachEnabled */)
			defer testKubelet.Cleanup()
			kl := testKubelet.kubelet
			kl.statusManager.SetPodStatus(logger, test.pod, test.previousStatus)
			for _, name := range test.unreadyContainer {
				kl.readinessManager.Set(t.Context(), kubecontainer.BuildContainerID("", findContainerStatusByName(test.expected, name).ContainerID), results.Failure, test.pod)
			}
			expected := test.expected.DeepCopy()
			podState := SyncPod
			if test.isPodTerminal {
				podState = TerminatedPod
			}
			actual := kl.generateAPIPodStatus(tCtx, test.pod, test.currentStatus, podState)
			expected.Conditions = append([]v1.PodCondition{test.expectedPodReadyToStartContainersCondition}, expected.Conditions...)
			if test.expectedPodDisruptionCondition != nil {
				expected.Conditions = append([]v1.PodCondition{*test.expectedPodDisruptionCondition}, expected.Conditions...)
			}
			if !apiequality.Semantic.DeepEqual(*expected, actual) {
				t.Fatalf("Unexpected status: %s", cmp.Diff(*expected, actual))
			}
		})
	}
}

// Test_generateAPIPodStatusOnKubeletRestart verifies that a new container does not inherit
// the readiness the API server still reports for the container it replaced. Readiness is
// preserved across a kubelet restart only when the container the kubelet last observed from
// the API server is the one the runtime reports.
//
// An e2e test could restart the kubelet, but it could not reliably create the stale API
// server status this depends on. That status appears only when the container is replaced
// while the kubelet cannot update the API server. An e2e test would have to race the
// runtime or write the pod status behind the kubelet's back. This test instead builds the
// same situation from an empty status manager cache and a CRI status whose container
// differs from the one the pod status still reports.
//
// See https://github.com/kubernetes/kubernetes/issues/141473
func Test_generateAPIPodStatusOnKubeletRestart(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ChangeContainerStatusOnKubeletRestart, false)

	const containerName = "containerA"
	oldContainerID := kubecontainer.ContainerID{Type: "test", ID: "old_container_id"}
	newContainerID := kubecontainer.ContainerID{Type: "test", ID: "new_container_id"}

	tests := []struct {
		name string
		// apiContainerID is the container ID in the pod status the kubelet last
		// observed from the API server, which may be outdated.
		apiContainerID               kubecontainer.ContainerID
		firstSyncAfterKubeletRestart bool
		expectedReady                bool
	}{
		{
			name:                         "the same container survived the kubelet restart, first sync",
			apiContainerID:               newContainerID,
			firstSyncAfterKubeletRestart: true,
			expectedReady:                true,
		},
		{
			name:           "the same container survived the kubelet restart",
			apiContainerID: newContainerID,
			expectedReady:  true,
		},
		{
			name:                         "a new container was created while the API server was unreachable, first sync",
			apiContainerID:               oldContainerID,
			firstSyncAfterKubeletRestart: true,
			expectedReady:                false,
		},
		{
			name:           "a new container was created while the API server was unreachable",
			apiContainerID: oldContainerID,
			expectedReady:  false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, tCtx := ktesting.NewTestContext(t)

			testKubelet := newTestKubelet(t, false /* controllerAttachDetachEnabled */)
			defer testKubelet.Cleanup()
			kl := testKubelet.kubelet

			// newTestKubelet installs a fake probe manager.
			// Use the real one so that the readiness preservation logic runs.
			kl.probeManager = prober.NewManager(
				kl.statusManager,
				kl.livenessManager,
				kl.readinessManager,
				kl.startupManager,
				kl.runner,
				&record.FakeRecorder{},
			)

			// The pod as the kubelet last observed it from the API server. The status
			// manager cache is empty after a kubelet restart, so generateAPIPodStatus
			// falls back to this as the previous status.
			pod := &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID:       "12345678",
					Name:      "probe-state-preservation",
					Namespace: "foo",
				},
				Spec: v1.PodSpec{
					NodeName:      "machine",
					RestartPolicy: v1.RestartPolicyAlways,
					Containers: []v1.Container{{
						Name: containerName,
						ReadinessProbe: &v1.Probe{
							ProbeHandler:        v1.ProbeHandler{Exec: &v1.ExecAction{}},
							InitialDelaySeconds: 3600,
							PeriodSeconds:       1,
						},
					}},
				},
				Status: v1.PodStatus{
					Phase: v1.PodRunning,
					Conditions: []v1.PodCondition{{
						Type:   v1.PodReady,
						Status: v1.ConditionTrue,
					}},
					ContainerStatuses: []v1.ContainerStatus{{
						Name:        containerName,
						ContainerID: tc.apiContainerID.String(),
						State:       v1.ContainerState{Running: &v1.ContainerStateRunning{}},
						Ready:       true,
					}},
				},
			}

			// On the first sync after a kubelet restart there is no readiness worker yet,
			// because SyncPod calls generateAPIPodStatus before probeManager.SyncPod in the legacy manager.
			if !tc.firstSyncAfterKubeletRestart {
				kl.probeManager.SyncPod(tCtx, pod, nil)
				t.Cleanup(func() { kl.probeManager.RemovePod(pod) })
			}

			// The runtime reports a container that started long before the kubelet, so
			// its start time alone makes it look like a container that survived the
			// restart.
			criStatus := &kubecontainer.PodStatus{
				ID:        pod.UID,
				Name:      pod.Name,
				Namespace: pod.Namespace,
				SandboxStatuses: []*runtimeapi.PodSandboxStatus{{
					Metadata: &runtimeapi.PodSandboxMetadata{Attempt: uint32(0)},
					State:    runtimeapi.PodSandboxState_SANDBOX_READY,
				}},
				ContainerStatuses: []*kubecontainer.Status{{
					Name:      containerName,
					ID:        newContainerID,
					State:     kubecontainer.ContainerStateRunning,
					StartedAt: time.Now().Add(-time.Hour),
				}},
			}

			actual := kl.generateAPIPodStatus(tCtx, pod, criStatus, SyncPod)

			require.Len(t, actual.ContainerStatuses, 1)
			cStatus := actual.ContainerStatuses[0]
			require.Equal(t, newContainerID.String(), cStatus.ContainerID, "the generated status should report the container the runtime runs")
			assert.Equal(t, tc.expectedReady, cStatus.Ready, "unexpected readiness for container %q", containerName)
		})
	}
}

func Test_generateAPIPodStatusForInPlaceVPAEnabled(t *testing.T) {
	if goruntime.GOOS != "linux" {
		t.Skip("InPlacePodVerticalScaling cgroup resource reporting is only supported on Linux")
	}
	testContainerName := "ctr0"
	testContainerID := kubecontainer.ContainerID{Type: "test", ID: testContainerName}

	CPU1AndMem1G := v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("1Gi")}
	CPU1AndMem1GAndStorage2G := CPU1AndMem1G.DeepCopy()
	CPU1AndMem1GAndStorage2G[v1.ResourceEphemeralStorage] = resource.MustParse("2Gi")
	CPU1AndMem1GAndStorage2GAndCustomResource := CPU1AndMem1GAndStorage2G.DeepCopy()
	CPU1AndMem1GAndStorage2GAndCustomResource["unknown-resource"] = resource.MustParse("1")

	testKubecontainerPodStatus := kubecontainer.PodStatus{
		ContainerStatuses: []*kubecontainer.Status{
			{
				ID:   testContainerID,
				Name: testContainerName,
				Resources: &kubecontainer.ContainerResources{
					CPURequest:    CPU1AndMem1G.Cpu(),
					MemoryRequest: CPU1AndMem1G.Memory(),
					CPULimit:      CPU1AndMem1G.Cpu(),
					MemoryLimit:   CPU1AndMem1G.Memory(),
				},
			},
		},
	}

	tests := []struct {
		name      string
		pod       *v1.Pod
		oldStatus *v1.PodStatus
	}{
		{
			name: "custom resource in ResourcesAllocated, resize should be null",
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID:       "1234560",
					Name:      "foo0",
					Namespace: "bar0",
				},
				Spec: v1.PodSpec{
					NodeName: "machine",
					Containers: []v1.Container{
						{
							Name:      testContainerName,
							Image:     "img",
							Resources: v1.ResourceRequirements{Limits: CPU1AndMem1GAndStorage2GAndCustomResource, Requests: CPU1AndMem1GAndStorage2GAndCustomResource},
						},
					},
					RestartPolicy: v1.RestartPolicyAlways,
				},
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						{
							Name:               testContainerName,
							Resources:          &v1.ResourceRequirements{Limits: CPU1AndMem1GAndStorage2G, Requests: CPU1AndMem1GAndStorage2G},
							AllocatedResources: CPU1AndMem1GAndStorage2GAndCustomResource,
						},
					},
				},
			},
		},
		{
			name: "cpu/memory resource in ResourcesAllocated, resize should be null",
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID:       "1234560",
					Name:      "foo0",
					Namespace: "bar0",
				},
				Spec: v1.PodSpec{
					NodeName: "machine",
					Containers: []v1.Container{
						{
							Name:      testContainerName,
							Image:     "img",
							Resources: v1.ResourceRequirements{Limits: CPU1AndMem1GAndStorage2G, Requests: CPU1AndMem1GAndStorage2G},
						},
					},
					RestartPolicy: v1.RestartPolicyAlways,
				},
				Status: v1.PodStatus{
					ContainerStatuses: []v1.ContainerStatus{
						{
							Name:               testContainerName,
							Resources:          &v1.ResourceRequirements{Limits: CPU1AndMem1GAndStorage2G, Requests: CPU1AndMem1GAndStorage2G},
							AllocatedResources: CPU1AndMem1GAndStorage2G,
						},
					},
				},
			},
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			logger, tCtx := ktesting.NewTestContext(t)
			testKubelet := newTestKubelet(t, false /* controllerAttachDetachEnabled */)
			defer testKubelet.Cleanup()
			kl := testKubelet.kubelet

			oldStatus := test.pod.Status
			kl.statusManager.SetPodStatus(logger, test.pod, oldStatus)
			actual := kl.generateAPIPodStatus(tCtx, test.pod, &testKubecontainerPodStatus /* criStatus */, SyncPod)
			for _, c := range actual.Conditions {
				if c.Type == v1.PodResizePending || c.Type == v1.PodResizeInProgress {
					t.Fatalf("unexpected resize status: %v", c)
				}
			}
		})
	}
}

func findContainerStatusByName(status v1.PodStatus, name string) *v1.ContainerStatus {
	for i, c := range status.InitContainerStatuses {
		if c.Name == name {
			return &status.InitContainerStatuses[i]
		}
	}
	for i, c := range status.ContainerStatuses {
		if c.Name == name {
			return &status.ContainerStatuses[i]
		}
	}
	for i, c := range status.EphemeralContainerStatuses {
		if c.Name == name {
			return &status.EphemeralContainerStatuses[i]
		}
	}
	return nil
}

func TestGetExec(t *testing.T) {
	const (
		podName                = "podFoo"
		podNamespace           = "nsFoo"
		podUID       types.UID = "12345678"
		containerID            = "containerFoo"
		tty                    = true
	)
	var (
		podFullName = kubecontainer.GetPodFullName(podWithUIDNameNs(podUID, podName, podNamespace))
	)

	testcases := []struct {
		description string
		podFullName string
		container   string
		command     []string
		expectError bool
	}{{
		description: "success case",
		podFullName: podFullName,
		container:   containerID,
		command:     []string{"ls"},
		expectError: false,
	}, {
		description: "no such pod",
		podFullName: "bar" + podFullName,
		container:   containerID,
		command:     []string{"ls"},
		expectError: true,
	}, {
		description: "no such container",
		podFullName: podFullName,
		container:   "containerBar",
		command:     []string{"ls"},
		expectError: true,
	}, {
		description: "null exec command",
		podFullName: podFullName,
		container:   containerID,
		expectError: false,
	}, {
		description: "multi exec commands",
		podFullName: podFullName,
		container:   containerID,
		command:     []string{"bash", "-c", "ls"},
		expectError: false,
	}}

	for _, tc := range testcases {
		t.Run(tc.description, func(t *testing.T) {
			tCtx := ktesting.Init(t)
			testKubelet := newTestKubelet(t, false /* controllerAttachDetachEnabled */)
			defer testKubelet.Cleanup()
			kubelet := testKubelet.kubelet
			testKubelet.fakeRuntime.PodList = []*containertest.FakePod{
				{Pod: &kubecontainer.Pod{
					ID:        podUID,
					Name:      podName,
					Namespace: podNamespace,
					Containers: []*kubecontainer.Container{
						{Name: containerID,
							ID: kubecontainer.ContainerID{Type: "test", ID: containerID},
						},
					},
				}},
			}

			description := "streaming - " + tc.description
			fakeRuntime := &containertest.FakeStreamingRuntime{FakeRuntime: testKubelet.fakeRuntime}
			kubelet.containerRuntime = fakeRuntime
			kubelet.streamingRuntime = fakeRuntime

			redirect, err := kubelet.GetExec(tCtx, tc.podFullName, podUID, tc.container, tc.command, remotecommand.Options{})
			if tc.expectError {
				assert.Error(t, err, description)
			} else {
				assert.NoError(t, err, description)
				assert.Equal(t, containertest.FakeHost, redirect.Host, description+": redirect")
			}
		})
	}
}

func TestGetAttachDynamicContainers(t *testing.T) {
	const (
		podName      = "podFoo"
		podNamespace = "nsFoo"
		podUID       = types.UID("12345678")
	)
	testcases := []struct {
		description string
		disableGate bool
		container   string
		actuated    *v1.Container
		expectError bool
	}{{
		description: "spec container",
		container:   "spec",
	}, {
		description: "removed container with recorded spec",
		container:   "removed",
		actuated:    &v1.Container{Name: "removed", Image: "image", TTY: true},
	}, {
		description: "removed container without recorded spec",
		container:   "removed",
		actuated:    &v1.Container{Name: "removed"},
		expectError: true,
	}, {
		description: "removed container without record",
		container:   "removed",
		expectError: true,
	}, {
		description: "removed container with gate disabled",
		disableGate: true,
		container:   "removed",
		actuated:    &v1.Container{Name: "removed", Image: "image", TTY: true},
		expectError: true,
	}}

	for _, tc := range testcases {
		t.Run(tc.description, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DynamicContainers, !tc.disableGate)
			tCtx := ktesting.Init(t)
			testKubelet := newTestKubelet(t, false /* controllerAttachDetachEnabled */)
			defer testKubelet.Cleanup()
			kubelet := testKubelet.kubelet

			pod := podWithUIDNameNs(podUID, podName, podNamespace)
			pod.Spec.Containers = []v1.Container{{Name: "spec", Image: "image", TTY: true}}
			kubelet.podManager.SetPods([]*v1.Pod{pod})
			require.NoError(t, kubelet.allocationManager.SetAllocatedPod(tCtx.Logger(), pod))
			if tc.actuated != nil {
				require.NoError(t, kubelet.actuatedState.SetContainer(tCtx.Logger(), podUID, podutil.Containers, *tc.actuated))
			}
			testKubelet.fakeRuntime.PodList = []*containertest.FakePod{{Pod: &kubecontainer.Pod{
				ID:        podUID,
				Name:      podName,
				Namespace: podNamespace,
				Containers: []*kubecontainer.Container{
					{Name: "spec", ID: kubecontainer.ContainerID{Type: "test", ID: "spec"}},
					{Name: "removed", ID: kubecontainer.ContainerID{Type: "test", ID: "removed"}},
				},
			}}}
			fakeRuntime := &containertest.FakeStreamingRuntime{FakeRuntime: testKubelet.fakeRuntime}
			kubelet.containerRuntime = fakeRuntime
			kubelet.streamingRuntime = fakeRuntime

			_, err := kubelet.GetAttach(tCtx, kubecontainer.GetPodFullName(pod), podUID, tc.container, remotecommand.Options{})
			if tc.expectError {
				assert.Error(t, err)
				return
			}
			require.NoError(t, err)
			containerSpec := kubelet.getAttachContainerSpec(pod, tc.container)
			require.NotNil(t, containerSpec)
			assert.True(t, containerSpec.TTY, "TTY should come from the spec the container was started with")
		})
	}
}

func TestGetPortForward(t *testing.T) {
	const (
		podName                = "podFoo"
		podNamespace           = "nsFoo"
		podUID       types.UID = "12345678"
		port         int32     = 5000
	)

	testcases := []struct {
		description string
		podName     string
		expectError bool
	}{{
		description: "success case",
		podName:     podName,
	}, {
		description: "no such pod",
		podName:     "bar",
		expectError: true,
	}}

	for _, tc := range testcases {
		tCtx := ktesting.Init(t)
		testKubelet := newTestKubelet(t, false /* controllerAttachDetachEnabled */)
		defer testKubelet.Cleanup()
		kubelet := testKubelet.kubelet
		testKubelet.fakeRuntime.PodList = []*containertest.FakePod{
			{Pod: &kubecontainer.Pod{
				ID:        podUID,
				Name:      podName,
				Namespace: podNamespace,
				Containers: []*kubecontainer.Container{
					{Name: "foo",
						ID: kubecontainer.ContainerID{Type: "test", ID: "foo"},
					},
				},
			}},
		}

		description := "streaming - " + tc.description
		fakeRuntime := &containertest.FakeStreamingRuntime{FakeRuntime: testKubelet.fakeRuntime}
		kubelet.containerRuntime = fakeRuntime
		kubelet.streamingRuntime = fakeRuntime

		redirect, err := kubelet.GetPortForward(tCtx, tc.podName, podNamespace, podUID, portforward.V4Options{})
		if tc.expectError {
			assert.Error(t, err, description)
		} else {
			assert.NoError(t, err, description)
			assert.Equal(t, containertest.FakeHost, redirect.Host, description+": redirect")
		}
	}
}

func TestTruncatePodHostname(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	for c, test := range map[string]struct {
		input  string
		output string
	}{
		"valid hostname": {
			input:  "test.pod.hostname",
			output: "test.pod.hostname",
		},
		"too long hostname": {
			input:  "1234567.1234567.1234567.1234567.1234567.1234567.1234567.1234567.1234567.", // 8*9=72 chars
			output: "1234567.1234567.1234567.1234567.1234567.1234567.1234567.1234567",          //8*8-1=63 chars
		},
		"hostname end with .": {
			input:  "1234567.1234567.1234567.1234567.1234567.1234567.1234567.123456.1234567.", // 8*9-1=71 chars
			output: "1234567.1234567.1234567.1234567.1234567.1234567.1234567.123456",          //8*8-2=62 chars
		},
		"hostname end with -": {
			input:  "1234567.1234567.1234567.1234567.1234567.1234567.1234567.123456-1234567.", // 8*9-1=71 chars
			output: "1234567.1234567.1234567.1234567.1234567.1234567.1234567.123456",          //8*8-2=62 chars
		},
	} {
		t.Logf("TestCase: %q", c)
		output, err := truncatePodHostnameIfNeeded(logger, "test-pod", test.input)
		assert.NoError(t, err)
		assert.Equal(t, test.output, output)
	}
}

func TestGenerateAPIPodStatusHostNetworkPodIPs(t *testing.T) {
	tCtx := ktesting.Init(t)
	testcases := []struct {
		name          string
		nodeAddresses []v1.NodeAddress
		criPodIPs     []string
		podIPs        []v1.PodIP
	}{
		{
			name: "Simple",
			nodeAddresses: []v1.NodeAddress{
				{Type: v1.NodeInternalIP, Address: "10.0.0.1"},
			},
			podIPs: []v1.PodIP{
				{IP: "10.0.0.1"},
			},
		},
		{
			name: "InternalIP is preferred over ExternalIP",
			nodeAddresses: []v1.NodeAddress{
				{Type: v1.NodeExternalIP, Address: "192.168.0.1"},
				{Type: v1.NodeInternalIP, Address: "10.0.0.1"},
			},
			podIPs: []v1.PodIP{
				{IP: "10.0.0.1"},
			},
		},
		{
			name: "Single-stack addresses in dual-stack cluster",
			nodeAddresses: []v1.NodeAddress{
				{Type: v1.NodeInternalIP, Address: "10.0.0.1"},
			},
			podIPs: []v1.PodIP{
				{IP: "10.0.0.1"},
			},
		},
		{
			name: "Multiple single-stack addresses in dual-stack cluster",
			nodeAddresses: []v1.NodeAddress{
				{Type: v1.NodeInternalIP, Address: "10.0.0.1"},
				{Type: v1.NodeInternalIP, Address: "10.0.0.2"},
				{Type: v1.NodeExternalIP, Address: "192.168.0.1"},
			},
			podIPs: []v1.PodIP{
				{IP: "10.0.0.1"},
			},
		},
		{
			name: "Dual-stack addresses in dual-stack cluster",
			nodeAddresses: []v1.NodeAddress{
				{Type: v1.NodeInternalIP, Address: "10.0.0.1"},
				{Type: v1.NodeInternalIP, Address: "fd01::1234"},
			},
			podIPs: []v1.PodIP{
				{IP: "10.0.0.1"},
				{IP: "fd01::1234"},
			},
		},
		{
			name: "CRI PodIPs override NodeAddresses",
			nodeAddresses: []v1.NodeAddress{
				{Type: v1.NodeInternalIP, Address: "10.0.0.1"},
				{Type: v1.NodeInternalIP, Address: "fd01::1234"},
			},
			criPodIPs: []string{"192.168.0.1"},
			podIPs: []v1.PodIP{
				{IP: "192.168.0.1"},
				{IP: "fd01::1234"},
			},
		},
		{
			name: "CRI dual-stack PodIPs override NodeAddresses",
			nodeAddresses: []v1.NodeAddress{
				{Type: v1.NodeInternalIP, Address: "10.0.0.1"},
				{Type: v1.NodeInternalIP, Address: "fd01::1234"},
			},
			criPodIPs: []string{"192.168.0.1", "2001:db8::2"},
			podIPs: []v1.PodIP{
				{IP: "192.168.0.1"},
				{IP: "2001:db8::2"},
			},
		},
	}

	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			testKubelet := newTestKubelet(t, false /* controllerAttachDetachEnabled */)
			defer testKubelet.Cleanup()
			kl := testKubelet.kubelet

			kl.nodeLister = testNodeLister{nodes: []*v1.Node{
				{
					ObjectMeta: metav1.ObjectMeta{Name: string(kl.nodeName)},
					Status: v1.NodeStatus{
						Addresses: tc.nodeAddresses,
					},
				},
			}}

			pod := podWithUIDNameNs("12345", "test-pod", "test-namespace")
			pod.Spec.HostNetwork = true

			criStatus := &kubecontainer.PodStatus{
				ID:        pod.UID,
				Name:      pod.Name,
				Namespace: pod.Namespace,
				IPs:       tc.criPodIPs,
			}

			status := kl.generateAPIPodStatus(tCtx, pod, criStatus, SyncPod)
			if !reflect.DeepEqual(status.PodIPs, tc.podIPs) {
				t.Fatalf("Expected PodIPs %#v, got %#v", tc.podIPs, status.PodIPs)
			}
			if tc.criPodIPs == nil && status.HostIP != status.PodIPs[0].IP {
				t.Fatalf("Expected HostIP %q to equal PodIPs[0].IP %q", status.HostIP, status.PodIPs[0].IP)
			}
		})
	}
}

func TestNodeAddressUpdatesGenerateAPIPodStatusHostNetworkPodIPs(t *testing.T) {
	tCtx := ktesting.Init(t)
	testcases := []struct {
		name           string
		nodeIPs        []string
		nodeAddresses  []v1.NodeAddress
		expectedPodIPs []v1.PodIP
	}{

		{
			name:    "Immutable after update node addresses single-stack",
			nodeIPs: []string{"10.0.0.1"},
			nodeAddresses: []v1.NodeAddress{
				{Type: v1.NodeInternalIP, Address: "1.1.1.1"},
			},
			expectedPodIPs: []v1.PodIP{
				{IP: "10.0.0.1"},
			},
		},
		{
			name:    "Immutable after update node addresses dual-stack - primary address",
			nodeIPs: []string{"10.0.0.1", "2001:db8::2"},
			nodeAddresses: []v1.NodeAddress{
				{Type: v1.NodeInternalIP, Address: "1.1.1.1"},
				{Type: v1.NodeInternalIP, Address: "2001:db8::2"},
			},
			expectedPodIPs: []v1.PodIP{
				{IP: "10.0.0.1"},
				{IP: "2001:db8::2"},
			},
		},
		{
			name:    "Immutable after update node addresses dual-stack - secondary address",
			nodeIPs: []string{"10.0.0.1", "2001:db8::2"},
			nodeAddresses: []v1.NodeAddress{
				{Type: v1.NodeInternalIP, Address: "10.0.0.1"},
				{Type: v1.NodeInternalIP, Address: "2001:db8:1:2:3::2"},
			},
			expectedPodIPs: []v1.PodIP{
				{IP: "10.0.0.1"},
				{IP: "2001:db8::2"},
			},
		},
		{
			name:    "Immutable after update node addresses dual-stack - primary and secondary address",
			nodeIPs: []string{"10.0.0.1", "2001:db8::2"},
			nodeAddresses: []v1.NodeAddress{
				{Type: v1.NodeInternalIP, Address: "1.1.1.1"},
				{Type: v1.NodeInternalIP, Address: "2001:db8:1:2:3::2"},
			},
			expectedPodIPs: []v1.PodIP{
				{IP: "10.0.0.1"},
				{IP: "2001:db8::2"},
			},
		},
		{
			name:    "Update secondary after new secondary address dual-stack",
			nodeIPs: []string{"10.0.0.1"},
			nodeAddresses: []v1.NodeAddress{
				{Type: v1.NodeInternalIP, Address: "10.0.0.1"},
				{Type: v1.NodeInternalIP, Address: "2001:db8::2"},
			},
			expectedPodIPs: []v1.PodIP{
				{IP: "10.0.0.1"},
				{IP: "2001:db8::2"},
			},
		},
		{
			name:    "Update secondary after new secondary address dual-stack - reverse order",
			nodeIPs: []string{"2001:db8::2"},
			nodeAddresses: []v1.NodeAddress{
				{Type: v1.NodeInternalIP, Address: "10.0.0.1"},
				{Type: v1.NodeInternalIP, Address: "2001:db8::2"},
			},
			expectedPodIPs: []v1.PodIP{
				{IP: "2001:db8::2"},
			},
		},
	}

	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			testKubelet := newTestKubelet(t, false /* controllerAttachDetachEnabled */)
			defer testKubelet.Cleanup()
			kl := testKubelet.kubelet
			for _, ip := range tc.nodeIPs {
				kl.nodeIPs = append(kl.nodeIPs, netutils.ParseIPSloppy(ip))
			}
			kl.nodeLister = testNodeLister{nodes: []*v1.Node{
				{
					ObjectMeta: metav1.ObjectMeta{Name: string(kl.nodeName)},
					Status: v1.NodeStatus{
						Addresses: tc.nodeAddresses,
					},
				},
			}}

			pod := podWithUIDNameNs("12345", "test-pod", "test-namespace")
			pod.Spec.HostNetwork = true
			for _, ip := range tc.nodeIPs {
				pod.Status.PodIPs = append(pod.Status.PodIPs, v1.PodIP{IP: ip})
			}
			if len(pod.Status.PodIPs) > 0 {
				pod.Status.PodIP = pod.Status.PodIPs[0].IP
			}

			// set old status
			podStatus := &kubecontainer.PodStatus{
				ID:        pod.UID,
				Name:      pod.Name,
				Namespace: pod.Namespace,
			}
			podStatus.IPs = tc.nodeIPs

			status := kl.generateAPIPodStatus(tCtx, pod, podStatus, SyncPod)
			if !reflect.DeepEqual(status.PodIPs, tc.expectedPodIPs) {
				t.Fatalf("Expected PodIPs %#v, got %#v", tc.expectedPodIPs, status.PodIPs)
			}
			if kl.nodeIPs[0].String() != status.PodIPs[0].IP {
				t.Fatalf("Expected HostIP %q to equal PodIPs[0].IP %q", status.HostIP, status.PodIPs[0].IP)
			}
		})
	}
}

func TestGenerateAPIPodStatusPodIPs(t *testing.T) {
	tCtx := ktesting.Init(t)
	testcases := []struct {
		name      string
		criPodIPs []string
		podIPs    []v1.PodIP
	}{
		{
			name:      "Simple",
			criPodIPs: []string{"10.0.0.1"},
			podIPs: []v1.PodIP{
				{IP: "10.0.0.1"},
			},
		},
		{
			name:      "Simple IPv6",
			criPodIPs: []string{"fd01::1234"},
			podIPs: []v1.PodIP{
				{IP: "fd01::1234"},
			},
		},
		{
			name:      "Dual-stack IPv4 primary",
			criPodIPs: []string{"10.0.0.1", "fd01::1234"},
			podIPs: []v1.PodIP{
				{IP: "10.0.0.1"},
				{IP: "fd01::1234"},
			},
		},
		{
			name:      "Dual-stack IPv6 primary",
			criPodIPs: []string{"fd01::1234", "10.0.0.1"},
			podIPs: []v1.PodIP{
				{IP: "fd01::1234"},
				{IP: "10.0.0.1"},
			},
		},
	}

	for _, tc := range testcases {
		t.Run(tc.name, func(t *testing.T) {
			testKubelet := newTestKubelet(t, false /* controllerAttachDetachEnabled */)
			defer testKubelet.Cleanup()
			kl := testKubelet.kubelet

			pod := podWithUIDNameNs("12345", "test-pod", "test-namespace")

			criStatus := &kubecontainer.PodStatus{
				ID:        pod.UID,
				Name:      pod.Name,
				Namespace: pod.Namespace,
				IPs:       tc.criPodIPs,
			}

			status := kl.generateAPIPodStatus(tCtx, pod, criStatus, SyncPod)
			if !reflect.DeepEqual(status.PodIPs, tc.podIPs) {
				t.Fatalf("Expected PodIPs %#v, got %#v", tc.podIPs, status.PodIPs)
			}
			if status.PodIP != status.PodIPs[0].IP {
				t.Fatalf("Expected PodIP %q to equal PodIPs[0].IP %q", status.PodIP, status.PodIPs[0].IP)
			}
		})
	}
}

func TestConvertToAPIContainerStatusesDataRace(t *testing.T) {
	tCtx := ktesting.Init(t)
	pod := podWithUIDNameNs("12345", "test-pod", "test-namespace")

	testTimestamp := time.Unix(123456789, 987654321)

	criStatus := &kubecontainer.PodStatus{
		ID:        pod.UID,
		Name:      pod.Name,
		Namespace: pod.Namespace,
		ContainerStatuses: []*kubecontainer.Status{
			{Name: "containerA", CreatedAt: testTimestamp},
			{Name: "containerB", CreatedAt: testTimestamp.Add(1)},
		},
	}

	testKubelet := newTestKubelet(t, false)
	defer testKubelet.Cleanup()
	kl := testKubelet.kubelet

	// convertToAPIContainerStatuses is purely transformative and shouldn't alter the state of the kubelet
	// as there are no synchronisation events in that function (no locks, no channels, ...) each test routine
	// should have its own vector clock increased independently. Golang race detector uses pure happens-before
	// detection, so would catch a race condition consistently, despite only spawning 2 goroutines
	for i := 0; i < 2; i++ {
		go func() {
			kl.convertToAPIContainerStatuses(tCtx, pod, criStatus, []v1.ContainerStatus{}, []v1.Container{}, nil, false, podutil.Containers, false)
		}()
	}
}

func TestConvertToAPIContainerStatusesByType(t *testing.T) {
	tCtx := ktesting.Init(t)
	pod := podWithUIDNameNs("12345", "test-pod", "test-namespace")
	pod.Spec = v1.PodSpec{
		InitContainers: []v1.Container{{Name: "init"}},
		Containers:     []v1.Container{{Name: "main"}},
		EphemeralContainers: []v1.EphemeralContainer{{
			EphemeralContainerCommon: v1.EphemeralContainerCommon{Name: "debug"},
		}},
		RestartPolicy: v1.RestartPolicyAlways,
	}
	now := time.Now()
	status := func(name, id string, state kubecontainer.State, age time.Duration) *kubecontainer.Status {
		return &kubecontainer.Status{
			Name:      name,
			ID:        kubecontainer.ContainerID{Type: "test", ID: id},
			State:     state,
			CreatedAt: now.Add(-age),
		}
	}
	inSpec := []*kubecontainer.Status{
		status("init", "init-id", kubecontainer.ContainerStateExited, 3*time.Minute),
		status("main", "main-id", kubecontainer.ContainerStateRunning, 2*time.Minute),
		status("debug", "debug-id", kubecontainer.ContainerStateRunning, time.Minute),
	}

	// Each expected map is container name -> container ID.
	tests := []struct {
		name              string
		statuses          []*kubecontainer.Status
		expectedMain      map[string]string
		expectedInit      map[string]string
		expectedEphemeral map[string]string
	}{{
		name:              "in-spec containers",
		statuses:          inSpec,
		expectedInit:      map[string]string{"init": "test://init-id"},
		expectedMain:      map[string]string{"main": "test://main-id"},
		expectedEphemeral: map[string]string{"debug": "test://debug-id"},
	}, {
		name:              "container missing from the spec",
		statuses:          append(append([]*kubecontainer.Status{}, inSpec...), status("removed", "removed-id", kubecontainer.ContainerStateExited, time.Minute)),
		expectedInit:      map[string]string{"init": "test://init-id"},
		expectedMain:      map[string]string{"main": "test://main-id", "removed": "test://removed-id"},
		expectedEphemeral: map[string]string{"debug": "test://debug-id"},
	}}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			testKubelet := newTestKubelet(t, false /* controllerAttachDetachEnabled */)
			defer testKubelet.Cleanup()
			kl := testKubelet.kubelet
			podStatus := &kubecontainer.PodStatus{
				ID:                pod.UID,
				Name:              pod.Name,
				Namespace:         pod.Namespace,
				ContainerStatuses: test.statuses,
			}
			var ecSpecs []v1.Container
			for i := range pod.Spec.EphemeralContainers {
				ecSpecs = append(ecSpecs, v1.Container(pod.Spec.EphemeralContainers[i].EphemeralContainerCommon))
			}
			for _, tc := range []struct {
				containerType podutil.ContainerType
				containers    []v1.Container
				expected      map[string]string
			}{
				{podutil.InitContainers, pod.Spec.InitContainers, test.expectedInit},
				{podutil.Containers, pod.Spec.Containers, test.expectedMain},
				{podutil.EphemeralContainers, ecSpecs, test.expectedEphemeral},
			} {
				statuses := kl.convertToAPIContainerStatuses(tCtx, pod, podStatus, nil, tc.containers, nil, true, tc.containerType, false)
				actual := map[string]string{}
				for _, s := range statuses {
					actual[s.Name] = s.ContainerID
				}
				assert.Equal(t, tc.expected, actual, "container type %v", tc.containerType)
			}
		})
	}
}

// A container removed from the spec is no longer allocated, so its status has no
// AllocatedResources. While it runs, it reports the resources it was started with.
func TestConvertToAPIContainerStatusesRemovedContainerResources(t *testing.T) {
	tCtx := ktesting.Init(t)
	pod := podWithUIDNameNs("12345", "test-pod", "test-namespace")
	pod.Spec = v1.PodSpec{
		Containers:    []v1.Container{{Name: "main"}},
		RestartPolicy: v1.RestartPolicyAlways,
	}
	cpu := v1.ResourceList{v1.ResourceCPU: resource.MustParse("100m")}
	oldStatuses := []v1.ContainerStatus{{
		Name:               "removed",
		ContainerID:        "test://removed-id",
		State:              v1.ContainerState{Running: &v1.ContainerStateRunning{}},
		Resources:          &v1.ResourceRequirements{Requests: cpu, Limits: cpu},
		AllocatedResources: cpu,
	}}
	actuated := v1.ResourceRequirements{
		Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("150m"), v1.ResourceMemory: resource.MustParse("64Mi")},
		Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("150m")},
	}
	// The CPU comes from the CRI, and the memory request, which the CRI doesn't report, from the record.
	wantRunning := v1.ResourceRequirements{
		Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("200m"), v1.ResourceMemory: resource.MustParse("64Mi")},
		Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("200m")},
	}
	now := time.Now()
	tests := []struct {
		name          string
		state         kubecontainer.State
		disableGate   bool
		noActuated    bool
		wantResources *v1.ResourceRequirements
	}{
		{name: "running", state: kubecontainer.ContainerStateRunning, wantResources: &wantRunning},
		{name: "exited", state: kubecontainer.ContainerStateExited},
		{name: "running without the gate", state: kubecontainer.ContainerStateRunning, disableGate: true},
		{name: "running without an actuated record", state: kubecontainer.ContainerStateRunning, noActuated: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DynamicContainers, !tc.disableGate)
			testKubelet := newTestKubelet(t, false /* controllerAttachDetachEnabled */)
			defer testKubelet.Cleanup()
			if !tc.noActuated {
				require.NoError(t, testKubelet.kubelet.actuatedState.SetContainerResources(tCtx.Logger(), pod.UID, "removed", podutil.Containers, actuated))
			}
			podStatus := &kubecontainer.PodStatus{
				ID:        pod.UID,
				Name:      pod.Name,
				Namespace: pod.Namespace,
				ContainerStatuses: []*kubecontainer.Status{{
					Name:      "removed",
					ID:        kubecontainer.ContainerID{Type: "test", ID: "removed-id"},
					State:     tc.state,
					CreatedAt: now.Add(-time.Minute),
					// The CRI reports the resources of a running container.
					Resources: &kubecontainer.ContainerResources{
						CPURequest: new(resource.MustParse("200m")),
						CPULimit:   new(resource.MustParse("200m")),
					},
				}},
			}
			statuses := testKubelet.kubelet.convertToAPIContainerStatuses(tCtx, pod, podStatus, oldStatuses, pod.Spec.Containers, nil, false, podutil.Containers, false)
			removed, ok := podutil.GetContainerStatus(statuses, "removed")
			require.True(t, ok)
			assert.Equal(t, tc.wantResources, removed.Resources)
			assert.Nil(t, removed.AllocatedResources)
		})
	}
}

func TestGenerateAPIPodStatusUnallocatedContainers(t *testing.T) {
	unallocated := func(name, image string) v1.ContainerStatus {
		return v1.ContainerStatus{
			Name:  name,
			Image: image,
			State: v1.ContainerState{Waiting: &v1.ContainerStateWaiting{
				Reason:  kubecontainer.ContainerReasonUnallocated,
				Message: "The container has not been allocated by the kubelet yet",
			}},
		}
	}
	tests := []struct {
		name              string
		dynamicContainers bool
		// apiContainers are the main containers of the pod in the API. The allocated pod only has c1.
		apiContainers []v1.Container
		// expectedUnallocated are the statuses expected besides the one of c1.
		expectedUnallocated []v1.ContainerStatus
	}{{
		name:                "container added",
		dynamicContainers:   true,
		apiContainers:       []v1.Container{{Name: "c1", Image: "i1"}, {Name: "c0", Image: "i0"}, {Name: "c2", Image: "i2"}},
		expectedUnallocated: []v1.ContainerStatus{unallocated("c0", "i0"), unallocated("c2", "i2")},
	}, {
		name:                "container added while another is removed",
		dynamicContainers:   true,
		apiContainers:       []v1.Container{{Name: "c2", Image: "i2"}},
		expectedUnallocated: []v1.ContainerStatus{unallocated("c2", "i2")},
	}, {
		name:              "container added with the gate disabled",
		dynamicContainers: false,
		apiContainers:     []v1.Container{{Name: "c1", Image: "i1"}, {Name: "c2", Image: "i2"}},
	}, {
		name:              "nothing pending",
		dynamicContainers: true,
		apiContainers:     []v1.Container{{Name: "c1", Image: "i1"}},
	}}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			if test.dynamicContainers {
				featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.NodeDeclaredFeatures, true)
			}
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DynamicContainers, test.dynamicContainers)
			tCtx := ktesting.Init(t)
			testKubelet := newTestKubelet(t, false /* controllerAttachDetachEnabled */)
			defer testKubelet.Cleanup()
			kl := testKubelet.kubelet

			allocatedPod := podWithUIDNameNs("12345", "test-pod", "test-namespace")
			allocatedPod.Spec = v1.PodSpec{
				Containers:    []v1.Container{{Name: "c1", Image: "i1"}},
				RestartPolicy: v1.RestartPolicyAlways,
			}
			apiPod := allocatedPod.DeepCopy()
			apiPod.Spec.Containers = test.apiContainers
			kl.podManager.SetPods([]*v1.Pod{apiPod})

			podStatus := &kubecontainer.PodStatus{
				ID:        allocatedPod.UID,
				Name:      allocatedPod.Name,
				Namespace: allocatedPod.Namespace,
				ContainerStatuses: []*kubecontainer.Status{{
					Name:  "c1",
					ID:    kubecontainer.ContainerID{Type: "test", ID: "c1-id"},
					State: kubecontainer.ContainerStateRunning,
					Image: "i1",
				}},
			}
			status := kl.generateAPIPodStatus(tCtx, allocatedPod, podStatus, SyncPod)

			var names []string
			var unallocatedStatuses []v1.ContainerStatus
			for _, s := range status.ContainerStatuses {
				names = append(names, s.Name)
				if s.Name == "c1" {
					assert.NotNil(t, s.State.Running, "c1 is running")
					continue
				}
				s.Ready = false // The fake prober marks every container ready.
				unallocatedStatuses = append(unallocatedStatuses, s)
			}
			assert.True(t, slices.IsSorted(names), "statuses are sorted: %v", names)
			assert.Equal(t, test.expectedUnallocated, unallocatedStatuses)
			assert.Equal(t, v1.PodRunning, status.Phase)
		})
	}
}

func TestConvertToAPIContainerStatusesForResources(t *testing.T) {
	if goruntime.GOOS != "linux" {
		t.Skip("InPlacePodVerticalScaling cgroup resource reporting is only supported on Linux")
	}

	nowTime := time.Now()
	testContainerName := "ctr0"
	testContainerID := kubecontainer.ContainerID{Type: "test", ID: testContainerName}
	testContainer := v1.Container{
		Name:  testContainerName,
		Image: "img",
	}
	testContainerStatus := v1.ContainerStatus{
		Name: testContainerName,
	}
	testPod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			UID:       "123456",
			Name:      "foo",
			Namespace: "bar",
		},
		Spec: v1.PodSpec{
			Containers: []v1.Container{testContainer},
		},
		Status: v1.PodStatus{
			ContainerStatuses: []v1.ContainerStatus{testContainerStatus},
		},
	}

	testPodStatus := func(state kubecontainer.State, resources *kubecontainer.ContainerResources) *kubecontainer.PodStatus {
		cStatus := kubecontainer.Status{
			Name:      testContainerName,
			ID:        testContainerID,
			Image:     "img",
			ImageID:   "1234",
			ImageRef:  "img1234",
			State:     state,
			Resources: resources,
		}
		switch state {
		case kubecontainer.ContainerStateRunning:
			cStatus.StartedAt = nowTime
		case kubecontainer.ContainerStateExited:
			cStatus.StartedAt = nowTime
			cStatus.FinishedAt = nowTime
		}
		return &kubecontainer.PodStatus{
			ID:                testPod.UID,
			Name:              testPod.Name,
			Namespace:         testPod.Namespace,
			ContainerStatuses: []*kubecontainer.Status{&cStatus},
		}
	}

	CPU1AndMem1G := v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("1Gi")}
	CPU1AndMem2G := v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("2Gi")}
	CPU2AndMem2G := v1.ResourceList{v1.ResourceCPU: resource.MustParse("2"), v1.ResourceMemory: resource.MustParse("2Gi")}
	Mem2G := v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")}
	CPU1AndMem1GAndStorage2G := CPU1AndMem1G.DeepCopy()
	CPU1AndMem1GAndStorage2G[v1.ResourceEphemeralStorage] = resource.MustParse("2Gi")
	CPU1AndMem1GAndStorage2G[v1.ResourceStorage] = resource.MustParse("2Gi")
	CPU1AndMem2GAndStorage2G := CPU1AndMem1GAndStorage2G.DeepCopy()
	CPU1AndMem2GAndStorage2G[v1.ResourceMemory] = resource.MustParse("2Gi")
	CPU2AndMem2GAndStorage2G := CPU2AndMem2G.DeepCopy()
	CPU2AndMem2GAndStorage2G[v1.ResourceEphemeralStorage] = resource.MustParse("2Gi")
	CPU2AndMem2GAndStorage2G[v1.ResourceStorage] = resource.MustParse("2Gi")

	addExtendedResource := func(list v1.ResourceList) v1.ResourceList {
		const stubCustomResource = v1.ResourceName("dummy.io/dummy")

		withExtendedResource := list.DeepCopy()
		for _, resourceName := range []v1.ResourceName{v1.ResourceMemory, v1.ResourceCPU} {
			if _, exists := withExtendedResource[resourceName]; !exists {
				withExtendedResource[resourceName] = resource.MustParse("0")
			}
		}

		withExtendedResource[stubCustomResource] = resource.MustParse("1")
		return withExtendedResource
	}

	testKubelet := newTestKubelet(t, false)
	defer testKubelet.Cleanup()
	kubelet := testKubelet.kubelet

	idx := 0
	for tdesc, tc := range map[string]struct {
		State                kubecontainer.State // Defaults to Running
		Resources            v1.ResourceRequirements
		AllocatedResources   *v1.ResourceRequirements          // Defaults to Resources
		ActualResources      *kubecontainer.ContainerResources // Defaults to Resources equivalent
		OldStatus            v1.ContainerStatus
		Expected             v1.ContainerStatus
		MockHasExclusiveCPUs bool // Defines what FakeContainerManager returns
	}{
		"GuaranteedQoSPod with CPU and memory CRI status": {
			Resources: v1.ResourceRequirements{Limits: CPU1AndMem1G, Requests: CPU1AndMem1G},
			OldStatus: v1.ContainerStatus{
				Name:      testContainerName,
				Image:     "img",
				ImageID:   "img1234",
				State:     v1.ContainerState{Running: &v1.ContainerStateRunning{}},
				Resources: &v1.ResourceRequirements{Limits: CPU1AndMem1G, Requests: CPU1AndMem1G},
			},
			Expected: v1.ContainerStatus{
				Name:               testContainerName,
				ContainerID:        testContainerID.String(),
				Image:              "img",
				ImageID:            "img1234",
				State:              v1.ContainerState{Running: &v1.ContainerStateRunning{StartedAt: metav1.NewTime(nowTime)}},
				AllocatedResources: CPU1AndMem1G,
				Resources:          &v1.ResourceRequirements{Limits: CPU1AndMem1G, Requests: CPU1AndMem1G},
			},
		},
		"BurstableQoSPod with CPU and memory CRI status": {
			Resources: v1.ResourceRequirements{Limits: CPU1AndMem1G, Requests: CPU1AndMem1G},
			OldStatus: v1.ContainerStatus{
				Name:      testContainerName,
				Image:     "img",
				ImageID:   "img1234",
				State:     v1.ContainerState{Running: &v1.ContainerStateRunning{}},
				Resources: &v1.ResourceRequirements{Limits: CPU2AndMem2G, Requests: CPU1AndMem1G},
			},
			Expected: v1.ContainerStatus{
				Name:               testContainerName,
				ContainerID:        testContainerID.String(),
				Image:              "img",
				ImageID:            "img1234",
				State:              v1.ContainerState{Running: &v1.ContainerStateRunning{StartedAt: metav1.NewTime(nowTime)}},
				AllocatedResources: CPU1AndMem1G,
				Resources:          &v1.ResourceRequirements{Limits: CPU1AndMem1G, Requests: CPU1AndMem1G},
			},
		},
		"BurstableQoSPod without CPU": {
			Resources: v1.ResourceRequirements{Requests: v1.ResourceList{
				v1.ResourceMemory: resource.MustParse("100M"),
			}},
			ActualResources: &kubecontainer.ContainerResources{
				CPURequest: resource.NewMilliQuantity(2, resource.DecimalSI),
			},
			OldStatus: v1.ContainerStatus{
				Name:    testContainerName,
				Image:   "img",
				ImageID: "img1234",
				State:   v1.ContainerState{Running: &v1.ContainerStateRunning{}},
				Resources: &v1.ResourceRequirements{Requests: v1.ResourceList{
					v1.ResourceMemory: resource.MustParse("100M"),
				}},
			},
			Expected: v1.ContainerStatus{
				Name:        testContainerName,
				ContainerID: testContainerID.String(),
				Image:       "img",
				ImageID:     "img1234",
				State:       v1.ContainerState{Running: &v1.ContainerStateRunning{StartedAt: metav1.NewTime(nowTime)}},
				AllocatedResources: v1.ResourceList{
					v1.ResourceMemory: resource.MustParse("100M"),
				},
				Resources: &v1.ResourceRequirements{Requests: v1.ResourceList{
					v1.ResourceMemory: resource.MustParse("100M"),
				}},
			},
		},
		"BurstableQoSPod with below min CPU": {
			Resources: v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceMemory: resource.MustParse("100M"),
					v1.ResourceCPU:    resource.MustParse("1m"),
				},
				Limits: v1.ResourceList{
					v1.ResourceCPU: resource.MustParse("5m"),
				},
			},
			ActualResources: &kubecontainer.ContainerResources{
				CPURequest: resource.NewMilliQuantity(2, resource.DecimalSI),
				CPULimit:   resource.NewMilliQuantity(10, resource.DecimalSI),
			},
			OldStatus: v1.ContainerStatus{
				Name:    testContainerName,
				Image:   "img",
				ImageID: "img1234",
				State:   v1.ContainerState{Running: &v1.ContainerStateRunning{}},
				Resources: &v1.ResourceRequirements{
					Requests: v1.ResourceList{
						v1.ResourceMemory: resource.MustParse("100M"),
						v1.ResourceCPU:    resource.MustParse("1m"),
					},
					Limits: v1.ResourceList{
						v1.ResourceCPU: resource.MustParse("5m"),
					},
				},
			},
			Expected: v1.ContainerStatus{
				Name:        testContainerName,
				ContainerID: testContainerID.String(),
				Image:       "img",
				ImageID:     "img1234",
				State:       v1.ContainerState{Running: &v1.ContainerStateRunning{StartedAt: metav1.NewTime(nowTime)}},
				AllocatedResources: v1.ResourceList{
					v1.ResourceMemory: resource.MustParse("100M"),
					v1.ResourceCPU:    resource.MustParse("1m"),
				},
				Resources: &v1.ResourceRequirements{
					Requests: v1.ResourceList{
						v1.ResourceMemory: resource.MustParse("100M"),
						v1.ResourceCPU:    resource.MustParse("1m"),
					},
					Limits: v1.ResourceList{
						v1.ResourceCPU: resource.MustParse("5m"),
					},
				},
			},
		},
		"GuaranteedQoSPod with CPU and memory CRI status, with ephemeral storage": {
			Resources: v1.ResourceRequirements{Limits: CPU1AndMem1GAndStorage2G, Requests: CPU1AndMem1GAndStorage2G},
			OldStatus: v1.ContainerStatus{
				Name:      testContainerName,
				Image:     "img",
				ImageID:   "img1234",
				State:     v1.ContainerState{Running: &v1.ContainerStateRunning{}},
				Resources: &v1.ResourceRequirements{Limits: CPU1AndMem1G, Requests: CPU1AndMem1G},
			},
			Expected: v1.ContainerStatus{
				Name:               testContainerName,
				ContainerID:        testContainerID.String(),
				Image:              "img",
				ImageID:            "img1234",
				State:              v1.ContainerState{Running: &v1.ContainerStateRunning{StartedAt: metav1.NewTime(nowTime)}},
				AllocatedResources: CPU1AndMem1GAndStorage2G,
				Resources:          &v1.ResourceRequirements{Limits: CPU1AndMem1GAndStorage2G, Requests: CPU1AndMem1GAndStorage2G},
			},
		},
		"BurstableQoSPod with CPU and memory CRI status, with ephemeral storage": {
			Resources: v1.ResourceRequirements{Limits: CPU1AndMem1GAndStorage2G, Requests: CPU1AndMem1GAndStorage2G},
			OldStatus: v1.ContainerStatus{
				Name:      testContainerName,
				Image:     "img",
				ImageID:   "img1234",
				State:     v1.ContainerState{Running: &v1.ContainerStateRunning{}},
				Resources: &v1.ResourceRequirements{Limits: CPU2AndMem2GAndStorage2G, Requests: CPU2AndMem2GAndStorage2G},
			},
			Expected: v1.ContainerStatus{
				Name:               testContainerName,
				ContainerID:        testContainerID.String(),
				Image:              "img",
				ImageID:            "img1234",
				State:              v1.ContainerState{Running: &v1.ContainerStateRunning{StartedAt: metav1.NewTime(nowTime)}},
				AllocatedResources: CPU1AndMem1GAndStorage2G,
				Resources:          &v1.ResourceRequirements{Limits: CPU1AndMem1GAndStorage2G, Requests: CPU1AndMem1GAndStorage2G},
			},
		},
		"BurstableQoSPod with CPU and memory CRI status, with ephemeral storage, nil resources in OldStatus": {
			Resources: v1.ResourceRequirements{Limits: CPU1AndMem1GAndStorage2G, Requests: CPU1AndMem1GAndStorage2G},
			OldStatus: v1.ContainerStatus{
				Name:    testContainerName,
				Image:   "img",
				ImageID: "img1234",
				State:   v1.ContainerState{Running: &v1.ContainerStateRunning{}},
			},
			Expected: v1.ContainerStatus{
				Name:               testContainerName,
				ContainerID:        testContainerID.String(),
				Image:              "img",
				ImageID:            "img1234",
				State:              v1.ContainerState{Running: &v1.ContainerStateRunning{StartedAt: metav1.NewTime(nowTime)}},
				AllocatedResources: CPU1AndMem1GAndStorage2G,
				Resources:          &v1.ResourceRequirements{Limits: CPU1AndMem1GAndStorage2G, Requests: CPU1AndMem1GAndStorage2G},
			},
		},
		"BestEffortQoSPod": {
			OldStatus: v1.ContainerStatus{
				Name:      testContainerName,
				Image:     "img",
				ImageID:   "img1234",
				State:     v1.ContainerState{Running: &v1.ContainerStateRunning{}},
				Resources: &v1.ResourceRequirements{},
			},
			Expected: v1.ContainerStatus{
				Name:        testContainerName,
				ContainerID: testContainerID.String(),
				Image:       "img",
				ImageID:     "img1234",
				State:       v1.ContainerState{Running: &v1.ContainerStateRunning{StartedAt: metav1.NewTime(nowTime)}},
				Resources:   &v1.ResourceRequirements{},
			},
		},
		"BestEffort QoSPod with extended resources": {
			Resources: v1.ResourceRequirements{Requests: addExtendedResource(v1.ResourceList{})},
			OldStatus: v1.ContainerStatus{
				Name:      testContainerName,
				Image:     "img",
				ImageID:   "img1234",
				State:     v1.ContainerState{Running: &v1.ContainerStateRunning{}},
				Resources: &v1.ResourceRequirements{},
			},
			Expected: v1.ContainerStatus{
				Name:               testContainerName,
				ContainerID:        testContainerID.String(),
				Image:              "img",
				ImageID:            "img1234",
				State:              v1.ContainerState{Running: &v1.ContainerStateRunning{StartedAt: metav1.NewTime(nowTime)}},
				AllocatedResources: addExtendedResource(v1.ResourceList{}),
				Resources:          &v1.ResourceRequirements{Requests: addExtendedResource(v1.ResourceList{})},
			},
		},
		"BurstableQoSPod with extended resources": {
			Resources: v1.ResourceRequirements{Requests: addExtendedResource(CPU1AndMem1G)},
			OldStatus: v1.ContainerStatus{
				Name:      testContainerName,
				Image:     "img",
				ImageID:   "img1234",
				State:     v1.ContainerState{Running: &v1.ContainerStateRunning{}},
				Resources: &v1.ResourceRequirements{},
			},
			Expected: v1.ContainerStatus{
				Name:               testContainerName,
				ContainerID:        testContainerID.String(),
				Image:              "img",
				ImageID:            "img1234",
				State:              v1.ContainerState{Running: &v1.ContainerStateRunning{StartedAt: metav1.NewTime(nowTime)}},
				AllocatedResources: addExtendedResource(CPU1AndMem1G),
				Resources:          &v1.ResourceRequirements{Requests: addExtendedResource(CPU1AndMem1G)},
			},
		},
		"BurstableQoSPod with storage, ephemeral storage and extended resources": {
			Resources: v1.ResourceRequirements{Requests: addExtendedResource(CPU1AndMem1GAndStorage2G)},
			OldStatus: v1.ContainerStatus{
				Name:      testContainerName,
				Image:     "img",
				ImageID:   "img1234",
				State:     v1.ContainerState{Running: &v1.ContainerStateRunning{}},
				Resources: &v1.ResourceRequirements{},
			},
			Expected: v1.ContainerStatus{
				Name:               testContainerName,
				ContainerID:        testContainerID.String(),
				Image:              "img",
				ImageID:            "img1234",
				State:              v1.ContainerState{Running: &v1.ContainerStateRunning{StartedAt: metav1.NewTime(nowTime)}},
				AllocatedResources: addExtendedResource(CPU1AndMem1GAndStorage2G),
				Resources:          &v1.ResourceRequirements{Requests: addExtendedResource(CPU1AndMem1GAndStorage2G)},
			},
		},
		"GuaranteedQoSPod with extended resources": {
			Resources: v1.ResourceRequirements{Requests: addExtendedResource(CPU1AndMem1G), Limits: addExtendedResource(CPU1AndMem1G)},
			OldStatus: v1.ContainerStatus{
				Name:      testContainerName,
				Image:     "img",
				ImageID:   "img1234",
				State:     v1.ContainerState{Running: &v1.ContainerStateRunning{}},
				Resources: &v1.ResourceRequirements{},
			},
			Expected: v1.ContainerStatus{
				Name:               testContainerName,
				ContainerID:        testContainerID.String(),
				Image:              "img",
				ImageID:            "img1234",
				State:              v1.ContainerState{Running: &v1.ContainerStateRunning{StartedAt: metav1.NewTime(nowTime)}},
				AllocatedResources: addExtendedResource(CPU1AndMem1G),
				Resources:          &v1.ResourceRequirements{Requests: addExtendedResource(CPU1AndMem1G), Limits: addExtendedResource(CPU1AndMem1G)},
			},
		},
		"newly created Pod": {
			State:     kubecontainer.ContainerStateCreated,
			Resources: v1.ResourceRequirements{Limits: CPU1AndMem1GAndStorage2G, Requests: CPU1AndMem1GAndStorage2G},
			OldStatus: v1.ContainerStatus{},
			Expected: v1.ContainerStatus{
				Name:               testContainerName,
				ContainerID:        testContainerID.String(),
				Image:              "img",
				ImageID:            "img1234",
				State:              v1.ContainerState{Waiting: &v1.ContainerStateWaiting{}},
				AllocatedResources: CPU1AndMem1GAndStorage2G,
				Resources:          &v1.ResourceRequirements{Limits: CPU1AndMem1GAndStorage2G, Requests: CPU1AndMem1GAndStorage2G},
			},
		},
		"newly running Pod": {
			Resources: v1.ResourceRequirements{Limits: CPU1AndMem1GAndStorage2G, Requests: CPU1AndMem1GAndStorage2G},
			OldStatus: v1.ContainerStatus{
				Name:    testContainerName,
				Image:   "img",
				ImageID: "img1234",
				State:   v1.ContainerState{Waiting: &v1.ContainerStateWaiting{}},
			},
			Expected: v1.ContainerStatus{
				Name:               testContainerName,
				ContainerID:        testContainerID.String(),
				Image:              "img",
				ImageID:            "img1234",
				State:              v1.ContainerState{Running: &v1.ContainerStateRunning{StartedAt: metav1.NewTime(nowTime)}},
				AllocatedResources: CPU1AndMem1GAndStorage2G,
				Resources:          &v1.ResourceRequirements{Limits: CPU1AndMem1GAndStorage2G, Requests: CPU1AndMem1GAndStorage2G},
			},
		},
		"newly terminated Pod": {
			State: kubecontainer.ContainerStateExited,
			// Actual resources were different, but they should be ignored once the container is terminated.
			Resources:          v1.ResourceRequirements{Limits: CPU1AndMem1GAndStorage2G, Requests: CPU1AndMem1GAndStorage2G},
			AllocatedResources: &v1.ResourceRequirements{Limits: CPU2AndMem2GAndStorage2G, Requests: CPU2AndMem2GAndStorage2G},
			OldStatus: v1.ContainerStatus{
				Name:      testContainerName,
				Image:     "img",
				ImageID:   "img1234",
				State:     v1.ContainerState{Running: &v1.ContainerStateRunning{}},
				Resources: &v1.ResourceRequirements{Limits: CPU1AndMem1GAndStorage2G, Requests: CPU1AndMem1GAndStorage2G},
			},
			Expected: v1.ContainerStatus{
				Name:        testContainerName,
				ContainerID: testContainerID.String(),
				Image:       "img",
				ImageID:     "img1234",
				State: v1.ContainerState{Terminated: &v1.ContainerStateTerminated{
					ContainerID: testContainerID.String(),
					StartedAt:   metav1.NewTime(nowTime),
					FinishedAt:  metav1.NewTime(nowTime),
				}},
				AllocatedResources: CPU2AndMem2GAndStorage2G,
				Resources:          &v1.ResourceRequirements{Limits: CPU2AndMem2GAndStorage2G, Requests: CPU2AndMem2GAndStorage2G},
			},
		},
		"resizing Pod": {
			Resources:          v1.ResourceRequirements{Limits: CPU1AndMem1GAndStorage2G, Requests: CPU1AndMem1GAndStorage2G},
			AllocatedResources: &v1.ResourceRequirements{Limits: CPU2AndMem2GAndStorage2G, Requests: CPU2AndMem2GAndStorage2G},
			OldStatus: v1.ContainerStatus{
				Name:      testContainerName,
				Image:     "img",
				ImageID:   "img1234",
				State:     v1.ContainerState{Running: &v1.ContainerStateRunning{}},
				Resources: &v1.ResourceRequirements{Limits: CPU1AndMem1GAndStorage2G, Requests: CPU1AndMem1GAndStorage2G},
			},
			Expected: v1.ContainerStatus{
				Name:               testContainerName,
				ContainerID:        testContainerID.String(),
				Image:              "img",
				ImageID:            "img1234",
				State:              v1.ContainerState{Running: &v1.ContainerStateRunning{StartedAt: metav1.NewTime(nowTime)}},
				AllocatedResources: CPU2AndMem2GAndStorage2G,
				Resources:          &v1.ResourceRequirements{Limits: CPU1AndMem1GAndStorage2G, Requests: CPU1AndMem1GAndStorage2G},
			},
		},
		"resizing Pod with update of resources without exclusive CPUs": {
			Resources:          v1.ResourceRequirements{Limits: CPU2AndMem2G, Requests: CPU2AndMem2G},
			AllocatedResources: &v1.ResourceRequirements{Limits: CPU2AndMem2G, Requests: CPU2AndMem2G},
			OldStatus: v1.ContainerStatus{
				Name:      testContainerName,
				Image:     "img",
				ImageID:   "img1234",
				State:     v1.ContainerState{Running: &v1.ContainerStateRunning{}},
				Resources: &v1.ResourceRequirements{Limits: CPU1AndMem1G, Requests: CPU1AndMem1G},
			},
			Expected: v1.ContainerStatus{
				Name:               testContainerName,
				ContainerID:        testContainerID.String(),
				Image:              "img",
				ImageID:            "img1234",
				State:              v1.ContainerState{Running: &v1.ContainerStateRunning{StartedAt: metav1.NewTime(nowTime)}},
				AllocatedResources: CPU2AndMem2G,
				Resources:          &v1.ResourceRequirements{Limits: CPU2AndMem2G, Requests: CPU2AndMem2G},
			},
			MockHasExclusiveCPUs: false,
		},
		"resizing Pod with update of resources with exclusive CPUs": {
			Resources:          v1.ResourceRequirements{Limits: CPU2AndMem2G, Requests: CPU2AndMem2G},
			AllocatedResources: &v1.ResourceRequirements{Limits: CPU2AndMem2G, Requests: CPU2AndMem2G},
			OldStatus: v1.ContainerStatus{
				Name:      testContainerName,
				Image:     "img",
				ImageID:   "img1234",
				State:     v1.ContainerState{Running: &v1.ContainerStateRunning{}},
				Resources: &v1.ResourceRequirements{Limits: CPU1AndMem1G, Requests: CPU1AndMem1G},
			},
			Expected: v1.ContainerStatus{
				Name:               testContainerName,
				ContainerID:        testContainerID.String(),
				Image:              "img",
				ImageID:            "img1234",
				State:              v1.ContainerState{Running: &v1.ContainerStateRunning{StartedAt: metav1.NewTime(nowTime)}},
				AllocatedResources: CPU2AndMem2G,
				Resources:          &v1.ResourceRequirements{Limits: CPU2AndMem2G, Requests: CPU2AndMem2G},
			},
			MockHasExclusiveCPUs: true,
		},
		"resizing Pod with update of resources having no CPU limits without exclusive CPUs": {
			Resources:          v1.ResourceRequirements{Limits: Mem2G, Requests: CPU2AndMem2G},
			AllocatedResources: &v1.ResourceRequirements{Limits: CPU2AndMem2G, Requests: CPU2AndMem2G},
			OldStatus: v1.ContainerStatus{
				Name:        testContainerName,
				ContainerID: testContainerID.String(),
				Image:       "img",
				ImageID:     "img1234",
				State:       v1.ContainerState{Running: &v1.ContainerStateRunning{}},
				Resources:   &v1.ResourceRequirements{Limits: CPU1AndMem1G, Requests: CPU1AndMem1G},
			},
			Expected: v1.ContainerStatus{
				Name:               testContainerName,
				ContainerID:        testContainerID.String(),
				Image:              "img",
				ImageID:            "img1234",
				State:              v1.ContainerState{Running: &v1.ContainerStateRunning{StartedAt: metav1.NewTime(nowTime)}},
				AllocatedResources: CPU2AndMem2G,
				// This is behavior expected in this test case: CPU Limit is not updated and preserves old status value (1 CPU).
				Resources: &v1.ResourceRequirements{Limits: CPU1AndMem2G, Requests: CPU2AndMem2G},
			},
			MockHasExclusiveCPUs: false,
		},
		"resizing Pod with update of resources having no CPU limits with exclusive CPUs": {
			Resources:          v1.ResourceRequirements{Limits: Mem2G, Requests: CPU2AndMem2G},
			AllocatedResources: &v1.ResourceRequirements{Limits: CPU2AndMem2G, Requests: CPU2AndMem2G},
			OldStatus: v1.ContainerStatus{
				Name:        testContainerName,
				ContainerID: testContainerID.String(),
				Image:       "img",
				ImageID:     "img1234",
				State:       v1.ContainerState{Running: &v1.ContainerStateRunning{}},
				Resources:   &v1.ResourceRequirements{Limits: CPU1AndMem1G, Requests: CPU1AndMem1G},
			},
			Expected: v1.ContainerStatus{
				Name:               testContainerName,
				ContainerID:        testContainerID.String(),
				Image:              "img",
				ImageID:            "img1234",
				State:              v1.ContainerState{Running: &v1.ContainerStateRunning{StartedAt: metav1.NewTime(nowTime)}},
				AllocatedResources: CPU2AndMem2G,
				Resources:          &v1.ResourceRequirements{Limits: CPU2AndMem2G, Requests: CPU2AndMem2G},
			},
			MockHasExclusiveCPUs: true,
		},
	} {
		t.Run(tdesc, func(t *testing.T) {
			logger, tCtx := ktesting.NewTestContext(t)

			tPod := testPod.DeepCopy()
			tPod.Name = fmt.Sprintf("%s-%d", testPod.Name, idx)

			if tc.AllocatedResources != nil {
				tPod.Spec.Containers[0].Resources = *tc.AllocatedResources
			} else {
				tPod.Spec.Containers[0].Resources = tc.Resources
			}
			err := kubelet.allocationManager.SetAllocatedPod(logger, tPod)
			require.NoError(t, err)
			resources := tc.ActualResources
			if resources == nil {
				resources = &kubecontainer.ContainerResources{
					MemoryLimit:   tc.Resources.Limits.Memory(),
					CPULimit:      tc.Resources.Limits.Cpu(),
					MemoryRequest: tc.Resources.Requests.Memory(),
					CPURequest:    tc.Resources.Requests.Cpu(),
				}
			}
			state := kubecontainer.ContainerStateRunning
			if tc.State != "" {
				state = tc.State
			}
			podStatus := testPodStatus(state, resources)
			if fakeCM, ok := kubelet.containerManager.(*cm.FakeContainerManager); ok {
				fakeCM.ExclusiveCPUs = tc.MockHasExclusiveCPUs
				hasExclusiveCPUs := kubelet.containerManager.ContainerHasExclusiveCPUs(logger, tPod, &tPod.Spec.Containers[0])
				assert.Equal(t, tc.MockHasExclusiveCPUs, hasExclusiveCPUs)
			}
			cStatuses := kubelet.convertToAPIContainerStatuses(tCtx, tPod, podStatus, []v1.ContainerStatus{tc.OldStatus}, tPod.Spec.Containers, nil, false, podutil.Containers, false)
			actual := cStatuses[0]
			// Explicitly test AllocatedResources and Resources separately for debuggability.
			assert.Equal(t, tc.Expected.AllocatedResources, actual.AllocatedResources, "AllocatedResources")
			assert.Equal(t, tc.Expected.Resources, actual.Resources, "Resources")
			// Catch-all for any other status changes.
			assert.Equal(t, tc.Expected, cStatuses[0])
		})
	}
}

func TestConvertToAPIContainerStatusesForUser(t *testing.T) {
	tCtx := ktesting.Init(t)
	nowTime := time.Now()
	testContainerName := "ctr0"
	testContainerID := kubecontainer.ContainerID{Type: "test", ID: testContainerName}
	testContainer := v1.Container{
		Name:  testContainerName,
		Image: "img",
	}
	testContainerStatus := v1.ContainerStatus{
		Name: testContainerName,
	}
	testPod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			UID:       "123456",
			Name:      "foo",
			Namespace: "bar",
		},
		Spec: v1.PodSpec{
			Containers: []v1.Container{testContainer},
		},
		Status: v1.PodStatus{
			ContainerStatuses: []v1.ContainerStatus{testContainerStatus},
		},
	}
	testPodStaus := func(user *kubecontainer.ContainerUser) *kubecontainer.PodStatus {
		testKubeContainerStatus := kubecontainer.Status{
			Name:      testContainerName,
			ID:        testContainerID,
			Image:     "img",
			State:     kubecontainer.ContainerStateRunning,
			StartedAt: nowTime,
			User:      user,
		}
		return &kubecontainer.PodStatus{
			ID:                testPod.UID,
			Name:              testPod.Name,
			Namespace:         testPod.Namespace,
			ContainerStatuses: []*kubecontainer.Status{&testKubeContainerStatus},
		}
	}
	expectedContainerStatuses := func(user *v1.ContainerUser) []v1.ContainerStatus {
		return []v1.ContainerStatus{
			{
				Name:        testContainerName,
				ContainerID: testContainerID.String(),
				Image:       "img",
				State:       v1.ContainerState{Running: &v1.ContainerStateRunning{StartedAt: metav1.NewTime(nowTime)}},
				Resources:   &v1.ResourceRequirements{},
				User:        user,
			},
		}
	}
	testKubelet := newTestKubelet(t, false)
	defer testKubelet.Cleanup()
	kubelet := testKubelet.kubelet

	for tdesc, tc := range map[string]struct {
		testPodStatus           *kubecontainer.PodStatus
		expectedContainerStatus []v1.ContainerStatus
	}{
		"nil user": {
			testPodStaus(nil),
			expectedContainerStatuses(nil),
		},
		"empty user": {
			testPodStaus(&kubecontainer.ContainerUser{}),
			expectedContainerStatuses(&v1.ContainerUser{}),
		},
		"linux user": {
			testPodStaus(&kubecontainer.ContainerUser{
				Linux: &kubecontainer.LinuxContainerUser{
					UID:                0,
					GID:                0,
					SupplementalGroups: []int64{10},
				},
			}),
			expectedContainerStatuses(&v1.ContainerUser{
				Linux: &v1.LinuxContainerUser{
					UID:                0,
					GID:                0,
					SupplementalGroups: []int64{10},
				},
			}),
		},
	} {
		tPod := testPod.DeepCopy()
		t.Logf("TestCase: %q", tdesc)

		cStatuses := kubelet.convertToAPIContainerStatuses(tCtx, tPod, tc.testPodStatus, tPod.Status.ContainerStatuses, tPod.Spec.Containers, nil, false, podutil.Containers, false)

		assert.Equal(t, tc.expectedContainerStatus, cStatuses)
	}
}

func TestKubelet_HandlePodCleanups(t *testing.T) {
	tCtx := ktesting.Init(t)
	one := int64(1)
	two := int64(2)
	deleted := metav1.NewTime(time.Unix(2, 0).UTC())
	type rejectedPod struct {
		uid     types.UID
		reason  string
		message string
	}
	simplePod := func() *v1.Pod {
		return &v1.Pod{
			ObjectMeta: metav1.ObjectMeta{Name: "pod1", Namespace: "ns1", UID: types.UID("1")},
			Spec: v1.PodSpec{
				Containers: []v1.Container{
					{Name: "container-1"},
				},
			},
		}
	}
	withPhase := func(pod *v1.Pod, phase v1.PodPhase) *v1.Pod {
		pod.Status.Phase = phase
		return pod
	}
	staticPod := func() *v1.Pod {
		return &v1.Pod{
			ObjectMeta: metav1.ObjectMeta{
				Name:      "pod1",
				Namespace: "ns1",
				UID:       types.UID("1"),
				Annotations: map[string]string{
					kubetypes.ConfigSourceAnnotationKey: kubetypes.FileSource,
				},
			},
			Spec: v1.PodSpec{
				Containers: []v1.Container{
					{Name: "container-1"},
				},
			},
		}
	}
	runtimePod := func(pod *v1.Pod) *kubecontainer.Pod {
		runningPod := &kubecontainer.Pod{
			ID:        types.UID(pod.UID),
			Name:      pod.Name,
			Namespace: pod.Namespace,
			Containers: []*kubecontainer.Container{
				{Name: "container-1", ID: kubecontainer.ContainerID{Type: "test", ID: "c1"}},
			},
		}
		for i, container := range pod.Spec.Containers {
			runningPod.Containers = append(runningPod.Containers, &kubecontainer.Container{
				Name: container.Name,
				ID:   kubecontainer.ContainerID{Type: "test", ID: fmt.Sprintf("c%d", i)},
			})
		}
		return runningPod
	}
	mirrorPod := func(pod *v1.Pod, nodeName string, nodeUID types.UID) *v1.Pod {
		copied := pod.DeepCopy()
		if copied.Annotations == nil {
			copied.Annotations = make(map[string]string)
		}
		copied.Annotations[kubetypes.ConfigMirrorAnnotationKey] = pod.Annotations[kubetypes.ConfigHashAnnotationKey]
		isTrue := true
		copied.OwnerReferences = append(copied.OwnerReferences, metav1.OwnerReference{
			APIVersion: v1.SchemeGroupVersion.String(),
			Kind:       "Node",
			Name:       nodeName,
			UID:        nodeUID,
			Controller: &isTrue,
		})
		return copied
	}

	tests := []struct {
		name                    string
		pods                    []*v1.Pod
		runtimePods             []*containertest.FakePod
		rejectedPods            []rejectedPod
		terminatingErr          error
		prepareWorker           func(t *testing.T, w *podWorkers, records map[types.UID][]syncPodRecord)
		wantWorker              func(t *testing.T, w *podWorkers, records map[types.UID][]syncPodRecord)
		wantWorkerAfterRetry    func(t *testing.T, w *podWorkers, records map[types.UID][]syncPodRecord)
		wantErr                 bool
		expectMetrics           map[string]string
		expectMetricsAfterRetry map[string]string
	}{
		{
			name:    "missing pod is requested for termination with short grace period",
			wantErr: false,
			runtimePods: []*containertest.FakePod{
				{
					Pod: runtimePod(staticPod()),
				},
			},
			wantWorker: func(t *testing.T, w *podWorkers, records map[types.UID][]syncPodRecord) {
				drainAllWorkers(w)
				uid := types.UID("1")
				// we expect runtime pods to be cleared from the status history as soon as they
				// reach completion
				if len(w.podSyncStatuses) != 0 {
					t.Fatalf("unexpected sync statuses: %#v", w.podSyncStatuses)
				}
				r, ok := records[uid]
				if !ok || len(r) != 1 || r[0].updateType != kubetypes.SyncPodKill || r[0].terminated || r[0].runningPod == nil || r[0].gracePeriod != nil {
					t.Fatalf("unexpected pod sync records: %#v", r)
				}
			},
			expectMetrics: map[string]string{
				metrics.OrphanedRuntimePodTotal.FQName(): `# HELP kubelet_orphaned_runtime_pods_total [ALPHA] Number of pods that have been detected in the container runtime without being already known to the pod worker. This typically indicates the kubelet was restarted while a pod was force deleted in the API or in the local configuration, which is unusual.
				# TYPE kubelet_orphaned_runtime_pods_total counter
				kubelet_orphaned_runtime_pods_total 1
				`,
				metrics.WorkingPodCount.FQName(): `# HELP kubelet_working_pods [ALPHA] Number of pods the kubelet is actually running, broken down by lifecycle phase, whether the pod is desired, orphaned, or runtime only (also orphaned), and whether the pod is static. An orphaned pod has been removed from local configuration or force deleted in the API and consumes resources that are not otherwise visible.
				# TYPE kubelet_working_pods gauge
				kubelet_working_pods{config="desired",lifecycle="sync",static=""} 0
				kubelet_working_pods{config="desired",lifecycle="sync",static="true"} 0
				kubelet_working_pods{config="desired",lifecycle="terminated",static=""} 0
				kubelet_working_pods{config="desired",lifecycle="terminated",static="true"} 0
				kubelet_working_pods{config="desired",lifecycle="terminating",static=""} 0
				kubelet_working_pods{config="desired",lifecycle="terminating",static="true"} 0
				kubelet_working_pods{config="orphan",lifecycle="sync",static=""} 0
				kubelet_working_pods{config="orphan",lifecycle="sync",static="true"} 0
				kubelet_working_pods{config="orphan",lifecycle="terminated",static=""} 0
				kubelet_working_pods{config="orphan",lifecycle="terminated",static="true"} 0
				kubelet_working_pods{config="orphan",lifecycle="terminating",static=""} 0
				kubelet_working_pods{config="orphan",lifecycle="terminating",static="true"} 0
				kubelet_working_pods{config="runtime_only",lifecycle="sync",static="unknown"} 0
				kubelet_working_pods{config="runtime_only",lifecycle="terminated",static="unknown"} 0
				kubelet_working_pods{config="runtime_only",lifecycle="terminating",static="unknown"} 1
				`,
			},
		},
		{
			name:    "terminating pod that errored and is not in config is notified by the cleanup",
			wantErr: false,
			runtimePods: []*containertest.FakePod{
				{
					Pod: runtimePod(simplePod()),
				},
			},
			terminatingErr: errors.New("unable to terminate"),
			prepareWorker: func(t *testing.T, w *podWorkers, records map[types.UID][]syncPodRecord) {
				// send a create
				pod := simplePod()
				w.UpdatePod(tCtx, UpdatePodOptions{
					UpdateType: kubetypes.SyncPodCreate,
					StartTime:  time.Unix(1, 0).UTC(),
					Pod:        pod,
				})
				drainAllWorkers(w)

				// send a delete update
				two := int64(2)
				deleted := metav1.NewTime(time.Unix(2, 0).UTC())
				updatedPod := &v1.Pod{
					ObjectMeta: metav1.ObjectMeta{
						Name:                       "pod1",
						Namespace:                  "ns1",
						UID:                        types.UID("1"),
						DeletionGracePeriodSeconds: &two,
						DeletionTimestamp:          &deleted,
					},
					Spec: v1.PodSpec{
						TerminationGracePeriodSeconds: &two,
						Containers: []v1.Container{
							{Name: "container-1"},
						},
					},
				}
				w.UpdatePod(tCtx, UpdatePodOptions{
					UpdateType: kubetypes.SyncPodKill,
					StartTime:  time.Unix(3, 0).UTC(),
					Pod:        updatedPod,
				})
				drainAllWorkers(w)
				r, ok := records[updatedPod.UID]
				if !ok || len(r) != 2 || r[1].gracePeriod == nil || *r[1].gracePeriod != 2 {
					t.Fatalf("unexpected records: %#v", records)
				}
				// pod worker thinks pod1 exists, but the kubelet will not have it in the pod manager
			},
			wantWorker: func(t *testing.T, w *podWorkers, records map[types.UID][]syncPodRecord) {
				uid := types.UID("1")
				if len(w.podSyncStatuses) != 1 {
					t.Fatalf("unexpected sync statuses: %#v", w.podSyncStatuses)
				}
				s, ok := w.podSyncStatuses[uid]
				if !ok || !s.IsTerminationRequested() || !s.IsTerminationStarted() || s.IsFinished() || s.IsWorking() || !s.IsDeleted() {
					t.Fatalf("unexpected requested pod termination: %#v", s)
				}
				// expect we get a pod sync record for kill that should have the same grace period as before (2), but no
				// running pod because the SyncKnownPods method killed it
				if actual, expected := records[uid], []syncPodRecord{
					{name: "pod1", updateType: kubetypes.SyncPodCreate},
					{name: "pod1", updateType: kubetypes.SyncPodKill, gracePeriod: &two},
					{name: "pod1", updateType: kubetypes.SyncPodKill, gracePeriod: &two},
				}; !reflect.DeepEqual(expected, actual) {
					t.Fatalf("unexpected pod sync records: %s", cmp.Diff(expected, actual, cmp.AllowUnexported(syncPodRecord{})))
				}
			},
			expectMetrics: map[string]string{
				metrics.DesiredPodCount.FQName(): `# HELP kubelet_desired_pods [ALPHA] The number of pods the kubelet is being instructed to run. static is true if the pod is not from the apiserver.
				# TYPE kubelet_desired_pods gauge
				kubelet_desired_pods{static=""} 0
				kubelet_desired_pods{static="true"} 0
				`,
				metrics.ActivePodCount.FQName(): `# HELP kubelet_active_pods [ALPHA] The number of pods the kubelet considers active and which are being considered when admitting new pods. static is true if the pod is not from the apiserver.
				# TYPE kubelet_active_pods gauge
				kubelet_active_pods{static=""} 0
				kubelet_active_pods{static="true"} 0
				`,
				metrics.OrphanedRuntimePodTotal.FQName(): `# HELP kubelet_orphaned_runtime_pods_total [ALPHA] Number of pods that have been detected in the container runtime without being already known to the pod worker. This typically indicates the kubelet was restarted while a pod was force deleted in the API or in the local configuration, which is unusual.
				# TYPE kubelet_orphaned_runtime_pods_total counter
				kubelet_orphaned_runtime_pods_total 0
				`,
				metrics.WorkingPodCount.FQName(): `# HELP kubelet_working_pods [ALPHA] Number of pods the kubelet is actually running, broken down by lifecycle phase, whether the pod is desired, orphaned, or runtime only (also orphaned), and whether the pod is static. An orphaned pod has been removed from local configuration or force deleted in the API and consumes resources that are not otherwise visible.
				# TYPE kubelet_working_pods gauge
				kubelet_working_pods{config="desired",lifecycle="sync",static=""} 0
				kubelet_working_pods{config="desired",lifecycle="sync",static="true"} 0
				kubelet_working_pods{config="desired",lifecycle="terminated",static=""} 0
				kubelet_working_pods{config="desired",lifecycle="terminated",static="true"} 0
				kubelet_working_pods{config="desired",lifecycle="terminating",static=""} 0
				kubelet_working_pods{config="desired",lifecycle="terminating",static="true"} 0
				kubelet_working_pods{config="orphan",lifecycle="sync",static=""} 0
				kubelet_working_pods{config="orphan",lifecycle="sync",static="true"} 0
				kubelet_working_pods{config="orphan",lifecycle="terminated",static=""} 0
				kubelet_working_pods{config="orphan",lifecycle="terminated",static="true"} 0
				kubelet_working_pods{config="orphan",lifecycle="terminating",static=""} 1
				kubelet_working_pods{config="orphan",lifecycle="terminating",static="true"} 0
				kubelet_working_pods{config="runtime_only",lifecycle="sync",static="unknown"} 0
				kubelet_working_pods{config="runtime_only",lifecycle="terminated",static="unknown"} 0
				kubelet_working_pods{config="runtime_only",lifecycle="terminating",static="unknown"} 0
				`,
			},
			wantWorkerAfterRetry: func(t *testing.T, w *podWorkers, records map[types.UID][]syncPodRecord) {
				uid := types.UID("1")
				if len(w.podSyncStatuses) != 1 {
					t.Fatalf("unexpected sync statuses: %#v", w.podSyncStatuses)
				}
				s, ok := w.podSyncStatuses[uid]
				if !ok || !s.IsTerminationRequested() || !s.IsTerminationStarted() || !s.IsFinished() || s.IsWorking() || !s.IsDeleted() {
					t.Fatalf("unexpected requested pod termination: %#v", s)
				}
				// expect we get a pod sync record for kill that should have the same grace period as before (2), but no
				// running pod because the SyncKnownPods method killed it
				if actual, expected := records[uid], []syncPodRecord{
					{name: "pod1", updateType: kubetypes.SyncPodCreate},
					{name: "pod1", updateType: kubetypes.SyncPodKill, gracePeriod: &two},
					{name: "pod1", updateType: kubetypes.SyncPodKill, gracePeriod: &two},
					// after the second attempt
					{name: "pod1", updateType: kubetypes.SyncPodKill, gracePeriod: &two},
					// from termination
					{name: "pod1", terminated: true},
				}; !reflect.DeepEqual(expected, actual) {
					t.Fatalf("unexpected pod sync records: %s", cmp.Diff(expected, actual, cmp.AllowUnexported(syncPodRecord{})))
				}
			},
		},
		{
			name:    "terminating pod that errored and is not in config or worker is force killed by the cleanup",
			wantErr: false,
			runtimePods: []*containertest.FakePod{
				{
					Pod: runtimePod(simplePod()),
				},
			},
			terminatingErr: errors.New("unable to terminate"),
			wantWorker: func(t *testing.T, w *podWorkers, records map[types.UID][]syncPodRecord) {
				uid := types.UID("1")
				if len(w.podSyncStatuses) != 1 {
					t.Fatalf("unexpected sync statuses: %#v", w.podSyncStatuses)
				}
				s, ok := w.podSyncStatuses[uid]
				if !ok || !s.IsTerminationRequested() || !s.IsTerminationStarted() || s.IsFinished() || s.IsWorking() || !s.IsDeleted() {
					t.Fatalf("unexpected requested pod termination: %#v", s)
				}

				// ensure that we recorded the appropriate state for replays
				expectedRunningPod := runtimePod(simplePod())
				if actual, expected := s.activeUpdate, (&UpdatePodOptions{
					RunningPod:     expectedRunningPod,
					KillPodOptions: &KillPodOptions{PodTerminationGracePeriodSecondsOverride: &one},
				}); !reflect.DeepEqual(expected, actual) {
					t.Fatalf("unexpected pod activeUpdate: %s", cmp.Diff(expected, actual))
				}

				// expect that a pod the pod worker does not recognize is force killed with grace period 1
				if actual, expected := records[uid], []syncPodRecord{
					{name: "pod1", updateType: kubetypes.SyncPodKill, runningPod: expectedRunningPod},
				}; !reflect.DeepEqual(expected, actual) {
					t.Fatalf("unexpected pod sync records: %s", cmp.Diff(expected, actual, cmp.AllowUnexported(syncPodRecord{})))
				}
			},
			wantWorkerAfterRetry: func(t *testing.T, w *podWorkers, records map[types.UID][]syncPodRecord) {
				uid := types.UID("1")
				if len(w.podSyncStatuses) != 0 {
					t.Fatalf("unexpected sync statuses: %#v", w.podSyncStatuses)
				}

				// expect that a pod the pod worker does not recognize is force killed with grace period 1
				expectedRunningPod := runtimePod(simplePod())
				if actual, expected := records[uid], []syncPodRecord{
					// first attempt, did not succeed
					{name: "pod1", updateType: kubetypes.SyncPodKill, runningPod: expectedRunningPod},
					// second attempt, should succeed
					{name: "pod1", updateType: kubetypes.SyncPodKill, runningPod: expectedRunningPod},
					// because this is a runtime pod, we don't have enough info to invoke syncTerminatedPod and so
					// we exit after the retry succeeds
				}; !reflect.DeepEqual(expected, actual) {
					t.Fatalf("unexpected pod sync records: %s", cmp.Diff(expected, actual, cmp.AllowUnexported(syncPodRecord{})))
				}
			},
		},
		{
			name:    "pod is added to worker by sync method",
			wantErr: false,
			pods: []*v1.Pod{
				simplePod(),
			},
			wantWorker: func(t *testing.T, w *podWorkers, records map[types.UID][]syncPodRecord) {
				uid := types.UID("1")
				if len(w.podSyncStatuses) != 1 {
					t.Fatalf("unexpected sync statuses: %#v", w.podSyncStatuses)
				}
				s, ok := w.podSyncStatuses[uid]
				if !ok || s.IsTerminationRequested() || s.IsTerminationStarted() || s.IsFinished() || s.IsWorking() || s.IsDeleted() {
					t.Fatalf("unexpected requested pod termination: %#v", s)
				}

				// pod was synced once
				if actual, expected := records[uid], []syncPodRecord{
					{name: "pod1", updateType: kubetypes.SyncPodCreate},
				}; !reflect.DeepEqual(expected, actual) {
					t.Fatalf("unexpected pod sync records: %s", cmp.Diff(expected, actual, cmp.AllowUnexported(syncPodRecord{})))
				}
			},
			expectMetrics: map[string]string{
				metrics.DesiredPodCount.FQName(): `# HELP kubelet_desired_pods [ALPHA] The number of pods the kubelet is being instructed to run. static is true if the pod is not from the apiserver.
				# TYPE kubelet_desired_pods gauge
				kubelet_desired_pods{static=""} 1
				kubelet_desired_pods{static="true"} 0
				`,
				metrics.ActivePodCount.FQName(): `# HELP kubelet_active_pods [ALPHA] The number of pods the kubelet considers active and which are being considered when admitting new pods. static is true if the pod is not from the apiserver.
				# TYPE kubelet_active_pods gauge
				kubelet_active_pods{static=""} 1
				kubelet_active_pods{static="true"} 0
				`,
				metrics.OrphanedRuntimePodTotal.FQName(): `# HELP kubelet_orphaned_runtime_pods_total [ALPHA] Number of pods that have been detected in the container runtime without being already known to the pod worker. This typically indicates the kubelet was restarted while a pod was force deleted in the API or in the local configuration, which is unusual.
				# TYPE kubelet_orphaned_runtime_pods_total counter
				kubelet_orphaned_runtime_pods_total 0
				`,
				// Note that this test simulates a net-new pod being discovered during HandlePodCleanups that was not
				// delivered to the pod worker via HandlePodAdditions - there is no *known* scenario that can happen, but
				// we want to capture it in the metric. The more likely scenario is that a static pod with a predefined
				// UID is updated, which causes pod config to deliver DELETE -> ADD while the old pod is still shutting
				// down and the pod worker to ignore the ADD. The HandlePodCleanups method then is responsible for syncing
				// that pod to the pod worker so that it restarts.
				metrics.RestartedPodTotal.FQName(): `# HELP kubelet_restarted_pods_total [ALPHA] Number of pods that have been restarted because they were deleted and recreated with the same UID while the kubelet was watching them (common for static pods, extremely uncommon for API pods)
				# TYPE kubelet_restarted_pods_total counter
				kubelet_restarted_pods_total{static=""} 1
				kubelet_restarted_pods_total{static="true"} 0
				`,
				metrics.WorkingPodCount.FQName(): `# HELP kubelet_working_pods [ALPHA] Number of pods the kubelet is actually running, broken down by lifecycle phase, whether the pod is desired, orphaned, or runtime only (also orphaned), and whether the pod is static. An orphaned pod has been removed from local configuration or force deleted in the API and consumes resources that are not otherwise visible.
				# TYPE kubelet_working_pods gauge
				kubelet_working_pods{config="desired",lifecycle="sync",static=""} 1
				kubelet_working_pods{config="desired",lifecycle="sync",static="true"} 0
				kubelet_working_pods{config="desired",lifecycle="terminated",static=""} 0
				kubelet_working_pods{config="desired",lifecycle="terminated",static="true"} 0
				kubelet_working_pods{config="desired",lifecycle="terminating",static=""} 0
				kubelet_working_pods{config="desired",lifecycle="terminating",static="true"} 0
				kubelet_working_pods{config="orphan",lifecycle="sync",static=""} 0
				kubelet_working_pods{config="orphan",lifecycle="sync",static="true"} 0
				kubelet_working_pods{config="orphan",lifecycle="terminated",static=""} 0
				kubelet_working_pods{config="orphan",lifecycle="terminated",static="true"} 0
				kubelet_working_pods{config="orphan",lifecycle="terminating",static=""} 0
				kubelet_working_pods{config="orphan",lifecycle="terminating",static="true"} 0
				kubelet_working_pods{config="runtime_only",lifecycle="sync",static="unknown"} 0
				kubelet_working_pods{config="runtime_only",lifecycle="terminated",static="unknown"} 0
				kubelet_working_pods{config="runtime_only",lifecycle="terminating",static="unknown"} 0
				`,
			},
		},
		{
			name:    "pod is not added to worker by sync method because it is in a terminal phase",
			wantErr: false,
			pods: []*v1.Pod{
				withPhase(simplePod(), v1.PodFailed),
			},
			wantWorker: func(t *testing.T, w *podWorkers, records map[types.UID][]syncPodRecord) {
				uid := types.UID("1")
				if len(w.podSyncStatuses) != 0 {
					t.Fatalf("unexpected sync statuses: %#v", w.podSyncStatuses)
				}
				// no pod sync record was delivered
				if actual, expected := records[uid], []syncPodRecord(nil); !reflect.DeepEqual(expected, actual) {
					t.Fatalf("unexpected pod sync records: %s", cmp.Diff(expected, actual, cmp.AllowUnexported(syncPodRecord{})))
				}
			},
			expectMetrics: map[string]string{
				metrics.DesiredPodCount.FQName(): `# HELP kubelet_desired_pods [ALPHA] The number of pods the kubelet is being instructed to run. static is true if the pod is not from the apiserver.
				# TYPE kubelet_desired_pods gauge
				kubelet_desired_pods{static=""} 1
				kubelet_desired_pods{static="true"} 0
				`,
				metrics.ActivePodCount.FQName(): `# HELP kubelet_active_pods [ALPHA] The number of pods the kubelet considers active and which are being considered when admitting new pods. static is true if the pod is not from the apiserver.
				# TYPE kubelet_active_pods gauge
				kubelet_active_pods{static=""} 0
				kubelet_active_pods{static="true"} 0
				`,
				metrics.OrphanedRuntimePodTotal.FQName(): `# HELP kubelet_orphaned_runtime_pods_total [ALPHA] Number of pods that have been detected in the container runtime without being already known to the pod worker. This typically indicates the kubelet was restarted while a pod was force deleted in the API or in the local configuration, which is unusual.
				# TYPE kubelet_orphaned_runtime_pods_total counter
				kubelet_orphaned_runtime_pods_total 0
				`,
				// Note that this test simulates a net-new pod being discovered during HandlePodCleanups that was not
				// delivered to the pod worker via HandlePodAdditions - there is no *known* scenario that can happen, but
				// we want to capture it in the metric. The more likely scenario is that a static pod with a predefined
				// UID is updated, which causes pod config to deliver DELETE -> ADD while the old pod is still shutting
				// down and the pod worker to ignore the ADD. The HandlePodCleanups method then is responsible for syncing
				// that pod to the pod worker so that it restarts.
				metrics.RestartedPodTotal.FQName(): `# HELP kubelet_restarted_pods_total [ALPHA] Number of pods that have been restarted because they were deleted and recreated with the same UID while the kubelet was watching them (common for static pods, extremely uncommon for API pods)
				# TYPE kubelet_restarted_pods_total counter
				kubelet_restarted_pods_total{static=""} 0
				kubelet_restarted_pods_total{static="true"} 0
				`,
				metrics.WorkingPodCount.FQName(): `# HELP kubelet_working_pods [ALPHA] Number of pods the kubelet is actually running, broken down by lifecycle phase, whether the pod is desired, orphaned, or runtime only (also orphaned), and whether the pod is static. An orphaned pod has been removed from local configuration or force deleted in the API and consumes resources that are not otherwise visible.
				# TYPE kubelet_working_pods gauge
				kubelet_working_pods{config="desired",lifecycle="sync",static=""} 0
				kubelet_working_pods{config="desired",lifecycle="sync",static="true"} 0
				kubelet_working_pods{config="desired",lifecycle="terminated",static=""} 0
				kubelet_working_pods{config="desired",lifecycle="terminated",static="true"} 0
				kubelet_working_pods{config="desired",lifecycle="terminating",static=""} 0
				kubelet_working_pods{config="desired",lifecycle="terminating",static="true"} 0
				kubelet_working_pods{config="orphan",lifecycle="sync",static=""} 0
				kubelet_working_pods{config="orphan",lifecycle="sync",static="true"} 0
				kubelet_working_pods{config="orphan",lifecycle="terminated",static=""} 0
				kubelet_working_pods{config="orphan",lifecycle="terminated",static="true"} 0
				kubelet_working_pods{config="orphan",lifecycle="terminating",static=""} 0
				kubelet_working_pods{config="orphan",lifecycle="terminating",static="true"} 0
				kubelet_working_pods{config="runtime_only",lifecycle="sync",static="unknown"} 0
				kubelet_working_pods{config="runtime_only",lifecycle="terminated",static="unknown"} 0
				kubelet_working_pods{config="runtime_only",lifecycle="terminating",static="unknown"} 0
				`,
			},
		},
		{
			name:    "pod is not added to worker by sync method because it has been rejected",
			wantErr: false,
			pods: []*v1.Pod{
				simplePod(),
			},
			rejectedPods: []rejectedPod{
				{uid: "1", reason: "Test", message: "rejected"},
			},
			wantWorker: func(t *testing.T, w *podWorkers, records map[types.UID][]syncPodRecord) {
				uid := types.UID("1")
				if len(w.podSyncStatuses) != 0 {
					t.Fatalf("unexpected sync statuses: %#v", w.podSyncStatuses)
				}
				// no pod sync record was delivered
				if actual, expected := records[uid], []syncPodRecord(nil); !reflect.DeepEqual(expected, actual) {
					t.Fatalf("unexpected pod sync records: %s", cmp.Diff(expected, actual, cmp.AllowUnexported(syncPodRecord{})))
				}
			},
			expectMetrics: map[string]string{
				metrics.DesiredPodCount.FQName(): `# HELP kubelet_desired_pods [ALPHA] The number of pods the kubelet is being instructed to run. static is true if the pod is not from the apiserver.
				# TYPE kubelet_desired_pods gauge
				kubelet_desired_pods{static=""} 1
				kubelet_desired_pods{static="true"} 0
				`,
				metrics.ActivePodCount.FQName(): `# HELP kubelet_active_pods [ALPHA] The number of pods the kubelet considers active and which are being considered when admitting new pods. static is true if the pod is not from the apiserver.
				# TYPE kubelet_active_pods gauge
				kubelet_active_pods{static=""} 0
				kubelet_active_pods{static="true"} 0
				`,
				metrics.OrphanedRuntimePodTotal.FQName(): `# HELP kubelet_orphaned_runtime_pods_total [ALPHA] Number of pods that have been detected in the container runtime without being already known to the pod worker. This typically indicates the kubelet was restarted while a pod was force deleted in the API or in the local configuration, which is unusual.
				# TYPE kubelet_orphaned_runtime_pods_total counter
				kubelet_orphaned_runtime_pods_total 0
				`,
				// Note that this test simulates a net-new pod being discovered during HandlePodCleanups that was not
				// delivered to the pod worker via HandlePodAdditions - there is no *known* scenario that can happen, but
				// we want to capture it in the metric. The more likely scenario is that a static pod with a predefined
				// UID is updated, which causes pod config to deliver DELETE -> ADD while the old pod is still shutting
				// down and the pod worker to ignore the ADD. The HandlePodCleanups method then is responsible for syncing
				// that pod to the pod worker so that it restarts.
				metrics.RestartedPodTotal.FQName(): `# HELP kubelet_restarted_pods_total [ALPHA] Number of pods that have been restarted because they were deleted and recreated with the same UID while the kubelet was watching them (common for static pods, extremely uncommon for API pods)
				# TYPE kubelet_restarted_pods_total counter
				kubelet_restarted_pods_total{static=""} 0
				kubelet_restarted_pods_total{static="true"} 0
				`,
				metrics.WorkingPodCount.FQName(): `# HELP kubelet_working_pods [ALPHA] Number of pods the kubelet is actually running, broken down by lifecycle phase, whether the pod is desired, orphaned, or runtime only (also orphaned), and whether the pod is static. An orphaned pod has been removed from local configuration or force deleted in the API and consumes resources that are not otherwise visible.
				# TYPE kubelet_working_pods gauge
				kubelet_working_pods{config="desired",lifecycle="sync",static=""} 0
				kubelet_working_pods{config="desired",lifecycle="sync",static="true"} 0
				kubelet_working_pods{config="desired",lifecycle="terminated",static=""} 0
				kubelet_working_pods{config="desired",lifecycle="terminated",static="true"} 0
				kubelet_working_pods{config="desired",lifecycle="terminating",static=""} 0
				kubelet_working_pods{config="desired",lifecycle="terminating",static="true"} 0
				kubelet_working_pods{config="orphan",lifecycle="sync",static=""} 0
				kubelet_working_pods{config="orphan",lifecycle="sync",static="true"} 0
				kubelet_working_pods{config="orphan",lifecycle="terminated",static=""} 0
				kubelet_working_pods{config="orphan",lifecycle="terminated",static="true"} 0
				kubelet_working_pods{config="orphan",lifecycle="terminating",static=""} 0
				kubelet_working_pods{config="orphan",lifecycle="terminating",static="true"} 0
				kubelet_working_pods{config="runtime_only",lifecycle="sync",static="unknown"} 0
				kubelet_working_pods{config="runtime_only",lifecycle="terminated",static="unknown"} 0
				kubelet_working_pods{config="runtime_only",lifecycle="terminating",static="unknown"} 0
				`,
			},
		},
		{
			name:    "terminating pod that is known to the config gets no update during pod cleanup",
			wantErr: false,
			pods: []*v1.Pod{
				{
					ObjectMeta: metav1.ObjectMeta{
						Name:                       "pod1",
						Namespace:                  "ns1",
						UID:                        types.UID("1"),
						DeletionGracePeriodSeconds: &two,
						DeletionTimestamp:          &deleted,
					},
					Spec: v1.PodSpec{
						TerminationGracePeriodSeconds: &two,
						Containers: []v1.Container{
							{Name: "container-1"},
						},
					},
				},
			},
			runtimePods: []*containertest.FakePod{
				{
					Pod: runtimePod(simplePod()),
				},
			},
			terminatingErr: errors.New("unable to terminate"),
			prepareWorker: func(t *testing.T, w *podWorkers, records map[types.UID][]syncPodRecord) {
				// send a create
				pod := &v1.Pod{
					ObjectMeta: metav1.ObjectMeta{Name: "pod1", Namespace: "ns1", UID: types.UID("1")},
					Spec: v1.PodSpec{
						Containers: []v1.Container{
							{Name: "container-1"},
						},
					},
				}
				w.UpdatePod(tCtx, UpdatePodOptions{
					UpdateType: kubetypes.SyncPodCreate,
					StartTime:  time.Unix(1, 0).UTC(),
					Pod:        pod,
				})
				drainAllWorkers(w)

				// send a delete update
				updatedPod := &v1.Pod{
					ObjectMeta: metav1.ObjectMeta{
						Name:                       "pod1",
						Namespace:                  "ns1",
						UID:                        types.UID("1"),
						DeletionGracePeriodSeconds: &two,
						DeletionTimestamp:          &deleted,
					},
					Spec: v1.PodSpec{
						TerminationGracePeriodSeconds: &two,
						Containers: []v1.Container{
							{Name: "container-1"},
						},
					},
				}
				w.UpdatePod(tCtx, UpdatePodOptions{
					UpdateType: kubetypes.SyncPodKill,
					StartTime:  time.Unix(3, 0).UTC(),
					Pod:        updatedPod,
				})
				drainAllWorkers(w)

				// pod worker thinks pod1 is terminated and pod1 visible to config
				if actual, expected := records[updatedPod.UID], []syncPodRecord{
					{name: "pod1", updateType: kubetypes.SyncPodCreate},
					{name: "pod1", updateType: kubetypes.SyncPodKill, gracePeriod: &two},
				}; !reflect.DeepEqual(expected, actual) {
					t.Fatalf("unexpected pod sync records: %s", cmp.Diff(expected, actual, cmp.AllowUnexported(syncPodRecord{})))
				}
			},
			wantWorker: func(t *testing.T, w *podWorkers, records map[types.UID][]syncPodRecord) {
				uid := types.UID("1")
				if len(w.podSyncStatuses) != 1 {
					t.Fatalf("unexpected sync statuses: %#v", w.podSyncStatuses)
				}
				s, ok := w.podSyncStatuses[uid]
				if !ok || !s.IsTerminationRequested() || !s.IsTerminationStarted() || s.IsFinished() || s.IsWorking() || !s.IsDeleted() {
					t.Fatalf("unexpected requested pod termination: %#v", s)
				}

				// no pod sync record was delivered
				if actual, expected := records[uid], []syncPodRecord{
					{name: "pod1", updateType: kubetypes.SyncPodCreate},
					{name: "pod1", updateType: kubetypes.SyncPodKill, gracePeriod: &two},
				}; !reflect.DeepEqual(expected, actual) {
					t.Fatalf("unexpected pod sync records: %s", cmp.Diff(expected, actual, cmp.AllowUnexported(syncPodRecord{})))
				}
			},
		},
		{
			name:    "pod that could not start and is not in config is force terminated during pod cleanup",
			wantErr: false,
			runtimePods: []*containertest.FakePod{
				{
					Pod: runtimePod(simplePod()),
				},
			},
			terminatingErr: errors.New("unable to terminate"),
			prepareWorker: func(t *testing.T, w *podWorkers, records map[types.UID][]syncPodRecord) {
				// send a create of a static pod
				pod := staticPod()
				// block startup of the static pod due to full name collision
				w.startedStaticPodsByFullname[kubecontainer.GetPodFullName(pod)] = types.UID("2")

				w.UpdatePod(tCtx, UpdatePodOptions{
					UpdateType: kubetypes.SyncPodCreate,
					StartTime:  time.Unix(1, 0).UTC(),
					Pod:        pod,
				})
				drainAllWorkers(w)

				if _, ok := records[pod.UID]; ok {
					t.Fatalf("unexpected records: %#v", records)
				}
				// pod worker is unaware of pod1 yet, and the kubelet will not have it in the pod manager
			},
			wantWorker: func(t *testing.T, w *podWorkers, records map[types.UID][]syncPodRecord) {
				// the pod is not started and is cleaned, but the runtime state causes us to reenter
				// and perform a direct termination (we never observed the pod as being started by
				// us, and so it is safe to completely tear down)
				uid := types.UID("1")
				if len(w.podSyncStatuses) != 1 {
					t.Fatalf("unexpected sync statuses: %#v", w.podSyncStatuses)
				}

				s, ok := w.podSyncStatuses[uid]
				if !ok || !s.IsTerminationRequested() || !s.IsTerminationStarted() || s.IsFinished() || s.IsWorking() || !s.IsDeleted() {
					t.Errorf("unexpected requested pod termination: %#v", s)
				}

				// ensure that we recorded the appropriate state for replays
				expectedRunningPod := runtimePod(simplePod())
				if actual, expected := s.activeUpdate, (&UpdatePodOptions{
					RunningPod:     expectedRunningPod,
					KillPodOptions: &KillPodOptions{PodTerminationGracePeriodSecondsOverride: &one},
				}); !reflect.DeepEqual(expected, actual) {
					t.Fatalf("unexpected pod activeUpdate: %s", cmp.Diff(expected, actual))
				}

				// sync is never invoked
				if actual, expected := records[uid], []syncPodRecord{
					{name: "pod1", updateType: kubetypes.SyncPodKill, runningPod: expectedRunningPod},
					// this pod is detected as an orphaned running pod and will exit
				}; !reflect.DeepEqual(expected, actual) {
					t.Fatalf("unexpected pod sync records: %s", cmp.Diff(expected, actual, cmp.AllowUnexported(syncPodRecord{})))
				}
			},
			wantWorkerAfterRetry: func(t *testing.T, w *podWorkers, records map[types.UID][]syncPodRecord) {
				uid := types.UID("1")
				if len(w.podSyncStatuses) != 0 {
					t.Fatalf("unexpected sync statuses: %#v", w.podSyncStatuses)
				}

				// expect we get a pod sync record for kill that should have the default grace period
				expectedRunningPod := runtimePod(simplePod())
				if actual, expected := records[uid], []syncPodRecord{
					// first attempt, syncTerminatingPod failed with an error
					{name: "pod1", updateType: kubetypes.SyncPodKill, runningPod: expectedRunningPod},
					// second attempt
					{name: "pod1", updateType: kubetypes.SyncPodKill, runningPod: expectedRunningPod},
				}; !reflect.DeepEqual(expected, actual) {
					t.Fatalf("unexpected pod sync records: %s", cmp.Diff(expected, actual, cmp.AllowUnexported(syncPodRecord{})))
				}
			},
		},
		{
			name:    "pod that could not start still has a pending update and is tracked in metrics",
			wantErr: false,
			pods: []*v1.Pod{
				staticPod(),
			},
			prepareWorker: func(t *testing.T, w *podWorkers, records map[types.UID][]syncPodRecord) {
				// send a create of a static pod
				pod := staticPod()
				// block startup of the static pod due to full name collision
				w.startedStaticPodsByFullname[kubecontainer.GetPodFullName(pod)] = types.UID("2")

				w.UpdatePod(tCtx, UpdatePodOptions{
					UpdateType: kubetypes.SyncPodCreate,
					StartTime:  time.Unix(1, 0).UTC(),
					Pod:        pod,
				})
				drainAllWorkers(w)

				if _, ok := records[pod.UID]; ok {
					t.Fatalf("unexpected records: %#v", records)
				}
				// pod worker is unaware of pod1 yet
			},
			wantWorker: func(t *testing.T, w *podWorkers, records map[types.UID][]syncPodRecord) {
				uid := types.UID("1")
				if len(w.podSyncStatuses) != 1 {
					t.Fatalf("unexpected sync statuses: %#v", w.podSyncStatuses)
				}
				s, ok := w.podSyncStatuses[uid]
				if !ok || s.IsTerminationRequested() || s.IsTerminationStarted() || s.IsFinished() || s.IsWorking() || s.IsDeleted() || s.restartRequested || s.activeUpdate != nil || s.pendingUpdate == nil {
					t.Errorf("unexpected requested pod termination: %#v", s)
				}

				// expect that no sync calls are made, since the pod doesn't ever start
				if actual, expected := records[uid], []syncPodRecord(nil); !reflect.DeepEqual(expected, actual) {
					t.Fatalf("unexpected pod sync records: %s", cmp.Diff(expected, actual, cmp.AllowUnexported(syncPodRecord{})))
				}
			},
			expectMetrics: map[string]string{
				metrics.DesiredPodCount.FQName(): `# HELP kubelet_desired_pods [ALPHA] The number of pods the kubelet is being instructed to run. static is true if the pod is not from the apiserver.
				# TYPE kubelet_desired_pods gauge
				kubelet_desired_pods{static=""} 0
				kubelet_desired_pods{static="true"} 1
				`,
				metrics.WorkingPodCount.FQName(): `# HELP kubelet_working_pods [ALPHA] Number of pods the kubelet is actually running, broken down by lifecycle phase, whether the pod is desired, orphaned, or runtime only (also orphaned), and whether the pod is static. An orphaned pod has been removed from local configuration or force deleted in the API and consumes resources that are not otherwise visible.
				# TYPE kubelet_working_pods gauge
				kubelet_working_pods{config="desired",lifecycle="sync",static=""} 0
				kubelet_working_pods{config="desired",lifecycle="sync",static="true"} 1
				kubelet_working_pods{config="desired",lifecycle="terminated",static=""} 0
				kubelet_working_pods{config="desired",lifecycle="terminated",static="true"} 0
				kubelet_working_pods{config="desired",lifecycle="terminating",static=""} 0
				kubelet_working_pods{config="desired",lifecycle="terminating",static="true"} 0
				kubelet_working_pods{config="orphan",lifecycle="sync",static=""} 0
				kubelet_working_pods{config="orphan",lifecycle="sync",static="true"} 0
				kubelet_working_pods{config="orphan",lifecycle="terminated",static=""} 0
				kubelet_working_pods{config="orphan",lifecycle="terminated",static="true"} 0
				kubelet_working_pods{config="orphan",lifecycle="terminating",static=""} 0
				kubelet_working_pods{config="orphan",lifecycle="terminating",static="true"} 0
				kubelet_working_pods{config="runtime_only",lifecycle="sync",static="unknown"} 0
				kubelet_working_pods{config="runtime_only",lifecycle="terminated",static="unknown"} 0
				kubelet_working_pods{config="runtime_only",lifecycle="terminating",static="unknown"} 0
				`,
			},
		},
		{
			name:           "pod that could not start and is not in config is force terminated without runtime during pod cleanup",
			wantErr:        false,
			terminatingErr: errors.New("unable to terminate"),
			prepareWorker: func(t *testing.T, w *podWorkers, records map[types.UID][]syncPodRecord) {
				// send a create of a static pod
				pod := staticPod()
				// block startup of the static pod due to full name collision
				w.startedStaticPodsByFullname[kubecontainer.GetPodFullName(pod)] = types.UID("2")

				w.UpdatePod(tCtx, UpdatePodOptions{
					UpdateType: kubetypes.SyncPodCreate,
					StartTime:  time.Unix(1, 0).UTC(),
					Pod:        pod,
				})
				drainAllWorkers(w)

				if _, ok := records[pod.UID]; ok {
					t.Fatalf("unexpected records: %#v", records)
				}
				// pod worker is unaware of pod1 yet, and the kubelet will not have it in the pod manager
			},
			wantWorker: func(t *testing.T, w *podWorkers, records map[types.UID][]syncPodRecord) {
				uid := types.UID("1")
				if len(w.podSyncStatuses) != 0 {
					t.Fatalf("unexpected sync statuses: %#v", w.podSyncStatuses)
				}

				// expect that no sync calls are made, since the pod doesn't ever start
				if actual, expected := records[uid], []syncPodRecord(nil); !reflect.DeepEqual(expected, actual) {
					t.Fatalf("unexpected pod sync records: %s", cmp.Diff(expected, actual, cmp.AllowUnexported(syncPodRecord{})))
				}
			},
		},
		{
			name:    "pod that is terminating is recreated by config with the same UID",
			wantErr: false,
			pods: []*v1.Pod{
				func() *v1.Pod {
					pod := staticPod()
					pod.Annotations["version"] = "2"
					return pod
				}(),
			},

			runtimePods: []*containertest.FakePod{
				{
					Pod: runtimePod(staticPod()),
				},
			},
			terminatingErr: errors.New("unable to terminate"),
			prepareWorker: func(t *testing.T, w *podWorkers, records map[types.UID][]syncPodRecord) {
				// send a create of a static pod
				pod := staticPod()

				w.UpdatePod(tCtx, UpdatePodOptions{
					UpdateType: kubetypes.SyncPodCreate,
					StartTime:  time.Unix(1, 0).UTC(),
					Pod:        pod,
				})
				drainAllWorkers(w)

				// terminate the pod (which won't complete) and then deliver a recreate by that same UID
				w.UpdatePod(tCtx, UpdatePodOptions{
					UpdateType: kubetypes.SyncPodKill,
					StartTime:  time.Unix(2, 0).UTC(),
					Pod:        pod,
				})
				pod = staticPod()
				pod.Annotations["version"] = "2"
				w.UpdatePod(tCtx, UpdatePodOptions{
					UpdateType: kubetypes.SyncPodCreate,
					StartTime:  time.Unix(3, 0).UTC(),
					Pod:        pod,
				})
				drainAllWorkers(w)

				// expect we get a pod sync record for kill that should have the default grace period
				if actual, expected := records[pod.UID], []syncPodRecord{
					{name: "pod1", updateType: kubetypes.SyncPodCreate},
					{name: "pod1", updateType: kubetypes.SyncPodKill, gracePeriod: &one},
				}; !reflect.DeepEqual(expected, actual) {
					t.Fatalf("unexpected pod sync records: %s", cmp.Diff(expected, actual, cmp.AllowUnexported(syncPodRecord{})))
				}
				// pod worker is aware of pod1, but the kubelet will not have it in the pod manager
			},
			wantWorker: func(t *testing.T, w *podWorkers, records map[types.UID][]syncPodRecord) {
				uid := types.UID("1")
				if len(w.podSyncStatuses) != 1 {
					t.Fatalf("unexpected sync statuses: %#v", w.podSyncStatuses)
				}
				s, ok := w.podSyncStatuses[uid]
				if !ok || !s.IsTerminationRequested() || !s.IsTerminationStarted() || s.IsFinished() || s.IsWorking() || s.IsDeleted() || !s.restartRequested {
					t.Errorf("unexpected requested pod termination: %#v", s)
				}

				// expect we get a pod sync record for kill that should have the default grace period
				if actual, expected := records[uid], []syncPodRecord{
					{name: "pod1", updateType: kubetypes.SyncPodCreate},
					{name: "pod1", updateType: kubetypes.SyncPodKill, gracePeriod: &one},
				}; !reflect.DeepEqual(expected, actual) {
					t.Fatalf("unexpected pod sync records: %s", cmp.Diff(expected, actual, cmp.AllowUnexported(syncPodRecord{})))
				}
			},
			expectMetrics: map[string]string{
				metrics.DesiredPodCount.FQName(): `# HELP kubelet_desired_pods [ALPHA] The number of pods the kubelet is being instructed to run. static is true if the pod is not from the apiserver.
				# TYPE kubelet_desired_pods gauge
				kubelet_desired_pods{static=""} 0
				kubelet_desired_pods{static="true"} 1
				`,
				metrics.ActivePodCount.FQName(): `# HELP kubelet_active_pods [ALPHA] The number of pods the kubelet considers active and which are being considered when admitting new pods. static is true if the pod is not from the apiserver.
				# TYPE kubelet_active_pods gauge
				kubelet_active_pods{static=""} 0
				kubelet_active_pods{static="true"} 1
				`,
				metrics.OrphanedRuntimePodTotal.FQName(): `# HELP kubelet_orphaned_runtime_pods_total [ALPHA] Number of pods that have been detected in the container runtime without being already known to the pod worker. This typically indicates the kubelet was restarted while a pod was force deleted in the API or in the local configuration, which is unusual.
				# TYPE kubelet_orphaned_runtime_pods_total counter
				kubelet_orphaned_runtime_pods_total 0
				`,
				metrics.RestartedPodTotal.FQName(): `# HELP kubelet_restarted_pods_total [ALPHA] Number of pods that have been restarted because they were deleted and recreated with the same UID while the kubelet was watching them (common for static pods, extremely uncommon for API pods)
				# TYPE kubelet_restarted_pods_total counter
				kubelet_restarted_pods_total{static=""} 0
				kubelet_restarted_pods_total{static="true"} 0
				`,
				metrics.WorkingPodCount.FQName(): `# HELP kubelet_working_pods [ALPHA] Number of pods the kubelet is actually running, broken down by lifecycle phase, whether the pod is desired, orphaned, or runtime only (also orphaned), and whether the pod is static. An orphaned pod has been removed from local configuration or force deleted in the API and consumes resources that are not otherwise visible.
				# TYPE kubelet_working_pods gauge
				kubelet_working_pods{config="desired",lifecycle="sync",static=""} 0
				kubelet_working_pods{config="desired",lifecycle="sync",static="true"} 0
				kubelet_working_pods{config="desired",lifecycle="terminated",static=""} 0
				kubelet_working_pods{config="desired",lifecycle="terminated",static="true"} 0
				kubelet_working_pods{config="desired",lifecycle="terminating",static=""} 0
				kubelet_working_pods{config="desired",lifecycle="terminating",static="true"} 1
				kubelet_working_pods{config="orphan",lifecycle="sync",static=""} 0
				kubelet_working_pods{config="orphan",lifecycle="sync",static="true"} 0
				kubelet_working_pods{config="orphan",lifecycle="terminated",static=""} 0
				kubelet_working_pods{config="orphan",lifecycle="terminated",static="true"} 0
				kubelet_working_pods{config="orphan",lifecycle="terminating",static=""} 0
				kubelet_working_pods{config="orphan",lifecycle="terminating",static="true"} 0
				kubelet_working_pods{config="runtime_only",lifecycle="sync",static="unknown"} 0
				kubelet_working_pods{config="runtime_only",lifecycle="terminated",static="unknown"} 0
				kubelet_working_pods{config="runtime_only",lifecycle="terminating",static="unknown"} 0
				`,
			},
			expectMetricsAfterRetry: map[string]string{
				metrics.RestartedPodTotal.FQName(): `# HELP kubelet_restarted_pods_total [ALPHA] Number of pods that have been restarted because they were deleted and recreated with the same UID while the kubelet was watching them (common for static pods, extremely uncommon for API pods)
				# TYPE kubelet_restarted_pods_total counter
				kubelet_restarted_pods_total{static=""} 0
				kubelet_restarted_pods_total{static="true"} 1
				`,
			},
		},
		{
			name:    "started pod that is not in config is force terminated during pod cleanup",
			wantErr: false,
			runtimePods: []*containertest.FakePod{
				{
					Pod: runtimePod(simplePod()),
				},
			},
			terminatingErr: errors.New("unable to terminate"),
			prepareWorker: func(t *testing.T, w *podWorkers, records map[types.UID][]syncPodRecord) {
				// send a create of a static pod
				pod := staticPod()

				w.UpdatePod(tCtx, UpdatePodOptions{
					UpdateType: kubetypes.SyncPodCreate,
					StartTime:  time.Unix(1, 0).UTC(),
					Pod:        pod,
				})
				drainAllWorkers(w)

				// expect we get a pod sync record for kill that should have the default grace period
				if actual, expected := records[pod.UID], []syncPodRecord{
					{name: "pod1", updateType: kubetypes.SyncPodCreate},
				}; !reflect.DeepEqual(expected, actual) {
					t.Fatalf("unexpected pod sync records: %s", cmp.Diff(expected, actual, cmp.AllowUnexported(syncPodRecord{})))
				}
				// pod worker is aware of pod1, but the kubelet will not have it in the pod manager
			},
			wantWorker: func(t *testing.T, w *podWorkers, records map[types.UID][]syncPodRecord) {
				uid := types.UID("1")
				if len(w.podSyncStatuses) != 1 {
					t.Fatalf("unexpected sync statuses: %#v", w.podSyncStatuses)
				}
				s, ok := w.podSyncStatuses[uid]
				if !ok || !s.IsTerminationRequested() || !s.IsTerminationStarted() || s.IsFinished() || s.IsWorking() || !s.IsDeleted() {
					t.Errorf("unexpected requested pod termination: %#v", s)
				}

				// expect we get a pod sync record for kill that should have the default grace period
				if actual, expected := records[uid], []syncPodRecord{
					{name: "pod1", updateType: kubetypes.SyncPodCreate},
					{name: "pod1", updateType: kubetypes.SyncPodKill},
				}; !reflect.DeepEqual(expected, actual) {
					t.Fatalf("unexpected pod sync records: %s", cmp.Diff(expected, actual, cmp.AllowUnexported(syncPodRecord{})))
				}
			},
		},
		{
			name:           "started pod that is not in config or runtime is force terminated during pod cleanup",
			wantErr:        false,
			runtimePods:    []*containertest.FakePod{},
			terminatingErr: errors.New("unable to terminate"),
			prepareWorker: func(t *testing.T, w *podWorkers, records map[types.UID][]syncPodRecord) {
				// send a create of a static pod
				pod := staticPod()

				w.UpdatePod(tCtx, UpdatePodOptions{
					UpdateType: kubetypes.SyncPodCreate,
					StartTime:  time.Unix(1, 0).UTC(),
					Pod:        pod,
					MirrorPod:  mirrorPod(pod, "node-1", "node-uid-1"),
				})
				drainAllWorkers(w)

				// expect we get a pod sync record for kill that should have the default grace period
				if actual, expected := records[pod.UID], []syncPodRecord{
					{name: "pod1", updateType: kubetypes.SyncPodCreate},
				}; !reflect.DeepEqual(expected, actual) {
					t.Fatalf("unexpected pod sync records: %s", cmp.Diff(expected, actual, cmp.AllowUnexported(syncPodRecord{})))
				}
				// pod worker is aware of pod1, but the kubelet will not have it in the pod manager
			},
			wantWorker: func(t *testing.T, w *podWorkers, records map[types.UID][]syncPodRecord) {
				uid := types.UID("1")
				if len(w.podSyncStatuses) != 1 {
					t.Fatalf("unexpected sync statuses: %#v", w.podSyncStatuses)
				}
				s, ok := w.podSyncStatuses[uid]
				if !ok || !s.IsTerminationRequested() || !s.IsTerminationStarted() || s.IsFinished() || s.IsWorking() || !s.IsDeleted() {
					t.Errorf("unexpected requested pod termination: %#v", s)
				}

				// ensure that we recorded the appropriate state for replays
				expectedPod := staticPod()
				if actual, expected := s.activeUpdate, (&UpdatePodOptions{
					Pod:       expectedPod,
					MirrorPod: mirrorPod(expectedPod, "node-1", "node-uid-1"),
				}); !reflect.DeepEqual(expected, actual) {
					t.Fatalf("unexpected pod activeUpdate: %s", cmp.Diff(expected, actual))
				}

				// expect we get a pod sync record for kill that should have the default grace period
				if actual, expected := records[uid], []syncPodRecord{
					{name: "pod1", updateType: kubetypes.SyncPodCreate},
					{name: "pod1", updateType: kubetypes.SyncPodKill},
				}; !reflect.DeepEqual(expected, actual) {
					t.Fatalf("unexpected pod sync records: %s", cmp.Diff(expected, actual, cmp.AllowUnexported(syncPodRecord{})))
				}
			},
			wantWorkerAfterRetry: func(t *testing.T, w *podWorkers, records map[types.UID][]syncPodRecord) {
				uid := types.UID("1")
				if len(w.podSyncStatuses) != 1 {
					t.Fatalf("unexpected sync statuses: %#v", w.podSyncStatuses)
				}
				s, ok := w.podSyncStatuses[uid]
				if !ok || !s.IsTerminationRequested() || !s.IsTerminationStarted() || !s.IsFinished() || s.IsWorking() || !s.IsDeleted() {
					t.Errorf("unexpected requested pod termination: %#v", s)
				}

				// ensure that we recorded the appropriate state for replays
				expectedPod := staticPod()
				if actual, expected := s.activeUpdate, (&UpdatePodOptions{
					Pod:       expectedPod,
					MirrorPod: mirrorPod(expectedPod, "node-1", "node-uid-1"),
				}); !reflect.DeepEqual(expected, actual) {
					t.Fatalf("unexpected pod activeUpdate: %s", cmp.Diff(expected, actual))
				}

				// expect we get a pod sync record for kill that should have the default grace period
				if actual, expected := records[uid], []syncPodRecord{
					{name: "pod1", updateType: kubetypes.SyncPodCreate},
					{name: "pod1", updateType: kubetypes.SyncPodKill},
					// second attempt at kill
					{name: "pod1", updateType: kubetypes.SyncPodKill},
					{name: "pod1", terminated: true},
				}; !reflect.DeepEqual(expected, actual) {
					t.Fatalf("unexpected pod sync records: %s", cmp.Diff(expected, actual, cmp.AllowUnexported(syncPodRecord{})))
				}
			},
		},
		{
			name:    "terminated pod is restarted in the same invocation that it is detected",
			wantErr: false,
			pods: []*v1.Pod{
				func() *v1.Pod {
					pod := staticPod()
					pod.Annotations = map[string]string{"version": "2"}
					return pod
				}(),
			},
			prepareWorker: func(t *testing.T, w *podWorkers, records map[types.UID][]syncPodRecord) {
				// simulate a delete and recreate of the static pod
				pod := simplePod()
				w.UpdatePod(tCtx, UpdatePodOptions{
					UpdateType: kubetypes.SyncPodCreate,
					StartTime:  time.Unix(1, 0).UTC(),
					Pod:        pod,
				})
				drainAllWorkers(w)
				w.UpdatePod(tCtx, UpdatePodOptions{
					UpdateType: kubetypes.SyncPodKill,
					Pod:        pod,
				})
				pod2 := simplePod()
				pod2.Annotations = map[string]string{"version": "2"}
				w.UpdatePod(tCtx, UpdatePodOptions{
					UpdateType: kubetypes.SyncPodCreate,
					Pod:        pod2,
				})
				drainAllWorkers(w)
			},
			wantWorker: func(t *testing.T, w *podWorkers, records map[types.UID][]syncPodRecord) {
				uid := types.UID("1")
				if len(w.podSyncStatuses) != 1 {
					t.Fatalf("unexpected sync statuses: %#v", w.podSyncStatuses)
				}
				s, ok := w.podSyncStatuses[uid]
				if !ok || s.IsTerminationRequested() || s.IsTerminationStarted() || s.IsFinished() || s.IsWorking() || s.IsDeleted() {
					t.Fatalf("unexpected requested pod termination: %#v", s)
				}
				if s.pendingUpdate != nil || s.activeUpdate == nil || s.activeUpdate.Pod == nil || s.activeUpdate.Pod.Annotations["version"] != "2" {
					t.Fatalf("unexpected restarted pod: %#v", s.activeUpdate.Pod)
				}
				// expect we get a pod sync record for kill that should have the same grace period as before (2), but no
				// running pod because the SyncKnownPods method killed it
				if actual, expected := records[uid], []syncPodRecord{
					{name: "pod1", updateType: kubetypes.SyncPodCreate},
					{name: "pod1", updateType: kubetypes.SyncPodKill, gracePeriod: &one},
					{name: "pod1", terminated: true},
					{name: "pod1", updateType: kubetypes.SyncPodCreate},
				}; !reflect.DeepEqual(expected, actual) {
					t.Fatalf("unexpected pod sync records: %s", cmp.Diff(expected, actual, cmp.AllowUnexported(syncPodRecord{})))
				}
			},
			expectMetrics: map[string]string{
				metrics.DesiredPodCount.FQName(): `# HELP kubelet_desired_pods [ALPHA] The number of pods the kubelet is being instructed to run. static is true if the pod is not from the apiserver.
				# TYPE kubelet_desired_pods gauge
				kubelet_desired_pods{static=""} 1
				kubelet_desired_pods{static="true"} 0
				`,
				metrics.ActivePodCount.FQName(): `# HELP kubelet_active_pods [ALPHA] The number of pods the kubelet considers active and which are being considered when admitting new pods. static is true if the pod is not from the apiserver.
				# TYPE kubelet_active_pods gauge
				kubelet_active_pods{static=""} 1
				kubelet_active_pods{static="true"} 0
				`,
				metrics.OrphanedRuntimePodTotal.FQName(): `# HELP kubelet_orphaned_runtime_pods_total [ALPHA] Number of pods that have been detected in the container runtime without being already known to the pod worker. This typically indicates the kubelet was restarted while a pod was force deleted in the API or in the local configuration, which is unusual.
				# TYPE kubelet_orphaned_runtime_pods_total counter
				kubelet_orphaned_runtime_pods_total 0
				`,
				metrics.RestartedPodTotal.FQName(): `# HELP kubelet_restarted_pods_total [ALPHA] Number of pods that have been restarted because they were deleted and recreated with the same UID while the kubelet was watching them (common for static pods, extremely uncommon for API pods)
				# TYPE kubelet_restarted_pods_total counter
				kubelet_restarted_pods_total{static=""} 1
				kubelet_restarted_pods_total{static="true"} 0
				`,
				metrics.WorkingPodCount.FQName(): `# HELP kubelet_working_pods [ALPHA] Number of pods the kubelet is actually running, broken down by lifecycle phase, whether the pod is desired, orphaned, or runtime only (also orphaned), and whether the pod is static. An orphaned pod has been removed from local configuration or force deleted in the API and consumes resources that are not otherwise visible.
				# TYPE kubelet_working_pods gauge
				kubelet_working_pods{config="desired",lifecycle="sync",static=""} 1
				kubelet_working_pods{config="desired",lifecycle="sync",static="true"} 0
				kubelet_working_pods{config="desired",lifecycle="terminated",static=""} 0
				kubelet_working_pods{config="desired",lifecycle="terminated",static="true"} 0
				kubelet_working_pods{config="desired",lifecycle="terminating",static=""} 0
				kubelet_working_pods{config="desired",lifecycle="terminating",static="true"} 0
				kubelet_working_pods{config="orphan",lifecycle="sync",static=""} 0
				kubelet_working_pods{config="orphan",lifecycle="sync",static="true"} 0
				kubelet_working_pods{config="orphan",lifecycle="terminated",static=""} 0
				kubelet_working_pods{config="orphan",lifecycle="terminated",static="true"} 0
				kubelet_working_pods{config="orphan",lifecycle="terminating",static=""} 0
				kubelet_working_pods{config="orphan",lifecycle="terminating",static="true"} 0
				kubelet_working_pods{config="runtime_only",lifecycle="sync",static="unknown"} 0
				kubelet_working_pods{config="runtime_only",lifecycle="terminated",static="unknown"} 0
				kubelet_working_pods{config="runtime_only",lifecycle="terminating",static="unknown"} 0
				`,
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// clear the metrics for testing
			metrics.Register()
			for _, metric := range []interface{ Reset() }{
				metrics.DesiredPodCount,
				metrics.ActivePodCount,
				metrics.RestartedPodTotal,
				metrics.OrphanedRuntimePodTotal,
				metrics.WorkingPodCount,
			} {
				metric.Reset()
			}
			metrics.MirrorPodCount.Set(0)

			testKubelet := newTestKubelet(t, false)
			defer testKubelet.Cleanup()
			kl := testKubelet.kubelet

			logger, _ := ktesting.NewTestContext(t)
			podWorkers, _, processed := createPodWorkers(logger)
			kl.podWorkers = podWorkers
			originalPodSyncer := podWorkers.podSyncer
			syncFuncs := newPodSyncerFuncs(originalPodSyncer)
			podWorkers.podSyncer = &syncFuncs
			if tt.terminatingErr != nil {
				syncFuncs.syncTerminatingPod = func(ctx context.Context, pod *v1.Pod, podStatus *kubecontainer.PodStatus, gracePeriod *int64, podStatusFn func(*v1.PodStatus)) error {
					t.Logf("called syncTerminatingPod")
					if err := originalPodSyncer.SyncTerminatingPod(ctx, pod, podStatus, gracePeriod, podStatusFn); err != nil {
						t.Fatalf("unexpected error in syncTerminatingPodFn: %v", err)
					}
					return tt.terminatingErr
				}
				syncFuncs.syncTerminatingRuntimePod = func(ctx context.Context, runningPod *kubecontainer.Pod) error {
					if err := originalPodSyncer.SyncTerminatingRuntimePod(ctx, runningPod); err != nil {
						t.Fatalf("unexpected error in syncTerminatingRuntimePodFn: %v", err)
					}
					return tt.terminatingErr
				}
			}
			if tt.prepareWorker != nil {
				tt.prepareWorker(t, podWorkers, processed)
			}

			testKubelet.fakeRuntime.PodList = tt.runtimePods
			kl.podManager.SetPods(tt.pods)

			for _, reject := range tt.rejectedPods {
				pod, ok := kl.podManager.GetPodByUID(reject.uid)
				if !ok {
					t.Fatalf("unable to reject pod by UID %v", reject.uid)
				}
				kl.rejectPod(tCtx, pod, reject.reason, reject.message)
			}

			if err := kl.HandlePodCleanups(tCtx); (err != nil) != tt.wantErr {
				t.Errorf("Kubelet.HandlePodCleanups() error = %v, wantErr %v", err, tt.wantErr)
			}
			drainAllWorkers(podWorkers)
			if tt.wantWorker != nil {
				tt.wantWorker(t, podWorkers, processed)
			}

			for k, v := range tt.expectMetrics {
				testMetric(t, k, v)
			}

			// check after the terminating error clears
			if tt.wantWorkerAfterRetry != nil {
				podWorkers.podSyncer = originalPodSyncer
				if err := kl.HandlePodCleanups(tCtx); (err != nil) != tt.wantErr {
					t.Errorf("Kubelet.HandlePodCleanups() second error = %v, wantErr %v", err, tt.wantErr)
				}
				drainAllWorkers(podWorkers)
				tt.wantWorkerAfterRetry(t, podWorkers, processed)

				for k, v := range tt.expectMetricsAfterRetry {
					testMetric(t, k, v)
				}
			}
		})
	}
}

func testMetric(t *testing.T, metricName string, expectedMetric string) {
	t.Helper()
	err := testutil.GatherAndCompare(metrics.GetGather(), strings.NewReader(expectedMetric), metricName)
	if err != nil {
		t.Error(err)
	}
}

func TestGetNonExistentImagePullSecret(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	secrets := make([]*v1.Secret, 0)
	testKubelet := newTestKubelet(t, false /* controllerAttachDetachEnabled */)
	testKubelet.kubelet.secretManager = secret.NewFakeManagerWithSecrets(secrets)
	defer testKubelet.Cleanup()

	testPod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Namespace:   "nsFoo",
			Name:        "podFoo",
			Annotations: map[string]string{},
		},
		Spec: v1.PodSpec{
			ImagePullSecrets: []v1.LocalObjectReference{
				{Name: "secretFoo"},
			},
		},
	}

	pullSecrets, missingPullSecrets := testKubelet.kubelet.getPullSecretsForPod(logger, testPod)
	assert.Empty(t, pullSecrets)
	assert.Equal(t, []string{"secretFoo"}, missingPullSecrets)
}

func TestParseGetSubIdsOutput(t *testing.T) {
	tests := []struct {
		name         string
		input        string
		wantFirstID  uint32
		wantRangeLen uint32
		wantErr      bool
	}{
		{
			name:         "valid",
			input:        "0: kubelet 65536 2147483648",
			wantFirstID:  65536,
			wantRangeLen: 2147483648,
		},
		{
			name:    "multiple lines",
			input:   "0: kubelet 1 2\n1: kubelet 3 4\n",
			wantErr: true,
		},
		{
			name:    "wrong format",
			input:   "0: kubelet 65536",
			wantErr: true,
		},
		{
			name:    "non numeric 1",
			input:   "0: kubelet Foo 65536",
			wantErr: true,
		},
		{
			name:    "non numeric 2",
			input:   "0: kubelet 0 Bar",
			wantErr: true,
		},
		{
			name:    "overflow 1",
			input:   "0: kubelet 4294967296 2147483648",
			wantErr: true,
		},
		{
			name:    "overflow 2",
			input:   "0: kubelet 65536 4294967296",
			wantErr: true,
		},
		{
			name:    "negative value 1",
			input:   "0: kubelet -1 2147483648",
			wantErr: true,
		},
		{
			name:    "negative value 2",
			input:   "0: kubelet 65536 -1",
			wantErr: true,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			gotFirstID, gotRangeLen, err := parseGetSubIdsOutput(tc.input)
			if tc.wantErr {
				if err == nil {
					t.Errorf("%s: expected error, got nil", tc.name)
				}
			} else {
				if err != nil {
					t.Errorf("%s: unexpected error: %v", tc.name, err)
				}
				if gotFirstID != tc.wantFirstID || gotRangeLen != tc.wantRangeLen {
					t.Errorf("%s: got (%d, %d), want (%d, %d)", tc.name, gotFirstID, gotRangeLen, tc.wantFirstID, tc.wantRangeLen)
				}
			}
		})
	}
}

func TestUserExists(t *testing.T) {
	if goruntime.GOOS != "linux" {
		t.Skip("getent is a Linux tool")
	}
	tests := []struct {
		name       string
		getentExit string // shell script body for a fake "getent"; empty means no getent on PATH
		user       string
		wantFound  bool
		wantErr    bool
	}{
		{
			name:       "user found",
			getentExit: "exit 0",
			user:       "kubelet",
			wantFound:  true,
		},
		{
			name:       "user not found",
			getentExit: "exit 2", // getent(1): 2 = key not found
			user:       "kubelet",
			wantFound:  false,
		},
		{
			name:       "getent fails for another reason",
			getentExit: "exit 1",
			user:       "kubelet",
			wantErr:    true,
		},
		{
			name:      "no getent, os/user finds the user",
			user:      "root",
			wantFound: true,
		},
		{
			name:      "no getent, os/user doesn't find the user",
			user:      "kubelet-nonexistent-test-user",
			wantFound: false,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			binDir := t.TempDir()
			if tc.getentExit != "" {
				script := "#!/bin/sh\n" + tc.getentExit + "\n"
				if err := os.WriteFile(filepath.Join(binDir, "getent"), []byte(script), 0o755); err != nil {
					t.Fatalf("writing fake getent: %v", err)
				}
			}
			t.Setenv("PATH", binDir)

			found, err := userExists(tc.user)
			if tc.wantErr {
				if err == nil {
					t.Errorf("%s: expected error, got nil", tc.name)
				}
				return
			}
			if err != nil {
				t.Errorf("%s: unexpected error: %v", tc.name, err)
			}
			if found != tc.wantFound {
				t.Errorf("%s: got found=%v, want %v", tc.name, found, tc.wantFound)
			}
		})
	}
}

func TestErrIsUnknownUser(t *testing.T) {
	tests := []struct {
		name string
		err  error
		want bool
	}{
		{
			name: "nil",
			err:  nil,
			want: false,
		},
		{
			name: "unknown user (cgo, or /etc/passwd present)",
			err:  user.UnknownUserError("kubelet"),
			want: true,
		},
		{
			name: "/etc/passwd missing (no cgo)",
			err:  &fs.PathError{Op: "open", Path: "/etc/passwd", Err: fs.ErrNotExist},
			want: true,
		},
		{
			name: "/etc/passwd not readable",
			err:  &fs.PathError{Op: "open", Path: "/etc/passwd", Err: fs.ErrPermission},
			want: false,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := errIsUnknownUser(tc.err); got != tc.want {
				t.Errorf("errIsUnknownUser(%v) = %v, want %v", tc.err, got, tc.want)
			}
		})
	}
}

func TestDefaultKubeletMappings(t *testing.T) {
	tests := []struct {
		name         string
		idsPerPod    uint32
		wantFirstID  uint32
		wantRangeLen uint32
	}{
		{
			name:         "default idsPerPod",
			idsPerPod:    65536,
			wantFirstID:  65536,
			wantRangeLen: (1 << 32) - 2*65536,
		},
		{
			name:         "custom idsPerPod",
			idsPerPod:    65536 * 16,
			wantFirstID:  65536 * 16,
			wantRangeLen: (1 << 32) - 2*65536*16,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			gotFirstID, gotRangeLen := defaultKubeletMappings(tc.idsPerPod)
			assert.Equal(t, tc.wantFirstID, gotFirstID)
			assert.Equal(t, tc.wantRangeLen, gotRangeLen)
			// The last ID of the range must stay below 2^32-1, which the kernel
			// treats as an invalid ID.
			assert.Less(t, uint64(gotFirstID)+uint64(gotRangeLen)-1, uint64(math.MaxUint32))
		})
	}
}

func TestResolveRecursiveReadOnly(t *testing.T) {
	testCases := []struct {
		m                  v1.VolumeMount
		runtimeSupportsRRO bool
		expected           bool
		expectedErr        string
	}{
		{
			m:                  v1.VolumeMount{Name: "rw"},
			runtimeSupportsRRO: true,
			expected:           false,
			expectedErr:        "",
		},
		{
			m:                  v1.VolumeMount{Name: "ro", ReadOnly: true},
			runtimeSupportsRRO: true,
			expected:           false,
			expectedErr:        "",
		},
		{
			m:                  v1.VolumeMount{Name: "ro", ReadOnly: true, RecursiveReadOnly: ptr.To(v1.RecursiveReadOnlyDisabled)},
			runtimeSupportsRRO: true,
			expected:           false,
			expectedErr:        "",
		},
		{
			m:                  v1.VolumeMount{Name: "rro-if-possible", ReadOnly: true, RecursiveReadOnly: ptr.To(v1.RecursiveReadOnlyIfPossible)},
			runtimeSupportsRRO: true,
			expected:           true,
			expectedErr:        "",
		},
		{
			m: v1.VolumeMount{Name: "rro-if-possible", ReadOnly: true, RecursiveReadOnly: ptr.To(v1.RecursiveReadOnlyIfPossible),
				MountPropagation: ptr.To(v1.MountPropagationNone)},
			runtimeSupportsRRO: true,
			expected:           true,
			expectedErr:        "",
		},
		{
			m: v1.VolumeMount{Name: "rro-if-possible", ReadOnly: true, RecursiveReadOnly: ptr.To(v1.RecursiveReadOnlyIfPossible),
				MountPropagation: ptr.To(v1.MountPropagationHostToContainer)},
			runtimeSupportsRRO: true,
			expected:           false,
			expectedErr:        "not compatible with propagation",
		},
		{
			m: v1.VolumeMount{Name: "rro-if-possible", ReadOnly: true, RecursiveReadOnly: ptr.To(v1.RecursiveReadOnlyIfPossible),
				MountPropagation: ptr.To(v1.MountPropagationBidirectional)},
			runtimeSupportsRRO: true,
			expected:           false,
			expectedErr:        "not compatible with propagation",
		},
		{
			m:                  v1.VolumeMount{Name: "rro-if-possible", ReadOnly: false, RecursiveReadOnly: ptr.To(v1.RecursiveReadOnlyIfPossible)},
			runtimeSupportsRRO: true,
			expected:           false,
			expectedErr:        "not read-only",
		},
		{
			m:                  v1.VolumeMount{Name: "rro-if-possible", ReadOnly: false, RecursiveReadOnly: ptr.To(v1.RecursiveReadOnlyIfPossible)},
			runtimeSupportsRRO: false,
			expected:           false,
			expectedErr:        "not read-only",
		},
		{
			m:                  v1.VolumeMount{Name: "rro", ReadOnly: true, RecursiveReadOnly: ptr.To(v1.RecursiveReadOnlyEnabled)},
			runtimeSupportsRRO: true,
			expected:           true,
			expectedErr:        "",
		},
		{
			m: v1.VolumeMount{Name: "rro", ReadOnly: true, RecursiveReadOnly: ptr.To(v1.RecursiveReadOnlyEnabled),
				MountPropagation: ptr.To(v1.MountPropagationNone)},
			runtimeSupportsRRO: true,
			expected:           true,
			expectedErr:        "",
		},
		{
			m: v1.VolumeMount{Name: "rro", ReadOnly: true, RecursiveReadOnly: ptr.To(v1.RecursiveReadOnlyEnabled),
				MountPropagation: ptr.To(v1.MountPropagationHostToContainer)},
			runtimeSupportsRRO: true,
			expected:           false,
			expectedErr:        "not compatible with propagation",
		},
		{
			m: v1.VolumeMount{Name: "rro", ReadOnly: true, RecursiveReadOnly: ptr.To(v1.RecursiveReadOnlyEnabled),
				MountPropagation: ptr.To(v1.MountPropagationBidirectional)},
			runtimeSupportsRRO: true,
			expected:           false,
			expectedErr:        "not compatible with propagation",
		},
		{
			m:                  v1.VolumeMount{Name: "rro", RecursiveReadOnly: ptr.To(v1.RecursiveReadOnlyEnabled)},
			runtimeSupportsRRO: true,
			expected:           false,
			expectedErr:        "not read-only",
		},
		{
			m:                  v1.VolumeMount{Name: "rro", ReadOnly: true, RecursiveReadOnly: ptr.To(v1.RecursiveReadOnlyEnabled)},
			runtimeSupportsRRO: false,
			expected:           false,
			expectedErr:        "not supported by the runtime",
		},
		{
			m:                  v1.VolumeMount{Name: "invalid", ReadOnly: true, RecursiveReadOnly: ptr.To(v1.RecursiveReadOnlyMode("foo"))},
			runtimeSupportsRRO: true,
			expected:           false,
			expectedErr:        "unknown recursive read-only mode",
		},
	}

	for _, tc := range testCases {
		got, err := resolveRecursiveReadOnly(tc.m, tc.runtimeSupportsRRO)
		t.Logf("resolveRecursiveReadOnly(%+v, %v) = (%v, %v)", tc.m, tc.runtimeSupportsRRO, got, err)
		if tc.expectedErr == "" {
			assert.Equal(t, tc.expected, got)
			assert.NoError(t, err)
		} else {
			assert.ErrorContains(t, err, tc.expectedErr)
		}
	}
}

// testVolumeMounter is a mock volume mounter for testing FileKeyRef functionality
type testVolumeMounter struct {
	path string
}

func (tvm *testVolumeMounter) GetMetrics() (*volume.Metrics, error) {
	return &volume.Metrics{}, nil
}

func (tvm *testVolumeMounter) SetUp(mounterArgs volume.MounterArgs) error {
	return nil
}

func (tvm *testVolumeMounter) SetUpAt(dir string, mounterArgs volume.MounterArgs) error {
	return nil
}

func (tvm *testVolumeMounter) GetAttributes() volume.Attributes {
	return volume.Attributes{}
}

func (tvm *testVolumeMounter) GetPath() string {
	return tvm.path
}

func TestMakeEnvironmentVariablesWithFileKeyRef(t *testing.T) {
	tCtx := ktesting.Init(t)
	// Create a temporary directory for test files
	tmpDir, err := os.MkdirTemp("", "filekeyref-test")
	require.NoError(t, err)
	defer func() {
		_ = os.RemoveAll(tmpDir)
	}()

	// Create test environment variable files
	createEnvFile := func(filename, content string) string {
		filePath := filepath.Join(tmpDir, filename)
		err := os.WriteFile(filePath, []byte(content), 0644)
		require.NoError(t, err)
		return filePath
	}

	// Test cases for FileKeyRef feature gate
	testCases := []struct {
		name          string
		container     *v1.Container
		podVolumes    kubecontainer.VolumeMap
		expectedEnvs  []kubecontainer.EnvVar
		expectedError bool
		errorContains string
		setupFiles    func() []string // returns created file paths
	}{
		{
			name: "successful file key reference",
			container: &v1.Container{
				Env: []v1.EnvVar{
					{
						Name: "DATABASE",
						ValueFrom: &v1.EnvVarSource{
							FileKeyRef: &v1.FileKeySelector{
								VolumeName: "config-volume",
								Path:       "database.env",
								Key:        "DATABASE",
							},
						},
					},
				},
			},
			podVolumes: map[string]kubecontainer.VolumeInfo{
				"config-volume": {
					Mounter: &testVolumeMounter{path: tmpDir},
				},
			},
			expectedEnvs: []kubecontainer.EnvVar{
				{Name: "DATABASE", Value: "mydb"},
			},
			setupFiles: func() []string {
				content := "DATABASE='mydb'\nAPI_KEY='secret123'\n"
				return []string{createEnvFile("database.env", content)}
			},
		},
		{
			name: "file key reference with comments and empty lines",
			container: &v1.Container{
				Env: []v1.EnvVar{
					{
						Name: "API_KEY",
						ValueFrom: &v1.EnvVarSource{
							FileKeyRef: &v1.FileKeySelector{
								VolumeName: "config-volume",
								Path:       "config.env",
								Key:        "API_KEY",
							},
						},
					},
				},
			},
			podVolumes: map[string]kubecontainer.VolumeInfo{
				"config-volume": {
					Mounter: &testVolumeMounter{path: tmpDir},
				},
			},
			expectedEnvs: []kubecontainer.EnvVar{
				{Name: "API_KEY", Value: "secret123"},
			},
			setupFiles: func() []string {
				content := "# This is a comment\n\nDATABASE='mydb'\nAPI_KEY='secret123'\n\n# Another comment\n"
				return []string{createEnvFile("config.env", content)}
			},
		},
		{
			name: "file key reference with spaces around equals sign",
			container: &v1.Container{
				Env: []v1.EnvVar{
					{
						Name: "DEBUG_MODE",
						ValueFrom: &v1.EnvVarSource{
							FileKeyRef: &v1.FileKeySelector{
								VolumeName: "config-volume",
								Path:       "debug.env",
								Key:        "DEBUG_MODE",
							},
						},
					},
				},
			},
			podVolumes: map[string]kubecontainer.VolumeInfo{
				"config-volume": {
					Mounter: &testVolumeMounter{path: tmpDir},
				},
			},
			expectedEnvs: []kubecontainer.EnvVar{
				{Name: "DEBUG_MODE", Value: "true"},
			},
			expectedError: true,
			errorContains: "couldn't parse env file",
			setupFiles: func() []string {
				content := "DEBUG_MODE = 'true'\nLOG_LEVEL = 'info'\n"
				return []string{createEnvFile("debug.env", content)}
			},
		},
		{
			name: "key not found in file",
			container: &v1.Container{
				Env: []v1.EnvVar{
					{
						Name: "MISSING_KEY",
						ValueFrom: &v1.EnvVarSource{
							FileKeyRef: &v1.FileKeySelector{
								VolumeName: "config-volume",
								Path:       "config.env",
								Key:        "MISSING_KEY",
							},
						},
					},
				},
			},
			podVolumes: map[string]kubecontainer.VolumeInfo{
				"config-volume": {
					Mounter: &testVolumeMounter{path: tmpDir},
				},
			},
			expectedError: true,
			errorContains: "environment variable key \"MISSING_KEY\" not found in file",
			setupFiles: func() []string {
				content := "EXISTING_KEY='value'\n"
				return []string{createEnvFile("config.env", content)}
			},
		},
		{
			name: "key not found in file with optional flag",
			container: &v1.Container{
				Env: []v1.EnvVar{
					{
						Name: "OPTIONAL_KEY",
						ValueFrom: &v1.EnvVarSource{
							FileKeyRef: &v1.FileKeySelector{
								VolumeName: "config-volume",
								Path:       "config.env",
								Key:        "OPTIONAL_KEY",
								Optional:   ptr.To(true),
							},
						},
					},
				},
			},
			podVolumes: map[string]kubecontainer.VolumeInfo{
				"config-volume": {
					Mounter: &testVolumeMounter{path: tmpDir},
				},
			},
			expectedEnvs: nil,
			setupFiles: func() []string {
				content := "EXISTING_KEY='value'\n"
				return []string{createEnvFile("config.env", content)}
			},
		},
		{
			name: "file does not exist",
			container: &v1.Container{
				Env: []v1.EnvVar{
					{
						Name: "DATABASE",
						ValueFrom: &v1.EnvVarSource{
							FileKeyRef: &v1.FileKeySelector{
								VolumeName: "config-volume",
								Path:       "nonexistent.env",
								Key:        "DATABASE",
							},
						},
					},
				},
			},
			podVolumes: map[string]kubecontainer.VolumeInfo{
				"config-volume": {
					Mounter: &testVolumeMounter{path: tmpDir},
				},
			},
			expectedError: true,
			errorContains: "couldn't parse env file",
			setupFiles: func() []string {
				return []string{} // No files created
			},
		},
		// Regression test for https://github.com/kubernetes/kubernetes/issues/142662.
		{
			name: "file does not exist with optional flag",
			container: &v1.Container{
				Env: []v1.EnvVar{
					{
						Name: "DATABASE",
						ValueFrom: &v1.EnvVarSource{
							FileKeyRef: &v1.FileKeySelector{
								VolumeName: "config-volume",
								Path:       "nonexistent.env",
								Key:        "DATABASE",
								Optional:   new(true),
							},
						},
					},
				},
			},
			podVolumes: map[string]kubecontainer.VolumeInfo{
				"config-volume": {
					Mounter: &testVolumeMounter{path: tmpDir},
				},
			},
			expectedEnvs: nil,
			setupFiles: func() []string {
				return []string{} // No files created
			},
		},
		// Regression test for https://github.com/kubernetes/kubernetes/issues/142662.
		{
			name: "key with empty value is published",
			container: &v1.Container{
				Env: []v1.EnvVar{
					{
						Name: "EMPTY",
						ValueFrom: &v1.EnvVarSource{
							FileKeyRef: &v1.FileKeySelector{
								VolumeName: "config-volume",
								Path:       "empty.env",
								Key:        "EMPTY",
							},
						},
					},
				},
			},
			podVolumes: map[string]kubecontainer.VolumeInfo{
				"config-volume": {
					Mounter: &testVolumeMounter{path: tmpDir},
				},
			},
			expectedEnvs: []kubecontainer.EnvVar{
				{Name: "EMPTY", Value: ""},
			},
			setupFiles: func() []string {
				return []string{createEnvFile("empty.env", "EMPTY=''\n")}
			},
		},
		// POSIX shell reads KEY= # comment as an empty assignment.
		{
			name: "whitespace and comment after equals sign is published as empty",
			container: &v1.Container{
				Env: []v1.EnvVar{
					{
						Name: "EMPTY",
						ValueFrom: &v1.EnvVarSource{
							FileKeyRef: &v1.FileKeySelector{
								VolumeName: "config-volume",
								Path:       "empty-comment.env",
								Key:        "EMPTY",
							},
						},
					},
				},
			},
			podVolumes: map[string]kubecontainer.VolumeInfo{
				"config-volume": {
					Mounter: &testVolumeMounter{path: tmpDir},
				},
			},
			expectedEnvs: []kubecontainer.EnvVar{
				{Name: "EMPTY", Value: ""},
			},
			setupFiles: func() []string {
				return []string{createEnvFile("empty-comment.env", "EMPTY= # comment\n")}
			},
		},
		{
			name: "value after whitespace following equals sign",
			container: &v1.Container{
				Env: []v1.EnvVar{
					{
						Name: "DATABASE",
						ValueFrom: &v1.EnvVarSource{
							FileKeyRef: &v1.FileKeySelector{
								VolumeName: "config-volume",
								Path:       "space.env",
								Key:        "DATABASE",
							},
						},
					},
				},
			},
			podVolumes: map[string]kubecontainer.VolumeInfo{
				"config-volume": {
					Mounter: &testVolumeMounter{path: tmpDir},
				},
			},
			expectedError: true,
			errorContains: "couldn't parse env file",
			setupFiles: func() []string {
				return []string{createEnvFile("space.env", "DATABASE= 'db'\n")}
			},
		},
		// optional only covers a missing file or key, never invalid syntax.
		{
			name: "value after whitespace following equals sign with optional flag",
			container: &v1.Container{
				Env: []v1.EnvVar{
					{
						Name: "DATABASE",
						ValueFrom: &v1.EnvVarSource{
							FileKeyRef: &v1.FileKeySelector{
								VolumeName: "config-volume",
								Path:       "space.env",
								Key:        "DATABASE",
								Optional:   new(true),
							},
						},
					},
				},
			},
			podVolumes: map[string]kubecontainer.VolumeInfo{
				"config-volume": {
					Mounter: &testVolumeMounter{path: tmpDir},
				},
			},
			expectedError: true,
			errorContains: "couldn't parse env file",
			setupFiles: func() []string {
				return []string{createEnvFile("space.env", "DATABASE= 'db'\n")}
			},
		},
		{
			name: "volume not found",
			container: &v1.Container{
				Env: []v1.EnvVar{
					{
						Name: "DATABASE",
						ValueFrom: &v1.EnvVarSource{
							FileKeyRef: &v1.FileKeySelector{
								VolumeName: "nonexistent-volume",
								Path:       "database.env",
								Key:        "DATABASE",
							},
						},
					},
				},
			},
			podVolumes: map[string]kubecontainer.VolumeInfo{
				"config-volume": {
					Mounter: &testVolumeMounter{path: tmpDir},
				},
			},
			expectedError: true,
			errorContains: "cannot find the volume \"nonexistent-volume\" referenced by FileKeyRef",
			setupFiles: func() []string {
				return []string{}
			},
		},
		{
			name: "volume mounter is nil",
			container: &v1.Container{
				Env: []v1.EnvVar{
					{
						Name: "DATABASE",
						ValueFrom: &v1.EnvVarSource{
							FileKeyRef: &v1.FileKeySelector{
								VolumeName: "config-volume",
								Path:       "database.env",
								Key:        "DATABASE",
							},
						},
					},
				},
			},
			podVolumes: map[string]kubecontainer.VolumeInfo{
				"config-volume": {
					Mounter: nil,
				},
			},
			expectedError: true,
			errorContains: "cannot find the volume \"config-volume\" referenced by FileKeyRef",
			setupFiles: func() []string {
				return []string{}
			},
		},
		{
			name: "multiple file key references",
			container: &v1.Container{
				Env: []v1.EnvVar{
					{
						Name: "DATABASE",
						ValueFrom: &v1.EnvVarSource{
							FileKeyRef: &v1.FileKeySelector{
								VolumeName: "config-volume",
								Path:       "database.env",
								Key:        "DATABASE",
							},
						},
					},
					{
						Name: "API_KEY",
						ValueFrom: &v1.EnvVarSource{
							FileKeyRef: &v1.FileKeySelector{
								VolumeName: "config-volume",
								Path:       "api.env",
								Key:        "API_KEY",
							},
						},
					},
				},
			},
			podVolumes: map[string]kubecontainer.VolumeInfo{
				"config-volume": {
					Mounter: &testVolumeMounter{path: tmpDir},
				},
			},
			expectedEnvs: []kubecontainer.EnvVar{
				{Name: "DATABASE", Value: "mydb"},
				{Name: "API_KEY", Value: "secret123"},
			},
			setupFiles: func() []string {
				dbContent := "DATABASE='mydb'\n"
				apiContent := "API_KEY='secret123'\n"
				return []string{
					createEnvFile("database.env", dbContent),
					createEnvFile("api.env", apiContent),
				}
			},
		},
		{
			name: "mixed environment variable sources",
			container: &v1.Container{
				Env: []v1.EnvVar{
					{
						Name:  "STATIC_VAR",
						Value: "static_value",
					},
					{
						Name: "FILE_VAR",
						ValueFrom: &v1.EnvVarSource{
							FileKeyRef: &v1.FileKeySelector{
								VolumeName: "config-volume",
								Path:       "config.env",
								Key:        "FILE_VAR",
							},
						},
					},
				},
			},
			podVolumes: map[string]kubecontainer.VolumeInfo{
				"config-volume": {
					Mounter: &testVolumeMounter{path: tmpDir},
				},
			},
			expectedEnvs: []kubecontainer.EnvVar{
				{Name: "STATIC_VAR", Value: "static_value"},
				{Name: "FILE_VAR", Value: "file_value"},
			},
			setupFiles: func() []string {
				content := "FILE_VAR='file_value'\n"
				return []string{createEnvFile("config.env", content)}
			},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.EnvFiles, true)

			if tc.setupFiles != nil {
				tc.setupFiles()
			}

			testKubelet := newTestKubelet(t, false /* controllerAttachDetachEnabled */)
			defer testKubelet.Cleanup()
			kl := testKubelet.kubelet

			pod := &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					Name:      "test-pod",
					Namespace: "test-namespace",
					UID:       "test-pod-uid",
				},
				Spec: v1.PodSpec{
					Containers:         []v1.Container{*tc.container},
					EnableServiceLinks: ptr.To(false),
				},
			}

			envs, err := kl.makeEnvironmentVariables(tCtx, pod, tc.container, "192.168.1.1", []string{"192.168.1.1"}, tc.podVolumes)

			if tc.expectedError {
				require.Error(t, err)
				if tc.errorContains != "" {
					assert.Contains(t, err.Error(), tc.errorContains)
				}
			} else {
				require.NoError(t, err)

				// Sort both slices for comparison
				sort.Sort(Envs(envs))
				sort.Sort(Envs(tc.expectedEnvs))

				assert.Equal(t, tc.expectedEnvs, envs)
			}
		})
	}
}

type Envs []kubecontainer.EnvVar

func (e Envs) Len() int           { return len(e) }
func (e Envs) Swap(i, j int)      { e[i], e[j] = e[j], e[i] }
func (e Envs) Less(i, j int) bool { return e[i].Name < e[j].Name }

func TestGeneratePodHostNameAndDomain(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	kubelet := &Kubelet{}
	kubelet.dnsConfigurer = &dns.Configurer{
		ClusterDomain: "cluster.local",
	}

	testCases := []struct {
		name                string
		podName             string
		podHostname         string
		podSubdomain        string
		podHostnameOverride *string
		expectedHostname    string
		expectedDomain      string
		expectError         bool
		errorContains       string
	}{
		{
			name:             "Default behavior - pod name as hostname",
			podName:          "test-pod",
			podHostname:      "",
			podSubdomain:     "",
			expectedHostname: "test-pod",
			expectedDomain:   "",
		},
		{
			name:             "Custom Hostname - uses pod.Spec.Hostname",
			podName:          "test-pod",
			podHostname:      "custom-hostname",
			podSubdomain:     "",
			expectedHostname: "custom-hostname",
			expectedDomain:   "",
		},
		{
			name:             "Custom Subdomain - constructs FQDN",
			podName:          "test-pod",
			podHostname:      "",
			podSubdomain:     "my-subdomain",
			expectedHostname: "test-pod",
			expectedDomain:   "my-subdomain.default.svc.cluster.local",
		},
		{
			name:             "Custom Hostname and Subdomain - uses both",
			podName:          "test-pod",
			podHostname:      "custom-hostname",
			podSubdomain:     "my-subdomain",
			expectedHostname: "custom-hostname",
			expectedDomain:   "my-subdomain.default.svc.cluster.local",
		},
		{
			name:                "HostnameOverride - overrides all",
			podName:             "test-pod",
			podHostname:         "custom-hostname",
			podSubdomain:        "my-subdomain",
			podHostnameOverride: ptr.To("override-hostname"),
			expectedHostname:    "override-hostname",
			expectedDomain:      "",
		},
		{
			name:                "HostnameOverride - overrides all - invalid hostname",
			podName:             "test-pod",
			podHostname:         "custom-hostname",
			podSubdomain:        "my-subdomain",
			podHostnameOverride: ptr.To("Invalid-Hostname-!"),
			expectError:         true,
			errorContains:       "pod HostnameOverride \"Invalid-Hostname-!\" is not a valid DNS subdomain",
		},
		{
			name:                "HostnameOverride - overrides all - valid DNS hostname",
			podName:             "test-pod",
			podHostnameOverride: ptr.To("valid.hostname"),
			expectedHostname:    "valid.hostname",
			errorContains:       "",
		},
		{
			name:             "Hostname Truncation - pod name is too long",
			podName:          strings.Repeat("a", 65),
			podHostname:      "",
			podSubdomain:     "",
			expectedHostname: strings.Repeat("a", 63),
			expectedDomain:   "",
		},
		{
			name:          "Validation - invalid hostname",
			podName:       "test-pod",
			podHostname:   "Invalid-Hostname-!",
			expectError:   true,
			errorContains: "pod Hostname \"Invalid-Hostname-!\" is not a valid DNS label",
		},
		{
			name:          "Validation - invalid subdomain",
			podName:       "test-pod",
			podSubdomain:  "invalid_subdomain",
			expectError:   true,
			errorContains: "pod Subdomain \"invalid_subdomain\" is not a valid DNS label",
		},
		{
			name:          "Validation - too long hostname",
			podName:       "test-pod",
			podHostname:   strings.Repeat("a", 64),
			expectError:   true,
			errorContains: "must be no more than 63 characters",
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			pod := &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					Name:      tc.podName,
					Namespace: "default",
				},
				Spec: v1.PodSpec{
					Hostname:         tc.podHostname,
					Subdomain:        tc.podSubdomain,
					HostnameOverride: tc.podHostnameOverride,
				},
			}

			hostname, domain, err := kubelet.GeneratePodHostNameAndDomain(logger, pod)
			if tc.expectError {
				if err == nil {
					t.Errorf("expected an error but got none")
					return
				}
				if tc.errorContains != "" && !strings.Contains(err.Error(), tc.errorContains) {
					t.Errorf("expected error to contain %q, but got %q", tc.errorContains, err.Error())
				}
				return
			}

			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}

			if hostname != tc.expectedHostname {
				t.Errorf("expected hostname %q, but got %q", tc.expectedHostname, hostname)
			}
			if domain != tc.expectedDomain {
				t.Errorf("expected domain %q, but got %q", tc.expectedDomain, domain)
			}
		})
	}
}

// trackingSubpath is a mock subpath.Interface that returns non-nil cleanup
// functions from PrepareSafeSubpath and tracks which subpaths had cleanup
// called. This is used to verify that makeMounts accumulates all
// cleanup actions rather than overwriting them.
type trackingSubpath struct {
	cleanedSubPaths []string
	errorOnSubPath  string // SubPath name to fail on; empty means no error
	safeMakeDirErr  error
}

func (ts *trackingSubpath) PrepareSafeSubpath(sub subpath.Subpath) (string, func(), error) {
	subPathName := filepath.Base(sub.Path)
	if ts.errorOnSubPath != "" && subPathName == ts.errorOnSubPath {
		return "", nil, fmt.Errorf("mock PrepareSafeSubpath error on subpath %s", subPathName)
	}
	cleanup := func() {
		ts.cleanedSubPaths = append(ts.cleanedSubPaths, subPathName)
	}
	return sub.Path, cleanup, nil
}

func (ts *trackingSubpath) CleanSubPaths(podDir string, volumeName string) error {
	return nil
}

func (ts *trackingSubpath) SafeMakeDir(pathname string, base string, perm os.FileMode) error {
	return ts.safeMakeDirErr
}

func TestMakemountsSubpathCleanupAccumulation(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)

	podDir := t.TempDir()
	volPath := filepath.Join(podDir, "volumes", "disk")
	require.NoError(t, os.MkdirAll(volPath, 0755))

	// Create the subpath directories on disk so PathExists returns true
	sub1 := filepath.Join(volPath, "sub1")
	sub2 := filepath.Join(volPath, "sub2")
	sub3 := filepath.Join(volPath, "sub3")
	require.NoError(t, os.MkdirAll(sub1, 0755))
	require.NoError(t, os.MkdirAll(sub2, 0755))
	require.NoError(t, os.MkdirAll(sub3, 0755))

	tests := []struct {
		name                    string
		volumeMounts            []v1.VolumeMount
		expectedCleanedSubPaths []string
		expectError             bool
		errorOnSubPath          string
	}{
		{
			name: "multiple subpath mounts all get cleanup called",
			volumeMounts: []v1.VolumeMount{
				{MountPath: "/mnt/a", Name: "disk", SubPath: "sub1"},
				{MountPath: "/mnt/b", Name: "disk", SubPath: "sub2"},
				{MountPath: "/mnt/c", Name: "disk", SubPath: "sub3"},
			},
			expectedCleanedSubPaths: []string{"sub1", "sub2", "sub3"},
		},
		{
			name: "single subpath mount cleanup called once",
			volumeMounts: []v1.VolumeMount{
				{MountPath: "/mnt/a", Name: "disk", SubPath: "sub1"},
			},
			expectedCleanedSubPaths: []string{"sub1"},
		},
		{
			name: "no subpath mounts no cleanup needed",
			volumeMounts: []v1.VolumeMount{
				{MountPath: "/mnt/a", Name: "disk"},
			},
		},
		{
			name: "error on third mount still cleans up first two",
			volumeMounts: []v1.VolumeMount{
				{MountPath: "/mnt/a", Name: "disk", SubPath: "sub1"},
				{MountPath: "/mnt/b", Name: "disk", SubPath: "sub2"},
				{MountPath: "/mnt/c", Name: "disk", SubPath: "sub3"},
			},
			expectedCleanedSubPaths: []string{"sub1", "sub2"},
			expectError:             true,
			errorOnSubPath:          "sub3",
		},
		{
			name: "error on first mount returns zero cleanups",
			volumeMounts: []v1.VolumeMount{
				{MountPath: "/mnt/a", Name: "disk", SubPath: "sub1"},
				{MountPath: "/mnt/b", Name: "disk", SubPath: "sub2"},
			},
			expectError:    true,
			errorOnSubPath: "sub1",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			tracker := &trackingSubpath{
				errorOnSubPath: tc.errorOnSubPath,
			}

			container := v1.Container{
				VolumeMounts: tc.volumeMounts,
			}

			// FakeHostUtil with the subpath directories registered so PathExists returns true
			fhu := hostutil.NewFakeHostUtil(map[string]hostutil.FileType{
				sub1: hostutil.FileTypeDirectory,
				sub2: hostutil.FileTypeDirectory,
				sub3: hostutil.FileTypeDirectory,
			})

			podVolumes := kubecontainer.VolumeMap{
				"disk": kubecontainer.VolumeInfo{Mounter: &stubVolume{path: volPath}},
			}

			pod := v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID: "test-pod-uid",
				},
				Spec: v1.PodSpec{},
			}

			_, cleanupAction, err := makeMounts(logger, &pod, podDir, &container, "fakepod", "", []string{""}, podVolumes, fhu, tracker, nil, false, nil)

			if tc.expectError {
				require.Error(t, err)
			} else {
				require.NoError(t, err)
			}

			// Call the cleanup action returned by makeMounts
			require.NotNil(t, cleanupAction, "cleanupAction should never be nil")
			cleanupAction()

			require.ElementsMatch(t, tc.expectedCleanedSubPaths, tracker.cleanedSubPaths,
				"expected cleaned subpaths %v but got %v", tc.expectedCleanedSubPaths, tracker.cleanedSubPaths)
		})
	}
}

func TestRecordPodLevelResourcesAdmission(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.PodLevelResources, true)
	_ = legacyregistry.Register(metrics.PodLevelResourcesAdmissionTotal)

	metricHeader := `
# HELP kubelet_pod_level_resources_admission_total [ALPHA] Total number of pods admitted during Kubelet admission, categorized by resource configuration mode (pod_and_container_level, pod_level, container_level, or empty for unconfigured/BestEffort) and QoS class.
# TYPE kubelet_pod_level_resources_admission_total counter
`

	testCases := []struct {
		name           string
		pod            *v1.Pod
		expectedMetric string
	}{
		{
			name: "pod and container level resources",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("1"),
						},
					},
					Containers: []v1.Container{
						{
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceMemory: resource.MustParse("100Mi"),
								},
							},
						},
					},
				},
			},
			expectedMetric: `kubelet_pod_level_resources_admission_total{config_mode="pod_and_container_level",qos_class="burstable"} 1`,
		},
		{
			name: "pod level only resources",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("1"),
						},
					},
					Containers: []v1.Container{
						{
							Name: "c1",
						},
					},
				},
			},
			expectedMetric: `kubelet_pod_level_resources_admission_total{config_mode="pod_level",qos_class="burstable"} 1`,
		},
		{
			name: "container level only resources",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceMemory: resource.MustParse("100Mi"),
								},
							},
						},
					},
				},
			},
			expectedMetric: `kubelet_pod_level_resources_admission_total{config_mode="container_level",qos_class="burstable"} 1`,
		},
		{
			name: "no resources best effort",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "c1",
						},
					},
				},
			},
			expectedMetric: `kubelet_pod_level_resources_admission_total{config_mode="",qos_class="besteffort"} 1`,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			metrics.PodLevelResourcesAdmissionTotal.Reset()
			recordPodLevelResourcesAdmission(tc.pod)

			expected := metricHeader + tc.expectedMetric + "\n"
			testMetric(t, metrics.PodLevelResourcesAdmissionTotal.FQName(), expected)
		})
	}
}

func TestMakeMountsBindMountOptions(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)

	podDir := t.TempDir()
	volPath := filepath.Join(podDir, "volumes", "disk")
	require.NoError(t, os.MkdirAll(volPath, 0755))

	container := v1.Container{
		VolumeMounts: []v1.VolumeMount{
			{MountPath: "/mnt/a", Name: "disk", BindMountOptions: []string{"noexec", "nosuid"}},
			{MountPath: "/mnt/b", Name: "disk"},
		},
	}

	fhu := hostutil.NewFakeHostUtil(nil)
	podVolumes := kubecontainer.VolumeMap{
		"disk": kubecontainer.VolumeInfo{Mounter: &stubVolume{path: volPath}},
	}
	pod := v1.Pod{
		ObjectMeta: metav1.ObjectMeta{UID: "test-pod-uid"},
	}

	mounts, _, err := makeMounts(logger, &pod, podDir, &container, "fakepod", "", []string{""}, podVolumes, fhu, &trackingSubpath{}, nil, false, nil)
	require.NoError(t, err)
	require.Len(t, mounts, 3) // 2 volume mounts + /etc/hosts
	assert.Equal(t, []string{"noexec", "nosuid"}, mounts[0].BindMountOptions)
	assert.Empty(t, mounts[1].BindMountOptions)
}

func TestGenerateAPIPodStatusResizeConditionsByPodWorkerState(t *testing.T) {
	tests := []struct {
		name             string
		podState         PodWorkerState
		expectPending    bool
		expectInProgress bool
	}{
		{
			name:             "SyncPod preserves both PodResizePending and PodResizeInProgress",
			podState:         SyncPod,
			expectPending:    true,
			expectInProgress: true,
		},
		{
			name:             "TerminatingPod clears PodResizePending but preserves PodResizeInProgress",
			podState:         TerminatingPod,
			expectPending:    false,
			expectInProgress: true,
		},
		{
			name:             "TerminatedPod clears both PodResizePending and PodResizeInProgress",
			podState:         TerminatedPod,
			expectPending:    false,
			expectInProgress: false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			tCtx := ktesting.Init(t)
			testKubelet := newTestKubelet(t, false /* controllerAttachDetachEnabled */)
			defer testKubelet.Cleanup()
			kl := testKubelet.kubelet

			pod := &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID:        "resize-state-pod",
					Name:       "resize-state-pod",
					Namespace:  "default",
					Generation: 3,
				},
				Spec: v1.PodSpec{
					NodeName:      "machine",
					RestartPolicy: v1.RestartPolicyAlways,
					Containers: []v1.Container{{
						Name:  "c1",
						Image: "img",
					}},
				},
			}
			criStatus := &kubecontainer.PodStatus{
				ID:        pod.UID,
				Name:      pod.Name,
				Namespace: pod.Namespace,
			}

			kl.statusManager.SetPodResizeInProgressCondition(pod.UID, "", "", 2)
			kl.statusManager.SetPodResizePendingCondition(pod.UID, v1.PodReasonDeferred, "insufficient cpu", 3)

			apiStatus := kl.generateAPIPodStatus(tCtx, pod, criStatus, tc.podState)

			var gotPending, gotInProgress bool
			for _, c := range apiStatus.Conditions {
				switch c.Type {
				case v1.PodResizePending:
					gotPending = true
				case v1.PodResizeInProgress:
					gotInProgress = true
				}
			}
			assert.Equal(t, tc.expectPending, gotPending, "PodResizePending in generated status")
			assert.Equal(t, tc.expectInProgress, gotInProgress, "PodResizeInProgress in generated status")

			var cachedPending, cachedInProgress bool
			for _, c := range kl.statusManager.GetPodResizeConditions(pod.UID) {
				switch c.Type {
				case v1.PodResizePending:
					cachedPending = true
				case v1.PodResizeInProgress:
					cachedInProgress = true
				}
			}
			assert.Equal(t, tc.expectPending, cachedPending, "PodResizePending in statusManager")
			assert.Equal(t, tc.expectInProgress, cachedInProgress, "PodResizeInProgress in statusManager")
		})
	}
}

// Statuses of containers removed from the spec follow their runtime
// containers: once a runtime container is gone (garbage collected, or pruned
// by kuberuntime beyond maxRemovedContainers), its status is gone too, even
// though the old API status still has it.
func TestConvertStatusToAPIStatusRemovedContainers(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DynamicContainers, true)
	tCtx := ktesting.Init(t)
	testKubelet := newTestKubelet(t, false /* controllerAttachDetachEnabled */)
	defer testKubelet.Cleanup()

	now := time.Now()
	pod := podWithUIDNameNs("12345", "test-pod", "test-namespace")
	pod.Spec = v1.PodSpec{
		Containers:    []v1.Container{{Name: "main"}},
		RestartPolicy: v1.RestartPolicyAlways,
	}
	podStatus := &kubecontainer.PodStatus{
		ID:        pod.UID,
		Name:      pod.Name,
		Namespace: pod.Namespace,
		ContainerStatuses: []*kubecontainer.Status{{
			Name:      "main",
			ID:        kubecontainer.ContainerID{Type: "test", ID: "main"},
			State:     kubecontainer.ContainerStateRunning,
			CreatedAt: now.Add(-time.Hour),
			StartedAt: now.Add(-time.Hour),
		}, {
			Name:       "removed",
			ID:         kubecontainer.ContainerID{Type: "test", ID: "removed"},
			State:      kubecontainer.ContainerStateExited,
			CreatedAt:  now.Add(-time.Hour),
			StartedAt:  now.Add(-time.Hour),
			FinishedAt: now.Add(-time.Minute),
		}},
	}
	terminated := v1.ContainerState{Terminated: &v1.ContainerStateTerminated{FinishedAt: metav1.NewTime(now)}}
	oldStatus := v1.PodStatus{ContainerStatuses: []v1.ContainerStatus{
		{Name: "removed", ContainerID: "test://removed", State: terminated},
		// "gc" was removed and its runtime container has since been deleted.
		{Name: "gc", ContainerID: "test://gc", State: terminated},
	}}

	status := testKubelet.kubelet.convertStatusToAPIStatus(tCtx, pod, podStatus, oldStatus, false)
	var names []string
	for _, s := range status.ContainerStatuses {
		names = append(names, s.Name)
	}
	assert.Equal(t, []string{"main", "removed"}, names)
}

func TestGenerateAPIPodStatusSwapEnforcement(t *testing.T) {
	swap1Gi := resource.MustParse("1Gi")
	swap2Gi := resource.MustParse("2Gi")
	swap512Mi := resource.MustParse("512Mi")
	swap1536Mi := resource.MustParse("1536Mi")

	for _, tc := range []struct {
		name             string
		gateEnabled      bool
		nodeSwapBehavior kubetypes.SwapBehavior
		// actuatedSwap is what the kubelet recorded after the last successful
		// UpdateContainerResources; nil means no actuated record.
		actuatedSwap *resource.Quantity
		// podCgroupSwap is the pod cgroup's memory.swap.max; nil means "max"
		// (no pod-level limit actuated yet).
		podCgroupSwap     *resource.Quantity
		wantContainerSwap *resource.Quantity
		wantPodStatusSwap *resource.Quantity
	}{
		{
			name:             "WorkloadControlledSwap disabled omits swap from container and pod status",
			gateEnabled:      false,
			nodeSwapBehavior: kubetypes.WorkloadControlledSwap,
			actuatedSwap:     &swap512Mi, podCgroupSwap: &swap2Gi,
		},
		{
			name:             "NoSwap node omits un-enforced swap from container and pod status",
			gateEnabled:      true,
			nodeSwapBehavior: kubetypes.NoSwap,
			actuatedSwap:     &swap512Mi, podCgroupSwap: &swap2Gi,
		},
		{
			name:              "reports actuated container swap and pod cgroup swap",
			gateEnabled:       true,
			nodeSwapBehavior:  kubetypes.WorkloadControlledSwap,
			actuatedSwap:      &swap512Mi,
			podCgroupSwap:     &swap2Gi,
			wantContainerSwap: &swap512Mi,
			wantPodStatusSwap: &swap2Gi,
		},
		{
			name:              "deferred resize: status keeps the last actuated values, not the allocated ones",
			gateEnabled:       true,
			nodeSwapBehavior:  kubetypes.WorkloadControlledSwap,
			actuatedSwap:      &swap512Mi,
			podCgroupSwap:     &swap1536Mi,
			wantContainerSwap: &swap512Mi,
			wantPodStatusSwap: &swap1536Mi,
		},
		{
			name:              "pod-level swap added by a deferred resize is omitted while the pod cgroup is still max",
			gateEnabled:       true,
			nodeSwapBehavior:  kubetypes.WorkloadControlledSwap,
			actuatedSwap:      &swap512Mi,
			podCgroupSwap:     nil,
			wantContainerSwap: &swap512Mi,
			wantPodStatusSwap: nil,
		},
		{
			name:              "no actuated record omits container swap rather than report the allocated value",
			gateEnabled:       true,
			nodeSwapBehavior:  kubetypes.WorkloadControlledSwap,
			actuatedSwap:      nil,
			podCgroupSwap:     &swap2Gi,
			wantContainerSwap: nil,
			wantPodStatusSwap: &swap2Gi,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tCtx := ktesting.Init(t)
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.PodLevelResources, true)
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodLevelResourcesVerticalScaling, true)
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.WorkloadControlledSwap, tc.gateEnabled)

			testKubelet := newTestKubelet(t, false)
			defer testKubelet.Cleanup()
			kl := testKubelet.kubelet
			testKubelet.fakeRuntime.SwapBehavior = map[string]kubetypes.SwapBehavior{
				"":   tc.nodeSwapBehavior,
				"c1": tc.nodeSwapBehavior,
			}

			pod := &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID:       "swap-status-pod",
					Name:      "swap-status-pod",
					Namespace: "default",
				},
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("4Gi"),
							v1.ResourceSwap:   swap2Gi,
						},
					},
					Containers: []v1.Container{{
						Name:  "c1",
						Image: "img",
						Resources: v1.ResourceRequirements{
							Limits: v1.ResourceList{
								v1.ResourceMemory: resource.MustParse("2Gi"),
								v1.ResourceSwap:   swap1Gi,
							},
						},
					}},
				},
				Status: v1.PodStatus{
					Phase: v1.PodRunning,
				},
			}

			if tc.actuatedSwap != nil {
				actuated := pod.Spec.Containers[0].Resources.DeepCopy()
				actuated.Limits[v1.ResourceSwap] = *tc.actuatedSwap
				require.NoError(t, kl.actuatedState.SetContainerResources(tCtx.Logger(), pod.UID, "c1", podutil.Containers, *actuated))
			}
			podSwapConfig := &cm.ResourceConfig{}
			if tc.podCgroupSwap != nil {
				limit := tc.podCgroupSwap.Value()
				cm.SetSwapLimit(podSwapConfig, &limit)
			} else {
				cm.SetSwapLimit(podSwapConfig, nil)
			}
			testKubelet.fakeContainerManager.PodContainerManager.PodCgroupConfigs = map[v1.ResourceName]*cm.ResourceConfig{
				v1.ResourceSwap: podSwapConfig,
			}

			criStatus := &kubecontainer.PodStatus{
				ID:        pod.UID,
				Name:      pod.Name,
				Namespace: pod.Namespace,
				ContainerStatuses: []*kubecontainer.Status{{
					ID:    kubecontainer.ContainerID{Type: "fake", ID: "c1-id"},
					Name:  "c1",
					State: kubecontainer.ContainerStateRunning,
				}},
			}

			apiStatus := kl.generateAPIPodStatus(tCtx, pod, criStatus, SyncPod)
			require.Len(t, apiStatus.ContainerStatuses, 1)
			require.NotNil(t, apiStatus.ContainerStatuses[0].Resources)
			gotContainerSwap, hasContainerSwap := apiStatus.ContainerStatuses[0].Resources.Limits[v1.ResourceSwap]
			if tc.wantContainerSwap == nil {
				assert.False(t, hasContainerSwap, "expected container status limits.swap to be omitted, got %s", gotContainerSwap.String())
			} else {
				require.True(t, hasContainerSwap, "expected container status limits.swap to be present")
				assert.True(t, tc.wantContainerSwap.Equal(gotContainerSwap), "got %v, want %v", gotContainerSwap, *tc.wantContainerSwap)
			}

			require.NotNil(t, apiStatus.Resources)
			gotPodSwap, hasPodSwap := apiStatus.Resources.Limits[v1.ResourceSwap]
			if tc.wantPodStatusSwap == nil {
				assert.False(t, hasPodSwap, "expected pod status limits.swap to be omitted, got %s", gotPodSwap.String())
			} else {
				require.True(t, hasPodSwap, "expected pod status limits.swap to be present")
				assert.True(t, tc.wantPodStatusSwap.Equal(gotPodSwap), "got %v, want %v", gotPodSwap, *tc.wantPodStatusSwap)
			}
		})
	}
}

func TestCheckCgroupNamespaceSupport(t *testing.T) {
	testCases := []struct {
		name         string
		gateEnabled  bool
		handlers     []kubecontainer.RuntimeHandler
		hostCgroupNS *bool
		expectedErr  string
	}{
		{
			name:         "unset",
			gateEnabled:  true,
			handlers:     []kubecontainer.RuntimeHandler{{Name: ""}},
			hostCgroupNS: nil,
		},
		{
			name:         "supported",
			gateEnabled:  true,
			handlers:     []kubecontainer.RuntimeHandler{{Name: "", SupportsCgroupNamespaces: true}},
			hostCgroupNS: new(true),
		},
		{
			name:         "unsupported",
			gateEnabled:  true,
			handlers:     []kubecontainer.RuntimeHandler{{Name: "", SupportsCgroupNamespaces: false}, {Name: "other", SupportsCgroupNamespaces: true}},
			hostCgroupNS: new(false),
			expectedErr:  `container "ctr" specifies hostCgroupNamespace, but the runtime handler "" does not support cgroup namespaces`,
		},
		{
			name:         "runtime does not report handlers",
			gateEnabled:  true,
			handlers:     nil,
			hostCgroupNS: new(true),
			expectedErr:  `container "ctr" specifies hostCgroupNamespace, but the runtime handler "" does not support cgroup namespaces`,
		},
		{
			name:         "gate disabled",
			gateEnabled:  false,
			handlers:     []kubecontainer.RuntimeHandler{{Name: "", SupportsCgroupNamespaces: true}},
			hostCgroupNS: new(true),
			expectedErr:  `container "ctr" specifies hostCgroupNamespace, but the CgroupNamespacesSupport feature gate is disabled on the kubelet`,
		},
		{
			name:         "gate disabled, unset",
			gateEnabled:  false,
			handlers:     []kubecontainer.RuntimeHandler{{Name: ""}},
			hostCgroupNS: nil,
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.CgroupNamespacesSupport, tc.gateEnabled)
			testKubelet := newTestKubelet(t, false /* controllerAttachDetachEnabled */)
			defer testKubelet.Cleanup()
			kl := testKubelet.kubelet
			kl.runtimeState.setRuntimeHandlers(tc.handlers)

			container := v1.Container{Name: "ctr", HostCgroupNamespace: tc.hostCgroupNS}
			pod := &v1.Pod{Spec: v1.PodSpec{Containers: []v1.Container{container}}}
			err := kl.checkCgroupNamespaceSupport(pod, &container)
			if tc.expectedErr == "" {
				assert.NoError(t, err)
			} else {
				assert.EqualError(t, err, tc.expectedErr)
			}
		})
	}
}

func TestConvertStatusToAPIStatusFirstStartFailurePreservesVolumeMounts(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DynamicNodeLocalEphemeralVolumes, true)
	tCtx := ktesting.Init(t)
	testKubelet := newTestKubelet(t, false /* controllerAttachDetachEnabled */)
	defer testKubelet.Cleanup()

	pod := podWithUIDNameNs("first-start-uid", "test-pod", "test-namespace")
	pod.Spec = v1.PodSpec{
		Volumes: []v1.Volume{{Name: "vol1", VolumeSource: v1.VolumeSource{EmptyDir: &v1.EmptyDirVolumeSource{}}}},
		InitContainers: []v1.Container{{
			Name:  "init-rro",
			Image: "busybox",
			VolumeMounts: []v1.VolumeMount{{
				Name:      "vol1",
				MountPath: "/mnt/rro",
				ReadOnly:  true,
			}},
		}},
		Containers: []v1.Container{{
			Name:         "c-immutable",
			Image:        "busybox",
			VolumeMounts: []v1.VolumeMount{{Name: "vol1", MountPath: "/mnt/immutable"}},
		}},
		RestartPolicy: v1.RestartPolicyOnFailure,
	}

	// Step 1: Pod sandbox ready before CreateContainer populates Waiting(PodInitializing) with VolumeMounts.
	initialStatus := testKubelet.kubelet.convertStatusToAPIStatus(tCtx, pod, &kubecontainer.PodStatus{
		ID:        pod.UID,
		Name:      pod.Name,
		Namespace: pod.Namespace,
	}, v1.PodStatus{}, false)
	require.Len(t, initialStatus.InitContainerStatuses, 1)
	require.Len(t, initialStatus.InitContainerStatuses[0].VolumeMounts, 1)
	require.Len(t, initialStatus.ContainerStatuses, 1)
	assert.Equal(t, "c-immutable", initialStatus.ContainerStatuses[0].Name)
	require.Len(t, initialStatus.ContainerStatuses[0].VolumeMounts, 1)
	assert.Equal(t, "/mnt/immutable", initialStatus.ContainerStatuses[0].VolumeMounts[0].MountPath)

	// Step 2: Resource-only actuatedState entry (Image == "", e.g. V1 checkpoint upgrade before
	// InitializeActuatedPod runs) populates VolumeMounts from pod.Spec even when ContainerID changed
	// or oldStatus was Waiting with empty VolumeMounts.
	require.NoError(t, testKubelet.kubelet.actuatedState.SetContainerResources(tCtx.Logger(), pod.UID, "c-immutable", podutil.Containers, v1.ResourceRequirements{}))
	oldDiffCID := v1.PodStatus{
		ContainerStatuses: []v1.ContainerStatus{{
			Name:        "c-immutable",
			ContainerID: "test://old-cid",
			State:       v1.ContainerState{Running: &v1.ContainerStateRunning{}},
		}},
	}
	v1RunningDiffCID := testKubelet.kubelet.convertStatusToAPIStatus(tCtx, pod, &kubecontainer.PodStatus{
		ID:        pod.UID,
		Name:      pod.Name,
		Namespace: pod.Namespace,
		ContainerStatuses: []*kubecontainer.Status{{
			ID:    kubecontainer.ContainerID{Type: "test", ID: "new-cid"},
			Name:  "c-immutable",
			Image: "busybox",
			State: kubecontainer.ContainerStateRunning,
		}},
	}, oldDiffCID, false)
	require.Len(t, v1RunningDiffCID.ContainerStatuses, 1)
	assert.Equal(t, initialStatus.ContainerStatuses[0].VolumeMounts, v1RunningDiffCID.ContainerStatuses[0].VolumeMounts,
		"in-spec running container with resource-only actuated record and changed ContainerID must build VolumeMounts from spec")

	oldWaitingNoMounts := v1.PodStatus{
		ContainerStatuses: []v1.ContainerStatus{{
			Name:  "c-immutable",
			State: v1.ContainerState{Waiting: &v1.ContainerStateWaiting{Reason: "Unallocated"}},
		}},
	}
	createdStatus := testKubelet.kubelet.convertStatusToAPIStatus(tCtx, pod, &kubecontainer.PodStatus{
		ID:        pod.UID,
		Name:      pod.Name,
		Namespace: pod.Namespace,
		ContainerStatuses: []*kubecontainer.Status{{
			ID:    kubecontainer.ContainerID{Type: "test", ID: "created-cid"},
			Name:  "c-immutable",
			Image: "busybox",
			State: kubecontainer.ContainerStateCreated,
		}},
	}, oldWaitingNoMounts, false)
	require.Len(t, createdStatus.ContainerStatuses, 1)
	assert.Equal(t, initialStatus.ContainerStatuses[0].VolumeMounts, createdStatus.ContainerStatuses[0].VolumeMounts,
		"in-spec container with resource-only actuated record and old Waiting status must build VolumeMounts from spec")

	// Step 3: Containers still in pod.Spec retain their actuated VolumeMounts on exit, while a
	// removed dynamic container (c-removed) drops ContainerStatus.VolumeMounts immediately on exit
	// even if actuatedState still records its VolumeMounts (before reconcileNonRunningActuatedContainers runs).
	require.NoError(t, testKubelet.kubelet.actuatedState.SetContainer(tCtx.Logger(), pod.UID, podutil.InitContainers, pod.Spec.InitContainers[0]))
	require.NoError(t, testKubelet.kubelet.actuatedState.SetContainer(tCtx.Logger(), pod.UID, podutil.Containers, pod.Spec.Containers[0]))
	require.NoError(t, testKubelet.kubelet.actuatedState.SetContainer(tCtx.Logger(), pod.UID, podutil.Containers, v1.Container{
		Name:         "c-removed",
		Image:        "busybox",
		VolumeMounts: []v1.VolumeMount{{Name: "vol1", MountPath: "/mnt/removed"}},
	}))
	runningOld := *createdStatus
	runningOld.ContainerStatuses = append(runningOld.ContainerStatuses, v1.ContainerStatus{
		Name:         "c-removed",
		ContainerID:  "test://ran-removed",
		VolumeMounts: []v1.VolumeMountStatus{{Name: "vol1", MountPath: "/mnt/removed"}},
	})
	exitedStatus := testKubelet.kubelet.convertStatusToAPIStatus(tCtx, pod, &kubecontainer.PodStatus{
		ID:        pod.UID,
		Name:      pod.Name,
		Namespace: pod.Namespace,
		ContainerStatuses: []*kubecontainer.Status{
			{
				ID:       kubecontainer.ContainerID{Type: "test", ID: "ran-init"},
				Name:     "init-rro",
				Image:    "busybox",
				State:    kubecontainer.ContainerStateExited,
				ExitCode: 0,
			},
			{
				ID:       kubecontainer.ContainerID{Type: "test", ID: "ran-imm"},
				Name:     "c-immutable",
				Image:    "busybox",
				State:    kubecontainer.ContainerStateExited,
				ExitCode: 0,
			},
			{
				ID:       kubecontainer.ContainerID{Type: "test", ID: "ran-removed"},
				Name:     "c-removed",
				Image:    "busybox",
				State:    kubecontainer.ContainerStateExited,
				ExitCode: 0,
			},
		},
	}, runningOld, false)
	require.Len(t, exitedStatus.InitContainerStatuses, 1)
	assert.Equal(t, initialStatus.InitContainerStatuses[0].VolumeMounts, exitedStatus.InitContainerStatuses[0].VolumeMounts,
		"completed initContainer must preserve InitContainerStatuses.VolumeMounts")
	require.Len(t, exitedStatus.ContainerStatuses, 2)
	assert.Equal(t, "c-immutable", exitedStatus.ContainerStatuses[0].Name)
	assert.Equal(t, initialStatus.ContainerStatuses[0].VolumeMounts, exitedStatus.ContainerStatuses[0].VolumeMounts,
		"completed container in pod.Spec must preserve ContainerStatus.VolumeMounts")
	assert.Equal(t, "c-removed", exitedStatus.ContainerStatuses[1].Name)
	assert.Empty(t, exitedStatus.ContainerStatuses[1].VolumeMounts,
		"exited removed container must report no VolumeMounts even before reconcileNonRunningActuatedContainers clears actuatedState")

	// Step 4: A removed container with [Exited (newer), Unknown (older)] retains VolumeMounts while
	// the older instance is still Unknown/Running, and drops them once no Running/Unknown instance remains.
	now := time.Now()
	multiInstanceRemoved := testKubelet.kubelet.convertStatusToAPIStatus(tCtx, pod, &kubecontainer.PodStatus{
		ID:        pod.UID,
		Name:      pod.Name,
		Namespace: pod.Namespace,
		ContainerStatuses: []*kubecontainer.Status{
			{
				ID:        kubecontainer.ContainerID{Type: "test", ID: "removed-newer-exited"},
				Name:      "c-removed",
				Image:     "busybox",
				State:     kubecontainer.ContainerStateExited,
				CreatedAt: now,
			},
			{
				ID:        kubecontainer.ContainerID{Type: "test", ID: "removed-older-unknown"},
				Name:      "c-removed",
				Image:     "busybox",
				State:     kubecontainer.ContainerStateUnknown,
				CreatedAt: now.Add(-time.Minute),
			},
		},
	}, runningOld, false)
	require.Len(t, multiInstanceRemoved.ContainerStatuses, 2)
	assert.Equal(t, "c-removed", multiInstanceRemoved.ContainerStatuses[1].Name)
	assert.Equal(t, []v1.VolumeMountStatus{{Name: "vol1", MountPath: "/mnt/removed"}}, multiInstanceRemoved.ContainerStatuses[1].VolumeMounts,
		"removed container with an older Unknown instance must keep VolumeMounts until all instances stop")

	// Step 5: Running removed container with ImageVolumeWithDigest enabled preserves VolumeStatus.Image.ImageRef
	// from oldStatus even after the OCI Image volume has been removed from pod.Spec.Volumes.
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ImageVolume, true)
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ImageVolumeWithDigest, true)
	expectedImgMounts := []v1.VolumeMountStatus{{
		Name:      "removed-img-vol",
		MountPath: "/mnt/img",
		VolumeStatus: &v1.VolumeStatus{
			Image: &v1.ImageVolumeStatus{ImageRef: "registry.k8s.io/example@sha256:123456"},
		},
	}}
	imgOld := v1.PodStatus{
		ContainerStatuses: []v1.ContainerStatus{{
			Name:         "c-removed-img",
			ContainerID:  "test://removed-img-cid",
			State:        v1.ContainerState{Running: &v1.ContainerStateRunning{}},
			VolumeMounts: expectedImgMounts,
		}},
	}
	require.NoError(t, testKubelet.kubelet.actuatedState.SetContainer(tCtx.Logger(), pod.UID, podutil.Containers, v1.Container{
		Name:         "c-removed-img",
		Image:        "busybox",
		VolumeMounts: []v1.VolumeMount{{Name: "removed-img-vol", MountPath: "/mnt/img"}},
	}))
	removedImgRunning := testKubelet.kubelet.convertStatusToAPIStatus(tCtx, pod, &kubecontainer.PodStatus{
		ID:        pod.UID,
		Name:      pod.Name,
		Namespace: pod.Namespace,
		ContainerStatuses: []*kubecontainer.Status{{
			ID:    kubecontainer.ContainerID{Type: "test", ID: "removed-img-cid"},
			Name:  "c-removed-img",
			Image: "busybox",
			State: kubecontainer.ContainerStateRunning,
		}},
	}, imgOld, false)
	require.Len(t, removedImgRunning.ContainerStatuses, 2)
	assert.Equal(t, "c-removed-img", removedImgRunning.ContainerStatuses[1].Name)
	assert.Equal(t, expectedImgMounts, removedImgRunning.ContainerStatuses[1].VolumeMounts,
		"running removed container must preserve VolumeStatus.Image.ImageRef when image volume was removed from pod.Spec")

	// Step 5b: Joint container + Image volume removal where oldStatus had not yet recorded ImageRef
	// populates ImageRef via actuatedState.GetPodVolumes without mutating oldStatus.VolumeMounts in place.
	require.NoError(t, testKubelet.kubelet.actuatedState.SetPodVolume(tCtx.Logger(), pod.UID, v1.Volume{
		Name:         "removed-img-vol",
		VolumeSource: v1.VolumeSource{Image: &v1.ImageVolumeSource{Reference: "registry.k8s.io/example:v1"}},
	}))
	imgOldNoDigest := v1.PodStatus{
		ContainerStatuses: []v1.ContainerStatus{{
			Name:         "c-removed-img",
			ContainerID:  "test://removed-img-cid",
			State:        v1.ContainerState{Running: &v1.ContainerStateRunning{}},
			VolumeMounts: []v1.VolumeMountStatus{{Name: "removed-img-vol", MountPath: "/mnt/img"}},
		}},
	}
	jointRemovedImg := testKubelet.kubelet.convertStatusToAPIStatus(tCtx, pod, &kubecontainer.PodStatus{
		ID:        pod.UID,
		Name:      pod.Name,
		Namespace: pod.Namespace,
		ContainerStatuses: []*kubecontainer.Status{{
			ID:    kubecontainer.ContainerID{Type: "test", ID: "removed-img-cid"},
			Name:  "c-removed-img",
			Image: "busybox",
			State: kubecontainer.ContainerStateRunning,
			Mounts: []kubecontainer.Mount{{
				ContainerPath: "/mnt/img",
				Image:         &runtimeapi.ImageSpec{Image: "registry.k8s.io/example:v1", ImageRef: "registry.k8s.io/example@sha256:abcdef"},
			}},
		}},
	}, imgOldNoDigest, false)
	require.Len(t, jointRemovedImg.ContainerStatuses, 2)
	require.NotNil(t, jointRemovedImg.ContainerStatuses[1].VolumeMounts[0].VolumeStatus)
	assert.Equal(t, "registry.k8s.io/example@sha256:abcdef", jointRemovedImg.ContainerStatuses[1].VolumeMounts[0].VolumeStatus.Image.ImageRef)
	assert.Nil(t, imgOldNoDigest.ContainerStatuses[0].VolumeMounts[0].VolumeStatus,
		"populating ImageRef on a removed container must not mutate oldStatus.VolumeMounts in place")

	// Step 5c: An in-spec container preserves oldStatus's VolumeStatus.Image.ImageRef when CRI status
	// transiently omits Mounts (e.g. ContainerStateUnknown).
	podWithImgSpec := pod.DeepCopy()
	podWithImgSpec.Spec.Volumes = append(podWithImgSpec.Spec.Volumes, v1.Volume{
		Name:         "spec-img-vol",
		VolumeSource: v1.VolumeSource{Image: &v1.ImageVolumeSource{Reference: "registry.k8s.io/example:v1"}},
	})
	podWithImgSpec.Spec.Containers[0].VolumeMounts = []v1.VolumeMount{{Name: "spec-img-vol", MountPath: "/mnt/spec-img"}}
	require.NoError(t, testKubelet.kubelet.actuatedState.SetContainer(tCtx.Logger(), podWithImgSpec.UID, podutil.Containers, podWithImgSpec.Spec.Containers[0]))
	inSpecImgOld := v1.PodStatus{
		ContainerStatuses: []v1.ContainerStatus{{
			Name:        "c-immutable",
			ContainerID: "test://c-immutable-cid",
			State:       v1.ContainerState{Running: &v1.ContainerStateRunning{}},
			VolumeMounts: []v1.VolumeMountStatus{{
				Name:      "spec-img-vol",
				MountPath: "/mnt/spec-img",
				VolumeStatus: &v1.VolumeStatus{
					Image: &v1.ImageVolumeStatus{ImageRef: "registry.k8s.io/example@sha256:abcdef"},
				},
			}},
		}},
	}
	unknownImgStatus := testKubelet.kubelet.convertStatusToAPIStatus(tCtx, podWithImgSpec, &kubecontainer.PodStatus{
		ID:        podWithImgSpec.UID,
		Name:      podWithImgSpec.Name,
		Namespace: podWithImgSpec.Namespace,
		ContainerStatuses: []*kubecontainer.Status{{
			ID:    kubecontainer.ContainerID{Type: "test", ID: "c-immutable-cid"},
			Name:  "c-immutable",
			Image: "busybox",
			State: kubecontainer.ContainerStateUnknown,
		}},
	}, inSpecImgOld, false)
	require.Len(t, unknownImgStatus.ContainerStatuses, 1)
	require.NotNil(t, unknownImgStatus.ContainerStatuses[0].VolumeMounts[0].VolumeStatus)
	assert.Equal(t, "registry.k8s.io/example@sha256:abcdef", unknownImgStatus.ContainerStatuses[0].VolumeMounts[0].VolumeStatus.Image.ImageRef,
		"in-spec container must preserve oldStatus VolumeStatus.Image.ImageRef across ContainerStateUnknown")
}
