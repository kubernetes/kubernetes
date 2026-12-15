/*
Copyright 2024 The Kubernetes Authors.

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

package plugin

import (
	"fmt"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"k8s.io/ktesting"
	drahealthv1 "k8s.io/kubelet/pkg/apis/dra-health/v1"
	drahealthv1alpha1 "k8s.io/kubelet/pkg/apis/dra-health/v1alpha1"
	drapbv1 "k8s.io/kubelet/pkg/apis/dra/v1"
	drapbv1beta1 "k8s.io/kubelet/pkg/apis/dra/v1beta1"
)

func TestValidateSupportedServices(t *testing.T) {
	pm := &DRAPluginManager{}
	for name, tc := range map[string]struct {
		supportedServices []string
		want              string
		wantErr           bool
	}{
		"empty": {
			supportedServices: nil,
			wantErr:           true,
		},
		"unsupported": {
			supportedServices: []string{"v1alpha1.DRAPlugin"},
			wantErr:           true,
		},
		"only-v1beta1": {
			supportedServices: []string{drapbv1beta1.DRAPluginService},
			want:              drapbv1beta1.DRAPluginService,
		},
		"only-v1": {
			supportedServices: []string{drapbv1.DRAPluginService},
			want:              drapbv1.DRAPluginService,
		},
		"v1-then-v1beta1-picks-v1": {
			supportedServices: []string{drapbv1.DRAPluginService, drapbv1beta1.DRAPluginService},
			want:              drapbv1.DRAPluginService,
		},
		"v1beta1-then-v1-picks-v1": {
			supportedServices: []string{drapbv1beta1.DRAPluginService, drapbv1.DRAPluginService},
			want:              drapbv1.DRAPluginService,
		},
	} {
		t.Run(name, func(t *testing.T) {
			got, err := pm.validateSupportedServices("test-driver", tc.supportedServices)
			if tc.wantErr {
				require.Error(t, err)
				return
			}
			require.NoError(t, err)
			if got != tc.want {
				t.Errorf("validateSupportedServices(%v) = %q, want %q", tc.supportedServices, got, tc.want)
			}
		})
	}
}

func TestPickHealthService(t *testing.T) {
	for name, tc := range map[string]struct {
		supportedServices []string
		want              string
	}{
		"none": {
			supportedServices: []string{"v1beta1.DRAPlugin"},
			want:              "",
		},
		"empty": {
			supportedServices: nil,
			want:              "",
		},
		// Drivers which shipped before v1 existed only serve v1alpha1.
		// The kubelet keeps consuming it for three releases of transition,
		// see healthServicesSupportedByKubelet.
		"only-v1alpha1": {
			supportedServices: []string{"v1beta1.DRAPlugin", drahealthv1alpha1.DRAResourceHealthService},
			want:              drahealthv1alpha1.DRAResourceHealthService,
		},
		"only-v1": {
			supportedServices: []string{"v1beta1.DRAPlugin", drahealthv1.DRAResourceHealthService},
			want:              drahealthv1.DRAResourceHealthService,
		},
		"both-picks-v1": {
			supportedServices: []string{drahealthv1alpha1.DRAResourceHealthService, drahealthv1.DRAResourceHealthService},
			want:              drahealthv1.DRAResourceHealthService,
		},
	} {
		t.Run(name, func(t *testing.T) {
			if got := pickHealthService(tc.supportedServices); got != tc.want {
				t.Errorf("pickHealthService(%v) = %q, want %q", tc.supportedServices, got, tc.want)
			}
		})
	}
}

func TestAddSameName(t *testing.T) {
	tCtx := ktesting.Init(t)
	// name will have a random value to avoid conflicts
	driverName := fmt.Sprintf("dummy-driver-%d", rand.IntN(10000))

	// ensure the plugin we are using is registered
	draPlugins := NewDRAPluginManager(tCtx, nil, nil, nil, 0)
	tCtx.ExpectNoError(draPlugins.add(driverName, "old.sock", "", "", defaultClientCallTimeout), "add first plugin")
	p, err := draPlugins.GetPlugin(driverName)
	tCtx.ExpectNoError(err, "get first plugin")

	// Same name, same endpoint -> error.
	require.Error(tCtx, draPlugins.add(driverName, "old.sock", "", "", defaultClientCallTimeout))

	tCtx.ExpectNoError(draPlugins.add(driverName, "new.sock", "", "", defaultClientCallTimeout), "add second plugin")
	p2, err := draPlugins.GetPlugin(driverName)
	tCtx.ExpectNoError(err, "get second plugin")
	if p == p2 {
		tCtx.Fatal("expected to get second plugin, got first one again")
	}

	// Remove old plugin.
	draPlugins.remove(p.driverName, p.endpoint)
	plugin, err := draPlugins.GetPlugin(driverName)

	// Now we should have p2 left.
	tCtx.ExpectNoError(err, "get plugin")
	if p2 != plugin {
		tCtx.Fatal("expected to get second plugin again, got something else")
	}
}

func TestDelete(t *testing.T) {
	tCtx := ktesting.Init(t)
	driverName := fmt.Sprintf("dummy-driver-%d", rand.IntN(10000))
	socketFile := "dra.sock"

	// ensure the plugin we are using is registered
	draPlugins := NewDRAPluginManager(tCtx, nil, nil, &mockStreamHandler{}, 0)
	tCtx.ExpectNoError(draPlugins.add(driverName, "dra.sock", "", "", defaultClientCallTimeout), "add plugin")

	draPlugins.remove(driverName, socketFile)

	_, err := draPlugins.GetPlugin(driverName)
	require.Error(t, err, "plugin should not exist after being removed")
}

func TestValidateDriverName(t *testing.T) {
	longName := strings.Repeat("a", 64)
	for _, tt := range []struct {
		name       string
		driverName string
		wantErr    bool
	}{
		{"empty", "", true},
		{"with-slash", "../evil", true},
		{"with-space", "evil driver", true},
		{"too-long", longName, true},
		{"legal", "gpu.example.com", false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			err := validateDriverName(tt.driverName)
			if tt.wantErr {
				require.Error(t, err)
			} else {
				require.NoError(t, err)
			}
		})
	}
}

func TestValidateEndpoint(t *testing.T) {
	longEndpoint := "/" + strings.Repeat("a", 108)
	for _, tt := range []struct {
		name     string
		endpoint string
	}{
		{"empty", ""},
		{"relative", "plugin.sock"},
		{"too-long", longEndpoint},
		// gRPC parses "unix:"+endpoint via url.Parse, which percent-decodes
		// and interprets '?', '#', and a leading '//'. Endpoints that
		// change shape under url.Parse must be rejected.
		{"percent-encoded-dotdot", "/plugins/%2e%2e/%2e%2e/run/evil.sock"},
		{"with-authority", "//host/path"},
		{"with-query", "/plugins/foo/dra.sock?x=1"},
		{"with-fragment", "/plugins/foo/dra.sock#frag"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			require.Error(t, validateEndpoint(tt.endpoint))
		})
	}
}
