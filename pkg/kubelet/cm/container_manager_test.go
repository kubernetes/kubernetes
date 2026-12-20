//go:build linux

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

package cm

import (
	"testing"

	"github.com/stretchr/testify/require"
	pluginapi "k8s.io/kubelet/pkg/apis/deviceplugin/v1beta1"
	podresourcesapi "k8s.io/kubelet/pkg/apis/podresources/v1"
	"k8s.io/kubernetes/pkg/kubelet/cm/devicemanager"
)

func TestParsePercentage(t *testing.T) {
	testCases := []struct {
		name      string
		input     string
		expectErr bool
		expected  int64
	}{
		{
			name:      "valid zero percentage",
			input:     "0%",
			expected:  0,
			expectErr: false,
		},
		{
			name:      "valid mid percentage",
			input:     "50%",
			expected:  50,
			expectErr: false,
		},
		{
			name:      "valid max percentage",
			input:     "100%",
			expected:  100,
			expectErr: false,
		},
		{
			name:      "missing percentage sign",
			input:     "50",
			expectErr: true,
		},
		{
			name:      "negative percentage",
			input:     "-1%",
			expectErr: true,
		},
		{
			name:      "percentage greater than 100",
			input:     "101%",
			expectErr: true,
		},
		{
			name:      "non-numeric percentage",
			input:     "abc%",
			expectErr: true,
		},
		{
			name:      "empty string",
			input:     "",
			expectErr: true,
		},
	}

	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			result, err := parsePercentage(testCase.input)

			if testCase.expectErr {
				require.Error(t, err)
				return
			}

			require.NoError(t, err)
			require.Equal(t, testCase.expected, result)
		})
	}
}

func TestContainerDevicesFromResourceDeviceInstances(t *testing.T) {
	const resource = "example.com/gpu"
	devices := devicemanager.ResourceDeviceInstances{
		resource: {
			"no-topology":    {},
			"empty-topology": {Topology: &pluginapi.TopologyInfo{}},
			"with-topology": {Topology: &pluginapi.TopologyInfo{
				Nodes: []*pluginapi.NUMANode{{ID: 1}},
			}},
		},
	}

	require.ElementsMatch(t, []*podresourcesapi.ContainerDevices{
		{ResourceName: resource, DeviceIds: []string{"no-topology"}},
		{ResourceName: resource, DeviceIds: []string{"empty-topology"}},
		{ResourceName: resource, DeviceIds: []string{"with-topology"}, Topology: &podresourcesapi.TopologyInfo{
			Nodes: []*podresourcesapi.NUMANode{{ID: 1}},
		}},
	}, containerDevicesFromResourceDeviceInstances(devices))
}
