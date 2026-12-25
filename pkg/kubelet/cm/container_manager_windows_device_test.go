//go:build windows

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
	"os"
	"path/filepath"
	"testing"

	cadvisorapi "github.com/google/cadvisor/lib/model"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	"k8s.io/klog/v2"
	"k8s.io/klog/v2/ktesting"
	pluginapi "k8s.io/kubelet/pkg/apis/deviceplugin/v1beta1"
	"k8s.io/kubernetes/pkg/features"
	"k8s.io/kubernetes/pkg/kubelet/cadvisor"
	cadvisortest "k8s.io/kubernetes/pkg/kubelet/cadvisor/testing"
	"k8s.io/kubernetes/pkg/kubelet/cm/devicemanager"
	"k8s.io/kubernetes/pkg/kubelet/cm/topologymanager"
	"k8s.io/kubernetes/pkg/kubelet/cm/topologymanager/bitmask"
	"k8s.io/kubernetes/pkg/kubelet/lifecycle"
)

type fakeMachineInfoCadvisor struct {
	cadvisor.Interface
	machineInfo *cadvisorapi.MachineInfo
}

func (f *fakeMachineInfoCadvisor) MachineInfo(_ klog.Logger) (*cadvisorapi.MachineInfo, error) {
	return f.machineInfo, nil
}

type stubWindowsDeviceManager struct {
	devicemanager.Manager
	updateAllocatedCalls int
}

func (s *stubWindowsDeviceManager) UpdateAllocatedDevices(_ klog.Logger) {
	s.updateAllocatedCalls++
}

func TestUpdateAllocatedDevicesWindows(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	stub := &stubWindowsDeviceManager{}
	cm := &containerManagerImpl{deviceManager: stub}

	cm.UpdateAllocatedDevices(logger)
	assert.Equal(t, 1, stub.updateAllocatedCalls, "UpdateAllocatedDevices should delegate to deviceManager")
}

func TestNewContainerManagerWindowsPassesTopologyToDeviceManager(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.WindowsCPUAndMemoryAffinity, false)
	systemDrive := t.TempDir()
	require.NoError(t, os.MkdirAll(filepath.Join(systemDrive, "var", "lib", "kubelet", "device-plugins"), 0o755))
	t.Setenv("SYSTEMDRIVE", systemDrive)

	logger, tCtx := ktesting.NewTestContext(t)

	fakeCadvisor := &fakeMachineInfoCadvisor{
		Interface: &cadvisortest.Fake{},
		machineInfo: &cadvisorapi.MachineInfo{
			NumCores:       4,
			MemoryCapacity: 4 * 1024 * 1024 * 1024,
			Topology: []cadvisorapi.Node{
				{Id: 0, Memory: 2 * 1024 * 1024 * 1024, Cores: []cadvisorapi.Core{{Id: 0, Threads: []int{0, 1}}}},
				{Id: 1, Memory: 2 * 1024 * 1024 * 1024, Cores: []cadvisorapi.Core{{Id: 1, Threads: []int{2, 3}}}},
			},
		},
	}

	cmInterface, err := NewContainerManager(tCtx, nil, fakeCadvisor, NodeConfig{}, false, nil, nil)
	require.NoError(t, err)

	winCM, ok := cmInterface.(*containerManagerImpl)
	require.True(t, ok)

	dm, ok := winCM.deviceManager.(*devicemanager.ManagerImpl)
	require.True(t, ok)

	resourceName := "example.com/gpu"
	dm.PluginListAndWatchReceiver(logger, resourceName, &pluginapi.ListAndWatchResponse{
		Devices: []*pluginapi.Device{
			{
				ID:       "dev0",
				Health:   pluginapi.Healthy,
				Topology: &pluginapi.TopologyInfo{Nodes: []*pluginapi.NUMANode{{ID: 1}}},
			},
		},
	})

	pod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: "p", Namespace: "default", UID: "pod-uid"},
		Spec: v1.PodSpec{
			Containers: []v1.Container{{
				Name: "c",
				Resources: v1.ResourceRequirements{
					Limits: v1.ResourceList{v1.ResourceName(resourceName): resource.MustParse("1")},
				},
			}},
		},
	}
	hints := dm.GetTopologyHints(logger, pod, &pod.Spec.Containers[0], lifecycle.AddOperation)
	expectedMask, err := bitmask.NewBitMask(1)
	require.NoError(t, err)
	assert.Equal(t, map[string][]topologymanager.TopologyHint{
		resourceName: {
			{NUMANodeAffinity: expectedMask, Preferred: true},
		},
	}, hints)
}
