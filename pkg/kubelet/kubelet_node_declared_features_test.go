/*
Copyright 2025 The Kubernetes Authors.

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
	"maps"
	goruntime "runtime"
	"slices"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	v1 "k8s.io/api/core/v1"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/component-base/featuregate"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	ndf "k8s.io/component-helpers/nodedeclaredfeatures"
	ndffeatures "k8s.io/component-helpers/nodedeclaredfeatures/features"
	"k8s.io/kubernetes/pkg/features"
	kubecontainer "k8s.io/kubernetes/pkg/kubelet/container"
)

func TestRegisteredFeatureDiscovery(t *testing.T) {
	gateSpecs := utilfeature.DefaultFeatureGate.DeepCopy().GetAll()

	discover := func(t *testing.T, gates featuregatetesting.FeatureOverrides, runtimeFeatures *ndf.RuntimeFeatures) []string {
		featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, gates)
		testKubelet := newTestKubelet(t, false /* controllerAttachDetachEnabled */)
		defer testKubelet.Cleanup()
		kubelet := testKubelet.kubelet
		kubelet.nodeDeclaredFeaturesFramework = ndf.New(ndffeatures.AllFeatures)
		if runtimeFeatures != nil {
			kubelet.runtimeState.setRuntimeFeatures(&kubecontainer.RuntimeFeatures{
				UserNamespacesHostNetwork: runtimeFeatures.UserNamespacesHostNetwork,
				MountOptions:              runtimeFeatures.MountOptions,
				CgroupMountMode:           runtimeFeatures.CgroupMountMode,
				PodNetworkIsolated:        runtimeFeatures.PodNetworkIsolated,
			})
		}
		return kubelet.discoverNodeDeclaredFeatures()
	}

	for _, feature := range ndffeatures.AllFeatures {
		t.Run(feature.Name(), func(t *testing.T) {
			reqs := feature.Requirements()
			if rf := reqs.RequiredRuntimeFeatures; rf != nil {
				// Only the runtime features that discover sets on the kubelet's runtime state are
				// reported, so a feature requiring any other runtime feature can't be discovered.
				reported := ndf.RuntimeFeatures{UserNamespacesHostNetwork: rf.UserNamespacesHostNetwork, MountOptions: rf.MountOptions, CgroupMountMode: rf.CgroupMountMode, PodNetworkIsolated: rf.PodNetworkIsolated}
				if *rf != reported {
					t.Skipf("the kubelet doesn't report all of the runtime features %s requires: %+v", feature.Name(), *rf)
				}
			}
			allGatesOn := featuregatetesting.FeatureOverrides{}
			for _, gate := range reqs.EnabledFeatureGates {
				require.Contains(t, gateSpecs, featuregate.Feature(gate), "unknown feature gate")
				allGatesOn[featuregate.Feature(gate)] = true
			}

			osSupported := len(reqs.SupportedOperatingSystems) == 0 || slices.Contains(reqs.SupportedOperatingSystems, goruntime.GOOS)
			if !osSupported {
				t.Run("unsupported operating system", func(t *testing.T) {
					assert.NotContains(t, discover(t, allGatesOn, reqs.RequiredRuntimeFeatures), feature.Name())
				})
				return
			}

			t.Run("requirements met", func(t *testing.T) {
				assert.Contains(t, discover(t, allGatesOn, reqs.RequiredRuntimeFeatures), feature.Name())
			})

			for _, gate := range reqs.EnabledFeatureGates {
				if gateSpecs[featuregate.Feature(gate)].LockToDefault {
					continue
				}
				t.Run(gate+" disabled", func(t *testing.T) {
					gates := maps.Clone(allGatesOn)
					gates[featuregate.Feature(gate)] = false
					assert.NotContains(t, discover(t, gates, reqs.RequiredRuntimeFeatures), feature.Name())
				})
			}

			if reqs.RequiredRuntimeFeatures != nil {
				t.Run("runtime features missing", func(t *testing.T) {
					assert.NotContains(t, discover(t, allGatesOn, nil), feature.Name())
				})
			}
		})
	}
}

func TestCgroupNamespacesSupportFeatureDiscovery(t *testing.T) {
	for _, tc := range []struct {
		name            string
		operatingSystem string
		gateEnabled     bool
		handlers        []kubecontainer.RuntimeHandler
		expected        bool
	}{
		{name: "gate disabled", operatingSystem: string(v1.Linux), gateEnabled: false, handlers: []kubecontainer.RuntimeHandler{{Name: "", SupportsCgroupNamespaces: true}}, expected: false},
		{name: "default handler supports cgroupns", operatingSystem: string(v1.Linux), gateEnabled: true, handlers: []kubecontainer.RuntimeHandler{{Name: "", SupportsCgroupNamespaces: true}}, expected: true},
		{name: "only a non-default handler supports cgroupns", operatingSystem: string(v1.Linux), gateEnabled: true, handlers: []kubecontainer.RuntimeHandler{{Name: ""}, {Name: "other", SupportsCgroupNamespaces: true}}, expected: false},
		{name: "runtime does not report handlers", operatingSystem: string(v1.Linux), gateEnabled: true, handlers: nil, expected: false},
		{name: "windows does not support cgroupns", operatingSystem: string(v1.Windows), gateEnabled: true, handlers: []kubecontainer.RuntimeHandler{{Name: "", SupportsCgroupNamespaces: true}}, expected: false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.CgroupNamespacesSupport, tc.gateEnabled)
			testKubelet := newTestKubelet(t, false /* controllerAttachDetachEnabled */)
			defer testKubelet.Cleanup()
			kubelet := testKubelet.kubelet
			kubelet.nodeDeclaredFeaturesFramework = ndf.New(ndffeatures.AllFeatures)
			kubelet.runtimeState.setRuntimeHandlers(tc.handlers)

			declared := kubelet.discoverNodeDeclaredFeaturesForOS(tc.operatingSystem)
			if tc.expected {
				assert.Contains(t, declared, "CgroupNamespacesSupport")
			} else {
				assert.NotContains(t, declared, "CgroupNamespacesSupport")
			}
		})
	}
}

func TestNodeDeclaredFeaturesByOperatingSystem(t *testing.T) {
	gateSpecs := utilfeature.DefaultFeatureGate.DeepCopy().GetAll()
	allGatesOn := featuregatetesting.FeatureOverrides{}
	for _, feature := range ndffeatures.AllFeatures {
		for _, gate := range feature.Requirements().EnabledFeatureGates {
			if !gateSpecs[featuregate.Feature(gate)].LockToDefault {
				allGatesOn[featuregate.Feature(gate)] = true
			}
		}
	}

	newDiscoveringKubelet := func(t *testing.T, withRuntimeFeatures bool) *Kubelet {
		testKubelet := newTestKubelet(t, false /* controllerAttachDetachEnabled */)
		t.Cleanup(testKubelet.Cleanup)
		kl := testKubelet.kubelet
		kl.nodeDeclaredFeaturesFramework = ndf.New(ndffeatures.AllFeatures)
		if withRuntimeFeatures {
			kl.runtimeState.setRuntimeFeatures(&kubecontainer.RuntimeFeatures{
				UserNamespacesHostNetwork: true,
				MountOptions:              true,
				SeccompProfileOCI:         true,
				CgroupMountMode:           true,
				PodNetworkIsolated:        true,
			})
			kl.runtimeState.setRuntimeHandlers([]kubecontainer.RuntimeHandler{{Name: "", SupportsCgroupNamespaces: true}})
		}
		return kl
	}

	t.Run("windows default gates exclude linux-only features", func(t *testing.T) {
		kl := newDiscoveringKubelet(t, false)
		declared := kl.discoverNodeDeclaredFeaturesForOS(string(v1.Windows))

		assert.Contains(t, declared, string(features.ExtendWebSocketsToKubelet))
		assert.Contains(t, declared, string(features.RestartAllContainersOnContainerExits))
		assert.Contains(t, declared, string(features.PodCertificateMLDSA))

		assert.NotContains(t, declared, string(features.InPlacePodLevelResourcesVerticalScaling))
		assert.NotContains(t, declared, string(features.InPlacePodVerticalScalingInitContainers))
		assert.NotContains(t, declared, string(features.InPlacePodVerticalScalingMemoryBackedVolumes))
		assert.NotContains(t, declared, "DRAExtraNodeAllocatableResources")
		assert.NotContains(t, declared, string(features.DRAOptionalNodeOperations))
		assert.NotContains(t, declared, string(features.PerPodPIDLimit))
		assert.NotContains(t, declared, string(features.DynamicContainers))
	})

	t.Run("windows with all gates and runtime features still excludes linux-only features", func(t *testing.T) {
		featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, allGatesOn)
		kl := newDiscoveringKubelet(t, true)
		declared := kl.discoverNodeDeclaredFeaturesForOS(string(v1.Windows))

		expectedWindowsFeatures := []string{
			string(features.DynamicNodeLocalEphemeralVolumes),
			string(features.ExtendWebSocketsToKubelet),
			string(features.NetworkIsolatedPods),
			string(features.PodCertificateMLDSA),
			string(features.RestartAllContainersOnContainerExits),
		}
		assert.Equal(t, expectedWindowsFeatures, declared)
	})

	t.Run("linux with all gates and runtime features includes all registered features", func(t *testing.T) {
		featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, allGatesOn)
		kl := newDiscoveringKubelet(t, true)
		declared := kl.discoverNodeDeclaredFeaturesForOS(string(v1.Linux))

		for _, feature := range ndffeatures.AllFeatures {
			assert.Contains(t, declared, feature.Name())
		}
	})
}
