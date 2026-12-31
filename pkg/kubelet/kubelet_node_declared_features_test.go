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
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	v1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	utilversion "k8s.io/apimachinery/pkg/util/version"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/component-base/featuregate"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	ndf "k8s.io/component-helpers/nodedeclaredfeatures"
	ndffeatures "k8s.io/component-helpers/nodedeclaredfeatures/features"
	"k8s.io/ktesting"
	"k8s.io/kubernetes/pkg/features"
	kubecontainer "k8s.io/kubernetes/pkg/kubelet/container"
	"k8s.io/kubernetes/pkg/kubelet/lifecycle"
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
		name        string
		gateEnabled bool
		handlers    []kubecontainer.RuntimeHandler
		expected    bool
	}{
		{name: "gate disabled", gateEnabled: false, handlers: []kubecontainer.RuntimeHandler{{Name: "", SupportsCgroupNamespaces: true}}, expected: false},
		{name: "default handler supports cgroupns", gateEnabled: true, handlers: []kubecontainer.RuntimeHandler{{Name: "", SupportsCgroupNamespaces: true}}, expected: true},
		{name: "only a non-default handler supports cgroupns", gateEnabled: true, handlers: []kubecontainer.RuntimeHandler{{Name: ""}, {Name: "other", SupportsCgroupNamespaces: true}}, expected: false},
		{name: "runtime does not report handlers", gateEnabled: true, handlers: nil, expected: false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.CgroupNamespacesSupport, tc.gateEnabled)
			testKubelet := newTestKubelet(t, false /* controllerAttachDetachEnabled */)
			defer testKubelet.Cleanup()
			kubelet := testKubelet.kubelet
			kubelet.nodeDeclaredFeaturesFramework = ndf.New(ndffeatures.AllFeatures)
			kubelet.runtimeState.setRuntimeHandlers(tc.handlers)

			declared := kubelet.discoverNodeDeclaredFeatures()
			if tc.expected {
				assert.Contains(t, declared, "CgroupNamespacesSupport")
			} else {
				assert.NotContains(t, declared, "CgroupNamespacesSupport")
			}
		})
	}
}

func TestHandlePodAdditionsRunningIsolatedPodOnRestart(t *testing.T) {
	for _, tc := range []struct {
		name           string
		gateEnabled    bool
		runtimeSupport bool
		wantRejected   bool
	}{
		{
			name:           "gate disabled rejects previously running isolated pod",
			gateEnabled:    false,
			runtimeSupport: true,
			wantRejected:   true,
		},
		{
			name:           "runtime support lost rejects previously running isolated pod",
			gateEnabled:    true,
			runtimeSupport: false,
			wantRejected:   true,
		},
		{
			name:           "gate enabled and runtime supported keeps isolated pod admitted",
			gateEnabled:    true,
			runtimeSupport: true,
			wantRejected:   false,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tCtx := ktesting.Init(t)
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.NetworkIsolatedPods, tc.gateEnabled)

			testKubelet := newTestKubeletExcludeAdmitHandlers(t, false, true)
			defer testKubelet.Cleanup()
			kl := testKubelet.kubelet
			kl.version = utilversion.MustParse("1.39.0")
			kl.runtimeState.setRuntimeFeatures(&kubecontainer.RuntimeFeatures{
				PodNetworkIsolated: tc.runtimeSupport,
			})
			framework := ndf.New(ndffeatures.AllFeatures)
			kl.nodeDeclaredFeaturesFramework = framework
			kl.nodeDeclaredFeatures = kl.discoverNodeDeclaredFeatures()
			kl.nodeDeclaredFeaturesSet = framework.MustMapSorted(kl.nodeDeclaredFeatures)
			kl.allocationManager.AddPodAdmitHandlers(lifecycle.PodAdmitHandlers{
				lifecycle.NewDeclaredFeaturesAdmitHandler(framework, kl.nodeDeclaredFeaturesSet, kl.version),
			})

			pod := &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID:       "isolated-running-uid",
					Name:      "isolated-running",
					Namespace: "default",
				},
				Spec: v1.PodSpec{
					PodNetwork: new(v1.PodNetworkIsolated),
					Containers: []v1.Container{{Name: "c", Image: "busybox"}},
				},
				Status: v1.PodStatus{
					Phase: v1.PodRunning,
				},
			}

			kl.HandlePodAdditions(tCtx, []*v1.Pod{pod})

			status, found := kl.statusManager.GetPodStatus(pod.UID)
			if tc.wantRejected {
				if !found {
					t.Fatalf("expected rejected pod status to be recorded in status manager")
				}
				if status.Phase != v1.PodFailed {
					t.Errorf("status.Phase = %q, want %q", status.Phase, v1.PodFailed)
				}
				if status.Reason != lifecycle.PodFeatureUnsupported {
					t.Errorf("status.Reason = %q, want %q", status.Reason, lifecycle.PodFeatureUnsupported)
				}
				if !strings.Contains(status.Message, "NetworkIsolatedPods") {
					t.Errorf("status.Message = %q, want it to mention NetworkIsolatedPods", status.Message)
				}
				if status.PodIP != "" || len(status.PodIPs) != 0 {
					t.Errorf("rejected isolated pod must have no pod IP, got podIP=%q podIPs=%v", status.PodIP, status.PodIPs)
				}
				return
			}

			if found && status.Phase == v1.PodFailed {
				t.Fatalf("expected isolated pod to be admitted, got Failed (%s: %s)", status.Reason, status.Message)
			}
		})
	}
}
