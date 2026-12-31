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

package allocation

import (
	"context"
	"encoding/json"
	"fmt"
	"reflect"
	goruntime "runtime"
	"slices"
	"strings"
	"testing"
	"time"

	cadvisorapi "github.com/google/cadvisor/lib/model"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"
	versionutil "k8s.io/apimachinery/pkg/util/version"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/client-go/kubernetes/fake"
	"k8s.io/client-go/tools/record"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	"k8s.io/component-base/metrics/legacyregistry"
	"k8s.io/component-base/metrics/testutil"
	ndf "k8s.io/component-helpers/nodedeclaredfeatures"
	"k8s.io/klog/v2"
	"k8s.io/ktesting"
	"k8s.io/kubernetes/pkg/apis/scheduling"
	"k8s.io/kubernetes/pkg/features"
	"k8s.io/kubernetes/pkg/kubelet/allocation/state"
	"k8s.io/kubernetes/pkg/kubelet/checkpointmanager"
	"k8s.io/kubernetes/pkg/kubelet/checkpointmanager/checksum"
	"k8s.io/kubernetes/pkg/kubelet/cm"
	"k8s.io/kubernetes/pkg/kubelet/cm/cpumanager"
	"k8s.io/kubernetes/pkg/kubelet/cm/memorymanager"
	"k8s.io/kubernetes/pkg/kubelet/cm/topologymanager"
	"k8s.io/kubernetes/pkg/kubelet/config"
	kubecontainer "k8s.io/kubernetes/pkg/kubelet/container"
	containertest "k8s.io/kubernetes/pkg/kubelet/container/testing"
	"k8s.io/kubernetes/pkg/kubelet/lifecycle"
	"k8s.io/kubernetes/pkg/kubelet/metrics"
	kubepod "k8s.io/kubernetes/pkg/kubelet/pod"
	"k8s.io/kubernetes/pkg/kubelet/preemption"
	"k8s.io/kubernetes/pkg/kubelet/status"
	statustest "k8s.io/kubernetes/pkg/kubelet/status/testing"
	kubetypes "k8s.io/kubernetes/pkg/kubelet/types"
	kubeletutil "k8s.io/kubernetes/pkg/kubelet/util"
	schedulerframework "k8s.io/kubernetes/pkg/scheduler/framework"
	_ "k8s.io/kubernetes/pkg/volume/hostpath"
	"k8s.io/utils/ptr"
)

func TestUpdatePodFromAllocation(t *testing.T) {
	containerRestartPolicyAlways := v1.ContainerRestartPolicyAlways
	pod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			UID:       "12345",
			Name:      "test",
			Namespace: "default",
		},
		Spec: v1.PodSpec{
			Containers: []v1.Container{
				{
					Name: "c1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU:    *resource.NewMilliQuantity(100, resource.DecimalSI),
							v1.ResourceMemory: *resource.NewQuantity(200, resource.DecimalSI),
						},
						Limits: v1.ResourceList{
							v1.ResourceCPU:    *resource.NewMilliQuantity(300, resource.DecimalSI),
							v1.ResourceMemory: *resource.NewQuantity(400, resource.DecimalSI),
						},
					},
				},
				{
					Name: "c2",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU:    *resource.NewMilliQuantity(500, resource.DecimalSI),
							v1.ResourceMemory: *resource.NewQuantity(600, resource.DecimalSI),
						},
						Limits: v1.ResourceList{
							v1.ResourceCPU:    *resource.NewMilliQuantity(700, resource.DecimalSI),
							v1.ResourceMemory: *resource.NewQuantity(800, resource.DecimalSI),
						},
					},
				},
			},
			InitContainers: []v1.Container{
				{
					Name: "c1-restartable-init",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU:    *resource.NewMilliQuantity(200, resource.DecimalSI),
							v1.ResourceMemory: *resource.NewQuantity(300, resource.DecimalSI),
						},
						Limits: v1.ResourceList{
							v1.ResourceCPU:    *resource.NewMilliQuantity(400, resource.DecimalSI),
							v1.ResourceMemory: *resource.NewQuantity(500, resource.DecimalSI),
						},
					},
					RestartPolicy: &containerRestartPolicyAlways,
				},
				{
					Name: "c1-init",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU:    *resource.NewMilliQuantity(500, resource.DecimalSI),
							v1.ResourceMemory: *resource.NewQuantity(600, resource.DecimalSI),
						},
						Limits: v1.ResourceList{
							v1.ResourceCPU:    *resource.NewMilliQuantity(700, resource.DecimalSI),
							v1.ResourceMemory: *resource.NewQuantity(800, resource.DecimalSI),
						},
					},
				},
			},
		},
	}

	podWithPodLevelResources := pod.DeepCopy()
	podWithPodLevelResources.Spec.Resources = &v1.ResourceRequirements{
		Requests: v1.ResourceList{
			v1.ResourceCPU:    *resource.NewMilliQuantity(1200, resource.DecimalSI),
			v1.ResourceMemory: *resource.NewQuantity(1700, resource.DecimalSI),
		},
		Limits: v1.ResourceList{
			v1.ResourceCPU:    *resource.NewMilliQuantity(2000, resource.DecimalSI),
			v1.ResourceMemory: *resource.NewQuantity(2500, resource.DecimalSI),
		},
	}

	podWithoutContainerResources := pod.DeepCopy()
	podWithoutContainerResources.Spec.Containers[0].Resources = v1.ResourceRequirements{}
	podWithoutContainerResources.Spec.InitContainers[0].Resources = v1.ResourceRequirements{}

	resizedPod := pod.DeepCopy()
	resizedPod.Spec.Containers[0].Resources.Requests[v1.ResourceCPU] = *resource.NewMilliQuantity(200, resource.DecimalSI)
	resizedPod.Spec.InitContainers[0].Resources.Requests[v1.ResourceCPU] = *resource.NewMilliQuantity(300, resource.DecimalSI)
	resizedPod.Spec.InitContainers[1].Resources.Requests[v1.ResourceCPU] = *resource.NewMilliQuantity(300, resource.DecimalSI)

	resizedPodWithPodLevelResources := resizedPod.DeepCopy()
	resizedPodWithPodLevelResources.Spec.Resources = &v1.ResourceRequirements{
		Requests: v1.ResourceList{
			v1.ResourceCPU:    *resource.NewMilliQuantity(1500, resource.DecimalSI),
			v1.ResourceMemory: *resource.NewQuantity(1700, resource.DecimalSI),
		},
		Limits: v1.ResourceList{
			v1.ResourceCPU:    *resource.NewMilliQuantity(2200, resource.DecimalSI),
			v1.ResourceMemory: *resource.NewQuantity(2500, resource.DecimalSI),
		},
	}

	podWithPodLevelResourcesAndOverhead := podWithPodLevelResources.DeepCopy()
	podWithPodLevelResourcesAndOverhead.Spec.Overhead = v1.ResourceList{
		v1.ResourceCPU:    *resource.NewMilliQuantity(100, resource.DecimalSI),
		v1.ResourceMemory: *resource.NewQuantity(200, resource.DecimalSI),
	}

	withPassthroughChanges := func(p *v1.Pod) *v1.Pod {
		p = p.DeepCopy()
		p.Spec.ActiveDeadlineSeconds = ptr.To[int64](60)
		p.Spec.Tolerations = []v1.Toleration{{Key: "key", Operator: v1.TolerationOpExists}}
		p.Spec.TerminationGracePeriodSeconds = ptr.To[int64](10)
		p.Spec.EphemeralContainers = []v1.EphemeralContainer{{EphemeralContainerCommon: v1.EphemeralContainerCommon{Name: "debugger"}}}
		// Every container, since copying the image of the first one only would go unnoticed otherwise.
		for i := range p.Spec.Containers {
			p.Spec.Containers[i].Image = "new"
		}
		for i := range p.Spec.InitContainers {
			p.Spec.InitContainers[i].Image = "new"
		}
		return p
	}

	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.NodeDeclaredFeatures, true)

	tests := []struct {
		name                         string
		pod                          *v1.Pod
		allocated                    *v1.Pod
		expectPod                    *v1.Pod
		expectUpdate                 bool
		inPlacePodLevelResizeEnabled bool
	}{{
		name:         "steady state",
		pod:          pod,
		allocated:    pod,
		expectUpdate: false,
	}, {
		name:         "no allocations",
		pod:          pod,
		expectUpdate: false,
	}, {
		// A pod migrated from a V1 checkpoint has no name, and only the containers that were checkpointed.
		name: "missing container allocation",
		pod:  pod,
		allocated: &v1.Pod{
			ObjectMeta: metav1.ObjectMeta{UID: pod.UID},
			Spec: v1.PodSpec{
				Containers: []v1.Container{pod.Spec.Containers[1]},
			},
		},
		expectUpdate: false,
	}, {
		name:         "resized container",
		pod:          pod,
		allocated:    resizedPod,
		expectUpdate: true,
		expectPod:    resizedPod,
	}, {
		name:         "changed passthrough fields",
		pod:          withPassthroughChanges(pod),
		allocated:    pod,
		expectUpdate: false,
		expectPod:    withPassthroughChanges(pod),
	}, {
		name:         "changed passthrough fields and resized container",
		pod:          withPassthroughChanges(pod),
		allocated:    resizedPod,
		expectUpdate: true,
		expectPod:    withPassthroughChanges(resizedPod),
	}, {
		name:                         "resized pod-level allocation",
		pod:                          pod,
		allocated:                    resizedPodWithPodLevelResources,
		expectUpdate:                 true,
		expectPod:                    resizedPodWithPodLevelResources,
		inPlacePodLevelResizeEnabled: true,
	}, {
		name:                         "resized pod-level resources and allocation",
		pod:                          podWithPodLevelResources,
		allocated:                    resizedPodWithPodLevelResources,
		expectUpdate:                 true,
		expectPod:                    resizedPodWithPodLevelResources,
		inPlacePodLevelResizeEnabled: true,
	}, {
		name:                         "resized pod-level resources and no container resources",
		pod:                          podWithoutContainerResources,
		allocated:                    resizedPodWithPodLevelResources,
		expectUpdate:                 true,
		expectPod:                    resizedPodWithPodLevelResources,
		inPlacePodLevelResizeEnabled: true,
	}, {
		name:                         "pod-level resources with overhead, allocation matches spec",
		pod:                          podWithPodLevelResourcesAndOverhead,
		allocated:                    podWithPodLevelResourcesAndOverhead,
		expectUpdate:                 false,
		inPlacePodLevelResizeEnabled: true,
	}, {
		name:                         "resized pod-level resources with feature gate disabled",
		pod:                          podWithPodLevelResources,
		allocated:                    pod,
		expectUpdate:                 true,
		expectPod:                    pod,
		inPlacePodLevelResizeEnabled: false,
	}}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			logger, _ := ktesting.NewTestContext(t)
			if !test.inPlacePodLevelResizeEnabled {
				featuregatetesting.SetFeatureGateEmulationVersionDuringTest(t, utilfeature.DefaultFeatureGate, versionutil.MustParse("1.37"))
			}
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodLevelResourcesVerticalScaling, test.inPlacePodLevelResizeEnabled)
			allocationManager := makeAllocationManager(t, &containertest.FakeRuntime{}, nil, nil)
			pod := test.pod.DeepCopy()
			var storedBefore *v1.Pod
			var storedSnapshot *v1.Pod
			if test.allocated != nil {
				require.NoError(t, allocationManager.(*manager).allocated.SetPod(logger, test.allocated))
				var ok bool
				storedBefore, ok = allocationManager.(*manager).allocated.GetPodReadOnly(pod.UID)
				require.True(t, ok)
				storedSnapshot = storedBefore.DeepCopy()
			}
			allocatedPod, updated := allocationManager.UpdatePodFromAllocation(pod)
			if storedBefore != nil {
				assert.Equal(t, storedSnapshot, storedBefore, "UpdatePodFromAllocation must not mutate stored read-only pod")
			}

			if test.expectUpdate {
				assert.True(t, updated, "updated")
				assert.Equal(t, test.expectPod, allocatedPod)
				assert.NotEqual(t, pod, allocatedPod)
			} else {
				assert.False(t, updated, "updated")
				expectPod := test.expectPod
				if expectPod == nil {
					expectPod = pod
				}
				assert.Equal(t, expectPod, allocatedPod)
			}
		})
	}
}

// TestUpdatePodFromAllocationFieldClassification makes it explicit how each field of a pod spec and
// of a container is allocated. A field that is added to the API fails it until it is classified
// here and, if it is passthrough, copied in copyPassthroughFields.
func TestUpdatePodFromAllocationFieldClassification(t *testing.T) {
	for _, dynamicContainers := range []bool{false, true} {
		t.Run(fmt.Sprintf("DynamicContainers=%t", dynamicContainers), func(t *testing.T) {
			testUpdatePodFromAllocationFieldClassification(t, dynamicContainers)
		})
	}
}

func testUpdatePodFromAllocationFieldClassification(t *testing.T, dynamicContainers bool) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodLevelResourcesVerticalScaling, true)
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodVerticalScalingMemoryBackedVolumes, true)
	setDynamicContainersGate(t, dynamicContainers)

	type category string
	const (
		// A passthrough field takes effect as soon as it changes in the pod.
		passthrough category = "passthrough"
		// A gated field has its allocated value, so that a change only takes effect once it is
		// allocated as a whole. A field that cannot change is gated too, since its allocated value
		// is the one it has in the pod anyway.
		gated category = "gated"
	)

	// Of the gated fields, only the resources of the pod and of its containers can change, and the
	// size limit of a memory-backed emptyDir volume.
	podSpecFields := map[category][]string{
		passthrough: {"ActiveDeadlineSeconds", "EphemeralContainers", "TerminationGracePeriodSeconds", "Tolerations"},
		gated: {
			"Volumes", "InitContainers", "Containers", "RestartPolicy", "DNSPolicy", "NodeSelector",
			"ServiceAccountName", "DeprecatedServiceAccount", "AutomountServiceAccountToken", "NodeName",
			"HostNetwork", "HostPID", "HostIPC", "ShareProcessNamespace", "SecurityContext",
			"ImagePullSecrets", "Hostname", "Subdomain", "Affinity", "SchedulerName", "HostAliases",
			"PriorityClassName", "Priority", "DNSConfig", "ReadinessGates", "RuntimeClassName",
			"EnableServiceLinks", "PreemptionPolicy", "Overhead", "TopologySpreadConstraints",
			"SetHostnameAsFQDN", "OS", "HostUsers", "SchedulingGates", "ResourceClaims", "Resources",
			"HostnameOverride", "SchedulingGroup", "EvictionResponders", "PodNetwork",
		},
	}
	containerFields := map[category][]string{
		passthrough: {"Image"},
		gated: {
			"Name", "Command", "Args", "WorkingDir", "Ports", "EnvFrom", "Env", "Resources",
			"ResizePolicy", "RestartPolicy", "RestartPolicyRules", "VolumeMounts", "VolumeDevices",
			"LivenessProbe", "ReadinessProbe", "StartupProbe", "Lifecycle", "TerminationMessagePath",
			"TerminationMessagePolicy", "ImagePullPolicy", "SecurityContext", "HostCgroupNamespace", "Stdin",
			"StdinOnce", "TTY",
		},
	}
	if dynamicContainers {
		// With DynamicContainers, an image update is allocated atomically with the rest of the pod.
		containerFields[gated] = append(containerFields[gated], containerFields[passthrough]...)
		containerFields[passthrough] = nil
	}

	// classify returns the category of each field of typ, and fails if a field has no category or
	// more than one, or if a category names a field that does not exist.
	classify := func(t *testing.T, typ reflect.Type, fields map[category][]string) map[string]category {
		t.Helper()
		categories := map[string]category{}
		for cat, names := range fields {
			for _, name := range names {
				if previous, found := categories[name]; found {
					t.Errorf("%s.%s is both %s and %s", typ.Name(), name, previous, cat)
				}
				categories[name] = cat
			}
		}
		for field := range typ.Fields() {
			if name := field.Name; categories[name] == "" {
				t.Errorf("%s.%s has no category: it is passthrough, and has to be copied in copyPassthroughFields, if a change to it has to take effect before it is allocated, and gated otherwise", typ.Name(), name)
			}
		}
		for name := range categories {
			if _, found := typ.FieldByName(name); !found {
				t.Errorf("%s.%s does not exist anymore", typ.Name(), name)
			}
		}
		return categories
	}

	// setNonZero sets v, and everything in it that it can, to a value that is not the zero value.
	var setNonZero func(v reflect.Value)
	setNonZero = func(v reflect.Value) {
		if !v.CanSet() {
			return
		}
		switch v.Kind() {
		case reflect.Pointer:
			v.Set(reflect.New(v.Type().Elem()))
			setNonZero(v.Elem())
		case reflect.Slice:
			v.Set(reflect.MakeSlice(v.Type(), 1, 1))
			setNonZero(v.Index(0))
		case reflect.Map:
			v.Set(reflect.MakeMap(v.Type()))
			key, value := reflect.New(v.Type().Key()).Elem(), reflect.New(v.Type().Elem()).Elem()
			setNonZero(key)
			setNonZero(value)
			v.SetMapIndex(key, value)
		case reflect.Struct:
			if v.Type() == reflect.TypeFor[resource.Quantity]() {
				v.Set(reflect.ValueOf(resource.MustParse("1")))
				return
			}
			for _, field := range v.Fields() {
				setNonZero(field)
			}
		case reflect.String:
			v.SetString("x")
		case reflect.Bool:
			v.SetBool(true)
		case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
			v.SetInt(1)
		}
	}

	// allocate returns the pod as it is allocated when stored is its allocated pod, and whether a
	// change to a gated field is pending.
	allocate := func(t *testing.T, stored, pod *v1.Pod) (*v1.Pod, bool) {
		t.Helper()
		logger, _ := ktesting.NewTestContext(t)
		m := &manager{allocated: state.NewStateMemory(logger, nil, nil)}
		require.NoError(t, m.allocated.SetPod(logger, stored))

		before := pod.DeepCopy()
		allocated, updated := m.UpdatePodFromAllocation(pod)
		assert.Equal(t, before, pod, "the pod must not be modified")
		return allocated, updated
	}

	// assertTaken checks that a field of the allocated pod has the value that its category says.
	assertTaken := func(t *testing.T, cat category, allocated, stored, pod reflect.Value) {
		t.Helper()
		want, from := stored, "allocated pod"
		if cat == passthrough {
			want, from = pod, "pod"
		}
		assert.Equal(t, want.Interface(), allocated.Interface(), "a %s field has its value in the %s", cat, from)
	}

	// For each field, the pod has a value that its allocated pod does not.
	newStoredPod := func() *v1.Pod {
		return &v1.Pod{ObjectMeta: metav1.ObjectMeta{UID: "uid", Name: "test", Namespace: "default"}}
	}

	podSpecCategories := classify(t, reflect.TypeFor[v1.PodSpec](), podSpecFields)
	for _, name := range sets.List(sets.KeySet(podSpecCategories)) {
		t.Run("PodSpec."+name, func(t *testing.T) {
			field := func(p *v1.Pod) reflect.Value { return reflect.ValueOf(&p.Spec).Elem().FieldByName(name) }
			stored := newStoredPod()
			pod := stored.DeepCopy()
			setNonZero(field(pod))
			require.False(t, field(pod).IsZero(), "setNonZero has to be extended to set a %s", field(pod).Type())

			allocated, updated := allocate(t, stored, pod)
			assertTaken(t, podSpecCategories[name], field(allocated), field(stored), field(pod))
			// A change to a gated field is pending, since it only takes effect once it is allocated.
			// One to a passthrough field is not, since it takes effect right away.
			assert.Equal(t, podSpecCategories[name] == gated, updated, "updated")
		})
	}

	containerCategories := classify(t, reflect.TypeFor[v1.Container](), containerFields)
	for _, name := range sets.List(sets.KeySet(containerCategories)) {
		for _, list := range []string{"Containers", "InitContainers"} {
			t.Run(list+"."+name, func(t *testing.T) {
				containers := func(p *v1.Pod) *[]v1.Container {
					if list == "InitContainers" {
						return &p.Spec.InitContainers
					}
					return &p.Spec.Containers
				}
				field := func(p *v1.Pod) reflect.Value {
					return reflect.ValueOf(&(*containers(p))[0]).Elem().FieldByName(name)
				}
				stored := newStoredPod()
				*containers(stored) = []v1.Container{{Name: "c"}}
				pod := stored.DeepCopy()
				setNonZero(field(pod))
				require.False(t, field(pod).IsZero(), "setNonZero has to be extended to set a %s", field(pod).Type())

				allocated, updated := allocate(t, stored, pod)
				assertTaken(t, containerCategories[name], field(allocated), field(stored), field(pod))
				assert.Equal(t, containerCategories[name] == gated, updated, "updated")
			})
		}
	}
}

// TestUpdatePodFromAllocationMigratedFromV1 follows a pod that is only known from a V1 checkpoint,
// which only has resources, until it is added again and stored as a whole.
//
// TODO: Remove in v1.39 when the V1 checkpoint format is no longer supported.
func TestUpdatePodFromAllocationMigratedFromV1(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodLevelResourcesVerticalScaling, true)
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodVerticalScalingMemoryBackedVolumes, true)
	logger, ctx := ktesting.NewTestContext(t)

	cpu := func(quantity string) v1.ResourceList {
		return v1.ResourceList{v1.ResourceCPU: resource.MustParse(quantity)}
	}

	// A V1 checkpoint has no entry for the init container, since V1 skipped containers that cannot be resized.
	v1Data, err := json.Marshal(state.PodResourceCheckpointInfo{Entries: state.PodResourceInfoMap{
		"uid1": {
			ContainerResources:   map[string]v1.ResourceRequirements{"c1": {Requests: cpu("1")}},
			PodLevelResources:    &v1.ResourceRequirements{Requests: cpu("3")},
			EmptyDirVolumeLimits: map[string]*resource.Quantity{"mem-vol": new(resource.MustParse("64Mi"))},
		},
	}})
	require.NoError(t, err)
	v1Checkpoint := &state.Checkpoint{Data: string(v1Data)}
	v1Checkpoint.Checksum = checksum.New(v1Checkpoint.Data)

	stateDir := t.TempDir()
	checkpointManager, err := checkpointmanager.NewCheckpointManager(stateDir)
	require.NoError(t, err)
	require.NoError(t, checkpointManager.CreateCheckpoint(allocatedPodsStateFile, v1Checkpoint))
	allocated, err := state.NewStateCheckpoint(logger, stateDir, allocatedPodsStateFile, nil)
	require.NoError(t, err)
	m := &manager{allocated: allocated}

	// All of its resources have been resized since they were allocated.
	desired := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{UID: "uid1", Name: "pod1", Namespace: "ns1"},
		Spec: v1.PodSpec{
			NodeName:    "node1",
			Tolerations: []v1.Toleration{{Key: "key", Operator: v1.TolerationOpExists}},
			InitContainers: []v1.Container{{
				Name:      "init",
				Image:     "i0",
				Resources: v1.ResourceRequirements{Requests: cpu("100m")},
			}},
			Containers: []v1.Container{{
				Name:      "c1",
				Image:     "i1",
				Resources: v1.ResourceRequirements{Requests: cpu("2")},
			}},
			Resources: &v1.ResourceRequirements{Requests: cpu("4")},
			Volumes: []v1.Volume{{
				Name: "mem-vol",
				VolumeSource: v1.VolumeSource{EmptyDir: &v1.EmptyDirVolumeSource{
					Medium:    v1.StorageMediumMemory,
					SizeLimit: new(resource.MustParse("128Mi")),
				}},
			}},
		},
	}
	assertAllocatedResources := func(t *testing.T, pod *v1.Pod) {
		t.Helper()
		assert.Equal(t, "1", pod.Spec.Containers[0].Resources.Requests.Cpu().String(), "container")
		assert.Equal(t, "3", pod.Spec.Resources.Requests.Cpu().String(), "pod")
		assert.Equal(t, "64Mi", pod.Spec.Volumes[0].EmptyDir.SizeLimit.String(), "emptyDir")
	}

	migrated, found := m.allocated.GetPod("uid1")
	require.True(t, found)
	assert.True(t, state.IsMigratedFromV1(migrated))

	// The resources are overlaid onto the pod, which has everything else, including the resources
	// that the checkpoint does not have.
	allocatedPod, updated := m.UpdatePodFromAllocation(desired)
	assert.True(t, updated, "updated")
	assertAllocatedResources(t, allocatedPod)
	assert.Equal(t, "100m", allocatedPod.Spec.InitContainers[0].Resources.Requests.Cpu().String(), "init container")
	assert.Equal(t, desired.Spec.NodeName, allocatedPod.Spec.NodeName)
	assert.Equal(t, "i1", allocatedPod.Spec.Containers[0].Image)
	assert.Equal(t, "2", desired.Spec.Containers[0].Resources.Requests.Cpu().String(), "the pod must not be modified")

	// Adding the pod stores it as a whole, with the resources it had been allocated.
	admitted, reason, message := m.AddPod(ctx, nil, desired)
	require.True(t, admitted, "%s: %s", reason, message)
	stored, found := m.allocated.GetPod("uid1")
	require.True(t, found)
	assert.False(t, state.IsMigratedFromV1(stored))
	assertAllocatedResources(t, stored)
	assert.Equal(t, "i1", stored.Spec.Containers[0].Image)

	// From then on the allocated pod is built from the stored pod. A gated field can only be told
	// apart from a passthrough one by changing the former, which does not happen to a real pod.
	changed := desired.DeepCopy()
	changed.Spec.NodeName = "node2"
	changed.Spec.Tolerations = nil
	allocatedPod, updated = m.UpdatePodFromAllocation(changed)
	assert.True(t, updated, "updated")
	assertAllocatedResources(t, allocatedPod)
	assert.Equal(t, "node1", allocatedPod.Spec.NodeName, "gated")
	assert.Empty(t, allocatedPod.Spec.Tolerations, "passthrough")
}

// TestUpdatePodFromAllocationPending checks which changes to a pod are pending: the ones to a gated
// field. For a pod that is stored as a whole, that is any of them, whichever the feature gates. A pod
// migrated from a V1 checkpoint goes through the overlay instead, which only compares the resources
// that the feature gates enable.
//
// It also checks which of the pending changes are resizes, since only those get the resize events and
// conditions. That does not depend on the feature gates either: the admit handlers reject a resize
// that is not allowed.
//
// TODO: Remove the checks of the overlay in v1.39 when the V1 checkpoint format is no longer supported.
func TestUpdatePodFromAllocationPending(t *testing.T) {
	cpu := func(quantity string) v1.ResourceRequirements {
		return v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse(quantity)}}
	}
	emptyDir := func(name string, medium v1.StorageMedium, limit string) v1.Volume {
		source := &v1.EmptyDirVolumeSource{Medium: medium}
		if limit != "" {
			source.SizeLimit = new(resource.MustParse(limit))
		}
		return v1.Volume{Name: name, VolumeSource: v1.VolumeSource{EmptyDir: source}}
	}
	restartAlways := v1.ContainerRestartPolicyAlways
	newPod := func() *v1.Pod {
		return &v1.Pod{
			ObjectMeta: metav1.ObjectMeta{UID: "uid", Name: "test", Namespace: "default"},
			Spec: v1.PodSpec{
				InitContainers: []v1.Container{
					{Name: "init", Resources: cpu("100m")},
					{Name: "sidecar", RestartPolicy: &restartAlways, Resources: cpu("200m")},
				},
				Containers: []v1.Container{{Name: "c", Resources: cpu("300m")}},
				Resources:  new(cpu("1")),
				Volumes: []v1.Volume{
					emptyDir("memory", v1.StorageMediumMemory, "64Mi"),
					emptyDir("disk", v1.StorageMediumDefault, "64Mi"),
					emptyDir("unlimited", v1.StorageMediumMemory, ""),
				},
			},
		}
	}

	always := func(podLevelGate, memoryBackedGate bool) bool { return true }
	never := func(podLevelGate, memoryBackedGate bool) bool { return false }
	withPodLevelGate := func(podLevelGate, memoryBackedGate bool) bool { return podLevelGate }
	withMemoryBackedGate := func(podLevelGate, memoryBackedGate bool) bool { return memoryBackedGate }

	tests := []struct {
		name string
		// change makes the pod differ from its allocated pod.
		change func(pod, allocated *v1.Pod)
		// overlayPending returns whether the overlay finds the change pending, given the state of the
		// feature gates.
		overlayPending func(podLevelGate, memoryBackedGate bool) bool
		// pending is whether the change is pending for a pod that is stored as a whole, whichever the
		// feature gates.
		pending bool
		// containerResize, podResize, and volumeResize report which kind of resize the change is,
		// whichever the feature gates.
		containerResize, podResize, volumeResize bool
	}{
		{"no change", func(pod, allocated *v1.Pod) {}, never, false, false, false, false},
		{"container resources", func(pod, allocated *v1.Pod) { pod.Spec.Containers[0].Resources = cpu("400m") }, always, true, true, false, false},
		{"init container resources", func(pod, allocated *v1.Pod) { pod.Spec.InitContainers[0].Resources = cpu("400m") }, always, true, true, false, false},
		{"sidecar resources", func(pod, allocated *v1.Pod) { pod.Spec.InitContainers[1].Resources = cpu("400m") }, always, true, true, false, false},
		{"container missing from the allocated pod", func(pod, allocated *v1.Pod) { allocated.Spec.Containers = nil }, never, true, false, false, false},
		{"pod-level resources", func(pod, allocated *v1.Pod) { pod.Spec.Resources = new(cpu("2")) }, withPodLevelGate, true, false, true, false},
		{"pod-level resources removed", func(pod, allocated *v1.Pod) { pod.Spec.Resources = nil }, withPodLevelGate, true, false, true, false},
		{"pod-level and container resources", func(pod, allocated *v1.Pod) {
			pod.Spec.Resources = new(cpu("2"))
			pod.Spec.Containers[0].Resources = cpu("400m")
		}, always, true, true, true, false},
		{"memory-backed emptyDir limit", func(pod, allocated *v1.Pod) {
			pod.Spec.Volumes[0].EmptyDir.SizeLimit = new(resource.MustParse("128Mi"))
		}, withMemoryBackedGate, true, false, false, true},
		{"memory-backed emptyDir limit in another unit", func(pod, allocated *v1.Pod) {
			pod.Spec.Volumes[0].EmptyDir.SizeLimit = new(resource.MustParse("65536Ki"))
		}, never, false, false, false, false},
		{"disk-backed emptyDir limit", func(pod, allocated *v1.Pod) {
			pod.Spec.Volumes[1].EmptyDir.SizeLimit = new(resource.MustParse("128Mi"))
		}, never, true, false, false, false},
		{"emptyDir limit removed", func(pod, allocated *v1.Pod) { pod.Spec.Volumes[0].EmptyDir.SizeLimit = nil }, withMemoryBackedGate, true, false, false, true},
		{"emptyDir limit added", func(pod, allocated *v1.Pod) {
			pod.Spec.Volumes[2].EmptyDir.SizeLimit = new(resource.MustParse("64Mi"))
		}, never, true, false, false, true},
		{"volume missing from the allocated pod", func(pod, allocated *v1.Pod) { allocated.Spec.Volumes = nil }, never, true, false, false, false},
		{"memory-backed emptyDir limit with added volume", func(pod, allocated *v1.Pod) {
			pod.Spec.Volumes[0].EmptyDir.SizeLimit = new(resource.MustParse("128Mi"))
			pod.Spec.Volumes = append([]v1.Volume{{Name: "added-vol", VolumeSource: v1.VolumeSource{EmptyDir: &v1.EmptyDirVolumeSource{}}}}, pod.Spec.Volumes...)
		}, withMemoryBackedGate, true, false, false, true},
		{"pod field that is not a resource", func(pod, allocated *v1.Pod) { pod.Spec.HostUsers = new(false) }, never, true, false, false, false},
		{"container field that is not a resource", func(pod, allocated *v1.Pod) { pod.Spec.Containers[0].Command = []string{"new"} }, never, true, false, false, false},
		{"passthrough fields", func(pod, allocated *v1.Pod) {
			pod.Spec.Tolerations = []v1.Toleration{{Key: "key", Operator: v1.TolerationOpExists}}
			pod.Spec.Containers[0].Image = "new"
		}, never, false, false, false, false},
	}

	for _, test := range tests {
		for _, podLevelGate := range []bool{false, true} {
			for _, memoryBackedGate := range []bool{false, true} {
				t.Run(fmt.Sprintf("%s/podLevelGate=%t/memoryBackedGate=%t", test.name, podLevelGate, memoryBackedGate), func(t *testing.T) {
					if !podLevelGate {
						featuregatetesting.SetFeatureGateEmulationVersionDuringTest(t, utilfeature.DefaultFeatureGate, versionutil.MustParse("1.37"))
					}
					featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodLevelResourcesVerticalScaling, podLevelGate)
					featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodVerticalScalingMemoryBackedVolumes, memoryBackedGate)
					pod, allocated := newPod(), newPod()
					test.change(pod, allocated)

					_, overlayPending := state.UpdatePodFromV1(pod, allocated)
					assert.Equal(t, test.overlayPending(podLevelGate, memoryBackedGate), overlayPending, "overlay")

					logger, _ := ktesting.NewTestContext(t)
					m := &manager{allocated: state.NewStateMemory(logger, nil, nil)}
					require.NoError(t, m.allocated.SetPod(logger, allocated))
					allocatedPod, pending := m.UpdatePodFromAllocation(pod)
					assert.Equal(t, test.pending, pending, "pending")
					assert.Equal(t, test.containerResize, isContainerResizeRequested(pod, allocatedPod), "container resize")
					assert.Equal(t, test.podResize, isPodResizeRequested(pod, allocatedPod), "pod resize")
					assert.Equal(t, test.volumeResize, IsMemoryBackedVolumeResizeRequested(pod, allocatedPod), "volume resize")
				})
			}
		}
	}
}

func setDynamicContainersGate(t *testing.T, enabled bool) {
	t.Helper()
	if enabled {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.NodeDeclaredFeatures, true)
	}
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DynamicContainers, enabled)
}

// TestUpdatePodFromAllocationDynamicContainers checks which changes that DynamicContainers makes
// possible are pending, and which of them are resizes.
func TestUpdatePodFromAllocationDynamicContainers(t *testing.T) {
	cpu := func(quantity string) v1.ResourceRequirements {
		return v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse(quantity)}}
	}
	newPod := func() *v1.Pod {
		return &v1.Pod{
			ObjectMeta: metav1.ObjectMeta{UID: "uid", Name: "test", Namespace: "default"},
			Spec: v1.PodSpec{
				InitContainers: []v1.Container{{Name: "init", Image: "i0", Resources: cpu("100m")}},
				Containers: []v1.Container{
					{Name: "c1", Image: "i1", Resources: cpu("300m")},
					{Name: "c2", Image: "i2"},
				},
			},
		}
	}

	tests := []struct {
		name string
		// change makes the pod differ from its allocated pod.
		change func(pod *v1.Pod)
		// pending and resize are whether the change is pending and a resize, by the state of the
		// DynamicContainers feature gate.
		pending, resize map[bool]bool
	}{{
		name: "container added with resources",
		change: func(pod *v1.Pod) {
			pod.Spec.Containers = append(pod.Spec.Containers, v1.Container{Name: "c3", Resources: cpu("1")})
		},
		pending: map[bool]bool{false: true, true: true},
		resize:  map[bool]bool{false: false, true: true},
	}, {
		name:    "container added without resources",
		change:  func(pod *v1.Pod) { pod.Spec.Containers = append(pod.Spec.Containers, v1.Container{Name: "c3"}) },
		pending: map[bool]bool{false: true, true: true},
		resize:  map[bool]bool{false: false, true: false},
	}, {
		name:    "container with resources removed",
		change:  func(pod *v1.Pod) { pod.Spec.Containers = pod.Spec.Containers[1:] },
		pending: map[bool]bool{false: true, true: true},
		resize:  map[bool]bool{false: false, true: true},
	}, {
		name:    "container without resources removed",
		change:  func(pod *v1.Pod) { pod.Spec.Containers = pod.Spec.Containers[:1] },
		pending: map[bool]bool{false: true, true: true},
		resize:  map[bool]bool{false: false, true: false},
	}, {
		name:    "container replaced by one with the same resources",
		change:  func(pod *v1.Pod) { pod.Spec.Containers[0].Name = "c3" },
		pending: map[bool]bool{false: true, true: true},
		resize:  map[bool]bool{false: false, true: true},
	}, {
		name: "container added before a resized container",
		change: func(pod *v1.Pod) {
			pod.Spec.Containers = append([]v1.Container{{Name: "c0"}}, pod.Spec.Containers...)
			pod.Spec.Containers[1].Resources = cpu("500m")
		},
		pending: map[bool]bool{false: true, true: true},
		resize:  map[bool]bool{false: true, true: true},
	}, {
		name:    "containers reordered",
		change:  func(pod *v1.Pod) { slices.Reverse(pod.Spec.Containers) },
		pending: map[bool]bool{false: true, true: true},
		resize:  map[bool]bool{false: false, true: false},
	}, {
		name: "containers reordered and resized",
		change: func(pod *v1.Pod) {
			pod.Spec.Containers[0].Resources = cpu("500m")
			slices.Reverse(pod.Spec.Containers)
		},
		pending: map[bool]bool{false: true, true: true},
		resize:  map[bool]bool{false: true, true: true},
	}, {
		name:    "image",
		change:  func(pod *v1.Pod) { pod.Spec.Containers[0].Image = "new" },
		pending: map[bool]bool{false: false, true: true},
		resize:  map[bool]bool{false: false, true: false},
	}, {
		name:    "init container image",
		change:  func(pod *v1.Pod) { pod.Spec.InitContainers[0].Image = "new" },
		pending: map[bool]bool{false: false, true: true},
		resize:  map[bool]bool{false: false, true: false},
	}}

	for _, test := range tests {
		for _, gate := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/DynamicContainers=%t", test.name, gate), func(t *testing.T) {
				setDynamicContainersGate(t, gate)
				logger, _ := ktesting.NewTestContext(t)
				m := &manager{allocated: state.NewStateMemory(logger, nil, nil)}
				require.NoError(t, m.allocated.SetPod(logger, newPod()))

				pod := newPod()
				test.change(pod)
				allocatedPod, pending := m.UpdatePodFromAllocation(pod)
				assert.Equal(t, test.pending[gate], pending, "pending")
				assert.Equal(t, test.resize[gate], isContainerResizeRequested(pod, allocatedPod), "container resize")
				assert.False(t, isPodResizeRequested(pod, allocatedPod), "pod resize")
				assert.False(t, IsMemoryBackedVolumeResizeRequested(pod, allocatedPod), "volume resize")
				if pending {
					assert.Equal(t, newPod().Spec, allocatedPod.Spec, "allocated spec")
				}
			})
		}
	}
}

func TestRetryPendingResizes(t *testing.T) {
	if goruntime.GOOS == "windows" {
		t.Skip("InPlacePodVerticalScaling is not currently supported for Windows")
	}
	logger, tCtx := ktesting.NewTestContext(t)

	containerRestartPolicyAlways := v1.ContainerRestartPolicyAlways

	cpu2m := resource.MustParse("2m")
	cpu500m := resource.MustParse("500m")
	cpu1000m := resource.MustParse("1")
	cpu1200m := resource.MustParse("1200m")
	cpu1500m := resource.MustParse("1500m")
	cpu2000m := resource.MustParse("2")
	cpu2500m := resource.MustParse("2500m")
	cpu5000m := resource.MustParse("5000m")
	mem500M := resource.MustParse("500Mi")
	mem1000M := resource.MustParse("1Gi")
	mem1200M := resource.MustParse("1200Mi")
	mem1500M := resource.MustParse("1500Mi")
	mem2000M := resource.MustParse("2Gi")
	mem2500M := resource.MustParse("2500Mi")
	mem4500M := resource.MustParse("4500Mi")

	testPod1 := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			UID:       "1111",
			Name:      "pod1",
			Namespace: "ns1",
		},
		Spec: v1.PodSpec{
			Containers: []v1.Container{
				{
					Name:  "c1",
					Image: "i1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
					},
				},
			},
		},
		Status: v1.PodStatus{
			Phase: v1.PodRunning,
			ContainerStatuses: []v1.ContainerStatus{
				{
					Name:               "c1",
					AllocatedResources: v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
					Resources:          &v1.ResourceRequirements{},
				},
			},
		},
	}
	testPod2 := testPod1.DeepCopy()
	testPod2.UID = "2222"
	testPod2.Name = "pod2"
	testPod2.Namespace = "ns2"
	testPod2.Spec = v1.PodSpec{
		InitContainers: []v1.Container{
			{
				Name:  "c1-init",
				Image: "i1",
				Resources: v1.ResourceRequirements{
					Requests: v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
				},
			},
		},
	}
	testPod2.Status = v1.PodStatus{
		Phase: v1.PodRunning,
		InitContainerStatuses: []v1.ContainerStatus{
			{
				Name:               "c1-init",
				AllocatedResources: v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
				Resources:          &v1.ResourceRequirements{},
			},
		},
	}
	testPod3 := testPod1.DeepCopy()
	testPod3.UID = "3333"
	testPod3.Name = "pod3"
	testPod3.Namespace = "ns2"

	const (
		originalInProgressMsg = "original in-progress"
		originalPendingMsg    = "original pending"
	)
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.NodeDeclaredFeatures, true)
	tests := []struct {
		name                         string
		originalRequests             v1.ResourceList
		newRequests                  v1.ResourceList
		originalLimits               v1.ResourceList
		newLimits                    v1.ResourceList
		originalPodRequests          v1.ResourceList
		newPodRequests               v1.ResourceList
		originalInProgress           bool // Whether to prepopulate an in-progress condition.
		originalPending              bool // Whether to prepopulate a pending condition.
		newResourcesAllocated        bool // Whether the new requests have already been allocated (but not actuated)
		expectedAllocatedReqs        v1.ResourceList
		expectedAllocatedLims        v1.ResourceList
		expectedAllocatedPodReqs     v1.ResourceList
		expectedResize               []*v1.PodCondition
		expectPodSyncTriggered       string
		annotations                  map[string]string
		inPlacePodLevelResizeEnabled bool
		// newGeneration is the generation of the resized pod.
		newGeneration int64
	}{
		{
			name:                  "Request CPU and memory decrease - expect InProgress",
			originalRequests:      v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			newRequests:           v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem500M},
			expectedAllocatedReqs: v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem500M},

			expectedResize: []*v1.PodCondition{
				{
					Type:    v1.PodResizeInProgress,
					Status:  "True",
					Message: "", // Expect the original InProgress condition to be cleared.
				},
			},
			expectPodSyncTriggered: "true",
		},
		{
			name:                  "Request CPU increase, memory decrease - expect InProgress",
			originalRequests:      v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			newRequests:           v1.ResourceList{v1.ResourceCPU: cpu1500m, v1.ResourceMemory: mem500M},
			expectedAllocatedReqs: v1.ResourceList{v1.ResourceCPU: cpu1500m, v1.ResourceMemory: mem500M},

			expectedResize: []*v1.PodCondition{
				{
					Type:   v1.PodResizeInProgress,
					Status: "True",
				},
			},
			expectPodSyncTriggered: "true",
		},
		{
			name:                  "Request CPU decrease, memory increase - expect InProgress",
			originalRequests:      v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			newRequests:           v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem1500M},
			expectedAllocatedReqs: v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem1500M},

			expectedResize: []*v1.PodCondition{
				{
					Type:   v1.PodResizeInProgress,
					Status: "True",
				},
			},
			expectPodSyncTriggered: "true",
		},
		{
			name:                  "Request CPU and memory increase beyond current capacity - expect Deferred",
			originalRequests:      v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			newRequests:           v1.ResourceList{v1.ResourceCPU: cpu2500m, v1.ResourceMemory: mem2500M},
			expectedAllocatedReqs: v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},

			expectedResize: []*v1.PodCondition{
				{
					Type:    v1.PodResizePending,
					Status:  "True",
					Reason:  "Deferred",
					Message: "Node didn't have enough resource: cpu",
				},
			},
			expectPodSyncTriggered: "true",
		},
		{
			name:                  "Request CPU decrease and memory increase beyond current capacity - expect Deferred",
			originalRequests:      v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			newRequests:           v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem2500M},
			expectedAllocatedReqs: v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},

			expectedResize: []*v1.PodCondition{
				{
					Type:    v1.PodResizePending,
					Status:  "True",
					Reason:  "Deferred",
					Message: "Node didn't have enough resource: memory",
				},
			},
			expectPodSyncTriggered: "true",
		},
		{
			name:                  "Request memory increase beyond node capacity - expect Deferred",
			originalRequests:      v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			newRequests:           v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem4500M},
			expectedAllocatedReqs: v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},

			expectedResize: []*v1.PodCondition{
				{
					Type:    v1.PodResizePending,
					Status:  "True",
					Reason:  "Deferred",
					Message: "Node didn't have enough resource: memory, requested: 4718592000, used: 2147483648, capacity: 4294967296",
				},
			},
			expectPodSyncTriggered: "true",
		},
		{
			name:                  "Request CPU increase beyond node capacity - expect Deferred",
			originalRequests:      v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			newRequests:           v1.ResourceList{v1.ResourceCPU: cpu5000m, v1.ResourceMemory: mem1000M},
			expectedAllocatedReqs: v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},

			expectedResize: []*v1.PodCondition{
				{
					Type:    v1.PodResizePending,
					Status:  "True",
					Reason:  "Deferred",
					Message: "Node didn't have enough resource: cpu, requested: 5000, used: 2000, capacity: 4000",
				},
			},
			expectPodSyncTriggered: "true",
		},
		{
			name:                  "CPU increase in progress, resources unchanged - expect InProgress",
			originalRequests:      v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			newRequests:           v1.ResourceList{v1.ResourceCPU: cpu1500m, v1.ResourceMemory: mem1000M},
			newResourcesAllocated: true,
			expectedAllocatedReqs: v1.ResourceList{v1.ResourceCPU: cpu1500m, v1.ResourceMemory: mem1000M},
			originalInProgress:    true,
			originalPending:       true,

			expectedResize: []*v1.PodCondition{
				{
					Type:    v1.PodResizeInProgress,
					Status:  "True",
					Message: originalInProgressMsg, // Since the allocation didn't change, the condition isn't reset.
				},
			},
			// Should trigger a sync since the conditions changed (to update status), even though
			// the allocated resources are unchanged.
			expectPodSyncTriggered: "true",
		},
		{
			name:                  "CPU increase in progress, new allocation - expect InProgress reset",
			originalRequests:      v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			newRequests:           v1.ResourceList{v1.ResourceCPU: cpu1500m, v1.ResourceMemory: mem1000M},
			expectedAllocatedReqs: v1.ResourceList{v1.ResourceCPU: cpu1500m, v1.ResourceMemory: mem1000M},
			originalInProgress:    true,
			originalPending:       true,
			newGeneration:         1,

			expectedResize: []*v1.PodCondition{
				{
					Type:               v1.PodResizeInProgress,
					Status:             "True",
					Message:            "", // A new generation resets the condition.
					ObservedGeneration: 1,
				},
			},
			expectPodSyncTriggered: "true",
		},
		{
			name:                  "Deferred resize doesn't clear in-progress status",
			originalRequests:      v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			newRequests:           v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem2500M},
			expectedAllocatedReqs: v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			originalInProgress:    true,
			originalPending:       true,

			expectedResize: []*v1.PodCondition{
				{
					Type:    v1.PodResizePending,
					Status:  "True",
					Reason:  "Deferred",
					Message: "Node didn't have enough resource: memory", // Deferred condition should be updated.
				},
				{
					Type:    v1.PodResizeInProgress,
					Status:  "True",
					Message: originalInProgressMsg, // InProgress condition should be unchanged.
				},
			},
			expectPodSyncTriggered: "true",
		},
		{
			name:                  "No resize",
			originalRequests:      v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			newRequests:           v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			expectedAllocatedReqs: v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			expectedResize:        nil,
		},
		{
			name:                  "Increase CPU from min shares",
			originalRequests:      v1.ResourceList{v1.ResourceCPU: cpu2m},
			newRequests:           v1.ResourceList{v1.ResourceCPU: cpu1000m},
			expectedAllocatedReqs: v1.ResourceList{v1.ResourceCPU: cpu1000m},

			expectedResize: []*v1.PodCondition{
				{
					Type:   v1.PodResizeInProgress,
					Status: "True",
				},
			},
			expectPodSyncTriggered: "true",
		},
		{
			name:                  "Decrease CPU to min shares",
			originalRequests:      v1.ResourceList{v1.ResourceCPU: cpu1000m},
			newRequests:           v1.ResourceList{v1.ResourceCPU: cpu2m},
			expectedAllocatedReqs: v1.ResourceList{v1.ResourceCPU: cpu2m},

			expectedResize: []*v1.PodCondition{
				{
					Type:   v1.PodResizeInProgress,
					Status: "True",
				},
			},
			expectPodSyncTriggered: "true",
		},
		{
			name:                  "Increase CPU from min limit",
			originalRequests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("10m")},
			originalLimits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("10m")},
			newRequests:           v1.ResourceList{v1.ResourceCPU: resource.MustParse("10m")}, // Unchanged
			newLimits:             v1.ResourceList{v1.ResourceCPU: resource.MustParse("20m")},
			expectedAllocatedReqs: v1.ResourceList{v1.ResourceCPU: resource.MustParse("10m")},
			expectedAllocatedLims: v1.ResourceList{v1.ResourceCPU: resource.MustParse("20m")},

			expectedResize: []*v1.PodCondition{
				{
					Type:   v1.PodResizeInProgress,
					Status: "True",
				},
			},
			expectPodSyncTriggered: "true",
		},
		{
			name:                  "Decrease CPU to min limit",
			originalRequests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("10m")},
			originalLimits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("20m")},
			newRequests:           v1.ResourceList{v1.ResourceCPU: resource.MustParse("10m")}, // Unchanged
			newLimits:             v1.ResourceList{v1.ResourceCPU: resource.MustParse("10m")},
			expectedAllocatedReqs: v1.ResourceList{v1.ResourceCPU: resource.MustParse("10m")},
			expectedAllocatedLims: v1.ResourceList{v1.ResourceCPU: resource.MustParse("10m")},

			expectedResize: []*v1.PodCondition{
				{
					Type:   v1.PodResizeInProgress,
					Status: "True",
				},
			},
			expectPodSyncTriggered: "true",
		},
		{
			name:                         "pod-level: Request CPU and memory increase - expect InProgress",
			inPlacePodLevelResizeEnabled: true,
			originalPodRequests:          v1.ResourceList{v1.ResourceCPU: cpu1500m, v1.ResourceMemory: mem1500M},
			newPodRequests:               v1.ResourceList{v1.ResourceCPU: cpu2000m, v1.ResourceMemory: mem2000M},
			originalRequests:             v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			newRequests:                  v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			expectedAllocatedReqs:        v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			expectedAllocatedPodReqs:     v1.ResourceList{v1.ResourceCPU: cpu2000m, v1.ResourceMemory: mem2000M},
			expectedResize: []*v1.PodCondition{
				{
					Type:   v1.PodResizeInProgress,
					Status: "True",
				},
			},
			expectPodSyncTriggered: "true",
		},
		{
			name:                         "pod-level: Request CPU and memory decrease - expect InProgress",
			inPlacePodLevelResizeEnabled: true,
			originalPodRequests:          v1.ResourceList{v1.ResourceCPU: cpu1500m, v1.ResourceMemory: mem1500M},
			newPodRequests:               v1.ResourceList{v1.ResourceCPU: cpu1200m, v1.ResourceMemory: mem1200M}, // still > container reqs
			originalRequests:             v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			newRequests:                  v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			expectedAllocatedReqs:        v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			expectedAllocatedPodReqs:     v1.ResourceList{v1.ResourceCPU: cpu1200m, v1.ResourceMemory: mem1200M},
			expectedResize: []*v1.PodCondition{
				{
					Type:    v1.PodResizeInProgress,
					Status:  "True",
					Message: "",
				},
			},
			expectPodSyncTriggered: "true",
		},
		{
			name:                         "pod-level: Request CPU increase beyond current capacity - expect Deferred",
			inPlacePodLevelResizeEnabled: true,
			originalPodRequests:          v1.ResourceList{v1.ResourceCPU: cpu1500m, v1.ResourceMemory: mem1500M},
			newPodRequests:               v1.ResourceList{v1.ResourceCPU: cpu2500m, v1.ResourceMemory: mem1500M},
			originalRequests:             v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			newRequests:                  v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			expectedAllocatedReqs:        v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			expectedAllocatedPodReqs:     v1.ResourceList{v1.ResourceCPU: cpu1500m, v1.ResourceMemory: mem1500M},
			expectedResize: []*v1.PodCondition{
				{
					Type:    v1.PodResizePending,
					Status:  "True",
					Reason:  "Deferred",
					Message: "Node didn't have enough resource: cpu",
				},
			},
			expectPodSyncTriggered: "true",
		},
		{
			name:                         "pod-level: Request memory increase beyond node capacity - expect Deferred",
			inPlacePodLevelResizeEnabled: true,
			originalPodRequests:          v1.ResourceList{v1.ResourceCPU: cpu1500m, v1.ResourceMemory: mem1500M},
			newPodRequests:               v1.ResourceList{v1.ResourceCPU: cpu1500m, v1.ResourceMemory: mem4500M},
			originalRequests:             v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			newRequests:                  v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			expectedAllocatedReqs:        v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			expectedAllocatedPodReqs:     v1.ResourceList{v1.ResourceCPU: cpu1500m, v1.ResourceMemory: mem1500M},
			expectedResize: []*v1.PodCondition{
				{
					Type:    v1.PodResizePending,
					Status:  "True",
					Reason:  "Deferred",
					Message: "Node didn't have enough resource: memory, requested: 4718592000, used: 2147483648, capacity: 4294967296",
				},
			},
			expectPodSyncTriggered: "true",
		},
	}

	for _, tt := range tests {
		for _, containerType := range []string{"regular", "non-sidecar-init", "sidecar"} {
			isInitContainer := containerType != "regular"

			if tt.inPlacePodLevelResizeEnabled && isInitContainer {
				continue // pod level resources makes the distinction between container types irrelevant
			}
			t.Run(fmt.Sprintf("%s/containerType=%s", tt.name, containerType), func(t *testing.T) {
				if tt.inPlacePodLevelResizeEnabled {
					featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodLevelResourcesVerticalScaling, true)
				}
				var originalPod *v1.Pod
				var originalCtr *v1.Container
				if isInitContainer {
					originalPod = testPod2.DeepCopy()
					originalCtr = &originalPod.Spec.InitContainers[0]
					if containerType == "sidecar" {
						originalPod.Spec.InitContainers[0].RestartPolicy = &containerRestartPolicyAlways
					}
				} else {
					originalPod = testPod1.DeepCopy()
					originalCtr = &originalPod.Spec.Containers[0]
				}
				originalPod.Annotations = tt.annotations
				originalCtr.Resources.Requests = tt.originalRequests
				originalCtr.Resources.Limits = tt.originalLimits
				if tt.originalPodRequests != nil {
					originalPod.Spec.Resources = &v1.ResourceRequirements{Requests: tt.originalPodRequests.DeepCopy()}
				}

				newPod := originalPod.DeepCopy()
				newPod.Generation = tt.newGeneration
				if isInitContainer {
					newPod.Spec.InitContainers[0].Resources.Requests = tt.newRequests
					newPod.Spec.InitContainers[0].Resources.Limits = tt.newLimits
				} else {
					newPod.Spec.Containers[0].Resources.Requests = tt.newRequests
					newPod.Spec.Containers[0].Resources.Limits = tt.newLimits
				}
				if tt.newPodRequests != nil {
					if newPod.Spec.Resources == nil {
						newPod.Spec.Resources = &v1.ResourceRequirements{}
					}
					newPod.Spec.Resources.Requests = tt.newPodRequests.DeepCopy()
				}

				podStatus := &kubecontainer.PodStatus{
					ID:        originalPod.UID,
					Name:      originalPod.Name,
					Namespace: originalPod.Namespace,
				}

				podStatus.ContainerStatuses = make([]*kubecontainer.Status, len(originalPod.Spec.Containers)+len(originalPod.Spec.InitContainers))
				for i, c := range originalPod.Spec.InitContainers {
					setContainerStatus(podStatus, &c, i)
				}
				for i, c := range originalPod.Spec.Containers {
					setContainerStatus(podStatus, &c, i+len(originalPod.Spec.InitContainers))
				}
				allocationManager := makeAllocationManager(t, &containertest.FakeRuntime{PodStatus: *podStatus}, []*v1.Pod{testPod1, testPod2, testPod3}, nil)

				for _, p := range []*v1.Pod{testPod1, testPod2, testPod3} {
					require.NoError(t, allocationManager.SetAllocatedPod(logger, p))
				}
				if !tt.newResourcesAllocated {
					require.NoError(t, allocationManager.SetAllocatedPod(logger, originalPod))
				} else {
					require.NoError(t, allocationManager.SetAllocatedPod(logger, newPod))
				}
				t.Cleanup(func() {
					for _, p := range []*v1.Pod{testPod1, testPod2, testPod3} {
						allocationManager.RemovePod(logger, p.UID)
					}
				})

				if tt.originalInProgress {
					allocationManager.(*manager).statusManager.SetPodResizeInProgressCondition(originalPod.UID, "", originalInProgressMsg, 0)
				}
				if tt.originalPending {
					allocationManager.(*manager).statusManager.SetPodResizePendingCondition(originalPod.UID, v1.PodReasonDeferred, originalPendingMsg, 0)
				}

				allocationManager.(*manager).podProvider.(*fakePodProvider).getPodByUID = func(uid types.UID) (*v1.Pod, bool) {
					return newPod, true
				}
				allocationManager.PushPendingAllocation(logger, originalPod.UID)
				allocationManager.RetryPendingAllocations(tCtx, TriggerReasonPodUpdated)

				var updatedPod *v1.Pod
				if allocationManager.(*manager).statusManager.IsPodResizeInfeasible(newPod.UID) || allocationManager.(*manager).statusManager.IsPodResizeDeferred(newPod.UID) {
					updatedPod = originalPod
				} else {
					updatedPod = newPod
				}

				var updatedPodCtr v1.Container
				if isInitContainer {
					updatedPodCtr = updatedPod.Spec.InitContainers[0]
				} else {
					updatedPodCtr = updatedPod.Spec.Containers[0]
				}
				assert.Equal(t, tt.expectedAllocatedReqs, updatedPodCtr.Resources.Requests, "updated pod spec requests")
				assert.Equal(t, tt.expectedAllocatedLims, updatedPodCtr.Resources.Limits, "updated pod spec limits")

				if tt.inPlacePodLevelResizeEnabled {
					if tt.expectedAllocatedPodReqs != nil {
						require.NotNil(t, updatedPod.Spec.Resources)
						assert.Equal(t, tt.expectedAllocatedPodReqs, updatedPod.Spec.Resources.Requests, "updated pod spec pod requests")
					} else if updatedPod.Spec.Resources != nil {
						assert.Empty(t, updatedPod.Spec.Resources.Requests, "updated pod spec pod requests should be empty")
					}

					alloc, found := allocationManager.(*manager).allocated.GetPodLevelResources(newPod.UID)
					if tt.expectedAllocatedPodReqs != nil {
						require.True(t, found, "pod allocation")
						require.NotNil(t, alloc)
						assert.Equal(t, tt.expectedAllocatedPodReqs, alloc.Requests, "stored pod request allocation")
					} else {
						require.Nil(t, alloc, "pod allocation should not be found")
					}
				}

				alloc, found := allocationManager.GetContainerResourceAllocation(newPod.UID, updatedPodCtr.Name)
				require.True(t, found, "container allocation")
				assert.Equal(t, tt.expectedAllocatedReqs, alloc.Requests, "stored container request allocation")
				assert.Equal(t, tt.expectedAllocatedLims, alloc.Limits, "stored container limit allocation")

				resizeStatus := allocationManager.(*manager).statusManager.GetPodResizeConditions(newPod.UID)
				verifyResizeConditions(t, tt.expectedResize, resizeStatus)
				assert.Equal(t, tt.expectPodSyncTriggered, newPod.Annotations["pod-sync-triggered"], "pod sync annotation should be set")
			})
		}
	}
}

func TestRetryPendingResizesGuanteedQOSPods(t *testing.T) {
	if goruntime.GOOS == "windows" {
		t.Skip("InPlacePodVerticalScaling is not currently supported for Windows")
	}
	logger, tCtx := ktesting.NewTestContext(t)

	nodeConfig := cm.NodeConfig{}
	nodeConfig.CPUManagerPolicy = string(cpumanager.PolicyStatic)
	nodeConfig.MemoryManagerPolicy = string(memorymanager.PolicyTypeStatic)

	createTestPod := func(uid types.UID, name, namespace string, req, lim v1.ResourceList, isSidecar bool) *v1.Pod {
		pod := &v1.Pod{
			ObjectMeta: metav1.ObjectMeta{UID: uid, Name: name, Namespace: namespace},
			Status:     v1.PodStatus{Phase: v1.PodRunning},
		}

		if isSidecar {
			restartPolicy := v1.ContainerRestartPolicyAlways
			pod.Spec.InitContainers = []v1.Container{
				{
					Name:          "c1",
					Image:         "test-image",
					Resources:     v1.ResourceRequirements{Requests: req, Limits: lim},
					RestartPolicy: &restartPolicy,
				},
			}
			pod.Status.InitContainerStatuses = []v1.ContainerStatus{{Name: "c1", AllocatedResources: req}}
		} else {
			pod.Spec.Containers = []v1.Container{
				{
					Name:      "c1",
					Image:     "test-image",
					Resources: v1.ResourceRequirements{Requests: req, Limits: lim},
				},
			}
			pod.Status.ContainerStatuses = []v1.ContainerStatus{{Name: "c1", AllocatedResources: req}}
		}
		return pod
	}

	cpu500m := resource.MustParse("500m")
	cpu1000m := resource.MustParse("1")
	cpu2000m := resource.MustParse("2")
	mem500M := resource.MustParse("500Mi")
	mem1000M := resource.MustParse("1Gi")
	mem2000M := resource.MustParse("2Gi")

	// Set requests and limits to be the same for guaranteed QOS pods
	guaranteedQOSPod := createTestPod("1111", "pod1", "ns1", v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M}, v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M}, false)
	guaranteedQOSPodWithSidecar := createTestPod("2222", "pod2", "ns2", v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M}, v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M}, true)
	// Set requests and limits to be different for best effort pods
	bestEffortPod := createTestPod("333", "pod3", "ns3", v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem500M}, v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M}, false)
	bestEffortPodWithSidecar := createTestPod("444", "pod4", "ns4", v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem500M}, v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M}, true)

	tests := []struct {
		name                           string
		originalRequests               v1.ResourceList
		newRequests                    v1.ResourceList
		originalLimits                 v1.ResourceList
		podsToTest                     []*v1.Pod
		newLimits                      v1.ResourceList
		expectedAllocatedReqs          v1.ResourceList
		expectedAllocatedLims          v1.ResourceList
		expectedResize                 []*v1.PodCondition
		ipprExclusiveCPUsFeatureGate   bool
		ipprExclusiveMemoryFeatureGate bool
	}{
		{
			name:                           "Guaranteed QOS pod - CPU resize with `InPlacePodVerticalScalingExclusiveCPUs`feature gate off and only CPU resize. Infeasible due to static cpu policy",
			originalRequests:               v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			originalLimits:                 v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			podsToTest:                     []*v1.Pod{guaranteedQOSPod, guaranteedQOSPodWithSidecar},
			ipprExclusiveCPUsFeatureGate:   false,
			ipprExclusiveMemoryFeatureGate: true,
			newRequests:                    v1.ResourceList{v1.ResourceCPU: cpu2000m, v1.ResourceMemory: mem1000M},
			newLimits:                      v1.ResourceList{v1.ResourceCPU: cpu2000m, v1.ResourceMemory: mem1000M},
			expectedAllocatedReqs:          v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			expectedAllocatedLims:          v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			expectedResize: []*v1.PodCondition{
				{
					Type:    v1.PodResizePending,
					Status:  "True",
					Reason:  "Infeasible",
					Message: "Resize is infeasible for Guaranteed Pods when CPU allocation mode is exclusive",
				},
			},
		},
		{
			name:                           "Guaranteed QOS pod - Memory resize with `InPlacePodVerticalScalingExclusiveMemory` feature gates off and only memory resize. Infeasible due to static memory policy",
			originalRequests:               v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			originalLimits:                 v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			podsToTest:                     []*v1.Pod{guaranteedQOSPod, guaranteedQOSPodWithSidecar},
			ipprExclusiveCPUsFeatureGate:   true,
			ipprExclusiveMemoryFeatureGate: false,
			newRequests:                    v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem2000M},
			newLimits:                      v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem2000M},
			expectedAllocatedReqs:          v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			expectedAllocatedLims:          v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			expectedResize: []*v1.PodCondition{
				{
					Type:    v1.PodResizePending,
					Status:  "True",
					Reason:  "Infeasible",
					Message: "Resize is infeasible for Guaranteed Pods when memory allocation mode is exclusive",
				},
			},
		},
		{
			name:                           "Guaranteed QOS pod - CPU and Memory resize with both feature gates off. Infeasible due to static cpu policy",
			originalRequests:               v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			originalLimits:                 v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			podsToTest:                     []*v1.Pod{guaranteedQOSPod, guaranteedQOSPodWithSidecar},
			ipprExclusiveCPUsFeatureGate:   false,
			ipprExclusiveMemoryFeatureGate: false,
			newRequests:                    v1.ResourceList{v1.ResourceCPU: cpu2000m, v1.ResourceMemory: mem2000M},
			newLimits:                      v1.ResourceList{v1.ResourceCPU: cpu2000m, v1.ResourceMemory: mem2000M},
			expectedAllocatedReqs:          v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			expectedAllocatedLims:          v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			expectedResize: []*v1.PodCondition{
				{
					Type:    v1.PodResizePending,
					Status:  "True",
					Reason:  "Infeasible",
					Message: "Resize is infeasible for Guaranteed Pods when CPU allocation mode is exclusive",
				},
			},
		},
		{
			name:                           "BestEffortPod - CPU and Memory limit resize. Resize in progess. Static CPU and Memory policy feature gate settings should not affect best effort pods",
			originalRequests:               v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem500M},
			originalLimits:                 v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			podsToTest:                     []*v1.Pod{bestEffortPod, bestEffortPodWithSidecar},
			ipprExclusiveCPUsFeatureGate:   false,
			ipprExclusiveMemoryFeatureGate: false,
			newRequests:                    v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem500M},
			newLimits:                      v1.ResourceList{v1.ResourceCPU: cpu2000m, v1.ResourceMemory: mem1000M},
			expectedAllocatedReqs:          v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem500M},
			expectedAllocatedLims:          v1.ResourceList{v1.ResourceCPU: cpu2000m, v1.ResourceMemory: mem1000M},
			expectedResize: []*v1.PodCondition{
				{
					Type:   v1.PodResizeInProgress,
					Status: "True",
				},
			},
		},
	}

	for _, tt := range tests {
		for _, originalPod := range tt.podsToTest {
			isSidecarContainer := len(originalPod.Spec.InitContainers) > 0
			t.Run(fmt.Sprintf("%s/sidecar=%t", tt.name, isSidecarContainer), func(t *testing.T) {
				featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
					features.InPlacePodVerticalScalingExclusiveCPUs:   tt.ipprExclusiveCPUsFeatureGate,
					features.InPlacePodVerticalScalingExclusiveMemory: tt.ipprExclusiveMemoryFeatureGate,
				})
				var originalCtr *v1.Container

				if isSidecarContainer {
					originalCtr = &originalPod.Spec.InitContainers[0]
				} else {
					originalCtr = &originalPod.Spec.Containers[0]
				}

				originalCtr.Resources.Requests = tt.originalRequests
				originalCtr.Resources.Limits = tt.originalLimits

				newPod := originalPod.DeepCopy()
				if isSidecarContainer {
					newPod.Spec.InitContainers[0].Resources.Requests = tt.newRequests
					newPod.Spec.InitContainers[0].Resources.Limits = tt.newLimits
				} else {
					newPod.Spec.Containers[0].Resources.Requests = tt.newRequests
					newPod.Spec.Containers[0].Resources.Limits = tt.newLimits
				}

				podStatus := &kubecontainer.PodStatus{
					ID:        originalPod.UID,
					Name:      originalPod.Name,
					Namespace: originalPod.Namespace,
				}

				setContainerStatus := func(podStatus *kubecontainer.PodStatus, c *v1.Container, idx int) {
					podStatus.ContainerStatuses[idx] = &kubecontainer.Status{
						Name:  c.Name,
						State: kubecontainer.ContainerStateRunning,
						Resources: &kubecontainer.ContainerResources{
							CPURequest:  c.Resources.Requests.Cpu(),
							CPULimit:    c.Resources.Limits.Cpu(),
							MemoryLimit: c.Resources.Limits.Memory(),
						},
					}
				}

				podStatus.ContainerStatuses = make([]*kubecontainer.Status, len(originalPod.Spec.Containers)+len(originalPod.Spec.InitContainers))
				for i, c := range originalPod.Spec.InitContainers {
					setContainerStatus(podStatus, &c, i)
				}
				for i, c := range originalPod.Spec.Containers {
					setContainerStatus(podStatus, &c, i+len(originalPod.Spec.InitContainers))
				}
				allocationManager := makeAllocationManager(t, &containertest.FakeRuntime{PodStatus: *podStatus}, []*v1.Pod{guaranteedQOSPod, guaranteedQOSPodWithSidecar, bestEffortPod}, &nodeConfig)

				require.NoError(t, allocationManager.SetAllocatedPod(logger, originalPod))
				t.Cleanup(func() { allocationManager.RemovePod(logger, originalPod.UID) })

				allocationManager.(*manager).podProvider.(*fakePodProvider).getPodByUID = func(uid types.UID) (*v1.Pod, bool) {
					return newPod, true
				}
				allocationManager.PushPendingAllocation(logger, originalPod.UID)
				allocationManager.RetryPendingAllocations(tCtx, TriggerReasonPodUpdated)

				var updatedPod *v1.Pod
				if allocationManager.(*manager).statusManager.IsPodResizeInfeasible(newPod.UID) || allocationManager.(*manager).statusManager.IsPodResizeDeferred(newPod.UID) {
					updatedPod = originalPod
				} else {
					updatedPod = newPod
				}

				var updatedPodCtr v1.Container
				if isSidecarContainer {
					updatedPodCtr = updatedPod.Spec.InitContainers[0]
				} else {
					updatedPodCtr = updatedPod.Spec.Containers[0]
				}
				assert.Equal(t, tt.expectedAllocatedReqs, updatedPodCtr.Resources.Requests, "updated pod spec requests")
				assert.Equal(t, tt.expectedAllocatedLims, updatedPodCtr.Resources.Limits, "updated pod spec limits")

				alloc, found := allocationManager.GetContainerResourceAllocation(newPod.UID, updatedPodCtr.Name)
				require.True(t, found, "container allocation")
				assert.Equal(t, tt.expectedAllocatedReqs, alloc.Requests, "stored container request allocation")
				assert.Equal(t, tt.expectedAllocatedLims, alloc.Limits, "stored container limit allocation")

				resizeStatus := allocationManager.(*manager).statusManager.GetPodResizeConditions(newPod.UID)
				verifyResizeConditions(t, tt.expectedResize, resizeStatus)
			})
		}
	}
}

func TestRetryPendingResizesMemoryBackedVolumes(t *testing.T) {
	if goruntime.GOOS == "windows" {
		t.Skip("InPlacePodVerticalScaling is not currently supported for Windows")
	}
	tCtx := ktesting.Init(t)

	logger := klog.FromContext(tCtx)

	quantity100Mi := resource.MustParse("100Mi")
	quantity200Mi := resource.MustParse("200Mi")
	cpu1000m := resource.MustParse("1")
	cpu2000m := resource.MustParse("2")
	defaultCPU := v1.ResourceList{v1.ResourceCPU: resource.MustParse("100m")}

	createTestPod := func(uid types.UID, name string, req, lim v1.ResourceList, limit *resource.Quantity) *v1.Pod {
		pod := &v1.Pod{
			ObjectMeta: metav1.ObjectMeta{UID: uid, Name: name, Namespace: "default"},
			Spec: v1.PodSpec{
				Containers: []v1.Container{
					{
						Name:      "c1",
						Image:     "test-image",
						Resources: v1.ResourceRequirements{Requests: req, Limits: lim},
					},
				},
				Volumes: []v1.Volume{
					{
						Name: "vol-1",
						VolumeSource: v1.VolumeSource{
							EmptyDir: &v1.EmptyDirVolumeSource{
								Medium:    v1.StorageMediumMemory,
								SizeLimit: limit,
							},
						},
					},
				},
			},
			Status: v1.PodStatus{
				Phase: v1.PodRunning,
				ContainerStatuses: []v1.ContainerStatus{
					{
						Name:               "c1",
						AllocatedResources: req,
					},
				},
			},
		}
		return pod
	}

	tests := []struct {
		name                string
		originalCPURequests v1.ResourceList
		newCPURequests      v1.ResourceList
		originalCPULimits   v1.ResourceList
		newCPULimits        v1.ResourceList
		originalLimit       *resource.Quantity
		newLimit            *resource.Quantity
		cgroupVersion       int
		expectedResize      []*v1.PodCondition
		expectSuccess       bool
	}{
		{
			name:          "Resize succeeds on cgroups v2",
			originalLimit: &quantity100Mi,
			newLimit:      &quantity200Mi,
			cgroupVersion: 2,
			expectedResize: []*v1.PodCondition{
				{
					Type:   v1.PodResizeInProgress,
					Status: "True",
				},
			},
			expectSuccess: true,
		},
		{
			name:          "Resize fails on cgroups v1",
			originalLimit: &quantity100Mi,
			newLimit:      &quantity200Mi,
			cgroupVersion: 1,
			expectedResize: []*v1.PodCondition{
				{
					Type:    v1.PodResizePending,
					Status:  "True",
					Reason:  "Infeasible",
					Message: "Memory-backed emptyDir volume resize is not supported on cgroups v1",
				},
			},
			expectSuccess: false,
		},
		{
			name:                "Resize fails on cgroups v1 when accompanied by CPU resize (atomic failure)",
			originalCPURequests: v1.ResourceList{v1.ResourceCPU: cpu1000m},
			newCPURequests:      v1.ResourceList{v1.ResourceCPU: cpu2000m},
			originalCPULimits:   v1.ResourceList{v1.ResourceCPU: cpu1000m},
			newCPULimits:        v1.ResourceList{v1.ResourceCPU: cpu2000m},
			originalLimit:       &quantity100Mi,
			newLimit:            &quantity200Mi,
			cgroupVersion:       1,
			expectedResize: []*v1.PodCondition{
				{
					Type:    v1.PodResizePending,
					Status:  "True",
					Reason:  "Infeasible",
					Message: "Memory-backed emptyDir volume resize is not supported on cgroups v1",
				},
			},
			expectSuccess: false,
		},
		{
			name:                "Resize succeeds on cgroups v2 when accompanied by CPU resize",
			originalCPURequests: v1.ResourceList{v1.ResourceCPU: cpu1000m},
			newCPURequests:      v1.ResourceList{v1.ResourceCPU: cpu2000m},
			originalCPULimits:   v1.ResourceList{v1.ResourceCPU: cpu1000m},
			newCPULimits:        v1.ResourceList{v1.ResourceCPU: cpu2000m},
			originalLimit:       &quantity100Mi,
			newLimit:            &quantity200Mi,
			cgroupVersion:       2,
			expectedResize: []*v1.PodCondition{
				{
					Type:   v1.PodResizeInProgress,
					Status: "True",
				},
			},
			expectSuccess: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodVerticalScalingMemoryBackedVolumes, true)

			origReq := tt.originalCPURequests
			if origReq == nil {
				origReq = defaultCPU
			}
			origLim := tt.originalCPULimits
			if origLim == nil {
				origLim = defaultCPU
			}
			newReq := tt.newCPURequests
			if newReq == nil {
				newReq = defaultCPU
			}
			newLim := tt.newCPULimits
			if newLim == nil {
				newLim = defaultCPU
			}

			originalPod := createTestPod("1111", "pod1", origReq, origLim, tt.originalLimit)
			newPod := createTestPod("1111", "pod1", newReq, newLim, tt.newLimit)

			nodeConfig := cm.NodeConfig{}
			nodeConfig.CgroupVersion = tt.cgroupVersion

			podStatus := &kubecontainer.PodStatus{
				ID:        originalPod.UID,
				Name:      originalPod.Name,
				Namespace: originalPod.Namespace,
				ContainerStatuses: []*kubecontainer.Status{
					{
						Name:  "c1",
						State: kubecontainer.ContainerStateRunning,
						Resources: &kubecontainer.ContainerResources{
							CPURequest: origReq.Cpu(),
							CPULimit:   origLim.Cpu(),
						},
					},
				},
			}

			allocationManager := makeAllocationManager(t, &containertest.FakeRuntime{PodStatus: *podStatus}, []*v1.Pod{originalPod}, &nodeConfig)

			require.NoError(t, allocationManager.SetAllocatedPod(logger, originalPod))
			t.Cleanup(func() { allocationManager.RemovePod(logger, originalPod.UID) })

			allocationManager.(*manager).podProvider.(*fakePodProvider).getPodByUID = func(uid types.UID) (*v1.Pod, bool) {
				return newPod, true
			}
			allocationManager.PushPendingAllocation(logger, originalPod.UID)
			allocationManager.RetryPendingAllocations(tCtx, TriggerReasonPodUpdated)

			resizeStatus := allocationManager.(*manager).statusManager.GetPodResizeConditions(newPod.UID)
			verifyResizeConditions(t, tt.expectedResize, resizeStatus)

			allocatedPod, _ := allocationManager.UpdatePodFromAllocation(newPod.DeepCopy())
			if tt.expectSuccess {
				assert.Equal(t, tt.newLimit.Value(), allocatedPod.Spec.Volumes[0].EmptyDir.SizeLimit.Value(), "limit should be updated to new value")
				newCPU := newReq[v1.ResourceCPU]
				allocatedCPU := allocatedPod.Spec.Containers[0].Resources.Requests[v1.ResourceCPU]
				assert.Equal(t, newCPU.MilliValue(), allocatedCPU.MilliValue(), "CPU request should be updated")
			} else {
				assert.Equal(t, tt.originalLimit.Value(), allocatedPod.Spec.Volumes[0].EmptyDir.SizeLimit.Value(), "limit should remain at original value")
				origCPU := origReq[v1.ResourceCPU]
				allocatedCPU := allocatedPod.Spec.Containers[0].Resources.Requests[v1.ResourceCPU]
				assert.Equal(t, origCPU.MilliValue(), allocatedCPU.MilliValue(), "CPU request should remain at original value")
			}
		})
	}
}

func TestRetryPendingResizesWithSwap(t *testing.T) {
	if goruntime.GOOS == "windows" {
		t.Skip("InPlacePodVerticalScaling is not currently supported for Windows")
	}
	metrics.Register()
	metrics.PodInfeasibleResizes.Reset()

	logger, tCtx := ktesting.NewTestContext(t)
	noSwapContainerName, swapContainerName := "test-container-noswap", "test-container-limitedswap"

	cpu500m := resource.MustParse("500m")
	cpu1000m := resource.MustParse("1")
	mem500M := resource.MustParse("500Mi")
	mem1000M := resource.MustParse("1Gi")
	testPod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			UID:       "1111",
			Name:      "pod1",
			Namespace: "ns1",
		},
		Spec: v1.PodSpec{
			Containers: []v1.Container{
				{
					Name:  "c1",
					Image: "i1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
					},
				},
			},
		},
		Status: v1.PodStatus{
			Phase: v1.PodRunning,
			ContainerStatuses: []v1.ContainerStatus{
				{
					Name:               "c1",
					AllocatedResources: v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
					Resources:          &v1.ResourceRequirements{},
				},
			},
		},
	}

	tests := []struct {
		name                  string
		newRequests           v1.ResourceList
		expectedAllocatedReqs v1.ResourceList
		resizePolicy          v1.ContainerResizePolicy
		swapBehavior          kubetypes.SwapBehavior
		expectedResize        []*v1.PodCondition
		expectedMetrics       string
	}{
		{
			name:                  "NoSwap Request Memory decrease ResizePolicy RestartContainer - expect InProgress",
			newRequests:           v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem500M},
			expectedAllocatedReqs: v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem500M},
			swapBehavior:          kubetypes.NoSwap,
			resizePolicy:          v1.ContainerResizePolicy{ResourceName: v1.ResourceMemory, RestartPolicy: v1.RestartContainer},
			expectedResize: []*v1.PodCondition{
				{
					Type:   v1.PodResizeInProgress,
					Status: "True",
				},
			},
		},
		{
			name:                  "LimitedSwap Request Memory increase with ResizePolicy RestartContainer - expect InProgress",
			newRequests:           v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem500M},
			expectedAllocatedReqs: v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem500M},
			swapBehavior:          kubetypes.LimitedSwap,
			resizePolicy:          v1.ContainerResizePolicy{ResourceName: v1.ResourceMemory, RestartPolicy: v1.RestartContainer},
			expectedResize: []*v1.PodCondition{
				{
					Type:   v1.PodResizeInProgress,
					Status: "True",
				},
			},
		},
		{
			name:                  "LimitedSwap Request Memory increase with ResizePolicy NotRequired - expect Infeasible",
			newRequests:           v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem500M},
			expectedAllocatedReqs: v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
			swapBehavior:          kubetypes.LimitedSwap,
			resizePolicy:          v1.ContainerResizePolicy{ResourceName: v1.ResourceMemory, RestartPolicy: v1.NotRequired},
			expectedResize: []*v1.PodCondition{
				{
					Type:    v1.PodResizePending,
					Status:  "True",
					Reason:  "Infeasible",
					Message: "In-place resize of containers with swap is not supported",
				},
			},
			expectedMetrics: `
				# HELP kubelet_pod_infeasible_resizes_total [ALPHA] Number of infeasible resizes for pods. Labels 'container_resources' and 'pod_resources' report whether the resize changes container-level and pod-level spec resources, respectively.
				# TYPE kubelet_pod_infeasible_resizes_total counter
				kubelet_pod_infeasible_resizes_total{container_resources="true",pod_resources="false",reason_detail="swap_limitation"} 1
			`,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			originalPod := testPod.DeepCopy()
			originalPod.Spec.Containers[0].ResizePolicy = []v1.ContainerResizePolicy{tt.resizePolicy}
			if tt.swapBehavior == kubetypes.NoSwap {
				originalPod.Spec.Containers[0].Name = noSwapContainerName
			} else {
				originalPod.Spec.Containers[0].Name = swapContainerName
			}
			newPod := originalPod.DeepCopy()
			newPod.Spec.Containers[0].Resources.Requests = tt.newRequests

			podStatus := &kubecontainer.PodStatus{
				ID:        originalPod.UID,
				Name:      originalPod.Name,
				Namespace: originalPod.Namespace,
			}

			podStatus.ContainerStatuses = make([]*kubecontainer.Status, len(originalPod.Spec.Containers))
			for i, c := range originalPod.Spec.Containers {
				setContainerStatus(podStatus, &c, i)
			}
			runtime := &containertest.FakeRuntime{
				SwapBehavior: map[string]kubetypes.SwapBehavior{
					noSwapContainerName: kubetypes.NoSwap,
					swapContainerName:   kubetypes.LimitedSwap,
				},
				PodStatus: *podStatus,
			}
			allocationManager := makeAllocationManager(t, runtime, []*v1.Pod{testPod}, nil)

			require.NoError(t, allocationManager.SetAllocatedPod(logger, originalPod))
			t.Cleanup(func() { allocationManager.RemovePod(logger, originalPod.UID) })

			allocationManager.(*manager).podProvider.(*fakePodProvider).getPodByUID = func(uid types.UID) (*v1.Pod, bool) {
				return newPod, true
			}
			allocationManager.PushPendingAllocation(logger, testPod.UID)
			allocationManager.RetryPendingAllocations(tCtx, TriggerReasonPodUpdated)

			var updatedPod *v1.Pod
			if allocationManager.(*manager).statusManager.IsPodResizeInfeasible(newPod.UID) {
				updatedPod = originalPod
			} else {
				updatedPod = newPod
			}

			updatedPodCtr := updatedPod.Spec.Containers[0]
			assert.Equal(t, tt.expectedAllocatedReqs, updatedPodCtr.Resources.Requests, "updated pod spec requests")

			alloc, found := allocationManager.GetContainerResourceAllocation(newPod.UID, updatedPodCtr.Name)
			require.True(t, found, "container allocation")
			assert.Equal(t, tt.expectedAllocatedReqs, alloc.Requests, "stored container request allocation")

			resizeStatus := allocationManager.(*manager).statusManager.GetPodResizeConditions(newPod.UID)
			verifyResizeConditions(t, tt.expectedResize, resizeStatus)
			assert.Equal(t, "true", newPod.Annotations["pod-sync-triggered"], "pod sync annotation should be set")

			assert.NoError(t, testutil.GatherAndCompare(
				legacyregistry.DefaultGatherer, strings.NewReader(tt.expectedMetrics), "kubelet_pod_infeasible_resizes_total",
			))
		})
	}
}

func TestRetryPendingPodLevelResizesWithSwap(t *testing.T) {
	if goruntime.GOOS != "linux" {
		t.Skip("In-place pod-level resources resize is only supported on Linux")
	}
	metrics.Register()

	featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
		features.PodLevelResources:                       true,
		features.InPlacePodLevelResourcesVerticalScaling: true,
	})
	logger, tCtx := ktesting.NewTestContext(t)
	noSwapContainerName, swapContainerName := "plr-noswap", "plr-limitedswap"

	cpu500m := resource.MustParse("500m")
	cpu1 := resource.MustParse("1")
	mem1Gi := resource.MustParse("1Gi")
	mem2Gi := resource.MustParse("2Gi")
	mem4Gi := resource.MustParse("4Gi")
	mem6Gi := resource.MustParse("6Gi")

	basePod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			UID:       "plr-swap-resize-1",
			Name:      "pod-plr",
			Namespace: "ns1",
		},
		Spec: v1.PodSpec{
			Resources: &v1.ResourceRequirements{
				Requests: v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem1Gi},
				Limits:   v1.ResourceList{v1.ResourceCPU: cpu1, v1.ResourceMemory: mem4Gi},
			},
			Containers: []v1.Container{
				{
					Name:  swapContainerName,
					Image: "i1",
					ResizePolicy: []v1.ContainerResizePolicy{
						{ResourceName: v1.ResourceMemory, RestartPolicy: v1.RestartContainer},
					},
				},
			},
		},
		Status: v1.PodStatus{
			Phase: v1.PodRunning,
			ContainerStatuses: []v1.ContainerStatus{
				{
					Name:      swapContainerName,
					Resources: &v1.ResourceRequirements{},
				},
			},
		},
	}

	tests := []struct {
		name               string
		disablePLRScaling  bool
		swapBehavior       kubetypes.SwapBehavior
		origPodResources   *v1.ResourceRequirements
		newPodResources    *v1.ResourceRequirements
		origCtrResources   *v1.ResourceRequirements
		newCtrResources    *v1.ResourceRequirements
		expectInfeasible   bool
		expectedConditions []*v1.PodCondition
		expectedMetrics    string
	}{
		{
			name:         "LimitedSwap pod-level memory request resize is rejected even with container RestartContainer policy",
			swapBehavior: kubetypes.LimitedSwap,
			newPodResources: &v1.ResourceRequirements{
				Requests: v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem2Gi},
				Limits:   v1.ResourceList{v1.ResourceCPU: cpu1, v1.ResourceMemory: mem4Gi},
			},
			expectInfeasible: true,
			expectedConditions: []*v1.PodCondition{
				{
					Type:    v1.PodResizePending,
					Status:  v1.ConditionTrue,
					Reason:  v1.PodReasonInfeasible,
					Message: "In-place resize of containers with swap is not supported",
				},
			},
			expectedMetrics: `
				# HELP kubelet_pod_infeasible_resizes_total [ALPHA] Number of infeasible resizes for pods. Labels 'container_resources' and 'pod_resources' report whether the resize changes container-level and pod-level spec resources, respectively.
				# TYPE kubelet_pod_infeasible_resizes_total counter
				kubelet_pod_infeasible_resizes_total{container_resources="false",pod_resources="true",reason_detail="swap_limitation"} 1
			`,
		},
		{
			name:         "LimitedSwap pod-level memory limit resize keeping req < lim is allowed",
			swapBehavior: kubetypes.LimitedSwap,
			newPodResources: &v1.ResourceRequirements{
				Requests: v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem1Gi},
				Limits:   v1.ResourceList{v1.ResourceCPU: cpu1, v1.ResourceMemory: mem6Gi},
			},
			expectInfeasible: false,
			expectedConditions: []*v1.PodCondition{
				{
					Type:   v1.PodResizeInProgress,
					Status: v1.ConditionTrue,
				},
			},
		},
		{
			name:         "LimitedSwap pod-level memory limit resize flipping eligibility (req < lim to req == lim) is rejected",
			swapBehavior: kubetypes.LimitedSwap,
			origPodResources: &v1.ResourceRequirements{
				Requests: v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem2Gi},
				Limits:   v1.ResourceList{v1.ResourceCPU: cpu1, v1.ResourceMemory: mem4Gi},
			},
			newPodResources: &v1.ResourceRequirements{
				Requests: v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem2Gi},
				Limits:   v1.ResourceList{v1.ResourceCPU: cpu1, v1.ResourceMemory: mem2Gi},
			},
			expectInfeasible: true,
			expectedConditions: []*v1.PodCondition{
				{
					Type:    v1.PodResizePending,
					Status:  v1.ConditionTrue,
					Reason:  v1.PodReasonInfeasible,
					Message: "In-place resize of containers with swap is not supported",
				},
			},
			expectedMetrics: `
				# HELP kubelet_pod_infeasible_resizes_total [ALPHA] Number of infeasible resizes for pods. Labels 'container_resources' and 'pod_resources' report whether the resize changes container-level and pod-level spec resources, respectively.
				# TYPE kubelet_pod_infeasible_resizes_total counter
				kubelet_pod_infeasible_resizes_total{container_resources="false",pod_resources="true",reason_detail="swap_limitation"} 1
			`,
		},
		{
			name:         "LimitedSwap pod-level memory limit resize flipping eligibility (req == lim to req < lim) is rejected",
			swapBehavior: kubetypes.LimitedSwap,
			origPodResources: &v1.ResourceRequirements{
				Requests: v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem2Gi},
				Limits:   v1.ResourceList{v1.ResourceCPU: cpu1, v1.ResourceMemory: mem2Gi},
			},
			newPodResources: &v1.ResourceRequirements{
				Requests: v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem2Gi},
				Limits:   v1.ResourceList{v1.ResourceCPU: cpu1, v1.ResourceMemory: mem4Gi},
			},
			expectInfeasible: true,
			expectedConditions: []*v1.PodCondition{
				{
					Type:    v1.PodResizePending,
					Status:  v1.ConditionTrue,
					Reason:  v1.PodReasonInfeasible,
					Message: "In-place resize of containers with swap is not supported",
				},
			},
			expectedMetrics: `
				# HELP kubelet_pod_infeasible_resizes_total [ALPHA] Number of infeasible resizes for pods. Labels 'container_resources' and 'pod_resources' report whether the resize changes container-level and pod-level spec resources, respectively.
				# TYPE kubelet_pod_infeasible_resizes_total counter
				kubelet_pod_infeasible_resizes_total{container_resources="false",pod_resources="true",reason_detail="swap_limitation"} 1
			`,
		},
		{
			name:         "LimitedSwap pod-level memory request resize flipping eligibility (req < lim to req == lim) is rejected",
			swapBehavior: kubetypes.LimitedSwap,
			origPodResources: &v1.ResourceRequirements{
				Requests: v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem2Gi},
				Limits:   v1.ResourceList{v1.ResourceCPU: cpu1, v1.ResourceMemory: mem4Gi},
			},
			newPodResources: &v1.ResourceRequirements{
				Requests: v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem4Gi},
				Limits:   v1.ResourceList{v1.ResourceCPU: cpu1, v1.ResourceMemory: mem4Gi},
			},
			expectInfeasible: true,
			expectedConditions: []*v1.PodCondition{
				{
					Type:    v1.PodResizePending,
					Status:  v1.ConditionTrue,
					Reason:  v1.PodReasonInfeasible,
					Message: "In-place resize of containers with swap is not supported",
				},
			},
			expectedMetrics: `
				# HELP kubelet_pod_infeasible_resizes_total [ALPHA] Number of infeasible resizes for pods. Labels 'container_resources' and 'pod_resources' report whether the resize changes container-level and pod-level spec resources, respectively.
				# TYPE kubelet_pod_infeasible_resizes_total counter
				kubelet_pod_infeasible_resizes_total{container_resources="false",pod_resources="true",reason_detail="swap_limitation"} 1
			`,
		},
		{
			name:         "LimitedSwap pod-level memory request and limit resize keeping req == lim (NoSwap -> NoSwap) is allowed",
			swapBehavior: kubetypes.LimitedSwap,
			origPodResources: &v1.ResourceRequirements{
				Requests: v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem2Gi},
				Limits:   v1.ResourceList{v1.ResourceCPU: cpu1, v1.ResourceMemory: mem2Gi},
			},
			newPodResources: &v1.ResourceRequirements{
				Requests: v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem4Gi},
				Limits:   v1.ResourceList{v1.ResourceCPU: cpu1, v1.ResourceMemory: mem4Gi},
			},
			expectInfeasible: false,
			expectedConditions: []*v1.PodCondition{
				{
					Type:   v1.PodResizeInProgress,
					Status: v1.ConditionTrue,
				},
			},
		},
		{
			name:         "LimitedSwap pod-level CPU-only resize is allowed",
			swapBehavior: kubetypes.LimitedSwap,
			newPodResources: &v1.ResourceRequirements{
				Requests: v1.ResourceList{v1.ResourceCPU: cpu1, v1.ResourceMemory: mem1Gi},
				Limits:   v1.ResourceList{v1.ResourceCPU: cpu1, v1.ResourceMemory: mem4Gi},
			},
			expectInfeasible: false,
			expectedConditions: []*v1.PodCondition{
				{
					Type:   v1.PodResizeInProgress,
					Status: v1.ConditionTrue,
				},
			},
		},
		{
			name:         "NoSwap pod-level memory request resize is allowed",
			swapBehavior: kubetypes.NoSwap,
			newPodResources: &v1.ResourceRequirements{
				Requests: v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem2Gi},
				Limits:   v1.ResourceList{v1.ResourceCPU: cpu1, v1.ResourceMemory: mem4Gi},
			},
			expectInfeasible: false,
			expectedConditions: []*v1.PodCondition{
				{
					Type:   v1.PodResizeInProgress,
					Status: v1.ConditionTrue,
				},
			},
		},
		{
			name:             "LimitedSwap container-only pod resizing container memory request with RestartContainer is allowed",
			swapBehavior:     kubetypes.LimitedSwap,
			origPodResources: nil,
			newPodResources:  nil,
			origCtrResources: &v1.ResourceRequirements{
				Requests: v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem1Gi},
				Limits:   v1.ResourceList{v1.ResourceCPU: cpu1, v1.ResourceMemory: mem4Gi},
			},
			newCtrResources: &v1.ResourceRequirements{
				Requests: v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem2Gi},
				Limits:   v1.ResourceList{v1.ResourceCPU: cpu1, v1.ResourceMemory: mem4Gi},
			},
			expectInfeasible: false,
			expectedConditions: []*v1.PodCondition{
				{
					Type:   v1.PodResizeInProgress,
					Status: v1.ConditionTrue,
				},
			},
		},
		{
			name:              "Pod-level memory request resize reports plr_feature_gate_off when InPlacePodLevelResourcesVerticalScaling is disabled",
			disablePLRScaling: true,
			swapBehavior:      kubetypes.LimitedSwap,
			newPodResources: &v1.ResourceRequirements{
				Requests: v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem2Gi},
				Limits:   v1.ResourceList{v1.ResourceCPU: cpu1, v1.ResourceMemory: mem4Gi},
			},
			expectInfeasible: true,
			expectedConditions: []*v1.PodCondition{
				{
					Type:    v1.PodResizePending,
					Status:  v1.ConditionTrue,
					Reason:  v1.PodReasonInfeasible,
					Message: "InPlacePodLevelResourcesVerticalScaling is disabled",
				},
			},
			expectedMetrics: `
				# HELP kubelet_pod_infeasible_resizes_total [ALPHA] Number of infeasible resizes for pods. Labels 'container_resources' and 'pod_resources' report whether the resize changes container-level and pod-level spec resources, respectively.
				# TYPE kubelet_pod_infeasible_resizes_total counter
				kubelet_pod_infeasible_resizes_total{container_resources="false",pod_resources="true",reason_detail="plr_feature_gate_off"} 1
			`,
		},
		{
			name:             "container-only pod transitioning to pod-level resources with same effective memory request - Infeasible",
			swapBehavior:     kubetypes.LimitedSwap,
			origPodResources: nil,
			origCtrResources: &v1.ResourceRequirements{
				Requests: v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem1Gi},
				Limits:   v1.ResourceList{v1.ResourceCPU: cpu1, v1.ResourceMemory: mem2Gi},
			},
			newPodResources: &v1.ResourceRequirements{
				Requests: v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem1Gi},
				Limits:   v1.ResourceList{v1.ResourceCPU: cpu1, v1.ResourceMemory: mem4Gi},
			},
			expectInfeasible: true,
			expectedConditions: []*v1.PodCondition{
				{
					Type:    v1.PodResizePending,
					Status:  v1.ConditionTrue,
					Reason:  v1.PodReasonInfeasible,
					Message: "In-place resize of containers with swap is not supported.",
				},
			},
			expectedMetrics: `
				# HELP kubelet_pod_infeasible_resizes_total [ALPHA] Number of infeasible resizes for pods. Labels 'container_resources' and 'pod_resources' report whether the resize changes container-level and pod-level spec resources, respectively.
				# TYPE kubelet_pod_infeasible_resizes_total counter
				kubelet_pod_infeasible_resizes_total{container_resources="false",pod_resources="true",reason_detail="swap_limitation"} 1
			`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if tt.disablePLRScaling {
				featuregatetesting.SetFeatureGateEmulationVersionDuringTest(t, utilfeature.DefaultFeatureGate, versionutil.MustParse("1.37"))
				featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodLevelResourcesVerticalScaling, false)
			}
			metrics.PodInfeasibleResizes.Reset()
			originalPod := basePod.DeepCopy()
			if tt.origPodResources != nil || tt.origCtrResources != nil {
				originalPod.Spec.Resources = tt.origPodResources.DeepCopy()
			}
			if tt.origCtrResources != nil {
				originalPod.Spec.Containers[0].Resources = *tt.origCtrResources.DeepCopy()
			}
			ctrName := swapContainerName
			if tt.swapBehavior == kubetypes.NoSwap {
				ctrName = noSwapContainerName
			}
			originalPod.Spec.Containers[0].Name = ctrName
			originalPod.Status.ContainerStatuses[0].Name = ctrName

			newPod := originalPod.DeepCopy()
			newPod.Spec.Resources = tt.newPodResources.DeepCopy()
			if tt.newCtrResources != nil {
				newPod.Spec.Containers[0].Resources = *tt.newCtrResources.DeepCopy()
			}

			podStatus := &kubecontainer.PodStatus{
				ID:                originalPod.UID,
				Name:              originalPod.Name,
				Namespace:         originalPod.Namespace,
				ContainerStatuses: make([]*kubecontainer.Status, 1),
			}
			setContainerStatus(podStatus, &originalPod.Spec.Containers[0], 0)

			runtime := &containertest.FakeRuntime{
				SwapBehavior: map[string]kubetypes.SwapBehavior{
					noSwapContainerName: kubetypes.NoSwap,
					swapContainerName:   kubetypes.LimitedSwap,
				},
				PodStatus: *podStatus,
			}
			allocationManager := makeAllocationManager(t, runtime, []*v1.Pod{originalPod}, nil)
			require.NoError(t, allocationManager.SetAllocatedPod(logger, originalPod))
			t.Cleanup(func() { allocationManager.RemovePod(logger, originalPod.UID) })

			allocationManager.(*manager).podProvider.(*fakePodProvider).getPodByUID = func(uid types.UID) (*v1.Pod, bool) {
				return newPod, true
			}
			allocationManager.PushPendingAllocation(logger, originalPod.UID)
			allocationManager.RetryPendingAllocations(tCtx, TriggerReasonPodUpdated)

			require.Equal(t, tt.expectInfeasible, allocationManager.(*manager).statusManager.IsPodResizeInfeasible(newPod.UID))
			verifyResizeConditions(t, tt.expectedConditions, allocationManager.(*manager).statusManager.GetPodResizeConditions(newPod.UID))
			if tt.expectedMetrics != "" {
				assert.NoError(t, testutil.GatherAndCompare(
					legacyregistry.DefaultGatherer, strings.NewReader(tt.expectedMetrics), "kubelet_pod_infeasible_resizes_total",
				))
			}
		})
	}
}

func TestRetryPendingResizesMultipleConditions(t *testing.T) {
	if goruntime.GOOS == "windows" {
		t.Skip("InPlacePodVerticalScaling is not currently supported for Windows")
	}
	logger, tCtx := ktesting.NewTestContext(t)

	cpu500m := resource.MustParse("500m")
	cpu1000m := resource.MustParse("1")
	cpu5000m := resource.MustParse("5000m")
	mem500M := resource.MustParse("500Mi")
	mem1000M := resource.MustParse("1Gi")
	mem4500M := resource.MustParse("4500Mi")

	testPod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			UID:        "1111",
			Name:       "pod",
			Namespace:  "ns",
			Generation: 1,
		},
		Spec: v1.PodSpec{
			Containers: []v1.Container{
				{
					Name:  "c1",
					Image: "i1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem500M},
					},
				},
			},
		},
		Status: v1.PodStatus{
			Phase: v1.PodRunning,
			ContainerStatuses: []v1.ContainerStatus{
				{
					Name:               "c1",
					AllocatedResources: v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem500M},
					Resources:          &v1.ResourceRequirements{},
				},
			},
		},
	}

	podStatus := &kubecontainer.PodStatus{
		ID:        testPod.UID,
		Name:      testPod.Name,
		Namespace: testPod.Namespace,
	}

	podStatus.ContainerStatuses = make([]*kubecontainer.Status, len(testPod.Spec.Containers)+len(testPod.Spec.InitContainers))
	for i, c := range testPod.Spec.InitContainers {
		setContainerStatus(podStatus, &c, i)
	}
	for i, c := range testPod.Spec.Containers {
		setContainerStatus(podStatus, &c, i+len(testPod.Spec.InitContainers))
	}

	allocationManager := makeAllocationManager(t, &containertest.FakeRuntime{PodStatus: *podStatus}, []*v1.Pod{testPod}, nil)
	require.NoError(t, allocationManager.SetAllocatedPod(logger, testPod))
	allocationManager.(*manager).podProvider.(*fakePodProvider).getPodByUID = func(uid types.UID) (*v1.Pod, bool) {
		return testPod, true
	}

	testCases := []struct {
		name               string
		cpu                resource.Quantity
		mem                resource.Quantity
		generation         int64
		expectedConditions []*v1.PodCondition
		expectedEvent      string
	}{
		{
			name:       "allocated != actuated, pod resize should be in progress",
			cpu:        cpu1000m,
			mem:        mem1000M,
			generation: 1,
			expectedConditions: []*v1.PodCondition{{
				Type:               v1.PodResizeInProgress,
				Status:             "True",
				ObservedGeneration: 1,
			}},
			expectedEvent: `Normal ResizeStarted Pod resize started: {"containers":[{"name":"c1","resources":{"requests":{"cpu":"1","memory":"1Gi"}}}],"generation":1}`,
		},
		{
			name:       "desired != allocated != actuated, both conditions should be present in the pod status",
			cpu:        cpu5000m,
			mem:        mem4500M,
			generation: 2,
			expectedConditions: []*v1.PodCondition{
				{
					Type:               v1.PodResizePending,
					Status:             "True",
					Reason:             v1.PodReasonDeferred,
					Message:            "Node didn't have enough resource: cpu, requested: 5000, used: 0, capacity: 4000",
					ObservedGeneration: 2,
				},
				{
					Type:               v1.PodResizeInProgress,
					Status:             "True",
					ObservedGeneration: 1,
				},
			},
			expectedEvent: `Warning ResizeDeferred Pod resize OutOfcpu: {"containers":[{"name":"c1","resources":{"requests":{"cpu":"5","memory":"4500Mi"}}}],"generation":2,"error":"Node didn't have enough resource: cpu, requested: 5000, used: 0, capacity: 4000"}`,
		},
		{
			name:       "same as previous case to ensure no new event is generated",
			cpu:        cpu5000m,
			mem:        mem4500M,
			generation: 2,
			expectedConditions: []*v1.PodCondition{
				{
					Type:               v1.PodResizePending,
					Status:             "True",
					Reason:             v1.PodReasonDeferred,
					Message:            "Node didn't have enough resource: cpu, requested: 5000, used: 0, capacity: 4000",
					ObservedGeneration: 2,
				},
				{
					Type:               v1.PodResizeInProgress,
					Status:             "True",
					ObservedGeneration: 1,
				},
			},
		},
		{
			name:       "revert back to the original resize request",
			cpu:        cpu1000m,
			mem:        mem1000M,
			generation: 3,
			expectedConditions: []*v1.PodCondition{{
				Type:               v1.PodResizeInProgress,
				Status:             "True",
				ObservedGeneration: 1,
			}},
		},

		{
			name:       "no changes except generation",
			cpu:        cpu1000m,
			mem:        mem1000M,
			generation: 4,
			expectedConditions: []*v1.PodCondition{{
				Type:               v1.PodResizeInProgress,
				Status:             "True",
				ObservedGeneration: 1,
			}},
		},
		{
			name:       "allocate a new resize",
			cpu:        cpu500m,
			mem:        mem500M,
			generation: 5,
			expectedConditions: []*v1.PodCondition{{
				Type:               v1.PodResizeInProgress,
				Status:             "True",
				ObservedGeneration: 5,
			}},
			expectedEvent: `Normal ResizeStarted Pod resize started: {"containers":[{"name":"c1","resources":{"requests":{"cpu":"500m","memory":"500Mi"}}}],"generation":5}`,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			testPod.Generation = tc.generation
			testPod.Spec = v1.PodSpec{
				Containers: []v1.Container{{
					Name:  "c1",
					Image: "i1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: tc.cpu, v1.ResourceMemory: tc.mem},
					}},
				},
			}

			allocationManager.PushPendingAllocation(logger, testPod.UID)
			allocationManager.RetryPendingAllocations(tCtx, TriggerReasonPodUpdated)

			conditions := allocationManager.(*manager).statusManager.GetPodResizeConditions(testPod.UID)
			verifyResizeConditions(t, tc.expectedConditions, conditions)

			fakeRecorder := allocationManager.(*manager).recorder.(*record.FakeRecorder)
			if tc.expectedEvent != "" {
				require.Len(t, fakeRecorder.Events, 1)
				event := <-fakeRecorder.Events
				require.Equal(t, tc.expectedEvent, event)
			} else {
				require.Empty(t, fakeRecorder.Events)
			}
		})
	}
}

// TestRetryPendingResizesNonResourceChange checks that a pending change that is not a resize goes
// through the admit handlers like any other, but that the resize events and conditions are only
// emitted for a change to resources.
func TestRetryPendingResizesNonResourceChange(t *testing.T) {
	if goruntime.GOOS == "windows" {
		t.Skip("InPlacePodVerticalScaling is not currently supported for Windows")
	}

	cpu := func(quantity string) v1.ResourceRequirements {
		return v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse(quantity)}}
	}
	// A field that is gated on allocation and is not a resource, like one that the pod has but that an
	// older version did not checkpoint.
	changeOtherField := func(pod *v1.Pod) { pod.Spec.HostUsers = new(false) }

	tests := []struct {
		name string
		// deferred is whether the pod has a deferred resize before the retry.
		deferred bool
		// change makes the pod differ from its allocated pod.
		change func(pod *v1.Pod)
		// reject makes an admit handler reject the pod.
		reject bool
		// rejectType is the type of the admit handler rejection.
		rejectType         lifecycle.RejectionType
		expectedConditions []*v1.PodCondition
		expectedEvent      string
		// expectAllocated is whether the change is allocated after the retry.
		expectAllocated bool
		// expectQueued is whether the change is still queued for retry.
		expectQueued bool
	}{
		{
			name:            "other field",
			change:          changeOtherField,
			expectAllocated: true,
		},
		{
			name:            "other field, while a deferred resize is reverted",
			deferred:        true,
			change:          changeOtherField,
			expectAllocated: true,
		},
		{
			name:         "other field, rejected by an admit handler",
			change:       changeOtherField,
			reject:       true,
			expectQueued: true,
		},
		{
			name:         "other field, rejected by an admit handler, while a deferred resize is reverted",
			deferred:     true,
			change:       changeOtherField,
			reject:       true,
			expectQueued: true,
		},
		{
			name:       "other field, rejected as infeasible by an admit handler",
			change:     changeOtherField,
			reject:     true,
			rejectType: lifecycle.RejectionInfeasible,
		},
		{
			name: "other field and resources",
			change: func(pod *v1.Pod) {
				changeOtherField(pod)
				pod.Spec.Containers[0].Resources = cpu("1")
			},
			expectedConditions: []*v1.PodCondition{{
				Type:               v1.PodResizeInProgress,
				Status:             "True",
				ObservedGeneration: 1,
			}},
			expectedEvent:   `Normal ResizeStarted Pod resize started: {"containers":[{"name":"c1","resources":{"requests":{"cpu":"1"}}}],"generation":1}`,
			expectAllocated: true,
		},
		{
			name: "other field and resources, rejected by an admit handler",
			change: func(pod *v1.Pod) {
				changeOtherField(pod)
				pod.Spec.Containers[0].Resources = cpu("1")
			},
			reject: true,
			expectedConditions: []*v1.PodCondition{{
				Type:               v1.PodResizePending,
				Status:             "True",
				Reason:             v1.PodReasonDeferred,
				Message:            "rejected by the test",
				ObservedGeneration: 1,
			}},
			expectedEvent: `Warning ResizeDeferred Pod resize Rejected: {"containers":[{"name":"c1","resources":{"requests":{"cpu":"1"}}}],"generation":1,"error":"rejected by the test"}`,
			expectQueued:  true,
		},
		{
			name: "other field and resources, rejected as infeasible by an admit handler",
			change: func(pod *v1.Pod) {
				changeOtherField(pod)
				pod.Spec.Containers[0].Resources = cpu("1")
			},
			reject:     true,
			rejectType: lifecycle.RejectionInfeasible,
			expectedConditions: []*v1.PodCondition{{
				Type:               v1.PodResizePending,
				Status:             "True",
				Reason:             v1.PodReasonInfeasible,
				Message:            "rejected by the test",
				ObservedGeneration: 1,
			}},
			expectedEvent: `Warning ResizeInfeasible Pod resize Rejected: {"containers":[{"name":"c1","resources":{"requests":{"cpu":"1"}}}],"generation":1,"error":"rejected by the test"}`,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			logger, tCtx := ktesting.NewTestContext(t)
			pod := &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{UID: "1111", Name: "pod", Namespace: "ns", Generation: 1},
				Spec: v1.PodSpec{
					Containers: []v1.Container{{Name: "c1", Image: "i1", Resources: cpu("500m")}},
				},
			}
			allocatedPod := pod.DeepCopy()
			tc.change(pod)

			allocationManager := makeAllocationManager(t, &containertest.FakeRuntime{}, []*v1.Pod{pod}, nil)
			require.NoError(t, allocationManager.SetAllocatedPod(logger, allocatedPod))
			if tc.reject {
				allocationManager.AddPodAdmitHandlers(lifecycle.PodAdmitHandlers{&testPodAdmitHandler{
					admitFunc: func(*lifecycle.PodAdmitAttributes) lifecycle.PodAdmitResult {
						return lifecycle.PodAdmitResult{Admit: false, Reason: "Rejected", Message: "rejected by the test", RejectionType: tc.rejectType}
					},
				}})
			}
			statusManager := allocationManager.(*manager).statusManager
			if tc.deferred {
				statusManager.SetPodResizePendingCondition(pod.UID, v1.PodReasonDeferred, "deferred by the test", pod.Generation)
			}

			allocationManager.PushPendingAllocation(logger, pod.UID)
			allocationManager.RetryPendingAllocations(tCtx, TriggerReasonPodUpdated)

			verifyResizeConditions(t, tc.expectedConditions, statusManager.GetPodResizeConditions(pod.UID))
			fakeRecorder := allocationManager.(*manager).recorder.(*record.FakeRecorder)
			if tc.expectedEvent != "" {
				require.Len(t, fakeRecorder.Events, 1)
				require.Equal(t, tc.expectedEvent, <-fakeRecorder.Events)
			} else {
				require.Empty(t, fakeRecorder.Events)
			}

			_, pending := allocationManager.UpdatePodFromAllocation(pod)
			assert.Equal(t, !tc.expectAllocated, pending, "pending")
			assert.Equal(t, tc.expectQueued, allocationManager.HasPendingAllocations(), "queued for retry")
		})
	}
}

// TestRetryPendingResizesDynamicContainers checks that added and removed containers and image
// updates are allocated atomically with resizes, through the same admit handlers.
func TestRetryPendingResizesDynamicContainers(t *testing.T) {
	if goruntime.GOOS == "windows" {
		t.Skip("InPlacePodVerticalScaling is not currently supported for Windows")
	}

	cpu := func(quantity string) v1.ResourceRequirements {
		return v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse(quantity)}}
	}
	addContainer := func(resources v1.ResourceRequirements) func(pod *v1.Pod) {
		return func(pod *v1.Pod) {
			pod.Spec.Containers = append(pod.Spec.Containers, v1.Container{Name: "c3", Image: "i3", Resources: resources})
		}
	}
	updateImage := func(pod *v1.Pod) { pod.Spec.Containers[0].Image = "new" }
	rejectAll := func(*lifecycle.PodAdmitAttributes) lifecycle.PodAdmitResult {
		return lifecycle.PodAdmitResult{Admit: false, Reason: "Rejected", Message: "rejected by the test"}
	}

	tests := []struct {
		name     string
		disabled bool
		// change makes the pod differ from its allocated pod.
		change func(pod *v1.Pod)
		reject func(*lifecycle.PodAdmitAttributes) lifecycle.PodAdmitResult
		// expectedCondition is the type and reason of the expected resize condition, if any.
		expectedCondition *v1.PodCondition
		// expectedEvent is the prefix of the expected event, if any.
		expectedEvent   string
		expectAllocated bool
		// expectRetry is whether the pod stays queued for another retry.
		expectRetry bool
	}{{
		name:              "container added",
		change:            addContainer(cpu("1")),
		expectedCondition: &v1.PodCondition{Type: v1.PodResizeInProgress},
		expectedEvent:     "Normal ResizeStarted",
		expectAllocated:   true,
	}, {
		name:              "container added beyond capacity",
		change:            addContainer(cpu("10")),
		expectedCondition: &v1.PodCondition{Type: v1.PodResizePending, Reason: v1.PodReasonDeferred},
		expectedEvent:     "Warning ResizeDeferred",
		expectRetry:       true,
	}, {
		name: "container added beyond capacity with an image update",
		change: func(pod *v1.Pod) {
			addContainer(cpu("10"))(pod)
			updateImage(pod)
		},
		expectedCondition: &v1.PodCondition{Type: v1.PodResizePending, Reason: v1.PodReasonDeferred},
		expectedEvent:     "Warning ResizeDeferred",
		expectRetry:       true,
	}, {
		name: "container added and removed",
		change: func(pod *v1.Pod) {
			pod.Spec.Containers = pod.Spec.Containers[1:]
			addContainer(cpu("2"))(pod)
		},
		expectedCondition: &v1.PodCondition{Type: v1.PodResizeInProgress},
		expectedEvent:     "Normal ResizeStarted",
		expectAllocated:   true,
	}, {
		name:              "container removed",
		change:            func(pod *v1.Pod) { pod.Spec.Containers = pod.Spec.Containers[1:] },
		expectedCondition: &v1.PodCondition{Type: v1.PodResizeInProgress},
		expectedEvent:     "Normal ResizeStarted",
		expectAllocated:   true,
	}, {
		name:            "container added without resources",
		change:          addContainer(v1.ResourceRequirements{}),
		expectAllocated: true,
	}, {
		name:              "container added without resources, rejected by an admit handler",
		change:            addContainer(v1.ResourceRequirements{}),
		reject:            rejectAll,
		expectedCondition: &v1.PodCondition{Type: v1.PodResizePending, Reason: v1.PodReasonDeferred},
		expectedEvent:     "Warning ResizeDeferred",
		expectRetry:       true,
	}, {
		name:            "image update",
		change:          updateImage,
		expectAllocated: true,
	}, {
		name:              "image update, rejected by an admit handler",
		change:            updateImage,
		reject:            rejectAll,
		expectedCondition: &v1.PodCondition{Type: v1.PodResizePending, Reason: v1.PodReasonDeferred},
		expectedEvent:     "Warning ResizeDeferred",
		expectRetry:       true,
	}, {
		name:            "image update with the gate disabled",
		disabled:        true,
		change:          updateImage,
		reject:          rejectAll,
		expectAllocated: true,
	}}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			setDynamicContainersGate(t, !tc.disabled)
			logger, tCtx := ktesting.NewTestContext(t)
			pod := &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{UID: "1111", Name: "pod", Namespace: "ns", Generation: 1},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{Name: "c1", Image: "i1", Resources: cpu("1")},
						{Name: "c2", Image: "i2", Resources: cpu("1")},
					},
				},
			}
			allocatedPod := pod.DeepCopy()
			tc.change(pod)

			allocationManager := makeAllocationManager(t, &containertest.FakeRuntime{}, []*v1.Pod{pod}, nil)
			require.NoError(t, allocationManager.SetAllocatedPod(logger, allocatedPod))
			if tc.reject != nil {
				allocationManager.AddPodAdmitHandlers(lifecycle.PodAdmitHandlers{&testPodAdmitHandler{admitFunc: tc.reject}})
			}

			allocationManager.PushPendingAllocation(logger, pod.UID)
			allocationManager.RetryPendingAllocations(tCtx, TriggerReasonPodUpdated)

			conditions := allocationManager.(*manager).statusManager.GetPodResizeConditions(pod.UID)
			if tc.expectedCondition == nil {
				assert.Empty(t, conditions, "conditions")
			} else if assert.Len(t, conditions, 1, "conditions") {
				assert.Equal(t, tc.expectedCondition.Type, conditions[0].Type)
				assert.Equal(t, tc.expectedCondition.Reason, conditions[0].Reason)
			}
			fakeRecorder := allocationManager.(*manager).recorder.(*record.FakeRecorder)
			if tc.expectedEvent != "" {
				require.Len(t, fakeRecorder.Events, 1)
				assert.True(t, strings.HasPrefix(<-fakeRecorder.Events, tc.expectedEvent), "event")
			} else {
				require.Empty(t, fakeRecorder.Events)
			}

			// The change is allocated as a whole or not at all.
			allocated, pending := allocationManager.UpdatePodFromAllocation(pod)
			assert.Equal(t, !tc.expectAllocated, pending, "pending")
			if tc.expectAllocated {
				assert.Equal(t, pod.Spec, allocated.Spec, "allocated spec")
			} else {
				assert.Equal(t, allocatedPod.Spec, allocated.Spec, "allocated spec")
			}
			assert.Equal(t, tc.expectRetry, allocationManager.HasPendingAllocations(), "queued for retry")
		})
	}
}

// TestRetryPendingResizesDynamicContainersExclusiveResources checks that adding or removing a
// container of a Guaranteed pod is subject to the same exclusive CPU and memory limitations as a
// resize.
func TestRetryPendingResizesDynamicContainersExclusiveResources(t *testing.T) {
	if goruntime.GOOS == "windows" {
		t.Skip("InPlacePodVerticalScaling is not currently supported for Windows")
	}
	guaranteed := func(cpu, memory string) v1.ResourceRequirements {
		resources := v1.ResourceList{v1.ResourceCPU: resource.MustParse(cpu), v1.ResourceMemory: resource.MustParse(memory)}
		return v1.ResourceRequirements{Requests: resources, Limits: resources}
	}
	removeC2 := func(pod *v1.Pod) { pod.Spec.Containers = pod.Spec.Containers[:1] }
	addC3 := func(pod *v1.Pod) {
		pod.Spec.Containers = append(pod.Spec.Containers, v1.Container{Name: "c3", Image: "i3", Resources: guaranteed("1", "1Gi")})
	}
	addC3WithoutExclusiveCPUs := func(pod *v1.Pod) {
		pod.Spec.Containers = append(pod.Spec.Containers, v1.Container{Name: "c3", Image: "i3", Resources: guaranteed("500m", "1Gi")})
	}
	cpuInfeasible := "Resize is infeasible for Guaranteed Pods when CPU allocation mode is exclusive"
	memoryInfeasible := "Resize is infeasible for Guaranteed Pods when memory allocation mode is exclusive"
	exclusiveCPUsInfeasible := "Adding or removing containers with exclusive CPUs is infeasible for Guaranteed Pods when CPU allocation mode is exclusive"

	tests := []struct {
		name            string
		change          func(pod *v1.Pod)
		exclusiveCPUs   bool
		exclusiveMemory bool
		// expectedInfeasible is the message of the expected Infeasible condition, if any.
		expectedInfeasible string
	}{{
		name:               "container removed",
		change:             removeC2,
		expectedInfeasible: cpuInfeasible,
	}, {
		name:               "container removed with InPlacePodVerticalScalingExclusiveCPUs",
		change:             removeC2,
		exclusiveCPUs:      true,
		expectedInfeasible: exclusiveCPUsInfeasible,
	}, {
		name:               "container removed with both exclusive resize gates",
		change:             removeC2,
		exclusiveCPUs:      true,
		exclusiveMemory:    true,
		expectedInfeasible: exclusiveCPUsInfeasible,
	}, {
		name:               "container added",
		change:             addC3,
		expectedInfeasible: cpuInfeasible,
	}, {
		name:               "container added with InPlacePodVerticalScalingExclusiveCPUs",
		change:             addC3,
		exclusiveCPUs:      true,
		expectedInfeasible: exclusiveCPUsInfeasible,
	}, {
		name:               "container added with both exclusive resize gates",
		change:             addC3,
		exclusiveCPUs:      true,
		exclusiveMemory:    true,
		expectedInfeasible: exclusiveCPUsInfeasible,
	}, {
		name:               "container without exclusive CPUs added",
		change:             addC3WithoutExclusiveCPUs,
		expectedInfeasible: cpuInfeasible,
	}, {
		name:               "container without exclusive CPUs added with InPlacePodVerticalScalingExclusiveCPUs",
		change:             addC3WithoutExclusiveCPUs,
		exclusiveCPUs:      true,
		expectedInfeasible: memoryInfeasible,
	}, {
		name:            "container without exclusive CPUs added with both exclusive resize gates",
		change:          addC3WithoutExclusiveCPUs,
		exclusiveCPUs:   true,
		exclusiveMemory: true,
	}}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			setDynamicContainersGate(t, true)
			featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
				features.InPlacePodVerticalScalingExclusiveCPUs:   tc.exclusiveCPUs,
				features.InPlacePodVerticalScalingExclusiveMemory: tc.exclusiveMemory,
			})
			logger, tCtx := ktesting.NewTestContext(t)
			nodeConfig := cm.NodeConfig{}
			nodeConfig.CPUManagerPolicy = string(cpumanager.PolicyStatic)
			nodeConfig.MemoryManagerPolicy = string(memorymanager.PolicyTypeStatic)

			pod := &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{UID: "1111", Name: "pod", Namespace: "ns", Generation: 1},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{Name: "c1", Image: "i1", Resources: guaranteed("1", "1Gi")},
						{Name: "c2", Image: "i2", Resources: guaranteed("1", "1Gi")},
					},
				},
				Status: v1.PodStatus{Phase: v1.PodRunning},
			}
			allocatedPod := pod.DeepCopy()
			tc.change(pod)

			allocationManager := makeAllocationManager(t, &containertest.FakeRuntime{}, []*v1.Pod{pod}, &nodeConfig)
			require.NoError(t, allocationManager.SetAllocatedPod(logger, allocatedPod))
			allocationManager.PushPendingAllocation(logger, pod.UID)
			allocationManager.RetryPendingAllocations(tCtx, TriggerReasonPodUpdated)

			conditions := allocationManager.(*manager).statusManager.GetPodResizeConditions(pod.UID)
			_, pending := allocationManager.UpdatePodFromAllocation(pod)
			if tc.expectedInfeasible == "" {
				assert.False(t, pending, "pending")
				return
			}
			assert.True(t, pending, "pending")
			if assert.Len(t, conditions, 1, "conditions") {
				assert.Equal(t, v1.PodResizePending, conditions[0].Type)
				assert.Equal(t, v1.PodReasonInfeasible, conditions[0].Reason)
				assert.Equal(t, tc.expectedInfeasible, conditions[0].Message)
			}
		})
	}
}

// TestRetryPendingResizesDynamicContainersPodLevelExclusiveResources checks that containers can't
// be added to or removed from a Guaranteed pod whose pod-level resources are allocated exclusively.
func TestRetryPendingResizesDynamicContainersPodLevelExclusiveResources(t *testing.T) {
	if goruntime.GOOS == "windows" {
		t.Skip("InPlacePodVerticalScaling is not currently supported for Windows")
	}
	guaranteed := v1.ResourceList{v1.ResourceCPU: resource.MustParse("2"), v1.ResourceMemory: resource.MustParse("2Gi")}
	tests := []struct {
		name                     string
		change                   func(pod *v1.Pod)
		podLevelResourceManagers bool
		expectInfeasible         bool
		// expectMetric is whether the rejection is counted as an infeasible resize, which it is only
		// if the change is a resize.
		expectMetric bool
	}{{
		name: "container added",
		change: func(pod *v1.Pod) {
			pod.Spec.Containers = append(pod.Spec.Containers, v1.Container{Name: "c3", Image: "i3"})
		},
		podLevelResourceManagers: true,
		expectInfeasible:         true,
	}, {
		name: "container with resources added",
		change: func(pod *v1.Pod) {
			pod.Spec.Containers = append(pod.Spec.Containers, v1.Container{Name: "c3", Image: "i3", Resources: v1.ResourceRequirements{
				Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
			}})
		},
		podLevelResourceManagers: true,
		expectInfeasible:         true,
		expectMetric:             true,
	}, {
		name:                     "container removed",
		change:                   func(pod *v1.Pod) { pod.Spec.Containers = pod.Spec.Containers[:1] },
		podLevelResourceManagers: true,
		expectInfeasible:         true,
	}, {
		name:                     "image update",
		change:                   func(pod *v1.Pod) { pod.Spec.Containers[0].Image = "new" },
		podLevelResourceManagers: true,
	}, {
		name:                     "containers reordered",
		change:                   func(pod *v1.Pod) { slices.Reverse(pod.Spec.Containers) },
		podLevelResourceManagers: true,
	}, {
		name: "container added without PodLevelResourceManagers",
		change: func(pod *v1.Pod) {
			pod.Spec.Containers = append(pod.Spec.Containers, v1.Container{Name: "c3", Image: "i3"})
		},
	}}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			setDynamicContainersGate(t, true)
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.PodLevelResourceManagers, tc.podLevelResourceManagers)
			logger, tCtx := ktesting.NewTestContext(t)
			metrics.Register()
			metrics.PodInfeasibleResizes.Reset()
			nodeConfig := cm.NodeConfig{}
			nodeConfig.CPUManagerPolicy = string(cpumanager.PolicyStatic)
			nodeConfig.MemoryManagerPolicy = string(memorymanager.PolicyTypeStatic)

			pod := &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{UID: "1111", Name: "pod", Namespace: "ns", Generation: 1},
				Spec: v1.PodSpec{
					Resources:  &v1.ResourceRequirements{Requests: guaranteed, Limits: guaranteed},
					Containers: []v1.Container{{Name: "c1", Image: "i1"}, {Name: "c2", Image: "i2"}},
				},
				Status: v1.PodStatus{Phase: v1.PodRunning},
			}
			allocatedPod := pod.DeepCopy()
			tc.change(pod)

			allocationManager := makeAllocationManager(t, &containertest.FakeRuntime{}, []*v1.Pod{pod}, &nodeConfig)
			require.NoError(t, allocationManager.SetAllocatedPod(logger, allocatedPod))
			allocationManager.PushPendingAllocation(logger, pod.UID)
			allocationManager.RetryPendingAllocations(tCtx, TriggerReasonPodUpdated)

			_, pending := allocationManager.UpdatePodFromAllocation(pod)
			assert.Equal(t, tc.expectInfeasible, pending, "pending")
			assert.Equal(t, tc.expectInfeasible, allocationManager.(*manager).statusManager.IsPodResizeInfeasible(pod.UID), "infeasible")
			expectedMetrics := ""
			if tc.expectMetric {
				expectedMetrics = `
				# HELP kubelet_pod_infeasible_resizes_total [ALPHA] Number of infeasible resizes for pods. Labels 'container_resources' and 'pod_resources' report whether the resize changes container-level and pod-level spec resources, respectively.
				# TYPE kubelet_pod_infeasible_resizes_total counter
				kubelet_pod_infeasible_resizes_total{container_resources="true",pod_resources="false",reason_detail="guaranteed_pod_level_resources_exclusive_allocation"} 1
				`
			}
			assert.NoError(t, testutil.GatherAndCompare(
				legacyregistry.DefaultGatherer, strings.NewReader(expectedMetrics), "kubelet_pod_infeasible_resizes_total",
			))
		})
	}
}

// TestRetryPendingResizesPodLevelResourcesExclusiveCPUs checks that a resize of a Guaranteed pod
// with pod-level resources is infeasible if it changes the number of exclusive CPUs of the pod or
// of any of its containers, since the static CPU manager policy skips the resizes of such pods.
func TestRetryPendingResizesPodLevelResourcesExclusiveCPUs(t *testing.T) {
	if goruntime.GOOS == "windows" {
		t.Skip("InPlacePodVerticalScaling is not currently supported for Windows")
	}
	resources := func(cpuRequest, cpuLimit, memoryRequest, memoryLimit string) v1.ResourceRequirements {
		return v1.ResourceRequirements{
			Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse(cpuRequest), v1.ResourceMemory: resource.MustParse(memoryRequest)},
			Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse(cpuLimit), v1.ResourceMemory: resource.MustParse(memoryLimit)},
		}
	}
	setCPU := func(resources *v1.ResourceRequirements, request, limit string) {
		resources.Requests[v1.ResourceCPU] = resource.MustParse(request)
		resources.Limits[v1.ResourceCPU] = resource.MustParse(limit)
	}
	setMemory := func(resources *v1.ResourceRequirements, request, limit string) {
		resources.Requests[v1.ResourceMemory] = resource.MustParse(request)
		resources.Limits[v1.ResourceMemory] = resource.MustParse(limit)
	}
	// Indexes of the containers of the pod.
	const (
		// exclusive has exclusive CPUs: its CPU request is integral and its CPU and memory requests
		// are equal to the limits.
		exclusive = iota
		// shared uses the shared pool, since its CPU request is not integral.
		shared
		// ineligible uses the shared pool despite its integral CPU request, since its CPU request
		// is not equal to the limit.
		ineligible
	)

	tests := []struct {
		name string
		// prepare changes the pod before it is allocated.
		prepare func(pod *v1.Pod)
		// change is the resize of the allocated pod.
		change                           func(pod *v1.Pod)
		podLevelResourceManagersDisabled bool
		cpuManagerPolicyNone             bool
		expectInfeasible                 bool
		expectContainerResources         bool
		expectPodResources               bool
	}{{
		name:                     "container with exclusive CPUs scaled up",
		change:                   func(pod *v1.Pod) { setCPU(&pod.Spec.Containers[exclusive].Resources, "2", "2") },
		expectInfeasible:         true,
		expectContainerResources: true,
	}, {
		name:                     "container with exclusive CPUs resized to a non-integral CPU request",
		change:                   func(pod *v1.Pod) { setCPU(&pod.Spec.Containers[exclusive].Resources, "1500m", "1500m") },
		expectInfeasible:         true,
		expectContainerResources: true,
	}, {
		name:                     "CPU limit of a container with exclusive CPUs raised above its request",
		change:                   func(pod *v1.Pod) { setCPU(&pod.Spec.Containers[exclusive].Resources, "1", "2") },
		expectInfeasible:         true,
		expectContainerResources: true,
	}, {
		name:                     "memory limit of a container with exclusive CPUs raised above its request",
		change:                   func(pod *v1.Pod) { setMemory(&pod.Spec.Containers[exclusive].Resources, "1Gi", "2Gi") },
		expectInfeasible:         true,
		expectContainerResources: true,
	}, {
		name:   "memory request and limit of a container with exclusive CPUs resized",
		change: func(pod *v1.Pod) { setMemory(&pod.Spec.Containers[exclusive].Resources, "2Gi", "2Gi") },
	}, {
		name:                     "container with shared CPUs resized to an integral CPU request",
		change:                   func(pod *v1.Pod) { setCPU(&pod.Spec.Containers[shared].Resources, "1", "1") },
		expectInfeasible:         true,
		expectContainerResources: true,
	}, {
		name:   "container with shared CPUs resized to a non-integral CPU request",
		change: func(pod *v1.Pod) { setCPU(&pod.Spec.Containers[shared].Resources, "700m", "700m") },
	}, {
		name:    "CPU request added to a container without it",
		prepare: func(pod *v1.Pod) { delete(pod.Spec.Containers[shared].Resources.Requests, v1.ResourceCPU) },
		change: func(pod *v1.Pod) {
			pod.Spec.Containers[shared].Resources.Requests[v1.ResourceCPU] = resource.MustParse("500m")
		},
	}, {
		name:   "container with different CPU request and limit resized to another integral CPU request",
		change: func(pod *v1.Pod) { setCPU(&pod.Spec.Containers[ineligible].Resources, "2", "3") },
	}, {
		name:                     "CPU limit of a container lowered to its integral request",
		change:                   func(pod *v1.Pod) { setCPU(&pod.Spec.Containers[ineligible].Resources, "1", "1") },
		expectInfeasible:         true,
		expectContainerResources: true,
	}, {
		name:                     "memory limit of a container with an integral CPU request lowered to its request",
		prepare:                  func(pod *v1.Pod) { setMemory(&pod.Spec.Containers[exclusive].Resources, "1Gi", "2Gi") },
		change:                   func(pod *v1.Pod) { setMemory(&pod.Spec.Containers[exclusive].Resources, "1Gi", "1Gi") },
		expectInfeasible:         true,
		expectContainerResources: true,
	}, {
		name: "restartable init container with exclusive CPUs scaled up",
		prepare: func(pod *v1.Pod) {
			pod.Spec.InitContainers = []v1.Container{{
				Name: "sidecar", Image: "sidecar", RestartPolicy: ptr.To(v1.ContainerRestartPolicyAlways),
				Resources: resources("1", "1", "500Mi", "500Mi"),
			}}
			pod.Spec.Containers = pod.Spec.Containers[:ineligible]
		},
		change:                   func(pod *v1.Pod) { setCPU(&pod.Spec.InitContainers[0].Resources, "2", "2") },
		expectInfeasible:         true,
		expectContainerResources: true,
	}, {
		name:               "integral pod-level CPU request scaled down",
		change:             func(pod *v1.Pod) { setCPU(pod.Spec.Resources, "3", "3") },
		expectInfeasible:   true,
		expectPodResources: true,
	}, {
		name:               "integral pod-level CPU request resized to a non-integral one",
		change:             func(pod *v1.Pod) { setCPU(pod.Spec.Resources, "3500m", "3500m") },
		expectInfeasible:   true,
		expectPodResources: true,
	}, {
		name:               "non-integral pod-level CPU request resized to an integral one",
		prepare:            func(pod *v1.Pod) { setCPU(pod.Spec.Resources, "3500m", "3500m") },
		change:             func(pod *v1.Pod) { setCPU(pod.Spec.Resources, "4", "4") },
		expectInfeasible:   true,
		expectPodResources: true,
	}, {
		name:    "non-integral pod-level CPU request resized to another non-integral one",
		prepare: func(pod *v1.Pod) { setCPU(pod.Spec.Resources, "3500m", "3500m") },
		change:  func(pod *v1.Pod) { setCPU(pod.Spec.Resources, "3700m", "3700m") },
	}, {
		// The container has exclusive CPUs unless the topology manager uses the pod scope.
		name:                     "container with exclusive CPUs scaled up with a non-integral pod-level CPU request",
		prepare:                  func(pod *v1.Pod) { setCPU(pod.Spec.Resources, "3500m", "3500m") },
		change:                   func(pod *v1.Pod) { setCPU(&pod.Spec.Containers[exclusive].Resources, "2", "2") },
		expectInfeasible:         true,
		expectContainerResources: true,
	}, {
		name:    "container of a Burstable pod resized to an integral CPU request",
		prepare: func(pod *v1.Pod) { setCPU(pod.Spec.Resources, "3", "4") },
		change:  func(pod *v1.Pod) { setCPU(&pod.Spec.Containers[shared].Resources, "1", "1") },
	}, {
		name: "container scaled up in a pod without pod-level resources",
		prepare: func(pod *v1.Pod) {
			pod.Spec.Resources = nil
			pod.Spec.Containers = pod.Spec.Containers[:ineligible]
		},
		change: func(pod *v1.Pod) { setCPU(&pod.Spec.Containers[exclusive].Resources, "2", "2") },
	}, {
		name: "pod-level resources added with exclusive CPUs and without PodLevelResourceManagers",
		prepare: func(pod *v1.Pod) {
			pod.Spec.Resources = nil
			pod.Spec.Containers = pod.Spec.Containers[:ineligible]
		},
		change: func(pod *v1.Pod) {
			podLevelResources := resources("4", "4", "4Gi", "4Gi")
			pod.Spec.Resources = &podLevelResources
		},
		podLevelResourceManagersDisabled: true,
		expectInfeasible:                 true,
		expectPodResources:               true,
	}, {
		name: "pod-level resources with a non-integral CPU request added with exclusive CPUs",
		prepare: func(pod *v1.Pod) {
			pod.Spec.Resources = nil
			pod.Spec.Containers = pod.Spec.Containers[:ineligible]
		},
		change: func(pod *v1.Pod) {
			podLevelResources := resources("3500m", "3500m", "4Gi", "4Gi")
			pod.Spec.Resources = &podLevelResources
		},
		expectInfeasible:   true,
		expectPodResources: true,
	}, {
		name: "pod-level resources added without exclusive CPUs and without PodLevelResourceManagers",
		prepare: func(pod *v1.Pod) {
			pod.Spec.Resources = nil
			pod.Spec.Containers = pod.Spec.Containers[shared:ineligible]
		},
		change: func(pod *v1.Pod) {
			podLevelResources := resources("4", "4", "4Gi", "4Gi")
			pod.Spec.Resources = &podLevelResources
		},
		podLevelResourceManagersDisabled: true,
	}, {
		name:                             "container scaled up without PodLevelResourceManagers",
		change:                           func(pod *v1.Pod) { setCPU(&pod.Spec.Containers[exclusive].Resources, "2", "2") },
		podLevelResourceManagersDisabled: true,
	}, {
		name:                 "container scaled up with the none CPU manager policy",
		change:               func(pod *v1.Pod) { setCPU(&pod.Spec.Containers[exclusive].Resources, "2", "2") },
		cpuManagerPolicyNone: true,
	}}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
				features.PodLevelResourceManagers:               !tc.podLevelResourceManagersDisabled,
				features.InPlacePodVerticalScalingExclusiveCPUs: true,
			})
			logger, tCtx := ktesting.NewTestContext(t)
			metrics.Register()
			metrics.PodInfeasibleResizes.Reset()
			nodeConfig := cm.NodeConfig{}
			if !tc.cpuManagerPolicyNone {
				nodeConfig.CPUManagerPolicy = string(cpumanager.PolicyStatic)
			}

			podLevelResources := resources("4", "4", "4Gi", "4Gi")
			pod := &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{UID: "1111", Name: "pod", Namespace: "ns", Generation: 1},
				Spec: v1.PodSpec{
					Resources: &podLevelResources,
					Containers: []v1.Container{
						exclusive:  {Name: "exclusive", Image: "i1", Resources: resources("1", "1", "1Gi", "1Gi")},
						shared:     {Name: "shared", Image: "i2", Resources: resources("500m", "500m", "500Mi", "500Mi")},
						ineligible: {Name: "ineligible", Image: "i3", Resources: resources("1", "2", "500Mi", "500Mi")},
					},
				},
				Status: v1.PodStatus{Phase: v1.PodRunning},
			}
			if tc.prepare != nil {
				tc.prepare(pod)
			}
			allocatedPod := pod.DeepCopy()
			tc.change(pod)

			allocationManager := makeAllocationManager(t, &containertest.FakeRuntime{}, []*v1.Pod{pod}, &nodeConfig)
			require.NoError(t, allocationManager.SetAllocatedPod(logger, allocatedPod))
			allocationManager.PushPendingAllocation(logger, pod.UID)
			allocationManager.RetryPendingAllocations(tCtx, TriggerReasonPodUpdated)

			conditions := allocationManager.(*manager).statusManager.GetPodResizeConditions(pod.UID)
			_, pending := allocationManager.UpdatePodFromAllocation(pod)
			assert.Equal(t, tc.expectInfeasible, pending, "pending")
			expectedMetrics := ""
			if tc.expectInfeasible {
				if assert.Len(t, conditions, 1, "conditions") {
					assert.Equal(t, v1.PodResizePending, conditions[0].Type)
					assert.Equal(t, v1.PodReasonInfeasible, conditions[0].Reason)
					assert.Equal(t, "Resize of exclusive CPUs is infeasible for Guaranteed Pods with pod-level resources when CPU allocation mode is exclusive", conditions[0].Message)
				}
				expectedMetrics = fmt.Sprintf(`
				# HELP kubelet_pod_infeasible_resizes_total [ALPHA] Number of infeasible resizes for pods. Labels 'container_resources' and 'pod_resources' report whether the resize changes container-level and pod-level spec resources, respectively.
				# TYPE kubelet_pod_infeasible_resizes_total counter
				kubelet_pod_infeasible_resizes_total{container_resources="%t",pod_resources="%t",reason_detail="guaranteed_pod_level_resources_exclusive_cpus"} 1
				`, tc.expectContainerResources, tc.expectPodResources)
			}
			assert.NoError(t, testutil.GatherAndCompare(
				legacyregistry.DefaultGatherer, strings.NewReader(expectedMetrics), "kubelet_pod_infeasible_resizes_total",
			))
		})
	}
}

// TestRetryPendingAllocationsInfeasibleMetric checks that infeasible rejections are counted only
// for resizes and report container_resources and pod_resources across all combinations.
func TestRetryPendingAllocationsInfeasibleMetric(t *testing.T) {
	cpu := func(quantity string) v1.ResourceRequirements {
		return v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse(quantity)}}
	}
	memVolume := func(limit string) v1.Volume {
		size := resource.MustParse(limit)
		return v1.Volume{
			Name: "mem-vol",
			VolumeSource: v1.VolumeSource{
				EmptyDir: &v1.EmptyDirVolumeSource{
					Medium:    v1.StorageMediumMemory,
					SizeLimit: &size,
				},
			},
		}
	}
	tests := []struct {
		name               string
		change             func(pod *v1.Pod)
		disableVolumeGate  bool
		skipCustomRejector bool
		expectedSeries     string
	}{{
		name:   "image update",
		change: func(pod *v1.Pod) { pod.Spec.Containers[0].Image = "new" },
	}, {
		name: "container without resources added",
		change: func(pod *v1.Pod) {
			pod.Spec.Containers = append(pod.Spec.Containers, v1.Container{Name: "c2", Image: "i2"})
		},
	}, {
		name:           "container-only resize",
		change:         func(pod *v1.Pod) { pod.Spec.Containers[0].Resources = cpu("2") },
		expectedSeries: `kubelet_pod_infeasible_resizes_total{container_resources="true",pod_resources="false",reason_detail="TestInfeasible"} 1`,
	}, {
		name:           "init container resize",
		change:         func(pod *v1.Pod) { pod.Spec.InitContainers[0].Resources = cpu("2") },
		expectedSeries: `kubelet_pod_infeasible_resizes_total{container_resources="true",pod_resources="false",reason_detail="TestInfeasible"} 1`,
	}, {
		name: "container with resources added",
		change: func(pod *v1.Pod) {
			pod.Spec.Containers = append(pod.Spec.Containers, v1.Container{Name: "c2", Image: "i2", Resources: cpu("1")})
		},
		expectedSeries: `kubelet_pod_infeasible_resizes_total{container_resources="true",pod_resources="false",reason_detail="TestInfeasible"} 1`,
	}, {
		name:           "pod-only resize",
		change:         func(pod *v1.Pod) { pod.Spec.Resources = new(cpu("4")) },
		expectedSeries: `kubelet_pod_infeasible_resizes_total{container_resources="false",pod_resources="true",reason_detail="TestInfeasible"} 1`,
	}, {
		name: "container and pod resize",
		change: func(pod *v1.Pod) {
			pod.Spec.Containers[0].Resources = cpu("2")
			pod.Spec.Resources = new(cpu("4"))
		},
		expectedSeries: `kubelet_pod_infeasible_resizes_total{container_resources="true",pod_resources="true",reason_detail="TestInfeasible"} 1`,
	}, {
		name:           "volume-only resize rejected by external handler",
		change:         func(pod *v1.Pod) { pod.Spec.Volumes[0] = memVolume("200Mi") },
		expectedSeries: `kubelet_pod_infeasible_resizes_total{container_resources="false",pod_resources="false",reason_detail="TestInfeasible"} 1`,
	}, {
		name:               "volume-only resize rejected when memory volume gate is off",
		change:             func(pod *v1.Pod) { pod.Spec.Volumes[0] = memVolume("200Mi") },
		disableVolumeGate:  true,
		skipCustomRejector: true,
		expectedSeries:     `kubelet_pod_infeasible_resizes_total{container_resources="false",pod_resources="false",reason_detail="memory_volume_resize_gate_off"} 1`,
	}}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if tc.skipCustomRejector && goruntime.GOOS == "windows" {
				t.Skip("InPlacePodVerticalScaling is not currently supported for Windows")
			}
			setDynamicContainersGate(t, true)
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodLevelResourcesVerticalScaling, true)
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodVerticalScalingMemoryBackedVolumes, !tc.disableVolumeGate)
			logger, tCtx := ktesting.NewTestContext(t)
			metrics.Register()
			metrics.PodInfeasibleResizes.Reset()
			pod := &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{UID: "1111", Name: "pod", Namespace: "ns", Generation: 1},
				Spec: v1.PodSpec{
					InitContainers: []v1.Container{{Name: "init1", Image: "i0", Resources: cpu("1")}},
					Containers:     []v1.Container{{Name: "c1", Image: "i1", Resources: cpu("1")}},
					Volumes:        []v1.Volume{memVolume("100Mi")},
				},
			}
			allocatedPod := pod.DeepCopy()
			tc.change(pod)

			allocationManager := makeAllocationManager(t, &containertest.FakeRuntime{}, []*v1.Pod{pod}, nil)
			require.NoError(t, allocationManager.SetAllocatedPod(logger, allocatedPod))
			if !tc.skipCustomRejector {
				allocationManager.AddPodAdmitHandlers(lifecycle.PodAdmitHandlers{&testPodAdmitHandler{
					admitFunc: func(*lifecycle.PodAdmitAttributes) lifecycle.PodAdmitResult {
						return lifecycle.PodAdmitResult{Reason: "TestInfeasible", RejectionType: lifecycle.RejectionInfeasible}
					},
				}})
			}
			allocationManager.PushPendingAllocation(logger, pod.UID)
			allocationManager.RetryPendingAllocations(tCtx, TriggerReasonPodUpdated)

			require.True(t, allocationManager.(*manager).statusManager.IsPodResizeInfeasible(pod.UID), "infeasible")
			expectedMetrics := ""
			if tc.expectedSeries != "" {
				expectedMetrics = fmt.Sprintf(`
				# HELP kubelet_pod_infeasible_resizes_total [ALPHA] Number of infeasible resizes for pods. Labels 'container_resources' and 'pod_resources' report whether the resize changes container-level and pod-level spec resources, respectively.
				# TYPE kubelet_pod_infeasible_resizes_total counter
				%s
				`, tc.expectedSeries)
			}
			assert.NoError(t, testutil.GatherAndCompare(
				legacyregistry.DefaultGatherer, strings.NewReader(expectedMetrics), "kubelet_pod_infeasible_resizes_total",
			))
		})
	}
}

// TestRetryPendingResizesDynamicContainersWithSwap checks that containers with swap can't be added
// or removed, since in-place resize with swap isn't supported.
func TestRetryPendingResizesDynamicContainersWithSwap(t *testing.T) {
	if goruntime.GOOS == "windows" {
		t.Skip("InPlacePodVerticalScaling is not currently supported for Windows")
	}
	memory := v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("100Mi")}}
	newContainer := func(name string) v1.Container { return v1.Container{Name: name, Image: name, Resources: memory} }
	tests := []struct {
		name             string
		allocated        []v1.Container
		desired          []v1.Container
		expectInfeasible bool
	}{{
		name:             "container with swap added",
		allocated:        []v1.Container{newContainer("noswap")},
		desired:          []v1.Container{newContainer("noswap"), newContainer("swap")},
		expectInfeasible: true,
	}, {
		name:             "container with swap removed",
		allocated:        []v1.Container{newContainer("noswap"), newContainer("swap")},
		desired:          []v1.Container{newContainer("noswap")},
		expectInfeasible: true,
	}, {
		name:      "container without swap added",
		allocated: []v1.Container{newContainer("swap")},
		desired:   []v1.Container{newContainer("swap"), newContainer("noswap")},
	}, {
		name:      "container without swap removed",
		allocated: []v1.Container{newContainer("swap"), newContainer("noswap")},
		desired:   []v1.Container{newContainer("swap")},
	}}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			setDynamicContainersGate(t, true)
			logger, tCtx := ktesting.NewTestContext(t)
			allocatedPod := &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{UID: "1111", Name: "pod", Namespace: "ns", Generation: 1},
				Spec:       v1.PodSpec{Containers: tc.allocated},
				Status:     v1.PodStatus{Phase: v1.PodRunning},
			}
			pod := allocatedPod.DeepCopy()
			pod.Spec.Containers = tc.desired

			runtime := &containertest.FakeRuntime{SwapBehavior: map[string]kubetypes.SwapBehavior{
				"noswap": kubetypes.NoSwap,
				"swap":   kubetypes.LimitedSwap,
			}}
			allocationManager := makeAllocationManager(t, runtime, []*v1.Pod{pod}, nil)
			require.NoError(t, allocationManager.SetAllocatedPod(logger, allocatedPod))
			allocationManager.PushPendingAllocation(logger, pod.UID)
			allocationManager.RetryPendingAllocations(tCtx, TriggerReasonPodUpdated)

			_, pending := allocationManager.UpdatePodFromAllocation(pod)
			assert.Equal(t, tc.expectInfeasible, pending, "pending")
			assert.Equal(t, tc.expectInfeasible, allocationManager.(*manager).statusManager.IsPodResizeInfeasible(pod.UID), "infeasible")
		})
	}
}

// testPodAdmitHandler is a lifecycle.PodAdmitHandler for testing.
type testPodAdmitHandler struct {
	// admitFunc contains the custom logic for admitting or rejecting a pod.
	admitFunc func(attrs *lifecycle.PodAdmitAttributes) lifecycle.PodAdmitResult
}

// Admit rejects all pods in the podsToReject list with a matching UID.
func (a *testPodAdmitHandler) Admit(_ context.Context, attrs *lifecycle.PodAdmitAttributes) lifecycle.PodAdmitResult {
	if a.admitFunc == nil {
		return lifecycle.PodAdmitResult{Admit: true}
	}
	return a.admitFunc(attrs)
}

// testPodAdmitTransactionalHandler is a lifecycle.PodAdmitTransactionalHandler that records its CompleteAdmit calls
// together with whether the desired pod resources are persisted as allocated.
type testPodAdmitTransactionalHandler struct {
	testPodAdmitHandler
	allocated func() bool
	calls     []string
}

func (a *testPodAdmitTransactionalHandler) CompleteAdmit(_ context.Context, attrs *lifecycle.PodAdmitAttributes, result lifecycle.AdmitResult) {
	a.calls = append(a.calls, fmt.Sprintf("Complete(%s, %s, allocated=%t)", attrs.Operation, result, a.allocated()))
}

// failingSetPodState fails every attempt to persist a pod allocation.
type failingSetPodState struct {
	state.State
}

func (failingSetPodState) SetPod(klog.Logger, *v1.Pod) error {
	return fmt.Errorf("injected checkpoint failure")
}

func TestRetryPendingResizesAdmitTransaction(t *testing.T) {
	if goruntime.GOOS == "windows" {
		t.Skip("InPlacePodVerticalScaling is not currently supported for Windows")
	}

	cpu := func(quantity string) v1.ResourceRequirements {
		return v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse(quantity)}}
	}

	tests := []struct {
		name string
		// revert keeps the desired pod equal to the allocated pod.
		revert bool
		// rejectBefore makes an admit handler that runs before the transactional one reject the pod.
		rejectBefore bool
		// rejectAfter makes an admit handler that runs after the transactional one reject the pod.
		rejectAfter bool
		// rejectionType is the rejection type of the rejecting handler.
		rejectionType   lifecycle.RejectionType
		failCheckpoint  bool
		expectedCalls   []string
		expectAllocated bool
		expectPending   bool
		// expectInProgress is the reason of the expected PodResizeInProgress condition, if any.
		expectInProgress *string
	}{
		{
			name:             "accepted",
			expectedCalls:    []string{"Admit(update)", "Complete(update, success, allocated=true)"},
			expectAllocated:  true,
			expectInProgress: new(""),
		},
		{
			name:          "rejected by a later handler",
			rejectAfter:   true,
			expectedCalls: []string{"Admit(update)", "Complete(update, failure, allocated=false)"},
			expectPending: true,
		},
		{
			// The remaining handlers are consulted in dry run, and the admission is still completed.
			name:          "rejected by an earlier handler",
			rejectBefore:  true,
			expectedCalls: []string{"Admit(update, dry run)", "Complete(update, failure, allocated=false)"},
			expectPending: true,
		},
		{
			// Admit of the transactional handler is not called, but its admission is still completed.
			name:          "rejected as infeasible by an earlier handler",
			rejectBefore:  true,
			rejectionType: lifecycle.RejectionInfeasible,
			expectedCalls: []string{"Complete(update, failure, allocated=false)"},
		},
		{
			name:           "allocation checkpoint fails",
			failCheckpoint: true,
			expectedCalls:  []string{"Admit(update)", "Complete(update, failure, allocated=false)"},
			expectPending:  true,
		},
		{
			name:            "reverted",
			revert:          true,
			expectAllocated: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			logger, tCtx := ktesting.NewTestContext(t)
			pod := &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{UID: "1111", Name: "pod", Namespace: "ns", Generation: 1},
				Spec: v1.PodSpec{
					Containers: []v1.Container{{Name: "c1", Image: "i1", Resources: cpu("500m")}},
				},
			}
			allocatedPod := pod.DeepCopy()
			if !tc.revert {
				// The resize asks for 1 CPU instead of 500m. In the revert scenario the spec was
				// changed back to the allocated 500m, so there is nothing to admit.
				pod.Spec.Containers[0].Resources = cpu("1")
			}

			allocationManager := makeAllocationManager(t, &containertest.FakeRuntime{}, []*v1.Pod{pod}, nil)
			require.NoError(t, allocationManager.SetAllocatedPod(logger, allocatedPod))
			if tc.failCheckpoint {
				m := allocationManager.(*manager)
				m.allocated = failingSetPodState{m.allocated}
			}

			tx := &testPodAdmitTransactionalHandler{
				allocated: func() bool {
					// UpdatePodFromAllocation reports a pending change while the desired resources are not allocated.
					_, pending := allocationManager.UpdatePodFromAllocation(pod)
					return !pending
				},
			}
			tx.admitFunc = func(attrs *lifecycle.PodAdmitAttributes) lifecycle.PodAdmitResult {
				if attrs.DryRun {
					tx.calls = append(tx.calls, fmt.Sprintf("Admit(%s, dry run)", attrs.Operation))
				} else {
					tx.calls = append(tx.calls, fmt.Sprintf("Admit(%s)", attrs.Operation))
				}
				return lifecycle.PodAdmitResult{Admit: true}
			}
			rejecting := &testPodAdmitHandler{
				admitFunc: func(*lifecycle.PodAdmitAttributes) lifecycle.PodAdmitResult {
					return lifecycle.PodAdmitResult{Admit: false, Reason: "Rejected", Message: "rejected by the test", RejectionType: tc.rejectionType}
				},
			}
			handlers := lifecycle.PodAdmitHandlers{tx}
			if tc.rejectBefore {
				handlers = lifecycle.PodAdmitHandlers{rejecting, tx}
			}
			if tc.rejectAfter {
				handlers = append(handlers, rejecting)
			}
			allocationManager.AddPodAdmitHandlers(handlers)

			allocationManager.PushPendingAllocation(logger, pod.UID)
			allocationManager.RetryPendingAllocations(tCtx, TriggerReasonPodUpdated)

			assert.Equal(t, tc.expectedCalls, tx.calls, "transaction calls")
			assert.Equal(t, tc.expectAllocated, tx.allocated(), "allocated")
			assert.Equal(t, tc.expectPending, allocationManager.HasPendingAllocations(), "pending allocation")

			var inProgress *v1.PodCondition
			for _, condition := range allocationManager.(*manager).statusManager.GetPodResizeConditions(pod.UID) {
				if condition.Type == v1.PodResizeInProgress {
					inProgress = condition
				}
			}
			if tc.expectInProgress == nil {
				assert.Nil(t, inProgress, "PodResizeInProgress condition")
			} else if assert.NotNil(t, inProgress, "PodResizeInProgress condition") {
				assert.Equal(t, *tc.expectInProgress, inProgress.Reason, "PodResizeInProgress reason")
			}
		})
	}
}

// getNUMAAlignedResourcesCounter returns container_aligned_compute_resources_count of the Topology Manager
// scope.
func getNUMAAlignedResourcesCounter(t *testing.T, scope string) float64 {
	t.Helper()
	value, err := testutil.GetCounterMetricValue(metrics.ContainerAlignedComputeResources.WithLabelValues(scope, metrics.AlignedNUMANode))
	require.NoError(t, err)
	return value
}

// getTopologyManagerAdmissionRequestsCounter returns topology_manager_admission_requests_total.
func getTopologyManagerAdmissionRequestsCounter(t *testing.T) float64 {
	t.Helper()
	value, err := testutil.GetCounterMetricValue(metrics.TopologyManagerAdmissionRequestsTotal)
	require.NoError(t, err)
	return value
}

// TestRetryPendingResizesTopologyManagerAlignmentMetric checks that a resize deferred by an admit handler
// that runs after the Topology Manager, as the predicate admit handler does, is not counted in
// container_aligned_compute_resources_count, however many times it is retried, and that it is counted
// once when it is admitted.
func TestRetryPendingResizesTopologyManagerAlignmentMetric(t *testing.T) {
	if goruntime.GOOS == "windows" {
		t.Skip("InPlacePodVerticalScaling is not currently supported for Windows")
	}
	// An unregistered metric silently discards every update and always reads back zero.
	metrics.Register()

	// The counters are floats, so they are compared with a tolerance.
	const delta = 0.001
	halfCPU := v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("500m")}}
	oneCPU := v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")}}

	tests := []struct {
		scope string
		// expectedAligned is the count of the aligned resources of the pod: its containers in the
		// container scope, the pod in the pod scope.
		expectedAligned float64
	}{
		{scope: topologymanager.ContainerTopologyScope, expectedAligned: 3},
		{scope: topologymanager.PodTopologyScope, expectedAligned: 1},
	}

	for _, tc := range tests {
		t.Run(tc.scope+" scope", func(t *testing.T) {
			logger, tCtx := ktesting.NewTestContext(t)
			pod := &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{UID: "1111", Name: "pod", Namespace: "ns", Generation: 1},
				Spec: v1.PodSpec{
					InitContainers: []v1.Container{{Name: "init", Image: "i1", Resources: halfCPU}},
					Containers: []v1.Container{
						{Name: "c1", Image: "i1", Resources: halfCPU},
						{Name: "c2", Image: "i1", Resources: halfCPU},
					},
				},
			}
			allocatedPod := pod.DeepCopy()
			// The resize changes one container only.
			pod.Spec.Containers[0].Resources = oneCPU

			allocationManager := makeAllocationManager(t, &containertest.FakeRuntime{}, []*v1.Pod{pod}, nil)
			require.NoError(t, allocationManager.SetAllocatedPod(logger, allocatedPod))

			// Without hint providers, the single-numa-node policy admits every pod.
			topologyManager, err := topologymanager.NewManager(logger, []cadvisorapi.Node{{Id: 0}, {Id: 1}},
				topologymanager.PolicySingleNumaNode, tc.scope, nil)
			require.NoError(t, err)
			outOfCPU := true
			rejecting := &testPodAdmitHandler{
				admitFunc: func(*lifecycle.PodAdmitAttributes) lifecycle.PodAdmitResult {
					if !outOfCPU {
						return lifecycle.PodAdmitResult{Admit: true}
					}
					return lifecycle.PodAdmitResult{Admit: false, Reason: lifecycle.OutOfCPU, Message: "rejected by the test", RejectionType: lifecycle.RejectionResourceShortage}
				},
			}
			allocationManager.AddPodAdmitHandlers(lifecycle.PodAdmitHandlers{topologyManager, rejecting})

			expectedAligned := getNUMAAlignedResourcesCounter(t, tc.scope)
			expectedRequests := getTopologyManagerAdmissionRequestsCounter(t)

			// The resize is deferred, and it is retried.
			allocationManager.PushPendingAllocation(logger, pod.UID)
			for range 3 {
				allocationManager.RetryPendingAllocations(tCtx, TriggerReasonPodUpdated)
				require.True(t, allocationManager.HasPendingAllocations(), "the resize must stay pending")
				// The Topology Manager admits the resize on every retry.
				expectedRequests++
				require.InDelta(t, expectedRequests, getTopologyManagerAdmissionRequestsCounter(t), delta, "Topology Manager admission requests after a retry of the deferred resize")
				require.InDelta(t, expectedAligned, getNUMAAlignedResourcesCounter(t, tc.scope), delta, "aligned resources after a retry of the deferred resize")
			}

			// The resize is admitted.
			outOfCPU = false
			allocationManager.RetryPendingAllocations(tCtx, TriggerReasonPodUpdated)
			require.False(t, allocationManager.HasPendingAllocations(), "the resize must be admitted")
			expectedRequests++
			require.InDelta(t, expectedRequests, getTopologyManagerAdmissionRequestsCounter(t), delta, "Topology Manager admission requests after the resize was admitted")
			expectedAligned += tc.expectedAligned
			require.InDelta(t, expectedAligned, getNUMAAlignedResourcesCounter(t, tc.scope), delta, "aligned resources after the resize was admitted")

			// Nothing is pending anymore, so the Topology Manager is not asked again.
			allocationManager.RetryPendingAllocations(tCtx, TriggerReasonPodUpdated)
			require.InDelta(t, expectedRequests, getTopologyManagerAdmissionRequestsCounter(t), delta, "Topology Manager admission requests after a retry with nothing pending")
			require.InDelta(t, expectedAligned, getNUMAAlignedResourcesCounter(t, tc.scope), delta, "aligned resources after a retry with nothing pending")
		})
	}
}

func TestAddPodDoesNotUseAdmitTransaction(t *testing.T) {
	if goruntime.GOOS == "windows" {
		t.Skip("InPlacePodVerticalScaling is not currently supported for Windows")
	}
	_, tCtx := ktesting.NewTestContext(t)

	pod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{UID: "1111", Name: "pod", Namespace: "ns"},
		Spec:       v1.PodSpec{Containers: []v1.Container{{Name: "c1", Image: "i1"}}},
	}
	allocationManager := makeAllocationManager(t, &containertest.FakeRuntime{}, nil, nil)

	// allocated is only read when CompleteAdmit is called, which this test does not expect; it is
	// set so that a failure is reported by the assertion instead of a nil pointer dereference.
	tx := &testPodAdmitTransactionalHandler{allocated: func() bool { return allocationManager.HasPodAllocatedResources(pod.UID) }}
	allocationManager.AddPodAdmitHandlers(lifecycle.PodAdmitHandlers{tx})

	ok, _, _ := allocationManager.AddPod(tCtx, nil, pod)
	require.True(t, ok)
	assert.Empty(t, tx.calls, "an added pod is cleaned up by garbage collection, not by the transaction")
}

func TestAllocationManagerAddPodWithPLR(t *testing.T) {
	if goruntime.GOOS == "windows" {
		t.Skip("InPlacePodVerticalScaling is not currently supported for Windows")
	}

	logger, _ := ktesting.NewTestContext(t)

	const containerName = "c1"

	cpu1Mem1G := v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("1Gi")}
	cpu2Mem2G := v1.ResourceList{v1.ResourceCPU: resource.MustParse("2"), v1.ResourceMemory: resource.MustParse("2Gi")}

	createTestPod := func(uid types.UID, name, namespace string, resources v1.ResourceList) *v1.Pod {
		pod := &v1.Pod{
			ObjectMeta: metav1.ObjectMeta{UID: uid, Name: name, Namespace: namespace},
		}
		container := v1.Container{
			Name:  containerName,
			Image: "i1",
			Resources: v1.ResourceRequirements{
				Requests: resources,
			},
		}
		pod.Spec.Containers = append(pod.Spec.Containers, container)
		return pod
	}

	pod1UID := types.UID("1111")
	pod2UID := types.UID("2222")
	pod1Small := createTestPod(pod1UID, "pod1", "ns1", cpu1Mem1G)
	pod1Large := createTestPod(pod1UID, "pod1", "ns1", cpu2Mem2G)
	pod2Small := createTestPod(pod2UID, "pod2", "ns2", cpu1Mem1G)
	pod2Large := createTestPod(pod2UID, "pod2", "ns2", cpu2Mem2G)

	pod1SmallWithPLR := pod1Small.DeepCopy()
	pod1SmallWithPLR.Spec.Resources = &v1.ResourceRequirements{Requests: cpu1Mem1G}
	pod1SmallWithPLRAndOverhead := pod1SmallWithPLR.DeepCopy()
	pod1SmallWithPLRAndOverhead.Spec.Overhead = v1.ResourceList{
		v1.ResourceCPU:    resource.MustParse("100m"),
		v1.ResourceMemory: resource.MustParse("200Mi"),
	}
	pod1LargeWithPLR := pod1Large.DeepCopy()
	pod1LargeWithPLR.Spec.Resources = &v1.ResourceRequirements{Requests: cpu2Mem2G}
	pod2SmallWithPLR := pod2Small.DeepCopy()
	pod2SmallWithPLR.Spec.Resources = &v1.ResourceRequirements{Requests: cpu1Mem1G}
	pod2LargeWithPLR := pod2Large.DeepCopy()
	pod2LargeWithPLR.Spec.Resources = &v1.ResourceRequirements{Requests: cpu2Mem2G}

	type resourceState struct {
		podResources       v1.ResourceList
		containerResources v1.ResourceList
	}
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.NodeDeclaredFeatures, true)
	testCases := []struct {
		name                            string
		initialAllocatedResourcesState  map[types.UID]resourceState
		currentActivePods               []*v1.Pod
		podToAdd                        *v1.Pod
		admitFunc                       func(attrs *lifecycle.PodAdmitAttributes) lifecycle.PodAdmitResult
		expectAdmit                     bool
		admissionFailureReason          string
		admissionFailureMessage         string
		expectedAllocatedResourcesState map[types.UID]resourceState
		ipprPLRFeatureGate              bool
	}{
		{
			name:                           "PLR IPPR Enabled - New pod admitted and allocated resources updated",
			initialAllocatedResourcesState: map[types.UID]resourceState{},
			currentActivePods:              []*v1.Pod{},
			podToAdd:                       pod1SmallWithPLR,
			admitFunc:                      nil,
			expectAdmit:                    true,
			// allocated resources updated with pod1's resources
			expectedAllocatedResourcesState: map[types.UID]resourceState{pod1UID: {podResources: cpu1Mem1G, containerResources: cpu1Mem1G}},
			ipprPLRFeatureGate:              true,
		},
		{
			name:                           "PLR IPPR Enabled - New pod with overhead admitted and allocated resources updated without overhead",
			initialAllocatedResourcesState: map[types.UID]resourceState{},
			currentActivePods:              []*v1.Pod{},
			podToAdd:                       pod1SmallWithPLRAndOverhead,
			admitFunc:                      nil,
			expectAdmit:                    true,
			// allocated resources updated with pod1's resources, excluding overhead
			expectedAllocatedResourcesState: map[types.UID]resourceState{pod1UID: {podResources: cpu1Mem1G, containerResources: cpu1Mem1G}},
			ipprPLRFeatureGate:              true,
		},
		{
			name:                            "PLR IPPR Disabled - New pod admitted with PLR but allocated pod-level resources not updated",
			initialAllocatedResourcesState:  map[types.UID]resourceState{},
			currentActivePods:               []*v1.Pod{},
			podToAdd:                        pod1SmallWithPLR,
			admitFunc:                       nil,
			expectAdmit:                     true,
			expectedAllocatedResourcesState: map[types.UID]resourceState{pod1UID: {containerResources: cpu1Mem1G}},
		},
		{
			name:                           "PLR IPPR Enabled - New pod not admitted due to insufficient resources",
			initialAllocatedResourcesState: map[types.UID]resourceState{pod1UID: {containerResources: cpu1Mem1G}},
			currentActivePods:              []*v1.Pod{pod1Small},
			podToAdd:                       pod2LargeWithPLR,
			admitFunc: func(attrs *lifecycle.PodAdmitAttributes) lifecycle.PodAdmitResult {
				cpuRequest := attrs.Pod.Spec.Resources.Requests.Cpu().Value()
				if cpuRequest > 1 {
					return lifecycle.PodAdmitResult{
						Admit:   false,
						Reason:  "OutOfcpu",
						Message: fmt.Sprintf("not enough CPUs available for pod %s/%s, requested: %d, available:1", attrs.Pod.Namespace, attrs.Pod.Name, cpuRequest),
					}
				}
				return lifecycle.PodAdmitResult{Admit: true}
			},
			expectAdmit:             false,
			admissionFailureReason:  "OutOfcpu",
			admissionFailureMessage: "not enough CPUs available for pod ns2/pod2, requested: 2, available:1",
			// allocated resources not modified
			expectedAllocatedResourcesState: map[types.UID]resourceState{pod1UID: {containerResources: cpu1Mem1G}},
			ipprPLRFeatureGate:              true,
		},
		{
			name:                           "PLR IPPR Disabled - New pod not admitted due to insufficient resources",
			initialAllocatedResourcesState: map[types.UID]resourceState{pod1UID: {containerResources: cpu1Mem1G}},
			currentActivePods:              []*v1.Pod{pod1Small},
			podToAdd:                       pod2LargeWithPLR,
			admitFunc: func(attrs *lifecycle.PodAdmitAttributes) lifecycle.PodAdmitResult {
				cpuRequest := attrs.Pod.Spec.Resources.Requests.Cpu().Value()
				if cpuRequest > 1 {
					return lifecycle.PodAdmitResult{
						Admit:   false,
						Reason:  "OutOfcpu",
						Message: fmt.Sprintf("not enough CPUs available for pod %s/%s, requested: %d, available:1", attrs.Pod.Namespace, attrs.Pod.Name, cpuRequest),
					}
				}
				return lifecycle.PodAdmitResult{Admit: true}
			},
			expectAdmit:             false,
			admissionFailureReason:  "OutOfcpu",
			admissionFailureMessage: "not enough CPUs available for pod ns2/pod2, requested: 2, available:1",
			// allocated resources not modified
			expectedAllocatedResourcesState: map[types.UID]resourceState{pod1UID: {containerResources: cpu1Mem1G}},
		},
		{
			name: "PLR IPPR Enabled - no pod resize request. Resource request same as existing allocation",
			initialAllocatedResourcesState: map[types.UID]resourceState{
				pod1UID: {containerResources: cpu1Mem1G, podResources: cpu1Mem1G},
				pod2UID: {containerResources: cpu1Mem1G, podResources: cpu1Mem1G},
			},
			currentActivePods: []*v1.Pod{pod1SmallWithPLR},
			podToAdd:          pod1SmallWithPLR,
			admitFunc:         nil,
			expectAdmit:       true,
			expectedAllocatedResourcesState: map[types.UID]resourceState{
				pod1UID: {containerResources: cpu1Mem1G, podResources: cpu1Mem1G},
				pod2UID: {containerResources: cpu1Mem1G, podResources: cpu1Mem1G},
			},
			ipprPLRFeatureGate: true,
		},
		{
			name:                           "PLR IPPR Enabled - current allocation not found for added pod. Allocated resources updated.",
			initialAllocatedResourcesState: map[types.UID]resourceState{},
			currentActivePods:              []*v1.Pod{pod1Small},
			podToAdd:                       pod1LargeWithPLR,
			admitFunc:                      nil,
			expectAdmit:                    true,
			// pod2's resources added to allocated resources
			expectedAllocatedResourcesState: map[types.UID]resourceState{pod1UID: {containerResources: cpu2Mem2G, podResources: cpu2Mem2G}},
			ipprPLRFeatureGate:              true,
		},
		{
			name: "PLR IPPR Enabled - request different from current allocation. Pod still admitted based on existing allocation, but allocated resources remains unchanges.",
			initialAllocatedResourcesState: map[types.UID]resourceState{
				pod1UID: {containerResources: cpu1Mem1G, podResources: cpu1Mem1G},
				pod2UID: {containerResources: cpu1Mem1G, podResources: cpu1Mem1G},
			},
			currentActivePods: []*v1.Pod{pod1SmallWithPLR, pod2SmallWithPLR},
			podToAdd:          pod1LargeWithPLR,
			admitFunc: func(attrs *lifecycle.PodAdmitAttributes) lifecycle.PodAdmitResult {
				cpuRequest := attrs.Pod.Spec.Resources.Requests.Cpu().Value()
				if cpuRequest > 1 {
					return lifecycle.PodAdmitResult{
						Admit:   false,
						Reason:  "OutOfcpu",
						Message: fmt.Sprintf("not enough CPUs available for pod %s/%s, requested: %d, available:1", attrs.Pod.Namespace, attrs.Pod.Name, cpuRequest),
					}
				}
				return lifecycle.PodAdmitResult{Admit: true}
			},
			// pod is still admitted as allocated resources are considered during admission.
			expectAdmit: true,
			//  allocated Resources state must not be updated.
			expectedAllocatedResourcesState: map[types.UID]resourceState{
				pod1UID: {containerResources: cpu1Mem1G, podResources: cpu1Mem1G},
				pod2UID: {containerResources: cpu1Mem1G, podResources: cpu1Mem1G},
			},
			ipprPLRFeatureGate: true,
		},
		{
			name:                           "PLR IPPR Disabled - request different from current allocation. Admission fails. Allocated resources not updated.",
			initialAllocatedResourcesState: map[types.UID]resourceState{pod1UID: {containerResources: cpu1Mem1G}},
			currentActivePods:              []*v1.Pod{pod1SmallWithPLR},
			podToAdd:                       pod1LargeWithPLR,
			admitFunc: func(attrs *lifecycle.PodAdmitAttributes) lifecycle.PodAdmitResult {
				cpuRequest := attrs.Pod.Spec.Resources.Requests.Cpu().Value()
				if cpuRequest > 1 {
					return lifecycle.PodAdmitResult{
						Admit:   false,
						Reason:  "OutOfcpu",
						Message: fmt.Sprintf("not enough CPUs available for pod %s/%s, requested: %d, available:1", attrs.Pod.Namespace, attrs.Pod.Name, cpuRequest),
					}
				}
				return lifecycle.PodAdmitResult{Admit: true}
			},
			// pod is still admitted as allocated resources are considered during admission.
			expectAdmit:             false,
			admissionFailureReason:  "OutOfcpu",
			admissionFailureMessage: "not enough CPUs available for pod ns1/pod1, requested: 2, available:1",
			// allocated Resources state must not be updated.
			expectedAllocatedResourcesState: map[types.UID]resourceState{
				pod1UID: {containerResources: cpu1Mem1G},
			},
			ipprPLRFeatureGate: false,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			tCtx := ktesting.Init(t)
			if !tc.ipprPLRFeatureGate {
				featuregatetesting.SetFeatureGateEmulationVersionDuringTest(t, utilfeature.DefaultFeatureGate, versionutil.MustParse("1.37"))
			}
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodLevelResourcesVerticalScaling, tc.ipprPLRFeatureGate)
			allocationManager := makeAllocationManager(t, &containertest.FakeRuntime{}, []*v1.Pod{}, nil)

			podForAllocation := func(uid types.UID, resources resourceState) *v1.Pod {
				pod := &v1.Pod{
					ObjectMeta: metav1.ObjectMeta{UID: uid},
					Spec: v1.PodSpec{
						Containers: []v1.Container{{
							Name:      containerName,
							Resources: v1.ResourceRequirements{Requests: resources.containerResources},
						}},
					},
				}

				if resources.podResources != nil {
					pod.Spec.Resources = &v1.ResourceRequirements{Requests: resources.podResources}
				}
				return pod
			}

			for podUID, resources := range tc.initialAllocatedResourcesState {
				err := allocationManager.SetAllocatedPod(logger, podForAllocation(podUID, resources))
				require.NoError(t, err)
			}

			if tc.admitFunc != nil {
				handler := &testPodAdmitHandler{admitFunc: tc.admitFunc}
				allocationManager.AddPodAdmitHandlers(lifecycle.PodAdmitHandlers{handler})
			}

			ok, reason, message := allocationManager.AddPod(tCtx, tc.currentActivePods, tc.podToAdd)
			require.Equal(t, tc.expectAdmit, ok)
			require.Equal(t, tc.admissionFailureReason, reason)
			require.Equal(t, tc.admissionFailureMessage, message)

			for podUID, resources := range tc.expectedAllocatedResourcesState {
				pod := podForAllocation(podUID, resources)
				for _, container := range pod.Spec.Containers {
					allocatedResources, found := allocationManager.GetContainerResourceAllocation(pod.UID, container.Name)
					if pod.UID == tc.podToAdd.UID {
						if tc.expectAdmit && !found {
							t.Fatalf("resource allocation should exist for pod: %s", tc.podToAdd.Name)
						}
						if !tc.expectAdmit && found {
							initialResources := tc.initialAllocatedResourcesState[pod.UID]
							// allocated resources should not be modified when the pod is not admitted
							assert.Equal(t, initialResources.containerResources, allocatedResources.Requests, tc.name)
						}
					}
					assert.Equal(t, container.Resources, allocatedResources, tc.name)
				}
				if pod.Spec.Resources != nil {
					allocatedPodResources, found := allocationManager.GetPodLevelResourceAllocation(pod.UID)
					if tc.expectAdmit && !found {
						t.Fatalf("resource allocation should exist for pod: %s", tc.podToAdd.Name)
					}
					if !tc.expectAdmit && found {
						initialResources := tc.initialAllocatedResourcesState[pod.UID]
						// allocated resources should not be modified when the pod
						// is not admitted
						if initialResources.podResources == nil {
							if allocatedPodResources != nil {
								t.Fatalf("resource allocation should nil for pod: %s", tc.podToAdd.Name)
							}
						}
						if allocatedPodResources == nil {
							t.Fatalf("resource allocation should exist for pod: %s", tc.podToAdd.Name)
						}

						assert.Equal(t, initialResources.podResources, allocatedPodResources.Requests, tc.name)
					}
					assert.Equal(t, pod.Spec.Resources, allocatedPodResources, tc.name)
				}
			}
		})
	}
}

func TestAllocationManagerAddPod(t *testing.T) {
	if goruntime.GOOS == "windows" {
		t.Skip("InPlacePodVerticalScaling is not currently supported for Windows")
	}

	logger, _ := ktesting.NewTestContext(t)

	const containerName = "c1"

	cpu1Mem1G := v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("1Gi")}
	cpu2Mem2G := v1.ResourceList{v1.ResourceCPU: resource.MustParse("2"), v1.ResourceMemory: resource.MustParse("2Gi")}

	createTestPod := func(uid types.UID, name, namespace string, resources v1.ResourceList) *v1.Pod {
		pod := &v1.Pod{
			ObjectMeta: metav1.ObjectMeta{UID: uid, Name: name, Namespace: namespace},
		}
		container := v1.Container{
			Name:  containerName,
			Image: "i1",
			Resources: v1.ResourceRequirements{
				Requests: resources,
			},
		}
		pod.Spec.Containers = append(pod.Spec.Containers, container)
		return pod
	}

	pod1UID := types.UID("1111")
	pod2UID := types.UID("2222")
	pod1Small := createTestPod(pod1UID, "pod1", "ns1", cpu1Mem1G)
	pod1Large := createTestPod(pod1UID, "pod1", "ns1", cpu2Mem2G)
	pod2Small := createTestPod(pod2UID, "pod2", "ns2", cpu1Mem1G)
	pod2Large := createTestPod(pod2UID, "pod2", "ns2", cpu2Mem2G)

	testCases := []struct {
		name                            string
		initialAllocatedResourcesState  map[types.UID]v1.ResourceList
		currentActivePods               []*v1.Pod
		podToAdd                        *v1.Pod
		admitFunc                       func(attrs *lifecycle.PodAdmitAttributes) lifecycle.PodAdmitResult
		expectAdmit                     bool
		admissionFailureReason          string
		admissionFailureMessage         string
		expectedAllocatedResourcesState map[types.UID]v1.ResourceList
	}{
		{
			name:                           "New pod admitted and allocated resources updated",
			initialAllocatedResourcesState: map[types.UID]v1.ResourceList{},
			currentActivePods:              []*v1.Pod{},
			podToAdd:                       pod1Small,
			admitFunc:                      nil,
			expectAdmit:                    true,
			// allocated resources updated with pod1's resources
			expectedAllocatedResourcesState: map[types.UID]v1.ResourceList{pod1UID: cpu1Mem1G},
		},
		{
			name:                           "New pod not admititted due to insufficient resources",
			initialAllocatedResourcesState: map[types.UID]v1.ResourceList{pod1UID: cpu1Mem1G},
			currentActivePods:              []*v1.Pod{pod1Small},
			podToAdd:                       pod2Large,
			admitFunc: func(attrs *lifecycle.PodAdmitAttributes) lifecycle.PodAdmitResult {
				cpuRequest := attrs.Pod.Spec.Containers[0].Resources.Requests.Cpu().Value()
				if cpuRequest > 1 {
					return lifecycle.PodAdmitResult{
						Admit:   false,
						Reason:  "OutOfcpu",
						Message: fmt.Sprintf("not enough CPUs available for pod %s/%s, requested: %d, available:1", attrs.Pod.Namespace, attrs.Pod.Name, cpuRequest),
					}
				}
				return lifecycle.PodAdmitResult{Admit: true}
			},
			expectAdmit:             false,
			admissionFailureReason:  "OutOfcpu",
			admissionFailureMessage: "not enough CPUs available for pod ns2/pod2, requested: 2, available:1",
			// allocated resources not modified
			expectedAllocatedResourcesState: map[types.UID]v1.ResourceList{pod1UID: cpu1Mem1G},
		},
		{
			name:                            "no pod resize request. Resource request same as existing allocation",
			initialAllocatedResourcesState:  map[types.UID]v1.ResourceList{pod1UID: cpu1Mem1G, pod2UID: cpu1Mem1G},
			currentActivePods:               []*v1.Pod{pod1Small},
			podToAdd:                        pod1Small,
			admitFunc:                       nil,
			expectAdmit:                     true,
			expectedAllocatedResourcesState: map[types.UID]v1.ResourceList{pod1UID: cpu1Mem1G, pod2UID: cpu1Mem1G},
		},
		{
			name:                           "current allocation not found for added pod. Allocated resources updated.",
			initialAllocatedResourcesState: map[types.UID]v1.ResourceList{},
			currentActivePods:              []*v1.Pod{pod1Small},
			podToAdd:                       pod1Large,
			admitFunc:                      nil,
			expectAdmit:                    true,
			// pod2's resources added to allocated resources
			expectedAllocatedResourcesState: map[types.UID]v1.ResourceList{pod1UID: cpu2Mem2G},
		},
		{
			name:                           "request different from current allocation. Pod still admitted based on existing allocation, but allocated resources remains unchanges.",
			initialAllocatedResourcesState: map[types.UID]v1.ResourceList{pod1UID: cpu1Mem1G, pod2UID: cpu1Mem1G},
			currentActivePods:              []*v1.Pod{pod1Small, pod2Small},
			podToAdd:                       pod1Large,
			admitFunc: func(attrs *lifecycle.PodAdmitAttributes) lifecycle.PodAdmitResult {
				cpuRequest := attrs.Pod.Spec.Containers[0].Resources.Requests.Cpu().Value()
				if cpuRequest > 1 {
					return lifecycle.PodAdmitResult{
						Admit:   false,
						Reason:  "OutOfcpu",
						Message: fmt.Sprintf("not enough CPUs available for pod %s/%s, requested: %d, available:1", attrs.Pod.Namespace, attrs.Pod.Name, cpuRequest),
					}
				}
				return lifecycle.PodAdmitResult{Admit: true}
			},
			// pod is still admitted as allocated resources are considered during admission.
			expectAdmit: true,
			//  allocated Resources state must not be updated.
			expectedAllocatedResourcesState: map[types.UID]v1.ResourceList{pod1UID: cpu1Mem1G, pod2UID: cpu1Mem1G},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			tCtx := ktesting.Init(t)
			allocationManager := makeAllocationManager(t, &containertest.FakeRuntime{}, []*v1.Pod{}, nil)

			podForAllocation := func(uid types.UID, resources v1.ResourceList) *v1.Pod {
				return &v1.Pod{
					ObjectMeta: metav1.ObjectMeta{UID: uid},
					Spec: v1.PodSpec{
						Containers: []v1.Container{{
							Name:      containerName,
							Resources: v1.ResourceRequirements{Requests: resources},
						}},
					},
				}
			}

			for podUID, resources := range tc.initialAllocatedResourcesState {
				err := allocationManager.SetAllocatedPod(logger, podForAllocation(podUID, resources))
				require.NoError(t, err)
			}

			if tc.admitFunc != nil {
				handler := &testPodAdmitHandler{admitFunc: tc.admitFunc}
				allocationManager.AddPodAdmitHandlers(lifecycle.PodAdmitHandlers{handler})
			}

			ok, reason, message := allocationManager.AddPod(tCtx, tc.currentActivePods, tc.podToAdd)
			require.Equal(t, tc.expectAdmit, ok)
			require.Equal(t, tc.admissionFailureReason, reason)
			require.Equal(t, tc.admissionFailureMessage, message)

			for podUID, resources := range tc.expectedAllocatedResourcesState {
				pod := podForAllocation(podUID, resources)
				for _, container := range pod.Spec.Containers {
					allocatedResources, found := allocationManager.GetContainerResourceAllocation(pod.UID, container.Name)
					if pod.UID == tc.podToAdd.UID {
						if tc.expectAdmit && !found {
							t.Fatalf("resource allocation should exist for pod: %s", tc.podToAdd.Name)
						}
						if !tc.expectAdmit && found {
							initialResources := tc.initialAllocatedResourcesState[pod.UID]
							// allocated resources should not be modified when the pod is not admitted
							assert.Equal(t, initialResources, allocatedResources.Requests, tc.name)
						}
					}
					assert.Equal(t, container.Resources, allocatedResources, tc.name)
				}
			}
		})
	}
}

// TestAllocatedGeneration checks that the allocation records the generation of the pod when it was
// allocated, and that re-admitting the pod after a kubelet restart keeps it.
func TestAllocatedGeneration(t *testing.T) {
	if goruntime.GOOS == "windows" {
		t.Skip("InPlacePodVerticalScaling is not currently supported for Windows")
	}
	logger, tCtx := ktesting.NewTestContext(t)
	cpu := func(quantity string) v1.ResourceRequirements {
		return v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse(quantity)}}
	}
	pod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{UID: "1111", Name: "pod", Namespace: "ns", Generation: 1},
		Spec:       v1.PodSpec{Containers: []v1.Container{{Name: "c1", Image: "i1", Resources: cpu("1")}}},
		Status:     v1.PodStatus{Phase: v1.PodRunning},
	}
	allocationManager := makeAllocationManager(t, &containertest.FakeRuntime{}, []*v1.Pod{pod}, nil)
	// allocatedGeneration returns the allocated generation of the pod, 0 if unknown.
	allocatedGeneration := func() int64 {
		allocated, ok := allocationManager.(*manager).allocated.GetPodReadOnly(pod.UID)
		if !ok {
			return 0
		}
		return allocated.Generation
	}

	require.Zero(t, allocatedGeneration(), "not allocated yet")
	admitted, _, _ := allocationManager.AddPod(tCtx, nil, pod)
	require.True(t, admitted)
	assert.Equal(t, int64(1), allocatedGeneration(), "admitting the pod records its generation")

	// A resize that can't be allocated doesn't change the allocated generation.
	tooLarge := pod.DeepCopy()
	tooLarge.Generation = 2
	tooLarge.Spec.Containers[0].Resources = cpu("100")
	allocationManager.(*manager).podProvider.(*fakePodProvider).getPodByUID = func(types.UID) (*v1.Pod, bool) { return tooLarge, true }
	allocationManager.PushPendingAllocation(logger, pod.UID)
	allocationManager.RetryPendingAllocations(tCtx, TriggerReasonPodUpdated)
	assert.Equal(t, int64(1), allocatedGeneration(), "a pending resize isn't allocated")

	// After a kubelet restart, the pod is admitted again as allocated, keeping its generation.
	admitted, _, _ = allocationManager.AddPod(tCtx, nil, tooLarge)
	require.True(t, admitted)
	assert.Equal(t, int64(1), allocatedGeneration(), "re-admitting the pod keeps the allocated generation")
	assert.Equal(t, int64(2), tooLarge.Generation, "the pod is not mutated")

	// Allocating the resize records its generation.
	resized := pod.DeepCopy()
	resized.Generation = 3
	resized.Spec.Containers[0].Resources = cpu("2")
	allocationManager.(*manager).podProvider.(*fakePodProvider).getPodByUID = func(types.UID) (*v1.Pod, bool) { return resized, true }
	allocationManager.PushPendingAllocation(logger, pod.UID)
	allocationManager.RetryPendingAllocations(tCtx, TriggerReasonPodUpdated)
	assert.Equal(t, int64(3), allocatedGeneration(), "allocating a resize records its generation")

	// A pod allocated without a generation, e.g. by an older kubelet, with a change pending, keeps
	// an unknown generation.
	require.NoError(t, allocationManager.SetAllocatedPod(logger, &v1.Pod{ObjectMeta: metav1.ObjectMeta{UID: pod.UID, Name: pod.Name, Namespace: pod.Namespace}, Spec: pod.Spec}))
	admitted, _, _ = allocationManager.AddPod(tCtx, nil, resized)
	require.True(t, admitted)
	assert.Zero(t, allocatedGeneration(), "the allocated generation of a pending change stays unknown")

	// A pod allocated without a generation, e.g. by an older kubelet, gets the generation it is
	// admitted at.
	require.NoError(t, allocationManager.SetAllocatedPod(logger, &v1.Pod{ObjectMeta: metav1.ObjectMeta{UID: pod.UID, Name: pod.Name, Namespace: pod.Namespace}, Spec: resized.Spec}))
	require.Zero(t, allocatedGeneration(), "unknown generation")
	admitted, _, _ = allocationManager.AddPod(tCtx, nil, resized)
	require.True(t, admitted)
	assert.Equal(t, int64(3), allocatedGeneration())
}

func TestIsResizeIncreasingRequests(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)

	cpu500m := resource.MustParse("500m")
	cpu1000m := resource.MustParse("1")
	cpu1500m := resource.MustParse("1500m")
	cpu2500m := resource.MustParse("2500m")
	mem500M := resource.MustParse("500Mi")
	mem1000M := resource.MustParse("1Gi")
	mem1500M := resource.MustParse("1500Mi")
	mem2500M := resource.MustParse("2500Mi")

	tests := []struct {
		name                         string
		newPodRequests               v1.ResourceList
		newContRequests              map[int]v1.ResourceList
		expected                     bool
		inPlacePodLevelResizeEnabled bool
	}{
		{
			name:            "increase requests, one container",
			newContRequests: map[int]v1.ResourceList{0: {v1.ResourceCPU: cpu1500m, v1.ResourceMemory: mem1500M}},
			expected:        true,
		},
		{
			name:            "decrease requests, one container",
			newContRequests: map[int]v1.ResourceList{0: {v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem500M}},
			expected:        false,
		},
		{
			name:            "increase cpu, decrease memory, one container",
			newContRequests: map[int]v1.ResourceList{0: {v1.ResourceCPU: cpu1500m, v1.ResourceMemory: mem500M}},
			expected:        true,
		},
		{
			name:            "increase memory, decrease cpu, one container",
			newContRequests: map[int]v1.ResourceList{0: {v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem1500M}},
			expected:        true,
		},
		{
			name: "increase one container, decrease another container, net neutral",
			newContRequests: map[int]v1.ResourceList{
				0: {v1.ResourceCPU: cpu1500m, v1.ResourceMemory: mem1500M},
				1: {v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem500M},
			},
			expected: false,
		},
		{
			name: "decrease requests, two containers",
			newContRequests: map[int]v1.ResourceList{
				0: {v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem500M},
				1: {v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem500M},
			},
			expected: false,
		},
		{
			name:            "remove requests, set as empty struct",
			newContRequests: map[int]v1.ResourceList{0: {}},
			expected:        false,
		},
		{
			name:            "remove requests, set as nil",
			newContRequests: map[int]v1.ResourceList{0: nil},
			expected:        false,
		},
		{
			name:            "add requests, set as empty struct",
			newContRequests: map[int]v1.ResourceList{2: {v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M}},
			expected:        true,
		},
		{
			name:            "add requests, set as nil",
			newContRequests: map[int]v1.ResourceList{3: {v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M}},
			expected:        true,
		},
		{
			name:                         "pod-level: increase cpu",
			newPodRequests:               v1.ResourceList{v1.ResourceCPU: resource.MustParse("3000m"), v1.ResourceMemory: resource.MustParse("2500Mi")},
			expected:                     true,
			inPlacePodLevelResizeEnabled: true,
		},
		{
			name:                         "pod-level: decrease memory",
			newPodRequests:               v1.ResourceList{v1.ResourceCPU: resource.MustParse("2500m"), v1.ResourceMemory: resource.MustParse("2000Mi")},
			expected:                     false,
			inPlacePodLevelResizeEnabled: true,
		},
		{
			name:                         "pod-level: increase cpu, decrease memory",
			newPodRequests:               v1.ResourceList{v1.ResourceCPU: resource.MustParse("3000m"), v1.ResourceMemory: resource.MustParse("2000Mi")},
			expected:                     true,
			inPlacePodLevelResizeEnabled: true,
		},
		{
			name:                         "container-level: increase cpu",
			newContRequests:              map[int]v1.ResourceList{0: {v1.ResourceCPU: cpu1500m, v1.ResourceMemory: mem1000M}},
			expected:                     false,
			inPlacePodLevelResizeEnabled: true,
		},
		{
			name:                         "container-level: decrease cpu",
			newContRequests:              map[int]v1.ResourceList{0: {v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem1000M}},
			expected:                     false,
			inPlacePodLevelResizeEnabled: true,
		},
		{
			name:                         "pod & container: increase container cpu, increase pod cpu, net increase",
			newPodRequests:               v1.ResourceList{v1.ResourceCPU: resource.MustParse("2600m"), v1.ResourceMemory: resource.MustParse("2500Mi")}, // +100m
			newContRequests:              map[int]v1.ResourceList{0: {v1.ResourceCPU: cpu1500m, v1.ResourceMemory: mem1000M}},                           // +500m
			expected:                     true,
			inPlacePodLevelResizeEnabled: true,
		},
		{
			name:                         "pod & container: decrease container cpu, decrease pod cpu, net decrease",
			newPodRequests:               v1.ResourceList{v1.ResourceCPU: resource.MustParse("2000m"), v1.ResourceMemory: resource.MustParse("2500Mi")}, // -500m
			newContRequests:              map[int]v1.ResourceList{0: {v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem1000M}},                            // -500m
			expected:                     false,
			inPlacePodLevelResizeEnabled: true,
		},
		{
			name:                         "pod & container: increase container cpu, same pod cpu, net neutral",
			newPodRequests:               v1.ResourceList{v1.ResourceCPU: resource.MustParse("2500m"), v1.ResourceMemory: resource.MustParse("2500Mi")}, // 0
			newContRequests:              map[int]v1.ResourceList{0: {v1.ResourceCPU: cpu1500m, v1.ResourceMemory: mem1000M}},                           // +500m
			expected:                     false,
			inPlacePodLevelResizeEnabled: true,
		},
	}

	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.NodeDeclaredFeatures, true)
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if tc.inPlacePodLevelResizeEnabled == true {
				featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodLevelResourcesVerticalScaling, true)
			}

			testPod := &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID:       "1111",
					Name:      "pod1",
					Namespace: "ns1",
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name:  "c1",
							Image: "i1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
							},
						},
						{
							Name:  "c2",
							Image: "i2",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
							},
						},
						{
							Name:  "c3",
							Image: "i3",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{},
							},
						},
						{
							Name:  "c4",
							Image: "i4",
							Resources: v1.ResourceRequirements{
								Requests: nil,
							},
						},
					},
				},
			}
			if tc.inPlacePodLevelResizeEnabled == true {
				testPod.Spec.Resources = &v1.ResourceRequirements{
					Requests: v1.ResourceList{v1.ResourceCPU: cpu2500m, v1.ResourceMemory: mem2500M},
				}
			}

			allocationManager := makeAllocationManager(t, &containertest.FakeRuntime{}, []*v1.Pod{testPod}, nil)
			require.NoError(t, allocationManager.SetAllocatedPod(logger, testPod))

			if tc.newPodRequests != nil {
				testPod.Spec.Resources.Requests = tc.newPodRequests
			}
			for k, v := range tc.newContRequests {
				testPod.Spec.Containers[k].Resources.Requests = v
			}
			require.Equal(t, tc.expected, allocationManager.(*manager).isResizeIncreasingRequests(testPod))
		})
	}
}

func TestSortPendingResizes(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)

	cpu500m := resource.MustParse("500m")
	cpu1000m := resource.MustParse("1")
	cpu1500m := resource.MustParse("1500m")
	mem500M := resource.MustParse("500Mi")
	mem1000M := resource.MustParse("1Gi")
	mem1500M := resource.MustParse("1500Mi")
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.NodeDeclaredFeatures, true)
	createTestPod := func(podNumber int) *v1.Pod {
		return &v1.Pod{
			ObjectMeta: metav1.ObjectMeta{
				UID:       types.UID(fmt.Sprintf("%d", podNumber)),
				Name:      fmt.Sprintf("pod%d", podNumber),
				Namespace: fmt.Sprintf("ns%d", podNumber),
			},
			Spec: v1.PodSpec{
				Containers: []v1.Container{{
					Name:  fmt.Sprintf("c%d", podNumber),
					Image: fmt.Sprintf("i%d", podNumber),
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
					},
				}},
			},
		}
	}

	testPods := []*v1.Pod{createTestPod(0), createTestPod(1), createTestPod(2), createTestPod(3), createTestPod(4), createTestPod(5), createTestPod(6), createTestPod(7), createTestPod(8)}
	allocationManager := makeAllocationManager(t, &containertest.FakeRuntime{}, testPods, nil)
	for _, testPod := range testPods {
		require.NoError(t, allocationManager.SetAllocatedPod(logger, testPod))
	}

	// testPods[0] has the highest priority, as it doesn't increase resource requests (pod-level).
	// testPods[1] has the next highest priority, as it doesn't increase resource requests (container-level).
	// testPods[2] has the highest PriorityClass (even with PreemptNever).
	// testPods[3] has QoS class "guaranteed" and can preempt (nil PreemptionPolicy).
	// testPods[4] has been in a "deferred" state for longer than testPods[5].
	// testPods[6] has no resize conditions yet (explicit PreemptLowerPriority).
	// testPods[7] has QoS class "guaranteed" and has been deferred longest, but has PreemptNever.
	// testPods[8] is burstable and deferred before testPods[4], but has PreemptNever.

	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodLevelResourcesVerticalScaling, true)

	testPods[0].Spec.Resources = &v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem500M}}
	testPods[1].Spec.Containers[0].Resources.Requests = v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem500M}
	for i := 2; i < len(testPods); i++ {
		testPods[i].Spec.Containers[0].Resources.Requests = v1.ResourceList{v1.ResourceCPU: cpu1500m, v1.ResourceMemory: mem1500M}
	}

	testPods[2].Spec.Priority = ptr.To(int32(100))
	testPods[2].Spec.PreemptionPolicy = new(v1.PreemptNever)
	testPods[3].Status.QOSClass = v1.PodQOSGuaranteed
	testPods[6].Spec.PreemptionPolicy = new(v1.PreemptLowerPriority)
	testPods[7].Status.QOSClass = v1.PodQOSGuaranteed
	testPods[7].Spec.PreemptionPolicy = new(v1.PreemptNever)
	testPods[8].Spec.PreemptionPolicy = new(v1.PreemptNever)

	allocationManager.(*manager).statusManager.SetPodResizePendingCondition(testPods[7].UID, v1.PodReasonDeferred, "some-message", 1)
	allocationManager.(*manager).statusManager.SetPodResizePendingCondition(testPods[8].UID, v1.PodReasonDeferred, "some-message", 1)
	time.Sleep(5 * time.Millisecond)
	allocationManager.(*manager).statusManager.SetPodResizePendingCondition(testPods[4].UID, v1.PodReasonDeferred, "some-message", 1)
	time.Sleep(5 * time.Millisecond)
	allocationManager.(*manager).statusManager.SetPodResizePendingCondition(testPods[5].UID, v1.PodReasonDeferred, "some-message", 1)

	allocationManager.(*manager).podProvider.(*fakePodProvider).getPodByUID = func(uid types.UID) (*v1.Pod, bool) {
		pods := make(map[types.UID]*v1.Pod)
		for _, pod := range testPods {
			pods[pod.UID] = pod
		}
		pod, found := pods[uid]
		return pod, found
	}

	for _, schedulerPreemptionEnabled := range []bool{true, false} {
		t.Run(fmt.Sprintf("schedulerPreemptionEnabled=%v", schedulerPreemptionEnabled), func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodVerticalScalingSchedulerPreemption, schedulerPreemptionEnabled)

			expected := []types.UID{testPods[0].UID, testPods[1].UID, testPods[2].UID, testPods[3].UID, testPods[4].UID, testPods[5].UID, testPods[6].UID, testPods[7].UID, testPods[8].UID}
			if !schedulerPreemptionEnabled {
				expected = []types.UID{testPods[0].UID, testPods[1].UID, testPods[2].UID, testPods[7].UID, testPods[3].UID, testPods[8].UID, testPods[4].UID, testPods[5].UID, testPods[6].UID}
			}

			// Push all the pods to the queue.
			allocationManager.(*manager).podsWithPendingAllocations = nil
			for i := range testPods {
				allocationManager.PushPendingAllocation(logger, testPods[i].UID)
			}
			require.Equal(t, expected, allocationManager.(*manager).podsWithPendingAllocations)

			// Clear the queue and push the pods in reverse order to spice things up.
			allocationManager.(*manager).podsWithPendingAllocations = nil
			for _, pod := range slices.Backward(testPods) {
				allocationManager.PushPendingAllocation(logger, pod.UID)
			}
			require.Equal(t, expected, allocationManager.(*manager).podsWithPendingAllocations)
		})
	}
}

func TestRecordPodDeferredAcceptedResizes(t *testing.T) {
	if goruntime.GOOS == "windows" {
		t.Skip("InPlacePodVerticalScaling is not currently supported for Windows")
	}

	logger, tCtx := ktesting.NewTestContext(t)

	metrics.Register()
	metrics.PodDeferredAcceptedResizes.Reset()

	cpu500m := resource.MustParse("500m")
	cpu1000m := resource.MustParse("1")
	mem500M := resource.MustParse("500Mi")
	mem1000M := resource.MustParse("1Gi")

	for _, tc := range []struct {
		name                string
		trigger             string
		hasPendingCondition bool
		expectedMetrics     string
		expectedEvent       string
	}{
		{
			name:          "trigger reason: pod updated, no pending condition",
			trigger:       TriggerReasonPodUpdated,
			expectedEvent: `Normal ResizeStarted Pod resize started: {"containers":[{"name":"c1","resources":{"requests":{"cpu":"500m","memory":"500Mi"}}}],"generation":0}`,
		},
		{
			name:                "trigger reason: pod resized, pending condition",
			trigger:             TriggerReasonPodResized,
			hasPendingCondition: true,
			expectedMetrics: `
					# HELP kubelet_pod_deferred_accepted_resizes_total [ALPHA] Cumulative number of resizes that were accepted after being deferred.
					# TYPE kubelet_pod_deferred_accepted_resizes_total counter
					kubelet_pod_deferred_accepted_resizes_total{retry_trigger="pod_resized"} 1
			`,
			expectedEvent: `Normal ResizeStarted Pod resize started: {"containers":[{"name":"c1","resources":{"requests":{"cpu":"500m","memory":"500Mi"}}}],"generation":0}`,
		},
		{
			name:                "trigger reason: periodic retry, pending condition",
			trigger:             triggerReasonPeriodic,
			hasPendingCondition: true,
			expectedMetrics: `
					# HELP kubelet_pod_deferred_accepted_resizes_total [ALPHA] Cumulative number of resizes that were accepted after being deferred.
					# TYPE kubelet_pod_deferred_accepted_resizes_total counter
					kubelet_pod_deferred_accepted_resizes_total{retry_trigger="periodic_retry"} 1
					kubelet_pod_deferred_accepted_resizes_total{retry_trigger="pod_resized"} 1
			`,
			expectedEvent: `Normal ResizeStarted Pod resize started: {"containers":[{"name":"c1","resources":{"requests":{"cpu":"500m","memory":"500Mi"}}}],"generation":0}`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			original := &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID:       "1111",
					Name:      "pod1",
					Namespace: "ns1",
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name:  "c1",
							Image: "i1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
							},
						},
					},
				},
				Status: v1.PodStatus{
					Phase: v1.PodRunning,
					ContainerStatuses: []v1.ContainerStatus{
						{
							Name:               "c1",
							AllocatedResources: v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
							Resources:          &v1.ResourceRequirements{},
						},
					},
				},
			}

			resizedPod := original.DeepCopy()
			resizedPod.Spec.Containers[0].Resources.Requests = v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem500M}

			am := makeAllocationManager(t, &containertest.FakeRuntime{}, []*v1.Pod{original}, nil)
			require.NoError(t, am.SetAllocatedPod(logger, original))
			if tc.hasPendingCondition {
				am.(*manager).statusManager.SetPodResizePendingCondition(original.UID, v1.PodReasonDeferred, "message", 1)
			}

			am.(*manager).podProvider.(*fakePodProvider).getPodByUID = func(uid types.UID) (*v1.Pod, bool) {
				return resizedPod, true
			}
			am.PushPendingAllocation(logger, original.UID)
			resizedPods := am.(*manager).retryPendingAllocations(tCtx, tc.trigger)

			require.Len(t, resizedPods, 1)
			require.Equal(t, original.UID, resizedPods[0].UID)

			require.NoError(t, testutil.GatherAndCompare(
				legacyregistry.DefaultGatherer, strings.NewReader(tc.expectedMetrics), "kubelet_pod_deferred_accepted_resizes_total",
			))

			fakeRecorder := am.(*manager).recorder.(*record.FakeRecorder)
			require.Len(t, fakeRecorder.Events, 1)
			event := <-fakeRecorder.Events
			require.Equal(t, tc.expectedEvent, event)
		})
	}
}

func TestAllocationManager_EmptyDirVolumeLimits_AddPod(t *testing.T) {
	if goruntime.GOOS == "windows" {
		t.Skip("InPlacePodVerticalScaling is not currently supported for Windows")
	}
	tCtx := ktesting.Init(t)

	tests := []struct {
		name               string
		featureGateEnabled bool
		pod                *v1.Pod
		expectedAllocated  bool
		expectedLimit      *resource.Quantity
	}{
		{
			name:               "admit memory-backed volume with size limit when gate is enabled",
			featureGateEnabled: true,
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID:       "pod-1",
					Name:      "test-pod-1",
					Namespace: "default",
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "container-1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: resource.MustParse("256Mi"),
								},
							},
						},
					},
					Volumes: []v1.Volume{
						{
							Name: "mem-vol-1",
							VolumeSource: v1.VolumeSource{
								EmptyDir: &v1.EmptyDirVolumeSource{
									Medium:    v1.StorageMediumMemory,
									SizeLimit: resource.NewQuantity(1024*1024*128, resource.BinarySI), // 128Mi
								},
							},
						},
					},
				},
			},
			expectedAllocated: true,
			expectedLimit:     resource.NewQuantity(1024*1024*128, resource.BinarySI),
		},
		{
			name:               "admit memory-backed volume with size limit when gate is disabled",
			featureGateEnabled: false,
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID:       "pod-2",
					Name:      "test-pod-2",
					Namespace: "default",
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "container-1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: resource.MustParse("256Mi"),
								},
							},
						},
					},
					Volumes: []v1.Volume{
						{
							Name: "mem-vol-2",
							VolumeSource: v1.VolumeSource{
								EmptyDir: &v1.EmptyDirVolumeSource{
									Medium:    v1.StorageMediumMemory,
									SizeLimit: resource.NewQuantity(1024*1024*128, resource.BinarySI),
								},
							},
						},
					},
				},
			},
			// The whole spec is stored. The gate only controls whether the limit is applied.
			expectedAllocated: true,
			expectedLimit:     resource.NewQuantity(1024*1024*128, resource.BinarySI),
		},
		{
			name:               "admit volume with medium Default (not Memory) when gate is enabled",
			featureGateEnabled: true,
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID:       "pod-3",
					Name:      "test-pod-3",
					Namespace: "default",
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "container-1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: resource.MustParse("256Mi"),
								},
							},
						},
					},
					Volumes: []v1.Volume{
						{
							Name: "default-vol",
							VolumeSource: v1.VolumeSource{
								EmptyDir: &v1.EmptyDirVolumeSource{
									Medium:    v1.StorageMediumDefault,
									SizeLimit: resource.NewQuantity(1024*1024*128, resource.BinarySI),
								},
							},
						},
					},
				},
			},
			expectedAllocated: true,
			expectedLimit:     resource.NewQuantity(1024*1024*128, resource.BinarySI),
		},
		{
			name:               "admit memory-backed volume with nil size limit when gate is enabled",
			featureGateEnabled: true,
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID:       "pod-4",
					Name:      "test-pod-4",
					Namespace: "default",
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "container-1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: resource.MustParse("256Mi"),
								},
							},
						},
					},
					Volumes: []v1.Volume{
						{
							Name: "mem-vol-nil-limit",
							VolumeSource: v1.VolumeSource{
								EmptyDir: &v1.EmptyDirVolumeSource{
									Medium:    v1.StorageMediumMemory,
									SizeLimit: nil,
								},
							},
						},
					},
				},
			},
			expectedAllocated: true,
			expectedLimit:     nil,
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodVerticalScalingMemoryBackedVolumes, test.featureGateEnabled)

			allocationManager := makeAllocationManager(t, &containertest.FakeRuntime{}, []*v1.Pod{test.pod}, nil)

			// Admit the Pod
			ok, reason, message := allocationManager.AddPod(tCtx, []*v1.Pod{test.pod}, test.pod)
			require.True(t, ok, "admit should succeed: reason=%s, msg=%s", reason, message)

			// Verify state memory has the correct emptyDir allocation
			memoryStore := allocationManager.(*manager).allocated

			var volName string
			if len(test.pod.Spec.Volumes) > 0 {
				volName = test.pod.Spec.Volumes[0].Name
			}
			limit, exists := memoryStore.GetEmptyDirVolumeLimit(test.pod.UID, volName)

			if test.expectedAllocated {
				require.True(t, exists, "emptyDir limit allocation should exist")
				if test.expectedLimit != nil {
					require.NotNil(t, limit)
					assert.True(t, test.expectedLimit.Equal(*limit))
				} else {
					assert.Nil(t, limit)
				}
			} else {
				assert.False(t, exists, "emptyDir limit allocation should not exist")
				assert.Nil(t, limit)
			}
		})
	}
}

func TestAllocationManager_EmptyDirVolumeLimits_UpdatePodFromAllocation(t *testing.T) {
	if goruntime.GOOS == "windows" {
		t.Skip("InPlacePodVerticalScaling is not currently supported for Windows")
	}

	tests := []struct {
		name               string
		featureGateEnabled bool
		pod                *v1.Pod
		checkpointLimit    *resource.Quantity
		expectedUpdated    bool
		expectedLimit      *resource.Quantity
	}{
		{
			name:               "apply checkpoint limit to spec mismatch when gate is enabled",
			featureGateEnabled: true,
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID:       "pod-1",
					Name:      "mismatch-pod-1",
					Namespace: "default",
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "container-1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: resource.MustParse("256Mi"),
								},
							},
						},
					},
					Volumes: []v1.Volume{
						{
							Name: "mem-vol",
							VolumeSource: v1.VolumeSource{
								EmptyDir: &v1.EmptyDirVolumeSource{
									Medium:    v1.StorageMediumMemory,
									SizeLimit: resource.NewQuantity(1024*1024*64, resource.BinarySI), // 64Mi in spec
								},
							},
						},
					},
				},
			},
			checkpointLimit: resource.NewQuantity(1024*1024*128, resource.BinarySI), // 128Mi
			expectedUpdated: true,
			expectedLimit:   resource.NewQuantity(1024*1024*128, resource.BinarySI),
		},
		{
			name:               "spec mismatch with checkpoint limit is pending when gate is disabled",
			featureGateEnabled: false,
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID:       "pod-2",
					Name:      "mismatch-pod-2",
					Namespace: "default",
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "container-1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: resource.MustParse("256Mi"),
								},
							},
						},
					},
					Volumes: []v1.Volume{
						{
							Name: "mem-vol",
							VolumeSource: v1.VolumeSource{
								EmptyDir: &v1.EmptyDirVolumeSource{
									Medium:    v1.StorageMediumMemory,
									SizeLimit: resource.NewQuantity(1024*1024*64, resource.BinarySI), // 64Mi in spec
								},
							},
						},
					},
				},
			},
			checkpointLimit: resource.NewQuantity(1024*1024*128, resource.BinarySI),
			expectedUpdated: true,
			expectedLimit:   resource.NewQuantity(1024*1024*128, resource.BinarySI),
		},
		{
			name:               "spec already matches checkpoint limits when gate is enabled",
			featureGateEnabled: true,
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID:       "pod-3",
					Name:      "mismatch-pod-3",
					Namespace: "default",
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "container-1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: resource.MustParse("256Mi"),
								},
							},
						},
					},
					Volumes: []v1.Volume{
						{
							Name: "mem-vol",
							VolumeSource: v1.VolumeSource{
								EmptyDir: &v1.EmptyDirVolumeSource{
									Medium:    v1.StorageMediumMemory,
									SizeLimit: resource.NewQuantity(1024*1024*128, resource.BinarySI), // 128Mi
								},
							},
						},
					},
				},
			},
			checkpointLimit: resource.NewQuantity(1024*1024*128, resource.BinarySI),
			expectedUpdated: false,
			expectedLimit:   resource.NewQuantity(1024*1024*128, resource.BinarySI),
		},
		{
			name:               "non-memory volume type mismatch when gate is enabled",
			featureGateEnabled: true,
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID:       "pod-4",
					Name:      "mismatch-pod-4",
					Namespace: "default",
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "container-1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: resource.MustParse("256Mi"),
								},
							},
						},
					},
					Volumes: []v1.Volume{
						{
							Name: "default-vol",
							VolumeSource: v1.VolumeSource{
								EmptyDir: &v1.EmptyDirVolumeSource{
									Medium:    v1.StorageMediumDefault,
									SizeLimit: resource.NewQuantity(1024*1024*64, resource.BinarySI), // 64Mi
								},
							},
						},
					},
				},
			},
			checkpointLimit: resource.NewQuantity(1024*1024*128, resource.BinarySI),
			expectedUpdated: false,
			expectedLimit:   resource.NewQuantity(1024*1024*64, resource.BinarySI),
		},
		{
			name:               "remove size limit from spec when checkpoint is nil",
			featureGateEnabled: true,
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID:       "pod-5",
					Name:      "mismatch-pod-5",
					Namespace: "default",
				},
				Spec: v1.PodSpec{
					Volumes: []v1.Volume{
						{
							Name: "mem-vol",
							VolumeSource: v1.VolumeSource{
								EmptyDir: &v1.EmptyDirVolumeSource{
									Medium:    v1.StorageMediumMemory,
									SizeLimit: resource.NewQuantity(1024*1024*64, resource.BinarySI), // 64Mi in spec
								},
							},
						},
					},
				},
			},
			checkpointLimit: nil,
			expectedUpdated: true,
			expectedLimit:   nil,
		},
		{
			name:               "add size limit to spec when spec is nil and checkpoint is non-nil",
			featureGateEnabled: true,
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID:       "pod-6",
					Name:      "mismatch-pod-6",
					Namespace: "default",
				},
				Spec: v1.PodSpec{
					Volumes: []v1.Volume{
						{
							Name: "mem-vol",
							VolumeSource: v1.VolumeSource{
								EmptyDir: &v1.EmptyDirVolumeSource{
									Medium:    v1.StorageMediumMemory,
									SizeLimit: nil, // nil in spec
								},
							},
						},
					},
				},
			},
			checkpointLimit: resource.NewQuantity(1024*1024*128, resource.BinarySI),
			expectedUpdated: true,
			expectedLimit:   resource.NewQuantity(1024*1024*128, resource.BinarySI),
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			logger, _ := ktesting.NewTestContext(t)
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodVerticalScalingMemoryBackedVolumes, test.featureGateEnabled)

			allocationManager := makeAllocationManager(t, &containertest.FakeRuntime{}, []*v1.Pod{test.pod}, nil)

			// Pre-populate the local cache with the pod as it was allocated, with the checkpoint limit
			stored := test.pod.DeepCopy()
			for i := range stored.Spec.Volumes {
				if vol := &stored.Spec.Volumes[i]; vol.Name == "mem-vol" {
					vol.EmptyDir.SizeLimit = test.checkpointLimit
				}
			}
			require.NoError(t, allocationManager.(*manager).allocated.SetPod(logger, stored))

			// Actuate UpdatePodFromAllocation and check outcomes
			allocatedPod, updated := allocationManager.UpdatePodFromAllocation(test.pod)
			require.Equal(t, test.expectedUpdated, updated)
			if test.expectedUpdated {
				assert.NotSame(t, test.pod, allocatedPod, "when an update is pending, the result is a copy")
			} else {
				assert.Same(t, test.pod, allocatedPod, "when no update is pending, the pod is returned as-is")
			}

			if len(allocatedPod.Spec.Volumes) > 0 {
				vol := allocatedPod.Spec.Volumes[0]
				if vol.EmptyDir.SizeLimit != nil {
					assert.True(t, test.expectedLimit.Equal(*vol.EmptyDir.SizeLimit))
				} else {
					assert.Nil(t, test.expectedLimit)
				}
			}
		})
	}
}

func TestAllocationManager_EmptyDirVolumeLimits_RetryPendingResizes(t *testing.T) {
	if goruntime.GOOS == "windows" {
		t.Skip("InPlacePodVerticalScaling is not currently supported for Windows")
	}
	logger, tCtx := ktesting.NewTestContext(t)

	tests := []struct {
		name                     string
		isGateEnabled            bool
		pod                      *v1.Pod
		targetPod                *v1.Pod
		expectResizeAllocated    bool
		expectedAllocatedLimit   *resource.Quantity
		expectedResizeConditions []*v1.PodCondition
	}{
		{
			name:          "successfully scale up emptyDir limit when gate is enabled",
			isGateEnabled: true,
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID:        "pod-1",
					Name:       "resize-pod-1",
					Namespace:  "default",
					Generation: 1,
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "container-1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: resource.MustParse("256Mi"),
								},
							},
						},
					},
					Volumes: []v1.Volume{
						{
							Name: "mem-vol",
							VolumeSource: v1.VolumeSource{
								EmptyDir: &v1.EmptyDirVolumeSource{
									Medium:    v1.StorageMediumMemory,
									SizeLimit: resource.NewQuantity(1024*1024*128, resource.BinarySI), // 128Mi
								},
							},
						},
					},
				},
			},
			targetPod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID:        "pod-1",
					Name:       "resize-pod-1",
					Namespace:  "default",
					Generation: 2,
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "container-1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: resource.MustParse("256Mi"),
								},
							},
						},
					},
					Volumes: []v1.Volume{
						{
							Name: "mem-vol",
							VolumeSource: v1.VolumeSource{
								EmptyDir: &v1.EmptyDirVolumeSource{
									Medium:    v1.StorageMediumMemory,
									SizeLimit: resource.NewQuantity(1024*1024*256, resource.BinarySI), // Scaled to 256Mi
								},
							},
						},
					},
				},
			},
			expectResizeAllocated:  true,
			expectedAllocatedLimit: resource.NewQuantity(1024*1024*256, resource.BinarySI),
			expectedResizeConditions: []*v1.PodCondition{
				{
					Type:               v1.PodResizeInProgress,
					Status:             "True",
					ObservedGeneration: 2,
				},
			},
		},
		{
			name:          "successfully scale down emptyDir limit when gate is enabled",
			isGateEnabled: true,
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID:        "pod-2",
					Name:       "resize-pod-2",
					Namespace:  "default",
					Generation: 1,
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "container-1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: resource.MustParse("256Mi"),
								},
							},
						},
					},
					Volumes: []v1.Volume{
						{
							Name: "mem-vol",
							VolumeSource: v1.VolumeSource{
								EmptyDir: &v1.EmptyDirVolumeSource{
									Medium:    v1.StorageMediumMemory,
									SizeLimit: resource.NewQuantity(1024*1024*128, resource.BinarySI),
								},
							},
						},
					},
				},
			},
			targetPod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID:        "pod-2",
					Name:       "resize-pod-2",
					Namespace:  "default",
					Generation: 2,
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "container-1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: resource.MustParse("256Mi"),
								},
							},
						},
					},
					Volumes: []v1.Volume{
						{
							Name: "mem-vol",
							VolumeSource: v1.VolumeSource{
								EmptyDir: &v1.EmptyDirVolumeSource{
									Medium:    v1.StorageMediumMemory,
									SizeLimit: resource.NewQuantity(1024*1024*64, resource.BinarySI), // Scaled down to 64Mi
								},
							},
						},
					},
				},
			},
			expectResizeAllocated:  true,
			expectedAllocatedLimit: resource.NewQuantity(1024*1024*64, resource.BinarySI),
			expectedResizeConditions: []*v1.PodCondition{
				{
					Type:               v1.PodResizeInProgress,
					Status:             "True",
					ObservedGeneration: 2,
				},
			},
		},
		{
			name:          "resize request is infeasible when gate is disabled",
			isGateEnabled: false,
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID:        "pod-3",
					Name:       "resize-pod-3",
					Namespace:  "default",
					Generation: 1,
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "container-1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: resource.MustParse("256Mi"),
								},
							},
						},
					},
					Volumes: []v1.Volume{
						{
							Name: "mem-vol",
							VolumeSource: v1.VolumeSource{
								EmptyDir: &v1.EmptyDirVolumeSource{
									Medium:    v1.StorageMediumMemory,
									SizeLimit: resource.NewQuantity(1024*1024*128, resource.BinarySI),
								},
							},
						},
					},
				},
			},
			targetPod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID:        "pod-3",
					Name:       "resize-pod-3",
					Namespace:  "default",
					Generation: 2,
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "container-1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: resource.MustParse("256Mi"),
								},
							},
						},
					},
					Volumes: []v1.Volume{
						{
							Name: "mem-vol",
							VolumeSource: v1.VolumeSource{
								EmptyDir: &v1.EmptyDirVolumeSource{
									Medium:    v1.StorageMediumMemory,
									SizeLimit: resource.NewQuantity(1024*1024*256, resource.BinarySI),
								},
							},
						},
					},
				},
			},
			expectResizeAllocated:  false,
			expectedAllocatedLimit: resource.NewQuantity(1024*1024*128, resource.BinarySI), // Stays at 128Mi
			expectedResizeConditions: []*v1.PodCondition{
				{
					Type:               v1.PodResizePending,
					Status:             "True",
					Reason:             "Infeasible",
					Message:            "Memory-backed emptyDir volume resize is disabled",
					ObservedGeneration: 2,
				},
			},
		},
		{
			name:          "no-op resize request (target limit same as current allocation)",
			isGateEnabled: true,
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID:        "pod-4",
					Name:       "resize-pod-4",
					Namespace:  "default",
					Generation: 1,
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "container-1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: resource.MustParse("256Mi"),
								},
							},
						},
					},
					Volumes: []v1.Volume{
						{
							Name: "mem-vol",
							VolumeSource: v1.VolumeSource{
								EmptyDir: &v1.EmptyDirVolumeSource{
									Medium:    v1.StorageMediumMemory,
									SizeLimit: resource.NewQuantity(1024*1024*128, resource.BinarySI),
								},
							},
						},
					},
				},
			},
			targetPod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID:        "pod-4",
					Name:       "resize-pod-4",
					Namespace:  "default",
					Generation: 2,
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "container-1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: resource.MustParse("256Mi"),
								},
							},
						},
					},
					Volumes: []v1.Volume{
						{
							Name: "mem-vol",
							VolumeSource: v1.VolumeSource{
								EmptyDir: &v1.EmptyDirVolumeSource{
									Medium:    v1.StorageMediumMemory,
									SizeLimit: resource.NewQuantity(1024*1024*128, resource.BinarySI),
								},
							},
						},
					},
				},
			},
			expectResizeAllocated:    false,
			expectedAllocatedLimit:   resource.NewQuantity(1024*1024*128, resource.BinarySI),
			expectedResizeConditions: nil,
		},
		{
			name:          "scale up emptyDir limit combined with out-of-resources CPU resize (expect Deferred)",
			isGateEnabled: true,
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID:        "pod-5",
					Name:       "resize-pod-5",
					Namespace:  "default",
					Generation: 1,
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "container-1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("1"), // 1 CPU
									v1.ResourceMemory: resource.MustParse("256Mi"),
								},
							},
						},
					},
					Volumes: []v1.Volume{
						{
							Name: "mem-vol",
							VolumeSource: v1.VolumeSource{
								EmptyDir: &v1.EmptyDirVolumeSource{
									Medium:    v1.StorageMediumMemory,
									SizeLimit: resource.NewQuantity(1024*1024*128, resource.BinarySI), // 128Mi
								},
							},
						},
					},
				},
			},
			targetPod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID:        "pod-5",
					Name:       "resize-pod-5",
					Namespace:  "default",
					Generation: 2,
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "container-1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("5"), // 5 CPU: exceeds Node Allocatable CPU 4!
									v1.ResourceMemory: resource.MustParse("256Mi"),
								},
							},
						},
					},
					Volumes: []v1.Volume{
						{
							Name: "mem-vol",
							VolumeSource: v1.VolumeSource{
								EmptyDir: &v1.EmptyDirVolumeSource{
									Medium:    v1.StorageMediumMemory,
									SizeLimit: resource.NewQuantity(1024*1024*256, resource.BinarySI), // 256Mi target
								},
							},
						},
					},
				},
			},
			expectResizeAllocated:  false,
			expectedAllocatedLimit: resource.NewQuantity(1024*1024*128, resource.BinarySI), // Stays at 128Mi
			expectedResizeConditions: []*v1.PodCondition{
				{
					Type:               v1.PodResizePending,
					Status:             "True",
					Reason:             "Deferred",
					Message:            "cpu",
					ObservedGeneration: 2,
				},
			},
		},
		{
			name:          "successfully remove emptyDir limit when gate is enabled",
			isGateEnabled: true,
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID:        "pod-6",
					Name:       "resize-pod-6",
					Namespace:  "default",
					Generation: 1,
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "container-1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: resource.MustParse("256Mi"),
								},
							},
						},
					},
					Volumes: []v1.Volume{
						{
							Name: "mem-vol",
							VolumeSource: v1.VolumeSource{
								EmptyDir: &v1.EmptyDirVolumeSource{
									Medium:    v1.StorageMediumMemory,
									SizeLimit: resource.NewQuantity(1024*1024*128, resource.BinarySI), // 128Mi initial
								},
							},
						},
					},
				},
			},
			targetPod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID:        "pod-6",
					Name:       "resize-pod-6",
					Namespace:  "default",
					Generation: 2,
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "container-1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: resource.MustParse("256Mi"),
								},
							},
						},
					},
					Volumes: []v1.Volume{
						{
							Name: "mem-vol",
							VolumeSource: v1.VolumeSource{
								EmptyDir: &v1.EmptyDirVolumeSource{
									Medium:    v1.StorageMediumMemory,
									SizeLimit: nil, // Removed sizeLimit
								},
							},
						},
					},
				},
			},
			expectResizeAllocated:  true,
			expectedAllocatedLimit: nil,
			expectedResizeConditions: []*v1.PodCondition{
				{
					Type:               v1.PodResizeInProgress,
					Status:             "True",
					ObservedGeneration: 2,
				},
			},
		},
		{
			name:          "successfully add emptyDir limit when gate is enabled",
			isGateEnabled: true,
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID:        "pod-7",
					Name:       "resize-pod-7",
					Namespace:  "default",
					Generation: 1,
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "container-1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: resource.MustParse("256Mi"),
								},
							},
						},
					},
					Volumes: []v1.Volume{
						{
							Name: "mem-vol",
							VolumeSource: v1.VolumeSource{
								EmptyDir: &v1.EmptyDirVolumeSource{
									Medium:    v1.StorageMediumMemory,
									SizeLimit: nil, // Uncapped initial
								},
							},
						},
					},
				},
			},
			targetPod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID:        "pod-7",
					Name:       "resize-pod-7",
					Namespace:  "default",
					Generation: 2,
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "container-1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: resource.MustParse("256Mi"),
								},
							},
						},
					},
					Volumes: []v1.Volume{
						{
							Name: "mem-vol",
							VolumeSource: v1.VolumeSource{
								EmptyDir: &v1.EmptyDirVolumeSource{
									Medium:    v1.StorageMediumMemory,
									SizeLimit: resource.NewQuantity(1024*1024*256, resource.BinarySI), // Added 256Mi
								},
							},
						},
					},
				},
			},
			expectResizeAllocated:  true,
			expectedAllocatedLimit: resource.NewQuantity(1024*1024*256, resource.BinarySI),
			expectedResizeConditions: []*v1.PodCondition{
				{
					Type:               v1.PodResizeInProgress,
					Status:             "True",
					ObservedGeneration: 2,
				},
			},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodVerticalScalingMemoryBackedVolumes, test.isGateEnabled)

			allocationManager := makeAllocationManager(t, &containertest.FakeRuntime{}, []*v1.Pod{test.pod}, nil)

			// Set the initial checkpoints
			err := allocationManager.SetAllocatedPod(logger, test.pod)
			require.NoError(t, err)

			// Setup getPodByUID mock to return targetPod
			allocationManager.(*manager).podProvider.(*fakePodProvider).getPodByUID = func(uid types.UID) (*v1.Pod, bool) {
				if uid == test.pod.UID {
					return test.targetPod, true
				}
				return nil, false
			}

			// Actuate
			_, resizeAllocated, err := allocationManager.(*manager).handlePendingAllocation(tCtx, test.targetPod)
			require.NoError(t, err)
			assert.Equal(t, test.expectResizeAllocated, resizeAllocated)

			// Verify the final checkpoint allocation
			limit, exists := allocationManager.(*manager).allocated.GetEmptyDirVolumeLimit(test.pod.UID, "mem-vol")

			require.True(t, exists)
			if test.expectedAllocatedLimit != nil {
				require.NotNil(t, limit)
				assert.True(t, test.expectedAllocatedLimit.Equal(*limit))
			} else {
				assert.Nil(t, limit)
			}

			// Verify status manager conditions
			actualConditions := allocationManager.(*manager).statusManager.GetPodResizeConditions(test.pod.UID)
			verifyResizeConditions(t, test.expectedResizeConditions, actualConditions)
		})
	}
}

type fakePodProvider struct {
	pods        []*v1.Pod
	getPodByUID func(types.UID) (*v1.Pod, bool)
	// terminating is returned by IsPodTerminatingOrTerminal for every pod.
	terminating bool
	syncPodNow  func(context.Context, *v1.Pod)
}

var _ PodProvider = &fakePodProvider{}

func (f *fakePodProvider) GetActivePods() []*v1.Pod {
	return f.pods
}

func (f *fakePodProvider) GetPodByUID(uid types.UID) (*v1.Pod, bool) {
	if f.getPodByUID != nil {
		return f.getPodByUID(uid)
	}
	for _, p := range f.pods {
		if p.UID == uid {
			return p, true
		}
	}
	return nil, false
}

func (f *fakePodProvider) IsPodTerminatingOrTerminal(*v1.Pod) bool {
	return f.terminating
}

func (f *fakePodProvider) SyncPodNow(ctx context.Context, pod *v1.Pod) {
	if f.syncPodNow != nil {
		f.syncPodNow(ctx, pod)
		return
	}
	// For testing, mark the pod as having a pod sync triggered in an annotation.
	if pod.Annotations == nil {
		pod.Annotations = make(map[string]string)
	}
	pod.Annotations["pod-sync-triggered"] = "true"
}

func makeAllocationManager(t *testing.T, runtime *containertest.FakeRuntime, allocatedPods []*v1.Pod, nodeConfig *cm.NodeConfig) Manager {
	t.Helper()
	logger, _ := ktesting.NewTestContext(t)
	statusManager := status.NewManager(&fake.Clientset{}, kubepod.NewBasicPodManager(), &statustest.FakePodDeletionSafetyProvider{}, kubeletutil.NewPodStartupLatencyTracker())
	var containerManager *cm.FakeContainerManager
	if nodeConfig == nil {
		containerManager = cm.NewFakeContainerManager(logger)
	} else {
		containerManager = cm.NewFakeContainerManagerWithNodeConfig(*nodeConfig)
	}
	allocationManager := NewInMemoryManager(
		logger,
		statusManager,
		&fakePodProvider{pods: allocatedPods},
		config.NewSourcesReady(func(_ sets.Set[string]) bool { return true }),
		record.NewFakeRecorder(20),
	)

	getNode := func(context.Context, bool) (*v1.Node, error) {
		return &v1.Node{
			Status: v1.NodeStatus{
				Capacity: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("8"),
					v1.ResourceMemory: resource.MustParse("8Gi"),
				},
				Allocatable: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("4"),
					v1.ResourceMemory: resource.MustParse("4Gi"),
					v1.ResourcePods:   *resource.NewQuantity(40, resource.DecimalSI),
				},
			},
		}, nil
	}

	predicateHandler := lifecycle.NewPredicateAdmitHandler(getNode, lifecycle.NewAdmissionFailureHandlerStub(), containerManager.UpdatePluginResources)
	resizeHandler := NewPodResizesAdmitHandler(containerManager, containerManager, runtime, allocationManager)
	allocationManager.AddPodAdmitHandlers(lifecycle.PodAdmitHandlers{resizeHandler, predicateHandler})
	return allocationManager
}

func setContainerStatus(podStatus *kubecontainer.PodStatus, c *v1.Container, idx int) {
	podStatus.ContainerStatuses[idx] = &kubecontainer.Status{
		Name:  c.Name,
		State: kubecontainer.ContainerStateRunning,
		Resources: &kubecontainer.ContainerResources{
			CPURequest:  c.Resources.Requests.Cpu(),
			CPULimit:    c.Resources.Limits.Cpu(),
			MemoryLimit: c.Resources.Limits.Memory(),
		},
	}
}

func verifyResizeConditions(t *testing.T, expected, actual []*v1.PodCondition) {
	t.Helper()
	if !assert.Len(t, actual, len(expected), "different number of resize conditions") {
		return
	}
	for i := range actual {
		// Ignore probe time and last transition time during comparison.
		actual[i].LastProbeTime = metav1.Time{}
		actual[i].LastTransitionTime = metav1.Time{}

		// Message is a substring assertion, since it can change slightly.
		if expected[i].Message != "" {
			assert.Contains(t, actual[i].Message, expected[i].Message)
		} else {
			assert.Empty(t, actual[i].Message)
		}
		actual[i].Message = expected[i].Message
	}
	assert.Equal(t, expected, actual)
}

// TestNonAllocatedPodsExcludedFromCapacity_Resize verifies that a pending pod
// without an allocation does not block resize of an already-running pod.
func TestNonAllocatedPodsExcludedFromCapacity_Resize(t *testing.T) {
	tCtx := ktesting.Init(t)
	allocationManager, runningPod, pendingPod, logger := setupNonAllocatedCapacityTest(t)

	cpu1500m := resource.MustParse("1500m")
	mem1000M := resource.MustParse("1Gi")

	resizedPod := runningPod.DeepCopy()
	resizedPod.Spec.Containers[0].Resources.Requests = v1.ResourceList{v1.ResourceCPU: cpu1500m, v1.ResourceMemory: mem1000M}

	allocationManager.(*manager).podProvider.(*fakePodProvider).getPodByUID = func(uid types.UID) (*v1.Pod, bool) {
		if uid == runningPod.UID {
			return resizedPod, true
		}
		if uid == pendingPod.UID {
			return pendingPod, true
		}
		return nil, false
	}

	allocationManager.PushPendingAllocation(logger, runningPod.UID)
	allocationManager.RetryPendingAllocations(tCtx, TriggerReasonPodUpdated)

	// If pendingPod was incorrectly included in capacity calculations, this
	// resize would be deferred (1500m + 10000m > 4000m allocatable).
	resizeStatus := allocationManager.(*manager).statusManager.GetPodResizeConditions(runningPod.UID)
	require.Len(t, resizeStatus, 1)
	assert.Equal(t, v1.PodResizeInProgress, resizeStatus[0].Type)
	assert.Equal(t, v1.ConditionTrue, resizeStatus[0].Status)

	alloc, found := allocationManager.GetContainerResourceAllocation(runningPod.UID, "c1")
	require.True(t, found)
	assert.Equal(t, cpu1500m, *alloc.Requests.Cpu())

	_, foundPending := allocationManager.GetContainerResourceAllocation(pendingPod.UID, "c1")
	assert.False(t, foundPending)
}

// TestNonAllocatedPodsExcludedFromCapacity_AddPod verifies that a pending pod
// without an allocation does not block admission of a new pod.
func TestNonAllocatedPodsExcludedFromCapacity_AddPod(t *testing.T) {
	tCtx := ktesting.Init(t)
	allocationManager, runningPod, pendingPod, _ := setupNonAllocatedCapacityTest(t)

	cpu500m := resource.MustParse("500m")
	mem1000M := resource.MustParse("1Gi")

	newPod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			UID:       "new-pod",
			Name:      "new-pod",
			Namespace: "default",
		},
		Spec: v1.PodSpec{
			Containers: []v1.Container{
				{
					Name:  "c1",
					Image: "test-image",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: cpu500m, v1.ResourceMemory: mem1000M},
					},
				},
			},
		},
		Status: v1.PodStatus{
			Phase: v1.PodPending,
		},
	}

	// If pendingPod was incorrectly included in capacity calculations,
	// AddPod would fail (500m + 1000m + 10000m > 4000m allocatable).
	ok, reason, message := allocationManager.AddPod(tCtx, []*v1.Pod{runningPod, pendingPod}, newPod)
	assert.True(t, ok, "AddPod should succeed: reason=%s message=%s", reason, message)

	newAlloc, found := allocationManager.GetContainerResourceAllocation(newPod.UID, "c1")
	require.True(t, found)
	assert.Equal(t, cpu500m, *newAlloc.Requests.Cpu())

	_, foundPending := allocationManager.GetContainerResourceAllocation(pendingPod.UID, "c1")
	assert.False(t, foundPending)
}

// setupNonAllocatedCapacityTest creates a common test environment with:
//   - A running pod allocated 1000m CPU and 1Gi memory
//   - A pending pod requesting resources way beyond node capacity (not allocated)
//   - An allocation manager with 4 CPU and 4Gi memory allocatable
//
// This setup is used to verify that the non-allocated pending pod is excluded
// from capacity calculations and doesn't block legitimate operations.
func setupNonAllocatedCapacityTest(t *testing.T) (Manager, *v1.Pod, *v1.Pod, klog.Logger) {
	t.Helper()
	if goruntime.GOOS == "windows" {
		t.Skip("InPlacePodVerticalScaling is not currently supported for Windows")
	}
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.NodeDeclaredFeatures, true)
	logger, _ := ktesting.NewTestContext(t)

	cpu1000m := resource.MustParse("1")
	cpu10000m := resource.MustParse("10")
	mem1000M := resource.MustParse("1Gi")
	mem10000M := resource.MustParse("10Gi")

	runningPod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			UID:       "running-pod",
			Name:      "running-pod",
			Namespace: "default",
		},
		Spec: v1.PodSpec{
			Containers: []v1.Container{
				{
					Name:  "c1",
					Image: "test-image",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
					},
				},
			},
		},
		Status: v1.PodStatus{
			Phase: v1.PodRunning,
			ContainerStatuses: []v1.ContainerStatus{
				{
					Name:               "c1",
					AllocatedResources: v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
					Resources:          &v1.ResourceRequirements{},
				},
			},
		},
	}

	pendingPod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			UID:       "pending-pod",
			Name:      "pending-pod",
			Namespace: "default",
		},
		Spec: v1.PodSpec{
			Containers: []v1.Container{
				{
					Name:  "c1",
					Image: "test-image",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: cpu10000m, v1.ResourceMemory: mem10000M},
					},
				},
			},
		},
		Status: v1.PodStatus{
			Phase: v1.PodPending,
		},
	}

	podStatus := &kubecontainer.PodStatus{
		ID:        runningPod.UID,
		Name:      runningPod.Name,
		Namespace: runningPod.Namespace,
	}
	podStatus.ContainerStatuses = make([]*kubecontainer.Status, len(runningPod.Spec.Containers))
	for i, c := range runningPod.Spec.Containers {
		setContainerStatus(podStatus, &c, i)
	}

	allocationManager := makeAllocationManager(t, &containertest.FakeRuntime{PodStatus: *podStatus}, []*v1.Pod{runningPod, pendingPod}, nil)
	require.NoError(t, allocationManager.SetAllocatedPod(logger, runningPod))
	t.Cleanup(func() {
		allocationManager.RemovePod(logger, runningPod.UID)
		allocationManager.RemovePod(logger, pendingPod.UID)
	})

	return allocationManager, runningPod, pendingPod, logger
}

func TestRetryPendingResizesTerminatingPods(t *testing.T) {
	if goruntime.GOOS == "windows" {
		t.Skip("InPlacePodVerticalScaling is not currently supported for Windows")
	}

	cpu100m := resource.MustParse("100m")
	cpu200m := resource.MustParse("200m")
	mem100Mi := resource.MustParse("100Mi")

	tests := []struct {
		name                 string
		terminating          bool
		hadDeferredCondition bool
		expectAllocatedCPU   resource.Quantity
		expectInProgress     bool
		expectSyncTriggered  bool
	}{
		{
			name:                 "running pod allocates pending resize",
			hadDeferredCondition: true,
			expectAllocatedCPU:   cpu200m,
			expectInProgress:     true,
			expectSyncTriggered:  true,
		},
		{
			name:                 "terminating pod with pending condition clears it and halts allocation",
			terminating:          true,
			hadDeferredCondition: true,
			expectAllocatedCPU:   cpu100m,
			expectInProgress:     false,
			expectSyncTriggered:  true,
		},
		{
			name:                 "terminating pod without pending condition drops resize without sync",
			terminating:          true,
			hadDeferredCondition: false,
			expectAllocatedCPU:   cpu100m,
			expectInProgress:     false,
			expectSyncTriggered:  false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			logger, tCtx := ktesting.NewTestContext(t)

			allocatedPod := &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID:        "pod-1",
					Name:       "pod-1",
					Namespace:  "default",
					Generation: 1,
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{{
						Name:  "c1",
						Image: "test-image",
						Resources: v1.ResourceRequirements{
							Requests: v1.ResourceList{v1.ResourceCPU: cpu100m, v1.ResourceMemory: mem100Mi},
						},
					}},
				},
				Status: v1.PodStatus{
					Phase: v1.PodRunning,
				},
			}

			podStatus := kubecontainer.PodStatus{
				ID:        allocatedPod.UID,
				Name:      allocatedPod.Name,
				Namespace: allocatedPod.Namespace,
				ContainerStatuses: []*kubecontainer.Status{{
					Name:  "c1",
					State: kubecontainer.ContainerStateRunning,
					Resources: &kubecontainer.ContainerResources{
						CPURequest:    &cpu100m,
						MemoryRequest: &mem100Mi,
					},
				}},
			}

			resizedPod := allocatedPod.DeepCopy()
			resizedPod.Generation = 2
			resizedPod.Spec.Containers[0].Resources.Requests[v1.ResourceCPU] = cpu200m

			allocationManager := makeAllocationManager(t, &containertest.FakeRuntime{PodStatus: podStatus}, []*v1.Pod{resizedPod}, nil)
			require.NoError(t, allocationManager.SetAllocatedPod(logger, allocatedPod))
			t.Cleanup(func() {
				allocationManager.RemovePod(logger, allocatedPod.UID)
			})

			am := allocationManager.(*manager)

			if tc.hadDeferredCondition {
				am.statusManager.SetPodResizePendingCondition(resizedPod.UID, v1.PodReasonDeferred, "deferred", resizedPod.Generation)
			}

			allocationManager.PushPendingAllocation(logger, resizedPod.UID)
			require.True(t, allocationManager.HasPendingAllocations())

			am.podProvider.(*fakePodProvider).terminating = tc.terminating
			allocationManager.RetryPendingAllocations(tCtx, TriggerReasonPodUpdated)

			assert.False(t, allocationManager.HasPendingAllocations(), "pending resize queue should be drained")

			alloc, found := allocationManager.GetContainerResourceAllocation(resizedPod.UID, "c1")
			require.True(t, found)
			assert.True(t, tc.expectAllocatedCPU.Equal(*alloc.Requests.Cpu()), "expected allocated CPU %s, got %s", tc.expectAllocatedCPU.String(), alloc.Requests.Cpu().String())

			conditions := am.statusManager.GetPodResizeConditions(resizedPod.UID)
			if tc.expectInProgress {
				require.Len(t, conditions, 1)
				assert.Equal(t, v1.PodResizeInProgress, conditions[0].Type)
			} else {
				assert.Empty(t, conditions)
			}

			assert.Equal(t, tc.expectSyncTriggered, resizedPod.Annotations["pod-sync-triggered"] == "true")
		})
	}
}

func TestIsMemoryBackedVolumeResizeRequested(t *testing.T) {
	tests := []struct {
		name            string
		allocatedLimit  *resource.Quantity
		desiredLimit    *resource.Quantity
		medium          v1.StorageMedium
		allocatedMedium *v1.StorageMedium
		expectedResult  bool
	}{
		{
			name:           "both limits nil (uncapped, no change)",
			allocatedLimit: nil,
			desiredLimit:   nil,
			medium:         v1.StorageMediumMemory,
			expectedResult: false,
		},
		{
			name:           "allocated nil, desired 0 (both uncapped, no change)",
			allocatedLimit: nil,
			desiredLimit:   resource.NewQuantity(0, resource.BinarySI),
			medium:         v1.StorageMediumMemory,
			expectedResult: false,
		},
		{
			name:           "allocated 0, desired nil (both uncapped, no change)",
			allocatedLimit: resource.NewQuantity(0, resource.BinarySI),
			desiredLimit:   nil,
			medium:         v1.StorageMediumMemory,
			expectedResult: false,
		},
		{
			name:           "both limits 0 (both uncapped, no change)",
			allocatedLimit: resource.NewQuantity(0, resource.BinarySI),
			desiredLimit:   resource.NewQuantity(0, resource.BinarySI),
			medium:         v1.StorageMediumMemory,
			expectedResult: false,
		},
		{
			name:           "equal non-zero limits (no change)",
			allocatedLimit: resource.NewQuantity(100*1024*1024, resource.BinarySI),
			desiredLimit:   resource.NewQuantity(100*1024*1024, resource.BinarySI),
			medium:         v1.StorageMediumMemory,
			expectedResult: false,
		},
		{
			name:           "limit changed from 100Mi to 200Mi",
			allocatedLimit: resource.NewQuantity(100*1024*1024, resource.BinarySI),
			desiredLimit:   resource.NewQuantity(200*1024*1024, resource.BinarySI),
			medium:         v1.StorageMediumMemory,
			expectedResult: true,
		},
		{
			name:           "limit removed (100Mi to nil)",
			allocatedLimit: resource.NewQuantity(100*1024*1024, resource.BinarySI),
			desiredLimit:   nil,
			medium:         v1.StorageMediumMemory,
			expectedResult: true,
		},
		{
			name:           "limit removed (100Mi to 0)",
			allocatedLimit: resource.NewQuantity(100*1024*1024, resource.BinarySI),
			desiredLimit:   resource.NewQuantity(0, resource.BinarySI),
			medium:         v1.StorageMediumMemory,
			expectedResult: true,
		},
		{
			name:           "limit added (nil to 100Mi)",
			allocatedLimit: nil,
			desiredLimit:   resource.NewQuantity(100*1024*1024, resource.BinarySI),
			medium:         v1.StorageMediumMemory,
			expectedResult: true,
		},
		{
			name:           "limit added (0 to 100Mi)",
			allocatedLimit: resource.NewQuantity(0, resource.BinarySI),
			desiredLimit:   resource.NewQuantity(100*1024*1024, resource.BinarySI),
			medium:         v1.StorageMediumMemory,
			expectedResult: true,
		},
		{
			name:           "non-memory volume ignored even if limits differ",
			allocatedLimit: resource.NewQuantity(100*1024*1024, resource.BinarySI),
			desiredLimit:   resource.NewQuantity(200*1024*1024, resource.BinarySI),
			medium:         v1.StorageMediumDefault,
			expectedResult: false,
		},
		{
			name:            "volume medium changed from memory to default is ignored",
			allocatedLimit:  resource.NewQuantity(100*1024*1024, resource.BinarySI),
			desiredLimit:    resource.NewQuantity(100*1024*1024, resource.BinarySI),
			medium:          v1.StorageMediumDefault,
			allocatedMedium: new(v1.StorageMediumMemory),
			expectedResult:  false,
		},
		{
			name:            "volume medium changed from default to memory is ignored",
			allocatedLimit:  resource.NewQuantity(100*1024*1024, resource.BinarySI),
			desiredLimit:    resource.NewQuantity(100*1024*1024, resource.BinarySI),
			medium:          v1.StorageMediumMemory,
			allocatedMedium: new(v1.StorageMediumDefault),
			expectedResult:  false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			allocMed := tt.medium
			if tt.allocatedMedium != nil {
				allocMed = *tt.allocatedMedium
			}
			allocatedPod := &v1.Pod{
				Spec: v1.PodSpec{
					Volumes: []v1.Volume{
						{
							Name: "vol-1",
							VolumeSource: v1.VolumeSource{
								EmptyDir: &v1.EmptyDirVolumeSource{
									Medium:    allocMed,
									SizeLimit: tt.allocatedLimit,
								},
							},
						},
					},
				},
			}
			desiredPod := &v1.Pod{
				Spec: v1.PodSpec{
					Volumes: []v1.Volume{
						{
							Name: "vol-1",
							VolumeSource: v1.VolumeSource{
								EmptyDir: &v1.EmptyDirVolumeSource{
									Medium:    tt.medium,
									SizeLimit: tt.desiredLimit,
								},
							},
						},
					},
				},
			}

			result := IsMemoryBackedVolumeResizeRequested(desiredPod, allocatedPod)
			assert.Equal(t, tt.expectedResult, result)
		})
	}
}

type recordingAdmitHandler struct {
	recorded []*lifecycle.PodAdmitAttributes
}

func (h *recordingAdmitHandler) Admit(_ context.Context, attrs *lifecycle.PodAdmitAttributes) lifecycle.PodAdmitResult {
	h.recorded = append(h.recorded, attrs)
	return lifecycle.PodAdmitResult{Admit: true}
}

func TestAllocationManagerPopulatesPodUpdate(t *testing.T) {
	if goruntime.GOOS == "windows" {
		t.Skip("InPlacePodVerticalScaling is not currently supported for Windows")
	}
	logger, tCtx := ktesting.NewTestContext(t)

	cpu100m := resource.MustParse("100m")
	cpu200m := resource.MustParse("200m")
	mem100Mi := resource.MustParse("100Mi")

	pod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			UID:        "pod-update-attrs",
			Name:       "pod-update-attrs",
			Namespace:  "default",
			Generation: 1,
		},
		Spec: v1.PodSpec{
			Containers: []v1.Container{{
				Name:  "c1",
				Image: "image:v1",
				Resources: v1.ResourceRequirements{
					Requests: v1.ResourceList{v1.ResourceCPU: cpu100m, v1.ResourceMemory: mem100Mi},
				},
			}},
		},
		Status: v1.PodStatus{
			Phase: v1.PodRunning,
		},
	}

	allocationManager := makeAllocationManager(t, &containertest.FakeRuntime{}, []*v1.Pod{pod}, nil)
	recorder := &recordingAdmitHandler{}
	allocationManager.AddPodAdmitHandlers(lifecycle.PodAdmitHandlers{recorder})

	// 1. AddPod should pass Operation == AddOperation and Update == nil.
	ok, _, _ := allocationManager.AddPod(tCtx, []*v1.Pod{}, pod)
	require.True(t, ok)
	require.Len(t, recorder.recorded, 1)
	assert.Equal(t, lifecycle.AddOperation, recorder.recorded[0].Operation)
	assert.Nil(t, recorder.recorded[0].Update)

	// 2. Non-resize pending allocation should pass Operation == UpdateOperation, AllocatedPod, and Resize == false.
	recorder.recorded = nil
	nonResizePod := pod.DeepCopy()
	nonResizePod.Generation = 2
	nonResizePod.Spec.Containers[0].Command = []string{"new-cmd"}
	allocationManager.(*manager).podProvider.(*fakePodProvider).getPodByUID = func(uid types.UID) (*v1.Pod, bool) {
		return nonResizePod, true
	}
	allocationManager.PushPendingAllocation(logger, pod.UID)
	allocationManager.RetryPendingAllocations(tCtx, TriggerReasonPodUpdated)
	require.Len(t, recorder.recorded, 1)
	assert.Equal(t, lifecycle.UpdateOperation, recorder.recorded[0].Operation)
	require.NotNil(t, recorder.recorded[0].Update)
	assert.False(t, recorder.recorded[0].Update.Resize)
	require.NotNil(t, recorder.recorded[0].Update.AllocatedPod)
	assert.Empty(t, recorder.recorded[0].Update.AllocatedPod.Spec.Containers[0].Command)

	// 3. Resize pending allocation should pass Operation == UpdateOperation, AllocatedPod, and Resize == true.
	recorder.recorded = nil
	resizePod := nonResizePod.DeepCopy()
	resizePod.Generation = 3
	resizePod.Spec.Containers[0].Resources.Requests[v1.ResourceCPU] = cpu200m
	allocationManager.(*manager).podProvider.(*fakePodProvider).getPodByUID = func(uid types.UID) (*v1.Pod, bool) {
		return resizePod, true
	}
	allocationManager.PushPendingAllocation(logger, pod.UID)
	allocationManager.RetryPendingAllocations(tCtx, TriggerReasonPodUpdated)
	require.Len(t, recorder.recorded, 1)
	assert.Equal(t, lifecycle.UpdateOperation, recorder.recorded[0].Operation)
	require.NotNil(t, recorder.recorded[0].Update)
	assert.True(t, recorder.recorded[0].Update.Resize)
	require.NotNil(t, recorder.recorded[0].Update.AllocatedPod)
	assert.True(t, cpu100m.Equal(*recorder.recorded[0].Update.AllocatedPod.Spec.Containers[0].Resources.Requests.Cpu()))
}

func TestCanAdmitPodRejectionPrecedence(t *testing.T) {
	admit := lifecycle.PodAdmitResult{Admit: true}
	reject := func(reason string, rejectionType lifecycle.RejectionType) lifecycle.PodAdmitResult {
		return lifecycle.PodAdmitResult{Admit: false, Reason: reason, Message: reason + " message", RejectionType: rejectionType}
	}
	transient := reject("Transient", lifecycle.RejectionTransient)
	shortage := reject("Shortage", lifecycle.RejectionResourceShortage)
	blocked := reject("Blocked", lifecycle.RejectionBlocked)
	infeasible := reject("Infeasible", lifecycle.RejectionInfeasible)

	// call records whether a handler was called, and whether in dry run.
	type call struct {
		called bool
		dryRun bool
	}
	notCalled := call{}
	called := call{called: true}
	calledDryRun := call{called: true, dryRun: true}

	tests := []struct {
		name       string
		operation  lifecycle.Operation
		results    []lifecycle.PodAdmitResult
		wantResult lifecycle.PodAdmitResult
		wantCalls  []call
	}{{
		name:       "all handlers admit",
		operation:  lifecycle.UpdateOperation,
		results:    []lifecycle.PodAdmitResult{admit, admit},
		wantResult: admit,
		wantCalls:  []call{called, called},
	}, {
		name:       "add stops at the first rejection",
		operation:  lifecycle.AddOperation,
		results:    []lifecycle.PodAdmitResult{shortage, infeasible},
		wantResult: shortage,
		wantCalls:  []call{called, notCalled},
	}, {
		name:       "update reports blocked over an earlier resource shortage",
		operation:  lifecycle.UpdateOperation,
		results:    []lifecycle.PodAdmitResult{shortage, blocked},
		wantResult: blocked,
		wantCalls:  []call{called, calledDryRun},
	}, {
		name:       "update reports blocked over a later resource shortage",
		operation:  lifecycle.UpdateOperation,
		results:    []lifecycle.PodAdmitResult{blocked, shortage},
		wantResult: blocked,
		wantCalls:  []call{called, calledDryRun},
	}, {
		name:       "update reports a resource shortage over a transient rejection",
		operation:  lifecycle.UpdateOperation,
		results:    []lifecycle.PodAdmitResult{transient, shortage},
		wantResult: shortage,
		wantCalls:  []call{called, calledDryRun},
	}, {
		name:       "update keeps the first of equal rejections",
		operation:  lifecycle.UpdateOperation,
		results:    []lifecycle.PodAdmitResult{blocked, reject("Other", lifecycle.RejectionBlocked)},
		wantResult: blocked,
		wantCalls:  []call{called, calledDryRun},
	}, {
		name:       "update stops at an infeasible rejection",
		operation:  lifecycle.UpdateOperation,
		results:    []lifecycle.PodAdmitResult{transient, infeasible, blocked},
		wantResult: infeasible,
		wantCalls:  []call{called, calledDryRun, notCalled},
	}, {
		name:       "update calls handlers in dry run only after a rejection",
		operation:  lifecycle.UpdateOperation,
		results:    []lifecycle.PodAdmitResult{admit, shortage, admit, blocked},
		wantResult: blocked,
		wantCalls:  []call{called, called, calledDryRun, calledDryRun},
	}}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			tCtx := ktesting.Init(t)
			pod := &v1.Pod{ObjectMeta: metav1.ObjectMeta{UID: "1111", Name: "pod", Namespace: "ns"}}
			allocationManager := makeAllocationManager(t, &containertest.FakeRuntime{}, nil, nil).(*manager)
			allocationManager.admitHandlers = nil
			calls := make([]call, len(tc.results))
			for i, result := range tc.results {
				allocationManager.AddPodAdmitHandlers(lifecycle.PodAdmitHandlers{&testPodAdmitHandler{admitFunc: func(attrs *lifecycle.PodAdmitAttributes) lifecycle.PodAdmitResult {
					calls[i] = call{called: true, dryRun: attrs.DryRun}
					return result
				}}})
			}

			attrs := &lifecycle.PodAdmitAttributes{Pod: pod, Operation: tc.operation}
			if tc.operation == lifecycle.UpdateOperation {
				attrs.Update = &lifecycle.PodUpdate{AllocatedPod: pod, Resize: true}
			}
			assert.Equal(t, tc.wantResult, allocationManager.canAdmitPod(tCtx, attrs))
			assert.Equal(t, tc.wantCalls, calls)
			assert.False(t, attrs.DryRun, "the caller's attributes must not be modified")
		})
	}
}

// TestCanAdmitPodRetrySurfacesResourceShortage checks that once a blocker that outranks a
// resource shortage clears, re-evaluating the update reports the resource shortage.
func TestCanAdmitPodRetrySurfacesResourceShortage(t *testing.T) {
	tCtx := ktesting.Init(t)
	pod := &v1.Pod{ObjectMeta: metav1.ObjectMeta{UID: "1111", Name: "pod", Namespace: "ns"}}
	allocationManager := makeAllocationManager(t, &containertest.FakeRuntime{}, nil, nil).(*manager)
	allocationManager.admitHandlers = nil
	blocked := true
	allocationManager.AddPodAdmitHandlers(lifecycle.PodAdmitHandlers{
		&testPodAdmitHandler{admitFunc: func(*lifecycle.PodAdmitAttributes) lifecycle.PodAdmitResult {
			return lifecycle.PodAdmitResult{Reason: "Shortage", RejectionType: lifecycle.RejectionResourceShortage}
		}},
		&testPodAdmitHandler{admitFunc: func(*lifecycle.PodAdmitAttributes) lifecycle.PodAdmitResult {
			if blocked {
				return lifecycle.PodAdmitResult{Reason: "Blocked", RejectionType: lifecycle.RejectionBlocked}
			}
			return lifecycle.PodAdmitResult{Admit: true}
		}},
	})
	attrs := &lifecycle.PodAdmitAttributes{Pod: pod, Operation: lifecycle.UpdateOperation, Update: &lifecycle.PodUpdate{AllocatedPod: pod, Resize: true}}

	result := allocationManager.canAdmitPod(tCtx, attrs)
	assert.Equal(t, "Blocked", result.Reason)
	assert.Equal(t, lifecycle.RejectionBlocked, result.RejectionType)

	blocked = false
	result = allocationManager.canAdmitPod(tCtx, attrs)
	assert.Equal(t, "Shortage", result.Reason)
	assert.Equal(t, lifecycle.RejectionResourceShortage, result.RejectionType)
}

// TestCanAdmitPodNoPreemptionAfterRejection checks that critical pod preemption doesn't evict
// pods once an earlier handler has rejected the pod.
func TestCanAdmitPodNoPreemptionAfterRejection(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodVerticalScalingSchedulerPreemption, false)
	requirements := func(cpu string) v1.ResourceRequirements {
		list := v1.ResourceList{v1.ResourceCPU: resource.MustParse(cpu), v1.ResourceMemory: resource.MustParse("1Gi")}
		return v1.ResourceRequirements{Requests: list, Limits: list}
	}
	victim := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{UID: "victim", Name: "victim", Namespace: "ns"},
		Spec:       v1.PodSpec{Containers: []v1.Container{{Name: "c", Resources: requirements("3")}}},
	}
	critical := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{UID: "critical", Name: "critical", Namespace: "kube-system",
			Annotations: map[string]string{kubetypes.ConfigSourceAnnotationKey: kubetypes.FileSource}},
		Spec: v1.PodSpec{Priority: ptr.To[int32](scheduling.SystemCriticalPriority), Containers: []v1.Container{{Name: "c", Resources: requirements("2")}}},
	}
	allocatedCritical := critical.DeepCopy()
	allocatedCritical.Spec.Containers[0].Resources = requirements("1")
	node := &v1.Node{
		ObjectMeta: metav1.ObjectMeta{Name: "node"},
		Status:     v1.NodeStatus{Allocatable: v1.ResourceList{v1.ResourceCPU: resource.MustParse("4"), v1.ResourceMemory: resource.MustParse("10Gi"), v1.ResourcePods: resource.MustParse("10")}},
	}

	for _, attrs := range []*lifecycle.PodAdmitAttributes{
		{Pod: critical, OtherPods: []*v1.Pod{victim}, Operation: lifecycle.AddOperation},
		{Pod: critical, OtherPods: []*v1.Pod{victim}, Operation: lifecycle.UpdateOperation, Update: &lifecycle.PodUpdate{AllocatedPod: allocatedCritical, Resize: true}},
	} {
		t.Run(string(attrs.Operation), func(t *testing.T) {
			tCtx := ktesting.Init(t)
			var killed []string
			killPod := func(pod *v1.Pod, _ bool, _ *int64, _ func(*v1.PodStatus)) error {
				killed = append(killed, pod.Name)
				return nil
			}
			predicateHandler := lifecycle.NewPredicateAdmitHandler(
				func(context.Context, bool) (*v1.Node, error) { return node, nil },
				preemption.NewCriticalPodAdmissionHandler(func() []*v1.Pod { return []*v1.Pod{victim} }, killPod, record.NewFakeRecorder(10)),
				func(*schedulerframework.NodeInfo, *lifecycle.PodAdmitAttributes) error { return nil },
			)

			allocationManager := makeAllocationManager(t, &containertest.FakeRuntime{}, nil, nil).(*manager)
			allocationManager.admitHandlers = nil
			allocationManager.AddPodAdmitHandlers(lifecycle.PodAdmitHandlers{
				&testPodAdmitHandler{admitFunc: func(*lifecycle.PodAdmitAttributes) lifecycle.PodAdmitResult {
					return lifecycle.PodAdmitResult{Reason: "Rejected", RejectionType: lifecycle.RejectionBlocked}
				}},
				predicateHandler,
			})

			result := allocationManager.canAdmitPod(tCtx, attrs)
			assert.False(t, result.Admit)
			assert.Empty(t, killed)
		})
	}
}

// TestRetryPendingResizesNodeAffinityDrift checks that a resize of a running pod whose node
// selector no longer matches the node labels stays deferred and queued for retry.
func TestRetryPendingResizesNodeAffinityDrift(t *testing.T) {
	if goruntime.GOOS == "windows" {
		t.Skip("InPlacePodVerticalScaling is not currently supported for Windows")
	}
	logger, tCtx := ktesting.NewTestContext(t)
	pod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{UID: "1111", Name: "pod", Namespace: "ns", Generation: 1},
		Spec: v1.PodSpec{
			NodeSelector: map[string]string{"pool": "a"},
			Containers: []v1.Container{{Name: "c1", Image: "i1",
				Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")}}}},
		},
	}
	allocatedPod := pod.DeepCopy()
	allocatedPod.Spec.Containers[0].Resources.Requests[v1.ResourceCPU] = resource.MustParse("500m")
	allocationManager := makeAllocationManager(t, &containertest.FakeRuntime{}, []*v1.Pod{pod}, nil)
	require.NoError(t, allocationManager.SetAllocatedPod(logger, allocatedPod))

	allocationManager.PushPendingAllocation(logger, pod.UID)
	allocationManager.RetryPendingAllocations(tCtx, TriggerReasonPodUpdated)

	conditions := allocationManager.(*manager).statusManager.GetPodResizeConditions(pod.UID)
	require.Len(t, conditions, 1)
	assert.Equal(t, v1.PodResizePending, conditions[0].Type)
	assert.Equal(t, v1.PodReasonDeferred, conditions[0].Reason)
	assert.True(t, allocationManager.HasPendingAllocations(), "resize should stay queued for retry")
}

type fixedProbeTimeStatusManager struct {
	status.Manager
}

func (f fixedProbeTimeStatusManager) GetPodResizeConditions(podUID types.UID) []*v1.PodCondition {
	conds := f.Manager.GetPodResizeConditions(podUID)
	out := make([]*v1.PodCondition, len(conds))
	for i, c := range conds {
		cp := *c
		cp.LastProbeTime = metav1.Time{}
		out[i] = &cp
	}
	return out
}

func TestRetryPendingAllocationsSyncsSchedulerEvaluationCompletedRemoval(t *testing.T) {
	if goruntime.GOOS == "windows" {
		t.Skip("InPlacePodVerticalScaling is not currently supported for Windows")
	}
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodVerticalScalingSchedulerPreemption, true)
	logger, tCtx := ktesting.NewTestContext(t)

	pod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			UID:        "1111",
			Name:       "pod1",
			Namespace:  "ns1",
			Generation: 1,
		},
		Spec: v1.PodSpec{
			Containers: []v1.Container{{
				Name:  "c1",
				Image: "image:v1",
				Resources: v1.ResourceRequirements{
					Requests: v1.ResourceList{
						v1.ResourceCPU:    resource.MustParse("1"),
						v1.ResourceMemory: resource.MustParse("1Gi"),
					},
				},
			}},
		},
		Status: v1.PodStatus{Phase: v1.PodRunning},
	}

	podManager := kubepod.NewBasicPodManager()
	podManager.SetPods([]*v1.Pod{pod})

	allocationManager := makeAllocationManager(t, &containertest.FakeRuntime{}, []*v1.Pod{pod}, nil)
	am := allocationManager.(*manager)
	// Strip sub-second LastProbeTime drift so unchanged Deferred conditions compare equal in retryPendingAllocations.
	am.statusManager = fixedProbeTimeStatusManager{
		Manager: status.NewManager(&fake.Clientset{}, podManager, &statustest.FakePodDeletionSafetyProvider{}, kubeletutil.NewPodStartupLatencyTracker()),
	}
	require.NoError(t, allocationManager.SetAllocatedPod(logger, pod))

	syncCount := 0
	am.podProvider.(*fakePodProvider).syncPodNow = func(context.Context, *v1.Pod) {
		syncCount++
	}

	// Request more CPU than node Allocatable (4 cores) so the resize is deferred with RejectionResourceShortage.
	resizedPod := pod.DeepCopy()
	resizedPod.Generation = 2
	resizedPod.Spec.Containers[0].Resources.Requests[v1.ResourceCPU] = resource.MustParse("5")
	podManager.SetPods([]*v1.Pod{resizedPod})
	am.podProvider.(*fakePodProvider).pods = []*v1.Pod{resizedPod}

	allocationManager.PushPendingAllocation(logger, resizedPod.UID)
	allocationManager.RetryPendingAllocations(tCtx, TriggerReasonPodUpdated)
	assert.Equal(t, 1, syncCount, "initial deferral should trigger SyncPodNow because resize conditions changed")
	assert.False(t, am.statusManager.ShouldClearSchedulerEvaluationCompleted(resizedPod.UID))

	// Retrying before SchedulerEvaluationCompleted=True is set keeps resize conditions unchanged and must not sync.
	allocationManager.RetryPendingAllocations(tCtx, TriggerReasonPodUpdated)
	assert.Equal(t, 1, syncCount, "re-evaluation without SchedulerEvaluationCompleted should not trigger SyncPodNow")
	assert.False(t, am.statusManager.ShouldClearSchedulerEvaluationCompleted(resizedPod.UID))

	// A non-resource-shortage (RejectionBlocked) deferral must not clear SchedulerEvaluationCompleted even when set.
	blockedPodWithSEC := pod.DeepCopy()
	blockedPodWithSEC.Generation = 2
	blockedPodWithSEC.Spec.NodeSelector = map[string]string{"pool": "a"}
	blockedPodWithSEC.Spec.Containers[0].Resources.Requests[v1.ResourceCPU] = resource.MustParse("2")
	blockedPodWithSEC.Status.Conditions = []v1.PodCondition{{
		Type:   v1.SchedulerEvaluationCompleted,
		Status: v1.ConditionTrue,
		Reason: v1.PodReasonDeferredPodResize,
	}}
	podManager.SetPods([]*v1.Pod{blockedPodWithSEC})
	am.podProvider.(*fakePodProvider).pods = []*v1.Pod{blockedPodWithSEC}
	allocationManager.RetryPendingAllocations(tCtx, TriggerReasonPodUpdated)
	assert.False(t, am.statusManager.ShouldClearSchedulerEvaluationCompleted(resizedPod.UID), "RejectionBlocked deferral must not clear SchedulerEvaluationCompleted")

	// Once SchedulerEvaluationCompleted=True is present on a RejectionResourceShortage resize, re-evaluating an unchanged Deferred resize must trigger SyncPodNow.
	resizedPodWithSEC := resizedPod.DeepCopy()
	resizedPodWithSEC.Status.Conditions = []v1.PodCondition{{
		Type:   v1.SchedulerEvaluationCompleted,
		Status: v1.ConditionTrue,
		Reason: v1.PodReasonDeferredPodResize,
	}}
	podManager.SetPods([]*v1.Pod{resizedPodWithSEC})
	am.podProvider.(*fakePodProvider).pods = []*v1.Pod{resizedPodWithSEC}
	// Run once to stabilize the OutOfcpu message after switching back from blockedPodWithSEC, then reset clearSchedEvalCond via a fresh status manager with Deferred already set.
	am.statusManager = fixedProbeTimeStatusManager{
		Manager: status.NewManager(&fake.Clientset{}, podManager, &statustest.FakePodDeletionSafetyProvider{}, kubeletutil.NewPodStartupLatencyTracker()),
	}
	am.statusManager.SetPodResizePendingCondition(resizedPod.UID, v1.PodReasonDeferred, "Node didn't have enough resource: cpu, requested: 5000, used: 0, capacity: 4000", resizedPod.Generation)
	syncCount = 0

	allocationManager.RetryPendingAllocations(tCtx, TriggerReasonPodUpdated)
	assert.True(t, am.statusManager.ShouldClearSchedulerEvaluationCompleted(resizedPod.UID))
	assert.Equal(t, 1, syncCount, "re-evaluation with SchedulerEvaluationCompleted=True must trigger SyncPodNow even when resize conditions stay Deferred")
}

// makeAllocationManagerWithNodeGetter is like makeAllocationManager but accepts a
// caller-supplied getNode function, enabling tests to swap allocatable between
// RetryPendingAllocations calls and observe state-machine transitions.
func makeAllocationManagerWithNodeGetter(
	t *testing.T,
	runtime *containertest.FakeRuntime,
	allocatedPods []*v1.Pod,
	getNode func(context.Context, bool) (*v1.Node, error),
) Manager {
	t.Helper()
	logger, _ := ktesting.NewTestContext(t)
	statusManager := status.NewManager(&fake.Clientset{}, kubepod.NewBasicPodManager(), &statustest.FakePodDeletionSafetyProvider{}, kubeletutil.NewPodStartupLatencyTracker())
	containerManager := cm.NewFakeContainerManager(logger)
	allocationManager := NewInMemoryManager(
		logger,
		statusManager,
		&fakePodProvider{pods: allocatedPods},
		config.NewSourcesReady(func(_ sets.Set[string]) bool { return true }),
		record.NewFakeRecorder(20),
	)
	predicateHandler := lifecycle.NewPredicateAdmitHandler(getNode, lifecycle.NewAdmissionFailureHandlerStub(), containerManager.UpdatePluginResources)
	resizeHandler := NewPodResizesAdmitHandler(containerManager, containerManager, runtime, allocationManager)
	allocationManager.AddPodAdmitHandlers(lifecycle.PodAdmitHandlers{resizeHandler, predicateHandler})
	return allocationManager
}

// TestDeferredResizeRetriedOnNodeUpscale verifies that a pod resize that was
// Deferred because the node lacked capacity is re-evaluated and accepted when
// Node.Status.Allocatable increases.
func TestDeferredResizeRetriedOnNodeUpscale(t *testing.T) {
	if goruntime.GOOS == "windows" {
		t.Skip("InPlacePodVerticalScaling is not currently supported for Windows")
	}
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlaceNodeResourceResize, true)
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.NodeDeclaredFeatures, true)
	logger, tCtx := ktesting.NewTestContext(t)

	cpu1000m := resource.MustParse("1")
	mem1000M := resource.MustParse("1Gi")
	mem3500M := resource.MustParse("3500Mi")

	pod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{UID: "resize-pod", Name: "resize-pod", Namespace: "default"},
		Spec: v1.PodSpec{
			Containers: []v1.Container{{
				Name:  "c1",
				Image: "pause",
				Resources: v1.ResourceRequirements{
					Requests: v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
				},
			}},
		},
		Status: v1.PodStatus{
			Phase: v1.PodRunning,
			ContainerStatuses: []v1.ContainerStatus{{
				Name:               "c1",
				AllocatedResources: v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
				Resources:          &v1.ResourceRequirements{},
			}},
		},
	}

	// Filler pod consumes 1Gi so that only 3Gi is free on the 4Gi node.
	fillerPod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{UID: "filler-pod", Name: "filler-pod", Namespace: "default"},
		Spec: v1.PodSpec{
			Containers: []v1.Container{{
				Name:  "c1",
				Image: "pause",
				Resources: v1.ResourceRequirements{
					Requests: v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
				},
			}},
		},
		Status: v1.PodStatus{Phase: v1.PodRunning,
			ContainerStatuses: []v1.ContainerStatus{{
				Name:               "c1",
				AllocatedResources: v1.ResourceList{v1.ResourceCPU: cpu1000m, v1.ResourceMemory: mem1000M},
				Resources:          &v1.ResourceRequirements{},
			}}},
	}

	// Node starts at 4Gi allocatable, filler takes 1Gi, leaving 3Gi free.
	node := &v1.Node{
		Status: v1.NodeStatus{
			Allocatable: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("4"),
				v1.ResourceMemory: resource.MustParse("4Gi"),
				v1.ResourcePods:   *resource.NewQuantity(40, resource.DecimalSI),
			},
		},
	}

	podStatus := &kubecontainer.PodStatus{
		ID: pod.UID, Name: pod.Name, Namespace: pod.Namespace,
		ContainerStatuses: make([]*kubecontainer.Status, 1),
	}
	setContainerStatus(podStatus, &pod.Spec.Containers[0], 0)

	allPods := []*v1.Pod{pod, fillerPod}
	allocationManager := makeAllocationManagerWithNodeGetter(t, &containertest.FakeRuntime{PodStatus: *podStatus}, allPods,
		func(_ context.Context, _ bool) (*v1.Node, error) { return node, nil })

	require.NoError(t, allocationManager.SetAllocatedPod(logger, pod))
	require.NoError(t, allocationManager.SetAllocatedPod(logger, fillerPod))
	t.Cleanup(func() {
		allocationManager.RemovePod(logger, pod.UID)
		allocationManager.RemovePod(logger, fillerPod.UID)
	})

	// Submit resize to 3.5Gi (which exceeds 3Gi free on 4Gi node).
	resizedPod := pod.DeepCopy()
	resizedPod.Spec.Containers[0].Resources.Requests[v1.ResourceMemory] = mem3500M
	allocationManager.(*manager).podProvider.(*fakePodProvider).getPodByUID = func(uid types.UID) (*v1.Pod, bool) { return resizedPod, true }
	allocationManager.PushPendingAllocation(logger, pod.UID)
	allocationManager.RetryPendingAllocations(tCtx, TriggerReasonPodUpdated)

	conditions := allocationManager.(*manager).statusManager.GetPodResizeConditions(pod.UID)
	require.Len(t, conditions, 1, "expected one resize condition after initial retry")
	assert.Equal(t, v1.PodResizePending, conditions[0].Type, "resize should be Deferred at 4Gi allocatable")
	assert.Equal(t, v1.PodReasonDeferred, conditions[0].Reason)

	// Simulate node upscale to 8Gi.
	node.Status.Allocatable[v1.ResourceMemory] = resource.MustParse("8Gi")
	allocationManager.PushPendingAllocation(logger, pod.UID)
	allocationManager.RetryPendingAllocations(tCtx, TriggerReasonNodeCapacityChanged)

	conditions = allocationManager.(*manager).statusManager.GetPodResizeConditions(pod.UID)
	require.Len(t, conditions, 1, "expected one resize condition after upscale")
	assert.Equal(t, v1.PodResizeInProgress, conditions[0].Type, "resize should be InProgress after upscale")
	assert.Equal(t, v1.ConditionTrue, conditions[0].Status)
}

func TestDynamicVolumeUpdateAllocation(t *testing.T) {
	if goruntime.GOOS != "linux" {
		t.Skip("Dynamic node-local ephemeral volumes are only supported on Linux")
	}
	metrics.Register()
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.NodeDeclaredFeatures, true)

	cpu100m := resource.MustParse("100m")
	cpu200m := resource.MustParse("200m")
	mem100Mi := resource.MustParse("100Mi")
	nodeVersion := versionutil.MustParse("1.37.0")

	tests := []struct {
		name                      string
		dynamicVolumesGateEnabled bool
		dynamicContainersEnabled  bool
		withCPUResize             bool
		admitResult               lifecycle.PodAdmitResult
		recoverAfterRetry         bool
		expectVolumesUpdated      bool
		expectRequeuedOnReject    bool
		expectSyncTriggered       bool
		expectResizeReason        string
		expectInfeasibleMetric    bool
		expectEventPrefix         string
	}{
		{
			name:                      "dynamic volume update admitted without setting resize conditions",
			dynamicVolumesGateEnabled: true,
			admitResult:               lifecycle.PodAdmitResult{Admit: true},
			expectVolumesUpdated:      true,
			expectSyncTriggered:       true,
		},
		{
			name:                      "non-infeasible dynamic volume rejection sets PodResizePending=Deferred, re-queues, and clears condition on retry",
			dynamicVolumesGateEnabled: true,
			admitResult: lifecycle.PodAdmitResult{
				Admit:         false,
				Reason:        "Evicted",
				Message:       "The node had condition: [DiskPressure].",
				RejectionType: lifecycle.RejectionBlocked,
			},
			recoverAfterRetry:      true,
			expectVolumesUpdated:   false,
			expectRequeuedOnReject: true,
			expectSyncTriggered:    true,
			expectResizeReason:     v1.PodReasonDeferred,
			expectEventPrefix:      "Warning ResizeDeferred",
		},
		{
			name:                      "dynamic volume update denied by NDF admit handler when DynamicNodeLocalEphemeralVolumes is not declared does not re-queue or set resize conditions when DynamicContainers is disabled",
			dynamicVolumesGateEnabled: false,
			admitResult:               lifecycle.PodAdmitResult{Admit: true},
			expectVolumesUpdated:      false,
			expectRequeuedOnReject:    false,
			expectSyncTriggered:       false,
		},
		{
			name:                      "dynamic volume update denied by NDF admit handler sets PodResizePending=Infeasible when DynamicContainers is enabled without incrementing resize metric",
			dynamicVolumesGateEnabled: false,
			dynamicContainersEnabled:  true,
			admitResult:               lifecycle.PodAdmitResult{Admit: true},
			expectVolumesUpdated:      false,
			expectRequeuedOnReject:    false,
			expectSyncTriggered:       true,
			expectResizeReason:        v1.PodReasonInfeasible,
			expectEventPrefix:         "Warning ResizeInfeasible",
		},
		{
			name:                      "joint resize and dynamic volume update marked infeasible by NDF admit handler when DynamicNodeLocalEphemeralVolumes is not declared",
			dynamicVolumesGateEnabled: false,
			withCPUResize:             true,
			admitResult:               lifecycle.PodAdmitResult{Admit: true},
			expectVolumesUpdated:      false,
			expectRequeuedOnReject:    false,
			expectSyncTriggered:       true,
			expectResizeReason:        v1.PodReasonInfeasible,
			expectInfeasibleMetric:    true,
			expectEventPrefix:         "Warning ResizeInfeasible",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			metrics.PodInfeasibleResizes.Reset()
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DynamicNodeLocalEphemeralVolumes, tc.dynamicVolumesGateEnabled)
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DynamicContainers, tc.dynamicContainersEnabled)
			logger, tCtx := ktesting.NewTestContext(t)

			allocatedPod := &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					UID:        "pod-dyn-vol",
					Name:       "pod-dyn-vol",
					Namespace:  "default",
					Generation: 1,
				},
				Spec: v1.PodSpec{
					Volumes: []v1.Volume{{
						Name:         "vol-1",
						VolumeSource: v1.VolumeSource{EmptyDir: &v1.EmptyDirVolumeSource{}},
					}},
					Containers: []v1.Container{{
						Name:  "c1",
						Image: "test-image",
						Resources: v1.ResourceRequirements{
							Requests: v1.ResourceList{v1.ResourceCPU: cpu100m, v1.ResourceMemory: mem100Mi},
						},
						VolumeMounts: []v1.VolumeMount{{
							Name:      "vol-1",
							MountPath: "/mnt/vol-1",
						}},
					}},
				},
				Status: v1.PodStatus{
					Phase: v1.PodRunning,
				},
			}

			podStatus := kubecontainer.PodStatus{
				ID:        allocatedPod.UID,
				Name:      allocatedPod.Name,
				Namespace: allocatedPod.Namespace,
				ContainerStatuses: []*kubecontainer.Status{{
					Name:  "c1",
					State: kubecontainer.ContainerStateRunning,
					Resources: &kubecontainer.ContainerResources{
						CPURequest:    &cpu100m,
						MemoryRequest: &mem100Mi,
					},
				}},
			}

			updatedPod := allocatedPod.DeepCopy()
			updatedPod.Generation = 2
			updatedPod.Spec.Volumes = append(updatedPod.Spec.Volumes, v1.Volume{
				Name:         "vol-2",
				VolumeSource: v1.VolumeSource{EmptyDir: &v1.EmptyDirVolumeSource{}},
			})
			if tc.withCPUResize {
				updatedPod.Spec.Containers[0].Resources.Requests[v1.ResourceCPU] = cpu200m
			}

			var declared []string
			if tc.dynamicVolumesGateEnabled {
				declared = append(declared, string(features.DynamicNodeLocalEphemeralVolumes))
			}
			if tc.dynamicContainersEnabled {
				declared = append(declared, string(features.DynamicContainers))
			}
			ndfSet := ndf.DefaultFramework.MustMapSorted(declared)

			currentAdmitResult := tc.admitResult
			allocationManager := makeAllocationManager(t, &containertest.FakeRuntime{PodStatus: podStatus}, []*v1.Pod{updatedPod}, nil)
			allocationManager.AddPodAdmitHandlers(lifecycle.PodAdmitHandlers{
				lifecycle.NewDeclaredFeaturesAdmitHandler(ndf.DefaultFramework, ndfSet, nodeVersion),
				&testPodAdmitHandler{
					admitFunc: func(*lifecycle.PodAdmitAttributes) lifecycle.PodAdmitResult {
						return currentAdmitResult
					},
				},
			})
			require.NoError(t, allocationManager.SetAllocatedPod(logger, allocatedPod))
			t.Cleanup(func() {
				allocationManager.RemovePod(logger, allocatedPod.UID)
			})

			am := allocationManager.(*manager)
			fakeRecorder := am.recorder.(*record.FakeRecorder)
			allocationManager.PushPendingAllocation(logger, updatedPod.UID)
			require.True(t, allocationManager.HasPendingAllocations())

			allocationManager.RetryPendingAllocations(tCtx, TriggerReasonPodUpdated)

			assert.Equal(t, tc.expectRequeuedOnReject, allocationManager.HasPendingAllocations(), "unexpected pending queue state")
			if tc.expectEventPrefix != "" {
				require.Len(t, fakeRecorder.Events, 1)
				ev := <-fakeRecorder.Events
				assert.True(t, strings.HasPrefix(ev, tc.expectEventPrefix), "expected event with prefix %q, got %q", tc.expectEventPrefix, ev)
			} else {
				assert.Empty(t, fakeRecorder.Events)
			}
			switch tc.expectResizeReason {
			case v1.PodReasonDeferred:
				assert.True(t, am.statusManager.IsPodResizeDeferred(updatedPod.UID), "expected PodResizePending=Deferred")
			case v1.PodReasonInfeasible:
				assert.True(t, am.statusManager.IsPodResizeInfeasible(updatedPod.UID), "expected PodResizePending=Infeasible")
			default:
				assert.Empty(t, am.statusManager.GetPodResizeConditions(updatedPod.UID), "resize conditions must not be set")
			}

			resultingPod, pending := allocationManager.UpdatePodFromAllocation(updatedPod)
			if tc.expectVolumesUpdated {
				assert.False(t, pending)
				assert.Len(t, resultingPod.Spec.Volumes, 2)
			} else {
				assert.True(t, pending)
				assert.Len(t, resultingPod.Spec.Volumes, 1)
			}
			assert.Equal(t, tc.expectSyncTriggered, updatedPod.Annotations["pod-sync-triggered"] == "true")

			if tc.recoverAfterRetry {
				// Repeated non-infeasible rejection keeps the pod queued.
				allocationManager.RetryPendingAllocations(tCtx, triggerReasonPeriodic)
				assert.True(t, allocationManager.HasPendingAllocations())
				assert.Empty(t, fakeRecorder.Events)

				// Once transient node pressure clears, periodic retry allocates the dynamic volume update.
				delete(updatedPod.Annotations, "pod-sync-triggered")
				currentAdmitResult = lifecycle.PodAdmitResult{Admit: true}
				allocationManager.RetryPendingAllocations(tCtx, triggerReasonPeriodic)
				assert.False(t, allocationManager.HasPendingAllocations())
				assert.Empty(t, am.statusManager.GetPodResizeConditions(updatedPod.UID))
				recoveredPod, stillPending := allocationManager.UpdatePodFromAllocation(updatedPod)
				assert.False(t, stillPending)
				assert.Len(t, recoveredPod.Spec.Volumes, 2)
				assert.Equal(t, "true", updatedPod.Annotations["pod-sync-triggered"])
			}

			expectedMetrics := ""
			if tc.expectInfeasibleMetric {
				expectedMetrics = `
				# HELP kubelet_pod_infeasible_resizes_total [ALPHA] Number of infeasible resizes for pods. Labels 'container_resources' and 'pod_resources' report whether the resize changes container-level and pod-level spec resources, respectively.
				# TYPE kubelet_pod_infeasible_resizes_total counter
				kubelet_pod_infeasible_resizes_total{container_resources="true",pod_resources="false",reason_detail="PodFeatureUnsupported"} 1
				`
			}
			assert.NoError(t, testutil.GatherAndCompare(
				legacyregistry.DefaultGatherer, strings.NewReader(expectedMetrics), "kubelet_pod_infeasible_resizes_total",
			))
		})
	}
}

func TestGetAllocatedPod(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	allocationManager := makeAllocationManager(t, &containertest.FakeRuntime{}, nil, nil)

	gotNil, gotNilGen := allocationManager.GetAllocatedPod(nil)
	assert.Nil(t, gotNil)
	assert.Zero(t, gotNilGen)

	cpu100m := resource.MustParse("100m")
	cpu200m := resource.MustParse("200m")
	grace30 := int64(30)
	grace60 := int64(60)
	allocated := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{UID: "pod-get-alloc", Name: "pod", Namespace: "default", Generation: 3},
		Spec: v1.PodSpec{
			TerminationGracePeriodSeconds: &grace30,
			Volumes:                       []v1.Volume{{Name: "vol-1", VolumeSource: v1.VolumeSource{EmptyDir: &v1.EmptyDirVolumeSource{}}}},
			Containers: []v1.Container{{
				Name:      "c1",
				Image:     "img:v1",
				Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: cpu100m}},
			}},
		},
	}

	// Unallocated pod returns desired pod as-is with unknown generation (0).
	gotUnalloc, gotUnallocGen := allocationManager.GetAllocatedPod(allocated)
	assert.Same(t, allocated, gotUnalloc)
	assert.Zero(t, gotUnallocGen)

	require.NoError(t, allocationManager.SetAllocatedPod(logger, allocated))
	storedBefore, ok := allocationManager.(*manager).allocated.GetPodReadOnly(allocated.UID)
	require.True(t, ok)
	storedSnapshot := storedBefore.DeepCopy()

	desired := allocated.DeepCopy()
	desired.Generation = 4
	desired.Spec.TerminationGracePeriodSeconds = &grace60
	desired.Spec.Volumes = append(desired.Spec.Volumes, v1.Volume{Name: "vol-unalloc", VolumeSource: v1.VolumeSource{EmptyDir: &v1.EmptyDirVolumeSource{}}})
	desired.Spec.Containers[0].Image = "img:v2"
	desired.Spec.Containers[0].Resources.Requests[v1.ResourceCPU] = cpu200m

	got, gotGen := allocationManager.GetAllocatedPod(desired)
	require.NotNil(t, got)
	assert.Equal(t, int64(3), gotGen, "allocated generation should come from stored allocation")
	assert.Equal(t, int64(60), *got.Spec.TerminationGracePeriodSeconds, "passthrough fields should come from desired pod")
	assert.Equal(t, "img:v2", got.Spec.Containers[0].Image, "container image should pass through when DynamicContainers is disabled")
	assert.Len(t, got.Spec.Volumes, 1, "gated volumes should come from allocated pod")
	assert.True(t, cpu100m.Equal(got.Spec.Containers[0].Resources.Requests[v1.ResourceCPU]), "gated resources should come from allocated pod")
	assert.Equal(t, storedSnapshot, storedBefore, "GetAllocatedPod must not mutate stored read-only pod")
}

func BenchmarkGetAllocatedPod(b *testing.B) {
	logger, _ := ktesting.NewTestContext(b)
	var allocationManager Manager = &manager{allocated: state.NewStateMemory(logger, nil, nil)}
	cpu100m := resource.MustParse("100m")
	mem128Mi := resource.MustParse("128Mi")
	pod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{UID: "bench-pod", Name: "bench-pod", Namespace: "default"},
		Spec: v1.PodSpec{
			Volumes: []v1.Volume{
				{Name: "v1", VolumeSource: v1.VolumeSource{EmptyDir: &v1.EmptyDirVolumeSource{}}},
				{Name: "v2", VolumeSource: v1.VolumeSource{ConfigMap: &v1.ConfigMapVolumeSource{LocalObjectReference: v1.LocalObjectReference{Name: "cm"}}}},
				{Name: "v3", VolumeSource: v1.VolumeSource{Secret: &v1.SecretVolumeSource{SecretName: "sec"}}},
			},
			Containers: []v1.Container{
				{
					Name:         "c1",
					Image:        "registry.k8s.io/pause:3.10",
					VolumeMounts: []v1.VolumeMount{{Name: "v1", MountPath: "/v1"}, {Name: "v2", MountPath: "/v2"}},
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: cpu100m, v1.ResourceMemory: mem128Mi},
						Limits:   v1.ResourceList{v1.ResourceCPU: cpu100m, v1.ResourceMemory: mem128Mi},
					},
				},
				{
					Name:         "c2",
					Image:        "registry.k8s.io/pause:3.10",
					VolumeMounts: []v1.VolumeMount{{Name: "v3", MountPath: "/v3"}},
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: cpu100m, v1.ResourceMemory: mem128Mi},
						Limits:   v1.ResourceList{v1.ResourceCPU: cpu100m, v1.ResourceMemory: mem128Mi},
					},
				},
			},
		},
	}
	require.NoError(b, allocationManager.SetAllocatedPod(logger, pod))

	b.Run("GetAllocatedPod", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			_, _ = allocationManager.GetAllocatedPod(pod)
		}
	})
	b.Run("UpdatePodFromAllocation", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			_, _ = allocationManager.UpdatePodFromAllocation(pod)
		}
	})
}
