//go:build linux

/*
Copyright 2021 The Kubernetes Authors.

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
	"context"
	"fmt"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	libcontainercgroups "github.com/opencontainers/cgroups"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	v1 "k8s.io/api/core/v1"
	resource "k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/apimachinery/pkg/util/uuid"
	"k8s.io/apimachinery/pkg/util/version"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	"k8s.io/component-base/metrics/testutil"
	"k8s.io/klog/v2"
	"k8s.io/klog/v2/ktesting"
	pkgfeatures "k8s.io/kubernetes/pkg/features"
	kubeletconfig "k8s.io/kubernetes/pkg/kubelet/apis/config"
	"k8s.io/kubernetes/pkg/kubelet/config"
	kubeletmetrics "k8s.io/kubernetes/pkg/kubelet/metrics"
)

func activeTestPods() []*v1.Pod {
	return []*v1.Pod{
		{
			ObjectMeta: metav1.ObjectMeta{
				UID:       "12345678",
				Name:      "guaranteed-pod",
				Namespace: "test",
			},
			Spec: v1.PodSpec{
				Containers: []v1.Container{
					{
						Name:  "foo",
						Image: "busybox",
						Resources: v1.ResourceRequirements{
							Requests: v1.ResourceList{
								v1.ResourceMemory: resource.MustParse("128Mi"),
								v1.ResourceCPU:    resource.MustParse("1"),
							},
							Limits: v1.ResourceList{
								v1.ResourceMemory: resource.MustParse("128Mi"),
								v1.ResourceCPU:    resource.MustParse("1"),
							},
						},
					},
				},
			},
		},
		{
			ObjectMeta: metav1.ObjectMeta{
				UID:       "87654321",
				Name:      "burstable-pod-1",
				Namespace: "test",
			},
			Spec: v1.PodSpec{
				Containers: []v1.Container{
					{
						Name:  "foo",
						Image: "busybox",
						Resources: v1.ResourceRequirements{
							Requests: v1.ResourceList{
								v1.ResourceMemory: resource.MustParse("128Mi"),
								v1.ResourceCPU:    resource.MustParse("1"),
							},
							Limits: v1.ResourceList{
								v1.ResourceMemory: resource.MustParse("256Mi"),
								v1.ResourceCPU:    resource.MustParse("2"),
							},
						},
					},
				},
			},
		},
		{
			ObjectMeta: metav1.ObjectMeta{
				UID:       "01234567",
				Name:      "burstable-pod-2",
				Namespace: "test",
			},
			Spec: v1.PodSpec{
				Containers: []v1.Container{
					{
						Name:  "foo",
						Image: "busybox",
						Resources: v1.ResourceRequirements{
							Requests: v1.ResourceList{
								v1.ResourceMemory: resource.MustParse("256Mi"),
								v1.ResourceCPU:    resource.MustParse("2"),
							},
						},
					},
				},
			},
		},
	}
}

func allSourcesReady() config.SourcesReady {
	return config.NewSourcesReady(func(sets.Set[string]) bool { return true })
}

func createTestQOSContainerManager(logger klog.Logger) (*qosContainerManagerImpl, error) {
	subsystems, err := GetCgroupSubsystems()
	if err != nil {
		return nil, fmt.Errorf("failed to get mounted cgroup subsystems: %v", err)
	}

	cgroupRoot := ParseCgroupfsToCgroupName("/")
	cgroupRoot = NewCgroupName(cgroupRoot, defaultNodeAllocatableCgroupName)

	qosContainerManager := &qosContainerManagerImpl{
		subsystems:              subsystems,
		cgroupManager:           NewCgroupManager(logger, subsystems, "cgroupfs"),
		cgroupRoot:              cgroupRoot,
		qosReserved:             nil,
		memoryReservationPolicy: kubeletconfig.NoneMemoryReservationPolicy,
	}

	qosContainerManager.activePods = activeTestPods
	qosContainerManager.sourcesReady = allSourcesReady()

	return qosContainerManager, nil
}

func TestHugePageSizeBytes(t *testing.T) {
	for pageSize, want := range map[string]int64{
		"64KB": 64 << 10,
		"2MB":  2 << 20,
		"32MB": 32 << 20,
		"1GB":  1 << 30,
		"16GB": 16 << 30,
	} {
		got, err := hugePageSizeBytes(pageSize)
		if err != nil || got != want {
			t.Errorf("hugePageSizeBytes(%q) = %d, %v, want %d", pageSize, got, err, want)
		}
	}
	for _, pageSize := range []string{
		"", "MB", "2", "2M", "2mb", "2MiB", "2TB", "2 MB", "-2MB", "+2MB", "1.5GB",
		"8589934592GB", // 1<<63 bytes
	} {
		if got, err := hugePageSizeBytes(pageSize); err == nil {
			t.Errorf("hugePageSizeBytes(%q) = %d, want an error", pageSize, got)
		}
	}
}

func TestQoSContainerCgroup(t *testing.T) {
	burstableMin := resource.MustParse("384Mi")
	guaranteedMin := resource.MustParse("128Mi")

	tests := []struct {
		name                               string
		pods                               []*v1.Pod
		initialGuaranteed                  string
		initialBurstable                   string
		expectedGuaranteed                 string
		expectedBurstable                  string
		draNodeAllocatableResourcesEnabled bool
		podLevelResourcesEnabled           bool
	}{
		{
			name:               "writes aggregated memory min",
			pods:               activeTestPods(),
			initialGuaranteed:  "",
			initialBurstable:   "",
			expectedGuaranteed: strconv.FormatInt(burstableMin.Value()+guaranteedMin.Value(), 10),
			expectedBurstable:  strconv.FormatInt(burstableMin.Value(), 10),
		},
		{
			name: "writes zero memory min for best effort pod",
			pods: []*v1.Pod{
				{
					ObjectMeta: metav1.ObjectMeta{UID: "99999999", Name: "besteffort-pod", Namespace: "test"},
					Spec:       v1.PodSpec{Containers: []v1.Container{{Name: "foo", Image: "busybox"}}},
				},
			},
			initialGuaranteed:  "",
			initialBurstable:   "",
			expectedGuaranteed: "0",
			expectedBurstable:  "0",
		},
		{
			name: "writes zero memory min for burstable pod without memory request",
			pods: []*v1.Pod{
				{
					ObjectMeta: metav1.ObjectMeta{UID: "88888888", Name: "burstable-pod-no-memory-request", Namespace: "test"},
					Spec: v1.PodSpec{
						Containers: []v1.Container{
							{
								Name:  "foo",
								Image: "busybox",
								Resources: v1.ResourceRequirements{
									Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
								},
							},
						},
					},
				},
			},
			initialGuaranteed:  "",
			initialBurstable:   "",
			expectedGuaranteed: "0",
			expectedBurstable:  "0",
		},
		{
			name:               "clears stale memory min when all pods removed",
			pods:               nil,
			initialGuaranteed:  "1234",
			initialBurstable:   "5678",
			expectedGuaranteed: "0",
			expectedBurstable:  "0",
		},
		{
			name: "writes zero memory min for best effort pod with DRA",
			pods: []*v1.Pod{
				{
					ObjectMeta: metav1.ObjectMeta{UID: "99999999", Name: "besteffort-pod-with-dra", Namespace: "test"},
					Spec:       v1.PodSpec{Containers: []v1.Container{{Name: "foo", Image: "busybox"}}},
					Status: v1.PodStatus{
						ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
							{
								ContainerName: "",
								Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("128Mi")},
								Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("128Mi")},
							},
							{
								ContainerName: "foo",
								Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("128Mi")},
							},
						},
					},
				},
			},
			draNodeAllocatableResourcesEnabled: true,
			initialGuaranteed:                  "",
			initialBurstable:                   "",
			expectedGuaranteed:                 "0",
			expectedBurstable:                  "0",
		},
		{
			name: "writes memory min including DRA allocations",
			pods: []*v1.Pod{
				{
					ObjectMeta: metav1.ObjectMeta{UID: "12345678", Name: "guaranteed-pod", Namespace: "test"},
					Spec: v1.PodSpec{
						Containers: []v1.Container{
							{
								Name:  "foo",
								Image: "busybox",
								Resources: v1.ResourceRequirements{
									Requests: v1.ResourceList{
										v1.ResourceMemory: resource.MustParse("128Mi"),
										v1.ResourceCPU:    resource.MustParse("1"),
									},
									Limits: v1.ResourceList{
										v1.ResourceMemory: resource.MustParse("128Mi"),
										v1.ResourceCPU:    resource.MustParse("1"),
									},
								},
							},
						},
					},
				},
				{
					ObjectMeta: metav1.ObjectMeta{UID: "87654321", Name: "burstable-pod", Namespace: "test"},
					Spec: v1.PodSpec{
						Containers: []v1.Container{
							{
								Name:  "foo",
								Image: "busybox",
								Resources: v1.ResourceRequirements{
									Requests: v1.ResourceList{
										v1.ResourceMemory: resource.MustParse("128Mi"),
										v1.ResourceCPU:    resource.MustParse("1"),
									},
									Limits: v1.ResourceList{
										v1.ResourceMemory: resource.MustParse("256Mi"),
										v1.ResourceCPU:    resource.MustParse("2"),
									},
								},
							},
						},
					},
					Status: v1.PodStatus{
						ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
							{
								ContainerName: "",
								Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("128Mi")},
								Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("128Mi")},
							},
							{
								ContainerName: "foo",
								Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("128Mi")},
							},
						},
					},
				},
			},
			draNodeAllocatableResourcesEnabled: true,
			initialGuaranteed:                  "",
			initialBurstable:                   "",
			expectedGuaranteed:                 strconv.FormatInt(384*1024*1024, 10), // Guaranteed 128Mi + Burstable (128Mi spec + 128Mi DRA) = 384Mi
			expectedBurstable:                  strconv.FormatInt(256*1024*1024, 10), // Burstable 128Mi spec + 128Mi DRA = 256Mi
		},
		{
			name: "writes memory min with pod-level resources",
			pods: []*v1.Pod{
				{
					ObjectMeta: metav1.ObjectMeta{UID: "12345678", Name: "guaranteed-pod", Namespace: "test"},
					Spec: v1.PodSpec{
						Containers: []v1.Container{
							{
								Name:  "foo",
								Image: "busybox",
								Resources: v1.ResourceRequirements{
									Requests: v1.ResourceList{
										v1.ResourceMemory: resource.MustParse("128Mi"),
										v1.ResourceCPU:    resource.MustParse("1"),
									},
									Limits: v1.ResourceList{
										v1.ResourceMemory: resource.MustParse("128Mi"),
										v1.ResourceCPU:    resource.MustParse("1"),
									},
								},
							},
						},
					},
				},
				{
					ObjectMeta: metav1.ObjectMeta{UID: "87654321", Name: "burstable-pod-pod-level", Namespace: "test"},
					Spec: v1.PodSpec{
						Resources: &v1.ResourceRequirements{
							Requests: v1.ResourceList{
								v1.ResourceMemory: resource.MustParse("512Mi"),
							},
						},
						Containers: []v1.Container{
							{
								Name:  "foo",
								Image: "busybox",
								Resources: v1.ResourceRequirements{
									Requests: v1.ResourceList{
										v1.ResourceMemory: resource.MustParse("128Mi"),
										v1.ResourceCPU:    resource.MustParse("1"),
									},
									Limits: v1.ResourceList{
										v1.ResourceMemory: resource.MustParse("256Mi"),
										v1.ResourceCPU:    resource.MustParse("2"),
									},
								},
							},
						},
					},
					Status: v1.PodStatus{
						ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
							{
								ContainerName: "",
								Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("128Mi")},
								Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("128Mi")},
							},
							{
								ContainerName: "foo",
								Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("128Mi")},
							},
						},
					},
				},
			},
			draNodeAllocatableResourcesEnabled: true,
			podLevelResourcesEnabled:           true,
			initialGuaranteed:                  "",
			initialBurstable:                   "",
			expectedGuaranteed:                 strconv.FormatInt(640*1024*1024, 10), // Guaranteed 128Mi + Burstable pod-level 512Mi = 640Mi
			expectedBurstable:                  strconv.FormatInt(512*1024*1024, 10), // Burstable pod-level 512Mi
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if !tc.podLevelResourcesEnabled {
				featuregatetesting.SetFeatureGateEmulationVersionDuringTest(t, utilfeature.DefaultFeatureGate, version.MustParse("1.37"))
			}
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.DRANodeAllocatableResources, tc.draNodeAllocatableResourcesEnabled)
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.PodLevelResources, tc.podLevelResourcesEnabled)
			logger, _ := ktesting.NewTestContext(t)
			m, err := createTestQOSContainerManager(logger)
			require.NoError(t, err)
			// Set memory reservation policy to TieredReservation to enable memory.min
			m.memoryReservationPolicy = kubeletconfig.TieredReservationMemoryReservationPolicy
			m.activePods = func() []*v1.Pod { return tc.pods }

			guaranteedUnified := map[string]string{}
			if tc.initialGuaranteed != "" {
				guaranteedUnified[Cgroup2MemoryMin] = tc.initialGuaranteed
			}
			burstableUnified := map[string]string{}
			if tc.initialBurstable != "" {
				burstableUnified[Cgroup2MemoryLow] = tc.initialBurstable
			}

			qosConfigs := map[v1.PodQOSClass]*CgroupConfig{
				v1.PodQOSGuaranteed: {
					Name: m.qosContainersInfo.Guaranteed,
					ResourceParameters: &ResourceConfig{
						Unified: guaranteedUnified,
					},
				},
				v1.PodQOSBurstable: {
					Name: m.qosContainersInfo.Burstable,
					ResourceParameters: &ResourceConfig{
						Unified: burstableUnified,
					},
				},
				v1.PodQOSBestEffort: {
					Name:               m.qosContainersInfo.BestEffort,
					ResourceParameters: &ResourceConfig{},
				},
			}

			m.setMemoryQoS(logger, qosConfigs)

			assert.Equal(t, tc.expectedGuaranteed, qosConfigs[v1.PodQOSGuaranteed].ResourceParameters.Unified[Cgroup2MemoryMin])
			assert.Equal(t, tc.expectedBurstable, qosConfigs[v1.PodQOSGuaranteed].ResourceParameters.Unified[Cgroup2MemoryLow])
			assert.Equal(t, tc.expectedBurstable, qosConfigs[v1.PodQOSBurstable].ResourceParameters.Unified[Cgroup2MemoryLow])
			assert.NotContains(t, qosConfigs[v1.PodQOSBurstable].ResourceParameters.Unified, Cgroup2MemoryMin)
			assert.Empty(t, qosConfigs[v1.PodQOSBestEffort].ResourceParameters.Unified)
		})
	}
}

func TestQoSContainerManagerInitQOSCgroupsResetsMemoryProtection(t *testing.T) {
	if !libcontainercgroups.IsCgroup2UnifiedMode() {
		t.Skip("memory protection configuration requires cgroup v2")
	}

	for _, tc := range []struct {
		name                        string
		policy                      kubeletconfig.MemoryReservationPolicy
		memoryQoS                   bool
		nodeMemoryReservationPolicy bool
		wantBurstableMin            string
		wantBurstableLow            string
		wantRootReset               bool
	}{
		{
			name:             "none policy",
			policy:           kubeletconfig.NoneMemoryReservationPolicy,
			memoryQoS:        true,
			wantBurstableMin: "0",
			wantBurstableLow: "0",
			wantRootReset:    true,
		},
		{
			name:             "MemoryQoS disabled",
			policy:           kubeletconfig.TieredReservationMemoryReservationPolicy,
			wantBurstableMin: "0",
			wantBurstableLow: "0",
			wantRootReset:    true,
		},
		{
			name:             "TieredReservation clears Burstable memory.min",
			policy:           kubeletconfig.TieredReservationMemoryReservationPolicy,
			memoryQoS:        true,
			wantBurstableMin: "0",
		},
		{
			name:                        "Soft does not reset startup cgroups",
			policy:                      kubeletconfig.SoftMemoryReservationPolicy,
			memoryQoS:                   true,
			nodeMemoryReservationPolicy: true,
		},
		{
			name:                        "Hard does not reset startup cgroups",
			policy:                      kubeletconfig.HardMemoryReservationPolicy,
			memoryQoS:                   true,
			nodeMemoryReservationPolicy: true,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			logger, _ := ktesting.NewTestContext(t)
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.MemoryQoS, tc.memoryQoS)
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.NodeMemoryReservationPolicy, tc.nodeMemoryReservationPolicy)
			fakeCM := &fakeCgroupManager{}
			cgroupRoot := NewCgroupName(ParseCgroupfsToCgroupName("/"), defaultNodeAllocatableCgroupName)
			m := &qosContainerManagerImpl{
				cgroupManager:           fakeCM,
				cgroupRoot:              cgroupRoot,
				memoryReservationPolicy: tc.policy,
			}

			require.NoError(t, m.initQOSCgroups(logger))

			burstableConfig := findCgroupConfig(fakeCM.snapshotCreated(), m.qosContainersInfo.Burstable)
			require.NotNil(t, burstableConfig, "missing Burstable cgroup config")
			assert.Equal(t, tc.wantBurstableMin, burstableConfig.ResourceParameters.Unified[Cgroup2MemoryMin])
			assert.Equal(t, tc.wantBurstableLow, burstableConfig.ResourceParameters.Unified[Cgroup2MemoryLow])

			// Guaranteed QoS uses the kubepods root cgroup.
			rootConfig := findCgroupConfig(fakeCM.snapshotUpdates(), m.qosContainersInfo.Guaranteed)
			if tc.wantRootReset {
				require.NotNil(t, rootConfig, "missing root cgroup reset")
				assert.Equal(t, "0", rootConfig.ResourceParameters.Unified[Cgroup2MemoryMin])
				assert.Equal(t, "0", rootConfig.ResourceParameters.Unified[Cgroup2MemoryLow])
			} else {
				assert.Nil(t, rootConfig, "root cgroup should not be reset during startup")
			}
		})
	}
}

func TestQoSContainerManagerUpdateCgroupsMemoryReservationPolicy(t *testing.T) {
	if !libcontainercgroups.IsCgroup2UnifiedMode() {
		t.Skip("memory protection configuration requires cgroup v2")
	}

	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.MemoryQoS, true)
	kubeletmetrics.Register()

	const (
		guaranteedRequests = int64(128 * 1024 * 1024)
		burstableRequests  = int64(384 * 1024 * 1024)
		allRequests        = guaranteedRequests + burstableRequests
	)
	for _, tc := range []struct {
		name                      string
		policy                    kubeletconfig.MemoryReservationPolicy
		draNodeAllocatableEnabled bool
		podOverhead               v1.ResourceList
		rootMin                   string
		rootLow                   string
		burstMin                  string
		burstLow                  string
		metricMin                 float64
		metricLow                 float64
	}{
		{name: "none", policy: kubeletconfig.NoneMemoryReservationPolicy},
		{name: "soft", policy: kubeletconfig.SoftMemoryReservationPolicy, rootMin: "0", rootLow: strconv.FormatInt(allRequests, 10), burstMin: "0", burstLow: strconv.FormatInt(burstableRequests, 10), metricLow: float64(allRequests)},
		{name: "hard", policy: kubeletconfig.HardMemoryReservationPolicy, rootMin: strconv.FormatInt(allRequests, 10), rootLow: "0", burstMin: strconv.FormatInt(burstableRequests, 10), burstLow: "0", metricMin: float64(allRequests)},
		{
			name:                      "soft-with-dra",
			policy:                    kubeletconfig.SoftMemoryReservationPolicy,
			draNodeAllocatableEnabled: true,
			rootMin:                   "0",
			rootLow:                   strconv.FormatInt(608*1024*1024, 10),
			burstMin:                  "0",
			burstLow:                  strconv.FormatInt(448*1024*1024, 10),
			metricLow:                 608 * 1024 * 1024,
		},
		{
			name:                      "hard-with-dra",
			policy:                    kubeletconfig.HardMemoryReservationPolicy,
			draNodeAllocatableEnabled: true,
			rootMin:                   strconv.FormatInt(608*1024*1024, 10),
			rootLow:                   "0",
			burstMin:                  strconv.FormatInt(448*1024*1024, 10),
			burstLow:                  "0",
			metricMin:                 608 * 1024 * 1024,
		},
		{
			name:        "soft-with-runtimeclass-overhead",
			policy:      kubeletconfig.SoftMemoryReservationPolicy,
			podOverhead: v1.ResourceList{v1.ResourceMemory: resource.MustParse("16Mi")},
			rootMin:     "0",
			rootLow:     strconv.FormatInt(560*1024*1024, 10),
			burstMin:    "0",
			burstLow:    strconv.FormatInt(416*1024*1024, 10),
			metricLow:   560 * 1024 * 1024,
		},
		{
			name:        "hard-with-runtimeclass-overhead",
			policy:      kubeletconfig.HardMemoryReservationPolicy,
			podOverhead: v1.ResourceList{v1.ResourceMemory: resource.MustParse("16Mi")},
			rootMin:     strconv.FormatInt(560*1024*1024, 10),
			rootLow:     "0",
			burstMin:    strconv.FormatInt(416*1024*1024, 10),
			burstLow:    "0",
			metricMin:   560 * 1024 * 1024,
		},
		{
			name:      "tiered",
			policy:    kubeletconfig.TieredReservationMemoryReservationPolicy,
			rootLow:   strconv.FormatInt(burstableRequests, 10),
			burstLow:  strconv.FormatInt(burstableRequests, 10),
			metricMin: float64(guaranteedRequests),
			metricLow: float64(burstableRequests),
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.DRANodeAllocatableResources, tc.draNodeAllocatableEnabled)
			// Keep DRA allocations in the fixtures to also verify they are ignored when the gate is disabled.
			pods := activeTestPods()
			pods[0].Status.ExtraNodeAllocatableResources = []v1.ExtraNodeAllocatableResource{{
				Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("32Mi")},
			}}
			pods[1].Status.ExtraNodeAllocatableResources = []v1.ExtraNodeAllocatableResource{{
				Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("64Mi")},
			}}
			for _, pod := range pods {
				pod.Spec.Overhead = tc.podOverhead
			}
			logger, _ := ktesting.NewTestContext(t)
			fakeCM := &fakeCgroupManager{}
			cgroupRoot := NewCgroupName(ParseCgroupfsToCgroupName("/"), defaultNodeAllocatableCgroupName)
			m := &qosContainerManagerImpl{
				cgroupManager:           fakeCM,
				cgroupRoot:              cgroupRoot,
				activePods:              func() []*v1.Pod { return pods },
				sourcesReady:            allSourcesReady(),
				memoryReservationPolicy: tc.policy,
				qosContainersInfo: QOSContainersInfo{
					Guaranteed: cgroupRoot,
					Burstable:  NewCgroupName(cgroupRoot, "burstable"),
					BestEffort: NewCgroupName(cgroupRoot, "besteffort"),
				},
			}

			kubeletmetrics.MemoryQoSNodeMemoryMinBytes.Set(0)
			kubeletmetrics.MemoryQoSNodeMemoryLowBytes.Set(0)

			require.NoError(t, m.UpdateCgroups(logger))

			updates := fakeCM.snapshotUpdates()
			// Guaranteed QoS uses the kubepods root cgroup, which also receives the aggregate metrics.
			rootConfig := findCgroupConfig(updates, cgroupRoot)
			require.NotNil(t, rootConfig, "missing root cgroup update")
			burstConfig := findCgroupConfig(updates, m.qosContainersInfo.Burstable)
			require.NotNil(t, burstConfig, "missing burstable cgroup update")
			root := rootConfig.ResourceParameters.Unified
			burst := burstConfig.ResourceParameters.Unified
			if tc.policy != kubeletconfig.TieredReservationMemoryReservationPolicy {
				assert.Equal(t, tc.rootMin, root[Cgroup2MemoryMin])
			}
			assert.Equal(t, tc.rootLow, root[Cgroup2MemoryLow])
			assert.Equal(t, tc.burstMin, burst[Cgroup2MemoryMin])
			assert.Equal(t, tc.burstLow, burst[Cgroup2MemoryLow])

			metricMin, err := testutil.GetGaugeMetricValue(kubeletmetrics.MemoryQoSNodeMemoryMinBytes)
			require.NoError(t, err)
			metricLow, err := testutil.GetGaugeMetricValue(kubeletmetrics.MemoryQoSNodeMemoryLowBytes)
			require.NoError(t, err)
			assert.InDelta(t, tc.metricMin, metricMin, 0)
			assert.InDelta(t, tc.metricLow, metricLow, 0)
		})
	}
}

func findCgroupConfig(configs []*CgroupConfig, name CgroupName) *CgroupConfig {
	for _, config := range configs {
		if config.Name.ToCgroupfs() == name.ToCgroupfs() {
			return config
		}
	}
	return nil
}

// fakeCgroupManager is used because Start() requires a functional
// CgroupManager. All methods are stubbed so that Start() can
// complete successfully without using real cgroups.
type fakeCgroupManager struct {
	mutex   sync.Mutex
	created []*CgroupConfig
	updates []*CgroupConfig
	exists  bool
	// cpuShares is what GetCgroupConfig() returns, by cgroupfs name.
	cpuShares map[string]uint64
}

// Update() is the observation point for this test.
// Capture the updated cgroup config so it can be validated.
func (f *fakeCgroupManager) Update(_ klog.Logger, config *CgroupConfig) error {
	f.mutex.Lock()
	defer f.mutex.Unlock()

	copiedConfig := *config
	f.updates = append(f.updates, &copiedConfig)
	return nil
}

// Create() must succeed for Start() to construct QoS cgroups.
// We do not assert on Create() behavior in this test.
func (f *fakeCgroupManager) Create(_ klog.Logger, config *CgroupConfig) error {
	f.mutex.Lock()
	defer f.mutex.Unlock()

	copiedConfig := *config
	f.created = append(f.created, &copiedConfig)
	return nil
}

func (f *fakeCgroupManager) snapshotCreated() []*CgroupConfig {
	f.mutex.Lock()
	defer f.mutex.Unlock()
	return append([]*CgroupConfig(nil), f.created...)
}

func (f *fakeCgroupManager) snapshotUpdates() []*CgroupConfig {
	f.mutex.Lock()
	defer f.mutex.Unlock()
	return append([]*CgroupConfig(nil), f.updates...)
}

func (f *fakeCgroupManager) Destroy(_ klog.Logger, _ *CgroupConfig) error { return nil }
func (f *fakeCgroupManager) Validate(_ CgroupName) error                  { return nil }
func (f *fakeCgroupManager) Exists(_ CgroupName) bool                     { return f.exists }
func (f *fakeCgroupManager) Name(name CgroupName) string                  { return name.ToCgroupfs() }
func (f *fakeCgroupManager) CgroupName(name string) CgroupName {
	return ParseCgroupfsToCgroupName(name)
}
func (f *fakeCgroupManager) Pids(_ klog.Logger, _ CgroupName) []int { return nil }
func (f *fakeCgroupManager) ReduceCPULimits(_ klog.Logger, _ CgroupName) error {
	return nil
}
func (f *fakeCgroupManager) MemoryUsage(_ CgroupName) (int64, error) { return int64(0), nil }
func (f *fakeCgroupManager) GetCgroupConfig(name CgroupName, _ v1.ResourceName) (*ResourceConfig, error) {
	shares, ok := f.cpuShares[name.ToCgroupfs()]
	if !ok {
		return nil, fmt.Errorf("no CPU config for cgroup %v", name)
	}
	return &ResourceConfig{CPUShares: &shares}, nil
}
func (f *fakeCgroupManager) SetCgroupConfig(_ klog.Logger, _ CgroupName, _ *ResourceConfig) error {
	return nil
}
func (f *fakeCgroupManager) Version() int { return 1 }

// TestQOSCPUConfigUpdate verifies that UpdateCgroups() computes and
// updates the correct CPU shares for each QoS class based on the
// currently active pods.
func TestQOSCPUConfigUpdate(t *testing.T) {

	// Guaranteed QoS uses fixed CPU shares (requests == limits), so they are not
	// recalculated. BestEffort always uses MinShares, and only Burstable CPU shares
	// depend on aggregate burstable CPU requests.

	tests := []struct {
		name                       string
		testPods                   ActivePodsFunc
		expectedBurstableCPUShares uint64 // Recalculation will be done only for Burstable QoS class
	}{
		{
			name: "guaranteed-pods-only",
			testPods: func() []*v1.Pod {
				return []*v1.Pod{

					{
						ObjectMeta: metav1.ObjectMeta{
							UID:       types.UID(uuid.NewUUID()),
							Name:      "guaranteed-pod",
							Namespace: "test",
						},
						Spec: v1.PodSpec{
							Containers: []v1.Container{
								{
									Name:  "foo",
									Image: "busybox",
									Resources: v1.ResourceRequirements{
										Requests: v1.ResourceList{
											v1.ResourceCPU:    resource.MustParse("1"),
											v1.ResourceMemory: resource.MustParse("128Mi"),
										},
										Limits: v1.ResourceList{
											v1.ResourceCPU:    resource.MustParse("1"),
											v1.ResourceMemory: resource.MustParse("128Mi"),
										},
									},
								},
							},
						},
					},
				}
			},
			// MinShares will be given to the Burstable QoS class since kubelet
			// creates all QoS cgroups regardless of whether pods of that class exist.
			expectedBurstableCPUShares: MinShares,
		},
		{
			name: "burstable-pods-only",
			testPods: func() []*v1.Pod {
				return []*v1.Pod{
					{
						ObjectMeta: metav1.ObjectMeta{
							UID:       types.UID(uuid.NewUUID()),
							Name:      "burstable-pod",
							Namespace: "test",
						},
						Spec: v1.PodSpec{
							Containers: []v1.Container{
								{
									Name:  "foo",
									Image: "busybox",
									Resources: v1.ResourceRequirements{
										Requests: v1.ResourceList{
											v1.ResourceCPU:    resource.MustParse("1"),
											v1.ResourceMemory: resource.MustParse("128Mi"),
										},
										Limits: v1.ResourceList{
											v1.ResourceCPU:    resource.MustParse("2"),
											v1.ResourceMemory: resource.MustParse("256Mi"),
										},
									},
								},
							},
						},
					},
				}
			},
			// 1 CPU Resource = 1024 CPU Shares
			expectedBurstableCPUShares: 1024,
		},
		{
			name: "besteffort-pods-only",
			testPods: func() []*v1.Pod {
				return []*v1.Pod{
					{
						ObjectMeta: metav1.ObjectMeta{
							UID:       types.UID(uuid.NewUUID()),
							Name:      "besteffort-pod",
							Namespace: "test",
						},
						Spec: v1.PodSpec{
							Containers: []v1.Container{
								{
									Name:  "foo",
									Image: "busybox",
								},
							},
						},
					},
				}
			},
			expectedBurstableCPUShares: MinShares,
		},
		{
			name: "guaranteed-and-burstable-pods",
			testPods: func() []*v1.Pod {
				return []*v1.Pod{
					{
						ObjectMeta: metav1.ObjectMeta{
							UID:       types.UID(uuid.NewUUID()),
							Name:      "guaranteed-pod",
							Namespace: "test",
						},
						Spec: v1.PodSpec{
							Containers: []v1.Container{
								{
									Name:  "foo",
									Image: "busybox",
									Resources: v1.ResourceRequirements{
										Requests: v1.ResourceList{
											v1.ResourceCPU:    resource.MustParse("1"),
											v1.ResourceMemory: resource.MustParse("128Mi"),
										},
										Limits: v1.ResourceList{
											v1.ResourceCPU:    resource.MustParse("1"),
											v1.ResourceMemory: resource.MustParse("128Mi"),
										},
									},
								},
							},
						},
					},
					{
						ObjectMeta: metav1.ObjectMeta{
							UID:       types.UID(uuid.NewUUID()),
							Name:      "burstable-pod",
							Namespace: "test",
						},
						Spec: v1.PodSpec{
							Containers: []v1.Container{
								{
									Name:  "foo",
									Image: "busybox",
									Resources: v1.ResourceRequirements{
										Requests: v1.ResourceList{
											v1.ResourceCPU:    resource.MustParse("1"),
											v1.ResourceMemory: resource.MustParse("128Mi"),
										},
										Limits: v1.ResourceList{
											v1.ResourceCPU:    resource.MustParse("2"),
											v1.ResourceMemory: resource.MustParse("256Mi"),
										},
									},
								},
							},
						},
					},
				}
			},
			expectedBurstableCPUShares: 1024,
		},
		{
			name: "besteffort-and-burstable-pods",
			testPods: func() []*v1.Pod {
				return []*v1.Pod{
					{
						ObjectMeta: metav1.ObjectMeta{
							UID:       types.UID(uuid.NewUUID()),
							Name:      "besteffort-pod",
							Namespace: "test",
						},
						Spec: v1.PodSpec{
							Containers: []v1.Container{
								{
									Name:  "foo",
									Image: "busybox",
								},
							},
						},
					},
					{
						ObjectMeta: metav1.ObjectMeta{
							UID:       types.UID(uuid.NewUUID()),
							Name:      "burstable-pod",
							Namespace: "test",
						},
						Spec: v1.PodSpec{
							Containers: []v1.Container{
								{
									Name:  "foo",
									Image: "busybox",
									Resources: v1.ResourceRequirements{
										Requests: v1.ResourceList{
											v1.ResourceCPU:    resource.MustParse("1"),
											v1.ResourceMemory: resource.MustParse("128Mi"),
										},
										Limits: v1.ResourceList{
											v1.ResourceCPU:    resource.MustParse("2"),
											v1.ResourceMemory: resource.MustParse("256Mi"),
										},
									},
								},
							},
						},
					},
				}
			},
			expectedBurstableCPUShares: 1024,
		},
	}

	for _, testCase := range tests {

		t.Run(testCase.name, func(t *testing.T) {

			logger, ctx := ktesting.NewTestContext(t)

			testContainerManager, err := createTestQOSContainerManager(logger)
			if err != nil {
				t.Fatalf("Unable to create Test Qos Container Manager: %s", err)
				return
			}

			fakecgroupManager := &fakeCgroupManager{}
			testContainerManager.cgroupManager = fakecgroupManager

			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			err = testContainerManager.Start(ctx, func() v1.ResourceList { return v1.ResourceList{} }, testCase.testPods, allSourcesReady())

			if err != nil {
				t.Fatalf("Start() failed: %s", err)
			}

			// UpdateCgroups() is expected to update all QoS cgroups on each call
			// based on the current active pod set.
			err = testContainerManager.UpdateCgroups(logger)
			if err != nil {
				t.Fatalf("Error in UpdateCgroups(): %s", err)
			}
			cancel()

			// UpdateCgroups() may also be running in the background reconciliation loop (because of Start()).
			// Retry until a consistent snapshot containing all QoS cgroup updates is observed.
			//
			// A small bounded retry count is sufficient here because UpdateCgroups()
			// is synchronous and expected to complete quickly. This avoids test flakiness
			// without risking an unbounded wait.
			maxRetryAttempts := 5

			var (
				foundBurstable  bool
				foundBestEffort bool
				foundGuaranteed bool
			)

			for i := 0; i < maxRetryAttempts; i++ {

				// These flags will be used to check whether UpdateCgroups()
				// is updating the CPU shares for all QoS classes (cgroups)
				foundBurstable = false
				foundBestEffort = false
				foundGuaranteed = false

				// Start() initiates a background UpdateCgroups() goroutine which may
				// still be running. Take a snapshot to avoid observing updates from
				// the background UpdateCgroups() instead of the explicit UpdateCgroups() call.
				fakecgroupManager.mutex.Lock()
				updates := append([]*CgroupConfig(nil), fakecgroupManager.updates...)
				fakecgroupManager.mutex.Unlock()

				for _, config := range updates {

					if strings.HasSuffix(config.Name.ToCgroupfs(), "burstable") {
						foundBurstable = true
						if *config.ResourceParameters.CPUShares != testCase.expectedBurstableCPUShares {
							t.Fatalf("Expected CPU Shares for Burstable: %d Got: %d", testCase.expectedBurstableCPUShares, *config.ResourceParameters.CPUShares)
						}
						continue
					}

					if strings.HasSuffix(config.Name.ToCgroupfs(), "besteffort") {
						foundBestEffort = true
						if *config.ResourceParameters.CPUShares != MinShares {
							t.Fatalf("Expected CPU Shares for BestEffort: %d Got: %d", MinShares, *config.ResourceParameters.CPUShares)
						}
						continue
					}

					if config.Name.ToCgroupfs() == testContainerManager.cgroupRoot.ToCgroupfs() {
						foundGuaranteed = true
						if config.ResourceParameters != nil && config.ResourceParameters.CPUShares != nil {
							t.Fatalf("Expected CPU Shares for Guaranteed: <nil>, Got: %d", *config.ResourceParameters.CPUShares)
						}
					}
				}

				if foundBurstable && foundBestEffort && foundGuaranteed {
					break
				}

				time.Sleep(time.Millisecond * 10)
			}

			if !foundBurstable || !foundBestEffort || !foundGuaranteed {

				t.Fatalf(
					"did not observe all QoS cgroup updates after %d retries (guaranteed=%v, burstable=%v, besteffort=%v)",
					maxRetryAttempts, foundGuaranteed, foundBurstable, foundBestEffort,
				)
			}
		})
	}
}

func TestQOSCPUConfigUpdateSourcesReady(t *testing.T) {
	// activeTestPods() has Burstable pods requesting 3 CPUs in total.
	const podShares = uint64(3 * SharesPerCPU)

	for _, tc := range []struct {
		name          string
		sourcesReady  bool
		readyLate     bool // the sources become ready right after the pods were listed
		pods          []*v1.Pod
		currentShares uint64  // 0 means it can't be read
		wantShares    *uint64 // nil means the current value is kept
	}{
		{
			name:          "not ready, no pods yet: keep",
			currentShares: podShares,
		},
		{
			name:          "not ready, some pods missing: keep",
			pods:          activeTestPods(),
			currentShares: podShares + 1,
		},
		{
			name:          "not ready, pods need more: raise",
			pods:          activeTestPods(),
			currentShares: MinShares,
			wantShares:    new(podShares),
		},
		{
			name:          "ready only after listing the pods: keep",
			readyLate:     true,
			currentShares: podShares,
		},
		{
			name:       "not ready, current value unknown: use the known pods",
			pods:       activeTestPods(),
			wantShares: new(podShares),
		},
		{
			name:          "ready, pods need less: lower",
			sourcesReady:  true,
			pods:          activeTestPods(),
			currentShares: podShares + 1,
			wantShares:    new(podShares),
		},
		{
			name:          "ready, no pods: lower to the minimum",
			sourcesReady:  true,
			currentShares: podShares,
			wantShares:    new(uint64(MinShares)),
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			logger, _ := ktesting.NewTestContext(t)
			cgroupRoot := NewCgroupName(RootCgroupName, defaultNodeAllocatableCgroupName)
			burstableName := NewCgroupName(cgroupRoot, "burstable")
			fakeCM := &fakeCgroupManager{cpuShares: map[string]uint64{}}
			if tc.currentShares != 0 {
				fakeCM.cpuShares[burstableName.ToCgroupfs()] = tc.currentShares
			}
			ready := tc.sourcesReady
			m := &qosContainerManagerImpl{
				cgroupManager: fakeCM,
				activePods: func() []*v1.Pod {
					ready = ready || tc.readyLate
					return tc.pods
				},
				sourcesReady: config.NewSourcesReady(func(sets.Set[string]) bool { return ready }),
				qosContainersInfo: QOSContainersInfo{
					Guaranteed: cgroupRoot,
					Burstable:  burstableName,
					BestEffort: NewCgroupName(cgroupRoot, "besteffort"),
				},
			}

			require.NoError(t, m.UpdateCgroups(logger))

			updates := fakeCM.snapshotUpdates()
			burstable := findCgroupConfig(updates, m.qosContainersInfo.Burstable)
			require.NotNil(t, burstable, "missing Burstable cgroup update")
			assert.Equal(t, tc.wantShares, burstable.ResourceParameters.CPUShares)
			bestEffort := findCgroupConfig(updates, m.qosContainersInfo.BestEffort)
			require.NotNil(t, bestEffort, "missing BestEffort cgroup update")
			assert.Equal(t, new(uint64(MinShares)), bestEffort.ResourceParameters.CPUShares)
		})
	}
}

func TestInitQOSCgroupsCPUShares(t *testing.T) {
	for _, exists := range []bool{false, true} {
		t.Run(fmt.Sprintf("exists=%v", exists), func(t *testing.T) {
			logger, _ := ktesting.NewTestContext(t)
			fakeCM := &fakeCgroupManager{exists: exists}
			m := &qosContainerManagerImpl{
				cgroupManager:           fakeCM,
				cgroupRoot:              NewCgroupName(RootCgroupName, defaultNodeAllocatableCgroupName),
				memoryReservationPolicy: kubeletconfig.NoneMemoryReservationPolicy,
			}

			require.NoError(t, m.initQOSCgroups(logger))

			// A new cgroup starts at the minimum, an existing one keeps its value.
			configs, want := fakeCM.snapshotCreated(), new(uint64(MinShares))
			if exists {
				configs, want = fakeCM.snapshotUpdates(), nil
			}
			burstable := findCgroupConfig(configs, m.qosContainersInfo.Burstable)
			require.NotNil(t, burstable, "missing Burstable cgroup config")
			assert.Equal(t, want, burstable.ResourceParameters.CPUShares)
		})
	}
}

func TestSetHugePagesConfig(t *testing.T) {
	// setHugePagesUnbounded (in setHugePagesConfig) only fills in the page sizes the host supports.
	if !sets.New(libcontainercgroups.HugePageSizes()...).HasAll("2MB", "1GB") {
		t.Skip("needs 2MB and 1GB hugepage support on the host")
	}
	hp2Mi := v1.ResourceName("hugepages-2Mi")
	hp1Gi := v1.ResourceName("hugepages-1Gi")
	const pageSizeBytes2Mi = int64(2 * 1024 * 1024)
	const pageSizeBytes1Gi = int64(1024 * 1024 * 1024)
	const unbounded = int64(1 << 62)

	type perSize struct {
		pageSize int64
		expected int64
	}

	testCases := []struct {
		name                   string
		allocatable            v1.ResourceList
		enforcePodsAllocatable bool
		reservedHugePages      sets.Set[v1.ResourceName]
		guaranteed             []perSize
		burstable              []perSize
		bestEffort             []perSize
	}{
		{
			name: "reserved hugepages with enforce=[pods]: Guaranteed gets capped, others unbounded",
			allocatable: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("8"),
				v1.ResourceMemory: resource.MustParse("16Gi"),
				hp2Mi:             resource.MustParse("64Mi"),
				hp1Gi:             resource.MustParse("2Gi"),
			},
			enforcePodsAllocatable: true,
			reservedHugePages:      sets.New(hp2Mi, hp1Gi),
			guaranteed: []perSize{
				{pageSizeBytes2Mi, 64 * 1024 * 1024},
				{pageSizeBytes1Gi, 2 * 1024 * 1024 * 1024},
			},
			burstable:  []perSize{{pageSizeBytes2Mi, unbounded}, {pageSizeBytes1Gi, unbounded}},
			bestEffort: []perSize{{pageSizeBytes2Mi, unbounded}, {pageSizeBytes1Gi, unbounded}},
		},
		{
			name: "no hugepages reserved: all tiers unbounded, retain backward compatibility",
			allocatable: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("8"),
				v1.ResourceMemory: resource.MustParse("16Gi"),
			},
			enforcePodsAllocatable: true,
			guaranteed:             []perSize{{pageSizeBytes2Mi, unbounded}},
			burstable:              []perSize{{pageSizeBytes2Mi, unbounded}},
			bestEffort:             []perSize{{pageSizeBytes2Mi, unbounded}},
		},
		{
			name: "hugepages-2Mi: 0 in allocatable, nothing reserved: all tiers unbounded",
			allocatable: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("8"),
				v1.ResourceMemory: resource.MustParse("16Gi"),
				// cadvisor reports every supported page size, with 0 when none are pre-allocated
				hp2Mi: resource.MustParse("0"),
			},
			enforcePodsAllocatable: true,
			guaranteed:             []perSize{{pageSizeBytes2Mi, unbounded}, {pageSizeBytes1Gi, unbounded}},
			burstable:              []perSize{{pageSizeBytes2Mi, unbounded}, {pageSizeBytes1Gi, unbounded}},
			bestEffort:             []perSize{{pageSizeBytes2Mi, unbounded}, {pageSizeBytes1Gi, unbounded}},
		},
		{
			name: "hugepages reserved but enforce=[] (none): all tiers unbounded",
			allocatable: v1.ResourceList{
				v1.ResourceCPU:    resource.MustParse("8"),
				v1.ResourceMemory: resource.MustParse("16Gi"),
				hp2Mi:             resource.MustParse("64Mi"),
			},
			enforcePodsAllocatable: false,
			reservedHugePages:      sets.New(hp2Mi),
			guaranteed:             []perSize{{pageSizeBytes2Mi, unbounded}},
			burstable:              []perSize{{pageSizeBytes2Mi, unbounded}},
			bestEffort:             []perSize{{pageSizeBytes2Mi, unbounded}},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			m := &qosContainerManagerImpl{
				getNodeAllocatable: func() v1.ResourceList {
					return tc.allocatable
				},
				enforcePodsAllocatable: tc.enforcePodsAllocatable,
				reservedHugePages:      tc.reservedHugePages,
			}

			configs := map[v1.PodQOSClass]*CgroupConfig{
				v1.PodQOSGuaranteed: {ResourceParameters: &ResourceConfig{}},
				v1.PodQOSBurstable:  {ResourceParameters: &ResourceConfig{}},
				v1.PodQOSBestEffort: {ResourceParameters: &ResourceConfig{}},
			}

			err := m.setHugePagesConfig(configs)
			require.NoError(t, err)

			checkLimits := func(qos v1.PodQOSClass, checks []perSize) {
				t.Helper()
				hpl := configs[qos].ResourceParameters.HugePageLimit
				require.NotNil(t, hpl, "%s HugePageLimit should not be nil", qos)
				for _, c := range checks {
					got, ok := hpl[c.pageSize]
					assert.True(t, ok, "%s should have entry for page size %d", qos, c.pageSize)
					assert.Equal(t, c.expected, got, "%s page size %d limit mismatch", qos, c.pageSize)
				}
			}

			checkLimits(v1.PodQOSGuaranteed, tc.guaranteed)
			checkLimits(v1.PodQOSBurstable, tc.burstable)
			checkLimits(v1.PodQOSBestEffort, tc.bestEffort)
		})
	}
}
