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

package cpumanager

import (
	"fmt"
	"log"
	"os"
	"testing"

	"github.com/stretchr/testify/require"

	v1 "k8s.io/api/core/v1"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	"k8s.io/component-base/metrics/legacyregistry"
	"k8s.io/component-base/metrics/testutil"
	"k8s.io/klog/v2/ktesting"
	pkgfeatures "k8s.io/kubernetes/pkg/features"
	"k8s.io/kubernetes/pkg/kubelet/cm/admission"
	"k8s.io/kubernetes/pkg/kubelet/cm/containermap"
	"k8s.io/kubernetes/pkg/kubelet/cm/cpumanager/state"
	"k8s.io/kubernetes/pkg/kubelet/cm/cpumanager/topology"
	"k8s.io/kubernetes/pkg/kubelet/cm/topologymanager"
	"k8s.io/kubernetes/pkg/kubelet/lifecycle"
	"k8s.io/kubernetes/pkg/kubelet/metrics"
	"k8s.io/utils/cpuset"
)

// mainTB adapts TestMain to the minimal interface the feature gate test
// helpers need. The cleanups restoring the gates are collected instead of
// being deferred to the end of a test, so they can be run as soon as the
// metrics are registered.
type mainTB struct {
	cleanups []func()
}

func (tb *mainTB) Cleanup(f func())                  { tb.cleanups = append(tb.cleanups, f) }
func (tb *mainTB) Helper()                           {}
func (tb *mainTB) Name() string                      { return "TestMain" }
func (tb *mainTB) Logf(format string, args ...any)   { log.Printf(format, args...) }
func (tb *mainTB) Error(args ...any)                 { tb.Fatal(args...) }
func (tb *mainTB) Errorf(format string, args ...any) { tb.Fatalf(format, args...) }
func (tb *mainTB) Fatal(args ...any)                 { log.Fatal(args...) }
func (tb *mainTB) Fatalf(format string, args ...any) { log.Fatalf(format, args...) }

// restore runs the collected cleanups in reverse order, the way testing does.
func (tb *mainTB) restore() {
	for i := len(tb.cleanups) - 1; i >= 0; i-- {
		tb.cleanups[i]()
	}
	tb.cleanups = nil
}

// TestMain makes sure every metric asserted on in this package exists before
// any test runs.
// metrics.Register is guarded by a sync.Once and registers the resource
// manager metrics only when PodLevelResourceManagers is enabled.
// So without this the first test calling metrics.Register decides which
// metrics are registered and exist.
// (an unregistered metric silently discards every update and always reads back zero)
func TestMain(m *testing.M) {
	tb := &mainTB{}
	featuregatetesting.SetFeatureGatesDuringTest(tb, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
		pkgfeatures.PodLevelResources:        true,
		pkgfeatures.PodLevelResourceManagers: true,
	})
	metrics.Register()
	tb.restore()

	os.Exit(m.Run())
}

type cpuMetricsSnapshot struct {
	exclusiveCPUs   float64
	sharedPoolMilli float64
	perNUMA         map[string]float64
}

type cpuAlignmentMetricsSnapshot struct {
	uncoreCacheAligned float64
	physicalCPUAligned float64
	physicalCPUFailed  float64
}

// readCPUMetrics reads the per-NUMA gauge by gathering the registry rather
// than through WithLabelValues, which would silently create a missing series:
// a NUMA node absent from the snapshot means no series exists for it.
func readCPUMetrics(t *testing.T) cpuMetricsSnapshot {
	t.Helper()

	exclusiveCPUs, err := testutil.GetGaugeMetricValue(metrics.CPUManagerExclusiveCPUsAllocationCount)
	require.NoError(t, err)
	sharedPoolMilli, err := testutil.GetGaugeMetricValue(metrics.CPUManagerSharedPoolSizeMilliCores)
	require.NoError(t, err)

	perNUMA := map[string]float64{}
	families, err := legacyregistry.DefaultGatherer.Gather()
	require.NoError(t, err)
	for _, family := range families {
		if family.GetName() != "kubelet_"+metrics.CPUManagerAllocationPerNUMAKey {
			continue
		}
		for _, sample := range family.GetMetric() {
			for _, label := range sample.GetLabel() {
				if label.GetName() == metrics.AlignedNUMANode {
					perNUMA[label.GetValue()] = sample.GetGauge().GetValue()
				}
			}
		}
	}
	return cpuMetricsSnapshot{exclusiveCPUs: exclusiveCPUs, sharedPoolMilli: sharedPoolMilli, perNUMA: perNUMA}
}

func assertCPUMetrics(t *testing.T, expected cpuMetricsSnapshot) {
	t.Helper()
	const delta = 0.001
	got := readCPUMetrics(t)
	require.InDelta(t, expected.exclusiveCPUs, got.exclusiveCPUs, delta, "exclusive CPU allocation count")
	require.InDelta(t, expected.sharedPoolMilli, got.sharedPoolMilli, delta, "shared pool size millicores")
	require.InDeltaMapValues(t, expected.perNUMA, got.perNUMA, delta, "allocation per NUMA node")
}

func assertCPUsAlignmentMetrics(t *testing.T, scope string, expected cpuAlignmentMetricsSnapshot) {
	t.Helper()
	const delta = 0.001

	aligned, err := testutil.GetCounterMetricValue(metrics.ContainerAlignedComputeResources.WithLabelValues(scope, metrics.AlignedPhysicalCPU))
	require.NoError(t, err)
	failed, err := testutil.GetCounterMetricValue(metrics.ContainerAlignedComputeResourcesFailure.WithLabelValues(scope, metrics.AlignedPhysicalCPU))
	require.NoError(t, err)
	uncore, err := testutil.GetCounterMetricValue(metrics.ContainerAlignedComputeResources.WithLabelValues(scope, metrics.AlignedUncoreCache))
	require.NoError(t, err)

	require.InDelta(t, expected.physicalCPUAligned, aligned, delta, "physical_cpu aligned count")
	require.InDelta(t, expected.physicalCPUFailed, failed, delta, "physical_cpu failure count")
	require.InDelta(t, expected.uncoreCacheAligned, uncore, delta, "uncore_cache aligned count")
}

func newMetricsTestPolicyWithOptions(t *testing.T, topo *topology.CPUTopology, numReservedCPUs int, reservedCPUs cpuset.CPUSet, hint *topologymanager.TopologyHint, opts map[string]string) *staticPolicy {
	t.Helper()
	metrics.Register()
	metrics.CPUManagerAllocationPerNUMA.Reset()

	logger, _ := ktesting.NewTestContext(t)
	affinity := topologymanager.NewFakeManagerWithHint(logger, hint)
	policy, err := NewStaticPolicy(logger, topo, numReservedCPUs, reservedCPUs, affinity, opts)
	require.NoError(t, err)
	return policy.(*staticPolicy)
}

func newMetricsTestPolicy(t *testing.T, topo *topology.CPUTopology, numReservedCPUs int, reservedCPUs cpuset.CPUSet, hint *topologymanager.TopologyHint) *staticPolicy {
	t.Helper()
	return newMetricsTestPolicyWithOptions(t, topo, numReservedCPUs, reservedCPUs, hint, nil)
}

func resetCPUMetrics() {
	metrics.CPUManagerAllocationPerNUMA.Reset()
	metrics.CPUManagerExclusiveCPUsAllocationCount.Set(-1)
	metrics.CPUManagerSharedPoolSizeMilliCores.Set(-1)
}

func TestStaticPolicyMetricsInitialization(t *testing.T) {
	testCases := []struct {
		description                     string
		podLevelResourceManagersEnabled bool
		stAssignments                   state.ContainerCPUAssignments
		stPodAssignments                state.PodCPUAssignments
		stDefaultCPUSet                 cpuset.CPUSet
		expected                        cpuMetricsSnapshot
	}{
		{
			description:                     "empty state with PodLevelResourceManagers disabled",
			podLevelResourceManagersEnabled: false,
			stAssignments:                   state.ContainerCPUAssignments{},
			stDefaultCPUSet:                 cpuset.New(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
			expected: cpuMetricsSnapshot{
				exclusiveCPUs:   0,
				sharedPoolMilli: 11000,
				perNUMA:         map[string]float64{"0": 0, "1": 0},
			},
		},
		{
			description:                     "empty state with PodLevelResourceManagers enabled",
			podLevelResourceManagersEnabled: true,
			stAssignments:                   state.ContainerCPUAssignments{},
			stDefaultCPUSet:                 cpuset.New(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
			expected: cpuMetricsSnapshot{
				exclusiveCPUs:   0,
				sharedPoolMilli: 11000,
				perNUMA:         map[string]float64{"0": 0, "1": 0},
			},
		},
		{
			description:                     "container assignments with PodLevelResourceManagers disabled",
			podLevelResourceManagersEnabled: false,
			stAssignments: state.ContainerCPUAssignments{
				"podA": map[string]cpuset.CPUSet{"cont": cpuset.New(2, 8)},
				"podB": map[string]cpuset.CPUSet{"cont": cpuset.New(1, 7)},
			},
			stDefaultCPUSet: cpuset.New(0, 3, 4, 5, 6, 9, 10, 11),
			expected: cpuMetricsSnapshot{
				exclusiveCPUs:   4,
				sharedPoolMilli: 7000,
				perNUMA:         map[string]float64{"0": 2, "1": 2},
			},
		},
		{
			description:                     "container assignments with PodLevelResourceManagers enabled",
			podLevelResourceManagersEnabled: true,
			stAssignments: state.ContainerCPUAssignments{
				"podA": map[string]cpuset.CPUSet{"cont": cpuset.New(2, 8)},
				"podB": map[string]cpuset.CPUSet{"cont": cpuset.New(1, 7)},
			},
			stDefaultCPUSet: cpuset.New(0, 3, 4, 5, 6, 9, 10, 11),
			expected: cpuMetricsSnapshot{
				exclusiveCPUs:   4,
				sharedPoolMilli: 7000,
				perNUMA:         map[string]float64{"0": 2, "1": 2},
			},
		},
		{
			description:                     "overlapping assignments of an init container reused by an app container with PodLevelResourceManagers disabled",
			podLevelResourceManagersEnabled: false,
			stAssignments: state.ContainerCPUAssignments{
				"podA": map[string]cpuset.CPUSet{
					"init-cont": cpuset.New(2, 8),
					"app-cont":  cpuset.New(2, 6, 8),
				},
			},
			stDefaultCPUSet: cpuset.New(0, 1, 3, 4, 5, 7, 9, 10, 11),
			expected: cpuMetricsSnapshot{
				exclusiveCPUs:   3,
				sharedPoolMilli: 8000,
				perNUMA:         map[string]float64{"0": 3, "1": 0},
			},
		},
		{
			description:                     "overlapping assignments of an init container reused by an app container with PodLevelResourceManagers enabled",
			podLevelResourceManagersEnabled: true,
			stAssignments: state.ContainerCPUAssignments{
				"podA": map[string]cpuset.CPUSet{
					"init-cont": cpuset.New(2, 8),
					"app-cont":  cpuset.New(2, 6, 8),
				},
			},
			stDefaultCPUSet: cpuset.New(0, 1, 3, 4, 5, 7, 9, 10, 11),
			expected: cpuMetricsSnapshot{
				exclusiveCPUs:   3,
				sharedPoolMilli: 8000,
				perNUMA:         map[string]float64{"0": 3, "1": 0},
			},
		},
		{
			description:                     "one-shot init container reused by app containers running alongside a sidecar with PodLevelResourceManagers disabled",
			podLevelResourceManagersEnabled: false,
			stAssignments: state.ContainerCPUAssignments{
				"podA": map[string]cpuset.CPUSet{
					"init-cont":    cpuset.New(2, 8),
					"sidecar-cont": cpuset.New(6),
					"app-cont-1":   cpuset.New(2, 8),
					"app-cont-2":   cpuset.New(4),
				},
			},
			stDefaultCPUSet: cpuset.New(0, 1, 3, 5, 7, 9, 10, 11),
			expected: cpuMetricsSnapshot{
				exclusiveCPUs:   4,
				sharedPoolMilli: 7000,
				perNUMA:         map[string]float64{"0": 4, "1": 0},
			},
		},
		{
			description:                     "one-shot init container reused by app containers running alongside a sidecar with PodLevelResourceManagers enabled",
			podLevelResourceManagersEnabled: true,
			stAssignments: state.ContainerCPUAssignments{
				"podA": map[string]cpuset.CPUSet{
					"init-cont":    cpuset.New(2, 8),
					"sidecar-cont": cpuset.New(6),
					"app-cont-1":   cpuset.New(2, 8),
					"app-cont-2":   cpuset.New(4),
				},
			},
			stDefaultCPUSet: cpuset.New(0, 1, 3, 5, 7, 9, 10, 11),
			expected: cpuMetricsSnapshot{
				exclusiveCPUs:   4,
				sharedPoolMilli: 7000,
				perNUMA:         map[string]float64{"0": 4, "1": 0},
			},
		},
		{
			description:                     "pod-level bubble spanning both NUMA nodes with all container assignments with PodLevelResourceManagers disabled",
			podLevelResourceManagersEnabled: false,
			stPodAssignments: state.PodCPUAssignments{
				"podA": state.PodEntry{CPUSet: cpuset.New(1, 2, 3, 4, 6, 7, 8, 10)},
			},
			stAssignments: state.ContainerCPUAssignments{
				"podA": map[string]cpuset.CPUSet{
					"gu-cont":     cpuset.New(1, 7),
					"shared-cont": cpuset.New(2, 3, 4, 6, 8, 10),
				},
			},
			stDefaultCPUSet: cpuset.New(0, 5, 9, 11),
			expected: cpuMetricsSnapshot{
				exclusiveCPUs:   8,
				sharedPoolMilli: 3000,
				perNUMA:         map[string]float64{"0": 5, "1": 3},
			},
		},
		{
			description:                     "pod-level bubble spanning both NUMA nodes with all container assignments with PodLevelResourceManagers enabled",
			podLevelResourceManagersEnabled: true,
			stPodAssignments: state.PodCPUAssignments{
				"podA": state.PodEntry{CPUSet: cpuset.New(1, 2, 3, 4, 6, 7, 8, 10)},
			},
			stAssignments: state.ContainerCPUAssignments{
				"podA": map[string]cpuset.CPUSet{
					"gu-cont":     cpuset.New(1, 7),
					"shared-cont": cpuset.New(2, 3, 4, 6, 8, 10),
				},
			},
			stDefaultCPUSet: cpuset.New(0, 5, 9, 11),
			expected: cpuMetricsSnapshot{
				exclusiveCPUs:   8,
				sharedPoolMilli: 3000,
				perNUMA:         map[string]float64{"0": 5, "1": 3},
			},
		},
		{
			description:                     "pod-level bubble spanning both NUMA nodes with partial container assignments with PodLevelResourceManagers disabled",
			podLevelResourceManagersEnabled: false,
			stPodAssignments: state.PodCPUAssignments{
				"podA": state.PodEntry{CPUSet: cpuset.New(1, 2, 3, 4, 6, 7, 8, 10)},
			},
			stAssignments: state.ContainerCPUAssignments{
				"podA": map[string]cpuset.CPUSet{"shared-cont": cpuset.New(2, 3, 4, 6, 8, 10)},
			},
			stDefaultCPUSet: cpuset.New(0, 5, 9, 11),
			expected: cpuMetricsSnapshot{
				exclusiveCPUs:   6,
				sharedPoolMilli: 3000,
				perNUMA:         map[string]float64{"0": 5, "1": 1},
			},
		},
		{
			description:                     "pod-level bubble spanning both NUMA nodes with partial container assignments with PodLevelResourceManagers enabled",
			podLevelResourceManagersEnabled: true,
			stPodAssignments: state.PodCPUAssignments{
				"podA": state.PodEntry{CPUSet: cpuset.New(1, 2, 3, 4, 6, 7, 8, 10)},
			},
			stAssignments: state.ContainerCPUAssignments{
				"podA": map[string]cpuset.CPUSet{"shared-cont": cpuset.New(2, 3, 4, 6, 8, 10)},
			},
			stDefaultCPUSet: cpuset.New(0, 5, 9, 11),
			expected: cpuMetricsSnapshot{
				exclusiveCPUs:   8,
				sharedPoolMilli: 3000,
				perNUMA:         map[string]float64{"0": 5, "1": 3},
			},
		},
		{
			description:                     "container assignments mixed with a pod-level bubble with PodLevelResourceManagers disabled",
			podLevelResourceManagersEnabled: false,
			stPodAssignments: state.PodCPUAssignments{
				"podA": state.PodEntry{CPUSet: cpuset.New(1, 3, 7, 9)},
			},
			stAssignments: state.ContainerCPUAssignments{
				"podA": map[string]cpuset.CPUSet{
					"gu-cont":     cpuset.New(1, 7),
					"shared-cont": cpuset.New(3, 9),
				},
				"podB": map[string]cpuset.CPUSet{"cont": cpuset.New(2, 8)},
			},
			stDefaultCPUSet: cpuset.New(0, 4, 5, 6, 10, 11),
			expected: cpuMetricsSnapshot{
				exclusiveCPUs:   6,
				sharedPoolMilli: 5000,
				perNUMA:         map[string]float64{"0": 2, "1": 4},
			},
		},
		{
			description:                     "container assignments mixed with a pod-level bubble with PodLevelResourceManagers enabled",
			podLevelResourceManagersEnabled: true,
			stPodAssignments: state.PodCPUAssignments{
				"podA": state.PodEntry{CPUSet: cpuset.New(1, 3, 7, 9)},
			},
			stAssignments: state.ContainerCPUAssignments{
				"podA": map[string]cpuset.CPUSet{
					"gu-cont":     cpuset.New(1, 7),
					"shared-cont": cpuset.New(3, 9),
				},
				"podB": map[string]cpuset.CPUSet{"cont": cpuset.New(2, 8)},
			},
			stDefaultCPUSet: cpuset.New(0, 4, 5, 6, 10, 11),
			expected: cpuMetricsSnapshot{
				exclusiveCPUs:   6,
				sharedPoolMilli: 5000,
				perNUMA:         map[string]float64{"0": 2, "1": 4},
			},
		},
	}

	for _, testCase := range testCases {
		t.Run(testCase.description, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.PodLevelResourceManagers, testCase.podLevelResourceManagersEnabled)
			logger, _ := ktesting.NewTestContext(t)

			p := newMetricsTestPolicy(t, topoDualSocketHT, 1, cpuset.New(0), nil)
			st := &mockState{
				assignments:    testCase.stAssignments,
				podAssignments: testCase.stPodAssignments,
				defaultCPUSet:  testCase.stDefaultCPUSet,
			}

			resetCPUMetrics()
			p.initializeMetrics(logger, st)

			assertCPUMetrics(t, testCase.expected)
		})
	}
}

func TestStaticPolicyMetricsContainerAllocationAndRelease(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	idle := cpuMetricsSnapshot{exclusiveCPUs: 0, sharedPoolMilli: 7000, perNUMA: map[string]float64{"0": 0}}

	p := newMetricsTestPolicy(t, topoSingleSocketHT, 1, cpuset.New(0), nil)
	st := &mockState{assignments: state.ContainerCPUAssignments{}, defaultCPUSet: cpuset.New(0, 1, 2, 3, 4, 5, 6, 7)}
	require.NoError(t, p.Start(logger, st))
	assertCPUMetrics(t, idle)

	pod := makePod("podUID", "cont", "2", "2")

	require.NoError(t, p.Allocate(logger, st, pod, &pod.Spec.Containers[0], lifecycle.AddOperation))
	assertCPUMetrics(t, cpuMetricsSnapshot{exclusiveCPUs: 2, sharedPoolMilli: 5000, perNUMA: map[string]float64{"0": 2}})

	require.NoError(t, p.RemoveContainer(logger, st, "podUID", "cont"))
	assertCPUMetrics(t, idle)
}

func TestStaticPolicyMetricsInitContainerCPUReuseCountedOnce(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)

	p := newMetricsTestPolicy(t, topoSingleSocketHT, 1, cpuset.New(0), nil)
	st := &mockState{assignments: state.ContainerCPUAssignments{}, defaultCPUSet: cpuset.New(0, 1, 2, 3, 4, 5, 6, 7)}
	require.NoError(t, p.Start(logger, st))
	assertCPUMetrics(t, cpuMetricsSnapshot{exclusiveCPUs: 0, sharedPoolMilli: 7000, perNUMA: map[string]float64{"0": 0}})

	pod := makeMultiContainerPod(
		[]struct{ request, limit string }{{"4000m", "4000m"}},
		[]struct{ request, limit string }{{"2000m", "2000m"}})

	require.NoError(t, p.Allocate(logger, st, pod, &pod.Spec.InitContainers[0], lifecycle.AddOperation))
	assertCPUMetrics(t, cpuMetricsSnapshot{exclusiveCPUs: 4, sharedPoolMilli: 3000, perNUMA: map[string]float64{"0": 4}})

	// The app container reuses 2 CPUs of the init container, so the gauges must not change.
	require.NoError(t, p.Allocate(logger, st, pod, &pod.Spec.Containers[0], lifecycle.AddOperation))
	assertCPUMetrics(t, cpuMetricsSnapshot{exclusiveCPUs: 4, sharedPoolMilli: 3000, perNUMA: map[string]float64{"0": 4}})

	require.NoError(t, p.RemoveContainer(logger, st, "podUID", "initContainer-0"))
	assertCPUMetrics(t, cpuMetricsSnapshot{exclusiveCPUs: 2, sharedPoolMilli: 5000, perNUMA: map[string]float64{"0": 2}})

	require.NoError(t, p.RemoveContainer(logger, st, "podUID", "appContainer-0"))
	assertCPUMetrics(t, cpuMetricsSnapshot{exclusiveCPUs: 0, sharedPoolMilli: 7000, perNUMA: map[string]float64{"0": 0}})
}

func TestStaticPolicyMetricsAllocationSkippedForContainerAlreadyInState(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)

	p := newMetricsTestPolicy(t, topoSingleSocketHT, 1, cpuset.New(0), nil)
	st := &mockState{assignments: state.ContainerCPUAssignments{}, defaultCPUSet: cpuset.New(0, 1, 2, 3, 4, 5, 6, 7)}
	require.NoError(t, p.Start(logger, st))
	assertCPUMetrics(t, cpuMetricsSnapshot{exclusiveCPUs: 0, sharedPoolMilli: 7000, perNUMA: map[string]float64{"0": 0}})

	pod := makePod("podUID", "cont", "2", "2")

	require.NoError(t, p.Allocate(logger, st, pod, &pod.Spec.Containers[0], lifecycle.AddOperation))
	assertCPUMetrics(t, cpuMetricsSnapshot{exclusiveCPUs: 2, sharedPoolMilli: 5000, perNUMA: map[string]float64{"0": 2}})

	require.NoError(t, p.Allocate(logger, st, pod, &pod.Spec.Containers[0], lifecycle.AddOperation))
	assertCPUMetrics(t, cpuMetricsSnapshot{exclusiveCPUs: 2, sharedPoolMilli: 5000, perNUMA: map[string]float64{"0": 2}})
}

func TestStaticPolicyMetricsFailedContainerAllocation(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	idle := cpuMetricsSnapshot{exclusiveCPUs: 0, sharedPoolMilli: 7000, perNUMA: map[string]float64{"0": 0}}

	p := newMetricsTestPolicy(t, topoSingleSocketHT, 1, cpuset.New(0), nil)
	st := &mockState{assignments: state.ContainerCPUAssignments{}, defaultCPUSet: cpuset.New(0, 1, 2, 3, 4, 5, 6, 7)}
	require.NoError(t, p.Start(logger, st))
	assertCPUMetrics(t, idle)

	// More exclusive CPUs than the node has, so the allocation must fail.
	pod := makePod("podUID", "cont", "9", "9")

	require.Error(t, p.Allocate(logger, st, pod, &pod.Spec.Containers[0], lifecycle.AddOperation))
	assertCPUMetrics(t, idle)
}

func TestStaticPolicyMetricsReleaseOfUnknownPod(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	idle := cpuMetricsSnapshot{exclusiveCPUs: 0, sharedPoolMilli: 7000, perNUMA: map[string]float64{"0": 0}}

	p := newMetricsTestPolicy(t, topoSingleSocketHT, 1, cpuset.New(0), nil)
	st := &mockState{assignments: state.ContainerCPUAssignments{}, defaultCPUSet: cpuset.New(0, 1, 2, 3, 4, 5, 6, 7)}
	require.NoError(t, p.Start(logger, st))
	assertCPUMetrics(t, idle)

	require.NoError(t, p.RemoveContainer(logger, st, "no-such-pod", "no-such-cont"))
	assertCPUMetrics(t, idle)
}

func TestStaticPolicyMetricsReleaseOfUnknownContainer(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)

	p := newMetricsTestPolicy(t, topoSingleSocketHT, 1, cpuset.New(0), nil)
	st := &mockState{assignments: state.ContainerCPUAssignments{}, defaultCPUSet: cpuset.New(0, 1, 2, 3, 4, 5, 6, 7)}
	require.NoError(t, p.Start(logger, st))
	assertCPUMetrics(t, cpuMetricsSnapshot{exclusiveCPUs: 0, sharedPoolMilli: 7000, perNUMA: map[string]float64{"0": 0}})

	pod := makePod("podUID", "cont", "2", "2")

	require.NoError(t, p.Allocate(logger, st, pod, &pod.Spec.Containers[0], lifecycle.AddOperation))
	assertCPUMetrics(t, cpuMetricsSnapshot{exclusiveCPUs: 2, sharedPoolMilli: 5000, perNUMA: map[string]float64{"0": 2}})

	require.NoError(t, p.RemoveContainer(logger, st, "podUID", "no-such-container"))
	assertCPUMetrics(t, cpuMetricsSnapshot{exclusiveCPUs: 2, sharedPoolMilli: 5000, perNUMA: map[string]float64{"0": 2}})
}

func TestStaticPolicyMetricsPodLevelAllocationAndRelease(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.PodLevelResources, true)
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.PodLevelResourceManagers, true)

	logger, _ := ktesting.NewTestContext(t)
	hint := &topologymanager.TopologyHint{NUMANodeAffinity: newNUMAAffinity(0), Preferred: true}

	p := newMetricsTestPolicy(t, topoDualSocketHT, 1, cpuset.New(0), hint)
	st := &mockState{assignments: state.ContainerCPUAssignments{}, defaultCPUSet: cpuset.New(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)}
	require.NoError(t, p.Start(logger, st))
	assertCPUMetrics(t, cpuMetricsSnapshot{exclusiveCPUs: 0, sharedPoolMilli: 11000, perNUMA: map[string]float64{"0": 0, "1": 0}})

	pod := makePodWithContainersAndPodLevelResources("plrm-pod", "4", "4", nil, []containerSpec{
		{name: "gu-container", request: "2", limit: "2"},
		{name: "shared-container"},
	})

	require.NoError(t, p.AllocatePod(logger, st, pod, lifecycle.AddOperation))
	busy := cpuMetricsSnapshot{
		exclusiveCPUs:   4,
		sharedPoolMilli: 7000,
		perNUMA:         map[string]float64{"0": 4, "1": 0},
	}
	assertCPUMetrics(t, busy)

	// The whole bubble stays out of the shared pool until the last container of the pod is removed.
	require.NoError(t, p.RemoveContainer(logger, st, "plrm-pod", "gu-container"))
	assertCPUMetrics(t, busy)

	require.NoError(t, p.RemoveContainer(logger, st, "plrm-pod", "shared-container"))
	assertCPUMetrics(t, cpuMetricsSnapshot{exclusiveCPUs: 0, sharedPoolMilli: 11000, perNUMA: map[string]float64{"0": 0, "1": 0}})
}

func TestStaticPolicyMetricsPodLevelAllocationRollback(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.PodLevelResources, true)
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.PodLevelResourceManagers, true)

	logger, _ := ktesting.NewTestContext(t)
	hint := &topologymanager.TopologyHint{NUMANodeAffinity: newNUMAAffinity(0), Preferred: true}
	allCPUs := cpuset.New(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
	idle := cpuMetricsSnapshot{exclusiveCPUs: 0, sharedPoolMilli: 11000, perNUMA: map[string]float64{"0": 0, "1": 0}}

	p := newMetricsTestPolicy(t, topoDualSocketHT, 1, cpuset.New(0), hint)
	st := &mockState{assignments: state.ContainerCPUAssignments{}, defaultCPUSet: allCPUs}
	require.NoError(t, p.Start(logger, st))
	assertCPUMetrics(t, idle)

	// The containers request more exclusive CPUs than the pod-level budget, so
	// partitioning the bubble must fail after the bubble has been allocated.
	pod := makePodWithContainersAndPodLevelResources("rollback-pod", "3", "3", nil, []containerSpec{
		{name: "gu-container-1", request: "2", limit: "2"},
		{name: "gu-container-2", request: "2", limit: "2"},
	})

	require.Error(t, p.AllocatePod(logger, st, pod, lifecycle.AddOperation))

	assertCPUMetrics(t, idle)
	require.True(t, st.GetDefaultCPUSet().Equals(allCPUs), "default CPU set should be restored, got %s", st.GetDefaultCPUSet())
	_, hasPodCPUSet := st.GetPodCPUSet("rollback-pod")
	require.False(t, hasPodCPUSet, "pod-level CPU set should be removed")
	require.Empty(t, st.GetCPUAssignments(), "container assignments should be removed")
}

func TestStaticPolicyMetricsPodLevelRollbackReleasesStoredAssignments(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.PodLevelResources, true)
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.PodLevelResourceManagers, true)

	logger, _ := ktesting.NewTestContext(t)
	hint := &topologymanager.TopologyHint{NUMANodeAffinity: newNUMAAffinity(0), Preferred: true}
	allCPUs := cpuset.New(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
	bubble := cpuset.New(2, 4, 8, 10)

	p := newMetricsTestPolicy(t, topoDualSocketHT, 1, cpuset.New(0), hint)
	st := &mockState{
		assignments: state.ContainerCPUAssignments{
			"plrm-pod": {
				"gu-container":     cpuset.New(2, 8),
				"shared-container": cpuset.New(4, 10),
			},
		},
		podAssignments: state.PodCPUAssignments{
			"plrm-pod": state.PodEntry{CPUSet: bubble},
		},
		defaultCPUSet: allCPUs.Difference(bubble),
	}
	require.NoError(t, p.Start(logger, st))
	assertCPUMetrics(t, cpuMetricsSnapshot{exclusiveCPUs: 4, sharedPoolMilli: 7000, perNUMA: map[string]float64{"0": 4, "1": 0}})

	p.releasePodAllocation(logger, st, "plrm-pod", bubble)

	assertCPUMetrics(t, cpuMetricsSnapshot{exclusiveCPUs: 0, sharedPoolMilli: 11000, perNUMA: map[string]float64{"0": 0, "1": 0}})
	require.True(t, st.GetDefaultCPUSet().Equals(allCPUs), "default CPU set should be restored, got %s", st.GetDefaultCPUSet())
	_, hasPodCPUSet := st.GetPodCPUSet("plrm-pod")
	require.False(t, hasPodCPUSet, "pod-level CPU set should be removed")
	require.Empty(t, st.GetCPUAssignments(), "container assignments should be removed")
}

func TestStaticPolicyMetricsPodLevelNonIntegralCPUs(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.PodLevelResources, true)
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.PodLevelResourceManagers, true)

	logger, _ := ktesting.NewTestContext(t)
	hint := &topologymanager.TopologyHint{NUMANodeAffinity: newNUMAAffinity(0), Preferred: true}
	idle := cpuMetricsSnapshot{exclusiveCPUs: 0, sharedPoolMilli: 11000, perNUMA: map[string]float64{"0": 0, "1": 0}}

	p := newMetricsTestPolicy(t, topoDualSocketHT, 1, cpuset.New(0), hint)
	st := &mockState{assignments: state.ContainerCPUAssignments{}, defaultCPUSet: cpuset.New(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)}
	require.NoError(t, p.Start(logger, st))
	assertCPUMetrics(t, idle)

	pod := makePodWithContainersAndPodLevelResources("shared-pod", "1500m", "1500m", nil, []containerSpec{
		{name: "container"},
	})

	require.NoError(t, p.AllocatePod(logger, st, pod, lifecycle.AddOperation))
	assertCPUMetrics(t, idle)
}

func TestStaticPolicyMetricsPodLevelNonIntegralCPUsWithIntegralContainer(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.PodLevelResources, true)
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.PodLevelResourceManagers, true)

	logger, _ := ktesting.NewTestContext(t)
	hint := &topologymanager.TopologyHint{NUMANodeAffinity: newNUMAAffinity(0), Preferred: true}
	idle := cpuMetricsSnapshot{exclusiveCPUs: 0, sharedPoolMilli: 11000, perNUMA: map[string]float64{"0": 0, "1": 0}}

	p := newMetricsTestPolicy(t, topoDualSocketHT, 1, cpuset.New(0), hint)
	st := &mockState{assignments: state.ContainerCPUAssignments{}, defaultCPUSet: cpuset.New(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)}
	require.NoError(t, p.Start(logger, st))
	assertCPUMetrics(t, idle)

	pod := makePodWithContainersAndPodLevelResources("mixed-pod", "3500m", "3500m", nil, []containerSpec{
		{name: "gu-container", request: "2", limit: "2"},
		{name: "shared-container"},
	})

	// No bubble: non-integral pod-level CPUs make the pod ineligible for a pod-scope allocation.
	require.NoError(t, p.AllocatePod(logger, st, pod, lifecycle.AddOperation))
	assertCPUMetrics(t, idle)
	_, hasPodCPUSet := st.GetPodCPUSet("mixed-pod")
	require.False(t, hasPodCPUSet, "no pod-level CPU set should be allocated")

	// The integral container still gets a node-scope exclusive allocation through the container-scope path.
	require.NoError(t, p.Allocate(logger, st, pod, &pod.Spec.Containers[0], lifecycle.AddOperation))
	assertCPUMetrics(t, cpuMetricsSnapshot{exclusiveCPUs: 2, sharedPoolMilli: 9000, perNUMA: map[string]float64{"0": 2, "1": 0}})

	require.NoError(t, p.Allocate(logger, st, pod, &pod.Spec.Containers[1], lifecycle.AddOperation))
	assertCPUMetrics(t, cpuMetricsSnapshot{exclusiveCPUs: 2, sharedPoolMilli: 9000, perNUMA: map[string]float64{"0": 2, "1": 0}})

	require.NoError(t, p.RemoveContainer(logger, st, "mixed-pod", "gu-container"))
	assertCPUMetrics(t, idle)
}

func TestStaticPolicyMetricsPodLevelRestorePartiallyRestored(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.PodLevelResources, true)
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.PodLevelResourceManagers, true)

	logger, _ := ktesting.NewTestContext(t)
	hint := &topologymanager.TopologyHint{NUMANodeAffinity: newNUMAAffinity(0), Preferred: true}
	allCPUs := cpuset.New(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
	bubble := cpuset.New(2, 4, 8, 10)
	busy := cpuMetricsSnapshot{
		exclusiveCPUs:   4,
		sharedPoolMilli: 7000,
		perNUMA:         map[string]float64{"0": 4, "1": 0},
	}

	p := newMetricsTestPolicy(t, topoDualSocketHT, 1, cpuset.New(0), hint)
	st := &mockState{
		assignments:    state.ContainerCPUAssignments{"plrm-pod": {"gu-container": cpuset.New(2, 8)}},
		podAssignments: state.PodCPUAssignments{"plrm-pod": state.PodEntry{CPUSet: bubble}},
		defaultCPUSet:  allCPUs.Difference(bubble),
	}
	require.NoError(t, p.Start(logger, st))
	assertCPUMetrics(t, busy)

	pod := makePodWithContainersAndPodLevelResources("plrm-pod", "4", "4", nil, []containerSpec{
		{name: "gu-container", request: "2", limit: "2"},
		{name: "shared-container"},
	})
	require.NoError(t, p.AllocatePod(logger, st, pod, lifecycle.AddOperation))

	// Completing the restored allocation stays inside the already accounted bubble.
	assertCPUMetrics(t, busy)
	cset, ok := st.GetCPUSet("plrm-pod", "shared-container")
	require.True(t, ok, "missing container assignment should be completed")
	require.True(t, cset.Equals(cpuset.New(4, 10)), "shared container should get the pod shared pool, got %s", cset)
}

func TestStaticPolicyMetricsPodLevelRestoreFailedCompletion(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.PodLevelResources, true)
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.PodLevelResourceManagers, true)

	logger, _ := ktesting.NewTestContext(t)
	hint := &topologymanager.TopologyHint{NUMANodeAffinity: newNUMAAffinity(0), Preferred: true}
	allCPUs := cpuset.New(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
	bubble := cpuset.New(2, 4, 8, 10)
	idle := cpuMetricsSnapshot{
		exclusiveCPUs:   0,
		sharedPoolMilli: 11000,
		perNUMA:         map[string]float64{"0": 0, "1": 0},
	}

	p := newMetricsTestPolicy(t, topoDualSocketHT, 1, cpuset.New(0), hint)
	st := &mockState{
		assignments:    state.ContainerCPUAssignments{"plrm-pod": {"gu-container-1": cpuset.New(2, 8)}},
		podAssignments: state.PodCPUAssignments{"plrm-pod": state.PodEntry{CPUSet: bubble}},
		defaultCPUSet:  allCPUs.Difference(bubble),
	}
	require.NoError(t, p.Start(logger, st))
	assertCPUMetrics(t, cpuMetricsSnapshot{exclusiveCPUs: 4, sharedPoolMilli: 7000, perNUMA: map[string]float64{"0": 4, "1": 0}})

	// Inconsistent checkpoint: the pod-level CPU set is too small to fit
	// the assignment of gu-container-2 next to the restored assignment of
	// gu-container-1, so completing the restored allocation must fail.
	pod := makePodWithContainersAndPodLevelResources("plrm-pod", "5", "5", nil, []containerSpec{
		{name: "gu-container-1", request: "2", limit: "2"},
		{name: "gu-container-2", request: "3", limit: "3"},
	})
	require.Error(t, p.AllocatePod(logger, st, pod, lifecycle.AddOperation))

	assertCPUMetrics(t, idle)
	require.True(t, st.GetDefaultCPUSet().Equals(allCPUs), "default CPU set should be restored, got %s", st.GetDefaultCPUSet())
	_, hasPodCPUSet := st.GetPodCPUSet("plrm-pod")
	require.False(t, hasPodCPUSet, "pod-level CPU set should be removed")
	require.Empty(t, st.GetCPUAssignments(), "container assignments should be removed")
}

func TestStaticPolicyMetricsPodLevelRestoreStalePodCPUSetDropped(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.PodLevelResources, true)
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.PodLevelResourceManagers, true)

	logger, _ := ktesting.NewTestContext(t)
	hint := &topologymanager.TopologyHint{NUMANodeAffinity: newNUMAAffinity(0), Preferred: true}
	allCPUs := cpuset.New(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
	bubble := cpuset.New(2, 4, 8, 10)

	p := newMetricsTestPolicy(t, topoDualSocketHT, 1, cpuset.New(0), hint)
	st := &mockState{
		assignments:    state.ContainerCPUAssignments{},
		podAssignments: state.PodCPUAssignments{"plrm-pod": state.PodEntry{CPUSet: bubble}},
		defaultCPUSet:  allCPUs,
	}
	require.NoError(t, p.Start(logger, st))
	// The interrupted release left the bubble both in the pod-level entry
	// and in the default CPU set, so the seeded gauges report it as
	// exclusively allocated while the shared pool is already full.
	assertCPUMetrics(t, cpuMetricsSnapshot{exclusiveCPUs: 4, sharedPoolMilli: 11000, perNUMA: map[string]float64{"0": 4, "1": 0}})

	pod := makePodWithContainersAndPodLevelResources("plrm-pod", "4", "4", nil, []containerSpec{
		{name: "gu-container", request: "2", limit: "2"},
		{name: "shared-container"},
	})
	require.NoError(t, p.AllocatePod(logger, st, pod, lifecycle.AddOperation))

	assertCPUMetrics(t, cpuMetricsSnapshot{exclusiveCPUs: 4, sharedPoolMilli: 7000, perNUMA: map[string]float64{"0": 4, "1": 0}})
}

func TestStaticPolicyMetricsPodLevelRestoreStalePodCPUSetDroppedOnFailedAllocation(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.PodLevelResources, true)
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.PodLevelResourceManagers, true)

	logger, _ := ktesting.NewTestContext(t)
	hint := &topologymanager.TopologyHint{NUMANodeAffinity: newNUMAAffinity(0), Preferred: true}
	allCPUs := cpuset.New(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
	bubble := cpuset.New(2, 4, 8, 10)
	idle := cpuMetricsSnapshot{
		exclusiveCPUs:   0,
		sharedPoolMilli: 11000,
		perNUMA:         map[string]float64{"0": 0, "1": 0},
	}

	p := newMetricsTestPolicy(t, topoDualSocketHT, 1, cpuset.New(0), hint)
	st := &mockState{
		assignments:    state.ContainerCPUAssignments{},
		podAssignments: state.PodCPUAssignments{"plrm-pod": state.PodEntry{CPUSet: bubble}},
		defaultCPUSet:  allCPUs,
	}
	require.NoError(t, p.Start(logger, st))

	hugePod := makePodWithContainersAndPodLevelResources("plrm-pod", "12", "12", nil, []containerSpec{
		{name: "gu-container", request: "12", limit: "12"},
	})

	require.Error(t, p.AllocatePod(logger, st, hugePod, lifecycle.AddOperation))

	assertCPUMetrics(t, idle)
	_, hasPodCPUSet := st.GetPodCPUSet("plrm-pod")
	require.False(t, hasPodCPUSet, "stale pod-level CPU set should be removed")
}

func TestStaticPolicyMetricsPodLevelRestoreStaleNonPrefixAssignments(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.PodLevelResources, true)
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.PodLevelResourceManagers, true)

	logger, _ := ktesting.NewTestContext(t)
	hint := &topologymanager.TopologyHint{NUMANodeAffinity: newNUMAAffinity(0), Preferred: true}
	allCPUs := cpuset.New(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
	bubble := cpuset.New(2, 4, 8, 10)
	busy := cpuMetricsSnapshot{
		exclusiveCPUs:   4,
		sharedPoolMilli: 7000,
		perNUMA:         map[string]float64{"0": 4, "1": 0},
	}

	p := newMetricsTestPolicy(t, topoDualSocketHT, 1, cpuset.New(0), hint)
	st := &mockState{
		assignments:    state.ContainerCPUAssignments{"plrm-pod": {"shared-container": cpuset.New(4, 10)}},
		podAssignments: state.PodCPUAssignments{"plrm-pod": state.PodEntry{CPUSet: bubble}},
		defaultCPUSet:  allCPUs.Difference(bubble),
	}
	require.NoError(t, p.Start(logger, st))
	assertCPUMetrics(t, busy)

	pod := makePodWithContainersAndPodLevelResources("plrm-pod", "4", "4", nil, []containerSpec{
		{name: "gu-container", request: "2", limit: "2"},
		{name: "shared-container"},
	})
	require.NoError(t, p.AllocatePod(logger, st, pod, lifecycle.AddOperation))

	// Only the fresh bubble is accounted, the stale allocation is gone.
	assertCPUMetrics(t, busy)
	cset, ok := st.GetCPUSet("plrm-pod", "gu-container")
	require.True(t, ok, "fresh allocation should assign the guaranteed container")
	require.True(t, cset.Equals(cpuset.New(2, 8)), "unexpected guaranteed container assignment %s", cset)
}

func TestStaticPolicyMetricsPerNUMA(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	hintNUMA0 := &topologymanager.TopologyHint{NUMANodeAffinity: newNUMAAffinity(0), Preferred: true}
	hintNUMA1 := &topologymanager.TopologyHint{NUMANodeAffinity: newNUMAAffinity(1), Preferred: true}

	p := newMetricsTestPolicy(t, topoDualSocketHT, 1, cpuset.New(0), hintNUMA0)
	st := &mockState{assignments: state.ContainerCPUAssignments{}, defaultCPUSet: cpuset.New(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)}
	require.NoError(t, p.Start(logger, st))
	idle := cpuMetricsSnapshot{
		exclusiveCPUs:   0,
		sharedPoolMilli: 11000,
		perNUMA:         map[string]float64{"0": 0, "1": 0},
	}
	assertCPUMetrics(t, idle)

	podA := makePod("podA", "contA", "2", "2")
	require.NoError(t, p.Allocate(logger, st, podA, &podA.Spec.Containers[0], lifecycle.AddOperation))
	assertCPUMetrics(t, cpuMetricsSnapshot{exclusiveCPUs: 2, sharedPoolMilli: 9000, perNUMA: map[string]float64{"0": 2, "1": 0}})

	p.affinity = topologymanager.NewFakeManagerWithHint(logger, hintNUMA1)
	podB := makePod("podB", "contB", "2", "2")
	require.NoError(t, p.Allocate(logger, st, podB, &podB.Spec.Containers[0], lifecycle.AddOperation))
	assertCPUMetrics(t, cpuMetricsSnapshot{exclusiveCPUs: 4, sharedPoolMilli: 7000, perNUMA: map[string]float64{"0": 2, "1": 2}})

	// The NUMA node 0 series must drop to zero, not disappear or keep the last value.
	require.NoError(t, p.RemoveContainer(logger, st, "podA", "contA"))
	assertCPUMetrics(t, cpuMetricsSnapshot{exclusiveCPUs: 2, sharedPoolMilli: 9000, perNUMA: map[string]float64{"0": 0, "1": 2}})

	require.NoError(t, p.RemoveContainer(logger, st, "podB", "contB"))
	assertCPUMetrics(t, idle)
}

func TestStaticPolicyMetricsRestartConsistencyContainerScope(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)

	p := newMetricsTestPolicy(t, topoSingleSocketHT, 1, cpuset.New(0), nil)
	st := &mockState{assignments: state.ContainerCPUAssignments{}, defaultCPUSet: cpuset.New(0, 1, 2, 3, 4, 5, 6, 7)}
	require.NoError(t, p.Start(logger, st))

	pod := makeMultiContainerPod(
		[]struct{ request, limit string }{{"4000m", "4000m"}},
		[]struct{ request, limit string }{{"2000m", "2000m"}})
	require.NoError(t, p.Allocate(logger, st, pod, &pod.Spec.InitContainers[0], lifecycle.AddOperation))
	require.NoError(t, p.Allocate(logger, st, pod, &pod.Spec.Containers[0], lifecycle.AddOperation))
	busy := readCPUMetrics(t)

	// A kubelet restart recomputes the gauges from the checkpointed state, which
	// must report the same values as the allocation path, even though the app
	// container reuses CPUs of the init container.
	resetCPUMetrics()
	p.initializeMetrics(logger, st)

	assertCPUMetrics(t, busy)
}

func TestStaticPolicyMetricsRestartConsistencyPodLevelPartiallyReleased(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.PodLevelResources, true)
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.PodLevelResourceManagers, true)

	logger, _ := ktesting.NewTestContext(t)
	hint := &topologymanager.TopologyHint{NUMANodeAffinity: newNUMAAffinity(0), Preferred: true}

	p := newMetricsTestPolicy(t, topoDualSocketHT, 1, cpuset.New(0), hint)
	st := &mockState{assignments: state.ContainerCPUAssignments{}, defaultCPUSet: cpuset.New(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)}
	require.NoError(t, p.Start(logger, st))

	pod := makePodWithContainersAndPodLevelResources("plrm-pod", "4", "4", nil, []containerSpec{
		{name: "gu-container", request: "2", limit: "2"},
		{name: "shared-container"},
	})
	require.NoError(t, p.AllocatePod(logger, st, pod, lifecycle.AddOperation))
	busy := cpuMetricsSnapshot{
		exclusiveCPUs:   4,
		sharedPoolMilli: 7000,
		perNUMA:         map[string]float64{"0": 4, "1": 0},
	}
	assertCPUMetrics(t, busy)

	require.NoError(t, p.RemoveContainer(logger, st, "plrm-pod", "gu-container"))

	// The whole bubble must still be accounted after a kubelet restart, even though some container assignments are gone.
	resetCPUMetrics()
	p.initializeMetrics(logger, st)
	assertCPUMetrics(t, busy)

	require.NoError(t, p.RemoveContainer(logger, st, "plrm-pod", "shared-container"))
	assertCPUMetrics(t, cpuMetricsSnapshot{exclusiveCPUs: 0, sharedPoolMilli: 11000, perNUMA: map[string]float64{"0": 0, "1": 0}})
}

func TestStaticPolicyMetricsRestartConsistencyPodLevelRestoredAfterRestartAndReleased(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.PodLevelResources, true)
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.PodLevelResourceManagers, true)

	logger, _ := ktesting.NewTestContext(t)
	hint := &topologymanager.TopologyHint{NUMANodeAffinity: newNUMAAffinity(0), Preferred: true}

	p := newMetricsTestPolicy(t, topoDualSocketHT, 1, cpuset.New(0), hint)
	st := &mockState{assignments: state.ContainerCPUAssignments{}, defaultCPUSet: cpuset.New(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)}
	require.NoError(t, p.Start(logger, st))

	pod := makePodWithContainersAndPodLevelResources("plrm-pod", "4", "4", nil, []containerSpec{
		{name: "gu-container", request: "2", limit: "2"},
		{name: "shared-container"},
	})
	require.NoError(t, p.AllocatePod(logger, st, pod, lifecycle.AddOperation))
	busy := cpuMetricsSnapshot{
		exclusiveCPUs:   4,
		sharedPoolMilli: 7000,
		perNUMA:         map[string]float64{"0": 4, "1": 0},
	}
	assertCPUMetrics(t, busy)
	defaultBefore := st.GetDefaultCPUSet()

	// Re-admitting the pod after a kubelet restart must restore the allocation
	// as-is, so neither the gauges nor the default CPU set may move.
	resetCPUMetrics()
	p.initializeMetrics(logger, st)
	require.NoError(t, p.AllocatePod(logger, st, pod, lifecycle.AddOperation))
	assertCPUMetrics(t, busy)
	require.True(t, st.GetDefaultCPUSet().Equals(defaultBefore), "default CPU set should be unchanged, got %s", st.GetDefaultCPUSet())

	require.NoError(t, p.RemoveContainer(logger, st, "plrm-pod", "gu-container"))
	assertCPUMetrics(t, busy)

	require.NoError(t, p.RemoveContainer(logger, st, "plrm-pod", "shared-container"))
	assertCPUMetrics(t, cpuMetricsSnapshot{exclusiveCPUs: 0, sharedPoolMilli: 11000, perNUMA: map[string]float64{"0": 0, "1": 0}})
}

// resizeCounters are the counters a resize of exclusive CPUs updates.
type resizeCounters struct {
	pinningRequests      float64
	pinningErrors        float64
	allocations          float64
	exclusiveAssignments float64
}

func readResizeCounters(t *testing.T) resizeCounters {
	t.Helper()
	var c resizeCounters
	var err error
	c.pinningRequests, err = testutil.GetCounterMetricValue(metrics.CPUManagerPinningRequestsTotal)
	require.NoError(t, err)
	c.pinningErrors, err = testutil.GetCounterMetricValue(metrics.CPUManagerPinningErrorsTotal)
	require.NoError(t, err)
	c.allocations, err = testutil.GetCounterMetricValue(metrics.ResourceManagerAllocationsTotal.WithLabelValues(metrics.ResourceManagerCPU, metrics.ResourceManagerNode))
	require.NoError(t, err)
	c.exclusiveAssignments, err = testutil.GetCounterMetricValue(metrics.ResourceManagerContainerAssignments.WithLabelValues(metrics.ResourceManagerCPU, metrics.ResourceManagerExclusiveNode))
	require.NoError(t, err)
	return c
}

// requireResizeCounters checks how much the counters grew since before.
func requireResizeCounters(t *testing.T, before resizeCounters, expectedGrowth resizeCounters) {
	t.Helper()
	const delta = 0.001
	got := readResizeCounters(t)
	require.InDelta(t, expectedGrowth.pinningRequests, got.pinningRequests-before.pinningRequests, delta, "growth of cpu_manager_pinning_requests_total")
	require.InDelta(t, expectedGrowth.pinningErrors, got.pinningErrors-before.pinningErrors, delta, "growth of cpu_manager_pinning_errors_total")
	require.InDelta(t, expectedGrowth.allocations, got.allocations-before.allocations, delta, "growth of resource_manager_allocations_total")
	require.InDelta(t, expectedGrowth.exclusiveAssignments, got.exclusiveAssignments-before.exclusiveAssignments, delta, "growth of resource_manager_container_assignments_total")
}

// TestStaticPolicyMetricsResize checks that a resize, which is allocated on the
// scratch state of the admission, updates the metrics derived from its result
// only once it is committed, and that an attempt that changes no CPUs updates
// no metric.
func TestStaticPolicyMetricsResize(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.InPlacePodVerticalScalingExclusiveCPUs, true)
	logger, ctx := ktesting.NewTestContext(t)

	p := newMetricsTestPolicy(t, topoSingleSocketHT, 1, cpuset.New(0), nil)
	pod := makePod("podUID", "cont", "2", "2")
	m := &manager{
		policy:          p,
		state:           state.NewMemoryState(logger),
		lastUpdateState: state.NewMemoryState(logger),
		containerMap:    containermap.NewContainerMap(),
		sourcesReady:    &sourcesReadyStub{},
		activePods:      func() []*v1.Pod { return []*v1.Pod{pod} },
	}
	require.NoError(t, p.Start(logger, m.state))
	require.NoError(t, m.Allocate(ctx, pod, &pod.Spec.Containers[0], lifecycle.AddOperation))
	allocated := cpuMetricsSnapshot{exclusiveCPUs: 2, sharedPoolMilli: 5000, perNUMA: map[string]float64{"0": 2}}
	assertCPUMetrics(t, allocated)

	resize := func(pod *v1.Pod, result lifecycle.AdmitResult) error {
		t.Helper()
		m.GetTopologyHints(logger, pod, &pod.Spec.Containers[0], lifecycle.UpdateOperation)
		err := m.Allocate(ctx, pod, &pod.Spec.Containers[0], lifecycle.UpdateOperation)
		m.CompleteAdmit(ctx, pod, lifecycle.UpdateOperation, result)
		return err
	}

	scaledUp := makePod("podUID", "cont", "4", "4")
	before := readResizeCounters(t)
	require.NoError(t, resize(scaledUp, lifecycle.AdmitFailure))
	requireResizeCounters(t, before, resizeCounters{pinningRequests: 1})
	assertCPUMetrics(t, allocated)

	before = readResizeCounters(t)
	require.NoError(t, resize(scaledUp, lifecycle.AdmitSuccess))
	requireResizeCounters(t, before, resizeCounters{pinningRequests: 1, allocations: 1})
	resized := cpuMetricsSnapshot{exclusiveCPUs: 4, sharedPoolMilli: 3000, perNUMA: map[string]float64{"0": 4}}
	assertCPUMetrics(t, resized)

	// The exclusive CPUs do not change, as when only memory is resized.
	before = readResizeCounters(t)
	require.NoError(t, resize(scaledUp, lifecycle.AdmitSuccess))
	requireResizeCounters(t, before, resizeCounters{})
	assertCPUMetrics(t, resized)

	// Only 3 free CPUs are left, so the resize to 8 CPUs fails. The error must
	// not have the reason v1.PodReasonInfeasible, so that the allocation
	// manager counts the rejection in pod_infeasible_resizes_total.
	before = readResizeCounters(t)
	err := resize(makePod("podUID", "cont", "8", "8"), lifecycle.AdmitFailure)
	require.Error(t, err)
	result := admission.GetPodAdmitResult(err)
	require.Equal(t, lifecycle.RejectionInfeasible, result.RejectionType)
	require.NotEqual(t, v1.PodReasonInfeasible, result.Reason)
	requireResizeCounters(t, before, resizeCounters{pinningRequests: 1, pinningErrors: 1})
	assertCPUMetrics(t, resized)

	// A pod admitted again with a resize that was not applied, for example
	// after a kubelet restart, is resized on the state, so the metrics are
	// updated at once, and the attempt is counted once.
	before = readResizeCounters(t)
	scaledDown := makePod("podUID", "cont", "2", "2")
	require.NoError(t, p.Allocate(logger, m.state, scaledDown, &scaledDown.Spec.Containers[0], lifecycle.AddOperation))
	requireResizeCounters(t, before, resizeCounters{pinningRequests: 1, allocations: 1})
	assertCPUMetrics(t, allocated)
}

func TestStaticPolicyMetricsCPUsAlignment(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.PodLevelResources, true)
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.PodLevelResourceManagers, true)

	testCases := []struct {
		name            string
		assignedCPUs    cpuset.CPUSet
		expectedMetrics cpuAlignmentMetricsSnapshot
		scope           string
		pod             *v1.Pod
		readmission     bool
		expectedErr     error
	}{
		{
			name:            "pod scope, full physical core (2 CPUs) is counted as aligned",
			assignedCPUs:    cpuset.New(),
			expectedMetrics: cpuAlignmentMetricsSnapshot{physicalCPUAligned: 1, uncoreCacheAligned: 1}, // topoDualSocketHT do not set UncoreCacheID, so every successful allocation is uncore aligned.
			scope:           metrics.AlignScopePod,
			pod:             makePodWithPodLevelResources("plrm-pod1", "2", "2", "ctn1", "1", "1"),
		},
		{
			name:            "container scope, full physical cores (6 CPUs) are counted as aligned",
			assignedCPUs:    cpuset.New(),
			expectedMetrics: cpuAlignmentMetricsSnapshot{physicalCPUAligned: 1, uncoreCacheAligned: 1},
			scope:           metrics.AlignScopeContainer,
			pod:             makePod("pod1", "ctn1", "6", "6"),
		},
		{
			name:            "pod scope, partial physical cores (3 CPUs) fails",
			assignedCPUs:    cpuset.New(),
			expectedMetrics: cpuAlignmentMetricsSnapshot{physicalCPUFailed: 1},
			scope:           metrics.AlignScopePod,
			pod:             makePodWithPodLevelResources("plrm-pod1", "3", "3", "ctn1", "1", "1"),
			expectedErr:     SMTAlignmentError{},
		},
		{
			name:            "container scope, partial physical core (1 CPU) fails",
			assignedCPUs:    cpuset.New(),
			expectedMetrics: cpuAlignmentMetricsSnapshot{physicalCPUFailed: 1},
			scope:           metrics.AlignScopeContainer,
			pod:             makePod("pod1", "ctn1", "1", "1"),
			expectedErr:     SMTAlignmentError{},
		},
		{
			name:            "pod scope, request larger than the free physical cores fails",
			assignedCPUs:    cpuset.New(2, 3, 4, 5, 8, 9, 10, 11),
			expectedMetrics: cpuAlignmentMetricsSnapshot{physicalCPUFailed: 1},
			scope:           metrics.AlignScopePod,
			pod:             makePodWithPodLevelResources("plrm-pod1", "4", "4", "ctn1", "1", "1"),
			expectedErr:     SMTAlignmentError{},
		},
		{
			name:            "container scope, full physical core (2 CPUs) is counted as aligned, re-admission enabled",
			assignedCPUs:    cpuset.New(),
			expectedMetrics: cpuAlignmentMetricsSnapshot{physicalCPUAligned: 1, uncoreCacheAligned: 1},
			scope:           metrics.AlignScopeContainer,
			pod:             makePod("pod1", "ctn1", "2", "2"),
			readmission:     true,
		},
		{
			name:            "pod scope, full physical cores (4 CPUs) are counted as aligned, re-admission enabled",
			assignedCPUs:    cpuset.New(),
			expectedMetrics: cpuAlignmentMetricsSnapshot{physicalCPUAligned: 1, uncoreCacheAligned: 1},
			scope:           metrics.AlignScopePod,
			pod:             makePodWithPodLevelResources("plrm-pod1", "4", "4", "ctn1", "1", "1"),
			readmission:     true,
		},
		{
			name:            "pod scope, partial physical core (1 CPUs) fails, re-admission enabled",
			assignedCPUs:    cpuset.New(),
			expectedMetrics: cpuAlignmentMetricsSnapshot{physicalCPUFailed: 1},
			scope:           metrics.AlignScopePod,
			pod:             makePodWithPodLevelResources("plrm-pod1", "1", "1", "ctn1", "250m", "250m"),
			readmission:     true,
			expectedErr:     SMTAlignmentError{},
		},
		{
			name:            "pod scope, non-SMT error does not count as alignment failure",
			assignedCPUs:    cpuset.New(),
			expectedMetrics: cpuAlignmentMetricsSnapshot{},
			scope:           metrics.AlignScopePod,
			pod:             makeMultiContainerPodWithOptionsAndPodLevelResources("2", nil, []*containerOptions{{name: "ctn1", request: "2", limit: "2"}, {name: "ctn3", request: "250m", limit: "250m"}}),
			expectedErr:     &admission.EmptyPodSharedPoolError{},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			logger, _ := ktesting.NewTestContext(t)
			hint := &topologymanager.TopologyHint{NUMANodeAffinity: newNUMAAffinity(0), Preferred: true}

			opts := map[string]string{"full-pcpus-only": "true"}
			p := newMetricsTestPolicyWithOptions(t, topoDualSocketHT, 1, cpuset.New(0), hint, opts)

			st := &mockState{assignments: state.ContainerCPUAssignments{"pod2": {"ctn2": tc.assignedCPUs}}, defaultCPUSet: topoDualSocketHT.CPUDetails.CPUs().Difference(tc.assignedCPUs)}
			require.NoError(t, p.Start(logger, st))

			allocateAndAssert := func(expected cpuAlignmentMetricsSnapshot) {
				t.Helper()
				var (
					unusedScope string
					err         error
				)
				metrics.ContainerAlignedComputeResources.Reset()
				metrics.ContainerAlignedComputeResourcesFailure.Reset()

				switch tc.scope {
				case metrics.AlignScopeContainer:
					err = p.Allocate(logger, st, tc.pod, &tc.pod.Spec.Containers[0], lifecycle.AddOperation)
					unusedScope = metrics.AlignScopePod
				case metrics.AlignScopePod:
					err = p.AllocatePod(logger, st, tc.pod, lifecycle.AddOperation)
					unusedScope = metrics.AlignScopeContainer
				default:
					t.Fatalf("unknown %s scope", tc.scope)
				}

				if tc.expectedErr == nil {
					require.NoError(t, err)
				} else {
					require.Equal(t, fmt.Sprintf("%T", tc.expectedErr), fmt.Sprintf("%T", err))
				}
				assertCPUsAlignmentMetrics(t, unusedScope, cpuAlignmentMetricsSnapshot{})
				assertCPUsAlignmentMetrics(t, tc.scope, expected)
			}

			allocateAndAssert(tc.expectedMetrics)

			if tc.readmission {
				// Emulate a kubelet restart: counters are lost, allocation is restored from state;
				// uncoreCacheAligned = 0, because on re-admission only physical_cpu is counted.
				tc.expectedMetrics.uncoreCacheAligned = 0
				allocateAndAssert(tc.expectedMetrics)
			}
		})
	}
}

func TestStaticPolicyMetricsCPUsAlignmentResize(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.InPlacePodVerticalScalingExclusiveCPUs, true)

	testCases := []struct {
		name            string
		allocated       cpuMetricsSnapshot
		baselineCPUs    string
		resizedCPUs     string
		expectedMetrics cpuAlignmentMetricsSnapshot
		expectedErr     error
	}{
		{
			name:            "resize to full physical cores (4 CPUs) is counted as aligned",
			baselineCPUs:    "2",
			resizedCPUs:     "4",
			expectedMetrics: cpuAlignmentMetricsSnapshot{physicalCPUAligned: 1, uncoreCacheAligned: 1}, // topoSingleSocketHT do not set UncoreCacheID, so every successful allocation is uncore aligned.
			allocated:       cpuMetricsSnapshot{exclusiveCPUs: 4, sharedPoolMilli: 3000, perNUMA: map[string]float64{"0": 4}},
		},
		{
			name:            "resize to a partial physical cores (3 CPUs) fails",
			baselineCPUs:    "2",
			resizedCPUs:     "3",
			expectedMetrics: cpuAlignmentMetricsSnapshot{physicalCPUFailed: 1},
			expectedErr:     SMTAlignmentError{},
			allocated:       cpuMetricsSnapshot{exclusiveCPUs: 2, sharedPoolMilli: 5000, perNUMA: map[string]float64{"0": 2}},
		},
		{
			name:            "resize below the baseline fails, non-SMT error does not count as alignment failure",
			baselineCPUs:    "4",
			resizedCPUs:     "2",
			expectedMetrics: cpuAlignmentMetricsSnapshot{},
			expectedErr:     resizeFeasibilityError{},
			allocated:       cpuMetricsSnapshot{exclusiveCPUs: 4, sharedPoolMilli: 3000, perNUMA: map[string]float64{"0": 4}},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			logger, _ := ktesting.NewTestContext(t)

			opts := map[string]string{"full-pcpus-only": "true"}
			p := newMetricsTestPolicyWithOptions(t, topoSingleSocketHT, 1, cpuset.New(0), nil, opts)

			st := state.NewMemoryState(logger)
			require.NoError(t, p.Start(logger, st))

			pod := makePod("pod1", "ctn1", tc.baselineCPUs, tc.baselineCPUs)
			require.NoError(t, p.Allocate(logger, st, pod, &pod.Spec.Containers[0], lifecycle.AddOperation))

			// Emulate a kubelet restart: counters are lost, resize was admitted but not
			// committed => spec has the resized CPUs, the state still holds the baseline assignment.
			metrics.ContainerAlignedComputeResources.Reset()
			metrics.ContainerAlignedComputeResourcesFailure.Reset()
			resizedPod := makePod("pod1", "ctn1", tc.resizedCPUs, tc.resizedCPUs)

			err := p.Allocate(logger, st, resizedPod, &resizedPod.Spec.Containers[0], lifecycle.AddOperation)
			if tc.expectedErr == nil {
				require.NoError(t, err)
			} else {
				require.Equal(t, fmt.Sprintf("%T", tc.expectedErr), fmt.Sprintf("%T", err))
			}

			assertCPUsAlignmentMetrics(t, metrics.AlignScopeContainer, tc.expectedMetrics)
			assertCPUsAlignmentMetrics(t, metrics.AlignScopePod, cpuAlignmentMetricsSnapshot{})
			assertCPUMetrics(t, tc.allocated)
		})
	}
}
