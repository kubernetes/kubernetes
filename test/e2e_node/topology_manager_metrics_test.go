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

package e2enode

import (
	"context"
	"fmt"
	"math"
	"strconv"
	"time"

	"github.com/onsi/ginkgo/v2"
	"github.com/onsi/gomega"
	"github.com/onsi/gomega/gstruct"
	"github.com/onsi/gomega/types"

	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	apimachinerytypes "k8s.io/apimachinery/pkg/types"
	"k8s.io/kubernetes/pkg/features"
	kubeletconfig "k8s.io/kubernetes/pkg/kubelet/apis/config"
	"k8s.io/kubernetes/pkg/kubelet/cm/cpumanager"
	"k8s.io/kubernetes/pkg/kubelet/cm/topologymanager"
	"k8s.io/kubernetes/test/e2e/common/node/framework/cgroups"
	"k8s.io/kubernetes/test/e2e/common/node/framework/podresize"
	"k8s.io/kubernetes/test/e2e/feature"
	"k8s.io/kubernetes/test/e2e/framework"
	e2epod "k8s.io/kubernetes/test/e2e/framework/pod"
	e2eskipper "k8s.io/kubernetes/test/e2e/framework/skipper"
	admissionapi "k8s.io/pod-security-admission/api"
)

var _ = SIGDescribe("Topology Manager Metrics", framework.WithSerial(), feature.TopologyManager, func() {
	f := framework.NewDefaultFramework("topologymanager-metrics")
	f.NamespacePodSecurityLevel = admissionapi.LevelPrivileged

	ginkgo.Context("when querying /metrics", func() {
		var oldCfg *kubeletconfig.KubeletConfiguration
		var testPod *v1.Pod
		var cpusNumPerNUMA int

		ginkgo.BeforeEach(func(ctx context.Context) {
			var err error
			if oldCfg == nil {
				oldCfg, err = getCurrentKubeletConfig(ctx)
				framework.ExpectNoError(err)
			}

			_, _, _, cpusNumPerNUMA = hostCheck()

			policy := topologymanager.PolicySingleNumaNode
			scope := podScopeTopology

			newCfg, _ := configureTopologyManagerInKubelet(oldCfg, policy, scope, nil, nil, 0)
			updateKubeletConfig(ctx, f, newCfg, true)

		})

		ginkgo.AfterEach(func(ctx context.Context) {
			if testPod != nil {
				deletePodSyncByName(ctx, f, testPod.Name)
			}
			updateKubeletConfig(ctx, f, oldCfg, true)
		})

		ginkgo.It("should report zero admission counters after a fresh restart", func(ctx context.Context) {
			// we updated the kubelet config in BeforeEach, so we can assume we start fresh.
			// being [Serial], we can also assume noone else but us is running pods.
			ginkgo.By("Checking the topologymanager metrics right after the kubelet restart, with no pods running")

			idFn := makeCustomPairID("scope", "boundary")
			matchResourceMetrics := gstruct.MatchKeys(gstruct.IgnoreExtras, gstruct.Keys{
				"kubelet_topology_manager_admission_requests_total": gstruct.MatchAllElements(nodeID, gstruct.Elements{
					"": timelessSample(0),
				}),
				"kubelet_topology_manager_admission_errors_total": gstruct.MatchAllElements(nodeID, gstruct.Elements{
					"": timelessSample(0),
				}),
				"kubelet_container_aligned_compute_resources_failure_count": gstruct.MatchElements(idFn, gstruct.IgnoreExtras, gstruct.Elements{
					"container::numa_node": timelessSample(0),
					"pod::numa_node":       timelessSample(0),
				}),
				"kubelet_topology_manager_admission_duration_ms_count": gstruct.MatchElements(nodeID, gstruct.IgnoreExtras, gstruct.Elements{
					"": timelessSample(0),
				}),
			})

			ginkgo.By("Giving the Kubelet time to start up and produce metrics")
			gomega.Eventually(ctx, getKubeletMetrics, 2*time.Minute, 10*time.Second).Should(matchResourceMetrics)
			ginkgo.By("Ensuring the metrics match the expectations a few more times")
			gomega.Consistently(ctx, getKubeletMetrics, 2*time.Minute, 10*time.Second).Should(matchResourceMetrics)
		})

		ginkgo.It("should report admission failures when the topology manager alignment is known to fail", func(ctx context.Context) {
			ginkgo.By("Creating the test pod which will be rejected for TopologyAffinity")
			testPod = e2epod.NewPodClient(f).Create(ctx, makeGuaranteedCPUExclusiveSleeperPod("topology-affinity-err", cpusNumPerNUMA+1))

			// we updated the kubelet config in BeforeEach, so we can assume we start fresh.
			// being [Serial], we can also assume noone else but us is running pods.
			ginkgo.By("Checking the topologymanager metrics right after the kubelet restart, with pod failed to admit")

			idFn := makeCustomPairID("scope", "boundary")
			matchResourceMetrics := gstruct.MatchKeys(gstruct.IgnoreExtras, gstruct.Keys{
				"kubelet_topology_manager_admission_requests_total": gstruct.MatchAllElements(nodeID, gstruct.Elements{
					"": timelessSample(1),
				}),
				"kubelet_topology_manager_admission_errors_total": gstruct.MatchAllElements(nodeID, gstruct.Elements{
					"": timelessSample(1),
				}),
				"kubelet_container_aligned_compute_resources_failure_count": gstruct.MatchElements(idFn, gstruct.IgnoreExtras, gstruct.Elements{
					"container::numa_node": timelessSample(0),
					"pod::numa_node":       timelessSample(1),
				}),
				"kubelet_topology_manager_admission_duration_ms_count": gstruct.MatchElements(nodeID, gstruct.IgnoreExtras, gstruct.Elements{
					"": checkMetricValueGreaterThan(0),
				}),
			})

			ginkgo.By("Giving the Kubelet time to start up and produce metrics")
			gomega.Eventually(ctx, getKubeletMetrics, 2*time.Minute, 10*time.Second).Should(matchResourceMetrics)
			ginkgo.By("Ensuring the metrics match the expectations a few more times")
			gomega.Consistently(ctx, getKubeletMetrics, 2*time.Minute, 10*time.Second).Should(matchResourceMetrics)
		})

		ginkgo.It("should not report any admission failures when the topology manager alignment is expected to succeed", func(ctx context.Context) {
			ginkgo.By("Creating the test pod")
			testPod = e2epod.NewPodClient(f).Create(ctx, makeGuaranteedCPUExclusiveSleeperPod("topology-alignment-ok", cpusNumPerNUMA))

			// we updated the kubelet config in BeforeEach, so we can assume we start fresh.
			// being [Serial], we can also assume noone else but us is running pods.
			ginkgo.By("Checking the topologymanager metrics right after the kubelet restart, with pod should be admitted")

			idFn := makeCustomPairID("scope", "boundary")
			matchResourceMetrics := gstruct.MatchKeys(gstruct.IgnoreExtras, gstruct.Keys{
				"kubelet_topology_manager_admission_requests_total": gstruct.MatchAllElements(nodeID, gstruct.Elements{
					"": timelessSample(1),
				}),
				"kubelet_topology_manager_admission_errors_total": gstruct.MatchAllElements(nodeID, gstruct.Elements{
					"": timelessSample(0),
				}),
				"kubelet_container_aligned_compute_resources_failure_count": gstruct.MatchElements(idFn, gstruct.IgnoreExtras, gstruct.Elements{
					"container::numa_node": timelessSample(0),
					"pod::numa_node":       timelessSample(0),
				}),
				"kubelet_topology_manager_admission_duration_ms_count": gstruct.MatchElements(nodeID, gstruct.IgnoreExtras, gstruct.Elements{
					"": checkMetricValueGreaterThan(0),
				}),
			})

			ginkgo.By("Giving the Kubelet time to start up and produce metrics")
			gomega.Eventually(ctx, getKubeletMetrics, 2*time.Minute, 10*time.Second).Should(matchResourceMetrics)
			ginkgo.By("Ensuring the metrics match the expectations a few more times")
			gomega.Consistently(ctx, getKubeletMetrics, 2*time.Minute, 10*time.Second).Should(matchResourceMetrics)
		})

		ginkgo.It("[alignment] should return updated alignment counters when pod successfully run", func(ctx context.Context) {
			ginkgo.By("Creating the test pod")
			testPod = e2epod.NewPodClient(f).Create(ctx, makeGuaranteedCPUExclusiveSleeperPod("count-align-numa-ok", cpusNumPerNUMA))

			// we updated the kubelet config in BeforeEach, so we can assume we start fresh.
			// being [Serial], we can also assume noone else but us is running pods.
			ginkgo.By("Checking the cpumanager metrics right after the kubelet restart, with pod should be admitted")

			idFn := makeCustomPairID("scope", "boundary")
			matchAlignmentMetrics := gstruct.MatchKeys(gstruct.IgnoreExtras, gstruct.Keys{
				"kubelet_container_aligned_compute_resources_count": gstruct.MatchAllElements(idFn, gstruct.Elements{
					"container::numa_node": timelessSample(0),
					"pod::numa_node":       timelessSample(1),
				}),
				"kubelet_container_aligned_compute_resources_failure_count": gstruct.MatchElements(idFn, gstruct.IgnoreExtras, gstruct.Elements{
					"container::numa_node": timelessSample(0),
					"pod::numa_node":       timelessSample(0),
				}),
			})

			ginkgo.By("Giving the Kubelet time to update the alignment metrics")
			gomega.Eventually(ctx, getKubeletMetrics, 1*time.Minute, 15*time.Second).Should(matchAlignmentMetrics)
			ginkgo.By("Ensuring the metrics match the expectations about alignment metrics a few more times")
			gomega.Consistently(ctx, getKubeletMetrics, 1*time.Minute, 15*time.Second).Should(matchAlignmentMetrics)
		})
	})
})

// The Topology Manager admits a resize before the predicate admit handler, which can still reject it for
// the node allocatable CPU left. Such a resize is deferred, and the kubelet retries it. The Topology
// Manager admits it on every retry, but it counts it in the alignment metric only once the resize is
// admitted by every admit handler.
var _ = SIGDescribe("Topology Manager Metrics of a deferred resize", ginkgo.Ordered, ginkgo.ContinueOnFailure, framework.WithSerial(), feature.TopologyManager, feature.InPlacePodVerticalScaling, func() {
	f := framework.NewDefaultFramework("topologymanager-metrics-resize")
	f.NamespacePodSecurityLevel = admissionapi.LevelPrivileged

	// original kubeletconfig before the context start, to be restored
	var oldCfg *kubeletconfig.KubeletConfiguration
	// tracks all the pods created by a It() block
	var podMap map[string]*v1.Pod

	ginkgo.BeforeAll(func(ctx context.Context) {
		var err error
		oldCfg, err = getCurrentKubeletConfig(ctx)
		framework.ExpectNoError(err)

		e2enodeCgroupV2Enabled = IsCgroup2UnifiedMode()
		framework.Logf("cgroup V2 enabled: %v", e2enodeCgroupV2Enabled)
	})

	ginkgo.AfterAll(func(ctx context.Context) {
		updateKubeletConfig(ctx, f, oldCfg, true)
	})

	ginkgo.BeforeEach(func(ctx context.Context) {
		podMap = make(map[string]*v1.Pod)
	})

	ginkgo.JustBeforeEach(func(ctx context.Context) {
		if !e2enodeCgroupV2Enabled {
			e2eskipper.Skipf("Skipping since CgroupV2 not used")
		}
	})

	ginkgo.AfterEach(func(ctx context.Context) {
		deletePodsAsync(ctx, f, podMap)
	})

	for _, scope := range []string{containerScopeTopology, podScopeTopology} {
		framework.It(fmt.Sprintf("should count a deferred resize once it is admitted, with the none CPU manager policy and the %s scope", scope), func(ctx context.Context) {
			testAlignmentMetricOfDeferredResize(ctx, f, oldCfg, podMap, string(cpumanager.PolicyNone), scope)
		})

		// With the static CPU manager policy, the resize changes the exclusive CPUs of the container.
		framework.It(fmt.Sprintf("should count a deferred resize of exclusive CPUs once it is admitted, with the static CPU manager policy and the %s scope", scope), feature.CPUManager, feature.InPlacePodVerticalScalingExclusiveCPUs, framework.WithFeatureGate(features.InPlacePodVerticalScalingExclusiveCPUs), func(ctx context.Context) {
			testAlignmentMetricOfDeferredResize(ctx, f, oldCfg, podMap, string(cpumanager.PolicyStatic), scope)
		})
	}
})

// testAlignmentMetricOfDeferredResize resizes a pod with two containers, so that the resize is deferred for
// the node allocatable CPU left, and checks that the Topology Manager counts the resize in the alignment
// metric only once it is admitted. The pods it creates are added to podMap.
func testAlignmentMetricOfDeferredResize(ctx context.Context, f *framework.Framework, oldCfg *kubeletconfig.KubeletConfiguration, podMap map[string]*v1.Pod, cpuManagerPolicy, scope string) {
	// The test pod has 2 containers with 1 CPU each. The resize gives 2 CPUs to the first.
	const baselineCPUCount = 2
	const resizedCPUCount = 3
	baselineContainers := []podresize.ResizableContainerInfo{
		{
			Name:      "gu-container-1",
			Resources: &cgroups.ContainerResources{CPUReq: "1000m", CPULim: "1000m", MemReq: "200Mi", MemLim: "200Mi"},
		},
		{
			Name:      "gu-container-2",
			Resources: &cgroups.ContainerResources{CPUReq: "1000m", CPULim: "1000m", MemReq: "200Mi", MemLim: "200Mi"},
		},
	}
	desiredContainers := []podresize.ResizableContainerInfo{
		{
			Name:      "gu-container-1",
			Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
		},
		{
			Name:      "gu-container-2",
			Resources: &cgroups.ContainerResources{CPUReq: "1000m", CPULim: "1000m", MemReq: "200Mi", MemLim: "200Mi"},
		},
	}
	// The count of the resources that the Topology Manager aligns in one admission of the test pod:
	// its containers in the container scope, the pod in the pod scope.
	alignedPerAdmission := 1
	if scope == containerScopeTopology {
		alignedPerAdmission = len(baselineContainers)
	}

	const kubeReservedCPU = "500m"
	cfg := configureCPUManagerInKubelet(oldCfg, &cpuManagerKubeletArguments{
		policyName: cpuManagerPolicy,
		enableInPlacePodVerticalScalingExclusiveCPUs: cpuManagerPolicy == string(cpumanager.PolicyStatic),
		topologyManagerPolicy:                        topologymanager.PolicySingleNumaNode,
		topologyManagerScope:                         scope,
	})
	cfg.ReservedSystemCPUs = ""
	cfg.KubeReserved["cpu"] = kubeReservedCPU
	updateKubeletConfig(ctx, f, cfg, true)

	reservedCPU := resource.MustParse(kubeReservedCPU)
	if systemReserved, ok := cfg.SystemReserved["cpu"]; ok {
		reservedCPU.Add(resource.MustParse(systemReserved))
	}
	reservedMilliCPUs := reservedCPU.MilliValue()
	var capacityMilliCPUs, allocatableMilliCPUs int64
	ginkgo.By("waiting for the node allocatable CPU to account for the reserved CPU")
	gomega.Eventually(ctx, func(g gomega.Gomega) {
		node := getLocalNode(ctx, f)
		capacity := node.Status.Capacity[v1.ResourceCPU]
		allocatable := node.Status.Allocatable[v1.ResourceCPU]
		capacityMilliCPUs, allocatableMilliCPUs = capacity.MilliValue(), allocatable.MilliValue()
		g.Expect(allocatableMilliCPUs).To(gomega.Equal(capacityMilliCPUs - reservedMilliCPUs))
	}).WithTimeout(time.Minute).WithPolling(f.Timeouts.Poll).Should(gomega.Succeed())

	// The filler pod leaves 2750m of the node allocatable CPU, e.g. with 4 CPUs it takes 750m of
	// 3500m. The test pod gets 2 CPUs. A resize to 3 CPUs fits the node allocatable CPU, which the API
	// server checks, and the CPUs that the static CPU manager policy can allocate, but not the node
	// allocatable CPU left, so the predicate admit handler rejects it until the filler pod is deleted.
	const allocatableMilliCPUsLeft = baselineCPUCount*1000 + 750
	// The CPU manager reserves whole CPUs, so the reserved CPU is rounded up.
	reservedCPUCount := (reservedMilliCPUs + 999) / 1000
	exclusiveCPUs := int(capacityMilliCPUs/1000 - reservedCPUCount)
	if exclusiveCPUs < resizedCPUCount {
		e2eskipper.Skipf("Skipping test: %d CPUs for exclusive allocation, the test needs at least %d", exclusiveCPUs, resizedCPUCount)
	}
	fillerMilliCPUs := allocatableMilliCPUs - allocatableMilliCPUsLeft
	if fillerMilliCPUs <= 0 {
		e2eskipper.Skipf("Skipping test: %dm of node allocatable CPU, the test needs more than %dm", allocatableMilliCPUs, allocatableMilliCPUsLeft)
	}

	ginkgo.By(fmt.Sprintf("creating a burstable pod requesting %dm of the %dm allocatable CPU", fillerMilliCPUs, allocatableMilliCPUs))
	fillerPod := makeCPUManagerBEPod("cpu-filler-pod", []ctnAttribute{
		{
			ctnName:    "cpu-filler-container",
			ctnCommand: "sleep 1d",
		},
	})
	fillerPod.Spec.Containers[0].Resources.Requests = v1.ResourceList{
		v1.ResourceCPU: *resource.NewMilliQuantity(fillerMilliCPUs, resource.DecimalSI),
	}
	fillerPod = e2epod.NewPodClient(f).CreateSync(ctx, fillerPod)
	podMap[string(fillerPod.UID)] = fillerPod

	expectedAligned, err := getNUMAAlignedResourcesCount(ctx, scope)
	framework.ExpectNoError(err, "failed to get the kubelet metrics")

	ginkgo.By(fmt.Sprintf("creating the test pod with %d containers with 1 CPU each", len(baselineContainers)))
	testPod := podresize.MakePodWithResizableContainers(f.Namespace.Name, "testpod", strconv.Itoa(time.Now().Nanosecond()), baselineContainers, nil)
	testPod = e2epod.MustMixinRestrictedPodSecurity(testPod)
	testPod = e2epod.NewPodClient(f).CreateSync(ctx, testPod)
	podMap[string(testPod.UID)] = testPod
	podresize.VerifyPodResources(testPod, baselineContainers, nil)

	ginkgo.By("verifying the admission of the test pod is counted in the alignment metric")
	expectedAligned += alignedPerAdmission
	gomega.Expect(getNUMAAlignedResourcesCount(ctx, scope)).To(gomega.Equal(expectedAligned))
	expectedRequests, err := getTopologyManagerAdmissionRequests(ctx)
	framework.ExpectNoError(err, "failed to get the kubelet metrics")

	ginkgo.By("resizing the CPUs of the first container of the test pod from 1 to 2")
	podClient := e2epod.PodClientNS(f, testPod.Namespace)
	patchedPod, err := podClient.Patch(ctx, testPod.Name, apimachinerytypes.StrategicMergePatchType,
		podresize.MakeResizePatch(baselineContainers, desiredContainers, nil, nil), metav1.PatchOptions{}, "resize")
	framework.ExpectNoError(err, "failed to patch pod for resize")

	ginkgo.By("waiting for the resize to be deferred for the node allocatable CPU left")
	WaitForPodResizeDeferred(ctx, f, patchedPod)
	deferredPod, err := podClient.Get(ctx, patchedPod.Name, metav1.GetOptions{})
	framework.ExpectNoError(err, "failed to get the pod with the deferred resize")
	gomega.Expect(deferredPod).To(HaveStatusConditionsMatchingRegex("Deferred.*Node didn't have enough resource: cpu"))
	expectedRequests++

	// The Topology Manager counts every admission request, so the requests show that it admitted
	// the resize again on each retry. The kubelet may also retry on its own, so they may grow more.
	for attempt := 1; attempt <= 2; attempt++ {
		ginkgo.By(fmt.Sprintf("retrying the deferred resize, attempt %d", attempt))
		triggerPendingResizeRetry(ctx, f, testPod, attempt)
		expectedRequests++
		gomega.Eventually(ctx, getTopologyManagerAdmissionRequests).WithTimeout(time.Minute).WithPolling(f.Timeouts.Poll).
			Should(gomega.BeNumerically(">=", expectedRequests), "the Topology Manager must admit the retried resize")
	}

	ginkgo.By("verifying the deferred resize is not counted in the alignment metric")
	gomega.Consistently(ctx, getNUMAAlignedResourcesCount).WithArguments(scope).
		WithTimeout(30 * time.Second).WithPolling(5 * time.Second).Should(gomega.Equal(expectedAligned))

	ginkgo.By("deleting the pod requesting the node allocatable CPU")
	deletePodSyncAndWait(ctx, f, fillerPod.Namespace, fillerPod.Name)
	delete(podMap, string(fillerPod.UID))

	ginkgo.By("retrying the resize, now admitted")
	triggerPendingResizeRetry(ctx, f, testPod, 3)
	expectedContainers := podresize.UpdateExpectedContainerRestarts(ctx, patchedPod, desiredContainers)
	resizedPod := podresize.WaitForPodResizeActuation(ctx, f, podClient, testPod, nil)
	podresize.VerifyPodResources(resizedPod, expectedContainers, nil)

	ginkgo.By("verifying the admitted resize is counted once in the alignment metric")
	expectedAligned += alignedPerAdmission
	gomega.Eventually(ctx, getNUMAAlignedResourcesCount).WithArguments(scope).
		WithTimeout(time.Minute).WithPolling(f.Timeouts.Poll).Should(gomega.Equal(expectedAligned))
	gomega.Consistently(ctx, getNUMAAlignedResourcesCount).WithArguments(scope).
		WithTimeout(30 * time.Second).WithPolling(5 * time.Second).Should(gomega.Equal(expectedAligned))
}

// triggerPendingResizeRetry updates the pod, so that the kubelet retries its pending resize without
// waiting for the periodic retry.
func triggerPendingResizeRetry(ctx context.Context, f *framework.Framework, pod *v1.Pod, attempt int) {
	ginkgo.GinkgoHelper()
	patch := fmt.Sprintf(`{"metadata":{"annotations":{"e2e-resize-retry":"%d"}}}`, attempt)
	_, err := e2epod.PodClientNS(f, pod.Namespace).Patch(ctx, pod.Name, apimachinerytypes.StrategicMergePatchType, []byte(patch), metav1.PatchOptions{})
	framework.ExpectNoError(err, "failed to update the test pod")
}

// getNUMAAlignedResourcesCount returns the count of the resources that the Topology Manager aligned to a
// NUMA node in the scope, from the kubelet metrics.
func getNUMAAlignedResourcesCount(ctx context.Context, scope string) (int, error) {
	metrics, err := getKubeletMetrics(ctx)
	if err != nil {
		return 0, err
	}
	var count float64
	for _, sample := range metrics["kubelet_container_aligned_compute_resources_count"] {
		if string(sample.Metric["scope"]) == scope && string(sample.Metric["boundary"]) == "numa_node" {
			count += float64(sample.Value)
		}
	}
	return int(math.Round(count)), nil
}

// getTopologyManagerAdmissionRequests returns the count of the admission requests of the Topology Manager,
// from the kubelet metrics.
func getTopologyManagerAdmissionRequests(ctx context.Context) (int, error) {
	metrics, err := getKubeletMetrics(ctx)
	if err != nil {
		return 0, err
	}
	var count float64
	for _, sample := range metrics["kubelet_topology_manager_admission_requests_total"] {
		count += float64(sample.Value)
	}
	return int(math.Round(count)), nil
}

func hostCheck() (int, int, int, int) {
	// this is a very rough check. We just want to rule out system that does NOT have
	// multi-NUMA nodes or at least 4 cores

	numaNodes := detectNUMANodes()
	if numaNodes < minNumaNodes {
		e2eskipper.Skipf("this test is intended to be run on a multi-node NUMA system")
	}

	coreCount := detectCoresPerSocket()
	if coreCount < minCoreCount {
		e2eskipper.Skipf("this test is intended to be run on a system with at least %d cores per socket", minCoreCount)
	}

	threadsPerCore := detectThreadPerCore()

	cpusNumPerNUMA := coreCount * threadsPerCore

	// It is safe to assume that the CPUs are distributed equally across
	// NUMA nodes and therefore number of CPUs on all NUMA nodes are same
	// so we just check the CPUs on the first NUMA node

	framework.Logf("numaNodes on the system %d", numaNodes)
	framework.Logf("Cores per NUMA on the system %d", coreCount)
	framework.Logf("Threads per Core on the system %d", threadsPerCore)
	framework.Logf("CPUs per NUMA on the system %d", cpusNumPerNUMA)

	return numaNodes, coreCount, threadsPerCore, cpusNumPerNUMA
}

func checkMetricValueGreaterThan(value interface{}) types.GomegaMatcher {
	return gstruct.PointTo(gstruct.MatchAllFields(gstruct.Fields{
		// We already check Metric when matching the Id
		"Metric":    gstruct.Ignore(),
		"Value":     gomega.BeNumerically(">", value),
		"Timestamp": gstruct.Ignore(),
		"Histogram": gstruct.Ignore(),
	}))
}
