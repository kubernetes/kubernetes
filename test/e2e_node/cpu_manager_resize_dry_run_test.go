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

package e2enode

import (
	"context"
	"fmt"
	"math"
	"strconv"
	"time"

	"github.com/onsi/ginkgo/v2"
	"github.com/onsi/gomega"

	v1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	apimachinerytypes "k8s.io/apimachinery/pkg/types"
	"k8s.io/kubernetes/pkg/features"
	kubeletconfig "k8s.io/kubernetes/pkg/kubelet/apis/config"
	"k8s.io/kubernetes/pkg/kubelet/cm/cpumanager"
	evictionapi "k8s.io/kubernetes/pkg/kubelet/eviction/api"
	"k8s.io/kubernetes/test/e2e/common/node/framework/cgroups"
	"k8s.io/kubernetes/test/e2e/common/node/framework/podresize"
	"k8s.io/kubernetes/test/e2e/feature"
	"k8s.io/kubernetes/test/e2e/framework"
	e2emetrics "k8s.io/kubernetes/test/e2e/framework/metrics"
	e2epod "k8s.io/kubernetes/test/e2e/framework/pod"
	e2eskipper "k8s.io/kubernetes/test/e2e/framework/skipper"
	admissionapi "k8s.io/pod-security-admission/api"
	"k8s.io/utils/cpuset"
)

// resizeAdmissionCounters are the kubelet counters of the admission and the allocation of exclusive CPUs
// that a resize can change.
type resizeAdmissionCounters struct {
	tmAdmissionRequests int
	tmAdmissionErrors   int
	cpuPinningRequests  int
	cpuPinningErrors    int
	alignmentFailures   int
}

// getResizeAdmissionCounters reads the resizeAdmissionCounters from the kubelet metrics.
func getResizeAdmissionCounters(ctx context.Context) (resizeAdmissionCounters, error) {
	metrics, err := getKubeletMetrics(ctx)
	if err != nil {
		return resizeAdmissionCounters{}, err
	}
	return resizeAdmissionCounters{
		tmAdmissionRequests: sumKubeletCounter(metrics, "kubelet_topology_manager_admission_requests_total"),
		tmAdmissionErrors:   sumKubeletCounter(metrics, "kubelet_topology_manager_admission_errors_total"),
		cpuPinningRequests:  sumKubeletCounter(metrics, "kubelet_cpu_manager_pinning_requests_total"),
		cpuPinningErrors:    sumKubeletCounter(metrics, "kubelet_cpu_manager_pinning_errors_total"),
		alignmentFailures:   sumKubeletCounter(metrics, "kubelet_container_aligned_compute_resources_failure_count"),
	}, nil
}

// sumKubeletCounter returns the sum of the samples of a counter of any labels. A counter vector without
// samples is not exposed, so a missing counter counts as 0.
func sumKubeletCounter(metrics e2emetrics.KubeletMetrics, name string) int {
	var sum float64
	for _, sample := range metrics[name] {
		sum += float64(sample.Value)
	}
	return int(math.Round(sum))
}

// When an admit handler rejects a resize, the kubelet keeps consulting the other admit handlers in dry run,
// so that a feasible resize blocked by one of them is deferred, and an infeasible one is reported as
// infeasible. In dry run, the Topology Manager allocates the exclusive CPUs of the resize on the scratch
// state of the CPU manager, which it discards, and it does not count the admission metrics.
//
// The eviction manager rejects a resize while the node has DiskPressure. A soft eviction threshold with a
// long grace period gives the node DiskPressure without evicting the pods.
var _ = SIGDescribe("CPU Manager resize admission in dry run", ginkgo.Ordered, ginkgo.ContinueOnFailure, framework.WithSlow(), framework.WithSerial(), framework.WithDisruptive(), feature.CPUManager, feature.InPlacePodVerticalScaling, feature.InPlacePodVerticalScalingExclusiveCPUs, feature.Eviction, framework.WithFeatureGate(features.InPlacePodVerticalScalingExclusiveCPUs), func() {
	f := framework.NewDefaultFramework("cpu-manager-resize-dry-run-test")
	f.NamespacePodSecurityLevel = admissionapi.LevelPrivileged

	// The node gets DiskPressure once the filler pod uses diskPressureMiB MiB of the node filesystem
	// more than when the kubelet is configured. The filler pod writes fillMiB MiB, more than enough.
	const diskPressureMiB = 200
	const fillMiB = 500
	const baselineCPUCount = 2

	// original kubeletconfig before the context start, to be restored
	var oldCfg *kubeletconfig.KubeletConfiguration
	var onlineCPUs cpuset.CPUSet
	var smtLevel int
	reservedCPUs := cpuset.New(0)
	// tracks all the pods created by a It() block
	var podMap map[string]*v1.Pod

	createPodSync := func(ctx context.Context, pod *v1.Pod) *v1.Pod {
		newPod := e2epod.NewPodClient(f).CreateSync(ctx, pod)
		podMap[string(newPod.UID)] = newPod
		return newPod
	}

	waitForDiskPressure := func(ctx context.Context, want bool, timeout time.Duration) {
		ginkgo.GinkgoHelper()
		gomega.Eventually(ctx, func(ctx context.Context) bool {
			return hasNodeCondition(ctx, f, v1.NodeDiskPressure)
		}).WithTimeout(timeout).WithPolling(evictionPollInterval).Should(gomega.Equal(want), "unexpected DiskPressure condition of the node")
	}

	// retryPendingResize updates the test pod, so that the kubelet retries its pending resize without
	// waiting for the periodic retry.
	retryPendingResize := func(ctx context.Context, pod *v1.Pod, attempt int) {
		ginkgo.GinkgoHelper()
		patch := fmt.Sprintf(`{"metadata":{"annotations":{"e2e-resize-retry":"%d"}}}`, attempt)
		_, err := e2epod.PodClientNS(f, pod.Namespace).Patch(ctx, pod.Name, apimachinerytypes.StrategicMergePatchType, []byte(patch), metav1.PatchOptions{})
		framework.ExpectNoError(err, "failed to update the test pod")
	}

	expectSharedCPUs := func(ctx context.Context, sharedPoolPod *v1.Pod, expectedCPUs cpuset.CPUSet) {
		ginkgo.GinkgoHelper()
		// CPUManagerReconcilePeriod is set to 1 second during tests,
		// to reduce flakiness this check includes a 5 second timeout.
		const cpusetReconcilePeriodTimeout = 5 * time.Second
		matchSharedCPUs := func(g gomega.Gomega) {
			sharedCPUs, err := getContainerAllowedCPUs(sharedPoolPod, sharedPoolContainerName, false)
			g.Expect(err).To(gomega.Succeed(), "failed to get the CPUs of the shared pool")
			g.Expect(sharedCPUs.String()).To(gomega.Equal(expectedCPUs.String()), "unexpected CPUs of the shared pool")
		}
		gomega.Eventually(ctx, matchSharedCPUs).WithTimeout(cpusetReconcilePeriodTimeout).WithPolling(f.Timeouts.Poll).Should(gomega.Succeed())
		gomega.Consistently(ctx, matchSharedCPUs).WithTimeout(10 * time.Second).WithPolling(f.Timeouts.Poll).Should(gomega.Succeed())
	}

	// resizeUnderDiskPressure configures the kubelet, creates a best-effort pod on the shared pool and the
	// test pod with baselineCPUCount exclusive CPUs, and then gives the node DiskPressure.
	resizeUnderDiskPressure := func(ctx context.Context, cpuArgs *cpuManagerKubeletArguments, singleNUMANode bool, maxCPUCount int) (resizeCheckEnv, map[string]recordedState, *v1.Pod) {
		ginkgo.GinkgoHelper()
		checkAllocatableCPUs(getLocalNode(ctx, f), maxCPUCount, reservedCPUs, onlineCPUs, smtLevel)

		ginkgo.By("configuring the kubelet with a soft eviction threshold on the node filesystem")
		cfg := configureCPUManagerInKubelet(oldCfg, cpuArgs)
		availableBytes := *(eventuallyGetSummary(ctx).Node.Fs.AvailableBytes)
		threshold := availableBytes - diskPressureMiB*1024*1024
		signal := string(evictionapi.SignalNodeFsAvailable)
		cfg.EvictionSoft = map[string]string{signal: strconv.FormatUint(threshold, 10)}
		// The grace period is never met, so the pods are not evicted.
		cfg.EvictionSoftGracePeriod = map[string]string{signal: "1h"}
		cfg.EvictionMinimumReclaim = map[string]string{}
		cfg.EvictionPressureTransitionPeriod = metav1.Duration{Duration: 30 * time.Second}
		updateKubeletConfig(ctx, f, cfg, true)
		waitForDiskPressure(ctx, false, pressureDisappearTimeout)

		ginkgo.By("creating a best-effort pod running on the shared CPU pool")
		sharedPoolPod := createPodSync(ctx, makeCPUManagerBEPod("shared-pool-pod", []ctnAttribute{
			{
				ctnName:    sharedPoolContainerName,
				ctnCommand: "sleep 1d",
			},
		}))

		ginkgo.By(fmt.Sprintf("creating the test pod with %d exclusive CPUs", baselineCPUCount))
		baselineCPUs := strconv.Itoa(baselineCPUCount*1000) + "m"
		baselineContainers := []podresize.ResizableContainerInfo{
			{
				Name:      "gu-container-1",
				Resources: &cgroups.ContainerResources{CPUReq: baselineCPUs, CPULim: baselineCPUs, MemReq: "200Mi", MemLim: "200Mi"},
			},
		}
		testPod := podresize.MakePodWithResizableContainers(f.Namespace.Name, "testpod", strconv.Itoa(time.Now().Nanosecond()), baselineContainers, nil)
		testPod = e2epod.MustMixinRestrictedPodSecurity(testPod)
		testPod = createPodSync(ctx, testPod)
		podresize.VerifyPodResources(testPod, baselineContainers, nil)

		checkEnv := resizeCheckEnv{
			f:              f,
			testPod:        testPod,
			sharedPoolPod:  sharedPoolPod,
			reservedCPUs:   reservedCPUs,
			singleNUMANode: singleNUMANode,
		}
		ginkgo.By("verifying the cpusets of the test pod")
		stateBeforeResize := checkAllocatedCPUsForResize(ctx, checkEnv, nil, []containerCPUInfo{{Name: "gu-container-1", cpuCount: baselineCPUCount}})

		// The pods are created before the node has DiskPressure, which the eviction manager rejects them
		// for.
		ginkgo.By(fmt.Sprintf("creating a pod writing %d MiB to the node filesystem", fillMiB))
		// The emptyDir volume is on the node filesystem.
		fillerPod := createPodSync(ctx, diskConsumingPod("disk-filler", fillMiB,
			&v1.VolumeSource{EmptyDir: &v1.EmptyDirVolumeSource{}}, v1.ResourceRequirements{}))
		ginkgo.By("waiting for the node to have DiskPressure")
		waitForDiskPressure(ctx, true, 2*time.Minute)

		return checkEnv, stateBeforeResize, fillerPod
	}

	resizePatch := func(cpuCount int) []byte {
		baselineCPUs := strconv.Itoa(baselineCPUCount*1000) + "m"
		desiredCPUs := strconv.Itoa(cpuCount*1000) + "m"
		return podresize.MakeResizePatch(
			[]podresize.ResizableContainerInfo{
				{
					Name:      "gu-container-1",
					Resources: &cgroups.ContainerResources{CPUReq: baselineCPUs, CPULim: baselineCPUs, MemReq: "200Mi", MemLim: "200Mi"},
				},
			},
			[]podresize.ResizableContainerInfo{
				{
					Name:      "gu-container-1",
					Resources: &cgroups.ContainerResources{CPUReq: desiredCPUs, CPULim: desiredCPUs, MemReq: "200Mi", MemLim: "200Mi"},
				},
			}, nil, nil)
	}

	ginkgo.BeforeAll(func(ctx context.Context) {
		var err error
		oldCfg, err = getCurrentKubeletConfig(ctx)
		framework.ExpectNoError(err)

		onlineCPUs, err = getOnlineCPUs()
		framework.ExpectNoError(err)
		framework.Logf("Online CPUs: %s", onlineCPUs)

		smtLevel = smtLevelFromSysFS()
		framework.Logf("SMT level: %d", smtLevel)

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

		ginkgo.By("making sure that the node no longer has DiskPressure")
		waitForDiskPressure(ctx, false, pressureDisappearTimeout)

		if framework.TestContext.PrepullImages {
			// The test may cause the prepulled images to be evicted,
			// prepull those images again to ensure this test not affect following tests.
			framework.ExpectNoError(PrePullAllImages(ctx))
		}
	})

	// Without the allocation in dry run, the Topology Manager would admit the resize in dry run, and the
	// resize would be deferred for DiskPressure, although no change of the node can make it feasible.
	ginkgo.DescribeTable("should report a resize of exclusive CPUs rejected by another admit handler as infeasible",
		func(ctx context.Context, topologyManagerPolicy, topologyManagerScope string) {
			singleNUMANode := topologyManagerPolicy == "single-numa-node"
			checkEnv, stateBeforeResize, _ := resizeUnderDiskPressure(ctx, &cpuManagerKubeletArguments{
				policyName:         string(cpumanager.PolicyStatic),
				reservedSystemCPUs: reservedCPUs,
				enableInPlacePodVerticalScalingExclusiveCPUs: true,
				topologyManagerPolicy:                        topologyManagerPolicy,
				topologyManagerScope:                         topologyManagerScope,
			}, singleNUMANode, baselineCPUCount)
			testPod := checkEnv.testPod

			countersBeforeResize, err := getResizeAdmissionCounters(ctx)
			framework.ExpectNoError(err, "failed to get the kubelet metrics")

			ginkgo.By(fmt.Sprintf("resizing the CPUs of the test pod below its baseline, from %d to 1", baselineCPUCount))
			podClient := e2epod.PodClientNS(f, testPod.Namespace)
			patchedPod, err := podClient.Patch(ctx, testPod.Name, apimachinerytypes.StrategicMergePatchType,
				resizePatch(1), metav1.PatchOptions{}, "resize")
			framework.ExpectNoError(err, "failed to patch pod for resize")

			ginkgo.By("waiting for the resize to be infeasible")
			WaitForPodResizeInfeasible(ctx, f, patchedPod)
			infeasiblePod, err := podClient.Get(ctx, patchedPod.Name, metav1.GetOptions{})
			framework.ExpectNoError(err, "failed to get the pod with the infeasible resize")
			gomega.Expect(infeasiblePod).To(HaveStatusConditionsMatchingRegex("Infeasible.*not allowed to reduce container exclusively allocated pool below baseline.*"))

			ginkgo.By("verifying the container keeps its CPUs")
			checkAllocatedCPUsForResize(ctx, checkEnv, stateBeforeResize, []containerCPUInfo{{Name: "gu-container-1", cpuCount: baselineCPUCount}})

			ginkgo.By("verifying the admission in dry run is not counted in the kubelet metrics")
			gomega.Expect(getResizeAdmissionCounters(ctx)).To(gomega.Equal(countersBeforeResize))
		},
		ginkgo.Entry("with the none topology manager policy", "none", ""),
		ginkgo.Entry("with the single-numa-node topology manager policy and the container scope", "single-numa-node", "container"),
		ginkgo.Entry("with the single-numa-node topology manager policy and the pod scope", "single-numa-node", "pod"),
	)

	ginkgo.It("should keep the CPUs and the metrics as before a resize of exclusive CPUs deferred by another admit handler, and resize the CPUs once admitted", func(ctx context.Context) {
		const resizedCPUCount = 4
		checkEnv, stateBeforeResize, fillerPod := resizeUnderDiskPressure(ctx, &cpuManagerKubeletArguments{
			policyName:         string(cpumanager.PolicyStatic),
			reservedSystemCPUs: reservedCPUs,
			enableInPlacePodVerticalScalingExclusiveCPUs: true,
			topologyManagerPolicy:                        "none",
		}, false, resizedCPUCount)
		testPod := checkEnv.testPod
		sharedCPUsBeforeResize, err := getContainerAllowedCPUs(checkEnv.sharedPoolPod, sharedPoolContainerName, false)
		framework.ExpectNoError(err, "failed to get the CPUs of the shared pool")

		countersBeforeResize, err := getResizeAdmissionCounters(ctx)
		framework.ExpectNoError(err, "failed to get the kubelet metrics")

		ginkgo.By(fmt.Sprintf("resizing the CPUs of the test pod from %d to %d", baselineCPUCount, resizedCPUCount))
		podClient := e2epod.PodClientNS(f, testPod.Namespace)
		patchedPod, err := podClient.Patch(ctx, testPod.Name, apimachinerytypes.StrategicMergePatchType,
			resizePatch(resizedCPUCount), metav1.PatchOptions{}, "resize")
		framework.ExpectNoError(err, "failed to patch pod for resize")

		ginkgo.By("waiting for the resize to be deferred for DiskPressure")
		WaitForPodResizeDeferred(ctx, f, patchedPod)
		deferredPod, err := podClient.Get(ctx, patchedPod.Name, metav1.GetOptions{})
		framework.ExpectNoError(err, "failed to get the pod with the deferred resize")
		gomega.Expect(deferredPod).To(HaveStatusConditionsMatchingRegex(`Deferred.*The node had condition: \[DiskPressure\]`))

		ginkgo.By("retrying the deferred resize")
		retryPendingResize(ctx, testPod, 1)

		ginkgo.By("verifying the admissions in dry run are not counted in the kubelet metrics")
		gomega.Consistently(ctx, getResizeAdmissionCounters).WithTimeout(30 * time.Second).WithPolling(5 * time.Second).Should(gomega.Equal(countersBeforeResize))

		ginkgo.By("verifying the container keeps its CPUs")
		checkAllocatedCPUsForResize(ctx, checkEnv, stateBeforeResize, []containerCPUInfo{{Name: "gu-container-1", cpuCount: baselineCPUCount}})

		ginkgo.By(fmt.Sprintf("verifying the shared pool keeps its CPUs %s, including the CPUs the resize would take", sharedCPUsBeforeResize))
		expectSharedCPUs(ctx, checkEnv.sharedPoolPod, sharedCPUsBeforeResize)

		ginkgo.By("deleting the pod writing to the node filesystem")
		deletePodSyncAndWait(ctx, f, fillerPod.Namespace, fillerPod.Name)
		delete(podMap, string(fillerPod.UID))
		ginkgo.By("waiting for the node to no longer have DiskPressure")
		waitForDiskPressure(ctx, false, pressureDisappearTimeout)

		ginkgo.By("retrying the resize, now admitted")
		retryPendingResize(ctx, testPod, 2)
		expectedContainers := podresize.UpdateExpectedContainerRestarts(ctx, patchedPod, []podresize.ResizableContainerInfo{
			{
				Name: "gu-container-1",
				Resources: &cgroups.ContainerResources{
					CPUReq: strconv.Itoa(resizedCPUCount*1000) + "m", CPULim: strconv.Itoa(resizedCPUCount*1000) + "m",
					MemReq: "200Mi", MemLim: "200Mi",
				},
			},
		})
		resizedPod := podresize.WaitForPodResizeActuation(ctx, f, podClient, testPod, nil)
		podresize.VerifyPodResources(resizedPod, expectedContainers, nil)

		ginkgo.By("verifying the container keeps its CPUs and gets the CPUs of the resize")
		stateAfterResize := checkAllocatedCPUsForResize(ctx, checkEnv, stateBeforeResize, []containerCPUInfo{{Name: "gu-container-1", cpuCount: resizedCPUCount}})
		addedCPUs := stateAfterResize["gu-container-1"].assignedCPUs.Difference(stateBeforeResize["gu-container-1"].assignedCPUs)
		gomega.Expect(addedCPUs.IsSubsetOf(sharedCPUsBeforeResize)).To(gomega.BeTrueBecause(
			"the CPUs %s of the resize must be taken from the shared pool %s", addedCPUs, sharedCPUsBeforeResize))

		ginkgo.By("verifying only the admitted resize is counted in the kubelet metrics")
		expectedCounters := countersBeforeResize
		expectedCounters.tmAdmissionRequests++
		expectedCounters.cpuPinningRequests++
		gomega.Expect(getResizeAdmissionCounters(ctx)).To(gomega.Equal(expectedCounters))
	})
})
