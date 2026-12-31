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
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/onsi/ginkgo/v2"
	"github.com/onsi/gomega"
	"github.com/onsi/gomega/gcustom"
	"github.com/onsi/gomega/types"

	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	apimachinerytypes "k8s.io/apimachinery/pkg/types"
	helpers "k8s.io/component-helpers/resource"
	"k8s.io/kubernetes/pkg/features"
	kubeletconfig "k8s.io/kubernetes/pkg/kubelet/apis/config"
	"k8s.io/kubernetes/pkg/kubelet/cm/cpumanager"
	"k8s.io/kubernetes/test/e2e/common/node/framework/cgroups"
	"k8s.io/kubernetes/test/e2e/common/node/framework/podresize"
	admissionapi "k8s.io/pod-security-admission/api"
	"k8s.io/utils/cpuset"

	"k8s.io/kubernetes/test/e2e/feature"
	"k8s.io/kubernetes/test/e2e/framework"
	e2enode "k8s.io/kubernetes/test/e2e/framework/node"
	e2epod "k8s.io/kubernetes/test/e2e/framework/pod"
	e2eskipper "k8s.io/kubernetes/test/e2e/framework/skipper"
)

// recordedState is the CPU set of a container seen by the test, and the one seen when the pod was created.
type recordedState struct {
	assignedCPUs cpuset.CPUSet
	baselineCPUs cpuset.CPUSet
}

// resizeCheckEnv holds what the CPU set checks need besides the containers to check.
type resizeCheckEnv struct {
	f       *framework.Framework
	testPod *v1.Pod
	// sharedPoolPod is a best-effort pod, its container runs on the shared CPU pool.
	sharedPoolPod *v1.Pod
	reservedCPUs  cpuset.CPUSet
	// singleNUMANode requires the CPUs of each running container on a single NUMA node.
	singleNUMANode bool
}

const sharedPoolContainerName = "shared-pool-container"

type containerCPUInfo struct {
	Name       string
	InitCtr    bool
	SidecarCtr bool
	cpuCount   int
}

var _ = SIGDescribe("CPU Manager with InPlacePodVerticalScalingExclusiveCPUs enabled", ginkgo.Ordered, ginkgo.ContinueOnFailure, framework.WithSerial(), feature.CPUManager, feature.InPlacePodVerticalScaling, feature.InPlacePodVerticalScalingExclusiveCPUs, framework.WithFeatureGate(features.InPlacePodVerticalScalingExclusiveCPUs), func() {
	f := framework.NewDefaultFramework("cpu-manager-pod-resize-test")
	f.NamespacePodSecurityLevel = admissionapi.LevelPrivileged

	// original kubeletconfig before the context start, to be restored
	var oldCfg *kubeletconfig.KubeletConfiguration
	var reservedCPUs cpuset.CPUSet
	// set by the contexts whose topology manager policy is single-numa-node
	var singleNUMANode bool
	var onlineCPUs cpuset.CPUSet
	var smtLevel int
	var uncoreGroupSize int
	// tracks all the pods created by a It() block. Best would be a namespace per It block
	var podMap map[string]*v1.Pod
	var skipIfAllocatableCPUsLessThan func(node *v1.Node, cpuReq int)

	var createPodSync func(ctx context.Context, pod *v1.Pod) *v1.Pod

	var testPodResize func(ctx context.Context,
		baselineContainers []podresize.ResizableContainerInfo,
		baselineCpuInfo []containerCPUInfo,
		desiredContainersFirstPatch []podresize.ResizableContainerInfo,
		expectedContainersFirstPatch []podresize.ResizableContainerInfo,
		expectedCpuInfoFirstPatch []containerCPUInfo,
		wantPatchErrorFirstPatch string,
		wantActuationErrorFirstPatch string,
		desiredContainersSecondPatch []podresize.ResizableContainerInfo,
		expectedContainersSecondPatch []podresize.ResizableContainerInfo,
		expectedCpuInfoSecondPatch []containerCPUInfo,
		wantPatchErrorSecondPatch string,
		wantActuationErrorSecondPatch string,
		podMap map[string]*v1.Pod)

	ginkgo.BeforeAll(func(ctx context.Context) {
		var err error
		oldCfg, err = getCurrentKubeletConfig(ctx)
		framework.ExpectNoError(err)

		onlineCPUs, err = getOnlineCPUs() // this should not change at all, at least during this suite lifetime
		framework.ExpectNoError(err)
		framework.Logf("Online CPUs: %s", onlineCPUs)

		uncoreGroupSize = getUncoreCPUGroupSize()
		framework.Logf("Uncore Group Size: %d", uncoreGroupSize)

		e2enodeCgroupV2Enabled = IsCgroup2UnifiedMode()
		framework.Logf("cgroup V2 enabled: %v", e2enodeCgroupV2Enabled)

		e2enodeCgroupDriver = oldCfg.CgroupDriver
		framework.Logf("cgroup driver: %s", e2enodeCgroupDriver)

		runtime, _, err := getCRIClient(ctx)
		framework.ExpectNoError(err, "Failed to get CRI client")

		version, err := runtime.Version(ctx, "")
		framework.ExpectNoError(err, "Failed to get runtime version")

		e2enodeRuntimeName = version.GetRuntimeName()
		framework.Logf("runtime: %s", e2enodeRuntimeName)
	})

	ginkgo.AfterAll(func(ctx context.Context) {
		updateKubeletConfig(ctx, f, oldCfg, true)
	})

	ginkgo.BeforeEach(func(ctx context.Context) {
		// note intentionally NOT set reservedCPUs -  this must be initialized on a test-by-test basis
		reservedCPUs = cpuset.New()
		singleNUMANode = false
		podMap = make(map[string]*v1.Pod)
		createPodSync = func(ctx context.Context, pod *v1.Pod) *v1.Pod {
			newPod := e2epod.NewPodClient(f).CreateSync(ctx, pod)
			podMap[string(newPod.UID)] = newPod
			return newPod
		}

		testPodResize = func(ctx context.Context,
			baselineContainers []podresize.ResizableContainerInfo,
			baselineCpuInfo []containerCPUInfo,
			desiredContainersFirstPatch []podresize.ResizableContainerInfo,
			expectedContainersFirstPatch []podresize.ResizableContainerInfo,
			expectedCpuInfoFirstPatch []containerCPUInfo,
			wantPatchErrorFirstPatch string,
			wantActuationErrorFirstPatch string,
			desiredContainersSecondPatch []podresize.ResizableContainerInfo,
			expectedContainersSecondPatch []podresize.ResizableContainerInfo,
			expectedCpuInfoSecondPatch []containerCPUInfo,
			wantPatchErrorSecondPatch string,
			wantActuationErrorSecondPatch string,
			podMap map[string]*v1.Pod) {

			// The API server rejects a resize when the pod CPU requests exceed the node allocatable CPUs
			// (plugin/pkg/admission/podresize). Skip if the node is big enough to accept the patch.
			skipIfPatchFitsAllocatable := func(node *v1.Node, desiredContainers []podresize.ResizableContainerInfo, wantPatchError string) {
				ginkgo.GinkgoHelper()
				if wantPatchError == "" || desiredContainers == nil {
					return
				}
				desiredPod := podresize.MakePodWithResizableContainers(f.Namespace.Name, "desired", "", desiredContainers, nil)
				podCPURequests := helpers.PodRequests(desiredPod, helpers.PodResourcesOptions{})[v1.ResourceCPU]
				allocatableCPUs := node.Status.Allocatable[v1.ResourceCPU]
				if podCPURequests.Cmp(allocatableCPUs) <= 0 {
					e2eskipper.Skipf("Skipping test: expected patch error %q, but pod CPU requests %s fit within node allocatable CPUs %s",
						wantPatchError, podCPURequests.String(), allocatableCPUs.String())
				}
			}

			nodes, err := e2enode.GetReadySchedulableNodes(ctx, f.ClientSet)
			framework.ExpectNoError(err, "failed to get running nodes")
			gomega.Expect(nodes.Items).ShouldNot(gomega.BeEmpty())
			framework.Logf("Found %d schedulable nodes", len(nodes.Items))

			ginkgo.By("Find node CPU resources available for allocation!")
			node := getLocalNode(ctx, f)
			cpuCap, cpuAlloc, _ := getLocalNodeCPUDetails(ctx, f)
			framework.Logf("Node '%s': NodeAllocatableCPUs = %d, currently available to allocate = %d.",
				node.Name, cpuCap, cpuAlloc)

			skipIfPatchFitsAllocatable(node, desiredContainersFirstPatch, wantPatchErrorFirstPatch)
			skipIfPatchFitsAllocatable(node, desiredContainersSecondPatch, wantPatchErrorSecondPatch)

			ginkgo.By("creating a best-effort pod running on the shared CPU pool")
			sharedPoolPod := createPodSync(ctx, makeCPUManagerBEPod("shared-pool-pod", []ctnAttribute{
				{
					ctnName:    sharedPoolContainerName,
					ctnCommand: "sleep 1d",
				},
			}))

			testPod1 := podresize.MakePodWithResizableContainers(f.Namespace.Name, "testpod1", strconv.Itoa(time.Now().Nanosecond()), baselineContainers, nil)
			testPod1 = e2epod.MustMixinRestrictedPodSecurity(testPod1)
			ginkgo.By("creating test pod 1 with multiple containers")
			testPod1 = createPodSync(ctx, testPod1)
			podClient := e2epod.PodClientNS(f, testPod1.Namespace)

			checkEnv := resizeCheckEnv{
				f:              f,
				testPod:        testPod1,
				sharedPoolPod:  sharedPoolPod,
				reservedCPUs:   reservedCPUs,
				singleNUMANode: singleNUMANode,
			}

			ginkgo.By("verifying baseline pod resources, allocations and policy are as expected")
			podresize.VerifyPodResources(testPod1, baselineContainers, nil)

			ginkgo.By("verifying baseline pod cpusets are as expected")
			stateBeforeResize := checkAllocatedCPUsForResize(ctx, checkEnv, nil, baselineCpuInfo)

			cpuCapAfterPodCreate, cpuAllocAfterPodCreate, _ := getLocalNodeCPUDetails(ctx, f)
			framework.Logf("Node '%s': NodeAllocatableCPUs = %d, currently available to allocate = %d.",
				node.Name, cpuCapAfterPodCreate, cpuAllocAfterPodCreate)

			ginkgo.By("patching pod for resize")
			patchString := podresize.MakeResizePatch(baselineContainers, desiredContainersFirstPatch, nil, nil)

			patchedPod, pErr := podClient.Patch(ctx,
				testPod1.Name, apimachinerytypes.StrategicMergePatchType, []byte(patchString), metav1.PatchOptions{}, "resize")

			if wantPatchErrorFirstPatch != "" {
				ginkgo.By("ensuring the testing pod is failed for the expected reason for first patch")
				gomega.Expect(pErr).To(gomega.MatchError(gomega.MatchRegexp(wantPatchErrorFirstPatch)))

				ginkgo.By("verifying pod cpusets after first non patched resize")
				checkAllocatedCPUsForResize(ctx, checkEnv, stateBeforeResize, expectedCpuInfoFirstPatch)
				return
			}

			framework.ExpectNoError(pErr, "failed to patch pod for resize")

			if wantActuationErrorFirstPatch != "" {
				ginkgo.By("waiting for testing pod first resize status to be infeasible")
				WaitForPodResizeInfeasible(ctx, f, patchedPod)

				infeasibleResizePod, err := framework.GetObject(podClient.Get, patchedPod.Name, metav1.GetOptions{})(ctx)
				framework.ExpectNoError(err, "failed to get infeasible to resize pod")

				ginkgo.By("ensuring the testing pod is failed for the expected reason")
				gomega.Expect(infeasibleResizePod).To(HaveStatusConditionsMatchingRegex(wantActuationErrorFirstPatch))

				ginkgo.By("verifying pod cpusets after infeasible resize, are as expected")
				checkAllocatedCPUsForResize(ctx, checkEnv, stateBeforeResize, expectedCpuInfoFirstPatch)
				return
			}

			expected := podresize.UpdateExpectedContainerRestarts(ctx, patchedPod, expectedContainersFirstPatch)
			ginkgo.By("verifying pod resources before first resize are as expected")
			podresize.VerifyPodResources(patchedPod, expected, nil)

			ginkgo.By("waiting for first resize to be complete and the pod to become ready")
			resizedPod := podresize.WaitForPodResizeActuation(ctx, f, podClient, testPod1, nil)

			ginkgo.By("verifying pod resources after first resize are as expected")
			podresize.VerifyPodResources(resizedPod, expected, nil)

			ginkgo.By("verifying pod in use cpusets after first resize are as expected")
			stateAfterFirstResize := checkAllocatedCPUsForResize(ctx, checkEnv, stateBeforeResize, expectedCpuInfoFirstPatch)

			cpuCapAfterFirstPatch, cpuAllocAfterFirstPatch, _ := getLocalNodeCPUDetails(ctx, f)
			framework.Logf("Node '%s': NodeAllocatableCPUs = %d, currently available to allocate = %d.",
				node.Name, cpuCapAfterFirstPatch, cpuAllocAfterFirstPatch)

			if desiredContainersSecondPatch == nil {
				return
			}

			ginkgo.By("patching again pod for resize")
			secondPatchString := podresize.MakeResizePatch(expected, desiredContainersSecondPatch, nil, nil)

			patchedPod, pErr = podClient.Patch(ctx,
				testPod1.Name, apimachinerytypes.StrategicMergePatchType, []byte(secondPatchString), metav1.PatchOptions{}, "resize")

			if wantPatchErrorSecondPatch != "" {
				ginkgo.By("ensuring the testing pod is failed for the expected reason for second patch")
				gomega.Expect(pErr).To(gomega.MatchError(gomega.MatchRegexp(wantPatchErrorSecondPatch)))

				ginkgo.By("verifying pod cpusets after second non patched resize")
				checkAllocatedCPUsForResize(ctx, checkEnv, stateAfterFirstResize, expectedCpuInfoSecondPatch)
				return
			}

			framework.ExpectNoError(pErr, "failed to patch again pod for resize")

			ginkgo.By("waiting for second resize to be complete and the pod to become ready")
			if wantActuationErrorSecondPatch != "" {
				ginkgo.By("waiting for second resize to become infeasible")
				WaitForPodResizeInfeasible(ctx, f, patchedPod)

				infeasibleResizePod, err := framework.GetObject(podClient.Get, patchedPod.Name, metav1.GetOptions{})(ctx)
				framework.ExpectNoError(err, "failed to get infeasible to resize pod")

				ginkgo.By("ensuring the testing pod is failed for the expected reason for second patch")
				gomega.Expect(infeasibleResizePod).To(HaveStatusConditionsMatchingRegex(wantActuationErrorSecondPatch))

				ginkgo.By("verifying pod in use cpusets, after infeasible second resize, are as expected")
				checkAllocatedCPUsForResize(ctx, checkEnv, stateAfterFirstResize, expectedCpuInfoSecondPatch)
				return
			}

			cpuCapAfterSecondPatch, cpuAllocAfterSecondPatch, _ := getLocalNodeCPUDetails(ctx, f)
			framework.Logf("Node '%s': NodeAllocatableCPUs = %d, currently available to allocate = %d.",
				node.Name, cpuCapAfterSecondPatch, cpuAllocAfterSecondPatch)

			expected = podresize.UpdateExpectedContainerRestarts(ctx, patchedPod, expectedContainersSecondPatch)
			ginkgo.By("verifying pod resources are as expected post second patch, pre-actuation")
			podresize.VerifyPodResources(patchedPod, expected, nil)

			ginkgo.By("waiting for second patch resize to be actuated")
			resizedPod = podresize.WaitForPodResizeActuation(ctx, f, podClient, testPod1, nil)

			ginkgo.By("verifying pod resources after second resize")
			podresize.VerifyPodResources(resizedPod, expected, nil)

			ginkgo.By("verifying pod cpusets after second actuated resize")
			checkAllocatedCPUsForResize(ctx, checkEnv, stateAfterFirstResize, expectedCpuInfoSecondPatch)
		}
	})

	ginkgo.JustBeforeEach(func(ctx context.Context) {
		if !e2enodeCgroupV2Enabled {
			e2eskipper.Skipf("Skipping since CgroupV2 not used")
		}
		// use a closure to minimize the arguments, to make the usage more straightforward
		skipIfAllocatableCPUsLessThan = func(node *v1.Node, val int) {
			ginkgo.GinkgoHelper()
			checkAllocatableCPUs(node, val, reservedCPUs, onlineCPUs, smtLevel)
		}
	})

	ginkgo.AfterEach(func(ctx context.Context) {
		deletePodsAsync(ctx, f, podMap)
	})

	ginkgo.When("resizing a Guaranteed Pod with a single container and integer CPU requests", ginkgo.Label("single container guaranteed pod with integer CPU requests resize", "exclusive-cpus"), func() {
		ginkgo.BeforeEach(func(ctx context.Context) {
			reservedCPUs = cpuset.New(0)
		})
		ginkgo.DescribeTable("",
			func(ctx context.Context,
				baselineContainers []podresize.ResizableContainerInfo,
				baselineCpuInfo []containerCPUInfo,
				desiredContainers []podresize.ResizableContainerInfo,
				expectedContainers []podresize.ResizableContainerInfo,
				expectedCpuInfo []containerCPUInfo,
				wantPatchError string,
				wantActuationError string,
			) {

				baselineExpectedCPUCount := 0
				for i := range baselineCpuInfo {
					baselineExpectedCPUCount += baselineCpuInfo[i].cpuCount
				}
				firstPatchExpectedCPUCount := 0
				for i := range expectedCpuInfo {
					firstPatchExpectedCPUCount += expectedCpuInfo[i].cpuCount
				}

				skipIfAllocatableCPUsLessThan(getLocalNode(ctx, f), max(baselineExpectedCPUCount, firstPatchExpectedCPUCount))

				updateKubeletConfigIfNeeded(ctx, f, configureCPUManagerInKubelet(oldCfg, &cpuManagerKubeletArguments{
					policyName:         string(cpumanager.PolicyStatic),
					reservedSystemCPUs: reservedCPUs, // Not really needed for the tests but helps to make a more precise check
					enableInPlacePodVerticalScalingExclusiveCPUs: true,
				}))

				testPodResize(ctx,
					baselineContainers,
					baselineCpuInfo,
					desiredContainers,
					expectedContainers,
					expectedCpuInfo,
					wantPatchError,
					wantActuationError,
					nil,
					nil,
					nil,
					"",
					"",
					podMap)
			},
			ginkgo.Entry("should keep exclusively CPUs, when increasing only memory",
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "300Mi", MemLim: "300Mi"},
					},
				},
				[]containerCPUInfo{
					{
						Name:     "gu-container-1",
						cpuCount: 2,
					},
				},
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "400Mi", MemLim: "400Mi"},
					},
				},
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "400Mi", MemLim: "400Mi"},
					},
				},
				[]containerCPUInfo{
					{
						Name:     "gu-container-1",
						cpuCount: 2,
					},
				},
				"",
				"",
			),
			ginkgo.Entry("should increase exclusively CPUs, within available capacity",
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "300Mi", MemLim: "300Mi"},
					},
				},
				[]containerCPUInfo{
					{
						Name:     "gu-container-1",
						cpuCount: 2,
					},
				},
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "3000m", CPULim: "3000m", MemReq: "300Mi", MemLim: "300Mi"},
					},
				},
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "3000m", CPULim: "3000m", MemReq: "300Mi", MemLim: "300Mi"},
					},
				},
				[]containerCPUInfo{
					{
						Name:     "gu-container-1",
						cpuCount: 3,
					},
				},
				"",
				"",
			),
			ginkgo.Entry("should increase the CPU request/limit, decrease memory request/limit, within available capacity",
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "400Mi", MemLim: "400Mi"},
					},
				},
				[]containerCPUInfo{
					{
						Name:     "gu-container-1",
						cpuCount: 2,
					},
				},
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "4000m", CPULim: "4000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
				},
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "4000m", CPULim: "4000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
				},
				[]containerCPUInfo{
					{
						Name:     "gu-container-1",
						cpuCount: 4,
					},
				},
				"",
				"",
			),
			ginkgo.Entry("should increase the CPU request/limit, increase memory request/limit, within available capacity",
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
				},
				[]containerCPUInfo{
					{
						Name:     "gu-container-1",
						cpuCount: 2,
					},
				},
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "4000m", CPULim: "4000m", MemReq: "400Mi", MemLim: "400Mi"},
					},
				},
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "4000m", CPULim: "4000m", MemReq: "400Mi", MemLim: "400Mi"},
					},
				},
				[]containerCPUInfo{
					{
						Name:     "gu-container-1",
						cpuCount: 4,
					},
				},
				"",
				"",
			),
			ginkgo.Entry("should not decrease allocated exclusively CPUs, below baseline cpuset",
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "300Mi", MemLim: "300Mi"},
					},
				},
				[]containerCPUInfo{
					{
						Name:     "gu-container-1",
						cpuCount: 2,
					},
				},
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "1000m", CPULim: "1000m", MemReq: "300Mi", MemLim: "300Mi"},
					},
				},
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "300Mi", MemLim: "300Mi"},
					},
				},
				[]containerCPUInfo{
					{
						Name:     "gu-container-1",
						cpuCount: 2,
					},
				},
				"",
				"Infeasible.*not allowed to reduce container exclusively allocated pool below baseline.*",
			),
			ginkgo.Entry("should not increase allocated exclusively CPUs, beyond available capacity",
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "300Mi", MemLim: "300Mi"},
					},
				},
				[]containerCPUInfo{
					{
						Name:     "gu-container-1",
						cpuCount: 2,
					},
				},
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "1000000m", CPULim: "1000000m", MemReq: "300Mi", MemLim: "300Mi"},
					},
				},
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "300Mi", MemLim: "300Mi"},
					},
				},
				[]containerCPUInfo{
					{
						Name:     "gu-container-1",
						cpuCount: 2,
					},
				},
				".*node didn't have enough allocatable resources.*",
				"",
			),
		)
	})

	ginkgo.When("topologyManagerPolicy is set to none, resizing a Guaranteed multiple containers Pod with integer CPU requests", ginkgo.Label("guaranteed multiple container pod with integer CPU requests resize", "exclusive-cpus"), func() {
		ginkgo.BeforeEach(func(ctx context.Context) {
			reservedCPUs = cpuset.New(0)
		})
		ginkgo.DescribeTable("",
			func(ctx context.Context,
				baselineContainers []podresize.ResizableContainerInfo,
				baselineCpuInfo []containerCPUInfo,
				desiredContainersFirstPatch []podresize.ResizableContainerInfo,
				expectedContainersFirstPatch []podresize.ResizableContainerInfo,
				expectedCpuInfoFirstPatch []containerCPUInfo,
				wantPatchErrorFirstPatch string,
				wantActuationErrorFirstPatch string,
				desiredContainersSecondPatch []podresize.ResizableContainerInfo,
				expectedContainersSecondPatch []podresize.ResizableContainerInfo,
				expectedCpuInfoSecondPatch []containerCPUInfo,
				wantPatchErrorSecondPatch string,
				wantActuationErrorSecondPatch string,
			) {

				baselineExpectedCPUCount := 0
				for i := range baselineCpuInfo {
					baselineExpectedCPUCount += baselineCpuInfo[i].cpuCount
				}
				firstPatchExpectedCPUCount := 0
				for i := range expectedCpuInfoFirstPatch {
					firstPatchExpectedCPUCount += expectedCpuInfoFirstPatch[i].cpuCount
				}
				secondPatchExpectedCPUCount := 0
				for i := range expectedCpuInfoSecondPatch {
					secondPatchExpectedCPUCount += expectedCpuInfoSecondPatch[i].cpuCount
				}
				skipIfAllocatableCPUsLessThan(getLocalNode(ctx, f), max(baselineExpectedCPUCount, firstPatchExpectedCPUCount, secondPatchExpectedCPUCount))

				updateKubeletConfigIfNeeded(ctx, f, configureCPUManagerInKubelet(oldCfg, &cpuManagerKubeletArguments{
					policyName:         string(cpumanager.PolicyStatic),
					reservedSystemCPUs: reservedCPUs, // Not really needed for the tests but helps to make a more precise check
					enableInPlacePodVerticalScalingExclusiveCPUs: true,
					topologyManagerPolicy:                        "none",
				}))
				testPodResize(ctx,
					baselineContainers,
					baselineCpuInfo,
					desiredContainersFirstPatch,
					expectedContainersFirstPatch,
					expectedCpuInfoFirstPatch,
					wantPatchErrorFirstPatch,
					wantActuationErrorFirstPatch,
					desiredContainersSecondPatch,
					expectedContainersSecondPatch,
					expectedCpuInfoSecondPatch,
					wantPatchErrorSecondPatch,
					wantActuationErrorSecondPatch,
					podMap)
			},
			ginkgo.Entry("should succeed to scale up both a (gu-container-1) and a non-restartable init container using shared pool",
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
					{
						Name:          "init-container-1",
						Resources:     &cgroups.ContainerResources{CPUReq: "2500m", CPULim: "2500m", MemReq: "200Mi", MemLim: "200Mi"},
						InitCtr:       true,
						RestartPolicy: v1.ContainerRestartPolicyNever,
					},
				},
				[]containerCPUInfo{
					{
						Name:     "gu-container-1",
						cpuCount: 2,
					},
				},
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "4000m", CPULim: "4000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
					{
						Name:          "init-container-1",
						Resources:     &cgroups.ContainerResources{CPUReq: "3500m", CPULim: "3500m", MemReq: "200Mi", MemLim: "200Mi"},
						InitCtr:       true,
						RestartPolicy: v1.ContainerRestartPolicyNever,
					},
				},
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "4000m", CPULim: "4000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
					{
						Name:          "init-container-1",
						Resources:     &cgroups.ContainerResources{CPUReq: "3500m", CPULim: "3500m", MemReq: "200Mi", MemLim: "200Mi"},
						InitCtr:       true,
						RestartPolicy: v1.ContainerRestartPolicyNever,
					},
				},
				[]containerCPUInfo{
					{
						Name:     "gu-container-1",
						cpuCount: 4,
					},
				},
				"",
				"",
				nil,
				nil,
				nil,
				"",
				"",
			),
			ginkgo.Entry("should succeed to scale up (gu-container-1) without resizing a non-restartable init container using shared pool",
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
					{
						Name:          "init-container-1",
						Resources:     &cgroups.ContainerResources{CPUReq: "2500m", CPULim: "2500m", MemReq: "200Mi", MemLim: "200Mi"},
						InitCtr:       true,
						RestartPolicy: v1.ContainerRestartPolicyNever,
					},
				},
				[]containerCPUInfo{
					{
						Name:     "gu-container-1",
						cpuCount: 2,
					},
				},
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "4000m", CPULim: "4000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
					{
						Name:          "init-container-1",
						Resources:     &cgroups.ContainerResources{CPUReq: "2500m", CPULim: "2500m", MemReq: "200Mi", MemLim: "200Mi"},
						InitCtr:       true,
						RestartPolicy: v1.ContainerRestartPolicyNever,
					},
				},
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "4000m", CPULim: "4000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
					{
						Name:          "init-container-1",
						Resources:     &cgroups.ContainerResources{CPUReq: "2500m", CPULim: "2500m", MemReq: "200Mi", MemLim: "200Mi"},
						InitCtr:       true,
						RestartPolicy: v1.ContainerRestartPolicyNever,
					},
				},
				[]containerCPUInfo{
					{
						Name:     "gu-container-1",
						cpuCount: 4,
					},
				},
				"",
				"",
				nil,
				nil,
				nil,
				"",
				"",
			),
			ginkgo.Entry("should succeed to scale up (gu-container-1) without resizing a non-restartable init container with exclusive CPUs",
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
					{
						Name:          "init-container-1-with-exclusive-cpus",
						Resources:     &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
						InitCtr:       true,
						RestartPolicy: v1.ContainerRestartPolicyNever,
					},
				},
				[]containerCPUInfo{
					{
						Name:     "gu-container-1",
						cpuCount: 2,
					},
					{
						Name:     "init-container-1-with-exclusive-cpus",
						InitCtr:  true,
						cpuCount: 2,
					},
				},
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "4000m", CPULim: "4000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
					{
						Name:          "init-container-1-with-exclusive-cpus",
						Resources:     &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
						InitCtr:       true,
						RestartPolicy: v1.ContainerRestartPolicyNever,
					},
				},
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "4000m", CPULim: "4000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
					{
						Name:          "init-container-1-with-exclusive-cpus",
						Resources:     &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
						InitCtr:       true,
						RestartPolicy: v1.ContainerRestartPolicyNever,
					},
				},
				[]containerCPUInfo{
					{
						Name:     "gu-container-1",
						cpuCount: 4,
					},
					{
						Name:     "init-container-1-with-exclusive-cpus",
						InitCtr:  true,
						cpuCount: 2,
					},
				},
				"",
				"",
				nil,
				nil,
				nil,
				"",
				"",
			),
			ginkgo.Entry("should fail to resize of non restartable init container with exclusive CPUs",
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
					{
						Name:          "init-container-1-with-exclusive-cpus",
						Resources:     &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
						InitCtr:       true,
						RestartPolicy: v1.ContainerRestartPolicyNever,
					},
				},
				[]containerCPUInfo{
					{
						Name:     "gu-container-1",
						cpuCount: 2,
					},
					{
						Name:     "init-container-1-with-exclusive-cpus",
						InitCtr:  true,
						cpuCount: 2,
					},
				},
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
					{
						Name:          "init-container-1-with-exclusive-cpus",
						Resources:     &cgroups.ContainerResources{CPUReq: "4000m", CPULim: "4000m", MemReq: "200Mi", MemLim: "200Mi"},
						InitCtr:       true,
						RestartPolicy: v1.ContainerRestartPolicyNever,
					},
				},
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
					{
						Name:          "init-container-1-with-exclusive-cpus",
						Resources:     &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
						InitCtr:       true,
						RestartPolicy: v1.ContainerRestartPolicyNever,
					},
				},
				[]containerCPUInfo{
					{
						Name:     "gu-container-1",
						cpuCount: 2,
					},
					{
						Name:     "init-container-1-with-exclusive-cpus",
						InitCtr:  true,
						cpuCount: 2,
					},
				},
				"",
				"Infeasible.*",
				nil,
				nil,
				nil,
				"",
				"",
			),
			ginkgo.Entry("should first increase CPU (gu-container-1) request and limit, afterwards decrease CPU (gu-container-1) request and limit within available capacity without impacting sidecar CPUs",
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
					{
						Name:          "sidecar-container-1-with-exclusive-cpus",
						Resources:     &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
						InitCtr:       true,
						RestartPolicy: v1.ContainerRestartPolicyAlways,
					},
				},
				[]containerCPUInfo{
					{
						Name:     "gu-container-1",
						cpuCount: 2,
					},
					{
						Name:       "sidecar-container-1-with-exclusive-cpus",
						cpuCount:   2,
						SidecarCtr: true,
					},
				},
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "4000m", CPULim: "4000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
					{
						Name:          "sidecar-container-1-with-exclusive-cpus",
						Resources:     &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
						InitCtr:       true,
						RestartPolicy: v1.ContainerRestartPolicyAlways,
					},
				},
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "4000m", CPULim: "4000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
					{
						Name:      "sidecar-container-1-with-exclusive-cpus",
						Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
				},
				[]containerCPUInfo{
					{
						Name:     "gu-container-1",
						cpuCount: 4,
					},
					{
						Name:       "sidecar-container-1-with-exclusive-cpus",
						cpuCount:   2,
						SidecarCtr: true,
					},
				},
				"",
				"",
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
					{
						Name:      "sidecar-container-1-with-exclusive-cpus",
						Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
				},
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
					{
						Name:      "sidecar-container-1-with-exclusive-cpus",
						Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
				},
				[]containerCPUInfo{
					{
						Name:     "gu-container-1",
						cpuCount: 2,
					},
					{
						Name:       "sidecar-container-1-with-exclusive-cpus",
						cpuCount:   2,
						SidecarCtr: true,
					},
				},
				"",
				"",
			),
			ginkgo.Entry("should first increase CPU (sidecar-container-1) request and limit, afterwards decrease CPU (sidecar-container-1) and increase CPU (gu-container-1) request and limit within available capacity",
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
					{
						Name:          "sidecar-container-1",
						Resources:     &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
						InitCtr:       true,
						RestartPolicy: v1.ContainerRestartPolicyAlways,
					},
				},
				[]containerCPUInfo{
					{
						Name:     "gu-container-1",
						cpuCount: 2,
					},
					{
						Name:       "sidecar-container-1",
						SidecarCtr: true,
						cpuCount:   2,
					},
				},
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
					{
						Name:          "sidecar-container-1",
						Resources:     &cgroups.ContainerResources{CPUReq: "4000m", CPULim: "4000m", MemReq: "200Mi", MemLim: "200Mi"},
						InitCtr:       true,
						RestartPolicy: v1.ContainerRestartPolicyAlways,
					},
				},
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
					{
						Name:      "sidecar-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "4000m", CPULim: "4000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
				},
				[]containerCPUInfo{
					{
						Name:     "gu-container-1",
						cpuCount: 2,
					},
					{
						Name:       "sidecar-container-1",
						SidecarCtr: true,
						cpuCount:   4,
					},
				},
				"",
				"",
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "4000m", CPULim: "4000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
					{
						Name:          "sidecar-container-1",
						Resources:     &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
						InitCtr:       true,
						RestartPolicy: v1.ContainerRestartPolicyAlways,
					},
				},
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "4000m", CPULim: "4000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
					{
						Name:      "sidecar-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
				},
				[]containerCPUInfo{
					{
						Name:     "gu-container-1",
						cpuCount: 4,
					},
					{
						Name:       "sidecar-container-1",
						SidecarCtr: true,
						cpuCount:   2,
					},
				},
				"",
				"",
			),
		)
	})

	ginkgo.When("topologyManagerPolicy is set to best-effort, resizing a Guaranteed multiple containers Pod with integer CPU request", ginkgo.Label("guaranteed pod with integer CPU requests resize", "exclusive-cpus"), func() {
		ginkgo.BeforeEach(func(ctx context.Context) {
			reservedCPUs = cpuset.New(0)
		})
		ginkgo.DescribeTable("",
			func(ctx context.Context,
				baselineContainers []podresize.ResizableContainerInfo,
				baselineCpuInfo []containerCPUInfo,
				desiredContainersFirstPatch []podresize.ResizableContainerInfo,
				expectedContainersFirstPatch []podresize.ResizableContainerInfo,
				expectedCpuInfoFirstPatch []containerCPUInfo,
				wantPatchErrorFirstPatch string,
				wantActuationErrorFirstPatch string,
				desiredContainersSecondPatch []podresize.ResizableContainerInfo,
				expectedContainersSecondPatch []podresize.ResizableContainerInfo,
				expectedCpuInfoSecondPatch []containerCPUInfo,
				wantPatchErrorSecondPatch string,
				wantActuationErrorSecondPatch string,
			) {

				baselineExpectedCPUCount := 0
				for i := range baselineCpuInfo {
					baselineExpectedCPUCount += baselineCpuInfo[i].cpuCount
				}
				firstPatchExpectedCPUCount := 0
				for i := range expectedCpuInfoFirstPatch {
					firstPatchExpectedCPUCount += expectedCpuInfoFirstPatch[i].cpuCount
				}
				secondPatchExpectedCPUCount := 0
				for i := range expectedCpuInfoSecondPatch {
					secondPatchExpectedCPUCount += expectedCpuInfoSecondPatch[i].cpuCount
				}
				skipIfAllocatableCPUsLessThan(getLocalNode(ctx, f), max(baselineExpectedCPUCount, firstPatchExpectedCPUCount, secondPatchExpectedCPUCount))

				updateKubeletConfigIfNeeded(ctx, f, configureCPUManagerInKubelet(oldCfg, &cpuManagerKubeletArguments{
					policyName:         string(cpumanager.PolicyStatic),
					reservedSystemCPUs: reservedCPUs, // Not really needed for the tests but helps to make a more precise check
					enableInPlacePodVerticalScalingExclusiveCPUs: true,
					topologyManagerPolicy:                        "best-effort",
					topologyManagerScope:                         "container",
				}))
				testPodResize(ctx,
					baselineContainers,
					baselineCpuInfo,
					desiredContainersFirstPatch,
					expectedContainersFirstPatch,
					expectedCpuInfoFirstPatch,
					wantPatchErrorFirstPatch,
					wantActuationErrorFirstPatch,
					desiredContainersSecondPatch,
					expectedContainersSecondPatch,
					expectedCpuInfoSecondPatch,
					wantPatchErrorSecondPatch,
					wantActuationErrorSecondPatch,
					podMap)

			},
			ginkgo.Entry("should first increase (gu-container-1) and (gu-container-2) CPU request/limit, afterwards decrease (gu-container-1) and (gu-container-2) CPU request/limit, within available capacity",
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
					{
						Name:      "gu-container-2",
						Resources: &cgroups.ContainerResources{CPUReq: "3000m", CPULim: "3000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
				},
				[]containerCPUInfo{
					{
						Name:     "gu-container-1",
						cpuCount: 2,
					},
					{
						Name:     "gu-container-2",
						cpuCount: 3,
					},
				},
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "4000m", CPULim: "4000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
					{
						Name:      "gu-container-2",
						Resources: &cgroups.ContainerResources{CPUReq: "4000m", CPULim: "4000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
				},
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "4000m", CPULim: "4000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
					{
						Name:      "gu-container-2",
						Resources: &cgroups.ContainerResources{CPUReq: "4000m", CPULim: "4000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
				},
				[]containerCPUInfo{
					{
						Name:     "gu-container-1",
						cpuCount: 4,
					},
					{
						Name:     "gu-container-2",
						cpuCount: 4,
					},
				},
				"",
				"",
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
					{
						Name:      "gu-container-2",
						Resources: &cgroups.ContainerResources{CPUReq: "3000m", CPULim: "3000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
				},
				[]podresize.ResizableContainerInfo{
					{
						Name:      "gu-container-1",
						Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
					{
						Name:      "gu-container-2",
						Resources: &cgroups.ContainerResources{CPUReq: "3000m", CPULim: "3000m", MemReq: "200Mi", MemLim: "200Mi"},
					},
				},
				[]containerCPUInfo{
					{
						Name:     "gu-container-1",
						cpuCount: 2,
					},
					{
						Name:     "gu-container-2",
						cpuCount: 3,
					},
				},
				"",
				"",
			),
		)
	})

	ginkgo.When("topologyManagerPolicy option is set to restricted, resizing a Guaranteed multiple containers Pod, with integer CPU request", ginkgo.Label("guaranteed multiple containers pod with integer CPU requests resize", "exclusive-cpus"), func() {
		ginkgo.BeforeEach(func(ctx context.Context) {
			reservedCPUs = cpuset.New(0)
		})
		smtLevel = smtLevelFromSysFS() // this should not change at all, at least during this suite lifetime
		framework.Logf("SMT level: %d", smtLevel)

		if smtLevel >= minSMTLevel {
			ginkgo.DescribeTable("",
				func(ctx context.Context,
					baselineContainers []podresize.ResizableContainerInfo,
					baselineCpuInfo []containerCPUInfo,
					desiredContainersFirstPatch []podresize.ResizableContainerInfo,
					expectedContainersFirstPatch []podresize.ResizableContainerInfo,
					expectedCpuInfoFirstPatch []containerCPUInfo,
					wantPatchErrorFirstPatch string,
					wantActuationErrorFirstPatch string,
					desiredContainersSecondPatch []podresize.ResizableContainerInfo,
					expectedContainersSecondPatch []podresize.ResizableContainerInfo,
					expectedCpuInfoSecondPatch []containerCPUInfo,
					wantPatchErrorSecondPatch string,
					wantActuationErrorSecondPatch string,
				) {

					baselineExpectedCPUCount := 0
					for i := range baselineCpuInfo {
						baselineExpectedCPUCount += baselineCpuInfo[i].cpuCount
					}
					firstPatchExpectedCPUCount := 0
					for i := range expectedCpuInfoFirstPatch {
						firstPatchExpectedCPUCount += expectedCpuInfoFirstPatch[i].cpuCount
					}
					secondPatchExpectedCPUCount := 0
					for i := range expectedCpuInfoSecondPatch {
						secondPatchExpectedCPUCount += expectedCpuInfoSecondPatch[i].cpuCount
					}
					skipIfAllocatableCPUsLessThan(getLocalNode(ctx, f), max(baselineExpectedCPUCount, firstPatchExpectedCPUCount, secondPatchExpectedCPUCount))

					updateKubeletConfigIfNeeded(ctx, f, configureCPUManagerInKubelet(oldCfg, &cpuManagerKubeletArguments{
						policyName:         string(cpumanager.PolicyStatic),
						reservedSystemCPUs: reservedCPUs, // Not really needed for the tests but helps to make a more precise check
						enableInPlacePodVerticalScalingExclusiveCPUs: true,
						topologyManagerPolicy:                        "restricted",
						topologyManagerScope:                         "container",
						topologyManagerPolicyOptions: map[string]string{
							"max-allowable-numa-nodes":  "8",
							"prefer-closest-numa-nodes": "true",
						},
					}))
					testPodResize(ctx,
						baselineContainers,
						baselineCpuInfo,
						desiredContainersFirstPatch,
						expectedContainersFirstPatch,
						expectedCpuInfoFirstPatch,
						wantPatchErrorFirstPatch,
						wantActuationErrorFirstPatch,
						desiredContainersSecondPatch,
						expectedContainersSecondPatch,
						expectedCpuInfoSecondPatch,
						wantPatchErrorSecondPatch,
						wantActuationErrorSecondPatch,
						podMap)
				},
				ginkgo.Entry("should first increase (gu-container-1) CPU request/limit, afterwards decrease (gu-container-1) CPU request/limit, within available capacity",
					[]podresize.ResizableContainerInfo{
						{
							Name:      "gu-container-1",
							Resources: &cgroups.ContainerResources{CPUReq: "1000m", CPULim: "1000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
					},
					[]containerCPUInfo{
						{
							Name:     "gu-container-1",
							cpuCount: 1,
						},
					},
					[]podresize.ResizableContainerInfo{
						{
							Name:      "gu-container-1",
							Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
					},
					[]podresize.ResizableContainerInfo{
						{
							Name:      "gu-container-1",
							Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
					},
					[]containerCPUInfo{
						{
							Name:     "gu-container-1",
							cpuCount: 2,
						},
					},
					"",
					"",
					[]podresize.ResizableContainerInfo{
						{
							Name:      "gu-container-1",
							Resources: &cgroups.ContainerResources{CPUReq: "1000m", CPULim: "1000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
					},
					[]podresize.ResizableContainerInfo{
						{
							Name:      "gu-container-1",
							Resources: &cgroups.ContainerResources{CPUReq: "1000m", CPULim: "1000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
					},
					[]containerCPUInfo{
						{
							Name:     "gu-container-1",
							cpuCount: 1,
						},
					},
					"",
					"",
				),
			)
		}
	})

	ginkgo.When("topology manager policy option is set to single-numa-node, resizing a Guaranteed multiple container pod, with integer CPU request", ginkgo.Label("guaranteed multiple containers pod with integer CPU requests resize", "exclusive-cpus"), func() {
		ginkgo.BeforeEach(func(ctx context.Context) {
			reservedCPUs = cpuset.New(0)
			singleNUMANode = true
		})
		smtLevel = smtLevelFromSysFS() // this should not change at all, at least during this suite lifetime
		framework.Logf("SMT level: %d", smtLevel)

		if smtLevel >= minSMTLevel {
			ginkgo.DescribeTable("",
				func(ctx context.Context,
					baselineContainers []podresize.ResizableContainerInfo,
					baselineCpuInfo []containerCPUInfo,
					desiredContainersFirstPatch []podresize.ResizableContainerInfo,
					expectedContainersFirstPatch []podresize.ResizableContainerInfo,
					expectedCpuInfoFirstPatch []containerCPUInfo,
					wantPatchErrorFirstPatch string,
					wantActuationErrorFirstPatch string,
					desiredContainersSecondPatch []podresize.ResizableContainerInfo,
					expectedContainersSecondPatch []podresize.ResizableContainerInfo,
					expectedCpuInfoSecondPatch []containerCPUInfo,
					wantPatchErrorSecondPatch string,
					wantActuationErrorSecondPatch string,
				) {

					baselineExpectedCPUCount := 0
					for i := range baselineCpuInfo {
						baselineExpectedCPUCount += baselineCpuInfo[i].cpuCount
					}
					firstPatchExpectedCPUCount := 0
					for i := range expectedCpuInfoFirstPatch {
						firstPatchExpectedCPUCount += expectedCpuInfoFirstPatch[i].cpuCount
					}
					secondPatchExpectedCPUCount := 0
					for i := range expectedCpuInfoSecondPatch {
						secondPatchExpectedCPUCount += expectedCpuInfoSecondPatch[i].cpuCount
					}
					skipIfAllocatableCPUsLessThan(getLocalNode(ctx, f), max(baselineExpectedCPUCount, firstPatchExpectedCPUCount, secondPatchExpectedCPUCount))

					updateKubeletConfigIfNeeded(ctx, f, configureCPUManagerInKubelet(oldCfg, &cpuManagerKubeletArguments{
						policyName:         string(cpumanager.PolicyStatic),
						reservedSystemCPUs: reservedCPUs, // Not really needed for the tests but helps to make a more precise check
						enableInPlacePodVerticalScalingExclusiveCPUs: true,
						topologyManagerPolicy:                        "single-numa-node",
						topologyManagerScope:                         "container",
						topologyManagerPolicyOptions: map[string]string{
							"max-allowable-numa-nodes":  "8",
							"prefer-closest-numa-nodes": "true",
						},
					}))
					testPodResize(ctx,
						baselineContainers,
						baselineCpuInfo,
						desiredContainersFirstPatch,
						expectedContainersFirstPatch,
						expectedCpuInfoFirstPatch,
						wantPatchErrorFirstPatch,
						wantActuationErrorFirstPatch,
						desiredContainersSecondPatch,
						expectedContainersSecondPatch,
						expectedCpuInfoSecondPatch,
						wantPatchErrorSecondPatch,
						wantActuationErrorSecondPatch,
						podMap)
				},
				ginkgo.Entry("should first increase (gu-container-1) CPU request/limit and afterwards decrease (gu-container-1) CPU request/limit, within available capacity",
					[]podresize.ResizableContainerInfo{
						{
							Name:      "gu-container-1",
							Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
					},
					[]containerCPUInfo{
						{
							Name:     "gu-container-1",
							cpuCount: 2,
						},
					},
					[]podresize.ResizableContainerInfo{
						{
							Name:      "gu-container-1",
							Resources: &cgroups.ContainerResources{CPUReq: "4000m", CPULim: "4000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
					},
					[]podresize.ResizableContainerInfo{
						{
							Name:      "gu-container-1",
							Resources: &cgroups.ContainerResources{CPUReq: "4000m", CPULim: "4000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
					},
					[]containerCPUInfo{
						{
							Name:     "gu-container-1",
							cpuCount: 4,
						},
					},
					"",
					"",
					[]podresize.ResizableContainerInfo{
						{
							Name:      "gu-container-1",
							Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
					},
					[]podresize.ResizableContainerInfo{
						{
							Name:      "gu-container-1",
							Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
					},
					[]containerCPUInfo{
						{
							Name:     "gu-container-1",
							cpuCount: 2,
						},
					},
					"",
					"",
				),
				ginkgo.Entry("should first increase (gu-container-1) CPU request/limit, then fail to reduce (gu-container-1) CPU request/limit, below baseline and increase (gu-container-2) CPU request/limit, within available capacity",
					[]podresize.ResizableContainerInfo{
						{
							Name:      "gu-container-1",
							Resources: &cgroups.ContainerResources{CPUReq: "3000m", CPULim: "3000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
						{
							Name:      "gu-container-2",
							Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
					},
					[]containerCPUInfo{
						{
							Name:     "gu-container-1",
							cpuCount: 3,
						},
						{
							Name:     "gu-container-2",
							cpuCount: 2,
						},
					},
					[]podresize.ResizableContainerInfo{
						{
							Name:      "gu-container-1",
							Resources: &cgroups.ContainerResources{CPUReq: "4000m", CPULim: "4000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
						{
							Name:      "gu-container-2",
							Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
					},
					[]podresize.ResizableContainerInfo{
						{
							Name:      "gu-container-1",
							Resources: &cgroups.ContainerResources{CPUReq: "4000m", CPULim: "4000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
						{
							Name:      "gu-container-2",
							Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
					},
					[]containerCPUInfo{
						{
							Name:     "gu-container-1",
							cpuCount: 4,
						},
						{
							Name:     "gu-container-2",
							cpuCount: 2,
						},
					},
					"",
					"",
					[]podresize.ResizableContainerInfo{
						{
							Name:      "gu-container-1",
							Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
						{
							Name:      "gu-container-2",
							Resources: &cgroups.ContainerResources{CPUReq: "4000m", CPULim: "4000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
					},
					[]podresize.ResizableContainerInfo{
						{
							Name:      "gu-container-1",
							Resources: &cgroups.ContainerResources{CPUReq: "4000m", CPULim: "4000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
						{
							Name:      "gu-container-2",
							Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
					},
					[]containerCPUInfo{
						{
							Name:     "gu-container-1",
							cpuCount: 4,
						},
						{
							Name:     "gu-container-2",
							cpuCount: 2,
						},
					},
					"",
					"Infeasible.*not allowed to reduce container exclusively allocated pool below baseline.*",
				),
				ginkgo.Entry("should first increase (gu-container-1) CPU request/limit, afterwards keep (gu-container-1) CPU request/limit and increase (gu-container-2) CPU request/limit, within available capacity",
					[]podresize.ResizableContainerInfo{
						{
							Name:      "gu-container-1",
							Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
						{
							Name:      "gu-container-2",
							Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
					},
					[]containerCPUInfo{
						{
							Name:     "gu-container-1",
							cpuCount: 2,
						},
						{
							Name:     "gu-container-2",
							cpuCount: 2,
						},
					},
					[]podresize.ResizableContainerInfo{
						{
							Name:      "gu-container-1",
							Resources: &cgroups.ContainerResources{CPUReq: "4000m", CPULim: "4000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
						{
							Name:      "gu-container-2",
							Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
					},
					[]podresize.ResizableContainerInfo{
						{
							Name:      "gu-container-1",
							Resources: &cgroups.ContainerResources{CPUReq: "4000m", CPULim: "4000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
						{
							Name:      "gu-container-2",
							Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
					},
					[]containerCPUInfo{
						{
							Name:     "gu-container-1",
							cpuCount: 4,
						},
						{
							Name:     "gu-container-2",
							cpuCount: 2,
						},
					},
					"",
					"",
					[]podresize.ResizableContainerInfo{
						{
							Name:      "gu-container-1",
							Resources: &cgroups.ContainerResources{CPUReq: "4000m", CPULim: "4000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
						{
							Name:      "gu-container-2",
							Resources: &cgroups.ContainerResources{CPUReq: "4000m", CPULim: "4000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
					},
					[]podresize.ResizableContainerInfo{
						{
							Name:      "gu-container-1",
							Resources: &cgroups.ContainerResources{CPUReq: "4000m", CPULim: "4000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
						{
							Name:      "gu-container-2",
							Resources: &cgroups.ContainerResources{CPUReq: "4000m", CPULim: "4000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
					},
					[]containerCPUInfo{
						{
							Name:     "gu-container-1",
							cpuCount: 4,
						},
						{
							Name:     "gu-container-2",
							cpuCount: 4,
						},
					},
					"",
					"",
				),
				ginkgo.Entry("should first increase (gu-container-1) CPU request/limit, afterwards fail to reduce (gu-container-1) CPU request/limit to baseline and increase (gu-container-2) CPU request/limit, beyond available capacity",
					[]podresize.ResizableContainerInfo{
						{
							Name:      "gu-container-1",
							Resources: &cgroups.ContainerResources{CPUReq: "3000m", CPULim: "3000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
						{
							Name:      "gu-container-2",
							Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
					},
					[]containerCPUInfo{
						{
							Name:     "gu-container-1",
							cpuCount: 3,
						},
						{
							Name:     "gu-container-2",
							cpuCount: 2,
						},
					},
					[]podresize.ResizableContainerInfo{
						{
							Name:      "gu-container-1",
							Resources: &cgroups.ContainerResources{CPUReq: "4000m", CPULim: "4000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
						{
							Name:      "gu-container-2",
							Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
					},
					[]podresize.ResizableContainerInfo{
						{
							Name:      "gu-container-1",
							Resources: &cgroups.ContainerResources{CPUReq: "4000m", CPULim: "4000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
						{
							Name:      "gu-container-2",
							Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
					},
					[]containerCPUInfo{
						{
							Name:     "gu-container-1",
							cpuCount: 4,
						},
						{
							Name:     "gu-container-2",
							cpuCount: 2,
						},
					},
					"",
					"",
					[]podresize.ResizableContainerInfo{
						{
							Name:      "gu-container-1",
							Resources: &cgroups.ContainerResources{CPUReq: "3000m", CPULim: "3000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
						{
							Name:      "gu-container-2",
							Resources: &cgroups.ContainerResources{CPUReq: "1000000m", CPULim: "1000000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
					},
					[]podresize.ResizableContainerInfo{
						{
							Name:      "gu-container-1",
							Resources: &cgroups.ContainerResources{CPUReq: "4000m", CPULim: "4000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
						{
							Name:      "gu-container-2",
							Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
					},
					[]containerCPUInfo{
						{
							Name:     "gu-container-1",
							cpuCount: 4,
						},
						{
							Name:     "gu-container-2",
							cpuCount: 2,
						},
					},
					".*node didn't have enough allocatable resources.*",
					"",
				),
				ginkgo.Entry("should first increase (gu-container-1) CPU request/limit and scale down (gu-container-1) CPU request/limit, within available capacity",
					[]podresize.ResizableContainerInfo{
						{
							Name:      "gu-container-1",
							Resources: &cgroups.ContainerResources{CPUReq: "1000m", CPULim: "1000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
					},
					[]containerCPUInfo{
						{
							Name:     "gu-container-1",
							cpuCount: 1,
						},
					},
					[]podresize.ResizableContainerInfo{
						{
							Name:      "gu-container-1",
							Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
					},
					[]podresize.ResizableContainerInfo{
						{
							Name:      "gu-container-1",
							Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
					},
					[]containerCPUInfo{
						{
							Name:     "gu-container-1",
							cpuCount: 2,
						},
					},
					"",
					"",
					[]podresize.ResizableContainerInfo{
						{
							Name:      "gu-container-1",
							Resources: &cgroups.ContainerResources{CPUReq: "1000m", CPULim: "1000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
					},
					[]podresize.ResizableContainerInfo{
						{
							Name:      "gu-container-1",
							Resources: &cgroups.ContainerResources{CPUReq: "1000m", CPULim: "1000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
					},
					[]containerCPUInfo{
						{
							Name:     "gu-container-1",
							cpuCount: 1,
						},
					},
					"",
					"",
				),
				ginkgo.Entry("should first increase (gu-container-1) CPU request/limit afterwards scale down (gu-container-1) CPU request/limit and increase (gu-container-2) CPU request/limit, within available capacity",
					[]podresize.ResizableContainerInfo{
						{
							Name:      "gu-container-1",
							Resources: &cgroups.ContainerResources{CPUReq: "1000m", CPULim: "1000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
						{
							Name:      "gu-container-2",
							Resources: &cgroups.ContainerResources{CPUReq: "1000m", CPULim: "1000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
					},
					[]containerCPUInfo{
						{
							Name:     "gu-container-1",
							cpuCount: 1,
						},
						{
							Name:     "gu-container-2",
							cpuCount: 1,
						},
					},
					[]podresize.ResizableContainerInfo{
						{
							Name:      "gu-container-1",
							Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
						{
							Name:      "gu-container-2",
							Resources: &cgroups.ContainerResources{CPUReq: "1000m", CPULim: "1000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
					},
					[]podresize.ResizableContainerInfo{
						{
							Name:      "gu-container-1",
							Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
						{
							Name:      "gu-container-2",
							Resources: &cgroups.ContainerResources{CPUReq: "1000m", CPULim: "1000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
					},
					[]containerCPUInfo{
						{
							Name:     "gu-container-1",
							cpuCount: 2,
						},
						{
							Name:     "gu-container-2",
							cpuCount: 1,
						},
					},
					"",
					"",
					[]podresize.ResizableContainerInfo{
						{
							Name:      "gu-container-1",
							Resources: &cgroups.ContainerResources{CPUReq: "1000m", CPULim: "1000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
						{
							Name:      "gu-container-2",
							Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
					},
					[]podresize.ResizableContainerInfo{
						{
							Name:      "gu-container-1",
							Resources: &cgroups.ContainerResources{CPUReq: "1000m", CPULim: "1000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
						{
							Name:      "gu-container-2",
							Resources: &cgroups.ContainerResources{CPUReq: "2000m", CPULim: "2000m", MemReq: "200Mi", MemLim: "200Mi"},
						},
					},
					[]containerCPUInfo{
						{
							Name:     "gu-container-1",
							cpuCount: 1,
						},
						{
							Name:     "gu-container-2",
							cpuCount: 2,
						},
					},
					"",
					"",
				),
			)
		}
	})

	// The resize of exclusive CPUs is admitted as a transaction: the CPU manager allocates the CPUs of the
	// resize on a scratch state, and commits them only once the resize is admitted and its allocation is
	// persisted. A rejected resize must leave the CPUs of the pod and the shared pool as they were before it, and
	// a kubelet restart must keep the CPUs of the allocated resources of the pod.
	ginkgo.When("admitting a resize of exclusive CPUs as a transaction", ginkgo.Label("resize admission transaction", "exclusive-cpus"), func() {
		ginkgo.DescribeTable("", func(ctx context.Context, resizedCPUCount int, expectedDeferred bool) {
			// The CPU manager reserves the kube-reserved CPU rounded up to whole CPUs, and which CPUs it
			// reserves is not checked here.
			reservedCPUs = cpuset.New()
			const kubeReservedCPU = "500m"
			cfg := configureCPUManagerInKubelet(oldCfg, &cpuManagerKubeletArguments{
				policyName: string(cpumanager.PolicyStatic),
				enableInPlacePodVerticalScalingExclusiveCPUs: true,
				topologyManagerPolicy:                        "none",
			})
			cfg.ReservedSystemCPUs = ""
			cfg.KubeReserved["cpu"] = kubeReservedCPU
			updateKubeletConfigIfNeeded(ctx, f, cfg)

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

			// The filler pod leaves 3750m of the node allocatable CPU, e.g. with 5 CPUs it takes 750m of
			// 4500m, and the CPU manager can allocate 4 CPUs exclusively. The test pod gets 2 CPUs. A resize
			// to 4 CPUs fits the node allocatable CPU, which the API server checks, and the CPUs the CPU
			// manager can allocate, but not the node allocatable CPU left, so it is deferred. A resize to
			// 3 CPUs fits the node allocatable CPU left too, so it is admitted.
			const baselineCPUCount = 2
			const allocatableMilliCPUsLeft = 3750
			exclusiveCPUs := int((capacityMilliCPUs - (reservedMilliCPUs+999)/1000*1000) / 1000)
			if exclusiveCPUs < resizedCPUCount {
				e2eskipper.Skipf("Skipping test: %d CPUs for exclusive allocation, the test needs at least %d", exclusiveCPUs, resizedCPUCount)
			}
			fillerMilliCPUs := allocatableMilliCPUs - allocatableMilliCPUsLeft
			if fillerMilliCPUs < 0 {
				e2eskipper.Skipf("Skipping test: %dm of node allocatable CPU, the test needs at least %dm", allocatableMilliCPUs, allocatableMilliCPUsLeft)
			}
			baselineCPUs := strconv.Itoa(baselineCPUCount * 1000)
			desiredCPUs := strconv.Itoa(resizedCPUCount * 1000)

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
			createPodSync(ctx, fillerPod)

			ginkgo.By("creating a best-effort pod running on the shared CPU pool")
			sharedPoolPod := createPodSync(ctx, makeCPUManagerBEPod("shared-pool-pod", []ctnAttribute{
				{
					ctnName:    sharedPoolContainerName,
					ctnCommand: "sleep 1d",
				},
			}))

			baselineContainers := []podresize.ResizableContainerInfo{
				{
					Name:      "gu-container-1",
					Resources: &cgroups.ContainerResources{CPUReq: baselineCPUs + "m", CPULim: baselineCPUs + "m", MemReq: "200Mi", MemLim: "200Mi"},
				},
			}
			desiredContainers := []podresize.ResizableContainerInfo{
				{
					Name:      "gu-container-1",
					Resources: &cgroups.ContainerResources{CPUReq: desiredCPUs + "m", CPULim: desiredCPUs + "m", MemReq: "200Mi", MemLim: "200Mi"},
				},
			}
			expectedCPUInfo := []containerCPUInfo{
				{
					Name:     "gu-container-1",
					cpuCount: baselineCPUCount,
				},
			}

			ginkgo.By("creating the test pod")
			testPod := podresize.MakePodWithResizableContainers(f.Namespace.Name, "testpod", strconv.Itoa(time.Now().Nanosecond()), baselineContainers, nil)
			testPod = e2epod.MustMixinRestrictedPodSecurity(testPod)
			testPod = createPodSync(ctx, testPod)
			podresize.VerifyPodResources(testPod, baselineContainers, nil)

			checkEnv := resizeCheckEnv{
				f:             f,
				testPod:       testPod,
				sharedPoolPod: sharedPoolPod,
				reservedCPUs:  reservedCPUs,
			}
			ginkgo.By("verifying the cpusets of the test pod")
			stateBeforeResize := checkAllocatedCPUsForResize(ctx, checkEnv, nil, expectedCPUInfo)
			sharedCPUsBeforeResize, err := getContainerAllowedCPUs(sharedPoolPod, sharedPoolContainerName, false)
			framework.ExpectNoError(err, "failed to get the CPUs of the shared pool")

			expectSharedCPUs := func(expectedCPUs cpuset.CPUSet) {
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

			ginkgo.By(fmt.Sprintf("resizing the CPUs of the test pod from %sm to %sm", baselineCPUs, desiredCPUs))
			podClient := e2epod.PodClientNS(f, testPod.Namespace)
			patchedPod, err := podClient.Patch(ctx, testPod.Name, apimachinerytypes.StrategicMergePatchType,
				podresize.MakeResizePatch(baselineContainers, desiredContainers, nil, nil), metav1.PatchOptions{}, "resize")
			framework.ExpectNoError(err, "failed to patch pod for resize")

			if !expectedDeferred {
				expected := podresize.UpdateExpectedContainerRestarts(ctx, patchedPod, desiredContainers)
				ginkgo.By("waiting for the resize to be complete and the pod to become ready")
				resizedPod := podresize.WaitForPodResizeActuation(ctx, f, podClient, testPod, nil)
				podresize.VerifyPodResources(resizedPod, expected, nil)

				ginkgo.By("verifying the container keeps its CPUs and gets the CPUs of the resize")
				stateAfterResize := checkAllocatedCPUsForResize(ctx, checkEnv, stateBeforeResize, []containerCPUInfo{
					{
						Name:     "gu-container-1",
						cpuCount: resizedCPUCount,
					},
				})
				addedCPUs := stateAfterResize["gu-container-1"].assignedCPUs.Difference(stateBeforeResize["gu-container-1"].assignedCPUs)

				ginkgo.By(fmt.Sprintf("verifying the CPUs %s of the resize are taken from the shared pool %s", addedCPUs, sharedCPUsBeforeResize))
				gomega.Expect(addedCPUs.IsSubsetOf(sharedCPUsBeforeResize)).To(gomega.BeTrueBecause(
					"the CPUs %s of the resize must be taken from the shared pool %s", addedCPUs, sharedCPUsBeforeResize))
				expectSharedCPUs(sharedCPUsBeforeResize.Difference(addedCPUs))
				return
			}

			ginkgo.By("waiting for the resize to be deferred")
			WaitForPodResizeDeferred(ctx, f, patchedPod)
			deferredPod, err := podClient.Get(ctx, patchedPod.Name, metav1.GetOptions{})
			framework.ExpectNoError(err, "failed to get the pod with the deferred resize")
			gomega.Expect(deferredPod).To(HaveStatusConditionsMatchingRegex("Deferred.*Node didn't have enough resource: cpu"))

			ginkgo.By("verifying the container keeps its CPUs")
			checkAllocatedCPUsForResize(ctx, checkEnv, stateBeforeResize, expectedCPUInfo)

			ginkgo.By(fmt.Sprintf("verifying the shared pool keeps its CPUs %s, including the CPU the resize would have taken", sharedCPUsBeforeResize))
			expectSharedCPUs(sharedCPUsBeforeResize)
		},
			ginkgo.Entry("should keep the CPUs as before a resize deferred for the node allocatable CPU after the CPU manager allocated CPUs for it", 4, true),
			ginkgo.Entry("should resize the CPUs when the node allocatable CPU left fits the resize", 3, false),
		)

		// Each case creates a test pod, leaves a given number of CPUs free for exclusive allocation, and resizes the
		// test pod. The CPUs of the pods are checked from their cgroups only. At the end a new pod requests all the
		// CPUs left free, which it gets only if the resize attempt leaked none of them.
		ginkgo.DescribeTable("", func(ctx context.Context, tc resizeTransactionTestCase) {
			reservedCPUs = cpuset.New(0)
			podClient := e2epod.PodClientNS(f, f.Namespace.Name)
			createCPUCounts := containerCPUCounts(tc.CreateInfo)
			skipIfAllocatableCPUsLessThan(getLocalNode(ctx, f), max(totalCPUCount(createCPUCounts), totalCPUCount(containerCPUCounts(tc.ResizeInfo))))

			updateKubeletConfigIfNeeded(ctx, f, configureCPUManagerInKubelet(oldCfg, &cpuManagerKubeletArguments{
				policyName:         string(cpumanager.PolicyStatic),
				reservedSystemCPUs: reservedCPUs,
				enableInPlacePodVerticalScalingExclusiveCPUs: true,
				topologyManagerPolicy:                        "none",
			}))
			ginkgo.By("waiting for the node allocatable CPU to account for the reserved CPUs")
			gomega.Eventually(ctx, func(g gomega.Gomega) {
				node := getLocalNode(ctx, f)
				capacity := node.Status.Capacity[v1.ResourceCPU]
				allocatable := node.Status.Allocatable[v1.ResourceCPU]
				g.Expect(allocatable.MilliValue()).To(gomega.Equal(capacity.MilliValue() - int64(reservedCPUs.Size())*1000))
			}).WithTimeout(time.Minute).WithPolling(f.Timeouts.Poll).Should(gomega.Succeed())

			allocatableMemory := getLocalNode(ctx, f).Status.Allocatable[v1.ResourceMemory]
			resizedMemory := totalMemory(tc.ResizeInfo)
			// The API server rejects a resize beyond the node allocatable memory.
			if allocatableMemory.Cmp(resizedMemory) < 0 {
				e2eskipper.Skipf("Skipping test: %s of node allocatable memory, the resized pod needs %s", allocatableMemory.String(), resizedMemory.String())
			}
			if tc.HasMemFiller {
				// The memory filler pod leaves memoryLeftByFiller of the node allocatable memory to the other pods,
				// so a resize of the test pod beyond it is deferred.
				fillerMemory := allocatableMemory
				fillerMemory.Sub(resource.MustParse(memoryLeftByFiller))
				ginkgo.By(fmt.Sprintf("creating a burstable pod requesting %s of the %s allocatable memory", fillerMemory.String(), allocatableMemory.String()))
				memoryFillerPod := makeCPUManagerBEPod("memory-filler-pod", []ctnAttribute{
					{
						ctnName:    "memory-filler-container",
						ctnCommand: "sleep 1d",
					},
				})
				memoryFillerPod.Spec.Containers[0].Resources.Requests = v1.ResourceList{
					v1.ResourceMemory: fillerMemory,
				}
				createPodSync(ctx, memoryFillerPod)
			}

			// The best-effort pod uses no exclusive CPUs, its container runs on the shared pool. It's used for verifying shared pool in the test.
			ginkgo.By("creating a best-effort pod running on the shared CPU pool")
			sharedPoolPod := createPodSync(ctx, makeCPUManagerBEPod("shared-pool-pod", []ctnAttribute{
				{
					ctnName:    sharedPoolContainerName,
					ctnCommand: "sleep 1d",
				},
			}))

			ginkgo.By("creating the test pod")
			testPod := podresize.MakePodWithResizableContainers(f.Namespace.Name, "testpod", strconv.Itoa(time.Now().Nanosecond()), tc.CreateInfo, nil)
			testPod = e2epod.MustMixinRestrictedPodSecurity(testPod)
			testPod = createPodSync(ctx, testPod)
			podresize.VerifyPodResources(testPod, tc.CreateInfo, nil)

			checkEnv := resizeCheckEnv{
				f:             f,
				testPod:       testPod,
				sharedPoolPod: sharedPoolPod,
				reservedCPUs:  reservedCPUs,
			}
			ginkgo.By("verifying the cpusets of the test pod")
			cpuState := checkAllocatedCPUsForResize(ctx, checkEnv, nil, containerCPUInfos(tc.CreateInfo, createCPUCounts))

			// The shared pool holds the reserved CPUs and the CPUs free for exclusive allocation.
			freeCPUs := func() (cpuset.CPUSet, error) {
				sharedCPUs, err := getContainerAllowedCPUs(sharedPoolPod, sharedPoolContainerName, false)
				if err != nil {
					return cpuset.New(), err
				}
				return sharedCPUs.Difference(reservedCPUs), nil
			}

			free, err := freeCPUs()
			framework.ExpectNoError(err, "failed to get the CPUs of the shared pool")
			blockerCPUCount := free.Size() - tc.LeaveFreeCPUs
			if blockerCPUCount < 0 {
				e2eskipper.Skipf("Skipping test: %d CPUs %s free for exclusive allocation, the test needs at least %d", free.Size(), free, tc.LeaveFreeCPUs)
			}
			if blockerCPUCount > 0 {
				ginkgo.By(fmt.Sprintf("creating a guaranteed pod taking %d of the free CPUs %s, to leave %d of them free", blockerCPUCount, free, tc.LeaveFreeCPUs))
				blockerPod := createPodSync(ctx, makeCPUManagerPod("blocker-pod", []ctnAttribute{
					{
						ctnName:    "blocker-container",
						cpuRequest: strconv.Itoa(blockerCPUCount),
						cpuLimit:   strconv.Itoa(blockerCPUCount),
					},
				}))
				ginkgo.By("verifying the cpusets of the blocker pod")
				checkAllocatedCPUsForResize(ctx, resizeCheckEnv{
					f:             f,
					testPod:       blockerPod,
					sharedPoolPod: sharedPoolPod,
					reservedCPUs:  reservedCPUs,
				}, nil, []containerCPUInfo{
					{
						Name:     "blocker-container",
						cpuCount: blockerCPUCount,
					},
				})
				free, err = freeCPUs()
				framework.ExpectNoError(err, "failed to get the CPUs of the shared pool")
				gomega.Expect(free.Size()).To(gomega.Equal(tc.LeaveFreeCPUs), "the blocker pod must leave %d CPUs free for exclusive allocation, got %s", tc.LeaveFreeCPUs, free)
			}

			// expectResizeResult waits for the result of the resize of the test pod to the desired containers.
			expectResizeResult := func(ctx context.Context, result expectedResizeResult, desired []podresize.ResizableContainerInfo) {
				ginkgo.GinkgoHelper()
				switch result.Outcome {
				case resizeOK:
					ginkgo.By("waiting for the resize to be complete and the pod to become ready")
					resizedPod := podresize.WaitForPodResizeActuation(ctx, f, podClient, testPod, nil)
					podresize.VerifyPodResources(resizedPod, desired, nil)
				case resizeDeferred, resizeInfeasible:
					ginkgo.By(fmt.Sprintf("waiting for the resize to be %s", result.Outcome))
					if result.Outcome == resizeDeferred {
						WaitForPodResizeDeferred(ctx, f, testPod)
					} else {
						WaitForPodResizeInfeasible(ctx, f, testPod)
					}
					pod, err := podClient.Get(ctx, testPod.Name, metav1.GetOptions{})
					framework.ExpectNoError(err, "failed to get the test pod")
					gomega.Expect(pod).To(HaveStatusConditionsMatchingRegex(string(result.Outcome) + ".*" + result.MessageRegex))
				default:
					framework.Failf("unexpected resize outcome %q", result.Outcome)
				}
			}

			ginkgo.By("resizing the test pod")
			_, err = podClient.Patch(ctx, testPod.Name, apimachinerytypes.StrategicMergePatchType,
				podresize.MakeResizePatch(tc.CreateInfo, tc.ResizeInfo, nil, nil), metav1.PatchOptions{}, "resize")
			framework.ExpectNoError(err, "failed to patch the test pod for resize")
			expectResizeResult(ctx, tc.ExpectedResizeResult, tc.ResizeInfo)

			ginkgo.By("verifying the cpusets of the test pod after the resize attempt")
			cpuState = checkAllocatedCPUsForResize(ctx, checkEnv, cpuState, containerCPUInfos(tc.CreateInfo, tc.ExpectedResizeResult.CPUCounts))

			finalInfo, finalResult := tc.ResizeInfo, tc.ExpectedResizeResult
			if tc.RevertResize {
				ginkgo.By("reverting the resize")
				_, err = podClient.Patch(ctx, testPod.Name, apimachinerytypes.StrategicMergePatchType,
					podresize.MakeResizePatch(tc.ResizeInfo, tc.CreateInfo, nil, nil), metav1.PatchOptions{}, "resize")
				framework.ExpectNoError(err, "failed to patch the test pod to revert the resize")
				finalInfo = tc.CreateInfo
				finalResult = expectedResizeResult{
					Outcome:   resizeOK,
					CPUCounts: createCPUCounts,
				}
				expectResizeResult(ctx, finalResult, finalInfo)
			}

			if tc.KubeletRestart {
				restartKubeletWithRunningPod(ctx, f, testPod)
				expectResizeResult(ctx, finalResult, finalInfo)
			}

			ginkgo.By("verifying the cpusets of the test pod after the revert or the kubelet restart")
			cpuState = checkAllocatedCPUsForResize(ctx, checkEnv, cpuState, containerCPUInfos(tc.CreateInfo, finalResult.CPUCounts))

			expectedFreeCPUCount := tc.LeaveFreeCPUs - (totalCPUCount(finalResult.CPUCounts) - totalCPUCount(createCPUCounts))
			ginkgo.By(fmt.Sprintf("verifying %d CPUs are free for exclusive allocation", expectedFreeCPUCount))
			// CPUManagerReconcilePeriod is set to 1 second during tests,
			// to reduce flakiness this check includes a 5 second timeout.
			gomega.Eventually(ctx, func(g gomega.Gomega) {
				free, err = freeCPUs()
				g.Expect(err).To(gomega.Succeed(), "failed to get the CPUs of the shared pool")
				g.Expect(free.Size()).To(gomega.Equal(expectedFreeCPUCount), "unexpected CPUs %s free for exclusive allocation", free)
			}).WithTimeout(5 * time.Second).WithPolling(f.Timeouts.Poll).Should(gomega.Succeed())
			if expectedFreeCPUCount == 0 {
				return
			}

			ginkgo.By(fmt.Sprintf("creating a guaranteed pod requesting all the free CPUs %s", free))
			freeCPUsPod := createPodSync(ctx, makeCPUManagerPod("free-cpus-pod", []ctnAttribute{
				{
					ctnName:    "free-cpus-container",
					cpuRequest: strconv.Itoa(expectedFreeCPUCount),
					cpuLimit:   strconv.Itoa(expectedFreeCPUCount),
				},
			}))
			ginkgo.By("verifying the cpusets of the pod requesting all the free CPUs")
			checkAllocatedCPUsForResize(ctx, resizeCheckEnv{
				f:             f,
				testPod:       freeCPUsPod,
				sharedPoolPod: sharedPoolPod,
				reservedCPUs:  reservedCPUs,
			}, nil, []containerCPUInfo{
				{
					Name:     "free-cpus-container",
					cpuCount: expectedFreeCPUCount,
				},
			})

			ginkgo.By("verifying the test pod keeps its CPUs")
			checkAllocatedCPUsForResize(ctx, checkEnv, cpuState, containerCPUInfos(tc.CreateInfo, finalResult.CPUCounts))
		},
			ginkgo.Entry("should keep the CPUs as before a resize deferred after the CPU manager allocated CPUs for it", resizeTransactionTestCase{
				CreateInfo: []podresize.ResizableContainerInfo{
					guaranteedContainerInfo("gu-container-1", "2000m", "200Mi"),
				},
				// The CPU manager allocates the CPU of the resize, but the resized memory doesn't fit the memory
				// the memory filler pod leaves.
				ResizeInfo: []podresize.ResizableContainerInfo{
					guaranteedContainerInfo("gu-container-1", "3000m", "2Gi"),
				},
				HasMemFiller:  true,
				LeaveFreeCPUs: 1,
				ExpectedResizeResult: expectedResizeResult{
					Outcome:      resizeDeferred,
					MessageRegex: "Node didn't have enough resource: memory",
					CPUCounts:    map[string]int{"gu-container-1": 2},
				},
			}),
			ginkgo.Entry("should keep the CPUs of the first container as before a resize rejected for the second container", resizeTransactionTestCase{
				CreateInfo: []podresize.ResizableContainerInfo{
					guaranteedContainerInfo("gu-container-1", "1000m", "200Mi"),
					guaranteedContainerInfo("gu-container-2", "1000m", "200Mi"),
				},
				// The CPU manager allocates the CPU the first container needs, but not the 2 CPUs the second one needs.
				ResizeInfo: []podresize.ResizableContainerInfo{
					guaranteedContainerInfo("gu-container-1", "2000m", "200Mi"),
					guaranteedContainerInfo("gu-container-2", "3000m", "200Mi"),
				},
				LeaveFreeCPUs: 2,
				ExpectedResizeResult: expectedResizeResult{
					Outcome:      resizeInfeasible,
					MessageRegex: "Unable to resize container exclusively allocated pool.*containerName = gu-container-2",
					CPUCounts:    map[string]int{"gu-container-1": 1, "gu-container-2": 1},
				},
			}),
			ginkgo.Entry("should leave nothing of a rejected resize when the resize is reverted", resizeTransactionTestCase{
				CreateInfo: []podresize.ResizableContainerInfo{
					guaranteedContainerInfo("gu-container-1", "1000m", "200Mi"),
					guaranteedContainerInfo("gu-container-2", "1000m", "200Mi"),
				},
				ResizeInfo: []podresize.ResizableContainerInfo{
					guaranteedContainerInfo("gu-container-1", "2000m", "200Mi"),
					guaranteedContainerInfo("gu-container-2", "3000m", "200Mi"),
				},
				LeaveFreeCPUs: 2,
				RevertResize:  true,
				ExpectedResizeResult: expectedResizeResult{
					Outcome:      resizeInfeasible,
					MessageRegex: "Unable to resize container exclusively allocated pool.*containerName = gu-container-2",
					CPUCounts:    map[string]int{"gu-container-1": 1, "gu-container-2": 1},
				},
			}),
			ginkgo.Entry("should admit the pod again with its original CPUs after a kubelet restart following a rejected resize", resizeTransactionTestCase{
				CreateInfo: []podresize.ResizableContainerInfo{
					guaranteedContainerInfo("gu-container-1", "1000m", "200Mi"),
					guaranteedContainerInfo("gu-container-2", "1000m", "200Mi"),
				},
				ResizeInfo: []podresize.ResizableContainerInfo{
					guaranteedContainerInfo("gu-container-1", "2000m", "200Mi"),
					guaranteedContainerInfo("gu-container-2", "3000m", "200Mi"),
				},
				LeaveFreeCPUs:  2,
				KubeletRestart: true,
				ExpectedResizeResult: expectedResizeResult{
					Outcome:      resizeInfeasible,
					MessageRegex: "Unable to resize container exclusively allocated pool.*containerName = gu-container-2",
					CPUCounts:    map[string]int{"gu-container-1": 1, "gu-container-2": 1},
				},
			}),
			ginkgo.Entry("should keep the resized CPUs after a kubelet restart following an admitted resize", resizeTransactionTestCase{
				CreateInfo: []podresize.ResizableContainerInfo{
					guaranteedContainerInfo("gu-container-1", "2000m", "200Mi"),
				},
				ResizeInfo: []podresize.ResizableContainerInfo{
					guaranteedContainerInfo("gu-container-1", "3000m", "200Mi"),
				},
				LeaveFreeCPUs:  2,
				KubeletRestart: true,
				ExpectedResizeResult: expectedResizeResult{
					Outcome:   resizeOK,
					CPUCounts: map[string]int{"gu-container-1": 3},
				},
			}),
		)
	})
})

func WaitForPodResizeDeferred(ctx context.Context, f *framework.Framework, testPod *v1.Pod) {
	framework.ExpectNoError(e2epod.WaitForPodCondition(ctx, f.ClientSet, testPod.Namespace, testPod.Name, "display pod resize status as deferred", f.Timeouts.PodStart, func(pod *v1.Pod) (bool, error) {
		return helpers.IsPodResizeDeferred(pod), nil
	}))
}

func WaitForPodResizeInfeasible(ctx context.Context, f *framework.Framework, testPod *v1.Pod) {
	framework.ExpectNoError(e2epod.WaitForPodCondition(ctx, f.ClientSet, testPod.Namespace, testPod.Name, "display pod resize status as infeasible", f.Timeouts.PodStart, func(pod *v1.Pod) (bool, error) {
		return helpers.IsPodResizeInfeasible(pod), nil
	}))
}

// resizeOutcome is how the kubelet handles a resize.
type resizeOutcome string

const (
	resizeOK         resizeOutcome = "OK"
	resizeDeferred   resizeOutcome = "Deferred"
	resizeInfeasible resizeOutcome = "Infeasible"
)

// memoryLeftByFiller is the node allocatable memory the memory filler pod leaves to the other pods.
const memoryLeftByFiller = "1Gi"

type expectedResizeResult struct {
	Outcome resizeOutcome
	// MessageRegex matches the message of the condition of a deferred or an infeasible resize.
	MessageRegex string
	// CPUCounts are the exclusive CPU counts of the containers of the test pod after the resize attempt.
	CPUCounts map[string]int
}

type resizeTransactionTestCase struct {
	// CreateInfo are the containers of the test pod when it is created.
	CreateInfo []podresize.ResizableContainerInfo
	// ResizeInfo are the containers of the test pod the resize asks for.
	ResizeInfo []podresize.ResizableContainerInfo
	// HasMemFiller adds a pod requesting all the node allocatable memory but memoryLeftByFiller.
	HasMemFiller bool
	// LeaveFreeCPUs is the number of CPUs a blocker pod leaves free for exclusive allocation before the resize.
	LeaveFreeCPUs int
	// RevertResize reverts the resize to CreateInfo after its result.
	RevertResize bool
	// KubeletRestart restarts the kubelet after the resize, or after its revert.
	KubeletRestart bool
	// ExpectedResizeResult is the result of the resize to ResizeInfo.
	ExpectedResizeResult expectedResizeResult
}

// guaranteedContainerInfo returns a container with equal requests and limits.
func guaranteedContainerInfo(name, cpu, memory string) podresize.ResizableContainerInfo {
	return podresize.ResizableContainerInfo{
		Name:      name,
		Resources: &cgroups.ContainerResources{CPUReq: cpu, CPULim: cpu, MemReq: memory, MemLim: memory},
	}
}

// containerCPUCounts returns the exclusive CPU count of each container, from its CPU request.
func containerCPUCounts(infos []podresize.ResizableContainerInfo) map[string]int {
	counts := make(map[string]int, len(infos))
	for _, info := range infos {
		cpu := resource.MustParse(info.Resources.CPUReq)
		counts[info.Name] = int(cpu.Value())
	}
	return counts
}

func totalCPUCount(counts map[string]int) int {
	total := 0
	for _, count := range counts {
		total += count
	}
	return total
}

func totalMemory(infos []podresize.ResizableContainerInfo) resource.Quantity {
	var total resource.Quantity
	for _, info := range infos {
		total.Add(resource.MustParse(info.Resources.MemReq))
	}
	return total
}

// containerCPUInfos returns the expected CPU counts of the containers, in the order of the containers in infos.
func containerCPUInfos(infos []podresize.ResizableContainerInfo, counts map[string]int) []containerCPUInfo {
	cpuInfos := make([]containerCPUInfo, 0, len(infos))
	for _, info := range infos {
		cpuInfos = append(cpuInfos, containerCPUInfo{
			Name:     info.Name,
			cpuCount: counts[info.Name],
		})
	}
	return cpuInfos
}

// restartKubeletWithRunningPod restarts the kubelet, and checks that the pod is admitted again and keeps running
// without restarting its containers.
func restartKubeletWithRunningPod(ctx context.Context, f *framework.Framework, pod *v1.Pod) {
	ginkgo.GinkgoHelper()
	ginkgo.By("restarting the kubelet")
	startKubelet := mustStopKubelet(ctx, f)
	startKubelet(ctx)

	ginkgo.By("verifying the pod is not rejected during re-admission and keeps running after kubelet restart")
	gomega.Consistently(ctx, func(ctx context.Context) (v1.PodPhase, error) {
		p, err := e2epod.NewPodClient(f).Get(ctx, pod.Name, metav1.GetOptions{})
		if err != nil {
			return "", err
		}
		return p.Status.Phase, nil
	}).WithTimeout(30*time.Second).WithPolling(f.Timeouts.Poll).Should(gomega.Equal(v1.PodRunning), "pod should stay running after kubelet restart, not be rejected during re-admission")

	restartedPod, err := e2epod.NewPodClient(f).Get(ctx, pod.Name, metav1.GetOptions{})
	framework.ExpectNoError(err, "failed to get pod after kubelet restart")
	for _, status := range restartedPod.Status.ContainerStatuses {
		gomega.Expect(status.RestartCount).To(gomega.BeZero(), "container %s must not restart", status.Name)
	}
}

func HaveStatusConditionsMatchingRegex(expr string) types.GomegaMatcher {
	return gcustom.MakeMatcher(func(actual *v1.Pod) (bool, error) {
		re, err := regexp.Compile(expr)
		if err != nil {
			return false, err
		}
		for _, condition := range actual.Status.Conditions {
			if re.MatchString(fmt.Sprintf("%v", condition)) {
				return true, nil
			}
		}
		return false, nil
	}).WithTemplate("Pod {{.Actual.Namespace}}/{{.Actual.Name}} UID {{.Actual.UID}} conditions {{.Actual.Status.Conditions}} does not match regexp {{.Data}}", expr)
}

func HaveSidecarContainerCPUsCount(ctnName string, val int) types.GomegaMatcher {
	md := &msgData{
		Name:  ctnName,
		Count: val,
	}
	return gcustom.MakeMatcher(func(actual *v1.Pod) (bool, error) {
		cpus, err := getContainerAllowedCPUs(actual, ctnName, true)
		md.CurrentCPUs = cpus.String()
		if err != nil {
			framework.Logf("getContainerAllowedCPUs(%s) failed: %v", ctnName, err)
			return false, err
		}
		return cpus.Size() == val, nil
	}).WithTemplate("Pod {{.Actual.Namespace}}/{{.Actual.Name}} UID {{.Actual.UID}} has allowed CPUs <{{.Data.CurrentCPUs}}> not matching expected count <{{.Data.Count}}> for container {{.Data.Name}}", md)
}

func HaveInitContainerCPUsCount(ctnName string, val int, logs string) types.GomegaMatcher {
	md := &msgData{
		Name:  ctnName,
		Count: val,
	}
	return gcustom.MakeMatcher(func(actual *v1.Pod) (bool, error) {
		cpus := getInitContainerAllowedCPUsFromLogs(actual.Namespace, actual.Name, ctnName, logs)
		md.CurrentCPUs = cpus.String()
		return cpus.Size() == val, nil
	}).WithTemplate("Pod {{.Actual.Namespace}}/{{.Actual.Name}} UID {{.Actual.UID}} has allowed CPUs <{{.Data.CurrentCPUs}}> not matching expected count <{{.Data.Count}}> for container {{.Data.Name}}", md)
}

func getInitContainerAllowedCPUsFromLogs(podNamespace, podName, cntName, logs string) cpuset.CPUSet {
	framework.Logf("got pod logs: <%v>", logs)
	r := strings.NewReplacer("Cpus_allowed_list:", "")
	cpus, err := cpuset.Parse(strings.TrimSpace(r.Replace(logs)))
	framework.Logf("pod %v/%v cnt %v cpuset %v", podNamespace, podName, cntName, cpus)
	framework.ExpectNoError(err, "parsing cpuset from logs for [%s] of pod [%s]", cntName, podName)
	return cpus
}

// checkAllocatedCPUsForResize checks the CPU sets of the containers listed in expectedCpusInfo, all of them
// with exclusive CPUs, and returns them keyed by container name. When stateBeforeResize is not nil, the CPU
// sets are also compared with the ones recorded before the resize:
//   - the baseline CPUs, recorded when the pod was created, are kept;
//   - a container that keeps or increases its CPU count keeps all its CPUs, so a rejected or a memory only
//     resize, and a resize of another container of the pod, leave the CPU set unchanged;
//   - a container that decreases its CPU count only releases CPUs, and the released CPUs not taken by
//     another container go back to the shared pool.
//
// In every case the running containers don't share CPUs with each other, with the reserved CPUs and with
// the shared pool, and with the single-numa-node policy each of them runs on a single NUMA node.
func checkAllocatedCPUsForResize(ctx context.Context, env resizeCheckEnv, stateBeforeResize map[string]recordedState, expectedCpusInfo []containerCPUInfo) map[string]recordedState {
	// CPUManagerReconcilePeriod is set to 1 second during tests,
	// to reduce flakiness this check includes a 5 second timeout.
	const cpusetReconcilePeriodTimeout = 5 * time.Second
	f := env.f
	testPod := env.testPod
	currentState := make(map[string]recordedState, len(expectedCpusInfo))
	// CPUs released by the containers scaling down
	releasedCPUs := cpuset.New()
	// CPUs of the containers still running
	runningCPUs := cpuset.New()
	hasExclusiveInitCtr := false
	for _, info := range expectedCpusInfo {
		var cpus cpuset.CPUSet
		if info.InitCtr {
			// when we get there the real initcontainer terminated, so we can only check its logs
			ginkgo.By("checking if the expected cpuset was assigned")
			logs, err := e2epod.GetPodLogs(ctx, f.ClientSet, testPod.Namespace, testPod.Name, info.Name)
			framework.ExpectNoError(err, "expected log not found in init container [%s] of pod [%s]", info.Name, testPod.Name)
			gomega.Expect(testPod).To(HaveInitContainerCPUsCount(info.Name, info.cpuCount, logs))
			cpus = getInitContainerAllowedCPUsFromLogs(testPod.Namespace, testPod.Name, info.Name, logs)
			hasExclusiveInitCtr = true
		} else {
			countMatcher := HaveContainerCPUsCount(info.Name, info.cpuCount)
			if info.SidecarCtr {
				countMatcher = HaveSidecarContainerCPUsCount(info.Name, info.cpuCount)
			}
			gomega.Eventually(ctx, testPod).
				WithTimeout(cpusetReconcilePeriodTimeout).
				WithPolling(f.Timeouts.Poll).
				Should(countMatcher)
			gomega.Consistently(ctx, testPod).
				WithTimeout(5 * time.Second).
				WithPolling(f.Timeouts.Poll).
				Should(countMatcher)
			var err error
			cpus, err = getContainerAllowedCPUs(testPod, info.Name, info.SidecarCtr)
			framework.ExpectNoError(err, "failed to get the cpuset of container [%s] of pod [%s]", info.Name, testPod.Name)

			ginkgo.By(fmt.Sprintf("checking if the CPUs %s of container %s are exclusive", cpus, info.Name))
			gomega.Expect(cpus.Intersection(runningCPUs).IsEmpty()).To(gomega.BeTrueBecause(
				"CPUs %s of container %s must not be used by other containers of the pod, which use %s", cpus, info.Name, runningCPUs))
			gomega.Expect(cpus.Intersection(env.reservedCPUs).IsEmpty()).To(gomega.BeTrueBecause(
				"CPUs %s of container %s must not include reserved CPUs %s", cpus, info.Name, env.reservedCPUs))
			runningCPUs = runningCPUs.Union(cpus)
		}
		currentState[info.Name] = recordedState{
			assignedCPUs: cpus,
			baselineCPUs: cpus,
		}
		if stateBeforeResize == nil {
			continue
		}

		before, ok := stateBeforeResize[info.Name]
		gomega.Expect(ok).To(gomega.BeTrueBecause("container %s must have a recorded state before resize", info.Name))
		ginkgo.By(fmt.Sprintf("checking if baseline CPU set %s of container %s is a subset of assigned CPU set %s after resize", before.baselineCPUs, info.Name, cpus))
		gomega.Expect(before.baselineCPUs.IsSubsetOf(cpus)).To(gomega.BeTrueBecause(
			"baseline CPU set %s of container %s must be a subset of assigned CPU set %s after resize", before.baselineCPUs, info.Name, cpus))
		if cpus.Size() >= before.assignedCPUs.Size() {
			ginkgo.By(fmt.Sprintf("checking if container %s keeps its CPUs %s", info.Name, before.assignedCPUs))
			gomega.Expect(before.assignedCPUs.IsSubsetOf(cpus)).To(gomega.BeTrueBecause(
				"container %s must keep its CPUs %s when its CPU count doesn't decrease, got %s", info.Name, before.assignedCPUs, cpus))
		} else {
			ginkgo.By(fmt.Sprintf("checking if container %s only releases CPUs from %s", info.Name, before.assignedCPUs))
			gomega.Expect(cpus.IsSubsetOf(before.assignedCPUs)).To(gomega.BeTrueBecause(
				"container %s must only release CPUs when its CPU count decreases, had %s, got %s", info.Name, before.assignedCPUs, cpus))
			releasedCPUs = releasedCPUs.Union(before.assignedCPUs.Difference(cpus))
		}
		currentState[info.Name] = recordedState{
			assignedCPUs: cpus,
			baselineCPUs: before.baselineCPUs,
		}
	}

	if env.singleNUMANode {
		for _, info := range expectedCpusInfo {
			if info.InitCtr {
				continue
			}
			cpus := currentState[info.Name].assignedCPUs
			numaNodes := 0
			for _, count := range computeNUMADistribution(cpus) {
				if count > 0 {
					numaNodes++
				}
			}
			gomega.Expect(numaNodes).To(gomega.Equal(1), "CPUs %s of container %s must be on a single NUMA node", cpus, info.Name)
		}
	}

	// A terminated non-restartable init container keeps the CPUs the app containers didn't take,
	// so a CPU released by an app container may still be assigned to it.
	if hasExclusiveInitCtr {
		releasedCPUs = cpuset.New()
	}
	releasedCPUs = releasedCPUs.Difference(runningCPUs)
	ginkgo.By(fmt.Sprintf("checking if the shared pool doesn't use the CPUs %s and includes the released CPUs %s", runningCPUs, releasedCPUs))
	gomega.Eventually(ctx, func(g gomega.Gomega) {
		sharedCPUs, err := getContainerAllowedCPUs(env.sharedPoolPod, sharedPoolContainerName, false)
		g.Expect(err).To(gomega.Succeed())
		g.Expect(sharedCPUs.Intersection(runningCPUs).IsEmpty()).To(gomega.BeTrueBecause(
			"shared pool %s must not use the exclusive CPUs %s", sharedCPUs, runningCPUs))
		g.Expect(releasedCPUs.IsSubsetOf(sharedCPUs)).To(gomega.BeTrueBecause(
			"released CPUs %s must go back to the shared pool %s", releasedCPUs, sharedCPUs))
	}).WithTimeout(cpusetReconcilePeriodTimeout).WithPolling(f.Timeouts.Poll).Should(gomega.Succeed())

	return currentState
}
