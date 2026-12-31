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

package e2enodewindows

import (
	"context"
	"fmt"
	"time"

	"github.com/onsi/ginkgo/v2"
	"github.com/onsi/gomega"

	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	kubeletpodresourcesv1 "k8s.io/kubelet/pkg/apis/podresources/v1"
	kubeletconfig "k8s.io/kubernetes/pkg/kubelet/apis/config"
	"k8s.io/kubernetes/pkg/kubelet/apis/podresources"
	kubeletutil "k8s.io/kubernetes/pkg/kubelet/util"
	"k8s.io/kubernetes/test/e2e/feature"
	"k8s.io/kubernetes/test/e2e/framework"
	e2epod "k8s.io/kubernetes/test/e2e/framework/pod"
	admissionapi "k8s.io/pod-security-admission/api"
)

const (
	podResourcesPath    = "/var/lib/kubelet/pod-resources"
	podResourcesTimeout = 10 * time.Second
	podResourcesMaxSize = 1024 * 1024 * 16 // 16 MiB
)

func withWindowsPodResourcesV1Client(ctx context.Context, fn func(kubeletpodresourcesv1.PodResourcesListerClient) error) error {
	endpoint, err := kubeletutil.LocalEndpoint(podResourcesPath, podresources.Socket)
	if err != nil {
		return err
	}
	cli, conn, err := podresources.GetV1Client(ctx, endpoint, podResourcesTimeout, podResourcesMaxSize)
	if err != nil {
		return err
	}
	defer conn.Close() //nolint:errcheck
	return fn(cli)
}

func findPodResourcesByName(pods []*kubeletpodresourcesv1.PodResources, namespace, name string) *kubeletpodresourcesv1.PodResources {
	for _, pr := range pods {
		if pr.GetNamespace() == namespace && pr.GetName() == name {
			return pr
		}
	}
	return nil
}

func findContainerResourcesByName(containers []*kubeletpodresourcesv1.ContainerResources, name string) *kubeletpodresourcesv1.ContainerResources {
	for _, cr := range containers {
		if cr.GetName() == name {
			return cr
		}
	}
	return nil
}

var _ = SIGWindowsDescribe(feature.MemoryManager, feature.Windows, framework.WithSerial(), func() {
	f := framework.NewDefaultFramework("podresources-memory-windows")
	f.NamespacePodSecurityLevel = admissionapi.LevelPrivileged

	ginkgo.Context("when querying PodResources memory getters", func() {
		var oldCfg *kubeletconfig.KubeletConfiguration
		var testPods []*v1.Pod

		createTrackedPodSync := func(ctx context.Context, pod *v1.Pod) *v1.Pod {
			created := e2epod.NewPodClient(f).CreateSync(ctx, pod)
			testPods = append(testPods, created)
			return created
		}

		deleteTrackedPods := func(ctx context.Context) {
			for _, pod := range testPods {
				e2epod.NewPodClient(f).DeleteSync(ctx, pod.Name, metav1.DeleteOptions{}, f.Timeouts.PodDelete)
			}
			testPods = nil
		}

		ginkgo.BeforeEach(func(ctx context.Context) {
			var err error
			if oldCfg == nil {
				oldCfg, err = getCurrentKubeletConfig(ctx)
				framework.ExpectNoError(err)
			}
			testPods = nil
		})

		ginkgo.Context("with memoryManagerPolicy None", func() {
			ginkgo.BeforeEach(func(ctx context.Context) {
				noneCfg := oldCfg.DeepCopy()
				noneCfg.MemoryManagerPolicy = "None"
				updateWindowsKubeletConfigIfNeeded(ctx, f, noneCfg)
			})

			ginkgo.AfterEach(func(ctx context.Context) {
				deleteTrackedPods(ctx)
				updateWindowsKubeletConfigIfNeeded(ctx, f, oldCfg)
			})

			ginkgo.It("should report empty memory from GetAllocatableResources, List, and Get", func(ctx context.Context) {
				ginkgo.By("verifying GetAllocatableResources reports empty memory")
				gomega.Eventually(ctx, func(ctx context.Context) ([]*kubeletpodresourcesv1.ContainerMemory, error) {
					var mem []*kubeletpodresourcesv1.ContainerMemory
					err := withWindowsPodResourcesV1Client(ctx, func(cli kubeletpodresourcesv1.PodResourcesListerClient) error {
						resp, err := cli.GetAllocatableResources(ctx, &kubeletpodresourcesv1.AllocatableResourcesRequest{})
						if err != nil {
							return err
						}
						mem = resp.GetMemory()
						return nil
					})
					return mem, err
				}, 1*time.Minute, 5*time.Second).Should(gomega.BeEmpty())

				ginkgo.By("creating a guaranteed pod under None policy")
				pod := createTrackedPodSync(ctx, makeGuaranteedMemoryManagerPodWindows("podres-mem-none", "500m", "64Mi"))

				ginkgo.By("verifying List reports empty container and pod memory")
				gomega.Eventually(ctx, func(ctx context.Context) error {
					return withWindowsPodResourcesV1Client(ctx, func(cli kubeletpodresourcesv1.PodResourcesListerClient) error {
						resp, err := cli.List(ctx, &kubeletpodresourcesv1.ListPodResourcesRequest{})
						if err != nil {
							return err
						}
						pr := findPodResourcesByName(resp.GetPodResources(), f.Namespace.Name, pod.Name)
						if pr == nil {
							return fmt.Errorf("pod %s/%s not yet in PodResources List", f.Namespace.Name, pod.Name)
						}
						if len(pr.GetMemory()) != 0 {
							return fmt.Errorf("expected empty pod-level memory, got %v", pr.GetMemory())
						}
						cr := findContainerResourcesByName(pr.GetContainers(), "gu-ctr")
						if cr == nil {
							return fmt.Errorf("container gu-ctr not found in PodResources List")
						}
						if len(cr.GetMemory()) != 0 {
							return fmt.Errorf("expected empty container memory under None policy, got %v", cr.GetMemory())
						}
						return nil
					})
				}, 1*time.Minute, 5*time.Second).Should(gomega.Succeed())

				ginkgo.By("verifying Get reports empty container and pod memory")
				err := withWindowsPodResourcesV1Client(ctx, func(cli kubeletpodresourcesv1.PodResourcesListerClient) error {
					resp, err := cli.Get(ctx, &kubeletpodresourcesv1.GetPodResourcesRequest{
						PodNamespace: f.Namespace.Name,
						PodName:      pod.Name,
					})
					if err != nil {
						return err
					}
					pr := resp.GetPodResources()
					gomega.Expect(pr).NotTo(gomega.BeNil())
					gomega.Expect(pr.GetMemory()).To(gomega.BeEmpty())
					cr := findContainerResourcesByName(pr.GetContainers(), "gu-ctr")
					gomega.Expect(cr).NotTo(gomega.BeNil())
					gomega.Expect(cr.GetMemory()).To(gomega.BeEmpty())
					return nil
				})
				framework.ExpectNoError(err)
			})
		})

		ginkgo.Context("with memoryManagerPolicy BestEffort", func() {
			ginkgo.BeforeEach(func(ctx context.Context) {
				updateWindowsKubeletConfigClearState(ctx, f, buildWindowsMemoryManagerKubeletConfig(oldCfg))
			})

			ginkgo.AfterEach(func(ctx context.Context) {
				deleteTrackedPods(ctx)
				updateWindowsKubeletConfigClearState(ctx, f, oldCfg)
			})

			ginkgo.It("should report logical NUMA allocatable memory from GetAllocatableResources", func(ctx context.Context) {
				var allocatableMem []*kubeletpodresourcesv1.ContainerMemory
				gomega.Eventually(ctx, func(ctx context.Context) ([]*kubeletpodresourcesv1.ContainerMemory, error) {
					err := withWindowsPodResourcesV1Client(ctx, func(cli kubeletpodresourcesv1.PodResourcesListerClient) error {
						resp, err := cli.GetAllocatableResources(ctx, &kubeletpodresourcesv1.AllocatableResourcesRequest{})
						if err != nil {
							return err
						}
						allocatableMem = resp.GetMemory()
						return nil
					})
					return allocatableMem, err
				}, 1*time.Minute, 5*time.Second).ShouldNot(gomega.BeEmpty())

				for _, mem := range allocatableMem {
					gomega.Expect(mem.GetMemoryType()).To(gomega.Equal(string(v1.ResourceMemory)))
					gomega.Expect(mem.GetSize()).To(gomega.BeNumerically(">", 0))
					gomega.Expect(mem.GetTopology()).NotTo(gomega.BeNil())
					gomega.Expect(mem.GetTopology().GetNodes()).To(gomega.HaveLen(1))
					gomega.Expect(mem.GetTopology().GetNodes()[0]).NotTo(gomega.BeNil())
				}
			})

			ginkgo.It("should report ContainerMemory for guaranteed containers and empty memory for burstable containers in List and Get", func(ctx context.Context) {
				skipIfAllocatableCPUsLessThan(getLocalNode(ctx, f), 1)

				const expectedMemoryBytes = int64(128 * 1024 * 1024)
				guPod := createTrackedPodSync(ctx, makeGuaranteedMemoryManagerPodWindows("podres-mem-gu", "1", "128Mi"))
				buPod := createTrackedPodSync(ctx, makeWindowsCPUManagerPod("podres-mem-bu", []windowsCtnAttribute{
					{name: "bu-ctr", cpuRequest: "100m", cpuLimit: "300m"},
				}))

				verifyPodContainerMemory := func(pr *kubeletpodresourcesv1.PodResources, containerName string, expectAllocated bool) error {
					if pr == nil {
						return fmt.Errorf("pod resource entry is nil")
					}
					// Pod-level memory is not supported on Windows.
					if len(pr.GetMemory()) != 0 {
						return fmt.Errorf("expected empty pod-level memory on Windows for pod %s, got %v", pr.GetName(), pr.GetMemory())
					}
					cr := findContainerResourcesByName(pr.GetContainers(), containerName)
					if cr == nil {
						return fmt.Errorf("container %s not found in pod %s", containerName, pr.GetName())
					}
					if !expectAllocated {
						if len(cr.GetMemory()) != 0 {
							return fmt.Errorf("expected empty container memory for burstable container %s, got %v", containerName, cr.GetMemory())
						}
						return nil
					}
					if len(cr.GetMemory()) == 0 {
						return fmt.Errorf("expected non-empty container memory for guaranteed container %s", containerName)
					}
					var totalSize uint64
					for _, mem := range cr.GetMemory() {
						if mem.GetMemoryType() != string(v1.ResourceMemory) {
							return fmt.Errorf("unexpected memory type %q", mem.GetMemoryType())
						}
						if mem.GetTopology() == nil || len(mem.GetTopology().GetNodes()) == 0 {
							return fmt.Errorf("expected NUMA topology nodes for container %s memory", containerName)
						}
						totalSize += mem.GetSize()
					}
					expectedQty := resource.NewQuantity(expectedMemoryBytes, resource.BinarySI)
					if int64(totalSize) != expectedQty.Value() {
						return fmt.Errorf("container %s memory size = %d, want %d", containerName, totalSize, expectedQty.Value())
					}
					return nil
				}

				ginkgo.By("verifying List reports ContainerMemory for guaranteed container and empty for burstable")
				gomega.Eventually(ctx, func(ctx context.Context) error {
					return withWindowsPodResourcesV1Client(ctx, func(cli kubeletpodresourcesv1.PodResourcesListerClient) error {
						resp, err := cli.List(ctx, &kubeletpodresourcesv1.ListPodResourcesRequest{})
						if err != nil {
							return err
						}
						guPR := findPodResourcesByName(resp.GetPodResources(), f.Namespace.Name, guPod.Name)
						if err := verifyPodContainerMemory(guPR, "gu-ctr", true); err != nil {
							return err
						}
						buPR := findPodResourcesByName(resp.GetPodResources(), f.Namespace.Name, buPod.Name)
						return verifyPodContainerMemory(buPR, "bu-ctr", false)
					})
				}, 1*time.Minute, 5*time.Second).Should(gomega.Succeed())

				ginkgo.By("verifying Get reports ContainerMemory for guaranteed container and empty for burstable")
				err := withWindowsPodResourcesV1Client(ctx, func(cli kubeletpodresourcesv1.PodResourcesListerClient) error {
					guResp, err := cli.Get(ctx, &kubeletpodresourcesv1.GetPodResourcesRequest{
						PodNamespace: f.Namespace.Name,
						PodName:      guPod.Name,
					})
					if err != nil {
						return err
					}
					if err := verifyPodContainerMemory(guResp.GetPodResources(), "gu-ctr", true); err != nil {
						return err
					}
					buResp, err := cli.Get(ctx, &kubeletpodresourcesv1.GetPodResourcesRequest{
						PodNamespace: f.Namespace.Name,
						PodName:      buPod.Name,
					})
					if err != nil {
						return err
					}
					return verifyPodContainerMemory(buResp.GetPodResources(), "bu-ctr", false)
				})
				framework.ExpectNoError(err)
			})
		})
	})
})
