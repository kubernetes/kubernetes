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
	"net"
	"os"
	"path/filepath"
	"slices"
	"time"

	"github.com/onsi/ginkgo/v2"
	"github.com/onsi/gomega"

	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/klog/v2"
	kubeletdevicepluginv1beta1 "k8s.io/kubelet/pkg/apis/deviceplugin/v1beta1"
	kubeletpodresourcesv1 "k8s.io/kubelet/pkg/apis/podresources/v1"
	"k8s.io/kubernetes/pkg/kubelet/apis/podresources"
	devicepluginv1beta1 "k8s.io/kubernetes/pkg/kubelet/cm/devicemanager/plugin/v1beta1"
	"k8s.io/kubernetes/pkg/kubelet/kubeletconfig"
	"k8s.io/kubernetes/pkg/kubelet/util"
	"k8s.io/kubernetes/test/e2e/feature"
	"k8s.io/kubernetes/test/e2e/framework"
	e2epod "k8s.io/kubernetes/test/e2e/framework/pod"
	"k8s.io/kubernetes/test/e2e_node_windows/services"
	admissionapi "k8s.io/pod-security-admission/api"
)

const (
	defaultWindowsPodResourcesTimeout  = 10 * time.Second
	defaultWindowsPodResourcesMaxSize  = 1024 * 1024 * 16
	podResourcesDevicePluginResource   = "example.com/windows-podresources-e2e"
	podResourcesDevicePluginSocketName = "e2e-podresources-device-plugin.sock"
)

var _ = SIGWindowsDescribe(feature.PodResourcesAPI, feature.Windows, framework.WithSerial(), func() {
	f := framework.NewDefaultFramework("podresources-windows")
	f.NamespacePodSecurityLevel = admissionapi.LevelPrivileged

	ginkgo.It("should report device plugin devices in GetAllocatableResources and pod allocation endpoints", func(ctx context.Context) {
		logger := klog.FromContext(ctx)

		systemDrive := os.Getenv("SYSTEMDRIVE")
		kubeletSocket := systemDrive + kubeletdevicepluginv1beta1.KubeletSocketWindows
		// After a restart, kubelet cleans up stale plugin sockets before it starts listening.
		gomega.Eventually(ctx, func(ctx context.Context) error {
			conn, err := (&net.Dialer{Timeout: time.Second}).DialContext(ctx, "unix", kubeletSocket)
			if err != nil {
				return err
			}
			return conn.Close()
		}, 30*time.Second, 1*time.Second).Should(gomega.Succeed(), "kubelet device plugin socket %q should accept connections", kubeletSocket)

		endpoint, err := util.LocalEndpoint(filepath.Join(services.KubeletRootDirectory, kubeletconfig.DefaultKubeletPodResourcesDirName), podresources.Socket)
		framework.ExpectNoError(err, "failed to resolve podresources endpoint")

		cli, conn, err := podresources.GetV1Client(ctx, endpoint, defaultWindowsPodResourcesTimeout, defaultWindowsPodResourcesMaxSize)
		framework.ExpectNoError(err, "failed to connect to podresources endpoint %q", endpoint)
		ginkgo.DeferCleanup(func() {
			framework.ExpectNoError(conn.Close(), "failed to close podresources client connection")
		})

		pluginSocket := filepath.Join(filepath.Dir(kubeletSocket), podResourcesDevicePluginSocketName)
		expectedDeviceIDs := []string{"win-dev-0", "win-dev-1"}
		devs := []*kubeletdevicepluginv1beta1.Device{
			{ID: expectedDeviceIDs[0], Health: kubeletdevicepluginv1beta1.Healthy},
			{ID: expectedDeviceIDs[1], Health: kubeletdevicepluginv1beta1.Healthy},
		}

		stub := devicepluginv1beta1.NewDevicePluginStub(logger, devs, pluginSocket, podResourcesDevicePluginResource, false, false)
		stub.SetAllocFunc(func(r *kubeletdevicepluginv1beta1.AllocateRequest, _ map[string]*kubeletdevicepluginv1beta1.Device) (*kubeletdevicepluginv1beta1.AllocateResponse, error) {
			responses := make([]*kubeletdevicepluginv1beta1.ContainerAllocateResponse, len(r.GetContainerRequests()))
			for i := range responses {
				responses[i] = &kubeletdevicepluginv1beta1.ContainerAllocateResponse{}
			}
			return &kubeletdevicepluginv1beta1.AllocateResponse{ContainerResponses: responses}, nil
		})
		ginkgo.DeferCleanup(func() {
			if err := os.Remove(pluginSocket); err != nil && !os.IsNotExist(err) {
				framework.Logf("failed to remove device plugin socket %q: %v", pluginSocket, err)
			}
		})
		framework.ExpectNoError(stub.Start(ctx), "failed to start Windows device plugin stub")
		ginkgo.DeferCleanup(func(ctx context.Context) {
			framework.ExpectNoError(stub.Stop(klog.FromContext(ctx)), "failed to stop Windows device plugin stub")
			gomega.Eventually(ctx, func(ctx context.Context) ([]string, error) {
				resp, err := cli.GetAllocatableResources(ctx, &kubeletpodresourcesv1.AllocatableResourcesRequest{})
				if err != nil {
					return nil, err
				}
				return collectResourceDeviceIDs(resp.GetDevices(), podResourcesDevicePluginResource), nil
			}, 30*time.Second, 2*time.Second).Should(gomega.BeEmpty(),
				"GetAllocatableResources should stop reporting %q after plugin disconnect", podResourcesDevicePluginResource)
			if !framework.TestContext.StandaloneMode {
				gomega.Eventually(ctx, func(ctx context.Context) (int64, error) {
					node, err := f.ClientSet.CoreV1().Nodes().Get(ctx, framework.TestContext.NodeName, metav1.GetOptions{})
					if err != nil {
						return 0, err
					}
					qty, ok := node.Status.Allocatable[v1.ResourceName(podResourcesDevicePluginResource)]
					if !ok {
						return 0, nil
					}
					return qty.Value(), nil
				}, 30*time.Second, 2*time.Second).Should(gomega.BeZero(),
					"node Status.Allocatable should withdraw %q after plugin disconnect", podResourcesDevicePluginResource)
			}
		})

		framework.ExpectNoError(stub.Register(ctx, kubeletSocket, podResourcesDevicePluginResource, ""), "failed to register Windows device plugin stub")

		ginkgo.By("verifying GetAllocatableResources reports the registered Windows device plugin devices")
		gomega.Eventually(ctx, func(ctx context.Context) ([]string, error) {
			resp, err := cli.GetAllocatableResources(ctx, &kubeletpodresourcesv1.AllocatableResourcesRequest{})
			if err != nil {
				return nil, err
			}
			return collectResourceDeviceIDs(resp.GetDevices(), podResourcesDevicePluginResource), nil
		}, 1*time.Minute, 2*time.Second).Should(gomega.ConsistOf(expectedDeviceIDs),
			"GetAllocatableResources should report all healthy devices registered for %q", podResourcesDevicePluginResource)

		if framework.TestContext.StandaloneMode {
			return
		}

		ginkgo.By("waiting for the node status to advertise the registered device resource")
		gomega.Eventually(ctx, func(ctx context.Context) (resource.Quantity, error) {
			node, err := f.ClientSet.CoreV1().Nodes().Get(ctx, framework.TestContext.NodeName, metav1.GetOptions{})
			if err != nil {
				return resource.Quantity{}, err
			}
			return node.Status.Allocatable[v1.ResourceName(podResourcesDevicePluginResource)], nil
		}, 1*time.Minute, 2*time.Second).Should(gomega.Equal(resource.MustParse("2")),
			"node Status.Allocatable should advertise 2 units of %q", podResourcesDevicePluginResource)

		ginkgo.By("creating a Windows pod requesting a device from the registered plugin")
		pod := &v1.Pod{
			ObjectMeta: metav1.ObjectMeta{Name: "podresources-win-dev-pod"},
			Spec: v1.PodSpec{
				RestartPolicy: v1.RestartPolicyNever,
				NodeSelector:  map[string]string{"kubernetes.io/os": "windows"},
				Containers: []v1.Container{
					{
						Name:  "dev-ctr",
						Image: busyboxImage,
						Command: []string{
							"powershell.exe", "-Command", "Start-Sleep -Seconds 300",
						},
						Resources: v1.ResourceRequirements{
							Requests: v1.ResourceList{
								v1.ResourceMemory: resource.MustParse("128Mi"),
								v1.ResourceName(podResourcesDevicePluginResource): resource.MustParse("1"),
							},
							Limits: v1.ResourceList{
								v1.ResourceMemory: resource.MustParse("128Mi"),
								v1.ResourceName(podResourcesDevicePluginResource): resource.MustParse("1"),
							},
						},
					},
				},
			},
		}

		createdPod := e2epod.NewPodClient(f).Create(ctx, pod)
		ginkgo.DeferCleanup(func(ctx context.Context) {
			e2epod.NewPodClient(f).DeleteSync(ctx, createdPod.Name, metav1.DeleteOptions{}, f.Timeouts.PodDelete)
		})
		framework.ExpectNoError(e2epod.WaitTimeoutForPodReadyInNamespace(ctx, f.ClientSet, createdPod.Name, f.Namespace.Name, framework.PodStartTimeout),
			"pod %s/%s failed to become ready", f.Namespace.Name, createdPod.Name)
		createdPod, err = e2epod.NewPodClient(f).Get(ctx, createdPod.Name, metav1.GetOptions{})
		framework.ExpectNoError(err, "failed to get running pod %s/%s", f.Namespace.Name, createdPod.Name)

		ginkgo.By("verifying Get and List report the allocated device and GetAllocatableResources still reports all devices")
		gomega.Eventually(ctx, func(ctx context.Context) error {
			getResp, err := cli.Get(ctx, &kubeletpodresourcesv1.GetPodResourcesRequest{
				PodName:      createdPod.Name,
				PodNamespace: f.Namespace.Name,
			})
			if err != nil {
				return fmt.Errorf("Get(%s/%s): %w", f.Namespace.Name, createdPod.Name, err)
			}
			gotIDs := collectPodContainerDeviceIDs(getResp.GetPodResources(), "dev-ctr", podResourcesDevicePluginResource)
			if len(gotIDs) != 1 || !slices.Contains(expectedDeviceIDs, gotIDs[0]) {
				return fmt.Errorf("expected Get to return 1 device from %v, got %v", expectedDeviceIDs, gotIDs)
			}

			listResp, err := cli.List(ctx, &kubeletpodresourcesv1.ListPodResourcesRequest{})
			if err != nil {
				return fmt.Errorf("List(): %w", err)
			}
			var foundPod *kubeletpodresourcesv1.PodResources
			for _, pr := range listResp.GetPodResources() {
				if pr.GetNamespace() == f.Namespace.Name && pr.GetName() == createdPod.Name {
					foundPod = pr
					break
				}
			}
			if foundPod == nil {
				return fmt.Errorf("pod %s/%s not returned by List()", f.Namespace.Name, createdPod.Name)
			}
			listIDs := collectPodContainerDeviceIDs(foundPod, "dev-ctr", podResourcesDevicePluginResource)
			if !slices.Equal(gotIDs, listIDs) {
				return fmt.Errorf("List device IDs %v do not match Get device IDs %v", listIDs, gotIDs)
			}

			allocResp, err := cli.GetAllocatableResources(ctx, &kubeletpodresourcesv1.AllocatableResourcesRequest{})
			if err != nil {
				return fmt.Errorf("GetAllocatableResources(): %w", err)
			}
			allocIDs := collectResourceDeviceIDs(allocResp.GetDevices(), podResourcesDevicePluginResource)
			if len(allocIDs) != len(expectedDeviceIDs) {
				return fmt.Errorf("expected %d allocatable devices, got %v", len(expectedDeviceIDs), allocIDs)
			}
			return nil
		}, 1*time.Minute, 2*time.Second).Should(gomega.Succeed())
	})
})

func collectResourceDeviceIDs(devices []*kubeletpodresourcesv1.ContainerDevices, resourceName string) []string {
	var ids []string
	for _, dev := range devices {
		if dev.GetResourceName() == resourceName {
			ids = append(ids, dev.GetDeviceIds()...)
		}
	}
	return ids
}

func collectPodContainerDeviceIDs(pr *kubeletpodresourcesv1.PodResources, containerName, resourceName string) []string {
	if pr == nil {
		return nil
	}
	for _, ctr := range pr.GetContainers() {
		if ctr.GetName() == containerName {
			return collectResourceDeviceIDs(ctr.GetDevices(), resourceName)
		}
	}
	return nil
}
