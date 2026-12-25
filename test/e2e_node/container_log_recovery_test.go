//go:build linux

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
	"os"
	"path/filepath"

	"github.com/onsi/ginkgo/v2"
	"github.com/onsi/gomega"

	v1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	runtimeapi "k8s.io/cri-api/pkg/apis/runtime/v1"
	"k8s.io/klog/v2"
	kubelettypes "k8s.io/kubelet/pkg/types"
	kubecontainer "k8s.io/kubernetes/pkg/kubelet/container"
	"k8s.io/kubernetes/test/e2e/framework"
	e2epod "k8s.io/kubernetes/test/e2e/framework/pod"
	admissionapi "k8s.io/pod-security-admission/api"
)

var _ = SIGDescribe("ContainerLogRecovery", framework.WithSerial(), framework.WithDisruptive(), func() {
	f := framework.NewDefaultFramework("container-log-recovery")
	f.NamespacePodSecurityLevel = admissionapi.LevelBaseline

	ginkgo.It("should prune older orphaned logs when restarting a container after runtime state is lost", func(ctx context.Context) {
		const containerName = "log-writer"
		const logMessage = "container is running"
		podClient := e2epod.NewPodClient(f)
		pod := podClient.CreateSync(ctx, &v1.Pod{
			ObjectMeta: metav1.ObjectMeta{Name: "log-recovery"},
			Spec: v1.PodSpec{
				RestartPolicy: v1.RestartPolicyAlways,
				Containers: []v1.Container{{
					Name:    containerName,
					Image:   busyboxImage,
					Command: []string{"sh", "-c", "echo '" + logMessage + "'; exec sleep 3600"},
				}},
			},
		})
		ginkgo.DeferCleanup(podClient.DeleteSync, pod.Name, metav1.DeleteOptions{}, f.Timeouts.PodDelete)

		waitForAttempt := func(restartCount int32) {
			ginkgo.GinkgoHelper()
			gomega.Eventually(ctx, func(g gomega.Gomega, ctx context.Context) {
				current, err := podClient.Get(ctx, pod.Name, metav1.GetOptions{})
				g.Expect(err).To(gomega.Succeed())
				g.Expect(current.Status.ContainerStatuses).To(gomega.HaveLen(1))
				container := current.Status.ContainerStatuses[0]
				g.Expect(container.State.Running).NotTo(gomega.BeNil())
				g.Expect(container.RestartCount).To(gomega.Equal(restartCount))
			}, f.Timeouts.PodStart, f.Timeouts.Poll).Should(gomega.Succeed())
			gomega.Eventually(ctx, func(ctx context.Context) (string, error) {
				return e2epod.GetPodLogs(ctx, f.ClientSet, pod.Namespace, pod.Name, containerName)
			}, f.Timeouts.PodStart, f.Timeouts.Poll).Should(gomega.ContainSubstring(logMessage))
		}

		gomega.Expect(pod.Status.ContainerStatuses).To(gomega.HaveLen(1))
		initialID := pod.Status.ContainerStatuses[0].ContainerID
		runtimeService, _, err := getCRIClient(ctx)
		framework.ExpectNoError(err, "connect to the container runtime")
		containerID := kubecontainer.ParseContainerID(klog.FromContext(ctx), initialID).ID
		status, err := runtimeService.ContainerStatus(ctx, containerID, false)
		framework.ExpectNoError(err, "get the original container log path from CRI")
		logPath := status.GetStatus().GetLogPath()
		gomega.Expect(logPath).To(gomega.HaveSuffix("/0.log"), "original container log path")
		logDir := filepath.Dir(logPath)

		ginkgo.By("Running two container attempts so both write logs")
		waitForAttempt(0)
		framework.ExpectNoError(runtimeService.StopContainer(ctx, containerID, 0), "stop the original container so kubelet restarts it")
		waitForAttempt(1)

		ginkgo.By("Removing the pod's container records while kubelet is stopped")
		withStoppedKubelet(ctx, f, false, func() {
			filter := &runtimeapi.ContainerFilter{
				LabelSelector: map[string]string{kubelettypes.KubernetesPodUIDLabel: string(pod.UID)},
			}
			containers, err := runtimeService.ListContainers(ctx, filter)
			framework.ExpectNoError(err, "list CRI containers for pod %s", pod.Name)
			for _, container := range containers {
				framework.ExpectNoError(runtimeService.StopContainer(ctx, container.Id, 0), "stop container %s", container.Id)
				framework.ExpectNoError(runtimeService.RemoveContainer(ctx, container.Id), "remove container %s from CRI", container.Id)
			}
			containers, err = runtimeService.ListContainers(ctx, filter)
			framework.ExpectNoError(err, "list remaining CRI containers for pod %s", pod.Name)
			gomega.Expect(containers).To(gomega.BeEmpty(), "the runtime should have no container records for pod %s", pod.Name)

			for _, name := range []string{"0.log", "1.log"} {
				path := filepath.Join(logDir, name)
				data, err := os.ReadFile(path)
				framework.ExpectNoError(err, "read orphaned log %q", path)
				gomega.Expect(string(data)).To(gomega.ContainSubstring(logMessage), "orphaned log %q", path)
			}
		})

		ginkgo.By("Waiting for the container to restart using the attempt recovered from disk")
		waitForAttempt(2)

		ginkgo.By("Checking that kubelet keeps only the latest orphaned log and the current log")
		entries, err := os.ReadDir(logDir)
		framework.ExpectNoError(err, "read recovered container log directory %q", logDir)
		names := make([]string, 0, len(entries))
		for _, entry := range entries {
			names = append(names, entry.Name())
		}
		gomega.Expect(names).To(gomega.ConsistOf("1.log", "2.log"))
	})
})
