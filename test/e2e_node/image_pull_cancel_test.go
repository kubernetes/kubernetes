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
	"fmt"
	"slices"
	"time"

	"github.com/onsi/ginkgo/v2"
	"github.com/onsi/gomega"

	v1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	clientset "k8s.io/client-go/kubernetes"
	internalapi "k8s.io/cri-api/pkg/apis"
	runtimeapi "k8s.io/cri-api/pkg/apis/runtime/v1"
	"k8s.io/ktesting/format"
	kubeletconfig "k8s.io/kubernetes/pkg/kubelet/apis/config"
	kubeletevents "k8s.io/kubernetes/pkg/kubelet/events"
	"k8s.io/kubernetes/test/e2e/framework"
	e2epod "k8s.io/kubernetes/test/e2e/framework/pod"
	imageutils "k8s.io/kubernetes/test/utils/image"
	admissionapi "k8s.io/pod-security-admission/api"
	"k8s.io/utils/ptr"
)

var _ = SIGDescribe("Allow cancel pull image", framework.WithSerial(), func() {
	f := framework.NewDefaultFramework("pull-image-test")
	f.NamespacePodSecurityLevel = admissionapi.LevelPrivileged
	var is internalapi.ImageManagerService

	ginkgo.BeforeEach(func(ctx context.Context) {
		var err error
		_, is, err = getCRIClient(ctx)
		framework.ExpectNoError(err)
	})

	ginkgo.Context("with parallel image pull", func() {
		// Configure kubelet to use parallel image pulls
		tempSetCurrentKubeletConfig(f, func(ctx context.Context, initialConfig *kubeletconfig.KubeletConfiguration) {
			initialConfig.SerializeImagePulls = false
			initialConfig.MaxParallelImagePulls = ptr.To[int32](5)
		})

		ginkgo.It("Should not pull image after pod deletion with parallel pull", func(ctx context.Context) {
			// Get a test image
			image := imageutils.GetE2EImage(imageutils.Agnhost)

			// 1. Remove the image before creating the pod
			ginkgo.By("Removing the image before creating the pod")
			err := removeImageWithCRI(context.Background(), is, image)
			framework.ExpectNoError(err)
			// Ensure the image is available after the test. Registered before any
			// assertion so it also runs when the test fails midway.
			ginkgo.DeferCleanup(func() error {
				ginkgo.By("Pulling the image back after test")
				return pullImageWithCRI(context.Background(), is, image)
			})

			// Verify image is removed
			exists, err := isImageExistWithCRI(context.Background(), is, image)
			framework.ExpectNoError(err)
			gomega.Expect(exists).To(gomega.BeFalseBecause("Image should not exist before test"))

			// 2. Create a pod with the image
			ginkgo.By("Creating a pod with the image")
			testpod := &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					Name:      "image-pull-deletion-parallel-test",
					Namespace: f.Namespace.Name,
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{{
						Name:            "test-container",
						Image:           image,
						ImagePullPolicy: v1.PullAlways,
					}},
					RestartPolicy: v1.RestartPolicyNever,
				},
			}

			pod := e2epod.NewPodClient(f).Create(context.Background(), testpod)

			// 3. Waiting for the pod to be scheduled
			ginkgo.By("Waiting for the pod to be scheduled so that kubelet owns it")
			err = waitForPodConditionWithShortPoll(ctx, f.ClientSet, pod.Namespace, pod.Name, "pod is scheduled", time.Minute, func(pod *v1.Pod) (bool, error) {
				return pod.Spec.NodeName != "", nil
			})
			framework.ExpectNoError(err, "Failed to await for the pod to be scheduled: %q", pod.Name)

			// 4. Wait for the "Pulling" event and then delete the pod
			ginkgo.By("Waiting for the 'Pulling' event")
			gomega.Eventually(ctx, func(ctx context.Context) string {
				pullingEvent, err := getImagePullAttempts(ctx, f, pod.Name)
				framework.ExpectNoError(err)
				return pullingEvent.Reason
			}).WithTimeout(time.Minute).WithPolling(time.Millisecond * 10).Should(gomega.Equal(kubeletevents.PullingImage))

			err = e2epod.NewPodClient(f).Delete(ctx, testpod.Name, *metav1.NewDeleteOptions(0))
			framework.ExpectNoError(err)

			// 5. Wait for 10 seconds and check if the image is pulled
			ginkgo.By("Waiting for 10 seconds")
			time.Sleep(10 * time.Second)

			ginkgo.By("Checking if the image is pulled")
			exists, err = isImageExistWithCRI(context.Background(), is, image)
			framework.ExpectNoError(err)

			// With parallel pull, the image might still be pulled even after pod deletion
			// If image is pulled, test should fail
			gomega.Expect(exists).To(gomega.BeFalseBecause("Image should not be pulled after pod deletion with parallel pull"))
		})

		ginkgo.It("canceling one of the concurrent image pulls should not affect the others", func(ctx context.Context) {
			// Get a test image
			image := imageutils.GetE2EImage(imageutils.Agnhost)

			// 1. Remove the image before creating the pod
			ginkgo.By("Removing the image before creating the pod")
			err := removeImageWithCRI(context.Background(), is, image)
			framework.ExpectNoError(err)
			// Ensure the image is available after the test. Registered before any
			// assertion so it also runs when the test fails midway.
			ginkgo.DeferCleanup(func() error {
				ginkgo.By("Pulling the image back after test")
				return pullImageWithCRI(context.Background(), is, image)
			})

			// Verify image is removed
			exists, err := isImageExistWithCRI(context.Background(), is, image)
			framework.ExpectNoError(err)
			gomega.Expect(exists).To(gomega.BeFalseBecause("Image should not exist before test"))

			// 2. Create three pods with the same image concurrently
			ginkgo.By("Creating three pods with the same image concurrently")
			var pods []*v1.Pod
			for i := range 3 {
				pod := e2epod.NewPodClient(f).Create(ctx, &v1.Pod{
					ObjectMeta: metav1.ObjectMeta{
						Name:      fmt.Sprintf("image-pull-cancel-%d", i),
						Namespace: f.Namespace.Name,
					},
					Spec: v1.PodSpec{
						Containers: []v1.Container{{
							Name:            "test-container",
							Image:           image,
							ImagePullPolicy: v1.PullAlways,
						}},
						RestartPolicy: v1.RestartPolicyNever,
					},
				})
				pods = append(pods, pod)
			}

			// 3. Wait for all pods to be scheduled
			ginkgo.By("Waiting for all pods to be scheduled")
			for _, pod := range pods {
				err = waitForPodConditionWithShortPoll(ctx, f.ClientSet, pod.Namespace, pod.Name, "pod is scheduled", time.Minute, func(pod *v1.Pod) (bool, error) {
					return pod.Spec.NodeName != "", nil
				})
				framework.ExpectNoError(err, "Failed to await for the pod to be scheduled: %q", pod.Name)
			}

			// 4. Wait for the "Pulling" event and then delete the pod
			ginkgo.By("Waiting for the 'Pulling' event")
			gomega.Eventually(ctx, func(ctx context.Context) string {
				pullingEvent, err := getImagePullAttempts(ctx, f, pods[0].Name)
				framework.ExpectNoError(err)
				return pullingEvent.Reason
			}).WithTimeout(time.Minute).WithPolling(time.Millisecond * 10).Should(gomega.Equal(kubeletevents.PullingImage))
			ginkgo.By("Deleting the first pod")

			err = e2epod.NewPodClient(f).Delete(ctx, pods[0].Name, *metav1.NewDeleteOptions(0))
			framework.ExpectNoError(err)

			// 5. Wait for 10 seconds and check if the other pods are running
			ginkgo.By("Waiting for 10 seconds and checking other pods")
			time.Sleep(10 * time.Second)

			// Check the remaining pods
			for i := 1; i < len(pods); i++ {
				pod := pods[i]
				ginkgo.By(fmt.Sprintf("Waiting for pod %s to be running", pod.Name))
				err := e2epod.WaitForPodRunningInNamespace(ctx, f.ClientSet, pod)
				framework.ExpectNoError(err, "Pod %s should be running", pod.Name)
			}
		})
	})

	ginkgo.Context("with serialized image pull", func() {
		// Configure kubelet to use serialized image pulls
		tempSetCurrentKubeletConfig(f, func(ctx context.Context, initialConfig *kubeletconfig.KubeletConfiguration) {
			initialConfig.SerializeImagePulls = true
			initialConfig.MaxParallelImagePulls = ptr.To[int32](1)
		})
		ginkgo.It("Should not pull image after pod deletion with serialized pull", func(ctx context.Context) {
			// Get a test image
			image := imageutils.GetE2EImage(imageutils.Agnhost)

			// 1. Remove the image before creating the pod
			ginkgo.By("Removing the image before creating the pod")
			err := removeImageWithCRI(context.Background(), is, image)
			framework.ExpectNoError(err)
			// Ensure the image is available after the test. Registered before any
			// assertion so it also runs when the test fails midway.
			ginkgo.DeferCleanup(func() error {
				ginkgo.By("Pulling the image back after test")
				return pullImageWithCRI(context.Background(), is, image)
			})

			// Verify image is removed
			exists, err := isImageExistWithCRI(context.Background(), is, image)
			framework.ExpectNoError(err)
			gomega.Expect(exists).To(gomega.BeFalseBecause("Image should not exist before test"))

			// 2. Create a pod with the image
			ginkgo.By("Creating a pod with the image")
			testpod := &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					Name:      "image-pull-deletion-serial-test",
					Namespace: f.Namespace.Name,
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{{
						Name:            "test-container",
						Image:           image,
						ImagePullPolicy: v1.PullAlways,
					}},
					RestartPolicy: v1.RestartPolicyNever,
				},
			}

			pod := e2epod.NewPodClient(f).Create(context.Background(), testpod)

			// 3. Waiting for the pod to be scheduled
			ginkgo.By("Waiting for the pod to be scheduled so that kubelet owns it")
			err = waitForPodConditionWithShortPoll(ctx, f.ClientSet, pod.Namespace, pod.Name, "pod is scheduled", time.Minute, func(pod *v1.Pod) (bool, error) {
				return pod.Spec.NodeName != "", nil
			})
			framework.ExpectNoError(err, "Failed to await for the pod to be scheduled: %q", pod.Name)

			// 4. Wait for the "Pulling" event and then delete the pod
			ginkgo.By("Waiting for the 'Pulling' event")
			gomega.Eventually(ctx, func(ctx context.Context) string {
				pullingEvent, err := getImagePullAttempts(ctx, f, pod.Name)
				framework.ExpectNoError(err)
				return pullingEvent.Reason
			}).WithTimeout(time.Minute).WithPolling(time.Millisecond * 10).Should(gomega.Equal(kubeletevents.PullingImage))

			ginkgo.By("Deleting the pod")
			err = e2epod.NewPodClient(f).Delete(context.Background(), pod.Name, *metav1.NewDeleteOptions(0))
			framework.ExpectNoError(err)

			// 5. Wait for 10 seconds and check if the image is pulled
			ginkgo.By("Waiting for 10 seconds")
			time.Sleep(10 * time.Second)

			ginkgo.By("Checking if the image is pulled")
			exists, err = isImageExistWithCRI(context.Background(), is, image)
			framework.ExpectNoError(err)

			// With serialized pull, the image should be pulled after pod deletion
			gomega.Expect(exists).To(gomega.BeFalseBecause("Image should not be pulled after pod deletion with serialized pull"))
		})
	})
})

// waitForPodConditionWithShortPoll waits for a pod to match the specified condition.
// Compared to the generic WaitForPodCondition, it uses a shorter polling interval for faster response.
func waitForPodConditionWithShortPoll(ctx context.Context, c clientset.Interface, ns, podName, conditionDesc string, timeout time.Duration, condition podCondition) error {
	return framework.Gomega().
		Eventually(ctx, framework.RetryNotFound(framework.GetObject(c.CoreV1().Pods(ns).Get, podName, metav1.GetOptions{}))).
		WithTimeout(timeout).
		WithPolling(time.Millisecond * 50).
		Should(framework.MakeMatcher(func(pod *v1.Pod) (func() string, error) {
			done, err := condition(pod)
			if err != nil {
				return nil, err
			}
			if done {
				return nil, nil
			}
			return func() string {
				return fmt.Sprintf("expected pod to be %s, got instead:\n%s", conditionDesc, format.Object(pod, 1))
			}, nil
		}))
}

// isImageExistWithCRI checks if the image exists using CRI client
// Returns true if the image exists, false otherwise
func isImageExistWithCRI(ctx context.Context, is internalapi.ImageManagerService, image string) (bool, error) {
	// List all images using CRI client
	resp, err := is.ListImages(ctx, &runtimeapi.ImageFilter{})
	if err != nil {
		return false, fmt.Errorf("failed to list images: %w", err)
	}

	// Check if the image exists in the list
	for _, img := range resp {
		if slices.Contains(img.RepoTags, image) {
			return true, nil
		}
	}
	return false, nil
}

// removeImageWithCRI removes the specified image using CRI client
// If the image doesn't exist, it returns nil
func removeImageWithCRI(ctx context.Context, is internalapi.ImageManagerService, image string) error {
	// First check if the image exists
	exists, err := isImageExistWithCRI(ctx, is, image)
	if err != nil {
		return err
	}
	if !exists {
		return nil // Image already doesn't exist
	}

	// Remove the image using CRI client
	err = is.RemoveImage(ctx, &runtimeapi.ImageSpec{Image: image})
	if err != nil {
		return fmt.Errorf("failed to remove image: %w", err)
	}
	return nil
}

// pullImageWithCRI pulls the specified image using CRI client
func pullImageWithCRI(ctx context.Context, is internalapi.ImageManagerService, image string) error {
	// Pull the image using CRI client
	_, err := is.PullImage(ctx, &runtimeapi.ImageSpec{Image: image}, nil, nil)
	if err != nil {
		return fmt.Errorf("failed to pull image: %w", err)
	}
	return nil
}
