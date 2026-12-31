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
	"k8s.io/apimachinery/pkg/util/sets"
	statsapi "k8s.io/kubelet/pkg/apis/stats/v1alpha1"
	"k8s.io/kubernetes/test/e2e/feature"
	"k8s.io/kubernetes/test/e2e/framework"
	e2ekubelet "k8s.io/kubernetes/test/e2e/framework/kubelet"
	e2epod "k8s.io/kubernetes/test/e2e/framework/pod"
	admissionapi "k8s.io/pod-security-admission/api"
)

var _ = SIGWindowsDescribe("Summary API", feature.Windows, func() {
	f := framework.NewDefaultFramework("summary-windows")
	f.NamespacePodSecurityLevel = admissionapi.LevelBaseline
	addAfterEachForCleaningUpPods(f)

	ginkgo.It("should report deduplicated pod network interface stats", func(ctx context.Context) {
		pod := &v1.Pod{
			ObjectMeta: metav1.ObjectMeta{
				Name: "summary-net-stats-pod",
			},
			Spec: v1.PodSpec{
				RestartPolicy: v1.RestartPolicyNever,
				NodeSelector:  map[string]string{"kubernetes.io/os": "windows"},
				Containers: []v1.Container{
					{
						Name:    "test-container",
						Image:   busyboxImage,
						Command: []string{"powershell.exe", "-Command", "Start-Sleep -Seconds 600"},
						Resources: v1.ResourceRequirements{
							Requests: v1.ResourceList{
								v1.ResourceMemory: resource.MustParse("128Mi"),
							},
							Limits: v1.ResourceList{
								v1.ResourceMemory: resource.MustParse("128Mi"),
							},
						},
					},
				},
			},
		}

		ginkgo.By("creating a Windows pod")
		pod = e2epod.NewPodClient(f).CreateSync(ctx, pod)

		ginkgo.By("verifying /stats/summary reports pod network stats with unique interfaces")
		gomega.Eventually(ctx, func(ctx context.Context) error {
			summary, err := e2ekubelet.GetStatsSummary(ctx, f.ClientSet, framework.TestContext.NodeName)
			if err != nil {
				return fmt.Errorf("get summary stats: %w", err)
			}

			var podStats *statsapi.PodStats
			for i := range summary.Pods {
				if summary.Pods[i].PodRef.Namespace == f.Namespace.Name && summary.Pods[i].PodRef.Name == pod.Name {
					podStats = &summary.Pods[i]
					break
				}
			}
			if podStats == nil {
				return fmt.Errorf("pod %s/%s not yet present in /stats/summary", f.Namespace.Name, pod.Name)
			}
			if podStats.Network == nil {
				return fmt.Errorf("pod %s/%s network stats are nil", f.Namespace.Name, pod.Name)
			}
			if podStats.Network.InterfaceStats.Name == "" {
				return fmt.Errorf("pod %s/%s default interface name is empty", f.Namespace.Name, pod.Name)
			}
			if podStats.Network.RxBytes == nil || podStats.Network.TxBytes == nil {
				return fmt.Errorf("pod %s/%s default interface rx/tx bytes are nil", f.Namespace.Name, pod.Name)
			}
			if len(podStats.Network.Interfaces) == 0 {
				return fmt.Errorf("pod %s/%s network interfaces list is empty", f.Namespace.Name, pod.Name)
			}

			seen := sets.New[string]()
			foundDefault := false
			for _, iface := range podStats.Network.Interfaces {
				if iface.Name == "" {
					return fmt.Errorf("pod %s/%s has an interface with empty name", f.Namespace.Name, pod.Name)
				}
				if seen.Has(iface.Name) {
					return fmt.Errorf("pod %s/%s has duplicate interface %q in %+v", f.Namespace.Name, pod.Name, iface.Name, podStats.Network.Interfaces)
				}
				seen.Insert(iface.Name)
				if iface.RxBytes == nil || iface.TxBytes == nil {
					return fmt.Errorf("pod %s/%s interface %q has nil rx/tx bytes", f.Namespace.Name, pod.Name, iface.Name)
				}
				if iface.Name == podStats.Network.InterfaceStats.Name {
					foundDefault = true
				}
			}
			if !foundDefault {
				return fmt.Errorf("pod %s/%s default interface %q not found in Interfaces %+v", f.Namespace.Name, pod.Name, podStats.Network.InterfaceStats.Name, podStats.Network.Interfaces)
			}
			return nil
		}, 2*time.Minute, 5*time.Second).Should(gomega.Succeed())
	})
})
