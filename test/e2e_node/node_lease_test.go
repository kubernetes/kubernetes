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
	"time"

	v1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/kubernetes/pkg/features"
	kubeletconfig "k8s.io/kubernetes/pkg/kubelet/apis/config"
	"k8s.io/kubernetes/test/e2e/framework"
	e2enode "k8s.io/kubernetes/test/e2e/framework/node"
	admissionapi "k8s.io/pod-security-admission/api"

	"github.com/onsi/ginkgo/v2"
	"github.com/onsi/gomega"
)

var _ = SIGDescribe("NodeLease", framework.WithSerial(), framework.WithDisruptive(), framework.WithFeatureGate(features.ExternalNodeLivenessDetection), func() {
	f := framework.NewDefaultFramework("node-lease")
	f.NamespacePodSecurityLevel = admissionapi.LevelBaseline

	// On a fresh node the kubelet can't create its Lease until the Node object exists, so make
	// sure the kubelet, still running with its original configuration, has published the Lease
	// before the inner Context changes the configuration. Outer BeforeEach nodes run before the
	// inner Context's tempSetCurrentKubeletConfig BeforeEach.
	ginkgo.BeforeEach(func(ctx context.Context) {
		waitForNodeLease(ctx, f, "the kubelet should publish the node Lease before its configuration is changed")
	})

	// Ginkgo runs AfterEach nodes from the innermost container outwards, so this runs after the
	// inner Context has restored the original kubelet configuration (enableNodeLease=true) and
	// restarted the kubelet. It verifies the kubelet creates the node Lease again, which is both
	// a positive control and ensures later serial tests see a node Lease.
	ginkgo.AfterEach(func(ctx context.Context) {
		waitForNodeLease(ctx, f, "node Lease should be recreated after restoring the kubelet configuration")
	})

	ginkgo.Context("when enableNodeLease is false in the kubelet configuration", func() {
		const (
			// A short lease duration gives a 2.5s renew interval, so a kubelet that wrongly kept
			// renewing its Lease would be caught well within observeWindow.
			leaseDurationSeconds = 10
			observeWindow        = 20 * time.Second
			// The default nodeStatusReportFrequency (5m) is longer than this test, so lower it
			// to make sure the kubelet posts periodic status heartbeats while the Lease is off.
			statusReportFrequency = 10 * time.Second
		)

		tempSetCurrentKubeletConfig(f, func(ctx context.Context, initialConfig *kubeletconfig.KubeletConfiguration) {
			if initialConfig.FeatureGates == nil {
				initialConfig.FeatureGates = make(map[string]bool)
			}
			initialConfig.FeatureGates[string(features.ExternalNodeLivenessDetection)] = true
			initialConfig.NodeLeaseDurationSeconds = leaseDurationSeconds
			initialConfig.EnableNodeLease = false
			initialConfig.NodeStatusReportFrequency = metav1.Duration{Duration: statusReportFrequency}
		})

		ginkgo.It("should neither renew nor create the node Lease, and keep updating node status", func(ctx context.Context) {
			nodeName := getNodeName(ctx, f)
			leaseClient := f.ClientSet.CoordinationV1().Leases(v1.NamespaceNodeLease)

			// The outer BeforeEach made sure the original kubelet published the Lease. It is owned
			// by the Node object and the kubelet never deletes it, so it survives the restart.
			ginkgo.By("getting the node Lease left by the previous kubelet run")
			lease, err := leaseClient.Get(ctx, nodeName, metav1.GetOptions{})
			framework.ExpectNoError(err, "node Lease from the previous kubelet run should exist")
			gomega.Expect(lease.Spec.RenewTime).NotTo(gomega.BeNil(), "node Lease from the previous kubelet run should have a renewTime")
			renewTime := lease.Spec.RenewTime.DeepCopy()
			framework.Logf("Existing node Lease %s/%s: renewTime=%v resourceVersion=%s", v1.NamespaceNodeLease, nodeName, renewTime, lease.ResourceVersion)

			ginkgo.By("verifying the kubelet does not renew the node Lease")
			gomega.Consistently(ctx, func(ctx context.Context) error {
				current, err := leaseClient.Get(ctx, nodeName, metav1.GetOptions{})
				if err != nil {
					return err
				}
				if !current.Spec.RenewTime.Equal(renewTime) {
					return fmt.Errorf("node Lease %s/%s was renewed: renewTime %v -> %v", v1.NamespaceNodeLease, nodeName, renewTime, current.Spec.RenewTime)
				}
				return nil
			}).WithTimeout(observeWindow).WithPolling(framework.Poll).Should(gomega.Succeed())

			// Record the heartbeat only after the first observation window: by now the kubelet's
			// unconditional startup status update has landed, so a newer heartbeat means the
			// kubelet posted node status again.
			node, err := f.ClientSet.CoreV1().Nodes().Get(ctx, nodeName, metav1.GetOptions{})
			framework.ExpectNoError(err)
			lastHeartbeat := e2enode.GetNodeHeartbeatTime(node)
			gomega.Expect(lastHeartbeat.IsZero()).To(gomega.BeFalseBecause("node %s should have a NodeReady heartbeat", nodeName))

			ginkgo.By("deleting the node Lease and verifying the kubelet does not recreate it")
			framework.ExpectNoError(leaseClient.Delete(ctx, nodeName, metav1.DeleteOptions{}))
			gomega.Consistently(ctx, func(ctx context.Context) error {
				_, err := leaseClient.Get(ctx, nodeName, metav1.GetOptions{})
				if apierrors.IsNotFound(err) {
					return nil
				}
				if err != nil {
					return err
				}
				return fmt.Errorf("node Lease %s/%s was recreated", v1.NamespaceNodeLease, nodeName)
			}).WithTimeout(observeWindow).WithPolling(framework.Poll).Should(gomega.Succeed())

			ginkgo.By("verifying the kubelet keeps updating node status")
			e2enode.WaitForNodeHeartbeatAfter(ctx, f.ClientSet, nodeName, lastHeartbeat, time.Minute)
		})
	})
})

// waitForNodeLease waits for the kubelet to publish the node Lease with a renewTime.
func waitForNodeLease(ctx context.Context, f *framework.Framework, msg string) {
	ginkgo.GinkgoHelper()
	nodeName := getNodeName(ctx, f)
	gomega.Eventually(ctx, func(ctx context.Context) error {
		lease, err := f.ClientSet.CoordinationV1().Leases(v1.NamespaceNodeLease).Get(ctx, nodeName, metav1.GetOptions{})
		if err != nil {
			return err
		}
		if lease.Spec.RenewTime == nil {
			return fmt.Errorf("node Lease %s/%s has no renewTime yet", v1.NamespaceNodeLease, nodeName)
		}
		return nil
	}).WithTimeout(time.Minute).WithPolling(framework.Poll).Should(gomega.Succeed(), msg)
}
