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
	"unsafe"

	"github.com/onsi/ginkgo/v2"
	"github.com/onsi/gomega"
	"golang.org/x/sys/windows"

	"k8s.io/kubernetes/pkg/cluster/ports"
	"k8s.io/kubernetes/test/e2e/feature"
	"k8s.io/kubernetes/test/e2e/framework"
	e2emetrics "k8s.io/kubernetes/test/e2e/framework/metrics"
	e2eskipper "k8s.io/kubernetes/test/e2e/framework/skipper"
)

var _ = SIGWindowsDescribe(feature.Windows, "Kubelet resource metrics", func() {
	ginkgo.It("should account for the CPU time consumed by the node across collections", func(ctx context.Context) {
		if windows.GetActiveProcessorCount(windows.ALL_PROCESSOR_GROUPS) > 64 {
			e2eskipper.Skipf("GetSystemTimes only covers the calling thread's processor group on hosts with more than 64 processors")
		}

		address := fmt.Sprintf("%s:%d", nodeNameOrIP(), ports.KubeletReadOnlyPort)
		readAfter := func(after time.Time) float64 {
			var seconds float64
			gomega.Eventually(ctx, func(g gomega.Gomega) {
				metrics, err := e2emetrics.GrabKubeletMetricsWithoutProxy(ctx, address, "/metrics/resource")
				g.Expect(err).NotTo(gomega.HaveOccurred())
				samples := metrics["node_cpu_usage_seconds_total"]
				g.Expect(samples).To(gomega.HaveLen(1))
				g.Expect(samples[0].Timestamp.Time()).To(gomega.BeTemporally(">", after))
				seconds = float64(samples[0].Value)
			}, time.Minute, time.Second).Should(gomega.Succeed())
			return seconds
		}

		// Bracket an independent Windows measurement with fresh kubelet samples.
		// The shorter inner window gives a lower bound even under varying load.
		first := readAfter(time.Now())
		start := systemBusySeconds()
		middle := readAfter(time.Now().Add(15 * time.Second))
		busy := systemBusySeconds() - start
		last := readAfter(time.Now())
		gomega.Expect(middle).To(gomega.BeNumerically(">=", first))
		gomega.Expect(last).To(gomega.BeNumerically(">=", middle))
		gomega.Expect(busy).To(gomega.BeNumerically(">", 0))
		// Allow for differences in PDH and kernel clock resolution, but not
		// accounting for just one second per ten-second collection.
		gomega.Expect(last-first).To(gomega.BeNumerically(">=", busy/2), "Windows recorded %.3f busy CPU seconds inside the kubelet interval", busy)
	})
})

func systemBusySeconds() float64 {
	getSystemTimes := windows.NewLazySystemDLL("kernel32.dll").NewProc("GetSystemTimes")
	var idle, kernel, user uint64
	ok, _, err := getSystemTimes.Call(uintptr(unsafe.Pointer(&idle)), uintptr(unsafe.Pointer(&kernel)), uintptr(unsafe.Pointer(&user)))
	if ok == 0 {
		framework.Failf("GetSystemTimes failed: %v", err)
	}
	// Kernel time includes idle time. All three values are in 100 ns ticks.
	return float64(kernel-idle+user) / 1e7
}
