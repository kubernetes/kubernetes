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

package instrumentation

import (
	"bytes"
	"context"

	"github.com/onsi/ginkgo/v2"
	"github.com/onsi/gomega"
	metricsfeatures "k8s.io/component-base/metrics/features"
	"k8s.io/component-base/metrics/testutil"
	"k8s.io/kubernetes/test/e2e/framework"
	"k8s.io/kubernetes/test/e2e/instrumentation/common"
	admissionapi "k8s.io/pod-security-admission/api"
)

var _ = common.SIGDescribe("NativeHistograms", framework.WithFeatureGate(metricsfeatures.NativeHistograms), func() {
	f := framework.NewDefaultFramework("native-histograms")
	f.NamespacePodSecurityLevel = admissionapi.LevelPrivileged

	/*
	   Release: v1.37
	   Testname: Native Histograms export verification
	   Description: Queries the kube-apiserver /metrics endpoint negotiating Protobuf format
	   and asserts that both native and classic histogram structures are correctly generated for dual-exposition.
	*/
	ginkgo.It("should export both classic and native histograms (in protobuf format) from apiserver /metrics", func(ctx context.Context) {
		ginkgo.By("Grabbing metrics in Protobuf format from APIServer")
		body, err := f.ClientSet.CoreV1().RESTClient().Get().
			RequestURI("/metrics").
			SetHeader("Accept", testutil.MetricsProtoContentType).
			DoRaw(ctx)
		framework.ExpectNoError(err)
		gomega.Expect(body).NotTo(gomega.BeEmpty())

		ginkgo.By("Checking the native histogram data and classic buckets")
		families, err := testutil.ProtoToMetricFamilies(bytes.NewReader(body))
		framework.ExpectNoError(err)
		const metricName = "apiserver_request_duration_seconds"
		mf := families[metricName]
		gomega.Expect(mf).NotTo(gomega.BeNil(), "expected metric %q", metricName)
		gomega.Expect(foundNativeHistogram(mf)).To(gomega.BeTrueBecause("expected metric %q to have native histogram data with positive observations", metricName))
		gomega.Expect(foundClassicHistogram(mf)).To(gomega.BeTrueBecause("expected metric %q to have classic histogram buckets", metricName))
	})
})

func foundNativeHistogram(mf *testutil.MetricFamily) bool {
	if mf.GetType().String() != "HISTOGRAM" {
		return false
	}
	for _, m := range mf.GetMetric() {
		h := m.GetHistogram()
		// Schema zero is valid, and request durations should populate positive spans.
		if h != nil && h.Schema != nil && h.GetSampleCount() > 0 && len(h.GetPositiveSpan()) > 0 {
			return true
		}
	}
	return false
}

func foundClassicHistogram(mf *testutil.MetricFamily) bool {
	if mf.GetType().String() != "HISTOGRAM" {
		return false
	}
	for _, m := range mf.GetMetric() {
		if len(m.GetHistogram().GetBucket()) > 0 {
			return true
		}
	}
	return false
}
