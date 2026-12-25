/*
Copyright 2026 The Kubernetes Authors.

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

package server

import (
	"context"
	"io"
	"testing"

	utilfeature "k8s.io/apiserver/pkg/util/feature"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	"k8s.io/component-base/metrics"
	metricsfeatures "k8s.io/component-base/metrics/features"
)

func TestRunAggregatorNativeHistograms(t *testing.T) {
	// Registered before SetFeatureGateDuringTest so that it runs after the gate is restored.
	t.Cleanup(func() { metricsfeatures.ApplyFeatureGates(utilfeature.DefaultFeatureGate) })
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, metricsfeatures.NativeHistograms, false)
	metricsfeatures.ApplyFeatureGates(utilfeature.DefaultFeatureGate)
	if histogramIsNative(t) {
		t.Fatal("histogram is native before RunAggregator has run")
	}

	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, metricsfeatures.NativeHistograms, true)

	o := NewDefaultOptions(io.Discard, io.Discard)
	o.RecommendedOptions.SecureServing.ServerCert.CertDirectory = t.TempDir()
	if err := o.ServerRunOptions.ComponentGlobalsRegistry.Set(); err != nil {
		t.Fatalf("ComponentGlobalsRegistry.Set failed: %v", err)
	}

	// Proxy client certs are unset, so RunAggregator fails after it has applied
	// the feature gates and before the server starts.
	if err := o.RunAggregator(context.Background()); err == nil {
		t.Fatal("expected RunAggregator to fail without proxy client certs")
	}

	if !histogramIsNative(t) {
		t.Error("histogram is not native although the NativeHistograms feature gate is enabled")
	}
}

func histogramIsNative(t *testing.T) bool {
	t.Helper()
	h := metrics.NewHistogram(&metrics.HistogramOpts{Name: "test_histogram", Help: "test"})
	registry := metrics.NewKubeRegistry()
	registry.MustRegister(h)
	h.Observe(0.5)
	mfs, err := registry.Gather()
	if err != nil {
		t.Fatal(err)
	}
	for _, mf := range mfs {
		if mf.GetName() == "test_histogram" {
			return mf.GetMetric()[0].GetHistogram().Schema != nil
		}
	}
	t.Fatal("histogram not gathered")
	return false
}
