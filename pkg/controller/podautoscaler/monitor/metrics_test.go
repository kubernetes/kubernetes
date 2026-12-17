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

package monitor

import (
	"testing"
	"time"

	v2 "k8s.io/api/autoscaling/v2"
	"k8s.io/component-base/metrics/testutil"
)

// TestObserveReconciliationResult verifies that a reconciliation observation
// increments horizontal_pod_autoscaler_controller_reconciliations_total and
// observes horizontal_pod_autoscaler_controller_reconciliation_duration_seconds
// for exactly the given action/error label pair.
func TestObserveReconciliationResult(t *testing.T) {
	Register()
	m := New()

	testCases := map[string]struct {
		action   ActionLabel
		err      ErrorLabel
		duration time.Duration
	}{
		"scale up without error":    {ActionLabelScaleUp, ErrorLabelNone, 2 * time.Second},
		"scale down without error":  {ActionLabelScaleDown, ErrorLabelNone, 500 * time.Millisecond},
		"no action, internal error": {ActionLabelNone, ErrorLabelInternal, time.Second},
		"no action, spec error":     {ActionLabelNone, ErrorLabelSpec, time.Second},
	}

	for name, tc := range testCases {
		t.Run(name, func(t *testing.T) {
			totalBefore, err := testutil.GetCounterMetricValue(ReconciliationsTotal.WithLabelValues(string(tc.action), string(tc.err)))
			if err != nil {
				t.Fatalf("Obtaining reconciliations_total: %v", err)
			}
			countBefore, err := testutil.GetHistogramMetricCount(ReconciliationsDuration.WithLabelValues(string(tc.action), string(tc.err)))
			if err != nil {
				t.Fatalf("Obtaining reconciliation_duration_seconds count: %v", err)
			}
			sumBefore, err := testutil.GetHistogramMetricValue(ReconciliationsDuration.WithLabelValues(string(tc.action), string(tc.err)))
			if err != nil {
				t.Fatalf("Obtaining reconciliation_duration_seconds sum: %v", err)
			}

			m.ObserveReconciliationResult(tc.action, tc.err, tc.duration)

			totalAfter, err := testutil.GetCounterMetricValue(ReconciliationsTotal.WithLabelValues(string(tc.action), string(tc.err)))
			if err != nil {
				t.Fatalf("Obtaining reconciliations_total: %v", err)
			}
			if got := totalAfter - totalBefore; got != 1 {
				t.Errorf("reconciliations_total{action=%q,error=%q} increment = %v, want 1", tc.action, tc.err, got)
			}

			countAfter, err := testutil.GetHistogramMetricCount(ReconciliationsDuration.WithLabelValues(string(tc.action), string(tc.err)))
			if err != nil {
				t.Fatalf("Obtaining reconciliation_duration_seconds count: %v", err)
			}
			if got := countAfter - countBefore; got != 1 {
				t.Errorf("reconciliation_duration_seconds{action=%q,error=%q} observations = %d, want 1", tc.action, tc.err, got)
			}
			sumAfter, err := testutil.GetHistogramMetricValue(ReconciliationsDuration.WithLabelValues(string(tc.action), string(tc.err)))
			if err != nil {
				t.Fatalf("Obtaining reconciliation_duration_seconds sum: %v", err)
			}
			if got := sumAfter - sumBefore; got != tc.duration.Seconds() {
				t.Errorf("reconciliation_duration_seconds{action=%q,error=%q} observed sum = %v, want %v", tc.action, tc.err, got, tc.duration.Seconds())
			}
		})
	}
}

// TestObserveMetricComputationResult verifies that a metric computation
// observation increments
// horizontal_pod_autoscaler_controller_metric_computation_total and observes
// horizontal_pod_autoscaler_controller_metric_computation_duration_seconds for
// exactly the given action/error/metric_type labels.
func TestObserveMetricComputationResult(t *testing.T) {
	Register()
	m := New()

	testCases := map[string]struct {
		action     ActionLabel
		err        ErrorLabel
		duration   time.Duration
		metricType v2.MetricSourceType
	}{
		"resource metric, scale up":     {ActionLabelScaleUp, ErrorLabelNone, 100 * time.Millisecond, v2.ResourceMetricSourceType},
		"pods metric, scale down":       {ActionLabelScaleDown, ErrorLabelNone, time.Second, v2.PodsMetricSourceType},
		"object metric, internal error": {ActionLabelNone, ErrorLabelInternal, 2 * time.Second, v2.ObjectMetricSourceType},
		"external metric, spec error":   {ActionLabelNone, ErrorLabelSpec, 50 * time.Millisecond, v2.ExternalMetricSourceType},
		"container resource, no action": {ActionLabelNone, ErrorLabelNone, 300 * time.Millisecond, v2.ContainerResourceMetricSourceType},
	}

	for name, tc := range testCases {
		t.Run(name, func(t *testing.T) {
			labels := []string{string(tc.action), string(tc.err), string(tc.metricType)}

			totalBefore, err := testutil.GetCounterMetricValue(MetricComputationTotal.WithLabelValues(labels...))
			if err != nil {
				t.Fatalf("Obtaining metric_computation_total: %v", err)
			}
			countBefore, err := testutil.GetHistogramMetricCount(MetricComputationDuration.WithLabelValues(labels...))
			if err != nil {
				t.Fatalf("Obtaining metric_computation_duration_seconds count: %v", err)
			}
			sumBefore, err := testutil.GetHistogramMetricValue(MetricComputationDuration.WithLabelValues(labels...))
			if err != nil {
				t.Fatalf("Obtaining metric_computation_duration_seconds sum: %v", err)
			}

			m.ObserveMetricComputationResult(tc.action, tc.err, tc.duration, tc.metricType)

			totalAfter, err := testutil.GetCounterMetricValue(MetricComputationTotal.WithLabelValues(labels...))
			if err != nil {
				t.Fatalf("Obtaining metric_computation_total: %v", err)
			}
			if got := totalAfter - totalBefore; got != 1 {
				t.Errorf("metric_computation_total%v increment = %v, want 1", labels, got)
			}

			countAfter, err := testutil.GetHistogramMetricCount(MetricComputationDuration.WithLabelValues(labels...))
			if err != nil {
				t.Fatalf("Obtaining metric_computation_duration_seconds count: %v", err)
			}
			if got := countAfter - countBefore; got != 1 {
				t.Errorf("metric_computation_duration_seconds%v observations = %d, want 1", labels, got)
			}
			sumAfter, err := testutil.GetHistogramMetricValue(MetricComputationDuration.WithLabelValues(labels...))
			if err != nil {
				t.Fatalf("Obtaining metric_computation_duration_seconds sum: %v", err)
			}
			if got := sumAfter - sumBefore; got != tc.duration.Seconds() {
				t.Errorf("metric_computation_duration_seconds%v observed sum = %v, want %v", labels, got, tc.duration.Seconds())
			}
		})
	}
}

// TestObservationsAreIsolatedPerLabelPair verifies that an observation for one
// action/error pair does not leak into other label pairs.
func TestObservationsAreIsolatedPerLabelPair(t *testing.T) {
	Register()
	m := New()

	otherTotalBefore, err := testutil.GetCounterMetricValue(ReconciliationsTotal.WithLabelValues(string(ActionLabelScaleDown), string(ErrorLabelNone)))
	if err != nil {
		t.Fatalf("Obtaining reconciliations_total: %v", err)
	}

	m.ObserveReconciliationResult(ActionLabelScaleUp, ErrorLabelInternal, time.Second)

	otherTotalAfter, err := testutil.GetCounterMetricValue(ReconciliationsTotal.WithLabelValues(string(ActionLabelScaleDown), string(ErrorLabelNone)))
	if err != nil {
		t.Fatalf("Obtaining reconciliations_total: %v", err)
	}
	if got := otherTotalAfter - otherTotalBefore; got != 0 {
		t.Errorf("reconciliations_total{action=%q,error=%q} changed by %v after an unrelated observation, want 0", ActionLabelScaleDown, ErrorLabelNone, got)
	}
}
