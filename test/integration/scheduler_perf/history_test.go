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

package benchmark

import (
	"math"
	"path/filepath"
	"testing"

	"k8s.io/client-go/ktesting"
)

func TestMedian(t *testing.T) {
	for name, tc := range map[string]struct {
		values []float64
		want   float64
	}{
		"odd":  {values: []float64{5, 1, 3}, want: 3},
		"even": {values: []float64{4, 1, 3, 2}, want: 2.5},
	} {
		t.Run(name, func(t *testing.T) {
			if got := median(tc.values); got != tc.want {
				t.Errorf("got %f, want %f", got, tc.want)
			}
		})
	}
}

func TestParseHistoryURL(t *testing.T) {
	bucket, prefix, err := parseHistoryURL("https://prow.k8s.io/job-history/gs/kubernetes-ci-logs/logs/ci-benchmark-scheduler-perf-master")
	if err != nil || bucket != "kubernetes-ci-logs" || prefix != "logs/ci-benchmark-scheduler-perf-master" {
		t.Errorf("unexpected result: %q %q %v", bucket, prefix, err)
	}
	if _, _, err := parseHistoryURL("https://example.com/foo"); err == nil {
		t.Error("expected error")
	}
}

func TestParseBuilds(t *testing.T) {
	builds, err := parseBuilds([]byte(`var allBuilds = [{"ID":"2","Result":"SUCCESS","Refs":null},{"ID":"1","Result":"PENDING"}];`))
	if err != nil || len(builds) != 2 || builds[0].ID != "2" || builds[1].Result != "PENDING" {
		t.Errorf("unexpected result: %+v %v", builds, err)
	}
}

// testdata/history contains SchedulingThroughput results of real
// ci-benchmark-scheduler-perf-master runs.
func TestHistoryBaselineFromFiles(t *testing.T) {
	const prefix = "BenchmarkPerfScheduling/SchedulingWithResourceClaimTemplate/"
	for name, tc := range map[string]struct {
		runs    int
		item    string
		current float64
		want    float64 // 0 = no median, only the current value is available
	}{
		"four-runs-plus-current-odd": {
			runs:    4,
			item:    "empty_500nodes/test",
			current: 100,
			want:    203.99734561942637,
		},
		"five-runs-plus-current-even": {
			runs:    10,
			item:    "empty_500nodes/test",
			current: 100,
			want:    203.4430987832792,
		},
		"fast-current-run": {
			runs:    10,
			item:    "empty_500nodes/test",
			current: 500,
			want:    204.22780722426774,
		},
		"slow-case": {
			runs:    10,
			item:    "match_empty_500nodes/test",
			current: 300,
			want:    117.49302659883708,
		},
		"unknown-item": {
			runs:    10,
			item:    "NoSuchCase/namespace-1",
			current: 100,
			want:    0,
		},
		"no-runs": {
			runs:    0,
			item:    "empty_500nodes/test",
			current: 123,
			want:    0,
		},
	} {
		t.Run(name, func(t *testing.T) {
			tCtx := ktesting.Init(t)
			oldURL, oldRuns := thresholdHistoryURL, thresholdHistoryRuns
			t.Cleanup(func() { thresholdHistoryURL, thresholdHistoryRuns = oldURL, oldRuns })
			abs, err := filepath.Abs(filepath.Join("testdata", "history"))
			if err != nil {
				t.Fatal(err)
			}
			thresholdHistoryURL = "file://" + abs
			thresholdHistoryRuns = tc.runs

			baseline := historyBaseline(tCtx, "dra")
			if baseline == nil {
				t.Fatal("history mode not active")
			}
			got, ok := baseline(DataItem{Data: map[string]float64{"Average": tc.current}, Labels: map[string]string{"Metric": "SchedulingThroughput", "Name": prefix + tc.item}}, "Average")
			if ok != (tc.want != 0) || math.Abs(got-tc.want) > 1e-9 {
				t.Errorf("got %f (found=%v), want %f", got, ok, tc.want)
			}
		})
	}
}

func TestApplyThresholdWithBaseline(t *testing.T) {
	selector := thresholdMetricSelector{Name: "SchedulingThroughput", DataBucket: "Average"}
	newItems := func() []DataItem {
		return []DataItem{{
			Data:   map[string]float64{"Average": 50},
			Labels: map[string]string{"Metric": "SchedulingThroughput", "Name": "x"},
		}}
	}
	for name, tc := range map[string]struct {
		baseline func(DataItem, string) (float64, bool)
		wantErr  bool
	}{
		"no-baseline-func-uses-current-value": {baseline: nil, wantErr: true},
		"no-baseline-data-falls-back-to-current-value": {
			baseline: func(DataItem, string) (float64, bool) { return 0, false },
			wantErr:  true,
		},
		"baseline-above-threshold-overrides-slow-current-run": {
			baseline: func(DataItem, string) (float64, bool) { return 200, true },
		},
		"baseline-below-threshold-fails": {
			baseline: func(DataItem, string) (float64, bool) { return 80, true },
			wantErr:  true,
		},
	} {
		t.Run(name, func(t *testing.T) {
			err := applyThreshold(newItems(), threshold{value: 100}, selector, tc.baseline)
			if (err != nil) != tc.wantErr {
				t.Errorf("got error %v, wantErr=%v", err, tc.wantErr)
			}
		})
	}
}
