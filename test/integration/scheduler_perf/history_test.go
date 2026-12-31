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
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"math"
	"net/http"
	"net/http/httptest"
	"slices"
	"strconv"
	"strings"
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
	bucket, prefix, err := parseHistoryURL("gs://kubernetes-ci-logs/logs/ci-benchmark-scheduler-perf-master")
	if err != nil || bucket != "kubernetes-ci-logs" || prefix != "logs/ci-benchmark-scheduler-perf-master" {
		t.Errorf("unexpected result: %q %q %v", bucket, prefix, err)
	}
	if _, _, err := parseHistoryURL("gs://kubernetes-ci-logs"); err == nil {
		t.Error("expected error")
	}
}

const (
	testJob        = "logs/ci-benchmark-scheduler-perf-master"
	testHistoryURL = "gs://kubernetes-ci-logs/" + testJob
	testMetric     = "BenchmarkPerfScheduling/SchedulingWithResourceClaimTemplate/empty_500nodes/test"
)

// fakeGCS serves objects like the GCS JSON API, in pages of two entries.
type fakeGCS map[string]string

func (f fakeGCS) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	const objectsPath = "/storage/v1/b/kubernetes-ci-logs/o"
	if r.URL.Path == objectsPath {
		f.list(w, r)
		return
	}
	name, ok := strings.CutPrefix(r.URL.Path, objectsPath+"/")
	content, found := f[name]
	if !ok || !found || r.URL.Query().Get("alt") != "media" {
		http.NotFound(w, r)
		return
	}
	_, _ = io.WriteString(w, content)
}

func (f fakeGCS) list(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	prefix, delimiter := q.Get("prefix"), q.Get("delimiter")
	entries := map[string]bool{}
	for name := range f {
		rest, ok := strings.CutPrefix(name, prefix)
		if !ok {
			continue
		}
		if delimiter != "" {
			if dir, _, found := strings.Cut(rest, delimiter); found {
				name = prefix + dir + delimiter
			} else {
				continue
			}
		}
		entries[name] = true
	}
	sorted := slices.Sorted(maps.Keys(entries))
	start, _ := strconv.Atoi(q.Get("pageToken"))
	end := min(start+2, len(sorted))
	result := map[string]any{}
	var page []string
	if start < len(sorted) {
		page = sorted[start:end]
	}
	if delimiter != "" {
		result["prefixes"] = page
	} else {
		var items []map[string]string
		for _, name := range page {
			items = append(items, map[string]string{"name": name})
		}
		result["items"] = items
	}
	if end < len(sorted) {
		result["nextPageToken"] = strconv.Itoa(end)
	}
	_ = json.NewEncoder(w).Encode(result)
}

// addRun adds a finished run with a throughput measurement for the given topic.
func (f fakeGCS) addRun(id, result, topic string, throughput float64) {
	run := testJob + "/" + id
	f[run+"/finished.json"] = fmt.Sprintf(`{"timestamp":1,"result":%q}`, result)
	f[run+"/artifacts/BenchmarkPerfScheduling_benchmark_"+topic+"_2026-11-29T14:41:35Z.json"] = fmt.Sprintf(
		`{"version":"v1","dataItems":[{"data":{"Average":%g},"unit":"pods/s","labels":{"Metric":"SchedulingThroughput","Name":%q}}]}`,
		throughput, testMetric)
}

func TestHistoryBaseline(t *testing.T) {
	// Includes a failed run, a run of another topic and a run without finished.json.
	newFake := func() fakeGCS {
		f := fakeGCS{}
		f.addRun("2127037366639005696", "SUCCESS", "dra", 200)
		f.addRun("2127097765040230400", "SUCCESS", "dra", 210)
		f.addRun("2127158165010124800", "FAILURE", "dra", 190)
		f.addRun("2127218562572488704", "SUCCESS", "dra_experimental", 4)
		f.addRun("2127218562572488705", "SUCCESS", "dra_experimental", 6)
		f.addRun("2127218562572488706", "SUCCESS", "dra_experimental", 8)
		f.addRun("2127218562572488707", "SUCCESS", "dra_experimental", 10)
		f.addRun("2127000000000000000", "SUCCESS", "dra", 230)
		f.addRun("2127278960810135552", "SUCCESS", "dra", 220)
		f[testJob+"/2127339160810135552/started.json"] = "{}"
		return f
	}
	for name, tc := range map[string]struct {
		objects      fakeGCS
		historyURL   string
		topic        string
		runs         int
		current      float64
		item         string
		handler      http.HandlerFunc
		want         float64 // 0 = no median, only the current value is available
		wantErr      bool
		wantFallback bool
	}{
		"median-of-four-runs-plus-current-odd": {
			runs: 4, current: 100, want: 200,
		},
		"median-of-five-runs-plus-current-even": {
			runs: 5, current: 500, want: 215,
		},
		"too-few-runs-for-median": {
			runs: 3, current: 100,
		},
		"topic-prefix-of-other-topic-is-ignored": {
			topic: "dra_experimental", runs: 10, current: 100, want: 8,
		},
		"no-runs-requested": {
			runs: 0, current: 123,
		},
		"unknown-metric": {
			runs: 10, current: 100, item: "NoSuchCase/namespace-1",
		},
		"stale-runs-beyond-inspected-builds-are-ignored": {
			objects: func() fakeGCS {
				f := newFake()
				for i := range minInspectedBuilds {
					f.addRun(fmt.Sprintf("21280000000000000%02d", i), "SUCCESS", "dra_experimental", 5)
				}
				return f
			}(),
			runs: 4, current: 100,
		},
		"unknown-topic": {
			topic: "other", runs: 10, current: 100,
		},
		"invalid-url-fails": {
			historyURL: "https://prow.k8s.io/job-history/gs/kubernetes-ci-logs/logs/job", runs: 10, current: 100, wantErr: true,
		},
		"unknown-job-fails": {
			historyURL: "gs://kubernetes-ci-logs/logs/no-such-job", runs: 10, current: 100, wantErr: true,
		},
		"unknown-bucket-fails": {
			historyURL: "gs://no-such-bucket/logs/job", runs: 10, current: 100, wantErr: true,
		},
		"malformed-artifact-fails": {
			objects: func() fakeGCS {
				f := newFake()
				f[testJob+"/2127278960810135552/artifacts/BenchmarkPerfScheduling_benchmark_dra_2026-11-29T14:41:35Z.json"] = "{"
				return f
			}(),
			runs: 10, current: 100, wantErr: true,
		},
		"server-error-falls-back": {
			handler: func(w http.ResponseWriter, r *http.Request) { http.Error(w, "oops", http.StatusServiceUnavailable) },
			runs:    10, current: 100, wantFallback: true,
		},
	} {
		t.Run(name, func(t *testing.T) {
			objects := tc.objects
			if objects == nil {
				objects = newFake()
			}
			var handler http.Handler = objects
			if tc.handler != nil {
				handler = tc.handler
			}
			server := httptest.NewServer(handler)
			defer server.Close()
			oldAPI, oldURL, oldRuns := gcsAPI, thresholdHistoryURL, thresholdHistoryRuns
			gcsAPI, thresholdHistoryURL, thresholdHistoryRuns = server.URL, testHistoryURL, tc.runs
			t.Cleanup(func() {
				gcsAPI, thresholdHistoryURL, thresholdHistoryRuns = oldAPI, oldURL, oldRuns
				clear(historyCache)
			})
			if tc.historyURL != "" {
				thresholdHistoryURL = tc.historyURL
			}
			topic := tc.topic
			if topic == "" {
				topic = "dra"
			}
			item := testMetric
			if tc.item != "" {
				item = tc.item
			}

			tCtx := ktesting.Init(t)
			baseline, err := historyBaseline(tCtx, topic)
			if (err != nil) != tc.wantErr {
				t.Fatalf("got error %v, wantErr=%v", err, tc.wantErr)
			}
			if tc.wantErr {
				return
			}
			if tc.wantFallback {
				if baseline != nil {
					t.Error("expected no baseline")
				}
				return
			}
			if baseline == nil {
				t.Fatal("history mode not active")
			}
			got, _, ok := baseline(DataItem{Data: map[string]float64{"Average": tc.current}, Labels: map[string]string{"Metric": "SchedulingThroughput", "Name": item}}, "Average")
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
		baseline baselineFunc
		wantErr  bool
	}{
		"no-baseline-func-uses-current-value": {baseline: nil, wantErr: true},
		"no-baseline-data-falls-back-to-current-value": {
			baseline: func(DataItem, string) (float64, int, bool) { return 0, 0, false },
			wantErr:  true,
		},
		"baseline-above-threshold-overrides-slow-current-run": {
			baseline: func(DataItem, string) (float64, int, bool) { return 200, 11, true },
		},
		"baseline-below-threshold-fails": {
			baseline: func(DataItem, string) (float64, int, bool) { return 80, 11, true },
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
