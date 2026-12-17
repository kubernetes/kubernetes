/*
Copyright 2020 The Kubernetes Authors.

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

package testutil

import (
	"bytes"
	"fmt"
	"math"
	"reflect"
	"sort"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	promclient "github.com/prometheus/client_golang/prometheus"
	dto "github.com/prometheus/client_model/go"
	"github.com/prometheus/common/expfmt"
	"k8s.io/component-base/metrics"
	"k8s.io/utils/ptr"
)

// samples2NativeHistogram builds a native histogram (sparse, exponentially
// sized buckets, see https://www.kubernetes.dev/resources/keps/5808/)
// out of samples using the real prometheus client, to get realistic bucket
// spans/deltas instead of hand-crafting them.
func samples2NativeHistogram(samples []float64) Histogram {
	h := promclient.NewHistogram(promclient.HistogramOpts{
		Name:                        "test_histogram",
		Help:                        "test",
		NativeHistogramBucketFactor: 1.1,
	})
	for _, sample := range samples {
		h.Observe(sample)
	}
	var metric dto.Metric
	if err := h.(promclient.Metric).Write(&metric); err != nil {
		panic(err)
	}
	return Histogram{metric.GetHistogram()}
}

func samples2Histogram(samples []float64, upperBounds []float64) Histogram {
	histogram := dto.Histogram{
		SampleCount: ptr.To[uint64](0),
		SampleSum:   ptr.To[float64](0.0),
	}

	for _, ub := range upperBounds {
		histogram.Bucket = append(histogram.Bucket, &dto.Bucket{
			CumulativeCount: ptr.To[uint64](0),
			UpperBound:      ptr.To[float64](ub),
		})
	}

	for _, sample := range samples {
		for i, bucket := range histogram.Bucket {
			if sample < *bucket.UpperBound {
				*histogram.Bucket[i].CumulativeCount++
			}
		}
		*histogram.SampleCount++
		*histogram.SampleSum += sample
	}
	return Histogram{
		&histogram,
	}
}

func TestProtoToMetricFamilies(t *testing.T) {
	classic := samples2Histogram([]float64{0.5}, []float64{1})
	dual := samples2NativeHistogram([]float64{0.5})
	dual.Bucket = classic.Bucket
	want := []*MetricFamily{
		{
			Name:   new("classic"),
			Type:   dto.MetricType_HISTOGRAM.Enum(),
			Metric: []*dto.Metric{{Histogram: classic.Histogram}},
		},
		{
			Name:   new("dual"),
			Type:   dto.MetricType_HISTOGRAM.Enum(),
			Metric: []*dto.Metric{{Histogram: dual.Histogram}},
		},
	}

	var payload bytes.Buffer
	encoder := expfmt.NewEncoder(&payload, expfmt.NewFormat(expfmt.TypeProtoDelim))
	for _, mf := range want {
		if err := encoder.Encode(mf); err != nil {
			t.Fatalf("encode metric %q: %v", mf.GetName(), err)
		}
	}

	families, err := ProtoToMetricFamilies(bytes.NewReader(payload.Bytes()))
	if err != nil {
		t.Fatalf("decode metrics: %v", err)
	}
	if len(families) != len(want) {
		t.Errorf("decoded %d metric families, want %d", len(families), len(want))
	}
	for _, mf := range want {
		got := families[mf.GetName()]
		if got.GetType() != dto.MetricType_HISTOGRAM || len(got.GetMetric()) != 1 {
			t.Fatalf("expected one histogram for metric family %q, got %v", mf.GetName(), got)
		}
		gotHistogram := got.GetMetric()[0].GetHistogram()
		wantHistogram := mf.GetMetric()[0].GetHistogram()
		if gotHistogram.GetSampleCount() != wantHistogram.GetSampleCount() ||
			len(gotHistogram.GetBucket()) != len(wantHistogram.GetBucket()) ||
			len(gotHistogram.GetPositiveSpan()) != len(wantHistogram.GetPositiveSpan()) {
			t.Errorf("decoded histogram %q = %v, want %v", mf.GetName(), gotHistogram, wantHistogram)
		}
	}

	truncated := payload.Bytes()[:payload.Len()-1]
	if _, err := ProtoToMetricFamilies(bytes.NewReader(truncated)); err == nil {
		t.Error("expected a decode error for the truncated final metric family")
	}
}

func TestHistogramQuantile(t *testing.T) {
	tests := []struct {
		name    string
		samples []float64
		bounds  []float64
		q50     float64
		q90     float64
		q99     float64
	}{
		{
			name:    "Repeating numbers",
			samples: []float64{0.5, 0.5, 0.5, 0.5, 1.5, 1.5, 1.5, 1.5, 3, 3, 3, 3, 6, 6, 6, 6},
			bounds:  []float64{1, 2, 4, 8},
			q50:     2,
			q90:     6.4,
			q99:     7.84,
		},
		{
			name:    "Random numbers",
			samples: []float64{11, 67, 61, 21, 40, 36, 52, 63, 8, 3, 67, 35, 61, 1, 36, 58},
			bounds:  []float64{10, 20, 40, 80},
			q50:     40,
			q90:     72,
			q99:     79.2,
		},
		{
			name:    "The last bucket is empty",
			samples: []float64{6, 34, 30, 10, 20, 18, 26, 31, 4, 2, 33, 17, 30, 1, 18, 29},
			bounds:  []float64{10, 20, 40, 80},
			q50:     20,
			q90:     36,
			q99:     39.6,
		},
		{
			name:    "The last bucket has positive infinity upper bound",
			samples: []float64{5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 500},
			bounds:  []float64{10, 20, 40, math.Inf(1)},
			q50:     5.3125,
			q90:     9.5625,
			q99:     40,
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			h := samples2Histogram(test.samples, test.bounds)
			q50 := h.Quantile(0.5)
			q90 := h.Quantile(0.9)
			q99 := h.Quantile(0.99)
			q999999 := h.Quantile(0.999999)

			if q50 != test.q50 {
				t.Errorf("Expected q50 to be %v, got %v instead", test.q50, q50)
			}
			if q90 != test.q90 {
				t.Errorf("Expected q90 to be %v, got %v instead", test.q90, q90)
			}
			if q99 != test.q99 {
				t.Errorf("Expected q99 to be %v, got %v instead", test.q99, q99)
			}
			lastUpperBound := test.bounds[len(test.bounds)-1]
			if !(q999999 < lastUpperBound) {
				t.Errorf("Expected q999999 to be less than %v, got %v instead", lastUpperBound, q999999)
			}
		})
	}
}

func TestHistogramValidate(t *testing.T) {
	tests := []struct {
		name string
		h    Histogram
		err  error
	}{
		{
			name: "nil SampleCount",
			h: Histogram{
				&dto.Histogram{},
			},
			err: fmt.Errorf("nil or empty histogram SampleCount"),
		},
		{
			name: "empty SampleCount",
			h: Histogram{
				&dto.Histogram{
					SampleCount: ptr.To[uint64](0),
				},
			},
			err: fmt.Errorf("nil or empty histogram SampleCount"),
		},
		{
			name: "nil SampleSum",
			h: Histogram{
				&dto.Histogram{
					SampleCount: ptr.To[uint64](1),
				},
			},
			err: fmt.Errorf("nil or empty histogram SampleSum"),
		},
		{
			name: "empty SampleSum",
			h: Histogram{
				&dto.Histogram{
					SampleCount: ptr.To[uint64](1),
					SampleSum:   ptr.To[float64](0.0),
				},
			},
			err: fmt.Errorf("nil or empty histogram SampleSum"),
		},
		{
			name: "nil bucket",
			h: Histogram{
				&dto.Histogram{
					SampleCount: ptr.To[uint64](1),
					SampleSum:   ptr.To[float64](1.0),
					Bucket: []*dto.Bucket{
						nil,
					},
				},
			},
			err: fmt.Errorf("empty histogram bucket"),
		},
		{
			name: "nil bucket UpperBound",
			h: Histogram{
				&dto.Histogram{
					SampleCount: ptr.To[uint64](1),
					SampleSum:   ptr.To[float64](1.0),
					Bucket: []*dto.Bucket{
						{},
					},
				},
			},
			err: fmt.Errorf("nil or negative histogram bucket UpperBound"),
		},
		{
			name: "negative bucket UpperBound",
			h: Histogram{
				&dto.Histogram{
					SampleCount: ptr.To[uint64](1),
					SampleSum:   ptr.To[float64](1.0),
					Bucket: []*dto.Bucket{
						{UpperBound: ptr.To[float64](-1.0)},
					},
				},
			},
			err: fmt.Errorf("nil or negative histogram bucket UpperBound"),
		},
		{
			name: "valid histogram",
			h: samples2Histogram(
				[]float64{0.5, 0.5, 0.5, 0.5, 1.5, 1.5, 1.5, 1.5, 3, 3, 3, 3, 6, 6, 6, 6},
				[]float64{1, 2, 4, 8},
			),
		},
	}

	for _, test := range tests {
		err := test.h.Validate()
		if test.err != nil {
			if err == nil || err.Error() != test.err.Error() {
				t.Errorf("Expected %q error, got %q instead", test.err, err)
			}
		} else {
			if err != nil {
				t.Errorf("Expected error to be nil, got %q instead", err)
			}
		}
	}
}

func TestLabelsMatch(t *testing.T) {
	cases := []struct {
		name          string
		metric        *dto.Metric
		labelFilter   map[string]string
		expectedMatch bool
	}{
		{name: "metric labels and labelFilter have the same labels and values", metric: &dto.Metric{
			Label: []*dto.LabelPair{
				{Name: ptr.To("a"), Value: ptr.To("1")},
				{Name: ptr.To("b"), Value: ptr.To("2")},
				{Name: ptr.To("c"), Value: ptr.To("3")},
			}}, labelFilter: map[string]string{
			"a": "1",
			"b": "2",
			"c": "3",
		}, expectedMatch: true},
		{name: "metric labels contain all labelFilter labels, and labelFilter is a subset of metric labels", metric: &dto.Metric{
			Label: []*dto.LabelPair{
				{Name: ptr.To("a"), Value: ptr.To("1")},
				{Name: ptr.To("b"), Value: ptr.To("2")},
				{Name: ptr.To("c"), Value: ptr.To("3")},
			}}, labelFilter: map[string]string{
			"a": "1",
			"b": "2",
		}, expectedMatch: true},
		{name: "metric labels don't have all labelFilter labels and value", metric: &dto.Metric{
			Label: []*dto.LabelPair{
				{Name: ptr.To("a"), Value: ptr.To("1")},
				{Name: ptr.To("b"), Value: ptr.To("2")},
			}}, labelFilter: map[string]string{
			"a": "1",
			"b": "2",
			"c": "3",
		}, expectedMatch: false},
		{name: "The intersection of metric labels and labelFilter labels is empty", metric: &dto.Metric{
			Label: []*dto.LabelPair{
				{Name: ptr.To("aa"), Value: ptr.To("11")},
				{Name: ptr.To("bb"), Value: ptr.To("22")},
				{Name: ptr.To("cc"), Value: ptr.To("33")},
			}}, labelFilter: map[string]string{
			"a": "1",
			"b": "2",
			"c": "3",
		}, expectedMatch: false},
		{name: "metric labels have the same labels names but different values with labelFilter labels and value", metric: &dto.Metric{
			Label: []*dto.LabelPair{
				{Name: ptr.To("a"), Value: ptr.To("1")},
				{Name: ptr.To("b"), Value: ptr.To("2")},
				{Name: ptr.To("c"), Value: ptr.To("3")},
			}}, labelFilter: map[string]string{
			"a": "11",
			"b": "2",
			"c": "3",
		}, expectedMatch: false},
		{name: "metric labels contain label name but different values with labelFilter labels and value", metric: &dto.Metric{
			Label: []*dto.LabelPair{
				{Name: ptr.To("a"), Value: ptr.To("1")},
				{Name: ptr.To("b"), Value: ptr.To("2")},
				{Name: ptr.To("c"), Value: ptr.To("33")},
				{Name: ptr.To("d"), Value: ptr.To("4")},
			}}, labelFilter: map[string]string{
			"a": "1",
			"b": "2",
			"c": "3",
		}, expectedMatch: false},
		{name: "metric labels is empty and labelFilter is not empty", metric: &dto.Metric{
			Label: []*dto.LabelPair{}}, labelFilter: map[string]string{
			"a": "1",
			"b": "2",
			"c": "3",
		}, expectedMatch: false},
		{name: "metric labels is not empty and labelFilter is empty", metric: &dto.Metric{
			Label: []*dto.LabelPair{
				{Name: ptr.To("a"), Value: ptr.To("1")},
				{Name: ptr.To("b"), Value: ptr.To("2")},
			}}, labelFilter: map[string]string{}, expectedMatch: true},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			got := LabelsMatch(tt.metric, tt.labelFilter)
			if got != tt.expectedMatch {
				t.Errorf("Expected %v, got %v instead", tt.expectedMatch, got)
			}
		})
	}
}

func TestHistogramVec_GetAggregatedSampleCount(t *testing.T) {
	tests := []struct {
		name string
		vec  HistogramVec
		want uint64
	}{
		{
			name: "nil case",
			want: 0,
		},
		{
			name: "zero case",
			vec: HistogramVec{
				&Histogram{&dto.Histogram{SampleCount: ptr.To[uint64](0), SampleSum: ptr.To[float64](0.0)}},
			},
			want: 0,
		},
		{
			name: "standard case",
			vec: HistogramVec{
				&Histogram{&dto.Histogram{SampleCount: ptr.To[uint64](1), SampleSum: ptr.To[float64](2.0)}},
				&Histogram{&dto.Histogram{SampleCount: ptr.To[uint64](2), SampleSum: ptr.To[float64](4.0)}},
				&Histogram{&dto.Histogram{SampleCount: ptr.To[uint64](4), SampleSum: ptr.To[float64](8.0)}},
			},
			want: 7,
		},
		{
			name: "mixed case",
			vec: HistogramVec{
				&Histogram{&dto.Histogram{SampleCount: ptr.To[uint64](1), SampleSum: ptr.To[float64](2.0)}},
				&Histogram{&dto.Histogram{SampleCount: ptr.To[uint64](0), SampleSum: ptr.To[float64](0.0)}},
				&Histogram{&dto.Histogram{SampleCount: ptr.To[uint64](2), SampleSum: ptr.To[float64](4.0)}},
			},
			want: 3,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.vec.GetAggregatedSampleCount(); got != tt.want {
				t.Errorf("GetAggregatedSampleCount() = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestHistogramVec_GetAggregatedSampleSum(t *testing.T) {
	tests := []struct {
		name string
		vec  HistogramVec
		want float64
	}{
		{
			name: "nil case",
			want: 0.0,
		},
		{
			name: "zero case",
			vec: HistogramVec{
				&Histogram{&dto.Histogram{SampleCount: ptr.To[uint64](0), SampleSum: ptr.To[float64](0.0)}},
			},
			want: 0.0,
		},
		{
			name: "standard case",
			vec: HistogramVec{
				&Histogram{&dto.Histogram{SampleCount: ptr.To[uint64](1), SampleSum: ptr.To[float64](2.0)}},
				&Histogram{&dto.Histogram{SampleCount: ptr.To[uint64](2), SampleSum: ptr.To[float64](4.0)}},
				&Histogram{&dto.Histogram{SampleCount: ptr.To[uint64](4), SampleSum: ptr.To[float64](8.0)}},
			},
			want: 14.0,
		},
		{
			name: "mixed case",
			vec: HistogramVec{
				&Histogram{&dto.Histogram{SampleCount: ptr.To[uint64](1), SampleSum: ptr.To[float64](2.0)}},
				&Histogram{&dto.Histogram{SampleCount: ptr.To[uint64](0), SampleSum: ptr.To[float64](0.0)}},
				&Histogram{&dto.Histogram{SampleCount: ptr.To[uint64](2), SampleSum: ptr.To[float64](4.0)}},
			},
			want: 6.0,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.vec.GetAggregatedSampleSum(); got != tt.want {
				t.Errorf("GetAggregatedSampleSum() = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestHistogramVec_Quantile(t *testing.T) {
	tests := []struct {
		name     string
		samples  [][]float64
		bounds   []float64
		quantile float64
		want     []float64
	}{
		{
			name: "duplicated histograms",
			samples: [][]float64{
				{0.5, 0.5, 0.5, 0.5, 1.5, 1.5, 1.5, 1.5, 3, 3, 3, 3, 6, 6, 6, 6},
				{0.5, 0.5, 0.5, 0.5, 1.5, 1.5, 1.5, 1.5, 3, 3, 3, 3, 6, 6, 6, 6},
				{0.5, 0.5, 0.5, 0.5, 1.5, 1.5, 1.5, 1.5, 3, 3, 3, 3, 6, 6, 6, 6},
			},
			bounds: []float64{1, 2, 4, 8},
			want:   []float64{2, 6.4, 7.2, 7.84},
		},
		{
			name: "random numbers",
			samples: [][]float64{
				{8, 35, 47, 61, 56, 69, 66, 74, 35, 69, 5, 38, 58, 40, 36, 12},
				{79, 44, 57, 46, 11, 8, 53, 77, 13, 35, 38, 47, 73, 16, 26, 29},
				{51, 76, 22, 55, 20, 63, 59, 66, 34, 58, 64, 16, 79, 7, 58, 28},
			},
			bounds: []float64{10, 20, 40, 80},
			want:   []float64{44.44, 72.89, 76.44, 79.29},
		},
		{
			name: "single histogram",
			samples: [][]float64{
				{6, 34, 30, 10, 20, 18, 26, 31, 4, 2, 33, 17, 30, 1, 18, 29},
			},
			bounds: []float64{10, 20, 40, 80},
			want:   []float64{20, 36, 38, 39.6},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var vec HistogramVec
			for _, sample := range tt.samples {
				histogram := samples2Histogram(sample, tt.bounds)
				vec = append(vec, &histogram)
			}
			var got []float64
			for _, q := range []float64{0.5, 0.9, 0.95, 0.99} {
				got = append(got, math.Round(vec.Quantile(q)*100)/100)
			}
			if !reflect.DeepEqual(got, tt.want) {
				t.Errorf("Quantile() = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestHistogramVec_Validate(t *testing.T) {
	tests := []struct {
		name string
		vec  HistogramVec
		want error
	}{
		{
			name: "nil SampleCount",
			vec: HistogramVec{
				&Histogram{&dto.Histogram{SampleCount: ptr.To[uint64](1), SampleSum: ptr.To[float64](1.0)}},
				&Histogram{&dto.Histogram{SampleSum: ptr.To[float64](2.0)}},
			},
			want: fmt.Errorf("nil or empty histogram SampleCount"),
		},
		{
			name: "valid HistogramVec",
			vec: HistogramVec{
				&Histogram{&dto.Histogram{SampleCount: ptr.To[uint64](1), SampleSum: ptr.To[float64](1.0)}},
				&Histogram{&dto.Histogram{SampleCount: ptr.To[uint64](2), SampleSum: ptr.To[float64](2.0)}},
			},
		},
		{
			name: "different bucket size",
			vec: HistogramVec{
				&Histogram{&dto.Histogram{
					SampleCount: ptr.To[uint64](4),
					SampleSum:   ptr.To[float64](10.0),
					Bucket: []*dto.Bucket{
						{CumulativeCount: ptr.To[uint64](1), UpperBound: ptr.To[float64](1)},
						{CumulativeCount: ptr.To[uint64](2), UpperBound: ptr.To[float64](2)},
						{CumulativeCount: ptr.To[uint64](5), UpperBound: ptr.To[float64](4)},
					},
				}},
				&Histogram{&dto.Histogram{
					SampleCount: ptr.To[uint64](3),
					SampleSum:   ptr.To[float64](8.0),
					Bucket: []*dto.Bucket{
						{CumulativeCount: ptr.To[uint64](1), UpperBound: ptr.To[float64](2)},
						{CumulativeCount: ptr.To[uint64](3), UpperBound: ptr.To[float64](4)},
					},
				}},
			},
			want: fmt.Errorf("found different bucket size: expect 3, but got 2 at index 1"),
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.vec.Validate(); fmt.Sprintf("%v", got) != fmt.Sprintf("%v", tt.want) {
				t.Errorf("Validate() = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestGetHistogramVecFromGatherer(t *testing.T) {
	tests := []struct {
		name    string
		lvMap   map[string]string
		wantVec HistogramVec
	}{
		{
			name:  "filter with one label",
			lvMap: map[string]string{"label1": "value1-0"},
			wantVec: HistogramVec{
				&Histogram{&dto.Histogram{
					SampleCount: ptr.To[uint64](1),
					SampleSum:   ptr.To[float64](1.5),
					Bucket: []*dto.Bucket{
						{CumulativeCount: ptr.To[uint64](0), UpperBound: ptr.To[float64](0.5)},
						{CumulativeCount: ptr.To[uint64](1), UpperBound: ptr.To[float64](2.0)},
						{CumulativeCount: ptr.To[uint64](1), UpperBound: ptr.To[float64](5.0)},
					},
				}},
				&Histogram{&dto.Histogram{
					SampleCount: ptr.To[uint64](1),
					SampleSum:   ptr.To[float64](2.5),
					Bucket: []*dto.Bucket{
						{CumulativeCount: ptr.To[uint64](0), UpperBound: ptr.To[float64](0.5)},
						{CumulativeCount: ptr.To[uint64](0), UpperBound: ptr.To[float64](2.0)},
						{CumulativeCount: ptr.To[uint64](1), UpperBound: ptr.To[float64](5.0)},
					},
				}},
			},
		},
		{
			name:  "filter with two labels",
			lvMap: map[string]string{"label1": "value1-0", "label2": "value2-1"},
			wantVec: HistogramVec{
				&Histogram{&dto.Histogram{
					SampleCount: ptr.To[uint64](1),
					SampleSum:   ptr.To[float64](2.5),
					Bucket: []*dto.Bucket{
						{CumulativeCount: ptr.To[uint64](0), UpperBound: ptr.To[float64](0.5)},
						{CumulativeCount: ptr.To[uint64](0), UpperBound: ptr.To[float64](2.0)},
						{CumulativeCount: ptr.To[uint64](1), UpperBound: ptr.To[float64](5.0)},
					},
				}},
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			buckets := []float64{.5, 2, 5}
			// HistogramVec has two labels defined.
			labels := []string{"label1", "label2"}
			HistogramOpts := &metrics.HistogramOpts{
				Namespace: "namespace",
				Name:      "metric_test_name",
				Subsystem: "subsystem",
				Help:      "histogram help message",
				Buckets:   buckets,
			}
			vec := metrics.NewHistogramVec(HistogramOpts, labels)
			// Use local registry
			var registry = metrics.NewKubeRegistry()
			var gather metrics.Gatherer = registry
			registry.MustRegister(vec)
			// Observe two metrics with same value for label1 but different value of label2.
			vec.WithLabelValues("value1-0", "value2-0").Observe(1.5)
			vec.WithLabelValues("value1-0", "value2-1").Observe(2.5)
			vec.WithLabelValues("value1-1", "value2-0").Observe(3.5)
			vec.WithLabelValues("value1-1", "value2-1").Observe(4.5)
			metricName := fmt.Sprintf("%s_%s_%s", HistogramOpts.Namespace, HistogramOpts.Subsystem, HistogramOpts.Name)
			histogramVec, _ := GetHistogramVecFromGatherer(gather, metricName, tt.lvMap)
			if diff := cmp.Diff(tt.wantVec, histogramVec, cmpopts.IgnoreFields(dto.Histogram{}, "state", "sizeCache", "unknownFields", "CreatedTimestamp"), cmpopts.IgnoreFields(dto.Bucket{}, "state", "sizeCache", "unknownFields")); diff != "" {
				t.Errorf("Got unexpected HistogramVec (-want +got):\n%s", diff)
			}
		})
	}
}

func TestGetCounterValuesFromGatherer(t *testing.T) {
	namespace := "namespace"
	subsystem := "subsystem"
	name := "metric_test_name"
	metricName := fmt.Sprintf("%s_%s_%s", namespace, subsystem, name)

	tests := map[string]struct {
		metricName string // Empty is replaced with valid name.
		lvMap      map[string]string
		labelName  string

		wantCounterValues map[string]float64
		wantErr           string
	}{
		"wrong-metric": {
			metricName: "no-such-metric",
			wantErr:    `metric "no-such-metric" not found`,
		},

		"none": {
			metricName: metricName,
			lvMap:      map[string]string{"no-such-label": "a"},

			wantCounterValues: map[string]float64{},
		},

		"value1-0": {
			metricName: metricName,
			lvMap:      map[string]string{"label1": "value1-0"},
			labelName:  "label2",

			wantCounterValues: map[string]float64{"value2-0": 1.5, "value2-1": 2.5},
		},

		"value1-1": {
			metricName: metricName,
			lvMap:      map[string]string{"label1": "value1-1"},
			labelName:  "label2",

			wantCounterValues: map[string]float64{"value2-0": 3.5, "value2-1": 4.5},
		},

		"value1-1-value2-0-none": {
			metricName: metricName,
			lvMap:      map[string]string{"label1": "value1-1", "label2": "value2-0"},
			labelName:  "none",

			wantCounterValues: map[string]float64{},
		},

		"value1-0-value2-0-one": {
			metricName: metricName,
			lvMap:      map[string]string{"label1": "value1-0", "label2": "value2-0"},
			labelName:  "label2",

			wantCounterValues: map[string]float64{"value2-0": 1.5},
		},
	}
	for name, tt := range tests {
		t.Run(name, func(t *testing.T) {
			// CounterVec has two labels defined.
			labels := []string{"label1", "label2"}
			counterOpts := &metrics.CounterOpts{
				Namespace: "namespace",
				Name:      "metric_test_name",
				Subsystem: "subsystem",
				Help:      "counter help message",
			}
			vec := metrics.NewCounterVec(counterOpts, labels)
			// Use local registry
			var registry = metrics.NewKubeRegistry()
			var gather metrics.Gatherer = registry
			registry.MustRegister(vec)
			// Observe two metrics with same value for label1 but different value of label2.
			vec.WithLabelValues("value1-0", "value2-0").Add(1.5)
			vec.WithLabelValues("value1-0", "value2-1").Add(2.5)
			vec.WithLabelValues("value1-1", "value2-0").Add(3.5)
			vec.WithLabelValues("value1-1", "value2-1").Add(4.5)

			// The check for empty metric apparently cannot be tested: registering
			// a NewCounterVec with no values has the affect that it doesn't get
			// returned, leading to "not found".

			counterValues, err := GetCounterValuesFromGatherer(gather, tt.metricName, tt.lvMap, tt.labelName)
			if err != nil {
				if tt.wantErr != "" && !strings.Contains(err.Error(), tt.wantErr) {
					t.Errorf("expected error %q, got instead: %v", tt.wantErr, err)
				}
				return
			}
			if tt.wantErr != "" {
				t.Fatalf("expected error %q, got none", tt.wantErr)
			}

			if diff := cmp.Diff(tt.wantCounterValues, counterValues); diff != "" {
				t.Errorf("Got unexpected HistogramVec (-want +got):\n%s", diff)
			}
		})
	}
}

func TestHistogram_Quantile_NativeHistogram(t *testing.T) {
	tests := map[string]struct {
		samples []float64
	}{
		"uniform-distribution": {
			samples: func() []float64 {
				var s []float64
				for i := range 1000 {
					s = append(s, 0.000123+float64(i)*0.0000001)
				}
				return s
			}(),
		},
		"single-value": {
			samples: []float64{0.0005, 0.0005, 0.0005, 0.0005},
		},
		"wide-range": {
			samples: []float64{0.00001, 0.0001, 0.001, 0.01, 0.1, 1, 10},
		},
	}
	for name, tt := range tests {
		t.Run(name, func(t *testing.T) {
			hist := samples2NativeHistogram(tt.samples)
			if len(hist.GetPositiveSpan()) == 0 {
				t.Fatalf("expected native histogram data (PositiveSpan), got none")
			}

			sorted := append([]float64(nil), tt.samples...)
			sort.Float64s(sorted)
			min, max := sorted[0], sorted[len(sorted)-1]

			for _, q := range []float64{0.5, 0.9, 0.99} {
				got := hist.Quantile(q)
				// Native histograms give an approximation, but it must stay
				// within the range of the observed samples.
				if got < min*0.9 || got > max*1.1 {
					t.Errorf("Quantile(%v) = %v, want value within [%v, %v]", q, got, min, max)
				}
			}

			p50 := hist.Quantile(0.5)
			p90 := hist.Quantile(0.9)
			p99 := hist.Quantile(0.99)
			if len(tt.samples) > 1 && min != max && (p50 == p90 || p90 == p99) {
				t.Errorf("percentiles did not differentiate samples: p50=%v p90=%v p99=%v", p50, p90, p99)
			}
		})
	}
}

func TestHistogramVec_Quantile_NativeHistogram(t *testing.T) {
	tests := map[string]struct {
		samples [][]float64
	}{
		"duplicated-histograms": {
			samples: [][]float64{
				{0.0001, 0.0002, 0.0003, 0.0004},
				{0.0001, 0.0002, 0.0003, 0.0004},
			},
		},
		"different-ranges": {
			samples: [][]float64{
				{0.00001, 0.00002, 0.00003},
				{1, 2, 3},
			},
		},
		"overlapping-close-values": {
			// Several histograms observe values that fall into the same
			// native histogram buckets, which previously caused duplicate
			// (unmerged) buckets with identical bounds to be passed to
			// nonCumulativeBucketQuantile, skewing the within-bucket
			// interpolation.
			samples: [][]float64{
				{1.0, 1.01, 1.02, 1.03},
				{1.005, 1.015, 1.025, 1.035},
				{1.002, 1.012, 1.022, 1.032},
			},
		},
	}
	for name, tt := range tests {
		t.Run(name, func(t *testing.T) {
			var vec HistogramVec
			var all []float64
			for _, samples := range tt.samples {
				hist := samples2NativeHistogram(samples)
				vec = append(vec, &hist)
				all = append(all, samples...)
			}
			sort.Float64s(all)
			min, max := all[0], all[len(all)-1]

			var prev float64
			for _, q := range []float64{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99} {
				got := vec.Quantile(q)
				if got < min*0.9 || got > max*1.1 {
					t.Errorf("Quantile(%v) = %v, want value within [%v, %v]", q, got, min, max)
				}
				if got < prev {
					t.Errorf("Quantile(%v) = %v, want quantiles to be monotonically increasing, previous was %v", q, got, prev)
				}
				prev = got
			}
		})
	}
}
