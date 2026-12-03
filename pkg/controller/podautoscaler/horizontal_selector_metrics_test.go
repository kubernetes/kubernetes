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

package podautoscaler

import (
	"errors"
	"testing"

	"github.com/stretchr/testify/require"
	autoscalingv2 "k8s.io/api/autoscaling/v2"
	v1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/labels"
	corelisters "k8s.io/client-go/listers/core/v1"
	"k8s.io/client-go/tools/cache"
	"k8s.io/client-go/tools/record"
	"k8s.io/component-base/metrics/legacyregistry"
	"k8s.io/kubernetes/pkg/controller/podautoscaler/monitor"
	"k8s.io/kubernetes/pkg/controller/util/selectors"
)

func selectorObservationCounts(t *testing.T) map[string]uint64 {
	t.Helper()
	families, err := legacyregistry.DefaultGatherer.Gather()
	require.NoError(t, err)
	counts := map[string]uint64{}
	for _, family := range families {
		if family.GetName() != "horizontal_pod_autoscaler_controller_selector_validation_duration_seconds" {
			continue
		}
		for _, metric := range family.Metric {
			require.Len(t, metric.Label, 1, "selector observations must not include object-specific labels")
			require.Equal(t, "error", metric.Label[0].GetName())
			require.Contains(t, []string{"none", "internal"}, metric.Label[0].GetValue())
			counts[metric.Label[0].GetValue()] = metric.GetHistogram().GetSampleCount()
		}
	}
	return counts
}

func TestSelectorValidationMetrics(t *testing.T) {
	monitor.Register()
	for _, tc := range []struct {
		name      string
		selector  string
		deleted   bool
		overlap   bool
		listError bool
		wantError string
		wantLabel string
	}{
		{name: "success", selector: "app=test", wantLabel: "none"},
		{name: "empty selector", wantError: "selector is required", wantLabel: "internal"},
		{name: "invalid selector", selector: "invalid selector", wantError: "couldn't convert selector", wantLabel: "internal"},
		{name: "deleted HPA", selector: "app=test", deleted: true, wantError: "was deleted", wantLabel: "internal"},
		{name: "pod list error", selector: "app=test", listError: true, wantError: "pod cache unavailable", wantLabel: "internal"},
		{name: "overlapping HPAs", selector: "app=test", overlap: true, wantError: "controlled by more than one HPA", wantLabel: "internal"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			indexer := cache.NewIndexer(cache.MetaNamespaceKeyFunc, cache.Indexers{cache.NamespaceIndex: cache.MetaNamespaceIndexFunc})
			require.NoError(t, indexer.Add(&v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "pod", Namespace: "default", Labels: map[string]string{"app": "test"}}}))
			c := &HorizontalController{
				podLister:       corelisters.NewPodLister(indexer),
				selectorTracker: newHPASelectorStore(),
				eventRecorder:   record.NewFakeRecorder(10),
				monitor:         monitor.New(),
			}
			hpa := &autoscalingv2.HorizontalPodAutoscaler{ObjectMeta: metav1.ObjectMeta{Name: "hpa", Namespace: "default"}}
			if !tc.deleted {
				c.selectorTracker.PutIfAbsent("default", selectors.Key{Name: "hpa", Namespace: "default"}, labels.Nothing())
			}
			if tc.overlap {
				c.selectorTracker.PutIfAbsent("default", selectors.Key{Name: "other-hpa", Namespace: "default"}, labels.SelectorFromSet(labels.Set{"app": "test"}))
			}
			if tc.listError {
				c.podLister = failingSelectorPodLister{PodLister: c.podLister}
			}

			before := selectorObservationCounts(t)
			parsed, err := c.validateAndParseSelector(hpa, tc.selector)
			if tc.wantError == "" {
				require.NoError(t, err)
				require.Equal(t, "app=test", parsed.String())
			} else {
				require.ErrorContains(t, err, tc.wantError)
			}
			after := selectorObservationCounts(t)
			for _, label := range []string{"none", "internal"} {
				want := uint64(0)
				if label == tc.wantLabel {
					want = 1
				}
				require.Equal(t, want, after[label]-before[label], "observations with error=%s", label)
			}
		})
	}
}

type failingSelectorPodLister struct {
	corelisters.PodLister
}

func (l failingSelectorPodLister) Pods(namespace string) corelisters.PodNamespaceLister {
	return failingSelectorPodNamespaceLister{PodNamespaceLister: l.PodLister.Pods(namespace)}
}

type failingSelectorPodNamespaceLister struct {
	corelisters.PodNamespaceLister
}

func (failingSelectorPodNamespaceLister) List(labels.Selector) ([]*v1.Pod, error) {
	return nil, errors.New("pod cache unavailable")
}
