/*
Copyright 2014 The Kubernetes Authors.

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

package cacher

import (
	"context"
	"fmt"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	v1 "k8s.io/api/core/v1"
	apiequality "k8s.io/apimachinery/pkg/api/equality"
	"k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/fields"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/apimachinery/pkg/watch"
	"k8s.io/apiserver/pkg/features"
	"k8s.io/apiserver/pkg/storage"
	"k8s.io/apiserver/pkg/storage/cacher/metrics"
	"k8s.io/apiserver/pkg/storage/cacher/progress"
	"k8s.io/apiserver/pkg/storage/cacher/store"
	cachertesting "k8s.io/apiserver/pkg/storage/cacher/testing"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/client-go/tools/cache"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	k8smetrics "k8s.io/component-base/metrics"
	"k8s.io/component-base/metrics/testutil"
	"k8s.io/utils/clock"
	testingclock "k8s.io/utils/clock/testing"
)

func makeTestPod(name string, resourceVersion uint64) *v1.Pod {
	return makeTestPodDetails(name, resourceVersion, "some-node", map[string]string{"k8s-app": "my-app"})
}

func makeTestPodDetails(name string, resourceVersion uint64, nodeName string, labels map[string]string) *v1.Pod {
	return &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Namespace:       "ns",
			Name:            name,
			ResourceVersion: strconv.FormatUint(resourceVersion, 10),
			Labels:          labels,
		},
		Spec: v1.PodSpec{
			NodeName: nodeName,
		},
	}
}

func makeTestStoreElement(pod *v1.Pod) *store.Element {
	return &store.Element{
		Key:    "/prefix/ns/" + pod.Name,
		Object: pod,
		Labels: labels.Set(pod.Labels),
		Fields: fields.Set{"spec.nodeName": pod.Spec.NodeName},
	}
}

type testWatchCache struct {
	*watchCache

	bookmarkRevision chan int64
	stopCh           chan struct{}
}

func (w *testWatchCache) getAllEventsSince(resourceVersion uint64, opts storage.ListOptions) ([]*watchCacheEvent, error) {
	cacheInterval, err := w.getCacheIntervalForEvents(resourceVersion, opts)
	if err != nil {
		return nil, err
	}

	result := []*watchCacheEvent{}
	for event, err := range cacheInterval.All() {
		if err != nil {
			return nil, err
		}
		result = append(result, event)
	}

	return result, nil
}

func (w *testWatchCache) getCacheIntervalForEvents(resourceVersion uint64, opts storage.ListOptions) (*watchCacheInterval, error) {
	w.RLock()
	defer w.RUnlock()

	return w.getAllEventsSinceLocked(resourceVersion, "", opts, nil)
}

// newTestWatchCache just adds a fake clock.
func newTestWatchCache(capacity int, eventFreshDuration time.Duration, indexers *cache.Indexers) *testWatchCache {
	keyFunc := func(obj runtime.Object) (string, error) {
		return storage.NamespaceKeyFunc("/prefix/", obj)
	}
	getAttrsFunc := func(obj runtime.Object) (labels.Set, fields.Set, error) {
		pod, ok := obj.(*v1.Pod)
		if !ok {
			return nil, nil, fmt.Errorf("not a pod")
		}
		return labels.Set(pod.Labels), fields.Set{"spec.nodeName": pod.Spec.NodeName}, nil
	}
	versioner := storage.APIObjectVersioner{}
	mockHandler := func(*watchCacheEvent) {}
	wc := &testWatchCache{}
	wc.bookmarkRevision = make(chan int64, 1)
	wc.stopCh = make(chan struct{})
	pr := progress.NewConditionalProgressRequester(wc.RequestWatchProgress, &immediateTickerFactory{}, nil)
	go pr.Run(wc.stopCh)
	getCurrentRV := func(context.Context) (uint64, error) {
		wc.RLock()
		defer wc.RUnlock()
		return wc.resourceVersion, nil
	}
	var err error
	wc.watchCache, err = newWatchCache(keyFunc, mockHandler, getAttrsFunc, versioner, indexers, testingclock.NewFakeClock(time.Now()), eventFreshDuration, 0, schema.GroupResource{Resource: "pods"}, pr, getCurrentRV)
	if err != nil {
		panic(err)
	}
	go wc.freshness.Run(wc.stopCh)
	// To preserve behavior of tests that assume a given capacity,
	// resize it to th expected size.
	wc.history.capacity = capacity
	wc.history.cache = make([]*watchCacheEvent, capacity)
	wc.history.lowerBoundCapacity = min(capacity, defaultLowerBoundCapacity)
	wc.history.upperBoundCapacity = max(capacity, defaultUpperBoundCapacity)

	return wc
}

type immediateTickerFactory struct{}

func (t *immediateTickerFactory) NewTimer(d time.Duration) clock.Timer {
	timer := immediateTicker{
		c: make(chan time.Time),
	}
	timer.Reset(d)
	return &timer
}

type immediateTicker struct {
	c chan time.Time
}

func (t *immediateTicker) Reset(d time.Duration) (active bool) {
	select {
	case <-t.c:
		active = true
	default:
	}
	go func() {
		t.c <- time.Now()
	}()
	return active
}

func (t *immediateTicker) C() <-chan time.Time {
	return t.c
}

func (t *immediateTicker) Stop() bool {
	select {
	case <-t.c:
		return true
	default:
		return false
	}
}

func (w *testWatchCache) RequestWatchProgress(ctx context.Context) error {
	go func() {
		select {
		case rev := <-w.bookmarkRevision:
			w.UpdateResourceVersion(fmt.Sprintf("%d", rev))
		case <-ctx.Done():
			return
		}
	}()
	return nil
}

func (w *testWatchCache) Stop() {
	close(w.stopCh)
}

func TestWatchCacheBasic(t *testing.T) {
	s := newTestWatchCache(2, DefaultEventFreshDuration, &cache.Indexers{})
	defer s.Stop()

	// Test Add/Update/Delete.
	pod1 := makeTestPod("pod", 1)
	if err := s.Add(pod1); err != nil {
		t.Errorf("unexpected error: %v", err)
	}
	if item, ok, _ := s.storage.LatestSnapshot().GetByKey("/prefix/ns/pod"); !ok {
		t.Errorf("didn't find pod")
	} else {
		expected := makeTestStoreElement(makeTestPod("pod", 1))
		if !apiequality.Semantic.DeepEqual(expected, item) {
			t.Errorf("expected %v, got %v", expected, item)
		}
	}
	pod2 := makeTestPod("pod", 2)
	if err := s.Update(pod2); err != nil {
		t.Errorf("unexpected error: %v", err)
	}
	if item, ok, _ := s.storage.LatestSnapshot().GetByKey("/prefix/ns/pod"); !ok {
		t.Errorf("didn't find pod")
	} else {
		expected := makeTestStoreElement(makeTestPod("pod", 2))
		if !apiequality.Semantic.DeepEqual(expected, item) {
			t.Errorf("expected %v, got %v", expected, item)
		}
	}
	pod3 := makeTestPod("pod", 3)
	if err := s.Delete(pod3); err != nil {
		t.Errorf("unexpected error: %v", err)
	}
	if _, ok, _ := s.storage.LatestSnapshot().GetByKey("/prefix/ns/pod"); ok {
		t.Errorf("found pod")
	}

	// Test List.
	s.Add(makeTestPod("pod1", 4))
	s.Add(makeTestPod("pod2", 5))
	s.Add(makeTestPod("pod3", 6))
	{
		expected := map[string]store.Element{
			"/prefix/ns/pod1": *makeTestStoreElement(makeTestPod("pod1", 4)),
			"/prefix/ns/pod2": *makeTestStoreElement(makeTestPod("pod2", 5)),
			"/prefix/ns/pod3": *makeTestStoreElement(makeTestPod("pod3", 6)),
		}
		items := make(map[string]store.Element)
		for elem, err := range s.storage.LatestSnapshot().RangePrefix("", "").All() {
			if err != nil {
				t.Fatal(err)
			}
			items[elem.Key] = *elem
		}
		if !apiequality.Semantic.DeepEqual(expected, items) {
			t.Errorf("expected %v, got %v", expected, items)
		}
	}

	// Test Replace.
	s.Replace([]interface{}{
		makeTestPod("pod4", 7),
		makeTestPod("pod5", 8),
	}, "8")
	{
		expected := map[string]store.Element{
			"/prefix/ns/pod4": *makeTestStoreElement(makeTestPod("pod4", 7)),
			"/prefix/ns/pod5": *makeTestStoreElement(makeTestPod("pod5", 8)),
		}
		items := make(map[string]store.Element)
		for elem, err := range s.storage.LatestSnapshot().RangePrefix("", "").All() {
			if err != nil {
				t.Fatal(err)
			}
			items[elem.Key] = *elem
		}
		if !apiequality.Semantic.DeepEqual(expected, items) {
			t.Errorf("expected %v, got %v", expected, items)
		}
	}
}

func TestEvents(t *testing.T) {
	store := newTestWatchCache(5, DefaultEventFreshDuration, &cache.Indexers{})
	defer store.Stop()

	// no dynamic-size cache to fit old tests.
	store.history.lowerBoundCapacity = 5
	store.history.upperBoundCapacity = 5

	store.Add(makeTestPod("pod", 3))

	// Test for Added event.
	{
		_, err := store.getAllEventsSince(1, storage.ListOptions{Predicate: storage.Everything})
		if err == nil {
			t.Errorf("expected error too old")
		}
		if _, ok := err.(*errors.StatusError); !ok {
			t.Errorf("expected error to be of type StatusError")
		}
	}
	{
		result, err := store.getAllEventsSince(2, storage.ListOptions{Predicate: storage.Everything})
		if err != nil {
			t.Errorf("unexpected error: %v", err)
		}
		if len(result) != 1 {
			t.Fatalf("unexpected events: %v", result)
		}
		if result[0].Type != watch.Added {
			t.Errorf("unexpected event type: %v", result[0].Type)
		}
		pod := makeTestPod("pod", uint64(3))
		if !apiequality.Semantic.DeepEqual(pod, result[0].Object) {
			t.Errorf("unexpected item: %v, expected: %v", result[0].Object, pod)
		}
		if result[0].PrevObject != nil {
			t.Errorf("unexpected item: %v", result[0].PrevObject)
		}
	}

	store.Update(makeTestPod("pod", 4))
	store.Update(makeTestPod("pod", 5))

	// Test with not full cache.
	{
		_, err := store.getAllEventsSince(1, storage.ListOptions{Predicate: storage.Everything})
		if err == nil {
			t.Errorf("expected error too old")
		}
	}
	{
		result, err := store.getAllEventsSince(3, storage.ListOptions{Predicate: storage.Everything})
		if err != nil {
			t.Errorf("unexpected error: %v", err)
		}
		if len(result) != 2 {
			t.Fatalf("unexpected events: %v", result)
		}
		for i := 0; i < 2; i++ {
			if result[i].Type != watch.Modified {
				t.Errorf("unexpected event type: %v", result[i].Type)
			}
			pod := makeTestPod("pod", uint64(i+4))
			if !apiequality.Semantic.DeepEqual(pod, result[i].Object) {
				t.Errorf("unexpected item: %v, expected: %v", result[i].Object, pod)
			}
			prevPod := makeTestPod("pod", uint64(i+3))
			if !apiequality.Semantic.DeepEqual(prevPod, result[i].PrevObject) {
				t.Errorf("unexpected item: %v, expected: %v", result[i].PrevObject, prevPod)
			}
		}
	}

	for i := 6; i < 10; i++ {
		store.Update(makeTestPod("pod", uint64(i)))
	}

	// Test with full cache - there should be elements from 5 to 9.
	{
		_, err := store.getAllEventsSince(3, storage.ListOptions{Predicate: storage.Everything})
		if err == nil {
			t.Errorf("expected error too old")
		}
	}
	{
		result, err := store.getAllEventsSince(4, storage.ListOptions{Predicate: storage.Everything})
		if err != nil {
			t.Errorf("unexpected error: %v", err)
		}
		if len(result) != 5 {
			t.Fatalf("unexpected events: %v", result)
		}
		for i := 0; i < 5; i++ {
			pod := makeTestPod("pod", uint64(i+5))
			if !apiequality.Semantic.DeepEqual(pod, result[i].Object) {
				t.Errorf("unexpected item: %v, expected: %v", result[i].Object, pod)
			}
		}
	}

	// Test for delete event.
	store.Delete(makeTestPod("pod", uint64(10)))

	{
		result, err := store.getAllEventsSince(9, storage.ListOptions{Predicate: storage.Everything})
		if err != nil {
			t.Errorf("unexpected error: %v", err)
		}
		if len(result) != 1 {
			t.Fatalf("unexpected events: %v", result)
		}
		if result[0].Type != watch.Deleted {
			t.Errorf("unexpected event type: %v", result[0].Type)
		}
		pod := makeTestPod("pod", uint64(10))
		if !apiequality.Semantic.DeepEqual(pod, result[0].Object) {
			t.Errorf("unexpected item: %v, expected: %v", result[0].Object, pod)
		}
		prevPod := makeTestPod("pod", uint64(9))
		if !apiequality.Semantic.DeepEqual(prevPod, result[0].PrevObject) {
			t.Errorf("unexpected item: %v, expected: %v", result[0].PrevObject, prevPod)
		}
	}
}

func TestMarker(t *testing.T) {
	store := newTestWatchCache(3, DefaultEventFreshDuration, &cache.Indexers{})
	defer store.Stop()

	// First thing that is called when propagated from storage is Replace.
	store.Replace([]interface{}{
		makeTestPod("pod1", 5),
		makeTestPod("pod2", 9),
	}, "9")

	_, err := store.getAllEventsSince(8, storage.ListOptions{Predicate: storage.Everything})
	if err == nil || !strings.Contains(err.Error(), "too old resource version") {
		t.Errorf("unexpected error: %v", err)
	}
	// Getting events from 8 should return no events,
	// even though there is a marker there.
	result, err := store.getAllEventsSince(9, storage.ListOptions{Predicate: storage.Everything})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(result) != 0 {
		t.Errorf("unexpected result: %#v, expected no events", result)
	}

	pod := makeTestPod("pods", 12)
	store.Add(pod)
	// Getting events from 8 should still work and return one event.
	result, err = store.getAllEventsSince(9, storage.ListOptions{Predicate: storage.Everything})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(result) != 1 || !apiequality.Semantic.DeepEqual(result[0].Object, pod) {
		t.Errorf("unexpected result: %#v, expected %v", result, pod)
	}
}

func testIndexers() *cache.Indexers {
	return &cache.Indexers{
		"l:label": func(obj interface{}) ([]string, error) {
			pod, ok := obj.(*v1.Pod)
			if !ok {
				return nil, fmt.Errorf("not a pod %#v", obj)
			}
			if value, ok := pod.Labels["label"]; ok {
				return []string{value}, nil
			}
			return nil, nil
		},
		"f:spec.nodeName": func(obj interface{}) ([]string, error) {
			pod, ok := obj.(*v1.Pod)
			if !ok {
				return nil, fmt.Errorf("not a pod %#v", obj)
			}
			return []string{pod.Spec.NodeName}, nil
		},
	}
}

func TestWaitUntilFreshAndGetList(t *testing.T) {
	ctx := t.Context()
	s := newTestWatchCache(3, DefaultEventFreshDuration, testIndexers())
	t.Cleanup(s.Stop)
	s.config.getCurrentRV = func(context.Context) (uint64, error) {
		return 5, nil
	}

	pod1 := makeTestPodDetails("pod1", 2, "node1", map[string]string{"label": "value1"})
	pod2 := makeTestPodDetails("pod2", 3, "node1", map[string]string{"label": "value1"})
	pod3 := makeTestPodDetails("pod3", 5, "node2", map[string]string{"label": "value2"})

	continueNegativeRV, err := storage.EncodeContinue("/prefix/ns/pod1\x00", "/prefix/", -1)
	require.NoError(t, err)
	continueExactRV, err := storage.EncodeContinue("/prefix/ns/pod1\x00", "/prefix/", 5)
	require.NoError(t, err)

	var wg sync.WaitGroup
	t.Cleanup(wg.Wait)
	// In background, update the store.
	wg.Go(func() {
		s.Add(pod1)
		s.Add(pod2)
		s.Add(pod3)
	})

	tests := []struct {
		name        string
		rv          string
		rvMatch     metav1.ResourceVersionMatch
		prefix      string
		recursive   bool
		pred        storage.SelectionPredicate
		expectedOut []*v1.Pod
		expectRV    uint64
		expectIndex string
	}{
		{
			name:        "list by empty MatchValues",
			prefix:      "/prefix/",
			recursive:   true,
			rv:          "5",
			pred:        storage.Everything,
			expectedOut: []*v1.Pod{pod1, pod2, pod3},
			expectRV:    5,
		},
		{
			name:      "list by label index",
			prefix:    "/prefix/",
			recursive: true,
			rv:        "5",
			pred: storage.SelectionPredicate{
				Label: labels.SelectorFromSet(map[string]string{
					"label": "value1",
				}),
				Field: fields.SelectorFromSet(map[string]string{
					"spec.nodeName": "node2",
				}),
				IndexLabels: []string{"label"},
			},
			expectedOut: []*v1.Pod{pod1, pod2},
			expectRV:    5,
			expectIndex: "l:label",
		},
		{
			name:      "list with spec.nodeName index",
			prefix:    "/prefix/",
			recursive: true,
			rv:        "5",
			pred: storage.SelectionPredicate{
				Label: labels.SelectorFromSet(map[string]string{
					"not-exist-label": "whatever",
				}),
				Field: fields.SelectorFromSet(map[string]string{
					"spec.nodeName": "node2",
				}),
				IndexFields: []string{"spec.nodeName"},
			},
			expectedOut: []*v1.Pod{pod3},
			expectRV:    5,
			expectIndex: "f:spec.nodeName",
		},
		{
			name:      "list with index not exists",
			prefix:    "/prefix/",
			recursive: true,
			rv:        "5",
			pred: storage.SelectionPredicate{
				Label: labels.SelectorFromSet(map[string]string{
					"not-exist-label": "whatever",
				}),
				Field:       fields.Everything(),
				IndexLabels: []string{"label"},
			},
			expectedOut: []*v1.Pod{pod1, pod2, pod3},
			expectRV:    5,
		},
		{
			name:      "list with spec.nodeName index and negative-RV continue",
			prefix:    "/prefix/",
			recursive: true,
			pred: storage.SelectionPredicate{
				Label:       labels.Everything(),
				Field:       fields.SelectorFromSet(map[string]string{"spec.nodeName": "node1"}),
				IndexFields: []string{"spec.nodeName"},
				Continue:    continueNegativeRV,
			},
			expectedOut: []*v1.Pod{pod2},
			expectRV:    5,
			expectIndex: "f:spec.nodeName",
		},
		{
			name:      "list with spec.nodeName index and positive-RV continue",
			prefix:    "/prefix/",
			recursive: true,
			pred: storage.SelectionPredicate{
				Label:       labels.Everything(),
				Field:       fields.SelectorFromSet(map[string]string{"spec.nodeName": "node1"}),
				IndexFields: []string{"spec.nodeName"},
				Continue:    continueExactRV,
			},
			expectedOut: []*v1.Pod{pod2, pod3},
			expectRV:    5,
			expectIndex: "",
		},
		{
			name:        "non-recursive consistent get by key",
			prefix:      "/prefix/ns/pod2",
			pred:        storage.Everything,
			expectedOut: []*v1.Pod{pod2},
			expectRV:    5,
		},
		{
			name:        "non-recursive missing key",
			prefix:      "/prefix/ns/missing",
			rv:          "5",
			pred:        storage.Everything,
			expectedOut: []*v1.Pod{},
			expectRV:    5,
		},
		{
			name:   "non-recursive ignores continue and index",
			prefix: "/prefix/ns/pod1",
			rv:     "5",
			pred: storage.SelectionPredicate{
				Label:       labels.Everything(),
				Field:       fields.SelectorFromSet(map[string]string{"spec.nodeName": "node1"}),
				IndexFields: []string{"spec.nodeName"},
				Continue:    continueExactRV,
			},
			expectedOut: []*v1.Pod{pod1},
			expectRV:    5,
			expectIndex: "",
		},
		{
			name:   "non-recursive with limit uses NotOlderThan instead of legacy exact",
			prefix: "/prefix/ns/pod3",
			rv:     "4",
			pred: storage.SelectionPredicate{
				Label: labels.Everything(),
				Field: fields.Everything(),
				Limit: 1,
			},
			expectedOut: []*v1.Pod{pod3},
			expectRV:    5,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			opts := storage.ListOptions{
				ResourceVersion:      tt.rv,
				ResourceVersionMatch: tt.rvMatch,
				Predicate:            tt.pred,
				Recursive:            tt.recursive,
			}
			resp, indexUsed, err := s.WaitUntilFreshAndGetList(ctx, tt.prefix, opts)
			require.NoError(t, err)
			require.Equal(t, tt.expectRV, resp.ResourceVersion)
			require.Equal(t, tt.expectIndex, indexUsed)

			var expectedElements []*store.Element
			for _, pod := range tt.expectedOut {
				expectedElements = append(expectedElements, makeTestStoreElement(pod))
			}
			require.Equal(t, expectedElements, itemsFromListResp(t, resp))
		})
	}
}

func TestWaitUntilFreshAndListFromCache(t *testing.T) {
	cachertesting.ForceRequestWatchProgressSupport(t)
	ctx := context.Background()
	store := newTestWatchCache(3, DefaultEventFreshDuration, &cache.Indexers{})
	defer store.Stop()
	// In background, update the store.
	go func() {
		store.Add(makeTestPod("pod1", 2))
		store.bookmarkRevision <- 3
	}()

	// list from future revision. Requires watch cache to request bookmark to get it.
	resp, indexUsed, err := store.WaitUntilFreshAndGetList(ctx, "/prefix/", storage.ListOptions{ResourceVersion: "3", Recursive: true, Predicate: storage.Everything})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if resp.ResourceVersion != 3 {
		t.Errorf("unexpected resourceVersion: %v, expected: 6", resp.ResourceVersion)
	}
	if len(itemsFromListResp(t, resp)) != 1 {
		t.Errorf("unexpected list returned: %#v", resp)
	}
	if indexUsed != "" {
		t.Errorf("Used index %q but expected none to be used", indexUsed)
	}
}

func TestWaitUntilFreshAndGet(t *testing.T) {
	ctx := context.Background()
	for _, rv := range []string{"", "5"} {
		t.Run(fmt.Sprintf("resourceVersion=%q", rv), func(t *testing.T) {
			store := newTestWatchCache(3, DefaultEventFreshDuration, &cache.Indexers{})
			defer store.Stop()
			store.config.getCurrentRV = func(context.Context) (uint64, error) {
				return 5, nil
			}

			// In background, update the store.
			go func() {
				store.Add(makeTestPod("foo", 2))
				store.Add(makeTestPod("bar", 5))
			}()

			obj, exists, resourceVersion, err := store.WaitUntilFreshAndGet(ctx, rv, "/prefix/ns/bar")
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if resourceVersion != 5 {
				t.Errorf("unexpected resourceVersion: %v, expected: 5", resourceVersion)
			}
			if !exists {
				t.Fatalf("no results returned: %#v", obj)
			}
			expected := makeTestStoreElement(makeTestPod("bar", 5))
			if !apiequality.Semantic.DeepEqual(expected, obj) {
				t.Errorf("expected %v, got %v", expected, obj)
			}
		})
	}
}

func TestWaitUntilFreshAndListTimeout(t *testing.T) {
	ctx := context.Background()
	store := newTestWatchCache(3, DefaultEventFreshDuration, &cache.Indexers{})
	defer store.Stop()
	fc := store.config.clock.(*testingclock.FakeClock)
	done := make(chan struct{})
	defer close(done)

	// In background, step clock after the below call starts the timer.
	go func() {
		for !fc.HasWaiters() {
			time.Sleep(time.Millisecond)
		}
		store.Add(makeTestPod("foo", 2))
		store.bookmarkRevision <- 3
		fc.Step(blockTimeout)

		// Add an object to make sure the test would
		// eventually fail instead of just waiting
		// forever.
		select {
		case <-done:
			return
		case <-time.After(30 * time.Second):
			store.Add(makeTestPod("bar", 4))
		}
	}()

	_, _, err := store.WaitUntilFreshAndGetList(ctx, "", storage.ListOptions{ResourceVersion: "4", Predicate: storage.Everything})
	if !errors.IsTimeout(err) {
		t.Errorf("expected timeout error but got: %v", err)
	}
	if !storage.IsTooLargeResourceVersion(err) {
		t.Errorf("expected 'Too large resource version' cause in error but got: %v", err)
	}
}

type testLW struct {
	ListFunc  func(options metav1.ListOptions) (runtime.Object, error)
	WatchFunc func(options metav1.ListOptions) (watch.Interface, error)
}

func (t *testLW) List(options metav1.ListOptions) (runtime.Object, error) {
	return t.ListFunc(options)
}
func (t *testLW) Watch(options metav1.ListOptions) (watch.Interface, error) {
	return t.WatchFunc(options)
}

func TestReflectorForWatchCache(t *testing.T) {
	ctx := context.Background()
	store := newTestWatchCache(5, DefaultEventFreshDuration, &cache.Indexers{})
	defer store.Stop()

	{
		resp, _, err := store.WaitUntilFreshAndGetList(ctx, "", storage.ListOptions{ResourceVersion: "", Recursive: true, Predicate: storage.Everything})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if resp.ResourceVersion != 0 {
			t.Errorf("unexpected resource version: %d", resp.ResourceVersion)
		}
	}

	lw := &testLW{
		WatchFunc: func(_ metav1.ListOptions) (watch.Interface, error) {
			fw := watch.NewFake()
			go fw.Stop()
			return fw, nil
		},
		ListFunc: func(options metav1.ListOptions) (runtime.Object, error) {
			return &v1.PodList{ListMeta: metav1.ListMeta{ResourceVersion: "10"}}, nil
		},
	}
	r := cache.NewReflector(lw, &v1.Pod{}, store, 0)
	r.ListAndWatch(wait.NeverStop)

	{
		resp, _, err := store.WaitUntilFreshAndGetList(ctx, "", storage.ListOptions{ResourceVersion: "10", Recursive: true, Predicate: storage.Everything})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if resp.ResourceVersion != 10 {
			t.Errorf("unexpected resource version: %d", resp.ResourceVersion)
		}
	}
}

func TestDynamicCache(t *testing.T) {
	tests := []struct {
		name          string
		eventCount    int
		cacheCapacity int
		startIndex    int
		// interval is time duration between adjacent events.
		lowerBoundCapacity int
		upperBoundCapacity int
		interval           time.Duration
		expectCapacity     int
		expectStartIndex   int
	}{
		{
			name:               "[capacity not equals 4*n] events inside DefaultEventFreshDuration cause cache expanding",
			eventCount:         5,
			cacheCapacity:      5,
			lowerBoundCapacity: 5 / 2,
			upperBoundCapacity: 5 * 2,
			interval:           DefaultEventFreshDuration / 6,
			expectCapacity:     10,
			expectStartIndex:   0,
		},
		{
			name:               "[capacity not equals 4*n] events outside DefaultEventFreshDuration without change cache capacity",
			eventCount:         5,
			cacheCapacity:      5,
			lowerBoundCapacity: 5 / 2,
			upperBoundCapacity: 5 * 2,
			interval:           DefaultEventFreshDuration / 4,
			expectCapacity:     5,
			expectStartIndex:   0,
		},
		{
			name:               "[capacity not equals 4*n] quarter of recent events outside DefaultEventFreshDuration cause cache shrinking",
			eventCount:         5,
			cacheCapacity:      5,
			lowerBoundCapacity: 5 / 2,
			upperBoundCapacity: 5 * 2,
			interval:           DefaultEventFreshDuration + time.Second,
			expectCapacity:     2,
			expectStartIndex:   3,
		},
		{
			name:               "[capacity not equals 4*n] quarter of recent events outside DefaultEventFreshDuration cause cache shrinking with given lowerBoundCapacity",
			eventCount:         5,
			cacheCapacity:      5,
			lowerBoundCapacity: 3,
			upperBoundCapacity: 5 * 2,
			interval:           DefaultEventFreshDuration + time.Second,
			expectCapacity:     3,
			expectStartIndex:   2,
		},
		{
			name:               "[capacity not equals 4*n] events inside DefaultEventFreshDuration cause cache expanding with given upperBoundCapacity",
			eventCount:         5,
			cacheCapacity:      5,
			lowerBoundCapacity: 5 / 2,
			upperBoundCapacity: 8,
			interval:           DefaultEventFreshDuration / 6,
			expectCapacity:     8,
			expectStartIndex:   0,
		},
		{
			name:               "[capacity not equals 4*n] [startIndex not equal 0] events inside DefaultEventFreshDuration cause cache expanding",
			eventCount:         5,
			cacheCapacity:      5,
			startIndex:         3,
			lowerBoundCapacity: 5 / 2,
			upperBoundCapacity: 5 * 2,
			interval:           DefaultEventFreshDuration / 6,
			expectCapacity:     10,
			expectStartIndex:   3,
		},
		{
			name:               "[capacity not equals 4*n] [startIndex not equal 0] events outside DefaultEventFreshDuration without change cache capacity",
			eventCount:         5,
			cacheCapacity:      5,
			startIndex:         3,
			lowerBoundCapacity: 5 / 2,
			upperBoundCapacity: 5 * 2,
			interval:           DefaultEventFreshDuration / 4,
			expectCapacity:     5,
			expectStartIndex:   3,
		},
		{
			name:               "[capacity not equals 4*n] [startIndex not equal 0] quarter of recent events outside DefaultEventFreshDuration cause cache shrinking",
			eventCount:         5,
			cacheCapacity:      5,
			startIndex:         3,
			lowerBoundCapacity: 5 / 2,
			upperBoundCapacity: 5 * 2,
			interval:           DefaultEventFreshDuration + time.Second,
			expectCapacity:     2,
			expectStartIndex:   6,
		},
		{
			name:               "[capacity not equals 4*n] [startIndex not equal 0] quarter of recent events outside DefaultEventFreshDuration cause cache shrinking with given lowerBoundCapacity",
			eventCount:         5,
			cacheCapacity:      5,
			startIndex:         3,
			lowerBoundCapacity: 3,
			upperBoundCapacity: 5 * 2,
			interval:           DefaultEventFreshDuration + time.Second,
			expectCapacity:     3,
			expectStartIndex:   5,
		},
		{
			name:               "[capacity not equals 4*n] [startIndex not equal 0] events inside DefaultEventFreshDuration cause cache expanding with given upperBoundCapacity",
			eventCount:         5,
			cacheCapacity:      5,
			startIndex:         3,
			lowerBoundCapacity: 5 / 2,
			upperBoundCapacity: 8,
			interval:           DefaultEventFreshDuration / 6,
			expectCapacity:     8,
			expectStartIndex:   3,
		},
		{
			name:               "[capacity equals 4*n] events inside DefaultEventFreshDuration cause cache expanding",
			eventCount:         8,
			cacheCapacity:      8,
			lowerBoundCapacity: 8 / 2,
			upperBoundCapacity: 8 * 2,
			interval:           DefaultEventFreshDuration / 9,
			expectCapacity:     16,
			expectStartIndex:   0,
		},
		{
			name:               "[capacity equals 4*n] events outside DefaultEventFreshDuration without change cache capacity",
			eventCount:         8,
			cacheCapacity:      8,
			lowerBoundCapacity: 8 / 2,
			upperBoundCapacity: 8 * 2,
			interval:           DefaultEventFreshDuration / 8,
			expectCapacity:     8,
			expectStartIndex:   0,
		},
		{
			name:               "[capacity equals 4*n] quarter of recent events outside DefaultEventFreshDuration cause cache shrinking",
			eventCount:         8,
			cacheCapacity:      8,
			lowerBoundCapacity: 8 / 2,
			upperBoundCapacity: 8 * 2,
			interval:           DefaultEventFreshDuration/2 + time.Second,
			expectCapacity:     4,
			expectStartIndex:   4,
		},
		{
			name:               "[capacity equals 4*n] quarter of recent events outside DefaultEventFreshDuration cause cache shrinking with given lowerBoundCapacity",
			eventCount:         8,
			cacheCapacity:      8,
			lowerBoundCapacity: 7,
			upperBoundCapacity: 8 * 2,
			interval:           DefaultEventFreshDuration/2 + time.Second,
			expectCapacity:     7,
			expectStartIndex:   1,
		},
		{
			name:               "[capacity equals 4*n] events inside DefaultEventFreshDuration cause cache expanding with given upperBoundCapacity",
			eventCount:         8,
			cacheCapacity:      8,
			lowerBoundCapacity: 8 / 2,
			upperBoundCapacity: 10,
			interval:           DefaultEventFreshDuration / 9,
			expectCapacity:     10,
			expectStartIndex:   0,
		},
		{
			name:               "[capacity equals 4*n] [startIndex not equal 0] events inside DefaultEventFreshDuration cause cache expanding",
			eventCount:         8,
			cacheCapacity:      8,
			startIndex:         3,
			lowerBoundCapacity: 8 / 2,
			upperBoundCapacity: 8 * 2,
			interval:           DefaultEventFreshDuration / 9,
			expectCapacity:     16,
			expectStartIndex:   3,
		},
		{
			name:               "[capacity equals 4*n] [startIndex not equal 0] events outside DefaultEventFreshDuration without change cache capacity",
			eventCount:         8,
			cacheCapacity:      8,
			startIndex:         3,
			lowerBoundCapacity: 8 / 2,
			upperBoundCapacity: 8 * 2,
			interval:           DefaultEventFreshDuration / 8,
			expectCapacity:     8,
			expectStartIndex:   3,
		},
		{
			name:               "[capacity equals 4*n] [startIndex not equal 0] quarter of recent events outside DefaultEventFreshDuration cause cache shrinking",
			eventCount:         8,
			cacheCapacity:      8,
			startIndex:         3,
			lowerBoundCapacity: 8 / 2,
			upperBoundCapacity: 8 * 2,
			interval:           DefaultEventFreshDuration/2 + time.Second,
			expectCapacity:     4,
			expectStartIndex:   7,
		},
		{
			name:               "[capacity equals 4*n] [startIndex not equal 0] quarter of recent events outside DefaultEventFreshDuration cause cache shrinking with given lowerBoundCapacity",
			eventCount:         8,
			cacheCapacity:      8,
			startIndex:         3,
			lowerBoundCapacity: 7,
			upperBoundCapacity: 8 * 2,
			interval:           DefaultEventFreshDuration/2 + time.Second,
			expectCapacity:     7,
			expectStartIndex:   4,
		},
		{
			name:               "[capacity equals 4*n] [startIndex not equal 0] events inside DefaultEventFreshDuration cause cache expanding with given upperBoundCapacity",
			eventCount:         8,
			cacheCapacity:      8,
			startIndex:         3,
			lowerBoundCapacity: 8 / 2,
			upperBoundCapacity: 10,
			interval:           DefaultEventFreshDuration / 9,
			expectCapacity:     10,
			expectStartIndex:   3,
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			store := newTestWatchCache(test.cacheCapacity, DefaultEventFreshDuration, &cache.Indexers{})
			defer store.Stop()
			store.history.cache = make([]*watchCacheEvent, test.cacheCapacity)
			store.history.startIndex = test.startIndex
			store.history.lowerBoundCapacity = test.lowerBoundCapacity
			store.history.upperBoundCapacity = test.upperBoundCapacity
			loadEventWithDuration(store, test.eventCount, test.interval)
			nextInterval := store.config.clock.Now().Add(time.Duration(test.interval.Nanoseconds() * int64(test.eventCount)))
			store.history.resizeCacheLocked(nextInterval)
			if store.history.capacity != test.expectCapacity {
				t.Errorf("expect capacity %d, but get %d", test.expectCapacity, store.history.capacity)
			}

			// check cache's startIndex, endIndex and all elements.
			if store.history.startIndex != test.expectStartIndex {
				t.Errorf("expect startIndex %d, but get %d", test.expectStartIndex, store.history.startIndex)
			}
			if store.history.endIndex != test.startIndex+test.eventCount {
				t.Errorf("expect endIndex %d get %d", test.startIndex+test.eventCount, store.history.endIndex)
			}
			if !checkCacheElements(store) {
				t.Errorf("some elements locations in cache is wrong")
			}
		})
	}
}

func loadEventWithDuration(cache *testWatchCache, count int, interval time.Duration) {
	for i := 0; i < count; i++ {
		event := &watchCacheEvent{
			Key:        fmt.Sprintf("event-%d", i+cache.history.startIndex),
			RecordTime: cache.config.clock.Now().Add(time.Duration(interval.Nanoseconds() * int64(i))),
		}
		cache.history.cache[(i+cache.history.startIndex)%cache.history.capacity] = event
	}
	cache.history.endIndex = cache.history.startIndex + count
}

func checkCacheElements(cache *testWatchCache) bool {
	for i := cache.history.startIndex; i < cache.history.endIndex; i++ {
		location := i % cache.history.capacity
		if cache.history.cache[location].Key != fmt.Sprintf("event-%d", i) {
			return false
		}
	}
	return true
}

// TestShrinkIfIdleLocked covers the burst-then-quiesce case from
// https://github.com/kubernetes/kubernetes/issues/139250. resizeCacheLocked
// runs only from updateCache, and only while the ring is full, so a ring
// that grew during a burst and then stops receiving events never shrinks.
func TestShrinkIfIdleLocked(t *testing.T) {
	tests := []struct {
		name               string
		eventCount         int
		cacheCapacity      int
		startIndex         int
		lowerBoundCapacity int
		// interval is the time between adjacent loaded events.
		interval time.Duration
		// nowOffset is added to the timestamp of the last loaded event.
		nowOffset           time.Duration
		expectCapacity      int
		expectStartIndex    int
		expectEventsRemoved bool
	}{
		{
			name:               "burst subsides, ring not full: idle shrink reclaims capacity the event path cannot",
			eventCount:         2,
			cacheCapacity:      8,
			lowerBoundCapacity: 2,
			interval:           time.Second,
			nowOffset:          DefaultEventFreshDuration + time.Second,
			expectCapacity:     4,
			expectStartIndex:   0,
		},
		{
			name:               "partially filled wrapped ring does not move startIndex backwards",
			eventCount:         2,
			cacheCapacity:      8,
			startIndex:         5,
			lowerBoundCapacity: 2,
			interval:           time.Second,
			nowOffset:          DefaultEventFreshDuration + time.Second,
			expectCapacity:     4,
			expectStartIndex:   5,
		},
		{
			name:               "idle but still fresh: no shrink yet",
			eventCount:         2,
			cacheCapacity:      8,
			lowerBoundCapacity: 2,
			interval:           time.Second,
			nowOffset:          DefaultEventFreshDuration / 2,
			expectCapacity:     8,
			expectStartIndex:   0,
		},
		{
			name:               "empty ring shrinks toward the lower bound",
			eventCount:         0,
			cacheCapacity:      8,
			startIndex:         5,
			lowerBoundCapacity: 2,
			expectCapacity:     4,
			expectStartIndex:   5,
		},
		{
			name:               "already at lower bound: no-op",
			eventCount:         2,
			cacheCapacity:      2,
			lowerBoundCapacity: 2,
			interval:           time.Second,
			nowOffset:          DefaultEventFreshDuration * 10,
			expectCapacity:     2,
			expectStartIndex:   0,
		},
		{
			name:                "full idle ring shrinks by evicting stale events",
			eventCount:          8,
			cacheCapacity:       8,
			lowerBoundCapacity:  2,
			interval:            time.Second,
			nowOffset:           DefaultEventFreshDuration + time.Second,
			expectCapacity:      4,
			expectStartIndex:    4,
			expectEventsRemoved: true,
		},
		{
			name:                "wrapped full ring evicts the stale prefix without decreasing startIndex",
			eventCount:          8,
			cacheCapacity:       8,
			startIndex:          3,
			lowerBoundCapacity:  2,
			interval:            time.Second,
			nowOffset:           DefaultEventFreshDuration + time.Second,
			expectCapacity:      4,
			expectStartIndex:    7,
			expectEventsRemoved: true,
		},
		{
			name:                "partially stale ring halves but keeps every fresh event",
			eventCount:          6,
			cacheCapacity:       8,
			lowerBoundCapacity:  2,
			interval:            DefaultEventFreshDuration / 2,
			expectCapacity:      4,
			expectStartIndex:    2,
			expectEventsRemoved: true,
		},
		{
			name:                "halving would drop fresh events, so shrink only as far as the fresh suffix",
			eventCount:          8,
			cacheCapacity:       8,
			lowerBoundCapacity:  2,
			interval:            DefaultEventFreshDuration / 6,
			expectCapacity:      7,
			expectStartIndex:    1,
			expectEventsRemoved: true,
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			store := newTestWatchCache(test.cacheCapacity, DefaultEventFreshDuration, &cache.Indexers{})
			defer store.Stop()
			store.history.cache = make([]*watchCacheEvent, test.cacheCapacity)
			store.history.startIndex = test.startIndex
			store.history.lowerBoundCapacity = test.lowerBoundCapacity
			loadEventWithDuration(store, test.eventCount, test.interval)

			now := store.config.clock.Now().
				Add(time.Duration(test.interval.Nanoseconds() * int64(max(test.eventCount-1, 0)))).
				Add(test.nowOffset)

			if test.eventCount > 0 && test.eventCount < test.cacheCapacity {
				// The event-driven path refuses to resize a ring that is not full.
				store.history.resizeCacheLocked(now)
				if store.history.capacity != test.cacheCapacity {
					t.Fatalf("resizeCacheLocked changed capacity to %d on a ring that is not full", store.history.capacity)
				}
			}

			store.history.shrinkIfIdleLocked(now)

			if store.history.capacity != test.expectCapacity || len(store.history.cache) != test.expectCapacity {
				t.Errorf("expected capacity %d, got capacity %d and cache length %d", test.expectCapacity, store.history.capacity, len(store.history.cache))
			}
			if store.history.startIndex != test.expectStartIndex {
				t.Errorf("expected startIndex %d, got %d", test.expectStartIndex, store.history.startIndex)
			}
			if store.history.endIndex != test.startIndex+test.eventCount {
				t.Errorf("expected endIndex %d, got %d", test.startIndex+test.eventCount, store.history.endIndex)
			}
			if store.history.removedEventSinceRelist != test.expectEventsRemoved {
				t.Errorf("expected removedEventSinceRelist %v, got %v", test.expectEventsRemoved, store.history.removedEventSinceRelist)
			}
			if store.history.startIndex < test.startIndex {
				t.Errorf("startIndex decreased from %d to %d", test.startIndex, store.history.startIndex)
			}
			if !checkCacheElements(store) {
				t.Errorf("some elements' locations in cache are wrong after shrink")
			}
		})
	}
}

func TestShrinkIfIdleEvictsStaleHistory(t *testing.T) {
	store := newTestWatchCache(8, DefaultEventFreshDuration, &cache.Indexers{})
	defer store.Stop()
	store.history.lowerBoundCapacity = 2
	store.history.ResetLocked(10)
	loadEventWithDuration(store, 8, time.Second)
	for i := 0; i < 8; i++ {
		store.history.cache[i].ResourceVersion = uint64(11 + i)
	}
	if store.history.removedEventSinceRelist {
		t.Fatal("loading events into a non-evicting ring should not mark history removed")
	}

	now := store.config.clock.Now().Add(7 * time.Second).Add(DefaultEventFreshDuration + time.Second)
	if !store.history.shrinkIfIdleLocked(now) {
		t.Fatal("expected idle shrink to evict stale events from a full ring")
	}

	if store.history.capacity != 4 || store.history.startIndex != 4 {
		t.Fatalf("expected capacity 4 and startIndex 4, got capacity %d startIndex %d", store.history.capacity, store.history.startIndex)
	}
	if !store.history.removedEventSinceRelist {
		t.Fatal("evicting history must set removedEventSinceRelist, or a watch from the list RV silently skips events")
	}
	oldest, ok := store.history.oldestServableLocked()
	if !ok || oldest != 15 {
		t.Fatalf("expected oldest servable RV 15, got (%d, %v)", oldest, ok)
	}
	_, err := store.history.GetIntervalLocked(10, store.RLocker())
	if err == nil || err.Error() != "too old resource version: 10 (14)" {
		t.Fatalf("expected watch from the list RV to expire, got %v", err)
	}
	if err := store.history.checkResourceVersionLocked(14); err != nil {
		t.Fatalf("RV 14 is the last expired revision and must still be watchable: %v", err)
	}

	var got []uint64
	for event := range store.history.eventsAfterLocked(0) {
		got = append(got, event.ResourceVersion)
	}
	expected := []uint64{15, 16, 17, 18}
	if len(got) != len(expected) {
		t.Fatalf("expected remaining RVs %v, got %v", expected, got)
	}
	for i := range expected {
		if got[i] != expected[i] {
			t.Fatalf("expected remaining RVs %v, got %v", expected, got)
		}
	}
}

func TestShrinkIfIdleStepsDownUntilEventsFit(t *testing.T) {
	store := newTestWatchCache(16, DefaultEventFreshDuration, &cache.Indexers{})
	defer store.Stop()
	store.history.lowerBoundCapacity = 2
	store.history.startIndex = 2
	loadEventWithDuration(store, 3, time.Second)
	now := store.config.clock.Now().Add(2 * time.Second).Add(DefaultEventFreshDuration + time.Second)

	// 16 -> 8 -> 4, still room for 3 events, so startIndex stays put.
	for _, want := range []int{8, 4} {
		if store.history.shrinkIfIdleLocked(now) {
			t.Fatalf("capacity step to %d evicted events that still fit", want)
		}
		if store.history.capacity != want || store.history.startIndex != 2 {
			t.Fatalf("expected capacity %d and startIndex 2, got capacity %d startIndex %d", want, store.history.capacity, store.history.startIndex)
		}
	}
	// 4 -> 2 does not fit 3 events, so the oldest one is dropped.
	if !store.history.shrinkIfIdleLocked(now) {
		t.Fatal("expected the step to the lower bound to evict the event that no longer fits")
	}
	if store.history.capacity != 2 || store.history.startIndex != 3 || !store.history.removedEventSinceRelist {
		t.Fatalf("expected capacity 2, startIndex 3, events removed; got capacity %d startIndex %d removed %v", store.history.capacity, store.history.startIndex, store.history.removedEventSinceRelist)
	}
	if !checkCacheElements(store) {
		t.Fatal("cache elements were not preserved across the step-down")
	}
	// Another tick has nowhere left to go.
	if store.history.shrinkIfIdleLocked(now) || store.history.capacity != 2 || store.history.startIndex != 3 {
		t.Fatalf("expected no further shrink, got capacity %d startIndex %d", store.history.capacity, store.history.startIndex)
	}
}

func TestCacheIncreaseDoesNotBreakWatch(t *testing.T) {
	store := newTestWatchCache(2, DefaultEventFreshDuration, &cache.Indexers{})
	defer store.Stop()

	now := store.config.clock.Now()
	addEvent := func(key string, rv uint64, t time.Time) {
		event := &watchCacheEvent{
			Key:             key,
			ResourceVersion: rv,
			RecordTime:      t,
		}
		store.history.updateCache(event)
	}

	// Initial LIST comes from the moment of RV=10.
	store.Replace(nil, "10")

	addEvent("key1", 20, now)

	// Force "key1" to rotate our of cache.
	later := now.Add(2 * DefaultEventFreshDuration)
	addEvent("key2", 30, later)
	addEvent("key3", 40, later)

	// Force cache resize.
	addEvent("key4", 50, later.Add(time.Second))

	_, err := store.getAllEventsSince(15, storage.ListOptions{Predicate: storage.Everything})
	if err == nil || !strings.Contains(err.Error(), "too old resource version") {
		t.Errorf("unexpected error: %v", err)
	}
}

func TestSuggestedWatchChannelSize(t *testing.T) {
	testCases := []struct {
		name                string
		capacity            int
		indexExists         bool
		triggerUsed         bool
		eventsFreshDuration time.Duration
		expected            int
	}{
		{
			name:                "capacity=100, indexExists, triggerUsed",
			capacity:            100,
			indexExists:         true,
			triggerUsed:         true,
			eventsFreshDuration: DefaultEventFreshDuration,
			expected:            10,
		},
		{
			name:                "capacity=100, indexExists, !triggerUsed",
			capacity:            100,
			indexExists:         true,
			triggerUsed:         false,
			eventsFreshDuration: DefaultEventFreshDuration,
			expected:            10,
		},
		{
			name:                "capacity=100, !indexExists",
			capacity:            100,
			indexExists:         false,
			triggerUsed:         false,
			eventsFreshDuration: DefaultEventFreshDuration,
			expected:            10,
		},
		{
			name:                "capacity=750, indexExists, triggerUsed",
			capacity:            750,
			indexExists:         true,
			triggerUsed:         true,
			eventsFreshDuration: DefaultEventFreshDuration,
			expected:            10,
		},
		{
			name:                "capacity=750, indexExists, !triggerUsed",
			capacity:            750,
			indexExists:         true,
			triggerUsed:         false,
			eventsFreshDuration: DefaultEventFreshDuration,
			expected:            10,
		},
		{
			name:                "capacity=750, !indexExists",
			capacity:            750,
			indexExists:         false,
			triggerUsed:         false,
			eventsFreshDuration: DefaultEventFreshDuration,
			expected:            10,
		},
		{
			name:                "capacity=7500, indexExists, triggerUsed",
			capacity:            7500,
			indexExists:         true,
			triggerUsed:         true,
			eventsFreshDuration: DefaultEventFreshDuration,
			expected:            10,
		},
		{
			name:                "capacity=7500, indexExists, !triggerUsed",
			capacity:            7500,
			indexExists:         true,
			triggerUsed:         false,
			eventsFreshDuration: DefaultEventFreshDuration,
			expected:            100,
		},
		{
			name:                "capacity=7500, indexExists, !triggerUsed, eventsFreshDuration=2m30s",
			capacity:            7500,
			indexExists:         true,
			triggerUsed:         false,
			eventsFreshDuration: 2 * DefaultEventFreshDuration,
			expected:            50,
		},
		{
			name:                "capacity=7500, !indexExists",
			capacity:            7500,
			indexExists:         false,
			triggerUsed:         false,
			eventsFreshDuration: DefaultEventFreshDuration,
			expected:            100,
		},
		{
			name:                "capacity=7500, !indexExists, eventsFreshDuration=2m30s",
			capacity:            7500,
			indexExists:         false,
			triggerUsed:         false,
			eventsFreshDuration: 2 * DefaultEventFreshDuration,
			expected:            50,
		},
		{
			name:                "capacity=75000, indexExists, triggerUsed",
			capacity:            75000,
			indexExists:         true,
			triggerUsed:         true,
			eventsFreshDuration: DefaultEventFreshDuration,
			expected:            10,
		},
		{
			name:                "capacity=75000, indexExists, !triggerUsed",
			capacity:            75000,
			indexExists:         true,
			triggerUsed:         false,
			eventsFreshDuration: DefaultEventFreshDuration,
			expected:            1000,
		},
		{
			name:                "capacity=75000, indexExists, !triggerUsed, eventsFreshDuration=2m30s",
			capacity:            75000,
			indexExists:         true,
			triggerUsed:         false,
			eventsFreshDuration: 2 * DefaultEventFreshDuration,
			expected:            500,
		},
		{
			name:                "capacity=75000, !indexExists",
			capacity:            75000,
			indexExists:         false,
			triggerUsed:         false,
			eventsFreshDuration: DefaultEventFreshDuration,
			expected:            100,
		},
		{
			name:                "capacity=750000, indexExists, triggerUsed",
			capacity:            750000,
			indexExists:         true,
			triggerUsed:         true,
			eventsFreshDuration: DefaultEventFreshDuration,
			expected:            10,
		},
		{
			name:                "capacity=750000, indexExists, !triggerUsed",
			capacity:            750000,
			indexExists:         true,
			triggerUsed:         false,
			eventsFreshDuration: DefaultEventFreshDuration,
			expected:            1000,
		},
		{
			name:                "capacity=750000, !indexExists",
			capacity:            750000,
			indexExists:         false,
			triggerUsed:         false,
			eventsFreshDuration: DefaultEventFreshDuration,
			expected:            100,
		},
	}

	for _, test := range testCases {
		t.Run(test.name, func(t *testing.T) {
			store := newTestWatchCache(test.capacity, test.eventsFreshDuration, &cache.Indexers{})
			defer store.Stop()
			got := store.suggestedWatchChannelSize(test.indexExists, test.triggerUsed)
			if got != test.expected {
				t.Errorf("unexpected channel size got: %v, expected: %v", got, test.expected)
			}
		})
	}
}

func TestCapacityUpperBound(t *testing.T) {
	testCases := []struct {
		name               string
		eventFreshDuration time.Duration
		expected           int
	}{
		{
			name:               "default eventFreshDuration",
			eventFreshDuration: DefaultEventFreshDuration, // 75s
			expected:           defaultUpperBoundCapacity, // 100 * 1024
		},
		{
			name:               "lower eventFreshDuration, capacity limit unchanged",
			eventFreshDuration: 45 * time.Second,          // 45s
			expected:           defaultUpperBoundCapacity, // 100 * 1024
		},
		{
			name:               "higher eventFreshDuration, capacity limit scaled up",
			eventFreshDuration: 4 * DefaultEventFreshDuration, // 4 * 75s
			expected:           4 * defaultUpperBoundCapacity, // 4 * 100 * 1024
		},
		{
			name:               "higher eventFreshDuration, capacity limit scaled and rounded up",
			eventFreshDuration: 3 * DefaultEventFreshDuration, // 3 * 75s
			expected:           4 * defaultUpperBoundCapacity, // 4 * 100 * 1024
		},
		{
			name:               "higher eventFreshDuration, capacity limit scaled up and capped",
			eventFreshDuration: DefaultEventFreshDuration << 20, // 2^20 * 75s
			expected:           defaultUpperBoundCapacity << 14, // 2^14 * 100 * 1024
		},
	}

	for _, test := range testCases {
		t.Run(test.name, func(t *testing.T) {
			capacity := capacityUpperBound(test.eventFreshDuration)
			if test.expected != capacity {
				t.Errorf("expected %v, got %v", test.expected, capacity)
			}
		})
	}
}

func TestNewWatchCacheHistoryMaxEvents(t *testing.T) {
	testCases := []struct {
		name               string
		eventFreshDuration time.Duration
		maxEvents          int
		expectedUpperBound int
		expectErr          bool
	}{
		{
			name:               "zero keeps the default upper bound",
			eventFreshDuration: DefaultEventFreshDuration,
			maxEvents:          0,
			expectedUpperBound: defaultUpperBoundCapacity,
		},
		{
			name:               "zero keeps the upper bound derived from eventFreshDuration",
			eventFreshDuration: 4 * DefaultEventFreshDuration,
			maxEvents:          0,
			expectedUpperBound: 4 * defaultUpperBoundCapacity,
		},
		{
			name:               "override raises the upper bound",
			eventFreshDuration: DefaultEventFreshDuration,
			maxEvents:          1_000_000,
			expectedUpperBound: 1_000_000,
		},
		{
			name:               "override replaces the upper bound derived from eventFreshDuration",
			eventFreshDuration: 4 * DefaultEventFreshDuration,
			maxEvents:          200_000,
			expectedUpperBound: 200_000,
		},
		{
			name:               "override equal to the lower bound",
			eventFreshDuration: DefaultEventFreshDuration,
			maxEvents:          defaultLowerBoundCapacity,
			expectedUpperBound: defaultLowerBoundCapacity,
		},
		{
			name:               "override below the lower bound",
			eventFreshDuration: DefaultEventFreshDuration,
			maxEvents:          defaultLowerBoundCapacity - 1,
			expectErr:          true,
		},
		{
			name:               "negative override",
			eventFreshDuration: DefaultEventFreshDuration,
			maxEvents:          -1,
			expectErr:          true,
		},
	}

	for _, test := range testCases {
		t.Run(test.name, func(t *testing.T) {
			config := &ImmutableWatchCacheConfig{groupResource: schema.GroupResource{Resource: "pods"}}
			h, err := newWatchCacheHistory(config, test.eventFreshDuration, test.maxEvents)
			if test.expectErr {
				if err == nil {
					t.Fatalf("expected an error for maxEvents %d, got nil", test.maxEvents)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}

			if h.upperBoundCapacity != test.expectedUpperBound {
				t.Errorf("expected upperBoundCapacity %d, got %d", test.expectedUpperBound, h.upperBoundCapacity)
			}
			if h.capacity != defaultLowerBoundCapacity || len(h.cache) != defaultLowerBoundCapacity {
				t.Errorf("expected initial capacity %d, got capacity %d with cache length %d", defaultLowerBoundCapacity, h.capacity, len(h.cache))
			}
		})
	}
}

func TestOldestServableLocked(t *testing.T) {
	testCases := []struct {
		name     string
		capacity int
		// listResourceVersion, when not zero, is the resourceVersion of a
		// ResetLocked call before the events.
		listResourceVersion uint64
		eventRVs            []uint64
		// resetAfterEvents calls ResetLocked with resetResourceVersion after the events.
		resetAfterEvents     bool
		resetResourceVersion uint64
		expected             uint64
		expectedOK           bool
	}{
		{
			name:                "list done, no events",
			capacity:            3,
			listResourceVersion: 10,
			expected:            11,
			expectedOK:          true,
		},
		{
			name:                "list done, no event removed since",
			capacity:            3,
			listResourceVersion: 10,
			eventRVs:            []uint64{15, 16},
			expected:            11,
			expectedOK:          true,
		},
		{
			name:                "list done, events removed since",
			capacity:            3,
			listResourceVersion: 10,
			eventRVs:            []uint64{15, 16, 17, 18, 19},
			expected:            17,
			expectedOK:          true,
		},
		{
			name:                "list done, start index past the capacity",
			capacity:            3,
			listResourceVersion: 10,
			eventRVs:            []uint64{15, 16, 17, 18, 19, 20, 21},
			expected:            19,
			expectedOK:          true,
		},
		{
			name:                 "events removed, then reset and list done",
			capacity:             3,
			eventRVs:             []uint64{15, 16, 17, 18, 19},
			resetAfterEvents:     true,
			resetResourceVersion: 30,
			expected:             31,
			expectedOK:           true,
		},
		{
			name:       "no list, events in the buffer",
			capacity:   3,
			eventRVs:   []uint64{15, 16},
			expected:   15,
			expectedOK: true,
		},
		{
			name:       "no list, one event in the buffer",
			capacity:   3,
			eventRVs:   []uint64{15},
			expected:   15,
			expectedOK: true,
		},
		{
			name:       "no list, no events",
			capacity:   3,
			expectedOK: false,
		},
		{
			name:             "no list, events removed, then reset",
			capacity:         3,
			eventRVs:         []uint64{15, 16, 17, 18, 19},
			resetAfterEvents: true,
			expectedOK:       false,
		},
	}

	for _, test := range testCases {
		t.Run(test.name, func(t *testing.T) {
			store := newTestWatchCache(test.capacity, DefaultEventFreshDuration, &cache.Indexers{})
			defer store.Stop()
			// Pin the capacity so that a full buffer drops its oldest event.
			store.history.lowerBoundCapacity = test.capacity
			store.history.upperBoundCapacity = test.capacity
			if test.listResourceVersion > 0 {
				store.history.ResetLocked(test.listResourceVersion)
			}
			for _, rv := range test.eventRVs {
				store.history.updateCache(&watchCacheEvent{ResourceVersion: rv, RecordTime: store.config.clock.Now()})
			}
			if test.resetAfterEvents {
				store.history.ResetLocked(test.resetResourceVersion)
			}

			got, ok := store.history.oldestServableLocked()
			if got != test.expected || ok != test.expectedOK {
				t.Errorf("expected (%d, %v), got (%d, %v)", test.expected, test.expectedOK, got, ok)
			}
			// GetIntervalLocked must use the result: 5 is older than every expected value.
			expectedErr := "watch cache isn't correctly initialized"
			if test.expectedOK {
				expectedErr = fmt.Sprintf("too old resource version: 5 (%d)", test.expected-1)
			}
			_, err := store.history.GetIntervalLocked(5, store.RLocker())
			if err == nil || err.Error() != expectedErr {
				t.Errorf("expected GetIntervalLocked to return the error %q, got: %v", expectedErr, err)
			}
			if checkErr := store.history.checkResourceVersionLocked(5); checkErr == nil || checkErr.Error() != expectedErr {
				t.Errorf("expected checkResourceVersionLocked to return the error %q, got: %v", expectedErr, checkErr)
			}
			if test.expectedOK {
				require.NoError(t, store.history.checkResourceVersionLocked(test.expected-1))
			}
		})
	}
}

func TestEventsAfterLocked(t *testing.T) {
	testCases := []struct {
		name        string
		eventRVs    []uint64
		afterRV     uint64
		stopAfter   int
		expectedRVs []uint64
	}{
		{
			name:    "empty buffer",
			afterRV: 0,
		},
		{
			name:        "all buffered events after resourceVersion",
			eventRVs:    []uint64{15, 16},
			afterRV:     10,
			expectedRVs: []uint64{15, 16},
		},
		{
			name:        "wrapped cyclic buffer filters older and equal resourceVersions",
			eventRVs:    []uint64{15, 16, 17, 18, 19},
			afterRV:     17,
			expectedRVs: []uint64{18, 19},
		},
		{
			name:     "no buffered events strictly newer than resourceVersion",
			eventRVs: []uint64{15, 16, 17, 18, 19},
			afterRV:  19,
		},
		{
			name:        "early break stops iteration",
			eventRVs:    []uint64{15, 16, 17, 18, 19},
			afterRV:     10,
			stopAfter:   2,
			expectedRVs: []uint64{17, 18},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			testEventsAfterLocked(t, 3, tc.eventRVs, tc.afterRV, tc.stopAfter, tc.expectedRVs)
		})
	}
}

func testEventsAfterLocked(t *testing.T, capacity int, eventRVs []uint64, afterRV uint64, stopAfter int, expectedRVs []uint64) {
	store := newTestWatchCache(capacity, DefaultEventFreshDuration, &cache.Indexers{})
	defer store.Stop()
	store.history.lowerBoundCapacity = capacity
	store.history.upperBoundCapacity = capacity
	for _, rv := range eventRVs {
		store.history.updateCache(&watchCacheEvent{ResourceVersion: rv, RecordTime: store.config.clock.Now()})
	}

	var gotRVs []uint64
	for event := range store.history.eventsAfterLocked(afterRV) {
		gotRVs = append(gotRVs, event.ResourceVersion)
		if stopAfter > 0 && len(gotRVs) == stopAfter {
			break
		}
	}
	require.Equal(t, expectedRVs, gotRVs)
}

func BenchmarkWatchCache_updateCache(b *testing.B) {
	store := newTestWatchCache(defaultUpperBoundCapacity, DefaultEventFreshDuration, &cache.Indexers{})
	defer store.Stop()
	store.history.cache = store.history.cache[:0]
	store.history.upperBoundCapacity = defaultUpperBoundCapacity
	loadEventWithDuration(store, defaultUpperBoundCapacity, 0)
	add := &watchCacheEvent{
		Key:        fmt.Sprintf("event-%d", defaultUpperBoundCapacity),
		RecordTime: store.config.clock.Now(),
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		store.history.updateCache(add)
	}
}

func TestHistogramCacheReadWait(t *testing.T) {
	registry := k8smetrics.NewKubeRegistry()
	if err := registry.Register(metrics.WatchCacheReadWait); err != nil {
		t.Errorf("unexpected error: %v", err)
	}
	ctx := context.Background()
	testedMetrics := "apiserver_watch_cache_read_wait_seconds"
	store := newTestWatchCache(2, DefaultEventFreshDuration, &cache.Indexers{})
	defer store.Stop()
	fakeClock := store.config.clock.(*testingclock.FakeClock)

	testCases := []struct {
		desc            string
		resourceVersion uint64
		run             func(t *testing.T)
		want            string
	}{
		{
			desc:            "resourceVersion is non-zero",
			resourceVersion: 5,
			run: func(t *testing.T) {
				if err := store.Add(makeTestPod("foo", 2)); err != nil {
					t.Errorf("unexpected error: %v", err)
				}

				getCompleted := make(chan struct{})
				go func() {
					defer close(getCompleted)
					if _, _, _, err := store.WaitUntilFreshAndGet(ctx, "5", "prefix/ns/bar"); err != nil {
						t.Errorf("unexpected error: %v", err)
					}
				}()

				time.Sleep(10 * time.Millisecond)

				fakeClock.Step(1 * time.Second)

				if err := store.Add(makeTestPod("bar", 5)); err != nil {
					t.Errorf("unexpected error: %v", err)
				}

				<-getCompleted
			},
			want: `
		    # HELP apiserver_watch_cache_read_wait_seconds [ALPHA] Histogram of time spent waiting for a watch cache to become fresh.
        # TYPE apiserver_watch_cache_read_wait_seconds histogram
	      apiserver_watch_cache_read_wait_seconds_bucket{group="",resource="pods",le="0.005"} 0
        apiserver_watch_cache_read_wait_seconds_bucket{group="",resource="pods",le="0.025"} 0
        apiserver_watch_cache_read_wait_seconds_bucket{group="",resource="pods",le="0.05"} 0
        apiserver_watch_cache_read_wait_seconds_bucket{group="",resource="pods",le="0.1"} 0
        apiserver_watch_cache_read_wait_seconds_bucket{group="",resource="pods",le="0.2"} 0
        apiserver_watch_cache_read_wait_seconds_bucket{group="",resource="pods",le="0.4"} 0
        apiserver_watch_cache_read_wait_seconds_bucket{group="",resource="pods",le="0.6"} 0
        apiserver_watch_cache_read_wait_seconds_bucket{group="",resource="pods",le="0.8"} 0
        apiserver_watch_cache_read_wait_seconds_bucket{group="",resource="pods",le="1"} 1
        apiserver_watch_cache_read_wait_seconds_bucket{group="",resource="pods",le="1.25"} 1
        apiserver_watch_cache_read_wait_seconds_bucket{group="",resource="pods",le="1.5"} 1
        apiserver_watch_cache_read_wait_seconds_bucket{group="",resource="pods",le="2"} 1
        apiserver_watch_cache_read_wait_seconds_bucket{group="",resource="pods",le="3"} 1
        apiserver_watch_cache_read_wait_seconds_bucket{group="",resource="pods",le="+Inf"} 1
        apiserver_watch_cache_read_wait_seconds_sum{group="",resource="pods"} 1
        apiserver_watch_cache_read_wait_seconds_count{group="",resource="pods"} 1
`,
		},
		{
			desc:            "resourceVersion is 0",
			resourceVersion: 0,
			run: func(t *testing.T) {
				if _, _, _, err := store.WaitUntilFreshAndGet(ctx, "0", "prefix/ns/bar"); err != nil {
					t.Errorf("unexpected error: %v", err)
				}
			},
			want: ``,
		},
	}

	for _, test := range testCases {
		t.Run(test.desc, func(t *testing.T) {
			defer registry.Reset()
			test.run(t)
			if err := testutil.GatherAndCompare(registry, strings.NewReader(test.want), testedMetrics); err != nil {
				t.Errorf("unexpected error: %v", err)
			}
		})
	}
}

func TestWatchCacheSnapshotConcurrency(t *testing.T) {
	testCases := []struct {
		name                          string
		listFromSnapshot              bool
		resourceVersionMatch          metav1.ResourceVersionMatch
		expectItemRVLessOrEqualListRV bool
		expectExactResourceVersion    bool
	}{
		{
			name:                          "latest list with snapshotting disabled",
			listFromSnapshot:              false,
			resourceVersionMatch:          "",
			expectItemRVLessOrEqualListRV: true,
		},
		{
			name:                          "latest list with snapshotting enabled",
			listFromSnapshot:              true,
			resourceVersionMatch:          "",
			expectItemRVLessOrEqualListRV: true,
		},
		{
			name:                          "exact match with snapshotting enabled",
			listFromSnapshot:              true,
			resourceVersionMatch:          metav1.ResourceVersionMatchExact,
			expectItemRVLessOrEqualListRV: true,
			expectExactResourceVersion:    true,
		},
	}

	for i := range testCases {
		tc := &testCases[i]
		t.Run(tc.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ListFromCacheSnapshot, tc.listFromSnapshot)

			s := newTestWatchCache(50000, DefaultEventFreshDuration, &cache.Indexers{})
			defer s.Stop()

			require.NoError(t, s.Add(makeTestPod("initial", 1)))

			testWatchCacheSnapshotConcurrency(t, s, tc.resourceVersionMatch, tc.expectItemRVLessOrEqualListRV, tc.expectExactResourceVersion)
		})
	}
}

func testWatchCacheSnapshotConcurrency(t *testing.T, s *testWatchCache, resourceVersionMatch metav1.ResourceVersionMatch, expectItemRVLessOrEqualListRV, expectExactResourceVersion bool) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	stopUpdates := make(chan struct{})
	var wg wait.Group
	wg.Start(func() {
		var rv uint64 = 2
		for {
			select {
			case <-stopUpdates:
				return
			default:
				err := s.Update(makeTestPod("pod-test", rv))
				if err != nil {
					t.Errorf("failed to update: %v", err)
					return
				}
				rv++
			}
		}
	})

	for j := range 1000 {
		opts := storage.ListOptions{
			Recursive:            true,
			ResourceVersionMatch: resourceVersionMatch,
		}
		var targetRV uint64
		if resourceVersionMatch == metav1.ResourceVersionMatchExact {
			targetRV = uint64(j + 2)
			opts.ResourceVersion = strconv.FormatUint(targetRV, 10)
		}

		resp, _, err := s.WaitUntilFreshAndGetList(ctx, "/prefix/", opts)
		require.NoError(t, err)

		if expectExactResourceVersion && resp.ResourceVersion != targetRV {
			t.Errorf("Expected list ResourceVersion %d, got %d", targetRV, resp.ResourceVersion)
		}
		if expectItemRVLessOrEqualListRV {
			maxItemRV := getMaxItemRV(t, s.config.versioner, itemsFromListResp(t, resp))
			if maxItemRV > resp.ResourceVersion {
				t.Errorf("Violated consistency: max item resource version %d is greater than list resource version %d", maxItemRV, resp.ResourceVersion)
			}
		}
	}

	close(stopUpdates)
	wg.Wait()
}

func itemsFromListResp(t *testing.T, resp listResp) []*store.Element {
	t.Helper()
	var items []*store.Element
	for elem, err := range resp.All() {
		if err != nil {
			t.Fatal(err)
		}
		items = append(items, elem)
	}
	return items
}

func getMaxItemRV(t *testing.T, versioner storage.Versioner, items []*store.Element) uint64 {
	var maxRV uint64
	for _, elem := range items {
		itemRV, err := versioner.ObjectResourceVersion(elem.Object)
		require.NoError(t, err)
		maxRV = max(maxRV, itemRV)
	}
	return maxRV
}
