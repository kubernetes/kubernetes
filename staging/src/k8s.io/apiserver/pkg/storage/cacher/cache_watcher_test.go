/*
Copyright 2023 The Kubernetes Authors.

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
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/stretchr/testify/require"
	v1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/fields"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/apimachinery/pkg/watch"
	"k8s.io/apiserver/pkg/storage"
	"k8s.io/apiserver/pkg/storage/cacher/metrics"
	utilflowcontrol "k8s.io/apiserver/pkg/util/flowcontrol"
	compbasemetrics "k8s.io/component-base/metrics"
	"k8s.io/component-base/metrics/testutil"
	testingclock "k8s.io/utils/clock/testing"

	cachertesting "k8s.io/apiserver/pkg/storage/cacher/testing"
)

// verifies the cacheWatcher.process goroutine is properly cleaned up even if
// the writes to cacheWatcher.result channel is blocked.
func TestCacheWatcherCleanupNotBlockedByResult(t *testing.T) {
	var lock sync.RWMutex
	var w *cacheWatcher
	count := 0
	forget := func(drainWatcher bool) {
		lock.Lock()
		defer lock.Unlock()
		count++
		// forget() has to stop the watcher, as only stopping the watcher
		// triggers stopping the process() goroutine which we are in the
		// end waiting for in this test.
		w.setDrainInputBufferLocked(drainWatcher)
		w.stopLocked()
	}
	initEvents := []*watchCacheEvent{
		{Object: &v1.Pod{}, ResourceVersion: 1},
		{Object: &v1.Pod{}, ResourceVersion: 2},
	}
	// set the size of the buffer of w.result to 0, so that the writes to
	// w.result is blocked.
	w = newCacheWatcher(0, filterAny, forget, storage.APIObjectVersioner{}, time.Now(), false, schema.GroupResource{Resource: "pods"}, metrics.NewNoopWatcherMetricsObservers(), nil, "", watchSelector{}, 0, nil)
	w.input <- watcherInput{interval: intervalFromEvents(initEvents)}
	go w.process(context.Background())
	w.Stop()
	if err := wait.PollImmediate(5*time.Millisecond, 5*time.Second, func() (bool, error) {
		lock.RLock()
		defer lock.RUnlock()
		return count == 2, nil
	}); err != nil {
		t.Fatalf("expected forget() to be called twice, because sendWatchCacheEvent should not be blocked by the result channel: %v", err)
	}
}

func TestCacheWatcherStopsProcessingInitEventsAfterStop(t *testing.T) {
	var lock sync.RWMutex
	var w *cacheWatcher
	count := 0

	forget := func(drainWatcher bool) {
		lock.Lock()
		defer lock.Unlock()
		count++
		w.setDrainInputBufferLocked(drainWatcher)
		w.stopLocked()
	}

	initEvents := []*watchCacheEvent{
		makeWatchCacheEvent(1),
		makeWatchCacheEvent(2),
		makeWatchCacheEvent(3),
	}

	registry := compbasemetrics.NewKubeRegistry()
	if err := registry.Register(metrics.InitCounter); err != nil {
		t.Fatalf("unexpected error registering metric: %v", err)
	}
	metrics.InitCounter.WithLabelValues("", "cache-watcher-test").Add(0)
	t.Cleanup(func() {
		registry.Reset()
	})

	w = newCacheWatcher(
		0,
		filterAny,
		forget,
		storage.APIObjectVersioner{},
		time.Now(),
		false,
		schema.GroupResource{Resource: "cache-watcher-test"},
		metrics.NewNoopWatcherMetricsObservers(),
		nil,
		"",
		watchSelector{},
		0,
		nil,
	)
	w.input <- watcherInput{interval: intervalFromEvents(initEvents)}
	go w.process(context.Background())

	// Stop the watcher before process can deliver any event.
	w.Stop()

	// process must terminate after observing that the watcher
	// has been stopped.
	if err := wait.PollUntilContextTimeout(context.Background(), 10*time.Millisecond, 5*time.Second, true, func(_ context.Context) (bool, error) {
		lock.RLock()
		defer lock.RUnlock()
		return count == 2, nil
	}); err != nil {
		t.Fatalf("expected process to stop after watcher was stopped: %v", err)
	}

	expected := `
# HELP apiserver_init_events_total [ALPHA] Counter of init events processed in watch cache broken by resource type.
# TYPE apiserver_init_events_total counter
apiserver_init_events_total{group="",resource="cache-watcher-test"} 0
`
	if err := testutil.GatherAndCompare(registry, strings.NewReader(expected), "apiserver_init_events_total"); err != nil {
		t.Fatal(err)
	}
}

func TestCacheWatcherCountsDeliveredInitEventsBeforeStop(t *testing.T) {
	var lock sync.RWMutex
	var w *cacheWatcher
	forget := func(drainWatcher bool) {
		lock.Lock()
		defer lock.Unlock()
		w.setDrainInputBufferLocked(drainWatcher)
		w.stopLocked()
	}

	initEvents := []*watchCacheEvent{
		makeWatchCacheEvent(1),
		makeWatchCacheEvent(2),
	}

	registry := compbasemetrics.NewKubeRegistry()
	if err := registry.Register(metrics.InitCounter); err != nil {
		t.Fatalf("unexpected error registering metric: %v", err)
	}
	metrics.InitCounter.WithLabelValues("", "cache-watcher-partial-test").Add(0)
	t.Cleanup(func() {
		registry.Reset()
	})

	w = newCacheWatcher(
		1,
		filterAny,
		forget,
		storage.APIObjectVersioner{},
		time.Now(),
		false,
		schema.GroupResource{Resource: "cache-watcher-partial-test"},
		metrics.NewNoopWatcherMetricsObservers(),
		nil,
		"",
		watchSelector{},
		0,
		nil,
	)
	w.input <- watcherInput{interval: intervalFromEvents(initEvents)}
	go w.process(context.Background())

	// The first event fits in the result buffer. The second event blocks.
	if err := wait.PollUntilContextTimeout(context.Background(), 10*time.Millisecond, 5*time.Second, true, func(_ context.Context) (bool, error) {
		return len(w.result) == 1, nil
	}); err != nil {
		t.Fatalf("expected first initial event to be buffered: %v", err)
	}

	// Stop while process is blocked trying to deliver the second event.
	w.Stop()

	var events []watch.Event
	for event := range w.ResultChan() {
		events = append(events, event)
	}

	if len(events) != 1 {
		t.Fatalf("expected 1 delivered initial event, got %d", len(events))
	}

	expected := `
# HELP apiserver_init_events_total [ALPHA] Counter of init events processed in watch cache broken by resource type.
# TYPE apiserver_init_events_total counter
apiserver_init_events_total{group="",resource="cache-watcher-partial-test"} 1
`
	if err := testutil.GatherAndCompare(registry, strings.NewReader(expected), "apiserver_init_events_total"); err != nil {
		t.Fatal(err)
	}
}

func TestCacheWatcherHandlesFiltering(t *testing.T) {
	filter := newWatchEventFilter("", storage.ListOptions{
		Predicate: storage.SelectionPredicate{
			Label: labels.Everything(),
			Field: fields.SelectorFromSet(fields.Set{"spec.nodeName": "host"}),
		},
		Recursive: true,
	}, schema.GroupResource{Resource: "pods"})
	forget := func(bool) {}

	testCases := []struct {
		events   []*watchCacheEvent
		expected []watch.Event
	}{
		// properly handle starting with the filter, then being deleted, then re-added
		{
			events: []*watchCacheEvent{
				{
					Type:            watch.Added,
					Object:          &v1.Pod{ObjectMeta: metav1.ObjectMeta{ResourceVersion: "1"}},
					ObjFields:       fields.Set{"spec.nodeName": "host"},
					ResourceVersion: 1,
				},
				{
					Type:            watch.Modified,
					PrevObject:      &v1.Pod{ObjectMeta: metav1.ObjectMeta{ResourceVersion: "1"}},
					PrevObjFields:   fields.Set{"spec.nodeName": "host"},
					Object:          &v1.Pod{ObjectMeta: metav1.ObjectMeta{ResourceVersion: "2"}},
					ObjFields:       fields.Set{"spec.nodeName": ""},
					ResourceVersion: 2,
				},
				{
					Type:            watch.Modified,
					PrevObject:      &v1.Pod{ObjectMeta: metav1.ObjectMeta{ResourceVersion: "2"}},
					PrevObjFields:   fields.Set{"spec.nodeName": ""},
					Object:          &v1.Pod{ObjectMeta: metav1.ObjectMeta{ResourceVersion: "3"}},
					ObjFields:       fields.Set{"spec.nodeName": "host"},
					ResourceVersion: 3,
				},
			},
			expected: []watch.Event{
				{Type: watch.Added, Object: &v1.Pod{ObjectMeta: metav1.ObjectMeta{ResourceVersion: "1"}}},
				{Type: watch.Deleted, Object: &v1.Pod{ObjectMeta: metav1.ObjectMeta{ResourceVersion: "2"}}},
				{Type: watch.Added, Object: &v1.Pod{ObjectMeta: metav1.ObjectMeta{ResourceVersion: "3"}}},
			},
		},
		// properly handle ignoring changes prior to the filter, then getting added, then deleted
		{
			events: []*watchCacheEvent{
				{
					Type:            watch.Added,
					Object:          &v1.Pod{ObjectMeta: metav1.ObjectMeta{ResourceVersion: "1"}},
					ObjFields:       fields.Set{"spec.nodeName": ""},
					ResourceVersion: 1,
				},
				{
					Type:            watch.Modified,
					PrevObject:      &v1.Pod{ObjectMeta: metav1.ObjectMeta{ResourceVersion: "1"}},
					PrevObjFields:   fields.Set{"spec.nodeName": ""},
					Object:          &v1.Pod{ObjectMeta: metav1.ObjectMeta{ResourceVersion: "2"}},
					ObjFields:       fields.Set{"spec.nodeName": ""},
					ResourceVersion: 2,
				},
				{
					Type:            watch.Modified,
					PrevObject:      &v1.Pod{ObjectMeta: metav1.ObjectMeta{ResourceVersion: "2"}},
					PrevObjFields:   fields.Set{"spec.nodeName": ""},
					Object:          &v1.Pod{ObjectMeta: metav1.ObjectMeta{ResourceVersion: "3"}},
					ObjFields:       fields.Set{"spec.nodeName": "host"},
					ResourceVersion: 3,
				},
				{
					Type:            watch.Modified,
					PrevObject:      &v1.Pod{ObjectMeta: metav1.ObjectMeta{ResourceVersion: "3"}},
					PrevObjFields:   fields.Set{"spec.nodeName": "host"},
					Object:          &v1.Pod{ObjectMeta: metav1.ObjectMeta{ResourceVersion: "4"}},
					ObjFields:       fields.Set{"spec.nodeName": "host"},
					ResourceVersion: 4,
				},
				{
					Type:            watch.Modified,
					PrevObject:      &v1.Pod{ObjectMeta: metav1.ObjectMeta{ResourceVersion: "4"}},
					PrevObjFields:   fields.Set{"spec.nodeName": "host"},
					Object:          &v1.Pod{ObjectMeta: metav1.ObjectMeta{ResourceVersion: "5"}},
					ObjFields:       fields.Set{"spec.nodeName": ""},
					ResourceVersion: 5,
				},
				{
					Type:            watch.Modified,
					PrevObject:      &v1.Pod{ObjectMeta: metav1.ObjectMeta{ResourceVersion: "5"}},
					PrevObjFields:   fields.Set{"spec.nodeName": ""},
					Object:          &v1.Pod{ObjectMeta: metav1.ObjectMeta{ResourceVersion: "6"}},
					ObjFields:       fields.Set{"spec.nodeName": ""},
					ResourceVersion: 6,
				},
			},
			expected: []watch.Event{
				{Type: watch.Added, Object: &v1.Pod{ObjectMeta: metav1.ObjectMeta{ResourceVersion: "3"}}},
				{Type: watch.Modified, Object: &v1.Pod{ObjectMeta: metav1.ObjectMeta{ResourceVersion: "4"}}},
				{Type: watch.Deleted, Object: &v1.Pod{ObjectMeta: metav1.ObjectMeta{ResourceVersion: "5"}}},
			},
		},
	}

TestCase:
	for i, testCase := range testCases {
		// set the size of the buffer of w.result to 0, so that the writes to
		// w.result is blocked.
		for j := range testCase.events {
			testCase.events[j].ResourceVersion = uint64(j) + 1
		}

		w := newCacheWatcher(0, filter, forget, storage.APIObjectVersioner{}, time.Now(), false, schema.GroupResource{Resource: "pods"}, metrics.NewNoopWatcherMetricsObservers(), nil, "", watchSelector{}, 0, nil)
		w.input <- watcherInput{interval: intervalFromEvents(testCase.events)}
		go w.process(context.Background())

		ch := w.ResultChan()
		for j, event := range testCase.expected {
			e := <-ch
			if !reflect.DeepEqual(event, e) {
				t.Errorf("%d: unexpected event %d: %s", i, j, cmp.Diff(event, e))
				break TestCase
			}
		}
		select {
		case obj, ok := <-ch:
			t.Errorf("%d: unexpected excess event: %#v %t", i, obj, ok)
			break TestCase
		default:
		}
		w.setDrainInputBufferLocked(false)
		w.stopLocked()
	}
}

func TestCacheWatcherStoppedInAnotherGoroutine(t *testing.T) {
	var w *cacheWatcher
	done := make(chan struct{})
	forget := func(drainWatcher bool) {
		w.setDrainInputBufferLocked(drainWatcher)
		w.stopLocked()
		done <- struct{}{}
	}

	maxRetriesToProduceTheRaceCondition := 1000
	// Simulating the timer is fired and stopped concurrently by set time
	// timeout to zero and run the Stop goroutine concurrently.
	// May sure that the watch will not be blocked on Stop.
	for i := 0; i < maxRetriesToProduceTheRaceCondition; i++ {
		w = newCacheWatcher(0, filterAny, forget, storage.APIObjectVersioner{}, time.Now(), false, schema.GroupResource{Resource: "pods"}, metrics.NewNoopWatcherMetricsObservers(), nil, "", watchSelector{}, 0, nil)
		go w.Stop()
		select {
		case <-done:
		case <-time.After(time.Second):
			t.Fatal("stop is blocked when the timer is fired concurrently")
		}
	}

	deadline := time.Now().Add(time.Hour)
	// After that, verifies the cacheWatcher.process goroutine works correctly.
	for i := 0; i < maxRetriesToProduceTheRaceCondition; i++ {
		w = newCacheWatcher(2, filterAny, emptyFunc, storage.APIObjectVersioner{}, deadline, false, schema.GroupResource{Resource: "pods"}, metrics.NewNoopWatcherMetricsObservers(), nil, "", watchSelector{}, 0, nil)
		w.input <- watcherInput{interval: intervalFromEvents(nil)}
		w.input <- watcherInput{event: &watchCacheEvent{Object: &v1.Pod{}, ResourceVersion: uint64(i + 1)}}
		ctx, cancel := context.WithDeadline(context.Background(), deadline)
		defer cancel()
		go w.process(ctx)
		select {
		case <-w.ResultChan():
		case <-time.After(time.Second):
			t.Fatal("expected received a event on ResultChan")
		}
		w.setDrainInputBufferLocked(false)
		w.stopLocked()
	}
}

func TestCacheWatcherStoppedOnDestroy(t *testing.T) {
	backingStorage := &cachertesting.MockStorage{}
	cacher, _, err := newTestCacher(backingStorage)
	if err != nil {
		t.Fatalf("Couldn't create cacher: %v", err)
	}
	defer cacher.Stop()

	// Wait until cacher is initialized.
	if err := cacher.ready.wait(context.Background()); err != nil {
		t.Fatalf("unexpected error waiting for the cache to be ready")
	}

	w, err := cacher.Watch(context.Background(), "/pods/ns", storage.ListOptions{ResourceVersion: "0", Predicate: storage.Everything, Recursive: true})
	if err != nil {
		t.Fatalf("Failed to create watch: %v", err)
	}

	watchClosed := make(chan struct{})
	go func() {
		defer close(watchClosed)
		for event := range w.ResultChan() {
			switch event.Type {
			case watch.Added, watch.Modified, watch.Deleted:
				// ok
			default:
				t.Errorf("unexpected event %#v", event)
			}
		}
	}()

	cacher.Stop()

	select {
	case <-watchClosed:
	case <-time.After(wait.ForeverTestTimeout):
		t.Errorf("timed out waiting for watch to close")
	}

}

func TestTimeBucketWatchersBasic(t *testing.T) {
	forget := func(bool) {}

	newWatcher := func(deadline time.Time) *cacheWatcher {
		w := newCacheWatcher(0, filterAny, forget, storage.APIObjectVersioner{}, deadline, true, schema.GroupResource{Resource: "pods"}, metrics.NewNoopWatcherMetricsObservers(), nil, "", watchSelector{}, 0, nil)
		w.state = cacheWatcherBookmarkSent
		return w
	}

	clock := testingclock.NewFakeClock(time.Now())
	watchers := newTimeBucketWatchers(clock, defaultBookmarkFrequency)
	now := clock.Now()
	watchers.addWatcherThreadUnsafe(newWatcher(now.Add(10 * time.Second)))
	watchers.addWatcherThreadUnsafe(newWatcher(now.Add(20 * time.Second)))
	watchers.addWatcherThreadUnsafe(newWatcher(now.Add(20 * time.Second)))

	if len(watchers.watchersBuckets) != 2 {
		t.Errorf("unexpected bucket size: %#v", watchers.watchersBuckets)
	}
	watchers0 := watchers.popExpiredWatchersThreadUnsafe()
	if len(watchers0) != 0 {
		t.Errorf("unexpected bucket size: %#v", watchers0)
	}

	clock.Step(10 * time.Second)
	watchers1 := watchers.popExpiredWatchersThreadUnsafe()
	if len(watchers1) != 1 || len(watchers1[0]) != 1 {
		t.Errorf("unexpected bucket size: %v", watchers1)
	}
	watchers1 = watchers.popExpiredWatchersThreadUnsafe()
	if len(watchers1) != 0 {
		t.Errorf("unexpected bucket size: %#v", watchers1)
	}

	clock.Step(12 * time.Second)
	watchers2 := watchers.popExpiredWatchersThreadUnsafe()
	if len(watchers2) != 1 || len(watchers2[0]) != 2 {
		t.Errorf("unexpected bucket size: %#v", watchers2)
	}
}

func makeWatchCacheEvent(rv uint64) *watchCacheEvent {
	return &watchCacheEvent{
		Type: watch.Added,
		Object: &v1.Pod{
			ObjectMeta: metav1.ObjectMeta{
				Name:            fmt.Sprintf("pod-%d", rv),
				ResourceVersion: fmt.Sprintf("%d", rv),
			},
		},
		ResourceVersion: rv,
	}
}

// TestCacheWatcherDraining verifies the cacheWatcher.process goroutine is properly cleaned up when draining was requested
func TestCacheWatcherDraining(t *testing.T) {
	scenarios := []struct {
		name          string
		chanSize      int
		inputs        []watcherInput
		expectedTypes []watch.EventType
	}{
		{
			name:     "events",
			chanSize: 1,
			inputs: []watcherInput{
				{interval: intervalFromEvents([]*watchCacheEvent{makeWatchCacheEvent(5), makeWatchCacheEvent(6)})},
				{event: makeWatchCacheEvent(7)},
			},
			expectedTypes: []watch.EventType{watch.Added, watch.Added, watch.Added},
		},
		{
			name:     "initial error",
			chanSize: 0,
			inputs: []watcherInput{
				{err: apierrors.NewResourceExpired("expired")},
			},
			expectedTypes: []watch.EventType{watch.Error},
		},
		{
			name:     "events followed by terminal error",
			chanSize: 2,
			inputs: []watcherInput{
				{interval: intervalFromEvents([]*watchCacheEvent{makeWatchCacheEvent(4), makeWatchCacheEvent(5), makeWatchCacheEvent(6)})},
				{event: makeWatchCacheEvent(7)},
				{err: apierrors.NewResourceExpired("expired")},
			},
			expectedTypes: []watch.EventType{watch.Added, watch.Added, watch.Added, watch.Added, watch.Error},
		},
	}

	for _, tc := range scenarios {
		t.Run(tc.name, func(t *testing.T) {
			testCacheWatcherDraining(t, tc.chanSize, tc.inputs, tc.expectedTypes)
		})
	}
}

func testCacheWatcherDraining(t *testing.T, chanSize int, inputs []watcherInput, expectedTypes []watch.EventType) {
	var lock sync.RWMutex
	var w *cacheWatcher
	count := 0
	forget := func(drainWatcher bool) {
		lock.Lock()
		defer lock.Unlock()
		count++
		w.setDrainInputBufferLocked(drainWatcher)
		w.stopLocked()
	}
	w = newCacheWatcher(chanSize, filterAny, forget, storage.APIObjectVersioner{}, time.Now(), true, schema.GroupResource{Resource: "pods"}, metrics.NewNoopWatcherMetricsObservers(), nil, "", watchSelector{}, 0, nil)
	go w.process(context.Background())
	for _, in := range inputs {
		select {
		case w.input <- in:
		case <-time.After(time.Second):
			t.Fatal("failed adding input to the watcher")
		}
	}
	forget(true) // drain the watcher

	var gotTypes []watch.EventType
	for event := range w.ResultChan() {
		gotTypes = append(gotTypes, event.Type)
		if event.Type == watch.Error {
			require.True(t, apierrors.IsResourceExpired(apierrors.FromObject(event.Object)))
		}
	}
	require.Equal(t, expectedTypes, gotTypes)
	if err := wait.PollImmediate(5*time.Millisecond, 5*time.Second, func() (bool, error) {
		lock.RLock()
		defer lock.RUnlock()
		return count == 2, nil
	}); err != nil {
		t.Fatalf("expected forget() to be called twice, because process should call Stop(): %v", err)
	}
}

// TestCacheWatcherDrainingRequestedButNotDrained verifies the cacheWatcher.process goroutine is properly cleaned up when draining was requested
// but the client never actually get any data
func TestCacheWatcherDrainingRequestedButNotDrained(t *testing.T) {
	scenarios := []struct {
		name     string
		chanSize int
		inputs   []watcherInput
	}{
		{
			name:     "events",
			chanSize: 1,
			inputs: []watcherInput{
				{interval: intervalFromEvents([]*watchCacheEvent{makeWatchCacheEvent(5), makeWatchCacheEvent(6)})},
				{event: makeWatchCacheEvent(7)},
			},
		},
		{
			name:     "initial error",
			chanSize: 0,
			inputs: []watcherInput{
				{err: apierrors.NewResourceExpired("expired")},
			},
		},
		{
			name:     "events followed by terminal error",
			chanSize: 2,
			inputs: []watcherInput{
				{interval: intervalFromEvents([]*watchCacheEvent{makeWatchCacheEvent(4), makeWatchCacheEvent(5), makeWatchCacheEvent(6)})},
				{event: makeWatchCacheEvent(7)},
				{err: apierrors.NewResourceExpired("expired")},
			},
		},
	}

	for _, tc := range scenarios {
		t.Run(tc.name, func(t *testing.T) {
			testCacheWatcherDrainingRequestedButNotDrained(t, tc.chanSize, tc.inputs)
		})
	}
}

func testCacheWatcherDrainingRequestedButNotDrained(t *testing.T, chanSize int, inputs []watcherInput) {
	var lock sync.RWMutex
	var w *cacheWatcher
	count := 0
	forget := func(drainWatcher bool) {
		lock.Lock()
		defer lock.Unlock()
		count++
		w.setDrainInputBufferLocked(drainWatcher)
		w.stopLocked()
	}
	w = newCacheWatcher(chanSize, filterAny, forget, storage.APIObjectVersioner{}, time.Now(), true, schema.GroupResource{Resource: "pods"}, metrics.NewNoopWatcherMetricsObservers(), nil, "", watchSelector{}, 0, nil)
	go w.process(context.Background())
	for _, in := range inputs {
		select {
		case w.input <- in:
		case <-time.After(time.Second):
			t.Fatal("failed adding input to the watcher")
		}
	}
	forget(true) // drain the watcher
	w.Stop()     // client disconnected, timeout expired or ctx was actually closed
	if err := wait.PollImmediate(5*time.Millisecond, 5*time.Second, func() (bool, error) {
		lock.RLock()
		defer lock.RUnlock()
		return count == 3, nil
	}); err != nil {
		t.Fatalf("expected forget() to be called three times, because process should call Stop(): %v", err)
	}
}

// TestCacheWatcherDrainingNoBookmarkAfterResourceVersionReceived verifies if the watcher will be stopped
// when adding an item times out and the bookmarkAfterResourceVersion hasn't been received
func TestCacheWatcherDrainingNoBookmarkAfterResourceVersionReceived(t *testing.T) {
	var lock sync.RWMutex
	var w *cacheWatcher
	count := 0
	forget := func(drainWatcher bool) {
		lock.Lock()
		defer lock.Unlock()
		if drainWatcher {
			t.Fatalf("didn't expect drainWatcher to be set to true")
		}
		count++
		w.setDrainInputBufferLocked(drainWatcher)
		w.stopLocked()
	}
	initEvents := []*watchCacheEvent{
		{Object: &v1.Pod{}, ResourceVersion: 1},
		{Object: &v1.Pod{}, ResourceVersion: 2},
	}
	w = newCacheWatcher(0, filterAny, forget, storage.APIObjectVersioner{}, time.Now(), true, schema.GroupResource{Resource: "pods"}, metrics.NewNoopWatcherMetricsObservers(), nil, "", watchSelector{}, 0, nil)
	w.state = cacheWatcherWaitingForBookmark
	w.bookmarkAfterResourceVersion = 10
	w.input <- watcherInput{interval: intervalFromEvents(initEvents)}
	go w.process(context.Background())

	// get an event so that
	// we know the w.process
	// has been scheduled, and
	// it will be blocked on
	// sending the other event
	// to the result chan
	<-w.ResultChan()

	// Fill the 1-element input buffer freed when w.process dequeued the initial interval.
	if !w.add(&watchCacheEvent{Object: &v1.Pod{}}, time.NewTimer(time.Second)) {
		t.Fatal("failed adding an event to the watcher")
	}

	// now, once we know, the process
	// is waiting add another event that will time out
	// and start the cleanup process
	if w.add(&watchCacheEvent{Object: &v1.Pod{}}, time.NewTimer(10*time.Millisecond)) {
		t.Fatal("expected the add method to fail")
	}
	if err := wait.PollUntilContextTimeout(context.Background(), 5*time.Millisecond, 5*time.Second, true, func(_ context.Context) (bool, error) {
		lock.RLock()
		defer lock.RUnlock()
		return count == 2, nil
	}); err != nil {
		t.Fatalf("expected forget() to be called twice, first call from w.add() and then from w.Stop() called from w.process(): %v", err)
	}

	if !w.stopped {
		t.Fatal("expected the watcher to be stopped but it wasn't")
	}
}

// TestCacheWatcherDrainingNoBookmarkAfterResourceVersionSent checks if the watcher's input
// channel is drained if the bookmarkAfterResourceVersion was received but not sent
func TestCacheWatcherDrainingNoBookmarkAfterResourceVersionSent(t *testing.T) {
	makePod := func(rv uint64) *v1.Pod {
		return &v1.Pod{
			ObjectMeta: metav1.ObjectMeta{
				Name:            fmt.Sprintf("pod-%d", rv),
				Namespace:       "ns",
				ResourceVersion: fmt.Sprintf("%d", rv),
				Annotations:     map[string]string{},
			},
		}
	}
	var lock sync.RWMutex
	var w *cacheWatcher
	watchInitializationSignal := utilflowcontrol.NewInitializationSignal()
	ctx := utilflowcontrol.WithInitializationSignal(context.Background(), watchInitializationSignal)
	count := 0
	forget := func(drainWatcher bool) {
		lock.Lock()
		defer lock.Unlock()
		count++
		w.setDrainInputBufferLocked(drainWatcher)
		w.stopLocked()
	}
	initEvents := []*watchCacheEvent{{Object: makePod(1), ResourceVersion: 1}, {Object: makePod(2), ResourceVersion: 2}}

	registry := compbasemetrics.NewKubeRegistry()
	if err := registry.Register(metrics.DispatchStageDuration); err != nil {
		t.Fatalf("unexpected error registering metric: %v", err)
	}
	t.Cleanup(func() {
		registry.Reset()
	})

	fakeClock := testingclock.NewFakeClock(time.Now())
	w = newCacheWatcher(2, filterAny, forget, storage.APIObjectVersioner{}, time.Now(), true, schema.GroupResource{Resource: "pods"}, metrics.NewWatcherMetricsObservers(schema.GroupResource{Resource: "pods"}), fakeClock, "", watchSelector{}, 0, nil)
	w.state = cacheWatcherWaitingForBookmark
	w.bookmarkAfterResourceVersion = 10
	w.input <- watcherInput{interval: intervalFromEvents(initEvents)}
	go w.process(ctx)
	watchInitializationSignal.Wait()

	// note that we can add three events even though the chanSize is two because
	// one event has been popped off from the input chan
	if !w.add(&watchCacheEvent{
		Object:          makePod(5),
		ResourceVersion: 5,
		RecordTime:      fakeClock.Now().Add(-2 * time.Second),
		timeline: metrics.DispatchTimeline{
			metrics.PointStorageDecoded:  fakeClock.Now().Add(-2 * time.Second),
			metrics.PointCacheReceived:   fakeClock.Now().Add(-1 * time.Second),
			metrics.PointDispatchStarted: fakeClock.Now().Add(-500 * time.Millisecond),
			metrics.PointWatcherEnqueued: fakeClock.Now().Add(-500 * time.Millisecond),
		},
	}, time.NewTimer(1*time.Second)) {
		t.Fatal("failed adding an even to the watcher")
	}
	if !w.nonblockingAdd(&watchCacheEvent{Type: watch.Bookmark, ResourceVersion: 10, Object: &v1.Pod{ObjectMeta: metav1.ObjectMeta{ResourceVersion: "10"}}}) {
		t.Fatal("failed adding an even to the watcher")
	}
	require.Equal(t, uint64(10), w.dispatchedResourceVersion)
	if !w.add(&watchCacheEvent{
		Object:          makePod(15),
		ResourceVersion: 15,
		RecordTime:      fakeClock.Now().Add(-2 * time.Second),
		timeline: metrics.DispatchTimeline{
			metrics.PointStorageDecoded:  fakeClock.Now().Add(-2 * time.Second),
			metrics.PointCacheReceived:   fakeClock.Now().Add(-1 * time.Second),
			metrics.PointDispatchStarted: fakeClock.Now().Add(-500 * time.Millisecond),
			metrics.PointWatcherEnqueued: fakeClock.Now().Add(-500 * time.Millisecond),
		},
	}, time.NewTimer(1*time.Second)) {
		t.Fatal("failed adding an even to the watcher")
	}
	if w.add(&watchCacheEvent{Object: makePod(20), ResourceVersion: 20}, time.NewTimer(1*time.Second)) {
		t.Fatal("expected the add method to fail")
	}
	require.Equal(t, uint64(19), w.dispatchedResourceVersion)
	if err := wait.PollImmediate(5*time.Millisecond, 5*time.Second, func() (bool, error) {
		lock.RLock()
		defer lock.RUnlock()
		return count == 1, nil
	}); err != nil {
		t.Fatalf("expected forget() to be called once, just from the w.add() method: %v", err)
	}

	if !w.stopped {
		t.Fatal("expected the watcher to be stopped but it wasn't")
	}
	verifyEvents(t, w, []watch.Event{
		{Type: watch.Added, Object: makePod(1)},
		{Type: watch.Added, Object: makePod(2)},
		{Type: watch.Added, Object: makePod(5)},
		{Type: watch.Bookmark, Object: &v1.Pod{
			ObjectMeta: metav1.ObjectMeta{
				ResourceVersion: "10",
				Annotations:     map[string]string{metav1.InitialEventsAnnotationKey: "true"},
			},
		}},
		{Type: watch.Added, Object: makePod(15)},
	}, true)

	if err := wait.PollImmediate(5*time.Millisecond, 5*time.Second, func() (bool, error) {
		lock.RLock()
		defer lock.RUnlock()
		return count == 2, nil
	}); err != nil {
		t.Fatalf("expected forget() to be called twice, the second call is from w.Stop() method called from  w.process(): %v", err)
	}

	expected := `
# HELP apiserver_watch_events_dispatch_duration_seconds [ALPHA] Histogram of watch event dispatch latency broken by resource type and pipeline stage. The 'total' stage is the end-to-end latency of a delivered event.
# TYPE apiserver_watch_events_dispatch_duration_seconds histogram
apiserver_watch_events_dispatch_duration_seconds_bucket{group="",resource="pods",stage="cacher_queue_latency",le="+Inf"} 2
apiserver_watch_events_dispatch_duration_seconds_sum{group="",resource="pods",stage="cacher_queue_latency"} 1
apiserver_watch_events_dispatch_duration_seconds_count{group="",resource="pods",stage="cacher_queue_latency"} 2
apiserver_watch_events_dispatch_duration_seconds_bucket{group="",resource="pods",stage="storage_to_cache",le="+Inf"} 2
apiserver_watch_events_dispatch_duration_seconds_sum{group="",resource="pods",stage="storage_to_cache"} 2
apiserver_watch_events_dispatch_duration_seconds_count{group="",resource="pods",stage="storage_to_cache"} 2
apiserver_watch_events_dispatch_duration_seconds_bucket{group="",resource="pods",stage="total",le="+Inf"} 2
apiserver_watch_events_dispatch_duration_seconds_sum{group="",resource="pods",stage="total"} 4
apiserver_watch_events_dispatch_duration_seconds_count{group="",resource="pods",stage="total"} 2
apiserver_watch_events_dispatch_duration_seconds_bucket{group="",resource="pods",stage="watcher_queue_latency",le="+Inf"} 2
apiserver_watch_events_dispatch_duration_seconds_sum{group="",resource="pods",stage="watcher_queue_latency"} 1
apiserver_watch_events_dispatch_duration_seconds_count{group="",resource="pods",stage="watcher_queue_latency"} 2
apiserver_watch_events_dispatch_duration_seconds_bucket{group="",resource="pods",stage="watcher_to_client_handler",le="+Inf"} 2
apiserver_watch_events_dispatch_duration_seconds_sum{group="",resource="pods",stage="watcher_to_client_handler"} 0
apiserver_watch_events_dispatch_duration_seconds_count{group="",resource="pods",stage="watcher_to_client_handler"} 2
`
	if err := testutil.GatherAndCompare(gatherWithoutBuckets(registry), strings.NewReader(expected), "apiserver_watch_events_dispatch_duration_seconds"); err != nil {
		t.Fatal(err)
	}
}

func TestBookmarkAfterResourceVersionWatchers(t *testing.T) {
	newWatcher := func(id string, deadline time.Time) *cacheWatcher {
		w := newCacheWatcher(0, filterAny, func(bool) {}, storage.APIObjectVersioner{}, deadline, true, schema.GroupResource{Resource: "pods"}, metrics.NewNoopWatcherMetricsObservers(), nil, id, watchSelector{}, 0, nil)
		w.state = cacheWatcherWaitingForBookmark
		w.bookmarkAfterResourceVersion = 10
		return w
	}

	clock := testingclock.NewFakeClock(time.Now())
	target := newTimeBucketWatchers(clock, defaultBookmarkFrequency)
	if !target.addWatcherThreadUnsafe(newWatcher("1", clock.Now().Add(2*time.Minute))) {
		t.Fatal("failed adding an even to the watcher")
	}

	// the watcher is immediately expired (it's waiting for bookmark, so it is scheduled immediately)
	ret := target.popExpiredWatchersThreadUnsafe()
	if len(ret) != 1 || len(ret[0]) != 1 {
		t.Fatalf("expected only one watcher to be expired")
	}
	if !target.addWatcherThreadUnsafe(ret[0][0]) {
		t.Fatal("failed adding an even to the watcher")
	}

	// after one second time the watcher is still expired
	clock.Step(1 * time.Second)
	ret = target.popExpiredWatchersThreadUnsafe()
	if len(ret) != 1 || len(ret[0]) != 1 {
		t.Fatalf("expected only one watcher to be expired")
	}
	if !target.addWatcherThreadUnsafe(ret[0][0]) {
		t.Fatal("failed adding an even to the watcher")
	}

	// after 29 seconds the watcher is still expired
	clock.Step(29 * time.Second)
	ret = target.popExpiredWatchersThreadUnsafe()
	if len(ret) != 1 || len(ret[0]) != 1 {
		t.Fatalf("expected only one watcher to be expired")
	}

	// after confirming the watcher is not expired immediately
	ret[0][0].markBookmarkAfterRvAsReceived(&watchCacheEvent{Type: watch.Bookmark, ResourceVersion: 10, Object: &v1.Pod{}})
	if !target.addWatcherThreadUnsafe(ret[0][0]) {
		t.Fatal("failed adding an even to the watcher")
	}
	clock.Step(30 * time.Second)
	ret = target.popExpiredWatchersThreadUnsafe()
	if len(ret) != 0 {
		t.Fatalf("didn't expect any watchers to be expired")
	}

	clock.Step(30 * time.Second)
	ret = target.popExpiredWatchersThreadUnsafe()
	if len(ret) != 1 || len(ret[0]) != 1 {
		t.Fatalf("expected only one watcher to be expired")
	}
}

func gatherWithoutBuckets(gatherer compbasemetrics.Gatherer) testutil.GathererFunc {
	return func() ([]*testutil.MetricFamily, error) {
		got, err := gatherer.Gather()
		for _, mf := range got {
			for _, m := range mf.Metric {
				if m.Histogram == nil {
					continue
				}
				m.Histogram.Bucket = nil
			}
		}
		return got, err
	}
}

// filterAny allways passes the watch events as recursive on "" prefix with no predicate will always pass the filtering. GroupResource is just for logging.
var filterAny watchEventFilter = newWatchEventFilter("", storage.ListOptions{Recursive: true, Predicate: storage.Everything}, schema.GroupResource{Resource: "pods"})

func TestGetShallowCopyObject(t *testing.T) {
	t.Run("typed struct", func(t *testing.T) {
		orig := &v1.Pod{
			ObjectMeta: metav1.ObjectMeta{
				Name:   "pod-1",
				Labels: map[string]string{"app": "test"},
			},
		}
		copied := getShallowCopyObject(orig).(*v1.Pod)
		if copied == orig {
			t.Fatalf("expected new struct pointer, got same pointer")
		}
		copied.GetObjectKind().SetGroupVersionKind(v1.SchemeGroupVersion.WithKind("Pod"))
		if orig.APIVersion != "" || orig.Kind != "" {
			t.Errorf("expected original TypeMeta to remain empty, got %v", orig.TypeMeta)
		}
		if reflect.ValueOf(copied.Labels).Pointer() != reflect.ValueOf(orig.Labels).Pointer() {
			t.Errorf("expected shallow copy to share nested map")
		}
	})

	t.Run("unstructured", func(t *testing.T) {
		nested := map[string]interface{}{"key": "val"}
		orig := &unstructured.Unstructured{
			Object: map[string]interface{}{
				"apiVersion": "v1",
				"kind":       "Pod",
				"spec":       nested,
			},
		}
		copied := getShallowCopyObject(orig).(*unstructured.Unstructured)
		if copied == orig {
			t.Fatalf("expected new Unstructured pointer, got same pointer")
		}
		copied.SetGroupVersionKind(schema.GroupVersionKind{Group: "example.com", Version: "v2", Kind: "Custom"})
		if orig.GetAPIVersion() != "v1" || orig.GetKind() != "Pod" {
			t.Errorf("expected original GVK to remain v1/Pod, got %s/%s", orig.GetAPIVersion(), orig.GetKind())
		}
		if reflect.ValueOf(copied.Object["spec"]).Pointer() != reflect.ValueOf(orig.Object["spec"]).Pointer() {
			t.Errorf("expected shallow copy to share nested spec map")
		}
	})

	t.Run("cachingObject", func(t *testing.T) {
		co, err := newCachingObject(&v1.Pod{})
		if err != nil {
			t.Fatal(err)
		}
		if got := getShallowCopyObject(co); got != co {
			t.Errorf("expected same cachingObject pointer, got %#v", got)
		}
	})
}
