/*
Copyright 2022 The Kubernetes Authors.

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

package events

import (
	"context"
	"reflect"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	eventsv1 "k8s.io/api/events/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/kubernetes/fake"
	"k8s.io/klog/v2/ktesting"
)

func TestRecordEventToSink(t *testing.T) {
	nonIsomorphicEvent := eventsv1.Event{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "test",
			Namespace: metav1.NamespaceDefault,
		},
		Series: nil,
	}

	isomorphicEvent := *nonIsomorphicEvent.DeepCopy()
	isomorphicEvent.Series = &eventsv1.EventSeries{Count: 2}

	testCases := []struct {
		name                  string
		eventsToRecord        []eventsv1.Event
		expectedRecordedEvent eventsv1.Event
	}{
		{
			name: "record one Event",
			eventsToRecord: []eventsv1.Event{
				nonIsomorphicEvent,
			},
			expectedRecordedEvent: nonIsomorphicEvent,
		},
		{
			name: "record one Event followed by an isomorphic one",
			eventsToRecord: []eventsv1.Event{
				nonIsomorphicEvent,
				isomorphicEvent,
			},
			expectedRecordedEvent: isomorphicEvent,
		},
		{
			name: "record one isomorphic Event before the original",
			eventsToRecord: []eventsv1.Event{
				isomorphicEvent,
				nonIsomorphicEvent,
			},
			expectedRecordedEvent: isomorphicEvent,
		},
		{
			name: "record one isomorphic Event without one already existing",
			eventsToRecord: []eventsv1.Event{
				isomorphicEvent,
			},
			expectedRecordedEvent: isomorphicEvent,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			kubeClient := fake.NewSimpleClientset()
			eventSink := &EventSinkImpl{Interface: kubeClient.EventsV1()}

			for _, ev := range tc.eventsToRecord {
				recordEvent(ctx, eventSink, &ev)
			}

			recordedEvents, err := kubeClient.EventsV1().Events(metav1.NamespaceDefault).List(context.TODO(), metav1.ListOptions{})
			if err != nil {
				t.Errorf("expected to be able to list Events from fake client")
			}

			if len(recordedEvents.Items) != 1 {
				t.Errorf("expected one Event to be recorded, found: %d", len(recordedEvents.Items))
			}

			recordedEvent := recordedEvents.Items[0]
			if !reflect.DeepEqual(recordedEvent, tc.expectedRecordedEvent) {
				t.Errorf("expected to have recorded Event: %#+v, got: %#+v\n diff: %s", tc.expectedRecordedEvent, recordedEvent, cmp.Diff(tc.expectedRecordedEvent, recordedEvent))
			}
		})
	}
}

func TestLazyEventsBroadcaster(t *testing.T) {
	kubeClient := fake.NewSimpleClientset()
	broadcaster := NewBroadcaster(&EventSinkImpl{Interface: kubeClient.EventsV1()}).(*eventBroadcasterImpl)
	defer broadcaster.Shutdown()

	blockCh := make(chan struct{})
	firstEntered := make(chan struct{})
	doneBurst := make(chan struct{})
	var delivered int
	stopWatcher, err := broadcaster.StartEventWatcher(func(_ runtime.Object) {
		if delivered == 0 {
			close(firstEntered)
			<-blockCh
		}
		delivered++
		if delivered == 64 {
			close(doneBurst)
		}
	})
	if err != nil {
		t.Fatalf("StartEventWatcher failed: %v", err)
	}
	defer stopWatcher()

	broadcaster.Broadcaster.mu.RLock()
	w := broadcaster.Broadcaster.watchers[0]
	broadcaster.Broadcaster.mu.RUnlock()

	w.mu.Lock()
	if w.queue != nil || w.started {
		w.mu.Unlock()
		t.Fatalf("expected idle events watcher to have nil queue and started=false")
	}
	w.mu.Unlock()

	for i := 0; i < 64; i++ {
		ev := &eventsv1.Event{ObjectMeta: metav1.ObjectMeta{Name: "ev"}}
		sent, err := broadcaster.Broadcaster.ActionOrDrop("ADDED", ev)
		if err != nil || !sent {
			t.Fatalf("unexpected ActionOrDrop(%d) result: (%v, %v)", i, sent, err)
		}
		if i == 0 {
			<-firstEntered
		}
	}

	w.mu.Lock()
	peakCap := cap(w.queue)
	w.mu.Unlock()
	if peakCap <= maxRetainedWatcherQueueCapacity {
		t.Fatalf("expected burst queue cap > %d, got %d", maxRetainedWatcherQueueCapacity, peakCap)
	}

	close(blockCh)
	<-doneBurst

	// Poll briefly for queue slice release after draining >32-slot burst.
	for i := 0; i < 100; i++ {
		w.mu.Lock()
		released := w.count == 0 && w.queue == nil
		w.mu.Unlock()
		if released {
			return
		}
		time.Sleep(time.Millisecond)
	}
	w.mu.Lock()
	t.Fatalf("expected burst queue to shrink to nil after drain, got count=%d cap=%d", w.count, cap(w.queue))
	w.mu.Unlock()
}
