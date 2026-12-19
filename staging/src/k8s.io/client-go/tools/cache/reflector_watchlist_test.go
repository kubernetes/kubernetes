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

package cache

import (
	"context"
	"errors"
	"fmt"
	goruntime "runtime"
	"sort"
	"sync"
	"testing"
	"testing/synctest"
	"time"
	"weak"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"github.com/stretchr/testify/require"

	v1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/watch"
	clientfeatures "k8s.io/client-go/features"
	clientfeaturestesting "k8s.io/client-go/features/testing"
	"k8s.io/klog/v2"
	"k8s.io/klog/v2/ktesting"
	testingclock "k8s.io/utils/clock/testing"
	"k8s.io/utils/ptr"
)

type lwSupportsWatchListSemantics struct{ fakeListWatcher }

func (lw *lwSupportsWatchListSemantics) IsWatchListSemanticsUnSupported() bool { return false }

type lwDoesNotSupportWatchListSemantics struct{ fakeListWatcher }

func (lw *lwDoesNotSupportWatchListSemantics) IsWatchListSemanticsUnSupported() bool { return true }

type lwNoWatchListSemanticsUnSupportedExposed struct{ fakeListWatcher }

func TestWatchListStopsWatcherOnReplaceError(t *testing.T) {
	logger, ctx := ktesting.NewTestContext(t)
	clientfeaturestesting.SetFeatureDuringTest(t, clientfeatures.WatchListClient, true)
	w := watch.NewFakeWithOptions(watch.FakeOptions{Logger: &logger, ChannelSize: 2})
	w.Add(&v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "pod", ResourceVersion: "1"}})
	w.Action(watch.Bookmark, &v1.Pod{ObjectMeta: metav1.ObjectMeta{
		ResourceVersion: "1",
		Annotations:     map[string]string{metav1.InitialEventsAnnotationKey: "true"},
	}})

	store := NewStore(func(interface{}) (string, error) { return "", errors.New("store key unavailable") })
	lw := &ListWatch{
		WatchFunc: func(metav1.ListOptions) (watch.Interface, error) {
			return w, nil
		},
		ListFunc: func(metav1.ListOptions) (runtime.Object, error) {
			return nil, errors.New("fallback list failed")
		},
	}
	r := NewReflectorWithOptions(lw, &v1.Pod{}, store, ReflectorOptions{})

	require.Error(t, r.ListAndWatchWithContext(ctx))
	require.True(t, w.IsStopped(), "watcher must be stopped after Replace fails")
}

func TestNewReflectorWithDisablementWatchList(t *testing.T) {
	scenarios := []struct {
		name                    string
		enableWatchListClientFG bool
		lw                      ListerWatcher
		expectUseWatchListValue bool
	}{
		{
			name:                    "WatchListClient feature gate off, client supports WatchList semantics",
			enableWatchListClientFG: false,
			lw:                      &lwSupportsWatchListSemantics{},
			expectUseWatchListValue: false,
		},
		{
			name:                    "WatchListClient feature gate on, client supports WatchList semantics",
			enableWatchListClientFG: true,
			lw:                      &lwSupportsWatchListSemantics{},
			expectUseWatchListValue: true,
		},
		{
			name:                    "WatchListClient feature gate on, client doesn't support the WatchList semantics",
			enableWatchListClientFG: true,
			lw:                      &lwDoesNotSupportWatchListSemantics{},
			expectUseWatchListValue: false,
		},
		{
			name:                    "WatchListClient feature gate on, client doesn't expose the IsWatchListSemanticsUnSupported method",
			enableWatchListClientFG: true,
			lw:                      &lwNoWatchListSemanticsUnSupportedExposed{},
			expectUseWatchListValue: true,
		},
	}

	for _, scenario := range scenarios {
		t.Run(scenario.name, func(t *testing.T) {
			clientfeaturestesting.SetFeatureDuringTest(t, clientfeatures.WatchListClient, scenario.enableWatchListClientFG)

			r := NewReflectorWithOptions(scenario.lw, struct{}{}, &fakeStore{}, ReflectorOptions{})

			if r.useWatchList != scenario.expectUseWatchListValue {
				t.Fatalf("got: %v, want: %v", r.useWatchList, scenario.expectUseWatchListValue)
			}
		})
	}
}

func TestInitialEventsEndBookmarkTicker(t *testing.T) {
	assertNoEvents := func(t *testing.T, c <-chan time.Time) {
		select {
		case e := <-c:
			t.Errorf("Unexpected: %#v event received, expected no events", e)
		default:
			return
		}
	}

	t.Run("testing NoopInitialEventsEndBookmarkTicker", func(t *testing.T) {
		logger, _ := ktesting.NewTestContext(t)
		clock := testingclock.NewFakeClock(time.Now())
		target := newInitialEventsEndBookmarkTickerInternal(logger, "testName", clock, clock.Now(), time.Second, false)

		clock.Step(30 * time.Second)
		assertNoEvents(t, target.C())
		actualWarning := target.produceWarningIfExpired()

		require.Empty(t, actualWarning, "didn't expect any warning")
		// validate if the other methods don't produce panic
		target.warnIfExpired()
		target.observeLastEventTimeStamp(clock.Now())

		// make sure that after calling the other methods
		// nothing hasn't changed
		actualWarning = target.produceWarningIfExpired()
		require.Empty(t, actualWarning, "didn't expect any warning")
		assertNoEvents(t, target.C())

		target.Stop()
	})

	t.Run("testing InitialEventsEndBookmarkTicker backed by a fake clock", func(t *testing.T) {
		logger, _ := ktesting.NewTestContext(t)
		clock := testingclock.NewFakeClock(time.Now())
		target := newInitialEventsEndBookmarkTickerInternal(logger, "testName", clock, clock.Now(), time.Second, true)
		clock.Step(500 * time.Millisecond)
		assertNoEvents(t, target.C())

		clock.Step(500 * time.Millisecond)
		<-target.C()
		actualWarning := target.produceWarningIfExpired()
		require.Equal(t, errors.New("testName: awaiting required bookmark event for initial events stream, no events received for 1s"), actualWarning)

		clock.Step(time.Second)
		<-target.C()
		actualWarning = target.produceWarningIfExpired()
		require.Equal(t, errors.New("testName: awaiting required bookmark event for initial events stream, no events received for 2s"), actualWarning)

		target.observeLastEventTimeStamp(clock.Now())
		clock.Step(500 * time.Millisecond)
		assertNoEvents(t, target.C())

		clock.Step(500 * time.Millisecond)
		<-target.C()
		actualWarning = target.produceWarningIfExpired()
		require.Equal(t, errors.New("testName: hasn't received required bookmark event marking the end of initial events stream, received last event 1s ago"), actualWarning)

		clock.Step(time.Second)
		<-target.C()
		actualWarning = target.produceWarningIfExpired()
		require.Equal(t, errors.New("testName: hasn't received required bookmark event marking the end of initial events stream, received last event 2s ago"), actualWarning)

		target.Stop()
		assertNoEvents(t, target.C())
	})
}

func TestWatchListResourceVersion(t *testing.T) {
	scenarios := []struct {
		name                    string
		watchEvents             []watch.Event
		expectedResourceVersion string
	}{
		{
			name:                    "empty resource version",
			watchEvents:             []watch.Event{},
			expectedResourceVersion: "",
		},
		{
			name:                    "empty resource version without bookmark event",
			watchEvents:             []watch.Event{{Type: watch.Added, Object: makePod("p1", "1")}},
			expectedResourceVersion: "",
		},
		{
			name: "non empty resource version with bookmark event and initial events annotation",
			watchEvents: []watch.Event{
				{Type: watch.Added, Object: makePod("p1", "1")},
				{Type: watch.Bookmark, Object: &v1.Pod{
					ObjectMeta: metav1.ObjectMeta{
						ResourceVersion: "2",
						Annotations:     map[string]string{metav1.InitialEventsAnnotationKey: "true"},
					},
				}},
			},
			expectedResourceVersion: "2",
		},
	}
	for _, scenario := range scenarios {
		t.Run(scenario.name, func(t *testing.T) {
			scenario := scenario
			_, ctx := ktesting.NewTestContext(t)
			clientfeaturestesting.SetFeatureDuringTest(t, clientfeatures.WatchListClient, true)

			lw, s, r, ctx, cancel := testData(ctx)

			go func() {
				for _, e := range scenario.watchEvents {
					lw.fakeWatcher.Action(e.Type, e.Object)
				}
				cancel(errors.New("done"))
			}()

			curRV := ""
			trackRV := func(rv string, eventReceivedBesidesAdded bool) {
				if eventReceivedBesidesAdded {
					curRV = rv
				}
			}

			_, err := handleListWatch(ctx, time.Now(), lw, s, r.expectedType, r.expectedGVK, r.name, r.typeDescription, trackRV, r.clock, nevererrc)
			if err != nil && !errors.Is(err, errorStopRequested) {
				t.Errorf("expected errorStopRequested, got %v", err)
			}

			require.Equal(t, scenario.expectedResourceVersion, curRV)
		})
	}
}

func TestWatchList(t *testing.T) {
	scenarios := []struct {
		name                string
		disableUseWatchList bool

		// closes listWatcher after sending the specified number of watch events
		closeAfterWatchEvents int
		// closes listWatcher after getting the specified number of watch requests
		closeAfterWatchRequests int
		// closes listWatcher after getting the specified number of list requests
		closeAfterListRequests int

		// stops Watcher after sending the specified number of watch events
		stopAfterWatchEvents int

		watchOptionsPredicate func(options metav1.ListOptions) error
		watchEvents           []watch.Event
		podList               *v1.PodList

		expectedRequestOptions []metav1.ListOptions
		expectedWatchRequests  int
		expectedListRequests   int
		expectedStoreContent   []v1.Pod
		expectedError          error
	}{
		{
			name:                  "the reflector won't be synced if the bookmark event has been received",
			watchEvents:           []watch.Event{{Type: watch.Added, Object: makePod("p1", "1")}},
			closeAfterWatchEvents: 1,
			expectedWatchRequests: 1,
			expectedRequestOptions: []metav1.ListOptions{{
				SendInitialEvents:    ptr.To(true),
				AllowWatchBookmarks:  true,
				ResourceVersionMatch: metav1.ResourceVersionMatchNotOlderThan,
				TimeoutSeconds:       ptr.To[int64](1),
			}},
		},
		{
			name:                    "the reflector uses the old LIST/WATCH semantics if the UseWatchList is turned off",
			disableUseWatchList:     true,
			closeAfterWatchRequests: 1,
			podList: &v1.PodList{
				ListMeta: metav1.ListMeta{ResourceVersion: "1"},
				Items:    []v1.Pod{*makePod("p1", "1")},
			},
			expectedWatchRequests: 1,
			expectedListRequests:  1,
			expectedRequestOptions: []metav1.ListOptions{
				{
					ResourceVersion: "0",
					Limit:           500,
				},
				{
					AllowWatchBookmarks: true,
					ResourceVersion:     "1",
					TimeoutSeconds:      ptr.To[int64](1),
				}},
			expectedStoreContent: []v1.Pod{*makePod("p1", "1")},
		},
		{
			name: "returning any other error than apierrors.NewInvalid forces fallback",
			watchOptionsPredicate: func(options metav1.ListOptions) error {
				if options.SendInitialEvents != nil && *options.SendInitialEvents {
					return fmt.Errorf("dummy error")
				}
				return nil
			},
			podList: &v1.PodList{
				ListMeta: metav1.ListMeta{ResourceVersion: "1"},
				Items:    []v1.Pod{*makePod("p1", "1")},
			},
			closeAfterWatchEvents: 1,
			watchEvents:           []watch.Event{{Type: watch.Added, Object: makePod("p2", "2")}},
			expectedWatchRequests: 2,
			expectedListRequests:  1,
			expectedStoreContent:  []v1.Pod{*makePod("p1", "1"), *makePod("p2", "2")},
			expectedRequestOptions: []metav1.ListOptions{
				{
					SendInitialEvents:    ptr.To(true),
					AllowWatchBookmarks:  true,
					ResourceVersionMatch: metav1.ResourceVersionMatchNotOlderThan,
					TimeoutSeconds:       ptr.To[int64](1),
				},
				{
					ResourceVersion: "0",
					Limit:           500,
				},
				{
					AllowWatchBookmarks: true,
					ResourceVersion:     "1",
					TimeoutSeconds:      ptr.To[int64](1),
				},
			},
		},
		{
			name: "the reflector can fall back to old LIST/WATCH semantics when a server doesn't support streaming",
			watchOptionsPredicate: func(options metav1.ListOptions) error {
				if options.SendInitialEvents != nil && *options.SendInitialEvents {
					return apierrors.NewInvalid(schema.GroupKind{}, "streaming is not allowed", nil)
				}
				return nil
			},
			podList: &v1.PodList{
				ListMeta: metav1.ListMeta{ResourceVersion: "1"},
				Items:    []v1.Pod{*makePod("p1", "1")},
			},
			closeAfterWatchEvents: 1,
			watchEvents:           []watch.Event{{Type: watch.Added, Object: makePod("p2", "2")}},
			expectedWatchRequests: 2,
			expectedListRequests:  1,
			expectedStoreContent:  []v1.Pod{*makePod("p1", "1"), *makePod("p2", "2")},
			expectedRequestOptions: []metav1.ListOptions{
				{
					SendInitialEvents:    ptr.To(true),
					AllowWatchBookmarks:  true,
					ResourceVersionMatch: metav1.ResourceVersionMatchNotOlderThan,
					TimeoutSeconds:       ptr.To[int64](1),
				},
				{
					ResourceVersion: "0",
					Limit:           500,
				},
				{
					AllowWatchBookmarks: true,
					ResourceVersion:     "1",
					TimeoutSeconds:      ptr.To[int64](1),
				},
			},
		},
		{
			name:                  "prove that the reflector is synced after receiving a bookmark event",
			closeAfterWatchEvents: 3,
			watchEvents: []watch.Event{
				{Type: watch.Added, Object: makePod("p1", "1")},
				{Type: watch.Added, Object: makePod("p2", "2")},
				{Type: watch.Bookmark, Object: &v1.Pod{
					ObjectMeta: metav1.ObjectMeta{
						ResourceVersion: "2",
						Annotations:     map[string]string{metav1.InitialEventsAnnotationKey: "true"},
					},
				}},
			},
			expectedWatchRequests: 1,
			expectedRequestOptions: []metav1.ListOptions{{
				SendInitialEvents:    ptr.To(true),
				AllowWatchBookmarks:  true,
				ResourceVersionMatch: metav1.ResourceVersionMatchNotOlderThan,
				TimeoutSeconds:       ptr.To[int64](1),
			}},
			expectedStoreContent: []v1.Pod{*makePod("p1", "1"), *makePod("p2", "2")},
		},
		{
			name:                  "check if Updates and Deletes events are propagated during streaming (until the bookmark is received)",
			closeAfterWatchEvents: 6,
			watchEvents: []watch.Event{
				{Type: watch.Added, Object: makePod("p1", "1")},
				{Type: watch.Added, Object: makePod("p2", "2")},
				{Type: watch.Modified, Object: func() runtime.Object {
					p1 := makePod("p1", "3")
					p1.Spec.ActiveDeadlineSeconds = ptr.To[int64](12)
					return p1
				}()},
				{Type: watch.Added, Object: makePod("p3", "4")},
				{Type: watch.Deleted, Object: makePod("p3", "5")},
				{Type: watch.Bookmark, Object: &v1.Pod{
					ObjectMeta: metav1.ObjectMeta{
						ResourceVersion: "5",
						Annotations:     map[string]string{metav1.InitialEventsAnnotationKey: "true"},
					},
				}},
			},
			expectedWatchRequests: 1,
			expectedRequestOptions: []metav1.ListOptions{{
				SendInitialEvents:    ptr.To(true),
				AllowWatchBookmarks:  true,
				ResourceVersionMatch: metav1.ResourceVersionMatchNotOlderThan,
				TimeoutSeconds:       ptr.To[int64](1),
			}},
			expectedStoreContent: []v1.Pod{
				*makePod("p2", "2"),
				func() v1.Pod {
					p1 := *makePod("p1", "3")
					p1.Spec.ActiveDeadlineSeconds = ptr.To[int64](12)
					return p1
				}(),
			},
		},
		{
			name: "checks if the reflector retries 429",
			watchOptionsPredicate: func() func(options metav1.ListOptions) error {
				counter := 1
				return func(options metav1.ListOptions) error {
					if counter < 3 {
						counter++
						return apierrors.NewTooManyRequests("busy, check again later", 1)
					}
					return nil
				}
			}(),
			closeAfterWatchEvents: 2,
			watchEvents: []watch.Event{
				{Type: watch.Added, Object: makePod("p1", "1")},
				{Type: watch.Bookmark, Object: &v1.Pod{
					ObjectMeta: metav1.ObjectMeta{
						ResourceVersion: "2",
						Annotations:     map[string]string{metav1.InitialEventsAnnotationKey: "true"},
					},
				}},
			},
			expectedWatchRequests: 3,
			expectedRequestOptions: []metav1.ListOptions{
				{
					SendInitialEvents:    ptr.To(true),
					AllowWatchBookmarks:  true,
					ResourceVersionMatch: metav1.ResourceVersionMatchNotOlderThan,
					TimeoutSeconds:       ptr.To[int64](1),
				},
				{
					SendInitialEvents:    ptr.To(true),
					AllowWatchBookmarks:  true,
					ResourceVersionMatch: metav1.ResourceVersionMatchNotOlderThan,
					TimeoutSeconds:       ptr.To[int64](1),
				},
				{
					SendInitialEvents:    ptr.To(true),
					AllowWatchBookmarks:  true,
					ResourceVersionMatch: metav1.ResourceVersionMatchNotOlderThan,
					TimeoutSeconds:       ptr.To[int64](1),
				},
			},
			expectedStoreContent: []v1.Pod{*makePod("p1", "1")},
		},
		{
			name:                  "check if stopping a watcher before sync results in creating a new watch-list request",
			stopAfterWatchEvents:  1,
			closeAfterWatchEvents: 3,
			watchEvents: []watch.Event{
				{Type: watch.Added, Object: makePod("p1", "1")},
				// second request
				{Type: watch.Added, Object: makePod("p1", "1")},
				{Type: watch.Bookmark, Object: &v1.Pod{
					ObjectMeta: metav1.ObjectMeta{
						ResourceVersion: "1",
						Annotations:     map[string]string{metav1.InitialEventsAnnotationKey: "true"},
					},
				}},
			},
			expectedWatchRequests: 2,
			expectedRequestOptions: []metav1.ListOptions{
				{
					SendInitialEvents:    ptr.To(true),
					AllowWatchBookmarks:  true,
					ResourceVersionMatch: metav1.ResourceVersionMatchNotOlderThan,
					TimeoutSeconds:       ptr.To[int64](1),
				},
				{
					SendInitialEvents:    ptr.To(true),
					AllowWatchBookmarks:  true,
					ResourceVersionMatch: metav1.ResourceVersionMatchNotOlderThan,
					TimeoutSeconds:       ptr.To[int64](1),
				},
			},
			expectedStoreContent: []v1.Pod{*makePod("p1", "1")},
		},
		{
			name:                  "stopping a watcher after synchronization results in creating a new watch request",
			stopAfterWatchEvents:  4,
			closeAfterWatchEvents: 5,
			watchEvents: []watch.Event{
				{Type: watch.Added, Object: makePod("p1", "1")},
				{Type: watch.Added, Object: makePod("p2", "2")},
				{Type: watch.Bookmark, Object: &v1.Pod{
					ObjectMeta: metav1.ObjectMeta{
						ResourceVersion: "2",
						Annotations:     map[string]string{metav1.InitialEventsAnnotationKey: "true"},
					},
				}},
				{Type: watch.Added, Object: makePod("p3", "3")},
				// second request
				{Type: watch.Added, Object: makePod("p4", "4")},
			},
			expectedWatchRequests: 2,
			expectedRequestOptions: []metav1.ListOptions{
				{
					SendInitialEvents:    ptr.To(true),
					AllowWatchBookmarks:  true,
					ResourceVersionMatch: metav1.ResourceVersionMatchNotOlderThan,
					TimeoutSeconds:       ptr.To[int64](1),
				},
				{
					AllowWatchBookmarks: true,
					ResourceVersion:     "3",
					TimeoutSeconds:      ptr.To[int64](1),
				},
			},
			expectedStoreContent: []v1.Pod{*makePod("p1", "1"), *makePod("p2", "2"), *makePod("p3", "3"), *makePod("p4", "4")},
		},
		{
			name: "expiring an established watcher results in returning an error from the reflector",
			watchOptionsPredicate: func() func(options metav1.ListOptions) error {
				counter := 0
				return func(options metav1.ListOptions) error {
					counter++
					if counter == 2 {
						return apierrors.NewResourceExpired("rv already expired")
					}
					return nil
				}
			}(),
			stopAfterWatchEvents: 3,
			watchEvents: []watch.Event{
				{Type: watch.Added, Object: makePod("p1", "1")},
				{Type: watch.Bookmark, Object: &v1.Pod{
					ObjectMeta: metav1.ObjectMeta{
						ResourceVersion: "2",
						Annotations:     map[string]string{metav1.InitialEventsAnnotationKey: "true"},
					},
				}},
				{Type: watch.Added, Object: makePod("p3", "3")},
			},
			expectedWatchRequests: 2,
			expectedRequestOptions: []metav1.ListOptions{
				{
					SendInitialEvents:    ptr.To(true),
					AllowWatchBookmarks:  true,
					ResourceVersionMatch: metav1.ResourceVersionMatchNotOlderThan,
					TimeoutSeconds:       ptr.To[int64](1),
				},
				{
					AllowWatchBookmarks: true,
					ResourceVersion:     "3",
					TimeoutSeconds:      ptr.To[int64](1),
				},
			},
			expectedStoreContent: []v1.Pod{*makePod("p1", "1"), *makePod("p3", "3")},
			expectedError:        apierrors.NewResourceExpired("rv already expired"),
		},
		{
			name:                  "prove that the reflector is checking the value of the initialEventsEnd annotation",
			closeAfterWatchEvents: 3,
			watchEvents: []watch.Event{
				{Type: watch.Added, Object: makePod("p1", "1")},
				{Type: watch.Added, Object: makePod("p2", "2")},
				{Type: watch.Bookmark, Object: &v1.Pod{
					ObjectMeta: metav1.ObjectMeta{
						ResourceVersion: "2",
						Annotations:     map[string]string{metav1.InitialEventsAnnotationKey: "false"},
					},
				}},
			},
			expectedWatchRequests: 1,
			expectedRequestOptions: []metav1.ListOptions{{
				SendInitialEvents:    ptr.To(true),
				AllowWatchBookmarks:  true,
				ResourceVersionMatch: metav1.ResourceVersionMatchNotOlderThan,
				TimeoutSeconds:       ptr.To[int64](1),
			}},
		},
	}
	for _, s := range scenarios {
		t.Run(s.name, func(t *testing.T) {
			scenario := s // capture as local variable
			logger, ctx := ktesting.NewTestContext(t)
			clientfeaturestesting.SetFeatureDuringTest(t, clientfeatures.WatchListClient, !scenario.disableUseWatchList)
			listWatcher, store, reflector, ctx, cancel := testData(ctx)
			go func() {
				for i, e := range scenario.watchEvents {
					listWatcher.fakeWatcher.Action(e.Type, e.Object)
					if i+1 == scenario.stopAfterWatchEvents {
						listWatcher.StopAndRecreateWatch(logger)
						continue
					}
					if i+1 == scenario.closeAfterWatchEvents {
						cancel(fmt.Errorf("done after %d watch events", i))
					}
				}
			}()
			listWatcher.watchOptionsPredicate = scenario.watchOptionsPredicate
			listWatcher.closeAfterWatchRequests = scenario.closeAfterWatchRequests
			listWatcher.customListResponse = scenario.podList
			listWatcher.closeAfterListRequests = scenario.closeAfterListRequests

			err := reflector.ListAndWatchWithContext(ctx)
			if scenario.expectedError != nil && err == nil {
				t.Fatalf("expected error %q, got nil", scenario.expectedError)
			}
			if scenario.expectedError == nil && err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if scenario.expectedError != nil && err.Error() != scenario.expectedError.Error() {
				t.Fatalf("expected error %q, got %q", scenario.expectedError, err.Error())
			}

			verifyWatchCounter(t, listWatcher, scenario.expectedWatchRequests)
			verifyListCounter(t, listWatcher, scenario.expectedListRequests)
			verifyRequestOptions(t, listWatcher, scenario.expectedRequestOptions)
			verifyStore(t, store, scenario.expectedStoreContent)
		})
	}
}

func BenchmarkReflectorWatchList(b *testing.B) {
	for _, size := range []int{10_000, 100_000} {
		b.Run(fmt.Sprintf("pods=%d", size), func(b *testing.B) {
			logger := ktesting.NewLogger(b, ktesting.NewConfig(ktesting.Verbosity(0)))
			ctx := klog.NewContext(b.Context(), logger)
			pods := &v1.PodList{Items: make([]v1.Pod, size)}
			for i := range pods.Items {
				pods.Items[i] = *makePod(fmt.Sprintf("pod-%d", i), "1")
				pods.Items[i].Namespace = metav1.NamespaceDefault
			}
			bookmark := makePod("", "2")
			bookmark.Annotations = map[string]string{metav1.InitialEventsAnnotationKey: "true"}

			b.ReportAllocs()
			b.StopTimer()
			b.ResetTimer()
			for range b.N {
				// Preload the stream to measure snapshot construction and delivery to the queue.
				stream := watch.NewFakeWithOptions(watch.FakeOptions{Logger: &logger, ChannelSize: size + 1})
				for i := range pods.Items {
					stream.Add(&pods.Items[i])
				}
				stream.Action(watch.Bookmark, bookmark)
				lw := &fakeListWatcher{fakeWatcher: stream, customListResponse: pods}
				queue := NewRealFIFOWithOptions(RealFIFOOptions{Logger: &logger, AtomicEvents: true})
				r := NewReflectorWithOptions(lw, &v1.Pod{}, queue, ReflectorOptions{Logger: &logger})

				b.StartTimer()
				w, err := r.watchList(ctx)
				b.StopTimer()
				require.NoError(b, err)
				require.NotNil(b, w)
				w.Stop()

				deltas := queue.getItems()
				require.Len(b, deltas, 1)
				require.Equal(b, ReplacedAll, deltas[0].Type)
				snapshot, ok := deltas[0].Object.(ReplacedAllInfo)
				require.True(b, ok, "expected ReplacedAllInfo, got %T", deltas[0].Object)
				require.Len(b, snapshot.Objects, size)
				require.Equal(b, bookmark.ResourceVersion, snapshot.ResourceVersion)
			}
		})
	}
}

func verifyRequestOptions(t *testing.T, lw *fakeListWatcher, expectedRequestOptions []metav1.ListOptions) {
	if len(lw.requestOptions) != len(expectedRequestOptions) {
		t.Fatalf("expected to receive exactly %v requests, got %v", len(expectedRequestOptions), len(lw.requestOptions))
	}

	for index, expectedRequestOption := range expectedRequestOptions {
		actualRequestOption := lw.requestOptions[index]
		if actualRequestOption.TimeoutSeconds == nil && expectedRequestOption.TimeoutSeconds != nil {
			t.Fatalf("expected the request to specify TimeoutSeconds option but it didn't, actual = %#v, expected = %#v", actualRequestOption, expectedRequestOption)
		}
		if actualRequestOption.TimeoutSeconds != nil && expectedRequestOption.TimeoutSeconds == nil {
			t.Fatalf("unexpected TimeoutSeconds option specified, actual = %#v, expected = %#v", actualRequestOption, expectedRequestOption)
		}
		// ignore actual values
		actualRequestOption.TimeoutSeconds = nil
		expectedRequestOption.TimeoutSeconds = nil
		if !cmp.Equal(actualRequestOption, expectedRequestOption) {
			t.Fatalf("expected %#v, got %#v", expectedRequestOption, actualRequestOption)
		}
	}
}

func verifyListCounter(t *testing.T, lw *fakeListWatcher, expectedListCounter int) {
	if lw.listCounter != expectedListCounter {
		t.Fatalf("unexpected number of LIST requests, got: %v, expected: %v", lw.listCounter, expectedListCounter)
	}
}

func verifyWatchCounter(t *testing.T, lw *fakeListWatcher, expectedWatchCounter int) {
	if lw.watchCounter != expectedWatchCounter {
		t.Fatalf("unexpected number of WATCH requests, got: %v, expected: %v", lw.watchCounter, expectedWatchCounter)
	}
}

type byName []v1.Pod

func (a byName) Len() int           { return len(a) }
func (a byName) Less(i, j int) bool { return a[i].Name < a[j].Name }
func (a byName) Swap(i, j int)      { a[i], a[j] = a[j], a[i] }

func verifyStore(t *testing.T, s Store, expectedPods []v1.Pod) {
	rawPods := s.List()
	actualPods := []v1.Pod{}
	for _, p := range rawPods {
		actualPods = append(actualPods, *p.(*v1.Pod))
	}

	sort.Sort(byName(actualPods))
	sort.Sort(byName(expectedPods))
	if !cmp.Equal(actualPods, expectedPods, cmpopts.EquateEmpty()) {
		t.Fatalf("unexpected store content, diff: %s", cmp.Diff(actualPods, expectedPods))
	}
}

func makePod(name, rv string) *v1.Pod {
	return &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: name, ResourceVersion: rv, UID: types.UID(name)}}
}

func testData(ctx context.Context) (*fakeListWatcher, Store, *Reflector, context.Context, func(error)) {
	ctx, cancel := context.WithCancelCause(ctx)
	logger := klog.FromContext(ctx)
	s := NewStore(MetaNamespaceKeyFunc)
	lw := &fakeListWatcher{
		fakeWatcher: watch.NewFakeWithOptions(watch.FakeOptions{Logger: &logger}),
		stopFunc: func() {
			cancel(errors.New("time to stop"))
		},
	}
	r := NewReflector(lw, &v1.Pod{}, s, 0) //nolint:logcheck // Intentionally testing old API here.

	return lw, s, r, ctx, cancel
}

type fakeListWatcher struct {
	lock                    sync.Mutex
	fakeWatcher             *watch.FakeWatcher
	listCounter             int
	watchCounter            int
	closeAfterWatchRequests int
	closeAfterListRequests  int
	stopFunc                func()

	requestOptions []metav1.ListOptions

	customListResponse    *v1.PodList
	watchOptionsPredicate func(options metav1.ListOptions) error
}

func (lw *fakeListWatcher) List(options metav1.ListOptions) (runtime.Object, error) {
	lw.listCounter++
	lw.requestOptions = append(lw.requestOptions, options)
	if lw.listCounter == lw.closeAfterListRequests {
		lw.stopFunc()
	}
	if lw.customListResponse != nil {
		return lw.customListResponse, nil
	}
	return nil, fmt.Errorf("not implemented")
}

func (lw *fakeListWatcher) Watch(options metav1.ListOptions) (watch.Interface, error) {
	lw.watchCounter++
	lw.requestOptions = append(lw.requestOptions, options)
	if lw.watchCounter == lw.closeAfterWatchRequests {
		lw.stopFunc()
	}
	if lw.watchOptionsPredicate != nil {
		if err := lw.watchOptionsPredicate(options); err != nil {
			return nil, err
		}
	}
	lw.lock.Lock()
	defer lw.lock.Unlock()
	return lw.fakeWatcher, nil
}

func (lw *fakeListWatcher) StopAndRecreateWatch(logger klog.Logger) {
	lw.lock.Lock()
	defer lw.lock.Unlock()
	lw.fakeWatcher.Stop()
	lw.fakeWatcher = watch.NewFakeWithOptions(watch.FakeOptions{Logger: &logger})
}

func (lw *fakeListWatcher) Stop() {
	lw.lock.Lock()
	defer lw.lock.Unlock()
	lw.fakeWatcher.Stop()
}

func (lw *fakeListWatcher) ResultChan() <-chan watch.Event {
	lw.lock.Lock()
	defer lw.lock.Unlock()
	return lw.fakeWatcher.ResultChan()
}

// TestWatchListDoesNotRetainInitialWatcher checks that the watcher that served the
// initial watch-list stream can be garbage collected once its watch has ended and the
// reflector has restarted the watch, while ListAndWatchWithContext is still running.
// A real watcher holds decode buffers sized for the largest object in the initial stream.
func TestWatchListDoesNotRetainInitialWatcher(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		logger, ctx := ktesting.NewTestContext(t)
		clientfeaturestesting.SetFeatureDuringTest(t, clientfeatures.WatchListClient, true)
		ctx, cancel := context.WithCancel(ctx)
		defer cancel()

		var initialRef weak.Pointer[watch.FakeWatcher]
		replacementStarted := false

		lw := &ListWatch{
			WatchFunc: func(options metav1.ListOptions) (watch.Interface, error) {
				if !ptr.Deref(options.SendInitialEvents, false) {
					replacementStarted = true
					return watch.NewFakeWithOptions(watch.FakeOptions{Logger: &logger}), nil
				}
				initial := watch.NewFakeWithOptions(watch.FakeOptions{Logger: &logger, ChannelSize: 1})
				initial.Action(watch.Bookmark, &v1.Pod{ObjectMeta: metav1.ObjectMeta{
					ResourceVersion: "1",
					Annotations:     map[string]string{metav1.InitialEventsAnnotationKey: "true"},
				}})
				initialRef = weak.Make(initial)
				return initial, nil
			},
		}
		r := NewReflectorWithOptions(lw, &v1.Pod{}, NewStore(MetaNamespaceKeyFunc), ReflectorOptions{Logger: &logger})
		returned := false
		go func() {
			if err := r.ListAndWatchWithContext(ctx); err != nil {
				t.Errorf("ListAndWatch failed: %v", err)
			}
			returned = true
		}()

		// Wait until the reflector has consumed the initialization bookmark.
		synctest.Wait()
		// Advance virtual time so closing the stream does not cause a short-watch error.
		time.Sleep(time.Second)
		initialRef.Value().Stop()

		// Wait until the reflector is blocked waiting for events from the replacement watch.
		synctest.Wait()
		require.True(t, replacementStarted, "the reflector must open a replacement watch")
		goruntime.GC()
		require.Nil(t, initialRef.Value(), "the initial watcher must be collectible")
		require.False(t, returned, "ListAndWatch must still be running")
	})
}
