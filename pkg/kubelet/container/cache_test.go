/*
Copyright 2015 The Kubernetes Authors.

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

package container

import (
	"context"
	"fmt"
	"strconv"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/assert"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/ktesting"
)

func newTestCache() *cache {
	c := NewCache()
	return c.(*cache)
}

func TestCacheNotInitialized(t *testing.T) {
	cache := newTestCache()
	// If the global timestamp is not set, always return nil.
	d := cache.getIfNewerThan(types.UID("1234"), time.Time{})
	assert.Nil(t, d, "should return nil since cache is not initialized")
}

func getTestPodIDAndStatus(numContainers int) (types.UID, *PodStatus) {
	id := types.UID(strconv.FormatInt(time.Now().UnixNano(), 10))
	name := fmt.Sprintf("cache-foo-%s", string(id))
	namespace := "ns"
	var status *PodStatus
	if numContainers > 0 {
		status = &PodStatus{ID: id, Name: name, Namespace: namespace}
	} else {
		status = &PodStatus{ID: id}
	}
	for i := 0; i < numContainers; i++ {
		status.ContainerStatuses = append(status.ContainerStatuses, &Status{Name: strconv.Itoa(i)})
	}
	return id, status
}

func TestGetIfNewerThanWhenPodExists(t *testing.T) {
	cache := newTestCache()
	timestamp := time.Now()

	cases := []struct {
		cacheTime time.Time
		modified  time.Time
		observed  time.Time
		expected  bool
	}{
		{
			// Both the global cache timestamp and the modified time are newer
			// than the timestamp.
			cacheTime: timestamp.Add(time.Second),
			modified:  timestamp,
			expected:  true,
		},
		{
			// Global cache timestamp is newer, but the pod entry modified
			// time is older than the given timestamp. This means that the
			// entry is up-to-date even though it hasn't changed for a while.
			cacheTime: timestamp.Add(time.Second),
			modified:  timestamp.Add(-time.Second * 10),
			expected:  true,
		},
		{
			// Global cache timestamp is older, but the pod entry modified
			// time is newer than the given timestamp. This means that the
			// entry is up-to-date but the rest of the cache are still being
			// updated.
			cacheTime: timestamp.Add(-time.Second),
			modified:  timestamp.Add(time.Second * 3),
			expected:  true,
		},
		{
			// Both the global cache timestamp and the modified time are older
			// than the given timestamp.
			cacheTime: timestamp.Add(-time.Second),
			modified:  timestamp.Add(-time.Second),
			expected:  false,
		},
	}
	for i, c := range cases {
		podID, status := getTestPodIDAndStatus(2)
		cache.UpdateTime(c.cacheTime)
		cache.Set(podID, status, nil, c.modified)
		d := cache.getIfNewerThan(podID, timestamp)
		assert.Equal(t, c.expected, d != nil, "test[%d]", i)
	}
}

func TestGetPodNewerThanWhenPodDoesNotExist(t *testing.T) {
	cache := newTestCache()
	cacheTime := time.Now()
	cache.UpdateTime(cacheTime)
	podID := types.UID("1234")

	cases := []struct {
		timestamp time.Time
		expected  bool
	}{
		{
			timestamp: cacheTime.Add(-time.Second),
			expected:  true,
		},
		{
			timestamp: cacheTime.Add(time.Second),
			expected:  false,
		},
	}
	for i, c := range cases {
		d := cache.getIfNewerThan(podID, c.timestamp)
		assert.Equal(t, c.expected, d != nil, "test[%d]", i)
	}
}

func TestCacheSetAndGet(t *testing.T) {
	tCtx := ktesting.Init(t)
	cache := NewCache()
	cases := []struct {
		numContainers int
		error         error
	}{
		{numContainers: 3, error: nil},
		{numContainers: 2, error: fmt.Errorf("unable to get status")},
		{numContainers: 0, error: nil},
	}
	for i, c := range cases {
		podID, status := getTestPodIDAndStatus(c.numContainers)
		cache.Set(podID, status, c.error, time.Time{})
		// Read back the status and error stored in cache and make sure they
		// match the original ones.
		actualStatus, actualErr := cache.Get(tCtx, podID)
		assert.Equal(t, status, actualStatus, "test[%d]", i)
		assert.Equal(t, c.error, actualErr, "test[%d]", i)
	}
}

func TestCacheGetPodDoesNotExist(t *testing.T) {
	tCtx := ktesting.Init(t)
	cache := NewCache()
	podID, status := getTestPodIDAndStatus(0)
	// If the pod does not exist in cache, cache should return an status
	// object with id filled.
	actualStatus, actualErr := cache.Get(tCtx, podID)
	assert.Equal(t, status, actualStatus)
	assert.NoError(t, actualErr)
}

func TestDelete(t *testing.T) {
	tCtx := ktesting.Init(t)
	cache := &cache{pods: map[types.UID]*data{}}
	// Write a new pod status into the cache.
	podID, status := getTestPodIDAndStatus(3)
	cache.Set(podID, status, nil, time.Time{})
	actualStatus, actualErr := cache.Get(tCtx, podID)
	assert.Equal(t, status, actualStatus)
	assert.NoError(t, actualErr)
	// Delete the pod from cache, and verify that we get an empty status.
	cache.Delete(podID)
	expectedStatus := &PodStatus{ID: podID}
	actualStatus, actualErr = cache.Get(tCtx, podID)
	assert.Equal(t, expectedStatus, actualStatus)
	assert.NoError(t, actualErr)
}

func verifyNotification(t *testing.T, ch chan *data, expectNotification bool) {
	if expectNotification {
		assert.NotEmpty(t, ch, "Did not receive notification")
	} else {
		assert.Empty(t, ch, "Should not have triggered the notification")
	}
	// Drain the channel.
	for i := 0; i < len(ch); i++ {
		<-ch
	}
}

func TestRegisterNotification(t *testing.T) {
	cache := newTestCache()
	cacheTime := time.Now()
	cache.UpdateTime(cacheTime)

	podID, status := getTestPodIDAndStatus(1)
	ch := cache.subscribe(podID, cacheTime.Add(time.Second))
	verifyNotification(t, ch, false)
	cache.Set(podID, status, nil, cacheTime.Add(time.Second))
	// The Set operation should've triggered the notification.
	verifyNotification(t, ch, true)

	podID, _ = getTestPodIDAndStatus(1)

	ch = cache.subscribe(podID, cacheTime.Add(time.Second))
	verifyNotification(t, ch, false)
	cache.UpdateTime(cacheTime.Add(time.Second * 2))
	// The advance of cache timestamp should've triggered the notification.
	verifyNotification(t, ch, true)
}

func TestGetNewerThan(t *testing.T) {
	podID := types.UID("test-pod")
	status := &PodStatus{ID: podID}

	cases := []struct {
		name      string
		podExists bool

		action func(*cache, time.Time)
	}{
		{
			name:      "UnblockBySet",
			podExists: true,
			action:    func(c *cache, timestamp time.Time) { c.Set(podID, status, nil, timestamp) },
		},
		{
			name:      "UnblockBySetObservedTime",
			podExists: true,
			action:    func(c *cache, timestamp time.Time) { c.SetObservedTime(podID, timestamp) },
		},
		{
			name:      "UnblockByUpdateTimeExists",
			podExists: true,
			action:    func(c *cache, timestamp time.Time) { c.UpdateTime(timestamp) },
		},
		{
			name:      "Missing:UnblockBySet",
			podExists: false,
			action:    func(c *cache, timestamp time.Time) { c.Set(podID, status, nil, timestamp) },
		},
		{
			name:      "Missing:UnblockByUpdateTime",
			podExists: false,
			action:    func(c *cache, timestamp time.Time) { c.UpdateTime(timestamp) },
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				tCtx := ktesting.Init(t)
				initial := time.Now()
				minTime := initial.Add(10 * time.Second)

				c := newTestCache()
				c.UpdateTime(initial)

				if tc.podExists {
					c.Set(podID, status, nil, initial)
					c.SetObservedTime(podID, initial)
				}

				// First call to GetNewerThan - should block initially.
				resCh := make(chan *PodStatus, 1)
				go func() {
					s, err := c.GetNewerThan(tCtx, podID, minTime)
					assert.NoError(t, err)
					resCh <- s
				}()

				requireBlocked(t, resCh, "Initial")

				// Should still be blocked if the action is before minTime.
				tc.action(c, minTime.Add(-time.Second))
				requireBlocked(t, resCh, "Before minTime")

				// Should be unblocked if the action is after minTime.
				tc.action(c, minTime.Add(time.Second))
				r := requireUnblocked(t, resCh, "After minTime")
				assert.Equal(t, podID, r.ID)

				// Verify a subsequent call returns immediately.
				resCh2 := make(chan *PodStatus, 1)
				go func() {
					s, err := c.GetNewerThan(tCtx, podID, minTime)
					assert.NoError(t, err)
					resCh2 <- s
				}()
				r = requireUnblocked(t, resCh2, "Already unblocked")
				assert.Equal(t, podID, r.ID)
			})
		})
	}
}

func TestGetNewerThanCancellation(t *testing.T) {
	for _, tc := range []struct {
		name            string
		deadline        bool
		otherSubscriber bool
	}{
		{name: "cancel last subscriber"},
		{name: "cancel one subscriber", otherSubscriber: true},
		{name: "deadline", deadline: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				c := newTestCache()
				podID := types.UID("test-pod")
				minTime := time.Now()
				defer c.UpdateTime(minTime.Add(time.Hour))
				ctx, cancel := context.WithCancel(context.Background())
				wantErr := context.Canceled
				if tc.deadline {
					cancel()
					ctx, cancel = context.WithTimeout(context.Background(), time.Second)
					wantErr = context.DeadlineExceeded
				}
				defer cancel()

				var other chan *data
				if tc.otherSubscriber {
					other = c.subscribe(podID, minTime)
				}
				type cacheResult struct {
					status *PodStatus
					err    error
				}
				result := make(chan cacheResult, 1)
				go func() {
					status, err := c.GetNewerThan(ctx, podID, minTime)
					result <- cacheResult{status: status, err: err}
				}()
				requireBlocked(t, result, "Waiting for fresh status")
				if tc.deadline {
					time.Sleep(time.Second)
				} else {
					cancel()
				}
				got := requireUnblocked(t, result, "Cancelled cache wait")
				assert.Nil(t, got.status)
				assert.ErrorIs(t, got.err, wantErr)
				if tc.otherSubscriber {
					assert.Len(t, c.subscribers[podID], 1, "cancellation must remove only its own subscription")
					c.UpdateTime(minTime.Add(time.Second))
					assert.Equal(t, podID, requireUnblocked(t, other, "Remaining subscriber").status.ID)
				}
				assert.Empty(t, c.subscribers)
			})
		})
	}
}

func TestGetNewerThanAlreadyCancelled(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	c := newTestCache()
	minTime := time.Now()
	c.UpdateTime(minTime.Add(time.Second))
	status, err := c.GetNewerThan(ctx, types.UID("test-pod"), minTime)
	assert.Nil(t, status)
	assert.ErrorIs(t, err, context.Canceled)
	assert.Empty(t, c.subscribers)
}

func requireBlocked[T any](t *testing.T, ch <-chan T, msg string) {
	t.Helper()
	synctest.Wait()
	select {
	case r := <-ch:
		t.Fatalf("%s: receive should have blocked, but got: %v", msg, r)
	default:
		// OK.
	}
}

func requireUnblocked[T any](t *testing.T, ch <-chan T, msg string) (received T) {
	t.Helper()
	synctest.Wait()
	select {
	case r := <-ch:
		return r
	default:
		t.Fatalf("%s: receive should not have been blocked", msg)
		return
	}
}
