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

package cacher

import (
	"context"
	"testing"
	"time"

	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/client-go/tools/cache"
	testingclock "k8s.io/utils/clock/testing"
)

// TestIdleShrinkerRun drives the timer loop through a fake clock. The ring
// has already grown and then gone quiet; one tick past the freshness window
// must shrink it, and closing stopCh must return.
func TestIdleShrinkerRun(t *testing.T) {
	const eventFreshDuration = 10 * time.Second

	store := newTestWatchCache(8, eventFreshDuration, &cache.Indexers{})
	defer store.Stop()
	store.history.lowerBoundCapacity = 2
	loadEventWithDuration(store, 2, time.Second)

	fakeClock, ok := store.config.clock.(*testingclock.FakeClock)
	if !ok {
		t.Fatalf("expected a fake clock, got %T", store.config.clock)
	}

	shrinker := newIdleShrinker(store.watchCache, fakeClock, eventFreshDuration)
	stopCh := make(chan struct{})
	done := make(chan struct{})
	go func() {
		defer close(done)
		shrinker.Run(stopCh)
	}()

	if err := wait.PollUntilContextTimeout(context.Background(), time.Millisecond, wait.ForeverTestTimeout, true, func(context.Context) (bool, error) {
		return fakeClock.HasWaiters(), nil
	}); err != nil {
		t.Fatalf("idle shrinker never registered its timer: %v", err)
	}

	// Past the freshness window and the maximum jitter (period * 1.25).
	fakeClock.Step(eventFreshDuration*2 + time.Second)

	if err := wait.PollUntilContextTimeout(context.Background(), time.Millisecond, wait.ForeverTestTimeout, true, func(context.Context) (bool, error) {
		store.RLock()
		defer store.RUnlock()
		return store.history.capacity < 8, nil
	}); err != nil {
		t.Fatalf("idle shrinker did not shrink the ring: %v", err)
	}

	store.RLock()
	gotCapacity := store.history.capacity
	store.RUnlock()
	if gotCapacity != 4 {
		t.Errorf("expected capacity 4 after one idle tick, got %d", gotCapacity)
	}

	close(stopCh)
	select {
	case <-done:
	case <-time.After(wait.ForeverTestTimeout):
		t.Fatal("idleShrinker.Run did not return after stopCh was closed")
	}
}

// TestIdleShrinkerRunDoesNotShrinkFreshHistory uses a tick shorter than the
// freshness window. wait.Jitter only lengthens the interval, so a step that
// fires exactly one tick can still land while every event is fresh.
func TestIdleShrinkerRunDoesNotShrinkFreshHistory(t *testing.T) {
	const (
		eventFreshDuration = 60 * time.Second
		shrinkerPeriod     = 10 * time.Second
	)

	store := newTestWatchCache(8, eventFreshDuration, &cache.Indexers{})
	defer store.Stop()
	store.history.lowerBoundCapacity = 2
	loadEventWithDuration(store, 2, time.Second)

	fakeClock, ok := store.config.clock.(*testingclock.FakeClock)
	if !ok {
		t.Fatalf("expected a fake clock, got %T", store.config.clock)
	}

	shrinker := newIdleShrinker(store.watchCache, fakeClock, shrinkerPeriod)
	stopCh := make(chan struct{})
	defer close(stopCh)
	go shrinker.Run(stopCh)

	if err := wait.PollUntilContextTimeout(context.Background(), time.Millisecond, wait.ForeverTestTimeout, true, func(context.Context) (bool, error) {
		return fakeClock.HasWaiters(), nil
	}); err != nil {
		t.Fatalf("idle shrinker never registered its timer: %v", err)
	}

	// Maximum timer delay is 12.5s, so 15s fires once. Events are still
	// inside the 60s freshness window when that tick runs.
	fakeClock.Step(15 * time.Second)

	if err := wait.PollUntilContextTimeout(context.Background(), time.Millisecond, wait.ForeverTestTimeout, true, func(context.Context) (bool, error) {
		return fakeClock.HasWaiters(), nil
	}); err != nil {
		t.Fatalf("idle shrinker did not rearm its timer: %v", err)
	}

	store.RLock()
	defer store.RUnlock()
	if store.history.capacity != 8 {
		t.Errorf("expected capacity to stay 8 while events are fresh, got %d", store.history.capacity)
	}
}
