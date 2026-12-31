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

package progress

import (
	"context"
	"sync/atomic"
	"testing"
	"time"

	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/apiserver/pkg/storage"
	etcdfeature "k8s.io/apiserver/pkg/storage/feature"

	"k8s.io/klog/v2"
	"k8s.io/klog/v2/ktesting"
	"k8s.io/utils/clock"
	testingclock "k8s.io/utils/clock/testing"
)

var (
	pollPeriod      = time.Millisecond
	minimalNoChange = 20 * time.Millisecond
	pollTimeout     = 5 * time.Second
)

type fakeFeatureSupportChecker struct {
	etcdfeature.FeatureSupportChecker
	supported atomic.Bool
}

func (f *fakeFeatureSupportChecker) Supports(feature storage.Feature) bool {
	if feature == storage.RequestWatchProgress {
		return f.supported.Load()
	}
	return false
}

func TestConditionalProgressRequester(t *testing.T) {
	origChecker := etcdfeature.DefaultFeatureSupportChecker
	checker := &fakeFeatureSupportChecker{}
	checker.supported.Store(true)
	etcdfeature.DefaultFeatureSupportChecker = checker
	t.Cleanup(func() {
		etcdfeature.DefaultFeatureSupportChecker = origChecker
	})

	_, ctx := ktesting.NewTestContext(t)
	logger := klog.FromContext(ctx)

	clock := testingclock.NewFakeClock(time.Now())
	pr := newTestConditionalProgressRequester(clock)
	stopCh := make(chan struct{})
	go pr.Run(stopCh)
	var wantRequestsSent int32
	var requestsSent int32

	logger.Info("Wait for ticker to be created")
	for !clock.HasWaiters() {
		time.Sleep(pollPeriod)
	}

	logger.Info("No progress requests if no-one is waiting")
	clock.Step(progressRequestPeriod * 2)

	if err := pollConditionNoChange(pollPeriod, minimalNoChange, pollTimeout, func() bool {
		requestsSent = pr.progressRequestsSentCount.Load()
		return requestsSent == wantRequestsSent
	}); err != nil {
		t.Fatalf("Failed to wait progress requests, err: %s, want: %d , got %d", err, wantRequestsSent, requestsSent)
	}

	logger.Info("Adding waiters allows progress request to be sent")
	pr.Add()
	wantRequestsSent++
	if err := pollConditionNoChange(pollPeriod, minimalNoChange, pollTimeout, func() bool {
		requestsSent = pr.progressRequestsSentCount.Load()
		return requestsSent == wantRequestsSent
	}); err != nil {
		t.Fatalf("Failed to wait progress requests, err: %s, want: %d , got %d", err, wantRequestsSent, requestsSent)
	}

	logger.Info("No progress requests when RequestWatchProgress is not supported")
	checker.supported.Store(false)
	clock.Step(progressRequestPeriod * 2)
	if err := pollConditionNoChange(pollPeriod, minimalNoChange, pollTimeout, func() bool {
		requestsSent = pr.progressRequestsSentCount.Load()
		return requestsSent == wantRequestsSent
	}); err != nil {
		t.Fatalf("Failed to wait progress requests, err: %s, want: %d , got %d", err, wantRequestsSent, requestsSent)
	}
	checker.supported.Store(true)

	logger.Info("Periodically request progress to be sent every period")
	for wantRequestsSent < 10 {
		clock.Step(progressRequestPeriod)
		wantRequestsSent++

		if err := pollConditionNoChange(pollPeriod, minimalNoChange, pollTimeout, func() bool {
			requestsSent = pr.progressRequestsSentCount.Load()
			return requestsSent == wantRequestsSent
		}); err != nil {
			t.Fatalf("Failed to wait progress requests, err: %s, want: %d , got %d", err, wantRequestsSent, requestsSent)
		}
	}
	pr.Remove()

	logger.Info("No progress requests if no-one is waiting")
	clock.Step(progressRequestPeriod * 2)
	if err := pollConditionNoChange(pollPeriod, minimalNoChange, pollTimeout, func() bool {
		requestsSent = pr.progressRequestsSentCount.Load()
		return requestsSent == wantRequestsSent
	}); err != nil {
		t.Fatalf("Failed to wait progress requests, err: %s, want: %d , got %d", err, wantRequestsSent, requestsSent)
	}

	logger.Info("No progress after stopping")
	close(stopCh)
	if err := pollConditionNoChange(pollPeriod, minimalNoChange, pollTimeout, func() bool {
		requestsSent = pr.progressRequestsSentCount.Load()
		return requestsSent == wantRequestsSent
	}); err != nil {
		t.Fatalf("Failed to wait progress requests, err: %s, want: %d , got %d", err, wantRequestsSent, requestsSent)
	}
	pr.Add()
	clock.Step(progressRequestPeriod * 2)
	if err := pollConditionNoChange(pollPeriod, minimalNoChange, pollTimeout, func() bool {
		requestsSent = pr.progressRequestsSentCount.Load()
		return requestsSent == wantRequestsSent
	}); err != nil {
		t.Fatalf("Failed to wait progress requests, err: %s, want: %d , got %d", err, wantRequestsSent, requestsSent)
	}
}

func setupTestRequestWatchProgress(t *testing.T) {
	t.Helper()
	origChecker := etcdfeature.DefaultFeatureSupportChecker
	checker := &fakeFeatureSupportChecker{}
	checker.supported.Store(true)
	etcdfeature.DefaultFeatureSupportChecker = checker
	t.Cleanup(func() {
		etcdfeature.DefaultFeatureSupportChecker = origChecker
	})
}

func assertRequestsSent(t *testing.T, pr *testConditionalProgressRequester, want int32) {
	t.Helper()
	var got int32
	if err := pollConditionNoChange(pollPeriod, minimalNoChange, pollTimeout, func() bool {
		got = pr.progressRequestsSentCount.Load()
		return got == want
	}); err != nil {
		t.Fatalf("Failed to wait progress requests, err: %s, want: %d, got: %d", err, want, got)
	}
}

func TestConditionalProgressRequesterImmediateOnTransition(t *testing.T) {
	setupTestRequestWatchProgress(t)

	fakeClock := testingclock.NewFakeClock(time.Now())
	pr := newTestConditionalProgressRequester(fakeClock)
	stopCh := make(chan struct{})
	defer close(stopCh)
	go pr.Run(stopCh)

	for !fakeClock.HasWaiters() {
		time.Sleep(pollPeriod)
	}

	// First waiter within < progressRequestPeriod of startup triggers immediately.
	pr.Add()
	var want int32 = 1
	assertRequestsSent(t, pr, want)
	pr.Remove()

	// Sequential Remove() -> Add() within < progressRequestPeriod triggers immediately each time.
	for range 5 {
		fakeClock.Step(10 * time.Millisecond)
		pr.Add()
		want++
		assertRequestsSent(t, pr, want)
		pr.Remove()
	}

	// An immediate 0 -> 1 transition resets the periodic timer from that request.
	fakeClock.Step(10 * time.Millisecond)
	pr.Add()
	want++
	assertRequestsSent(t, pr, want)

	// Concurrent waiter (1 -> 2 -> 1) does not trigger another immediate request.
	pr.Add()
	assertRequestsSent(t, pr, want)
	pr.Remove()

	// 90ms after the immediate request, the 100ms period has not elapsed yet.
	fakeClock.Step(progressRequestPeriod - 10*time.Millisecond)
	assertRequestsSent(t, pr, want)

	// At 100ms after the immediate request, the periodic retry fires.
	fakeClock.Step(10 * time.Millisecond)
	want++
	assertRequestsSent(t, pr, want)

	pr.Remove()
	fakeClock.Step(progressRequestPeriod * 2)
	assertRequestsSent(t, pr, want)
}

func TestConditionalProgressRequesterInFlightTransition(t *testing.T) {
	setupTestRequestWatchProgress(t)

	fakeClock := testingclock.NewFakeClock(time.Now())
	inFlightStarted := make(chan struct{})
	releaseInFlight := make(chan struct{})
	var calls atomic.Int32
	pr := NewConditionalProgressRequester(func(ctx context.Context) error {
		if calls.Add(1) == 1 {
			close(inFlightStarted)
			<-releaseInFlight
		}
		return nil
	}, fakeClock, nil)

	stopCh := make(chan struct{})
	defer close(stopCh)
	go pr.Run(stopCh)

	for !fakeClock.HasWaiters() {
		time.Sleep(pollPeriod)
	}

	pr.Add()
	<-inFlightStarted

	// While request #1 is in flight, waiter 1 finishes and waiter 2 arrives.
	pr.Remove()
	pr.Add()
	close(releaseInFlight)

	if err := wait.PollUntilContextTimeout(context.Background(), pollPeriod, pollTimeout, true, func(ctx context.Context) (bool, error) {
		return calls.Load() == 2, nil
	}); err != nil {
		t.Fatalf("expected follow-up request immediately after in-flight transition, got %d calls: %v", calls.Load(), err)
	}
	pr.Remove()
}

func newTestConditionalProgressRequester(clock clock.WithTicker) *testConditionalProgressRequester {
	pr := &testConditionalProgressRequester{}
	pr.ConditionalProgressRequester = NewConditionalProgressRequester(pr.RequestWatchProgress, clock, nil)
	return pr
}

type testConditionalProgressRequester struct {
	*ConditionalProgressRequester
	progressRequestsSentCount atomic.Int32
}

func (pr *testConditionalProgressRequester) RequestWatchProgress(ctx context.Context) error {
	pr.progressRequestsSentCount.Add(1)
	return nil
}

func pollConditionNoChange(interval, stable, timeout time.Duration, condition func() bool) error {
	passCounter := 0
	requiredNumberOfPasses := int(stable/interval) + 1
	return wait.Poll(interval, timeout, func() (done bool, err error) {
		if condition() {
			passCounter++
		} else {
			passCounter = 0
		}
		return passCounter >= requiredNumberOfPasses, nil
	})
}
