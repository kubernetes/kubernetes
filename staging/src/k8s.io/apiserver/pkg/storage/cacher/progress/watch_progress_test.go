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
	"testing/synctest"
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

func enableProgressRequests(t *testing.T) *fakeFeatureSupportChecker {
	t.Helper()
	origChecker := etcdfeature.DefaultFeatureSupportChecker
	checker := &fakeFeatureSupportChecker{}
	checker.supported.Store(true)
	etcdfeature.DefaultFeatureSupportChecker = checker
	t.Cleanup(func() {
		etcdfeature.DefaultFeatureSupportChecker = origChecker
	})

	return checker
}

func TestConditionalProgressRequesterNewWaiters(t *testing.T) {
	enableProgressRequests(t)
	synctest.Test(t, func(t *testing.T) {
		pr := newTestConditionalProgressRequester(clock.RealClock{})
		go pr.Run(t.Context().Done())

		checkRequests := func(want int32) {
			t.Helper()
			synctest.Wait()
			if got := pr.progressRequestsSentCount.Load(); got != want {
				t.Fatalf("sent %d progress requests, want %d", got, want)
			}
		}

		time.Sleep(2 * progressRequestPeriod)
		pr.Add()
		checkRequests(1)
		pr.Remove()

		// An unrelated write can make the next consistent GET wait for
		// a newer revision well before the previous retry is due.
		time.Sleep(time.Millisecond)
		pr.Add()
		checkRequests(2)
		pr.Add()
		pr.Remove()
		time.Sleep(progressRequestPeriod - time.Millisecond)
		checkRequests(2)
		time.Sleep(time.Millisecond)
		checkRequests(3)
		pr.Remove()
		time.Sleep(progressRequestPeriod)
		checkRequests(3)
	})
}

func TestConditionalProgressRequesterCoalescesRetry(t *testing.T) {
	enableProgressRequests(t)
	synctest.Test(t, func(t *testing.T) {
		// Hold the first request until both its retry and a new waiter are ready.
		release := make(chan struct{})
		requests := 0
		pr := NewConditionalProgressRequester(func(ctx context.Context) error {
			requests++
			select {
			case <-release:
			case <-ctx.Done():
			}
			return nil
		}, clock.RealClock{}, nil)
		go pr.Run(t.Context().Done())
		pr.Add()
		synctest.Wait()
		pr.Remove()
		pr.Add()
		time.Sleep(progressRequestPeriod)
		close(release)
		synctest.Wait()
		if requests != 2 {
			t.Fatalf("sent %d progress requests, want 2", requests)
		}
		pr.Remove()
	})
}

func TestConditionalProgressRequester(t *testing.T) {
	checker := enableProgressRequests(t)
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
