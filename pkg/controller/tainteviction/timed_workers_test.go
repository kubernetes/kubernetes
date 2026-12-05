/*
Copyright 2017 The Kubernetes Authors.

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

package tainteviction

import (
	"context"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"k8s.io/klog/v2/ktesting"
	testingclock "k8s.io/utils/clock/testing"
)

func TestExecute(t *testing.T) {
	_, ctx := ktesting.NewTestContext(t)
	testVal := int32(0)
	wg := sync.WaitGroup{}
	wg.Add(5)
	queue := CreateWorkerQueue(func(ctx context.Context, fireAt time.Time, args *WorkArgs) error {
		atomic.AddInt32(&testVal, 1)
		wg.Done()
		return nil
	})
	now := time.Now()
	queue.AddWork(ctx, NewWorkArgs("1", "1"), now, now)
	queue.AddWork(ctx, NewWorkArgs("2", "2"), now, now)
	queue.AddWork(ctx, NewWorkArgs("3", "3"), now, now)
	queue.AddWork(ctx, NewWorkArgs("4", "4"), now, now)
	queue.AddWork(ctx, NewWorkArgs("5", "5"), now, now)
	wg.Wait()
	lastVal := atomic.LoadInt32(&testVal)
	if lastVal != 5 {
		t.Errorf("Expected testVal = 5, got %v", lastVal)
	}
}

func TestExecuteDelayed(t *testing.T) {
	_, ctx := ktesting.NewTestContext(t)
	testVal := int32(0)
	wg := sync.WaitGroup{}
	wg.Add(5)
	queue := CreateWorkerQueue(func(ctx context.Context, fireAt time.Time, args *WorkArgs) error {
		atomic.AddInt32(&testVal, 1)
		wg.Done()
		return nil
	})
	now := time.Now()
	then := now.Add(10 * time.Second)
	fakeClock := testingclock.NewFakeClock(now)
	queue.clock = fakeClock
	queue.AddWork(ctx, NewWorkArgs("1", "1"), now, then)
	queue.AddWork(ctx, NewWorkArgs("2", "2"), now, then)
	queue.AddWork(ctx, NewWorkArgs("3", "3"), now, then)
	queue.AddWork(ctx, NewWorkArgs("4", "4"), now, then)
	queue.AddWork(ctx, NewWorkArgs("5", "5"), now, then)
	queue.AddWork(ctx, NewWorkArgs("1", "1"), now, then)
	queue.AddWork(ctx, NewWorkArgs("2", "2"), now, then)
	queue.AddWork(ctx, NewWorkArgs("3", "3"), now, then)
	queue.AddWork(ctx, NewWorkArgs("4", "4"), now, then)
	queue.AddWork(ctx, NewWorkArgs("5", "5"), now, then)
	fakeClock.Step(11 * time.Second)
	wg.Wait()
	lastVal := atomic.LoadInt32(&testVal)
	if lastVal != 5 {
		t.Errorf("Expected testVal = 5, got %v", lastVal)
	}
}

func TestCancel(t *testing.T) {
	logger, ctx := ktesting.NewTestContext(t)
	testVal := int32(0)
	wg := sync.WaitGroup{}
	wg.Add(3)
	queue := CreateWorkerQueue(func(ctx context.Context, fireAt time.Time, args *WorkArgs) error {
		atomic.AddInt32(&testVal, 1)
		wg.Done()
		return nil
	})
	now := time.Now()
	then := now.Add(10 * time.Second)
	fakeClock := testingclock.NewFakeClock(now)
	queue.clock = fakeClock
	queue.AddWork(ctx, NewWorkArgs("1", "1"), now, then)
	queue.AddWork(ctx, NewWorkArgs("2", "2"), now, then)
	queue.AddWork(ctx, NewWorkArgs("3", "3"), now, then)
	queue.AddWork(ctx, NewWorkArgs("4", "4"), now, then)
	queue.AddWork(ctx, NewWorkArgs("5", "5"), now, then)
	queue.AddWork(ctx, NewWorkArgs("1", "1"), now, then)
	queue.AddWork(ctx, NewWorkArgs("2", "2"), now, then)
	queue.AddWork(ctx, NewWorkArgs("3", "3"), now, then)
	queue.AddWork(ctx, NewWorkArgs("4", "4"), now, then)
	queue.AddWork(ctx, NewWorkArgs("5", "5"), now, then)
	queue.CancelWork(logger, NewWorkArgs("2", "2").KeyFromWorkArgs())
	queue.CancelWork(logger, NewWorkArgs("4", "4").KeyFromWorkArgs())
	fakeClock.Step(11 * time.Second)
	wg.Wait()
	lastVal := atomic.LoadInt32(&testVal)
	if lastVal != 3 {
		t.Errorf("Expected testVal = 3, got %v", lastVal)
	}
}

// TestRescheduleAfterCompletion is a regression test for the scenario where a node
// is tainted (pod evicted), untainted (pod recreated), and then tainted again.
// The second eviction must be scheduled even though the same key was used before.
// Previously, getWrappedWorkerFunc set workers[key] = nil on success, which caused
// AddWork to silently skip subsequent scheduling for the same key.
func TestRescheduleAfterCompletion(t *testing.T) {
	_, ctx := ktesting.NewTestContext(t)

	var execCount atomic.Int32
	firstDone := make(chan struct{})
	secondDone := make(chan struct{})

	queue := CreateWorkerQueue(func(ctx context.Context, fireAt time.Time, args *WorkArgs) error {
		switch execCount.Add(1) {
		case 1:
			close(firstDone)
		case 2:
			close(secondDone)
		}
		return nil
	})

	now := time.Now()
	delay := 10 * time.Second
	fakeClock := testingclock.NewFakeClock(now)
	queue.clock = fakeClock

	args := NewWorkArgs("pod", "ns")
	key := args.KeyFromWorkArgs()

	// First taint: toleration window expires, pod is evicted.
	queue.AddWork(ctx, args, now, now.Add(delay))
	fakeClock.Step(delay + time.Second)
	<-firstDone

	// Wait for the queue entry to be fully cleaned up (key removed from workers map).
	// For delayed work, GetWorkerUnsafe returns non-nil while work is pending or
	// in-flight, and nil once the goroutine has completed and removed the key.
	timeout := time.After(5 * time.Second)
	for queue.GetWorkerUnsafe(key) != nil {
		select {
		case <-timeout:
			t.Fatal("timed out waiting for first work item to be cleaned up")
		default:
			time.Sleep(time.Millisecond)
		}
	}

	// Re-taint: same key must be accepted for a new eviction (pod was recreated).
	now2 := now.Add(20 * time.Second)
	queue.AddWork(ctx, args, now2, now2.Add(delay))
	fakeClock.Step(delay + time.Second)

	select {
	case <-secondDone:
	case <-time.After(5 * time.Second):
		t.Fatal("second eviction was never executed; AddWork was incorrectly skipped after the first completion")
	}

	if got := execCount.Load(); got != 2 {
		t.Errorf("expected work to be executed 2 times, got %d", got)
	}
}

func TestCancelAndRead(t *testing.T) {
	logger, ctx := ktesting.NewTestContext(t)
	testVal := int32(0)
	wg := sync.WaitGroup{}
	wg.Add(4)
	queue := CreateWorkerQueue(func(ctx context.Context, fireAt time.Time, args *WorkArgs) error {
		atomic.AddInt32(&testVal, 1)
		wg.Done()
		return nil
	})
	now := time.Now()
	then := now.Add(10 * time.Second)
	fakeClock := testingclock.NewFakeClock(now)
	queue.clock = fakeClock
	queue.AddWork(ctx, NewWorkArgs("1", "1"), now, then)
	queue.AddWork(ctx, NewWorkArgs("2", "2"), now, then)
	queue.AddWork(ctx, NewWorkArgs("3", "3"), now, then)
	queue.AddWork(ctx, NewWorkArgs("4", "4"), now, then)
	queue.AddWork(ctx, NewWorkArgs("5", "5"), now, then)
	queue.AddWork(ctx, NewWorkArgs("1", "1"), now, then)
	queue.AddWork(ctx, NewWorkArgs("2", "2"), now, then)
	queue.AddWork(ctx, NewWorkArgs("3", "3"), now, then)
	queue.AddWork(ctx, NewWorkArgs("4", "4"), now, then)
	queue.AddWork(ctx, NewWorkArgs("5", "5"), now, then)
	queue.CancelWork(logger, NewWorkArgs("2", "2").KeyFromWorkArgs())
	queue.CancelWork(logger, NewWorkArgs("4", "4").KeyFromWorkArgs())
	queue.AddWork(ctx, NewWorkArgs("2", "2"), now, then)
	fakeClock.Step(11 * time.Second)
	wg.Wait()
	lastVal := atomic.LoadInt32(&testVal)
	if lastVal != 4 {
		t.Errorf("Expected testVal = 4, got %v", lastVal)
	}
}
