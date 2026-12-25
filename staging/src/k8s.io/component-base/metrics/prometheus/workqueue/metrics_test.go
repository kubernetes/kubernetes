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

package workqueue

import (
	"context"
	"strings"
	"testing"
	"time"

	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/client-go/util/workqueue"
	"k8s.io/component-base/metrics/legacyregistry"
	"k8s.io/component-base/metrics/testutil"
	"k8s.io/ktesting"
	clocktesting "k8s.io/utils/clock/testing"
)

func resetWorkqueueMetrics() {
	for _, m := range metrics {
		if r, ok := m.(interface{ Reset() }); ok {
			r.Reset()
		}
	}
}

func waitForMetrics(ctx context.Context, t *testing.T, expected string, metricNames ...string) {
	t.Helper()
	var lastErr error
	err := wait.PollUntilContextTimeout(ctx, time.Millisecond, 5*time.Second, true, func(ctx context.Context) (bool, error) {
		lastErr = testutil.GatherAndCompare(legacyregistry.DefaultGatherer, strings.NewReader(expected), metricNames...)
		return lastErr == nil, nil
	})
	if err != nil {
		t.Fatalf("timed out waiting for expected metrics (%v): %v", err, lastErr)
	}
}

func waitForClockWaiters(ctx context.Context, t *testing.T, clk *clocktesting.FakeClock, count int) {
	t.Helper()
	err := wait.PollUntilContextTimeout(ctx, time.Millisecond, 5*time.Second, true, func(ctx context.Context) (bool, error) {
		return clk.Waiters() >= count, nil
	})
	if err != nil {
		t.Fatalf("timed out waiting for %d clock waiters (got %d): %v", count, clk.Waiters(), err)
	}
}

func TestWorkqueueQueueLifecycleMetrics(t *testing.T) {
	resetWorkqueueMetrics()
	t.Cleanup(resetWorkqueueMetrics)

	fakeClock := clocktesting.NewFakeClock(time.Unix(0, 0))
	q := workqueue.NewTypedWithConfig(workqueue.TypedQueueConfig[string]{
		Name:  "lifecycle-queue",
		Clock: fakeClock,
	})
	t.Cleanup(q.ShutDown)

	// Adding an item increments depth and adds_total; duplicate dirty adds are deduplicated.
	q.Add("item-1")
	q.Add("item-1")

	wantAdded := `
		# HELP workqueue_adds_total [BETA] Total number of adds handled by workqueue
		# TYPE workqueue_adds_total counter
		workqueue_adds_total{name="lifecycle-queue"} 1
		# HELP workqueue_depth [BETA] Current depth of workqueue
		# TYPE workqueue_depth gauge
		workqueue_depth{name="lifecycle-queue"} 1
	`
	if err := testutil.GatherAndCompare(legacyregistry.DefaultGatherer, strings.NewReader(wantAdded), "workqueue_adds_total", "workqueue_depth"); err != nil {
		t.Fatal(err)
	}

	// Advance clock before Get so queue_duration_seconds observes 50µs.
	fakeClock.Step(50 * time.Microsecond)
	item, shutdown := q.Get()
	if shutdown || item != "item-1" {
		t.Fatalf("expected item-1 (shutdown=false), got %q (shutdown=%v)", item, shutdown)
	}

	wantAfterGet := `
		# HELP workqueue_depth [BETA] Current depth of workqueue
		# TYPE workqueue_depth gauge
		workqueue_depth{name="lifecycle-queue"} 0
		# HELP workqueue_queue_duration_seconds [BETA] How long in seconds an item stays in workqueue before being requested.
		# TYPE workqueue_queue_duration_seconds histogram
		workqueue_queue_duration_seconds_bucket{name="lifecycle-queue",le="1e-08"} 0
		workqueue_queue_duration_seconds_bucket{name="lifecycle-queue",le="1e-07"} 0
		workqueue_queue_duration_seconds_bucket{name="lifecycle-queue",le="1e-06"} 0
		workqueue_queue_duration_seconds_bucket{name="lifecycle-queue",le="9.999999999999999e-06"} 0
		workqueue_queue_duration_seconds_bucket{name="lifecycle-queue",le="9.999999999999999e-05"} 1
		workqueue_queue_duration_seconds_bucket{name="lifecycle-queue",le="0.001"} 1
		workqueue_queue_duration_seconds_bucket{name="lifecycle-queue",le="0.01"} 1
		workqueue_queue_duration_seconds_bucket{name="lifecycle-queue",le="0.1"} 1
		workqueue_queue_duration_seconds_bucket{name="lifecycle-queue",le="1"} 1
		workqueue_queue_duration_seconds_bucket{name="lifecycle-queue",le="10"} 1
		workqueue_queue_duration_seconds_bucket{name="lifecycle-queue",le="+Inf"} 1
		workqueue_queue_duration_seconds_sum{name="lifecycle-queue"} 5e-05
		workqueue_queue_duration_seconds_count{name="lifecycle-queue"} 1
	`
	if err := testutil.GatherAndCompare(legacyregistry.DefaultGatherer, strings.NewReader(wantAfterGet), "workqueue_depth", "workqueue_queue_duration_seconds"); err != nil {
		t.Fatal(err)
	}

	// Re-adding while processing increments adds_total and depth, and deduplicates repeat adds.
	q.Add(item)
	q.Add(item)
	wantReadded := `
		# HELP workqueue_adds_total [BETA] Total number of adds handled by workqueue
		# TYPE workqueue_adds_total counter
		workqueue_adds_total{name="lifecycle-queue"} 2
		# HELP workqueue_depth [BETA] Current depth of workqueue
		# TYPE workqueue_depth gauge
		workqueue_depth{name="lifecycle-queue"} 1
	`
	if err := testutil.GatherAndCompare(legacyregistry.DefaultGatherer, strings.NewReader(wantReadded), "workqueue_adds_total", "workqueue_depth"); err != nil {
		t.Fatal(err)
	}

	// Advance clock while processing, then complete the item to observe work_duration_seconds.
	fakeClock.Step(5 * time.Millisecond)
	q.Done(item)

	wantAfterDone := `
		# HELP workqueue_depth [BETA] Current depth of workqueue
		# TYPE workqueue_depth gauge
		workqueue_depth{name="lifecycle-queue"} 1
		# HELP workqueue_work_duration_seconds [BETA] How long in seconds processing an item from workqueue takes.
		# TYPE workqueue_work_duration_seconds histogram
		workqueue_work_duration_seconds_bucket{name="lifecycle-queue",le="1e-08"} 0
		workqueue_work_duration_seconds_bucket{name="lifecycle-queue",le="1e-07"} 0
		workqueue_work_duration_seconds_bucket{name="lifecycle-queue",le="1e-06"} 0
		workqueue_work_duration_seconds_bucket{name="lifecycle-queue",le="9.999999999999999e-06"} 0
		workqueue_work_duration_seconds_bucket{name="lifecycle-queue",le="9.999999999999999e-05"} 0
		workqueue_work_duration_seconds_bucket{name="lifecycle-queue",le="0.001"} 0
		workqueue_work_duration_seconds_bucket{name="lifecycle-queue",le="0.01"} 1
		workqueue_work_duration_seconds_bucket{name="lifecycle-queue",le="0.1"} 1
		workqueue_work_duration_seconds_bucket{name="lifecycle-queue",le="1"} 1
		workqueue_work_duration_seconds_bucket{name="lifecycle-queue",le="10"} 1
		workqueue_work_duration_seconds_bucket{name="lifecycle-queue",le="+Inf"} 1
		workqueue_work_duration_seconds_sum{name="lifecycle-queue"} 0.005
		workqueue_work_duration_seconds_count{name="lifecycle-queue"} 1
	`
	if err := testutil.GatherAndCompare(legacyregistry.DefaultGatherer, strings.NewReader(wantAfterDone), "workqueue_depth", "workqueue_work_duration_seconds"); err != nil {
		t.Fatal(err)
	}

	// Drain the re-queued item so depth returns to 0.
	item, shutdown = q.Get()
	if shutdown || item != "item-1" {
		t.Fatalf("expected re-queued item-1 (shutdown=false), got %q (shutdown=%v)", item, shutdown)
	}
	q.Done(item)
	wantDrained := `
		# HELP workqueue_depth [BETA] Current depth of workqueue
		# TYPE workqueue_depth gauge
		workqueue_depth{name="lifecycle-queue"} 0
	`
	if err := testutil.GatherAndCompare(legacyregistry.DefaultGatherer, strings.NewReader(wantDrained), "workqueue_depth"); err != nil {
		t.Fatal(err)
	}
}

func TestWorkqueueUnfinishedWorkMetrics(t *testing.T) {
	resetWorkqueueMetrics()
	t.Cleanup(resetWorkqueueMetrics)

	ctx := ktesting.Init(t)
	fakeClock := clocktesting.NewFakeClock(time.Unix(0, 0))
	q := workqueue.NewTypedWithConfig(workqueue.TypedQueueConfig[string]{
		Name:  "unfinished-queue",
		Clock: fakeClock,
	})
	t.Cleanup(q.ShutDown)

	waitForClockWaiters(ctx, t, fakeClock, 1)

	// Start two items 1s apart without calling Done yet.
	q.Add("job-1")
	q.Add("job-2")
	item1, _ := q.Get()

	fakeClock.Step(1 * time.Second)
	item2, _ := q.Get()

	// Step by 500ms so updateUnfinishedWorkLoop ticks:
	// job-1 has been running 1.5s, job-2 has been running 0.5s (total 2.0s, longest 1.5s).
	fakeClock.Step(500 * time.Millisecond)

	wantInProgress := `
		# HELP workqueue_longest_running_processor_seconds [BETA] How many seconds has the longest running processor for workqueue been running.
		# TYPE workqueue_longest_running_processor_seconds gauge
		workqueue_longest_running_processor_seconds{name="unfinished-queue"} 1.5
		# HELP workqueue_unfinished_work_seconds [BETA] How many seconds of work has done that is in progress and hasn't been observed by work_duration. Large values indicate stuck threads. One can deduce the number of stuck threads by observing the rate at which this increases.
		# TYPE workqueue_unfinished_work_seconds gauge
		workqueue_unfinished_work_seconds{name="unfinished-queue"} 2
	`
	waitForMetrics(ctx, t, wantInProgress, "workqueue_unfinished_work_seconds", "workqueue_longest_running_processor_seconds")

	// Finish item1 and trigger another tick: only job-2 remains (started at 1s, now 2s -> 1s).
	q.Done(item1)
	fakeClock.Step(500 * time.Millisecond)

	wantAfterItem1 := `
		# HELP workqueue_longest_running_processor_seconds [BETA] How many seconds has the longest running processor for workqueue been running.
		# TYPE workqueue_longest_running_processor_seconds gauge
		workqueue_longest_running_processor_seconds{name="unfinished-queue"} 1
		# HELP workqueue_unfinished_work_seconds [BETA] How many seconds of work has done that is in progress and hasn't been observed by work_duration. Large values indicate stuck threads. One can deduce the number of stuck threads by observing the rate at which this increases.
		# TYPE workqueue_unfinished_work_seconds gauge
		workqueue_unfinished_work_seconds{name="unfinished-queue"} 1
	`
	waitForMetrics(ctx, t, wantAfterItem1, "workqueue_unfinished_work_seconds", "workqueue_longest_running_processor_seconds")

	// Finish item2 and trigger another tick; both gauges should return to 0.
	q.Done(item2)
	fakeClock.Step(500 * time.Millisecond)

	wantFinished := `
		# HELP workqueue_longest_running_processor_seconds [BETA] How many seconds has the longest running processor for workqueue been running.
		# TYPE workqueue_longest_running_processor_seconds gauge
		workqueue_longest_running_processor_seconds{name="unfinished-queue"} 0
		# HELP workqueue_unfinished_work_seconds [BETA] How many seconds of work has done that is in progress and hasn't been observed by work_duration. Large values indicate stuck threads. One can deduce the number of stuck threads by observing the rate at which this increases.
		# TYPE workqueue_unfinished_work_seconds gauge
		workqueue_unfinished_work_seconds{name="unfinished-queue"} 0
	`
	waitForMetrics(ctx, t, wantFinished, "workqueue_unfinished_work_seconds", "workqueue_longest_running_processor_seconds")
}

func TestWorkqueueRetriesMetric(t *testing.T) {
	resetWorkqueueMetrics()
	t.Cleanup(resetWorkqueueMetrics)

	ctx := ktesting.Init(t)
	fakeClock := clocktesting.NewFakeClock(time.Unix(0, 0))
	rlq := workqueue.NewTypedRateLimitingQueueWithConfig(
		workqueue.NewTypedItemExponentialFailureRateLimiter[string](10*time.Millisecond, 1*time.Second),
		workqueue.TypedRateLimitingQueueConfig[string]{
			Name:  "retry-queue",
			Clock: fakeClock,
		},
	)
	t.Cleanup(rlq.ShutDown)

	// Expect two tickers: updateUnfinishedWorkLoop (500ms) and delayingType heartbeat (10s).
	waitForClockWaiters(ctx, t, fakeClock, 2)

	// Trigger a delayed retry via AddRateLimited (delay = 10ms) and wait for the timer to arm.
	rlq.AddRateLimited("item-a")
	waitForClockWaiters(ctx, t, fakeClock, 3)

	wantFirstRetry := `
		# HELP workqueue_retries_total [BETA] Total number of retries handled by workqueue
		# TYPE workqueue_retries_total counter
		workqueue_retries_total{name="retry-queue"} 1
	`
	if err := testutil.GatherAndCompare(legacyregistry.DefaultGatherer, strings.NewReader(wantFirstRetry), "workqueue_retries_total"); err != nil {
		t.Fatal(err)
	}

	// Advancing past the delay should enqueue the item into the underlying queue.
	fakeClock.Step(10 * time.Millisecond)
	wantQueued := `
		# HELP workqueue_adds_total [BETA] Total number of adds handled by workqueue
		# TYPE workqueue_adds_total counter
		workqueue_adds_total{name="retry-queue"} 1
		# HELP workqueue_depth [BETA] Current depth of workqueue
		# TYPE workqueue_depth gauge
		workqueue_depth{name="retry-queue"} 1
		# HELP workqueue_retries_total [BETA] Total number of retries handled by workqueue
		# TYPE workqueue_retries_total counter
		workqueue_retries_total{name="retry-queue"} 1
	`
	waitForMetrics(ctx, t, wantQueued, "workqueue_adds_total", "workqueue_depth", "workqueue_retries_total")

	// Zero-delay AddAfter still counts as a retry and immediately adds to the queue.
	rlq.AddAfter("item-b", 0)
	wantSecondRetry := `
		# HELP workqueue_adds_total [BETA] Total number of adds handled by workqueue
		# TYPE workqueue_adds_total counter
		workqueue_adds_total{name="retry-queue"} 2
		# HELP workqueue_depth [BETA] Current depth of workqueue
		# TYPE workqueue_depth gauge
		workqueue_depth{name="retry-queue"} 2
		# HELP workqueue_retries_total [BETA] Total number of retries handled by workqueue
		# TYPE workqueue_retries_total counter
		workqueue_retries_total{name="retry-queue"} 2
	`
	if err := testutil.GatherAndCompare(legacyregistry.DefaultGatherer, strings.NewReader(wantSecondRetry), "workqueue_adds_total", "workqueue_depth", "workqueue_retries_total"); err != nil {
		t.Fatal(err)
	}

	// Retries after shutdown must be ignored.
	rlq.ShutDown()
	rlq.AddRateLimited("item-after-shutdown")
	if err := testutil.GatherAndCompare(legacyregistry.DefaultGatherer, strings.NewReader(wantSecondRetry), "workqueue_adds_total", "workqueue_depth", "workqueue_retries_total"); err != nil {
		t.Fatal(err)
	}
}

func TestWorkqueueMetricLabelIsolationAndUnnamedQueue(t *testing.T) {
	resetWorkqueueMetrics()
	t.Cleanup(resetWorkqueueMetrics)

	qA := workqueue.NewTypedWithConfig(workqueue.TypedQueueConfig[string]{
		Name:  "queue-a",
		Clock: clocktesting.NewFakeClock(time.Unix(0, 0)),
	})
	t.Cleanup(qA.ShutDown)

	qB := workqueue.NewTypedWithConfig(workqueue.TypedQueueConfig[string]{
		Name:  "queue-b",
		Clock: clocktesting.NewFakeClock(time.Unix(0, 0)),
	})
	t.Cleanup(qB.ShutDown)

	// Unnamed queues must not emit metrics.
	qUnnamed := workqueue.NewTypedWithConfig(workqueue.TypedQueueConfig[string]{})
	t.Cleanup(qUnnamed.ShutDown)

	qA.Add("one")
	qB.Add("one")
	qB.Add("two")
	qUnnamed.Add("ignored")

	want := `
		# HELP workqueue_adds_total [BETA] Total number of adds handled by workqueue
		# TYPE workqueue_adds_total counter
		workqueue_adds_total{name="queue-a"} 1
		workqueue_adds_total{name="queue-b"} 2
		# HELP workqueue_depth [BETA] Current depth of workqueue
		# TYPE workqueue_depth gauge
		workqueue_depth{name="queue-a"} 1
		workqueue_depth{name="queue-b"} 2
	`
	if err := testutil.GatherAndCompare(legacyregistry.DefaultGatherer, strings.NewReader(want), "workqueue_adds_total", "workqueue_depth"); err != nil {
		t.Fatal(err)
	}
}
