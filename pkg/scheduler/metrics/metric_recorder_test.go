/*
Copyright 2019 The Kubernetes Authors.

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

package metrics

import (
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"

	"k8s.io/component-base/metrics"
	"k8s.io/component-base/metrics/legacyregistry"
	"k8s.io/component-base/metrics/testutil"
	fwk "k8s.io/kube-scheduler/framework"
)

var _ MetricRecorder = &fakePodsRecorder{}

type testEntity struct {
	size     int
	t        fwk.EntityKeyType
	isResize bool
}

func (te *testEntity) Size() int {
	return te.size
}

func (te *testEntity) Type() fwk.EntityKeyType {
	return te.t
}

func (te *testEntity) IsResize() bool {
	return te.isResize
}

type fakePodsRecorder struct {
	counter int64
}

func (r *fakePodsRecorder) Add(entity Entity) {
	atomic.AddInt64(&r.counter, int64(entity.Size()))
}

func (r *fakePodsRecorder) Remove(entity Entity) {
	atomic.AddInt64(&r.counter, -int64(entity.Size()))
}

func (r *fakePodsRecorder) Update(oldEntity, newEntity Entity) {
	atomic.AddInt64(&r.counter, int64(newEntity.Size()-oldEntity.Size()))
}

func (r *fakePodsRecorder) Clear() {
	atomic.StoreInt64(&r.counter, 0)
}

func TestAdd(t *testing.T) {
	fakeRecorder := fakePodsRecorder{}
	var wg sync.WaitGroup
	loops := 100
	wg.Add(loops)
	for i := range loops {
		go func() {
			fakeRecorder.Add(&testEntity{size: i, t: "pod"})
			wg.Done()
		}()
	}
	wg.Wait()
	if fakeRecorder.counter != int64(loops*(loops-1)/2) {
		t.Errorf("Expected %v, got %v", loops, fakeRecorder.counter)
	}
}

func TestRemove(t *testing.T) {
	fakeRecorder := fakePodsRecorder{counter: 100}
	var wg sync.WaitGroup
	loops := 50
	wg.Add(loops)
	for range loops {
		go func() {
			fakeRecorder.Remove(&testEntity{size: 2, t: "podgroup"})
			wg.Done()
		}()
	}
	wg.Wait()
	if fakeRecorder.counter != int64(0) {
		t.Errorf("Expected %v, got %v", 0, fakeRecorder.counter)
	}
}

func TestClear(t *testing.T) {
	fakeRecorder := fakePodsRecorder{}
	var wg sync.WaitGroup
	incLoops, decLoops := 100, 80
	wg.Add(incLoops + decLoops)
	for range incLoops {
		go func() {
			fakeRecorder.Add(&testEntity{size: 1, t: "pod"})
			fakeRecorder.Add(&testEntity{size: 2, t: "podgroup"})
			fakeRecorder.Add(&testEntity{size: 3, t: "compositepodgroup"})
			wg.Done()
		}()
	}
	for range decLoops {
		go func() {
			fakeRecorder.Remove(&testEntity{size: 1, t: "pod"})
			wg.Done()
		}()
	}
	wg.Wait()
	expected := int64(incLoops*6 - decLoops)
	if fakeRecorder.counter != expected {
		t.Errorf("Expected %v, got %v", expected, fakeRecorder.counter)
	}
	// verify Clear() works
	fakeRecorder.Clear()
	if fakeRecorder.counter != int64(0) {
		t.Errorf("Expected %v, got %v", 0, fakeRecorder.counter)
	}
}

func TestInFlightEventAsync(t *testing.T) {
	Register()
	r := &MetricAsyncRecorder{
		aggregatedInflightEventMetric:              map[gaugeVecMetricKey]int{},
		aggregatedInflightEventMetricLastFlushTime: time.Now(),
		aggregatedInflightEventMetricBufferCh:      make(chan *gaugeVecMetric, 100),
		interval:                                   time.Hour,
	}

	podAddLabel := "Pod/Add"
	r.ObserveInFlightEventsAsync(podAddLabel, 10, false)
	r.ObserveInFlightEventsAsync(podAddLabel, -1, false)
	r.ObserveInFlightEventsAsync(PodPoppedInFlightEvent, 1, false)

	if d := cmp.Diff(r.aggregatedInflightEventMetric, map[gaugeVecMetricKey]int{
		{metricName: InFlightEvents.Name, labelValue: podAddLabel}:            9,
		{metricName: InFlightEvents.Name, labelValue: PodPoppedInFlightEvent}: 1,
	}, cmp.AllowUnexported(gaugeVecMetric{})); d != "" {
		t.Errorf("unexpected aggregatedInflightEventMetric: %s", d)
	}

	r.aggregatedInflightEventMetricLastFlushTime = time.Now().Add(-time.Hour) // to test flush

	// It adds -4 and flushes the metric to the channel.
	r.ObserveInFlightEventsAsync(podAddLabel, -4, false)
	if len(r.aggregatedInflightEventMetric) != 0 {
		t.Errorf("aggregatedInflightEventMetric should be cleared, but got: %v", r.aggregatedInflightEventMetric)
	}

	got := []gaugeVecMetric{}
	for {
		select {
		case m := <-r.aggregatedInflightEventMetricBufferCh:
			got = append(got, *m)
			continue
		default:
		}
		// got all
		break
	}

	// sort got to avoid the flaky test
	sort.Slice(got, func(i, j int) bool {
		return got[i].labelValues[0] < got[j].labelValues[0]
	})

	if d := cmp.Diff(got, []gaugeVecMetric{
		{
			labelValues: []string{podAddLabel},
			valueToAdd:  5,
		},
		{
			labelValues: []string{PodPoppedInFlightEvent},
			valueToAdd:  1,
		},
	}, cmp.AllowUnexported(gaugeVecMetric{}), cmpopts.IgnoreFields(gaugeVecMetric{}, "metric")); d != "" {
		t.Errorf("unexpected metrics are sent to aggregatedInflightEventMetricBufferCh: %s", d)
	}

	// Test force flush
	r.ObserveInFlightEventsAsync(podAddLabel, 1, true)
	if len(r.aggregatedInflightEventMetric) != 0 {
		t.Errorf("aggregatedInflightEventMetric should be force-flushed, but got: %v", r.aggregatedInflightEventMetric)
	}
}

func TestEntityTypeToLabel(t *testing.T) {
	tests := []struct {
		name       string
		entityType fwk.EntityKeyType
		wantLabel  string
	}{
		{
			name:       "pod entity",
			entityType: fwk.PodKeyType,
			wantLabel:  Pod,
		},
		{
			name:       "podgroup entity",
			entityType: fwk.PodGroupKeyType,
			wantLabel:  PodGroup,
		},
		{
			name:       "compositepodgroup entity",
			entityType: fwk.CompositePodGroupKeyType,
			wantLabel:  CompositePodGroup,
		},
		{
			name:       "unknown entity type",
			entityType: "unknown",
			wantLabel:  "",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			gotLabel := EntityTypeToLabel(tt.entityType)
			if gotLabel != tt.wantLabel {
				t.Errorf("Unexpected EntityToLabel, want: %v, got: %v", tt.wantLabel, gotLabel)
			}
		})
	}
}

// registerResizeMetrics registers the metrics that Register skips while
// InPlacePodVerticalScalingSchedulerPreemption is disabled. Register runs once per process,
// so an earlier test may have run it with the gate off.
func registerResizeMetrics() {
	Register()
	// Each returns AlreadyRegisteredError if Register ran with the gate on.
	_ = legacyregistry.Register(ResizeSchedulingAlgorithmLatency)
	_ = legacyregistry.Register(ResizePreemptionAttempts)
	_ = legacyregistry.Register(ResizePreemptionVictims)
}

func TestQueuedEntitiesRecorder(t *testing.T) {
	registerResizeMetrics()

	recorder := NewActiveEntitiesRecorder()
	recorder.Clear()

	pInfo1 := &testEntity{size: 1, t: "pod"}
	pInfo2 := &testEntity{size: 5, t: "podgroup"}
	pInfo3 := &testEntity{size: 1, t: "pod"}
	pInfo4 := &testEntity{size: 10, t: "compositepodgroup"}
	resizePInfo := &testEntity{size: 1, t: "pod", isResize: true}
	updatedPInfo2 := &testEntity{size: 8, t: "podgroup"}
	updatedPInfo4 := &testEntity{size: 12, t: "compositepodgroup"}

	tests := []struct {
		name string
		op   func()
		want string
	}{
		{
			name: "Add entity",
			op: func() {
				recorder.Add(pInfo1)
				recorder.Add(pInfo2)
				recorder.Add(pInfo3)
				recorder.Add(pInfo4)
				recorder.Add(resizePInfo)
			},
			want: `
				# HELP scheduler_pending_pods [STABLE] Number of pending pods, by the queue type. 'active' means number of pods in activeQ; 'backoff' means number of pods in backoffQ; 'unschedulable' means number of pods in unschedulableEntities that the scheduler attempted to schedule and failed; 'gated' is the number of unschedulable pods that the scheduler never attempted to schedule because they are gated; 'incomplete' means number of pods in incompletePodGroupPods; 'pending' means number of pods in pendingPodGroupPods.
				# TYPE scheduler_pending_pods gauge
				scheduler_pending_pods{queue="active"} 17
				# HELP scheduler_queued_entities [ALPHA] Number of queued scheduling entities ('pod', 'podgroup', or 'compositepodgroup'; 'pod' stands for individual pods that are not members of any podgroup) by the queue type and operation ('initial_placement' or 'pod_resize'). 'active' means number of entities in activeQ; 'backoff' means number of entities in backoffQ; 'unschedulable' means number of entities in unschedulableEntities that the scheduler attempted to schedule and failed; 'gated' is the number of unschedulable entities that the scheduler never attempted to schedule because they are gated.
				# TYPE scheduler_queued_entities gauge
				scheduler_queued_entities{entity="compositepodgroup",operation="initial_placement",queue="active"} 1
				scheduler_queued_entities{entity="pod",operation="initial_placement",queue="active"} 2
				scheduler_queued_entities{entity="podgroup",operation="initial_placement",queue="active"} 1
				scheduler_queued_entities{entity="pod",operation="pod_resize",queue="active"} 1
			`,
		},
		{
			name: "Remove entity",
			op: func() {
				recorder.Remove(pInfo1)
				recorder.Remove(pInfo4)
				recorder.Remove(resizePInfo)
			},
			want: `
				# HELP scheduler_pending_pods [STABLE] Number of pending pods, by the queue type. 'active' means number of pods in activeQ; 'backoff' means number of pods in backoffQ; 'unschedulable' means number of pods in unschedulableEntities that the scheduler attempted to schedule and failed; 'gated' is the number of unschedulable pods that the scheduler never attempted to schedule because they are gated; 'incomplete' means number of pods in incompletePodGroupPods; 'pending' means number of pods in pendingPodGroupPods.
				# TYPE scheduler_pending_pods gauge
				scheduler_pending_pods{queue="active"} 6
				# HELP scheduler_queued_entities [ALPHA] Number of queued scheduling entities ('pod', 'podgroup', or 'compositepodgroup'; 'pod' stands for individual pods that are not members of any podgroup) by the queue type and operation ('initial_placement' or 'pod_resize'). 'active' means number of entities in activeQ; 'backoff' means number of entities in backoffQ; 'unschedulable' means number of entities in unschedulableEntities that the scheduler attempted to schedule and failed; 'gated' is the number of unschedulable entities that the scheduler never attempted to schedule because they are gated.
				# TYPE scheduler_queued_entities gauge
				scheduler_queued_entities{entity="compositepodgroup",operation="initial_placement",queue="active"} 0
				scheduler_queued_entities{entity="pod",operation="initial_placement",queue="active"} 1
				scheduler_queued_entities{entity="podgroup",operation="initial_placement",queue="active"} 1
				scheduler_queued_entities{entity="pod",operation="pod_resize",queue="active"} 0
			`,
		},
		{
			name: "Update entity",
			op: func() {
				recorder.Add(pInfo4)
				recorder.Update(pInfo2, updatedPInfo2)
				recorder.Update(pInfo4, updatedPInfo4)
			},
			want: `
				# HELP scheduler_pending_pods [STABLE] Number of pending pods, by the queue type. 'active' means number of pods in activeQ; 'backoff' means number of pods in backoffQ; 'unschedulable' means number of pods in unschedulableEntities that the scheduler attempted to schedule and failed; 'gated' is the number of unschedulable pods that the scheduler never attempted to schedule because they are gated; 'incomplete' means number of pods in incompletePodGroupPods; 'pending' means number of pods in pendingPodGroupPods.
				# TYPE scheduler_pending_pods gauge
				scheduler_pending_pods{queue="active"} 21
				# HELP scheduler_queued_entities [ALPHA] Number of queued scheduling entities ('pod', 'podgroup', or 'compositepodgroup'; 'pod' stands for individual pods that are not members of any podgroup) by the queue type and operation ('initial_placement' or 'pod_resize'). 'active' means number of entities in activeQ; 'backoff' means number of entities in backoffQ; 'unschedulable' means number of entities in unschedulableEntities that the scheduler attempted to schedule and failed; 'gated' is the number of unschedulable entities that the scheduler never attempted to schedule because they are gated.
				# TYPE scheduler_queued_entities gauge
				scheduler_queued_entities{entity="compositepodgroup",operation="initial_placement",queue="active"} 1
				scheduler_queued_entities{entity="pod",operation="initial_placement",queue="active"} 1
				scheduler_queued_entities{entity="podgroup",operation="initial_placement",queue="active"} 1
				scheduler_queued_entities{entity="pod",operation="pod_resize",queue="active"} 0
			`,
		},
		{
			name: "Clear",
			op: func() {
				recorder.Clear()
			},
			want: `
				# HELP scheduler_pending_pods [STABLE] Number of pending pods, by the queue type. 'active' means number of pods in activeQ; 'backoff' means number of pods in backoffQ; 'unschedulable' means number of pods in unschedulableEntities that the scheduler attempted to schedule and failed; 'gated' is the number of unschedulable pods that the scheduler never attempted to schedule because they are gated; 'incomplete' means number of pods in incompletePodGroupPods; 'pending' means number of pods in pendingPodGroupPods.
				# TYPE scheduler_pending_pods gauge
				scheduler_pending_pods{queue="active"} 0
				# HELP scheduler_queued_entities [ALPHA] Number of queued scheduling entities ('pod', 'podgroup', or 'compositepodgroup'; 'pod' stands for individual pods that are not members of any podgroup) by the queue type and operation ('initial_placement' or 'pod_resize'). 'active' means number of entities in activeQ; 'backoff' means number of entities in backoffQ; 'unschedulable' means number of entities in unschedulableEntities that the scheduler attempted to schedule and failed; 'gated' is the number of unschedulable entities that the scheduler never attempted to schedule because they are gated.
				# TYPE scheduler_queued_entities gauge
				scheduler_queued_entities{entity="compositepodgroup",operation="initial_placement",queue="active"} 0
				scheduler_queued_entities{entity="pod",operation="initial_placement",queue="active"} 0
				scheduler_queued_entities{entity="podgroup",operation="initial_placement",queue="active"} 0
				scheduler_queued_entities{entity="pod",operation="pod_resize",queue="active"} 0
			`,
		},
	}

	for _, step := range tests {
		t.Run(step.name, func(t *testing.T) {
			step.op()
			if err := testutil.GatherAndCompare(GetGather(), strings.NewReader(step.want), "scheduler_pending_pods", "scheduler_queued_entities"); err != nil {
				t.Errorf("unexpected metrics %s: %v", step.name, err)
			}
		})
	}
}

func TestNewMetricsAsyncRecorder(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		Register()

		bufferSize := 10
		interval := 1 * time.Second
		stop := make(chan struct{})

		r := NewMetricsAsyncRecorder(bufferSize, interval, stop)

		var buffered int
		var flushed uint64
		check := func(step string) {
			t.Helper()

			actualBuffered := len(r.bufferCh)
			if actualBuffered != buffered {
				t.Errorf("%s: expected %d elements in the buffer waiting to be flushed, got %d", step, buffered, actualBuffered)
			}

			actualFlushed, err := testutil.GetHistogramMetricCount(PluginExecutionDuration.WithLabelValues("", "", ""))
			if err != nil {
				t.Errorf("%s: error getting metric: %v", step, err)
			}
			if actualFlushed != flushed {
				t.Errorf("%s: expected metric to have count %v, got %v", step, flushed, actualFlushed)
			}
		}

		check("nothing should be buffered or flushed immediately after starting")

		synctest.Wait()
		r.ObservePluginDurationAsync("", "", "", 1)
		buffered++
		check("a metric observed immediately after flushing should only be buffered")

		time.Sleep(interval / 2)
		r.ObservePluginDurationAsync("", "", "", 1)
		buffered++
		check("a metric observed during the interval should only be buffered")

		time.Sleep(interval / 2)
		synctest.Wait()
		flushed += uint64(buffered)
		buffered = 0
		check("when the interval is reached, buffered metrics should be flushed")

		r.ObservePluginDurationAsync("", "", "", 1)
		time.Sleep(interval)
		synctest.Wait()
		flushed++
		check("metrics should be flushed at each interval")

		r.ObservePluginDurationAsync("", "", "", 1)
		time.Sleep(interval / 2)
		buffered++
		check("metrics should continue to be buffered during the last interval")

		closedAt := time.Now()
		close(stop)
		<-r.IsStoppedCh
		if actualStopDelay := time.Since(closedAt); actualStopDelay != 0 {
			t.Errorf("recorder was stopped halfway through its %v interval, expected it to stop immediately but it actually stopped after %v", interval, actualStopDelay)
		}

		check("buffered metrics are not flushed after stopping")
	})
}

func TestAsyncRecorderLabelOrderAndCounter(t *testing.T) {
	Register()
	stop := make(chan struct{})
	r := NewMetricsAsyncRecorder(100, time.Hour, stop)
	defer func() {
		close(stop)
		<-r.IsStoppedCh
	}()

	const (
		extPoint = "Filter"
		plugin   = "TestDurLabelOrderPlugin"
		status   = "Unschedulable"
	)

	beforeDur, err := testutil.GetHistogramMetricCount(PluginExecutionDuration.WithLabelValues(plugin, extPoint, status))
	if err != nil {
		t.Fatal(err)
	}
	r.ObservePluginDurationAsync(extPoint, plugin, status, 0.001)
	r.FlushMetrics()
	afterDur, err := testutil.GetHistogramMetricCount(PluginExecutionDuration.WithLabelValues(plugin, extPoint, status))
	if err != nil {
		t.Fatal(err)
	}
	if afterDur != beforeDur+1 {
		t.Fatalf("expected PluginExecutionDuration(%s,%s,%s) count %d, got %d", plugin, extPoint, status, beforeDur+1, afterDur)
	}

	// <= 3 labels buffered via inline [3]string fast path.
	c3 := metrics.NewCounterVec(&metrics.CounterOpts{
		Subsystem:      SchedulerSubsystem,
		Name:           "test_async_counter_3",
		Help:           "test 3-label async counter",
		StabilityLevel: metrics.ALPHA,
	}, []string{"l1", "l2", "l3"})
	_ = legacyregistry.Register(c3)
	r.ObserveCounterAsync(c3, 3, "a", "b", "c")
	r.FlushMetrics()
	got3, err := testutil.GetCounterMetricValue(c3.WithLabelValues("a", "b", "c"))
	if err != nil || got3 != 3 {
		t.Fatalf("expected 3-label counter = 3, got %v (err=%v)", got3, err)
	}

	// > 3 labels synchronous fallback.
	c4 := metrics.NewCounterVec(&metrics.CounterOpts{
		Subsystem:      SchedulerSubsystem,
		Name:           "test_async_counter_4",
		Help:           "test 4-label async counter",
		StabilityLevel: metrics.ALPHA,
	}, []string{"l1", "l2", "l3", "l4"})
	_ = legacyregistry.Register(c4)
	r.ObserveCounterAsync(c4, 5, "a", "b", "c", "d")
	got4, err := testutil.GetCounterMetricValue(c4.WithLabelValues("a", "b", "c", "d"))
	if err != nil || got4 != 5 {
		t.Fatalf("expected 4-label counter = 5, got %v (err=%v)", got4, err)
	}

	if allocs := testing.AllocsPerRun(100, func() {
		r.ObservePluginDurationAsync(extPoint, plugin, status, 0.0001)
		r.ObserveCounterAsync(c3, 1, "a", "b", "c")
		r.FlushMetrics()
	}); allocs != 0 {
		t.Fatalf("expected 0 allocs on async recorder fast paths, got %v", allocs)
	}
}

func BenchmarkObservePluginDurationAsync(b *testing.B) {
	Register()
	stop := make(chan struct{})
	r := NewMetricsAsyncRecorder(1000, time.Hour, stop)
	defer func() {
		close(stop)
		<-r.IsStoppedCh
	}()
	b.ReportAllocs()
	for b.Loop() {
		r.ObservePluginDurationAsync(Filter, "NodeResourcesFit", "Success", 0.0001)
		if len(r.bufferCh) == 1000 {
			r.FlushMetrics()
		}
	}
}
