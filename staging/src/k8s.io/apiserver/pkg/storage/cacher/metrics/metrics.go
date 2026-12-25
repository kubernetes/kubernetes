/*
Copyright 2021 The Kubernetes Authors.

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
	"sync"
	"time"

	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apiserver/pkg/features"
	storagemetrics "k8s.io/apiserver/pkg/storage/metrics"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	compbasemetrics "k8s.io/component-base/metrics"
	"k8s.io/component-base/metrics/legacyregistry"
)

const (
	namespace = "apiserver"
	subsystem = "watch_cache"
)

// DispatchPoint identifies a point in a watch event's dispatch lifecycle. The
// duration between two points forms a labeled "stage" of the dispatch_duration
// metric.
type DispatchPoint int

const (
	// PointStorageReceived: response read from the etcd client's watch channel;
	// time buffered inside the client is excluded.
	PointStorageReceived DispatchPoint = iota
	// PointStorageDecodeStarted: event transformation and decoding began.
	PointStorageDecodeStarted
	// PointStorageDecoded: decoded event ready to send to the result channel,
	// after waiting for earlier events to preserve order.
	PointStorageDecoded
	// PointCacheReceived: the event was first processed by the cacher's reflector loop.
	PointCacheReceived
	// PointDispatchStarted: the event was dequeued from cacher.incoming and dispatching began.
	PointDispatchStarted
	// PointWatcherEnqueued: the event was enqueued to the watcher's input channel.
	PointWatcherEnqueued
	// PointWatcherDequeued: the event was dequeued from the watcher's input channel.
	PointWatcherDequeued
	// PointEventBuilt: the outgoing watch.Event was built (filter + convert).
	PointEventBuilt
	// PointSentToClient: the watch.Event was written to the watcher's result channel.
	PointSentToClient

	numDispatchPoints
)

// DispatchTimeline records the timestamp at which each DispatchPoint was reached
// for a single event delivery. Points that occur before fan-out are shared and
// carried on the event; per-watcher points are filled in on delivery.
//
// Because DispatchTimeline is an array value, callers sharing a timeline across
// goroutines (such as during watch event fan-out) should copy it by value
// (e.g. tl := event.timeline) before calling MarkAt to avoid data races on
// shared event state.
type DispatchTimeline [numDispatchPoints]time.Time

// MarkAt records a (previously captured) timestamp for the given point. Callers
// pass their own time source so that the injectable clock and cross-goroutine
// timestamps are respected.
func (tl *DispatchTimeline) MarkAt(p DispatchPoint, t time.Time) { tl[p] = t }

// dispatchStages declares the labeled intervals emitted from a DispatchTimeline.
// Adding a stage is a single entry here; "total" spans the whole delivery. The
// additive stages need not partition "total" (only a subset of points may be set).
//
// New stages are named after the queue or work where the time is spent, not
// after their endpoints, so that a label alone says what a growing value means.
// storage_to_cache and watcher_to_client_handler predate that convention and
// keep their names because the metric has already shipped.
//
// storage_to_cache spans the whole storage layer and is the sum of the three
// storage_*_latency stages, which partition the storage layer's share of the
// delivery: an event waits in the storage layer's incoming channel, is
// transformed and decoded, then waits in its result channel until the cacher's
// reflector picks it up. Which of the three grows tells which goroutine is
// behind: the decoder (storage_input_queue_latency), the transform and decode
// cost including in-order delivery (storage_transform_decode_latency), or the
// reflector
// (storage_output_queue_latency), which stalls whenever the watch cache or
// the dispatch loop behind it is slow.
//
// watcher_to_client_handler only measures time blocked sending on the watcher's
// result channel; while that buffer has room it is near zero regardless of how
// far behind the HTTP handler is. cacher_queue_latency includes the watch
// cache update and wait for dispatch; watcher_queue_latency measures the wait
// in each watcher's input queue. Dispatch work and event construction are not
// covered by separate stages.
var dispatchStages = []struct {
	label    string
	from, to DispatchPoint
}{
	{"storage_to_cache", PointStorageReceived, PointCacheReceived},
	{"storage_input_queue_latency", PointStorageReceived, PointStorageDecodeStarted},
	{"storage_transform_decode_latency", PointStorageDecodeStarted, PointStorageDecoded},
	{"storage_output_queue_latency", PointStorageDecoded, PointCacheReceived},
	{"cacher_queue_latency", PointCacheReceived, PointDispatchStarted},
	{"watcher_queue_latency", PointWatcherEnqueued, PointWatcherDequeued},
	{"watcher_to_client_handler", PointEventBuilt, PointSentToClient},
	{"total", PointStorageReceived, PointSentToClient},
}

/*
 * By default, all the following metrics are defined as falling under
 * ALPHA stability level https://github.com/kubernetes/enhancements/blob/master/keps/sig-instrumentation/1209-metrics-stability/kubernetes-control-plane-metrics-stability.md#stability-classes)
 *
 * Promoting the stability level of the metric is a responsibility of the component owner, since it
 * involves explicitly acknowledging support for the metric across multiple releases, in accordance with
 * the metric stability policy.
 */
var (
	listCacheCount = compbasemetrics.NewCounterVec(
		&compbasemetrics.CounterOpts{
			Namespace:         namespace,
			Name:              "cache_list_total",
			Help:              "Number of LIST requests served from watch cache",
			StabilityLevel:    compbasemetrics.ALPHA,
			DeprecatedVersion: "1.37.0",
		},
		[]string{"group", "resource", "index"},
	)
	listCacheNumFetched = compbasemetrics.NewCounterVec(
		&compbasemetrics.CounterOpts{
			Namespace:         namespace,
			Name:              "cache_list_fetched_objects_total",
			Help:              "Number of objects read from watch cache in the course of serving a LIST request",
			StabilityLevel:    compbasemetrics.ALPHA,
			DeprecatedVersion: "1.37.0",
		},
		[]string{"group", "resource", "index"},
	)
	listCacheNumReturned = compbasemetrics.NewCounterVec(
		&compbasemetrics.CounterOpts{
			Namespace:         namespace,
			Name:              "cache_list_returned_objects_total",
			Help:              "Number of objects returned for a LIST request from watch cache",
			StabilityLevel:    compbasemetrics.ALPHA,
			DeprecatedVersion: "1.37.0",
		},
		[]string{"group", "resource"},
	)
	InitCounter = compbasemetrics.NewCounterVec(
		&compbasemetrics.CounterOpts{
			Namespace:      namespace,
			Name:           "init_events_total",
			Help:           "Counter of init events processed in watch cache broken by resource type.",
			StabilityLevel: compbasemetrics.ALPHA,
		},
		[]string{"group", "resource"},
	)

	EventsReceivedCounter = compbasemetrics.NewCounterVec(
		&compbasemetrics.CounterOpts{
			Namespace:      namespace,
			Subsystem:      subsystem,
			Name:           "events_received_total",
			Help:           "Counter of events received in watch cache broken by resource type.",
			StabilityLevel: compbasemetrics.ALPHA,
		},
		[]string{"group", "resource"},
	)

	EventsCounter = compbasemetrics.NewCounterVec(
		&compbasemetrics.CounterOpts{
			Namespace:      namespace,
			Subsystem:      subsystem,
			Name:           "events_dispatched_total",
			Help:           "Counter of events dispatched in watch cache broken by resource type.",
			StabilityLevel: compbasemetrics.ALPHA,
		},
		[]string{"group", "resource"},
	)

	TerminatedWatchersCounter = compbasemetrics.NewCounterVec(
		&compbasemetrics.CounterOpts{
			Namespace:      namespace,
			Name:           "terminated_watchers_total",
			Help:           "Counter of watchers closed due to unresponsiveness broken by resource type.",
			StabilityLevel: compbasemetrics.ALPHA,
		},
		[]string{"group", "resource"},
	)

	watchCacheResourceVersion = compbasemetrics.NewGaugeVec(
		&compbasemetrics.GaugeOpts{
			Namespace:      namespace,
			Subsystem:      subsystem,
			Name:           "resource_version",
			Help:           "Current resource version of watch cache broken by resource type. This is truncated to the 15 least significant digits.",
			StabilityLevel: compbasemetrics.ALPHA,
		},
		[]string{"group", "resource"},
	)

	watchCacheCapacityIncreaseTotal = compbasemetrics.NewCounterVec(
		&compbasemetrics.CounterOpts{
			Subsystem:      subsystem,
			Name:           "capacity_increase_total",
			Help:           "Total number of watch cache capacity increase events broken by resource type.",
			StabilityLevel: compbasemetrics.ALPHA,
		},
		[]string{"group", "resource"},
	)

	watchCacheCapacityDecreaseTotal = compbasemetrics.NewCounterVec(
		&compbasemetrics.CounterOpts{
			Subsystem:      subsystem,
			Name:           "capacity_decrease_total",
			Help:           "Total number of watch cache capacity decrease events broken by resource type.",
			StabilityLevel: compbasemetrics.ALPHA,
		},
		[]string{"group", "resource"},
	)

	WatchCacheCapacity = compbasemetrics.NewGaugeVec(
		&compbasemetrics.GaugeOpts{
			Subsystem:      subsystem,
			Name:           "capacity",
			Help:           "Total capacity of watch cache broken by resource type.",
			StabilityLevel: compbasemetrics.ALPHA,
		},
		[]string{"group", "resource"},
	)

	WatchCacheInitializations = compbasemetrics.NewCounterVec(
		&compbasemetrics.CounterOpts{
			Namespace:      namespace,
			Subsystem:      subsystem,
			Name:           "initializations_total",
			Help:           "Counter of watch cache initializations broken by resource type.",
			StabilityLevel: compbasemetrics.ALPHA,
		},
		[]string{"group", "resource"},
	)

	WatchCacheInitializationErrors = compbasemetrics.NewCounterVec(
		&compbasemetrics.CounterOpts{
			Namespace:      namespace,
			Subsystem:      subsystem,
			Name:           "initialization_errors_total",
			Help:           "Counter of watch cache initialization errors broken by resource type.",
			StabilityLevel: compbasemetrics.ALPHA,
		},
		[]string{"group", "resource"},
	)

	WatchCacheInitializationDuration = compbasemetrics.NewHistogramVec(
		&compbasemetrics.HistogramOpts{
			Namespace:      namespace,
			Subsystem:      subsystem,
			Name:           "initialization_duration_seconds",
			Help:           "Histogram of watch cache initialization duration in seconds, broken by resource type.",
			StabilityLevel: compbasemetrics.ALPHA,
			Buckets:        []float64{0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 180, 600},
		},
		[]string{"group", "resource"},
	)

	WatchCacheReadWait = compbasemetrics.NewHistogramVec(
		&compbasemetrics.HistogramOpts{
			Namespace:      namespace,
			Subsystem:      subsystem,
			Name:           "read_wait_seconds",
			Help:           "Histogram of time spent waiting for a watch cache to become fresh.",
			StabilityLevel: compbasemetrics.ALPHA,
			Buckets:        []float64{0.005, 0.025, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 2, 3},
		}, []string{"group", "resource"})

	ConsistentReadTotal = compbasemetrics.NewCounterVec(
		&compbasemetrics.CounterOpts{
			Namespace:      namespace,
			Subsystem:      subsystem,
			Name:           "consistent_read_total",
			Help:           "Counter for consistent reads from cache.",
			StabilityLevel: compbasemetrics.ALPHA,
		}, []string{"group", "resource", "verb", "success", "fallback"})

	StorageConsistencyCheckTotal = compbasemetrics.NewCounterVec(
		&compbasemetrics.CounterOpts{
			Namespace:      namespace,
			Name:           "storage_consistency_checks_total",
			Help:           "Counter for status of consistency checks between etcd and watch cache",
			StabilityLevel: compbasemetrics.ALPHA,
		}, []string{"group", "resource", "status"})

	WatchShardsTotal = compbasemetrics.NewGaugeVec(
		&compbasemetrics.GaugeOpts{
			Namespace:      namespace,
			Name:           "watch_shards_total",
			Help:           "Number of active sharded watch connections broken by resource type.",
			StabilityLevel: compbasemetrics.ALPHA,
		},
		[]string{"group", "resource"},
	)

	WatchFilteredEventsTotal = compbasemetrics.NewCounterVec(
		&compbasemetrics.CounterOpts{
			Namespace:      namespace,
			Name:           "watch_filtered_events_total",
			Help:           "Counter of events filtered out by shard selector during watch dispatch, broken by resource type.",
			StabilityLevel: compbasemetrics.ALPHA,
		},
		[]string{"group", "resource"},
	)

	DispatchStageDuration = compbasemetrics.NewHistogramVec(
		&compbasemetrics.HistogramOpts{
			Namespace:      namespace,
			Subsystem:      "watch_events",
			Name:           "dispatch_duration_seconds",
			Help:           "Histogram of watch event dispatch latency broken down by resource type and pipeline stage. Stages: storage_to_cache (taken from the etcd client until the watch cache's reflector takes the event; the sum of the three storage_*_latency stages), storage_input_queue_latency (taken from the etcd client until decoding begins), storage_transform_decode_latency (transform, decode and in-order delivery wait), storage_output_queue_latency (decoded until the watch cache's reflector takes the event), cacher_queue_latency (watch cache processing until dispatch begins), watcher_queue_latency (enqueued to the watcher's input channel until dequeued), watcher_to_client_handler (blocked handing the event to the HTTP handler), total (taken from the etcd client until handed to the HTTP handler). The stages do not cover the whole pipeline and need not sum to total.",
			StabilityLevel: compbasemetrics.ALPHA,
			Buckets:        []float64{0.0001, 0.0005, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5},
		}, []string{"group", "resource", "stage"})

	StalledWatchers = compbasemetrics.NewGaugeVec(
		&compbasemetrics.GaugeOpts{
			Namespace:      namespace,
			Subsystem:      subsystem,
			Name:           "stalled_watchers",
			Help:           "Number of watchers that fell behind and are served from the watch cache history until they catch up, broken by resource type.",
			StabilityLevel: compbasemetrics.ALPHA,
		},
		[]string{"group", "resource"},
	)

	WatcherStalls = compbasemetrics.NewCounterVec(
		&compbasemetrics.CounterOpts{
			Namespace:      namespace,
			Subsystem:      subsystem,
			Name:           "watcher_stalls_total",
			Help:           "Counter of watchers that fell behind because their buffer was full, broken by resource type.",
			StabilityLevel: compbasemetrics.ALPHA,
		},
		[]string{"group", "resource"},
	)

	WatcherSkippedEvents = compbasemetrics.NewCounterVec(
		&compbasemetrics.CounterOpts{
			Namespace:      namespace,
			Subsystem:      subsystem,
			Name:           "watcher_skipped_events_total",
			Help:           "Counter of events not dispatched to a watcher because their resourceVersion is not newer than the last one dispatched to it, broken by resource type.",
			StabilityLevel: compbasemetrics.ALPHA,
		},
		[]string{"group", "resource"},
	)
)

var registerMetrics sync.Once

// Register all metrics.
func Register() {
	// Register the metrics.
	registerMetrics.Do(func() {
		legacyregistry.MustRegister(listCacheCount)
		legacyregistry.MustRegister(listCacheNumFetched)
		legacyregistry.MustRegister(listCacheNumReturned)
		legacyregistry.MustRegister(InitCounter)
		legacyregistry.MustRegister(EventsReceivedCounter)
		legacyregistry.MustRegister(EventsCounter)
		legacyregistry.MustRegister(TerminatedWatchersCounter)
		legacyregistry.MustRegister(watchCacheResourceVersion)
		legacyregistry.MustRegister(watchCacheCapacityIncreaseTotal)
		legacyregistry.MustRegister(watchCacheCapacityDecreaseTotal)
		legacyregistry.MustRegister(WatchCacheCapacity)
		legacyregistry.MustRegister(WatchCacheInitializations)
		legacyregistry.MustRegister(WatchCacheInitializationErrors)
		legacyregistry.MustRegister(WatchCacheInitializationDuration)
		legacyregistry.MustRegister(WatchCacheReadWait)
		legacyregistry.MustRegister(ConsistentReadTotal)
		legacyregistry.MustRegister(StorageConsistencyCheckTotal)
		if utilfeature.DefaultFeatureGate.Enabled(features.ShardedListAndWatch) {
			legacyregistry.MustRegister(WatchShardsTotal)
			legacyregistry.MustRegister(WatchFilteredEventsTotal)
		}
		legacyregistry.MustRegister(DispatchStageDuration)
		if utilfeature.DefaultFeatureGate.Enabled(features.WatchCacheStallResume) {
			legacyregistry.MustRegister(StalledWatchers)
			legacyregistry.MustRegister(WatcherStalls)
			legacyregistry.MustRegister(WatcherSkippedEvents)
		}
	})
}

// RecordListCacheMetrics notes various metrics of the cost to serve a LIST request
func RecordListCacheMetrics(groupResource schema.GroupResource, indexName string, numFetched, numReturned int) {
	listCacheCount.WithLabelValues(groupResource.Group, groupResource.Resource, indexName).Inc()
	listCacheNumFetched.WithLabelValues(groupResource.Group, groupResource.Resource, indexName).Add(float64(numFetched))
	listCacheNumReturned.WithLabelValues(groupResource.Group, groupResource.Resource).Add(float64(numReturned))
	storagemetrics.RecordStorageListMetrics(groupResource, storagemetrics.StorageBackendWatchCache, indexName, numFetched, 0, numReturned)
}

// RecordResourceVersion sets the current resource version for a given resource type.
// The resource version is truncated to the 15 least significant digits to prevent
// the metric from growing indefinitely and losing precision when it exceeds 2^53-1.
func RecordResourceVersion(groupResource schema.GroupResource, resourceVersion uint64) {
	watchCacheResourceVersion.WithLabelValues(groupResource.Group, groupResource.Resource).Set(float64(resourceVersion % 1000000000000000))
}

// RecordShardedWatchStarted increments the active sharded watch gauge for the given resource.
func RecordShardedWatchStarted(groupResource schema.GroupResource) {
	WatchShardsTotal.WithLabelValues(groupResource.Group, groupResource.Resource).Inc()
}

// RecordShardedWatchStopped decrements the active sharded watch gauge for the given resource.
func RecordShardedWatchStopped(groupResource schema.GroupResource) {
	WatchShardsTotal.WithLabelValues(groupResource.Group, groupResource.Resource).Dec()
}

// RecordWatchFilteredEvent increments the counter for events filtered by shard selector.
func RecordWatchFilteredEvent(groupResource schema.GroupResource) {
	WatchFilteredEventsTotal.WithLabelValues(groupResource.Group, groupResource.Resource).Inc()
}

// RecordsWatchCacheCapacityChange records watchCache capacity resize(increase or decrease) operations.
func RecordsWatchCacheCapacityChange(groupResource schema.GroupResource, old, new int) {
	WatchCacheCapacity.WithLabelValues(groupResource.Group, groupResource.Resource).Set(float64(new))
	if old < new {
		watchCacheCapacityIncreaseTotal.WithLabelValues(groupResource.Group, groupResource.Resource).Inc()
		return
	}
	watchCacheCapacityDecreaseTotal.WithLabelValues(groupResource.Group, groupResource.Resource).Inc()
}

// ResyncMetrics holds the resync metrics resolved for one resource.
type ResyncMetrics struct {
	// StalledWatchers is shared by every Cacher of the resource, so it must only
	// be moved with Inc and Dec.
	StalledWatchers compbasemetrics.GaugeMetric
	Stalls          compbasemetrics.CounterMetric
	SkippedEvents   compbasemetrics.CounterMetric
}

// NewResyncMetrics resolves the resync metrics for a resource.
func NewResyncMetrics(groupResource schema.GroupResource) ResyncMetrics {
	group, resource := groupResource.Group, groupResource.Resource
	return ResyncMetrics{
		StalledWatchers: StalledWatchers.WithLabelValues(group, resource),
		Stalls:          WatcherStalls.WithLabelValues(group, resource),
		SkippedEvents:   WatcherSkippedEvents.WithLabelValues(group, resource),
	}
}

// WatcherMetricsObservers holds pre-resolved (group, resource) observers for
// every dispatch stage, so the hot path never touches the label map.
type WatcherMetricsObservers struct {
	// stageDurations is indexed by position in dispatchStages.
	stageDurations []compbasemetrics.ObserverMetric
}

// NewWatcherMetricsObservers creates a pre-resolved metrics observer for watch connections.
func NewWatcherMetricsObservers(groupResource schema.GroupResource) *WatcherMetricsObservers {
	o := &WatcherMetricsObservers{stageDurations: make([]compbasemetrics.ObserverMetric, len(dispatchStages))}
	for i, s := range dispatchStages {
		o.stageDurations[i] = DispatchStageDuration.WithLabelValues(groupResource.Group, groupResource.Resource, s.label)
	}
	return o
}

// ObserveTimeline emits the duration of every dispatch stage whose two endpoints
// are both set on the timeline; stages with a missing endpoint are skipped.
func (d *WatcherMetricsObservers) ObserveTimeline(tl *DispatchTimeline) {
	for i, stage := range dispatchStages {
		from, to := tl[stage.from], tl[stage.to]
		if from.IsZero() || to.IsZero() {
			continue
		}
		observe(d.stageDurations[i], to.Sub(from))
	}
}

func observe(m compbasemetrics.ObserverMetric, duration time.Duration) {
	if duration < 0 {
		duration = 0
	}
	m.Observe(duration.Seconds())
}

type noopObserver struct{}

func (noopObserver) Observe(float64) {}

var noopObs noopObserver

// NewNoopWatcherMetricsObservers returns a metrics observers struct that does nothing.
func NewNoopWatcherMetricsObservers() *WatcherMetricsObservers {
	o := &WatcherMetricsObservers{stageDurations: make([]compbasemetrics.ObserverMetric, len(dispatchStages))}
	for i := range o.stageDurations {
		o.stageDurations[i] = noopObs
	}
	return o
}
