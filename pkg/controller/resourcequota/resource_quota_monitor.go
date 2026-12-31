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

package resourcequota

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"
	"time"

	"k8s.io/klog/v2"

	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/meta"
	"k8s.io/apimachinery/pkg/api/resource"
	"k8s.io/apimachinery/pkg/runtime/schema"
	utilerrors "k8s.io/apimachinery/pkg/util/errors"
	utilruntime "k8s.io/apimachinery/pkg/util/runtime"
	"k8s.io/apimachinery/pkg/util/wait"
	quota "k8s.io/apiserver/pkg/quota/v1"
	"k8s.io/apiserver/pkg/quota/v1/generic"
	"k8s.io/client-go/informers"
	"k8s.io/client-go/tools/cache"
	"k8s.io/client-go/util/workqueue"
	"k8s.io/controller-manager/pkg/informerfactory"
	"k8s.io/kubernetes/pkg/controller"
)

type eventType int

func (e eventType) String() string {
	switch e {
	case addEvent:
		return "add"
	case updateEvent:
		return "update"
	case deleteEvent:
		return "delete"
	default:
		return fmt.Sprintf("unknown(%d)", int(e))
	}
}

const (
	addEvent eventType = iota
	updateEvent
	deleteEvent
)

// replenishKey identifies a (GroupResource, namespace) pair awaiting quota replenishment.
// Using a comparable value struct allows the workqueue to coalesce bursts of events for the same
// resource and namespace without retaining object pointers on the heap.
type replenishKey struct {
	groupResource schema.GroupResource
	namespace     string
}

// QuotaMonitor contains all necessary information to track quotas and trigger replenishments
type QuotaMonitor struct {
	// each monitor list/watches a resource and determines if we should replenish quota
	monitors    monitors
	monitorWG   sync.WaitGroup
	monitorLock sync.RWMutex
	// informersStarted is closed after all the controllers have been initialized and are running.
	// After that it is safe to start them here, before that it is not.
	informersStarted <-chan struct{}

	// stopCh drives shutdown. When a reception from it unblocks, monitors will shut down.
	// This channel is also protected by monitorLock.
	stopCh <-chan struct{}

	// running is set to true when the Run() function has been called.
	// It will revert to false when the Run() function receives a cancellation.
	// It is protected by monitorLock.
	running bool

	// monitors are the producer of the resourceChanges queue
	resourceChanges workqueue.TypedRateLimitingInterface[replenishKey]

	// interfaces with informers
	informerFactory informerfactory.InformerFactory

	// list of resources to ignore
	ignoredResources map[schema.GroupResource]struct{}

	// The period that should be used to re-sync the monitored resource
	resyncPeriod controller.ResyncPeriodFunc

	// callback to alert that a change may require quota recalculation
	replenishmentFunc ReplenishmentFunc

	// maintains list of evaluators
	registry quota.Registry

	updateFilter UpdateFilter
}

// NewMonitor creates a new instance of a QuotaMonitor
func NewMonitor(ctx context.Context, informersStarted <-chan struct{}, informerFactory informerfactory.InformerFactory, ignoredResources map[schema.GroupResource]struct{}, resyncPeriod controller.ResyncPeriodFunc, replenishmentFunc ReplenishmentFunc, registry quota.Registry, updateFilter UpdateFilter) *QuotaMonitor {
	logger := klog.FromContext(ctx)
	return &QuotaMonitor{
		informersStarted: informersStarted,
		informerFactory:  informerFactory,
		ignoredResources: ignoredResources,
		resourceChanges: workqueue.NewTypedRateLimitingQueueWithConfig(
			workqueue.DefaultTypedControllerRateLimiter[replenishKey](),
			workqueue.TypedRateLimitingQueueConfig[replenishKey]{
				Logger: &logger,
				Name:   "resource_quota_controller_resource_changes",
			},
		),
		resyncPeriod:      resyncPeriod,
		replenishmentFunc: replenishmentFunc,
		registry:          registry,
		updateFilter:      updateFilter,
	}
}

// monitor runs a Controller with a local stop channel.
type monitor struct {
	controller cache.Controller

	// stopCh stops Controller. If stopCh is nil, the monitor is considered to be
	// not yet started.
	stopCh chan struct{}
}

// Run is intended to be called in a goroutine. Multiple calls of this is an
// error.
func (m *monitor) Run() {
	m.controller.RunWithContext(wait.ContextForChannel(m.stopCh))
}

type monitors map[schema.GroupVersionResource]*monitor

// UpdateFilter is a function that returns true if the update event should be added to the resourceChanges queue.
type UpdateFilter func(resource schema.GroupVersionResource, oldObj, newObj interface{}) bool

func (qm *QuotaMonitor) enqueueResourceChange(ctx context.Context, logger klog.Logger, resource schema.GroupVersionResource, eventType eventType, obj interface{}) {
	accessor, err := meta.Accessor(obj)
	if err != nil {
		utilruntime.HandleErrorWithContext(ctx, err, "Cannot access object")
		return
	}
	namespace := accessor.GetNamespace()
	if loggerV := logger.V(4); loggerV.Enabled() {
		loggerV.Info("QuotaMonitor enqueue object",
			"resource", resource.String(),
			"namespace", namespace,
			"name", accessor.GetName(),
			"uid", string(accessor.GetUID()),
			"eventType", eventType,
		)
	}
	qm.resourceChanges.Add(replenishKey{
		groupResource: resource.GroupResource(),
		namespace:     namespace,
	})
}

func (qm *QuotaMonitor) controllerFor(ctx context.Context, resource schema.GroupVersionResource) (informers.GenericInformer, error) {
	logger := klog.FromContext(ctx)

	handlers := cache.ResourceEventHandlerFuncs{
		UpdateFunc: func(oldObj, newObj interface{}) {
			if qm.updateFilter != nil && qm.updateFilter(resource, oldObj, newObj) {
				qm.enqueueResourceChange(ctx, logger, resource, updateEvent, newObj)
			}
		},
		DeleteFunc: func(obj interface{}) {
			// delta fifo may wrap the object in a cache.DeletedFinalStateUnknown, unwrap it
			if deletedFinalStateUnknown, ok := obj.(cache.DeletedFinalStateUnknown); ok {
				obj = deletedFinalStateUnknown.Obj
			}
			qm.enqueueResourceChange(ctx, logger, resource, deleteEvent, obj)
		},
	}
	shared, err := qm.informerFactory.ForResource(resource)
	if err == nil {
		logger.V(4).Info("QuotaMonitor using a shared informer", "resource", resource.String())
		resyncPeriod := qm.resyncPeriod()
		_, _ = shared.Informer().AddEventHandlerWithOptions(handlers, cache.HandlerOptions{
			Logger:       &logger,
			ResyncPeriod: &resyncPeriod,
		})
		return shared, nil
	}
	logger.V(4).Info("QuotaMonitor unable to use a shared informer", "resource", resource.String(), "err", err)

	// TODO: if we can share storage with garbage collector, it may make sense to support other resources
	// until that time, aggregated api servers will have to run their own controller to reconcile their own quota.
	return nil, fmt.Errorf("unable to monitor quota for resource %q", resource.String())
}

// SyncMonitors rebuilds the monitor set according to the supplied resources,
// creating or deleting monitors as necessary. It will return any error
// encountered, but will make an attempt to create a monitor for each resource
// instead of immediately exiting on an error. It may be called before or after
// Run. Monitors are NOT started as part of the sync. To ensure all existing
// monitors are started, call StartMonitors.
func (qm *QuotaMonitor) SyncMonitors(ctx context.Context, resources map[schema.GroupVersionResource]struct{}) error {
	logger := klog.FromContext(ctx)

	qm.monitorLock.Lock()
	defer qm.monitorLock.Unlock()

	toRemove := qm.monitors
	if toRemove == nil {
		toRemove = monitors{}
	}
	current := monitors{}
	var errs []error
	kept := 0
	added := 0
	for resource := range resources {
		if _, ok := qm.ignoredResources[resource.GroupResource()]; ok {
			continue
		}
		if m, ok := toRemove[resource]; ok {
			current[resource] = m
			delete(toRemove, resource)
			kept++
			continue
		}
		shared, err := qm.controllerFor(ctx, resource)
		if err != nil {
			errs = append(errs, fmt.Errorf("couldn't start monitor for resource %q: %v", resource, err))
			continue
		}
		c := shared.Informer().GetController()

		// check if we need to create an evaluator for this resource (if none previously registered)
		evaluator := qm.registry.Get(resource.GroupResource())
		if evaluator == nil {
			listerFunc := generic.ListerFuncForResourceFunc(qm.informerFactory.ForResource)
			listResourceFunc := generic.ListResourceUsingListerFunc(listerFunc, resource)
			baseEval := generic.NewObjectCountEvaluator(resource.GroupResource(), listResourceFunc, "")
			evaluator = newFastObjectCountEvaluator(baseEval, shared.Informer().GetIndexer(), shared.Informer().HasSynced, "")
			qm.registry.Add(evaluator)
			logger.Info("QuotaMonitor created object count evaluator", "resource", resource.GroupResource())
		} else if alias, isLegacyCount := legacyObjectCountAliases[resource]; isLegacyCount {
			if _, alreadyFast := evaluator.(*fastObjectCountEvaluator); !alreadyFast {
				countName := generic.ObjectCountQuotaResourceNameFor(resource.GroupResource())
				if len(evaluator.MatchingResources([]v1.ResourceName{countName, alias})) == 2 {
					qm.registry.Add(newFastObjectCountEvaluator(evaluator, shared.Informer().GetIndexer(), shared.Informer().HasSynced, alias))
				}
			}
		}

		// track the monitor
		current[resource] = &monitor{controller: c}
		added++
	}
	qm.monitors = current

	for _, monitor := range toRemove {
		if monitor.stopCh != nil {
			close(monitor.stopCh)
		}
	}

	logger.V(4).Info("quota synced monitors", "added", added, "kept", kept, "removed", len(toRemove))
	// NewAggregate returns nil if errs is 0-length
	return utilerrors.NewAggregate(errs)
}

// StartMonitors ensures the current set of monitors are running. Any newly
// started monitors will also cause shared informers to be started.
//
// If called before Run, StartMonitors does nothing (as there is no stop channel
// to support monitor/informer execution).
func (qm *QuotaMonitor) StartMonitors(ctx context.Context) {
	qm.monitorLock.Lock()
	defer qm.monitorLock.Unlock()

	if !qm.running {
		return
	}

	// we're waiting until after the informer start that happens once all the controllers are initialized.  This ensures
	// that they don't get unexpected events on their work queues.
	<-qm.informersStarted

	monitors := qm.monitors
	started := 0
	for _, monitor := range monitors {
		if monitor.stopCh == nil {
			if started == 0 {
				qm.informerFactory.Start(qm.stopCh)
			}
			monitor.stopCh = make(chan struct{})
			qm.monitorWG.Go(monitor.Run)
			started++
		}
	}
	klog.FromContext(ctx).V(4).Info("QuotaMonitor finished starting monitors", "new", started, "total", len(monitors))
}

// IsSynced returns true if any monitors exist AND all those monitors'
// controllers HasSynced functions return true. This means IsSynced could return
// true at one time, and then later return false if all monitors were
// reconstructed.
func (qm *QuotaMonitor) IsSynced(ctx context.Context) bool {
	logger := klog.FromContext(ctx)

	qm.monitorLock.RLock()
	defer qm.monitorLock.RUnlock()

	if len(qm.monitors) == 0 {
		logger.V(4).Info("quota monitor not synced: no monitors")
		return false
	}

	for resource, monitor := range qm.monitors {
		if !monitor.controller.HasSynced() {
			logger.V(4).Info("quota monitor not synced", "resource", resource)
			return false
		}
	}
	return true
}

// Run sets the stop channel and starts monitor execution until stopCh is
// closed. Any running monitors will be stopped before Run returns.
func (qm *QuotaMonitor) Run(ctx context.Context) {
	defer utilruntime.HandleCrashWithContext(ctx)

	logger := klog.FromContext(ctx)
	logger.Info("QuotaMonitor running")

	// Set up the stop channel.
	qm.monitorLock.Lock()
	qm.stopCh = ctx.Done()
	qm.running = true
	qm.monitorLock.Unlock()

	// Start monitors and begin change processing until the stop channel is closed.
	qm.StartMonitors(ctx)

	var wg sync.WaitGroup
	defer func() {
		logger.Info("QuotaMonitor stopping")
		qm.resourceChanges.ShutDown()
		wg.Wait()
	}()

	wg.Go(func() {
		wait.UntilWithContext(ctx, qm.runProcessResourceChanges, 1*time.Second)
	})

	// Keep running until cancelled.
	<-ctx.Done()

	// Stop any running monitors.
	qm.monitorLock.Lock()
	defer qm.monitorLock.Unlock()
	// Mark as not running so that no new monitors can be started.
	// Not doing this here could cause goroutine leaks and deadlocks since it would make it possible for startMonitors
	// to proceed and start new monitors after stopMonitors has been called.
	qm.running = false
	monitors := qm.monitors
	stopped := 0
	for _, monitor := range monitors {
		if monitor.stopCh != nil {
			stopped++
			close(monitor.stopCh)
		}
	}
	qm.monitors = nil
	qm.monitorWG.Wait()
	logger.Info("QuotaMonitor stopped monitors", "stopped", stopped, "total", len(monitors))
}

func (qm *QuotaMonitor) runProcessResourceChanges(ctx context.Context) {
	for qm.processResourceChanges(ctx) {
	}
}

// Dequeueing a coalesced replenishment key from resourceChanges to process
func (qm *QuotaMonitor) processResourceChanges(ctx context.Context) bool {
	item, quit := qm.resourceChanges.Get()
	if quit {
		return false
	}
	defer qm.resourceChanges.Done(item)
	if loggerV := klog.FromContext(ctx).V(4); loggerV.Enabled() {
		loggerV.Info("QuotaMonitor process replenishment",
			"resource", item.groupResource.String(),
			"namespace", item.namespace,
		)
	}
	qm.replenishmentFunc(ctx, item.groupResource, item.namespace)
	return true
}

var legacyObjectCountAliases = map[schema.GroupVersionResource]v1.ResourceName{
	v1.SchemeGroupVersion.WithResource("configmaps"):             v1.ResourceConfigMaps,
	v1.SchemeGroupVersion.WithResource("resourcequotas"):         v1.ResourceQuotas,
	v1.SchemeGroupVersion.WithResource("replicationcontrollers"): v1.ResourceReplicationControllers,
	v1.SchemeGroupVersion.WithResource("secrets"):                v1.ResourceSecrets,
}

type indexCounter interface {
	ByIndexCount(indexName, indexedValue string) (int, error)
}

// fastObjectCountEvaluator accelerates generic object-count UsageStats by counting
// namespace-indexed entries directly in the informer's indexer in O(1) without per-object
// slice materialization, Usage map allocations, or repeated quota.Add merges.
type fastObjectCountEvaluator struct {
	quota.Evaluator
	resourceName v1.ResourceName
	alias        v1.ResourceName
	indexer      cache.Indexer
	hasSyncedFn  func() bool
	synced       atomic.Bool
}

func newFastObjectCountEvaluator(base quota.Evaluator, indexer cache.Indexer, hasSynced func() bool, alias v1.ResourceName) quota.Evaluator {
	if base == nil || indexer == nil {
		return base
	}
	return &fastObjectCountEvaluator{
		Evaluator:    base,
		resourceName: generic.ObjectCountQuotaResourceNameFor(base.GroupResource()),
		alias:        alias,
		indexer:      indexer,
		hasSyncedFn:  hasSynced,
	}
}

func (f *fastObjectCountEvaluator) isSynced() bool {
	if f.synced.Load() {
		return true
	}
	if f.hasSyncedFn == nil || f.hasSyncedFn() {
		f.synced.Store(true)
		return true
	}
	return false
}

func (f *fastObjectCountEvaluator) MatchingResources(input []v1.ResourceName) []v1.ResourceName {
	var matched []v1.ResourceName
	var seenCount, seenAlias bool
	for _, r := range input {
		if r == f.resourceName && !seenCount {
			seenCount = true
			matched = append(matched, r)
		} else if f.alias != "" && r == f.alias && !seenAlias {
			seenAlias = true
			matched = append(matched, r)
		}
	}
	return matched
}

func (f *fastObjectCountEvaluator) UsageStats(options quota.UsageStatsOptions) (quota.UsageStats, error) {
	if len(options.Scopes) > 0 || options.ScopeSelector != nil || !f.isSynced() {
		return f.Evaluator.UsageStats(options)
	}
	var count int
	var err error
	if counter, ok := f.indexer.(indexCounter); ok {
		count, err = counter.ByIndexCount(cache.NamespaceIndex, options.Namespace)
	} else {
		var objs []interface{}
		objs, err = f.indexer.ByIndex(cache.NamespaceIndex, options.Namespace)
		count = len(objs)
	}
	if err != nil {
		return f.Evaluator.UsageStats(options)
	}

	capHint := len(options.Resources)
	if count > 0 {
		extra := 1
		if f.alias != "" {
			extra = 2
		}
		if capHint < extra {
			capHint = extra
		}
	}
	used := make(v1.ResourceList, capHint)
	for _, r := range options.Resources {
		used[r] = resource.Quantity{Format: resource.DecimalSI}
	}
	if count > 0 {
		q := *resource.NewQuantity(int64(count), resource.DecimalSI)
		used[f.resourceName] = q
		if f.alias != "" {
			used[f.alias] = q
		}
	}
	return quota.UsageStats{Used: used}, nil
}
