/*
Copyright 2014 The Kubernetes Authors.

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
	"reflect"
	"sync"
	"sync/atomic"
	"time"

	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/runtime/schema"
	utilerrors "k8s.io/apimachinery/pkg/util/errors"
	utilruntime "k8s.io/apimachinery/pkg/util/runtime"
	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/apimachinery/pkg/util/wait"
	quota "k8s.io/apiserver/pkg/quota/v1"
	"k8s.io/client-go/discovery"
	coreinformers "k8s.io/client-go/informers/core/v1"
	corev1client "k8s.io/client-go/kubernetes/typed/core/v1"
	corelisters "k8s.io/client-go/listers/core/v1"
	"k8s.io/client-go/tools/cache"
	"k8s.io/client-go/util/workqueue"
	"k8s.io/controller-manager/pkg/informerfactory"
	"k8s.io/klog/v2"
	"k8s.io/kubernetes/pkg/controller"
)

const maxEvalCacheEntries = 4096

// trackingRegistry wraps a quota.Registry to monotonically track Add/Remove mutations
// so the controller's lazy ResourceName -> Evaluator cache can invalidate in O(1) without allocations.
type trackingRegistry struct {
	quota.Registry
	version atomic.Uint64
}

func (r *trackingRegistry) Add(e quota.Evaluator) {
	r.Registry.Add(e)
	r.version.Add(1)
}

func (r *trackingRegistry) Remove(e quota.Evaluator) {
	r.Registry.Remove(e)
	r.version.Add(1)
}

// NamespacedResourcesFunc knows how to discover namespaced resources.
type NamespacedResourcesFunc func() ([]*metav1.APIResourceList, error)

// ReplenishmentFunc is a signal that a resource changed in specified namespace
// that may require quota to be recalculated.
type ReplenishmentFunc func(ctx context.Context, groupResource schema.GroupResource, namespace string)

// ControllerOptions holds options for creating a quota controller
type ControllerOptions struct {
	// Must have authority to list all quotas, and update quota status
	QuotaClient corev1client.ResourceQuotasGetter
	// Shared informer for resource quotas
	ResourceQuotaInformer coreinformers.ResourceQuotaInformer
	// Controls full recalculation of quota usage
	ResyncPeriod controller.ResyncPeriodFunc
	// Maintains evaluators that know how to calculate usage for group resource
	Registry quota.Registry
	// Discover list of supported resources on the server.
	DiscoveryFunc NamespacedResourcesFunc
	// A function that returns the list of resources to ignore
	IgnoredResourcesFunc func() map[schema.GroupResource]struct{}
	// InformersStarted knows if informers were started.
	InformersStarted <-chan struct{}
	// InformerFactory interfaces with informers.
	InformerFactory informerfactory.InformerFactory
	// Controls full resync of objects monitored for replenishment.
	ReplenishmentResyncPeriod controller.ResyncPeriodFunc
	// Filters update events so we only enqueue the ones where we know quota will change
	UpdateFilter UpdateFilter
}

// Controller is responsible for tracking quota usage status in the system
type Controller struct {
	// Must have authority to list all resources in the system, and update quota status
	rqClient corev1client.ResourceQuotasGetter
	// A lister/getter of resource quota objects
	rqLister corelisters.ResourceQuotaLister
	// A list of functions that return true when their caches have synced
	informerSyncedFuncs []cache.InformerSynced
	// ResourceQuota objects that need to be synchronized
	queue workqueue.TypedRateLimitingInterface[string]
	// missingUsageQueue holds objects that are missing the initial usage information
	missingUsageQueue workqueue.TypedRateLimitingInterface[string]
	// To allow injection of syncUsage for testing.
	syncHandler func(ctx context.Context, key string) error
	// function that controls full recalculation of quota usage
	resyncPeriod controller.ResyncPeriodFunc
	// knows how to calculate usage
	registry quota.Registry
	// knows how to monitor all the resources tracked by quota and trigger replenishment
	quotaMonitor *QuotaMonitor
	// controls the workers that process quotas
	// this lock is acquired to control write access to the monitors and ensures that all
	// monitors are synced before the controller can process quotas.
	workerLock sync.RWMutex

	// dirtyLock guards pending targeted replenishment state per quota key.
	dirtyLock sync.Mutex
	dirtyGRs  map[string]sets.Set[schema.GroupResource]
	fullSync  sets.Set[string]

	// evalCacheLock guards lazy memoization of ResourceName -> matching evaluators.
	evalCacheLock    sync.RWMutex
	evalCacheVersion uint64
	evalCacheAll     []quota.Evaluator
	evalCache        map[v1.ResourceName][]quota.Evaluator
}

// NewController creates a quota controller with specified options
func NewController(ctx context.Context, options *ControllerOptions) (*Controller, error) {
	logger := klog.FromContext(ctx)

	registry := options.Registry
	if registry != nil {
		if _, ok := registry.(*trackingRegistry); !ok {
			tr := &trackingRegistry{Registry: registry}
			tr.version.Store(1)
			registry = tr
		}
	}

	// build the resource quota controller
	rq := &Controller{
		rqClient:            options.QuotaClient,
		rqLister:            options.ResourceQuotaInformer.Lister(),
		informerSyncedFuncs: []cache.InformerSynced{options.ResourceQuotaInformer.Informer().HasSynced},
		queue: workqueue.NewTypedRateLimitingQueueWithConfig(
			workqueue.DefaultTypedControllerRateLimiter[string](),
			workqueue.TypedRateLimitingQueueConfig[string]{
				Logger: &logger,
				Name:   "resourcequota_primary",
			},
		),
		missingUsageQueue: workqueue.NewTypedRateLimitingQueueWithConfig(
			workqueue.DefaultTypedControllerRateLimiter[string](),
			workqueue.TypedRateLimitingQueueConfig[string]{
				Logger: &logger,
				Name:   "resourcequota_priority",
			},
		),
		resyncPeriod: options.ResyncPeriod,
		registry:     registry,
		dirtyGRs:     make(map[string]sets.Set[schema.GroupResource]),
		fullSync:     sets.New[string](),
		evalCache:    make(map[v1.ResourceName][]quota.Evaluator),
	}
	// set the synchronization handler
	rq.syncHandler = rq.syncResourceQuotaFromKey

	resyncPeriod := rq.resyncPeriod()
	_, _ = options.ResourceQuotaInformer.Informer().AddEventHandlerWithOptions(
		cache.ResourceEventHandlerFuncs{
			AddFunc: func(obj interface{}) {
				rq.addQuota(logger, obj)
			},
			UpdateFunc: func(old, cur interface{}) {
				// We are only interested in observing updates to quota.spec to drive updates to quota.status.
				// We ignore all updates to quota.Status because they are all driven by this controller.
				// IMPORTANT:
				// We do not use this function to queue up a full quota recalculation.  To do so, would require
				// us to enqueue all quota.Status updates, and since quota.Status updates involve additional queries
				// that cannot be backed by a cache and result in a full query of a namespace's content, we do not
				// want to pay the price on spurious status updates.  As a result, we have a separate routine that is
				// responsible for enqueue of all resource quotas when doing a full resync (enqueueAll)
				oldResourceQuota := old.(*v1.ResourceQuota)
				curResourceQuota := cur.(*v1.ResourceQuota)
				if quota.Equals(oldResourceQuota.Spec.Hard, curResourceQuota.Spec.Hard) {
					return
				}
				rq.addQuota(logger, curResourceQuota)
			},
			// This will enter the sync loop and no-op, because the controller has been deleted from the store.
			// Note that deleting a controller immediately after scaling it to 0 will not work. The recommended
			// way of achieving this is by performing a `stop` operation on the controller.
			DeleteFunc: func(obj interface{}) {
				rq.enqueueResourceQuota(logger, obj)
			},
		},
		cache.HandlerOptions{
			Logger:       &logger,
			ResyncPeriod: &resyncPeriod,
		},
	)

	if options.DiscoveryFunc != nil {
		qm := NewMonitor(
			ctx,
			options.InformersStarted,
			options.InformerFactory,
			options.IgnoredResourcesFunc(),
			options.ReplenishmentResyncPeriod,
			rq.replenishQuota,
			rq.registry,
			options.UpdateFilter,
		)

		rq.quotaMonitor = qm

		// do initial quota monitor setup.  If we have a discovery failure here, it's ok. We'll discover more resources when a later sync happens.
		resources, err := GetQuotableResources(options.DiscoveryFunc)
		if discovery.IsGroupDiscoveryFailedError(err) {
			utilruntime.HandleErrorWithContext(ctx, err, "Initial discovery check failure, continuing and counting on future sync update")
		} else if err != nil {
			return nil, err
		}

		if err = qm.SyncMonitors(ctx, resources); err != nil {
			utilruntime.HandleErrorWithContext(ctx, err, "Initial monitor sync has error")
		}

		// only start quota once all informers synced
		rq.informerSyncedFuncs = append(rq.informerSyncedFuncs, func() bool {
			return qm.IsSynced(ctx)
		})
	}

	return rq, nil
}

// enqueueAll is called at the fullResyncPeriod interval to force a full recalculation of quota usage statistics
func (rq *Controller) enqueueAll(ctx context.Context) {
	logger := klog.FromContext(ctx)
	defer logger.V(4).Info("Resource quota controller queued all resource quota for full calculation of usage")
	rqs, err := rq.rqLister.List(labels.Everything())
	if err != nil {
		utilruntime.HandleErrorWithContext(ctx, err, "Unable to enqueue all - error listing resource quotas")
		return
	}
	for i := range rqs {
		key, err := controller.KeyFunc(rqs[i])
		if err != nil {
			utilruntime.HandleErrorWithContext(ctx, err, "Couldn't get key for object", "object", klog.KObj(rqs[i]))
			continue
		}
		rq.markFullSync(key)
		rq.queue.Add(key)
	}
}

// obj could be an *v1.ResourceQuota, or a DeletionFinalStateUnknown marker item.
func (rq *Controller) enqueueResourceQuota(logger klog.Logger, obj interface{}) {
	key, err := controller.KeyFunc(obj)
	if err != nil {
		logger.Error(err, "Couldn't get key", "object", obj)
		return
	}
	rq.markFullSync(key)
	rq.queue.Add(key)
}

func (rq *Controller) addQuota(logger klog.Logger, obj interface{}) {
	key, err := controller.KeyFunc(obj)
	if err != nil {
		logger.Error(err, "Couldn't get key", "object", obj)
		return
	}

	resourceQuota := obj.(*v1.ResourceQuota)
	rq.markFullSync(key)

	// if we declared an intent that is not yet captured in status (prioritize it)
	if !quota.Equals(resourceQuota.Spec.Hard, resourceQuota.Status.Hard) {
		rq.missingUsageQueue.Add(key)
		return
	}

	// if we declared a constraint that has no usage (which this controller can calculate, prioritize it)
	for constraint := range resourceQuota.Status.Hard {
		if _, usageFound := resourceQuota.Status.Used[constraint]; !usageFound {
			if len(rq.matchingEvaluatorsForResource(constraint)) > 0 {
				rq.missingUsageQueue.Add(key)
				return
			}
		}
	}

	// no special priority, go in normal recalc queue
	rq.queue.Add(key)
}

func (rq *Controller) markFullSync(key string) {
	rq.dirtyLock.Lock()
	if rq.fullSync == nil {
		rq.fullSync = sets.New[string]()
	}
	rq.fullSync.Insert(key)
	delete(rq.dirtyGRs, key)
	rq.dirtyLock.Unlock()
}

func (rq *Controller) markDirtyGR(key string, gr schema.GroupResource) {
	rq.dirtyLock.Lock()
	if rq.fullSync.Has(key) {
		rq.dirtyLock.Unlock()
		return
	}
	if rq.dirtyGRs == nil {
		rq.dirtyGRs = make(map[string]sets.Set[schema.GroupResource])
	}
	grs := rq.dirtyGRs[key]
	if grs == nil {
		grs = sets.New(gr)
		rq.dirtyGRs[key] = grs
	} else {
		grs.Insert(gr)
	}
	rq.dirtyLock.Unlock()
}

func (rq *Controller) consumeDirtyState(key string) (bool, sets.Set[schema.GroupResource]) {
	rq.dirtyLock.Lock()
	defer rq.dirtyLock.Unlock()
	if rq.fullSync.Has(key) {
		rq.fullSync.Delete(key)
		delete(rq.dirtyGRs, key)
		return true, nil
	}
	if grs, ok := rq.dirtyGRs[key]; ok {
		delete(rq.dirtyGRs, key)
		return false, grs
	}
	// Default to full sync when no targeted replenishment state was recorded (e.g. direct syncResourceQuota calls).
	return true, nil
}

func (rq *Controller) clearDirtyState(key string) {
	rq.dirtyLock.Lock()
	rq.fullSync.Delete(key)
	delete(rq.dirtyGRs, key)
	rq.dirtyLock.Unlock()
}

func (rq *Controller) matchingEvaluatorsForResource(resName v1.ResourceName) []quota.Evaluator {
	if rq.registry == nil {
		return nil
	}
	tr, tracked := rq.registry.(*trackingRegistry)
	if !tracked {
		one := []v1.ResourceName{resName}
		var matched []quota.Evaluator
		for _, eval := range rq.registry.List() {
			if len(eval.MatchingResources(one)) > 0 {
				matched = append(matched, eval)
			}
		}
		return matched
	}

	ver := tr.version.Load()
	rq.evalCacheLock.RLock()
	if rq.evalCacheVersion == ver {
		if cached, ok := rq.evalCache[resName]; ok {
			rq.evalCacheLock.RUnlock()
			return cached
		}
	}
	rq.evalCacheLock.RUnlock()

	rq.evalCacheLock.Lock()
	defer rq.evalCacheLock.Unlock()

	ver = tr.version.Load()
	if rq.evalCacheVersion != ver || rq.evalCache == nil || len(rq.evalCache) >= maxEvalCacheEntries {
		rq.evalCacheVersion = ver
		rq.evalCacheAll = rq.registry.List()
		rq.evalCache = make(map[v1.ResourceName][]quota.Evaluator, 32)
	} else if cached, ok := rq.evalCache[resName]; ok {
		return cached
	}

	one := []v1.ResourceName{resName}
	var matched []quota.Evaluator
	for _, eval := range rq.evalCacheAll {
		if len(eval.MatchingResources(one)) > 0 {
			matched = append(matched, eval)
		}
	}
	rq.evalCache[resName] = matched
	return matched
}

func (rq *Controller) evaluatorMatchesResourceList(gr schema.GroupResource, resources v1.ResourceList) bool {
	for resName := range resources {
		for _, eval := range rq.matchingEvaluatorsForResource(resName) {
			if eval.GroupResource() == gr {
				return true
			}
		}
	}
	return false
}

// worker runs a worker thread that just dequeues items, processes them, and marks them done.
func (rq *Controller) worker(queue workqueue.TypedRateLimitingInterface[string]) func(context.Context) {
	workFunc := func(ctx context.Context) bool {
		key, quit := queue.Get()
		if quit {
			return true
		}
		defer queue.Done(key)

		rq.workerLock.RLock()
		defer rq.workerLock.RUnlock()

		logger := klog.FromContext(ctx)
		logger = klog.LoggerWithValues(logger, "queueKey", key)
		ctx = klog.NewContext(ctx, logger)

		err := rq.syncHandler(ctx, key)
		if err == nil {
			queue.Forget(key)
			return false
		}

		utilruntime.HandleErrorWithContext(ctx, err, "Error processing resource quota work item")
		queue.AddRateLimited(key)

		return false
	}

	return func(ctx context.Context) {
		for {
			if quit := workFunc(ctx); quit {
				klog.FromContext(ctx).Info("resource quota controller worker shutting down")
				return
			}
		}
	}
}

// Run begins quota controller using the specified number of workers
func (rq *Controller) Run(ctx context.Context, workers int) {
	defer utilruntime.HandleCrashWithContext(ctx)

	logger := klog.FromContext(ctx)
	logger.Info("Starting resource quota controller")

	var wg sync.WaitGroup
	defer func() {
		logger.Info("Shutting down resource quota controller")
		rq.missingUsageQueue.ShutDown()
		rq.queue.ShutDown()
		wg.Wait()
	}()

	if rq.quotaMonitor != nil {
		wg.Go(func() {
			rq.quotaMonitor.Run(ctx)
		})
	}

	if !cache.WaitForNamedCacheSyncWithContext(ctx, rq.informerSyncedFuncs...) {
		return
	}

	// the workers that chug through the quota calculation backlog
	for i := 0; i < workers; i++ {
		wg.Go(func() {
			wait.UntilWithContext(ctx, rq.worker(rq.queue), time.Second)
		})
		wg.Go(func() {
			wait.UntilWithContext(ctx, rq.worker(rq.missingUsageQueue), time.Second)
		})
	}

	// the timer for how often we do a full recalculation across all quotas
	if rq.resyncPeriod() > 0 {
		wg.Go(func() {
			wait.UntilWithContext(ctx, rq.enqueueAll, rq.resyncPeriod())
		})
	} else {
		logger.Info("periodic quota controller resync disabled")
	}

	<-ctx.Done()
}

// syncResourceQuotaFromKey syncs a quota key
func (rq *Controller) syncResourceQuotaFromKey(ctx context.Context, key string) (err error) {
	startTime := time.Now()

	logger := klog.FromContext(ctx)
	logger = klog.LoggerWithValues(logger, "key", key)

	defer func() {
		logger.V(4).Info("Finished syncing resource quota", "key", key, "duration", time.Since(startTime))
	}()

	namespace, name, err := cache.SplitMetaNamespaceKey(key)
	if err != nil {
		return err
	}
	resourceQuota, err := rq.rqLister.ResourceQuotas(namespace).Get(name)
	if errors.IsNotFound(err) {
		rq.clearDirtyState(key)
		logger.Info("Resource quota has been deleted", "key", key)
		return nil
	}
	if err != nil {
		logger.Error(err, "Unable to retrieve resource quota from store", "key", key)
		return err
	}
	return rq.syncResourceQuota(ctx, resourceQuota)
}

type evalWork struct {
	eval      quota.Evaluator
	resources []v1.ResourceName
}

func cloneResourceList(in v1.ResourceList) v1.ResourceList {
	out := make(v1.ResourceList, len(in))
	for k, v := range in {
		out[k] = v.DeepCopy()
	}
	return out
}

func (rq *Controller) calculateUsageForWork(
	namespace string,
	scopes []v1.ResourceQuotaScope,
	scopeSelector *v1.ScopeSelector,
	work map[schema.GroupResource]evalWork,
) (v1.ResourceList, []error) {
	if len(work) == 0 {
		return nil, nil
	}
	if len(work) == 1 {
		for _, w := range work {
			stats, err := w.eval.UsageStats(quota.UsageStatsOptions{
				Namespace:     namespace,
				Scopes:        scopes,
				Resources:     w.resources,
				ScopeSelector: scopeSelector,
			})
			if err != nil {
				return nil, []error{err}
			}
			return stats.Used, nil
		}
	}
	totalResources := 0
	for _, w := range work {
		totalResources += len(w.resources)
	}
	newUsage := make(v1.ResourceList, totalResources)
	var errs []error
	for _, w := range work {
		stats, err := w.eval.UsageStats(quota.UsageStatsOptions{
			Namespace:     namespace,
			Scopes:        scopes,
			Resources:     w.resources,
			ScopeSelector: scopeSelector,
		})
		if err != nil {
			errs = append(errs, err)
			continue
		}
		for k, v := range stats.Used {
			if existing, ok := newUsage[k]; ok {
				existing.Add(v)
				newUsage[k] = existing
			} else {
				newUsage[k] = v.DeepCopy()
			}
		}
	}
	return newUsage, errs
}

// syncResourceQuota runs a sync of resource quota status across all affected kinds (or all known kinds on full sync)
func (rq *Controller) syncResourceQuota(ctx context.Context, resourceQuota *v1.ResourceQuota) (err error) {
	key, keyErr := controller.KeyFunc(resourceQuota)
	isFullSync := true
	var dirtyGRs sets.Set[schema.GroupResource]
	if keyErr == nil {
		isFullSync, dirtyGRs = rq.consumeDirtyState(key)
	}

	// quota is dirty if any part of spec hard limits differs from the status hard limits
	statusLimitsDirty := !quota.Equals(resourceQuota.Spec.Hard, resourceQuota.Status.Hard)

	// dirty tracks if the usage status differs from the previous sync,
	// if so, we send a new usage with latest status
	// if this is our first sync, it will be dirty by default, since we need track usage
	dirty := statusLimitsDirty || resourceQuota.Status.Hard == nil || resourceQuota.Status.Used == nil

	hardLimits := resourceQuota.Spec.Hard

	// If any tracked hard limit with an active evaluator is missing from Status.Used, force a full recalculation.
	if !isFullSync && !dirty {
		for resName := range hardLimits {
			if _, ok := resourceQuota.Status.Used[resName]; !ok && len(rq.matchingEvaluatorsForResource(resName)) > 0 {
				isFullSync = true
				break
			}
		}
	}

	var work map[schema.GroupResource]evalWork
	targeted := !isFullSync && !dirty && len(dirtyGRs) > 0
	if targeted {
		work = make(map[schema.GroupResource]evalWork, len(dirtyGRs))
		for resName := range hardLimits {
			evals := rq.matchingEvaluatorsForResource(resName)
			if len(evals) == 0 {
				continue
			}
			affected := false
			for _, eval := range evals {
				if dirtyGRs.Has(eval.GroupResource()) {
					affected = true
					break
				}
			}
			if !affected {
				continue
			}
			// Include every evaluator responsible for resName so shared resource names are always summed accurately.
			for _, eval := range evals {
				gr := eval.GroupResource()
				w := work[gr]
				w.eval = eval
				w.resources = append(w.resources, resName)
				work[gr] = w
			}
		}
	} else {
		work = make(map[schema.GroupResource]evalWork, len(hardLimits))
		for resName := range hardLimits {
			for _, eval := range rq.matchingEvaluatorsForResource(resName) {
				gr := eval.GroupResource()
				w := work[gr]
				w.eval = eval
				w.resources = append(w.resources, resName)
				work[gr] = w
			}
		}
	}

	newUsage, errs := rq.calculateUsageForWork(
		resourceQuota.Namespace,
		resourceQuota.Spec.Scopes,
		resourceQuota.Spec.ScopeSelector,
		work,
	)

	// Fast exit when hard limits and status maps are already initialized and usage is unchanged,
	// avoiding map cloning and DeepCopy allocations on no-op replenishments and periodic resyncs.
	if !dirty {
		hasExtraKeys := len(resourceQuota.Status.Used) > len(hardLimits)
		if !hasExtraKeys {
			for k := range resourceQuota.Status.Used {
				if _, ok := hardLimits[k]; !ok {
					hasExtraKeys = true
					break
				}
			}
		}
		if !hasExtraKeys {
			usageChanged := false
			for k, newVal := range newUsage {
				if _, ok := hardLimits[k]; !ok {
					continue
				}
				oldVal, ok := resourceQuota.Status.Used[k]
				if !ok || oldVal.Cmp(newVal) != 0 {
					usageChanged = true
					break
				}
			}
			if !usageChanged {
				if len(errs) > 0 && keyErr == nil {
					rq.markFullSync(key)
				}
				return utilerrors.NewAggregate(errs)
			}
		}
	}

	// Build the merged, masked usage map without mutating resourceQuota.Status.Used or newUsage.
	used := make(v1.ResourceList, len(hardLimits))
	for k, value := range resourceQuota.Status.Used {
		if _, ok := hardLimits[k]; ok {
			used[k] = value.DeepCopy()
		}
	}
	for k, value := range newUsage {
		if _, ok := hardLimits[k]; ok {
			used[k] = value.DeepCopy()
		}
	}

	dirty = dirty || !quota.Equals(used, resourceQuota.Status.Used)

	// there was a change observed by this controller that requires we update quota
	if dirty {
		// Create a usage object that is based on the quota resource version that will handle updates
		// by default, we preserve the past usage observation, and set hard to the current spec
		usage := resourceQuota.DeepCopy()
		usage.Status = v1.ResourceQuotaStatus{
			Hard: cloneResourceList(hardLimits),
			Used: used,
		}
		_, err = rq.rqClient.ResourceQuotas(usage.Namespace).UpdateStatus(ctx, usage, metav1.UpdateOptions{})
		if err != nil {
			errs = append(errs, err)
		}
	}

	if len(errs) > 0 && keyErr == nil {
		// Ensure rate-limited retry performs a complete recalculation to self-heal after errors or conflicts.
		rq.markFullSync(key)
	}
	return utilerrors.NewAggregate(errs)
}

// replenishQuota is a replenishment function invoked by a controller to notify that a quota should be recalculated
func (rq *Controller) replenishQuota(ctx context.Context, groupResource schema.GroupResource, namespace string) {
	// check if the quota controller can evaluate this groupResource, if not, ignore it altogether...
	evaluator := rq.registry.Get(groupResource)
	if evaluator == nil {
		return
	}

	// check if this namespace even has a quota...
	resourceQuotas, err := rq.rqLister.ResourceQuotas(namespace).List(labels.Everything())
	if errors.IsNotFound(err) {
		utilruntime.HandleErrorWithContext(ctx, nil, "Quota controller could not find ResourceQuota associated with namespace", "namespace", namespace, "resyncPeriod", rq.resyncPeriod())
		return
	}
	if err != nil {
		utilruntime.HandleErrorWithContext(ctx, err, "Error checking to see if namespace has any ResourceQuota associated with it", "namespace", namespace)
		return
	}
	if len(resourceQuotas) == 0 {
		return
	}

	logger := klog.FromContext(ctx)

	// only queue those quotas that are tracking a resource associated with this kind.
	for i := range resourceQuotas {
		resourceQuota := resourceQuotas[i]
		if rq.evaluatorMatchesResourceList(groupResource, resourceQuota.Status.Hard) {
			key, err := controller.KeyFunc(resourceQuota)
			if err != nil {
				logger.Error(err, "Couldn't get key", "object", resourceQuota)
				continue
			}
			rq.markDirtyGR(key, groupResource)
			rq.queue.Add(key)
		}
	}
}

// Sync periodically resyncs the controller when new resources are observed from discovery.
func (rq *Controller) Sync(ctx context.Context, discoveryFunc NamespacedResourcesFunc, period time.Duration) {
	// Something has changed, so track the new state and perform a sync.
	oldResources := make(map[schema.GroupVersionResource]struct{})
	wait.UntilWithContext(ctx, func(ctx context.Context) {
		// Get the current resource list from discovery.
		newResources, err := GetQuotableResources(discoveryFunc)
		if err != nil {
			utilruntime.HandleErrorWithContext(ctx, err, "Error during resource discovery")

			if groupLookupFailures, isLookupFailure := discovery.GroupDiscoveryFailedErrorGroups(err); isLookupFailure && len(newResources) > 0 {
				// In partial discovery cases, preserve existing informers for resources in the failed groups, so resyncMonitors will only add informers for newly seen resources
				for k, v := range oldResources {
					if _, failed := groupLookupFailures[k.GroupVersion()]; failed {
						newResources[k] = v
					}
				}
			} else {
				// short circuit in non-discovery error cases or if discovery returned zero resources
				return
			}
		}

		logger := klog.FromContext(ctx)

		// Decide whether discovery has reported a change.
		if reflect.DeepEqual(oldResources, newResources) {
			logger.V(4).Info("no resource updates from discovery, skipping resource quota sync")
			return
		}

		// Ensure workers are paused to avoid processing events before informers
		// have resynced.
		rq.workerLock.Lock()
		defer rq.workerLock.Unlock()

		// Something has changed, so track the new state and perform a sync.
		if loggerV := logger.V(2); loggerV.Enabled() {
			loggerV.Info("syncing resource quota controller with updated resources from discovery", "diff", printDiff(oldResources, newResources))
		}

		// Perform the monitor resync and wait for controllers to report cache sync.
		if err := rq.resyncMonitors(ctx, newResources); err != nil {
			utilruntime.HandleErrorWithContext(ctx, err, "Failed to sync resource monitors")
			return
		}

		// at this point, we've synced the new resources to our monitors, so record that fact.
		oldResources = newResources

		// wait for caches to fill for a while (our sync period).
		// this protects us from deadlocks where available resources changed and one of our informer caches will never fill.
		// informers keep attempting to sync in the background, so retrying doesn't interrupt them.
		// the call to resyncMonitors on the reattempt will no-op for resources that still exist.
		if rq.quotaMonitor != nil {
			syncCtx, cancel := context.WithTimeout(ctx, period)
			defer cancel()

			if !cache.WaitForNamedCacheSyncWithContext(
				syncCtx,
				func() bool { return rq.quotaMonitor.IsSynced(ctx) },
			) {
				utilruntime.HandleErrorWithContext(ctx, nil, "Timed out waiting for quota monitor sync")
				return
			}
		}

		logger.V(2).Info("synced quota controller")
	}, period)
}

// printDiff returns a human-readable summary of what resources were added and removed
func printDiff(oldResources, newResources map[schema.GroupVersionResource]struct{}) string {
	removed := sets.NewString()
	for oldResource := range oldResources {
		if _, ok := newResources[oldResource]; !ok {
			removed.Insert(fmt.Sprintf("%+v", oldResource))
		}
	}
	added := sets.NewString()
	for newResource := range newResources {
		if _, ok := oldResources[newResource]; !ok {
			added.Insert(fmt.Sprintf("%+v", newResource))
		}
	}
	return fmt.Sprintf("added: %v, removed: %v", added.List(), removed.List())
}

// resyncMonitors starts or stops quota monitors as needed to ensure that all
// (and only) those resources present in the map are monitored.
func (rq *Controller) resyncMonitors(ctx context.Context, resources map[schema.GroupVersionResource]struct{}) error {
	if rq.quotaMonitor == nil {
		return nil
	}

	if err := rq.quotaMonitor.SyncMonitors(ctx, resources); err != nil {
		return err
	}
	rq.quotaMonitor.StartMonitors(ctx)
	return nil
}

// GetQuotableResources returns all resources that the quota system should recognize.
// It requires a resource supports the following verbs: 'create','list','delete'
// This function may return both results and an error.  If that happens, it means that the discovery calls were only
// partially successful.  A decision about whether to proceed or not is left to the caller.
func GetQuotableResources(discoveryFunc NamespacedResourcesFunc) (map[schema.GroupVersionResource]struct{}, error) {
	possibleResources, discoveryErr := discoveryFunc()
	if discoveryErr != nil && len(possibleResources) == 0 {
		return nil, fmt.Errorf("failed to discover resources: %v", discoveryErr)
	}
	quotableResources := discovery.FilteredBy(discovery.SupportsAllVerbs{Verbs: []string{"create", "list", "watch", "delete"}}, possibleResources)
	quotableGroupVersionResources, err := discovery.GroupVersionResources(quotableResources)
	if err != nil {
		return nil, fmt.Errorf("failed to parse resources: %v", err)
	}
	// return the original discovery error (if any) in addition to the list
	return quotableGroupVersionResources, discoveryErr
}
