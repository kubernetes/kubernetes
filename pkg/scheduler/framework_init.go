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

package scheduler

import (
	"context"
	"errors"
	"fmt"
	"time"

	"k8s.io/apiserver/pkg/util/feature"
	"k8s.io/client-go/informers"
	clientset "k8s.io/client-go/kubernetes"
	"k8s.io/client-go/tools/cache"
	draapi "k8s.io/dynamic-resource-allocation/api"
	"k8s.io/dynamic-resource-allocation/deviceclass/extendedresourcecache"
	resourceslicetracker "k8s.io/dynamic-resource-allocation/resourceslice/tracker"
	"k8s.io/klog/v2"
	configv1 "k8s.io/kube-scheduler/config/v1"
	fwk "k8s.io/kube-scheduler/framework"
	"k8s.io/kubernetes/pkg/features"
	schedulerapi "k8s.io/kubernetes/pkg/scheduler/apis/config"
	"k8s.io/kubernetes/pkg/scheduler/apis/config/scheme"
	apidispatcher "k8s.io/kubernetes/pkg/scheduler/backend/api_dispatcher"
	internalcache "k8s.io/kubernetes/pkg/scheduler/backend/cache"
	apicalls "k8s.io/kubernetes/pkg/scheduler/framework/api_calls"
	frameworkplugins "k8s.io/kubernetes/pkg/scheduler/framework/plugins"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/dynamicresources"
	plfeature "k8s.io/kubernetes/pkg/scheduler/framework/plugins/feature"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/gangscheduling"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/nodevolumelimits"
	"k8s.io/kubernetes/pkg/scheduler/framework/preemption"
	frameworkruntime "k8s.io/kubernetes/pkg/scheduler/framework/runtime"
	"k8s.io/kubernetes/pkg/scheduler/metrics"
	"k8s.io/kubernetes/pkg/scheduler/profile"
	"k8s.io/kubernetes/pkg/scheduler/util/assumecache"
)

// FrameworkComponents holds the shared scheduler dependencies that span across
// all framework profiles, the scheduling queue, and event handlers.
//
// It decouples the initialization of cluster-state caches and DRA/extender
// managers from the per-profile framework wiring, allowing synthetic callers
// and simulation harnesses to construct profiles without redundant shared state.
type FrameworkComponents struct {
	// cache stores cluster state shared across framework profiles, scheduling queue,
	// and event handlers.
	cache internalcache.Cache

	extenders []fwk.Extender

	// APIDispatcher is non-nil when the SchedulerAsyncAPICalls feature gate is enabled.
	apiDispatcher   *apidispatcher.APIDispatcher
	metricsRecorder *metrics.MetricAsyncRecorder

	// DRA components required for registering event handlers.
	resourceClaimCache   *assumecache.AssumeCache
	resourceSliceTracker *resourceslicetracker.Tracker
	draManager           *dynamicresources.DefaultDRAManager

	// registeredHandlers holds the informer event handler registrations created
	// by FrameworkComponents so callers can wait for their initial sync.
	registeredHandlers []cache.ResourceEventHandlerRegistration

	// podGroupHierarchyTracker tracks the known pods of each PodGroup and the ready child
	// groups of each CompositePodGroup.
	// Nil unless GenericWorkload feature gate is enabled.
	podGroupHierarchyTracker *gangscheduling.HierarchyTracker

	client          clientset.Interface
	informerFactory informers.SharedInformerFactory
	options         schedulerOptions
}

var defaultComponentsOptions = schedulerOptions{
	parallelism:         defaultSchedulerOptions.parallelism,
	applyDefaultProfile: defaultSchedulerOptions.applyDefaultProfile,
}

// NewFrameworkComponents initializes the shared dependencies required across
// scheduler framework profiles for standalone consumers, including registering
// required informer event handlers (such as ExtendedResourceCache on the
// DeviceClasses informer when DRAExtendedResource is enabled).
//
// Callers must invoke NewFrameworkComponents before starting the shared
// informer factory so that any required informers are registered prior to Start().
//
// This func calls metrics.Register(), which registers all scheduler metrics in the global legacyregistry.
// Callers must not invoke metrics.InitMetrics() because reassigning the package-level metric variables
// causes a data race.
func NewFrameworkComponents(ctx context.Context, client clientset.Interface, informerFactory informers.SharedInformerFactory, opts ...Option) (*FrameworkComponents, error) {
	options := defaultComponentsOptions
	for _, opt := range opts {
		opt(&options)
	}

	metrics.Register()

	comps, err := newFrameworkComponents(ctx, client, informerFactory, options)
	if err != nil {
		return nil, err
	}

	// Register extendedResourceCache on the DeviceClasses informer.
	if feature.DefaultFeatureGate.Enabled(features.DRAExtendedResource) {
		logger := klog.FromContext(ctx)
		erCache := comps.draManager.DeviceClassResolver().(*extendedresourcecache.ExtendedResourceCache)
		reg, err := informerFactory.Resource().V1().DeviceClasses().Informer().AddEventHandlerWithOptions(
			erCache,
			cache.HandlerOptions{Logger: &logger},
		)
		if err != nil {
			comps.resourceSliceTracker.Stop()
			return nil, fmt.Errorf("couldn't add event handler for DeviceClass extendedResourceCache: %w", err)
		}
		comps.registeredHandlers = append(comps.registeredHandlers, reg)
	}

	comps.start(ctx)
	return comps, nil
}

// newFrameworkComponents initializes the shared dependencies required across
// scheduler framework profiles. Unlike NewFrameworkComponents, it does not
// register ExtendedResourceCache on the DeviceClasses informer, because
// scheduler.New chains its own event handler onto the cache first.
//
// Callers must invoke comps.start(ctx) once fallible initialization succeeds
// to start the background metrics recorder and scheduler cache loops.
// Callers outside package scheduler must use the exported NewFrameworkComponents.
func newFrameworkComponents(ctx context.Context,
	client clientset.Interface,
	informerFactory informers.SharedInformerFactory,
	options schedulerOptions,
) (*FrameworkComponents, error) {
	logger := klog.FromContext(ctx)

	if options.applyDefaultProfile {
		var versionedCfg configv1.KubeSchedulerConfiguration
		scheme.Scheme.Default(&versionedCfg)
		cfg := schedulerapi.KubeSchedulerConfiguration{}
		if err := scheme.Scheme.Convert(&versionedCfg, &cfg, nil); err != nil {
			return nil, err
		}
		options.profiles = cfg.Profiles
	}

	extenders, err := buildExtenders(logger, options.extenders, options.profiles)
	if err != nil {
		return nil, fmt.Errorf("couldn't build extenders: %w", err)
	}

	resourceClaimInformer := informerFactory.Resource().V1().ResourceClaims().Informer()
	resourceClaimCache := assumecache.NewAssumeCache(logger, resourceClaimInformer, "ResourceClaim", "", nil)
	sliceInformer := draapi.NewInformerForResourceSlice(informerFactory)
	resourceSliceTrackerOpts := resourceslicetracker.Options{
		EnableDeviceTaintRules:   feature.DefaultFeatureGate.Enabled(features.DRADeviceTaintRules),
		EnableConsumableCapacity: feature.DefaultFeatureGate.Enabled(features.DRAConsumableCapacity),
		SliceLister:              draapi.NewResourceSliceLister(sliceInformer.GetIndexer()),
		SliceInformer:            sliceInformer,
		KubeClient:               client,
	}
	// If device taint rules are disabled, the additional informers are not needed and
	// the tracker turns into a simple wrapper around the slice informer.
	if resourceSliceTrackerOpts.EnableDeviceTaintRules {
		resourceSliceTrackerOpts.TaintInformer = informerFactory.Resource().V1().DeviceTaintRules()
	}
	resourceSliceTracker, err := resourceslicetracker.StartTracker(ctx, resourceSliceTrackerOpts)
	if err != nil {
		return nil, fmt.Errorf("couldn't start resource slice tracker: %w", err)
	}
	draManager := dynamicresources.NewDRAManager(ctx, resourceClaimCache, resourceSliceTracker, informerFactory)

	registeredHandlers := []cache.ResourceEventHandlerRegistration{
		resourceSliceTracker,
		draManager.ClaimHandlerRegistration(),
	}

	var apiDispatcher *apidispatcher.APIDispatcher
	if feature.DefaultFeatureGate.Enabled(features.SchedulerAsyncAPICalls) {
		apiDispatcher = apidispatcher.New(client, int(options.parallelism), apicalls.Relevances)
	}

	var podGroupHierarchyTracker *gangscheduling.HierarchyTracker
	if feature.DefaultFeatureGate.Enabled(features.GenericWorkload) {
		podGroupHierarchyTracker = gangscheduling.NewHierarchyTracker(feature.DefaultFeatureGate.Enabled(features.CompositePodGroup))
	}

	return &FrameworkComponents{
		extenders:                extenders,
		apiDispatcher:            apiDispatcher,
		resourceClaimCache:       resourceClaimCache,
		resourceSliceTracker:     resourceSliceTracker,
		draManager:               draManager,
		registeredHandlers:       registeredHandlers,
		podGroupHierarchyTracker: podGroupHierarchyTracker,
		client:                   client,
		informerFactory:          informerFactory,
		options:                  options,
	}, nil
}

// start initializes the background components whose goroutines run until ctx
// is canceled. Calling this after all fallible setup completes ensures
// initialization errors do not leak those goroutines.
func (c *FrameworkComponents) start(ctx context.Context) {
	c.metricsRecorder = metrics.NewMetricsAsyncRecorder(1000, time.Second, ctx.Done())
	c.cache = internalcache.New(
		ctx,
		c.apiDispatcher,
		feature.DefaultFeatureGate.Enabled(features.GenericWorkload),
		feature.DefaultFeatureGate.Enabled(features.CompositePodGroup),
	)
}

// GetCache returns the shared scheduler cache instance.
func (c *FrameworkComponents) GetCache() internalcache.Cache {
	return c.cache
}

// WaitForHandlersSync waits for all informer event handlers registered by
// FrameworkComponents (such as DRA caches and trackers) to finish processing
// their initial informer lists.
func (c *FrameworkComponents) WaitForHandlersSync(ctx context.Context) error {
	return waitForHandlersSync(ctx, c.registeredHandlers)
}

// NewFrameworkMap builds the map of scheduling framework profiles from the
// resolved configurations and shared components.
//
// It must run at least once before the informer factory is started because
// plugin initialization instantiates informers (such as CSINodes) and registers
// informer indexers (such as DynamicResources's podResourceClaimIndex) that
// cannot be added after Start().
//
// snapshot is injected into every framework profile as its SharedLister;
// Scheduler passes the scheduler's internal cache snapshot, while library
// consumers may inject custom snapshots for testing or simulation.
//
// opts allows callers to pass additional framework options (such as custom
// PreemptionManager or other runtime options) to customize the framework.
//
// Callers that invoke NewFrameworkMap multiple times against the same
// FrameworkComponents must call Close on discarded profile maps to release
// per-profile plugin resources.
func NewFrameworkMap(
	ctx context.Context,
	c *FrameworkComponents,
	recorderFactory profile.RecorderFactory,
	snapshot *internalcache.Snapshot,
	opts ...frameworkruntime.Option,
) (profile.Map, error) {
	registry := frameworkplugins.NewInTreeRegistry()
	if err := registry.Merge(c.options.frameworkOutOfTreeRegistry); err != nil {
		return nil, err
	}
	csiManager := nodevolumelimits.NewCSIManager(
		c.informerFactory.Storage().V1().CSINodes().Lister())

	baseOpts := []frameworkruntime.Option{
		frameworkruntime.WithComponentConfigVersion(c.options.componentConfigVersion),
		frameworkruntime.WithClientSet(c.client),
		frameworkruntime.WithKubeConfig(c.options.kubeConfig),
		frameworkruntime.WithInformerFactory(c.informerFactory),
		frameworkruntime.WithSharedDRAManager(c.draManager.WithIsolatedInFlightAllocations()),
		frameworkruntime.WithSharedPodGroupHierarchyTracker(c.podGroupHierarchyTracker),
		frameworkruntime.WithSnapshotSharedLister(snapshot),
		frameworkruntime.WithMutableSnapshotLister(snapshot),
		frameworkruntime.WithCaptureProfile(frameworkruntime.CaptureProfile(c.options.frameworkCapturer)),
		frameworkruntime.WithParallelism(int(c.options.parallelism)),
		frameworkruntime.WithExtenders(c.extenders),
		frameworkruntime.WithMetricsRecorder(c.metricsRecorder),
		frameworkruntime.WithWaitingPods(frameworkruntime.NewWaitingPodsMap()),
		frameworkruntime.WithPodsInPreBind(frameworkruntime.NewPodsInPreBindMap()),
		frameworkruntime.WithAPIDispatcher(c.apiDispatcher),
		frameworkruntime.WithSharedCSIManager(csiManager),
		frameworkruntime.WithPodGroupManager(c.cache),
		frameworkruntime.WithMaxBatchAge(c.options.maxBatchAge),
		frameworkruntime.WithPreemptionManager(func(fh fwk.Handle) fwk.PreemptionManager {
			return preemption.NewPreemptionManager(fh, plfeature.NewSchedulerFeaturesFromGates(feature.DefaultFeatureGate))
		}),
	}
	opts = append(baseOpts, opts...)

	profiles, err := profile.NewMap(ctx, c.options.profiles, registry, recorderFactory, opts...)
	if err != nil {
		return nil, fmt.Errorf("initializing profiles: %w", err)
	}
	if len(profiles) == 0 {
		return nil, errors.New("at least one profile is required")
	}

	return profiles, nil
}
