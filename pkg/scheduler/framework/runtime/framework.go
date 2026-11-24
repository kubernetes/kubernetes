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

package runtime

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"reflect"
	"slices"
	"sort"
	"sync"
	"time"

	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/client-go/informers"
	clientset "k8s.io/client-go/kubernetes"
	restclient "k8s.io/client-go/rest"
	"k8s.io/client-go/tools/events"
	compbasemetrics "k8s.io/component-base/metrics"
	"k8s.io/component-helpers/resource"
	"k8s.io/component-helpers/scheduling/corev1"
	"k8s.io/klog/v2"
	fwk "k8s.io/kube-scheduler/framework"
	"k8s.io/kubernetes/pkg/features"
	"k8s.io/kubernetes/pkg/scheduler/apis/config"
	apidispatcher "k8s.io/kubernetes/pkg/scheduler/backend/api_dispatcher"
	"k8s.io/kubernetes/pkg/scheduler/framework"
	"k8s.io/kubernetes/pkg/scheduler/framework/parallelize"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/names"
	"k8s.io/kubernetes/pkg/scheduler/metrics"
)

const (
	// Specifies the maximum timeout a permit plugin can return.
	maxTimeout = 15 * time.Minute
)

// frameworkImpl is the component responsible for initializing and running scheduler
// plugins.
type frameworkImpl struct {
	registry                  Registry
	snapshotSharedLister      fwk.SharedLister
	mutableSnapshotLister     fwk.MutableSnapshotSharedLister
	waitingPods               *waitingPodsMap
	podsInPreBind             *podsInPreBindMap
	scorePluginWeight         map[string]int
	preEnqueuePlugins         []fwk.PreEnqueuePlugin
	enqueueExtensions         []fwk.EnqueueExtensions
	queueSortPlugins          []fwk.QueueSortPlugin
	preFilterPlugins          []fwk.PreFilterPlugin
	filterPlugins             []fwk.FilterPlugin
	postFilterPlugins         []fwk.PostFilterPlugin
	preScorePlugins           []fwk.PreScorePlugin
	scorePlugins              []fwk.ScorePlugin
	reservePlugins            []fwk.ReservePlugin
	preBindPlugins            []fwk.PreBindPlugin
	bindPlugins               []fwk.BindPlugin
	postBindPlugins           []fwk.PostBindPlugin
	permitPlugins             []fwk.PermitPlugin
	batchablePlugins          []fwk.SignPlugin
	podGroupPostFilterPlugins []fwk.PodGroupPostFilterPlugin
	rankNodesPlugins          []framework.RankNodesPlugin
	nominationExtensions      []framework.NominationExtensions
	victimExtensions          []framework.VictimExtensions
	pendingNominations        *pendingNominations
	// genericWorkloadEnabled is whether the GenericWorkload feature gate was
	// enabled when the plugins with NominationExtensions got collected.
	genericWorkloadEnabled bool

	placementGeneratePlugins   []fwk.PlacementGeneratePlugin
	placementFeasiblePlugins   []fwk.PlacementFeasiblePlugin
	placementScorePlugins      []fwk.PlacementScorePlugin
	placementScorePluginWeight map[string]int

	// pluginsMap contains all plugins, by name.
	pluginsMap map[string]fwk.Plugin

	resizePreFilterPlugins  []fwk.PreFilterPlugin
	resizeFilterPlugins     []fwk.FilterPlugin
	resizePostFilterPlugins []fwk.PostFilterPlugin
	resizePreScorePlugins   []fwk.PreScorePlugin
	resizeScorePlugins      []fwk.ScorePlugin
	resizeReservePlugins    []fwk.ReservePlugin
	resizePreBindPlugins    []fwk.PreBindPlugin
	resizeBindPlugins       []fwk.BindPlugin
	resizePostBindPlugins   []fwk.PostBindPlugin
	resizePermitPlugins     []fwk.PermitPlugin

	// Precomputed uint64 skip masks and unwrapped Score plugins/weights/metrics
	// populated by setInstrumentedPlugins/setResizePlugins.
	filterPluginBit    map[string]uint64
	preFilterPluginBit []uint64

	rawScorePlugins       []fwk.ScorePlugin
	scoreMetrics          []compbasemetrics.CounterMetric
	scoreWeights          []int
	rawResizeScorePlugins []fwk.ScorePlugin
	resizeScoreMetrics    []compbasemetrics.CounterMetric
	resizeScoreWeights    []int
	scorePluginBit        map[string]uint64
	preScorePluginBit     []uint64

	clientSet                      clientset.Interface
	kubeConfig                     *restclient.Config
	eventRecorder                  events.EventRecorderLogger
	informerFactory                informers.SharedInformerFactory
	sharedDRAManager               fwk.SharedDRAManager
	sharedPodGroupHierarchyTracker fwk.PodGroupHierarchyTracker
	podGroupManager                fwk.PodGroupManager
	logger                         klog.Logger

	sharedCSIManager fwk.CSIManager

	metricsRecorder               *metrics.MetricAsyncRecorder
	profileName                   string
	percentageOfNodesToScore      *int32
	percentageOfPlacementsToScore *int32

	extenders []fwk.Extender
	fwk.PodNominator
	fwk.PodActivator
	apiDispatcher *apidispatcher.APIDispatcher
	apiCacher     fwk.APICacher

	parallelizer fwk.Parallelizer

	preemptionManager fwk.PreemptionManager

	batch *OpportunisticBatch

	enableSignatures                                   bool
	enableInPlacePodVerticalScalingSchedulerPreemption bool
}

// extensionPoint encapsulates desired and applied set of plugins at a specific extension
// point. This is used to simplify iterating over all extension points supported by the
// frameworkImpl.
type extensionPoint struct {
	// the set of plugins to be configured at this extension point.
	plugins *config.PluginSet
	// a pointer to the slice storing plugins implementations that will run at this
	// extension point.
	slicePtr interface{}
}

func (f *frameworkImpl) getExtensionPoints(plugins *config.Plugins) []extensionPoint {
	return []extensionPoint{
		{&plugins.PreFilter, &f.preFilterPlugins},
		{&plugins.Filter, &f.filterPlugins},
		{&plugins.PostFilter, &f.postFilterPlugins},
		{&plugins.Reserve, &f.reservePlugins},
		{&plugins.PreScore, &f.preScorePlugins},
		{&plugins.Score, &f.scorePlugins},
		{&plugins.PreBind, &f.preBindPlugins},
		{&plugins.Bind, &f.bindPlugins},
		{&plugins.PostBind, &f.postBindPlugins},
		{&plugins.Permit, &f.permitPlugins},
		{&plugins.PreEnqueue, &f.preEnqueuePlugins},
		{&plugins.QueueSort, &f.queueSortPlugins},
		{&plugins.PlacementGenerate, &f.placementGeneratePlugins},
		{&plugins.PlacementScore, &f.placementScorePlugins},
		{&plugins.PlacementFeasible, &f.placementFeasiblePlugins},
		{&plugins.PodGroupPostFilter, &f.podGroupPostFilterPlugins},
	}
}

// Extenders returns the registered extenders.
func (f *frameworkImpl) Extenders() []fwk.Extender {
	return f.extenders
}

type frameworkOptions struct {
	componentConfigVersion         string
	clientSet                      clientset.Interface
	kubeConfig                     *restclient.Config
	eventRecorder                  events.EventRecorderLogger
	informerFactory                informers.SharedInformerFactory
	sharedDRAManager               fwk.SharedDRAManager
	sharedPodGroupHierarchyTracker fwk.PodGroupHierarchyTracker
	sharedCSIManager               fwk.CSIManager
	snapshotSharedLister           fwk.SharedLister
	mutableSnapshotLister          fwk.MutableSnapshotSharedLister
	metricsRecorder                *metrics.MetricAsyncRecorder
	podNominator                   fwk.PodNominator
	podActivator                   fwk.PodActivator
	extenders                      []fwk.Extender
	captureProfile                 CaptureProfile
	parallelizer                   parallelize.Parallelizer
	waitingPods                    *waitingPodsMap
	podsInPreBind                  *podsInPreBindMap
	apiDispatcher                  *apidispatcher.APIDispatcher
	podGroupManager                fwk.PodGroupManager
	maxBatchAge                    time.Duration
	logger                         *klog.Logger

	preemptionManagerFactory PreemptionManagerFactory
}

// Option for the frameworkImpl.
type Option func(*frameworkOptions)

// WithComponentConfigVersion sets the component config version to the
// KubeSchedulerConfiguration version used. The string should be the full
// scheme group/version of the external type we converted from (for example
// "kubescheduler.config.k8s.io/v1")
func WithComponentConfigVersion(componentConfigVersion string) Option {
	return func(o *frameworkOptions) {
		o.componentConfigVersion = componentConfigVersion
	}
}

// WithClientSet sets clientSet for the scheduling frameworkImpl.
func WithClientSet(clientSet clientset.Interface) Option {
	return func(o *frameworkOptions) {
		o.clientSet = clientSet
	}
}

// WithKubeConfig sets kubeConfig for the scheduling frameworkImpl.
func WithKubeConfig(kubeConfig *restclient.Config) Option {
	return func(o *frameworkOptions) {
		o.kubeConfig = kubeConfig
	}
}

// WithEventRecorder sets clientSet for the scheduling frameworkImpl.
func WithEventRecorder(recorder events.EventRecorderLogger) Option {
	return func(o *frameworkOptions) {
		o.eventRecorder = recorder
	}
}

// WithInformerFactory sets informer factory for the scheduling frameworkImpl.
func WithInformerFactory(informerFactory informers.SharedInformerFactory) Option {
	return func(o *frameworkOptions) {
		o.informerFactory = informerFactory
	}
}

// WithSharedDRAManager sets SharedDRAManager for the framework.
func WithSharedDRAManager(sharedDRAManager fwk.SharedDRAManager) Option {
	return func(o *frameworkOptions) {
		o.sharedDRAManager = sharedDRAManager
	}
}

// WithSharedPodGroupHierarchyTracker sets SharedPodGroupHierarchyTracker for the framework.
func WithSharedPodGroupHierarchyTracker(sharedPodGroupHierarchyTracker fwk.PodGroupHierarchyTracker) Option {
	return func(o *frameworkOptions) {
		o.sharedPodGroupHierarchyTracker = sharedPodGroupHierarchyTracker
	}
}

// WithSharedCSIManager sets SharedCSIManager for the framework.
func WithSharedCSIManager(sharedCSIManager fwk.CSIManager) Option {
	return func(o *frameworkOptions) {
		o.sharedCSIManager = sharedCSIManager
	}
}

// WithSnapshotSharedLister sets the SharedLister of the snapshot.
func WithSnapshotSharedLister(snapshotSharedLister fwk.SharedLister) Option {
	return func(o *frameworkOptions) {
		o.snapshotSharedLister = snapshotSharedLister
	}
}

// WithMutableSnapshotLister sets the MutableSnapshotLister.
func WithMutableSnapshotLister(mutableSnapshotLister fwk.MutableSnapshotSharedLister) Option {
	return func(o *frameworkOptions) {
		o.mutableSnapshotLister = mutableSnapshotLister
	}
}

// WithPodNominator sets podNominator for the scheduling frameworkImpl.
func WithPodNominator(nominator fwk.PodNominator) Option {
	return func(o *frameworkOptions) {
		o.podNominator = nominator
	}
}

func WithPodActivator(activator fwk.PodActivator) Option {
	return func(o *frameworkOptions) {
		o.podActivator = activator
	}
}

// WithExtenders sets extenders for the scheduling frameworkImpl.
func WithExtenders(extenders []fwk.Extender) Option {
	return func(o *frameworkOptions) {
		o.extenders = extenders
	}
}

// WithParallelism sets parallelism for the scheduling frameworkImpl.
func WithParallelism(parallelism int) Option {
	return func(o *frameworkOptions) {
		o.parallelizer = parallelize.NewParallelizer(parallelism)
	}
}

// WithAPIDispatcher sets API dispatcher for the scheduling frameworkImpl.
func WithAPIDispatcher(apiDispatcher *apidispatcher.APIDispatcher) Option {
	return func(o *frameworkOptions) {
		o.apiDispatcher = apiDispatcher
	}
}

// WithPodGroupManager sets the PodGroupManager for the scheduling frameworkImpl.
func WithPodGroupManager(podGroupManager fwk.PodGroupManager) Option {
	return func(o *frameworkOptions) {
		o.podGroupManager = podGroupManager
	}
}

// PreemptionManagerFactory defines a factory function to create a PreemptionManager given a Handle.
type PreemptionManagerFactory func(fh fwk.Handle) fwk.PreemptionManager

func WithPreemptionManager(f PreemptionManagerFactory) Option {
	return func(o *frameworkOptions) {
		o.preemptionManagerFactory = f
	}
}

// CaptureProfile is a callback to capture a finalized profile.
type CaptureProfile func(config.KubeSchedulerProfile)

// WithCaptureProfile sets a callback to capture the finalized profile.
func WithCaptureProfile(c CaptureProfile) Option {
	return func(o *frameworkOptions) {
		o.captureProfile = c
	}
}

// WithMetricsRecorder sets metrics recorder for the scheduling frameworkImpl.
func WithMetricsRecorder(r *metrics.MetricAsyncRecorder) Option {
	return func(o *frameworkOptions) {
		o.metricsRecorder = r
	}
}

// WithWaitingPods sets waitingPods for the scheduling frameworkImpl.
func WithWaitingPods(wp *waitingPodsMap) Option {
	return func(o *frameworkOptions) {
		o.waitingPods = wp
	}
}

// WithPodsInPreBind sets podsInPreBind for the scheduling frameworkImpl.
func WithPodsInPreBind(bp *podsInPreBindMap) Option {
	return func(o *frameworkOptions) {
		o.podsInPreBind = bp
	}
}

// WithLogger overrides the default logger from k8s.io/klog.
func WithLogger(logger klog.Logger) Option {
	return func(o *frameworkOptions) {
		o.logger = &logger
	}
}

// WithMaxBatchAge sets maxBatchAge for OpportunisticBatch.
func WithMaxBatchAge(maxBatchAge time.Duration) Option {
	return func(o *frameworkOptions) {
		o.maxBatchAge = maxBatchAge
	}
}

// defaultFrameworkOptions are applied when no option corresponding to those fields exist.
func defaultFrameworkOptions(stopCh <-chan struct{}) frameworkOptions {
	return frameworkOptions{
		metricsRecorder: metrics.NewMetricsAsyncRecorder(1000, time.Second, stopCh),
		parallelizer:    parallelize.NewParallelizer(parallelize.DefaultParallelism),
		maxBatchAge:     DefaultMaxBatchAge,
	}
}

var _ framework.Framework = &frameworkImpl{}
var _ framework.NominatedNodeNameGetter = &frameworkImpl{}

// NewFramework initializes plugins given the configuration and the registry.
//
// It creates background goroutines (for example, via defaultFrameworkOptions -> metrics.NewMetricsAsyncRecorder)
// which continue running until the context gets canceled. WaitForShutdown can be used to block
// until they have terminated.
func NewFramework(ctx context.Context, r Registry, profile *config.KubeSchedulerProfile, opts ...Option) (framework.Framework, error) {
	options := defaultFrameworkOptions(ctx.Done())
	for _, opt := range opts {
		opt(&options)
	}

	logger := klog.FromContext(ctx)
	if options.logger != nil {
		logger = *options.logger
	}
	f := &frameworkImpl{
		registry:                       r,
		snapshotSharedLister:           options.snapshotSharedLister,
		mutableSnapshotLister:          options.mutableSnapshotLister,
		sharedCSIManager:               options.sharedCSIManager,
		waitingPods:                    options.waitingPods,
		podsInPreBind:                  options.podsInPreBind,
		clientSet:                      options.clientSet,
		kubeConfig:                     options.kubeConfig,
		eventRecorder:                  options.eventRecorder,
		informerFactory:                options.informerFactory,
		sharedDRAManager:               options.sharedDRAManager,
		sharedPodGroupHierarchyTracker: options.sharedPodGroupHierarchyTracker,
		metricsRecorder:                options.metricsRecorder,
		extenders:                      options.extenders,
		PodNominator:                   options.podNominator,
		PodActivator:                   options.podActivator,
		apiDispatcher:                  options.apiDispatcher,
		podGroupManager:                options.podGroupManager,
		parallelizer:                   options.parallelizer,
		logger:                         logger,
		enableInPlacePodVerticalScalingSchedulerPreemption: utilfeature.DefaultFeatureGate.Enabled(features.InPlacePodVerticalScalingSchedulerPreemption),
	}

	if options.preemptionManagerFactory != nil {
		f.preemptionManager = options.preemptionManagerFactory(f)
	}

	if utilfeature.DefaultFeatureGate.Enabled(features.OpportunisticBatching) {
		f.batch = newOpportunisticBatch(f, utilfeature.DefaultFeatureGate.Enabled(features.GenericWorkload), options.maxBatchAge)
	}

	if len(f.extenders) > 0 {
		// Extender doesn't support any kind of requeueing feature like EnqueueExtensions in the scheduling framework.
		// We register a defaultEnqueueExtension to fwk.ExtenderName here.
		// And, in the scheduling cycle, when Extenders reject some Nodes and the pod ends up being unschedulable,
		// we put fwk.ExtenderName to pInfo.UnschedulablePlugins.
		f.enqueueExtensions = []fwk.EnqueueExtensions{&defaultEnqueueExtension{pluginName: framework.ExtenderName}}
	}

	if profile == nil {
		return f, nil
	}

	f.profileName = profile.SchedulerName
	f.percentageOfNodesToScore = profile.PercentageOfNodesToScore
	f.percentageOfPlacementsToScore = profile.PercentageOfPlacementsToScore
	if profile.Plugins == nil {
		return f, nil
	}

	// get needed plugins from config
	pg := f.pluginsNeeded(profile.Plugins)

	pluginConfig := make(map[string]runtime.Object, len(profile.PluginConfig))
	for i := range profile.PluginConfig {
		name := profile.PluginConfig[i].Name
		if _, ok := pluginConfig[name]; ok {
			return nil, fmt.Errorf("repeated config for plugin %s", name)
		}
		pluginConfig[name] = profile.PluginConfig[i].Args
	}
	outputProfile := config.KubeSchedulerProfile{
		SchedulerName:                 f.profileName,
		PercentageOfNodesToScore:      f.percentageOfNodesToScore,
		PercentageOfPlacementsToScore: f.percentageOfPlacementsToScore,
		Plugins:                       profile.Plugins,
		PluginConfig:                  make([]config.PluginConfig, 0, len(pg)),
	}

	f.pluginsMap = make(map[string]fwk.Plugin)
	for name, factory := range r {
		// initialize only needed plugins.
		if !pg.Has(name) {
			continue
		}

		args := pluginConfig[name]
		if args != nil {
			outputProfile.PluginConfig = append(outputProfile.PluginConfig, config.PluginConfig{
				Name: name,
				Args: args,
			})
		}
		p, err := factory(ctx, args, f)
		if err != nil {
			return nil, fmt.Errorf("initializing plugin %q: %w", name, err)
		}
		f.pluginsMap[name] = p

		f.fillEnqueueExtensions(p)
	}
	f.fillNominationExtensions()

	// initialize plugins per individual extension points
	for _, e := range f.getExtensionPoints(profile.Plugins) {
		if err := updatePluginList(e.slicePtr, *e.plugins, f.pluginsMap); err != nil {
			return nil, err
		}
	}

	// initialize multiPoint plugins to their expanded extension points
	if len(profile.Plugins.MultiPoint.Enabled) > 0 {
		if err := f.expandMultiPointPlugins(logger, profile); err != nil {
			return nil, err
		}
	}

	if len(f.queueSortPlugins) != 1 {
		return nil, fmt.Errorf("only one queue sort plugin required for profile with scheduler name %q, but got %d", profile.SchedulerName, len(f.queueSortPlugins))
	}
	if len(f.bindPlugins) == 0 {
		return nil, fmt.Errorf("at least one bind plugin is needed for profile with scheduler name %q", profile.SchedulerName)
	}

	podScoreWeights, err := getValidScoreWeights(f, reflect.TypeFor[fwk.ScorePlugin](), append(profile.Plugins.Score.Enabled, profile.Plugins.MultiPoint.Enabled...))
	if err != nil {
		return nil, fmt.Errorf("score plugins: %w", err)
	}
	f.scorePluginWeight = podScoreWeights

	// Verifying the score weights again since Plugin.Name() could return a different
	// value from the one used in the configuration.
	for _, scorePlugin := range f.scorePlugins {
		if f.scorePluginWeight[scorePlugin.Name()] == 0 {
			return nil, fmt.Errorf("score plugin %q is not configured with weight", scorePlugin.Name())
		}
	}

	placementScoreWeights, err := getValidScoreWeights(f, reflect.TypeFor[fwk.PlacementScorePlugin](), append(profile.Plugins.PlacementScore.Enabled, profile.Plugins.MultiPoint.Enabled...))
	if err != nil {
		return nil, fmt.Errorf("placement score plugins: %w", err)
	}
	f.placementScorePluginWeight = placementScoreWeights

	// Verifying the placement score weights again since Plugin.Name() could return a different
	// value from the one used in the configuration.
	for _, placementScorePlugin := range f.placementScorePlugins {
		if f.placementScorePluginWeight[placementScorePlugin.Name()] == 0 {
			return nil, fmt.Errorf("placement score plugin %q is not configured with weight", placementScorePlugin.Name())
		}
	}

	if utilfeature.DefaultFeatureGate.Enabled(features.OpportunisticBatching) {
		f.computeBatchablePlugins()
	}

	// Put default preemption as the only RankNodesPlugin and check that all PostFilter
	// plugins are also enabled at PodGroupPostFilter, as PodGroups only run the latter.
	if utilfeature.DefaultFeatureGate.Enabled(features.GenericWorkload) {
		hasPodGroupPostFilter := slices.ContainsFunc(f.podGroupPostFilterPlugins, func(pl fwk.PodGroupPostFilterPlugin) bool {
			return pl.Name() == names.DefaultPreemption
		})
		hasReserve := slices.ContainsFunc(f.reservePlugins, func(pl fwk.ReservePlugin) bool {
			return pl.Name() == names.DefaultPreemption
		})
		if !hasPodGroupPostFilter {
			logger.V(2).Info("GenericWorkload is enabled, but default preemption PodGroupPostFilter plugin is not enabled. Node ranking will not be used.")
		} else if !hasReserve {
			logger.V(2).Info("GenericWorkload is enabled, but default preemption Reserve plugin is not enabled. Node ranking will not be used.")
		} else if rnp, ok := f.pluginsMap[names.DefaultPreemption].(framework.RankNodesPlugin); ok {
			f.rankNodesPlugins = append(f.rankNodesPlugins, rnp)
		} else {
			logger.V(2).Info("GenericWorkload is enabled, but default preemption plugin does not fulfill RankNodesPlugin interface. Node ranking will not be used.")
		}

		for _, pl := range f.postFilterPlugins {
			if !slices.ContainsFunc(f.podGroupPostFilterPlugins, func(pgpl fwk.PodGroupPostFilterPlugin) bool {
				return pgpl.Name() == pl.Name()
			}) {
				msg := "PostFilter plugin does not implement PodGroupPostFilterPlugin; it will not be run for PodGroups or CompositePodGroups"
				if _, ok := pl.(fwk.PodGroupPostFilterPlugin); ok {
					msg = "PostFilter plugin implements PodGroupPostFilterPlugin but is not enabled; it will not be run for PodGroups or CompositePodGroups"
				}
				logger.Error(nil, msg, "plugin", pl.Name(), "profile", f.profileName)
			}
		}
	}

	if options.captureProfile != nil {
		if len(outputProfile.PluginConfig) != 0 {
			sort.Slice(outputProfile.PluginConfig, func(i, j int) bool {
				return outputProfile.PluginConfig[i].Name < outputProfile.PluginConfig[j].Name
			})
		} else {
			outputProfile.PluginConfig = nil
		}
		options.captureProfile(outputProfile)
	}

	// Logs Enabled Plugins at each extension point, taking default plugins, given config, and multipoint into consideration
	logger.V(2).Info("the scheduler starts to work with those plugins", "Plugins", *f.ListPlugins())
	f.setInstrumentedPlugins()
	f.setResizePlugins()
	return f, nil
}

// WaitForShutdown waits for completion of all background goroutines of a framework
// instance created by NewFramework. The context given to NewFramework must be canceled
// to stop those background goroutines.
func WaitForShutdown(f framework.Framework) {
	if f.(*frameworkImpl).metricsRecorder != nil {
		<-f.(*frameworkImpl).metricsRecorder.IsStoppedCh
	}
}

// setInstrumentedPlugins initializes instrumented plugins from current plugins that frameworkImpl has.
func (f *frameworkImpl) setInstrumentedPlugins() {
	// Cache metric streams for prefilter and filter plugins.
	for i, pl := range f.preFilterPlugins {
		f.preFilterPlugins[i] = &instrumentedPreFilterPlugin{
			PreFilterPlugin: f.preFilterPlugins[i],
			metric:          metrics.PluginEvaluationTotal.WithLabelValues(pl.Name(), metrics.PreFilter, f.profileName),
		}
	}
	if len(f.filterPlugins) <= 64 {
		f.filterPluginBit = make(map[string]uint64, len(f.filterPlugins))
	} else {
		f.filterPluginBit = nil
	}
	for i, pl := range f.filterPlugins {
		if f.filterPluginBit != nil {
			f.filterPluginBit[pl.Name()] = uint64(1) << uint(i)
		}
		f.filterPlugins[i] = &instrumentedFilterPlugin{
			FilterPlugin: pl,
			metric:       metrics.PluginEvaluationTotal.WithLabelValues(pl.Name(), metrics.Filter, f.profileName),
		}
	}
	if f.filterPluginBit != nil {
		f.preFilterPluginBit = make([]uint64, len(f.preFilterPlugins))
		for i, pl := range f.preFilterPlugins {
			f.preFilterPluginBit[i] = f.filterPluginBit[pl.Name()]
		}
	} else {
		f.preFilterPluginBit = nil
	}

	// Cache metric streams for prescore and score plugins.
	for i, pl := range f.preScorePlugins {
		f.preScorePlugins[i] = &instrumentedPreScorePlugin{
			PreScorePlugin: f.preScorePlugins[i],
			metric:         metrics.PluginEvaluationTotal.WithLabelValues(pl.Name(), metrics.PreScore, f.profileName),
		}
	}
	f.rawScorePlugins = make([]fwk.ScorePlugin, len(f.scorePlugins))
	f.scoreMetrics = make([]compbasemetrics.CounterMetric, len(f.scorePlugins))
	f.scoreWeights = make([]int, len(f.scorePlugins))
	if len(f.scorePlugins) <= 64 {
		f.scorePluginBit = make(map[string]uint64, len(f.scorePlugins))
	} else {
		f.scorePluginBit = nil
	}
	for i, pl := range f.scorePlugins {
		m := metrics.PluginEvaluationTotal.WithLabelValues(pl.Name(), metrics.Score, f.profileName)
		f.rawScorePlugins[i] = pl
		f.scoreMetrics[i] = m
		f.scoreWeights[i] = f.scorePluginWeight[pl.Name()]
		if f.scorePluginBit != nil {
			f.scorePluginBit[pl.Name()] = uint64(1) << uint(i)
		}
		f.scorePlugins[i] = &instrumentedScorePlugin{
			ScorePlugin: pl,
			metric:      m,
		}
	}
	if f.scorePluginBit != nil {
		f.preScorePluginBit = make([]uint64, len(f.preScorePlugins))
		for i, pl := range f.preScorePlugins {
			f.preScorePluginBit[i] = f.scorePluginBit[pl.Name()]
		}
	} else {
		f.preScorePluginBit = nil
	}
}

// setResizePlugins populates the per-profile plugin lists used for deferred in-place pod resizes.
func (f *frameworkImpl) setResizePlugins() {
	f.resizePreFilterPlugins = relevantPlugins(f.preFilterPlugins, f.pluginsMap)
	f.resizeFilterPlugins = relevantPlugins(f.filterPlugins, f.pluginsMap)
	f.resizePostFilterPlugins = relevantPlugins(f.postFilterPlugins, f.pluginsMap)
	f.resizePreScorePlugins = relevantPlugins(f.preScorePlugins, f.pluginsMap)
	f.resizeScorePlugins = relevantPlugins(f.scorePlugins, f.pluginsMap)
	if len(f.rawScorePlugins) == len(f.scorePlugins) && len(f.scorePlugins) > 0 {
		f.rawResizeScorePlugins = nil
		f.resizeScoreMetrics = nil
		f.resizeScoreWeights = nil
		for i, pl := range f.scorePlugins {
			raw := fwk.Plugin(pl)
			if mapped, ok := f.pluginsMap[pl.Name()]; ok {
				raw = mapped
			}
			if framework.IsRelevantForPodResize(raw) {
				f.rawResizeScorePlugins = append(f.rawResizeScorePlugins, f.rawScorePlugins[i])
				f.resizeScoreMetrics = append(f.resizeScoreMetrics, f.scoreMetrics[i])
				f.resizeScoreWeights = append(f.resizeScoreWeights, f.scoreWeights[i])
			}
		}
	}
	f.resizeReservePlugins = relevantPlugins(f.reservePlugins, f.pluginsMap)
	f.resizePreBindPlugins = relevantPlugins(f.preBindPlugins, f.pluginsMap)
	f.resizeBindPlugins = relevantPlugins(f.bindPlugins, f.pluginsMap)
	f.resizePostBindPlugins = relevantPlugins(f.postBindPlugins, f.pluginsMap)
	f.resizePermitPlugins = relevantPlugins(f.permitPlugins, f.pluginsMap)
}

func relevantPlugins[T fwk.Plugin](plugins []T, pluginsMap map[string]fwk.Plugin) []T {
	var relevant []T
	for _, pl := range plugins {
		raw := fwk.Plugin(pl)
		if mapped, ok := pluginsMap[pl.Name()]; ok {
			raw = mapped
		}
		if framework.IsRelevantForPodResize(raw) {
			relevant = append(relevant, pl)
		}
	}
	return relevant
}

func (f *frameworkImpl) isPodResize(pod *v1.Pod) bool {
	return f.enableInPlacePodVerticalScalingSchedulerPreemption && pod != nil && len(pod.Spec.NodeName) > 0 && resource.IsPodResizeDeferred(pod)
}

func pluginsForPod[T fwk.Plugin](f *frameworkImpl, pod *v1.Pod, all, resize []T) []T {
	if f.isPodResize(pod) {
		return resize
	}
	return all
}

func (f *frameworkImpl) SetPodNominator(n fwk.PodNominator) {
	f.PodNominator = n
}

// NominatedNodeName implements framework.NominatedNodeNameGetter by delegating
// to the PodNominator. It falls back to pod.Status.NominatedNodeName if the
// PodNominator does not implement framework.NominatedNodeNameGetter.
func (f *frameworkImpl) NominatedNodeName(pod *v1.Pod) string {
	if nominator, ok := f.PodNominator.(framework.NominatedNodeNameGetter); ok {
		return nominator.NominatedNodeName(pod)
	}
	return pod.Status.NominatedNodeName
}

// TracksNominationInMemory implements framework.NominatedNodeNameGetter by
// delegating to the PodNominator. It returns false if the PodNominator does
// not implement framework.NominatedNodeNameGetter.
func (f *frameworkImpl) TracksNominationInMemory(pod *v1.Pod) bool {
	if nominator, ok := f.PodNominator.(framework.NominatedNodeNameGetter); ok {
		return nominator.TracksNominationInMemory(pod)
	}
	return false
}

func (f *frameworkImpl) SetPodActivator(a fwk.PodActivator) {
	f.PodActivator = a
}

func (f *frameworkImpl) SetAPICacher(c fwk.APICacher) {
	f.apiCacher = c
}

// Close closes each plugin, when they implement io.Closer interface.
func (f *frameworkImpl) Close() error {
	var errs []error
	for name, plugin := range f.pluginsMap {
		if closer, ok := plugin.(io.Closer); ok {
			err := closer.Close()
			if err != nil {
				errs = append(errs, fmt.Errorf("%s failed to close: %w", name, err))
				// We try to close all plugins even if we got errors from some.
			}
		}
	}
	return errors.Join(errs...)
}

// getValidScoreWeights makes sure that, between MultiPoint-Score plugin weights and individual Score
// plugin weights there is not an overflow of MaxTotalScore.
// pluginType is the type of the plugin for which it's valid to define weight, such as Score or PlacementScore.
func getValidScoreWeights(f *frameworkImpl, pluginType reflect.Type, plugins []config.Plugin) (map[string]int, error) {
	weights := make(map[string]int)
	var totalPriority int64
	for _, e := range plugins {
		pg := f.pluginsMap[e.Name]
		if !reflect.TypeOf(pg).Implements(pluginType) {
			continue
		}

		// We append MultiPoint plugins to the list of Score plugins. So if this plugin has already been
		// encountered, let the individual Score weight take precedence.
		if _, ok := weights[e.Name]; ok {
			continue
		}
		// a weight of zero is not permitted, plugins can be disabled explicitly
		// when configured.
		weights[e.Name] = int(e.Weight)
		if weights[e.Name] == 0 {
			weights[e.Name] = 1
		}

		// Checks totalPriority against MaxTotalScore to avoid overflow
		if int64(weights[e.Name])*fwk.MaxScore > fwk.MaxTotalScore-totalPriority {
			return nil, fmt.Errorf("total score of Score plugins could overflow")
		}
		totalPriority += int64(weights[e.Name]) * fwk.MaxScore
	}
	return weights, nil
}

type orderedSet struct {
	set         map[string]int
	list        []string
	deletionCnt int
}

func newOrderedSet() *orderedSet {
	return &orderedSet{set: make(map[string]int)}
}

func (os *orderedSet) insert(s string) {
	if os.has(s) {
		return
	}
	os.set[s] = len(os.list)
	os.list = append(os.list, s)
}

func (os *orderedSet) has(s string) bool {
	_, found := os.set[s]
	return found
}

func (os *orderedSet) delete(s string) {
	if i, found := os.set[s]; found {
		delete(os.set, s)
		os.list = append(os.list[:i-os.deletionCnt], os.list[i+1-os.deletionCnt:]...)
		os.deletionCnt++
	}
}

func (f *frameworkImpl) expandMultiPointPlugins(logger klog.Logger, profile *config.KubeSchedulerProfile) error {
	// initialize MultiPoint plugins
	for _, e := range f.getExtensionPoints(profile.Plugins) {
		plugins := reflect.ValueOf(e.slicePtr).Elem()
		pluginType := plugins.Type().Elem()
		// build enabledSet of plugins already registered via normal extension points
		// to check double registration
		enabledSet := newOrderedSet()
		for _, plugin := range e.plugins.Enabled {
			enabledSet.insert(plugin.Name)
		}

		disabledSet := sets.New[string]()
		for _, disabledPlugin := range e.plugins.Disabled {
			disabledSet.Insert(disabledPlugin.Name)
		}
		if disabledSet.Has("*") {
			logger.V(4).Info("Skipped MultiPoint expansion because all plugins are disabled for extension point", "extension", pluginType)
			continue
		}

		// track plugins enabled via multipoint separately from those enabled by specific extensions,
		// so that we can distinguish between double-registration and explicit overrides
		multiPointEnabled := newOrderedSet()
		overridePlugins := newOrderedSet()
		for _, ep := range profile.Plugins.MultiPoint.Enabled {
			pg, ok := f.pluginsMap[ep.Name]
			if !ok {
				return fmt.Errorf("%s %q does not exist", pluginType.Name(), ep.Name)
			}

			// if this plugin doesn't implement the type for the current extension we're trying to expand, skip
			if !reflect.TypeOf(pg).Implements(pluginType) {
				continue
			}

			// a plugin that's enabled via MultiPoint can still be disabled for specific extension points
			if disabledSet.Has(ep.Name) {
				logger.V(4).Info("Skipped disabled plugin for extension point", "plugin", ep.Name, "extension", pluginType)
				continue
			}

			// if this plugin has already been enabled by the specific extension point,
			// the user intent is to override the default plugin or make some other explicit setting.
			// Either way, discard the MultiPoint value for this plugin.
			// This maintains expected behavior for overriding default plugins (see https://github.com/kubernetes/kubernetes/pull/99582)
			if enabledSet.has(ep.Name) {
				overridePlugins.insert(ep.Name)
				logger.Info("MultiPoint plugin is explicitly re-configured; overriding", "plugin", ep.Name)
				continue
			}

			// if this plugin is already registered via MultiPoint, then this is
			// a double registration and an error in the config.
			if multiPointEnabled.has(ep.Name) {
				return fmt.Errorf("plugin %q already registered as %q", ep.Name, pluginType.Name())
			}

			// we only need to update the multipoint set, since we already have the specific extension set from above
			multiPointEnabled.insert(ep.Name)
		}

		// Reorder plugins. Here is the expected order:
		// - part 1: overridePlugins. Their order stay intact as how they're specified in regular extension point.
		// - part 2: multiPointEnabled - i.e., plugin defined in multipoint but not in regular extension point.
		// - part 3: other plugins (excluded by part 1 & 2) in regular extension point.
		newPlugins := reflect.New(reflect.TypeOf(e.slicePtr).Elem()).Elem()
		// part 1
		for _, name := range slices.Clone(enabledSet.list) {
			if overridePlugins.has(name) {
				newPlugins = reflect.Append(newPlugins, reflect.ValueOf(f.pluginsMap[name]))
				enabledSet.delete(name)
			}
		}
		// part 2
		for _, name := range multiPointEnabled.list {
			newPlugins = reflect.Append(newPlugins, reflect.ValueOf(f.pluginsMap[name]))
		}
		// part 3
		for _, name := range enabledSet.list {
			newPlugins = reflect.Append(newPlugins, reflect.ValueOf(f.pluginsMap[name]))
		}
		plugins.Set(newPlugins)
	}
	return nil
}

func shouldHaveEnqueueExtensions(p fwk.Plugin) bool {
	switch p.(type) {
	// Only PreEnqueue, PreFilter, Filter, Reserve, Permit and PlacementFeasible plugins can (should) have EnqueueExtensions.
	// See the comment of EnqueueExtensions for more detailed reason here.
	case fwk.PreEnqueuePlugin, fwk.PreFilterPlugin, fwk.FilterPlugin, fwk.ReservePlugin, fwk.PermitPlugin, fwk.PlacementFeasiblePlugin:
		return true
	}
	return false
}

func (f *frameworkImpl) fillEnqueueExtensions(p fwk.Plugin) {
	if !shouldHaveEnqueueExtensions(p) {
		// Ignore EnqueueExtensions from plugin which isn't PreEnqueue, PreFilter, Filter, Reserve, Permit and PlacementFeasible.
		return
	}

	ext, ok := p.(fwk.EnqueueExtensions)
	if !ok {
		// If interface EnqueueExtensions is not implemented, register the default enqueue extensions
		// to the plugin because we don't know which events the plugin is interested in.
		// This is to ensure backward compatibility.
		f.enqueueExtensions = append(f.enqueueExtensions, &defaultEnqueueExtension{pluginName: p.Name()})
		return
	}

	f.enqueueExtensions = append(f.enqueueExtensions, ext)
}

// defaultEnqueueExtension is used when a plugin does not implement EnqueueExtensions interface.
type defaultEnqueueExtension struct {
	pluginName string
}

func (p *defaultEnqueueExtension) Name() string { return p.pluginName }
func (p *defaultEnqueueExtension) EventsToRegister(_ context.Context) ([]fwk.ClusterEventWithHint, error) {
	// need to return all specific cluster events with framework.All action instead of wildcard event
	// because the returning values are used to register event handlers.
	// If we return the wildcard here, it won't affect the event handlers registered by the plugin
	// and some events may not be registered in the event handlers.
	return framework.UnrollWildCardResource(), nil
}

func updatePluginList(pluginList interface{}, pluginSet config.PluginSet, pluginsMap map[string]fwk.Plugin) error {
	plugins := reflect.ValueOf(pluginList).Elem()
	pluginType := plugins.Type().Elem()
	set := sets.New[string]()
	for _, ep := range pluginSet.Enabled {
		pg, ok := pluginsMap[ep.Name]
		if !ok {
			return fmt.Errorf("%s %q does not exist", pluginType.Name(), ep.Name)
		}

		if !reflect.TypeOf(pg).Implements(pluginType) {
			return fmt.Errorf("plugin %q does not extend %s plugin", ep.Name, pluginType.Name())
		}

		if set.Has(ep.Name) {
			return fmt.Errorf("plugin %q already registered as %q", ep.Name, pluginType.Name())
		}

		set.Insert(ep.Name)

		newPlugins := reflect.Append(plugins, reflect.ValueOf(pg))
		plugins.Set(newPlugins)
	}
	return nil
}

// PreEnqueuePlugins returns the registered preEnqueue plugins.
func (f *frameworkImpl) PreEnqueuePlugins() []fwk.PreEnqueuePlugin {
	return f.preEnqueuePlugins
}

// EnqueueExtensions returns the registered reenqueue plugins.
func (f *frameworkImpl) EnqueueExtensions() []fwk.EnqueueExtensions {
	return f.enqueueExtensions
}

// QueueSortFunc returns the function to sort entities in scheduling queue
func (f *frameworkImpl) QueueSortFunc() fwk.LessFunc {
	if f == nil {
		// If frameworkImpl is nil, simply keep their order unchanged.
		// NOTE: this is primarily for tests.
		return func(_, _ fwk.QueuedEntityInfo) bool { return false }
	}

	if len(f.queueSortPlugins) == 0 {
		panic("No QueueSort plugin is registered in the frameworkImpl.")
	}

	// Only one QueueSort plugin can be enabled.
	return f.queueSortPlugins[0].Less
}

// If any of our preFilter, filter, preScore or score plugins haven't
// implemented a signature, then disable the cache.
func (f *frameworkImpl) computeBatchablePlugins() {
	f.enableSignatures = true

	if len(f.extenders) > 0 {
		f.logger.Info("Disabling signatures for profile because it has extenders configured.",
			"profile", f.profileName)

		f.enableSignatures = false
	}

	// Get all plugins of compatible types.
	candidatePlugins := []fwk.Plugin{}
	for _, pl := range f.preFilterPlugins {
		candidatePlugins = append(candidatePlugins, pl)
	}
	for _, pl := range f.filterPlugins {
		candidatePlugins = append(candidatePlugins, pl)
	}
	for _, pl := range f.preScorePlugins {
		candidatePlugins = append(candidatePlugins, pl)
	}
	for _, pl := range f.scorePlugins {
		candidatePlugins = append(candidatePlugins, pl)
	}

	// Get signature elements from plugins.
	plugins := map[string]fwk.SignPlugin{}
	unsupportedPlugins := sets.New[string]()
	for _, pl := range candidatePlugins {
		if _, found := plugins[pl.Name()]; !found {
			if _, implements := pl.(fwk.SignPlugin); implements {
				f.batchablePlugins = append(f.batchablePlugins, pl.(fwk.SignPlugin))
				plugins[pl.Name()] = pl.(fwk.SignPlugin)
			} else {
				unsupportedPlugins.Insert(pl.Name())
				f.enableSignatures = false
			}
		}
	}

	if !f.enableSignatures {
		f.logger.Info("Disabling signatures for profile because plugins do not support it.",
			"profile", f.profileName, "plugins", unsupportedPlugins.UnsortedList())
	}
}

// SignPod returns a signature for a given pod. Any two pods with the same signature should get
// the same feasibility and scoring for the same set of nodes in the same state. If one or more plugins
// is unable to construct a signature for the pod, the result will be nil, which means
// there is no way to compare this pod against others, and will turn off a number of optimizations
// for this pod.
func (f *frameworkImpl) SignPod(ctx context.Context, pod *v1.Pod) fwk.PodSignature {
	logger := klog.FromContext(ctx)
	var status *fwk.Status

	startTime := time.Now()
	defer func() {
		f.metricsRecorder.ObserveFrameworkExtensionPointDurationAsync(metrics.Sign, status.Code().String(), f.profileName, metrics.SinceInSeconds(startTime))
	}()

	if !f.enableSignatures {
		return nil
	}

	sig := map[string]any{
		fwk.SchedulerNameSignerName: pod.Spec.SchedulerName,
	}

	for _, plugin := range f.batchablePlugins {
		startTime := time.Now()
		fragments, status := plugin.SignPod(ctx, pod)
		f.metricsRecorder.ObservePluginDurationAsync(metrics.Sign, plugin.Name(), status.Code().String(), metrics.SinceInSeconds(startTime))

		if !status.IsSuccess() {
			if status.Code() == fwk.Error {
				logger.Error(status.AsError(), "SignPod failed for plugin", "plugin", plugin.Name())
			}
			logger.V(5).Info("SignPod can't sign pod due to plugin", "plugin", plugin.Name(), "status", status)
			return nil
		}

		for _, elem := range fragments {
			sig[elem.Key] = elem.Value
		}
	}

	sigBytes, err := json.Marshal(sig)
	if err != nil {
		logger.Error(err, "SignPod failed to marshal signature object")
		return nil
	}

	return sigBytes
}

// RunRankNodesPlugins runs the set of configured RankNodes plugins.
// It returns the ranked nodes from the first plugin that returns a Success status,
// or a non-success Status if any plugin returns a status other than Success or Skip.
// If no plugin ranks the nodes (e.g., all return Skip or none are configured),
// it returns a nil slice and a nil Status.
func (f *frameworkImpl) RunRankNodesPlugins(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodes []fwk.NodeInfo) (_ []framework.NodeWithRank, status *fwk.Status) {
	startTime := time.Now()
	defer func() {
		metrics.FrameworkExtensionPointDuration.WithLabelValues(metrics.RankNodes, status.Code().String(), f.profileName).Observe(metrics.SinceInSeconds(startTime))
	}()
	logger := klog.FromContext(ctx)
	verboseLogs := logger.V(4).Enabled()
	if verboseLogs {
		logger = klog.LoggerWithName(logger, "RankNodes")
	}
	for _, pl := range f.rankNodesPlugins {
		ctx := ctx
		if verboseLogs {
			logger := klog.LoggerWithName(logger, pl.Name())
			ctx = klog.NewContext(ctx, logger)
		}
		rankedNodes, plStatus := f.runRankNodesPlugin(ctx, pl, state, pod, nodes)
		if plStatus.IsSkip() {
			continue
		}
		if plStatus.IsSuccess() {
			return rankedNodes, nil
		}
		if plStatus.IsError() {
			return nil, fwk.AsStatus(fmt.Errorf("running RankNodes plugin %q: %w", pl.Name(), plStatus.AsError())).WithPlugin(pl.Name())
		}
		return nil, fwk.AsStatus(fmt.Errorf("unexpected status code (%v) from RankNodes plugin %q: %v", plStatus.Code(), pl.Name(), plStatus.Message())).WithPlugin(pl.Name())
	}
	return nil, nil
}

func (f *frameworkImpl) runRankNodesPlugin(ctx context.Context, pl framework.RankNodesPlugin, state fwk.CycleState, pod *v1.Pod, nodes []fwk.NodeInfo) ([]framework.NodeWithRank, *fwk.Status) {
	if !state.ShouldRecordPluginMetrics() {
		return pl.RankNodes(ctx, state, pod, nodes)
	}
	startTime := time.Now()
	rankedNodes, status := pl.RankNodes(ctx, state, pod, nodes)
	f.metricsRecorder.ObservePluginDurationAsync(metrics.RankNodes, pl.Name(), status.Code().String(), metrics.SinceInSeconds(startTime))
	return rankedNodes, status
}

// RunPreFilterPlugins runs the set of configured PreFilter plugins. It returns
// *Status and its code is set to non-success if any of the plugins returns
// anything but Success/Skip.
// When it returns Skip status, returned PreFilterResult and other fields in status are just ignored,
// and coupled Filter plugin/PreFilterExtensions() will be skipped in this scheduling cycle.
// If a non-success status is returned, then the scheduling cycle is aborted.
func (f *frameworkImpl) RunPreFilterPlugins(ctx context.Context, state fwk.CycleState, pod *v1.Pod) (_ *fwk.PreFilterResult, status *fwk.Status, _ sets.Set[string]) {
	startTime := time.Now()
	skipPlugins := sets.New[string]()
	var skipMask uint64
	isResize := f.isPodResize(pod)
	preFilters := pluginsForPod(f, pod, f.preFilterPlugins, f.resizePreFilterPlugins)
	useMask := !isResize && f.filterPluginBit != nil && len(f.preFilterPluginBit) == len(preFilters)
	defer func() {
		state.SetSkipFilterPlugins(skipPlugins)
		if useMask {
			if cs, ok := state.(*framework.CycleState); ok {
				cs.SetSkipFilterMask(f, skipMask)
			}
		}
		metrics.FrameworkExtensionPointDuration.WithLabelValues(metrics.PreFilter, status.Code().String(), f.profileName).Observe(metrics.SinceInSeconds(startTime))
	}()
	nodes, err := f.SnapshotSharedLister().NodeInfos().List()
	if err != nil {
		return nil, fwk.AsStatus(fmt.Errorf("getting all nodes: %w", err)), nil
	}
	var result *fwk.PreFilterResult
	pluginsWithNodes := sets.New[string]()
	logger := klog.FromContext(ctx)
	verboseLogs := logger.V(4).Enabled()
	if verboseLogs {
		logger = klog.LoggerWithName(logger, "PreFilter")
	}
	var returnStatus *fwk.Status
	for i, pl := range preFilters {
		ctx := ctx
		if verboseLogs {
			logger := klog.LoggerWithName(logger, pl.Name())
			ctx = klog.NewContext(ctx, logger)
		}
		r, s := f.runPreFilterPlugin(ctx, pl, state, pod, nodes)
		if s.IsSkip() {
			skipPlugins.Insert(pl.Name())
			if useMask {
				skipMask |= f.preFilterPluginBit[i]
			}
			continue
		}
		if !s.IsSuccess() {
			s.SetPlugin(pl.Name())
			if s.Code() == fwk.UnschedulableAndUnresolvable {
				// In this case, the preemption shouldn't happen in this scheduling cycle.
				// So, no need to execute all PreFilter.
				return nil, s, nil
			}
			if s.Code() == fwk.Unschedulable {
				// In this case, the preemption should happen later in this scheduling cycle.
				// So we need to execute all PreFilter.
				// https://github.com/kubernetes/kubernetes/issues/119770
				returnStatus = s
				continue
			}
			return nil, fwk.AsStatus(fmt.Errorf("running PreFilter plugin %q: %w", pl.Name(), s.AsError())).WithPlugin(pl.Name()), nil
		}
		if !r.AllNodes() {
			pluginsWithNodes.Insert(pl.Name())
		}
		result = result.Merge(r)
		if !result.AllNodes() && len(result.NodeNames) == 0 {
			msg := fmt.Sprintf("node(s) didn't satisfy plugin(s) %v simultaneously", sets.List(pluginsWithNodes))
			if len(pluginsWithNodes) == 1 {
				msg = fmt.Sprintf("node(s) didn't satisfy plugin %v", sets.List(pluginsWithNodes)[0])
			}

			// When PreFilterResult filters out Nodes, the framework considers Nodes that are filtered out as getting "UnschedulableAndUnresolvable".
			return result, fwk.NewStatus(fwk.UnschedulableAndUnresolvable, msg), pluginsWithNodes
		}
	}
	return result, returnStatus, pluginsWithNodes
}

func (f *frameworkImpl) runPreFilterPlugin(ctx context.Context, pl fwk.PreFilterPlugin, state fwk.CycleState, pod *v1.Pod, nodes []fwk.NodeInfo) (*fwk.PreFilterResult, *fwk.Status) {
	if !state.ShouldRecordPluginMetrics() {
		return pl.PreFilter(ctx, state, pod, nodes)
	}
	startTime := time.Now()
	result, status := pl.PreFilter(ctx, state, pod, nodes)
	f.metricsRecorder.ObservePluginDurationAsync(metrics.PreFilter, pl.Name(), status.Code().String(), metrics.SinceInSeconds(startTime))
	return result, status
}

// RunPreFilterExtensionAddPod calls the AddPod interface for the set of configured
// PreFilter plugins. It returns directly if any of the plugins return any
// status other than Success.
func (f *frameworkImpl) RunPreFilterExtensionAddPod(
	ctx context.Context,
	state fwk.CycleState,
	podToSchedule *v1.Pod,
	podInfoToAdd fwk.PodInfo,
	nodeInfo fwk.NodeInfo,
) (status *fwk.Status) {
	logger := klog.FromContext(ctx)
	verboseLogs := logger.V(4).Enabled()
	if verboseLogs {
		logger = klog.LoggerWithName(logger, "PreFilterExtension")
	}
	skipPlugins := state.GetSkipFilterPlugins()
	hasSkips := len(skipPlugins) > 0
	isResize := f.isPodResize(podToSchedule)
	preFilters := pluginsForPod(f, podToSchedule, f.preFilterPlugins, f.resizePreFilterPlugins)
	var skipMask uint64
	useMask := false
	if hasSkips && !isResize && len(f.preFilterPluginBit) == len(preFilters) {
		if cs, ok := state.(*framework.CycleState); ok {
			if m, ok := cs.GetSkipFilterMask(f); ok {
				skipMask = m
				useMask = true
			}
		}
	}
	for i, pl := range preFilters {
		if pl.PreFilterExtensions() == nil {
			continue
		}
		if hasSkips {
			if useMask && f.preFilterPluginBit[i] != 0 {
				if skipMask&f.preFilterPluginBit[i] != 0 {
					continue
				}
			} else if skipPlugins.Has(pl.Name()) {
				continue
			}
		}
		ctx := ctx
		if verboseLogs {
			logger := klog.LoggerWithName(logger, pl.Name())
			ctx = klog.NewContext(ctx, logger)
		}
		status = f.runPreFilterExtensionAddPod(ctx, pl, state, podToSchedule, podInfoToAdd, nodeInfo)
		if !status.IsSuccess() {
			err := status.AsError()
			logger.Error(err, "Plugin failed", "pod", klog.KObj(podToSchedule), "node", klog.KObj(nodeInfo.Node()), "operation", "addPod", "plugin", pl.Name())
			return fwk.AsStatus(fmt.Errorf("running AddPod on PreFilter plugin %q: %w", pl.Name(), err))
		}
	}

	return nil
}

func (f *frameworkImpl) runPreFilterExtensionAddPod(ctx context.Context, pl fwk.PreFilterPlugin, state fwk.CycleState, podToSchedule *v1.Pod, podInfoToAdd fwk.PodInfo, nodeInfo fwk.NodeInfo) *fwk.Status {
	if !state.ShouldRecordPluginMetrics() {
		return pl.PreFilterExtensions().AddPod(ctx, state, podToSchedule, podInfoToAdd, nodeInfo)
	}
	startTime := time.Now()
	status := pl.PreFilterExtensions().AddPod(ctx, state, podToSchedule, podInfoToAdd, nodeInfo)
	f.metricsRecorder.ObservePluginDurationAsync(metrics.PreFilterExtensionAddPod, pl.Name(), status.Code().String(), metrics.SinceInSeconds(startTime))
	return status
}

// RunPreFilterExtensionRemovePod calls the RemovePod interface for the set of configured
// PreFilter plugins. It returns directly if any of the plugins return any
// status other than Success.
func (f *frameworkImpl) RunPreFilterExtensionRemovePod(
	ctx context.Context,
	state fwk.CycleState,
	podToSchedule *v1.Pod,
	podInfoToRemove fwk.PodInfo,
	nodeInfo fwk.NodeInfo,
) (status *fwk.Status) {
	logger := klog.FromContext(ctx)
	verboseLogs := logger.V(4).Enabled()
	if verboseLogs {
		logger = klog.LoggerWithName(logger, "PreFilterExtension")
	}
	skipPlugins := state.GetSkipFilterPlugins()
	hasSkips := len(skipPlugins) > 0
	isResize := f.isPodResize(podToSchedule)
	preFilters := pluginsForPod(f, podToSchedule, f.preFilterPlugins, f.resizePreFilterPlugins)
	var skipMask uint64
	useMask := false
	if hasSkips && !isResize && len(f.preFilterPluginBit) == len(preFilters) {
		if cs, ok := state.(*framework.CycleState); ok {
			if m, ok := cs.GetSkipFilterMask(f); ok {
				skipMask = m
				useMask = true
			}
		}
	}
	for i, pl := range preFilters {
		if pl.PreFilterExtensions() == nil {
			continue
		}
		if hasSkips {
			if useMask && f.preFilterPluginBit[i] != 0 {
				if skipMask&f.preFilterPluginBit[i] != 0 {
					continue
				}
			} else if skipPlugins.Has(pl.Name()) {
				continue
			}
		}
		ctx := ctx
		if verboseLogs {
			logger := klog.LoggerWithName(logger, pl.Name())
			ctx = klog.NewContext(ctx, logger)
		}
		status = f.runPreFilterExtensionRemovePod(ctx, pl, state, podToSchedule, podInfoToRemove, nodeInfo)
		if !status.IsSuccess() {
			err := status.AsError()
			var node *v1.Node
			if nodeInfo != nil {
				node = nodeInfo.Node()
			}
			logger.Error(err, "Plugin failed", "node", klog.KObj(node), "operation", "removePod", "plugin", pl.Name(), "pod", klog.KObj(podToSchedule))
			return fwk.AsStatus(fmt.Errorf("running RemovePod on PreFilter plugin %q: %w", pl.Name(), err))
		}
	}

	return nil
}

func (f *frameworkImpl) runPreFilterExtensionRemovePod(ctx context.Context, pl fwk.PreFilterPlugin, state fwk.CycleState, podToSchedule *v1.Pod, podInfoToRemove fwk.PodInfo, nodeInfo fwk.NodeInfo) *fwk.Status {
	if !state.ShouldRecordPluginMetrics() {
		return pl.PreFilterExtensions().RemovePod(ctx, state, podToSchedule, podInfoToRemove, nodeInfo)
	}
	startTime := time.Now()
	status := pl.PreFilterExtensions().RemovePod(ctx, state, podToSchedule, podInfoToRemove, nodeInfo)
	f.metricsRecorder.ObservePluginDurationAsync(metrics.PreFilterExtensionRemovePod, pl.Name(), status.Code().String(), metrics.SinceInSeconds(startTime))
	return status
}

// RunFilterPlugins runs the set of configured Filter plugins for pod on
// the given node. If any of these plugins doesn't return "Success", the
// given node is not suitable for running pod.
// Meanwhile, the failure message and status are set for the given node.
func (f *frameworkImpl) RunFilterPlugins(
	ctx context.Context,
	state fwk.CycleState,
	pod *v1.Pod,
	nodeInfo fwk.NodeInfo,
) *fwk.Status {
	logger := klog.FromContext(ctx)
	verboseLogs := logger.V(4).Enabled()
	if verboseLogs {
		logger = klog.LoggerWithName(logger, "Filter")
	}

	isResize := f.isPodResize(pod)
	filters := pluginsForPod(f, pod, f.filterPlugins, f.resizeFilterPlugins)
	var skipMask uint64
	useMask := false
	if !isResize && f.filterPluginBit != nil && len(filters) == len(f.filterPluginBit) {
		if cs, ok := state.(*framework.CycleState); ok {
			if m, ok := cs.GetSkipFilterMask(f); ok {
				skipMask = m
				useMask = true
			}
		}
	}
	var skipPlugins sets.Set[string]
	hasSkips := false
	if !useMask {
		skipPlugins = state.GetSkipFilterPlugins()
		hasSkips = len(skipPlugins) > 0
	}

	for i, pl := range filters {
		if useMask {
			if skipMask&(uint64(1)<<uint(i)) != 0 {
				continue
			}
		} else if hasSkips && skipPlugins.Has(pl.Name()) {
			continue
		}
		ctx := ctx
		if verboseLogs {
			logger := klog.LoggerWithName(logger, pl.Name())
			ctx = klog.NewContext(ctx, logger)
		}
		if status := f.runFilterPlugin(ctx, pl, state, pod, nodeInfo); !status.IsSuccess() {
			if !status.IsRejected() {
				// Filter plugins are not supposed to return any status other than
				// Success or Unschedulable.
				status = fwk.AsStatus(fmt.Errorf("running %q filter plugin: %w", pl.Name(), status.AsError()))
			}
			status.SetPlugin(pl.Name())
			return status
		}
	}

	return nil
}

func (f *frameworkImpl) runFilterPlugin(ctx context.Context, pl fwk.FilterPlugin, state fwk.CycleState, pod *v1.Pod, nodeInfo fwk.NodeInfo) *fwk.Status {
	if !state.ShouldRecordPluginMetrics() {
		return pl.Filter(ctx, state, pod, nodeInfo)
	}
	startTime := time.Now()
	status := pl.Filter(ctx, state, pod, nodeInfo)
	f.metricsRecorder.ObservePluginDurationAsync(metrics.Filter, pl.Name(), status.Code().String(), metrics.SinceInSeconds(startTime))
	return status
}

// RunPostFilterPlugins runs the set of configured PostFilter plugins until the first
// Success, Error or UnschedulableAndUnresolvable is met; otherwise continues to execute all plugins.
func (f *frameworkImpl) RunPostFilterPlugins(ctx context.Context, state fwk.CycleState, pod *v1.Pod, filteredNodeStatusMap fwk.NodeToStatusReader) (_ *fwk.PostFilterResult, status *fwk.Status) {
	startTime := time.Now()
	defer func() {
		metrics.FrameworkExtensionPointDuration.WithLabelValues(metrics.PostFilter, status.Code().String(), f.profileName).Observe(metrics.SinceInSeconds(startTime))
	}()

	if state.ShouldSkipAllPostFilterPlugins() {
		return nil, fwk.NewStatus(fwk.Unschedulable, "All PostFilter plugins are skipped")
	}

	logger := klog.FromContext(ctx)
	verboseLogs := logger.V(4).Enabled()
	if verboseLogs {
		logger = klog.LoggerWithName(logger, "PostFilter")
	}

	// `result` records the last meaningful(non-noop) PostFilterResult.
	var result *fwk.PostFilterResult
	var reasons []string
	var rejectorPlugin string
	for _, pl := range pluginsForPod(f, pod, f.postFilterPlugins, f.resizePostFilterPlugins) {
		ctx := ctx
		if verboseLogs {
			logger := klog.LoggerWithName(logger, pl.Name())
			ctx = klog.NewContext(ctx, logger)
		}
		r, s := f.runPostFilterPlugin(ctx, pl, state, pod, filteredNodeStatusMap)
		if s.IsSuccess() {
			return r, s
		} else if s.Code() == fwk.UnschedulableAndUnresolvable {
			return r, s.WithPlugin(pl.Name())
		} else if !s.IsRejected() {
			// Any status other than Success, Unschedulable or UnschedulableAndUnresolvable is Error.
			return nil, fwk.AsStatus(s.AsError()).WithPlugin(pl.Name())
		} else if r != nil && r.Mode() != fwk.ModeNoop {
			result = r
		}

		reasons = append(reasons, s.Reasons()...)
		// Record the first failed plugin unless we proved that
		// the latter is more relevant.
		if len(rejectorPlugin) == 0 {
			rejectorPlugin = pl.Name()
		}
	}

	return result, fwk.NewStatus(fwk.Unschedulable, reasons...).WithPlugin(rejectorPlugin)
}

func (f *frameworkImpl) runPostFilterPlugin(ctx context.Context, pl fwk.PostFilterPlugin, state fwk.CycleState, pod *v1.Pod, filteredNodeStatusMap fwk.NodeToStatusReader) (*fwk.PostFilterResult, *fwk.Status) {
	if !state.ShouldRecordPluginMetrics() {
		return pl.PostFilter(ctx, state, pod, filteredNodeStatusMap)
	}
	startTime := time.Now()
	r, s := pl.PostFilter(ctx, state, pod, filteredNodeStatusMap)
	f.metricsRecorder.ObservePluginDurationAsync(metrics.PostFilter, pl.Name(), s.Code().String(), metrics.SinceInSeconds(startTime))
	return r, s
}

// RunPodGroupPostFilterPlugins runs the set of configured PodGroupPostFilter plugins.
func (f *frameworkImpl) RunPodGroupPostFilterPlugins(ctx context.Context, state *framework.CycleState, podGroupInfo fwk.PodGroupInfo, pgSchedulingFunc fwk.PodGroupSchedulingFunc) (_ *fwk.PodGroupPostFilterResult, status *fwk.Status) {
	if !utilfeature.DefaultFeatureGate.Enabled(features.GenericWorkload) {
		return nil, fwk.NewStatus(fwk.Unschedulable, "generic workload feature is disabled, cannot perform PodGroupPostFilter")
	}

	startTime := time.Now()
	defer func() {
		metrics.FrameworkExtensionPointDuration.WithLabelValues(metrics.PodGroupPostFilter, status.Code().String(), f.profileName).Observe(metrics.SinceInSeconds(startTime))
	}()

	// Disable opportunistic batching during PodGroupPostFilter so preemption evaluations
	// neither reuse node hints cached from the normal pass nor bypass RankNodes when
	// dynamic victim condemnations change node ranks across pods in the group.
	// TODO(#142718): Implement support for batching with RankNodes during preemption.
	f.batch.SetDisabled(true)
	defer f.batch.SetDisabled(false)

	logger := klog.FromContext(ctx)
	verboseLogs := logger.V(4).Enabled()
	if verboseLogs {
		logger = klog.LoggerWithName(logger, "PodGroupPostFilter")
	}

	var reasons []string
	var rejectorPlugin string
	for _, pl := range f.podGroupPostFilterPlugins {
		ctx := ctx
		if verboseLogs {
			logger := klog.LoggerWithName(logger, pl.Name())
			ctx = klog.NewContext(ctx, logger)
		}
		res, status := f.runPodGroupPostFilterPlugin(ctx, pl, state, podGroupInfo, pgSchedulingFunc)
		if status.IsSuccess() {
			return res, status
		} else if status.Code() == fwk.UnschedulableAndUnresolvable {
			return res, status.WithPlugin(pl.Name())
		} else if status.Code() == fwk.Unschedulable {
			reasons = append(reasons, status.Reasons()...)
			if rejectorPlugin == "" {
				rejectorPlugin = pl.Name()
			}
		} else {
			// Any status other than Success, Unschedulable or UnschedulableAndUnresolvable is Error.
			return nil, fwk.AsStatus(fmt.Errorf("error in %q PodGroupPostFilter plugins: %s", pl.Name(), status.Message())).WithPlugin(pl.Name())
		}
	}

	return nil, fwk.NewStatus(fwk.Unschedulable, reasons...).WithPlugin(rejectorPlugin)
}

func (f *frameworkImpl) runPodGroupPostFilterPlugin(ctx context.Context, pl fwk.PodGroupPostFilterPlugin, state *framework.CycleState, podGroupInfo fwk.PodGroupInfo, pgSchedulingFunc fwk.PodGroupSchedulingFunc) (*fwk.PodGroupPostFilterResult, *fwk.Status) {
	if !state.ShouldRecordPluginMetrics() {
		return pl.PodGroupPostFilter(ctx, state, podGroupInfo, pgSchedulingFunc)
	}
	startTime := time.Now()
	res, status := pl.PodGroupPostFilter(ctx, state, podGroupInfo, pgSchedulingFunc)
	f.metricsRecorder.ObservePluginDurationAsync(metrics.PodGroupPostFilter, pl.Name(), status.Code().String(), metrics.SinceInSeconds(startTime))
	return res, status
}

// RunFilterPluginsWithNominatedPods runs the set of configured filter plugins
// for nominated pod on the given node.
// This function is called from two different places: Schedule and Preempt.
// When it is called from Schedule, we want to test whether the pod is
// schedulable on the node with all the existing pods on the node plus higher
// and equal priority pods nominated to run on the node.
// When it is called from Preempt, we should remove the victims of preemption
// and add the nominated pods. Removal of the victims is done by
// SelectVictimsOnNode(). Preempt removes victims from PreFilter state and
// NodeInfo before calling this function.
func (f *frameworkImpl) RunFilterPluginsWithNominatedPods(ctx context.Context, state fwk.CycleState, pod *v1.Pod, info fwk.NodeInfo) *fwk.Status {
	var status *fwk.Status

	podsAdded := false
	// We run filters twice in some cases. If the node has greater or equal priority
	// nominated pods, we run them when those pods are added to PreFilter state and nodeInfo.
	// If all filters succeed in this pass, we run them again when these
	// nominated pods are not added. This second pass is necessary because some
	// filters such as inter-pod affinity may not pass without the nominated pods.
	// If there are no nominated pods for the node or if the first run of the
	// filters fail, we don't run the second pass.
	// We consider only equal or higher priority pods in the first pass, because
	// those are the current "pod" must yield to them and not take a space opened
	// for running them. It is ok if the current "pod" take resources freed for
	// lower priority pods.
	// Requiring that the new pod is schedulable in both circumstances ensures that
	// we are making a conservative decision: filters like resources and inter-pod
	// anti-affinity are more likely to fail when the nominated pods are treated
	// as running, while filters like pod affinity are more likely to fail when
	// the nominated pods are treated as not running. We can't just assume the
	// nominated pods are running because they are not running right now and in fact,
	// they may end up getting scheduled to a different node.
	logger := klog.FromContext(ctx)
	verboseLogs := logger.V(4).Enabled()
	if verboseLogs {
		logger = klog.LoggerWithName(logger, "FilterWithNominatedPods")
		ctx = klog.NewContext(ctx, logger)
	}
	for i := 0; i < 2; i++ {
		stateToUse := state
		nodeInfoToUse := info
		if i == 0 {
			if nominatedPodInfos := f.NominatedPodsForNode(logger, info.Node().Name); len(nominatedPodInfos) > 0 {
				var err error
				podsAdded, stateToUse, nodeInfoToUse, err = addGENominatedPods(ctx, f, pod, state, info, nominatedPodInfos)
				if err != nil {
					return fwk.AsStatus(err)
				}
			}
		} else if !podsAdded || !status.IsSuccess() {
			break
		}

		status = f.RunFilterPlugins(ctx, stateToUse, pod, nodeInfoToUse)
		if !status.IsSuccess() && !status.IsRejected() {
			return status
		}
	}

	return status
}

// addGENominatedPods adds pods with equal or greater priority which are nominated
// to run on the node. It returns 1) whether any pod was added, 2) augmented cycleState,
// 3) augmented nodeInfo.
func addGENominatedPods(ctx context.Context, fh fwk.Handle, pod *v1.Pod, state fwk.CycleState, nodeInfo fwk.NodeInfo, nominatedPodInfos []fwk.PodInfo) (bool, fwk.CycleState, fwk.NodeInfo, error) {
	if fh == nil || len(nominatedPodInfos) == 0 {
		// fh == nil may happen only in tests.
		return false, state, nodeInfo, nil
	}
	nodeInfoOut := nodeInfo.Snapshot()
	stateOut := state.Clone()
	podsAdded := false
	for _, pi := range nominatedPodInfos {
		if corev1.PodPriority(pi.GetPod()) >= corev1.PodPriority(pod) && pi.GetPod().UID != pod.UID {
			nodeInfoOut.AddPodInfo(pi)
			status := fh.RunPreFilterExtensionAddPod(ctx, stateOut, pod, pi, nodeInfoOut)
			if !status.IsSuccess() {
				return false, state, nodeInfo, status.AsError()
			}
			podsAdded = true
		}
	}
	return podsAdded, stateOut, nodeInfoOut, nil
}

// RunPreScorePlugins runs the set of configured pre-score plugins. If any
// of these plugins returns any status other than Success/Skip, the given pod is rejected.
// When it returns Skip status, other fields in status are just ignored,
// and coupled Score plugin will be skipped in this scheduling cycle.
func (f *frameworkImpl) RunPreScorePlugins(
	ctx context.Context,
	state fwk.CycleState,
	pod *v1.Pod,
	nodes []fwk.NodeInfo,
) (status *fwk.Status) {
	startTime := time.Now()
	skipPlugins := sets.New[string]()
	var skipMask uint64
	isResize := f.isPodResize(pod)
	preScores := pluginsForPod(f, pod, f.preScorePlugins, f.resizePreScorePlugins)
	useMask := !isResize && f.scorePluginBit != nil && len(f.preScorePluginBit) == len(preScores)
	defer func() {
		state.SetSkipScorePlugins(skipPlugins)
		if useMask {
			if cs, ok := state.(*framework.CycleState); ok {
				cs.SetSkipScoreMask(f, skipMask)
			}
		}
		metrics.FrameworkExtensionPointDuration.WithLabelValues(metrics.PreScore, status.Code().String(), f.profileName).Observe(metrics.SinceInSeconds(startTime))
	}()
	logger := klog.FromContext(ctx)
	verboseLogs := logger.V(4).Enabled()
	if verboseLogs {
		logger = klog.LoggerWithName(logger, "PreScore")
	}
	for i, pl := range preScores {
		ctx := ctx
		if verboseLogs {
			logger := klog.LoggerWithName(logger, pl.Name())
			ctx = klog.NewContext(ctx, logger)
		}
		status = f.runPreScorePlugin(ctx, pl, state, pod, nodes)
		if status.IsSkip() {
			skipPlugins.Insert(pl.Name())
			if useMask {
				skipMask |= f.preScorePluginBit[i]
			}
			continue
		}
		if !status.IsSuccess() {
			return fwk.AsStatus(fmt.Errorf("running PreScore plugin %q: %w", pl.Name(), status.AsError()))
		}
	}
	return nil
}

func (f *frameworkImpl) runPreScorePlugin(ctx context.Context, pl fwk.PreScorePlugin, state fwk.CycleState, pod *v1.Pod, nodes []fwk.NodeInfo) *fwk.Status {
	if !state.ShouldRecordPluginMetrics() {
		return pl.PreScore(ctx, state, pod, nodes)
	}
	startTime := time.Now()
	status := pl.PreScore(ctx, state, pod, nodes)
	f.metricsRecorder.ObservePluginDurationAsync(metrics.PreScore, pl.Name(), status.Code().String(), metrics.SinceInSeconds(startTime))
	return status
}

const maxPooledScoreSlabElems = 1 << 14

type scoreScratch struct {
	slab            []fwk.NodeScore
	nodeScoreLists  []fwk.NodeScoreList
	weights         []int
	selectedPlugins []fwk.ScorePlugin
	selectedMetrics []compbasemetrics.CounterMetric
}

var scoreScratchPool = sync.Pool{
	New: func() any {
		return &scoreScratch{}
	},
}

func acquireScoreScratch() *scoreScratch {
	return scoreScratchPool.Get().(*scoreScratch)
}

func (s *scoreScratch) prepareMatrix(numPlugins, numNodes int) []fwk.NodeScoreList {
	total := numPlugins * numNodes
	if cap(s.slab) < total {
		s.slab = make([]fwk.NodeScore, total)
	} else {
		s.slab = s.slab[:total]
	}
	if cap(s.nodeScoreLists) < numPlugins {
		s.nodeScoreLists = make([]fwk.NodeScoreList, numPlugins)
	} else {
		s.nodeScoreLists = s.nodeScoreLists[:numPlugins]
	}
	for i := range numPlugins {
		start := i * numNodes
		s.nodeScoreLists[i] = s.slab[start : start+numNodes : start+numNodes]
	}
	return s.nodeScoreLists
}

func releaseScoreScratch(s *scoreScratch) {
	if cap(s.slab) > maxPooledScoreSlabElems {
		s.slab = nil
	} else if len(s.slab) > 0 {
		clear(s.slab)
		s.slab = s.slab[:0]
	}
	clear(s.nodeScoreLists)
	s.nodeScoreLists = s.nodeScoreLists[:0]
	s.weights = s.weights[:0]
	clear(s.selectedPlugins)
	s.selectedPlugins = s.selectedPlugins[:0]
	clear(s.selectedMetrics)
	s.selectedMetrics = s.selectedMetrics[:0]
	scoreScratchPool.Put(s)
}

func (f *frameworkImpl) selectScorePluginsInto(
	pod *v1.Pod,
	state fwk.CycleState,
	s *scoreScratch,
) ([]fwk.ScorePlugin, []compbasemetrics.CounterMetric, []int) {
	isResize := f.isPodResize(pod)
	var rawAll []fwk.ScorePlugin
	var metricsAll []compbasemetrics.CounterMetric
	var weightsAll []int
	if isResize {
		if len(f.rawResizeScorePlugins) == len(f.resizeScorePlugins) && len(f.resizeScorePlugins) > 0 {
			rawAll = f.rawResizeScorePlugins
			metricsAll = f.resizeScoreMetrics
			weightsAll = f.resizeScoreWeights
		} else {
			rawAll = f.resizeScorePlugins
		}
	} else if len(f.rawScorePlugins) == len(f.scorePlugins) && len(f.scorePlugins) > 0 {
		rawAll = f.rawScorePlugins
		metricsAll = f.scoreMetrics
		weightsAll = f.scoreWeights
	} else {
		rawAll = f.scorePlugins
	}
	if len(rawAll) == 0 {
		return nil, nil, nil
	}

	var skipMask uint64
	useMask := false
	if !isResize && f.scorePluginBit != nil && len(rawAll) <= 64 && len(rawAll) == len(f.scorePlugins) {
		if cs, ok := state.(*framework.CycleState); ok {
			if m, ok := cs.GetSkipScoreMask(f); ok {
				skipMask = m
				useMask = true
			}
		}
	}

	if useMask {
		if skipMask == 0 {
			if weightsAll != nil {
				return rawAll, metricsAll, weightsAll
			}
			s.weights = s.weights[:0]
			for _, pl := range rawAll {
				s.weights = append(s.weights, f.scorePluginWeight[pl.Name()])
			}
			return rawAll, metricsAll, s.weights
		}
		s.selectedPlugins = s.selectedPlugins[:0]
		s.selectedMetrics = s.selectedMetrics[:0]
		s.weights = s.weights[:0]
		for i, pl := range rawAll {
			if skipMask&(uint64(1)<<uint(i)) != 0 {
				continue
			}
			s.selectedPlugins = append(s.selectedPlugins, pl)
			if metricsAll != nil {
				s.selectedMetrics = append(s.selectedMetrics, metricsAll[i])
			}
			if weightsAll != nil {
				s.weights = append(s.weights, weightsAll[i])
			} else {
				s.weights = append(s.weights, f.scorePluginWeight[pl.Name()])
			}
		}
		if metricsAll != nil {
			return s.selectedPlugins, s.selectedMetrics, s.weights
		}
		return s.selectedPlugins, nil, s.weights
	}

	skipPlugins := state.GetSkipScorePlugins()
	if len(skipPlugins) == 0 {
		if weightsAll != nil {
			return rawAll, metricsAll, weightsAll
		}
		s.weights = s.weights[:0]
		for _, pl := range rawAll {
			s.weights = append(s.weights, f.scorePluginWeight[pl.Name()])
		}
		return rawAll, metricsAll, s.weights
	}

	s.selectedPlugins = s.selectedPlugins[:0]
	s.selectedMetrics = s.selectedMetrics[:0]
	s.weights = s.weights[:0]
	for i, pl := range rawAll {
		if skipPlugins.Has(pl.Name()) {
			continue
		}
		s.selectedPlugins = append(s.selectedPlugins, pl)
		if metricsAll != nil {
			s.selectedMetrics = append(s.selectedMetrics, metricsAll[i])
		}
		if weightsAll != nil {
			s.weights = append(s.weights, weightsAll[i])
		} else {
			s.weights = append(s.weights, f.scorePluginWeight[pl.Name()])
		}
	}
	if metricsAll != nil {
		return s.selectedPlugins, s.selectedMetrics, s.weights
	}
	return s.selectedPlugins, nil, s.weights
}

func flushScoreMetrics(metricsSlice []compbasemetrics.CounterMetric, nodeCount int) {
	if nodeCount <= 0 || len(metricsSlice) == 0 {
		return
	}
	delta := float64(nodeCount)
	for _, m := range metricsSlice {
		if m != nil {
			m.Add(delta)
		}
	}
}

func (f *frameworkImpl) runNormalizeExtensions(
	ctx context.Context,
	state fwk.CycleState,
	pod *v1.Pod,
	plugins []fwk.ScorePlugin,
	nodeScoreLists []fwk.NodeScoreList,
) *fwk.Status {
	var normIndicesBuf [16]int
	normIndices := normIndicesBuf[:0]
	for i, pl := range plugins {
		if pl.ScoreExtensions() != nil {
			normIndices = append(normIndices, i)
		}
	}
	if len(normIndices) == 0 {
		return nil
	}
	if len(normIndices) == 1 {
		idx := normIndices[0]
		pl := plugins[idx]
		status := f.runScoreExtension(ctx, pl, state, pod, nodeScoreLists[idx])
		if !status.IsSuccess() {
			return fwk.AsStatus(fmt.Errorf("running Normalize on Score plugins: %w", fmt.Errorf("plugin %q failed with: %w", pl.Name(), status.AsError())))
		}
		return nil
	}

	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	errCh := parallelize.NewResultChannel[error]()
	f.Parallelizer().Until(ctx, len(normIndices), func(k int) {
		idx := normIndices[k]
		pl := plugins[idx]
		status := f.runScoreExtension(ctx, pl, state, pod, nodeScoreLists[idx])
		if !status.IsSuccess() {
			err := fmt.Errorf("plugin %q failed with: %w", pl.Name(), status.AsError())
			errCh.SendWithCancel(err, cancel)
			return
		}
	}, metrics.Score)
	if err := errCh.Receive(); err != nil {
		return fwk.AsStatus(fmt.Errorf("running Normalize on Score plugins: %w", err))
	}
	return nil
}

// RunScorePlugins runs the set of configured scoring plugins.
// It returns a list that stores scores from each plugin and total score for each Node.
// It also returns *Status, which is set to non-success if any of the plugins returns
// a non-success status.
//
// This function mostly duplicates RunPlacementScorePlugins. Any changes to it should likely be reflected in both places.
func (f *frameworkImpl) RunScorePlugins(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodes []fwk.NodeInfo) (ns []fwk.NodePluginScores, status *fwk.Status) {
	startTime := time.Now()
	defer func() {
		metrics.FrameworkExtensionPointDuration.WithLabelValues(metrics.Score, status.Code().String(), f.profileName).Observe(metrics.SinceInSeconds(startTime))
	}()
	allNodePluginScores := make([]fwk.NodePluginScores, len(nodes))
	scratch := acquireScoreScratch()
	defer releaseScoreScratch(scratch)

	plugins, metricsSlice, weights := f.selectScorePluginsInto(pod, state, scratch)
	if len(plugins) == 0 {
		for i, nodeInfo := range nodes {
			allNodePluginScores[i] = fwk.NodePluginScores{
				Name:      nodeInfo.Node().Name,
				RawScores: make([]fwk.PluginScore, 0),
				Scores:    make([]fwk.PluginScore, 0),
			}
		}
		return allNodePluginScores, nil
	}

	numPlugins := len(plugins)
	nodeScoreLists := scratch.prepareMatrix(numPlugins, len(nodes))
	rawScoresSlab := make([]fwk.PluginScore, len(nodes)*numPlugins)

	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	errCh := parallelize.NewResultChannel[error]()

	baseLogger := klog.FromContext(ctx)
	verboseLogs := baseLogger.V(4).Enabled()
	if verboseLogs {
		baseLogger = klog.LoggerWithName(baseLogger, "Score")
		ctx = klog.NewContext(ctx, baseLogger)
	}
	recordMetrics := state.ShouldRecordPluginMetrics()

	// Run Score method for each node in parallel.
	f.Parallelizer().Until(ctx, len(nodes), func(index int) {
		nodeInfo := nodes[index]
		nodeName := nodeInfo.Node().Name
		nodeCtx := ctx
		var nodeLogger klog.Logger
		if verboseLogs {
			nodeLogger = klog.LoggerWithValues(baseLogger, "node", klog.ObjectRef{Name: nodeName})
			nodeCtx = klog.NewContext(nodeCtx, nodeLogger)
		}
		base := index * numPlugins
		rawScores := rawScoresSlab[base : base+numPlugins : base+numPlugins]
		for pIdx, pl := range plugins {
			plCtx := nodeCtx
			if verboseLogs {
				plCtx = klog.NewContext(nodeCtx, klog.LoggerWithName(nodeLogger, pl.Name()))
			}
			var score int64
			var st *fwk.Status
			if !recordMetrics {
				score, st = pl.Score(plCtx, state, pod, nodeInfo)
			} else {
				plStart := time.Now()
				score, st = pl.Score(plCtx, state, pod, nodeInfo)
				f.metricsRecorder.ObservePluginDurationAsync(metrics.Score, pl.Name(), st.Code().String(), metrics.SinceInSeconds(plStart))
			}
			if !st.IsSuccess() {
				allNodePluginScores[index].RawScores = rawScores[:pIdx+1]
				errCh.SendWithCancel(fmt.Errorf("plugin %q failed with: %w", pl.Name(), st.AsError()), cancel)
				return
			}
			rawScores[pIdx] = fwk.PluginScore{Name: pl.Name(), Score: score}
			nodeScoreLists[pIdx][index] = fwk.NodeScore{
				Name:  nodeName,
				Score: score,
			}
		}
		allNodePluginScores[index] = fwk.NodePluginScores{
			Name:      nodeName,
			RawScores: rawScores,
		}
	}, metrics.Score)
	if err := errCh.Receive(); err != nil {
		for pIdx, m := range metricsSlice {
			if m == nil {
				continue
			}
			var evals int
			for i := range allNodePluginScores {
				if pIdx < len(allNodePluginScores[i].RawScores) {
					evals++
				}
			}
			if evals > 0 {
				m.Add(float64(evals))
			}
		}
		return nil, fwk.AsStatus(fmt.Errorf("running Score plugins: %w", err))
	}
	flushScoreMetrics(metricsSlice, len(nodes))

	status = f.normalizeScoreLists(ctx, state, pod, plugins, weights, allNodePluginScores, nodeScoreLists)
	if !status.IsSuccess() {
		return nil, status
	}
	return allNodePluginScores, nil
}

func (f *frameworkImpl) RunRawScorePlugins(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeInfo fwk.NodeInfo) ([]fwk.PluginScore, *fwk.Status) {
	plugins := f.nonSkippedScorePlugins(pluginsForPod(f, pod, f.scorePlugins, f.resizeScorePlugins), state)
	if len(plugins) == 0 {
		return nil, nil
	}
	return f.runRawScorePlugins(ctx, state, pod, nodeInfo, plugins)
}

func (f *frameworkImpl) runRawScorePlugins(ctx context.Context, state fwk.CycleState, pod *v1.Pod,
	nodeInfo fwk.NodeInfo, plugins []fwk.ScorePlugin) ([]fwk.PluginScore, *fwk.Status) {
	scores := make([]fwk.PluginScore, 0, len(plugins))
	baseLogger := klog.FromContext(ctx)
	verboseLogs := baseLogger.V(4).Enabled()
	for _, pl := range plugins {
		plCtx := ctx
		if verboseLogs {
			plCtx = klog.NewContext(ctx, klog.LoggerWithName(baseLogger, pl.Name()))
		}
		score, status := f.runScorePlugin(plCtx, pl, state, pod, nodeInfo)
		if !status.IsSuccess() {
			return nil, fwk.AsStatus(fmt.Errorf("plugin %q failed with: %w", pl.Name(), status.AsError()))
		}
		scores = append(scores, fwk.PluginScore{Name: pl.Name(), Score: score})
	}
	return scores, nil
}

func (f *frameworkImpl) NormalizeScores(ctx context.Context, state fwk.CycleState, pod *v1.Pod,
	scores []fwk.NodePluginScores) *fwk.Status {
	scratch := acquireScoreScratch()
	defer releaseScoreScratch(scratch)

	plugins, _, weights := f.selectScorePluginsInto(pod, state, scratch)
	if len(plugins) == 0 {
		for i := range scores {
			scores[i].Scores = make([]fwk.PluginScore, 0)
			scores[i].TotalScore = 0
		}
		return nil
	}

	nodeScoreLists := scratch.prepareMatrix(len(plugins), len(scores))
	if len(plugins) <= 8 {
		for i, nodeScore := range scores {
			for _, rawScore := range nodeScore.RawScores {
				for pIdx, pl := range plugins {
					if pl.Name() == rawScore.Name {
						nodeScoreLists[pIdx][i] = fwk.NodeScore{
							Name:  nodeScore.Name,
							Score: rawScore.Score,
						}
						break
					}
				}
			}
		}
	} else {
		pluginIdx := make(map[string]int, len(plugins))
		for pIdx, pl := range plugins {
			pluginIdx[pl.Name()] = pIdx
		}
		for i, nodeScore := range scores {
			for _, rawScore := range nodeScore.RawScores {
				if pIdx, ok := pluginIdx[rawScore.Name]; ok {
					nodeScoreLists[pIdx][i] = fwk.NodeScore{
						Name:  nodeScore.Name,
						Score: rawScore.Score,
					}
				}
			}
		}
	}

	return f.normalizeScoreLists(ctx, state, pod, plugins, weights, scores, nodeScoreLists)
}

func (f *frameworkImpl) normalizeScoreLists(
	ctx context.Context,
	state fwk.CycleState,
	pod *v1.Pod,
	plugins []fwk.ScorePlugin,
	weights []int,
	scores []fwk.NodePluginScores,
	nodeScoreLists []fwk.NodeScoreList,
) *fwk.Status {
	if st := f.runNormalizeExtensions(ctx, state, pod, plugins, nodeScoreLists); !st.IsSuccess() {
		return st
	}

	numPlugins := len(plugins)
	normScoresSlab := make([]fwk.PluginScore, len(scores)*numPlugins)
	for index := range scores {
		base := index * numPlugins
		nodePluginScores := normScoresSlab[base : base+numPlugins : base+numPlugins]
		var totalScore int64
		for i, pl := range plugins {
			score := nodeScoreLists[i][index].Score

			if score > fwk.MaxScore || score < fwk.MinScore {
				return fwk.AsStatus(fmt.Errorf("applying score defaultWeights on Score plugins: %w",
					fmt.Errorf("plugin %q returns an invalid score %v, it should in the range of [%v, %v] after normalizing",
						pl.Name(), score, fwk.MinScore, fwk.MaxScore)))
			}
			weightedScore := score * int64(weights[i])
			nodePluginScores[i] = fwk.PluginScore{Name: pl.Name(), Score: weightedScore}
			totalScore += weightedScore
		}
		scores[index].Scores = nodePluginScores
		scores[index].TotalScore = totalScore
	}

	return nil
}

// nonSkippedScorePlugins returns score plugins that have not been marked for skipping in the cycle state.
func (f *frameworkImpl) nonSkippedScorePlugins(scorePlugins []fwk.ScorePlugin, state fwk.CycleState) []fwk.ScorePlugin {
	skipPlugins := state.GetSkipScorePlugins()
	if len(skipPlugins) == 0 {
		return scorePlugins
	}
	plugins := make([]fwk.ScorePlugin, 0, len(scorePlugins))
	for _, pl := range scorePlugins {
		if !skipPlugins.Has(pl.Name()) {
			plugins = append(plugins, pl)
		}
	}
	return plugins
}

func (f *frameworkImpl) runScorePlugin(ctx context.Context, pl fwk.ScorePlugin, state fwk.CycleState, pod *v1.Pod, nodeInfo fwk.NodeInfo) (int64, *fwk.Status) {
	if !state.ShouldRecordPluginMetrics() {
		return pl.Score(ctx, state, pod, nodeInfo)
	}
	startTime := time.Now()
	s, status := pl.Score(ctx, state, pod, nodeInfo)
	f.metricsRecorder.ObservePluginDurationAsync(metrics.Score, pl.Name(), status.Code().String(), metrics.SinceInSeconds(startTime))
	return s, status
}

func (f *frameworkImpl) runScoreExtension(ctx context.Context, pl fwk.ScorePlugin, state fwk.CycleState, pod *v1.Pod, nodeScoreList fwk.NodeScoreList) *fwk.Status {
	if !state.ShouldRecordPluginMetrics() {
		return pl.ScoreExtensions().NormalizeScore(ctx, state, pod, nodeScoreList)
	}
	startTime := time.Now()
	status := pl.ScoreExtensions().NormalizeScore(ctx, state, pod, nodeScoreList)
	f.metricsRecorder.ObservePluginDurationAsync(metrics.ScoreExtensionNormalize, pl.Name(), status.Code().String(), metrics.SinceInSeconds(startTime))
	return status
}

// RunPlacementScorePlugins runs the set of configured scoring plugins.
// It returns a list that stores scores from each plugin and total score for each Placement.
// It also returns *Status, which is set to non-success if any of the plugins returns
// a non-success status.
//
// placementStates holds the per-placement cycle state for each entry in podGroupAssignments
// (1:1 by index): placementStates[i] is the state with which podGroupAssignments[i] was
// processed, and is passed to ScorePlacement for that placement.
//
// This function mostly duplicates RunScorePlugins. Any changes to it should likely be reflected in both places.
func (f *frameworkImpl) RunPlacementScorePlugins(ctx context.Context, state fwk.PodGroupCycleState, podGroupInfo fwk.PodGroupInfo, podGroupAssignments []*fwk.PodGroupAssignments, placementStates []fwk.PlacementCycleState) (ps []fwk.PlacementPluginScores, status *fwk.Status) {
	startTime := time.Now()
	defer func() {
		metrics.FrameworkExtensionPointDuration.WithLabelValues(metrics.PlacementScore, status.Code().String(), f.profileName).Observe(metrics.SinceInSeconds(startTime))
	}()

	if len(podGroupAssignments) != len(placementStates) {
		return nil, fwk.AsStatus(fmt.Errorf("expected one PlacementCycleState per PodGroupAssignments, got %d placement states for %d assignments", len(placementStates), len(podGroupAssignments)))
	}

	allPlacementPluginScores := make([]fwk.PlacementPluginScores, len(podGroupAssignments))
	numPlugins := len(f.placementScorePlugins)
	plugins := make([]fwk.PlacementScorePlugin, 0, numPlugins)
	pluginToPlacementScores := make(map[string][]fwk.PlacementScore, numPlugins)
	for _, pl := range f.placementScorePlugins {
		plugins = append(plugins, pl)
		pluginToPlacementScores[pl.Name()] = make([]fwk.PlacementScore, len(podGroupAssignments))
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	errCh := parallelize.NewResultChannel[error]()

	if len(plugins) > 0 {
		logger := klog.FromContext(ctx)
		verboseLogs := logger.V(4).Enabled()
		if verboseLogs {
			logger = klog.LoggerWithName(logger, "PlacementScore")
		}
		// Run ScorePlacement method for each placement in parallel.
		f.Parallelizer().Until(ctx, len(podGroupAssignments), func(index int) {
			pga := podGroupAssignments[index]
			logger := logger
			if verboseLogs {
				logger = klog.LoggerWithValues(logger, "placement", pga.Placement.Name)
			}
			for _, pl := range plugins {
				ctx := ctx
				if verboseLogs {
					logger := klog.LoggerWithName(logger, pl.Name())
					ctx = klog.NewContext(ctx, logger)
				}
				s, status := f.runPlacementScorePlugin(ctx, pl, placementStates[index], podGroupInfo, pga)
				if !status.IsSuccess() {
					err := fmt.Errorf("plugin %q failed with: %w", pl.Name(), status.AsError())
					errCh.SendWithCancel(err, cancel)
					return
				}
				pluginToPlacementScores[pl.Name()][index] = fwk.PlacementScore{
					Placement: pga.Placement,
					Score:     s,
				}
			}
		}, metrics.PlacementScore)
		if err := errCh.Receive(); err != nil {
			return nil, fwk.AsStatus(fmt.Errorf("running PlacementScore plugins: %w", err))
		}
	}

	// Run NormalizePlacementScore method for each PlacementScorePlugin in parallel.
	f.Parallelizer().Until(ctx, len(plugins), func(index int) {
		pl := plugins[index]
		if pl.PlacementScoreExtensions() == nil {
			return
		}
		placementScoreList := pluginToPlacementScores[pl.Name()]
		status := f.runPlacementScoreExtension(ctx, pl, state, podGroupInfo, placementScoreList)
		if !status.IsSuccess() {
			err := fmt.Errorf("plugin %q failed with: %w", pl.Name(), status.AsError())
			errCh.SendWithCancel(err, cancel)
			return
		}
	}, metrics.PlacementScore)
	if err := errCh.Receive(); err != nil {
		return nil, fwk.AsStatus(fmt.Errorf("running NormalizePlacementScore on PlacementScore plugins: %w", err))
	}

	// Apply score weight for each PlacementScorePlugin in parallel,
	// and then, build allPlacementPluginScores.
	f.Parallelizer().Until(ctx, len(podGroupAssignments), func(index int) {
		placementPluginScores := fwk.PlacementPluginScores{
			Placement: podGroupAssignments[index].Placement,
			Scores:    make([]fwk.PluginScore, len(plugins)),
		}

		for i, pl := range plugins {
			weight := f.placementScorePluginWeight[pl.Name()]
			placementScoreList := pluginToPlacementScores[pl.Name()]
			score := placementScoreList[index].Score

			if score > fwk.MaxScore || score < fwk.MinScore {
				err := fmt.Errorf("plugin %q returns an invalid score %v, it should in the range of [%v, %v] after normalizing", pl.Name(), score, fwk.MinScore, fwk.MaxScore)
				errCh.SendWithCancel(err, cancel)
				return
			}
			weightedScore := score * int64(weight)
			placementPluginScores.Scores[i] = fwk.PluginScore{
				Name:  pl.Name(),
				Score: weightedScore,
			}
			placementPluginScores.TotalScore += weightedScore
		}
		allPlacementPluginScores[index] = placementPluginScores
	}, metrics.PlacementScore)
	if err := errCh.Receive(); err != nil {
		return nil, fwk.AsStatus(fmt.Errorf("applying score defaultWeights on PlacementScore plugins: %w", err))
	}

	return allPlacementPluginScores, nil
}

func (f *frameworkImpl) runPlacementScorePlugin(ctx context.Context, pl fwk.PlacementScorePlugin, state fwk.PlacementCycleState, podGroup fwk.PodGroupInfo, placement *fwk.PodGroupAssignments) (int64, *fwk.Status) {
	if !state.ShouldRecordPluginMetrics() {
		return pl.ScorePlacement(ctx, state, podGroup, placement)
	}
	startTime := time.Now()
	s, status := pl.ScorePlacement(ctx, state, podGroup, placement)
	f.metricsRecorder.ObservePluginDurationAsync(metrics.PlacementScore, pl.Name(), status.Code().String(), metrics.SinceInSeconds(startTime))
	return s, status
}

func (f *frameworkImpl) runPlacementScoreExtension(ctx context.Context, pl fwk.PlacementScorePlugin, state fwk.PodGroupCycleState, podGroup fwk.PodGroupInfo, placementScoreList []fwk.PlacementScore) *fwk.Status {
	if !state.ShouldRecordPluginMetrics() {
		return pl.PlacementScoreExtensions().NormalizePlacementScore(ctx, state, podGroup, placementScoreList)
	}
	startTime := time.Now()
	status := pl.PlacementScoreExtensions().NormalizePlacementScore(ctx, state, podGroup, placementScoreList)
	f.metricsRecorder.ObservePluginDurationAsync(metrics.PlacementScoreExtensionNormalize, pl.Name(), status.Code().String(), metrics.SinceInSeconds(startTime))
	return status
}

func (f *frameworkImpl) GetNodeHint(ctx context.Context, pod *v1.Pod, signature fwk.PodSignature, state fwk.CycleState, cycleCount int64) string {
	return f.batch.GetNodeHint(ctx, pod, signature, state, cycleCount)
}

func (f *frameworkImpl) StoreScheduleResults(ctx context.Context, signature fwk.PodSignature, hintedNode, chosenNode string, otherNodes framework.SortedScoredNodes, cycleCount int64) {
	f.batch.StoreScheduleResults(ctx, signature, hintedNode, chosenNode, otherNodes, cycleCount)
}

func (f *frameworkImpl) IsBatchingDisabled() bool {
	return f.batch.IsDisabled()
}

func (f *frameworkImpl) SetBatchingDisabled(disabled bool) {
	f.batch.SetDisabled(disabled)
}

// RunPreBindPlugins runs the set of configured prebind plugins. It returns a
// failure (bool) if any of the plugins returns an error. It also returns an
// error containing the rejection message or the error occurred in the plugin.
func (f *frameworkImpl) RunPreBindPlugins(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeName string) (status *fwk.Status) {
	startTime := time.Now()
	defer func() {
		metrics.FrameworkExtensionPointDuration.WithLabelValues(metrics.PreBind, status.Code().String(), f.profileName).Observe(metrics.SinceInSeconds(startTime))
	}()
	logger := klog.FromContext(ctx)
	verboseLogs := logger.V(4).Enabled()
	if verboseLogs {
		logger = klog.LoggerWithName(logger, "PreBind")
		logger = klog.LoggerWithValues(logger, "node", klog.ObjectRef{Name: nodeName})
	}

	ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(errors.New("RunPreBindPlugins has completed"))
	statusCh := parallelize.NewResultChannel[*fwk.Status]()
	skippedPlugins := state.GetSkipPreBindPlugins()
	parallelPlugins := state.GetParallelPreBindPlugins()

	// run operates directly on the plugin.
	run := func(pl fwk.PreBindPlugin) *fwk.Status {
		ctx := ctx
		if verboseLogs {
			logger := klog.LoggerWithName(logger, pl.Name())
			ctx = klog.NewContext(ctx, logger)
		}
		plStatus := f.runPreBindPlugin(ctx, pl, state, pod, nodeName)
		if !plStatus.IsSuccess() {
			if plStatus.IsRejected() {
				logger.V(4).Info("Pod rejected by PreBind plugin", "pod", klog.KObj(pod), "node", nodeName, "plugin", pl.Name(), "status", plStatus.Message())
				plStatus.SetPlugin(pl.Name())
				return plStatus
			}
			err := plStatus.AsError()
			if errors.Is(err, context.Canceled) {
				err = context.Cause(ctx)
			}

			logger.Error(err, "Plugin failed", "plugin", pl.Name(), "pod", klog.KObj(pod), "node", nodeName)
			return fwk.AsStatus(fmt.Errorf("running PreBind plugin %q: %w", pl.Name(), err))
		}
		return nil
	}

	pluginGroups := groupPreBindPlugins(pluginsForPod(f, pod, f.preBindPlugins, f.resizePreBindPlugins), skippedPlugins, parallelPlugins)
	for _, plugins := range pluginGroups {
		// If there is just a single plugin in the group, running it in a separate goroutine
		// does not provide any benefit.
		if len(plugins) == 1 {
			if status := run(plugins[0]); status != nil {
				return status
			}
			continue
		}
		f.Parallelizer().Until(ctx, len(plugins), func(index int) {
			if status := run(plugins[index]); !status.IsSuccess() {
				statusCh.SendWithCancel(status, func() {
					cancel(errors.New("some other PreBind operation failed"))
				})
			}
		}, metrics.PreBind)
		if status := statusCh.Receive(); !status.IsSuccess() {
			return status
		}
	}
	return nil
}

// getPreBindPluginGroups chunks the plugins implementing the PreBind extension point
// into groups of plugins that can be run in parallel.
// The returned value consists of non-skipped plugins only.
func (f *frameworkImpl) getPreBindPluginGroups(state fwk.CycleState, skippedPlugins, parallelPlugins sets.Set[string]) [][]fwk.PreBindPlugin {
	return groupPreBindPlugins(f.preBindPlugins, skippedPlugins, parallelPlugins)
}

func groupPreBindPlugins(preBindPlugins []fwk.PreBindPlugin, skippedPlugins, parallelPlugins sets.Set[string]) [][]fwk.PreBindPlugin {
	var groups [][]fwk.PreBindPlugin
	var group []fwk.PreBindPlugin
	for _, pl := range preBindPlugins {
		if parallelPlugins.Has(pl.Name()) {
			if !skippedPlugins.Has(pl.Name()) {
				group = append(group, pl)
			}
			continue
		}
		if len(group) > 0 {
			groups = append(groups, group)
			group = nil
		}
		if !skippedPlugins.Has(pl.Name()) {
			groups = append(groups, []fwk.PreBindPlugin{pl})
		}
	}
	if len(group) > 0 {
		groups = append(groups, group)
	}
	return groups
}

func (f *frameworkImpl) runPreBindPlugin(ctx context.Context, pl fwk.PreBindPlugin, state fwk.CycleState, pod *v1.Pod, nodeName string) *fwk.Status {
	if !state.ShouldRecordPluginMetrics() {
		return pl.PreBind(ctx, state, pod, nodeName)
	}
	startTime := time.Now()
	status := pl.PreBind(ctx, state, pod, nodeName)
	f.metricsRecorder.ObservePluginDurationAsync(metrics.PreBind, pl.Name(), status.Code().String(), metrics.SinceInSeconds(startTime))
	return status
}

// RunPreBindPreFlights runs the set of configured PreBindPreFlight functions from PreBind plugins.
// The returning value is:
// - Success: one or more plugins return success, meaning, some PreBind plugins will work for this pod.
// - Skip: all plugins return skip.
// - Error: any plugin return error.
func (f *frameworkImpl) RunPreBindPreFlights(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeName string) (status *fwk.Status) {
	startTime := time.Now()
	defer func() {
		metrics.FrameworkExtensionPointDuration.WithLabelValues(metrics.PreBindPreFlight, status.Code().String(), f.profileName).Observe(metrics.SinceInSeconds(startTime))
	}()
	logger := klog.FromContext(ctx)
	verboseLogs := logger.V(4).Enabled()
	if verboseLogs {
		logger = klog.LoggerWithName(logger, "PreBindPreFlight")
		logger = klog.LoggerWithValues(logger, "node", klog.ObjectRef{Name: nodeName})
	}
	skipPlugins := sets.New[string]()
	parallelPlugins := sets.New[string]()
	returningStatus := fwk.NewStatus(fwk.Skip)
	for _, pl := range pluginsForPod(f, pod, f.preBindPlugins, f.resizePreBindPlugins) {
		ctx := ctx
		if verboseLogs {
			logger := klog.LoggerWithName(logger, pl.Name())
			ctx = klog.NewContext(ctx, logger)
		}
		result, status := f.runPreBindPreFlight(ctx, pl, state, pod, nodeName)
		if result != nil && result.AllowParallel {
			parallelPlugins.Insert(pl.Name())
		}
		switch {
		case status.Code() == fwk.Error:
			err := status.AsError()
			logger.Error(err, "Plugin failed", "plugin", pl.Name(), "pod", klog.KObj(pod), "node", nodeName)
			return fwk.AsStatus(fmt.Errorf("running PreBindPreFlight %q: %w", pl.Name(), err))
		case status.IsSuccess():
			// We return success when one or more plugins return success.
			returningStatus = nil
		case status.IsSkip():
			skipPlugins.Insert(pl.Name())
		default:
			// Other statuses are unexpected
			return fwk.AsStatus(fmt.Errorf("PreBindPreFlight %s returned %q, which is unsupported. It is supposed to return Success, Skip, or Error status", pl.Name(), status.Code()))
		}
	}
	state.SetSkipPreBindPlugins(skipPlugins)
	state.SetParallelPreBindPlugins(parallelPlugins)
	return returningStatus
}

func (f *frameworkImpl) runPreBindPreFlight(ctx context.Context, pl fwk.PreBindPlugin, state fwk.CycleState, pod *v1.Pod, nodeName string) (*fwk.PreBindPreFlightResult, *fwk.Status) {
	if !state.ShouldRecordPluginMetrics() {
		return pl.PreBindPreFlight(ctx, state, pod, nodeName)
	}
	startTime := time.Now()
	result, status := pl.PreBindPreFlight(ctx, state, pod, nodeName)
	f.metricsRecorder.ObservePluginDurationAsync(metrics.PreBindPreFlight, pl.Name(), status.Code().String(), metrics.SinceInSeconds(startTime))
	return result, status
}

// RunBindPlugins runs the set of configured bind plugins until one returns a non `Skip` status.
func (f *frameworkImpl) RunBindPlugins(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeName string) (status *fwk.Status) {
	startTime := time.Now()
	defer func() {
		metrics.FrameworkExtensionPointDuration.WithLabelValues(metrics.Bind, status.Code().String(), f.profileName).Observe(metrics.SinceInSeconds(startTime))
	}()
	bindPlugins := pluginsForPod(f, pod, f.bindPlugins, f.resizeBindPlugins)
	if len(bindPlugins) == 0 {
		return fwk.NewStatus(fwk.Skip, "")
	}
	logger := klog.FromContext(ctx)
	verboseLogs := logger.V(4).Enabled()
	if verboseLogs {
		logger = klog.LoggerWithName(logger, "Bind")
	}
	for _, pl := range bindPlugins {
		ctx := ctx
		if verboseLogs {
			logger := klog.LoggerWithName(logger, pl.Name())
			ctx = klog.NewContext(ctx, logger)
		}
		status = f.runBindPlugin(ctx, pl, state, pod, nodeName)
		if status.IsSkip() {
			continue
		}
		if !status.IsSuccess() {
			if status.IsRejected() {
				logger.V(4).Info("Pod rejected by Bind plugin", "pod", klog.KObj(pod), "node", nodeName, "plugin", pl.Name(), "status", status.Message())
				status.SetPlugin(pl.Name())
				return status
			}
			err := status.AsError()
			logger.Error(err, "Plugin Failed", "plugin", pl.Name(), "pod", klog.KObj(pod), "node", nodeName)
			return fwk.AsStatus(fmt.Errorf("running Bind plugin %q: %w", pl.Name(), err))
		}
		return status
	}
	return status
}

func (f *frameworkImpl) runBindPlugin(ctx context.Context, bp fwk.BindPlugin, state fwk.CycleState, pod *v1.Pod, nodeName string) *fwk.Status {
	if !state.ShouldRecordPluginMetrics() {
		return bp.Bind(ctx, state, pod, nodeName)
	}
	startTime := time.Now()
	status := bp.Bind(ctx, state, pod, nodeName)
	f.metricsRecorder.ObservePluginDurationAsync(metrics.Bind, bp.Name(), status.Code().String(), metrics.SinceInSeconds(startTime))
	return status
}

// RunPostBindPlugins runs the set of configured postbind plugins.
func (f *frameworkImpl) RunPostBindPlugins(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeName string) {
	startTime := time.Now()
	defer func() {
		metrics.FrameworkExtensionPointDuration.WithLabelValues(metrics.PostBind, fwk.Success.String(), f.profileName).Observe(metrics.SinceInSeconds(startTime))
	}()
	logger := klog.FromContext(ctx)
	verboseLogs := logger.V(4).Enabled()
	if verboseLogs {
		logger = klog.LoggerWithName(logger, "PostBind")
	}
	for _, pl := range pluginsForPod(f, pod, f.postBindPlugins, f.resizePostBindPlugins) {
		ctx := ctx
		if verboseLogs {
			logger := klog.LoggerWithName(logger, pl.Name())
			ctx = klog.NewContext(ctx, logger)
		}
		f.runPostBindPlugin(ctx, pl, state, pod, nodeName)
	}
}

func (f *frameworkImpl) runPostBindPlugin(ctx context.Context, pl fwk.PostBindPlugin, state fwk.CycleState, pod *v1.Pod, nodeName string) {
	if !state.ShouldRecordPluginMetrics() {
		pl.PostBind(ctx, state, pod, nodeName)
		return
	}
	startTime := time.Now()
	pl.PostBind(ctx, state, pod, nodeName)
	f.metricsRecorder.ObservePluginDurationAsync(metrics.PostBind, pl.Name(), fwk.Success.String(), metrics.SinceInSeconds(startTime))
}

// RunReservePluginsReserve runs the Reserve method in the set of configured
// reserve plugins. If any of these plugins returns an error, it does not
// continue running the remaining ones and returns the error. In such a case,
// the pod will not be scheduled and the caller will be expected to call
// RunReservePluginsUnreserve.
func (f *frameworkImpl) RunReservePluginsReserve(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeName string) (status *fwk.Status) {
	startTime := time.Now()
	defer func() {
		metrics.FrameworkExtensionPointDuration.WithLabelValues(metrics.Reserve, status.Code().String(), f.profileName).Observe(metrics.SinceInSeconds(startTime))
	}()
	logger := klog.FromContext(ctx)
	verboseLogs := logger.V(4).Enabled()
	if verboseLogs {
		logger = klog.LoggerWithName(logger, "Reserve")
		logger = klog.LoggerWithValues(logger, "node", klog.ObjectRef{Name: nodeName})
	}
	for _, pl := range pluginsForPod(f, pod, f.reservePlugins, f.resizeReservePlugins) {
		ctx := ctx
		if verboseLogs {
			logger := klog.LoggerWithName(logger, pl.Name())
			ctx = klog.NewContext(ctx, logger)
		}
		status = f.runReservePluginReserve(ctx, pl, state, pod, nodeName)
		if !status.IsSuccess() {
			if status.IsRejected() {
				logger.V(4).Info("Pod rejected by plugin", "pod", klog.KObj(pod), "plugin", pl.Name(), "status", status.Message())
				status.SetPlugin(pl.Name())
				return status
			}
			err := status.AsError()
			logger.Error(err, "Plugin failed", "plugin", pl.Name(), "pod", klog.KObj(pod))
			return fwk.AsStatus(fmt.Errorf("running Reserve plugin %q: %w", pl.Name(), err))
		}
	}
	return nil
}

func (f *frameworkImpl) runReservePluginReserve(ctx context.Context, pl fwk.ReservePlugin, state fwk.CycleState, pod *v1.Pod, nodeName string) *fwk.Status {
	if !state.ShouldRecordPluginMetrics() {
		return pl.Reserve(ctx, state, pod, nodeName)
	}
	startTime := time.Now()
	status := pl.Reserve(ctx, state, pod, nodeName)
	f.metricsRecorder.ObservePluginDurationAsync(metrics.Reserve, pl.Name(), status.Code().String(), metrics.SinceInSeconds(startTime))
	return status
}

// RunReservePluginsUnreserve runs the Unreserve method in the set of
// configured reserve plugins.
func (f *frameworkImpl) RunReservePluginsUnreserve(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeName string) {
	startTime := time.Now()
	defer func() {
		metrics.FrameworkExtensionPointDuration.WithLabelValues(metrics.Unreserve, fwk.Success.String(), f.profileName).Observe(metrics.SinceInSeconds(startTime))
	}()
	// Execute the Unreserve operation of each reserve plugin in the
	// *reverse* order in which the Reserve operation was executed.
	logger := klog.FromContext(ctx)
	verboseLogs := logger.V(4).Enabled()
	if verboseLogs {
		logger = klog.LoggerWithName(logger, "Unreserve")
		logger = klog.LoggerWithValues(logger, "node", klog.ObjectRef{Name: nodeName})
	}
	for _, pl := range slices.Backward(pluginsForPod(f, pod, f.reservePlugins, f.resizeReservePlugins)) {
		ctx := ctx
		if verboseLogs {
			logger := klog.LoggerWithName(logger, pl.Name())
			ctx = klog.NewContext(ctx, logger)
		}
		f.runReservePluginUnreserve(ctx, pl, state, pod, nodeName)
	}
}

func (f *frameworkImpl) runReservePluginUnreserve(ctx context.Context, pl fwk.ReservePlugin, state fwk.CycleState, pod *v1.Pod, nodeName string) {
	if !state.ShouldRecordPluginMetrics() {
		pl.Unreserve(ctx, state, pod, nodeName)
		return
	}
	startTime := time.Now()
	pl.Unreserve(ctx, state, pod, nodeName)
	f.metricsRecorder.ObservePluginDurationAsync(metrics.Unreserve, pl.Name(), fwk.Success.String(), metrics.SinceInSeconds(startTime))
}

// RunPermitPlugins runs the set of configured Permit plugins. If any of these
// plugins returns a status other than "Success" or "Wait", it does not continue
// running the remaining plugins and returns an error. Otherwise, if any of the
// plugins returns "Wait", then this function will construct the pluginsWaitTime and return status with "Wait" code.
// This function itself will NOT create a waiting pod object and the caller should call AddWaitingPod method to do this.
func (f *frameworkImpl) RunPermitPlugins(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeName string) (pluginsWaitTime map[string]time.Duration, status *fwk.Status) {
	startTime := time.Now()
	defer func() {
		metrics.FrameworkExtensionPointDuration.WithLabelValues(metrics.Permit, status.Code().String(), f.profileName).Observe(metrics.SinceInSeconds(startTime))
	}()
	var waitStatus *fwk.Status
	pluginsWaitTime = make(map[string]time.Duration)
	logger := klog.FromContext(ctx)
	verboseLogs := logger.V(4).Enabled()
	if verboseLogs {
		logger = klog.LoggerWithName(logger, "Permit")
		logger = klog.LoggerWithValues(logger, "node", klog.ObjectRef{Name: nodeName})
	}
	for _, pl := range pluginsForPod(f, pod, f.permitPlugins, f.resizePermitPlugins) {
		ctx := ctx
		if verboseLogs {
			logger := klog.LoggerWithName(logger, pl.Name())
			ctx = klog.NewContext(ctx, logger)
		}
		status, timeout := f.runPermitPlugin(ctx, pl, state, pod, nodeName)
		if !status.IsSuccess() {
			if status.IsRejected() {
				logger.V(4).Info("Pod rejected by plugin", "pod", klog.KObj(pod), "plugin", pl.Name(), "status", status.Message())
				return nil, status.WithPlugin(pl.Name())
			}
			if status.IsWait() {
				// Not allowed to be greater than maxTimeout.
				if timeout > maxTimeout {
					timeout = maxTimeout
				}
				pluginsWaitTime[pl.Name()] = timeout
				waitStatus = status
			} else {
				err := status.AsError()
				logger.Error(err, "Plugin failed", "plugin", pl.Name(), "pod", klog.KObj(pod))
				return nil, fwk.AsStatus(fmt.Errorf("running Permit plugin %q: %w", pl.Name(), err)).WithPlugin(pl.Name())
			}
		}
	}
	if waitStatus.IsWait() {
		logger.V(4).Info("One or more plugins asked to wait and no plugin rejected pod", "pod", klog.KObj(pod))
		waitStatus.AppendReason("one or more plugins asked to wait and no plugin rejected pod")
		return pluginsWaitTime, waitStatus
	}
	return nil, nil
}

func (f *frameworkImpl) runPermitPlugin(ctx context.Context, pl fwk.PermitPlugin, state fwk.CycleState, pod *v1.Pod, nodeName string) (*fwk.Status, time.Duration) {
	if !state.ShouldRecordPluginMetrics() {
		return pl.Permit(ctx, state, pod, nodeName)
	}
	startTime := time.Now()
	status, timeout := pl.Permit(ctx, state, pod, nodeName)
	f.metricsRecorder.ObservePluginDurationAsync(metrics.Permit, pl.Name(), status.Code().String(), metrics.SinceInSeconds(startTime))
	return status, timeout
}

// RunPlacementFeasiblePlugins runs the set of configured PlacementFeasible plugins.
// The result will be Success if all plugins return Success.
// The only other valid statuses are Wait and Unschedulable.
// If any plugin returns invalid status, the result will be Error and the remaining plugins won't be invoked.
// Otherwise, if at least 1 plugin returns Unschedulable, the remaining plugins won't be invoked and the result will be Unschedulable.
// Otherwise, if at least 1 plugin returns Wait, the remaining plugins will be invoked and the result will be Wait.
func (f *frameworkImpl) RunPlacementFeasiblePlugins(ctx context.Context, placementCycleState fwk.PlacementCycleState, podGroupInfo fwk.PodGroupInfo, args fwk.PlacementProgress) (status *fwk.Status) {
	startTime := time.Now()
	defer func() {
		metrics.FrameworkExtensionPointDuration.WithLabelValues(metrics.PlacementFeasible, status.Code().String(), f.profileName).Observe(metrics.SinceInSeconds(startTime))
	}()

	logger := klog.FromContext(ctx)
	verboseLogs := logger.V(4).Enabled()
	if verboseLogs {
		logger = klog.LoggerWithName(logger, "PlacementFeasible")
	}
	for _, pl := range f.placementFeasiblePlugins {
		ctx := ctx
		if verboseLogs {
			logger := klog.LoggerWithName(logger, pl.Name())
			ctx = klog.NewContext(ctx, logger)
		}
		plStatus := f.runPlacementFeasiblePlugin(ctx, pl, placementCycleState, podGroupInfo, args)
		if plStatus.IsSuccess() {
			continue
		}
		if plStatus.Code() == fwk.Wait {
			logger.V(4).Info("Plugin asked to wait for PodGroup placement to be feasible", "podGroupType", podGroupInfo.GetType(), "podGroup", klog.KObj(podGroupInfo), "plugin", pl.Name(), "status", plStatus.Message())
			status = plStatus.WithPlugin(pl.Name())
			continue
		}
		if plStatus.Code() == fwk.Unschedulable {
			logger.V(4).Info("PodGroup placement rejected by plugin", "podGroupType", podGroupInfo.GetType(), "podGroup", klog.KObj(podGroupInfo), "plugin", pl.Name(), "status", plStatus.Message())
			return plStatus.WithPlugin(pl.Name())
		}
		if plStatus.IsError() {
			return fwk.AsStatus(fmt.Errorf("running PlacementFeasible plugin: %w", plStatus.AsError())).WithPlugin(pl.Name())
		}
		return fwk.AsStatus(fmt.Errorf("unexpected status code (%v) from PlacementFeasible plugin: %v", plStatus.Code(), plStatus.Message())).WithPlugin(pl.Name())
	}

	return status
}

func (f *frameworkImpl) runPlacementFeasiblePlugin(ctx context.Context, pl fwk.PlacementFeasiblePlugin, state fwk.PlacementCycleState, podGroup fwk.PodGroupInfo, args fwk.PlacementProgress) *fwk.Status {
	if !state.ShouldRecordPluginMetrics() {
		return pl.PlacementFeasible(ctx, state, podGroup, args)
	}
	startTime := time.Now()
	status := pl.PlacementFeasible(ctx, state, podGroup, args)
	f.metricsRecorder.ObservePluginDurationAsync(metrics.PlacementFeasible, pl.Name(), status.Code().String(), metrics.SinceInSeconds(startTime))
	return status
}

// AddWaitingPod creates a waiting pod instance and adds it to the framework.
// It takes the pluginsWaitTime map returned by the RunPermitPlugins.
// Pod will remain waiting pod for the minimum duration returned by the Permit plugins.
// This method should only be called when RunPermitPlugins returns a Wait status and WaitOnPermit is expected to execute soon.
func (f *frameworkImpl) AddWaitingPod(pod *v1.Pod, pluginsWaitTime map[string]time.Duration) {
	waitingPod := newWaitingPod(pod, pluginsWaitTime)
	f.waitingPods.add(waitingPod)
}

// RunPlacementGeneratePlugins runs the configured PlacementGeneratePlugins and returns the
// generated placements. Each plugin runs independently against the same input node set.
// The framework merges their results as the cross product of the per-plugin placements,
// intersected by node. The framework clones and combines per-placement state attached via
// state.PlacementState onto each merged placement. If no plugins constrain the input, the
// framework returns a fresh placement containing the input nodes. State attached to an
// unchanged parent placement returned alone is ignored. Placements from a single
// constraining plugin return without modification.
func (f *frameworkImpl) RunPlacementGeneratePlugins(ctx context.Context, state fwk.PodGroupCycleState, podGroup fwk.PodGroupInfo, nodes []fwk.NodeInfo) (placements []*fwk.Placement, status *fwk.Status) {
	startTime := time.Now()
	defer func() {
		metrics.FrameworkExtensionPointDuration.WithLabelValues(metrics.PlacementGenerate, status.Code().String(), f.profileName).Observe(metrics.SinceInSeconds(startTime))
	}()

	if len(f.placementGeneratePlugins) == 0 {
		return []*fwk.Placement{{Nodes: nodes}}, nil
	}

	// Run each plugin and keep the ones that constrain the input.
	// Each plugin gets its own input placement pointer so per-placement state remains isolated.
	var constrained [][]*fwk.Placement
	for _, plugin := range f.placementGeneratePlugins {
		inputPlacement := &fwk.Placement{Nodes: nodes}
		result, status := f.runPlacementGeneratePlugin(ctx, plugin, state, podGroup, inputPlacement)
		if !status.IsSuccess() {
			return nil, status.WithPlugin(plugin.Name())
		}
		if result == nil || len(result.Placements) == 0 {
			return nil, fwk.NewStatus(fwk.Unschedulable, "no feasible placements found").WithPlugin(plugin.Name())
		}
		if err := validatePlacementNames(result.Placements); err != nil {
			return nil, fwk.AsStatus(err).WithPlugin(plugin.Name())
		}
		if len(result.Placements) == 1 && result.Placements[0] == inputPlacement {
			continue
		}
		constrained = append(constrained, result.Placements)
	}

	if len(constrained) == 0 {
		return []*fwk.Placement{{Nodes: nodes}}, nil
	}

	merged := constrained[0]
	for i := 1; i < len(constrained); i++ {
		merged, status = mergePlacements(merged, constrained[i], state)
		if !status.IsSuccess() {
			return nil, status
		}
		if len(merged) == 0 {
			return nil, fwk.NewStatus(fwk.Unschedulable, "no feasible merged placements found")
		}
	}
	return merged, nil
}

func (f *frameworkImpl) runPlacementGeneratePlugin(ctx context.Context, pl fwk.PlacementGeneratePlugin, state fwk.PodGroupCycleState, podGroup fwk.PodGroupInfo, parentPlacement *fwk.Placement) (*fwk.GeneratePlacementsResult, *fwk.Status) {
	if !state.ShouldRecordPluginMetrics() {
		return pl.GeneratePlacements(ctx, state, podGroup, parentPlacement)
	}
	startTime := time.Now()
	placements, status := pl.GeneratePlacements(ctx, state, podGroup, parentPlacement)
	f.metricsRecorder.ObservePluginDurationAsync(metrics.PlacementGenerate, pl.Name(), status.Code().String(), metrics.SinceInSeconds(startTime))
	return placements, status
}

func (f *frameworkImpl) WillWaitOnPermit(ctx context.Context, pod *v1.Pod) bool {
	return f.waitingPods.get(pod.UID) != nil
}

// WaitOnPermit will block, if the pod is a waiting pod, until the waiting pod is rejected or allowed.
func (f *frameworkImpl) WaitOnPermit(ctx context.Context, pod *v1.Pod) *fwk.Status {
	waitingPod := f.waitingPods.get(pod.UID)
	if waitingPod == nil {
		return nil
	}
	defer f.waitingPods.remove(pod.UID)

	logger := klog.FromContext(ctx)
	logger.V(4).Info("Pod waiting on permit", "pod", klog.KObj(pod))

	startTime := time.Now()
	s := <-waitingPod.s
	if !utilfeature.DefaultFeatureGate.Enabled(features.InPlacePodVerticalScalingSchedulerPreemption) || !resource.IsPodResizeDeferred(pod) {
		metrics.PermitWaitDuration.WithLabelValues(s.Code().String()).Observe(metrics.SinceInSeconds(startTime))
	}

	if !s.IsSuccess() {
		if s.IsRejected() {
			logger.V(4).Info("Pod rejected while waiting on permit", "pod", klog.KObj(pod), "status", s.Message())
			return s
		}
		err := s.AsError()
		logger.Error(err, "Failed waiting on permit for pod", "pod", klog.KObj(pod))
		return fwk.AsStatus(fmt.Errorf("waiting on permit for pod: %w", err)).WithPlugin(s.Plugin())
	}
	return nil
}

// SnapshotSharedLister returns the scheduler's SharedLister of the latest NodeInfo
// snapshot. The snapshot is taken at the beginning of a scheduling cycle and remains
// unchanged until a pod finishes "Reserve". There is no guarantee that the information
// remains unchanged after "Reserve".
func (f *frameworkImpl) SnapshotSharedLister() fwk.SharedLister {
	return f.snapshotSharedLister
}

// MutableSnapshotSharedLister returns the scheduler's MutableSnapshotSharedLister of the latest NodeInfo
// snapshot.
// Note: Only PodGroupPostFilter extension point can use this.
func (f *frameworkImpl) MutableSnapshotSharedLister() fwk.MutableSnapshotSharedLister {
	return f.mutableSnapshotLister
}

// NewPodGroupCycleState returns a fresh, empty PodGroupCycleState.
func (f *frameworkImpl) NewPodGroupCycleState() fwk.PodGroupCycleState {
	return framework.NewCycleState()
}

// IterateOverWaitingPods acquires a read lock and iterates over the WaitingPods map.
func (f *frameworkImpl) IterateOverWaitingPods(callback func(fwk.WaitingPod)) {
	f.waitingPods.iterate(callback)
}

// GetWaitingPod returns a reference to a WaitingPod given its UID.
func (f *frameworkImpl) GetWaitingPod(uid types.UID) fwk.WaitingPod {
	if wp := f.waitingPods.get(uid); wp != nil {
		return wp
	}
	return nil // Returning nil instead of *waitingPod(nil).
}

// RejectWaitingPod rejects a WaitingPod given its UID.
// The returned value indicates if the rejection was successful.
func (f *frameworkImpl) RejectWaitingPod(uid types.UID) bool {
	if waitingPod := f.waitingPods.get(uid); waitingPod != nil {
		return waitingPod.Reject("", "removed")
	}
	return false
}

// AddPodInPreBind adds a pod to the pods in preBind list.
func (f *frameworkImpl) AddPodInPreBind(uid types.UID, cancel context.CancelCauseFunc) {
	f.podsInPreBind.add(uid, cancel)
}

// GetPodInPreBind returns a pod that is in the binding cycle but before it is bound given its UID.
func (f *frameworkImpl) GetPodInPreBind(uid types.UID) fwk.PodInPreBind {
	if bp := f.podsInPreBind.get(uid); bp != nil {
		return bp
	}
	return nil
}

// RemovePodInPreBind removes a pod from the pods in preBind list.
func (f *frameworkImpl) RemovePodInPreBind(uid types.UID) {
	f.podsInPreBind.remove(uid)
}

// HasFilterPlugins returns true if at least one filter plugin is defined.
func (f *frameworkImpl) HasFilterPlugins() bool {
	return len(f.filterPlugins) > 0
}

// HasPostFilterPlugins returns true if at least one postFilter plugin is defined.
func (f *frameworkImpl) HasPostFilterPlugins() bool {
	return len(f.postFilterPlugins) > 0
}

// HasScorePlugins returns true if at least one score plugin is defined.
func (f *frameworkImpl) HasScorePlugins() bool {
	return len(f.scorePlugins) > 0
}

// HasPlacementScorePlugins returns true if at least one placementScore plugin is defined.
func (f *frameworkImpl) HasPlacementScorePlugins() bool {
	return len(f.placementScorePlugins) > 0
}

// PodGroupPostFilterPlugins returns registered PodGroupPostFilter plugins.
func (f *frameworkImpl) PodGroupPostFilterPlugins() []fwk.PodGroupPostFilterPlugin {
	return f.podGroupPostFilterPlugins
}

// ListPlugins returns a map of extension point name to plugin names configured at each extension
// point. Returns nil if no plugins where configured.
func (f *frameworkImpl) ListPlugins() *config.Plugins {
	m := config.Plugins{}

	for _, e := range f.getExtensionPoints(&m) {
		plugins := reflect.ValueOf(e.slicePtr).Elem()
		extName := plugins.Type().Elem().Name()
		var cfgs []config.Plugin
		for i := 0; i < plugins.Len(); i++ {
			name := plugins.Index(i).Interface().(fwk.Plugin).Name()
			p := config.Plugin{Name: name}
			// Weights apply only to score and placement score plugins.
			if extName == "ScorePlugin" {
				p.Weight = int32(f.scorePluginWeight[name])
			}
			if extName == "PlacementScorePlugin" {
				p.Weight = int32(f.placementScorePluginWeight[name])
			}
			cfgs = append(cfgs, p)
		}
		if len(cfgs) > 0 {
			e.plugins.Enabled = cfgs
		}
	}
	return &m
}

// ClientSet returns a kubernetes clientset.
func (f *frameworkImpl) ClientSet() clientset.Interface {
	return f.clientSet
}

// KubeConfig returns a kubernetes config.
func (f *frameworkImpl) KubeConfig() *restclient.Config {
	return f.kubeConfig
}

// EventRecorder returns an event recorder.
func (f *frameworkImpl) EventRecorder() events.EventRecorderLogger {
	return f.eventRecorder
}

// SharedInformerFactory returns a shared informer factory.
func (f *frameworkImpl) SharedInformerFactory() informers.SharedInformerFactory {
	return f.informerFactory
}

// SharedDRAManager returns the SharedDRAManager of the framework.
func (f *frameworkImpl) SharedDRAManager() fwk.SharedDRAManager {
	return f.sharedDRAManager
}

// SharedPodGroupHierarchyTracker returns the SharedPodGroupHierarchyTracker of the framework.
func (f *frameworkImpl) SharedPodGroupHierarchyTracker() fwk.PodGroupHierarchyTracker {
	return f.sharedPodGroupHierarchyTracker
}

// SharedCSIManager returns the SharedCSIManager of the framework.
func (f *frameworkImpl) SharedCSIManager() fwk.CSIManager {
	return f.sharedCSIManager
}

// PodGroupManager returns the PodGroupManager of the framework.
func (f *frameworkImpl) PodGroupManager() fwk.PodGroupManager {
	return f.podGroupManager
}

func (f *frameworkImpl) pluginsNeeded(plugins *config.Plugins) sets.Set[string] {
	pgSet := sets.Set[string]{}

	if plugins == nil {
		return pgSet
	}

	find := func(pgs *config.PluginSet) {
		for _, pg := range pgs.Enabled {
			pgSet.Insert(pg.Name)
		}
	}

	for _, e := range f.getExtensionPoints(plugins) {
		find(e.plugins)
	}
	// Parse MultiPoint separately since they are not returned by f.getExtensionPoints()
	find(&plugins.MultiPoint)

	return pgSet
}

// ProfileName returns the profile name associated to this framework.
func (f *frameworkImpl) ProfileName() string {
	return f.profileName
}

// PercentageOfNodesToScore returns percentageOfNodesToScore associated to a profile.
func (f *frameworkImpl) PercentageOfNodesToScore() *int32 {
	return f.percentageOfNodesToScore
}

// PercentageOfPlacementsToScore returns percentageOfPlacementsToScore associated to a profile.
func (f *frameworkImpl) PercentageOfPlacementsToScore() *int32 {
	return f.percentageOfPlacementsToScore
}

// Parallelizer returns a parallelizer holding parallelism for scheduler.
func (f *frameworkImpl) Parallelizer() fwk.Parallelizer {
	return f.parallelizer
}

// APIDispatcher returns an apiDispatcher that can be used to dispatch API calls.
// This requires SchedulerAsyncAPICalls feature gate to be enabled.
func (f *frameworkImpl) APIDispatcher() fwk.APIDispatcher {
	if f.apiDispatcher == nil {
		return nil
	}
	return f.apiDispatcher
}

// APICacher returns an apiCacher that can be used to dispatch API calls through scheduler's cache
// instead of directly using APIDispatcher().
// This requires SchedulerAsyncAPICalls feature gate to be enabled.
func (f *frameworkImpl) APICacher() fwk.APICacher {
	if f.apiCacher == nil {
		return nil
	}
	return f.apiCacher
}

// PreemptionManager returns PreemptionManager that can be used to customize preemption logic.
func (f *frameworkImpl) PreemptionManager() fwk.PreemptionManager {
	return f.preemptionManager
}

// TotalBatchedPods returns the total number of batched pods. Used only for tests
func (f *frameworkImpl) TotalBatchedPods() int64 {
	return f.batch.batchedPods
}
