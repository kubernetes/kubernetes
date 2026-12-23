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
	"errors"
	"fmt"
	"maps"
	"strings"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"go.uber.org/goleak"

	v1 "k8s.io/api/core/v1"
	schedulingv1beta1 "k8s.io/api/scheduling/v1beta1"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/client-go/informers"
	clientsetfake "k8s.io/client-go/kubernetes/fake"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	"k8s.io/component-base/metrics/testutil"
	"k8s.io/klog/v2"
	"k8s.io/klog/v2/ktesting"
	fwk "k8s.io/kube-scheduler/framework"
	"k8s.io/kubernetes/pkg/features"
	"k8s.io/kubernetes/pkg/scheduler/apis/config"
	"k8s.io/kubernetes/pkg/scheduler/backend/cache"
	internalqueue "k8s.io/kubernetes/pkg/scheduler/backend/queue"
	"k8s.io/kubernetes/pkg/scheduler/framework"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/names"
	"k8s.io/kubernetes/pkg/scheduler/metrics"
	st "k8s.io/kubernetes/pkg/scheduler/testing"
	"k8s.io/utils/ptr"
)

const (
	preEnqueuePlugin                  = "preEnqueue-plugin"
	queueSortPlugin                   = "no-op-queue-sort-plugin"
	scoreWithNormalizePlugin1         = "score-with-normalize-plugin-1"
	scoreWithNormalizePlugin2         = "score-with-normalize-plugin-2"
	scorePlugin1                      = "score-plugin-1"
	scorePlugin2                      = "score-plugin-2"
	placementScorePlugin1             = "placement-score-plugin-1"
	pluginNotImplementingScore        = "plugin-not-implementing-score"
	preFilterPluginName               = "prefilter-plugin"
	preFilterWithExtensionsPluginName = "prefilter-with-extensions-plugin"
	duplicatePluginName               = "duplicate-plugin"
	testPlugin                        = "test-plugin"
	permitPlugin                      = "permit-plugin"
	bindPlugin                        = "bind-plugin"
	testCloseErrorPlugin              = "test-close-error-plugin"
	placementGeneratePlugin           = "placement-generate-plugin"
	placementGeneratePlugin2          = "placement-generate-plugin-2"
	defaultPreemptionPlugin           = names.DefaultPreemption
	postFilterOnlyPlugin1             = "post-filter-only-plugin-1"
	postFilterOnlyPlugin2             = "post-filter-only-plugin-2"
	filterAndPostFilterPlugin         = "filter-and-post-filter-plugin"
	bothPostFilterPlugin              = "post-filter-and-pod-group-post-filter-plugin"

	testProfileName                   = "test-profile"
	testPercentageOfNodesToScore      = 35
	testPercentageOfPlacementsToScore = 10
	nodeName                          = "testNode"

	injectReason       = "injected status"
	injectFilterReason = "injected filter status"
)

func init() {
	metrics.Register()
}

// TestScoreWithNormalizePlugin implements ScoreWithNormalizePlugin interface.
// TestScorePlugin only implements ScorePlugin interface.
var _ fwk.ScorePlugin = &TestScoreWithNormalizePlugin{}
var _ fwk.ScorePlugin = &TestScorePlugin{}

var statusCmpOpts = []cmp.Option{
	cmp.Comparer(func(s1 *fwk.Status, s2 *fwk.Status) bool {
		if s1 == nil || s2 == nil {
			return s1.IsSuccess() && s2.IsSuccess()
		}
		if s1.Code() == fwk.Error {
			return s1.AsError().Error() == s2.AsError().Error()
		}
		return s1.Code() == s2.Code() && s1.Plugin() == s2.Plugin() && s1.Message() == s2.Message()
	}),
}

func newScoreWithNormalizePlugin1(_ context.Context, injArgs runtime.Object, f fwk.Handle) (fwk.Plugin, error) {
	var inj injectedResult
	if err := DecodeInto(injArgs, &inj); err != nil {
		return nil, err
	}
	return &TestScoreWithNormalizePlugin{scoreWithNormalizePlugin1, inj}, nil
}

func newScoreWithNormalizePlugin2(_ context.Context, injArgs runtime.Object, f fwk.Handle) (fwk.Plugin, error) {
	var inj injectedResult
	if err := DecodeInto(injArgs, &inj); err != nil {
		return nil, err
	}
	return &TestScoreWithNormalizePlugin{scoreWithNormalizePlugin2, inj}, nil
}

func newScorePlugin1(_ context.Context, injArgs runtime.Object, f fwk.Handle) (fwk.Plugin, error) {
	var inj injectedResult
	if err := DecodeInto(injArgs, &inj); err != nil {
		return nil, err
	}
	return &TestScorePlugin{scorePlugin1, inj}, nil
}

func newScorePlugin2(_ context.Context, injArgs runtime.Object, f fwk.Handle) (fwk.Plugin, error) {
	var inj injectedResult
	if err := DecodeInto(injArgs, &inj); err != nil {
		return nil, err
	}
	return &TestScorePlugin{scorePlugin2, inj}, nil
}

func newPlacementScorePluginFactory(name string) func(context.Context, runtime.Object, fwk.Handle) (fwk.Plugin, error) {
	return func(context.Context, runtime.Object, fwk.Handle) (fwk.Plugin, error) {
		return &testPlacementScorePlugin{name: name}, nil
	}
}

func newPluginNotImplementingScore(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
	return &PluginNotImplementingScore{}, nil
}

type TestScoreWithNormalizePlugin struct {
	name string
	inj  injectedResult
}

func (pl *TestScoreWithNormalizePlugin) Name() string {
	return pl.name
}

func (pl *TestScoreWithNormalizePlugin) NormalizeScore(ctx context.Context, state fwk.CycleState, pod *v1.Pod, scores fwk.NodeScoreList) *fwk.Status {
	return injectNormalizeRes(pl.inj, scores)
}

func (pl *TestScoreWithNormalizePlugin) Score(ctx context.Context, state fwk.CycleState, p *v1.Pod, nodeInfo fwk.NodeInfo) (int64, *fwk.Status) {
	return setScoreRes(pl.inj)
}

func (pl *TestScoreWithNormalizePlugin) ScoreExtensions() fwk.ScoreExtensions {
	return pl
}

// TestScorePlugin only implements ScorePlugin interface.
type TestScorePlugin struct {
	name string
	inj  injectedResult
}

func (pl *TestScorePlugin) Name() string {
	return pl.name
}

func (pl *TestScorePlugin) PreScore(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodes []fwk.NodeInfo) *fwk.Status {
	return fwk.NewStatus(fwk.Code(pl.inj.PreScoreStatus), injectReason)
}

func (pl *TestScorePlugin) Score(ctx context.Context, state fwk.CycleState, p *v1.Pod, nodeInfo fwk.NodeInfo) (int64, *fwk.Status) {
	return setScoreRes(pl.inj)
}

func (pl *TestScorePlugin) ScoreExtensions() fwk.ScoreExtensions {
	return nil
}

// PluginNotImplementingScore doesn't implement the ScorePlugin interface.
type PluginNotImplementingScore struct{}

func (pl *PluginNotImplementingScore) Name() string {
	return pluginNotImplementingScore
}
func newTestPlugin(_ context.Context, injArgs runtime.Object, f fwk.Handle) (fwk.Plugin, error) {
	return &TestPlugin{name: testPlugin}, nil
}

// TestPlugin implements all Plugin interfaces.
type TestPlugin struct {
	name string
	inj  injectedResult
}

func (pl *TestPlugin) AddPod(ctx context.Context, state fwk.CycleState, podToSchedule *v1.Pod, podInfoToAdd fwk.PodInfo, nodeInfo fwk.NodeInfo) *fwk.Status {
	return fwk.NewStatus(fwk.Code(pl.inj.PreFilterAddPodStatus), injectReason)
}
func (pl *TestPlugin) RemovePod(ctx context.Context, state fwk.CycleState, podToSchedule *v1.Pod, podInfoToRemove fwk.PodInfo, nodeInfo fwk.NodeInfo) *fwk.Status {
	return fwk.NewStatus(fwk.Code(pl.inj.PreFilterRemovePodStatus), injectReason)
}

func (pl *TestPlugin) Name() string {
	return pl.name
}

func (pl *TestPlugin) Less(fwk.QueuedEntityInfo, fwk.QueuedEntityInfo) bool {
	return false
}

func (pl *TestPlugin) Score(ctx context.Context, state fwk.CycleState, p *v1.Pod, nodeInfo fwk.NodeInfo) (int64, *fwk.Status) {
	return 0, fwk.NewStatus(fwk.Code(pl.inj.ScoreStatus), injectReason)
}

func (pl *TestPlugin) ScoreExtensions() fwk.ScoreExtensions {
	return nil
}

func (pl *TestPlugin) PreFilter(ctx context.Context, state fwk.CycleState, p *v1.Pod, nodes []fwk.NodeInfo) (*fwk.PreFilterResult, *fwk.Status) {
	return pl.inj.PreFilterResult, fwk.NewStatus(fwk.Code(pl.inj.PreFilterStatus), injectReason)
}

func (pl *TestPlugin) PlacementFeasible(ctx context.Context, placementCycleState fwk.PlacementCycleState, podGroup fwk.PodGroupInfo, args fwk.PlacementProgress) *fwk.Status {
	return fwk.NewStatus(fwk.Code(pl.inj.PlacementFeasibleStatus), injectReason)
}

func (pl *TestPlugin) PreFilterExtensions() fwk.PreFilterExtensions {
	return pl
}

func (pl *TestPlugin) Filter(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeInfo fwk.NodeInfo) *fwk.Status {
	return fwk.NewStatus(fwk.Code(pl.inj.FilterStatus), injectFilterReason)
}

func (pl *TestPlugin) PostFilter(_ context.Context, _ fwk.CycleState, _ *v1.Pod, _ fwk.NodeToStatusReader) (*fwk.PostFilterResult, *fwk.Status) {
	return nil, fwk.NewStatus(fwk.Code(pl.inj.PostFilterStatus), injectReason)
}

func (pl *TestPlugin) PreScore(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodes []fwk.NodeInfo) *fwk.Status {
	return fwk.NewStatus(fwk.Code(pl.inj.PreScoreStatus), injectReason)
}

func (pl *TestPlugin) Reserve(ctx context.Context, state fwk.CycleState, p *v1.Pod, nodeName string) *fwk.Status {
	return fwk.NewStatus(fwk.Code(pl.inj.ReserveStatus), injectReason)
}

func (pl *TestPlugin) Unreserve(ctx context.Context, state fwk.CycleState, p *v1.Pod, nodeName string) {
}

func (pl *TestPlugin) PreBindPreFlight(ctx context.Context, state fwk.CycleState, p *v1.Pod, nodeName string) (*fwk.PreBindPreFlightResult, *fwk.Status) {
	return &fwk.PreBindPreFlightResult{AllowParallel: false}, fwk.NewStatus(fwk.Code(pl.inj.PreBindPreFlightStatus), injectReason)
}

func (pl *TestPlugin) PreBind(ctx context.Context, state fwk.CycleState, p *v1.Pod, nodeName string) *fwk.Status {
	return fwk.NewStatus(fwk.Code(pl.inj.PreBindStatus), injectReason)
}

func (pl *TestPlugin) PostBind(ctx context.Context, state fwk.CycleState, p *v1.Pod, nodeName string) {
}

func (pl *TestPlugin) Permit(ctx context.Context, state fwk.CycleState, p *v1.Pod, nodeName string) (*fwk.Status, time.Duration) {
	return fwk.NewStatus(fwk.Code(pl.inj.PermitStatus), injectReason), pl.inj.PermitTimeout
}

func (pl *TestPlugin) Bind(ctx context.Context, state fwk.CycleState, p *v1.Pod, nodeName string) *fwk.Status {
	return fwk.NewStatus(fwk.Code(pl.inj.BindStatus), injectReason)
}

func (pl *TestPlugin) GeneratePlacements(ctx context.Context, state fwk.PodGroupCycleState, podGroup fwk.PodGroupInfo, parentPlacement *fwk.Placement) (*fwk.GeneratePlacementsResult, *fwk.Status) {
	return &fwk.GeneratePlacementsResult{Placements: pl.inj.GeneratePlacementsResult}, fwk.NewStatus(fwk.Code(pl.inj.GeneratePlacementsStatus), injectReason)
}

func (pl *TestPlugin) ScorePlacement(ctx context.Context, state fwk.PlacementCycleState, podGroup fwk.PodGroupInfo, placement *fwk.PodGroupAssignments) (int64, *fwk.Status) {
	return 0, fwk.NewStatus(fwk.Code(pl.inj.PlacementScoreStatus), injectReason)
}

func (pl *TestPlugin) PlacementScoreExtensions() fwk.PlacementScoreExtensions {
	return nil
}

func (pl *TestPlugin) PodGroupPostFilter(ctx context.Context, state fwk.PodGroupCycleState, pgInfo fwk.PodGroupInfo, pgSchedulingFunc fwk.PodGroupSchedulingFunc) (*fwk.PodGroupPostFilterResult, *fwk.Status) {
	return pl.inj.PodGroupPostFilterResult, fwk.NewStatus(fwk.Code(pl.inj.PodGroupPostFilterStatus), injectReason)
}

func (pl *TestPlugin) RankNodes(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodes []fwk.NodeInfo) ([]framework.NodeWithRank, *fwk.Status) {
	return nil, fwk.NewStatus(fwk.Code(pl.inj.RankNodesStatus), injectReason)
}

func newTestCloseErrorPlugin(_ context.Context, injArgs runtime.Object, f fwk.Handle) (fwk.Plugin, error) {
	return &TestCloseErrorPlugin{name: testCloseErrorPlugin}, nil
}

// TestCloseErrorPlugin implements for Close test.
type TestCloseErrorPlugin struct {
	name string
}

func (pl *TestCloseErrorPlugin) Name() string {
	return pl.name
}

var errClose = errors.New("close err")

func (pl *TestCloseErrorPlugin) Close() error {
	return errClose
}

// TestPreFilterPlugin only implements PreFilterPlugin interface.
type TestPreFilterPlugin struct {
	PreFilterCalled int
}

func (pl *TestPreFilterPlugin) Name() string {
	return preFilterPluginName
}

func (pl *TestPreFilterPlugin) PreFilter(ctx context.Context, state fwk.CycleState, p *v1.Pod, nodes []fwk.NodeInfo) (*fwk.PreFilterResult, *fwk.Status) {
	pl.PreFilterCalled++
	return nil, nil
}

func (pl *TestPreFilterPlugin) PreFilterExtensions() fwk.PreFilterExtensions {
	return nil
}

// TestPreFilterWithExtensionsPlugin implements Add/Remove interfaces.
type TestPreFilterWithExtensionsPlugin struct {
	PreFilterCalled int
	AddCalled       int
	RemoveCalled    int
}

func (pl *TestPreFilterWithExtensionsPlugin) Name() string {
	return preFilterWithExtensionsPluginName
}

func (pl *TestPreFilterWithExtensionsPlugin) PreFilter(ctx context.Context, state fwk.CycleState, p *v1.Pod, nodes []fwk.NodeInfo) (*fwk.PreFilterResult, *fwk.Status) {
	pl.PreFilterCalled++
	return nil, nil
}

func (pl *TestPreFilterWithExtensionsPlugin) AddPod(ctx context.Context, state fwk.CycleState, podToSchedule *v1.Pod,
	podInfoToAdd fwk.PodInfo, nodeInfo fwk.NodeInfo) *fwk.Status {
	pl.AddCalled++
	return nil
}

func (pl *TestPreFilterWithExtensionsPlugin) RemovePod(ctx context.Context, state fwk.CycleState, podToSchedule *v1.Pod,
	podInfoToRemove fwk.PodInfo, nodeInfo fwk.NodeInfo) *fwk.Status {
	pl.RemoveCalled++
	return nil
}

func (pl *TestPreFilterWithExtensionsPlugin) PreFilterExtensions() fwk.PreFilterExtensions {
	return pl
}

type TestDuplicatePlugin struct {
}

func (dp *TestDuplicatePlugin) Name() string {
	return duplicatePluginName
}

func (dp *TestDuplicatePlugin) PreFilter(ctx context.Context, state fwk.CycleState, p *v1.Pod, nodes []fwk.NodeInfo) (*fwk.PreFilterResult, *fwk.Status) {
	return nil, nil
}

func (dp *TestDuplicatePlugin) PreFilterExtensions() fwk.PreFilterExtensions {
	return nil
}

var _ fwk.PreFilterPlugin = &TestDuplicatePlugin{}

func newDuplicatePlugin(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
	return &TestDuplicatePlugin{}, nil
}

// TestPermitPlugin only implements PermitPlugin interface.
type TestPermitPlugin struct {
	PreFilterCalled int
}

func (pp *TestPermitPlugin) Name() string {
	return permitPlugin
}
func (pp *TestPermitPlugin) Permit(ctx context.Context, state fwk.CycleState, p *v1.Pod, nodeName string) (*fwk.Status, time.Duration) {
	return fwk.NewStatus(fwk.Wait), 10 * time.Second
}

var _ fwk.PreEnqueuePlugin = &TestPreEnqueuePlugin{}

type TestPreEnqueuePlugin struct{}

func (pl *TestPreEnqueuePlugin) Name() string {
	return preEnqueuePlugin
}

func (pl *TestPreEnqueuePlugin) PreEnqueue(ctx context.Context, p *v1.Pod) *fwk.Status {
	return nil
}

var _ fwk.QueueSortPlugin = &TestQueueSortPlugin{}

func newQueueSortPlugin(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
	return &TestQueueSortPlugin{}, nil
}

// TestQueueSortPlugin is a no-op implementation for QueueSort extension point.
type TestQueueSortPlugin struct{}

func (pl *TestQueueSortPlugin) Name() string {
	return queueSortPlugin
}

func (pl *TestQueueSortPlugin) Less(_, _ fwk.QueuedEntityInfo) bool {
	return false
}

var _ fwk.BindPlugin = &TestBindPlugin{}

func newBindPlugin(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
	return &TestBindPlugin{}, nil
}

// TestBindPlugin is a no-op implementation for Bind extension point.
type TestBindPlugin struct{}

func (t TestBindPlugin) Name() string {
	return bindPlugin
}

func (t TestBindPlugin) Bind(ctx context.Context, state fwk.CycleState, p *v1.Pod, nodeName string) *fwk.Status {
	return nil
}

// TestPlacementGeneratePlugin only implements GeneratePlacements extension point.
type TestPlacementGeneratePlugin struct {
	name       string
	inj        injectedResult
	generateFn func(fwk.PodGroupCycleState, *fwk.Placement) (*fwk.GeneratePlacementsResult, *fwk.Status)
}

func (pl *TestPlacementGeneratePlugin) Name() string {
	return pl.name
}

func (pl *TestPlacementGeneratePlugin) GeneratePlacements(ctx context.Context, state fwk.PodGroupCycleState, podGroup fwk.PodGroupInfo, parentPlacement *fwk.Placement) (*fwk.GeneratePlacementsResult, *fwk.Status) {
	if pl.generateFn != nil {
		return pl.generateFn(state, parentPlacement)
	}
	return &fwk.GeneratePlacementsResult{Placements: pl.inj.GeneratePlacementsResult}, fwk.NewStatus(fwk.Code(pl.inj.GeneratePlacementsStatus), injectReason)
}

func newTestPlacementGeneratePlugin(_ context.Context, injArgs runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
	var inj injectedResult
	if err := DecodeInto(injArgs, &inj); err != nil {
		return nil, err
	}
	return &TestPlacementGeneratePlugin{name: placementGeneratePlugin, inj: inj}, nil
}

func newTestPlacementGeneratePlugin2(_ context.Context, injArgs runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
	var inj injectedResult
	if err := DecodeInto(injArgs, &inj); err != nil {
		return nil, err
	}
	return &TestPlacementGeneratePlugin{name: placementGeneratePlugin2, inj: inj}, nil
}

// nolint:errcheck   // Ignore the error returned by Register as before
var registry = func() Registry {
	r := make(Registry)
	r.Register(scoreWithNormalizePlugin1, newScoreWithNormalizePlugin1)
	r.Register(scoreWithNormalizePlugin2, newScoreWithNormalizePlugin2)
	r.Register(scorePlugin1, newScorePlugin1)
	r.Register(scorePlugin2, newScorePlugin2)
	r.Register(pluginNotImplementingScore, newPluginNotImplementingScore)
	r.Register(duplicatePluginName, newDuplicatePlugin)
	r.Register(testPlugin, newTestPlugin)
	r.Register(queueSortPlugin, newQueueSortPlugin)
	r.Register(bindPlugin, newBindPlugin)
	r.Register(testCloseErrorPlugin, newTestCloseErrorPlugin)
	r.Register(placementGeneratePlugin, newTestPlacementGeneratePlugin)
	r.Register(placementGeneratePlugin2, newTestPlacementGeneratePlugin2)
	r.Register(placementScorePlugin1, newPlacementScorePluginFactory(placementScorePlugin1))
	r.Register(defaultPreemptionPlugin, newMockDefaultPreemptionPlugin)
	r.Register(postFilterOnlyPlugin1, newPostFilterOnlyPluginFactory(postFilterOnlyPlugin1))
	r.Register(postFilterOnlyPlugin2, newPostFilterOnlyPluginFactory(postFilterOnlyPlugin2))
	r.Register(filterAndPostFilterPlugin, newFilterAndPostFilterPlugin)
	r.Register(bothPostFilterPlugin, newBothPostFilterPlugin)
	return r
}()

var defaultWeights = map[string]int32{
	scoreWithNormalizePlugin1: 1,
	scoreWithNormalizePlugin2: 2,
	scorePlugin1:              1,
}

var state = framework.NewCycleState()

// Pod is only used for logging errors.
var pod = &v1.Pod{}
var node = &v1.Node{
	ObjectMeta: metav1.ObjectMeta{
		Name: nodeName,
	},
}
var lowPriority, highPriority = int32(0), int32(1000)
var lowPriorityPod = &v1.Pod{
	ObjectMeta: metav1.ObjectMeta{UID: "low"},
	Spec:       v1.PodSpec{Priority: &lowPriority},
}
var highPriorityPod = &v1.Pod{
	ObjectMeta: metav1.ObjectMeta{UID: "high"},
	Spec:       v1.PodSpec{Priority: &highPriority},
}
var nodes = []*v1.Node{
	{ObjectMeta: metav1.ObjectMeta{Name: "node1"}},
	{ObjectMeta: metav1.ObjectMeta{Name: "node2"}},
}

var (
	errInjectedStatus       = errors.New(injectReason)
	errInjectedFilterStatus = errors.New(injectFilterReason)
)

func newFrameworkWithQueueSortAndBind(ctx context.Context, r Registry, profile config.KubeSchedulerProfile, opts ...Option) (framework.Framework, error) {
	if _, ok := r[queueSortPlugin]; !ok {
		r[queueSortPlugin] = newQueueSortPlugin
	}
	if _, ok := r[bindPlugin]; !ok {
		r[bindPlugin] = newBindPlugin
	}

	if len(profile.Plugins.QueueSort.Enabled) == 0 {
		profile.Plugins.QueueSort.Enabled = append(profile.Plugins.QueueSort.Enabled, config.Plugin{Name: queueSortPlugin})
	}
	if len(profile.Plugins.Bind.Enabled) == 0 {
		profile.Plugins.Bind.Enabled = append(profile.Plugins.Bind.Enabled, config.Plugin{Name: bindPlugin})
	}
	return NewFramework(ctx, r, &profile, opts...)
}

func TestInitFrameworkWithScorePlugins(t *testing.T) {
	tests := []struct {
		name    string
		plugins *config.Plugins
		// If initErr is true, we expect framework initialization to fail.
		initErr bool
	}{
		{
			name:    "enabled Score plugin doesn't exist in registry",
			plugins: buildScoreConfigDefaultWeights("notExist"),
			initErr: true,
		},
		{
			name:    "enabled Score plugin doesn't extend the ScorePlugin interface",
			plugins: buildScoreConfigDefaultWeights(pluginNotImplementingScore),
			initErr: true,
		},
		{
			name:    "Score plugins are nil",
			plugins: &config.Plugins{},
		},
		{
			name:    "enabled Score plugin list is empty",
			plugins: buildScoreConfigDefaultWeights(),
		},
		{
			name:    "enabled plugin only implements ScorePlugin interface",
			plugins: buildScoreConfigDefaultWeights(scorePlugin1),
		},
		{
			name:    "enabled plugin implements ScoreWithNormalizePlugin interface",
			plugins: buildScoreConfigDefaultWeights(scoreWithNormalizePlugin1),
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			profile := config.KubeSchedulerProfile{Plugins: tt.plugins}
			_, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			_, err := newFrameworkWithQueueSortAndBind(ctx, registry, profile)
			if tt.initErr && err == nil {
				t.Fatal("Framework initialization should fail")
			}
			if !tt.initErr && err != nil {
				t.Fatalf("Failed to create framework for testing: %v", err)
			}
		})
	}
}

func TestNewFrameworkErrors(t *testing.T) {
	tests := []struct {
		name      string
		plugins   *config.Plugins
		pluginCfg []config.PluginConfig
		wantErr   string
	}{
		{
			name: "duplicate plugin name",
			plugins: &config.Plugins{
				PreFilter: config.PluginSet{
					Enabled: []config.Plugin{
						{Name: duplicatePluginName, Weight: 1},
						{Name: duplicatePluginName, Weight: 1},
					},
				},
			},
			pluginCfg: []config.PluginConfig{
				{Name: duplicatePluginName},
			},
			wantErr: "already registered",
		},
		{
			name: "duplicate plugin config",
			plugins: &config.Plugins{
				PreFilter: config.PluginSet{
					Enabled: []config.Plugin{
						{Name: duplicatePluginName, Weight: 1},
					},
				},
			},
			pluginCfg: []config.PluginConfig{
				{Name: duplicatePluginName},
				{Name: duplicatePluginName},
			},
			wantErr: "repeated config for plugin",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			profile := &config.KubeSchedulerProfile{
				Plugins:      tc.plugins,
				PluginConfig: tc.pluginCfg,
			}
			_, err := NewFramework(ctx, registry, profile)
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Errorf("Unexpected error, got %v, expect: %s", err, tc.wantErr)
			}
		})
	}
}

// TestNewFramework_MultiplePlacementGenerate verifies that registering more than one
// PlacementGenerate plugin is allowed (it used to be rejected at construction time).
func TestNewFramework_MultiplePlacementGenerate(t *testing.T) {
	_, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	profile := &config.KubeSchedulerProfile{
		Plugins: &config.Plugins{
			QueueSort: config.PluginSet{Enabled: []config.Plugin{{Name: queueSortPlugin}}},
			Bind:      config.PluginSet{Enabled: []config.Plugin{{Name: bindPlugin}}},
			PlacementGenerate: config.PluginSet{Enabled: []config.Plugin{
				{Name: placementGeneratePlugin},
				{Name: placementGeneratePlugin2},
			}},
		},
		PluginConfig: []config.PluginConfig{
			{Name: queueSortPlugin},
			{Name: bindPlugin},
			{Name: placementGeneratePlugin},
			{Name: placementGeneratePlugin2},
		},
	}

	fw, err := NewFramework(ctx, registry, profile)
	if err != nil {
		t.Fatalf("NewFramework with two PlacementGenerate plugins failed: %v", err)
	}
	impl, ok := fw.(*frameworkImpl)
	if !ok {
		t.Fatalf("expected *frameworkImpl, got %T", fw)
	}
	if got := len(impl.placementGeneratePlugins); got != 2 {
		t.Errorf("expected 2 PlacementGenerate plugins, got %d", got)
	}
}

func TestPodGroupPostFilterPlugins(t *testing.T) {
	tests := []struct {
		name                   string
		plugins                *config.Plugins
		wantPodGroupPostFilter bool
		expectError            bool
	}{
		{
			name: "should fill pod group post filter when explicitly configured with default preemption",
			plugins: &config.Plugins{
				QueueSort: config.PluginSet{
					Enabled: []config.Plugin{
						{Name: queueSortPlugin},
					},
				},
				Bind: config.PluginSet{
					Enabled: []config.Plugin{
						{Name: bindPlugin},
					},
				},
				PostFilter: config.PluginSet{
					Enabled: []config.Plugin{
						{Name: defaultPreemptionPlugin},
					},
				},
				PodGroupPostFilter: config.PluginSet{
					Enabled: []config.Plugin{
						{Name: defaultPreemptionPlugin},
					},
				},
			},
			wantPodGroupPostFilter: true,
		},
		{
			name: "should not fill pod group post filter when not configured",
			plugins: &config.Plugins{
				QueueSort: config.PluginSet{
					Enabled: []config.Plugin{
						{Name: queueSortPlugin},
					},
				},
				Bind: config.PluginSet{
					Enabled: []config.Plugin{
						{Name: bindPlugin},
					},
				},
				PostFilter: config.PluginSet{
					Enabled: []config.Plugin{
						{Name: defaultPreemptionPlugin},
					},
				},
			},
			wantPodGroupPostFilter: false,
		},
		{
			name: "should fail framework initialization when configured plugin does not implement PodGroupPostFilterPlugin interface",
			plugins: &config.Plugins{
				QueueSort: config.PluginSet{
					Enabled: []config.Plugin{
						{Name: queueSortPlugin},
					},
				},
				Bind: config.PluginSet{
					Enabled: []config.Plugin{
						{Name: bindPlugin},
					},
				},
				PodGroupPostFilter: config.PluginSet{
					Enabled: []config.Plugin{
						{Name: bindPlugin},
					},
				},
			},
			expectError: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			profile := &config.KubeSchedulerProfile{
				Plugins: tc.plugins,
			}
			f, err := NewFramework(ctx, registry, profile)
			if tc.expectError {
				if err == nil {
					t.Errorf("Expected framework initialization to fail, but it succeeded")
				}
				return
			}
			if err != nil {
				t.Fatalf("Unexpected framework initialization error: %v", err)
			}

			if tc.wantPodGroupPostFilter && len(f.(*frameworkImpl).podGroupPostFilterPlugins) != 1 {
				t.Errorf("Expected 1 pod group post filter plugin, got %d", len(f.(*frameworkImpl).podGroupPostFilterPlugins))
			}
			if !tc.wantPodGroupPostFilter && len(f.(*frameworkImpl).podGroupPostFilterPlugins) != 0 {
				t.Errorf("Expected 0 pod group post filter plugin, got %d", len(f.(*frameworkImpl).podGroupPostFilterPlugins))
			}
		})
	}
}

func TestPostFilterWithoutPodGroupPostFilterWarning(t *testing.T) {
	const (
		wantNotImplementedMsg = "PostFilter plugin does not implement PodGroupPostFilterPlugin; it will not be run for PodGroups or CompositePodGroups"
		wantNotEnabledMsg     = "PostFilter plugin implements PodGroupPostFilterPlugin but is not enabled; it will not be run for PodGroups or CompositePodGroups"
	)
	tests := []struct {
		name                       string
		genericWorkloadEnabled     bool
		multiPointPlugins          []config.Plugin
		filterPlugins              []config.Plugin
		postFilterPlugins          []config.Plugin
		podGroupPostFilterPlugins  []config.Plugin
		podGroupPostFilterDisabled []config.Plugin
		wantErrorLogs              []ktesting.LogEntry
	}{
		{
			name:                   "GenericWorkload enabled, PostFilter plugin is also enabled at PodGroupPostFilter",
			genericWorkloadEnabled: true,
			postFilterPlugins: []config.Plugin{
				{Name: defaultPreemptionPlugin},
			},
			podGroupPostFilterPlugins: []config.Plugin{
				{Name: defaultPreemptionPlugin},
			},
		},
		{
			name:                   "GenericWorkload enabled, PostFilter plugin implementing PodGroupPostFilterPlugin is enabled only at PostFilter",
			genericWorkloadEnabled: true,
			postFilterPlugins: []config.Plugin{
				{Name: defaultPreemptionPlugin},
			},
			wantErrorLogs: []ktesting.LogEntry{
				{Type: ktesting.LogError, Message: wantNotEnabledMsg, ParameterKVList: []any{"plugin", defaultPreemptionPlugin, "profile", testProfileName}},
			},
		},
		{
			name:                   "GenericWorkload enabled, PostFilter plugin does not implement PodGroupPostFilterPlugin",
			genericWorkloadEnabled: true,
			postFilterPlugins: []config.Plugin{
				{Name: postFilterOnlyPlugin1},
			},
			wantErrorLogs: []ktesting.LogEntry{
				{Type: ktesting.LogError, Message: wantNotImplementedMsg, ParameterKVList: []any{"plugin", postFilterOnlyPlugin1, "profile", testProfileName}},
			},
		},
		{
			name:                   "GenericWorkload enabled, multiple PostFilter plugins with and without PodGroupPostFilterPlugin",
			genericWorkloadEnabled: true,
			postFilterPlugins: []config.Plugin{
				{Name: defaultPreemptionPlugin},
				{Name: postFilterOnlyPlugin1},
				{Name: postFilterOnlyPlugin2},
			},
			podGroupPostFilterPlugins: []config.Plugin{
				{Name: defaultPreemptionPlugin},
			},
			wantErrorLogs: []ktesting.LogEntry{
				{Type: ktesting.LogError, Message: wantNotImplementedMsg, ParameterKVList: []any{"plugin", postFilterOnlyPlugin1, "profile", testProfileName}},
				{Type: ktesting.LogError, Message: wantNotImplementedMsg, ParameterKVList: []any{"plugin", postFilterOnlyPlugin2, "profile", testProfileName}},
			},
		},
		{
			name:                   "GenericWorkload disabled, PostFilter plugin is also enabled at PodGroupPostFilter",
			genericWorkloadEnabled: false,
			postFilterPlugins: []config.Plugin{
				{Name: defaultPreemptionPlugin},
			},
			podGroupPostFilterPlugins: []config.Plugin{
				{Name: defaultPreemptionPlugin},
			},
		},
		{
			name:                   "GenericWorkload disabled, PostFilter plugin implementing PodGroupPostFilterPlugin is enabled only at PostFilter",
			genericWorkloadEnabled: false,
			postFilterPlugins: []config.Plugin{
				{Name: defaultPreemptionPlugin},
			},
		},
		{
			name:                   "GenericWorkload disabled, PostFilter plugin does not implement PodGroupPostFilterPlugin",
			genericWorkloadEnabled: false,
			postFilterPlugins: []config.Plugin{
				{Name: postFilterOnlyPlugin1},
			},
		},
		{
			name:                   "GenericWorkload enabled, MultiPoint plugin does not implement PodGroupPostFilterPlugin",
			genericWorkloadEnabled: true,
			multiPointPlugins: []config.Plugin{
				{Name: postFilterOnlyPlugin1},
				{Name: bothPostFilterPlugin},
			},
			wantErrorLogs: []ktesting.LogEntry{
				{Type: ktesting.LogError, Message: wantNotImplementedMsg, ParameterKVList: []any{"plugin", postFilterOnlyPlugin1, "profile", testProfileName}},
			},
		},
		{
			name:                   "GenericWorkload enabled, MultiPoint plugin disabled at PodGroupPostFilter",
			genericWorkloadEnabled: true,
			multiPointPlugins: []config.Plugin{
				{Name: bothPostFilterPlugin},
			},
			podGroupPostFilterDisabled: []config.Plugin{
				{Name: bothPostFilterPlugin},
			},
			wantErrorLogs: []ktesting.LogEntry{
				{Type: ktesting.LogError, Message: wantNotEnabledMsg, ParameterKVList: []any{"plugin", bothPostFilterPlugin, "profile", testProfileName}},
			},
		},
		{
			name:                   "GenericWorkload enabled, plugin implementing PostFilter is enabled only at Filter",
			genericWorkloadEnabled: true,
			filterPlugins: []config.Plugin{
				{Name: filterAndPostFilterPlugin},
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.GenericWorkload, tc.genericWorkloadEnabled)

			logger := ktesting.NewLogger(t, ktesting.NewConfig(ktesting.BufferLogs(true)))
			ctx, cancel := context.WithCancel(klog.NewContext(context.Background(), logger))
			defer cancel()

			profile := config.KubeSchedulerProfile{
				SchedulerName: testProfileName,
				Plugins: &config.Plugins{
					MultiPoint: config.PluginSet{
						Enabled: tc.multiPointPlugins,
					},
					Filter: config.PluginSet{
						Enabled: tc.filterPlugins,
					},
					PostFilter: config.PluginSet{
						Enabled: tc.postFilterPlugins,
					},
					PodGroupPostFilter: config.PluginSet{
						Enabled:  tc.podGroupPostFilterPlugins,
						Disabled: tc.podGroupPostFilterDisabled,
					},
				},
			}
			if _, err := newFrameworkWithQueueSortAndBind(ctx, registry, profile); err != nil {
				t.Fatalf("Unexpected framework initialization error: %v", err)
			}
			var gotErrorLogs []ktesting.LogEntry
			for _, entry := range logger.GetSink().(ktesting.Underlier).GetBuffer().Data() {
				if entry.Type == ktesting.LogError {
					gotErrorLogs = append(gotErrorLogs, entry)
				}
			}
			if diff := cmp.Diff(tc.wantErrorLogs, gotErrorLogs, cmpopts.IgnoreFields(ktesting.LogEntry{}, "Timestamp")); diff != "" {
				t.Errorf("Unexpected error logs (-want,+got):\n%s", diff)
			}
		})
	}
}

type testPostFilterOnlyPlugin struct {
	name string
}

func (pl *testPostFilterOnlyPlugin) Name() string {
	return pl.name
}

func (pl *testPostFilterOnlyPlugin) PostFilter(_ context.Context, _ fwk.CycleState, _ *v1.Pod, _ fwk.NodeToStatusReader) (*fwk.PostFilterResult, *fwk.Status) {
	return nil, nil
}

var _ fwk.PostFilterPlugin = &testPostFilterOnlyPlugin{}

func newPostFilterOnlyPluginFactory(name string) func(context.Context, runtime.Object, fwk.Handle) (fwk.Plugin, error) {
	return func(context.Context, runtime.Object, fwk.Handle) (fwk.Plugin, error) {
		return &testPostFilterOnlyPlugin{name: name}, nil
	}
}

// testFilterAndPostFilterPlugin implements FilterPlugin and PostFilterPlugin, but not PodGroupPostFilterPlugin.
type testFilterAndPostFilterPlugin struct {
	testPostFilterOnlyPlugin
}

func (pl *testFilterAndPostFilterPlugin) Filter(_ context.Context, _ fwk.CycleState, _ *v1.Pod, _ fwk.NodeInfo) *fwk.Status {
	return nil
}

var (
	_ fwk.FilterPlugin     = &testFilterAndPostFilterPlugin{}
	_ fwk.PostFilterPlugin = &testFilterAndPostFilterPlugin{}
)

func newFilterAndPostFilterPlugin(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
	return &testFilterAndPostFilterPlugin{testPostFilterOnlyPlugin: testPostFilterOnlyPlugin{name: filterAndPostFilterPlugin}}, nil
}

// testBothPostFilterPlugin implements PostFilterPlugin and PodGroupPostFilterPlugin only, so
// MultiPoint expansion does not add it to QueueSort or Bind.
type testBothPostFilterPlugin struct {
	testPostFilterOnlyPlugin
}

func (pl *testBothPostFilterPlugin) PodGroupPostFilter(_ context.Context, _ fwk.PodGroupCycleState, _ fwk.PodGroupInfo, _ fwk.PodGroupSchedulingFunc) (*fwk.PodGroupPostFilterResult, *fwk.Status) {
	return nil, nil
}

var _ fwk.PodGroupPostFilterPlugin = &testBothPostFilterPlugin{}

func newBothPostFilterPlugin(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
	return &testBothPostFilterPlugin{testPostFilterOnlyPlugin: testPostFilterOnlyPlugin{name: bothPostFilterPlugin}}, nil
}

// mockDefaultPreemptionPlugin is used to simulate a default preemption plugin that implements PodGroupPostFilterPlugin
type mockDefaultPreemptionPlugin struct {
	TestPlugin
}

func (pl *mockDefaultPreemptionPlugin) PodGroupPostFilter(ctx context.Context, state fwk.PodGroupCycleState, pgInfo fwk.PodGroupInfo, pgSchedulingFunc fwk.PodGroupSchedulingFunc) (*fwk.PodGroupPostFilterResult, *fwk.Status) {
	return nil, nil
}

func newMockDefaultPreemptionPlugin(_ context.Context, injArgs runtime.Object, f fwk.Handle) (fwk.Plugin, error) {
	return &mockDefaultPreemptionPlugin{TestPlugin: TestPlugin{name: defaultPreemptionPlugin}}, nil
}

func TestRunPodGroupPostFilterPlugins(t *testing.T) {
	pod1 := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "default", Name: "p1"}}
	tests := []struct {
		name                string
		podGroupInfo        *framework.QueuedPodGroupInfo
		plugins             []*TestPlugin
		featureFlagEnabeled bool
		expectedStatus      *fwk.Status
		expectedResult      *fwk.PodGroupPostFilterResult
	}{
		{
			name:                "no registered plugins",
			podGroupInfo:        newQueuedPodGroupInfoForTest("default", "pg1"),
			featureFlagEnabeled: true,
			expectedStatus:      fwk.NewStatus(fwk.Unschedulable),
		},
		{
			name:                "generic workload feature is disabled",
			podGroupInfo:        newQueuedPodGroupInfoForTest("default", "pg1"),
			featureFlagEnabeled: false,
			expectedStatus:      fwk.NewStatus(fwk.Unschedulable, "generic workload feature is disabled, cannot perform PodGroupPostFilter"),
		},
		{
			name:         "first plugin returns error",
			podGroupInfo: newQueuedPodGroupInfoForTest("default", "pg1"),
			plugins: []*TestPlugin{
				{
					name: "plugin1",
					inj: injectedResult{
						PodGroupPostFilterStatus: int(fwk.Error),
					},
				},
			},
			featureFlagEnabeled: true,
			expectedStatus:      fwk.NewStatus(fwk.Error, "error in \"plugin1\" PodGroupPostFilter plugins: "+injectReason).WithPlugin("plugin1"),
		},
		{
			name:         "first plugin returns non supported status: Skip",
			podGroupInfo: newQueuedPodGroupInfoForTest("default", "pg1"),
			plugins: []*TestPlugin{
				{
					name: "plugin1",
					inj: injectedResult{
						PodGroupPostFilterStatus: int(fwk.Skip),
					},
				},
			},
			featureFlagEnabeled: true,
			expectedStatus:      fwk.NewStatus(fwk.Error, "error in \"plugin1\" PodGroupPostFilter plugins: "+injectReason).WithPlugin("plugin1"),
		},
		{
			name:         "first plugin returns success",
			podGroupInfo: newQueuedPodGroupInfoForTest("default", "pg1"),
			plugins: []*TestPlugin{
				{
					name: "plugin1",
					inj: injectedResult{
						PodGroupPostFilterStatus: int(fwk.Success),
						PodGroupPostFilterResult: &fwk.PodGroupPostFilterResult{
							NominatingInfos: map[types.NamespacedName]*fwk.NominatingInfo{
								{Namespace: pod1.Namespace, Name: pod1.Name}: {NominatedNodeName: "node1"},
							},
						},
					},
				},
				{
					name: "plugin2",
					inj: injectedResult{
						PodGroupPostFilterStatus: int(fwk.Unschedulable),
					},
				},
			},
			featureFlagEnabeled: true,
			expectedStatus:      fwk.NewStatus(fwk.Success, injectReason),
			expectedResult: &fwk.PodGroupPostFilterResult{
				NominatingInfos: map[types.NamespacedName]*fwk.NominatingInfo{
					{Namespace: pod1.Namespace, Name: pod1.Name}: {NominatedNodeName: "node1"},
				},
			},
		},
		{
			name:         "first plugin returns UnschedulableAndUnresolvable",
			podGroupInfo: newQueuedPodGroupInfoForTest("default", "pg1"),
			plugins: []*TestPlugin{
				{
					name: "plugin1",
					inj: injectedResult{
						PodGroupPostFilterStatus: int(fwk.UnschedulableAndUnresolvable),
					},
				},
				{
					name: "plugin2",
					inj: injectedResult{
						PodGroupPostFilterStatus: int(fwk.Success),
					},
				},
			},
			featureFlagEnabeled: true,
			expectedStatus:      fwk.NewStatus(fwk.UnschedulableAndUnresolvable, injectReason).WithPlugin("plugin1"),
		},
		{
			name:         "first plugin returns Unschedulable, second returns success",
			podGroupInfo: newQueuedPodGroupInfoForTest("default", "pg1"),
			plugins: []*TestPlugin{
				{
					name: "plugin1",
					inj: injectedResult{
						PodGroupPostFilterStatus: int(fwk.Unschedulable),
					},
				},
				{
					name: "plugin2",
					inj: injectedResult{
						PodGroupPostFilterStatus: int(fwk.Success),
						PodGroupPostFilterResult: &fwk.PodGroupPostFilterResult{
							NominatingInfos: map[types.NamespacedName]*fwk.NominatingInfo{
								{Namespace: pod1.Namespace, Name: pod1.Name}: {NominatedNodeName: "node2"},
							},
						},
					},
				},
			},
			featureFlagEnabeled: true,
			expectedStatus:      fwk.NewStatus(fwk.Success, injectReason),
			expectedResult: &fwk.PodGroupPostFilterResult{
				NominatingInfos: map[types.NamespacedName]*fwk.NominatingInfo{
					{Namespace: pod1.Namespace, Name: pod1.Name}: {NominatedNodeName: "node2"},
				},
			},
		},
		{
			name:         "all plugins return Unschedulable, aggregate reasons",
			podGroupInfo: newQueuedPodGroupInfoForTest("default", "pg1"),
			plugins: []*TestPlugin{
				{
					name: "plugin1",
					inj: injectedResult{
						PodGroupPostFilterStatus: int(fwk.Unschedulable),
					},
				},
				{
					name: "plugin2",
					inj: injectedResult{
						PodGroupPostFilterStatus: int(fwk.Unschedulable),
					},
				},
			},
			featureFlagEnabeled: true,
			expectedStatus:      fwk.NewStatus(fwk.Unschedulable, injectReason, injectReason).WithPlugin("plugin1"),
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
				features.GenericWorkload: tc.featureFlagEnabeled,
			})
			_, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			reg := Registry{}
			maps.Copy(reg, registry)
			var enabledPlugins []config.Plugin
			for _, pl := range tc.plugins {
				name := pl.name
				tmpPl := pl
				reg[name] = func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
					return tmpPl, nil
				}
				enabledPlugins = append(enabledPlugins, config.Plugin{Name: name})
			}

			profileCfg := config.KubeSchedulerProfile{
				Plugins: &config.Plugins{
					QueueSort: config.PluginSet{
						Enabled: []config.Plugin{{Name: queueSortPlugin}},
					},
					Bind: config.PluginSet{
						Enabled: []config.Plugin{{Name: bindPlugin}},
					},
					PostFilter: config.PluginSet{
						Enabled: enabledPlugins,
					},
				},
			}

			client := clientsetfake.NewClientset()
			informerFactory := informers.NewSharedInformerFactory(client, 0)

			schedFwk, err := NewFramework(ctx, reg, &profileCfg,
				WithInformerFactory(informerFactory),
				WithClientSet(client),
			)
			if err != nil {
				t.Fatalf("Failed to create framework: %v", err)
			}

			fwkImpl := schedFwk.(*frameworkImpl)
			var postFilterPlugins []fwk.PodGroupPostFilterPlugin
			for _, pl := range tc.plugins {
				postFilterPlugins = append(postFilterPlugins, pl)
			}
			fwkImpl.podGroupPostFilterPlugins = postFilterPlugins

			var pgSchedulingFunc fwk.PodGroupSchedulingFunc = func(_ context.Context, _ fwk.PodGroupCycleState) (*fwk.PodGroupAssignments, *fwk.Status) {
				return &fwk.PodGroupAssignments{}, nil
			}

			state := framework.NewCycleState()
			res, status := schedFwk.RunPodGroupPostFilterPlugins(ctx, state, tc.podGroupInfo, pgSchedulingFunc)

			if status.Code() != tc.expectedStatus.Code() || status.Message() != tc.expectedStatus.Message() {
				t.Errorf("Expected status %v, got %v", tc.expectedStatus, status)
			}

			if diff := cmp.Diff(tc.expectedResult, res, cmpopts.IgnoreUnexported(v1.Pod{})); diff != "" {
				t.Errorf("Unexpected result (-want, +got):\n%s", diff)
			}

		})
	}
}

type mockPlacementFeasiblePlugin struct {
	name   string
	status *fwk.Status
	called bool
}

func (p *mockPlacementFeasiblePlugin) Name() string { return p.name }

func (p *mockPlacementFeasiblePlugin) PlacementFeasible(ctx context.Context, placementCycleState fwk.PlacementCycleState, podGroup fwk.PodGroupInfo, args fwk.PlacementProgress) *fwk.Status {
	p.called = true
	return p.status
}

func TestRunPlacementFeasiblePlugins(t *testing.T) {
	tests := []struct {
		name           string
		plugins        []*mockPlacementFeasiblePlugin
		expectedStatus *fwk.Status
		expectedCalled []bool
	}{
		{
			name: "All plugins succeed",
			plugins: []*mockPlacementFeasiblePlugin{
				{name: "p1", status: nil},
				{name: "p2", status: nil},
			},
			expectedStatus: nil,
			expectedCalled: []bool{true, true},
		},
		{
			name: "First plugin returns Wait, continues",
			plugins: []*mockPlacementFeasiblePlugin{
				{name: "p1", status: fwk.NewStatus(fwk.Wait, "wait")},
				{name: "p2", status: nil},
			},
			expectedStatus: fwk.NewStatus(fwk.Wait, "wait").WithPlugin("p1"),
			expectedCalled: []bool{true, true},
		},
		{
			name: "First plugin returns Unschedulable, breaks",
			plugins: []*mockPlacementFeasiblePlugin{
				{name: "p1", status: fwk.NewStatus(fwk.Unschedulable, "unschedulable")},
				{name: "p2", status: nil},
			},
			expectedStatus: fwk.NewStatus(fwk.Unschedulable, "unschedulable").WithPlugin("p1"),
			expectedCalled: []bool{true, false},
		},
		{
			name: "First plugin returns Wait, second returns Unschedulable, returns Unschedulable",
			plugins: []*mockPlacementFeasiblePlugin{
				{name: "p1", status: fwk.NewStatus(fwk.Wait, "wait")},
				{name: "p2", status: fwk.NewStatus(fwk.Unschedulable, "unschedulable")},
			},
			expectedStatus: fwk.NewStatus(fwk.Unschedulable, "unschedulable").WithPlugin("p2"),
			expectedCalled: []bool{true, true},
		},
		{
			name: "First plugin returns Wait, second returns Wait, returns last Wait",
			plugins: []*mockPlacementFeasiblePlugin{
				{name: "p1", status: fwk.NewStatus(fwk.Wait, "wait1")},
				{name: "p2", status: fwk.NewStatus(fwk.Wait, "wait2")},
			},
			expectedStatus: fwk.NewStatus(fwk.Wait, "wait2").WithPlugin("p2"),
			expectedCalled: []bool{true, true},
		},
		{
			name: "Plugin returns Error, breaks",
			plugins: []*mockPlacementFeasiblePlugin{
				{name: "p1", status: fwk.NewStatus(fwk.Error, "error")},
				{name: "p2", status: nil},
			},
			expectedStatus: fwk.AsStatus(fmt.Errorf("running PlacementFeasible plugin: %w", errors.New("error"))).WithPlugin("p1"),
			expectedCalled: []bool{true, false},
		},
		{
			name: "Plugin returns unexpected status, breaks",
			plugins: []*mockPlacementFeasiblePlugin{
				{name: "p1", status: fwk.NewStatus(fwk.Skip, "error")},
				{name: "p2", status: nil},
			},
			expectedStatus: fwk.AsStatus(fmt.Errorf("unexpected status code (Skip) from PlacementFeasible plugin: error")).WithPlugin("p1"),
			expectedCalled: []bool{true, false},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			f := &frameworkImpl{
				placementFeasiblePlugins: make([]fwk.PlacementFeasiblePlugin, len(tc.plugins)),
			}
			for i, p := range tc.plugins {
				f.placementFeasiblePlugins[i] = p
			}

			podGroupInfo := &framework.PodGroupInfo{
				GenericPodGroup: fwk.NewGenericPodGroup(st.MakePodGroup().Name("pg").Namespace("default").Obj()),
			}
			status := f.RunPlacementFeasiblePlugins(ctx, framework.NewCycleState(), podGroupInfo, fwk.PlacementProgress{})

			if diff := cmp.Diff(tc.expectedStatus, status, statusCmpOpts...); diff != "" {
				t.Errorf("Unexpected status (-want, +got):\n%s", diff)
			}

			for i, p := range tc.plugins {
				if p.called != tc.expectedCalled[i] {
					t.Errorf("Expected plugin %s called=%v, got %v", p.name, tc.expectedCalled[i], p.called)
				}
			}
		})
	}
}

type mockPodGroupPostFilterOnlyPlugin struct {
	name string
}

func (p *mockPodGroupPostFilterOnlyPlugin) Name() string { return p.name }

func (p *mockPodGroupPostFilterOnlyPlugin) PodGroupPostFilter(ctx context.Context, state fwk.PodGroupCycleState, pgInfo fwk.PodGroupInfo, pgSchedulingFunc fwk.PodGroupSchedulingFunc) (*fwk.PodGroupPostFilterResult, *fwk.Status) {
	return nil, nil
}

func (p *mockPodGroupPostFilterOnlyPlugin) Reserve(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeName string) *fwk.Status {
	return nil
}

func (p *mockPodGroupPostFilterOnlyPlugin) Unreserve(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeName string) {
}

type mockRankNodesPlugin struct {
	name   string
	ranked []framework.NodeWithRank
	status *fwk.Status
	called bool
}

func (p *mockRankNodesPlugin) Name() string { return p.name }

func (p *mockRankNodesPlugin) PostFilter(ctx context.Context, state fwk.CycleState, pod *v1.Pod, filteredNodeStatusMap fwk.NodeToStatusReader) (*fwk.PostFilterResult, *fwk.Status) {
	return nil, nil
}

func (p *mockRankNodesPlugin) PodGroupPostFilter(ctx context.Context, state fwk.PodGroupCycleState, pgInfo fwk.PodGroupInfo, pgSchedulingFunc fwk.PodGroupSchedulingFunc) (*fwk.PodGroupPostFilterResult, *fwk.Status) {
	return nil, nil
}

func (p *mockRankNodesPlugin) Reserve(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeName string) *fwk.Status {
	return nil
}

func (p *mockRankNodesPlugin) Unreserve(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeName string) {
}

func (p *mockRankNodesPlugin) RankNodes(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodes []fwk.NodeInfo) ([]framework.NodeWithRank, *fwk.Status) {
	p.called = true
	return p.ranked, p.status
}

func TestNewFramework_RankNodes(t *testing.T) {
	tests := []struct {
		name                      string
		genericWorkloadEnabled    bool
		implementsRankNodes       bool
		disablePodGroupPostFilter bool
		disableReserve            bool
		wantRankNodes             bool
	}{
		{
			name:                   "GenericWorkload enabled, PodGroupPostFilter and Reserve enabled, plugin implements RankNodesPlugin",
			genericWorkloadEnabled: true,
			implementsRankNodes:    true,
			wantRankNodes:          true,
		},
		{
			name:                   "GenericWorkload disabled, PodGroupPostFilter and Reserve enabled, plugin implements RankNodesPlugin",
			genericWorkloadEnabled: false,
			implementsRankNodes:    true,
			wantRankNodes:          false,
		},
		{
			name:                   "GenericWorkload enabled, PodGroupPostFilter and Reserve enabled, plugin does not implement RankNodesPlugin",
			genericWorkloadEnabled: true,
			implementsRankNodes:    false,
			wantRankNodes:          false,
		},
		{
			name:                      "GenericWorkload enabled, PodGroupPostFilter disabled, Reserve enabled",
			genericWorkloadEnabled:    true,
			implementsRankNodes:       true,
			disablePodGroupPostFilter: true,
			wantRankNodes:             false,
		},
		{
			name:                   "GenericWorkload enabled, PodGroupPostFilter enabled, Reserve disabled",
			genericWorkloadEnabled: true,
			implementsRankNodes:    true,
			disableReserve:         true,
			wantRankNodes:          false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
				features.GenericWorkload: tc.genericWorkloadEnabled,
			})

			_, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			reg := Registry{}
			const pluginName = names.DefaultPreemption
			if err := reg.Register(pluginName, func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
				if tc.implementsRankNodes {
					return &mockRankNodesPlugin{name: pluginName}, nil
				}
				return &mockPodGroupPostFilterOnlyPlugin{name: pluginName}, nil
			}); err != nil {
				t.Fatalf("Failed to register plugin: %v", err)
			}

			plugins := &config.Plugins{}
			if tc.disablePodGroupPostFilter {
				plugins.PostFilter = config.PluginSet{
					Enabled: []config.Plugin{{Name: pluginName}},
				}
			} else {
				plugins.PodGroupPostFilter = config.PluginSet{
					Enabled: []config.Plugin{{Name: pluginName}},
				}
			}
			if !tc.disableReserve {
				plugins.Reserve = config.PluginSet{
					Enabled: []config.Plugin{{Name: pluginName}},
				}
			}
			profile := config.KubeSchedulerProfile{
				Plugins: plugins,
			}

			f, err := newFrameworkWithQueueSortAndBind(ctx, reg, profile)
			if err != nil {
				t.Fatalf("Failed to create framework: %v", err)
			}

			rankNodesPlugins := f.(*frameworkImpl).rankNodesPlugins
			if tc.wantRankNodes {
				if len(rankNodesPlugins) != 1 || rankNodesPlugins[0].Name() != pluginName {
					t.Errorf("Expected %s in rankNodesPlugins, got: %v", pluginName, rankNodesPlugins)
				}
			} else if len(rankNodesPlugins) != 0 {
				t.Errorf("Expected empty rankNodesPlugins, got: %v", rankNodesPlugins)
			}
		})
	}
}

type mockSigningRankNodesPlugin struct {
	mockRankNodesPlugin
}

func (p *mockSigningRankNodesPlugin) SignPod(_ context.Context, pod *v1.Pod) ([]fwk.SignFragment, *fwk.Status) {
	return []fwk.SignFragment{{Key: "tier", Value: pod.Labels["tier"]}}, nil
}

func TestSignPod_RankNodesPlugin(t *testing.T) {
	tests := []struct {
		name       string
		signPlugin bool
		podA       *v1.Pod
		podB       *v1.Pod
		wantSignA  bool
	}{
		{
			name:      "RankNodesPlugin without SignPlugin disables signatures",
			podA:      &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "p1"}},
			wantSignA: false,
		},
		{
			name:       "RankNodesPlugin SignPod fragments distinguish pods",
			signPlugin: true,
			podA:       &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "p1", Labels: map[string]string{"tier": "a"}}},
			podB:       &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "p2", Labels: map[string]string{"tier": "b"}}},
			wantSignA:  true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
				features.GenericWorkload:       true,
				features.OpportunisticBatching: true,
			})
			_, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			const pluginName = names.DefaultPreemption
			reg := Registry{
				pluginName: func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
					base := mockRankNodesPlugin{name: pluginName}
					if !tc.signPlugin {
						return &base, nil
					}
					return &mockSigningRankNodesPlugin{mockRankNodesPlugin: base}, nil
				},
			}
			profile := config.KubeSchedulerProfile{
				Plugins: &config.Plugins{
					PodGroupPostFilter: config.PluginSet{Enabled: []config.Plugin{{Name: pluginName}}},
					Reserve:            config.PluginSet{Enabled: []config.Plugin{{Name: pluginName}}},
				},
			}
			f, err := newFrameworkWithQueueSortAndBind(ctx, reg, profile)
			if err != nil {
				t.Fatalf("Failed to create framework: %v", err)
			}

			sigA := f.SignPod(ctx, tc.podA)
			if (sigA != nil) != tc.wantSignA {
				t.Fatalf("SignPod(podA) = %v, want non-nil = %v", sigA, tc.wantSignA)
			}
			if tc.podB != nil {
				sigB := f.SignPod(ctx, tc.podB)
				if sigB == nil {
					t.Fatalf("SignPod(podB) = nil, want non-nil")
				}
				if cmp.Equal(sigA, sigB) {
					t.Errorf("SignPod(podA) and SignPod(podB) produced identical signatures: %s", sigA)
				}
			}
		})
	}
}

func TestRunRankNodesPlugins(t *testing.T) {
	n1 := framework.NewNodeInfo()
	n1.SetNode(&v1.Node{ObjectMeta: metav1.ObjectMeta{Name: "node1"}})
	n2 := framework.NewNodeInfo()
	n2.SetNode(&v1.Node{ObjectMeta: metav1.ObjectMeta{Name: "node2"}})
	ranked := []framework.NodeWithRank{
		{NodeInfo: n2, Rank: 0},
		{NodeInfo: n1, Rank: 1},
	}

	tests := []struct {
		name           string
		plugins        []*mockRankNodesPlugin
		expectedRanked []framework.NodeWithRank
		expectedStatus *fwk.Status
		expectedCalled []bool
	}{
		{
			name:           "no plugins registered",
			plugins:        nil,
			expectedRanked: nil,
			expectedStatus: nil,
		},
		{
			name: "first plugin returns Skip, second returns ranked nodes",
			plugins: []*mockRankNodesPlugin{
				{name: "p1", status: fwk.NewStatus(fwk.Skip)},
				{name: "p2", ranked: ranked, status: nil},
			},
			expectedRanked: ranked,
			expectedStatus: nil,
			expectedCalled: []bool{true, true},
		},
		{
			name: "all plugins return Skip",
			plugins: []*mockRankNodesPlugin{
				{name: "p1", status: fwk.NewStatus(fwk.Skip)},
				{name: "p2", status: fwk.NewStatus(fwk.Skip)},
			},
			expectedRanked: nil,
			expectedStatus: nil,
			expectedCalled: []bool{true, true},
		},
		{
			name: "first plugin succeeds, second is not called",
			plugins: []*mockRankNodesPlugin{
				{name: "p1", ranked: ranked, status: nil},
				{name: "p2", status: nil},
			},
			expectedRanked: ranked,
			expectedStatus: nil,
			expectedCalled: []bool{true, false},
		},
		{
			name: "plugin returns Error, stops and returns error",
			plugins: []*mockRankNodesPlugin{
				{name: "p1", status: fwk.NewStatus(fwk.Error, "rank failure")},
				{name: "p2", status: nil},
			},
			expectedRanked: nil,
			expectedStatus: fwk.AsStatus(fmt.Errorf("running RankNodes plugin %q: %w", "p1", errors.New("rank failure"))).WithPlugin("p1"),
			expectedCalled: []bool{true, false},
		},
		{
			name: "plugin returns unexpected status code, stops and returns error",
			plugins: []*mockRankNodesPlugin{
				{name: "p1", status: fwk.NewStatus(fwk.Unschedulable, "unexpected unschedulable")},
				{name: "p2", status: nil},
			},
			expectedRanked: nil,
			expectedStatus: fwk.AsStatus(fmt.Errorf("unexpected status code (%v) from RankNodes plugin %q: %v", fwk.Unschedulable, "p1", "unexpected unschedulable")).WithPlugin("p1"),
			expectedCalled: []bool{true, false},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			f := &frameworkImpl{
				rankNodesPlugins: make([]framework.RankNodesPlugin, len(tc.plugins)),
			}
			for i, p := range tc.plugins {
				f.rankNodesPlugins[i] = p
			}

			gotRanked, status := f.RunRankNodesPlugins(ctx, framework.NewCycleState(), &v1.Pod{}, []fwk.NodeInfo{n1, n2})

			if diff := cmp.Diff(tc.expectedStatus, status, statusCmpOpts...); diff != "" {
				t.Errorf("Unexpected status (-want, +got):\n%s", diff)
			}
			if len(gotRanked) != len(tc.expectedRanked) {
				t.Fatalf("len(gotRanked) = %d, want %d", len(gotRanked), len(tc.expectedRanked))
			}
			for i := range gotRanked {
				if gotRanked[i].NodeInfo.Node().Name != tc.expectedRanked[i].NodeInfo.Node().Name || gotRanked[i].Rank != tc.expectedRanked[i].Rank {
					t.Errorf("gotRanked[%d] = (%s, %d), want (%s, %d)",
						i, gotRanked[i].NodeInfo.Node().Name, gotRanked[i].Rank,
						tc.expectedRanked[i].NodeInfo.Node().Name, tc.expectedRanked[i].Rank)
				}
			}
			for i, p := range tc.plugins {
				if p.called != tc.expectedCalled[i] {
					t.Errorf("Expected plugin %s called=%v, got %v", p.name, tc.expectedCalled[i], p.called)
				}
			}
		})
	}
}

func TestNewFrameworkMultiPointExpansion(t *testing.T) {
	tests := []struct {
		name        string
		plugins     *config.Plugins
		wantPlugins *config.Plugins
		wantErr     string
	}{
		{
			name: "plugin expansion",
			plugins: &config.Plugins{
				MultiPoint: config.PluginSet{
					Enabled: []config.Plugin{
						{Name: testPlugin, Weight: 5},
					},
				},
			},
			wantPlugins: &config.Plugins{
				QueueSort:          config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PreFilter:          config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				Filter:             config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PostFilter:         config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PreScore:           config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				Score:              config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin, Weight: 5}}},
				Reserve:            config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				Permit:             config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PreBind:            config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				Bind:               config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PostBind:           config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PlacementGenerate:  config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PlacementScore:     config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin, Weight: 5}}},
				PlacementFeasible:  config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PodGroupPostFilter: config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
			},
		},
		{
			name: "disable MultiPoint plugin at some extension points",
			plugins: &config.Plugins{
				MultiPoint: config.PluginSet{
					Enabled: []config.Plugin{
						{Name: testPlugin},
					},
				},
				PreScore: config.PluginSet{
					Disabled: []config.Plugin{
						{Name: testPlugin},
					},
				},
				Score: config.PluginSet{
					Disabled: []config.Plugin{
						{Name: testPlugin},
					},
				},
				PlacementScore: config.PluginSet{
					Disabled: []config.Plugin{
						{Name: testPlugin},
					},
				},
			},
			wantPlugins: &config.Plugins{
				QueueSort:          config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PreFilter:          config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				Filter:             config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PostFilter:         config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				Reserve:            config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				Permit:             config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PreBind:            config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				Bind:               config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PostBind:           config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PlacementGenerate:  config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PlacementFeasible:  config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PodGroupPostFilter: config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
			},
		},
		{
			name: "Multiple MultiPoint plugins",
			plugins: &config.Plugins{
				MultiPoint: config.PluginSet{
					Enabled: []config.Plugin{
						{Name: testPlugin},
						{Name: scorePlugin1},
						{Name: placementScorePlugin1},
					},
				},
			},
			wantPlugins: &config.Plugins{
				QueueSort:  config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PreFilter:  config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				Filter:     config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PostFilter: config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PreScore: config.PluginSet{Enabled: []config.Plugin{
					{Name: testPlugin},
					{Name: scorePlugin1},
				}},
				Score: config.PluginSet{Enabled: []config.Plugin{
					{Name: testPlugin, Weight: 1},
					{Name: scorePlugin1, Weight: 1},
				}},
				Reserve:           config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				Permit:            config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PreBind:           config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				Bind:              config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PostBind:          config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PlacementGenerate: config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PlacementScore: config.PluginSet{Enabled: []config.Plugin{
					{Name: testPlugin, Weight: 1},
					{Name: placementScorePlugin1, Weight: 1},
				}},
				PlacementFeasible:  config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PodGroupPostFilter: config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
			},
		},
		{
			name: "disable MultiPoint extension",
			plugins: &config.Plugins{
				MultiPoint: config.PluginSet{
					Enabled: []config.Plugin{
						{Name: testPlugin},
						{Name: scorePlugin1},
					},
				},
				PreScore: config.PluginSet{
					Disabled: []config.Plugin{
						{Name: "*"},
					},
				},
			},
			wantPlugins: &config.Plugins{
				QueueSort:  config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PreFilter:  config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				Filter:     config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PostFilter: config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				Score: config.PluginSet{Enabled: []config.Plugin{
					{Name: testPlugin, Weight: 1},
					{Name: scorePlugin1, Weight: 1},
				}},
				Reserve:            config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				Permit:             config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PreBind:            config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				Bind:               config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PostBind:           config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PlacementGenerate:  config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PlacementScore:     config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin, Weight: 1}}},
				PlacementFeasible:  config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PodGroupPostFilter: config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
			},
		},
		{
			name: "Reorder MultiPoint plugins (specified extension takes precedence)",
			plugins: &config.Plugins{
				MultiPoint: config.PluginSet{
					Enabled: []config.Plugin{
						{Name: scoreWithNormalizePlugin1},
						{Name: testPlugin},
						{Name: scorePlugin1},
					},
				},
				Score: config.PluginSet{
					Enabled: []config.Plugin{
						{Name: scorePlugin1},
						{Name: testPlugin},
					},
				},
			},
			wantPlugins: &config.Plugins{
				QueueSort:  config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PreFilter:  config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				Filter:     config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PostFilter: config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PreScore: config.PluginSet{Enabled: []config.Plugin{
					{Name: testPlugin},
					{Name: scorePlugin1},
				}},
				Score: config.PluginSet{Enabled: []config.Plugin{
					{Name: scorePlugin1, Weight: 1},
					{Name: testPlugin, Weight: 1},
					{Name: scoreWithNormalizePlugin1, Weight: 1},
				}},
				Reserve:            config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				Permit:             config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PreBind:            config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				Bind:               config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PostBind:           config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PlacementGenerate:  config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PlacementScore:     config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin, Weight: 1}}},
				PlacementFeasible:  config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PodGroupPostFilter: config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
			},
		},
		{
			name: "Reorder MultiPoint plugins (specified extension only takes precedence when it exists in MultiPoint)",
			plugins: &config.Plugins{
				MultiPoint: config.PluginSet{
					Enabled: []config.Plugin{
						{Name: testPlugin},
						{Name: scorePlugin1},
					},
				},
				Score: config.PluginSet{
					Enabled: []config.Plugin{
						{Name: scoreWithNormalizePlugin1},
						{Name: scorePlugin1},
						{Name: testPlugin},
					},
				},
			},
			wantPlugins: &config.Plugins{
				QueueSort:  config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PreFilter:  config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				Filter:     config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PostFilter: config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PreScore: config.PluginSet{Enabled: []config.Plugin{
					{Name: testPlugin},
					{Name: scorePlugin1},
				}},
				Score: config.PluginSet{Enabled: []config.Plugin{
					{Name: scorePlugin1, Weight: 1},
					{Name: testPlugin, Weight: 1},
					{Name: scoreWithNormalizePlugin1, Weight: 1},
				}},
				Reserve:            config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				Permit:             config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PreBind:            config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				Bind:               config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PostBind:           config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PlacementGenerate:  config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PlacementScore:     config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin, Weight: 1}}},
				PlacementFeasible:  config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PodGroupPostFilter: config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
			},
		},
		{
			name: "Override MultiPoint plugins weights",
			plugins: &config.Plugins{
				MultiPoint: config.PluginSet{
					Enabled: []config.Plugin{
						{Name: testPlugin},
						{Name: scorePlugin1},
					},
				},
				Score: config.PluginSet{
					Enabled: []config.Plugin{
						{Name: scorePlugin1, Weight: 5},
						{Name: testPlugin, Weight: 3},
					},
				},
				PlacementScore: config.PluginSet{
					Enabled: []config.Plugin{
						{Name: testPlugin, Weight: 2},
					},
				},
			},
			wantPlugins: &config.Plugins{
				QueueSort:  config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PreFilter:  config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				Filter:     config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PostFilter: config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PreScore: config.PluginSet{Enabled: []config.Plugin{
					{Name: testPlugin},
					{Name: scorePlugin1},
				}},
				Score: config.PluginSet{Enabled: []config.Plugin{
					{Name: scorePlugin1, Weight: 5},
					{Name: testPlugin, Weight: 3},
				}},
				Reserve:            config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				Permit:             config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PreBind:            config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				Bind:               config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PostBind:           config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PlacementGenerate:  config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PlacementScore:     config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin, Weight: 2}}},
				PlacementFeasible:  config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PodGroupPostFilter: config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
			},
		},
		{
			name: "disable and enable MultiPoint plugins with '*'",
			plugins: &config.Plugins{
				MultiPoint: config.PluginSet{
					Enabled: []config.Plugin{
						{Name: queueSortPlugin},
						{Name: bindPlugin},
						{Name: scorePlugin1},
						{Name: placementScorePlugin1},
					},
					Disabled: []config.Plugin{
						{Name: "*"},
					},
				},
			},
			wantPlugins: &config.Plugins{
				QueueSort: config.PluginSet{Enabled: []config.Plugin{{Name: queueSortPlugin}}},
				PreScore: config.PluginSet{Enabled: []config.Plugin{
					{Name: scorePlugin1},
				}},
				Score: config.PluginSet{Enabled: []config.Plugin{
					{Name: scorePlugin1, Weight: 1},
				}},
				Bind: config.PluginSet{Enabled: []config.Plugin{{Name: bindPlugin}}},
				PlacementScore: config.PluginSet{Enabled: []config.Plugin{
					{Name: placementScorePlugin1, Weight: 1},
				}},
			},
		},
		{
			name: "disable and enable MultiPoint plugin by name",
			plugins: &config.Plugins{
				MultiPoint: config.PluginSet{
					Enabled: []config.Plugin{
						{Name: bindPlugin},
						{Name: queueSortPlugin},
						{Name: scorePlugin1},
					},
					Disabled: []config.Plugin{
						{Name: scorePlugin1},
					},
				},
			},
			wantPlugins: &config.Plugins{
				QueueSort: config.PluginSet{Enabled: []config.Plugin{{Name: queueSortPlugin}}},
				PreScore: config.PluginSet{Enabled: []config.Plugin{
					{Name: scorePlugin1},
				}},
				Score: config.PluginSet{Enabled: []config.Plugin{
					{Name: scorePlugin1, Weight: 1},
				}},
				Bind: config.PluginSet{Enabled: []config.Plugin{{Name: bindPlugin}}},
			},
		},
		{
			name: "Expect 'already registered' error",
			plugins: &config.Plugins{
				MultiPoint: config.PluginSet{
					Enabled: []config.Plugin{
						{Name: testPlugin},
						{Name: testPlugin},
					},
				},
			},
			wantErr: "already registered",
		},
		{
			name: "Override MultiPoint plugins weights and avoid a plugin being loaded multiple times",
			plugins: &config.Plugins{
				MultiPoint: config.PluginSet{
					Enabled: []config.Plugin{
						{Name: testPlugin},
						{Name: scorePlugin1},
						{Name: placementScorePlugin1},
					},
				},
				Score: config.PluginSet{
					Enabled: []config.Plugin{
						{Name: scorePlugin1, Weight: 5},
						{Name: scorePlugin2, Weight: 5},
						{Name: testPlugin, Weight: 3},
					},
				},
				PlacementScore: config.PluginSet{
					Enabled: []config.Plugin{
						{Name: testPlugin, Weight: 2},
						{Name: placementScorePlugin1, Weight: 6},
					},
				},
			},
			wantPlugins: &config.Plugins{
				QueueSort:  config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PreFilter:  config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				Filter:     config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PostFilter: config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PreScore: config.PluginSet{Enabled: []config.Plugin{
					{Name: testPlugin},
					{Name: scorePlugin1},
				}},
				Score: config.PluginSet{Enabled: []config.Plugin{
					{Name: scorePlugin1, Weight: 5},
					{Name: testPlugin, Weight: 3},
					{Name: scorePlugin2, Weight: 5},
				}},
				Reserve:           config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				Permit:            config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PreBind:           config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				Bind:              config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PostBind:          config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PlacementGenerate: config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PlacementScore: config.PluginSet{Enabled: []config.Plugin{
					{Name: testPlugin, Weight: 2},
					{Name: placementScorePlugin1, Weight: 6},
				}},
				PlacementFeasible:  config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
				PodGroupPostFilter: config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin}}},
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			fw, err := NewFramework(ctx, registry, &config.KubeSchedulerProfile{Plugins: tc.plugins})
			defer func() {
				if fw != nil {
					_ = fw.Close()
				}
			}()
			if err != nil {
				if tc.wantErr == "" || !strings.Contains(err.Error(), tc.wantErr) {
					t.Fatalf("Unexpected error, got %v, expect: %s", err, tc.wantErr)
				}
			} else {
				if tc.wantErr != "" {
					t.Fatalf("Unexpected error, got %v, expect: %s", err, tc.wantErr)
				}
			}
			if tc.wantErr == "" {
				if diff := cmp.Diff(tc.wantPlugins, fw.ListPlugins()); diff != "" {
					t.Fatalf("Unexpected eventToPlugin map (-want,+got):\n%s", diff)
				}
			}
		})
	}
}

func TestPreEnqueuePlugins(t *testing.T) {
	tests := []struct {
		name    string
		plugins []fwk.Plugin
		want    []fwk.PreEnqueuePlugin
	}{
		{
			name: "no PreEnqueuePlugin registered",
		},
		{
			name: "one PreEnqueuePlugin registered",
			plugins: []fwk.Plugin{
				&TestPreEnqueuePlugin{},
			},
			want: []fwk.PreEnqueuePlugin{
				&TestPreEnqueuePlugin{},
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			registry := Registry{}
			cfgPls := &config.Plugins{}
			for _, pl := range tt.plugins {
				// register all plugins
				tmpPl := pl
				if err := registry.Register(pl.Name(),
					func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
						return tmpPl, nil
					}); err != nil {
					t.Fatalf("fail to register preEnqueue plugin (%s)", pl.Name())
				}
				// append plugins to filter pluginset
				cfgPls.PreEnqueue.Enabled = append(
					cfgPls.PreEnqueue.Enabled,
					config.Plugin{Name: pl.Name()},
				)
			}
			profile := config.KubeSchedulerProfile{Plugins: cfgPls}
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			f, err := newFrameworkWithQueueSortAndBind(ctx, registry, profile)
			if err != nil {
				t.Fatalf("fail to create framework: %s", err)
			}
			defer func() {
				_ = f.Close()
			}()
			got := f.PreEnqueuePlugins()
			if diff := cmp.Diff(tt.want, got); diff != "" {
				t.Errorf("Unexpected PreEnqueuePlugins(): (-want,+got):\n%s", diff)
			}
		})
	}
}

func TestRunPreScorePlugins(t *testing.T) {
	tests := []struct {
		name               string
		plugins            []*TestPlugin
		wantSkippedPlugins sets.Set[string]
		wantStatusCode     fwk.Code
	}{
		{
			name: "all PreScorePlugins returned success",
			plugins: []*TestPlugin{
				{
					name: "success1",
				},
				{
					name: "success2",
				},
			},
			wantStatusCode: fwk.Success,
		},
		{
			name: "one PreScore plugin returned success, but another PreScore plugin returned non-success",
			plugins: []*TestPlugin{
				{
					name: "success",
				},
				{
					name: "error",
					inj:  injectedResult{PreScoreStatus: int(fwk.Error)},
				},
			},
			wantStatusCode: fwk.Error,
		},
		{
			name: "one PreScore plugin returned skip, but another PreScore plugin returned non-success",
			plugins: []*TestPlugin{
				{
					name: "skip",
					inj:  injectedResult{PreScoreStatus: int(fwk.Skip)},
				},
				{
					name: "error",
					inj:  injectedResult{PreScoreStatus: int(fwk.Error)},
				},
			},
			wantSkippedPlugins: sets.New("skip"),
			wantStatusCode:     fwk.Error,
		},
		{
			name: "all PreScore plugins returned skip",
			plugins: []*TestPlugin{
				{
					name: "skip1",
					inj:  injectedResult{PreScoreStatus: int(fwk.Skip)},
				},
				{
					name: "skip2",
					inj:  injectedResult{PreScoreStatus: int(fwk.Skip)},
				},
				{
					name: "skip3",
					inj:  injectedResult{PreScoreStatus: int(fwk.Skip)},
				},
			},
			wantSkippedPlugins: sets.New("skip1", "skip2", "skip3"),
			wantStatusCode:     fwk.Success,
		},
		{
			name: "some PreScore plugins returned skip",
			plugins: []*TestPlugin{
				{
					name: "skip1",
					inj:  injectedResult{PreScoreStatus: int(fwk.Skip)},
				},
				{
					name: "success1",
				},
				{
					name: "skip2",
					inj:  injectedResult{PreScoreStatus: int(fwk.Skip)},
				},
				{
					name: "success2",
				},
			},
			wantSkippedPlugins: sets.New("skip1", "skip2"),
			wantStatusCode:     fwk.Success,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := make(Registry)
			enabled := make([]config.Plugin, len(tt.plugins))
			for i, p := range tt.plugins {
				enabled[i].Name = p.name
				if err := r.Register(p.name, func(_ context.Context, _ runtime.Object, fh fwk.Handle) (fwk.Plugin, error) {
					return p, nil
				}); err != nil {
					t.Fatalf("fail to register PreScorePlugins plugin (%s)", p.Name())
				}
			}

			_, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			f, err := newFrameworkWithQueueSortAndBind(
				ctx,
				r,
				config.KubeSchedulerProfile{Plugins: &config.Plugins{PreScore: config.PluginSet{Enabled: enabled}}},
			)
			if err != nil {
				t.Fatalf("Failed to create framework for testing: %v", err)
			}
			defer func() {
				_ = f.Close()
			}()
			state := framework.NewCycleState()
			status := f.RunPreScorePlugins(ctx, state, nil, nil)
			if status.Code() != tt.wantStatusCode {
				t.Errorf("wrong status code. got: %v, want: %v", status, tt.wantStatusCode)
			}
			skipped := state.GetSkipScorePlugins()
			if diff := cmp.Diff(tt.wantSkippedPlugins, skipped); diff != "" {
				t.Errorf("wrong skip score plugins (-want, +got):\n%s", diff)
			}
		})
	}
}

func TestRunScorePlugins(t *testing.T) {
	tests := []struct {
		name            string
		registry        Registry
		plugins         *config.Plugins
		pluginConfigs   []config.PluginConfig
		want            []fwk.NodePluginScores
		skippedPlugins  sets.Set[string]
		canceledContext bool
		// If err is true, we expect RunScorePlugin to fail.
		err     bool
		wantErr error
	}{
		{
			name:    "no Score plugins",
			plugins: buildScoreConfigDefaultWeights(),
			want: []fwk.NodePluginScores{
				{
					Name:      "node1",
					RawScores: []fwk.PluginScore{},
					Scores:    []fwk.PluginScore{},
				},
				{
					Name:      "node2",
					RawScores: []fwk.PluginScore{},
					Scores:    []fwk.PluginScore{},
				},
			},
		},
		{
			name:    "single Score plugin",
			plugins: buildScoreConfigDefaultWeights(scorePlugin1),
			pluginConfigs: []config.PluginConfig{
				{
					Name: scorePlugin1,
					Args: &runtime.Unknown{
						Raw: []byte(`{ "scoreRes": 1 }`),
					},
				},
			},
			// scorePlugin1 Score returns 1, weight=1, so want=1.
			want: []fwk.NodePluginScores{
				{
					Name: "node1",
					RawScores: []fwk.PluginScore{
						{
							Name:  scorePlugin1,
							Score: 1,
						},
					},
					Scores: []fwk.PluginScore{
						{
							Name:  scorePlugin1,
							Score: 1,
						},
					},
					TotalScore: 1,
				},
				{
					Name: "node2",
					RawScores: []fwk.PluginScore{
						{
							Name:  scorePlugin1,
							Score: 1,
						},
					},
					Scores: []fwk.PluginScore{
						{
							Name:  scorePlugin1,
							Score: 1,
						},
					},
					TotalScore: 1,
				},
			},
		},
		{
			name: "single ScoreWithNormalize plugin",
			// registry: registry,
			plugins: buildScoreConfigDefaultWeights(scoreWithNormalizePlugin1),
			pluginConfigs: []config.PluginConfig{
				{
					Name: scoreWithNormalizePlugin1,
					Args: &runtime.Unknown{
						Raw: []byte(`{ "scoreRes": 10, "normalizeRes": 5 }`),
					},
				},
			},
			// scoreWithNormalizePlugin1 Score returns 10, NormalizeScore overrides to 5, weight=1.
			// RawScores captures pre-NormalizeScore (10), Scores captures post-normalize post-weighting (5*1=5).
			want: []fwk.NodePluginScores{
				{
					Name: "node1",
					RawScores: []fwk.PluginScore{
						{
							Name:  scoreWithNormalizePlugin1,
							Score: 10,
						},
					},
					Scores: []fwk.PluginScore{
						{
							Name:  scoreWithNormalizePlugin1,
							Score: 5,
						},
					},
					TotalScore: 5,
				},
				{
					Name: "node2",
					RawScores: []fwk.PluginScore{
						{
							Name:  scoreWithNormalizePlugin1,
							Score: 10,
						},
					},
					Scores: []fwk.PluginScore{
						{
							Name:  scoreWithNormalizePlugin1,
							Score: 5,
						},
					},
					TotalScore: 5,
				},
			},
		},
		{
			name:    "3 Score plugins, 2 NormalizeScore plugins",
			plugins: buildScoreConfigDefaultWeights(scorePlugin1, scoreWithNormalizePlugin1, scoreWithNormalizePlugin2),
			pluginConfigs: []config.PluginConfig{
				{
					Name: scorePlugin1,
					Args: &runtime.Unknown{
						Raw: []byte(`{ "scoreRes": 1 }`),
					},
				},
				{
					Name: scoreWithNormalizePlugin1,
					Args: &runtime.Unknown{
						Raw: []byte(`{ "scoreRes": 3, "normalizeRes": 4}`),
					},
				},
				{
					Name: scoreWithNormalizePlugin2,
					Args: &runtime.Unknown{
						Raw: []byte(`{ "scoreRes": 4, "normalizeRes": 5}`),
					},
				},
			},
			// scorePlugin1: Score=1, weight=1 → RawScores=1, Scores=1.
			// scoreWithNormalizePlugin1: Score=3, NormalizeScore→4, weight=1 → RawScores=3, Scores=4.
			// scoreWithNormalizePlugin2: Score=4, NormalizeScore→5, weight=2 → RawScores=4, Scores=10.
			want: []fwk.NodePluginScores{
				{
					Name: "node1",
					RawScores: []fwk.PluginScore{
						{
							Name:  scorePlugin1,
							Score: 1,
						},
						{
							Name:  scoreWithNormalizePlugin1,
							Score: 3,
						},
						{
							Name:  scoreWithNormalizePlugin2,
							Score: 4,
						},
					},
					Scores: []fwk.PluginScore{
						{
							Name:  scorePlugin1,
							Score: 1,
						},
						{
							Name:  scoreWithNormalizePlugin1,
							Score: 4,
						},
						{
							Name:  scoreWithNormalizePlugin2,
							Score: 10,
						},
					},
					TotalScore: 15,
				},
				{
					Name: "node2",
					RawScores: []fwk.PluginScore{
						{
							Name:  scorePlugin1,
							Score: 1,
						},
						{
							Name:  scoreWithNormalizePlugin1,
							Score: 3,
						},
						{
							Name:  scoreWithNormalizePlugin2,
							Score: 4,
						},
					},
					Scores: []fwk.PluginScore{
						{
							Name:  scorePlugin1,
							Score: 1,
						},
						{
							Name:  scoreWithNormalizePlugin1,
							Score: 4,
						},
						{
							Name:  scoreWithNormalizePlugin2,
							Score: 10,
						},
					},
					TotalScore: 15,
				},
			},
		},
		{
			name: "score fails",
			pluginConfigs: []config.PluginConfig{
				{
					Name: scoreWithNormalizePlugin1,
					Args: &runtime.Unknown{
						Raw: []byte(`{ "scoreStatus": 1 }`),
					},
				},
			},
			plugins: buildScoreConfigDefaultWeights(scorePlugin1, scoreWithNormalizePlugin1),
			err:     true,
		},
		{
			name: "normalize fails",
			pluginConfigs: []config.PluginConfig{
				{
					Name: scoreWithNormalizePlugin1,
					Args: &runtime.Unknown{
						Raw: []byte(`{ "normalizeStatus": 1 }`),
					},
				},
			},
			plugins: buildScoreConfigDefaultWeights(scorePlugin1, scoreWithNormalizePlugin1),
			err:     true,
		},
		{
			name:    "Score plugin return score greater than MaxNodeScore",
			plugins: buildScoreConfigDefaultWeights(scorePlugin1),
			pluginConfigs: []config.PluginConfig{
				{
					Name: scorePlugin1,
					Args: &runtime.Unknown{
						Raw: []byte(fmt.Sprintf(`{ "scoreRes": %d }`, fwk.MaxNodeScore+1)),
					},
				},
			},
			err: true,
		},
		{
			name:    "Score plugin return score less than MinNodeScore",
			plugins: buildScoreConfigDefaultWeights(scorePlugin1),
			pluginConfigs: []config.PluginConfig{
				{
					Name: scorePlugin1,
					Args: &runtime.Unknown{
						Raw: []byte(fmt.Sprintf(`{ "scoreRes": %d }`, fwk.MinNodeScore-1)),
					},
				},
			},
			err: true,
		},
		{
			name:    "ScoreWithNormalize plugin return score greater than MaxNodeScore",
			plugins: buildScoreConfigDefaultWeights(scoreWithNormalizePlugin1),
			pluginConfigs: []config.PluginConfig{
				{
					Name: scoreWithNormalizePlugin1,
					Args: &runtime.Unknown{
						Raw: []byte(fmt.Sprintf(`{ "normalizeRes": %d }`, fwk.MaxNodeScore+1)),
					},
				},
			},
			err: true,
		},
		{
			name:    "ScoreWithNormalize plugin return score less than MinNodeScore",
			plugins: buildScoreConfigDefaultWeights(scoreWithNormalizePlugin1),
			pluginConfigs: []config.PluginConfig{
				{
					Name: scoreWithNormalizePlugin1,
					Args: &runtime.Unknown{
						Raw: []byte(fmt.Sprintf(`{ "normalizeRes": %d }`, fwk.MinNodeScore-1)),
					},
				},
			},
			err: true,
		},
		{
			name: "single Score plugin with MultiPointExpansion",
			plugins: &config.Plugins{
				MultiPoint: config.PluginSet{
					Enabled: []config.Plugin{
						{Name: scorePlugin1},
					},
				},
				Score: config.PluginSet{
					Enabled: []config.Plugin{
						{Name: scorePlugin1, Weight: 3},
					},
				},
			},
			pluginConfigs: []config.PluginConfig{
				{
					Name: scorePlugin1,
					Args: &runtime.Unknown{
						Raw: []byte(`{ "scoreRes": 1 }`),
					},
				},
			},
			// scorePlugin1 Score returns 1, weight=3, so Scores=3, RawScores=1.
			want: []fwk.NodePluginScores{
				{
					Name: "node1",
					RawScores: []fwk.PluginScore{
						{
							Name:  scorePlugin1,
							Score: 1,
						},
					},
					Scores: []fwk.PluginScore{
						{
							Name:  scorePlugin1,
							Score: 3,
						},
					},
					TotalScore: 3,
				},
				{
					Name: "node2",
					RawScores: []fwk.PluginScore{
						{
							Name:  scorePlugin1,
							Score: 1,
						},
					},
					Scores: []fwk.PluginScore{
						{
							Name:  scorePlugin1,
							Score: 3,
						},
					},
					TotalScore: 3,
				},
			},
		},
		{
			name:    "one success plugin, one skip plugin",
			plugins: buildScoreConfigDefaultWeights(scorePlugin1, scoreWithNormalizePlugin1),
			pluginConfigs: []config.PluginConfig{
				{
					Name: scorePlugin1,
					Args: &runtime.Unknown{
						Raw: []byte(`{ "scoreRes": 1 }`),
					},
				},
				{
					Name: scoreWithNormalizePlugin1,
					Args: &runtime.Unknown{
						Raw: []byte(`{ "scoreStatus": 1 }`), // To make sure this plugin isn't called, set error as an injected result.
					},
				},
			},
			skippedPlugins: sets.New(scoreWithNormalizePlugin1),
			want: []fwk.NodePluginScores{
				{
					Name: "node1",
					RawScores: []fwk.PluginScore{
						{
							Name:  scorePlugin1,
							Score: 1,
						},
					},
					Scores: []fwk.PluginScore{
						{
							Name:  scorePlugin1,
							Score: 1,
						},
					},
					TotalScore: 1,
				},
				{
					Name: "node2",
					RawScores: []fwk.PluginScore{
						{
							Name:  scorePlugin1,
							Score: 1,
						},
					},
					Scores: []fwk.PluginScore{
						{
							Name:  scorePlugin1,
							Score: 1,
						},
					},
					TotalScore: 1,
				},
			},
		},
		{
			name:    "all plugins are skipped in prescore",
			plugins: buildScoreConfigDefaultWeights(scorePlugin1),
			pluginConfigs: []config.PluginConfig{
				{
					Name: scorePlugin1,
					Args: &runtime.Unknown{
						Raw: []byte(`{ "scoreStatus": 1 }`), // To make sure this plugin isn't called, set error as an injected result.
					},
				},
			},
			skippedPlugins: sets.New(scorePlugin1),
			want: []fwk.NodePluginScores{
				{
					Name:      "node1",
					RawScores: []fwk.PluginScore{},
					Scores:    []fwk.PluginScore{},
				},
				{
					Name:      "node2",
					RawScores: []fwk.PluginScore{},
					Scores:    []fwk.PluginScore{},
				},
			},
		},
		{
			name:           "skipped prescore plugin number greater than the number of score plugins",
			plugins:        buildScoreConfigDefaultWeights(scorePlugin1),
			pluginConfigs:  nil,
			skippedPlugins: sets.New(scorePlugin1, "score-plugin-unknown"),
			want: []fwk.NodePluginScores{
				{
					Name:      "node1",
					RawScores: []fwk.PluginScore{},
					Scores:    []fwk.PluginScore{},
				},
				{
					Name:      "node2",
					RawScores: []fwk.PluginScore{},
					Scores:    []fwk.PluginScore{},
				},
			},
		},
		{
			name:            "canceled context, no plugins",
			plugins:         buildScoreConfigDefaultWeights(),
			canceledContext: true,
			err:             true,
			wantErr:         context.Canceled,
		},
		{
			name:            "canceled context",
			plugins:         buildScoreConfigDefaultWeights(scorePlugin1),
			canceledContext: true,
			err:             true,
			wantErr:         context.Canceled,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// Inject the results via Args in PluginConfig.
			profile := config.KubeSchedulerProfile{
				Plugins:      tt.plugins,
				PluginConfig: tt.pluginConfigs,
			}
			_, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			f, err := newFrameworkWithQueueSortAndBind(ctx, registry, profile)
			if err != nil {
				t.Fatalf("Failed to create framework for testing: %v", err)
			}
			defer func() {
				_ = f.Close()
			}()

			state := framework.NewCycleState()
			state.SetSkipScorePlugins(tt.skippedPlugins)
			scoreCtx := ctx
			if tt.canceledContext {
				var scoreCancel context.CancelFunc
				scoreCtx, scoreCancel = context.WithCancel(ctx)
				scoreCancel()
			}
			res, status := f.RunScorePlugins(scoreCtx, state, pod, BuildNodeInfos(nodes))

			if tt.err {
				if status.IsSuccess() {
					t.Errorf("Expected status to be non-success. got: %v", status.Code().String())
				}
				if tt.wantErr != nil && !errors.Is(status.AsError(), tt.wantErr) {
					t.Errorf("Expected error %v, got: %v", tt.wantErr, status.AsError())
				}
				if res != nil {
					t.Errorf("Expected nil scores on error, got: %v", res)
				}
				return
			}

			if !status.IsSuccess() {
				t.Errorf("Expected status to be success.")
			}
			if diff := cmp.Diff(tt.want, res); diff != "" {
				t.Errorf("Score map after RunScorePlugin (-want,+got):\n%s", diff)
			}
		})
	}
}

func TestRunRawScorePlugins(t *testing.T) {
	tests := []struct {
		name          string
		plugins       *config.Plugins
		pluginConfigs []config.PluginConfig
		skippedPlugin string
		want          []fwk.PluginScore
		err           bool
	}{
		{
			name:    "no score plugins",
			plugins: buildScoreConfigDefaultWeights(),
			want:    nil,
		},
		{
			name:    "single plugin returns raw score without weighting",
			plugins: buildScoreConfigDefaultWeights(scorePlugin1),
			pluginConfigs: []config.PluginConfig{
				{
					Name: scorePlugin1,
					Args: &runtime.Unknown{Raw: []byte(`{ "scoreRes": 5 }`)}},
			},
			want: []fwk.PluginScore{
				{
					Name:  scorePlugin1,
					Score: 5,
				},
			},
		},
		{
			name:    "NormalizeScore is not run, only raw Score is returned",
			plugins: buildScoreConfigDefaultWeights(scoreWithNormalizePlugin1),
			pluginConfigs: []config.PluginConfig{
				{
					Name: scoreWithNormalizePlugin1,
					Args: &runtime.Unknown{Raw: []byte(`{ "scoreRes": 7, "normalizeRes": 99 }`)},
				},
			},
			want: []fwk.PluginScore{{Name: scoreWithNormalizePlugin1, Score: 7}},
		},
		{
			name:    "multiple plugins, scores are not weighted",
			plugins: buildScoreConfigDefaultWeights(scorePlugin1, scoreWithNormalizePlugin1),
			pluginConfigs: []config.PluginConfig{
				{
					Name: scorePlugin1,
					Args: &runtime.Unknown{Raw: []byte(`{ "scoreRes": 3 }`)},
				},
				{
					Name: scoreWithNormalizePlugin1,
					Args: &runtime.Unknown{Raw: []byte(`{ "scoreRes": 4, "normalizeRes": 99 }`)},
				},
			},
			want: []fwk.PluginScore{
				{
					Name:  scorePlugin1,
					Score: 3,
				},
				{
					Name:  scoreWithNormalizePlugin1,
					Score: 4,
				},
			},
		},
		{
			name:    "score fails",
			plugins: buildScoreConfigDefaultWeights(scorePlugin1),
			pluginConfigs: []config.PluginConfig{
				{
					Name: scorePlugin1,
					Args: &runtime.Unknown{Raw: []byte(`{ "scoreStatus": 1 }`)},
				},
			},
			err: true,
		},
		{
			name:    "skipped plugin is excluded from results",
			plugins: buildScoreConfigDefaultWeights(scorePlugin1, scoreWithNormalizePlugin1),
			pluginConfigs: []config.PluginConfig{
				{
					Name: scorePlugin1,
					Args: &runtime.Unknown{Raw: []byte(`{ "scoreRes": 2 }`)},
				},
				{
					Name: scoreWithNormalizePlugin1,
					Args: &runtime.Unknown{Raw: []byte(`{ "scoreStatus": 1 }`)},
				},
			},
			skippedPlugin: scoreWithNormalizePlugin1,
			want: []fwk.PluginScore{
				{
					Name:  scorePlugin1,
					Score: 2,
				},
			},
		},
		{
			name:          "all plugins skipped",
			plugins:       buildScoreConfigDefaultWeights(scorePlugin1),
			skippedPlugin: scorePlugin1,
			want:          nil,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			profile := config.KubeSchedulerProfile{
				Plugins:      tt.plugins,
				PluginConfig: tt.pluginConfigs,
			}
			_, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			f, err := newFrameworkWithQueueSortAndBind(ctx, registry, profile)
			if err != nil {
				t.Fatalf("Failed to create framework for testing: %v", err)
			}
			defer func() { _ = f.Close() }()

			state := framework.NewCycleState()
			if tt.skippedPlugin != "" {
				state.SetSkipScorePlugins(sets.New(tt.skippedPlugin))
			}
			got, status := f.RunRawScorePlugins(ctx, state, pod, BuildNodeInfos([]*v1.Node{node})[0])

			if tt.err {
				if status.IsSuccess() {
					t.Errorf("expected error status, got success")
				}
				return
			}
			if !status.IsSuccess() {
				t.Errorf("unexpected error: %v", status)
			}
			if diff := cmp.Diff(tt.want, got); diff != "" {
				t.Errorf("RunRawScorePlugins (-want,+got):\n%s", diff)
			}
		})
	}
}

func TestNormalizeScores(t *testing.T) {
	tests := []struct {
		name            string
		plugins         *config.Plugins
		pluginConfigs   []config.PluginConfig
		skippedPlugin   string
		inputScores     []fwk.NodePluginScores
		want            []fwk.NodePluginScores
		canceledContext bool
		err             bool
		wantErr         error
	}{
		{
			name:    "single plugin without NormalizeScore",
			plugins: buildScoreConfigDefaultWeights(scorePlugin1),
			inputScores: []fwk.NodePluginScores{
				{
					Name: nodeName,
					RawScores: []fwk.PluginScore{
						{
							Name:  scorePlugin1,
							Score: 5,
						},
					},
				},
			},
			want: []fwk.NodePluginScores{
				{
					Name: nodeName,
					RawScores: []fwk.PluginScore{
						{
							Name:  scorePlugin1,
							Score: 5,
						},
					},
					Scores: []fwk.PluginScore{
						{
							Name:  scorePlugin1,
							Score: 5,
						},
					},
					TotalScore: 5,
				},
			},
		},
		{
			name:    "NormalizeScore overrides raw score",
			plugins: buildScoreConfigDefaultWeights(scoreWithNormalizePlugin1),
			pluginConfigs: []config.PluginConfig{
				{
					Name: scoreWithNormalizePlugin1,
					Args: &runtime.Unknown{Raw: []byte(`{ "scoreRes": 7, "normalizeRes": 20 }`)},
				},
			},
			inputScores: []fwk.NodePluginScores{
				{
					Name: nodeName,
					RawScores: []fwk.PluginScore{
						{
							Name:  scoreWithNormalizePlugin1,
							Score: 7,
						},
					},
				},
			},
			want: []fwk.NodePluginScores{
				{
					Name: nodeName,
					RawScores: []fwk.PluginScore{
						{
							Name:  scoreWithNormalizePlugin1,
							Score: 7,
						},
					},
					Scores: []fwk.PluginScore{
						{
							Name:  scoreWithNormalizePlugin1,
							Score: 20,
						},
					},
					TotalScore: 20,
				},
			},
		},
		{
			name:    "weight is applied to normalized score",
			plugins: buildScoreConfigDefaultWeights(scoreWithNormalizePlugin2),
			pluginConfigs: []config.PluginConfig{
				{
					Name: scoreWithNormalizePlugin2,
					Args: &runtime.Unknown{Raw: []byte(`{ "normalizeRes": 10 }`)},
				},
			},
			inputScores: []fwk.NodePluginScores{
				{
					Name: nodeName,
					RawScores: []fwk.PluginScore{
						{
							Name:  scoreWithNormalizePlugin2,
							Score: 5,
						},
					},
				},
			},
			// scoreWithNormalizePlugin2 has weight=2, normalizeRes=10 → weighted score=20.
			want: []fwk.NodePluginScores{
				{
					Name: nodeName,
					RawScores: []fwk.PluginScore{
						{
							Name:  scoreWithNormalizePlugin2,
							Score: 5,
						},
					},
					Scores: []fwk.PluginScore{
						{
							Name:  scoreWithNormalizePlugin2,
							Score: 20,
						},
					},
					TotalScore: 20,
				},
			},
		},
		{
			name:    "multiple plugins across multiple nodes",
			plugins: buildScoreConfigDefaultWeights(scorePlugin1, scoreWithNormalizePlugin1),
			pluginConfigs: []config.PluginConfig{
				{
					Name: scoreWithNormalizePlugin1,
					Args: &runtime.Unknown{Raw: []byte(`{ "normalizeRes": 8 }`)},
				},
			},
			inputScores: []fwk.NodePluginScores{
				{
					Name: "node1",
					RawScores: []fwk.PluginScore{
						{
							Name:  scorePlugin1,
							Score: 3,
						},
						{
							Name:  scoreWithNormalizePlugin1,
							Score: 7,
						},
					},
				},
				{
					Name: "node2",
					RawScores: []fwk.PluginScore{
						{
							Name:  scorePlugin1,
							Score: 5,
						},
						{
							Name:  scoreWithNormalizePlugin1,
							Score: 2,
						},
					},
				},
			},
			// scorePlugin1: no NormalizeScore, raw scores preserved per node.
			// scoreWithNormalizePlugin1: NormalizeScore sets all nodes to 8.
			want: []fwk.NodePluginScores{
				{
					Name: "node1",
					RawScores: []fwk.PluginScore{
						{
							Name:  scorePlugin1,
							Score: 3,
						},
						{
							Name:  scoreWithNormalizePlugin1,
							Score: 7,
						},
					},
					Scores: []fwk.PluginScore{
						{
							Name:  scorePlugin1,
							Score: 3,
						},
						{
							Name:  scoreWithNormalizePlugin1,
							Score: 8,
						},
					},
					TotalScore: 11,
				},
				{
					Name: "node2",
					RawScores: []fwk.PluginScore{
						{
							Name:  scorePlugin1,
							Score: 5,
						},
						{
							Name:  scoreWithNormalizePlugin1,
							Score: 2,
						},
					},
					Scores: []fwk.PluginScore{
						{
							Name:  scorePlugin1,
							Score: 5,
						},
						{
							Name:  scoreWithNormalizePlugin1,
							Score: 8,
						},
					},
					TotalScore: 13,
				},
			},
		},
		{
			name:          "no active plugins zeroes scores and TotalScore",
			plugins:       buildScoreConfigDefaultWeights(scorePlugin1),
			skippedPlugin: scorePlugin1,
			inputScores: []fwk.NodePluginScores{
				{
					Name: nodeName,
					RawScores: []fwk.PluginScore{
						{
							Name:  scorePlugin1,
							Score: 5,
						},
					},
				},
			},
			want: []fwk.NodePluginScores{
				{
					Name: nodeName,
					RawScores: []fwk.PluginScore{
						{
							Name:  scorePlugin1,
							Score: 5,
						},
					},
					Scores: []fwk.PluginScore{},
				},
			},
		},
		{
			name:    "unknown plugin name in RawScores is ignored",
			plugins: buildScoreConfigDefaultWeights(scorePlugin1),
			inputScores: []fwk.NodePluginScores{
				{
					Name: nodeName,
					RawScores: []fwk.PluginScore{
						{
							Name:  scorePlugin1,
							Score: 5,
						},
						{
							Name:  "unknown-plugin",
							Score: 99,
						},
					},
				},
			},
			want: []fwk.NodePluginScores{
				{
					Name: nodeName,
					RawScores: []fwk.PluginScore{
						{
							Name:  scorePlugin1,
							Score: 5,
						},
						{
							Name:  "unknown-plugin",
							Score: 99,
						},
					},
					Scores: []fwk.PluginScore{
						{
							Name:  scorePlugin1,
							Score: 5,
						},
					},
					TotalScore: 5,
				},
			},
		},
		{
			name:    "normalize fails",
			plugins: buildScoreConfigDefaultWeights(scoreWithNormalizePlugin1),
			pluginConfigs: []config.PluginConfig{
				{
					Name: scoreWithNormalizePlugin1,
					Args: &runtime.Unknown{Raw: []byte(`{ "normalizeStatus": 1 }`)},
				},
			},
			inputScores: []fwk.NodePluginScores{
				{
					Name: nodeName,
					RawScores: []fwk.PluginScore{
						{
							Name:  scoreWithNormalizePlugin1,
							Score: 3,
						},
					},
				},
			},
			err: true,
		},
		{
			name:    "canceled context, no plugins",
			plugins: buildScoreConfigDefaultWeights(),
			inputScores: []fwk.NodePluginScores{
				{Name: nodeName},
			},
			canceledContext: true,
			err:             true,
			wantErr:         context.Canceled,
		},
		{
			name:    "canceled context",
			plugins: buildScoreConfigDefaultWeights(scorePlugin1),
			inputScores: []fwk.NodePluginScores{
				{
					Name: nodeName,
					RawScores: []fwk.PluginScore{
						{
							Name:  scorePlugin1,
							Score: 5,
						},
					},
				},
			},
			canceledContext: true,
			err:             true,
			wantErr:         context.Canceled,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			profile := config.KubeSchedulerProfile{
				Plugins:      tt.plugins,
				PluginConfig: tt.pluginConfigs,
			}
			_, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			f, err := newFrameworkWithQueueSortAndBind(ctx, registry, profile)
			if err != nil {
				t.Fatalf("Failed to create framework for testing: %v", err)
			}
			defer func() { _ = f.Close() }()

			state := framework.NewCycleState()
			if tt.skippedPlugin != "" {
				state.SetSkipScorePlugins(sets.New(tt.skippedPlugin))
			}

			scores := tt.inputScores
			normCtx := ctx
			if tt.canceledContext {
				var normCancel context.CancelFunc
				normCtx, normCancel = context.WithCancel(ctx)
				normCancel()
			}
			status := f.NormalizeScores(normCtx, state, pod, scores)

			if tt.err {
				if status.IsSuccess() {
					t.Errorf("expected error status, got success")
				}
				if tt.wantErr != nil && !errors.Is(status.AsError(), tt.wantErr) {
					t.Errorf("expected error %v, got: %v", tt.wantErr, status.AsError())
				}
				if tt.canceledContext {
					for _, s := range scores {
						if s.Scores != nil || s.TotalScore != 0 {
							t.Errorf("expected no partial scores on canceled context, got: %+v", s)
						}
					}
				}
				return
			}
			if !status.IsSuccess() {
				t.Errorf("unexpected error: %v", status)
			}
			if diff := cmp.Diff(tt.want, scores); diff != "" {
				t.Errorf("NormalizeScores (-want,+got):\n%s", diff)
			}
		})
	}
}

type cancelScorePlugin struct {
	name          string
	cancelOnScore context.CancelFunc
	cancelOnNorm  context.CancelFunc
}

func (pl *cancelScorePlugin) Name() string {
	return pl.name
}

func (pl *cancelScorePlugin) Score(_ context.Context, _ fwk.CycleState, _ *v1.Pod, _ fwk.NodeInfo) (int64, *fwk.Status) {
	if pl.cancelOnScore != nil {
		pl.cancelOnScore()
	}
	return 10, nil
}

func (pl *cancelScorePlugin) NormalizeScore(_ context.Context, _ fwk.CycleState, _ *v1.Pod, _ fwk.NodeScoreList) *fwk.Status {
	if pl.cancelOnNorm != nil {
		pl.cancelOnNorm()
	}
	return nil
}

func (pl *cancelScorePlugin) ScoreExtensions() fwk.ScoreExtensions {
	return pl
}

func TestScorePluginsCanceledMidRun(t *testing.T) {
	const pluginName = "cancel-score-plugin"
	scoreNodes := []*v1.Node{
		st.MakeNode().Name("node1").Obj(),
		st.MakeNode().Name("node2").Obj(),
	}

	t.Run("RunScorePlugins canceled during Score", func(t *testing.T) {
		_, ctx := ktesting.NewTestContext(t)
		ctx, cancel := context.WithCancel(ctx)
		defer cancel()
		scoreCtx, scoreCancel := context.WithCancel(ctx)
		defer scoreCancel()

		r := Registry{
			pluginName: func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
				return &cancelScorePlugin{name: pluginName, cancelOnScore: scoreCancel}, nil
			},
		}
		profile := config.KubeSchedulerProfile{
			Plugins: buildScoreConfigDefaultWeights(pluginName),
		}
		f, err := newFrameworkWithQueueSortAndBind(ctx, r, profile)
		if err != nil {
			t.Fatalf("Failed to create framework for testing: %v", err)
		}
		defer func() { _ = f.Close() }()

		res, status := f.RunScorePlugins(scoreCtx, framework.NewCycleState(), pod, BuildNodeInfos(scoreNodes))
		if status.IsSuccess() {
			t.Fatalf("Expected error status, got success")
		}
		if !errors.Is(status.AsError(), context.Canceled) {
			t.Errorf("Expected context.Canceled error, got: %v", status.AsError())
		}
		if res != nil {
			t.Errorf("Expected nil scores on canceled context, got: %v", res)
		}
	})

	t.Run("RunScorePlugins canceled during NormalizeScore", func(t *testing.T) {
		_, ctx := ktesting.NewTestContext(t)
		ctx, cancel := context.WithCancel(ctx)
		defer cancel()
		scoreCtx, scoreCancel := context.WithCancel(ctx)
		defer scoreCancel()

		r := Registry{
			pluginName: func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
				return &cancelScorePlugin{name: pluginName, cancelOnNorm: scoreCancel}, nil
			},
		}
		profile := config.KubeSchedulerProfile{
			Plugins: buildScoreConfigDefaultWeights(pluginName),
		}
		f, err := newFrameworkWithQueueSortAndBind(ctx, r, profile)
		if err != nil {
			t.Fatalf("Failed to create framework for testing: %v", err)
		}
		defer func() { _ = f.Close() }()

		res, status := f.RunScorePlugins(scoreCtx, framework.NewCycleState(), pod, BuildNodeInfos(scoreNodes))
		if status.IsSuccess() {
			t.Fatalf("Expected error status, got success")
		}
		if !errors.Is(status.AsError(), context.Canceled) {
			t.Errorf("Expected context.Canceled error, got: %v", status.AsError())
		}
		if res != nil {
			t.Errorf("Expected nil scores on canceled context, got: %v", res)
		}
	})

	t.Run("NormalizeScores canceled during NormalizeScore", func(t *testing.T) {
		_, ctx := ktesting.NewTestContext(t)
		ctx, cancel := context.WithCancel(ctx)
		defer cancel()
		normCtx, normCancel := context.WithCancel(ctx)
		defer normCancel()

		r := Registry{
			pluginName: func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
				return &cancelScorePlugin{name: pluginName, cancelOnNorm: normCancel}, nil
			},
		}
		profile := config.KubeSchedulerProfile{
			Plugins: buildScoreConfigDefaultWeights(pluginName),
		}
		f, err := newFrameworkWithQueueSortAndBind(ctx, r, profile)
		if err != nil {
			t.Fatalf("Failed to create framework for testing: %v", err)
		}
		defer func() { _ = f.Close() }()

		scores := []fwk.NodePluginScores{
			{
				Name: "node1",
				RawScores: []fwk.PluginScore{
					{Name: pluginName, Score: 10},
				},
			},
			{
				Name: "node2",
				RawScores: []fwk.PluginScore{
					{Name: pluginName, Score: 20},
				},
			},
		}
		status := f.NormalizeScores(normCtx, framework.NewCycleState(), pod, scores)
		if status.IsSuccess() {
			t.Fatalf("Expected error status, got success")
		}
		if !errors.Is(status.AsError(), context.Canceled) {
			t.Errorf("Expected context.Canceled error, got: %v", status.AsError())
		}
		for _, s := range scores {
			if s.Scores != nil || s.TotalScore != 0 {
				t.Errorf("Expected no partial scores on canceled context, got: %+v", s)
			}
		}
	})
}

func TestPreFilterPlugins(t *testing.T) {
	preFilter1 := &TestPreFilterPlugin{}
	preFilter2 := &TestPreFilterWithExtensionsPlugin{}
	r := make(Registry)
	r.Register(preFilterPluginName,
		func(_ context.Context, _ runtime.Object, fh fwk.Handle) (fwk.Plugin, error) {
			return preFilter1, nil
		})
	r.Register(preFilterWithExtensionsPluginName,
		func(_ context.Context, _ runtime.Object, fh fwk.Handle) (fwk.Plugin, error) {
			return preFilter2, nil
		})
	plugins := &config.Plugins{PreFilter: config.PluginSet{Enabled: []config.Plugin{{Name: preFilterWithExtensionsPluginName}, {Name: preFilterPluginName}}}}
	t.Run("TestPreFilterPlugin", func(t *testing.T) {
		profile := config.KubeSchedulerProfile{Plugins: plugins}
		_, ctx := ktesting.NewTestContext(t)
		ctx, cancel := context.WithCancel(ctx)
		defer cancel()

		f, err := newFrameworkWithQueueSortAndBind(ctx, r, profile, WithSnapshotSharedLister(cache.NewEmptySnapshot()))
		if err != nil {
			t.Fatalf("Failed to create framework for testing: %v", err)
		}
		defer func() {
			_ = f.Close()
		}()
		state := framework.NewCycleState()
		f.RunPreFilterPlugins(ctx, state, nil)
		f.RunPreFilterExtensionAddPod(ctx, state, nil, nil, nil)
		f.RunPreFilterExtensionRemovePod(ctx, state, nil, nil, nil)

		if preFilter1.PreFilterCalled != 1 {
			t.Errorf("preFilter1 called %v, expected: 1", preFilter1.PreFilterCalled)
		}
		if preFilter2.PreFilterCalled != 1 {
			t.Errorf("preFilter2 called %v, expected: 1", preFilter2.PreFilterCalled)
		}
		if preFilter2.AddCalled != 1 {
			t.Errorf("AddPod called %v, expected: 1", preFilter2.AddCalled)
		}
		if preFilter2.RemoveCalled != 1 {
			t.Errorf("AddPod called %v, expected: 1", preFilter2.RemoveCalled)
		}
	})
}

func TestRunPreFilterPlugins(t *testing.T) {
	tests := []struct {
		name                string
		plugins             []*TestPlugin
		wantPreFilterResult *fwk.PreFilterResult
		wantSkippedPlugins  sets.Set[string]
		wantStatusCode      fwk.Code
	}{
		{
			name: "all PreFilter returned success",
			plugins: []*TestPlugin{
				{
					name: "success1",
				},
				{
					name: "success2",
				},
			},
			wantPreFilterResult: nil,
			wantStatusCode:      fwk.Success,
		},
		{
			name: "one PreFilter plugin returned success, but another PreFilter plugin returned non-success",
			plugins: []*TestPlugin{
				{
					name: "success",
				},
				{
					name: "error",
					inj:  injectedResult{PreFilterStatus: int(fwk.Error)},
				},
			},
			wantPreFilterResult: nil,
			wantStatusCode:      fwk.Error,
		},
		{
			name: "one PreFilter plugin returned skip, but another PreFilter plugin returned non-success",
			plugins: []*TestPlugin{
				{
					name: "skip",
					inj:  injectedResult{PreFilterStatus: int(fwk.Skip)},
				},
				{
					name: "error",
					inj:  injectedResult{PreFilterStatus: int(fwk.Error)},
				},
			},
			wantSkippedPlugins: sets.New("skip"),
			wantStatusCode:     fwk.Error,
		},
		{
			name: "all PreFilter plugins returned skip",
			plugins: []*TestPlugin{
				{
					name: "skip1",
					inj:  injectedResult{PreFilterStatus: int(fwk.Skip)},
				},
				{
					name: "skip2",
					inj:  injectedResult{PreFilterStatus: int(fwk.Skip)},
				},
				{
					name: "skip3",
					inj:  injectedResult{PreFilterStatus: int(fwk.Skip)},
				},
			},
			wantPreFilterResult: nil,
			wantSkippedPlugins:  sets.New("skip1", "skip2", "skip3"),
			wantStatusCode:      fwk.Success,
		},
		{
			name: "some PreFilter plugins returned skip",
			plugins: []*TestPlugin{
				{
					name: "skip1",
					inj:  injectedResult{PreFilterStatus: int(fwk.Skip)},
				},
				{
					name: "success1",
				},
				{
					name: "skip2",
					inj:  injectedResult{PreFilterStatus: int(fwk.Skip)},
				},
				{
					name: "success2",
				},
			},
			wantPreFilterResult: nil,
			wantSkippedPlugins:  sets.New("skip1", "skip2"),
			wantStatusCode:      fwk.Success,
		},
		{
			name: "one PreFilter plugin returned Unschedulable, but another PreFilter plugin should be executed",
			plugins: []*TestPlugin{
				{
					name: "unschedulable",
					inj:  injectedResult{PreFilterStatus: int(fwk.Unschedulable)},
				},
				{
					// to make sure this plugin is executed, this plugin return Skip and we confirm it via wantSkippedPlugins.
					name: "skip",
					inj:  injectedResult{PreFilterStatus: int(fwk.Skip)},
				},
			},
			wantPreFilterResult: nil,
			wantSkippedPlugins:  sets.New("skip"),
			wantStatusCode:      fwk.Unschedulable,
		},
		{
			name: "one PreFilter plugin returned UnschedulableAndUnresolvable, and all other plugins aren't executed",
			plugins: []*TestPlugin{
				{
					name: "unresolvable",
					inj:  injectedResult{PreFilterStatus: int(fwk.UnschedulableAndUnresolvable)},
				},
				{
					// to make sure this plugin is not executed, this plugin return Skip and we confirm it via wantSkippedPlugins.
					name: "skip",
					inj:  injectedResult{PreFilterStatus: int(fwk.Skip)},
				},
			},
			wantPreFilterResult: nil,
			wantStatusCode:      fwk.UnschedulableAndUnresolvable,
		},
		{
			name: "all nodes are filtered out by prefilter result, but other plugins aren't executed because we consider all nodes are filtered out by UnschedulableAndUnresolvable",
			plugins: []*TestPlugin{
				{
					name: "reject-all-nodes",
					inj:  injectedResult{PreFilterResult: &fwk.PreFilterResult{NodeNames: sets.New[string]()}},
				},
				{
					// to make sure this plugin is not executed, this plugin return Skip and we confirm it via wantSkippedPlugins.
					name: "skip",
					inj:  injectedResult{PreFilterStatus: int(fwk.Skip)},
				},
			},
			wantPreFilterResult: &fwk.PreFilterResult{NodeNames: sets.New[string]()},
			wantSkippedPlugins:  sets.New[string](), // "skip" plugin isn't executed.
			wantStatusCode:      fwk.UnschedulableAndUnresolvable,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := make(Registry)
			enabled := make([]config.Plugin, len(tt.plugins))
			for i, p := range tt.plugins {
				enabled[i].Name = p.name
				if err := r.Register(p.name, func(_ context.Context, _ runtime.Object, fh fwk.Handle) (fwk.Plugin, error) {
					return p, nil
				}); err != nil {
					t.Fatalf("fail to register PreFilter plugin (%s)", p.Name())
				}
			}

			_, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			f, err := newFrameworkWithQueueSortAndBind(
				ctx,
				r,
				config.KubeSchedulerProfile{Plugins: &config.Plugins{PreFilter: config.PluginSet{Enabled: enabled}}},
				WithSnapshotSharedLister(cache.NewEmptySnapshot()),
			)
			if err != nil {
				t.Fatalf("Failed to create framework for testing: %v", err)
			}
			defer func() {
				_ = f.Close()
			}()

			state := framework.NewCycleState()
			result, status, _ := f.RunPreFilterPlugins(ctx, state, nil)
			if diff := cmp.Diff(tt.wantPreFilterResult, result); diff != "" {
				t.Errorf("wrong status (-want,+got):\n%s", diff)
			}
			if status.Code() != tt.wantStatusCode {
				t.Errorf("wrong status code. got: %v, want: %v", status, tt.wantStatusCode)
			}
			skipped := state.GetSkipFilterPlugins()
			if diff := cmp.Diff(tt.wantSkippedPlugins, skipped); diff != "" {
				t.Errorf("wrong skip filter plugins (-want,+got):\n%s", diff)
			}
		})
	}
}

func TestRunPreFilterExtensionRemovePod(t *testing.T) {
	tests := []struct {
		name               string
		plugins            []*TestPlugin
		skippedPluginNames sets.Set[string]
		wantStatusCode     fwk.Code
	}{
		{
			name: "no plugins are skipped and all RemovePod() returned success",
			plugins: []*TestPlugin{
				{
					name: "success1",
				},
				{
					name: "success2",
				},
			},
			wantStatusCode: fwk.Success,
		},
		{
			name: "one RemovePod() returned error",
			plugins: []*TestPlugin{
				{
					name: "success1",
				},
				{
					name: "error1",
					inj:  injectedResult{PreFilterRemovePodStatus: int(fwk.Error)},
				},
			},
			wantStatusCode: fwk.Error,
		},
		{
			name: "one RemovePod() is skipped",
			plugins: []*TestPlugin{
				{
					name: "success1",
				},
				{
					name: "skipped",
					// To confirm it's skipped, return error so that this test case will fail when it isn't skipped.
					inj: injectedResult{PreFilterRemovePodStatus: int(fwk.Error)},
				},
			},
			skippedPluginNames: sets.New("skipped"),
			wantStatusCode:     fwk.Success,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := make(Registry)
			enabled := make([]config.Plugin, len(tt.plugins))
			for i, p := range tt.plugins {
				enabled[i].Name = p.name
				if err := r.Register(p.name, func(_ context.Context, _ runtime.Object, fh fwk.Handle) (fwk.Plugin, error) {
					return p, nil
				}); err != nil {
					t.Fatalf("fail to register PreFilterExtension plugin (%s)", p.Name())
				}
			}

			_, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			f, err := newFrameworkWithQueueSortAndBind(
				ctx,
				r,
				config.KubeSchedulerProfile{Plugins: &config.Plugins{PreFilter: config.PluginSet{Enabled: enabled}}},
			)
			if err != nil {
				t.Fatalf("Failed to create framework for testing: %v", err)
			}
			defer func() {
				_ = f.Close()
			}()

			state := framework.NewCycleState()
			state.SetSkipFilterPlugins(tt.skippedPluginNames)
			status := f.RunPreFilterExtensionRemovePod(ctx, state, nil, nil, nil)
			if status.Code() != tt.wantStatusCode {
				t.Errorf("wrong status code. got: %v, want: %v", status, tt.wantStatusCode)
			}
		})
	}
}

func TestRunPreFilterExtensionAddPod(t *testing.T) {
	tests := []struct {
		name               string
		plugins            []*TestPlugin
		skippedPluginNames sets.Set[string]
		wantStatusCode     fwk.Code
	}{
		{
			name: "no plugins are skipped and all AddPod() returned success",
			plugins: []*TestPlugin{
				{
					name: "success1",
				},
				{
					name: "success2",
				},
			},
			wantStatusCode: fwk.Success,
		},
		{
			name: "one AddPod() returned error",
			plugins: []*TestPlugin{
				{
					name: "success1",
				},
				{
					name: "error1",
					inj:  injectedResult{PreFilterAddPodStatus: int(fwk.Error)},
				},
			},
			wantStatusCode: fwk.Error,
		},
		{
			name: "one AddPod() is skipped",
			plugins: []*TestPlugin{
				{
					name: "success1",
				},
				{
					name: "skipped",
					// To confirm it's skipped, return error so that this test case will fail when it isn't skipped.
					inj: injectedResult{PreFilterAddPodStatus: int(fwk.Error)},
				},
			},
			skippedPluginNames: sets.New("skipped"),
			wantStatusCode:     fwk.Success,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := make(Registry)
			enabled := make([]config.Plugin, len(tt.plugins))
			for i, p := range tt.plugins {
				enabled[i].Name = p.name
				if err := r.Register(p.name, func(_ context.Context, _ runtime.Object, fh fwk.Handle) (fwk.Plugin, error) {
					return p, nil
				}); err != nil {
					t.Fatalf("fail to register PreFilterExtension plugin (%s)", p.Name())
				}
			}

			_, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			f, err := newFrameworkWithQueueSortAndBind(
				ctx,
				r,
				config.KubeSchedulerProfile{Plugins: &config.Plugins{PreFilter: config.PluginSet{Enabled: enabled}}},
			)
			if err != nil {
				t.Fatalf("Failed to create framework for testing: %v", err)
			}
			defer func() {
				_ = f.Close()
			}()

			state := framework.NewCycleState()
			state.SetSkipFilterPlugins(tt.skippedPluginNames)
			ni := framework.NewNodeInfo()
			status := f.RunPreFilterExtensionAddPod(ctx, state, nil, nil, ni)
			if status.Code() != tt.wantStatusCode {
				t.Errorf("wrong status code. got: %v, want: %v", status, tt.wantStatusCode)
			}
		})
	}
}

func TestFilterPlugins(t *testing.T) {
	tests := []struct {
		name           string
		plugins        []*TestPlugin
		skippedPlugins sets.Set[string]
		wantStatus     *fwk.Status
	}{
		{
			name: "SuccessFilter",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin",
					inj:  injectedResult{FilterStatus: int(fwk.Success)},
				},
			},
			wantStatus: nil,
		},
		{
			name: "ErrorFilter",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin",
					inj:  injectedResult{FilterStatus: int(fwk.Error)},
				},
			},
			wantStatus: fwk.AsStatus(fmt.Errorf(`running "TestPlugin" filter plugin: %w`, errInjectedFilterStatus)).WithPlugin("TestPlugin"),
		},
		{
			name: "UnschedulableFilter",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin",
					inj:  injectedResult{FilterStatus: int(fwk.Unschedulable)},
				},
			},
			wantStatus: fwk.NewStatus(fwk.Unschedulable, injectFilterReason).WithPlugin("TestPlugin"),
		},
		{
			name: "UnschedulableAndUnresolvableFilter",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin",
					inj: injectedResult{
						FilterStatus: int(fwk.UnschedulableAndUnresolvable)},
				},
			},
			wantStatus: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, injectFilterReason).WithPlugin("TestPlugin"),
		},
		// following tests cover multiple-plugins scenarios
		{
			name: "ErrorAndErrorFilters",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin1",
					inj:  injectedResult{FilterStatus: int(fwk.Error)},
				},
				{
					name: "TestPlugin2",
					inj:  injectedResult{FilterStatus: int(fwk.Error)},
				},
			},
			wantStatus: fwk.AsStatus(fmt.Errorf(`running "TestPlugin1" filter plugin: %w`, errInjectedFilterStatus)).WithPlugin("TestPlugin1"),
		},
		{
			name: "UnschedulableAndUnschedulableFilters",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin1",
					inj:  injectedResult{FilterStatus: int(fwk.Unschedulable)},
				},
				{
					name: "TestPlugin2",
					inj:  injectedResult{FilterStatus: int(fwk.Unschedulable)},
				},
			},
			wantStatus: fwk.NewStatus(fwk.Unschedulable, injectFilterReason).WithPlugin("TestPlugin1"),
		},
		{
			name: "UnschedulableAndUnschedulableAndUnresolvableFilters",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin1",
					inj:  injectedResult{FilterStatus: int(fwk.UnschedulableAndUnresolvable)},
				},
				{
					name: "TestPlugin2",
					inj:  injectedResult{FilterStatus: int(fwk.Unschedulable)},
				},
			},
			wantStatus: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, injectFilterReason).WithPlugin("TestPlugin1"),
		},
		{
			name: "SuccessAndSuccessFilters",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin1",
					inj:  injectedResult{FilterStatus: int(fwk.Success)},
				},
				{
					name: "TestPlugin2",
					inj:  injectedResult{FilterStatus: int(fwk.Success)},
				},
			},
			wantStatus: nil,
		},
		{
			name: "SuccessAndSkipFilters",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin1",
					inj:  injectedResult{FilterStatus: int(fwk.Success)},
				},

				{
					name: "TestPlugin2",
					inj:  injectedResult{FilterStatus: int(fwk.Error)}, // To make sure this plugins isn't called, set error as an injected result.
				},
			},
			wantStatus:     nil,
			skippedPlugins: sets.New("TestPlugin2"),
		},
		{
			name: "ErrorAndSuccessFilters",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin1",
					inj:  injectedResult{FilterStatus: int(fwk.Error)},
				},
				{
					name: "TestPlugin2",
					inj:  injectedResult{FilterStatus: int(fwk.Success)},
				},
			},
			wantStatus: fwk.AsStatus(fmt.Errorf(`running "TestPlugin1" filter plugin: %w`, errInjectedFilterStatus)).WithPlugin("TestPlugin1"),
		},
		{
			name: "SuccessAndErrorFilters",
			plugins: []*TestPlugin{
				{

					name: "TestPlugin1",
					inj:  injectedResult{FilterStatus: int(fwk.Success)},
				},
				{
					name: "TestPlugin2",
					inj:  injectedResult{FilterStatus: int(fwk.Error)},
				},
			},
			wantStatus: fwk.AsStatus(fmt.Errorf(`running "TestPlugin2" filter plugin: %w`, errInjectedFilterStatus)).WithPlugin("TestPlugin2"),
		},
		{
			name: "SuccessAndUnschedulableFilters",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin1",
					inj:  injectedResult{FilterStatus: int(fwk.Success)},
				},
				{
					name: "TestPlugin2",
					inj:  injectedResult{FilterStatus: int(fwk.Unschedulable)},
				},
			},
			wantStatus: fwk.NewStatus(fwk.Unschedulable, injectFilterReason).WithPlugin("TestPlugin2"),
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			registry := Registry{}
			cfgPls := &config.Plugins{}
			for _, pl := range tt.plugins {
				// register all plugins
				tmpPl := pl
				if err := registry.Register(pl.name,
					func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
						return tmpPl, nil
					}); err != nil {
					t.Fatalf("fail to register filter plugin (%s)", pl.name)
				}
				// append plugins to filter pluginset
				cfgPls.Filter.Enabled = append(
					cfgPls.Filter.Enabled,
					config.Plugin{Name: pl.name})
			}
			profile := config.KubeSchedulerProfile{Plugins: cfgPls}
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			f, err := newFrameworkWithQueueSortAndBind(ctx, registry, profile)
			if err != nil {
				t.Fatalf("fail to create framework: %s", err)
			}
			defer func() {
				_ = f.Close()
			}()
			state := framework.NewCycleState()
			state.SetSkipFilterPlugins(tt.skippedPlugins)
			gotStatus := f.RunFilterPlugins(ctx, state, pod, nil)
			if diff := cmp.Diff(tt.wantStatus, gotStatus, statusCmpOpts...); diff != "" {
				t.Errorf("Unexpected status: (-want,+got):\n%s", diff)
			}
		})
	}
}

func TestPostFilterPlugins(t *testing.T) {
	tests := []struct {
		name       string
		plugins    []*TestPlugin
		wantStatus *fwk.Status
	}{
		{
			name: "a single plugin makes a Pod schedulable",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin",
					inj:  injectedResult{PostFilterStatus: int(fwk.Success)},
				},
			},
			wantStatus: fwk.NewStatus(fwk.Success, injectReason),
		},
		{
			name: "plugin1 failed to make a Pod schedulable, followed by plugin2 which makes the Pod schedulable",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin1",
					inj:  injectedResult{PostFilterStatus: int(fwk.Unschedulable)},
				},
				{
					name: "TestPlugin2",
					inj:  injectedResult{PostFilterStatus: int(fwk.Success)},
				},
			},
			wantStatus: fwk.NewStatus(fwk.Success, injectReason),
		},
		{
			name: "plugin1 makes a Pod schedulable, followed by plugin2 which cannot make the Pod schedulable",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin1",
					inj:  injectedResult{PostFilterStatus: int(fwk.Success)},
				},
				{
					name: "TestPlugin2",
					inj:  injectedResult{PostFilterStatus: int(fwk.Unschedulable)},
				},
			},
			wantStatus: fwk.NewStatus(fwk.Success, injectReason),
		},
		{
			name: "plugin1 failed to make a Pod schedulable, followed by plugin2 which makes the Pod schedulable",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin1",
					inj:  injectedResult{PostFilterStatus: int(fwk.Error)},
				},
				{
					name: "TestPlugin2",
					inj:  injectedResult{PostFilterStatus: int(fwk.Success)},
				},
			},
			wantStatus: fwk.AsStatus(errors.New(injectReason)).WithPlugin("TestPlugin1"),
		},
		{
			name: "plugin1 failed to make a Pod schedulable, followed by plugin2 which makes the Pod unresolvable",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin1",
					inj:  injectedResult{PostFilterStatus: int(fwk.Unschedulable)},
				},
				{
					name: "TestPlugin2",
					inj:  injectedResult{PostFilterStatus: int(fwk.UnschedulableAndUnresolvable)},
				},
			},
			wantStatus: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, injectReason).WithPlugin("TestPlugin2"),
		},
		{
			name: "both plugins failed to make a Pod schedulable",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin1",
					inj:  injectedResult{PostFilterStatus: int(fwk.Unschedulable)},
				},
				{
					name: "TestPlugin2",
					inj:  injectedResult{PostFilterStatus: int(fwk.Unschedulable)},
				},
			},
			wantStatus: fwk.NewStatus(fwk.Unschedulable, []string{injectReason, injectReason}...).WithPlugin("TestPlugin1"),
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			registry := Registry{}
			cfgPls := &config.Plugins{}
			for _, pl := range tt.plugins {
				// register all plugins
				tmpPl := pl
				if err := registry.Register(pl.name,
					func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
						return tmpPl, nil
					}); err != nil {
					t.Fatalf("fail to register postFilter plugin (%s)", pl.name)
				}
				// append plugins to filter pluginset
				cfgPls.PostFilter.Enabled = append(
					cfgPls.PostFilter.Enabled,
					config.Plugin{Name: pl.name},
				)
			}
			profile := config.KubeSchedulerProfile{Plugins: cfgPls}
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			f, err := newFrameworkWithQueueSortAndBind(ctx, registry, profile)
			if err != nil {
				t.Fatalf("fail to create framework: %s", err)
			}
			defer func() {
				_ = f.Close()
			}()
			state := framework.NewCycleState()
			_, gotStatus := f.RunPostFilterPlugins(ctx, state, pod, nil)

			if diff := cmp.Diff(tt.wantStatus, gotStatus, statusCmpOpts...); diff != "" {
				t.Errorf("Unexpected status (-want,+got):\n%s", diff)
			}
		})
	}
}

func TestFilterPluginsWithNominatedPods(t *testing.T) {
	tests := []struct {
		name            string
		preFilterPlugin *TestPlugin
		filterPlugin    *TestPlugin
		pod             *v1.Pod
		nominatedPod    *v1.Pod
		node            *v1.Node
		nodeInfo        *framework.NodeInfo
		wantStatus      *fwk.Status
	}{
		{
			name:            "node has no nominated pod",
			preFilterPlugin: nil,
			filterPlugin:    nil,
			pod:             lowPriorityPod,
			nominatedPod:    nil,
			node:            node,
			nodeInfo:        framework.NewNodeInfo(pod),
			wantStatus:      nil,
		},
		{
			name: "node has a high-priority nominated pod and all filters succeed",
			preFilterPlugin: &TestPlugin{
				name: "TestPlugin1",
				inj: injectedResult{
					PreFilterAddPodStatus: int(fwk.Success),
				},
			},
			filterPlugin: &TestPlugin{
				name: "TestPlugin2",
				inj: injectedResult{
					FilterStatus: int(fwk.Success),
				},
			},
			pod:          lowPriorityPod,
			nominatedPod: highPriorityPod,
			node:         node,
			nodeInfo:     framework.NewNodeInfo(pod),
			wantStatus:   nil,
		},
		{
			name: "node has a high-priority nominated pod and pre filters fail",
			preFilterPlugin: &TestPlugin{
				name: "TestPlugin1",
				inj: injectedResult{
					PreFilterAddPodStatus: int(fwk.Error),
				},
			},
			filterPlugin: nil,
			pod:          lowPriorityPod,
			nominatedPod: highPriorityPod,
			node:         node,
			nodeInfo:     framework.NewNodeInfo(pod),
			wantStatus:   fwk.AsStatus(fmt.Errorf(`running AddPod on PreFilter plugin "TestPlugin1": %w`, errInjectedStatus)),
		},
		{
			name: "node has a high-priority nominated pod and filters fail",
			preFilterPlugin: &TestPlugin{
				name: "TestPlugin1",
				inj: injectedResult{
					PreFilterAddPodStatus: int(fwk.Success),
				},
			},
			filterPlugin: &TestPlugin{
				name: "TestPlugin2",
				inj: injectedResult{
					FilterStatus: int(fwk.Error),
				},
			},
			pod:          lowPriorityPod,
			nominatedPod: highPriorityPod,
			node:         node,
			nodeInfo:     framework.NewNodeInfo(pod),
			wantStatus:   fwk.AsStatus(fmt.Errorf(`running "TestPlugin2" filter plugin: %w`, errInjectedFilterStatus)).WithPlugin("TestPlugin2"),
		},
		{
			name: "node has a low-priority nominated pod and pre filters return unschedulable",
			preFilterPlugin: &TestPlugin{
				name: "TestPlugin1",
				inj: injectedResult{
					PreFilterAddPodStatus: int(fwk.Unschedulable),
				},
			},
			filterPlugin: &TestPlugin{
				name: "TestPlugin2",
				inj: injectedResult{
					FilterStatus: int(fwk.Success),
				},
			},
			pod:          highPriorityPod,
			nominatedPod: lowPriorityPod,
			node:         node,
			nodeInfo:     framework.NewNodeInfo(pod),
			wantStatus:   nil,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			logger, ctx := ktesting.NewTestContext(t)
			registry := Registry{}
			cfgPls := &config.Plugins{}

			if tt.preFilterPlugin != nil {
				if err := registry.Register(tt.preFilterPlugin.name,
					func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
						return tt.preFilterPlugin, nil
					}); err != nil {
					t.Fatalf("fail to register preFilter plugin (%s)", tt.preFilterPlugin.name)
				}
				cfgPls.PreFilter.Enabled = append(
					cfgPls.PreFilter.Enabled,
					config.Plugin{Name: tt.preFilterPlugin.name},
				)
			}
			if tt.filterPlugin != nil {
				if err := registry.Register(tt.filterPlugin.name,
					func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
						return tt.filterPlugin, nil
					}); err != nil {
					t.Fatalf("fail to register filter plugin (%s)", tt.filterPlugin.name)
				}
				cfgPls.Filter.Enabled = append(
					cfgPls.Filter.Enabled,
					config.Plugin{Name: tt.filterPlugin.name},
				)
			}

			informerFactory := informers.NewSharedInformerFactory(clientsetfake.NewClientset(), 0)
			podInformer := informerFactory.Core().V1().Pods().Informer()
			err := podInformer.GetStore().Add(tt.pod)
			if err != nil {
				t.Fatalf("Error adding pod to podInformer: %s", err)
			}
			if tt.nominatedPod != nil {
				err = podInformer.GetStore().Add(tt.nominatedPod)
				if err != nil {
					t.Fatalf("Error adding nominated pod to podInformer: %s", err)
				}
			}

			podNominator := internalqueue.NewSchedulingQueue(nil, informerFactory)
			if tt.nominatedPod != nil {
				podNominator.AddNominatedPod(
					logger,
					mustNewPodInfo(t, tt.nominatedPod),
					&fwk.NominatingInfo{NominatingMode: fwk.ModeOverride, NominatedNodeName: nodeName})
			}
			profile := config.KubeSchedulerProfile{Plugins: cfgPls}
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			f, err := newFrameworkWithQueueSortAndBind(ctx, registry, profile, WithPodNominator(podNominator))
			if err != nil {
				t.Fatalf("fail to create framework: %s", err)
			}
			defer func() {
				_ = f.Close()
			}()
			tt.nodeInfo.SetNode(tt.node)
			gotStatus := f.RunFilterPluginsWithNominatedPods(ctx, state, tt.pod, tt.nodeInfo)
			if diff := cmp.Diff(tt.wantStatus, gotStatus, statusCmpOpts...); diff != "" {
				t.Errorf("Unexpected status: (-want,+got):\n%s", diff)
			}
		})
	}
}

func TestPreBindPlugins(t *testing.T) {
	tests := []struct {
		name       string
		plugins    []*TestPlugin
		wantStatus *fwk.Status
	}{
		{
			name:       "NoPreBindPlugin",
			plugins:    []*TestPlugin{},
			wantStatus: nil,
		},
		{
			name: "SuccessPreBindPlugins",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin",
					inj:  injectedResult{PreBindStatus: int(fwk.Success)},
				},
			},
			wantStatus: nil,
		},
		{
			name: "UnschedulablePreBindPlugin",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin",
					inj:  injectedResult{PreBindStatus: int(fwk.Unschedulable)},
				},
			},
			wantStatus: fwk.NewStatus(fwk.Unschedulable, injectReason).WithPlugin("TestPlugin"),
		},
		{
			name: "ErrorPreBindPlugin",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin",
					inj:  injectedResult{PreBindStatus: int(fwk.Error)},
				},
			},
			wantStatus: fwk.AsStatus(fmt.Errorf(`running PreBind plugin "TestPlugin": %w`, errInjectedStatus)),
		},
		{
			name: "UnschedulablePreBindPlugin",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin",
					inj:  injectedResult{PreBindStatus: int(fwk.UnschedulableAndUnresolvable)},
				},
			},
			wantStatus: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, injectReason).WithPlugin("TestPlugin"),
		},
		{
			name: "SuccessErrorPreBindPlugins",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin",
					inj:  injectedResult{PreBindStatus: int(fwk.Success)},
				},
				{
					name: "TestPlugin 1",
					inj:  injectedResult{PreBindStatus: int(fwk.Error)},
				},
			},
			wantStatus: fwk.AsStatus(fmt.Errorf(`running PreBind plugin "TestPlugin 1": %w`, errInjectedStatus)),
		},
		{
			name: "ErrorSuccessPreBindPlugin",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin",
					inj:  injectedResult{PreBindStatus: int(fwk.Error)},
				},
				{
					name: "TestPlugin 1",
					inj:  injectedResult{PreBindStatus: int(fwk.Success)},
				},
			},
			wantStatus: fwk.AsStatus(fmt.Errorf(`running PreBind plugin "TestPlugin": %w`, errInjectedStatus)),
		},
		{
			name: "SuccessSuccessPreBindPlugin",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin",
					inj:  injectedResult{PreBindStatus: int(fwk.Success)},
				},
				{
					name: "TestPlugin 1",
					inj:  injectedResult{PreBindStatus: int(fwk.Success)},
				},
			},
			wantStatus: nil,
		},
		{
			name: "ErrorAndErrorPlugins",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin",
					inj:  injectedResult{PreBindStatus: int(fwk.Error)},
				},
				{
					name: "TestPlugin 1",
					inj:  injectedResult{PreBindStatus: int(fwk.Error)},
				},
			},
			wantStatus: fwk.AsStatus(fmt.Errorf(`running PreBind plugin "TestPlugin": %w`, errInjectedStatus)),
		},
		{
			name: "UnschedulableAndSuccessPreBindPlugin",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin",
					inj:  injectedResult{PreBindStatus: int(fwk.Unschedulable)},
				},
				{
					name: "TestPlugin 1",
					inj:  injectedResult{PreBindStatus: int(fwk.Success)},
				},
			},
			wantStatus: fwk.NewStatus(fwk.Unschedulable, injectReason).WithPlugin("TestPlugin"),
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			registry := Registry{}
			configPlugins := &config.Plugins{}

			for _, pl := range tt.plugins {
				tmpPl := pl
				if err := registry.Register(pl.name, func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
					return tmpPl, nil
				}); err != nil {
					t.Fatalf("Unable to register pre bind plugins: %s", pl.name)
				}

				configPlugins.PreBind.Enabled = append(
					configPlugins.PreBind.Enabled,
					config.Plugin{Name: pl.name},
				)
			}
			profile := config.KubeSchedulerProfile{Plugins: configPlugins}
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			f, err := newFrameworkWithQueueSortAndBind(ctx, registry, profile)
			if err != nil {
				t.Fatalf("fail to create framework: %s", err)
			}
			defer func() {
				_ = f.Close()
			}()

			status := f.RunPreBindPlugins(ctx, state, pod, "")

			if diff := cmp.Diff(tt.wantStatus, status, statusCmpOpts...); diff != "" {
				t.Errorf("Wrong status code (-want,+got):\n%s", diff)
			}
		})
	}
}

func TestGetPreBindPluginGroups(t *testing.T) {
	tests := []struct {
		name            string
		plugins         []fwk.PreBindPlugin
		skippedPlugins  sets.Set[string]
		parallelPlugins sets.Set[string]
		expectedGroups  [][]string
	}{
		{
			name:           "No plugins",
			plugins:        []fwk.PreBindPlugin{},
			expectedGroups: nil,
		},
		{
			name: "Single plugin, not skipped, not parallel",
			plugins: []fwk.PreBindPlugin{
				&TestPlugin{name: "p1"},
			},
			expectedGroups: [][]string{{"p1"}},
		},
		{
			name: "Single plugin, skipped",
			plugins: []fwk.PreBindPlugin{
				&TestPlugin{name: "p1"},
			},
			skippedPlugins: sets.New("p1"),
			expectedGroups: nil,
		},
		{
			name: "Single plugin, parallel",
			plugins: []fwk.PreBindPlugin{
				&TestPlugin{name: "p1"},
			},
			parallelPlugins: sets.New("p1"),
			expectedGroups:  [][]string{{"p1"}},
		},
		{
			name: "Single plugin, parallel & skipped",
			plugins: []fwk.PreBindPlugin{
				&TestPlugin{name: "p1"},
			},
			parallelPlugins: sets.New("p1"),
			skippedPlugins:  sets.New("p1"),
			expectedGroups:  nil,
		},
		{
			name: "Multiple plugins, consecutive serial",
			plugins: []fwk.PreBindPlugin{
				&TestPlugin{name: "p1"},
				&TestPlugin{name: "p2"},
			},
			expectedGroups: [][]string{
				{"p1"},
				{"p2"},
			},
		},
		{
			name: "Multiple plugins, consecutive parallel",
			plugins: []fwk.PreBindPlugin{
				&TestPlugin{name: "p1"},
				&TestPlugin{name: "p2"},
			},
			parallelPlugins: sets.New("p1", "p2"),
			expectedGroups: [][]string{
				{"p1", "p2"},
			},
		},
		{
			name: "Multiple plugins, mixed parallel and serial",
			plugins: []fwk.PreBindPlugin{
				&TestPlugin{name: "p1"}, // serial
				&TestPlugin{name: "p2"}, // parallel
				&TestPlugin{name: "p3"}, // parallel
				&TestPlugin{name: "p4"}, // serial
			},
			parallelPlugins: sets.New("p2", "p3"),
			expectedGroups: [][]string{
				{"p1"},
				{"p2", "p3"},
				{"p4"},
			},
		},
		{
			name: "Parallel plugins separated by serial",
			plugins: []fwk.PreBindPlugin{
				&TestPlugin{name: "p1"}, // parallel
				&TestPlugin{name: "p2"}, // serial
				&TestPlugin{name: "p3"}, // parallel
			},
			parallelPlugins: sets.New("p1", "p3"),
			expectedGroups: [][]string{
				{"p1"},
				{"p2"},
				{"p3"},
			},
		},
		{
			name: "Skipped plugins",
			plugins: []fwk.PreBindPlugin{
				&TestPlugin{name: "p1"}, // serial
				&TestPlugin{name: "p2"}, // serial & skipped
				&TestPlugin{name: "p3"}, // serial
			},
			skippedPlugins: sets.New("p2"),
			expectedGroups: [][]string{
				{"p1"},
				{"p3"},
			},
		},
		{
			name: "Parallel plugins with one skipped in between",
			plugins: []fwk.PreBindPlugin{
				&TestPlugin{name: "p1"}, // parallel
				&TestPlugin{name: "p2"}, // parallel & skipped
				&TestPlugin{name: "p3"}, // parallel
			},
			parallelPlugins: sets.New("p1", "p2", "p3"),
			skippedPlugins:  sets.New("p2"),
			expectedGroups:  [][]string{{"p1", "p3"}},
		},
		{
			name: "Parallel plugins with one serial & skipped in between",
			plugins: []fwk.PreBindPlugin{
				&TestPlugin{name: "p1"}, // parallel
				&TestPlugin{name: "p2"}, // serial & skipped
				&TestPlugin{name: "p3"}, // parallel
			},
			parallelPlugins: sets.New("p1", "p3"),
			skippedPlugins:  sets.New("p2"),
			expectedGroups: [][]string{
				{"p1"},
				{"p3"},
			},
		},
		{
			name: "Complex mix",
			plugins: []fwk.PreBindPlugin{
				&TestPlugin{name: "p1"}, // serial
				&TestPlugin{name: "p2"}, // parallel
				&TestPlugin{name: "p3"}, // serial & skipped
				&TestPlugin{name: "p4"}, // parallel
				&TestPlugin{name: "p5"}, // parallel & skipped
				&TestPlugin{name: "p6"}, // parallel
				&TestPlugin{name: "p7"}, // serial
				&TestPlugin{name: "p8"}, // serial
			},
			parallelPlugins: sets.New("p2", "p4", "p5", "p6"),
			skippedPlugins:  sets.New("p3", "p5"),
			expectedGroups: [][]string{
				{"p1"},
				{"p2"},
				{"p4", "p6"},
				{"p7"},
				{"p8"},
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f := &frameworkImpl{
				preBindPlugins: tt.plugins,
			}
			state := framework.NewCycleState()

			groups := f.getPreBindPluginGroups(state, tt.skippedPlugins, tt.parallelPlugins)

			var gotGroups [][]string
			for _, g := range groups {
				var groupNames []string
				for _, p := range g {
					groupNames = append(groupNames, p.Name())
				}
				gotGroups = append(gotGroups, groupNames)
			}

			if diff := cmp.Diff(tt.expectedGroups, gotGroups); diff != "" {
				t.Errorf("getPreBindPluginGroups() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestPreBindPreFlightPlugins(t *testing.T) {
	tests := []struct {
		name       string
		plugins    []*TestPlugin
		wantStatus *fwk.Status
	}{
		{
			name:       "Skip when there's no PreBind Plugin",
			plugins:    []*TestPlugin{},
			wantStatus: fwk.NewStatus(fwk.Skip),
		},
		{
			name: "Success when PreBindPreFlight returns Success",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin1",
					inj:  injectedResult{PreBindPreFlightStatus: int(fwk.Skip)},
				},
				{
					name: "TestPlugin2",
					inj:  injectedResult{PreBindPreFlightStatus: int(fwk.Success)},
				},
			},
			wantStatus: nil,
		},
		{
			name: "Skip when all PreBindPreFlight returns Skip",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin1",
					inj:  injectedResult{PreBindPreFlightStatus: int(fwk.Skip)},
				},
				{
					name: "TestPlugin2",
					inj:  injectedResult{PreBindPreFlightStatus: int(fwk.Skip)},
				},
			},
			wantStatus: fwk.NewStatus(fwk.Skip),
		},
		{
			name: "Error when PreBindPreFlight returns Error",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin1",
					inj:  injectedResult{PreBindPreFlightStatus: int(fwk.Skip)},
				},
				{
					name: "TestPlugin2",
					inj:  injectedResult{PreBindPreFlightStatus: int(fwk.Error)},
				},
			},
			wantStatus: fwk.AsStatus(fmt.Errorf(`running PreBindPreFlight "TestPlugin2": %w`, errInjectedStatus)),
		},
		{
			name: "Error when PreBindPreFlight returns Unschedulable",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin",
					inj:  injectedResult{PreBindPreFlightStatus: int(fwk.Unschedulable)},
				},
			},
			wantStatus: fwk.NewStatus(fwk.Error, "PreBindPreFlight TestPlugin returned \"Unschedulable\", which is unsupported. It is supposed to return Success, Skip, or Error status"),
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			registry := Registry{}
			configPlugins := &config.Plugins{}

			for _, pl := range tt.plugins {
				tmpPl := pl
				if err := registry.Register(pl.name, func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
					return tmpPl, nil
				}); err != nil {
					t.Fatalf("Unable to register pre bind plugins: %s", pl.name)
				}

				configPlugins.PreBind.Enabled = append(
					configPlugins.PreBind.Enabled,
					config.Plugin{Name: pl.name},
				)
			}
			profile := config.KubeSchedulerProfile{Plugins: configPlugins}
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			f, err := newFrameworkWithQueueSortAndBind(ctx, registry, profile)
			if err != nil {
				t.Fatalf("fail to create framework: %s", err)
			}
			defer func() {
				_ = f.Close()
			}()

			status := f.RunPreBindPreFlights(ctx, state, pod, "")

			if diff := cmp.Diff(tt.wantStatus, status, statusCmpOpts...); diff != "" {
				t.Errorf("Wrong status code (-want,+got):\n%s", diff)
			}
		})
	}
}

func TestReservePlugins(t *testing.T) {
	tests := []struct {
		name       string
		plugins    []*TestPlugin
		wantStatus *fwk.Status
	}{
		{
			name:       "NoReservePlugin",
			plugins:    []*TestPlugin{},
			wantStatus: nil,
		},
		{
			name: "SuccessReservePlugins",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin",
					inj:  injectedResult{ReserveStatus: int(fwk.Success)},
				},
			},
			wantStatus: nil,
		},
		{
			name: "UnschedulableReservePlugin",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin",
					inj:  injectedResult{ReserveStatus: int(fwk.Unschedulable)},
				},
			},
			wantStatus: fwk.NewStatus(fwk.Unschedulable, injectReason).WithPlugin("TestPlugin"),
		},
		{
			name: "ErrorReservePlugin",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin",
					inj:  injectedResult{ReserveStatus: int(fwk.Error)},
				},
			},
			wantStatus: fwk.AsStatus(fmt.Errorf(`running Reserve plugin "TestPlugin": %w`, errInjectedStatus)),
		},
		{
			name: "UnschedulableReservePlugin",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin",
					inj:  injectedResult{ReserveStatus: int(fwk.UnschedulableAndUnresolvable)},
				},
			},
			wantStatus: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, injectReason).WithPlugin("TestPlugin"),
		},
		{
			name: "SuccessSuccessReservePlugins",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin",
					inj:  injectedResult{ReserveStatus: int(fwk.Success)},
				},
				{
					name: "TestPlugin 1",
					inj:  injectedResult{ReserveStatus: int(fwk.Success)},
				},
			},
			wantStatus: nil,
		},
		{
			name: "ErrorErrorReservePlugins",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin",
					inj:  injectedResult{ReserveStatus: int(fwk.Error)},
				},
				{
					name: "TestPlugin 1",
					inj:  injectedResult{ReserveStatus: int(fwk.Error)},
				},
			},
			wantStatus: fwk.AsStatus(fmt.Errorf(`running Reserve plugin "TestPlugin": %w`, errInjectedStatus)),
		},
		{
			name: "SuccessErrorReservePlugins",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin",
					inj:  injectedResult{ReserveStatus: int(fwk.Success)},
				},
				{
					name: "TestPlugin 1",
					inj:  injectedResult{ReserveStatus: int(fwk.Error)},
				},
			},
			wantStatus: fwk.AsStatus(fmt.Errorf(`running Reserve plugin "TestPlugin 1": %w`, errInjectedStatus)),
		},
		{
			name: "ErrorSuccessReservePlugin",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin",
					inj:  injectedResult{ReserveStatus: int(fwk.Error)},
				},
				{
					name: "TestPlugin 1",
					inj:  injectedResult{ReserveStatus: int(fwk.Success)},
				},
			},
			wantStatus: fwk.AsStatus(fmt.Errorf(`running Reserve plugin "TestPlugin": %w`, errInjectedStatus)),
		},
		{
			name: "UnschedulableAndSuccessReservePlugin",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin",
					inj:  injectedResult{ReserveStatus: int(fwk.Unschedulable)},
				},
				{
					name: "TestPlugin 1",
					inj:  injectedResult{ReserveStatus: int(fwk.Success)},
				},
			},
			wantStatus: fwk.NewStatus(fwk.Unschedulable, injectReason).WithPlugin("TestPlugin"),
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			registry := Registry{}
			configPlugins := &config.Plugins{}

			for _, pl := range tt.plugins {
				tmpPl := pl
				if err := registry.Register(pl.name, func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
					return tmpPl, nil
				}); err != nil {
					t.Fatalf("Unable to register pre bind plugins: %s", pl.name)
				}

				configPlugins.Reserve.Enabled = append(
					configPlugins.Reserve.Enabled,
					config.Plugin{Name: pl.name},
				)
			}
			profile := config.KubeSchedulerProfile{Plugins: configPlugins}
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			f, err := newFrameworkWithQueueSortAndBind(ctx, registry, profile)
			defer func() {
				_ = f.Close()
			}()
			if err != nil {
				t.Fatalf("fail to create framework: %s", err)
			}

			status := f.RunReservePluginsReserve(ctx, state, pod, "")

			if diff := cmp.Diff(tt.wantStatus, status, statusCmpOpts...); diff != "" {
				t.Errorf("Wrong status code (-want,+got):\n%s", diff)
			}
		})
	}
}

func TestPermitPlugins(t *testing.T) {
	tests := []struct {
		name                string
		plugins             []*TestPlugin
		wantPluginsWaitTime map[string]time.Duration
		wantStatus          *fwk.Status
	}{
		{
			name:       "NilPermitPlugin",
			plugins:    []*TestPlugin{},
			wantStatus: nil,
		},
		{
			name: "SuccessPermitPlugin",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin",
					inj:  injectedResult{PermitStatus: int(fwk.Success)},
				},
			},
			wantStatus: nil,
		},
		{
			name: "UnschedulablePermitPlugin",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin",
					inj:  injectedResult{PermitStatus: int(fwk.Unschedulable)},
				},
			},
			wantStatus: fwk.NewStatus(fwk.Unschedulable, injectReason).WithPlugin("TestPlugin"),
		},
		{
			name: "ErrorPermitPlugin",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin",
					inj:  injectedResult{PermitStatus: int(fwk.Error)},
				},
			},
			wantStatus: fwk.AsStatus(fmt.Errorf(`running Permit plugin "TestPlugin": %w`, errInjectedStatus)).WithPlugin("TestPlugin"),
		},
		{
			name: "UnschedulableAndUnresolvablePermitPlugin",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin",
					inj:  injectedResult{PermitStatus: int(fwk.UnschedulableAndUnresolvable)},
				},
			},
			wantStatus: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, injectReason).WithPlugin("TestPlugin"),
		},
		{
			name: "WaitPermitPlugin",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin",
					inj:  injectedResult{PermitStatus: int(fwk.Wait)},
				},
				{
					name: "TestPlugin2",
					inj:  injectedResult{PermitStatus: int(fwk.Wait), PermitTimeout: time.Second},
				},
			},
			wantPluginsWaitTime: map[string]time.Duration{
				"TestPlugin":  0,
				"TestPlugin2": time.Second,
			},
			wantStatus: fwk.NewStatus(fwk.Wait, "injected status, one or more plugins asked to wait and no plugin rejected pod"),
		},
		{
			name: "SuccessSuccessPermitPlugin",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin",
					inj:  injectedResult{PermitStatus: int(fwk.Success)},
				},
				{
					name: "TestPlugin 1",
					inj:  injectedResult{PermitStatus: int(fwk.Success)},
				},
			},
			wantStatus: nil,
		},
		{
			name: "ErrorAndErrorPlugins",
			plugins: []*TestPlugin{
				{
					name: "TestPlugin",
					inj:  injectedResult{PermitStatus: int(fwk.Error)},
				},
				{
					name: "TestPlugin 1",
					inj:  injectedResult{PermitStatus: int(fwk.Error)},
				},
			},
			wantStatus: fwk.AsStatus(fmt.Errorf(`running Permit plugin "TestPlugin": %w`, errInjectedStatus)).WithPlugin("TestPlugin"),
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			registry := Registry{}
			configPlugins := &config.Plugins{}

			for _, pl := range tt.plugins {
				tmpPl := pl
				if err := registry.Register(pl.name, func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
					return tmpPl, nil
				}); err != nil {
					t.Fatalf("Unable to register Permit plugin: %s", pl.name)
				}

				configPlugins.Permit.Enabled = append(
					configPlugins.Permit.Enabled,
					config.Plugin{Name: pl.name},
				)
			}
			profile := config.KubeSchedulerProfile{Plugins: configPlugins}
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			f, err := newFrameworkWithQueueSortAndBind(ctx, registry, profile,
				WithWaitingPods(NewWaitingPodsMap()),
			)
			defer func() {
				_ = f.Close()
			}()
			if err != nil {
				t.Fatalf("fail to create framework: %s", err)
			}

			pluginsWaitTime, status := f.RunPermitPlugins(ctx, state, pod, "")
			if diff := cmp.Diff(tt.wantStatus, status, statusCmpOpts...); diff != "" {
				t.Errorf("Wrong status code (-want,+got):\n%s", diff)
			}
			if diff := cmp.Diff(tt.wantPluginsWaitTime, pluginsWaitTime); diff != "" {
				t.Errorf("Wrong plugins wait time map (-want,+got):\n%s", diff)
			}
		})
	}
}

// withMetricsRecorder set metricsRecorder for the scheduling frameworkImpl.
func withMetricsRecorder(recorder *metrics.MetricAsyncRecorder) Option {
	return func(o *frameworkOptions) {
		o.metricsRecorder = recorder
	}
}

func TestRecordingMetrics(t *testing.T) {
	state.SetRecordPluginMetrics(true)
	tests := []struct {
		name               string
		action             func(ctx context.Context, f framework.Framework)
		inject             injectedResult
		wantExtensionPoint string
		wantStatus         fwk.Code
	}{
		{
			name:               "PreFilter - Success",
			action:             func(ctx context.Context, f framework.Framework) { f.RunPreFilterPlugins(ctx, state, pod) },
			wantExtensionPoint: "PreFilter",
			wantStatus:         fwk.Success,
		},
		{
			name:               "PreScore - Success",
			action:             func(ctx context.Context, f framework.Framework) { f.RunPreScorePlugins(ctx, state, pod, nil) },
			wantExtensionPoint: "PreScore",
			wantStatus:         fwk.Success,
		},
		{
			name: "Score - Success",
			action: func(ctx context.Context, f framework.Framework) {
				f.RunScorePlugins(ctx, state, pod, BuildNodeInfos(nodes))
			},
			wantExtensionPoint: "Score",
			wantStatus:         fwk.Success,
		},
		{
			name:               "Reserve - Success",
			action:             func(ctx context.Context, f framework.Framework) { f.RunReservePluginsReserve(ctx, state, pod, "") },
			wantExtensionPoint: "Reserve",
			wantStatus:         fwk.Success,
		},
		{
			name:               "Unreserve - Success",
			action:             func(ctx context.Context, f framework.Framework) { f.RunReservePluginsUnreserve(ctx, state, pod, "") },
			wantExtensionPoint: "Unreserve",
			wantStatus:         fwk.Success,
		},
		{
			name:               "PreBind - Success",
			action:             func(ctx context.Context, f framework.Framework) { f.RunPreBindPlugins(ctx, state, pod, "") },
			wantExtensionPoint: "PreBind",
			wantStatus:         fwk.Success,
		},
		{
			name:               "Bind - Success",
			action:             func(ctx context.Context, f framework.Framework) { f.RunBindPlugins(ctx, state, pod, "") },
			wantExtensionPoint: "Bind",
			wantStatus:         fwk.Success,
		},
		{
			name:               "PostBind - Success",
			action:             func(ctx context.Context, f framework.Framework) { f.RunPostBindPlugins(ctx, state, pod, "") },
			wantExtensionPoint: "PostBind",
			wantStatus:         fwk.Success,
		},
		{
			name:               "Permit - Success",
			action:             func(ctx context.Context, f framework.Framework) { f.RunPermitPlugins(ctx, state, pod, "") },
			wantExtensionPoint: "Permit",
			wantStatus:         fwk.Success,
		},
		{
			name: "PlacementGenerate - Success",
			action: func(ctx context.Context, f framework.Framework) {
				f.RunPlacementGeneratePlugins(ctx, state, nil, []fwk.NodeInfo{framework.NewNodeInfo()})
			},
			inject:             injectedResult{GeneratePlacementsResult: []*fwk.Placement{{}}},
			wantExtensionPoint: "PlacementGenerate",
			wantStatus:         fwk.Success,
		},
		{
			name: "PlacementScore - Success",
			action: func(ctx context.Context, f framework.Framework) {
				f.RunPlacementScorePlugins(ctx, state, nil, []*fwk.PodGroupAssignments{{Placement: &fwk.Placement{}}}, []fwk.PlacementCycleState{state})
			},
			wantExtensionPoint: "PlacementScore",
			wantStatus:         fwk.Success,
		},
		{
			name: "PlacementFeasible - Success",
			action: func(ctx context.Context, f framework.Framework) {
				f.RunPlacementFeasiblePlugins(ctx, state, nil, fwk.PlacementProgress{})
			},
			wantExtensionPoint: "PlacementFeasible",
			wantStatus:         fwk.Success,
		},
		{
			name: "PodGroupPostFilter - Success",
			action: func(ctx context.Context, f framework.Framework) {
				var pgSchedulingFunc fwk.PodGroupSchedulingFunc = func(_ context.Context, _ fwk.PodGroupCycleState) (*fwk.PodGroupAssignments, *fwk.Status) {
					return &fwk.PodGroupAssignments{}, nil
				}
				f.RunPodGroupPostFilterPlugins(ctx, state, newQueuedPodGroupInfoForTest("", ""), pgSchedulingFunc)
			},
			inject:             injectedResult{PodGroupPostFilterStatus: int(fwk.Success)},
			wantExtensionPoint: "PodGroupPostFilter",
			wantStatus:         fwk.Success,
		},
		{
			name: "RankNodes - Success",
			action: func(ctx context.Context, f framework.Framework) {
				f.RunRankNodesPlugins(ctx, state, pod, BuildNodeInfos(nodes))
			},
			wantExtensionPoint: "RankNodes",
			wantStatus:         fwk.Success,
		},

		{
			name:               "PreFilter - Error",
			action:             func(ctx context.Context, f framework.Framework) { f.RunPreFilterPlugins(ctx, state, pod) },
			inject:             injectedResult{PreFilterStatus: int(fwk.Error)},
			wantExtensionPoint: "PreFilter",
			wantStatus:         fwk.Error,
		},
		{
			name:               "PreScore - Error",
			action:             func(ctx context.Context, f framework.Framework) { f.RunPreScorePlugins(ctx, state, pod, nil) },
			inject:             injectedResult{PreScoreStatus: int(fwk.Error)},
			wantExtensionPoint: "PreScore",
			wantStatus:         fwk.Error,
		},
		{
			name: "Score - Error",
			action: func(ctx context.Context, f framework.Framework) {
				f.RunScorePlugins(ctx, state, pod, BuildNodeInfos(nodes))
			},
			inject:             injectedResult{ScoreStatus: int(fwk.Error)},
			wantExtensionPoint: "Score",
			wantStatus:         fwk.Error,
		},
		{
			name:               "Reserve - Error",
			action:             func(ctx context.Context, f framework.Framework) { f.RunReservePluginsReserve(ctx, state, pod, "") },
			inject:             injectedResult{ReserveStatus: int(fwk.Error)},
			wantExtensionPoint: "Reserve",
			wantStatus:         fwk.Error,
		},
		{
			name:               "PreBind - Error",
			action:             func(ctx context.Context, f framework.Framework) { f.RunPreBindPlugins(ctx, state, pod, "") },
			inject:             injectedResult{PreBindStatus: int(fwk.Error)},
			wantExtensionPoint: "PreBind",
			wantStatus:         fwk.Error,
		},
		{
			name:               "Bind - Error",
			action:             func(ctx context.Context, f framework.Framework) { f.RunBindPlugins(ctx, state, pod, "") },
			inject:             injectedResult{BindStatus: int(fwk.Error)},
			wantExtensionPoint: "Bind",
			wantStatus:         fwk.Error,
		},
		{
			name:               "Permit - Error",
			action:             func(ctx context.Context, f framework.Framework) { f.RunPermitPlugins(ctx, state, pod, "") },
			inject:             injectedResult{PermitStatus: int(fwk.Error)},
			wantExtensionPoint: "Permit",
			wantStatus:         fwk.Error,
		},
		{
			name:               "Permit - Wait",
			action:             func(ctx context.Context, f framework.Framework) { f.RunPermitPlugins(ctx, state, pod, "") },
			inject:             injectedResult{PermitStatus: int(fwk.Wait)},
			wantExtensionPoint: "Permit",
			wantStatus:         fwk.Wait,
		},
		{
			name: "PlacementGenerate - Error",
			action: func(ctx context.Context, f framework.Framework) {
				f.RunPlacementGeneratePlugins(ctx, state, nil, []fwk.NodeInfo{framework.NewNodeInfo()})
			},
			inject:             injectedResult{GeneratePlacementsStatus: int(fwk.Error)},
			wantExtensionPoint: "PlacementGenerate",
			wantStatus:         fwk.Error,
		},
		{
			name: "PlacementScore - Error",
			action: func(ctx context.Context, f framework.Framework) {
				f.RunPlacementScorePlugins(ctx, state, nil, []*fwk.PodGroupAssignments{{Placement: &fwk.Placement{}}}, []fwk.PlacementCycleState{state})
			},
			inject:             injectedResult{PlacementScoreStatus: int(fwk.Error)},
			wantExtensionPoint: "PlacementScore",
			wantStatus:         fwk.Error,
		},
		{
			name: "PlacementFeasible - Error",
			action: func(ctx context.Context, f framework.Framework) {
				f.RunPlacementFeasiblePlugins(ctx, state, nil, fwk.PlacementProgress{})
			},
			inject:             injectedResult{PlacementFeasibleStatus: int(fwk.Error)},
			wantExtensionPoint: "PlacementFeasible",
			wantStatus:         fwk.Error,
		},
		{
			name: "PodGroupPostFilter - Error",
			action: func(ctx context.Context, f framework.Framework) {
				var pgSchedulingFunc fwk.PodGroupSchedulingFunc = func(_ context.Context, _ fwk.PodGroupCycleState) (*fwk.PodGroupAssignments, *fwk.Status) {
					return &fwk.PodGroupAssignments{}, nil
				}
				f.RunPodGroupPostFilterPlugins(ctx, state, newQueuedPodGroupInfoForTest("", ""), pgSchedulingFunc)
			},
			inject:             injectedResult{PodGroupPostFilterStatus: int(fwk.Error)},
			wantExtensionPoint: "PodGroupPostFilter",
			wantStatus:         fwk.Error,
		},
		{
			name: "RankNodes - Error",
			action: func(ctx context.Context, f framework.Framework) {
				f.RunRankNodesPlugins(ctx, state, pod, BuildNodeInfos(nodes))
			},
			inject:             injectedResult{RankNodesStatus: int(fwk.Error)},
			wantExtensionPoint: "RankNodes",
			wantStatus:         fwk.Error,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
				features.GenericWorkload: true,
			})
			_, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			metrics.FrameworkExtensionPointDuration.Reset()
			metrics.PluginExecutionDuration.Reset()

			plugin := &TestPlugin{name: testPlugin, inj: tt.inject}
			r := make(Registry)
			r.Register(testPlugin,
				func(_ context.Context, _ runtime.Object, fh fwk.Handle) (fwk.Plugin, error) {
					return plugin, nil
				})
			pluginSet := config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin, Weight: 1}}}
			plugins := &config.Plugins{
				Score:              pluginSet,
				PreFilter:          pluginSet,
				Filter:             pluginSet,
				PreScore:           pluginSet,
				Reserve:            pluginSet,
				Permit:             pluginSet,
				PreBind:            pluginSet,
				Bind:               pluginSet,
				PostBind:           pluginSet,
				PlacementGenerate:  pluginSet,
				PlacementScore:     pluginSet,
				PodGroupPostFilter: pluginSet,
			}

			recorder := metrics.NewMetricsAsyncRecorder(100, time.Nanosecond, ctx.Done())
			profile := config.KubeSchedulerProfile{
				PercentageOfNodesToScore:      ptr.To[int32](testPercentageOfNodesToScore),
				PercentageOfPlacementsToScore: ptr.To[int32](testPercentageOfPlacementsToScore),
				SchedulerName:                 testProfileName,
				Plugins:                       plugins,
			}
			f, err := newFrameworkWithQueueSortAndBind(ctx, r, profile,
				withMetricsRecorder(recorder),
				WithWaitingPods(NewWaitingPodsMap()),
				WithSnapshotSharedLister(cache.NewEmptySnapshot()),
			)
			if err != nil {
				cancel()
				t.Fatalf("Failed to create framework for testing: %v", err)
			}
			defer func() {
				_ = f.Close()
			}()

			if tt.wantExtensionPoint == "PlacementFeasible" {
				f.(*frameworkImpl).placementFeasiblePlugins = []fwk.PlacementFeasiblePlugin{plugin}
			}
			if tt.wantExtensionPoint == "RankNodes" {
				f.(*frameworkImpl).rankNodesPlugins = []framework.RankNodesPlugin{plugin}
			}

			tt.action(ctx, f)

			// Stop the goroutine which records metrics and ensure it's stopped.
			cancel()
			<-recorder.IsStoppedCh
			// Try to clean up the metrics buffer again in case it's not empty.
			recorder.FlushMetrics()

			collectAndCompareFrameworkMetrics(t, tt.wantExtensionPoint, tt.wantStatus)
			collectAndComparePluginMetrics(t, tt.wantExtensionPoint, testPlugin, tt.wantStatus)
		})
	}
}

func TestRunBindPlugins(t *testing.T) {
	tests := []struct {
		name       string
		injects    []fwk.Code
		wantStatus fwk.Code
	}{
		{
			name:       "simple success",
			injects:    []fwk.Code{fwk.Success},
			wantStatus: fwk.Success,
		},
		{
			name:       "error on second",
			injects:    []fwk.Code{fwk.Skip, fwk.Error, fwk.Success},
			wantStatus: fwk.Error,
		},
		{
			name:       "all skip",
			injects:    []fwk.Code{fwk.Skip, fwk.Skip, fwk.Skip},
			wantStatus: fwk.Skip,
		},
		{
			name:       "error on third, but not reached",
			injects:    []fwk.Code{fwk.Skip, fwk.Success, fwk.Error},
			wantStatus: fwk.Success,
		},
		{
			name:       "no bind plugin, returns default binder",
			injects:    []fwk.Code{},
			wantStatus: fwk.Success,
		},
		{
			name:       "invalid status",
			injects:    []fwk.Code{fwk.Unschedulable},
			wantStatus: fwk.Unschedulable,
		},
		{
			name:       "simple error",
			injects:    []fwk.Code{fwk.Error},
			wantStatus: fwk.Error,
		},
		{
			name:       "success on second, returns success",
			injects:    []fwk.Code{fwk.Skip, fwk.Success},
			wantStatus: fwk.Success,
		},
		{
			name:       "invalid status, returns error",
			injects:    []fwk.Code{fwk.Skip, fwk.UnschedulableAndUnresolvable},
			wantStatus: fwk.UnschedulableAndUnresolvable,
		},
		{
			name:       "error after success status, returns success",
			injects:    []fwk.Code{fwk.Success, fwk.Error},
			wantStatus: fwk.Success,
		},
		{
			name:       "success before invalid status, returns success",
			injects:    []fwk.Code{fwk.Success, fwk.Error},
			wantStatus: fwk.Success,
		},
		{
			name:       "success after error status, returns error",
			injects:    []fwk.Code{fwk.Error, fwk.Success},
			wantStatus: fwk.Error,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			metrics.FrameworkExtensionPointDuration.Reset()
			metrics.PluginExecutionDuration.Reset()

			pluginSet := config.PluginSet{}
			r := make(Registry)
			for i, inj := range tt.injects {
				name := fmt.Sprintf("bind-%d", i)
				plugin := &TestPlugin{name: name, inj: injectedResult{BindStatus: int(inj)}}
				r.Register(name,
					func(_ context.Context, _ runtime.Object, fh fwk.Handle) (fwk.Plugin, error) {
						return plugin, nil
					})
				pluginSet.Enabled = append(pluginSet.Enabled, config.Plugin{Name: name})
			}
			plugins := &config.Plugins{Bind: pluginSet}
			_, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			recorder := metrics.NewMetricsAsyncRecorder(100, time.Nanosecond, ctx.Done())
			profile := config.KubeSchedulerProfile{
				SchedulerName:                 testProfileName,
				PercentageOfNodesToScore:      ptr.To[int32](testPercentageOfNodesToScore),
				PercentageOfPlacementsToScore: ptr.To[int32](testPercentageOfPlacementsToScore),
				Plugins:                       plugins,
			}
			fwk, err := newFrameworkWithQueueSortAndBind(ctx, r, profile, withMetricsRecorder(recorder))
			if err != nil {
				cancel()
				t.Fatal(err)
			}
			defer func() {
				_ = fwk.Close()
			}()

			st := fwk.RunBindPlugins(ctx, state, pod, "")
			if st.Code() != tt.wantStatus {
				t.Errorf("got status code %s, want %s", st.Code(), tt.wantStatus)
			}

			// Stop the goroutine which records metrics and ensure it's stopped.
			cancel()
			<-recorder.IsStoppedCh
			// Try to clean up the metrics buffer again in case it's not empty.
			recorder.FlushMetrics()
			collectAndCompareFrameworkMetrics(t, "Bind", tt.wantStatus)
		})
	}
}

func TestPermitWaitDurationMetric(t *testing.T) {
	tests := []struct {
		name    string
		inject  injectedResult
		wantRes string
	}{
		{
			name: "WaitOnPermit - No Wait",
		},
		{
			name:    "WaitOnPermit - Wait Timeout",
			inject:  injectedResult{PermitStatus: int(fwk.Wait)},
			wantRes: "Unschedulable",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			metrics.PermitWaitDuration.Reset()

			plugin := &TestPlugin{name: testPlugin, inj: tt.inject}
			r := make(Registry)
			err := r.Register(testPlugin,
				func(_ context.Context, _ runtime.Object, fh fwk.Handle) (fwk.Plugin, error) {
					return plugin, nil
				})
			if err != nil {
				t.Fatal(err)
			}
			plugins := &config.Plugins{
				Permit: config.PluginSet{Enabled: []config.Plugin{{Name: testPlugin, Weight: 1}}},
			}
			profile := config.KubeSchedulerProfile{Plugins: plugins}
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			f, err := newFrameworkWithQueueSortAndBind(ctx, r, profile,
				WithWaitingPods(NewWaitingPodsMap()),
			)
			if err != nil {
				t.Fatalf("Failed to create framework for testing: %v", err)
			}
			defer func() {
				_ = f.Close()
			}()

			pluginsWaitTime, status := f.RunPermitPlugins(ctx, state, pod, "")
			if status.IsWait() {
				f.AddWaitingPod(pod, pluginsWaitTime)
			} else if !status.IsSuccess() {
				t.Fatalf("Failed to run permit plugins: %v", status)
			}
			status = f.WaitOnPermit(ctx, pod)
			if !status.IsSuccess() && tt.wantRes != "Unschedulable" {
				t.Fatalf("Failed to wait on permit: %v", status)
			}

			collectAndComparePermitWaitDuration(t, tt.wantRes)
		})
	}
}

func TestWaitOnPermit(t *testing.T) {
	pod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name: "pod",
			UID:  types.UID("pod"),
		},
	}

	tests := []struct {
		name   string
		action func(f framework.Framework)
		want   *fwk.Status
	}{
		{
			name: "Reject Waiting Pod",
			action: func(f framework.Framework) {
				f.GetWaitingPod(pod.UID).Reject(permitPlugin, "reject message")
			},
			want: fwk.NewStatus(fwk.Unschedulable, "reject message").WithPlugin(permitPlugin),
		},
		{
			name: "Allow Waiting Pod",
			action: func(f framework.Framework) {
				f.GetWaitingPod(pod.UID).Allow(permitPlugin)
			},
			want: nil,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			testPermitPlugin := &TestPermitPlugin{}
			r := make(Registry)
			r.Register(permitPlugin,
				func(_ context.Context, _ runtime.Object, fh fwk.Handle) (fwk.Plugin, error) {
					return testPermitPlugin, nil
				})
			plugins := &config.Plugins{
				Permit: config.PluginSet{Enabled: []config.Plugin{{Name: permitPlugin, Weight: 1}}},
			}
			profile := config.KubeSchedulerProfile{Plugins: plugins}
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			f, err := newFrameworkWithQueueSortAndBind(ctx, r, profile,
				WithWaitingPods(NewWaitingPodsMap()),
			)
			if err != nil {
				t.Fatalf("Failed to create framework for testing: %v", err)
			}
			defer func() {
				_ = f.Close()
			}()

			pluginsWaitTime, runPermitPluginsStatus := f.RunPermitPlugins(ctx, state, pod, "")
			if runPermitPluginsStatus.Code() != fwk.Wait {
				t.Fatalf("Expected RunPermitPlugins to return status %v, but got %v",
					fwk.Wait, runPermitPluginsStatus.Code())
			}
			f.AddWaitingPod(pod, pluginsWaitTime)

			go tt.action(f)

			got := f.WaitOnPermit(ctx, pod)
			if diff := cmp.Diff(tt.want, got, statusCmpOpts...); diff != "" {
				t.Errorf("Unexpected status (-want,+got):\n%s", diff)
			}
		})
	}
}

func TestListPlugins(t *testing.T) {
	tests := []struct {
		name    string
		plugins *config.Plugins
		want    *config.Plugins
	}{
		{
			name:    "Add empty plugin",
			plugins: &config.Plugins{},
			want: &config.Plugins{
				QueueSort: config.PluginSet{Enabled: []config.Plugin{{Name: queueSortPlugin}}},
				Bind:      config.PluginSet{Enabled: []config.Plugin{{Name: bindPlugin}}},
			},
		},
		{
			name: "Add multiple plugins",
			plugins: &config.Plugins{
				Score: config.PluginSet{Enabled: []config.Plugin{{Name: scorePlugin1, Weight: 3}, {Name: scoreWithNormalizePlugin1}}},
			},
			want: &config.Plugins{
				QueueSort: config.PluginSet{Enabled: []config.Plugin{{Name: queueSortPlugin}}},
				Bind:      config.PluginSet{Enabled: []config.Plugin{{Name: bindPlugin}}},
				Score:     config.PluginSet{Enabled: []config.Plugin{{Name: scorePlugin1, Weight: 3}, {Name: scoreWithNormalizePlugin1, Weight: 1}}},
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			profile := config.KubeSchedulerProfile{Plugins: tt.plugins}
			_, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			f, err := newFrameworkWithQueueSortAndBind(ctx, registry, profile)
			if err != nil {
				t.Fatalf("Failed to create framework for testing: %v", err)
			}
			defer func() {
				_ = f.Close()
			}()
			got := f.ListPlugins()
			if diff := cmp.Diff(tt.want, got); diff != "" {
				t.Errorf("Unexpected plugins (-want,+got):\n%s", diff)
			}
		})
	}
}

func TestClose(t *testing.T) {
	tests := []struct {
		name    string
		plugins *config.Plugins
		wantErr error
	}{
		{
			name: "close doesn't return error",
			plugins: &config.Plugins{
				MultiPoint: config.PluginSet{
					Enabled: []config.Plugin{
						{Name: testPlugin, Weight: 5},
					},
				},
			},
		},
		{
			name: "close returns error",
			plugins: &config.Plugins{
				MultiPoint: config.PluginSet{
					Enabled: []config.Plugin{
						{Name: testPlugin, Weight: 5},
						{Name: testCloseErrorPlugin},
					},
				},
			},
			wantErr: errClose,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			fw, err := NewFramework(ctx, registry, &config.KubeSchedulerProfile{Plugins: tc.plugins})
			if err != nil {
				t.Fatalf("Unexpected error during calling NewFramework, got %v", err)
			}
			err = fw.Close()
			if !errors.Is(err, tc.wantErr) {
				t.Fatalf("Unexpected error from Close(), got: %v, want: %v", err, tc.wantErr)
			}
		})
	}
}

func buildScoreConfigDefaultWeights(ps ...string) *config.Plugins {
	return buildScoreConfigWithWeights(defaultWeights, ps...)
}

func buildScoreConfigWithWeights(weights map[string]int32, ps ...string) *config.Plugins {
	var plugins []config.Plugin
	for _, p := range ps {
		plugins = append(plugins, config.Plugin{Name: p, Weight: weights[p]})
	}
	return &config.Plugins{Score: config.PluginSet{Enabled: plugins}}
}

type injectedResult struct {
	ScoreRes                 int64                         `json:"scoreRes,omitempty"`
	NormalizeRes             int64                         `json:"normalizeRes,omitempty"`
	ScoreStatus              int                           `json:"scoreStatus,omitempty"`
	NormalizeStatus          int                           `json:"normalizeStatus,omitempty"`
	PreFilterResult          *fwk.PreFilterResult          `json:"preFilterResult,omitempty"`
	PreFilterStatus          int                           `json:"preFilterStatus,omitempty"`
	PreFilterAddPodStatus    int                           `json:"preFilterAddPodStatus,omitempty"`
	PreFilterRemovePodStatus int                           `json:"preFilterRemovePodStatus,omitempty"`
	FilterStatus             int                           `json:"filterStatus,omitempty"`
	PostFilterStatus         int                           `json:"postFilterStatus,omitempty"`
	PreScoreStatus           int                           `json:"preScoreStatus,omitempty"`
	ReserveStatus            int                           `json:"reserveStatus,omitempty"`
	PreBindPreFlightStatus   int                           `json:"preBindPreFlightStatus,omitempty"`
	PreBindStatus            int                           `json:"preBindStatus,omitempty"`
	BindStatus               int                           `json:"bindStatus,omitempty"`
	PermitStatus             int                           `json:"permitStatus,omitempty"`
	PermitTimeout            time.Duration                 `json:"permitTimeout,omitempty"`
	GeneratePlacementsResult []*fwk.Placement              `json:"generatePlacementsResult,omitempty"`
	GeneratePlacementsStatus int                           `json:"generatePlacementsStatus,omitempty"`
	PlacementScoreStatus     int                           `json:"placementScoreStatus,omitempty"`
	PlacementFeasibleStatus  int                           `json:"placementFeasibleStatus,omitempty"`
	PodGroupPostFilterStatus int                           `json:"podGroupPostFilterStatus,omitempty"`
	PodGroupPostFilterResult *fwk.PodGroupPostFilterResult `json:"podGroupPostFilterResult,omitempty"`
	RankNodesStatus          int                           `json:"rankNodesStatus,omitempty"`
}

func setScoreRes(inj injectedResult) (int64, *fwk.Status) {
	if fwk.Code(inj.ScoreStatus) != fwk.Success {
		return 0, fwk.NewStatus(fwk.Code(inj.ScoreStatus), "injecting failure.")
	}
	return inj.ScoreRes, nil
}

func injectNormalizeRes(inj injectedResult, scores fwk.NodeScoreList) *fwk.Status {
	if fwk.Code(inj.NormalizeStatus) != fwk.Success {
		return fwk.NewStatus(fwk.Code(inj.NormalizeStatus), "injecting failure.")
	}
	for i := range scores {
		scores[i].Score = inj.NormalizeRes
	}
	return nil
}

func collectAndComparePluginMetrics(t *testing.T, wantExtensionPoint, wantPlugin string, wantStatus fwk.Code) {
	t.Helper()
	m := metrics.PluginExecutionDuration.WithLabelValues(wantPlugin, wantExtensionPoint, wantStatus.String())

	count, err := testutil.GetHistogramMetricCount(m)
	if err != nil {
		t.Errorf("Failed to get %s sampleCount, err: %v", metrics.PluginExecutionDuration.Name, err)
	}
	if count == 0 {
		t.Error("Expect at least 1 sample")
	}
	value, err := testutil.GetHistogramMetricValue(m)
	if err != nil {
		t.Errorf("Failed to get %s value, err: %v", metrics.PluginExecutionDuration.Name, err)
	}
	checkLatency(t, value)
}

func collectAndCompareFrameworkMetrics(t *testing.T, wantExtensionPoint string, wantStatus fwk.Code) {
	t.Helper()
	m := metrics.FrameworkExtensionPointDuration.WithLabelValues(wantExtensionPoint, wantStatus.String(), testProfileName)

	count, err := testutil.GetHistogramMetricCount(m)
	if err != nil {
		t.Errorf("Failed to get %s sampleCount, err: %v", metrics.FrameworkExtensionPointDuration.Name, err)
	}
	if count != 1 {
		t.Errorf("Expect 1 sample, got: %v", count)
	}
	value, err := testutil.GetHistogramMetricValue(m)
	if err != nil {
		t.Errorf("Failed to get %s value, err: %v", metrics.FrameworkExtensionPointDuration.Name, err)
	}
	checkLatency(t, value)
}

func collectAndComparePermitWaitDuration(t *testing.T, wantRes string) {
	m := metrics.PermitWaitDuration.WithLabelValues(wantRes)
	count, err := testutil.GetHistogramMetricCount(m)
	if err != nil {
		t.Errorf("Failed to get %s sampleCount, err: %v", metrics.PermitWaitDuration.Name, err)
	}
	if wantRes == "" {
		if count != 0 {
			t.Errorf("Expect 0 sample, got: %v", count)
		}
	} else {
		if count != 1 {
			t.Errorf("Expect 1 sample, got: %v", count)
		}
		value, err := testutil.GetHistogramMetricValue(m)
		if err != nil {
			t.Errorf("Failed to get %s value, err: %v", metrics.PermitWaitDuration.Name, err)
		}
		checkLatency(t, value)
	}
}

func mustNewPodInfo(t *testing.T, pod *v1.Pod) *framework.PodInfo {
	podInfo, err := framework.NewPodInfo(pod)
	if err != nil {
		t.Fatal(err)
	}
	return podInfo
}

// BuildNodeInfos build NodeInfo slice from a v1.Node slice
func BuildNodeInfos(nodes []*v1.Node) []fwk.NodeInfo {
	res := make([]fwk.NodeInfo, len(nodes))
	for i := 0; i < len(nodes); i++ {
		res[i] = framework.NewNodeInfo()
		res[i].SetNode(nodes[i])
	}
	return res
}

func TestRunPlacementGeneratePlugins(t *testing.T) {
	nodeResources := []*v1.Node{
		st.MakeNode().Name("node1").Obj(),
		st.MakeNode().Name("node2").Obj(),
		st.MakeNode().Name("node3").Obj(),
	}
	nodesInCluster := make([]fwk.NodeInfo, len(nodeResources))
	for i, node := range nodeResources {
		nodesInCluster[i] = framework.NewNodeInfo()
		nodesInCluster[i].SetNode(node)
	}
	placement := func(name string, nodeIndices ...int) *fwk.Placement {
		p := &fwk.Placement{Name: name}
		for _, i := range nodeIndices {
			p.Nodes = append(p.Nodes, nodesInCluster[i])
		}
		return p
	}
	unconstrained := func(state fwk.PodGroupCycleState, parent *fwk.Placement) (*fwk.GeneratePlacementsResult, *fwk.Status) {
		state.PlacementState(parent).Write("shared", &mergeData{value: "ignored"})
		state.Write("group", &mergeData{value: "global"})
		return &fwk.GeneratePlacementsResult{Placements: []*fwk.Placement{parent}}, nil
	}
	constrainedWithState := func(state fwk.PodGroupCycleState, _ *fwk.Placement) (*fwk.GeneratePlacementsResult, *fwk.Status) {
		p := placement("state", 0, 1)
		state.PlacementState(p).Write("shared", &mergeData{value: "constrained"})
		return &fwk.GeneratePlacementsResult{Placements: []*fwk.Placement{p}}, nil
	}
	parentAlternative := func(name string) func(fwk.PodGroupCycleState, *fwk.Placement) (*fwk.GeneratePlacementsResult, *fwk.Status) {
		return func(state fwk.PodGroupCycleState, parent *fwk.Placement) (*fwk.GeneratePlacementsResult, *fwk.Status) {
			state.PlacementState(parent).Write(fwk.StateKey(name), &mergeData{value: name})
			return &fwk.GeneratePlacementsResult{Placements: []*fwk.Placement{parent, placement(name, 0, 1)}}, nil
		}
	}
	tests := map[string]struct {
		plugins          []*TestPlacementGeneratePlugin
		wantPlacements   []*fwk.Placement
		wantStatusCode   fwk.Code
		wantFailedPlugin string
		wantStates       []map[fwk.StateKey]string
		wantMissingKeys  []fwk.StateKey
		wantGroupState   map[fwk.StateKey]string
	}{
		"When no plugins provided, returns a single placement with initial nodes": {
			wantPlacements: []*fwk.Placement{placement("", 0, 1, 2)},
		},
		"When one plugin provided, returns placements generated by the plugin": {
			plugins: []*TestPlacementGeneratePlugin{
				{inj: injectedResult{GeneratePlacementsResult: []*fwk.Placement{placement("foo", 0, 1), placement("bar", 1, 2)}}},
			},
			wantPlacements: []*fwk.Placement{placement("foo", 0, 1), placement("bar", 1, 2)},
		},
		"When plugin fails, returns error status": {
			plugins: []*TestPlacementGeneratePlugin{
				{inj: injectedResult{GeneratePlacementsStatus: int(fwk.Error)}},
			},
			wantStatusCode:   fwk.Error,
			wantFailedPlugin: "plugin[0]",
		},
		"When plugin returns no placements, returns unschedulable": {
			plugins:          []*TestPlacementGeneratePlugin{{}},
			wantStatusCode:   fwk.Unschedulable,
			wantFailedPlugin: "plugin[0]",
		},
		"When plugin returns a nil result, returns unschedulable": {
			plugins: []*TestPlacementGeneratePlugin{
				{generateFn: func(fwk.PodGroupCycleState, *fwk.Placement) (*fwk.GeneratePlacementsResult, *fwk.Status) {
					return nil, nil
				}},
			},
			wantStatusCode:   fwk.Unschedulable,
			wantFailedPlugin: "plugin[0]",
		},
		"two single-placement plugins intersect": {
			plugins: []*TestPlacementGeneratePlugin{
				{inj: injectedResult{GeneratePlacementsResult: []*fwk.Placement{placement("a", 0, 1)}}},
				{inj: injectedResult{GeneratePlacementsResult: []*fwk.Placement{placement("b", 1, 2)}}},
			},
			wantPlacements: []*fwk.Placement{placement("a/b", 1)},
		},
		"cross product drops empty intersections": {
			plugins: []*TestPlacementGeneratePlugin{
				{inj: injectedResult{GeneratePlacementsResult: []*fwk.Placement{placement("a1", 0), placement("a2", 1)}}},
				{inj: injectedResult{GeneratePlacementsResult: []*fwk.Placement{placement("b1", 0, 1), placement("b2", 2)}}},
			},
			wantPlacements: []*fwk.Placement{placement("a1/b1", 0), placement("a2/b1", 1)},
		},
		"three plugins fold-merge": {
			plugins: []*TestPlacementGeneratePlugin{
				{inj: injectedResult{GeneratePlacementsResult: []*fwk.Placement{placement("a", 0, 1, 2)}}},
				{inj: injectedResult{GeneratePlacementsResult: []*fwk.Placement{placement("b", 1, 2)}}},
				{inj: injectedResult{GeneratePlacementsResult: []*fwk.Placement{placement("c", 2)}}},
			},
			wantPlacements: []*fwk.Placement{placement("a/b/c", 2)},
		},
		"no overlap is unschedulable": {
			plugins: []*TestPlacementGeneratePlugin{
				{inj: injectedResult{GeneratePlacementsResult: []*fwk.Placement{placement("a", 0)}}},
				{inj: injectedResult{GeneratePlacementsResult: []*fwk.Placement{placement("b", 1)}}},
			},
			wantStatusCode: fwk.Unschedulable,
		},
		"an unconstrained plugin before a constraining plugin has no placement state": {
			plugins: []*TestPlacementGeneratePlugin{
				{generateFn: unconstrained},
				{generateFn: constrainedWithState},
			},
			wantPlacements:  []*fwk.Placement{placement("state", 0, 1)},
			wantStates:      []map[fwk.StateKey]string{{"shared": "constrained"}},
			wantMissingKeys: []fwk.StateKey{"group"},
			wantGroupState:  map[fwk.StateKey]string{"group": "global"},
		},
		"an unconstrained plugin after a constraining plugin has no placement state": {
			plugins: []*TestPlacementGeneratePlugin{
				{generateFn: constrainedWithState},
				{generateFn: unconstrained},
			},
			wantPlacements:  []*fwk.Placement{placement("state", 0, 1)},
			wantStates:      []map[fwk.StateKey]string{{"shared": "constrained"}},
			wantMissingKeys: []fwk.StateKey{"group"},
			wantGroupState:  map[fwk.StateKey]string{"group": "global"},
		},
		"all unconstrained plugins return fresh placement without their placement state": {
			plugins: []*TestPlacementGeneratePlugin{
				{generateFn: unconstrained},
				{generateFn: unconstrained},
			},
			wantPlacements:  []*fwk.Placement{placement("", 0, 1, 2)},
			wantMissingKeys: []fwk.StateKey{"shared", "group"},
			wantGroupState:  map[fwk.StateKey]string{"group": "global"},
		},
		"a single unconstrained plugin has no placement state": {
			plugins:         []*TestPlacementGeneratePlugin{{generateFn: unconstrained}},
			wantPlacements:  []*fwk.Placement{placement("", 0, 1, 2)},
			wantMissingKeys: []fwk.StateKey{"shared", "group"},
			wantGroupState:  map[fwk.StateKey]string{"group": "global"},
		},
		"unconstrained state is not copied into merged placements": {
			plugins: []*TestPlacementGeneratePlugin{
				{generateFn: unconstrained},
				{inj: injectedResult{GeneratePlacementsResult: []*fwk.Placement{placement("a1", 0), placement("a2", 1)}}},
				{inj: injectedResult{GeneratePlacementsResult: []*fwk.Placement{placement("b", 0, 1)}}},
			},
			wantPlacements:  []*fwk.Placement{placement("a1/b", 0), placement("a2/b", 1)},
			wantMissingKeys: []fwk.StateKey{"shared", "group"},
			wantGroupState:  map[fwk.StateKey]string{"group": "global"},
		},
		"conflicting state from constraining plugins returns an error": {
			plugins: []*TestPlacementGeneratePlugin{
				{generateFn: constrainedWithState},
				{generateFn: constrainedWithState},
			},
			wantStatusCode: fwk.Error,
		},
		"parent alternatives keep each plugin's parent state isolated": {
			plugins: []*TestPlacementGeneratePlugin{
				{generateFn: parentAlternative("a")},
				{generateFn: parentAlternative("b")},
			},
			wantPlacements: []*fwk.Placement{
				placement("/", 0, 1, 2), placement("/b", 0, 1), placement("a/", 0, 1), placement("a/b", 0, 1),
			},
			wantStates: []map[fwk.StateKey]string{{"a": "a", "b": "b"}, {"a": "a"}, {"b": "b"}, {}},
		},
		"a new placement with the same nodes as the parent keeps its state": {
			plugins: []*TestPlacementGeneratePlugin{
				{generateFn: func(state fwk.PodGroupCycleState, parent *fwk.Placement) (*fwk.GeneratePlacementsResult, *fwk.Status) {
					p := &fwk.Placement{Name: "full", Nodes: parent.Nodes}
					state.PlacementState(p).Write("shared", &mergeData{value: "constrained"})
					return &fwk.GeneratePlacementsResult{Placements: []*fwk.Placement{p}}, nil
				}},
			},
			wantPlacements: []*fwk.Placement{placement("full", 0, 1, 2)},
			wantStates:     []map[fwk.StateKey]string{{"shared": "constrained"}},
		},
		"same placement name from different plugins succeeds": {
			plugins: []*TestPlacementGeneratePlugin{
				{inj: injectedResult{GeneratePlacementsResult: []*fwk.Placement{placement("dup", 0, 1)}}},
				{inj: injectedResult{GeneratePlacementsResult: []*fwk.Placement{placement("dup", 1, 2)}}},
			},
			wantPlacements: []*fwk.Placement{placement("dup/dup", 1)},
		},
		"empty placement name succeeds": {
			plugins: []*TestPlacementGeneratePlugin{
				{inj: injectedResult{GeneratePlacementsResult: []*fwk.Placement{placement("a", 0, 1)}}},
				{inj: injectedResult{GeneratePlacementsResult: []*fwk.Placement{placement("", 1, 2)}}},
			},
			wantPlacements: []*fwk.Placement{placement("a/", 1)},
		},
		"placement name containing the separator is an error": {
			plugins: []*TestPlacementGeneratePlugin{
				{inj: injectedResult{GeneratePlacementsResult: []*fwk.Placement{placement("zone-a/rack-1", 0)}}},
			},
			wantStatusCode:   fwk.Error,
			wantFailedPlugin: "plugin[0]",
		},
		"duplicate placement names from one plugin are an error": {
			plugins: []*TestPlacementGeneratePlugin{
				{inj: injectedResult{GeneratePlacementsResult: []*fwk.Placement{placement("dup", 0), placement("dup", 1)}}},
			},
			wantStatusCode:   fwk.Error,
			wantFailedPlugin: "plugin[0]",
		},
		"nil placement is an error": {
			plugins: []*TestPlacementGeneratePlugin{
				{inj: injectedResult{GeneratePlacementsResult: []*fwk.Placement{nil}}},
			},
			wantStatusCode:   fwk.Error,
			wantFailedPlugin: "plugin[0]",
		},
		"a later plugin error is attributed to that plugin": {
			plugins: []*TestPlacementGeneratePlugin{
				{inj: injectedResult{GeneratePlacementsResult: []*fwk.Placement{placement("a", 0)}}},
				{inj: injectedResult{GeneratePlacementsStatus: int(fwk.Error)}},
			},
			wantStatusCode:   fwk.Error,
			wantFailedPlugin: "plugin[1]",
		},
	}

	for name, tt := range tests {
		t.Run(name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)

			r := make(Registry)
			pluginSet := config.PluginSet{}
			for i, plugin := range tt.plugins {
				pluginName := fmt.Sprintf("plugin[%d]", i)
				pluginSet.Enabled = append(pluginSet.Enabled, config.Plugin{Name: pluginName})
				plugin.name = pluginName
				err := r.Register(pluginName, func(ctx context.Context, _ runtime.Object, fh fwk.Handle) (fwk.Plugin, error) {
					return plugin, nil
				})
				if err != nil {
					t.Fatalf("failed to register PlacementGeneratePlugin %q: %v", pluginName, err)
				}
			}

			profile := config.KubeSchedulerProfile{Plugins: &config.Plugins{PlacementGenerate: pluginSet}}
			fw, err := newFrameworkWithQueueSortAndBind(ctx, r, profile, WithSnapshotSharedLister(cache.NewEmptySnapshot()))
			if err != nil {
				t.Fatalf("Unexpected error during calling NewFramework, got %v", err)
			}

			state := framework.NewCycleState()
			result, status := fw.RunPlacementGeneratePlugins(ctx, state, nil, nodesInCluster)

			if status.Code() != tt.wantStatusCode {
				t.Fatalf("Unexpected status code, want %v, got %v (%v)", tt.wantStatusCode, status.Code(), status)
			}
			if !status.IsSuccess() && status.Plugin() != tt.wantFailedPlugin {
				t.Errorf("Unexpected failed plugin, want %q, got %q", tt.wantFailedPlugin, status.Plugin())
			}
			if diff := cmp.Diff(tt.wantPlacements, result, cmp.AllowUnexported(framework.NodeInfo{})); diff != "" {
				t.Errorf("Unexpected placements (-want,+got):\n%s", diff)
			}
			if len(tt.wantStates) > 0 && len(tt.wantStates) != len(result) {
				t.Fatalf("expected state for %d placements, got %d placements", len(tt.wantStates), len(result))
			}
			stateKeys := sets.New(tt.wantMissingKeys...)
			for _, want := range tt.wantStates {
				for key := range want {
					stateKeys.Insert(key)
				}
			}
			for i, p := range result {
				var want map[fwk.StateKey]string
				if len(tt.wantStates) > 0 {
					want = tt.wantStates[i]
				}
				for key := range stateKeys {
					data, err := state.PlacementState(p).Read(key)
					value, present := want[key]
					if !present {
						if !errors.Is(err, fwk.ErrNotFound) {
							t.Errorf("placement %q unexpectedly has state %q: %v, %v", p.Name, key, data, err)
						}
						continue
					}
					if err != nil {
						t.Fatalf("placement %q missing state %q: %v", p.Name, key, err)
					}
					if got := data.(*mergeData).value; got != value {
						t.Errorf("placement %q state %q = %q, want %q", p.Name, key, got, value)
					}
				}
			}
			for key, want := range tt.wantGroupState {
				data, err := state.Read(key)
				if err != nil {
					t.Fatalf("group state missing key %q: %v", key, err)
				}
				if got := data.(*mergeData).value; got != want {
					t.Errorf("group state %q = %q, want %q", key, got, want)
				}
			}
		})
	}
}

type placementScoreResult struct {
	score  int64
	status *fwk.Status
}

type testPlacementScorePlugin struct {
	name        string
	weight      int32
	results     map[*fwk.Placement]placementScoreResult
	normalizeFn func(scores []fwk.PlacementScore) *fwk.Status
}

func (pl *testPlacementScorePlugin) Name() string {
	return pl.name
}

func (pl *testPlacementScorePlugin) ScorePlacement(ctx context.Context, state fwk.PlacementCycleState, podGroup fwk.PodGroupInfo, placement *fwk.PodGroupAssignments) (int64, *fwk.Status) {
	r := pl.results[placement.Placement]
	return r.score, r.status
}

func (pl *testPlacementScorePlugin) PlacementScoreExtensions() fwk.PlacementScoreExtensions {
	if pl.normalizeFn == nil {
		return nil
	}
	return pl
}

func (pl *testPlacementScorePlugin) NormalizePlacementScore(ctx context.Context, state fwk.PodGroupCycleState, podGroup fwk.PodGroupInfo, scores []fwk.PlacementScore) *fwk.Status {
	return pl.normalizeFn(scores)
}

func TestRunPlacementScorePlugins(t *testing.T) {
	// 3 placements, the content doesn't matter as they're not used in the test
	placements := []*fwk.Placement{{}, {}, {}}

	tests := []struct {
		name            string
		plugins         []testPlacementScorePlugin
		canceledContext bool
		wantScore       []fwk.PlacementPluginScores
		wantStatusCode  fwk.Code
	}{
		{
			name: "all success",
			plugins: []testPlacementScorePlugin{
				{
					name:   "plugin1",
					weight: 1,
					results: map[*fwk.Placement]placementScoreResult{
						placements[0]: {score: 0, status: nil},
						placements[1]: {score: 50, status: nil},
						placements[2]: {score: 100, status: nil},
					},
				},
				{
					name:   "plugin2",
					weight: 2,
					results: map[*fwk.Placement]placementScoreResult{
						placements[0]: {score: 0, status: nil},
						placements[1]: {score: 50, status: nil},
						placements[2]: {score: 0, status: nil},
					},
				},
			},
			wantScore: []fwk.PlacementPluginScores{
				{
					Placement: placements[0],
					Scores: []fwk.PluginScore{
						{Name: "plugin1", Score: 0},
						{Name: "plugin2", Score: 0},
					},
					TotalScore: 0,
				},
				{
					Placement: placements[1],
					Scores: []fwk.PluginScore{
						{Name: "plugin1", Score: 50},
						{Name: "plugin2", Score: 100},
					},
					TotalScore: 150,
				},
				{
					Placement: placements[2],
					Scores: []fwk.PluginScore{
						{Name: "plugin1", Score: 100},
						{Name: "plugin2", Score: 0},
					},
					TotalScore: 100,
				},
			},
			wantStatusCode: fwk.Success,
		},
		{
			name: "any error",
			plugins: []testPlacementScorePlugin{
				{
					name:   "plugin1",
					weight: 1,
					results: map[*fwk.Placement]placementScoreResult{
						placements[0]: {score: 0, status: nil},
						placements[1]: {score: 50, status: nil},
						placements[2]: {score: 100, status: nil},
					},
				},
				{
					name:   "plugin2",
					weight: 2,
					results: map[*fwk.Placement]placementScoreResult{
						placements[0]: {score: 0, status: nil},
						placements[1]: {score: 50, status: fwk.NewStatus(fwk.Error, "error for test")},
						placements[2]: {score: 0, status: nil},
					},
				},
			},
			wantStatusCode: fwk.Error,
		},
		{
			name:    "no plugins",
			plugins: []testPlacementScorePlugin{},
			wantScore: []fwk.PlacementPluginScores{
				{Placement: placements[0]},
				{Placement: placements[1]},
				{Placement: placements[2]},
			},
			wantStatusCode: fwk.Success,
		},
		{
			name: "normalize success",
			plugins: []testPlacementScorePlugin{
				{
					name:   "plugin1",
					weight: 1,
					results: map[*fwk.Placement]placementScoreResult{
						placements[0]: {score: 0, status: nil},
						placements[1]: {score: 50, status: nil},
						placements[2]: {score: 100, status: nil},
					},
				},
				{
					name:   "plugin2",
					weight: 2,
					results: map[*fwk.Placement]placementScoreResult{
						placements[0]: {score: 100, status: nil},
						placements[1]: {score: 200, status: nil},
						placements[2]: {score: 400, status: nil},
					},
					normalizeFn: func(scores []fwk.PlacementScore) *fwk.Status {
						for i := range scores {
							scores[i].Score = int64(float32(scores[i].Score) / float32(scores[2].Score) * 100)
						}
						return nil
					},
				}},
			wantScore: []fwk.PlacementPluginScores{
				{
					Placement: placements[0],
					Scores: []fwk.PluginScore{
						{Name: "plugin1", Score: 0},
						{Name: "plugin2", Score: 50},
					},
					TotalScore: 50,
				},
				{
					Placement: placements[1],
					Scores: []fwk.PluginScore{
						{Name: "plugin1", Score: 50},
						{Name: "plugin2", Score: 100},
					},
					TotalScore: 150,
				},
				{
					Placement: placements[2],
					Scores: []fwk.PluginScore{
						{Name: "plugin1", Score: 100},
						{Name: "plugin2", Score: 200},
					},
					TotalScore: 300,
				},
			},
			wantStatusCode: fwk.Success,
		},
		{
			name: "normalize failure",
			plugins: []testPlacementScorePlugin{
				{
					name:   "plugin1",
					weight: 1,
					results: map[*fwk.Placement]placementScoreResult{
						placements[0]: {score: 0, status: nil},
						placements[1]: {score: 50, status: nil},
						placements[2]: {score: 100, status: nil},
					},
				},
				{
					name:   "plugin2",
					weight: 2,
					results: map[*fwk.Placement]placementScoreResult{
						placements[0]: {score: 0, status: nil},
						placements[1]: {score: 50, status: nil},
						placements[2]: {score: 100, status: nil},
					},
					normalizeFn: func(scores []fwk.PlacementScore) *fwk.Status {
						return fwk.NewStatus(fwk.Error, "error for test")
					},
				}},
			wantStatusCode: fwk.Error,
		},
		{
			name: "plugin result is greater than max score",
			plugins: []testPlacementScorePlugin{
				{
					name:   "plugin1",
					weight: 1,
					results: map[*fwk.Placement]placementScoreResult{
						placements[0]: {score: 0, status: nil},
						placements[1]: {score: 101, status: nil},
						placements[2]: {score: 100, status: nil},
					},
				},
			},
			wantStatusCode: fwk.Error,
		},
		{
			name: "plugin result is less than min score",
			plugins: []testPlacementScorePlugin{
				{
					name:   "plugin1",
					weight: 1,
					results: map[*fwk.Placement]placementScoreResult{
						placements[0]: {score: 0, status: nil},
						placements[1]: {score: -1, status: nil},
						placements[2]: {score: 100, status: nil},
					},
				},
			},
			wantStatusCode: fwk.Error,
		},
		{
			name:            "canceled context, no plugins",
			plugins:         []testPlacementScorePlugin{},
			canceledContext: true,
			wantStatusCode:  fwk.Error,
		},
		{
			name: "canceled context",
			plugins: []testPlacementScorePlugin{
				{
					name:   "plugin1",
					weight: 1,
					results: map[*fwk.Placement]placementScoreResult{
						placements[0]: {score: 0, status: nil},
						placements[1]: {score: 50, status: nil},
						placements[2]: {score: 100, status: nil},
					},
				},
			},
			canceledContext: true,
			wantStatusCode:  fwk.Error,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			r := make(Registry)
			pluginSet := config.PluginSet{}
			for _, p := range tt.plugins {
				pluginSet.Enabled = append(pluginSet.Enabled, config.Plugin{Name: p.name, Weight: p.weight})
				err := r.Register(p.name, func(ctx context.Context, _ runtime.Object, fh fwk.Handle) (fwk.Plugin, error) {
					return &p, nil
				})
				if err != nil {
					t.Fatalf("Unexpected error during call to Register, got %v", err)
				}
			}
			profile := config.KubeSchedulerProfile{Plugins: &config.Plugins{PlacementScore: pluginSet}}
			fw, err := newFrameworkWithQueueSortAndBind(ctx, r, profile, WithSnapshotSharedLister(cache.NewEmptySnapshot()))
			if err != nil {
				t.Fatalf("Unexpected error during calling NewFramework, got %v", err)
			}
			assumedPlacements := make([]*fwk.PodGroupAssignments, len(placements))
			placementStates := make([]fwk.PlacementCycleState, len(placements))
			for i := range placements {
				assumedPlacements[i] = &fwk.PodGroupAssignments{Placement: placements[i]}
				placementStates[i] = framework.NewCycleState()
			}
			if tt.canceledContext {
				var cancel context.CancelFunc
				ctx, cancel = context.WithCancel(ctx)
				cancel()
			}

			result, status := fw.RunPlacementScorePlugins(ctx, framework.NewCycleState(), nil, assumedPlacements, placementStates)
			if status.Code() != tt.wantStatusCode {
				t.Errorf("got status code %s, want %s", status.Code(), tt.wantStatusCode)
			}
			if diff := cmp.Diff(tt.wantScore, result, cmpopts.EquateEmpty()); diff != "" {
				t.Errorf("Unexpected placement score (-want,+got):\n%s", diff)
			}
		})
	}
}

func TestPluginEvaluationTotalMetric(t *testing.T) {
	_, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	metrics.PluginEvaluationTotal.Reset()

	registry := Registry{}

	const (
		preFilterPluginName = "plugin-eval-prefilter"
		filterPluginNameA   = "plugin-eval-filter-a"
		filterPluginNameB   = "plugin-eval-filter-b"
		preScorePluginName  = "plugin-eval-prescore"
		scorePluginName     = "plugin-eval-score"
		profileName2        = "test-profile-2"
	)

	preFilterPl := &TestPlugin{name: preFilterPluginName, inj: injectedResult{PreFilterStatus: int(fwk.Success)}}
	if err := registry.Register(preFilterPluginName, func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
		return preFilterPl, nil
	}); err != nil {
		t.Fatalf("failed to register prefilter plugin %q: %v", preFilterPluginName, err)
	}

	filterPlA := &TestPlugin{name: filterPluginNameA, inj: injectedResult{FilterStatus: int(fwk.Success)}}
	if err := registry.Register(filterPluginNameA, func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
		return filterPlA, nil
	}); err != nil {
		t.Fatalf("failed to register filter plugin %q: %v", filterPluginNameA, err)
	}

	filterPlB := &TestPlugin{name: filterPluginNameB, inj: injectedResult{FilterStatus: int(fwk.Success)}}
	if err := registry.Register(filterPluginNameB, func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
		return filterPlB, nil
	}); err != nil {
		t.Fatalf("failed to register filter plugin %q: %v", filterPluginNameB, err)
	}

	preScorePl := &TestPlugin{name: preScorePluginName, inj: injectedResult{PreScoreStatus: int(fwk.Success)}}
	if err := registry.Register(preScorePluginName, func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
		return preScorePl, nil
	}); err != nil {
		t.Fatalf("failed to register prescore plugin %q: %v", preScorePluginName, err)
	}

	scorePl := &TestPlugin{name: scorePluginName, inj: injectedResult{}}
	if err := registry.Register(scorePluginName, func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
		return scorePl, nil
	}); err != nil {
		t.Fatalf("failed to register score plugin %q: %v", scorePluginName, err)
	}

	// Profile 1: exercise PreFilter, Filter, PreScore and Score extension points.
	cfgPls1 := &config.Plugins{}
	cfgPls1.PreFilter.Enabled = append(cfgPls1.PreFilter.Enabled, config.Plugin{Name: preFilterPluginName})
	cfgPls1.Filter.Enabled = append(cfgPls1.Filter.Enabled, config.Plugin{Name: filterPluginNameA})
	cfgPls1.PreScore.Enabled = append(cfgPls1.PreScore.Enabled, config.Plugin{Name: preScorePluginName})
	cfgPls1.Score.Enabled = append(cfgPls1.Score.Enabled, config.Plugin{Name: scorePluginName})
	profile1 := config.KubeSchedulerProfile{
		SchedulerName: testProfileName,
		Plugins:       cfgPls1,
	}

	f1, err := newFrameworkWithQueueSortAndBind(ctx, registry, profile1, WithSnapshotSharedLister(cache.NewEmptySnapshot()))
	if err != nil {
		t.Fatalf("failed to create framework (profile=%q): %v", testProfileName, err)
	}
	defer func() { _ = f1.Close() }()

	state1 := framework.NewCycleState()
	if _, st, _ := f1.RunPreFilterPlugins(ctx, state1, pod); st != nil && !st.IsSuccess() {
		t.Fatalf("RunPreFilterPlugins returned unexpected status: %v", st)
	}
	if st := f1.RunFilterPlugins(ctx, state1, pod, nil); st != nil && !st.IsSuccess() {
		t.Fatalf("RunFilterPlugins returned unexpected status: %v", st)
	}
	if st := f1.RunPreScorePlugins(ctx, state1, pod, nil); st != nil && !st.IsSuccess() {
		t.Fatalf("RunPreScorePlugins returned unexpected status: %v", st)
	}
	if _, st := f1.RunScorePlugins(ctx, state1, pod, BuildNodeInfos(nodes)); st != nil && !st.IsSuccess() {
		t.Fatalf("RunScorePlugins returned unexpected status: %v", st)
	}

	// Profile 2: exercise a different plugin and profile label on Filter.
	cfgPls2 := &config.Plugins{}
	cfgPls2.Filter.Enabled = append(cfgPls2.Filter.Enabled, config.Plugin{Name: filterPluginNameB})
	profile2 := config.KubeSchedulerProfile{
		SchedulerName: profileName2,
		Plugins:       cfgPls2,
	}

	f2, err := newFrameworkWithQueueSortAndBind(ctx, registry, profile2, WithSnapshotSharedLister(cache.NewEmptySnapshot()))
	if err != nil {
		t.Fatalf("failed to create framework (profile=%q): %v", profileName2, err)
	}
	defer func() { _ = f2.Close() }()

	state2 := framework.NewCycleState()
	if st := f2.RunFilterPlugins(ctx, state2, pod, nil); st != nil && !st.IsSuccess() {
		t.Fatalf("RunFilterPlugins returned unexpected status: %v", st)
	}

	want := `# HELP scheduler_plugin_evaluation_total Number of attempts to schedule pods by each plugin and the extension point (available only in PreFilter, Filter, PreScore, and Score), by scheduler profile.
# TYPE scheduler_plugin_evaluation_total counter
scheduler_plugin_evaluation_total{extension_point="Filter",plugin="plugin-eval-filter-a",profile="test-profile"} 1
scheduler_plugin_evaluation_total{extension_point="Filter",plugin="plugin-eval-filter-b",profile="test-profile-2"} 1
scheduler_plugin_evaluation_total{extension_point="PreFilter",plugin="plugin-eval-prefilter",profile="test-profile"} 1
scheduler_plugin_evaluation_total{extension_point="PreScore",plugin="plugin-eval-prescore",profile="test-profile"} 1
scheduler_plugin_evaluation_total{extension_point="Score",plugin="plugin-eval-score",profile="test-profile"} 1
`
	if err := testutil.GatherAndCompare(metrics.GetGather(), strings.NewReader(want), metrics.PluginEvaluationTotal.Name); err != nil {
		t.Fatalf("unexpected plugin_evaluation_total metric output:\n%v", err)
	}
}

func newQueuedPodGroupInfoForTest(ns, name string) *framework.QueuedPodGroupInfo {
	return &framework.QueuedPodGroupInfo{
		PodGroupInfo: &framework.PodGroupInfo{
			GenericPodGroup: fwk.NewGenericPodGroup(&schedulingv1beta1.PodGroup{
				ObjectMeta: metav1.ObjectMeta{
					Namespace: ns,
					Name:      name,
				},
			}),
		},
	}
}

type relevanceTestPlugin struct {
	*TestPlugin
	relevant bool
}

var _ fwk.RelevancePlugin = &relevanceTestPlugin{}

func (p *relevanceTestPlugin) IsRelevantForPodResize() bool {
	return p.relevant
}

func TestResizePlugins(t *testing.T) {
	regularPod := st.MakePod().Name("regular").UID("regular").Obj()
	deferredResizePod := st.MakePod().Name("deferred").UID("deferred").Node("node").
		Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj()
	// Both irrelevant plugins reject every node, so a filter run that doesn't skip them fails.
	rejectAll := injectedResult{FilterStatus: int(fwk.Unschedulable)}
	notImplementing := &TestPlugin{name: "not-implementing", inj: rejectAll}
	optedOut := &relevanceTestPlugin{TestPlugin: &TestPlugin{name: "opted-out", inj: rejectAll}, relevant: false}
	relevant := &relevanceTestPlugin{TestPlugin: &TestPlugin{name: "relevant"}, relevant: true}
	allPlugins := []fwk.Plugin{notImplementing, optedOut, relevant}
	allNames := []string{notImplementing.Name(), optedOut.Name(), relevant.Name()}

	tests := []struct {
		name              string
		enableFeatureGate bool
		pod               *v1.Pod
		wantPlugins       []string
	}{
		{
			name:        "feature gate disabled, deferred resize pod: all plugins run",
			pod:         deferredResizePod,
			wantPlugins: allNames,
		},
		{
			name:              "regular pod: all plugins run",
			enableFeatureGate: true,
			pod:               regularPod,
			wantPlugins:       allNames,
		},
		{
			name:              "deferred resize pod: only relevant plugins run",
			enableFeatureGate: true,
			pod:               deferredResizePod,
			wantPlugins:       []string{relevant.Name()},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodVerticalScalingSchedulerPreemption, tt.enableFeatureGate)
			_, ctx := ktesting.NewTestContext(t)

			f := &frameworkImpl{
				snapshotSharedLister: cache.NewEmptySnapshot(),
				pluginsMap:           map[string]fwk.Plugin{},
				enableInPlacePodVerticalScalingSchedulerPreemption: tt.enableFeatureGate,
			}
			for _, pl := range allPlugins {
				f.pluginsMap[pl.Name()] = pl
				f.preFilterPlugins = append(f.preFilterPlugins, pl.(fwk.PreFilterPlugin))
				f.filterPlugins = append(f.filterPlugins, pl.(fwk.FilterPlugin))
				f.postFilterPlugins = append(f.postFilterPlugins, pl.(fwk.PostFilterPlugin))
				f.preScorePlugins = append(f.preScorePlugins, pl.(fwk.PreScorePlugin))
				f.scorePlugins = append(f.scorePlugins, pl.(fwk.ScorePlugin))
				f.reservePlugins = append(f.reservePlugins, pl.(fwk.ReservePlugin))
				f.permitPlugins = append(f.permitPlugins, pl.(fwk.PermitPlugin))
				f.preBindPlugins = append(f.preBindPlugins, pl.(fwk.PreBindPlugin))
				f.bindPlugins = append(f.bindPlugins, pl.(fwk.BindPlugin))
				f.postBindPlugins = append(f.postBindPlugins, pl.(fwk.PostBindPlugin))
			}
			f.setResizePlugins()

			for extensionPoint, got := range map[string][]string{
				"PreFilter":  pluginNames(pluginsForPod(f, tt.pod, f.preFilterPlugins, f.resizePreFilterPlugins)),
				"Filter":     pluginNames(pluginsForPod(f, tt.pod, f.filterPlugins, f.resizeFilterPlugins)),
				"PostFilter": pluginNames(pluginsForPod(f, tt.pod, f.postFilterPlugins, f.resizePostFilterPlugins)),
				"PreScore":   pluginNames(pluginsForPod(f, tt.pod, f.preScorePlugins, f.resizePreScorePlugins)),
				"Score":      pluginNames(pluginsForPod(f, tt.pod, f.scorePlugins, f.resizeScorePlugins)),
				"Reserve":    pluginNames(pluginsForPod(f, tt.pod, f.reservePlugins, f.resizeReservePlugins)),
				"Permit":     pluginNames(pluginsForPod(f, tt.pod, f.permitPlugins, f.resizePermitPlugins)),
				"PreBind":    pluginNames(pluginsForPod(f, tt.pod, f.preBindPlugins, f.resizePreBindPlugins)),
				"Bind":       pluginNames(pluginsForPod(f, tt.pod, f.bindPlugins, f.resizeBindPlugins)),
				"PostBind":   pluginNames(pluginsForPod(f, tt.pod, f.postBindPlugins, f.resizePostBindPlugins)),
			} {
				if diff := cmp.Diff(tt.wantPlugins, got); diff != "" {
					t.Errorf("Unexpected %s plugins (-want,+got):\n%s", extensionPoint, diff)
				}
			}

			state := framework.NewCycleState()
			if _, status, _ := f.RunPreFilterPlugins(ctx, state, tt.pod); !status.IsSuccess() {
				t.Fatalf("RunPreFilterPlugins failed: %v", status)
			}
			if skipped := state.GetSkipFilterPlugins(); len(skipped) != 0 {
				t.Errorf("Expected SkipFilterPlugins to be empty, got %v", skipped)
			}
			nodeInfo := framework.NewNodeInfo()
			nodeInfo.SetNode(st.MakeNode().Name(nodeName).Obj())
			status := f.RunFilterPlugins(ctx, state, tt.pod, nodeInfo)
			if wantRejected := len(tt.wantPlugins) == len(allNames); status.IsRejected() != wantRejected {
				t.Errorf("RunFilterPlugins status = %v, want rejected = %v", status, wantRejected)
			}
		})
	}
}

func pluginNames[T fwk.Plugin](plugins []T) []string {
	var names []string
	for _, pl := range plugins {
		names = append(names, pl.Name())
	}
	return names
}

func TestNewFrameworkWithMetricsRecorderNoLeak(t *testing.T) {
	ignore := goleak.IgnoreCurrent()

	_, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	customRecorder := &metrics.MetricAsyncRecorder{}
	f, err := NewFramework(ctx, Registry{}, nil, WithMetricsRecorder(customRecorder))
	if err != nil {
		t.Fatalf("NewFramework failed: %v", err)
	}
	defer func() {
		if err := f.Close(); err != nil {
			t.Errorf("framework Close failed: %v", err)
		}
	}()

	if got := f.(*frameworkImpl).metricsRecorder; got != customRecorder {
		t.Fatalf("metricsRecorder = %p, want custom recorder %p", got, customRecorder)
	}

	// Verify before canceling ctx that no default MetricAsyncRecorder goroutine was spawned.
	goleak.VerifyNone(t, ignore)
}

func TestNewFrameworkDefaultMetricsRecorder(t *testing.T) {
	ignore := goleak.IgnoreCurrent()

	_, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)

	f, err := NewFramework(ctx, Registry{}, nil)
	if err != nil {
		cancel()
		t.Fatalf("NewFramework failed: %v", err)
	}
	defer func() {
		if err := f.Close(); err != nil {
			t.Errorf("framework Close failed: %v", err)
		}
	}()

	if f.(*frameworkImpl).metricsRecorder == nil {
		cancel()
		t.Fatal("expected default metricsRecorder to be initialized, got nil")
	}

	cancel()
	WaitForShutdown(f)
	goleak.VerifyNone(t, ignore)
}

// closableTestPlugin is a minimal QueueSort plugin implementing io.Closer so
// tests can observe whether NewFramework closes already-initialized plugins on
// initialization failure.
type closableTestPlugin struct {
	name   string
	closed bool
}

func (p *closableTestPlugin) Name() string { return p.name }

func (p *closableTestPlugin) Less(fwk.QueuedEntityInfo, fwk.QueuedEntityInfo) bool { return false }

func (p *closableTestPlugin) Close() error {
	p.closed = true
	return nil
}

// TestNewFrameworkClosesPluginsOnFactoryError registers two plugins where the
// first factory call succeeds with a closable plugin and the second fails, then
// verifies NewFramework closes the already-initialized plugin before returning.
func TestNewFrameworkClosesPluginsOnFactoryError(t *testing.T) {
	_, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	// Map iteration order over Registry is randomized; succeed on the first
	// factory call and fail on the second so one closable plugin is always
	// initialized before the error occurs.
	errFactory := errors.New("factory boom")
	var created []*closableTestPlugin
	factory := func(name string) PluginFactory {
		return func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
			if len(created) == 0 {
				pl := &closableTestPlugin{name: name}
				created = append(created, pl)
				return pl, nil
			}
			return nil, errFactory
		}
	}
	r := Registry{
		"PluginA": factory("PluginA"),
		"PluginB": factory("PluginB"),
	}
	profile := &config.KubeSchedulerProfile{
		SchedulerName: "test-profile",
		Plugins: &config.Plugins{
			QueueSort: config.PluginSet{Enabled: []config.Plugin{{Name: "PluginA"}}},
			Bind:      config.PluginSet{Enabled: []config.Plugin{{Name: "PluginB"}}},
		},
	}

	f, err := NewFramework(ctx, r, profile)
	if !errors.Is(err, errFactory) {
		t.Fatalf("NewFramework() error = %v, want %v", err, errFactory)
	}
	if f != nil {
		t.Errorf("NewFramework() returned non-nil framework on error")
	}
	if len(created) != 1 || !created[0].closed {
		t.Errorf("expected initialized plugin to be closed on later factory failure (created=%d)", len(created))
	}
}

// TestNewFrameworkClosesPluginsOnValidationError initializes a closable
// QueueSort plugin in a profile that omits any Bind plugin. After all plugin
// factories succeed, NewFramework rejects the profile because every profile
// requires at least one Bind plugin, and must close the initialized plugin.
func TestNewFrameworkClosesPluginsOnValidationError(t *testing.T) {
	_, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	closable := &closableTestPlugin{name: "ClosableQueueSort"}
	r := Registry{
		"ClosableQueueSort": func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
			return closable, nil
		},
	}
	// Profile intentionally omits Bind plugins so all plugin factories succeed
	// and NewFramework fails during post-factory extension-point validation.
	profile := &config.KubeSchedulerProfile{
		SchedulerName: "test-profile",
		Plugins: &config.Plugins{
			QueueSort: config.PluginSet{Enabled: []config.Plugin{{Name: "ClosableQueueSort"}}},
		},
	}

	f, err := NewFramework(ctx, r, profile)
	if err == nil {
		t.Fatalf("NewFramework() succeeded, want missing bind plugin error")
	}
	if f != nil {
		t.Errorf("NewFramework() returned non-nil framework on error")
	}
	if !closable.closed {
		t.Errorf("expected initialized plugin to be closed on validation failure")
	}
}
