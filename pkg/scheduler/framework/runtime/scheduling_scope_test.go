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

package runtime

import (
	"context"
	"testing"

	"github.com/google/go-cmp/cmp"

	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/klog/v2/ktesting"
	fwk "k8s.io/kube-scheduler/framework"
	"k8s.io/kubernetes/pkg/scheduler/apis/config"
	"k8s.io/kubernetes/pkg/scheduler/backend/cache"
	"k8s.io/kubernetes/pkg/scheduler/framework"
	st "k8s.io/kubernetes/pkg/scheduler/testing"
)

// scopeTestPlugin is a PreFilter and Filter plugin that doesn't implement ScopedPlugin.
type scopeTestPlugin struct {
	name            string
	preFilterCode   fwk.Code
	preFilterResult *fwk.PreFilterResult
	filterCode      fwk.Code
	filterCalls     int
}

var _ fwk.PreFilterPlugin = &scopeTestPlugin{}
var _ fwk.FilterPlugin = &scopeTestPlugin{}

func (pl *scopeTestPlugin) Name() string {
	return pl.name
}

func (pl *scopeTestPlugin) PreFilter(_ context.Context, _ fwk.CycleState, _ *v1.Pod, _ []fwk.NodeInfo) (*fwk.PreFilterResult, *fwk.Status) {
	return pl.preFilterResult, fwk.NewStatus(pl.preFilterCode, injectReason)
}

func (pl *scopeTestPlugin) PreFilterExtensions() fwk.PreFilterExtensions {
	return nil
}

func (pl *scopeTestPlugin) Filter(_ context.Context, _ fwk.CycleState, _ *v1.Pod, _ fwk.NodeInfo) *fwk.Status {
	pl.filterCalls++
	return fwk.NewStatus(pl.filterCode, injectFilterReason)
}

// scopedTestPlugin is a scopeTestPlugin with a static scope.
type scopedTestPlugin struct {
	scopeTestPlugin
	scope fwk.SchedulingScope
}

var _ fwk.ScopedPlugin = &scopedTestPlugin{}

func (pl *scopedTestPlugin) Scope() fwk.SchedulingScope {
	return pl.scope
}

// scopedTestPluginWithExtensions is a scopedTestPlugin with PreFilterExtensions.
type scopedTestPluginWithExtensions struct {
	scopedTestPlugin
}

func (pl *scopedTestPluginWithExtensions) PreFilterExtensions() fwk.PreFilterExtensions {
	return pl
}

func (pl *scopedTestPluginWithExtensions) AddPod(_ context.Context, _ fwk.CycleState, _ *v1.Pod, _ fwk.PodInfo, _ fwk.NodeInfo) *fwk.Status {
	return nil
}

func (pl *scopedTestPluginWithExtensions) RemovePod(_ context.Context, _ fwk.CycleState, _ *v1.Pod, _ fwk.PodInfo, _ fwk.NodeInfo) *fwk.Status {
	return nil
}

// filterReserveTestPlugin is a scopeTestPlugin that is also a Reserve plugin.
type filterReserveTestPlugin struct {
	scopeTestPlugin
}

var _ fwk.ReservePlugin = &filterReserveTestPlugin{}

func (pl *filterReserveTestPlugin) Reserve(_ context.Context, _ fwk.CycleState, _ *v1.Pod, _ string) *fwk.Status {
	return nil
}

func (pl *filterReserveTestPlugin) Unreserve(_ context.Context, _ fwk.CycleState, _ *v1.Pod, _ string) {
}

// scopedFilterReserveTestPlugin is a filterReserveTestPlugin with a static scope.
type scopedFilterReserveTestPlugin struct {
	filterReserveTestPlugin
	scope fwk.SchedulingScope
}

func (pl *scopedFilterReserveTestPlugin) Scope() fwk.SchedulingScope {
	return pl.scope
}

// filterOnlyTestPlugin is a Filter plugin without PreFilter that doesn't implement ScopedPlugin.
type filterOnlyTestPlugin struct {
	name        string
	filterCode  fwk.Code
	filterCalls int
}

func (pl *filterOnlyTestPlugin) Name() string {
	return pl.name
}

func (pl *filterOnlyTestPlugin) Filter(_ context.Context, _ fwk.CycleState, _ *v1.Pod, _ fwk.NodeInfo) *fwk.Status {
	pl.filterCalls++
	return fwk.NewStatus(pl.filterCode, injectFilterReason)
}

// scopedFilterOnlyTestPlugin is a filterOnlyTestPlugin with a static scope.
type scopedFilterOnlyTestPlugin struct {
	filterOnlyTestPlugin
	scope fwk.SchedulingScope
}

func (pl *scopedFilterOnlyTestPlugin) Scope() fwk.SchedulingScope {
	return pl.scope
}

// reserveOnlyTestPlugin is a Reserve plugin that doesn't implement ScopedPlugin.
type reserveOnlyTestPlugin struct {
	name string
}

func (pl *reserveOnlyTestPlugin) Name() string {
	return pl.name
}

func (pl *reserveOnlyTestPlugin) Reserve(_ context.Context, _ fwk.CycleState, _ *v1.Pod, _ string) *fwk.Status {
	return nil
}

func (pl *reserveOnlyTestPlugin) Unreserve(_ context.Context, _ fwk.CycleState, _ *v1.Pod, _ string) {
}

// scopedReserveOnlyTestPlugin is a reserveOnlyTestPlugin with a static scope.
type scopedReserveOnlyTestPlugin struct {
	reserveOnlyTestPlugin
	scope fwk.SchedulingScope
}

func (pl *scopedReserveOnlyTestPlugin) Scope() fwk.SchedulingScope {
	return pl.scope
}

// newScopeTestFramework creates a framework with the given plugins, enabling each plugin at
// every extension point it implements among PreFilter, Filter and Reserve, in the given order.
func newScopeTestFramework(ctx context.Context, t *testing.T, plugins ...fwk.Plugin) framework.Framework {
	t.Helper()
	r := make(Registry)
	cfgPlugins := &config.Plugins{}
	for _, pl := range plugins {
		if err := r.Register(pl.Name(), func(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
			return pl, nil
		}); err != nil {
			t.Fatalf("Failed to register plugin %q: %v", pl.Name(), err)
		}
		if _, ok := pl.(fwk.PreFilterPlugin); ok {
			cfgPlugins.PreFilter.Enabled = append(cfgPlugins.PreFilter.Enabled, config.Plugin{Name: pl.Name()})
		}
		if _, ok := pl.(fwk.FilterPlugin); ok {
			cfgPlugins.Filter.Enabled = append(cfgPlugins.Filter.Enabled, config.Plugin{Name: pl.Name()})
		}
		if _, ok := pl.(fwk.ReservePlugin); ok {
			cfgPlugins.Reserve.Enabled = append(cfgPlugins.Reserve.Enabled, config.Plugin{Name: pl.Name()})
		}
	}
	f, err := newFrameworkWithQueueSortAndBind(ctx, r, config.KubeSchedulerProfile{Plugins: cfgPlugins}, WithSnapshotSharedLister(cache.NewEmptySnapshot()))
	if err != nil {
		t.Fatalf("Failed to create framework: %v", err)
	}
	t.Cleanup(func() {
		_ = f.Close()
	})
	return f
}

func TestRunPreFilterPluginsSchedulingScope(t *testing.T) {
	nodeLocal := fwk.NodeLocalScope()
	zone := fwk.TopologyScope("zone")
	rack := fwk.TopologyScope("rack")
	global := fwk.SchedulingScope{}

	tests := []struct {
		name     string
		plugins  []fwk.Plugin
		wantCode fwk.Code
		want     fwk.SchedulingScope
	}{
		{
			name: "all active Filter and Reserve plugins are node-local",
			plugins: []fwk.Plugin{
				&scopedTestPlugin{scopeTestPlugin: scopeTestPlugin{name: "fit"}, scope: nodeLocal},
				&scopedTestPlugin{scopeTestPlugin: scopeTestPlugin{name: "ports"}, scope: nodeLocal},
				&scopedReserveOnlyTestPlugin{reserveOnlyTestPlugin: reserveOnlyTestPlugin{name: "reserve"}, scope: nodeLocal},
			},
			want: nodeLocal,
		},
		{
			name: "global plugin that returned Skip from PreFilter is ignored",
			plugins: []fwk.Plugin{
				&scopeTestPlugin{name: "skipped", preFilterCode: fwk.Skip},
				&scopedTestPlugin{scopeTestPlugin: scopeTestPlugin{name: "fit"}, scope: nodeLocal},
			},
			want: nodeLocal,
		},
		{
			name: "active Filter plugin that doesn't implement ScopedPlugin is global",
			plugins: []fwk.Plugin{
				&scopedTestPlugin{scopeTestPlugin: scopeTestPlugin{name: "fit"}, scope: nodeLocal},
				&scopeTestPlugin{name: "out-of-tree"},
			},
			want: global,
		},
		{
			name: "node-local Filter plugin without PreFilter",
			plugins: []fwk.Plugin{
				&scopedFilterOnlyTestPlugin{filterOnlyTestPlugin: filterOnlyTestPlugin{name: "taints"}, scope: nodeLocal},
			},
			want: nodeLocal,
		},
		{
			name: "Filter plugin without PreFilter that doesn't implement ScopedPlugin is global",
			plugins: []fwk.Plugin{
				&filterOnlyTestPlugin{name: "out-of-tree"},
			},
			want: global,
		},
		{
			name: "Reserve plugin that doesn't implement ScopedPlugin is global",
			plugins: []fwk.Plugin{
				&scopedTestPlugin{scopeTestPlugin: scopeTestPlugin{name: "fit"}, scope: nodeLocal},
				&reserveOnlyTestPlugin{name: "out-of-tree-reserve"},
			},
			want: global,
		},
		{
			name: "Filter and Reserve plugin that returned Skip from PreFilter is ignored",
			plugins: []fwk.Plugin{
				&filterReserveTestPlugin{scopeTestPlugin: scopeTestPlugin{name: "volumes", preFilterCode: fwk.Skip}},
				&scopedTestPlugin{scopeTestPlugin: scopeTestPlugin{name: "fit"}, scope: nodeLocal},
			},
			want: nodeLocal,
		},
		{
			name: "scope reported in PreFilterResult overrides the global default",
			plugins: []fwk.Plugin{
				&scopeTestPlugin{name: "dynamic", preFilterResult: &fwk.PreFilterResult{Scope: &nodeLocal}},
			},
			want: nodeLocal,
		},
		{
			name: "scope reported in PreFilterResult overrides the static scope",
			plugins: []fwk.Plugin{
				&scopedTestPlugin{scopeTestPlugin: scopeTestPlugin{name: "dynamic", preFilterResult: &fwk.PreFilterResult{Scope: &zone}}, scope: nodeLocal},
				&scopedTestPlugin{scopeTestPlugin: scopeTestPlugin{name: "fit"}, scope: nodeLocal},
			},
			want: zone,
		},
		{
			name: "topology keys of plugins are merged",
			plugins: []fwk.Plugin{
				&scopeTestPlugin{name: "zone-plugin", preFilterResult: &fwk.PreFilterResult{Scope: &zone}},
				&scopedTestPlugin{scopeTestPlugin: scopeTestPlugin{name: "fit"}, scope: nodeLocal},
				&scopeTestPlugin{name: "rack-plugin", preFilterResult: &fwk.PreFilterResult{Scope: &rack}},
			},
			want: fwk.TopologyScope("zone", "rack"),
		},
		{
			name: "UnschedulableAndUnresolvable from PreFilter leaves the scope global",
			plugins: []fwk.Plugin{
				&scopedTestPlugin{scopeTestPlugin: scopeTestPlugin{name: "fit", preFilterCode: fwk.UnschedulableAndUnresolvable}, scope: nodeLocal},
			},
			wantCode: fwk.UnschedulableAndUnresolvable,
			want:     global,
		},
		{
			name: "Unschedulable from PreFilter leaves the scope global",
			plugins: []fwk.Plugin{
				&scopedTestPlugin{scopeTestPlugin: scopeTestPlugin{name: "fit", preFilterCode: fwk.Unschedulable}, scope: nodeLocal},
			},
			wantCode: fwk.Unschedulable,
			want:     global,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			f := newScopeTestFramework(ctx, t, tt.plugins...)
			state := framework.NewCycleState()
			_, status, _ := f.RunPreFilterPlugins(ctx, state, st.MakePod().Name("p").Obj())
			if status.Code() != tt.wantCode {
				t.Fatalf("RunPreFilterPlugins status = %v, want code %v", status, tt.wantCode)
			}
			if diff := cmp.Diff(tt.want, state.GetSchedulingScope()); diff != "" {
				t.Errorf("Unexpected scheduling scope (-want, +got):\n%s", diff)
			}
		})
	}
}

func TestRunNodeLocalProbeFilterPlugins(t *testing.T) {
	nodeLocal := fwk.NodeLocalScope()
	newPlugins := func(probeSkipCode fwk.Code) (probe *scopedTestPlugin, probeFilterOnly *scopedFilterOnlyTestPlugin, others []*scopeTestPlugin, plugins []fwk.Plugin) {
		probe = &scopedTestPlugin{scopeTestPlugin: scopeTestPlugin{name: "probe", preFilterCode: probeSkipCode, filterCode: fwk.Unschedulable}, scope: nodeLocal}
		probeFilterOnly = &scopedFilterOnlyTestPlugin{filterOnlyTestPlugin: filterOnlyTestPlugin{name: "probe-filter-only"}, scope: nodeLocal}
		withExtensions := &scopedTestPluginWithExtensions{scopedTestPlugin: scopedTestPlugin{scopeTestPlugin: scopeTestPlugin{name: "with-extensions", filterCode: fwk.Unschedulable}, scope: nodeLocal}}
		withReserve := &scopedFilterReserveTestPlugin{filterReserveTestPlugin: filterReserveTestPlugin{scopeTestPlugin: scopeTestPlugin{name: "with-reserve", filterCode: fwk.Unschedulable}}, scope: nodeLocal}
		unscoped := &scopeTestPlugin{name: "unscoped", filterCode: fwk.Unschedulable}
		topology := &scopedTestPlugin{scopeTestPlugin: scopeTestPlugin{name: "topology", filterCode: fwk.Unschedulable}, scope: fwk.TopologyScope("zone")}
		others = []*scopeTestPlugin{&withExtensions.scopeTestPlugin, &withReserve.scopeTestPlugin, unscoped, &topology.scopeTestPlugin}
		plugins = []fwk.Plugin{withExtensions, probe, withReserve, unscoped, topology, probeFilterOnly}
		return probe, probeFilterOnly, others, plugins
	}

	tests := []struct {
		name               string
		probePreFilterCode fwk.Code
		wantStatus         *fwk.Status
		wantProbeCalls     int
	}{
		{
			name:           "rejection by a probe plugin",
			wantStatus:     fwk.NewStatus(fwk.Unschedulable, injectFilterReason).WithPlugin("probe"),
			wantProbeCalls: 1,
		},
		{
			name:               "probe plugin that returned Skip from PreFilter is not run",
			probePreFilterCode: fwk.Skip,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			probe, probeFilterOnly, others, plugins := newPlugins(tt.probePreFilterCode)
			f := newScopeTestFramework(ctx, t, plugins...)

			if diff := cmp.Diff([]string{"probe", "probe-filter-only"}, pluginNames(f.(*frameworkImpl).nodeLocalProbeFilterPlugins)); diff != "" {
				t.Errorf("Unexpected probe plugins (-want, +got):\n%s", diff)
			}

			pod := st.MakePod().Name("p").Obj()
			state := framework.NewCycleState()
			if _, status, _ := f.RunPreFilterPlugins(ctx, state, pod); !status.IsSuccess() {
				t.Fatalf("RunPreFilterPlugins failed: %v", status)
			}
			nodeInfo := framework.NewNodeInfo()
			nodeInfo.SetNode(st.MakeNode().Name(nodeName).Obj())
			status := f.RunNodeLocalProbeFilterPlugins(ctx, state, pod, nodeInfo)
			if diff := cmp.Diff(tt.wantStatus, status, statusCmpOpts...); diff != "" {
				t.Errorf("Unexpected status (-want, +got):\n%s", diff)
			}
			if probe.filterCalls != tt.wantProbeCalls {
				t.Errorf("Probe plugin Filter called %d times, want %d", probe.filterCalls, tt.wantProbeCalls)
			}
			// The filter-only probe plugin runs after the rejecting one.
			if wantCalls := 1 - tt.wantProbeCalls; probeFilterOnly.filterCalls != wantCalls {
				t.Errorf("Filter-only probe plugin Filter called %d times, want %d", probeFilterOnly.filterCalls, wantCalls)
			}
			for _, pl := range others {
				if pl.filterCalls != 0 {
					t.Errorf("Filter of plugin %q that isn't a probe plugin called %d times", pl.Name(), pl.filterCalls)
				}
			}
		})
	}
}
