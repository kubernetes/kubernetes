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
	"fmt"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"

	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/apiserver/pkg/util/feature"
	"k8s.io/client-go/informers"
	clientsetfake "k8s.io/client-go/kubernetes/fake"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	"k8s.io/klog/v2"
	"k8s.io/klog/v2/ktesting"
	fwk "k8s.io/kube-scheduler/framework"
	"k8s.io/kubernetes/pkg/features"
	schedulerapi "k8s.io/kubernetes/pkg/scheduler/apis/config"
	internalcache "k8s.io/kubernetes/pkg/scheduler/backend/cache"
	internalqueue "k8s.io/kubernetes/pkg/scheduler/backend/queue"
	"k8s.io/kubernetes/pkg/scheduler/framework"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/defaultbinder"
	plfeature "k8s.io/kubernetes/pkg/scheduler/framework/plugins/feature"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/names"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/noderesources"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/queuesort"
	frameworkruntime "k8s.io/kubernetes/pkg/scheduler/framework/runtime"
	"k8s.io/kubernetes/pkg/scheduler/profile"
	st "k8s.io/kubernetes/pkg/scheduler/testing"
	tf "k8s.io/kubernetes/pkg/scheduler/testing/framework"
	"k8s.io/utils/ptr"
)

// assumeReserveFixture wires up the pieces every assume/reserve test needs: a cache
// and snapshot holding one node, a framework whose Filter and Reserve verdicts the
// test controls, and the algorithm under test.
type assumeReserveFixture struct {
	algorithm *SchedulingAlgorithm
	fwk       framework.Framework
	queue     internalqueue.SchedulingQueue
}

func newAssumeReserveFixture(t *testing.T, ctx context.Context, node *v1.Node,
	plugin *assumeReserveTestPlugin, pods ...*v1.Pod) *assumeReserveFixture {
	t.Helper()
	return newAssumeReserveFixtureWithNominations(t, ctx, node, plugin, nil, pods...)
}

// newAssumeReserveFixtureWithNominations additionally enables
// nominationExtensions, if not nil, and reports nomination changes to it
// like the scheduler does.
func newAssumeReserveFixtureWithNominations(t *testing.T, ctx context.Context, node *v1.Node,
	plugin *assumeReserveTestPlugin, nominationExtensions *tf.FakeNominationExtensionsPlugin, pods ...*v1.Pod) *assumeReserveFixture {
	t.Helper()

	logger := klog.FromContext(ctx)

	objects := []runtime.Object{node}
	queued := make([]runtime.Object, 0, len(pods))
	for _, p := range pods {
		objects = append(objects, p)
		queued = append(queued, p)
	}
	client := clientsetfake.NewClientset(objects...)
	informerFactory := informers.NewSharedInformerFactory(client, 0)
	cache := internalcache.New(ctx, nil, true, false)
	cache.AddNode(logger, node)
	snapshot := internalcache.NewEmptySnapshot()
	// Filled in once the framework exists.
	profiles := profile.Map{}
	queue := internalqueue.NewTestQueueWithObjects(ctx, nil, queued, internalqueue.WithNominationChangeHandler(newNominationChangeHandler(profiles)))

	registry := frameworkruntime.Registry{
		queuesort.Name:     queuesort.New,
		defaultbinder.Name: defaultbinder.New,
		"AssumeReserveTestPlugin": func(ctx context.Context, obj runtime.Object, handle fwk.Handle) (fwk.Plugin, error) {
			return plugin, nil
		},
	}
	profileCfg := schedulerapi.KubeSchedulerProfile{
		SchedulerName: "default-scheduler",
		Plugins: &schedulerapi.Plugins{
			QueueSort: schedulerapi.PluginSet{Enabled: []schedulerapi.Plugin{{Name: queuesort.Name}}},
			Filter:    schedulerapi.PluginSet{Enabled: []schedulerapi.Plugin{{Name: "AssumeReserveTestPlugin"}}},
			Reserve:   schedulerapi.PluginSet{Enabled: []schedulerapi.Plugin{{Name: "AssumeReserveTestPlugin"}}},
			Permit:    schedulerapi.PluginSet{Enabled: []schedulerapi.Plugin{{Name: "AssumeReserveTestPlugin"}}},
			Bind:      schedulerapi.PluginSet{Enabled: []schedulerapi.Plugin{{Name: defaultbinder.Name}}},
		},
	}
	if nominationExtensions != nil {
		registry[nominationExtensions.Name()] = tf.NewFakeNominationExtensionsPlugin(nominationExtensions)
		profileCfg.Plugins.PreFilter = schedulerapi.PluginSet{Enabled: []schedulerapi.Plugin{{Name: nominationExtensions.Name()}}}
	}

	schedFwk, err := frameworkruntime.NewFramework(ctx, registry, &profileCfg,
		frameworkruntime.WithInformerFactory(informerFactory),
		frameworkruntime.WithSnapshotSharedLister(snapshot),
		frameworkruntime.WithPodNominator(queue),
		frameworkruntime.WithWaitingPods(frameworkruntime.NewWaitingPodsMap()),
	)
	if err != nil {
		t.Fatalf("Failed to create framework: %v", err)
	}
	profiles[profileCfg.SchedulerName] = schedFwk
	if err := cache.UpdateSnapshot(logger, snapshot); err != nil {
		t.Fatalf("Failed to update snapshot: %v", err)
	}

	algorithm, _ := NewSchedulingAlgorithm(snapshot, cache)

	return &assumeReserveFixture{
		algorithm: algorithm,
		fwk:       schedFwk,
		queue:     queue,
	}
}

// TestAssumeAndReserveInCache covers the ordinary scheduling cycle, where the
// placement is recorded in the scheduler cache and survives the next snapshot refresh.
func TestAssumeAndReserveInCache(t *testing.T) {
	node1 := st.MakeNode().Name("node1").Obj()
	pod1 := st.MakePod().Name("pod1").Namespace("default").UID("pod1").Obj()

	tests := []struct {
		name               string
		reserveStatus      *fwk.Status
		wantStatusCode     fwk.Code
		wantAssumedInCache bool
	}{
		{
			name:               "success: pod fits on node and is assumed in the cache",
			wantStatusCode:     fwk.Success,
			wantAssumedInCache: true,
		},
		{
			name:               "reserve failure: assumption is rolled back",
			reserveStatus:      fwk.NewStatus(fwk.Error, "reserve fake failure"),
			wantStatusCode:     fwk.Error,
			wantAssumedInCache: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)

			plugin := &assumeReserveTestPlugin{
				fakePodGroupPlugin: &fakePodGroupPlugin{
					filterStatus: map[string]*fwk.Status{pod1.Name: fwk.NewStatus(fwk.Success)},
				},
				reserveStatus: tt.reserveStatus,
			}
			f := newAssumeReserveFixture(t, ctx, node1, plugin, pod1)

			podInfo, err := framework.NewPodInfo(pod1)
			if err != nil {
				t.Fatalf("Failed to create PodInfo: %v", err)
			}
			queuedPodInfo := &framework.QueuedPodInfo{PodInfo: podInfo}

			state := framework.NewCycleState()
			scheduleResult, err := f.algorithm.SchedulePod(ctx, f.fwk, state, queuedPodInfo)
			if err != nil {
				t.Fatalf("schedulePod failed: %v", err)
			}
			if scheduleResult.SuggestedHost != node1.Name {
				t.Fatalf("SuggestedHost = %q, want %q", scheduleResult.SuggestedHost, node1.Name)
			}

			assumedPodInfo, status := f.algorithm.AssumeAndReserveInCache(ctx, state, f.fwk, queuedPodInfo, scheduleResult)
			if status.Code() != tt.wantStatusCode {
				t.Errorf("status.Code() = %v, want %v", status.Code(), tt.wantStatusCode)
			}

			if tt.wantStatusCode == fwk.Success {
				if assumedPodInfo.Pod.Spec.NodeName != scheduleResult.SuggestedHost {
					t.Errorf("assumedPodInfo.Pod.Spec.NodeName = %q, want %q", assumedPodInfo.Pod.Spec.NodeName, scheduleResult.SuggestedHost)
				}
				// The queued pod belongs to the caller: assume must work on a copy.
				if pod1.Spec.NodeName != "" {
					t.Errorf("input pod Spec.NodeName mutated = %q, want empty", pod1.Spec.NodeName)
				}
				if assumedPodInfo.Pod == pod1 {
					t.Error("expected assumedPodInfo.Pod to be a deep copy of the input pod, got the same pointer")
				}
			}

			isAssumed, err := f.algorithm.cache.IsAssumedPod(pod1)
			if err != nil {
				t.Fatalf("cache.IsAssumedPod() error: %v", err)
			}
			if isAssumed != tt.wantAssumedInCache {
				t.Errorf("cache.IsAssumedPod() = %v, want %v", isAssumed, tt.wantAssumedInCache)
			}
			// A cache assumption is not visible in the snapshot until it is refreshed.
			if isPodInSnapshot(f.algorithm.nodeInfoSnapshot, node1.Name, pod1.Name) {
				t.Error("pod assumed in the cache should not be in the snapshot yet")
			}

			if tt.wantStatusCode == fwk.Success {
				if plugin.unreserved {
					t.Error("expected Unreserve not to be called yet")
				}
				if err := f.algorithm.UnreserveAndForgetFromCache(ctx, state, f.fwk, assumedPodInfo, scheduleResult.SuggestedHost); err != nil {
					t.Errorf("UnreserveAndForgetFromCache error: %v", err)
				}
				isAssumed, err = f.algorithm.cache.IsAssumedPod(pod1)
				if err != nil {
					t.Fatalf("cache.IsAssumedPod() error after unreserve: %v", err)
				}
				if isAssumed {
					t.Error("Pod still assumed in the cache after UnreserveAndForgetFromCache")
				}
				if !plugin.unreserved {
					t.Error("Expected Unreserve to be called")
				}
			} else if !plugin.unreserved {
				t.Error("expected Unreserve to be called on reserve failure")
			}
		})
	}
}

// TestAssumeAndReserveInCacheDeferredResize covers a deferred resize, where the pod is already
// bound and counted in the cache, so there's nothing to assume, reserve, or roll back.
func TestAssumeAndReserveInCacheDeferredResize(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, feature.DefaultFeatureGate, features.InPlacePodVerticalScalingSchedulerPreemption, true)
	_, ctx := ktesting.NewTestContext(t)

	node1 := st.MakeNode().Name("node1").Obj()
	pod1 := st.MakePod().Name("pod1").Namespace("default").UID("pod1").Node(node1.Name).
		Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj()
	plugin := &assumeReserveTestPlugin{
		fakePodGroupPlugin: &fakePodGroupPlugin{},
		// Fails the assume if Reserve runs at all.
		reserveStatus: fwk.NewStatus(fwk.Error, "Reserve ran for a deferred resize"),
	}
	f := newAssumeReserveFixture(t, ctx, node1, plugin, pod1)
	if err := f.algorithm.cache.AddPod(klog.FromContext(ctx), pod1); err != nil {
		t.Fatalf("Failed to add the bound pod to the cache: %v", err)
	}

	podInfo, err := framework.NewPodInfo(pod1)
	if err != nil {
		t.Fatalf("Failed to create PodInfo: %v", err)
	}
	queuedPodInfo := &framework.QueuedPodInfo{PodInfo: podInfo}
	state := framework.NewCycleState()

	assumedPodInfo, status := f.algorithm.AssumeAndReserveInCache(ctx, state, f.fwk, queuedPodInfo, ScheduleResult{SuggestedHost: node1.Name})
	if !status.IsSuccess() {
		t.Fatalf("AssumeAndReserveInCache status = %v, want success", status)
	}
	if assumedPodInfo.Pod == pod1 {
		t.Error("expected assumedPodInfo.Pod to be a deep copy of the input pod, got the same pointer")
	}
	if err := f.algorithm.UnreserveAndForgetFromCache(ctx, state, f.fwk, assumedPodInfo, node1.Name); err != nil {
		t.Errorf("UnreserveAndForgetFromCache error: %v", err)
	}
	if plugin.unreserved {
		t.Error("expected Unreserve not to be called")
	}
	if _, err := f.algorithm.cache.GetPod(pod1); err != nil {
		t.Errorf("expected the bound pod to stay in the cache: %v", err)
	}
}

// TestNominationEndsAfterPermit checks that with the DRAPreemption feature
// gate, the nomination of an assumed pod ends only after Reserve and Permit
// succeeded or Permit returned Wait, so that NominationExtensions can compare
// it with what the pod reserved. If Reserve or Permit rejects the pod, the
// nomination is kept, so that handleSchedulingFailure still finds it. Without
// the feature gate, and for a pod of a pod group, the nomination ends when the
// pod is assumed, and NominationExtensions are not called.
func TestNominationEndsAfterPermit(t *testing.T) {
	node1 := st.MakeNode().Name("node1").Obj()

	for _, tt := range []struct {
		name          string
		reserveStatus *fwk.Status
		permitStatus  *fwk.Status
		// schedulingGroup gives the pod a scheduling group. That makes it a
		// pod of a pod group if genericWorkload enables the GenericWorkload
		// feature gate.
		schedulingGroup bool
		genericWorkload bool
		// wantCalls are the NominationExtensions calls with the feature gate.
		wantCalls []string
	}{
		{
			name: "success",
			wantCalls: []string{
				"AddNomination default/pod1 node1 assigned= prepared=<nil>",
				"RemoveNomination default/pod1 node1 assigned=node1",
			},
		},
		{
			name:          "reserve failure",
			reserveStatus: fwk.NewStatus(fwk.Error, "reserve fake failure"),
			wantCalls: []string{
				"AddNomination default/pod1 node1 assigned= prepared=<nil>",
				"RemoveNomination default/pod1 node1 assigned=",
			},
		},
		{
			name:         "permit rejection",
			permitStatus: fwk.NewStatus(fwk.Unschedulable, "permit fake rejection"),
			wantCalls: []string{
				"AddNomination default/pod1 node1 assigned= prepared=<nil>",
				"RemoveNomination default/pod1 node1 assigned=",
			},
		},
		{
			name:         "permit wait",
			permitStatus: fwk.NewStatus(fwk.Wait, "permit fake wait"),
			wantCalls: []string{
				"AddNomination default/pod1 node1 assigned= prepared=<nil>",
				"RemoveNomination default/pod1 node1 assigned=node1",
			},
		},
		{
			name:            "pod group pod, success",
			schedulingGroup: true,
			genericWorkload: true,
		},
		{
			name:            "pod group pod, reserve failure",
			reserveStatus:   fwk.NewStatus(fwk.Error, "reserve fake failure"),
			schedulingGroup: true,
			genericWorkload: true,
		},
		{
			name:            "scheduling group without GenericWorkload, reserve failure",
			reserveStatus:   fwk.NewStatus(fwk.Error, "reserve fake failure"),
			schedulingGroup: true,
			wantCalls: []string{
				"AddNomination default/pod1 node1 assigned= prepared=<nil>",
				"RemoveNomination default/pod1 node1 assigned=",
			},
		},
	} {
		for _, draPreemption := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/DRAPreemption=%v", tt.name, draPreemption), func(t *testing.T) {
				featuregatetesting.SetFeatureGatesDuringTest(t, feature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
					features.DRAPreemption:   draPreemption,
					features.GenericWorkload: tt.genericWorkload,
				})
				logger, ctx := ktesting.NewTestContext(t)
				pod1 := st.MakePod().Name("pod1").Namespace("default").UID("pod1").SchedulerName("default-scheduler").Obj()
				if tt.schedulingGroup {
					pod1 = st.MakePod().Name("pod1").Namespace("default").UID("pod1").SchedulerName("default-scheduler").PodGroupName("pg").Obj()
				}
				endsAfterPermit := draPreemption && (!tt.schedulingGroup || !tt.genericWorkload)
				// Permit only runs after Reserve succeeded.
				permitRuns := tt.reserveStatus == nil
				wantSuccess := tt.reserveStatus == nil && (tt.permitStatus == nil || tt.permitStatus.IsWait())

				var f *assumeReserveFixture
				var nominatedDuringReserve, nominatedDuringPermit bool
				plugin := &assumeReserveTestPlugin{
					fakePodGroupPlugin: &fakePodGroupPlugin{
						filterStatus: map[string]*fwk.Status{pod1.Name: fwk.NewStatus(fwk.Success)},
					},
					reserveStatus: tt.reserveStatus,
					permitStatus:  tt.permitStatus,
					onReserve: func() {
						nominatedDuringReserve = len(f.fwk.NominatedPodsForNode(logger, node1.Name)) > 0
					},
					onPermit: func() {
						nominatedDuringPermit = len(f.fwk.NominatedPodsForNode(logger, node1.Name)) > 0
					},
				}
				nominationExtensions := &tf.FakeNominationExtensionsPlugin{}
				f = newAssumeReserveFixtureWithNominations(t, ctx, node1, plugin, nominationExtensions, pod1)
				podInfo, err := framework.NewPodInfo(pod1)
				if err != nil {
					t.Fatalf("Failed to create PodInfo: %v", err)
				}
				f.fwk.AddNominatedPod(logger, podInfo, &fwk.NominatingInfo{NominatedNodeName: node1.Name, NominatingMode: fwk.ModeOverride})
				queuedPodInfo := &framework.QueuedPodInfo{PodInfo: podInfo}
				state := framework.NewCycleState()
				scheduleResult, err := f.algorithm.SchedulePod(ctx, f.fwk, state, queuedPodInfo)
				if err != nil {
					t.Fatalf("SchedulePod failed: %v", err)
				}

				sched := &Scheduler{algorithm: f.algorithm, SchedulingQueue: f.queue}
				_, status := sched.prepareForBindingCycle(ctx, state, f.fwk, queuedPodInfo, framework.NewPodsToActivate(), scheduleResult)
				if status.IsSuccess() != wantSuccess {
					t.Fatalf("Unexpected status of prepareForBindingCycle: %v", status)
				}
				if tt.permitStatus.IsWait() {
					// Stop the timer of the waiting pod.
					defer f.fwk.RejectWaitingPod(pod1.UID)
				}
				if nominatedDuringReserve != endsAfterPermit {
					t.Errorf("Pod nominated during Reserve: got %v, want %v", nominatedDuringReserve, endsAfterPermit)
				}
				if want := endsAfterPermit && permitRuns; nominatedDuringPermit != want {
					t.Errorf("Pod nominated during Permit: got %v, want %v", nominatedDuringPermit, want)
				}
				if plugin.unreserved == wantSuccess {
					t.Errorf("Unreserve called: got %v, want %v", plugin.unreserved, !wantSuccess)
				}
				// After a rejection, the nomination survives Unreserve, and
				// handleSchedulingFailure clears it.
				wantNominated := endsAfterPermit && !wantSuccess
				if nominated := len(f.fwk.NominatedPodsForNode(logger, node1.Name)) > 0; nominated != wantNominated {
					t.Errorf("Pod nominated after prepareForBindingCycle: got %v, want %v", nominated, wantNominated)
				}
				if !status.IsSuccess() {
					// What handleSchedulingFailure does.
					f.fwk.AddNominatedPod(logger, podInfo, clearNominatedNode)
				}
				var wantCalls []string
				if draPreemption {
					wantCalls = tt.wantCalls
				}
				if diff := cmp.Diff(wantCalls, nominationExtensions.Calls()); diff != "" {
					t.Errorf("Unexpected NominationExtensions calls (-want,+got):\n%s", diff)
				}
			})
		}
	}
}

// TestAssumeAndReserveInSnapshot covers the pod group scheduling cycle, where the
// placement is only tentative: it goes into the snapshot rather than the cache, and
// the returned revert function has to undo every part of it. That removes and
// restores the nomination of the pod, also with the DRAPreemption feature gate,
// which doesn't cover pods of pod groups: plugins with NominationExtensions don't
// get called for them.
func TestAssumeAndReserveInSnapshot(t *testing.T) {
	node1 := st.MakeNode().Name("node1").Obj()
	pod1 := st.MakePod().Name("pod1").Namespace("default").UID("pod1").Obj()
	podWithNomination := st.MakePod().Name("pod-nominated").Namespace("default").UID("pod-nominated").NominatedNodeName("node1").Obj()
	podGroupPodWithNomination := st.MakePod().Name("pod-nominated").Namespace("default").UID("pod-nominated").SchedulerName("default-scheduler").
		NominatedNodeName("node1").PodGroupName("pg").Obj()

	tests := []struct {
		name string
		pod  *v1.Pod
		// draPreemption and genericWorkload enable the feature gates.
		draPreemption   bool
		genericWorkload bool
	}{
		{
			name: "pod group cycle with cache: still assumed in the snapshot only",
			pod:  pod1,
		},
		{
			name: "pod group cycle: nomination is dropped on assume and restored on revert",
			pod:  podWithNomination,
		},
		{
			name:            "pod group cycle with DRAPreemption: nomination is dropped on assume and restored on revert",
			pod:             podGroupPodWithNomination,
			draPreemption:   true,
			genericWorkload: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGatesDuringTest(t, feature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
				features.DRAPreemption:   tt.draPreemption,
				features.GenericWorkload: tt.genericWorkload,
			})
			logger, ctx := ktesting.NewTestContext(t)

			plugin := &assumeReserveTestPlugin{
				fakePodGroupPlugin: &fakePodGroupPlugin{
					filterStatus: map[string]*fwk.Status{tt.pod.Name: fwk.NewStatus(fwk.Success)},
				},
			}
			nominationExtensions := &tf.FakeNominationExtensionsPlugin{}
			f := newAssumeReserveFixtureWithNominations(t, ctx, node1, plugin, nominationExtensions, tt.pod)

			podInfo, err := framework.NewPodInfo(tt.pod)
			if err != nil {
				t.Fatalf("Failed to create PodInfo: %v", err)
			}
			queuedPodInfo := &framework.QueuedPodInfo{PodInfo: podInfo}

			state := newPodGroupCycleState()

			nominated := tt.pod.Status.NominatedNodeName
			if nominated != "" {
				f.fwk.AddNominatedPod(logger, podInfo, &fwk.NominatingInfo{
					NominatedNodeName: nominated,
					NominatingMode:    fwk.ModeOverride,
				})
			}

			scheduleResult, err := f.algorithm.SchedulePod(ctx, f.fwk, state, queuedPodInfo)
			if err != nil {
				t.Fatalf("schedulePod failed: %v", err)
			}

			status, revertFn := f.algorithm.AssumeAndReserveInSnapshot(ctx, state, f.fwk, queuedPodInfo, scheduleResult)
			if !status.IsSuccess() {
				t.Fatalf("AssumeAndReserveInSnapshot status = %v, want success", status)
			}
			if revertFn == nil {
				t.Fatal("AssumeAndReserveInSnapshot returned no revert function on success")
			}

			// The pod group cycle keeps its tentative placement out of the shared cache.
			isAssumed, err := f.algorithm.cache.IsAssumedPod(tt.pod)
			if err != nil {
				t.Fatalf("cache.IsAssumedPod() error: %v", err)
			}
			if isAssumed {
				t.Error("pod assumed in the cache during a pod group cycle, want snapshot only")
			}
			if !isPodInSnapshot(f.algorithm.nodeInfoSnapshot, node1.Name, tt.pod.Name) {
				t.Error("pod not assumed in the snapshot during a pod group cycle")
			}
			if tt.pod.Spec.NodeName != "" {
				t.Errorf("input pod Spec.NodeName mutated = %q, want empty", tt.pod.Spec.NodeName)
			}
			if nominated != "" && len(f.fwk.NominatedPodsForNode(logger, nominated)) != 0 {
				t.Error("expected the nomination to be dropped once the pod was assumed")
			}

			revertFn()

			if isPodInSnapshot(f.algorithm.nodeInfoSnapshot, node1.Name, tt.pod.Name) {
				t.Error("pod still in the snapshot after revert")
			}
			if !plugin.unreserved {
				t.Error("expected Unreserve to be called on revert")
			}
			if nominated != "" && len(f.fwk.NominatedPodsForNode(logger, nominated)) == 0 {
				t.Error("expected the nomination to be restored on revert")
			}
			if calls := nominationExtensions.Calls(); len(calls) != 0 {
				t.Errorf("Unexpected NominationExtensions calls for a pod of a pod group: %v", calls)
			}
		})
	}
}

// TestAssumeAndReserveSnapshotSync pins down the difference that makes the two
// assume paths worth keeping apart: a cache assumption survives the next snapshot
// refresh, a snapshot-only one does not.
func TestAssumeAndReserveSnapshotSync(t *testing.T) {
	node1 := st.MakeNode().Name("node1").Obj()
	pod1 := st.MakePod().Name("pod1").Namespace("default").UID("pod1").Obj()

	tests := []struct {
		name                       string
		state                      *framework.CycleState
		wantInSnapshotBeforeUpdate bool
		wantInSnapshotAfterUpdate  bool
	}{
		{
			name:                       "ordinary cycle: cache assumption is synced to snapshot on refresh",
			state:                      framework.NewCycleState(),
			wantInSnapshotBeforeUpdate: false,
			wantInSnapshotAfterUpdate:  true,
		},
		{
			name:                       "pod group cycle: snapshot-only assumption is overwritten on refresh",
			state:                      newPodGroupCycleState(),
			wantInSnapshotBeforeUpdate: true,
			wantInSnapshotAfterUpdate:  false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			logger, ctx := ktesting.NewTestContext(t)

			plugin := &assumeReserveTestPlugin{
				fakePodGroupPlugin: &fakePodGroupPlugin{
					filterStatus: map[string]*fwk.Status{
						pod1.Name: fwk.NewStatus(fwk.Success),
					},
				},
			}
			f := newAssumeReserveFixture(t, ctx, node1, plugin, pod1)

			podInfo, err := framework.NewPodInfo(pod1)
			if err != nil {
				t.Fatalf("Failed to create PodInfo for pod1: %v", err)
			}
			queuedPodInfo := &framework.QueuedPodInfo{PodInfo: podInfo}

			state := tt.state

			scheduleResult, err := f.algorithm.SchedulePod(ctx, f.fwk, state, queuedPodInfo)
			if err != nil {
				t.Fatalf("schedulePod failed for pod1: %v", err)
			}

			if state.IsPodGroupSchedulingCycle() {
				if status, _ := f.algorithm.AssumeAndReserveInSnapshot(ctx, state, f.fwk, queuedPodInfo, scheduleResult); !status.IsSuccess() {
					t.Fatalf("AssumeAndReserveInSnapshot failed for pod1: %v", status)
				}
			} else {
				if _, status := f.algorithm.AssumeAndReserveInCache(ctx, state, f.fwk, queuedPodInfo, scheduleResult); !status.IsSuccess() {
					t.Fatalf("AssumeAndReserveInCache failed for pod1: %v", status)
				}
			}

			if got := isPodInSnapshot(f.algorithm.nodeInfoSnapshot, node1.Name, pod1.Name); got != tt.wantInSnapshotBeforeUpdate {
				t.Errorf("isPodInSnapshot before UpdateSnapshot = %v, want %v", got, tt.wantInSnapshotBeforeUpdate)
			}

			if err := f.algorithm.cache.UpdateSnapshot(logger, f.algorithm.nodeInfoSnapshot); err != nil {
				t.Fatalf("cache.UpdateSnapshot failed: %v", err)
			}

			if got := isPodInSnapshot(f.algorithm.nodeInfoSnapshot, node1.Name, pod1.Name); got != tt.wantInSnapshotAfterUpdate {
				t.Errorf("isPodInSnapshot after UpdateSnapshot = %v, want %v", got, tt.wantInSnapshotAfterUpdate)
			}
		})
	}
}

// TestSchedulingAlgorithmDriver covers the Scheduler-level wrapper around the
// algorithm: it owns preemption (PostFilter) and the nominating info, which the
// algorithm itself deliberately knows nothing about.
func TestSchedulingAlgorithmDriver(t *testing.T) {
	node1 := st.MakeNode().Name("node1").Obj()
	pod1 := st.MakePod().Name("pod1").Namespace("default").UID("pod1").Obj()

	tests := []struct {
		name                 string
		filterStatus         *fwk.Status
		postFilterStatus     *fwk.Status
		postFilterResult     *fwk.PostFilterResult
		wantStatusCode       fwk.Code
		wantNominatingInfo   *fwk.NominatingInfo
		wantPostFilterCalled bool
	}{
		{
			name:                 "failure: algorithm finds no nodes",
			filterStatus:         fwk.NewStatus(fwk.Unschedulable, "fake failure"),
			postFilterStatus:     fwk.NewStatus(fwk.Unschedulable),
			wantStatusCode:       fwk.Unschedulable,
			wantPostFilterCalled: true,
		},
		{
			name:             "failure: algorithm fails but PostFilter nominates a node",
			filterStatus:     fwk.NewStatus(fwk.Unschedulable, "no fit"),
			postFilterStatus: fwk.NewStatus(fwk.Success),
			postFilterResult: &fwk.PostFilterResult{
				NominatingInfo: &fwk.NominatingInfo{
					NominatedNodeName: "node1",
					NominatingMode:    fwk.ModeOverride,
				},
			},
			wantStatusCode: fwk.Unschedulable,
			wantNominatingInfo: &fwk.NominatingInfo{
				NominatedNodeName: "node1",
				NominatingMode:    fwk.ModeOverride,
			},
			wantPostFilterCalled: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			logger, ctx := ktesting.NewTestContext(t)
			client := clientsetfake.NewClientset(node1, pod1)
			informerFactory := informers.NewSharedInformerFactory(client, 0)
			cache := internalcache.New(ctx, nil, true, false)
			cache.AddNode(logger, node1)
			snapshot := internalcache.NewEmptySnapshot()
			queue := internalqueue.NewTestQueueWithObjects(ctx, nil, []runtime.Object{pod1})

			podInfo, err := framework.NewPodInfo(pod1)
			if err != nil {
				t.Fatalf("Failed to create PodInfo: %v", err)
			}
			queuedPodInfo := &framework.QueuedPodInfo{PodInfo: podInfo}

			fakePlugin := &assumeReserveTestPlugin{
				fakePodGroupPlugin: &fakePodGroupPlugin{
					filterStatus:     map[string]*fwk.Status{pod1.Name: tt.filterStatus},
					postFilterStatus: map[string]*fwk.Status{pod1.Name: tt.postFilterStatus},
					postFilterResult: map[string]*fwk.PostFilterResult{pod1.Name: tt.postFilterResult},
				},
			}

			registry := frameworkruntime.Registry{
				queuesort.Name:     queuesort.New,
				defaultbinder.Name: defaultbinder.New,
				"AssumeReserveTestPlugin": func(ctx context.Context, obj runtime.Object, handle fwk.Handle) (fwk.Plugin, error) {
					return fakePlugin, nil
				},
			}
			profileCfg := schedulerapi.KubeSchedulerProfile{
				SchedulerName: "default-scheduler",
				Plugins: &schedulerapi.Plugins{
					QueueSort:  schedulerapi.PluginSet{Enabled: []schedulerapi.Plugin{{Name: queuesort.Name}}},
					Filter:     schedulerapi.PluginSet{Enabled: []schedulerapi.Plugin{{Name: "AssumeReserveTestPlugin"}}},
					PostFilter: schedulerapi.PluginSet{Enabled: []schedulerapi.Plugin{{Name: "AssumeReserveTestPlugin"}}},
					Bind:       schedulerapi.PluginSet{Enabled: []schedulerapi.Plugin{{Name: defaultbinder.Name}}},
				},
			}

			schedFwk, err := frameworkruntime.NewFramework(ctx, registry, &profileCfg,
				frameworkruntime.WithInformerFactory(informerFactory),
				frameworkruntime.WithSnapshotSharedLister(snapshot),
				frameworkruntime.WithPodNominator(queue),
			)
			if err != nil {
				t.Fatalf("Failed to create framework: %v", err)
			}

			if err := cache.UpdateSnapshot(logger, snapshot); err != nil {
				t.Fatalf("Failed to update snapshot: %v", err)
			}

			sched := &Scheduler{
				Cache:            cache,
				nodeInfoSnapshot: snapshot,
			}
			if err := sched.initAlgorithm(); err != nil {
				t.Fatalf("Failed to initialize scheduling algorithm: %v", err)
			}
			sched.applyDefaultHandlers()

			state := framework.NewCycleState()

			scheduleResult, status := sched.schedulingAlgorithm(ctx, state, schedFwk, queuedPodInfo, time.Now())

			if status.Code() != tt.wantStatusCode {
				t.Errorf("status.Code() = %v, want %v", status.Code(), tt.wantStatusCode)
			}
			if fakePlugin.postFilterCalled != tt.wantPostFilterCalled {
				t.Errorf("postFilterCalled = %v, want %v", fakePlugin.postFilterCalled, tt.wantPostFilterCalled)
			}
			if diff := cmp.Diff(tt.wantNominatingInfo, scheduleResult.nominatingInfo); diff != "" {
				t.Errorf("Unexpected nominatingInfo (-want,+got):\n%s", diff)
			}
		})
	}
}

// TestFindAllNodesThatFitPod covers the exhaustive search: every node that fits comes
// back, with none of the shortcuts a scheduling cycle is allowed to take.
func TestFindAllNodesThatFitPod(t *testing.T) {
	allNodes := []*v1.Node{
		st.MakeNode().Name("node1").Obj(),
		st.MakeNode().Name("node2").Obj(),
		st.MakeNode().Name("node3").Obj(),
	}

	tests := []struct {
		name                     string
		nodes                    []*v1.Node
		pod                      *v1.Pod
		registerPlugins          []tf.RegisterPluginFunc
		extenders                []fwk.Extender
		wantNodeNames            sets.Set[string]
		wantUnschedulablePlugins sets.Set[string]
	}{
		{
			name:  "N nodes, Filter plugin admitting a named subset",
			nodes: allNodes,
			pod:   st.MakePod().Name("pod1").Obj(),
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
				tf.RegisterFilterPlugin("SubsetFilter", tf.NewFakeFilterPlugin(map[string]fwk.Code{
					"node2": fwk.Unschedulable,
				})),
			},
			wantUnschedulablePlugins: sets.New("FakeFilter"),
			wantNodeNames:            sets.New("node1", "node3"),
		},
		{
			name:  "Pod with nominated node name does not take shortcut and returns all feasible nodes",
			nodes: allNodes[:2],
			pod:   st.MakePod().Name("pod1").NominatedNodeName("node1").Obj(),
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
				tf.RegisterFilterPlugin("TrueFilter", tf.NewTrueFilterPlugin),
			},
			wantNodeNames: sets.New("node1", "node2"),
		},
		{
			name:  "Profile with no score plugins returns all feasible nodes",
			nodes: allNodes,
			pod:   st.MakePod().Name("pod1").Obj(),
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
				tf.RegisterFilterPlugin("TrueFilter", tf.NewTrueFilterPlugin),
			},
			wantNodeNames: sets.New("node1", "node2", "node3"),
		},
		{
			name:  "PreFilter plugin returning node subset respects narrowing",
			nodes: allNodes,
			pod:   st.MakePod().Name("pod1").Obj(),
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
				tf.RegisterPreFilterPlugin("SubsetPreFilter", tf.NewFakePreFilterPlugin("SubsetPreFilter", &fwk.PreFilterResult{
					NodeNames: sets.New("node2", "node3"),
				}, nil)),
				tf.RegisterFilterPlugin("TrueFilter", tf.NewTrueFilterPlugin),
			},
			wantUnschedulablePlugins: sets.New("SubsetPreFilter"),
			wantNodeNames:            sets.New("node2", "node3"),
		},
		{
			name:  "Filter extender rejecting one node excludes node and adds ExtenderName to UnschedulablePlugins",
			nodes: allNodes[:2],
			pod:   st.MakePod().Name("pod1").Obj(),
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
				tf.RegisterFilterPlugin("TrueFilter", tf.NewTrueFilterPlugin),
			},
			extenders: []fwk.Extender{
				&tf.FakeExtender{
					ExtenderName: "FakeExtender",
					Predicates:   []tf.FitPredicate{tf.Node2PredicateExtender},
				},
			},
			wantNodeNames:            sets.New("node2"),
			wantUnschedulablePlugins: sets.New(string(framework.ExtenderName)),
		},
		{
			name:  "Empty snapshot with zero nodes returns empty result without error",
			nodes: nil,
			pod:   st.MakePod().Name("pod1").Obj(),
			registerPlugins: []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
				tf.RegisterFilterPlugin("TrueFilter", tf.NewTrueFilterPlugin),
			},
			wantNodeNames: nil,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			snapshot := internalcache.NewSnapshot(nil, tt.nodes)
			schedFwk, err := tf.NewFramework(ctx, tt.registerPlugins, "default-scheduler",
				frameworkruntime.WithSnapshotSharedLister(snapshot),
				frameworkruntime.WithPodNominator(internalqueue.NewTestQueue(ctx, nil)),
				frameworkruntime.WithExtenders(tt.extenders),
			)
			if err != nil {
				t.Fatalf("Failed to create framework: %v", err)
			}

			algo, _ := NewSchedulingAlgorithm(snapshot, internalcache.New(ctx, nil, true, false))
			podInfo, err := framework.NewPodInfo(tt.pod)
			if err != nil {
				t.Fatalf("Failed to create PodInfo: %v", err)
			}
			queuedPodInfo := &framework.QueuedPodInfo{PodInfo: podInfo}

			nodes, diagnosis, err := algo.FindAllNodesThatFitPod(ctx, framework.NewCycleState(), schedFwk, queuedPodInfo)
			if err != nil {
				t.Fatalf("FindAllNodesThatFitPod returned unexpected error: %v", err)
			}

			gotNodeNames := make(sets.Set[string], len(nodes))
			for _, n := range nodes {
				gotNodeNames.Insert(n.Node().Name)
			}
			if len(nodes) != len(gotNodeNames) {
				t.Errorf("FindAllNodesThatFitPod() returned duplicate nodes: got %d nodes, %d unique", len(nodes), len(gotNodeNames))
			}
			if diff := cmp.Diff(tt.wantNodeNames, gotNodeNames); diff != "" {
				t.Errorf("FindAllNodesThatFitPod() returned unexpected nodes (-want,+got):\n%s", diff)
			}
			if diff := cmp.Diff(tt.wantUnschedulablePlugins, diagnosis.UnschedulablePlugins); diff != "" {
				t.Errorf("Unexpected UnschedulablePlugins (-want, +got):\n%s", diff)
			}
		})
	}
}

// TestFindAllNodesThatFitPodIdempotency is the counterpart to the scheduling path:
// the exhaustive search must leave the round-robin cursor where it found it, so
// repeated calls on one instance answer the same thing.
func TestFindAllNodesThatFitPodIdempotency(t *testing.T) {
	_, ctx := ktesting.NewTestContext(t)
	allNodes := []*v1.Node{
		st.MakeNode().Name("node1").Obj(),
		st.MakeNode().Name("node2").Obj(),
		st.MakeNode().Name("node3").Obj(),
		st.MakeNode().Name("node4").Obj(),
		st.MakeNode().Name("node5").Obj(),
	}

	snapshot := internalcache.NewSnapshot(nil, allNodes)
	schedFwk, err := tf.NewFramework(ctx, []tf.RegisterPluginFunc{
		tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
		tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
		tf.RegisterFilterPlugin("SubsetFilter", tf.NewFakeFilterPlugin(map[string]fwk.Code{
			"node2": fwk.Unschedulable,
			"node4": fwk.Unschedulable,
		})),
	}, "default-scheduler",
		frameworkruntime.WithSnapshotSharedLister(snapshot),
		frameworkruntime.WithPodNominator(internalqueue.NewTestQueue(ctx, nil)),
	)
	if err != nil {
		t.Fatalf("Failed to create framework: %v", err)
	}

	algo, _ := NewSchedulingAlgorithm(snapshot, internalcache.New(ctx, nil, true, false))
	pod := st.MakePod().Name("pod-double").Obj()
	podInfo, err := framework.NewPodInfo(pod)
	if err != nil {
		t.Fatalf("Failed to create PodInfo: %v", err)
	}
	queuedPodInfo := &framework.QueuedPodInfo{PodInfo: podInfo}

	nodes1, _, err := algo.FindAllNodesThatFitPod(ctx, framework.NewCycleState(), schedFwk, queuedPodInfo)
	if err != nil {
		t.Fatalf("first FindAllNodesThatFitPod call failed: %v", err)
	}
	if algo.nextStartNodeIndex != 0 {
		t.Errorf("After first call nextStartNodeIndex = %d, want 0", algo.nextStartNodeIndex)
	}

	nodes2, _, err := algo.FindAllNodesThatFitPod(ctx, framework.NewCycleState(), schedFwk, queuedPodInfo)
	if err != nil {
		t.Fatalf("second FindAllNodesThatFitPod call failed: %v", err)
	}
	if algo.nextStartNodeIndex != 0 {
		t.Errorf("After second call nextStartNodeIndex = %d, want 0", algo.nextStartNodeIndex)
	}

	nodeInfoComparer := cmp.Comparer(func(a, b fwk.NodeInfo) bool {
		return a.Node().Name == b.Node().Name
	})
	if diff := cmp.Diff(sets.New(nodes1...), sets.New(nodes2...), nodeInfoComparer); diff != "" {
		t.Errorf("Consecutive calls returned different results (-first,+second):\n%s", diff)
	}
}

// TestFindNodesThatPassFiltersBudget checks that the search honours the budget it is
// given, stopping once enough feasible nodes are found or all candidates have been evaluated.
func TestFindNodesThatPassFiltersBudget(t *testing.T) {
	pod := st.MakePod().Name("pod1").Obj()
	allNodes := []*v1.Node{
		st.MakeNode().Name("node1").Obj(),
		st.MakeNode().Name("node2").Obj(),
		st.MakeNode().Name("node3").Obj(),
		st.MakeNode().Name("node4").Obj(),
		st.MakeNode().Name("node5").Obj(),
	}

	tests := []struct {
		name           string
		numNodesToFind int32
		filterPlugin   tf.RegisterPluginFunc
		wantCount      int
	}{
		{
			name:           "budget smaller than the node count stops at the budget",
			numNodesToFind: 3,
			filterPlugin:   tf.RegisterFilterPlugin("TrueFilter", tf.NewTrueFilterPlugin),
			wantCount:      3,
		},
		{
			name:           "fewer feasible nodes than the budget returns only the nodes that fit",
			numNodesToFind: 3,
			filterPlugin: tf.RegisterFilterPlugin("SubsetFilter", tf.NewFakeFilterPlugin(map[string]fwk.Code{
				"node1": fwk.Unschedulable,
				"node2": fwk.Unschedulable,
				"node3": fwk.Unschedulable,
			})),
			wantCount: 2,
		},
		{
			name:           "budget equal to the node count evaluates all nodes",
			numNodesToFind: int32(len(allNodes)),
			filterPlugin:   tf.RegisterFilterPlugin("TrueFilter", tf.NewTrueFilterPlugin),
			wantCount:      len(allNodes),
		},
		{
			name:           "single node budget stops after finding first feasible node",
			numNodesToFind: 1,
			filterPlugin:   tf.RegisterFilterPlugin("TrueFilter", tf.NewTrueFilterPlugin),
			wantCount:      1,
		},
		{
			name:           "budget smaller than the node count without filter plugins takes budget subset",
			numNodesToFind: 3,
			wantCount:      3,
		},
		{
			name:           "budget equal to the node count without filter plugins takes all nodes",
			numNodesToFind: int32(len(allNodes)),
			wantCount:      len(allNodes),
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			snapshot := internalcache.NewSnapshot(nil, allNodes)

			registerPlugins := []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			}
			if tt.filterPlugin != nil {
				registerPlugins = append(registerPlugins, tt.filterPlugin)
			}
			schedFwk, err := tf.NewFramework(ctx, registerPlugins, "default-scheduler",
				frameworkruntime.WithSnapshotSharedLister(snapshot),
				frameworkruntime.WithPodNominator(internalqueue.NewTestQueue(ctx, nil)),
			)
			if err != nil {
				t.Fatalf("Failed to create framework: %v", err)
			}

			algo, _ := NewSchedulingAlgorithm(snapshot, internalcache.New(ctx, nil, true, false))

			nodes, err := snapshot.ListNodesInPlacement()
			if err != nil {
				t.Fatalf("ListNodesInPlacement returned error: %v", err)
			}
			diagnosis := framework.Diagnosis{
				NodeToStatus: framework.NewDefaultNodeToStatus(),
			}

			got, _, err := algo.findNodesThatPassFilters(
				ctx, schedFwk, framework.NewCycleState(), pod, &diagnosis, nodes, tt.numNodesToFind, true /* allowRankNodes */, false /* keepHigherRanks */)
			if err != nil {
				t.Fatalf("findNodesThatPassFilters returned error: %v", err)
			}
			if len(got) != tt.wantCount {
				t.Errorf("len(nodes) = %d, want %d", len(got), tt.wantCount)
			}
			if gotSet := sets.New(got...); len(gotSet) != len(got) {
				t.Errorf("findNodesThatPassFilters() returned duplicate nodes: got %d nodes, %d unique", len(got), len(gotSet))
			}
		})
	}
}

// TestFindNodesThatPassFiltersEmptyNodes covers an empty candidate list, which
// PreFilter can produce by narrowing to nodes that are not in the placement. Both
// paths have to survive it: the shortcut loop for profiles without filter plugins
// indexes nodes modulo their count, so an unclamped budget would divide by zero.
func TestFindNodesThatPassFiltersEmptyNodes(t *testing.T) {
	pod := st.MakePod().Name("pod1").Obj()
	_, ctx := ktesting.NewTestContext(t)

	snapshot := internalcache.NewSnapshot(nil, nil)
	algo, _ := NewSchedulingAlgorithm(snapshot, internalcache.New(ctx, nil, true, false))

	tests := []struct {
		name        string
		withFilters bool
	}{
		{
			name:        "with filter plugins on empty or nil nodes",
			withFilters: true,
		},
		{
			name:        "without filter plugins on empty or nil nodes",
			withFilters: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			registerPlugins := []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			}
			if tt.withFilters {
				registerPlugins = append(registerPlugins, tf.RegisterFilterPlugin("TrueFilter", tf.NewTrueFilterPlugin))
			}
			schedFwk, err := tf.NewFramework(ctx, registerPlugins, "default-scheduler",
				frameworkruntime.WithPodNominator(internalqueue.NewTestQueue(ctx, nil)),
			)
			if err != nil {
				t.Fatalf("Failed to create framework: %v", err)
			}

			diagnosis := framework.Diagnosis{
				NodeToStatus: framework.NewDefaultNodeToStatus(),
			}
			res, _, err := algo.findNodesThatPassFilters(ctx, schedFwk, framework.NewCycleState(), pod, &diagnosis, nil, 1, true /* allowRankNodes */, false /* keepHigherRanks */)
			if err != nil {
				t.Fatalf("findNodesThatPassFilters returned unexpected error: %v", err)
			}
			if len(res) != 0 {
				t.Errorf("Expected empty result, got %d nodes", len(res))
			}
		})
	}
}

// TestCycleProvider checks that the cycle the algorithm was built with is the one the
// batch module sees: it keys its cached scoring state by cycle, so a wrong or
// synthetic counter would silently make unrelated pods look consecutive.
func TestCycleProvider(t *testing.T) {
	_, ctx := ktesting.NewTestContext(t)
	featuregatetesting.SetFeatureGateDuringTest(t, feature.DefaultFeatureGate, features.OpportunisticBatching, true)

	allNodes := []*v1.Node{
		st.MakeNode().Name("node1").Obj(),
	}
	snapshot := internalcache.NewSnapshot(nil, allNodes)
	algo, _ := NewSchedulingAlgorithm(snapshot, internalcache.New(ctx, nil, true, false), WithCurrentCycleProvider(func() int64 { return 42 }))

	schedFwk, err := tf.NewFramework(ctx, []tf.RegisterPluginFunc{
		tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
		tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
		tf.RegisterFilterPlugin("TrueFilter", tf.NewTrueFilterPlugin),
	}, "default-scheduler",
		frameworkruntime.WithSnapshotSharedLister(snapshot),
		frameworkruntime.WithPodNominator(internalqueue.NewTestQueue(ctx, nil)),
	)
	if err != nil {
		t.Fatalf("Failed to create framework: %v", err)
	}

	recordingFwk := &cycleRecordingFramework{Framework: schedFwk}

	pod := st.MakePod().Name("pod1").Obj()
	podInfo, err := framework.NewPodInfo(pod)
	if err != nil {
		t.Fatalf("Failed to create PodInfo: %v", err)
	}
	queuedPodInfo := &framework.QueuedPodInfo{PodInfo: podInfo}

	// The scheduling path asks the batch for a hint, and must pass it the cycle the
	// provider reports.
	if _, err := algo.findNodesThatFitPod(ctx, recordingFwk, framework.NewCycleState(), queuedPodInfo, false); err != nil {
		t.Fatalf("findNodesThatFitPod returned unexpected error: %v", err)
	}
	if !recordingFwk.hintRequested {
		t.Fatal("findNodesThatFitPod did not ask the batch for a node hint")
	}
	if recordingFwk.recordedCycle != 42 {
		t.Errorf("GetNodeHint received cycleCount = %d, want 42", recordingFwk.recordedCycle)
	}

	// The exhaustive path must not touch the batch at all: taking a hint pops a
	// candidate that the next scheduling cycle would have used.
	recordingFwk.hintRequested = false
	if _, _, err := algo.FindAllNodesThatFitPod(ctx, framework.NewCycleState(), recordingFwk, queuedPodInfo); err != nil {
		t.Fatalf("FindAllNodesThatFitPod returned unexpected error: %v", err)
	}
	if recordingFwk.hintRequested {
		t.Error("FindAllNodesThatFitPod asked for a node hint, want no batch interaction")
	}
}

type cycleRecordingFramework struct {
	framework.Framework
	recordedCycle int64
	hintRequested bool
}

func (f *cycleRecordingFramework) GetNodeHint(ctx context.Context, pod *v1.Pod, signature fwk.PodSignature, state fwk.CycleState, cycleCount int64) string {
	f.recordedCycle = cycleCount
	f.hintRequested = true
	return f.Framework.GetNodeHint(ctx, pod, signature, state, cycleCount)
}

var _ fwk.ReservePlugin = &assumeReserveTestPlugin{}
var _ fwk.PermitPlugin = &assumeReserveTestPlugin{}

// assumeReserveTestPlugin embeds fakePodGroupPlugin so a single mock instance can test both standard cache assumption
// and pod-group snapshot assumption paths without duplicating plugin registration logic across subtests.
type assumeReserveTestPlugin struct {
	*fakePodGroupPlugin
	reserveStatus *fwk.Status
	// permitStatus is returned by Permit, Success if nil.
	permitStatus *fwk.Status
	unreserved   bool
	// onReserve, if set, gets called by Reserve.
	onReserve func()
	// onPermit, if set, gets called by Permit.
	onPermit func()
}

func (p *assumeReserveTestPlugin) Reserve(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeName string) *fwk.Status {
	if p.onReserve != nil {
		p.onReserve()
	}
	if p.reserveStatus != nil {
		return p.reserveStatus
	}
	return fwk.NewStatus(fwk.Success)
}

func (p *assumeReserveTestPlugin) Unreserve(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeName string) {
	p.unreserved = true
}

func (p *assumeReserveTestPlugin) Permit(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeName string) (*fwk.Status, time.Duration) {
	if p.onPermit != nil {
		p.onPermit()
	}
	if p.permitStatus != nil {
		return p.permitStatus, time.Minute
	}
	return fwk.NewStatus(fwk.Success), 0
}

func isPodInSnapshot(snapshot *internalcache.Snapshot, nodeName, podName string) bool {
	if nodeInfo, err := snapshot.Get(nodeName); err == nil {
		for _, p := range nodeInfo.GetPods() {
			if p.GetPod().Name == podName {
				return true
			}
		}
	}
	return false
}

func newPodGroupCycleState() *framework.CycleState {
	state := framework.NewCycleState()
	state.SetPodGroupCycleState(framework.NewCycleState())
	return state
}

type rankNodesTestPlugin struct {
	lock             sync.Mutex
	name             string
	ranksByNode      map[string]int
	preFilterResult  *fwk.PreFilterResult
	rejectedNodes    sets.Set[string]
	scoresByNode     map[string]int64
	filterHook       func(ctx context.Context, nodeName string)
	rankInvalidator  framework.NodeRankInvalidator
	rankInputOrder   []string
	filteredNodes    []string
	scoredNodes      []string
	rankNodesInvoked bool
}

var _ fwk.PodGroupPostFilterPlugin = &rankNodesTestPlugin{}
var _ fwk.ReservePlugin = &rankNodesTestPlugin{}
var _ framework.RankNodesPlugin = &rankNodesTestPlugin{}
var _ fwk.PreFilterPlugin = &rankNodesTestPlugin{}
var _ fwk.FilterPlugin = &rankNodesTestPlugin{}
var _ fwk.ScorePlugin = &rankNodesTestPlugin{}

func (p *rankNodesTestPlugin) Name() string { return p.name }

func (p *rankNodesTestPlugin) PodGroupPostFilter(ctx context.Context, state fwk.PodGroupCycleState, pgInfo fwk.PodGroupInfo, pgSchedulingFunc fwk.PodGroupSchedulingFunc) (*fwk.PodGroupPostFilterResult, *fwk.Status) {
	return nil, nil
}

// Reserve reports nothing because this test plugin does not change node ranks in Reserve.
func (p *rankNodesTestPlugin) Reserve(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeName string) *fwk.Status {
	return nil
}

func (p *rankNodesTestPlugin) Unreserve(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeName string) {
	if p.rankInvalidator != nil {
		p.rankInvalidator.InvalidateNodeRanks()
	}
}

func (p *rankNodesTestPlugin) RankNodes(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodes []fwk.NodeInfo) ([]framework.NodeWithRank, *fwk.Status) {
	p.rankNodesInvoked = true
	p.rankInputOrder = make([]string, len(nodes))
	for i, n := range nodes {
		p.rankInputOrder[i] = n.Node().Name
	}
	ranked := make([]framework.NodeWithRank, len(nodes))
	for i, n := range nodes {
		ranked[i] = framework.NodeWithRank{
			NodeInfo: n,
			Rank:     p.ranksByNode[n.Node().Name],
		}
	}
	slices.SortStableFunc(ranked, func(a, b framework.NodeWithRank) int {
		return a.Rank - b.Rank
	})
	return ranked, nil
}

func (p *rankNodesTestPlugin) PreFilter(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodes []fwk.NodeInfo) (*fwk.PreFilterResult, *fwk.Status) {
	return p.preFilterResult, nil
}

func (p *rankNodesTestPlugin) PreFilterExtensions() fwk.PreFilterExtensions { return nil }

func (p *rankNodesTestPlugin) Filter(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeInfo fwk.NodeInfo) *fwk.Status {
	nodeName := nodeInfo.Node().Name
	p.lock.Lock()
	p.filteredNodes = append(p.filteredNodes, nodeName)
	p.lock.Unlock()
	if p.filterHook != nil {
		p.filterHook(ctx, nodeName)
	}
	if p.rejectedNodes.Has(nodeName) {
		return fwk.NewStatus(fwk.Unschedulable, "rejected by rankNodesTestPlugin")
	}
	return nil
}

func (p *rankNodesTestPlugin) Score(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeInfo fwk.NodeInfo) (int64, *fwk.Status) {
	nodeName := nodeInfo.Node().Name
	p.lock.Lock()
	p.scoredNodes = append(p.scoredNodes, nodeName)
	p.lock.Unlock()
	return p.scoresByNode[nodeName], nil
}

func (p *rankNodesTestPlugin) ScoreExtensions() fwk.ScoreExtensions { return nil }

func TestSchedulePodWithRankNodes(t *testing.T) {
	allNodes := []*v1.Node{
		st.MakeNode().Name("node1").Obj(),
		st.MakeNode().Name("node2").Obj(),
		st.MakeNode().Name("node3").Obj(),
	}
	pod := st.MakePod().Name("pod1").Namespace("default").UID("pod1").Obj()

	tests := []struct {
		name                 string
		extraNodes           []*v1.Node
		podGroupCycle        bool
		findAllNodes         bool
		parallelism          int
		nominatedNodeName    string
		initialStartNodeIdx  int
		ranksByNode          map[string]int
		preFilterResult      *fwk.PreFilterResult
		rejectedNodes        sets.Set[string]
		scoresByNode         map[string]int64
		filterHook           func(ctx context.Context, nodeName string)
		wantSuggestedHost    string
		wantFeasibleNodes    int
		wantFilteredNodes    []string
		wantRankInputOrder   []string
		wantRankInputSet     sets.Set[string]
		wantRankNodesInvoked bool
	}{
		{
			name:          "nodes are evaluated in RankNodes order and only lowest rank is scored",
			podGroupCycle: true,
			ranksByNode: map[string]int{
				"node1": 1,
				"node2": 1,
				"node3": 0,
			},
			scoresByNode: map[string]int64{
				"node1": 100,
				"node2": 90,
				"node3": 10,
			},
			wantSuggestedHost:    "node3",
			wantFilteredNodes:    []string{"node3"},
			wantRankInputOrder:   []string{"node1", "node2", "node3"},
			wantRankNodesInvoked: true,
		},
		{
			name:          "rank 0 fails Filter, continues to rank 1 nodes in order",
			podGroupCycle: true,
			ranksByNode: map[string]int{
				"node1": 1,
				"node2": 1,
				"node3": 0,
			},
			rejectedNodes: sets.New("node3"),
			scoresByNode: map[string]int64{
				"node1": 40,
				"node2": 80,
				"node3": 100,
			},
			wantSuggestedHost:    "node2",
			wantFilteredNodes:    []string{"node3", "node1", "node2"},
			wantRankInputOrder:   []string{"node1", "node2", "node3"},
			wantRankNodesInvoked: true,
		},
		{
			name:          "PreFilter narrows candidate nodes before RankNodes",
			podGroupCycle: true,
			ranksByNode: map[string]int{
				"node1": 1,
				"node2": 0,
				"node3": 0,
			},
			preFilterResult: &fwk.PreFilterResult{
				NodeNames: sets.New("node1", "node2"),
			},
			scoresByNode: map[string]int64{
				"node1": 100,
				"node2": 10,
			},
			wantSuggestedHost:    "node2",
			wantFilteredNodes:    []string{"node2"},
			wantRankInputSet:     sets.New("node1", "node2"),
			wantRankNodesInvoked: true,
		},
		{
			name:                "nextStartNodeIndex rotates input slice before RankNodes",
			podGroupCycle:       true,
			initialStartNodeIdx: 1,
			ranksByNode: map[string]int{
				"node1": 0,
				"node2": 0,
				"node3": 1,
			},
			scoresByNode: map[string]int64{
				"node1": 50,
				"node2": 60,
				"node3": 10,
			},
			wantSuggestedHost:    "node2",
			wantFilteredNodes:    []string{"node2", "node1"},
			wantRankInputOrder:   []string{"node2", "node3", "node1"},
			wantRankNodesInvoked: true,
		},
		{
			name:          "ordinary cycle does not invoke RankNodes",
			podGroupCycle: false,
			ranksByNode: map[string]int{
				"node1": 1,
				"node2": 1,
				"node3": 0,
			},
			scoresByNode: map[string]int64{
				"node1": 100,
				"node2": 50,
				"node3": 10,
			},
			wantSuggestedHost:    "node1",
			wantFilteredNodes:    []string{"node1", "node2", "node3"},
			wantRankNodesInvoked: false,
		},
		{
			name:              "nominated node evaluation (single node) does not invoke RankNodes",
			podGroupCycle:     true,
			nominatedNodeName: "node2",
			ranksByNode: map[string]int{
				"node1": 0,
				"node2": 1,
				"node3": 0,
			},
			wantSuggestedHost:    "node2",
			wantFilteredNodes:    []string{"node2"},
			wantRankNodesInvoked: false,
		},
		{
			name:          "parallel Filter commits lower-rank node even when higher-rank node finishes Filter first",
			extraNodes:    []*v1.Node{st.MakeNode().Name("node4").Obj()},
			podGroupCycle: true,
			parallelism:   2,
			ranksByNode: map[string]int{
				"node1": 0,
				"node2": 1,
				"node3": 1,
				"node4": 2,
			},
			scoresByNode: map[string]int64{
				"node1": 10,
				"node2": 100,
				"node3": 100,
				"node4": 100,
			},
			filterHook: func() func(ctx context.Context, nodeName string) {
				otherNodeCompleted := make(chan struct{})
				var otherNodesStarted atomic.Int32
				return func(_ context.Context, nodeName string) {
					if nodeName == "node1" {
						// Block the rank-0 node until the second worker has completely
						// finished checkNode for node2 (rank 1) and started node3.
						<-otherNodeCompleted
						return
					}
					if otherNodesStarted.Add(1) == 2 {
						close(otherNodeCompleted)
					}
				}
			}(),
			wantSuggestedHost:    "node1",
			wantFeasibleNodes:    1,
			wantFilteredNodes:    []string{"node1", "node2", "node3"},
			wantRankInputOrder:   []string{"node1", "node2", "node3", "node4"},
			wantRankNodesInvoked: true,
		},
		{
			name:        "unranked parallel Filter commits immediately and cancels without waiting for lagging earlier node",
			extraNodes:  []*v1.Node{st.MakeNode().Name("node4").Obj()},
			parallelism: 2,
			filterHook: func() func(ctx context.Context, nodeName string) {
				node1Started := make(chan struct{})
				return func(ctx context.Context, nodeName string) {
					if nodeName == "node1" {
						close(node1Started)
						// Block index 0 until the second worker commits a feasible node and cancels ctx.
						<-ctx.Done()
						return
					}
					<-node1Started
				}
			}(),
			wantSuggestedHost:    "node3",
			wantFeasibleNodes:    1,
			wantFilteredNodes:    []string{"node1", "node3"},
			wantRankNodesInvoked: false,
		},
		{
			name:          "FindAllNodesThatFitPod skips RankNodes and evaluates all nodes in pod group cycle",
			podGroupCycle: true,
			findAllNodes:  true,
			ranksByNode: map[string]int{
				"node1": 1,
				"node2": 1,
				"node3": 0,
			},
			wantFilteredNodes:    []string{"node1", "node2", "node3"},
			wantRankNodesInvoked: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, feature.DefaultFeatureGate, features.GenericWorkload, true)
			logger, ctx := ktesting.NewTestContext(t)

			plugin := &rankNodesTestPlugin{
				name:            names.DefaultPreemption,
				ranksByNode:     tt.ranksByNode,
				preFilterResult: tt.preFilterResult,
				rejectedNodes:   tt.rejectedNodes,
				scoresByNode:    tt.scoresByNode,
				filterHook:      tt.filterHook,
			}

			cache := internalcache.New(ctx, nil, true, false)
			for _, node := range slices.Concat(allNodes, tt.extraNodes) {
				cache.AddNode(logger, node)
			}
			snapshot := internalcache.NewEmptySnapshot()
			if err := cache.UpdateSnapshot(logger, snapshot); err != nil {
				t.Fatalf("Failed to update snapshot: %v", err)
			}
			registry := frameworkruntime.Registry{
				queuesort.Name:     queuesort.New,
				defaultbinder.Name: defaultbinder.New,
				plugin.name: func(ctx context.Context, obj runtime.Object, handle fwk.Handle) (fwk.Plugin, error) {
					return plugin, nil
				},
			}
			var scorePlugins []schedulerapi.Plugin
			if tt.scoresByNode != nil {
				scorePlugins = []schedulerapi.Plugin{{Name: plugin.name, Weight: 1}}
			}
			profileCfg := schedulerapi.KubeSchedulerProfile{
				SchedulerName: "default-scheduler",
				Plugins: &schedulerapi.Plugins{
					QueueSort:          schedulerapi.PluginSet{Enabled: []schedulerapi.Plugin{{Name: queuesort.Name}}},
					PreFilter:          schedulerapi.PluginSet{Enabled: []schedulerapi.Plugin{{Name: plugin.name}}},
					Filter:             schedulerapi.PluginSet{Enabled: []schedulerapi.Plugin{{Name: plugin.name}}},
					Score:              schedulerapi.PluginSet{Enabled: scorePlugins},
					Reserve:            schedulerapi.PluginSet{Enabled: []schedulerapi.Plugin{{Name: plugin.name}}},
					PodGroupPostFilter: schedulerapi.PluginSet{Enabled: []schedulerapi.Plugin{{Name: plugin.name}}},
					Bind:               schedulerapi.PluginSet{Enabled: []schedulerapi.Plugin{{Name: defaultbinder.Name}}},
				},
			}

			parallelism := 1
			if tt.parallelism > 0 {
				parallelism = tt.parallelism
			}
			schedFwk, err := frameworkruntime.NewFramework(ctx, registry, &profileCfg,
				frameworkruntime.WithSnapshotSharedLister(snapshot),
				frameworkruntime.WithPodNominator(internalqueue.NewTestQueue(ctx, nil)),
				frameworkruntime.WithParallelism(parallelism),
			)
			if err != nil {
				t.Fatalf("Failed to create framework: %v", err)
			}

			algo, err := NewSchedulingAlgorithm(snapshot, internalcache.New(ctx, nil, true, false), WithCurrentCycleProvider(func() int64 { return 1 }))
			if err != nil {
				t.Fatalf("Failed to create algorithm: %v", err)
			}
			algo.nextStartNodeIndex = tt.initialStartNodeIdx

			testPod := pod.DeepCopy()
			testPod.Status.NominatedNodeName = tt.nominatedNodeName
			podInfo, err := framework.NewPodInfo(testPod)
			if err != nil {
				t.Fatalf("Failed to create PodInfo: %v", err)
			}
			queuedPodInfo := &framework.QueuedPodInfo{PodInfo: podInfo}

			state := framework.NewCycleState()
			if tt.podGroupCycle {
				state = newPodGroupCycleState()
			}

			if tt.findAllNodes {
				feasibleNodes, _, err := algo.FindAllNodesThatFitPod(ctx, state, schedFwk, queuedPodInfo)
				if err != nil {
					t.Fatalf("FindAllNodesThatFitPod failed: %v", err)
				}
				if len(feasibleNodes) != len(tt.wantFilteredNodes) {
					t.Errorf("len(feasibleNodes) = %d, want %d", len(feasibleNodes), len(tt.wantFilteredNodes))
				}
			} else {
				res, err := algo.SchedulePod(ctx, schedFwk, state, queuedPodInfo)
				if err != nil {
					t.Fatalf("SchedulePod failed: %v", err)
				}
				if res.SuggestedHost != tt.wantSuggestedHost {
					t.Errorf("SuggestedHost = %q, want %q", res.SuggestedHost, tt.wantSuggestedHost)
				}
				if tt.wantFeasibleNodes > 0 && res.FeasibleNodes != tt.wantFeasibleNodes {
					t.Errorf("FeasibleNodes = %d, want %d", res.FeasibleNodes, tt.wantFeasibleNodes)
				}
			}
			if plugin.rankNodesInvoked != tt.wantRankNodesInvoked {
				t.Errorf("rankNodesInvoked = %v, want %v", plugin.rankNodesInvoked, tt.wantRankNodesInvoked)
			}
			if tt.wantRankInputOrder != nil {
				if diff := cmp.Diff(tt.wantRankInputOrder, plugin.rankInputOrder); diff != "" {
					t.Errorf("Unexpected rankInputOrder (-want, +got):\n%s", diff)
				}
			}
			if tt.wantRankInputSet != nil {
				if diff := cmp.Diff(tt.wantRankInputSet, sets.New(plugin.rankInputOrder...)); diff != "" {
					t.Errorf("Unexpected rankInputSet (-want, +got):\n%s", diff)
				}
			}
			if tt.wantFilteredNodes != nil {
				if tt.parallelism > 1 {
					if diff := cmp.Diff(sets.New(tt.wantFilteredNodes...), sets.New(plugin.filteredNodes...)); diff != "" {
						t.Errorf("Unexpected filteredNodes set (-want, +got):\n%s", diff)
					}
				} else if diff := cmp.Diff(tt.wantFilteredNodes, plugin.filteredNodes); diff != "" {
					t.Errorf("Unexpected filteredNodes (-want, +got):\n%s", diff)
				}
			}
		})
	}
}

func TestPrepareAssumedPodExtraNodeAllocatableResources(t *testing.T) {
	const host = "node-1"
	entries := []v1.ExtraNodeAllocatableResource{
		{
			ContainerName: "",
			Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
			Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
		},
		{
			ContainerName: "c1",
			Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
		},
	}

	tests := []struct {
		name        string
		enableGate  bool
		createStore bool
		setOnNode   string
		want        []v1.ExtraNodeAllocatableResource
	}{
		{
			name:        "gate enabled, entries recorded for host",
			enableGate:  true,
			createStore: true,
			setOnNode:   host,
			want:        entries,
		},
		{
			name:        "gate enabled, entries recorded for another node",
			enableGate:  true,
			createStore: true,
			setOnNode:   "node-2",
		},
		{
			name:       "gate enabled, no store in cycle state",
			enableGate: true,
		},
		{
			name:        "gate disabled",
			createStore: true,
			setOnNode:   host,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, feature.DefaultFeatureGate, features.DRANodeAllocatableResources, tc.enableGate)

			state := framework.NewCycleState()
			if tc.createStore {
				framework.GetOrCreateExtraNodeAllocatableResourcesState(state).Set(tc.setOnNode, "TestPlugin", entries)
			}
			podInfo, err := framework.NewPodInfo(st.MakePod().Name("pod").Namespace("ns").Obj())
			if err != nil {
				t.Fatal(err)
			}

			assumed := (&SchedulingAlgorithm{}).prepareAssumedPod(state, &framework.QueuedPodInfo{PodInfo: podInfo}, host)
			if diff := cmp.Diff(tc.want, assumed.Pod.Status.ExtraNodeAllocatableResources); diff != "" {
				t.Errorf("assumed pod ExtraNodeAllocatableResources mismatch (-want +got):\n%s", diff)
			}
			if podInfo.Pod.Status.ExtraNodeAllocatableResources != nil {
				t.Error("prepareAssumedPod modified the original pod")
			}
		})
	}
}

type countingPlugin struct {
	filtered atomic.Int32
	scored   atomic.Int32
}

var (
	_ fwk.FilterPlugin = &countingPlugin{}
	_ fwk.ScorePlugin  = &countingPlugin{}
	_ fwk.SignPlugin   = &countingPlugin{}
)

func (p *countingPlugin) Name() string { return "Counting" }

func (p *countingPlugin) Filter(context.Context, fwk.CycleState, *v1.Pod, fwk.NodeInfo) *fwk.Status {
	p.filtered.Add(1)
	return nil
}

func (p *countingPlugin) Score(context.Context, fwk.CycleState, *v1.Pod, fwk.NodeInfo) (int64, *fwk.Status) {
	p.scored.Add(1)
	return 0, nil
}

func (p *countingPlugin) ScoreExtensions() fwk.ScoreExtensions { return nil }

func (p *countingPlugin) SignPod(context.Context, *v1.Pod) ([]fwk.SignFragment, *fwk.Status) {
	return nil, nil
}

// TestSchedulePodFeasibleNodes checks how many feasible nodes a scheduling attempt
// collects and scores across PercentageOfNodesToScore and WithFirstFit options.
func TestSchedulePodFeasibleNodes(t *testing.T) {
	const totalNodes = 300
	nodes := make([]*v1.Node, totalNodes)
	for i := range totalNodes {
		nodes[i] = st.MakeNode().Name(fmt.Sprintf("node-%03d", i)).Obj()
	}
	pod := st.MakePod().Name("pod1").Namespace("default").UID("pod1").Obj()

	tests := []struct {
		name              string
		profilePercentage *int32
		opts              []AlgorithmOption
		extenders         []fwk.Extender
		wantFilteredNodes int32
		wantFeasibleNodes int
		wantScoredNodes   int32
		wantSuggestedHost string
	}{
		{
			name: "adaptive percentage by default",
			// Adaptive percentage for 300 nodes: 50 - 300/125 = 48%, so 300 * 48 / 100 = 144.
			wantFilteredNodes: 144,
			wantFeasibleNodes: 144,
			wantScoredNodes:   144,
		},
		{
			name: "global percentage",
			opts: []AlgorithmOption{WithAlgorithmPercentageOfNodesToScore(10)},
			// 10% of 300 is 30, raised to minFeasibleNodesToFind (100).
			wantFilteredNodes: 100,
			wantFeasibleNodes: 100,
			wantScoredNodes:   100,
		},
		{
			name:              "global 100% evaluates every node",
			opts:              []AlgorithmOption{WithAlgorithmPercentageOfNodesToScore(100)},
			wantFilteredNodes: totalNodes,
			wantFeasibleNodes: totalNodes,
			wantScoredNodes:   totalNodes,
		},
		{
			name:              "profile percentage overrides the global one",
			profilePercentage: ptr.To[int32](100),
			opts:              []AlgorithmOption{WithAlgorithmPercentageOfNodesToScore(10)},
			wantFilteredNodes: totalNodes,
			wantFeasibleNodes: totalNodes,
			wantScoredNodes:   totalNodes,
		},
		{
			name:              "first fit stops at the first feasible node and skips scoring",
			profilePercentage: ptr.To[int32](100),
			opts:              []AlgorithmOption{WithFirstFit(), WithAlgorithmPercentageOfNodesToScore(100)},
			wantFilteredNodes: 1,
			wantFeasibleNodes: 1,
			wantScoredNodes:   0,
		},
		{
			name: "first fit with filter extender rejecting first candidate still schedules on another node and skips scoring",
			opts: []AlgorithmOption{WithFirstFit()},
			extenders: []fwk.Extender{
				&tf.FakeExtender{
					ExtenderName: "RejectFirstNodeExtender",
					Predicates: []tf.FitPredicate{
						func(_ *v1.Pod, node fwk.NodeInfo) *fwk.Status {
							if node.Node().Name == "node-000" {
								return fwk.NewStatus(fwk.Unschedulable, "rejected by extender")
							}
							return fwk.NewStatus(fwk.Success)
						},
					},
				},
			},
			// Filter collects 144 candidates (adaptive percentage for 300 nodes);
			// the extender rejects node-000, leaving 143 feasible nodes without scoring.
			wantFilteredNodes: 144,
			wantFeasibleNodes: 143,
			wantScoredNodes:   0,
			wantSuggestedHost: "node-001",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			snapshot := internalcache.NewSnapshot(nil, nodes)
			counter := &countingPlugin{}

			registerPlugins := []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
				tf.RegisterPluginAsExtensions(counter.Name(), func(context.Context, runtime.Object, fwk.Handle) (fwk.Plugin, error) {
					return counter, nil
				}, "Filter", "Score"),
				func(_ *frameworkruntime.Registry, profile *schedulerapi.KubeSchedulerProfile) {
					profile.PercentageOfNodesToScore = tt.profilePercentage
				},
			}

			schedFwk, err := tf.NewFramework(ctx, registerPlugins, "default-scheduler",
				frameworkruntime.WithSnapshotSharedLister(snapshot),
				frameworkruntime.WithPodNominator(internalqueue.NewTestQueue(ctx, nil)),
				frameworkruntime.WithExtenders(tt.extenders),
				frameworkruntime.WithParallelism(1),
			)
			if err != nil {
				t.Fatalf("Failed to create framework: %v", err)
			}

			algo, err := NewSchedulingAlgorithm(snapshot, internalcache.New(ctx, nil, true, false), tt.opts...)
			if err != nil {
				t.Fatalf("Failed to create algorithm: %v", err)
			}
			podInfo, err := framework.NewPodInfo(pod)
			if err != nil {
				t.Fatalf("Failed to create PodInfo: %v", err)
			}
			queuedPodInfo := &framework.QueuedPodInfo{PodInfo: podInfo}

			res, err := algo.SchedulePod(ctx, schedFwk, framework.NewCycleState(), queuedPodInfo)
			if err != nil {
				t.Fatalf("SchedulePod failed: %v", err)
			}
			if got := counter.filtered.Load(); got != tt.wantFilteredNodes {
				t.Errorf("filtered nodes = %d, want %d", got, tt.wantFilteredNodes)
			}
			if res.FeasibleNodes != tt.wantFeasibleNodes {
				t.Errorf("FeasibleNodes = %d, want %d", res.FeasibleNodes, tt.wantFeasibleNodes)
			}
			if got := counter.scored.Load(); got != tt.wantScoredNodes {
				t.Errorf("scored nodes = %d, want %d", got, tt.wantScoredNodes)
			}
			if tt.wantSuggestedHost != "" && res.SuggestedHost != tt.wantSuggestedHost {
				t.Errorf("SuggestedHost = %q, want %q", res.SuggestedHost, tt.wantSuggestedHost)
			}
		})
	}
}

// TestSchedulePodOpportunisticBatching verifies that opportunistic batching continues to
// reuse hints across consecutive cycles for the default algorithm and does not score or
// fail when WithFirstFit is enabled.
func TestSchedulePodOpportunisticBatching(t *testing.T) {
	rejectNode1Extender := &tf.FakeExtender{
		ExtenderName: "RejectNode1Extender",
		Predicates: []tf.FitPredicate{
			func(_ *v1.Pod, node fwk.NodeInfo) *fwk.Status {
				if node.Node().Name == "node1" {
					return fwk.NewStatus(fwk.Unschedulable, "rejected by extender")
				}
				return fwk.NewStatus(fwk.Success)
			},
		},
	}

	tests := []struct {
		name                string
		nodeCPU             string
		opts                []AlgorithmOption
		extenders           []fwk.Extender
		wantEvaluatedPerPod []int
		wantTotalScored     int32
		wantScheduledHosts  sets.Set[string]
	}{
		{
			name:    "default algorithm reuses batch hints across consecutive cycles",
			nodeCPU: "1",
			// Pod 0 filters and scores all 3 nodes; pods 1 and 2 each consume a cached hint
			// after the previously chosen node fills up, evaluating 1 node and skipping scoring.
			wantEvaluatedPerPod: []int{3, 1, 1},
			wantTotalScored:     3,
			wantScheduledHosts:  sets.New("node1", "node2", "node3"),
		},
		{
			name:    "default algorithm rescores last chosen node when still feasible",
			nodeCPU: "2",
			// Pod 0 scores all 3 nodes; pods 1 and 2 each rescore only the previously chosen
			// node (3 + 1 + 1 = 5) and pick an unallocated node via the batch hint.
			wantEvaluatedPerPod: []int{3, 1, 1},
			wantTotalScored:     5,
			wantScheduledHosts:  sets.New("node1", "node2", "node3"),
		},
		{
			name:                "first fit schedules consecutive pods without scoring when batching is enabled",
			nodeCPU:             "1",
			opts:                []AlgorithmOption{WithFirstFit()},
			wantEvaluatedPerPod: []int{1, 1, 1},
			wantTotalScored:     0,
			wantScheduledHosts:  sets.New("node1", "node2", "node3"),
		},
		{
			name:                "first fit with filter extender schedules consecutive pods without scoring when batching is enabled",
			nodeCPU:             "1",
			opts:                []AlgorithmOption{WithFirstFit()},
			extenders:           []fwk.Extender{rejectNode1Extender},
			wantEvaluatedPerPod: []int{3, 3},
			wantTotalScored:     0,
			wantScheduledHosts:  sets.New("node2", "node3"),
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, feature.DefaultFeatureGate, features.OpportunisticBatching, true)
			logger, ctx := ktesting.NewTestContext(t)

			cache := internalcache.New(ctx, nil, false, false)
			for _, name := range []string{"node1", "node2", "node3"} {
				node := st.MakeNode().Name(name).Capacity(map[v1.ResourceName]string{v1.ResourceCPU: tt.nodeCPU}).Obj()
				cache.AddNode(logger, node)
			}
			snapshot := internalcache.NewEmptySnapshot()
			if err := cache.UpdateSnapshot(logger, snapshot); err != nil {
				t.Fatalf("Failed to update snapshot: %v", err)
			}

			counter := &countingPlugin{}
			registerPlugins := []tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
				tf.RegisterPluginAsExtensions(noderesources.Name, frameworkruntime.FactoryAdapter(plfeature.Features{}, noderesources.NewFit), "PreFilter", "Filter", "Score"),
				tf.RegisterScorePlugin(counter.Name(), func(context.Context, runtime.Object, fwk.Handle) (fwk.Plugin, error) {
					return counter, nil
				}, 1),
			}

			schedFwk, err := tf.NewFramework(ctx, registerPlugins, "default-scheduler",
				frameworkruntime.WithSnapshotSharedLister(snapshot),
				frameworkruntime.WithPodNominator(internalqueue.NewTestQueue(ctx, nil)),
				frameworkruntime.WithExtenders(tt.extenders),
				frameworkruntime.WithParallelism(1),
			)
			if err != nil {
				t.Fatalf("Failed to create framework: %v", err)
			}

			var cycle int64
			algoOpts := append(slices.Clone(tt.opts), WithCurrentCycleProvider(func() int64 { return cycle }))
			algo, err := NewSchedulingAlgorithm(snapshot, cache, algoOpts...)
			if err != nil {
				t.Fatalf("Failed to create algorithm: %v", err)
			}

			var gotEvaluated []int
			gotHosts := sets.New[string]()
			for i := range len(tt.wantEvaluatedPerPod) {
				cycle = int64(i + 1)
				pod := st.MakePod().
					Name(fmt.Sprintf("pod-%d", i)).
					UID(fmt.Sprintf("pod-%d", i)).
					Namespace(v1.NamespaceDefault).
					SchedulerName("default-scheduler").
					Req(map[v1.ResourceName]string{v1.ResourceCPU: "1"}).
					Obj()

				sig := schedFwk.SignPod(ctx, pod)
				if len(tt.extenders) == 0 && len(sig) == 0 {
					t.Fatal("SignPod returned empty signature, want batchable pod")
				}

				podInfo, err := framework.NewPodInfo(pod)
				if err != nil {
					t.Fatalf("Failed to create PodInfo: %v", err)
				}
				queuedPodInfo := &framework.QueuedPodInfo{
					PodInfo:      podInfo,
					PodSignature: sig,
				}

				res, err := algo.SchedulePod(ctx, schedFwk, framework.NewCycleState(), queuedPodInfo)
				if err != nil {
					t.Fatalf("SchedulePod(pod-%d) failed: %v", i, err)
				}
				gotEvaluated = append(gotEvaluated, res.EvaluatedNodes)
				gotHosts.Insert(res.SuggestedHost)

				if _, status := algo.AssumeAndReserveInCache(ctx, framework.NewCycleState(), schedFwk, queuedPodInfo, res); !status.IsSuccess() {
					t.Fatalf("AssumeAndReserveInCache(pod-%d) failed: %v", i, status.AsError())
				}
				if err := cache.UpdateSnapshot(logger, snapshot); err != nil {
					t.Fatalf("UpdateSnapshot(pod-%d) failed: %v", i, err)
				}
			}

			if diff := cmp.Diff(tt.wantEvaluatedPerPod, gotEvaluated); diff != "" {
				t.Errorf("EvaluatedNodes per pod (-want,+got):\n%s", diff)
			}
			if got := counter.scored.Load(); got != tt.wantTotalScored {
				t.Errorf("total scored nodes = %d, want %d", got, tt.wantTotalScored)
			}
			if diff := cmp.Diff(tt.wantScheduledHosts, gotHosts); diff != "" {
				t.Errorf("scheduled hosts (-want,+got):\n%s", diff)
			}
		})
	}
}

// TestSchedulePodWithRankNodesBatching schedules pods that share a signature one after another within
// one PodGroup scheduling cycle and checks how opportunistic batching reuses ranked nodes for them.
func TestSchedulePodWithRankNodesBatching(t *testing.T) {
	featuregatetesting.SetFeatureGatesDuringTest(t, feature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
		features.GenericWorkload:       true,
		features.OpportunisticBatching: true,
	})
	logger, ctx := ktesting.NewTestContext(t)

	allNodes := sets.New("node1", "node2", "node3", "node4")
	plugin := &rankNodesTestPlugin{
		name:          names.DefaultPreemption,
		ranksByNode:   map[string]int{"node1": 0, "node2": 1, "node3": 1, "node4": 2},
		scoresByNode:  map[string]int64{"node1": 10, "node2": 50, "node3": 90, "node4": 100},
		rejectedNodes: sets.New[string](),
	}

	cache := internalcache.New(ctx, nil, true, false)
	for _, name := range sets.List(allNodes) {
		cache.AddNode(logger, st.MakeNode().Name(name).Obj())
	}
	snapshot := internalcache.NewEmptySnapshot()
	if err := cache.UpdateSnapshot(logger, snapshot); err != nil {
		t.Fatalf("Failed to update snapshot: %v", err)
	}
	registry := frameworkruntime.Registry{
		queuesort.Name:     queuesort.New,
		defaultbinder.Name: defaultbinder.New,
		plugin.name: func(ctx context.Context, obj runtime.Object, handle fwk.Handle) (fwk.Plugin, error) {
			return plugin, nil
		},
	}
	enabled := schedulerapi.PluginSet{Enabled: []schedulerapi.Plugin{{Name: plugin.name, Weight: 1}}}
	profileCfg := schedulerapi.KubeSchedulerProfile{
		SchedulerName: "default-scheduler",
		Plugins: &schedulerapi.Plugins{
			QueueSort:          schedulerapi.PluginSet{Enabled: []schedulerapi.Plugin{{Name: queuesort.Name}}},
			Filter:             enabled,
			Score:              enabled,
			Reserve:            enabled,
			PodGroupPostFilter: enabled,
			Bind:               schedulerapi.PluginSet{Enabled: []schedulerapi.Plugin{{Name: defaultbinder.Name}}},
		},
	}
	schedFwk, err := frameworkruntime.NewFramework(ctx, registry, &profileCfg,
		frameworkruntime.WithSnapshotSharedLister(snapshot),
		frameworkruntime.WithPodNominator(internalqueue.NewTestQueue(ctx, nil)),
		frameworkruntime.WithParallelism(1),
		// The steps below depend on the cache surviving from one pod to the next.
		frameworkruntime.WithMaxBatchAge(time.Hour),
	)
	if err != nil {
		t.Fatalf("Failed to create framework: %v", err)
	}
	algo, err := NewSchedulingAlgorithm(snapshot, cache, WithCurrentCycleProvider(func() int64 { return 1 }))
	if err != nil {
		t.Fatalf("Failed to create algorithm: %v", err)
	}

	// Pods are never assumed here. A node that received one is rejected for the pods after it instead.
	steps := []struct {
		name string
		// prepare changes what the plugin returns from now on and reports changed ranks, as a plugin would.
		prepare  func()
		wantHost string
		// wantRankedNodes are the nodes that RankNodes was called with for the pod, if at all.
		wantRankedNodes sets.Set[string]
		// wantFilteredNodes are the nodes that Filter was called with for the pod, in that order.
		wantFilteredNodes []string
	}{
		{
			name:              "first pod evaluates the nodes of all ranks and takes the best of the lowest one",
			wantHost:          "node1",
			wantRankedNodes:   allNodes,
			wantFilteredNodes: []string{"node1", "node2", "node3", "node4"},
		},
		{
			name: "next rank is hinted without ranking the nodes again",
			prepare: func() {
				plugin.rejectedNodes.Insert("node1")
			},
			wantHost:          "node3",
			wantFilteredNodes: []string{"node1", "node3"},
		},
		{
			name:              "previous node that is still feasible with unchanged rank is rescored without calling RankNodes",
			wantHost:          "node3",
			wantFilteredNodes: []string{"node3", "node3"},
		},
		{
			name: "previous node that is still feasible after single-node invalidation is ranked together with the cached nodes",
			prepare: func() {
				plugin.ranksByNode["node3"] = 3
				schedFwk.InvalidateNodeRank("node3")
			},
			wantHost:          "node2",
			wantRankedNodes:   sets.New("node2", "node3", "node4"),
			wantFilteredNodes: []string{"node3", "node2"},
		},
		{
			name: "new rank of a node other than the previous one makes the pod start over",
			prepare: func() {
				plugin.rejectedNodes.Insert("node2")
				plugin.ranksByNode["node4"] = 0
				schedFwk.InvalidateNodeRanks()
			},
			wantHost:          "node4",
			wantRankedNodes:   allNodes,
			wantFilteredNodes: []string{"node1", "node4", "node2", "node3"},
		},
	}

	for i, step := range steps {
		if step.prepare != nil {
			step.prepare()
		}
		plugin.rankNodesInvoked, plugin.rankInputOrder, plugin.filteredNodes, plugin.scoredNodes = false, nil, nil, nil

		podName := fmt.Sprintf("pod%d", i+1)
		podInfo, err := framework.NewPodInfo(st.MakePod().Name(podName).Namespace("default").UID(podName).Obj())
		if err != nil {
			t.Fatalf("%s: failed to create PodInfo: %v", step.name, err)
		}
		queuedPodInfo := &framework.QueuedPodInfo{PodInfo: podInfo, PodSignature: fwk.PodSignature("sig")}

		res, err := algo.SchedulePod(ctx, schedFwk, newPodGroupCycleState(), queuedPodInfo)
		if err != nil {
			t.Fatalf("%s: SchedulePod failed: %v", step.name, err)
		}
		if res.SuggestedHost != step.wantHost {
			t.Errorf("%s: SuggestedHost = %q, want %q", step.name, res.SuggestedHost, step.wantHost)
		}
		var gotRankedNodes sets.Set[string]
		if plugin.rankNodesInvoked {
			gotRankedNodes = sets.New(plugin.rankInputOrder...)
		}
		if diff := cmp.Diff(step.wantRankedNodes, gotRankedNodes); diff != "" {
			t.Errorf("%s: unexpected nodes passed to RankNodes (-want, +got):\n%s", step.name, diff)
		}
		if diff := cmp.Diff(step.wantFilteredNodes, plugin.filteredNodes); diff != "" {
			t.Errorf("%s: unexpected filteredNodes (-want, +got):\n%s", step.name, diff)
		}
	}
}

// TestSchedulePodWithRankNodesBackoff verifies that SchedulePod backs off keeping higher ranks
// after consecutive zero-hit rank_invalidated flushes (stopping Filter and Score at the lowest
// rank while still caching that rank) and resumes keeping higher ranks after a batch hit or
// explicit FlushBatch.
func TestSchedulePodWithRankNodesBackoff(t *testing.T) {
	setup := func(t *testing.T, nodeNames []string, ranks map[string]int, scores map[string]int64, withFilter bool) (
		context.Context, *SchedulingAlgorithm, framework.Framework, *rankNodesTestPlugin,
	) {
		t.Helper()
		featuregatetesting.SetFeatureGatesDuringTest(t, feature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
			features.GenericWorkload:       true,
			features.OpportunisticBatching: true,
		})
		logger, ctx := ktesting.NewTestContext(t)

		plugin := &rankNodesTestPlugin{
			name:          names.DefaultPreemption,
			ranksByNode:   ranks,
			scoresByNode:  scores,
			rejectedNodes: sets.New[string](),
		}
		cache := internalcache.New(ctx, nil, true, false)
		for _, name := range nodeNames {
			cache.AddNode(logger, st.MakeNode().Name(name).Obj())
		}
		snapshot := internalcache.NewEmptySnapshot()
		if err := cache.UpdateSnapshot(logger, snapshot); err != nil {
			t.Fatalf("Failed to update snapshot: %v", err)
		}
		registry := frameworkruntime.Registry{
			queuesort.Name:     queuesort.New,
			defaultbinder.Name: defaultbinder.New,
			plugin.name: func(ctx context.Context, obj runtime.Object, handle fwk.Handle) (fwk.Plugin, error) {
				return plugin, nil
			},
		}
		enabled := schedulerapi.PluginSet{Enabled: []schedulerapi.Plugin{{Name: plugin.name, Weight: 1}}}
		plugins := &schedulerapi.Plugins{
			QueueSort:          schedulerapi.PluginSet{Enabled: []schedulerapi.Plugin{{Name: queuesort.Name}}},
			Score:              enabled,
			Reserve:            enabled,
			PodGroupPostFilter: enabled,
			Bind:               schedulerapi.PluginSet{Enabled: []schedulerapi.Plugin{{Name: defaultbinder.Name}}},
		}
		if withFilter {
			plugins.Filter = enabled
		}
		profileCfg := schedulerapi.KubeSchedulerProfile{
			SchedulerName: "default-scheduler",
			Plugins:       plugins,
		}
		schedFwk, err := frameworkruntime.NewFramework(ctx, registry, &profileCfg,
			frameworkruntime.WithSnapshotSharedLister(snapshot),
			frameworkruntime.WithPodNominator(internalqueue.NewTestQueue(ctx, nil)),
			frameworkruntime.WithParallelism(1),
			frameworkruntime.WithMaxBatchAge(time.Hour),
		)
		if err != nil {
			t.Fatalf("Failed to create framework: %v", err)
		}
		algo, err := NewSchedulingAlgorithm(snapshot, cache, WithCurrentCycleProvider(func() int64 { return 1 }))
		if err != nil {
			t.Fatalf("Failed to create algorithm: %v", err)
		}
		return ctx, algo, schedFwk, plugin
	}

	t.Run("Filter and Score back off after consecutive zero-hit flushes and recover on hit or FlushBatch", func(t *testing.T) {
		nodeNames := []string{"node1", "node2", "node3", "node4", "node5", "node6"}
		allNodes := sets.New(nodeNames...)
		ranks := map[string]int{"node1": 0, "node2": 0, "node3": 1, "node4": 1, "node5": 2, "node6": 2}
		scores := map[string]int64{"node1": 60, "node2": 50, "node3": 90, "node4": 80, "node5": 100, "node6": 70}
		ctx, algo, schedFwk, plugin := setup(t, nodeNames, ranks, scores, true)

		steps := []struct {
			name              string
			prepare           func()
			wantHost          string
			wantRankedNodes   sets.Set[string]
			wantFilteredNodes sets.Set[string]
			wantScoredNodes   sets.Set[string]
		}{
			{
				name:              "pod1 seeds batch across all ranks",
				wantHost:          "node1",
				wantRankedNodes:   allNodes,
				wantFilteredNodes: allNodes,
				wantScoredNodes:   allNodes,
			},
			{
				name: "pod2 after first zero-hit rank_invalidated flush does not back off",
				prepare: func() {
					schedFwk.InvalidateNodeRanks()
				},
				wantHost:          "node1",
				wantRankedNodes:   allNodes,
				wantFilteredNodes: allNodes,
				wantScoredNodes:   allNodes,
			},
			{
				name: "pod3 after second consecutive zero-hit rank_invalidated flush backs off immediately",
				prepare: func() {
					schedFwk.InvalidateNodeRanks()
				},
				wantHost:          "node1",
				wantRankedNodes:   allNodes,
				wantFilteredNodes: sets.New("node1", "node2"),
				wantScoredNodes:   sets.New("node1", "node2"),
			},
			{
				name: "pod4 hits cached lowest-rank node and resets backoff",
				prepare: func() {
					plugin.rejectedNodes.Insert("node1")
				},
				wantHost:          "node2",
				wantFilteredNodes: sets.New("node1", "node2"),
			},
			{
				name: "pod5 keeps higher ranks again after backoff reset",
				prepare: func() {
					plugin.rejectedNodes.Insert("node2")
					schedFwk.InvalidateNodeRanks()
				},
				wantHost:          "node3",
				wantRankedNodes:   allNodes,
				wantFilteredNodes: allNodes,
				wantScoredNodes:   sets.New("node3", "node4", "node5", "node6"),
			},
			{
				name: "pod6 first zero-hit flush on rank 1 still keeps higher ranks",
				prepare: func() {
					schedFwk.InvalidateNodeRanks()
				},
				wantHost:          "node3",
				wantRankedNodes:   allNodes,
				wantFilteredNodes: allNodes,
				wantScoredNodes:   sets.New("node3", "node4", "node5", "node6"),
			},
			{
				name: "pod7 second consecutive zero-hit flush backs off to rank 1",
				prepare: func() {
					schedFwk.InvalidateNodeRanks()
				},
				wantHost:          "node3",
				wantRankedNodes:   allNodes,
				wantFilteredNodes: sets.New("node1", "node2", "node3", "node4"),
				wantScoredNodes:   sets.New("node3", "node4"),
			},
			{
				name: "pod8 after explicit FlushBatch keeps higher ranks again",
				prepare: func() {
					schedFwk.FlushBatch()
				},
				wantHost:          "node3",
				wantRankedNodes:   allNodes,
				wantFilteredNodes: allNodes,
				wantScoredNodes:   sets.New("node3", "node4", "node5", "node6"),
			},
		}

		for i, step := range steps {
			if step.prepare != nil {
				step.prepare()
			}
			plugin.rankNodesInvoked, plugin.rankInputOrder, plugin.filteredNodes, plugin.scoredNodes = false, nil, nil, nil

			podName := fmt.Sprintf("pod%d", i+1)
			podInfo, err := framework.NewPodInfo(st.MakePod().Name(podName).Namespace("default").UID(podName).Obj())
			if err != nil {
				t.Fatalf("%s: failed to create PodInfo: %v", step.name, err)
			}
			queuedPodInfo := &framework.QueuedPodInfo{PodInfo: podInfo, PodSignature: fwk.PodSignature("sig")}

			res, err := algo.SchedulePod(ctx, schedFwk, newPodGroupCycleState(), queuedPodInfo)
			if err != nil {
				t.Fatalf("%s: SchedulePod failed: %v", step.name, err)
			}
			if res.SuggestedHost != step.wantHost {
				t.Errorf("%s: SuggestedHost = %q, want %q", step.name, res.SuggestedHost, step.wantHost)
			}
			var gotRanked sets.Set[string]
			if plugin.rankNodesInvoked {
				gotRanked = sets.New(plugin.rankInputOrder...)
			}
			if diff := cmp.Diff(step.wantRankedNodes, gotRanked); diff != "" {
				t.Errorf("%s: unexpected RankNodes inputs (-want, +got):\n%s", step.name, diff)
			}
			var gotFiltered sets.Set[string]
			if len(plugin.filteredNodes) > 0 {
				gotFiltered = sets.New(plugin.filteredNodes...)
			}
			if diff := cmp.Diff(step.wantFilteredNodes, gotFiltered); diff != "" {
				t.Errorf("%s: unexpected filteredNodes (-want, +got):\n%s", step.name, diff)
			}
			var gotScored sets.Set[string]
			if len(plugin.scoredNodes) > 0 {
				gotScored = sets.New(plugin.scoredNodes...)
			}
			if diff := cmp.Diff(step.wantScoredNodes, gotScored); diff != "" {
				t.Errorf("%s: unexpected scoredNodes (-want, +got):\n%s", step.name, diff)
			}
		}
	})

	t.Run("Score trims to lowest rank during backoff when no Filter plugins are configured", func(t *testing.T) {
		nodeNames := []string{"node1", "node2", "node3", "node4"}
		allNodes := sets.New(nodeNames...)
		ranks := map[string]int{"node1": 0, "node2": 0, "node3": 1, "node4": 1}
		scores := map[string]int64{"node1": 60, "node2": 50, "node3": 90, "node4": 80}
		ctx, algo, schedFwk, plugin := setup(t, nodeNames, ranks, scores, false)

		steps := []struct {
			name            string
			prepare         func()
			wantHost        string
			wantRankedNodes sets.Set[string]
			wantScoredNodes sets.Set[string]
		}{
			{
				name:            "pod1 scores all ranks",
				wantHost:        "node1",
				wantRankedNodes: allNodes,
				wantScoredNodes: allNodes,
			},
			{
				name: "pod2 after first zero-hit flush still scores all ranks",
				prepare: func() {
					schedFwk.InvalidateNodeRanks()
				},
				wantHost:        "node1",
				wantRankedNodes: allNodes,
				wantScoredNodes: allNodes,
			},
			{
				name: "pod3 after second zero-hit flush scores only lowest rank",
				prepare: func() {
					schedFwk.InvalidateNodeRanks()
				},
				wantHost:        "node1",
				wantRankedNodes: allNodes,
				wantScoredNodes: sets.New("node1", "node2"),
			},
			{
				name:            "pod4 hits cached lowest-rank batch and resets backoff",
				wantHost:        "node1",
				wantScoredNodes: sets.New("node1"),
			},
			{
				name: "pod5 scores all ranks again after reset",
				prepare: func() {
					schedFwk.InvalidateNodeRanks()
				},
				wantHost:        "node1",
				wantRankedNodes: allNodes,
				wantScoredNodes: allNodes,
			},
		}

		for i, step := range steps {
			if step.prepare != nil {
				step.prepare()
			}
			plugin.rankNodesInvoked, plugin.rankInputOrder, plugin.scoredNodes = false, nil, nil

			podName := fmt.Sprintf("pod%d", i+1)
			podInfo, err := framework.NewPodInfo(st.MakePod().Name(podName).Namespace("default").UID(podName).Obj())
			if err != nil {
				t.Fatalf("%s: failed to create PodInfo: %v", step.name, err)
			}
			queuedPodInfo := &framework.QueuedPodInfo{PodInfo: podInfo, PodSignature: fwk.PodSignature("sig")}

			res, err := algo.SchedulePod(ctx, schedFwk, newPodGroupCycleState(), queuedPodInfo)
			if err != nil {
				t.Fatalf("%s: SchedulePod failed: %v", step.name, err)
			}
			if res.SuggestedHost != step.wantHost {
				t.Errorf("%s: SuggestedHost = %q, want %q", step.name, res.SuggestedHost, step.wantHost)
			}
			var gotRanked sets.Set[string]
			if plugin.rankNodesInvoked {
				gotRanked = sets.New(plugin.rankInputOrder...)
			}
			if diff := cmp.Diff(step.wantRankedNodes, gotRanked); diff != "" {
				t.Errorf("%s: unexpected RankNodes inputs (-want, +got):\n%s", step.name, diff)
			}
			var gotScored sets.Set[string]
			if len(plugin.scoredNodes) > 0 {
				gotScored = sets.New(plugin.scoredNodes...)
			}
			if diff := cmp.Diff(step.wantScoredNodes, gotScored); diff != "" {
				t.Errorf("%s: unexpected scoredNodes (-want, +got):\n%s", step.name, diff)
			}
		}
	})
}
