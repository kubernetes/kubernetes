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
	"testing"

	v1 "k8s.io/api/core/v1"
	"k8s.io/apiserver/pkg/util/feature"
	"k8s.io/client-go/informers"
	"k8s.io/client-go/kubernetes/fake"
	"k8s.io/client-go/tools/events"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	"k8s.io/klog/v2/ktesting"
	"k8s.io/kubernetes/pkg/features"
	"k8s.io/kubernetes/pkg/scheduler/framework"
	"k8s.io/kubernetes/pkg/scheduler/profile"
	st "k8s.io/kubernetes/pkg/scheduler/testing"
)

// TestDefaultProfileSchedulingScope guards scope-based optimizations of workload-aware preemption
// for typical gang pods: a default Filter or Reserve plugin that is active for such pods and doesn't
// report a scope would make every pod global and silently disable those optimizations.
func TestDefaultProfileSchedulingScope(t *testing.T) {
	tests := []struct {
		name  string
		gates featuregatetesting.FeatureOverrides
	}{
		{
			name:  "feature gates of the GangPreemptionHeroWorkload scheduler_perf test case",
			gates: featuregatetesting.FeatureOverrides{features.GenericWorkload: true},
		},
		{
			name: "workload-aware scheduling feature gates",
			gates: featuregatetesting.FeatureOverrides{
				features.GenericWorkload:                  true,
				features.TopologyAwareWorkloadScheduling:  true,
				features.CompositePodGroup:                true,
				features.DRAPreemption:                    true,
				features.InterPodAffinityHostnameFastPath: true,
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGatesDuringTest(t, feature.DefaultFeatureGate, tt.gates)
			_, ctx := ktesting.NewTestContext(t)
			client := fake.NewClientset()
			eventBroadcaster := events.NewBroadcaster(&events.EventSinkImpl{Interface: client.EventsV1()})
			sched, err := New(ctx, client, informers.NewSharedInformerFactory(client, 0), nil, profile.NewRecorderFactory(eventBroadcaster))
			if err != nil {
				t.Fatalf("Failed to create scheduler: %v", err)
			}
			schedFwk, ok := sched.Profiles[v1.DefaultSchedulerName]
			if !ok {
				t.Fatalf("Default profile %q not found", v1.DefaultSchedulerName)
			}

			pod := st.MakePod().Name("gang-pod").Namespace("ns").UID("gang-pod").PodGroupName("gang").Priority(1000).
				Req(map[v1.ResourceName]string{v1.ResourceCPU: "2800m", v1.ResourceMemory: "100Mi"}).
				ContainerPort([]v1.ContainerPort{{ContainerPort: 80, HostPort: 9000}}).Obj()
			state := framework.NewCycleState()
			if _, status, _ := schedFwk.RunPreFilterPlugins(ctx, state, pod); !status.IsSuccess() {
				t.Fatalf("RunPreFilterPlugins failed: %v", status)
			}
			if got := state.GetSchedulingScope(); !got.IsNodeLocal() {
				t.Errorf("Scheduling scope of a pod with only resource requests and a host port = %+v, want node-local; skipped plugins: %v", got, state.GetSkipFilterPlugins())
			}
		})
	}
}
