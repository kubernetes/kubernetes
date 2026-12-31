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

package topologyawarescheduling

import (
	"fmt"
	"testing"

	v1 "k8s.io/api/core/v1"
	schedulingapi "k8s.io/api/scheduling/v1beta1"
	"k8s.io/apimachinery/pkg/util/sets"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/client-go/ktesting"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	"k8s.io/kubernetes/pkg/features"
	"k8s.io/kubernetes/pkg/scheduler"
	st "k8s.io/kubernetes/pkg/scheduler/testing"
	schedulerutils "k8s.io/kubernetes/test/integration/scheduler"
	stepsframework "k8s.io/kubernetes/test/integration/scheduler/podgroup/stepsframework"
	testutils "k8s.io/kubernetes/test/integration/util"
)

func makeGangPodGroup(podGroupName, topologyKey string, minCount int32) *schedulingapi.PodGroup {
	return st.MakePodGroup().Name(podGroupName).WorkloadRef("workload", "t1").TopologyKey(topologyKey).MinCount(minCount).Priority(100).Obj()
}

func makeGangPodGroupWithPriority(podGroupName, topologyKey string, minCount int32, priority int32) *schedulingapi.PodGroup {
	return st.MakePodGroup().Name(podGroupName).WorkloadRef("workload", "t1").TopologyKey(topologyKey).MinCount(minCount).Priority(priority).Obj()
}

func makeBasicPodGroup(podGroupName, topologyKey string) *schedulingapi.PodGroup {
	return st.MakePodGroup().Name(podGroupName).WorkloadRef("workload", "t1").BasicPolicy().TopologyKey(topologyKey).Priority(100).Obj()
}

func makeNode(nodeName, rackLabel, zoneLabel string) *v1.Node {
	return makeNodeWithCPU(nodeName, rackLabel, zoneLabel, "2")
}

func makeNodeWithCPU(nodeName, rackLabel, zoneLabel, cpu string) *v1.Node {
	return st.MakeNode().Name(nodeName).Label("rack", rackLabel).Label("zone", zoneLabel).Capacity(map[v1.ResourceName]string{v1.ResourceCPU: cpu}).Obj()
}

func makePod(podName, podGroupName string) *v1.Pod {
	return makePodWithCPU(podName, podGroupName, "1")
}

func makePodWithCPU(podName, podGroupName, cpu string) *v1.Pod {
	return st.MakePod().Name(podName).Req(map[v1.ResourceName]string{v1.ResourceCPU: cpu}).Container("image").
		PodGroupName(podGroupName).Priority(100).ZeroTerminationGracePeriod().Obj()
}

func makePodWithPriority(podName, podGroupName string, priority int32) *v1.Pod {
	return st.MakePod().Name(podName).Req(map[v1.ResourceName]string{v1.ResourceCPU: "1"}).Container("image").
		PodGroupName(podGroupName).Priority(priority).ZeroTerminationGracePeriod().Obj()
}

// makeAssignedPod creates a pre-existing pod assigned to a node in the cluster
func makeAssignedPod(podName, nodeName, consumedCPU string) *v1.Pod {
	return st.MakePod().Name(podName).Node(nodeName).Req(map[v1.ResourceName]string{v1.ResourceCPU: consumedCPU}).Container("image").Priority(100).ZeroTerminationGracePeriod().Obj()
}

func makeAssignedPodWithPriority(podName, nodeName, consumedCPU string, priority int32) *v1.Pod {
	return st.MakePod().Name(podName).Node(nodeName).Req(map[v1.ResourceName]string{v1.ResourceCPU: consumedCPU}).Container("image").Priority(priority).ZeroTerminationGracePeriod().Obj()
}

// makeLargePod creates a pod that consumes all resources of a single node
func makeLargePod(podName, podGroupName string) *v1.Pod {
	return st.MakePod().Name(podName).Req(map[v1.ResourceName]string{v1.ResourceCPU: "2"}).Container("image").
		PodGroupName(podGroupName).Priority(100).Obj()
}

// makeUnfittablePod creates a pod that requests more resources than available on a single node
func makeUnfittablePod(podName, podGroupName string) *v1.Pod {
	return st.MakePod().Name(podName).Req(map[v1.ResourceName]string{v1.ResourceCPU: "3"}).Container("image").
		PodGroupName(podGroupName).Priority(100).Obj()
}

type scenario struct {
	name  string
	steps []stepsframework.Step
}

func TestTopologyAwareSchedulingWithGangPolicy(t *testing.T) {
	tests := []scenario{
		{
			name: "gang schedules on a single rack, when only one feasible rack is available",
			steps: []stepsframework.Step{
				{
					Name: "Create nodes in multiple zones and racks. Racks 1 and 2 can fit 3 pods",
					CreateNodes: []*v1.Node{
						makeNode("node1-rack1", "rack-1", "zone-1"),
						makeNode("node2-rack1", "rack-1", "zone-1"),
						makeNode("node3-rack1", "rack-1", "zone-1"),
						makeNode("node4-rack2", "rack-2", "zone-1"),
						makeNode("node5-rack2", "rack-2", "zone-1"),
						makeNode("node6-zone2", "rack-3", "zone-2"),
					},
				},
				{
					Name: "Create an assigned pod in rack2, making rack2 unable to fit 3 additional pods",
					CreatePods: []*v1.Pod{
						makeAssignedPod("existing1", "node4-rack2", "2"),
					},
				},
				{
					Name:           "Create the PodGroup object (Gang with minCount=3) that should be scheduled on one rack",
					CreatePodGroup: makeGangPodGroup("pg1", "rack", 3),
				},
				{
					Name: "Create all pods belonging to the podgroup",
					CreatePods: []*v1.Pod{
						makePod("p1", "pg1"),
						makePod("p2", "pg1"),
						makePod("p3", "pg1"),
					},
				},
				{
					Name:                 "Verify the entire gang is now scheduled",
					WaitForPodsScheduled: []string{"p1", "p2", "p3"},
				},
				{
					Name: "Verify all pods scheduled on rack1",
					VerifyAssignments: &stepsframework.VerifyAssignments{
						Pods:  []string{"p1", "p2", "p3"},
						Nodes: sets.New("node1-rack1", "node2-rack1", "node3-rack1"),
					},
				},
			},
		},
		{
			name: "gang remains pending when no feasible resources are found",
			steps: []stepsframework.Step{
				{
					Name: "Create nodes in multiple zones and racks",
					CreateNodes: []*v1.Node{
						makeNode("node1-rack1", "rack-1", "zone-1"),
						makeNode("node2-rack1", "rack-1", "zone-1"),
						makeNode("node3-rack2", "rack-2", "zone-1"),
						makeNode("node4-zone2", "rack-3", "zone-2"),
					},
				},
				{
					Name:           "Create the PodGroup object (Gang with minCount=3) that should be scheduled on one rack",
					CreatePodGroup: makeGangPodGroup("pg1", "rack", 3),
				},
				{
					Name: "Create all pods belonging to the podgroup, requesting more resources in total than available in any rack",
					CreatePods: []*v1.Pod{
						makeLargePod("p1", "pg1"),
						makeLargePod("p2", "pg1"),
						makeLargePod("p3", "pg1"),
					},
				},
				{
					Name:                     "Verify the entire gang becomes unschedulable",
					WaitForPodsUnschedulable: []string{"p1", "p2", "p3"},
				},
			},
		},
		{
			name: "gang remains pending when resources are consumed by existing pods",
			steps: []stepsframework.Step{
				{
					Name: "Create nodes in a rack",
					CreateNodes: []*v1.Node{
						makeNode("node1-rack1", "rack-1", "zone-1"),
						makeNode("node2-rack1", "rack-1", "zone-1"),
						makeNode("node3-rack1", "rack-1", "zone-1"),
					},
				},
				{
					Name: "Create assigned pods in rack1, making rack1 unable to fit 3 additional pods",
					CreatePods: []*v1.Pod{
						makeAssignedPod("existing1", "node1-rack1", "2"),
						makeAssignedPod("existing2", "node3-rack1", "2"),
					},
				},
				{
					Name:           "Create the PodGroup object (Gang with minCount=3) that should be scheduled on one rack",
					CreatePodGroup: makeGangPodGroup("pg1", "rack", 3),
				},
				{
					Name: "Create all pods belonging to the podgroup, requesting more resources in total than available in any rack",
					CreatePods: []*v1.Pod{
						makePod("p1", "pg1"),
						makePod("p2", "pg1"),
						makePod("p3", "pg1"),
					},
				},
				{
					Name:                     "Verify the entire gang becomes unschedulable",
					WaitForPodsUnschedulable: []string{"p1", "p2", "p3"},
				},
				{
					Name:       "Delete a pod in rack1 to free up resources",
					DeletePods: []string{"existing1"},
				},
				{
					Name:                 "Verify the entire gang is now scheduled",
					WaitForPodsScheduled: []string{"p1", "p2", "p3"},
				},
			},
		},
		{
			name: "gang uses pod group preemption when resources are consumed by lower priority existing pods",
			steps: []stepsframework.Step{
				{
					Name: "Create nodes in a rack",
					CreateNodes: []*v1.Node{
						makeNode("node1-rack1", "rack-1", "zone-1"),
						makeNode("node2-rack1", "rack-1", "zone-1"),
						makeNode("node3-rack1", "rack-1", "zone-1"),
					},
				},
				{
					Name: "Create assigned pods in rack1, making rack1 unable to fit 3 additional pods",
					CreatePods: []*v1.Pod{
						makeAssignedPod("existing1", "node1-rack1", "2"),
						makeAssignedPod("existing2", "node3-rack1", "2"),
					},
				},
				{
					Name:           "Create the PodGroup object (Gang with minCount=3) that should be scheduled on one rack",
					CreatePodGroup: makeGangPodGroupWithPriority("pg1", "rack", 3, 200),
				},
				{
					Name: "Create all pods belonging to the podgroup, requesting more resources in total than available in any rack",
					CreatePods: []*v1.Pod{
						makePodWithPriority("p1", "pg1", 200),
						makePodWithPriority("p2", "pg1", 200),
						makePodWithPriority("p3", "pg1", 200),
					},
				},
				{
					Name:                 "Verify the entire gang is scheduled",
					WaitForPodsScheduled: []string{"p1", "p2", "p3"},
				},
				{
					Name: "Verify that one low prio pod is removed",
					WaitForAnyPodsRemoved: &stepsframework.WaitForAnyPodsRemoved{
						Pods:       []string{"existing1", "existing2"},
						NumRemoved: 1,
					},
				},
			},
		},
		{
			name: "gang uses preemption and schedules on a single rack, choosing placement with the highest score",
			steps: []stepsframework.Step{
				{
					Name: "Create nodes in multiple zones and racks",
					CreateNodes: []*v1.Node{
						makeNode("node1-rack1", "rack-1", "zone-1"),
						makeNode("node2-rack1", "rack-1", "zone-1"),
						makeNode("node3-rack2", "rack-2", "zone-2"),
						makeNode("node4-rack2", "rack-2", "zone-2"),
						makeNode("node5-rack2", "rack-2", "zone-2"),
						makeNode("node6-rack3", "rack-3", "zone-2"),
					},
				},
				{
					Name: "Create low-priority assigned pods making rack1 and rack2 unable to fit 3 additional pods without preemption",
					CreatePods: []*v1.Pod{
						makeAssignedPodWithPriority("low1-rack1", "node1-rack1", "2", 10),
						makeAssignedPodWithPriority("low1-rack2", "node3-rack2", "2", 10),
						makeAssignedPodWithPriority("low2-rack2", "node4-rack2", "2", 10),
					},
				},
				{
					Name:           "Create the PodGroup object (Gang with minCount=3) that should be scheduled on one rack",
					CreatePodGroup: makeGangPodGroupWithPriority("pg1", "rack", 3, 200),
				},
				{
					Name: "Create all high-priority pods belonging to the podgroup. Preemption occurs, and rack1 scores higher than rack2",
					CreatePods: []*v1.Pod{
						makePodWithPriority("p1", "pg1", 200),
						makePodWithPriority("p2", "pg1", 200),
						makePodWithPriority("p3", "pg1", 200),
					},
				},
				{
					Name:                 "Verify the entire gang is now scheduled",
					WaitForPodsScheduled: []string{"p1", "p2", "p3"},
				},
				{
					Name:               "Verify that low prio victim pod on rack1 is removed",
					WaitForPodsRemoved: []string{"low1-rack1"},
				},
				{
					// Scoring results: PodGroupPodsCount will score the same for rack1 and rack2,
					// and NodeResourcesFit with default strategy MostAllocated will score higher on rack1 (3/4 = 75% vs 3/6 = 50%).
					Name: "Verify all pods scheduled on rack1",
					VerifyAssignments: &stepsframework.VerifyAssignments{
						Pods:  []string{"p1", "p2", "p3"},
						Nodes: sets.New("node1-rack1", "node2-rack1"),
					},
				},
			},
		},
		{
			name: "gang uses preemption and schedules on a single rack, choosing placement with highest allocation percentage with pre-existing pods in cluster",
			steps: []stepsframework.Step{
				{
					Name: "Create nodes in multiple zones and racks",
					CreateNodes: []*v1.Node{
						makeNode("node1-rack1", "rack-1", "zone-1"),
						makeNode("node2-rack1", "rack-1", "zone-1"),
						makeNode("node3-rack2", "rack-2", "zone-2"),
						makeNode("node4-rack2", "rack-2", "zone-2"),
						makeNode("node5-rack2", "rack-2", "zone-2"),
						makeNode("node6-rack3", "rack-3", "zone-2"),
						makeNode("node7-rack3", "rack-3", "zone-2"),
						makeNode("node8-rack3", "rack-3", "zone-2"),
						makeNode("node9-rack4", "rack-4", "zone-2"),
					},
				},
				{
					Name: "Create pre-existing high-priority pods and low-priority victim pods forcing preemption across racks",
					CreatePods: []*v1.Pod{
						makeAssignedPodWithPriority("existing1", "node3-rack2", "2", 200),
						makeAssignedPodWithPriority("existing2", "node8-rack3", "1", 200),
						makeAssignedPodWithPriority("low1-rack1", "node1-rack1", "2", 10),
						makeAssignedPodWithPriority("low1-rack2", "node4-rack2", "2", 10),
						makeAssignedPodWithPriority("low1-rack3", "node6-rack3", "2", 10),
						makeAssignedPodWithPriority("low2-rack3", "node8-rack3", "1", 10),
					},
				},
				{
					Name:           "Create the PodGroup object (Gang with minCount=3) that should be scheduled on one rack",
					CreatePodGroup: makeGangPodGroupWithPriority("pg1", "rack", 3, 200),
				},
				{
					Name: "Create all high-priority pods belonging to the podgroup",
					CreatePods: []*v1.Pod{
						makePodWithPriority("p1", "pg1", 200),
						makePodWithPriority("p2", "pg1", 200),
						makePodWithPriority("p3", "pg1", 200),
					},
				},
				{
					Name:                 "Verify the entire gang is now scheduled",
					WaitForPodsScheduled: []string{"p1", "p2", "p3"},
				},
				{
					Name:               "Verify that low prio victim pod on rack2 is removed",
					WaitForPodsRemoved: []string{"low1-rack2"},
				},
				// Allocation fractions in racks after preemption (max allocation for MostAllocated strategy):
				// - rack1: (0 + 3)/4 = 0.75
				// - rack2: (2 + 3)/6 = 0.833
				// - rack3: (1 + 3)/6 = 0.667
				// - rack4: unfeasible (only 2 CPUs total)
				{
					Name: "Verify all pods scheduled on rack2",
					VerifyAssignments: &stepsframework.VerifyAssignments{
						Pods:  []string{"p1", "p2", "p3"},
						Nodes: sets.New("node3-rack2", "node4-rack2", "node5-rack2"),
					},
				},
			},
		},
		{
			name: "gang schedules on a single rack, choosing placement with the highest score in default placement scoring algorithm",
			steps: []stepsframework.Step{
				{
					Name: "Create nodes in multiple zones and racks",
					CreateNodes: []*v1.Node{
						makeNode("node1-rack1", "rack-1", "zone-1"),
						makeNode("node2-rack1", "rack-1", "zone-1"),
						makeNode("node3-rack2", "rack-2", "zone-2"),
						makeNode("node4-rack2", "rack-2", "zone-2"),
						makeNode("node5-rack2", "rack-2", "zone-2"),
						makeNode("node6-rack3", "rack-3", "zone-2"),
					},
				},
				{
					Name:           "Create the PodGroup object (Gang with minCount=3) that should be scheduled on one rack",
					CreatePodGroup: makeGangPodGroup("pg1", "rack", 3),
				},
				{
					Name: "Create all pods belonging to the podgroup. Pods won't fit on rack3, and will score higher on rack1 than rack2",
					CreatePods: []*v1.Pod{
						makePod("p1", "pg1"),
						makePod("p2", "pg1"),
						makePod("p3", "pg1"),
					},
				},
				{
					Name:                 "Verify the entire gang is now scheduled",
					WaitForPodsScheduled: []string{"p1", "p2", "p3"},
				},
				{
					// Scoring results: PodGroupPodsCount will score the same for rack1 and rack2,
					// and NodeResourcesFit with default strategy MostAllocated will score higher on rack1.
					Name: "Verify all pods scheduled on rack1",
					VerifyAssignments: &stepsframework.VerifyAssignments{
						Pods:  []string{"p1", "p2", "p3"},
						Nodes: sets.New("node1-rack1", "node2-rack1"),
					},
				},
			},
		},
		{
			name: "gang schedules on a single rack, choosing placement with highest allocation percentage (default placement scoring algorithm) with pre-existing pods in cluster",
			steps: []stepsframework.Step{
				{
					Name: "Create nodes in multiple zones and racks",
					CreateNodes: []*v1.Node{
						makeNode("node1-rack1", "rack-1", "zone-1"),
						makeNode("node2-rack1", "rack-1", "zone-1"),
						makeNode("node3-rack2", "rack-2", "zone-2"),
						makeNode("node4-rack2", "rack-2", "zone-2"),
						makeNode("node5-rack2", "rack-2", "zone-2"),
						makeNode("node6-rack3", "rack-3", "zone-2"),
						makeNode("node7-rack3", "rack-3", "zone-2"),
						makeNode("node8-rack3", "rack-3", "zone-2"),
						makeNode("node9-rack4", "rack-4", "zone-2"),
					},
				},
				{
					Name: "Create pre-existing nodes, which will be considered in the scoring algorithm",
					CreatePods: []*v1.Pod{
						makeAssignedPod("existing1", "node3-rack2", "2"),
						makeAssignedPod("existing2", "node8-rack3", "1"),
					},
				},
				{
					Name:           "Create the PodGroup object (Gang with minCount=3) that should be scheduled on one rack",
					CreatePodGroup: makeGangPodGroup("pg1", "rack", 3),
				},
				{
					Name: "Create all pods belonging to the podgroup. Pods won't fit on rack4, and will score highest on rack2",
					CreatePods: []*v1.Pod{
						makePod("p1", "pg1"),
						makePod("p2", "pg1"),
						makePod("p3", "pg1"),
					},
				},
				{
					Name:                 "Verify the entire gang is now scheduled",
					WaitForPodsScheduled: []string{"p1", "p2", "p3"},
				},
				// Each node has 2 CPUs, each of gang pods requests 1 CPU.
				// The PodGroupPods count scoring plugin will score racks 1-3 the same, as they will all fit the entire podgroup.
				// Allocation fractions in racks (for the default "most allocated" strategy the max allocation is picked):
				// - rack1: (0 + 3)/4 = 0.75
				// - rack2: (2 + 3)/6 = 0.83
				// - rack3: (1 + 3)/6 = 0.67
				// - rack4: unfeasible
				{
					Name: "Verify all pods scheduled on rack2",
					VerifyAssignments: &stepsframework.VerifyAssignments{
						Pods:  []string{"p1", "p2", "p3"},
						Nodes: sets.New("node3-rack2", "node4-rack2", "node5-rack2"),
					},
				},
			},
		},
		{
			name: "two gangs schedule consecutively, each on a separate rack",
			steps: []stepsframework.Step{
				{
					Name: "Create nodes in multiple racks",
					CreateNodes: []*v1.Node{
						makeNode("node1-rack1", "rack-1", "zone-1"),
						makeNode("node2-rack1", "rack-1", "zone-1"),
						makeNode("node3-rack1", "rack-1", "zone-1"),
						makeNode("node4-rack2", "rack-2", "zone-1"),
						makeNode("node5-rack2", "rack-2", "zone-1"),
					},
				},
				{
					Name:           "Create the PodGroup object (Gang with minCount=3) that should be scheduled on one rack",
					CreatePodGroup: makeGangPodGroup("pg1", "rack", 3),
				},
				{
					Name: "Create all pods belonging to gang pg1. Pods are large, pg1 will only fit on rack1",
					CreatePods: []*v1.Pod{
						makeLargePod("p1", "pg1"),
						makeLargePod("p2", "pg1"),
						makeLargePod("p3", "pg1"),
					},
				},
				{
					Name:                 "Verify the entire gang pg1 is now scheduled",
					WaitForPodsScheduled: []string{"p1", "p2", "p3"},
				},
				{
					Name:           "Create the PodGroup object (Gang with minCount=2) that should be scheduled on one rack",
					CreatePodGroup: makeGangPodGroup("pg2", "rack", 2),
				},
				{
					Name: "Create all pods belonging to gang pg2",
					CreatePods: []*v1.Pod{
						makePod("p4", "pg2"),
						makePod("p5", "pg2"),
					},
				},
				{
					Name:                 "Verify the entire gang pg2 is now scheduled",
					WaitForPodsScheduled: []string{"p4", "p5"},
				},
				{
					Name: "Verify all pods in pg1 scheduled on rack1 (the only one fitting them)",
					VerifyAssignments: &stepsframework.VerifyAssignments{
						Pods:  []string{"p1", "p2", "p3"},
						Nodes: sets.New("node1-rack1", "node2-rack1", "node3-rack1"),
					},
				},
				{
					Name: "Verify all pods in pg2 scheduled on rack2 (the only one fitting them after pg1 is scheduled)",
					VerifyAssignments: &stepsframework.VerifyAssignments{
						Pods:  []string{"p4", "p5"},
						Nodes: sets.New("node4-rack2", "node5-rack2"),
					},
				},
			},
		},
		{
			name: "two gangs schedule consecutively, both on the same rack",
			steps: []stepsframework.Step{
				{
					Name: "Create nodes in multiple racks",
					CreateNodes: []*v1.Node{
						makeNode("node1-rack1", "rack-1", "zone-1"),
						makeNode("node2-rack1", "rack-1", "zone-1"),
						makeNode("node3-rack1", "rack-1", "zone-1"),
						makeNode("node4-rack2", "rack-2", "zone-1"),
					},
				},
				{
					Name:           "Create the PodGroup object (Gang with minCount=2) that should be scheduled on one rack",
					CreatePodGroup: makeGangPodGroup("pg1", "rack", 2),
				},
				{
					Name: "Create all pods belonging to gang pg1",
					CreatePods: []*v1.Pod{
						makeLargePod("p1", "pg1"),
						makePod("p2", "pg1"),
					},
				},
				{
					Name:           "Create the PodGroup object (Gang with minCount=3) that should be scheduled on one rack",
					CreatePodGroup: makeGangPodGroup("pg2", "rack", 3),
				},
				{
					Name: "Create all pods belonging to gang pg2",
					CreatePods: []*v1.Pod{
						makePod("p3", "pg2"),
						makePod("p4", "pg2"),
						makePod("p5", "pg2"),
					},
				},
				{
					Name:                 "Verify the entire gang pg1 is now scheduled",
					WaitForPodsScheduled: []string{"p1", "p2"},
				},
				{
					Name: "Verify all pods in pg1 scheduled on rack1 (the only one fitting them)",
					VerifyAssignments: &stepsframework.VerifyAssignments{
						Pods:  []string{"p1", "p2"},
						Nodes: sets.New("node1-rack1", "node2-rack1", "node3-rack1"),
					},
				},
				{
					Name:                 "Verify the entire gang pg2 is now scheduled",
					WaitForPodsScheduled: []string{"p3", "p4", "p5"},
				},
				{
					Name: "Verify all pods in pg2 scheduled also on rack1 (the only one fitting them)",
					VerifyAssignments: &stepsframework.VerifyAssignments{
						Pods:  []string{"p3", "p4", "p5"},
						Nodes: sets.New("node1-rack1", "node2-rack1", "node3-rack1"),
					},
				},
			},
		},
		{
			name: "two gangs schedule consecutively, different topology keys",
			steps: []stepsframework.Step{
				{
					Name: "Create nodes in multiple zones and racks",
					CreateNodes: []*v1.Node{
						makeNode("node1-rack1", "rack-1", "zone-1"),
						makeNode("node2-rack1", "rack-1", "zone-1"),
						makeNode("node3-rack2", "rack-2", "zone-1"),
						makeNode("node4-zone2", "rack-3", "zone-2"),
						makeNode("node5-zone2", "rack-3", "zone-2"),
						makeNode("node6-zone2", "rack-3", "zone-2"),
					},
				},
				{
					Name:           "Create the PodGroup object (Gang with minCount=3) that should be scheduled on one rack",
					CreatePodGroup: makeGangPodGroup("pg1", "rack", 3),
				},
				{
					Name: "Create all pods belonging to gang pg1",
					CreatePods: []*v1.Pod{
						makeLargePod("p1", "pg1"),
						makeLargePod("p2", "pg1"),
						makeLargePod("p3", "pg1"),
					},
				},
				{
					Name:                 "Verify the entire gang pg1 is now scheduled",
					WaitForPodsScheduled: []string{"p1", "p2", "p3"},
				},
				{
					Name:           "Create the PodGroup object (Gang with minCount=3) that should be scheduled in one zone",
					CreatePodGroup: makeGangPodGroup("pg2", "zone", 3),
				},
				{
					Name: "Create all pods belonging to gang pg2",
					CreatePods: []*v1.Pod{
						makeLargePod("p4", "pg2"),
						makeLargePod("p5", "pg2"),
						makeLargePod("p6", "pg2"),
					},
				},
				{
					Name:                 "Verify the entire gang pg2 is now scheduled",
					WaitForPodsScheduled: []string{"p4", "p5", "p6"},
				},
				{
					Name: "Verify all pods in pg1 scheduled on rack3 (the only one fitting them)",
					VerifyAssignments: &stepsframework.VerifyAssignments{
						Pods:  []string{"p1", "p2", "p3"},
						Nodes: sets.New("node4-zone2", "node5-zone2", "node6-zone2"),
					},
				},
				{
					Name: "Verify all pods in pg2 scheduled in zone1 (the only one fitting them)",
					VerifyAssignments: &stepsframework.VerifyAssignments{
						Pods:  []string{"p4", "p5", "p6"},
						Nodes: sets.New("node1-rack1", "node2-rack1", "node3-rack2"),
					},
				},
			},
		},
		{
			name: "two gangs schedule consecutively, only one fits in the cluster",
			steps: []stepsframework.Step{
				{
					Name: "Create nodes in one rack",
					CreateNodes: []*v1.Node{
						makeNode("node1-rack1", "rack-1", "zone-1"),
						makeNode("node2-rack1", "rack-1", "zone-1"),
					},
				},
				{
					Name:           "Create the PodGroup object (Gang with minCount=3) that should be scheduled on one rack",
					CreatePodGroup: makeGangPodGroup("pg1", "rack", 3),
				},
				{
					Name: "Create all pods belonging to gang pg1",
					CreatePods: []*v1.Pod{
						makePod("p1", "pg1"),
						makePod("p2", "pg1"),
						makePod("p3", "pg1"),
					},
				},
				{
					Name:                 "Verify the entire gang pg1 is now scheduled",
					WaitForPodsScheduled: []string{"p1", "p2", "p3"},
				},
				{
					Name:           "Create the PodGroup object (Gang with minCount=2) that should be scheduled on one rack",
					CreatePodGroup: makeGangPodGroup("pg2", "rack", 2),
				},
				{
					Name: "Create all pods belonging to gang pg2",
					CreatePods: []*v1.Pod{
						makePod("p4", "pg2"),
						makePod("p5", "pg2"),
					},
				},
				{
					Name: "Verify all pods in pg1 scheduled on rack1",
					VerifyAssignments: &stepsframework.VerifyAssignments{
						Pods:  []string{"p1", "p2", "p3"},
						Nodes: sets.New("node1-rack1", "node2-rack1"),
					},
				},
				{
					Name:                     "Verify the entire second gang becomes unschedulable due to insufficient resources",
					WaitForPodsUnschedulable: []string{"p4", "p5"},
				},
			},
		},
		{
			name: "gang with minCount < pod count schedules on a single rack",
			steps: []stepsframework.Step{
				{
					Name: "Create nodes in two racks, each rack can fit 3 pods",
					CreateNodes: []*v1.Node{
						makeNode("node1-rack1", "rack-1", "zone-1"),
						makeNode("node2-rack1", "rack-1", "zone-1"),
						makeNode("node3-rack2", "rack-2", "zone-1"),
						makeNode("node4-rack2", "rack-2", "zone-1"),
					},
				},
				{
					Name:           "Create the PodGroup object (Gang with minCount=2) that should be scheduled on one rack",
					CreatePodGroup: makeGangPodGroup("pg1", "rack", 2),
				},
				{
					Name: "Create 3 pods (more than minCount) belonging to the podgroup",
					CreatePods: []*v1.Pod{
						makePod("p1", "pg1"),
						makePod("p2", "pg1"),
						makePod("p3", "pg1"),
					},
				},
				{
					Name:                 "Verify the entire gang is now scheduled",
					WaitForPodsScheduled: []string{"p1", "p2", "p3"},
				},
				{
					Name: "Verify all pods scheduled on a single rack",
					VerifyAssignedInOneDomain: &stepsframework.VerifyAssignedInOneDomain{
						Pods:        []string{"p1", "p2", "p3"},
						TopologyKey: "rack",
					},
				},
			},
		},
		{
			name: "gang with minCount < pod count schedules on a single rack, choosing smaller rack",
			steps: []stepsframework.Step{
				{
					Name: "Create nodes in multiple racks, one can fit 4 pods, second can fit 6 pods, last is too small",
					CreateNodes: []*v1.Node{
						makeNode("node1-rack1", "rack-1", "zone-1"),
						makeNode("node2-rack1", "rack-1", "zone-1"),
						makeNode("node3-rack1", "rack-1", "zone-1"),
						makeNode("node4-rack2", "rack-2", "zone-1"),
						makeNode("node5-rack2", "rack-2", "zone-1"),
						makeNode("node6-rack3", "rack-3", "zone-2"),
					},
				},
				{
					Name:           "Create the PodGroup object (Gang with minCount=3) that should be scheduled on one rack",
					CreatePodGroup: makeGangPodGroup("pg1", "rack", 3),
				},
				{
					Name: "Create 3 pods (=minCount) belonging to the gang",
					CreatePods: []*v1.Pod{
						makePod("p1", "pg1"),
						makePod("p2", "pg1"),
						makePod("p3", "pg1"),
					},
				},
				{
					Name:                 "Verify the entire gang is now scheduled",
					WaitForPodsScheduled: []string{"p1", "p2", "p3"},
				},
				{
					Name: "Create an additional pod (pod count > minCount) belonging to the gang",
					CreatePods: []*v1.Pod{
						makePod("p4", "pg1"),
					},
				},
				{
					Name:                 "Verify the the new pods gets scheduled",
					WaitForPodsScheduled: []string{"p4"},
				},
				{
					Name: "Verify all pods in pg1 scheduled on rack2, which scored higher in the default placement scoring algorithm",
					// Scoring details:
					// At the time of scoring pg1 contained 3 pods. Racks 1 and 2 both fit all 3 pods, and were scored equally by PodGroupPodsCount.
					// NodeResourcesFit with the default mostAllocated strategy scored rack2 higher than rack1.
					VerifyAssignments: &stepsframework.VerifyAssignments{
						Pods:  []string{"p1", "p2", "p3", "p4"},
						Nodes: sets.New("node4-rack2", "node5-rack2"),
					},
				},
				{
					Name: "Create one more pod belonging to the gang",
					CreatePods: []*v1.Pod{
						makePod("p5", "pg1"),
					},
				},
				{
					Name:                     "Verify the last pod becomes unschedulable due to insufficient resources in the rack",
					WaitForPodsUnschedulable: []string{"p5"},
				},
			},
		},
		{
			name: "gang with minCount < pod count created after its pods schedules on the rack that fits all pods",
			steps: []stepsframework.Step{
				{
					Name: "Create nodes in two racks: rack-1 fits 2 pods, rack-2 fits 4 pods",
					CreateNodes: []*v1.Node{
						makeNode("node1-rack1", "rack-1", "zone-1"),
						makeNode("node2-rack2", "rack-2", "zone-1"),
						makeNode("node3-rack2", "rack-2", "zone-1"),
					},
				},
				{
					Name: "Create all pods before the PodGroup object",
					CreatePods: []*v1.Pod{
						makePod("p1", "pg1"),
						makePod("p2", "pg1"),
						makePod("p3", "pg1"),
					},
				},
				{
					Name:                                "Wait for the scheduler to see all 3 pods before the PodGroup exists",
					WaitForPodsInIncompletePodGroupPods: []string{"p1", "p2", "p3"},
				},
				{
					Name:           "Create the PodGroup object (Gang with minCount=1) that should be scheduled on one rack",
					CreatePodGroup: makeGangPodGroup("pg1", "rack", 1),
				},
				{
					Name:                 "Verify all 3 pods are scheduled",
					WaitForPodsScheduled: []string{"p1", "p2", "p3"},
				},
				// All 3 pods enter the first pod group scheduling cycle together, so PodGroupPodsCount
				// scores rack-2 (fits 3/3 pods) above rack-1 (fits 2/3 pods).
				// A cycle with only a part of the pods (1 or 2) would fit on both racks and score them equally
				// on PodGroupPodsCount. NodeResourcesFit (MostAllocated) would then pick the smaller rack-1,
				// which can't fit the remaining pods.
				{
					Name: "Verify all pods scheduled on rack-2, the only rack that fits the whole gang",
					VerifyAssignments: &stepsframework.VerifyAssignments{
						Pods:  []string{"p1", "p2", "p3"},
						Nodes: sets.New("node2-rack2", "node3-rack2"),
					},
				},
			},
		},
		{
			name: "gang with minCount < pod count schedules on a single rack without preemption, additional pod triggers preemption on the same rack",
			steps: []stepsframework.Step{
				{
					Name: "Create nodes in multiple racks, one can fit 4 pods, second can fit 6 pods, last is too small",
					CreateNodes: []*v1.Node{
						makeNode("node1-rack1", "rack-1", "zone-1"),
						makeNode("node2-rack1", "rack-1", "zone-1"),
						makeNode("node3-rack1", "rack-1", "zone-1"),
						makeNode("node4-rack2", "rack-2", "zone-1"),
						makeNode("node5-rack2", "rack-2", "zone-1"),
						makeNode("node6-rack3", "rack-3", "zone-2"),
					},
				},
				{
					Name: "Create a low-priority assigned pod on rack2",
					CreatePods: []*v1.Pod{
						makeAssignedPodWithPriority("low1-rack2", "node5-rack2", "1", 10),
					},
				},
				{
					Name:           "Create the PodGroup object (Gang with minCount=3) that should be scheduled on one rack",
					CreatePodGroup: makeGangPodGroupWithPriority("pg1", "rack", 3, 200),
				},
				{
					Name: "Create 3 pods (=minCount) belonging to the gang, fitting on rack2 without preemption",
					CreatePods: []*v1.Pod{
						makePodWithPriority("p1", "pg1", 200),
						makePodWithPriority("p2", "pg1", 200),
						makePodWithPriority("p3", "pg1", 200),
					},
				},
				{
					Name:                 "Verify the initial gang is now scheduled",
					WaitForPodsScheduled: []string{"p1", "p2", "p3"},
				},
				{
					Name: "Verify all initial pods scheduled on rack2 without preempting low-priority pod",
					VerifyAssignments: &stepsframework.VerifyAssignments{
						Pods:  []string{"p1", "p2", "p3", "low1-rack2"},
						Nodes: sets.New("node4-rack2", "node5-rack2"),
					},
				},
				{
					Name: "Create an additional pod (pod count > minCount) belonging to the gang, which requires preemption on rack2",
					CreatePods: []*v1.Pod{
						makePodWithPriority("p4", "pg1", 200),
					},
				},
				{
					Name:                 "Verify the new pod gets scheduled",
					WaitForPodsScheduled: []string{"p4"},
				},
				{
					Name:               "Verify low-priority pod on rack2 was preempted",
					WaitForPodsRemoved: []string{"low1-rack2"},
				},
				{
					Name: "Verify all gang pods scheduled on rack2",
					VerifyAssignments: &stepsframework.VerifyAssignments{
						Pods:  []string{"p1", "p2", "p3", "p4"},
						Nodes: sets.New("node4-rack2", "node5-rack2"),
					},
				},
				{
					Name: "Create one more pod belonging to the gang",
					CreatePods: []*v1.Pod{
						makePodWithPriority("p5", "pg1", 200),
					},
				},
				{
					Name:                     "Verify the last pod becomes unschedulable because rack2 is full and preemption cannot place it elsewhere",
					WaitForPodsUnschedulable: []string{"p5"},
				},
				{
					Name: "Verify assignments of scheduled gang pods remain on rack2",
					VerifyAssignments: &stepsframework.VerifyAssignments{
						Pods:  []string{"p1", "p2", "p3", "p4"},
						Nodes: sets.New("node4-rack2", "node5-rack2"),
					},
				},
			},
		},
		{
			name: "gang does not schedule on a single rack when preemption could free up enough resources",
			steps: []stepsframework.Step{
				{
					Name: "Create single rack that can hold pod group pods",
					CreateNodes: []*v1.Node{
						makeNode("node1-rack1", "rack-1", "zone-1"),
						makeNode("node2-rack1", "rack-1", "zone-1"),
					},
				},
				{
					Name: "Create an assigned pod in rack1, making rack1 unable to fit 2 additional pods",
					CreatePods: []*v1.Pod{
						makeAssignedPod("existing1", "node2-rack1", "2"),
					},
				},
				{
					Name:           "Create the PodGroup object (Gang with minCount=3) that should be scheduled on one rack",
					CreatePodGroup: makeGangPodGroup("pg1", "rack", 3),
				},
				{
					Name: "Create all pods belonging to the podgroup",
					CreatePods: []*v1.Pod{
						makePod("p1", "pg1"),
						makePod("p2", "pg1"),
						makePod("p3", "pg1"),
					},
				},
				{
					Name:                     "Verify the entire gang is unschedulable",
					WaitForPodsUnschedulable: []string{"p1", "p2", "p3"},
				},
			},
		},
		{
			name: "gang with heterogeneous pod sizes schedules on the rack whose node capacities match the pod shapes",
			steps: []stepsframework.Step{
				{
					Name: "Create two racks with equal aggregate CPU (4 CPU) but different per-node shapes (2+2 vs 3+1)",
					CreateNodes: []*v1.Node{
						makeNode("node1-rack1", "rack-1", "zone-1"),
						makeNode("node2-rack1", "rack-1", "zone-1"),
						makeNodeWithCPU("node3-rack2", "rack-2", "zone-1", "3"),
						makeNodeWithCPU("node4-rack2", "rack-2", "zone-1", "1"),
					},
				},
				{
					Name:           "Create the PodGroup object (Gang with minCount=2) constrained to a single rack",
					CreatePodGroup: makeGangPodGroup("pg1", "rack", 2),
				},
				// p-large (3 CPU) must be evaluated before p-small (1 CPU) via CreatePodsInOrder,
				// otherwise LeastAllocated places p-small on node3-rack2 (3 CPU), leaving only 2 CPU for p-large.
				{
					Name: "Create one 3-CPU pod and one 1-CPU pod belonging to the gang in order",
					CreatePodsInOrder: []*v1.Pod{
						makePodWithCPU("p-large", "pg1", "3"),
						makePod("p-small", "pg1"),
					},
				},
				{
					Name:                 "Verify both gang pods schedule",
					WaitForPodsScheduled: []string{"p-large", "p-small"},
				},
				{
					Name: "Verify p-large lands on node3-rack2",
					VerifyAssignments: &stepsframework.VerifyAssignments{
						Pods:  []string{"p-large"},
						Nodes: sets.New("node3-rack2"),
					},
				},
				{
					Name: "Verify p-small lands on node4-rack2",
					VerifyAssignments: &stepsframework.VerifyAssignments{
						Pods:  []string{"p-small"},
						Nodes: sets.New("node4-rack2"),
					},
				},
			},
		},
	}

	for _, cpgEnabled := range []bool{false, true} {
		t.Run(fmt.Sprintf("CPG enabled: %v", cpgEnabled), func(t *testing.T) {
			runTestScenarios(t, tests, cpgEnabled)
		})
	}
}

func TestTopologyAwareSchedulingWithBasicPolicy(t *testing.T) {
	tests := []scenario{
		{
			name: "basic podgroup schedules on the only rack in the cluster",
			steps: []stepsframework.Step{
				{
					Name: "Create nodes in only one rack",
					CreateNodes: []*v1.Node{
						makeNode("node1-rack1", "rack-1", "zone-1"),
						makeNode("node2-rack1", "rack-1", "zone-1"),
					},
				},
				{
					Name:           "Create the PodGroup object that should be scheduled on one rack",
					CreatePodGroup: makeBasicPodGroup("pg1", "rack"),
				},
				{
					Name: "Create all pods belonging to the podgroup",
					CreatePods: []*v1.Pod{
						makePod("p1", "pg1"),
						makePod("p2", "pg1"),
						makePod("p3", "pg1"),
					},
				},
				{
					Name:                 "Verify the entire podgroup is now scheduled",
					WaitForPodsScheduled: []string{"p1", "p2", "p3"},
				},
				{
					Name: "Verify all pods scheduled on rack1",
					VerifyAssignments: &stepsframework.VerifyAssignments{
						Pods:  []string{"p1", "p2", "p3"},
						Nodes: sets.New("node1-rack1", "node2-rack1"),
					},
				},
			},
		},
		{
			name: "basic podgroup schedules all pods on a single rack, when there are multiple racks fitting in the cluster",
			steps: []stepsframework.Step{
				{
					Name: "Create nodes in multiple racks and zones, each rack enough to fit 3 pods",
					CreateNodes: []*v1.Node{
						makeNode("node1-rack1", "rack-1", "zone-1"),
						makeNode("node2-rack1", "rack-1", "zone-1"),
						makeNode("node3-rack2", "rack-2", "zone-1"),
						makeNode("node4-rack2", "rack-2", "zone-1"),
						makeNode("node5-zone2", "rack-3", "zone-2"),
						makeNode("node6-zone2", "rack-3", "zone-2"),
					},
				},
				{
					Name:           "Create the PodGroup object that should be scheduled on one rack",
					CreatePodGroup: makeBasicPodGroup("pg1", "rack"),
				},
				{
					Name: "Create all pods belonging to the podgroup",
					CreatePods: []*v1.Pod{
						makePod("p1", "pg1"),
						makePod("p2", "pg1"),
						makePod("p3", "pg1"),
					},
				},
				{
					Name:                 "Verify the entire gang is now scheduled",
					WaitForPodsScheduled: []string{"p1", "p2", "p3"},
				},
				{
					Name: "Verify all pods scheduled the same rack",
					VerifyAssignedInOneDomain: &stepsframework.VerifyAssignedInOneDomain{
						Pods:        []string{"p1", "p2", "p3"},
						TopologyKey: "rack",
					},
				},
			},
		},
		{
			name: "basic podgroup cannot fit on a single rack, no pods get scheduled on a different rack",
			steps: []stepsframework.Step{
				{
					Name: "Create nodes in 2 racks, each rack enough to fit 2 pods",
					CreateNodes: []*v1.Node{
						makeNode("node1-rack1", "rack-1", "zone-1"),
						makeNode("node2-rack2", "rack-2", "zone-1"),
					},
				},
				{
					Name:           "Create the PodGroup object that should be scheduled on one rack",
					CreatePodGroup: makeBasicPodGroup("pg1", "rack"),
				},
				{
					Name: "Create all pods belonging to the podgroup, more than fitting in a single rack",
					CreatePods: []*v1.Pod{
						makePod("p1", "pg1"),
						makePod("p2", "pg1"),
						makePod("p3", "pg1"),
					},
				},
				{
					Name:                 "Verify that 2 pods got scheduled",
					WaitForPodsScheduled: []string{"p1", "p2"},
				},
				{
					Name:                     "Verify that the last pod becomes unschedulable due to insufficient resources in the rack",
					WaitForPodsUnschedulable: []string{"p3"},
				},
				{
					Name: "Verify both pods scheduled on the same rack",
					VerifyAssignedInOneDomain: &stepsframework.VerifyAssignedInOneDomain{
						Pods:        []string{"p1", "p2"},
						TopologyKey: "rack",
					},
				},
			},
		},
		{
			name: "basic podgroup does not schedule at all when no pods fit",
			steps: []stepsframework.Step{
				{
					Name: "Create nodes in 2 racks",
					CreateNodes: []*v1.Node{
						makeNode("node1-rack1", "rack-1", "zone-1"),
						makeNode("node2-rack2", "rack-2", "zone-1"),
					},
				},
				{
					Name:           "Create the PodGroup object that should be scheduled on one rack",
					CreatePodGroup: makeBasicPodGroup("pg1", "rack"),
				},
				{
					Name: "Create all pods belonging to the podgroup, each pod not fitting any nodes in the cluster",
					CreatePods: []*v1.Pod{
						makeUnfittablePod("p1", "pg1"),
						makeUnfittablePod("p2", "pg1"),
					},
				},
				{
					Name:                     "Verify no pods are scheduled due to insufficient resources in the rack",
					WaitForPodsUnschedulable: []string{"p1", "p2"},
				},
			},
		},
		{
			name: "basic podgroup schedules only some pods when others don't fit on any node",
			steps: []stepsframework.Step{
				{
					Name: "Create nodes in 2 racks, each rack enough to fit 2 regular pods",
					CreateNodes: []*v1.Node{
						makeNode("node1-rack1", "rack-1", "zone-1"),
						makeNode("node2-rack2", "rack-2", "zone-1"),
					},
				},
				{
					Name:           "Create the PodGroup object that should be scheduled on one rack",
					CreatePodGroup: makeBasicPodGroup("pg1", "rack"),
				},
				{
					Name: "Create all pods belonging to the podgroup, some of them not fitting any nodes in the cluster",
					CreatePods: []*v1.Pod{
						makeUnfittablePod("p1", "pg1"),
						makePod("p2", "pg1"),
					},
				},
				{
					Name:                 "Verify that the smaller pod got scheduled",
					WaitForPodsScheduled: []string{"p2"},
				},
				{
					Name:                     "Verify that the big pod is not scheduled due to insufficient resources in the rack",
					WaitForPodsUnschedulable: []string{"p1"},
				},
			},
		},
		{
			name: "basic podgroup schedules on a single rack, choosing placement with highest allocation percentage (default placement scoring algorithm)",
			steps: []stepsframework.Step{
				{
					Name: "Create nodes in multiple zones and racks",
					CreateNodes: []*v1.Node{
						makeNode("node1-rack1", "rack-1", "zone-1"),
						makeNode("node2-rack1", "rack-1", "zone-1"),
						makeNode("node3-rack2", "rack-2", "zone-2"),
						makeNode("node4-rack2", "rack-2", "zone-2"),
						makeNode("node5-rack2", "rack-2", "zone-2"),
					},
				},
				{
					Name:           "Create the PodGroup object that should be scheduled on one rack",
					CreatePodGroup: makeBasicPodGroup("pg1", "rack"),
				},
				{
					Name: "Create all pods belonging to the podgroup",
					CreatePods: []*v1.Pod{
						makePod("p1", "pg1"),
						makePod("p2", "pg1"),
						makePod("p3", "pg1"),
					},
				},
				{
					Name:                 "Verify the entire podgroup is now scheduled",
					WaitForPodsScheduled: []string{"p1", "p2", "p3"},
				},
				// Each node has 2 CPUs, each of gang pods requests 1 CPU.
				// Scores are first calculated when scheduling the first pod, without the knowledge how many pods would be in the podgroup.
				// PodGroupPodsCount will score the same for each rack (because both racks can fit the first pod).
				// NodeResourcesFit will compute allocation fractions in racks (for the default "most allocated" strategy the highest allocation is picked):
				// - rack1: 1/4 = 0.25
				// - rack2: 1/6 = 0.17
				{
					Name: "Verify all pods scheduled on rack1",
					VerifyAssignments: &stepsframework.VerifyAssignments{
						Pods:  []string{"p1", "p2", "p3"},
						Nodes: sets.New("node1-rack1", "node2-rack1"),
					},
				},
			},
		},
		{
			name: "basic podgroup schedules on a single rack, choosing placement with highest allocation percentage with pre-existing pods",
			steps: []stepsframework.Step{
				{
					Name: "Create nodes in multiple zones and racks",
					CreateNodes: []*v1.Node{
						makeNode("node1-rack1", "rack-1", "zone-1"),
						makeNode("node2-rack1", "rack-1", "zone-1"),
						makeNode("node3-rack1", "rack-1", "zone-1"),
						makeNode("node4-rack2", "rack-2", "zone-2"),
						makeNode("node5-rack2", "rack-2", "zone-2"),
						makeNode("node6-rack2", "rack-2", "zone-2"),
						makeNode("node7-rack3", "rack-3", "zone-2"),
						makeNode("node8-rack3", "rack-3", "zone-2"),
						makeNode("node9-rack3", "rack-3", "zone-2"),
						makeNode("node10-rack3", "rack-3", "zone-2"),
					},
				},
				{
					Name: "Create all pods belonging to the podgroup",
					CreatePods: []*v1.Pod{
						makeAssignedPod("existing1", "node1-rack1", "1"),
						makeAssignedPod("existing2", "node5-rack2", "1"),
						makeAssignedPod("existing3", "node6-rack2", "1"),
					},
				},
				{
					Name:           "Create the PodGroup object that should be scheduled on one rack",
					CreatePodGroup: makeBasicPodGroup("pg1", "rack"),
				},
				{
					Name: "Create all pods belonging to the podgroup",
					CreatePods: []*v1.Pod{
						makePod("p1", "pg1"),
						makePod("p2", "pg1"),
						makePod("p3", "pg1"),
					},
				},
				{
					Name:                 "Verify the entire podgroup is now scheduled",
					WaitForPodsScheduled: []string{"p1", "p2", "p3"},
				},
				// Each node has 2 CPUs, each of podgroup pods requests 1 CPU.
				// Scores are first calculated when scheduling the first pod, without the knowledge how many pods would be in the podgroup.
				// PodGroupPodsCount will score the same for each rack (because both racks can fit the first pod).
				// NodeResourcesFit will compute allocation fractions in racks (for the default "most allocated" strategy the highest allocation is picked):
				// - rack1: 2/6 = 0.33
				// - rack2: 3/6 = 0.5
				// - rack3: 1/8 = 0.125
				{
					Name: "Verify all pods scheduled on rack2",
					VerifyAssignments: &stepsframework.VerifyAssignments{
						Pods:  []string{"p1", "p2", "p3"},
						Nodes: sets.New("node4-rack2", "node5-rack2", "node6-rack2"),
					},
				},
			},
		},
		{
			name: "basic podgroup schedules on a single rack, choosing best scoring placement that will not fit all podgroup",
			steps: []stepsframework.Step{
				{
					Name: "Create nodes in multiple racks",
					CreateNodes: []*v1.Node{
						makeNode("node1-rack1", "rack-1", "zone-1"),
						makeNode("node2-rack1", "rack-1", "zone-1"),
						makeNode("node3-rack1", "rack-1", "zone-1"),
						makeNode("node4-rack1", "rack-1", "zone-1"),
						makeNode("node5-rack2", "rack-2", "zone-1"),
					},
				},
				{
					Name: "Create pods in rack1, consuming 25% of its resources",
					CreatePods: []*v1.Pod{
						makeAssignedPod("existing1", "node1-rack1", "2"),
					},
				},
				{
					Name:           "Create the PodGroup object that should be scheduled on one rack",
					CreatePodGroup: makeBasicPodGroup("pg1", "rack"),
				},
				{
					// Fixing test flakiness:
					// To make the test behave deterministically, first create 1 pod, based on which scores will be
					// calculated, and only add more pods once the first is scheduled.
					Name: "Create the first pod belonging to the podgroup",
					CreatePods: []*v1.Pod{
						makePod("p1", "pg1"),
					},
				},
				{
					Name:                 "Verify the pod is scheduled",
					WaitForPodsScheduled: []string{"p1"},
				},
				{
					Name: "Create other pods belonging to the podgroup",
					CreatePods: []*v1.Pod{
						makePod("p2", "pg1"),
						makePod("p3", "pg1"),
					},
				},
				// Each node has 2 CPUs, podgroup pods request 1 or 2 CPUs.
				// Scores are first calculated when scheduling the first pod, without the knowledge how many pods would be in the podgroup.
				// PodGroupPodsCount will score the same for each rack (because both racks can fit the first pod).
				// NodeResourcesFit will compute allocation fractions in racks (for the default "most allocated" strategy the highest allocation is picked):
				// - rack1: 3/8 = 0.375
				// - rack2: 1/2 = 0.5
				{
					Name:                 "Verify one of the additional pods is scheduled",
					WaitForPodsScheduled: []string{"p2"},
				},
				{
					Name: "Verify pod scheduled on rack2",
					VerifyAssignments: &stepsframework.VerifyAssignments{
						Pods:  []string{"p1", "p2"},
						Nodes: sets.New("node5-rack2"),
					},
				},
				{
					Name:                     "Verify that third pod is not scheduled due to insufficient resources in rack2",
					WaitForPodsUnschedulable: []string{"p3"},
				},
			},
		},
		{
			name: "basic podgroup created after its pods schedules on the rack that fits all pods",
			steps: []stepsframework.Step{
				{
					Name: "Create nodes in two racks: rack-1 fits 2 pods, rack-2 fits 4 pods",
					CreateNodes: []*v1.Node{
						makeNode("node1-rack1", "rack-1", "zone-1"),
						makeNode("node2-rack2", "rack-2", "zone-1"),
						makeNode("node3-rack2", "rack-2", "zone-1"),
					},
				},
				{
					Name: "Create all pods before the PodGroup object",
					CreatePods: []*v1.Pod{
						makePod("p1", "pg1"),
						makePod("p2", "pg1"),
						makePod("p3", "pg1"),
					},
				},
				{
					Name:                                "Wait for the scheduler to see all 3 pods before the PodGroup exists",
					WaitForPodsInIncompletePodGroupPods: []string{"p1", "p2", "p3"},
				},
				{
					Name:           "Create the PodGroup object that should be scheduled on one rack",
					CreatePodGroup: makeBasicPodGroup("pg1", "rack"),
				},
				{
					Name:                 "Verify all 3 pods are scheduled",
					WaitForPodsScheduled: []string{"p1", "p2", "p3"},
				},
				// All 3 pods enter the first pod group scheduling cycle together, so PodGroupPodsCount
				// scores rack-2 (fits 3/3 pods) above rack-1 (fits 2/3 pods).
				// A cycle with only a part of the pods (1 or 2) would fit on both racks and score them equally
				// on PodGroupPodsCount. NodeResourcesFit (MostAllocated) would then pick the smaller rack-1,
				// which can't fit the remaining pods.
				{
					Name: "Verify all pods scheduled on rack-2, the only rack that fits the whole podgroup",
					VerifyAssignments: &stepsframework.VerifyAssignments{
						Pods:  []string{"p1", "p2", "p3"},
						Nodes: sets.New("node2-rack2", "node3-rack2"),
					},
				},
			},
		},
		{
			name: "two basic podgroups schedule consecutively, each on a single rack",
			steps: []stepsframework.Step{
				{
					Name: "Create nodes in multiple racks",
					CreateNodes: []*v1.Node{
						makeNode("node1-rack1", "rack-1", "zone-1"),
						makeNode("node2-rack1", "rack-1", "zone-1"),
						makeNode("node3-rack1", "rack-1", "zone-1"),
						makeNode("node4-rack2", "rack-2", "zone-1"),
					},
				},
				{
					Name:           "Create the PodGroup object that should be scheduled on one rack",
					CreatePodGroup: makeBasicPodGroup("pg1", "rack"),
				},
				{
					Name: "Create all pods belonging to podgroup pg1",
					CreatePods: []*v1.Pod{
						makePod("p1", "pg1"),
						makePod("p2", "pg1"),
					},
				},
				{
					Name:           "Create the PodGroup object that should be scheduled on one rack",
					CreatePodGroup: makeBasicPodGroup("pg2", "rack"),
				},
				{
					Name: "Create all pods belonging to podgroup pg2",
					CreatePods: []*v1.Pod{
						makePod("p3", "pg2"),
						makePod("p4", "pg2"),
					},
				},
				{
					Name:                 "Verify the entire podgroup pg1 is now scheduled",
					WaitForPodsScheduled: []string{"p1", "p2"},
				},
				// Each node has 2 CPUs, podgroup pods request 1 or 2 CPUs.
				// Scores are first calculated when scheduling the first pod, without the knowledge how many pods would be in the podgroup.
				// PodGroupPodsCount will score the same for each rack (because both racks can fit the first pod).
				// Allocation fractions in racks (for the default "most allocated" strategy the highest allocation is picked):
				// - rack1: 1/6 = 0.17
				// - rack2: 1/2 = 0.5
				{
					Name: "Verify all pods in pg1 scheduled on rack2 (which scored most allocation)",
					VerifyAssignments: &stepsframework.VerifyAssignments{
						Pods:  []string{"p1", "p2"},
						Nodes: sets.New("node4-rack2"),
					},
				},
				{
					Name:                 "Verify the entire podgroup pg2 is now scheduled",
					WaitForPodsScheduled: []string{"p3", "p4"},
				},
				{
					Name: "Verify all pods in pg2 scheduled on rack1 (because rack2 is full)",
					VerifyAssignments: &stepsframework.VerifyAssignments{
						Pods:  []string{"p3", "p4"},
						Nodes: sets.New("node1-rack1", "node2-rack1", "node3-rack1"),
					},
				},
			},
		},
		{
			name: "two basic podgroups schedule consecutively on the only rack",
			steps: []stepsframework.Step{
				{
					Name: "Create nodes in one rack",
					CreateNodes: []*v1.Node{
						makeNode("node1-rack1", "rack-1", "zone-1"),
						makeNode("node2-rack1", "rack-1", "zone-1"),
						makeNode("node3-rack1", "rack-1", "zone-1"),
					},
				},
				{
					Name:           "Create the PodGroup object that should be scheduled on one rack",
					CreatePodGroup: makeBasicPodGroup("pg1", "rack"),
				},
				{
					Name: "Create all pods belonging to podgroup pg1",
					CreatePods: []*v1.Pod{
						makePod("p1", "pg1"),
						makePod("p2", "pg1"),
					},
				},
				{
					Name:           "Create the PodGroup object that should be scheduled on one rack",
					CreatePodGroup: makeBasicPodGroup("pg2", "rack"),
				},
				{
					Name: "Create all pods belonging to podgroup pg2",
					CreatePods: []*v1.Pod{
						makePod("p3", "pg2"),
						makePod("p4", "pg2"),
						makePod("p5", "pg2"),
					},
				},
				{
					Name:                 "Verify all pods scheduled",
					WaitForPodsScheduled: []string{"p1", "p2", "p3", "p4", "p5"},
				},
			},
		},
		{
			name: "two basic podgroups schedule consecutively, different topology keys",
			steps: []stepsframework.Step{
				{
					Name: "Create nodes in multiple zones and racks",
					CreateNodes: []*v1.Node{
						makeNode("node1-rack1", "rack-1", "zone-1"),
						makeNode("node2-zone2", "rack-2", "zone-2"),
						makeNode("node3-zone2", "rack-2", "zone-2"),
						makeNode("node4-zone2", "rack-3", "zone-2"),
						makeNode("node5-zone2", "rack-3", "zone-2"),
					},
				},
				{
					Name:           "Create the PodGroup object that should be scheduled on one rack",
					CreatePodGroup: makeBasicPodGroup("pg1", "rack"),
				},
				{
					Name: "Create all pods belonging to podgroup pg1",
					CreatePods: []*v1.Pod{
						makePod("p1", "pg1"),
						makePod("p2", "pg1"),
					},
				},
				{
					Name:           "Create the PodGroup object that should be scheduled in one zone",
					CreatePodGroup: makeBasicPodGroup("pg2", "zone"),
				},
				{
					Name: "Create all pods belonging to podgroup pg2. Large pods, each consumes CPU of an entire node",
					CreatePods: []*v1.Pod{
						makeLargePod("p3", "pg2"),
						makeLargePod("p4", "pg2"),
						makeLargePod("p5", "pg2"),
					},
				},
				{
					Name:                 "Verify all pods scheduled",
					WaitForPodsScheduled: []string{"p1", "p2", "p3", "p4", "p5"},
				},
				{
					Name: "Verify all pods in pg1 scheduled on rack1 (the smallest rack, scoring highest allocation fraction)",
					VerifyAssignments: &stepsframework.VerifyAssignments{
						Pods:  []string{"p1", "p2"},
						Nodes: sets.New("node1-rack1"),
					},
				},
				{
					Name: "Verify all pods in pg2 scheduled in zone2 (because zone1 is full)",
					VerifyAssignments: &stepsframework.VerifyAssignments{
						Pods:  []string{"p3", "p4", "p5"},
						Nodes: sets.New("node2-zone2", "node3-zone2", "node4-zone2", "node5-zone2"),
					},
				},
			},
		},
		{
			name: "two basic podgroups schedule consecutively, one does not fit in the assigned rack",
			steps: []stepsframework.Step{
				{
					Name: "Create nodes in multiple racks",
					CreateNodes: []*v1.Node{
						makeNode("node1-rack1", "rack-1", "zone-1"),
						makeNode("node2-rack1", "rack-1", "zone-1"),
						makeNode("node3-rack2", "rack-2", "zone-1"),
					},
				},
				{
					Name:           "Create the PodGroup object that should be scheduled on one rack",
					CreatePodGroup: makeBasicPodGroup("pg1", "rack"),
				},
				{
					// Fixing test flakiness:
					// To make the test behave deterministically, first create 1 pod, based on which scores will be
					// calculated, and only add more pods once the first is scheduled.
					Name: "Create the first pod belonging to the podgroup",
					CreatePods: []*v1.Pod{
						makePod("p1", "pg1"),
					},
				},
				{
					Name:                 "Verify the pod is scheduled",
					WaitForPodsScheduled: []string{"p1"},
				},
				{
					Name: "Create other pods belonging to the podgroup",
					CreatePods: []*v1.Pod{
						makePod("p2", "pg1"),
						makePod("p3", "pg1"),
					},
				},
				{
					Name:                 "Verify the first of additional pods in pg1 is now scheduled",
					WaitForPodsScheduled: []string{"p2"},
				},
				{
					Name:                     "Verify the last pod becomes unschedulable due to insufficient resources",
					WaitForPodsUnschedulable: []string{"p3"},
				},
				// Each node has 2 CPUs, each of gang pods requests 1 CPU.
				// Scores are first calculated when scheduling the first pod, without the knowledge how many pods would be in the podgroup.
				// PodGroupPodsCount will score the same for each rack (because both racks can fit the first pod).
				// Allocation fractions in racks (for the default "most allocated" strategy the highest allocation is picked):
				// - rack1: 1/4 = 0.25
				// - rack2: 1/2 = 0.5
				{
					Name: "Verify all pods in pg1 scheduled on rack2 (which scored higher allocation)",
					VerifyAssignments: &stepsframework.VerifyAssignments{
						Pods:  []string{"p1", "p2"},
						Nodes: sets.New("node3-rack2"),
					},
				},
				{
					Name:           "Create the PodGroup object that should be scheduled on one rack",
					CreatePodGroup: makeBasicPodGroup("pg2", "rack"),
				},
				{
					Name: "Create all pods belonging to podgroup pg2",
					CreatePods: []*v1.Pod{
						makePod("p4", "pg2"),
						makePod("p5", "pg2"),
						makePod("p6", "pg2"),
					},
				},
				{
					Name:                 "Verify the entire podgroup pg2 is now scheduled",
					WaitForPodsScheduled: []string{"p4", "p5", "p6"},
				},
				{
					Name: "Verify pods in pg2 scheduled on rack1 (because rack2 is full)",
					VerifyAssignments: &stepsframework.VerifyAssignments{
						Pods:  []string{"p4", "p5", "p6"},
						Nodes: sets.New("node1-rack1", "node2-rack1"),
					},
				},
			},
		},
		{
			name: "basic podgroup continues to schedule pods when more resources become available",
			steps: []stepsframework.Step{
				{
					Name: "Create nodes in 2 racks, each rack enough to fit 2 pods",
					CreateNodes: []*v1.Node{
						makeNode("node1-rack1", "rack-1", "zone-1"),
						makeNode("node2-rack2", "rack-2", "zone-1"),
					},
				},
				{
					Name: "Create blocker pod in rack1",
					CreatePods: []*v1.Pod{
						makeAssignedPod("existing1", "node1-rack1", "1"),
					},
				},
				{
					Name:                 "Verify that the blocker pod got scheduled",
					WaitForPodsScheduled: []string{"existing1"},
				},
				{
					Name:           "Create the PodGroup object that should be scheduled on one rack",
					CreatePodGroup: makeBasicPodGroup("pg1", "rack"),
				},
				{
					// Fixing test flakiness:
					// To make the test behave deterministically, first create 1 pod, based on which scores will be
					// calculated, and only add more pods once the first is scheduled.
					Name: "Create the first pod belonging to the podgroup",
					CreatePods: []*v1.Pod{
						makePod("p1", "pg1"),
					},
				},
				{
					Name:                 "Verify the pod is scheduled",
					WaitForPodsScheduled: []string{"p1"},
				},
				{
					Name: "Create other pods belonging to the podgroup, exceeding the capacity of rack1",
					CreatePods: []*v1.Pod{
						makePod("p2", "pg1"),
					},
				},
				{
					Name: "Verify that p1 got scheduled on rack1, which scored higher in mostAllocated strategy",
					VerifyAssignments: &stepsframework.VerifyAssignments{
						Pods:  []string{"p1"},
						Nodes: sets.New("node1-rack1"),
					},
				},
				{
					Name:                     "Verify that the other pod becomes unschedulable due to insufficient resources in the rack",
					WaitForPodsUnschedulable: []string{"p2"},
				},
				{
					Name:       "Remove the blocker pod",
					DeletePods: []string{"existing1"},
				},
				{
					Name:                 "Verify that both pods got scheduled",
					WaitForPodsScheduled: []string{"p1", "p2"},
				},
				{
					Name: "Verify that both are on the same rack",
					VerifyAssignments: &stepsframework.VerifyAssignments{
						Pods:  []string{"p1", "p2"},
						Nodes: sets.New("node1-rack1"),
					},
				},
			},
		},
	}

	for _, cpgEnabled := range []bool{false, true} {
		t.Run(fmt.Sprintf("CPG enabled: %v", cpgEnabled), func(t *testing.T) {
			runTestScenarios(t, tests, cpgEnabled)
		})
	}
}

func TestTopologyAwareSchedulingNominatedNode(t *testing.T) {
	tests := []scenario{
		{
			name: "gang prefers the rack matching the pods' nominated node",
			steps: []stepsframework.Step{
				{
					Name: "Create one node per rack. rack-1's node is smaller so MostAllocated scores it higher; rack-2 (nominated) fits the gang but scores lower, so without the NNN fix the gang deterministically lands on rack-1",
					CreateNodes: []*v1.Node{
						makeNode("node-rack1", "rack-1", "zone-1"),
						makeNodeWithCPU("node-rack2", "rack-2", "zone-1", "4"),
					},
				},
				{
					Name: "Create the gang pods before the PodGroup, so they wait gated in the queue",
					CreatePods: []*v1.Pod{
						makePod("p1", "pg1"),
						makePod("p2", "pg1"),
					},
				},
				{
					Name: "Nominate rack-2 for p1 via its status",
					UpdatePodStatus: &stepsframework.UpdatePod{
						PodName:  "p1",
						ModifyFn: func(p *v1.Pod) { p.Status.NominatedNodeName = "node-rack2" },
					},
				},
				{
					Name: "Nominate rack-2 for p2 via its status",
					UpdatePodStatus: &stepsframework.UpdatePod{
						PodName:  "p2",
						ModifyFn: func(p *v1.Pod) { p.Status.NominatedNodeName = "node-rack2" },
					},
				},
				{
					Name: "Wait until the queued pods carry the nominated node before opening the gate",
					WaitForPodsNominated: map[string]string{
						"p1": "node-rack2",
						"p2": "node-rack2",
					},
				},
				{
					Name:           "Create the PodGroup (gang, minCount=2), opening the gate",
					CreatePodGroup: makeGangPodGroup("pg1", "rack", 2),
				},
				{
					Name:                 "Verify the gang is scheduled",
					WaitForPodsScheduled: []string{"p1", "p2"},
				},
				{
					Name: "Verify the gang landed on rack-2, the nominated rack",
					VerifyAssignments: &stepsframework.VerifyAssignments{
						Pods:  []string{"p1", "p2"},
						Nodes: sets.New("node-rack2"),
					},
				},
			},
		},
		{
			name: "NNN outside the selected TAS domain does not prevent scheduling",
			steps: []stepsframework.Step{
				{
					Name: "Create a one-CPU node in rack-1 and a four-CPU node in rack-2",
					CreateNodes: []*v1.Node{
						makeNodeWithCPU("node-rack1", "rack-1", "zone-1", "1"),
						makeNodeWithCPU("node-rack2", "rack-2", "zone-1", "4"),
					},
				},
				{
					Name:       "Fill rack-1 with an unrelated assigned pod",
					CreatePods: []*v1.Pod{makeAssignedPod("existing", "node-rack1", "1")},
				},
				{
					Name:           "Create the gang with minCount=2",
					CreatePodGroup: makeGangPodGroup("pg1", "rack", 2),
				},
				{
					Name: "Create the first two pods",
					CreatePods: []*v1.Pod{
						makePod("p1", "pg1"),
						makePod("p2", "pg1"),
					},
				},
				{
					Name:                 "Wait for minCount to be satisfied",
					WaitForPodsScheduled: []string{"p1", "p2"},
				},
				{
					Name: "Verify the first two pods satisfied minCount on rack-2",
					VerifyAssignments: &stepsframework.VerifyAssignments{
						Pods:  []string{"p1", "p2"},
						Nodes: sets.New("node-rack2"),
					},
				},
				{
					Name:           "Delete the PodGroup so a new pod remains gated",
					DeletePodGroup: "pg1",
				},
				{
					Name:       "Create a third pod while the PodGroup is absent",
					CreatePods: []*v1.Pod{makePod("p3", "pg1")},
				},
				{
					Name:                                "Wait for the third pod to be gated on the missing PodGroup",
					WaitForPodsInIncompletePodGroupPods: []string{"p3"},
				},
				{
					Name: "Nominate the full node in rack-1 for the third pod",
					UpdatePodStatus: &stepsframework.UpdatePod{
						PodName:  "p3",
						ModifyFn: func(p *v1.Pod) { p.Status.NominatedNodeName = "node-rack1" },
					},
				},
				{
					Name: "Wait until the gated pod carries the nominated node",
					WaitForPodsNominated: map[string]string{
						"p3": "node-rack1",
					},
				},
				{
					Name:           "Re-create the PodGroup to move the third pod to the active queue",
					CreatePodGroup: makeGangPodGroup("pg1", "rack", 2),
				},
				{
					Name:                 "Verify the third pod schedules in the selected TAS domain",
					WaitForPodsScheduled: []string{"p3"},
				},
				{
					Name: "Verify the third pod landed on rack-2; its rack-1 NNN was outside the generated placement",
					VerifyAssignments: &stepsframework.VerifyAssignments{
						Pods:  []string{"p3"},
						Nodes: sets.New("node-rack2"),
					},
				},
			},
		},
	}

	runTestScenarios(t, tests, false)
}

// runTestScenarios runs every scenario as a subtest against a single apiserver.
func runTestScenarios(t *testing.T, tests []scenario, cpgEnabled bool, opts ...scheduler.Option) {
	featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
		features.CompositePodGroup:               cpgEnabled,
		features.GenericWorkload:                 true,
		features.TopologyAwareWorkloadScheduling: true,
	})
	// The apiserver serves the PodGroup APIs depending on these gates, so share one per combination.
	sharedAPICtx := testutils.InitTestAPIServer(t, "tas", nil)

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			runTestScenario(t, sharedAPICtx, tt, opts...)
		})
	}
}

// startTestScheduler creates a new namespace on the shared apiserver and starts a scheduler for one test case.
// When the test case ends, the scheduler is stopped and the resources that the test case created are deleted.
func startTestScheduler(t *testing.T, sharedAPICtx ktesting.TContext, nsPrefix string, opts ...scheduler.Option) *schedulerutils.TestContext {
	// Attribute scheduler logs to the test case rather than the test that owns the apiserver.
	tCtx := ktesting.Init(t)
	nsCtx := schedulerutils.WithNewNamespace(t, sharedAPICtx, nsPrefix).WithLogger(tCtx.Logger())
	opts = append([]scheduler.Option{
		scheduler.WithPodMaxBackoffSeconds(0),
		scheduler.WithPodInitialBackoffSeconds(0),
	}, opts...)
	testCtx := schedulerutils.InitTestSchedulerWithOptions(t, nsCtx, 0, opts...)
	schedulerutils.SyncSchedulerInformerFactory(testCtx)
	done := make(chan struct{})
	go func() {
		testCtx.Scheduler.Run(testCtx.SchedulerCtx)
		close(done)
	}()

	tCtx.CleanupCtx(func(cleanupCtx ktesting.TContext) {
		testCtx.SchedulerCloseFn()
		<-done
		testCtx.InformerFactory.Shutdown()
		if testCtx.DynInformerFactory != nil {
			testCtx.DynInformerFactory.Shutdown()
		}
		schedulerutils.CleanupPodGroupTestResources(cleanupCtx, testCtx.Client(), t, testCtx.Namespace())
	})
	return testCtx
}

func runTestScenario(t *testing.T, sharedAPICtx ktesting.TContext, tt scenario, opts ...scheduler.Option) {
	testCtx := startTestScheduler(t, sharedAPICtx, "tas", opts...)
	ns := testCtx.Namespace()

	workload := st.MakeWorkload().Name("workload").Namespace(ns).
		PodGroupTemplate(st.MakePodGroupTemplate().Name("t1").MinCount(1).Obj()).
		Obj()
	workloadStep := []stepsframework.Step{
		{
			Name:            "Creating workload",
			CreateWorkloads: []*schedulingapi.Workload{workload},
		},
	}
	if err := stepsframework.RunSteps(testCtx, t, ns, append(workloadStep, tt.steps...)); err != nil {
		t.Fatal(err)
	}
}

func TestTopologyAwareSchedulingWithPlacementLimit(t *testing.T) {
	tests := []scenario{
		{
			name: "basic podgroup co-locates on a single rack despite a restrictive placement limit",
			steps: []stepsframework.Step{
				{
					Name: "Create nodes in multiple racks, each rack able to fit the whole group",
					CreateNodes: []*v1.Node{
						makeNode("node1-rack1", "rack-1", "zone-1"),
						makeNode("node2-rack1", "rack-1", "zone-1"),
						makeNode("node3-rack2", "rack-2", "zone-1"),
						makeNode("node4-rack2", "rack-2", "zone-1"),
						makeNode("node5-rack3", "rack-3", "zone-2"),
						makeNode("node6-rack3", "rack-3", "zone-2"),
					},
				},
				{
					Name:           "Create the PodGroup constrained to a single rack",
					CreatePodGroup: makeBasicPodGroup("pg1", "rack"),
				},
				{
					Name: "Create all pods belonging to the podgroup",
					CreatePods: []*v1.Pod{
						makePod("p1", "pg1"),
						makePod("p2", "pg1"),
						makePod("p3", "pg1"),
					},
				},
				{
					Name:                 "Verify the entire podgroup is scheduled",
					WaitForPodsScheduled: []string{"p1", "p2", "p3"},
				},
				{
					Name: "Verify all pods landed on a single rack despite the limit",
					VerifyAssignedInOneDomain: &stepsframework.VerifyAssignedInOneDomain{
						Pods:        []string{"p1", "p2", "p3"},
						TopologyKey: "rack",
					},
				},
			},
		},
		{
			name: "restrictive placement limit still finds the only feasible rack for a gang",
			steps: []stepsframework.Step{
				{
					Name: "Create nodes in multiple racks; only rack-1 can fit the whole gang",
					CreateNodes: []*v1.Node{
						makeNode("node1-rack1", "rack-1", "zone-1"),
						makeNode("node2-rack1", "rack-1", "zone-1"),
						makeNode("node3-rack1", "rack-1", "zone-1"),
						makeNode("node4-rack2", "rack-2", "zone-1"),
						makeNode("node5-rack2", "rack-2", "zone-1"),
						makeNode("node6-zone2", "rack-3", "zone-2"),
					},
				},
				{
					Name: "Block rack-2 so it can no longer fit the whole gang",
					CreatePods: []*v1.Pod{
						makeAssignedPod("existing1", "node4-rack2", "2"),
					},
				},
				{
					Name:           "Create the PodGroup object (Gang with minCount=3) constrained to a single rack",
					CreatePodGroup: makeGangPodGroup("pg1", "rack", 3),
				},
				{
					Name: "Create all pods belonging to the gang",
					CreatePods: []*v1.Pod{
						makePod("p1", "pg1"),
						makePod("p2", "pg1"),
						makePod("p3", "pg1"),
					},
				},
				{
					Name:                 "Verify the entire gang is scheduled",
					WaitForPodsScheduled: []string{"p1", "p2", "p3"},
				},
				{
					Name: "Verify all pods landed on the only feasible rack",
					VerifyAssignments: &stepsframework.VerifyAssignments{
						Pods:  []string{"p1", "p2", "p3"},
						Nodes: sets.New("node1-rack1", "node2-rack1", "node3-rack1"),
					},
				},
			},
		},
	}

	// A low percentage forces the scheduler to score only a subset of the generated placements.
	percentageLimit := int32(1)
	runTestScenarios(t, tests, false, scheduler.WithPercentageOfPlacementsToScore(new(percentageLimit)))
}
