/*
Copyright 2015 The Kubernetes Authors.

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

package cache

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"

	v1 "k8s.io/api/core/v1"
	schedulingv1beta1 "k8s.io/api/scheduling/v1beta1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	"k8s.io/klog/v2"
	"k8s.io/klog/v2/ktesting"
	fwk "k8s.io/kube-scheduler/framework"
	"k8s.io/kubernetes/pkg/features"
	"k8s.io/kubernetes/pkg/scheduler/framework"
	"k8s.io/kubernetes/pkg/scheduler/metrics"
	st "k8s.io/kubernetes/pkg/scheduler/testing"
	schedutil "k8s.io/kubernetes/pkg/scheduler/util"
)

var nodeInfoCmpOpts = []cmp.Option{
	cmp.AllowUnexported(framework.NodeInfo{}),
	// This field needs to be ignored because we can't call AllowUnexported for type framework.podResource (it's not visible in this package).
	cmpopts.IgnoreFields(framework.PodInfo{}, "cachedResource"),
}

var podGroupStateCmpOpts = []cmp.Option{
	cmp.AllowUnexported(podGroupStateSnapshot{}, podGroupStateData{}, fwk.EntityKey{}),
	cmpopts.IgnoreFields(podGroupStateData{}, "generation"),
	cmpopts.EquateEmpty(),
}

func init() {
	metrics.Register()
}

func deepEqualWithoutGeneration(actual *nodeInfoListItem, expected *framework.NodeInfo) error {
	if (actual == nil) != (expected == nil) {
		return errors.New("one of the actual or expected is nil and the other is not")
	}
	// Ignore generation field.
	if actual != nil {
		actual.info.Generation = 0
	}
	if expected != nil {
		expected.Generation = 0
	}
	if actual != nil {
		if diff := cmp.Diff(expected, actual.info, nodeInfoCmpOpts...); diff != "" {
			return fmt.Errorf("Unexpected node info (-want,+got):\n%s", diff)
		}
	}
	return nil
}

type hostPortInfoParam struct {
	protocol, ip string
	port         int32
}

type hostPortInfoBuilder struct {
	inputs []hostPortInfoParam
}

func newHostPortInfoBuilder() *hostPortInfoBuilder {
	return &hostPortInfoBuilder{}
}

func (b *hostPortInfoBuilder) add(protocol, ip string, port int32) *hostPortInfoBuilder {
	b.inputs = append(b.inputs, hostPortInfoParam{protocol, ip, port})
	return b
}

func (b *hostPortInfoBuilder) build() fwk.HostPortInfo {
	res := make(fwk.HostPortInfo)
	for _, param := range b.inputs {
		res.Add(param.ip, param.protocol, param.port)
	}
	return res
}

func newNodeInfo(requestedResource *framework.Resource,
	nonzeroRequest *framework.Resource,
	pods []*v1.Pod,
	usedPorts fwk.HostPortInfo,
	imageStates map[string]*fwk.ImageStateSummary,
) *framework.NodeInfo {
	nodeInfo := framework.NewNodeInfo(pods...)
	nodeInfo.Requested = requestedResource
	nodeInfo.NonZeroRequested = nonzeroRequest
	nodeInfo.UsedPorts = usedPorts
	nodeInfo.ImageStates = imageStates
	return nodeInfo
}

// TestAssumePodScheduled tests that after a pod is assumed, its information is aggregated
// on node level.
func TestAssumePodScheduled(t *testing.T) {
	nodeName := "node"
	testPods := []*v1.Pod{
		makeBasePod(t, nodeName, "test-resource-request-and-port-0", "100m", "500", "", []v1.ContainerPort{{HostIP: "127.0.0.1", HostPort: 80, Protocol: "TCP"}}),
		makeBasePod(t, nodeName, "test-resource-request-and-port-1", "100m", "500", "", []v1.ContainerPort{{HostIP: "127.0.0.1", HostPort: 80, Protocol: "TCP"}}),
		makeBasePod(t, nodeName, "test-resource-request-and-port-2", "200m", "1Ki", "", []v1.ContainerPort{{HostIP: "127.0.0.1", HostPort: 8080, Protocol: "TCP"}}),
		makeBasePod(t, nodeName, "test-nonzero-request", "", "", "", []v1.ContainerPort{{HostIP: "127.0.0.1", HostPort: 80, Protocol: "TCP"}}),
		makeBasePod(t, nodeName, "test-extended-resource-1", "100m", "500", "example.com/foo:3", []v1.ContainerPort{{HostIP: "127.0.0.1", HostPort: 80, Protocol: "TCP"}}),
		makeBasePod(t, nodeName, "test-extended-resource-2", "200m", "1Ki", "example.com/foo:5", []v1.ContainerPort{{HostIP: "127.0.0.1", HostPort: 8080, Protocol: "TCP"}}),
		makeBasePod(t, nodeName, "test-extended-key", "100m", "500", "random-invalid-extended-key:100", []v1.ContainerPort{{}}),
	}

	tests := []struct {
		name string
		pods []*v1.Pod

		wNodeInfo *framework.NodeInfo
	}{{
		name: "assumed one pod with resource request and used ports",
		pods: []*v1.Pod{testPods[0]},
		wNodeInfo: newNodeInfo(
			&framework.Resource{
				MilliCPU: 100,
				Memory:   500,
			},
			&framework.Resource{
				MilliCPU: 100,
				Memory:   500,
			},
			[]*v1.Pod{testPods[0]},
			newHostPortInfoBuilder().add("TCP", "127.0.0.1", 80).build(),
			make(map[string]*fwk.ImageStateSummary),
		),
	}, {
		name: "node requested resource are equal to the sum of the assumed pods requested resource, node contains host ports defined by pods",
		pods: []*v1.Pod{testPods[1], testPods[2]},
		wNodeInfo: newNodeInfo(
			&framework.Resource{
				MilliCPU: 300,
				Memory:   1524,
			},
			&framework.Resource{
				MilliCPU: 300,
				Memory:   1524,
			},
			[]*v1.Pod{testPods[1], testPods[2]},
			newHostPortInfoBuilder().add("TCP", "127.0.0.1", 80).add("TCP", "127.0.0.1", 8080).build(),
			make(map[string]*fwk.ImageStateSummary),
		),
	}, { // test non-zero request
		name: "assumed pod without resource request",
		pods: []*v1.Pod{testPods[3]},
		wNodeInfo: newNodeInfo(
			&framework.Resource{
				MilliCPU: 0,
				Memory:   0,
			},
			&framework.Resource{
				MilliCPU: schedutil.DefaultMilliCPURequest,
				Memory:   schedutil.DefaultMemoryRequest,
			},
			[]*v1.Pod{testPods[3]},
			newHostPortInfoBuilder().add("TCP", "127.0.0.1", 80).build(),
			make(map[string]*fwk.ImageStateSummary),
		),
	}, {
		name: "assumed one pod with extended resource",
		pods: []*v1.Pod{testPods[4]},
		wNodeInfo: newNodeInfo(
			&framework.Resource{
				MilliCPU:        100,
				Memory:          500,
				ScalarResources: map[v1.ResourceName]int64{"example.com/foo": 3},
			},
			&framework.Resource{
				MilliCPU: 100,
				Memory:   500,
			},
			[]*v1.Pod{testPods[4]},
			newHostPortInfoBuilder().add("TCP", "127.0.0.1", 80).build(),
			make(map[string]*fwk.ImageStateSummary),
		),
	}, {
		name: "assumed two pods with extended resources",
		pods: []*v1.Pod{testPods[4], testPods[5]},
		wNodeInfo: newNodeInfo(
			&framework.Resource{
				MilliCPU:        300,
				Memory:          1524,
				ScalarResources: map[v1.ResourceName]int64{"example.com/foo": 8},
			},
			&framework.Resource{
				MilliCPU: 300,
				Memory:   1524,
			},
			[]*v1.Pod{testPods[4], testPods[5]},
			newHostPortInfoBuilder().add("TCP", "127.0.0.1", 80).add("TCP", "127.0.0.1", 8080).build(),
			make(map[string]*fwk.ImageStateSummary),
		),
	}, {
		name: "assumed pod with random invalid extended resource key",
		pods: []*v1.Pod{testPods[6]},
		wNodeInfo: newNodeInfo(
			&framework.Resource{
				MilliCPU: 100,
				Memory:   500,
			},
			&framework.Resource{
				MilliCPU: 100,
				Memory:   500,
			},
			[]*v1.Pod{testPods[6]},
			newHostPortInfoBuilder().build(),
			make(map[string]*fwk.ImageStateSummary),
		),
	},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			logger, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			cache := newCache(ctx, time.Second, nil, false, false)
			for _, pod := range tc.pods {
				if err := cache.AssumePod(logger, pod); err != nil {
					t.Fatalf("AssumePod failed: %v", err)
				}
				// pod already in cache so can't be assumed
				if err := cache.AssumePod(logger, pod); err == nil {
					t.Error("expected error, no error found")
				}
			}
			n := cache.nodes[nodeName]
			if err := deepEqualWithoutGeneration(n, tc.wNodeInfo); err != nil {
				t.Error(err)
			}

			for _, pod := range tc.pods {
				if err := cache.ForgetPod(logger, pod); err != nil {
					t.Fatalf("ForgetPod failed: %v", err)
				}
				if err := isForgottenFromCache(pod, cache); err != nil {
					t.Errorf("pod %s: %v", pod.Name, err)
				}
			}
		})
	}
}

// TestAddPodWillConfirm tests that a pod being Add()ed will be confirmed if assumed.
func TestAddPodWillConfirm(t *testing.T) {
	nodeName := "node"

	testPods := []*v1.Pod{
		makeBasePod(t, nodeName, "test-1", "100m", "500", "", []v1.ContainerPort{{HostIP: "127.0.0.1", HostPort: 80, Protocol: "TCP"}}),
		makeBasePod(t, nodeName, "test-2", "200m", "1Ki", "", []v1.ContainerPort{{HostIP: "127.0.0.1", HostPort: 8080, Protocol: "TCP"}}),
	}
	test := struct {
		podsToAssume []*v1.Pod
		podsToAdd    []*v1.Pod

		wNodeInfo *framework.NodeInfo
	}{ // two pod were assumed at same time. But first one is called Add() and gets confirmed.
		podsToAssume: []*v1.Pod{testPods[0], testPods[1]},
		podsToAdd:    []*v1.Pod{testPods[0]},
		wNodeInfo: newNodeInfo(
			&framework.Resource{
				MilliCPU: 100,
				Memory:   500,
			},
			&framework.Resource{
				MilliCPU: 100,
				Memory:   500,
			},
			[]*v1.Pod{testPods[0]},
			newHostPortInfoBuilder().add("TCP", "127.0.0.1", 80).build(),
			make(map[string]*fwk.ImageStateSummary),
		),
	}

	logger, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	cache := newCache(ctx, time.Second, nil, false, false)
	for _, podToAssume := range test.podsToAssume {
		if err := cache.AssumePod(logger, podToAssume); err != nil {
			t.Fatalf("assumePod failed: %v", err)
		}
	}
	for _, podToAdd := range test.podsToAdd {
		if err := cache.AddPod(logger, podToAdd); err != nil {
			t.Fatalf("AddPod failed: %v", err)
		}
		// pod already in added state
		if err := cache.AddPod(logger, podToAdd); err == nil {
			t.Error("expected error, no error found")
		}
	}

	for _, podToAssume := range test.podsToAssume {
		assumed, err := cache.IsAssumedPod(podToAssume)
		if err != nil {
			t.Fatalf("IsAssumedPod failed: %v", err)
		}
		if !assumed {
			continue
		}
		if err = cache.ForgetPod(logger, podToAssume); err != nil {
			t.Fatalf("ForgetPod failed: %v", err)
		}
	}

	n := cache.nodes[nodeName]
	if err := deepEqualWithoutGeneration(n, test.wNodeInfo); err != nil {
		t.Error(err)
	}
}

func TestDump(t *testing.T) {
	nodeName := "node"

	testPods := []*v1.Pod{
		makeBasePod(t, nodeName, "test-1", "100m", "500", "", []v1.ContainerPort{{HostIP: "127.0.0.1", HostPort: 80, Protocol: "TCP"}}),
		makeBasePod(t, nodeName, "test-2", "200m", "1Ki", "", []v1.ContainerPort{{HostIP: "127.0.0.1", HostPort: 80, Protocol: "TCP"}}),
	}
	test := struct {
		podsToAssume []*v1.Pod
		podsToAdd    []*v1.Pod
	}{ // two pod were assumed at same time. But first one is called Add() and gets confirmed.
		podsToAssume: []*v1.Pod{testPods[0], testPods[1]},
		podsToAdd:    []*v1.Pod{testPods[0]},
	}

	logger, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	cache := newCache(ctx, time.Second, nil, false, false)
	for _, podToAssume := range test.podsToAssume {
		if err := cache.AssumePod(logger, podToAssume); err != nil {
			t.Errorf("assumePod failed: %v", err)
		}
	}
	for _, podToAdd := range test.podsToAdd {
		if err := cache.AddPod(logger, podToAdd); err != nil {
			t.Errorf("AddPod failed: %v", err)
		}
	}

	snapshot := cache.Dump()
	if len(snapshot.Nodes) != len(cache.nodes) {
		t.Errorf("Unequal number of nodes in the cache and its snapshot. expected: %v, got: %v", len(cache.nodes), len(snapshot.Nodes))
	}
	for name, ni := range snapshot.Nodes {
		nItem := cache.nodes[name]
		if diff := cmp.Diff(nItem.info, ni, nodeInfoCmpOpts...); diff != "" {
			t.Errorf("Unexpected node info (-want,+got):\n%s", diff)
		}
	}
	if diff := cmp.Diff(cache.assumedPods, snapshot.AssumedPods); diff != "" {
		t.Errorf("Unexpected assumedPods (-want,+got):\n%s", diff)
	}

}

// TestAddPodAlwaysUpdatePodInfoInNodeInfo tests that AddPod method always updates PodInfo in NodeInfo,
// even when the Pod is assumed one.
func TestAddPodAlwaysUpdatesPodInfoInNodeInfo(t *testing.T) {
	logger, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	p1 := makeBasePod(t, "node1", "test-1", "100m", "500", "", []v1.ContainerPort{{HostPort: 80}})

	p2 := p1.DeepCopy()
	p2.Status.Conditions = append(p1.Status.Conditions, v1.PodCondition{
		Type:   v1.PodScheduled,
		Status: v1.ConditionTrue,
	})

	test := struct {
		podsToAssume         []*v1.Pod
		podsToAddAfterAssume []*v1.Pod
		nodeInfo             map[string]*framework.NodeInfo
	}{
		podsToAssume:         []*v1.Pod{p1},
		podsToAddAfterAssume: []*v1.Pod{p2},
		nodeInfo: map[string]*framework.NodeInfo{
			"node1": newNodeInfo(
				&framework.Resource{
					MilliCPU: 100,
					Memory:   500,
				},
				&framework.Resource{
					MilliCPU: 100,
					Memory:   500,
				},
				[]*v1.Pod{p2},
				newHostPortInfoBuilder().add("TCP", "0.0.0.0", 80).build(),
				make(map[string]*fwk.ImageStateSummary),
			),
		},
	}

	cache := newCache(ctx, time.Second, nil, false, false)
	for _, podToAssume := range test.podsToAssume {
		if err := cache.AssumePod(logger, podToAssume); err != nil {
			t.Fatalf("assumePod failed: %v", err)
		}
	}
	for _, podToAdd := range test.podsToAddAfterAssume {
		if err := cache.AddPod(logger, podToAdd); err != nil {
			t.Fatalf("AddPod failed: %v", err)
		}
	}
	for nodeName, expected := range test.nodeInfo {
		n := cache.nodes[nodeName]
		if err := deepEqualWithoutGeneration(n, expected); err != nil {
			t.Errorf("node %q: %v", nodeName, err)
		}
	}
}

// TestAddPodWillReplaceAssumed tests that a pod being Add()ed will replace any assumed pod.
func TestAddPodWillReplaceAssumed(t *testing.T) {
	assumedPod := makeBasePod(t, "assumed-node-1", "test-1", "100m", "500", "", []v1.ContainerPort{{HostPort: 80}})
	addedPod := makeBasePod(t, "actual-node", "test-1", "100m", "500", "", []v1.ContainerPort{{HostPort: 80}})
	updatedPod := makeBasePod(t, "actual-node", "test-1", "200m", "500", "", []v1.ContainerPort{{HostPort: 90}})

	test := struct {
		podsToAssume []*v1.Pod
		podsToAdd    []*v1.Pod
		podsToUpdate [][]*v1.Pod

		wNodeInfo map[string]*framework.NodeInfo
	}{
		podsToAssume: []*v1.Pod{assumedPod.DeepCopy()},
		podsToAdd:    []*v1.Pod{addedPod.DeepCopy()},
		podsToUpdate: [][]*v1.Pod{{addedPod.DeepCopy(), updatedPod.DeepCopy()}},
		wNodeInfo: map[string]*framework.NodeInfo{
			"assumed-node": nil,
			"actual-node": newNodeInfo(
				&framework.Resource{
					MilliCPU: 200,
					Memory:   500,
				},
				&framework.Resource{
					MilliCPU: 200,
					Memory:   500,
				},
				[]*v1.Pod{updatedPod.DeepCopy()},
				newHostPortInfoBuilder().add("TCP", "0.0.0.0", 90).build(),
				make(map[string]*fwk.ImageStateSummary),
			),
		},
	}

	logger, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	cache := newCache(ctx, time.Second, nil, false, false)
	for _, podToAssume := range test.podsToAssume {
		if err := cache.AssumePod(logger, podToAssume); err != nil {
			t.Fatalf("assumePod failed: %v", err)
		}
	}
	for _, podToAdd := range test.podsToAdd {
		if err := cache.AddPod(logger, podToAdd); err != nil {
			t.Fatalf("AddPod failed: %v", err)
		}
	}
	for _, podToUpdate := range test.podsToUpdate {
		if err := cache.UpdatePod(logger, podToUpdate[0], podToUpdate[1]); err != nil {
			t.Fatalf("UpdatePod failed: %v", err)
		}
	}
	for nodeName, expected := range test.wNodeInfo {
		n := cache.nodes[nodeName]
		if err := deepEqualWithoutGeneration(n, expected); err != nil {
			t.Errorf("node %q: %v", nodeName, err)
		}
	}
}

// TestUpdatePod tests that a pod will be updated if added before.
func TestUpdatePod(t *testing.T) {
	nodeName := "node"
	testPods := []*v1.Pod{
		makeBasePod(t, nodeName, "test", "100m", "500", "", []v1.ContainerPort{{HostIP: "127.0.0.1", HostPort: 80, Protocol: "TCP"}}),
		makeBasePod(t, nodeName, "test", "200m", "1Ki", "", []v1.ContainerPort{{HostIP: "127.0.0.1", HostPort: 8080, Protocol: "TCP"}}),
	}
	test := struct {
		podsToAdd    []*v1.Pod
		podsToUpdate []*v1.Pod

		wNodeInfo []*framework.NodeInfo
	}{ // add a pod and then update it twice
		podsToAdd:    []*v1.Pod{testPods[0]},
		podsToUpdate: []*v1.Pod{testPods[0], testPods[1], testPods[0]},
		wNodeInfo: []*framework.NodeInfo{newNodeInfo(
			&framework.Resource{
				MilliCPU: 200,
				Memory:   1024,
			},
			&framework.Resource{
				MilliCPU: 200,
				Memory:   1024,
			},
			[]*v1.Pod{testPods[1]},
			newHostPortInfoBuilder().add("TCP", "127.0.0.1", 8080).build(),
			make(map[string]*fwk.ImageStateSummary),
		), newNodeInfo(
			&framework.Resource{
				MilliCPU: 100,
				Memory:   500,
			},
			&framework.Resource{
				MilliCPU: 100,
				Memory:   500,
			},
			[]*v1.Pod{testPods[0]},
			newHostPortInfoBuilder().add("TCP", "127.0.0.1", 80).build(),
			make(map[string]*fwk.ImageStateSummary),
		)},
	}

	logger, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	cache := newCache(ctx, time.Second, nil, false, false)
	for _, podToAdd := range test.podsToAdd {
		if err := cache.AddPod(logger, podToAdd); err != nil {
			t.Fatalf("AddPod failed: %v", err)
		}
	}

	for j := range test.podsToUpdate {
		if j == 0 {
			continue
		}
		if err := cache.UpdatePod(logger, test.podsToUpdate[j-1], test.podsToUpdate[j]); err != nil {
			t.Fatalf("UpdatePod failed: %v", err)
		}
		n := cache.nodes[nodeName]
		if err := deepEqualWithoutGeneration(n, test.wNodeInfo[j-1]); err != nil {
			t.Errorf("update %d: %v", j, err)
		}
	}
}

// TestUpdatePodAndGet tests get always return latest pod state
func TestUpdatePodAndGet(t *testing.T) {
	nodeName := "node"
	testPods := []*v1.Pod{
		makeBasePod(t, nodeName, "test", "100m", "500", "", []v1.ContainerPort{{HostIP: "127.0.0.1", HostPort: 80, Protocol: "TCP"}}),
		makeBasePod(t, nodeName, "test", "200m", "1Ki", "", []v1.ContainerPort{{HostIP: "127.0.0.1", HostPort: 8080, Protocol: "TCP"}}),
	}
	tests := []struct {
		name        string
		pod         *v1.Pod
		podToUpdate *v1.Pod
		handler     func(logger klog.Logger, cache Cache, pod *v1.Pod) error
		assumePod   bool
	}{
		{
			name:        "do not update pod when pod information has not changed",
			pod:         testPods[0],
			podToUpdate: testPods[0],
			handler: func(logger klog.Logger, cache Cache, pod *v1.Pod) error {
				return cache.AssumePod(logger, pod)
			},
			assumePod: true,
		},
		{
			name:        "update  pod when pod information changed",
			pod:         testPods[0],
			podToUpdate: testPods[1],
			handler: func(logger klog.Logger, cache Cache, pod *v1.Pod) error {
				return cache.AddPod(logger, pod)
			},
			assumePod: false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			logger, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			cache := newCache(ctx, time.Second, nil, false, false)
			// trying to get an unknown pod should return an error
			// podToUpdate has not been added yet
			if _, err := cache.GetPod(tc.podToUpdate); err == nil {
				t.Error("expected error, no error found")
			}

			// trying to update an unknown pod should return an error
			// pod has not been added yet
			if err := cache.UpdatePod(logger, tc.pod, tc.podToUpdate); err == nil {
				t.Error("expected error, no error found")
			}

			if err := tc.handler(logger, cache, tc.pod); err != nil {
				t.Fatalf("unexpected err: %v", err)
			}

			if !tc.assumePod {
				if err := cache.UpdatePod(logger, tc.pod, tc.podToUpdate); err != nil {
					t.Fatalf("UpdatePod failed: %v", err)
				}
			}

			cachedPod, err := cache.GetPod(tc.pod)
			if err != nil {
				t.Fatalf("GetPod failed: %v", err)
			}
			if diff := cmp.Diff(tc.podToUpdate, cachedPod); diff != "" {
				t.Fatalf("Unexpected pod (-want, +got):\n%s", diff)
			}
		})
	}
}

func makePodWithEphemeralStorage(nodeName, ephemeralStorage string) *v1.Pod {
	return st.MakePod().Name("pod-with-ephemeral-storage").Namespace("default-namespace").UID("pod-with-ephemeral-storage").Req(
		map[v1.ResourceName]string{
			v1.ResourceEphemeralStorage: ephemeralStorage,
		},
	).Node(nodeName).Obj()
}

func TestEphemeralStorageResource(t *testing.T) {
	nodeName := "node"
	podE := makePodWithEphemeralStorage(nodeName, "500")
	test := struct {
		pod       *v1.Pod
		wNodeInfo *framework.NodeInfo
	}{
		pod: podE,
		wNodeInfo: newNodeInfo(
			&framework.Resource{
				EphemeralStorage: 500,
			},
			&framework.Resource{
				MilliCPU: schedutil.DefaultMilliCPURequest,
				Memory:   schedutil.DefaultMemoryRequest,
			},
			[]*v1.Pod{podE},
			fwk.HostPortInfo{},
			make(map[string]*fwk.ImageStateSummary),
		),
	}
	logger, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	cache := newCache(ctx, time.Second, nil, false, false)
	if err := cache.AddPod(logger, test.pod); err != nil {
		t.Fatalf("AddPod failed: %v", err)
	}
	n := cache.nodes[nodeName]
	if err := deepEqualWithoutGeneration(n, test.wNodeInfo); err != nil {
		t.Error(err)
	}

	if err := cache.RemovePod(logger, test.pod); err != nil {
		t.Fatalf("RemovePod failed: %v", err)
	}
	if _, err := cache.GetPod(test.pod); err == nil {
		t.Errorf("pod was not deleted")
	}
}

func Test_AddPodGroupMember(t *testing.T) {
	podWithNoPodGroup := st.MakePod().Namespace("namespace").Name("non-workload-pod").Obj()
	unscheduledPodGroupMember := st.MakePod().Namespace("namespace").Name("unscheduled-pod").PodGroupName("pg").Obj()
	assignedPodGroupMember := st.MakePod().Namespace("namespace").Name("assigned-pod").Node("node1").PodGroupName("pg").Obj()
	podGroup := st.MakePodGroup().Namespace("namespace").Name("pg").Obj()

	tests := []struct {
		name                    string
		initPodGroup            *schedulingv1beta1.PodGroup
		pod                     *v1.Pod
		genericWorkloadEnabled  bool
		expectInUnscheduledPods bool
		expectInAssignedPods    bool
	}{
		{
			name:                   "add pod group member with GenericWorkload disabled should be no-op",
			pod:                    unscheduledPodGroupMember,
			genericWorkloadEnabled: false,
		},
		{
			name:                   "add pod with no pod group name",
			pod:                    podWithNoPodGroup,
			genericWorkloadEnabled: true,
		},
		{
			name:                    "add unscheduled pod group member",
			pod:                     unscheduledPodGroupMember,
			genericWorkloadEnabled:  true,
			expectInUnscheduledPods: true,
		},
		{
			name:                   "add assigned pod group member",
			pod:                    assignedPodGroupMember,
			genericWorkloadEnabled: true,
			expectInAssignedPods:   true,
		},
		{
			name:                   "add assigned pod group member when state already exists (from PodGroup object)",
			initPodGroup:           podGroup,
			pod:                    assignedPodGroupMember,
			genericWorkloadEnabled: true,
			expectInAssignedPods:   true,
		},
	}

	for _, tt := range tests {
		for _, cpgEnabled := range []bool{true, false} {
			t.Run(fmt.Sprintf("%v, cpgEnabled=%v", tt.name, cpgEnabled), func(t *testing.T) {
				cache := newCache(context.Background(), time.Second, nil, tt.genericWorkloadEnabled, cpgEnabled)
				if tt.initPodGroup != nil {
					cache.AddGenericPodGroup(fwk.NewGenericPodGroup(tt.initPodGroup))
				}

				cache.AddPodGroupMember(tt.pod)

				if !tt.genericWorkloadEnabled || tt.pod.Spec.SchedulingGroup == nil {
					if count := len(cache.podGroupStates); count != 0 {
						t.Errorf("Expected no pod groups states to exist in cache, but found %d", count)
					}
					return
				}

				podGroupState, err := cache.PodGroupStates().Get(tt.pod.Namespace, *tt.pod.Spec.SchedulingGroup.PodGroupName)
				if err != nil {
					t.Fatalf("Unexpected error getting pod group state: %v", err)
				}

				_, inUnscheduledPods := podGroupState.UnscheduledPods()[tt.pod.Name]
				if inUnscheduledPods != tt.expectInUnscheduledPods {
					t.Errorf("expected pod in UnscheduledPods: %v, got %v", tt.expectInUnscheduledPods, inUnscheduledPods)
				}

				if inAssignedPods := podGroupState.AssignedPods().Has(tt.pod.UID); inAssignedPods != tt.expectInAssignedPods {
					t.Errorf("expected pod in AssignedPods: %v, got %v", tt.expectInAssignedPods, inAssignedPods)
				}
			})
		}
	}
}

func Test_UpdatePodGroupMember(t *testing.T) {
	podGroupName := "pg"
	// unscheduled pod with a pod group name
	pod := st.MakePod().Namespace("namespace").Name("unscheduled-pod").UID("pod1").
		PodGroupName(podGroupName).Obj()
	// updated unscheduled pod with a pod group name
	updatedPod := st.MakePod().Namespace("namespace").Name("unscheduled-pod").UID("pod1").
		Labels(map[string]string{"foo": "bar"}).PodGroupName(podGroupName).Obj()
	// assigned pod with a pod group name
	assignedPod := st.MakePod().Namespace("namespace").Name("assigned-pod").UID("pod2").Node("node").PodGroupName(podGroupName).Obj()
	// pod with no pod group name
	noPodGroupPod := st.MakePod().Namespace("namespace").Name("no-pod-group-pod").UID("pod3").Obj()
	// updated pod with no pod group name
	updatedNoPodGroupPod := st.MakePod().Namespace("namespace").Name("no-pod-group-pod").UID("pod3").
		Labels(map[string]string{"foo": "bar"}).Obj()

	tests := []struct {
		name                    string
		isAssumedPod            bool
		oldPod                  *v1.Pod
		newPod                  *v1.Pod
		genericWorkloadEnabled  bool
		expectInAssumedPods     bool
		expectInUnscheduledPods bool
		expectInAssignedPods    bool
	}{
		{
			name:                   "update a pod group member with GenericWorkload disabled should be a no-op",
			oldPod:                 pod,
			newPod:                 updatedPod,
			genericWorkloadEnabled: false,
		},
		{
			name:                   "update a pod with no pod group name",
			oldPod:                 noPodGroupPod,
			newPod:                 updatedNoPodGroupPod,
			genericWorkloadEnabled: true,
		},
		{
			name:                    "update a pod group member, add label",
			isAssumedPod:            true,
			oldPod:                  pod,
			newPod:                  updatedPod,
			genericWorkloadEnabled:  true,
			expectInUnscheduledPods: true,
		},
		{
			name:                   "update an unscheduled pod group member, set NodeName",
			isAssumedPod:           true,
			oldPod:                 pod,
			newPod:                 assignedPod,
			genericWorkloadEnabled: true,
			expectInAssignedPods:   true,
		},
	}

	for _, tt := range tests {
		for _, cpgEnabled := range []bool{true, false} {
			t.Run(fmt.Sprintf("%v, cpgEnabled=%v", tt.name, cpgEnabled), func(t *testing.T) {
				logger, _ := ktesting.NewTestContext(t)
				cache := newCache(context.Background(), time.Second, nil, tt.genericWorkloadEnabled, cpgEnabled)
				cache.AddPodGroupMember(tt.oldPod)

				newPod := tt.newPod
				if newPod == nil {
					newPod = tt.oldPod
				}
				cache.UpdatePodGroupMember(logger, tt.oldPod, newPod)

				if !tt.genericWorkloadEnabled || newPod.Spec.SchedulingGroup == nil {
					if count := len(cache.podGroupStates); count != 0 {
						t.Errorf("Expected no pod groups states to exist in cache, but found %d", count)
					}
					return
				}

				podGroupState, err := cache.PodGroupStates().Get(newPod.Namespace, *newPod.Spec.SchedulingGroup.PodGroupName)
				if err != nil {
					t.Fatalf("Unexpected error getting pod group state: %v", err)
				}

				_, inUnscheduledPods := podGroupState.UnscheduledPods()[newPod.Name]
				if inUnscheduledPods != tt.expectInUnscheduledPods {
					t.Errorf("expected pod in UnscheduledPods: %v, got %v", tt.expectInUnscheduledPods, inUnscheduledPods)
				}

				if inAssignedPods := podGroupState.AssignedPods().Has(newPod.UID); inAssignedPods != tt.expectInAssignedPods {
					t.Errorf("expected pod in AssignedPods: %v, got %v", tt.expectInAssignedPods, inAssignedPods)
				}

				if inAssumedPods := podGroupState.AssumedPods().Has(newPod.UID); inAssumedPods != tt.expectInAssumedPods {
					t.Errorf("expected pod in AssumedPods: %v, got %v", tt.expectInAssumedPods, inAssumedPods)
				}

				key := fwk.PodGroupKey(newPod.Namespace, *newPod.Spec.SchedulingGroup.PodGroupName)
				gotPod := cache.podGroupStates[key].allPods[newPod.UID]
				if diff := cmp.Diff(tt.newPod, gotPod); diff != "" {
					t.Errorf("stored pod does not match newPod (-want +got):\n%s", diff)
				}
			})
		}
	}
}

func Test_RemovePodGroupMember(t *testing.T) {
	podGroupName := "pg"
	pod1 := st.MakePod().Namespace("namespace").Name("unscheduled-pod").UID("pod1").
		PodGroupName(podGroupName).Obj()
	pod2 := st.MakePod().Namespace("namespace").Name("assigned-pod").UID("pod2").Node("node").
		PodGroupName(podGroupName).Obj()
	podGroup := st.MakePodGroup().Namespace("namespace").Name(podGroupName).Obj()

	tests := []struct {
		name                     string
		initPods                 []*v1.Pod
		initPodGroup             *schedulingv1beta1.PodGroup
		podToDelete              *v1.Pod
		expectPodGroupStateCount int
		genericWorkloadEnabled   bool
	}{
		{
			name:                     "remove a pod from a group with multiple pods",
			initPods:                 []*v1.Pod{pod1, pod2},
			podToDelete:              pod1,
			expectPodGroupStateCount: 1,
			genericWorkloadEnabled:   true,
		},
		{
			name:                     "remove a last pod from a group",
			initPods:                 []*v1.Pod{pod1},
			podToDelete:              pod1,
			expectPodGroupStateCount: 0,
			genericWorkloadEnabled:   true,
		},
		{
			name:                     "remove a last pod from a group when PodGroup object still exists shouldn't remove the state",
			initPods:                 []*v1.Pod{pod1},
			initPodGroup:             podGroup,
			podToDelete:              pod1,
			expectPodGroupStateCount: 1,
			genericWorkloadEnabled:   true,
		},
		{
			name:                     "remove a non-existent pod from a group should be a no-op",
			podToDelete:              pod1,
			expectPodGroupStateCount: 0,
			genericWorkloadEnabled:   true,
		},
		{
			name:                     "remove a pod with GenericWorkload disabled should be a no-op",
			initPods:                 []*v1.Pod{pod1},
			expectPodGroupStateCount: 0,
			podToDelete:              pod1,
			genericWorkloadEnabled:   false,
		},
	}

	for _, tt := range tests {
		for _, cpgEnabled := range []bool{true, false} {
			t.Run(fmt.Sprintf("%v, cpgEnabled=%v", tt.name, cpgEnabled), func(t *testing.T) {
				cache := newCache(context.Background(), time.Second, nil, tt.genericWorkloadEnabled, cpgEnabled)

				if tt.initPodGroup != nil {
					cache.AddGenericPodGroup(fwk.NewGenericPodGroup(tt.initPodGroup))
				}

				for _, pod := range tt.initPods {
					cache.AddPodGroupMember(pod)
				}

				cache.RemovePodGroupMember(tt.podToDelete)

				podGroupStateCount := len(cache.podGroupStates)
				if podGroupStateCount != tt.expectPodGroupStateCount {
					t.Errorf("expected %d pod groups remaining, got %d", tt.expectPodGroupStateCount, podGroupStateCount)
				}

				if podGroupStateCount == 0 {
					return
				}

				podGroupState, err := cache.PodGroupStates().Get(tt.podToDelete.Namespace, *tt.podToDelete.Spec.SchedulingGroup.PodGroupName)
				if err != nil {
					t.Fatalf("Unexpected error getting pod group state: %v", err)
				}

				if podGroupState.AllPods().Has(tt.podToDelete.UID) {
					t.Errorf("Expected pod %s to be deleted from pod group but it still exists", tt.podToDelete.UID)
				}
			})
		}
	}
}

func Test_AddPodGroup(t *testing.T) {
	podGroup := st.MakePodGroup().Namespace("ns").Name("pg").Obj()
	pod := st.MakePod().Namespace("ns").Name("pod1").PodGroupName("pg").Obj()

	pg1 := st.MakePodGroup().Name("pg1").Namespace("ns1").UID("uid1").Obj()
	pg2 := st.MakePodGroup().Name("pg2").Namespace("ns1").UID("uid2").Obj()
	pg3WithParent := st.MakePodGroup().Name("pg3").Namespace("ns1").UID("uid3").ParentCompositePodGroup("cpg1").Obj()
	pg4WithParent := st.MakePodGroup().Name("pg4").Namespace("ns1").UID("uid4").ParentCompositePodGroup("cpg1").Obj()
	cpgChild := st.MakeCompositePodGroup().Name("cpgChild").Namespace("ns1").ParentCompositePodGroup("cpg1").Obj()

	cpg1Key := fwk.CompositePodGroupKey("ns1", "cpg1")

	tests := []struct {
		name                     string
		compositePodGroupEnabled bool
		initPod                  *v1.Pod // From old tests
		initialCPGs              []*schedulingv1beta1.CompositePodGroup
		podGroupsToAdd           []*schedulingv1beta1.PodGroup
		wantPodGroups            map[fwk.EntityKey]*schedulingv1beta1.PodGroup
		wantChildren             map[fwk.EntityKey]sets.Set[fwk.EntityKey]
	}{
		{
			name:                     "add pod group",
			podGroupsToAdd:           []*schedulingv1beta1.PodGroup{podGroup},
			compositePodGroupEnabled: true,
			wantPodGroups: map[fwk.EntityKey]*schedulingv1beta1.PodGroup{
				fwk.PodGroupKey("ns", "pg"): podGroup,
			},
			wantChildren: map[fwk.EntityKey]sets.Set[fwk.EntityKey]{},
		},
		{
			name:                     "add pod group when state already exists (from pod group members)",
			initPod:                  pod,
			podGroupsToAdd:           []*schedulingv1beta1.PodGroup{podGroup},
			compositePodGroupEnabled: true,
			wantPodGroups: map[fwk.EntityKey]*schedulingv1beta1.PodGroup{
				fwk.PodGroupKey("ns", "pg"): podGroup,
			},
			wantChildren: map[fwk.EntityKey]sets.Set[fwk.EntityKey]{},
		},
		{
			name:                     "add single pod group (hierarchical)",
			compositePodGroupEnabled: true,
			podGroupsToAdd:           []*schedulingv1beta1.PodGroup{pg1},
			wantPodGroups: map[fwk.EntityKey]*schedulingv1beta1.PodGroup{
				fwk.PodGroupKey("ns1", "pg1"): pg1,
			},
			wantChildren: map[fwk.EntityKey]sets.Set[fwk.EntityKey]{},
		},
		{
			name:                     "add multiple pod groups (hierarchical)",
			compositePodGroupEnabled: true,
			podGroupsToAdd:           []*schedulingv1beta1.PodGroup{pg1, pg2},
			wantPodGroups: map[fwk.EntityKey]*schedulingv1beta1.PodGroup{
				fwk.PodGroupKey("ns1", "pg1"): pg1,
				fwk.PodGroupKey("ns1", "pg2"): pg2,
			},
			wantChildren: map[fwk.EntityKey]sets.Set[fwk.EntityKey]{},
		},
		{
			name:                     "add pod group with parent",
			compositePodGroupEnabled: true,
			podGroupsToAdd:           []*schedulingv1beta1.PodGroup{pg3WithParent},
			wantPodGroups: map[fwk.EntityKey]*schedulingv1beta1.PodGroup{
				fwk.PodGroupKey("ns1", "pg3"): pg3WithParent,
			},
			wantChildren: map[fwk.EntityKey]sets.Set[fwk.EntityKey]{
				cpg1Key: sets.New(fwk.PodGroupKey("ns1", "pg3")),
			},
		},
		{
			name:                     "add pod group with parent, parent already in children",
			compositePodGroupEnabled: true,
			podGroupsToAdd:           []*schedulingv1beta1.PodGroup{pg3WithParent, pg4WithParent},
			wantPodGroups: map[fwk.EntityKey]*schedulingv1beta1.PodGroup{
				fwk.PodGroupKey("ns1", "pg3"): pg3WithParent,
				fwk.PodGroupKey("ns1", "pg4"): pg4WithParent,
			},
			wantChildren: map[fwk.EntityKey]sets.Set[fwk.EntityKey]{
				cpg1Key: sets.New(
					fwk.PodGroupKey("ns1", "pg3"),
					fwk.PodGroupKey("ns1", "pg4"),
				),
			},
		},
		{
			name:                     "add pod group with parent, parent already has composite pod group child",
			compositePodGroupEnabled: true,
			initialCPGs:              []*schedulingv1beta1.CompositePodGroup{cpgChild},
			podGroupsToAdd:           []*schedulingv1beta1.PodGroup{pg3WithParent},
			wantPodGroups: map[fwk.EntityKey]*schedulingv1beta1.PodGroup{
				fwk.PodGroupKey("ns1", "pg3"): pg3WithParent,
			},
			wantChildren: map[fwk.EntityKey]sets.Set[fwk.EntityKey]{
				cpg1Key: sets.New(
					fwk.CompositePodGroupKey("ns1", "cpgChild"),
					fwk.PodGroupKey("ns1", "pg3"),
				),
			},
		},
		{
			name:                     "add pod group with parent when CompositePodGroup disabled",
			compositePodGroupEnabled: false,
			podGroupsToAdd:           []*schedulingv1beta1.PodGroup{pg3WithParent},
			wantPodGroups: map[fwk.EntityKey]*schedulingv1beta1.PodGroup{
				fwk.PodGroupKey("ns1", "pg3"): pg3WithParent,
			},
			wantChildren: map[fwk.EntityKey]sets.Set[fwk.EntityKey]{},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			cache := newCache(ctx, time.Second, nil, true, tt.compositePodGroupEnabled)
			if tt.initPod != nil {
				cache.AddPodGroupMember(tt.initPod)
			}
			for _, cpg := range tt.initialCPGs {
				cache.AddGenericPodGroup(fwk.NewGenericCompositePodGroup(cpg))
			}
			for _, pg := range tt.podGroupsToAdd {
				cache.AddGenericPodGroup(fwk.NewGenericPodGroup(pg))
			}

			gotPodGroups := make(map[fwk.EntityKey]*schedulingv1beta1.PodGroup)
			for k, pgs := range cache.podGroupStates {
				if pgs.podGroup != nil {
					gotPodGroups[k] = pgs.podGroup
				}
			}

			gotChildren := make(map[fwk.EntityKey]sets.Set[fwk.EntityKey])
			for k, cpgs := range cache.compositePodGroupStates {
				if len(cpgs.children) > 0 {
					gotChildren[k] = cpgs.children
				}
			}

			if diff := cmp.Diff(tt.wantPodGroups, gotPodGroups); diff != "" {
				t.Errorf("Unexpected podGroups (-want,+got)\n%s", diff)
			}
			if diff := cmp.Diff(tt.wantChildren, gotChildren); diff != "" {
				t.Errorf("Unexpected children (-want,+got)\n%s", diff)
			}
		})
	}
}

func Test_UpdatePodGroup(t *testing.T) {
	oldPodGroup := st.MakePodGroup().Namespace("ns").Name("pg").MinCount(1).Obj()
	newPodGroup := st.MakePodGroup().Namespace("ns").Name("pg").MinCount(2).Obj()

	tests := []struct {
		name           string
		initPodGroup   *schedulingv1beta1.PodGroup
		oldPodGroup    *schedulingv1beta1.PodGroup
		newPodGroup    *schedulingv1beta1.PodGroup
		expectPodGroup *schedulingv1beta1.PodGroup
	}{
		{
			name:           "update pod group with GenericWorkload enabled",
			oldPodGroup:    oldPodGroup,
			newPodGroup:    newPodGroup,
			expectPodGroup: newPodGroup,
		},
	}

	for _, tt := range tests {
		for _, cpgEnabled := range []bool{true, false} {
			t.Run(fmt.Sprintf("%v, cpgEnabled=%v", tt.name, cpgEnabled), func(t *testing.T) {
				logger, ctx := ktesting.NewTestContext(t)
				cache := newCache(ctx, time.Second, nil, true, cpgEnabled)
				cache.AddGenericPodGroup(fwk.NewGenericPodGroup(tt.oldPodGroup))

				cache.UpdateGenericPodGroup(logger, fwk.NewGenericPodGroup(tt.newPodGroup))

				gotPodGroup, err := cache.PodGroups().Get(tt.newPodGroup.Namespace, tt.newPodGroup.Name)
				if tt.expectPodGroup != nil {
					if err != nil {
						t.Fatalf("Expected pod group to exist, but got error: %v", err)
					}
					if diff := cmp.Diff(tt.expectPodGroup, gotPodGroup); diff != "" {
						t.Errorf("Unexpected pod group (-want, +got):\n%s", diff)
					}
				} else if err == nil {
					t.Error("Expected error getting pod group, but got none")
				}
			})
		}
	}
}

func Test_RemovePodGroup(t *testing.T) {
	podGroup := st.MakePodGroup().Namespace("ns").Name("pg").Obj()
	pod := st.MakePod().Namespace("ns").Name("pod1").PodGroupName("pg").Obj()

	pg3WithParent := st.MakePodGroup().Name("pg3").Namespace("ns1").UID("uid3").ParentCompositePodGroup("cpg1").Obj()
	pg4WithParent := st.MakePodGroup().Name("pg4").Namespace("ns1").UID("uid4").ParentCompositePodGroup("cpg1").Obj()
	cpgChild := st.MakeCompositePodGroup().Name("cpgChild").Namespace("ns1").ParentCompositePodGroup("cpg1").Obj()
	cpg1Key := fwk.CompositePodGroupKey("ns1", "cpg1")

	tests := []struct {
		name                     string
		compositePodGroupEnabled bool
		initPod                  *v1.Pod // From old tests
		initialPodGroups         []*schedulingv1beta1.PodGroup
		initialCPGs              []*schedulingv1beta1.CompositePodGroup
		podGroupToDelete         *schedulingv1beta1.PodGroup
		expectStateExists        string // "true", "false", or "" to skip
		expectPodsCount          int
		wantPodGroups            map[fwk.EntityKey]*schedulingv1beta1.PodGroup
		wantChildren             map[fwk.EntityKey]sets.Set[fwk.EntityKey]
	}{
		{
			name:                     "remove pod group with GenericWorkload enabled",
			podGroupToDelete:         podGroup,
			initialPodGroups:         []*schedulingv1beta1.PodGroup{podGroup},
			compositePodGroupEnabled: true,
			expectStateExists:        "false",
		},
		{
			name:                     "remove pod group when it still has pod members",
			initPod:                  pod,
			initialPodGroups:         []*schedulingv1beta1.PodGroup{podGroup},
			podGroupToDelete:         podGroup,
			compositePodGroupEnabled: true,
			expectStateExists:        "true",
			expectPodsCount:          1,
		},
		{
			name:                     "delete pod group with parent, parent has other pod group children",
			compositePodGroupEnabled: true,
			initialPodGroups:         []*schedulingv1beta1.PodGroup{pg3WithParent, pg4WithParent},
			podGroupToDelete:         pg3WithParent,
			wantPodGroups: map[fwk.EntityKey]*schedulingv1beta1.PodGroup{
				fwk.PodGroupKey("ns1", "pg4"): pg4WithParent,
			},
			wantChildren: map[fwk.EntityKey]sets.Set[fwk.EntityKey]{
				cpg1Key: sets.New(fwk.PodGroupKey("ns1", "pg4")),
			},
		},
		{
			name:                     "delete pod group with parent, parent has other composite pod group children",
			compositePodGroupEnabled: true,
			initialPodGroups:         []*schedulingv1beta1.PodGroup{pg3WithParent},
			initialCPGs:              []*schedulingv1beta1.CompositePodGroup{cpgChild},
			podGroupToDelete:         pg3WithParent,
			wantPodGroups:            map[fwk.EntityKey]*schedulingv1beta1.PodGroup{},
			wantChildren: map[fwk.EntityKey]sets.Set[fwk.EntityKey]{
				cpg1Key: sets.New(fwk.CompositePodGroupKey("ns1", "cpgChild")),
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			cache := newCache(ctx, time.Second, nil, true, tt.compositePodGroupEnabled)
			if tt.initPod != nil {
				cache.AddPodGroupMember(tt.initPod)
			}
			for _, cpg := range tt.initialCPGs {
				cache.AddGenericPodGroup(fwk.NewGenericCompositePodGroup(cpg))
			}
			for _, pg := range tt.initialPodGroups {
				cache.AddGenericPodGroup(fwk.NewGenericPodGroup(pg))
			}

			cache.RemoveGenericPodGroup(klog.FromContext(ctx), fwk.NewGenericPodGroup(tt.podGroupToDelete))

			_, err := cache.PodGroups().Get(tt.podGroupToDelete.Namespace, tt.podGroupToDelete.Name)
			if err == nil {
				t.Error("Expected error getting pod group, but got none")
			}

			if tt.expectStateExists != "" {
				key := fwk.PodGroupKey(tt.podGroupToDelete.Namespace, tt.podGroupToDelete.Name)
				pgs, exists := cache.podGroupStates[key]
				if tt.expectStateExists == "true" {
					if !exists {
						t.Fatalf("Expected pod group state to exist")
					}
					if pgs.PodGroup() != nil {
						t.Error("Expected pod group object inside state to be nil, but it was not")
					}
					if len(pgs.allPods) != tt.expectPodsCount {
						t.Errorf("Expected %d pods in state, got %d", tt.expectPodsCount, len(pgs.allPods))
					}
				} else if exists {
					t.Error("Expected pod group state to be deleted, but it still exists")
				}
			}

			if tt.wantPodGroups != nil {
				gotPodGroups := make(map[fwk.EntityKey]*schedulingv1beta1.PodGroup)
				for k, pgs := range cache.podGroupStates {
					if pgs.podGroup != nil {
						gotPodGroups[k] = pgs.podGroup
					}
				}

				gotChildren := make(map[fwk.EntityKey]sets.Set[fwk.EntityKey])
				for k, cpgs := range cache.compositePodGroupStates {
					if len(cpgs.children) > 0 {
						gotChildren[k] = cpgs.children
					}
				}

				if diff := cmp.Diff(tt.wantPodGroups, gotPodGroups); diff != "" {
					t.Errorf("Unexpected podGroups (-want,+got)\\n%s", diff)
				}
				if diff := cmp.Diff(tt.wantChildren, gotChildren); diff != "" {
					t.Errorf("Unexpected children (-want,+got)\\n%s", diff)
				}
			}
		})
	}
}

func TestUpdatePodGroupStateSnapshot(t *testing.T) {
	podGroupName1 := "pg1"
	podGroupName2 := "pg2"
	pod1 := st.MakePod().Namespace("ns").Name("pod1").UID("uid1").PodGroupName(podGroupName1).Obj()
	pod2 := st.MakePod().Namespace("ns").Name("pod2").UID("uid2").PodGroupName(podGroupName1).Obj()
	pod3 := st.MakePod().Namespace("ns").Name("pod3").UID("uid3").PodGroupName(podGroupName2).Obj()

	tests := []struct {
		name         string
		setup        func(cache *cacheImpl)
		action       func(cache *cacheImpl)
		expectedPods []*v1.Pod
	}{
		{
			name:         "add a pod group member and update snapshot",
			action:       func(cache *cacheImpl) { cache.AddPodGroupMember(pod1) },
			expectedPods: []*v1.Pod{pod1},
		},
		{
			name:         "add a pod with different pod group and update snapshot",
			setup:        func(cache *cacheImpl) { cache.AddPodGroupMember(pod1) },
			action:       func(cache *cacheImpl) { cache.AddPodGroupMember(pod3) },
			expectedPods: []*v1.Pod{pod1, pod3},
		},
		{
			name: "remove a last pod group member and update snapshot",
			setup: func(cache *cacheImpl) {
				cache.AddPodGroupMember(pod1)
				cache.AddPodGroupMember(pod3)
			},
			action:       func(cache *cacheImpl) { cache.RemovePodGroupMember(pod1) },
			expectedPods: []*v1.Pod{pod3},
		},
		{
			name: "add a pod to a recently deleted pod group and update snapshot",
			setup: func(cache *cacheImpl) {
				cache.AddPodGroupMember(pod1)
				cache.AddPodGroupMember(pod3)
				cache.RemovePodGroupMember(pod1)
			},
			action:       func(cache *cacheImpl) { cache.AddPodGroupMember(pod2) },
			expectedPods: []*v1.Pod{pod2, pod3},
		},
	}

	for _, tt := range tests {
		for _, cpgEnabled := range []bool{true, false} {
			t.Run(fmt.Sprintf("%v, cpgEnabled=%v", tt.name, cpgEnabled), func(t *testing.T) {
				logger, ctx := ktesting.NewTestContext(t)
				cache := newCache(ctx, time.Second, nil, true, cpgEnabled)
				snapshot := NewEmptySnapshot()

				if tt.setup != nil {
					tt.setup(cache)
					if err := cache.UpdateSnapshot(logger, snapshot); err != nil {
						t.Fatalf("setup UpdateSnapshot failed: %v", err)
					}
				}

				// Capture cache generations before snapshot update to detect which pod groups are going to be modified.
				prevCacheGenerations := make(map[fwk.EntityKey]int64, len(cache.podGroupStates))
				for key, pgs := range cache.podGroupStates {
					prevCacheGenerations[key] = pgs.generation
				}

				tt.action(cache)
				if err := cache.UpdateSnapshot(logger, snapshot); err != nil {
					t.Fatalf("UpdateSnapshot failed: %v", err)
				}

				// For each pod group that the action modified (its cache generation advanced), the snapshot generation must have advanced too.
				// Unmodified pod groups keep their previous generation.
				for key, pgs := range snapshot.podGroupStates {
					cachePgs, ok := cache.podGroupStates[key]
					if !ok {
						continue
					}
					if cachePgs.generation > prevCacheGenerations[key] {
						if pgs.generation <= prevCacheGenerations[key] {
							t.Errorf("pod group %s was modified but snapshot generation (%d) was not incremented (%d)", key, pgs.generation, prevCacheGenerations[key])
						}
					}
				}

				expectedPodGroupStatesSnapshot := createPodGroupStates(tt.expectedPods)
				if diff := cmp.Diff(expectedPodGroupStatesSnapshot, snapshot.podGroupStates, podGroupStateCmpOpts...); diff != "" {
					t.Errorf("snapshot data mismatch (-want +got):\n%s", diff)
				}
			})
		}
	}
}

// TestUpdateSnapshotRevertsSnapshotPodGroupMemberChanges verifies that pod group member changes
// made directly on the snapshot are reverted by the next UpdateSnapshot.
func TestUpdateSnapshotRevertsSnapshotPodGroupMemberChanges(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.GenericWorkload, true)
	pod1 := st.MakePod().Namespace("ns").Name("pod1").UID("uid1").PodGroupName("pg1").Obj()
	pod1Bound := st.MakePod().Namespace("ns").Name("pod1").UID("uid1").PodGroupName("pg1").Node("node1").Obj()
	pod2 := st.MakePod().Namespace("ns").Name("pod2").UID("uid2").PodGroupName("pg2").Obj()
	pod3 := st.MakePod().Namespace("ns").Name("pod3").UID("uid3").PodGroupName("pg3").Obj()

	logger, ctx := ktesting.NewTestContext(t)
	cache := newCache(ctx, time.Second, nil, true, false)
	cache.AddPodGroupMember(pod1)
	cache.AddPodGroupMember(pod2)
	snapshot := NewEmptySnapshot()
	if err := cache.UpdateSnapshot(logger, snapshot); err != nil {
		t.Fatalf("UpdateSnapshot failed: %v", err)
	}

	// Modify pg1, delete pg2 and create pg3 in the snapshot only.
	if err := snapshot.UpdatePodGroupMember(pod1, pod1Bound); err != nil {
		t.Fatalf("UpdatePodGroupMember failed: %v", err)
	}
	if err := snapshot.RemovePodGroupMember(pod2); err != nil {
		t.Fatalf("RemovePodGroupMember failed: %v", err)
	}
	if err := snapshot.AddPodGroupMember(pod3); err != nil {
		t.Fatalf("AddPodGroupMember failed: %v", err)
	}

	if err := cache.UpdateSnapshot(logger, snapshot); err != nil {
		t.Fatalf("UpdateSnapshot failed: %v", err)
	}
	want := createPodGroupStates([]*v1.Pod{pod1, pod2})
	if diff := cmp.Diff(want, snapshot.podGroupStates, podGroupStateCmpOpts...); diff != "" {
		t.Errorf("Unexpected pod group states (-want +got):\n%s", diff)
	}
}

// TestBindingPodGroupMember simulates binding and tests that when an assumed or
// unscheduled pod gets bound, its state within pod group becomes assigned.
func TestBindingPodGroupMember(t *testing.T) {
	tests := []struct {
		name         string
		pod          *v1.Pod
		assumedPod   *v1.Pod
		scheduledPod *v1.Pod
	}{
		{
			name: "bind unscheduled pod group member",
			pod: st.MakePod().Namespace("namespace").Name("pod1").UID("pod1-uid").
				PodGroupName("pg").Obj(),
			scheduledPod: st.MakePod().Namespace("namespace").Name("pod1").UID("pod1-uid").
				PodGroupName("pg").Node("node1").Obj(),
		},
		{
			name: "bind assumed pod group member",
			pod: st.MakePod().Namespace("namespace").Name("pod1").UID("pod1-uid").
				PodGroupName("pg").Obj(),
			assumedPod: st.MakePod().Namespace("namespace").Name("pod1").UID("pod1-uid").
				PodGroupName("pg").Node("node1").Obj(),
			scheduledPod: st.MakePod().Namespace("namespace").Name("pod1").UID("pod1-uid").
				PodGroupName("pg").Node("node1").Obj(),
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			logger, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			cache := newCache(ctx, time.Second, nil, true, false)

			// Simulate the informer firing an Add event for an unscheduled pod.
			cache.AddPodGroupMember(tt.pod)

			if tt.assumedPod != nil {
				if err := cache.AssumePod(logger, tt.assumedPod); err != nil {
					t.Fatalf("AssumePod failed: %v", err)
				}
			}

			// Simulate the informer firing an Add event with NodeName set to bind a pod.
			if err := cache.AddPod(logger, tt.scheduledPod); err != nil {
				t.Fatalf("AddPod (binding) failed: %v", err)
			}

			podGroupState, err := cache.PodGroupStates().Get(tt.pod.Namespace, *tt.pod.Spec.SchedulingGroup.PodGroupName)
			if err != nil {
				t.Fatalf("Unexpected error getting pod group state: %v", err)
			}
			if !podGroupState.AssignedPods().Has(tt.pod.UID) {
				t.Errorf("Expected pod to be in AssignedPods after binding")
			}
			if podGroupState.AssumedPods().Has(tt.pod.UID) {
				t.Errorf("Expected pod not to be in AssumedPods after binding")
			}
			if podGroupState.UnscheduledPods()[tt.pod.Name] != nil {
				t.Errorf("Expected pod not to be in UnscheduledPods after binding")
			}
		})
	}
}

// TestRemovePod tests after added pod is removed, its information should also be subtracted.
func TestRemovePod(t *testing.T) {
	pod := makeBasePod(t, "node-1", "test", "100m", "500", "", []v1.ContainerPort{{HostIP: "127.0.0.1", HostPort: 80, Protocol: "TCP"}})
	nodes := []*v1.Node{
		{
			ObjectMeta: metav1.ObjectMeta{Name: "node-1"},
		},
		{
			ObjectMeta: metav1.ObjectMeta{Name: "node-2"},
		},
	}
	wNodeInfo := newNodeInfo(
		&framework.Resource{
			MilliCPU: 100,
			Memory:   500,
		},
		&framework.Resource{
			MilliCPU: 100,
			Memory:   500,
		},
		[]*v1.Pod{pod},
		newHostPortInfoBuilder().add("TCP", "127.0.0.1", 80).build(),
		make(map[string]*fwk.ImageStateSummary),
	)
	tests := map[string]struct {
		assume bool
	}{
		"bound":   {},
		"assumed": {assume: true},
	}

	for name, tt := range tests {
		t.Run(name, func(t *testing.T) {
			logger, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			nodeName := pod.Spec.NodeName
			cache := newCache(ctx, time.Second, nil, false, false)
			// Add/Assume pod succeeds even before adding the nodes.
			if tt.assume {
				if err := cache.AddPod(logger, pod); err != nil {
					t.Fatalf("AddPod failed: %v", err)
				}
			} else {
				if err := cache.AssumePod(logger, pod); err != nil {
					t.Fatalf("AssumePod failed: %v", err)
				}
			}
			n := cache.nodes[nodeName]
			if err := deepEqualWithoutGeneration(n, wNodeInfo); err != nil {
				t.Error(err)
			}
			for _, n := range nodes {
				cache.AddNode(logger, n)
			}

			if err := cache.RemovePod(logger, pod); err != nil {
				t.Fatalf("RemovePod failed: %v", err)
			}

			if _, err := cache.GetPod(pod); err == nil {
				t.Errorf("pod was not deleted")
			}

			// trying to remove a pod already removed should return an error
			if err := cache.RemovePod(logger, pod); err == nil {
				t.Error("expected error, no error found")
			}

			// Node that owned the Pod should be at the head of the list.
			if cache.headNode.info.Node().Name != nodeName {
				t.Errorf("node %q is not at the head of the list", nodeName)
			}
		})
	}
}

func TestForgetPod(t *testing.T) {
	nodeName := "node"
	basePod := makeBasePod(t, nodeName, "test", "100m", "500", "", []v1.ContainerPort{{HostIP: "127.0.0.1", HostPort: 80, Protocol: "TCP"}})
	pods := []*v1.Pod{basePod}
	logger, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	cache := newCache(ctx, time.Second, nil, false, false)
	for _, pod := range pods {
		if err := cache.AssumePod(logger, pod); err != nil {
			t.Fatalf("assumePod failed: %v", err)
		}
		isAssumed, err := cache.IsAssumedPod(pod)
		if err != nil {
			t.Fatalf("IsAssumedPod failed: %v.", err)
		}
		if !isAssumed {
			t.Fatalf("Pod is expected to be assumed.")
		}
		assumedPod, err := cache.GetPod(pod)
		if err != nil {
			t.Fatalf("GetPod failed: %v.", err)
		}
		if assumedPod.Namespace != pod.Namespace {
			t.Errorf("assumedPod.Namespace != pod.Namespace (%s != %s)", assumedPod.Namespace, pod.Namespace)
		}
		if assumedPod.Name != pod.Name {
			t.Errorf("assumedPod.Name != pod.Name (%s != %s)", assumedPod.Name, pod.Name)
		}
	}
	for _, pod := range pods {
		if err := cache.ForgetPod(logger, pod); err != nil {
			t.Fatalf("ForgetPod failed: %v", err)
		}
		if err := isForgottenFromCache(pod, cache); err != nil {
			t.Errorf("pod %q: %v", pod.Name, err)
		}
		// trying to forget a pod already forgotten should return nil
		if err := cache.ForgetPod(logger, pod); err != nil {
			t.Error("expected no error, error found")
		}
	}
}

func TestForgetPodGroupMember(t *testing.T) {
	pod := st.MakePod().Namespace("test-ns").Name("pod-0").UID("uid-0").
		PodGroupName("pg").Obj()
	podWithNodeName := st.MakePod().Namespace("test-ns").Name("pod-0").UID("uid-0").
		Node("node-1").PodGroupName("pg").Obj()

	tests := []struct {
		name                   string
		pod                    *v1.Pod
		expectInAssigned       bool
		expectInUnscheduled    bool
		genericWorkloadEnabled bool
	}{
		{
			name: "forget pod group member with GenericWorkload disabled",
			pod:  pod,
		},
		{
			name:                   "add pod group member without NodeName, then call assume and forget",
			pod:                    pod,
			genericWorkloadEnabled: true,
			expectInUnscheduled:    true,
		},
		{
			name:                   "add pod group member with NodeName, then call assume and forget",
			pod:                    podWithNodeName,
			genericWorkloadEnabled: true,
			expectInAssigned:       true,
		},
	}

	for _, tt := range tests {
		for _, cpgEnabled := range []bool{true, false} {
			t.Run(fmt.Sprintf("%v, cpgEnabled=%v", tt.name, cpgEnabled), func(t *testing.T) {
				logger, ctx := ktesting.NewTestContext(t)
				ctx, cancel := context.WithCancel(ctx)
				defer cancel()

				cache := newCache(ctx, time.Second, nil, tt.genericWorkloadEnabled, cpgEnabled)
				cache.AddPodGroupMember(tt.pod)
				if err := cache.AssumePod(logger, podWithNodeName); err != nil {
					t.Fatalf("AssumePod failed: %v", err)
				}

				if err := cache.ForgetPod(logger, podWithNodeName); err != nil {
					t.Fatalf("ForgetPod failed: %v", err)
				}

				if !tt.genericWorkloadEnabled {
					if count := len(cache.podGroupStates); count != 0 {
						t.Errorf("Expected no pod group states to exist in cache, but found %d", count)
					}
					return
				}

				pgs, err := cache.PodGroupStates().Get("test-ns", *tt.pod.Spec.SchedulingGroup.PodGroupName)
				if err != nil {
					t.Fatalf("expected pod group state to exist, but got error: %v", err)
				}

				if pgs.AssumedPods().Has(tt.pod.UID) {
					t.Fatalf("pod cannot be in AssumedPods after ForgetPod")
				}

				if inAssigned := pgs.AssignedPods().Has(tt.pod.UID); inAssigned != tt.expectInAssigned {
					t.Errorf("pod in assignedPods: got %v, want %v", inAssigned, tt.expectInAssigned)
				}
				if inUnscheduled := pgs.UnscheduledPods()[tt.pod.Name] != nil; inUnscheduled != tt.expectInUnscheduled {
					t.Errorf("pod in unscheduledPods: got %v, want %v", inUnscheduled, tt.expectInUnscheduled)
				}
			})
		}
	}
}

func TestRemoveAssumedPod(t *testing.T) {
	pod := st.MakePod().Namespace("test-ns").Name("pod-0").UID("uid-0").Obj()
	assumedPod := st.MakePod().Namespace("test-ns").Name("pod-0").UID("uid-0").Node("node-1").Obj()
	assumedPodOnDifferentNode := st.MakePod().Namespace("test-ns").Name("pod-0").UID("uid-0").Node("node-2").Obj()
	assumedPodWithPodGroup := st.MakePod().Namespace("test-ns").Name("pod-0").UID("uid-0").Node("node-1").PodGroupName("pg").Obj()

	tests := []struct {
		name                   string
		addPod                 *v1.Pod
		assumedPod             *v1.Pod
		removePod              *v1.Pod
		genericWorkloadEnabled bool
		expectErr              bool
	}{
		{
			name:       "remove assumed pod",
			assumedPod: assumedPod,
			removePod:  assumedPod,
		},
		{
			name:      "pod is not assumed",
			addPod:    pod,
			removePod: pod,
			expectErr: true,
		},
		{
			name:      "pod doesn't exist in the cache",
			removePod: assumedPod,
		},
		{
			name:       "remove assumed pod with different node name",
			assumedPod: assumedPod,
			removePod:  assumedPodOnDifferentNode,
			expectErr:  true,
		},
		{
			name:       "remove assumed pod group member with GenericWorkload disabled",
			assumedPod: assumedPodWithPodGroup,
			removePod:  assumedPodWithPodGroup,
		},
		{
			name:                   "remove assumed pod without a pod group",
			assumedPod:             assumedPod,
			removePod:              assumedPod,
			genericWorkloadEnabled: true,
		},
		{
			name:                   "remove assumed pod group member",
			assumedPod:             assumedPodWithPodGroup,
			removePod:              assumedPodWithPodGroup,
			genericWorkloadEnabled: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			logger, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			cache := newCache(ctx, time.Second, nil, tt.genericWorkloadEnabled, false)

			if tt.addPod != nil {
				if err := cache.AddPod(logger, tt.addPod); err != nil {
					t.Fatalf("AddPod failed: %v", err)
				}
			} else if tt.assumedPod != nil {
				if err := cache.AssumePod(logger, tt.assumedPod); err != nil {
					t.Fatalf("AssumePod failed: %v", err)
				}
			}

			pod := tt.addPod
			if pod == nil {
				pod = tt.assumedPod
			}

			if pod != nil && pod.Spec.SchedulingGroup != nil {
				count := len(cache.podGroupStates)
				if !tt.genericWorkloadEnabled && count == 1 {
					t.Fatalf("Expected no pod group states to exist in cache, but found %d", count)
				} else if tt.genericWorkloadEnabled && count == 0 {
					t.Fatalf("Expected pod group state to exist in cache, but found none")
				}
			}

			if err := cache.RemoveAssumedPod(logger, tt.removePod); err != nil {
				if tt.expectErr {
					return
				}
				t.Fatalf("RemoveAssumedPod failed: %v", err)
			} else if tt.expectErr {
				t.Fatalf("expected error but got nil")
			}

			if err := isForgottenFromCache(tt.removePod, cache); err != nil {
				t.Errorf("pod %q not forgotten: %v", tt.removePod.Name, err)
			}

			if count := len(cache.podGroupStates); count != 0 {
				t.Errorf("Expected no pod group states to exist in cache after removal, but found %d", count)
			}
		})
	}
}

func TestAssumePodGroupMember(t *testing.T) {
	pod := st.MakePod().Namespace("test-ns").Name("pod-0").UID("uid-0").
		PodGroupName("pg").Obj()
	podWithNodeName := st.MakePod().Namespace("test-ns").Name("pod-0").UID("uid-0").
		Node("node-1").PodGroupName("pg").Obj()

	tests := []struct {
		name                   string
		genericWorkloadEnabled bool
		pod                    *v1.Pod
		expectInAssumed        bool
		expectInAssigned       bool
	}{
		{
			name: "assume a pod group member with GenericWorkload disabled",
			pod:  pod,
		},
		{
			name:                   "add pod group member without NodeName, then call assume",
			pod:                    pod,
			genericWorkloadEnabled: true,
			expectInAssumed:        true,
		},
		{
			name:                   "add pod group member with NodeName, then call assume",
			pod:                    podWithNodeName,
			genericWorkloadEnabled: true,
			expectInAssigned:       true,
		},
	}

	for _, tt := range tests {
		for _, cpgEnabled := range []bool{true, false} {
			t.Run(fmt.Sprintf("%v, cpgEnabled=%v", tt.name, cpgEnabled), func(t *testing.T) {
				logger, ctx := ktesting.NewTestContext(t)
				ctx, cancel := context.WithCancel(ctx)
				defer cancel()

				cache := newCache(ctx, time.Second, nil, tt.genericWorkloadEnabled, cpgEnabled)
				cache.AddPodGroupMember(tt.pod)

				if err := cache.AssumePod(logger, podWithNodeName); err != nil {
					t.Fatalf("AssumePod failed: %v", err)
				}

				if !tt.genericWorkloadEnabled {
					if count := len(cache.podGroupStates); count != 0 {
						t.Errorf("Expected no pod group states to exist in cache, but found %d", count)
					}
					return
				}

				pgs, err := cache.PodGroupStates().Get("test-ns", *pod.Spec.SchedulingGroup.PodGroupName)
				if err != nil {
					t.Fatalf("unexpected error getting pod group state: %v", err)
				}

				if inAssigned := pgs.AssignedPods().Has(tt.pod.UID); inAssigned != tt.expectInAssigned {
					t.Errorf("pod in assignedPods: got %v, want %v", inAssigned, tt.expectInAssigned)
				}
				if inAssumed := pgs.AssumedPods().Has(tt.pod.UID); inAssumed != tt.expectInAssumed {
					t.Errorf("pod in assumedPods: got %v, want %v", inAssumed, tt.expectInAssumed)
				}
			})
		}
	}
}

// initiallyScheduledUID returns the initiallyScheduledUID of the group state with the given key, and whether the state exists.
func initiallyScheduledUID(cache *cacheImpl, key fwk.EntityKey) (types.UID, bool) {
	if key.Type == fwk.CompositePodGroupKeyType {
		cpgs, exists := cache.compositePodGroupStates[key]
		if !exists {
			return "", false
		}
		return cpgs.initiallyScheduledUID, true
	}
	pgs, exists := cache.podGroupStates[key]
	if !exists {
		return "", false
	}
	return pgs.initiallyScheduledUID, true
}

func TestAssumeGroupInitiallyScheduled(t *testing.T) {
	groups := []struct {
		group *fwk.GenericPodGroup
		// updatedGroup is the group as observed from the informer, without the True condition set by the scheduler.
		updatedGroup *fwk.GenericPodGroup
	}{
		{
			group: fwk.NewGenericPodGroup(st.MakePodGroup().Namespace("ns").Name("pg").UID("uid").Obj()),
			updatedGroup: fwk.NewGenericPodGroup(st.MakePodGroup().Namespace("ns").Name("pg").UID("uid").Conditions(metav1.Condition{
				Type:   schedulingv1beta1.PodGroupInitiallyScheduled,
				Status: metav1.ConditionFalse,
				Reason: schedulingv1beta1.PodGroupReasonUnschedulable,
			}).Obj()),
		},
		{
			group: fwk.NewGenericCompositePodGroup(st.MakeCompositePodGroup().Namespace("ns").Name("cpg").UID("uid").Obj()),
			updatedGroup: fwk.NewGenericCompositePodGroup(st.MakeCompositePodGroup().Namespace("ns").Name("cpg").UID("uid").Conditions(metav1.Condition{
				Type:   schedulingv1beta1.CompositePodGroupInitiallyScheduled,
				Status: metav1.ConditionFalse,
				Reason: schedulingv1beta1.CompositePodGroupReasonUnschedulable,
			}).Obj()),
		},
	}

	tests := []struct {
		name    string
		inCache bool
		// updated updates the group in the cache after AssumeGroupInitiallyScheduled.
		updated    bool
		wantExists bool
		wantUID    types.UID
	}{
		{
			name:       "group in the cache",
			inCache:    true,
			wantExists: true,
			wantUID:    "uid",
		},
		{
			name:       "group updated by the informer afterwards",
			inCache:    true,
			updated:    true,
			wantExists: true,
			wantUID:    "uid",
		},
		{
			name: "group not in the cache",
		},
	}

	for _, g := range groups {
		for _, tt := range tests {
			t.Run(fmt.Sprintf("%v, %v", g.group.GetType(), tt.name), func(t *testing.T) {
				logger, ctx := ktesting.NewTestContext(t)
				cache := newCache(ctx, time.Second, nil, true, true)
				if tt.inCache {
					cache.AddGenericPodGroup(g.group)
				}

				cache.AssumeGroupInitiallyScheduled(logger, g.group.GetKey(), "uid")

				if tt.updated {
					cache.UpdateGenericPodGroup(logger, g.updatedGroup)
				}
				uid, exists := initiallyScheduledUID(cache, g.group.GetKey())
				if exists != tt.wantExists {
					t.Fatalf("Expected group state to exist: %v, got %v", tt.wantExists, exists)
				}
				if uid != tt.wantUID {
					t.Errorf("Expected initiallyScheduledUID %q, got %q", tt.wantUID, uid)
				}
			})
		}
	}
}

func TestIsGroupInitiallyScheduled(t *testing.T) {
	groups := []struct {
		group *fwk.GenericPodGroup
		// groupWithoutUID is the group without a UID, as in test objects.
		groupWithoutUID *fwk.GenericPodGroup
		// scheduledGroup is the group with the True condition.
		scheduledGroup *fwk.GenericPodGroup
	}{
		{
			group:           fwk.NewGenericPodGroup(st.MakePodGroup().Namespace("ns").Name("pg").UID("uid").Obj()),
			groupWithoutUID: fwk.NewGenericPodGroup(st.MakePodGroup().Namespace("ns").Name("pg").Obj()),
			scheduledGroup: fwk.NewGenericPodGroup(st.MakePodGroup().Namespace("ns").Name("pg").UID("uid").Conditions(metav1.Condition{
				Type:   schedulingv1beta1.PodGroupInitiallyScheduled,
				Status: metav1.ConditionTrue,
				Reason: schedulingv1beta1.PodGroupReasonScheduled,
			}).Obj()),
		},
		{
			group:           fwk.NewGenericCompositePodGroup(st.MakeCompositePodGroup().Namespace("ns").Name("cpg").UID("uid").Obj()),
			groupWithoutUID: fwk.NewGenericCompositePodGroup(st.MakeCompositePodGroup().Namespace("ns").Name("cpg").Obj()),
			scheduledGroup: fwk.NewGenericCompositePodGroup(st.MakeCompositePodGroup().Namespace("ns").Name("cpg").UID("uid").Conditions(metav1.Condition{
				Type:   schedulingv1beta1.CompositePodGroupInitiallyScheduled,
				Status: metav1.ConditionTrue,
				Reason: schedulingv1beta1.CompositePodGroupReasonScheduled,
			}).Obj()),
		},
	}

	tests := []struct {
		name string
		// cachedGroup returns the group object stored in the cache, or nil to store none.
		cachedGroup           func(group, groupWithoutUID, scheduledGroup *fwk.GenericPodGroup) *fwk.GenericPodGroup
		initiallyScheduledUID types.UID
		wantGroup             bool
		want                  bool
	}{
		{
			name:        "not set",
			cachedGroup: func(group, _, _ *fwk.GenericPodGroup) *fwk.GenericPodGroup { return group },
			wantGroup:   true,
		},
		{
			name:                  "set for the group UID",
			cachedGroup:           func(group, _, _ *fwk.GenericPodGroup) *fwk.GenericPodGroup { return group },
			initiallyScheduledUID: "uid",
			wantGroup:             true,
			want:                  true,
		},
		{
			name:                  "set for another UID",
			cachedGroup:           func(group, _, _ *fwk.GenericPodGroup) *fwk.GenericPodGroup { return group },
			initiallyScheduledUID: "recreated-uid",
			wantGroup:             true,
		},
		{
			name:        "not set for a group without a UID",
			cachedGroup: func(_, groupWithoutUID, _ *fwk.GenericPodGroup) *fwk.GenericPodGroup { return groupWithoutUID },
			wantGroup:   true,
		},
		{
			name:        "True condition in the cached group",
			cachedGroup: func(_, _, scheduledGroup *fwk.GenericPodGroup) *fwk.GenericPodGroup { return scheduledGroup },
			wantGroup:   true,
			want:        true,
		},
		{
			name:        "group not in the cache",
			cachedGroup: func(_, _, _ *fwk.GenericPodGroup) *fwk.GenericPodGroup { return nil },
		},
	}

	for _, g := range groups {
		for _, tt := range tests {
			t.Run(fmt.Sprintf("%v, %v", g.group.GetType(), tt.name), func(t *testing.T) {
				logger, ctx := ktesting.NewTestContext(t)
				cache := newCache(ctx, time.Second, nil, true, true)
				if cached := tt.cachedGroup(g.group, g.groupWithoutUID, g.scheduledGroup); cached != nil {
					cache.AddGenericPodGroup(cached)
					if cached.GetType() == fwk.CompositePodGroupKeyType {
						cache.compositePodGroupStates[cached.GetKey()].initiallyScheduledUID = tt.initiallyScheduledUID
					} else {
						cache.podGroupStates[cached.GetKey()].initiallyScheduledUID = tt.initiallyScheduledUID
					}
				}

				gpg, got := cache.IsGroupInitiallyScheduled(logger, g.group.GetKey())
				if (gpg != nil) != tt.wantGroup {
					t.Fatalf("IsGroupInitiallyScheduled(%v) returned group %v, want a group: %v", g.group.GetKey(), gpg, tt.wantGroup)
				}
				if got != tt.want {
					t.Errorf("IsGroupInitiallyScheduled(%v) = %v, want %v", g.group.GetKey(), got, tt.want)
				}
			})
		}
	}
}

// buildNodeInfo creates a NodeInfo by simulating node operations in cache.
func buildNodeInfo(node *v1.Node, pods []*v1.Pod, imageStates map[string]*fwk.ImageStateSummary) *framework.NodeInfo {
	expected := framework.NewNodeInfo()
	expected.SetNode(node)
	expected.Allocatable = framework.NewResource(node.Status.Allocatable)
	expected.Generation++
	for _, pod := range pods {
		expected.AddPod(pod)
	}
	for _, image := range node.Status.Images {
		for _, name := range image.Names {
			if state, ok := imageStates[name]; ok {
				expected.ImageStates[name] = state
			}
		}
	}
	return expected
}

// buildImageStates creates ImageStateSummary of image from nodes that will be added in cache.
func buildImageStates(nodes []*v1.Node) map[string]*fwk.ImageStateSummary {
	imageNodes := make(map[string]sets.Set[string])
	imageStates := make(map[string]*fwk.ImageStateSummary)
	for _, item := range nodes {
		for _, image := range item.Status.Images {
			for _, name := range image.Names {
				if state, ok := imageStates[name]; !ok {
					imageNodes[name] = sets.New[string](item.Name)
					imageStates[name] = &fwk.ImageStateSummary{
						Size:     image.SizeBytes,
						NumNodes: 1,
					}
				} else if !imageNodes[name].Has(item.Name) {
					imageNodes[name].Insert(item.Name)
					state.NumNodes++
				}
			}
		}
	}
	return imageStates
}

// TestNodeOperators tests node operations of cache, including add, update
// and remove.
func TestNodeOperators(t *testing.T) {
	// Test data
	cpuHalf := resource.MustParse("500m")
	mem50m := resource.MustParse("50m")
	resourceList1 := map[v1.ResourceName]string{
		v1.ResourceCPU:                     "1000m",
		v1.ResourceMemory:                  "100m",
		v1.ResourceName("example.com/foo"): "1",
	}
	resourceList2 := map[v1.ResourceName]string{
		v1.ResourceCPU:                     "500m",
		v1.ResourceMemory:                  "50m",
		v1.ResourceName("example.com/foo"): "2",
	}
	taints := []v1.Taint{
		{
			Key:    "test-key",
			Value:  "test-value",
			Effect: v1.TaintEffectPreferNoSchedule,
		},
	}
	imageStatus1 := map[string]int64{
		"gcr.io/80:latest":  80 * mb,
		"gcr.io/80:v1":      80 * mb,
		"gcr.io/300:latest": 300 * mb,
		"gcr.io/300:v1":     300 * mb,
	}
	imageStatus2 := map[string]int64{
		"gcr.io/600:latest": 600 * mb,
		"gcr.io/80:latest":  80 * mb,
		"gcr.io/900:latest": 900 * mb,
	}
	tests := []struct {
		name  string
		nodes []*v1.Node
		pods  []*v1.Pod
	}{
		{
			name: "operate the node with one pod",
			nodes: []*v1.Node{
				&st.MakeNode().Name("test-node-1").Capacity(resourceList1).Taints(taints).Images(imageStatus1).Node,
				&st.MakeNode().Name("test-node-2").Capacity(resourceList2).Taints(taints).Images(imageStatus2).Node,
				&st.MakeNode().Name("test-node-3").Capacity(resourceList1).Taints(taints).Images(imageStatus1).Node,
				&st.MakeNode().Name("test-node-4").Capacity(resourceList2).Taints(taints).Images(imageStatus2).Node,
			},
			pods: []*v1.Pod{
				{
					ObjectMeta: metav1.ObjectMeta{
						Name: "pod1",
						UID:  types.UID("pod1"),
					},
					Spec: v1.PodSpec{
						NodeName: "test-node-1",
						Containers: []v1.Container{
							{
								Resources: v1.ResourceRequirements{
									Requests: v1.ResourceList{
										v1.ResourceCPU:    cpuHalf,
										v1.ResourceMemory: mem50m,
									},
								},
								Ports: []v1.ContainerPort{
									{
										Name:          "http",
										HostPort:      80,
										ContainerPort: 80,
									},
								},
							},
						},
					},
				},
			},
		},
		{
			name: "operate the node with two pods",
			nodes: []*v1.Node{
				&st.MakeNode().Name("test-node-1").Capacity(resourceList1).Taints(taints).Images(imageStatus1).Node,
				&st.MakeNode().Name("test-node-2").Capacity(resourceList2).Taints(taints).Images(imageStatus2).Node,
				&st.MakeNode().Name("test-node-3").Capacity(resourceList1).Taints(taints).Images(imageStatus1).Node,
			},
			pods: []*v1.Pod{
				{
					ObjectMeta: metav1.ObjectMeta{
						Name: "pod1",
						UID:  types.UID("pod1"),
					},
					Spec: v1.PodSpec{
						NodeName: "test-node-1",
						Containers: []v1.Container{
							{
								Resources: v1.ResourceRequirements{
									Requests: v1.ResourceList{
										v1.ResourceCPU:    cpuHalf,
										v1.ResourceMemory: mem50m,
									},
								},
							},
						},
					},
				},
				{
					ObjectMeta: metav1.ObjectMeta{
						Name: "pod2",
						UID:  types.UID("pod2"),
					},
					Spec: v1.PodSpec{
						NodeName: "test-node-1",
						Containers: []v1.Container{
							{
								Resources: v1.ResourceRequirements{
									Requests: v1.ResourceList{
										v1.ResourceCPU:    cpuHalf,
										v1.ResourceMemory: mem50m,
									},
								},
							},
						},
					},
				},
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			logger, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			node := tc.nodes[0]

			imageStates := buildImageStates(tc.nodes)
			expected := buildNodeInfo(node, tc.pods, imageStates)

			cache := newCache(ctx, time.Second, nil, false, false)
			for _, nodeItem := range tc.nodes {
				cache.AddNode(logger, nodeItem)
			}
			for _, pod := range tc.pods {
				if err := cache.AddPod(logger, pod); err != nil {
					t.Fatal(err)
				}
			}
			nodes := map[string]*framework.NodeInfo{}
			for nodeItem := cache.headNode; nodeItem != nil; nodeItem = nodeItem.next {
				nodes[nodeItem.info.Node().Name] = nodeItem.info
			}

			// Step 1: the node was added into cache successfully.
			got, found := cache.nodes[node.Name]
			if !found {
				t.Errorf("Failed to find node %v in internalcache.", node.Name)
			}
			nodesList, err := cache.nodeTree.list()
			if err != nil {
				t.Fatal(err)
			}
			if cache.nodeTree.numNodes != len(tc.nodes) || len(nodesList) != len(tc.nodes) {
				t.Errorf("cache.nodeTree is not updated correctly after adding node got: %d, expected: %d",
					cache.nodeTree.numNodes, len(tc.nodes))
			}

			// Generations are globally unique. We check in our unit tests that they are incremented correctly.
			expected.Generation = got.info.Generation
			if diff := cmp.Diff(expected, got.info, nodeInfoCmpOpts...); diff != "" {
				t.Errorf("Failed to add node into scheduler cache (-want,+got):\n%s", diff)
			}

			// check imageState of NodeInfo with specific image when node added
			if !checkImageStateSummary(nodes, "gcr.io/80:latest", "gcr.io/300:latest") {
				t.Error("image have different ImageStateSummary")
			}

			// Step 2: dump cached nodes successfully.
			cachedNodes := NewEmptySnapshot()
			if err := cache.UpdateSnapshot(logger, cachedNodes); err != nil {
				t.Error(err)
			}
			newNode, found := cachedNodes.nodeInfoMap[node.Name]
			if !found || len(cachedNodes.nodeInfoMap) != len(tc.nodes) {
				t.Errorf("failed to dump cached nodes:\n got: %v \nexpected: %v", cachedNodes.nodeInfoMap, tc.nodes)
			}
			expected.Generation = newNode.Generation
			if diff := cmp.Diff(expected.Snapshot(), newNode, nodeInfoCmpOpts...); diff != "" {
				t.Errorf("Failed to clone node (-want,+got):\n%s", diff)
			}
			// check imageState of NodeInfo with specific image when update snapshot
			if !checkImageStateSummary(cachedNodes.nodeInfoMap, "gcr.io/80:latest", "gcr.io/300:latest") {
				t.Error("image have different ImageStateSummary")
			}

			// Step 3: update node attribute successfully.
			node.Status.Allocatable[v1.ResourceMemory] = mem50m
			expected.Allocatable.Memory = mem50m.Value()

			cache.UpdateNode(logger, nil, node)
			got, found = cache.nodes[node.Name]
			if !found {
				t.Errorf("Failed to find node %v in schedulertypes after UpdateNode.", node.Name)
			}
			if got.info.Generation <= expected.Generation {
				t.Errorf("Generation is not incremented. got: %v, expected: %v", got.info.Generation, expected.Generation)
			}
			expected.Generation = got.info.Generation

			if diff := cmp.Diff(expected, got.info, nodeInfoCmpOpts...); diff != "" {
				t.Errorf("Unexpected schedulertypes after updating node (-want, +got):\n%s", diff)
			}
			// check imageState of NodeInfo with specific image when update node
			if !checkImageStateSummary(nodes, "gcr.io/80:latest", "gcr.io/300:latest") {
				t.Error("image have different ImageStateSummary")
			}
			// Check nodeTree after update
			nodesList, err = cache.nodeTree.list()
			if err != nil {
				t.Fatal(err)
			}
			if cache.nodeTree.numNodes != len(tc.nodes) || len(nodesList) != len(tc.nodes) {
				t.Errorf("unexpected cache.nodeTree after updating node")
			}

			// Step 4: the node can be removed even if it still has pods.
			if err := cache.RemoveNode(logger, node); err != nil {
				t.Error(err)
			}
			if n, err := cache.getNodeInfo(node.Name); err != nil {
				t.Errorf("The node %v should still have a ghost entry: %v", node.Name, err)
			} else if n != nil {
				t.Errorf("The node object for %v should be nil", node.Name)
			}

			// trying to remove a node already removed should return an error
			if err := cache.RemoveNode(logger, node); err == nil {
				t.Error("expected error, no error found")
			}

			// Check node is removed from nodeTree as well.
			nodesList, err = cache.nodeTree.list()
			if err != nil {
				t.Fatal(err)
			}
			if cache.nodeTree.numNodes != len(tc.nodes)-1 || len(nodesList) != len(tc.nodes)-1 {
				t.Errorf("unexpected cache.nodeTree after removing node: %v", node.Name)
			}
			// check imageState of NodeInfo with specific image when delete node
			if !checkImageStateSummary(nodes, "gcr.io/80:latest", "gcr.io/300:latest") {
				t.Error("image have different ImageStateSummary after removing node")
			}
			// Pods are still in the pods cache.
			for _, p := range tc.pods {
				if _, err := cache.GetPod(p); err != nil {
					t.Error(err)
				}
			}

			// Step 5: removing pods for the removed node still succeeds.
			for _, p := range tc.pods {
				if err := cache.RemovePod(logger, p); err != nil {
					t.Error(err)
				}
				if _, err := cache.GetPod(p); err == nil {
					t.Errorf("pod %q still in cache", p.Name)
				}
			}
		})
	}
}

// TestPodGroupPodOperations tests that operations (Add, Update, Remove, Assume, Forget) on
// pods with pod group name properly update PodGroupStates only when GenericWorkload feature gate is enabled.
func TestPodGroupPodOperations(t *testing.T) {
	groupName := "pg"
	pod := st.MakePod().Namespace("test-ns").Name("pod-0").UID("uid-0").
		PodGroupName(groupName).Obj()

	type state struct {
		podGroupStatesCount int
		assignedCount       int
		unscheduledCount    int
		assumedCount        int
	}

	tests := []struct {
		name                   string
		genericWorkloadEnabled bool
		setup                  func(*testing.T, *cacheImpl, context.Context)
		operation              func(*testing.T, *cacheImpl, context.Context)
		expected               state
	}{
		{
			name:                   "AddPod with GenericWorkload disabled",
			genericWorkloadEnabled: false,
			operation: func(t *testing.T, cache *cacheImpl, ctx context.Context) {
				if err := cache.AddPod(klog.FromContext(ctx), pod); err != nil {
					t.Fatalf("AddPod failed: %v", err)
				}
			},
			expected: state{podGroupStatesCount: 0},
		},
		{
			name:                   "AddPod with GenericWorkload enabled",
			genericWorkloadEnabled: true,
			operation: func(t *testing.T, cache *cacheImpl, ctx context.Context) {
				if err := cache.AddPod(klog.FromContext(ctx), pod); err != nil {
					t.Fatalf("AddPod failed: %v", err)
				}
			},
			expected: state{podGroupStatesCount: 1, unscheduledCount: 1, assignedCount: 0, assumedCount: 0},
		},
		{
			name:                   "AssumePod with GenericWorkload disabled",
			genericWorkloadEnabled: false,
			operation: func(t *testing.T, cache *cacheImpl, ctx context.Context) {
				if err := cache.AssumePod(klog.FromContext(ctx), pod); err != nil {
					t.Fatalf("AssumePod failed: %v", err)
				}
			},
			expected: state{podGroupStatesCount: 0},
		},
		{
			name:                   "AssumePod with GenericWorkload enabled",
			genericWorkloadEnabled: true,
			operation: func(t *testing.T, cache *cacheImpl, ctx context.Context) {
				if err := cache.AssumePod(klog.FromContext(ctx), pod); err != nil {
					t.Fatalf("AssumePod failed: %v", err)
				}
			},
			expected: state{podGroupStatesCount: 1, assignedCount: 0, unscheduledCount: 0, assumedCount: 1},
		},
		{
			name:                   "ForgetPod with GenericWorkload disabled",
			genericWorkloadEnabled: false,
			setup: func(t *testing.T, cache *cacheImpl, ctx context.Context) {
				if err := cache.AssumePod(klog.FromContext(ctx), pod); err != nil {
					t.Fatalf("AssumePod failed: %v", err)
				}
			},
			operation: func(t *testing.T, cache *cacheImpl, ctx context.Context) {
				if err := cache.ForgetPod(klog.FromContext(ctx), pod); err != nil {
					t.Fatalf("ForgetPod failed: %v", err)
				}
			},
			expected: state{podGroupStatesCount: 1, assignedCount: 0, unscheduledCount: 0, assumedCount: 1},
		},
		{
			name:                   "ForgetPod with GenericWorkload enabled",
			genericWorkloadEnabled: true,
			setup: func(t *testing.T, cache *cacheImpl, ctx context.Context) {
				if err := cache.AssumePod(klog.FromContext(ctx), pod); err != nil {
					t.Fatalf("AssumePod failed: %v", err)
				}
			},
			operation: func(t *testing.T, cache *cacheImpl, ctx context.Context) {
				if err := cache.ForgetPod(klog.FromContext(ctx), pod); err != nil {
					t.Fatalf("ForgetPod failed: %v", err)
				}
			},
			expected: state{podGroupStatesCount: 1, unscheduledCount: 1},
		},
		{
			name:                   "RemovePod with GenericWorkload disabled",
			genericWorkloadEnabled: false,
			setup: func(t *testing.T, cache *cacheImpl, ctx context.Context) {
				if err := cache.AddPod(klog.FromContext(ctx), pod); err != nil {
					t.Fatalf("AddPod failed: %v", err)
				}
			},
			operation: func(t *testing.T, cache *cacheImpl, ctx context.Context) {
				if err := cache.RemovePod(klog.FromContext(ctx), pod); err != nil {
					t.Fatalf("RemovePod failed: %v", err)
				}
			},
			expected: state{podGroupStatesCount: 1, assignedCount: 0, unscheduledCount: 1, assumedCount: 0},
		},
		{
			name:                   "RemovePod with GenericWorkload enabled",
			genericWorkloadEnabled: true,
			setup: func(t *testing.T, cache *cacheImpl, ctx context.Context) {
				if err := cache.AddPod(klog.FromContext(ctx), pod); err != nil {
					t.Fatalf("AddPod failed: %v", err)
				}
			},
			operation: func(t *testing.T, cache *cacheImpl, ctx context.Context) {
				if err := cache.RemovePod(klog.FromContext(ctx), pod); err != nil {
					t.Fatalf("RemovePod failed: %v", err)
				}
			},
			expected: state{podGroupStatesCount: 0},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			// Initialize cache with feature gate enabled to ensure group state is
			// properly established for operations that require it.
			cache := newCache(ctx, time.Second, nil, true, false)
			if tt.setup != nil {
				tt.setup(t, cache, ctx)
			}
			cache.genericWorkloadEnabled = tt.genericWorkloadEnabled
			tt.operation(t, cache, ctx)

			if count := len(cache.podGroupStates); count != tt.expected.podGroupStatesCount {
				t.Errorf("expected %d pod group states, got %d", tt.expected.podGroupStatesCount, count)
			}

			if tt.expected.podGroupStatesCount == 0 {
				return
			}

			cache.genericWorkloadEnabled = true
			pgs, err := cache.PodGroupStates().Get("test-ns", groupName)
			if err != nil {
				t.Fatalf("unexpected error getting pod group state: %v", err)
			}

			assignedCount := pgs.AssignedPods().Len()
			if assignedCount != tt.expected.assignedCount {
				t.Errorf("expected %d pods in assignedPods, got %d", tt.expected.assignedCount, assignedCount)
			}

			unscheduledCount := len(pgs.UnscheduledPods())
			if unscheduledCount != tt.expected.unscheduledCount {
				t.Errorf("expected %d pods in unscheduledPods, got %d", tt.expected.unscheduledCount, unscheduledCount)
			}

			assumedCount := pgs.AssumedPods().Len()
			if assumedCount != tt.expected.assumedCount {
				t.Errorf("expected %d pods in assumedPods, got %d", tt.expected.assumedCount, assumedCount)
			}
		})
	}
}

func TestSchedulerCache_UpdateSnapshot(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)

	var podGroupName = "pg"

	// Create a few nodes to be used in tests.
	var nodes []*v1.Node
	for i := 0; i < 10; i++ {
		node := &v1.Node{
			ObjectMeta: metav1.ObjectMeta{
				Name: fmt.Sprintf("test-node%v", i),
			},
			Status: v1.NodeStatus{
				Allocatable: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("1000m"),
					v1.ResourceMemory: resource.MustParse("100m"),
				},
			},
		}
		nodes = append(nodes, node)
	}
	// Create a few nodes as updated versions of the above nodes
	var updatedNodes []*v1.Node
	for _, n := range nodes {
		updatedNode := n.DeepCopy()
		updatedNode.Status.Allocatable = v1.ResourceList{
			v1.ResourceCPU:    resource.MustParse("2000m"),
			v1.ResourceMemory: resource.MustParse("500m"),
		}
		updatedNodes = append(updatedNodes, updatedNode)
	}

	// Create a few pods for tests.
	var pods []*v1.Pod
	for i := 0; i < 20; i++ {
		pod := st.MakePod().Name(fmt.Sprintf("test-pod%v", i)).Namespace("test-ns").UID(fmt.Sprintf("test-puid%v", i)).
			Node(fmt.Sprintf("test-node%v", i%10)).Obj()
		pods = append(pods, pod)
	}

	// Create a few pods as updated versions of the above pods.
	var updatedPods []*v1.Pod
	for _, p := range pods {
		updatedPod := p.DeepCopy()
		priority := int32(1000)
		updatedPod.Spec.Priority = &priority
		updatedPods = append(updatedPods, updatedPod)
	}

	// Add a few of pods with affinity
	var podsWithAffinity []*v1.Pod
	for i := range 20 {
		pod := st.MakePod().Name(fmt.Sprintf("p-affinity-%v", i)).Namespace("test-ns").UID(fmt.Sprintf("puid-affinity-%v", i)).
			PodAffinityExists("foo", "", st.PodAffinityWithRequiredReq).Node(fmt.Sprintf("test-node%v", i)).Obj()
		podsWithAffinity = append(podsWithAffinity, pod)
	}

	makePodWithPVC := func(podID int, node int, pvcID int) *v1.Pod {
		return st.MakePod().Name(fmt.Sprintf("p-pvc-%v", podID)).Namespace("test-ns").UID(fmt.Sprintf("puid-pvc-%v", podID)).
			PVC(fmt.Sprintf("test-pvc%v", pvcID)).Node(fmt.Sprintf("test-node%v", node)).Obj()
	}

	// Add a few pods with a pod group name
	var podsWithPodGroupName []*v1.Pod
	for i := range 20 {
		pod := st.MakePod().Name(fmt.Sprintf("p-podgroup-%v", i)).Namespace("test-ns").UID(fmt.Sprintf("puid-podgroup-%v", i)).
			PodGroupName(fmt.Sprintf("%s-%v", podGroupName, i)).
			Node(fmt.Sprintf("test-node%v", i)).Obj()
		podsWithPodGroupName = append(podsWithPodGroupName, pod)
	}

	var cache *cacheImpl
	var snapshot *Snapshot
	type operation = func(t *testing.T)

	addNode := func(i int) operation {
		return func(t *testing.T) {
			cache.AddNode(logger, nodes[i])
		}
	}
	removeNode := func(i int) operation {
		return func(t *testing.T) {
			if err := cache.RemoveNode(logger, nodes[i]); err != nil {
				t.Error(err)
			}
		}
	}
	updateNode := func(i int) operation {
		return func(t *testing.T) {
			cache.UpdateNode(logger, nodes[i], updatedNodes[i])
		}
	}
	addPod := func(i int) operation {
		return func(t *testing.T) {
			if err := cache.AddPod(logger, pods[i]); err != nil {
				t.Error(err)
			}
		}
	}
	addPodWithAffinity := func(i int) operation {
		return func(t *testing.T) {
			if err := cache.AddPod(logger, podsWithAffinity[i]); err != nil {
				t.Error(err)
			}
		}
	}
	addPodWithPVC := func(podID int, node int, pvcID int) operation {
		return func(t *testing.T) {
			pod := makePodWithPVC(podID, node, pvcID)
			if err := cache.AddPod(logger, pod); err != nil {
				t.Error(err)
			}
		}
	}
	addPodWithPodGroupName := func(i int) operation {
		return func(t *testing.T) {
			if err := cache.AddPod(logger, podsWithPodGroupName[i]); err != nil {
				t.Error(err)
			}
		}
	}
	removePod := func(i int) operation {
		return func(t *testing.T) {
			if err := cache.RemovePod(logger, pods[i]); err != nil {
				t.Error(err)
			}
		}
	}
	removePodWithAffinity := func(i int) operation {
		return func(t *testing.T) {
			if err := cache.RemovePod(logger, podsWithAffinity[i]); err != nil {
				t.Error(err)
			}
		}
	}
	removePodWithPVC := func(podID int, node int, pvcID int) operation {
		return func(t *testing.T) {
			pod := makePodWithPVC(podID, node, pvcID)
			if err := cache.RemovePod(logger, pod); err != nil {
				t.Error(err)
			}
		}
	}
	removePodWithPodGroupName := func(i int) operation {
		return func(t *testing.T) {
			if err := cache.RemovePod(logger, podsWithPodGroupName[i]); err != nil {
				t.Error(err)
			}
		}
	}
	updatePod := func(i int) operation {
		return func(t *testing.T) {
			if err := cache.UpdatePod(logger, pods[i], updatedPods[i]); err != nil {
				t.Error(err)
			}
		}
	}
	updatePodWithPodGroupName := func(i int) operation {
		return func(t *testing.T) {
			if err := cache.UpdatePod(logger, podsWithPodGroupName[i], podsWithPodGroupName[i]); err != nil {
				t.Error(err)
			}
		}
	}
	assumePod := func(i int) operation {
		return func(t *testing.T) {
			if err := cache.AssumePod(logger, pods[i]); err != nil {
				t.Error(err)
			}
		}
	}
	assumePodWithAffinity := func(i int) operation {
		return func(t *testing.T) {
			if err := cache.AssumePod(logger, podsWithAffinity[i]); err != nil {
				t.Error(err)
			}
		}
	}
	assumePodWithPVC := func(podID int, node int, pvcID int) operation {
		return func(t *testing.T) {
			pod := makePodWithPVC(podID, node, pvcID)
			if err := cache.AssumePod(logger, pod); err != nil {
				t.Error(err)
			}
		}
	}
	assumePodInSnapshot := func(i int) operation {
		return func(t *testing.T) {
			podInfo, _ := framework.NewPodInfo(pods[i])
			if err := snapshot.AssumePod(podInfo); err != nil {
				t.Error(err)
			}
		}
	}
	assumePodWithAffinityInSnapshot := func(i int) operation {
		return func(t *testing.T) {
			podInfo, _ := framework.NewPodInfo(podsWithAffinity[i])
			if err := snapshot.AssumePod(podInfo); err != nil {
				t.Error(err)
			}
		}
	}
	assumePodWithPVCInSnapshot := func(podID int, node int, pvcID int) operation {
		return func(t *testing.T) {
			pod := makePodWithPVC(podID, node, pvcID)
			podInfo, _ := framework.NewPodInfo(pod)
			if err := snapshot.AssumePod(podInfo); err != nil {
				t.Error(err)
			}
		}
	}
	forgetPod := func(i int) operation {
		return func(t *testing.T) {
			if err := cache.ForgetPod(logger, pods[i]); err != nil {
				t.Error(err)
			}
		}
	}
	forgetPodWithAffinity := func(i int) operation {
		return func(t *testing.T) {
			if err := cache.ForgetPod(logger, podsWithAffinity[i]); err != nil {
				t.Error(err)
			}
		}
	}
	forgetPodWithPVC := func(podID int, node int, pvcID int) operation {
		return func(t *testing.T) {
			pod := makePodWithPVC(podID, node, pvcID)
			if err := cache.ForgetPod(logger, pod); err != nil {
				t.Error(err)
			}
		}
	}
	forgetPodInSnapshot := func(i int) operation {
		return func(t *testing.T) {
			if err := snapshot.ForgetPod(logger, pods[i]); err != nil {
				t.Error(err)
			}
		}
	}
	forgetPodWithAffinityInSnapshot := func(i int) operation {
		return func(t *testing.T) {
			if err := snapshot.ForgetPod(logger, podsWithAffinity[i]); err != nil {
				t.Error(err)
			}
		}
	}
	forgetPodWithPVCInSnapshot := func(podID int, node int, pvcID int) operation {
		return func(t *testing.T) {
			pod := makePodWithPVC(podID, node, pvcID)
			if err := snapshot.ForgetPod(logger, pod); err != nil {
				t.Error(err)
			}
		}
	}
	updateSnapshot := func() operation {
		return func(t *testing.T) {
			cache.UpdateSnapshot(logger, snapshot)
			if err := compareCacheWithNodeInfoSnapshot(t, cache, snapshot); err != nil {
				t.Error(err)
			}
		}
	}

	tests := []struct {
		name                           string
		operations                     []operation
		expected                       []*v1.Node
		expectedHavePodsWithAffinity   int
		expectedPodGroupStatesSnapshot map[fwk.EntityKey]*podGroupStateSnapshot
		expectedUsedPVCCounts          map[string]int
	}{
		{
			name:                  "Empty cache",
			operations:            []operation{},
			expected:              []*v1.Node{},
			expectedUsedPVCCounts: map[string]int{},
		},
		{
			name:                  "Single node",
			operations:            []operation{addNode(1)},
			expected:              []*v1.Node{nodes[1]},
			expectedUsedPVCCounts: map[string]int{},
		},
		{
			name: "Add node, remove it, add it again",
			operations: []operation{
				addNode(1), updateSnapshot(), removeNode(1), addNode(1),
			},
			expected:              []*v1.Node{nodes[1]},
			expectedUsedPVCCounts: map[string]int{},
		},
		{
			name: "Add node and remove it in the same cycle, add it again",
			operations: []operation{
				addNode(1), updateSnapshot(), addNode(2), removeNode(1),
			},
			expected:              []*v1.Node{nodes[2]},
			expectedUsedPVCCounts: map[string]int{},
		},
		{
			name: "Add a few nodes, and snapshot in the middle",
			operations: []operation{
				addNode(0), updateSnapshot(), addNode(1), updateSnapshot(), addNode(2),
				updateSnapshot(), addNode(3),
			},
			expected:              []*v1.Node{nodes[3], nodes[2], nodes[1], nodes[0]},
			expectedUsedPVCCounts: map[string]int{},
		},
		{
			name: "Add a few nodes, and snapshot in the end",
			operations: []operation{
				addNode(0), addNode(2), addNode(5), addNode(6),
			},
			expected:              []*v1.Node{nodes[6], nodes[5], nodes[2], nodes[0]},
			expectedUsedPVCCounts: map[string]int{},
		},
		{
			name: "Update some nodes",
			operations: []operation{
				addNode(0), addNode(1), addNode(5), updateSnapshot(), updateNode(1),
			},
			expected:              []*v1.Node{nodes[1], nodes[5], nodes[0]},
			expectedUsedPVCCounts: map[string]int{},
		},
		{
			name: "Add a few nodes, and remove all of them",
			operations: []operation{
				addNode(0), addNode(2), addNode(5), addNode(6), updateSnapshot(),
				removeNode(0), removeNode(2), removeNode(5), removeNode(6),
			},
			expected:              []*v1.Node{},
			expectedUsedPVCCounts: map[string]int{},
		},
		{
			name: "Add a few nodes, and remove some of them",
			operations: []operation{
				addNode(0), addNode(2), addNode(5), addNode(6), updateSnapshot(),
				removeNode(0), removeNode(6),
			},
			expected:              []*v1.Node{nodes[5], nodes[2]},
			expectedUsedPVCCounts: map[string]int{},
		},
		{
			name: "Add a few nodes, remove all of them, and add more",
			operations: []operation{
				addNode(2), addNode(5), addNode(6), updateSnapshot(),
				removeNode(2), removeNode(5), removeNode(6), updateSnapshot(),
				addNode(7), addNode(9),
			},
			expected:              []*v1.Node{nodes[9], nodes[7]},
			expectedUsedPVCCounts: map[string]int{},
		},
		{
			name: "Update nodes in particular order",
			operations: []operation{
				addNode(8), updateNode(2), updateNode(8), updateSnapshot(),
				addNode(1),
			},
			expected:              []*v1.Node{nodes[1], nodes[8], nodes[2]},
			expectedUsedPVCCounts: map[string]int{},
		},
		{
			name: "Add some nodes and some pods",
			operations: []operation{
				addNode(0), addNode(2), addNode(8), updateSnapshot(),
				addPod(8), addPod(2),
			},
			expected:              []*v1.Node{nodes[2], nodes[8], nodes[0]},
			expectedUsedPVCCounts: map[string]int{},
		},
		{
			name: "Updating a pod moves its node to the head",
			operations: []operation{
				addNode(0), addPod(0), addNode(2), addNode(4), updatePod(0),
			},
			expected:              []*v1.Node{nodes[0], nodes[4], nodes[2]},
			expectedUsedPVCCounts: map[string]int{},
		},
		{
			name: "Add pod before its node",
			operations: []operation{
				addNode(0), addPod(1), updatePod(1), addNode(1),
			},
			expected:              []*v1.Node{nodes[1], nodes[0]},
			expectedUsedPVCCounts: map[string]int{},
		},
		{
			name: "Remove node before its pods",
			operations: []operation{
				addNode(0), addNode(1), addPod(1), addPod(11), updateSnapshot(),
				removeNode(1), updateSnapshot(),
				updatePod(1), updatePod(11), removePod(1), removePod(11),
			},
			expected:              []*v1.Node{nodes[0]},
			expectedUsedPVCCounts: map[string]int{},
		},
		{
			name: "Add Pods with affinity",
			operations: []operation{
				addNode(0), addPodWithAffinity(0), updateSnapshot(), addNode(1),
			},
			expected:                     []*v1.Node{nodes[1], nodes[0]},
			expectedHavePodsWithAffinity: 1,
			expectedUsedPVCCounts:        map[string]int{},
		},
		{
			name: "Add Pods with PVC",
			operations: []operation{
				addNode(0), addPodWithPVC(0, 0, 0), updateSnapshot(), addNode(1),
			},
			expected:              []*v1.Node{nodes[1], nodes[0]},
			expectedUsedPVCCounts: map[string]int{"test-ns/test-pvc0": 1},
		},
		{
			name: "Add multiple nodes with pods with affinity",
			operations: []operation{
				addNode(0), addPodWithAffinity(0), updateSnapshot(), addNode(1), addPodWithAffinity(1), updateSnapshot(),
			},
			expected:                     []*v1.Node{nodes[1], nodes[0]},
			expectedHavePodsWithAffinity: 2,
			expectedUsedPVCCounts:        map[string]int{},
		},
		{
			name: "Add multiple nodes with pods with PVC",
			operations: []operation{
				addNode(0), addPodWithPVC(0, 0, 0), updateSnapshot(), addNode(1), addPodWithPVC(1, 1, 1), updateSnapshot(),
			},
			expected:              []*v1.Node{nodes[1], nodes[0]},
			expectedUsedPVCCounts: map[string]int{"test-ns/test-pvc0": 1, "test-ns/test-pvc1": 1},
		},
		{
			name: "Add multiple nodes with pods with multiple ref count PVC",
			operations: []operation{
				addNode(0), addPodWithPVC(0, 0, 0), addPodWithPVC(1, 0, 0), addPodWithPVC(2, 0, 1),
				addNode(1), addPodWithPVC(3, 1, 0), addPodWithPVC(4, 1, 3), addPodWithPVC(5, 1, 1),
				addNode(2), addPodWithPVC(7, 2, 3), addPodWithPVC(8, 2, 1), addPodWithPVC(9, 2, 1), updateSnapshot(),
			},
			expected: []*v1.Node{nodes[2], nodes[1], nodes[0]},
			expectedUsedPVCCounts: map[string]int{
				"test-ns/test-pvc0": 3,
				"test-ns/test-pvc1": 4,
				"test-ns/test-pvc3": 2,
			},
		},
		{
			name: "Add then Remove pods with affinity",
			operations: []operation{
				addNode(0), addNode(1), addPodWithAffinity(0), updateSnapshot(), removePodWithAffinity(0), updateSnapshot(),
			},
			expected:                     []*v1.Node{nodes[0], nodes[1]},
			expectedHavePodsWithAffinity: 0,
			expectedUsedPVCCounts:        map[string]int{},
		},
		{
			name: "Add then Remove pod with PVC",
			operations: []operation{
				addNode(0), addPodWithPVC(0, 0, 0), updateSnapshot(), removePodWithPVC(0, 0, 0), addPodWithPVC(2, 0, 2), updateSnapshot(),
			},
			expected:              []*v1.Node{nodes[0]},
			expectedUsedPVCCounts: map[string]int{"test-ns/test-pvc2": 1},
		},
		{
			name: "Add pod with PVC then terminate node without cleaning up pods",
			operations: []operation{
				addNode(0), addNode(1), addPodWithPVC(0, 0, 0), addPodWithPVC(1, 1, 1), updateSnapshot(),
				removeNode(0), updateSnapshot(),
			},
			expected:              []*v1.Node{nodes[1]},
			expectedUsedPVCCounts: map[string]int{"test-ns/test-pvc1": 1},
		},
		{
			name: "Add pod with multiple ref count PVC then terminate node without cleaning up pods",
			operations: []operation{
				addNode(0), addNode(1), addPodWithPVC(0, 0, 0), addPodWithPVC(1, 1, 1), addPodWithPVC(2, 1, 1),
				addPodWithPVC(3, 1, 2), addPodWithPVC(4, 0, 3), addPodWithPVC(5, 0, 0),
				addPodWithPVC(6, 1, 2), addPodWithPVC(7, 0, 4), addPodWithPVC(8, 1, 2), updateSnapshot(),
				removeNode(0), updateSnapshot(),
			},
			expected:              []*v1.Node{nodes[1]},
			expectedUsedPVCCounts: map[string]int{"test-ns/test-pvc1": 2, "test-ns/test-pvc2": 3},
		},
		{
			name: "Add pod with multiple ref count PVC then terminate node before cleaning up pods (node and pods events in reversed order)",
			operations: []operation{
				addNode(0), addNode(1), addPodWithPVC(0, 0, 0), addPodWithPVC(1, 1, 1), addPodWithPVC(2, 1, 1),
				addPodWithPVC(3, 1, 2), addPodWithPVC(4, 0, 3), addPodWithPVC(5, 0, 0),
				addPodWithPVC(6, 1, 2), addPodWithPVC(7, 0, 4), addPodWithPVC(8, 1, 2), updateSnapshot(),
				// Pod and node deletion
				removeNode(0), updateSnapshot(),
				removePodWithPVC(4, 0, 3), removePodWithPVC(5, 0, 0), updateSnapshot(),
			},
			expected:              []*v1.Node{nodes[1]},
			expectedUsedPVCCounts: map[string]int{"test-ns/test-pvc1": 2, "test-ns/test-pvc2": 3},
		},
		{
			name: "Add then Remove pod with PVC and add same pod again",
			operations: []operation{
				addNode(0), addPodWithPVC(0, 0, 0), updateSnapshot(), removePodWithPVC(0, 0, 0), addPodWithPVC(0, 0, 0), updateSnapshot(),
			},
			expected:              []*v1.Node{nodes[0]},
			expectedUsedPVCCounts: map[string]int{"test-ns/test-pvc0": 1},
		},
		{
			name: "Add and Remove multiple pods with PVC with same ref count length different content",
			operations: []operation{
				addNode(0), addNode(1), addPodWithPVC(0, 0, 0), addPodWithPVC(1, 1, 1), updateSnapshot(),
				removePodWithPVC(0, 0, 0), removePodWithPVC(1, 1, 1), addPodWithPVC(2, 0, 2), addPodWithPVC(3, 1, 3), updateSnapshot(),
			},
			expected:              []*v1.Node{nodes[1], nodes[0]},
			expectedUsedPVCCounts: map[string]int{"test-ns/test-pvc2": 1, "test-ns/test-pvc3": 1},
		},
		{
			name: "Add, Update and Remove multiple pods with SchedulingGroup",
			operations: []operation{
				addNode(0), addNode(1), addNode(2), addPodWithPodGroupName(0), addPodWithPodGroupName(1),
				addPodWithPodGroupName(2), updateSnapshot(),
				updatePodWithPodGroupName(0), removePodWithPodGroupName(1), updateSnapshot(),
			},
			expected:              []*v1.Node{nodes[1], nodes[0], nodes[2]},
			expectedUsedPVCCounts: map[string]int{},
			expectedPodGroupStatesSnapshot: map[fwk.EntityKey]*podGroupStateSnapshot{
				fwk.PodGroupKey("test-ns", "pg-0"): {
					podGroupStateData: podGroupStateData{
						allPods:         map[types.UID]*v1.Pod{"puid-podgroup-0": podsWithPodGroupName[0]},
						assignedPods:    sets.New[types.UID]("puid-podgroup-0"),
						unscheduledPods: sets.New[types.UID](),
						assumedPods:     make(map[types.UID]*v1.Pod),
					},
				},
				fwk.PodGroupKey("test-ns", "pg-2"): {
					podGroupStateData: podGroupStateData{
						allPods:         map[types.UID]*v1.Pod{"puid-podgroup-2": podsWithPodGroupName[2]},
						assignedPods:    sets.New[types.UID]("puid-podgroup-2"),
						unscheduledPods: sets.New[types.UID](),
						assumedPods:     make(map[types.UID]*v1.Pod),
					},
				},
			},
		},
		{
			name: "Add and Remove multiple pods with PVC",
			operations: []operation{
				addNode(0), addNode(1), addPodWithPVC(0, 0, 0), addPodWithPVC(1, 1, 1), addPodWithPVC(2, 0, 2), updateSnapshot(),
				removePodWithPVC(0, 0, 0), removePodWithPVC(1, 1, 1), updateSnapshot(), addPodWithPVC(0, 0, 0), updateSnapshot(),
				addPodWithPVC(3, 1, 3), addPodWithPVC(4, 0, 0), addPodWithPVC(5, 1, 1), updateSnapshot(),
				removePodWithPVC(0, 0, 0), removePodWithPVC(3, 1, 3), removePodWithPVC(4, 0, 0), updateSnapshot(),
			},
			expected:              []*v1.Node{nodes[0], nodes[1]},
			expectedUsedPVCCounts: map[string]int{"test-ns/test-pvc1": 1, "test-ns/test-pvc2": 1},
		},
		{
			name: "Assume and forget in cache, and in snapshot",
			operations: []operation{
				addNode(0), addNode(2), addNode(4), addNode(8), updateSnapshot(),
				assumePod(8), assumePodInSnapshot(4), assumePod(0), forgetPod(0),
				assumePodInSnapshot(2), forgetPodInSnapshot(4), updateSnapshot(),
			},
			expected:              []*v1.Node{nodes[0], nodes[8], nodes[4], nodes[2]},
			expectedUsedPVCCounts: map[string]int{},
		},
		{
			name: "Assume and forget in cache, and in snapshot, with affinity",
			operations: []operation{
				addNode(0), addNode(2), addNode(4), addNode(8), updateSnapshot(),
				assumePodWithAffinity(8), assumePodWithAffinityInSnapshot(4), assumePodWithAffinity(0), forgetPodWithAffinity(0),
				assumePodWithAffinityInSnapshot(2), forgetPodWithAffinityInSnapshot(4), updateSnapshot(),
			},
			expected:                     []*v1.Node{nodes[0], nodes[8], nodes[4], nodes[2]},
			expectedHavePodsWithAffinity: 1,
			expectedUsedPVCCounts:        map[string]int{},
		},
		{
			name: "Assume and forget in cache, and in snapshot, with PVC",
			operations: []operation{
				addNode(0), addNode(2), addNode(4), addNode(8), updateSnapshot(),
				assumePodWithPVC(8, 8, 8), assumePodWithPVCInSnapshot(4, 4, 4), assumePodWithPVC(0, 0, 0), forgetPodWithPVC(0, 0, 0),
				assumePodWithPVCInSnapshot(2, 2, 2), forgetPodWithPVCInSnapshot(4, 4, 4), updateSnapshot(),
			},
			expected:              []*v1.Node{nodes[0], nodes[8], nodes[4], nodes[2]},
			expectedUsedPVCCounts: map[string]int{"test-ns/test-pvc8": 1},
		},
		{
			name: "Assume and forget in cache, and in snapshot, with multiple PVC ref counts",
			operations: []operation{
				addNode(0), addNode(2), addNode(4), addNode(8), updateSnapshot(),
				assumePodWithPVC(8, 8, 0), assumePodWithPVCInSnapshot(4, 4, 0), assumePodWithPVC(0, 0, 0), forgetPodWithPVC(0, 0, 0),
				assumePodWithPVC(1, 2, 0), assumePodWithPVCInSnapshot(3, 4, 0), assumePodWithPVC(5, 0, 0), forgetPodWithPVC(5, 0, 0),
				assumePodWithPVC(2, 2, 0), assumePodWithPVCInSnapshot(10, 4, 0), forgetPodWithPVCInSnapshot(4, 4, 0), updateSnapshot(),
			},
			expected:              []*v1.Node{nodes[2], nodes[0], nodes[8], nodes[4]},
			expectedUsedPVCCounts: map[string]int{"test-ns/test-pvc0": 3},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			cache = newCache(ctx, time.Second, nil, true, false)
			snapshot = NewEmptySnapshot()

			for _, op := range test.operations {
				op(t)
			}

			cacheNodeSize := 0
			for _, n := range cache.nodes {
				if n.info.Node() != nil { // non-deleted nodes
					cacheNodeSize++
				}
			}
			if len(test.expected) != cacheNodeSize {
				t.Errorf("unexpected number of nodes. Expected: %v, got: %v", len(test.expected), cacheNodeSize)
			}
			var i int
			// Check that cache is in the expected state.
			for node := cache.headNode; node != nil; node = node.next {
				if node.info.Node() != nil {
					if node.info.Node().Name != test.expected[i].Name {
						t.Errorf("unexpected node. Expected: %v, got: %v, index: %v", test.expected[i].Name, node.info.Node().Name, i)
					}
					i++
				}
			}
			// Make sure we visited all the cached nodes in the above for loop.
			if i != cacheNodeSize {
				t.Errorf("Not all the nodes were visited by following the NodeInfo linked list. Expected to see %v nodes, saw %v.", len(cache.nodes), i)
			}

			// Check pod group states in the snapshot.
			if diff := cmp.Diff(test.expectedPodGroupStatesSnapshot, snapshot.podGroupStates, podGroupStateCmpOpts...); diff != "" {
				t.Errorf("unexpected podGroupStates in snapshot (-want, +got):\n%s", diff)
			}

			// Check number of nodes with pods with affinity
			if len(snapshot.havePodsWithAffinityNodeInfoList) != test.expectedHavePodsWithAffinity {
				t.Errorf("unexpected number of HavePodsWithAffinity nodes. Expected: %v, got: %v", test.expectedHavePodsWithAffinity, len(snapshot.havePodsWithAffinityNodeInfoList))
			}

			// Compare content of the used PVC set
			if diff := cmp.Diff(test.expectedUsedPVCCounts, snapshot.usedPVCRefCounts); diff != "" {
				t.Errorf("Unexpected usedPVCSet (-want +got):\n%s", diff)
			}

			// Always update the snapshot at the end of operations and compare it.
			if err := cache.UpdateSnapshot(logger, snapshot); err != nil {
				t.Error(err)
			}
			if err := compareCacheWithNodeInfoSnapshot(t, cache, snapshot); err != nil {
				t.Error(err)
			}
		})
	}
}

func compareCacheWithNodeInfoSnapshot(t *testing.T, cache *cacheImpl, snapshot *Snapshot) error {
	// Compare the map.
	if len(snapshot.nodeInfoMap) != cache.nodeTree.numNodes {
		return fmt.Errorf("unexpected number of nodes in the snapshot. Expected: %v, got: %v", cache.nodeTree.numNodes, len(snapshot.nodeInfoMap))
	}
	for name, ni := range cache.nodes {
		want := ni.info
		if want.Node() == nil {
			want = nil
		}
		if diff := cmp.Diff(want, snapshot.nodeInfoMap[name], nodeInfoCmpOpts...); diff != "" {
			return fmt.Errorf("Unexpected node info for node (-want, +got):\n%s", diff)
		}
	}
	// Compare the lists.
	if len(snapshot.nodeInfoList) != cache.nodeTree.numNodes {
		return fmt.Errorf("unexpected number of nodes in NodeInfoList. Expected: %v, got: %v", cache.nodeTree.numNodes, len(snapshot.nodeInfoList))
	}

	expectedNodeInfoList := make([]fwk.NodeInfo, 0, cache.nodeTree.numNodes)
	expectedHavePodsWithAffinityNodeInfoList := make([]fwk.NodeInfo, 0, cache.nodeTree.numNodes)
	expectedUsedPVCSet := map[string]int{}
	nodesList, err := cache.nodeTree.list()
	if err != nil {
		t.Fatal(err)
	}
	for _, nodeName := range nodesList {
		if n := snapshot.nodeInfoMap[nodeName]; n != nil {
			expectedNodeInfoList = append(expectedNodeInfoList, n)
			if len(n.PodsWithAffinity) > 0 {
				expectedHavePodsWithAffinityNodeInfoList = append(expectedHavePodsWithAffinityNodeInfoList, n)
			}
			for key, count := range n.PVCRefCounts {
				expectedUsedPVCSet[key] += count
			}
		} else {
			return fmt.Errorf("node %q exist in nodeTree but not in NodeInfoMap, this should not happen", nodeName)
		}
	}

	for i, expected := range expectedNodeInfoList {
		got := snapshot.nodeInfoList[i]
		if expected != got {
			return fmt.Errorf("unexpected NodeInfo pointer in NodeInfoList. Expected: %p, got: %p", expected, got)
		}
	}

	for i, expected := range expectedHavePodsWithAffinityNodeInfoList {
		got := snapshot.havePodsWithAffinityNodeInfoList[i]
		if expected != got {
			return fmt.Errorf("unexpected NodeInfo pointer in HavePodsWithAffinityNodeInfoList. Expected: %p, got: %p", expected, got)
		}
	}

	for key, count := range expectedUsedPVCSet {
		if snapshot.usedPVCRefCounts[key] != count {
			return fmt.Errorf("expected PVC %s to exist in UsedPVCSet. Expected: %v, got: %v", key, snapshot.usedPVCRefCounts[key], count)
		}
	}

	return nil
}

func TestSchedulerCache_updateNodeInfoSnapshotList(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)

	// Create a few nodes to be used in tests.
	var nodes []*v1.Node
	i := 0
	// List of number of nodes per zone, zone 0 -> 2, zone 1 -> 6
	for zone, nb := range []int{2, 6} {
		for j := 0; j < nb; j++ {
			nodes = append(nodes, &v1.Node{
				ObjectMeta: metav1.ObjectMeta{
					Name: fmt.Sprintf("node-%d", i),
					Labels: map[string]string{
						v1.LabelTopologyRegion: fmt.Sprintf("region-%d", zone),
						v1.LabelTopologyZone:   fmt.Sprintf("zone-%d", zone),
					},
				},
			})
			i++
		}
	}

	var cache *cacheImpl
	var snapshot *Snapshot

	addNode := func(t *testing.T, i int) {
		cache.AddNode(logger, nodes[i])
		_, ok := snapshot.nodeInfoMap[nodes[i].Name]
		if !ok {
			snapshot.nodeInfoMap[nodes[i].Name] = cache.nodes[nodes[i].Name].info
		}
	}

	updateSnapshot := func(t *testing.T) {
		cache.updateNodeInfoSnapshotList(logger, snapshot, true)
		if err := compareCacheWithNodeInfoSnapshot(t, cache, snapshot); err != nil {
			t.Error(err)
		}
	}

	tests := []struct {
		name       string
		operations func(t *testing.T)
		expected   []string
	}{
		{
			name:       "Empty cache",
			operations: func(t *testing.T) {},
			expected:   []string{},
		},
		{
			name: "Single node",
			operations: func(t *testing.T) {
				addNode(t, 0)
			},
			expected: []string{"node-0"},
		},
		{
			name: "Two nodes",
			operations: func(t *testing.T) {
				addNode(t, 0)
				updateSnapshot(t)
				addNode(t, 1)
			},
			expected: []string{"node-0", "node-1"},
		},
		{
			name: "bug 91601, two nodes, update the snapshot and add two nodes in different zones",
			operations: func(t *testing.T) {
				addNode(t, 2)
				addNode(t, 3)
				updateSnapshot(t)
				addNode(t, 4)
				addNode(t, 0)
			},
			expected: []string{"node-2", "node-0", "node-3", "node-4"},
		},
		{
			name: "bug 91601, 6 nodes, one in a different zone",
			operations: func(t *testing.T) {
				addNode(t, 2)
				addNode(t, 3)
				addNode(t, 4)
				addNode(t, 5)
				updateSnapshot(t)
				addNode(t, 6)
				addNode(t, 0)
			},
			expected: []string{"node-2", "node-0", "node-3", "node-4", "node-5", "node-6"},
		},
		{
			name: "bug 91601, 7 nodes, two in a different zone",
			operations: func(t *testing.T) {
				addNode(t, 2)
				updateSnapshot(t)
				addNode(t, 3)
				addNode(t, 4)
				updateSnapshot(t)
				addNode(t, 5)
				addNode(t, 6)
				addNode(t, 0)
				addNode(t, 1)
			},
			expected: []string{"node-2", "node-0", "node-3", "node-1", "node-4", "node-5", "node-6"},
		},
		{
			name: "bug 91601, 7 nodes, two in a different zone, different zone order",
			operations: func(t *testing.T) {
				addNode(t, 2)
				addNode(t, 1)
				updateSnapshot(t)
				addNode(t, 3)
				addNode(t, 4)
				updateSnapshot(t)
				addNode(t, 5)
				addNode(t, 6)
				addNode(t, 0)
			},
			expected: []string{"node-2", "node-1", "node-3", "node-0", "node-4", "node-5", "node-6"},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()
			cache = newCache(ctx, time.Second, nil, false, false)
			snapshot = NewEmptySnapshot()

			test.operations(t)

			// Always update the snapshot at the end of operations and compare it.
			cache.updateNodeInfoSnapshotList(logger, snapshot, true)
			if err := compareCacheWithNodeInfoSnapshot(t, cache, snapshot); err != nil {
				t.Error(err)
			}
			nodeNames := make([]string, len(snapshot.nodeInfoList))
			for i, nodeInfo := range snapshot.nodeInfoList {
				nodeNames[i] = nodeInfo.Node().Name
			}
			if diff := cmp.Diff(test.expected, nodeNames); diff != "" {
				t.Errorf("Unexpected nodeInfoList (-want, +got):\n%s", diff)
			}
		})
	}
}

func BenchmarkUpdate1kNodes30kPods(b *testing.B) {
	logger, _ := ktesting.NewTestContext(b)
	cache := setupCacheOf1kNodes30kPods(b)
	b.ResetTimer()
	for n := 0; n < b.N; n++ {
		cachedNodes := NewEmptySnapshot()
		cache.UpdateSnapshot(logger, cachedNodes)
	}
}

type testingMode interface {
	Fatalf(format string, args ...interface{})
}

func makeBasePod(t testingMode, nodeName, objName, cpu, mem, extended string, ports []v1.ContainerPort) *v1.Pod {
	req := make(map[v1.ResourceName]string)
	if cpu != "" {
		req[v1.ResourceCPU] = cpu
		req[v1.ResourceMemory] = mem

		if extended != "" {
			parts := strings.Split(extended, ":")
			if len(parts) != 2 {
				t.Fatalf("Invalid extended resource string: \"%s\"", extended)
			}
			req[v1.ResourceName(parts[0])] = parts[1]
		}
	}
	podWrapper := st.MakePod().Name(objName).Namespace("node_info_cache_test").UID(objName).Node(nodeName).Containers([]v1.Container{
		st.MakeContainer().Name("container").Image("pause").Resources(req).ContainerPort(ports).Obj(),
	})
	return podWrapper.Obj()
}

// checkImageStateSummary collect ImageStateSummary of image traverse nodes,
// the collected ImageStateSummary should be equal
func checkImageStateSummary(nodes map[string]*framework.NodeInfo, imageNames ...string) bool {
	for _, imageName := range imageNames {
		var imageState *fwk.ImageStateSummary
		for _, node := range nodes {
			state, ok := node.ImageStates[imageName]
			if !ok {
				continue
			}
			if imageState == nil {
				imageState = state
				continue
			}
			if diff := cmp.Diff(imageState, state); diff != "" {
				return false
			}
		}
	}
	return true
}

func TestCacheImageStateBitsetAndInterning(t *testing.T) {
	logger, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	c := newCache(ctx, time.Second, nil, false, false)

	// Two nodes with identical images in different orders + a duplicate name on n1.
	n1 := st.MakeNode().Name("n1").Obj()
	n1.Status.Images = []v1.ContainerImage{
		{Names: []string{"img-a:1", "img-a:1"}, SizeBytes: 100},
		{Names: []string{"img-b:1"}, SizeBytes: 200},
	}
	n2 := st.MakeNode().Name("n2").Obj()
	n2.Status.Images = []v1.ContainerImage{
		{Names: []string{"img-b:1"}, SizeBytes: 200},
		{Names: []string{"img-a:1"}, SizeBytes: 100},
	}

	c.AddNode(logger, n1)
	c.AddNode(logger, n2)

	// Duplicate image name on n1 must not double-count NumNodes.
	if got := c.imageStates["img-a:1"].summary.NumNodes; got != 2 {
		t.Fatalf("img-a:1 NumNodes = %d, want 2", got)
	}
	if !c.imageStates["img-a:1"].hasNode(c.nodes["n1"].nodeID) || !c.imageStates["img-a:1"].hasNode(c.nodes["n2"].nodeID) {
		t.Fatalf("expected both n1 and n2 in img-a:1 bitset")
	}
	if c.nodes["n1"].imageSet != c.nodes["n2"].imageSet {
		t.Fatalf("expected identical image sets to share internedImageSet")
	}
	if c.nodes["n1"].imageSet.refs != 2 {
		t.Fatalf("expected internedImageSet refs = 2, got %d", c.nodes["n1"].imageSet.refs)
	}

	snap := NewEmptySnapshot()
	if err := c.UpdateSnapshot(logger, snap); err != nil {
		t.Fatalf("UpdateSnapshot failed: %v", err)
	}
	if snap.nodeInfoMap["n1"].ImageStates["img-a:1"] != snap.nodeInfoMap["n2"].ImageStates["img-a:1"] {
		t.Fatalf("expected snapshot nodes to share immutable *ImageStateSummary pointer")
	}
	if snap.nodeInfoMap["n1"].ImageStates["img-a:1"].NumNodes != 2 {
		t.Fatalf("expected snapshot NumNodes = 2, got %d", snap.nodeInfoMap["n1"].ImageStates["img-a:1"].NumNodes)
	}

	// StartMutations / EndMutations must preserve ImageStates cleanly.
	if err := snap.StartMutations(); err != nil {
		t.Fatalf("StartMutations failed: %v", err)
	}
	if snap.nodeInfoMap["n1"].ImageStates["img-a:1"].NumNodes != 2 {
		t.Fatalf("expected StartMutations snapshot NumNodes = 2")
	}
	if err := snap.EndMutations(); err != nil {
		t.Fatalf("EndMutations failed: %v", err)
	}

	// Heartbeat UpdateNode with unchanged images must keep imageStateGen unchanged.
	genBefore := c.imageStateGen
	n1Heartbeat := n1.DeepCopy()
	n1Heartbeat.Labels = map[string]string{"hb": "1"}
	c.UpdateNode(logger, n1, n1Heartbeat)
	if c.imageStateGen != genBefore {
		t.Fatalf("expected imageStateGen unchanged on heartbeat update, got %d -> %d", genBefore, c.imageStateGen)
	}

	// UpdateNode changing images on n1 must decrement img-b:1 and evict old ref.
	n1Updated := n1Heartbeat.DeepCopy()
	n1Updated.Status.Images = []v1.ContainerImage{{Names: []string{"img-a:1"}, SizeBytes: 100}}
	c.UpdateNode(logger, n1Heartbeat, n1Updated)
	if got := c.imageStates["img-b:1"].summary.NumNodes; got != 1 {
		t.Fatalf("img-b:1 NumNodes after update = %d, want 1", got)
	}
	if c.imageStates["img-b:1"].hasNode(c.nodes["n1"].nodeID) {
		t.Fatalf("expected n1 removed from img-b:1 bitset")
	}

	// Out-of-order UpdateNode where oldNode.Images == newNode.Images but cached prevNode.Images differs
	// must still reconcile from cached prevNode to newNode.
	n1Target := n1Updated.DeepCopy()
	n1Target.Status.Images = []v1.ContainerImage{{Names: []string{"img-c:1"}, SizeBytes: 300}}
	c.UpdateNode(logger, n1Target.DeepCopy(), n1Target)
	if _, ok := c.nodes["n1"].info.GetImageStates()["img-c:1"]; !ok {
		t.Fatalf("expected img-c:1 on n1 after out-of-order UpdateNode")
	}
	if _, ok := c.nodes["n1"].info.GetImageStates()["img-a:1"]; ok {
		t.Fatalf("expected stale img-a:1 removed from n1 after out-of-order UpdateNode")
	}

	// In-place Status.Images mutation followed by UpdateNode(nil, node) must cleanly swap image bits.
	n1Target.Status.Images = []v1.ContainerImage{{Names: []string{"img-a:1"}, SizeBytes: 100}}
	c.UpdateNode(logger, nil, n1Target)
	if _, ok := c.imageStates["img-c:1"]; ok {
		t.Fatalf("expected img-c:1 evicted after in-place UpdateNode")
	}

	// Updating to empty Status.Images and ContainerImage with empty Names resets ImageStates.
	n1EmptyNames := n1Target.DeepCopy()
	n1EmptyNames.Status.Images = []v1.ContainerImage{{Names: nil, SizeBytes: 100}}
	c.UpdateNode(logger, n1Target, n1EmptyNames)
	if len(c.nodes["n1"].info.GetImageStates()) != 0 {
		t.Fatalf("expected empty ImageStates for ContainerImage with empty Names")
	}
	n1NoImages := n1EmptyNames.DeepCopy()
	n1NoImages.Status.Images = nil
	c.UpdateNode(logger, n1EmptyNames, n1NoImages)
	if len(c.nodes["n1"].info.GetImageStates()) != 0 {
		t.Fatalf("expected empty ImageStates when Status.Images is nil")
	}

	// Restore img-a:1 on n1, then remove n1 via skeletal delete object and n2 via ghost-pod lifecycle,
	// verifying full eviction of imageStates/imageSets and clean nodeID recycling.
	n1Restored := n1NoImages.DeepCopy()
	n1Restored.Status.Images = []v1.ContainerImage{{Names: []string{"img-a:1"}, SizeBytes: 100}}
	c.UpdateNode(logger, n1NoImages, n1Restored)

	ghostPod := makeBasePod(t, "n2", "ghost-pod", "0", "0", "", nil)
	if err := c.AddPod(logger, ghostPod); err != nil {
		t.Fatalf("AddPod(ghostPod) failed: %v", err)
	}
	// Skeletal node delete (no Status.Images) on both n1 and ghost n2.
	if err := c.RemoveNode(logger, st.MakeNode().Name("n1").Obj()); err != nil {
		t.Fatalf("RemoveNode(skeletal n1) failed: %v", err)
	}
	if err := c.RemoveNode(logger, st.MakeNode().Name("n2").Obj()); err != nil {
		t.Fatalf("RemoveNode(skeletal ghost n2) failed: %v", err)
	}
	if err := c.RemovePod(logger, ghostPod); err != nil {
		t.Fatalf("RemovePod(ghostPod) failed: %v", err)
	}
	if len(c.imageStates) != 0 {
		t.Fatalf("expected empty imageStates after removing all nodes, got %d", len(c.imageStates))
	}
	if len(c.imageSets) != 0 {
		t.Fatalf("expected empty imageSets after removing all nodes, got %d", len(c.imageSets))
	}

	// RemoveNode error path (mismatched zone label on delete object) must still clear imageStates
	// and recycle nodeID cleanly so the next node added does not lose shared images.
	nZone := st.MakeNode().Name("n-zone").Label(v1.LabelTopologyZone, "zone-a").Obj()
	nZone.Status.Images = []v1.ContainerImage{{Names: []string{"zone-img:1"}, SizeBytes: 64}}
	c.AddNode(logger, nZone)
	nZoneWrong := st.MakeNode().Name("n-zone").Label(v1.LabelTopologyZone, "zone-b").Obj()
	if err := c.RemoveNode(logger, nZoneWrong); err == nil {
		t.Fatalf("expected error removing node from wrong zone")
	}
	if len(c.imageStates) != 0 || len(c.imageSets) != 0 {
		t.Fatalf("expected empty imageStates/imageSets after RemoveNode error, got %d/%d", len(c.imageStates), len(c.imageSets))
	}
	nAfterErr := st.MakeNode().Name("n-after-err").Obj()
	nAfterErr.Status.Images = []v1.ContainerImage{{Names: []string{"zone-img:1"}, SizeBytes: 64}}
	c.AddNode(logger, nAfterErr)
	if _, ok := c.nodes["n-after-err"].info.GetImageStates()["zone-img:1"]; !ok {
		t.Fatalf("expected recycled nodeID after RemoveNode error to retain zone-img:1")
	}
	if err := c.RemoveNode(logger, nAfterErr); err != nil {
		t.Fatalf("RemoveNode(n-after-err) failed: %v", err)
	}

	// Synthetic hash-collision bucket test: two distinct internedImageSets under the same key.
	nCol1 := st.MakeNode().Name("col-1").Obj()
	nCol1.Status.Images = []v1.ContainerImage{{Names: []string{"col-img-1"}, SizeBytes: 10}}
	c.AddNode(logger, nCol1)
	colKey := c.nodes["col-1"].imageSet.key
	fakeSummary := &fwk.ImageStateSummary{Size: 20, NumNodes: 1}
	fakeIS := &internedImageSet{
		key:     colKey,
		refs:    1,
		liveMap: map[string]*fwk.ImageStateSummary{"col-img-fake": fakeSummary},
	}
	c.imageSets[colKey] = append([]*internedImageSet{fakeIS}, c.imageSets[colKey]...)
	nCol2 := st.MakeNode().Name("col-2").Obj()
	nCol2.Status.Images = []v1.ContainerImage{{Names: []string{"col-img-1"}, SizeBytes: 10}}
	c.AddNode(logger, nCol2)
	if c.nodes["col-2"].imageSet != c.nodes["col-1"].imageSet {
		t.Fatalf("expected matchesImageSet to skip colliding fakeIS and match col-1's imageSet")
	}
	if err := c.RemoveNode(logger, nCol1); err != nil {
		t.Fatalf("RemoveNode(col-1) failed: %v", err)
	}
	if err := c.RemoveNode(logger, nCol2); err != nil {
		t.Fatalf("RemoveNode(col-2) failed: %v", err)
	}
	if len(c.imageSets[colKey]) != 1 || c.imageSets[colKey][0] != fakeIS {
		t.Fatalf("expected releaseImageSet to shrink multi-entry bucket leaving fakeIS")
	}
	delete(c.imageSets, colKey)

	// Verify >64-node multi-word bitset boundaries (crossing bits 63/64 and 127/128) and nodeID recycling.
	const numBoundaryNodes = 130
	boundaryNodes := make([]*v1.Node, numBoundaryNodes)
	for i := range numBoundaryNodes {
		n := st.MakeNode().Name(fmt.Sprintf("bn-%d", i)).Obj()
		n.Status.Images = []v1.ContainerImage{{Names: []string{"shared:1"}, SizeBytes: 512}}
		boundaryNodes[i] = n
		c.AddNode(logger, n)
	}
	sharedEntry := c.imageStates["shared:1"]
	if got := sharedEntry.summary.NumNodes; got != numBoundaryNodes {
		t.Fatalf("shared:1 NumNodes = %d, want %d", got, numBoundaryNodes)
	}
	if sharedEntry.hasNode(9999) || sharedEntry.removeNode(9999) {
		t.Fatalf("expected out-of-range nodeID 9999 to return false")
	}
	for _, idx := range []int{0, 63, 64, 127, 128, 129} {
		if err := c.RemoveNode(logger, st.MakeNode().Name(boundaryNodes[idx].Name).Obj()); err != nil {
			t.Fatalf("RemoveNode(%d) failed: %v", idx, err)
		}
		recycled := st.MakeNode().Name(fmt.Sprintf("recycled-%d", idx)).Obj()
		recycled.Status.Images = []v1.ContainerImage{{Names: []string{"shared:1"}, SizeBytes: 512}}
		c.AddNode(logger, recycled)
		if _, ok := c.nodes[recycled.Name].info.GetImageStates()["shared:1"]; !ok {
			t.Fatalf("recycled node %s missing shared:1 in ImageStates", recycled.Name)
		}
	}
}

func setupCacheOf1kNodes30kPods(b *testing.B) Cache {
	logger, ctx := ktesting.NewTestContext(b)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	cache := newCache(ctx, time.Second, nil, false, false)
	for i := 0; i < 1000; i++ {
		nodeName := fmt.Sprintf("node-%d", i)
		cache.AddNode(logger, st.MakeNode().Name(nodeName).Obj())
		for j := 0; j < 30; j++ {
			objName := fmt.Sprintf("%s-pod-%d", nodeName, j)
			pod := makeBasePod(b, nodeName, objName, "0", "0", "", nil)

			if err := cache.AddPod(logger, pod); err != nil {
				b.Fatalf("AddPod failed: %v", err)
			}
		}
	}
	return cache
}

func isForgottenFromCache(p *v1.Pod, c *cacheImpl) error {
	if assumed, err := c.IsAssumedPod(p); err != nil {
		return err
	} else if assumed {
		return errors.New("still assumed")
	}
	if _, err := c.GetPod(p); err == nil {
		return errors.New("still in cache")
	}
	return nil
}

// getNodeInfo returns cached data for the node name.
func (cache *cacheImpl) getNodeInfo(nodeName string) (*v1.Node, error) {
	cache.mu.RLock()
	defer cache.mu.RUnlock()

	n, ok := cache.nodes[nodeName]
	if !ok {
		return nil, fmt.Errorf("node %q not found in cache", nodeName)
	}

	return n.info.Node(), nil
}

func Test_AddCompositePodGroup(t *testing.T) {
	cpg1 := st.MakeCompositePodGroup().Name("cpg1").Namespace("ns1").Obj()
	cpg2 := st.MakeCompositePodGroup().Name("cpg2").Namespace("ns1").Obj()
	cpg3WithParent := st.MakeCompositePodGroup().Name("cpg3").Namespace("ns1").ParentCompositePodGroup("cpg1").Obj()
	cpg4WithParent := st.MakeCompositePodGroup().Name("cpg4").Namespace("ns1").ParentCompositePodGroup("cpg1").Obj()

	pgChild := st.MakePodGroup().Name("pgChild").Namespace("ns1").UID("uid1").ParentCompositePodGroup("cpg1").Obj()
	cpg1Key := fwk.CompositePodGroupKey("ns1", "cpg1")

	tests := []struct {
		name         string
		initialPGs   []*schedulingv1beta1.PodGroup
		cpgsToAdd    []*schedulingv1beta1.CompositePodGroup
		wantCPGs     map[fwk.EntityKey]*schedulingv1beta1.CompositePodGroup
		wantChildren map[fwk.EntityKey]sets.Set[fwk.EntityKey]
	}{
		{
			name:      "add multiple composite pod groups",
			cpgsToAdd: []*schedulingv1beta1.CompositePodGroup{cpg1, cpg2},
			wantCPGs: map[fwk.EntityKey]*schedulingv1beta1.CompositePodGroup{
				fwk.CompositePodGroupKey("ns1", "cpg1"): cpg1,
				fwk.CompositePodGroupKey("ns1", "cpg2"): cpg2,
			},
			wantChildren: map[fwk.EntityKey]sets.Set[fwk.EntityKey]{},
		},
		{
			name:      "add composite pod group with parent, parent already has other composite pod group child",
			cpgsToAdd: []*schedulingv1beta1.CompositePodGroup{cpg3WithParent, cpg4WithParent},
			wantCPGs: map[fwk.EntityKey]*schedulingv1beta1.CompositePodGroup{
				fwk.CompositePodGroupKey("ns1", "cpg3"): cpg3WithParent,
				fwk.CompositePodGroupKey("ns1", "cpg4"): cpg4WithParent,
			},
			wantChildren: map[fwk.EntityKey]sets.Set[fwk.EntityKey]{
				cpg1Key: sets.New(
					fwk.CompositePodGroupKey("ns1", "cpg3"),
					fwk.CompositePodGroupKey("ns1", "cpg4"),
				),
			},
		},
		{
			name:       "add composite pod group with parent, parent already has pod group child",
			initialPGs: []*schedulingv1beta1.PodGroup{pgChild},
			cpgsToAdd:  []*schedulingv1beta1.CompositePodGroup{cpg3WithParent},
			wantCPGs: map[fwk.EntityKey]*schedulingv1beta1.CompositePodGroup{
				fwk.CompositePodGroupKey("ns1", "cpg3"): cpg3WithParent,
			},
			wantChildren: map[fwk.EntityKey]sets.Set[fwk.EntityKey]{
				cpg1Key: sets.New(
					fwk.PodGroupKey("ns1", "pgChild"),
					fwk.CompositePodGroupKey("ns1", "cpg3"),
				),
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			cache := newCache(ctx, time.Second, nil, true, true)
			for _, pg := range tt.initialPGs {
				cache.AddGenericPodGroup(fwk.NewGenericPodGroup(pg))
			}
			for _, cpg := range tt.cpgsToAdd {
				cache.AddGenericPodGroup(fwk.NewGenericCompositePodGroup(cpg))
			}

			gotCPGs := make(map[fwk.EntityKey]*schedulingv1beta1.CompositePodGroup)
			gotChildren := make(map[fwk.EntityKey]sets.Set[fwk.EntityKey])

			for k, cpgs := range cache.compositePodGroupStates {
				if cpgs.compositePodGroup != nil {
					gotCPGs[k] = cpgs.compositePodGroup
				}
				if len(cpgs.children) > 0 {
					gotChildren[k] = cpgs.children
				}
			}

			if diff := cmp.Diff(tt.wantCPGs, gotCPGs); diff != "" {
				t.Errorf("Unexpected compositePodGroups (-want,+got)\\n%s", diff)
			}
			if diff := cmp.Diff(tt.wantChildren, gotChildren); diff != "" {
				t.Errorf("Unexpected children (-want,+got)\\n%s", diff)
			}
		})
	}
}

func Test_RemoveCompositePodGroup(t *testing.T) {
	cpg1 := st.MakeCompositePodGroup().Name("cpg1").Namespace("ns1").Obj()
	cpg3WithParent := st.MakeCompositePodGroup().Name("cpg3").Namespace("ns1").ParentCompositePodGroup("cpg1").Obj()
	cpg4WithParent := st.MakeCompositePodGroup().Name("cpg4").Namespace("ns1").ParentCompositePodGroup("cpg1").Obj()

	pgChild := st.MakePodGroup().Name("pgChild").Namespace("ns1").UID("uid1").ParentCompositePodGroup("cpg1").Obj()

	cpgMid := st.MakeCompositePodGroup().Name("cpgMid").Namespace("ns1").ParentCompositePodGroup("cpg1").Obj()
	pgLeaf := st.MakePodGroup().Name("pgLeaf").Namespace("ns1").UID("uidLeaf").ParentCompositePodGroup("cpgMid").Obj()

	cpg1Key := fwk.CompositePodGroupKey("ns1", "cpg1")
	cpgMidKey := fwk.CompositePodGroupKey("ns1", "cpgMid")

	tests := []struct {
		name         string
		initialPGs   []*schedulingv1beta1.PodGroup
		initialCPGs  []*schedulingv1beta1.CompositePodGroup
		cpgToDelete  *schedulingv1beta1.CompositePodGroup
		wantCPGs     map[fwk.EntityKey]*schedulingv1beta1.CompositePodGroup
		wantChildren map[fwk.EntityKey]sets.Set[fwk.EntityKey]
	}{
		{
			name:         "delete composite pod group with parent, cleans up children map",
			initialCPGs:  []*schedulingv1beta1.CompositePodGroup{cpg3WithParent},
			cpgToDelete:  cpg3WithParent,
			wantCPGs:     map[fwk.EntityKey]*schedulingv1beta1.CompositePodGroup{},
			wantChildren: map[fwk.EntityKey]sets.Set[fwk.EntityKey]{},
		},
		{
			name:        "delete composite pod group with parent, parent has both other pg and cpg children",
			initialPGs:  []*schedulingv1beta1.PodGroup{pgChild},
			initialCPGs: []*schedulingv1beta1.CompositePodGroup{cpg3WithParent, cpg4WithParent},
			cpgToDelete: cpg3WithParent,
			wantCPGs: map[fwk.EntityKey]*schedulingv1beta1.CompositePodGroup{
				fwk.CompositePodGroupKey("ns1", "cpg4"): cpg4WithParent,
			},
			wantChildren: map[fwk.EntityKey]sets.Set[fwk.EntityKey]{
				cpg1Key: sets.New(
					fwk.PodGroupKey("ns1", "pgChild"),
					fwk.CompositePodGroupKey("ns1", "cpg4"),
				),
			},
		},
		{
			name:        "delete mid cpg from root-mid-leaf hierarchy",
			initialPGs:  []*schedulingv1beta1.PodGroup{pgLeaf},
			initialCPGs: []*schedulingv1beta1.CompositePodGroup{cpg1, cpgMid},
			cpgToDelete: cpgMid,
			wantCPGs: map[fwk.EntityKey]*schedulingv1beta1.CompositePodGroup{
				cpg1Key: cpg1,
			},
			wantChildren: map[fwk.EntityKey]sets.Set[fwk.EntityKey]{
				cpgMidKey: sets.New(fwk.PodGroupKey("ns1", "pgLeaf")),
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			cache := newCache(ctx, time.Second, nil, true, true)
			for _, pg := range tt.initialPGs {
				cache.AddGenericPodGroup(fwk.NewGenericPodGroup(pg))
			}
			for _, cpg := range tt.initialCPGs {
				cache.AddGenericPodGroup(fwk.NewGenericCompositePodGroup(cpg))
			}

			cache.RemoveGenericPodGroup(klog.FromContext(ctx), fwk.NewGenericCompositePodGroup(tt.cpgToDelete))

			gotCPGs := make(map[fwk.EntityKey]*schedulingv1beta1.CompositePodGroup)
			gotChildren := make(map[fwk.EntityKey]sets.Set[fwk.EntityKey])

			for k, cpgs := range cache.compositePodGroupStates {
				if cpgs.compositePodGroup != nil {
					gotCPGs[k] = cpgs.compositePodGroup
				}
				if len(cpgs.children) > 0 {
					gotChildren[k] = cpgs.children
				}
			}

			if diff := cmp.Diff(tt.wantCPGs, gotCPGs); diff != "" {
				t.Errorf("Unexpected compositePodGroups (-want,+got)\\n%s", diff)
			}
			if diff := cmp.Diff(tt.wantChildren, gotChildren); diff != "" {
				t.Errorf("Unexpected children (-want,+got)\\n%s", diff)
			}
		})
	}
}

func TestCache_FindRootGroup(t *testing.T) {
	pg1 := st.MakePodGroup().Name("pg1").Namespace("ns1").ParentCompositePodGroup("cpg1").Obj()
	pgRoot := st.MakePodGroup().Name("pg_root").Namespace("ns1").Obj()
	pgMissingParent := st.MakePodGroup().Name("pg_missing_parent").Namespace("ns1").ParentCompositePodGroup("non-existent").Obj()
	cpg1 := st.MakeCompositePodGroup().Name("cpg1").Namespace("ns1").ParentCompositePodGroup("cpg2").Obj()
	cpg2 := st.MakeCompositePodGroup().Name("cpg2").Namespace("ns1").Obj()

	setupCacheForRootGroupTest := func(ctx context.Context, compositePodGroupEnabled bool) *cacheImpl {
		c := newCache(ctx, time.Second, nil, true, compositePodGroupEnabled)
		c.AddGenericPodGroup(fwk.NewGenericPodGroup(pg1))
		c.AddGenericPodGroup(fwk.NewGenericPodGroup(pgRoot))
		c.AddGenericPodGroup(fwk.NewGenericPodGroup(pgMissingParent))
		c.AddGenericPodGroup(fwk.NewGenericCompositePodGroup(cpg1))
		c.AddGenericPodGroup(fwk.NewGenericCompositePodGroup(cpg2))
		return c
	}

	tests := []struct {
		name                     string
		compositePodGroupEnabled bool
		key                      fwk.EntityKey
		want                     *fwk.GenericPodGroup
	}{
		{
			name:                     "from pg to cpg root (CompositePodGroupEnabled=true)",
			compositePodGroupEnabled: true,
			key:                      fwk.PodGroupKey("ns1", "pg1"),
			want:                     fwk.NewGenericCompositePodGroup(cpg2),
		},
		{
			name:                     "from cpg to cpg root (CompositePodGroupEnabled=true)",
			compositePodGroupEnabled: true,
			key:                      fwk.CompositePodGroupKey("ns1", "cpg1"),
			want:                     fwk.NewGenericCompositePodGroup(cpg2),
		},
		{
			name:                     "from cpg root to cpg root (CompositePodGroupEnabled=true)",
			compositePodGroupEnabled: true,
			key:                      fwk.CompositePodGroupKey("ns1", "cpg2"),
			want:                     fwk.NewGenericCompositePodGroup(cpg2),
		},
		{
			name:                     "from pg to pg root (CompositePodGroupEnabled=true)",
			compositePodGroupEnabled: true,
			key:                      fwk.PodGroupKey("ns1", "pg_root"),
			want:                     fwk.NewGenericPodGroup(pgRoot),
		},
		{
			name: "from pg (with parent set), (CompositePodGroupEnabled=false)",
			key:  fwk.PodGroupKey("ns1", "pg1"),
			want: fwk.NewGenericPodGroup(pg1),
		},
		{
			name:                     "missing intermediate",
			compositePodGroupEnabled: true,
			key:                      fwk.PodGroupKey("ns1", "pg_missing_parent"),
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			c := setupCacheForRootGroupTest(ctx, tt.compositePodGroupEnabled)

			root, err := c.FindRootGroup(tt.key)
			if err != nil {
				t.Fatalf("FindRootGroup(%v) failed unexpectedly: %v", tt.key, err)
			}
			if diff := cmp.Diff(tt.want, root); diff != "" {
				t.Errorf("FindRootGroup(%v) unexpected diff (-want,+got):\n%s", tt.key, diff)
			}
		})
	}
}

func TestCache_FindRootGroup_Errors(t *testing.T) {
	pgCycle := st.MakePodGroup().Name("pg_cycle").Namespace("ns1").ParentCompositePodGroup("cpg_cycle_1").Obj()
	cpgCycle1 := st.MakeCompositePodGroup().Name("cpg_cycle_1").Namespace("ns1").ParentCompositePodGroup("cpg_cycle_2").Obj()
	cpgCycle2 := st.MakeCompositePodGroup().Name("cpg_cycle_2").Namespace("ns1").ParentCompositePodGroup("cpg_cycle_1").Obj()

	setupCacheForRootGroupTest := func(ctx context.Context) *cacheImpl {
		c := newCache(ctx, time.Second, nil, true, true)
		c.AddGenericPodGroup(fwk.NewGenericPodGroup(pgCycle))
		c.AddGenericPodGroup(fwk.NewGenericCompositePodGroup(cpgCycle1))
		c.AddGenericPodGroup(fwk.NewGenericCompositePodGroup(cpgCycle2))
		return c
	}

	tests := []struct {
		name string
		key  fwk.EntityKey
	}{
		{
			name: "cycle detected",
			key:  fwk.PodGroupKey("ns1", "pg_cycle"),
		},
		{
			name: "pod key type is not supported",
			key:  fwk.PodKey("ns1", "pod1"),
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, ctx := ktesting.NewTestContext(t)
			c := setupCacheForRootGroupTest(ctx)

			if _, err := c.FindRootGroup(tt.key); err == nil {
				t.Fatalf("FindRootGroup(%v) expected an error, got nil", tt.key)
			}
		})
	}
}

func TestCache_HavePodsWithRequiredNonHostScopedAntiAffinity(t *testing.T) {
	testCases := []struct {
		name                            string
		nodes                           []*v1.Node
		pods                            []*v1.Pod
		expectedNodesIfFastPathEnabled  sets.Set[string]
		expectedNodesIfFastPathDisabled sets.Set[string]
	}{
		{
			name: "1 node, pod with non-host-scoped AA",
			nodes: []*v1.Node{
				st.MakeNode().Name("node-1").Obj(),
			},
			pods: []*v1.Pod{
				st.MakePod().Name("pod-1").UID("pod-1").Node("node-1").
					PodAntiAffinityExists("label", "zone", st.PodAntiAffinityWithRequiredReq).Obj(),
			},
			expectedNodesIfFastPathEnabled:  sets.New("node-1"),
			expectedNodesIfFastPathDisabled: sets.New[string](),
		},
		{
			name: "2 nodes, each with 1 pod with non-host-scoped AA",
			nodes: []*v1.Node{
				st.MakeNode().Name("node-1").Obj(),
				st.MakeNode().Name("node-2").Obj(),
			},
			pods: []*v1.Pod{
				st.MakePod().Name("pod-1").UID("pod-1").Node("node-1").
					PodAntiAffinityExists("label", "zone", st.PodAntiAffinityWithRequiredReq).Obj(),
				st.MakePod().Name("pod-2").UID("pod-2").Node("node-2").
					PodAntiAffinityExists("label", "zone", st.PodAntiAffinityWithRequiredReq).Obj(),
			},
			expectedNodesIfFastPathEnabled:  sets.New("node-1", "node-2"),
			expectedNodesIfFastPathDisabled: sets.New[string](),
		},
		{
			name: "1 node, pod with host-scoped AA",
			nodes: []*v1.Node{
				st.MakeNode().Name("node-1").Obj(),
			},
			pods: []*v1.Pod{
				st.MakePod().Name("pod-1").UID("pod-1").Node("node-1").
					PodAntiAffinityExists("label", v1.LabelHostname, st.PodAntiAffinityWithRequiredReq).Obj(),
			},
			expectedNodesIfFastPathEnabled:  sets.New[string](),
			expectedNodesIfFastPathDisabled: sets.New[string](),
		},
		{
			name: "2 nodes, 1 with pod with non-host-scoped AA and the other one with pod with no AA at all",
			nodes: []*v1.Node{
				st.MakeNode().Name("node-1").Obj(),
				st.MakeNode().Name("node-2").Obj(),
			},
			pods: []*v1.Pod{
				st.MakePod().Name("pod-1").UID("pod-1").Node("node-1").
					PodAntiAffinityExists("label", "zone", st.PodAntiAffinityWithRequiredReq).Obj(),
				st.MakePod().Name("pod-2").UID("pod-2").Node("node-2").Obj(),
			},
			expectedNodesIfFastPathEnabled:  sets.New("node-1"),
			expectedNodesIfFastPathDisabled: sets.New[string](),
		},
	}

	for _, interPodAffinityHostnameFastPathEnabled := range []bool{true, false} {
		for _, tc := range testCases {
			t.Run(fmt.Sprintf("%s (InterPodAffinityHostnameFastPath=%v)", tc.name, interPodAffinityHostnameFastPathEnabled), func(t *testing.T) {
				featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InterPodAffinityHostnameFastPath, interPodAffinityHostnameFastPathEnabled)
				logger, _ := ktesting.NewTestContext(t)
				cache := newCache(context.Background(), time.Second, nil, false, false)
				for _, node := range tc.nodes {
					cache.AddNode(logger, node)
				}

				snapshot := NewEmptySnapshot()
				if err := cache.UpdateSnapshot(logger, snapshot); err != nil {
					t.Fatalf("UpdateSnapshot failed: %v", err)
				}
				antiAffinityList, err := snapshot.HavePodsWithRequiredNonHostScopedAntiAffinityList()
				if err != nil {
					t.Fatalf("HavePodsWithRequiredNonHostScopedAntiAffinityList failed: %v", err)
				}
				if len(antiAffinityList) != 0 {
					t.Errorf("expected 0 nodes before adding pods, got %d", len(antiAffinityList))
				}

				// Add pods
				for _, pod := range tc.pods {
					if err := cache.AddPod(logger, pod); err != nil {
						t.Fatalf("AddPod failed: %v", err)
					}
				}

				if err := cache.UpdateSnapshot(logger, snapshot); err != nil {
					t.Fatalf("UpdateSnapshot failed: %v", err)
				}
				antiAffinityList, err = snapshot.HavePodsWithRequiredNonHostScopedAntiAffinityList()
				if err != nil {
					t.Fatalf("HavePodsWithRequiredNonHostScopedAntiAffinityList failed: %v", err)
				}

				expectedNodeNames := tc.expectedNodesIfFastPathDisabled
				if interPodAffinityHostnameFastPathEnabled {
					expectedNodeNames = tc.expectedNodesIfFastPathEnabled
				}

				gotNodeNames := sets.New[string]()
				for _, nodeInfo := range antiAffinityList {
					gotNodeNames.Insert(nodeInfo.Node().Name)
				}
				if !expectedNodeNames.Equal(gotNodeNames) {
					t.Errorf("Unexpected node list after adding pods (-want +got):\n%s", cmp.Diff(expectedNodeNames, gotNodeNames))
				}

				// Update all pods, leaving the anti-affinity constraints untouched.
				var updatedPods []*v1.Pod
				for _, pod := range tc.pods {
					updatedPod := pod.DeepCopy()
					if updatedPod.Labels == nil {
						updatedPod.Labels = make(map[string]string)
					}
					updatedPod.Labels["foo"] = "bar"
					if err := cache.UpdatePod(logger, pod, updatedPod); err != nil {
						t.Fatalf("UpdatePod failed: %v", err)
					}
					updatedPods = append(updatedPods, updatedPod)
				}

				if err := cache.UpdateSnapshot(logger, snapshot); err != nil {
					t.Fatalf("UpdateSnapshot failed: %v", err)
				}
				antiAffinityList, err = snapshot.HavePodsWithRequiredNonHostScopedAntiAffinityList()
				if err != nil {
					t.Fatalf("HavePodsWithRequiredNonHostScopedAntiAffinityList failed: %v", err)
				}

				gotNodeNames = sets.New[string]()
				for _, nodeInfo := range antiAffinityList {
					gotNodeNames.Insert(nodeInfo.Node().Name)
				}
				if !expectedNodeNames.Equal(gotNodeNames) {
					t.Errorf("Unexpected node list after updating pods (-want +got):\n%s", cmp.Diff(expectedNodeNames, gotNodeNames))
				}

				// Remove all pods
				for _, pod := range updatedPods {
					if err := cache.RemovePod(logger, pod); err != nil {
						t.Fatalf("RemovePod failed: %v", err)
					}
				}

				if err := cache.UpdateSnapshot(logger, snapshot); err != nil {
					t.Fatalf("UpdateSnapshot failed: %v", err)
				}
				antiAffinityList, err = snapshot.HavePodsWithRequiredNonHostScopedAntiAffinityList()
				if err != nil {
					t.Fatalf("HavePodsWithRequiredNonHostScopedAntiAffinityList failed: %v", err)
				}
				if len(antiAffinityList) != 0 {
					t.Errorf("expected 0 nodes after removal, got %d", len(antiAffinityList))
				}
			})
		}
	}
}
