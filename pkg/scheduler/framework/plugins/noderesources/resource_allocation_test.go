/*
Copyright 2023 The Kubernetes Authors.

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

package noderesources

import (
	"math"
	"testing"
	"testing/synctest"

	"github.com/google/go-cmp/cmp"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	v1 "k8s.io/api/core/v1"
	resourceapi "k8s.io/api/resource/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	apiruntime "k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/version"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/client-go/informers"
	"k8s.io/client-go/kubernetes/fake"
	"k8s.io/client-go/tools/cache"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	draapi "k8s.io/dynamic-resource-allocation/api"
	"k8s.io/dynamic-resource-allocation/cel"
	"k8s.io/dynamic-resource-allocation/deviceclass/extendedresourcecache"
	"k8s.io/dynamic-resource-allocation/resourceslice/tracker"
	"k8s.io/dynamic-resource-allocation/structured"
	"k8s.io/ktesting"
	fwk "k8s.io/kube-scheduler/framework"
	"k8s.io/kubernetes/pkg/features"
	"k8s.io/kubernetes/pkg/scheduler/apis/config"
	"k8s.io/kubernetes/pkg/scheduler/framework"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/dynamicresources"
	st "k8s.io/kubernetes/pkg/scheduler/testing"
	"k8s.io/kubernetes/pkg/scheduler/util"
	"k8s.io/kubernetes/pkg/scheduler/util/assumecache"
	"k8s.io/utils/ptr"
)

func TestResourceAllocationScorerCalculateRequests(t *testing.T) {
	const oneMi = 1048576
	tests := []struct {
		name                    string
		pod                     v1.Pod
		useExtraNodeAllocatable bool
		expected                map[v1.ResourceName]int64
	}{
		{
			name: "overhead only",
			pod: v1.Pod{
				Spec: v1.PodSpec{
					Overhead: v1.ResourceList{
						v1.ResourceCPU:    resource.MustParse("1"),
						v1.ResourceMemory: resource.MustParse("1Mi"),
					},
				},
			},
			expected: map[v1.ResourceName]int64{
				v1.ResourceCPU:    1000,
				v1.ResourceMemory: oneMi,
			},
		},
		{
			name: "1x requestless container",
			pod: v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{},
					},
				},
			},
			expected: map[v1.ResourceName]int64{
				v1.ResourceCPU:    util.DefaultMilliCPURequest,
				v1.ResourceMemory: util.DefaultMemoryRequest,
			},
		},
		{
			name: "2x requestless container",
			pod: v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{}, {},
					},
				},
			},
			// should accumulate once per container without a request
			expected: map[v1.ResourceName]int64{
				v1.ResourceCPU:    2 * util.DefaultMilliCPURequest,
				v1.ResourceMemory: 2 * util.DefaultMemoryRequest,
			},
		},
		{
			name: "request container + requestless container",
			pod: v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("1"),
									v1.ResourceMemory: resource.MustParse("1Mi"),
								},
							},
						},
						{},
					},
				},
			},
			expected: map[v1.ResourceName]int64{
				v1.ResourceCPU:    1000 + util.DefaultMilliCPURequest,
				v1.ResourceMemory: oneMi + util.DefaultMemoryRequest,
			},
		},
		{
			name: "container + requestless container + overhead",
			pod: v1.Pod{
				Spec: v1.PodSpec{
					Overhead: v1.ResourceList{
						v1.ResourceCPU:    resource.MustParse("1"),
						v1.ResourceMemory: resource.MustParse("1Mi"),
					},
					Containers: []v1.Container{
						{
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("1"),
									v1.ResourceMemory: resource.MustParse("1Mi"),
								},
							},
						},
						{},
					},
				},
			},
			expected: map[v1.ResourceName]int64{
				v1.ResourceCPU:    2000 + util.DefaultMilliCPURequest,
				v1.ResourceMemory: 2*oneMi + util.DefaultMemoryRequest,
			},
		},
		{
			name: "init container + container + requestless container + overhead",
			pod: v1.Pod{
				Spec: v1.PodSpec{
					Overhead: v1.ResourceList{
						v1.ResourceCPU:    resource.MustParse("1"),
						v1.ResourceMemory: resource.MustParse("1Mi"),
					},
					InitContainers: []v1.Container{
						{
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU: resource.MustParse("3"),
								},
							},
						},
					},
					Containers: []v1.Container{
						{
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("1"),
									v1.ResourceMemory: resource.MustParse("1Mi"),
								},
							},
						},
						{},
					},
				},
			},
			expected: map[v1.ResourceName]int64{
				v1.ResourceCPU:    4000,
				v1.ResourceMemory: 2*oneMi + util.DefaultMemoryRequest,
			},
		},
		{
			name: "requestless init container + small init container + small container ",
			pod: v1.Pod{
				Spec: v1.PodSpec{
					InitContainers: []v1.Container{
						{},
						{
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("1m"),
									v1.ResourceMemory: resource.MustParse("1"),
								},
							},
						},
					},
					Containers: []v1.Container{
						{
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("3m"),
									v1.ResourceMemory: resource.MustParse("3"),
								},
							},
						},
					},
				},
			},
			expected: map[v1.ResourceName]int64{
				v1.ResourceCPU:    util.DefaultMilliCPURequest,
				v1.ResourceMemory: util.DefaultMemoryRequest,
			},
		},
		{
			name: "requestless init container + small init container + small container + requestless container ",
			pod: v1.Pod{
				Spec: v1.PodSpec{
					InitContainers: []v1.Container{
						{},
						{
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("1m"),
									v1.ResourceMemory: resource.MustParse("1"),
								},
							},
						},
					},
					Containers: []v1.Container{
						{
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("3m"),
									v1.ResourceMemory: resource.MustParse("3"),
								},
							},
						},
						{},
					},
				},
			},
			expected: map[v1.ResourceName]int64{
				v1.ResourceCPU:    3 + util.DefaultMilliCPURequest,
				v1.ResourceMemory: 3 + util.DefaultMemoryRequest,
			},
		},
		{
			name:                    "extra node allocatable resources included when useExtraNodeAllocatable is true",
			useExtraNodeAllocatable: true,
			pod: v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: resource.MustParse("1Mi"),
								},
							},
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: makeExtraNodeAllocatableResources("50m"),
				},
			},
			expected: map[v1.ResourceName]int64{
				v1.ResourceCPU:    150,
				v1.ResourceMemory: oneMi,
			},
		},
		{
			name:                    "extra node allocatable resources ignored when useExtraNodeAllocatable is false",
			useExtraNodeAllocatable: false,
			pod: v1.Pod{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("100m"),
									v1.ResourceMemory: resource.MustParse("1Mi"),
								},
							},
						},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: makeExtraNodeAllocatableResources("50m"),
				},
			},
			expected: map[v1.ResourceName]int64{
				v1.ResourceCPU:    100,
				v1.ResourceMemory: oneMi,
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var scorer resourceAllocationScorer
			for n, exp := range tc.expected {
				got := scorer.calculatePodResourceRequest(&tc.pod, n, tc.useExtraNodeAllocatable)
				if got != exp {
					t.Errorf("expected %s = %d, got %d", n, exp, got)
				}
			}
		})
	}
}

func TestCalculateResourceAllocatableRequest(t *testing.T) {
	testCalculateResourceAllocatableRequest(ktesting.Init(t))
}
func testCalculateResourceAllocatableRequest(tCtx ktesting.TContext) {
	// Initialize test variables
	nodeName := "resource-node"
	driverName := "test-driver"
	testClaim := "test-claim"
	explicitExtendedResource := v1.ResourceName(extendedResourceName)
	implicitExtendedResource := v1.ResourceName(resourceapi.ResourceDeviceClassPrefix + deviceClassName)
	celCache := cel.NewCache(10, cel.Features{EnableConsumableCapacity: true})
	draFeatures := structured.Features{
		AdminAccess:            true,
		PrioritizedList:        true,
		PartitionableDevices:   true,
		DeviceTaints:           true,
		DeviceBindingAndStatus: true,
		ConsumableCapacity:     true,
	}

	// Define test cases
	tests := map[string]struct {
		enableDRAExtendedResource bool
		node                      *v1.Node
		extendedResource          v1.ResourceName
		draObjects                []apiruntime.Object
		expectedAllocatable       int64
		expectedAllocated         int64
	}{
		"device-plugin-resource-feature-disabled": {
			enableDRAExtendedResource: false,
			node:                      st.MakeNode().Name(nodeName).Capacity(map[v1.ResourceName]string{explicitExtendedResource: "4"}).Obj(),
			extendedResource:          explicitExtendedResource,
			expectedAllocatable:       4,
			expectedAllocated:         0,
		},
		"device-plugin-resource-feature-enabled": {
			enableDRAExtendedResource: true,
			node:                      st.MakeNode().Name(nodeName).Capacity(map[v1.ResourceName]string{explicitExtendedResource: "4"}).Obj(),
			extendedResource:          explicitExtendedResource,
			expectedAllocatable:       4,
			expectedAllocated:         0,
		},
		"DRA-backed-resource-explicit": {
			enableDRAExtendedResource: true,
			node:                      st.MakeNode().Name(nodeName).Obj(),
			extendedResource:          explicitExtendedResource,
			draObjects: []apiruntime.Object{
				deviceClassWithExtendResourceName,
				st.MakeResourceSlice(nodeName, driverName).Device("device-1").Obj(),
			},
			expectedAllocatable: 1, // 1 device `device-1`
			expectedAllocated:   0,
		},
		"DRA-backed-resource-implicit": {
			enableDRAExtendedResource: true,
			node:                      st.MakeNode().Name(nodeName).Obj(),
			extendedResource:          implicitExtendedResource,
			draObjects: []apiruntime.Object{
				&resourceapi.DeviceClass{
					ObjectMeta: metav1.ObjectMeta{
						Name: deviceClassName,
					},
				},
				st.MakeResourceSlice(nodeName, driverName).Device("device-1").Obj(),
			},
			expectedAllocatable: 1, // 1 device `device-1`
			expectedAllocated:   0,
		},
		"DRA-backed-resource-no-slices": {
			enableDRAExtendedResource: true,
			node:                      st.MakeNode().Name(nodeName).Obj(),
			extendedResource:          explicitExtendedResource,
			draObjects: []apiruntime.Object{
				deviceClassWithExtendResourceName,
			},
			expectedAllocatable: 0,
			expectedAllocated:   0,
		},
		"DRA-backed-resource-with-allocated-device": {
			enableDRAExtendedResource: true,
			node:                      st.MakeNode().Name(nodeName).Obj(),
			extendedResource:          explicitExtendedResource,
			draObjects: []apiruntime.Object{
				deviceClassWithExtendResourceName,
				st.MakeResourceSlice(nodeName, driverName).Devices("device-1", "device-2").Obj(),
				// Create a resource claim that fully allocates device-1
				st.MakeResourceClaim().
					Name(testClaim).
					Request(deviceClassName).
					Allocation(&resourceapi.AllocationResult{
						Devices: resourceapi.DeviceAllocationResult{
							Results: []resourceapi.DeviceRequestAllocationResult{
								{
									Request: "req-1",
									Driver:  driverName,
									Pool:    nodeName,
									Device:  "device-1",
								},
							},
						},
					}).
					Obj(),
			},
			expectedAllocatable: 2, // 2 allocatable devices `device-1`, `device-2`
			expectedAllocated:   1, // 1 allocated by `testClaim`
		},
		"DRA-backed-resource-with-shared-device-allocation": {
			enableDRAExtendedResource: true,
			node:                      st.MakeNode().Name(nodeName).Obj(),
			extendedResource:          explicitExtendedResource,
			draObjects: []apiruntime.Object{
				deviceClassWithExtendResourceName,
				st.MakeResourceSlice(nodeName, driverName).Devices("device-1", "device-2").Obj(),
				// Create a resource claim with shared device allocation (consumable capacity)
				st.MakeResourceClaim().
					Name(testClaim).
					Request(deviceClassName).
					Allocation(&resourceapi.AllocationResult{
						Devices: resourceapi.DeviceAllocationResult{
							Results: []resourceapi.DeviceRequestAllocationResult{
								{
									Request: "req-1",
									Driver:  driverName,
									Pool:    nodeName,
									Device:  "device-1",
									ShareID: ptr.To(types.UID("share-123")), // Shared device allocation
								},
							},
						},
					}).
					Obj(),
			},
			expectedAllocatable: 2, // 2 allocatable devices `device-1`, `device-2`
			expectedAllocated:   1, // 1 allocated (shared) by `testClaim`
		},
		"DRA-backed-resource-multiple-devices-mixed-allocation": {
			enableDRAExtendedResource: true,
			node:                      st.MakeNode().Name(nodeName).Obj(),
			extendedResource:          explicitExtendedResource,
			draObjects: []apiruntime.Object{
				deviceClassWithExtendResourceName,
				st.MakeResourceSlice(nodeName, driverName).Devices("device-1", "device-2", "device-3").Obj(),
				// Mix of fully allocated and shared device allocations
				st.MakeResourceClaim().
					Name("test-claim-1").
					Request(deviceClassName).
					Allocation(&resourceapi.AllocationResult{
						Devices: resourceapi.DeviceAllocationResult{
							Results: []resourceapi.DeviceRequestAllocationResult{
								{
									Request: "req-1",
									Driver:  driverName,
									Pool:    nodeName,
									Device:  "device-1",
									// No ShareID = fully allocated device
								},
							},
						},
					}).
					Obj(),
				st.MakeResourceClaim().
					Name("test-claim-2").
					Request(deviceClassName).
					Allocation(&resourceapi.AllocationResult{
						Devices: resourceapi.DeviceAllocationResult{
							Results: []resourceapi.DeviceRequestAllocationResult{
								{
									Request: "req-1",
									Driver:  driverName,
									Pool:    nodeName,
									Device:  "device-2",
									ShareID: ptr.To(types.UID("share-456")), // Shared device allocation
								},
							},
						},
					}).
					Obj(),
				// device-3 remains unallocated
			},
			expectedAllocatable: 3, // 3 allocatable devices `device-1`, `device-2`, `device-3`
			expectedAllocated:   2, // 2 allocated (1 full `test-claim-1` + 1 shared `test-claim-2`)
		},
		"DRA-backed-resource-with-per-device-node-selection": {
			enableDRAExtendedResource: true,
			node:                      st.MakeNode().Name(nodeName).Label("zone", "us-east-1a").Obj(),
			extendedResource:          explicitExtendedResource,
			draObjects: []apiruntime.Object{
				&resourceapi.DeviceClass{
					ObjectMeta: metav1.ObjectMeta{
						Name: deviceClassName,
					},
					Spec: resourceapi.DeviceClassSpec{
						ExtendedResourceName: &extendedResourceName,
						Selectors: []resourceapi.DeviceSelector{
							{
								CEL: &resourceapi.CELDeviceSelector{
									// Realistic GPU selection: match test driver with at least 8GB memory and SOME- model
									Expression: `device.driver == "test-driver" && device.capacity["test-driver"].memory.compareTo(quantity("8Gi")) >= 0 && device.attributes["test-driver"].model.startsWith("SOME-")`,
								},
							},
						},
					},
				},
				// Create a custom resource slice with per-device node selection
				&resourceapi.ResourceSlice{
					ObjectMeta: metav1.ObjectMeta{Name: "per-device-slice"},
					Spec: resourceapi.ResourceSliceSpec{
						Driver:                 driverName, // Match the CEL expression driver
						Pool:                   resourceapi.ResourcePool{Name: "per-device-pool", ResourceSliceCount: 1},
						PerDeviceNodeSelection: ptr.To(true), // Enable per-device node selection
						// Note: No NodeName, AllNodes, or NodeSelector at slice level when PerDeviceNodeSelection is true
						Devices: []resourceapi.Device{
							{
								Name:     "device-1",
								NodeName: ptr.To(nodeName), // This device matches the test node
								Attributes: map[resourceapi.QualifiedName]resourceapi.DeviceAttribute{
									"model": {StringValue: ptr.To("SOME-XYZ")},
								},
								Capacity: map[resourceapi.QualifiedName]resourceapi.DeviceCapacity{
									"memory": {Value: resource.MustParse("16Gi")}, // 16GB GPU - matches CEL (>= 8GB)
								},
							},
							{
								Name:     "device-2",
								NodeName: ptr.To("other-node"), // This device matches a different node
								Attributes: map[resourceapi.QualifiedName]resourceapi.DeviceAttribute{
									"model": {StringValue: ptr.To("SOME-ZYX")},
								},
								Capacity: map[resourceapi.QualifiedName]resourceapi.DeviceCapacity{
									"memory": {Value: resource.MustParse("12Gi")}, // 12GB GPU - matches CEL (>= 8GB)
								},
							},
							{
								Name: "device-3",
								// Use a node selector to ensure nodeMatches is exercised for this device
								NodeSelector: &v1.NodeSelector{
									NodeSelectorTerms: []v1.NodeSelectorTerm{
										{
											MatchExpressions: []v1.NodeSelectorRequirement{
												{
													Key:      "zone",
													Operator: v1.NodeSelectorOpIn,
													Values:   []string{"us-east-1a"},
												},
											},
										},
									},
								},
								Attributes: map[resourceapi.QualifiedName]resourceapi.DeviceAttribute{
									"model": {StringValue: ptr.To("SOME-XZY")},
								},
								Capacity: map[resourceapi.QualifiedName]resourceapi.DeviceCapacity{
									"memory": {Value: resource.MustParse("24Gi")}, // 24GB GPU - matches CEL (>= 8GiB)
								},
							},
						},
					},
				},
				// Create a resource claim that allocates gpu-1
				st.MakeResourceClaim().
					Name("test-claim").
					Request(deviceClassName).
					Allocation(&resourceapi.AllocationResult{
						Devices: resourceapi.DeviceAllocationResult{
							Results: []resourceapi.DeviceRequestAllocationResult{
								{
									Request: "req-1",
									Driver:  driverName,
									Pool:    "per-device-pool",
									Device:  "device-1",
								},
							},
						},
					}).
					Obj(),
			},
			expectedAllocatable: 2, // device-1 matches the test node and device-3 matches via its selector
			expectedAllocated:   1, // 1 allocated (device-1)
		},
	}

	for name, tc := range tests {
		tCtx.SyncTest(name, func(tCtx ktesting.TContext) {
			// Setup environment, create required objects
			if !tc.enableDRAExtendedResource {
				featuregatetesting.SetFeatureGateEmulationVersionDuringTest(tCtx, utilfeature.DefaultFeatureGate, version.MustParse("1.36"))
			}
			featuregatetesting.SetFeatureGateDuringTest(tCtx, utilfeature.DefaultFeatureGate, features.DRAExtendedResource, tc.enableDRAExtendedResource)

			draManager := newTestDRAManager(tCtx, tc.draObjects...)

			nodeInfo := framework.NewNodeInfo()
			nodeInfo.SetNode(tc.node)

			scorer := &resourceAllocationScorer{
				enableDRAExtendedResource: tc.enableDRAExtendedResource,
				draManager:                draManager,
				draFeatures:               draFeatures,
				DRACaches: DRACaches{
					celCache: celCache,
				},
			}

			var draPreScoreState *draPreScoreState
			if tc.enableDRAExtendedResource {
				var status *fwk.Status
				draPreScoreState, status = getDRAPreScoredParams(draManager, []config.ResourceSpec{{Name: string(tc.extendedResource)}})
				if status != nil {
					tCtx.Fatalf("getting DRA pre-scored params failed: %v", status)
				}
			}

			// Test calculateResourceAllocatableRequest API
			allocatable, allocated := scorer.calculateResourceAllocatableRequest(tCtx, nodeInfo, tc.extendedResource, draPreScoreState)
			if !cmp.Equal(allocatable, tc.expectedAllocatable) {
				tCtx.Errorf("Expected allocatable=%v, but got %v", tc.expectedAllocatable, allocatable)
			}
			if !cmp.Equal(allocated, tc.expectedAllocated) {
				tCtx.Errorf("Expected allocated=%v, but got %v", tc.expectedAllocated, allocated)
			}
		})
	}
}

// newTestDRAManager creates a DefaultDRAManager for testing purposes.
// Only usable in a syntest bubble.
func newTestDRAManager(tCtx ktesting.TContext, objects ...apiruntime.Object) *dynamicresources.DefaultDRAManager {
	tCtx = tCtx.WithCancel()
	client := fake.NewClientset(objects...)
	informerFactory := informers.NewSharedInformerFactory(client, 0)
	sliceInformer := draapi.NewInformerForResourceSlice(informerFactory)
	resourceSliceTrackerOpts := tracker.Options{
		SliceLister:   draapi.NewResourceSliceLister(sliceInformer.GetIndexer()),
		SliceInformer: sliceInformer,
		KubeClient:    client,
	}
	resourceSliceTracker, err := tracker.StartTracker(tCtx, resourceSliceTrackerOpts)
	tCtx.ExpectNoError(err, "couldn't start resource slice tracker")
	logger := tCtx.Logger()
	draManager := dynamicresources.NewDRAManager(
		tCtx,
		assumecache.NewAssumeCache(
			logger,
			informerFactory.Resource().V1().ResourceClaims().Informer(),
			"resource claim",
			"",
			nil),
		resourceSliceTracker,
		informerFactory)

	handlerOptions := cache.HandlerOptions{Logger: &logger}
	cache := draManager.DeviceClassResolver().(*extendedresourcecache.ExtendedResourceCache)
	handle, err := informerFactory.Resource().V1().DeviceClasses().Informer().AddEventHandlerWithOptions(cache, handlerOptions)
	tCtx.ExpectNoError(err, "add device class informer event handler")
	tCtx.Cleanup(func() {
		_ = informerFactory.Resource().V1().DeviceClasses().Informer().RemoveEventHandler(handle)
	})

	informerFactory.StartWithContext(tCtx)
	tCtx.Cleanup(func() {
		// Now we can wait for all goroutines to stop.
		informerFactory.Shutdown()
	})
	informerFactory.WaitForCacheSyncWithContext(tCtx)

	// Wait for full initialization of manager, including
	// processing of all informer events.
	tCtx.Wait()

	return draManager
}

func deviceClassWithSelector(expression string) *resourceapi.DeviceClass {
	class := deviceClassWithExtendResourceName.DeepCopy()
	class.Spec.Selectors = []resourceapi.DeviceSelector{{CEL: &resourceapi.CELDeviceSelector{Expression: expression}}}
	return class
}

func newMatchTestSlice(t testing.TB, uid types.UID, generation int64, enabled bool) *draapi.ResourceSlice {
	t.Helper()
	slice := st.MakeResourceSlice("node", "test-driver").Device("gpu", map[resourceapi.QualifiedName]resourceapi.DeviceAttribute{
		"enabled": {BoolValue: &enabled},
	}).Obj()
	slice.UID, slice.Generation = uid, generation
	internal := &draapi.ResourceSlice{}
	require.NoError(t, draapi.Convert_v1_ResourceSlice_To_api_ResourceSlice(slice, internal, nil))
	return internal
}

func TestDeviceMatchCaching(t *testing.T) {
	scorer := &resourceAllocationScorer{DRACaches: DRACaches{celCache: cel.NewCache(10, cel.Features{})}}
	class := deviceClassWithSelector(`device.attributes["test-driver"].enabled`)
	check := func(slice *draapi.ResourceSlice, want bool) {
		t.Helper()
		got, err := scorer.deviceMatchesClass(t.Context(), slice, slice.Spec.Devices[0], class)
		require.NoError(t, err)
		assert.Equal(t, want, got, "UID %q generation %d", slice.UID, slice.Generation)
	}

	old := newMatchTestSlice(t, "slice", 1, true)
	updated := newMatchTestSlice(t, "slice", 2, false)
	check(old, true)
	check(updated, false)
	current, ok := scorer.deviceMatchCache.Load(updated.UID)
	require.True(t, ok)

	// A late score or update notification must not evict the newer generation.
	check(old, true)
	scorer.invalidateDeviceMatchCache(old)
	retained, _ := scorer.deviceMatchCache.Load(updated.UID)
	assert.Same(t, current, retained)
	check(newMatchTestSlice(t, "replacement", 2, true), true)
}

func TestDeviceMatchCacheEvents(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		slice := &resourceapi.ResourceSlice{ObjectMeta: metav1.ObjectMeta{Name: "slice", UID: "uid", Generation: 1}}
		client := fake.NewClientset(slice)
		factory := informers.NewSharedInformerFactory(client, 0)
		t.Cleanup(factory.Shutdown)
		ctx := t.Context()
		informer := draapi.NewInformerForResourceSlice(factory)
		c := &DRACaches{}
		require.NoError(t, c.watchResourceSlices(ctx, informer))
		factory.StartWithContext(ctx)
		require.True(t, cache.WaitForCacheSync(ctx.Done(), informer.HasSynced))

		cached := func() bool {
			_, ok := c.deviceMatchCache.Load(slice.UID)
			return ok
		}
		slices := client.ResourceV1().ResourceSlices()
		c.matchResultsForSlice(&draapi.ResourceSlice{ObjectMeta: slice.ObjectMeta})
		require.True(t, cached())
		slice.Generation++
		updated, err := slices.Update(ctx, slice, metav1.UpdateOptions{})
		require.NoError(t, err)
		synctest.Wait()
		assert.False(t, cached(), "update should invalidate the old generation")

		snapshot := &draapi.ResourceSlice{ObjectMeta: updated.ObjectMeta}
		c.matchResultsForSlice(snapshot)
		require.True(t, cached())
		require.NoError(t, slices.Delete(ctx, slice.Name, metav1.DeleteOptions{}))
		synctest.Wait()
		assert.False(t, cached(), "delete should invalidate the slice")

		c.matchResultsForSlice(snapshot)
		assert.False(t, cached(), "late publication should not resurrect a deleted slice")
	})
}

func TestDeviceMatchCacheObjectlessDelete(t *testing.T) {
	store := cache.NewStore(cache.MetaNamespaceKeyFunc)
	c := &DRACaches{resourceSliceStore: store}
	old := &draapi.ResourceSlice{ObjectMeta: metav1.ObjectMeta{Name: "slice", UID: "old"}}
	require.NoError(t, store.Add(old))
	previous := c.matchResultsForSlice(old)

	// A name-only delete can arrive after the replacement is already cached.
	replacement := old.DeepCopy()
	replacement.UID = "new"
	require.NoError(t, store.Update(replacement))
	assert.Same(t, previous, c.matchResultsForSlice(old))
	current := c.matchResultsForSlice(replacement)
	c.invalidateDeviceMatchCacheByName(old.Name)
	_, found := c.deviceMatchCache.Load(old.UID)
	assert.False(t, found)
	retained, _ := c.deviceMatchCache.Load(replacement.UID)
	assert.Same(t, current, retained)
}

func BenchmarkDeviceMatchCaching(b *testing.B) {
	class := deviceClassWithSelector(`device.attributes["test-driver"].enabled`)
	for name, uid := range map[string]types.UID{"WithoutCache": "", "WithCache": "slice"} {
		b.Run(name, func(b *testing.B) {
			scorer := &resourceAllocationScorer{DRACaches: DRACaches{celCache: cel.NewCache(10, cel.Features{})}}
			slice := newMatchTestSlice(b, uid, 1, true)
			for b.Loop() {
				if _, err := scorer.deviceMatchesClass(b.Context(), slice, slice.Spec.Devices[0], class); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestNodeMatches(t *testing.T) {
	scorer := &resourceAllocationScorer{}

	// Create test node
	testNode := &v1.Node{
		ObjectMeta: metav1.ObjectMeta{
			Name: "test-node-1",
			Labels: map[string]string{
				"zone":          "us-east-1a",
				"instance.type": "gpu-xlarge",
			},
		},
	}

	// Test cases for different NodeMatches scenarios
	testCases := []struct {
		name            string
		nodeNameToMatch string
		allNodesMatch   bool
		nodeSelector    *v1.NodeSelector
		expectedMatch   bool
	}{
		{
			name:            "exact node name match",
			nodeNameToMatch: "test-node-1",
			allNodesMatch:   false,
			nodeSelector:    nil,
			expectedMatch:   true,
		},
		{
			name:            "node name mismatch",
			nodeNameToMatch: "different-node",
			allNodesMatch:   false,
			nodeSelector:    nil,
			expectedMatch:   false,
		},
		{
			name:            "all nodes match",
			nodeNameToMatch: "",
			allNodesMatch:   true,
			nodeSelector:    nil,
			expectedMatch:   true,
		},
		{
			name:            "node selector match",
			nodeNameToMatch: "",
			allNodesMatch:   false,
			nodeSelector: &v1.NodeSelector{
				NodeSelectorTerms: []v1.NodeSelectorTerm{
					{
						MatchExpressions: []v1.NodeSelectorRequirement{
							{
								Key:      "zone",
								Operator: v1.NodeSelectorOpIn,
								Values:   []string{"us-east-1a", "us-east-1b"},
							},
						},
					},
				},
			},
			expectedMatch: true,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := scorer.nodeMatches(testNode, tc.nodeNameToMatch, tc.allNodesMatch, tc.nodeSelector)
			require.NoError(t, err)
			assert.Equal(t, tc.expectedMatch, got)
		})
	}
}

func TestNodeMatchesAfterLabelChange(t *testing.T) {
	scorer := &resourceAllocationScorer{}
	node := st.MakeNode().Name("cache-node").Label("zone", "us-east-1a").Obj()
	selector := &v1.NodeSelector{
		NodeSelectorTerms: []v1.NodeSelectorTerm{
			{
				MatchExpressions: []v1.NodeSelectorRequirement{
					{
						Key:      "zone",
						Operator: v1.NodeSelectorOpIn,
						Values:   []string{"us-east-1a"},
					},
				},
			},
		},
	}

	firstMatch, err := scorer.nodeMatches(node, "", false, selector)
	if err != nil {
		t.Fatalf("unexpected error while evaluating selector: %v", err)
	}
	if !firstMatch {
		t.Fatalf("expected nodeMatches to return true for the selector")
	}

	node.Labels["zone"] = "us-east-1b"
	secondMatch, err := scorer.nodeMatches(node, "", false, selector)
	if err != nil || secondMatch {
		t.Fatalf("after label change: match = %t, err = %v, want false", secondMatch, err)
	}
}

func BenchmarkNodeMatches(b *testing.B) {
	// Create test node
	testNode := &v1.Node{
		ObjectMeta: metav1.ObjectMeta{
			Name: "test-node-1",
			Labels: map[string]string{
				"zone":          "us-east-1a",
				"instance.type": "gpu-xlarge",
			},
		},
	}

	// Create a complex NodeSelector to make the test meaningful
	nodeSelector := &v1.NodeSelector{
		NodeSelectorTerms: []v1.NodeSelectorTerm{
			{
				MatchExpressions: []v1.NodeSelectorRequirement{
					{
						Key:      "zone",
						Operator: v1.NodeSelectorOpIn,
						Values:   []string{"us-east-1a", "us-east-1b", "us-west-2a"},
					},
					{
						Key:      "instance.type",
						Operator: v1.NodeSelectorOpExists,
					},
				},
			},
		},
	}

	scorer := &resourceAllocationScorer{}
	for b.Loop() {
		if _, err := scorer.nodeMatches(testNode, "", false, nodeSelector); err != nil {
			b.Fatal(err)
		}
	}
}

func TestCalculateNodeAllocatableRequestSaturatesRequested(t *testing.T) {
	// Adding the scored pod to a node total already at MaxInt64 must not wrap it
	// negative, which would read as free capacity.
	tCtx := ktesting.Init(t)

	node := st.MakeNode().Name("saturated-node").Capacity(map[v1.ResourceName]string{
		v1.ResourceCPU:    "8",
		v1.ResourceMemory: "16Gi",
	}).Obj()

	// Both requests project to MaxInt64, so the node totals saturate.
	hugePod := st.MakePod().Name("huge").Namespace("ns").UID("huge").
		Req(map[v1.ResourceName]string{
			v1.ResourceCPU:    "9223372036854775807",
			v1.ResourceMemory: "9223372036854775807",
		}).Obj()

	nodeInfo := framework.NewNodeInfo(hugePod)
	nodeInfo.SetNode(node)

	if got := nodeInfo.GetNonZeroRequested().GetMilliCPU(); got != math.MaxInt64 {
		t.Fatalf("precondition: node requested milliCPU = %d, want MaxInt64 (NodeInfo did not saturate)", got)
	}
	if got := nodeInfo.GetNonZeroRequested().GetMemory(); got != math.MaxInt64 {
		t.Fatalf("precondition: node requested memory = %d, want MaxInt64 (NodeInfo did not saturate)", got)
	}

	scorer := &resourceAllocationScorer{
		resources: []config.ResourceSpec{
			{Name: string(v1.ResourceCPU)},
			{Name: string(v1.ResourceMemory)},
		},
	}

	requested, allocated, _ := scorer.calculateNodeAllocatableRequest(tCtx, nodeInfo, []int64{1, 1}, nil)

	for i, name := range []v1.ResourceName{v1.ResourceCPU, v1.ResourceMemory} {
		if allocated[i] != math.MaxInt64 {
			t.Errorf("%s: allocated = %d, want MaxInt64", name, allocated[i])
		}
		if requested[i] != math.MaxInt64 {
			t.Errorf("%s: requested = %d, want MaxInt64; a wrap to a negative reads as spare capacity", name, requested[i])
		}
	}
}
