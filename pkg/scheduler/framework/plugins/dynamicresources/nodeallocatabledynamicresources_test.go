/*
Copyright 2025 The Kubernetes Authors.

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

package dynamicresources

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	v1 "k8s.io/api/core/v1"
	resourceapi "k8s.io/api/resource/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/client-go/kubernetes/fake"
	clienttesting "k8s.io/client-go/testing"
	"k8s.io/component-helpers/nodedeclaredfeatures/features/dranodeallocatableresources"
	draapi "k8s.io/dynamic-resource-allocation/api"
	"k8s.io/dynamic-resource-allocation/cel"
	"k8s.io/dynamic-resource-allocation/structured"
	"k8s.io/klog/v2"
	"k8s.io/kubernetes/pkg/scheduler/framework"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/feature"
	"k8s.io/utils/ptr"

	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/runtime/schema"
	fwk "k8s.io/kube-scheduler/framework"
	st "k8s.io/kubernetes/pkg/scheduler/testing"
)

var (
	hugePages2Mi = v1.ResourceName(v1.ResourceHugePagesPrefix + "2Mi")
	hugePages1Gi = v1.ResourceName(v1.ResourceHugePagesPrefix + "1Gi")
)

// mockDRAManager is a mock implementation of fwk.SharedDRAManager.
type mockDRAManager struct {
	fwk.SharedDRAManager
	claims         []*resourceapi.ResourceClaim
	resourceSlices []*draapi.ResourceSlice
	deviceClasses  []*resourceapi.DeviceClass
}

func apiSlices(in ...*resourceapi.ResourceSlice) []*draapi.ResourceSlice {
	out := make([]*draapi.ResourceSlice, len(in))
	for i := range in {
		var slice draapi.ResourceSlice
		if err := draapi.Convert_v1_ResourceSlice_To_api_ResourceSlice(in[i], &slice, nil); err != nil {
			panic(fmt.Sprintf("convert slice: %v", err))
		}
		out[i] = &slice
	}
	return out
}

func (m *mockDRAManager) ResourceClaims() fwk.ResourceClaimTracker {
	return m
}

func (m *mockDRAManager) Get(namespace, name string) (*resourceapi.ResourceClaim, error) {
	for _, claim := range m.claims {
		if claim.Namespace == namespace && claim.Name == name {
			return claim, nil
		}
	}
	return nil, fmt.Errorf("claim %s/%s not found", namespace, name)
}

func (m *mockDRAManager) AssumeClaimAfterAPICall(claim *resourceapi.ResourceClaim) error {
	return nil
}

func (m *mockDRAManager) AssumedClaimRestore(namespace, name string) {}

func (m *mockDRAManager) GetPendingAllocation(uid types.UID) *resourceapi.AllocationResult {
	return nil
}

func (m *mockDRAManager) SignalClaimPendingAllocation(uid types.UID, claim *resourceapi.ResourceClaim) error {
	return nil
}

func (m *mockDRAManager) MaybeRemoveClaimPendingAllocation(_ types.UID, _ bool) (deleted bool) {
	return false
}

func (m *mockDRAManager) List() ([]*resourceapi.ResourceClaim, error) {
	return nil, nil
}

func (m *mockDRAManager) GatherAllocatedState() (*structured.AllocatedState, error) {
	return nil, nil
}

func (m *mockDRAManager) ListAllAllocatedDevices() (sets.Set[structured.DeviceID], error) {
	return sets.New[structured.DeviceID](), nil
}

func (m *mockDRAManager) DeviceClasses() fwk.DeviceClassLister {
	return mockDeviceClassLister{classes: m.deviceClasses}
}

type mockDeviceClassLister struct {
	classes []*resourceapi.DeviceClass
}

func (l mockDeviceClassLister) Get(className string) (*resourceapi.DeviceClass, error) {
	for _, class := range l.classes {
		if class.Name == className {
			return class, nil
		}
	}
	return nil, apierrors.NewNotFound(schema.GroupResource{Group: resourceapi.GroupName, Resource: "deviceclasses"}, className)
}

func (l mockDeviceClassLister) List() ([]*resourceapi.DeviceClass, error) {
	return l.classes, nil
}

func (m *mockDRAManager) ResourceSlices() fwk.ResourceSliceLister {
	return m
}

func (m *mockDRAManager) ListWithDeviceTaintRules() ([]*draapi.ResourceSlice, error) {
	return m.resourceSlices, nil
}

func TestValidateNodeAllocatableDRAClaimSharing(t *testing.T) {
	claimName := "node-allocatable-claim"
	claimNameSpace := "test-ns"

	mappedMultiplier := resource.MustParse("1")
	cpuDevice := resourceapi.Device{
		Name: "cpu0",
		NodeAllocatableResources: map[v1.ResourceName]resourceapi.NodeAllocatableResource{
			v1.ResourceCPU: {
				Mapping: &resourceapi.NodeAllocatableMapping{
					DeviceMultiplier: &mappedMultiplier,
				},
			},
		},
	}

	gpuOverheadDevice := resourceapi.Device{
		Name: "gpu0",
		NodeAllocatableResources: map[v1.ResourceName]resourceapi.NodeAllocatableResource{
			v1.ResourceMemory: {
				Overhead: &resourceapi.NodeAllocatableOverhead{
					PerContainer: resource.NewQuantity(100, resource.DecimalSI),
				},
			},
		},
	}

	sliceMapped := &resourceapi.ResourceSlice{
		Spec: resourceapi.ResourceSliceSpec{
			Pool: resourceapi.ResourcePool{
				Name: "pool-1",
			},
			Devices: []resourceapi.Device{cpuDevice},
		},
	}

	sliceOverhead := &resourceapi.ResourceSlice{
		Spec: resourceapi.ResourceSliceSpec{
			Pool: resourceapi.ResourcePool{
				Name: "pool-2",
			},
			Devices: []resourceapi.Device{gpuOverheadDevice},
		},
	}

	claimMapped := &resourceapi.ResourceClaim{
		ObjectMeta: metav1.ObjectMeta{
			Name:      claimName,
			Namespace: claimNameSpace,
			UID:       "claim-uid",
		},
		Status: resourceapi.ResourceClaimStatus{
			Allocation: &resourceapi.AllocationResult{
				Devices: resourceapi.DeviceAllocationResult{
					Results: []resourceapi.DeviceRequestAllocationResult{
						{
							Pool:   "pool-1",
							Device: "cpu0",
						},
					},
				},
			},
		},
	}

	claimOverhead := &resourceapi.ResourceClaim{
		ObjectMeta: metav1.ObjectMeta{
			Name:      claimName,
			Namespace: claimNameSpace,
			UID:       "claim-uid",
		},
		Status: resourceapi.ResourceClaimStatus{
			Allocation: &resourceapi.AllocationResult{
				Devices: resourceapi.DeviceAllocationResult{
					Results: []resourceapi.DeviceRequestAllocationResult{
						{
							Pool:   "pool-2",
							Device: "gpu0",
						},
					},
				},
			},
		},
	}

	combinedMappingAndOverheadDevice := resourceapi.Device{
		Name: "combined",
		NodeAllocatableResources: map[v1.ResourceName]resourceapi.NodeAllocatableResource{
			v1.ResourceCPU: {
				Mapping: &resourceapi.NodeAllocatableMapping{
					DeviceMultiplier: &mappedMultiplier,
				},
				Overhead: &resourceapi.NodeAllocatableOverhead{
					PerContainer: resource.NewQuantity(100, resource.DecimalSI),
				},
			},
		},
	}

	sliceCombinedOverheadAndMapped := &resourceapi.ResourceSlice{
		Spec: resourceapi.ResourceSliceSpec{
			Pool: resourceapi.ResourcePool{
				Name: "pool-combined",
			},
			Devices: []resourceapi.Device{combinedMappingAndOverheadDevice},
		},
	}

	claimCombinedOverheadAndMappedDevice := &resourceapi.ResourceClaim{
		ObjectMeta: metav1.ObjectMeta{
			Name:      claimName,
			Namespace: claimNameSpace,
			UID:       "claim-uid",
		},
		Status: resourceapi.ResourceClaimStatus{
			Allocation: &resourceapi.AllocationResult{
				Devices: resourceapi.DeviceAllocationResult{
					Results: []resourceapi.DeviceRequestAllocationResult{
						{
							Pool:   "pool-combined",
							Device: "combined",
						},
					},
				},
			},
		},
	}

	claimMappedReserved := claimMapped.DeepCopy()
	claimMappedReserved.Status.ReservedFor = []resourceapi.ResourceClaimConsumerReference{
		{UID: "other-pod-uid"},
	}

	claimCombinedReserved := claimCombinedOverheadAndMappedDevice.DeepCopy()
	claimCombinedReserved.Status.ReservedFor = []resourceapi.ResourceClaimConsumerReference{
		{UID: "other-pod-uid"},
	}

	tests := []struct {
		name          string
		pod           *v1.Pod
		claim         *resourceapi.ResourceClaim
		nodeInfo      *framework.NodeInfo
		draManager    fwk.SharedDRAManager
		podGroupState *podGroupStateData
		features      feature.Features
		wantStatus    *fwk.Status
	}{
		{
			name:  "empty claim",
			pod:   st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("test-uid").Obj(),
			claim: nil,
			nodeInfo: func() *framework.NodeInfo {
				return framework.NewNodeInfo()
			}(),
			draManager: &mockDRAManager{},
			wantStatus: fwk.NewStatus(fwk.Success),
		},
		{
			name: "claim not allocated yet",
			pod:  st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("pod-uid").Obj(),
			claim: &resourceapi.ResourceClaim{
				ObjectMeta: metav1.ObjectMeta{
					Name:      claimName,
					Namespace: claimNameSpace,
				},
			},
			nodeInfo: func() *framework.NodeInfo {
				return framework.NewNodeInfo()
			}(),
			draManager: &mockDRAManager{},
			wantStatus: fwk.NewStatus(fwk.Success),
		},
		{
			name:  "mapped claim, not shared (no other pods on node)",
			pod:   st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("pod-uid").Obj(),
			claim: claimMapped,
			nodeInfo: func() *framework.NodeInfo {
				return framework.NewNodeInfo()
			}(),
			draManager: &mockDRAManager{
				resourceSlices: apiSlices([]*resourceapi.ResourceSlice{sliceMapped}...),
			},
			wantStatus: fwk.NewStatus(fwk.Success),
		},
		{
			name:  "mapped claim, shared (other pod using it)",
			pod:   st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("pod-uid").Obj(),
			claim: claimMappedReserved,
			draManager: &mockDRAManager{
				resourceSlices: apiSlices([]*resourceapi.ResourceSlice{sliceMapped}...),
			},
			wantStatus: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, "node allocatable resource claim node-allocatable-claim has a mapped device and cannot be shared across pods"),
		},
		{
			name:  "overhead-only mapped claim, shared (other pod using it)",
			pod:   st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("pod-uid").Obj(),
			claim: claimOverhead,
			nodeInfo: func() *framework.NodeInfo {
				ni := framework.NewNodeInfo()
				otherPod := st.MakePod().Name("other-pod").Namespace(claimNameSpace).UID("other-pod-uid").Obj()
				otherPod.Spec.ResourceClaims = []v1.PodResourceClaim{
					{
						Name:              "my-claim-ref",
						ResourceClaimName: new(claimName),
					},
				}
				otherPod.Status = v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{},
				}
				ni.AddPod(otherPod)
				return ni
			}(),
			draManager: &mockDRAManager{
				resourceSlices: apiSlices([]*resourceapi.ResourceSlice{sliceOverhead}...),
			},
			wantStatus: fwk.NewStatus(fwk.Success),
		},
		{
			name:  "mapped claim, same name but different namespace (sharing allowed)",
			pod:   st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("pod-uid").Obj(),
			claim: claimMapped,
			nodeInfo: func() *framework.NodeInfo {
				ni := framework.NewNodeInfo()
				otherPod := st.MakePod().Name("other-pod").Namespace("other-namespace").UID("other-pod-uid").Obj()
				otherPod.Spec.ResourceClaims = []v1.PodResourceClaim{
					{
						Name:              "my-claim-ref",
						ResourceClaimName: new(claimName),
					},
				}
				ni.AddPod(otherPod)
				return ni
			}(),
			draManager: &mockDRAManager{
				resourceSlices: apiSlices([]*resourceapi.ResourceSlice{sliceMapped}...),
			},
			wantStatus: fwk.NewStatus(fwk.Success),
		},
		{
			name:  "mapped claim, shared (other pod using it via template)",
			pod:   st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("pod-uid").Obj(),
			claim: claimMappedReserved,
			draManager: &mockDRAManager{
				resourceSlices: apiSlices([]*resourceapi.ResourceSlice{sliceMapped}...),
			},
			wantStatus: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, "node allocatable resource claim node-allocatable-claim has a mapped device and cannot be shared across pods"),
		},
		{
			name: "mapped claim, already reserved for another pod - early exit",
			pod:  st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("pod-uid").Obj(),
			claim: &resourceapi.ResourceClaim{
				ObjectMeta: metav1.ObjectMeta{
					Name:      claimName,
					Namespace: claimNameSpace,
					UID:       "claim-uid",
				},
				Status: resourceapi.ResourceClaimStatus{
					Allocation: &resourceapi.AllocationResult{
						Devices: resourceapi.DeviceAllocationResult{
							Results: []resourceapi.DeviceRequestAllocationResult{{Pool: "pool-1", Device: "cpu0"}},
						},
					},
					ReservedFor: []resourceapi.ResourceClaimConsumerReference{
						{UID: "other-pod-uid"},
					},
				},
			},
			nodeInfo: func() *framework.NodeInfo {
				return framework.NewNodeInfo() // no pods on node, early exit triggers purely on reservation
			}(),
			draManager: &mockDRAManager{
				resourceSlices: apiSlices([]*resourceapi.ResourceSlice{sliceMapped}...),
			},
			wantStatus: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, "node allocatable resource claim node-allocatable-claim has a mapped device and cannot be shared across pods"),
		},
		{
			name: "mapped claim, reserved for same pod group, workload claims enabled - allowed since no pods on node",
			pod: st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("pod-uid").
				PodGroupName("my-pod-group").Obj(),
			claim: &resourceapi.ResourceClaim{
				ObjectMeta: metav1.ObjectMeta{
					Name:      claimName,
					Namespace: claimNameSpace,
					UID:       "claim-uid",
				},
				Status: resourceapi.ResourceClaimStatus{
					Allocation: &resourceapi.AllocationResult{
						Devices: resourceapi.DeviceAllocationResult{
							Results: []resourceapi.DeviceRequestAllocationResult{{Pool: "pool-1", Device: "cpu0"}},
						},
					},
					ReservedFor: []resourceapi.ResourceClaimConsumerReference{
						{
							APIGroup: "scheduling.k8s.io",
							Resource: "podgroups",
							Name:     "my-pod-group",
						},
					},
				},
			},
			nodeInfo: func() *framework.NodeInfo {
				return framework.NewNodeInfo()
			}(),
			draManager: &mockDRAManager{
				resourceSlices: apiSlices([]*resourceapi.ResourceSlice{sliceMapped}...),
			},
			features:   feature.Features{EnableDRAWorkloadResourceClaims: true},
			wantStatus: fwk.NewStatus(fwk.Success),
		},
		{
			name: "mapped claim, reserved for same pod group, 2 pods cannot get the same mapped claim",
			pod: st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("pod-uid").
				PodGroupName("my-pod-group").Obj(),
			claim: &resourceapi.ResourceClaim{
				ObjectMeta: metav1.ObjectMeta{
					Name:      claimName,
					Namespace: claimNameSpace,
					UID:       "claim-uid",
				},
				Status: resourceapi.ResourceClaimStatus{
					Allocation: &resourceapi.AllocationResult{
						Devices: resourceapi.DeviceAllocationResult{
							Results: []resourceapi.DeviceRequestAllocationResult{{Pool: "pool-1", Device: "cpu0"}},
						},
					},
					ReservedFor: []resourceapi.ResourceClaimConsumerReference{
						{
							APIGroup: "scheduling.k8s.io",
							Resource: "podgroups",
							Name:     "my-pod-group",
						},
					},
				},
			},
			nodeInfo: framework.NewNodeInfo(st.MakePod().Name("other-member").Namespace(claimNameSpace).UID("other-pod-uid").
				PodGroupName("my-pod-group").PodResourceClaims(v1.PodResourceClaim{Name: "cpu", ResourceClaimName: &claimName}).Obj()),
			draManager: &mockDRAManager{
				resourceSlices: apiSlices([]*resourceapi.ResourceSlice{sliceMapped}...),
			},
			features:   feature.Features{EnableDRAWorkloadResourceClaims: true},
			wantStatus: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, "node allocatable resource claim node-allocatable-claim has a mapped device and cannot be shared across pods"),
		},
		{
			name: "mapped claim, reserved for different pod group, workload claims enabled - exit early",
			pod: st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("pod-uid").
				PodGroupName("my-pod-group").Obj(),
			claim: &resourceapi.ResourceClaim{
				ObjectMeta: metav1.ObjectMeta{
					Name:      claimName,
					Namespace: claimNameSpace,
					UID:       "claim-uid",
				},
				Status: resourceapi.ResourceClaimStatus{
					Allocation: &resourceapi.AllocationResult{
						Devices: resourceapi.DeviceAllocationResult{
							Results: []resourceapi.DeviceRequestAllocationResult{{Pool: "pool-1", Device: "cpu0"}},
						},
					},
					ReservedFor: []resourceapi.ResourceClaimConsumerReference{
						{
							APIGroup: "scheduling.k8s.io",
							Resource: "podgroups",
							Name:     "other-pod-group", // reserved for a different group
						},
					},
				},
			},
			nodeInfo: func() *framework.NodeInfo {
				return framework.NewNodeInfo() // no pods on node, early exit triggers purely on reservation mismatch
			}(),
			draManager: &mockDRAManager{
				resourceSlices: apiSlices([]*resourceapi.ResourceSlice{sliceMapped}...),
			},
			features:   feature.Features{EnableDRAWorkloadResourceClaims: true},
			wantStatus: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, "node allocatable resource claim node-allocatable-claim has a mapped device and cannot be shared across pods"),
		},
		{
			name:  "mapping and overhead in same device, shared (other pod using it)",
			pod:   st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("pod-uid").Obj(),
			claim: claimCombinedReserved,
			draManager: &mockDRAManager{
				resourceSlices: apiSlices([]*resourceapi.ResourceSlice{sliceCombinedOverheadAndMapped}...),
			},
			wantStatus: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, "node allocatable resource claim node-allocatable-claim has a mapped device and cannot be shared across pods"),
		},
		{
			name:  "mapped claim, pending allocation by another pod in same group",
			pod:   st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("pod-uid").Obj(),
			claim: claimMapped,
			draManager: &mockDRAManager{
				resourceSlices: apiSlices([]*resourceapi.ResourceSlice{sliceMapped}...),
			},
			podGroupState: &podGroupStateData{
				pendingAllocations: map[types.UID]sets.Set[types.UID]{
					"claim-uid": sets.New[types.UID]("other-pod-uid"),
				},
			},
			wantStatus: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, "node allocatable resource claim node-allocatable-claim has a mapped device and cannot be shared across pods"),
		},
		{
			name:  "mapped claim, pending allocation by same pod in same group",
			pod:   st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("pod-uid").Obj(),
			claim: claimMapped,
			draManager: &mockDRAManager{
				resourceSlices: apiSlices([]*resourceapi.ResourceSlice{sliceMapped}...),
			},
			podGroupState: &podGroupStateData{
				pendingAllocations: map[types.UID]sets.Set[types.UID]{
					"claim-uid": sets.New[types.UID]("pod-uid"),
				},
			},
			wantStatus: fwk.NewStatus(fwk.Success),
		},
		{
			name:  "overhead-only claim, pending allocation by another pod in same group",
			pod:   st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("pod-uid").Obj(),
			claim: claimOverhead,
			draManager: &mockDRAManager{
				resourceSlices: apiSlices([]*resourceapi.ResourceSlice{sliceOverhead}...),
			},
			podGroupState: &podGroupStateData{
				pendingAllocations: map[types.UID]sets.Set[types.UID]{
					"claim-uid": sets.New[types.UID]("other-pod-uid"),
				},
			},
			wantStatus: fwk.NewStatus(fwk.Success),
		},
		{
			name: "mapped claim with AdminAccess=true can be shared across pods",
			pod:  st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("pod-uid").Obj(),
			claim: func() *resourceapi.ResourceClaim {
				c := claimMappedReserved.DeepCopy()
				c.Status.Allocation.Devices.Results[0].AdminAccess = new(true)
				return c
			}(),
			draManager: &mockDRAManager{
				resourceSlices: apiSlices([]*resourceapi.ResourceSlice{sliceMapped}...),
			},
			wantStatus: fwk.NewStatus(fwk.Success),
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			pl := &DynamicResources{
				draManager: tt.draManager,
				fts:        tt.features,
			}
			state := &stateData{
				claimHasNodeAllocatableMappedDevice: make(map[types.UID]bool),
			}
			// Same as PreFilter.
			if tt.claim != nil && tt.claim.Status.Allocation != nil {
				slices, _ := tt.draManager.ResourceSlices().ListWithDeviceTaintRules()
				state.claimHasNodeAllocatableMappedDevice[tt.claim.UID] = allocationHasNodeAllocatableMapping(tt.claim.Status.Allocation, nodeAllocatableSlicesByPool(slices))
			}
			nodeInfo := tt.nodeInfo
			if nodeInfo == nil {
				nodeInfo = framework.NewNodeInfo()
			}
			gotStatus := pl.validateNodeAllocatableDRAClaimSharing(tt.pod, tt.claim, state, tt.podGroupState, nodeInfo)
			if diff := cmp.Diff(tt.wantStatus, gotStatus); diff != "" {
				t.Errorf("validateDRAClaimShareState() returned diff (-want +got):\n%s", diff)
			}
		})
	}
}

func TestBuildNodeAllocatableDRAInfo(t *testing.T) {
	cpuDevicePerInstance := resourceapi.Device{
		Name: "cpu0",
		NodeAllocatableResources: map[v1.ResourceName]resourceapi.NodeAllocatableResource{
			v1.ResourceCPU: {
				Mapping: &resourceapi.NodeAllocatableMapping{
					DeviceMultiplier: new(resource.MustParse("1")),
				},
			},
		},
	}

	cpuDeviceCapacity := resourceapi.Device{
		Name: "cpu0",
		NodeAllocatableResources: map[v1.ResourceName]resourceapi.NodeAllocatableResource{
			v1.ResourceCPU: {
				Mapping: &resourceapi.NodeAllocatableMapping{
					CapacityKey: ptr.To(resourceapi.QualifiedName("dra.example.com/cpu")),
				},
			},
		},
	}

	cpuMemDeviceCapacity := resourceapi.Device{
		Name: "device1",
		NodeAllocatableResources: map[v1.ResourceName]resourceapi.NodeAllocatableResource{
			v1.ResourceCPU: {
				Mapping: &resourceapi.NodeAllocatableMapping{
					CapacityKey: ptr.To(resourceapi.QualifiedName("dra.example.com/cpu")),
				},
			},
			v1.ResourceMemory: {
				Mapping: &resourceapi.NodeAllocatableMapping{
					CapacityKey: ptr.To(resourceapi.QualifiedName("dra.example.com/memory")),
				},
			},
		},
	}

	gpuDeviceAux := resourceapi.Device{
		Name: "gpu0",
		NodeAllocatableResources: map[v1.ResourceName]resourceapi.NodeAllocatableResource{
			v1.ResourceCPU: {
				Mapping: &resourceapi.NodeAllocatableMapping{
					DeviceMultiplier: new(resource.MustParse("2")),
				},
			},
			v1.ResourceMemory: {
				Mapping: &resourceapi.NodeAllocatableMapping{
					DeviceMultiplier: new(resource.MustParse("4Gi")),
				},
			},
		},
	}

	combinedDevice := resourceapi.Device{
		Name: "combined-device",
		NodeAllocatableResources: map[v1.ResourceName]resourceapi.NodeAllocatableResource{
			v1.ResourceCPU: {
				Mapping: &resourceapi.NodeAllocatableMapping{
					DeviceMultiplier: new(resource.MustParse("2")),
				},
				Overhead: &resourceapi.NodeAllocatableOverhead{
					PerPod:       new(resource.MustParse("1")),
					PerContainer: new(resource.MustParse("500m")),
				},
			},
		},
	}

	gpuDevicePerContainerMemory := func(name string) resourceapi.Device {
		return resourceapi.Device{
			Name: name,
			NodeAllocatableResources: map[v1.ResourceName]resourceapi.NodeAllocatableResource{
				v1.ResourceMemory: {
					Overhead: &resourceapi.NodeAllocatableOverhead{
						PerContainer: new(resource.MustParse("1Gi")),
					},
				},
			},
		}
	}

	makeSlice := func(name string, devices ...resourceapi.Device) *resourceapi.ResourceSlice {
		return &resourceapi.ResourceSlice{
			ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: "test-ns"},
			Spec: resourceapi.ResourceSliceSpec{
				Pool:     resourceapi.ResourcePool{Name: "pool1"},
				NodeName: ptr.To("test-node"),
				Driver:   "dra.example.com",
				Devices:  devices,
			},
		}
	}

	makeClaim := func(name, uid string) *resourceapi.ResourceClaim {
		return &resourceapi.ResourceClaim{
			ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: "test-ns", UID: types.UID(uid)},
		}
	}

	allocResult := func(pool, device string, consumed ...map[resourceapi.QualifiedName]resource.Quantity) *resourceapi.AllocationResult {
		res := resourceapi.DeviceRequestAllocationResult{
			Driver: "dra.example.com",
			Pool:   pool,
			Device: device,
		}
		if len(consumed) > 0 {
			res.ConsumedCapacity = consumed[0]
		}
		return &resourceapi.AllocationResult{
			Devices: resourceapi.DeviceAllocationResult{
				Results: []resourceapi.DeviceRequestAllocationResult{res},
			},
		}
	}

	requestResult := func(request, device string) resourceapi.DeviceRequestAllocationResult {
		return resourceapi.DeviceRequestAllocationResult{Request: request, Driver: "dra.example.com", Pool: "pool1", Device: device}
	}
	allocResults := func(results ...resourceapi.DeviceRequestAllocationResult) *resourceapi.AllocationResult {
		return &resourceapi.AllocationResult{Devices: resourceapi.DeviceAllocationResult{Results: results}}
	}

	claimNameSpace := "test-ns"

	tests := []struct {
		name                            string
		pod                             *v1.Pod
		claims                          []*resourceapi.ResourceClaim
		resourceSlices                  []*draapi.ResourceSlice
		nodeAllocatableClaimAllocations map[v1.ObjectReference]*resourceapi.AllocationResult
		extendedResourceRequestMappings []v1.ContainerExtendedResourceRequest
		want                            []v1.ExtraNodeAllocatableResource
		wantErr                         bool
	}{
		{
			name: "empty",
			pod:  &v1.Pod{},
			want: []v1.ExtraNodeAllocatableResource{},
		},
		{
			name: "one container, one claim, per instance quantity",
			pod: st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("test-uid").
				Containers([]v1.Container{{
					Name: "c1",
					Resources: v1.ResourceRequirements{
						Claims: []v1.ResourceClaim{{Name: "node-allocatable-claim"}},
					},
				}}).
				Obj(),
			claims:         []*resourceapi.ResourceClaim{makeClaim("node-allocatable-claim", "claim-uid")},
			resourceSlices: apiSlices(makeSlice("slice1", cpuDevicePerInstance)),
			nodeAllocatableClaimAllocations: map[v1.ObjectReference]*resourceapi.AllocationResult{
				{Name: "node-allocatable-claim", UID: "claim-uid"}: allocResult("pool1", "cpu0"),
			},
			want: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
				},
				{
					ContainerName: "c1",
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
				},
			},
		},
		{
			name: "Pod with Standard and DRA CPU and Memory Request",
			pod: st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("test-uid").
				Containers([]v1.Container{{
					Name: "c1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("100m"),
							v1.ResourceMemory: resource.MustParse("100Mi"),
						},
						Claims: []v1.ResourceClaim{{Name: "node-allocatable-claim"}},
					},
				}}).
				Obj(),
			claims:         []*resourceapi.ResourceClaim{makeClaim("node-allocatable-claim", "claim-uid")},
			resourceSlices: apiSlices(makeSlice("slice1", cpuMemDeviceCapacity)),
			nodeAllocatableClaimAllocations: map[v1.ObjectReference]*resourceapi.AllocationResult{
				{Name: "node-allocatable-claim", UID: "claim-uid"}: allocResult("pool1", "device1", map[resourceapi.QualifiedName]resource.Quantity{
					"dra.example.com/cpu":    resource.MustParse("4"),
					"dra.example.com/memory": resource.MustParse("8Gi"),
				}),
			},
			want: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("4"), v1.ResourceMemory: resource.MustParse("8Gi")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("4"), v1.ResourceMemory: resource.MustParse("8Gi")},
				},
				{
					ContainerName: "c1",
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("4"), v1.ResourceMemory: resource.MustParse("8Gi")},
				},
			},
		},
		{
			name: "Fungible GPU/CPU claim - GPU selected",
			pod: st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("test-uid").
				Containers([]v1.Container{{
					Name: "c1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
						Claims:   []v1.ResourceClaim{{Name: "fungible-claim"}},
					},
				}}).
				Obj(),
			claims:         []*resourceapi.ResourceClaim{makeClaim("fungible-claim", "claim-uid")},
			resourceSlices: apiSlices(makeSlice("gpu-slice", resourceapi.Device{Name: "gpu0"})),
			nodeAllocatableClaimAllocations: map[v1.ObjectReference]*resourceapi.AllocationResult{
				{Name: "fungible-claim", UID: "claim-uid"}: allocResult("pool1", "gpu0"),
			},
			want: []v1.ExtraNodeAllocatableResource{},
		},
		{
			name: "Fungible GPU/CPU claim - CPU selected",
			pod: st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("test-uid").
				Containers([]v1.Container{{
					Name: "c1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")},
						Claims:   []v1.ResourceClaim{{Name: "fungible-claim"}},
					},
				}}).
				Obj(),
			claims:         []*resourceapi.ResourceClaim{makeClaim("fungible-claim", "claim-uid")},
			resourceSlices: apiSlices(makeSlice("cpu-slice", cpuDeviceCapacity)),
			nodeAllocatableClaimAllocations: map[v1.ObjectReference]*resourceapi.AllocationResult{
				{Name: "fungible-claim", UID: "claim-uid"}: allocResult("pool1", "cpu0", map[resourceapi.QualifiedName]resource.Quantity{
					"dra.example.com/cpu": resource.MustParse("30"),
				}),
			},
			want: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("30")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("30")},
				},
				{
					ContainerName: "c1",
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("30")},
				},
			},
		},
		{
			name: "Combined CPU request and Auxiliary Request",
			pod: st.MakePod().Name("test-pod").Namespace("test-ns").UID("test-uid").
				Containers([]v1.Container{{
					Name: "c1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("100m")},
						Claims:   []v1.ResourceClaim{{Name: "gpu-claim"}, {Name: "cpu-claim"}},
					},
				}}).
				Obj(),
			claims: []*resourceapi.ResourceClaim{
				makeClaim("cpu-claim", "cpu-claim-uid"),
				makeClaim("gpu-claim", "gpu-claim-uid"),
			},
			resourceSlices: apiSlices(
				makeSlice("cpu-slice", cpuDeviceCapacity),
				makeSlice("gpu-slice", gpuDeviceAux),
			),
			nodeAllocatableClaimAllocations: map[v1.ObjectReference]*resourceapi.AllocationResult{
				{Name: "cpu-claim", UID: "cpu-claim-uid"}: allocResult("pool1", "cpu0", map[resourceapi.QualifiedName]resource.Quantity{
					"dra.example.com/cpu": resource.MustParse("10"),
				}),
				{Name: "gpu-claim", UID: "gpu-claim-uid"}: allocResult("pool1", "gpu0"),
			},
			want: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("12"), v1.ResourceMemory: resource.MustParse("4Gi")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("12"), v1.ResourceMemory: resource.MustParse("4Gi")},
				},
				{
					ContainerName: "c1",
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("12"), v1.ResourceMemory: resource.MustParse("4Gi")},
				},
			},
		},
		{
			name: "Pod Level Resources with shared CPU claim and sidecar containers",
			pod: st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("test-uid").
				Resources(v1.ResourceRequirements{
					Requests: v1.ResourceList{
						v1.ResourceCPU:    resource.MustParse("11"),
						v1.ResourceMemory: resource.MustParse("10Gi"),
					},
				}).
				Containers([]v1.Container{
					{Name: "c1", Resources: v1.ResourceRequirements{Claims: []v1.ResourceClaim{{Name: "cpu-claim"}}}},
					{Name: "c2", Resources: v1.ResourceRequirements{Claims: []v1.ResourceClaim{{Name: "cpu-claim"}}}},
					{Name: "sidecar1"},
					{Name: "sidecar2"},
				}).
				Obj(),
			claims:         []*resourceapi.ResourceClaim{makeClaim("cpu-claim", "cpu-claim-uid")},
			resourceSlices: apiSlices(makeSlice("cpu-slice", cpuDeviceCapacity)),
			nodeAllocatableClaimAllocations: map[v1.ObjectReference]*resourceapi.AllocationResult{
				{Name: "cpu-claim", UID: "cpu-claim-uid"}: allocResult("pool1", "cpu0", map[resourceapi.QualifiedName]resource.Quantity{
					"dra.example.com/cpu": resource.MustParse("10"),
				}),
			},
			want: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("10")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("10")},
				},
				{
					ContainerName: "c1",
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("10")},
				},
				{
					ContainerName: "c2",
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("10")},
				},
			},
		},
		{
			name: "Multiple Claims per Container",
			pod: st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("test-uid").
				Containers([]v1.Container{{
					Name: "c1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("100m")},
						Claims:   []v1.ResourceClaim{{Name: "claim1"}, {Name: "claim2"}},
					},
				}}).
				Obj(),
			claims: []*resourceapi.ResourceClaim{
				makeClaim("claim1", "claim1-uid"),
				makeClaim("claim2", "claim2-uid"),
			},
			resourceSlices: apiSlices(makeSlice("slice1", cpuDeviceCapacity), makeSlice("slice2", cpuMemDeviceCapacity)),
			nodeAllocatableClaimAllocations: map[v1.ObjectReference]*resourceapi.AllocationResult{
				{Name: "claim1", UID: "claim1-uid"}: allocResult("pool1", "cpu0", map[resourceapi.QualifiedName]resource.Quantity{
					"dra.example.com/cpu": resource.MustParse("4"),
				}),
				{Name: "claim2", UID: "claim2-uid"}: allocResult("pool1", "device1", map[resourceapi.QualifiedName]resource.Quantity{
					"dra.example.com/memory": resource.MustParse("8Gi"),
				}),
			},
			want: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("4"), v1.ResourceMemory: resource.MustParse("8Gi")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("4"), v1.ResourceMemory: resource.MustParse("8Gi")},
				},
				{
					ContainerName: "c1",
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("4"), v1.ResourceMemory: resource.MustParse("8Gi")},
				},
			},
		},
		{
			name: "Unreferenced Claims",
			pod: st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("test-uid").
				Containers([]v1.Container{{Name: "c1"}}).
				Obj(),
			claims:         []*resourceapi.ResourceClaim{makeClaim("unref-claim", "unref-claim-uid")},
			resourceSlices: apiSlices(makeSlice("slice1", cpuDeviceCapacity)),
			nodeAllocatableClaimAllocations: map[v1.ObjectReference]*resourceapi.AllocationResult{
				{Name: "unref-claim", UID: "unref-claim-uid"}: allocResult("pool1", "cpu0", map[resourceapi.QualifiedName]resource.Quantity{
					"dra.example.com/cpu": resource.MustParse("4"),
				}),
			},
			want: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("4")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("4")},
				},
			},
		},
		{
			name: "Unreferenced Claims with Overhead",
			pod: st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("test-uid").
				Containers([]v1.Container{{Name: "c1"}}).
				Obj(),
			claims: []*resourceapi.ResourceClaim{makeClaim("unref-claim", "unref-claim-uid")},
			resourceSlices: apiSlices(
				makeSlice("slice1", resourceapi.Device{
					Name: "device1",
					NodeAllocatableResources: map[v1.ResourceName]resourceapi.NodeAllocatableResource{
						v1.ResourceMemory: {
							Overhead: &resourceapi.NodeAllocatableOverhead{
								PerPod:       new(resource.MustParse("1Gi")),
								PerContainer: new(resource.MustParse("500Mi")),
							},
						},
					},
				}),
			),
			nodeAllocatableClaimAllocations: map[v1.ObjectReference]*resourceapi.AllocationResult{
				{Name: "unref-claim", UID: "unref-claim-uid"}: allocResult("pool1", "device1"),
			},
			want: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
				},
			},
		},
		{
			name: "Unreferenced Claims with Overhead Per Container Only",
			pod: st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("test-uid").
				Containers([]v1.Container{{Name: "c1"}}).
				Obj(),
			claims: []*resourceapi.ResourceClaim{makeClaim("unref-claim", "unref-claim-uid")},
			resourceSlices: apiSlices(
				makeSlice("slice1", resourceapi.Device{
					Name: "device1",
					NodeAllocatableResources: map[v1.ResourceName]resourceapi.NodeAllocatableResource{
						v1.ResourceMemory: {
							Overhead: &resourceapi.NodeAllocatableOverhead{
								PerContainer: new(resource.MustParse("500Mi")),
							},
						},
					},
				}),
			),
			nodeAllocatableClaimAllocations: map[v1.ObjectReference]*resourceapi.AllocationResult{
				{Name: "unref-claim", UID: "unref-claim-uid"}: allocResult("pool1", "device1"),
			},
			want: []v1.ExtraNodeAllocatableResource{},
		},
		{
			name: "Combined Capacity and PerAllocatedUnitQuantity",
			pod: st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("test-uid").
				Containers([]v1.Container{{
					Name:      "c1",
					Resources: v1.ResourceRequirements{Claims: []v1.ResourceClaim{{Name: "claim1"}}},
				}}).
				Obj(),
			claims: []*resourceapi.ResourceClaim{makeClaim("claim1", "claim1-uid")},
			resourceSlices: apiSlices(
				makeSlice("slice1", resourceapi.Device{
					Name: "device1",
					NodeAllocatableResources: map[v1.ResourceName]resourceapi.NodeAllocatableResource{
						v1.ResourceCPU: {
							Mapping: &resourceapi.NodeAllocatableMapping{
								CapacityKey:        ptr.To(resourceapi.QualifiedName("dra.example.com/cores")),
								CapacityMultiplier: new(resource.MustParse("2")),
							},
						},
					},
				}),
			),
			nodeAllocatableClaimAllocations: map[v1.ObjectReference]*resourceapi.AllocationResult{
				{Name: "claim1", UID: "claim1-uid"}: allocResult("pool1", "device1", map[resourceapi.QualifiedName]resource.Quantity{"dra.example.com/cores": resource.MustParse("4")}),
			},
			want: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("8")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("8")},
				},
				{
					ContainerName: "c1",
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("8")},
				},
			},
		},
		{
			name:           "Capacity Key Missing in Allocation - Should be Ignored",
			pod:            st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("test-uid").Containers([]v1.Container{{Name: "c1", Resources: v1.ResourceRequirements{Claims: []v1.ResourceClaim{{Name: "claim1"}}}}}).Obj(),
			claims:         []*resourceapi.ResourceClaim{makeClaim("claim1", "claim1-uid")},
			resourceSlices: apiSlices(makeSlice("slice1", cpuDeviceCapacity)),
			nodeAllocatableClaimAllocations: map[v1.ObjectReference]*resourceapi.AllocationResult{
				{Name: "claim1", UID: "claim1-uid"}: allocResult("pool1", "cpu0", map[resourceapi.QualifiedName]resource.Quantity{"dra.example.com/wrong": resource.MustParse("4")}),
			},
			want: []v1.ExtraNodeAllocatableResource{},
		},
		{
			name: "Overhead Mappings",
			pod: st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("test-uid").
				Containers([]v1.Container{{
					Name:      "c1",
					Resources: v1.ResourceRequirements{Claims: []v1.ResourceClaim{{Name: "claim1"}}},
				}}).
				Obj(),
			claims: []*resourceapi.ResourceClaim{makeClaim("claim1", "claim1-uid")},
			resourceSlices: apiSlices(
				makeSlice("slice1", resourceapi.Device{
					Name: "device1",
					NodeAllocatableResources: map[v1.ResourceName]resourceapi.NodeAllocatableResource{
						v1.ResourceMemory: {
							Overhead: &resourceapi.NodeAllocatableOverhead{
								PerPod:       new(resource.MustParse("1Gi")),
								PerContainer: new(resource.MustParse("500Mi")),
							},
						},
					},
				}),
			),
			nodeAllocatableClaimAllocations: map[v1.ObjectReference]*resourceapi.AllocationResult{
				{Name: "claim1", UID: "claim1-uid"}: allocResult("pool1", "device1"),
			},
			want: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1524Mi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1524Mi")},
				},
				{
					ContainerName: "c1",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1524Mi")},
				},
			},
		},
		{
			name: "Overhead Mappings - Only PerPod",
			pod: st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("test-uid").
				Containers([]v1.Container{{
					Name:      "c1",
					Resources: v1.ResourceRequirements{Claims: []v1.ResourceClaim{{Name: "claim1"}}},
				}}).
				Obj(),
			claims: []*resourceapi.ResourceClaim{makeClaim("claim1", "claim1-uid")},
			resourceSlices: apiSlices(
				makeSlice("slice1", resourceapi.Device{
					Name: "device1",
					NodeAllocatableResources: map[v1.ResourceName]resourceapi.NodeAllocatableResource{
						v1.ResourceMemory: {
							Overhead: &resourceapi.NodeAllocatableOverhead{
								PerPod: new(resource.MustParse("1Gi")),
							},
						},
					},
				}),
			),
			nodeAllocatableClaimAllocations: map[v1.ObjectReference]*resourceapi.AllocationResult{
				{Name: "claim1", UID: "claim1-uid"}: allocResult("pool1", "device1"),
			},
			want: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
				},
				{
					ContainerName: "c1",
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
				},
			},
		},
		{
			name: "Overhead Mappings - Only PerContainer",
			pod: st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("test-uid").
				Containers([]v1.Container{{
					Name:      "c1",
					Resources: v1.ResourceRequirements{Claims: []v1.ResourceClaim{{Name: "claim1"}}},
				}}).
				Obj(),
			claims: []*resourceapi.ResourceClaim{makeClaim("claim1", "claim1-uid")},
			resourceSlices: apiSlices(
				makeSlice("slice1", resourceapi.Device{
					Name: "device1",
					NodeAllocatableResources: map[v1.ResourceName]resourceapi.NodeAllocatableResource{
						v1.ResourceMemory: {
							Overhead: &resourceapi.NodeAllocatableOverhead{
								PerContainer: new(resource.MustParse("500Mi")),
							},
						},
					},
				}),
			),
			nodeAllocatableClaimAllocations: map[v1.ObjectReference]*resourceapi.AllocationResult{
				{Name: "claim1", UID: "claim1-uid"}: allocResult("pool1", "device1"),
			},
			want: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
				},
				{
					ContainerName: "c1",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
				},
			},
		},
		{
			name: "Overhead Mappings - Multiple Containers",
			pod: st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("test-uid").
				Containers([]v1.Container{
					{
						Name:      "c1",
						Resources: v1.ResourceRequirements{Claims: []v1.ResourceClaim{{Name: "claim1"}}},
					},
					{
						Name:      "c2",
						Resources: v1.ResourceRequirements{Claims: []v1.ResourceClaim{{Name: "claim1"}}},
					},
				}).
				Obj(),
			claims: []*resourceapi.ResourceClaim{makeClaim("claim1", "claim1-uid")},
			resourceSlices: apiSlices(
				makeSlice("slice1", resourceapi.Device{
					Name: "device1",
					NodeAllocatableResources: map[v1.ResourceName]resourceapi.NodeAllocatableResource{
						v1.ResourceMemory: {
							Overhead: &resourceapi.NodeAllocatableOverhead{
								PerPod:       new(resource.MustParse("1Gi")),
								PerContainer: new(resource.MustParse("500Mi")),
							},
						},
					},
				}),
			),
			nodeAllocatableClaimAllocations: map[v1.ObjectReference]*resourceapi.AllocationResult{
				{Name: "claim1", UID: "claim1-uid"}: allocResult("pool1", "device1"),
			},
			want: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("2024Mi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("2024Mi")},
				},
				{
					ContainerName: "c1",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1524Mi")},
				},
				{
					ContainerName: "c2",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1524Mi")},
				},
			},
		},
		{
			// Each container gets only the device of the request it references.
			name: "Containers using different requests of a claim",
			pod: st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("test-uid").
				Containers([]v1.Container{
					{Name: "c1", Resources: v1.ResourceRequirements{Claims: []v1.ResourceClaim{{Name: "claim1", Request: "req-1"}}}},
					{Name: "c2", Resources: v1.ResourceRequirements{Claims: []v1.ResourceClaim{{Name: "claim1", Request: "req-2"}}}},
				}).
				Obj(),
			claims:         []*resourceapi.ResourceClaim{makeClaim("claim1", "claim1-uid")},
			resourceSlices: apiSlices(makeSlice("slice1", gpuDevicePerContainerMemory("gpu0"), gpuDevicePerContainerMemory("gpu1"))),
			nodeAllocatableClaimAllocations: map[v1.ObjectReference]*resourceapi.AllocationResult{
				{Name: "claim1", UID: "claim1-uid"}: allocResults(requestResult("req-1", "gpu0"), requestResult("req-2", "gpu1")),
			},
			want: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
				},
				{
					ContainerName: "c1",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
				},
				{
					ContainerName: "c2",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
				},
			},
		},
		{
			// c1 references the whole claim and gets both devices. c2 references req-2, which matches
			// the device allocated for its subrequest.
			name: "Container using the whole claim and container using a request with an allocated subrequest",
			pod: st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("test-uid").
				Containers([]v1.Container{
					{Name: "c1", Resources: v1.ResourceRequirements{Claims: []v1.ResourceClaim{{Name: "claim1"}}}},
					{Name: "c2", Resources: v1.ResourceRequirements{Claims: []v1.ResourceClaim{{Name: "claim1", Request: "req-2"}}}},
				}).
				Obj(),
			claims:         []*resourceapi.ResourceClaim{makeClaim("claim1", "claim1-uid")},
			resourceSlices: apiSlices(makeSlice("slice1", gpuDevicePerContainerMemory("gpu0"), gpuDevicePerContainerMemory("gpu1"))),
			nodeAllocatableClaimAllocations: map[v1.ObjectReference]*resourceapi.AllocationResult{
				{Name: "claim1", UID: "claim1-uid"}: allocResults(requestResult("req-1", "gpu0"), requestResult("req-2/large", "gpu1")),
			},
			want: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("3Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("3Gi")},
				},
				{
					ContainerName: "c1",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
				},
				{
					ContainerName: "c2",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
				},
			},
		},
		{
			// No container references req-2, so the per-container overhead of its device is not used.
			name: "Request that no container references",
			pod: st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("test-uid").
				Containers([]v1.Container{
					{Name: "c1", Resources: v1.ResourceRequirements{Claims: []v1.ResourceClaim{{Name: "claim1", Request: "req-1"}}}},
				}).
				Obj(),
			claims:         []*resourceapi.ResourceClaim{makeClaim("claim1", "claim1-uid")},
			resourceSlices: apiSlices(makeSlice("slice1", gpuDevicePerContainerMemory("gpu0"), gpuDevicePerContainerMemory("gpu1"))),
			nodeAllocatableClaimAllocations: map[v1.ObjectReference]*resourceapi.AllocationResult{
				{Name: "claim1", UID: "claim1-uid"}: allocResults(requestResult("req-1", "gpu0"), requestResult("req-2", "gpu1")),
			},
			want: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
				},
				{
					ContainerName: "c1",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
				},
			},
		},
		{
			// c1 references the whole claim, so it gets all devices of both requests.
			name: "Container using the whole claim with several requests",
			pod: st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("test-uid").
				Containers([]v1.Container{
					{Name: "c1", Resources: v1.ResourceRequirements{Claims: []v1.ResourceClaim{{Name: "claim1"}}}},
				}).
				Obj(),
			claims: []*resourceapi.ResourceClaim{makeClaim("claim1", "claim1-uid")},
			resourceSlices: apiSlices(
				makeSlice("slice1", cpuDevicePerInstance, gpuDeviceAux, gpuDevicePerContainerMemory("gpu1"), gpuDevicePerContainerMemory("gpu2")),
			),
			nodeAllocatableClaimAllocations: map[v1.ObjectReference]*resourceapi.AllocationResult{
				{Name: "claim1", UID: "claim1-uid"}: allocResults(
					requestResult("req-1", "cpu0"),
					requestResult("req-1", "gpu1"),
					requestResult("req-2", "gpu0"),
					requestResult("req-2", "gpu2"),
				),
			},
			want: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("3"), v1.ResourceMemory: resource.MustParse("6Gi")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("3"), v1.ResourceMemory: resource.MustParse("6Gi")},
				},
				{
					ContainerName: "c1",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("3"), v1.ResourceMemory: resource.MustParse("6Gi")},
				},
			},
		},
		{
			name: "Combined direct mapped and overhead mappings for the same resource",
			pod: st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("test-uid").
				Containers([]v1.Container{{
					Name:      "c1",
					Resources: v1.ResourceRequirements{Claims: []v1.ResourceClaim{{Name: "claim1"}}},
				}}).
				Obj(),
			claims: []*resourceapi.ResourceClaim{makeClaim("claim1", "claim1-uid")},
			resourceSlices: apiSlices(
				makeSlice("slice1", resourceapi.Device{
					Name: "device1",
					NodeAllocatableResources: map[v1.ResourceName]resourceapi.NodeAllocatableResource{
						v1.ResourceMemory: {
							Mapping: &resourceapi.NodeAllocatableMapping{
								DeviceMultiplier: new(resource.MustParse("2Gi")),
							},
							Overhead: &resourceapi.NodeAllocatableOverhead{
								PerPod:       new(resource.MustParse("1Gi")),
								PerContainer: new(resource.MustParse("500Mi")),
							},
						},
					},
				}),
			),
			nodeAllocatableClaimAllocations: map[v1.ObjectReference]*resourceapi.AllocationResult{
				{Name: "claim1", UID: "claim1-uid"}: allocResult("pool1", "device1"),
			},
			want: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("3572Mi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("3572Mi")},
				},
				{
					ContainerName: "c1",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("500Mi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("3572Mi")},
				},
			},
		},
		{
			name: "device with both mapped and overhead",
			pod: st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("test-uid").
				Containers([]v1.Container{{
					Name:      "c1",
					Resources: v1.ResourceRequirements{Claims: []v1.ResourceClaim{{Name: "claim1"}}},
				}}).
				Obj(),
			claims:         []*resourceapi.ResourceClaim{makeClaim("claim1", "claim1-uid")},
			resourceSlices: apiSlices(makeSlice("slice1", combinedDevice)),
			nodeAllocatableClaimAllocations: map[v1.ObjectReference]*resourceapi.AllocationResult{
				{Name: "claim1", UID: "claim1-uid"}: allocResult("pool1", "combined-device"),
			},
			want: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("3500m")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("3500m")},
				},
				{
					ContainerName: "c1",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("500m")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("3500m")},
				},
			},
		},
		{
			name: "Driver name collision with same pool and device name",
			pod: st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("test-uid").
				Containers([]v1.Container{{
					Name: "c1",
					Resources: v1.ResourceRequirements{
						Claims: []v1.ResourceClaim{{Name: "claim1"}},
					},
				}}).
				Obj(),
			claims: []*resourceapi.ResourceClaim{makeClaim("claim1", "claim1-uid")},
			resourceSlices: apiSlices([]*resourceapi.ResourceSlice{
				{
					ObjectMeta: metav1.ObjectMeta{Name: "slice-a", Namespace: "test-ns"},
					Spec: resourceapi.ResourceSliceSpec{
						Pool:     resourceapi.ResourcePool{Name: "pool1"},
						NodeName: new("test-node"),
						Driver:   "driver-a.example.com",
						Devices: []resourceapi.Device{{
							Name: "cpu0",
							NodeAllocatableResources: map[v1.ResourceName]resourceapi.NodeAllocatableResource{
								v1.ResourceCPU: {
									Mapping: &resourceapi.NodeAllocatableMapping{
										DeviceMultiplier: new(resource.MustParse("1")),
									},
								},
							},
						}},
					},
				},
				{
					ObjectMeta: metav1.ObjectMeta{Name: "slice-b", Namespace: "test-ns"},
					Spec: resourceapi.ResourceSliceSpec{
						Pool:     resourceapi.ResourcePool{Name: "pool1"},
						NodeName: new("test-node"),
						Driver:   "driver-b.example.com",
						Devices: []resourceapi.Device{{
							Name: "cpu0",
							NodeAllocatableResources: map[v1.ResourceName]resourceapi.NodeAllocatableResource{
								v1.ResourceCPU: {
									Mapping: &resourceapi.NodeAllocatableMapping{
										DeviceMultiplier: new(resource.MustParse("8")),
									},
								},
							},
						}},
					},
				},
			}...),
			nodeAllocatableClaimAllocations: map[v1.ObjectReference]*resourceapi.AllocationResult{
				{Name: "claim1", UID: "claim1-uid"}: {
					Devices: resourceapi.DeviceAllocationResult{
						Results: []resourceapi.DeviceRequestAllocationResult{{
							Driver: "driver-b.example.com",
							Pool:   "pool1",
							Device: "cpu0",
						}},
					},
				},
			},
			want: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					// Extract quantity correctly from "driver-b.example.com",
					Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("8")},
					Limits:   v1.ResourceList{v1.ResourceCPU: resource.MustParse("8")},
				},
				{
					ContainerName: "c1",
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("8")},
				},
			},
		},
		{
			name: "Extended resource claim - DRA GPU with CPU and memory overhead",
			pod: st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("test-uid").
				Containers([]v1.Container{{
					Name: "c1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							"example.com/gpu": resource.MustParse("1"),
						},
					},
				}}).
				Obj(),
			resourceSlices: apiSlices(
				makeSlice("slice1", resourceapi.Device{
					Name: "gpu0",
					NodeAllocatableResources: map[v1.ResourceName]resourceapi.NodeAllocatableResource{
						v1.ResourceCPU: {
							Overhead: &resourceapi.NodeAllocatableOverhead{
								PerContainer: new(resource.MustParse("500m")),
							},
						},
						v1.ResourceMemory: {
							Overhead: &resourceapi.NodeAllocatableOverhead{
								PerPod:       new(resource.MustParse("1Gi")),
								PerContainer: new(resource.MustParse("500Mi")),
							},
						},
					},
				}),
			),
			nodeAllocatableClaimAllocations: map[v1.ObjectReference]*resourceapi.AllocationResult{
				{Name: specialClaimInMemName, UID: "ext-claim-uid"}: {
					Devices: resourceapi.DeviceAllocationResult{
						Results: []resourceapi.DeviceRequestAllocationResult{{
							Request: "container-0-request-0",
							Driver:  "dra.example.com",
							Pool:    "pool1",
							Device:  "gpu0",
						}},
					},
				},
			},
			extendedResourceRequestMappings: []v1.ContainerExtendedResourceRequest{
				{ContainerName: "c1", ResourceName: "example.com/gpu", RequestName: "container-0-request-0"},
			},
			want: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("500m"), v1.ResourceMemory: resource.MustParse("1524Mi")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("500m"), v1.ResourceMemory: resource.MustParse("1524Mi")},
				},
				{
					ContainerName: "c1",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("500m"), v1.ResourceMemory: resource.MustParse("500Mi")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("500m"), v1.ResourceMemory: resource.MustParse("1524Mi")},
				},
			},
		},
		{
			name: "AdminAccess result contributes no footprint and no status entry",
			pod: st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("test-uid").
				Containers([]v1.Container{{
					Name: "c1",
					Resources: v1.ResourceRequirements{
						Claims: []v1.ResourceClaim{{Name: "admin-claim"}},
					},
				}}).
				Obj(),
			claims:         []*resourceapi.ResourceClaim{makeClaim("admin-claim", "admin-claim-uid")},
			resourceSlices: apiSlices(makeSlice("slice1", combinedDevice)),
			nodeAllocatableClaimAllocations: map[v1.ObjectReference]*resourceapi.AllocationResult{
				{Name: "admin-claim", UID: "admin-claim-uid"}: {
					Devices: resourceapi.DeviceAllocationResult{
						Results: []resourceapi.DeviceRequestAllocationResult{{
							Driver:      "dra.example.com",
							Pool:        "pool1",
							Device:      "combined-device",
							AdminAccess: new(true),
						}},
					},
				},
			},
			want: []v1.ExtraNodeAllocatableResource{},
		},
		{
			// c1 and c2 each get their own GPU, and the init container reuses c1's GPU before c1 starts.
			// Each container gets the overhead only of the GPU it uses.
			name: "Extended resource claim - per-container overhead with devices of different containers",
			pod: func() *v1.Pod {
				pod := st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("test-uid").
					Containers([]v1.Container{
						{Name: "c1", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{"example.com/gpu": resource.MustParse("1")}}},
						{Name: "c2", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{"example.com/gpu": resource.MustParse("1")}}},
					}).
					Obj()
				pod.Spec.InitContainers = []v1.Container{
					{Name: "init", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{"example.com/gpu": resource.MustParse("1")}}},
				}
				return pod
			}(),
			resourceSlices: apiSlices(
				makeSlice("slice1", gpuDevicePerContainerMemory("gpu0"), gpuDevicePerContainerMemory("gpu1")),
			),
			nodeAllocatableClaimAllocations: map[v1.ObjectReference]*resourceapi.AllocationResult{
				{Name: specialClaimInMemName, UID: "ext-claim-uid"}: {
					Devices: resourceapi.DeviceAllocationResult{
						Results: []resourceapi.DeviceRequestAllocationResult{
							{Request: "container-1-request-0", Driver: "dra.example.com", Pool: "pool1", Device: "gpu0"},
							{Request: "container-2-request-0", Driver: "dra.example.com", Pool: "pool1", Device: "gpu1"},
						},
					},
				},
			},
			extendedResourceRequestMappings: []v1.ContainerExtendedResourceRequest{
				{ContainerName: "c1", ResourceName: "example.com/gpu", RequestName: "container-1-request-0"},
				{ContainerName: "c2", ResourceName: "example.com/gpu", RequestName: "container-2-request-0"},
				{ContainerName: "init", ResourceName: "example.com/gpu", RequestName: "container-1-request-0"},
			},
			// The init container runs before c1 and c2, so the pod needs 2Gi at most.
			want: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
				},
				{
					ContainerName: "init",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
				},
				{
					ContainerName: "c1",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
				},
				{
					ContainerName: "c2",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
				},
			},
		},
		{
			// c1 uses an FPGA and a GPU. init1 reuses c1's GPU and needs one more GPU. init2 reuses c1's GPU.
			name: "Extended resource claim - multiple resources and init containers sharing requests",
			pod: func() *v1.Pod {
				pod := st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("test-uid").
					Containers([]v1.Container{
						{Name: "c1", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{"example.com/fpga": resource.MustParse("1"), "example.com/gpu": resource.MustParse("1")}}},
					}).
					Obj()
				pod.Spec.InitContainers = []v1.Container{
					{Name: "init1", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{"example.com/gpu": resource.MustParse("2")}}},
					{Name: "init2", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{"example.com/gpu": resource.MustParse("1")}}},
				}
				return pod
			}(),
			resourceSlices: apiSlices(
				makeSlice("slice1", gpuDevicePerContainerMemory("fpga0"), gpuDevicePerContainerMemory("gpu0"), gpuDevicePerContainerMemory("gpu1")),
			),
			nodeAllocatableClaimAllocations: map[v1.ObjectReference]*resourceapi.AllocationResult{
				{Name: specialClaimInMemName, UID: "ext-claim-uid"}: allocResults(
					requestResult("container-0-request-0", "gpu1"),
					requestResult("container-2-request-0", "fpga0"),
					requestResult("container-2-request-1", "gpu0"),
				),
			},
			extendedResourceRequestMappings: []v1.ContainerExtendedResourceRequest{
				{ContainerName: "c1", ResourceName: "example.com/fpga", RequestName: "container-2-request-0"},
				{ContainerName: "c1", ResourceName: "example.com/gpu", RequestName: "container-2-request-1"},
				{ContainerName: "init1", ResourceName: "example.com/gpu", RequestName: "container-2-request-1"},
				{ContainerName: "init1", ResourceName: "example.com/gpu", RequestName: "container-0-request-0"},
				{ContainerName: "init2", ResourceName: "example.com/gpu", RequestName: "container-2-request-1"},
			},
			// init1, init2 and c1 run one after another, so the pod needs 2Gi at most.
			want: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
				},
				{
					ContainerName: "init1",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
				},
				{
					ContainerName: "init2",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
				},
				{
					ContainerName: "c1",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
				},
			},
		},
		{
			name: "Init container overhead within the peak of the spec",
			pod: func() *v1.Pod {
				pod := st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("test-uid").
					Containers([]v1.Container{{Name: "c1", Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
						Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
					}}}).
					Obj()
				pod.Spec.InitContainers = []v1.Container{{Name: "init", Resources: v1.ResourceRequirements{
					Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
					Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
					Claims:   []v1.ResourceClaim{{Name: "claim1"}},
				}}}
				return pod
			}(),
			claims:         []*resourceapi.ResourceClaim{makeClaim("claim1", "claim1-uid")},
			resourceSlices: apiSlices(makeSlice("slice1", gpuDevicePerContainerMemory("gpu0"))),
			nodeAllocatableClaimAllocations: map[v1.ObjectReference]*resourceapi.AllocationResult{
				{Name: "claim1", UID: "claim1-uid"}: allocResult("pool1", "gpu0"),
			},
			// init needs 1Gi + 1Gi and c1 needs 2Gi, so the init container's overhead does not raise the
			// peak of the spec and the pod level entry is zero.
			want: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("0")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("0")},
				},
				{
					ContainerName: "init",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
				},
			},
		},
		{
			name: "Init container overhead above the peak of the spec requests and limits",
			pod: func() *v1.Pod {
				pod := st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("test-uid").
					Containers([]v1.Container{{Name: "c1", Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
						Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
					}}}).
					Obj()
				pod.Spec.InitContainers = []v1.Container{{Name: "init", Resources: v1.ResourceRequirements{
					Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("512Mi")},
					Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
					Claims:   []v1.ResourceClaim{{Name: "claim1"}},
				}}}
				return pod
			}(),
			claims:         []*resourceapi.ResourceClaim{makeClaim("claim1", "claim1-uid")},
			resourceSlices: apiSlices(makeSlice("slice1", gpuDevicePerContainerMemory("gpu0"))),
			nodeAllocatableClaimAllocations: map[v1.ObjectReference]*resourceapi.AllocationResult{
				{Name: "claim1", UID: "claim1-uid"}: allocResult("pool1", "gpu0"),
			},
			// The spec requests peak at c1 (1Gi) and the spec limits at init (2Gi). The overhead raises
			// the peak of the requests by 512Mi (512Mi + 1Gi) and of the limits by 1Gi (2Gi + 1Gi).
			want: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("512Mi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
				},
				{
					ContainerName: "init",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
				},
			},
		},
		{
			name: "Regular container overhead within the peak of the init container spec",
			pod: func() *v1.Pod {
				pod := st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("test-uid").
					Containers([]v1.Container{{Name: "c1", Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
						Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
						Claims:   []v1.ResourceClaim{{Name: "claim1"}},
					}}}).
					Obj()
				pod.Spec.InitContainers = []v1.Container{{Name: "init", Resources: v1.ResourceRequirements{
					Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("4Gi")},
					Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("4Gi")},
				}}}
				return pod
			}(),
			claims:         []*resourceapi.ResourceClaim{makeClaim("claim1", "claim1-uid")},
			resourceSlices: apiSlices(makeSlice("slice1", gpuDevicePerContainerMemory("gpu0"))),
			nodeAllocatableClaimAllocations: map[v1.ObjectReference]*resourceapi.AllocationResult{
				{Name: "claim1", UID: "claim1-uid"}: allocResult("pool1", "gpu0"),
			},
			// The init container's spec (4Gi) already covers c1 with its overhead (2Gi), but the pod
			// level entry must still cover the entry of the regular container.
			want: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
				},
				{
					ContainerName: "c1",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
				},
			},
		},
		{
			name:           "Invalid - Negative ConsumedCapacity",
			pod:            st.MakePod().Name("test-pod").Namespace(claimNameSpace).UID("test-uid").Containers([]v1.Container{{Name: "c1", Resources: v1.ResourceRequirements{Claims: []v1.ResourceClaim{{Name: "claim1"}}}}}).Obj(),
			claims:         []*resourceapi.ResourceClaim{makeClaim("claim1", "claim1-uid")},
			resourceSlices: apiSlices(makeSlice("slice1", cpuDeviceCapacity)),
			nodeAllocatableClaimAllocations: map[v1.ObjectReference]*resourceapi.AllocationResult{
				{Name: "claim1", UID: "claim1-uid"}: allocResult("pool1", "cpu0", map[resourceapi.QualifiedName]resource.Quantity{"dra.example.com/cpu": resource.MustParse("-8")}),
			},
			wantErr: true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			draManager := &mockDRAManager{
				claims:         tt.claims,
				resourceSlices: tt.resourceSlices,
			}

			pl := &DynamicResources{
				draManager: draManager,
			}

			claimNametoUID := make(map[string]types.UID)
			for _, claim := range tt.claims {
				claimNametoUID[claim.Name] = claim.UID
			}

			slices, _ := draManager.ResourceSlices().ListWithDeviceTaintRules()
			got, err := pl.buildNodeAllocatableDRAInfo(tt.pod, tt.nodeAllocatableClaimAllocations, claimNametoUID, tt.extendedResourceRequestMappings, nodeAllocatableSlicesByPool(slices))
			if (err != nil) != tt.wantErr {
				t.Errorf("buildNodeAllocatableDRAInfo() error = %v, wantErr %v", err, tt.wantErr)
				return
			}
			if err != nil {
				return
			}
			if diff := cmp.Diff(tt.want, got); diff != "" {
				t.Errorf(`buildNodeAllocatableDRAInfo() diff (-want +got):
%s`, diff)
			}
		})
	}
}

func TestPatchPodStatus(t *testing.T) {
	pod := st.MakePod().Name("test-pod").Namespace("test-ns").UID("pod-uid").Obj()
	cpu := v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")}
	memory := v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")}
	cpuAndMemory := v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("1Gi")}
	extendedClaim := &resourceapi.ResourceClaim{ObjectMeta: metav1.ObjectMeta{Name: "real-claim-name"}}
	extendedStatus := &v1.PodExtendedResourceClaimStatus{
		RequestMappings: []v1.ContainerExtendedResourceRequest{
			{ContainerName: "c1", ResourceName: "example.com/gpu", RequestName: "container-0-request-0"},
		},
		ResourceClaimName: "real-claim-name",
	}
	ownEntries := []v1.ExtraNodeAllocatableResource{
		{ContainerName: "", Requests: cpu, Limits: cpu},
		{ContainerName: "c1", Limits: cpu},
	}
	otherEntries := []v1.ExtraNodeAllocatableResource{
		{ContainerName: "", Requests: memory, Limits: memory},
		{ContainerName: "c2", Limits: memory},
	}
	// What Get returns for both plugins: DynamicResources sorts before OtherPlugin.
	allEntries := []v1.ExtraNodeAllocatableResource{
		{ContainerName: "", Requests: cpuAndMemory, Limits: cpuAndMemory},
		{ContainerName: "c1", Limits: cpu},
		{ContainerName: "c2", Limits: memory},
	}

	tests := []struct {
		name                               string
		assumedPodStatus                   v1.PodStatus
		finalExtraNodeAllocatableResources []v1.ExtraNodeAllocatableResource
		extendedClaim                      *resourceapi.ResourceClaim
		extendedClaimStatus                *v1.PodExtendedResourceClaimStatus
		otherPluginEntries                 []v1.ExtraNodeAllocatableResource
		otherPluginPersisted               bool
		wantPatch                          bool
		wantPatchedEntries                 []v1.ExtraNodeAllocatableResource
		wantExtendedStatusInPatch          bool
		wantPersisted                      []v1.ExtraNodeAllocatableResource
		setPatchError                      error
		wantStatus                         *fwk.Status
	}{
		{
			name:       "no node allocatable or extended resource claims for this pod",
			wantPatch:  false,
			wantStatus: nil,
		},
		{
			name:                      "extended resource claim status only",
			extendedClaim:             extendedClaim,
			extendedClaimStatus:       extendedStatus,
			wantPatch:                 true,
			wantExtendedStatusInPatch: true,
			wantStatus:                nil,
		},
		{
			name:                               "assumed pod status same as new status",
			assumedPodStatus:                   v1.PodStatus{ExtraNodeAllocatableResources: ownEntries},
			finalExtraNodeAllocatableResources: ownEntries,
			wantPatch:                          true,
			wantPatchedEntries:                 ownEntries,
			wantPersisted:                      ownEntries,
			wantStatus:                         nil,
		},
		{
			name:             "assumed pod status different from new status",
			assumedPodStatus: v1.PodStatus{ExtraNodeAllocatableResources: ownEntries},
			finalExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
				{ContainerName: "", Requests: cpuAndMemory, Limits: cpuAndMemory},
				{ContainerName: "c1", Limits: cpuAndMemory},
			},
			wantPatch:  false,
			wantStatus: statusError(klog.TODO(), errors.New("assumed pod status does not match calculated status to be patched")),
		},
		{
			name:                               "pod status patch error",
			assumedPodStatus:                   v1.PodStatus{ExtraNodeAllocatableResources: ownEntries},
			finalExtraNodeAllocatableResources: ownEntries,
			wantPatch:                          true,
			setPatchError:                      errors.New("inject patch error"),
			wantStatus:                         statusError(klog.TODO(), fmt.Errorf("updating pod test-ns/test-pod status: %w", errors.New("inject patch error"))),
		},
		{
			name:                               "extra node allocatable resources and extended resource claim status in a single patch",
			assumedPodStatus:                   v1.PodStatus{ExtraNodeAllocatableResources: ownEntries},
			finalExtraNodeAllocatableResources: ownEntries,
			extendedClaim:                      extendedClaim,
			extendedClaimStatus:                extendedStatus,
			wantPatch:                          true,
			wantPatchedEntries:                 ownEntries,
			wantExtendedStatusInPatch:          true,
			wantPersisted:                      ownEntries,
			wantStatus:                         nil,
		},
		{
			name:             "mismatch still fails when an extended resource claim exists",
			assumedPodStatus: v1.PodStatus{ExtraNodeAllocatableResources: ownEntries},
			finalExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
				{ContainerName: "", Requests: cpuAndMemory, Limits: cpuAndMemory},
				{ContainerName: "c1", Limits: cpuAndMemory},
			},
			extendedClaim:       extendedClaim,
			extendedClaimStatus: extendedStatus,
			wantPatch:           false,
			wantStatus:          statusError(klog.TODO(), errors.New("assumed pod status does not match calculated status to be patched")),
		},
		{
			name:                               "entries that another plugin persisted are kept",
			assumedPodStatus:                   v1.PodStatus{ExtraNodeAllocatableResources: allEntries},
			finalExtraNodeAllocatableResources: ownEntries,
			otherPluginEntries:                 otherEntries,
			otherPluginPersisted:               true,
			wantPatch:                          true,
			// The pod level entries of both plugins are added up.
			wantPatchedEntries: []v1.ExtraNodeAllocatableResource{
				{ContainerName: "", Requests: cpuAndMemory, Limits: cpuAndMemory},
				{ContainerName: "c2", Limits: memory},
				{ContainerName: "c1", Limits: cpu},
			},
			wantPersisted: allEntries,
		},
		{
			name:                               "entries that another plugin only recorded are left out",
			assumedPodStatus:                   v1.PodStatus{ExtraNodeAllocatableResources: allEntries},
			finalExtraNodeAllocatableResources: ownEntries,
			otherPluginEntries:                 otherEntries,
			wantPatch:                          true,
			wantPatchedEntries:                 ownEntries,
			wantPersisted:                      ownEntries,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx := context.Background()

			podToUpdate := pod.DeepCopy()
			podToUpdate.Status = *tt.assumedPodStatus.DeepCopy()

			fakeClient := fake.NewSimpleClientset(podToUpdate)
			fts := feature.NewSchedulerFeaturesFromGates(utilfeature.DefaultFeatureGate)
			fts.EnableDRANodeAllocatableResources = true
			pl := &DynamicResources{
				clientset: fakeClient,
				fts:       fts,
			}
			if tt.setPatchError != nil {
				fakeClient.PrependReactor("patch", "pods", func(action clienttesting.Action) (handled bool, ret runtime.Object, err error) {
					return true, nil, tt.setPatchError
				})
			}
			state := &stateData{
				claims:                        newClaimStore(nil, tt.extendedClaim, nil),
				nodeAllocations:               make(map[string]nodeAllocation),
				extraNodeAllocatableResources: framework.NewExtraNodeAllocatableResourcesState(),
			}
			if tt.extendedClaimStatus != nil {
				state.nodeAllocations["node1"] = nodeAllocation{
					containerResourceRequestMappings: tt.extendedClaimStatus.RequestMappings,
				}
			}
			if len(tt.finalExtraNodeAllocatableResources) > 0 {
				state.extraNodeAllocatableResources.Set("node1", Name, tt.finalExtraNodeAllocatableResources)
			}
			if len(tt.otherPluginEntries) > 0 {
				state.extraNodeAllocatableResources.Set("node1", "OtherPlugin", tt.otherPluginEntries)
				if tt.otherPluginPersisted {
					if err := state.extraNodeAllocatableResources.UpdatePersisted("node1", "OtherPlugin", func([]v1.ExtraNodeAllocatableResource) error { return nil }); err != nil {
						t.Fatal(err)
					}
				}
			}
			status := pl.patchPodStatus(ctx, podToUpdate, "node1", state)

			if tt.wantStatus != nil && status != nil {
				if tt.wantStatus.Code() != status.Code() {
					t.Errorf("patchPodStatus() status code = %v, want %v", status.Code(), tt.wantStatus.Code())
				}
				if tt.wantStatus.AsError().Error() != status.AsError().Error() {
					t.Errorf("patchPodStatus() status error = %v, want %v", status.AsError().Error(), tt.wantStatus.AsError().Error())
				}
			} else if tt.wantStatus != status {
				t.Errorf("patchPodStatus() status = %v, want %v", status, tt.wantStatus)
			}

			actions := fakeClient.Actions()
			patchCount := 0
			var patchBody []byte
			for _, action := range actions {
				if action.Matches("patch", "pods") && action.GetSubresource() == "status" {
					patchCount++
					patchBody = action.(clienttesting.PatchAction).GetPatch()
				}
			}
			gotPatch := patchCount > 0

			if gotPatch != tt.wantPatch {
				t.Errorf("patchPodStatus() gotPatch = %v (count=%d), want %v", gotPatch, patchCount, tt.wantPatch)
			}
			if tt.wantPatch && patchCount != 1 {
				t.Errorf("patchPodStatus() patchCount = %d, want 1", patchCount)
			}
			if tt.wantPatch && tt.setPatchError == nil {
				var patch struct {
					Status v1.PodStatus `json:"status"`
				}
				if err := json.Unmarshal(patchBody, &patch); err != nil {
					t.Fatalf("decode patch %s: %v", patchBody, err)
				}
				if diff := cmp.Diff(tt.wantPatchedEntries, patch.Status.ExtraNodeAllocatableResources); diff != "" {
					t.Errorf("patched extraNodeAllocatableResources mismatch (-want +got):\n%s", diff)
				}
				if got := patch.Status.ExtendedResourceClaimStatus != nil; got != tt.wantExtendedStatusInPatch {
					t.Errorf("patch %s has extendedResourceClaimStatus = %v, want %v", patchBody, got, tt.wantExtendedStatusInPatch)
				}
			}
			if diff := cmp.Diff(tt.wantPersisted, state.extraNodeAllocatableResources.GetPersisted("node1")); diff != "" {
				t.Errorf("GetPersisted() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestClearNodeAllocatableResourceClaimStatus(t *testing.T) {
	pod := st.MakePod().Name("test-pod").Namespace("test-ns").UID("pod-uid").Obj()
	pod.Status.ExtraNodeAllocatableResources = []v1.ExtraNodeAllocatableResource{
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

	fakeClient := fake.NewSimpleClientset(pod)
	pl := &DynamicResources{
		clientset: fakeClient,
		fts:       feature.NewSchedulerFeaturesFromGates(utilfeature.DefaultFeatureGate),
	}

	if err := pl.clearExtraNodeAllocatableResources(context.Background(), pod); err != nil {
		t.Fatalf("clearExtraNodeAllocatableResources() error: %v", err)
	}

	gotPatch := false
	for _, action := range fakeClient.Actions() {
		if action.Matches("patch", "pods") && action.GetSubresource() == "status" {
			gotPatch = true
			patchAction := action.(clienttesting.PatchAction)
			if patchAction.GetPatchType() != types.MergePatchType {
				t.Errorf("patch type = %q, want %q", patchAction.GetPatchType(), types.MergePatchType)
			}
			wantPatch := `{"metadata":{"uid":"pod-uid"},"status":{"extraNodeAllocatableResources":[]}}`
			if diff := cmp.Diff(wantPatch, string(patchAction.GetPatch())); diff != "" {
				t.Errorf("clear patch mismatch (-want +got):\n%s", diff)
			}
			break
		}
	}
	if !gotPatch {
		t.Error("clearExtraNodeAllocatableResources() sent no pod status patch")
	}
}

func TestNodeFitsNativeResources(t *testing.T) {
	tests := []struct {
		name       string
		podRequest *framework.Resource
		nodeInfo   *framework.NodeInfo
		wantStatus *fwk.Status
	}{
		{
			name:       "empty pod request",
			podRequest: &framework.Resource{},
			nodeInfo:   framework.NewNodeInfo(),
			wantStatus: nil,
		},
		{
			name: "sufficient cpu and memory",
			podRequest: &framework.Resource{
				MilliCPU: 1000,
				Memory:   1024 * 1024 * 1024,
			},
			nodeInfo: func() *framework.NodeInfo {
				ni := framework.NewNodeInfo()
				ni.SetNode(st.MakeNode().Name("test-node").Capacity(map[v1.ResourceName]string{
					v1.ResourceCPU:    "2000m",
					v1.ResourceMemory: "2Gi",
				}).Obj())
				return ni
			}(),
			wantStatus: nil,
		},
		{
			name: "insufficient cpu",
			podRequest: &framework.Resource{
				MilliCPU: 3000,
			},
			nodeInfo: func() *framework.NodeInfo {
				ni := framework.NewNodeInfo()
				ni.SetNode(st.MakeNode().Name("test-node").Capacity(map[v1.ResourceName]string{
					v1.ResourceCPU: "2000m",
				}).Obj())
				return ni
			}(),
			wantStatus: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `Insufficient cpu`),
		},
		{
			name: "insufficient memory",
			podRequest: &framework.Resource{
				Memory: 3 * 1024 * 1024 * 1024,
			},
			nodeInfo: func() *framework.NodeInfo {
				existigPod := v1.Pod{
					Spec: v1.PodSpec{
						Containers: []v1.Container{
							{
								Resources: v1.ResourceRequirements{
									Requests: v1.ResourceList{
										v1.ResourceMemory: resource.MustParse("4Gi"),
									},
								},
							},
						},
					},
				}
				ni := framework.NewNodeInfo(&existigPod)
				ni.SetNode(st.MakeNode().Name("test-node").Capacity(map[v1.ResourceName]string{
					v1.ResourceMemory: "5Gi",
				}).Obj())
				return ni
			}(),
			wantStatus: fwk.NewStatus(fwk.Unschedulable, `Insufficient memory`),
		},
		{
			name: "sufficient hugepages",
			podRequest: &framework.Resource{
				ScalarResources: map[v1.ResourceName]int64{
					hugePages2Mi: 1,
					hugePages1Gi: 2,
				},
			},
			nodeInfo: func() *framework.NodeInfo {
				ni := framework.NewNodeInfo()
				ni.SetNode(st.MakeNode().Name("test-node").Capacity(map[v1.ResourceName]string{
					hugePages2Mi: "1",
					hugePages1Gi: "2",
				}).Obj())
				return ni
			}(),
			wantStatus: nil,
		},
		{
			name: "insufficient hugepages 2Mi",
			podRequest: &framework.Resource{
				ScalarResources: map[v1.ResourceName]int64{
					hugePages2Mi: 2,
				},
			},
			nodeInfo: func() *framework.NodeInfo {
				ni := framework.NewNodeInfo()
				ni.SetNode(st.MakeNode().Name("test-node").Capacity(map[v1.ResourceName]string{
					hugePages2Mi: "1",
				}).Obj())
				return ni
			}(),
			wantStatus: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `Insufficient hugepages-2Mi`),
		},
		{
			name: "insufficient hugepages 1Gi",
			podRequest: &framework.Resource{
				ScalarResources: map[v1.ResourceName]int64{
					hugePages1Gi: 3,
				},
			},
			nodeInfo: func() *framework.NodeInfo {
				ni := framework.NewNodeInfo()
				ni.SetNode(st.MakeNode().Name("test-node").Capacity(map[v1.ResourceName]string{
					hugePages1Gi: "2",
				}).Obj())
				return ni
			}(),
			wantStatus: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `Insufficient hugepages-1Gi`),
		},
		{
			name: "all resources sufficient",
			podRequest: &framework.Resource{
				MilliCPU: 1000,
				Memory:   1024 * 1024 * 1024,
				ScalarResources: map[v1.ResourceName]int64{
					hugePages2Mi: 1,
				},
			},
			nodeInfo: func() *framework.NodeInfo {
				ni := framework.NewNodeInfo()
				ni.SetNode(st.MakeNode().Name("test-node").Capacity(map[v1.ResourceName]string{
					v1.ResourceCPU:    "2000m",
					v1.ResourceMemory: "2Gi",
					hugePages2Mi:      "1",
				}).Obj())
				return ni
			}(),
			wantStatus: nil,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			pl := &DynamicResources{}
			status := pl.nodeFitsResources(tt.nodeInfo, tt.podRequest)
			if diff := cmp.Diff(tt.wantStatus, status, cmp.Comparer(func(a, b *fwk.Status) bool {
				if a == nil && b == nil {
					return true
				}
				if a == nil || b == nil {
					return false
				}
				if a.Code() != b.Code() {
					return false
				}
				// Only compare reasons if the code is Unschedulable
				if a.Code() == fwk.Unschedulable {
					return cmp.Diff(a.Reasons(), b.Reasons()) == ""
				}
				return true
			})); diff != "" {
				t.Errorf(`nodeFitsNativeResources() diff (-want +got):
%s`, diff)
			}
		})
	}
}

func TestValidatePodLevelResourcesCoverDRA(t *testing.T) {
	tests := []struct {
		name                          string
		pod                           *v1.Pod
		extraNodeAllocatableResources []v1.ExtraNodeAllocatableResource
		disableFixInitContainerLimits bool

		wantStatusCode   fwk.Code
		wantErrorMessage string
	}{
		{
			name: "PodLevelResources enabled, no pod resources set",
			pod: st.MakePod().Name("test-pod").
				Containers([]v1.Container{{
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("1"),
							v1.ResourceMemory: resource.MustParse("1Gi"),
						},
						Claims: []v1.ResourceClaim{{Name: "dra-claim"}},
					},
				}}).
				Obj(),
			extraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("500m"), v1.ResourceMemory: resource.MustParse("512Mi")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("500m"), v1.ResourceMemory: resource.MustParse("512Mi")},
				},
			},
			wantStatusCode: fwk.Success,
		},
		{
			name: "PodLevel resources sufficient",
			pod: st.MakePod().Name("test-pod").
				Resources(v1.ResourceRequirements{
					Requests: v1.ResourceList{
						v1.ResourceCPU:    resource.MustParse("2"),
						v1.ResourceMemory: resource.MustParse("2Gi"),
					},
				}).
				Containers([]v1.Container{{
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("1"),
							v1.ResourceMemory: resource.MustParse("1Gi"),
						},
						Claims: []v1.ResourceClaim{{Name: "dra-claim"}},
					},
				}}).
				Obj(),
			extraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("500m"), v1.ResourceMemory: resource.MustParse("512Mi")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("500m"), v1.ResourceMemory: resource.MustParse("512Mi")},
				},
			},
			wantStatusCode: fwk.Success,
		},
		{
			name: "PodLevel insufficient for one of the resource",
			pod: st.MakePod().Name("test-pod").
				Resources(v1.ResourceRequirements{
					Requests: v1.ResourceList{
						v1.ResourceCPU:    resource.MustParse("1"),
						v1.ResourceMemory: resource.MustParse("2Gi"),
					},
				}).
				Containers([]v1.Container{{
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("800m"),
							v1.ResourceMemory: resource.MustParse("1Gi"),
						},
						Claims: []v1.ResourceClaim{{Name: "dra-claim"}},
					},
				}}).
				Obj(),
			extraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("300m"), v1.ResourceMemory: resource.MustParse("512Mi")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("300m"), v1.ResourceMemory: resource.MustParse("512Mi")},
				},
			},
			wantStatusCode:   fwk.UnschedulableAndUnresolvable,
			wantErrorMessage: "pod level request for cpu is insufficient to cover the aggregated container and node-allocatable DRA requests",
		},
		{
			name: "PodLevel insufficient for multiple resources",
			pod: st.MakePod().Name("test-pod").
				Resources(v1.ResourceRequirements{
					Requests: v1.ResourceList{
						v1.ResourceCPU:    resource.MustParse("1"),
						v1.ResourceMemory: resource.MustParse("1Gi"),
					},
				}).
				Containers([]v1.Container{{
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("1100m"),
							v1.ResourceMemory: resource.MustParse("1100Mi"),
						},
						Claims: []v1.ResourceClaim{{Name: "dra-claim"}},
					},
				}}).
				Obj(),
			extraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("100m"), v1.ResourceMemory: resource.MustParse("100Mi")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("100m"), v1.ResourceMemory: resource.MustParse("100Mi")},
				},
			},
			wantStatusCode:   fwk.UnschedulableAndUnresolvable,
			wantErrorMessage: "insufficient to cover the aggregated container and node-allocatable DRA requests",
		},
		{
			name: "PodLevel resources sufficient with overheads",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("4"),
							v1.ResourceMemory: resource.MustParse("3Gi"),
						},
					},
					Containers: []v1.Container{
						{
							Name: "c1",
							Resources: v1.ResourceRequirements{
								Requests: v1.ResourceList{
									v1.ResourceCPU:    resource.MustParse("1"),
									v1.ResourceMemory: resource.MustParse("1Gi"),
								},
								Claims: []v1.ResourceClaim{{Name: "dra-claim"}},
							},
						},
					},
					Overhead: v1.ResourceList{
						v1.ResourceCPU:    resource.MustParse("500m"),
						v1.ResourceMemory: resource.MustParse("512Mi"),
					},
				},
			},
			extraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("1Gi")},
					Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("1"), v1.ResourceMemory: resource.MustParse("1Gi")},
				},
			},
			wantStatusCode: fwk.Success,
		},
		{
			name: "PodLevel resources sufficient with DRA Overhead",
			pod: st.MakePod().Name("test-pod").
				Resources(v1.ResourceRequirements{
					Requests: v1.ResourceList{
						v1.ResourceCPU:    resource.MustParse("2"),
						v1.ResourceMemory: resource.MustParse("3Gi"), // Container (1Gi) + DRA flat pod overhead (1Gi) + DRA container overhead (1Gi) = 3Gi
					},
				}).
				Containers([]v1.Container{{
					Name: "c1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("1"),
							v1.ResourceMemory: resource.MustParse("1Gi"),
						},
						Claims: []v1.ResourceClaim{{Name: "dra-claim"}},
					},
				}}).
				Obj(),
			extraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
				},
				{
					ContainerName: "c1",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
				},
			},
			wantStatusCode: fwk.Success,
		},
		{
			name: "PodLevel resources insufficient with DRA Overhead",
			pod: st.MakePod().Name("test-pod").
				Resources(v1.ResourceRequirements{
					Requests: v1.ResourceList{
						v1.ResourceCPU:    resource.MustParse("2"),
						v1.ResourceMemory: resource.MustParse("2Gi"), // Container (1Gi) + DRA flat pod overhead (1Gi) + DRA container overhead (1Gi) = 3Gi > 2Gi
					},
				}).
				Containers([]v1.Container{{
					Name: "c1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU:    resource.MustParse("1"),
							v1.ResourceMemory: resource.MustParse("1Gi"),
						},
						Claims: []v1.ResourceClaim{{Name: "dra-claim"}},
					},
				}}).
				Obj(),
			extraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
				},
				{
					ContainerName: "c1",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
				},
			},
			wantStatusCode:   fwk.UnschedulableAndUnresolvable,
			wantErrorMessage: "pod level request for memory is insufficient to cover the aggregated container and node-allocatable DRA requests",
		},
		{
			name: "PodLevel limits cover DRA",
			pod: st.MakePod().Name("test-pod").
				Resources(v1.ResourceRequirements{
					Limits: v1.ResourceList{
						v1.ResourceMemory: resource.MustParse("2Gi"),
					},
				}).
				Containers([]v1.Container{{
					Name: "c1",
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("1Gi"),
						},
						Claims: []v1.ResourceClaim{{Name: "dra-claim"}},
					},
				}}).
				Obj(),
			extraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("512Mi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("512Mi")},
				},
				{
					ContainerName: "c1",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("512Mi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("512Mi")},
				},
			},
			wantStatusCode: fwk.Success,
		},
		{
			name: "PodLevel limits does not cover DRA",
			pod: st.MakePod().Name("test-pod").
				Resources(v1.ResourceRequirements{
					Limits: v1.ResourceList{
						v1.ResourceMemory: resource.MustParse("2Gi"),
					},
				}).
				Containers([]v1.Container{{
					Name: "c1",
					Resources: v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("1.5Gi"),
						},
						Claims: []v1.ResourceClaim{{Name: "dra-claim"}},
					},
				}}).
				Obj(),
			extraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
				},
				{
					ContainerName: "c1",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
				},
			},
			wantStatusCode:   fwk.UnschedulableAndUnresolvable,
			wantErrorMessage: "pod level limit for memory is insufficient to cover the limit and DRA overhead for container c1",
		},
		{
			name: "PodLevel limits overcommitted but individual container limits with DRA covered by pod level limits",
			pod: st.MakePod().Name("test-pod").
				Resources(v1.ResourceRequirements{
					Limits: v1.ResourceList{
						v1.ResourceMemory: resource.MustParse("4Gi"),
					},
				}).
				Containers([]v1.Container{
					{
						Name: "c1",
						Resources: v1.ResourceRequirements{
							Limits: v1.ResourceList{
								v1.ResourceMemory: resource.MustParse("3Gi"),
							},
						},
					},
					{
						Name: "c2",
						Resources: v1.ResourceRequirements{
							Limits: v1.ResourceList{
								v1.ResourceMemory: resource.MustParse("3Gi"),
							},
						},
					},
				}).
				Obj(),
			wantStatusCode: fwk.Success,
		},
		{
			// c1 and c2 each use their own device of the same claim. Each container's limit plus its own 1Gi
			// fits the pod-level limit. Giving each container both devices would charge each of them 2Gi.
			name: "PodLevel limits cover container limits with devices of one claim for different containers",
			pod: st.MakePod().Name("test-pod").
				Resources(v1.ResourceRequirements{Limits: v1.ResourceList{v1.ResourceMemory: resource.MustParse("4Gi")}}).
				Containers([]v1.Container{
					{Name: "c1", Resources: v1.ResourceRequirements{Limits: v1.ResourceList{v1.ResourceMemory: resource.MustParse("3Gi")}}},
					{Name: "c2", Resources: v1.ResourceRequirements{Limits: v1.ResourceList{v1.ResourceMemory: resource.MustParse("3Gi")}}},
				}).
				Obj(),
			extraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("2Gi")},
				},
				{
					ContainerName: "c1",
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
				},
				{
					ContainerName: "c2",
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
				},
			},
			wantStatusCode: fwk.Success,
		},
		{
			name: "PodLevel limits does not cover init container limit and DRA overhead",
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("2Gi"),
						},
					},
					InitContainers: []v1.Container{{
						Name: "init-1",
						Resources: v1.ResourceRequirements{
							Limits: v1.ResourceList{
								v1.ResourceMemory: resource.MustParse("1.5Gi"),
							},
							Claims: []v1.ResourceClaim{{Name: "dra-claim"}},
						},
					}},
					Containers: []v1.Container{{
						Name: "c1",
						Resources: v1.ResourceRequirements{
							Limits: v1.ResourceList{
								v1.ResourceMemory: resource.MustParse("1Gi"),
							},
						},
					}},
				},
			},
			extraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
				},
				{
					ContainerName: "init-1",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
				},
			},
			wantStatusCode:   fwk.UnschedulableAndUnresolvable,
			wantErrorMessage: "pod level limit for memory is insufficient to cover the limit and DRA overhead for container init-1",
		},
		{
			name:                          "PodLevel limits does not cover init container limit and DRA overhead when PodLevelResourcesFixInitContainerLimits is disabled",
			disableFixInitContainerLimits: true,
			pod: &v1.Pod{
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Limits: v1.ResourceList{
							v1.ResourceMemory: resource.MustParse("2Gi"),
						},
					},
					InitContainers: []v1.Container{{
						Name: "init-1",
						Resources: v1.ResourceRequirements{
							Limits: v1.ResourceList{
								v1.ResourceMemory: resource.MustParse("1.5Gi"),
							},
							Claims: []v1.ResourceClaim{{Name: "dra-claim"}},
						},
					}},
					Containers: []v1.Container{{
						Name: "c1",
						Resources: v1.ResourceRequirements{
							Limits: v1.ResourceList{
								v1.ResourceMemory: resource.MustParse("1Gi"),
							},
						},
					}},
				},
			},
			extraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
				},
				{
					ContainerName: "init-1",
					Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
				},
			},
			wantStatusCode: fwk.Success,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			pl := &DynamicResources{
				fts: feature.Features{
					EnablePodLevelResources:                       true,
					EnablePodLevelResourcesFixInitContainerLimits: !tt.disableFixInitContainerLimits,
				},
			}
			tt.pod.Status.ExtraNodeAllocatableResources = tt.extraNodeAllocatableResources
			gotStatus := pl.validatePodLevelResourcesCoverDRA(tt.pod)
			if diff := cmp.Diff(tt.wantStatusCode, gotStatus.Code()); diff != "" {
				t.Errorf("validatePodLevelResourcesCoverDRA() returned diff (-want +got):\n%s", diff)
			}
			if tt.wantStatusCode != fwk.Success && tt.wantErrorMessage != "" {
				if !strings.Contains(gotStatus.Message(), tt.wantErrorMessage) {
					t.Errorf("validatePodLevelResourcesCoverDRA() returned error %q, want it to contain %q", gotStatus.Message(), tt.wantErrorMessage)
				}
			}
		})
	}
}

func TestNodeAllocatableResourcesIgnoresObsoletePoolGeneration(t *testing.T) {
	const (
		ns       = "test-ns"
		driverA  = "driver-a.example.com"
		driverB  = "driver-b.example.com"
		poolName = "worker-1"
		devName  = "dev-0"
	)

	makeSlice := func(name, driver, pool string, generation, sliceCount int64, devices ...resourceapi.Device) *resourceapi.ResourceSlice {
		return &resourceapi.ResourceSlice{
			ObjectMeta: metav1.ObjectMeta{Name: name},
			Spec: resourceapi.ResourceSliceSpec{
				Driver:   driver,
				NodeName: new(pool),
				Pool: resourceapi.ResourcePool{
					Name:               pool,
					Generation:         generation,
					ResourceSliceCount: sliceCount,
				},
				Devices: devices,
			},
		}
	}

	mappedMemDevice := func(name, mem string) resourceapi.Device {
		return resourceapi.Device{
			Name: name,
			NodeAllocatableResources: map[v1.ResourceName]resourceapi.NodeAllocatableResource{
				v1.ResourceMemory: {
					Mapping: &resourceapi.NodeAllocatableMapping{
						DeviceMultiplier: new(resource.MustParse(mem)),
					},
				},
			},
		}
	}

	plainDevice := func(name string) resourceapi.Device {
		return resourceapi.Device{Name: name}
	}

	assertDeviceMem := func(t *testing.T, byPool map[string][]*draapi.ResourceSlice, driver, device, want string) {
		t.Helper()
		res := &resourceapi.DeviceRequestAllocationResult{Driver: driver, Pool: poolName, Device: device}
		dev := nodeAllocatableDevice(byPool, res)
		if want == "" {
			if dev != nil {
				t.Fatalf("expected nil device for %s/%s, got %+v", driver, device, dev)
			}
			return
		}
		if dev == nil {
			t.Fatalf("expected device %s/%s with %s, got nil", driver, device, want)
		}
		got := dev.NodeAllocatableResources[v1.ResourceMemory].Mapping.DeviceMultiplier
		if got == nil || !got.Equal(resource.MustParse(want)) {
			t.Fatalf("device %s/%s memory multiplier = %v, want %s", driver, device, got, want)
		}
	}

	t.Run("nodeAllocatableSlicesByPool", func(t *testing.T) {
		oldGenMapped := makeSlice("a-gen1", driverA, poolName, 1, 1, mappedMemDevice(devName, "1Gi"))
		newGenUpdated := makeSlice("a-gen2", driverA, poolName, 2, 1, mappedMemDevice(devName, "4Gi"))
		newGenRemoved := makeSlice("a-gen2-plain", driverA, poolName, 2, 1, plainDevice(devName))
		newGenMultiA := makeSlice("a-gen2-0", driverA, poolName, 2, 2, mappedMemDevice("dev-0", "2Gi"))
		newGenMultiB := makeSlice("a-gen2-1", driverA, poolName, 2, 2, mappedMemDevice("dev-1", "3Gi"))
		driverAHighPlain := makeSlice("a-gen5-plain", driverA, poolName, 5, 1, plainDevice(devName))
		driverBLowMapped := makeSlice("b-gen1-mapped", driverB, poolName, 1, 1, mappedMemDevice(devName, "2Gi"))

		gen1Complete4Gi := makeSlice("a-gen1-4gi", driverA, poolName, 1, 1, mappedMemDevice("dev-0", "4Gi"))
		gen2PartialOther := makeSlice("a-gen2-partial-other", driverA, poolName, 2, 2, mappedMemDevice("dev-1", "2Gi"))
		gen2SecondOther := makeSlice("a-gen2-second-other", driverA, poolName, 2, 2, mappedMemDevice("dev-2", "1Gi"))
		gen2PartialUpdated := makeSlice("a-gen2-partial-updated", driverA, poolName, 2, 2, mappedMemDevice("dev-0", "8Gi"))
		gen2PartialRemoved := makeSlice("a-gen2-partial-removed", driverA, poolName, 2, 2, plainDevice("dev-0"))

		tests := []struct {
			name    string
			slices  []*resourceapi.ResourceSlice
			wantMem map[string]string // "driver/device" -> expected memory or "" for nil
		}{
			{
				name:    "updated mapping old-then-new",
				slices:  []*resourceapi.ResourceSlice{oldGenMapped, newGenUpdated},
				wantMem: map[string]string{driverA + "/dev-0": "4Gi"},
			},
			{
				name:    "updated mapping new-then-old",
				slices:  []*resourceapi.ResourceSlice{newGenUpdated, oldGenMapped},
				wantMem: map[string]string{driverA + "/dev-0": "4Gi"},
			},
			{
				name:    "removed mapping old-then-new",
				slices:  []*resourceapi.ResourceSlice{oldGenMapped, newGenRemoved},
				wantMem: map[string]string{driverA + "/dev-0": ""},
			},
			{
				name:    "removed mapping new-then-old",
				slices:  []*resourceapi.ResourceSlice{newGenRemoved, oldGenMapped},
				wantMem: map[string]string{driverA + "/dev-0": ""},
			},
			{
				name:    "complete multi-slice latest generation drops obsolete generation",
				slices:  []*resourceapi.ResourceSlice{oldGenMapped, newGenMultiA, newGenMultiB},
				wantMem: map[string]string{driverA + "/dev-0": "2Gi", driverA + "/dev-1": "3Gi"},
			},
			{
				name:    "different drivers sharing pool name keep independent generations",
				slices:  []*resourceapi.ResourceSlice{driverAHighPlain, driverBLowMapped},
				wantMem: map[string]string{driverA + "/dev-0": "", driverB + "/dev-0": "2Gi"},
			},
			{
				name:    "incomplete multi-slice generation keeps older slice (old-then-new)",
				slices:  []*resourceapi.ResourceSlice{gen1Complete4Gi, gen2PartialOther},
				wantMem: map[string]string{driverA + "/dev-0": "4Gi", driverA + "/dev-1": "2Gi"},
			},
			{
				name:    "incomplete multi-slice generation keeps older slice (new-then-old)",
				slices:  []*resourceapi.ResourceSlice{gen2PartialOther, gen1Complete4Gi},
				wantMem: map[string]string{driverA + "/dev-0": "4Gi", driverA + "/dev-1": "2Gi"},
			},
			{
				name:    "completing multi-slice generation drops older slice",
				slices:  []*resourceapi.ResourceSlice{gen1Complete4Gi, gen2PartialOther, gen2SecondOther},
				wantMem: map[string]string{driverA + "/dev-0": "", driverA + "/dev-1": "2Gi", driverA + "/dev-2": "1Gi"},
			},
			{
				name:    "incomplete multi-slice generation prefers newer updated device (old-then-new)",
				slices:  []*resourceapi.ResourceSlice{gen1Complete4Gi, gen2PartialUpdated},
				wantMem: map[string]string{driverA + "/dev-0": "8Gi"},
			},
			{
				name:    "incomplete multi-slice generation prefers newer updated device (new-then-old)",
				slices:  []*resourceapi.ResourceSlice{gen2PartialUpdated, gen1Complete4Gi},
				wantMem: map[string]string{driverA + "/dev-0": "8Gi"},
			},
			{
				name:    "incomplete multi-slice generation prefers newer removed mapping (old-then-new)",
				slices:  []*resourceapi.ResourceSlice{gen1Complete4Gi, gen2PartialRemoved},
				wantMem: map[string]string{driverA + "/dev-0": ""},
			},
			{
				name:    "incomplete multi-slice generation prefers newer removed mapping (new-then-old)",
				slices:  []*resourceapi.ResourceSlice{gen2PartialRemoved, gen1Complete4Gi},
				wantMem: map[string]string{driverA + "/dev-0": ""},
			},
		}

		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				byPool := nodeAllocatableSlicesByPool(apiSlices(tc.slices...))
				for key, want := range tc.wantMem {
					driver, device, _ := strings.Cut(key, "/")
					assertDeviceMem(t, byPool, driver, device, want)
					alloc := &resourceapi.AllocationResult{
						Devices: resourceapi.DeviceAllocationResult{
							Results: []resourceapi.DeviceRequestAllocationResult{
								{Driver: driver, Pool: poolName, Device: device},
							},
						},
					}
					if got := allocationHasNodeAllocatableMapping(alloc, byPool); got != (want != "") {
						t.Fatalf("allocationHasNodeAllocatableMapping(%s) = %v, want %v", key, got, want != "")
					}
				}
			})
		}
	})

	t.Run("PreFilter and Filter", func(t *testing.T) {
		class := &resourceapi.DeviceClass{ObjectMeta: metav1.ObjectMeta{Name: "gpu-class"}}
		claim := &resourceapi.ResourceClaim{
			ObjectMeta: metav1.ObjectMeta{Name: "my-claim", Namespace: ns, UID: "claim-uid-1"},
			Spec: resourceapi.ResourceClaimSpec{
				Devices: resourceapi.DeviceClaim{
					Requests: []resourceapi.DeviceRequest{{
						Name: "req-0",
						Exactly: &resourceapi.ExactDeviceRequest{
							DeviceClassName: class.Name,
							AllocationMode:  resourceapi.DeviceAllocationModeExactCount,
							Count:           1,
						},
					}},
				},
			},
		}
		pod := st.MakePod().Name("test-pod").Namespace(ns).UID("pod-uid-1").
			PodResourceClaims(v1.PodResourceClaim{Name: "claim-ref", ResourceClaimName: new(claim.Name)}).
			Containers([]v1.Container{{
				Name:      "c1",
				Resources: v1.ResourceRequirements{Claims: []v1.ResourceClaim{{Name: "claim-ref"}}},
			}}).Obj()

		runPreFilterAndFilter := func(t *testing.T, testClaim *resourceapi.ResourceClaim, slices []*resourceapi.ResourceSlice, node *v1.Node) (*fwk.Status, []v1.ExtraNodeAllocatableResource) {
			t.Helper()
			pl := &DynamicResources{
				fts:      feature.Features{EnableDRANodeAllocatableResources: true},
				celCache: cel.NewCache(10, cel.Features{}),
				draManager: &mockDRAManager{
					claims:         []*resourceapi.ResourceClaim{testClaim},
					resourceSlices: apiSlices(slices...),
					deviceClasses:  []*resourceapi.DeviceClass{class},
				},
			}
			nodeInfo := framework.NewNodeInfo()
			nodeInfo.SetNode(node)
			cs := framework.NewCycleState()
			if _, preStatus := pl.PreFilter(context.Background(), cs, pod, []fwk.NodeInfo{nodeInfo}); !preStatus.IsSuccess() {
				t.Fatalf("PreFilter unexpectedly failed: %v", preStatus)
			}
			filterStatus := pl.Filter(context.Background(), cs, pod, nodeInfo)
			return filterStatus, framework.GetOrCreateExtraNodeAllocatableResourcesState(cs).Get(node.Name)
		}

		old1Gi := makeSlice("slice-gen1", driverA, poolName, 1, 1, mappedMemDevice(devName, "1Gi"))
		old4Gi := makeSlice("slice-gen1-4gi", driverA, poolName, 1, 1, mappedMemDevice(devName, "4Gi"))
		new4Gi := makeSlice("slice-gen2", driverA, poolName, 2, 1, mappedMemDevice(devName, "4Gi"))
		newPlain := makeSlice("slice-gen2-plain", driverA, poolName, 2, 1, plainDevice(devName))
		newPartialOther := makeSlice("slice-gen2-0", driverA, poolName, 2, 2, plainDevice("dev-1"))

		smallNode := st.MakeNode().Name(poolName).
			Capacity(map[v1.ResourceName]string{v1.ResourceCPU: "4", v1.ResourceMemory: "2Gi"}).
			DeclaredFeatures([]string{dranodeallocatableresources.DRANodeAllocatableResourcesFeature}).Obj()
		largeNode := st.MakeNode().Name(poolName).
			Capacity(map[v1.ResourceName]string{v1.ResourceCPU: "4", v1.ResourceMemory: "8Gi"}).
			DeclaredFeatures([]string{dranodeallocatableresources.DRANodeAllocatableResourcesFeature}).Obj()
		nodeWithoutFeature := st.MakeNode().Name(poolName).
			Capacity(map[v1.ResourceName]string{v1.ResourceCPU: "4", v1.ResourceMemory: "2Gi"}).Obj()

		t.Run("enforces newer generation memory demand", func(t *testing.T) {
			status, _ := runPreFilterAndFilter(t, claim, []*resourceapi.ResourceSlice{old1Gi, new4Gi}, smallNode)
			if status.Code() != fwk.UnschedulableAndUnresolvable || !strings.Contains(status.Message(), "Insufficient memory") {
				t.Fatalf("expected Insufficient memory from gen2 4Gi > 2Gi, got code=%v msg=%q", status.Code(), status.Message())
			}

			status, extra := runPreFilterAndFilter(t, claim, []*resourceapi.ResourceSlice{old1Gi, new4Gi}, largeNode)
			if !status.IsSuccess() {
				t.Fatalf("expected Filter success on 8Gi node, got %v", status)
			}
			wantExtra := []v1.ExtraNodeAllocatableResource{
				{
					Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("4Gi")},
					Limits:   v1.ResourceList{v1.ResourceMemory: resource.MustParse("4Gi")},
				},
				{
					ContainerName: "c1",
					Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("4Gi")},
				},
			}
			if diff := cmp.Diff(wantExtra, extra); diff != "" {
				t.Fatalf("ExtraNodeAllocatableResources diff (-want +got):\n%s", diff)
			}
		})

		t.Run("admits pod without declared feature once newer generation removes mapping", func(t *testing.T) {
			for _, slices := range [][]*resourceapi.ResourceSlice{{old4Gi, newPlain}, {newPlain, old4Gi}} {
				status, extra := runPreFilterAndFilter(t, claim, slices, nodeWithoutFeature)
				if !status.IsSuccess() || len(extra) != 0 {
					t.Fatalf("expected Filter success with empty extra, got status=%v extra=%+v", status, extra)
				}
			}
		})

		t.Run("counts pre-allocated device from older slice while newest generation is incomplete", func(t *testing.T) {
			allocatedClaim := claim.DeepCopy()
			allocatedClaim.Status = resourceapi.ResourceClaimStatus{
				Allocation: &resourceapi.AllocationResult{
					Devices: resourceapi.DeviceAllocationResult{
						Results: []resourceapi.DeviceRequestAllocationResult{
							{Request: "req-0", Driver: driverA, Pool: poolName, Device: devName},
						},
					},
					NodeSelector: &v1.NodeSelector{
						NodeSelectorTerms: []v1.NodeSelectorTerm{{
							MatchFields: []v1.NodeSelectorRequirement{{
								Key: "metadata.name", Operator: v1.NodeSelectorOpIn, Values: []string{poolName},
							}},
						}},
					},
				},
				ReservedFor: []resourceapi.ResourceClaimConsumerReference{{Resource: "pods", Name: pod.Name, UID: pod.UID}},
			}
			status, _ := runPreFilterAndFilter(t, allocatedClaim, []*resourceapi.ResourceSlice{old4Gi, newPartialOther}, smallNode)
			if status.Code() != fwk.UnschedulableAndUnresolvable || !strings.Contains(status.Message(), "Insufficient memory") {
				t.Fatalf("expected Insufficient memory from gen1 4Gi while gen2 is incomplete, got code=%v msg=%q", status.Code(), status.Message())
			}
		})
	})
}
