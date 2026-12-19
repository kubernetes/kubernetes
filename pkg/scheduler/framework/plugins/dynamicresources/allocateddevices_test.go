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

package dynamicresources

import (
	"testing"

	v1 "k8s.io/api/core/v1"
	resourceapi "k8s.io/api/resource/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	draapi "k8s.io/dynamic-resource-allocation/api"
	"k8s.io/dynamic-resource-allocation/cel"
	"k8s.io/dynamic-resource-allocation/structured"
	"k8s.io/klog/v2/ktesting"
	"k8s.io/kubernetes/pkg/features"
)

type singleDeviceClassLister struct {
	class *resourceapi.DeviceClass
}

func (l singleDeviceClassLister) Get(name string) (*resourceapi.DeviceClass, error) {
	if l.class != nil && l.class.Name == name {
		return l.class, nil
	}
	return nil, apierrors.NewNotFound(resourceapi.Resource("deviceclasses"), name)
}

func (l singleDeviceClassLister) List() ([]*resourceapi.DeviceClass, error) {
	if l.class == nil {
		return nil, nil
	}
	return []*resourceapi.DeviceClass{l.class}, nil
}

func makeSharedClaim(name string, shareNames ...string) *resourceapi.ResourceClaim {
	results := make([]resourceapi.DeviceRequestAllocationResult, 0, len(shareNames))
	for _, shareName := range shareNames {
		shareID := types.UID(shareName)
		results = append(results, resourceapi.DeviceRequestAllocationResult{
			Request: "req",
			Driver:  "driver.example.com",
			Pool:    "pool",
			Device:  "dev-0",
			ShareID: &shareID,
		})
	}
	return &resourceapi.ResourceClaim{
		ObjectMeta: metav1.ObjectMeta{
			Namespace: "default",
			Name:      name,
			UID:       types.UID(name),
		},
		Status: resourceapi.ResourceClaimStatus{
			Allocation: &resourceapi.AllocationResult{
				Devices: resourceapi.DeviceAllocationResult{
					Results: results,
				},
			},
		},
	}
}

func TestAllocatedDevicesKeepsRemainingHold(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DRAConsumableCapacity, false)
	logger, ctx := ktesting.NewTestContext(t)
	deviceID := structured.MakeDeviceID("driver.example.com", "pool", "dev-0")

	slice := &resourceapi.ResourceSlice{
		ObjectMeta: metav1.ObjectMeta{Name: "slice-1"},
		Spec: resourceapi.ResourceSliceSpec{
			Driver:   "driver.example.com",
			Pool:     resourceapi.ResourcePool{Name: "pool", ResourceSliceCount: 1},
			NodeName: new("node-1"),
			Devices:  []resourceapi.Device{{Name: "dev-0"}},
		},
	}
	var internalSlice draapi.ResourceSlice
	if err := draapi.Convert_v1_ResourceSlice_To_api_ResourceSlice(slice, &internalSlice, nil); err != nil {
		t.Fatalf("convert resource slice: %v", err)
	}
	class := &resourceapi.DeviceClass{ObjectMeta: metav1.ObjectMeta{Name: "cls"}}
	node := &v1.Node{ObjectMeta: metav1.ObjectMeta{Name: "node-1"}}
	claimC := &resourceapi.ResourceClaim{
		ObjectMeta: metav1.ObjectMeta{Namespace: "default", Name: "claim-c", UID: "claim-c"},
		Spec: resourceapi.ResourceClaimSpec{
			Devices: resourceapi.DeviceClaim{
				Requests: []resourceapi.DeviceRequest{{
					Name: "req",
					Exactly: &resourceapi.ExactDeviceRequest{
						DeviceClassName: "cls",
						AllocationMode:  resourceapi.DeviceAllocationModeExactCount,
						Count:           1,
					},
				}},
			},
		},
	}

	allocate := func(a *allocatedDevices) []resourceapi.AllocationResult {
		t.Helper()
		ids, _ := a.get()
		state := structured.AllocatedState{
			AllocatedDevices:         ids,
			AllocatedSharedDeviceIDs: sets.New[structured.DeviceID](),
			AggregatedCapacity:       structured.NewConsumedCapacityCollection(),
		}
		alloc, err := structured.NewAllocator(ctx, structured.Features{}, state, singleDeviceClassLister{class: class}, []*draapi.ResourceSlice{&internalSlice}, cel.NewCache(1, cel.Features{}))
		if err != nil {
			t.Fatalf("NewAllocator: %v", err)
		}
		results, err := alloc.Allocate(ctx, node, []*resourceapi.ResourceClaim{claimC})
		if err != nil {
			t.Fatalf("Allocate: %v", err)
		}
		return results
	}

	for _, releaseSecondViaUpdate := range []bool{false, true} {
		a := newAllocatedDevices(logger)
		claimA := makeSharedClaim("claim-a", "share-a")
		claimB := makeSharedClaim("claim-b", "share-b")

		a.onAdd(claimA)
		a.onAdd(claimB)
		if results := allocate(a); len(results) != 0 {
			t.Fatalf("expected dev-0 to be held by claim-a and claim-b, got allocation %+v", results)
		}

		a.onDelete(claimA)
		ids, _ := a.get()
		if !ids.Has(deviceID) {
			t.Fatalf("device %s still held by claim-b, but missing from allocated set %v", deviceID, ids)
		}
		if results := allocate(a); len(results) != 0 {
			t.Fatalf("device %s still held by claim-b, but claim-c got allocation %+v", deviceID, results)
		}

		if releaseSecondViaUpdate {
			deallocatedB := claimB.DeepCopy()
			deallocatedB.Status.Allocation = nil
			a.onUpdate(claimB, deallocatedB)
		} else {
			a.onDelete(claimB)
		}

		ids, _ = a.get()
		if ids.Has(deviceID) {
			t.Fatalf("expected device %s to be released once last claim removed, still in %v", deviceID, ids)
		}
		if results := allocate(a); len(results) != 1 {
			t.Fatalf("expected claim-c to allocate %s after all holders removed, got %+v", deviceID, results)
		}
	}
}

func TestAllocatedDevicesSingleClaimMultipleShares(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DRAConsumableCapacity, false)
	logger, _ := ktesting.NewTestContext(t)
	deviceID := structured.MakeDeviceID("driver.example.com", "pool", "dev-0")

	a := newAllocatedDevices(logger)
	claim := makeSharedClaim("claim-multi", "share-1", "share-2")
	a.onAdd(claim)

	ids, _ := a.get()
	if !ids.Has(deviceID) {
		t.Fatalf("expected %s to be present after onAdd, got %v", deviceID, ids)
	}

	a.onDelete(claim)
	ids, _ = a.get()
	if ids.Has(deviceID) {
		t.Fatalf("expected %s to be removed after deleting single holder, still in %v", deviceID, ids)
	}
}

func TestDedicatedOwnersAcrossClaimReplacement(t *testing.T) {
	for _, coalesced := range []bool{false, true} {
		name := "observed delete and add"
		if coalesced {
			name = "coalesced update"
		}
		t.Run(name, func(t *testing.T) {
			logger, _ := ktesting.NewTestContext(t)
			a := newAllocatedDevices(logger)
			a.enabledConsumableCapacity = false
			a.enabledSharedConsumableCapacity = false
			const driver = "driver.example.com"
			claim := func(name, uid, device string, shared bool) *resourceapi.ResourceClaim {
				r := resourceapi.DeviceRequestAllocationResult{Driver: driver, Pool: "pool", Device: device, Request: "r"}
				if shared {
					id := types.UID("share-" + uid)
					r.ShareID = &id
				}
				return &resourceapi.ResourceClaim{
					ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: "ns", UID: types.UID(uid)},
					Status: resourceapi.ResourceClaimStatus{Allocation: &resourceapi.AllocationResult{
						Devices: resourceapi.DeviceAllocationResult{Results: []resourceapi.DeviceRequestAllocationResult{r}},
					}},
				}
			}
			oldA := claim("a", "first", "gpu-0", true)
			b := claim("b", "second", "gpu-0", true)
			newA := claim("a", "replacement", "gpu-1", false)
			check := func(step string, want0, want1 bool) {
				t.Helper()
				ids, _ := a.get()
				got0 := ids.Has(structured.MakeDeviceID(driver, "pool", "gpu-0"))
				got1 := ids.Has(structured.MakeDeviceID(driver, "pool", "gpu-1"))
				if got0 != want0 || got1 != want1 {
					t.Errorf("%s: got (%t,%t), want (%t,%t)", step, got0, got1, want0, want1)
				}
			}
			a.onAdd(oldA)
			a.onAdd(b)
			check("initial", true, false)
			if coalesced {
				a.onUpdate(oldA, newA)
			} else {
				a.onDelete(oldA)
				check("B still holds GPU 0", true, false)
				a.onAdd(newA)
			}
			check("replaced", true, true)
			a.onDelete(b)
			check("only replacement", false, true)
			a.onDelete(newA)
			check("empty", false, false)
		})
	}
}
