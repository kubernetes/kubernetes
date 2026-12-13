/*
Copyright 2022 The Kubernetes Authors.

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
	"errors"
	"fmt"
	"math"
	"reflect"
	goruntime "runtime"
	"slices"
	"sort"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	v1 "k8s.io/api/core/v1"
	resourceapi "k8s.io/api/resource/v1"
	schedulingapi "k8s.io/api/scheduling/v1beta1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	apiresource "k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	apiruntime "k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/apimachinery/pkg/util/version"
	"k8s.io/apimachinery/pkg/util/wait"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/client-go/informers"
	"k8s.io/client-go/kubernetes/fake"
	cgotesting "k8s.io/client-go/testing"
	"k8s.io/client-go/tools/cache"
	"k8s.io/client-go/tools/events"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	compbasemetrics "k8s.io/component-base/metrics"
	"k8s.io/component-base/metrics/testutil"
	baseversion "k8s.io/component-base/version"
	"k8s.io/component-helpers/nodedeclaredfeatures/features/dranodeallocatableresources"
	"k8s.io/component-helpers/nodedeclaredfeatures/features/draoptionalnodeoperations"
	draapi "k8s.io/dynamic-resource-allocation/api"
	"k8s.io/dynamic-resource-allocation/deviceclass/extendedresourcecache"
	"k8s.io/dynamic-resource-allocation/resourceclaim"
	resourceslicetracker "k8s.io/dynamic-resource-allocation/resourceslice/tracker"
	"k8s.io/dynamic-resource-allocation/structured"
	"k8s.io/dynamic-resource-allocation/structured/schedulerapi"
	"k8s.io/klog/v2"
	"k8s.io/ktesting"
	kubeschedulerconfigv1 "k8s.io/kube-scheduler/config/v1"
	fwk "k8s.io/kube-scheduler/framework"
	"k8s.io/kubernetes/pkg/features"
	"k8s.io/kubernetes/pkg/scheduler/apis/config"
	configv1 "k8s.io/kubernetes/pkg/scheduler/apis/config/v1"
	internalcache "k8s.io/kubernetes/pkg/scheduler/backend/cache"
	"k8s.io/kubernetes/pkg/scheduler/framework"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/feature"
	"k8s.io/kubernetes/pkg/scheduler/framework/runtime"
	"k8s.io/kubernetes/pkg/scheduler/metrics"
	st "k8s.io/kubernetes/pkg/scheduler/testing"
	"k8s.io/kubernetes/pkg/scheduler/util/assumecache"
	"k8s.io/utils/ptr"
)

func init() {
	metrics.InitMetrics()
}

func TestPostFilterNoOpStatusHasNoUserVisibleReason(t *testing.T) {
	pod := st.MakePod().Name("pod").Namespace("default").Obj()

	t.Run("no claims", func(t *testing.T) {
		state := framework.NewCycleState()
		state.Write(stateKey, &stateData{})

		_, status := (&DynamicResources{}).PostFilter(context.Background(), state, pod, nil)

		require.Equal(t, fwk.Unschedulable, status.Code())
		assert.Empty(t, status.Reasons())
	})
}

var (
	podKind      = v1.SchemeGroupVersion.WithKind("Pod")
	podGroupKind = schedulingapi.SchemeGroupVersion.WithKind("PodGroup")

	nodeName                            = "worker"
	node2Name                           = "worker-2"
	node3Name                           = "worker-3"
	driver                              = "some-driver"
	driver2                             = "some-driver-2"
	sharedDeviceName                    = "shared-instance"
	sharedDeviceName2                   = "shared-instance-2"
	podName                             = "my-pod"
	podUID                              = "1234"
	podGroupName                        = "my-podgroup"
	podGroupUID                         = "5678"
	resourceName                        = "my-resource"
	resourceName2                       = resourceName + "-2"
	capacityName                        = resourceapi.QualifiedName("my-cap")
	claimName                           = podName + "-" + resourceName
	claimName2                          = podName + "-" + resourceName2
	className                           = "my-resource-class"
	namespace                           = "default"
	attrName                            = resourceapi.QualifiedName("healthy") // device attribute only available on non-default node
	extendedResourceName                = "example.com/gpu"
	extendedResourceName2               = "example.com/gpu2"
	implicitExtendedResourceName        = "deviceclass.resource.kubernetes.io/my-resource-class"
	nodeAllocatableResourceDriver       = "node-allocatable-resource-driver"
	nodeAllocatableResourceCapacityName = resourceapi.QualifiedName("example.com/cpus")

	deviceClass = &resourceapi.DeviceClass{
		ObjectMeta: metav1.ObjectMeta{
			Name: className,
		},
	}
	deviceClassWithExtendResourceName = &resourceapi.DeviceClass{
		ObjectMeta: metav1.ObjectMeta{
			Name: className,
		},
		Spec: resourceapi.DeviceClassSpec{
			ExtendedResourceName: &extendedResourceName,
		},
	}
	deviceClassWithExtendedResourceCapacity = &resourceapi.DeviceClass{
		ObjectMeta: metav1.ObjectMeta{
			Name: className,
		},
		Spec: resourceapi.DeviceClassSpec{
			ExtendedResourceName: &extendedResourceName,
			ExtendedResourceRequest: &resourceapi.ExtendedResourceRequest{
				Capacity: &resourceapi.CapacityRequirements{
					Requests: map[resourceapi.QualifiedName]apiresource.Quantity{
						"shares": apiresource.MustParse("1"),
					},
				},
			},
		},
	}
	deviceClassWithExtendResourceName2 = &resourceapi.DeviceClass{
		ObjectMeta: metav1.ObjectMeta{
			Name: className + "2",
		},
		Spec: resourceapi.DeviceClassSpec{
			ExtendedResourceName: &extendedResourceName2,
		},
	}
	podWithClaimName = st.MakePod().Name(podName).Namespace(namespace).
				UID(podUID).
				PodResourceClaims(v1.PodResourceClaim{Name: resourceName, ResourceClaimName: &claimName}).
				Obj()
	podWithClaimTemplate = st.MakePod().Name(podName).Namespace(namespace).
				UID(podUID).
				PodResourceClaims(v1.PodResourceClaim{Name: resourceName, ResourceClaimTemplateName: &claimName}).
				Obj()
	podWithClaimTemplateInStatus = func() *v1.Pod {
		pod := podWithClaimTemplate.DeepCopy()
		pod.Status.ResourceClaimStatuses = []v1.PodResourceClaimStatus{
			{
				Name:              pod.Spec.ResourceClaims[0].Name,
				ResourceClaimName: &claimName,
			},
		}
		return pod
	}()
	podWithTwoClaimTemplates = st.MakePod().Name(podName).Namespace(namespace).
					UID(podUID).
					PodResourceClaims(v1.PodResourceClaim{Name: resourceName, ResourceClaimTemplateName: &claimName}).
					PodResourceClaims(v1.PodResourceClaim{Name: resourceName2, ResourceClaimTemplateName: &claimName}).
					Obj()
	podWithTwoClaimNames = st.MakePod().Name(podName).Namespace(namespace).
				UID(podUID).
				PodResourceClaims(v1.PodResourceClaim{Name: resourceName, ResourceClaimName: &claimName}).
				PodResourceClaims(v1.PodResourceClaim{Name: resourceName2, ResourceClaimName: &claimName2}).
				Obj()
	podWithExtendedResourceName = st.MakePod().Name(podName).Namespace(namespace).
					UID(podUID).
					Req(map[v1.ResourceName]string{
			v1.ResourceName(extendedResourceName): "1",
		}).
		Obj()
	podWithExtendedResourceName2 = st.MakePod().Name(podName).Namespace(namespace).
					UID(podUID).
					Req(map[v1.ResourceName]string{
			v1.ResourceName(extendedResourceName):  "1",
			v1.ResourceName(extendedResourceName2): "1",
		}).
		Obj()
	podWithImplicitExtendedResourceName = st.MakePod().Name(podName).Namespace(namespace).
						UID(podUID).
						Req(map[v1.ResourceName]string{
			v1.ResourceName(implicitExtendedResourceName): "1",
			v1.ResourceName(extendedResourceName):         "2",
		}).
		Obj()
	podWithImplicitExtendedResourceNameTwoContainers = st.MakePod().Name(podName).Namespace(namespace).
								UID(podUID).
								Req(map[v1.ResourceName]string{
			v1.ResourceName(implicitExtendedResourceName): "1",
		}).
		Req(map[v1.ResourceName]string{
			v1.ResourceName(extendedResourceName): "2",
		}).
		Obj()
	podWithClaimReferenceInContainer = func() *v1.Pod {
		pod := podWithClaimName.DeepCopy()
		container := v1.Container{
			Name: "c1",
			Resources: v1.ResourceRequirements{
				Claims: []v1.ResourceClaim{
					{
						Name: resourceName,
					},
				},
			},
		}
		pod.Spec.Containers = append(pod.Spec.Containers, container)
		return pod
	}()
	// podWithStaleExtraNodeAllocatableResources still has the status written by an earlier scheduling attempt.
	podWithStaleExtraNodeAllocatableResources = func() *v1.Pod {
		pod := podWithClaimReferenceInContainer.DeepCopy()
		pod.Status.ExtraNodeAllocatableResources = []v1.ExtraNodeAllocatableResource{
			{
				ContainerName: "",
				Requests:      v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1")},
				Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1")},
			},
			{
				ContainerName: "c1",
				Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1")},
			},
		}
		return pod
	}()
	groupedPodWithClaimName = st.MakePod().Name(podName).Namespace(namespace).
				UID(podUID).
				PodResourceClaims(v1.PodResourceClaim{Name: resourceName, ResourceClaimName: &claimName}).
				PodGroupName(podGroupName).
				Obj()
	groupedPodWithClaimName2 = st.MakePod().Name(podName + "-2").Namespace(namespace).
					UID(podUID + "-2").
					PodResourceClaims(v1.PodResourceClaim{Name: resourceName, ResourceClaimName: &claimName}).
					PodGroupName(podGroupName).
					Obj()
	groupedPodWithPodLevelClaim = st.MakePod().Name(podName + "-podlevel").Namespace(namespace).
					UID(podUID + "-podlevel").
					PodResourceClaims(v1.PodResourceClaim{Name: resourceName2, ResourceClaimName: &claimName2}).
					PodGroupName(podGroupName).
					Obj()
	groupedPodWithClaimTemplateInStatus = func() *v1.Pod {
		pod := podWithClaimTemplateInStatus.DeepCopy()
		pod.Spec.SchedulingGroup = &v1.PodSchedulingGroup{
			PodGroupName: new(podGroupName),
		}
		return pod
	}()
	podGroupReservation = resourceapi.ResourceClaimConsumerReference{
		APIGroup: schedulingapi.GroupName,
		Resource: "podgroups",
		Name:     podGroupName,
		UID:      types.UID(podGroupUID),
	}

	podGroupWithClaimName = st.MakePodGroup().Name(podGroupName).Namespace(namespace).
				UID(types.UID(podGroupUID)).
				ResourceClaims(schedulingapi.PodGroupResourceClaim{Name: resourceName, ResourceClaimName: &claimName}).
				Obj()
	podGroupWithClaimNameAndConstraints = st.MakePodGroup().Name(podGroupName).Namespace(namespace).
						UID(types.UID(podGroupUID)).
						ResourceClaims(schedulingapi.PodGroupResourceClaim{Name: resourceName, ResourceClaimName: &claimName}).
						TopologyKey("kubernetes.io/hostname").
						Obj()
	podGroupWithClaimTemplate = st.MakePodGroup().Name(podGroupName).Namespace(namespace).
					UID(types.UID(podGroupUID)).
					ResourceClaims(schedulingapi.PodGroupResourceClaim{Name: resourceName, ResourceClaimTemplateName: &claimName}).
					Obj()

	// Node with "instance-1" device and no device attributes.
	workerNode                                 = &st.MakeNode().Name(nodeName).Label("kubernetes.io/hostname", nodeName).Node
	workerNodeSlice                            = st.MakeResourceSlice(nodeName, driver).Device("instance-1").Obj()
	largeWorkerNodeSlice                       = st.MakeResourceSlice(nodeName, driver).Device("instance-1").Device("instance-2").Device("instance-3").Device("instance-4").Obj()
	workerNodeWithCapacity                     = &st.MakeNode().Name(nodeName).Label("kubernetes.io/hostname", nodeName).Capacity(map[v1.ResourceName]string{v1.ResourceCPU: "10", v1.ResourceMemory: "10Gi"}).DeclaredFeatures([]string{dranodeallocatableresources.DRANodeAllocatableResourcesFeature}).Node
	workerNodeSliceWithNodeAllocatableResource = func() *resourceapi.ResourceSlice {
		nativeSlice := st.MakeResourceSlice(nodeName, nodeAllocatableResourceDriver).Device("numa-0-cpus",
			map[resourceapi.QualifiedName]resourceapi.DeviceCapacity{
				nodeAllocatableResourceCapacityName: {Value: apiresource.MustParse("10")},
			},
		).Obj()
		nativeSlice.Spec.Devices[0].AllowMultipleAllocations = ptr.To(true)
		nativeSlice.Spec.Devices[0].NodeAllocatableResources = map[v1.ResourceName]resourceapi.NodeAllocatableResource{
			v1.ResourceCPU: {
				Mapping: &resourceapi.NodeAllocatableMapping{
					CapacityKey: &nodeAllocatableResourceCapacityName,
				},
			},
		}
		return nativeSlice
	}

	// Node with same device, but now with a "healthy" boolean attribute.
	workerNode2      = &st.MakeNode().Name(node2Name).Label("kubernetes.io/hostname", node2Name).Node
	workerNode2Slice = st.MakeResourceSlice(node2Name, driver).Device("instance-1", map[resourceapi.QualifiedName]resourceapi.DeviceAttribute{attrName: {BoolValue: ptr.To(true)}}).Obj()

	// Yet another node, same as the second one.
	workerNode3      = &st.MakeNode().Name(node3Name).Label("kubernetes.io/hostname", node3Name).Node
	workerNode3Slice = st.MakeResourceSlice(node3Name, driver).Device("instance-1", map[resourceapi.QualifiedName]resourceapi.DeviceAttribute{attrName: {BoolValue: ptr.To(true)}}).Obj()

	workerNodeWithExtendedResource                = &st.MakeNode().Name(nodeName).Label("kubernetes.io/hostname", nodeName).Capacity(map[v1.ResourceName]string{v1.ResourceName(extendedResourceName): "1"}).Node
	workerNodeWithExtendedResourceZeroAllocatable = &st.MakeNode().Name(nodeName).Label("kubernetes.io/hostname", nodeName).Capacity(map[v1.ResourceName]string{v1.ResourceName(extendedResourceName): "0"}).Node
	workerNodeWithOptionalNodeOperations          = func() *v1.Node {
		node := workerNode.DeepCopy()
		node.Status.DeclaredFeatures = []string{draoptionalnodeoperations.DRAOptionalNodeOperationsFeatureGate}
		return node
	}()
	brokenSelector = resourceapi.DeviceSelector{
		CEL: &resourceapi.CELDeviceSelector{
			// Not set for workerNode.
			Expression: fmt.Sprintf(`device.attributes["%s"].%s`, driver, attrName),
		},
	}

	claim = st.MakeResourceClaim().
		Name(claimName).
		Namespace(namespace).
		Request(className).
		Obj()
	largeClaim = st.MakeResourceClaim().
			Name(claimName).
			Namespace(namespace).
			Request(className).
			Request(className).
			Request(className).
			Request(className).
			Request(className).
			Obj()
	claim2 = st.MakeResourceClaim().
		Name(claimName2).
		Namespace(namespace).
		Request(className).
		Obj()
	claimWithPrioritzedList = st.MakeResourceClaim().
				Name(claimName).
				Namespace(namespace).
				RequestWithPrioritizedList(
			st.SubRequest("subreq-1", className, 1),
		).
		Obj()
	claimWithPrioritizedListAndSelector = st.MakeResourceClaim().
						Name(claimName).
						Namespace(namespace).
						RequestWithPrioritizedList(
			st.SubRequestWithSelector("subreq-1", className, fmt.Sprintf(`device.attributes["%s"].%s`, driver, attrName)),
			st.SubRequest("subreq-2", className, 1),
		).
		Obj()
	claimWithMultiplePrioritizedListRequests = st.MakeResourceClaim().
							Name(claimName).
							Namespace(namespace).
							RequestWithPrioritizedList(
			st.SubRequest("subreq-1", className, 2),
			st.SubRequest("subreq-2", className, 1),
		).
		RequestWithPrioritizedList(
			st.SubRequest("subreq-1", className, 2),
			st.SubRequest("subreq-2", className, 1),
		).Obj()
	claim2WithPrioritizedListAndMultipleSubrequests = st.MakeResourceClaim().
							Name(claimName2).
							Namespace(namespace).
							RequestWithPrioritizedList(
			st.SubRequest("subreq-1", className, 4),
			st.SubRequest("subreq-2", className, 3),
			st.SubRequest("subreq-3", className, 2),
			st.SubRequest("subreq-4", className, 1),
		).Obj()
	nodeAllocatableClaimWithCapacity = func() *resourceapi.ResourceClaim {
		claim := st.MakeResourceClaim().
			Name(claimName).
			Namespace(namespace).
			Request(className).
			Obj()
		claim.Spec.Devices.Requests[0].Exactly.Capacity = &resourceapi.CapacityRequirements{
			Requests: map[resourceapi.QualifiedName]apiresource.Quantity{
				nodeAllocatableResourceCapacityName: apiresource.MustParse("1"),
			},
		}
		return claim
	}()
	pendingNodeAllocatableClaimWithCapacity = st.FromResourceClaim(nodeAllocatableClaimWithCapacity).
						OwnerReference(podName, podUID, podKind).
						Obj()

	pendingClaim = st.FromResourceClaim(claim).
			OwnerReference(podName, podUID, podKind).
			Obj()
	pendingClaim2 = st.FromResourceClaim(claim2).
			OwnerReference(podName, podUID, podKind).
			Obj()
	pendingPodGroupClaim = st.FromResourceClaim(claim).
				OwnerReference(podGroupName, podGroupUID, podGroupKind).
				Obj()

	pendingClaimWithPrioritizedList = st.FromResourceClaim(claimWithPrioritzedList).
					OwnerReference(podName, podUID, podKind).
					Obj()
	pendingClaimWithPrioritizedListAndSelector = st.FromResourceClaim(claimWithPrioritizedListAndSelector).
							OwnerReference(podName, podUID, podKind).
							Obj()
	pendingClaim2WithPrioritizedListAndMultipleSubrequests = st.FromResourceClaim(claim2WithPrioritizedListAndMultipleSubrequests).
								OwnerReference(podName, podUID, podKind).
								Obj()
	pendingClaimWithMultiplePrioritizedListRequests = st.FromResourceClaim(claimWithMultiplePrioritizedListRequests).
							OwnerReference(podName, podUID, podKind).
							Obj()
	allocationResult = &resourceapi.AllocationResult{
		Devices: resourceapi.DeviceAllocationResult{
			Results: []resourceapi.DeviceRequestAllocationResult{{
				Driver:  driver,
				Pool:    nodeName,
				Device:  "instance-1",
				Request: "req-1",
			}},
		},
		NodeSelector: func() *v1.NodeSelector {
			return st.MakeNodeSelector().In("metadata.name", []string{nodeName}, st.NodeSelectorTypeMatchFields).Obj()
		}(),
	}
	allocationResultWithSharedDevice = &resourceapi.AllocationResult{
		Devices: resourceapi.DeviceAllocationResult{
			Results: []resourceapi.DeviceRequestAllocationResult{{
				Driver:  driver,
				Pool:    nodeName,
				Device:  sharedDeviceName,
				Request: "req-1",
				ShareID: ptr.To(types.UID("share-123")), // Shared device allocation
			}},
		},
		NodeSelector: func() *v1.NodeSelector {
			return st.MakeNodeSelector().In("metadata.name", []string{nodeName}, st.NodeSelectorTypeMatchFields).Obj()
		}(),
	}
	allocationResultWithSharedDevice2 = &resourceapi.AllocationResult{
		Devices: resourceapi.DeviceAllocationResult{
			Results: []resourceapi.DeviceRequestAllocationResult{{
				Driver:  driver,
				Pool:    nodeName,
				Device:  sharedDeviceName2,
				Request: "req-1",
				ShareID: ptr.To(types.UID("share-456")), // Shared device allocation
			}},
		},
		NodeSelector: func() *v1.NodeSelector {
			return st.MakeNodeSelector().In("metadata.name", []string{nodeName}, st.NodeSelectorTypeMatchFields).Obj()
		}(),
	}
	allocationResultWithConsumedCapacity = &resourceapi.AllocationResult{
		Devices: resourceapi.DeviceAllocationResult{
			Results: []resourceapi.DeviceRequestAllocationResult{{
				Driver:  driver,
				Pool:    nodeName,
				Device:  sharedDeviceName,
				Request: "req-1",
				ShareID: ptr.To(types.UID("share-123")), // Shared device allocation
				ConsumedCapacity: map[resourceapi.QualifiedName]apiresource.Quantity{
					capacityName: apiresource.MustParse("1"),
				},
			}},
		},
		NodeSelector: func() *v1.NodeSelector {
			return st.MakeNodeSelector().In("metadata.name", []string{nodeName}, st.NodeSelectorTypeMatchFields).Obj()
		}(),
	}
	allocationResultWithConsumedCapacity2 = &resourceapi.AllocationResult{
		Devices: resourceapi.DeviceAllocationResult{
			Results: []resourceapi.DeviceRequestAllocationResult{{
				Driver:  driver,
				Pool:    nodeName,
				Device:  sharedDeviceName,
				Request: "req-1",
				ShareID: ptr.To(types.UID("share-456")), // Shared device allocation
				ConsumedCapacity: map[resourceapi.QualifiedName]apiresource.Quantity{
					capacityName: apiresource.MustParse("1"),
				},
			}},
		},
		NodeSelector: func() *v1.NodeSelector {
			return st.MakeNodeSelector().In("metadata.name", []string{nodeName}, st.NodeSelectorTypeMatchFields).Obj()
		}(),
	}
	// allocationResultWithQualifiedConsumedCapacity stores ConsumedCapacity keyed with the
	// driver name as an explicit domain prefix, unlike allocationResultWithConsumedCapacity
	// above which uses the unqualified form. Both must be recognized as the same capacity
	// once normalized against the driver.
	allocationResultWithQualifiedConsumedCapacity = &resourceapi.AllocationResult{
		Devices: resourceapi.DeviceAllocationResult{
			Results: []resourceapi.DeviceRequestAllocationResult{{
				Driver:  driver,
				Pool:    nodeName,
				Device:  sharedDeviceName,
				Request: "req-1",
				ShareID: ptr.To(types.UID("share-789")), // Shared device allocation
				ConsumedCapacity: map[resourceapi.QualifiedName]apiresource.Quantity{
					resourceapi.QualifiedName(driver + "/" + string(capacityName)): apiresource.MustParse("1"),
				},
			}},
		},
		NodeSelector: func() *v1.NodeSelector {
			return st.MakeNodeSelector().In("metadata.name", []string{nodeName}, st.NodeSelectorTypeMatchFields).Obj()
		}(),
	}
	allocationResult2 = &resourceapi.AllocationResult{
		Devices: resourceapi.DeviceAllocationResult{
			Results: []resourceapi.DeviceRequestAllocationResult{{
				Driver:  driver2,
				Pool:    nodeName,
				Device:  "instance-2",
				Request: "req-2",
			}},
		},
		NodeSelector: func() *v1.NodeSelector {
			return st.MakeNodeSelector().In("metadata.name", []string{nodeName}, st.NodeSelectorTypeMatchFields).Obj()
		}(),
	}
	extendedResourceAllocationResult = &resourceapi.AllocationResult{
		Devices: resourceapi.DeviceAllocationResult{
			Results: []resourceapi.DeviceRequestAllocationResult{{
				Driver:  driver,
				Pool:    nodeName,
				Device:  "instance-1",
				Request: "container-0-request-0",
			}},
		},
		NodeSelector: func() *v1.NodeSelector {
			return st.MakeNodeSelector().In("metadata.name", []string{nodeName}, st.NodeSelectorTypeMatchFields).Obj()
		}(),
	}
	extendedResourceAllocationResult2 = &resourceapi.AllocationResult{
		Devices: resourceapi.DeviceAllocationResult{
			Results: []resourceapi.DeviceRequestAllocationResult{{
				Driver:  driver,
				Pool:    nodeName,
				Device:  "instance-1",
				Request: "container-0-request-1",
			}},
		},
		NodeSelector: func() *v1.NodeSelector {
			return st.MakeNodeSelector().In("metadata.name", []string{nodeName}, st.NodeSelectorTypeMatchFields).Obj()
		}(),
	}
	implicitExtendedResourceAllocationResult = &resourceapi.AllocationResult{
		Devices: resourceapi.DeviceAllocationResult{
			Results: []resourceapi.DeviceRequestAllocationResult{
				{
					Driver:  driver,
					Pool:    nodeName,
					Device:  "instance-1",
					Request: "container-0-request-0",
				},
				{
					Driver:  driver,
					Pool:    nodeName,
					Device:  "instance-2",
					Request: "container-0-request-1",
				},
				{
					Driver:  driver,
					Pool:    nodeName,
					Device:  "instance-3",
					Request: "container-0-request-1",
				},
			},
		},
		NodeSelector: func() *v1.NodeSelector {
			return st.MakeNodeSelector().In("metadata.name", []string{nodeName}, st.NodeSelectorTypeMatchFields).Obj()
		}(),
	}
	implicitExtendedResourceAllocationResultTwoContainers = &resourceapi.AllocationResult{
		Devices: resourceapi.DeviceAllocationResult{
			Results: []resourceapi.DeviceRequestAllocationResult{
				{
					Driver:  driver,
					Pool:    nodeName,
					Device:  "instance-1",
					Request: "container-0-request-0",
				},
				{
					Driver:  driver,
					Pool:    nodeName,
					Device:  "instance-2",
					Request: "container-1-request-0",
				},
				{
					Driver:  driver,
					Pool:    nodeName,
					Device:  "instance-3",
					Request: "container-1-request-0",
				},
			},
		},
		NodeSelector: func() *v1.NodeSelector {
			return st.MakeNodeSelector().In("metadata.name", []string{nodeName}, st.NodeSelectorTypeMatchFields).Obj()
		}(),
	}
	extendedResourceAllocationResultNode2 = &resourceapi.AllocationResult{
		Devices: resourceapi.DeviceAllocationResult{
			Results: []resourceapi.DeviceRequestAllocationResult{{
				Driver:  driver,
				Pool:    nodeName,
				Device:  "instance-1",
				Request: "container-0-request-0",
			}},
		},
		NodeSelector: func() *v1.NodeSelector {
			return st.MakeNodeSelector().In("metadata.name", []string{node2Name}, st.NodeSelectorTypeMatchFields).Obj()
		}(),
	}

	allocationResultWithPrioritizedList = &resourceapi.AllocationResult{
		Devices: resourceapi.DeviceAllocationResult{
			Results: []resourceapi.DeviceRequestAllocationResult{{
				Driver:  driver,
				Pool:    nodeName,
				Device:  "instance-1",
				Request: "req-1/subreq-1",
			}},
		},
		NodeSelector: func() *v1.NodeSelector {
			return st.MakeNodeSelector().In("metadata.name", []string{nodeName}, st.NodeSelectorTypeMatchFields).Obj()
		}(),
	}
	allocationResultWithPrioritizedListAndSelector = &resourceapi.AllocationResult{
		Devices: resourceapi.DeviceAllocationResult{
			Results: []resourceapi.DeviceRequestAllocationResult{{
				Driver:  driver,
				Pool:    nodeName,
				Device:  "instance-1",
				Request: "req-1/subreq-1",
			}},
		},
		NodeSelector: func() *v1.NodeSelector {
			return st.MakeNodeSelector().In("metadata.name", []string{nodeName}, st.NodeSelectorTypeMatchFields).Obj()
		}(),
	}
	allocationResultWithPrioritizedListAndMultipleSubrequests = &resourceapi.AllocationResult{
		Devices: resourceapi.DeviceAllocationResult{
			Results: []resourceapi.DeviceRequestAllocationResult{
				{
					Driver:  driver,
					Pool:    nodeName,
					Device:  "instance-1",
					Request: "req-1/subreq-2",
				},
				{
					Driver:  driver,
					Pool:    nodeName,
					Device:  "instance-2",
					Request: "req-1/subreq-2",
				},
				{
					Driver:  driver,
					Pool:    nodeName,
					Device:  "instance-3",
					Request: "req-1/subreq-2",
				},
			},
		},
		NodeSelector: func() *v1.NodeSelector {
			return st.MakeNodeSelector().In("metadata.name", []string{nodeName}, st.NodeSelectorTypeMatchFields).Obj()
		}(),
	}
	allocationResultWithMultiplePrioritizedListRequests = &resourceapi.AllocationResult{
		Devices: resourceapi.DeviceAllocationResult{
			Results: []resourceapi.DeviceRequestAllocationResult{
				{
					Driver:  driver,
					Pool:    nodeName,
					Device:  "instance-1",
					Request: "req-1/subreq-1",
				},
				{
					Driver:  driver,
					Pool:    nodeName,
					Device:  "instance-2",
					Request: "req-1/subreq-1",
				},
				{
					Driver:  driver,
					Pool:    nodeName,
					Device:  "instance-1",
					Request: "req-2/subreq-1",
				},
				{
					Driver:  driver,
					Pool:    nodeName,
					Device:  "instance-2",
					Request: "req-2/subreq-1",
				},
			},
		},
		NodeSelector: func() *v1.NodeSelector {
			return st.MakeNodeSelector().In("metadata.name", []string{nodeName}, st.NodeSelectorTypeMatchFields).Obj()
		}(),
	}
	allocationResultWithSkipNodeOperations = func() *resourceapi.AllocationResult {
		res := allocationResult.DeepCopy()
		res.Devices.Results[0].SkipNodeOperations = []resourceapi.SkipNodeOperation{resourceapi.SkipNodeOperationAll}
		return res
	}()
	inUseClaim = st.FromResourceClaim(pendingClaim).
			Allocation(allocationResult).
			ReservedForPod(podName, types.UID(podUID)).
			Obj()
	inUseClaimForPodLevel = st.FromResourceClaim(claim2).
				OwnerReference(podName+"-podlevel", podUID+"-podlevel", podKind).
				Allocation(allocationResult).
				ReservedForPod(podName+"-podlevel", types.UID(podUID+"-podlevel")).
				Obj()
	inUseClaimByPodGroup = st.FromResourceClaim(pendingPodGroupClaim).
				Allocation(allocationResult).
				ReservedForPodGroup(podGroupName, types.UID(podGroupUID)).
				Obj()
	inUseClaimWithPrioritizedList = st.FromResourceClaim(pendingClaimWithPrioritizedList).
					Allocation(allocationResultWithPrioritizedList).
					ReservedForPod(podName, types.UID(podUID)).
					Obj()
	inUseClaimWithPrioritizedListAndSelector = st.FromResourceClaim(pendingClaimWithPrioritizedListAndSelector).
							Allocation(allocationResultWithPrioritizedListAndSelector).
							ReservedForPod(podName, types.UID(podUID)).
							Obj()
	inUseClaim2WithPrioritizedListAndMultipleSubrequests = st.FromResourceClaim(pendingClaim2WithPrioritizedListAndMultipleSubrequests).
								Allocation(allocationResultWithPrioritizedListAndMultipleSubrequests).
								ReservedForPod(podName, types.UID(podUID)).
								Obj()
	inUseClaimWithMultiplePrioritizedListRequests = st.FromResourceClaim(pendingClaimWithMultiplePrioritizedListRequests).
							Allocation(allocationResultWithMultiplePrioritizedListRequests).
							ReservedForPod(podName, types.UID(podUID)).
							Obj()
	allocatedClaim = st.FromResourceClaim(pendingClaim).
			Allocation(allocationResult).
			Obj()
	allocatedClaim2 = st.FromResourceClaim(pendingClaim2).
			Allocation(allocationResult2).
			Obj()
	allocatedPodGroupClaim = st.FromResourceClaim(pendingPodGroupClaim).
				Allocation(allocationResult).
				Obj()
	allocatedClaimWithPrioritizedList = st.FromResourceClaim(pendingClaimWithPrioritizedList).
						Allocation(allocationResultWithPrioritizedList).
						Obj()
	allocatedClaimWithPrioritizedListAndSelector = st.FromResourceClaim(pendingClaimWithPrioritizedListAndSelector).
							Allocation(allocationResultWithPrioritizedListAndSelector).
							Obj()
	allocatedClaim2WithPrioritizedListAndMultipleSubrequests = st.FromResourceClaim(pendingClaim2WithPrioritizedListAndMultipleSubrequests).
									Allocation(allocationResultWithPrioritizedListAndMultipleSubrequests).
									Obj()
	allocatedClaimWithMultiplePrioritizedListRequests = st.FromResourceClaim(pendingClaimWithMultiplePrioritizedListRequests).
								Allocation(allocationResultWithMultiplePrioritizedListRequests).
								Obj()
	allocatedClaimWithWrongTopology = st.FromResourceClaim(allocatedClaim).
					Allocation(&resourceapi.AllocationResult{NodeSelector: st.MakeNodeSelector().In("no-such-label", []string{"no-such-value"}, st.NodeSelectorTypeMatchExpressions).Obj()}).
					Obj()
	allocatedPodGroupClaimWithWrongTopology = st.FromResourceClaim(allocatedPodGroupClaim).
						Allocation(&resourceapi.AllocationResult{NodeSelector: st.MakeNodeSelector().In("no-such-label", []string{"no-such-value"}, st.NodeSelectorTypeMatchExpressions).Obj()}).
						ReservedForPodGroup(podGroupName, types.UID(podGroupUID)).
						Obj()
	allocatedClaimWithGoodTopology = st.FromResourceClaim(allocatedClaim).
					Allocation(&resourceapi.AllocationResult{NodeSelector: st.MakeNodeSelector().In("kubernetes.io/hostname", []string{nodeName}, st.NodeSelectorTypeMatchExpressions).Obj()}).
					Obj()
	allocatedClaimWithSharedDevice = st.FromResourceClaim(pendingClaim).
					Allocation(allocationResultWithSharedDevice).
					Obj()
	allocatedClaimWithSharedDevice2 = st.FromResourceClaim(pendingClaim2).
					Allocation(allocationResultWithSharedDevice2).
					Obj()
	allocatedClaimWithConsumedCapacity = st.FromResourceClaim(pendingClaim).
						Allocation(allocationResultWithConsumedCapacity).
						Obj()
	allocatedClaimWithConsumedCapacity2 = st.FromResourceClaim(pendingClaim).
						Allocation(allocationResultWithConsumedCapacity2).
						Obj()
	allocatedClaimWithQualifiedConsumedCapacity = st.FromResourceClaim(pendingClaim).
							Allocation(allocationResultWithQualifiedConsumedCapacity).
							Obj()
	allocatedClaimWithSkipNodeOperations = st.FromResourceClaim(pendingClaim).
						Allocation(allocationResultWithSkipNodeOperations).
						Obj()
	otherClaim = st.MakeResourceClaim().
			Name("not-my-claim").
			Namespace(namespace).
			Request(className).
			Obj()
	otherAllocatedClaim = st.FromResourceClaim(otherClaim).
				Allocation(allocationResult).
				Obj()
	otherAllocatedClaimOtherDevice = func() *resourceapi.ResourceClaim {
		claim := otherAllocatedClaim.DeepCopy()
		claim.Status.Allocation.Devices.Results[0].Device += "-other"
		return claim
	}()
	extendedResourceClaim = st.MakeResourceClaim().
				Name("my-pod-extended-resources-0").
				GenerateName("my-pod-extended-resources-").
				Namespace(namespace).
				Annotations(map[string]string{"resource.kubernetes.io/extended-resource-claim": "true"}).
				OwnerRef(
			metav1.OwnerReference{
				APIVersion: "v1",
				Kind:       "Pod",
				Name:       podName,
				UID:        types.UID(podUID),
				Controller: ptr.To(true),
			}).
		RequestWithName("container-0-request-0", className).
		Allocation(extendedResourceAllocationResult).
		Obj()
	extendedResourceClaim2 = st.MakeResourceClaim().
				Name("my-pod-extended-resources-0").
				GenerateName("my-pod-extended-resources-").
				Namespace(namespace).
				Annotations(map[string]string{"resource.kubernetes.io/extended-resource-claim": "true"}).
				OwnerRef(
			metav1.OwnerReference{
				APIVersion: "v1",
				Kind:       "Pod",
				Name:       podName,
				UID:        types.UID(podUID),
				Controller: ptr.To(true),
			}).
		RequestWithName("container-0-request-1", className+"2").
		Allocation(extendedResourceAllocationResult2).
		Obj()
	extendedResourceClaimNoName = st.MakeResourceClaim().
					Name(specialClaimInMemName).
					GenerateName("my-pod-extended-resources-").
					Namespace(namespace).
					Annotations(map[string]string{"resource.kubernetes.io/extended-resource-claim": "true"}).
					OwnerRef(
			metav1.OwnerReference{
				APIVersion: "v1",
				Kind:       "Pod",
				Name:       podName,
				UID:        types.UID(podUID),
				Controller: ptr.To(true),
			}).
		RequestWithName("container-0-request-0", className).
		Allocation(extendedResourceAllocationResult).
		Obj()
	extendedResourceClaimNoName2 = st.MakeResourceClaim().
					Name(specialClaimInMemName).
					GenerateName("my-pod-extended-resources-").
					Namespace(namespace).
					Annotations(map[string]string{"resource.kubernetes.io/extended-resource-claim": "true"}).
					OwnerRef(
			metav1.OwnerReference{
				APIVersion: "v1",
				Kind:       "Pod",
				Name:       podName,
				UID:        types.UID(podUID),
				Controller: ptr.To(true),
			}).
		RequestWithName("container-0-request-1", className+"2").
		Allocation(extendedResourceAllocationResult2).
		Obj()
	implicitExtendedResourceClaim = st.MakeResourceClaim().
					Name("my-pod-extended-resources-0").
					GenerateName("my-pod-extended-resources-").
					Namespace(namespace).
					Annotations(map[string]string{"resource.kubernetes.io/extended-resource-claim": "true"}).
					OwnerRef(
			metav1.OwnerReference{
				APIVersion: "v1",
				Kind:       "Pod",
				Name:       podName,
				UID:        types.UID(podUID),
				Controller: ptr.To(true),
			}).
		RequestWithName("container-0-request-0", className).
		RequestWithNameCount("container-0-request-1", className, 2).
		Allocation(implicitExtendedResourceAllocationResult).
		Obj()
	implicitExtendedResourceClaimNoName = st.MakeResourceClaim().
						Name(specialClaimInMemName).
						GenerateName("my-pod-extended-resources-").
						Namespace(namespace).
						Annotations(map[string]string{"resource.kubernetes.io/extended-resource-claim": "true"}).
						OwnerRef(
			metav1.OwnerReference{
				APIVersion: "v1",
				Kind:       "Pod",
				Name:       podName,
				UID:        types.UID(podUID),
				Controller: ptr.To(true),
			}).
		RequestWithName("container-0-request-0", className).
		RequestWithNameCount("container-0-request-1", className, 2).
		Allocation(implicitExtendedResourceAllocationResult).
		Obj()
	implicitExtendedResourceClaimTwoContainers = st.MakeResourceClaim().
							Name("my-pod-extended-resources-0").
							GenerateName("my-pod-extended-resources-").
							Namespace(namespace).
							Annotations(map[string]string{"resource.kubernetes.io/extended-resource-claim": "true"}).
							OwnerRef(
			metav1.OwnerReference{
				APIVersion: "v1",
				Kind:       "Pod",
				Name:       podName,
				UID:        types.UID(podUID),
				Controller: ptr.To(true),
			}).
		RequestWithName("container-0-request-0", className).
		RequestWithNameCount("container-1-request-0", className, 2).
		Allocation(implicitExtendedResourceAllocationResultTwoContainers).
		Obj()
	implicitExtendedResourceClaimNoNameTwoContainers = st.MakeResourceClaim().
								Name(specialClaimInMemName).
								GenerateName("my-pod-extended-resources-").
								Namespace(namespace).
								Annotations(map[string]string{"resource.kubernetes.io/extended-resource-claim": "true"}).
								OwnerRef(
			metav1.OwnerReference{
				APIVersion: "v1",
				Kind:       "Pod",
				Name:       podName,
				UID:        types.UID(podUID),
				Controller: ptr.To(true),
			}).
		RequestWithName("container-0-request-0", className).
		RequestWithNameCount("container-1-request-0", className, 2).
		Allocation(implicitExtendedResourceAllocationResultTwoContainers).
		Obj()
	extendedResourceClaimNode2 = st.MakeResourceClaim().
					Name("my-pod-extended-resources-0").
					GenerateName("my-pod-extended-resources-").
					Namespace(namespace).
					Annotations(map[string]string{"resource.kubernetes.io/extended-resource-claim": "true"}).
					OwnerRef(
			metav1.OwnerReference{
				APIVersion: "v1",
				Kind:       "Pod",
				Name:       podName,
				UID:        types.UID(podUID),
				Controller: ptr.To(true),
			}).
		RequestWithName("container-0-request-0", className).
		Allocation(extendedResourceAllocationResultNode2).
		Obj()

	deviceTaint = resourceapi.DeviceTaint{
		Key:    "taint-key",
		Value:  "taint-value",
		Effect: resourceapi.DeviceTaintEffectNoSchedule,
	}

	// for DRA Device Binding Conditions
	bindingConditions        = []string{"condition"}
	bindingFailureConditions = []string{"failed"}

	fabricSlice = func() *resourceapi.ResourceSlice {
		res := st.MakeResourceSlice(nodeName, driver).Device("instance-1").Obj()
		res.Spec.Devices[0].BindsToNode = ptr.To(true)
		res.Spec.Devices[0].BindingConditions = bindingConditions
		res.Spec.Devices[0].BindingFailureConditions = bindingFailureConditions
		res.Spec.NodeSelector = st.MakeNodeSelector().In("metadata.name", []string{nodeName}, st.NodeSelectorTypeMatchFields).Obj()
		return res
	}()

	fabricSlice2 = func() *resourceapi.ResourceSlice {
		res := st.MakeResourceSlice(nodeName, driver2).Device("instance-2").Obj()
		res.Spec.Devices[0].BindsToNode = ptr.To(true)
		res.Spec.Devices[0].BindingConditions = bindingConditions
		res.Spec.Devices[0].BindingFailureConditions = bindingFailureConditions
		res.Spec.NodeSelector = st.MakeNodeSelector().In("metadata.name", []string{nodeName}, st.NodeSelectorTypeMatchFields).Obj()
		return res
	}()

	allocationResultWithBindingConditions = &resourceapi.AllocationResult{
		AllocationTimestamp: new(metav1.Time), // Non-nil, actual value not checked.
		Devices: resourceapi.DeviceAllocationResult{
			Results: []resourceapi.DeviceRequestAllocationResult{{
				Driver:                   driver,
				Pool:                     nodeName,
				Device:                   "instance-1",
				Request:                  "req-1",
				BindingConditions:        bindingConditions,
				BindingFailureConditions: bindingFailureConditions,
			}},
		},
		NodeSelector: st.MakeNodeSelector().In("metadata.name", []string{nodeName}, st.NodeSelectorTypeMatchFields).Obj(),
	}

	allocationResultWithBindingConditions2 = &resourceapi.AllocationResult{
		AllocationTimestamp: new(metav1.Time), // Non-nil, actual value not checked.
		Devices: resourceapi.DeviceAllocationResult{
			Results: []resourceapi.DeviceRequestAllocationResult{{
				Driver:                   driver2,
				Pool:                     nodeName,
				Device:                   "instance-2",
				Request:                  "req-2",
				BindingConditions:        bindingConditions,
				BindingFailureConditions: bindingFailureConditions,
			}},
		},
		NodeSelector: st.MakeNodeSelector().In("metadata.name", []string{nodeName}, st.NodeSelectorTypeMatchFields).Obj(),
	}

	bindClaim = st.FromResourceClaim(allocatedClaim).
			Allocation(allocationResultWithBindingConditions).
			Obj()

	boundClaim = st.FromResourceClaim(allocatedClaim).
			Allocation(allocationResultWithBindingConditions).
			AllocatedDeviceStatuses([]resourceapi.AllocatedDeviceStatus{
			{
				Driver: driver,
				Pool:   nodeName,
				Device: "instance-1",
				Conditions: []metav1.Condition{
					{Type: "condition", Status: metav1.ConditionTrue},
					{Type: "failed", Status: metav1.ConditionFalse},
				},
			},
		}).
		Obj()

	boundClaim2 = st.FromResourceClaim(allocatedClaim2).
			Allocation(allocationResultWithBindingConditions2).
			AllocatedDeviceStatuses([]resourceapi.AllocatedDeviceStatus{
			{
				Driver: driver2,
				Pool:   nodeName,
				Device: "instance-2",
				Conditions: []metav1.Condition{
					{Type: "condition", Status: metav1.ConditionTrue},
					{Type: "failed", Status: metav1.ConditionFalse},
				},
			},
		}).
		Obj()

	failedBindingClaim = st.FromResourceClaim(allocatedClaim).
				Allocation(allocationResultWithBindingConditions).
				AllocatedDeviceStatuses([]resourceapi.AllocatedDeviceStatus{
			{
				Driver: driver,
				Pool:   nodeName,
				Device: "instance-1",
				Conditions: []metav1.Condition{
					{Type: "condition", Status: metav1.ConditionFalse},
					{Type: "failed", Status: metav1.ConditionTrue},
				},
			},
		}).
		Obj()

	failedBindingClaim2 = st.FromResourceClaim(allocatedClaim2).
				Allocation(allocationResultWithBindingConditions2).
				AllocatedDeviceStatuses([]resourceapi.AllocatedDeviceStatus{
			{
				Driver: driver2,
				Pool:   nodeName,
				Device: "instance-2",
				Conditions: []metav1.Condition{
					{Type: "condition", Status: metav1.ConditionFalse},
					{Type: "failed", Status: metav1.ConditionTrue},
				},
			},
		}).
		Obj()

	nodeAllocatableResAllocationResult = &resourceapi.AllocationResult{
		Devices: resourceapi.DeviceAllocationResult{
			Results: []resourceapi.DeviceRequestAllocationResult{{
				Driver:  nodeAllocatableResourceDriver,
				Pool:    nodeName,
				Device:  "numa-0-cpus",
				Request: "req-1",
				ShareID: ptr.To(types.UID("share-123")),
				ConsumedCapacity: map[resourceapi.QualifiedName]apiresource.Quantity{
					nodeAllocatableResourceCapacityName: apiresource.MustParse("1"),
				},
			}},
		},
		NodeSelector: st.MakeNodeSelector().In("metadata.name", []string{nodeName}, st.NodeSelectorTypeMatchFields).Obj(),
	}
)

func taintDevices(slice *resourceapi.ResourceSlice) *resourceapi.ResourceSlice {
	slice = slice.DeepCopy()
	for i := range slice.Spec.Devices {
		slice.Spec.Devices[i].Taints = append(slice.Spec.Devices[i].Taints, deviceTaint)
	}
	return slice
}

var (
	// Node with one "instance-1" device that several claims can share, with 4 "shares".
	workerNodeSliceWithShares = func() *resourceapi.ResourceSlice {
		slice := st.MakeResourceSlice(nodeName, driver).Device("instance-1",
			map[resourceapi.QualifiedName]resourceapi.DeviceCapacity{
				"shares": {Value: apiresource.MustParse("4")},
			},
		).Obj()
		slice.Spec.Devices[0].AllowMultipleAllocations = new(true)
		return slice
	}()
	extendedResourceClaimWithCapacity       = withExtendedResourceCapacity(extendedResourceClaim)
	extendedResourceClaimWithCapacityNoName = withExtendedResourceCapacity(extendedResourceClaimNoName)
)

// withExtendedResourceCapacity returns claim with the capacity request of
// deviceClassWithExtendedResourceCapacity, and that capacity consumed from
// the device allocated for it.
func withExtendedResourceCapacity(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
	claim = claim.DeepCopy()
	capacity := deviceClassWithExtendedResourceCapacity.Spec.ExtendedResourceRequest.Capacity
	claim.Spec.Devices.Requests[0].Exactly.Capacity = capacity
	claim.Status.Allocation.Devices.Results[0].ConsumedCapacity = capacity.Requests
	return claim
}

func reserve(claim *resourceapi.ResourceClaim, pod *v1.Pod) *resourceapi.ResourceClaim {
	return st.FromResourceClaim(claim).
		ReservedForPod(pod.Name, types.UID(pod.UID)).
		Obj()
}

func reserveFor(claim *resourceapi.ResourceClaim, bindings ...resourceapi.ResourceClaimConsumerReference) *resourceapi.ResourceClaim {
	return st.FromResourceClaim(claim).
		ReservedFor(bindings...).
		Obj()
}

// addAllocationTimestamp adds an AllocationTimestamp to a claim.
// Non-nil is all that matters for the go-cmp comparison.
// Test cases involving binding conditions must ensure that they
// have such a non-nil time stamp in their expected claims starting
// with PreBind because PreBind adds it when the feature is on.
func addAllocationTimestamp(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
	claim = claim.DeepCopy()
	claim.Status.Allocation.AllocationTimestamp = new(metav1.Time)
	return claim
}

func adminAccess(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
	claim = claim.DeepCopy()
	for i := range claim.Spec.Devices.Requests {
		claim.Spec.Devices.Requests[i].Exactly.AdminAccess = ptr.To(true)
	}
	if claim.Status.Allocation != nil {
		for i := range claim.Status.Allocation.Devices.Results {
			claim.Status.Allocation.Devices.Results[i].AdminAccess = ptr.To(true)
		}
	}
	return claim
}

func breakCELInClaim(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
	claim = claim.DeepCopy()
	for i := range claim.Spec.Devices.Requests {
		for e := range claim.Spec.Devices.Requests[i].Exactly.Selectors {
			claim.Spec.Devices.Requests[i].Exactly.Selectors[e] = brokenSelector
		}
		if len(claim.Spec.Devices.Requests[i].Exactly.Selectors) == 0 {
			claim.Spec.Devices.Requests[i].Exactly.Selectors = []resourceapi.DeviceSelector{brokenSelector}
		}
	}
	return claim
}

func breakCELInClass(class *resourceapi.DeviceClass) *resourceapi.DeviceClass {
	class = class.DeepCopy()
	for i := range class.Spec.Selectors {
		class.Spec.Selectors[i] = brokenSelector
	}
	if len(class.Spec.Selectors) == 0 {
		class.Spec.Selectors = []resourceapi.DeviceSelector{brokenSelector}
	}

	return class
}

func updateDeviceClassName(claim *resourceapi.ResourceClaim, deviceClassName string) *resourceapi.ResourceClaim {
	claim = claim.DeepCopy()
	for i := range claim.Spec.Devices.Requests {
		// If the firstAvailable list is empty we update the device class name
		// on the base request.
		if len(claim.Spec.Devices.Requests[i].FirstAvailable) == 0 {
			claim.Spec.Devices.Requests[i].Exactly.DeviceClassName = deviceClassName
		} else {
			// If subrequests are specified, update the device class name on
			// all of them.
			for j := range claim.Spec.Devices.Requests[i].FirstAvailable {
				claim.Spec.Devices.Requests[i].FirstAvailable[j].DeviceClassName = deviceClassName
			}
		}
	}
	return claim
}

func getDefaultDynamicResourcesArgs() *config.DynamicResourcesArgs {
	v1dra := &kubeschedulerconfigv1.DynamicResourcesArgs{}
	configv1.SetDefaults_DynamicResourcesArgs(v1dra)
	dra := &config.DynamicResourcesArgs{}
	_ = configv1.Convert_v1_DynamicResourcesArgs_To_config_DynamicResourcesArgs(v1dra, dra, nil)
	return dra
}

// result defines the expected outcome of some operation. It covers
// operation's status and the state of the world (= objects).
type result struct {
	status *fwk.Status
	// changes contains a mapping of name to an update function for
	// the corresponding object. These functions apply exactly the expected
	// changes to a copy of the object as it existed before the operation.
	changes change

	// added contains objects created by the operation.
	added []metav1.Object

	// removed contains objects deleted by the operation.
	removed []metav1.Object

	// assumedClaim is the one claim which is expected to be assumed,
	// nil if none.
	assumedClaim *resourceapi.ResourceClaim

	// inFlightClaims is a list of claims which are expected to be tracked as
	// in flight, nil if none.
	inFlightClaims []metav1.Object

	// extraNodeAllocatableResources is the list of extra node
	// allocatable resources expected to be recorded in CycleState for the node
	// during Filter.
	extraNodeAllocatableResources []v1.ExtraNodeAllocatableResource
}

// change contains functions for modifying objects of a certain type. These
// functions will get called for all objects of that type. If they needs to
// make changes only to a particular instance, then it must check the name.
type change struct {
	claim func(*resourceapi.ResourceClaim) *resourceapi.ResourceClaim
	pod   func(*v1.Pod) *v1.Pod
}
type perNodeResult map[string]result

func (p perNodeResult) forNode(nodeName string) result {
	if p == nil {
		return result{}
	}
	return p[nodeName]
}

type perNodeScoreResult map[string]int64

func (p perNodeScoreResult) forNode(nodeName string) int64 {
	if p == nil {
		return 0
	}
	return p[nodeName]
}

type want struct {
	preenqueue               result
	preFilterResult          *fwk.PreFilterResult
	prefilter                result
	filter                   perNodeResult
	prescore                 result
	scoreResult              perNodeScoreResult
	score                    perNodeResult
	normalizeScoreResult     fwk.NodeScoreList
	normalizeScore           result
	reserve                  result
	unreserve                result
	preBindPreFlightStatus   *fwk.Status
	prebind                  result
	postbind                 result
	postFilterResult         *fwk.PostFilterResult
	podGroupPostFilterResult *fwk.PodGroupPostFilterResult
	postfilter               result

	// unreserveAfterBindFailure, if set, triggers a call to Unreserve
	// after PreBind, as if the actual Bind had failed.
	unreserveAfterBindFailure *result

	// unreserveAfterBindFailureWithPreemption, if set, overrides
	// unreserveAfterBindFailure in TestPluginWithPreemption.
	unreserveAfterBindFailureWithPreemption *result

	// unreserveBeforePreBind, if set, triggers a call to Unreserve
	// before PreBind, as if the some other PreBind plugin had failed.
	unreserveBeforePreBind *result
}

// prepare contains changes for objects in the API server.
// Those changes are applied before running the steps. This can
// be used to simulate concurrent changes by some other entities
// like a resource driver.
type prepare struct {
	filter     change
	prescore   change
	reserve    change
	unreserve  change
	prebind    change
	postbind   change
	postfilter change
}

type testPluginCase struct {
	// patchTestCase gets called right before the test case is tested.
	// It can be used to update time stamps in those test cases
	// which are sensitive to the current time.
	patchTestCase func(tc *testPluginCase)
	// existingPods is a list of pods already running or assumed on nodes.
	// These are pre-populated into the NodeInfo cache for their respective
	// nodes before scheduling the main pod under test.
	existingPods []*v1.Pod

	args      *config.DynamicResourcesArgs
	nodes     []*v1.Node // default if unset is workerNode
	pod       *v1.Pod
	claims    []*resourceapi.ResourceClaim
	classes   []*resourceapi.DeviceClass
	podGroups []*schedulingapi.PodGroup

	inFlightClaims []*resourceapi.ResourceClaim

	// objs get stored directly in the fake client, without passing
	// through reactors, in contrast to the types above.
	objs []apiruntime.Object

	prepare prepare
	want    want

	// otherPluginNodeAllocatableEntries are recorded per node by another plugin before Filter runs.
	otherPluginNodeAllocatableEntries map[string][]v1.ExtraNodeAllocatableResource

	// Invoke Filter with a canceled context.
	cancelFilter bool

	emulatedVersion  string
	featureOverrides featuregatetesting.FeatureOverrides
	skipOnWindows    string
	failPatch        bool
	reactors         []cgotesting.Reactor
	metrics          func(ktesting.TContext, compbasemetrics.Gatherer)
}

// TestConsumedCapacityPreBindHandoff checks that a second claim fits before,
// during, and after the first allocation moves from pending to persisted.
// PreBind can defer pending-allocation cleanup while waiting for binding conditions.
func TestConsumedCapacityPreBindHandoff(t *testing.T) {
	testConsumedCapacityPreBindHandoff(ktesting.Init(t))
}

func testConsumedCapacityPreBindHandoff(tCtx ktesting.TContext) {
	featuregatetesting.SetFeatureGateDuringTest(tCtx, utilfeature.DefaultFeatureGate, features.DRAConsumableCapacity, true)
	first, second := pendingClaim.DeepCopy(), pendingClaim2.DeepCopy()
	for _, claim := range []*resourceapi.ResourceClaim{first, second} {
		claim.Spec.Devices.Requests[0].Exactly.Capacity = &resourceapi.CapacityRequirements{Requests: map[resourceapi.QualifiedName]apiresource.Quantity{"shares": apiresource.MustParse("2")}}
	}
	tc := setup(tCtx, nil, []*v1.Node{workerNode}, []*resourceapi.ResourceClaim{first, second}, []*resourceapi.DeviceClass{deviceClass}, nil, []apiruntime.Object{workerNodeSliceWithShares.DeepCopy()}, feature.NewSchedulerFeaturesFromGates(utilfeature.DefaultFeatureGate), false, nil)
	secondPod := podWithClaimName.DeepCopy()
	secondPod.Name += "-second"
	secondPod.UID += "-second"
	secondPod.Spec.ResourceClaims[0].ResourceClaimName = &claimName2
	filter := func(pod *v1.Pod) (fwk.CycleState, *fwk.Status) {
		state := framework.NewCycleState()
		_, status := tc.p.PreFilter(tCtx, state, pod, tc.nodeInfos)
		require.True(tCtx, status.IsSuccess(), "PreFilter: %v", status)
		return state, tc.p.Filter(tCtx, state, pod, tc.nodeInfos[0])
	}
	cycle, status := filter(podWithClaimName)
	require.True(tCtx, status.IsSuccess())
	require.True(tCtx, tc.p.Reserve(tCtx, cycle, podWithClaimName, nodeName).IsSuccess())
	_, status = filter(secondPod)
	require.True(tCtx, status.IsSuccess(), "one pending allocation consumes two of four shares: %v", status)
	state, err := getStateData(cycle)
	require.NoError(tCtx, err)
	// PreBind may wait for binding conditions after persisting the allocation.
	persisted, cleanup, err := tc.p.bindClaim(tCtx, state, 0, podWithClaimName, nodeName)
	require.NoError(tCtx, err)
	require.NotNil(tCtx, persisted.Status.Allocation)
	require.NotNil(tCtx, cleanup)
	_, status = filter(secondPod)
	require.True(tCtx, status.IsSuccess(), "the persisted allocation must not be counted again while still pending: %v", status)
	cleanup()
	_, status = filter(secondPod)
	require.True(tCtx, status.IsSuccess(), "the persisted allocation remains counted once after cleanup: %v", status)
}

// TestSharedCounterPreBindHandoff checks that capacity and counter consumption
// remain counted once while an allocation moves from pending to persisted and
// PreBind finally removes its pending copy.
func TestSharedCounterPreBindHandoff(t *testing.T) {
	testSharedCounterPreBindHandoff(ktesting.Init(t))
}

func testSharedCounterPreBindHandoff(tCtx ktesting.TContext) {
	featuregatetesting.SetFeatureGatesDuringTest(tCtx, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
		features.DRAPartitionableDevices:     true,
		features.DRAConsumableCapacity:       true,
		features.DRASharedConsumableCapacity: true,
	})
	claim := pendingClaim.DeepCopy()
	claim.Spec.Devices.Requests[0].Exactly.Capacity = &resourceapi.CapacityRequirements{
		Requests: map[resourceapi.QualifiedName]apiresource.Quantity{
			"shares":    apiresource.MustParse("2"),
			"bandwidth": apiresource.MustParse("3"),
		},
	}
	deviceSlice := workerNodeSliceWithShares.DeepCopy()
	deviceSlice.Spec.Pool.ResourceSliceCount = 2
	deviceSlice.Spec.Devices[0].ConsumesCounters = []resourceapi.DeviceCounterConsumption{{
		CounterSet: "shared",
		Counters: map[string]resourceapi.CounterRequirement{
			"bandwidth": {ValueFrom: &resourceapi.CounterValueFrom{CapacityName: "bandwidth"}},
		},
	}}
	counterSlice := &resourceapi.ResourceSlice{
		ObjectMeta: metav1.ObjectMeta{Name: "counter-slice", UID: "counter-slice-uid", ResourceVersion: "1"},
		Spec: resourceapi.ResourceSliceSpec{
			Driver: driver, NodeName: &nodeName, Pool: deviceSlice.Spec.Pool,
			SharedCounters: []resourceapi.CounterSet{{
				Name: "shared", Counters: map[string]resourceapi.Counter{"bandwidth": {Value: apiresource.MustParse("6")}},
			}},
		},
	}
	tc := setup(tCtx, nil, []*v1.Node{workerNode}, []*resourceapi.ResourceClaim{claim}, []*resourceapi.DeviceClass{deviceClass}, nil, []apiruntime.Object{deviceSlice, counterSlice}, feature.NewSchedulerFeaturesFromGates(utilfeature.DefaultFeatureGate), false, nil)
	checkConsumption := func(stage string) {
		tCtx.Helper()
		allocated, err := tc.draManager.ResourceClaims().GatherAllocatedState()
		require.NoError(tCtx, err)
		deviceID := structured.MakeDeviceID(driver, deviceSlice.Spec.Pool.Name, "instance-1")
		require.Len(tCtx, allocated.AggregatedCapacity, 1, stage)
		capacity := allocated.AggregatedCapacity[deviceID][draapi.MakeFullyQualifiedName("shares", deviceID.Driver, draapi.MakeUniqueString)]
		require.NotNil(tCtx, capacity, stage)
		require.Equal(tCtx, "2", capacity.String(), stage)
		require.Equal(tCtx, schedulerapi.CounterConsumptionByDevice{
			deviceID: {{
				{CounterSet: "shared", Counters: map[string]apiresource.Quantity{"bandwidth": apiresource.MustParse("3")}},
			}},
		}, allocated.ConsumedCounters, stage)
	}
	cycle := framework.NewCycleState()
	_, status := tc.p.PreFilter(tCtx, cycle, podWithClaimName, tc.nodeInfos)
	require.True(tCtx, status.IsSuccess(), "PreFilter: %v", status)
	require.True(tCtx, tc.p.Filter(tCtx, cycle, podWithClaimName, tc.nodeInfos[0]).IsSuccess())
	require.True(tCtx, tc.p.Reserve(tCtx, cycle, podWithClaimName, nodeName).IsSuccess())
	checkConsumption("pending")
	state, err := getStateData(cycle)
	require.NoError(tCtx, err)
	persisted, cleanup, err := tc.p.bindClaim(tCtx, state, 0, podWithClaimName, nodeName)
	require.NoError(tCtx, err)
	require.NotNil(tCtx, persisted.Status.Allocation)
	require.NotNil(tCtx, cleanup)
	checkConsumption("persisted but still pending")
	cleanup()
	checkConsumption("after cleanup")
}

// TestResourceSliceUpdatePreservesSharedCounterAllocation verifies that slice
// updates do not resize or revoke existing allocations. A saved charge of 7
// and a new request for 4 initially fit a budget of 12. Reducing the budget to 6
// and removing the allocated device must preserve the existing allocation and
// its recorded charge, blocking the new request. Releasing that allocation
// must then allow the new request.
func TestResourceSliceUpdatePreservesSharedCounterAllocation(t *testing.T) {
	testResourceSliceUpdatePreservesSharedCounterAllocation(ktesting.Init(t))
}

func testResourceSliceUpdatePreservesSharedCounterAllocation(tCtx ktesting.TContext) {
	featuregatetesting.SetFeatureGatesDuringTest(tCtx, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
		features.DRAPartitionableDevices:     true,
		features.DRAConsumableCapacity:       true,
		features.DRASharedConsumableCapacity: true,
	})
	allocated := pendingClaim.DeepCopy()
	allocated.Spec.Devices.Requests[0].Exactly.Capacity = &resourceapi.CapacityRequirements{
		Requests: map[resourceapi.QualifiedName]apiresource.Quantity{"bandwidth": apiresource.MustParse("7")},
	}
	allocated.Status.Allocation = allocationResult.DeepCopy()
	allocated.Status.Allocation.Devices.Results[0].ConsumedCounters = []resourceapi.CounterSetConsumption{{
		CounterSet: "shared", Counters: map[string]apiresource.Quantity{"bandwidth": apiresource.MustParse("7")},
	}}
	allocated = addAllocationTimestamp(allocated)
	candidate := pendingClaim2.DeepCopy()
	candidate.Spec.Devices.Requests[0].Exactly.Capacity = &resourceapi.CapacityRequirements{
		Requests: map[resourceapi.QualifiedName]apiresource.Quantity{"bandwidth": apiresource.MustParse("4")},
	}
	pool := resourceapi.ResourcePool{Name: nodeName, Generation: 1, ResourceSliceCount: 2}
	counterSlice := &resourceapi.ResourceSlice{
		ObjectMeta: metav1.ObjectMeta{Name: "counter-slice", UID: "counter-slice-uid", ResourceVersion: "1"},
		Spec: resourceapi.ResourceSliceSpec{Driver: driver, NodeName: &nodeName, Pool: pool,
			SharedCounters: []resourceapi.CounterSet{{Name: "shared", Counters: map[string]resourceapi.Counter{"bandwidth": {Value: apiresource.MustParse("12")}}}},
		},
	}
	deviceSlice := &resourceapi.ResourceSlice{
		ObjectMeta: metav1.ObjectMeta{Name: "device-slice", UID: "device-slice-uid", ResourceVersion: "1"},
		Spec:       resourceapi.ResourceSliceSpec{Driver: driver, NodeName: &nodeName, Pool: pool},
	}
	for _, name := range []string{"instance-1", "instance-2"} {
		deviceSlice.Spec.Devices = append(deviceSlice.Spec.Devices, resourceapi.Device{
			Name: name,
			ConsumesCounters: []resourceapi.DeviceCounterConsumption{{
				CounterSet: "shared",
				Counters: map[string]resourceapi.CounterRequirement{"bandwidth": {
					ValueFrom: &resourceapi.CounterValueFrom{CapacityName: "bandwidth"},
				}},
			}},
		})
	}
	feats := feature.NewSchedulerFeaturesFromGates(utilfeature.DefaultFeatureGate)
	testCtx := setup(tCtx, nil, []*v1.Node{workerNode}, []*resourceapi.ResourceClaim{allocated, candidate}, []*resourceapi.DeviceClass{deviceClass}, nil, []apiruntime.Object{counterSlice, deviceSlice}, feats, false, nil)
	candidatePod := podWithClaimName.DeepCopy()
	candidatePod.Spec.ResourceClaims[0].ResourceClaimName = &claimName2
	filter := func(pod *v1.Pod) (fwk.CycleState, *fwk.Status) {
		state := framework.NewCycleState()
		_, status := testCtx.p.PreFilter(tCtx, state, pod, testCtx.nodeInfos)
		require.True(tCtx, status.IsSuccess(), "PreFilter: %v", status)
		return state, testCtx.p.Filter(tCtx, state, pod, testCtx.nodeInfos[0])
	}
	_, status := filter(candidatePod)
	require.True(tCtx, status.IsSuccess(), "the new request fits the original budget: %v", status)

	counterSlice = counterSlice.DeepCopy()
	deviceSlice = deviceSlice.DeepCopy()
	counterSlice.Spec.Pool.Generation++
	deviceSlice.Spec.Pool.Generation++
	counterSlice.Spec.SharedCounters[0].Counters["bandwidth"] = resourceapi.Counter{Value: apiresource.MustParse("6")}
	deviceSlice.Spec.Devices = deviceSlice.Spec.Devices[1:]
	var err error
	counterSlice, err = testCtx.client.ResourceV1().ResourceSlices().Update(tCtx, counterSlice, metav1.UpdateOptions{})
	require.NoError(tCtx, err)
	_, err = testCtx.client.ResourceV1().ResourceSlices().Update(tCtx, deviceSlice, metav1.UpdateOptions{})
	require.NoError(tCtx, err)
	require.NoError(tCtx, wait.PollUntilContextTimeout(tCtx, time.Millisecond, 10*time.Second, true, func(context.Context) (bool, error) {
		sliceList, err := testCtx.draManager.ResourceSlices().ListWithDeviceTaintRules()
		if err != nil {
			return false, err
		}
		for _, slice := range sliceList {
			if slice.Spec.Pool.Generation != counterSlice.Spec.Pool.Generation {
				return false, nil
			}
		}
		return len(sliceList) == 2, nil
	}))

	state, status := filter(podWithClaimName)
	require.True(tCtx, status.IsSuccess(), "the allocated claim remains usable after the slice update: %v", status)
	require.True(tCtx, testCtx.p.Reserve(tCtx, state, podWithClaimName, nodeName).IsSuccess())
	require.True(tCtx, testCtx.p.PreBind(tCtx, state, podWithClaimName, nodeName).IsSuccess())
	unchanged, err := testCtx.client.ResourceV1().ResourceClaims(namespace).Get(tCtx, claimName, metav1.GetOptions{})
	require.NoError(tCtx, err)
	require.Equal(tCtx, allocated.Status.Allocation, unchanged.Status.Allocation, "slice updates must not resize or revoke the existing allocation")
	_, status = filter(candidatePod)
	require.True(tCtx, status.IsRejected(), "the saved charge of 7 exceeds the new budget of 6, including after its device disappears: %v", status)

	// Releasing the old allocation frees its saved charge; slice updates alone did not.
	released, err := testCtx.client.ResourceV1().ResourceClaims(namespace).Get(tCtx, claimName, metav1.GetOptions{})
	require.NoError(tCtx, err)
	released.Status.Allocation = nil
	released.Status.ReservedFor = nil
	released, err = testCtx.client.ResourceV1().ResourceClaims(namespace).UpdateStatus(tCtx, released, metav1.UpdateOptions{})
	require.NoError(tCtx, err)
	require.NoError(tCtx, testCtx.draManager.ResourceClaims().AssumeClaimAfterAPICall(released))
	_, status = filter(candidatePod)
	require.True(tCtx, status.IsSuccess(), "the new request fits the reduced budget after release: %v", status)
}

func TestPlugin(t *testing.T) {
	testPlugin(ktesting.Init(t), false /* preemption */)
}

// TestPluginWithPreemption re-runs TestPlugin cases with DRAPreemption enabled,
// verifying identical behavior apart from expected DRAPreemption differences.
func TestPluginWithPreemption(t *testing.T) {
	testPlugin(ktesting.Init(t), true /* preemption */)
}

func TestPreFilterReusesPendingAllocationWithNilNodeSelector(t *testing.T) {
	tCtx := ktesting.Init(t)
	featuregatetesting.SetFeatureGatesDuringTest(tCtx, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
		features.DRAWorkloadResourceClaims: true,
		features.GenericWorkload:           true,
	})

	feats := feature.Features{
		EnableDRAAdminAccess:               true,
		EnableDRADeviceBindingConditions:   true,
		EnableDRAResourceClaimDeviceStatus: true,
		EnableDRASchedulerFilterTimeout:    true,
		EnableDRAWorkloadResourceClaims:    true,
	}
	testCtx := setup(tCtx, nil, []*v1.Node{workerNode}, []*resourceapi.ResourceClaim{pendingPodGroupClaim}, []*resourceapi.DeviceClass{deviceClass}, []*schedulingapi.PodGroup{podGroupWithClaimName}, []apiruntime.Object{workerNodeSlice}, feats, false, nil)

	pendingClaim, err := testCtx.draManager.ResourceClaims().Get(namespace, claimName)
	if err != nil {
		t.Fatalf("Get claim: %v", err)
	}
	allocatedClaim := pendingClaim.DeepCopy()
	allocatedClaim.Status.Allocation = allocationResult.DeepCopy()
	allocatedClaim.Status.Allocation.NodeSelector = nil
	tCtx.ExpectNoError(testCtx.draManager.ResourceClaims().SignalClaimPendingAllocation(allocatedClaim.UID, allocatedClaim))

	podGroupCycleState := framework.NewCycleState()
	podGroupCycleState.Write(stateKey, &podGroupStateData{
		pendingAllocations: map[types.UID]sets.Set[types.UID]{
			allocatedClaim.UID: sets.New[types.UID](groupedPodWithClaimName.UID),
		},
	})
	cycleState := framework.NewCycleState()
	cycleState.SetPodGroupCycleState(podGroupCycleState)
	testCtx.state = cycleState

	nodeInfo := framework.NewNodeInfo()
	nodeInfo.SetNode(workerNode)

	func() {
		defer func() {
			if r := recover(); r != nil {
				t.Errorf("PreFilter panicked: %v", r)
			}
		}()
		_, status := testCtx.p.PreFilter(tCtx, testCtx.state, groupedPodWithClaimName, []fwk.NodeInfo{nodeInfo})
		if !status.IsSuccess() {
			t.Errorf("PreFilter status: %v", status)
		}
	}()

	pluginState, err := getStateData(testCtx.state)
	if err != nil {
		t.Fatalf("getStateData: %v", err)
	}
	if pluginState.informationsForClaim[0].allocation != allocatedClaim.Status.Allocation {
		t.Errorf("allocation pointer mismatch: got %p, want %p",
			pluginState.informationsForClaim[0].allocation, allocatedClaim.Status.Allocation)
	}
	if pluginState.informationsForClaim[0].availableOnNodes != nil {
		t.Errorf("availableOnNodes should be nil, got %v", pluginState.informationsForClaim[0].availableOnNodes)
	}
}

func TestFilterReusesPendingAllocationRequiresDRAOptionalNodeOperations(t *testing.T) {
	tCtx := ktesting.Init(t)
	featuregatetesting.SetFeatureGatesDuringTest(tCtx, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
		features.DRAWorkloadResourceClaims: true,
		features.GenericWorkload:           true,
	})

	feats := feature.Features{
		EnableDRAWorkloadResourceClaims: true,
	}
	testCtx := setup(tCtx, &config.DynamicResourcesArgs{}, []*v1.Node{workerNode, workerNodeWithOptionalNodeOperations}, []*resourceapi.ResourceClaim{pendingPodGroupClaim}, []*resourceapi.DeviceClass{deviceClass}, []*schedulingapi.PodGroup{podGroupWithClaimName}, []apiruntime.Object{workerNodeSlice}, feats, false, nil)

	pendingClaim, err := testCtx.draManager.ResourceClaims().Get(namespace, claimName)
	if err != nil {
		t.Fatalf("Get claim: %v", err)
	}
	allocatedClaim := pendingClaim.DeepCopy()
	allocatedClaim.Status.Allocation = allocationResultWithSkipNodeOperations.DeepCopy()
	allocatedClaim.Status.Allocation.NodeSelector = nil
	tCtx.ExpectNoError(testCtx.draManager.ResourceClaims().SignalClaimPendingAllocation(allocatedClaim.UID, allocatedClaim))

	podGroupCycleState := framework.NewCycleState()
	podGroupCycleState.Write(stateKey, &podGroupStateData{
		pendingAllocations: map[types.UID]sets.Set[types.UID]{
			allocatedClaim.UID: sets.New(groupedPodWithClaimName.UID),
		},
	})
	cycleState := framework.NewCycleState()
	cycleState.SetPodGroupCycleState(podGroupCycleState)
	testCtx.state = cycleState

	nodeInfo := framework.NewNodeInfo()
	nodeInfo.SetNode(workerNode)
	nodeInfoWithFeature := framework.NewNodeInfo()
	nodeInfoWithFeature.SetNode(workerNodeWithOptionalNodeOperations)

	func() {
		defer func() {
			if r := recover(); r != nil {
				t.Errorf("PreFilter panicked: %v", r)
			}
		}()
		_, status := testCtx.p.PreFilter(tCtx, testCtx.state, groupedPodWithClaimName, []fwk.NodeInfo{nodeInfo, nodeInfoWithFeature})
		if !status.IsSuccess() {
			t.Errorf("PreFilter status: %v", status)
		}
	}()

	status := testCtx.p.Filter(context.Background(), testCtx.state, groupedPodWithClaimName, nodeInfo)
	assert.Equal(t, fwk.UnschedulableAndUnresolvable, status.Code())
	assert.Equal(t, fmt.Sprintf("resource claim %s allocation requires DRAOptionalNodeOperations feature on the node", klog.KObj(allocatedClaim)), status.Message())

	statusWithFeature := testCtx.p.Filter(context.Background(), testCtx.state, groupedPodWithClaimName, nodeInfoWithFeature)
	assert.True(t, statusWithFeature.IsSuccess(), "expected success when node has DRAOptionalNodeOperations feature")
}

// TestReserveMixedPendingAndFreshClaims covers a Pod whose first claim reuses
// a pending allocation made by another Pod of the same PodGroup, while its
// second claim needs a fresh allocation. Reserve maps the results collected in
// Filter onto the claims by position, so each result must end up on its own
// claim: the pending claim keeps the pending allocation's device, the fresh
// claim gets a different one.
func TestReserveMixedPendingAndFreshClaims(t *testing.T) {
	tCtx := ktesting.Init(t)
	featuregatetesting.SetFeatureGatesDuringTest(tCtx, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
		features.DRAWorkloadResourceClaims: true,
		features.GenericWorkload:           true,
	})

	feats := feature.Features{
		EnableDRAWorkloadResourceClaims: true,
	}

	pod := st.MakePod().Name(podName).Namespace(namespace).
		UID(podUID).
		PodResourceClaims(v1.PodResourceClaim{Name: resourceName, ResourceClaimName: &claimName}).
		PodResourceClaims(v1.PodResourceClaim{Name: resourceName2, ResourceClaimName: &claimName2}).
		PodGroupName(podGroupName).
		Obj()

	testCtx := setup(tCtx, &config.DynamicResourcesArgs{}, []*v1.Node{workerNode}, []*resourceapi.ResourceClaim{pendingPodGroupClaim, claim2}, []*resourceapi.DeviceClass{deviceClass}, []*schedulingapi.PodGroup{podGroupWithClaimName}, []apiruntime.Object{largeWorkerNodeSlice}, feats, false, nil)

	pendingClaim, err := testCtx.draManager.ResourceClaims().Get(namespace, claimName)
	if err != nil {
		t.Fatalf("Get claim: %v", err)
	}
	pendingClaimAllocated := pendingClaim.DeepCopy()
	// "instance-1" is the device the other Pod reserved for the shared claim.
	pendingClaimAllocated.Status.Allocation = allocationResult.DeepCopy()
	tCtx.ExpectNoError(testCtx.draManager.ResourceClaims().SignalClaimPendingAllocation(pendingClaimAllocated.UID, pendingClaimAllocated))

	podGroupCycleState := framework.NewCycleState()
	podGroupCycleState.Write(stateKey, &podGroupStateData{
		pendingAllocations: map[types.UID]sets.Set[types.UID]{
			pendingClaimAllocated.UID: sets.New(types.UID("previous-pod")),
		},
	})
	cycleState := framework.NewCycleState()
	cycleState.SetPodGroupCycleState(podGroupCycleState)
	testCtx.state = cycleState

	nodeInfo := framework.NewNodeInfo()
	nodeInfo.SetNode(workerNode)

	if _, status := testCtx.p.PreFilter(tCtx, testCtx.state, pod, []fwk.NodeInfo{nodeInfo}); !status.IsSuccess() {
		t.Fatalf("PreFilter status: %v", status)
	}
	if status := testCtx.p.Filter(tCtx, testCtx.state, pod, nodeInfo); !status.IsSuccess() {
		t.Fatalf("Filter status: %v", status)
	}
	if status := testCtx.p.Reserve(tCtx, testCtx.state, pod, nodeName); !status.IsSuccess() {
		t.Fatalf("Reserve status: %v", status)
	}

	pluginState, err := getStateData(testCtx.state)
	if err != nil {
		t.Fatalf("getStateData: %v", err)
	}
	if got := pluginState.informationsForClaim[0].allocation.Devices.Results[0].Device; got != "instance-1" {
		t.Errorf("claim with pending allocation: got device %q, want instance-1", got)
	}
	if got := pluginState.informationsForClaim[1].allocation.Devices.Results[0].Device; got != "instance-2" {
		t.Errorf("claim needing fresh allocation: got device %q, want instance-2", got)
	}
}

func setupCompositeClaim(tCtx ktesting.TContext, initial *resourceapi.ResourceClaim, slice *resourceapi.ResourceSlice) (*testContext, *framework.PodGroupInfo) {
	tCtx.Helper()
	featuregatetesting.SetFeatureGatesDuringTest(tCtx, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
		features.GenericWorkload:                 true,
		features.TopologyAwareWorkloadScheduling: true,
		features.CompositePodGroup:               true,
		features.DRAWorkloadResourceClaims:       true,
	})
	parent := &schedulingapi.CompositePodGroup{
		ObjectMeta: metav1.ObjectMeta{Namespace: namespace, Name: "slice", UID: "slice-uid"},
		Spec:       schedulingapi.CompositePodGroupSpec{ResourceClaims: podGroupWithClaimName.Spec.ResourceClaims},
	}
	pods := []*v1.Pod{groupedPodWithClaimName.DeepCopy(), groupedPodWithClaimName2.DeepCopy()}
	var leaves []*schedulingapi.PodGroup
	var children []*framework.PodGroupInfo
	for i, name := range []string{"prefill", "decode"} {
		leaf := st.MakePodGroup().Name(name).Namespace(namespace).UID(types.UID(name)).Obj()
		leaf.Spec.ParentCompositePodGroupName = &parent.Name
		leaves = append(leaves, leaf)
		pods[i].Spec.SchedulingGroup.PodGroupName = &leaf.Name
		pods[i].Status.ResourceClaimStatuses = []v1.PodResourceClaimStatus{{
			Name: resourceName, ResourceClaimName: &claimName, CompositePodGroupUID: &parent.UID,
		}}
		child := framework.NewPodGroupInfo(fwk.NewGenericPodGroup(leaf))
		child.UnscheduledPods = []*v1.Pod{pods[i]}
		children = append(children, child)
	}
	feats := feature.Features{
		EnableDRADeviceBindingConditions:   true,
		EnableDRAResourceClaimDeviceStatus: true,
		EnableDRASchedulerFilterTimeout:    true,
		EnableDRAWorkloadResourceClaims:    true,
		EnableCompositePodGroup:            true,
	}
	args := getDefaultDynamicResourcesArgs()
	args.BindingTimeout = &metav1.Duration{Duration: time.Second}
	tc := setup(tCtx, args, []*v1.Node{workerNode}, []*resourceapi.ResourceClaim{initial}, []*resourceapi.DeviceClass{deviceClass}, leaves, []apiruntime.Object{slice, parent}, feats, false, nil)
	return tc, framework.NewPodGroupInfo(fwk.NewGenericCompositePodGroup(parent), children...)
}

func newLeafCycleState(root *framework.CycleState) *framework.CycleState {
	placement := framework.NewCycleState()
	placement.SetPodGroupCycleState(root)
	leaf := framework.NewCycleState()
	leaf.SetPlacementCycleState(placement)
	state := framework.NewCycleState()
	state.SetPodGroupCycleState(leaf)
	return state
}

func (tc *testContext) reserveCompositeClaim(tCtx ktesting.TContext, root *framework.CycleState, pod *v1.Pod) *framework.CycleState {
	tCtx.Helper()
	state := newLeafCycleState(root)
	_, status := tc.p.PreFilter(tCtx, state, pod, tc.nodeInfos)
	require.True(tCtx, status.IsSuccess(), "PreFilter: %v", status.AsError())
	status = tc.p.Filter(tCtx, state, pod, tc.nodeInfos[0])
	require.True(tCtx, status.IsSuccess(), "Filter: %v", status.AsError())
	status = tc.p.Reserve(tCtx, state, pod, nodeName)
	require.True(tCtx, status.IsSuccess(), "Reserve: %v", status.AsError())
	return state
}

func TestCompositeClaimRollback(t *testing.T) {
	tCtx := ktesting.Init(t)
	tc, group := setupCompositeClaim(tCtx, claim, st.MakeResourceSlice(nodeName, driver).Device("fabric").Obj())
	pods := group.GetAllUnscheduledPods()
	root := framework.NewCycleState()
	states := make([]*framework.CycleState, len(pods))
	for i, pod := range pods {
		states[i] = tc.reserveCompositeClaim(tCtx, root, pod)
		if i == 0 {
			// Placement evaluation rolls back the trial and then reserves the
			// winner without running another PreFilter.
			tc.p.Unreserve(tCtx, states[i], pod, nodeName)
			require.Empty(t, tc.listInFlightClaims())
			status := tc.p.Reserve(tCtx, states[i], pod, nodeName)
			require.True(t, status.IsSuccess(), "Reserve winning placement: %v", status.AsError())
		}
	}
	require.Len(t, tc.listInFlightClaims(), 1)
	_, status := tc.p.PreFilter(tCtx, newLeafCycleState(framework.NewCycleState()), pods[0], tc.nodeInfos)
	require.Equal(t, fwk.UnschedulableAndUnresolvable, status.Code(), "a separate cycle must not reuse an in-flight allocation")

	tc.p.Unreserve(tCtx, states[0], pods[0], nodeName)
	require.Len(t, tc.listInFlightClaims(), 1, "the sibling is still using the claim")
	tc.p.Unreserve(tCtx, states[1], pods[1], nodeName)
	require.Empty(t, tc.listInFlightClaims())
	retry := newLeafCycleState(root)
	_, status = tc.p.PreFilter(tCtx, retry, pods[0], tc.nodeInfos)
	require.True(t, status.IsSuccess(), "PreFilter after rollback: %v", status.AsError())
	state, err := getStateData(retry)
	require.NoError(t, err)
	assert.Nil(t, state.informationsForClaim[0].allocation, "a rejected placement must not leak into the next attempt")
}

// A ResourceClaim can be released and reallocated without changing its UID.
// A conflict retry must still reserve the devices that passed Filter.
func TestCompositeClaimBindingConflict(t *testing.T) {
	for _, reallocate := range []bool{false, true} {
		t.Run(fmt.Sprintf("reallocate=%t", reallocate), func(t *testing.T) {
			tCtx := ktesting.Init(t)
			existing := claim.DeepCopy()
			existing.Status.Allocation = allocationResult.DeepCopy()
			existing.Status.ReservedFor = []resourceapi.ResourceClaimConsumerReference{{Resource: "pods", Name: "earlier", UID: "old-pod"}}
			tc, group := setupCompositeClaim(tCtx, existing, st.MakeResourceSlice(nodeName, driver).Device("instance-1").Obj())
			pod := group.GetAllUnscheduledPods()[0]
			state := tc.reserveCompositeClaim(tCtx, framework.NewCycleState(), pod)
			state.SetPodGroupCycleState(nil)

			client := tc.client.ResourceV1().ResourceClaims(namespace)
			current, err := client.Get(tCtx, claimName, metav1.GetOptions{})
			require.NoError(t, err)
			if reallocate {
				current.Status = resourceapi.ResourceClaimStatus{}
				current, err = client.UpdateStatus(tCtx, current, metav1.UpdateOptions{})
				require.NoError(t, err)
				current.Status.Allocation = allocationResult.DeepCopy()
				current.Status.Allocation.NodeSelector = st.MakeNodeSelector().In("metadata.name", []string{"other-node"}, st.NodeSelectorTypeMatchFields).Obj()
				current.Status.Allocation.Devices.Results[0].Pool = "other-node"
			}
			other := resourceapi.ResourceClaimConsumerReference{Resource: "pods", Name: "another", UID: "new-pod"}
			current.Status.ReservedFor = []resourceapi.ResourceClaimConsumerReference{other}
			_, err = client.UpdateStatus(tCtx, current, metav1.UpdateOptions{})
			require.NoError(t, err)

			status := tc.p.PreBind(tCtx, state, pod, nodeName)
			got, err := client.Get(tCtx, claimName, metav1.GetOptions{})
			require.NoError(t, err)
			want := []resourceapi.ResourceClaimConsumerReference{other}
			if reallocate {
				require.ErrorContains(t, status.AsError(), "allocation changed")
			} else {
				require.True(t, status.IsSuccess(), "PreBind: %v", status.AsError())
				want = append(want, resourceclaim.CompositeConsumer(group.GetCompositePodGroup()))
			}
			assert.Equal(t, want, got.Status.ReservedFor)
			assert.Equal(t, current.Status.Allocation.Devices, got.Status.Allocation.Devices)
		})
	}
}

// PreBind may need to wait for a driver even if a sibling has already
// reserved the claim. Readiness for a later allocation cannot satisfy it.
func TestCompositeClaimReallocatedWhileWaiting(t *testing.T) {
	tCtx := ktesting.Init(t)
	initial := bindClaim.DeepCopy()
	initial.Status.Allocation.AllocationTimestamp = ptr.To(metav1.Now())
	initial.Status.ReservedFor = []resourceapi.ResourceClaimConsumerReference{{
		APIGroup: schedulingapi.GroupName, Resource: "compositepodgroups", Name: "slice", UID: "slice-uid",
	}}
	tc, group := setupCompositeClaim(tCtx, initial, fabricSlice.DeepCopy())
	pod := group.GetAllUnscheduledPods()[0]
	state := tc.reserveCompositeClaim(tCtx, framework.NewCycleState(), pod)
	state.SetPodGroupCycleState(nil)

	client := tc.client.ResourceV1().ResourceClaims(namespace)
	current, err := client.Get(tCtx, claimName, metav1.GetOptions{})
	require.NoError(t, err)
	current.Status = resourceapi.ResourceClaimStatus{}
	current, err = client.UpdateStatus(tCtx, current, metav1.UpdateOptions{})
	require.NoError(t, err)
	current.Status.Allocation = allocationResult.DeepCopy()
	current.Status.Allocation.NodeSelector = st.MakeNodeSelector().In("metadata.name", []string{"other-node"}, st.NodeSelectorTypeMatchFields).Obj()
	current.Status.ReservedFor = initial.Status.ReservedFor
	current, err = client.UpdateStatus(tCtx, current, metav1.UpdateOptions{})
	require.NoError(t, err)
	require.NoError(t, tc.draManager.ResourceClaims().AssumeClaimAfterAPICall(current))
	status := tc.p.PreBind(tCtx, state, pod, nodeName)
	require.ErrorContains(t, status.AsError(), "allocation changed")
}

func TestCompositeClaimExistingPodReservation(t *testing.T) {
	tCtx := ktesting.Init(t)
	existing := claim.DeepCopy()
	existing.Status.Allocation = allocationResult.DeepCopy()
	for _, pod := range []*v1.Pod{groupedPodWithClaimName, groupedPodWithClaimName2} {
		existing.Status.ReservedFor = append(existing.Status.ReservedFor, resourceapi.ResourceClaimConsumerReference{Resource: "pods", Name: pod.Name, UID: pod.UID})
	}
	tc, group := setupCompositeClaim(tCtx, existing, st.MakeResourceSlice(nodeName, driver).Device("instance-1").Obj())
	pod := group.GetAllUnscheduledPods()[0]
	state := tc.reserveCompositeClaim(tCtx, framework.NewCycleState(), pod)
	state.SetPodGroupCycleState(nil)
	status := tc.p.PreBind(tCtx, state, pod, nodeName)
	require.True(t, status.IsSuccess(), "PreBind: %v", status.AsError())
	got, err := tc.client.ResourceV1().ResourceClaims(namespace).Get(tCtx, claimName, metav1.GetOptions{})
	require.NoError(t, err)
	require.Contains(t, got.Status.ReservedFor, resourceclaim.CompositeConsumer(group.GetCompositePodGroup()))
}

func TestCompositeClaimBindingTimeout(t *testing.T) {
	tCtx := ktesting.Init(t)
	tc, group := setupCompositeClaim(tCtx, claim, fabricSlice.DeepCopy())
	root := framework.NewCycleState()
	pods := group.GetAllUnscheduledPods()
	states := make([]*framework.CycleState, len(pods))
	for i, pod := range pods {
		states[i] = tc.reserveCompositeClaim(tCtx, root, pod)
		states[i].SetPodGroupCycleState(nil)
	}
	for i, pod := range pods {
		status := tc.p.PreBind(tCtx, states[i], pod, nodeName)
		require.ErrorIs(t, status.AsError(), ErrDeviceBindingTimeout)
	}
	for i, pod := range pods {
		tc.p.Unreserve(tCtx, states[i], pod, nodeName)
	}
	require.Empty(t, tc.listInFlightClaims())

	// An assigned sibling may be absent from this scheduling attempt.
	sibling := pods[1].DeepCopy()
	sibling.Spec.NodeName = nodeName
	tc.podGroupManager.AddPodGroupMember(sibling)
	retry := func() *resourceapi.ResourceClaim {
		t.Helper()
		root := framework.NewCycleState()
		state := newLeafCycleState(root)
		_, status := tc.p.PreFilter(tCtx, state, pods[0], tc.nodeInfos)
		require.True(t, status.IsSuccess(), "PreFilter: %v", status.AsError())
		status = tc.p.Filter(tCtx, state, pods[0], tc.nodeInfos[0])
		require.True(t, status.IsRejected(), "Filter: %v", status.AsError())
		_, post := tc.p.PodGroupPostFilter(tCtx, root, group, nil)
		require.Equal(t, fwk.Unschedulable, post.Code(), "PostFilter: %v", post.AsError())
		updated, err := tc.client.ResourceV1().ResourceClaims(namespace).Get(tCtx, claimName, metav1.GetOptions{})
		require.NoError(t, err)
		return updated
	}
	inUse := retry()
	require.NotNil(t, inUse.Status.Allocation)
	require.Equal(t, []resourceapi.ResourceClaimConsumerReference{resourceclaim.CompositeConsumer(group.GetCompositePodGroup())}, inUse.Status.ReservedFor)

	tc.podGroupManager.RemovePodGroupMember(sibling)
	// A running Pod in the same subtree which did not request the
	// shared device must not block recovery of the failed allocation.
	unrelated := sibling.DeepCopy()
	unrelated.Name, unrelated.UID = "unrelated", "unrelated"
	unrelated.Spec.ResourceClaims = nil
	unrelated.Status.ResourceClaimStatuses = nil
	tc.podGroupManager.AddPodGroupMember(unrelated)
	released := retry()
	assert.Nil(t, released.Status.Allocation)
	assert.Empty(t, released.Status.Devices)
	assert.Empty(t, released.Status.ReservedFor)
}

func TestCompositeClaimFeatureDisabled(t *testing.T) {
	for _, disabled := range []string{"CompositePodGroup", "DRAWorkloadResourceClaims"} {
		t.Run(disabled, func(t *testing.T) {
			tCtx := ktesting.Init(t)
			tc, group := setupCompositeClaim(tCtx, claim, fabricSlice.DeepCopy())
			tc.p.fts.EnableCompositePodGroup = disabled != "CompositePodGroup"
			tc.p.fts.EnableDRAWorkloadResourceClaims = disabled != "DRAWorkloadResourceClaims"
			pod := group.GetAllUnscheduledPods()[0].DeepCopy()
			for _, projected := range []bool{true, false} {
				if !projected {
					// A new Pod may still be waiting for its controller.
					pod.Status.ResourceClaimStatuses = nil
				}
				_, status := tc.p.PreFilter(tCtx, newLeafCycleState(framework.NewCycleState()), pod, tc.nodeInfos)
				require.Equal(t, fwk.UnschedulableAndUnresolvable, status.Code(), "projected: %t", projected)
			}
		})
	}
}

// The controller and scheduler can see a group status change at different
// times. A stale skip on the Pod must not bypass the shared allocation.
func TestCompositeClaimPendingProjection(t *testing.T) {
	tCtx := ktesting.Init(t)
	tc, group := setupCompositeClaim(tCtx, claim, fabricSlice.DeepCopy())
	parent := group.GetCompositePodGroup().DeepCopy()
	parent.Spec.ResourceClaims = []schedulingapi.PodGroupResourceClaim{{Name: resourceName, ResourceClaimTemplateName: ptr.To("fabric")}}
	parent.Status.ResourceClaimStatuses = []schedulingapi.PodGroupResourceClaimStatus{{Name: resourceName, ResourceClaimName: &claimName}}
	snapshot := tc.p.fh.SnapshotSharedLister().(*internalcache.Snapshot)
	require.NoError(t, snapshot.RemoveGenericPodGroup(fwk.NewGenericCompositePodGroup(group.GetCompositePodGroup())))
	require.NoError(t, snapshot.AddGenericPodGroup(fwk.NewGenericCompositePodGroup(parent)))
	pod := group.GetAllUnscheduledPods()[0].DeepCopy()
	pod.Spec.ResourceClaims = []v1.PodResourceClaim{{Name: resourceName, ResourceClaimTemplateName: ptr.To("fabric")}}
	pod.Status.ResourceClaimStatuses = []v1.PodResourceClaimStatus{{Name: resourceName}}
	_, status := tc.p.PreFilter(tCtx, newLeafCycleState(framework.NewCycleState()), pod, tc.nodeInfos)
	require.Equal(t, fwk.UnschedulableAndUnresolvable, status.Code())
}

func TestCompositeClaimAfterSkippedTemplate(t *testing.T) {
	tCtx := ktesting.Init(t)
	tc, group := setupCompositeClaim(tCtx, claim, st.MakeResourceSlice(nodeName, driver).Device("fabric").Obj())
	pod := group.GetAllUnscheduledPods()[0].DeepCopy()
	// A status without a generated name intentionally skips the first claim.
	skipped := v1.PodResourceClaim{Name: "unused", ResourceClaimTemplateName: ptr.To("unused-template")}
	pod.Spec.ResourceClaims = append([]v1.PodResourceClaim{skipped}, pod.Spec.ResourceClaims...)
	pod.Status.ResourceClaimStatuses = append(pod.Status.ResourceClaimStatuses, v1.PodResourceClaimStatus{Name: skipped.Name})
	state := tc.reserveCompositeClaim(tCtx, framework.NewCycleState(), pod)
	state.SetPodGroupCycleState(nil)
	status := tc.p.PreBind(tCtx, state, pod, nodeName)
	require.True(t, status.IsSuccess(), "PreBind: %v", status.AsError())
	updated, err := tc.client.ResourceV1().ResourceClaims(namespace).Get(tCtx, claimName, metav1.GetOptions{})
	require.NoError(t, err)
	require.Equal(t, []resourceapi.ResourceClaimConsumerReference{resourceclaim.CompositeConsumer(group.GetCompositePodGroup())}, updated.Status.ReservedFor)
}

// TestUnreserveSharedPendingAllocation covers two Pods of a PodGroup which
// share a pending allocation. The first Pod stores the allocation in PreBind
// and then times out waiting for binding conditions. The second Pod fails in
// PreBind because the claim is already allocated. The claim is reserved for
// the PodGroup, so Unreserve does not update it and nothing refreshes the
// assume cache afterwards. The stored allocation must stay in the assume cache
// when the Pod which releases the pending allocation last is not the one which
// stored it, even when the informer copy is the claim from before PreBind.
func TestUnreserveSharedPendingAllocation(t *testing.T) {
	tCtx := ktesting.Init(t)
	featuregatetesting.SetFeatureGatesDuringTest(tCtx, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
		features.DRAWorkloadResourceClaims: true,
		features.GenericWorkload:           true,
	})
	feats := feature.Features{
		EnableDRAAdminAccess:               true,
		EnableDRADeviceBindingConditions:   true,
		EnableDRAResourceClaimDeviceStatus: true,
		EnableDRASchedulerFilterTimeout:    true,
		EnableDRAWorkloadResourceClaims:    true,
	}
	args := getDefaultDynamicResourcesArgs()
	// Time out quickly in PreBind. There's no controller which sets the
	// binding conditions.
	args.BindingTimeout = &metav1.Duration{Duration: time.Second}
	testCtx := setup(tCtx, args, []*v1.Node{workerNode}, []*resourceapi.ResourceClaim{pendingPodGroupClaim}, []*resourceapi.DeviceClass{deviceClass}, []*schedulingapi.PodGroup{podGroupWithClaimName}, []apiruntime.Object{fabricSlice}, feats, false, nil)

	pods := []*v1.Pod{groupedPodWithClaimName, groupedPodWithClaimName2}
	states := make([]*framework.CycleState, len(pods))
	podGroupCycleState := framework.NewCycleState()
	for i, pod := range pods {
		states[i] = framework.NewCycleState()
		states[i].SetPodGroupCycleState(podGroupCycleState)
		_, status := testCtx.p.PreFilter(tCtx, states[i], pod, testCtx.nodeInfos)
		require.True(tCtx, status.IsSuccess(), "PreFilter %s: %v", pod.Name, status.AsError())
		status = testCtx.p.Filter(tCtx, states[i], pod, testCtx.nodeInfos[0])
		require.True(tCtx, status.IsSuccess(), "Filter %s: %v", pod.Name, status.AsError())
		status = testCtx.p.Reserve(tCtx, states[i], pod, nodeName)
		require.True(tCtx, status.IsSuccess(), "Reserve %s: %v", pod.Name, status.AsError())
	}
	for _, state := range states {
		// PodGroup cycle state is cleared before asynchronous binding.
		state.SetPodGroupCycleState(nil)
	}
	claimBeforePreBind, err := testCtx.client.ResourceV1().ResourceClaims(namespace).Get(tCtx, claimName, metav1.GetOptions{})
	tCtx.ExpectNoError(err, "get claim before PreBind")

	status := testCtx.p.PreBind(tCtx, states[0], pods[0], nodeName)
	require.ErrorIs(tCtx, status.AsError(), ErrDeviceBindingTimeout, "PreBind of the Pod which stores the allocation")
	status = testCtx.p.PreBind(tCtx, states[1], pods[1], nodeName)
	require.ErrorContains(tCtx, status.AsError(), "got allocated elsewhere in the meantime", "PreBind of the other Pod")
	storedClaim, err := testCtx.client.ResourceV1().ResourceClaims(namespace).Get(tCtx, claimName, metav1.GetOptions{})
	tCtx.ExpectNoError(err, "get claim")
	require.NotNil(tCtx, storedClaim.Status.Allocation, "allocation stored by PreBind")
	testCtx.assumeAheadOfInformer(tCtx, claimBeforePreBind, storedClaim)

	testCtx.p.Unreserve(tCtx, states[0], pods[0], nodeName)
	testCtx.p.Unreserve(tCtx, states[1], pods[1], nodeName)

	assert.Empty(tCtx, testCtx.listInFlightClaims(), "in-flight claims")
	assumedClaim, err := testCtx.draManager.ResourceClaims().Get(namespace, claimName)
	tCtx.ExpectNoError(err, "get claim from assume cache")
	assert.NotNil(tCtx, assumedClaim.Status.Allocation, "allocation in the assume cache")
	allocatedDevices, err := testCtx.draManager.ResourceClaims().ListAllAllocatedDevices()
	tCtx.ExpectNoError(err, "list allocated devices")
	device := storedClaim.Status.Allocation.Devices.Results[0]
	assert.True(tCtx, allocatedDevices.Has(schedulerapi.MakeDeviceID(device.Driver, device.Pool, device.Device)), "allocated devices: %v", allocatedDevices.UnsortedList())
}

// TestUnreserveExtendedResourceClaimAfterAllocationInPreBind covers PreBind
// creating the extended resource claim and storing its allocation, then
// failing to patch the Pod status. Unreserve cannot delete the claim because
// removing the finalizer fails, so the claim stays allocated in the API server
// and nothing refreshes the assume cache afterwards. The stored allocation must
// stay in the assume cache even when the informer copy is the created claim
// without it.
func TestUnreserveExtendedResourceClaimAfterAllocationInPreBind(t *testing.T) {
	tCtx := ktesting.Init(t)
	featuregatetesting.SetFeatureGateDuringTest(tCtx, utilfeature.DefaultFeatureGate, features.DRAExtendedResource, true)
	feats := feature.Features{
		EnableDRAAdminAccess:               true,
		EnableDRADeviceBindingConditions:   true,
		EnableDRAResourceClaimDeviceStatus: true,
		EnableDRASchedulerFilterTimeout:    true,
		EnableDRAExtendedResource:          true,
	}
	failFinalizerRemoval := &cgotesting.SimpleReactor{
		Verb:     "update",
		Resource: "resourceclaims",
		Reaction: func(action cgotesting.Action) (handled bool, ret apiruntime.Object, err error) {
			claim, ok := action.(cgotesting.UpdateAction).GetObject().(*resourceapi.ResourceClaim)
			if ok && action.GetSubresource() == "" && !slices.Contains(claim.Finalizers, resourceapi.Finalizer) {
				return true, nil, apierrors.NewBadRequest("remove finalizer error")
			}
			return false, nil, nil
		},
	}
	// failPatch makes PreBind fail when patching the Pod status.
	testCtx := setup(tCtx, nil, []*v1.Node{workerNode}, nil, []*resourceapi.DeviceClass{deviceClassWithExtendResourceName}, nil, []apiruntime.Object{workerNodeSlice, podWithExtendedResourceName}, feats, true, []cgotesting.Reactor{failFinalizerRemoval})
	pod := podWithExtendedResourceName

	_, status := testCtx.p.PreFilter(tCtx, testCtx.state, pod, testCtx.nodeInfos)
	require.True(tCtx, status.IsSuccess(), "PreFilter: %v", status.AsError())
	status = testCtx.p.Filter(tCtx, testCtx.state, pod, testCtx.nodeInfos[0])
	require.True(tCtx, status.IsSuccess(), "Filter: %v", status.AsError())
	status = testCtx.p.Reserve(tCtx, testCtx.state, pod, nodeName)
	require.True(tCtx, status.IsSuccess(), "Reserve: %v", status.AsError())
	status = testCtx.p.PreBind(tCtx, testCtx.state, pod, nodeName)
	require.ErrorContains(tCtx, status.AsError(), "patch error", "PreBind")

	state, err := getStateData(testCtx.state)
	tCtx.ExpectNoError(err, "get state data")
	createdClaim := state.claims.extendedResourceClaim()
	storedClaim, err := testCtx.client.ResourceV1().ResourceClaims(namespace).Get(tCtx, createdClaim.Name, metav1.GetOptions{})
	tCtx.ExpectNoError(err, "get claim")
	require.NotNil(tCtx, storedClaim.Status.Allocation, "allocation stored by PreBind")
	testCtx.assumeAheadOfInformer(tCtx, createdClaim, storedClaim)

	testCtx.p.Unreserve(tCtx, testCtx.state, pod, nodeName)

	assert.Empty(tCtx, testCtx.listInFlightClaims(), "in-flight claims")
	assumedClaim, err := testCtx.draManager.ResourceClaims().Get(namespace, createdClaim.Name)
	tCtx.ExpectNoError(err, "get claim from assume cache")
	assert.NotNil(tCtx, assumedClaim.Status.Allocation, "allocation in the assume cache")
	allocatedDevices, err := testCtx.draManager.ResourceClaims().ListAllAllocatedDevices()
	tCtx.ExpectNoError(err, "list allocated devices")
	device := storedClaim.Status.Allocation.Devices.Results[0]
	assert.True(tCtx, allocatedDevices.Has(schedulerapi.MakeDeviceID(device.Driver, device.Pool, device.Device)), "allocated devices: %v", allocatedDevices.UnsortedList())
}

func testPlugin(tCtx ktesting.TContext, preemption bool) {
	testcases := map[string]testPluginCase{
		"empty-with-extended-resources-disabled": {
			emulatedVersion:  "1.36",
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRAExtendedResource: false},
			pod:              st.MakePod().Name("foo").Namespace("default").Obj(),
			want: want{
				prefilter: result{
					status: fwk.NewStatus(fwk.Skip),
				},
				postfilter: result{
					status: fwk.NewStatus(fwk.Unschedulable),
				},
				preBindPreFlightStatus: fwk.NewStatus(fwk.Skip),
			},
		},
		"empty-with-extended-resources-enabled": {
			pod: st.MakePod().Name("foo").Namespace("default").Obj(),
			want: want{
				prefilter: result{
					status: fwk.NewStatus(fwk.Skip),
				},
				postfilter: result{
					status: fwk.NewStatus(fwk.Unschedulable),
				},
				preBindPreFlightStatus: fwk.NewStatus(fwk.Skip),
			},
		},
		"claim-reference": {
			pod:    podWithClaimName,
			claims: []*resourceapi.ResourceClaim{allocatedClaim, otherClaim},
			want: want{
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(allocatedClaim, podWithClaimName)),
					changes: change{
						claim: func(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							if claim.Name == claimName {
								claim = claim.DeepCopy()
								claim.Status.ReservedFor = inUseClaim.Status.ReservedFor
								claim = addAllocationTimestamp(claim)
							}
							return claim
						},
					},
				},
			},
		},
		"claim-template": {
			pod:    podWithClaimTemplateInStatus,
			claims: []*resourceapi.ResourceClaim{allocatedClaim, otherClaim},
			want: want{
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(allocatedClaim, podWithClaimTemplateInStatus)),
					changes: change{
						claim: func(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							if claim.Name == claimName {
								claim = claim.DeepCopy()
								claim.Status.ReservedFor = inUseClaim.Status.ReservedFor
								claim = addAllocationTimestamp(claim)
							}
							return claim
						},
					},
				},
			},
		},
		"podgroup-claim-reference-feature-disabled-reserves-for-pod": {
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRAWorkloadResourceClaims: false},
			pod:              groupedPodWithClaimName,
			podGroups:        []*schedulingapi.PodGroup{podGroupWithClaimName},
			claims:           []*resourceapi.ResourceClaim{allocatedPodGroupClaim, otherClaim},
			want: want{
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(allocatedPodGroupClaim, groupedPodWithClaimName)),
					changes: change{
						claim: func(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							if claim.Name == claimName {
								claim = claim.DeepCopy()
								claim.Status.ReservedFor = inUseClaim.Status.ReservedFor
								claim = addAllocationTimestamp(claim)
							}
							return claim
						},
					},
				},
			},
		},
		"podgroup-claim-reference": {
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRAWorkloadResourceClaims: true, features.GenericWorkload: true},
			pod:              groupedPodWithClaimName,
			podGroups:        []*schedulingapi.PodGroup{podGroupWithClaimName},
			claims:           []*resourceapi.ResourceClaim{allocatedPodGroupClaim, otherClaim},
			want: want{
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserveFor(allocatedPodGroupClaim, podGroupReservation)),
					changes: change{
						claim: func(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							if claim.Name == claimName {
								claim = claim.DeepCopy()
								claim.Status.ReservedFor = inUseClaimByPodGroup.Status.ReservedFor
								claim = addAllocationTimestamp(claim)
							}
							return claim
						},
					},
				},
			},
		},
		"podgroup-claim-template": {
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRAWorkloadResourceClaims: true, features.GenericWorkload: true},
			pod:              groupedPodWithClaimTemplateInStatus,
			podGroups:        []*schedulingapi.PodGroup{podGroupWithClaimTemplate},
			claims:           []*resourceapi.ResourceClaim{allocatedPodGroupClaim, otherClaim},
			want: want{
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserveFor(allocatedPodGroupClaim, podGroupReservation)),
					changes: change{
						claim: func(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							if claim.Name == claimName {
								claim = claim.DeepCopy()
								claim.Status.ReservedFor = inUseClaimByPodGroup.Status.ReservedFor
								claim = addAllocationTimestamp(claim)
							}
							return claim
						},
					},
				},
			},
		},
		"missing-claim": {
			pod:    podWithClaimTemplate, // status not set
			claims: []*resourceapi.ResourceClaim{allocatedClaim, otherClaim},
			want: want{
				preenqueue: result{
					status: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `pod "default/my-pod": ResourceClaim not created yet`),
				},
			},
		},
		"deleted-claim": {
			pod: podWithClaimTemplateInStatus,
			claims: func() []*resourceapi.ResourceClaim {
				claim := allocatedClaim.DeepCopy()
				claim.DeletionTimestamp = &metav1.Time{Time: time.Now()}
				return []*resourceapi.ResourceClaim{claim}
			}(),
			want: want{
				preenqueue: result{
					status: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `resourceclaim "my-pod-my-resource" is being deleted`),
				},
			},
		},
		"wrong-claim": {
			pod: podWithClaimTemplateInStatus,
			claims: func() []*resourceapi.ResourceClaim {
				claim := allocatedClaim.DeepCopy()
				claim.OwnerReferences[0].UID += "123"
				return []*resourceapi.ResourceClaim{claim}
			}(),
			want: want{
				preenqueue: result{
					status: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, "ResourceClaim default/my-pod-my-resource was not created for Pod default/my-pod (Pod is not owner)"),
				},
			},
		},
		"no-resources": {
			pod:     podWithClaimName,
			claims:  []*resourceapi.ResourceClaim{pendingClaim},
			classes: []*resourceapi.DeviceClass{deviceClass},
			want: want{
				filter: perNodeResult{
					workerNode.Name: {
						status: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `cannot allocate all claims`),
					},
				},
				postfilter: result{
					status: fwk.NewStatus(fwk.Unschedulable),
				},
			},
		},
		"with-resources": {
			pod:     podWithClaimName,
			claims:  []*resourceapi.ResourceClaim{pendingClaim},
			classes: []*resourceapi.DeviceClass{deviceClass},
			objs:    []apiruntime.Object{workerNodeSlice},
			want: want{
				reserve: result{
					inFlightClaims: []metav1.Object{allocatedClaim},
				},
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(allocatedClaim, podWithClaimName)),
					changes: change{
						claim: func(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							if claim.Name == claimName {
								claim = claim.DeepCopy()
								claim.Finalizers = allocatedClaim.Finalizers
								claim.Status = inUseClaim.Status
								claim = addAllocationTimestamp(claim)
							}
							return claim
						},
					},
				},
				postbind: result{
					assumedClaim: reserve(allocatedClaim, podWithClaimName),
				},
			},
		},
		"podgroup-with-resources": {
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRAWorkloadResourceClaims: true, features.GenericWorkload: true},
			pod:              groupedPodWithClaimName,
			podGroups:        []*schedulingapi.PodGroup{podGroupWithClaimName},
			claims:           []*resourceapi.ResourceClaim{pendingPodGroupClaim},
			classes:          []*resourceapi.DeviceClass{deviceClass},
			objs:             []apiruntime.Object{workerNodeSlice},
			want: want{
				reserve: result{
					inFlightClaims: []metav1.Object{allocatedPodGroupClaim},
				},
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserveFor(allocatedPodGroupClaim, podGroupReservation)),
					changes: change{
						claim: func(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							if claim.Name == claimName {
								claim = claim.DeepCopy()
								claim.Finalizers = allocatedPodGroupClaim.Finalizers
								claim.Status = inUseClaimByPodGroup.Status
								claim = addAllocationTimestamp(claim)
							}
							return claim
						},
					},
				},
			},
		},
		"podgroup-with-resources-feature-disabled-reserves-for-pod": {
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRAWorkloadResourceClaims: false},
			pod:              groupedPodWithClaimName,
			podGroups:        []*schedulingapi.PodGroup{podGroupWithClaimName},
			claims:           []*resourceapi.ResourceClaim{pendingPodGroupClaim},
			classes:          []*resourceapi.DeviceClass{deviceClass},
			objs:             []apiruntime.Object{workerNodeSlice},
			want: want{
				reserve: result{
					inFlightClaims: []metav1.Object{allocatedPodGroupClaim},
				},
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(allocatedPodGroupClaim, groupedPodWithClaimName)),
					changes: change{
						claim: func(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							if claim.Name == claimName {
								claim = claim.DeepCopy()
								claim.Finalizers = allocatedClaim.Finalizers
								claim.Status = inUseClaim.Status
								claim = addAllocationTimestamp(claim)
							}
							return claim
						},
					},
				},
			},
		},
		"with-resources-has-finalizer": {
			// As before. but the finalizer is already set. Could happen if
			// the scheduler got interrupted.
			pod: podWithClaimName,
			claims: func() []*resourceapi.ResourceClaim {
				claim := pendingClaim
				claim.Finalizers = allocatedClaim.Finalizers
				return []*resourceapi.ResourceClaim{claim}
			}(),
			classes: []*resourceapi.DeviceClass{deviceClass},
			objs:    []apiruntime.Object{workerNodeSlice},
			want: want{
				reserve: result{
					inFlightClaims: []metav1.Object{allocatedClaim},
				},
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(allocatedClaim, podWithClaimName)),
					changes: change{
						claim: func(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							if claim.Name == claimName {
								claim = claim.DeepCopy()
								claim.Status = inUseClaim.Status
								claim = addAllocationTimestamp(claim)
							}
							return claim
						},
					},
				},
				postbind: result{
					assumedClaim: reserve(allocatedClaim, podWithClaimName),
				},
			},
		},
		"with-resources-finalizer-gets-removed": {
			// As before. but the finalizer is already set. Then it gets
			// removed before the scheduler reaches PreBind.
			pod: podWithClaimName,
			claims: func() []*resourceapi.ResourceClaim {
				claim := pendingClaim
				claim.Finalizers = allocatedClaim.Finalizers
				return []*resourceapi.ResourceClaim{claim}
			}(),
			classes: []*resourceapi.DeviceClass{deviceClass},
			objs:    []apiruntime.Object{workerNodeSlice},
			prepare: prepare{
				prebind: change{
					claim: func(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
						claim.Finalizers = nil
						return claim
					},
				},
			},
			want: want{
				reserve: result{
					inFlightClaims: []metav1.Object{allocatedClaim},
				},
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(allocatedClaim, podWithClaimName)),
					changes: change{
						claim: func(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							if claim.Name == claimName {
								claim = claim.DeepCopy()
								claim.Finalizers = allocatedClaim.Finalizers
								claim.Status = inUseClaim.Status
								claim = addAllocationTimestamp(claim)
							}
							return claim
						},
					},
				},
				postbind: result{
					assumedClaim: reserve(allocatedClaim, podWithClaimName),
				},
			},
		},
		"with-resources-finalizer-gets-added": {
			// No finalizer initially, then it gets added before
			// the scheduler reaches PreBind. Shouldn't happen?
			pod:     podWithClaimName,
			claims:  []*resourceapi.ResourceClaim{pendingClaim},
			classes: []*resourceapi.DeviceClass{deviceClass},
			objs:    []apiruntime.Object{workerNodeSlice},
			prepare: prepare{
				prebind: change{
					claim: func(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
						claim.Finalizers = allocatedClaim.Finalizers
						return claim
					},
				},
			},
			want: want{
				reserve: result{
					inFlightClaims: []metav1.Object{allocatedClaim},
				},
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(allocatedClaim, podWithClaimName)),
					changes: change{
						claim: func(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							if claim.Name == claimName {
								claim = claim.DeepCopy()
								claim.Status = inUseClaim.Status
								claim = addAllocationTimestamp(claim)
							}
							return claim
						},
					},
				},
				postbind: result{
					assumedClaim: reserve(allocatedClaim, podWithClaimName),
				},
			},
		},
		"skip-bind": {
			pod:     podWithClaimName,
			claims:  []*resourceapi.ResourceClaim{pendingClaim},
			classes: []*resourceapi.DeviceClass{deviceClass},
			objs:    []apiruntime.Object{workerNodeSlice},
			want: want{
				reserve: result{
					inFlightClaims: []metav1.Object{allocatedClaim},
				},
				unreserveBeforePreBind: &result{},
			},
		},
		"exhausted-resources-in-informer-cache": {
			pod:     podWithClaimName,
			claims:  []*resourceapi.ResourceClaim{pendingClaim, otherAllocatedClaim},
			classes: []*resourceapi.DeviceClass{deviceClass},
			objs:    []apiruntime.Object{workerNodeSlice},
			want: want{
				filter: perNodeResult{
					workerNode.Name: {
						status: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `cannot allocate all claims`),
					},
				},
				postfilter: result{
					status: fwk.NewStatus(fwk.Unschedulable),
				},
			},
		},
		"exhausted-resources-in-flight-claim": {
			pod:            podWithClaimName,
			claims:         []*resourceapi.ResourceClaim{pendingClaim, otherClaim},
			inFlightClaims: []*resourceapi.ResourceClaim{otherAllocatedClaim},
			classes:        []*resourceapi.DeviceClass{deviceClass},
			objs:           []apiruntime.Object{workerNodeSlice},
			want: want{
				preenqueue: result{
					inFlightClaims: []metav1.Object{otherAllocatedClaim},
				},
				prefilter: result{
					inFlightClaims: []metav1.Object{otherAllocatedClaim},
				},
				filter: perNodeResult{
					workerNode.Name: {
						inFlightClaims: []metav1.Object{otherAllocatedClaim},
						status:         fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `cannot allocate all claims`),
					},
				},
				postfilter: result{
					inFlightClaims: []metav1.Object{otherAllocatedClaim},
					status:         fwk.NewStatus(fwk.Unschedulable),
				},
			},
		},
		"other-resources-in-flight-claim": {
			pod:            podWithClaimName,
			claims:         []*resourceapi.ResourceClaim{pendingClaim, otherClaim},
			inFlightClaims: []*resourceapi.ResourceClaim{otherAllocatedClaimOtherDevice},
			classes:        []*resourceapi.DeviceClass{deviceClass},
			objs:           []apiruntime.Object{workerNodeSlice},
			want: want{
				preenqueue: result{
					inFlightClaims: []metav1.Object{otherAllocatedClaimOtherDevice},
				},
				prefilter: result{
					inFlightClaims: []metav1.Object{otherAllocatedClaimOtherDevice},
				},
				filter: perNodeResult{
					workerNode.Name: {
						inFlightClaims: []metav1.Object{otherAllocatedClaimOtherDevice},
					},
				},
				reserve: result{
					inFlightClaims: []metav1.Object{allocatedClaim, otherAllocatedClaimOtherDevice},
				},
				prebind: result{
					inFlightClaims: []metav1.Object{otherAllocatedClaimOtherDevice},
					assumedClaim:   addAllocationTimestamp(reserve(allocatedClaim, podWithClaimName)),
					changes: change{
						claim: func(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							if claim.Name == claimName {
								claim = claim.DeepCopy()
								claim.Status = inUseClaim.Status
								claim = addAllocationTimestamp(claim)
							}
							return claim
						},
					},
				},
				postbind: result{
					inFlightClaims: []metav1.Object{allocatedClaim, otherAllocatedClaimOtherDevice},
					assumedClaim:   reserve(allocatedClaim, podWithClaimName),
				},
			},
		},

		// The two test cases for device tainting only need to cover
		// whether the feature gate is passed through to the allocator
		// correctly. The actual logic around device taints and allocation
		// is in the allocator.
		"tainted-device-disabled": {
			emulatedVersion:  "1.37",
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRADeviceTaints: false},
			pod:              podWithClaimName,
			claims:           []*resourceapi.ResourceClaim{pendingClaim},
			classes:          []*resourceapi.DeviceClass{deviceClass},
			objs:             []apiruntime.Object{taintDevices(workerNodeSlice)},
			want: want{
				reserve: result{
					inFlightClaims: []metav1.Object{allocatedClaim},
				},
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(allocatedClaim, podWithClaimName)),
					changes: change{
						claim: func(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							if claim.Name == claimName {
								claim = claim.DeepCopy()
								claim.Finalizers = allocatedClaim.Finalizers
								claim.Status = inUseClaim.Status
								claim = addAllocationTimestamp(claim)
							}
							return claim
						},
					},
				},
				postbind: result{
					assumedClaim: reserve(allocatedClaim, podWithClaimName),
				},
			},
		},
		"tainted-device-enabled": {
			pod:     podWithClaimName,
			claims:  []*resourceapi.ResourceClaim{pendingClaim},
			classes: []*resourceapi.DeviceClass{deviceClass},
			objs:    []apiruntime.Object{taintDevices(workerNodeSlice)},
			want: want{
				filter: perNodeResult{
					workerNode.Name: {
						status: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `cannot allocate all claims`),
					},
				},
				postfilter: result{
					status: fwk.NewStatus(fwk.Unschedulable),
				},
			},
		},

		"request-admin-access-with-DRAAdminAccess-featuregate": {
			// When the DRAAdminAccess feature gate is enabled,
			// Because the pending claim asks for admin access,
			// allocation succeeds despite resources being exhausted.
			pod:     podWithClaimName,
			claims:  []*resourceapi.ResourceClaim{adminAccess(pendingClaim), otherAllocatedClaim},
			classes: []*resourceapi.DeviceClass{deviceClass},
			objs:    []apiruntime.Object{workerNodeSlice},
			want: want{
				reserve: result{
					inFlightClaims: []metav1.Object{adminAccess(allocatedClaim)},
				},
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(adminAccess(allocatedClaim), podWithClaimName)),
					changes: change{
						claim: func(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							if claim.Name == claimName {
								claim = claim.DeepCopy()
								claim.Finalizers = allocatedClaim.Finalizers
								claim.Status = adminAccess(inUseClaim).Status
								claim = addAllocationTimestamp(claim)
							}
							return claim
						},
					},
				},
				postbind: result{
					assumedClaim: reserve(adminAccess(allocatedClaim), podWithClaimName),
				},
			},
		},
		"request-admin-access-without-DRAAdminAccess-featuregate": {
			emulatedVersion:  "1.35",
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRAAdminAccess: false},
			// When the DRAAdminAccess feature gate is disabled,
			// even though the pending claim requests admin access,
			// the scheduler returns an error.
			pod:     podWithClaimName,
			claims:  []*resourceapi.ResourceClaim{adminAccess(pendingClaim), otherAllocatedClaim},
			classes: []*resourceapi.DeviceClass{deviceClass},
			objs:    []apiruntime.Object{workerNodeSlice},
			want: want{
				filter: perNodeResult{
					workerNode.Name: {
						status: fwk.NewStatus(fwk.Error, `claim default/my-pod-my-resource, request req-1: admin access is requested, but the feature is disabled`),
					},
				},
			},
		},

		"structured-ignore-allocated-admin-access": {
			// The allocated claim uses admin access, so a second claim may use
			// the same device.
			pod:     podWithClaimName,
			claims:  []*resourceapi.ResourceClaim{pendingClaim, adminAccess(otherAllocatedClaim)},
			classes: []*resourceapi.DeviceClass{deviceClass},
			objs:    []apiruntime.Object{workerNodeSlice},
			want: want{
				reserve: result{
					inFlightClaims: []metav1.Object{allocatedClaim},
				},
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(allocatedClaim, podWithClaimName)),
					changes: change{
						claim: func(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							if claim.Name == claimName {
								claim = claim.DeepCopy()
								claim.Finalizers = allocatedClaim.Finalizers
								claim.Status = inUseClaim.Status
								claim = addAllocationTimestamp(claim)
							}
							return claim
						},
					},
				},
				postbind: result{
					assumedClaim: reserve(allocatedClaim, podWithClaimName),
				},
			},
		},

		"claim-parameters-CEL-runtime-error": {
			pod:     podWithClaimName,
			claims:  []*resourceapi.ResourceClaim{breakCELInClaim(pendingClaim)},
			classes: []*resourceapi.DeviceClass{deviceClass},
			objs:    []apiruntime.Object{workerNodeSlice},
			want: want{
				filter: perNodeResult{
					workerNode.Name: {
						status: fwk.AsStatus(errors.New(`claim default/my-pod-my-resource: selector #0 on device some-driver/worker/instance-1: CEL runtime error: no such key: ` + string(attrName) + `. consider using CEL optional chaining (.? followed by orValue()) or guarding the check with has() for optional fields`)),
					},
				},
			},
		},

		"class-parameters-CEL-runtime-error": {
			pod:     podWithClaimName,
			claims:  []*resourceapi.ResourceClaim{pendingClaim},
			classes: []*resourceapi.DeviceClass{breakCELInClass(deviceClass)},
			objs:    []apiruntime.Object{workerNodeSlice},
			want: want{
				filter: perNodeResult{
					workerNode.Name: {
						status: fwk.AsStatus(errors.New(`class my-resource-class: selector #0 on device some-driver/worker/instance-1: CEL runtime error: no such key: ` + string(attrName) + `. consider using CEL optional chaining (.? followed by orValue()) or guarding the check with has() for optional fields`)),
					},
				},
			},
		},

		// When pod scheduling encounters CEL runtime errors for some nodes, but not all,
		// it should still not schedule the pod because there is something wrong with it.
		// Scheduling it would make it harder to detect that there is a problem.
		//
		// This matches the "keeps pod pending because of CEL runtime errors" E2E test.
		"CEL-runtime-error-for-one-of-two-nodes": {
			nodes:   []*v1.Node{workerNode, workerNode2},
			pod:     podWithClaimName,
			claims:  []*resourceapi.ResourceClaim{breakCELInClaim(pendingClaim)},
			classes: []*resourceapi.DeviceClass{deviceClass},
			objs:    []apiruntime.Object{workerNodeSlice, workerNode2Slice},
			want: want{
				filter: perNodeResult{
					workerNode.Name: {
						status: fwk.AsStatus(errors.New(`claim default/my-pod-my-resource: selector #0 on device some-driver/worker/instance-1: CEL runtime error: no such key: ` + string(attrName) + `. consider using CEL optional chaining (.? followed by orValue()) or guarding the check with has() for optional fields`)),
					},
				},
			},
		},

		// When two nodes where found, PreScore gets called.
		"CEL-runtime-error-for-one-of-three-nodes": {
			nodes:   []*v1.Node{workerNode, workerNode2, workerNode3},
			pod:     podWithClaimName,
			claims:  []*resourceapi.ResourceClaim{breakCELInClaim(pendingClaim)},
			classes: []*resourceapi.DeviceClass{deviceClass},
			objs:    []apiruntime.Object{workerNodeSlice, workerNode2Slice, workerNode3Slice},
			want: want{
				filter: perNodeResult{
					workerNode.Name: {
						status: fwk.NewStatus(fwk.Error, `claim default/my-pod-my-resource: selector #0 on device some-driver/worker/instance-1: CEL runtime error: no such key: `+string(attrName)+`. consider using CEL optional chaining (.? followed by orValue()) or guarding the check with has() for optional fields`),
					},
				},
				prescore: result{
					// This is the error found during Filter.
					status: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `filter node worker: claim default/my-pod-my-resource: selector #0 on device some-driver/worker/instance-1: CEL runtime error: no such key: healthy. consider using CEL optional chaining (.? followed by orValue()) or guarding the check with has() for optional fields`),
				},
			},
		},

		"missing-class": {
			pod:    podWithClaimName,
			claims: []*resourceapi.ResourceClaim{pendingClaim},
			want: want{
				prefilter: result{
					status: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, fmt.Sprintf("request req-1: device class %s does not exist", className)),
				},
				postfilter: result{
					status: fwk.NewStatus(fwk.Unschedulable),
				},
			},
		},
		"wrong-topology": {
			// PostFilter tries to get the pod scheduleable by
			// deallocating the claim.
			pod:    podWithClaimName,
			claims: []*resourceapi.ResourceClaim{allocatedClaimWithWrongTopology},
			want: want{
				filter: perNodeResult{
					workerNode.Name: {
						status: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `resourceclaim not available on the node`),
					},
				},
				postfilter: result{
					// Claims get deallocated immediately.
					changes: change{
						claim: func(in *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							return st.FromResourceClaim(in).
								Allocation(nil).
								Obj()
						},
					},
					status: fwk.NewStatus(fwk.Unschedulable, `deallocation of ResourceClaim completed`),
				},
			},
		},
		"good-topology": {
			pod:    podWithClaimName,
			claims: []*resourceapi.ResourceClaim{allocatedClaimWithGoodTopology},
			want: want{
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(allocatedClaimWithGoodTopology, podWithClaimName)),
					changes: change{
						claim: func(in *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							return addAllocationTimestamp(st.FromResourceClaim(in).
								ReservedFor(resourceapi.ResourceClaimConsumerReference{Resource: "pods", Name: podName, UID: types.UID(podUID)}).
								Obj())
						},
					},
				},
			},
		},
		"allocated-skip-node-operations-missing-feature": {
			pod:    podWithClaimName,
			claims: []*resourceapi.ResourceClaim{allocatedClaimWithSkipNodeOperations},
			want: want{
				filter: perNodeResult{
					workerNode.Name: {
						status: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `resourceclaim not available on the node`),
					},
				},
				postfilter: result{
					changes: change{
						claim: func(in *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							return st.FromResourceClaim(in).
								Allocation(nil).
								Obj()
						},
					},
					status: fwk.NewStatus(fwk.Unschedulable, `deallocation of ResourceClaim completed`),
				},
			},
		},
		"allocated-skip-node-operations-with-feature": {
			nodes:  []*v1.Node{workerNodeWithOptionalNodeOperations},
			pod:    podWithClaimName,
			claims: []*resourceapi.ResourceClaim{allocatedClaimWithSkipNodeOperations},
			want: want{
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(allocatedClaimWithSkipNodeOperations, podWithClaimName)),
					changes: change{
						claim: func(in *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							return addAllocationTimestamp(st.FromResourceClaim(in).
								ReservedFor(resourceapi.ResourceClaimConsumerReference{Resource: "pods", Name: podName, UID: types.UID(podUID)}).
								Obj())
						},
					},
				},
			},
		},
		"bind-failure": {
			pod:    podWithClaimName,
			claims: []*resourceapi.ResourceClaim{allocatedClaimWithGoodTopology},
			want: want{
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(allocatedClaimWithGoodTopology, podWithClaimName)),
					changes: change{
						claim: func(in *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							return addAllocationTimestamp(st.FromResourceClaim(in).
								ReservedFor(resourceapi.ResourceClaimConsumerReference{Resource: "pods", Name: podName, UID: types.UID(podUID)}).
								Obj())
						},
					},
				},
				unreserveAfterBindFailure: &result{
					assumedClaim: addAllocationTimestamp(reserve(allocatedClaimWithGoodTopology, podWithClaimName)),
					changes: change{
						claim: func(in *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							out := in.DeepCopy()
							out.Status.ReservedFor = []resourceapi.ResourceClaimConsumerReference{}
							return out
						},
					},
				},
			},
		},
		"bind-failure-preserves-inflight-until-unreserve": {
			pod:     podWithClaimName,
			claims:  []*resourceapi.ResourceClaim{pendingClaim},
			classes: []*resourceapi.DeviceClass{deviceClass},
			objs:    []apiruntime.Object{workerNodeSlice},
			want: want{
				reserve: result{
					inFlightClaims: []metav1.Object{allocatedClaim},
				},
				prebind: result{
					inFlightClaims: []metav1.Object{addAllocationTimestamp(allocatedClaim)},
					status:         fwk.NewStatus(fwk.Error, `claim bind error`),
				},
				unreserveAfterBindFailure: &result{},
			},
			reactors: []cgotesting.Reactor{
				&cgotesting.SimpleReactor{
					Verb:     "update",
					Resource: "resourceclaims",
					Reaction: func(action cgotesting.Action) (handled bool, ret apiruntime.Object, err error) {
						return true, nil, apierrors.NewBadRequest("claim bind error")
					},
				},
			},
		},
		"bind-failure-after-allocation": {
			// PreBind stores the allocation made in this cycle, then binding
			// fails. Unreserve only removes the pod from ReservedFor, even under
			// DRAPreemption, because Bind may have bound the pod despite failing.
			pod:     podWithClaimName,
			claims:  []*resourceapi.ResourceClaim{pendingClaim},
			classes: []*resourceapi.DeviceClass{deviceClass},
			objs:    []apiruntime.Object{workerNodeSlice},
			want: want{
				reserve: result{
					inFlightClaims: []metav1.Object{allocatedClaim},
				},
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(allocatedClaim, podWithClaimName)),
					changes: change{
						claim: func(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							if claim.Name == claimName {
								claim = claim.DeepCopy()
								claim.Finalizers = allocatedClaim.Finalizers
								claim.Status = inUseClaim.Status
								claim = addAllocationTimestamp(claim)
							}
							return claim
						},
					},
				},
				unreserveAfterBindFailure: &result{
					assumedClaim: addAllocationTimestamp(reserve(allocatedClaim, podWithClaimName)),
					changes: change{
						claim: func(in *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							out := in.DeepCopy()
							out.Status.ReservedFor = []resourceapi.ResourceClaimConsumerReference{}
							return out
						},
					},
				},
			},
		},
		"bind-failure-after-allocation-in-podgroup": {
			// PreBind succeeds for a PodGroup member, then binding fails.
			// Unreserve only removes the pod from ReservedFor.
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRAWorkloadResourceClaims: false, features.GenericWorkload: true},
			pod:              groupedPodWithClaimName,
			podGroups:        []*schedulingapi.PodGroup{podGroupWithClaimName},
			claims:           []*resourceapi.ResourceClaim{pendingPodGroupClaim},
			classes:          []*resourceapi.DeviceClass{deviceClass},
			objs:             []apiruntime.Object{workerNodeSlice},
			want: want{
				reserve: result{
					inFlightClaims: []metav1.Object{allocatedPodGroupClaim},
				},
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(allocatedPodGroupClaim, groupedPodWithClaimName)),
					changes: change{
						claim: func(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							if claim.Name == claimName {
								claim = claim.DeepCopy()
								claim.Finalizers = allocatedClaim.Finalizers
								claim.Status = inUseClaim.Status
								claim = addAllocationTimestamp(claim)
							}
							return claim
						},
					},
				},
				unreserveAfterBindFailure: &result{
					assumedClaim: addAllocationTimestamp(reserve(allocatedPodGroupClaim, groupedPodWithClaimName)),
					changes: change{
						claim: func(in *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							out := in.DeepCopy()
							out.Status.ReservedFor = []resourceapi.ResourceClaimConsumerReference{}
							return out
						},
					},
				},
			},
		},
		"bind-podgroup-failure": {
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRAWorkloadResourceClaims: true, features.GenericWorkload: true},
			pod:              groupedPodWithClaimName,
			podGroups:        []*schedulingapi.PodGroup{podGroupWithClaimName},
			claims:           []*resourceapi.ResourceClaim{allocatedPodGroupClaim},
			want: want{
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserveFor(allocatedPodGroupClaim, podGroupReservation)),
					changes: change{
						claim: func(in *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							claim := st.FromResourceClaim(in).
								ReservedFor(podGroupReservation).
								Obj()
							claim = addAllocationTimestamp(claim)
							return claim
						},
					},
				},
				unreserveAfterBindFailure: &result{
					assumedClaim: addAllocationTimestamp(reserveFor(allocatedPodGroupClaim, podGroupReservation)),
					// The PodGroup is not removed from ReservedFor
				},
			},
		},
		"postfilter-deallocate-reserved-podgroup": {
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRAWorkloadResourceClaims: true, features.GenericWorkload: true},
			pod:              groupedPodWithClaimName,
			podGroups:        []*schedulingapi.PodGroup{podGroupWithClaimName},
			objs: []apiruntime.Object{
				// Pods in the PodGroup
				groupedPodWithClaimName,
			},
			classes: []*resourceapi.DeviceClass{deviceClass},
			claims:  []*resourceapi.ResourceClaim{allocatedPodGroupClaimWithWrongTopology},
			want: want{
				filter: perNodeResult{
					workerNode.Name: {
						status: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `resourceclaim not available on the node`),
					},
				},
				postfilter: result{
					changes: change{
						claim: func(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							claim = claim.DeepCopy()
							claim.Status.ReservedFor = nil
							claim.Status.Allocation = nil
							return claim
						},
					},
					status: fwk.NewStatus(fwk.Unschedulable, `deallocation of PodGroup ResourceClaim completed`),
				},
			},
		},
		"postfilter-skip-deallocate-reserved-podgroup-feature-disabled": {
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRAWorkloadResourceClaims: false},
			pod:              groupedPodWithClaimName,
			podGroups:        []*schedulingapi.PodGroup{podGroupWithClaimName},
			objs: []apiruntime.Object{
				// Pods in the PodGroup
				groupedPodWithClaimName,
			},
			classes: []*resourceapi.DeviceClass{deviceClass},
			claims:  []*resourceapi.ResourceClaim{allocatedPodGroupClaimWithWrongTopology},
			want: want{
				filter: perNodeResult{
					workerNode.Name: {
						status: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `resourceclaim not available on the node`),
					},
				},
				postfilter: result{
					status: fwk.NewStatus(fwk.Unschedulable),
				},
			},
		},
		"postfilter-deallocate-unreserved-podgroup": {
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRAWorkloadResourceClaims: true, features.GenericWorkload: true},
			pod:              groupedPodWithClaimName,
			podGroups:        []*schedulingapi.PodGroup{podGroupWithClaimName},
			objs: []apiruntime.Object{
				// Pods in the PodGroup
				groupedPodWithClaimName,
			},
			classes: []*resourceapi.DeviceClass{deviceClass},
			claims: []*resourceapi.ResourceClaim{
				func() *resourceapi.ResourceClaim {
					claim := allocatedPodGroupClaimWithWrongTopology.DeepCopy()
					claim.Status.ReservedFor = nil
					return claim
				}(),
			},
			want: want{
				filter: perNodeResult{
					workerNode.Name: {
						status: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `resourceclaim not available on the node`),
					},
				},
				postfilter: result{
					changes: change{
						claim: func(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							claim = claim.DeepCopy()
							claim.Status.ReservedFor = nil
							claim.Status.Allocation = nil
							return claim
						},
					},
					status: fwk.NewStatus(fwk.Unschedulable, `deallocation and deletion of ResourceClaims completed`),
				},
			},
		},
		"postfilter-skip-deallocate-reserved-podgroup-when-pods-active": {
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRAWorkloadResourceClaims: true, features.GenericWorkload: true},
			pod:              groupedPodWithClaimName,
			podGroups:        []*schedulingapi.PodGroup{podGroupWithClaimName},
			objs: []apiruntime.Object{
				// Pods in the PodGroup
				groupedPodWithClaimName,
				st.MakePod().Name(podName + "-2").Namespace(namespace).
					Node(nodeName). // Scheduled, this Pod still needs the PodGroup's claim
					PodGroupName(podGroupName).
					Obj(),
			},
			classes: []*resourceapi.DeviceClass{deviceClass},
			claims:  []*resourceapi.ResourceClaim{allocatedPodGroupClaimWithWrongTopology},
			want: want{
				filter: perNodeResult{
					workerNode.Name: {
						status: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `resourceclaim not available on the node`),
					},
				},
				postfilter: result{
					status: fwk.NewStatus(fwk.Unschedulable),
				},
			},
		},
		"reserved-okay": {
			pod:    podWithClaimName,
			claims: []*resourceapi.ResourceClaim{inUseClaim},
		},
		"reserved-okay-podgroup": {
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRAWorkloadResourceClaims: true, features.GenericWorkload: true},
			pod:              groupedPodWithClaimName,
			podGroups:        []*schedulingapi.PodGroup{podGroupWithClaimName},
			claims:           []*resourceapi.ResourceClaim{inUseClaimByPodGroup},
		},
		"claim-with-request-with-unknown-device-class": {
			pod:    podWithClaimName,
			claims: []*resourceapi.ResourceClaim{updateDeviceClassName(claim, "does-not-exist")},
			want: want{
				prefilter: result{
					status: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `request req-1: device class does-not-exist does not exist`),
				},
				postfilter: result{
					status: fwk.NewStatus(fwk.Unschedulable),
				},
			},
		},
		"claim-with-prioritized-list-feature-disabled": {
			emulatedVersion:  "1.36",
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRAPrioritizedList: false},
			pod:              podWithClaimName,
			claims:           []*resourceapi.ResourceClaim{claimWithPrioritzedList},
			classes:          []*resourceapi.DeviceClass{deviceClass},
			want: want{
				prefilter: result{
					status: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `claim default/my-pod-my-resource, request req-1: has subrequests, but the DRAPrioritizedList feature is disabled`),
				},
				postfilter: result{
					status: fwk.NewStatus(fwk.Unschedulable),
				},
			},
		},
		"claim-with-prioritized-list-unknown-device-class": {
			pod:    podWithClaimName,
			claims: []*resourceapi.ResourceClaim{updateDeviceClassName(claimWithPrioritzedList, "does-not-exist")},
			want: want{
				prefilter: result{
					status: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `request req-1/subreq-1: device class does-not-exist does not exist`),
				},
				postfilter: result{
					status: fwk.NewStatus(fwk.Unschedulable),
				},
			},
		},
		"claim-with-prioritized-list": {
			pod:     podWithClaimName,
			claims:  []*resourceapi.ResourceClaim{pendingClaimWithPrioritizedList},
			classes: []*resourceapi.DeviceClass{deviceClass},
			objs:    []apiruntime.Object{workerNodeSlice},
			want: want{
				reserve: result{
					inFlightClaims: []metav1.Object{allocatedClaimWithPrioritizedList},
				},
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(allocatedClaimWithPrioritizedList, podWithClaimName)),
					changes: change{
						claim: func(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							if claim.Name == claimName {
								claim = claim.DeepCopy()
								claim.Finalizers = allocatedClaimWithPrioritizedList.Finalizers
								claim.Status = inUseClaimWithPrioritizedList.Status
								claim = addAllocationTimestamp(claim)
							}
							return claim
						},
					},
				},
			},
		},
		"extended-resource-name-with-node-resource": {
			nodes:   []*v1.Node{workerNodeWithExtendedResource},
			pod:     podWithExtendedResourceName,
			classes: []*resourceapi.DeviceClass{deviceClassWithExtendResourceName},
			want:    want{},
			metrics: func(tCtx ktesting.TContext, g compbasemetrics.Gatherer) {
				_, err := testutil.GetCounterValuesFromGatherer(g, "dynamic_resource_allocation_resourceclaim_creates_total", map[string]string{}, "status")
				require.ErrorContains(tCtx, err, "not found")
			},
		},
		"extended-resource-one-device-plugin-one-dra": {
			nodes:   []*v1.Node{workerNodeWithExtendedResource},
			pod:     podWithExtendedResourceName2,
			classes: []*resourceapi.DeviceClass{deviceClassWithExtendResourceName, deviceClassWithExtendResourceName2},
			objs:    []apiruntime.Object{workerNodeSlice, podWithExtendedResourceName2},
			want: want{
				reserve: result{
					inFlightClaims: []metav1.Object{extendedResourceClaimNoName2},
				},
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(extendedResourceClaim2, podWithExtendedResourceName2)),
					added:        []metav1.Object{addAllocationTimestamp(reserve(extendedResourceClaim2, podWithExtendedResourceName2))},
				},
				postbind: result{
					assumedClaim: addAllocationTimestamp(reserve(extendedResourceClaim2, podWithExtendedResourceName2)),
				},
			},
		},
		"extended-resource-name-with-zero-allocatable": {
			nodes:   []*v1.Node{workerNodeWithExtendedResourceZeroAllocatable},
			pod:     podWithExtendedResourceName,
			classes: []*resourceapi.DeviceClass{deviceClassWithExtendResourceName},
			objs:    []apiruntime.Object{workerNodeSlice, podWithExtendedResourceName},
			want: want{
				reserve: result{
					inFlightClaims: []metav1.Object{extendedResourceClaimNoName},
				},
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(extendedResourceClaim, podWithExtendedResourceName)),
					added:        []metav1.Object{addAllocationTimestamp(reserve(extendedResourceClaim, podWithExtendedResourceName))},
				},
				postbind: result{
					assumedClaim: reserve(extendedResourceClaim, podWithExtendedResourceName),
				},
			},
		},
		"extended-resource-capacity-requests": {
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRAConsumableCapacity: true, features.DRAExtendedResourceCapacity: true},
			nodes:            []*v1.Node{workerNodeWithExtendedResourceZeroAllocatable},
			pod:              podWithExtendedResourceName,
			classes:          []*resourceapi.DeviceClass{deviceClassWithExtendedResourceCapacity},
			objs:             []apiruntime.Object{workerNodeSliceWithShares, podWithExtendedResourceName},
			want: want{
				reserve: result{
					inFlightClaims: []metav1.Object{extendedResourceClaimWithCapacityNoName},
				},
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(extendedResourceClaimWithCapacity, podWithExtendedResourceName)),
					added:        []metav1.Object{addAllocationTimestamp(reserve(extendedResourceClaimWithCapacity, podWithExtendedResourceName))},
				},
				postbind: result{
					assumedClaim: reserve(extendedResourceClaimWithCapacity, podWithExtendedResourceName),
				},
			},
		},
		"extended-resource-capacity-requests-feature-disabled": {
			nodes:   []*v1.Node{workerNodeWithExtendedResourceZeroAllocatable},
			pod:     podWithExtendedResourceName,
			classes: []*resourceapi.DeviceClass{deviceClassWithExtendedResourceCapacity},
			objs:    []apiruntime.Object{workerNodeSlice, podWithExtendedResourceName},
			want: want{
				filter: perNodeResult{
					nodeName: {
						status: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, "device class my-resource-class sets extendedResourceRequest, which requires the DRAExtendedResourceCapacity feature"),
					},
				},
				postfilter: result{
					status: fwk.NewStatus(fwk.Unschedulable),
				},
			},
		},
		"extended-resource-capacity-requests-feature-disabled-node-resource": {
			nodes:   []*v1.Node{workerNodeWithExtendedResource},
			pod:     podWithExtendedResourceName,
			classes: []*resourceapi.DeviceClass{deviceClassWithExtendedResourceCapacity},
			want:    want{},
		},
		"non-DRA-extended-resource-name-with-zero-allocatable": {
			nodes:   []*v1.Node{workerNodeWithExtendedResourceZeroAllocatable},
			pod:     podWithExtendedResourceName,
			classes: []*resourceapi.DeviceClass{deviceClass},
			objs:    []apiruntime.Object{workerNodeSlice, podWithExtendedResourceName},
			want: want{
				prefilter: result{
					status: fwk.NewStatus(fwk.Skip),
				},
				preBindPreFlightStatus: fwk.NewStatus(fwk.Skip),
			},
		},
		"extended-resource-name-no-resource": {
			pod:     podWithExtendedResourceName,
			classes: []*resourceapi.DeviceClass{deviceClassWithExtendResourceName},
			want: want{
				filter: perNodeResult{
					workerNode.Name: {
						status: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `cannot allocate all claims`),
					},
				},
				postfilter: result{
					status: fwk.NewStatus(fwk.Unschedulable),
				},
			},
			metrics: func(tCtx ktesting.TContext, g compbasemetrics.Gatherer) {
				_, err := testutil.GetCounterValuesFromGatherer(g, "dynamic_resource_allocation_resourceclaim_creates_total", map[string]string{}, "status")
				require.ErrorContains(tCtx, err, "not found")
			},
		},
		"extended-resource-name-with-resources": {
			pod:     podWithExtendedResourceName,
			classes: []*resourceapi.DeviceClass{deviceClassWithExtendResourceName},
			objs:    []apiruntime.Object{workerNodeSlice, podWithExtendedResourceName},
			want: want{
				reserve: result{
					inFlightClaims: []metav1.Object{extendedResourceClaimNoName},
				},
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(extendedResourceClaim, podWithExtendedResourceName)),
					added:        []metav1.Object{addAllocationTimestamp(reserve(extendedResourceClaim, podWithExtendedResourceName))},
				},
				postbind: result{
					assumedClaim: reserve(extendedResourceClaim, podWithExtendedResourceName),
				},
			},
			metrics: func(tCtx ktesting.TContext, g compbasemetrics.Gatherer) {
				metric, err := testutil.GetCounterValuesFromGatherer(g, "dynamic_resource_allocation_resourceclaim_creates_total", map[string]string{}, "status")
				require.NoError(tCtx, err)
				require.Equal(tCtx, 1, int(metric["success"]))
			},
		},
		"implicit-extended-resource-name-with-resources": {
			pod:     podWithImplicitExtendedResourceName,
			classes: []*resourceapi.DeviceClass{deviceClassWithExtendResourceName},
			objs:    []apiruntime.Object{largeWorkerNodeSlice, podWithImplicitExtendedResourceName},
			want: want{
				reserve: result{
					inFlightClaims: []metav1.Object{implicitExtendedResourceClaimNoName},
				},
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(implicitExtendedResourceClaim, podWithImplicitExtendedResourceName)),
					added:        []metav1.Object{addAllocationTimestamp(reserve(implicitExtendedResourceClaim, podWithImplicitExtendedResourceName))},
				},
				postbind: result{
					assumedClaim: reserve(implicitExtendedResourceClaim, podWithImplicitExtendedResourceName),
				},
			},
			metrics: func(tCtx ktesting.TContext, g compbasemetrics.Gatherer) {
				metric, err := testutil.GetCounterValuesFromGatherer(g, "dynamic_resource_allocation_resourceclaim_creates_total", map[string]string{}, "status")
				require.NoError(tCtx, err)
				require.Equal(tCtx, 1, int(metric["success"]))
			},
		},
		"implicit-extended-resource-name-two-containers-with-resources": {
			pod:     podWithImplicitExtendedResourceNameTwoContainers,
			classes: []*resourceapi.DeviceClass{deviceClassWithExtendResourceName},
			objs:    []apiruntime.Object{largeWorkerNodeSlice, podWithImplicitExtendedResourceNameTwoContainers},
			want: want{
				reserve: result{
					inFlightClaims: []metav1.Object{implicitExtendedResourceClaimNoNameTwoContainers},
				},
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(implicitExtendedResourceClaimTwoContainers, podWithImplicitExtendedResourceNameTwoContainers)),
					added:        []metav1.Object{addAllocationTimestamp(reserve(implicitExtendedResourceClaimTwoContainers, podWithImplicitExtendedResourceNameTwoContainers))},
				},
				postbind: result{
					assumedClaim: reserve(implicitExtendedResourceClaimTwoContainers, podWithImplicitExtendedResourceNameTwoContainers),
				},
			},
			metrics: func(tCtx ktesting.TContext, g compbasemetrics.Gatherer) {
				metric, err := testutil.GetCounterValuesFromGatherer(g, "dynamic_resource_allocation_resourceclaim_creates_total", map[string]string{}, "status")
				require.NoError(tCtx, err)
				require.Equal(tCtx, 1, int(metric["success"]))
			},
		},
		"extended-resource-name-with-resources-fail-patch": {
			failPatch: true,
			pod:       podWithExtendedResourceName,
			classes:   []*resourceapi.DeviceClass{deviceClassWithExtendResourceName},
			objs:      []apiruntime.Object{workerNodeSlice, podWithExtendedResourceName},
			want: want{
				reserve: result{
					inFlightClaims: []metav1.Object{extendedResourceClaimNoName},
				},
				prebind: result{
					inFlightClaims: []metav1.Object{addAllocationTimestamp(extendedResourceClaimNoName)},
					assumedClaim:   addAllocationTimestamp(reserve(extendedResourceClaim, podWithExtendedResourceName)),
					added:          []metav1.Object{addAllocationTimestamp(reserve(extendedResourceClaim, podWithExtendedResourceName))},
					status:         fwk.NewStatus(fwk.Error, `patch error`),
				},
				postbind: result{
					assumedClaim: reserve(extendedResourceClaim, podWithExtendedResourceName),
				},
			},
			metrics: func(tCtx ktesting.TContext, g compbasemetrics.Gatherer) {
				metric, err := testutil.GetCounterValuesFromGatherer(g, "dynamic_resource_allocation_resourceclaim_creates_total", map[string]string{}, "status")
				require.NoError(tCtx, err)
				require.Equal(tCtx, 1, int(metric["success"]))
			},
		},
		"extended-resource-name-status-update-failure": {
			// PreBind creates the claim and adds the finalizer, then storing
			// the allocation fails. Unreserve cannot delete the claim. The
			// allocation must never show up in the assume cache.
			pod:     podWithExtendedResourceName,
			classes: []*resourceapi.DeviceClass{deviceClassWithExtendResourceName},
			objs:    []apiruntime.Object{workerNodeSlice, podWithExtendedResourceName},
			reactors: []cgotesting.Reactor{
				&cgotesting.SimpleReactor{
					Verb:     "update",
					Resource: "resourceclaims",
					Reaction: func(action cgotesting.Action) (handled bool, ret apiruntime.Object, err error) {
						if action.GetSubresource() == "status" {
							return true, nil, apierrors.NewBadRequest("claim status update error")
						}
						if claim, ok := action.(cgotesting.UpdateAction).GetObject().(*resourceapi.ResourceClaim); ok && !slices.Contains(claim.Finalizers, resourceapi.Finalizer) {
							return true, nil, apierrors.NewBadRequest("remove finalizer error")
						}
						return false, nil, nil
					},
				},
			},
			want: want{
				reserve: result{
					inFlightClaims: []metav1.Object{extendedResourceClaimNoName},
				},
				prebind: result{
					inFlightClaims: []metav1.Object{addAllocationTimestamp(extendedResourceClaimNoName)},
					assumedClaim:   st.FromResourceClaim(extendedResourceClaim).Allocation(nil).Obj(),
					added:          []metav1.Object{st.FromResourceClaim(extendedResourceClaim).Allocation(nil).Obj()},
					status:         fwk.AsStatus(errors.New("claim status update error")),
				},
				unreserveAfterBindFailure: &result{
					assumedClaim: st.FromResourceClaim(extendedResourceClaim).Allocation(nil).Obj(),
				},
			},
		},
		"extended-resource-name-with-resources-has-claim": {
			pod:     podWithExtendedResourceName,
			claims:  []*resourceapi.ResourceClaim{extendedResourceClaim},
			classes: []*resourceapi.DeviceClass{deviceClassWithExtendResourceName},
			objs:    []apiruntime.Object{workerNodeSlice, podWithExtendedResourceName},
			want: want{
				filter: perNodeResult{
					workerNode.Name: {
						status: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `cannot schedule extended resource claim`),
					},
				},
				postfilter: result{
					status:  fwk.NewStatus(fwk.Unschedulable, `deletion of ResourceClaim completed`),
					removed: []metav1.Object{extendedResourceClaim},
				},
			},
			metrics: func(tCtx ktesting.TContext, g compbasemetrics.Gatherer) {
				_, err := testutil.GetCounterValuesFromGatherer(g, "dynamic_resource_allocation_resourceclaim_creates_total", map[string]string{}, "status")
				require.ErrorContains(tCtx, err, "not found")
			},
		},
		"extended-resource-name-with-resources-delete-claim": {
			pod:     podWithExtendedResourceName,
			claims:  []*resourceapi.ResourceClaim{extendedResourceClaimNode2},
			classes: []*resourceapi.DeviceClass{deviceClassWithExtendResourceName},
			objs:    []apiruntime.Object{workerNodeSlice, podWithExtendedResourceName},
			want: want{
				filter: perNodeResult{
					workerNode.Name: {
						status: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `cannot schedule extended resource claim`),
					},
				},
				postfilter: result{
					status:  fwk.NewStatus(fwk.Unschedulable, `deletion of ResourceClaim completed`),
					removed: []metav1.Object{extendedResourceClaimNode2},
				},
			},
			metrics: func(tCtx ktesting.TContext, g compbasemetrics.Gatherer) {
				_, err := testutil.GetCounterValuesFromGatherer(g, "dynamic_resource_allocation_resourceclaim_creates_total", map[string]string{}, "status")
				require.ErrorContains(tCtx, err, "not found")
			},
		},
		"extended-resource-name-bind-failure": {
			pod:     podWithExtendedResourceName,
			classes: []*resourceapi.DeviceClass{deviceClassWithExtendResourceName},
			objs:    []apiruntime.Object{workerNodeSlice, podWithExtendedResourceName},
			want: want{
				reserve: result{
					inFlightClaims: []metav1.Object{extendedResourceClaimNoName},
				},
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(extendedResourceClaim, podWithExtendedResourceName)),
					added:        []metav1.Object{addAllocationTimestamp(reserve(extendedResourceClaim, podWithExtendedResourceName))},
				},
				unreserveAfterBindFailure: &result{
					removed: []metav1.Object{reserve(extendedResourceClaim, podWithExtendedResourceName)},
				},
			},
			metrics: func(tCtx ktesting.TContext, g compbasemetrics.Gatherer) {
				metric, err := testutil.GetCounterValuesFromGatherer(g, "dynamic_resource_allocation_resourceclaim_creates_total", map[string]string{}, "status")
				require.NoError(tCtx, err)
				require.Equal(tCtx, 1, int(metric["success"]))
			},
		},
		"extended-resource-name-skip-bind": {
			pod:     podWithExtendedResourceName,
			classes: []*resourceapi.DeviceClass{deviceClassWithExtendResourceName},
			objs:    []apiruntime.Object{workerNodeSlice, podWithExtendedResourceName},
			want: want{
				reserve: result{
					inFlightClaims: []metav1.Object{extendedResourceClaimNoName},
				},
				unreserveBeforePreBind: &result{},
			},
			metrics: func(tCtx ktesting.TContext, g compbasemetrics.Gatherer) {
				metric, err := testutil.GetCounterValuesFromGatherer(g, "dynamic_resource_allocation_resourceclaim_creates_total", map[string]string{}, "status")
				require.NoError(tCtx, err)
				require.Equal(tCtx, 1, int(metric["success"]))
			},
		},
		"extended-resource-name-claim-creation-failure": {
			pod:     podWithExtendedResourceName,
			classes: []*resourceapi.DeviceClass{deviceClassWithExtendResourceName},
			objs:    []apiruntime.Object{workerNodeSlice, podWithExtendedResourceName},
			want: want{
				reserve: result{
					inFlightClaims: []metav1.Object{extendedResourceClaimNoName},
				},
				prebind: result{
					inFlightClaims: []metav1.Object{extendedResourceClaimNoName},
					status:         fwk.NewStatus(fwk.Error, `claim creation errors`),
				},
				unreserveAfterBindFailure: &result{
					removed: []metav1.Object{reserve(extendedResourceClaim, podWithExtendedResourceName)},
				},
			},
			reactors: []cgotesting.Reactor{
				&cgotesting.SimpleReactor{
					Verb:     "create",
					Resource: "resourceclaims",
					Reaction: func(action cgotesting.Action) (handled bool, ret apiruntime.Object, err error) {
						return true, nil, apierrors.NewBadRequest("claim creation errors")
					},
				},
			},
			metrics: func(tCtx ktesting.TContext, g compbasemetrics.Gatherer) {
				metric, err := testutil.GetCounterValuesFromGatherer(g, "dynamic_resource_allocation_resourceclaim_creates_total", map[string]string{}, "status")
				require.NoError(tCtx, err)
				require.Equal(tCtx, 1, int(metric["failure"]))
			},
		},
		"canceled": {
			cancelFilter: true,
			args: &config.DynamicResourcesArgs{
				FilterTimeout: &metav1.Duration{Duration: time.Nanosecond},
			},
			pod:     podWithClaimName,
			claims:  []*resourceapi.ResourceClaim{largeClaim},
			classes: []*resourceapi.DeviceClass{deviceClass},
			objs:    []apiruntime.Object{largeWorkerNodeSlice},
			want: want{
				filter: perNodeResult{
					workerNode.Name: {
						status: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `asked by caller to stop allocating devices: test canceling Filter`),
					},
				},
				postfilter: result{
					status: fwk.NewStatus(fwk.Unschedulable),
				},
			},
		},
		"timeout": {
			args: &config.DynamicResourcesArgs{
				FilterTimeout: &metav1.Duration{Duration: time.Nanosecond},
			},
			pod:     podWithClaimName,
			claims:  []*resourceapi.ResourceClaim{largeClaim},
			classes: []*resourceapi.DeviceClass{deviceClass},
			objs:    []apiruntime.Object{largeWorkerNodeSlice},
			want: want{
				filter: perNodeResult{
					workerNode.Name: {
						// Timeouts return Error so the pod retries via backoff.
						status: fwk.AsStatus(fmt.Errorf("node %s: timed out trying to allocate devices", workerNode.Name)),
					},
				},
				// No postfilter: Error aborts scheduling immediately.
			},
			// Skipping this test case on Windows as a 1ns timeout is not guaranteed to
			// expire immediately on Windows due to its coarser timer granularity -
			// typically in the range of 0.5 to 15.6 ms
			skipOnWindows: "coarse timer granularity",
		},
		"timeout_disabled": {
			// This variant uses the normal test objects to avoid excessive runtime.
			// It could theoretically pass even though the 1 ns limit is enforced
			// although it shouldn't be (which then would be a false positive),
			// but that's unlikely.
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRASchedulerFilterTimeout: false},
			args:             &config.DynamicResourcesArgs{},
			pod:              podWithClaimName,
			claims:           []*resourceapi.ResourceClaim{pendingClaim},
			classes:          []*resourceapi.DeviceClass{deviceClass},
			objs:             []apiruntime.Object{workerNodeSlice},
			want: want{
				reserve: result{
					inFlightClaims: []metav1.Object{allocatedClaim},
				},
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(allocatedClaim, podWithClaimName)),
					changes: change{
						claim: func(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							if claim.Name == claimName {
								claim = claim.DeepCopy()
								claim.Finalizers = allocatedClaim.Finalizers
								claim.Status = inUseClaim.Status
								claim = addAllocationTimestamp(claim)
							}
							return claim
						},
					},
				},
				postbind: result{
					assumedClaim: reserve(allocatedClaim, podWithClaimName),
				},
			},
		},
		"timeout_zero": {
			args: &config.DynamicResourcesArgs{
				FilterTimeout: &metav1.Duration{Duration: 0},
			},
			pod:     podWithClaimName,
			claims:  []*resourceapi.ResourceClaim{pendingClaim},
			classes: []*resourceapi.DeviceClass{deviceClass},
			objs:    []apiruntime.Object{workerNodeSlice},
			want: want{
				reserve: result{
					inFlightClaims: []metav1.Object{allocatedClaim},
				},
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(allocatedClaim, podWithClaimName)),
					changes: change{
						claim: func(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							if claim.Name == claimName {
								claim = claim.DeepCopy()
								claim.Finalizers = allocatedClaim.Finalizers
								claim.Status = inUseClaim.Status
								claim = addAllocationTimestamp(claim)
							}
							return claim
						},
					},
				},
				postbind: result{
					assumedClaim: reserve(allocatedClaim, podWithClaimName),
				},
			},
		},
		"dont-add-allocation-timestamp": {
			emulatedVersion:  "1.37",
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRADeviceBindingConditions: false},
			pod:              podWithClaimName,
			claims:           []*resourceapi.ResourceClaim{pendingClaim},
			classes:          []*resourceapi.DeviceClass{deviceClass},
			objs:             []apiruntime.Object{workerNodeSlice},
			want: want{
				reserve: result{
					inFlightClaims: []metav1.Object{allocatedClaim},
				},
				prebind: result{
					assumedClaim: reserve(allocatedClaim, podWithClaimName),
					changes: change{
						claim: func(in *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							return reserve(allocatedClaim, podWithClaimName)
						},
					},
				},
			},
		},
		"add-allocation-timestamp": {
			pod:     podWithClaimName,
			claims:  []*resourceapi.ResourceClaim{pendingClaim},
			classes: []*resourceapi.DeviceClass{deviceClass},
			objs:    []apiruntime.Object{workerNodeSlice},
			want: want{
				reserve: result{
					inFlightClaims: []metav1.Object{allocatedClaim},
				},
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(allocatedClaim, podWithClaimName)),
					changes: change{
						claim: func(in *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							return addAllocationTimestamp(reserve(allocatedClaim, podWithClaimName))
						},
					},
				},
			},
		},
		"add-allocation-timestamp-failure": {
			pod:    podWithClaimName,
			claims: []*resourceapi.ResourceClaim{allocatedClaim},
			prepare: prepare{
				prebind: change{
					claim: func(in *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
						// Simulate deallocation before PreBind runs.
						return st.FromResourceClaim(in).
							Allocation(nil).
							Obj()
					},
				},
			},
			want: want{
				prebind: result{
					status: fwk.AsStatus(fmt.Errorf("claim %s got deallocated elsewhere in the meantime", klog.KObj(allocatedClaim))),
				},
			},
		},
		"bind-claim-with-binding-conditions": {
			pod:     podWithClaimName,
			claims:  []*resourceapi.ResourceClaim{pendingClaim},
			classes: []*resourceapi.DeviceClass{deviceClass},
			objs:    []apiruntime.Object{fabricSlice},
			args: &config.DynamicResourcesArgs{
				// Time out quickly in PreBind. There's no controller which sets the
				// binding conditions.
				BindingTimeout: &metav1.Duration{Duration: time.Second},
			},
			want: want{
				reserve: result{
					inFlightClaims: []metav1.Object{func() *resourceapi.ResourceClaim {
						claim := bindClaim.DeepCopy()
						// Will get set in PreBind.
						claim.Status.Allocation.AllocationTimestamp = nil
						return claim
					}()},
				},
				prebind: result{
					inFlightClaims: []metav1.Object{bindClaim},
					assumedClaim:   reserve(bindClaim, podWithClaimName),
					changes: change{
						claim: func(in *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							return reserve(bindClaim, podWithClaimName)
						},
					},
					// From PreBind itself, when checking isPodReadyForBinding times out.
					status: fwk.AsStatus(errors.New("device binding timeout")),
				},
			},
		},
		"bind-failure-concurrent-deallocation": {
			pod:     podWithClaimName,
			claims:  []*resourceapi.ResourceClaim{pendingClaim},
			classes: []*resourceapi.DeviceClass{deviceClass},
			objs:    []apiruntime.Object{fabricSlice},
			args: &config.DynamicResourcesArgs{
				// Time out quickly in PreBind. There's no controller which sets the
				// binding conditions.
				BindingTimeout: &metav1.Duration{Duration: time.Second},
			},
			want: want{
				reserve: result{
					inFlightClaims: []metav1.Object{func() *resourceapi.ResourceClaim {
						claim := bindClaim.DeepCopy()
						// Will get set in PreBind.
						claim.Status.Allocation.AllocationTimestamp = nil
						return claim
					}()},
				},
				prebind: result{
					inFlightClaims: []metav1.Object{bindClaim},
					assumedClaim:   reserve(bindClaim, podWithClaimName),
					changes: change{
						claim: func(in *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							return reserve(bindClaim, podWithClaimName)
						},
					},
					// From PreBind itself, when checking isPodReadyForBinding times out.
					status: fwk.AsStatus(errors.New("device binding timeout")),
				},
			},
		},
		"unreserve-after-allocation-in-prebind-other-claim-fails": {
			// PreBind stores the first claim's allocation, then fails on the
			// second. Without DRAPreemption, Unreserve's ReservedFor patch
			// fails (failPatch) and the first claim's allocation stays in the
			// assume cache; with DRAPreemption, Unreserve deallocates it via
			// UpdateStatus instead.
			pod:       podWithTwoClaimNames,
			claims:    []*resourceapi.ResourceClaim{pendingClaim, pendingClaim2},
			classes:   []*resourceapi.DeviceClass{deviceClass},
			objs:      []apiruntime.Object{largeWorkerNodeSlice},
			failPatch: true,
			reactors: []cgotesting.Reactor{
				&cgotesting.SimpleReactor{
					Verb:     "update",
					Resource: "resourceclaims",
					Reaction: func(action cgotesting.Action) (handled bool, ret apiruntime.Object, err error) {
						claim, ok := action.(cgotesting.UpdateAction).GetObject().(*resourceapi.ResourceClaim)
						if ok && claim.Name == claimName2 && action.GetSubresource() == "status" {
							return true, nil, apierrors.NewBadRequest("claim status update error")
						}
						return false, nil, nil
					},
				},
			},
			want: want{
				reserve: result{
					inFlightClaims: []metav1.Object{
						allocatedClaim,
						st.FromResourceClaim(pendingClaim2).Allocation(allocationResult).Obj(),
					},
				},
				prebind: result{
					inFlightClaims: []metav1.Object{
						addAllocationTimestamp(allocatedClaim),
						addAllocationTimestamp(st.FromResourceClaim(pendingClaim2).Allocation(allocationResult).Obj()),
					},
					assumedClaim: addAllocationTimestamp(reserve(allocatedClaim, podWithTwoClaimNames)),
					changes: change{
						claim: func(in *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							if in.Name == claimName2 {
								// Only the finalizer got added before the status update failed.
								out := in.DeepCopy()
								out.Finalizers = append(out.Finalizers, resourceapi.Finalizer)
								return out
							}
							return addAllocationTimestamp(reserve(allocatedClaim, podWithTwoClaimNames))
						},
					},
					status: fwk.AsStatus(errors.New("claim status update error")),
				},
				unreserveAfterBindFailure: &result{
					assumedClaim: addAllocationTimestamp(reserve(allocatedClaim, podWithTwoClaimNames)),
				},
				unreserveAfterBindFailureWithPreemption: &result{
					assumedClaim: st.FromResourceClaim(allocatedClaim).Allocation(nil).Obj(),
					changes: change{
						claim: func(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							if claim.Name == claimName {
								claim = claim.DeepCopy()
								claim.Status = resourceapi.ResourceClaimStatus{}
							}
							return claim
						},
					},
				},
			},
		},
		"unreserve-after-allocation-in-prebind-deallocation-conflict": {
			// Like unreserve-after-allocation-in-prebind-other-claim-fails,
			// but deallocating the first claim conflicts, so Unreserve falls
			// back to removing the pod from ReservedFor.
			pod:     podWithTwoClaimNames,
			claims:  []*resourceapi.ResourceClaim{pendingClaim, pendingClaim2},
			classes: []*resourceapi.DeviceClass{deviceClass},
			objs:    []apiruntime.Object{largeWorkerNodeSlice},
			reactors: []cgotesting.Reactor{
				&cgotesting.SimpleReactor{
					Verb:     "update",
					Resource: "resourceclaims",
					Reaction: func(action cgotesting.Action) (handled bool, ret apiruntime.Object, err error) {
						claim, ok := action.(cgotesting.UpdateAction).GetObject().(*resourceapi.ResourceClaim)
						if !ok || action.GetSubresource() != "status" {
							return false, nil, nil
						}
						switch {
						case claim.Name == claimName2:
							return true, nil, apierrors.NewBadRequest("claim status update error")
						case claim.Status.Allocation == nil:
							return true, nil, apierrors.NewConflict(resourceapi.Resource("resourceclaims"), claim.Name, errors.New("claim changed"))
						}
						return false, nil, nil
					},
				},
			},
			want: want{
				reserve: result{
					inFlightClaims: []metav1.Object{
						allocatedClaim,
						st.FromResourceClaim(pendingClaim2).Allocation(allocationResult).Obj(),
					},
				},
				prebind: result{
					inFlightClaims: []metav1.Object{
						addAllocationTimestamp(allocatedClaim),
						addAllocationTimestamp(st.FromResourceClaim(pendingClaim2).Allocation(allocationResult).Obj()),
					},
					assumedClaim: addAllocationTimestamp(reserve(allocatedClaim, podWithTwoClaimNames)),
					changes: change{
						claim: func(in *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							if in.Name == claimName2 {
								// Only the finalizer got added before the status update failed.
								out := in.DeepCopy()
								out.Finalizers = append(out.Finalizers, resourceapi.Finalizer)
								return out
							}
							return addAllocationTimestamp(reserve(allocatedClaim, podWithTwoClaimNames))
						},
					},
					status: fwk.AsStatus(errors.New("claim status update error")),
				},
				unreserveAfterBindFailure: &result{
					assumedClaim: addAllocationTimestamp(reserve(allocatedClaim, podWithTwoClaimNames)),
					changes: change{
						claim: func(in *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							if in.Name != claimName {
								return in
							}
							out := in.DeepCopy()
							out.Status.ReservedFor = []resourceapi.ResourceClaimConsumerReference{}
							return out
						},
					},
				},
			},
		},
		"bound-claim-with-succeeded-binding-conditions": {
			pod:    podWithClaimName,
			claims: []*resourceapi.ResourceClaim{boundClaim},
			want: want{
				prebind: result{
					assumedClaim: reserve(boundClaim, podWithClaimName),
					changes: change{
						claim: func(in *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							return st.FromResourceClaim(in).
								ReservedFor(resourceapi.ResourceClaimConsumerReference{Resource: "pods", Name: podName, UID: types.UID(podUID)}).
								Obj()
						},
					},
					status: nil,
				},
			},
			metrics: func(tCtx ktesting.TContext, g compbasemetrics.Gatherer) {
				// Counter: allocations_total should have exactly one event
				allocs, err := testutil.GetCounterValuesFromGatherer(
					g,
					"scheduler_dra_bindingconditions_allocations_total",
					map[string]string{
						"status": "success",
					},
					"driver", // group by driver label
				)
				require.NoError(tCtx, err)

				var totalAllocs float64
				for _, v := range allocs {
					totalAllocs += v
				}
				require.InEpsilon(tCtx, float64(1), totalAllocs, 0.1, "expected exactly one successful allocation with BindingConditions")

				// Histogram: one success sample with requires_bindingconditions=true
				hist, err := testutil.GetHistogramVecFromGatherer(
					g,
					"scheduler_dra_bindingconditions_wait_duration_seconds",
					map[string]string{
						"status": "success",
					},
				)
				require.NoError(tCtx, err)
				require.Equal(tCtx, uint64(1), hist.GetAggregatedSampleCount(), "expected one success sample in wait duration histogram")
			},
		},
		"bound-claim-with-failed-binding": {
			pod:    podWithClaimName,
			claims: []*resourceapi.ResourceClaim{failedBindingClaim},
			objs:   []apiruntime.Object{workerNodeSlice},
			want: want{
				filter: perNodeResult{
					workerNode.Name: {
						status: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `resourceclaim not available on the node`),
					},
				},
				postfilter: result{
					changes: change{
						claim: func(in *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							return st.FromResourceClaim(in).
								Allocation(nil).
								AllocatedDeviceStatuses(nil).
								Obj()
						},
					},
					status: fwk.NewStatus(fwk.Unschedulable, `deallocation of ResourceClaim completed`),
				},
			},
		},
		"bound-claim-with-timed-out-binding": {
			pod: podWithClaimName,
			claims: func() []*resourceapi.ResourceClaim {
				claim := allocatedClaim.DeepCopy()
				claim.Status.Allocation = allocationResultWithBindingConditions.DeepCopy()
				// This claim has binding conditions but is timed out.
				claim.Status.Allocation.AllocationTimestamp = ptr.To(metav1.NewTime(time.Now().Add(-10 * time.Minute)))
				claim.Status.Devices = []resourceapi.AllocatedDeviceStatus{
					{
						Driver: driver,
						Pool:   nodeName,
						Device: "instance-1",
					},
				}
				return []*resourceapi.ResourceClaim{claim}
			}(),
			want: want{
				filter: perNodeResult{
					workerNode.Name: {
						status: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `resourceclaim not available on the node`),
					},
				},
				postfilter: result{
					changes: change{
						claim: func(in *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							return st.FromResourceClaim(in).
								Allocation(nil).
								AllocatedDeviceStatuses(nil).
								Obj()
						},
					},
					status: fwk.NewStatus(fwk.Unschedulable, `deallocation of ResourceClaim completed`),
				},
			},
		},
		"prebind-fail-with-binding-timeout": {
			patchTestCase: func(tc *testPluginCase) {
				// The time stamps must be injected into the test case right
				// before it starts to get tested.
				now := time.Now()

				// Set the allocation time so that the claim is not timed out
				// yet when the test starts, but then times out relatively quickly (the 10 seconds)
				// when the test executes PreBind.
				bindingTimeout := tc.args.BindingTimeout.Duration
				timeoutAfter := 10 * time.Second
				allocatedAt := now.Add(-bindingTimeout).Add(timeoutAfter)

				claim := allocatedClaim.DeepCopy()
				claim.Status.Allocation = allocationResultWithBindingConditions.DeepCopy()
				// This claim has binding conditions but is not timed out.
				claim.Status.Allocation.AllocationTimestamp = ptr.To(metav1.NewTime(allocatedAt))
				claim.Status.Devices = []resourceapi.AllocatedDeviceStatus{
					{
						Driver: driver,
						Pool:   nodeName,
						Device: "instance-1",
					},
				}
				tc.claims = []*resourceapi.ResourceClaim{claim}

				claim = claim.DeepCopy()
				claim.Status.Devices = []resourceapi.AllocatedDeviceStatus{
					{
						Driver: driver,
						Pool:   nodeName,
						Device: "instance-1",
					},
				}
				tc.want.prebind.assumedClaim = reserve(claim, podWithClaimName)
			},

			args: &config.DynamicResourcesArgs{
				BindingTimeout: &metav1.Duration{Duration: 600 * time.Second},
			},
			pod:    podWithClaimName,
			claims: nil, // Set in patchTestCase.
			want: want{
				prebind: result{
					assumedClaim: nil, // Set in patchTestCase.
					changes: change{
						claim: func(in *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							return st.FromResourceClaim(in).
								ReservedFor(resourceapi.ResourceClaimConsumerReference{Resource: "pods", Name: podName, UID: types.UID(podUID)}).
								Obj()
						},
					},
					// From isPodReadyForBinding.
					status: fwk.AsStatus(fmt.Errorf("%w: claim=%s", ErrDeviceBindingTimeout, claim.Name)),
				},
			},
			metrics: func(tCtx ktesting.TContext, g compbasemetrics.Gatherer) {
				// Counter: timeouts_total should have exactly one event
				timeouts, err := testutil.GetCounterValuesFromGatherer(
					g,
					"scheduler_dra_bindingconditions_allocations_total",
					map[string]string{
						"status": "timeout",
					},
					"driver",
				)
				require.NoError(tCtx, err)

				var totalTimeouts float64
				for _, v := range timeouts {
					totalTimeouts += v
				}
				require.InEpsilon(tCtx, float64(1), totalTimeouts, 0.1, "expected exactly one timeout with BindingConditions")

				// Histogram: one timeout sample with requires_bindingconditions=true
				hist, err := testutil.GetHistogramVecFromGatherer(
					g,
					"scheduler_dra_bindingconditions_wait_duration_seconds",
					map[string]string{
						"status": "timeout",
					},
				)
				require.NoError(tCtx, err)
				require.Equal(tCtx, uint64(1), hist.GetAggregatedSampleCount(), "expected one timeout sample in wait duration histogram")
			},
		},
		"bound-claim-with-mixed-binding-conditions": {
			pod: podWithClaimName,
			claims: func() []*resourceapi.ResourceClaim {
				claim := allocatedClaim.DeepCopy()
				claim.Status.Allocation = allocationResultWithBindingConditions.DeepCopy()
				// This claim has binding conditions but is timed out.
				claim.Status.Allocation.AllocationTimestamp = ptr.To(metav1.NewTime(time.Now().Add(-10 * time.Minute)))
				claim.Status.Devices = []resourceapi.AllocatedDeviceStatus{
					{
						Driver: driver,
						Pool:   nodeName,
						Device: "instance-1",
						Conditions: []metav1.Condition{
							{Type: "condition1", Status: metav1.ConditionTrue},
							{Type: "condition2", Status: metav1.ConditionFalse},
						},
					},
				}
				return []*resourceapi.ResourceClaim{claim}
			}(),
			want: want{
				filter: perNodeResult{
					workerNode.Name: {
						status: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `resourceclaim not available on the node`),
					},
				},
				postfilter: result{
					changes: change{
						claim: func(in *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							return st.FromResourceClaim(in).
								Allocation(nil).
								AllocatedDeviceStatuses(nil).
								Obj()
						},
					},
					status: fwk.NewStatus(fwk.Unschedulable, `deallocation of ResourceClaim completed`),
				},
			},
		},
		"bound-claim-without-binding-conditions": {
			// This test ensures that when DRADeviceBindingConditions is enabled,
			// but the claim has no binding conditions or binding failures,
			// the plugin proceeds as if all conditions are satisfied.
			pod:    podWithClaimTemplateInStatus,
			claims: []*resourceapi.ResourceClaim{allocatedClaim, otherClaim},
			want: want{
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(allocatedClaim, podWithClaimTemplateInStatus)),
					changes: change{
						claim: func(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							if claim.Name == claimName {
								claim = claim.DeepCopy()
								claim.Status.ReservedFor = inUseClaim.Status.ReservedFor
								claim = addAllocationTimestamp(claim)
							}
							return claim
						},
					},
					status: nil,
				},
			},
		},
		"multi-claims-binding-conditions-all-success": {
			pod:     podWithTwoClaimNames,
			claims:  []*resourceapi.ResourceClaim{boundClaim, boundClaim2},
			classes: []*resourceapi.DeviceClass{deviceClass},
			nodes:   []*v1.Node{workerNode},
			objs:    []apiruntime.Object{fabricSlice, fabricSlice2},
			want: want{
				prebind: result{
					assumedClaim: reserve(boundClaim, podWithTwoClaimNames),
					changes: change{
						claim: func(in *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							return st.FromResourceClaim(in).
								ReservedFor(resourceapi.ResourceClaimConsumerReference{Resource: "pods", Name: podName, UID: types.UID(podUID)}).
								Obj()
						},
					},
					status: nil,
				},
			},
		},
		"multi-claims-binding-conditions-one-fail": {
			pod:     podWithTwoClaimNames,
			claims:  []*resourceapi.ResourceClaim{boundClaim, failedBindingClaim2},
			classes: []*resourceapi.DeviceClass{deviceClass},
			nodes:   []*v1.Node{workerNode},
			objs:    []apiruntime.Object{fabricSlice, fabricSlice2},
			want: want{
				filter: perNodeResult{
					workerNode.Name: {
						status: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `resourceclaim not available on the node`),
					},
				},
				postfilter: result{
					changes: change{
						claim: func(in *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							if in.Name == claimName2 {
								return st.FromResourceClaim(in).
									Allocation(nil).
									AllocatedDeviceStatuses(nil).
									Obj()
							} else {
								return in
							}
						},
					},
					status: fwk.NewStatus(fwk.Unschedulable, `deallocation of ResourceClaim completed`),
				},
			},
		},
		"single-claim-prioritized-list-scoring": {
			pod:     podWithClaimName,
			claims:  []*resourceapi.ResourceClaim{pendingClaimWithPrioritizedListAndSelector},
			classes: []*resourceapi.DeviceClass{deviceClass},
			nodes:   []*v1.Node{workerNode, workerNode2},
			objs: []apiruntime.Object{
				st.MakeResourceSlice(nodeName, driver).Device("instance-1", map[resourceapi.QualifiedName]resourceapi.DeviceAttribute{attrName: {BoolValue: ptr.To(true)}}).Obj(),
				st.MakeResourceSlice(node2Name, driver).Device("instance-1", map[resourceapi.QualifiedName]resourceapi.DeviceAttribute{attrName: {BoolValue: ptr.To(false)}}).Obj(),
			},
			want: want{
				scoreResult: perNodeScoreResult{
					nodeName:  8,
					node2Name: 7,
				},
				normalizeScoreResult: fwk.NodeScoreList{
					{
						Name:  nodeName,
						Score: 100,
					},
					{
						Name:  node2Name,
						Score: 87,
					},
				},
				reserve: result{
					inFlightClaims: []metav1.Object{allocatedClaimWithPrioritizedListAndSelector},
				},
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(allocatedClaimWithPrioritizedListAndSelector, podWithClaimName)),
					changes: change{
						claim: func(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							if claim.Name == claimName {
								claim = claim.DeepCopy()
								claim.Finalizers = allocatedClaimWithPrioritizedListAndSelector.Finalizers
								claim.Status = inUseClaimWithPrioritizedListAndSelector.Status
								claim = addAllocationTimestamp(claim)
							}
							return claim
						},
					},
				},
			},
		},
		"multiple-claims-prioritized-list-scoring": {
			pod:     podWithTwoClaimNames,
			claims:  []*resourceapi.ResourceClaim{pendingClaimWithPrioritizedList, pendingClaim2WithPrioritizedListAndMultipleSubrequests},
			classes: []*resourceapi.DeviceClass{deviceClass},
			nodes:   []*v1.Node{workerNode, workerNode2, workerNode3},
			objs: []apiruntime.Object{
				st.MakeResourceSlice(nodeName, driver).
					Device("instance-1").
					Device("instance-2").
					Device("instance-3").
					Device("instance-4").Obj(),
				st.MakeResourceSlice(node2Name, driver).
					Device("instance-1").
					Device("instance-2").Obj(),
				st.MakeResourceSlice(node3Name, driver).
					Device("instance-1").Obj(),
			},
			want: want{
				filter: perNodeResult{
					workerNode3.Name: {
						status: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `cannot allocate all claims`),
					},
				},
				scoreResult: perNodeScoreResult{
					workerNode.Name:  15,
					workerNode2.Name: 13,
				},
				normalizeScoreResult: fwk.NodeScoreList{
					{
						Name:  workerNode.Name,
						Score: 100,
					},
					{
						Name:  workerNode2.Name,
						Score: 86,
					},
				},
				reserve: result{
					inFlightClaims: []metav1.Object{allocatedClaimWithPrioritizedList, allocatedClaim2WithPrioritizedListAndMultipleSubrequests},
				},
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(allocatedClaimWithPrioritizedList, podWithTwoClaimNames)),
					changes: change{
						claim: func(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							if claim.Name == claimName {
								claim = claim.DeepCopy()
								claim.Finalizers = inUseClaimWithPrioritizedList.Finalizers
								claim.Status = inUseClaimWithPrioritizedList.Status
								claim = addAllocationTimestamp(claim)
							}
							if claim.Name == claimName2 {
								claim = claim.DeepCopy()
								claim.Finalizers = inUseClaim2WithPrioritizedListAndMultipleSubrequests.Finalizers
								claim.Status = inUseClaim2WithPrioritizedListAndMultipleSubrequests.Status
								claim = addAllocationTimestamp(claim)
							}
							return claim
						},
					},
				},
			},
		},
		"multiple-requests-prioritized-list-scoring": {
			pod:     podWithClaimName,
			claims:  []*resourceapi.ResourceClaim{pendingClaimWithMultiplePrioritizedListRequests},
			classes: []*resourceapi.DeviceClass{deviceClass},
			nodes:   []*v1.Node{workerNode, workerNode2, workerNode3},
			objs: []apiruntime.Object{
				st.MakeResourceSlice(nodeName, driver).
					Device("instance-1").
					Device("instance-2").
					Device("instance-3").
					Device("instance-4").Obj(),
				st.MakeResourceSlice(node2Name, driver).
					Device("instance-1").
					Device("instance-2").
					Device("instance-3").Obj(),
				st.MakeResourceSlice(node3Name, driver).
					Device("instance-1").
					Device("instance-2").Obj(),
			},
			want: want{
				scoreResult: perNodeScoreResult{
					workerNode.Name:  16,
					workerNode2.Name: 15,
					workerNode3.Name: 14,
				},
				normalizeScoreResult: fwk.NodeScoreList{
					{
						Name:  workerNode.Name,
						Score: 100,
					},
					{
						Name:  workerNode2.Name,
						Score: 93,
					},
					{
						Name:  workerNode3.Name,
						Score: 87,
					},
				},
				reserve: result{
					inFlightClaims: []metav1.Object{allocatedClaimWithMultiplePrioritizedListRequests},
				},
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(allocatedClaimWithMultiplePrioritizedListRequests, podWithClaimName)),
					changes: change{
						claim: func(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							if claim.Name == claimName {
								claim = claim.DeepCopy()
								claim.Finalizers = inUseClaimWithMultiplePrioritizedListRequests.Finalizers
								claim.Status = inUseClaimWithMultiplePrioritizedListRequests.Status
								claim = addAllocationTimestamp(claim)
							}
							return claim
						},
					},
				},
			},
		},
		"node-allocatable-resource-multiplier": {
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRANodeAllocatableResources: true},
			nodes:            []*v1.Node{workerNodeWithCapacity},
			pod:              podWithClaimReferenceInContainer,
			patchTestCase: func(tc *testPluginCase) {
				// In a real scheduling cycle, the Assume phase pre-populates the Pod's
				// ExtraNodeAllocatableResources in the cache before PreBind runs.
				// Because this plugin unit test skips the Assume phase, we must manually
				// inject the expected status into the mock Pod to satisfy the equality check
				// in patchPodStatus.
				tc.pod = tc.pod.DeepCopy()
				tc.pod.Status.ExtraNodeAllocatableResources = []v1.ExtraNodeAllocatableResource{
					{
						ContainerName: "",
						Requests:      v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1"), v1.ResourceMemory: apiresource.MustParse("1Gi")},
						Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1"), v1.ResourceMemory: apiresource.MustParse("1Gi")},
					},
					{
						ContainerName: tc.pod.Spec.Containers[0].Name,
						Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1"), v1.ResourceMemory: apiresource.MustParse("1Gi")},
					},
				}
			},
			claims:  []*resourceapi.ResourceClaim{pendingClaim},
			classes: []*resourceapi.DeviceClass{deviceClass},
			objs: func() []apiruntime.Object {
				slice := st.MakeResourceSlice(nodeName, driver).Device("instance-1").Obj()
				slice.Spec.Devices[0].NodeAllocatableResources = map[v1.ResourceName]resourceapi.NodeAllocatableResource{
					v1.ResourceCPU:    {Mapping: &resourceapi.NodeAllocatableMapping{DeviceMultiplier: new(apiresource.MustParse("1"))}},
					v1.ResourceMemory: {Mapping: &resourceapi.NodeAllocatableMapping{DeviceMultiplier: new(apiresource.MustParse("1Gi"))}},
				}
				return []apiruntime.Object{slice, podWithClaimReferenceInContainer}
			}(),
			want: want{
				filter: perNodeResult{
					workerNodeWithCapacity.Name: {
						status: nil, // Expect Success
						extraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
							{
								ContainerName: "",
								Requests:      v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1"), v1.ResourceMemory: apiresource.MustParse("1Gi")},
								Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1"), v1.ResourceMemory: apiresource.MustParse("1Gi")},
							},
							{
								ContainerName: podWithClaimReferenceInContainer.Spec.Containers[0].Name,
								Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1"), v1.ResourceMemory: apiresource.MustParse("1Gi")},
							},
						},
					},
				},
				reserve: result{
					inFlightClaims: []metav1.Object{allocatedClaim},
				},
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(allocatedClaim, podWithClaimReferenceInContainer)),
					changes: change{
						claim: func(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							if claim.Name == claimName {
								claim = claim.DeepCopy()
								claim.Status.Allocation = allocationResult
								claim.Status.ReservedFor = inUseClaim.Status.ReservedFor
								claim.Finalizers = allocatedClaim.Finalizers
								claim = addAllocationTimestamp(claim)
							}
							return claim
						},
						pod: func(pod *v1.Pod) *v1.Pod {
							if pod.Name == podName {
								p := pod.DeepCopy()
								p.Status.ExtraNodeAllocatableResources = []v1.ExtraNodeAllocatableResource{
									{
										ContainerName: "",
										Requests:      v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1"), v1.ResourceMemory: apiresource.MustParse("1Gi")},
										Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1"), v1.ResourceMemory: apiresource.MustParse("1Gi")},
									},
									{
										ContainerName: podWithClaimReferenceInContainer.Spec.Containers[0].Name,
										Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1"), v1.ResourceMemory: apiresource.MustParse("1Gi")},
									},
								}
								return p
							}
							return pod
						},
					},
				},
			},
		},
		"node-allocatable-status-rejected-before-claim-writes": {
			// ResourceQuota can reject the status write, which then must not leave an allocation behind.
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRANodeAllocatableResources: true},
			failPatch:        true,
			nodes:            []*v1.Node{workerNodeWithCapacity},
			pod:              podWithClaimReferenceInContainer,
			patchTestCase: func(tc *testPluginCase) {
				tc.pod = tc.pod.DeepCopy()
				tc.pod.Status.ExtraNodeAllocatableResources = []v1.ExtraNodeAllocatableResource{
					{
						ContainerName: "",
						Requests:      v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1")},
						Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1")},
					},
					{
						ContainerName: tc.pod.Spec.Containers[0].Name,
						Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1")},
					},
				}
			},
			claims:  []*resourceapi.ResourceClaim{pendingClaim},
			classes: []*resourceapi.DeviceClass{deviceClass},
			objs: func() []apiruntime.Object {
				slice := st.MakeResourceSlice(nodeName, driver).Device("instance-1").Obj()
				slice.Spec.Devices[0].NodeAllocatableResources = map[v1.ResourceName]resourceapi.NodeAllocatableResource{
					v1.ResourceCPU: {Mapping: &resourceapi.NodeAllocatableMapping{DeviceMultiplier: new(apiresource.MustParse("1"))}},
				}
				return []apiruntime.Object{slice, podWithClaimReferenceInContainer}
			}(),
			want: want{
				filter: perNodeResult{
					workerNodeWithCapacity.Name: {
						extraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
							{
								Requests: v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1")},
								Limits:   v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1")},
							},
							{
								ContainerName: podWithClaimReferenceInContainer.Spec.Containers[0].Name,
								Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1")},
							},
						},
					},
				},
				reserve: result{
					inFlightClaims: []metav1.Object{allocatedClaim},
				},
				prebind: result{
					inFlightClaims: []metav1.Object{allocatedClaim},
					status:         fwk.NewStatus(fwk.Error, `patch error`),
				},
			},
		},
		"node-allocatable-unreserve-without-prebind": {
			// Unreserve also undoes simulations in which PreBind never ran, so it sends no request. The pod in
			// the API server has entries only so that a request would show up as a change.
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRANodeAllocatableResources: true},
			nodes:            []*v1.Node{workerNodeWithCapacity},
			pod:              podWithClaimReferenceInContainer,
			claims:           []*resourceapi.ResourceClaim{pendingClaim},
			classes:          []*resourceapi.DeviceClass{deviceClass},
			objs: func() []apiruntime.Object {
				slice := st.MakeResourceSlice(nodeName, driver).Device("instance-1").Obj()
				slice.Spec.Devices[0].NodeAllocatableResources = map[v1.ResourceName]resourceapi.NodeAllocatableResource{
					v1.ResourceCPU:    {Mapping: &resourceapi.NodeAllocatableMapping{DeviceMultiplier: new(apiresource.MustParse("1"))}},
					v1.ResourceMemory: {Mapping: &resourceapi.NodeAllocatableMapping{DeviceMultiplier: new(apiresource.MustParse("1Gi"))}},
				}
				return []apiruntime.Object{slice, podWithStaleExtraNodeAllocatableResources}
			}(),
			want: want{
				filter: perNodeResult{
					workerNodeWithCapacity.Name: {
						extraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
							{
								ContainerName: "",
								Requests:      v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1"), v1.ResourceMemory: apiresource.MustParse("1Gi")},
								Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1"), v1.ResourceMemory: apiresource.MustParse("1Gi")},
							},
							{
								ContainerName: podWithClaimReferenceInContainer.Spec.Containers[0].Name,
								Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1"), v1.ResourceMemory: apiresource.MustParse("1Gi")},
							},
						},
					},
				},
				reserve: result{
					inFlightClaims: []metav1.Object{allocatedClaim},
				},
				unreserveBeforePreBind: &result{
					changes: change{
						pod: func(*v1.Pod) *v1.Pod {
							return podWithStaleExtraNodeAllocatableResources.DeepCopy()
						},
					},
				},
			},
		},
		"node-allocatable-stale-entries-cleared-in-prebind": {
			// No device on the chosen node maps node allocatable resources, so no write
			// would replace the entries of the earlier attempt.
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRANodeAllocatableResources: true},
			pod:              podWithStaleExtraNodeAllocatableResources,
			claims:           []*resourceapi.ResourceClaim{pendingClaim},
			classes:          []*resourceapi.DeviceClass{deviceClass},
			objs:             []apiruntime.Object{workerNodeSlice, podWithStaleExtraNodeAllocatableResources},
			want: want{
				reserve: result{
					inFlightClaims: []metav1.Object{allocatedClaim},
				},
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(allocatedClaim, podWithStaleExtraNodeAllocatableResources)),
					changes: change{
						claim: func(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							if claim.Name == claimName {
								claim = claim.DeepCopy()
								claim.Status.Allocation = allocationResult
								claim.Status.ReservedFor = inUseClaim.Status.ReservedFor
								claim.Finalizers = allocatedClaim.Finalizers
								claim = addAllocationTimestamp(claim)
							}
							return claim
						},
						pod: func(pod *v1.Pod) *v1.Pod {
							if pod.Name == podName {
								pod = pod.DeepCopy()
								pod.Status.ExtraNodeAllocatableResources = []v1.ExtraNodeAllocatableResource{}
							}
							return pod
						},
					},
				},
			},
		},
		"node-allocatable-stale-entries-clear-failure": {
			// Binding with the entries of the earlier attempt would account for them.
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRANodeAllocatableResources: true},
			failPatch:        true,
			pod:              podWithStaleExtraNodeAllocatableResources,
			claims:           []*resourceapi.ResourceClaim{pendingClaim},
			classes:          []*resourceapi.DeviceClass{deviceClass},
			objs:             []apiruntime.Object{workerNodeSlice, podWithStaleExtraNodeAllocatableResources},
			want: want{
				reserve: result{
					inFlightClaims: []metav1.Object{allocatedClaim},
				},
				prebind: result{
					inFlightClaims: []metav1.Object{allocatedClaim},
					status:         fwk.NewStatus(fwk.Error, `clear extraNodeAllocatableResources of pod default/my-pod: patch error`),
				},
			},
		},
		"node-allocatable-stale-entries-cleared-for-pod-without-claims": {
			// The pod has no claims in this attempt, for example because its extended resources are
			// now served by a device plugin, so PreFilter returns Skip and PreBind still clears.
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRANodeAllocatableResources: true},
			nodes:            []*v1.Node{workerNode},
			patchTestCase: func(tc *testPluginCase) {
				tc.pod = podWithStaleExtraNodeAllocatableResources.DeepCopy()
				tc.pod.Spec.ResourceClaims = nil
				for i := range tc.pod.Spec.Containers {
					tc.pod.Spec.Containers[i].Resources.Claims = nil
				}
				tc.objs = []apiruntime.Object{tc.pod}
			},
			want: want{
				prefilter: result{
					status: fwk.NewStatus(fwk.Skip),
				},
				prebind: result{
					changes: change{
						pod: func(pod *v1.Pod) *v1.Pod {
							if pod.Name == podName {
								pod = pod.DeepCopy()
								pod.Status.ExtraNodeAllocatableResources = []v1.ExtraNodeAllocatableResource{}
							}
							return pod
						},
					},
				},
			},
		},
		"node-allocatable-stale-entries-cleared-in-postfilter": {
			// The pod is unschedulable, so no PreBind would clear the entries of the earlier attempt.
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRANodeAllocatableResources: true},
			pod:              podWithStaleExtraNodeAllocatableResources,
			claims:           []*resourceapi.ResourceClaim{pendingClaim},
			classes:          []*resourceapi.DeviceClass{deviceClass},
			objs:             []apiruntime.Object{podWithStaleExtraNodeAllocatableResources},
			want: want{
				filter: perNodeResult{
					workerNode.Name: {
						status: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `cannot allocate all claims`),
					},
				},
				postfilter: result{
					changes: change{
						pod: func(pod *v1.Pod) *v1.Pod {
							if pod.Name == podName {
								pod = pod.DeepCopy()
								pod.Status.ExtraNodeAllocatableResources = []v1.ExtraNodeAllocatableResource{}
							}
							return pod
						},
					},
					status: fwk.NewStatus(fwk.Unschedulable),
				},
			},
		},
		"node-allocatable-stale-entries-postfilter-clear-failure": {
			// Failing to clear does not fail PostFilter, which would also skip preemption.
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRANodeAllocatableResources: true},
			failPatch:        true,
			pod:              podWithStaleExtraNodeAllocatableResources,
			claims:           []*resourceapi.ResourceClaim{pendingClaim},
			classes:          []*resourceapi.DeviceClass{deviceClass},
			objs:             []apiruntime.Object{podWithStaleExtraNodeAllocatableResources},
			want: want{
				filter: perNodeResult{
					workerNode.Name: {
						status: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `cannot allocate all claims`),
					},
				},
				postfilter: result{
					status: fwk.NewStatus(fwk.Unschedulable),
				},
			},
		},
		"node-allocatable-stale-entries-cleared-in-podgroup-postfilter": {
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRANodeAllocatableResources: true, features.GenericWorkload: true},
			podGroups:        []*schedulingapi.PodGroup{podGroupWithClaimName},
			claims:           []*resourceapi.ResourceClaim{pendingClaim},
			classes:          []*resourceapi.DeviceClass{deviceClass},
			patchTestCase: func(tc *testPluginCase) {
				tc.pod = groupedPodWithClaimName.DeepCopy()
				tc.pod.Status.ExtraNodeAllocatableResources = podWithStaleExtraNodeAllocatableResources.Status.ExtraNodeAllocatableResources
				tc.objs = []apiruntime.Object{tc.pod}
			},
			want: want{
				filter: perNodeResult{
					workerNode.Name: {
						status: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `cannot allocate all claims`),
					},
				},
				postfilter: result{
					changes: change{
						pod: func(pod *v1.Pod) *v1.Pod {
							if pod.Name == podName {
								pod = pod.DeepCopy()
								pod.Status.ExtraNodeAllocatableResources = []v1.ExtraNodeAllocatableResource{}
							}
							return pod
						},
					},
					status: fwk.NewStatus(fwk.Unschedulable, `deallocation and deletion of ResourceClaims completed`),
				},
			},
		},
		"node-allocatable-mapping-and-overhead-in-same-device": {
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRANodeAllocatableResources: true},
			nodes:            []*v1.Node{workerNodeWithCapacity},
			pod:              podWithClaimReferenceInContainer,
			patchTestCase: func(tc *testPluginCase) {
				tc.pod = tc.pod.DeepCopy()
				tc.pod.Status.ExtraNodeAllocatableResources = []v1.ExtraNodeAllocatableResource{
					{
						ContainerName: "",
						Requests:      v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1"), v1.ResourceMemory: *apiresource.NewQuantity(100, apiresource.DecimalSI)},
						Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1"), v1.ResourceMemory: *apiresource.NewQuantity(100, apiresource.DecimalSI)},
					},
					{
						ContainerName: tc.pod.Spec.Containers[0].Name,
						Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1"), v1.ResourceMemory: *apiresource.NewQuantity(100, apiresource.DecimalSI)},
					},
				}
			},
			claims:  []*resourceapi.ResourceClaim{pendingClaim},
			classes: []*resourceapi.DeviceClass{deviceClass},
			objs: func() []apiruntime.Object {
				slice := st.MakeResourceSlice(nodeName, driver).Device("instance-1").Obj()
				slice.Spec.Devices[0].NodeAllocatableResources = map[v1.ResourceName]resourceapi.NodeAllocatableResource{
					v1.ResourceCPU:    {Mapping: &resourceapi.NodeAllocatableMapping{DeviceMultiplier: new(apiresource.MustParse("1"))}},
					v1.ResourceMemory: {Overhead: &resourceapi.NodeAllocatableOverhead{PerPod: apiresource.NewQuantity(100, apiresource.DecimalSI)}},
				}
				return []apiruntime.Object{slice, podWithClaimReferenceInContainer}
			}(),
			want: want{
				filter: perNodeResult{
					workerNodeWithCapacity.Name: {
						status: nil,
						extraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
							{
								ContainerName: "",
								Requests:      v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1"), v1.ResourceMemory: apiresource.MustParse("100")},
								Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1"), v1.ResourceMemory: apiresource.MustParse("100")},
							},
							{
								ContainerName: podWithClaimReferenceInContainer.Spec.Containers[0].Name,
								Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1"), v1.ResourceMemory: apiresource.MustParse("100")},
							},
						},
					},
				},
				reserve: result{
					inFlightClaims: []metav1.Object{allocatedClaim},
				},
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(allocatedClaim, podWithClaimReferenceInContainer)),
					changes: change{
						claim: func(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							if claim.Name == claimName {
								claim = claim.DeepCopy()
								claim.Status.Allocation = allocationResult
								claim.Status.ReservedFor = inUseClaim.Status.ReservedFor
								claim.Finalizers = allocatedClaim.Finalizers
								claim = addAllocationTimestamp(claim)
							}
							return claim
						},
						pod: func(pod *v1.Pod) *v1.Pod {
							if pod.Name == podName {
								p := pod.DeepCopy()
								p.Status.ExtraNodeAllocatableResources = []v1.ExtraNodeAllocatableResource{
									{
										ContainerName: "",
										Requests:      v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1"), v1.ResourceMemory: *apiresource.NewQuantity(100, apiresource.DecimalSI)},
										Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1"), v1.ResourceMemory: *apiresource.NewQuantity(100, apiresource.DecimalSI)},
									},
									{
										ContainerName: podWithClaimReferenceInContainer.Spec.Containers[0].Name,
										Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1"), v1.ResourceMemory: *apiresource.NewQuantity(100, apiresource.DecimalSI)},
									},
								}
								return p
							}
							return pod
						},
					},
				},
			},
		},
		"node-allocatable-resource-capacitykey": {
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRANodeAllocatableResources: true},
			nodes:            []*v1.Node{workerNodeWithCapacity},
			pod:              podWithClaimReferenceInContainer,
			patchTestCase: func(tc *testPluginCase) {
				// Simulate the Assume phase by pre-populating the status
				tc.pod = tc.pod.DeepCopy()
				tc.pod.Status.ExtraNodeAllocatableResources = []v1.ExtraNodeAllocatableResource{
					{
						ContainerName: "",
						Requests:      v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1")},
						Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1")},
					},
					{
						ContainerName: tc.pod.Spec.Containers[0].Name,
						Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1")},
					},
				}
			},
			claims:  []*resourceapi.ResourceClaim{st.FromResourceClaim(nodeAllocatableClaimWithCapacity).OwnerReference(podName, podUID, podKind).Obj()},
			classes: []*resourceapi.DeviceClass{deviceClass},
			objs:    []apiruntime.Object{workerNodeSliceWithNodeAllocatableResource(), podWithClaimReferenceInContainer},
			want: want{
				filter: perNodeResult{
					workerNodeWithCapacity.Name: {
						status: nil,
						extraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
							{
								ContainerName: "",
								Requests:      v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1")},
								Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1")},
							},
							{
								ContainerName: podWithClaimReferenceInContainer.Spec.Containers[0].Name,
								Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1")},
							},
						},
					},
				},
				reserve: result{
					inFlightClaims: []metav1.Object{
						st.FromResourceClaim(pendingNodeAllocatableClaimWithCapacity).
							Allocation(nodeAllocatableResAllocationResult).
							Obj(),
					},
				},
				prebind: result{
					assumedClaim: addAllocationTimestamp(st.FromResourceClaim(pendingNodeAllocatableClaimWithCapacity).
						Allocation(nodeAllocatableResAllocationResult).
						ReservedForPod(podName, types.UID(podUID)).
						Obj()),
					changes: change{
						claim: func(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							if claim.Name == claimName {
								c := claim.DeepCopy()
								c.Finalizers = []string{resourceapi.Finalizer}
								alloc := nodeAllocatableResAllocationResult.DeepCopy()
								c.Status.Allocation = alloc
								c.Status.ReservedFor = []resourceapi.ResourceClaimConsumerReference{{Resource: "pods", Name: podName, UID: types.UID(podUID)}}
								c = addAllocationTimestamp(c)
								return c
							}
							return claim
						},
						pod: func(pod *v1.Pod) *v1.Pod {
							if pod.Name == podName {
								p := pod.DeepCopy()
								p.Status.ExtraNodeAllocatableResources = []v1.ExtraNodeAllocatableResource{
									{
										ContainerName: "",
										Requests:      v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1")},
										Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1")},
									},
									{
										ContainerName: podWithClaimReferenceInContainer.Spec.Containers[0].Name,
										Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1")},
									},
								}
								return p
							}
							return pod
						},
					},
				},
			},
		},
		"node-allocatable-resource-capacitykey-and-multiplier": {
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRANodeAllocatableResources: true},
			nodes:            []*v1.Node{workerNodeWithCapacity},
			pod:              podWithClaimReferenceInContainer,
			patchTestCase: func(tc *testPluginCase) {
				// Simulate the Assume phase by pre-populating the status
				tc.pod = tc.pod.DeepCopy()
				tc.pod.Status.ExtraNodeAllocatableResources = []v1.ExtraNodeAllocatableResource{
					{
						ContainerName: "",
						Requests:      v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1"), v1.ResourceMemory: apiresource.MustParse("1Gi")},
						Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1"), v1.ResourceMemory: apiresource.MustParse("1Gi")},
					},
					{
						ContainerName: tc.pod.Spec.Containers[0].Name,
						Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1"), v1.ResourceMemory: apiresource.MustParse("1Gi")},
					},
				}
			},
			claims:  []*resourceapi.ResourceClaim{st.FromResourceClaim(nodeAllocatableClaimWithCapacity).OwnerReference(podName, podUID, podKind).Obj()},
			classes: []*resourceapi.DeviceClass{deviceClass},
			objs: func() []apiruntime.Object {
				slice := workerNodeSliceWithNodeAllocatableResource()
				slice.Spec.Devices[0].NodeAllocatableResources[v1.ResourceMemory] = resourceapi.NodeAllocatableResource{
					Mapping: &resourceapi.NodeAllocatableMapping{
						DeviceMultiplier: new(apiresource.MustParse("1Gi")),
					},
				}
				return []apiruntime.Object{slice, podWithClaimReferenceInContainer}
			}(),
			want: want{
				filter: perNodeResult{
					workerNodeWithCapacity.Name: {
						status: nil,
						extraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
							{
								ContainerName: "",
								Requests:      v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1"), v1.ResourceMemory: apiresource.MustParse("1Gi")},
								Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1"), v1.ResourceMemory: apiresource.MustParse("1Gi")},
							},
							{
								ContainerName: podWithClaimReferenceInContainer.Spec.Containers[0].Name,
								Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1"), v1.ResourceMemory: apiresource.MustParse("1Gi")},
							},
						},
					},
				},
				reserve: result{
					inFlightClaims: []metav1.Object{
						st.FromResourceClaim(pendingNodeAllocatableClaimWithCapacity).
							Allocation(nodeAllocatableResAllocationResult).
							Obj(),
					},
				},
				prebind: result{
					assumedClaim: addAllocationTimestamp(st.FromResourceClaim(pendingNodeAllocatableClaimWithCapacity).
						Allocation(nodeAllocatableResAllocationResult).
						ReservedForPod(podName, types.UID(podUID)).
						Obj()),
					changes: change{
						claim: func(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							if claim.Name == claimName {
								c := claim.DeepCopy()
								c.Finalizers = []string{resourceapi.Finalizer}
								alloc := nodeAllocatableResAllocationResult.DeepCopy()
								c.Status.Allocation = alloc
								c.Status.ReservedFor = []resourceapi.ResourceClaimConsumerReference{{Resource: "pods", Name: podName, UID: types.UID(podUID)}}
								c = addAllocationTimestamp(c)
								return c
							}
							return claim
						},
						pod: func(pod *v1.Pod) *v1.Pod {
							if pod.Name == podName {
								p := pod.DeepCopy()
								p.Status.ExtraNodeAllocatableResources = []v1.ExtraNodeAllocatableResource{
									{
										ContainerName: "",
										Requests:      v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1"), v1.ResourceMemory: apiresource.MustParse("1Gi")},
										Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1"), v1.ResourceMemory: apiresource.MustParse("1Gi")},
									},
									{
										ContainerName: podWithClaimReferenceInContainer.Spec.Containers[0].Name,
										Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1"), v1.ResourceMemory: apiresource.MustParse("1Gi")},
									},
								}
								return p
							}
							return pod
						},
					},
				},
			},
		},
		"node-allocatable-resource-insufficient-resources-with-multiplier": {
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRANodeAllocatableResources: true},
			nodes:            []*v1.Node{workerNodeWithCapacity},
			pod:              podWithClaimReferenceInContainer,
			claims:           []*resourceapi.ResourceClaim{pendingClaim},
			classes:          []*resourceapi.DeviceClass{deviceClass},
			objs: func() []apiruntime.Object {
				slice := st.MakeResourceSlice(nodeName, driver).Device("instance-1").Obj()
				slice.Spec.Devices[0].NodeAllocatableResources = map[v1.ResourceName]resourceapi.NodeAllocatableResource{
					v1.ResourceCPU: {Mapping: &resourceapi.NodeAllocatableMapping{DeviceMultiplier: new(apiresource.MustParse("11"))}}, // Exceeds node capacity of 10
				}
				return []apiruntime.Object{slice, podWithClaimReferenceInContainer}
			}(),
			want: want{
				filter: perNodeResult{
					workerNodeWithCapacity.Name: {status: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `Insufficient cpu`)},
				},
				postfilter: result{
					status: fwk.NewStatus(fwk.Unschedulable),
				},
			},
		},
		"node-allocatable-node-without-declared-feature": {
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRANodeAllocatableResources: true},
			nodes: []*v1.Node{func() *v1.Node {
				node := workerNodeWithCapacity.DeepCopy()
				node.Status.DeclaredFeatures = []string{dranodeallocatableresources.DRANodeAllocatableResourcesFeatureGate}
				return node
			}()},
			pod:     podWithClaimReferenceInContainer,
			claims:  []*resourceapi.ResourceClaim{pendingClaim},
			classes: []*resourceapi.DeviceClass{deviceClass},
			objs: func() []apiruntime.Object {
				slice := st.MakeResourceSlice(nodeName, driver).Device("instance-1").Obj()
				slice.Spec.Devices[0].NodeAllocatableResources = map[v1.ResourceName]resourceapi.NodeAllocatableResource{
					v1.ResourceCPU: {Mapping: &resourceapi.NodeAllocatableMapping{DeviceMultiplier: new(apiresource.MustParse("1"))}},
				}
				return []apiruntime.Object{slice, podWithClaimReferenceInContainer}
			}(),
			want: want{
				filter: perNodeResult{
					workerNodeWithCapacity.Name: {status: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, "node does not declare the "+dranodeallocatableresources.DRANodeAllocatableResourcesFeature+" feature (requires a kubelet with the "+dranodeallocatableresources.DRANodeAllocatableResourcesFeatureGate+" feature gate enabled)")},
				},
				postfilter: result{
					status: fwk.NewStatus(fwk.Unschedulable),
				},
			},
		},
		"node-allocatable-resource-insufficient-with-other-plugin-entries": {
			// The claim's CPU fits the node alone, but not on top of what another plugin recorded.
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRANodeAllocatableResources: true},
			nodes:            []*v1.Node{workerNodeWithCapacity},
			pod:              podWithClaimReferenceInContainer,
			claims:           []*resourceapi.ResourceClaim{pendingClaim},
			classes:          []*resourceapi.DeviceClass{deviceClass},
			objs: func() []apiruntime.Object {
				slice := st.MakeResourceSlice(nodeName, driver).Device("instance-1").Obj()
				slice.Spec.Devices[0].NodeAllocatableResources = map[v1.ResourceName]resourceapi.NodeAllocatableResource{
					v1.ResourceCPU: {Mapping: &resourceapi.NodeAllocatableMapping{DeviceMultiplier: new(apiresource.MustParse("1"))}},
				}
				return []apiruntime.Object{slice, podWithClaimReferenceInContainer}
			}(),
			otherPluginNodeAllocatableEntries: map[string][]v1.ExtraNodeAllocatableResource{workerNodeWithCapacity.Name: {{
				ContainerName: "",
				Requests:      v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("10")},
				Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("10")},
			}}},
			want: want{
				filter: perNodeResult{
					workerNodeWithCapacity.Name: {
						status: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `Insufficient cpu`),
						extraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("10")},
							Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("10")},
						}},
					},
				},
				postfilter: result{
					status: fwk.NewStatus(fwk.Unschedulable),
				},
			},
		},
		"node-allocatable-resource-insufficient-with-capacityKey": {
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRANodeAllocatableResources: true},
			nodes:            []*v1.Node{workerNodeWithCapacity},
			pod:              podWithClaimReferenceInContainer,
			claims: func() []*resourceapi.ResourceClaim {
				claim := nodeAllocatableClaimWithCapacity.DeepCopy()
				claim.Spec.Devices.Requests[0].Exactly.Capacity.Requests[nodeAllocatableResourceCapacityName] = apiresource.MustParse("11") // Exceeds node capacity of 10
				return []*resourceapi.ResourceClaim{st.FromResourceClaim(claim).OwnerReference(podName, podUID, podKind).Obj()}
			}(),
			classes: []*resourceapi.DeviceClass{deviceClass},
			objs:    []apiruntime.Object{workerNodeSliceWithNodeAllocatableResource(), podWithClaimReferenceInContainer},
			want: want{
				filter: perNodeResult{
					workerNodeWithCapacity.Name: {status: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `cannot allocate all claims`)},
				},
				postfilter: result{
					status: fwk.NewStatus(fwk.Unschedulable),
				},
			},
		},
		"node-allocatable-direct-mapped-sharing-rejected": {
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRANodeAllocatableResources: true},
			nodes:            []*v1.Node{workerNode},
			pod:              podWithClaimReferenceInContainer,
			claims: func() []*resourceapi.ResourceClaim {
				claim := allocatedClaim.DeepCopy()
				claim.Status.ReservedFor = []resourceapi.ResourceClaimConsumerReference{
					{
						UID: "other-pod-uid",
					},
				}
				return []*resourceapi.ResourceClaim{claim}
			}(),
			classes: []*resourceapi.DeviceClass{deviceClass},
			existingPods: []*v1.Pod{
				st.MakePod().Name("other-pod").Namespace("default").
					Node(nodeName).
					PodResourceClaims(v1.PodResourceClaim{
						Name:              "my-claim-ref",
						ResourceClaimName: new(claimName),
					}).
					Obj(),
			},
			objs: func() []apiruntime.Object {
				slice := st.MakeResourceSlice(nodeName, driver).Device("instance-1").Obj()
				slice.Spec.Devices[0].NodeAllocatableResources = map[v1.ResourceName]resourceapi.NodeAllocatableResource{
					v1.ResourceCPU: {Mapping: &resourceapi.NodeAllocatableMapping{DeviceMultiplier: new(apiresource.MustParse("1"))}},
				}
				// Other pod already on this node using the same claim in the same namespace!
				otherPod := st.MakePod().Name("other-pod").Namespace("default").
					Node(nodeName).
					PodResourceClaims(v1.PodResourceClaim{
						Name:              "my-claim-ref",
						ResourceClaimName: new(claimName),
					}).
					Obj()
				return []apiruntime.Object{slice, podWithClaimReferenceInContainer, otherPod}
			}(),
			want: want{
				filter: perNodeResult{
					workerNode.Name: {status: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, fmt.Sprintf("node allocatable resource claim %s has a mapped device and cannot be shared across pods", claimName))},
				},
				postfilter: result{
					status: fwk.NewStatus(fwk.Unschedulable),
				},
			},
		},
		"node-allocatable-mapping-and-overhead-sharing-rejected": {
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRANodeAllocatableResources: true},
			nodes:            []*v1.Node{workerNode},
			pod:              podWithClaimReferenceInContainer,
			claims: func() []*resourceapi.ResourceClaim {
				claim := allocatedClaim.DeepCopy()
				claim.Status.ReservedFor = []resourceapi.ResourceClaimConsumerReference{
					{
						UID: "other-pod-uid",
					},
				}
				return []*resourceapi.ResourceClaim{claim}
			}(),
			classes: []*resourceapi.DeviceClass{deviceClass},
			existingPods: []*v1.Pod{
				st.MakePod().Name("other-pod").Namespace("default").
					Node(nodeName).
					PodResourceClaims(v1.PodResourceClaim{
						Name:              "my-claim-ref",
						ResourceClaimName: new(claimName),
					}).
					Obj(),
			},
			objs: func() []apiruntime.Object {
				slice := st.MakeResourceSlice(nodeName, driver).Device("instance-1").Obj()
				slice.Spec.Devices[0].NodeAllocatableResources = map[v1.ResourceName]resourceapi.NodeAllocatableResource{
					v1.ResourceCPU: {
						Mapping:  &resourceapi.NodeAllocatableMapping{DeviceMultiplier: new(apiresource.MustParse("1"))},
						Overhead: &resourceapi.NodeAllocatableOverhead{PerPod: apiresource.NewQuantity(100, apiresource.DecimalSI)},
					},
				}
				// Other pod already on this node using the same claim in the same namespace!
				otherPod := st.MakePod().Name("other-pod").Namespace("default").
					Node(nodeName).
					PodResourceClaims(v1.PodResourceClaim{
						Name:              "my-claim-ref",
						ResourceClaimName: new(claimName),
					}).
					Obj()
				return []apiruntime.Object{slice, podWithClaimReferenceInContainer, otherPod}
			}(),
			want: want{
				filter: perNodeResult{
					workerNode.Name: {status: fwk.NewStatus(fwk.UnschedulableAndUnresolvable, fmt.Sprintf("node allocatable resource claim %s has a mapped device and cannot be shared across pods", claimName))},
				},
				postfilter: result{
					status: fwk.NewStatus(fwk.Unschedulable),
				},
			},
		},
		"node-allocatable-overhead-only-sharing-allowed": {
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRANodeAllocatableResources: true},
			nodes:            []*v1.Node{workerNodeWithCapacity},
			pod:              podWithClaimReferenceInContainer,
			patchTestCase: func(tc *testPluginCase) {
				tc.pod = tc.pod.DeepCopy()
				tc.pod.Status.ExtraNodeAllocatableResources = []v1.ExtraNodeAllocatableResource{
					{
						ContainerName: "",
						Requests:      v1.ResourceList{v1.ResourceMemory: apiresource.MustParse("100")},
						Limits:        v1.ResourceList{v1.ResourceMemory: apiresource.MustParse("100")},
					},
					{
						ContainerName: "c1",
						Limits:        v1.ResourceList{v1.ResourceMemory: apiresource.MustParse("100")},
					},
				}
			},
			claims:  []*resourceapi.ResourceClaim{allocatedClaim},
			classes: []*resourceapi.DeviceClass{deviceClass},
			existingPods: []*v1.Pod{
				st.MakePod().Name("other-pod").Namespace("default").
					Node(nodeName).
					PodResourceClaims(v1.PodResourceClaim{
						Name:              "my-claim-ref",
						ResourceClaimName: new(claimName),
					}).
					Obj(),
			},
			objs: func() []apiruntime.Object {
				slice := st.MakeResourceSlice(nodeName, driver).Device("instance-1").Obj()
				slice.Spec.Devices[0].NodeAllocatableResources = map[v1.ResourceName]resourceapi.NodeAllocatableResource{
					v1.ResourceMemory: {Overhead: &resourceapi.NodeAllocatableOverhead{PerPod: apiresource.NewQuantity(100, apiresource.DecimalSI)}},
				}
				// Other pod already on this node using the same claim in the same namespace!
				otherPod := st.MakePod().Name("other-pod").Namespace("default").
					Node(nodeName).
					PodResourceClaims(v1.PodResourceClaim{
						Name:              "my-claim-ref",
						ResourceClaimName: new(claimName),
					}).
					Obj()
				return []apiruntime.Object{slice, podWithClaimReferenceInContainer, otherPod}
			}(),
			want: want{
				filter: perNodeResult{
					workerNodeWithCapacity.Name: {
						status: nil,
						extraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
							{
								ContainerName: "",
								Requests:      v1.ResourceList{v1.ResourceMemory: apiresource.MustParse("100")},
								Limits:        v1.ResourceList{v1.ResourceMemory: apiresource.MustParse("100")},
							},
							{
								ContainerName: "c1",
								Limits:        v1.ResourceList{v1.ResourceMemory: apiresource.MustParse("100")},
							},
						},
					},
				},
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(allocatedClaim, podWithClaimReferenceInContainer)),
					changes: change{
						claim: func(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							if claim.Name == claimName {
								claim = claim.DeepCopy()
								claim.Status.ReservedFor = inUseClaim.Status.ReservedFor
								claim = addAllocationTimestamp(claim)
							}
							return claim
						},
						pod: func(pod *v1.Pod) *v1.Pod {
							if pod.Name == podName {
								p := pod.DeepCopy()
								p.Status.ExtraNodeAllocatableResources = []v1.ExtraNodeAllocatableResource{
									{
										ContainerName: "",
										Requests:      v1.ResourceList{v1.ResourceMemory: apiresource.MustParse("100")},
										Limits:        v1.ResourceList{v1.ResourceMemory: apiresource.MustParse("100")},
									},
									{
										ContainerName: "c1",
										Limits:        v1.ResourceList{v1.ResourceMemory: apiresource.MustParse("100")},
									},
								}
								return p
							}
							return pod
						},
					},
				},
			},
		},
		"node-allocatable-unreferenced-claim-direct-mapped": {
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRANodeAllocatableResources: true},
			nodes:            []*v1.Node{workerNodeWithCapacity},
			pod:              podWithClaimName, // claim not referenced in any container
			patchTestCase: func(tc *testPluginCase) {
				tc.pod = tc.pod.DeepCopy()
				tc.pod.Status.ExtraNodeAllocatableResources = []v1.ExtraNodeAllocatableResource{
					{
						ContainerName: "",
						Requests:      v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1")},
						Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1")},
					},
				}
			},
			claims:  []*resourceapi.ResourceClaim{allocatedClaim},
			classes: []*resourceapi.DeviceClass{deviceClass},
			objs: func() []apiruntime.Object {
				slice := st.MakeResourceSlice(nodeName, driver).Device("instance-1").Obj()
				slice.Spec.Devices[0].NodeAllocatableResources = map[v1.ResourceName]resourceapi.NodeAllocatableResource{
					v1.ResourceCPU: {Mapping: &resourceapi.NodeAllocatableMapping{DeviceMultiplier: new(apiresource.MustParse("1"))}},
				}
				return []apiruntime.Object{slice, podWithClaimName}
			}(),
			want: want{
				filter: perNodeResult{
					workerNodeWithCapacity.Name: {
						status: nil,
						extraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
							{
								ContainerName: "",
								Requests:      v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1")},
								Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1")},
							},
						},
					},
				},
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(allocatedClaim, podWithClaimName)),
					changes: change{
						claim: func(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							if claim.Name == claimName {
								claim = claim.DeepCopy()
								claim.Status.ReservedFor = inUseClaim.Status.ReservedFor
								claim = addAllocationTimestamp(claim)
							}
							return claim
						},
						pod: func(pod *v1.Pod) *v1.Pod {
							if pod.Name == podName {
								p := pod.DeepCopy()
								p.Status.ExtraNodeAllocatableResources = []v1.ExtraNodeAllocatableResource{
									{
										ContainerName: "",
										Requests:      v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1")},
										Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1")},
									},
								}
								return p
							}
							return pod
						},
					},
				},
			},
		},
		"node-allocatable-unreferenced-claim-overhead": {
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRANodeAllocatableResources: true},
			nodes:            []*v1.Node{workerNodeWithCapacity},
			pod:              podWithClaimName, // claim not referenced in any container
			patchTestCase: func(tc *testPluginCase) {
				tc.pod = tc.pod.DeepCopy()
				tc.pod.Status.ExtraNodeAllocatableResources = []v1.ExtraNodeAllocatableResource{
					{
						ContainerName: "",
						Requests:      v1.ResourceList{v1.ResourceMemory: apiresource.MustParse("1Gi")},
						Limits:        v1.ResourceList{v1.ResourceMemory: apiresource.MustParse("1Gi")},
					},
				}
			},
			claims:  []*resourceapi.ResourceClaim{allocatedClaim},
			classes: []*resourceapi.DeviceClass{deviceClass},
			objs: func() []apiruntime.Object {
				slice := st.MakeResourceSlice(nodeName, driver).Device("instance-1").Obj()
				slice.Spec.Devices[0].NodeAllocatableResources = map[v1.ResourceName]resourceapi.NodeAllocatableResource{
					v1.ResourceMemory: {Overhead: &resourceapi.NodeAllocatableOverhead{PerPod: apiresource.NewQuantity(1024*1024*1024, apiresource.BinarySI)}}, // 1Gi
				}
				return []apiruntime.Object{slice, podWithClaimName}
			}(),
			want: want{
				filter: perNodeResult{
					workerNodeWithCapacity.Name: {
						status: nil,
						extraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
							{
								ContainerName: "",
								Requests:      v1.ResourceList{v1.ResourceMemory: apiresource.MustParse("1Gi")},
								Limits:        v1.ResourceList{v1.ResourceMemory: apiresource.MustParse("1Gi")},
							},
						},
					},
				},
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(allocatedClaim, podWithClaimName)),
					changes: change{
						claim: func(claim *resourceapi.ResourceClaim) *resourceapi.ResourceClaim {
							if claim.Name == claimName {
								claim = claim.DeepCopy()
								claim.Status.ReservedFor = inUseClaim.Status.ReservedFor
								claim = addAllocationTimestamp(claim)
							}
							return claim
						},
						pod: func(pod *v1.Pod) *v1.Pod {
							if pod.Name == podName {
								p := pod.DeepCopy()
								p.Status.ExtraNodeAllocatableResources = []v1.ExtraNodeAllocatableResource{
									{
										ContainerName: "",
										Requests:      v1.ResourceList{v1.ResourceMemory: apiresource.MustParse("1Gi")},
										Limits:        v1.ResourceList{v1.ResourceMemory: apiresource.MustParse("1Gi")},
									},
								}
								return p
							}
							return pod
						},
					},
				},
			},
		},
		"node-allocatable-extended-resource": {
			featureOverrides: featuregatetesting.FeatureOverrides{features.DRANodeAllocatableResources: true},
			nodes:            []*v1.Node{workerNodeWithCapacity},
			pod:              podWithExtendedResourceName,
			patchTestCase: func(tc *testPluginCase) {
				tc.pod = tc.pod.DeepCopy()
				tc.pod.Status.ExtraNodeAllocatableResources = []v1.ExtraNodeAllocatableResource{
					{
						ContainerName: "",
						Requests:      v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1")},
						Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1")},
					},
					{
						ContainerName: tc.pod.Spec.Containers[0].Name,
						Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1")},
					},
				}
				var podStatusPatches int
				tc.reactors = []cgotesting.Reactor{
					&cgotesting.SimpleReactor{
						Verb:     "patch",
						Resource: "pods",
						Reaction: func(action cgotesting.Action) (handled bool, ret apiruntime.Object, err error) {
							if action.GetSubresource() == "status" {
								podStatusPatches++
								if podStatusPatches > 1 {
									return true, nil, fmt.Errorf("expected a single pod status patch, got %d", podStatusPatches)
								}
							}
							return false, nil, nil
						},
					},
				}
			},
			classes: []*resourceapi.DeviceClass{deviceClassWithExtendResourceName},
			objs: func() []apiruntime.Object {
				slice := st.MakeResourceSlice(nodeName, driver).Device("instance-1").Obj()
				slice.Spec.Devices[0].NodeAllocatableResources = map[v1.ResourceName]resourceapi.NodeAllocatableResource{
					v1.ResourceCPU: {Mapping: &resourceapi.NodeAllocatableMapping{DeviceMultiplier: new(apiresource.MustParse("1"))}},
				}
				return []apiruntime.Object{slice, podWithExtendedResourceName}
			}(),
			want: want{
				filter: perNodeResult{
					workerNodeWithCapacity.Name: {
						status: nil,
						extraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
							{
								ContainerName: "",
								Requests:      v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1")},
								Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1")},
							},
							{
								ContainerName: podWithExtendedResourceName.Spec.Containers[0].Name,
								Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1")},
							},
						},
					},
				},
				reserve: result{
					inFlightClaims: []metav1.Object{extendedResourceClaimNoName},
				},
				prebind: result{
					assumedClaim: addAllocationTimestamp(reserve(extendedResourceClaim, podWithExtendedResourceName)),
					added:        []metav1.Object{addAllocationTimestamp(reserve(extendedResourceClaim, podWithExtendedResourceName))},
					changes: change{
						pod: func(pod *v1.Pod) *v1.Pod {
							if pod.Name == podName {
								p := pod.DeepCopy()
								p.Status.ExtraNodeAllocatableResources = []v1.ExtraNodeAllocatableResource{
									{
										ContainerName: "",
										Requests:      v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1")},
										Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1")},
									},
									{
										ContainerName: p.Spec.Containers[0].Name,
										Limits:        v1.ResourceList{v1.ResourceCPU: apiresource.MustParse("1")},
									},
								}
								p.Status.ExtendedResourceClaimStatus = &v1.PodExtendedResourceClaimStatus{
									RequestMappings: []v1.ContainerExtendedResourceRequest{
										{ContainerName: p.Spec.Containers[0].Name, ResourceName: extendedResourceName, RequestName: "container-0-request-0"},
									},
									ResourceClaimName: extendedResourceClaim.Name,
								}
								return p
							}
							return pod
						},
					},
				},
			},
		},
	}
	for name, tc := range testcases {
		if len(tc.skipOnWindows) > 0 && goruntime.GOOS == "windows" {
			tCtx.Skipf("Skipping '%s' test case on Windows, reason: %s", name, tc.skipOnWindows)
		}
		tCtx.Run(name, func(tCtx ktesting.TContext) {
			if tc.patchTestCase != nil {
				tc.patchTestCase(&tc)
			}

			nodes := tc.nodes
			if nodes == nil {
				nodes = []*v1.Node{workerNode}
			}
			if preemption && tc.emulatedVersion != "" {
				// DRAPreemption was introduced in 1.38 and cannot be enabled at older emulated versions.
				tCtx.Skipf("DRAPreemption needs version 1.38, the test case emulates %s", tc.emulatedVersion)
			}
			if tc.emulatedVersion != "" {
				featuregatetesting.SetFeatureGateEmulationVersionDuringTest(tCtx, utilfeature.DefaultFeatureGate, version.MustParse(tc.emulatedVersion))
			}
			featuregatetesting.SetFeatureGatesDuringTest(tCtx, utilfeature.DefaultFeatureGate, tc.featureOverrides)
			if preemption {
				featuregatetesting.SetFeatureGateDuringTest(tCtx, utilfeature.DefaultFeatureGate, features.DRAPreemption, true)
			}
			feats := feature.NewSchedulerFeaturesFromGates(utilfeature.DefaultFeatureGate)
			testCtx := setup(tCtx, tc.args, nodes, tc.claims, tc.classes, tc.podGroups, tc.objs, feats, tc.failPatch, tc.reactors)
			for _, pod := range tc.existingPods {
				for _, nodeInfo := range testCtx.nodeInfos {
					if nodeInfo.Node().Name == pod.Spec.NodeName {
						if concreteNodeInfo, ok := nodeInfo.(*framework.NodeInfo); ok {
							concreteNodeInfo.AddPod(pod)
						} else {
							tCtx.Fatalf("nodeInfo is not concrete *framework.NodeInfo: %T", nodeInfo)
						}
					}
				}
			}
			for _, claim := range tc.inFlightClaims {
				tCtx.ExpectNoError(testCtx.draManager.ResourceClaims().SignalClaimPendingAllocation(claim.UID, claim))
			}

			initialObjects := testCtx.listAll(tCtx)
			var registry compbasemetrics.KubeRegistry
			if tc.metrics != nil {
				registry = setupMetrics(feats)
			}

			status := testCtx.p.PreEnqueue(tCtx, tc.pod)
			tCtx.Run("PreEnqueue", func(tCtx ktesting.TContext) {
				testCtx.verify(tCtx, tc.want.preenqueue, initialObjects, tc.pod, nil, status)
			})
			if !status.IsSuccess() {
				return
			}

			nodeInfo := framework.NewNodeInfo()
			result, status := testCtx.p.PreFilter(tCtx, testCtx.state, tc.pod, []fwk.NodeInfo{nodeInfo})
			tCtx.Run("prefilter", func(tCtx ktesting.TContext) {
				assert.Equal(tCtx, tc.want.preFilterResult, result)
				testCtx.verify(tCtx, tc.want.prefilter, initialObjects, tc.pod, result, status)
			})
			unschedulable := status.IsRejected()

			var potentialNodes []fwk.NodeInfo

			initialObjects = testCtx.listAll(tCtx)
			testCtx.updateAPIServer(tCtx, initialObjects, tc.prepare.filter)
			for nodeName, entries := range tc.otherPluginNodeAllocatableEntries {
				framework.GetExtraNodeAllocatableResourcesState(testCtx.state).Set(nodeName, "OtherPlugin", entries)
			}
			if !unschedulable {
				for _, nodeInfo := range testCtx.nodeInfos {
					var status *fwk.Status
					tCtx.Run(fmt.Sprintf("filter/%s", nodeInfo.Node().Name), func(tCtx ktesting.TContext) {
						initialObjects = testCtx.listAll(tCtx)
						ctx := context.Context(tCtx)
						if tc.cancelFilter {
							c, cancel := context.WithCancelCause(ctx)
							ctx = c
							cancel(errors.New("test canceling Filter"))
						}
						status = testCtx.p.Filter(ctx, testCtx.state, tc.pod, nodeInfo)
						nodeName := nodeInfo.Node().Name
						nodeResult := tc.want.filter.forNode(nodeName)
						testCtx.verify(tCtx, nodeResult, initialObjects, tc.pod, nil, status)
						var gotResources []v1.ExtraNodeAllocatableResource
						if state := framework.GetExtraNodeAllocatableResourcesState(testCtx.state); state != nil {
							gotResources = state.Get(nodeName)
						}
						if diff := cmp.Diff(nodeResult.extraNodeAllocatableResources, gotResources, cmpopts.EquateEmpty()); diff != "" {
							tCtx.Errorf("ExtraNodeAllocatableResourcesState for node %s mismatch (-want +got):\n%s", nodeName, diff)
						}
					})
					if status.Code() == fwk.Success {
						potentialNodes = append(potentialNodes, nodeInfo)
					}
					if status.Code() == fwk.Error {
						// An error aborts scheduling.
						return
					}
				}
				if len(potentialNodes) == 0 {
					unschedulable = true
				}
			}

			var scores fwk.NodeScoreList
			if !unschedulable && len(potentialNodes) > 1 {
				initialObjects = testCtx.listAll(tCtx)
				initialObjects = testCtx.updateAPIServer(tCtx, initialObjects, tc.prepare.prescore)

				for _, potentialNode := range potentialNodes {
					initialObjects = testCtx.listAll(tCtx)
					score, status := testCtx.p.Score(tCtx, testCtx.state, tc.pod, potentialNode)
					nodeName := potentialNode.Node().Name
					tCtx.Run(fmt.Sprintf("score/%s", nodeName), func(tCtx ktesting.TContext) {
						assert.Equal(tCtx, tc.want.scoreResult.forNode(nodeName), score)
						testCtx.verify(tCtx, tc.want.score.forNode(nodeName), initialObjects, tc.pod, nil, status)
					})
					scores = append(scores, fwk.NodeScore{Name: nodeName, Score: score})
				}

				initialObjects = testCtx.listAll(tCtx)
				status := testCtx.p.NormalizeScore(tCtx, testCtx.state, tc.pod, scores)
				tCtx.Run("normalizeScore", func(tCtx ktesting.TContext) {
					assert.Equal(tCtx, tc.want.normalizeScoreResult, scores)
					testCtx.verify(tCtx, tc.want.normalizeScore, initialObjects, tc.pod, nil, status)
				})
			}

			var selectedNodeName string
			if !unschedulable && len(potentialNodes) > 0 {
				if len(scores) > 0 {
					nodeScore := scores[0]
					for _, score := range scores {
						if score.Score > nodeScore.Score {
							nodeScore = score
						}
					}
					selectedNodeName = nodeScore.Name
				} else {
					selectedNodeName = potentialNodes[0].Node().Name
				}

				initialObjects = testCtx.listAll(tCtx)
				initialObjects = testCtx.updateAPIServer(tCtx, initialObjects, tc.prepare.reserve)
				status := testCtx.p.Reserve(tCtx, testCtx.state, tc.pod, selectedNodeName)
				tCtx.Run("reserve", func(tCtx ktesting.TContext) {
					testCtx.verify(tCtx, tc.want.reserve, initialObjects, tc.pod, nil, status)
				})
				if status.Code() != fwk.Success {
					unschedulable = true
				}
			}

			if selectedNodeName != "" {
				if unschedulable {
					initialObjects = testCtx.listAll(tCtx)
					initialObjects = testCtx.updateAPIServer(tCtx, initialObjects, tc.prepare.unreserve)
					testCtx.p.Unreserve(tCtx, testCtx.state, tc.pod, selectedNodeName)
					tCtx.Run("unreserve", func(tCtx ktesting.TContext) {
						testCtx.verify(tCtx, tc.want.unreserve, initialObjects, tc.pod, nil, status)
					})
				} else {
					// PodGroup cycle state is cleared before asynchronous binding.
					testCtx.state.(*framework.CycleState).SetPodGroupCycleState(nil)

					if tc.want.unreserveBeforePreBind != nil {
						initialObjects = testCtx.listAll(tCtx)
						testCtx.p.Unreserve(tCtx, testCtx.state, tc.pod, selectedNodeName)
						tCtx.Run("unreserveBeforePreBind", func(tCtx ktesting.TContext) {
							testCtx.verify(tCtx, *tc.want.unreserveBeforePreBind, initialObjects, tc.pod, nil, status)
						})
						return
					}

					initialObjects = testCtx.listAll(tCtx)
					initialObjects = testCtx.updateAPIServer(tCtx, initialObjects, tc.prepare.prebind)
					preBindPreFlightResult, preBindPreFlightStatus := testCtx.p.PreBindPreFlight(tCtx, testCtx.state, tc.pod, selectedNodeName)
					tCtx.Run("preBindPreFlightStatus", func(tContext ktesting.TContext) {
						assert.Equal(tCtx, tc.want.preBindPreFlightStatus, preBindPreFlightStatus)
					})
					tCtx.Run("preBindPreFlightResult", func(tContext ktesting.TContext) {
						assert.Equal(tCtx, &fwk.PreBindPreFlightResult{AllowParallel: true}, preBindPreFlightResult)
					})
					preBindStatus := testCtx.p.PreBind(tCtx, testCtx.state, tc.pod, selectedNodeName)
					tCtx.Run("prebind", func(tCtx ktesting.TContext) {
						testCtx.verify(tCtx, tc.want.prebind, initialObjects, tc.pod, nil, preBindStatus)
					})
					wantUnreserve := tc.want.unreserveAfterBindFailure
					if preemption && tc.want.unreserveAfterBindFailureWithPreemption != nil {
						wantUnreserve = tc.want.unreserveAfterBindFailureWithPreemption
					}
					if wantUnreserve != nil {
						initialObjects = testCtx.listAll(tCtx)
						testCtx.p.Unreserve(tCtx, testCtx.state, tc.pod, selectedNodeName)
						tCtx.Run("unreserverAfterBindFailure", func(tCtx ktesting.TContext) {
							testCtx.verify(tCtx, *wantUnreserve, initialObjects, tc.pod, nil, status)
						})
					} else if status.IsSuccess() {
						initialObjects = testCtx.listAll(tCtx)
						initialObjects = testCtx.updateAPIServer(tCtx, initialObjects, tc.prepare.postbind)
					}
				}
			} else if len(potentialNodes) == 0 {
				initialObjects = testCtx.listAll(tCtx)
				initialObjects = testCtx.updateAPIServer(tCtx, initialObjects, tc.prepare.postfilter)
				if len(tc.podGroups) > 0 {
					pgInfo := &framework.PodGroupInfo{
						GenericPodGroup: fwk.NewGenericPodGroup(tc.podGroups[0]),
						UnscheduledPods: []*v1.Pod{tc.pod},
					}
					mockSchedulingFunc := func(ctx context.Context, _ fwk.PodGroupCycleState) (*fwk.PodGroupAssignments, *fwk.Status) {
						return nil, fwk.NewStatus(fwk.Unschedulable)
					}
					podGroupCycleState := testCtx.state.GetPodGroupCycleState()
					result, status := testCtx.p.PodGroupPostFilter(tCtx, podGroupCycleState, pgInfo, mockSchedulingFunc)
					tCtx.Run("postfilter", func(tCtx ktesting.TContext) {
						assert.Equal(tCtx, tc.want.podGroupPostFilterResult, result)
						testCtx.verify(tCtx, tc.want.postfilter, initialObjects, tc.pod, nil, status)
					})
				} else {
					result, status := testCtx.p.PostFilter(tCtx, testCtx.state, tc.pod, nil /* filteredNodeStatusMap not used by plugin */)
					wantPostFilter := tc.want.postfilter
					if preemption && wantPostFilter.status != nil && wantPostFilter.status.Code() == fwk.Unschedulable && len(wantPostFilter.status.Reasons()) > 0 {
						// Under DRAPreemption, PostFilter returns UnschedulableAndUnresolvable
						// after deallocating or deleting a claim to skip preemption for the cycle.
						wantPostFilter.status = fwk.NewStatus(fwk.UnschedulableAndUnresolvable, wantPostFilter.status.Reasons()...)
					}
					tCtx.Run("postfilter", func(tCtx ktesting.TContext) {
						assert.Equal(tCtx, tc.want.postFilterResult, result)
						testCtx.verify(tCtx, wantPostFilter, initialObjects, tc.pod, nil, status)
					})
				}
			}
			if tc.metrics != nil {
				tc.metrics(tCtx, registry)
			}
		})
	}
}

func setupMetrics(features feature.Features) compbasemetrics.KubeRegistry {
	// Since feature gate is not set globally, we can't use metrics.Register().
	// We use a new registry instead of using global registry.
	testRegistry := compbasemetrics.NewKubeRegistry()
	if features.EnableDRAExtendedResource {
		testRegistry.MustRegister(metrics.ResourceClaimCreatesTotal)
		metrics.ResourceClaimCreatesTotal.Reset()
	}
	// DRA DeviceBindingConditions metrics.
	if features.EnableDRADeviceBindingConditions {
		testRegistry.MustRegister(metrics.DRABindingConditionsAllocationsTotal)
		testRegistry.MustRegister(metrics.DRABindingConditionsPreBindDuration)

		metrics.DRABindingConditionsAllocationsTotal.Reset()
		metrics.DRABindingConditionsPreBindDuration.Reset()
	}
	return testRegistry
}

type testContext struct {
	client          *fake.Clientset
	informerFactory informers.SharedInformerFactory
	draManager      *DefaultDRAManager
	podGroupManager internalcache.Cache
	p               *DynamicResources
	nodeInfos       []fwk.NodeInfo
	state           fwk.CycleState
}

func (tc *testContext) verify(tCtx ktesting.TContext, expected result, initialObjects []metav1.Object, testPod *v1.Pod, result interface{}, status *fwk.Status) {
	tCtx.Helper()
	if expected.status == nil {
		assert.Nil(tCtx, status, status.AsError())
	} else if actualErr := status.AsError(); actualErr != nil {
		// Compare only the error strings and the code.
		assert.ErrorContains(tCtx, actualErr, expected.status.AsError().Error())
		assert.Equal(tCtx, expected.status.Code().String(), status.Code().String(), "status code")
	} else {
		assert.Equal(tCtx, expected.status, status)
	}
	objects := tc.listAll(tCtx)
	wantObjects := update(initialObjects, expected.changes)
	wantObjects = append(wantObjects, expected.added...)
	for _, remove := range expected.removed {
		for i, obj := range wantObjects {
			// This is a bit relaxed (no GVR comparison, no UID
			// comparison) to simplify writing the test cases.
			if obj.GetName() == remove.GetName() && obj.GetNamespace() == remove.GetNamespace() {
				wantObjects = append(wantObjects[0:i], wantObjects[i+1:]...)
				break
			}
		}
	}
	sortObjects(wantObjects)
	if wantObjects == nil {
		wantObjects = []metav1.Object{}
	}
	if objects == nil {
		objects = []metav1.Object{}
	}

	// Separate objects by type for easier comparison
	var wantClaims, actualClaims []metav1.Object
	var wantPods, actualPods []metav1.Object

	for _, obj := range wantObjects {
		switch obj.(type) {
		case *resourceapi.ResourceClaim:
			wantClaims = append(wantClaims, obj)
		case *v1.Pod:
			wantPods = append(wantPods, obj)
		}
	}

	for _, obj := range objects {
		switch obj.(type) {
		case *resourceapi.ResourceClaim:
			actualClaims = append(actualClaims, obj)
		case *v1.Pod:
			actualPods = append(actualPods, obj)
		}
	}

	if diff := cmp.Diff(wantPods, actualPods); diff != "" {
		tCtx.Errorf("Stored objects are different (- expected, + actual):\n%s", diff)
	}

	// Sometimes assert strips the diff too much, let's do it ourselves...
	ignoreFieldsInResourceClaims := []cmp.Option{
		cmpopts.IgnoreFields(metav1.ObjectMeta{}, "UID", "ResourceVersion"),
		cmp.Transformer("AllocationTimestamp", func(result resourceapi.AllocationResult) resourceapi.AllocationResult {
			// Replace all allocation timestamps with the empty timestamp before comparison
			// because the actual value is unpredictable (not running in a synctest bubble).
			if result.AllocationTimestamp != nil {
				result.AllocationTimestamp = new(metav1.Time)
			}
			return result
		}),
		// It does not matter which specific device is allocated for the testing purpose.
		cmpopts.IgnoreFields(resourceapi.DeviceRequestAllocationResult{}, "Device"),
		// ShareID is dynamically generated by the allocator for shared devices, so it cannot set in expected results.
		cmpopts.IgnoreFields(resourceapi.DeviceRequestAllocationResult{}, "ShareID"),
	}
	if diff := cmp.Diff(wantClaims, actualClaims, ignoreFieldsInResourceClaims...); diff != "" {
		tCtx.Errorf("Stored objects are different (- expected, + actual):\n%s", diff)
	}

	if expected.changes.pod != nil && testPod != nil {
		wantPod := expected.changes.pod(testPod.DeepCopy())
		actualPod, err := tc.client.CoreV1().Pods(testPod.Namespace).Get(tCtx, testPod.Name, metav1.GetOptions{})
		if err != nil {
			tCtx.Fatalf("Failed to get pod %s/%s: %v", testPod.Namespace, testPod.Name, err)
		}
		ignorePodFields := []cmp.Option{
			cmpopts.IgnoreFields(metav1.ObjectMeta{}, "ResourceVersion", "UID", "CreationTimestamp", "ManagedFields"),
			cmpopts.EquateEmpty(),
		}
		if diff := cmp.Diff(wantPod, actualPod, ignorePodFields...); diff != "" {
			tCtx.Errorf("Stored Pod %s/%s is different (- expected, + actual):\n%s", testPod.Namespace, testPod.Name, diff)
		}
	}

	var expectAssumedClaims []metav1.Object
	if expected.assumedClaim != nil {
		expectAssumedClaims = append(expectAssumedClaims, expected.assumedClaim)
	}
	// actualAssumedClaims are claims in assumed cache with different latest and api object
	// sameAssumedClaims are claims in assumed cache with same latest and api object
	actualAssumedClaims, sameAssumedClaims := tc.listAssumedClaims()

	// error when expecting no claims in assumed cache with different latest and api object
	if len(expectAssumedClaims) == 0 && len(actualAssumedClaims) != 0 {
		// In case we delete the claim API object,  wait for assumed cache to sync with informer,
		// then assumed cache should be empty.
		err := wait.PollUntilContextTimeout(tCtx, 200*time.Millisecond, time.Minute, true,
			func(ctx context.Context) (bool, error) {
				actualAssumedClaims, sameAssumedClaims = tc.listAssumedClaims()
				return len(actualAssumedClaims) == 0, nil
			})
		if err != nil || len(actualAssumedClaims) != 0 {
			tCtx.Errorf("Assumed claims are different, err=%v, expected: nil, actual:\n%v", err, actualAssumedClaims)
		}
	}
	if len(expectAssumedClaims) > 0 {
		// it is not an error as long as the expected claim is present in the assumed cache, no
		// matter its latest and api object are different or not.
		for _, expected := range expectAssumedClaims {
			seen := false
			for _, actual := range actualAssumedClaims {
				if cmp.Equal(expected, actual, ignoreFieldsInResourceClaims...) {
					seen = true
				}
			}
			for _, same := range sameAssumedClaims {
				if cmp.Equal(expected, same, ignoreFieldsInResourceClaims...) {
					seen = true
				}
			}
			if !seen {
				tCtx.Errorf("Assumed claims are different, expected: %v not found", expected)
			}
		}
	}

	actualInFlightClaims := tc.listInFlightClaims()
	if diff := cmp.Diff(expected.inFlightClaims, actualInFlightClaims, ignoreFieldsInResourceClaims...); diff != "" {
		tCtx.Errorf("In-flight claims are different (- expected, + actual):\n%s", diff)
	}
}

func (tc *testContext) listAll(tCtx ktesting.TContext) (objects []metav1.Object) {
	tCtx.Helper()
	claims, err := tc.client.ResourceV1().ResourceClaims("").List(tCtx, metav1.ListOptions{})
	tCtx.ExpectNoError(err, "list claims")
	for _, claim := range claims.Items {
		objects = append(objects, &claim)
	}
	sortObjects(objects)
	return
}

func (tc *testContext) listAssumedClaims() ([]metav1.Object, []metav1.Object) {
	var assumedClaims []metav1.Object
	var sameClaims []metav1.Object
	for _, obj := range tc.draManager.resourceClaimTracker.cache.List(nil) {
		claim := obj.(*resourceapi.ResourceClaim)
		obj, _ := tc.draManager.resourceClaimTracker.cache.Get(claim.Namespace + "/" + claim.Name)
		apiObj, _ := tc.draManager.resourceClaimTracker.cache.GetAPIObj(claim.Namespace + "/" + claim.Name)
		if obj != apiObj {
			assumedClaims = append(assumedClaims, claim)
		} else {
			sameClaims = append(sameClaims, claim)
		}
	}
	sortObjects(assumedClaims)
	sortObjects(sameClaims)
	return assumedClaims, sameClaims
}

func (tc *testContext) listInFlightClaims() []metav1.Object {
	var inFlightClaims []metav1.Object
	for _, inFlight := range tc.draManager.resourceClaimTracker.allInFlightAllocationsRLocked() {
		inFlightClaims = append(inFlightClaims, inFlight.claim)
	}
	sortObjects(inFlightClaims)
	return inFlightClaims
}

// assumeAheadOfInformer puts the assume cache into the state which it has when
// PreBind assumed assumedClaim before the informer delivered that version: the
// assume cache then drops the informer event because its ResourceVersion is not
// newer, so informerClaim remains the informer copy. Which one comes first
// depends on timing, so tests which need this state must force it.
//
// A claim created now acts as a barrier: once it shows up in the assume cache,
// all earlier informer events have been processed and none of them can replace
// the informer copy afterwards.
func (tc *testContext) assumeAheadOfInformer(tCtx ktesting.TContext, informerClaim, assumedClaim *resourceapi.ResourceClaim) {
	tCtx.Helper()
	barrier, err := tc.client.ResourceV1().ResourceClaims(informerClaim.Namespace).Create(tCtx, st.MakeResourceClaim().GenerateName("barrier-").Namespace(informerClaim.Namespace).Obj(), metav1.CreateOptions{})
	tCtx.ExpectNoError(err, "create barrier claim")
	err = wait.PollUntilContextTimeout(tCtx, 10*time.Millisecond, time.Minute, true, func(context.Context) (bool, error) {
		_, err := tc.draManager.ResourceClaims().Get(barrier.Namespace, barrier.Name)
		return err == nil, nil
	})
	tCtx.ExpectNoError(err, "wait for barrier claim in assume cache")
	claimsCache := tc.draManager.resourceClaimTracker.cache
	assumecache.DeleteTestObject(claimsCache, assumedClaim)
	assumecache.AddTestObject(claimsCache, informerClaim)
	tCtx.ExpectNoError(claimsCache.Assume(assumedClaim), "assume claim")
}

// updateAPIServer modifies objects and stores any changed object in the API server.
func (tc *testContext) updateAPIServer(tCtx ktesting.TContext, objects []metav1.Object, updates change) []metav1.Object {
	modified := update(objects, updates)
	for i := range modified {
		obj := modified[i]
		if diff := cmp.Diff(objects[i], obj); diff != "" {
			tCtx.Logf("Updating %T %q, diff (-old, +new):\n%s", obj, obj.GetName(), diff)
			switch obj := obj.(type) {
			case *resourceapi.ResourceClaim:
				obj, err := tc.client.ResourceV1().ResourceClaims(obj.Namespace).Update(tCtx, obj, metav1.UpdateOptions{})
				tCtx.ExpectNoError(err, "prepare update")
				modified[i] = obj
			case *v1.Pod:
				obj, err := tc.client.CoreV1().Pods(obj.Namespace).Update(tCtx, obj, metav1.UpdateOptions{})
				tCtx.ExpectNoError(err, "prepare update")
				modified[i] = obj
			default:
				tCtx.Fatalf("unsupported object type %T", obj)
			}
		}
	}
	return modified
}

func sortObjects(objects []metav1.Object) {
	sort.Slice(objects, func(i, j int) bool {
		if objects[i].GetNamespace() < objects[j].GetNamespace() {
			return true
		}
		return objects[i].GetName() < objects[j].GetName()
	})
}

// update walks through all existing objects, finds the corresponding update
// function based on name and kind, and replaces those objects that have an
// update function. The rest is left unchanged.
func update(objects []metav1.Object, updates change) []metav1.Object {
	var updated []metav1.Object

	for _, obj := range objects {
		switch in := obj.(type) {
		case *resourceapi.ResourceClaim:
			if updates.claim != nil {
				obj = updates.claim(in)
			}
		case *v1.Pod:
			if updates.pod != nil {
				obj = updates.pod(in)
			}
		}
		updated = append(updated, obj)
	}

	return updated
}

// draTestEnv holds the client, informer factory, and DefaultDRAManager shared
// across test setups that build their own Framework (such as DefaultPreemption
// tests) without constructing a throwaway Framework and plugin instance.
type draTestEnv struct {
	client          *fake.Clientset
	informerFactory informers.SharedInformerFactory
	draManager      *DefaultDRAManager
	doneCheckers    []cache.DoneChecker
}

func setupDRAManager(tCtx ktesting.TContext, claims []*resourceapi.ResourceClaim, classes []*resourceapi.DeviceClass, podGroups []*schedulingapi.PodGroup, objs []apiruntime.Object, features feature.Features, failPatch bool, apiReactors []cgotesting.Reactor) *draTestEnv {
	tCtx.Helper()

	env := &draTestEnv{}
	env.client = fake.NewSimpleClientset(objs...)
	reactor := createReactor(env.client.Tracker(), failPatch)
	env.client.PrependReactor("*", "*", reactor)
	// Prepends reactors to the client.
	env.client.ReactionChain = append(apiReactors, env.client.ReactionChain...)

	env.informerFactory = informers.NewSharedInformerFactory(env.client, 0)
	sliceInformer := draapi.NewInformerForResourceSlice(env.informerFactory)

	resourceSliceTrackerOpts := resourceslicetracker.Options{
		EnableDeviceTaintRules: true,
		SliceLister:            draapi.NewResourceSliceLister(sliceInformer.GetIndexer()),
		SliceInformer:          sliceInformer,
		TaintInformer:          env.informerFactory.Resource().V1().DeviceTaintRules(),
		KubeClient:             env.client,
	}
	resourceSliceTracker, err := resourceslicetracker.StartTracker(tCtx, resourceSliceTrackerOpts)
	require.NoError(tCtx, err, "couldn't start resource slice tracker")
	env.doneCheckers = append(env.doneCheckers, resourceSliceTracker.HasSyncedChecker())

	claimsCache := assumecache.NewAssumeCache(tCtx.Logger(), env.informerFactory.Resource().V1().ResourceClaims().Informer(), "resource claim", "", nil)
	// NewAssumeCache calls the informer's AddEventHandler method to register
	// a handler in order to stay in sync with the informer's store, but
	// NewAssumeCache does not return the ResourceEventHandlerRegistration.
	// We call AddEventHandler of the assume cache, passing it a noop
	// ResourceEventHandler in order to get access to the
	// ResourceEventHandlerRegistration returned by the informer.
	//
	// This is not the registered handler that is used by the DRA
	// manager, but it is close enough because the assume cache
	// uses a single boolean for "is synced" for all handlers.
	env.doneCheckers = append(env.doneCheckers, claimsCache.AddEventHandler(cache.ResourceEventHandlerFuncs{}).HasSyncedChecker())

	env.draManager = NewDRAManager(tCtx, claimsCache, resourceSliceTracker, env.informerFactory)
	if features.EnableDRAExtendedResource {
		logger := tCtx.Logger()
		handlerOptions := cache.HandlerOptions{Logger: &logger}
		extCache := env.draManager.DeviceClassResolver().(*extendedresourcecache.ExtendedResourceCache)
		deviceClassHandlerRegistration, err := env.informerFactory.Resource().V1().DeviceClasses().Informer().AddEventHandlerWithOptions(extCache, handlerOptions)
		require.NoError(tCtx, err, "failed to add device class informer event handler")
		env.doneCheckers = append(env.doneCheckers, deviceClassHandlerRegistration.HasSyncedChecker())
	}

	// The tests use the API to create the objects because then reactors
	// get triggered.
	for _, claim := range claims {
		_, err := env.client.ResourceV1().ResourceClaims(claim.Namespace).Create(tCtx, claim, metav1.CreateOptions{})
		tCtx.ExpectNoError(err, "create resource claim")
	}
	for _, class := range classes {
		_, err := env.client.ResourceV1().DeviceClasses().Create(tCtx, class, metav1.CreateOptions{})
		tCtx.ExpectNoError(err, "create resource class")
	}
	for _, podGroup := range podGroups {
		_, err := env.client.SchedulingV1beta1().PodGroups(podGroup.Namespace).Create(tCtx, podGroup, metav1.CreateOptions{})
		tCtx.ExpectNoError(err, "create pod group")
	}

	return env
}

func (e *draTestEnv) startAndSync(tCtx ktesting.TContext) {
	tCtx.Helper()
	e.informerFactory.StartWithContext(tCtx)
	tCtx.Cleanup(e.informerFactory.Shutdown)

	e.informerFactory.WaitForCacheSyncWithContext(tCtx)
	// The above does not tell us if the registered handlers (e.g. from NewAssumeCache)
	// are synced, we need to wait until the event handlers confirm that they are synced.
	// This ensures that the assume cache is in sync with the informer's
	// store which has been informed by at least one full LIST of the underlying storage.
	cache.WaitFor(tCtx, "event handlers", e.doneCheckers...)
}

func setup(tCtx ktesting.TContext, args *config.DynamicResourcesArgs, nodes []*v1.Node, claims []*resourceapi.ResourceClaim, classes []*resourceapi.DeviceClass, podGroups []*schedulingapi.PodGroup, objs []apiruntime.Object, features feature.Features, failPatch bool, apiReactors []cgotesting.Reactor) (result *testContext) {
	tCtx.Helper()

	env := setupDRAManager(tCtx, claims, classes, podGroups, objs, features, failPatch, apiReactors)
	tc := &testContext{
		client:          env.client,
		informerFactory: env.informerFactory,
		draManager:      env.draManager,
	}

	tc.podGroupManager = internalcache.New(tCtx, nil, true /* genericWorkloadEnabled */, features.EnableCompositePodGroup)
	var compositeGroups []*schedulingapi.CompositePodGroup
	for _, obj := range objs {
		switch obj := obj.(type) {
		case *v1.Pod:
			tc.podGroupManager.AddPodGroupMember(obj)
		case *schedulingapi.CompositePodGroup:
			compositeGroups = append(compositeGroups, obj)
			tc.podGroupManager.AddGenericPodGroup(fwk.NewGenericCompositePodGroup(obj))
		}
	}
	for _, podGroup := range podGroups {
		tc.podGroupManager.AddGenericPodGroup(fwk.NewGenericPodGroup(podGroup))
	}
	snapshot := internalcache.NewTestSnapshotWithPodGroups(nil, nil, podGroups, compositeGroups)

	opts := []runtime.Option{
		runtime.WithClientSet(tc.client),
		runtime.WithInformerFactory(tc.informerFactory),
		runtime.WithEventRecorder(&events.FakeRecorder{}),
		runtime.WithSharedDRAManager(tc.draManager),
		runtime.WithPodGroupManager(tc.podGroupManager),
		runtime.WithSnapshotSharedLister(snapshot),
	}
	fh, err := runtime.NewFramework(tCtx, nil, nil, opts...)
	tCtx.ExpectNoError(err, "create scheduler framework")
	tCtx.Cleanup(func() {
		runtime.WaitForShutdown(fh)
	})

	if args == nil {
		args = getDefaultDynamicResourcesArgs()
	}
	pl, err := New(tCtx, args, fh, features)
	tCtx.ExpectNoError(err, "create plugin")
	tc.p = pl.(*DynamicResources)

	env.startAndSync(tCtx)

	for _, node := range nodes {
		nodeInfo := framework.NewNodeInfo()
		nodeInfo.SetNode(node)
		tc.nodeInfos = append(tc.nodeInfos, nodeInfo)
	}
	state := framework.NewCycleState()
	if len(podGroups) > 0 {
		pgCycleState := framework.NewCycleState()
		state.SetPodGroupCycleState(pgCycleState)
	}
	tc.state = state

	return tc
}

// createReactor implements the logic required for the UID and ResourceVersion
// fields to work when using the fake client. Add it with client.PrependReactor
// to your fake client. ResourceVersion handling is required for conflict
// detection during updates, which is covered by some scenarios.
func createReactor(tracker cgotesting.ObjectTracker, failPatch bool) func(action cgotesting.Action) (handled bool, ret apiruntime.Object, err error) {
	var nameCounter int
	var uidCounter int
	var resourceVersionCounter int
	inUseUIDs := sets.Set[types.UID]{}
	var mutex sync.Mutex

	podGroupGVR := schedulingapi.SchemeGroupVersion.WithResource("podgroups")

	return func(action cgotesting.Action) (handled bool, ret apiruntime.Object, err error) {
		if failPatch {
			if _, ok := action.(cgotesting.PatchAction); ok {
				return true, nil, errors.New("patch error")
			}
		}

		createAction, ok := action.(cgotesting.CreateAction)
		if !ok {
			return false, nil, nil
		}
		obj, ok := createAction.GetObject().(metav1.Object)
		if !ok {
			return false, nil, nil
		}

		mutex.Lock()
		defer mutex.Unlock()
		switch action.GetVerb() {
		case "create":
			// PodGroups are created before Pods and some tests need
			// predetermined UIDs for those PodGroups to match a ResourceClaim's
			// status.reservedFor list.
			if obj.GetUID() != "" && action.GetResource() != podGroupGVR {
				return true, nil, errors.New("UID must not be set on create")
			}
			if obj.GetResourceVersion() != "" {
				return true, nil, errors.New("ResourceVersion must not be set on create")
			}
			if obj.GetUID() == "" {
				obj.SetUID(types.UID(fmt.Sprintf("UID-%d", uidCounter)))
				uidCounter++
			}
			if inUseUIDs.Has(obj.GetUID()) {
				return true, nil, fmt.Errorf("UID %s already in use", obj.GetUID())
			}
			inUseUIDs.Insert(obj.GetUID())
			obj.SetResourceVersion(fmt.Sprintf("%d", resourceVersionCounter))
			resourceVersionCounter++
			if obj.GetName() == "" {
				obj.SetName(obj.GetGenerateName() + fmt.Sprintf("%d", nameCounter))
				nameCounter++
			}
		case "update":
			uid := obj.GetUID()
			resourceVersion := obj.GetResourceVersion()
			if uid == "" {
				return true, nil, errors.New("UID must be set on update")
			}
			if resourceVersion == "" {
				return true, nil, errors.New("ResourceVersion must be set on update")
			}

			oldObj, err := tracker.Get(action.GetResource(), obj.GetNamespace(), obj.GetName())
			if err != nil {
				return true, nil, err
			}
			oldObjMeta, ok := oldObj.(metav1.Object)
			if !ok {
				return true, nil, errors.New("internal error: unexpected old object type")
			}
			if oldObjMeta.GetResourceVersion() != resourceVersion {
				return true, nil, apierrors.NewConflict(action.GetResource().GroupResource(), obj.GetName(), errors.New("ResourceVersion must match the object that gets updated"))
			}

			obj.SetResourceVersion(fmt.Sprintf("%d", resourceVersionCounter))
			resourceVersionCounter++
		}
		return false, nil, nil
	}
}

func TestIsSchedulableAfterClaimChange(t *testing.T) {
	testIsSchedulableAfterClaimChange(ktesting.Init(t))
}
func testIsSchedulableAfterClaimChange(tCtx ktesting.TContext) {
	testcases := map[string]struct {
		pod            *v1.Pod
		claims         []*resourceapi.ResourceClaim
		oldObj, newObj interface{}
		wantHint       fwk.QueueingHint
		wantErr        bool
	}{
		"skip-deletes": {
			pod:      podWithClaimTemplate,
			oldObj:   pendingClaim,
			newObj:   nil,
			wantHint: fwk.QueueSkip,
		},
		"queue-on-delete-with-allocation": {
			pod:      podWithClaimTemplate,
			oldObj:   allocatedClaim,
			newObj:   nil,
			wantHint: fwk.Queue,
		},
		"queue-on-delete-final-state-unknown": {
			pod: podWithClaimTemplate,
			oldObj: cache.DeletedFinalStateUnknown{
				Key: allocatedClaim.Namespace + "/" + allocatedClaim.Name,
				Obj: allocatedClaim,
			},
			newObj:   nil,
			wantHint: fwk.Queue,
		},
		"queue-on-delete-final-state-unknown-with-object": {
			pod: podWithClaimTemplate,
			oldObj: cache.DeletedFinalStateUnknown{
				Key: allocatedClaim.Namespace + "/" + allocatedClaim.Name,
				Obj: allocatedClaim,
			},
			newObj:   nil,
			wantHint: fwk.Queue,
		},
		"queue-on-delete-final-state-unknown-without-object": {
			pod: podWithClaimTemplate,
			oldObj: cache.DeletedFinalStateUnknown{
				Key: allocatedClaim.Namespace + "/" + allocatedClaim.Name,
				Obj: nil,
			},
			newObj:   nil,
			wantHint: fwk.Queue,
		},
		"backoff-wrong-new-object": {
			pod:     podWithClaimTemplate,
			newObj:  "not-a-claim",
			wantErr: true,
		},
		"skip-wrong-claim": {
			pod: podWithClaimTemplate,
			newObj: func() *resourceapi.ResourceClaim {
				claim := allocatedClaim.DeepCopy()
				claim.OwnerReferences[0].UID += "123"
				return claim
			}(),
			wantHint: fwk.QueueSkip,
		},
		"skip-unrelated-claim": {
			pod:    podWithClaimTemplate,
			claims: []*resourceapi.ResourceClaim{allocatedClaim},
			newObj: func() *resourceapi.ResourceClaim {
				claim := allocatedClaim.DeepCopy()
				claim.Name += "-foo"
				claim.UID += "123"
				return claim
			}(),
			wantHint: fwk.QueueSkip,
		},
		"queue-on-add": {
			pod:      podWithClaimName,
			newObj:   pendingClaim,
			wantHint: fwk.Queue,
		},
		"backoff-wrong-old-object": {
			pod:     podWithClaimName,
			claims:  []*resourceapi.ResourceClaim{pendingClaim},
			oldObj:  "not-a-claim",
			newObj:  pendingClaim,
			wantErr: true,
		},
		"skip-adding-finalizer": {
			pod:    podWithClaimName,
			claims: []*resourceapi.ResourceClaim{pendingClaim},
			oldObj: pendingClaim,
			newObj: func() *resourceapi.ResourceClaim {
				claim := pendingClaim.DeepCopy()
				claim.Finalizers = append(claim.Finalizers, "foo")
				return claim
			}(),
			wantHint: fwk.QueueSkip,
		},
		"queue-on-status-change": {
			pod:    podWithClaimName,
			claims: []*resourceapi.ResourceClaim{pendingClaim},
			oldObj: pendingClaim,
			newObj: func() *resourceapi.ResourceClaim {
				claim := pendingClaim.DeepCopy()
				claim.Status.Allocation = &resourceapi.AllocationResult{}
				return claim
			}(),
			wantHint: fwk.Queue,
		},
		"claim-deallocate": {
			pod:    podWithClaimName,
			claims: []*resourceapi.ResourceClaim{pendingClaim, otherAllocatedClaim},
			oldObj: otherAllocatedClaim,
			newObj: func() *resourceapi.ResourceClaim {
				claim := otherAllocatedClaim.DeepCopy()
				claim.Status.Allocation = nil
				return claim
			}(),
			wantHint: fwk.Queue,
		},
	}

	for name, tc := range testcases {
		tCtx.SyncTest(name, func(tCtx ktesting.TContext) {
			features := feature.Features{
				EnableDRASchedulerFilterTimeout:    true,
				EnableDRADeviceBindingConditions:   true,
				EnableDRAResourceClaimDeviceStatus: true,
			}
			testCtx := setup(tCtx, nil, nil, tc.claims, nil, nil, nil, features, false, nil)
			oldObj := tc.oldObj
			newObj := tc.newObj
			if claim, ok := tc.newObj.(*resourceapi.ResourceClaim); ok {
				// Add or update through the client and wait until the event is processed.
				claimKey := claim.Namespace + "/" + claim.Name
				if tc.oldObj == nil {
					// Some test claims already have it. Clear for create.
					createClaim := claim.DeepCopy()
					createClaim.UID = ""
					storedClaim, err := testCtx.client.ResourceV1().ResourceClaims(createClaim.Namespace).Create(tCtx, createClaim, metav1.CreateOptions{})
					if err != nil {
						tCtx.Fatalf("create claim: expected no error, got: %v", err)
					}
					claim = storedClaim
				} else {
					cachedClaim, err := testCtx.draManager.resourceClaimTracker.cache.Get(claimKey)
					if err != nil {
						tCtx.Fatalf("retrieve old claim: expected no error, got: %v", err)
					}
					updateClaim := claim.DeepCopy()
					// The test claim doesn't have those (generated dynamically), so copy them.
					updateClaim.UID = cachedClaim.(*resourceapi.ResourceClaim).UID
					updateClaim.ResourceVersion = cachedClaim.(*resourceapi.ResourceClaim).ResourceVersion

					storedClaim, err := testCtx.client.ResourceV1().ResourceClaims(updateClaim.Namespace).Update(tCtx, updateClaim, metav1.UpdateOptions{})
					if err != nil {
						tCtx.Fatalf("update claim: expected no error, got: %v", err)
					}
					claim = storedClaim
				}

				// Eventually the assume cache will have it, too.
				tCtx.Wait()
				cachedClaim, err := testCtx.draManager.resourceClaimTracker.cache.Get(claimKey)
				tCtx.ExpectNoError(err, "retrieve claim")
				if cachedClaim.(*resourceapi.ResourceClaim).ResourceVersion != claim.ResourceVersion {
					tCtx.Errorf("cached claim not updated yet")
				}

				// This has the actual UID and ResourceVersion,
				// which is relevant for
				// isSchedulableAfterClaimChange.
				newObj = claim
			}
			gotHint, err := testCtx.p.isSchedulableAfterClaimChange(tCtx.Logger(), tc.pod, oldObj, newObj)
			if tc.wantErr {
				if err == nil {
					tCtx.Fatal("want an error, got none")
				}
				return
			}

			if err != nil {
				tCtx.Fatalf("want no error, got: %v", err)
			}
			if tc.wantHint != gotHint {
				tCtx.Fatalf("want %#v, got %#v", tc.wantHint.String(), gotHint.String())
			}
		})
	}
}

func TestIsSchedulableAfterTargetPodUpdate(t *testing.T) {
	testIsSchedulableAfterTargetPodUpdate(ktesting.Init(t))
}
func testIsSchedulableAfterTargetPodUpdate(tCtx ktesting.TContext) {
	testcases := map[string]struct {
		objs     []apiruntime.Object
		pod      *v1.Pod
		claims   []*resourceapi.ResourceClaim
		obj      interface{}
		wantHint fwk.QueueingHint
		wantErr  bool
	}{
		"backoff-wrong-new-object": {
			pod:     podWithClaimTemplate,
			obj:     "not-a-claim",
			wantErr: true,
		},
		"complete": {
			objs:     []apiruntime.Object{pendingClaim},
			pod:      podWithClaimTemplate,
			obj:      podWithClaimTemplateInStatus,
			wantHint: fwk.Queue,
		},
		"missing-claim": {
			objs:     nil,
			pod:      podWithClaimTemplate,
			obj:      podWithClaimTemplateInStatus,
			wantHint: fwk.QueueSkip,
		},
		"incomplete": {
			objs: []apiruntime.Object{pendingClaim},
			pod:  podWithTwoClaimTemplates,
			obj: func() *v1.Pod {
				pod := podWithTwoClaimTemplates.DeepCopy()
				// Only one of two claims created.
				pod.Status.ResourceClaimStatuses = []v1.PodResourceClaimStatus{{
					Name:              pod.Spec.ResourceClaims[0].Name,
					ResourceClaimName: &claimName,
				}}
				return pod
			}(),
			wantHint: fwk.QueueSkip,
		},
	}

	for name, tc := range testcases {
		tCtx.Run(name, func(tCtx ktesting.TContext) {
			features := feature.Features{
				EnableDRASchedulerFilterTimeout:    true,
				EnableDRADeviceBindingConditions:   true,
				EnableDRAResourceClaimDeviceStatus: true,
			}
			testCtx := setup(tCtx, nil, nil, tc.claims, nil, nil, tc.objs, features, false, nil)
			gotHint, err := testCtx.p.isSchedulableAfterTargetPodUpdate(tCtx.Logger(), tc.pod, nil, tc.obj)
			if tc.wantErr {
				if err == nil {
					tCtx.Fatal("want an error, got none")
				}
				return
			}

			if err != nil {
				tCtx.Fatalf("want no error, got: %v", err)
			}
			if tc.wantHint != gotHint {
				tCtx.Fatalf("want %#v, got %#v", tc.wantHint.String(), gotHint.String())
			}
		})
	}
}

func TestIsSchedulableAfterNodeDeclaredFeaturesChange(t *testing.T) {
	tCtx := ktesting.Init(t)
	nodeWithFeatures := func(features ...string) *v1.Node {
		node := workerNode.DeepCopy()
		node.Status.DeclaredFeatures = features
		return node
	}
	optionalNodeOps := draoptionalnodeoperations.DRAOptionalNodeOperationsFeatureGate

	testcases := map[string]struct {
		oldObj, newObj interface{}
		wantHint       fwk.QueueingHint
		wantErr        bool
	}{
		"wrong-object": {
			oldObj:  nodeWithFeatures(),
			newObj:  "not-a-node",
			wantErr: true,
		},
		"starts-declaring": {
			oldObj:   nodeWithFeatures("OtherFeature"),
			newObj:   nodeWithFeatures(optionalNodeOps, "OtherFeature"),
			wantHint: fwk.Queue,
		},
		"already-declared": {
			oldObj:   nodeWithFeatures(optionalNodeOps),
			newObj:   nodeWithFeatures(optionalNodeOps, "OtherFeature"),
			wantHint: fwk.QueueSkip,
		},
		"stops-declaring": {
			oldObj:   nodeWithFeatures(optionalNodeOps),
			newObj:   nodeWithFeatures(),
			wantHint: fwk.QueueSkip,
		},
		"other-feature": {
			oldObj:   nodeWithFeatures(),
			newObj:   nodeWithFeatures("OtherFeature"),
			wantHint: fwk.QueueSkip,
		},
	}

	for name, tc := range testcases {
		tCtx.Run(name, func(tCtx ktesting.TContext) {
			pl := &DynamicResources{fts: feature.Features{EnableDRAOptionalNodeOperations: true}}
			gotHint, err := pl.isSchedulableAfterNodeDeclaredFeaturesChange(tCtx.Logger(), podWithClaimName, tc.oldObj, tc.newObj)
			if tc.wantErr {
				if err == nil {
					tCtx.Fatal("want an error, got none")
				}
				return
			}
			tCtx.ExpectNoError(err)
			if gotHint != tc.wantHint {
				tCtx.Fatalf("want %s, got %s", tc.wantHint, gotHint)
			}
		})
	}
}

func TestEventsToRegisterOptionalNodeOperations(t *testing.T) {
	for _, enabled := range []bool{true, false} {
		t.Run(fmt.Sprintf("DRAOptionalNodeOperations=%v", enabled), func(t *testing.T) {
			tCtx := ktesting.Init(t)
			pl := &DynamicResources{fts: feature.Features{EnableDRAOptionalNodeOperations: enabled}}
			events, err := pl.EventsToRegister(tCtx)
			tCtx.ExpectNoError(err, "EventsToRegister")
			registered := false
			for _, event := range events {
				if event.Event.Resource == fwk.Node && event.Event.ActionType&fwk.UpdateNodeDeclaredFeature != 0 {
					registered = true
				}
			}
			if registered != enabled {
				tCtx.Errorf("UpdateNodeDeclaredFeature registered = %v, want %v", registered, enabled)
			}
		})
	}
}

// mockDeviceClassResolver is a simple mock implementation of fwk.DeviceClassResolver for testing
type mockDeviceClassResolver struct {
	mapping map[v1.ResourceName]*resourceapi.DeviceClass
}

func (m *mockDeviceClassResolver) GetDeviceClass(resourceName v1.ResourceName) *resourceapi.DeviceClass {
	return m.mapping[resourceName]
}

// TestAllocatorSelection covers the selection of a structured allocation implementation
// based on actual Kubernetes feature gates. This test lives here instead of
// k8s.io/dynamic-resource-allocation/structured because that code has no access
// to feature gate definitions.
func TestAllocatorSelection(t *testing.T) {
	// We want to be sure that each feature as identified by the fields in structured.Features
	// is covered by a dedicated test cases.
	allFeatures := sets.New[string]()
	coveredFeatures := sets.New[string]()
	featureType := reflect.TypeFor[structured.Features]()
	for field := range featureType.Fields() {
		allFeatures.Insert(field.Name)
	}

	binaryVersion := version.MustParse(baseversion.DefaultKubeBinaryVersion)

	for name, tc := range map[string]struct {
		emulationVersion     string
		features             string
		usingFeatureGroup    bool
		expectImplementation string
	}{
		// The conservative configuration (no alpha or beta features).
		"only-GA": {
			features:             "AllAlpha=false,AllBeta=false",
			usingFeatureGroup:    true,
			expectImplementation: "stable",
		},

		// Even more conservative configuration (no alpha or beta features, previous releases).
		"only-GA-minus-1": {
			emulationVersion:     binaryVersion.SubtractMinor(1).String(),
			features:             "AllAlpha=false,AllBeta=false",
			usingFeatureGroup:    true,
			expectImplementation: "stable",
		},
		"only-GA-minus-2": {
			emulationVersion:     binaryVersion.SubtractMinor(2).String(),
			features:             "AllAlpha=false,AllBeta=false",
			usingFeatureGroup:    true,
			expectImplementation: "stable",
		},
		"only-GA-minus-3": {
			emulationVersion:     binaryVersion.SubtractMinor(3).String(),
			features:             "AllAlpha=false,AllBeta=false",
			usingFeatureGroup:    true,
			expectImplementation: "stable",
		},

		// The default implementation, potentially with some beta features enabled.
		"default": {
			features:             "",
			usingFeatureGroup:    true,
			expectImplementation: "incubating",
		},

		// Alpha features may need the experimental implementation, if there are any
		// and if those influence allocation.
		"alpha": {
			features:             "AllAlpha=true,AllBeta=true",
			usingFeatureGroup:    true,
			expectImplementation: "experimental",
		},

		// Let's also determine which allocator is picked for each of the
		// individual features which influence that decision.
		"AdminAccess": {
			features:             "AllAlpha=false,AllBeta=false,DRAAdminAccess=true",
			expectImplementation: "stable",
		},
		"CompatibilityGroups": {
			// DRAPartitionableDevices must be enabled together with the
			// compatibility groups gate (feature dependency).
			features:             "AllAlpha=false,AllBeta=false,DRADeviceCompatibilityGroups=true,DRAPartitionableDevices=true",
			expectImplementation: "incubating",
		},
		"ConsumableCapacity": {
			features:             "AllAlpha=false,AllBeta=false,DRAConsumableCapacity=true",
			expectImplementation: "stable",
		},
		"DeviceBindingAndStatus": {
			features:             "AllAlpha=false,AllBeta=false,DRAResourceClaimDeviceStatus=true,DRADeviceBindingConditions=true",
			expectImplementation: "stable",
		},
		"DeviceTaints": {
			features:             "AllAlpha=false,AllBeta=false,DRADeviceTaints=true",
			expectImplementation: "stable",
		},
		"ListTypeAttributes": {
			features:             "AllAlpha=false,AllBeta=false,DRAListTypeAttributes=true",
			expectImplementation: "incubating",
		},
		"OptionalNodeOperations": {
			features:             "AllAlpha=false,AllBeta=false,DRAOptionalNodeOperations=true",
			expectImplementation: "incubating",
		},
		"PartitionableDevices": {
			features:             "AllAlpha=false,AllBeta=false,DRAPartitionableDevices=true",
			expectImplementation: "stable",
		},
		"FractionalCapacityRange": {
			features:             "AllAlpha=false,AllBeta=false,DRAConsumableCapacity=true,DRAFractionalCapacityRange=true",
			expectImplementation: "stable",
		},
		"PrioritizedList": {
			features:             "AllAlpha=false,AllBeta=false,DRAPrioritizedList=true",
			expectImplementation: "stable",
		},
		"DerivedAttributes": {
			features:             "AllAlpha=false,AllBeta=false,DRADerivedAttributes=true",
			expectImplementation: "incubating",
		},
		"SharedConsumableCapacity": {
			features:             "AllAlpha=false,AllBeta=false,DRAConsumableCapacity=true,DRAPartitionableDevices=true,DRASharedConsumableCapacity=true",
			expectImplementation: "experimental",
		},
	} {
		t.Run(name, func(t *testing.T) {
			tCtx := ktesting.Init(t)
			featureGate := utilfeature.DefaultFeatureGate.DeepCopy()
			if tc.emulationVersion != "" {
				tCtx.ExpectNoError(featureGate.SetEmulationVersion(version.MustParse(tc.emulationVersion)), "set emulation version")
			}
			tCtx.ExpectNoError(featureGate.Set(tc.features), "set features")
			fts := feature.NewSchedulerFeaturesFromGates(featureGate)
			features := AllocatorFeatures(fts)

			// Slightly hacky: most arguments are not valid and the constructor
			// is expected to not use them yet.
			allocator, err := structured.NewAllocator(tCtx, features, structured.AllocatedState{}, nil, nil, nil)
			tCtx.ExpectNoError(err, "create allocator")
			allocatorType := fmt.Sprintf("%T", allocator)
			if !strings.Contains(allocatorType, tc.expectImplementation) {
				tCtx.Fatalf("Expected allocator implementation %q, got %s", tc.expectImplementation, allocatorType)
			}

			if !tc.usingFeatureGroup {
				for field := range featureType.Fields() {
					if !reflect.ValueOf(features).FieldByName(field.Name).IsZero() {
						coveredFeatures.Insert(field.Name)
					}
				}
			}
		})
	}

	notCovered := allFeatures.Difference(coveredFeatures)
	if len(notCovered) > 0 {
		t.Errorf("Some feature fields in %T were never set by any of the dedicated sub-tests: %s\nA test case for a new feature is missing and/or AllocatorFeatures was not updated to set the field.", structured.Features{}, strings.Join(sets.List(notCovered), ", "))
	}
}

func Test_allocationResultRequiresDRAOptionalNodeOperations(t *testing.T) {
	testcases := map[string]struct {
		alloc *resourceapi.AllocationResult
		want  bool
	}{
		"nil": {
			alloc: nil,
			want:  false,
		},
		"empty-results": {
			alloc: &resourceapi.AllocationResult{
				Devices: resourceapi.DeviceAllocationResult{
					Results: nil,
				},
			},
			want: false,
		},
		"no-skip-node-operations": {
			alloc: &resourceapi.AllocationResult{
				Devices: resourceapi.DeviceAllocationResult{
					Results: []resourceapi.DeviceRequestAllocationResult{
						{
							Driver:  driver,
							Pool:    nodeName,
							Device:  "instance-1",
							Request: "req-1",
						},
					},
				},
			},
			want: false,
		},
		"with-skip-node-operations": {
			alloc: &resourceapi.AllocationResult{
				Devices: resourceapi.DeviceAllocationResult{
					Results: []resourceapi.DeviceRequestAllocationResult{
						{
							Driver:             driver,
							Pool:               nodeName,
							Device:             "instance-1",
							Request:            "req-1",
							SkipNodeOperations: []resourceapi.SkipNodeOperation{resourceapi.SkipNodeOperationAll},
						},
					},
				},
			},
			want: true,
		},
		"empty-skip-node-operations": {
			alloc: &resourceapi.AllocationResult{
				Devices: resourceapi.DeviceAllocationResult{
					Results: []resourceapi.DeviceRequestAllocationResult{
						{
							Driver:             driver,
							Pool:               nodeName,
							Device:             "instance-1",
							Request:            "req-1",
							SkipNodeOperations: []resourceapi.SkipNodeOperation{},
						},
					},
				},
			},
			want: false,
		},
		"mixed-skip-node-operations": {
			alloc: &resourceapi.AllocationResult{
				Devices: resourceapi.DeviceAllocationResult{
					Results: []resourceapi.DeviceRequestAllocationResult{
						{
							Driver:  driver,
							Pool:    nodeName,
							Device:  "instance-1",
							Request: "req-1",
						},
						{
							Driver:             driver,
							Pool:               nodeName,
							Device:             "instance-2",
							Request:            "req-2",
							SkipNodeOperations: []resourceapi.SkipNodeOperation{resourceapi.SkipNodeOperationAll},
						},
					},
				},
			},
			want: true,
		},
	}

	for name, tc := range testcases {
		t.Run(name, func(t *testing.T) {
			got := allocationResultRequiresDRAOptionalNodeOperations(tc.alloc)
			assert.Equal(t, tc.want, got)
		})
	}
}

func Test_computesScore(t *testing.T) {
	testcases := map[string]struct {
		claims        []*resourceapi.ResourceClaim
		allocations   nodeAllocation
		expectedScore int64
		expectErr     bool
	}{
		"more-claims-than-allocations": {
			claims: []*resourceapi.ResourceClaim{
				st.MakeResourceClaim().
					NamedRequestWithPrioritizedList("req-1",
						st.SubRequest("subreq-1", className, 1),
					).
					Obj(),
				st.MakeResourceClaim().
					NamedRequestWithPrioritizedList("req-2",
						st.SubRequest("subreq-1", className, 1),
					).
					Obj(),
			},
			allocations: nodeAllocation{},
			expectErr:   true,
		},
		"mix-of-allocated-and-unallocated-claims": {
			claims: []*resourceapi.ResourceClaim{
				allocatedClaim,
				pendingClaim2,
			},
			allocations: nodeAllocation{
				allocationResults: []resourceapi.AllocationResult{
					*allocationResult2,
				},
			},
			expectedScore: 0,
			expectErr:     false,
		},
		"single-request-only-subrequest-allocated": {
			claims: []*resourceapi.ResourceClaim{
				st.MakeResourceClaim().
					NamedRequestWithPrioritizedList("req-1",
						st.SubRequest("subreq-1", className, 1),
					).
					Obj(),
			},
			allocations: nodeAllocation{
				allocationResults: []resourceapi.AllocationResult{
					{
						Devices: resourceapi.DeviceAllocationResult{
							Results: []resourceapi.DeviceRequestAllocationResult{
								{
									Request: "req-1/subreq-1",
								},
							},
						},
					},
				},
			},
			expectedScore: 8,
		},
		"single-request-last-subrequest-allocated": {
			claims: []*resourceapi.ResourceClaim{
				st.MakeResourceClaim().
					NamedRequestWithPrioritizedList("req-1",
						st.SubRequest("subreq-1", className, 1),
						st.SubRequest("subreq-2", className, 1),
						st.SubRequest("subreq-3", className, 1),
						st.SubRequest("subreq-4", className, 1),
						st.SubRequest("subreq-5", className, 1),
						st.SubRequest("subreq-6", className, 1),
						st.SubRequest("subreq-7", className, 1),
						st.SubRequest("subreq-8", className, 1),
					).
					Obj(),
			},
			allocations: nodeAllocation{
				allocationResults: []resourceapi.AllocationResult{
					{
						Devices: resourceapi.DeviceAllocationResult{
							Results: []resourceapi.DeviceRequestAllocationResult{
								{
									Request: "req-1/subreq-8",
								},
							},
						},
					},
				},
			},
			expectedScore: 1,
		},
		"multiple-requests-with-middle-subrequests-allocated": {
			claims: []*resourceapi.ResourceClaim{
				st.MakeResourceClaim().
					NamedRequestWithPrioritizedList("req-1",
						st.SubRequest("subreq-1", className, 1),
						st.SubRequest("subreq-2", className, 1),
						st.SubRequest("subreq-3", className, 1),
						st.SubRequest("subreq-4", className, 1),
					).
					NamedRequestWithPrioritizedList("req-2",
						st.SubRequest("subreq-1", className, 1),
						st.SubRequest("subreq-2", className, 1),
						st.SubRequest("subreq-3", className, 1),
						st.SubRequest("subreq-4", className, 1),
						st.SubRequest("subreq-5", className, 1),
					).
					Obj(),
			},
			allocations: nodeAllocation{
				allocationResults: []resourceapi.AllocationResult{
					{
						Devices: resourceapi.DeviceAllocationResult{
							Results: []resourceapi.DeviceRequestAllocationResult{
								{
									Request: "req-1/subreq-4",
								},
								{
									Request: "req-2/subreq-5",
								},
							},
						},
					},
				},
			},
			expectedScore: 9,
		},
		"multiple-requests-with-top-subrequests-allocated": {
			claims: []*resourceapi.ResourceClaim{
				st.MakeResourceClaim().
					NamedRequestWithPrioritizedList("req-1",
						st.SubRequest("subreq-1", className, 1),
						st.SubRequest("subreq-2", className, 1),
						st.SubRequest("subreq-3", className, 1),
						st.SubRequest("subreq-4", className, 1),
						st.SubRequest("subreq-5", className, 1),
						st.SubRequest("subreq-6", className, 1),
						st.SubRequest("subreq-7", className, 1),
						st.SubRequest("subreq-8", className, 1),
					).
					NamedRequestWithPrioritizedList("req-2",
						st.SubRequest("subreq-1", className, 1),
					).
					Obj(),
			},
			allocations: nodeAllocation{
				allocationResults: []resourceapi.AllocationResult{
					{
						Devices: resourceapi.DeviceAllocationResult{
							Results: []resourceapi.DeviceRequestAllocationResult{
								{
									Request: "req-1/subreq-8",
								},
								{
									Request: "req-2/subreq-1",
								},
							},
						},
					},
				},
			},
			expectedScore: 9,
		},
		"multiple-claims-with-last-subrequests-allocated": {
			claims: []*resourceapi.ResourceClaim{
				st.MakeResourceClaim().
					NamedRequestWithPrioritizedList("req-1",
						st.SubRequest("subreq-1", className, 1),
						st.SubRequest("subreq-2", className, 1),
						st.SubRequest("subreq-3", className, 1),
						st.SubRequest("subreq-4", className, 1),
						st.SubRequest("subreq-5", className, 1),
						st.SubRequest("subreq-6", className, 1),
						st.SubRequest("subreq-7", className, 1),
						st.SubRequest("subreq-8", className, 1),
					).
					Obj(),
				st.MakeResourceClaim().
					NamedRequestWithPrioritizedList("req-2",
						st.SubRequest("subreq-1", className, 1),
						st.SubRequest("subreq-2", className, 1),
						st.SubRequest("subreq-3", className, 1),
						st.SubRequest("subreq-4", className, 1),
						st.SubRequest("subreq-5", className, 1),
						st.SubRequest("subreq-6", className, 1),
						st.SubRequest("subreq-7", className, 1),
						st.SubRequest("subreq-8", className, 1),
					).
					Obj(),
			},
			allocations: nodeAllocation{
				allocationResults: []resourceapi.AllocationResult{
					{
						Devices: resourceapi.DeviceAllocationResult{
							Results: []resourceapi.DeviceRequestAllocationResult{
								{
									Request: "req-1/subreq-8",
								},
							},
						},
					},
					{
						Devices: resourceapi.DeviceAllocationResult{
							Results: []resourceapi.DeviceRequestAllocationResult{
								{
									Request: "req-2/subreq-8",
								},
							},
						},
					},
				},
			},
			expectedScore: 2,
		},
		"multiple-claims-with-top-subrequests-allocated": {
			claims: []*resourceapi.ResourceClaim{
				st.MakeResourceClaim().
					NamedRequestWithPrioritizedList("req-1",
						st.SubRequest("subreq-1", className, 1),
					).
					Obj(),
				st.MakeResourceClaim().
					NamedRequestWithPrioritizedList("req-2",
						st.SubRequest("subreq-1", className, 1),
					).
					Obj(),
			},
			allocations: nodeAllocation{
				allocationResults: []resourceapi.AllocationResult{
					{
						Devices: resourceapi.DeviceAllocationResult{
							Results: []resourceapi.DeviceRequestAllocationResult{
								{
									Request: "req-1/subreq-1",
								},
							},
						},
					},
					{
						Devices: resourceapi.DeviceAllocationResult{
							Results: []resourceapi.DeviceRequestAllocationResult{
								{
									Request: "req-2/subreq-1",
								},
							},
						},
					},
				},
			},
			expectedScore: 16,
		},
	}

	for name, tc := range testcases {
		t.Run(name, func(t *testing.T) {
			iterator := slices.All(tc.claims)
			score, err := computeScore(iterator, tc.allocations)
			if err != nil {
				if !tc.expectErr {
					t.Fatalf("unexpected error: %v", err)
				}
				return
			}
			if tc.expectErr {
				t.Fatal("expected error, got none")
			}
			assert.Equal(t, tc.expectedScore, score)
		})
	}
}

func TestNormalizeScore(t *testing.T) {
	testcases := map[string]struct {
		scores         fwk.NodeScoreList
		expectedScores fwk.NodeScoreList
	}{
		"empty": {
			scores:         fwk.NodeScoreList{},
			expectedScores: fwk.NodeScoreList{},
		},
		"single-score": {
			scores: fwk.NodeScoreList{
				{
					Name:  "node-1",
					Score: 42,
				},
			},
			expectedScores: fwk.NodeScoreList{
				{
					Name:  "node-1",
					Score: 100,
				},
			},
		},
		"all-same": {
			scores: fwk.NodeScoreList{
				{
					Name:  "node-1",
					Score: 8,
				},
				{
					Name:  "node-2",
					Score: 8,
				},
			},
			expectedScores: fwk.NodeScoreList{
				{
					Name:  "node-1",
					Score: 100,
				},
				{
					Name:  "node-2",
					Score: 100,
				},
			},
		},
		"all-same-very-large": {
			scores: fwk.NodeScoreList{
				{
					Name:  "node-1",
					Score: math.MaxInt32,
				},
				{
					Name:  "node-2",
					Score: math.MaxInt32,
				},
			},
			expectedScores: fwk.NodeScoreList{
				{
					Name:  "node-1",
					Score: 100,
				},
				{
					Name:  "node-2",
					Score: 100,
				},
			},
		},
		"max-and-min-values": {
			scores: fwk.NodeScoreList{
				{
					Name:  "node-1",
					Score: math.MaxInt32,
				},
				{
					Name:  "node-2",
					Score: 0,
				},
			},
			expectedScores: fwk.NodeScoreList{
				{
					Name:  "node-1",
					Score: 100,
				},
				{
					Name:  "node-2",
					Score: 0,
				},
			},
		},
		"mid-value": {
			scores: fwk.NodeScoreList{
				{
					Name:  "node-1",
					Score: 99,
				},
				{
					Name:  "node-2",
					Score: 98,
				},
				{
					Name:  "node-3",
					Score: 97,
				},
			},
			expectedScores: fwk.NodeScoreList{
				{
					Name:  "node-1",
					Score: 100,
				},
				{
					Name:  "node-2",
					Score: 98,
				},
				{
					Name:  "node-3",
					Score: 97,
				},
			},
		},
		"large-spread-lost-precision": {
			scores: fwk.NodeScoreList{
				{
					Name:  "node-1",
					Score: math.MaxInt32,
				},
				{
					Name:  "node-2",
					Score: math.MaxInt32 - 1,
				},
				{
					Name:  "node-3",
					Score: 1,
				},
				{
					Name:  "node-4",
					Score: 0,
				},
			},
			expectedScores: fwk.NodeScoreList{
				{
					Name:  "node-1",
					Score: 100,
				},
				{
					Name:  "node-2",
					Score: 99,
				},
				{
					Name:  "node-3",
					Score: 0,
				},
				{
					Name:  "node-4",
					Score: 0,
				},
			},
		},
	}

	for name, tc := range testcases {
		t.Run(name, func(t *testing.T) {
			pl := &DynamicResources{}
			scores := tc.scores
			_ = pl.NormalizeScore(context.Background(), nil, nil, scores)
			assert.Equal(t, tc.expectedScores, scores)
		})
	}
}

func TestGatherAllocatedState(t *testing.T) {
	tCtx := ktesting.Init(t)
	testGatherAllocatedState(tCtx)
}
func testGatherAllocatedState(tCtx ktesting.TContext) {
	testcases := map[string]struct {
		allocatedResourceClaims          []*resourceapi.ResourceClaim
		inflightResourceClaims           map[types.UID]*resourceapi.ResourceClaim
		enabledConsumableCapacity        bool
		expectErr                        bool
		expectedAllocatedDeviceIDs       int
		expectedAllocatedSharedDeviceIDs int
		expectedConsumedCapacity         string
	}{
		"no-claims": {
			expectedAllocatedDeviceIDs:       0,
			expectedAllocatedSharedDeviceIDs: 0,
		},
		"single-allocated-claim": {
			allocatedResourceClaims: []*resourceapi.ResourceClaim{
				allocatedClaim,
			},
			expectedAllocatedDeviceIDs:       1,
			expectedAllocatedSharedDeviceIDs: 0,
		},
		"single-allocated-claim-with-shared-device": {
			enabledConsumableCapacity: true,
			allocatedResourceClaims: []*resourceapi.ResourceClaim{
				allocatedClaimWithSharedDevice,
			},
			expectedAllocatedDeviceIDs:       0,
			expectedAllocatedSharedDeviceIDs: 1,
		},
		"multiple-allocated-claims-with-distinct-shared-devices": {
			enabledConsumableCapacity: true,
			allocatedResourceClaims: []*resourceapi.ResourceClaim{
				allocatedClaimWithSharedDevice,
				allocatedClaimWithSharedDevice2,
			},
			expectedAllocatedDeviceIDs:       0,
			expectedAllocatedSharedDeviceIDs: 2,
		},
		"single-allocated-claim-with-capacity": {
			enabledConsumableCapacity: true,
			allocatedResourceClaims: []*resourceapi.ResourceClaim{
				allocatedClaimWithConsumedCapacity,
			},
			expectedAllocatedDeviceIDs:       0,
			expectedAllocatedSharedDeviceIDs: 1,
			expectedConsumedCapacity:         "1",
		},
		"single-allocated-claim-with-qualified-capacity-name": {
			// The persisted ConsumedCapacity key is qualified with the driver name
			// (as it would be written by an older scheduler, or a driver that used
			// to publish qualified capacity names). It must be recognized as the
			// same capacity as the unqualified form used elsewhere in this test.
			enabledConsumableCapacity: true,
			allocatedResourceClaims: []*resourceapi.ResourceClaim{
				allocatedClaimWithQualifiedConsumedCapacity,
			},
			expectedAllocatedDeviceIDs:       0,
			expectedAllocatedSharedDeviceIDs: 1,
			expectedConsumedCapacity:         "1",
		},
		"disabled-single-allocated-claim-with-capacity": {
			enabledConsumableCapacity: false,
			allocatedResourceClaims: []*resourceapi.ResourceClaim{
				allocatedClaimWithConsumedCapacity,
			},
			expectedAllocatedDeviceIDs:       1,
			expectedAllocatedSharedDeviceIDs: 0,
			expectedConsumedCapacity:         "",
		},
		"mixed-allocated-claim": {
			enabledConsumableCapacity: true,
			allocatedResourceClaims: []*resourceapi.ResourceClaim{
				allocatedClaim,
				allocatedClaimWithConsumedCapacity,
			},
			expectedAllocatedDeviceIDs:       1,
			expectedAllocatedSharedDeviceIDs: 1,
			expectedConsumedCapacity:         "1",
		},
		"add-inflight-allocated-claim-with-capacity": {
			enabledConsumableCapacity: true,
			allocatedResourceClaims: []*resourceapi.ResourceClaim{
				allocatedClaim,
				allocatedClaimWithConsumedCapacity,
			},
			inflightResourceClaims: map[types.UID]*resourceapi.ResourceClaim{
				"claim-2-uid": allocatedClaimWithConsumedCapacity2,
			},
			expectedAllocatedDeviceIDs:       1,
			expectedAllocatedSharedDeviceIDs: 1,
			expectedConsumedCapacity:         "2",
		},
		"add-inflight-allocated-claim-with-distinct-shared-device": {
			enabledConsumableCapacity: true,
			allocatedResourceClaims: []*resourceapi.ResourceClaim{
				allocatedClaimWithSharedDevice,
			},
			inflightResourceClaims: map[types.UID]*resourceapi.ResourceClaim{
				"claim-2-uid": allocatedClaimWithSharedDevice2,
			},
			expectedAllocatedDeviceIDs:       0,
			expectedAllocatedSharedDeviceIDs: 2,
		},
		"disabled-inflight-allocated-claim-with-capacity": {
			enabledConsumableCapacity: false,
			allocatedResourceClaims: []*resourceapi.ResourceClaim{
				allocatedClaim,
				allocatedClaimWithConsumedCapacity,
			},
			inflightResourceClaims: map[types.UID]*resourceapi.ResourceClaim{
				"claim-2-uid": allocatedClaimWithConsumedCapacity2,
			},
			expectedAllocatedDeviceIDs:       2,
			expectedAllocatedSharedDeviceIDs: 0,
			expectedConsumedCapacity:         "",
		},
	}
	for name, tc := range testcases {
		tCtx.Run(name, func(tCtx ktesting.TContext) {
			featuregatetesting.SetFeatureGateDuringTest(tCtx, utilfeature.DefaultFeatureGate, features.DRAConsumableCapacity, tc.enabledConsumableCapacity)

			tCtx.Helper()
			logger := klog.FromContext(tCtx)
			assumeCacheInformer := &testInformer{}
			assumeCache := assumecache.NewAssumeCache(tCtx.Logger(), assumeCacheInformer, "", "", nil)
			draManager := &DefaultDRAManager{
				resourceClaimTracker: &claimTracker{
					cache:               assumeCache,
					inFlightAllocations: make(map[types.UID]inFlightAllocation),
					allocatedDevices:    newAllocatedDevices(logger),
				},
			}
			for _, obj := range tc.allocatedResourceClaims {
				draManager.resourceClaimTracker.allocatedDevices.handlers().OnAdd(obj, false)
			}
			if tc.inflightResourceClaims != nil {
				for claimUID, obj := range tc.inflightResourceClaims {
					assumeCacheInformer.add(obj)
					err := draManager.resourceClaimTracker.SignalClaimPendingAllocation(claimUID, obj)
					if err != nil {
						if !tc.expectErr {
							tCtx.Fatalf("unexpected error: %v", err)
							return
						}
					}
					if tc.expectErr {
						tCtx.Fatal("expected error, got none")
					}
				}
			}

			// Start the test from here
			allocatedState, err := draManager.ResourceClaims().GatherAllocatedState()
			if err != nil {
				if !tc.expectErr {
					tCtx.Fatalf("unexpected error: %v", err)
					return
				}
			}
			if tc.expectErr {
				tCtx.Fatal("expected error, got none")
			}
			allocatedDeviceIDs := allocatedState.AllocatedDevices
			allocatedSharedDeviceIDs := allocatedState.AllocatedSharedDeviceIDs
			aggregatedCapacity := allocatedState.AggregatedCapacity

			// Verify the counts match expectations
			if allocatedDeviceIDs.Len() != tc.expectedAllocatedDeviceIDs {
				tCtx.Errorf("expected %d allocated device IDs, got %d", tc.expectedAllocatedDeviceIDs, allocatedDeviceIDs.Len())
			}
			if allocatedSharedDeviceIDs.Len() != tc.expectedAllocatedSharedDeviceIDs {
				tCtx.Errorf("expected %d allocated shared device IDs, got %d", tc.expectedAllocatedSharedDeviceIDs, allocatedSharedDeviceIDs.Len())
			}

			// Verify aggregated capacity is initialized
			if aggregatedCapacity == nil {
				tCtx.Error("aggregatedCapacity should not be nil")
			}
			if tc.expectedConsumedCapacity != "" {
				if len(aggregatedCapacity) == 0 {
					tCtx.Errorf("expected consumed capacity, got empty")
				}
				deviceID := schedulerapi.MakeDeviceID(driver, nodeName, sharedDeviceName)
				capacity := aggregatedCapacity[deviceID]
				if capacity == nil {
					tCtx.Errorf("expected aggregated capacity of %s, got nil", deviceID)
					return
				}
				name := draapi.FullyQualifiedName{Domain: draapi.MakeUniqueString(driver), Identifier: draapi.MakeUniqueString(string(capacityName))}
				value := capacity[name]
				if value == nil {
					tCtx.Errorf("expected value of %s, got nil", name)
					return
				}
				if value.Cmp(apiresource.MustParse(tc.expectedConsumedCapacity)) != 0 {
					tCtx.Errorf("expected value of %s to be %s, got %s", name, tc.expectedConsumedCapacity, value)
				}
			} else if len(aggregatedCapacity) > 0 {
				tCtx.Errorf("got unexpected consumed capacity")
			}
		})
	}

}

func TestPodGroupPostFilter(t *testing.T) {
	tCtx := ktesting.Init(t)

	type testCase struct {
		enableDRAWorkloadResourceClaims       bool
		enableDRAExtendedResource             bool
		enableTopologyAwareWorkloadScheduling bool
		podGroups                             []*schedulingapi.PodGroup
		claims                                []*resourceapi.ResourceClaim
		classes                               []*resourceapi.DeviceClass
		objs                                  []apiruntime.Object

		// Inputs to PodGroupPostFilter
		unscheduledPods       []*v1.Pod
		unavailableClaimNames []string

		// Expected results
		wantStatus   *fwk.Status
		verifyClaims func(tCtx ktesting.TContext, testCtx *testContext)
	}

	testcases := map[string]testCase{
		"empty": {
			podGroups:       []*schedulingapi.PodGroup{podGroupWithClaimName},
			unscheduledPods: []*v1.Pod{groupedPodWithClaimName},
			claims:          []*resourceapi.ResourceClaim{pendingClaim},
			wantStatus:      fwk.NewStatus(fwk.Unschedulable),
		},
		"deallocate-pod-level-claim": {
			enableDRAWorkloadResourceClaims: true,
			podGroups:                       []*schedulingapi.PodGroup{podGroupWithClaimName},
			unscheduledPods:                 []*v1.Pod{groupedPodWithClaimName},
			claims:                          []*resourceapi.ResourceClaim{inUseClaim},
			objs:                            []apiruntime.Object{groupedPodWithClaimName},
			unavailableClaimNames:           []string{inUseClaim.Name},
			wantStatus:                      fwk.NewStatus(fwk.Unschedulable, "deallocation and deletion of ResourceClaims completed"),
			verifyClaims: func(tCtx ktesting.TContext, testCtx *testContext) {
				claim, err := testCtx.client.ResourceV1().ResourceClaims(inUseClaim.Namespace).Get(tCtx, inUseClaim.Name, metav1.GetOptions{})
				require.NoError(tCtx, err)
				assert.Nil(tCtx, claim.Status.Allocation)
				assert.Nil(tCtx, claim.Status.ReservedFor)
			},
		},
		"deallocate-podgroup-level-claim": {
			enableDRAWorkloadResourceClaims: true,
			podGroups:                       []*schedulingapi.PodGroup{podGroupWithClaimName},
			unscheduledPods:                 []*v1.Pod{groupedPodWithClaimName},
			claims:                          []*resourceapi.ResourceClaim{inUseClaimByPodGroup},
			objs:                            []apiruntime.Object{groupedPodWithClaimName},
			unavailableClaimNames:           []string{inUseClaimByPodGroup.Name},
			wantStatus:                      fwk.NewStatus(fwk.Unschedulable, "deallocation of PodGroup ResourceClaim completed"),
			verifyClaims: func(tCtx ktesting.TContext, testCtx *testContext) {
				claim, err := testCtx.client.ResourceV1().ResourceClaims(inUseClaimByPodGroup.Namespace).Get(tCtx, inUseClaimByPodGroup.Name, metav1.GetOptions{})
				require.NoError(tCtx, err)
				assert.Nil(tCtx, claim.Status.Allocation)
				assert.Nil(tCtx, claim.Status.ReservedFor)
			},
		},
		"delete-pod-level-extended-claim": {
			podGroups:       []*schedulingapi.PodGroup{podGroupWithClaimName},
			unscheduledPods: []*v1.Pod{groupedPodWithClaimName},
			claims: func() []*resourceapi.ResourceClaim {
				// Create an extended resource claim owned by the pod
				claim := inUseClaim.DeepCopy()
				claim.Name = "pod-extended-resources"
				if claim.Annotations == nil {
					claim.Annotations = make(map[string]string)
				}
				claim.Annotations[resourceapi.ExtendedResourceClaimAnnotation] = "true"
				claim.OwnerReferences = []metav1.OwnerReference{
					{
						APIVersion: "v1",
						Kind:       "Pod",
						Name:       groupedPodWithClaimName.Name,
						UID:        groupedPodWithClaimName.UID,
						Controller: new(true),
					},
				}
				return []*resourceapi.ResourceClaim{claim, pendingClaim}
			}(),
			objs:                  []apiruntime.Object{groupedPodWithClaimName},
			unavailableClaimNames: []string{"pod-extended-resources"},
			wantStatus:            fwk.NewStatus(fwk.Unschedulable, "deallocation and deletion of ResourceClaims completed"),
			verifyClaims: func(tCtx ktesting.TContext, testCtx *testContext) {
				_, err := testCtx.client.ResourceV1().ResourceClaims(inUseClaim.Namespace).Get(tCtx, "pod-extended-resources", metav1.GetOptions{})
				assert.Error(tCtx, err) // Should be deleted!
			},
		},
		"unreserve-podgroup-claim": {
			enableDRAWorkloadResourceClaims: true,
			podGroups:                       []*schedulingapi.PodGroup{podGroupWithClaimName},
			unscheduledPods:                 []*v1.Pod{groupedPodWithClaimName},
			claims:                          []*resourceapi.ResourceClaim{inUseClaimByPodGroup},
			objs:                            []apiruntime.Object{groupedPodWithClaimName},
			wantStatus:                      fwk.NewStatus(fwk.Unschedulable, "ResourceClaim unreserved for PodGroup"),
			verifyClaims: func(tCtx ktesting.TContext, testCtx *testContext) {
				claim, err := testCtx.client.ResourceV1().ResourceClaims(inUseClaimByPodGroup.Namespace).Get(tCtx, inUseClaimByPodGroup.Name, metav1.GetOptions{})
				require.NoError(tCtx, err)
				assert.Empty(tCtx, claim.Status.ReservedFor)
			},
		},
		"unreserve-podgroup-multiple-unscheduled-pods": {
			enableDRAWorkloadResourceClaims: true,
			podGroups:                       []*schedulingapi.PodGroup{podGroupWithClaimName},
			unscheduledPods:                 []*v1.Pod{groupedPodWithClaimName, groupedPodWithClaimName2},
			claims:                          []*resourceapi.ResourceClaim{inUseClaimByPodGroup},
			objs:                            []apiruntime.Object{groupedPodWithClaimName, groupedPodWithClaimName2},
			wantStatus:                      fwk.NewStatus(fwk.Unschedulable, "ResourceClaim unreserved for PodGroup"),
			verifyClaims: func(tCtx ktesting.TContext, testCtx *testContext) {
				claim, err := testCtx.client.ResourceV1().ResourceClaims(inUseClaimByPodGroup.Namespace).Get(tCtx, inUseClaimByPodGroup.Name, metav1.GetOptions{})
				require.NoError(tCtx, err)
				assert.Empty(tCtx, claim.Status.ReservedFor)
			},
		},
		"mixed-pod-level-and-podgroup-claims": {
			enableDRAWorkloadResourceClaims: true,
			podGroups:                       []*schedulingapi.PodGroup{podGroupWithClaimName},
			unscheduledPods:                 []*v1.Pod{groupedPodWithClaimName, groupedPodWithPodLevelClaim},
			claims:                          []*resourceapi.ResourceClaim{inUseClaimByPodGroup, inUseClaimForPodLevel},
			objs:                            []apiruntime.Object{groupedPodWithClaimName, groupedPodWithPodLevelClaim},
			unavailableClaimNames:           []string{inUseClaimForPodLevel.Name},
			wantStatus:                      fwk.NewStatus(fwk.Unschedulable, "ResourceClaim unreserved for PodGroup"),
			verifyClaims: func(tCtx ktesting.TContext, testCtx *testContext) {
				claimByPG, err := testCtx.client.ResourceV1().ResourceClaims(inUseClaimByPodGroup.Namespace).Get(tCtx, inUseClaimByPodGroup.Name, metav1.GetOptions{})
				require.NoError(tCtx, err)
				assert.NotNil(tCtx, claimByPG.Status.Allocation)
				assert.Empty(tCtx, claimByPG.Status.ReservedFor)

				claim2, err := testCtx.client.ResourceV1().ResourceClaims(inUseClaimForPodLevel.Namespace).Get(tCtx, inUseClaimForPodLevel.Name, metav1.GetOptions{})
				require.NoError(tCtx, err)
				assert.Nil(tCtx, claim2.Status.Allocation)
				assert.Nil(tCtx, claim2.Status.ReservedFor)
			},
		},
		"skip-deallocate-feature-disabled": {
			enableDRAWorkloadResourceClaims: false,
			podGroups:                       []*schedulingapi.PodGroup{podGroupWithClaimName},
			unscheduledPods:                 []*v1.Pod{groupedPodWithClaimName},
			claims:                          []*resourceapi.ResourceClaim{inUseClaimByPodGroup},
			objs:                            []apiruntime.Object{groupedPodWithClaimName},
			wantStatus:                      fwk.NewStatus(fwk.Unschedulable),
			verifyClaims: func(tCtx ktesting.TContext, testCtx *testContext) {
				claim, err := testCtx.client.ResourceV1().ResourceClaims(inUseClaimByPodGroup.Namespace).Get(tCtx, inUseClaimByPodGroup.Name, metav1.GetOptions{})
				require.NoError(tCtx, err)
				assert.NotEmpty(tCtx, claim.Status.ReservedFor)
			},
		},
		"skip-deallocate-topology-aware-podgroup": {
			enableDRAWorkloadResourceClaims:       true,
			enableTopologyAwareWorkloadScheduling: true,
			podGroups:                             []*schedulingapi.PodGroup{podGroupWithClaimNameAndConstraints},
			unscheduledPods:                       []*v1.Pod{groupedPodWithClaimName},
			claims:                                []*resourceapi.ResourceClaim{inUseClaimByPodGroup},
			objs:                                  []apiruntime.Object{groupedPodWithClaimName},
			wantStatus:                            fwk.NewStatus(fwk.Unschedulable),
			verifyClaims: func(tCtx ktesting.TContext, testCtx *testContext) {
				claim, err := testCtx.client.ResourceV1().ResourceClaims(inUseClaimByPodGroup.Namespace).Get(tCtx, inUseClaimByPodGroup.Name, metav1.GetOptions{})
				require.NoError(tCtx, err)
				assert.NotEmpty(tCtx, claim.Status.ReservedFor)
			},
		},
	}

	for name, tc := range testcases {
		tCtx.Run(name, func(tCtx ktesting.TContext) {
			featuregatetesting.SetFeatureGatesDuringTest(tCtx, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
				features.DRAWorkloadResourceClaims:       tc.enableDRAWorkloadResourceClaims,
				features.TopologyAwareWorkloadScheduling: tc.enableTopologyAwareWorkloadScheduling,
				features.GenericWorkload:                 true,
			})

			feats := feature.Features{
				EnableDRAAdminAccess:                  true,
				EnableDRADeviceBindingConditions:      true,
				EnableDRAResourceClaimDeviceStatus:    true,
				EnableDRASchedulerFilterTimeout:       true,
				EnableDRAWorkloadResourceClaims:       tc.enableDRAWorkloadResourceClaims,
				EnableDRAExtendedResource:             tc.enableDRAExtendedResource,
				EnableTopologyAwareWorkloadScheduling: tc.enableTopologyAwareWorkloadScheduling,
			}

			testCtx := setup(tCtx, nil, []*v1.Node{workerNode}, tc.claims, tc.classes, tc.podGroups, tc.objs, feats, false, nil)

			podGroupCycleState := framework.NewCycleState()
			podGroupState := &podGroupStateData{
				pendingAllocations: make(map[types.UID]sets.Set[types.UID]),
				podsStateData:      make(map[types.NamespacedName]*stateData),
			}
			podGroupCycleState.Write(stateKey, podGroupState)

			claimsList, err := testCtx.client.ResourceV1().ResourceClaims("").List(tCtx, metav1.ListOptions{})
			require.NoError(tCtx, err)
			var testClaims []*resourceapi.ResourceClaim
			for i := range claimsList.Items {
				testClaims = append(testClaims, &claimsList.Items[i])
			}

			for _, pod := range tc.unscheduledPods {
				// Initialize the stateData of the pod with unavailable claims
				s := &stateData{}
				userClaims, _, err := testCtx.p.podResourceClaims(pod)
				require.NoError(tCtx, err)
				extendedResourceClaim := findExtendedResourceClaim(pod, testClaims)
				s.claims = newClaimStore(userClaims, extendedResourceClaim, nil)

				if len(tc.unavailableClaimNames) > 0 {
					s.unavailableClaims = sets.New[int]()
					for _, name := range tc.unavailableClaimNames {
						for index, claim := range s.claims.all() {
							if claim.Name == name {
								s.unavailableClaims.Insert(index)
							}
						}
					}
				}
				podGroupState.podsStateData[types.NamespacedName{Namespace: pod.Namespace, Name: pod.Name}] = s
			}

			pgInfo := &framework.PodGroupInfo{
				GenericPodGroup: fwk.NewGenericPodGroup(tc.podGroups[0]),
				UnscheduledPods: tc.unscheduledPods,
			}

			mockSchedulingFunc := func(ctx context.Context, _ fwk.PodGroupCycleState) (*fwk.PodGroupAssignments, *fwk.Status) {
				return nil, fwk.NewStatus(fwk.Unschedulable)
			}

			_, gotStatus := testCtx.p.PodGroupPostFilter(tCtx, podGroupCycleState, pgInfo, mockSchedulingFunc)

			if tc.wantStatus.AsError() != nil {
				require.ErrorContains(tCtx, gotStatus.AsError(), tc.wantStatus.AsError().Error())
			} else {
				assert.Equal(tCtx, tc.wantStatus, gotStatus)
			}

			if tc.verifyClaims != nil {
				tc.verifyClaims(tCtx, testCtx)
			}
		})
	}
}
func TestPreQueueingHint(t *testing.T) {
	tests := map[string]struct {
		oldObj, newObj interface{}
		wantKeys       sets.Set[string]
	}{
		"claim with no pod in indexer returns empty set": {
			newObj: &resourceapi.ResourceClaim{
				ObjectMeta: metav1.ObjectMeta{
					Name:      "claim-1",
					Namespace: "ns1",
				},
			},
			wantKeys: sets.New[string](), // no pod in indexer
		},
		"delete event uses oldObj": {
			oldObj: &resourceapi.ResourceClaim{
				ObjectMeta: metav1.ObjectMeta{
					Name:      "claim-3",
					Namespace: "ns2",
				},
			},
			newObj:   nil,
			wantKeys: sets.New[string](), // no pod in indexer
		},
		"delete of allocated claim returns AllPods": {
			oldObj: &resourceapi.ResourceClaim{
				ObjectMeta: metav1.ObjectMeta{
					Name:      "claim-allocated",
					Namespace: "ns1",
				},
				Status: resourceapi.ResourceClaimStatus{
					Allocation: &resourceapi.AllocationResult{},
				},
			},
			newObj:   nil,
			wantKeys: nil, // AllPods - deletion frees resources
		},

		"deallocation returns nil to evaluate all pods": {
			oldObj: &resourceapi.ResourceClaim{
				ObjectMeta: metav1.ObjectMeta{
					Name:      "claim-4",
					Namespace: "ns1",
				},
				Status: resourceapi.ResourceClaimStatus{
					Allocation: &resourceapi.AllocationResult{},
				},
			},
			newObj: &resourceapi.ResourceClaim{
				ObjectMeta: metav1.ObjectMeta{
					Name:      "claim-4",
					Namespace: "ns1",
				},
			},
			wantKeys: nil,
		},
		"non-claim object returns nil": {
			newObj:   "not-a-claim",
			wantKeys: nil,
		},
	}

	for name, tc := range tests {
		t.Run(name, func(t *testing.T) {
			logger := ktesting.Init(t).Logger()
			pl := &DynamicResources{podIndexer: cache.NewIndexer(cache.MetaNamespaceKeyFunc, cache.Indexers{podResourceClaimIndex: podResourceClaimIndexFunc})}
			got, err := pl.preQueueingHint(logger, tc.oldObj, tc.newObj)
			if err != nil {
				t.Fatalf("preQueueingHint returned unexpected error: %v", err)
			}
			if tc.wantKeys == nil {
				// nil wantKeys means AllPods should be true
				if !got.AllPods {
					t.Errorf("expected AllPods=true, got %+v", got)
				}
			} else {
				if got.AllPods {
					t.Errorf("expected AllPods=false with specific pods, got AllPods=true")
				}
				gotPods := sets.New[string]()
				for _, nn := range got.Pods {
					gotPods.Insert(nn.Name + "_" + nn.Namespace)
				}
				wantPods := sets.New[string]()
				for k := range tc.wantKeys {
					wantPods.Insert(k)
				}
				if !gotPods.Equal(wantPods) {
					t.Errorf("expected pods %v, got %v", wantPods, gotPods)
				}
			}
		})
	}
}

func TestPreQueueingHint_WithPodInIndexer(t *testing.T) {
	// Verify that when a pod referencing a claim exists in the indexer,
	// preQueueingHint returns that pod's key.
	logger := ktesting.Init(t).Logger()
	indexer := cache.NewIndexer(cache.MetaNamespaceKeyFunc, cache.Indexers{podResourceClaimIndex: podResourceClaimIndexFunc})

	// Add a pod that references "claim-x" in namespace "ns1".
	pod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: "my-pod", Namespace: "ns1"},
		Spec: v1.PodSpec{
			ResourceClaims: []v1.PodResourceClaim{
				{Name: "gpu", ResourceClaimName: new("claim-x")},
			},
		},
	}
	if err := indexer.Add(pod); err != nil {
		t.Fatal(err)
	}

	pl := &DynamicResources{podIndexer: indexer}

	got, err := pl.preQueueingHint(logger, nil, &resourceapi.ResourceClaim{
		ObjectMeta: metav1.ObjectMeta{Name: "claim-x", Namespace: "ns1"},
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got.AllPods {
		t.Fatal("expected AllPods=false, got true")
	}
	if len(got.Pods) != 1 || got.Pods[0].Name != "my-pod" || got.Pods[0].Namespace != "ns1" {
		t.Errorf("expected [{my-pod ns1}], got %v", got.Pods)
	}
}

func TestPreQueueingHint_SharedClaimMultiplePods(t *testing.T) {
	// Verify that for a shared claim referenced by multiple pods,
	// preQueueingHint returns all referencing pods.
	logger := ktesting.Init(t).Logger()
	indexer := cache.NewIndexer(cache.MetaNamespaceKeyFunc, cache.Indexers{podResourceClaimIndex: podResourceClaimIndexFunc})

	// Add multiple pods referencing the same shared claim.
	for _, name := range []string{"pod-a", "pod-b", "pod-c"} {
		pod := &v1.Pod{
			ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: "ns1"},
			Spec: v1.PodSpec{
				ResourceClaims: []v1.PodResourceClaim{
					{Name: "shared", ResourceClaimName: new("shared-claim")},
				},
			},
		}
		if err := indexer.Add(pod); err != nil {
			t.Fatal(err)
		}
	}

	pl := &DynamicResources{podIndexer: indexer}

	got, err := pl.preQueueingHint(logger, nil, &resourceapi.ResourceClaim{
		ObjectMeta: metav1.ObjectMeta{Name: "shared-claim", Namespace: "ns1"},
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got.AllPods {
		t.Fatal("expected AllPods=false, got true")
	}
	if len(got.Pods) != 3 {
		t.Errorf("expected 3 pods, got %d: %v", len(got.Pods), got.Pods)
	}
}

// TestPreQueueingHint_DuplicateClaimRefs verifies that when a pod references the
// same claim more than once, podResourceClaimIndexFunc returns duplicate keys (it
// intentionally does not de-duplicate), yet the indexer and preQueueingHint still
// return the pod exactly once.
func TestPreQueueingHint_DuplicateClaimRefs(t *testing.T) {
	logger := ktesting.Init(t).Logger()
	indexer := cache.NewIndexer(cache.MetaNamespaceKeyFunc, cache.Indexers{podResourceClaimIndex: podResourceClaimIndexFunc})

	// Two pod claims referencing the same shared ResourceClaim.
	pod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: "my-pod", Namespace: "ns1"},
		Spec: v1.PodSpec{
			ResourceClaims: []v1.PodResourceClaim{
				{Name: "a", ResourceClaimName: new("shared-claim")},
				{Name: "b", ResourceClaimName: new("shared-claim")},
			},
		},
	}
	if err := indexer.Add(pod); err != nil {
		t.Fatal(err)
	}

	// The index function returns duplicate keys (de-dup intentionally removed).
	keys, err := podResourceClaimIndexFunc(pod)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(keys) != 2 {
		t.Errorf("expected 2 (duplicate) index keys, got %v", keys)
	}

	pl := &DynamicResources{podIndexer: indexer}
	got, err := pl.preQueueingHint(logger, nil, &resourceapi.ResourceClaim{
		ObjectMeta: metav1.ObjectMeta{Name: "shared-claim", Namespace: "ns1"},
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got.AllPods {
		t.Fatal("expected AllPods=false, got true")
	}
	// Despite the duplicate index keys, the pod is returned exactly once.
	if len(got.Pods) != 1 || got.Pods[0].Name != "my-pod" || got.Pods[0].Namespace != "ns1" {
		t.Errorf("expected exactly [{my-pod ns1}], got %v", got.Pods)
	}
}

// TestNew_PodResourceClaimIndex verifies that New adds the pod-by-claim index
// and registers preQueueingHint only with SchedulerPreQueueingHints, and that
// profiles sharing the pod informer share a single index.
func TestNew_PodResourceClaimIndex(t *testing.T) {
	for _, enabled := range []bool{true, false} {
		t.Run(fmt.Sprintf("SchedulerPreQueueingHints=%v", enabled), func(t *testing.T) {
			tCtx := ktesting.Init(t)
			informerFactory := informers.NewSharedInformerFactory(fake.NewClientset(), 0)
			podIndexer := informerFactory.Core().V1().Pods().Informer().GetIndexer()
			indexersBefore := len(podIndexer.GetIndexers())
			fts := feature.Features{EnableSchedulerPreQueueingHints: enabled}

			for _, profile := range []string{"profile-1", "profile-2"} {
				fh, err := runtime.NewFramework(tCtx, nil, &config.KubeSchedulerProfile{SchedulerName: profile}, runtime.WithInformerFactory(informerFactory))
				tCtx.ExpectNoError(err, "create scheduler framework")
				tCtx.Cleanup(func() { runtime.WaitForShutdown(fh) })
				pl, err := New(tCtx, &config.DynamicResourcesArgs{}, fh, fts)
				tCtx.ExpectNoError(err, "create plugin for %s", profile)

				// Every profile needs the shared index, not just the one that added it.
				if hasIndexer := pl.(*DynamicResources).podIndexer != nil; hasIndexer != enabled {
					t.Errorf("%s: podIndexer set = %v, want %v", profile, hasIndexer, enabled)
				}
				events, err := pl.(*DynamicResources).EventsToRegister(tCtx)
				tCtx.ExpectNoError(err, "EventsToRegister")
				for _, event := range events {
					if event.Event.Resource == fwk.ResourceClaim && (event.PreQueueingHintFn != nil) != enabled {
						t.Errorf("%s: ResourceClaim PreQueueingHintFn registered = %v, want %v", profile, event.PreQueueingHintFn != nil, enabled)
					}
				}
			}

			wantIndexers := indexersBefore
			if enabled {
				wantIndexers++
			}
			if got := len(podIndexer.GetIndexers()); got != wantIndexers {
				t.Errorf("pod informer has %d indexers, want %d", got, wantIndexers)
			}
			if _, exists := podIndexer.GetIndexers()[podResourceClaimIndex]; exists != enabled {
				t.Errorf("%s index exists = %v, want %v", podResourceClaimIndex, exists, enabled)
			}
		})
	}
}
