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

// Package resourceclaim provides code that supports the usual pattern
// for accessing the ResourceClaim that is referenced by a PodResourceClaim:
//
// - determine the ResourceClaim name that corresponds to the PodResourceClaim
// - retrieve the ResourceClaim
// - verify that the ResourceClaim is owned by the pod if generated from a template
// - use the ResourceClaim
package resourceclaim

import (
	"errors"
	"fmt"
	"slices"
	"strings"

	v1 "k8s.io/api/core/v1"
	resourceapi "k8s.io/api/resource/v1"
	schedulingapi "k8s.io/api/scheduling/v1beta1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"
)

const schedulingAPIGroupPrefix = schedulingapi.GroupName + "/"

var (
	// ErrAPIUnsupported is wrapped by the actual errors returned by Name and
	// indicates that none of the required fields are set.
	ErrAPIUnsupported = errors.New("none of the supported fields are set")

	// ErrClaimNotFound is wrapped by the actual errors returned by Name and
	// indicates that the claim has not been created yet.
	ErrClaimNotFound = errors.New("ResourceClaim not created yet")

	// ErrStaleCompositeClaim means the Pod still references a group that
	// no longer declares this claim. The controller must clear the entry
	// before the claim can be resolved against the new hierarchy.
	ErrStaleCompositeClaim = errors.New("claim is no longer inherited from a CompositePodGroup")
)

// Name returns the name of the ResourceClaim object that gets referenced by or
// created for the PodResourceClaim. Three different results are possible:
//
//   - An error is returned when some field is not set as expected (either the
//     input is invalid or the API got extended and the library and the client
//     using it need to be updated) or the claim hasn't been created yet.
//
//     The error includes pod and pod claim name and the unexpected field and
//     is derived from one of the pre-defined errors in this package.
//
//   - A nil string pointer and no error when the ResourceClaim intentionally
//     didn't get created and the PodResourceClaim can be ignored.
//
//   - A pointer to the name and no error when the ResourceClaim got created.
//     In this case the boolean determines whether IsForPod must be called
//     after retrieving the ResourceClaim and before using it.
//
// Determining the name depends on Kubernetes >= 1.28.
func Name(pod *v1.Pod, podClaim *v1.PodResourceClaim) (name *string, mustCheckOwner bool, err error) {
	switch {
	case podClaim.ResourceClaimName != nil:
		return podClaim.ResourceClaimName, false, nil
	case podClaim.ResourceClaimTemplateName != nil:
		for _, status := range pod.Status.ResourceClaimStatuses {
			if status.Name == podClaim.Name {
				return status.ResourceClaimName, true, nil
			}
		}
		return nil, false, fmt.Errorf(`pod "%s/%s": %w`, pod.Namespace, pod.Name, ErrClaimNotFound)
	default:
		return nil, false, fmt.Errorf(`pod "%s/%s", spec.resourceClaim %q: %w`, pod.Namespace, pod.Name, podClaim.Name, ErrAPIUnsupported)
	}
}

// GroupClaimName looks up a template request in a PodGroup or CompositePodGroup.
// An absent entry is pending. A present entry with a nil name is an explicit
// decision to skip generation.
func GroupClaimName(statuses []schedulingapi.PodGroupResourceClaimStatus, name string) (*string, bool) {
	for _, status := range statuses {
		if status.Name == name {
			return status.ResourceClaimName, true
		}
	}
	return nil, false
}

// NameFromPodGroup returns the name of the ResourceClaim object that gets
// referenced by or created for the PodGroupResourceClaim. Three different
// results are possible:
//
//   - An error is returned when some field is not set as expected (either the
//     input is invalid or the API got extended and the library and the client
//     using it need to be updated) or the claim hasn't been created yet.
//
//     The error includes PodGroup and PodGroup claim name and the unexpected
//     field and is derived from one of the pre-defined errors in this package.
//
//   - A nil string pointer and no error when the ResourceClaim intentionally
//     didn't get created and the PodGroupResourceClaim can be ignored.
//
//   - A pointer to the name and no error when the ResourceClaim got created.
//     In this case the boolean determines whether IsForPodGroup must be called
//     after retrieving the ResourceClaim and before using it.
func NameFromPodGroup(podGroup *schedulingapi.PodGroup, podGroupClaim *schedulingapi.PodGroupResourceClaim) (name *string, mustCheckOwner bool, err error) {
	switch {
	case podGroupClaim.ResourceClaimName != nil:
		return podGroupClaim.ResourceClaimName, false, nil
	case podGroupClaim.ResourceClaimTemplateName != nil:
		if name, found := GroupClaimName(podGroup.Status.ResourceClaimStatuses, podGroupClaim.Name); found {
			return name, true, nil
		}
		return nil, false, fmt.Errorf("PodGroup %s/%s: %w", podGroup.Namespace, podGroup.Name, ErrClaimNotFound)
	default:
		return nil, false, fmt.Errorf("PodGroup %s/%s, spec.resourceClaim %s: %w", podGroup.Namespace, podGroup.Name, podGroupClaim.Name, ErrAPIUnsupported)
	}
}

// IsForPod checks that the ResourceClaim is the one that was created for the
// Pod or, if acceptPodGroupOwner is true, an ancestor group. Group owners should
// only be considered when the DRAWorkloadResourceClaims feature gate is
// enabled. It returns an error that is informative enough to be returned by the
// caller without adding further details about the Pod or ResourceClaim.
func IsForPod(pod *v1.Pod, claim *resourceapi.ResourceClaim, acceptPodGroupOwner bool) error {
	// Checking the namespaces is just a precaution. The caller should
	// never pass in a ResourceClaim that isn't from the same namespace as the
	// Pod.
	if claim.Namespace != pod.Namespace {
		return fmt.Errorf("ResourceClaim %s/%s is not in the same namespace as Pod %s/%s", claim.Namespace, claim.Name, pod.Namespace, pod.Name)
	}
	if !metav1.IsControlledBy(claim, pod) {
		if acceptPodGroupOwner && pod.Spec.SchedulingGroup != nil && pod.Spec.SchedulingGroup.PodGroupName != nil {
			if owner := metav1.GetControllerOfNoCopy(claim); owner != nil &&
				owner.Kind == "CompositePodGroup" && strings.HasPrefix(owner.APIVersion, schedulingAPIGroupPrefix) &&
				ptr.Equal(compositeClaimUID(pod, claim.Name), &owner.UID) {
				return nil
			}
			if !isForPodGroupByPod(pod, claim) {
				return fmt.Errorf("ResourceClaim %s/%s was not created for Pod %s/%s (neither Pod nor PodGroup %s is the owner)", claim.Namespace, claim.Name, pod.Namespace, pod.Name, *pod.Spec.SchedulingGroup.PodGroupName)
			}
			return nil
		}
		return fmt.Errorf("ResourceClaim %s/%s was not created for Pod %s/%s (Pod is not owner)", claim.Namespace, claim.Name, pod.Namespace, pod.Name)
	}
	return nil
}

// IsForPodGroup checks that the ResourceClaim is the one that
// was created for the PodGroup. It returns an error that is informative
// enough to be returned by the caller without adding further details
// about the Pod or ResourceClaim.
func IsForPodGroup(podGroup *schedulingapi.PodGroup, claim *resourceapi.ResourceClaim) error {
	// Checking the namespaces is just a precaution. The caller should
	// never pass in a ResourceClaim that isn't from the same namespace as the
	// Pod.
	if claim.Namespace != podGroup.Namespace {
		return fmt.Errorf("ResourceClaim %s/%s is not in the same namespace as PodGroup %s/%s", claim.Namespace, claim.Name, podGroup.Namespace, podGroup.Name)
	}
	if !metav1.IsControlledBy(claim, podGroup) {
		return fmt.Errorf("ResourceClaim %s/%s was not created for PodGroup %s/%s (PodGroup is not owner)", claim.Namespace, claim.Name, podGroup.Namespace, podGroup.Name)
	}
	return nil
}

// isForPodGroupByPod performs the same function as [IsForPodGroup] by checking
// for the API group, kind, and name of the PodGroup in the claim's
// Status.ReservedFor instead of its UID, which is not known to the Pod.
func isForPodGroupByPod(pod *v1.Pod, claim *resourceapi.ResourceClaim) bool {
	if pod.Spec.SchedulingGroup == nil || pod.Spec.SchedulingGroup.PodGroupName == nil {
		return false
	}
	controller := metav1.GetControllerOfNoCopy(claim)
	return controller != nil &&
		controller.Name == *pod.Spec.SchedulingGroup.PodGroupName &&
		controller.Kind == "PodGroup" &&
		// The version component of the APIVersion is ignored because that
		// may change. The group component is still checked.
		strings.HasPrefix(controller.APIVersion, schedulingAPIGroupPrefix)
}

// IsReservedForPod checks the reservation for a Pod, including group
// reservations when DRAWorkloadResourceClaims is enabled. For an inherited
// claim the declaring group must hold the reservation: a reservation for
// just one Pod would end when that Pod exits.
func IsReservedForPod(pod *v1.Pod, claim *resourceapi.ResourceClaim, acceptPodGroupReservation bool) bool {
	if acceptPodGroupReservation {
		if uid := compositeClaimUID(pod, claim.Name); uid != nil {
			return slices.ContainsFunc(claim.Status.ReservedFor, func(consumer resourceapi.ResourceClaimConsumerReference) bool {
				return IsCompositeConsumer(consumer) && consumer.UID == *uid
			})
		}
	}
	for _, reserved := range claim.Status.ReservedFor {
		if reserved.UID == pod.UID {
			return true
		}
		// Pods don't know the UID of their PodGroup, so we check all the
		// other fields of the reservation that it does know.
		if acceptPodGroupReservation && reserved.APIGroup == schedulingapi.GroupName &&
			reserved.Resource == "podgroups" &&
			pod.Spec.SchedulingGroup != nil &&
			pod.Spec.SchedulingGroup.PodGroupName != nil &&
			reserved.Name == *pod.Spec.SchedulingGroup.PodGroupName {
			return true
		}
	}
	return false
}

// A group name alone cannot distinguish a replacement group.
func compositeClaimUID(pod *v1.Pod, claimName string) *types.UID {
	if pod.Spec.SchedulingGroup == nil || pod.Spec.SchedulingGroup.PodGroupName == nil {
		return nil
	}
	for _, status := range pod.Status.ResourceClaimStatuses {
		if status.CompositePodGroupUID != nil && status.ResourceClaimName != nil && *status.ResourceClaimName == claimName {
			return status.CompositePodGroupUID
		}
	}
	return nil
}

// ResolveBinding resolves a Pod claim against the leaf PodGroup and its
// ancestors. A non-nil status must be published on the Pod before the
// scheduler can bind it. A missing ancestor is an error, not permission
// to instantiate a private claim.
func ResolveBinding(pod *v1.Pod, podGroup *schedulingapi.PodGroup, claim *v1.PodResourceClaim, get func(namespace, name string) (*schedulingapi.CompositePodGroup, error)) (resourceapi.ResourceClaimConsumerReference, *v1.PodResourceClaimStatus, error) {
	consumer, err := BindTo(pod, podGroup, claim)
	if err != nil {
		return consumer, nil, err
	}
	group, err := compositeClaimOwner(podGroup, claim, get)
	if err != nil {
		return consumer, nil, err
	}
	if group == nil {
		for _, status := range pod.Status.ResourceClaimStatuses {
			if status.Name == claim.Name && status.CompositePodGroupUID != nil {
				return consumer, nil, fmt.Errorf("Pod %s/%s claim %q: %w", pod.Namespace, pod.Name, claim.Name, ErrStaleCompositeClaim)
			}
		}
		return consumer, nil, nil
	}
	consumer = CompositeConsumer(group)
	name, uid := claim.ResourceClaimName, &group.UID
	if name == nil {
		var found bool
		name, found = GroupClaimName(group.Status.ResourceClaimStatuses, claim.Name)
		if !found {
			return consumer, nil, fmt.Errorf("CompositePodGroup %s/%s claim %q: %w", group.Namespace, group.Name, claim.Name, ErrClaimNotFound)
		}
		if name == nil {
			uid = nil // Skipped templates have no reservation.
		}
	}
	for _, status := range pod.Status.ResourceClaimStatuses {
		if status.Name == claim.Name && ptr.Equal(status.ResourceClaimName, name) && ptr.Equal(status.CompositePodGroupUID, uid) {
			return consumer, nil, nil
		}
	}
	return consumer, &v1.PodResourceClaimStatus{Name: claim.Name, ResourceClaimName: name, CompositePodGroupUID: uid}, nil
}

// compositeClaimOwner resolves a Pod's claim against its group hierarchy.
// A declaration shadows the same name further up the tree, even if the
// source differs. A missing ancestor must not cause a private allocation.
func compositeClaimOwner(podGroup *schedulingapi.PodGroup, claim *v1.PodResourceClaim, get func(namespace, name string) (*schedulingapi.CompositePodGroup, error)) (*schedulingapi.CompositePodGroup, error) {
	if podGroup == nil || podGroup.Spec.ParentCompositePodGroupName == nil {
		return nil, nil
	}
	for _, local := range podGroup.Spec.ResourceClaims {
		if local.Name == claim.Name {
			return nil, nil
		}
	}
	parent := podGroup.Spec.ParentCompositePodGroupName
	for depth := 1; parent != nil; depth++ {
		if depth >= schedulingapi.WorkloadMaxTreeDepth {
			return nil, fmt.Errorf("PodGroup %s/%s exceeds the maximum hierarchy depth", podGroup.Namespace, podGroup.Name)
		}
		group, err := get(podGroup.Namespace, *parent)
		if err != nil {
			return nil, err
		}
		if group.DeletionTimestamp != nil {
			return nil, fmt.Errorf("CompositePodGroup %s/%s is being deleted", group.Namespace, group.Name)
		}
		for _, declared := range group.Spec.ResourceClaims {
			if declared.Name != claim.Name {
				continue
			}
			if ptr.Equal(declared.ResourceClaimName, claim.ResourceClaimName) &&
				ptr.Equal(declared.ResourceClaimTemplateName, claim.ResourceClaimTemplateName) {
				return group, nil
			}
			return nil, nil
		}
		parent = group.Spec.ParentCompositePodGroupName
	}
	return nil, nil
}

// IsCompositeConsumer reports whether a reservation belongs to a CompositePodGroup.
func IsCompositeConsumer(consumer resourceapi.ResourceClaimConsumerReference) bool {
	return consumer.APIGroup == schedulingapi.GroupName && consumer.Resource == "compositepodgroups"
}

// CompositeConsumer returns the single reservation shared by the subtree.
func CompositeConsumer(group *schedulingapi.CompositePodGroup) resourceapi.ResourceClaimConsumerReference {
	return resourceapi.ResourceClaimConsumerReference{
		APIGroup: schedulingapi.GroupName,
		Resource: "compositepodgroups",
		Name:     group.Name,
		UID:      group.UID,
	}
}

// CanBeReserved checks whether the claim could be reserved for another object.
func CanBeReserved(claim *resourceapi.ResourceClaim) bool {
	// Currently no restrictions on sharing...
	return true
}

// BindTo constructs a consumer reference for the claim that refers to the
// object to which the claim should be bound. When the PodResourceClaim Name,
// ResourceClaimName, and ResourceClaimTemplateName match those of one of the
// PodGroup's PodGroupResourceClaims, the claim is bound to the PodGroup.
// Otherwise, the claim is bound to the Pod. The podGroup parameter should only
// be non-nil when the DRAWorkloadResourceClaims feature gate is enabled.
func BindTo(pod *v1.Pod, podGroup *schedulingapi.PodGroup, podClaim *v1.PodResourceClaim) (resourceapi.ResourceClaimConsumerReference, error) {
	if podClaim.ResourceClaimName == nil &&
		podClaim.ResourceClaimTemplateName == nil {
		return resourceapi.ResourceClaimConsumerReference{}, fmt.Errorf("Pod %s/%s claim %s: %w", pod.Namespace, pod.Name, podClaim.Name, ErrAPIUnsupported)
	}
	if podGroup != nil {
		if err := podMatchesPodGroup(pod, podGroup); err != nil {
			return resourceapi.ResourceClaimConsumerReference{}, err
		}
		for _, podGroupClaim := range podGroup.Spec.ResourceClaims {
			if podGroupClaim.ResourceClaimName == nil &&
				podGroupClaim.ResourceClaimTemplateName == nil {
				return resourceapi.ResourceClaimConsumerReference{}, fmt.Errorf("PodGroup %s/%s claim %s: %w", podGroup.Namespace, podGroup.Name, podGroupClaim.Name, ErrAPIUnsupported)
			}
			if podGroupClaim.Name == podClaim.Name &&
				ptr.Equal(podGroupClaim.ResourceClaimName, podClaim.ResourceClaimName) &&
				ptr.Equal(podGroupClaim.ResourceClaimTemplateName, podClaim.ResourceClaimTemplateName) {
				return resourceapi.ResourceClaimConsumerReference{
					APIGroup: schedulingapi.GroupName,
					Resource: "podgroups",
					Name:     podGroup.Name,
					UID:      podGroup.UID,
				}, nil
			}
		}
	}
	return resourceapi.ResourceClaimConsumerReference{
		APIGroup: v1.GroupName,
		Resource: "pods",
		Name:     pod.Name,
		UID:      pod.UID,
	}, nil
}

// BaseRequestRef returns the request name if the reference is to a top-level
// request and the name of the parent request if the reference is to a subrequest.
func BaseRequestRef(requestRef string) string {
	segments := strings.Split(requestRef, "/")
	return segments[0]
}

// CreateSubRequestRef combines the names from a request and a subrequest into
// a reference to the subrequest.
func CreateSubRequestRef(requestName, subRequestName string) string {
	return fmt.Sprintf("%s/%s", requestName, subRequestName)
}

// IsSubRequestRef checks if the provided reference is to a subrequest and returns
// true if it is. Otherwise it returns false.
func IsSubRequestRef(requestRef string) bool {
	segments := strings.Split(requestRef, "/")
	return len(segments) == 2
}

// ConfigForResult returns the configs that are applicable to device
// allocated for the provided result.
func ConfigForResult(deviceConfigurations []resourceapi.DeviceAllocationConfiguration, result resourceapi.DeviceRequestAllocationResult) []resourceapi.DeviceAllocationConfiguration {
	var configs []resourceapi.DeviceAllocationConfiguration
	for _, deviceConfiguration := range deviceConfigurations {
		if deviceConfiguration.Opaque != nil &&
			isMatch(deviceConfiguration.Requests, result.Request) {
			configs = append(configs, deviceConfiguration)
		}
	}
	return configs
}

func isMatch(requests []string, requestRef string) bool {
	if len(requests) == 0 {
		return true
	}

	if slices.Contains(requests, requestRef) {
		return true
	}

	baseRequestRef := BaseRequestRef(requestRef)
	return slices.Contains(requests, baseRequestRef)
}

func podMatchesPodGroup(pod *v1.Pod, podGroup *schedulingapi.PodGroup) error {
	if pod.Spec.SchedulingGroup == nil || pod.Spec.SchedulingGroup.PodGroupName == nil {
		return fmt.Errorf("Pod %s/%s does not belong to a PodGroup", pod.Namespace, pod.Name)
	}
	if schedGroupPodGroup := *pod.Spec.SchedulingGroup.PodGroupName; pod.Namespace != podGroup.Namespace || schedGroupPodGroup != podGroup.Name {
		return fmt.Errorf("Pod %s/%s belongs to PodGroup %s/%s, not PodGroup %s/%s", pod.Namespace, pod.Name, pod.Namespace, schedGroupPodGroup, podGroup.Namespace, podGroup.Name)
	}
	return nil
}
