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

package resourceclaim

import (
	"context"
	"fmt"

	resourceapi "k8s.io/api/resource/v1"
	schedulingapi "k8s.io/api/scheduling/v1beta1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/util/runtime"
	schedulingapply "k8s.io/client-go/applyconfigurations/scheduling/v1beta1"
	"k8s.io/dynamic-resource-allocation/resourceclaim"
	"k8s.io/klog/v2"
)

func (ec *Controller) getComposite(namespace, name string) (*schedulingapi.CompositePodGroup, error) {
	if ec.compositeLister == nil {
		return nil, nonRetryableError{fmt.Errorf("cannot resolve claims of CompositePodGroup %s/%s when CompositePodGroup is disabled", namespace, name)}
	}
	return ec.compositeLister.CompositePodGroups(namespace).Get(name)
}

const groupParentIndex = "parentCompositePodGroup"

func groupParentIndexFunc(obj any) ([]string, error) {
	var namespace string
	var parent *string
	switch group := obj.(type) {
	case *schedulingapi.CompositePodGroup:
		namespace, parent = group.Namespace, group.Spec.ParentCompositePodGroupName
	case *schedulingapi.PodGroup:
		namespace, parent = group.Namespace, group.Spec.ParentCompositePodGroupName
	}
	if parent == nil {
		return nil, nil
	}
	return []string{namespace + "/" + *parent}, nil
}

func (ec *Controller) enqueueComposite(logger klog.Logger, group *schedulingapi.CompositePodGroup) {
	for _, claim := range group.Spec.ResourceClaims {
		if claim.ResourceClaimTemplateName != nil {
			ec.queue.Add(compositeKeyPrefix + group.Namespace + "/" + group.Name)
			break
		}
	}
	ec.enqueueDescendants(logger, group, 1)
}

// A Pod waiting on a generated claim is not indexed by its name yet. Walk
// only this subtree, even when many groups share the same template.
func (ec *Controller) enqueueDescendants(logger klog.Logger, group *schedulingapi.CompositePodGroup, depth int) {
	if depth >= schedulingapi.WorkloadMaxTreeDepth {
		return
	}
	key := group.Namespace + "/" + group.Name
	leaves, err := ec.podGroupIndexer.ByIndex(groupParentIndex, key)
	if err != nil {
		runtime.HandleErrorWithLogger(logger, err, "Unable to list child PodGroups", "compositePodGroup", klog.KObj(group))
		return
	}
	for _, leaf := range leaves {
		ec.enqueueGroupMembers(logger, leaf.(*schedulingapi.PodGroup))
	}
	children, err := ec.compositeIndexer.ByIndex(groupParentIndex, key)
	if err != nil {
		runtime.HandleErrorWithLogger(logger, err, "Unable to list child CompositePodGroups", "compositePodGroup", klog.KObj(group))
		return
	}
	for _, child := range children {
		ec.enqueueDescendants(logger, child.(*schedulingapi.CompositePodGroup), depth+1)
	}
}

func (ec *Controller) deleteComposite(group *schedulingapi.CompositePodGroup) {
	ec.deletedObjects.Add(group.UID)
	for _, claim := range group.Spec.ResourceClaims {
		if claim.ResourceClaimName != nil {
			ec.queue.Add(claimKeyPrefix + group.Namespace + "/" + *claim.ResourceClaimName)
		}
	}
	for _, status := range group.Status.ResourceClaimStatuses {
		if status.ResourceClaimName != nil {
			ec.queue.Add(claimKeyPrefix + group.Namespace + "/" + *status.ResourceClaimName)
		}
	}
}

// syncComposite serializes template instantiation on the declaring group, even
// when Pods in different branches start concurrently.
func (ec *Controller) syncComposite(ctx context.Context, namespace, name string) error {
	group, err := ec.getComposite(namespace, name)
	if apierrors.IsNotFound(err) {
		return nil
	}
	if err != nil {
		return err
	}
	if group.DeletionTimestamp != nil {
		return nil
	}

	status := schedulingapply.CompositePodGroupStatus()
	changed := false
	for _, declared := range group.Spec.ResourceClaims {
		if declared.ResourceClaimTemplateName == nil {
			continue
		}
		claimName, resolved := resourceclaim.GroupClaimName(group.Status.ResourceClaimStatuses, declared.Name)
		if claimName != nil {
			resolved, err = ec.claimExists(ctx, namespace, *claimName, func(claim *resourceapi.ResourceClaim) bool {
				return metav1.IsControlledBy(claim, group)
			})
			if err != nil {
				return err
			}
		}
		if !resolved {
			claim, err := ec.ensureGroupClaim(ctx, group, "CompositePodGroup", declared)
			if err != nil {
				return fmt.Errorf("CompositePodGroup %s/%s claim %q: %w", namespace, name, declared.Name, err)
			}
			claimName = &claim.Name
			changed = true
		}
		entry := schedulingapply.PodGroupResourceClaimStatus().WithName(declared.Name)
		if claimName != nil {
			entry.WithResourceClaimName(*claimName)
		}
		status.WithResourceClaimStatuses(entry)
	}
	if !changed {
		return nil
	}
	apply := schedulingapply.CompositePodGroup(name, namespace).WithUID(group.UID).WithStatus(status)
	_, err = ec.kubeClient.SchedulingV1beta1().CompositePodGroups(namespace).ApplyStatus(ctx, apply, metav1.ApplyOptions{FieldManager: fieldManager, Force: true})
	return err
}
