/*
Copyright 2016 The Kubernetes Authors.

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

package deployment

import (
	"context"
	"fmt"
	"maps"
	"slices"
	"sort"
	"strconv"

	apps "k8s.io/api/apps/v1"
	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/util/validation"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	workloadbuilder "k8s.io/component-helpers/scheduling/schedulingv1/workloadbuilder"
	"k8s.io/klog/v2"
	apischeduling "k8s.io/kubernetes/pkg/apis/scheduling"
	"k8s.io/kubernetes/pkg/controller"
	deploymentutil "k8s.io/kubernetes/pkg/controller/deployment/util"
	"k8s.io/kubernetes/pkg/features"
	labelsutil "k8s.io/kubernetes/pkg/util/labels"
)

const (
	// replicaSetNameSeparator is the character used to separate deployment name from hash
	replicaSetNameSeparator = "-"
)

// syncStatusOnly only updates Deployments Status and doesn't take any mutating actions.
func (dc *DeploymentController) syncStatusOnly(ctx context.Context, d *apps.Deployment, rsList []*apps.ReplicaSet) error {
	newRS, oldRSs, updatedD, err := dc.resolveReplicaSetsAndSyncRevision(ctx, d, rsList, false)
	if err != nil {
		return err
	}

	var oneRS [1]*apps.ReplicaSet
	var allRSs []*apps.ReplicaSet
	if len(oldRSs) == 0 {
		oneRS[0] = newRS
		allRSs = oneRS[:]
	} else {
		allRSs = append(oldRSs, newRS)
	}
	return dc.syncDeploymentStatus(ctx, allRSs, newRS, updatedD)
}

// sync is responsible for reconciling deployments on scaling events or when they
// are paused.
func (dc *DeploymentController) sync(ctx context.Context, d *apps.Deployment, rsList []*apps.ReplicaSet) error {
	newRS, oldRSs, updatedD, err := dc.resolveReplicaSetsAndSyncRevision(ctx, d, rsList, false)
	if err != nil {
		return err
	}
	return dc.syncWithReplicaSets(ctx, updatedD, newRS, oldRSs)
}

func (dc *DeploymentController) syncWithReplicaSets(ctx context.Context, d *apps.Deployment, newRS *apps.ReplicaSet, oldRSs []*apps.ReplicaSet) error {
	if err := dc.scale(ctx, d, newRS, oldRSs); err != nil {
		// If we get an error while trying to scale, the deployment will be requeued
		// so we can abort this resync
		return err
	}

	// Clean up the deployment when it's paused and no rollback is in flight.
	if len(oldRSs) > 0 && d.Spec.Paused && getRollbackTo(d) == nil {
		if err := dc.cleanupDeployment(ctx, oldRSs, d); err != nil {
			return err
		}
	}

	var oneRS [1]*apps.ReplicaSet
	var allRSs []*apps.ReplicaSet
	if len(oldRSs) == 0 {
		oneRS[0] = newRS
		allRSs = oneRS[:]
	} else {
		allRSs = append(oldRSs, newRS)
	}
	return dc.syncDeploymentStatus(ctx, allRSs, newRS, d)
}

// checkPausedConditions checks if the given deployment is paused or not and adds an appropriate condition.
// These conditions are needed so that we won't accidentally report lack of progress for resumed deployments
// that were paused for longer than progressDeadlineSeconds.
func (dc *DeploymentController) checkPausedConditions(ctx context.Context, d *apps.Deployment) error {
	updatedD, err := dc.checkPausedConditionsWithCopy(ctx, d)
	if updatedD != d {
		d.Status = updatedD.Status
		if updatedD.ResourceVersion != "" {
			d.ResourceVersion = updatedD.ResourceVersion
		}
	}
	return err
}

func (dc *DeploymentController) checkPausedConditionsWithCopy(ctx context.Context, d *apps.Deployment) (*apps.Deployment, error) {
	if !deploymentutil.HasProgressDeadline(d) {
		return d, nil
	}
	cond := deploymentutil.FindDeploymentCondition(&d.Status, apps.DeploymentProgressing)
	if cond != nil && cond.Reason == deploymentutil.TimedOutReason {
		// If we have reported lack of progress, do not overwrite it with a paused condition.
		return d, nil
	}
	pausedCondExists := cond != nil && cond.Reason == deploymentutil.PausedDeployReason

	var condition *apps.DeploymentCondition
	if d.Spec.Paused && !pausedCondExists {
		condition = deploymentutil.NewDeploymentCondition(apps.DeploymentProgressing, v1.ConditionUnknown, deploymentutil.PausedDeployReason, "Deployment is paused")
	} else if !d.Spec.Paused && pausedCondExists {
		condition = deploymentutil.NewDeploymentCondition(apps.DeploymentProgressing, v1.ConditionUnknown, deploymentutil.ResumedDeployReason, "Deployment is resumed")
	}

	if condition == nil {
		return d, nil
	}

	dCopy := *d
	deploymentutil.SetDeploymentCondition(&dCopy.Status, *condition)
	updatedD, err := dc.client.AppsV1().Deployments(dCopy.Namespace).UpdateStatus(ctx, &dCopy, metav1.UpdateOptions{})
	if err != nil {
		return &dCopy, err
	}
	if updatedD != nil && updatedD.ResourceVersion != "" {
		dCopy.ResourceVersion = updatedD.ResourceVersion
	}
	return &dCopy, nil
}

// getAllReplicaSetsAndSyncRevision returns all the replica sets for the provided deployment (new and all old), with new RS's and deployment's revision updated.
//
// rsList should come from getReplicaSetsForDeployment(d).
//
//  1. Get all old RSes this deployment targets, and calculate the max revision number among them (maxOldV).
//  2. Get new RS this deployment targets (whose pod template matches deployment's), and update new RS's revision number to (maxOldV + 1),
//     only if its revision number is smaller than (maxOldV + 1). If this step failed, we'll update it in the next deployment sync loop.
//  3. Copy new RS's revision number to deployment (update deployment's revision). If this step failed, we'll update it in the next deployment sync loop.
//
// Note that currently the deployment controller is using caches to avoid querying the server for reads.
// This may lead to stale reads of replica sets, thus incorrect deployment status.
func (dc *DeploymentController) getAllReplicaSetsAndSyncRevision(ctx context.Context, d *apps.Deployment, rsList []*apps.ReplicaSet, createIfNotExisted bool) (*apps.ReplicaSet, []*apps.ReplicaSet, error) {
	newRS, allOldRSs, updatedD, err := dc.resolveReplicaSetsAndSyncRevision(ctx, d, rsList, createIfNotExisted)
	if err != nil {
		return nil, nil, err
	}
	if updatedD != d {
		d.Annotations = updatedD.Annotations
		d.Status = updatedD.Status
		if updatedD.ResourceVersion != "" {
			d.ResourceVersion = updatedD.ResourceVersion
		}
	}
	return newRS, allOldRSs, nil
}

func (dc *DeploymentController) resolveReplicaSetsAndSyncRevision(ctx context.Context, d *apps.Deployment, rsList []*apps.ReplicaSet, createIfNotExisted bool) (*apps.ReplicaSet, []*apps.ReplicaSet, *apps.Deployment, error) {
	existingNewRS, allOldRSs := deploymentutil.PartitionReplicaSets(d, rsList)

	// Get new replica set with the updated revision number
	newRS, updatedD, err := dc.syncNewReplicaSet(ctx, d, existingNewRS, allOldRSs, createIfNotExisted)
	if err != nil {
		return nil, nil, d, err
	}

	return newRS, allOldRSs, updatedD, nil
}

const (
	// limit revision history length to 100 element (~2000 chars)
	maxRevHistoryLengthInChars = 2000
)

// Returns a replica set that matches the intent of the given deployment. Returns nil if the new replica set doesn't exist yet.
// 1. Get existing new RS (the RS that the given deployment targets, whose pod template is the same as deployment's).
// 2. If there's existing new RS, update its revision number if it's smaller than (maxOldRevision + 1), where maxOldRevision is the max revision number among all old RSes.
// 3. If there's no existing new RS and createIfNotExisted is true, create one with appropriate revision number (maxOldRevision + 1) and replicas.
// Note that the pod-template-hash will be added to adopted RSes and pods.
func (dc *DeploymentController) getNewReplicaSet(ctx context.Context, d *apps.Deployment, rsList, oldRSs []*apps.ReplicaSet, createIfNotExisted bool) (*apps.ReplicaSet, error) {
	existingNewRS := deploymentutil.FindNewReplicaSet(d, rsList)
	newRS, updatedD, err := dc.syncNewReplicaSet(ctx, d, existingNewRS, oldRSs, createIfNotExisted)
	if updatedD != d {
		d.Annotations = updatedD.Annotations
		d.Status = updatedD.Status
		if updatedD.ResourceVersion != "" {
			d.ResourceVersion = updatedD.ResourceVersion
		}
	}
	return newRS, err
}

func (dc *DeploymentController) syncNewReplicaSet(ctx context.Context, d *apps.Deployment, existingNewRS *apps.ReplicaSet, oldRSs []*apps.ReplicaSet, createIfNotExisted bool) (*apps.ReplicaSet, *apps.Deployment, error) {
	if existingNewRS == nil && !createIfNotExisted {
		return nil, d, nil
	}

	logger := klog.FromContext(ctx)

	// Calculate the max revision number among all old RSes
	var maxOldRevision int64
	if len(oldRSs) > 0 {
		maxOldRevision = deploymentutil.MaxRevision(logger, oldRSs)
	}
	newRevisionInt := maxOldRevision + 1

	// Latest replica set exists. We need to sync its annotations (includes copying all but
	// annotationsToSkip from the parent deployment, and update revision, desiredReplicas,
	// and maxReplicas) and also update the revision annotation in the deployment with the
	// latest revision.
	if existingNewRS != nil {
		annotationsNeedUpdate := deploymentutil.NewReplicaSetAnnotationsNeedUpdate(d, existingNewRS, newRevisionInt)
		minReadySecondsNeedsUpdate := existingNewRS.Spec.MinReadySeconds != d.Spec.MinReadySeconds
		if annotationsNeedUpdate || minReadySecondsNeedsUpdate {
			rsCopy := *existingNewRS
			annotationsUpdated := false
			if annotationsNeedUpdate {
				if existingNewRS.Annotations != nil {
					rsCopy.Annotations = maps.Clone(existingNewRS.Annotations)
				}
				newRevision := strconv.FormatInt(newRevisionInt, 10)
				annotationsUpdated = deploymentutil.SetNewReplicaSetAnnotations(ctx, d, &rsCopy, newRevision, true, maxRevHistoryLengthInChars)
			}
			if annotationsUpdated || minReadySecondsNeedsUpdate {
				rsCopy.Spec.MinReadySeconds = d.Spec.MinReadySeconds
				updatedRS, err := dc.client.AppsV1().ReplicaSets(rsCopy.ObjectMeta.Namespace).Update(ctx, &rsCopy, metav1.UpdateOptions{})
				return updatedRS, d, err
			}
		}

		// Should use the revision in existingNewRS's annotation, since it set by before
		rsRevision := existingNewRS.Annotations[deploymentutil.RevisionAnnotation]
		revisionNeedsUpdate := d.Annotations[deploymentutil.RevisionAnnotation] != rsRevision
		// If no other Progressing condition has been recorded and we need to estimate the progress
		// of this deployment then it is likely that old users started caring about progress. In that
		// case we need to take into account the first time we noticed their new replica set.
		condNeedsUpdate := deploymentutil.HasProgressDeadline(d) && deploymentutil.FindDeploymentCondition(&d.Status, apps.DeploymentProgressing) == nil

		if revisionNeedsUpdate || condNeedsUpdate {
			dCopy := *d
			if revisionNeedsUpdate {
				if d.Annotations != nil {
					dCopy.Annotations = maps.Clone(d.Annotations)
				} else {
					dCopy.Annotations = make(map[string]string, 1)
				}
				dCopy.Annotations[deploymentutil.RevisionAnnotation] = rsRevision
			}
			if condNeedsUpdate {
				msg := fmt.Sprintf("Found new replica set %q", existingNewRS.Name)
				condition := deploymentutil.NewDeploymentCondition(apps.DeploymentProgressing, v1.ConditionTrue, deploymentutil.FoundNewRSReason, msg)
				deploymentutil.SetDeploymentCondition(&dCopy.Status, *condition)
			}
			updatedD, err := dc.client.AppsV1().Deployments(dCopy.Namespace).UpdateStatus(ctx, &dCopy, metav1.UpdateOptions{})
			if err != nil {
				return nil, &dCopy, err
			}
			if updatedD != nil && updatedD.ResourceVersion != "" {
				dCopy.ResourceVersion = updatedD.ResourceVersion
			}
			return existingNewRS, &dCopy, nil
		}
		return existingNewRS, d, nil
	}

	// Calculate revision number for this new replica set
	newRevision := strconv.FormatInt(newRevisionInt, 10)

	// new ReplicaSet does not exist, create one.
	// Shallow copy is safe: ComputeHash is read-only and Labels is replaced below with a fresh clone.
	newRSTemplate := d.Spec.Template
	podTemplateSpecHash := controller.ComputeHash(&newRSTemplate, d.Status.CollisionCount)
	newRSTemplate.Labels = labelsutil.CloneAndAddLabel(d.Spec.Template.Labels, apps.DefaultDeploymentUniqueLabelKey, podTemplateSpecHash)
	// Add podTemplateHash label to selector.
	newRSSelector := labelsutil.CloneSelectorAndAddLabel(d.Spec.Selector, apps.DefaultDeploymentUniqueLabelKey, podTemplateSpecHash)

	// Create new ReplicaSet
	newRS := apps.ReplicaSet{
		ObjectMeta: metav1.ObjectMeta{
			// Make the name deterministic, to ensure idempotence
			Name:            generateReplicaSetName(d.Name, podTemplateSpecHash),
			Namespace:       d.Namespace,
			OwnerReferences: []metav1.OwnerReference{*metav1.NewControllerRef(d, controllerKind)},
			Labels:          newRSTemplate.Labels,
		},
		Spec: apps.ReplicaSetSpec{
			Replicas:        new(int32),
			MinReadySeconds: d.Spec.MinReadySeconds,
			Selector:        newRSSelector,
			Template:        newRSTemplate,
		},
	}
	var oneRS [1]*apps.ReplicaSet
	var allRSs []*apps.ReplicaSet
	if len(oldRSs) == 0 {
		oneRS[0] = &newRS
		allRSs = oneRS[:]
	} else {
		allRSs = append(oldRSs, &newRS)
	}
	newReplicasCount, err := deploymentutil.NewRSNewReplicas(d, allRSs, &newRS)
	if err != nil {
		return nil, d, err
	}

	*(newRS.Spec.Replicas) = newReplicasCount
	// Set new replica set's annotation
	deploymentutil.SetNewReplicaSetAnnotations(ctx, d, &newRS, newRevision, false, maxRevHistoryLengthInChars)
	// Stamp the new ReplicaSet with the owned or delegated Workload so the
	// ReplicaSet controller can find it by name and manage the runtime PodGroup.
	if shouldManageWorkloadForDeployment(d) {
		newRS.Annotations[apischeduling.WorkloadNameAnnotation] = workloadbuilder.GenerateWorkloadName(d.Name, d.UID)
		newRS.Annotations[apischeduling.GroupTemplateNameAnnotation] = podGroupTemplateName(d)
	} else if utilfeature.DefaultFeatureGate.Enabled(features.WorkloadWithDeployment) &&
		d.Spec.Template.Spec.SchedulingGroup == nil &&
		hasDelegatedPodGroup(d) {
		newRS.Annotations[apischeduling.WorkloadNameAnnotation] = d.Annotations[apischeduling.WorkloadNameAnnotation]
		newRS.Annotations[apischeduling.GroupTemplateNameAnnotation] = d.Annotations[apischeduling.GroupTemplateNameAnnotation]
	}
	// Create the new ReplicaSet. If it already exists, then we need to check for possible
	// hash collisions. If there is any other error, we need to report it in the status of
	// the Deployment.
	alreadyExists := false
	createdRS, err := dc.client.AppsV1().ReplicaSets(d.Namespace).Create(ctx, &newRS, metav1.CreateOptions{})
	switch {
	// We may end up hitting this due to a slow cache or a fast resync of the Deployment.
	case errors.IsAlreadyExists(err):
		alreadyExists = true

		// Fetch a copy of the ReplicaSet.
		rs, rsErr := dc.rsLister.ReplicaSets(newRS.Namespace).Get(newRS.Name)
		if rsErr != nil {
			return nil, d, rsErr
		}

		// If the Deployment owns the ReplicaSet and the ReplicaSet's PodTemplateSpec is semantically
		// deep equal to the PodTemplateSpec of the Deployment, it's the Deployment's new ReplicaSet.
		// Otherwise, this is a hash collision and we need to increment the collisionCount field in
		// the status of the Deployment and requeue to try the creation in the next sync.
		controllerRef := metav1.GetControllerOfNoCopy(rs)
		if controllerRef != nil && controllerRef.UID == d.UID && deploymentutil.EqualIgnoreHash(&d.Spec.Template, &rs.Spec.Template) {
			createdRS = rs
			err = nil
			break
		}

		// Matching ReplicaSet is not equal - increment the collisionCount in the DeploymentStatus
		// and requeue the Deployment.
		dCopy := *d
		var preCollisionCount int32
		if d.Status.CollisionCount != nil {
			preCollisionCount = *d.Status.CollisionCount
		}
		nextCollisionCount := preCollisionCount + 1
		dCopy.Status.CollisionCount = &nextCollisionCount
		// Update the collisionCount for the Deployment and let it requeue by returning the original
		// error.
		_, dErr := dc.client.AppsV1().Deployments(dCopy.Namespace).UpdateStatus(ctx, &dCopy, metav1.UpdateOptions{})
		if dErr == nil {
			logger.V(2).Info("Found a hash collision for deployment - bumping collisionCount to resolve it", "deployment", klog.KObj(&dCopy), "oldCollisionCount", preCollisionCount, "newCollisionCount", nextCollisionCount)
		}
		return nil, &dCopy, err
	case errors.HasStatusCause(err, v1.NamespaceTerminatingCause):
		// if the namespace is terminating, all subsequent creates will fail and we can safely do nothing
		return nil, d, err
	case err != nil:
		msg := fmt.Sprintf("Failed to create new replica set %q: %v", newRS.Name, err)
		if deploymentutil.HasProgressDeadline(d) {
			dCopy := *d
			cond := deploymentutil.NewDeploymentCondition(apps.DeploymentProgressing, v1.ConditionFalse, deploymentutil.FailedRSCreateReason, msg)
			deploymentutil.SetDeploymentCondition(&dCopy.Status, *cond)
			// We don't really care about this error at this point, since we have a bigger issue to report.
			// TODO: Identify which errors are permanent and switch DeploymentIsFailed to take into account
			// these reasons as well. Related issue: https://github.com/kubernetes/kubernetes/issues/18568
			_, _ = dc.client.AppsV1().Deployments(dCopy.Namespace).UpdateStatus(ctx, &dCopy, metav1.UpdateOptions{})
			dc.eventRecorder.Eventf(&dCopy, v1.EventTypeWarning, deploymentutil.FailedRSCreateReason, "%s", msg)
			return nil, &dCopy, err
		}
		dc.eventRecorder.Eventf(d, v1.EventTypeWarning, deploymentutil.FailedRSCreateReason, "%s", msg)
		return nil, d, err
	}
	if !alreadyExists && newReplicasCount > 0 {
		dc.eventRecorder.Eventf(d, v1.EventTypeNormal, "ScalingReplicaSet", "Scaled up replica set %s from 0 to %d", createdRS.Name, newReplicasCount)
	}

	revisionNeedsUpdate := d.Annotations[deploymentutil.RevisionAnnotation] != newRevision
	condNeedsUpdate := !alreadyExists && deploymentutil.HasProgressDeadline(d)
	if revisionNeedsUpdate || condNeedsUpdate {
		dCopy := *d
		if revisionNeedsUpdate {
			if d.Annotations != nil {
				dCopy.Annotations = maps.Clone(d.Annotations)
			} else {
				dCopy.Annotations = make(map[string]string, 1)
			}
			dCopy.Annotations[deploymentutil.RevisionAnnotation] = newRevision
		}
		if condNeedsUpdate {
			msg := fmt.Sprintf("Created new replica set %q", createdRS.Name)
			condition := deploymentutil.NewDeploymentCondition(apps.DeploymentProgressing, v1.ConditionTrue, deploymentutil.NewReplicaSetReason, msg)
			deploymentutil.SetDeploymentCondition(&dCopy.Status, *condition)
		}
		updatedD, updateErr := dc.client.AppsV1().Deployments(dCopy.Namespace).UpdateStatus(ctx, &dCopy, metav1.UpdateOptions{})
		if updateErr != nil {
			return createdRS, &dCopy, updateErr
		}
		if updatedD != nil && updatedD.ResourceVersion != "" {
			dCopy.ResourceVersion = updatedD.ResourceVersion
		}
		return createdRS, &dCopy, nil
	}
	return createdRS, d, nil
}

// scale scales proportionally in order to mitigate risk. Otherwise, scaling up can increase the size
// of the new replica set and scaling down can decrease the sizes of the old ones, both of which would
// have the effect of hastening the rollout progress, which could produce a higher proportion of unavailable
// replicas in the event of a problem with the rolled out template. Should run only on scaling events or
// when a deployment is paused and not during the normal rollout process.
func (dc *DeploymentController) scale(ctx context.Context, deployment *apps.Deployment, newRS *apps.ReplicaSet, oldRSs []*apps.ReplicaSet) error {
	// If there is only one active replica set then we should scale that up to the full count of the
	// deployment. If there is no active replica set, then we should scale up the newest replica set.
	if activeOrLatest := deploymentutil.FindActiveOrLatest(newRS, oldRSs); activeOrLatest != nil {
		if *(activeOrLatest.Spec.Replicas) == *(deployment.Spec.Replicas) {
			return nil
		}
		_, _, err := dc.scaleReplicaSet(ctx, activeOrLatest, *(deployment.Spec.Replicas), deployment, false)
		return err
	}

	// If the new replica set is saturated, old replica sets should be fully scaled down.
	// This case handles replica set adoption during a saturated new replica set.
	if deploymentutil.IsSaturated(deployment, newRS) {
		for _, old := range controller.FilterActiveReplicaSets(oldRSs) {
			if _, _, err := dc.scaleReplicaSet(ctx, old, 0, deployment, false); err != nil {
				return err
			}
		}
		return nil
	}

	// There are old replica sets with pods and the new replica set is not saturated.
	// We need to proportionally scale all replica sets (new and old) in case of a
	// rolling deployment.
	if deploymentutil.IsRollingUpdate(deployment) {
		allRSs := controller.FilterActiveReplicaSets(append(oldRSs, newRS))
		allRSsReplicas := deploymentutil.GetReplicaCountForReplicaSets(allRSs)

		allowedSize := int32(0)
		if *(deployment.Spec.Replicas) > 0 {
			allowedSize = *(deployment.Spec.Replicas) + deploymentutil.MaxSurgeForDeployment(deployment)
		}

		// Number of additional replicas that can be either added or removed from the total
		// replicas count. These replicas should be distributed proportionally to the active
		// replica sets.
		deploymentReplicasToAdd := allowedSize - allRSsReplicas

		// The additional replicas should be distributed proportionally amongst the active
		// replica sets from the larger to the smaller in size replica set. Scaling direction
		// drives what happens in case we are trying to scale replica sets of the same size.
		// In such a case when scaling up, we should scale up newer replica sets first, and
		// when scaling down, we should scale down older replica sets first.
		switch {
		case deploymentReplicasToAdd > 0:
			sort.Sort(controller.ReplicaSetsBySizeNewer(allRSs))

		case deploymentReplicasToAdd < 0:
			sort.Sort(controller.ReplicaSetsBySizeOlder(allRSs))
		}

		// Iterate over all active replica sets and estimate proportions for each of them.
		// The absolute value of deploymentReplicasAdded should never exceed the absolute
		// value of deploymentReplicasToAdd.
		deploymentReplicasAdded := int32(0)
		nameToSize := make(map[string]int32)
		logger := klog.FromContext(ctx)
		for i := range allRSs {
			rs := allRSs[i]

			// Estimate proportions if we have replicas to add, otherwise simply populate
			// nameToSize with the current sizes for each replica set.
			if deploymentReplicasToAdd != 0 {
				proportion := deploymentutil.GetReplicaSetProportion(logger, rs, *deployment, deploymentReplicasToAdd, deploymentReplicasAdded)

				nameToSize[rs.Name] = *(rs.Spec.Replicas) + proportion
				deploymentReplicasAdded += proportion
			} else {
				nameToSize[rs.Name] = *(rs.Spec.Replicas)
			}
		}

		// Update all replica sets
		for i := range allRSs {
			rs := allRSs[i]

			// Add/remove any leftovers to the largest replica set.
			if i == 0 && deploymentReplicasToAdd != 0 {
				leftover := deploymentReplicasToAdd - deploymentReplicasAdded
				nameToSize[rs.Name] = nameToSize[rs.Name] + leftover
				if nameToSize[rs.Name] < 0 {
					nameToSize[rs.Name] = 0
				}
			}

			if _, _, err := dc.scaleReplicaSet(ctx, rs, nameToSize[rs.Name], deployment, true); err != nil {
				// Return as soon as we fail, the deployment is requeued
				return err
			}
		}
	}
	return nil
}

// scaleReplicaSet acts in two modes:
//  1. lazy update - when forceUpdate is false, it will only act when the replicas
//     where changed;
//  2. normal - either replicaset annotations (DesiredReplicasAnnotation and
//     MaxReplicasAnnotation) require an update or the replicas have changed.
func (dc *DeploymentController) scaleReplicaSet(ctx context.Context, rs *apps.ReplicaSet, newScale int32, deployment *apps.Deployment, forceUpdate bool) (bool, *apps.ReplicaSet, error) {
	// Don't scale, unless it's a forced update or the replicas actually differ
	if !forceUpdate && *(rs.Spec.Replicas) == newScale {
		return false, rs, nil
	}

	sizeNeedsUpdate := *(rs.Spec.Replicas) != newScale
	desiredReplicas := *(deployment.Spec.Replicas)
	maxReplicas := desiredReplicas + deploymentutil.MaxSurgeForDeployment(deployment)
	annotationsNeedUpdate := deploymentutil.ReplicasAnnotationsNeedUpdate(rs, desiredReplicas, maxReplicas)

	scaled := false
	var err error
	if sizeNeedsUpdate || annotationsNeedUpdate {
		oldScale := *(rs.Spec.Replicas)
		rsCopy := *rs
		newScaleCopy := newScale
		rsCopy.Spec.Replicas = &newScaleCopy
		if rs.Annotations != nil {
			rsCopy.Annotations = maps.Clone(rs.Annotations)
		}
		deploymentutil.SetReplicasAnnotations(&rsCopy, desiredReplicas, maxReplicas)
		rs, err = dc.client.AppsV1().ReplicaSets(rsCopy.Namespace).Update(ctx, &rsCopy, metav1.UpdateOptions{})
		if err == nil && sizeNeedsUpdate {
			var scalingOperation string
			if oldScale < newScale {
				scalingOperation = "up"
			} else {
				scalingOperation = "down"
			}
			scaled = true
			dc.eventRecorder.Eventf(deployment, v1.EventTypeNormal, "ScalingReplicaSet", "Scaled %s replica set %s from %d to %d", scalingOperation, rs.Name, oldScale, newScale)
		}
	}
	return scaled, rs, err
}

// cleanupDeployment is responsible for cleaning up a deployment ie. retains all but the latest N old replica sets
// where N=d.Spec.RevisionHistoryLimit. Old replica sets are older versions of the podtemplate of a deployment kept
// around by default 1) for historical reasons and 2) for the ability to rollback a deployment.
func (dc *DeploymentController) cleanupDeployment(ctx context.Context, oldRSs []*apps.ReplicaSet, deployment *apps.Deployment) error {
	logger := klog.FromContext(ctx)
	if !deploymentutil.HasRevisionHistoryLimit(deployment) {
		return nil
	}

	// Avoid deleting replica set with deletion timestamp set
	aliveFilter := func(rs *apps.ReplicaSet) bool {
		return rs != nil && rs.ObjectMeta.DeletionTimestamp == nil
	}
	cleanableRSes := controller.FilterReplicaSets(oldRSs, aliveFilter)

	diff := int32(len(cleanableRSes)) - *deployment.Spec.RevisionHistoryLimit
	if diff <= 0 {
		return nil
	}

	sort.Sort(deploymentutil.ReplicaSetsByRevision(cleanableRSes))
	logger.V(4).Info("Looking to cleanup old replica sets for deployment", "deployment", klog.KObj(deployment))

	for i := int32(0); i < diff; i++ {
		rs := cleanableRSes[i]
		// Avoid delete replica set with non-zero replica counts
		if rs.Status.Replicas != 0 || *(rs.Spec.Replicas) != 0 || rs.Generation > rs.Status.ObservedGeneration || rs.DeletionTimestamp != nil {
			continue
		}
		logger.V(4).Info("Trying to cleanup replica set for deployment", "replicaSet", klog.KObj(rs), "deployment", klog.KObj(deployment))
		if err := dc.client.AppsV1().ReplicaSets(rs.Namespace).Delete(ctx, rs.Name, metav1.DeleteOptions{}); err != nil && !errors.IsNotFound(err) {
			// Return error instead of aggregating and continuing DELETEs on the theory
			// that we may be overloading the api server.
			return err
		}
	}

	return nil
}

func int32PtrEqual(a, b *int32) bool {
	if a == b {
		return true
	}
	if a == nil || b == nil {
		return false
	}
	return *a == *b
}

func deploymentStatusEqual(a, b *apps.DeploymentStatus) bool {
	if a.ObservedGeneration != b.ObservedGeneration ||
		a.Replicas != b.Replicas ||
		a.UpdatedReplicas != b.UpdatedReplicas ||
		a.ReadyReplicas != b.ReadyReplicas ||
		a.AvailableReplicas != b.AvailableReplicas ||
		a.UnavailableReplicas != b.UnavailableReplicas {
		return false
	}
	if !int32PtrEqual(a.TerminatingReplicas, b.TerminatingReplicas) ||
		!int32PtrEqual(a.CollisionCount, b.CollisionCount) {
		return false
	}
	if (a.Conditions == nil) != (b.Conditions == nil) {
		return false
	}
	return slices.Equal(a.Conditions, b.Conditions)
}

// syncDeploymentStatus checks if the status is up-to-date and sync it if necessary
func (dc *DeploymentController) syncDeploymentStatus(ctx context.Context, allRSs []*apps.ReplicaSet, newRS *apps.ReplicaSet, d *apps.Deployment) error {
	newStatus := calculateStatus(allRSs, newRS, d)

	if deploymentStatusEqual(&d.Status, &newStatus) {
		return nil
	}

	dCopy := *d
	dCopy.Status = newStatus
	_, err := dc.client.AppsV1().Deployments(dCopy.Namespace).UpdateStatus(ctx, &dCopy, metav1.UpdateOptions{})
	return err
}

// calculateStatus calculates the latest status for the provided deployment by looking into the provided replica sets.
func calculateStatus(allRSs []*apps.ReplicaSet, newRS *apps.ReplicaSet, deployment *apps.Deployment) apps.DeploymentStatus {
	var availableReplicas, totalReplicas, actualReplicas, readyReplicas int32
	trackTerminating := utilfeature.DefaultFeatureGate.Enabled(features.DeploymentReplicaSetTerminatingReplicas)
	var terminatingReplicas int32
	terminatingValid := trackTerminating
	for _, rs := range allRSs {
		if rs == nil {
			continue
		}
		availableReplicas += rs.Status.AvailableReplicas
		totalReplicas += *(rs.Spec.Replicas)
		actualReplicas += rs.Status.Replicas
		readyReplicas += rs.Status.ReadyReplicas
		if terminatingValid {
			switch {
			case rs.Status.ObservedGeneration == 0 && rs.Status.TerminatingReplicas == nil:
				// Unsynced ReplicaSets don't contribute to TerminatingReplicas.
			case rs.Status.TerminatingReplicas == nil:
				terminatingValid = false
			default:
				terminatingReplicas += *rs.Status.TerminatingReplicas
			}
		}
	}

	unavailableReplicas := totalReplicas - availableReplicas
	// If unavailableReplicas is negative, then that means the Deployment has more available replicas running than
	// desired, e.g. whenever it scales down. In such a case we should simply default unavailableReplicas to zero.
	if unavailableReplicas < 0 {
		unavailableReplicas = 0
	}

	var updatedReplicas int32
	if newRS != nil {
		updatedReplicas = newRS.Status.Replicas
	}

	status := apps.DeploymentStatus{
		// TODO: Ensure that if we start retrying status updates, we won't pick up a new Generation value.
		ObservedGeneration:  deployment.Generation,
		Replicas:            actualReplicas,
		UpdatedReplicas:     updatedReplicas,
		ReadyReplicas:       readyReplicas,
		AvailableReplicas:   availableReplicas,
		UnavailableReplicas: unavailableReplicas,
		CollisionCount:      deployment.Status.CollisionCount,
		// Share read-only slice; SetDeploymentCondition / RemoveDeploymentCondition always allocate a new slice on mutation.
		Conditions: deployment.Status.Conditions,
	}
	if terminatingValid {
		status.TerminatingReplicas = &terminatingReplicas
	}

	availStatus := v1.ConditionFalse
	availReason := deploymentutil.MinimumReplicasUnavailable
	availMsg := "Deployment does not have minimum availability."
	if availableReplicas >= *(deployment.Spec.Replicas)-deploymentutil.MaxUnavailableForDeployment(deployment) {
		availStatus = v1.ConditionTrue
		availReason = deploymentutil.MinimumReplicasAvailable
		availMsg = "Deployment has minimum availability."
	}
	if currentAvail := deploymentutil.FindDeploymentCondition(&status, apps.DeploymentAvailable); currentAvail == nil || currentAvail.Status != availStatus || currentAvail.Reason != availReason {
		cond := deploymentutil.NewDeploymentCondition(apps.DeploymentAvailable, availStatus, availReason, availMsg)
		deploymentutil.SetDeploymentCondition(&status, *cond)
	}

	return status
}

// isScalingEvent checks whether the provided deployment has been updated with a scaling event
// by looking at the desired-replicas annotation in the active replica sets of the deployment.
//
// rsList should come from getReplicaSetsForDeployment(d).
func (dc *DeploymentController) isScalingEvent(ctx context.Context, d *apps.Deployment, rsList []*apps.ReplicaSet) (bool, error) {
	newRS, oldRSs, err := dc.getAllReplicaSetsAndSyncRevision(ctx, d, rsList, false)
	if err != nil {
		return false, err
	}
	return dc.isScalingEventForReplicaSets(ctx, d, newRS, oldRSs), nil
}

func (dc *DeploymentController) isScalingEventForReplicaSets(ctx context.Context, d *apps.Deployment, newRS *apps.ReplicaSet, oldRSs []*apps.ReplicaSet) bool {
	logger := klog.FromContext(ctx)
	desiredReplicas := *(d.Spec.Replicas)
	if newRS != nil && *(newRS.Spec.Replicas) > 0 {
		if desired, ok := deploymentutil.GetDesiredReplicasAnnotation(logger, newRS); ok && desired != desiredReplicas {
			return true
		}
	}
	for _, rs := range oldRSs {
		if rs != nil && *(rs.Spec.Replicas) > 0 {
			if desired, ok := deploymentutil.GetDesiredReplicasAnnotation(logger, rs); ok && desired != desiredReplicas {
				return true
			}
		}
	}
	return false
}

// generateReplicaSetName generates a ReplicaSet name by adding a pod template spec hash
// to a Deployment name, optionally truncating it to ensure the ReplicaSet name is within the limit.
func generateReplicaSetName(deploymentName, podTemplateSpecHash string) string {
	maxDeploymentNameLength := validation.DNS1123SubdomainMaxLength - len(replicaSetNameSeparator) - len(podTemplateSpecHash)

	if len(deploymentName) > maxDeploymentNameLength && maxDeploymentNameLength > 0 {
		return deploymentName[:maxDeploymentNameLength] + replicaSetNameSeparator + podTemplateSpecHash
	}

	return deploymentName + replicaSetNameSeparator + podTemplateSpecHash
}
