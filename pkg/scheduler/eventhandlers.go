/*
Copyright 2019 The Kubernetes Authors.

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
	"context"
	"fmt"
	"strings"
	"time"

	v1 "k8s.io/api/core/v1"
	schedulingv1beta1 "k8s.io/api/scheduling/v1beta1"
	"k8s.io/apimachinery/pkg/runtime/schema"
	utilruntime "k8s.io/apimachinery/pkg/util/runtime"
	"k8s.io/apimachinery/pkg/util/wait"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/client-go/dynamic/dynamicinformer"
	"k8s.io/client-go/informers"
	"k8s.io/client-go/tools/cache"
	"k8s.io/component-helpers/resource"
	corev1helpers "k8s.io/component-helpers/scheduling/corev1"
	"k8s.io/dynamic-resource-allocation/deviceclass/extendedresourcecache"
	resourceslicetracker "k8s.io/dynamic-resource-allocation/resourceslice/tracker"
	"k8s.io/klog/v2"
	fwk "k8s.io/kube-scheduler/framework"
	"k8s.io/kubernetes/pkg/features"
	"k8s.io/kubernetes/pkg/scheduler/backend/queue"
	"k8s.io/kubernetes/pkg/scheduler/framework"
	"k8s.io/kubernetes/pkg/scheduler/metrics"
	"k8s.io/kubernetes/pkg/scheduler/profile"
	"k8s.io/kubernetes/pkg/scheduler/util"
	"k8s.io/kubernetes/pkg/scheduler/util/assumecache"
)

func (sched *Scheduler) addNodeToCache(obj interface{}) {
	evt := fwk.ClusterEvent{Resource: fwk.Node, ActionType: fwk.Add}
	defer metrics.EventHandlingLatency.ObserveSince(time.Now(), evt.Label())()
	logger := sched.logger
	node, ok := obj.(*v1.Node)
	if !ok {
		utilruntime.HandleErrorWithLogger(logger, nil, "Cannot convert to *v1.Node", "obj", obj)
		return
	}

	logger.V(3).Info("Add event for node", "node", klog.KObj(node))
	sched.Cache.AddNode(logger, node)
	sched.SchedulingQueue.MoveAllToActiveOrBackoffQueue(logger, evt, nil, node, nil)
}

func (sched *Scheduler) updateNodeInCache(oldObj, newObj interface{}) {
	start := time.Now()
	logger := sched.logger
	oldNode, ok := oldObj.(*v1.Node)
	if !ok {
		utilruntime.HandleErrorWithLogger(logger, nil, "Cannot convert oldObj to *v1.Node", "oldObj", oldObj)
		return
	}
	newNode, ok := newObj.(*v1.Node)
	if !ok {
		utilruntime.HandleErrorWithLogger(logger, nil, "Cannot convert newObj to *v1.Node", "newObj", newObj)
		return
	}

	logger.V(4).Info("Update event for node", "node", klog.KObj(newNode))
	sched.Cache.UpdateNode(logger, oldNode, newNode)
	events := framework.NodeSchedulingPropertiesChange(newNode, oldNode)

	// Save the time it takes to update the node in the cache.
	updatingDuration := metrics.SinceInSeconds(start)

	// Only requeue unschedulable pods if the node became more schedulable.
	for _, evt := range events {
		startMoving := time.Now()
		sched.SchedulingQueue.MoveAllToActiveOrBackoffQueue(logger, evt, oldNode, newNode, nil)
		movingDuration := metrics.SinceInSeconds(startMoving)

		metrics.EventHandlingLatency.WithLabelValues(evt.Label()).Observe(updatingDuration + movingDuration)
	}
}

func (sched *Scheduler) deleteNodeFromCache(obj interface{}) {
	evt := fwk.ClusterEvent{Resource: fwk.Node, ActionType: fwk.Delete}
	defer metrics.EventHandlingLatency.ObserveSince(time.Now(), evt.Label())()

	logger := sched.logger
	var node *v1.Node
	switch t := obj.(type) {
	case *v1.Node:
		node = t
	case cache.DeletedFinalStateUnknown:
		var ok bool
		node, ok = t.Obj.(*v1.Node)
		if !ok {
			utilruntime.HandleErrorWithLogger(logger, nil, "Cannot convert to *v1.Node", "obj", t.Obj)
			return
		}
	default:
		utilruntime.HandleErrorWithLogger(logger, nil, "Cannot convert to *v1.Node", "obj", t)
		return
	}

	sched.SchedulingQueue.MoveAllToActiveOrBackoffQueue(logger, evt, node, nil, nil)

	logger.V(3).Info("Delete event for node", "node", klog.KObj(node))
	if err := sched.Cache.RemoveNode(logger, node); err != nil {
		utilruntime.HandleErrorWithLogger(logger, err, "Scheduler cache RemoveNode failed")
	}
}

func (sched *Scheduler) addPod(obj interface{}) {
	logger := sched.logger
	pod, ok := obj.(*v1.Pod)
	if !ok {
		utilruntime.HandleErrorWithLogger(logger, nil, "Cannot convert to *v1.Pod", "obj", obj)
		return
	}

	// Cache first: scheduling a deferred resize pod assumes nodeInfo already counts it.
	if assignedPod(pod) {
		sched.addAssignedPodToCache(pod)
	}
	isPodDeferred := utilfeature.DefaultFeatureGate.Enabled(features.InPlacePodVerticalScalingSchedulerPreemption) &&
		resource.IsPodResizeDeferred(pod) && !util.IsPodResizeSchedulerEvaluationCompleted(pod) &&
		!sched.profilesWithoutDeferredPodScheduling.Has(pod.Spec.SchedulerName)
	if responsibleForPod(pod, sched.Profiles) && (!assignedPod(pod) || isPodDeferred) {
		sched.addPodToSchedulingQueue(pod)
	}
}

func (sched *Scheduler) updatePod(oldObj, newObj interface{}) {
	logger := sched.logger
	oldPod, ok := oldObj.(*v1.Pod)
	if !ok {
		utilruntime.HandleErrorWithLogger(logger, nil, "Cannot convert oldObj to *v1.Pod", "oldObj", oldObj)
		return
	}
	newPod, ok := newObj.(*v1.Pod)
	if !ok {
		utilruntime.HandleErrorWithLogger(logger, nil, "Cannot convert newObj to *v1.Pod", "newObj", newObj)
		return
	}

	// The informer identifies objects by namespace/name; ObjectMeta.UID is not part
	// of that identity. If a Pod is deleted and recreated under the same name while
	// the watch is broken, the relist that follows reconciles by name only, so the
	// deletion is never detected and both objects arrive as a single update event.
	// This is documented behavior of SharedInformer, which leaves the detection to
	// the consumer. Split the event back into the delete and the add that actually
	// happened, so that the recreated Pod is routed to the cache or to the
	// scheduling queue depending on whether it is already assigned to a node.
	if oldPod.UID != newPod.UID {
		logger.V(3).Info("Pod was recreated with a different UID, splitting into delete and add events", "pod", klog.KObj(newPod), "oldUID", oldPod.UID, "newUID", newPod.UID)
		sched.deletePod(oldPod)
		sched.addPod(newPod)
		return
	}

	if assignedPod(oldPod) {
		// Update the cache before the queue so a scheduling cycle popped by the queue
		// addition below sees the pod's updated resources in the cache snapshot.
		sched.updateAssignedPodInCache(oldPod, newPod)
		if utilfeature.DefaultFeatureGate.Enabled(features.InPlacePodVerticalScalingSchedulerPreemption) && responsibleForPod(newPod, sched.Profiles) && !sched.profilesWithoutDeferredPodScheduling.Has(newPod.Spec.SchedulerName) {
			oldDeferred := resource.IsPodResizeDeferred(oldPod) && !util.IsPodResizeSchedulerEvaluationCompleted(oldPod)
			newDeferred := resource.IsPodResizeDeferred(newPod) && !util.IsPodResizeSchedulerEvaluationCompleted(newPod)

			if !oldDeferred && newDeferred {
				// When an assigned pod transitions to a deferred resize or needs scheduler re-evaluation
				// after Kubelet clears SchedulerEvaluationCompleted, add it to the scheduling queue.
				logger.V(3).Info("Assigned pod transitioned to deferred resize pending scheduler evaluation, adding to scheduling queue", "pod", klog.KObj(newPod))
				sched.addPodToSchedulingQueue(newPod)
			} else if oldDeferred && !newDeferred {
				// When an assigned pod is no longer deferred or scheduler evaluation has completed,
				// remove it from the scheduling queue so the scheduler stops evaluating preemption for it.
				logger.V(3).Info("Assigned pod is no longer deferred or scheduler evaluation completed, removing from scheduling queue", "pod", klog.KObj(newPod))
				// Pass the deferred version that was queued; otherwise the queue would look for newPod in its pod group.
				sched.deletePodFromSchedulingQueue(oldPod, false)
			} else if oldDeferred && newDeferred {
				// If the pod's spec mutates while queued for a deferred resize (e.g., resource requests updated), update its queue representation.
				logger.V(3).Info("Assigned pod spec changed while deferred, updating scheduling queue", "pod", klog.KObj(newPod))
				sched.SchedulingQueue.Update(klog.NewContext(context.Background(), logger), oldPod, newPod)
			}
		}
	} else if assignedPod(newPod) {
		// This update means binding operation. We can treat it as adding the pod to a cache
		// (addition to the cache will handle this binding appropriately).
		sched.addAssignedPodToCache(newPod)
		if responsibleForPod(oldPod, sched.Profiles) {
			// Pod shouldn't be in the scheduling queue, but in unlikely event that the pod has been bound
			// by another component, it should be removed from scheduling queue for correctness.
			// Passing "true" means that removal from the scheduling queue is caused by a binding event,
			// not by removal of the pod from the cluster.
			sched.deletePodFromSchedulingQueue(oldPod, true)
		}
	} else if responsibleForPod(oldPod, sched.Profiles) {
		sched.updatePodInSchedulingQueue(oldPod, newPod)
	}
}

func (sched *Scheduler) deletePod(obj interface{}) {
	logger := sched.logger
	var pod *v1.Pod
	switch t := obj.(type) {
	case *v1.Pod:
		pod = t
		if assignedPod(pod) {
			sched.deleteAssignedPodFromCache(pod)
			if utilfeature.DefaultFeatureGate.Enabled(features.InPlacePodVerticalScalingSchedulerPreemption) && resource.IsPodResizeDeferred(pod) && responsibleForPod(pod, sched.Profiles) {
				// Assigned pods are normally not tracked by the scheduling queue, but if an assigned pod with a deferred resize
				// is deleted from the cluster, we must explicitly remove it from the scheduling queue.
				sched.deletePodFromSchedulingQueue(pod, false)
			}
		} else if responsibleForPod(pod, sched.Profiles) {
			// Passing "false" means that removal from the scheduling queue is caused by
			// removal of the pod from the cluster, not by a binding event.
			sched.deletePodFromSchedulingQueue(pod, false)
		}
		return
	case cache.DeletedFinalStateUnknown:
		var ok bool
		pod, ok = t.Obj.(*v1.Pod)
		if !ok {
			utilruntime.HandleErrorWithLogger(logger, nil, "Cannot convert to *v1.Pod", "obj", t.Obj)
			return
		}
		// The carried object may be stale, so we don't use it to check if
		// it's assigned or not. Attempting to cleanup anyways.
		sched.deleteAssignedPodFromCache(pod)
		if responsibleForPod(pod, sched.Profiles) {
			// Passing "false" means that removal from the scheduling queue is caused by
			// removal of the pod from the cluster, not by a binding event.
			sched.deletePodFromSchedulingQueue(pod, false)
		}
		return
	default:
		utilruntime.HandleErrorWithLogger(logger, nil, "Unable to handle object", "objType", fmt.Sprintf("%T", obj), "obj", obj)
		return
	}
}

func (sched *Scheduler) addPodToSchedulingQueue(pod *v1.Pod) {
	isDeferredResize := utilfeature.DefaultFeatureGate.Enabled(features.InPlacePodVerticalScalingSchedulerPreemption) && resource.IsPodResizeDeferred(pod)
	event := framework.EventUnscheduledPodAdd.Label()
	if isDeferredResize {
		event = framework.AssignedPodResize
	}
	defer metrics.EventHandlingLatency.ObserveSince(time.Now(), event)()

	logger := sched.logger
	logger.V(3).Info("Add event for unscheduled pod", "pod", klog.KObj(pod))
	if isDeferredResize {
		// Deferred resize pods are already running: the assigned-pod cache path owns their pod group
		// membership, and they aren't new members to announce.
		sched.SchedulingQueue.Add(klog.NewContext(context.Background(), logger), pod)
		return
	}
	sched.Cache.AddPodGroupMember(pod)
	if sched.podGroupHierarchyTracker != nil {
		sched.podGroupHierarchyTracker.AddPod(logger, pod)
	}
	sched.SchedulingQueue.Add(klog.NewContext(context.Background(), logger), pod)
	if utilfeature.DefaultFeatureGate.Enabled(features.GenericWorkload) {
		sched.SchedulingQueue.MoveAllToActiveOrBackoffQueue(logger, framework.EventUnscheduledPodAdd, nil, pod, nil)
	}
}

func (sched *Scheduler) syncPodWithDispatcher(logger klog.Logger, pod *v1.Pod) *v1.Pod {
	enrichedObj, err := sched.APIDispatcher.SyncObject(pod)
	if err != nil {
		utilruntime.HandleErrorWithLogger(logger, err, "Failed to sync pod with API dispatcher", "pod", klog.KObj(pod))
		return pod
	}
	enrichedPod, ok := enrichedObj.(*v1.Pod)
	if !ok {
		utilruntime.HandleErrorWithLogger(logger, nil, "Unexpected object type from API dispatcher, cannot convert to *v1.Pod", "enrichedObjType", fmt.Sprintf("%T", enrichedObj))
		return pod
	}
	return enrichedPod
}

// handleAssumedPodDeletion is an event handler that deals with the deletion of an assumed pod.
// We must remove it from the scheduler's cache immediately to prevent it from blocking resources for other pending pods,
// causing unnecessary preemption attempts. Note that PreBinding/Binding will continue, but is eventually expected to fail
// as the pod does not exist in the kube-apiserver anymore and so in the scheduler cache.
func (sched *Scheduler) handleAssumedPodDeletion(pod *v1.Pod) {
	logger := sched.logger
	// We must operate on the pod from the scheduler's cache, not the one from the event.
	// The cached version has the assigned NodeName and represents the resources being consumed.
	assumedPod, err := sched.Cache.GetPod(pod)
	if err != nil {
		// This is not an error. The pod may have already completed its binding cycle and been
		// removed from the cache. Nothing more to do.
		logger.V(5).Info("Assumed pod was already forgotten", "pod", klog.KObj(pod))
		return
	}
	pod = assumedPod

	fwk, err := sched.frameworkForPod(pod)
	if err != nil {
		// This shouldn't happen, because we only accept for scheduling the pods
		// which specify a scheduler name that matches one of the profiles.
		utilruntime.HandleErrorWithLogger(logger, err, "Unable to get profile for pod", "pod", klog.KObj(pod))
		return
	}

	// The pod might be in one of two states:
	// 1. If the pod is waiting on WaitOnPermit, we reject it. This causes the pod's scheduling
	//    cycle to quickly fail gracefully, and it will clean itself up via `handleBindingCycleError`.
	if !fwk.RejectWaitingPod(pod.UID) {
		// 2. If the pod is no longer waiting (e.g., it's in PreBind or Bind), we can't quickly reject it.
		//    We must explicitly remove it from the cache here to free up its assumed resources.
		if err := sched.Cache.RemoveAssumedPod(logger, pod); err != nil {
			utilruntime.HandleErrorWithLogger(logger, err, "Scheduler cache RemoveAssumedPod failed", "pod", klog.KObj(pod))
		}
	}

	if sched.podGroupHierarchyTracker != nil {
		sched.podGroupHierarchyTracker.DeletePod(logger, pod)
	}

	// The removal of this assumed pod may have freed up resources. We trigger the AssignedPodDelete event
	// to move other unscheduled pods, giving them a chance to be scheduled.
	// If the forgotten pod reserved some resources in memory,
	// it will wake up the pods again after freeing up the resources in `handleBindingCycleError`.
	sched.SchedulingQueue.MoveAllToActiveOrBackoffQueue(logger, framework.EventAssignedPodDelete, pod, nil, nil)
}

func (sched *Scheduler) updatePodInSchedulingQueue(oldPod, newPod *v1.Pod) {
	start := time.Now()
	logger := sched.logger
	// Bypass update event that carries identical objects; otherwise, a duplicated
	// Pod may go through scheduling and cause unexpected behavior (see #96071).
	if oldPod.ResourceVersion == newPod.ResourceVersion {
		return
	}

	defer metrics.EventHandlingLatency.ObserveSince(start, framework.EventUnscheduledPodUpdate.Label())()
	// Target pod is not being updated here (target pod gets updated through sched.SchedulingQueue.Update call), hence isTargetPod is set to false.
	for _, evt := range framework.PodSchedulingPropertiesChange(newPod, oldPod, false) {
		if evt.Label() != framework.EventUnscheduledPodUpdate.Label() {
			defer metrics.EventHandlingLatency.ObserveSince(start, evt.Label())()
		}
	}

	if sched.APIDispatcher != nil {
		// If the API dispatcher is available, sync the new pod with the details.
		// However, at the moment the updated newPod is discarded and this logic will be handled in the future releases.
		_ = sched.syncPodWithDispatcher(logger, newPod)
	}

	sched.Cache.UpdatePodGroupMember(logger, oldPod, newPod)
	if sched.podGroupHierarchyTracker != nil {
		sched.podGroupHierarchyTracker.UpdatePod(logger, oldPod, newPod)
	}

	isAssumed, err := sched.Cache.IsAssumedPod(newPod)
	if err != nil {
		utilruntime.HandleErrorWithLogger(logger, err, "Failed to check whether pod is assumed", "pod", klog.KObj(newPod))
	}
	if isAssumed {
		if newPod.DeletionTimestamp != nil && oldPod.DeletionTimestamp == nil {
			// Assumed pod deletion has started. We should handle that differently,
			// because we can't update such pod in any structure directly.
			sched.handleAssumedPodDeletion(newPod)
		}
		return
	}

	logger.V(4).Info("Update event for unscheduled pod", "pod", klog.KObj(newPod))
	sched.SchedulingQueue.Update(klog.NewContext(context.Background(), logger), oldPod, newPod)
	// If the scheduling queue tracks the nomination in memory, SchedulingQueue.Update
	// already requeued the pods blocked by a changed nomination.
	if !sched.SchedulingQueue.TracksNominationInMemory(newPod) && hasNominatedNodeNameChanged(oldPod, newPod) {
		// Nominated node changed in pod, so we need to treat it as if the pod was deleted from the old nominated node,
		// because the scheduler treats such a pod as if it was already assigned when scheduling lower or equal priority pods.
		sched.SchedulingQueue.MoveAllToActiveOrBackoffQueue(logger, framework.EventAssignedPodDelete, oldPod, nil, getLEPriorityPreCheck(corev1helpers.PodPriority(oldPod)))
	}
}

// hasNominatedNodeNameChanged returns true when nominated node name has existed but changed.
func hasNominatedNodeNameChanged(oldPod, newPod *v1.Pod) bool {
	return len(oldPod.Status.NominatedNodeName) > 0 && oldPod.Status.NominatedNodeName != newPod.Status.NominatedNodeName
}

func (sched *Scheduler) deletePodFromSchedulingQueue(pod *v1.Pod, inBinding bool) {
	defer metrics.EventHandlingLatency.ObserveSince(time.Now(), framework.EventUnscheduledPodDelete.Label())()

	logger := sched.logger

	logger.V(3).Info("Delete event for unscheduled pod", "pod", klog.KObj(pod))
	sched.SchedulingQueue.Delete(logger, pod)
	isDeferredResize := utilfeature.DefaultFeatureGate.Enabled(features.InPlacePodVerticalScalingSchedulerPreemption) && resource.IsPodResizeDeferred(pod)
	if !isDeferredResize {
		// The pod is not pending anymore: it was deleted or it got bound. Either way, its
		// PodInPreBind entry must go. A canceled entry that outlived the pod would leak, and
		// one on a bound pod would stop preemption from deleting the pod.
		if fwk, err := sched.frameworkForPod(pod); err == nil {
			fwk.RemovePodInPreBind(pod.UID)
		}
	}
	if inBinding {
		// In the case of a binding, the rest can be skipped because it is not really a pod removal operation, but a binding.
		// Any necessary notifications will be sent by the binding process, unless it was an unlikely external binding.
		// In that case, we need to notify about the release of resources that were held by different assume/nomination
		// once the https://github.com/kubernetes/kubernetes/issues/134859 is fixed.
		return
	}
	if isDeferredResize {
		// Deferred resize pods are assigned: the assigned-pod cache path owns their pod group membership.
		return
	}
	isAssumed, err := sched.Cache.IsAssumedPod(pod)
	if err != nil {
		utilruntime.HandleErrorWithLogger(logger, err, "Failed to check whether pod is assumed", "pod", klog.KObj(pod))
	}
	if isAssumed {
		// Assumed pod is deleted. We should handle that differently,
		// because we can't delete such pod from any structure directly.
		sched.handleAssumedPodDeletion(pod)
		return
	}
	// If the pod is not assumed, we must clean pod group state explicitly here.
	sched.Cache.RemovePodGroupMember(pod)
	if sched.podGroupHierarchyTracker != nil {
		sched.podGroupHierarchyTracker.DeletePod(logger, pod)
	}
	// If the scheduling queue tracks the nomination in memory, SchedulingQueue.Delete
	// already requeued the pods blocked by the cleared nomination.
	if !sched.SchedulingQueue.TracksNominationInMemory(pod) && pod.Status.NominatedNodeName != "" {
		// When a pod that had nominated node is deleted, it can unblock scheduling of other pods,
		// because the lower or equal priority pods treat such a pod as if it was assigned.
		// Note that a nominated pod can fall into `handleAssumedPodDeletion` case as well,
		// but in that case the `MoveAllToActiveOrBackoffQueue` already covered lower priority pods.
		sched.SchedulingQueue.MoveAllToActiveOrBackoffQueue(logger, framework.EventAssignedPodDelete, pod, nil, getLEPriorityPreCheck(corev1helpers.PodPriority(pod)))
	}
}

// getLEPriorityPreCheck is a PreEnqueueCheck function that selects only lower or equal priority entities.
func getLEPriorityPreCheck(priority int32) queue.PreEnqueueCheck {
	return func(entity framework.QueuedEntityInfo) bool {
		return entity.GetPriority() <= priority
	}
}

func (sched *Scheduler) addAssignedPodToCache(pod *v1.Pod) {
	defer metrics.EventHandlingLatency.ObserveSince(time.Now(), framework.EventAssignedPodAdd.Label())()

	logger := sched.logger

	logger.V(3).Info("Add event for scheduled pod", "pod", klog.KObj(pod))
	if err := sched.Cache.AddPod(logger, pod); err != nil {
		utilruntime.HandleErrorWithLogger(logger, err, "Scheduler cache AddPod failed", "pod", klog.KObj(pod))
	}
	if sched.podGroupHierarchyTracker != nil {
		sched.podGroupHierarchyTracker.AddPod(logger, pod)
	}

	sched.SchedulingQueue.MoveAllToActiveOrBackoffQueue(logger, framework.EventAssignedPodAdd, nil, pod, nil)
}

func (sched *Scheduler) updateAssignedPodInCache(oldPod, newPod *v1.Pod) {
	start := time.Now()
	defer metrics.EventHandlingLatency.ObserveSince(start, framework.EventAssignedPodUpdate.Label())()

	logger := sched.logger

	if sched.APIDispatcher != nil {
		// If the API dispatcher is available, sync the new pod with the details.
		// However, at the moment the updated newPod is discarded and this logic will be handled in the future releases.
		_ = sched.syncPodWithDispatcher(logger, newPod)
	}

	logger.V(4).Info("Update event for scheduled pod", "pod", klog.KObj(oldPod))
	if err := sched.Cache.UpdatePod(logger, oldPod, newPod); err != nil {
		utilruntime.HandleErrorWithLogger(logger, err, "Scheduler cache UpdatePod failed", "pod", klog.KObj(oldPod))
	}
	if sched.podGroupHierarchyTracker != nil {
		sched.podGroupHierarchyTracker.UpdatePod(logger, oldPod, newPod)
	}

	// This pod is assigned, so it cannot be a target pod.
	events := framework.PodSchedulingPropertiesChange(newPod, oldPod, false)

	// Save the time it takes to update the pod in the cache.
	updatingDuration := metrics.SinceInSeconds(start)

	for _, evt := range events {
		startMoving := time.Now()
		sched.SchedulingQueue.MoveAllToActiveOrBackoffQueue(logger, evt, oldPod, newPod, nil)
		movingDuration := metrics.SinceInSeconds(startMoving)
		metrics.EventHandlingLatency.WithLabelValues(evt.Label()).Observe(updatingDuration + movingDuration)
	}
}

func (sched *Scheduler) deleteAssignedPodFromCache(pod *v1.Pod) {
	defer metrics.EventHandlingLatency.ObserveSince(time.Now(), framework.EventAssignedPodDelete.Label())()

	logger := sched.logger

	logger.V(3).Info("Delete event for scheduled pod", "pod", klog.KObj(pod))
	if err := sched.Cache.RemovePod(logger, pod); err != nil {
		utilruntime.HandleErrorWithLogger(logger, err, "Scheduler cache RemovePod failed", "pod", klog.KObj(pod))
	}
	if sched.podGroupHierarchyTracker != nil {
		sched.podGroupHierarchyTracker.DeletePod(logger, pod)
	}

	sched.SchedulingQueue.MoveAllToActiveOrBackoffQueue(logger, framework.EventAssignedPodDelete, pod, nil, nil)
}

// assignedPod selects pods that are assigned (scheduled and running).
func assignedPod(pod *v1.Pod) bool {
	return len(pod.Spec.NodeName) != 0
}

// responsibleForPod returns true if the pod has asked to be scheduled by the given scheduler.
func responsibleForPod(pod *v1.Pod, profiles profile.Map) bool {
	return profiles.HandlesSchedulerName(pod.Spec.SchedulerName)
}

func (sched *Scheduler) addPodGroup(obj any) {
	evt := fwk.ClusterEvent{Resource: fwk.PodGroup, ActionType: fwk.Add}
	defer metrics.EventHandlingLatency.ObserveSince(time.Now(), evt.Label())()
	logger := sched.logger
	pg, ok := obj.(*schedulingv1beta1.PodGroup)
	if !ok {
		utilruntime.HandleErrorWithLogger(logger, nil, "Cannot convert to *v1beta1.PodGroup", "obj", obj)
		return
	}

	logger.V(3).Info("Add event for pod group", "podGroup", klog.KObj(pg))
	gpg := fwk.NewGenericPodGroup(pg)
	sched.Cache.AddGenericPodGroup(gpg)
	sched.podGroupHierarchyTracker.AddGenericPodGroup(logger, gpg)
	sched.SchedulingQueue.AddGenericPodGroup(logger, gpg)
	sched.SchedulingQueue.MoveAllToActiveOrBackoffQueue(logger, evt, nil, pg, nil)
}

func (sched *Scheduler) updatePodGroup(oldObj, newObj any) {
	evt := fwk.ClusterEvent{Resource: fwk.PodGroup, ActionType: fwk.Update}
	start := time.Now()
	logger := sched.logger
	oldPG, ok := oldObj.(*schedulingv1beta1.PodGroup)
	if !ok {
		utilruntime.HandleErrorWithLogger(logger, nil, "Cannot convert oldObj to *v1beta1.PodGroup", "oldObj", oldObj)
		return
	}
	newPG, ok := newObj.(*schedulingv1beta1.PodGroup)
	if !ok {
		utilruntime.HandleErrorWithLogger(logger, nil, "Cannot convert newObj to *v1beta1.PodGroup", "newObj", newObj)
		return
	}

	if oldPG.UID != newPG.UID {
		sched.deletePodGroup(oldPG)
		sched.addPodGroup(newPG)
		return
	}
	if oldPG.ResourceVersion == newPG.ResourceVersion {
		return
	}

	defer metrics.EventHandlingLatency.ObserveSince(start, evt.Label())()

	logger.V(4).Info("Update event for pod group", "podGroup", klog.KObj(newPG))
	gpg := fwk.NewGenericPodGroup(newPG)
	sched.Cache.UpdateGenericPodGroup(logger, gpg)
	sched.podGroupHierarchyTracker.UpdateGenericPodGroup(logger, gpg)
	sched.SchedulingQueue.UpdateGenericPodGroup(logger, gpg)
	sched.SchedulingQueue.MoveAllToActiveOrBackoffQueue(logger, evt, oldPG, newPG, nil)
}

func (sched *Scheduler) deletePodGroup(obj any) {
	evt := fwk.ClusterEvent{Resource: fwk.PodGroup, ActionType: fwk.Delete}
	defer metrics.EventHandlingLatency.ObserveSince(time.Now(), evt.Label())()

	logger := sched.logger
	var pg *schedulingv1beta1.PodGroup
	switch t := obj.(type) {
	case *schedulingv1beta1.PodGroup:
		pg = t
	case cache.DeletedFinalStateUnknown:
		var ok bool
		pg, ok = t.Obj.(*schedulingv1beta1.PodGroup)
		if !ok {
			utilruntime.HandleErrorWithLogger(logger, nil, "Cannot convert to *v1beta1.PodGroup", "obj", t.Obj)
			return
		}
	default:
		utilruntime.HandleErrorWithLogger(logger, nil, "Cannot convert to *v1beta1.PodGroup", "obj", t)
		return
	}

	logger.V(3).Info("Delete event for pod group", "podGroup", klog.KObj(pg))
	gpg := fwk.NewGenericPodGroup(pg)
	sched.Cache.RemoveGenericPodGroup(logger, gpg)
	sched.podGroupHierarchyTracker.DeleteGenericPodGroup(logger, gpg)
	sched.SchedulingQueue.DeleteGenericPodGroup(logger, gpg)
	sched.SchedulingQueue.MoveAllToActiveOrBackoffQueue(logger, evt, pg, nil, nil)
}

func (sched *Scheduler) addCompositePodGroup(obj any) {
	evt := fwk.ClusterEvent{Resource: fwk.CompositePodGroup, ActionType: fwk.Add}
	defer metrics.EventHandlingLatency.ObserveSince(time.Now(), evt.Label())()
	logger := sched.logger
	cpg, ok := obj.(*schedulingv1beta1.CompositePodGroup)
	if !ok {
		utilruntime.HandleErrorWithLogger(logger, nil, "Cannot convert to *v1beta1.CompositePodGroup", "obj", obj)
		return
	}

	logger.V(3).Info("Add event for composite pod group", "compositePodGroup", klog.KObj(cpg))
	gpg := fwk.NewGenericCompositePodGroup(cpg)
	sched.Cache.AddGenericPodGroup(gpg)
	sched.podGroupHierarchyTracker.AddGenericPodGroup(logger, gpg)
	sched.SchedulingQueue.AddGenericPodGroup(logger, gpg)
	sched.SchedulingQueue.MoveAllToActiveOrBackoffQueue(logger, evt, nil, cpg, nil)
}

func (sched *Scheduler) updateCompositePodGroup(oldObj, newObj any) {
	evt := fwk.ClusterEvent{Resource: fwk.CompositePodGroup, ActionType: fwk.Update}
	start := time.Now()
	logger := sched.logger
	oldCPG, ok := oldObj.(*schedulingv1beta1.CompositePodGroup)
	if !ok {
		utilruntime.HandleErrorWithLogger(logger, nil, "Cannot convert oldObj to *v1beta1.CompositePodGroup", "oldObj", oldObj)
		return
	}
	newCPG, ok := newObj.(*schedulingv1beta1.CompositePodGroup)
	if !ok {
		utilruntime.HandleErrorWithLogger(logger, nil, "Cannot convert newObj to *v1beta1.CompositePodGroup", "newObj", newObj)
		return
	}

	if oldCPG.UID != newCPG.UID {
		sched.deleteCompositePodGroup(oldCPG)
		sched.addCompositePodGroup(newCPG)
		return
	}
	if oldCPG.ResourceVersion == newCPG.ResourceVersion {
		return
	}

	defer metrics.EventHandlingLatency.ObserveSince(start, evt.Label())()

	logger.V(4).Info("Update event for composite pod group", "compositePodGroup", klog.KObj(newCPG))
	gpg := fwk.NewGenericCompositePodGroup(newCPG)
	sched.Cache.UpdateGenericPodGroup(logger, gpg)
	sched.podGroupHierarchyTracker.UpdateGenericPodGroup(logger, gpg)
	sched.SchedulingQueue.UpdateGenericPodGroup(logger, gpg)
	sched.SchedulingQueue.MoveAllToActiveOrBackoffQueue(logger, evt, oldCPG, newCPG, nil)
}

func (sched *Scheduler) deleteCompositePodGroup(obj any) {
	evt := fwk.ClusterEvent{Resource: fwk.CompositePodGroup, ActionType: fwk.Delete}
	defer metrics.EventHandlingLatency.ObserveSince(time.Now(), evt.Label())()

	logger := sched.logger
	var cpg *schedulingv1beta1.CompositePodGroup
	switch t := obj.(type) {
	case *schedulingv1beta1.CompositePodGroup:
		cpg = t
	case cache.DeletedFinalStateUnknown:
		var ok bool
		cpg, ok = t.Obj.(*schedulingv1beta1.CompositePodGroup)
		if !ok {
			utilruntime.HandleErrorWithLogger(logger, nil, "Cannot convert to *v1beta1.CompositePodGroup", "obj", t.Obj)
			return
		}
	default:
		utilruntime.HandleErrorWithLogger(logger, nil, "Cannot convert to *v1beta1.CompositePodGroup", "obj", t)
		return
	}

	logger.V(3).Info("Delete event for composite pod group", "compositePodGroup", klog.KObj(cpg))
	gpg := fwk.NewGenericCompositePodGroup(cpg)
	sched.Cache.RemoveGenericPodGroup(logger, gpg)
	sched.podGroupHierarchyTracker.DeleteGenericPodGroup(logger, gpg)
	sched.SchedulingQueue.DeleteGenericPodGroup(logger, gpg)
	sched.SchedulingQueue.MoveAllToActiveOrBackoffQueue(logger, evt, cpg, nil, nil)
}

const (
	// syncedPollPeriod controls how often you look at the status of your sync funcs
	syncedPollPeriod = 100 * time.Millisecond
)

// WaitForHandlersSync waits for EventHandlers to sync.
func (sched *Scheduler) WaitForHandlersSync(ctx context.Context) error {
	return waitForHandlersSync(ctx, sched.registeredHandlers)
}

func waitForHandlersSync(ctx context.Context, handlers []cache.ResourceEventHandlerRegistration) error {
	return wait.PollUntilContextCancel(ctx, syncedPollPeriod, true, func(ctx context.Context) (done bool, err error) {
		for _, handler := range handlers {
			if !handler.HasSynced() {
				return false, nil
			}
		}
		return true, nil
	})
}

// addAllEventHandlers is a helper function used in tests and in Scheduler
// to add event handlers for various informers.
func addAllEventHandlers(
	sched *Scheduler,
	informerFactory informers.SharedInformerFactory,
	dynInformerFactory dynamicinformer.DynamicSharedInformerFactory,
	resourceClaimCache *assumecache.AssumeCache,
	resourceSliceTracker *resourceslicetracker.Tracker,
	draManager fwk.SharedDRAManager,
	gvkMap map[fwk.EventResource]fwk.ActionType,
) error {
	var (
		handlerRegistration cache.ResourceEventHandlerRegistration
		err                 error
		handlers            []cache.ResourceEventHandlerRegistration
	)

	logger := sched.logger

	if handlerRegistration, err = informerFactory.Core().V1().Pods().Informer().AddEventHandlerWithOptions(cache.ResourceEventHandlerFuncs{
		AddFunc:    sched.addPod,
		UpdateFunc: sched.updatePod,
		DeleteFunc: sched.deletePod,
	}, cache.HandlerOptions{Logger: &logger}); err != nil {
		return err
	}
	handlers = append(handlers, handlerRegistration)

	if handlerRegistration, err = informerFactory.Core().V1().Nodes().Informer().AddEventHandlerWithOptions(
		cache.ResourceEventHandlerFuncs{
			AddFunc:    sched.addNodeToCache,
			UpdateFunc: sched.updateNodeInCache,
			DeleteFunc: sched.deleteNodeFromCache,
		},
		cache.HandlerOptions{Logger: &logger},
	); err != nil {
		return err
	}
	handlers = append(handlers, handlerRegistration)

	if utilfeature.DefaultFeatureGate.Enabled(features.GenericWorkload) {
		if handlerRegistration, err = informerFactory.Scheduling().V1beta1().PodGroups().Informer().AddEventHandlerWithOptions(cache.ResourceEventHandlerFuncs{
			AddFunc:    sched.addPodGroup,
			UpdateFunc: sched.updatePodGroup,
			DeleteFunc: sched.deletePodGroup,
		}, cache.HandlerOptions{Logger: &logger}); err != nil {
			return err
		}
		handlers = append(handlers, handlerRegistration)
	}

	if utilfeature.DefaultFeatureGate.Enabled(features.CompositePodGroup) {
		if handlerRegistration, err = informerFactory.Scheduling().V1beta1().CompositePodGroups().Informer().AddEventHandlerWithOptions(cache.ResourceEventHandlerFuncs{
			AddFunc:    sched.addCompositePodGroup,
			UpdateFunc: sched.updateCompositePodGroup,
			DeleteFunc: sched.deleteCompositePodGroup,
		}, cache.HandlerOptions{Logger: &logger}); err != nil {
			return err
		}
		handlers = append(handlers, handlerRegistration)
	}

	buildEvtResHandler := func(at fwk.ActionType, resource fwk.EventResource) cache.ResourceEventHandlerFuncs {
		funcs := cache.ResourceEventHandlerFuncs{}
		if at&fwk.Add != 0 {
			evt := fwk.ClusterEvent{Resource: resource, ActionType: fwk.Add}
			funcs.AddFunc = func(obj interface{}) {
				defer metrics.EventHandlingLatency.ObserveSince(time.Now(), evt.Label())()
				sched.SchedulingQueue.MoveAllToActiveOrBackoffQueue(logger, evt, nil, obj, nil)
			}
		}
		if at&fwk.Update != 0 {
			evt := fwk.ClusterEvent{Resource: resource, ActionType: fwk.Update}
			funcs.UpdateFunc = func(old, obj interface{}) {
				start := time.Now()
				sched.SchedulingQueue.MoveAllToActiveOrBackoffQueue(logger, evt, old, obj, nil)
				metrics.EventHandlingLatency.WithLabelValues(evt.Label()).Observe(metrics.SinceInSeconds(start))
			}
		}
		if at&fwk.Delete != 0 {
			evt := fwk.ClusterEvent{Resource: resource, ActionType: fwk.Delete}
			funcs.DeleteFunc = func(obj interface{}) {
				start := time.Now()
				sched.SchedulingQueue.MoveAllToActiveOrBackoffQueue(logger, evt, obj, nil, nil)
				metrics.EventHandlingLatency.WithLabelValues(evt.Label()).Observe(metrics.SinceInSeconds(start))
			}
		}
		return funcs
	}

	for gvk, at := range gvkMap {
		switch gvk {
		case fwk.Node:
			// Node informer is already registered above.
		case fwk.Pod, fwk.AssignedPod, fwk.UnscheduledPod, fwk.TargetPod:
			// Pod informer is already registered above. AssignedPod,
			// UnscheduledPod, and TargetPod are logical Pod event resources
			// emitted from the Pod add/update/delete handlers.
		case fwk.CSINode:
			if handlerRegistration, err = informerFactory.Storage().V1().CSINodes().Informer().AddEventHandlerWithOptions(
				buildEvtResHandler(at, fwk.CSINode),
				cache.HandlerOptions{Logger: &logger},
			); err != nil {
				return err
			}
			handlers = append(handlers, handlerRegistration)
		case fwk.CSIDriver:
			if handlerRegistration, err = informerFactory.Storage().V1().CSIDrivers().Informer().AddEventHandlerWithOptions(
				buildEvtResHandler(at, fwk.CSIDriver),
				cache.HandlerOptions{Logger: &logger},
			); err != nil {
				return err
			}
			handlers = append(handlers, handlerRegistration)
		case fwk.CSIStorageCapacity:
			if handlerRegistration, err = informerFactory.Storage().V1().CSIStorageCapacities().Informer().AddEventHandlerWithOptions(
				buildEvtResHandler(at, fwk.CSIStorageCapacity),
				cache.HandlerOptions{Logger: &logger},
			); err != nil {
				return err
			}
			handlers = append(handlers, handlerRegistration)
		case fwk.PersistentVolume:
			// MaxPDVolumeCountPredicate: since it relies on the counts of PV.
			//
			// PvAdd: Pods created when there are no PVs available will be stuck in
			// unschedulable queue. But unbound PVs created for static provisioning and
			// delay binding storage class are skipped in PV controller dynamic
			// provisioning and binding process, will not trigger events to schedule pod
			// again. So we need to move pods to active queue on PV add for this
			// scenario.
			//
			// PvUpdate: Scheduler.bindVolumesWorker may fail to update assumed pod volume
			// bindings due to conflicts if PVs are updated by PV controller or other
			// parties, then scheduler will add pod back to unschedulable queue. We
			// need to move pods to active queue on PV update for this scenario.
			if handlerRegistration, err = informerFactory.Core().V1().PersistentVolumes().Informer().AddEventHandlerWithOptions(
				buildEvtResHandler(at, fwk.PersistentVolume),
				cache.HandlerOptions{Logger: &logger},
			); err != nil {
				return err
			}
			handlers = append(handlers, handlerRegistration)
		case fwk.PersistentVolumeClaim:
			// MaxPDVolumeCountPredicate: add/update PVC will affect counts of PV when it is bound.
			if handlerRegistration, err = informerFactory.Core().V1().PersistentVolumeClaims().Informer().AddEventHandlerWithOptions(
				buildEvtResHandler(at, fwk.PersistentVolumeClaim),
				cache.HandlerOptions{Logger: &logger},
			); err != nil {
				return err
			}
			handlers = append(handlers, handlerRegistration)
		case fwk.ResourceClaim:
			handlerRegistration = resourceClaimCache.AddEventHandler(
				buildEvtResHandler(at, fwk.ResourceClaim),
			)
			handlers = append(handlers, handlerRegistration)
		case fwk.ResourceSlice:
			if handlerRegistration, err = resourceSliceTracker.AddEventHandler(
				buildEvtResHandler(at, fwk.ResourceSlice),
			); err != nil {
				return err
			}
			handlers = append(handlers, handlerRegistration)
		case fwk.DeviceClass:
			handler := cache.ResourceEventHandler(buildEvtResHandler(at, fwk.DeviceClass))
			if utilfeature.DefaultFeatureGate.Enabled(features.DRAExtendedResource) {
				// Inject updating of the cache before the scheduler event handlers ("chaining")
				// to ensure that the cache gets updated before the scheduler kicks off
				// pod scheduling based on a DeviceClass event.
				//
				// We know that this is a DefaultDRAManager and we know that it
				// uses an ExtendedResourceCache, so no need for type checks.
				erCache := draManager.DeviceClassResolver().(*extendedresourcecache.ExtendedResourceCache)
				erCache.AddEventHandler(handler)
				handler = erCache
			}
			if handlerRegistration, err = informerFactory.Resource().V1().DeviceClasses().Informer().AddEventHandlerWithOptions(
				handler,
				cache.HandlerOptions{Logger: &logger},
			); err != nil {
				return err
			}
			handlers = append(handlers, handlerRegistration)
		case fwk.StorageClass:
			if handlerRegistration, err = informerFactory.Storage().V1().StorageClasses().Informer().AddEventHandlerWithOptions(
				buildEvtResHandler(at, fwk.StorageClass),
				cache.HandlerOptions{Logger: &logger},
			); err != nil {
				return err
			}
			handlers = append(handlers, handlerRegistration)
		case fwk.VolumeAttachment:
			if handlerRegistration, err = informerFactory.Storage().V1().VolumeAttachments().Informer().AddEventHandlerWithOptions(
				buildEvtResHandler(at, fwk.VolumeAttachment),
				cache.HandlerOptions{Logger: &logger},
			); err != nil {
				return err
			}
			handlers = append(handlers, handlerRegistration)
		case fwk.PodGroup, fwk.CompositePodGroup:
			// Do nothing. Registered explicitly.
		default:
			// Tests may not instantiate dynInformerFactory.
			if dynInformerFactory == nil {
				continue
			}
			// GVK is expected to be at least 3-folded, separated by dots.
			// <kind in plural>.<version>.<group>
			// Valid examples:
			// - foos.v1.example.com
			// - bars.v1beta1.a.b.c
			// Invalid examples:
			// - foos.v1 (2 sections)
			// - foo.v1.example.com (the first section should be plural)
			if strings.Count(string(gvk), ".") < 2 {
				utilruntime.HandleErrorWithLogger(logger, nil, "Incorrect event registration", "gvk", gvk)
				continue
			}
			// Fall back to try dynamic informers.
			gvr, _ := schema.ParseResourceArg(string(gvk))
			dynInformer := dynInformerFactory.ForResource(*gvr).Informer()
			if handlerRegistration, err = dynInformer.AddEventHandlerWithOptions(
				buildEvtResHandler(at, gvk),
				cache.HandlerOptions{Logger: &logger},
			); err != nil {
				return err
			}
			handlers = append(handlers, handlerRegistration)
		}
	}
	sched.registeredHandlers = handlers
	return nil
}
