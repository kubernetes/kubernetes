/*
Copyright 2024 The Kubernetes Authors.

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

package queue

import (
	"slices"
	"sync"
	"sync/atomic"

	v1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	listersv1 "k8s.io/client-go/listers/core/v1"
	"k8s.io/klog/v2"
	fwk "k8s.io/kube-scheduler/framework"
	"k8s.io/kubernetes/pkg/scheduler/framework"
)

// nominator is a structure that stores pods nominated to run on nodes.
// It exists because nominatedNodeName of pod objects stored in the structure
// may be different than what scheduler has here. We should be able to find pods
// by their UID and update/delete them.
type nominator struct {
	// nLock synchronizes all operations related to nominator.
	// It should not be used anywhere else.
	// Caution: DO NOT take ("SchedulingQueue.lock" or "activeQueue.lock" or "backoffQueue.lock") after taking "nLock".
	// You should always take "SchedulingQueue.lock" and "activeQueue.lock" and "backoffQueue.lock" first,
	// otherwise the nominator could end up in deadlock.
	// Correct locking order is: SchedulingQueue.lock > activeQueue.lock = backoffQueue.lock > nLock.
	nLock sync.RWMutex

	// podLister is used to verify if the given pod is alive.
	podLister listersv1.PodLister
	// nominatedPods is a map keyed by a node name and the value is a list of
	// pods which are nominated to run on the node. These are pods which can be in
	// the activeQ or unschedulableEntities.
	nominatedPods map[string][]podRef
	// nominatedPodToNode is map keyed by a Pod UID to the node name where it is
	// nominated.
	nominatedPodToNode map[types.UID]string

	// draPreemption is whether the DRAPreemption feature gate is enabled, see
	// TracksNominationInMemory.
	draPreemption bool
	// genericWorkload is whether the GenericWorkload feature gate is enabled.
	// A pod with a scheduling group is scheduled as a pod of a pod group only
	// if it is.
	genericWorkload bool
	// changes holds the nomination changes that the PriorityQueue has not
	// processed yet. They are recorded under nLock. Processing them needs
	// the activeQ and backoffQ locks, which must not be acquired while nLock
	// is held, so PriorityQueue.processNominationChangesUnlocked does it.
	changes []nominationChange
}

// nominationChange describes a change of the node that a pod is nominated to
// in memory, or an explicit nomination to the node that the pod is already
// nominated to, which replaces the previous nomination. An empty node name
// means that the pod is not nominated.
type nominationChange struct {
	// pod is the pod object associated with the change. Spec.NodeName is
	// non-empty only when the nomination ended because the scheduler assumed
	// the pod and Reserve and Permit succeeded.
	pod         *v1.Pod
	oldNodeName string
	newNodeName string
}

func newPodNominator(podLister listersv1.PodLister, draPreemption, genericWorkload bool) *nominator {
	return &nominator{
		podLister:          podLister,
		nominatedPods:      make(map[string][]podRef),
		nominatedPodToNode: make(map[types.UID]string),
		draPreemption:      draPreemption,
		genericWorkload:    genericWorkload,
	}
}

// TracksNominationInMemory reports whether the nomination of pod in the
// nominator takes precedence over pod objects whose nominated node name did
// not change. It returns true if the DRAPreemption feature gate is enabled
// and pod is not a pod of a pod group.
//
// Pods of pod groups are excluded in alpha: a pod group scheduling cycle
// removes the nomination of a pod and restores it from the pod object for
// every placement that it tries. A pod with a scheduling group is a pod of a
// pod group only if the GenericWorkload feature gate is enabled.
//
// The scheduler nominates a pod in memory before it patches the pod, so pod
// objects from the informer can lag behind the nominator. When
// TracksNominationInMemory returns true:
//   - AddNominatedPod with ModeNoop keeps the node from the nominator instead
//     of using pod.Status.NominatedNodeName.
//   - UpdateNominatedPod keeps the node from the nominator if the old and the
//     new pod object have the same nominated node name.
//   - The nominator records every change of the nomination in changes, so
//     that the PriorityQueue can requeue the pods blocked by the nomination.
func (npm *nominator) TracksNominationInMemory(pod *v1.Pod) bool {
	if !npm.draPreemption {
		return false
	}
	if npm.genericWorkload && pod.Spec.SchedulingGroup != nil {
		return false
	}
	return true
}

// recordChangeUnlocked records a nomination change of a tracked pod if the
// pod is no longer nominated to oldNodeName. It records nothing if the
// nominator removed and re-added the same nomination, which it does for every
// pod update, or if a pod update left the nomination in memory unchanged.
//
// If replaceSameNode is true and the pod is still nominated to oldNodeName,
// it records a change with the same old and new node. Callers set it for an
// explicit nomination (ModeOverride), which replaces the previous nomination
// to that node: NominationExtensions.PrepareNomination may have returned
// different resources for it.
//
// assumed reports whether the scheduler assumed pod and Reserve and Permit
// succeeded; otherwise Spec.NodeName is cleared so stale or rejected pod
// copies are not mistaken for an active assumption.
func (npm *nominator) recordChangeUnlocked(pod *v1.Pod, oldNodeName string, replaceSameNode, assumed bool) {
	if !npm.TracksNominationInMemory(pod) {
		return
	}
	newNodeName := npm.nominatedPodToNode[pod.UID]
	if newNodeName != oldNodeName || (replaceSameNode && newNodeName != "") {
		if !assumed && pod.Spec.NodeName != "" {
			podCopy := *pod
			podCopy.Spec.NodeName = ""
			pod = &podCopy
		}
		npm.changes = append(npm.changes, nominationChange{pod: pod, oldNodeName: oldNodeName, newNodeName: newNodeName})
	}
}

// popAllChanges returns the recorded nomination changes and clears them.
func (npm *nominator) popAllChanges() []nominationChange {
	if !npm.draPreemption {
		return nil
	}
	npm.nLock.Lock()
	defer npm.nLock.Unlock()
	changes := npm.changes
	npm.changes = nil
	return changes
}

// addNominatedPod adds a pod to the nominated pods of the given node.
// This is called during the preemption process when a node is nominated to run
// the pod. We update the nominator's structure before sending an API request to update the pod
// object, to avoid races with the following scheduling cycles.
func (npm *nominator) addNominatedPod(logger klog.Logger, pi fwk.PodInfo, nominatingInfo *fwk.NominatingInfo) {
	npm.nLock.Lock()
	oldNodeName := npm.nominatedPodToNode[pi.GetPod().UID]
	npm.addNominatedPodUnlocked(logger, pi, nominatingInfo)
	npm.recordChangeUnlocked(pi.GetPod(), oldNodeName, nominatingInfo.Mode() == fwk.ModeOverride, false /* assumed */)
	npm.nLock.Unlock()
}

func (npm *nominator) addNominatedPodUnlocked(logger klog.Logger, pi fwk.PodInfo, nominatingInfo *fwk.NominatingInfo) {
	nominatedNode, nominated := npm.nominatedPodToNode[pi.GetPod().UID]
	// Always delete the pod if it already exists, to ensure we never store more than
	// one instance of the pod.
	npm.deleteUnlocked(pi.GetPod())

	var nodeName string
	if nominatingInfo.Mode() == fwk.ModeOverride {
		nodeName = nominatingInfo.NominatedNodeName
	} else if nominatingInfo.Mode() == fwk.ModeNoop {
		nodeName = pi.GetPod().Status.NominatedNodeName
		if nominated && npm.TracksNominationInMemory(pi.GetPod()) {
			// The pod object may not show the nomination in memory yet.
			nodeName = nominatedNode
		}
	}

	// Empty nodeName clears nomination; do not key nominatedPods by "".
	if nodeName == "" {
		return
	}

	if npm.podLister != nil {
		// If the pod was removed or if it was already scheduled, don't nominate it.
		updatedPod, err := npm.podLister.Pods(pi.GetPod().Namespace).Get(pi.GetPod().Name)
		if err != nil {
			logger.V(4).Info("Pod doesn't exist in podLister, aborted adding it to the nominator", "pod", klog.KObj(pi.GetPod()))
			return
		}
		if updatedPod.Spec.NodeName != "" {
			logger.V(4).Info("Pod is already scheduled to a node, aborted adding it to the nominator", "pod", klog.KObj(pi.GetPod()), "node", updatedPod.Spec.NodeName)
			return
		}
		if updatedPod.UID != pi.GetPod().UID {
			// Nominations are keyed by UID and cleaned up on informer events, which now carry
			// updatedPod.UID. Recording the old UID would leak permanently, and nominatedPodToInfo
			// (which looks up by namespace/name) would charge the recreated Pod against the node.
			logger.V(4).Info("Pod was recreated with a different UID, aborted adding the previous instance to the nominator", "pod", klog.KObj(pi.GetPod()), "staleUID", pi.GetPod().UID, "currentUID", updatedPod.UID)
			return
		}
	}

	npm.nominatedPodToNode[pi.GetPod().UID] = nodeName
	for _, np := range npm.nominatedPods[nodeName] {
		if np.uid == pi.GetPod().UID {
			logger.V(4).Info("Pod already exists in the nominator", "pod", np.uid)
			return
		}
	}
	npm.nominatedPods[nodeName] = append(npm.nominatedPods[nodeName], podToRef(pi.GetPod()))
}

// UpdateNominatedPod updates the <oldPod> with <newPod>.
func (npm *nominator) UpdateNominatedPod(logger klog.Logger, oldPod *v1.Pod, newPodInfo fwk.PodInfo) {
	npm.nLock.Lock()
	defer npm.nLock.Unlock()
	nominatedNode, nominated := npm.nominatedPodToNode[oldPod.UID]
	// In some cases, an Update event with no "NominatedNode" present is received right
	// after a node("NominatedNode") is reserved for this pod in memory.
	// In this case, we need to keep reserving the NominatedNode when updating the pod pointer.
	var nominatingInfo *fwk.NominatingInfo
	// We won't fall into below `if` block if the Update event represents:
	// (1) NominatedNode info is added
	// (2) NominatedNode info is updated
	// (3) NominatedNode info is removed
	//
	// For a pod tracked in memory (TracksNominationInMemory), the same applies
	// to any Update event with unchanged NominatedNode info: both pod objects
	// may lag behind the NominatedNode reserved in memory.
	oldNodeName, newNodeName := nominatedNodeName(oldPod), nominatedNodeName(newPodInfo.GetPod())
	if (oldNodeName == "" && newNodeName == "") || (npm.TracksNominationInMemory(oldPod) && oldNodeName == newNodeName) {
		if nominated {
			// This is the only case we should continue reserving the NominatedNode
			nominatingInfo = &fwk.NominatingInfo{
				NominatingMode:    fwk.ModeOverride,
				NominatedNodeName: nominatedNode,
			}
		}
	}
	// We update irrespective of the nominatedNodeName changed or not, to ensure
	// that pod pointer is updated.
	npm.deleteUnlocked(oldPod)
	npm.addNominatedPodUnlocked(logger, newPodInfo, nominatingInfo)
	npm.recordChangeUnlocked(newPodInfo.GetPod(), nominatedNode, false /* replaceSameNode */, false /* assumed */)
}

// deleteNominatedPodIfExists deletes <pod> from nominatedPods.
func (npm *nominator) deleteNominatedPodIfExists(pod *v1.Pod, assumed bool) {
	npm.nLock.Lock()
	oldNodeName := npm.nominatedPodToNode[pod.UID]
	npm.deleteUnlocked(pod)
	npm.recordChangeUnlocked(pod, oldNodeName, false /* replaceSameNode */, assumed)
	npm.nLock.Unlock()
}

// isNominated returns true if the pod is nominated in memory.
func (npm *nominator) isNominated(uid types.UID) bool {
	npm.nLock.RLock()
	defer npm.nLock.RUnlock()
	_, nominated := npm.nominatedPodToNode[uid]
	return nominated
}

func (npm *nominator) deleteUnlocked(p *v1.Pod) {
	nnn, ok := npm.nominatedPodToNode[p.UID]
	if !ok {
		return
	}
	for i, np := range npm.nominatedPods[nnn] {
		if np.uid == p.UID {
			npm.nominatedPods[nnn] = append(npm.nominatedPods[nnn][:i], npm.nominatedPods[nnn][i+1:]...)
			if len(npm.nominatedPods[nnn]) == 0 {
				delete(npm.nominatedPods, nnn)
			}
			break
		}
	}
	delete(npm.nominatedPodToNode, p.UID)
}

func (npm *nominator) nominatedPodsForNode(nodeName string) []podRef {
	npm.nLock.RLock()
	defer npm.nLock.RUnlock()
	return slices.Clone(npm.nominatedPods[nodeName])
}

// NominatedNodeName implements framework.NominatedNodeNameGetter.
func (npm *nominator) NominatedNodeName(pod *v1.Pod) string {
	if !npm.TracksNominationInMemory(pod) {
		return nominatedNodeName(pod)
	}
	npm.nLock.RLock()
	defer npm.nLock.RUnlock()
	return npm.nominatedPodToNode[pod.UID]
}

// nominatedNodeName returns nominated node name of a Pod.
func nominatedNodeName(pod *v1.Pod) string {
	return pod.Status.NominatedNodeName
}

type podRef struct {
	name            string
	namespace       string
	uid             types.UID
	schedulingGroup *v1.PodSchedulingGroup
	// calculated is shared by all copies of this podRef.
	calculated *atomic.Pointer[framework.PodInfo]
}

// withResources returns a PodInfo with the content of pInfo and with its
// resources already calculated, which copies of it keep. Filtering asks for
// the nominated pods of every node in every scheduling cycle, so the PodInfo is
// reused until the pod object is replaced. It is shared by concurrent readers:
// callers must copy it before they hand it out.
//
// The resources are not calculated in pInfo itself, because concurrent readers
// use it, and because an assumed pod is copied from it and may need others.
//
// The caller must hold the locks that protect pInfo.
func (np podRef) withResources(pInfo *framework.PodInfo) *framework.PodInfo {
	if calculated := np.calculated.Load(); calculated != nil && calculated.Pod == pInfo.Pod {
		return calculated
	}
	calculated := *pInfo
	calculated.CalculateResource()
	np.calculated.Store(&calculated)
	return &calculated
}

func podToRef(pod *v1.Pod) podRef {
	return podRef{
		name:            pod.Name,
		namespace:       pod.Namespace,
		uid:             pod.UID,
		schedulingGroup: pod.Spec.SchedulingGroup,
		calculated:      &atomic.Pointer[framework.PodInfo]{},
	}
}

func (np podRef) toPod() *v1.Pod {
	return &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      np.name,
			Namespace: np.namespace,
			UID:       np.uid,
		},
		Spec: v1.PodSpec{
			SchedulingGroup: np.schedulingGroup,
		},
	}
}
