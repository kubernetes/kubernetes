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

package runtime

import (
	"context"
	"errors"
	"sync"

	"k8s.io/apimachinery/pkg/types"
	fwk "k8s.io/kube-scheduler/framework"
)

// podsInPreBindMap is a thread-safe map of the pods that got a node in a
// scheduling cycle and are not bound yet.
//
// An entry is added when the pod passes Permit, also when it has to wait there,
// and it is removed once the pod is bound. When the binding cycle fails before
// the pod was marked as prebound, the entry is canceled and stays for as long as
// the pod is pending, so that a preemption which selected the pod as a victim
// earlier can tell that the pod gave its node back and must not be deleted.
type podsInPreBindMap struct {
	pods map[types.UID]*podInPreBind
	mu   sync.RWMutex
}

// NewPodsInPreBindMap creates an empty podsInPreBindMap.
func NewPodsInPreBindMap() *podsInPreBindMap {
	return &podsInPreBindMap{
		pods: make(map[types.UID]*podInPreBind),
	}
}

// get returns a pod from the map if it exists.
func (pbm *podsInPreBindMap) get(uid types.UID) *podInPreBind {
	pbm.mu.RLock()
	defer pbm.mu.RUnlock()
	return pbm.pods[uid]
}

// add starts tracking a pod when cancel is nil, replacing any entry left by an
// earlier attempt. With a cancel function, it attaches the function to the
// entry of the current attempt, or adds an entry if there is none.
func (pbm *podsInPreBindMap) add(uid types.UID, cancel context.CancelCauseFunc) {
	pbm.mu.Lock()
	defer pbm.mu.Unlock()
	if cancel != nil {
		if bp, ok := pbm.pods[uid]; ok && bp.attach(cancel) {
			return
		}
	}
	pbm.pods[uid] = &podInPreBind{cancel: cancel}
}

// fail cancels the entry of a pod whose binding cycle failed. It does nothing
// if the pod has no entry.
//
// An entry that was marked as prebound is removed instead. Such a pod may have
// made changes that Unreserve cannot revert, or its bind call may have gone
// through although it returned an error, so preemption still has to delete it.
func (pbm *podsInPreBindMap) fail(uid types.UID, cause error) {
	pbm.mu.Lock()
	defer pbm.mu.Unlock()
	if bp, ok := pbm.pods[uid]; ok && !bp.fail(cause) {
		delete(pbm.pods, uid)
	}
}

// remove removes a pod from the map.
func (pbm *podsInPreBindMap) remove(uid types.UID) {
	pbm.mu.Lock()
	defer pbm.mu.Unlock()
	delete(pbm.pods, uid)
}

var _ fwk.PodInPreBind = &podInPreBind{}

// podInPreBind describes a pod that got a node, before the bind was called for it.
type podInPreBind struct {
	finished bool
	canceled bool
	// cause is the reason of the cancellation. It is kept for a cancel
	// function that gets attached after the pod was canceled.
	cause error
	// cancel cancels the context of the binding cycle. It is nil until the
	// binding cycle attaches it, and after it was called.
	cancel context.CancelCauseFunc
	mu     sync.Mutex
}

// CancelPod cancels the context running the preBind phase
// for a given pod.
func (bp *podInPreBind) CancelPod(message string) bool {
	bp.mu.Lock()
	defer bp.mu.Unlock()
	if bp.finished {
		return false
	}
	bp.cancelLocked(errors.New(message))
	return true
}

// MarkPrebound prevents canceling the binding cycle, either after PreBind has
// finished or before a plugin makes changes that cannot be reverted by Unreserve.
func (bp *podInPreBind) MarkPrebound() bool {
	bp.mu.Lock()
	defer bp.mu.Unlock()
	if bp.canceled {
		return false
	}
	bp.finished = true
	return true
}

// attach sets the function that cancels the binding cycle. If the pod was
// canceled already, it calls the function right away. It returns false if the
// entry belongs to a binding cycle that passed PreBind.
func (bp *podInPreBind) attach(cancel context.CancelCauseFunc) bool {
	bp.mu.Lock()
	defer bp.mu.Unlock()
	if bp.finished {
		return false
	}
	if bp.canceled {
		cancel(bp.cause)
		return true
	}
	bp.cancel = cancel
	return true
}

// fail cancels the pod because its binding cycle failed. Like CancelPod, it
// returns false without canceling if the pod was marked as prebound.
func (bp *podInPreBind) fail(cause error) bool {
	bp.mu.Lock()
	defer bp.mu.Unlock()
	if bp.finished {
		return false
	}
	bp.cancelLocked(cause)
	return true
}

func (bp *podInPreBind) cancelLocked(cause error) {
	if bp.canceled {
		return
	}
	bp.canceled = true
	bp.cause = cause
	if bp.cancel != nil {
		bp.cancel(cause)
		// Drop the reference: the entry can outlive the binding cycle.
		bp.cancel = nil
	}
}
