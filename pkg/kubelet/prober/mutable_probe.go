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

package prober

import (
	"time"

	apiequality "k8s.io/apimachinery/pkg/api/equality"
	kubecontainer "k8s.io/kubernetes/pkg/kubelet/container"
	"k8s.io/kubernetes/pkg/kubelet/prober/results"
)

func (w *containerBoundWorker) updateProbe(target probeTarget) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.ctx.Err() != nil {
		return
	}

	old := w.spec
	next := probeSpec(w.probeType, &target.container)
	w.pod = target.pod
	w.container = target.container
	w.podIPs = target.podIPs
	if apiequality.Semantic.DeepEqual(old, next) {
		return
	}
	w.spec = next

	enabledChanged := old == nil || next == nil
	executionChanged := enabledChanged || old.TimeoutSeconds != next.TimeoutSeconds || !apiequality.Semantic.DeepEqual(old.ProbeHandler, next.ProbeHandler)
	if executionChanged || old.SuccessThreshold != next.SuccessThreshold || old.FailureThreshold != next.FailureThreshold {
		w.resultRun = 0
	}
	if executionChanged {
		if w.cancelAttempt != nil {
			w.cancelAttempt()
		}
		w.completed = time.Time{}
		w.due = time.Now()
	} else if old.PeriodSeconds != next.PeriodSeconds || (!w.hasProbed && old.InitialDelaySeconds != next.InitialDelaySeconds) {
		w.due = time.Now()
		if !w.completed.IsZero() {
			w.due = w.completed.Add(probePeriod(next))
		}
	}
	if enabledChanged {
		if next == nil {
			w.resultsManager.Remove(w.containerID)
		} else {
			// Re-adding startup to a running container preserves its started state.
			w.hold = w.probeType == kubecontainer.StartupProbe
			value := initialValue(w.probeType)
			if w.hold {
				value = results.Success
			}
			w.resultsManager.Set(w.ctx, w.containerID, value, target.pod)
		}
	}
	if next != nil && !w.hasProbed {
		initialDeadline := w.startedAt.Add(time.Duration(next.InitialDelaySeconds) * time.Second)
		if w.due.Before(initialDeadline) {
			w.due = initialDeadline
		}
	}
	select {
	case w.updated <- struct{}{}:
	default:
	}
}

func (w *containerBoundWorker) stop() {
	if w.updated != nil {
		// Serialize cancellation with publication before the manager removes the
		// result. With immutable probes, cancellation must unblock a pending Set.
		w.mu.Lock()
		defer w.mu.Unlock()
	}
	w.cancel()
}
