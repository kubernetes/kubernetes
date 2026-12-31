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
	"context"
	"math/rand"
	"sync"
	"time"

	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/util/runtime"
	kubecontainer "k8s.io/kubernetes/pkg/kubelet/container"
	"k8s.io/kubernetes/pkg/kubelet/prober/results"
)

// probeTarget contains the immutable snapshot of a container instance needed for probing.
type probeTarget struct {
	pod         *v1.Pod
	container   v1.Container
	containerID kubecontainer.ContainerID
	podIPs      []string
	startedAt   time.Time
}

// podIP returns the address the probe handlers dial.
func (t probeTarget) podIP() string {
	if len(t.podIPs) == 0 {
		return ""
	}
	return t.podIPs[0]
}

type containerBoundWorkerOptions struct {
	probeType      kubecontainer.ProbeType
	target         probeTarget
	prober         *prober
	resultsManager results.Manager

	// adopted indicates the container was already running (e.g. after kubelet restart).
	// Initial probe timing is jittered to prevent a thundering herd.
	adopted bool

	onExit             func(*containerBoundWorker)
	mutable            bool
	onStartupSucceeded func(*containerBoundWorker)
}

// containerBoundWorker periodically probes a single container instance for its lifetime.
// A restarted container is assigned a new worker instance.
type containerBoundWorker struct {
	probeTarget
	probeType kubecontainer.ProbeType

	// Each attempt keeps the immutable spec it started with.
	spec *v1.Probe

	// mu orders spec updates, scheduling and result publication. The handler runs
	// outside the lock so an update can cancel a pending probe.
	mu            sync.Mutex
	updated       chan struct{}
	cancelAttempt context.CancelFunc
	due           time.Time
	completed     time.Time
	hasProbed     bool
	hold          bool

	prober         *prober
	resultsManager results.Manager

	adopted            bool
	onExit             func(*containerBoundWorker)
	onStartupSucceeded func(*containerBoundWorker)

	ctx    context.Context
	cancel context.CancelFunc

	probeResultState
}

// newContainerBoundWorker creates a probe worker bound to target. ctx should outlive
// the pod sync context so probes continue running during graceful termination.
func newContainerBoundWorker(ctx context.Context, opts containerBoundWorkerOptions) *containerBoundWorker {
	w := &containerBoundWorker{
		probeTarget:        opts.target,
		probeType:          opts.probeType,
		prober:             opts.prober,
		resultsManager:     opts.resultsManager,
		adopted:            opts.adopted,
		onExit:             opts.onExit,
		onStartupSucceeded: opts.onStartupSucceeded,
	}
	w.ctx, w.cancel = context.WithCancel(ctx)

	w.spec = probeSpec(opts.probeType, &w.container)
	w.due = time.Now().Add(w.firstProbeDelay(w.spec))
	w.probeResultState = newProbeResultState(opts.probeType, w.pod, w.container)
	if opts.mutable {
		w.updated = make(chan struct{}, 1)
	}
	return w
}

// run owns the timer and executes at most one attempt at a time, including when
// a removed probe is re-enabled before its old handler returns.
func (w *containerBoundWorker) run() {
	defer func() {
		w.cancel()
		if w.onExit != nil {
			w.onExit(w)
		}
	}()

	timer := time.NewTimer(0)
	defer timer.Stop()
	for {
		w.mu.Lock()
		var tick <-chan time.Time
		if w.spec != nil && !w.hold {
			timer.Reset(time.Until(w.due))
			tick = timer.C
		} else {
			timer.Stop()
		}
		w.mu.Unlock()

		select {
		case <-w.ctx.Done():
			return
		case <-w.updated:
		case <-tick:
			if !w.doProbe() {
				return
			}
		}
	}
}

func probePeriod(spec *v1.Probe) time.Duration {
	return time.Duration(max(spec.PeriodSeconds, 1)) * time.Second
}

// firstProbeDelay calculates the delay before the first probe run, accounting for
// container start time and adding jitter for adopted containers.
func (w *containerBoundWorker) firstProbeDelay(spec *v1.Probe) time.Duration {
	initialDelay := time.Duration(spec.InitialDelaySeconds) * time.Second
	if initialDelay == 0 {
		// Avoid probing immediately after StartContainer, before the application can initialize.
		initialDelay = time.Second
	}
	delay := max(time.Until(w.startedAt.Add(initialDelay)), 0)
	if w.adopted {
		delay += time.Duration(rand.Float64() * float64(probePeriod(spec)))
	}
	return delay
}

func (w *containerBoundWorker) doProbe() (keepGoing bool) {
	keepGoing = true
	defer func() { _ = recover() }()
	defer runtime.HandleCrashWithContext(w.ctx)

	w.mu.Lock()
	start := time.Now()
	spec := w.spec
	if spec == nil || w.hold || start.Before(w.due) || w.ctx.Err() != nil {
		w.mu.Unlock()
		return true
	}
	ctx := w.ctx
	if w.updated != nil {
		ctx, w.cancelAttempt = context.WithCancel(ctx)
		defer w.cancelAttempt()
	}
	target := w.probeTarget
	w.hasProbed = true
	// Preserve the fixed ticker cadence when mutable probes are disabled, even
	// if a slow handler misses one or more ticks.
	period := probePeriod(spec)
	w.due = start.Add(period - start.Sub(w.due)%period)
	w.mu.Unlock()

	result, err := w.prober.probe(ctx, w.probeType, spec, target.pod, target.podIP(), target.container, target.containerID)
	terminal := w.finishProbe(ctx, result, err, start)
	if terminal && w.probeType == kubecontainer.StartupProbe && result == results.Success && w.onStartupSucceeded != nil {
		// The callback takes the manager lock, which precedes the worker lock.
		w.onStartupSucceeded(w)
	}
	return !terminal || w.updated != nil
}

func (w *containerBoundWorker) finishProbe(ctx context.Context, result results.Result, err error, start time.Time) bool {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.cancelAttempt = nil
	if ctx.Err() != nil {
		// Cancellation also invalidates results from handlers that ignored it.
		return false
	}

	spec := w.spec
	if w.updated != nil {
		w.completed = time.Now()
		w.due = w.completed.Add(probePeriod(spec))
	}
	if err != nil || !w.recordResult(result, spec, start) {
		return false
	}

	w.resultsManager.Set(ctx, w.containerID, result, w.pod)
	w.hold = w.probeType == kubecontainer.StartupProbe || isTerminalResult(w.probeType, result)
	return w.hold
}
