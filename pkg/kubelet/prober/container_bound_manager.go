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
	"sync"
	"time"

	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/client-go/tools/record"
	"k8s.io/component-base/metrics"
	"k8s.io/klog/v2"
	podutil "k8s.io/kubernetes/pkg/api/v1/pod"
	kubecontainer "k8s.io/kubernetes/pkg/kubelet/container"
	"k8s.io/kubernetes/pkg/kubelet/prober/results"
	kubeutil "k8s.io/kubernetes/pkg/kubelet/util"
)

// containerKey uniquely identifies a container slot within a pod.
type containerKey struct {
	podUID        types.UID
	containerName string
}

// probeMetricLabels contains metadata shared by the result and duration metrics for a probe.
type probeMetricLabels struct {
	podUID        types.UID
	podName       string
	podNamespace  string
	containerName string
	probeType     kubecontainer.ProbeType
}

// Keep the instance ID after the last worker exits so reconciliation can
// distinguish a completed probe from a container that needs adoption.
type containerProbeState struct {
	containerID kubecontainer.ContainerID
	workers     map[kubecontainer.ProbeType]*containerBoundWorker
}

func (s *containerProbeState) stopWorkers(probeTypes kubecontainer.ProbeType) {
	for probeType, w := range s.workers {
		if probeType&probeTypes != 0 {
			w.cancel()
			delete(s.workers, probeType)
		}
	}
}

// containerBoundManager binds each worker to one container ID so stale lifecycle
// events cannot affect a replacement container.
type containerBoundManager struct {
	// mu guards containers, their workers, and probedMetrics.
	mu sync.Mutex

	containers map[containerKey]*containerProbeState

	// Keep labels after workers exit to delete metric series on pod removal.
	probedMetrics map[probeKey]probeMetricLabels

	// Outlive pod sync cancellation so readiness probes continue during termination.
	ctx context.Context

	prober *prober

	readinessManager results.Manager
	livenessManager  results.Manager
	startupManager   results.Manager
}

func NewContainerBoundManager(
	ctx context.Context,
	livenessManager results.Manager,
	readinessManager results.Manager,
	startupManager results.Manager,
	runner kubecontainer.CommandRunner,
	recorder record.EventRecorderLogger) Manager {

	return &containerBoundManager{
		ctx:              ctx,
		prober:           newProber(runner, recorder),
		containers:       make(map[containerKey]*containerProbeState),
		probedMetrics:    make(map[probeKey]probeMetricLabels),
		readinessManager: readinessManager,
		livenessManager:  livenessManager,
		startupManager:   startupManager,
	}
}

// SyncPod reconciles workers after kubelet restarts, container crashes,
// or missed lifecycle events.
func (m *containerBoundManager) SyncPod(ctx context.Context, pod *v1.Pod, podStatus *kubecontainer.PodStatus) {
	if podStatus == nil {
		return
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	containers := probedContainers(pod)
	wanted := sets.New[string]()
	for _, container := range containers {
		wanted.Insert(container.Name)
	}
	for key := range m.containers {
		if key.podUID == pod.UID && !wanted.Has(key.containerName) {
			m.stopContainerWorkersLocked(ctx, key)
		}
	}

	for _, container := range containers {
		key := containerKey{pod.UID, container.Name}
		status := runningContainerStatus(podStatus, container.Name)
		if status == nil {
			m.stopContainerWorkersLocked(ctx, key)
			continue
		}

		target := probeTarget{
			pod:         pod,
			container:   container,
			containerID: status.ID,
			podIPs:      podStatus.IPs,
			startedAt:   status.StartedAt,
		}

		if state := m.containers[key]; state != nil && state.containerID == status.ID {
			m.startProbesLocked(ctx, target, false /* adopted */)
			continue
		}

		m.adoptLocked(ctx, target)
	}
}

// adoptLocked restores probe state from API status until live probes take over.
func (m *containerBoundManager) adoptLocked(ctx context.Context, target probeTarget) {
	// Only trust reported API status if it matches this specific container instance.
	reported := apiContainerStatus(target.pod, target.container.Name)
	if reported != nil && reported.ContainerID != target.containerID.String() {
		reported = nil
	}

	if target.container.StartupProbe != nil {
		// Preserve started state to avoid re-running passed startup probes or blocking sidecars.
		result := results.Unknown
		if reported != nil && reported.Started != nil && *reported.Started {
			result = results.Success
		}
		m.startupManager.Seed(target.containerID, result)
	}
	if target.container.ReadinessProbe != nil {
		// The node controller may clear PodReady without changing container readiness.
		// Do not restore stale readiness until a live probe succeeds.
		result := results.Failure
		if reported != nil && reported.Ready && podutil.IsPodReady(target.pod) {
			result = results.Success
		}
		m.readinessManager.Seed(target.containerID, result)
	}
	if target.container.LivenessProbe != nil {
		// Seed liveness as Success to avoid killing surviving containers before live probes run.
		m.livenessManager.Seed(target.containerID, results.Success)
	}

	klog.FromContext(ctx).V(4).Info("Adopting probes for a running container", "pod", klog.KObj(target.pod),
		"containerName", target.container.Name, "containerID", target.containerID.String())
	m.startProbesLocked(ctx, target, true /* adopted */)
}

func (m *containerBoundManager) stopContainerWorkersLocked(ctx context.Context, key containerKey) {
	state := m.containers[key]
	if state == nil {
		return
	}
	for probeType, w := range state.workers {
		klog.FromContext(ctx).V(4).Info("Stopping probe worker for a container that is no longer running",
			"probeType", probeType, "podUID", key.podUID, "containerName", key.containerName, "containerID", w.containerID.String())
	}
	m.removeContainerLocked(key, state)
}

func (m *containerBoundManager) removeContainerLocked(key containerKey, state *containerProbeState) {
	state.stopWorkers(kubecontainer.AllProbes)
	m.removeResults(state.containerID)
	delete(m.containers, key)
}

// StartProbes starts probing a container instance that has just started. It is
// called from the container runtime once CRI StartContainer has succeeded, and
// is idempotent for a given container ID.
func (m *containerBoundManager) StartProbes(ctx context.Context, pod *v1.Pod, container *v1.Container, containerID kubecontainer.ContainerID, podIPs []string, startedAt time.Time) {
	if !hasProbe(container) {
		return
	}

	target := probeTarget{
		pod:         pod,
		container:   *container,
		containerID: containerID,
		podIPs:      podIPs,
		startedAt:   startedAt,
	}

	m.mu.Lock()
	defer m.mu.Unlock()
	m.startProbesLocked(ctx, target, false /* adopted */)
}

func (m *containerBoundManager) startProbesLocked(ctx context.Context, target probeTarget, adopted bool) {
	key := containerKey{target.pod.UID, target.container.Name}
	state := m.containers[key]
	if state == nil || state.containerID != target.containerID {
		if state != nil {
			for probeType, w := range state.workers {
				klog.FromContext(ctx).V(4).Info("Stopping probe worker for a replaced container", "probeType", probeType,
					"podUID", key.podUID, "containerName", key.containerName, "staleContainerID", w.containerID.String(), "containerID", target.containerID.String())
			}
			m.removeContainerLocked(key, state)
		}
		state = &containerProbeState{containerID: target.containerID}
		m.containers[key] = state
	}

	if target.container.StartupProbe != nil && !m.startupSucceeded(target.containerID) {
		// Gate readiness and liveness workers on startup probe completion.
		m.ensureWorkerLocked(ctx, state, kubecontainer.StartupProbe, target, adopted)
		return
	}

	m.ensureWorkerLocked(ctx, state, kubecontainer.ReadinessProbe, target, adopted)
	m.ensureWorkerLocked(ctx, state, kubecontainer.LivenessProbe, target, adopted)
}

func (m *containerBoundManager) ensureWorkerLocked(ctx context.Context, state *containerProbeState, probeType kubecontainer.ProbeType, target probeTarget, adopted bool) {
	if probeSpec(probeType, &target.container) == nil || state.workers[probeType] != nil {
		return
	}

	resultsManager := m.resultsManager(probeType)
	cached, known := resultsManager.Get(target.containerID)

	if known && isTerminalResult(probeType, cached) {
		// Do not re-probe instances already failed by a terminal probe verdict.
		return
	}

	// Initialization must not block on the updates channel while holding m.mu.
	if !known {
		resultsManager.Seed(target.containerID, initialValue(probeType))
	}

	opts := containerBoundWorkerOptions{
		probeType:      probeType,
		target:         target,
		prober:         m.prober,
		resultsManager: resultsManager,
		adopted:        adopted,
		onExit:         m.onWorkerExit,
	}
	if probeType == kubecontainer.StartupProbe {
		opts.onStartupSucceeded = m.onStartupSucceeded
	}

	key := probeKey{target.pod.UID, target.container.Name, probeType}
	m.probedMetrics[key] = probeMetricLabels{
		podUID:        target.pod.UID,
		podName:       target.pod.Name,
		podNamespace:  target.pod.Namespace,
		containerName: target.container.Name,
		probeType:     probeType,
	}

	w := newContainerBoundWorker(m.ctx, opts)
	if state.workers == nil {
		state.workers = make(map[kubecontainer.ProbeType]*containerBoundWorker)
	}
	state.workers[probeType] = w
	klog.FromContext(ctx).V(4).Info("Starting probe worker", "probeType", probeType, "pod", klog.KObj(target.pod),
		"podUID", target.pod.UID, "containerName", target.container.Name, "containerID", target.containerID.String())
	go w.run()
}

// onStartupSucceeded runs on the startup worker's goroutine before it exits.
func (m *containerBoundManager) onStartupSucceeded(w *containerBoundWorker) {
	m.mu.Lock()
	defer m.mu.Unlock()

	state := m.containers[containerKey{w.pod.UID, w.container.Name}]
	if state == nil || state.workers[kubecontainer.StartupProbe] != w {
		// Skip if container was stopped or replaced while the startup probe was in flight.
		return
	}

	m.ensureWorkerLocked(m.ctx, state, kubecontainer.ReadinessProbe, w.probeTarget, w.adopted)
	m.ensureWorkerLocked(m.ctx, state, kubecontainer.LivenessProbe, w.probeTarget, w.adopted)
}

// StopProbes stops the specified probe types bound to this container instance.
// Keep cached results until reconciliation, replacement, or pod removal.
func (m *containerBoundManager) StopProbes(containerID kubecontainer.ContainerID, probeTypes kubecontainer.ProbeType) {
	m.mu.Lock()
	defer m.mu.Unlock()

	for _, state := range m.containers {
		if state.containerID == containerID {
			state.stopWorkers(probeTypes)
			return
		}
	}
}

func (m *containerBoundManager) onWorkerExit(w *containerBoundWorker) {
	m.mu.Lock()
	defer m.mu.Unlock()

	state := m.containers[containerKey{w.pod.UID, w.container.Name}]
	if state == nil || state.containerID != w.containerID {
		// A cancelled probe may finish after teardown removed its cached result.
		w.resultsManager.Remove(w.containerID)
	} else if state.workers[w.probeType] == w {
		delete(state.workers, w.probeType)
	}
	// This worker may have published metrics after pod removal cancelled it.
	key := probeKey{w.pod.UID, w.container.Name, w.probeType}
	if _, tracked := m.probedMetrics[key]; !tracked {
		deleteMetricSeries(probeMetricLabels{w.pod.UID, w.pod.Name, w.pod.Namespace, w.container.Name, w.probeType})
	}
}

// StopLivenessAndStartup stops the pod's liveness and startup workers. Kept on
// Manager for backwards compatibility with the legacy probe manager.
func (m *containerBoundManager) StopLivenessAndStartup(pod *v1.Pod) {
	m.mu.Lock()
	defer m.mu.Unlock()

	for key, state := range m.containers {
		if key.podUID == pod.UID {
			state.stopWorkers(kubecontainer.LivenessProbe | kubecontainer.StartupProbe)
		}
	}
}

// RemovePod stops all of the pod's probes and forgets their results.
func (m *containerBoundManager) RemovePod(pod *v1.Pod) {
	m.removePodWorkers(func(podUID types.UID) bool { return podUID == pod.UID })
}

// CleanupPods stops probes for pods that should no longer run (e.g. deleted while
// kubelet was down).
func (m *containerBoundManager) CleanupPods(desiredPods map[types.UID]sets.Empty) {
	m.removePodWorkers(func(podUID types.UID) bool {
		_, desired := desiredPods[podUID]
		return !desired
	})
}

func (m *containerBoundManager) removePodWorkers(match func(types.UID) bool) {
	m.mu.Lock()
	defer m.mu.Unlock()

	for key, state := range m.containers {
		if match(key.podUID) {
			m.removeContainerLocked(key, state)
		}
	}

	// Metric series are scoped by pod and container name rather than container instance.
	// Delete them only when the pod is removed to preserve counters across container restarts.
	for key, labels := range m.probedMetrics {
		if !match(key.podUID) {
			continue
		}
		deleteMetricSeries(labels)
		delete(m.probedMetrics, key)
	}
}

func (l probeMetricLabels) prometheusLabels() (result, duration metrics.Labels) {
	duration = metrics.Labels{
		"probe_type": l.probeType.String(),
		"container":  l.containerName,
		"pod":        l.podName,
		"namespace":  l.podNamespace,
	}
	result = deepCopyPrometheusLabels(duration)
	result["pod_uid"] = string(l.podUID)
	return result, duration
}

func deleteMetricSeries(l probeMetricLabels) {
	basicLabels, proberDurationLabels := l.prometheusLabels()
	for _, result := range []string{probeResultSuccessful, probeResultFailed, probeResultUnknown} {
		lbls := deepCopyPrometheusLabels(basicLabels)
		lbls["result"] = result
		ProberResults.Delete(lbls)
	}
	ProberDuration.Delete(proberDurationLabels)
}

func (m *containerBoundManager) removeResults(containerID kubecontainer.ContainerID) {
	m.readinessManager.Remove(containerID)
	m.livenessManager.Remove(containerID)
	m.startupManager.Remove(containerID)
}

func (m *containerBoundManager) resultsManager(probeType kubecontainer.ProbeType) results.Manager {
	switch probeType {
	case kubecontainer.ReadinessProbe:
		return m.readinessManager
	case kubecontainer.LivenessProbe:
		return m.livenessManager
	case kubecontainer.StartupProbe:
		return m.startupManager
	}
	return nil
}

func (m *containerBoundManager) startupSucceeded(containerID kubecontainer.ContainerID) bool {
	result, ok := m.startupManager.Get(containerID)
	return ok && result == results.Success
}

// UpdatePodStatus updates Started and Ready container conditions directly from
// cached probe results.
func (m *containerBoundManager) UpdatePodStatus(ctx context.Context, pod *v1.Pod, _ *v1.PodStatus, podStatus *v1.PodStatus) {
	logger := klog.FromContext(ctx)

	for i := range podStatus.ContainerStatuses {
		containerStatus := &podStatus.ContainerStatuses[i]
		containerSpec := findContainerSpec(pod.Spec.Containers, containerStatus.Name)

		started := m.isContainerStarted(logger, containerStatus, containerSpec)
		containerStatus.Started = &started
		if !started {
			containerStatus.Ready = false
			continue
		}
		containerStatus.Ready = m.isContainerReady(logger, containerStatus, containerSpec)
	}

	for i := range podStatus.InitContainerStatuses {
		containerStatus := &podStatus.InitContainerStatuses[i]

		initContainer, ok := kubeutil.GetContainerByIndex(pod.Spec.InitContainers, podStatus.InitContainerStatuses, i)
		if !ok {
			logger.V(4).Info("Mismatch between pod spec and status, likely programmer error", "pod", klog.KObj(pod), "containerName", containerStatus.Name)
			continue
		}

		started := m.isContainerStarted(logger, containerStatus, &initContainer)
		containerStatus.Started = &started

		if !podutil.IsRestartableInitContainer(&initContainer) {
			// A plain init container is "ready" once it has done its job.
			if containerStatus.State.Terminated != nil && containerStatus.State.Terminated.ExitCode == 0 {
				containerStatus.Ready = true
			} else {
				containerStatus.Ready = false
			}
			continue
		}

		if !started {
			containerStatus.Ready = false
			continue
		}
		containerStatus.Ready = m.isContainerReady(logger, containerStatus, &initContainer)
	}
}

func (m *containerBoundManager) isContainerStarted(logger klog.Logger, containerStatus *v1.ContainerStatus, containerSpec *v1.Container) bool {
	if containerStatus.State.Running == nil {
		return false
	}
	if containerSpec == nil || containerSpec.StartupProbe == nil {
		return true
	}
	result, ok := m.startupManager.Get(kubecontainer.ParseContainerID(logger, containerStatus.ContainerID))
	return ok && result == results.Success
}

// Only call isContainerReady for a started container.
func (m *containerBoundManager) isContainerReady(logger klog.Logger, containerStatus *v1.ContainerStatus, containerSpec *v1.Container) bool {
	if containerStatus.State.Running == nil {
		return false
	}
	if containerSpec == nil {
		return false
	}
	if containerSpec.ReadinessProbe == nil {
		return true
	}
	result, ok := m.readinessManager.Get(kubecontainer.ParseContainerID(logger, containerStatus.ContainerID))
	return ok && result == results.Success
}

// workerCount returns the total number of probe workers. For testing.
func (m *containerBoundManager) workerCount() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	count := 0
	for _, state := range m.containers {
		count += len(state.workers)
	}
	return count
}

// probedContainers returns all regular and restartable init containers with defined probes.
func probedContainers(pod *v1.Pod) []v1.Container {
	var probed []v1.Container
	for _, c := range pod.Spec.Containers {
		if hasProbe(&c) {
			probed = append(probed, c)
		}
	}
	for _, c := range pod.Spec.InitContainers {
		if podutil.IsRestartableInitContainer(&c) && hasProbe(&c) {
			probed = append(probed, c)
		}
	}
	return probed
}

func hasProbe(container *v1.Container) bool {
	return container.ReadinessProbe != nil || container.LivenessProbe != nil || container.StartupProbe != nil
}

// runningContainerStatus only considers the newest instance of the container.
func runningContainerStatus(podStatus *kubecontainer.PodStatus, containerName string) *kubecontainer.Status {
	status := podStatus.FindContainerStatusByName(containerName)
	if status != nil && status.State == kubecontainer.ContainerStateRunning {
		return status
	}
	return nil
}

func apiContainerStatus(pod *v1.Pod, containerName string) *v1.ContainerStatus {
	if status, ok := podutil.GetContainerStatus(pod.Status.ContainerStatuses, containerName); ok {
		return &status
	}
	if status, ok := podutil.GetContainerStatus(pod.Status.InitContainerStatuses, containerName); ok {
		return &status
	}
	return nil
}

func findContainerSpec(containers []v1.Container, containerName string) *v1.Container {
	for i := range containers {
		if containers[i].Name == containerName {
			return &containers[i]
		}
	}
	return nil
}

func probeSpec(probeType kubecontainer.ProbeType, container *v1.Container) *v1.Probe {
	switch probeType {
	case kubecontainer.ReadinessProbe:
		return container.ReadinessProbe
	case kubecontainer.LivenessProbe:
		return container.LivenessProbe
	case kubecontainer.StartupProbe:
		return container.StartupProbe
	}
	return nil
}

// isTerminalResult reports whether a result ends probing of a container instance
// due to a failed liveness or startup probe.
func isTerminalResult(probeType kubecontainer.ProbeType, result results.Result) bool {
	return (probeType == kubecontainer.LivenessProbe || probeType == kubecontainer.StartupProbe) && result == results.Failure
}

func initialValue(probeType kubecontainer.ProbeType) results.Result {
	switch probeType {
	case kubecontainer.ReadinessProbe:
		// Not ready until proven ready.
		return results.Failure
	case kubecontainer.LivenessProbe:
		// Never kill a container over a probe that has not run.
		return results.Success
	default:
		return results.Unknown
	}
}
