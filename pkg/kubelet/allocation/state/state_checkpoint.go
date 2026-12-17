/*
Copyright 2021 The Kubernetes Authors.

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

package state

import (
	"fmt"
	"path"
	"sync"
	"sync/atomic"

	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/klog/v2"
	podutil "k8s.io/kubernetes/pkg/api/v1/pod"
	"k8s.io/kubernetes/pkg/kubelet/checkpointmanager"
	"k8s.io/kubernetes/pkg/kubelet/checkpointmanager/checksum"
	"k8s.io/kubernetes/pkg/kubelet/checkpointmanager/errors"
)

var _ State = &stateCheckpoint{}

type stateCheckpoint struct {
	// mux serializes the writes of the checkpoint and guards lastChecksum. It is not held while
	// the cache is read or updated, since the cache has its own lock. That way a slow write to
	// the disk does not block the readers.
	mux               sync.Mutex
	cache             *stateMemory
	checkpointManager checkpointmanager.CheckpointManager
	checkpointName    string
	lastChecksum      checksum.Checksum
	// omitV1PodLevelResources leaves the pod-level resources out of the legacy V1 representation.
	// TODO: Remove in v1.39 when the V1 checkpoint format is no longer supported.
	omitV1PodLevelResources bool
	// deferFlush defers checkpoint writes on mutations until Flush is called, letting a
	// caller batch multiple updates (such as across SyncPod) into a single disk sync.
	deferFlush bool
	dirty      atomic.Bool
}

// NewStateCheckpoint creates new State for keeping track of pod resource information with checkpoint backend
func NewStateCheckpoint(logger klog.Logger, stateDir, checkpointName string, maskFn func(*v1.Pod)) (State, error) {
	return newStateCheckpoint(logger, stateDir, checkpointName, maskFn, false, false)
}

// NewActuatedStateCheckpoint is NewStateCheckpoint for the actuated state, whose pod-level
// resources are the effective resources of the pod cgroup. A kubelet that only reads the legacy V1
// representation would take them for explicit pod-level resources, so they are left out of it.
// Mutations only update the in-memory cache and mark the state dirty; callers must call Flush
// to persist accumulated changes to disk.
// TODO: Remove omitV1PodLevelResources in v1.39 when the V1 checkpoint format is no longer supported.
func NewActuatedStateCheckpoint(logger klog.Logger, stateDir, checkpointName string, maskFn func(*v1.Pod)) (State, error) {
	return newStateCheckpoint(logger, stateDir, checkpointName, maskFn, true, true)
}

func newStateCheckpoint(logger klog.Logger, stateDir, checkpointName string, maskFn func(*v1.Pod), omitV1PodLevelResources, deferFlush bool) (State, error) {
	checkpointManager, err := checkpointmanager.NewCheckpointManager(stateDir)
	if err != nil {
		return nil, fmt.Errorf("failed to initialize checkpoint manager for pod resource information tracking: %w", err)
	}

	pods, checksum, migrated, err := restoreState(logger, checkpointManager, checkpointName)
	if err != nil {
		//lint:ignore ST1005 user-facing error message
		return nil, fmt.Errorf("could not restore state from checkpoint: %w, please drain this node and delete pod resource information checkpoint file %q before restarting Kubelet",
			err, path.Join(stateDir, checkpointName))
	}

	stateCheckpoint := &stateCheckpoint{
		cache:                   newStateMemory(logger, pods, maskFn),
		checkpointManager:       checkpointManager,
		checkpointName:          checkpointName,
		lastChecksum:            checksum,
		omitV1PodLevelResources: omitV1PodLevelResources,
		deferFlush:              deferFlush,
	}

	if migrated {
		// Write the migrated state right away, so that the legacy checkpoint is converted only once.
		// A failure is not fatal, since the state is written again on its next update.
		if err := stateCheckpoint.storeState(logger); err != nil {
			logger.Error(err, "Failed to save migrated pod resource information checkpoint")
		}
	}
	return stateCheckpoint, nil
}

// restores state from a checkpoint and creates it if it doesn't exist
// migrated is true if the checkpoint was written in a legacy format, so it has to be written again.
func restoreState(logger klog.Logger, checkpointManager checkpointmanager.CheckpointManager, checkpointName string) (PodMap, checksum.Checksum, bool, error) {
	checkpoint := &Checkpoint{}
	if err := checkpointManager.GetCheckpoint(checkpointName, checkpoint); err != nil {
		if err == errors.ErrCheckpointNotFound {
			return nil, 0, false, nil
		}
		return nil, 0, false, err
	}

	podList, migrated, err := checkpoint.GetPodList()
	if err != nil {
		return nil, 0, false, fmt.Errorf("failed to get pod resource information: %w", err)
	}

	// Nothing else refers to the decoded pods, so they are not deep copied. Each one is moved to
	// its own allocation, so that removing a pod does not keep its data reachable through the list.
	pods := make(PodMap, len(podList.Items))
	for i := range podList.Items {
		pod := podList.Items[i]
		pods[pod.UID] = &pod
	}

	logger.V(2).Info("State checkpoint: restored pod resource state from checkpoint")
	return pods, checkpoint.Checksum, migrated, nil
}

// saves state to a checkpoint. Calls are serialized, and the state is read once it is the call's
// turn to write, so the checkpoint always ends up with the latest state.
func (sc *stateCheckpoint) storeState(logger klog.Logger) error {
	sc.mux.Lock()
	defer sc.mux.Unlock()
	return sc.storeStateLocked(logger)
}

func (sc *stateCheckpoint) storeStateLocked(logger klog.Logger) error {
	// Clear dirty before snapshotting the cache so any concurrent update that
	// finishes after toPodList() will re-arm dirty before returning.
	sc.dirty.Store(false)

	// The cache is not locked while the pods are encoded, since it never modifies a stored pod.
	podList := sc.cache.toPodList()

	checkpoint, err := NewCheckpointV2(podList, sc.omitV1PodLevelResources)
	if err != nil {
		sc.dirty.Store(true)
		return fmt.Errorf("failed to create checkpoint: %w", err)
	}
	if checkpoint.Checksum == sc.lastChecksum {
		// No changes to the checkpoint => no need to re-write it.
		return nil
	}
	err = sc.checkpointManager.CreateCheckpoint(sc.checkpointName, checkpoint)
	if err != nil {
		sc.dirty.Store(true)
		logger.Error(err, "Failed to save pod resource information checkpoint")
		return err
	}
	sc.lastChecksum = checkpoint.Checksum
	return nil
}

func (sc *stateCheckpoint) markUpdated(logger klog.Logger) error {
	if sc.deferFlush {
		sc.dirty.Store(true)
		return nil
	}
	return sc.storeState(logger)
}

// Flush persists any buffered state updates to the checkpoint on disk.
func (sc *stateCheckpoint) Flush(logger klog.Logger) error {
	if !sc.dirty.Load() {
		return nil
	}
	sc.mux.Lock()
	defer sc.mux.Unlock()
	if !sc.dirty.Load() {
		return nil
	}
	return sc.storeStateLocked(logger)
}

// GetContainerResources returns current resources information to a pod's container
func (sc *stateCheckpoint) GetContainerResources(podUID types.UID, containerName string) (v1.ResourceRequirements, bool) {
	return sc.cache.GetContainerResources(podUID, containerName)
}

// GetContainerVolumeMounts returns current volume mounts information for a pod's container
func (sc *stateCheckpoint) GetContainerVolumeMounts(podUID types.UID, containerName string) ([]v1.VolumeMount, bool) {
	return sc.cache.GetContainerVolumeMounts(podUID, containerName)
}

// GetPodVolumes returns current volumes information for a pod
func (sc *stateCheckpoint) GetPodVolumes(podUID types.UID) ([]v1.Volume, bool) {
	return sc.cache.GetPodVolumes(podUID)
}

// GetContainer returns a copy of the stored container of the given type
func (sc *stateCheckpoint) GetContainer(podUID types.UID, containerName string, containerType podutil.ContainerType) (*v1.Container, bool) {
	return sc.cache.GetContainer(podUID, containerName, containerType)
}

// GetPodLevelResources returns current resources information at pod-level
func (sc *stateCheckpoint) GetPodLevelResources(podUID types.UID) (*v1.ResourceRequirements, bool) {
	return sc.cache.GetPodLevelResources(podUID)
}

// GetEmptyDirVolumeLimit returns current resources information for emptyDir volume
func (sc *stateCheckpoint) GetEmptyDirVolumeLimit(podUID types.UID, volumeName string) (*resource.Quantity, bool) {
	return sc.cache.GetEmptyDirVolumeLimit(podUID, volumeName)
}

// GetPodUIDs returns the UIDs of the pods with resource information
func (sc *stateCheckpoint) GetPodUIDs() []types.UID {
	return sc.cache.GetPodUIDs()
}

// GetPod returns current pod resource information
func (sc *stateCheckpoint) GetPod(podUID types.UID) (*v1.Pod, bool) {
	return sc.cache.GetPod(podUID)
}

// GetPodReadOnly returns a read-only reference to the stored pod without copying.
// Callers must not mutate the returned pod or any of its nested fields.
func (sc *stateCheckpoint) GetPodReadOnly(podUID types.UID) (*v1.Pod, bool) {
	return sc.cache.GetPodReadOnly(podUID)
}

// HasPod returns whether there is resource information for the pod
func (sc *stateCheckpoint) HasPod(podUID types.UID) bool {
	return sc.cache.HasPod(podUID)
}

// SetContainer stores a container of the given type
func (sc *stateCheckpoint) SetContainer(logger klog.Logger, podUID types.UID, containerType podutil.ContainerType, container v1.Container) error {
	err := sc.cache.SetContainer(logger, podUID, containerType, container)
	if err != nil {
		return err
	}
	return sc.markUpdated(logger)
}

// SetContainerResources sets resources information for a pod's container
func (sc *stateCheckpoint) SetContainerResources(logger klog.Logger, podUID types.UID, containerName string, containerType podutil.ContainerType, resources v1.ResourceRequirements) error {
	err := sc.cache.SetContainerResources(logger, podUID, containerName, containerType, resources)
	if err != nil {
		return err
	}
	return sc.markUpdated(logger)
}

// RemoveContainers removes the named containers of the given type
func (sc *stateCheckpoint) RemoveContainers(logger klog.Logger, podUID types.UID, containerType podutil.ContainerType, containerNames ...string) error {
	removed, err := sc.cache.removeContainers(logger, podUID, containerType, containerNames...)
	if err != nil || !removed {
		return err
	}
	return sc.markUpdated(logger)
}

// SetPodLevelResources sets resources information for a pod's resources at pod-level.
func (sc *stateCheckpoint) SetPodLevelResources(logger klog.Logger, podUID types.UID, resInfo *v1.ResourceRequirements) error {
	err := sc.cache.SetPodLevelResources(logger, podUID, resInfo)
	if err != nil {
		return err
	}
	return sc.markUpdated(logger)
}

// SetEmptyDirVolumeLimit sets the size limit for a pod's emptyDir volume.
func (sc *stateCheckpoint) SetEmptyDirVolumeLimit(logger klog.Logger, podUID types.UID, volumeName string, emptyDir *v1.EmptyDirVolumeSource) error {
	err := sc.cache.SetEmptyDirVolumeLimit(logger, podUID, volumeName, emptyDir)
	if err != nil {
		return err
	}
	return sc.markUpdated(logger)
}

// SetPodVolume sets volume information for a pod
func (sc *stateCheckpoint) SetPodVolume(logger klog.Logger, podUID types.UID, volume v1.Volume) error {
	changed, err := sc.cache.setPodVolume(logger, podUID, volume)
	if err != nil || !changed {
		return err
	}
	return sc.markUpdated(logger)
}

// RemovePodVolume removes volume information for a pod
func (sc *stateCheckpoint) RemovePodVolume(logger klog.Logger, podUID types.UID, volumeName string) error {
	changed, err := sc.cache.removePodVolume(logger, podUID, volumeName)
	if err != nil || !changed {
		return err
	}
	return sc.markUpdated(logger)
}

// SetPod sets pod allocation information
func (sc *stateCheckpoint) SetPod(logger klog.Logger, pod *v1.Pod) error {
	err := sc.cache.SetPod(logger, pod)
	if err != nil {
		return err
	}
	return sc.markUpdated(logger)
}

// Delete deletes resource information for specified pod
func (sc *stateCheckpoint) RemovePod(logger klog.Logger, podUID types.UID) error {
	// Skip writing the checkpoint for pod deletion, since there is no side effect to
	// keeping a deleted pod. Deleted pods will eventually be cleaned up by RemoveOrphanedPods.
	// The deletion will be stored the next time a non-delete update is made.
	return sc.cache.RemovePod(logger, podUID)
}

func (sc *stateCheckpoint) RemoveOrphanedPods(remainingPods sets.Set[types.UID]) {
	sc.cache.RemoveOrphanedPods(remainingPods)
	// Don't bother updating the stored state. If Kubelet is restarted before the cache is written,
	// the orphaned pods will be removed the next time this method is called.
}

type noopStateCheckpoint struct{}

// NewNoopStateCheckpoint creates a dummy state checkpoint manager
func NewNoopStateCheckpoint() State {
	return &noopStateCheckpoint{}
}

func (sc *noopStateCheckpoint) GetContainerResources(_ types.UID, _ string) (v1.ResourceRequirements, bool) {
	return v1.ResourceRequirements{}, false
}

func (sc *noopStateCheckpoint) GetContainerVolumeMounts(_ types.UID, _ string) ([]v1.VolumeMount, bool) {
	return nil, false
}

func (sc *noopStateCheckpoint) GetPodVolumes(_ types.UID) ([]v1.Volume, bool) {
	return nil, false
}

func (sc *noopStateCheckpoint) GetContainer(_ types.UID, _ string, _ podutil.ContainerType) (*v1.Container, bool) {
	return nil, false
}

func (sc *noopStateCheckpoint) RemoveContainers(_ klog.Logger, _ types.UID, _ podutil.ContainerType, _ ...string) error {
	return nil
}

func (sc *noopStateCheckpoint) GetPodLevelResources(_ types.UID) (*v1.ResourceRequirements, bool) {
	return nil, false
}

func (sc *noopStateCheckpoint) GetEmptyDirVolumeLimit(_ types.UID, _ string) (*resource.Quantity, bool) {
	return nil, false
}

func (sc *noopStateCheckpoint) GetPodUIDs() []types.UID {
	return nil
}

func (sc *noopStateCheckpoint) GetPod(_ types.UID) (*v1.Pod, bool) {
	return nil, false
}

func (sc *noopStateCheckpoint) GetPodReadOnly(_ types.UID) (*v1.Pod, bool) {
	return nil, false
}

func (sc *noopStateCheckpoint) HasPod(_ types.UID) bool {
	return false
}

func (sc *noopStateCheckpoint) SetContainer(_ klog.Logger, _ types.UID, _ podutil.ContainerType, _ v1.Container) error {
	return nil
}

func (sc *noopStateCheckpoint) SetContainerResources(_ klog.Logger, _ types.UID, _ string, _ podutil.ContainerType, _ v1.ResourceRequirements) error {
	return nil
}

func (sc *noopStateCheckpoint) SetPodLevelResources(_ klog.Logger, _ types.UID, _ *v1.ResourceRequirements) error {
	return nil
}

func (sc *noopStateCheckpoint) SetEmptyDirVolumeLimit(_ klog.Logger, _ types.UID, _ string, _ *v1.EmptyDirVolumeSource) error {
	return nil
}

func (sc *noopStateCheckpoint) SetPodVolume(_ klog.Logger, _ types.UID, _ v1.Volume) error {
	return nil
}

func (sc *noopStateCheckpoint) RemovePodVolume(_ klog.Logger, _ types.UID, _ string) error {
	return nil
}

func (sc *noopStateCheckpoint) SetPod(_ klog.Logger, _ *v1.Pod) error {
	return nil
}

func (sc *noopStateCheckpoint) RemovePod(_ klog.Logger, _ types.UID) error {
	return nil
}

func (sc *noopStateCheckpoint) RemoveOrphanedPods(_ sets.Set[types.UID]) {}

func (sc *noopStateCheckpoint) Flush(_ klog.Logger) error {
	return nil
}
