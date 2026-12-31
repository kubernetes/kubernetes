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

/*
Package populator implements interfaces that monitor and keep the states of the
caches in sync with the "ground truth".
*/
package populator

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sync"
	"time"

	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/klog/v2"
	"k8s.io/kubernetes/pkg/features"

	v1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/apimachinery/pkg/util/wait"
	clientset "k8s.io/client-go/kubernetes"
	"k8s.io/component-helpers/storage/ephemeral"
	podutil "k8s.io/kubernetes/pkg/api/v1/pod"
	"k8s.io/kubernetes/pkg/kubelet/allocation/state"
	"k8s.io/kubernetes/pkg/kubelet/config"
	"k8s.io/kubernetes/pkg/kubelet/volumemanager/cache"
	"k8s.io/kubernetes/pkg/volume"
	"k8s.io/kubernetes/pkg/volume/csimigration"
	"k8s.io/kubernetes/pkg/volume/util"
	volumetypes "k8s.io/kubernetes/pkg/volume/util/types"
)

// DesiredStateOfWorldPopulator periodically loops through the list of active
// pods and ensures that each one exists in the desired state of the world cache
// if it has volumes. It also verifies that the pods in the desired state of the
// world cache still exist, if not, it removes them.
type DesiredStateOfWorldPopulator interface {
	Run(ctx context.Context, sourcesReady config.SourcesReady)

	// ReprocessPod sets value for the specified pod in processedPods
	// to false, forcing it to be reprocessed. This is required to enable
	// remounting volumes on pod updates (volumes like Downward API volumes
	// depend on this behavior to ensure volume content is updated).
	ReprocessPod(podName volumetypes.UniquePodName)

	// HasAddedPods returns whether the populator has looped through the list
	// of active pods and added them to the desired state of the world cache,
	// at a time after sources are all ready, at least once. It does not
	// return true before sources are all ready because before then, there is
	// a chance many or all pods are missing from the list of active pods and
	// so few to none will have been added.
	HasAddedPods() bool
}

// PodStateProvider can determine if a pod is going to be terminated.
type PodStateProvider interface {
	ShouldPodContainersBeTerminating(types.UID) bool
	ShouldPodRuntimeBeRemoved(types.UID) bool
}

// PodManager is the subset of methods the manager needs to observe the actual state of the kubelet.
// See pkg/k8s.io/kubernetes/pkg/kubelet/pod.Manager for method godoc.
type PodManager interface {
	GetPodByUID(types.UID) (*v1.Pod, bool)
	GetPods() []*v1.Pod
}

// NewDesiredStateOfWorldPopulator returns a new instance of
// DesiredStateOfWorldPopulator.
//
// kubeClient - used to fetch PV and PVC objects from the API server
// loopSleepDuration - the amount of time the populator loop sleeps between
// successive executions
//
// podManager - the kubelet podManager that is the source of truth for the pods
// that exist on this host
//
// desiredStateOfWorld - the cache to populate
func NewDesiredStateOfWorldPopulator(
	kubeClient clientset.Interface,
	loopSleepDuration time.Duration,
	podManager PodManager,
	podStateProvider PodStateProvider,
	secretManager PodObjectRegistrar,
	configMapManager PodObjectRegistrar,
	desiredStateOfWorld cache.DesiredStateOfWorld,
	actualStateOfWorld cache.ActualStateOfWorld,
	csiMigratedPluginManager csimigration.PluginManager,
	intreeToCSITranslator csimigration.InTreeToCSITranslator,
	volumePluginMgr *volume.VolumePluginMgr,
	actuatedState state.Reader) DesiredStateOfWorldPopulator {
	return &desiredStateOfWorldPopulator{
		kubeClient:          kubeClient,
		loopSleepDuration:   loopSleepDuration,
		podManager:          podManager,
		podStateProvider:    podStateProvider,
		secretManager:       secretManager,
		configMapManager:    configMapManager,
		desiredStateOfWorld: desiredStateOfWorld,
		actualStateOfWorld:  actualStateOfWorld,
		pods: processedPods{
			processedPods: make(map[volumetypes.UniquePodName]bool),
			reprocessSeq:  make(map[volumetypes.UniquePodName]uint64),
		},
		hasAddedPods:             false,
		hasAddedPodsLock:         sync.RWMutex{},
		csiMigratedPluginManager: csiMigratedPluginManager,
		intreeToCSITranslator:    intreeToCSITranslator,
		volumePluginMgr:          volumePluginMgr,
		actuatedState:            actuatedState,
	}
}

// PodObjectRegistrar registers the secrets and config maps referenced by a pod
// in the kubelet's object caches. The kubelet's secret manager and configmap
// manager both implement RegisterPod and therefore satisfy this interface.
//
// The populator registers a pod's objects before adding the pod's volumes to
// the desired state of world. This guarantees that by the time the volume
// reconciler mounts a secret or configmap volume - which fetches the object
// from the cache - the object has already been registered, avoiding the
// transient "object not registered" mount failure observed on kubelet
// start/restart (see https://github.com/kubernetes/kubernetes/issues/140037).
type PodObjectRegistrar interface {
	RegisterPod(pod *v1.Pod)
}

type desiredStateOfWorldPopulator struct {
	kubeClient               clientset.Interface
	loopSleepDuration        time.Duration
	podManager               PodManager
	podStateProvider         PodStateProvider
	secretManager            PodObjectRegistrar
	configMapManager         PodObjectRegistrar
	desiredStateOfWorld      cache.DesiredStateOfWorld
	actualStateOfWorld       cache.ActualStateOfWorld
	pods                     processedPods
	hasAddedPods             bool
	hasAddedPodsLock         sync.RWMutex
	csiMigratedPluginManager csimigration.PluginManager
	intreeToCSITranslator    csimigration.InTreeToCSITranslator
	volumePluginMgr          *volume.VolumePluginMgr
	actuatedState            state.Reader
}

type processedPods struct {
	processedPods map[volumetypes.UniquePodName]bool
	reprocessSeq  map[volumetypes.UniquePodName]uint64
	sync.RWMutex
}

func (dswp *desiredStateOfWorldPopulator) Run(ctx context.Context, sourcesReady config.SourcesReady) {
	// Wait for the completion of a loop that started after sources are all ready, then set hasAddedPods accordingly
	logger := klog.FromContext(ctx)
	logger.Info("Desired state populator starts to run")
	_ = wait.PollUntilContextCancel(ctx, dswp.loopSleepDuration, false, func(ctx context.Context) (bool, error) {
		done := sourcesReady.AllReady()
		dswp.populatorLoop(ctx)
		return done, nil
	})
	dswp.hasAddedPodsLock.Lock()
	if !dswp.hasAddedPods {
		logger.Info("Finished populating initial desired state of world")
		dswp.hasAddedPods = true
	}
	dswp.hasAddedPodsLock.Unlock()
	wait.UntilWithContext(ctx, dswp.populatorLoop, dswp.loopSleepDuration)
}

func (dswp *desiredStateOfWorldPopulator) ReprocessPod(
	podName volumetypes.UniquePodName) {
	dswp.markPodProcessingFailed(podName)
}

func (dswp *desiredStateOfWorldPopulator) HasAddedPods() bool {
	dswp.hasAddedPodsLock.RLock()
	defer dswp.hasAddedPodsLock.RUnlock()
	return dswp.hasAddedPods
}

func (dswp *desiredStateOfWorldPopulator) populatorLoop(ctx context.Context) {
	logger := klog.FromContext(ctx)
	dswp.findAndAddNewPods(ctx)
	dswp.findAndRemoveDeletedPods(logger)
}

// Iterate through all pods and add to desired state of world if they don't
// exist but should
func (dswp *desiredStateOfWorldPopulator) findAndAddNewPods(ctx context.Context) {
	for _, pod := range dswp.podManager.GetPods() {
		// Keep consistency of adding pod during reconstruction
		if dswp.hasAddedPods && dswp.podStateProvider.ShouldPodContainersBeTerminating(pod.UID) {
			// Do not (re)add volumes for pods that can't also be starting containers
			continue
		}

		if !dswp.hasAddedPods && dswp.podStateProvider.ShouldPodRuntimeBeRemoved(pod.UID) {
			// When kubelet restarts, we need to add pods to dsw if there is a possibility
			// that the container may still be running
			continue
		}

		dswp.processPodVolumes(ctx, pod)
	}
}

// Iterate through all pods in desired state of world, and remove if they no
// longer exist
func (dswp *desiredStateOfWorldPopulator) findAndRemoveDeletedPods(logger klog.Logger) {
	podsFromCache := make(map[volumetypes.UniquePodName]struct{})
	for _, volumeToMount := range dswp.desiredStateOfWorld.GetVolumesToMount() {
		podsFromCache[volumetypes.UniquePodName(volumeToMount.Pod.UID)] = struct{}{}
		pod, podExists := dswp.podManager.GetPodByUID(volumeToMount.Pod.UID)
		volumeRemovedFromPodSpec := false
		if podExists {
			if utilfeature.DefaultFeatureGate.Enabled(features.DynamicNodeLocalEphemeralVolumes) {
				mounts, devices, _ := util.GetPodVolumeNames(pod, false)
				volumeRemovedFromPodSpec = !dswp.isVolumeStillDesiredInPodSpec(pod, volumeToMount, mounts, devices)
				// Defer removing the volume from desiredStateOfWorld while a removed container in
				// actuatedState still mounts it, unless the entire pod runtime is being removed
				// (SyncPod does not run again during pod termination to clear actuated mounts).
				if volumeRemovedFromPodSpec &&
					!dswp.podStateProvider.ShouldPodRuntimeBeRemoved(pod.UID) &&
					dswp.isVolumeInUseByActuatedPod(pod.UID, volumeToMount.OuterVolumeSpecNames) {
					logger.V(4).Info("Volume was removed from pod spec, but is still in use by one or more containers in actuated state; skipping removal from desired state", "pod", klog.KObj(pod), "podUID", pod.UID, "volumeName", volumeToMount.VolumeName)
					continue
				}
			}

			// check if the attachability has changed for this volume
			if volumeToMount.PluginIsAttachable {
				attachableVolumePlugin, err := dswp.volumePluginMgr.FindAttachablePluginBySpec(volumeToMount.VolumeSpec)
				// only this means the plugin is truly non-attachable
				if err == nil && attachableVolumePlugin == nil {
					// It is not possible right now for a CSI plugin to be both attachable and non-deviceMountable
					// So the uniqueVolumeName should remain the same after the attachability change
					dswp.desiredStateOfWorld.MarkVolumeAttachability(volumeToMount.VolumeName, false)
					dswp.actualStateOfWorld.MarkVolumeAttachability(volumeToMount.VolumeName, false)
					logger.Info("Volume changes from attachable to non-attachable", "volumeName", volumeToMount.VolumeName)
					continue
				}
			}

			// Exclude known pods that we expect to be running unless the volume was dynamically removed from the pod spec
			if !volumeRemovedFromPodSpec && !dswp.podStateProvider.ShouldPodRuntimeBeRemoved(pod.UID) {
				continue
			}
		}

		// Once a pod has been deleted from kubelet pod manager, do not delete
		// it immediately from volume manager. Instead, check the kubelet
		// pod state provider to verify that all containers in the pod have been
		// terminated (unless the volume was dynamically removed from a running pod).
		if !volumeRemovedFromPodSpec && !dswp.podStateProvider.ShouldPodRuntimeBeRemoved(volumeToMount.Pod.UID) {
			logger.V(4).Info("Pod still has one or more containers in the non-exited state and will not be removed from desired state", "pod", klog.KObj(volumeToMount.Pod))
			continue
		}
		var volumeToMountSpecName string
		if volumeToMount.VolumeSpec != nil {
			volumeToMountSpecName = volumeToMount.VolumeSpec.Name()
		}
		removed := dswp.actualStateOfWorld.PodRemovedFromVolume(volumeToMount.PodName, volumeToMount.VolumeName)
		if removed && podExists && !volumeRemovedFromPodSpec {
			logger.V(4).Info("Actual state does not yet have volume mount information and pod still exists in pod manager, skip removing volume from desired state", "pod", klog.KObj(volumeToMount.Pod), "podUID", volumeToMount.Pod.UID, "volumeName", volumeToMountSpecName)
			continue
		}
		if volumeRemovedFromPodSpec {
			logger.Info("Removing dynamically removed volume from desired state", "pod", klog.KObj(volumeToMount.Pod), "podUID", volumeToMount.Pod.UID, "volumeName", volumeToMountSpecName)
		} else {
			logger.V(4).Info("Removing volume from desired state", "pod", klog.KObj(volumeToMount.Pod), "podUID", volumeToMount.Pod.UID, "volumeName", volumeToMountSpecName)
		}
		dswp.desiredStateOfWorld.DeletePodFromVolume(
			volumeToMount.PodName, volumeToMount.VolumeName)
		if !volumeRemovedFromPodSpec || dswp.podStateProvider.ShouldPodRuntimeBeRemoved(volumeToMount.Pod.UID) {
			dswp.deleteProcessedPod(volumeToMount.PodName)
		}
	}

	// Cleanup orphanded entries from processedPods
	dswp.pods.Lock()
	orphanedPods := make([]volumetypes.UniquePodName, 0, len(dswp.pods.processedPods))
	for k := range dswp.pods.processedPods {
		if _, ok := podsFromCache[k]; !ok {
			orphanedPods = append(orphanedPods, k)
		}
	}
	dswp.pods.Unlock()
	for _, orphanedPod := range orphanedPods {
		uid := types.UID(orphanedPod)
		_, podExists := dswp.podManager.GetPodByUID(uid)
		if !podExists && dswp.podStateProvider.ShouldPodRuntimeBeRemoved(uid) {
			dswp.deleteProcessedPod(orphanedPod)
		}
	}

	podsWithError := dswp.desiredStateOfWorld.GetPodsWithErrors()
	for _, podName := range podsWithError {
		if _, podExists := dswp.podManager.GetPodByUID(types.UID(podName)); !podExists {
			dswp.desiredStateOfWorld.PopPodErrors(podName)
		}
	}
}

// isVolumeStillDesiredInPodSpec reports whether volumeToMount still corresponds to a desired
// volume entry on pod.Spec.Volumes. Dynamic volumes match by expected UniqueVolumeName (so a
// coalesced source swap under the same outer volume name drops the old plugin entry) and are
// dropped when unreferenced in pod.Spec unless already mounted on the host or by an actuated container.
func (dswp *desiredStateOfWorldPopulator) isVolumeStillDesiredInPodSpec(pod *v1.Pod, volumeToMount cache.VolumeToMount, mounts, devices sets.Set[string]) bool {
	for i := range pod.Spec.Volumes {
		podVol := &pod.Spec.Volumes[i]
		if !slices.Contains(volumeToMount.OuterVolumeSpecNames, podVol.Name) {
			continue
		}
		if podutil.IsSupportedDynamicVolumeSource(&podVol.VolumeSource) ||
			(volumeToMount.VolumeSpec != nil && volumeToMount.VolumeSpec.Volume != nil && podutil.IsSupportedDynamicVolumeSource(&volumeToMount.VolumeSpec.Volume.VolumeSource)) {
			spec := volume.NewSpecFromVolume(podVol)
			plugin, err := dswp.volumePluginMgr.FindPluginBySpec(spec)
			if err != nil || plugin == nil {
				continue
			}
			var expectedName v1.UniqueVolumeName
			if util.IsAttachableVolume(spec, dswp.volumePluginMgr) || util.IsDeviceMountableVolume(spec, dswp.volumePluginMgr) {
				expectedName, err = util.GetUniqueVolumeNameFromSpec(plugin, spec)
				if err != nil {
					continue
				}
			} else {
				expectedName = util.GetUniqueVolumeNameFromSpecWithPod(volumeToMount.PodName, plugin, spec)
			}
			if expectedName != volumeToMount.VolumeName {
				continue
			}
			if !mounts.Has(podVol.Name) && !devices.Has(podVol.Name) &&
				!dswp.isVolumeRecordedInActuatedPod(pod.UID, volumeToMount.OuterVolumeSpecNames) &&
				!dswp.isVolumeInUseByActuatedPod(pod.UID, volumeToMount.OuterVolumeSpecNames) {
				return false
			}
		}
		return true
	}
	return false
}

// isVolumeRecordedInActuatedPod returns true if any of outerVolumeNames is recorded in
// actuatedPod.Spec.Volumes (indicating the volume has been mounted on the host).
func (dswp *desiredStateOfWorldPopulator) isVolumeRecordedInActuatedPod(podUID types.UID, outerVolumeNames []string) bool {
	if dswp.actuatedState == nil {
		return false
	}
	actuatedPod, ok := dswp.actuatedState.GetPodReadOnly(podUID)
	if !ok || actuatedPod == nil {
		return false
	}
	return slices.ContainsFunc(actuatedPod.Spec.Volumes, func(v v1.Volume) bool {
		return slices.Contains(outerVolumeNames, v.Name)
	})
}

// isVolumeInUseByActuatedPod returns true if any container in the pod's actuated
// state still has a VolumeMount referencing any of the given outerVolumeNames.
func (dswp *desiredStateOfWorldPopulator) isVolumeInUseByActuatedPod(podUID types.UID, outerVolumeNames []string) bool {
	if dswp.actuatedState == nil {
		return false
	}
	actuatedPod, ok := dswp.actuatedState.GetPodReadOnly(podUID)
	if !ok || actuatedPod == nil {
		return false
	}
	for c := range podutil.ContainerIter(&actuatedPod.Spec, podutil.AllContainers) {
		for _, vm := range c.VolumeMounts {
			if slices.Contains(outerVolumeNames, vm.Name) {
				return true
			}
		}
	}
	return false
}

// processPodVolumes processes the volumes in the given pod and adds them to the
// desired state of the world.
func (dswp *desiredStateOfWorldPopulator) processPodVolumes(ctx context.Context, pod *v1.Pod) {
	if pod == nil {
		return
	}

	logger := klog.FromContext(ctx)
	uniquePodName := util.GetUniquePodName(pod)
	processed, reprocessSeq := dswp.podProcessedState(uniquePodName)
	if processed {
		return
	}
	// findAndAddNewPods iterates over a GetPods() snapshot that may predate a concurrent
	// pod update and ReprocessPod() call; re-fetch the latest pod after reading reprocessSeq.
	if latestPod, exists := dswp.podManager.GetPodByUID(pod.UID); exists && latestPod != nil {
		pod = latestPod
	}

	// Register the pod's secrets and config maps with the kubelet's object
	// caches before adding any of its volumes to the desired state of world.
	// The volume reconciler mounts volumes from the desired state of world and,
	// while mounting a secret/configmap volume, fetches the referenced object
	// from these caches (which only return objects that have been registered).
	// Registering here - on the same path that queues the volume for mounting -
	// guarantees the object is in the cache before the reconciler can attempt
	// the fetch, avoiding a transient "object not registered" FailedMount on
	// kubelet start/restart (https://github.com/kubernetes/kubernetes/issues/140037).
	// RegisterPod is idempotent, so this cooperates safely with the kubelet's
	// existing registration in SyncPod.
	if dswp.secretManager != nil {
		dswp.secretManager.RegisterPod(pod)
	}
	if dswp.configMapManager != nil {
		dswp.configMapManager.RegisterPod(pod)
	}

	collectSELinuxOptions := utilfeature.DefaultFeatureGate.Enabled(features.SELinuxMountReadWriteOncePod)
	mounts, devices, seLinuxContainerContexts := util.GetPodVolumeNames(pod, collectSELinuxOptions)

	var actuatedPod *v1.Pod
	var actuatedMounts, actuatedDevices sets.Set[string]
	var actuatedSELinux map[string][]*v1.SELinuxOptions
	if utilfeature.DefaultFeatureGate.Enabled(features.DynamicNodeLocalEphemeralVolumes) && dswp.actuatedState != nil && !dswp.podStateProvider.ShouldPodRuntimeBeRemoved(pod.UID) {
		if ap, ok := dswp.actuatedState.GetPodReadOnly(pod.UID); ok && ap != nil {
			actuatedPod = ap
			actuatedMounts, actuatedDevices, actuatedSELinux = util.GetPodVolumeNames(actuatedPod, collectSELinuxOptions)
		}
	}

	shouldIncludePodVolume := func(volName string) bool {
		if mounts.Has(volName) || devices.Has(volName) {
			return true
		}
		// Keep volumes still present in pod.Spec.Volumes that were already mounted on the host
		// (recorded in actuatedPod.Spec.Volumes) so a kubelet restart does not tear down an
		// unreferenced volume kept in spec.volumes.
		return actuatedPod != nil && slices.ContainsFunc(actuatedPod.Spec.Volumes, func(v v1.Volume) bool { return v.Name == volName })
	}

	allVolumesAdded := true

	addVolumeToDesiredState := func(podVolume v1.Volume, volMounts, volDevices sets.Set[string], seLinuxCtxs []*v1.SELinuxOptions) {
		pvc, volumeSpec, volumeGIDValue, err :=
			dswp.createVolumeSpec(ctx, podVolume, pod, volMounts, volDevices)
		if err != nil {
			logger.Error(err, "Error processing volume", "pod", klog.KObj(pod), "volumeName", podVolume.Name)
			dswp.desiredStateOfWorld.AddErrorToPod(uniquePodName, err.Error())
			allVolumesAdded = false
			return
		}

		// Add volume to desired state of world
		uniqueVolumeName, err := dswp.desiredStateOfWorld.AddPodToVolume(
			logger, uniquePodName, pod, volumeSpec, podVolume.Name, volumeGIDValue, seLinuxCtxs)
		if err != nil {
			logger.Error(err, "Failed to add volume to desiredStateOfWorld", "pod", klog.KObj(pod), "volumeName", podVolume.Name, "volumeSpecName", volumeSpec.Name())
			dswp.desiredStateOfWorld.AddErrorToPod(uniquePodName, err.Error())
			allVolumesAdded = false
			return
		}

		logger.V(4).Info("Added volume to desired state", "pod", klog.KObj(pod), "volumeName", podVolume.Name, "volumeSpecName", volumeSpec.Name())
		dswp.checkVolumeFSResize(logger, pod, podVolume, pvc, volumeSpec, uniqueVolumeName)
	}

	// Process volume spec for each volume defined in pod
	for _, podVolume := range pod.Spec.Volumes {
		if !shouldIncludePodVolume(podVolume.Name) {
			// Volume is not used in the pod, ignore it.
			logger.V(4).Info("Skipping unused volume", "pod", klog.KObj(pod), "volumeName", podVolume.Name)
			continue
		}
		addVolumeToDesiredState(podVolume, mounts, devices, seLinuxContainerContexts[podVolume.Name])
	}

	// Across a kubelet restart, also populate volumes removed from pod.Spec.Volumes that are
	// still mounted by a terminating removed container in actuatedState so the reconciler does
	// not tear them down before the container stops.
	if actuatedPod != nil {
		for _, actuatedVol := range actuatedPod.Spec.Volumes {
			if slices.ContainsFunc(pod.Spec.Volumes, func(v v1.Volume) bool { return v.Name == actuatedVol.Name }) {
				continue
			}
			if !actuatedMounts.Has(actuatedVol.Name) && !actuatedDevices.Has(actuatedVol.Name) {
				continue
			}
			addVolumeToDesiredState(actuatedVol, actuatedMounts, actuatedDevices, actuatedSELinux[actuatedVol.Name])
		}
	}

	// some of the volume additions may have failed, should not mark this pod as fully processed
	if allVolumesAdded {
		if dswp.markPodProcessedIfUnchanged(uniquePodName, reprocessSeq) {
			// New pod has been synced. Re-mount all volumes that need it
			// (e.g. DownwardAPI)
			dswp.actualStateOfWorld.MarkRemountRequired(logger, uniquePodName)
			// Remove any stored errors for the pod, everything went well in this processPodVolumes
			dswp.desiredStateOfWorld.PopPodErrors(uniquePodName)
		}
	} else if dswp.podHasBeenSeenOnce(uniquePodName) {
		// For the Pod which has been processed at least once, even though some volumes
		// may not have been reprocessed successfully this round, we still mark it as processed to avoid
		// processing it at a very high frequency. The pod will be reprocessed when volume manager calls
		// ReprocessPod() which is triggered by SyncPod.
		dswp.markPodProcessedIfUnchanged(uniquePodName, reprocessSeq)
	}

}

// checkVolumeFSResize records desired PVC size for a volume mounted by the pod.
// It is used for comparison with actual size(coming from pvc.Status.Capacity) and calling
// volume expansion on the node if needed.
func (dswp *desiredStateOfWorldPopulator) checkVolumeFSResize(
	logger klog.Logger,
	pod *v1.Pod,
	podVolume v1.Volume,
	pvc *v1.PersistentVolumeClaim,
	volumeSpec *volume.Spec,
	uniqueVolumeName v1.UniqueVolumeName) {

	// if a volumeSpec does not have PV or has InlineVolumeSpecForCSIMigration set or pvc is nil
	// we can't resize the volume and hence resizing should be skipped.
	if volumeSpec.PersistentVolume == nil || volumeSpec.InlineVolumeSpecForCSIMigration || pvc == nil {
		// Only PVC supports resize operation.
		return
	}

	// volumeSpec.ReadOnly is the value that determines if volume could be formatted when being mounted.
	// This is the same flag that determines filesystem resizing behaviour for offline resizing and hence
	// we should use it here. This value comes from Pod.spec.volumes.persistentVolumeClaim.readOnly.
	if volumeSpec.ReadOnly {
		// This volume is used as read only by this pod, we don't perform resize for read only volumes.
		logger.V(5).Info("Skip file system resize check for the volume, as the volume is mounted as readonly", "pod", klog.KObj(pod), "volumeName", podVolume.Name)
		return
	}

	pvCap := volumeSpec.PersistentVolume.Spec.Capacity.Storage().DeepCopy()
	pvcStatusCap := pvc.Status.Capacity.Storage().DeepCopy()
	dswp.desiredStateOfWorld.UpdatePersistentVolumeSize(uniqueVolumeName, pvCap)
	logger.V(5).Info("NodeExpandVolume updating size", "actualSize", pvcStatusCap.String(), "desiredSize", pvCap.String(), "volumeName", uniqueVolumeName)
	// in case the actualStateOfWorld was rebuild after kubelet restart ensure that claimSize is set to accurate value
	dswp.actualStateOfWorld.InitializeClaimSize(logger, uniqueVolumeName, pvcStatusCap)
}

// podPreviouslyProcessed returns true if the volumes for this pod have already
// been processed/reprocessed by the populator. Otherwise, the volumes for this pod need to
// be reprocessed.
func (dswp *desiredStateOfWorldPopulator) podPreviouslyProcessed(
	podName volumetypes.UniquePodName) bool {
	processed, _ := dswp.podProcessedState(podName)
	return processed
}

// podProcessedState atomically returns whether podName has already been processed
// along with its current reprocess sequence number.
func (dswp *desiredStateOfWorldPopulator) podProcessedState(
	podName volumetypes.UniquePodName) (bool, uint64) {
	dswp.pods.RLock()
	defer dswp.pods.RUnlock()

	return dswp.pods.processedPods[podName], dswp.pods.reprocessSeq[podName]
}

// markPodProcessingFailed marks the specified pod from processedPods as false to indicate that it failed processing
func (dswp *desiredStateOfWorldPopulator) markPodProcessingFailed(
	podName volumetypes.UniquePodName) {
	dswp.pods.Lock()
	if dswp.pods.reprocessSeq == nil {
		dswp.pods.reprocessSeq = make(map[volumetypes.UniquePodName]uint64)
	}
	dswp.pods.processedPods[podName] = false
	dswp.pods.reprocessSeq[podName]++
	dswp.pods.Unlock()
}

// podHasBeenSeenOnce returns true if the pod has been seen by the popoulator
// at least once.
func (dswp *desiredStateOfWorldPopulator) podHasBeenSeenOnce(
	podName volumetypes.UniquePodName) bool {
	dswp.pods.RLock()
	_, exist := dswp.pods.processedPods[podName]
	dswp.pods.RUnlock()
	return exist
}

// markPodProcessedIfUnchanged records that the volumes for the specified pod have been
// processed by the populator, unless ReprocessPod was called concurrently since expectedSeq.
func (dswp *desiredStateOfWorldPopulator) markPodProcessedIfUnchanged(
	podName volumetypes.UniquePodName, expectedSeq uint64) bool {
	dswp.pods.Lock()
	defer dswp.pods.Unlock()

	if dswp.pods.reprocessSeq[podName] != expectedSeq {
		return false
	}
	dswp.pods.processedPods[podName] = true
	return true
}

// deleteProcessedPod removes the specified pod from processedPods
func (dswp *desiredStateOfWorldPopulator) deleteProcessedPod(
	podName volumetypes.UniquePodName) {
	dswp.pods.Lock()
	defer dswp.pods.Unlock()

	delete(dswp.pods.processedPods, podName)
	delete(dswp.pods.reprocessSeq, podName)
}

// createVolumeSpec creates and returns a mutable volume.Spec object for the
// specified volume. It dereference any PVC to get PV objects, if needed.
// Returns an error if unable to obtain the volume at this time.
func (dswp *desiredStateOfWorldPopulator) createVolumeSpec(
	ctx context.Context, podVolume v1.Volume, pod *v1.Pod, mounts, devices sets.Set[string]) (*v1.PersistentVolumeClaim, *volume.Spec, string, error) {
	logger := klog.FromContext(ctx)
	pvcSource := podVolume.VolumeSource.PersistentVolumeClaim
	isEphemeral := pvcSource == nil && podVolume.VolumeSource.Ephemeral != nil
	if isEphemeral {
		// Generic ephemeral inline volumes are handled the
		// same way as a PVC reference. The only additional
		// constraint (checked below) is that the PVC must be
		// owned by the pod.
		pvcSource = &v1.PersistentVolumeClaimVolumeSource{
			ClaimName: ephemeral.VolumeClaimName(pod, &podVolume),
		}
	}
	if pvcSource != nil {
		logger.V(5).Info("Found PVC", "PVC", klog.KRef(pod.Namespace, pvcSource.ClaimName))
		// If podVolume is a PVC, fetch the real PV behind the claim
		pvc, err := dswp.getPVCExtractPV(
			ctx, pod.Namespace, pvcSource.ClaimName)
		if err != nil {
			return nil, nil, "", fmt.Errorf(
				"error processing PVC %s/%s: %v",
				pod.Namespace,
				pvcSource.ClaimName,
				err)
		}
		if isEphemeral {
			if err := ephemeral.VolumeIsForPod(pod, pvc); err != nil {
				return nil, nil, "", err
			}
		}
		pvName, pvcUID := pvc.Spec.VolumeName, pvc.UID
		logger.V(5).Info("Found bound PV for PVC", "PVC", klog.KRef(pod.Namespace, pvcSource.ClaimName), "PVCUID", pvcUID, "PVName", pvName)
		// Fetch actual PV object
		volumeSpec, volumeGIDValue, err :=
			dswp.getPVSpec(ctx, pvName, pvcSource.ReadOnly, pvcUID)
		if err != nil {
			return nil, nil, "", fmt.Errorf(
				"error processing PVC %s/%s: %v",
				pod.Namespace,
				pvcSource.ClaimName,
				err)
		}
		logger.V(5).Info("Extracted volumeSpec from bound PV and PVC", "PVC", klog.KRef(pod.Namespace, pvcSource.ClaimName), "PVCUID", pvcUID, "PVName", pvName, "volumeSpecName", volumeSpec.Name())
		migratable, err := dswp.csiMigratedPluginManager.IsMigratable(volumeSpec)
		if err != nil {
			return nil, nil, "", err
		}
		if migratable {
			volumeSpec, err = csimigration.TranslateInTreeSpecToCSI(logger, volumeSpec, pod.Namespace, dswp.intreeToCSITranslator)
			if err != nil {
				return nil, nil, "", err
			}
		}

		volumeMode, err := util.GetVolumeMode(volumeSpec)
		if err != nil {
			return nil, nil, "", err
		}
		// Error if a container has volumeMounts but the volumeMode of PVC isn't Filesystem.
		if mounts.Has(podVolume.Name) && volumeMode != v1.PersistentVolumeFilesystem {
			return nil, nil, "", fmt.Errorf(
				"volume %s has volumeMode %s, but is specified in volumeMounts",
				podVolume.Name,
				volumeMode)
		}
		// Error if a container has volumeDevices but the volumeMode of PVC isn't Block
		if devices.Has(podVolume.Name) && volumeMode != v1.PersistentVolumeBlock {
			return nil, nil, "", fmt.Errorf(
				"volume %s has volumeMode %s, but is specified in volumeDevices",
				podVolume.Name,
				volumeMode)
		}
		return pvc, volumeSpec, volumeGIDValue, nil
	}

	// Do not return the original volume object, since the source could mutate it
	clonedPodVolume := podVolume.DeepCopy()

	spec := volume.NewSpecFromVolume(clonedPodVolume)
	migratable, err := dswp.csiMigratedPluginManager.IsMigratable(spec)
	if err != nil {
		return nil, nil, "", err
	}
	if migratable {
		spec, err = csimigration.TranslateInTreeSpecToCSI(logger, spec, pod.Namespace, dswp.intreeToCSITranslator)
		if err != nil {
			return nil, nil, "", err
		}
	}
	return nil, spec, "", nil
}

// getPVCExtractPV fetches the PVC object with the given namespace and name from
// the API server, checks whether PVC is being deleted, extracts the name of the PV
// it is pointing to and returns it.
// An error is returned if the PVC object's phase is not "Bound".
func (dswp *desiredStateOfWorldPopulator) getPVCExtractPV(
	ctx context.Context, namespace string, claimName string) (*v1.PersistentVolumeClaim, error) {
	pvc, err :=
		dswp.kubeClient.CoreV1().PersistentVolumeClaims(namespace).Get(ctx, claimName, metav1.GetOptions{})
	if err != nil || pvc == nil {
		return nil, fmt.Errorf("failed to fetch PVC from API server: %v", err)
	}

	// Pods that uses a PVC that is being deleted and not protected by
	// kubernetes.io/pvc-protection must not be started.
	//
	// 1) In case an old kubelet is running without this check, the worst
	// that can happen is that such pod is scheduled. This was the default
	// behavior in 1.8 and earlier and users should not be that surprised.
	// It should happen only in very rare case when scheduler schedules
	// a pod and user deletes a PVC that's used by it at the same time.
	//
	// 2) Adding a check for kubernetes.io/pvc-protection here to prevent
	// the existing running pods from being affected during the rebuild of
	// the desired state of the world cache when the kubelet is restarted.
	// It is safe for kubelet to add this check here because the PVC will
	// be stuck in Terminating state until the pod is deleted.
	if pvc.ObjectMeta.DeletionTimestamp != nil && !slices.Contains(pvc.Finalizers, util.PVCProtectionFinalizer) {
		return nil, errors.New("PVC is being deleted")
	}

	if pvc.Status.Phase != v1.ClaimBound {
		return nil, errors.New("PVC is not bound")
	}
	if pvc.Spec.VolumeName == "" {
		return nil, errors.New("PVC has empty pvc.Spec.VolumeName")
	}

	return pvc, nil
}

// getPVSpec fetches the PV object with the given name from the API server
// and returns a volume.Spec representing it.
// An error is returned if the call to fetch the PV object fails.
func (dswp *desiredStateOfWorldPopulator) getPVSpec(
	ctx context.Context,
	name string,
	pvcReadOnly bool,
	expectedClaimUID types.UID) (*volume.Spec, string, error) {
	pv, err := dswp.kubeClient.CoreV1().PersistentVolumes().Get(ctx, name, metav1.GetOptions{})
	if err != nil || pv == nil {
		return nil, "", fmt.Errorf(
			"failed to fetch PV %s from API server: %v", name, err)
	}

	if pv.Spec.ClaimRef == nil {
		return nil, "", fmt.Errorf(
			"found PV object %s but it has a nil pv.Spec.ClaimRef indicating it is not yet bound to the claim",
			name)
	}

	if pv.Spec.ClaimRef.UID != expectedClaimUID {
		return nil, "", fmt.Errorf(
			"found PV object %s but its pv.Spec.ClaimRef.UID %s does not point to claim.UID %s",
			name,
			pv.Spec.ClaimRef.UID,
			expectedClaimUID)
	}

	volumeGIDValue := getPVVolumeGidAnnotationValue(pv)
	return volume.NewSpecFromPersistentVolume(pv, pvcReadOnly), volumeGIDValue, nil
}

func getPVVolumeGidAnnotationValue(pv *v1.PersistentVolume) string {
	if volumeGid, ok := pv.Annotations[util.VolumeGidAnnotationKey]; ok {
		return volumeGid
	}

	return ""
}
