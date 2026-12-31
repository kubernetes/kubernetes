/*
Copyright 2017 The Kubernetes Authors.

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

package cm

import (
	"context"
	"fmt"
	"strconv"
	"strings"
	"sync"
	"time"

	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/klog/v2"

	"k8s.io/apimachinery/pkg/util/wait"

	libcontainercgroups "github.com/opencontainers/cgroups"
	utilfeature "k8s.io/apiserver/pkg/util/feature"

	"k8s.io/component-helpers/resource"
	v1helper "k8s.io/kubernetes/pkg/apis/core/v1/helper"
	v1qos "k8s.io/kubernetes/pkg/apis/core/v1/helper/qos"
	kubefeatures "k8s.io/kubernetes/pkg/features"
	kubeletconfig "k8s.io/kubernetes/pkg/kubelet/apis/config"
	"k8s.io/kubernetes/pkg/kubelet/config"
	kubeletmetrics "k8s.io/kubernetes/pkg/kubelet/metrics"
	kubetypes "k8s.io/kubernetes/pkg/kubelet/types"
)

const (
	// how often the qos cgroup manager will perform periodic update
	// of the qos level cgroup resource constraints
	periodicQOSCgroupUpdateInterval = 1 * time.Minute
)

type QOSContainerManager interface {
	Start(context.Context, func() v1.ResourceList, ActivePodsFunc, config.SourcesReady) error
	GetQOSContainersInfo() QOSContainersInfo
	UpdateCgroups(logger klog.Logger) error
}

type qosContainerManagerImpl struct {
	sync.Mutex
	qosContainersInfo       QOSContainersInfo
	subsystems              *CgroupSubsystems
	cgroupManager           CgroupManager
	activePods              ActivePodsFunc
	sourcesReady            config.SourcesReady
	getNodeAllocatable      func() v1.ResourceList
	cgroupRoot              CgroupName
	qosReserved             map[v1.ResourceName]int64
	memoryReservationPolicy kubeletconfig.MemoryReservationPolicy
	enforcePodsAllocatable  bool
	reservedHugePages       sets.Set[v1.ResourceName]
}

func NewQOSContainerManager(subsystems *CgroupSubsystems, cgroupRoot CgroupName, nodeConfig NodeConfig, cgroupManager CgroupManager) (QOSContainerManager, error) {
	if !nodeConfig.CgroupsPerQOS {
		return &qosContainerManagerNoop{
			cgroupRoot: cgroupRoot,
		}, nil
	}

	reservedHugePages := sets.New[v1.ResourceName]()
	for _, rl := range []v1.ResourceList{nodeConfig.SystemReserved, nodeConfig.KubeReserved} {
		for name := range rl {
			if v1helper.IsHugePageResourceName(name) {
				reservedHugePages.Insert(name)
			}
		}
	}

	return &qosContainerManagerImpl{
		subsystems:              subsystems,
		cgroupManager:           cgroupManager,
		cgroupRoot:              cgroupRoot,
		qosReserved:             nodeConfig.QOSReserved,
		memoryReservationPolicy: nodeConfig.MemoryReservationPolicy,
		enforcePodsAllocatable:  nodeConfig.EnforceNodeAllocatable.Has(kubetypes.NodeAllocatableEnforcementKey),
		reservedHugePages:       reservedHugePages,
	}, nil
}

func (m *qosContainerManagerImpl) GetQOSContainersInfo() QOSContainersInfo {
	return m.qosContainersInfo
}

func (m *qosContainerManagerImpl) Start(ctx context.Context, getNodeAllocatable func() v1.ResourceList, activePods ActivePodsFunc, sourcesReady config.SourcesReady) error {
	logger := klog.FromContext(ctx)
	if err := m.initQOSCgroups(logger); err != nil {
		return err
	}
	m.getNodeAllocatable = getNodeAllocatable
	m.activePods = activePods
	m.sourcesReady = sourcesReady

	// update qos cgroup tiers on startup and in periodic intervals
	// to ensure desired state is in sync with actual state.
	go wait.Until(func() {
		err := m.UpdateCgroups(logger)
		if err != nil {
			logger.Info("Failed to reserve QoS requests", "err", err)
		}
	}, periodicQOSCgroupUpdateInterval, wait.NeverStop)

	return nil
}

func (m *qosContainerManagerImpl) initQOSCgroups(logger klog.Logger) error {
	cm := m.cgroupManager
	rootContainer := m.cgroupRoot

	if err := cm.Validate(rootContainer); err != nil {
		return fmt.Errorf("error validating root container %v : %w", rootContainer, err)
	}

	// Top level for Qos containers are created only for Burstable
	// and Best Effort classes
	qosClasses := map[v1.PodQOSClass]CgroupName{
		v1.PodQOSBurstable:  NewCgroupName(rootContainer, strings.ToLower(string(v1.PodQOSBurstable))),
		v1.PodQOSBestEffort: NewCgroupName(rootContainer, strings.ToLower(string(v1.PodQOSBestEffort))),
	}

	// Create containers for both qos classes
	for qosClass, containerName := range qosClasses {
		resourceParameters := &ResourceConfig{}
		// the BestEffort QoS class has a statically configured minShares value
		if qosClass == v1.PodQOSBestEffort {
			minShares := uint64(MinShares)
			resourceParameters.CPUShares = &minShares
		}

		// Reset stale protection when MemoryQoS is disabled or the policy is None.
		// With MemoryQoS enabled, TieredReservation remains valid even when
		// NodeMemoryReservationPolicy is disabled.
		// Clear any stale Burstable memory.min here because periodic memory updates
		// reconcile memory.min/memory.low on the kubepods parent cgroup and
		// memory.low on the Burstable QoS cgroup.
		if libcontainercgroups.IsCgroup2UnifiedMode() {
			if !utilfeature.DefaultFeatureGate.Enabled(kubefeatures.MemoryQoS) ||
				!m.memoryReservationPolicy.EnforcesMemoryProtection() {
				resourceParameters.Unified = map[string]string{Cgroup2MemoryMin: "0", Cgroup2MemoryLow: "0"}
			} else if m.memoryReservationPolicy == kubeletconfig.TieredReservationMemoryReservationPolicy && qosClass == v1.PodQOSBurstable {
				resourceParameters.Unified = map[string]string{Cgroup2MemoryMin: "0"}
			}
		}

		// containerConfig object stores the cgroup specifications
		containerConfig := &CgroupConfig{
			Name:               containerName,
			ResourceParameters: resourceParameters,
		}

		// for each enumerated huge page size, the qos tiers are unbounded
		m.setHugePagesUnbounded(containerConfig)

		// check if it exists
		if !cm.Exists(containerName) {
			// Create the Burstable cgroup with the minimum too. Its default weight isn't
			// based on any pod, and setCPUCgroupConfig doesn't lower it until all pod
			// sources are ready.
			if resourceParameters.CPUShares == nil {
				minShares := uint64(MinShares)
				resourceParameters.CPUShares = &minShares
			}
			if err := cm.Create(logger, containerConfig); err != nil {
				return fmt.Errorf("failed to create top level %v QOS cgroup : %v", qosClass, err)
			}
		} else {
			// to ensure we actually have the right state, we update the config on startup
			if err := cm.Update(logger, containerConfig); err != nil {
				return fmt.Errorf("failed to update top level %v QOS cgroup : %v", qosClass, err)
			}
		}
	}
	// Reset stale memory protection on the root cgroup (kubepods.slice) at
	// startup, which the loop above
	// does not cover.
	if libcontainercgroups.IsCgroup2UnifiedMode() {
		if !utilfeature.DefaultFeatureGate.Enabled(kubefeatures.MemoryQoS) ||
			!m.memoryReservationPolicy.EnforcesMemoryProtection() {
			rootConfig := &CgroupConfig{
				Name: rootContainer,
				ResourceParameters: &ResourceConfig{
					Unified: map[string]string{
						Cgroup2MemoryMin: "0",
						Cgroup2MemoryLow: "0",
					},
				},
			}
			if err := cm.Update(logger, rootConfig); err != nil {
				logger.Error(err, "Failed to reset memory protection on root cgroup")
			}
		}
	}

	// Store the top level qos container names
	m.qosContainersInfo = QOSContainersInfo{
		Guaranteed: rootContainer,
		Burstable:  qosClasses[v1.PodQOSBurstable],
		BestEffort: qosClasses[v1.PodQOSBestEffort],
	}
	return nil
}

// setHugePagesUnbounded ensures hugetlb is effectively unbounded
func (m *qosContainerManagerImpl) setHugePagesUnbounded(cgroupConfig *CgroupConfig) error {
	hugePageLimit := map[int64]int64{}
	for _, pageSize := range libcontainercgroups.HugePageSizes() {
		pageSizeBytes, err := hugePageSizeBytes(pageSize)
		if err != nil {
			return err
		}
		hugePageLimit[pageSizeBytes] = int64(1 << 62)
	}
	cgroupConfig.ResourceParameters.HugePageLimit = hugePageLimit
	return nil
}

// hugePageSizeBytes parses a size as libcontainercgroups.HugePageSizes prints
// it: <n>KB, <n>MB or <n>GB, in powers of 1024. It accepts nothing else.
func hugePageSizeBytes(pageSize string) (int64, error) {
	cut := max(len(pageSize)-2, 0)
	var shift int
	switch pageSize[cut:] {
	case "KB":
		shift = 10
	case "MB":
		shift = 20
	case "GB":
		shift = 30
	default:
		return 0, fmt.Errorf("hugepage size %q: want <n>KB, <n>MB or <n>GB", pageSize)
	}
	// 63-shift bits keep the size within int64.
	n, err := strconv.ParseUint(pageSize[:cut], 10, 63-shift)
	if err != nil {
		return 0, fmt.Errorf("hugepage size %q: %w", pageSize, err)
	}
	return int64(n << shift), nil
}

func (m *qosContainerManagerImpl) setHugePagesConfig(configs map[v1.PodQOSClass]*CgroupConfig) error {
	for qos, cfg := range configs {
		if qos == v1.PodQOSGuaranteed {
			if err := m.setHugePagesForGuaranteed(cfg); err != nil {
				return err
			}
		} else {
			if err := m.setHugePagesUnbounded(cfg); err != nil {
				return err
			}
		}
	}
	return nil
}

// setHugePagesForGuaranteed applies node-allocatable hugepage limits to the
// Guaranteed QoS class cgroup, but only for page sizes that appear in
// SystemReserved/KubeReserved and only when pods enforcement is active.
// Unreserved page sizes stay unbounded, preserving backward compatibility.
func (m *qosContainerManagerImpl) setHugePagesForGuaranteed(cgroupConfig *CgroupConfig) error {
	if err := m.setHugePagesUnbounded(cgroupConfig); err != nil {
		return err
	}

	if !m.enforcePodsAllocatable || m.reservedHugePages.Len() == 0 {
		return nil
	}

	for name, q := range m.getNodeAllocatable() {
		if !m.reservedHugePages.Has(name) {
			continue
		}
		pageSize, err := v1helper.HugePageSizeFromResourceName(name)
		if err != nil {
			return err
		}
		cgroupConfig.ResourceParameters.HugePageLimit[pageSize.Value()] = q.Value()
	}
	return nil
}

func (m *qosContainerManagerImpl) setCPUCgroupConfig(logger klog.Logger, configs map[v1.PodQOSClass]*CgroupConfig) error {
	// Check this before listing the pods: if the sources become ready in between,
	// the list can still be incomplete.
	sourcesReady := m.sourcesReady.AllReady()
	pods := m.activePods()
	burstablePodCPURequest := int64(0)
	reuseReqs := make(v1.ResourceList, 4)
	for i := range pods {
		pod := pods[i]
		qosClass := v1qos.GetPodQOS(pod)
		if qosClass != v1.PodQOSBurstable {
			// we only care about the burstable qos tier
			continue
		}
		draNodeAllocatableEnabled := utilfeature.DefaultFeatureGate.Enabled(kubefeatures.DRANodeAllocatableResources)
		req := resource.PodRequests(pod, resource.PodResourcesOptions{
			Reuse: reuseReqs,
			// SkipPodLevelResources is set to false when PodLevelResources feature is enabled.
			SkipPodLevelResources:            !utilfeature.DefaultFeatureGate.Enabled(kubefeatures.PodLevelResources),
			UseExtraNodeAllocatableResources: draNodeAllocatableEnabled,
		})
		if request, found := req[v1.ResourceCPU]; found {
			burstablePodCPURequest += request.MilliValue()
		}
	}

	// make sure best effort is always 2 shares
	bestEffortCPUShares := uint64(MinShares)
	configs[v1.PodQOSBestEffort].ResourceParameters.CPUShares = &bestEffortCPUShares

	// set burstable shares based on current observe state
	burstableCPUShares := MilliCPUToShares(burstablePodCPURequest)

	// After a kubelet restart, activePods doesn't include all running pods until every
	// source is ready. Don't take CPU weight away from them based on a partial sum.
	if !sourcesReady {
		current, err := m.cgroupManager.GetCgroupConfig(m.qosContainersInfo.Burstable, v1.ResourceCPU)
		if err != nil {
			logger.Error(err, "Failed to read the current CPU shares, using the pods known so far", "cgroupName", m.qosContainersInfo.Burstable)
		} else if *current.CPUShares >= burstableCPUShares {
			return nil
		}
	}
	configs[v1.PodQOSBurstable].ResourceParameters.CPUShares = &burstableCPUShares
	return nil
}

// getQoSMemoryRequests sums and returns the memory request of all pods for
// guaranteed and burstable qos classes.
func (m *qosContainerManagerImpl) getQoSMemoryRequests() map[v1.PodQOSClass]int64 {
	qosMemoryRequests := map[v1.PodQOSClass]int64{
		v1.PodQOSGuaranteed: 0,
		v1.PodQOSBurstable:  0,
	}

	// Sum the pod limits for pods in each QOS class
	pods := m.activePods()
	reuseReqs := make(v1.ResourceList, 4)
	for _, pod := range pods {
		podMemoryRequest := int64(0)
		qosClass := v1qos.GetPodQOS(pod)
		if qosClass == v1.PodQOSBestEffort {
			// limits are not set for Best Effort pods
			continue
		}
		draNodeAllocatableEnabled := utilfeature.DefaultFeatureGate.Enabled(kubefeatures.DRANodeAllocatableResources)
		req := resource.PodRequests(pod, resource.PodResourcesOptions{
			Reuse:                            reuseReqs,
			UseExtraNodeAllocatableResources: draNodeAllocatableEnabled,
		})
		if request, found := req[v1.ResourceMemory]; found {
			podMemoryRequest += request.Value()
		}
		qosMemoryRequests[qosClass] += podMemoryRequest
	}

	return qosMemoryRequests
}

// setMemoryReserve sums the memory limits of all pods in a QOS class,
// calculates QOS class memory limits, and set those limits in the
// CgroupConfig for each QOS class.
func (m *qosContainerManagerImpl) setMemoryReserve(logger klog.Logger, configs map[v1.PodQOSClass]*CgroupConfig, percentReserve int64) {
	qosMemoryRequests := m.getQoSMemoryRequests()

	resources := m.getNodeAllocatable()
	allocatableResource, ok := resources[v1.ResourceMemory]
	if !ok {
		logger.V(2).Info("Allocatable memory value could not be determined, not setting QoS memory limits")
		return
	}
	allocatable := allocatableResource.Value()
	if allocatable == 0 {
		logger.V(2).Info("Allocatable memory reported as 0, might be in standalone mode, not setting QoS memory limits")
		return
	}

	for qos, limits := range qosMemoryRequests {
		logger.V(2).Info("QoS pod memory limit", "qos", qos, "limits", limits, "percentReserve", percentReserve)
	}

	// Calculate QOS memory limits
	burstableLimit := allocatable - (qosMemoryRequests[v1.PodQOSGuaranteed] * percentReserve / 100)
	bestEffortLimit := burstableLimit - (qosMemoryRequests[v1.PodQOSBurstable] * percentReserve / 100)
	configs[v1.PodQOSBurstable].ResourceParameters.Memory = &burstableLimit
	configs[v1.PodQOSBestEffort].ResourceParameters.Memory = &bestEffortLimit
}

// retrySetMemoryReserve checks for any QoS cgroups over the limit
// that was attempted to be set in the first Update() and adjusts
// their memory limit to the usage to prevent further growth.
func (m *qosContainerManagerImpl) retrySetMemoryReserve(logger klog.Logger, configs map[v1.PodQOSClass]*CgroupConfig, percentReserve int64) {
	// Unreclaimable memory usage may already exceeded the desired limit
	// Attempt to set the limit near the current usage to put pressure
	// on the cgroup and prevent further growth.
	for qos, config := range configs {
		usage, err := m.cgroupManager.MemoryUsage(config.Name)
		if err != nil {
			logger.V(2).Info("Failed to get resource stats", "err", err)
			return
		}

		// Because there is no good way to determine of the original Update()
		// on the memory resource was successful, we determine failure of the
		// first attempt by checking if the usage is above the limit we attempt
		// to set.  If it is, we assume the first attempt to set the limit failed
		// and try again setting the limit to the usage.  Otherwise we leave
		// the CgroupConfig as is.
		if configs[qos].ResourceParameters.Memory != nil && usage > *configs[qos].ResourceParameters.Memory {
			configs[qos].ResourceParameters.Memory = &usage
		}
	}
}

// setMemoryQoS sets cgroup v2 memory protection for QoS-class cgroups.
// The policy determines which request totals protect each QoS class.
func (m *qosContainerManagerImpl) setMemoryQoS(logger klog.Logger, configs map[v1.PodQOSClass]*CgroupConfig) {
	setUnified := func(qos v1.PodQOSClass, key string, value int64) {
		if configs[qos].ResourceParameters.Unified == nil {
			configs[qos].ResourceParameters.Unified = make(map[string]string)
		}
		configs[qos].ResourceParameters.Unified[key] = strconv.FormatInt(value, 10)
		logger.V(4).Info("MemoryQoS config for qos", "qos", qos, "key", key, "value", value)
	}

	qosMemoryRequests := m.getQoSMemoryRequests()

	burstableRequests := qosMemoryRequests[v1.PodQOSBurstable]
	guaranteedRequests := qosMemoryRequests[v1.PodQOSGuaranteed]
	allRequests := guaranteedRequests + burstableRequests
	var minRequests, lowRequests int64
	switch m.memoryReservationPolicy {
	case kubeletconfig.HardMemoryReservationPolicy:
		minRequests = allRequests
	case kubeletconfig.SoftMemoryReservationPolicy:
		lowRequests = allRequests
	case kubeletconfig.TieredReservationMemoryReservationPolicy:
		minRequests = guaranteedRequests
		lowRequests = burstableRequests
	}

	kubeletmetrics.MemoryQoSNodeMemoryMinBytes.Set(float64(minRequests))
	kubeletmetrics.MemoryQoSNodeMemoryLowBytes.Set(float64(lowRequests))

	// Root (kubepods.slice): ancestor coverage for both protection chains.
	// v1.PodQOSGuaranteed is the map key for the root cgroup, not per-pod config.
	rootMin := minRequests
	if m.memoryReservationPolicy == kubeletconfig.TieredReservationMemoryReservationPolicy {
		rootMin += burstableRequests
	}
	setUnified(v1.PodQOSGuaranteed, Cgroup2MemoryMin, rootMin)
	setUnified(v1.PodQOSGuaranteed, Cgroup2MemoryLow, lowRequests)
	switch m.memoryReservationPolicy {
	case kubeletconfig.HardMemoryReservationPolicy:
		setUnified(v1.PodQOSBurstable, Cgroup2MemoryMin, burstableRequests)
		setUnified(v1.PodQOSBurstable, Cgroup2MemoryLow, 0)
	case kubeletconfig.SoftMemoryReservationPolicy:
		setUnified(v1.PodQOSBurstable, Cgroup2MemoryMin, 0)
		setUnified(v1.PodQOSBurstable, Cgroup2MemoryLow, burstableRequests)
	case kubeletconfig.TieredReservationMemoryReservationPolicy:
		setUnified(v1.PodQOSBurstable, Cgroup2MemoryLow, burstableRequests)
	}
}

func (m *qosContainerManagerImpl) UpdateCgroups(logger klog.Logger) error {
	m.Lock()
	defer m.Unlock()

	qosConfigs := map[v1.PodQOSClass]*CgroupConfig{
		v1.PodQOSGuaranteed: {
			Name:               m.qosContainersInfo.Guaranteed,
			ResourceParameters: &ResourceConfig{},
		},
		v1.PodQOSBurstable: {
			Name:               m.qosContainersInfo.Burstable,
			ResourceParameters: &ResourceConfig{},
		},
		v1.PodQOSBestEffort: {
			Name:               m.qosContainersInfo.BestEffort,
			ResourceParameters: &ResourceConfig{},
		},
	}

	// update the qos level cgroup settings for cpu shares
	if err := m.setCPUCgroupConfig(logger, qosConfigs); err != nil {
		return err
	}

	// update the qos level cgroup settings for huge pages
	if err := m.setHugePagesConfig(qosConfigs); err != nil {
		return err
	}

	// With MemoryQoS enabled on cgroup v2 and MemoryReservationPolicy set to
	// Soft, Hard, or TieredReservation, update memory.min/memory.low as pods
	// come and go. The None policy and feature-gate-disabled rollback cases
	// are handled at startup to avoid unnecessary systemd SetUnitProperties
	// calls that reset unrelated cgroup properties as a side effect.
	if utilfeature.DefaultFeatureGate.Enabled(kubefeatures.MemoryQoS) && libcontainercgroups.IsCgroup2UnifiedMode() &&
		m.memoryReservationPolicy.EnforcesMemoryProtection() {
		m.setMemoryQoS(logger, qosConfigs)
	}

	if utilfeature.DefaultFeatureGate.Enabled(kubefeatures.QOSReserved) {
		for resource, percentReserve := range m.qosReserved {
			switch resource {
			case v1.ResourceMemory:
				m.setMemoryReserve(logger, qosConfigs, percentReserve)
			}
		}

		updateSuccess := true
		for _, config := range qosConfigs {
			err := m.cgroupManager.Update(logger, config)
			if err != nil {
				updateSuccess = false
			}
		}
		if updateSuccess {
			logger.V(4).Info("Updated QoS cgroup configuration")
			return nil
		}

		// If the resource can adjust the ResourceConfig to increase likelihood of
		// success, call the adjustment function here.  Otherwise, the Update() will
		// be called again with the same values.
		for resource, percentReserve := range m.qosReserved {
			switch resource {
			case v1.ResourceMemory:
				m.retrySetMemoryReserve(logger, qosConfigs, percentReserve)
			}
		}
	}

	for _, config := range qosConfigs {
		err := m.cgroupManager.Update(logger, config)
		if err != nil {
			logger.Error(err, "Failed to update QoS cgroup configuration")
			return err
		}
	}

	logger.V(4).Info("Updated QoS cgroup configuration")
	return nil
}

type qosContainerManagerNoop struct {
	cgroupRoot CgroupName
}

var _ QOSContainerManager = &qosContainerManagerNoop{}

func (m *qosContainerManagerNoop) GetQOSContainersInfo() QOSContainersInfo {
	return QOSContainersInfo{}
}

func (m *qosContainerManagerNoop) Start(_ context.Context, _ func() v1.ResourceList, _ ActivePodsFunc, _ config.SourcesReady) error {
	return nil
}

func (m *qosContainerManagerNoop) UpdateCgroups(_ klog.Logger) error {
	return nil
}
