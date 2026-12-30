//go:build linux

/*
Copyright 2018 The Kubernetes Authors.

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

package kuberuntime

import (
	"context"
	"fmt"
	"math"
	"os"
	"strconv"
	"sync"
	"time"

	cadvisorv1 "github.com/google/cadvisor/lib/model"
	libcontainercgroups "github.com/opencontainers/cgroups"

	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	resourcehelper "k8s.io/component-helpers/resource"
	runtimeapi "k8s.io/cri-api/pkg/apis/runtime/v1"
	"k8s.io/klog/v2"

	v1helper "k8s.io/kubernetes/pkg/apis/core/v1/helper"
	kubeapiqos "k8s.io/kubernetes/pkg/apis/core/v1/helper/qos"
	kubefeatures "k8s.io/kubernetes/pkg/features"
	kubeletconfiginternal "k8s.io/kubernetes/pkg/kubelet/apis/config"
	"k8s.io/kubernetes/pkg/kubelet/cm"
	kubecontainer "k8s.io/kubernetes/pkg/kubelet/container"
	"k8s.io/kubernetes/pkg/kubelet/events"
	"k8s.io/kubernetes/pkg/kubelet/qos"
	"k8s.io/kubernetes/pkg/kubelet/types"
	"k8s.io/utils/ptr"
)

var defaultPageSize = int64(os.Getpagesize())

// applyPlatformSpecificContainerConfig applies platform specific configurations to runtimeapi.ContainerConfig.
func (m *kubeGenericRuntimeManager) applyPlatformSpecificContainerConfig(ctx context.Context, config *runtimeapi.ContainerConfig, container *v1.Container, pod *v1.Pod, uid *int64, username string, nsTarget *kubecontainer.ContainerID) error {
	enforceMemoryQoS := false
	// Set memory.min and memory.high if MemoryQoS enabled with cgroups v2
	if utilfeature.DefaultFeatureGate.Enabled(kubefeatures.MemoryQoS) &&
		isCgroup2UnifiedMode() {
		enforceMemoryQoS = true
	}
	cl, err := m.generateLinuxContainerConfig(ctx, container, pod, uid, username, nsTarget, enforceMemoryQoS)
	if err != nil {
		return err
	}
	config.Linux = cl

	if utilfeature.DefaultFeatureGate.Enabled(kubefeatures.UserNamespacesSupport) {
		if userns := cl.SecurityContext.NamespaceOptions.UsernsOptions; userns != nil {
			logger := klog.FromContext(ctx)
			for _, mount := range config.Mounts {
				// devtmpfs does not support ID-mapped mounts, so a mapped device node keeps the container from
				// starting. Device plugins return such mounts from Allocate, where the pod cannot opt out.
				if isDeviceNode(mount.HostPath) {
					logger.V(4).Info("Not ID-mapping a mount of a device node", "pod", klog.KObj(pod), "containerName", container.Name, "hostPath", mount.HostPath, "containerPath", mount.ContainerPath)
					continue
				}
				mount.UidMappings = userns.Uids
				mount.GidMappings = userns.Gids
			}
		}
	}
	return nil
}

// isDeviceNode reports whether path is a character or a block device. Symbolic links are followed, as they are
// when the path is bind-mounted.
func isDeviceNode(path string) bool {
	info, err := os.Stat(path)
	return err == nil && info.Mode()&os.ModeDevice != 0
}

// generateLinuxContainerConfig generates linux container config for kubelet runtime v1.
func (m *kubeGenericRuntimeManager) generateLinuxContainerConfig(ctx context.Context, container *v1.Container, pod *v1.Pod, uid *int64, username string, nsTarget *kubecontainer.ContainerID, enforceMemoryQoS bool) (*runtimeapi.LinuxContainerConfig, error) {
	sc, err := m.determineEffectiveSecurityContext(ctx, pod, container, uid, username)
	if err != nil {
		return nil, err
	}
	lc := &runtimeapi.LinuxContainerConfig{
		Resources:       m.generateLinuxContainerResources(ctx, pod, container, enforceMemoryQoS),
		SecurityContext: sc,
	}

	if nsTarget != nil && lc.SecurityContext.NamespaceOptions.Pid == runtimeapi.NamespaceMode_CONTAINER {
		lc.SecurityContext.NamespaceOptions.Pid = runtimeapi.NamespaceMode_TARGET
		lc.SecurityContext.NamespaceOptions.TargetId = nsTarget.ID
	}

	return lc, nil
}

// getCPULimit returns the CPU limit for the container to be used to calculate
// Linux Container Resources.
func getCPULimit(pod *v1.Pod, container *v1.Container, extraNodeAllocatableLimits v1.ResourceList) *resource.Quantity {
	// When container-level CPU limit is not set, the pod-level
	// limit is used in the calculation for components relying on linux resource limits
	// to be set.
	if container.Resources.Limits.Cpu().IsZero() {
		if utilfeature.DefaultFeatureGate.Enabled(kubefeatures.PodLevelResources) && pod.Spec.Resources != nil {
			return pod.Spec.Resources.Limits.Cpu()
		}
	}
	limit := container.Resources.Limits.Cpu()
	extraNodeAllocatableCPULimit, exists := extraNodeAllocatableLimits[v1.ResourceCPU]
	if limit.IsZero() || !exists || extraNodeAllocatableCPULimit.IsZero() {
		return limit
	}
	// Only add DRA values to limits if limits are explicitly specified in the container spec.
	// If not, we retain the current defaults which is setting to pod-level limits if specified, or unlimited.
	if origContainer := kubecontainer.GetContainerSpec(pod, container.Name); origContainer != nil && origContainer.Resources.Limits.Cpu().IsZero() {
		return limit
	}
	q := limit.DeepCopy()
	q.Add(extraNodeAllocatableCPULimit)
	return &q
}

// getMemoryLimit returns the memory limit for the container to be used to calculate
// Linux Container Resources.
func getMemoryLimit(pod *v1.Pod, container *v1.Container, extraNodeAllocatableLimits v1.ResourceList) *resource.Quantity {
	// When container-level memory limit is not set, the pod-level
	// limit is used in the calculation for components relying on linux resource limits
	// to be set.
	if container.Resources.Limits.Memory().IsZero() {
		if utilfeature.DefaultFeatureGate.Enabled(kubefeatures.PodLevelResources) && pod.Spec.Resources != nil {
			return pod.Spec.Resources.Limits.Memory()
		}
	}
	limit := container.Resources.Limits.Memory()
	extraNodeAllocatableMemoryLimit, exists := extraNodeAllocatableLimits[v1.ResourceMemory]
	if limit.IsZero() || !exists || extraNodeAllocatableMemoryLimit.IsZero() {
		return limit
	}
	// Only add DRA values to limits if limits are explicitly specified in the container spec.
	// If not, we retain the current defaults which is setting to pod-level limits if specified, or unlimited.
	if origContainer := kubecontainer.GetContainerSpec(pod, container.Name); origContainer != nil && origContainer.Resources.Limits.Memory().IsZero() {
		return limit
	}
	q := limit.DeepCopy()
	q.Add(extraNodeAllocatableMemoryLimit)
	return &q
}

// generateLinuxContainerResources generates linux container resources config for runtime
func (m *kubeGenericRuntimeManager) generateLinuxContainerResources(ctx context.Context, pod *v1.Pod, container *v1.Container, enforceMemoryQoS bool) *runtimeapi.LinuxContainerResources {
	logger := klog.FromContext(ctx)
	// set linux container resources
	var cpuRequest *resource.Quantity
	if _, cpuRequestExists := container.Resources.Requests[v1.ResourceCPU]; cpuRequestExists {
		cpuRequest = container.Resources.Requests.Cpu()
	}

	var extraNodeAllocatableLimits, extraNodeAllocatableRequests v1.ResourceList
	if utilfeature.DefaultFeatureGate.Enabled(kubefeatures.DRANodeAllocatableResources) {
		extraNodeAllocatableLimits = resourcehelper.GetExtraNodeAllocatableResourcesLimits(pod, container.Name)
		extraNodeAllocatableRequests = resourcehelper.GetExtraNodeAllocatableResourcesRequests(pod, container.Name)
	}
	memoryLimit := getMemoryLimit(pod, container, extraNodeAllocatableLimits)
	cpuLimit := getCPULimit(pod, container, extraNodeAllocatableLimits)

	// If request is not specified, default it to CPU limit without DRA allocations to prevent
	// calculateLinuxResources from falling back to the DRA-inflated cpuLimit.
	if cpuRequest == nil {
		cpuRequest = getCPULimit(pod, container, nil)
	}
	// Unlike limits, a request that is omitted in the spec is zero, so DRA requests are always added.
	if extraCPURequest := extraNodeAllocatableRequests.Cpu(); !extraCPURequest.IsZero() {
		q := *cpuRequest
		q.Add(*extraCPURequest)
		cpuRequest = &q
	}

	// If pod has exclusive cpu and the container in question has integer cpu requests
	// the cfs quota will not be enforced
	hasExclusiveCPUs := m.containerManager.ContainerHasExclusiveCPUs(logger, pod, container)
	logger.V(5).Info("Enforcing CFS quota", "pod", klog.KObj(pod), "unlimited", hasExclusiveCPUs)
	lcr := m.calculateLinuxResources(cpuRequest, cpuLimit, memoryLimit, hasExclusiveCPUs)

	lcr.OomScoreAdj = int64(qos.GetContainerOOMScoreAdjust(pod, container,
		int64(m.machineInfo.MemoryCapacity)))

	lcr.HugepageLimits = GetHugepageLimitsFromResources(ctx, pod, container.Resources, extraNodeAllocatableLimits)

	// Configure swap for the container
	m.configureContainerSwapResources(ctx, lcr, pod, container)

	// Set memory.min and memory.high to enforce MemoryQoS
	if enforceMemoryQoS {
		unified := map[string]string{}
		memoryRequestSpec := container.Resources.Requests.Memory().Value()
		memoryRequest := memoryRequestSpec + extraNodeAllocatableRequests.Memory().Value()
		memoryLimitSpec := container.Resources.Limits.Memory().Value()
		qosClass := kubeapiqos.GetPodQOS(pod)
		// DRA overhead can make requests positive even for containers in BestEffort pods.
		// Preserve the existing TieredReservation behavior for compatibility.
		if memoryRequest != 0 && m.memoryReservationPolicy.EnforcesMemoryProtection() &&
			(qosClass != v1.PodQOSBestEffort || m.memoryReservationPolicy == kubeletconfiginternal.TieredReservationMemoryReservationPolicy) {
			switch m.memoryReservationPolicy {
			case kubeletconfiginternal.HardMemoryReservationPolicy:
				unified[cm.Cgroup2MemoryMin] = strconv.FormatInt(memoryRequest, 10)
			case kubeletconfiginternal.SoftMemoryReservationPolicy:
				unified[cm.Cgroup2MemoryLow] = strconv.FormatInt(memoryRequest, 10)
			case kubeletconfiginternal.TieredReservationMemoryReservationPolicy:
				if qosClass == v1.PodQOSGuaranteed {
					unified[cm.Cgroup2MemoryMin] = strconv.FormatInt(memoryRequest, 10)
				} else {
					unified[cm.Cgroup2MemoryLow] = strconv.FormatInt(memoryRequest, 10)
				}
			}
		} else {
			unified[cm.Cgroup2MemoryMin] = "0"
			unified[cm.Cgroup2MemoryLow] = "0"
		}
		// When PodLevelResources is active and the container has no memory limit,
		// skip container-level memory.high — the pod cgroup's memory.high handles
		// throttling hierarchically (kernel walks ancestors in try_charge_memcg).
		skipContainerMemoryHigh := memoryLimitSpec == 0 &&
			utilfeature.DefaultFeatureGate.Enabled(kubefeatures.PodLevelResources) &&
			pod.Spec.Resources != nil &&
			!pod.Spec.Resources.Limits.Memory().IsZero()
		if m.memoryThrottlingFactor != nil && !skipContainerMemoryHigh && (memoryRequestSpec != memoryLimitSpec || memoryRequestSpec == 0) {
			memoryLimitVal := memoryLimitSpec
			if _, exists := extraNodeAllocatableLimits[v1.ResourceMemory]; exists && memoryLimit != nil && memoryLimitSpec != 0 {
				// memoryLimit computed above should include DRA already.
				// We use the DRA-inflated memory limit to calculate the throttling threshold (memory.high)
				// so that Burstable pods are not throttled early at their standard Spec limit.
				// However, the QoS classification remains strictly based on the pure spec requests and limits
				// and does not consider DRA. With DRA node allocatable claims, we continue to
				// 1. Skip setting memory.high for guaranteed pods.
				// 2. Set memory.high based on node memory capacity for besteffort pods.
				memoryLimitVal = memoryLimit.Value()
			}
			// The formula for memory.high for container cgroup is modified in Alpha stage of the feature in K8s v1.27.
			// It will be set based on formula:
			// `memory.high=floor[(requests.memory + memory throttling factor * (limits.memory or node allocatable memory - requests.memory))/pageSize] * pageSize`
			// More info: https://git.k8s.io/enhancements/keps/sig-node/2570-memory-qos
			memoryHigh := int64(0)
			if memoryLimitVal != 0 {
				memoryHigh = int64(math.Floor(
					float64(memoryRequest)+
						(float64(memoryLimitVal)-float64(memoryRequest))*float64(*m.memoryThrottlingFactor))/float64(defaultPageSize)) * defaultPageSize
			} else {
				allocatable := m.getNodeAllocatable()
				allocatableMemory, ok := allocatable[v1.ResourceMemory]
				if ok && allocatableMemory.Value() > 0 {
					memoryHigh = int64(math.Floor(
						float64(memoryRequest)+
							(float64(allocatableMemory.Value())-float64(memoryRequest))*(*m.memoryThrottlingFactor))/float64(defaultPageSize)) * defaultPageSize
				}
			}
			if memoryHigh != 0 && memoryHigh > memoryRequest {
				unified[cm.Cgroup2MemoryHigh] = strconv.FormatInt(memoryHigh, 10)
			}
		}
		if len(unified) > 0 {
			if lcr.Unified == nil {
				lcr.Unified = unified
			} else {
				for k, v := range unified {
					lcr.Unified[k] = v
				}
			}
			logger.V(4).Info("MemoryQoS config for container", "pod", klog.KObj(pod), "containerName", container.Name, "unified", unified)
		}
	} else if isCgroup2UnifiedMode() {
		// When MemoryQoS is off, explicitly reset memory.high to "max" so
		// that InPlacePodResize clears the stale throttle limit on containers
		// that were created while MemoryQoS was enabled.
		if lcr.Unified == nil {
			lcr.Unified = map[string]string{}
		}
		lcr.Unified[cm.Cgroup2MemoryHigh] = "max"
	}

	return lcr
}

// configureContainerSwapResources configures the swap resources for a specified (linux) container.
// Swap is only configured if a swap cgroup controller is available.
func (m *kubeGenericRuntimeManager) configureContainerSwapResources(ctx context.Context, lcr *runtimeapi.LinuxContainerResources, pod *v1.Pod, container *v1.Container) {
	if utilfeature.DefaultFeatureGate.Enabled(kubefeatures.WorkloadControlledSwap) {
		// KEP-5359: the swap limit is a single number derived by effectiveSwapLimit,
		// shared with the in-place resize path so creation and resize agree.
		if !m.nodeSwapEnabled() {
			// Warn only on container creation (when container points to the pod spec entry).
			// The in-place resize path passes a synthetic container copy (see updatePodContainerResources).
			explicit := false
			if spec := kubecontainer.GetContainerSpec(pod, container.Name); spec != nil && spec == container {
				explicit = cm.HasExplicitSwapLimit(pod, spec)
			}
			if explicit && m.recorder != nil {
				m.recordContainerEvent(ctx, pod, container, "", v1.EventTypeWarning, events.SwapLimitNotEnforced,
					"Container %s has a swap limit (resources.limits.swap on the container or the pod) but this node cannot enforce it (swapBehavior=%q, cgroup v2: %t, swap controller: %t)",
					container.Name, m.memorySwapBehavior, isCgroup2UnifiedMode(), m.getSwapControllerAvailable())
			}
			if m.getSwapControllerAvailable() {
				swapConfigurationHelper := newSwapConfigurationHelper(*m.machineInfo, m.getSwapControllerAvailable)
				swapConfigurationHelper.ConfigureNoSwap(ctx, lcr)
			}
			return
		}
		if spec := kubecontainer.GetContainerSpec(pod, container.Name); spec != nil && spec == container {
			// Container creation only, as above.
			m.warnSwapLimitAbovePodLimit(ctx, pod, container)
		}
		swapConfigurationHelper := newSwapConfigurationHelper(*m.machineInfo, m.getSwapControllerAvailable)
		swapConfigurationHelper.configureSwap(ctx, lcr, formatSwapLimit(m.effectiveSwapLimit(pod, container)))
		return
	}

	if !m.getSwapControllerAvailable() {
		return
	}

	swapConfigurationHelper := newSwapConfigurationHelper(*m.machineInfo, m.getSwapControllerAvailable)

	// NOTE(ehashman): Behavior is defined in the opencontainers runtime spec:
	// https://github.com/opencontainers/runtime-spec/blob/1c3f411f041711bbeecf35ff7e93461ea6789220/config-linux.md#memory
	switch m.GetContainerSwapBehavior(pod, container) {
	case types.NoSwap:
		swapConfigurationHelper.ConfigureNoSwap(ctx, lcr)
	case types.LimitedSwap:
		swapConfigurationHelper.ConfigureLimitedSwap(ctx, lcr, container)
	default:
		swapConfigurationHelper.ConfigureNoSwap(ctx, lcr)
	}
}

// nodeSwapEnabled reports whether this kubelet can configure swap at all.
func (m *kubeGenericRuntimeManager) nodeSwapEnabled() bool {
	if !cm.IsSwapBehaviorEnabled(m.memorySwapBehavior) {
		return false
	}
	if !m.getSwapControllerAvailable() {
		return false
	}
	return isCgroup2UnifiedMode()
}

// limitedSwapPodLimit returns the swap limit that LimitedSwap puts on the pod
// cgroup of a pod with pod-level resources (see cm.ApplyPodLevelSwapConfig),
// and whether one applies. A pod-level limits.swap replaces it.
func (m *kubeGenericRuntimeManager) limitedSwapPodLimit(pod *v1.Pod) (int64, bool) {
	if !m.workloadSwapLimitsEnabled() || types.SwapBehavior(m.memorySwapBehavior) != types.LimitedSwap {
		return 0, false
	}
	if !utilfeature.DefaultFeatureGate.Enabled(kubefeatures.PodLevelResources) || !resourcehelper.IsPodLevelResourcesSet(pod) || cm.HasExplicitSwapLimit(pod, nil) {
		return 0, false
	}
	eligible, podMemoryRequest := cm.IsPodEligibleForSwap(pod)
	if !eligible {
		return 0, true
	}
	limit, err := cm.CalcSwapForBurstablePods(podMemoryRequest, int64(m.machineInfo.MemoryCapacity), int64(m.machineInfo.SwapCapacity))
	if err != nil {
		return 0, true
	}
	return limit, true
}

// warnSwapLimitAbovePodLimit emits SwapLimitNotEnforced when container declares
// a limits.swap above the swap limit LimitedSwap put on its pod cgroup. The
// pod cgroup caps the container, so the declared limit is not fully available
// until the pod sets its own limits.swap.
func (m *kubeGenericRuntimeManager) warnSwapLimitAbovePodLimit(ctx context.Context, pod *v1.Pod, container *v1.Container) {
	declared, ok := container.Resources.Limits[v1.ResourceSwap]
	if !ok || m.recorder == nil {
		return
	}
	podLimit, capped := m.limitedSwapPodLimit(pod)
	if !capped || declared.Value() <= podLimit {
		return
	}
	m.recordContainerEvent(ctx, pod, container, "", v1.EventTypeWarning, events.SwapLimitNotEnforced,
		"Container %s resources.limits.swap (%s) exceeds the pod swap limit (%s) that LimitedSwap calculates for a pod with pod-level resources; set resources.limits.swap on the pod to raise it",
		container.Name, declared.String(), resource.NewQuantity(podLimit, resource.BinarySI).String())
}

// swapLimitMax is the effectiveSwapLimit of a container whose memory.swap.max
// is "max": LimitedSwap leaves a container without a memory request unbounded
// when pod-level resources are set, and the pod cgroup caps its swap.
const swapLimitMax = int64(math.MaxInt64)

func formatSwapLimit(limit int64) string {
	if limit == swapLimitMax {
		return cm.Cgroup2MaxSwapLimit
	}
	return strconv.FormatInt(limit, 10)
}

// effectiveSwapLimit returns the memory.swap.max value (bytes) the kubelet
// intends for container. It is evaluated against whatever resources are on the
// given pod/container, so the resize path can call it with actuated copies as
// well as the desired spec. It returns 0 when the node cannot enforce swap
// (see nodeSwapEnabled).
//
// Precedence (KEP-5359 "workload swap wins"):
//  1. container resources.limits.swap
//  2. pod resources.limits.swap (PodLevelResources)
//  3. node mode default: the LimitedSwap value (proportional to the memory
//     request, or swapLimitMax), otherwise 0
func (m *kubeGenericRuntimeManager) effectiveSwapLimit(pod *v1.Pod, container *v1.Container) int64 {
	if !m.nodeSwapEnabled() {
		return 0
	}
	if q, ok := container.Resources.Limits[v1.ResourceSwap]; ok {
		return q.Value()
	}
	if utilfeature.DefaultFeatureGate.Enabled(kubefeatures.PodLevelResources) {
		if limit, ok := cm.PodSwapLimit(pod); ok {
			return limit
		}
	}
	// Same derivation as ConfigureLimitedSwap, which serves this case when the
	// WorkloadControlledSwap gate is off.
	if types.SwapBehavior(m.memorySwapBehavior) != types.LimitedSwap || !cm.IsContainerEligibleForSwap(pod, container) {
		return 0
	}
	memoryRequest := container.Resources.Requests.Memory()
	if memoryRequest.IsZero() {
		return swapLimitMax
	}
	limit, err := cm.CalcSwapForBurstablePods(memoryRequest.Value(), int64(m.machineInfo.MemoryCapacity), int64(m.machineInfo.SwapCapacity))
	if err != nil {
		return 0
	}
	return limit
}

// GetContainerSwapBehavior checks what swap behavior should be configured for a container,
// considering the requirements for enabling swap.
func (m *kubeGenericRuntimeManager) GetContainerSwapBehavior(pod *v1.Pod, container *v1.Container) types.SwapBehavior {
	if utilfeature.DefaultFeatureGate.Enabled(kubefeatures.WorkloadControlledSwap) {
		if !m.nodeSwapEnabled() {
			return types.NoSwap
		}
		// A nil container asks about the node.
		if container == nil {
			return types.SwapBehavior(m.memorySwapBehavior)
		}
		if cm.HasExplicitSwapLimit(pod, container) {
			return types.WorkloadControlledSwap
		}
		// Without a swap limit from the workload the node mode decides: the
		// LimitedSwap rules below, and no swap on a WorkloadControlledSwap node.
	}
	if types.SwapBehavior(m.memorySwapBehavior) == types.LimitedSwap &&
		m.getSwapControllerAvailable != nil &&
		m.getSwapControllerAvailable() &&
		isCgroup2UnifiedMode() &&
		cm.IsContainerEligibleForSwap(pod, container) {
		return types.LimitedSwap
	}
	return types.NoSwap
}

// generateContainerResources generates platform specific (linux) container resources config for runtime
func (m *kubeGenericRuntimeManager) generateContainerResources(ctx context.Context, pod *v1.Pod, container *v1.Container) *runtimeapi.ContainerResources {
	enforceMemoryQoS := false
	// Set memory.min and memory.high if MemoryQoS enabled with cgroups v2
	if utilfeature.DefaultFeatureGate.Enabled(kubefeatures.MemoryQoS) &&
		isCgroup2UnifiedMode() {
		enforceMemoryQoS = true
	}
	return &runtimeapi.ContainerResources{
		Linux: m.generateLinuxContainerResources(ctx, pod, container, enforceMemoryQoS),
	}
}

// generateUpdatePodSandboxResourcesRequest generates platform specific (linux) podsandox resources config for runtime
func (m *kubeGenericRuntimeManager) generateUpdatePodSandboxResourcesRequest(sandboxID string, pod *v1.Pod, podResources *cm.ResourceConfig) *runtimeapi.UpdatePodSandboxResourcesRequest {

	podResourcesWithoutOverhead := subtractOverheadFromResourceConfig(podResources, pod)
	return &runtimeapi.UpdatePodSandboxResourcesRequest{
		PodSandboxId: sandboxID,
		Overhead:     m.convertOverheadToLinuxResources(pod),
		Resources:    convertResourceConfigToLinuxContainerResources(podResourcesWithoutOverhead),
	}
}

// calculateLinuxResources will create the linuxContainerResources type based on the provided CPU and memory resource requests, limits
func (m *kubeGenericRuntimeManager) calculateLinuxResources(cpuRequest, cpuLimit, memoryLimit *resource.Quantity, hasExclusiveCPUs bool) *runtimeapi.LinuxContainerResources {
	resources := runtimeapi.LinuxContainerResources{}
	var cpuShares int64

	memLimit := memoryLimit.Value()

	// If request is not specified, but limit is, we want request to default to limit.
	// API server does this for new containers, but we repeat this logic in Kubelet
	// for containers running on existing Kubernetes clusters.
	if cpuRequest == nil && cpuLimit != nil {
		cpuShares = int64(cm.MilliCPUToShares(cpuLimit.MilliValue()))
	} else {
		// if cpuRequest.Amount is nil, then MilliCPUToShares will return the minimal number
		// of CPU shares.
		cpuShares = int64(cm.MilliCPUToShares(cpuRequest.MilliValue()))
	}
	resources.CpuShares = cpuShares
	if memLimit != 0 {
		resources.MemoryLimitInBytes = memLimit
	}

	if m.cpuCFSQuota {
		// if cpuLimit.Amount is nil, then the appropriate default value is returned
		// to allow full usage of cpu resource.
		cpuPeriod := int64(cm.QuotaPeriod)
		if utilfeature.DefaultFeatureGate.Enabled(kubefeatures.CPUCFSQuotaPeriod) {
			// kubeGenericRuntimeManager.cpuCFSQuotaPeriod is provided in time.Duration,
			// but we need to convert it to number of microseconds which is used by kernel.
			cpuPeriod = int64(m.cpuCFSQuotaPeriod.Duration / time.Microsecond)
		}
		cpuQuota := cm.MilliCPUToQuota(cpuLimit.MilliValue(), cpuPeriod)
		resources.CpuQuota = cpuQuota
		// If pod has exclusive cpu the sandbox will not have cfs quota enforced
		if hasExclusiveCPUs {
			resources.CpuQuota = int64(-1)
		}
		resources.CpuPeriod = cpuPeriod
	}

	// runc requires cgroupv2 for unified mode
	if isCgroup2UnifiedMode() && !ptr.Deref(m.singleProcessOOMKill, true) {
		resources.Unified = map[string]string{
			// Ask the kernel to kill all processes in the container cgroup in case of OOM.
			// See memory.oom.group in https://www.kernel.org/doc/html/latest/admin-guide/cgroup-v2.html for
			// more info.
			"memory.oom.group": "1",
		}
	}
	return &resources
}

// GetHugepageLimitsFromResources returns limits of each hugepages from resources.
func GetHugepageLimitsFromResources(ctx context.Context, pod *v1.Pod, containerResources v1.ResourceRequirements, extraNodeAllocatableLimits v1.ResourceList) []*runtimeapi.HugepageLimit {
	var hugepageLimits []*runtimeapi.HugepageLimit

	// For each page size, limit to 0.
	for _, pageSize := range libcontainercgroups.HugePageSizes() {
		hugepageLimits = append(hugepageLimits, &runtimeapi.HugepageLimit{
			PageSize: pageSize,
			Limit:    uint64(0),
		})
	}

	requiredHugepageLimits := map[string]uint64{}

	// When hugepage limits are specified at pod level and no hugepage limits are
	// specified at container level, the container's cgroup will reflect the pod level limit.
	if utilfeature.DefaultFeatureGate.Enabled(kubefeatures.PodLevelResources) && pod.Spec.Resources != nil {
		for limitName, limitAmount := range pod.Spec.Resources.Limits {
			readAndDefineRequiredHugepageLimit(ctx, requiredHugepageLimits, limitName, limitAmount)
		}
	}

	// If both the pod level and the container level specify hugepages, the container
	// level will have precedence, so the container's hugepages limit will be reflected
	// in the container's cgroup values.
	for resourceObj, amountObj := range containerResources.Limits {
		readAndDefineRequiredHugepageLimit(ctx, requiredHugepageLimits, resourceObj, amountObj)
	}

	// Apply DRA hugepage allocations, even if container spec limits are omitted.
	// Unlike CPU/Memory (which default to unlimited), hugepages default to 0 (disallowed)
	// when its not specified in the spec.
	// We must explicitly set the limit to the DRA allocation to allow container processes
	// to allocate hugepages when pod-level limits are absent.
	for resourceObj, amountObj := range extraNodeAllocatableLimits {
		if v1helper.IsHugePageResourceName(resourceObj) {
			pageSize, err := v1helper.HugePageSizeFromResourceName(resourceObj)
			if err != nil {
				continue
			}
			sizeString, err := v1helper.HugePageUnitSizeFromByteSize(pageSize.Value())
			if err != nil {
				continue
			}

			// Determine if a pod-level limit is set for this specific hugepage resource.
			podLevelLimitsSet := false
			if utilfeature.DefaultFeatureGate.Enabled(kubefeatures.PodLevelResources) && pod.Spec.Resources != nil {
				_, podLevelLimitsSet = pod.Spec.Resources.Limits[resourceObj]
			}
			_, containerSpecLimitsSet := containerResources.Limits[resourceObj]

			if containerSpecLimitsSet {
				// Case A: Container limit is explicitly specified -> inflate it with DRA.
				requiredHugepageLimits[sizeString] += uint64(amountObj.Value())
			} else if !podLevelLimitsSet {
				// Case B: No pod-level limit is set for this hugepage size, and container limit is omitted -> set limit to DRA allocation.
				requiredHugepageLimits[sizeString] = uint64(amountObj.Value())
			}
			// Case C: Pod-level limit for this hugepage size is set, but container limit is omitted -> retain the inherited pod-level limit already set in requiredHugepageLimits.
		}
	}

	for _, hugepageLimit := range hugepageLimits {
		if limit, exists := requiredHugepageLimits[hugepageLimit.PageSize]; exists {
			hugepageLimit.Limit = limit
		}
	}

	return hugepageLimits
}

func readAndDefineRequiredHugepageLimit(ctx context.Context, requiredHugepageLimits map[string]uint64, resourceObj v1.ResourceName, amountObj resource.Quantity) {
	logger := klog.FromContext(ctx)

	if !v1helper.IsHugePageResourceName(resourceObj) {
		return
	}

	pageSize, err := v1helper.HugePageSizeFromResourceName(resourceObj)
	if err != nil {
		logger.Info("Failed to get hugepage size from resource", "object", resourceObj, "err", err)
		return
	}

	sizeString, err := v1helper.HugePageUnitSizeFromByteSize(pageSize.Value())
	if err != nil {
		logger.Info("Size is invalid", "object", resourceObj, "err", err)
		return
	}
	requiredHugepageLimits[sizeString] = uint64(amountObj.Value())
}

func toKubeContainerResources(statusResources *runtimeapi.ContainerResources) *kubecontainer.ContainerResources {
	var cStatusResources *kubecontainer.ContainerResources
	runtimeStatusResources := statusResources.GetLinux()
	if runtimeStatusResources != nil {
		var cpuLimit, memLimit, cpuRequest *resource.Quantity
		if runtimeStatusResources.CpuPeriod > 0 {
			milliCPU := cm.QuotaToMilliCPU(runtimeStatusResources.CpuQuota, runtimeStatusResources.CpuPeriod)
			if milliCPU > 0 {
				cpuLimit = resource.NewMilliQuantity(milliCPU, resource.DecimalSI)
			}
		}
		if runtimeStatusResources.CpuShares > 0 {
			milliCPU := cm.SharesToMilliCPU(runtimeStatusResources.CpuShares)
			if milliCPU > 0 {
				cpuRequest = resource.NewMilliQuantity(milliCPU, resource.DecimalSI)
			}
		}
		if runtimeStatusResources.MemoryLimitInBytes > 0 {
			memLimit = resource.NewQuantity(runtimeStatusResources.MemoryLimitInBytes, resource.BinarySI)
		}
		if cpuLimit != nil || memLimit != nil || cpuRequest != nil {
			cStatusResources = &kubecontainer.ContainerResources{
				CPULimit:    cpuLimit,
				CPURequest:  cpuRequest,
				MemoryLimit: memLimit,
			}
		}
	}
	return cStatusResources
}

// Note: this function variable is being added here so it would be possible to mock
// the cgroup version for unit tests by assigning a new mocked function into it. Without it,
// the cgroup version would solely depend on the environment running the test.
var isCgroup2UnifiedMode = libcontainercgroups.IsCgroup2UnifiedMode

// isMemoryQoSEnforced reports whether MemoryQoS is enabled on cgroup v2.
func (m *kubeGenericRuntimeManager) isMemoryQoSEnforced() bool {
	return utilfeature.DefaultFeatureGate.Enabled(kubefeatures.MemoryQoS) && isCgroup2UnifiedMode()
}

// applyPodLevelMemoryHigh sets pod-level memory.high; kernel enforces hierarchically.
func (m *kubeGenericRuntimeManager) applyPodLevelMemoryHigh(pod *v1.Pod, rc *cm.ResourceConfig) {
	if m.memoryThrottlingFactor != nil {
		cm.ApplyPodLevelMemoryHigh(pod, rc, *m.memoryThrottlingFactor)
	}
	// An unlimited pod memory limit doesn't throttle either.
	if rc.Memory != nil && *rc.Memory < 0 {
		if rc.Unified == nil {
			rc.Unified = map[string]string{}
		}
		rc.Unified[cm.Cgroup2MemoryHigh] = "max"
	}
}

// initSwapControllerAvailabilityCheck returns a function that checks swap controller availability
// with lazy initialization using sync.OnceValue
func initSwapControllerAvailabilityCheck(ctx context.Context) func() bool {
	return sync.OnceValue(func() bool {
		return cm.CheckSwapControllerAvailability(ctx, isCgroup2UnifiedMode())
	})
}

type swapConfigurationHelper struct {
	machineInfo                cadvisorv1.MachineInfo
	getSwapControllerAvailable func() bool
}

func newSwapConfigurationHelper(machineInfo cadvisorv1.MachineInfo, getSwapControllerAvailable func() bool) *swapConfigurationHelper {
	return &swapConfigurationHelper{
		machineInfo:                machineInfo,
		getSwapControllerAvailable: getSwapControllerAvailable,
	}
}

func (m swapConfigurationHelper) ConfigureLimitedSwap(ctx context.Context, lcr *runtimeapi.LinuxContainerResources, container *v1.Container) {
	logger := klog.FromContext(ctx)
	containerMemoryRequest := container.Resources.Requests.Memory()
	if containerMemoryRequest.IsZero() {
		// Reached only when GetContainerSwapBehavior approved an unbounded container
		// in a swap-eligible pod with pod-level resources set; the
		// parent pod cgroup's memory.swap.max caps its swap usage.
		m.configureSwap(ctx, lcr, cm.Cgroup2MaxSwapLimit)
		return
	}

	swapLimit, err := cm.CalcSwapForBurstablePods(containerMemoryRequest.Value(), int64(m.machineInfo.MemoryCapacity), int64(m.machineInfo.SwapCapacity))
	if err != nil {
		logger.Error(err, "Cannot calculate swap allocation amount; disallowing swap")
		m.ConfigureNoSwap(ctx, lcr)
		return
	}

	m.configureSwap(ctx, lcr, strconv.FormatInt(swapLimit, 10))
}

func (m swapConfigurationHelper) ConfigureNoSwap(ctx context.Context, lcr *runtimeapi.LinuxContainerResources) {
	if !isCgroup2UnifiedMode() {
		if m.getSwapControllerAvailable() {
			// memorySwapLimit = total permitted memory+swap; if equal to memory limit, => 0 swap above memory limit
			// Some swapping is still possible.
			// Note that if memory limit is 0, memory swap limit is ignored.
			lcr.MemorySwapLimitInBytes = lcr.MemoryLimitInBytes
		}
		return
	}

	m.configureSwap(ctx, lcr, "0")
}

func (m swapConfigurationHelper) configureSwap(ctx context.Context, lcr *runtimeapi.LinuxContainerResources, swapMemory string) {
	logger := klog.FromContext(ctx)
	if !isCgroup2UnifiedMode() {
		logger.Error(fmt.Errorf("swap configuration is not supported with cgroup v1"), "Swap configuration under cgroup v1 is unexpected")
		return
	}

	if lcr.Unified == nil {
		lcr.Unified = map[string]string{}
	}

	lcr.Unified[cm.Cgroup2MaxSwapFilename] = swapMemory
}

func toKubeContainerUser(statusUser *runtimeapi.ContainerUser) *kubecontainer.ContainerUser {
	if statusUser == nil {
		return nil
	}

	user := &kubecontainer.ContainerUser{}
	if statusUser.GetLinux() != nil {
		user.Linux = &kubecontainer.LinuxContainerUser{
			UID:                statusUser.GetLinux().GetUid(),
			GID:                statusUser.GetLinux().GetGid(),
			SupplementalGroups: statusUser.GetLinux().GetSupplementalGroups(),
		}
	}

	return user
}
