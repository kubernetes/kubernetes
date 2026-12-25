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

package cm

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"sync"
	"time"

	libcontainercgroups "github.com/opencontainers/cgroups"
	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	"k8s.io/apimachinery/pkg/types"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/component-base/logs/logreduction"
	resourcehelper "k8s.io/component-helpers/resource"
	"k8s.io/klog/v2"
	v1helper "k8s.io/kubernetes/pkg/apis/core/v1/helper"
	v1qos "k8s.io/kubernetes/pkg/apis/core/v1/helper/qos"
	kubefeatures "k8s.io/kubernetes/pkg/features"
	kubeletconfig "k8s.io/kubernetes/pkg/kubelet/apis/config"
	"k8s.io/kubernetes/pkg/kubelet/cm/util"
	kubetypes "k8s.io/kubernetes/pkg/kubelet/types"
)

// CheckSwapControllerAvailability reports whether the swap cgroup controller is available on the host.
func CheckSwapControllerAvailability(ctx context.Context, isCgroup2 bool) bool {
	return checkSwapControllerAvailability(ctx, isCgroup2, util.CgroupRoot, "/proc/self/cgroup")
}

func checkSwapControllerAvailability(ctx context.Context, isCgroup2 bool, cgroupRoot, procCgroupPath string) bool {
	// See https://github.com/containerd/containerd/pull/7838/
	logger := klog.FromContext(ctx)
	p := filepath.Join(cgroupRoot, "memory", "memory.memsw.limit_in_bytes")
	if isCgroup2 {
		// memory.swap.max does not exist in the cgroup root, so check /sys/fs/cgroup/<SELF>/memory.swap.max.
		cgroupsMap, err := libcontainercgroups.ParseCgroupFile(procCgroupPath)
		if err != nil {
			logger.V(5).Info("Failed to detect the availability of the swap controller, assuming not available", "err", fmt.Errorf("failed to parse %s: %w", procCgroupPath, err))
			return false
		}
		p = filepath.Join(cgroupRoot, cgroupsMap[""], Cgroup2MaxSwapFilename)
	}
	if _, err := os.Stat(p); err != nil {
		if !errors.Is(err, os.ErrNotExist) {
			logger.V(5).Info("Failed to detect the availability of the swap controller, assuming not available", "err", err)
		}
		return false
	}
	return true
}

// CalcSwapForBurstablePods calculates the proportional swap limit per KEP-2400:
// (memoryRequest / nodeTotalMemory) * totalPodsSwapAvailable.
func CalcSwapForBurstablePods(memoryRequest, nodeTotalMemory, totalPodsSwapAvailable int64) (int64, error) {
	if nodeTotalMemory <= 0 {
		return 0, fmt.Errorf("total node memory is 0")
	}
	if memoryRequest > nodeTotalMemory {
		return 0, fmt.Errorf("memory request %d is larger than total node memory %d", memoryRequest, nodeTotalMemory)
	}

	memoryProportion := float64(memoryRequest) / float64(nodeTotalMemory)
	swapAllocation := memoryProportion * float64(totalPodsSwapAvailable)
	return int64(swapAllocation), nil
}

// ApplyPodLevelSwapConfig sets memory.swap.max on the pod cgroup when PodLevelResources
// is enabled and pod-level resources are set on cgroup v2 with the swap controller available.
// This is only invoked from EnsureExists when creating a new pod cgroup; existing pod cgroups
// do not have memory.swap.max recomputed.
// Container-only pods leave pod cgroup memory.swap.max untouched ("max") per KEP-2400.
// Skipping when the swap controller is absent avoids libcontainer Unified write failures on swapless kernels.
func ApplyPodLevelSwapConfig(logger klog.Logger, pod *v1.Pod, rc *ResourceConfig, memorySwapBehavior kubetypes.SwapBehavior, nodeTotalMemory, totalPodsSwapAvailable int64, isCgroup2, swapControllerAvailable bool) {
	if rc == nil || pod == nil || !isCgroup2 || !swapControllerAvailable ||
		!utilfeature.DefaultFeatureGate.Enabled(kubefeatures.PodLevelResources) ||
		!resourcehelper.IsPodLevelResourcesSet(pod) {
		return
	}

	swapValue := "0"
	if memorySwapBehavior == kubetypes.LimitedSwap {
		if eligible, podMemoryRequest := IsPodEligibleForSwap(pod); eligible {
			swapLimit, err := CalcSwapForBurstablePods(podMemoryRequest, nodeTotalMemory, totalPodsSwapAvailable)
			if err != nil {
				logger.Error(err, "Cannot calculate pod swap allocation amount; disallowing swap", "pod", klog.KObj(pod))
			} else {
				swapValue = strconv.FormatInt(swapLimit, 10)
			}
		}
	}

	if rc.Unified == nil {
		rc.Unified = map[string]string{}
	}
	rc.Unified[Cgroup2MaxSwapFilename] = swapValue
}

// ApplyPodLevelMemoryHigh sets memory.high on the pod cgroup using the KEP-2570 formula.
// Applies when PodLevelResources is enabled and the pod has memory limits declared
// (either pod-level or all containers). Skips Guaranteed-like pods where request == limit.
func ApplyPodLevelMemoryHigh(pod *v1.Pod, rc *ResourceConfig, throttlingFactor float64) {
	podLevelResourcesEnabled := utilfeature.DefaultFeatureGate.Enabled(kubefeatures.PodLevelResources)
	if !podLevelResourcesEnabled || !resourcehelper.IsPodLevelResourcesSet(pod) {
		return
	}
	opts := resourcehelper.PodResourcesOptions{
		UseExtraNodeAllocatableResources: utilfeature.DefaultFeatureGate.Enabled(kubefeatures.DRANodeAllocatableResources),
	}
	reqs := resourcehelper.PodRequests(pod, opts)
	limits := resourcehelper.PodLimits(pod, opts)
	memoryRequest := int64(0)
	memoryLimit := int64(0)
	if req, found := reqs[v1.ResourceMemory]; found {
		memoryRequest = req.Value()
	}
	if lim, found := limits[v1.ResourceMemory]; found {
		memoryLimit = lim.Value()
	}
	if val := memoryHighForPod(memoryRequest, memoryLimit, throttlingFactor); val != "" {
		if rc.Unified == nil {
			rc.Unified = map[string]string{}
		}
		rc.Unified[Cgroup2MemoryHigh] = val
	}
}

func memoryHighForPod(memoryRequest, memoryLimit int64, throttlingFactor float64) string {
	if (memoryRequest == memoryLimit && memoryRequest != 0) || memoryLimit == 0 {
		return ""
	}
	pageSize := int64(os.Getpagesize())
	memoryHigh := int64(math.Floor(
		float64(memoryRequest)+
			(float64(memoryLimit)-float64(memoryRequest))*throttlingFactor)/float64(pageSize)) * pageSize
	if memoryHigh > 0 && memoryHigh > memoryRequest {
		return strconv.FormatInt(memoryHigh, 10)
	}
	return ""
}

const (
	// These limits are defined in the kernel:
	// https://github.com/torvalds/linux/blob/0bddd227f3dc55975e2b8dfa7fc6f959b062a2c7/kernel/sched/sched.h#L427-L428
	MinShares = 2
	MaxShares = 262144

	SharesPerCPU  = 1024
	MilliCPUToCPU = 1000

	// 100000 microseconds is equivalent to 100ms
	QuotaPeriod = 100000
	// 1000 microseconds is equivalent to 1ms
	// defined here:
	// https://github.com/torvalds/linux/blob/cac03ac368fabff0122853de2422d4e17a32de08/kernel/sched/core.c#L10546
	MinQuotaPeriod = 1000

	// From the inverse of the conversion in MilliCPUToQuota:
	// MinQuotaPeriod * MilliCPUToCPU / QuotaPeriod
	MinMilliCPULimit = 10
)

// MilliCPUToQuota converts a CPU limit in millicores and a CFS period in
// microseconds to a CFS quota in microseconds.
// A negative milliCPU, or one whose quota does not fit, converts to -1, no quota.
func MilliCPUToQuota(milliCPU int64, period int64) int64 {
	// CFS quota is measured in two values:
	//  - cfs_period_us=100ms (the amount of time to measure usage across given by period)
	//  - cfs_quota=20ms (the amount of cpu time allowed to be used across a period)
	// so in the above example, you are limited to 20% of a single CPU
	// for multi-cpu environments, you just scale equivalent amounts
	// see https://www.kernel.org/doc/Documentation/scheduler/sched-bwc.txt for details

	if milliCPU == 0 {
		return 0
	}
	if milliCPU < 0 {
		// A negative cannot be a real limit. Treat it as unlimited; the multiply would wrap.
		logCPUConversionAnomaly("negative milliCPU treated as unlimited", milliCPU, period)
		return -1
	}

	if !utilfeature.DefaultFeatureGate.Enabled(kubefeatures.CPUCFSQuotaPeriod) {
		period = QuotaPeriod
	}
	if period <= 0 {
		// Validation keeps CPUCFSQuotaPeriod positive. Log an error and guard the divide anyway.
		klog.Background().Error(nil, "MilliCPUToQuota got a non-positive CFS period", "period", period, "milliCPU", milliCPU)
		return MinQuotaPeriod
	}

	// A limit whose quota overflows int64 is effectively unlimited. Use -1, the CFS
	// "no quota" value the backends read back, since the kernel rejects MaxInt64.
	if milliCPU > math.MaxInt64/period {
		logCPUConversionAnomaly("milliCPU overflows int64, treated as unlimited", milliCPU, period)
		return -1
	}

	// we then convert your milliCPU to a value normalized over a period
	quota := (milliCPU * period) / MilliCPUToCPU

	// Stay a period below MaxInt64/1e6: the systemd driver rescales the quota to one
	// second and back, rounding up (opencontainers/cgroups#73), and that must not wrap.
	if quota > math.MaxInt64/1000000-period {
		logCPUConversionAnomaly("quota overflows the systemd rescale, treated as unlimited", milliCPU, period)
		return -1
	}

	// quota needs to be a minimum of 1ms.
	if quota < MinQuotaPeriod {
		quota = MinQuotaPeriod
	}
	return quota
}

// cpuConversionLog rate-limits logCPUConversionAnomaly.
var cpuConversionLog = logreduction.NewLogReduction(time.Minute)

// logCPUConversionAnomaly logs at most once a minute; the conversions run in reconcile loops.
func logCPUConversionAnomaly(reason string, milliCPU, period int64) {
	// One key for every reason, so they share that window.
	if cpuConversionLog.ShouldMessageBePrinted("overflow", "cpuConversion") {
		klog.Background().Error(nil, "MilliCPUToQuota anomaly", "reason", reason, "milliCPU", milliCPU, "period", period)
	}
}

// MilliCPUToShares converts the milliCPU to CFS shares.
func MilliCPUToShares(milliCPU int64) uint64 {
	if milliCPU <= 0 {
		// Docker maps zero milliCPU to unset, which the kernel reads as 1024 shares; return 2
		// to really match the default for zero. A negative floors here too, so nothing wraps.
		return MinShares
	}
	// An oversized value would wrap the multiply below into MinShares. It belongs at the ceiling.
	if milliCPU > math.MaxInt64/SharesPerCPU {
		return MaxShares
	}
	// Conceptually (milliCPU / milliCPUToCPU) * sharesPerCPU, but factored to improve rounding.
	shares := (milliCPU * SharesPerCPU) / MilliCPUToCPU
	if shares < MinShares {
		return MinShares
	}
	if shares > MaxShares {
		return MaxShares
	}
	return uint64(shares)
}

// HugePageLimits converts the API representation to a map
// from huge page size (in bytes) to huge page limit (in bytes).
func HugePageLimits(resourceList v1.ResourceList) map[int64]int64 {
	hugePageLimits := map[int64]int64{}
	for k, v := range resourceList {
		if v1helper.IsHugePageResourceName(k) {
			pageSize, _ := v1helper.HugePageSizeFromResourceName(k)
			if value, exists := hugePageLimits[pageSize.Value()]; exists {
				hugePageLimits[pageSize.Value()] = value + v.Value()
			} else {
				hugePageLimits[pageSize.Value()] = v.Value()
			}
		}
	}
	return hugePageLimits
}

// ResourceConfigForPod takes the input pod and outputs the cgroup resource config.
func ResourceConfigForPod(allocatedPod *v1.Pod, enforceCPULimits bool, cpuPeriod uint64, enforceMemoryQoS bool, memoryReservationPolicy kubeletconfig.MemoryReservationPolicy) *ResourceConfig {
	podLevelResourcesEnabled := utilfeature.DefaultFeatureGate.Enabled(kubefeatures.PodLevelResources)
	draNodeAllocatableEnabled := utilfeature.DefaultFeatureGate.Enabled(kubefeatures.DRANodeAllocatableResources)
	// sum requests and limits.
	reqs := resourcehelper.PodRequests(allocatedPod, resourcehelper.PodResourcesOptions{
		// SkipPodLevelResources is set to false when PodLevelResources feature is enabled.
		SkipPodLevelResources:            !podLevelResourcesEnabled,
		UseStatusResources:               false,
		UseExtraNodeAllocatableResources: draNodeAllocatableEnabled,
	})
	// PodLimits() omits a cpu or memory limit that is not declared by every container (or
	// at the pod level), so presence in the map below doubles as the "limits declared"
	// signal.
	limits := resourcehelper.PodLimits(allocatedPod, resourcehelper.PodResourcesOptions{
		// SkipPodLevelResources is set to false when PodLevelResources feature is enabled.
		SkipPodLevelResources:            !podLevelResourcesEnabled,
		UseExtraNodeAllocatableResources: draNodeAllocatableEnabled,
	})

	// map hugepage pagesize (bytes) to limits (bytes)
	hugePageLimits := HugePageLimits(reqs)

	cpuRequests := int64(0)
	cpuLimits := int64(0)
	memoryLimits := int64(0)
	if request, found := reqs[v1.ResourceCPU]; found {
		cpuRequests = request.MilliValue()
	}
	if limit, found := limits[v1.ResourceCPU]; found {
		cpuLimits = limit.MilliValue()
	}
	if limit, found := limits[v1.ResourceMemory]; found {
		memoryLimits = limit.Value()
	}

	// convert to CFS values
	cpuShares := MilliCPUToShares(cpuRequests)
	cpuQuota := MilliCPUToQuota(cpuLimits, int64(cpuPeriod))

	// quota is not capped when cfs quota is disabled
	if !enforceCPULimits {
		cpuQuota = int64(-1)
	}

	// determine the qos class
	qosClass := v1qos.GetPodQOS(allocatedPod)

	// build the result
	result := &ResourceConfig{}
	if qosClass == v1.PodQOSGuaranteed {
		result.CPUShares = &cpuShares
		result.CPUQuota = &cpuQuota
		result.CPUPeriod = &cpuPeriod
		result.Memory = &memoryLimits
	} else if qosClass == v1.PodQOSBurstable {
		result.CPUShares = &cpuShares
		if cpuLimits != 0 {
			result.CPUQuota = &cpuQuota
			result.CPUPeriod = &cpuPeriod
		}
		if memoryLimits != 0 {
			result.Memory = &memoryLimits
		}
	} else {
		shares := uint64(MinShares)
		result.CPUShares = &shares
	}
	result.HugePageLimit = hugePageLimits

	if enforceMemoryQoS && memoryReservationPolicy.EnforcesMemoryProtection() {
		memoryRequest := int64(0)
		if request, found := reqs[v1.ResourceMemory]; found {
			memoryRequest = request.Value()
		}
		// RuntimeClass overhead or DRA allocations can make requests positive even for BestEffort pods.
		// Preserve the existing TieredReservation behavior for compatibility.
		if memoryRequest > 0 && (qosClass != v1.PodQOSBestEffort ||
			memoryReservationPolicy == kubeletconfig.TieredReservationMemoryReservationPolicy) {
			// TieredReservation uses memory.min for Guaranteed pods and memory.low for Burstable pods.
			cgroupKey := Cgroup2MemoryLow
			switch memoryReservationPolicy {
			case kubeletconfig.HardMemoryReservationPolicy:
				cgroupKey = Cgroup2MemoryMin
			case kubeletconfig.TieredReservationMemoryReservationPolicy:
				if qosClass == v1.PodQOSGuaranteed {
					cgroupKey = Cgroup2MemoryMin
				}
			}
			result.Unified = map[string]string{
				cgroupKey: strconv.FormatInt(memoryRequest, 10),
			}
		}
	}

	// KEP-5359: an explicit pod-level swap limit is a pod cgroup ceiling
	// (memory.swap.max). Containers without their own limits.swap inherit it
	// (see effectiveSwapLimit in kuberuntime). Without a pod-level limit the pod
	// cgroup gets the node mode's value, if any (see applyPodLevelSwapConfig).
	if podLevelResourcesEnabled && utilfeature.DefaultFeatureGate.Enabled(kubefeatures.WorkloadControlledSwap) {
		if swapLimit, ok := PodSwapLimit(allocatedPod); ok {
			SetSwapLimit(result, &swapLimit)
		}
	}

	return result
}

// isSwapControllerAvailable caches the host check for code that has no
// container manager to ask (see cgroupCommon.toResources).
var isSwapControllerAvailable = sync.OnceValue(func() bool {
	return CheckSwapControllerAvailability(context.Background(), libcontainercgroups.IsCgroup2UnifiedMode())
})

// getCgroupSubsystemsV1 returns information about the mounted cgroup v1 subsystems
func getCgroupSubsystemsV1() (*CgroupSubsystems, error) {
	// get all cgroup mounts.
	allCgroups, err := libcontainercgroups.GetCgroupMounts(true)
	if err != nil {
		return &CgroupSubsystems{}, err
	}
	if len(allCgroups) == 0 {
		return &CgroupSubsystems{}, fmt.Errorf("failed to find cgroup mounts")
	}
	mountPoints := make(map[string]string, len(allCgroups))
	for _, mount := range allCgroups {
		// BEFORE kubelet used a random mount point per cgroups subsystem;
		// NOW    more deterministic: kubelet use mount point with shortest path;
		// FUTURE is bright with clear expectation determined in doc.
		// ref. issue: https://github.com/kubernetes/kubernetes/issues/95488

		for _, subsystem := range mount.Subsystems {
			previous := mountPoints[subsystem]
			if previous == "" || len(mount.Mountpoint) < len(previous) {
				mountPoints[subsystem] = mount.Mountpoint
			}
		}
	}
	return &CgroupSubsystems{
		Mounts:      allCgroups,
		MountPoints: mountPoints,
	}, nil
}

// getCgroupSubsystemsV2 returns information about the enabled cgroup v2 subsystems
func getCgroupSubsystemsV2() (*CgroupSubsystems, error) {
	controllers, err := libcontainercgroups.GetAllSubsystems()
	if err != nil {
		return nil, err
	}

	mounts := []libcontainercgroups.Mount{}
	mountPoints := make(map[string]string, len(controllers))
	for _, controller := range controllers {
		mountPoints[controller] = util.CgroupRoot
		m := libcontainercgroups.Mount{
			Mountpoint: util.CgroupRoot,
			Root:       util.CgroupRoot,
			Subsystems: []string{controller},
		}
		mounts = append(mounts, m)
	}

	return &CgroupSubsystems{
		Mounts:      mounts,
		MountPoints: mountPoints,
	}, nil
}

// GetCgroupSubsystems returns information about the mounted cgroup subsystems
func GetCgroupSubsystems() (*CgroupSubsystems, error) {
	if libcontainercgroups.IsCgroup2UnifiedMode() {
		return getCgroupSubsystemsV2()
	}

	return getCgroupSubsystemsV1()
}

// getCgroupProcs takes a cgroup directory name as an argument
// reads through the cgroup's procs file and returns a list of tgid's.
// It returns an empty list if a procs file doesn't exists
func getCgroupProcs(dir string) ([]int, error) {
	procsFile := filepath.Join(dir, "cgroup.procs")
	f, err := os.Open(procsFile)
	if err != nil {
		if os.IsNotExist(err) {
			// The procsFile does not exist, So no pids attached to this directory
			return []int{}, nil
		}
		return nil, err
	}
	defer f.Close()

	s := bufio.NewScanner(f)
	out := []int{}
	for s.Scan() {
		if t := s.Text(); t != "" {
			pid, err := strconv.Atoi(t)
			if err != nil {
				return nil, fmt.Errorf("unexpected line in %v; could not convert to pid: %v", procsFile, err)
			}
			out = append(out, pid)
		}
	}
	return out, nil
}

// GetPodCgroupNameSuffix returns the last element of the pod CgroupName identifier
func GetPodCgroupNameSuffix(podUID types.UID) string {
	return podCgroupNamePrefix + string(podUID)
}

// NodeAllocatableRoot returns the literal cgroup path for the node allocatable cgroup
func NodeAllocatableRoot(cgroupRoot string, cgroupsPerQOS bool, cgroupDriver string) string {
	nodeAllocatableRoot := ParseCgroupfsToCgroupName(cgroupRoot)
	if cgroupsPerQOS {
		nodeAllocatableRoot = NewCgroupName(nodeAllocatableRoot, defaultNodeAllocatableCgroupName)
	}
	if cgroupDriver == "systemd" {
		return nodeAllocatableRoot.ToSystemd()
	}
	return nodeAllocatableRoot.ToCgroupfs()
}

// GetKubeletContainer returns the cgroup the kubelet will use
func GetKubeletContainer(logger klog.Logger, kubeletCgroups string) (string, error) {
	if kubeletCgroups == "" {
		cont, err := getContainer(logger, os.Getpid())
		if err != nil {
			return "", err
		}
		return cont, nil
	}
	return kubeletCgroups, nil
}

func CPURequestsFromConfig(podConfig *ResourceConfig) *resource.Quantity {
	var cpuRequest *resource.Quantity
	if podConfig != nil && *podConfig.CPUShares > 0 {
		milliCPU := SharesToMilliCPU(int64(*podConfig.CPUShares))
		if milliCPU > 0 {
			cpuRequest = resource.NewMilliQuantity(milliCPU, resource.DecimalSI)
		}
	}

	return cpuRequest
}

// CPUSharesEqualAfterV2RoundTrip reports whether readbackShares equals the result of
// round-tripping allocatedShares through the cgroup v2 conversion path
// (cpu.shares -> cpu.weight -> cpu.shares).
//
// On cgroup v2, cpu.weight has coarse granularity, so writing shares and reading
// them back can be lossy. Callers can use this to treat the lossy readback as
// equivalent to the originally allocated shares.
func CPUSharesEqualAfterV2RoundTrip(allocatedShares, readbackShares uint64) bool {
	return cpuWeightToCPUShares(getCPUWeight(&allocatedShares)) == readbackShares
}

func CPULimitsFromConfig(podConfig *ResourceConfig) *resource.Quantity {
	var cpuLimit *resource.Quantity

	if podConfig != nil && *podConfig.CPUPeriod > 0 {
		milliCPU := QuotaToMilliCPU(*podConfig.CPUQuota, int64(*podConfig.CPUPeriod))
		if milliCPU > 0 {
			cpuLimit = resource.NewMilliQuantity(milliCPU, resource.DecimalSI)
		}
	}

	return cpuLimit
}

func MemoryLimitsFromConfig(podConfig *ResourceConfig) *resource.Quantity {
	var memLimit *resource.Quantity

	if podConfig != nil && *podConfig.Memory > int64(0) {
		memLimit = resource.NewQuantity(*podConfig.Memory, resource.BinarySI)
	}
	return memLimit
}

// SharesToMilliCPU converts CpuShares (cpu.shares) to milli-CPU value
func SharesToMilliCPU(shares int64) int64 {
	milliCPU := int64(0)
	if shares >= int64(MinShares) {
		milliCPU = int64(math.Ceil(float64(shares*MilliCPUToCPU) / float64(SharesPerCPU)))
	}
	return milliCPU
}

// QuotaToMilliCPU converts cpu.cfs_quota_us and cpu.cfs_period_us to milli-CPU value
func QuotaToMilliCPU(quota int64, period int64) int64 {
	if quota == -1 {
		return int64(0)
	}
	return (quota * MilliCPUToCPU) / period
}
