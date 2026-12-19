//go:build windows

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

	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	runtimeapi "k8s.io/cri-api/pkg/apis/runtime/v1"
	"k8s.io/klog/v2"
	kubefeatures "k8s.io/kubernetes/pkg/features"
	"k8s.io/kubernetes/pkg/kubelet/cm"
	kubecontainer "k8s.io/kubernetes/pkg/kubelet/container"
	kubeletevents "k8s.io/kubernetes/pkg/kubelet/events"
	"k8s.io/kubernetes/pkg/kubelet/types"
	"k8s.io/kubernetes/pkg/kubelet/util/format"
	"k8s.io/kubernetes/pkg/kubelet/winstats"
	"k8s.io/kubernetes/pkg/securitycontext"
)

// applyPlatformSpecificContainerConfig applies platform specific configurations to runtimeapi.ContainerConfig.
func (m *kubeGenericRuntimeManager) applyPlatformSpecificContainerConfig(ctx context.Context, config *runtimeapi.ContainerConfig, container *v1.Container, pod *v1.Pod, uid *int64, username string, _ *kubecontainer.ContainerID) error {
	windowsConfig, err := m.generateWindowsContainerConfig(ctx, container, pod, uid, username)
	if err != nil {
		return err
	}
	config.Windows = windowsConfig

	return nil
}

// generateContainerResources generates platform specific (windows) container resources config for runtime
func (m *kubeGenericRuntimeManager) generateContainerResources(ctx context.Context, pod *v1.Pod, container *v1.Container) *runtimeapi.ContainerResources {
	return &runtimeapi.ContainerResources{
		Windows: m.generateWindowsContainerResources(ctx, pod, container),
	}
}

// generateUpdatePodSandboxResourcesRequest generates platform specific podsandox resources config for runtime
func (m *kubeGenericRuntimeManager) generateUpdatePodSandboxResourcesRequest(sandboxID string, pod *v1.Pod, podResources *cm.ResourceConfig) *runtimeapi.UpdatePodSandboxResourcesRequest {
	return nil
}

// resizePodInPlacePlatform applies a resize without Linux cgroup accounting on Windows.
func (m *kubeGenericRuntimeManager) resizePodInPlacePlatform(ctx context.Context, pod *v1.Pod, podStatus *kubecontainer.PodStatus, podContainerChanges podActions) (bool, error) {
	if len(podContainerChanges.ContainersToUpdate[v1.ResourceCPU]) == 0 &&
		len(podContainerChanges.ContainersToUpdate[v1.ResourceMemory]) == 0 &&
		len(podContainerChanges.PodCgroupResourcesToUpdate) == 0 {
		return true, nil
	}

	decreasingContainerLimits := map[string]int64{}
	for _, cUpdate := range podContainerChanges.ContainersToUpdate[v1.ResourceMemory] {
		if cUpdate.desiredContainerResources.memoryLimit == 0 &&
			cUpdate.currentContainerResources != nil &&
			cUpdate.currentContainerResources.memoryLimit > 0 {
			// containerd WithWindowsResources ignores MemoryLimitInBytes == 0 and keeps the old limit.
			return true, fmt.Errorf("cannot remove memory limit of container %q on Windows", cUpdate.container.Name)
		}
		if cUpdate.desiredContainerResources.memoryLimit > 0 &&
			(cUpdate.currentContainerResources == nil ||
				cUpdate.currentContainerResources.memoryLimit == 0 ||
				cUpdate.desiredContainerResources.memoryLimit < cUpdate.currentContainerResources.memoryLimit) {
			decreasingContainerLimits[cUpdate.container.Name] = cUpdate.desiredContainerResources.memoryLimit + extraNodeAllocatableMemoryLimit(pod, cUpdate.container)
		}
	}

	if len(decreasingContainerLimits) > 0 {
		usage, err := m.runtimeHelper.PodCPUAndMemoryStats(ctx, pod, podStatus)
		if err != nil {
			return true, fmt.Errorf("unable to read memory usage for pod %q: %w", format.Pod(pod), err)
		}
		for _, cUpdate := range podContainerChanges.ContainersToUpdate[v1.ResourceMemory] {
			desiredLimit, decreasing := decreasingContainerLimits[cUpdate.container.Name]
			if !decreasing {
				continue
			}
			var currentUsage uint64
			found := false
			if usage != nil {
				for _, cStats := range usage.Containers {
					if cStats.Name == cUpdate.container.Name && cStats.Memory != nil && cStats.Memory.UsageBytes != nil {
						currentUsage = *cStats.Memory.UsageBytes
						found = true
						break
					}
				}
			}
			if !found || currentUsage == 0 {
				return true, fmt.Errorf("missing or zero container %q memory usage", cUpdate.container.Name)
			}
			if currentUsage >= uint64(desiredLimit) {
				return true, fmt.Errorf("cannot decrease memory limit of container %q to %d: current usage is %d", cUpdate.container.Name, desiredLimit, currentUsage)
			}
		}
	}

	defer m.runtimeHelper.RequestPodReinspect(pod.UID)

	if err := m.updateWindowsPodContainerResources(ctx, pod, v1.ResourceMemory, podContainerChanges.ContainersToUpdate[v1.ResourceMemory]); err != nil {
		return true, err
	}
	if err := m.updateWindowsPodContainerResources(ctx, pod, v1.ResourceCPU, podContainerChanges.ContainersToUpdate[v1.ResourceCPU]); err != nil {
		return true, err
	}

	logger := klog.FromContext(ctx)
	if err := m.actuatedState.SetPodLevelResources(logger, pod.UID, cm.EffectivePodResources(pod)); err != nil {
		logger.Error(err, "SetPodLevelResources failed", "pod", klog.KObj(pod))
		return true, err
	}
	return true, nil
}

func (m *kubeGenericRuntimeManager) updateWindowsPodContainerResources(ctx context.Context, pod *v1.Pod, resourceName v1.ResourceName, containersToUpdate []containerToUpdateInfo) error {
	logger := klog.FromContext(ctx)
	for _, cInfo := range containersToUpdate {
		current := cInfo.currentContainerResources
		if current == nil {
			current = &resourceRequirements{}
			cInfo.currentContainerResources = current
		}
		var limitChanged bool
		var prevMemLimit int64
		switch resourceName {
		case v1.ResourceMemory:
			prevMemLimit = current.memoryLimit
			limitChanged = cInfo.desiredContainerResources.memoryLimit != current.memoryLimit
		case v1.ResourceCPU:
			limitChanged = cInfo.desiredContainerResources.cpuLimit != current.cpuLimit
		}
		if !limitChanged {
			// Windows CRI resources only encode CPU and memory limits, so requests-only
			// resizes update actuated state without sending a no-op HCS Modify call.
			container := cInfo.container.DeepCopy()
			switch resourceName {
			case v1.ResourceMemory:
				container.Resources.Limits = v1.ResourceList{
					v1.ResourceCPU:    *resource.NewMilliQuantity(current.cpuLimit, resource.DecimalSI),
					v1.ResourceMemory: *resource.NewQuantity(cInfo.desiredContainerResources.memoryLimit, resource.BinarySI),
				}
				container.Resources.Requests = v1.ResourceList{
					v1.ResourceCPU:    *resource.NewMilliQuantity(current.cpuRequest, resource.DecimalSI),
					v1.ResourceMemory: *resource.NewQuantity(cInfo.desiredContainerResources.memoryRequest, resource.BinarySI),
				}
			case v1.ResourceCPU:
				container.Resources.Limits = v1.ResourceList{
					v1.ResourceCPU:    *resource.NewMilliQuantity(cInfo.desiredContainerResources.cpuLimit, resource.DecimalSI),
					v1.ResourceMemory: *resource.NewQuantity(current.memoryLimit, resource.BinarySI),
				}
				container.Resources.Requests = v1.ResourceList{
					v1.ResourceCPU:    *resource.NewMilliQuantity(cInfo.desiredContainerResources.cpuRequest, resource.DecimalSI),
					v1.ResourceMemory: *resource.NewQuantity(current.memoryRequest, resource.BinarySI),
				}
			}
			if err := m.setActuatedContainerResources(logger, pod, container, cInfo.containerType); err != nil {
				return err
			}
			switch resourceName {
			case v1.ResourceMemory:
				current.memoryRequest = cInfo.desiredContainerResources.memoryRequest
			case v1.ResourceCPU:
				current.cpuRequest = cInfo.desiredContainerResources.cpuRequest
			}
			continue
		}

		if err := m.updatePodContainerResources(ctx, pod, resourceName, []containerToUpdateInfo{cInfo}); err != nil {
			return err
		}
		if resourceName == v1.ResourceMemory && m.recorder != nil {
			m.recordContainerEvent(ctx, pod, cInfo.container, cInfo.kubeContainerID.ID, v1.EventTypeNormal, kubeletevents.WindowsMemoryLimitApplied,
				"Updated Windows container %s memory limit from %d to %d bytes",
				cInfo.container.Name, prevMemLimit, cInfo.desiredContainerResources.memoryLimit)
		}
	}
	return nil
}

// generateWindowsContainerResources generates windows container resources config for runtime
func (m *kubeGenericRuntimeManager) generateWindowsContainerResources(ctx context.Context, pod *v1.Pod, container *v1.Container) *runtimeapi.WindowsContainerResources {
	wcr := m.calculateWindowsResources(ctx, container.Resources.Limits.Cpu(), container.Resources.Limits.Memory())

	return wcr
}

// calculateWindowsResources will create the windowsContainerResources type based on the provided CPU and memory resource requests, limits
func (m *kubeGenericRuntimeManager) calculateWindowsResources(ctx context.Context, cpuLimit, memoryLimit *resource.Quantity) *runtimeapi.WindowsContainerResources {
	resources := runtimeapi.WindowsContainerResources{}

	memLimit := memoryLimit.Value()

	if !cpuLimit.IsZero() {
		// Since Kubernetes doesn't have any notion of weight in the Pod/Container API, only limits/reserves, then applying CpuMaximum only
		// will better follow the intent of the user. At one point CpuWeights were set, but this prevented limits from having any effect.

		// There are 3 parts to how this works:
		// Part one - Windows kernel
		//   cpuMaximum is documented at https://docs.microsoft.com/en-us/virtualization/windowscontainers/manage-containers/resource-controls
		//   the range and how it relates to number of CPUs is at https://docs.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-jobobject_cpu_rate_control_information
		//   For process isolation, these are applied to the job object setting JOB_OBJECT_CPU_RATE_CONTROL_ENABLE, which can be set to either
		//   JOB_OBJECT_CPU_RATE_CONTROL_WEIGHT_BASED or JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP. This is why the settings are mutually exclusive.
		// Part two - Docker (doc: https://docs.docker.com/engine/api/v1.30)
		//   If both CpuWeight and CpuMaximum are passed to Docker, then it sets
		//   JOB_OBJECT_CPU_RATE_CONTROL_ENABLE = JOB_OBJECT_CPU_RATE_CONTROL_WEIGHT_BASED ignoring CpuMaximum.
		//   Option a: Set HostConfig.CpuPercent. The units are whole percent of the total CPU capacity of the system, meaning the resolution
		//      is different based on the number of cores.
		//   Option b: Set HostConfig.NanoCpus integer <int64> - CPU quota in units of 10e-9 CPUs. Moby scales this to the Windows job object
		//      resolution of 1-10000, so it's higher resolution than option a.
		//      src: https://github.com/moby/moby/blob/10866714412aea1bb587d1ad14b2ce1ba4cf4308/daemon/oci_windows.go#L426
		// Part three - CRI & ContainerD's implementation
		//   The kubelet sets these directly on CGroups in Linux, but needs to pass them across CRI on Windows.
		//   There is an existing cpu_maximum field, with a range of percent * 100, so 1-10000. This is different from Docker, but consistent with OCI
		//   https://github.com/kubernetes/kubernetes/blob/56d1c3b96d0a544130a82caad33dd57629b8a7f8/staging/src/k8s.io/cri-api/pkg/apis/runtime/v1/api.proto#L681-L682
		//   https://github.com/opencontainers/runtime-spec/blob/ad53dcdc39f1f7f7472b10aa0a45648fe4865496/config-windows.md#cpu
		//   If both CpuWeight and CpuMaximum are set - ContainerD catches this invalid case and returns an error instead.
		resources.CpuMaximum = calculateCPUMaximum(cpuLimit, int64(winstats.ProcessorCount()))
	}

	// The processor resource controls are mutually exclusive on
	// Windows Server Containers, the order of precedence is
	// CPUCount first, then CPUMaximum.
	if resources.CpuCount > 0 {
		if resources.CpuMaximum > 0 {
			resources.CpuMaximum = 0
			logger := klog.FromContext(ctx)
			logger.Info("Mutually exclusive options: CPUCount priority > CPUMaximum priority on Windows Server Containers. CPUMaximum should be ignored")
		}
	}

	if memLimit != 0 {
		resources.MemoryLimitInBytes = memLimit
	}

	return &resources
}

// generateWindowsContainerConfig generates windows container config for kubelet runtime v1.
// Refer https://github.com/kubernetes/community/blob/master/contributors/design-proposals/node/cri-windows.md.
func (m *kubeGenericRuntimeManager) generateWindowsContainerConfig(ctx context.Context, container *v1.Container, pod *v1.Pod, uid *int64, username string) (*runtimeapi.WindowsContainerConfig, error) {
	if utilfeature.DefaultFeatureGate.Enabled(kubefeatures.WorkloadControlledSwap) && m.recorder != nil {
		if cm.HasExplicitSwapLimit(pod, container) {
			m.recordContainerEvent(ctx, pod, container, "", v1.EventTypeWarning, kubeletevents.SwapLimitNotEnforced,
				"Container %s has a swap limit (resources.limits.swap on the container or the pod) but Windows nodes do not support swap limits",
				container.Name)
		}
	}

	wc := &runtimeapi.WindowsContainerConfig{
		Resources:       m.generateWindowsContainerResources(ctx, pod, container),
		SecurityContext: &runtimeapi.WindowsContainerSecurityContext{},
	}

	// setup security context
	effectiveSc := securitycontext.DetermineEffectiveSecurityContext(pod, container)

	if username != "" {
		wc.SecurityContext.RunAsUsername = username
	}
	if effectiveSc.WindowsOptions != nil &&
		effectiveSc.WindowsOptions.GMSACredentialSpec != nil {
		wc.SecurityContext.CredentialSpec = *effectiveSc.WindowsOptions.GMSACredentialSpec
	}

	// override with Windows options if present
	if effectiveSc.WindowsOptions != nil && effectiveSc.WindowsOptions.RunAsUserName != nil {
		wc.SecurityContext.RunAsUsername = *effectiveSc.WindowsOptions.RunAsUserName
	}

	if securitycontext.HasWindowsHostProcessRequest(pod, container) {
		wc.SecurityContext.HostProcess = true
	}

	return wc, nil
}

// calculateCPUMaximum calculates the maximum CPU given a limit and a number of cpus while ensuring it's in range [1,10000].
func calculateCPUMaximum(cpuLimit *resource.Quantity, cpuCount int64) int64 {
	cpuMaximum := 10 * cpuLimit.MilliValue() / cpuCount

	// ensure cpuMaximum is in range [1, 10000].
	if cpuMaximum < 1 {
		cpuMaximum = 1
	} else if cpuMaximum > 10000 {
		cpuMaximum = 10000
	}
	return cpuMaximum
}

func toKubeContainerResources(statusResources *runtimeapi.ContainerResources) *kubecontainer.ContainerResources {
	var cStatusResources *kubecontainer.ContainerResources
	runtimeStatusResources := statusResources.GetWindows()
	if runtimeStatusResources != nil {
		var memLimit, cpuLimit *resource.Quantity

		// Used the reversed formula from the calculateCPUMaximum function
		if runtimeStatusResources.CpuMaximum > 0 {
			cpuLimitValue := runtimeStatusResources.CpuMaximum * int64(winstats.ProcessorCount()) / 10
			cpuLimit = resource.NewMilliQuantity(cpuLimitValue, resource.DecimalSI)
		}

		if runtimeStatusResources.MemoryLimitInBytes > 0 {
			memLimit = resource.NewQuantity(runtimeStatusResources.MemoryLimitInBytes, resource.BinarySI)
		}

		if cpuLimit != nil || memLimit != nil {
			cStatusResources = &kubecontainer.ContainerResources{
				CPULimit:    cpuLimit,
				MemoryLimit: memLimit,
			}
		}
	}
	return cStatusResources
}

func toKubeContainerUser(statusUser *runtimeapi.ContainerUser) *kubecontainer.ContainerUser {
	return nil
}

func (m *kubeGenericRuntimeManager) GetContainerSwapBehavior(pod *v1.Pod, container *v1.Container) types.SwapBehavior {
	return types.NoSwap
}

func (m *kubeGenericRuntimeManager) effectiveSwapLimit(pod *v1.Pod, container *v1.Container) int64 {
	return 0
}

func (m *kubeGenericRuntimeManager) nodeSwapEnabled() bool {
	return false
}

func (m *kubeGenericRuntimeManager) warnSwapLimitAbovePodLimit(ctx context.Context, pod *v1.Pod, container *v1.Container) {
}

// initSwapControllerAvailabilityCheck returns a function that always returns false on Windows
func initSwapControllerAvailabilityCheck(ctx context.Context) func() bool {
	return func() bool { return false }
}

func (m *kubeGenericRuntimeManager) isMemoryQoSEnforced() bool {
	return false
}

func (m *kubeGenericRuntimeManager) applyPodLevelMemoryHigh(_ *v1.Pod, _ *cm.ResourceConfig) {
}
