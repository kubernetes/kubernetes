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
	v1 "k8s.io/api/core/v1"
	"k8s.io/kubernetes/pkg/kubelet/cm"
)

func subtractOverheadFromResourceConfig(resCfg *cm.ResourceConfig, pod *v1.Pod, cpuResources *v1.ResourceRequirements) *cm.ResourceConfig {
	if resCfg == nil {
		return nil
	}

	rc := *resCfg

	if pod.Spec.Overhead != nil {
		if cpu, found := pod.Spec.Overhead[v1.ResourceCPU]; found {
			if rc.CPUPeriod != nil && rc.CPUQuota != nil && *rc.CPUQuota > 0 {
				cpuPeriod := int64(*rc.CPUPeriod)
				cpuQuota := *rc.CPUQuota
				if cpuResources != nil && cpuResources.Limits != nil {
					cpuQuota = cm.MilliCPUToQuota(cpuResources.Limits.Cpu().MilliValue(), cpuPeriod)
				} else if overheadQuota := cm.MilliCPUToQuota(cpu.MilliValue(), cpuPeriod); overheadQuota != -1 {
					// The minimum applies to the sandbox quota, not to overhead alone.
					if overheadQuota == cm.MinQuotaPeriod {
						overheadQuota = cpu.MilliValue() * cpuPeriod / cm.MilliCPUToCPU
					}
					cpuQuota = max(cm.MinQuotaPeriod, cpuQuota-overheadQuota)
				}
				rc.CPUQuota = &cpuQuota
			}

			if rc.CPUShares != nil {
				var cpuShares uint64
				// Reversing shares loses rounding and any request above MaxShares.
				if cpuResources != nil && cpuResources.Requests != nil {
					cpuShares = cm.MilliCPUToShares(cpuResources.Requests.Cpu().MilliValue())
				} else {
					totalCPUMilli := cm.SharesToMilliCPU(int64(*rc.CPUShares))
					cpuShares = cm.MilliCPUToShares(totalCPUMilli - cpu.MilliValue())
				}
				rc.CPUShares = &cpuShares
			}
		}

		if memory, found := pod.Spec.Overhead[v1.ResourceMemory]; found {
			if rc.Memory != nil {
				currMemory := *rc.Memory

				if mem, ok := memory.AsInt64(); ok {
					currMemory -= mem
				}

				rc.Memory = &currMemory
			}
		}
	}
	return &rc
}
