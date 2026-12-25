//go:build windows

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

package kubelet

import "k8s.io/kubernetes/pkg/kubelet/winstats"

// cpuLimitEqualAfterRoundTrip reports whether readbackMilliCPU equals the result of
// round-tripping allocatedMilliCPU through Windows CpuMaximum (1..10000).
func cpuLimitEqualAfterRoundTrip(allocatedMilliCPU, readbackMilliCPU int64) bool {
	return windowsCPULimitEqualAfterRoundTrip(allocatedMilliCPU, readbackMilliCPU, int64(winstats.ProcessorCount()))
}

func windowsCPULimitEqualAfterRoundTrip(allocatedMilliCPU, readbackMilliCPU, cpuCount int64) bool {
	if allocatedMilliCPU <= 0 || cpuCount <= 0 {
		return false
	}
	cpuMaximum := 10 * allocatedMilliCPU / cpuCount
	if cpuMaximum < 1 {
		cpuMaximum = 1
	} else if cpuMaximum > 10000 {
		cpuMaximum = 10000
	}
	return cpuMaximum*cpuCount/10 == readbackMilliCPU
}
