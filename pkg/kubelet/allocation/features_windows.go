//go:build windows

/*
Copyright 2025 The Kubernetes Authors.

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

package allocation

import (
	v1 "k8s.io/api/core/v1"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/kubernetes/pkg/features"
	kubecontainer "k8s.io/kubernetes/pkg/kubelet/container"
)

func IsInPlacePodVerticalScalingAllowed(pod *v1.Pod) (allowed bool, msg, reason string) {
	if !utilfeature.DefaultFeatureGate.Enabled(features.WindowsInPlacePodResize) {
		return false, "WindowsInPlacePodResize is disabled", "windows_gate_off"
	}
	if hasWindowsHostProcess(pod) {
		return false, "In-place pod resize is not supported for Windows HostProcess pods", "windows_host_process"
	}
	// Hyper-V isolation depends on RuntimeClass handler resolution, which is not available
	// in allocation; unsupported Hyper-V modify requests are rejected by the runtime.
	return true, "", ""
}

func hasWindowsHostProcess(pod *v1.Pod) bool {
	if pod == nil {
		return false
	}
	if kubecontainer.HasWindowsHostProcessContainer(pod) {
		return true
	}
	return pod.Spec.SecurityContext != nil &&
		pod.Spec.SecurityContext.WindowsOptions != nil &&
		pod.Spec.SecurityContext.WindowsOptions.HostProcess != nil &&
		*pod.Spec.SecurityContext.WindowsOptions.HostProcess
}

func IsInPlacePodLevelResourcesVerticalScalingAllowed(pod *v1.Pod) (allowed bool, msg, reason string) {
	return false, "In-place pod-level resources resize is not supported on Windows", "windows"
}
