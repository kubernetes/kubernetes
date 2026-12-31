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

package sysctl

import (
	"context"
	"fmt"

	"k8s.io/kubernetes/pkg/kubelet/lifecycle"
	sysctlutil "k8s.io/kubernetes/pkg/util/sysctl"
)

const (
	ForbiddenReason = "SysctlForbidden"
)

// patternAllowlist wraps the shared sysctl allowlist and implements the
// kubelet pod admit handler.
type patternAllowlist struct {
	*sysctlutil.Allowlist
}

var _ lifecycle.PodAdmitHandler = &patternAllowlist{}

// NewAllowlist creates a new Allowlist from a list of sysctls and sysctl pattern (ending in *).
func NewAllowlist(patterns []string) (*patternAllowlist, error) {
	allowlist, err := sysctlutil.NewAllowlist(patterns)
	if err != nil {
		return nil, err
	}
	return &patternAllowlist{Allowlist: allowlist}, nil
}

// validateSysctl is kept for tests; use Allowlist.Validate directly.
func (w *patternAllowlist) validateSysctl(sysctl string, hostNet, hostIPC, hostUsers bool) error {
	return w.Validate(sysctl, hostNet, hostIPC, hostUsers)
}

// Admit checks that all sysctls given in pod's security context
// are valid according to the allowlist.
func (w *patternAllowlist) Admit(_ context.Context, attrs *lifecycle.PodAdmitAttributes) lifecycle.PodAdmitResult {
	pod := attrs.Pod
	if pod.Spec.SecurityContext == nil || len(pod.Spec.SecurityContext.Sysctls) == 0 {
		return lifecycle.PodAdmitResult{
			Admit: true,
		}
	}

	// The default for hostUsers is true, so a nil HostUsers means the pod
	// shares the host user namespace.
	hostUsers := pod.Spec.HostUsers == nil || *pod.Spec.HostUsers
	for _, s := range pod.Spec.SecurityContext.Sysctls {
		if err := w.validateSysctl(s.Name, pod.Spec.HostNetwork, pod.Spec.HostIPC, hostUsers); err != nil {
			return lifecycle.PodAdmitResult{
				Admit:         false,
				Reason:        ForbiddenReason,
				Message:       fmt.Sprintf("forbidden sysctl: %v", err),
				RejectionType: lifecycle.RejectionInfeasible,
			}
		}
	}

	return lifecycle.PodAdmitResult{
		Admit: true,
	}
}
