/*
Copyright 2026 The Kubernetes Authors.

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

// Package sysctl provides helpers for working with sysctl allowlists.
package sysctl

import (
	"fmt"
	"regexp"
	"strings"

	utilsysctl "k8s.io/component-helpers/node/util/sysctl"
)

const (
	// SegmentFmt is a sysctl segment regex, concatenated with dots to form a sysctl name.
	SegmentFmt string = "[a-z0-9]([-_a-z0-9]*[a-z0-9])?"
	// PatternSegmentFmt is a sysctl pattern segment regex (may end in *).
	PatternSegmentFmt string = "([a-z0-9][-_a-z0-9]*)?[a-z0-9*]"
	// ContainSlashFmt is a sysctl name regex with slash allowed.
	ContainSlashFmt string = "(" + SegmentFmt + "[\\./])*" + SegmentFmt
	// ContainSlashPatternFmt is a sysctl pattern regex with slash allowed.
	ContainSlashPatternFmt string = "(" + SegmentFmt + "[\\./])*" + PatternSegmentFmt
	// MaxLength is the maximal length of a sysctl name or pattern.
	MaxLength int = 253
)

var containSlashPatternRegexp = regexp.MustCompile("^" + ContainSlashPatternFmt + "$")

// IsValidPattern checks if name is a valid sysctl pattern.
func IsValidPattern(name string) bool {
	if len(name) > MaxLength {
		return false
	}
	return containSlashPatternRegexp.MatchString(name)
}

// Allowlist takes a list of sysctls or sysctl patterns (ending in *) and
// checks validity via a sysctl and prefix map, rejecting those which are not
// known to be namespaced.
type Allowlist struct {
	sysctls  map[string]utilsysctl.Namespace
	prefixes map[string]utilsysctl.Namespace
}

// NewAllowlist creates a new Allowlist from a list of sysctls and sysctl
// patterns (ending in *).
func NewAllowlist(patterns []string) (*Allowlist, error) {
	w := &Allowlist{
		sysctls:  map[string]utilsysctl.Namespace{},
		prefixes: map[string]utilsysctl.Namespace{},
	}

	for _, s := range patterns {
		if !IsValidPattern(s) {
			return nil, fmt.Errorf("sysctl %q must have at most %d characters and match regex %s",
				s,
				MaxLength,
				ContainSlashPatternFmt,
			)
		}
		ns, sysctlOrPrefix, prefixed := utilsysctl.GetNamespace(s)
		if ns == utilsysctl.UnknownNamespace {
			return nil, fmt.Errorf("the sysctls %q are not known to be namespaced", sysctlOrPrefix)
		}
		if prefixed {
			w.prefixes[sysctlOrPrefix] = ns
		} else {
			w.sysctls[sysctlOrPrefix] = ns
		}
	}
	return w, nil
}

// Validate checks that a sysctl is allowlisted because it is known to be
// namespaced by the Linux kernel. Note that being allowlisted is required, but
// not sufficient: the container runtime might have a stricter check and refuse
// to launch a pod.
//
// The parameters hostNet, hostIPC, and hostUsers are used to forbid sysctls for
// pods sharing the respective namespaces with the host. This check is only
// possible for sysctls on the static default allowlist, not those on the custom
// allowlist provided by the admin.
func (w *Allowlist) Validate(sysctl string, hostNet, hostIPC, hostUsers bool) error {
	sysctl = utilsysctl.NormalizeName(sysctl)
	nsErrorFmt := "%q not allowed with host %s enabled"
	if ns, found := w.sysctls[sysctl]; found {
		return validateNamespace(ns, hostNet, hostIPC, hostUsers, nsErrorFmt, sysctl)
	}
	for p, ns := range w.prefixes {
		if strings.HasPrefix(sysctl, p) {
			return validateNamespace(ns, hostNet, hostIPC, hostUsers, nsErrorFmt, sysctl)
		}
	}
	return fmt.Errorf("%q not allowlisted", sysctl)
}

func validateNamespace(ns utilsysctl.Namespace, hostNet, hostIPC, hostUsers bool, format, sysctl string) error {
	if ns == utilsysctl.IPCNamespace && hostIPC {
		return fmt.Errorf(format, sysctl, ns)
	}
	if ns == utilsysctl.NetNamespace && hostNet {
		return fmt.Errorf(format, sysctl, ns)
	}
	if ns == utilsysctl.UserNamespace && hostUsers {
		return fmt.Errorf(format, sysctl, ns)
	}
	return nil
}
