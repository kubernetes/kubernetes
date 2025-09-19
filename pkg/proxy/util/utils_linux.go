//go:build linux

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

package util

import (
	"errors"
	"fmt"
	"os"
	"strings"

	"golang.org/x/sys/unix"

	"k8s.io/apimachinery/pkg/util/wait"
)

var MaxAttemptsEINTR = wait.Backoff{Steps: 5}
var ShouldRetryOnEINTR = func(err error) bool { return errors.Is(err, unix.EINTR) }

// CheckKernelIPv6 checks that IPv6 is enabled at the kernel level. This does not imply
// that IPv6 is actually in use on the host, or that the host has IPv6 routing, but if
// this returns an error then it is likely that attempts to configure IPv6 addresses,
// routing, or iptables/nftables rules will fail.
func CheckKernelIPv6() error {
	// Check that the kernel was booted with IPv6 support
	if _, err := os.Stat("/proc/net/if_inet6"); err != nil {
		return fmt.Errorf("no kernel support for IPv6")
	}

	// Also check that it hasn't been runtime-disabled
	content, err := os.ReadFile("/proc/sys/net/ipv6/conf/all/disable_ipv6")
	if err == nil && strings.TrimSpace(string(content)) == "1" {
		return fmt.Errorf("kernel IPv6 support is disabled")
	}
	return nil
}
