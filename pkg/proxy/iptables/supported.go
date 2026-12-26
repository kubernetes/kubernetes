//go:build linux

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

package iptables

import (
	"context"

	v1 "k8s.io/api/core/v1"
	"k8s.io/klog/v2"
	proxyutil "k8s.io/kubernetes/pkg/proxy/util"
	utiliptables "sigs.k8s.io/iptables-wrappers/pkg/iptables"
)

// Replacement for utiliptables.NewBestEffort() with error handling/logging. (Exported so
// it can be used by ipvs too).
func NewIPTablesInterfaces(ctx context.Context) (map[v1.IPFamily]utiliptables.Interface, error) {
	logger := klog.FromContext(ctx)

	iptv4, errv4 := utiliptables.New(ctx, utiliptables.ProtocolIPv4, utiliptables.DetectHostMode)
	iptv6, errv6 := utiliptables.New(ctx, utiliptables.ProtocolIPv6, utiliptables.DetectHostMode)
	if errv6 == nil {
		// `ip6tables` may appear to work even if IPv6 is disabled.
		errv6 = proxyutil.CheckKernelIPv6()
	}
	if errv4 != nil && errv6 != nil {
		// Either errv4 and errv6 are the same underlying error ("iptables isn't
		// installed" or "kernel modules not available"), or else errv4 is one of
		// those and errv6 is "IPv6 is disabled". Either way, it doesn't make
		// sense to try to combine the two error messages into one.
		return nil, errv4
	}

	ipts := map[v1.IPFamily]utiliptables.Interface{}
	if errv4 == nil {
		ipts[v1.IPv4Protocol] = iptv4
	} else {
		logger.Info("No iptables support for family", "family", v1.IPv4Protocol, "error", errv4)
	}
	if errv6 == nil {
		ipts[v1.IPv6Protocol] = iptv6
	} else {
		logger.Info("No iptables support for family", "family", v1.IPv6Protocol, "error", errv6)
	}

	return ipts, nil
}
