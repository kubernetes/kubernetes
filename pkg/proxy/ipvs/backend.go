//go:build linux

/*
Copyright 2024 The Kubernetes Authors.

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

package ipvs

import (
	"context"
	"fmt"

	v1 "k8s.io/api/core/v1"
	"k8s.io/klog/v2"
	"k8s.io/kubernetes/pkg/proxy"
	proxyconfigapi "k8s.io/kubernetes/pkg/proxy/apis/config"
	iptablesproxy "k8s.io/kubernetes/pkg/proxy/iptables"
	utilipset "k8s.io/kubernetes/pkg/proxy/ipvs/ipset"
	utilipvs "k8s.io/kubernetes/pkg/proxy/ipvs/util"
	"k8s.io/kubernetes/pkg/proxy/nodemanager"
	utiliptables "sigs.k8s.io/iptables-wrappers/pkg/iptables"
)

// Backend implements the IPVS backend
type Backend struct {
	config      *proxyconfigapi.KubeProxyConfiguration
	nodeManager nodemanager.NodeManager

	ipts  map[v1.IPFamily]utiliptables.Interface
	ipvs  utilipvs.Interface
	ipset utilipset.Interface
}

func init() {
	proxy.Backends[proxyconfigapi.ProxyModeIPVS] = &Backend{}
}

// ApplyDefaults applies backend-specific config defaults
func (backend *Backend) ApplyDefaults(ctx context.Context, config *proxyconfigapi.KubeProxyConfiguration) error {
	if config.IPVS.Scheduler == "" {
		klog.FromContext(ctx).Info("IPVS scheduler not specified. Using default.", "scheduler", defaultScheduler)
		config.IPVS.Scheduler = defaultScheduler
	}
	return nil
}

// Init initializes the IPVS backend, and confirms that the backend can run on this node
// with this config.
func (backend *Backend) Init(ctx context.Context, config *proxyconfigapi.KubeProxyConfiguration, nodeManager nodemanager.NodeManager) error {
	backend.config = config
	backend.nodeManager = nodeManager

	backend.ipvs = utilipvs.New()
	if backend.ipvs == nil {
		return fmt.Errorf("IPVS not supported by the kernel")
	}
	backend.ipset = utilipset.New()
	if err := CanUseIPVSProxier(ctx, backend.ipvs, backend.ipset, config.IPVS.Scheduler); err != nil {
		return err
	}

	ipts, err := iptablesproxy.NewIPTablesInterfaces(ctx)
	if err != nil {
		return fmt.Errorf("iptables (required for ipvs) is not available on this host: %w", err)
	}
	backend.ipts = ipts

	return nil
}

// IPFamilySupport indicates whether this backend, running on this host, can support
// single-stack IPv4, single-stack IPv6, and/or dual stack. (Assumes Init() has been
// called.)
func (backend *Backend) IPFamilySupport() (ipv4Supported, ipv6Supported, dualStackSupported bool) {
	ipv4Supported = backend.ipts[v1.IPv4Protocol] != nil
	ipv6Supported = backend.ipts[v1.IPv6Protocol] != nil
	dualStackSupported = ipv4Supported && ipv6Supported
	return
}
