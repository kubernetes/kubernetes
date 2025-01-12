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

package nftables

import (
	"context"
	"fmt"

	"k8s.io/api/core/v1"
	"k8s.io/klog/v2"
	"k8s.io/kubernetes/pkg/proxy"
	proxyconfigapi "k8s.io/kubernetes/pkg/proxy/apis/config"
	"k8s.io/kubernetes/pkg/proxy/conntrack"
	"k8s.io/kubernetes/pkg/proxy/nodemanager"
	proxyutil "k8s.io/kubernetes/pkg/proxy/util"
	"sigs.k8s.io/knftables"
)

// Backend implements the NFTables backend
type Backend struct {
	config      *proxyconfigapi.KubeProxyConfiguration
	nodeManager nodemanager.NodeManager

	nfts map[v1.IPFamily]knftables.Interface
}

func init() {
	proxy.Backends[proxyconfigapi.ProxyModeNFTables] = &Backend{}
}

// ApplyDefaults applies backend-specific config defaults
func (backend *Backend) ApplyDefaults(ctx context.Context, config *proxyconfigapi.KubeProxyConfiguration) error {
	// If NodePortAddresses is unspecified, default to `--nodeport-addresses primary`
	if len(config.NodePortAddresses) == 0 {
		config.NodePortAddresses = []string{proxyconfigapi.NodePortAddressesPrimary}
	}
	return nil
}

// Init initializes the NFTables backend, and confirms that the backend can run on this
// node with this config. Init initializes the NFTables backend.
func (backend *Backend) Init(ctx context.Context, config *proxyconfigapi.KubeProxyConfiguration, nodeManager nodemanager.NodeManager) error {
	logger := klog.FromContext(ctx)

	backend.config = config
	backend.nodeManager = nodeManager

	backend.nfts = map[v1.IPFamily]knftables.Interface{}
	nft, err := getNFTablesInterface(v1.IPv4Protocol)
	if err == nil {
		backend.nfts[v1.IPv4Protocol] = nft
	} else {
		return fmt.Errorf("no nftables support on this host: %w", err)
	}

	err = proxyutil.CheckKernelIPv6()
	if err == nil {
		nft, err = getNFTablesInterface(v1.IPv6Protocol)
	}
	if err == nil {
		backend.nfts[v1.IPv6Protocol] = nft
	} else {
		logger.Info("No nftables support for family", "family", v1.IPv6Protocol, "error", err)
	}

	if err = checkNFTablesSupport(); err != nil {
		return err
	}

	return nil
}

// IPFamilySupport indicates whether this backend, running on this host, can support
// single-stack IPv4, single-stack IPv6, and/or dual stack. (Assumes Init() has been
// called.)
func (backend *Backend) IPFamilySupport() (ipv4Supported, ipv6Supported, dualStackSupported bool) {
	ipv4Supported = backend.nfts[v1.IPv4Protocol] != nil
	ipv6Supported = backend.nfts[v1.IPv6Protocol] != nil
	dualStackSupported = ipv4Supported && ipv6Supported
	return
}

// PrivilegedInit performs any host initialization steps that require full root
// privileges, *if they have not already been performed*. When using `--init-only`, this
// will be called first from a privileged kube-proxy process, and then a second time from
// an unprivileged kube-proxy process; the second call must not return an error if the
// first call correctly initialized everything. (Assumes Init() has been called.)
func (backend *Backend) PrivilegedInit(ctx context.Context, initOnly bool) error {
	if err := conntrack.SetSysctls(ctx, &backend.config.Linux.Conntrack); err != nil {
		return fmt.Errorf("could not set conntrack parameters from kube-proxy configuration: %w", err)
	}
	return nil
}
