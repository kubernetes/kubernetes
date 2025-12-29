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
	"k8s.io/kubernetes/pkg/proxy"
	proxyconfigapi "k8s.io/kubernetes/pkg/proxy/apis/config"
	"k8s.io/kubernetes/pkg/proxy/nodemanager"
)

// Backend implements the NFTables backend
type Backend struct {
	config      *proxyconfigapi.KubeProxyConfiguration
	nodeManager nodemanager.NodeManager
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
	backend.config = config
	backend.nodeManager = nodeManager

	if _, err := getNFTablesInterface(v1.IPv4Protocol); err != nil {
		return fmt.Errorf("no nftables support on this host: %w", err)
	}

	return nil
}
