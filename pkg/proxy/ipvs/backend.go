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

	"k8s.io/klog/v2"
	"k8s.io/kubernetes/pkg/proxy"
	proxyconfigapi "k8s.io/kubernetes/pkg/proxy/apis/config"
	utilipset "k8s.io/kubernetes/pkg/proxy/ipvs/ipset"
	utilipvs "k8s.io/kubernetes/pkg/proxy/ipvs/util"
	"k8s.io/kubernetes/pkg/proxy/nodemanager"
)

// Backend implements the IPVS backend
type Backend struct {
	config      *proxyconfigapi.KubeProxyConfiguration
	nodeManager nodemanager.NodeManager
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

	ipvs := utilipvs.New()
	if ipvs == nil {
		return fmt.Errorf("IPVS not supported by the kernel")
	}
	ipset := utilipset.New()
	if err := CanUseIPVSProxier(ctx, ipvs, ipset, config.IPVS.Scheduler); err != nil {
		return err
	}

	return nil
}
