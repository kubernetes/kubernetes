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
	"strings"
	"time"

	"k8s.io/api/core/v1"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/client-go/tools/events"
	"k8s.io/component-base/metrics"
	"k8s.io/klog/v2"
	"k8s.io/kubernetes/pkg/features"
	"k8s.io/kubernetes/pkg/proxy"
	proxyconfigapi "k8s.io/kubernetes/pkg/proxy/apis/config"
	"k8s.io/kubernetes/pkg/proxy/conntrack"
	"k8s.io/kubernetes/pkg/proxy/healthcheck"
	proxymetrics "k8s.io/kubernetes/pkg/proxy/metrics"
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

// Init initializes the NFTables backend, applies backend-specific config defaults, and
// confirms that the backend can run on this node with this config.
func (backend *Backend) Init(ctx context.Context, config *proxyconfigapi.KubeProxyConfiguration, nodeManager nodemanager.NodeManager) error {
	logger := klog.FromContext(ctx)

	// If NodePortAddresses is unspecified, default to `--nodeport-addresses primary`
	if len(config.NodePortAddresses) == 0 {
		config.NodePortAddresses = []string{proxyconfigapi.NodePortAddressesPrimary}
	}
	backend.config = config
	backend.nodeManager = nodeManager

	backend.nfts = map[v1.IPFamily]knftables.Interface{}
	var options []knftables.Option
	if utilfeature.DefaultFeatureGate.Enabled(features.NFTablesNetlink) {
		options = append(options, knftables.UseNetlink)
	}

	nft, err := knftables.New(knftables.IPv4Family, kubeProxyTable, options...)
	if err == nil {
		backend.nfts[v1.IPv4Protocol] = nft
	} else {
		return fmt.Errorf("no nftables support on this host: %w", err)
	}

	err = proxyutil.CheckKernelIPv6()
	if err == nil {
		nft, err = knftables.New(knftables.IPv6Family, kubeProxyTable, options...)
	}
	if err == nil {
		backend.nfts[v1.IPv6Protocol] = nft
	} else {
		logger.Info("No nftables support for family", "family", v1.IPv6Protocol, "error", err)
	}

	if err = checkNFTablesSupport(); err != nil {
		return err
	}

	if utilfeature.DefaultFeatureGate.Enabled(features.KubeProxyNFTablesLocalhostNodePorts) {
		proxymetrics.RegisterCallbackMetric(proxymetrics.NFTablesLocalhostNodePortRejectedPacketsTotal, backend)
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

// NewProxier creates a new NFTables proxier. (Assumes Init() has been called.)
func (backend *Backend) NewProxier(
	ctx context.Context,
	recorder events.EventRecorder,
	healthzServer *healthcheck.ProxyHealthServer,
) (proxy.Proxier, error) {
	var proxier proxy.Proxier
	var err error

	nodeIPs := backend.nodeManager.NodeIPs()
	localDetectors := proxyutil.GetLocalTrafficDetectors(ctx, backend.config, backend.nodeManager)

	if len(backend.nfts) == 2 {
		// TODO this has side effects that should only happen when Run() is invoked.
		proxier, err = newDualStackProxier(
			ctx,
			backend.config,
			backend.nfts,
			localDetectors,
			backend.nodeManager.Name(),
			nodeIPs,
			recorder,
			healthzServer,
		)
	} else {
		primaryIPFamily := backend.nodeManager.PrimaryIPFamily()

		// TODO this has side effects that should only happen when Run() is invoked.
		proxier, err = newProxier(
			ctx,
			backend.config,
			primaryIPFamily,
			backend.nfts[primaryIPFamily],
			localDetectors[primaryIPFamily],
			backend.nodeManager.Name(),
			nodeIPs[primaryIPFamily],
			recorder,
			healthzServer,
		)
	}
	if err != nil {
		return nil, fmt.Errorf("unable to create proxier: %w", err)
	}

	return proxier, nil
}

const (
	nftCounterListTimeout                  = 2 * time.Second
	localhostNodePortRejectedCounterPrefix = "localhost-nodeport-rejected-"
)

// CollectMetric is used to fetch nftables counter metrics
func (backend *Backend) CollectMetric(_ string, desc *metrics.Desc, ch chan<- metrics.Metric) error {
	// This code is not generic; it only handles the
	// localhost-nodeport-rejected-<PROTOCOL> counters/metric.
	for family, nft := range backend.nfts {
		ctx, cancel := context.WithTimeout(context.Background(), nftCounterListTimeout)
		counters, err := nft.ListCounters(ctx)
		cancel()
		if err != nil {
			if knftables.IsNotFound(err) {
				continue
			}
			return fmt.Errorf("could not list nftables counters: %w", err)
		}

		for _, c := range counters {
			protocol, matched := strings.CutPrefix(c.Name, localhostNodePortRejectedCounterPrefix)
			if !matched {
				continue
			}
			metric, _ := metrics.NewConstMetric(desc, metrics.CounterValue, float64(*c.Packets), string(family), protocol)
			ch <- metric
		}
	}
	return nil
}

// Cleanup cleans up state left behind by a previous run of the Backend, either because
// the user is switching backends, or because they ran --cleanup. (It *does not* get
// called for a given Backend when restarting in the same mode.) If force is true, then it
// should clean up everything, unconditionally. Otherwise, it should only clean up state
// that is guaranteed to not interfere with the current backend according to config. The
// return value indicates whether any errors occurred. (Unlike the other methods, this
// *does not* require that Init() has been called.)
func (backend *Backend) Cleanup(ctx context.Context, config *proxyconfigapi.KubeProxyConfiguration, force bool) bool {
	return cleanupLeftovers(ctx)
}
