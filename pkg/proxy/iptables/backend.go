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

package iptables

import (
	"context"
	"fmt"

	v1 "k8s.io/api/core/v1"
	"k8s.io/client-go/tools/events"
	"k8s.io/component-base/metrics"
	utilsysctl "k8s.io/component-helpers/node/util/sysctl"
	"k8s.io/klog/v2"
	"k8s.io/kubernetes/pkg/proxy"
	proxyconfigapi "k8s.io/kubernetes/pkg/proxy/apis/config"
	"k8s.io/kubernetes/pkg/proxy/conntrack"
	"k8s.io/kubernetes/pkg/proxy/healthcheck"
	proxymetrics "k8s.io/kubernetes/pkg/proxy/metrics"
	"k8s.io/kubernetes/pkg/proxy/nodemanager"
	proxyutil "k8s.io/kubernetes/pkg/proxy/util"
	"k8s.io/kubernetes/pkg/proxy/util/nfacct"
	utiliptables "sigs.k8s.io/iptables-wrappers/pkg/iptables"
)

const sysctlRouteLocalnet = "net/ipv4/conf/all/route_localnet"

var counterForMetric = map[string]string{
	proxymetrics.IPTablesCTStateInvalidDroppedPacketsTotal.Name:      ctStateInvalidDroppedPacketsCounter,
	proxymetrics.IPTablesLocalhostNodePortsAcceptedPacketsTotal.Name: localhostNodePortsAcceptedPacketsCounter,
}

// Backend implements the IPTables backend
type Backend struct {
	config      *proxyconfigapi.KubeProxyConfiguration
	nodeManager nodemanager.NodeManager

	ipts   map[v1.IPFamily]utiliptables.Interface
	nfacct nfacct.Interface
}

func init() {
	proxy.Backends[proxyconfigapi.ProxyModeIPTables] = &Backend{}
}

// Init initializes the IPTables backend, applies backend-specific config defaults, and
// confirms that the backend can run on this node with this config.
func (backend *Backend) Init(ctx context.Context, config *proxyconfigapi.KubeProxyConfiguration, nodeManager nodemanager.NodeManager) error {
	backend.config = config
	backend.nodeManager = nodeManager

	ipts, err := NewIPTablesInterfaces(ctx)
	if err != nil {
		return fmt.Errorf("iptables is not available on this host: %w", err)
	}
	backend.ipts = ipts

	backend.nfacct, err = nfacct.New()
	if err == nil {
		for _, counter := range counterForMetric {
			if err = backend.nfacct.Ensure(counter); err != nil {
				backend.nfacct = nil
				break
			}
		}
	}
	if err == nil {
		proxymetrics.RegisterCallbackMetric(proxymetrics.IPTablesCTStateInvalidDroppedPacketsTotal, backend)
		proxymetrics.RegisterCallbackMetric(proxymetrics.IPTablesLocalhostNodePortsAcceptedPacketsTotal, backend)
	} else {
		klog.FromContext(ctx).Info("NFAcct subsystem is not available; some metrics will not be registered", "error", err)
	}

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

// PrivilegedInit performs any host initialization steps that require full root
// privileges, *if they have not already been performed*. When using `--init-only`, this
// will be called first from a privileged kube-proxy process, and then a second time from
// an unprivileged kube-proxy process; the second call must not return an error if the
// first call correctly initialized everything. (Assumes Init() has been called.)
func (backend *Backend) PrivilegedInit(ctx context.Context, initOnly bool) error {
	if err := conntrack.SetSysctls(ctx, &backend.config.Linux.Conntrack); err != nil {
		return fmt.Errorf("could not set conntrack parameters from kube-proxy configuration: %w", err)
	}

	// Figure out if we need to set route_localnet to allow IPv4 localhost NodePorts.
	// https://issues.k8s.io/90259
	if backend.ipts[v1.IPv4Protocol] != nil && *backend.config.IPTables.LocalhostNodePorts {
		v4NodePortAddresses := proxyutil.NewNodePortAddresses(v1.IPv4Protocol, backend.config.NodePortAddresses)
		if v4NodePortAddresses.ContainsIPv4Loopback() {
			klog.FromContext(ctx).Info("Setting route_localnet=1 to allow node-ports on localhost; to change this either disable iptables.localhostNodePorts (--iptables-localhost-nodeports) or set nodePortAddresses (--nodeport-addresses) to filter loopback addresses")
			if err := proxyutil.EnsureSysctl(utilsysctl.New(), sysctlRouteLocalnet, 1); err != nil {
				return fmt.Errorf("cannot set required sysctl for proxy: %w", err)
			}
		}
	}

	return nil
}

// NewProxier creates a new IPTables proxier. (Assumes Init() has been called.)
func (backend *Backend) NewProxier(
	ctx context.Context,
	recorder events.EventRecorder,
	healthzServer *healthcheck.ProxyHealthServer,
) (proxy.Proxier, error) {
	var proxier proxy.Proxier
	var err error

	nodeIPs := backend.nodeManager.NodeIPs()
	localDetectors := proxyutil.GetLocalTrafficDetectors(ctx, backend.config, backend.nodeManager)

	if len(backend.ipts) == 2 {
		// TODO this has side effects that should only happen when Run() is invoked.
		proxier, err = newDualStackProxier(
			ctx,
			backend.config,
			backend.ipts,
			backend.nfacct,
			utilsysctl.New(),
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
			backend.ipts[primaryIPFamily],
			backend.nfacct,
			utilsysctl.New(),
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

// CollectMetric is used to fetch nfacct counter metrics
func (backend *Backend) CollectMetric(name string, desc *metrics.Desc, ch chan<- metrics.Metric) error {
	val, err := backend.nfacct.Get(counterForMetric[name])
	if err != nil {
		return fmt.Errorf("could not read nfacct counter for metric %q: %w", name, err)
	}
	metric, _ := metrics.NewConstMetric(desc, metrics.CounterValue, float64(val.Packets))
	ch <- metric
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
	// Don't clean up our iptables rules if kube-proxy is starting in ipvs mode,
	// because the ipvs and iptables backends use some of the same chain names, and we
	// don't want to accidentally clean up the ipvs backend's iptables rules.
	if config.Mode == proxyconfigapi.ProxyModeIPVS && !force {
		return false
	}

	return cleanupLeftovers(ctx)
}
