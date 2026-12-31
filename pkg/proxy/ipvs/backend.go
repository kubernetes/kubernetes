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
	"k8s.io/apimachinery/pkg/util/version"
	"k8s.io/client-go/tools/events"
	utilsysctl "k8s.io/component-helpers/node/util/sysctl"
	"k8s.io/klog/v2"
	"k8s.io/kubernetes/pkg/proxy"
	proxyconfigapi "k8s.io/kubernetes/pkg/proxy/apis/config"
	"k8s.io/kubernetes/pkg/proxy/conntrack"
	"k8s.io/kubernetes/pkg/proxy/healthcheck"
	iptablesproxy "k8s.io/kubernetes/pkg/proxy/iptables"
	utilipset "k8s.io/kubernetes/pkg/proxy/ipvs/ipset"
	utilipvs "k8s.io/kubernetes/pkg/proxy/ipvs/util"
	"k8s.io/kubernetes/pkg/proxy/nodemanager"
	proxyutil "k8s.io/kubernetes/pkg/proxy/util"
	utilkernel "k8s.io/kubernetes/pkg/util/kernel"
	utiliptables "sigs.k8s.io/iptables-wrappers/pkg/iptables"
)

// In IPVS proxy mode, the following flags need to be set
const (
	sysctlVSConnTrack             = "net/ipv4/vs/conntrack"
	sysctlConnReuse               = "net/ipv4/vs/conn_reuse_mode"
	sysctlExpireNoDestConn        = "net/ipv4/vs/expire_nodest_conn"
	sysctlExpireQuiescentTemplate = "net/ipv4/vs/expire_quiescent_template"
	sysctlForward                 = "net/ipv4/ip_forward"
	sysctlARPIgnore               = "net/ipv4/conf/all/arp_ignore"
	sysctlARPAnnounce             = "net/ipv4/conf/all/arp_announce"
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
	if err := canUseIPVSProxier(ctx, backend.ipvs, backend.ipset, config.IPVS.Scheduler); err != nil {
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

// PrivilegedInit performs any host initialization steps that require full root
// privileges, *if they have not already been performed*. When using `--init-only`, this
// will be called first from a privileged kube-proxy process, and then a second time from
// an unprivileged kube-proxy process; the second call must not return an error if the
// first call correctly initialized everything. (Assumes Init() has been called.)
func (backend *Backend) PrivilegedInit(ctx context.Context, initOnly bool) error {
	logger := klog.FromContext(ctx)

	if err := conntrack.SetSysctls(ctx, &backend.config.Linux.Conntrack); err != nil {
		return fmt.Errorf("could not set conntrack parameters from kube-proxy configuration: %w", err)
	}

	sysctl := utilsysctl.New()
	if err := proxyutil.EnsureSysctl(sysctl, sysctlVSConnTrack, 1); err != nil {
		return err
	}

	kernelVersion, err := utilkernel.GetVersion()
	if err != nil {
		return fmt.Errorf("failed to get kernel version: %w", err)
	}

	if kernelVersion.LessThan(version.MustParseGeneric(utilkernel.IPVSConnReuseModeMinSupportedKernelVersion)) {
		logger.Error(nil, "Can't set sysctl, kernel version doesn't satisfy minimum version requirements", "sysctl", sysctlConnReuse, "minimumKernelVersion", utilkernel.IPVSConnReuseModeMinSupportedKernelVersion)
	} else if kernelVersion.AtLeast(version.MustParseGeneric(utilkernel.IPVSConnReuseModeFixedKernelVersion)) {
		// https://github.com/kubernetes/kubernetes/issues/93297
		logger.V(2).Info("Left as-is", "sysctl", sysctlConnReuse)
	} else {
		if err := proxyutil.EnsureSysctl(sysctl, sysctlConnReuse, 0); err != nil {
			return err
		}
	}

	if err := proxyutil.EnsureSysctl(sysctl, sysctlExpireNoDestConn, 1); err != nil {
		return err
	}
	if err := proxyutil.EnsureSysctl(sysctl, sysctlExpireQuiescentTemplate, 1); err != nil {
		return err
	}
	if err := proxyutil.EnsureSysctl(sysctl, sysctlForward, 1); err != nil {
		return err
	}

	if backend.config.IPVS.StrictARP {
		if err := proxyutil.EnsureSysctl(sysctl, sysctlARPIgnore, 1); err != nil {
			return err
		}
		if err := proxyutil.EnsureSysctl(sysctl, sysctlARPAnnounce, 2); err != nil {
			return err
		}
	}

	// Configure IPVS timeouts if any one of the timeout parameters have been set.
	// This is the equivalent to running ipvsadm --set, a value of 0 indicates the
	// current system timeout should be preserved
	tcpTimeout := backend.config.IPVS.TCPTimeout.Duration
	tcpFinTimeout := backend.config.IPVS.TCPFinTimeout.Duration
	udpTimeout := backend.config.IPVS.UDPTimeout.Duration
	if tcpTimeout > 0 || tcpFinTimeout > 0 || udpTimeout > 0 {
		if err := backend.ipvs.ConfigureTimeouts(tcpTimeout, tcpFinTimeout, udpTimeout); err != nil {
			logger.Error(err, "Failed to configure IPVS timeouts")
		}
	}

	return nil
}

// NewProxier creates a new IPVS proxier. (Assumes Init() has been called.)
func (backend *Backend) NewProxier(
	ctx context.Context,
	recorder events.EventRecorder,
	healthzServer *healthcheck.ProxyHealthServer,
) (proxy.Proxier, error) {
	var proxier proxy.Proxier
	var err error

	message := "The ipvs proxier has been deprecated and will be disabled by default in Kubernetes 1.40 and removed in Kubernetes 1.43. Migrate to the 'nftables' proxier instead."
	klog.FromContext(ctx).Error(nil, message)
	nodeRef := &v1.ObjectReference{
		APIVersion: "v1",
		Kind:       "Node",
		Name:       backend.nodeManager.Name(),
		Namespace:  "",
	}
	recorder.Eventf(nodeRef, nil, v1.EventTypeWarning, "IPVSDeprecation", "StartKubeProxy", message)

	nodeIPs := backend.nodeManager.NodeIPs()
	localDetectors := proxyutil.GetLocalTrafficDetectors(ctx, backend.config, backend.nodeManager)

	if len(backend.ipts) == 2 {
		proxier, err = newDualStackProxier(
			ctx,
			backend.config,
			backend.ipts,
			backend.ipvs,
			backend.ipset,
			localDetectors,
			backend.nodeManager.Name(),
			nodeIPs,
			recorder,
			healthzServer,
		)
	} else {
		primaryIPFamily := backend.nodeManager.PrimaryIPFamily()

		proxier, err = newProxier(
			ctx,
			backend.config,
			primaryIPFamily,
			backend.ipts[primaryIPFamily],
			backend.ipvs,
			backend.ipset,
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

// Cleanup cleans up state left behind by a previous run of the Backend, either because
// the user is switching backends, or because they ran --cleanup. (It *does not* get
// called for a given Backend when restarting in the same mode.) If force is true, then it
// should clean up everything, unconditionally. Otherwise, it should only clean up state
// that is guaranteed to not interfere with the current backend according to config. The
// return value indicates whether any errors occurred. (Unlike the other methods, this
// *does not* require that Init() has been called.)
func (backend *Backend) Cleanup(ctx context.Context, config *proxyconfigapi.KubeProxyConfiguration, force bool) bool {
	// Don't clean up our iptables rules if kube-proxy is starting in iptables mode,
	// because the ipvs and iptables backends use some of the same chain names, and we
	// don't want to accidentally clean up the iptables backend's iptables rules. (In
	// theory we could clean up just the IPVS stuff, but for historical reasons, we
	// don't bother trying.)
	if config.Mode == proxyconfigapi.ProxyModeIPTables && !force {
		return false
	}

	return cleanupLeftovers(ctx)
}
