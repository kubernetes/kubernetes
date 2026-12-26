/*
Copyright 2015 The Kubernetes Authors.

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

package proxy

import (
	"context"
	"fmt"

	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/tools/events"
	proxyconfigapi "k8s.io/kubernetes/pkg/proxy/apis/config"
	"k8s.io/kubernetes/pkg/proxy/config"
	"k8s.io/kubernetes/pkg/proxy/healthcheck"
	"k8s.io/kubernetes/pkg/proxy/nodemanager"
)

// Backend represents an entire proxy backend (e.g., nftables, winkernel).
type Backend interface {
	// ApplyDefaults applies backend-specific config defaults
	ApplyDefaults(ctx context.Context, config *proxyconfigapi.KubeProxyConfiguration) error

	// Init initializes the selected backend, and confirms that the backend can run on
	// this node with this config.
	Init(ctx context.Context, config *proxyconfigapi.KubeProxyConfiguration, nodeManager nodemanager.NodeManager) error

	// IPFamilySupport indicates whether this backend, running on this host, can
	// support single-stack IPv4, single-stack IPv6, and/or dual stack. (Assumes
	// Init() has been called.)
	IPFamilySupport() (ipv4Supported, ipv6Supported, dualStackSupported bool)

	// PrivilegedInit performs any host initialization steps that require full root
	// privileges, *if they have not already been performed*. When using
	// `--init-only`, this will be called first from a privileged kube-proxy process,
	// and then a second time from an unprivileged kube-proxy process; the second call
	// must not return an error if the first call correctly initialized everything.
	// (Assumes Init() has been called.)
	PrivilegedInit(ctx context.Context, initOnly bool) error

	// NewProxier creates the proxy.Proxier for a Backend. (Assumes Init() has been
	// called.)
	NewProxier(ctx context.Context, recorder events.EventRecorder, healthzServer *healthcheck.ProxyHealthServer) (Proxier, error)

	// Cleanup cleans up state left behind by a previous run of the Backend, either
	// because the user is switching backends, or because they ran --cleanup. If force
	// is true, then it should clean up everything, unconditionally. Otherwise, it
	// should only clean up state that is guaranteed to not interfere with the current
	// backend according to config. The return value indicates whether any errors
	// occurred. (Unlike the other methods, this *does not* require that Init() has
	// been called.)
	Cleanup(ctx context.Context, config *proxyconfigapi.KubeProxyConfiguration, force bool) bool
}

// Backends gives the set of available backends
var Backends = map[proxyconfigapi.ProxyMode]Backend{}

// Proxier is the interface to a specific proxy implementation. A Backend may wrap one or
// more Proxiers.
type Proxier interface {
	config.EndpointSliceHandler
	config.ServiceHandler
	config.NodeTopologyHandler
	config.ServiceCIDRHandler

	// Sync immediately synchronizes the Proxier's current state to proxy rules.
	Sync()
	// SyncLoop runs periodic work.
	// This is expected to run as a goroutine or as the main loop of the app.
	// It does not return.
	SyncLoop()
}

// ServicePortName carries a namespace + name + portname.  This is the unique
// identifier for a load-balanced service.
type ServicePortName struct {
	types.NamespacedName
	Port     string
	Protocol v1.Protocol
}

func (spn ServicePortName) String() string {
	return fmt.Sprintf("%s%s", spn.NamespacedName.String(), fmtPortName(spn.Port))
}

func fmtPortName(in string) string {
	if in == "" {
		return ""
	}
	return fmt.Sprintf(":%s", in)
}

// ServiceEndpoint is used to identify a service and one of its endpoint pair.
type ServiceEndpoint struct {
	Endpoint        string
	ServicePortName ServicePortName
}
