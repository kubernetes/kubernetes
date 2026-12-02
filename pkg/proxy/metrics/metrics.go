/*
Copyright 2017 The Kubernetes Authors.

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

package metrics

import (
	"strings"
	"sync"
	"time"

	v1 "k8s.io/api/core/v1"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/component-base/metrics"
	"k8s.io/component-base/metrics/legacyregistry"
	"k8s.io/kubernetes/pkg/features"
	kubeproxyconfig "k8s.io/kubernetes/pkg/proxy/apis/config"
)

const kubeProxySubsystem = "kubeproxy"

var (
	// SyncProxyRulesDurationSeconds is the latency of one round of kube-proxy syncing
	// proxy rules (counting both full and partial syncs).
	SyncProxyRulesDurationSeconds = metrics.NewHistogramVec(
		&metrics.HistogramOpts{
			Subsystem:      kubeProxySubsystem,
			Name:           "sync_proxy_rules_duration_seconds",
			Help:           "SyncProxyRules latency in seconds",
			Buckets:        metrics.ExponentialBuckets(0.001, 2, 15),
			StabilityLevel: metrics.ALPHA,
		},
		[]string{"ip_family"},
	)

	// SyncFullProxyRulesDurationSeconds is the latency of one round of full rule
	// syncing, in backends that have separate full and partial syncs.
	SyncFullProxyRulesDurationSeconds = metrics.NewHistogramVec(
		&metrics.HistogramOpts{
			Subsystem:      kubeProxySubsystem,
			Name:           "sync_full_proxy_rules_duration_seconds",
			Help:           "SyncProxyRules latency in seconds for full resyncs",
			Buckets:        metrics.ExponentialBuckets(0.001, 2, 15),
			StabilityLevel: metrics.ALPHA,
		},
		[]string{"ip_family"},
	)

	// SyncPartialProxyRulesDurationSeconds is the latency of one round of partial
	// rule syncing, in backends that have separate full and partial syncs.
	SyncPartialProxyRulesDurationSeconds = metrics.NewHistogramVec(
		&metrics.HistogramOpts{
			Subsystem:      kubeProxySubsystem,
			Name:           "sync_partial_proxy_rules_duration_seconds",
			Help:           "SyncProxyRules latency in seconds for partial resyncs",
			Buckets:        metrics.ExponentialBuckets(0.001, 2, 15),
			StabilityLevel: metrics.ALPHA,
		},
		[]string{"ip_family"},
	)

	// SyncProxyRulesLastQueuedTimestampSeconds is the last time a proxy sync was
	// requested. If this is much larger than SyncProxyRulesLastTimestampSeconds, then
	// something is hung.
	SyncProxyRulesLastQueuedTimestampSeconds = metrics.NewGaugeVec(
		&metrics.GaugeOpts{
			Subsystem:      kubeProxySubsystem,
			Name:           "sync_proxy_rules_last_queued_timestamp_seconds",
			Help:           "The last time a sync of proxy rules was queued",
			StabilityLevel: metrics.ALPHA,
		},
		[]string{"ip_family"},
	)

	// SyncProxyRulesLastTimestampSeconds is the last time a proxy sync succeeded.
	SyncProxyRulesLastTimestampSeconds = metrics.NewGaugeVec(
		&metrics.GaugeOpts{
			Subsystem:      kubeProxySubsystem,
			Name:           "sync_proxy_rules_last_timestamp_seconds",
			Help:           "The last time proxy rules were successfully synced",
			StabilityLevel: metrics.ALPHA,
		},
		[]string{"ip_family"},
	)

	// NetworkProgrammingDurationSeconds is the time it took to program the network -
	// from the time the service or pod has changed to the time the change was
	// propagated and the proper kube-proxy rules were synced. Exported for each
	// EndpointSlice object that was part of the rules sync. See
	// https://github.com/kubernetes/community/blob/master/sig-scalability/slos/network_programming_latency.md
	// Note that the metrics is partially based on the time exported by the endpoints
	// controller on the master machine. The measurement may be inaccurate if there is
	// a clock drift between the node and master machine.
	NetworkProgrammingDurationSeconds = metrics.NewHistogramVec(
		&metrics.HistogramOpts{
			Subsystem: kubeProxySubsystem,
			Name:      "network_programming_duration_seconds",
			Help:      "In Cluster Network Programming Latency in seconds",
			Buckets: metrics.MergeBuckets(
				metrics.LinearBuckets(0.25, 0.25, 2), // 0.25s, 0.50s
				metrics.LinearBuckets(1, 1, 59),      // 1s, 2s, 3s, ... 59s
				metrics.LinearBuckets(60, 5, 12),     // 60s, 65s, 70s, ... 115s
				metrics.LinearBuckets(120, 30, 7),    // 2min, 2.5min, 3min, ..., 5min
			),
			StabilityLevel: metrics.ALPHA,
		},
		[]string{"ip_family"},
	)

	// SyncProxyRulesEndpointChangesPending is the number of pending endpoint changes that
	// have not yet been synced to the proxy.
	SyncProxyRulesEndpointChangesPending = metrics.NewGauge(
		&metrics.GaugeOpts{
			Subsystem:      kubeProxySubsystem,
			Name:           "sync_proxy_rules_endpoint_changes_pending",
			Help:           "Pending proxy rules Endpoint changes",
			StabilityLevel: metrics.ALPHA,
		},
	)

	// SyncProxyRulesEndpointChangesTotal is the number of endpoint changes that the proxy
	// has seen.
	SyncProxyRulesEndpointChangesTotal = metrics.NewCounter(
		&metrics.CounterOpts{
			Subsystem:      kubeProxySubsystem,
			Name:           "sync_proxy_rules_endpoint_changes_total",
			Help:           "Cumulative proxy rules Endpoint changes",
			StabilityLevel: metrics.ALPHA,
		},
	)

	// SyncProxyRulesServiceChangesPending is the number of pending service changes that
	// have not yet been synced to the proxy.
	SyncProxyRulesServiceChangesPending = metrics.NewGauge(
		&metrics.GaugeOpts{
			Subsystem:      kubeProxySubsystem,
			Name:           "sync_proxy_rules_service_changes_pending",
			Help:           "Pending proxy rules Service changes",
			StabilityLevel: metrics.ALPHA,
		},
	)

	// SyncProxyRulesServiceChangesTotal is the number of service changes that the proxy has
	// seen.
	SyncProxyRulesServiceChangesTotal = metrics.NewCounter(
		&metrics.CounterOpts{
			Subsystem:      kubeProxySubsystem,
			Name:           "sync_proxy_rules_service_changes_total",
			Help:           "Cumulative proxy rules Service changes",
			StabilityLevel: metrics.ALPHA,
		},
	)

	// ProxyHealthzTotal is the number of returned HTTP Status for each
	// healthz probe.
	ProxyHealthzTotal = metrics.NewCounterVec(
		&metrics.CounterOpts{
			Subsystem:      kubeProxySubsystem,
			Name:           "proxy_healthz_total",
			Help:           "Cumulative proxy healthz HTTP status",
			StabilityLevel: metrics.ALPHA,
		},
		[]string{"code"},
	)

	// ProxyLivezTotal is the number of returned HTTP Status for each
	// livez probe.
	ProxyLivezTotal = metrics.NewCounterVec(
		&metrics.CounterOpts{
			Subsystem:      kubeProxySubsystem,
			Name:           "proxy_livez_total",
			Help:           "Cumulative proxy livez HTTP status",
			StabilityLevel: metrics.ALPHA,
		},
		[]string{"code"},
	)

	// SyncProxyRulesNoLocalEndpointsTotal is the total number of rules that do
	// not have an available endpoint. This can be caused by an internal
	// traffic policy with no available local workload.
	SyncProxyRulesNoLocalEndpointsTotal = metrics.NewGaugeVec(
		&metrics.GaugeOpts{
			Subsystem:      kubeProxySubsystem,
			Name:           "sync_proxy_rules_no_local_endpoints_total",
			Help:           "Number of services with a Local traffic policy and no endpoints",
			StabilityLevel: metrics.ALPHA,
		},
		[]string{"traffic_policy", "ip_family"},
	)

	// IPTables-specific metrics

	// iptablesCTStateInvalidDroppedPacketsDescription describe the metrics for the
	// number of packets dropped by iptables which were marked INVALID by conntrack.
	iptablesCTStateInvalidDroppedPacketsDescription = metrics.NewDesc(
		"kubeproxy_iptables_ct_state_invalid_dropped_packets_total",
		"Packets dropped by iptables to work around conntrack problems",
		nil, nil, metrics.ALPHA, "")
	IPTablesCTStateInvalidDroppedNFAcctCounter = "ct_state_invalid_dropped_pkts"

	// localhostNodePortsAcceptedPacketsDescription describe the metrics for the
	// number of packets accepted by iptables which were destined for nodeports on
	// loopback interface.
	localhostNodePortsAcceptedPacketsDescription = metrics.NewDesc(
		"kubeproxy_iptables_localhost_nodeports_accepted_packets_total",
		"Number of packets accepted on nodeports of loopback interface",
		nil, nil, metrics.ALPHA, "")
	LocalhostNodePortAcceptedNFAcctCounter = "localhost_nps_accepted_pkts"

	// SyncProxyRulesIPTablesRestoreFailuresTotal is the number of iptables restore
	// failures that the proxy has seen.
	SyncProxyRulesIPTablesRestoreFailuresTotal = metrics.NewCounterVec(
		&metrics.CounterOpts{
			Subsystem:      kubeProxySubsystem,
			Name:           "sync_proxy_rules_iptables_restore_failures_total",
			Help:           "Cumulative proxy iptables restore failures",
			StabilityLevel: metrics.ALPHA,
		},
		[]string{"ip_family"},
	)

	// SyncProxyRulesIPTablesPartialRestoreFailuresTotal is the number of iptables
	// *partial* restore failures (resulting in a fall back to a full restore) that
	// the proxy has seen.
	SyncProxyRulesIPTablesPartialRestoreFailuresTotal = metrics.NewCounterVec(
		&metrics.CounterOpts{
			Subsystem:      kubeProxySubsystem,
			Name:           "sync_proxy_rules_iptables_partial_restore_failures_total",
			Help:           "Cumulative proxy iptables partial restore failures",
			StabilityLevel: metrics.ALPHA,
		},
		[]string{"ip_family"},
	)

	// SyncProxyRulesIPTablesTotal is the total number of iptables rules that the iptables
	// proxy has installed.
	SyncProxyRulesIPTablesTotal = metrics.NewGaugeVec(
		&metrics.GaugeOpts{
			Subsystem:      kubeProxySubsystem,
			Name:           "sync_proxy_rules_iptables_total",
			Help:           "Total number of iptables rules owned by kube-proxy",
			StabilityLevel: metrics.ALPHA,
		},
		[]string{"table", "ip_family"},
	)

	// SyncProxyRulesIPTablesLast is the number of iptables rules that the iptables proxy
	// updated in the last sync.
	SyncProxyRulesIPTablesLast = metrics.NewGaugeVec(
		&metrics.GaugeOpts{
			Subsystem:      kubeProxySubsystem,
			Name:           "sync_proxy_rules_iptables_last",
			Help:           "Number of iptables rules written by kube-proxy in last sync",
			StabilityLevel: metrics.ALPHA,
		},
		[]string{"table", "ip_family"},
	)

	// NFTables-specific metrics

	// SyncProxyRulesNFTablesSyncFailuresTotal is the number of nftables sync failures
	// that the proxy has seen.
	SyncProxyRulesNFTablesSyncFailuresTotal = metrics.NewCounterVec(
		&metrics.CounterOpts{
			Subsystem:      kubeProxySubsystem,
			Name:           "sync_proxy_rules_nftables_sync_failures_total",
			Help:           "Cumulative proxy nftables sync failures",
			StabilityLevel: metrics.ALPHA,
		},
		[]string{"ip_family"},
	)

	// SyncProxyRulesNFTablesCleanupFailuresTotal is the number of nftables stale
	// chain cleanup failures that the proxy has seen.
	SyncProxyRulesNFTablesCleanupFailuresTotal = metrics.NewCounterVec(
		&metrics.CounterOpts{
			Subsystem:      kubeProxySubsystem,
			Name:           "sync_proxy_rules_nftables_cleanup_failures_total",
			Help:           "Cumulative proxy nftables cleanup failures",
			StabilityLevel: metrics.ALPHA,
		},
		[]string{"ip_family"},
	)

	// NFTablesLocalhostNodePortListeners is the number of active localhost NodePort
	// userspace proxy listeners currently bound by kube-proxy.
	NFTablesLocalhostNodePortListeners = metrics.NewGaugeVec(
		&metrics.GaugeOpts{
			Subsystem:      kubeProxySubsystem,
			Name:           "nftables_localhost_nodeport_listeners",
			Help:           "Number of active localhost NodePort userspace proxy listeners.",
			StabilityLevel: metrics.ALPHA,
		},
		[]string{"ip_family"},
	)

	// NFTablesLocalhostNodePortListenerCreationFailuresTotal is the number of times
	// kube-proxy failed to bind a localhost NodePort userspace proxy listener.
	NFTablesLocalhostNodePortListenerCreationFailuresTotal = metrics.NewCounterVec(
		&metrics.CounterOpts{
			Subsystem:      kubeProxySubsystem,
			Name:           "nftables_localhost_nodeport_listener_creation_failures_total",
			Help:           "Number of localhost NodePort userspace proxy listener creation failures.",
			StabilityLevel: metrics.ALPHA,
		},
		[]string{"ip_family"},
	)

	// localhostNodePortRejectedPacketsDescription describes the counter for packets
	// rejected on localhost NodePorts.
	localhostNodePortRejectedPacketsDescription = metrics.NewDesc(
		"kubeproxy_nftables_localhost_nodeport_rejected_packets_total",
		"Number of packets rejected for unhandled UDP/SCTP localhost NodePorts when TCP localhost NodePort proxying is enabled",
		[]string{"ip_family", "protocol"}, nil, metrics.ALPHA, "")

	// Winkernel-specific metrics

	// SyncProxyRulesWinKernelLBCreateFailuresTotal is the number of winkernel lb
	// create failures that the proxy has seen.
	SyncProxyRulesWinKernelLBCreateFailuresTotal = metrics.NewCounterVec(
		&metrics.CounterOpts{
			Subsystem:      kubeProxySubsystem,
			Name:           "sync_proxy_rules_winkernel_lb_create_failures_total",
			Help:           "Cumulative proxy winkernel lb create failures",
			StabilityLevel: metrics.ALPHA,
		},
		[]string{"ip_family", "lb_type", "error"},
	)

	// SyncProxyRulesWinKernelLBUpdateFailuresTotal is the number of winkernel lb
	// update failures that the proxy has seen.
	SyncProxyRulesWinKernelLBUpdateFailuresTotal = metrics.NewCounterVec(
		&metrics.CounterOpts{
			Subsystem:      kubeProxySubsystem,
			Name:           "sync_proxy_rules_winkernel_lb_update_failures_total",
			Help:           "Cumulative proxy winkernel lb update failures",
			StabilityLevel: metrics.ALPHA,
		},
		[]string{"ip_family", "lb_type", "error"},
	)

	// SyncProxyRulesWinKernelLBDeleteFailuresTotal is the number of winkernel lb
	// delete failures that the proxy has seen.
	SyncProxyRulesWinKernelLBDeleteFailuresTotal = metrics.NewCounterVec(
		&metrics.CounterOpts{
			Subsystem:      kubeProxySubsystem,
			Name:           "sync_proxy_rules_winkernel_lb_delete_failures_total",
			Help:           "Cumulative proxy winkernel lb delete failures",
			StabilityLevel: metrics.ALPHA,
		},
		[]string{"ip_family", "lb_type", "error"},
	)

	// Conntrack metrics

	// ConntrackReconcilerSyncDurationSeconds is the latency of one round of
	// kube-proxy conntrack flows reconciliation.
	ConntrackReconcilerSyncDurationSeconds = metrics.NewHistogramVec(
		&metrics.HistogramOpts{
			Subsystem:      kubeProxySubsystem,
			Name:           "conntrack_reconciler_sync_duration_seconds",
			Help:           "Conntrack reconciler sync latency in seconds",
			Buckets:        metrics.ExponentialBuckets(0.001, 2, 15),
			StabilityLevel: metrics.ALPHA,
		},
		[]string{"ip_family"},
	)

	// ConntrackReconcilerDeletedEntriesTotal is the number of entries deleted by
	// conntrack reconciler.
	ConntrackReconcilerDeletedEntriesTotal = metrics.NewCounterVec(
		&metrics.CounterOpts{
			Subsystem:      kubeProxySubsystem,
			Name:           "conntrack_reconciler_deleted_entries_total",
			Help:           "Cumulative conntrack flows deleted by conntrack reconciler",
			StabilityLevel: metrics.ALPHA,
		},
		[]string{"ip_family"},
	)
)

// LocalhostNodePortRejectedCounterName returns the name of the nftables named
// counter that the kube-proxy table increments for localhost NodePort packets
// rejected because their protocol is unsupported.
func LocalhostNodePortRejectedCounterName(protocol v1.Protocol) string {
	return "localhost-nodeport-rejected-" + strings.ToLower(string(protocol))
}

var registerMetricsOnce sync.Once

// RegisterMetrics registers kube-proxy metrics.
func RegisterMetrics(mode kubeproxyconfig.ProxyMode) {
	registerMetricsOnce.Do(func() {
		// Core kube-proxy metrics for all backends
		legacyregistry.MustRegister(SyncProxyRulesDurationSeconds)
		legacyregistry.MustRegister(SyncProxyRulesLastQueuedTimestampSeconds)
		legacyregistry.MustRegister(SyncProxyRulesLastTimestampSeconds)
		legacyregistry.MustRegister(SyncProxyRulesEndpointChangesPending)
		legacyregistry.MustRegister(SyncProxyRulesEndpointChangesTotal)
		legacyregistry.MustRegister(SyncProxyRulesServiceChangesPending)
		legacyregistry.MustRegister(SyncProxyRulesServiceChangesTotal)
		legacyregistry.MustRegister(ProxyHealthzTotal)
		legacyregistry.MustRegister(ProxyLivezTotal)

		// FIXME: winkernel does not implement these
		legacyregistry.MustRegister(NetworkProgrammingDurationSeconds)
		legacyregistry.MustRegister(SyncProxyRulesNoLocalEndpointsTotal)

		switch mode {
		case kubeproxyconfig.ProxyModeIPTables:
			iptablesCTStateInvalidDroppedMetricCollector := newNFAcctMetricCollector(IPTablesCTStateInvalidDroppedNFAcctCounter, iptablesCTStateInvalidDroppedPacketsDescription)
			if iptablesCTStateInvalidDroppedMetricCollector != nil {
				legacyregistry.CustomMustRegister(iptablesCTStateInvalidDroppedMetricCollector)
			}
			localhostNodePortsAcceptedMetricsCollector := newNFAcctMetricCollector(LocalhostNodePortAcceptedNFAcctCounter, localhostNodePortsAcceptedPacketsDescription)
			if localhostNodePortsAcceptedMetricsCollector != nil {
				legacyregistry.CustomMustRegister(localhostNodePortsAcceptedMetricsCollector)
			}
			legacyregistry.MustRegister(SyncFullProxyRulesDurationSeconds)
			legacyregistry.MustRegister(SyncPartialProxyRulesDurationSeconds)
			legacyregistry.MustRegister(SyncProxyRulesIPTablesRestoreFailuresTotal)
			legacyregistry.MustRegister(SyncProxyRulesIPTablesPartialRestoreFailuresTotal)
			legacyregistry.MustRegister(SyncProxyRulesIPTablesTotal)
			legacyregistry.MustRegister(SyncProxyRulesIPTablesLast)
			legacyregistry.MustRegister(ConntrackReconcilerSyncDurationSeconds)
			legacyregistry.MustRegister(ConntrackReconcilerDeletedEntriesTotal)

		case kubeproxyconfig.ProxyModeIPVS:
			legacyregistry.MustRegister(SyncProxyRulesIPTablesRestoreFailuresTotal)
			legacyregistry.MustRegister(ConntrackReconcilerSyncDurationSeconds)
			legacyregistry.MustRegister(ConntrackReconcilerDeletedEntriesTotal)

		case kubeproxyconfig.ProxyModeNFTables:
			legacyregistry.MustRegister(SyncFullProxyRulesDurationSeconds)
			legacyregistry.MustRegister(SyncPartialProxyRulesDurationSeconds)
			legacyregistry.MustRegister(SyncProxyRulesNFTablesSyncFailuresTotal)
			legacyregistry.MustRegister(SyncProxyRulesNFTablesCleanupFailuresTotal)
			if utilfeature.DefaultFeatureGate.Enabled(features.KubeProxyNFTablesLocalhostNodePorts) {
				legacyregistry.MustRegister(NFTablesLocalhostNodePortListeners)
				legacyregistry.MustRegister(NFTablesLocalhostNodePortListenerCreationFailuresTotal)
				rejectedCounters := make(map[string]string)
				for _, protocol := range []v1.Protocol{v1.ProtocolTCP, v1.ProtocolUDP, v1.ProtocolSCTP} {
					rejectedCounters[LocalhostNodePortRejectedCounterName(protocol)] = string(protocol)
				}
				if c := newNFTablesCounterMetricCollector(rejectedCounters, localhostNodePortRejectedPacketsDescription); c != nil {
					legacyregistry.CustomMustRegister(c)
				}
			}
			legacyregistry.MustRegister(ConntrackReconcilerSyncDurationSeconds)
			legacyregistry.MustRegister(ConntrackReconcilerDeletedEntriesTotal)

		case kubeproxyconfig.ProxyModeKernelspace:
			// Winkernel prometheus metrics.
			// Cardinality for SyncProxyRulesWinKernelLBCreateFailuresTotal, SyncProxyRulesWinKernelLBUpdateFailuresTotal, and SyncProxyRulesWinKernelLBDeleteFailuresTotal:
			// ip_family(2) x lb_type(5) x error(5) = 50 max; in practice much lower
			// since a proxier uses a single ip_family and most error/lb_type combos never fire.
			legacyregistry.MustRegister(SyncProxyRulesWinKernelLBCreateFailuresTotal)
			legacyregistry.MustRegister(SyncProxyRulesWinKernelLBUpdateFailuresTotal)
			legacyregistry.MustRegister(SyncProxyRulesWinKernelLBDeleteFailuresTotal)
		}
	})
}

// SinceInSeconds gets the time since the specified start in seconds.
func SinceInSeconds(start time.Time) float64 {
	return time.Since(start).Seconds()
}
