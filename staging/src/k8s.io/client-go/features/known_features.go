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

package features

import (
	"k8s.io/apimachinery/pkg/util/version"
)

// Every feature gate should have an entry here following this template:
//
// // owner: @username
// // alpha: v1.4
// MyFeature featuregate.Feature = "MyFeature"
//
// Feature gates should be listed in alphabetical, case-sensitive
// (upper before any lower case character) order. This reduces the risk
// of code conflicts because changes are more likely to be scattered
// across the file.
const (
	// owner: @michaelasp
	//
	// Allow the client to process events atomically rather than a stream of
	// events for items popped off the FIFO.
	AtomicFIFO Feature = "AtomicFIFO"

	// owner: @atif1996
	// beta: v1.38
	//
	// If enabled, the wait before retrying a request that was rejected with a
	// Retry-After header (the larger of Retry-After and the client's backoff) is
	// jittered by up to 10%, so clients rejected together do not retry together.
	ClientRetryAfterJitter Feature = "ClientRetryAfterJitter"

	// owner: @yt2985
	// beta: 1.36
	//
	// If enabled, allows clients to gracefully handle Certificate Authority (CA)
	// rotations without dropping connections or requiring a restart.
	ClientsAllowCARotation Feature = "ClientsAllowCARotation"

	// owner: @benluddy
	// kep: https://kep.k8s.io/4222
	// alpha: 1.32
	//
	// If disabled, clients configured to accept "application/cbor" will instead accept
	// "application/json" with the same relative preference, and clients configured to write
	// "application/cbor" or "application/apply-patch+cbor" will instead write
	// "application/json" or "application/apply-patch+yaml", respectively.
	ClientsAllowCBOR Feature = "ClientsAllowCBOR"

	// owner: @mborsz
	// beta: v1.38
	//
	// If enabled, setting rest.Config.MinConnectionPoolSize or transport.Config.MinConnectionPoolSize
	// greater than 1 make clients spread requests across a pool of independent transports.
	// Disabling it restores a single shared transport per config.
	ClientsAllowConnectionPool Feature = "ClientsAllowConnectionPool"

	// owner: @mborsz
	// beta: v1.38
	//
	// If enabled, a connection pool (see ClientsAllowConnectionPool) sends a request through
	// another member when the member it picked fails to connect to the server.
	ClientsAllowConnectionPoolFailureAvoidance Feature = "ClientsAllowConnectionPoolFailureAvoidance"

	// owner: @enj
	// beta: v1.36
	//
	// If enabled, the client-go TLS transport cache uses weak pointers to allow
	// garbage collection of unused transports, preventing unbounded cache growth.
	ClientsAllowTLSCacheGC Feature = "ClientsAllowTLSCacheGC"

	// owner: @benluddy
	// kep: https://kep.k8s.io/4222
	// alpha: 1.32
	//
	// If enabled, and only if ClientsAllowCBOR is also enabled, the default request content
	// type (if not explicitly configured) and the dynamic client's request content type both
	// become "application/cbor" instead of "application/json". The default content type for
	// apply patch requests becomes "application/apply-patch+cbor" instead of
	// "application/apply-patch+yaml".
	ClientsPreferCBOR Feature = "ClientsPreferCBOR"

	// owner: @hoskeri
	//
	// If enabled, the exec credential plugin will attempt to decode a metav1.Status
	// from the plugin's stdout when it fails with a non-zero exit code.
	ExecPluginStatusError Feature = "ExecPluginStatusError"

	// owner: @deads2k
	// beta: v1.33
	//
	// Refactor informers to deliver watch stream events in order instead of out of order.
	InOrderInformers Feature = "InOrderInformers"

	// owner: @yue9944882
	// beta: v1.35
	//
	// Allow InOrderInformer to process incoming events in batches to expedite the process rate.
	InOrderInformersBatchProcess Feature = "InOrderInformersBatchProcess"

	// owner: @enj, @michaelasp
	// alpha: v1.30
	// GA: v1.35
	InformerResourceVersion Feature = "InformerResourceVersion"

	// owner: @yongruilin
	// kep: https://kep.k8s.io/5958
	// alpha: v1.38
	//
	// If enabled, clients configured with DropManagedFields opt out of receiving
	// metadata.managedFields in responses.
	ManagedFieldsOptOutClient Feature = "ManagedFieldsOptOutClient"

	// owner: @michaelasp
	// beta: v1.36
	//
	// Allow the FIFO to unlock while processing items to allow other goroutines to add items to the queue.
	UnlockWhileProcessingFIFO Feature = "UnlockWhileProcessingFIFO"

	// owner: @p0lyn0mial
	// beta: v1.30
	// GA: v1.38
	//
	// Allow the client to get a stream of individual items instead of chunking from the server.
	WatchListClient Feature = "WatchListClient"

	// beta: v1.38
	//
	// Decode objects in WatchList responses concurrently while preserving event order.
	WatchListClientConcurrentDecoding Feature = "WatchListClientConcurrentDecoding"
)

// defaultVersionedKubernetesFeatureGates consists of all known Kubernetes-specific feature keys.
//
// To add a new feature, define a key for it above and add it here.
// After registering with the binary, the features are, by default, controllable using environment variables.
// For more details, please see envVarFeatureGates implementation.
var defaultVersionedKubernetesFeatureGates = map[Feature]VersionedSpecs{
	AtomicFIFO: {
		{Version: version.MustParse("1.36"), Default: true, PreRelease: Beta},
		{Version: version.MustParse("1.39"), Default: true, PreRelease: GA, LockToDefault: true},
	},
	ClientRetryAfterJitter: {
		{Version: version.MustParse("1.38"), Default: true, PreRelease: Beta},
	},
	ClientsAllowCARotation: {
		{Version: version.MustParse("1.36"), Default: true, PreRelease: Beta},
	},
	ClientsAllowCBOR: {
		{Version: version.MustParse("1.32"), Default: false, PreRelease: Alpha},
	},
	ClientsAllowConnectionPool: {
		{Version: version.MustParse("1.38"), Default: true, PreRelease: Beta},
	},
	ClientsAllowConnectionPoolFailureAvoidance: {
		{Version: version.MustParse("1.38"), Default: true, PreRelease: Beta},
	},
	ClientsAllowTLSCacheGC: {
		{Version: version.MustParse("1.36"), Default: true, PreRelease: Beta},
	},
	ClientsPreferCBOR: {
		{Version: version.MustParse("1.32"), Default: false, PreRelease: Alpha},
	},
	ExecPluginStatusError: {
		{Version: version.MustParse("1.39"), Default: true, PreRelease: Beta},
	},
	InOrderInformers: {
		{Version: version.MustParse("1.33"), Default: true, PreRelease: Beta},
		{Version: version.MustParse("1.36"), Default: true, PreRelease: GA, LockToDefault: true},
	},
	InOrderInformersBatchProcess: {
		{Version: version.MustParse("1.35"), Default: true, PreRelease: Beta},
	},
	InformerResourceVersion: {
		{Version: version.MustParse("1.30"), Default: false, PreRelease: Alpha},
		{Version: version.MustParse("1.35"), Default: true, PreRelease: GA},
	},
	ManagedFieldsOptOutClient: {
		{Version: version.MustParse("1.38"), Default: false, PreRelease: Alpha},
	},
	UnlockWhileProcessingFIFO: {
		{Version: version.MustParse("1.36"), Default: true, PreRelease: Beta},
	},
	WatchListClient: {
		{Version: version.MustParse("1.30"), Default: false, PreRelease: Beta},
		{Version: version.MustParse("1.35"), Default: true, PreRelease: Beta},
		{Version: version.MustParse("1.38"), Default: true, PreRelease: GA, LockToDefault: true},
	},
	WatchListClientConcurrentDecoding: {
		{Version: version.MustParse("1.38"), Default: true, PreRelease: Beta},
	},
}
