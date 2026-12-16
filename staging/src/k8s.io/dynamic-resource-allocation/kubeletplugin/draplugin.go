/*
Copyright 2022 The Kubernetes Authors.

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

package kubeletplugin

import (
	"context"
	"crypto/sha256"
	"encoding/base64"
	"errors"
	"fmt"
	"maps"
	"net"
	"os"
	"path"
	"path/filepath"
	"slices"
	"sync"

	"google.golang.org/grpc"
	"k8s.io/klog/v2"

	"go.etcd.io/etcd/client/pkg/v3/fileutil"
	resourceapi "k8s.io/api/resource/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes"
	cgoresource "k8s.io/client-go/kubernetes/typed/resource/v1"
	metadatav1alpha1 "k8s.io/dynamic-resource-allocation/api/metadata/v1alpha1"
	metadatav1beta1 "k8s.io/dynamic-resource-allocation/api/metadata/v1beta1"
	draclient "k8s.io/dynamic-resource-allocation/client"
	"k8s.io/dynamic-resource-allocation/resourceclaim"
	"k8s.io/dynamic-resource-allocation/resourceslice"
	drahealthv1 "k8s.io/kubelet/pkg/apis/dra-health/v1"
	drahealthv1alpha1 "k8s.io/kubelet/pkg/apis/dra-health/v1alpha1"
	drapbv1 "k8s.io/kubelet/pkg/apis/dra/v1"
	drapbv1beta1 "k8s.io/kubelet/pkg/apis/dra/v1beta1"
	registerapi "k8s.io/kubelet/pkg/apis/pluginregistration/v1"
)

const (
	// KubeletPluginsDir is the default directory for [PluginDataDirectoryPath].
	KubeletPluginsDir = "/var/lib/kubelet/plugins"
	// KubeletRegistryDir is the default for [RegistrarDirectoryPath]
	KubeletRegistryDir = "/var/lib/kubelet/plugins_registry"

	// unixPathMax is the size of the AF_UNIX sun_path field on Linux.
	unixPathMax = 108

	// rollingUpdateUIDHashBytes is how much of the SHA-256 digest of a pod UID
	// is base64-encoded when the full UID does not fit in a rolling-update socket
	// path. 8 bytes (64 bits) is ample for node-local uniqueness during rolling
	// updates.
	rollingUpdateUIDHashBytes = 8

	// rollingUpdateRegistrarSocketHashBytes is how much of the SHA-256 digest
	// of (driver name, pod UID) is base64-encoded into the shortest rolling-update
	// registration socket basename. 16 bytes (128 bits) is ample for
	// node-local uniqueness while keeping AF_UNIX paths under typical limits.
	rollingUpdateRegistrarSocketHashBytes = 16
)

// RollingUpdateRegistrarSocketFile returns a kubelet plugin registration socket
// basename for rolling updates. The full path path.Join(registryDir, basename)
// must be shorter than unixPathMax bytes to leave room for the terminating NUL.
//
// The basename is chosen in order of preference:
//  1. <driver name>-<pod UID>-reg.sock
//  2. <driver name>-<base64(SHA-256(pod UID)[:8])>-reg.sock
//  3. dra-<base64(SHA-256(driver name, NUL, pod UID)[:16])>-reg.sock
func RollingUpdateRegistrarSocketFile(registryDir, driverName string, podUID types.UID) string {
	uid := string(podUID)
	uidHash := sha256Sum(uid)
	driverUIDHash := sha256Sum(driverName + "\x00" + uid)
	candidates := []string{
		driverName + "-" + uid + "-reg.sock",
		driverName + "-" + base64.RawURLEncoding.EncodeToString(uidHash[:rollingUpdateUIDHashBytes]) + "-reg.sock",
		"dra-" + base64.RawURLEncoding.EncodeToString(driverUIDHash[:rollingUpdateRegistrarSocketHashBytes]) + "-reg.sock",
	}
	for _, basename := range candidates {
		if len(path.Join(registryDir, basename)) < unixPathMax {
			return basename
		}
	}
	return candidates[len(candidates)-1]
}

// rollingUpdatePluginSocketFile returns the automatic DRA service socket
// basename for rolling updates. Keep the pod UID visible when possible. The
// fallback omits the ".sock" suffix so that the shortened basename also fits
// with the longest valid driver name under the default plugin directory.
func rollingUpdatePluginSocketFile(pluginDir string, podUID types.UID) string {
	uid := string(podUID)
	basename := "dra-" + uid + ".sock"
	if len(path.Join(pluginDir, basename)) < unixPathMax {
		return basename
	}

	uidHash := sha256Sum(uid)
	return "dra-" + base64.RawURLEncoding.EncodeToString(uidHash[:rollingUpdateUIDHashBytes])
}

func sha256Sum(data string) [32]byte {
	return sha256.Sum256([]byte(data))
}

// DRAPlugin is the interface that needs to be implemented by a DRA driver to
// use this helper package. The helper package then implements the gRPC
// interface expected by the kubelet by wrapping the DRAPlugin implementation.
type DRAPlugin interface {
	// PrepareResourceClaims is called to prepare all resources allocated
	// for the given ResourceClaims. This is used to implement
	// the gRPC NodePrepareResources call.
	//
	// It gets called with the complete list of claims handled by this DRA driver
	// that are needed by some pod. In contrast to the gRPC call, the helper has
	// already retrieved the actual ResourceClaim objects.
	//
	// In addition to that, the helper also:
	// - verifies that all claims are really allocated
	// - increments a numeric counter for each call and
	//   adds its value to a per-context logger with "requestID" as key
	// - adds the method name with "method" as key to that logger
	// - logs the gRPC call and response (configurable with GRPCVerbosity)
	// - serializes all gRPC calls unless the driver explicitly opted out of that
	//
	// This call must be idempotent because the kubelet might have to ask
	// for preparation multiple times, for example if it gets restarted.
	// DRA drivers can rely on it being called after a node reboot
	// and before the kubelet restarts application pods, so this call is
	// a good place to verify that everything is really ready.
	//
	// A DRA driver should verify that all devices listed in a
	// [resourceapi.DeviceRequestAllocationResult] are not already in use
	// for some other ResourceClaim. Kubernetes tries very hard to ensure
	// that, but if something went wrong, then the DRA driver is the last
	// line of defense against using the same device for two different
	// unrelated workloads. Real-world scenarios in which this can occur:
	//   - Pod force-deletion (such as via kubectl delete pod --force --grace-period=0)
	//   - Node loss
	// In these cases, the control-plane record can be removed immediately while
	// node-level teardown runs asynchronously. This can lead to a race condition
	// where a replacement pod's claim is prepared before the previous container
	// has fully stopped. Because Kubernetes cannot guarantee exclusive device
	// handoff in this scenario, the DRA driver must enforce idempotence and device
	// exclusivity to prevent concurrent preparation.
	//
	// If an error is returned, the result is ignored. Otherwise the result
	// must have exactly one entry for each claim, identified by the UID of
	// the corresponding ResourceClaim. For each claim, preparation
	// can be either successful (no error set in the per-ResourceClaim PrepareResult)
	// or can be reported as failed.
	//
	// It is possible to create the CDI spec files which define the CDI devices
	// on-the-fly in PrepareResourceClaims. UnprepareResourceClaims then can
	// remove them. Container runtimes may cache CDI specs but must reload
	// files in case of a cache miss. To avoid false cache hits, the unique
	// name in the CDI device ID should not be reused. A DRA driver can use
	// the claim UID for it.
	PrepareResourceClaims(ctx context.Context, claims []*resourceapi.ResourceClaim) (result map[types.UID]PrepareResult, err error)

	// UnprepareResourceClaims must undo whatever work PrepareResourceClaims did.
	//
	// At the time when this gets called, the original ResourceClaims may have
	// been deleted already. They also don't get cached by the kubelet. Therefore
	// parameters for each ResourcClaim are only the UID, namespace and name.
	// It is the responsibility of the DRA driver to cache whatever additional
	// information it might need about prepared resources.
	//
	// The DRA driver cannot assume that the matching PrepareResourceClaims
	// call was handled by the same process:
	// - The driver might have been restarted in the meantime.
	// - [RollingUpdate], if enabled, can lead to PrepareResourceClaims being
	//   called in one driver instance and UnprepareResourceClaims in another.
	//
	// This call must be idempotent because the kubelet might have to ask
	// for un-preparation multiple times, for example if it gets restarted.
	// Therefore it is not an error if this gets called for a ResourceClaim
	// which is not currently prepared.
	//
	// As with PrepareResourceClaims, the helper takes care of logging
	// and serialization.
	//
	// The conventions for returning one overall error and several per-ResourceClaim
	// errors are the same as in PrepareResourceClaims. In particular, all claims
	// must have an entry in the response, even if that entry is nil.
	UnprepareResourceClaims(ctx context.Context, claims []NamespacedObject) (result map[types.UID]error, err error)

	// HandleError gets called for errors encountered in the background,
	// for example while publishing ResourceSlices.
	// See [resourceslice.Options.ErrorHandler] for details on that.
	//
	// The recommended implementation is to log with
	// runtime.HandleErrorWithContext(ctx, err, msg) (from
	// k8s.io/apimachinery/pkg/util/runtime.HandleErrorWithContext)
	// and then to exit the process if the error is fatal.
	// Ideally the process should shut down gracefully, which can be
	// achieved by canceling the main context of the DRA driver.
	// HandleError may call [Helper.PublishResources] to replace the
	// resources. It must not call [Helper.Stop], which may wait for
	// HandleError to return.
	//
	// Fatal errors can be distinguished from recoverable errors via
	//    errors.Is(err, kubeletplugin.ErrRecoverable)
	//
	// This is a mandatory method because drivers should check for errors
	// which won't get resolved by retrying and then fail or change the
	// slices that they are trying to publish:
	// - dropped fields (see [resourceslice.DroppedFieldsError])
	// - validation errors (see [apierrors.IsInvalid])
	HandleError(ctx context.Context, err error, msg string)

	// WatchHealthStatus reports the health of the driver's devices to the
	// kubelet. Send an initial [DeviceHealthReport] covering all devices,
	// then a new report whenever the health of a device changes, until ctx
	// is canceled; then return nil. The method may be called again after a
	// previous call returned, for example when the kubelet reconnects.
	//
	// The kubelet reports a device's health as unknown when it was not
	// refreshed within the device's [DeviceHealth.HealthCheckTimeout]
	// (30 seconds by default), so re-send reports within that window even
	// when nothing changed. Reports may also cover a subset of devices,
	// see [DeviceHealthReport].
	//
	// Sending must not block indefinitely when ctx is canceled:
	//
	//	select {
	//	case <-ctx.Done():
	//		return nil
	//	case reports <- report:
	//	}
	//
	// A driver which does not support health reporting must return
	// [ErrHealthNotSupported] promptly without sending anything, or turn
	// the service off entirely with the [HealthService] option, in which
	// case WatchHealthStatus is never called.
	WatchHealthStatus(ctx context.Context, reports chan<- DeviceHealthReport) error
}

// ErrRecoverable distinguishes recoverable errors from those errors which are fatal
// and should cause the process to exit. Use with:
//
//	errors.Is(err, ErrRecoverable)
var ErrRecoverable = errors.New("recoverable error")

type recoverableError struct {
	error
}

var _ error = recoverableError{}

func (err recoverableError) Is(other error) bool { return other == ErrRecoverable }
func (err recoverableError) Unwrap() error       { return err.error }

// PrepareResult contains the result of preparing one particular ResourceClaim.
type PrepareResult struct {
	// Err, if non-nil, describes a problem that occurred while preparing
	// the ResourceClaim. The devices are then ignored and the kubelet will
	// try to prepare the ResourceClaim again later.
	Err error

	// Devices contains the IDs of CDI devices associated with specific requests
	// in a ResourceClaim. Those IDs will be passed on to the container runtime
	// by the kubelet.
	//
	// The empty slice is also valid.
	Devices []Device
}

// Device provides the CDI device IDs for one request in a ResourceClaim.
type Device struct {
	// Requests lists the names of requests or subrequests in the
	// ResourceClaim that this device is associated with. The subrequest
	// name may be included here, but it is also okay to just return
	// the request name.
	//
	// A DRA driver can get this string from the Request field in
	// [resourceapi.DeviceRequestAllocationResult], which includes the
	// subrequest name if there is one.
	//
	// If empty, the device is associated with all requests.
	Requests []string

	// PoolName identifies the DRA driver's pool which contains the device.
	// Must not be empty.
	PoolName string

	// DeviceName identifies the device inside that pool.
	// Must not be empty.
	DeviceName string

	// CDIDeviceIDs lists all CDI devices associated with this DRA device.
	// Each ID must be of the form "<vendor ID>/<class>=<unique name>".
	// May be empty.
	CDIDeviceIDs []string

	// ShareID identifes the device share.
	// May be empty.
	ShareID *types.UID

	// Metadata contains driver-specific device attributes and network data
	// to expose to workloads via CDI bind-mounted JSON files.
	//
	// This field is ignored unless [EnableDeviceMetadata] enables support.
	// If that support is enabled and this field is set, then the attributes
	// and network data are included immediately. If nil, the driver can
	// populate them later via [Helper.UpdateRequestMetadata] before the
	// pod starts (e.g., from an NRI hook after CNI).
	Metadata *DeviceMetadata
}

// DeviceMetadata contains device attributes and network data to expose to
// workloads via the metadata file (see [EnableDeviceMetadata]).
//
// As a best practice, drivers should include all attributes that are published
// in the ResourceSlice for the device, so that the same information is
// available to workloads at runtime. This includes but is not limited to PCI
// bus IDs, mdev UUIDs, hardware model names, and firmware versions. Drivers
// may also include additional attributes that are only relevant at runtime and
// not published in the ResourceSlice. For network devices, populate
// NetworkData with interface names, IP addresses, and hardware addresses
// assigned after CNI runs.
type DeviceMetadata struct {
	// Attributes contains device attributes in the same format as
	// [resourceapi.Device.Attributes] in a ResourceSlice. Keys follow the
	// [resourceapi.QualifiedName] conventions: unqualified names (e.g.,
	// "model") are assumed to belong to the driver's domain, while
	// third-party or well-known attributes use a domain prefix (e.g.,
	// "resource.kubernetes.io/pciBusID"). Each value must have exactly one
	// field set (StringValue, IntValue, BoolValue, or VersionValue).
	Attributes map[string]resourceapi.DeviceAttribute

	// NetworkData contains network-specific device information such as
	// interface name, IP addresses, and hardware address. Typically
	// populated by network DRA plugins (e.g., SR-IOV, DPDK) from an NRI
	// hook after CNI assigns the network configuration.
	NetworkData *resourceapi.NetworkDeviceData
}

// Option implements the functional options pattern for Start.
type Option func(o *options) error

// DriverName defines the driver name for the dynamic resource allocation driver.
// Must be set. Must be a DNS subdomain and should end with a DNS domain
// owned by the vendor of the driver. It should use only lower case characters.
func DriverName(driverName string) Option {
	return func(o *options) error {
		o.driverName = driverName
		return nil
	}
}

// GRPCVerbosity sets the verbosity for logging gRPC calls.
// Default is 6, which includes gRPC calls and their responses.
// A negative value disables logging.
func GRPCVerbosity(level int) Option {
	return func(o *options) error {
		o.grpcVerbosity = level
		return nil
	}
}

// RegistrarDirectoryPath sets the path to the directory where the kubelet
// expects to find registration sockets of plugins. Typically this is
// /var/lib/kubelet/plugins_registry with /var/lib/kubelet being the kubelet's
// data directory.
//
// This is also the default. Some Kubernetes clusters may use a different data directory.
// This path must be the same inside and outside of the driver's container.
// The directory must exist.
func RegistrarDirectoryPath(path string) Option {
	return func(o *options) error {
		o.pluginRegistrationEndpoint.dir = path
		return nil
	}
}

// RegistrarSocketFilename sets the name of the socket inside the directory where
// the kubelet watches for registration sockets (see RegistrarDirectoryPath).
//
// Usually DRA drivers should not need this option. It is provided to
// support updates from an installation which used an older release of
// of the helper code.
//
// The default is <driver name>-reg.sock. When rolling updates are enabled,
// the basename is chosen so the full path under [RegistrarDirectoryPath]
// fits within AF_UNIX length limits, preferring names that keep the driver
// name visible (see [RollingUpdateRegistrarSocketFile]).
//
// This option and [RollingUpdate] are mutually exclusive.
func RegistrarSocketFilename(name string) Option {
	return func(o *options) error {
		o.pluginRegistrationEndpoint.file = name
		return nil
	}
}

// RegistrarListener configures how to create the registrar socket.
// The default is to remove the file if it exists and to then
// create a socket.
//
// This is used in Kubernetes for end-to-end testing. The default should
// be fine for DRA drivers.
func RegistrarListener(listen func(ctx context.Context, path string) (net.Listener, error)) Option {
	return func(o *options) error {
		o.pluginRegistrationEndpoint.listenFunc = listen
		return nil
	}
}

// PluginDataDirectoryPath sets the path where the DRA driver creates the
// "dra.sock" socket that the kubelet connects to for the DRA-specific gRPC calls.
// It is also used to coordinate between different Pods when using rolling
// updates. It must not be shared with other kubelet plugins.
//
// The default is /var/lib/kubelet/plugins/<driver name>. This directory
// does not need to be inside the kubelet data directory, as long as
// the kubelet can access it.
//
// This path must be the same inside and outside of the driver's container.
// The directory must exist.
func PluginDataDirectoryPath(path string) Option {
	return func(o *options) error {
		o.pluginDataDirectoryPath = path
		return nil
	}
}

// PluginSocket sets the name of the socket inside the directory where
// the DRA driver creates the socket for the DRA gRPC calls. This is used
// by the kubelet to connect to the DRA plugin.
//
// This is meant for testing. Normal DRA drivers should not use this and
// instead rely on the automatic handling of the name.
func PluginSocket(name string) Option {
	return func(o *options) error {
		o.pluginSocket = name
		return nil
	}
}

// PluginListener configures how to create the DRA service socket.
// The default is to remove the file if it exists and to then
// create a socket.
//
// This is used in Kubernetes for end-to-end testing. The default should
// be fine for DRA drivers.
func PluginListener(listen func(ctx context.Context, path string) (net.Listener, error)) Option {
	return func(o *options) error {
		o.draEndpointListen = listen
		return nil
	}
}

// RollingUpdate can be used to enable support for running two plugin instances
// in parallel while a newer instance replaces the older. When enabled, both
// instances must share the same plugin data directory and driver name.
// They create different registration sockets (and DRA gRPC sockets) so the
// kubelet can connect to both at the same time. Automatic socket basenames are
// shortened when necessary to keep the default paths within AF_UNIX limits
// (see [RollingUpdateRegistrarSocketFile] for registration socket naming).
//
// There is no guarantee which of the two instances are used by kubelet.
// For example, it can happen that a claim gets prepared by one instance
// and then needs to be unprepared by the other. Kubelet then may fall back
// to the first one again for some other operation. In practice this means
// that each instance must be entirely stateless across method calls.
// Serialization (on by default, see [Serialize]) ensures that methods
// are serialized across all instances through file locking. The plugin
// implementation can load shared state from a file at the start
// of a call, execute and then store the updated shared state again.
//
// Passing a non-empty uid enables rolling updates, an empty uid disables it.
// The uid must be the pod UID. A DaemonSet can pass that into the driver container
// via the downward API (https://kubernetes.io/docs/concepts/workloads/pods/downward-api/#downwardapi-fieldRef).
//
// Because new instances cannot remove stale sockets of older instances,
// it is important that each pod shuts down cleanly: it must catch SIGINT/TERM
// and stop the helper instead of quitting immediately.
//
// This depends on support in the kubelet which was added in Kubernetes 1.33.
// Don't use this if it is not certain that the kubelet has that support!
//
// This option and [RegistrarSocketFilename] are mutually exclusive.
func RollingUpdate(uid types.UID) Option {
	return func(o *options) error {
		o.rollingUpdateUID = uid

		// TODO: ask the kubelet whether that pod is still running and
		// clean up leftover sockets?
		return nil
	}
}

// GRPCInterceptor is called for each incoming gRPC method call. This option
// may be used more than once and each interceptor will get called.
func GRPCInterceptor(interceptor grpc.UnaryServerInterceptor) Option {
	return func(o *options) error {
		o.unaryInterceptors = append(o.unaryInterceptors, interceptor)
		return nil
	}
}

// GRPCStreamInterceptor is called for each gRPC streaming method call. This option
// may be used more than once and each interceptor will get called.
func GRPCStreamInterceptor(interceptor grpc.StreamServerInterceptor) Option {
	return func(o *options) error {
		o.streamInterceptors = append(o.streamInterceptors, interceptor)
		return nil
	}
}

// NodeV1beta1 explicitly chooses whether the DRA gRPC API v1beta1
// gets enabled. True by default.
//
// This is used in Kubernetes for end-to-end testing. The default should
// be fine for DRA drivers.
func NodeV1beta1(enabled bool) Option {
	return func(o *options) error {
		o.nodeV1beta1 = enabled
		return nil
	}
}

// NodeV1 explicitly chooses whether the DRA gRPC API v1
// gets enabled. True by default.
//
// This is used in Kubernetes for end-to-end testing. The default should
// be fine for DRA drivers.
func NodeV1(enabled bool) Option {
	return func(o *options) error {
		o.nodeV1 = enabled
		return nil
	}
}

// KubeClient grants the plugin access to the API server. This is needed
// for syncing ResourceSlice objects. It's the responsibility of the DRA driver
// developer to ensure that this client has permission to read, write,
// patch and list such objects. It also needs permission to read node objects.
// Ideally, a validating admission policy should be used to limit write
// access to ResourceSlices which belong to the node.
func KubeClient(kubeClient kubernetes.Interface) Option {
	return func(o *options) error {
		o.kubeClient = kubeClient
		return nil
	}
}

// NodeName tells the plugin on which node it is running. This is needed for
// syncing ResourceSlice objects.
func NodeName(nodeName string) Option {
	return func(o *options) error {
		o.nodeName = nodeName
		return nil
	}
}

// NodeUID tells the plugin the UID of the v1.Node object. This is used
// when syncing ResourceSlice objects, but doesn't have to be used. If
// not supplied, the controller will look up the object once.
func NodeUID(nodeUID types.UID) Option {
	return func(o *options) error {
		o.nodeUID = nodeUID
		return nil
	}
}

// Serialize overrides whether the helper serializes the prepare and unprepare
// calls. The default is to serialize.
//
// A DRA driver can opt out of that to speed up parallel processing, but then
// must handle concurrency itself.
func Serialize(enabled bool) Option {
	return func(o *options) error {
		o.serialize = enabled
		return nil
	}
}

// FlockDir changes where lock files are created and locked. A lock file
// is needed when serializing gRPC calls and rolling updates are enabled.
// The directory must exist and be reserved for exclusive use by the
// driver. The default is the plugin data directory.
func FlockDirectoryPath(path string) Option {
	return func(o *options) error {
		o.flockDirectoryPath = path
		return nil
	}
}

// RegistrationService controls whether the kubelet plugin gRPC service
// is started. It's on by default. This is meant for testing, normal
// DRA drivers should use the default.
func RegistrationService(enabled bool) Option {
	return func(o *options) error {
		o.registrationService = enabled
		return nil
	}
}

// DRAService controls whether the DRA gRPC service
// is started. It's on by default. This is meant for testing, normal
// DRA drivers should use the default.
func DRAService(enabled bool) Option {
	return func(o *options) error {
		o.draService = enabled
		return nil
	}
}

// HealthService controls whether the optional DRAResourceHealth gRPC service
// is advertised to the kubelet and served. It's on by default.
//
// Disabling it allows a driver to implement [DRAPlugin.WatchHealthStatus] but
// turn off device health reporting, for example behind its own configuration
// flag. When disabled, the kubelet does not subscribe to health updates and
// [DRAPlugin.WatchHealthStatus] is never called.
func HealthService(enabled bool) Option {
	return func(o *options) error {
		o.healthService = enabled
		return nil
	}
}

// HealthV1 explicitly chooses whether the DRAResourceHealth gRPC API
// v1 gets enabled. True by default. Only has an effect when the health
// service itself is enabled (see [HealthService]).
//
// This is used in Kubernetes for end-to-end testing. The default should
// be fine for DRA drivers.
func HealthV1(enabled bool) Option {
	return func(o *options) error {
		o.healthV1 = enabled
		return nil
	}
}

// HealthV1alpha1 chooses whether the DRAResourceHealth gRPC API v1alpha1
// gets served in addition to v1. True by default, so that kubelets from
// releases where only v1alpha1 existed (1.36 and older) can consume device
// health. Only has an effect when the health service itself is enabled
// (see [HealthService]).
//
// This is used in Kubernetes for end-to-end testing. The default should
// be fine for DRA drivers.
//
// TODO(harche): remove this option and the v1alpha1 serving support in the
// 1.40 era, when kubelet 1.36 is no longer within the supported version skew.
func HealthV1alpha1(enabled bool) Option {
	return func(o *options) error {
		o.healthV1alpha1 = enabled
		return nil
	}
}

// ReconcilePoolWithName limits reconciliation to slices with Spec.Pool.Name
// equal to name.
//
// If set, the controller enqueues only ResourceSlices with a matching
// Spec.Pool.Name and does not set Spec.NodeName (even for Node owners).
// This enables node-owned slices that remain cluster-visible via
// NodeSelector or AllNodes.
//
// Other pools passed to [Helper.PublishResources] are reported through
// [DRAPlugin.HandleError] and are not published. If the resources do not
// have the pool with this name, its ResourceSlices get deleted.
//
// Beware that this has a performance impact on the cluster
// because all nodes have to receive all ResourceSlices of
// the driver. Without this option, each node only receives
// its own ResourceSlices.
//
// Empty means the default behavior.
func ReconcilePoolWithName(name string) Option {
	return func(o *options) error {
		o.reconcilePoolWithName = name
		return nil
	}
}

// ValidateQualifiedNames enables or disables rejecting attribute and capacity
// names that are redundantly qualified with the driver's own domain (e.g.
// "<driverName>/foo" instead of just "foo"). See
// [resourceslice.Options.ValidateQualifiedNames] for details.
//
// Enabled by default.
func ValidateQualifiedNames(enabled bool) Option {
	return func(o *options) error {
		o.validateQualifiedNames = &enabled
		return nil
	}
}

// EnableDeviceMetadata enables the device metadata feature. When enabled,
// the framework writes a metadata file per request under the plugin data
// directory and a CDI spec per request under the CDI directory (see
// [CDIDirectory]) that bind-mounts the metadata file read-only into containers
// at /var/run/kubernetes.io/dra-device-attributes/{claimName}/{requestName}/metadata.json.
//
// Each metadata file is a JSON stream: the same data encoded once per
// configured API version (newest first). A consumer reads through the stream
// and uses the first object whose apiVersion it understands, similar to how
// clients negotiate API versions with the API server.
//
// When enabled, the version(s) used for encoding the metadata must be
// specified explicitly:
//   - At least the latest version must be used.
//   - Older versions may be used. This can be useful to support
//     consumers that haven't been updated yet to support the latest
//     version.
//   - Versions are written in the order listed here.
//
// At the moment, []schema.GroupVersion{metadatav1beta1.SchemeGroupVersion}
// is the latest version, from k8s.io/dynamic-resource-allocation/api/metadata/v1beta1.
// When the feature graduates to GA, DRA drivers have to be updated to include
// the v1 version in their EnableDeviceMetadata call or they will encounter a runtime
// error when the versions are validated during startup.
//
// The latest version is intentionally not exported as a variable in this
// package because then a DRA driver using only it would become incompatible to
// older consumers when that variable gets bumped to the next version and the
// DRA driver updates the package. This would only show up when explicitly
// testing with an older consumer.
func EnableDeviceMetadata(enabled bool, versions []schema.GroupVersion) Option {
	return func(o *options) error {
		o.enableDeviceMetadata = enabled
		o.metadataVersions = versions
		return nil
	}
}

// CDIDirectory sets the directory where the framework writes CDI spec files
// for the device metadata feature. Each file is named
// {driverName}_metadata_{claimUID}_{requestName}.json and contains a CDI
// spec that bind-mounts the corresponding metadata JSON file into containers.
// The container runtime must be configured to discover CDI specs from this
// directory.
//
// The default is /var/run/cdi. This option has no effect unless
// [EnableDeviceMetadata] is also set to true.
func CDIDirectory(path string) Option {
	return func(o *options) error {
		o.cdiDir = path
		return nil
	}
}

// MetadataFileOperations allows callers to override how the metadata writer
// performs filesystem operations. This is used by E2E tests that need to
// proxy file I/O into a remote node (e.g. via PodDirIO on kind clusters).
//
// Any nil field is defaulted to the corresponding os / filepath function.
type MetadataFileOperations struct {
	WriteFile func(name string, data []byte, perm os.FileMode) error
	ReadFile  func(name string) ([]byte, error)
	MkdirAll  func(path string, perm os.FileMode) error
	RemoveAll func(path string) error
	Remove    func(path string) error
	Glob      func(pattern string) ([]string, error)
}

func defaultMetadataFileOperations(ops MetadataFileOperations) MetadataFileOperations {
	if ops.WriteFile == nil {
		ops.WriteFile = writeFileAtomically
	}
	if ops.ReadFile == nil {
		ops.ReadFile = os.ReadFile
	}
	if ops.MkdirAll == nil {
		ops.MkdirAll = os.MkdirAll
	}
	if ops.RemoveAll == nil {
		ops.RemoveAll = os.RemoveAll
	}
	if ops.Remove == nil {
		ops.Remove = os.Remove
	}
	if ops.Glob == nil {
		ops.Glob = filepath.Glob
	}
	return ops
}

func writeFileAtomically(name string, data []byte, perm os.FileMode) error {
	dir := filepath.Dir(name)
	tmp, err := os.CreateTemp(dir, "."+filepath.Base(name)+".*.tmp")
	if err != nil {
		return err
	}

	tmpName := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpName)
		}
	}()

	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Chmod(perm); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmpName, name); err != nil {
		return err
	}
	if err := syncDir(dir); err != nil {
		return err
	}
	cleanup = false
	return nil
}

func syncDir(dir string) error {
	f, err := os.Open(dir)
	if err != nil {
		return err
	}
	if err := f.Sync(); err != nil {
		return errors.Join(err, f.Close())
	}
	return f.Close()
}

// MetadataFileOps overrides the filesystem operations used by the metadata
// writer. This is intended for testing environments where the process running
// the kubelet plugin helper does not share a filesystem with the node
// (e.g. E2E tests on kind clusters).
//
// This option has no effect unless [EnableDeviceMetadata] is also set to true.
func MetadataFileOps(ops MetadataFileOperations) Option {
	return func(o *options) error {
		o.metadataFileOps = ops
		return nil
	}
}

type options struct {
	logger                     klog.Logger
	grpcVerbosity              int
	driverName                 string
	nodeName                   string
	nodeUID                    types.UID
	pluginRegistrationEndpoint endpoint
	pluginDataDirectoryPath    string // The directory where the plugin socket is created.
	pluginSocket               string // The socket name for the DRA gRPC service.
	rollingUpdateUID           types.UID
	draEndpointListen          func(ctx context.Context, path string) (net.Listener, error)
	unaryInterceptors          []grpc.UnaryServerInterceptor
	streamInterceptors         []grpc.StreamServerInterceptor
	kubeClient                 kubernetes.Interface
	serialize                  bool
	flockDirectoryPath         string
	nodeV1beta1                bool
	nodeV1                     bool
	registrationService        bool
	draService                 bool
	healthService              bool
	healthV1alpha1             bool
	healthV1                   bool
	reconcilePoolWithName      string
	validateQualifiedNames     *bool
	enableDeviceMetadata       bool
	metadataVersions           []schema.GroupVersion
	cdiDir                     string
	metadataFileOps            MetadataFileOperations
}

// Helper combines the kubelet registration service and the DRA node plugin
// service and implements them by calling a [DRAPlugin] implementation.
type Helper struct {
	// backgroundCtx is for activities that are started later.
	backgroundCtx context.Context
	// cancel cancels the backgroundCtx.
	cancel                 func(cause error)
	wg                     sync.WaitGroup
	registrar              *nodeRegistrar
	pluginServer           *grpcServer
	plugin                 DRAPlugin
	driverName             string
	nodeName               string
	nodeUID                types.UID
	kubeClient             kubernetes.Interface
	resourceClient         cgoresource.ResourceV1Interface
	serialize              bool
	grpcMutex              sync.Mutex
	grpcLockFilePath       string
	reconcilePoolWithName  string
	validateQualifiedNames *bool
	metadataWriter         *metadataWriter

	// Information about resource publishing changes concurrently and thus
	// must be protected by the mutex. The controller gets started only
	// if needed.
	mutex                   sync.Mutex
	resourceSliceController *resourceslice.Controller
}

// Start sets up all enabled gRPC servers (by default, one for registration,
// one for the DRA node client) and implements them by calling a [DRAPlugin]
// implementation.
//
// The context and/or DRAPlugin.Stop can be used to stop all background activity.
// Stop also blocks. A logger can be stored in the context to add values or
// a name to all log entries.
//
// [KubeClient] and [DriverName] options are mandatory.
// If the plugin will be used to publish resources, [NodeName]
// is also mandatory.
func Start(ctx context.Context, plugin DRAPlugin, opts ...Option) (result *Helper, finalErr error) {
	logger := klog.FromContext(ctx)
	o := options{
		logger:        klog.Background(),
		grpcVerbosity: 6, // Logs requests and responses, which can be large.
		serialize:     true,
		nodeV1beta1:   true,
		nodeV1:        true,
		pluginRegistrationEndpoint: endpoint{
			dir: KubeletRegistryDir,
		},
		draService:          true,
		registrationService: true,
		healthService:       true,
		healthV1:            true,
		healthV1alpha1:      true,
	}
	for _, option := range opts {
		if err := option(&o); err != nil {
			return nil, err
		}
	}

	if o.driverName == "" {
		return nil, errors.New("driver name must be set")
	}
	if o.kubeClient == nil {
		return nil, errors.New("Kubernetes client must be set")
	}
	if o.rollingUpdateUID != "" && o.pluginRegistrationEndpoint.file != "" {
		return nil, errors.New("rolling updates and explicit registration socket filename are mutually exclusive")
	}
	if o.pluginRegistrationEndpoint.file == "" {
		if o.rollingUpdateUID != "" {
			o.pluginRegistrationEndpoint.file = RollingUpdateRegistrarSocketFile(o.pluginRegistrationEndpoint.dir, o.driverName, o.rollingUpdateUID)
		} else {
			o.pluginRegistrationEndpoint.file = o.driverName + "-reg.sock"
		}
	}
	if o.pluginDataDirectoryPath == "" {
		o.pluginDataDirectoryPath = path.Join(KubeletPluginsDir, o.driverName)
	}
	if o.pluginSocket == "" {
		if o.rollingUpdateUID != "" {
			o.pluginSocket = rollingUpdatePluginSocketFile(o.pluginDataDirectoryPath, o.rollingUpdateUID)
		} else {
			o.pluginSocket = "dra.sock" // "dra" is hard-coded. The directory is unique, so we get a unique full path also without the UID.
		}
	}

	d := &Helper{
		driverName:             o.driverName,
		nodeName:               o.nodeName,
		nodeUID:                o.nodeUID,
		kubeClient:             o.kubeClient,
		resourceClient:         draclient.New(o.kubeClient),
		serialize:              o.serialize,
		plugin:                 plugin,
		reconcilePoolWithName:  o.reconcilePoolWithName,
		validateQualifiedNames: o.validateQualifiedNames,
	}
	if o.rollingUpdateUID != "" {
		dir := o.pluginDataDirectoryPath
		if o.flockDirectoryPath != "" {
			dir = o.flockDirectoryPath
		}
		// Enable file locking, required for concurrently running pods.
		d.grpcLockFilePath = path.Join(dir, "serialize.lock")
	}
	if o.enableDeviceMetadata {
		cdiDir := o.cdiDir
		if cdiDir == "" {
			cdiDir = DefaultCDIDir
		}
		versions := o.metadataVersions
		if len(versions) == 0 {
			return nil, errors.New("metadata versions must be explicitly selected in EnableDeviceMetadata, none chosen")
		}
		haveLatest := false
		for _, version := range versions {
			switch version {
			case metadatav1beta1.SchemeGroupVersion:
				haveLatest = true
			case metadatav1alpha1.SchemeGroupVersion:
			// TODO: when removing this version, enable this error:
			// return nil, fmt.Errorf(`metadata version "metadata.resource.k8s.io/v1alpha1" is no longer supported`)
			default:
				return nil, fmt.Errorf("metadata version %q is not supported", version)
			}
		}
		if !haveLatest {
			return nil, fmt.Errorf("the latest metadata version is %s (= metadatav1beta1.SchemeGroupVersion) and must be enabled explicitly", metadatav1beta1.SchemeGroupVersion)
		}
		mw, err := newMetadataWriter(o.driverName, o.pluginDataDirectoryPath, cdiDir, versions, defaultMetadataFileOperations(o.metadataFileOps))
		if err != nil {
			return nil, fmt.Errorf("initialize device metadata: %w", err)
		}
		d.metadataWriter = mw
	}

	// Stop calls cancel and therefore both cancellation
	// and Stop cause goroutines to stop.
	ctx, cancel := context.WithCancelCause(ctx)
	d.backgroundCtx, d.cancel = ctx, cancel
	logger.V(3).Info("Starting")
	d.wg.Add(1)
	go func() {
		defer d.wg.Done()
		defer logger.V(3).Info("Stopping")
		<-ctx.Done()
	}()

	// Clean up if we don't finish succcessfully.
	defer func() {
		if r := recover(); r != nil {
			d.Stop()
			panic(r)
		}
		if finalErr != nil {
			d.Stop()
		}
	}()

	var supportedServices []string
	if o.nodeV1 {
		supportedServices = append(supportedServices, drapbv1.DRAPluginService)
	}
	if o.nodeV1beta1 {
		supportedServices = append(supportedServices, drapbv1beta1.DRAPluginService)
	}
	// The health service is an add-on: without at least one DRA gRPC API
	// version the kubelet cannot use the driver, so fail fast before
	// advertising anything else.
	if len(supportedServices) == 0 {
		return nil, errors.New("no supported DRA gRPC API is implemented and enabled")
	}
	// Advertise the DRAResourceHealth service unless turned off with
	// HealthService(false). Drivers implement the version-neutral
	// [DRAPlugin.WatchHealthStatus] method; the helper serves both the newest
	// (v1) gRPC API and the older v1alpha1 API (via a conversion wrapper)
	// so the kubelet can pick the most recent version it supports. This enables
	// graceful migration of DRA drivers across health API versions without
	// requiring source changes in the driver.
	//
	// A driver which does not support health reporting returns
	// ErrHealthNotSupported from WatchHealthStatus; the helper then fails the
	// kubelet's stream with Unimplemented, which tells the kubelet to stop
	// watching.
	//
	// Advertisement is intentionally independent of o.draService: in split
	// deployments the registrar instance (DRAService(false)) advertises
	// services which a separate service instance provides on the shared
	// endpoint.
	if o.healthService {
		if o.healthV1 {
			logger.V(5).Info("advertising v1.DRAResourceHealth gRPC service")
			supportedServices = append(supportedServices, drahealthv1.DRAResourceHealthService)
		}
		if o.healthV1alpha1 {
			logger.V(5).Info("advertising v1alpha1.DRAResourceHealth gRPC service")
			supportedServices = append(supportedServices, drahealthv1alpha1.DRAResourceHealthService)
		}
	}
	draEndpoint := endpoint{
		dir:        o.pluginDataDirectoryPath,
		file:       o.pluginSocket,
		listenFunc: o.draEndpointListen,
	}

	if o.draService {
		// Run the node plugin gRPC server first to ensure that it is ready.
		pluginServer, err := startGRPCServer(
			klog.LoggerWithName(logger, "dra"),
			o.grpcVerbosity,
			o.unaryInterceptors,
			o.streamInterceptors,
			draEndpoint,
			func(ctx context.Context, err error) { // This error handler is REQUIRED
				plugin.HandleError(ctx, err, "DRA gRPC server failed")
			},
			func(grpcServer *grpc.Server) {
				if o.nodeV1 {
					logger.V(5).Info("registering v1.DRAPlugin gRPC service")
					drapbv1.RegisterDRAPluginServer(grpcServer, &nodePluginImplementation{Helper: d})
				}

				if o.nodeV1beta1 {
					logger.V(5).Info("registering v1beta1.DRAPlugin gRPC service")
					drapbv1beta1.RegisterDRAPluginServer(grpcServer, drapbv1beta1.V1ServerWrapper{DRAPluginServer: &nodePluginImplementation{Helper: d}})
				}

				if o.healthService {
					// The helper implements the versioned gRPC servers itself
					// by calling the driver's version-neutral WatchHealthStatus.
					healthServer := &healthServerBridge{plugin: d.plugin}
					if o.healthV1 {
						logger.V(5).Info("registering v1.DRAResourceHealth gRPC service")
						drahealthv1.RegisterDRAResourceHealthServer(grpcServer, healthServer)
					}
					if o.healthV1alpha1 {
						// Also serve the older v1alpha1 API by converting
						// the v1 responses on the fly.
						logger.V(5).Info("registering v1alpha1.DRAResourceHealth gRPC service")
						drahealthv1alpha1.RegisterDRAResourceHealthServer(grpcServer, drahealthv1.V1ServerWrapper{Server: healthServer})
					}
				}
			},
		)
		if err != nil {
			return nil, fmt.Errorf("start DRA service: %w", err)
		}
		d.pluginServer = pluginServer
	}

	if o.registrationService {
		// Now make it available to kubelet.
		registrar, err := startRegistrar(
			klog.LoggerWithName(logger, "registrar"),
			o.grpcVerbosity,
			o.unaryInterceptors,
			o.streamInterceptors,
			o.driverName,
			supportedServices,
			draEndpoint.path(),
			o.pluginRegistrationEndpoint,
			func(ctx context.Context, err error) {
				plugin.HandleError(ctx, err, "registrar gRPC server failed")
			},
		)
		if err != nil {
			return nil, fmt.Errorf("start registrar: %w", err)
		}
		d.registrar = registrar
	}

	// startGRPCServer and startRegistrar don't implement cancellation
	// themselves, we add that for both here.
	d.wg.Add(1)
	go func() {
		defer d.wg.Done()
		<-ctx.Done()

		// Time to stop.
		d.pluginServer.stop()
		d.registrar.stop()

		// d.resourceSliceController is set concurrently. Stop waits for
		// HandleError, which may call PublishResources and lock d.mutex.
		d.mutex.Lock()
		controller := d.resourceSliceController
		d.mutex.Unlock()
		controller.Stop()
	}()

	return d, nil
}

// Stop ensures that all spawned goroutines are stopped and frees resources.
func (d *Helper) Stop() {
	if d == nil {
		return
	}
	d.cancel(errors.New("DRA plugin was stopped"))
	// Wait for goroutines in Start to clean up and exit.
	d.wg.Wait()
}

// PublishResources may be called one or more times to publish
// resource information in ResourceSlice objects. If it never gets
// called, then the kubelet plugin does not manage any ResourceSlice
// objects.
//
// Note that the order of slices in the provided resources
// is significant: ResourceSlices start with a name prefix based on
// their index, and the allocator uses this order to prioritize allocation
// (first-fit). Also, upgrading to this naming from an older
// version using random names without the index at the beginning will
// cause existing slices to be recreated.
// The name prefix follows the scheme:
// [index encoded as base16 string]-[driver name]-[owner name (if not nil)]-
// See [resourceslice.Pool.Slices] for more details.
//
// Pools are sorted first so that pools with devices which have binding
// conditions are tried last, then by name. So the name can also be used to
// indicate preference when a driver publishes more than one pool.
//
// PublishResources does not block, so it might still take a while
// after it returns before all information is actually written
// to the API server.
//
// It is the responsibility of the caller to ensure that the pools and
// slices described in the driver resources parameters are valid
// according to the restrictions defined in the resource.k8s.io API.
//
// Invalid ResourceSlices will be rejected by the apiserver during
// publishing, which happens asynchronously and thus does not
// get returned as error here. The only error returned here is
// when publishing was not set up properly, for example missing
// [KubeClient] or [NodeName] options.
//
// The caller may modify the resources after this call returns.
func (d *Helper) PublishResources(_ context.Context, resources resourceslice.DriverResources) error {
	if d.nodeName == "" {
		return errors.New("no NodeName was set to publish resources")
	}

	d.mutex.Lock()
	defer d.mutex.Unlock()

	owner := resourceslice.Owner{
		APIVersion: "v1",
		Kind:       "Node",
		Name:       d.nodeName,
		UID:        d.nodeUID, // Optional, will be determined by controller if empty.
	}
	driverResources := &resourceslice.DriverResources{
		Pools: resources.Pools,
	}

	if d.resourceSliceController == nil {
		// Start publishing the information. The controller is using
		// our background context, not the one passed into this
		// function, and thus is connected to the lifecycle of the
		// plugin.
		controllerCtx := d.backgroundCtx
		controllerLogger := klog.FromContext(controllerCtx)
		controllerLogger = klog.LoggerWithName(controllerLogger, "ResourceSlice controller")
		controllerCtx = klog.NewContext(controllerCtx, controllerLogger)
		var err error
		if d.resourceSliceController, err = resourceslice.StartController(controllerCtx,
			resourceslice.Options{
				DriverName: d.driverName,
				KubeClient: d.kubeClient,
				Owner:      &owner,
				Resources:  driverResources,
				ErrorHandler: func(ctx context.Context, err error, msg string) {
					// ResourceSlice publishing errors like dropped fields or
					// invalid spec are not going to get resolved by retrying,
					// but neither is restarting the process going to help
					// -> all errors are recoverable.
					d.plugin.HandleError(ctx, recoverableError{error: err}, msg)
				},
				ReconcilePoolWithName:  d.reconcilePoolWithName,
				ValidateQualifiedNames: d.validateQualifiedNames,
			}); err != nil {
			return fmt.Errorf("start ResourceSlice controller: %w", err)
		}
	} else {
		// Inform running controller about new information.
		d.resourceSliceController.Update(driverResources)
	}

	return nil
}

// RegistrationStatus returns the result of registration, nil if none received yet.
func (d *Helper) RegistrationStatus() *registerapi.RegistrationStatus {
	if d.registrar == nil {
		return nil
	}
	return d.registrar.status.Load()
}

// SetGetInfoError configures the registration server to make
// GetInfo calls return the specified error.
// To restore normal behavior, call SetGetInfoError(nil).
func (d *Helper) SetGetInfoError(err error) {
	d.registrar.setGetInfoError(err)
}

// SetNotifyRegistrationStatusError configures the registration server
// to make NotifyRegistrationStatus calls return the specified error.
// To restore normal behavior, call SetNotifyRegistrationStatusError(nil).
func (d *Helper) SetNotifyRegistrationStatusError(err error) {
	d.registrar.setNotifyRegistrationStatusError(err)
}

// serializeGRPCIfEnabled locks a mutex if serialization is enabled.
// Either way it returns a method that the caller must invoke
// via defer.
func (d *Helper) serializeGRPCIfEnabled() (func(), error) {
	if !d.serialize {
		return func() {}, nil
	}

	// If rolling updates are enabled, we cannot do only in-memory locking.
	// We must use file locking.
	if d.grpcLockFilePath != "" {
		file, err := fileutil.LockFile(d.grpcLockFilePath, os.O_RDWR|os.O_CREATE, 0666)
		if err != nil {
			return nil, fmt.Errorf("lock file: %w", err)
		}
		return func() {
			_ = file.Close()
		}, nil
	}

	d.grpcMutex.Lock()
	return d.grpcMutex.Unlock, nil
}

// nodePluginImplementation is a thin wrapper around the helper instance.
// It prevents polluting the public API with these implementation details.
type nodePluginImplementation struct {
	*Helper
	drapbv1.UnsafeDRAPluginServer
}

// NodePrepareResources implements [drapbv1.NodePrepareResources].
func (d *nodePluginImplementation) NodePrepareResources(ctx context.Context, req *drapbv1.NodePrepareResourcesRequest) (*drapbv1.NodePrepareResourcesResponse, error) {
	// Do slow API calls before serializing.
	claims, err := d.getResourceClaims(ctx, req.Claims)
	if err != nil {
		return nil, fmt.Errorf("get resource claims: %w", err)
	}

	unlock, err := d.serializeGRPCIfEnabled()
	if err != nil {
		return nil, fmt.Errorf("serialize gRPC: %w", err)
	}
	defer unlock()

	result, err := d.plugin.PrepareResourceClaims(ctx, claims)
	if err != nil {
		return nil, fmt.Errorf("prepare resource claims: %w", err)
	}

	// Write device metadata files and collect CDI device IDs to inject.
	// metadataCDIIDs[claimUID][requestName] = cdiDeviceID
	var metadataCDIIDs map[types.UID]map[string]string
	if d.metadataWriter != nil {
		metadataCDIIDs = make(map[types.UID]map[string]string)
		claimsByUID := make(map[types.UID]*resourceapi.ResourceClaim, len(claims))
		for _, c := range claims {
			claimsByUID[c.UID] = c
		}
		for uid, claimResult := range result {
			if claimResult.Err != nil {
				continue
			}
			claim := claimsByUID[uid]
			if claim == nil {
				continue
			}
			ids, err := d.metadataWriter.processPreparedClaim(claim, claimResult.Devices)
			if err != nil {
				klog.FromContext(ctx).Error(err, "Failed to write device metadata", "claim", klog.KObj(claim))
				continue
			}
			metadataCDIIDs[uid] = ids
		}
	}

	resp := &drapbv1.NodePrepareResourcesResponse{Claims: map[string]*drapbv1.NodePrepareResourceResponse{}}
	for uid, claimResult := range result {
		resp.Claims[string(uid)] = &drapbv1.NodePrepareResourceResponse{
			Error:   errorString(claimResult.Err),
			Devices: buildPreparedDevices(claimResult.Devices, metadataCDIIDs[uid]),
		}
	}
	return resp, nil
}

func buildPreparedDevices(preparedDevices []Device, metadataIDs map[string]string) []*drapbv1.Device {
	var devices []*drapbv1.Device
	var firstEmptyReqDevice *Device
	injectedRequests := make(map[string]bool)
	for i := range preparedDevices {
		dev := preparedDevices[i]
		if firstEmptyReqDevice == nil && len(dev.Requests) == 0 {
			firstEmptyReqDevice = &preparedDevices[i]
		}
		device := &drapbv1.Device{
			RequestNames: stripSubrequestNames(dev.Requests),
			PoolName:     dev.PoolName,
			DeviceName:   dev.DeviceName,
			CdiDeviceIds: slices.Clone(dev.CDIDeviceIDs),
			ShareId:      (*string)(dev.ShareID),
		}
		// Inject metadata CDI device IDs into the first device
		// per request so the container runtime bind-mounts the
		// metadata file.
		for _, reqName := range device.RequestNames {
			if cdiID, exists := metadataIDs[reqName]; exists && !injectedRequests[reqName] {
				device.CdiDeviceIds = append(device.CdiDeviceIds, cdiID)
				injectedRequests[reqName] = true
			}
		}
		devices = append(devices, device)
	}
	// Devices with empty Requests apply to all requests of the claim.
	// Emit each remaining request's metadata CDI ID on a request-scoped
	// device entry so containers requesting a single request do not
	// receive metadata files belonging to other requests.
	if firstEmptyReqDevice != nil && len(metadataIDs) > len(injectedRequests) {
		for _, reqName := range slices.Sorted(maps.Keys(metadataIDs)) {
			if injectedRequests[reqName] {
				continue
			}
			devices = append(devices, &drapbv1.Device{
				RequestNames: []string{reqName},
				PoolName:     firstEmptyReqDevice.PoolName,
				DeviceName:   firstEmptyReqDevice.DeviceName,
				CdiDeviceIds: []string{metadataIDs[reqName]},
				ShareId:      (*string)(firstEmptyReqDevice.ShareID),
			})
		}
	}
	return devices
}

func errorString(err error) string {
	if err == nil {
		return ""
	}
	return err.Error()
}

func stripSubrequestNames(names []string) []string {
	stripped := make([]string, len(names))
	for i, name := range names {
		stripped[i] = resourceclaim.BaseRequestRef(name)
	}
	return stripped
}

func (d *nodePluginImplementation) getResourceClaims(ctx context.Context, claims []*drapbv1.Claim) ([]*resourceapi.ResourceClaim, error) {
	var resourceClaims []*resourceapi.ResourceClaim
	for _, claimReq := range claims {
		claim, err := d.resourceClient.ResourceClaims(claimReq.Namespace).Get(ctx, claimReq.Name, metav1.GetOptions{})
		if err != nil {
			return resourceClaims, fmt.Errorf("retrieve claim %s/%s: %w", claimReq.Namespace, claimReq.Name, err)
		}
		if claim.Status.Allocation == nil {
			return resourceClaims, fmt.Errorf("claim %s/%s not allocated", claimReq.Namespace, claimReq.Name)
		}
		if claim.UID != types.UID(claimReq.Uid) {
			return resourceClaims, fmt.Errorf("claim %s/%s got replaced", claimReq.Namespace, claimReq.Name)
		}
		resourceClaims = append(resourceClaims, claim)
	}
	return resourceClaims, nil
}

// NodeUnprepareResources implements [draapi.NodeUnprepareResources].
func (d *nodePluginImplementation) NodeUnprepareResources(ctx context.Context, req *drapbv1.NodeUnprepareResourcesRequest) (*drapbv1.NodeUnprepareResourcesResponse, error) {
	unlock, err := d.serializeGRPCIfEnabled()
	if err != nil {
		return nil, fmt.Errorf("serialize gRPC: %w", err)
	}
	defer unlock()

	claims := make([]NamespacedObject, 0, len(req.Claims))
	for _, claim := range req.Claims {
		claims = append(claims, NamespacedObject{UID: types.UID(claim.Uid), NamespacedName: types.NamespacedName{Name: claim.Name, Namespace: claim.Namespace}})
	}
	result, err := d.plugin.UnprepareResourceClaims(ctx, claims)
	if err != nil {
		return nil, fmt.Errorf("unprepare resource claims: %w", err)
	}

	// Clean up metadata files for successfully unprepared claims.
	if d.metadataWriter != nil {
		claimsByUID := make(map[types.UID]NamespacedObject, len(claims))
		for _, c := range claims {
			claimsByUID[c.UID] = c
		}
		for uid, claimErr := range result {
			if claimErr != nil {
				continue
			}
			c := claimsByUID[uid]
			if err := d.metadataWriter.cleanupClaim(c.Namespace, c.Name, uid); err != nil {
				result[uid] = fmt.Errorf("clean up device metadata: %w", err)
			}
		}
	}

	resp := &drapbv1.NodeUnprepareResourcesResponse{Claims: map[string]*drapbv1.NodeUnprepareResourceResponse{}}
	for uid, err := range result {
		resp.Claims[string(uid)] = &drapbv1.NodeUnprepareResourceResponse{
			Error: errorString(err),
		}
	}
	return resp, nil
}
