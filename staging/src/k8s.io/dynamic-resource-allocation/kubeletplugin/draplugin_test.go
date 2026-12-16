/*
Copyright The Kubernetes Authors.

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
	"errors"
	"net"
	"path"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	resourceapi "k8s.io/api/resource/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/validation"
	"k8s.io/client-go/kubernetes/fake"
	metadatav1beta1 "k8s.io/dynamic-resource-allocation/api/metadata/v1beta1"
	"k8s.io/dynamic-resource-allocation/resourceslice"
	drahealthv1 "k8s.io/kubelet/pkg/apis/dra-health/v1"
	drapbv1 "k8s.io/kubelet/pkg/apis/dra/v1"
	registerapi "k8s.io/kubelet/pkg/apis/pluginregistration/v1"
	"k8s.io/utils/ptr"
)

// stubPlugin implements the minimal [DRAPlugin] interface and opts out of
// health reporting by returning ErrHealthNotSupported.
type stubPlugin struct{}

func (s *stubPlugin) PrepareResourceClaims(ctx context.Context, claims []*resourceapi.ResourceClaim) (map[types.UID]PrepareResult, error) {
	return nil, nil
}

func (s *stubPlugin) UnprepareResourceClaims(ctx context.Context, claims []NamespacedObject) (map[types.UID]error, error) {
	return nil, nil
}

func (s *stubPlugin) HandleError(ctx context.Context, err error, msg string) {}

func (s *stubPlugin) WatchHealthStatus(ctx context.Context, reports chan<- DeviceHealthReport) error {
	return ErrHealthNotSupported
}

// healthPlugin is a [DRAPlugin] which supports health reporting by sending a
// fixed list of reports and then returning.
type healthPlugin struct {
	stubPlugin
	reports []DeviceHealthReport
}

func (p *healthPlugin) WatchHealthStatus(ctx context.Context, reports chan<- DeviceHealthReport) error {
	for _, r := range p.reports {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case reports <- r:
		}
	}
	return nil
}

// TestStartWithoutHealth ensures that a driver which opts out of health
// reporting starts cleanly.
func TestStartWithoutHealth(t *testing.T) {
	ctx := t.Context()
	helper, err := Start(ctx, &stubPlugin{},
		DriverName("test-driver"),
		KubeClient(fake.NewClientset()),
		// Don't start any sockets, this test only cares about the wiring.
		RegistrationService(false),
		DRAService(false),
	)
	require.NoError(t, err)
	helper.Stop()
}

// TestStartWithoutDRAAPI ensures that disabling all DRA gRPC API versions
// fails fast at Start instead of registering a driver which only advertises
// the health add-on and which the kubelet then cannot use.
func TestStartWithoutDRAAPI(t *testing.T) {
	ctx := t.Context()
	_, err := Start(ctx, &stubPlugin{},
		DriverName("test-driver"),
		KubeClient(fake.NewClientset()),
		RegistrationService(false),
		DRAService(false),
		NodeV1(false),
		NodeV1beta1(false),
	)
	require.ErrorContains(t, err, "no supported DRA gRPC API")
}

// republishPlugin reacts to an error by publishing again once the test
// releases it, like a driver that fixes its pools in HandleError.
type republishPlugin struct {
	stubPlugin
	helper    *Helper
	entered   chan struct{}
	release   chan struct{}
	published chan error
}

func (p *republishPlugin) HandleError(ctx context.Context, err error, msg string) {
	close(p.entered)
	<-p.release
	// Fail instead of deadlocking if the shutdown holds d.mutex.
	if !p.helper.mutex.TryLock() {
		p.published <- errors.New("shutdown holds d.mutex while it waits for HandleError")
		return
	}
	p.helper.mutex.Unlock()
	p.published <- p.helper.PublishResources(ctx, resourceslice.DriverResources{
		Pools: map[string]resourceslice.Pool{"pool": {Slices: []resourceslice.Slice{{}}}},
	})
}

// TestStopWhileHandleErrorPublishes ensures that Stop does not deadlock
// when HandleError calls PublishResources while the helper stops.
func TestStopWhileHandleErrorPublishes(t *testing.T) {
	synctest.Test(t, testStopWhileHandleErrorPublishes)
}

func testStopWhileHandleErrorPublishes(t *testing.T) {
	plugin := &republishPlugin{
		entered:   make(chan struct{}),
		release:   make(chan struct{}),
		published: make(chan error, 1),
	}
	helper, err := Start(t.Context(), plugin,
		DriverName("test-driver"),
		NodeName("node"),
		NodeUID("node-uid"),
		KubeClient(fake.NewClientset()),
		RegistrationService(false),
		DRAService(false),
		ReconcilePoolWithName("pool"),
	)
	require.NoError(t, err)
	plugin.helper = helper

	// The worker reports the other pool through HandleError.
	require.NoError(t, helper.PublishResources(t.Context(), resourceslice.DriverResources{
		Pools: map[string]resourceslice.Pool{"other-pool": {Slices: []resourceslice.Slice{{}}}},
	}))
	synctest.Wait()
	select {
	case <-plugin.entered:
	default:
		t.Fatal("HandleError was not called")
	}

	stopped := make(chan struct{})
	go func() {
		defer close(stopped)
		helper.Stop()
	}()
	// Let the shutdown run until it waits for the worker in HandleError.
	synctest.Wait()
	select {
	case <-stopped:
		t.Error("Stop returned before HandleError")
	default:
	}
	close(plugin.release)
	<-stopped
	require.NoError(t, <-plugin.published)
}

func TestRollingUpdatePluginSocketPathLength(t *testing.T) {
	podUID := types.UID("11111111-2222-3333-4444-555555555555")
	for _, tc := range []struct {
		name            string
		driverName      string
		driverLen       int
		fullEndpointLen int
	}{
		{name: "36-byte driver", driverName: "abcde.dra-example-driver.sigs.k8s.io", driverLen: 36, fullEndpointLen: 107},
		{name: "37-byte driver", driverName: "abcdef.dra-example-driver.sigs.k8s.io", driverLen: 37, fullEndpointLen: 108},
		{name: "63-byte driver", driverName: "a." + strings.Repeat("a", 61), driverLen: 63, fullEndpointLen: 134},
	} {
		t.Run(tc.name, func(t *testing.T) {
			require.Len(t, tc.driverName, tc.driverLen)
			require.Empty(t, validation.IsDNS1123Subdomain(tc.driverName))

			fullUIDEndpoint := path.Join(KubeletPluginsDir, tc.driverName, "dra-"+string(podUID)+".sock")
			require.Len(t, fullUIDEndpoint, tc.fullEndpointLen)
			pluginEndpoint := capturePluginEndpoint(t, tc.driverName, RollingUpdate(podUID))
			require.Lessf(t, len(pluginEndpoint), unixPathMax, "DRA plugin endpoint %q must be shorter than %d bytes", pluginEndpoint, unixPathMax)
			if tc.fullEndpointLen < unixPathMax {
				require.Equal(t, fullUIDEndpoint, pluginEndpoint)
			} else {
				require.NotEqual(t, fullUIDEndpoint, pluginEndpoint)
			}
		})
	}
}

func TestPluginSocketAutomaticNaming(t *testing.T) {
	podUID := types.UID("11111111-2222-3333-4444-555555555555")
	shortDriverName := "driver.example.com"
	require.Empty(t, validation.IsDNS1123Subdomain(shortDriverName))
	t.Run("non-rolling", func(t *testing.T) {
		driverName := "a." + strings.Repeat("a", 61)
		got := capturePluginEndpoint(t, driverName)
		require.Equal(t, path.Join(KubeletPluginsDir, driverName, "dra.sock"), got)
	})
	t.Run("rolling with short driver", func(t *testing.T) {
		got := capturePluginEndpoint(t, shortDriverName, RollingUpdate(podUID))
		require.Equal(t, path.Join(KubeletPluginsDir, shortDriverName, "dra-"+string(podUID)+".sock"), got)
	})
	t.Run("explicit with rolling", func(t *testing.T) {
		got := capturePluginEndpoint(t, shortDriverName, RollingUpdate(podUID), PluginSocket("custom.sock"))
		require.Equal(t, path.Join(KubeletPluginsDir, shortDriverName, "custom.sock"), got)
	})
}

func TestRollingUpdatePluginSocketFile_distinctInputs(t *testing.T) {
	driverName := "a." + strings.Repeat("a", 61)
	pluginDir := path.Join(KubeletPluginsDir, driverName)
	first := rollingUpdatePluginSocketFile(pluginDir, "11111111-2222-3333-4444-555555555555")
	second := rollingUpdatePluginSocketFile(pluginDir, "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")

	require.Equal(t, first, rollingUpdatePluginSocketFile(pluginDir, "11111111-2222-3333-4444-555555555555"))
	require.NotEqual(t, first, second)
	require.Less(t, len(path.Join(pluginDir, first)), unixPathMax)
	require.Less(t, len(path.Join(pluginDir, second)), unixPathMax)
}

func capturePluginEndpoint(t *testing.T, driverName string, opts ...Option) string {
	t.Helper()
	var pluginEndpoint string
	listenerErr := errors.New("listener disabled")
	opts = append(opts,
		DriverName(driverName),
		KubeClient(fake.NewClientset()),
		RegistrationService(false),
		PluginListener(func(_ context.Context, endpoint string) (net.Listener, error) {
			pluginEndpoint = endpoint
			return nil, listenerErr
		}),
	)
	_, err := Start(t.Context(), &stubPlugin{}, opts...)
	require.ErrorIs(t, err, listenerErr)
	return pluginEndpoint
}

// fakeHealthStream captures the responses sent by the helper's gRPC bridge.
type fakeHealthStream struct {
	grpc.ServerStream
	ctx  context.Context
	sent []*drahealthv1.NodeWatchResourcesResponse
}

func (f *fakeHealthStream) Context() context.Context { return f.ctx }

func (f *fakeHealthStream) Send(resp *drahealthv1.NodeWatchResourcesResponse) error {
	f.sent = append(f.sent, resp)
	return nil
}

// TestHealthServerBridge verifies that the helper's gRPC bridge forwards the
// version-neutral reports produced by [DRAPlugin.WatchHealthStatus] and converts
// them to the v1 wire types.
func TestHealthServerBridge(t *testing.T) {
	plugin := &healthPlugin{
		reports: []DeviceHealthReport{
			{Devices: []DeviceHealth{
				{PoolName: "pool", DeviceName: "dev0", Health: HealthStatusHealthy, Message: "ok"},
				{PoolName: "pool", DeviceName: "dev1", Health: HealthStatusUnhealthy},
			}},
		},
	}
	stream := &fakeHealthStream{ctx: t.Context()}

	bridge := &healthServerBridge{plugin: plugin}
	err := bridge.NodeWatchResources(&drahealthv1.NodeWatchResourcesRequest{}, stream)
	require.NoError(t, err)

	require.Len(t, stream.sent, 1)
	devices := stream.sent[0].GetDevices()
	require.Len(t, devices, 2)

	require.Equal(t, "pool", devices[0].GetDevice().GetPoolName())
	require.Equal(t, "dev0", devices[0].GetDevice().GetDeviceName())
	require.Equal(t, drahealthv1.HealthStatus_HEALTHY, devices[0].GetHealth())
	require.Equal(t, "ok", devices[0].GetMessage())

	require.Equal(t, "dev1", devices[1].GetDevice().GetDeviceName())
	require.Equal(t, drahealthv1.HealthStatus_UNHEALTHY, devices[1].GetHealth())
}

// stalePlugin sends one report and then goes silent, simulating a driver
// whose health monitoring wedged. HandleError calls are recorded.
type stalePlugin struct {
	stubPlugin
	report    DeviceHealthReport
	handleErr chan error
}

func (p *stalePlugin) HandleError(ctx context.Context, err error, msg string) {
	select {
	case p.handleErr <- err:
	default:
	}
}

func (p *stalePlugin) WatchHealthStatus(ctx context.Context, reports chan<- DeviceHealthReport) error {
	select {
	case <-ctx.Done():
		return nil
	case reports <- p.report:
	}
	<-ctx.Done()
	return nil
}

// TestHealthServerBridgeStaleWatchdog verifies that the helper surfaces a
// recoverable error through HandleError when the driver stops re-sending
// health reports within the health check timeout, without re-sending on the
// driver's behalf.
func TestHealthServerBridgeStaleWatchdog(t *testing.T) {
	origInterval := healthStaleCheckInterval
	healthStaleCheckInterval = 10 * time.Millisecond
	defer func() { healthStaleCheckInterval = origInterval }()

	plugin := &stalePlugin{
		report: DeviceHealthReport{Devices: []DeviceHealth{
			{PoolName: "pool", DeviceName: "dev0", Health: HealthStatusHealthy, HealthCheckTimeout: 20 * time.Millisecond},
		}},
		handleErr: make(chan error, 1),
	}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	stream := &fakeHealthStream{ctx: ctx}

	bridge := &healthServerBridge{plugin: plugin}
	done := make(chan error, 1)
	go func() {
		done <- bridge.NodeWatchResources(&drahealthv1.NodeWatchResourcesRequest{}, stream)
	}()

	select {
	case err := <-plugin.handleErr:
		require.ErrorIs(t, err, ErrRecoverable)
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for the stale-health watchdog to fire")
	}

	// The helper must not have re-sent anything: only the driver's single
	// report reached the kubelet.
	cancel()
	require.NoError(t, <-done)
	require.Len(t, stream.sent, 1)
}

// TestHealthServerBridgeNotSupported verifies that a driver which does not
// support health reporting fails the kubelet's health stream with
// Unimplemented, which tells the kubelet to stop watching.
func TestHealthServerBridgeNotSupported(t *testing.T) {
	stream := &fakeHealthStream{ctx: t.Context()}

	bridge := &healthServerBridge{plugin: &stubPlugin{}}
	err := bridge.NodeWatchResources(&drahealthv1.NodeWatchResourcesRequest{}, stream)
	require.Equal(t, codes.Unimplemented, status.Code(err))
	require.Empty(t, stream.sent)
}

// TestMinHealthCheckTimeout verifies that the stale-health watchdog uses the
// tightest lease the kubelet actually applies: per-device timeouts when set,
// the kubelet's default otherwise. In particular, when all devices ask for a
// lease longer than the default, the watchdog must not warn before it.
func TestMinHealthCheckTimeout(t *testing.T) {
	for name, tc := range map[string]struct {
		report DeviceHealthReport
		want   time.Duration
	}{
		"empty-report": {
			report: DeviceHealthReport{},
			want:   defaultKubeletHealthTimeout,
		},
		"no-explicit-timeouts": {
			report: DeviceHealthReport{Devices: []DeviceHealth{{}, {}}},
			want:   defaultKubeletHealthTimeout,
		},
		"shorter-than-default": {
			report: DeviceHealthReport{Devices: []DeviceHealth{
				{HealthCheckTimeout: 5 * time.Second},
				{HealthCheckTimeout: time.Minute},
			}},
			want: 5 * time.Second,
		},
		"all-longer-than-default": {
			report: DeviceHealthReport{Devices: []DeviceHealth{
				{HealthCheckTimeout: 2 * time.Minute},
				{HealthCheckTimeout: 3 * time.Minute},
			}},
			want: 2 * time.Minute,
		},
		"unset-device-caps-at-default": {
			report: DeviceHealthReport{Devices: []DeviceHealth{
				{HealthCheckTimeout: 2 * time.Minute},
				{},
			}},
			want: defaultKubeletHealthTimeout,
		},
		"negative-treated-as-default": {
			report: DeviceHealthReport{Devices: []DeviceHealth{
				{HealthCheckTimeout: -time.Second},
			}},
			want: defaultKubeletHealthTimeout,
		},
	} {
		t.Run(name, func(t *testing.T) {
			require.Equal(t, tc.want, minHealthCheckTimeout(tc.report))
		})
	}
}

// TestRegistrationServerStatusRace verifies that concurrent calls to
// [Helper.RegistrationStatus] and [registrationServer.NotifyRegistrationStatus] do
// not race and that a status sent by the kubelet can be read back.
func TestRegistrationServerStatusRace(t *testing.T) {
	d := &Helper{registrar: &nodeRegistrar{}}
	ctx := t.Context()
	status := &registerapi.RegistrationStatus{PluginRegistered: true}

	var wg sync.WaitGroup
	wg.Go(func() {
		for range 100 {
			_, _ = d.registrar.NotifyRegistrationStatus(ctx, status)
		}
	})
	wg.Go(func() {
		for range 100 {
			d.RegistrationStatus()
		}
	})
	wg.Wait()

	got := d.RegistrationStatus()
	if got == nil || !got.PluginRegistered {
		t.Fatalf("expected a registered status, got %+v", got)
	}
}

type preparePlugin struct {
	stubPlugin
	result map[types.UID]PrepareResult
}

func (p *preparePlugin) PrepareResourceClaims(ctx context.Context, claims []*resourceapi.ResourceClaim) (map[types.UID]PrepareResult, error) {
	return p.result, nil
}

// TestNodePrepareResourcesMetadata verifies that NodePrepareResources writes
// metadata and injects CDI device IDs properly when devices use empty Requests
// (request-scoped injection per request) or mix base and subrequest names.
func TestNodePrepareResourcesMetadata(t *testing.T) {
	const (
		driverName = "test.example.com"
		claimNS    = "default"
		claimName  = "my-claim"
		claimUID   = types.UID("1234-claim-uid")
	)

	testcases := map[string]struct {
		requests       []resourceapi.DeviceRequest
		allocResults   []resourceapi.DeviceRequestAllocationResult
		prepareDevices []Device
		wantDevices    []*drapbv1.Device
		wantMetaFiles  map[string][]string // baseReq -> expected device names in metadata file
	}{
		"empty-requests-multi-request": {
			requests: []resourceapi.DeviceRequest{
				{Name: "gpu"},
				{Name: "nic"},
			},
			allocResults: []resourceapi.DeviceRequestAllocationResult{
				{Request: "gpu/high", Driver: driverName, Pool: "pool", Device: "shared-0"},
				{Request: "nic", Driver: driverName, Pool: "pool", Device: "shared-0"},
			},
			prepareDevices: []Device{
				{
					PoolName:     "pool",
					DeviceName:   "shared-0",
					CDIDeviceIDs: []string{driverName + "/device=shared-0"},
				},
			},
			wantDevices: []*drapbv1.Device{
				{
					RequestNames: []string{},
					PoolName:     "pool",
					DeviceName:   "shared-0",
					CdiDeviceIds: []string{driverName + "/device=shared-0"},
				},
				{
					RequestNames: []string{"gpu"},
					PoolName:     "pool",
					DeviceName:   "shared-0",
					CdiDeviceIds: []string{driverName + "/metadata=" + string(claimUID) + "_gpu"},
				},
				{
					RequestNames: []string{"nic"},
					PoolName:     "pool",
					DeviceName:   "shared-0",
					CdiDeviceIds: []string{driverName + "/metadata=" + string(claimUID) + "_nic"},
				},
			},
			wantMetaFiles: map[string][]string{
				"gpu": {"shared-0"},
				"nic": {"shared-0"},
			},
		},
		"empty-requests-multi-request-shared-device": {
			requests: []resourceapi.DeviceRequest{
				{Name: "gpu"},
				{Name: "nic"},
			},
			allocResults: []resourceapi.DeviceRequestAllocationResult{
				{Request: "gpu/high", Driver: driverName, Pool: "pool", Device: "shared-0", ShareID: ptr.To(types.UID("share-1"))},
				{Request: "nic", Driver: driverName, Pool: "pool", Device: "shared-0", ShareID: ptr.To(types.UID("share-1"))},
			},
			prepareDevices: []Device{
				{
					PoolName:     "pool",
					DeviceName:   "shared-0",
					CDIDeviceIDs: []string{driverName + "/device=shared-0"},
					ShareID:      ptr.To(types.UID("share-1")),
				},
			},
			wantDevices: []*drapbv1.Device{
				{
					RequestNames: []string{},
					PoolName:     "pool",
					DeviceName:   "shared-0",
					CdiDeviceIds: []string{driverName + "/device=shared-0"},
					ShareId:      ptr.To("share-1"),
				},
				{
					RequestNames: []string{"gpu"},
					PoolName:     "pool",
					DeviceName:   "shared-0",
					CdiDeviceIds: []string{driverName + "/metadata=" + string(claimUID) + "_gpu"},
					ShareId:      ptr.To("share-1"),
				},
				{
					RequestNames: []string{"nic"},
					PoolName:     "pool",
					DeviceName:   "shared-0",
					CdiDeviceIds: []string{driverName + "/metadata=" + string(claimUID) + "_nic"},
					ShareId:      ptr.To("share-1"),
				},
			},
			wantMetaFiles: map[string][]string{
				"gpu": {"shared-0"},
				"nic": {"shared-0"},
			},
		},
		"mixed-base-and-subrequest": {
			requests: []resourceapi.DeviceRequest{
				{Name: "gpu"},
			},
			allocResults: []resourceapi.DeviceRequestAllocationResult{
				{Request: "gpu/high", Driver: driverName, Pool: "pool", Device: "dev-a"},
				{Request: "gpu/high", Driver: driverName, Pool: "pool", Device: "dev-b"},
			},
			prepareDevices: []Device{
				{
					Requests:     []string{"gpu"},
					PoolName:     "pool",
					DeviceName:   "dev-a",
					CDIDeviceIDs: []string{driverName + "/device=dev-a"},
				},
				{
					Requests:     []string{"gpu/high"},
					PoolName:     "pool",
					DeviceName:   "dev-b",
					CDIDeviceIDs: []string{driverName + "/device=dev-b"},
				},
			},
			wantDevices: []*drapbv1.Device{
				{
					RequestNames: []string{"gpu"},
					PoolName:     "pool",
					DeviceName:   "dev-a",
					CdiDeviceIds: []string{
						driverName + "/device=dev-a",
						driverName + "/metadata=" + string(claimUID) + "_gpu",
					},
				},
				{
					RequestNames: []string{"gpu"},
					PoolName:     "pool",
					DeviceName:   "dev-b",
					CdiDeviceIds: []string{driverName + "/device=dev-b"},
				},
			},
			wantMetaFiles: map[string][]string{
				"gpu": {"dev-a", "dev-b"},
			},
		},
	}

	for name, tc := range testcases {
		t.Run(name, func(t *testing.T) {
			claim := &resourceapi.ResourceClaim{
				ObjectMeta: metav1.ObjectMeta{
					Name:      claimName,
					Namespace: claimNS,
					UID:       claimUID,
				},
				Spec: resourceapi.ResourceClaimSpec{
					Devices: resourceapi.DeviceClaim{Requests: tc.requests},
				},
				Status: resourceapi.ResourceClaimStatus{
					Allocation: &resourceapi.AllocationResult{
						Devices: resourceapi.DeviceAllocationResult{Results: tc.allocResults},
					},
				},
			}

			plugin := &preparePlugin{
				result: map[types.UID]PrepareResult{
					claimUID: {Devices: tc.prepareDevices},
				},
			}

			pluginDir := t.TempDir()
			ctx := t.Context()
			helper, err := Start(ctx, plugin,
				DriverName(driverName),
				KubeClient(fake.NewClientset(claim)),
				PluginDataDirectoryPath(pluginDir),
				CDIDirectory(t.TempDir()),
				EnableDeviceMetadata(true, []schema.GroupVersion{metadatav1beta1.SchemeGroupVersion}),
				RegistrationService(false),
				DRAService(false),
			)
			require.NoError(t, err)
			defer helper.Stop()

			impl := &nodePluginImplementation{Helper: helper}
			resp, err := impl.NodePrepareResources(ctx, &drapbv1.NodePrepareResourcesRequest{
				Claims: []*drapbv1.Claim{{
					Namespace: claimNS,
					Name:      claimName,
					Uid:       string(claimUID),
				}},
			})
			require.NoError(t, err)

			claimResp := resp.Claims[string(claimUID)]
			require.NotNil(t, claimResp)
			require.Empty(t, claimResp.Error)
			require.Equal(t, tc.wantDevices, claimResp.Devices)

			for baseReq, wantDevNames := range tc.wantMetaFiles {
				dm := readMetadataFile(t, helper.metadataWriter.metadataFilePath(claimNS, claimName, baseReq))
				require.Len(t, dm.Requests, 1)
				var gotNames []string
				for _, d := range dm.Requests[0].Devices {
					gotNames = append(gotNames, d.Name)
				}
				require.Equal(t, wantDevNames, gotNames)
			}
		})
	}
}
