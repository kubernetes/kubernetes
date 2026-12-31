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

package v1beta1

import (
	"context"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/connectivity"

	"k8s.io/klog/v2"
	"k8s.io/ktesting"
	api "k8s.io/kubelet/pkg/apis/deviceplugin/v1beta1"
)

type fakePluginClient struct {
	socket          string
	runStarted      chan struct{}
	unblockRun      chan struct{}
	disconnectCalls atomic.Int32
}

func newFakePluginClient(socketPath string) *fakePluginClient {
	return &fakePluginClient{
		socket:     socketPath,
		runStarted: make(chan struct{}),
		unblockRun: make(chan struct{}),
	}
}

func (f *fakePluginClient) Connect(context.Context) error { return nil }
func (f *fakePluginClient) Run(context.Context) {
	close(f.runStarted)
	<-f.unblockRun
}
func (f *fakePluginClient) Disconnect(klog.Logger) error {
	f.disconnectCalls.Add(1)
	return nil
}
func (f *fakePluginClient) SocketPath() string { return f.socket }

type fakeDevicePluginGRPCServer struct {
	api.UnimplementedDevicePluginServer
	stopCh chan struct{}
}

func (f *fakeDevicePluginGRPCServer) GetDevicePluginOptions(context.Context, *api.Empty) (*api.DevicePluginOptions, error) {
	return &api.DevicePluginOptions{}, nil
}

func (f *fakeDevicePluginGRPCServer) ListAndWatch(_ *api.Empty, stream api.DevicePlugin_ListAndWatchServer) error {
	if err := stream.Send(&api.ListAndWatchResponse{}); err != nil {
		return err
	}
	select {
	case <-f.stopCh:
	case <-stream.Context().Done():
	}
	return nil
}

func startFakeDevicePluginServer(t *testing.T, socketPath string) func() {
	t.Helper()
	_ = os.Remove(socketPath)
	ln, err := net.Listen("unix", socketPath)
	require.NoError(t, err)

	srv := grpc.NewServer()
	impl := &fakeDevicePluginGRPCServer{stopCh: make(chan struct{})}
	api.RegisterDevicePluginServer(srv, impl)

	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		_ = srv.Serve(ln)
	}()

	var stopOnce sync.Once
	stop := func() {
		stopOnce.Do(func() {
			close(impl.stopCh)
			srv.Stop()
			wg.Wait()
			_ = os.Remove(socketPath)
		})
	}
	t.Cleanup(stop)
	return stop
}

// trackingClientHandler mimics ManagerImpl's (resource, socketPath) uniqueness
// check and disconnect signaling without pulling in the full device manager.
type trackingClientHandler struct {
	mu                sync.Mutex
	endpoints         map[string]map[string]DevicePlugin
	disconnectedCh    chan string
	disconnectCount   atomic.Int32
	onAfterDisconnect func(resource, socketPath string)
}

func newTrackingClientHandler() *trackingClientHandler {
	return &trackingClientHandler{
		endpoints:      make(map[string]map[string]DevicePlugin),
		disconnectedCh: make(chan string, 10),
	}
}

func (h *trackingClientHandler) PluginConnected(_ context.Context, resource string, dp DevicePlugin) error {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.endpoints[resource] == nil {
		h.endpoints[resource] = make(map[string]DevicePlugin)
	}
	if _, exists := h.endpoints[resource][dp.SocketPath()]; exists {
		return fmt.Errorf("device plugin already connected: %s", dp.SocketPath())
	}
	h.endpoints[resource][dp.SocketPath()] = dp
	return nil
}

func (h *trackingClientHandler) PluginDisconnected(_ klog.Logger, resource string, socketPath string) {
	h.mu.Lock()
	if eps, ok := h.endpoints[resource]; ok {
		delete(eps, socketPath)
		if len(eps) == 0 {
			delete(h.endpoints, resource)
		}
	}
	h.mu.Unlock()
	h.disconnectCount.Add(1)
	h.disconnectedCh <- socketPath
	if h.onAfterDisconnect != nil {
		h.onAfterDisconnect(resource, socketPath)
	}
}

func (h *trackingClientHandler) PluginListAndWatchReceiver(klog.Logger, string, *api.ListAndWatchResponse) {
}

func newTestServer(t *testing.T, ch ClientHandler) *server {
	t.Helper()
	dir, err := os.MkdirTemp("", "dp-v1beta1-")
	require.NoError(t, err)
	t.Cleanup(func() { _ = os.RemoveAll(dir) })

	logger, _ := ktesting.NewTestContext(t)
	srv, err := NewServer(logger, filepath.Join(dir, "kubelet.sock"), nil, ch)
	require.NoError(t, err)
	return srv.(*server)
}

func TestDeregisterClientMatchesByInstance(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	s := newTestServer(t, newTrackingClientHandler())

	const (
		resourceName = "example.com/gpu"
		socketPath   = "/tmp/static.sock"
	)

	c1 := NewPluginClient(resourceName, socketPath, s.chandler)
	c2 := NewPluginClient(resourceName, socketPath, s.chandler)
	s.registerClient(logger, resourceName, c1)
	s.registerClient(logger, resourceName, c2)

	// Deregistering c2 must not remove live incumbent c1 even though both share socketPath.
	require.True(t, s.deregisterClient(logger, resourceName, c2))
	require.Equal(t, c1, s.getClient(resourceName, socketPath))
	require.False(t, s.deregisterClient(logger, resourceName, c2))

	require.True(t, s.deregisterClient(logger, resourceName, c1))
	require.Nil(t, s.getClient(resourceName, socketPath))
}

func TestDisconnectClientIdempotentAndDoesNotEvictReplacement(t *testing.T) {
	logger, tCtx := ktesting.NewTestContext(t)
	s := newTestServer(t, newTrackingClientHandler())

	const (
		resourceName = "example.com/gpu"
		socketPath   = "/tmp/static.sock"
	)

	c1 := newFakePluginClient(socketPath)
	s.registerClient(logger, resourceName, c1)

	runDone := make(chan struct{})
	go func() {
		defer close(runDone)
		s.runClient(tCtx, resourceName, c1)
	}()
	<-c1.runStarted

	// DeRegisterPlugin disconnects c1 before runClient exits.
	s.DeRegisterPlugin(tCtx, resourceName, socketPath)
	require.Equal(t, int32(1), c1.disconnectCalls.Load())
	require.Nil(t, s.getClient(resourceName, socketPath))

	// A new client c2 registers on the same static socket path before c1's runClient finishes.
	c2 := newFakePluginClient(socketPath)
	s.registerClient(logger, resourceName, c2)

	close(c1.unblockRun)
	<-runDone

	// c1's runClient exit must neither double-disconnect c1 nor evict c2.
	require.Equal(t, int32(1), c1.disconnectCalls.Load())
	require.Equal(t, int32(0), c2.disconnectCalls.Load())
	require.Equal(t, c2, s.getClient(resourceName, socketPath))
}

func TestRejectedDuplicateSameSocketPreservesIncumbentAndRecovers(t *testing.T) {
	logger, tCtx := ktesting.NewTestContext(t)
	handler := newTrackingClientHandler()
	s := newTestServer(t, handler)
	t.Cleanup(func() { _ = s.Stop(logger) })

	const resourceName = "example.com/gpu"
	socketPath := filepath.Join(s.socketDir, "static.sock")

	stopSrv1 := startFakeDevicePluginServer(t, socketPath)
	require.NoError(t, s.connectClient(tCtx, resourceName, socketPath))

	incumbent := s.getClient(resourceName, socketPath)
	require.NotNil(t, incumbent)

	// Duplicate registration on the same socket must fail without removing incumbent from s.clients.
	err := s.connectClient(tCtx, resourceName, socketPath)
	require.Error(t, err)
	require.Contains(t, err.Error(), "device plugin already connected")
	require.Equal(t, incumbent, s.getClient(resourceName, socketPath))
	require.Equal(t, int32(0), handler.disconnectCount.Load())

	// Stopping the incumbent plugin must fire PluginDisconnected and clear the slot.
	stopSrv1()
	select {
	case gotSocket := <-handler.disconnectedCh:
		require.Equal(t, socketPath, gotSocket)
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for PluginDisconnected after incumbent exited")
	}
	require.Nil(t, s.getClient(resourceName, socketPath))

	// Re-registering on the same static socket must now succeed.
	stopSrv2 := startFakeDevicePluginServer(t, socketPath)
	require.NoError(t, s.connectClient(tCtx, resourceName, socketPath))
	replacement := s.getClient(resourceName, socketPath)
	require.NotNil(t, replacement)
	require.NotEqual(t, incumbent, replacement)

	stopSrv2()
	select {
	case gotSocket := <-handler.disconnectedCh:
		require.Equal(t, socketPath, gotSocket)
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for PluginDisconnected after replacement exited")
	}
}

func TestConcurrentDisconnectAndReregisterSameSocket(t *testing.T) {
	logger, tCtx := ktesting.NewTestContext(t)
	handler := newTrackingClientHandler()
	s := newTestServer(t, handler)
	t.Cleanup(func() { _ = s.Stop(logger) })

	const resourceName = "example.com/gpu"
	socketPath := filepath.Join(s.socketDir, "static.sock")

	stopSrv1 := startFakeDevicePluginServer(t, socketPath)
	require.NoError(t, s.connectClient(tCtx, resourceName, socketPath))
	incumbent := s.getClient(resourceName, socketPath)
	require.NotNil(t, incumbent)

	// Hold c1 inside PluginDisconnected (after it freed endpointStore) while a replacement
	// concurrently connects on the same socket path.
	inDisconnect := make(chan struct{})
	proceedDisconnect := make(chan struct{})
	var once sync.Once
	handler.onAfterDisconnect = func(_, _ string) {
		once.Do(func() {
			close(inDisconnect)
			<-proceedDisconnect
		})
	}

	stopSrv1()
	select {
	case <-inDisconnect:
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for incumbent PluginDisconnected")
	}

	stopSrv2 := startFakeDevicePluginServer(t, socketPath)
	require.NoError(t, s.connectClient(tCtx, resourceName, socketPath))
	close(proceedDisconnect)
	<-handler.disconnectedCh

	replacement := s.getClient(resourceName, socketPath)
	require.NotNil(t, replacement)
	require.NotEqual(t, incumbent, replacement)

	// Stopping the replacement must still trigger PluginDisconnected (not orphaned).
	stopSrv2()
	select {
	case gotSocket := <-handler.disconnectedCh:
		require.Equal(t, socketPath, gotSocket)
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for PluginDisconnected for replacement")
	}
	require.Nil(t, s.getClient(resourceName, socketPath))
}

func TestClientConnectClosesGRPCConnOnPluginConnectedError(t *testing.T) {
	_, tCtx := ktesting.NewTestContext(t)

	dir, err := os.MkdirTemp("", "dp-client-")
	require.NoError(t, err)
	t.Cleanup(func() { _ = os.RemoveAll(dir) })

	socketPath := filepath.Join(dir, "plugin.sock")
	startFakeDevicePluginServer(t, socketPath)

	var capturedConn *grpc.ClientConn
	disconnectCalled := false
	handler := &funcClientHandler{
		onConnected: func(_ context.Context, _ string, dp DevicePlugin) error {
			impl, ok := dp.(*client)
			require.True(t, ok)
			impl.mutex.Lock()
			capturedConn = impl.grpc
			impl.mutex.Unlock()
			return fmt.Errorf("device plugin already connected: %s", dp.SocketPath())
		},
		onDisconnected: func(klog.Logger, string, string) {
			disconnectCalled = true
		},
	}

	c := NewPluginClient("example.com/gpu", socketPath, handler)
	err = c.Connect(tCtx)
	require.Error(t, err)
	require.Contains(t, err.Error(), "device plugin already connected")

	require.NotNil(t, capturedConn)
	require.Equal(t, connectivity.Shutdown, capturedConn.GetState(), "grpc.ClientConn must be closed when PluginConnected fails")
	require.False(t, disconnectCalled, "PluginDisconnected must not be called when Connect fails")

	impl := c.(*client)
	impl.mutex.Lock()
	require.Nil(t, impl.grpc)
	require.Nil(t, impl.client)
	impl.mutex.Unlock()
}

type funcClientHandler struct {
	onConnected    func(context.Context, string, DevicePlugin) error
	onDisconnected func(klog.Logger, string, string)
}

func (f *funcClientHandler) PluginConnected(ctx context.Context, resource string, dp DevicePlugin) error {
	return f.onConnected(ctx, resource, dp)
}

func (f *funcClientHandler) PluginDisconnected(logger klog.Logger, resource string, socketPath string) {
	if f.onDisconnected != nil {
		f.onDisconnected(logger, resource, socketPath)
	}
}

func (f *funcClientHandler) PluginListAndWatchReceiver(klog.Logger, string, *api.ListAndWatchResponse) {
}
