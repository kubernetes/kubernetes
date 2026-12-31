/*
Copyright 2023 The Kubernetes Authors.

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

package dra

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/metadata"

	v1 "k8s.io/api/core/v1"
	resourceapi "k8s.io/api/resource/v1"
	schedulingapi "k8s.io/api/scheduling/v1beta1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/client-go/kubernetes/fake"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	metricstestutil "k8s.io/component-base/metrics/testutil"
	"k8s.io/dynamic-resource-allocation/resourceclaim"
	"k8s.io/klog/v2"
	kubecontainer "k8s.io/kubernetes/pkg/kubelet/container"
	kubeletmetrics "k8s.io/kubernetes/pkg/kubelet/metrics"
	"k8s.io/utils/ptr"

	"k8s.io/ktesting"
	drahealthv1 "k8s.io/kubelet/pkg/apis/dra-health/v1"
	drapb "k8s.io/kubelet/pkg/apis/dra/v1"
	"k8s.io/kubernetes/pkg/features"
	"k8s.io/kubernetes/pkg/kubelet/cm/dra/state"
	"k8s.io/kubernetes/pkg/kubelet/cm/resourceupdates"
)

const (
	driverClassName = "test"
	podName         = "test-pod"
	containerName   = "test-container"
	podGroupName    = "test-podgroup"
)

var (
	shareID        = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
	shareUID       = types.UID(shareID)
	testPodCounter atomic.Uint32
)

type fakeDRADriverGRPCServer struct {
	drapb.UnimplementedDRAPluginServer
	drahealthv1.UnimplementedDRAResourceHealthServer
	driverName                 string
	timeout                    *time.Duration
	prepareResourceCalls       atomic.Uint32
	unprepareResourceCalls     atomic.Uint32
	watchResourcesCalls        atomic.Uint32
	prepareResourcesResponse   *drapb.NodePrepareResourcesResponse
	unprepareResourcesResponse *drapb.NodeUnprepareResourcesResponse
	watchResourcesResponses    chan *drahealthv1.NodeWatchResourcesResponse
	watchResourcesError        error
}

var gatherWithoutDurations = metricstestutil.GathererFunc(func() ([]*metricstestutil.MetricFamily, error) {
	got, err := kubeletmetrics.GetGather().Gather()
	for _, mf := range got {
		for _, m := range mf.Metric {
			if m.Histogram == nil {
				continue
			}
			// Remove everything from a histogram that depends on timing.
			m.Histogram.SampleSum = nil
			m.Histogram.Bucket = nil
		}
	}
	return got, err
})

func (s *fakeDRADriverGRPCServer) NodePrepareResources(ctx context.Context, req *drapb.NodePrepareResourcesRequest) (*drapb.NodePrepareResourcesResponse, error) {
	s.prepareResourceCalls.Add(1)

	if s.timeout != nil {
		time.Sleep(*s.timeout)
	}

	if s.prepareResourcesResponse == nil {
		cdiDeviceName := "claim-" + req.Claims[0].Uid
		cdiID := s.driverName + "/" + driverClassName + "=" + cdiDeviceName
		return &drapb.NodePrepareResourcesResponse{
			Claims: map[string]*drapb.NodePrepareResourceResponse{
				req.Claims[0].Uid: {
					Devices: []*drapb.Device{
						{
							PoolName:     poolName,
							DeviceName:   deviceName,
							RequestNames: []string{req.Claims[0].Name},
							CdiDeviceIds: []string{cdiID},
						},
					},
				},
			},
		}, nil
	}

	return s.prepareResourcesResponse, nil
}

func (s *fakeDRADriverGRPCServer) NodeUnprepareResources(ctx context.Context, req *drapb.NodeUnprepareResourcesRequest) (*drapb.NodeUnprepareResourcesResponse, error) {
	s.unprepareResourceCalls.Add(1)

	if s.timeout != nil {
		time.Sleep(*s.timeout)
	}

	if s.unprepareResourcesResponse == nil {
		return &drapb.NodeUnprepareResourcesResponse{
			Claims: map[string]*drapb.NodeUnprepareResourceResponse{
				req.Claims[0].Uid: {},
			},
		}, nil
	}

	return s.unprepareResourcesResponse, nil
}

func (s *fakeDRADriverGRPCServer) NodeWatchResources(req *drahealthv1.NodeWatchResourcesRequest, stream drahealthv1.DRAResourceHealth_NodeWatchResourcesServer) error {
	s.watchResourcesCalls.Add(1)
	logger := klog.FromContext(stream.Context())
	logger.V(4).Info("Fake Server: WatchResources stream started")

	if s.watchResourcesError != nil {
		logger.Error(s.watchResourcesError, "Fake Server: Returning predefined stream error")
		return s.watchResourcesError
	}

	go func() {
		for {
			select {
			case <-stream.Context().Done():
				logger.Info("Fake Server: WatchResources stream context canceled")
				return
			case resp, ok := <-s.watchResourcesResponses:
				if !ok {
					logger.Info("Fake Server: WatchResources response channel closed")
					return
				}
				logger.V(5).Info("Fake Server: Sending health response", "response", resp)
				// Use the stream argument to send
				if err := stream.Send(resp); err != nil {
					logger.Error(err, "Fake Server: Error sending response on stream")
					return
				}
			}
		}
	}()

	logger.V(4).Info("Fake Server: WatchResources RPC call returning control to client.")
	return nil
}

type mockWatchResourcesClient struct {
	mock.Mock
	RecvChan chan struct {
		Resp *drahealthv1.NodeWatchResourcesResponse
		Err  error
	}
	Ctx context.Context
}

func (m *mockWatchResourcesClient) Recv() (*drahealthv1.NodeWatchResourcesResponse, error) {
	logger := klog.FromContext(m.Ctx)
	select {
	case <-m.Ctx.Done():
		logger.V(6).Info("mockWatchClient.Recv: Context done", "err", m.Ctx.Err())
		return nil, m.Ctx.Err()
	case item, ok := <-m.RecvChan:
		if !ok {
			logger.V(6).Info("mockWatchClient.Recv: RecvChan closed, returning io.EOF")
			return nil, io.EOF
		}
		return item.Resp, item.Err
	}
}

func (m *mockWatchResourcesClient) Context() context.Context {
	return m.Ctx
}

func (m *mockWatchResourcesClient) Header() (metadata.MD, error) { return nil, nil }
func (m *mockWatchResourcesClient) Trailer() metadata.MD         { return nil }
func (m *mockWatchResourcesClient) CloseSend() error             { return nil }
func (m *mockWatchResourcesClient) RecvMsg(v interface{}) error {
	return fmt.Errorf("RecvMsg not implemented")
}

func (m *mockWatchResourcesClient) SendMsg(v interface{}) error {
	return fmt.Errorf("SendMsg not implemented")
}

type tearDown func()

type fakeDRAServerInfo struct {
	// fake DRA server
	server *fakeDRADriverGRPCServer
	// fake DRA plugin socket name
	socketName string
	// teardownFn stops fake gRPC server
	teardownFn tearDown
}

func setupFakeDRADriverGRPCServer(ctx context.Context, shouldTimeout bool, pluginClientTimeout *time.Duration, prepareResourcesResponse *drapb.NodePrepareResourcesResponse, unprepareResourcesResponse *drapb.NodeUnprepareResourcesResponse, watchResourcesError error) (fakeDRAServerInfo, error) {
	socketDir, err := os.MkdirTemp("", "dra")
	if err != nil {
		return fakeDRAServerInfo{
			server:     nil,
			socketName: "",
			teardownFn: nil,
		}, err
	}

	socketName := filepath.Join(socketDir, "server.sock")
	stopCh := make(chan struct{})

	teardown := func() {
		close(stopCh)
		if err := os.Remove(socketName); err != nil {
			logger := klog.FromContext(ctx)
			logger.Error(err, "failed to remove socket file", "path", socketName)
		}
	}

	l, err := net.Listen("unix", socketName)
	if err != nil {
		teardown()
		return fakeDRAServerInfo{
			server:     nil,
			socketName: "",
			teardownFn: nil,
		}, err
	}

	s := grpc.NewServer()
	fakeDRADriverGRPCServer := &fakeDRADriverGRPCServer{
		driverName:                 driverName,
		prepareResourcesResponse:   prepareResourcesResponse,
		unprepareResourcesResponse: unprepareResourcesResponse,
		watchResourcesResponses:    make(chan *drahealthv1.NodeWatchResourcesResponse, 10),
		watchResourcesError:        watchResourcesError,
	}
	if shouldTimeout {
		timeout := *pluginClientTimeout * 2
		fakeDRADriverGRPCServer.timeout = &timeout
	}

	drahealthv1.RegisterDRAResourceHealthServer(s, fakeDRADriverGRPCServer)
	drapb.RegisterDRAPluginServer(s, fakeDRADriverGRPCServer)

	go func() {
		go func() {
			logger := klog.FromContext(ctx)
			logger.V(4).Info("Starting fake gRPC server", "address", socketName)
			if err := s.Serve(l); err != nil && !errors.Is(err, grpc.ErrServerStopped) {
				logger.Error(err, "failed to serve gRPC")
			}
			logger.V(4).Info("Fake gRPC server stopped serving", "address", socketName)
		}()
		<-stopCh
		logger := klog.FromContext(ctx)
		logger.V(4).Info("Stopping fake gRPC server", "address", socketName)
		s.GracefulStop()
		logger.V(4).Info("Fake gRPC server stopped", "address", socketName)
	}()

	return fakeDRAServerInfo{
		server:     fakeDRADriverGRPCServer,
		socketName: socketName,
		teardownFn: teardown,
	}, nil
}

func genPrepareResourcesResponse(claimUID types.UID) *drapb.NodePrepareResourcesResponse {
	return &drapb.NodePrepareResourcesResponse{
		Claims: map[string]*drapb.NodePrepareResourceResponse{
			string(claimUID): {
				Devices: []*drapb.Device{
					{
						PoolName:     poolName,
						DeviceName:   deviceName,
						RequestNames: []string{requestName},
						CdiDeviceIds: []string{cdiID},
					},
				},
			},
		},
	}
}

func TestNewManagerImpl(t *testing.T) {
	kubeClient := fake.NewSimpleClientset()
	for _, test := range []struct {
		description        string
		stateFileDirectory string
		wantErr            bool
	}{
		{
			description:        "invalid directory path",
			stateFileDirectory: "",
			wantErr:            true,
		},
		{
			description:        "valid directory path",
			stateFileDirectory: t.TempDir(),
		},
	} {
		t.Run(test.description, func(t *testing.T) {
			tCtx := ktesting.Init(t)
			manager, err := NewManager(tCtx.Logger(), kubeClient, test.stateFileDirectory)
			if test.wantErr {
				assert.Error(t, err)
				return
			}

			require.NoError(t, err)
			defer manager.Stop()
			assert.NotNil(t, manager.cache)
			assert.NotNil(t, manager.kubeClient)
		})
	}
}

// genTestPod generates pod object
func genTestPod() *v1.Pod {
	claimName := claimName
	return &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      podName,
			Namespace: namespace,
			UID:       podUID,
		},
		Spec: v1.PodSpec{
			ResourceClaims: []v1.PodResourceClaim{
				{
					Name:              claimName,
					ResourceClaimName: &claimName,
				},
			},
			Containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Claims: []v1.ResourceClaim{
							{
								Name: claimName,
							},
						},
					},
				},
			},
		},
	}
}

// genTestPodWithClaimTemplateNoStatus generates a pod that references its claim
// via a ResourceClaimTemplateName but whose Status.ResourceClaimStatuses is
// empty. This mimics https://github.com/kubernetes/kubernetes/issues/139772, where an external component overwrote
// the pod status and dropped the generated claim name. resourceclaim.Name API
// returns ErrClaimNotFound for such a pod, so unprepare must rely on the claim
// info cache.
func genTestPodWithClaimTemplateNoStatus() *v1.Pod {
	templateName := claimName + "-template"
	return &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      podName,
			Namespace: namespace,
			UID:       podUID,
		},
		Spec: v1.PodSpec{
			ResourceClaims: []v1.PodResourceClaim{
				{
					Name:                      claimName,
					ResourceClaimTemplateName: &templateName,
				},
			},
			Containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Claims: []v1.ResourceClaim{
							{
								Name: claimName,
							},
						},
					},
				},
			},
		},
		// Status.ResourceClaimStatuses intentionally left empty.
	}
}

func genTestPodWithClaims(claimNames ...string) *v1.Pod {
	podCounter := testPodCounter.Add(1)

	podName := fmt.Sprintf("test-pod-%d", podCounter)
	podUID := types.UID(fmt.Sprintf("test-pod-uid-%d", podCounter))

	resourceClaims := make([]v1.PodResourceClaim, 0, len(claimNames))
	containerClaims := make([]v1.ResourceClaim, 0, len(claimNames))

	for _, claimName := range claimNames {
		resourceClaims = append(resourceClaims, v1.PodResourceClaim{
			Name:              claimName,
			ResourceClaimName: &claimName,
		})
		containerClaims = append(containerClaims, v1.ResourceClaim{
			Name: claimName,
		})
	}

	return &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      podName,
			Namespace: namespace,
			UID:       podUID,
		},
		Spec: v1.PodSpec{
			ResourceClaims: resourceClaims,
			Containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Claims: containerClaims,
					},
				},
			},
		},
	}
}

// genTestPodWithExtendedResource generates pod object
func genTestPodWithExtendedResource() *v1.Pod {
	return &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      podName,
			Namespace: namespace,
			UID:       podUID,
		},
		Spec: v1.PodSpec{
			Containers: []v1.Container{
				{
					Name: containerName,
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							"example.com/gpu": resource.MustParse("1"),
						},
					},
				},
			},
		},
		Status: v1.PodStatus{
			ExtendedResourceClaimStatus: &v1.PodExtendedResourceClaimStatus{
				ResourceClaimName: claimName,
				RequestMappings: []v1.ContainerExtendedResourceRequest{
					{
						ContainerName: containerName,
						ResourceName:  "example.com/gpu",
						RequestName:   "container-0-request-0",
					},
				},
			},
		},
	}
}

func genTestPodWithPodGroup() *v1.Pod {
	return &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      podName,
			Namespace: namespace,
			UID:       podUID,
		},
		Spec: v1.PodSpec{
			SchedulingGroup: &v1.PodSchedulingGroup{
				PodGroupName: new(podGroupName),
			},
			ResourceClaims: []v1.PodResourceClaim{
				{
					Name:              claimName,
					ResourceClaimName: new(claimName),
				},
			},
			Containers: []v1.Container{
				{
					Resources: v1.ResourceRequirements{
						Claims: []v1.ResourceClaim{
							{
								Name: claimName,
							},
						},
					},
				},
			},
		},
	}
}

// genTestClaim generates resource claim object
func genTestClaim(name, driver, device, podUID string) *resourceapi.ResourceClaim {
	return &resourceapi.ResourceClaim{
		ObjectMeta: metav1.ObjectMeta{
			Name:      name,
			Namespace: namespace,
			UID:       types.UID(fmt.Sprintf("%s-uid", name)),
		},
		Spec: resourceapi.ResourceClaimSpec{
			Devices: resourceapi.DeviceClaim{
				Requests: []resourceapi.DeviceRequest{
					{
						Name: requestName,
						Exactly: &resourceapi.ExactDeviceRequest{
							DeviceClassName: className,
						},
					},
				},
			},
		},
		Status: resourceapi.ResourceClaimStatus{
			Allocation: &resourceapi.AllocationResult{
				Devices: resourceapi.DeviceAllocationResult{
					Results: []resourceapi.DeviceRequestAllocationResult{
						{
							Request: requestName,
							Pool:    poolName,
							Device:  device,
							Driver:  driver,
						},
					},
				},
			},
			ReservedFor: []resourceapi.ResourceClaimConsumerReference{
				{UID: types.UID(podUID)},
			},
		},
	}
}

// genTestClaimWithExtendedResource generates resource claim object
func genTestClaimWithExtendedResource(name, driver, device, podUID string) *resourceapi.ResourceClaim {
	return &resourceapi.ResourceClaim{
		ObjectMeta: metav1.ObjectMeta{
			Name:      name,
			Namespace: namespace,
			UID:       types.UID(fmt.Sprintf("%s-uid", name)),
		},
		Spec: resourceapi.ResourceClaimSpec{
			Devices: resourceapi.DeviceClaim{
				Requests: []resourceapi.DeviceRequest{
					{
						Name: "container-0-request-0",
						Exactly: &resourceapi.ExactDeviceRequest{
							DeviceClassName: className,
						},
					},
				},
			},
		},
		Status: resourceapi.ResourceClaimStatus{
			Allocation: &resourceapi.AllocationResult{
				Devices: resourceapi.DeviceAllocationResult{
					Results: []resourceapi.DeviceRequestAllocationResult{
						{
							Request: "container-0-request-0",
							Pool:    poolName,
							Device:  device,
							Driver:  driver,
						},
					},
				},
			},
			ReservedFor: []resourceapi.ResourceClaimConsumerReference{
				{UID: types.UID(podUID)},
			},
		},
	}
}

func genTestPodGroupClaim(name, driver, device, podGroupName string) *resourceapi.ResourceClaim {
	return &resourceapi.ResourceClaim{
		ObjectMeta: metav1.ObjectMeta{
			Name:      name,
			Namespace: namespace,
			UID:       types.UID(fmt.Sprintf("%s-uid", name)),
		},
		Spec: resourceapi.ResourceClaimSpec{
			Devices: resourceapi.DeviceClaim{
				Requests: []resourceapi.DeviceRequest{
					{
						Name: requestName,
						Exactly: &resourceapi.ExactDeviceRequest{
							DeviceClassName: className,
						},
					},
				},
			},
		},
		Status: resourceapi.ResourceClaimStatus{
			Allocation: &resourceapi.AllocationResult{
				Devices: resourceapi.DeviceAllocationResult{
					Results: []resourceapi.DeviceRequestAllocationResult{
						{
							Request: requestName,
							Pool:    poolName,
							Device:  device,
							Driver:  driver,
						},
					},
				},
			},
			ReservedFor: []resourceapi.ResourceClaimConsumerReference{
				{
					APIGroup: schedulingapi.GroupName,
					Resource: "podgroups",
					Name:     podGroupName,
				},
			},
		},
	}
}

// genTestClaimInfo generates claim info object
func genTestClaimInfo(claimUID types.UID, podUIDs []string, prepared bool, shareID *types.UID) *ClaimInfo {
	return &ClaimInfo{
		ClaimInfoState: state.ClaimInfoState{
			ClaimUID:  claimUID,
			ClaimName: claimName,
			Namespace: namespace,
			PodUIDs:   sets.New[string](podUIDs...),
			DriverState: map[string]state.DriverState{
				driverName: {
					Devices: []state.Device{{
						PoolName:     poolName,
						DeviceName:   deviceName,
						ShareID:      shareID,
						RequestNames: []string{requestName},
						CDIDeviceIDs: []string{cdiID},
					}},
				},
			},
		},
		prepared: prepared,
	}
}

// genTestClaimInfoWithExtendedResource generates claim info object
func genTestClaimInfoWithExtendedResource(podUIDs []string, prepared bool) *ClaimInfo {
	return &ClaimInfo{
		ClaimInfoState: state.ClaimInfoState{
			ClaimUID:  claimUID,
			ClaimName: claimName,
			Namespace: namespace,
			PodUIDs:   sets.New[string](podUIDs...),
			DriverState: map[string]state.DriverState{
				driverName: {
					Devices: []state.Device{{
						PoolName:     poolName,
						DeviceName:   deviceName,
						RequestNames: []string{"container-0-request-0"},
						CDIDeviceIDs: []string{cdiID},
					}},
				},
			},
		},
		prepared: prepared,
	}
}

// genClaimInfoState generates claim info state object
func genClaimInfoState(cdiDeviceID string) state.ClaimInfoState {
	s := state.ClaimInfoState{
		ClaimUID:  claimUID,
		ClaimName: claimName,
		Namespace: namespace,
		PodUIDs:   sets.New[string](podUID),
		DriverState: map[string]state.DriverState{
			driverName: {},
		},
	}
	if cdiDeviceID != "" {
		s.DriverState[driverName] = state.DriverState{Devices: []state.Device{{PoolName: poolName, DeviceName: deviceName, RequestNames: []string{requestName}, CDIDeviceIDs: []string{cdiDeviceID}}}}
	}
	return s
}

func genClaimInfoStateWithExtendedResource(cdiDeviceID string) state.ClaimInfoState {
	s := state.ClaimInfoState{
		ClaimUID:  claimUID,
		ClaimName: claimName,
		Namespace: namespace,
		PodUIDs:   sets.New[string](podUID),
		DriverState: map[string]state.DriverState{
			driverName: {},
		},
	}
	if cdiDeviceID != "" {
		s.DriverState[driverName] = state.DriverState{Devices: []state.Device{{PoolName: poolName, DeviceName: deviceName, RequestNames: []string{"container-0-request-0"}, CDIDeviceIDs: []string{cdiDeviceID}}}}
	}
	return s
}

func genClaimInfoStateWithShareID(cdiDeviceID string) state.ClaimInfoState {
	s := state.ClaimInfoState{
		ClaimUID:  claimUID,
		ClaimName: claimName,
		Namespace: namespace,
		PodUIDs:   sets.New[string](podUID),
		DriverState: map[string]state.DriverState{
			driverName: {},
		},
	}
	if cdiDeviceID != "" {
		s.DriverState[driverName] = state.DriverState{Devices: []state.Device{
			{PoolName: poolName, DeviceName: deviceName, ShareID: &shareUID, RequestNames: []string{requestName}, CDIDeviceIDs: []string{cdiDeviceID}},
		}}
	}
	return s
}

func TestGetResources(t *testing.T) {
	kubeClient := fake.NewSimpleClientset()

	for _, test := range []struct {
		description    string
		container      *v1.Container
		pod            *v1.Pod
		claimInfo      *ClaimInfo
		wantErr        bool
		wantCDIDevices []kubecontainer.CDIDevice
	}{
		{
			description: "claim info with devices",
			container: &v1.Container{
				Name: containerName,
				Resources: v1.ResourceRequirements{
					Claims: []v1.ResourceClaim{
						{
							Name: claimName,
						},
					},
				},
			},
			pod:            genTestPod(),
			claimInfo:      genTestClaimInfo(claimUID, nil, false, nil),
			wantCDIDevices: []kubecontainer.CDIDevice{{Name: cdiID}},
		},
		{
			description: "nil claiminfo",
			container: &v1.Container{
				Name: containerName,
				Resources: v1.ResourceRequirements{
					Claims: []v1.ResourceClaim{
						{
							Name: claimName,
						},
					},
				},
			},
			pod:     genTestPod(),
			wantErr: true,
		},
		{
			description: "extended resource claim info with devices",
			container: &v1.Container{
				Name: containerName,
				Resources: v1.ResourceRequirements{
					Requests: v1.ResourceList{
						"example.com/gpu": resource.MustParse("1"),
					},
				},
			},
			pod:            genTestPodWithExtendedResource(),
			claimInfo:      genTestClaimInfoWithExtendedResource(nil, false),
			wantCDIDevices: []kubecontainer.CDIDevice{{Name: cdiID}},
		},
		{
			description: "same claim referenced by multiple requests",
			container: &v1.Container{
				Name: containerName,
				Resources: v1.ResourceRequirements{
					Claims: []v1.ResourceClaim{
						{
							Name:    claimName,
							Request: requestName,
						},
						{
							Name:    claimName,
							Request: requestName2,
						},
					},
				},
			},
			pod: genTestPod(),
			claimInfo: &ClaimInfo{
				ClaimInfoState: state.ClaimInfoState{
					ClaimUID:  claimUID,
					ClaimName: claimName,
					Namespace: namespace,
					PodUIDs:   sets.New[string](),
					DriverState: map[string]state.DriverState{
						driverName: {
							Devices: []state.Device{{
								PoolName:     poolName,
								DeviceName:   deviceName,
								RequestNames: []string{requestName, requestName2},
								CDIDeviceIDs: []string{cdiID},
							}},
						},
					},
				},
			},
			wantCDIDevices: []kubecontainer.CDIDevice{{Name: cdiID}, {Name: cdiID}},
		},
	} {
		t.Run(test.description, func(t *testing.T) {
			tCtx := ktesting.Init(t)
			manager, err := NewManager(tCtx.Logger(), kubeClient, t.TempDir())
			require.NoError(t, err)
			defer manager.Stop()

			if test.claimInfo != nil {
				manager.cache.add(test.claimInfo)
			}

			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DRAExtendedResource, true)
			containerInfo, err := manager.GetResources(test.pod, test.container)
			if test.wantErr {
				assert.Error(t, err)
			} else {
				require.NoError(t, err)
				assert.Equal(t, test.wantCDIDevices, containerInfo.CDIDevices)
			}
		})
	}
}

func getFakeNode(context.Context) (*v1.Node, error) {
	return &v1.Node{ObjectMeta: metav1.ObjectMeta{Name: "worker"}}, nil
}

func TestPrepareResources(t *testing.T) {
	claimName := claimName
	fakeKubeClient := fake.NewSimpleClientset()
	anotherClaimUID := types.UID("another-claim-uid")
	shareUID := types.UID(shareID)

	for _, test := range []struct {
		description         string
		driverName          string
		pod                 *v1.Pod
		claimInfo           *ClaimInfo
		claim               *resourceapi.ResourceClaim
		resp                *drapb.NodePrepareResourcesResponse
		wantTimeout         bool
		wantResourceSkipped bool

		draWorkloadResourceClaimsEnabled bool

		expectedErrMsg         string
		expectedClaimInfoState state.ClaimInfoState
		expectedPrepareCalls   uint32
		expectedMetric         string
	}{
		{
			description:    "claim doesn't exist",
			driverName:     driverName,
			pod:            genTestPod(),
			expectedErrMsg: "fetch ResourceClaim ",
			expectedMetric: `# HELP dra_operations_duration_seconds [ALPHA] Latency histogram in seconds for the duration of handling all ResourceClaims referenced by a pod when the pod starts or stops. Identified by the name of the operation (PrepareResources or UnprepareResources) and separated by the success of the operation. The number of failed operations is provided through the histogram's overall count.
# TYPE dra_operations_duration_seconds histogram
dra_operations_duration_seconds_bucket{is_error="true",operation_name="PrepareResources",le="+Inf"} 1
dra_operations_duration_seconds_sum{is_error="true",operation_name="PrepareResources"} 0
dra_operations_duration_seconds_count{is_error="true",operation_name="PrepareResources"} 1
`,
		},
		{
			description:    "unknown driver",
			driverName:     driverName,
			pod:            genTestPod(),
			claim:          genTestClaim(claimName, "unknown driver", deviceName, podUID),
			expectedErrMsg: "prepare dynamic resources: DRA driver unknown driver is not registered",
			expectedMetric: `# HELP dra_operations_duration_seconds [ALPHA] Latency histogram in seconds for the duration of handling all ResourceClaims referenced by a pod when the pod starts or stops. Identified by the name of the operation (PrepareResources or UnprepareResources) and separated by the success of the operation. The number of failed operations is provided through the histogram's overall count.
# TYPE dra_operations_duration_seconds histogram
dra_operations_duration_seconds_bucket{is_error="true",operation_name="PrepareResources",le="+Inf"} 1
dra_operations_duration_seconds_sum{is_error="true",operation_name="PrepareResources"} 0
dra_operations_duration_seconds_count{is_error="true",operation_name="PrepareResources"} 1
`,
		},
		{
			description:            "should prepare resources, driver returns nil value",
			driverName:             driverName,
			pod:                    genTestPod(),
			claim:                  genTestClaim(claimName, driverName, deviceName, podUID),
			resp:                   &drapb.NodePrepareResourcesResponse{Claims: map[string]*drapb.NodePrepareResourceResponse{string(claimUID): nil}},
			expectedClaimInfoState: genClaimInfoState(""),
			expectedPrepareCalls:   1,
			expectedMetric: `# HELP dra_grpc_operations_duration_seconds [ALPHA] Duration in seconds of the DRA gRPC operations
# TYPE dra_grpc_operations_duration_seconds histogram
dra_grpc_operations_duration_seconds_bucket{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodePrepareResources",le="+Inf"} 1
dra_grpc_operations_duration_seconds_sum{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodePrepareResources"} 0
dra_grpc_operations_duration_seconds_count{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodePrepareResources"} 1
# HELP dra_operations_duration_seconds [ALPHA] Latency histogram in seconds for the duration of handling all ResourceClaims referenced by a pod when the pod starts or stops. Identified by the name of the operation (PrepareResources or UnprepareResources) and separated by the success of the operation. The number of failed operations is provided through the histogram's overall count.
# TYPE dra_operations_duration_seconds histogram
dra_operations_duration_seconds_bucket{is_error="false",operation_name="PrepareResources",le="+Inf"} 1
dra_operations_duration_seconds_sum{is_error="false",operation_name="PrepareResources"} 0
dra_operations_duration_seconds_count{is_error="false",operation_name="PrepareResources"} 1
`,
		},
		{
			description:          "driver returns empty result",
			driverName:           driverName,
			pod:                  genTestPod(),
			claim:                genTestClaim(claimName, driverName, deviceName, podUID),
			resp:                 &drapb.NodePrepareResourcesResponse{Claims: map[string]*drapb.NodePrepareResourceResponse{}},
			expectedPrepareCalls: 1,
			expectedErrMsg:       "NodePrepareResources skipped 1 ResourceClaims",
			expectedMetric: `# HELP dra_grpc_operations_duration_seconds [ALPHA] Duration in seconds of the DRA gRPC operations
# TYPE dra_grpc_operations_duration_seconds histogram
dra_grpc_operations_duration_seconds_bucket{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodePrepareResources",le="+Inf"} 1
dra_grpc_operations_duration_seconds_sum{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodePrepareResources"} 0
dra_grpc_operations_duration_seconds_count{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodePrepareResources"} 1
# HELP dra_operations_duration_seconds [ALPHA] Latency histogram in seconds for the duration of handling all ResourceClaims referenced by a pod when the pod starts or stops. Identified by the name of the operation (PrepareResources or UnprepareResources) and separated by the success of the operation. The number of failed operations is provided through the histogram's overall count.
# TYPE dra_operations_duration_seconds histogram
dra_operations_duration_seconds_bucket{is_error="true",operation_name="PrepareResources",le="+Inf"} 1
dra_operations_duration_seconds_sum{is_error="true",operation_name="PrepareResources"} 0
dra_operations_duration_seconds_count{is_error="true",operation_name="PrepareResources"} 1
`,
		},
		{
			description:    "pod is not allowed to use resource claim",
			driverName:     driverName,
			pod:            genTestPod(),
			claim:          genTestClaim(claimName, driverName, deviceName, ""),
			expectedErrMsg: "is not allowed to use ResourceClaim ",
			expectedMetric: `# HELP dra_operations_duration_seconds [ALPHA] Latency histogram in seconds for the duration of handling all ResourceClaims referenced by a pod when the pod starts or stops. Identified by the name of the operation (PrepareResources or UnprepareResources) and separated by the success of the operation. The number of failed operations is provided through the histogram's overall count.
# TYPE dra_operations_duration_seconds histogram
dra_operations_duration_seconds_bucket{is_error="true",operation_name="PrepareResources",le="+Inf"} 1
dra_operations_duration_seconds_sum{is_error="true",operation_name="PrepareResources"} 0
dra_operations_duration_seconds_count{is_error="true",operation_name="PrepareResources"} 1
`,
		},
		{
			description:                      "pod is not allowed to use resource claim from podgroup",
			draWorkloadResourceClaimsEnabled: true,
			driverName:                       driverName,
			pod:                              genTestPodWithPodGroup(),
			claim:                            genTestPodGroupClaim(claimName, driverName, deviceName, ""),
			expectedErrMsg:                   "is not allowed to use ResourceClaim ",
			expectedMetric: `# HELP dra_operations_duration_seconds [ALPHA] Latency histogram in seconds for the duration of handling all ResourceClaims referenced by a pod when the pod starts or stops. Identified by the name of the operation (PrepareResources or UnprepareResources) and separated by the success of the operation. The number of failed operations is provided through the histogram's overall count.
# TYPE dra_operations_duration_seconds histogram
dra_operations_duration_seconds_bucket{is_error="true",operation_name="PrepareResources",le="+Inf"} 1
dra_operations_duration_seconds_sum{is_error="true",operation_name="PrepareResources"} 0
dra_operations_duration_seconds_count{is_error="true",operation_name="PrepareResources"} 1
`,
		},
		{
			description: "no container uses the claim",
			driverName:  driverName,
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					Name:      podName,
					Namespace: namespace,
					UID:       podUID,
				},
				Spec: v1.PodSpec{
					ResourceClaims: []v1.PodResourceClaim{
						{
							Name:              claimName,
							ResourceClaimName: &claimName,
						},
					},
					Containers: []v1.Container{
						{},
					},
				},
			},
			claim:                genTestClaim(claimName, driverName, deviceName, podUID),
			expectedPrepareCalls: 1,
			expectedMetric: `# HELP dra_grpc_operations_duration_seconds [ALPHA] Duration in seconds of the DRA gRPC operations
# TYPE dra_grpc_operations_duration_seconds histogram
dra_grpc_operations_duration_seconds_bucket{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodePrepareResources",le="+Inf"} 1
dra_grpc_operations_duration_seconds_sum{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodePrepareResources"} 0
dra_grpc_operations_duration_seconds_count{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodePrepareResources"} 1
# HELP dra_operations_duration_seconds [ALPHA] Latency histogram in seconds for the duration of handling all ResourceClaims referenced by a pod when the pod starts or stops. Identified by the name of the operation (PrepareResources or UnprepareResources) and separated by the success of the operation. The number of failed operations is provided through the histogram's overall count.
# TYPE dra_operations_duration_seconds histogram
dra_operations_duration_seconds_bucket{is_error="false",operation_name="PrepareResources",le="+Inf"} 1
dra_operations_duration_seconds_sum{is_error="false",operation_name="PrepareResources"} 0
dra_operations_duration_seconds_count{is_error="false",operation_name="PrepareResources"} 1
`,
			expectedClaimInfoState: genClaimInfoState(cdiID),
			resp:                   genPrepareResourcesResponse(claimUID),
		},
		{
			description:            "resource already prepared",
			driverName:             driverName,
			pod:                    genTestPod(),
			claim:                  genTestClaim(claimName, driverName, deviceName, podUID),
			claimInfo:              genTestClaimInfo(claimUID, []string{podUID}, true, nil),
			expectedClaimInfoState: genClaimInfoState(cdiID),
			resp:                   genPrepareResourcesResponse(claimUID),
			expectedMetric: `# HELP dra_operations_duration_seconds [ALPHA] Latency histogram in seconds for the duration of handling all ResourceClaims referenced by a pod when the pod starts or stops. Identified by the name of the operation (PrepareResources or UnprepareResources) and separated by the success of the operation. The number of failed operations is provided through the histogram's overall count.
# TYPE dra_operations_duration_seconds histogram
dra_operations_duration_seconds_bucket{is_error="false",operation_name="PrepareResources",le="+Inf"} 1
dra_operations_duration_seconds_sum{is_error="false",operation_name="PrepareResources"} 0
dra_operations_duration_seconds_count{is_error="false",operation_name="PrepareResources"} 1
`,
		},
		{
			// Regression test: if a previous PrepareResources attempt
			// appended devices to the cached ClaimInfo but returned before
			// reaching setPrepared (e.g. a driver in the same batch failed),
			// a retry must not duplicate those devices in the cache. The
			// seeded ClaimInfo mimics that leftover state: prepared=false,
			// DriverState already populated with the device the fake driver
			// will return on retry. After the retry, DriverState must
			// contain exactly one device, not two.
			description:            "should not duplicate devices on prepare retry",
			driverName:             driverName,
			pod:                    genTestPod(),
			claim:                  genTestClaim(claimName, driverName, deviceName, podUID),
			claimInfo:              genTestClaimInfo(claimUID, []string{podUID}, false, nil),
			resp:                   genPrepareResourcesResponse(claimUID),
			expectedClaimInfoState: genClaimInfoState(cdiID),
			expectedPrepareCalls:   1,
			expectedMetric: `# HELP dra_grpc_operations_duration_seconds [ALPHA] Duration in seconds of the DRA gRPC operations
# TYPE dra_grpc_operations_duration_seconds histogram
dra_grpc_operations_duration_seconds_bucket{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodePrepareResources",le="+Inf"} 1
dra_grpc_operations_duration_seconds_sum{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodePrepareResources"} 0
dra_grpc_operations_duration_seconds_count{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodePrepareResources"} 1
# HELP dra_operations_duration_seconds [ALPHA] Latency histogram in seconds for the duration of handling all ResourceClaims referenced by a pod when the pod starts or stops. Identified by the name of the operation (PrepareResources or UnprepareResources) and separated by the success of the operation. The number of failed operations is provided through the histogram's overall count.
# TYPE dra_operations_duration_seconds histogram
dra_operations_duration_seconds_bucket{is_error="false",operation_name="PrepareResources",le="+Inf"} 1
dra_operations_duration_seconds_sum{is_error="false",operation_name="PrepareResources"} 0
dra_operations_duration_seconds_count{is_error="false",operation_name="PrepareResources"} 1
`,
		},
		{
			description:          "should timeout",
			driverName:           driverName,
			pod:                  genTestPod(),
			claim:                genTestClaim(claimName, driverName, deviceName, podUID),
			wantTimeout:          true,
			expectedPrepareCalls: 1,
			expectedErrMsg:       "NodePrepareResources: rpc error: code = DeadlineExceeded",
			expectedMetric: `# HELP dra_grpc_operations_duration_seconds [ALPHA] Duration in seconds of the DRA gRPC operations
# TYPE dra_grpc_operations_duration_seconds histogram
dra_grpc_operations_duration_seconds_bucket{driver_name="test-driver",grpc_status_code="DeadlineExceeded",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodePrepareResources",le="+Inf"} 1
dra_grpc_operations_duration_seconds_sum{driver_name="test-driver",grpc_status_code="DeadlineExceeded",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodePrepareResources"} 0
dra_grpc_operations_duration_seconds_count{driver_name="test-driver",grpc_status_code="DeadlineExceeded",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodePrepareResources"} 1
# HELP dra_operations_duration_seconds [ALPHA] Latency histogram in seconds for the duration of handling all ResourceClaims referenced by a pod when the pod starts or stops. Identified by the name of the operation (PrepareResources or UnprepareResources) and separated by the success of the operation. The number of failed operations is provided through the histogram's overall count.
# TYPE dra_operations_duration_seconds histogram
dra_operations_duration_seconds_bucket{is_error="true",operation_name="PrepareResources",le="+Inf"} 1
dra_operations_duration_seconds_sum{is_error="true",operation_name="PrepareResources"} 0
dra_operations_duration_seconds_count{is_error="true",operation_name="PrepareResources"} 1
`,
		},
		{
			description:            "should prepare resource, claim not in cache",
			driverName:             driverName,
			pod:                    genTestPod(),
			claim:                  genTestClaim(claimName, driverName, deviceName, podUID),
			expectedClaimInfoState: genClaimInfoState(cdiID),
			resp:                   genPrepareResourcesResponse(claimUID),
			expectedPrepareCalls:   1,
			expectedMetric: `# HELP dra_grpc_operations_duration_seconds [ALPHA] Duration in seconds of the DRA gRPC operations
# TYPE dra_grpc_operations_duration_seconds histogram
dra_grpc_operations_duration_seconds_bucket{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodePrepareResources",le="+Inf"} 1
dra_grpc_operations_duration_seconds_sum{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodePrepareResources"} 0
dra_grpc_operations_duration_seconds_count{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodePrepareResources"} 1
# HELP dra_operations_duration_seconds [ALPHA] Latency histogram in seconds for the duration of handling all ResourceClaims referenced by a pod when the pod starts or stops. Identified by the name of the operation (PrepareResources or UnprepareResources) and separated by the success of the operation. The number of failed operations is provided through the histogram's overall count.
# TYPE dra_operations_duration_seconds histogram
dra_operations_duration_seconds_bucket{is_error="false",operation_name="PrepareResources",le="+Inf"} 1
dra_operations_duration_seconds_sum{is_error="false",operation_name="PrepareResources"} 0
dra_operations_duration_seconds_count{is_error="false",operation_name="PrepareResources"} 1
`,
		},
		{
			description:            "should prepare extended resource claim backed by DRA",
			driverName:             driverName,
			pod:                    genTestPodWithExtendedResource(),
			claim:                  genTestClaimWithExtendedResource(claimName, driverName, deviceName, podUID),
			expectedClaimInfoState: genClaimInfoStateWithExtendedResource(cdiID),
			resp: &drapb.NodePrepareResourcesResponse{Claims: map[string]*drapb.NodePrepareResourceResponse{
				string(claimUID): {
					Devices: []*drapb.Device{
						{
							PoolName:     poolName,
							DeviceName:   deviceName,
							RequestNames: []string{"container-0-request-0"},
							CdiDeviceIds: []string{cdiID},
						},
					},
				},
			}},
			expectedPrepareCalls: 1,
			expectedMetric: `# HELP dra_grpc_operations_duration_seconds [ALPHA] Duration in seconds of the DRA gRPC operations
# TYPE dra_grpc_operations_duration_seconds histogram
dra_grpc_operations_duration_seconds_bucket{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodePrepareResources",le="+Inf"} 1
dra_grpc_operations_duration_seconds_sum{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodePrepareResources"} 0
dra_grpc_operations_duration_seconds_count{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodePrepareResources"} 1
# HELP dra_operations_duration_seconds [ALPHA] Latency histogram in seconds for the duration of handling all ResourceClaims referenced by a pod when the pod starts or stops. Identified by the name of the operation (PrepareResources or UnprepareResources) and separated by the success of the operation. The number of failed operations is provided through the histogram's overall count.
# TYPE dra_operations_duration_seconds histogram
dra_operations_duration_seconds_bucket{is_error="false",operation_name="PrepareResources",le="+Inf"} 1
dra_operations_duration_seconds_sum{is_error="false",operation_name="PrepareResources"} 0
dra_operations_duration_seconds_count{is_error="false",operation_name="PrepareResources"} 1
`,
		},
		{
			description:                      "should prepare resource for podgroup, claim not in cache",
			draWorkloadResourceClaimsEnabled: true,
			driverName:                       driverName,
			pod:                              genTestPodWithPodGroup(),
			claim:                            genTestPodGroupClaim(claimName, driverName, deviceName, podGroupName),
			expectedClaimInfoState:           genClaimInfoState(cdiID),
			resp:                             genPrepareResourcesResponse(claimUID),
			expectedPrepareCalls:             1,
			expectedMetric: `# HELP dra_grpc_operations_duration_seconds [ALPHA] Duration in seconds of the DRA gRPC operations
# TYPE dra_grpc_operations_duration_seconds histogram
dra_grpc_operations_duration_seconds_bucket{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodePrepareResources",le="+Inf"} 1
dra_grpc_operations_duration_seconds_sum{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodePrepareResources"} 0
dra_grpc_operations_duration_seconds_count{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodePrepareResources"} 1
# HELP dra_operations_duration_seconds [ALPHA] Latency histogram in seconds for the duration of handling all ResourceClaims referenced by a pod when the pod starts or stops. Identified by the name of the operation (PrepareResources or UnprepareResources) and separated by the success of the operation. The number of failed operations is provided through the histogram's overall count.
# TYPE dra_operations_duration_seconds histogram
dra_operations_duration_seconds_bucket{is_error="false",operation_name="PrepareResources",le="+Inf"} 1
dra_operations_duration_seconds_sum{is_error="false",operation_name="PrepareResources"} 0
dra_operations_duration_seconds_count{is_error="false",operation_name="PrepareResources"} 1
`,
		},
		{
			description:                      "should fail to prepare resource for podgroup when the feature is disabled",
			draWorkloadResourceClaimsEnabled: false,
			driverName:                       driverName,
			pod:                              genTestPodWithPodGroup(),
			claim:                            genTestPodGroupClaim(claimName, driverName, deviceName, podGroupName),
			expectedClaimInfoState:           genClaimInfoState(cdiID),
			resp:                             genPrepareResourcesResponse(claimUID),
			expectedPrepareCalls:             0,
			expectedErrMsg:                   "is not allowed to use ResourceClaim ",
			expectedMetric: `# HELP dra_operations_duration_seconds [ALPHA] Latency histogram in seconds for the duration of handling all ResourceClaims referenced by a pod when the pod starts or stops. Identified by the name of the operation (PrepareResources or UnprepareResources) and separated by the success of the operation. The number of failed operations is provided through the histogram's overall count.
# TYPE dra_operations_duration_seconds histogram
dra_operations_duration_seconds_bucket{is_error="true",operation_name="PrepareResources",le="+Inf"} 1
dra_operations_duration_seconds_sum{is_error="true",operation_name="PrepareResources"} 0
dra_operations_duration_seconds_count{is_error="true",operation_name="PrepareResources"} 1
`,
		},
		{
			description:    "claim UIDs mismatch",
			driverName:     driverName,
			pod:            genTestPod(),
			claim:          genTestClaim(claimName, driverName, deviceName, podUID),
			claimInfo:      genTestClaimInfo(anotherClaimUID, []string{podUID}, false, nil),
			expectedErrMsg: fmt.Sprintf("old ResourceClaim with same name %s and different UID %s still exists", claimName, anotherClaimUID),
			expectedMetric: `# HELP dra_operations_duration_seconds [ALPHA] Latency histogram in seconds for the duration of handling all ResourceClaims referenced by a pod when the pod starts or stops. Identified by the name of the operation (PrepareResources or UnprepareResources) and separated by the success of the operation. The number of failed operations is provided through the histogram's overall count.
# TYPE dra_operations_duration_seconds histogram
dra_operations_duration_seconds_bucket{is_error="true",operation_name="PrepareResources",le="+Inf"} 1
dra_operations_duration_seconds_sum{is_error="true",operation_name="PrepareResources"} 0
dra_operations_duration_seconds_count{is_error="true",operation_name="PrepareResources"} 1
`,
		},
		{
			description: "should prepare resources with share id",
			driverName:  driverName,
			pod:         genTestPod(),
			claim: func() *resourceapi.ResourceClaim {
				claim := genTestClaim(claimName, driverName, deviceName, podUID)
				claim.Status.Allocation.Devices.Results[0].ShareID = &shareUID
				return claim
			}(),
			expectedClaimInfoState: genClaimInfoStateWithShareID(cdiID),
			resp: &drapb.NodePrepareResourcesResponse{Claims: map[string]*drapb.NodePrepareResourceResponse{
				string(claimUID): {
					Devices: []*drapb.Device{
						{
							PoolName:     poolName,
							DeviceName:   deviceName,
							RequestNames: []string{requestName},
							ShareId:      &shareID,
							CdiDeviceIds: []string{cdiID},
						},
					},
				},
			}},
			expectedPrepareCalls: 1,
			expectedMetric: `# HELP dra_grpc_operations_duration_seconds [ALPHA] Duration in seconds of the DRA gRPC operations
# TYPE dra_grpc_operations_duration_seconds histogram
dra_grpc_operations_duration_seconds_bucket{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodePrepareResources",le="+Inf"} 1
dra_grpc_operations_duration_seconds_sum{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodePrepareResources"} 0
dra_grpc_operations_duration_seconds_count{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodePrepareResources"} 1
# HELP dra_operations_duration_seconds [ALPHA] Latency histogram in seconds for the duration of handling all ResourceClaims referenced by a pod when the pod starts or stops. Identified by the name of the operation (PrepareResources or UnprepareResources) and separated by the success of the operation. The number of failed operations is provided through the histogram's overall count.
# TYPE dra_operations_duration_seconds histogram
dra_operations_duration_seconds_bucket{is_error="false",operation_name="PrepareResources",le="+Inf"} 1
dra_operations_duration_seconds_sum{is_error="false",operation_name="PrepareResources"} 0
dra_operations_duration_seconds_count{is_error="false",operation_name="PrepareResources"} 1
`,
		},
	} {
		t.Run(test.description, func(t *testing.T) {
			tCtx := ktesting.Init(t)
			backgroundCtx, cancel := context.WithCancel(tCtx)
			defer cancel()

			kubeletmetrics.Register()
			kubeletmetrics.DRAOperationsDuration.Reset()
			kubeletmetrics.DRAGRPCOperationsDuration.Reset()
			defer func() {
				require.NoError(
					t,
					metricstestutil.GatherAndCompare(
						gatherWithoutDurations,
						strings.NewReader(test.expectedMetric),
						kubeletmetrics.DRAOperationsDuration.FQName(),
						kubeletmetrics.DRAGRPCOperationsDuration.FQName(),
					),
				)
			}()

			backgroundCtx = klog.NewContext(backgroundCtx, tCtx.Logger())

			manager, err := NewManager(tCtx.Logger(), fakeKubeClient, t.TempDir())
			require.NoError(t, err, "create DRA manager")
			defer manager.Stop()
			manager.initDRAPluginManager(backgroundCtx, getFakeNode, time.Second /* very short wiping delay for testing */)

			if test.claim != nil {
				if _, err := fakeKubeClient.ResourceV1().ResourceClaims(test.pod.Namespace).Create(tCtx, test.claim, metav1.CreateOptions{}); err != nil {
					t.Fatalf("failed to create ResourceClaim %s: %+v", test.claim.Name, err)
				}
				defer func() {
					require.NoError(t, fakeKubeClient.ResourceV1().ResourceClaims(test.pod.Namespace).Delete(tCtx, test.claim.Name, metav1.DeleteOptions{}))
				}()
			}

			var pluginClientTimeout *time.Duration
			if test.wantTimeout {
				timeout := time.Millisecond * 20
				pluginClientTimeout = &timeout
			}

			draServerInfo, err := setupFakeDRADriverGRPCServer(backgroundCtx, test.wantTimeout, pluginClientTimeout, test.resp, nil, nil)
			if err != nil {
				t.Fatal(err)
			}
			defer draServerInfo.teardownFn()
			plg := manager.GetWatcherHandler()
			if err := plg.RegisterPlugin(tCtx, test.driverName, draServerInfo.socketName, []string{drapb.DRAPluginService}, pluginClientTimeout); err != nil {
				t.Fatalf("failed to register plugin %s, err: %v", test.driverName, err)
			}

			if test.claimInfo != nil {
				manager.cache.add(test.claimInfo)
			}

			featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
				features.DRAExtendedResource:       true,
				features.DRAConsumableCapacity:     true,
				features.DRAWorkloadResourceClaims: test.draWorkloadResourceClaimsEnabled,
				features.GenericWorkload:           test.draWorkloadResourceClaimsEnabled, // dependency of DRAWorkloadResourceClaims
			})
			err = manager.PrepareResources(backgroundCtx, test.pod)

			assert.Equal(t, test.expectedPrepareCalls, draServerInfo.server.prepareResourceCalls.Load())

			if test.expectedErrMsg != "" {
				assert.Error(t, err)
				if err != nil {
					assert.ErrorContains(t, err, test.expectedErrMsg)
				}
				return // PrepareResources returned an error so stopping the test case here
			}

			require.NoError(t, err)

			if test.wantResourceSkipped {
				return // resource skipped so no need to continue
			}

			// check the cache contains the expected claim info
			var podClaimName *string
			if len(test.pod.Spec.ResourceClaims) > 0 {
				podClaimName, _, err = resourceclaim.Name(test.pod, &test.pod.Spec.ResourceClaims[0])
				require.NoError(t, err)
			}
			if podClaimName == nil {
				podClaimName = &claimName
			}
			claimInfoResult, ok := manager.cache.get(*podClaimName, test.pod.Namespace)
			require.True(t, ok, "claimInfo not found in cache")
			require.True(t, claimInfoResult.PodUIDs.Has(string(test.pod.UID)), "podUIDs mismatch")
			assert.Equal(t, test.expectedClaimInfoState.ClaimUID, claimInfoResult.ClaimUID)
			assert.Equal(t, test.expectedClaimInfoState.ClaimName, claimInfoResult.ClaimName)
			assert.Equal(t, test.expectedClaimInfoState.Namespace, claimInfoResult.Namespace)
			assert.Equal(t, test.expectedClaimInfoState.DriverState, claimInfoResult.DriverState)
			assert.True(t, claimInfoResult.prepared, "ClaimInfo should be marked as prepared")
		})
	}
}

// TestPrepareResourcesWithPreparedAndNewClaim verifies that PrepareResources
// correctly handles a pod that references a mix of ResourceClaims:
// - first claim already prepared by a previous pod
// - second claim is new and needs to be prepared
func TestPrepareResourcesWithPreparedAndNewClaim(t *testing.T) {
	logger, tCtx := ktesting.NewTestContext(t)
	fakeKubeClient := fake.NewClientset()

	manager, err := NewManager(logger, fakeKubeClient, t.TempDir())
	require.NoError(t, err)
	defer manager.Stop()
	manager.initDRAPluginManager(tCtx, getFakeNode, time.Second)

	secondClaimName := fmt.Sprintf("%s-second", claimName)

	// Generate two pods where the second pod reuses an existing claim and adds a new one
	firstPod := genTestPodWithClaims(claimName)
	secondPod := genTestPodWithClaims(claimName, secondClaimName)

	firstClaim := genTestClaim(claimName, driverName, deviceName, string(firstPod.ObjectMeta.UID))
	secondClaim := genTestClaim(secondClaimName, driverName, deviceName, string(secondPod.ObjectMeta.UID))

	// Make firstClaim reserved for first and second pod
	firstClaim.Status.ReservedFor = append(
		firstClaim.Status.ReservedFor,
		resourceapi.ResourceClaimConsumerReference{UID: secondPod.ObjectMeta.UID},
	)

	_, err = fakeKubeClient.ResourceV1().ResourceClaims(namespace).Create(tCtx, firstClaim, metav1.CreateOptions{})
	require.NoError(t, err)

	_, err = fakeKubeClient.ResourceV1().ResourceClaims(namespace).Create(tCtx, secondClaim, metav1.CreateOptions{})
	require.NoError(t, err)

	respFirst := genPrepareResourcesResponse(firstClaim.UID)
	draServerInfo, err := setupFakeDRADriverGRPCServer(tCtx, false, nil, respFirst, nil, nil)
	require.NoError(t, err)
	defer draServerInfo.teardownFn()

	plg := manager.GetWatcherHandler()
	require.NoError(t, plg.RegisterPlugin(tCtx, driverName, draServerInfo.socketName, []string{drapb.DRAPluginService}, nil))

	err = manager.PrepareResources(tCtx, firstPod)
	require.NoError(t, err)

	assert.Equal(
		t, uint32(1),
		draServerInfo.server.prepareResourceCalls.Load(),
		"first pod should trigger one prepare call",
	)

	respSecond := genPrepareResourcesResponse(secondClaim.UID)
	draServerInfo.server.prepareResourcesResponse = respSecond

	err = manager.PrepareResources(tCtx, secondPod)
	require.NoError(t, err)

	// second pod triggered exactly one prepare call (new claim only) + previous one call
	assert.Equal(
		t, uint32(2),
		draServerInfo.server.prepareResourceCalls.Load(),
		"second pod should trigger one prepare call for the new claim",
	)

	for _, claimName := range []string{firstClaim.Name, secondClaim.Name} {
		claimInfo, exists := manager.cache.get(claimName, namespace)
		require.True(t, exists, "claim %s should exist in cache", claimName)
		assert.True(t, claimInfo.prepared, "claim %s should be marked as prepared", claimName)
	}
}

// countingCheckpointer counts Store calls and fails them with storeErrs in order. A nil error stores normally.
type countingCheckpointer struct {
	state.Checkpointer
	stores    int
	storeErrs []error
}

func (c *countingCheckpointer) Store(checkpoint *state.Checkpoint) error {
	c.stores++
	if len(c.storeErrs) > 0 {
		err := c.storeErrs[0]
		c.storeErrs = c.storeErrs[1:]
		if err != nil {
			return err
		}
	}
	return c.Checkpointer.Store(checkpoint)
}

type checkpointTest struct {
	client       *fake.Clientset
	stateDir     string
	manager      *Manager
	checkpointer *countingCheckpointer
	driver       *fakeDRADriverGRPCServer
}

// newCheckpointTest returns a manager with a registered fake driver
// which answers NodePrepareResources with prepareResponse.
func newCheckpointTest(tCtx ktesting.TContext, prepareResponse *drapb.NodePrepareResourcesResponse) *checkpointTest {
	tCtx.Helper()
	client := fake.NewClientset()
	stateDir := tCtx.TempDir()
	manager, err := NewManager(tCtx.Logger(), client, stateDir)
	require.NoError(tCtx, err)
	tCtx.Cleanup(manager.Stop)
	manager.initDRAPluginManager(tCtx, getFakeNode, time.Second)
	checkpointer := &countingCheckpointer{Checkpointer: manager.cache.checkpointer}
	manager.cache.checkpointer = checkpointer
	draServerInfo, err := setupFakeDRADriverGRPCServer(tCtx, false, nil, prepareResponse, nil, nil)
	require.NoError(tCtx, err)
	tCtx.Cleanup(draServerInfo.teardownFn)
	require.NoError(tCtx, manager.GetWatcherHandler().RegisterPlugin(tCtx, driverName, draServerInfo.socketName, []string{drapb.DRAPluginService}, nil))
	return &checkpointTest{client: client, stateDir: stateDir, manager: manager, checkpointer: checkpointer, driver: draServerInfo.server}
}

// createClaims creates a claim with a device of the fake driver for each name,
// reserved for the pods.
func (c *checkpointTest) createClaims(tCtx ktesting.TContext, names []string, pods ...*v1.Pod) {
	tCtx.Helper()
	for _, name := range names {
		claim := genTestClaim(name, driverName, deviceName, string(pods[0].UID))
		for _, pod := range pods[1:] {
			claim.Status.ReservedFor = append(claim.Status.ReservedFor, resourceapi.ResourceClaimConsumerReference{UID: pod.UID})
		}
		_, err := c.client.ResourceV1().ResourceClaims(namespace).Create(tCtx, claim, metav1.CreateOptions{})
		require.NoError(tCtx, err)
	}
}

// prepareStaleClaim prepares claimName for the pod "another-pod-uid" and then
// deletes the claim, like for a force-deleted pod. The cache keeps the old claim.
func (c *checkpointTest) prepareStaleClaim(tCtx ktesting.TContext) {
	tCtx.Helper()
	oldPod := genTestPodWithClaims(claimName)
	oldPod.UID = "another-pod-uid"
	claim := genTestClaim(claimName, driverName, deviceName, string(oldPod.UID))
	claim.UID = "another-claim-uid"
	_, err := c.client.ResourceV1().ResourceClaims(namespace).Create(tCtx, claim, metav1.CreateOptions{})
	require.NoError(tCtx, err)
	require.NoError(tCtx, c.manager.PrepareResources(tCtx, oldPod))
	require.NoError(tCtx, c.client.ResourceV1().ResourceClaims(namespace).Delete(tCtx, claimName, metav1.DeleteOptions{}))
}

// checkpointedPods returns the pod UIDs in the checkpoint by claim name.
func (c *checkpointTest) checkpointedPods(tCtx ktesting.TContext) map[string][]string {
	tCtx.Helper()
	checkpoint, err := c.checkpointer.GetOrCreate()
	require.NoError(tCtx, err)
	claimInfos, err := checkpoint.GetClaimInfoStateList()
	require.NoError(tCtx, err)
	pods := make(map[string][]string)
	for _, info := range claimInfos {
		pods[info.ClaimName] = sets.List(info.PodUIDs)
	}
	return pods
}

// cachedPods returns the pod UIDs in the claim info cache by claim name.
func (c *checkpointTest) cachedPods() map[string][]string {
	c.manager.cache.RLock()
	defer c.manager.cache.RUnlock()
	pods := make(map[string][]string)
	for _, info := range c.manager.cache.claimInfo {
		pods[info.ClaimName] = sets.List(info.PodUIDs)
	}
	return pods
}

func TestPrepareResourcesCheckpointWrites(t *testing.T) {
	for name, tc := range map[string]struct {
		claims int
		again  bool // The same pod is prepared before.
		shared bool // Another pod prepares the claims before.
		writes int  // Writes of the last PrepareResources call.
	}{
		"no claims":          {claims: 0, writes: 0},
		"one claim":          {claims: 1, writes: 2},
		"many claims":        {claims: 20, writes: 2},
		"many claims again":  {claims: 20, again: true, writes: 0},
		"claim of other pod": {claims: 1, shared: true, writes: 1},
	} {
		t.Run(name, func(t *testing.T) {
			tCtx := ktesting.Init(t)
			names := make([]string, tc.claims)
			response := &drapb.NodePrepareResourcesResponse{Claims: map[string]*drapb.NodePrepareResourceResponse{}}
			for i := range names {
				names[i] = fmt.Sprintf("%s-%d", claimName, i)
				response.Claims[names[i]+"-uid"] = &drapb.NodePrepareResourceResponse{}
			}
			c := newCheckpointTest(tCtx, response)
			pod := genTestPodWithClaims(names...)
			pods := []*v1.Pod{pod}
			if tc.shared {
				pods = append(pods, genTestPodWithClaims(names...))
			}
			c.createClaims(tCtx, names, pods...)
			for _, otherPod := range pods[1:] {
				require.NoError(tCtx, c.manager.PrepareResources(tCtx, otherPod))
			}
			if tc.again {
				require.NoError(tCtx, c.manager.PrepareResources(tCtx, pod))
			}
			c.checkpointer.stores = 0
			require.NoError(tCtx, c.manager.PrepareResources(tCtx, pod))
			assert.Len(tCtx, c.checkpointedPods(tCtx), tc.claims, "checkpointed claims")
			assert.Equal(tCtx, tc.writes, c.checkpointer.stores, "checkpoint writes")
		})
	}
}

// TestPrepareResourcesCheckpointOnFailure checks that a failed prepare leaves
// the pod in the checkpoint, so that it gets unprepared also after a restart.
func TestPrepareResourcesCheckpointOnFailure(t *testing.T) {
	failure := &drapb.NodePrepareResourcesResponse{Claims: map[string]*drapb.NodePrepareResourceResponse{
		"claim-a-uid": {Error: "boom"},
	}}
	for name, tc := range map[string]struct {
		staleClaim bool
		expectErr  string
	}{
		"NodePrepareResources fails":         {expectErr: "boom"},
		"error for second claim before RPCs": {staleClaim: true, expectErr: "old ResourceClaim with same name " + claimName},
	} {
		t.Run(name, func(t *testing.T) {
			tCtx := ktesting.Init(t)
			c := newCheckpointTest(tCtx, nil)
			claims := []string{"claim-a"}
			if tc.staleClaim {
				c.prepareStaleClaim(tCtx)
				claims = append(claims, claimName)
			}
			pod := genTestPodWithClaims(claims...)
			c.createClaims(tCtx, claims, pod)
			c.driver.prepareResourcesResponse = failure
			require.ErrorContains(tCtx, c.manager.PrepareResources(tCtx, pod), tc.expectErr)
			assert.Equal(tCtx, []string{string(pod.UID)}, c.checkpointedPods(tCtx)["claim-a"], "pods of claim-a in the checkpoint")
		})
	}
}

// TestPrepareResourcesCheckpointWriteFailure checks that a failed write stops
// prepare before NodePrepareResources and undoes the cache changes of the call.
func TestPrepareResourcesCheckpointWriteFailure(t *testing.T) {
	for name, tc := range map[string]struct {
		claims      []string
		staleClaim  bool
		sharedClaim bool // Another pod prepares the claims before.
		expectErrs  []string
		expectPods  map[string][]string // Pods by claim name in the cache after the failure.
	}{
		"write fails": {
			claims:     []string{"claim-a"},
			expectErrs: []string{"checkpoint ResourceClaim cache: disk full"},
			expectPods: map[string][]string{},
		},
		"write fails after another error": {
			claims:     []string{"claim-a", claimName},
			staleClaim: true,
			expectErrs: []string{"old ResourceClaim with same name " + claimName, "checkpoint ResourceClaim cache: disk full"},
			expectPods: map[string][]string{claimName: {"another-pod-uid"}},
		},
		"write fails for a shared claim": {
			claims:      []string{claimName},
			sharedClaim: true,
			expectErrs:  []string{"checkpoint ResourceClaim cache: disk full"},
			expectPods:  map[string][]string{claimName: {"another-pod-uid"}},
		},
	} {
		t.Run(name, func(t *testing.T) {
			tCtx := ktesting.Init(t)
			c := newCheckpointTest(tCtx, nil)
			if tc.staleClaim {
				c.prepareStaleClaim(tCtx)
			}
			pod := genTestPodWithClaims(tc.claims...)
			pods := []*v1.Pod{pod}
			if tc.sharedClaim {
				otherPod := genTestPodWithClaims(tc.claims...)
				otherPod.UID = "another-pod-uid"
				pods = append(pods, otherPod)
			}
			c.createClaims(tCtx, tc.claims, pods...)
			for _, otherPod := range pods[1:] {
				require.NoError(tCtx, c.manager.PrepareResources(tCtx, otherPod))
			}
			prepareCalls := c.driver.prepareResourceCalls.Load()
			c.checkpointer.storeErrs = []error{errors.New("disk full")}
			err := c.manager.PrepareResources(tCtx, pod)
			for _, expectErr := range tc.expectErrs {
				require.ErrorContains(tCtx, err, expectErr)
			}
			assert.Equal(tCtx, prepareCalls, c.driver.prepareResourceCalls.Load(), "NodePrepareResources calls")
			assert.Equal(tCtx, tc.expectPods, c.cachedPods(), "pods by claim in the cache")
		})
	}
}

// TestPrepareResourcesCheckpointRetry checks that PrepareResources succeeds
// only after the prepared devices are in the checkpoint.
func TestPrepareResourcesCheckpointRetry(t *testing.T) {
	tCtx := ktesting.Init(t)
	c := newCheckpointTest(tCtx, nil)
	pod := genTestPodWithClaims(claimName)
	c.createClaims(tCtx, []string{claimName}, pod)
	c.checkpointer.storeErrs = []error{nil, errors.New("disk full"), errors.New("disk full")}
	require.ErrorContains(tCtx, c.manager.PrepareResources(tCtx, pod), "disk full")

	// A failed retry keeps the reference of the prepared claim.
	require.ErrorContains(tCtx, c.manager.PrepareResources(tCtx, pod), "disk full")
	assert.Equal(tCtx, map[string][]string{claimName: {string(pod.UID)}}, c.cachedPods(), "pods by claim in the cache")

	// A pod without claims does not write, although the last write failed.
	c.checkpointer.stores = 0
	require.NoError(tCtx, c.manager.PrepareResources(tCtx, genTestPodWithClaims()))
	assert.Zero(tCtx, c.checkpointer.stores, "checkpoint writes for a pod without claims")

	require.NoError(tCtx, c.manager.PrepareResources(tCtx, pod))
	assert.Equal(tCtx, 1, c.checkpointer.stores, "checkpoint writes of the retry")
	require.NoError(tCtx, c.manager.PrepareResources(tCtx, pod))
	assert.Equal(tCtx, 1, c.checkpointer.stores, "checkpoint writes after a successful write")
	assert.Equal(tCtx, uint32(1), c.driver.prepareResourceCalls.Load(), "NodePrepareResources calls")

	// The restarted kubelet reads the claim info cache from the checkpoint.
	restarted, err := NewManager(tCtx.Logger(), c.client, c.stateDir)
	require.NoError(tCtx, err)
	info, err := restarted.GetResources(pod, &pod.Spec.Containers[0])
	require.NoError(tCtx, err)
	assert.Len(tCtx, info.CDIDevices, 1, "CDI devices after a kubelet restart")
}

// TestPrepareResourcesAfterRestartIsIdempotent is a regression test for
// https://github.com/kubernetes/kubernetes/issues/140471: re-preparing an
// already-prepared claim after a kubelet restart used to append the
// NodePrepareResources response onto the checkpoint-restored device list
// instead of replacing it, so the device list (and the checkpoint) doubled
// on every restart. A second Manager built on the same state directory
// simulates the restart, since it restores ClaimInfo from the checkpoint
// with prepared=false.
func TestPrepareResourcesAfterRestartIsIdempotent(t *testing.T) {
	logger, tCtx := ktesting.NewTestContext(t)
	fakeKubeClient := fake.NewClientset()
	stateDir := t.TempDir()

	pod := genTestPodWithClaims(claimName)
	claim := genTestClaim(claimName, driverName, deviceName, string(pod.ObjectMeta.UID))
	_, err := fakeKubeClient.ResourceV1().ResourceClaims(namespace).Create(tCtx, claim, metav1.CreateOptions{})
	require.NoError(t, err)

	resp := genPrepareResourcesResponse(claim.UID)
	draServerInfo, err := setupFakeDRADriverGRPCServer(tCtx, false, nil, resp, nil, nil)
	require.NoError(t, err)
	defer draServerInfo.teardownFn()

	startManager := func() *Manager {
		t.Helper()
		m, err := NewManager(logger, fakeKubeClient, stateDir)
		require.NoError(t, err)
		m.initDRAPluginManager(tCtx, getFakeNode, time.Second)
		require.NoError(t, m.GetWatcherHandler().RegisterPlugin(
			tCtx, driverName, draServerInfo.socketName, []string{drapb.DRAPluginService}, nil))
		return m
	}

	firstManager := startManager()
	require.NoError(t, firstManager.PrepareResources(tCtx, pod))
	require.Equal(t, uint32(1), draServerInfo.server.prepareResourceCalls.Load(),
		"first prepare should call NodePrepareResources once")

	claimInfo, exists := firstManager.cache.get(claim.Name, namespace)
	require.True(t, exists)
	require.Len(t, claimInfo.DriverState[driverName].Devices, 1, "one device after first prepare")

	// Stop the first Manager so the second one below can take over the same
	// state directory, as a restarted kubelet would.
	firstManager.Stop()

	// After the restart the driver reports a different CDI device ID. If
	// re-prepare replaced the restored devices with the response, the cache
	// holds only the new ID; if it appended, both IDs would be present; if it
	// skipped NodePrepareResources, only the old ID would remain.
	restartedCDIID := cdiID + "-restarted"
	restartedResp := genPrepareResourcesResponse(claim.UID)
	restartedResp.Claims[string(claim.UID)].Devices[0].CdiDeviceIds = []string{restartedCDIID}
	draServerInfo.server.prepareResourcesResponse = restartedResp

	// The second Manager restores ClaimInfo from the checkpoint, always with
	// prepared=false, so PrepareResources calls NodePrepareResources again.
	secondManager := startManager()

	restoredClaimInfo, exists := secondManager.cache.get(claim.Name, namespace)
	require.True(t, exists, "claim info should be restored from checkpoint")
	assert.False(t, restoredClaimInfo.prepared, "restored claim info is never marked prepared")

	require.NoError(t, secondManager.PrepareResources(tCtx, pod))
	require.Equal(t, uint32(2), draServerInfo.server.prepareResourceCalls.Load(),
		"re-prepare after restart must call NodePrepareResources again")

	claimInfo, exists = secondManager.cache.get(claim.Name, namespace)
	require.True(t, exists)
	devices := claimInfo.DriverState[driverName].Devices
	require.Len(t, devices, 1, "device list must stay at one entry after restart + re-prepare, not double")
	assert.Equal(t, []string{restartedCDIID}, devices[0].CDIDeviceIDs,
		"re-prepare must replace the checkpoint-restored device with the driver's new response")

	// The original bug grew the checkpoint, not just the in-memory cache, so
	// restart once more and check what was actually persisted.
	secondManager.Stop()
	thirdManager := startManager()
	defer thirdManager.Stop()

	persistedClaimInfo, exists := thirdManager.cache.get(claim.Name, namespace)
	require.True(t, exists, "claim info should be restored from checkpoint")
	persisted := persistedClaimInfo.DriverState[driverName].Devices
	require.Len(t, persisted, 1, "checkpoint must hold one device after restart + re-prepare, not two")
	assert.Equal(t, []string{restartedCDIID}, persisted[0].CDIDeviceIDs,
		"checkpoint must hold the device from the re-prepare response")
}

// TestPrepareResourcesWithUnpreparingClaim is a regression test for the race
// where reconcileLoop-initiated (or otherwise concurrent) unprepareResources
// has committed to calling NodeUnprepareResources on a claim, released the
// cache lock during the RPC, and prepareResources for a different pod would
// otherwise attach itself to the still-cached-but-being-torn-down claim.
// PrepareResources must refuse to touch a claim marked as unpreparing.
func TestPrepareResourcesWithUnpreparingClaim(t *testing.T) {
	logger, tCtx := ktesting.NewTestContext(t)
	fakeKubeClient := fake.NewClientset()

	manager, err := NewManager(logger, fakeKubeClient, t.TempDir())
	require.NoError(t, err)
	manager.initDRAPluginManager(tCtx, getFakeNode, time.Second)

	pod := genTestPod()
	claim := genTestClaim(claimName, driverName, deviceName, podUID)
	_, err = fakeKubeClient.ResourceV1().ResourceClaims(namespace).Create(tCtx, claim, metav1.CreateOptions{})
	require.NoError(t, err)

	draServerInfo, err := setupFakeDRADriverGRPCServer(tCtx, false, nil, genPrepareResourcesResponse(claim.UID), nil, nil)
	require.NoError(t, err)
	defer draServerInfo.teardownFn()

	plg := manager.GetWatcherHandler()
	require.NoError(t, plg.RegisterPlugin(tCtx, driverName, draServerInfo.socketName, []string{drapb.DRAPluginService}, nil))

	// Seed the cache with a claimInfo that is fully prepared for another
	// pod and marked as unpreparing (mimicking the state after
	// unprepareResources has committed to calling NodeUnprepareResources
	// but before the terminal cache delete). The other pod is still
	// referenced so we can also check its reference survives.
	existing := genTestClaimInfo(claimUID, []string{"another-pod-uid"}, true, nil)
	existing.setUnpreparing()
	manager.cache.add(existing)

	err = manager.PrepareResources(tCtx, pod)
	require.Error(t, err, "PrepareResources must fail while the claim is being unprepared")

	assert.Equal(t, uint32(0), draServerInfo.server.prepareResourceCalls.Load(),
		"driver must not be called while the claim is being unprepared")

	// The seeded claimInfo must be untouched: no new pod reference, still
	// unpreparing, still prepared, other pod's reference intact.
	cached, ok := manager.cache.get(claimName, namespace)
	require.True(t, ok, "claim info must still be in the cache")
	assert.False(t, cached.PodUIDs.Has(string(pod.UID)),
		"failing PrepareResources must not have added this pod to PodUIDs")
	assert.True(t, cached.PodUIDs.Has("another-pod-uid"),
		"other pod's reference must survive")
	assert.True(t, cached.isUnpreparing(),
		"unpreparing flag must still be set")
}

func TestUnprepareResources(t *testing.T) {
	fakeKubeClient := fake.NewSimpleClientset()
	for _, test := range []struct {
		description         string
		driverName          string
		pod                 *v1.Pod
		claimInfo           *ClaimInfo
		claim               *resourceapi.ResourceClaim
		resp                *drapb.NodeUnprepareResourcesResponse
		wantTimeout         bool
		wantResourceSkipped bool

		expectedUnprepareCalls uint32
		expectedErrMsg         string
		expectedMetric         string
	}{
		{
			description: "unknown driver",
			driverName:  driverName,
			pod:         genTestPod(),
			claimInfo: &ClaimInfo{
				ClaimInfoState: state.ClaimInfoState{
					ClaimUID:  claimUID,
					ClaimName: claimName,
					Namespace: namespace,
					PodUIDs:   sets.New[string](string(podUID)),
					DriverState: map[string]state.DriverState{
						"unknown-driver": {
							Devices: []state.Device{{
								PoolName:     poolName,
								DeviceName:   deviceName,
								RequestNames: []string{requestName},
								CDIDeviceIDs: []string{"random-cdi-id"},
							}},
						},
					},
				},
				prepared: true,
			},
			expectedErrMsg:         "unprepare dynamic resources: DRA driver unknown-driver is not registered",
			expectedUnprepareCalls: 0,
			expectedMetric: `# HELP dra_operations_duration_seconds [ALPHA] Latency histogram in seconds for the duration of handling all ResourceClaims referenced by a pod when the pod starts or stops. Identified by the name of the operation (PrepareResources or UnprepareResources) and separated by the success of the operation. The number of failed operations is provided through the histogram's overall count.
# TYPE dra_operations_duration_seconds histogram
dra_operations_duration_seconds_bucket{is_error="true",operation_name="UnprepareResources",le="+Inf"} 1
dra_operations_duration_seconds_sum{is_error="true",operation_name="UnprepareResources"} 0
dra_operations_duration_seconds_count{is_error="true",operation_name="UnprepareResources"} 1
`,
		},
		{
			description:         "resource claim referenced by other pod(s)",
			driverName:          driverName,
			pod:                 genTestPod(),
			claimInfo:           genTestClaimInfo(claimUID, []string{podUID, "another-pod-uid"}, true, nil),
			wantResourceSkipped: true,
			expectedMetric: `# HELP dra_operations_duration_seconds [ALPHA] Latency histogram in seconds for the duration of handling all ResourceClaims referenced by a pod when the pod starts or stops. Identified by the name of the operation (PrepareResources or UnprepareResources) and separated by the success of the operation. The number of failed operations is provided through the histogram's overall count.
# TYPE dra_operations_duration_seconds histogram
dra_operations_duration_seconds_bucket{is_error="false",operation_name="UnprepareResources",le="+Inf"} 1
dra_operations_duration_seconds_sum{is_error="false",operation_name="UnprepareResources"} 0
dra_operations_duration_seconds_count{is_error="false",operation_name="UnprepareResources"} 1
`,
		},
		{
			description:            "should timeout",
			driverName:             driverName,
			pod:                    genTestPod(),
			claimInfo:              genTestClaimInfo(claimUID, []string{podUID}, true, nil),
			wantTimeout:            true,
			expectedUnprepareCalls: 1,
			expectedErrMsg:         "NodeUnprepareResources: rpc error: code = DeadlineExceeded",
			expectedMetric: `# HELP dra_grpc_operations_duration_seconds [ALPHA] Duration in seconds of the DRA gRPC operations
# TYPE dra_grpc_operations_duration_seconds histogram
dra_grpc_operations_duration_seconds_bucket{driver_name="test-driver",grpc_status_code="DeadlineExceeded",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodeUnprepareResources",le="+Inf"} 1
dra_grpc_operations_duration_seconds_sum{driver_name="test-driver",grpc_status_code="DeadlineExceeded",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodeUnprepareResources"} 0
dra_grpc_operations_duration_seconds_count{driver_name="test-driver",grpc_status_code="DeadlineExceeded",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodeUnprepareResources"} 1
# HELP dra_operations_duration_seconds [ALPHA] Latency histogram in seconds for the duration of handling all ResourceClaims referenced by a pod when the pod starts or stops. Identified by the name of the operation (PrepareResources or UnprepareResources) and separated by the success of the operation. The number of failed operations is provided through the histogram's overall count.
# TYPE dra_operations_duration_seconds histogram
dra_operations_duration_seconds_bucket{is_error="true",operation_name="UnprepareResources",le="+Inf"} 1
dra_operations_duration_seconds_sum{is_error="true",operation_name="UnprepareResources"} 0
dra_operations_duration_seconds_count{is_error="true",operation_name="UnprepareResources"} 1
`,
		},
		{
			description:            "should fail when driver returns empty response",
			driverName:             driverName,
			pod:                    genTestPod(),
			claimInfo:              genTestClaimInfo(claimUID, []string{podUID}, true, nil),
			resp:                   &drapb.NodeUnprepareResourcesResponse{Claims: map[string]*drapb.NodeUnprepareResourceResponse{}},
			expectedUnprepareCalls: 1,
			expectedErrMsg:         "NodeUnprepareResources skipped 1 ResourceClaims",
			expectedMetric: `# HELP dra_grpc_operations_duration_seconds [ALPHA] Duration in seconds of the DRA gRPC operations
# TYPE dra_grpc_operations_duration_seconds histogram
dra_grpc_operations_duration_seconds_bucket{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodeUnprepareResources",le="+Inf"} 1
dra_grpc_operations_duration_seconds_sum{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodeUnprepareResources"} 0
dra_grpc_operations_duration_seconds_count{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodeUnprepareResources"} 1
# HELP dra_operations_duration_seconds [ALPHA] Latency histogram in seconds for the duration of handling all ResourceClaims referenced by a pod when the pod starts or stops. Identified by the name of the operation (PrepareResources or UnprepareResources) and separated by the success of the operation. The number of failed operations is provided through the histogram's overall count.
# TYPE dra_operations_duration_seconds histogram
dra_operations_duration_seconds_bucket{is_error="true",operation_name="UnprepareResources",le="+Inf"} 1
dra_operations_duration_seconds_sum{is_error="true",operation_name="UnprepareResources"} 0
dra_operations_duration_seconds_count{is_error="true",operation_name="UnprepareResources"} 1
`,
		},
		{
			description:            "should unprepare already prepared extended resource backed by DRA",
			driverName:             driverName,
			pod:                    genTestPodWithExtendedResource(),
			claim:                  genTestClaimWithExtendedResource(claimName, driverName, deviceName, podUID),
			claimInfo:              genTestClaimInfoWithExtendedResource([]string{podUID}, true),
			expectedUnprepareCalls: 1,
			expectedMetric: `# HELP dra_grpc_operations_duration_seconds [ALPHA] Duration in seconds of the DRA gRPC operations
# TYPE dra_grpc_operations_duration_seconds histogram
dra_grpc_operations_duration_seconds_bucket{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodeUnprepareResources",le="+Inf"} 1
dra_grpc_operations_duration_seconds_sum{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodeUnprepareResources"} 0
dra_grpc_operations_duration_seconds_count{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodeUnprepareResources"} 1
# HELP dra_operations_duration_seconds [ALPHA] Latency histogram in seconds for the duration of handling all ResourceClaims referenced by a pod when the pod starts or stops. Identified by the name of the operation (PrepareResources or UnprepareResources) and separated by the success of the operation. The number of failed operations is provided through the histogram's overall count.
# TYPE dra_operations_duration_seconds histogram
dra_operations_duration_seconds_bucket{is_error="false",operation_name="UnprepareResources",le="+Inf"} 1
dra_operations_duration_seconds_sum{is_error="false",operation_name="UnprepareResources"} 0
dra_operations_duration_seconds_count{is_error="false",operation_name="UnprepareResources"} 1
`,
		},
		{
			description:            "should unprepare already prepared resource",
			driverName:             driverName,
			pod:                    genTestPod(),
			claim:                  genTestClaim(claimName, driverName, deviceName, podUID),
			claimInfo:              genTestClaimInfo(claimUID, []string{podUID}, true, nil),
			expectedUnprepareCalls: 1,
			expectedMetric: `# HELP dra_grpc_operations_duration_seconds [ALPHA] Duration in seconds of the DRA gRPC operations
# TYPE dra_grpc_operations_duration_seconds histogram
dra_grpc_operations_duration_seconds_bucket{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodeUnprepareResources",le="+Inf"} 1
dra_grpc_operations_duration_seconds_sum{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodeUnprepareResources"} 0
dra_grpc_operations_duration_seconds_count{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodeUnprepareResources"} 1
# HELP dra_operations_duration_seconds [ALPHA] Latency histogram in seconds for the duration of handling all ResourceClaims referenced by a pod when the pod starts or stops. Identified by the name of the operation (PrepareResources or UnprepareResources) and separated by the success of the operation. The number of failed operations is provided through the histogram's overall count.
# TYPE dra_operations_duration_seconds histogram
dra_operations_duration_seconds_bucket{is_error="false",operation_name="UnprepareResources",le="+Inf"} 1
dra_operations_duration_seconds_sum{is_error="false",operation_name="UnprepareResources"} 0
dra_operations_duration_seconds_count{is_error="false",operation_name="UnprepareResources"} 1
`,
		},
		{
			// Regression test for https://github.com/kubernetes/kubernetes/issues/139772: the pod references its
			// claim via a template, but Status.ResourceClaimStatuses is empty
			// (an external component overwrote the status). resourceclaim.Name
			// returns ErrClaimNotFound, so the claim name must come from the
			// cache instead. Previously this wedged the pod in terminating.
			description:            "should unprepare using cache when ResourceClaimStatuses is missing",
			driverName:             driverName,
			pod:                    genTestPodWithClaimTemplateNoStatus(),
			claim:                  genTestClaim(claimName, driverName, deviceName, podUID),
			claimInfo:              genTestClaimInfo(claimUID, []string{podUID}, true, nil),
			expectedUnprepareCalls: 1,
			expectedMetric: `# HELP dra_grpc_operations_duration_seconds [ALPHA] Duration in seconds of the DRA gRPC operations
# TYPE dra_grpc_operations_duration_seconds histogram
dra_grpc_operations_duration_seconds_bucket{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodeUnprepareResources",le="+Inf"} 1
dra_grpc_operations_duration_seconds_sum{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodeUnprepareResources"} 0
dra_grpc_operations_duration_seconds_count{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodeUnprepareResources"} 1
# HELP dra_operations_duration_seconds [ALPHA] Latency histogram in seconds for the duration of handling all ResourceClaims referenced by a pod when the pod starts or stops. Identified by the name of the operation (PrepareResources or UnprepareResources) and separated by the success of the operation. The number of failed operations is provided through the histogram's overall count.
# TYPE dra_operations_duration_seconds histogram
dra_operations_duration_seconds_bucket{is_error="false",operation_name="UnprepareResources",le="+Inf"} 1
dra_operations_duration_seconds_sum{is_error="false",operation_name="UnprepareResources"} 0
dra_operations_duration_seconds_count{is_error="false",operation_name="UnprepareResources"} 1
`,
		},
		{
			// Regression test for the pod reference guard in unprepareResources:
			// if the claimInfo does not reference this pod, NodeUnprepareResources
			// must not be called.
			description:            "should skip unprepare for pod that never prepared the claim",
			driverName:             driverName,
			pod:                    genTestPod(), // pod UID = podUID
			claim:                  genTestClaim(claimName, driverName, deviceName, podUID),
			claimInfo:              genTestClaimInfo(claimUID, []string{"another-pod-uid"}, true, nil),
			wantResourceSkipped:    true,
			expectedUnprepareCalls: 0,
			expectedMetric: `# HELP dra_operations_duration_seconds [ALPHA] Latency histogram in seconds for the duration of handling all ResourceClaims referenced by a pod when the pod starts or stops. Identified by the name of the operation (PrepareResources or UnprepareResources) and separated by the success of the operation. The number of failed operations is provided through the histogram's overall count.
# TYPE dra_operations_duration_seconds histogram
dra_operations_duration_seconds_bucket{is_error="false",operation_name="UnprepareResources",le="+Inf"} 1
dra_operations_duration_seconds_sum{is_error="false",operation_name="UnprepareResources"} 0
dra_operations_duration_seconds_count{is_error="false",operation_name="UnprepareResources"} 1
`,
		},
		{
			description:            "should unprepare resource when driver returns nil value",
			driverName:             driverName,
			pod:                    genTestPod(),
			claimInfo:              genTestClaimInfo(claimUID, []string{podUID}, true, nil),
			resp:                   &drapb.NodeUnprepareResourcesResponse{Claims: map[string]*drapb.NodeUnprepareResourceResponse{string(claimUID): nil}},
			expectedUnprepareCalls: 1,
			expectedMetric: `# HELP dra_grpc_operations_duration_seconds [ALPHA] Duration in seconds of the DRA gRPC operations
# TYPE dra_grpc_operations_duration_seconds histogram
dra_grpc_operations_duration_seconds_bucket{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodeUnprepareResources",le="+Inf"} 1
dra_grpc_operations_duration_seconds_sum{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodeUnprepareResources"} 0
dra_grpc_operations_duration_seconds_count{driver_name="test-driver",grpc_status_code="OK",method_name="/k8s.io.kubelet.pkg.apis.dra.v1.DRAPlugin/NodeUnprepareResources"} 1
# HELP dra_operations_duration_seconds [ALPHA] Latency histogram in seconds for the duration of handling all ResourceClaims referenced by a pod when the pod starts or stops. Identified by the name of the operation (PrepareResources or UnprepareResources) and separated by the success of the operation. The number of failed operations is provided through the histogram's overall count.
# TYPE dra_operations_duration_seconds histogram
dra_operations_duration_seconds_bucket{is_error="false",operation_name="UnprepareResources",le="+Inf"} 1
dra_operations_duration_seconds_sum{is_error="false",operation_name="UnprepareResources"} 0
dra_operations_duration_seconds_count{is_error="false",operation_name="UnprepareResources"} 1
`,
		},
	} {
		t.Run(test.description, func(t *testing.T) {
			tCtx := ktesting.Init(t)

			kubeletmetrics.Register()
			kubeletmetrics.DRAOperationsDuration.Reset()
			kubeletmetrics.DRAGRPCOperationsDuration.Reset()
			defer func() {
				require.NoError(
					t,
					metricstestutil.GatherAndCompare(
						gatherWithoutDurations,
						strings.NewReader(test.expectedMetric),
						kubeletmetrics.DRAOperationsDuration.FQName(),
						kubeletmetrics.DRAGRPCOperationsDuration.FQName(),
					),
				)
			}()

			var pluginClientTimeout *time.Duration
			if test.wantTimeout {
				timeout := time.Millisecond * 20
				pluginClientTimeout = &timeout
			}

			draServerInfo, err := setupFakeDRADriverGRPCServer(tCtx, test.wantTimeout, pluginClientTimeout, nil, test.resp, nil)
			if err != nil {
				t.Fatal(err)
			}
			defer draServerInfo.teardownFn()

			manager, err := NewManager(tCtx.Logger(), fakeKubeClient, t.TempDir())
			require.NoError(t, err, "create DRA manager")
			defer manager.Stop()
			manager.initDRAPluginManager(tCtx, getFakeNode, time.Second /* very short wiping delay for testing */)

			plg := manager.GetWatcherHandler()
			if err := plg.RegisterPlugin(tCtx, test.driverName, draServerInfo.socketName, []string{drapb.DRAPluginService}, pluginClientTimeout); err != nil {
				t.Fatalf("failed to register plugin %s, err: %v", test.driverName, err)
			}

			if test.claimInfo != nil {
				manager.cache.add(test.claimInfo)
			}

			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DRAExtendedResource, true)
			err = manager.UnprepareResources(tCtx, test.pod)

			assert.Equal(t, test.expectedUnprepareCalls, draServerInfo.server.unprepareResourceCalls.Load())

			if test.expectedErrMsg != "" {
				assert.Error(t, err)
				if err != nil {
					assert.ErrorContains(t, err, test.expectedErrMsg)
				}
				return // PrepareResources returned an error so stopping the test case here
			}

			require.NoError(t, err)

			if test.wantResourceSkipped {
				if test.claimInfo != nil && len(test.claimInfo.PodUIDs) > 0 {
					cachedClaim, exists := manager.cache.get(test.claimInfo.ClaimName, test.claimInfo.Namespace)
					require.True(t, exists, "ClaimInfo should still exist if skipped")
					assert.False(t, cachedClaim.PodUIDs.Has(string(test.pod.UID)), "Pod UID should not remain in skipped claim")
					// Any pod UIDs that belonged to other pods must survive the
					// no-op unprepare — this guards against wrongly tearing
					// down a claim owned by another pod.
					for uid := range test.claimInfo.PodUIDs {
						if uid == string(test.pod.UID) {
							continue
						}
						assert.True(t, cachedClaim.PodUIDs.Has(uid), "other pod UID %q must still reference the claim", uid)
					}
				}
				return // resource skipped so no need to continue
			}

			// Check cache was cleared only on successful unprepare
			var podClaimName *string
			if len(test.pod.Spec.ResourceClaims) > 0 {
				// The claim name may not be derivable from the pod (e.g. when
				// Status.ResourceClaimStatuses is missing, as in #139772). That
				// is fine: we fall back to the known claimName constant below.
				podClaimName, _, _ = resourceclaim.Name(test.pod, &test.pod.Spec.ResourceClaims[0])
			}
			claimName := claimName
			if podClaimName == nil {
				podClaimName = &claimName
			}
			assert.False(t, manager.cache.contains(*podClaimName, test.pod.Namespace), "claimInfo should not be found after successful unprepare")
		})
	}
}

func TestPodMightNeedToUnprepareResources(t *testing.T) {
	tCtx := ktesting.Init(t)
	fakeKubeClient := fake.NewSimpleClientset()
	manager, err := NewManager(tCtx.Logger(), fakeKubeClient, t.TempDir())
	require.NoError(t, err, "create DRA manager")
	defer manager.Stop()

	claimInfo := &ClaimInfo{
		ClaimInfoState: state.ClaimInfoState{PodUIDs: sets.New(podUID), ClaimName: claimName, Namespace: namespace},
	}
	manager.cache.add(claimInfo)
	if !manager.cache.contains(claimName, namespace) {
		t.Fatalf("failed to get claimInfo from cache for claim name %s, namespace %s: err:%v", claimName, namespace, err)
	}
	claimInfo.addPodReference(types.UID(podUID))
	needsUnprepare := manager.PodMightNeedToUnprepareResources(types.UID(podUID))
	assert.True(t, needsUnprepare)

	// Unknown pod UID must return false.
	assert.False(t, manager.PodMightNeedToUnprepareResources(types.UID("no-such-pod")))
}

// TestPodMightNeedToUnprepareResourcesConcurrentReads verifies that
// PodMightNeedToUnprepareResources acquires only a read lock on the claim
// info cache: multiple callers must be able to run concurrently with each
// other and with an already-held read lock, without serializing on a writer.
// This would deadlock or block if the method took a write lock.
func TestPodMightNeedToUnprepareResourcesConcurrentReads(t *testing.T) {
	tCtx := ktesting.Init(t)
	fakeKubeClient := fake.NewSimpleClientset()
	manager, err := NewManager(tCtx.Logger(), fakeKubeClient, t.TempDir())
	require.NoError(t, err, "create DRA manager")
	defer manager.Stop()

	claimInfo := &ClaimInfo{
		ClaimInfoState: state.ClaimInfoState{PodUIDs: sets.New(podUID), ClaimName: claimName, Namespace: namespace},
	}
	manager.cache.add(claimInfo)

	// Hold a read lock on the cache for the duration of the concurrent calls.
	// A correct implementation of PodMightNeedToUnprepareResources uses RLock
	// and thus completes; a write-lock implementation would block until this
	// outer lock is released, causing the test to time out.
	//
	// This test assumes no other goroutine takes the cache's write lock while
	// it runs. sync.RWMutex does not guarantee that a second RLock will
	// succeed if a writer is already waiting, so if the manager ever gains a
	// background goroutine that writes to the cache, this test would need to
	// keep that goroutine out or the RLock inside PodMightNeedToUnprepareResources
	// could block behind the pending writer.
	manager.cache.RLock()
	defer manager.cache.RUnlock()

	const workers = 16
	done := make(chan bool, workers)
	for range workers {
		go func() {
			done <- manager.PodMightNeedToUnprepareResources(types.UID(podUID))
		}()
	}

	timeout := time.After(5 * time.Second)
	for range workers {
		select {
		case got := <-done:
			assert.True(t, got, "PodMightNeedToUnprepareResources should return true while pod reference is held")
		case <-timeout:
			t.Fatal("PodMightNeedToUnprepareResources blocked with an outer read lock held; it must use RLock")
		}
	}
}

func TestGetContainerClaimInfos(t *testing.T) {
	for _, test := range []struct {
		description string
		pod         *v1.Pod
		claimInfo   *ClaimInfo

		expectedClaimName string
		expectedErrMsg    string
	}{
		{
			description:       "should get claim info",
			expectedClaimName: claimName,
			pod:               genTestPod(),
			claimInfo:         genTestClaimInfo(claimUID, []string{podUID}, false, nil),
		},
		{
			description:       "should get extended resource claim info",
			expectedClaimName: claimName,
			pod:               genTestPodWithExtendedResource(),
			claimInfo:         genTestClaimInfoWithExtendedResource([]string{podUID}, false),
		},
		{
			description:    "should fail when claim info not found",
			pod:            genTestPod(),
			claimInfo:      &ClaimInfo{},
			expectedErrMsg: "unable to get information for ResourceClaim ",
		},
		{
			description: "should fail when none of the supported fields are set",
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					Name:      podName,
					Namespace: namespace,
					UID:       podUID,
				},
				Spec: v1.PodSpec{
					ResourceClaims: []v1.PodResourceClaim{
						{
							Name: claimName,
							// missing ResourceClaimName or ResourceClaimTemplateName
						},
					},
					Containers: []v1.Container{
						{
							Resources: v1.ResourceRequirements{
								Claims: []v1.ResourceClaim{
									{
										Name: claimName,
									},
								},
							},
						},
					},
				},
			},
			claimInfo:      genTestClaimInfo(claimUID, []string{podUID}, false, nil),
			expectedErrMsg: "none of the supported fields are set",
		},
		{
			description:    "should fail when claim info is not cached",
			pod:            genTestPod(),
			expectedErrMsg: "unable to get information for ResourceClaim ",
		},
	} {
		t.Run(test.description, func(t *testing.T) {
			tCtx := ktesting.Init(t)
			manager, err := NewManager(tCtx.Logger(), nil, t.TempDir())
			require.NoError(t, err, "create DRA manager")
			defer manager.Stop()

			if test.claimInfo != nil {
				manager.cache.add(test.claimInfo)
			}

			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DRAExtendedResource, true)
			claimInfos, err := manager.GetContainerClaimInfos(test.pod, &test.pod.Spec.Containers[0])

			if test.expectedErrMsg != "" {
				assert.Error(t, err)
				if err != nil {
					assert.ErrorContains(t, err, test.expectedErrMsg)
				}
				return
			}

			require.NoError(t, err)
			assert.Len(t, claimInfos, 1)
			assert.Equal(t, test.expectedClaimName, claimInfos[0].ClaimInfoState.ClaimName)
		})
	}
}

// TestParallelPrepareUnprepareResources calls PrepareResources and UnprepareResources APIs in parallel
// to detect possible data races
func TestParallelPrepareUnprepareResources(t *testing.T) {
	tCtx := ktesting.Init(t)

	// Setup and register fake DRA driver
	draServerInfo, err := setupFakeDRADriverGRPCServer(tCtx, false, nil, nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer draServerInfo.teardownFn()

	// Create fake Kube client and DRA manager
	fakeKubeClient := fake.NewSimpleClientset()
	manager, err := NewManager(tCtx.Logger(), fakeKubeClient, t.TempDir())
	require.NoError(t, err, "create DRA manager")
	defer manager.Stop()
	manager.initDRAPluginManager(tCtx, getFakeNode, time.Second /* very short wiping delay for testing */)

	plg := manager.GetWatcherHandler()
	if err := plg.RegisterPlugin(tCtx, driverName, draServerInfo.socketName, []string{drapb.DRAPluginService}, nil); err != nil {
		t.Fatalf("failed to register plugin %s, err: %v", driverName, err)
	}

	// Call PrepareResources in parallel
	var wgSync, wgStart sync.WaitGroup // groups to sync goroutines
	numGoroutines := 30
	wgSync.Add(numGoroutines)
	wgStart.Add(1)
	for i := 0; i < numGoroutines; i++ {
		go func(t *testing.T, goRoutineNum int) {
			defer wgSync.Done()
			wgStart.Wait() // Wait to start all goroutines at the same time

			var err error
			claimName := fmt.Sprintf("test-pod-claim-%d", goRoutineNum)
			podUID := types.UID(fmt.Sprintf("test-pod-uid-%d", goRoutineNum))
			pod := &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					Name:      fmt.Sprintf("test-pod-%d", goRoutineNum),
					Namespace: namespace,
					UID:       podUID,
				},
				Spec: v1.PodSpec{
					ResourceClaims: []v1.PodResourceClaim{
						{
							Name: claimName,
							ResourceClaimName: func() *string {
								s := claimName
								return &s
							}(),
						},
					},
					Containers: []v1.Container{
						{
							Name: fmt.Sprintf("container-%d", goRoutineNum),
							Resources: v1.ResourceRequirements{
								Claims: []v1.ResourceClaim{
									{
										Name: claimName,
									},
								},
							},
						},
					},
				},
			}
			claim := genTestClaim(claimName, driverName, deviceName, string(podUID))

			if _, err = fakeKubeClient.ResourceV1().ResourceClaims(pod.Namespace).Create(tCtx, claim, metav1.CreateOptions{}); err != nil {
				t.Errorf("failed to create ResourceClaim %s: %+v", claim.Name, err)
				return
			}

			defer func() {
				_ = fakeKubeClient.ResourceV1().ResourceClaims(pod.Namespace).Delete(tCtx, claim.Name, metav1.DeleteOptions{})
			}()

			if err = manager.PrepareResources(tCtx, pod); err != nil {
				t.Errorf("GoRoutine %d: pod: %s: PrepareResources failed: %+v", goRoutineNum, pod.Name, err)
				return
			}

			if err = manager.UnprepareResources(tCtx, pod); err != nil {
				t.Errorf("GoRoutine %d: pod: %s: UnprepareResources failed: %+v", goRoutineNum, pod.Name, err)
				return
			}
		}(t, i)
	}
	wgStart.Done() // Start executing goroutines
	wgSync.Wait()  // Wait for all goroutines to finish
}

// TestHandleWatchResourcesStream verifies the manager's ability to process health updates
// received from a DRA plugin's WatchResources stream. It checks if the internal health cache
// is updated correctly, if affected pods are identified, and if update notifications are sent
// through the manager's update channel. It covers various scenarios including health changes, stream errors, and context cancellation.
func TestHandleWatchResourcesStream(t *testing.T) {
	tCtx := ktesting.Init(t)
	logger := tCtx.Logger()
	overallTestCtx, overallTestCancel := context.WithCancel(tCtx)
	defer overallTestCancel()

	// Helper to create and setup a new manager for each sub-test
	setupNewManagerAndRunStreamTest := func(
		st *testing.T,
		testSpecificCtx context.Context,
		initialClaimInfos ...*ClaimInfo,
	) (
		managerInstance *Manager,
		runTestStreamFunc func(context.Context, chan struct {
			Resp *drahealthv1.NodeWatchResourcesResponse
			Err  error
		}) (<-chan resourceupdates.Update, chan struct{}, chan error),
	) {
		tCtx := ktesting.Init(t)
		// Fresh manager for each sub-test
		manager, err := NewManager(tCtx.Logger(), nil, st.TempDir())
		require.NoError(st, err)
		defer manager.Stop()

		for _, ci := range initialClaimInfos {
			manager.cache.add(ci)
		}

		managerInstance = manager

		runTestStreamFunc = func(
			streamCtx context.Context,
			responses chan struct {
				Resp *drahealthv1.NodeWatchResourcesResponse
				Err  error
			},
		) (<-chan resourceupdates.Update, chan struct{}, chan error) {
			mockStream := &mockWatchResourcesClient{
				RecvChan: responses,
				Ctx:      streamCtx,
			}
			done := make(chan struct{})
			errChan := make(chan error, 1)
			go func() {
				defer close(done)
				// Use a logger that includes sub-test name for clarity
				logger := klog.FromContext(streamCtx).WithName(st.Name())
				hdlCtx := klog.NewContext(streamCtx, logger)

				err := managerInstance.HandleWatchResourcesStream(hdlCtx, mockStream, driverName)
				if err != nil {
					if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) || errors.Is(err, io.EOF) {
						logger.V(4).Info("HandleWatchResourcesStream (test goroutine) exited as expected", "error", err)
					} else {
						// This is an application/stream error, not a standard exit.
						// The sub-test ("StreamError") will assert this specific error.
						logger.V(2).Info("HandleWatchResourcesStream (test goroutine) exited with application/stream error", "error", err)
					}
				} else {
					logger.V(4).Info("HandleWatchResourcesStream (test goroutine) exited cleanly (nil error, likely from EOF)")
				}
				errChan <- err
				close(errChan)
			}()
			return managerInstance.update, done, errChan
		}
		return managerInstance, runTestStreamFunc
	}

	// Test Case 1: Health change for an allocated device
	t.Run("HealthChangeForAllocatedDevice", func(t *testing.T) {
		stCtx, stCancel := context.WithCancel(overallTestCtx)
		defer stCancel()

		// Setup: Create a manager with a relevant claim already in its cache.
		initialClaim := genTestClaimInfo(claimUID, []string{string(podUID)}, true, nil)
		manager, runStreamTest := setupNewManagerAndRunStreamTest(t, stCtx, initialClaim)

		t.Log("HealthChangeForAllocatedDevice: Test Case Started")

		responses := make(chan struct {
			Resp *drahealthv1.NodeWatchResourcesResponse
			Err  error
		}, 1)
		updateChan, done, streamErrChan := runStreamTest(stCtx, responses)

		// Send the health update message
		unhealthyDeviceMsg := &drahealthv1.DeviceHealth{
			Device: &drahealthv1.DeviceIdentifier{
				PoolName:   poolName,
				DeviceName: deviceName,
			},
			Health:          drahealthv1.HealthStatus_UNHEALTHY,
			LastUpdatedTime: time.Now().Unix(),
		}
		t.Logf("HealthChangeForAllocatedDevice: Sending health update: %+v", unhealthyDeviceMsg)
		responses <- struct {
			Resp *drahealthv1.NodeWatchResourcesResponse
			Err  error
		}{
			Resp: &drahealthv1.NodeWatchResourcesResponse{Devices: []*drahealthv1.DeviceHealth{unhealthyDeviceMsg}},
		}

		t.Log("HealthChangeForAllocatedDevice: Waiting for update on manager channel")
		select {
		case upd := <-updateChan:
			t.Logf("HealthChangeForAllocatedDevice: Received update: %+v", upd)
			assert.ElementsMatch(t, []string{string(podUID)}, upd.PodUIDs, "Expected pod UID in update")
		case <-time.After(2 * time.Second):
			t.Fatal("HealthChangeForAllocatedDevice: Timeout waiting for pod update on manager.update channel")
		}

		// Check cache state
		cachedHealth := manager.healthInfoCache.getHealthInfo(driverName, poolName, deviceName).Health
		assert.Equal(t, state.DeviceHealthStatus("Unhealthy"), cachedHealth, "Cache update check failed")

		t.Log("HealthChangeForAllocatedDevice: Closing responses channel to signal EOF")
		close(responses)

		t.Log("HealthChangeForAllocatedDevice: Waiting on done channel")
		var finalErr error
		select {
		case <-done:
			finalErr = <-streamErrChan
			t.Log("HealthChangeForAllocatedDevice: done channel closed, stream goroutine finished.")
		case <-time.After(1 * time.Second):
			t.Fatal("HealthChangeForAllocatedDevice: Timed out waiting for HandleWatchResourcesStream to finish after EOF signal")
		}
		// Expect nil (if HandleWatchResourcesStream returns nil on EOF) or io.EOF
		assert.True(t, finalErr == nil || errors.Is(finalErr, io.EOF), "Expected nil or io.EOF, got %v", finalErr)
	})

	// Test Case 2: Health change for a non-allocated device
	t.Run("NonAllocatedDeviceChange", func(t *testing.T) {
		stCtx, stCancel := context.WithCancel(overallTestCtx)
		defer stCancel()

		// Setup: Manager with no specific claims, or claims that don't use "other-device"
		manager, runStreamTest := setupNewManagerAndRunStreamTest(t, stCtx)

		t.Log("NonAllocatedDeviceChange: Test Case Started")
		responses := make(chan struct {
			Resp *drahealthv1.NodeWatchResourcesResponse
			Err  error
		}, 1)
		updateChan, done, streamErrChan := runStreamTest(stCtx, responses)

		otherDeviceMsg := &drahealthv1.DeviceHealth{
			Device: &drahealthv1.DeviceIdentifier{
				PoolName:   poolName,
				DeviceName: "other-device",
			},
			Health:          drahealthv1.HealthStatus_UNHEALTHY,
			LastUpdatedTime: time.Now().Unix(),
		}
		responses <- struct {
			Resp *drahealthv1.NodeWatchResourcesResponse
			Err  error
		}{
			Resp: &drahealthv1.NodeWatchResourcesResponse{Devices: []*drahealthv1.DeviceHealth{otherDeviceMsg}},
		}

		select {
		case upd := <-updateChan:
			t.Fatalf("NonAllocatedDeviceChange: Unexpected update on manager.update channel: %+v", upd)
			// OK, no update expected on manager.update for this device
		case <-time.After(200 * time.Millisecond):
			t.Log("NonAllocatedDeviceChange: Correctly received no update on manager channel.")
		}

		// Check health cache for the "other-device"
		cachedHealthOther := manager.healthInfoCache.getHealthInfo(driverName, poolName, "other-device").Health
		assert.Equal(t, state.DeviceHealthStatus("Unhealthy"), cachedHealthOther, "Cache update for other-device failed")

		close(responses)
		var finalErr error
		select {
		case <-done:
			finalErr = <-streamErrChan
			t.Log("NonAllocatedDeviceChange: Stream handler goroutine finished.")
		case <-time.After(1 * time.Second):
			t.Fatal("NonAllocatedDeviceChange: Timeout waiting for stream handler to finish after EOF")
		}
		assert.True(t, finalErr == nil || errors.Is(finalErr, io.EOF), "Expected nil or io.EOF, got %v", finalErr)
	})

	// Test Case 3: No actual health state change (idempotency)
	t.Run("NoActualStateChange", func(t *testing.T) {
		stCtx, stCancel := context.WithCancel(overallTestCtx)
		defer stCancel()

		// Setup: Manager with a claim and the device already marked Unhealthy in health cache
		initialClaim := genTestClaimInfo(claimUID, []string{string(podUID)}, true, nil)
		manager, runStreamTest := setupNewManagerAndRunStreamTest(t, stCtx, initialClaim)

		// Pre-populate health cache
		initialHealth := state.DeviceHealth{PoolName: poolName, DeviceName: deviceName, Health: "Unhealthy", LastUpdated: time.Now().Add(-5 * time.Millisecond), HealthCheckTimeout: DefaultHealthTimeout} // Ensure LastUpdated is slightly in past
		_, err := manager.healthInfoCache.updateHealthInfo(logger, driverName, []state.DeviceHealth{initialHealth})
		require.NoError(t, err, "Failed to pre-populate health cache")

		t.Log("NoActualStateChange: Test Case Started")
		responses := make(chan struct {
			Resp *drahealthv1.NodeWatchResourcesResponse
			Err  error
		}, 1)
		updateChan, done, streamErrChan := runStreamTest(stCtx, responses)

		// Send the same "Unhealthy" state again
		unhealthyDeviceMsg := &drahealthv1.DeviceHealth{
			Device: &drahealthv1.DeviceIdentifier{
				PoolName:   poolName,
				DeviceName: deviceName,
			},
			Health:          drahealthv1.HealthStatus_UNHEALTHY,
			LastUpdatedTime: time.Now().Unix(),
		}
		responses <- struct {
			Resp *drahealthv1.NodeWatchResourcesResponse
			Err  error
		}{
			Resp: &drahealthv1.NodeWatchResourcesResponse{Devices: []*drahealthv1.DeviceHealth{unhealthyDeviceMsg}},
		}

		select {
		case upd := <-updateChan:
			t.Fatalf("NoActualStateChange: Unexpected update on manager.update channel: %+v", upd)
		case <-time.After(200 * time.Millisecond):
			t.Log("NoActualStateChange: Correctly received no update on manager channel.")
		}

		close(responses)
		var finalErr error
		select {
		case <-done:
			finalErr = <-streamErrChan
			t.Log("NoActualStateChange: Stream handler goroutine finished.")
		case <-time.After(1 * time.Second):
			t.Fatal("NoActualStateChange: Timeout waiting for stream handler to finish after EOF")
		}
		assert.True(t, finalErr == nil || errors.Is(finalErr, io.EOF), "Expected nil or io.EOF, got %v", finalErr)
	})

	// Test Case 4: Stream error
	t.Run("StreamError", func(t *testing.T) {
		stCtx, stCancel := context.WithCancel(overallTestCtx)
		defer stCancel()

		// Get a new manager and the scoped runStreamTest helper
		_, runStreamTest := setupNewManagerAndRunStreamTest(t, stCtx)
		t.Log("StreamError: Test Case Started")

		responses := make(chan struct {
			Resp *drahealthv1.NodeWatchResourcesResponse
			Err  error
		}, 1)
		_, done, streamErrChan := runStreamTest(stCtx, responses)

		expectedStreamErr := errors.New("simulated mock stream error")
		responses <- struct {
			Resp *drahealthv1.NodeWatchResourcesResponse
			Err  error
		}{Err: expectedStreamErr}

		t.Log("StreamError: Waiting on done channel")
		var actualErr error
		select {
		case <-done:
			// Read the error propagated from the HandleWatchResourcesStream goroutine
			actualErr = <-streamErrChan
			t.Logf("StreamError: done channel closed. Stream handler returned: %v", actualErr)
		case <-time.After(2 * time.Second):
			t.Fatal("StreamError: Timeout waiting for stream handler to finish after error signal")
		}

		require.Error(t, actualErr, "HandleWatchResourcesStream should have returned an error")
		assert.ErrorIs(t, actualErr, expectedStreamErr)
	})

	// Test Case 5: Context cancellation
	t.Run("ContextCanceled", func(t *testing.T) {
		stCtx, stCancel := context.WithCancel(overallTestCtx)
		// Deliberately do not `defer stCancel()` for this specific test case

		_, runStreamTest := setupNewManagerAndRunStreamTest(t, stCtx)
		t.Log("ContextCanceled: Test Case Started")

		responses := make(chan struct {
			Resp *drahealthv1.NodeWatchResourcesResponse
			Err  error
		})
		_, done, streamErrChan := runStreamTest(stCtx, responses)

		t.Log("ContextCanceled: Intentionally canceling context for stream handler after a short delay.")
		time.Sleep(50 * time.Millisecond)
		stCancel()

		t.Log("ContextCanceled: Waiting on done channel")
		var finalErr error
		select {
		case <-done:
			finalErr = <-streamErrChan
			t.Log("ContextCanceled: done channel closed. Stream handler finished after context cancellation.")
		case <-time.After(1 * time.Second):
			t.Fatal("ContextCanceled: Timeout waiting for stream handler to finish after context cancellation")
		}
		require.Error(t, finalErr)
		assert.True(t, errors.Is(finalErr, context.Canceled) || errors.Is(finalErr, context.DeadlineExceeded))
	})

	// Test Case 6: Health change for a device allocated with ShareID
	// This test validates that ShareID does not interfere with health status reporting.
	t.Run("HealthChangeForDeviceWithShareID", func(t *testing.T) {
		stCtx, stCancel := context.WithCancel(overallTestCtx)
		defer stCancel()

		// Setup: Create a manager with a claim that has ShareID set on the device
		testShareUID := types.UID("test-share-uid-for-health")
		initialClaim := genTestClaimInfo(claimUID, []string{string(podUID)}, true, &testShareUID)
		manager, runStreamTest := setupNewManagerAndRunStreamTest(t, stCtx, initialClaim)

		t.Log("HealthChangeForDeviceWithShareID: Test Case Started")

		responses := make(chan struct {
			Resp *drahealthv1.NodeWatchResourcesResponse
			Err  error
		}, 1)
		updateChan, done, streamErrChan := runStreamTest(stCtx, responses)

		// Send health update for the device (same device that has ShareID in the claim)
		unhealthyDeviceMsg := &drahealthv1.DeviceHealth{
			Device: &drahealthv1.DeviceIdentifier{
				PoolName:   poolName,
				DeviceName: deviceName,
			},
			Health:          drahealthv1.HealthStatus_UNHEALTHY,
			LastUpdatedTime: time.Now().Unix(),
		}
		t.Logf("HealthChangeForDeviceWithShareID: Sending health update: %+v", unhealthyDeviceMsg)
		responses <- struct {
			Resp *drahealthv1.NodeWatchResourcesResponse
			Err  error
		}{
			Resp: &drahealthv1.NodeWatchResourcesResponse{Devices: []*drahealthv1.DeviceHealth{unhealthyDeviceMsg}},
		}

		t.Log("HealthChangeForDeviceWithShareID: Waiting for update on manager channel")
		select {
		case upd := <-updateChan:
			t.Logf("HealthChangeForDeviceWithShareID: Received update: %+v", upd)
			assert.ElementsMatch(t, []string{string(podUID)}, upd.PodUIDs, "Expected pod UID in update for device with ShareID")
		case <-time.After(2 * time.Second):
			t.Fatal("HealthChangeForDeviceWithShareID: Timeout waiting for pod update - ShareID may be interfering with health reporting")
		}

		// Verify health cache is updated correctly
		cachedHealth := manager.healthInfoCache.getHealthInfo(driverName, poolName, deviceName)
		assert.Equal(t, state.DeviceHealthStatusUnhealthy, cachedHealth.Health, "Health cache should be updated for device with ShareID")

		// Verify the claim still has the ShareID set (it shouldn't be lost during health updates)
		claimFromCache, exists := manager.cache.get(claimName, namespace)
		require.True(t, exists, "Claim should still exist in cache")
		devices := claimFromCache.DriverState[driverName].Devices
		require.Len(t, devices, 1, "Claim should have one device")
		assert.NotNil(t, devices[0].ShareID, "ShareID should still be set on the device")
		assert.Equal(t, testShareUID, *devices[0].ShareID, "ShareID value should be preserved")

		t.Log("HealthChangeForDeviceWithShareID: Closing responses channel to signal EOF")
		close(responses)

		t.Log("HealthChangeForDeviceWithShareID: Waiting on done channel")
		var finalErr error
		select {
		case <-done:
			finalErr = <-streamErrChan
			t.Log("HealthChangeForDeviceWithShareID: done channel closed, stream goroutine finished.")
		case <-time.After(1 * time.Second):
			t.Fatal("HealthChangeForDeviceWithShareID: Timed out waiting for HandleWatchResourcesStream to finish")
		}
		assert.True(t, finalErr == nil || errors.Is(finalErr, io.EOF), "Expected nil or io.EOF, got %v", finalErr)
	})

	// Test Case 7: Health change affects multiple pods sharing the same device via ShareID
	// When two pods share the same physical device (identified by pool/device, but with different ShareIDs),
	// a health change should notify both pods since they're using the same underlying hardware.
	t.Run("HealthChangeForMultiplePodsWithSharedDevice", func(t *testing.T) {
		stCtx, stCancel := context.WithCancel(overallTestCtx)
		defer stCancel()

		// Setup: Two claims from different pods, both using the same device with different ShareIDs
		pod1UID := types.UID("pod-1-sharing-device")
		pod2UID := types.UID("pod-2-sharing-device")
		claim1UID := types.UID("claim-1-shared")
		claim2UID := types.UID("claim-2-shared")
		shareUID1 := types.UID("share-uid-1")
		shareUID2 := types.UID("share-uid-2")

		// Both claims reference the same physical device (same pool/device) but with different ShareIDs
		claim1 := &ClaimInfo{
			ClaimInfoState: state.ClaimInfoState{
				ClaimUID:  claim1UID,
				ClaimName: "shared-claim-1",
				Namespace: namespace,
				PodUIDs:   sets.New[string](string(pod1UID)),
				DriverState: map[string]state.DriverState{
					driverName: {
						Devices: []state.Device{{
							PoolName:     poolName,
							DeviceName:   deviceName, // Same device as claim2
							ShareID:      &shareUID1,
							RequestNames: []string{requestName},
							CDIDeviceIDs: []string{cdiID},
						}},
					},
				},
			},
			prepared: true,
		}
		claim2 := &ClaimInfo{
			ClaimInfoState: state.ClaimInfoState{
				ClaimUID:  claim2UID,
				ClaimName: "shared-claim-2",
				Namespace: namespace,
				PodUIDs:   sets.New[string](string(pod2UID)),
				DriverState: map[string]state.DriverState{
					driverName: {
						Devices: []state.Device{{
							PoolName:     poolName,
							DeviceName:   deviceName, // Same device as claim1
							ShareID:      &shareUID2,
							RequestNames: []string{requestName},
							CDIDeviceIDs: []string{cdiID},
						}},
					},
				},
			},
			prepared: true,
		}

		manager, runStreamTest := setupNewManagerAndRunStreamTest(t, stCtx, claim1, claim2)

		t.Log("HealthChangeForMultiplePodsWithSharedDevice: Test Case Started")

		responses := make(chan struct {
			Resp *drahealthv1.NodeWatchResourcesResponse
			Err  error
		}, 1)
		updateChan, done, streamErrChan := runStreamTest(stCtx, responses)

		// Send health update for the shared device
		unhealthyDeviceMsg := &drahealthv1.DeviceHealth{
			Device: &drahealthv1.DeviceIdentifier{
				PoolName:   poolName,
				DeviceName: deviceName,
			},
			Health:          drahealthv1.HealthStatus_UNHEALTHY,
			LastUpdatedTime: time.Now().Unix(),
		}
		t.Logf("HealthChangeForMultiplePodsWithSharedDevice: Sending health update: %+v", unhealthyDeviceMsg)
		responses <- struct {
			Resp *drahealthv1.NodeWatchResourcesResponse
			Err  error
		}{
			Resp: &drahealthv1.NodeWatchResourcesResponse{Devices: []*drahealthv1.DeviceHealth{unhealthyDeviceMsg}},
		}

		t.Log("HealthChangeForMultiplePodsWithSharedDevice: Waiting for update on manager channel")
		select {
		case upd := <-updateChan:
			t.Logf("HealthChangeForMultiplePodsWithSharedDevice: Received update: %+v", upd)
			// Both pods should be notified since they share the same device
			assert.Len(t, upd.PodUIDs, 2, "Both pods sharing the device should be notified")
			assert.Contains(t, upd.PodUIDs, string(pod1UID), "Pod 1 should be notified")
			assert.Contains(t, upd.PodUIDs, string(pod2UID), "Pod 2 should be notified")
		case <-time.After(2 * time.Second):
			t.Fatal("HealthChangeForMultiplePodsWithSharedDevice: Timeout waiting for pod update")
		}

		// Verify health cache is updated
		cachedHealth := manager.healthInfoCache.getHealthInfo(driverName, poolName, deviceName)
		assert.Equal(t, state.DeviceHealthStatusUnhealthy, cachedHealth.Health, "Health cache should show Unhealthy for shared device")

		t.Log("HealthChangeForMultiplePodsWithSharedDevice: Closing responses channel to signal EOF")
		close(responses)

		var finalErr error
		select {
		case <-done:
			finalErr = <-streamErrChan
			t.Log("HealthChangeForMultiplePodsWithSharedDevice: done channel closed")
		case <-time.After(1 * time.Second):
			t.Fatal("HealthChangeForMultiplePodsWithSharedDevice: Timed out waiting for stream to finish")
		}
		assert.True(t, finalErr == nil || errors.Is(finalErr, io.EOF), "Expected nil or io.EOF, got %v", finalErr)
	})
}

// TestUpdateAllocatedResourcesStatus verifies that the manager can correctly
// update the PodStatus with health information for different types of DRA claims.
// It covers the main scenarios that were difficult to test reliably in an e2e
// environment due to timing issues:
//  1. Direct claims: Where the pod's resource claim name directly matches the ResourceClaim object name.
//  2. Renamed claims: Where the pod uses a local name for a ResourceClaim that has a different object name.
//  3. Templated claims: Where the claim is generated from a template, and the pod status contains the
//     dynamically generated claim name.
func TestUpdateAllocatedResourcesStatus(t *testing.T) {
	directClaimName := "direct-claim-name"
	renamedClaimObject := "renamed-claim-object"
	templateName := "template-name"
	templatedClaimName := "pod-templated-templated-claim"

	testCases := []struct {
		name                             string
		pod                              *v1.Pod
		claimInfos                       []*ClaimInfo
		initialStatus                    *v1.PodStatus
		expectedAllocatedResourcesStatus []v1.ResourceStatus
	}{
		{
			name: "Direct claim",
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{Name: "pod-direct", UID: "pod-direct-uid"},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{Name: "container1", Resources: v1.ResourceRequirements{Claims: []v1.ResourceClaim{{Name: "claim1"}}}},
					},
					ResourceClaims: []v1.PodResourceClaim{
						{Name: "claim1", ResourceClaimName: &directClaimName},
					},
				},
				Status: v1.PodStatus{
					ResourceClaimStatuses: []v1.PodResourceClaimStatus{
						{Name: "claim1", ResourceClaimName: &directClaimName},
					},
				},
			},
			claimInfos: []*ClaimInfo{
				{
					ClaimInfoState: state.ClaimInfoState{
						ClaimName: directClaimName,
						PodUIDs:   sets.New("pod-direct-uid"),
						DriverState: map[string]state.DriverState{
							"test-driver-b": {Devices: []state.Device{{PoolName: "pool", DeviceName: "dev-b"}}},
							"test-driver-a": {Devices: []state.Device{{PoolName: "pool", DeviceName: "dev-a"}}},
						},
					},
				},
			},
			initialStatus: &v1.PodStatus{ContainerStatuses: []v1.ContainerStatus{{
				Name: "container1",
				AllocatedResourcesStatus: []v1.ResourceStatus{{
					Name: "vendor.com/device",
					Resources: []v1.ResourceHealth{
						{ResourceID: "dev-b", Health: v1.ResourceHealthStatusHealthy},
						{ResourceID: "dev-a", Health: v1.ResourceHealthStatusHealthy},
					},
				}},
			}}},
			expectedAllocatedResourcesStatus: []v1.ResourceStatus{
				{
					Name: "claim:claim1",
					Resources: []v1.ResourceHealth{
						{ResourceID: "test-driver-a/pool/dev-a", Health: v1.ResourceHealthStatusHealthy, Message: new("Device is operating normally")},
						{ResourceID: "test-driver-b/pool/dev-b", Health: v1.ResourceHealthStatusHealthy, Message: new("Device is operating normally")},
					},
				},
				{
					Name: "vendor.com/device",
					Resources: []v1.ResourceHealth{
						{ResourceID: "dev-a", Health: v1.ResourceHealthStatusHealthy},
						{ResourceID: "dev-b", Health: v1.ResourceHealthStatusHealthy},
					},
				},
			},
		},
		{
			name: "Renamed claim",
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{Name: "pod-renamed", UID: "pod-renamed-uid"},
				Spec: v1.PodSpec{
					ResourceClaims: []v1.PodResourceClaim{{Name: "renamed-pod-claim", ResourceClaimName: &renamedClaimObject}},
					Containers:     []v1.Container{{Name: "container1", Resources: v1.ResourceRequirements{Claims: []v1.ResourceClaim{{Name: "renamed-pod-claim"}}}}},
				},
				Status: v1.PodStatus{
					ResourceClaimStatuses: []v1.PodResourceClaimStatus{
						{Name: "renamed-pod-claim", ResourceClaimName: &renamedClaimObject},
					},
				},
			},
			claimInfos: []*ClaimInfo{
				{
					ClaimInfoState: state.ClaimInfoState{
						ClaimName: renamedClaimObject,
						PodUIDs:   sets.New("pod-renamed-uid"),
						DriverState: map[string]state.DriverState{
							"test-driver": {Devices: []state.Device{{PoolName: "pool", DeviceName: "dev-b"}}},
						},
					},
				},
			},
			initialStatus: &v1.PodStatus{ContainerStatuses: []v1.ContainerStatus{{Name: "container1"}}},
			expectedAllocatedResourcesStatus: []v1.ResourceStatus{
				{
					Name: "claim:renamed-pod-claim",
					Resources: []v1.ResourceHealth{
						{ResourceID: "test-driver/pool/dev-b", Health: v1.ResourceHealthStatusHealthy, Message: ptr.To("Device is operating normally")},
					},
				},
			},
		},
		{
			name: "Templated claim",
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{Name: "pod-templated", UID: "pod-templated-uid"},
				Spec: v1.PodSpec{
					ResourceClaims: []v1.PodResourceClaim{{Name: "templated-claim", ResourceClaimTemplateName: &templateName}},
					Containers:     []v1.Container{{Name: "container1", Resources: v1.ResourceRequirements{Claims: []v1.ResourceClaim{{Name: "templated-claim"}}}}},
				},
				Status: v1.PodStatus{
					ResourceClaimStatuses: []v1.PodResourceClaimStatus{
						{Name: "templated-claim", ResourceClaimName: &templatedClaimName},
					},
				},
			},
			claimInfos: []*ClaimInfo{
				{
					ClaimInfoState: state.ClaimInfoState{
						ClaimName: templatedClaimName,
						PodUIDs:   sets.New("pod-templated-uid"),
						DriverState: map[string]state.DriverState{
							"test-driver": {Devices: []state.Device{{PoolName: "pool", DeviceName: "dev-c"}}},
						},
					},
				},
			},
			initialStatus: &v1.PodStatus{ContainerStatuses: []v1.ContainerStatus{{Name: "container1"}}},
			expectedAllocatedResourcesStatus: []v1.ResourceStatus{
				{
					Name: "claim:templated-claim",
					Resources: []v1.ResourceHealth{
						{ResourceID: "test-driver/pool/dev-c", Health: v1.ResourceHealthStatusHealthy, Message: ptr.To("Device is operating normally")},
					},
				},
			},
		},
		// Test case for ShareID: Verifies that health status is correctly reported for devices with ShareID set.
		// This validates that KEP-4860 (ShareID) does not interfere with KEP-4680 (Resource Health Status).
		{
			name: "Claim with ShareID",
			pod: &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{Name: "pod-shareid", UID: "pod-shareid-uid"},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{Name: "container1", Resources: v1.ResourceRequirements{Claims: []v1.ResourceClaim{{Name: "shareid-claim"}}}},
					},
					ResourceClaims: []v1.PodResourceClaim{
						{Name: "shareid-claim", ResourceClaimName: ptr.To("shareid-claim-object")},
					},
				},
				Status: v1.PodStatus{
					ResourceClaimStatuses: []v1.PodResourceClaimStatus{
						{Name: "shareid-claim", ResourceClaimName: ptr.To("shareid-claim-object")},
					},
				},
			},
			claimInfos: []*ClaimInfo{
				{
					ClaimInfoState: state.ClaimInfoState{
						ClaimName: "shareid-claim-object",
						PodUIDs:   sets.New("pod-shareid-uid"),
						DriverState: map[string]state.DriverState{
							"test-driver": {Devices: []state.Device{{
								PoolName:   "pool",
								DeviceName: "dev-shared",
								ShareID:    ptr.To(types.UID("test-share-id")), // Device has ShareID
							}}},
						},
					},
				},
			},
			initialStatus: &v1.PodStatus{ContainerStatuses: []v1.ContainerStatus{{Name: "container1"}}},
			expectedAllocatedResourcesStatus: []v1.ResourceStatus{
				{
					Name: "claim:shareid-claim",
					Resources: []v1.ResourceHealth{
						{ResourceID: "test-driver/pool/dev-shared", Health: v1.ResourceHealthStatusHealthy, Message: ptr.To("Device is operating normally")},
					},
				},
			},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ResourceHealthStatusMessage, true)
			tCtx := ktesting.Init(t)
			logger := tCtx.Logger()
			manager, err := NewManager(logger, nil, t.TempDir())
			require.NoError(t, err)
			defer manager.Stop()

			for _, ci := range tc.claimInfos {
				manager.cache.add(ci)
			}

			// Set all devices to be healthy for the test.
			devices := []state.DeviceHealth{}
			for _, ci := range tc.claimInfos {
				for driverName, ds := range ci.DriverState {
					for _, dev := range ds.Devices {
						devices = append(devices, state.DeviceHealth{
							PoolName:   dev.PoolName,
							DeviceName: dev.DeviceName,
							Health:     state.DeviceHealthStatusHealthy,
							Message:    "Device is operating normally",
						})
					}
					_, err := manager.healthInfoCache.updateHealthInfo(logger, driverName, devices)
					require.NoError(t, err)
				}
			}

			status := tc.initialStatus.DeepCopy()
			manager.UpdateAllocatedResourcesStatus(logger, tc.pod, status)

			require.Len(t, status.ContainerStatuses, 1)
			assert.Equal(t, tc.expectedAllocatedResourcesStatus, status.ContainerStatuses[0].AllocatedResourcesStatus)
		})
	}
}

func TestUpdateAllocatedResourcesStatus_Subrequest(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)

	directClaimName := "test-claim"

	testCases := []struct {
		name                  string
		claimRequest          string
		deviceRequestNames    []string
		expectHealthReported  bool
		expectedHealthMessage string
		expectedHealthStatus  v1.ResourceHealthStatus
	}{
		{
			name:                  "Subrequest matches base name",
			claimRequest:          "req-base/sub",
			deviceRequestNames:    []string{"req-base"},
			expectHealthReported:  true,
			expectedHealthMessage: "Device healthy",
			expectedHealthStatus:  v1.ResourceHealthStatusHealthy,
		},
		{
			name:                 "Subrequest does not match different base name",
			claimRequest:         "req-other/sub",
			deviceRequestNames:   []string{"req-base"},
			expectHealthReported: false,
		},
		{
			name:                  "Base request matches base name",
			claimRequest:          "req-base",
			deviceRequestNames:    []string{"req-base"},
			expectHealthReported:  true,
			expectedHealthMessage: "Device healthy",
			expectedHealthStatus:  v1.ResourceHealthStatusHealthy,
		},
		{
			name:                  "Empty request matches any device",
			claimRequest:          "",
			deviceRequestNames:    []string{"req-base"},
			expectHealthReported:  true,
			expectedHealthMessage: "Device healthy",
			expectedHealthStatus:  v1.ResourceHealthStatusHealthy,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ResourceHealthStatusMessage, true)
			tCtx := ktesting.Init(t)
			manager, err := NewManager(tCtx.Logger(), nil, t.TempDir())
			require.NoError(t, err)
			defer manager.Stop()

			// Setup claim info with device
			claimInfo := &ClaimInfo{
				ClaimInfoState: state.ClaimInfoState{
					ClaimName: directClaimName,
					PodUIDs:   sets.New("test-pod-uid"),
					DriverState: map[string]state.DriverState{
						"test-driver": {
							Devices: []state.Device{
								{
									PoolName:     "test-pool",
									DeviceName:   "test-device",
									RequestNames: tc.deviceRequestNames,
								},
							},
						},
					},
				},
			}
			manager.cache.add(claimInfo)

			// Setup health cache
			devices := []state.DeviceHealth{
				{
					PoolName:   "test-pool",
					DeviceName: "test-device",
					Health:     state.DeviceHealthStatusHealthy,
					Message:    "Device healthy",
				},
			}
			_, err = manager.healthInfoCache.updateHealthInfo(tCtx.Logger(), "test-driver", devices)
			require.NoError(t, err)

			// Create pod and status
			pod := &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{Name: "test-pod", UID: "test-pod-uid"},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name: "container1",
							Resources: v1.ResourceRequirements{
								Claims: []v1.ResourceClaim{
									{Name: "claim1", Request: tc.claimRequest},
								},
							},
						},
					},
					ResourceClaims: []v1.PodResourceClaim{
						{Name: "claim1", ResourceClaimName: &directClaimName},
					},
				},
				Status: v1.PodStatus{
					ResourceClaimStatuses: []v1.PodResourceClaimStatus{
						{Name: "claim1", ResourceClaimName: &directClaimName},
					},
				},
			}

			status := &v1.PodStatus{
				ContainerStatuses: []v1.ContainerStatus{
					{Name: "container1"},
				},
			}

			// Call UpdateAllocatedResourcesStatus
			manager.UpdateAllocatedResourcesStatus(logger, pod, status)

			// Assert results
			require.Len(t, status.ContainerStatuses, 1)

			if tc.expectHealthReported {
				// Should have one ResourceStatus entry
				require.Len(t, status.ContainerStatuses[0].AllocatedResourcesStatus, 1)
				resStatus := status.ContainerStatuses[0].AllocatedResourcesStatus[0]

				// Should have one ResourceHealth entry
				require.Len(t, resStatus.Resources, 1, "Expected exactly one ResourceHealth entry")
				healthEntry := resStatus.Resources[0]

				// Verify health matches what we put in the cache
				assert.Equal(t, tc.expectedHealthStatus, healthEntry.Health)
				assert.Equal(t, tc.expectedHealthMessage, ptr.Deref(healthEntry.Message, ""))
				assert.Equal(t, v1.ResourceID("test-driver/test-pool/test-device"), healthEntry.ResourceID)
			} else {
				// Should have no ResourceStatus entries at all (empty statuses are pruned)
				assert.Empty(t, status.ContainerStatuses[0].AllocatedResourcesStatus,
					"Expected AllocatedResourcesStatus to be empty when device is filtered out")
			}
		})
	}
}

func TestTruncateHealthMessage(t *testing.T) {
	testCases := map[string]struct {
		input    string
		expected string
	}{
		"empty message": {
			input:    "",
			expected: "",
		},
		"short message": {
			input:    "Device is healthy",
			expected: "Device is healthy",
		},
		"message at exactly max length": {
			input:    string(make([]byte, v1.ResourceHealthMessageMaxLength)),
			expected: string(make([]byte, v1.ResourceHealthMessageMaxLength)),
		},
		"message one character over max length": {
			input:    string(make([]byte, v1.ResourceHealthMessageMaxLength+1)),
			expected: string(make([]byte, v1.ResourceHealthMessageMaxLength-3)) + "...",
		},
		"very long message": {
			input:    string(make([]byte, v1.ResourceHealthMessageMaxLength*2)),
			expected: string(make([]byte, v1.ResourceHealthMessageMaxLength-3)) + "...",
		},
		"message with meaningful content": {
			input:    "ECC error count exceeded threshold on device GPU-0",
			expected: "ECC error count exceeded threshold on device GPU-0",
		},
		"long message with meaningful content": {
			input:    string(make([]byte, v1.ResourceHealthMessageMaxLength)) + " extra content",
			expected: string(make([]byte, v1.ResourceHealthMessageMaxLength-3)) + "...",
		},
	}

	for name, tc := range testCases {
		t.Run(name, func(t *testing.T) {
			result := truncateHealthMessage(tc.input)
			assert.Equal(t, tc.expected, result)
			// Verify the result is never longer than max length
			assert.LessOrEqual(t, len(result), v1.ResourceHealthMessageMaxLength)
			// Verify that if truncation occurred, it ends with "..."
			if len(tc.input) > v1.ResourceHealthMessageMaxLength {
				assert.Len(t, result, v1.ResourceHealthMessageMaxLength)
				assert.Equal(t, "...", result[len(result)-3:])
			}
		})
	}
}

func TestBuildResourceHealth(t *testing.T) {
	testCases := map[string]struct {
		device        state.Device
		healthInfo    state.DeviceHealth
		enableMessage bool
		wantHealth    v1.ResourceHealthStatus
		wantResource  v1.ResourceID
		wantMessage   *string
	}{
		"message enabled and CDI id": {
			device: state.Device{
				PoolName:     "pool",
				DeviceName:   "device",
				CDIDeviceIDs: []string{"driver/pool=device"},
			},
			healthInfo: state.DeviceHealth{
				Health:  state.DeviceHealthStatusHealthy,
				Message: "device ok",
			},
			enableMessage: true,
			wantHealth:    v1.ResourceHealthStatusHealthy,
			wantResource:  v1.ResourceID("driver/pool=device"),
			wantMessage:   ptr.To("device ok"),
		},
		"message disabled": {
			device: state.Device{
				PoolName:     "pool",
				DeviceName:   "device",
				CDIDeviceIDs: []string{"driver/pool=device"},
			},
			healthInfo: state.DeviceHealth{
				Health:  state.DeviceHealthStatusHealthy,
				Message: "device ok",
			},
			enableMessage: false,
			wantHealth:    v1.ResourceHealthStatusHealthy,
			wantResource:  v1.ResourceID("driver/pool=device"),
			wantMessage:   nil,
		},
		"empty message": {
			device: state.Device{
				PoolName:     "pool",
				DeviceName:   "device",
				CDIDeviceIDs: []string{"driver/pool=device"},
			},
			healthInfo: state.DeviceHealth{
				Health:  state.DeviceHealthStatusHealthy,
				Message: "",
			},
			enableMessage: true,
			wantHealth:    v1.ResourceHealthStatusHealthy,
			wantResource:  v1.ResourceID("driver/pool=device"),
			wantMessage:   nil,
		},
		"unhealthy status": {
			device: state.Device{
				PoolName:     "pool",
				DeviceName:   "device",
				CDIDeviceIDs: []string{"driver/pool=device"},
			},
			healthInfo: state.DeviceHealth{
				Health:  state.DeviceHealthStatusUnhealthy,
				Message: "device ok",
			},
			enableMessage: true,
			wantHealth:    v1.ResourceHealthStatusUnhealthy,
			wantResource:  v1.ResourceID("driver/pool=device"),
			wantMessage:   ptr.To("device ok"),
		},
		"unknown status": {
			device: state.Device{
				PoolName:     "pool",
				DeviceName:   "device",
				CDIDeviceIDs: []string{"driver/pool=device"},
			},
			healthInfo: state.DeviceHealth{
				Health:  state.DeviceHealthStatusUnknown,
				Message: "device ok",
			},
			enableMessage: true,
			wantHealth:    v1.ResourceHealthStatusUnknown,
			wantResource:  v1.ResourceID("driver/pool=device"),
			wantMessage:   ptr.To("device ok"),
		},
		"fallback resource id": {
			device: state.Device{
				PoolName:   "pool",
				DeviceName: "device",
			},
			healthInfo: state.DeviceHealth{
				Health:  state.DeviceHealthStatusUnhealthy,
				Message: "device ok",
			},
			enableMessage: true,
			wantHealth:    v1.ResourceHealthStatusUnhealthy,
			wantResource:  v1.ResourceID("driver/pool/device"),
			wantMessage:   ptr.To("device ok"),
		},
	}

	for name, tc := range testCases {
		t.Run(name, func(t *testing.T) {
			got := buildResourceHealth("driver", tc.device, tc.healthInfo, tc.enableMessage)
			assert.Equal(t, tc.wantHealth, got.Health)
			assert.Equal(t, tc.wantResource, got.ResourceID)
			assert.Equal(t, tc.wantMessage, got.Message)
		})
	}
}

func TestToResourceHealthStatus(t *testing.T) {
	testCases := map[string]struct {
		input    state.DeviceHealthStatus
		expected v1.ResourceHealthStatus
	}{
		"healthy": {
			input:    state.DeviceHealthStatusHealthy,
			expected: v1.ResourceHealthStatusHealthy,
		},
		"unhealthy": {
			input:    state.DeviceHealthStatusUnhealthy,
			expected: v1.ResourceHealthStatusUnhealthy,
		},
		"unknown": {
			input:    state.DeviceHealthStatusUnknown,
			expected: v1.ResourceHealthStatusUnknown,
		},
		"empty": {
			input:    state.DeviceHealthStatus(""),
			expected: v1.ResourceHealthStatusUnknown,
		},
		"unexpected": {
			input:    state.DeviceHealthStatus("Other"),
			expected: v1.ResourceHealthStatusUnknown,
		},
	}

	for name, tc := range testCases {
		t.Run(name, func(t *testing.T) {
			assert.Equal(t, tc.expected, toResourceHealthStatus(tc.input))
		})
	}
}

func TestToDeviceHealthStatus(t *testing.T) {
	testCases := map[string]struct {
		input    drahealthv1.HealthStatus
		expected state.DeviceHealthStatus
	}{
		"healthy": {
			input:    drahealthv1.HealthStatus_HEALTHY,
			expected: state.DeviceHealthStatusHealthy,
		},
		"unhealthy": {
			input:    drahealthv1.HealthStatus_UNHEALTHY,
			expected: state.DeviceHealthStatusUnhealthy,
		},
		"unknown": {
			input:    drahealthv1.HealthStatus_UNKNOWN,
			expected: state.DeviceHealthStatusUnknown,
		},
		"unexpected": {
			input:    drahealthv1.HealthStatus(99),
			expected: state.DeviceHealthStatusUnknown,
		},
	}

	for name, tc := range testCases {
		t.Run(name, func(t *testing.T) {
			assert.Equal(t, tc.expected, toDeviceHealthStatus(tc.input))
		})
	}
}

func TestBuildDeviceHealth(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	longMessage := strings.Repeat("a", v1.ResourceHealthMessageMaxLength+5)

	testCases := map[string]struct {
		health         drahealthv1.HealthStatus
		timeoutSeconds int64
		message        string
		wantHealth     state.DeviceHealthStatus
		wantTimeout    time.Duration
		wantMessage    string
	}{
		"healthy with positive timeout": {
			health:         drahealthv1.HealthStatus_HEALTHY,
			timeoutSeconds: 12,
			message:        "ok",
			wantHealth:     state.DeviceHealthStatusHealthy,
			wantTimeout:    12 * time.Second,
			wantMessage:    "ok",
		},
		"unhealthy with zero timeout": {
			health:         drahealthv1.HealthStatus_UNHEALTHY,
			timeoutSeconds: 0,
			message:        "fail",
			wantHealth:     state.DeviceHealthStatusUnhealthy,
			wantTimeout:    DefaultHealthTimeout,
			wantMessage:    "fail",
		},
		"unknown with negative timeout": {
			health:         drahealthv1.HealthStatus_UNKNOWN,
			timeoutSeconds: -1,
			message:        longMessage,
			wantHealth:     state.DeviceHealthStatusUnknown,
			wantTimeout:    DefaultHealthTimeout,
			wantMessage:    truncateHealthMessage(longMessage),
		},
	}

	for name, tc := range testCases {
		t.Run(name, func(t *testing.T) {
			grpcDevice := &drahealthv1.DeviceHealth{
				Device: &drahealthv1.DeviceIdentifier{
					PoolName:   "pool",
					DeviceName: "device",
				},
				Health:                    tc.health,
				LastUpdatedTime:           123,
				HealthCheckTimeoutSeconds: tc.timeoutSeconds,
				Message:                   tc.message,
			}

			got := buildDeviceHealth(logger, grpcDevice)
			assert.Equal(t, "pool", got.PoolName)
			assert.Equal(t, "device", got.DeviceName)
			assert.Equal(t, tc.wantHealth, got.Health)
			assert.Equal(t, time.Unix(123, 0), got.LastUpdated)
			assert.Equal(t, tc.wantTimeout, got.HealthCheckTimeout)
			assert.Equal(t, tc.wantMessage, got.Message)
		})
	}
}

func genTestClaimWithSkip(name, driver, device, podUID string, skip ...resourceapi.SkipNodeOperation) *resourceapi.ResourceClaim {
	c := genTestClaim(name, driver, device, podUID)
	c.Status.Allocation.Devices.Results[0].SkipNodeOperations = skip
	return c
}

func TestPrepareUnprepareResourcesSkipNodeOperations(t *testing.T) {
	logger, tCtx := ktesting.NewTestContext(t)
	fakeKubeClient := fake.NewClientset()

	manager, err := NewManager(logger, fakeKubeClient, t.TempDir())
	require.NoError(t, err)
	manager.initDRAPluginManager(tCtx, getFakeNode, time.Second)

	draServerInfo, err := setupFakeDRADriverGRPCServer(tCtx, false, nil, nil, nil, nil)
	require.NoError(t, err)
	defer draServerInfo.teardownFn()

	pluginHandler := manager.GetWatcherHandler()
	require.NoError(t, pluginHandler.RegisterPlugin(tCtx, driverName, draServerInfo.socketName, []string{drapb.DRAPluginService}, nil))

	t.Run("SkipNodeOperationAll", func(t *testing.T) {
		t.Run("Prepare fails when feature gate is disabled", func(t *testing.T) {
			const claimName = "claim-skip-all-fg-disabled"
			pod := genTestPodWithClaims(claimName)
			claim := genTestClaimWithSkip(claimName, driverName, deviceName, string(pod.ObjectMeta.UID), resourceapi.SkipNodeOperationAll)
			claim.Status.ReservedFor = append(claim.Status.ReservedFor, resourceapi.ResourceClaimConsumerReference{UID: pod.ObjectMeta.UID})
			_, err = fakeKubeClient.ResourceV1().ResourceClaims(namespace).Create(tCtx, claim, metav1.CreateOptions{})
			require.NoError(t, err)

			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DRAOptionalNodeOperations, false)
			err = manager.PrepareResources(tCtx, pod)
			require.ErrorContains(t, err, "DRAOptionalNodeOperations feature gate is disabled")
			assert.Equal(t, uint32(0), draServerInfo.server.prepareResourceCalls.Load())
		})

		t.Run("Feature gate enabled for prepare and unprepare", func(t *testing.T) {
			const claimName = "claim-skip-all-normal"
			pod := genTestPodWithClaims(claimName)
			claim := genTestClaimWithSkip(claimName, driverName, deviceName, string(pod.ObjectMeta.UID), resourceapi.SkipNodeOperationAll)
			claim.Status.ReservedFor = append(claim.Status.ReservedFor, resourceapi.ResourceClaimConsumerReference{UID: pod.ObjectMeta.UID})
			_, err = fakeKubeClient.ResourceV1().ResourceClaims(namespace).Create(tCtx, claim, metav1.CreateOptions{})
			require.NoError(t, err)

			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DRAOptionalNodeOperations, true)

			err = manager.PrepareResources(tCtx, pod)
			require.NoError(t, err)
			assert.Equal(t, uint32(0), draServerInfo.server.prepareResourceCalls.Load(), "NodePrepareResources must be skipped for SkipNodeOperationAll")

			err = manager.UnprepareResources(tCtx, pod)
			require.NoError(t, err)
			assert.Equal(t, uint32(0), draServerInfo.server.unprepareResourceCalls.Load(), "NodeUnprepareResources must be skipped for SkipNodeOperationAll")
		})

		t.Run("Feature gate disabled during unprepare", func(t *testing.T) {
			const claimName = "claim-skip-all-rollback"
			pod := genTestPodWithClaims(claimName)
			claim := genTestClaimWithSkip(claimName, driverName, deviceName, string(pod.ObjectMeta.UID), resourceapi.SkipNodeOperationAll)
			claim.Status.ReservedFor = append(claim.Status.ReservedFor, resourceapi.ResourceClaimConsumerReference{UID: pod.ObjectMeta.UID})
			_, err = fakeKubeClient.ResourceV1().ResourceClaims(namespace).Create(tCtx, claim, metav1.CreateOptions{})
			require.NoError(t, err)

			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DRAOptionalNodeOperations, true)
			err = manager.PrepareResources(tCtx, pod)
			require.NoError(t, err)

			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DRAOptionalNodeOperations, false)
			err = manager.UnprepareResources(tCtx, pod)
			require.NoError(t, err, "UnprepareResources must succeed during rollback even if feature gate is disabled")
			assert.Equal(t, uint32(0), draServerInfo.server.unprepareResourceCalls.Load(), "NodeUnprepareResources must be skipped for SkipNodeOperationAll")
		})
	})

	t.Run("SkipNodeOperationNodeUnprepareResources", func(t *testing.T) {
		t.Run("Feature gate enabled for prepare and unprepare", func(t *testing.T) {
			const claimName = "claim-skip-unprepare-normal"
			pod := genTestPodWithClaims(claimName)
			claim := genTestClaimWithSkip(claimName, driverName, deviceName, string(pod.ObjectMeta.UID), resourceapi.SkipNodeOperationNodeUnprepareResources)
			claim.Status.ReservedFor = append(claim.Status.ReservedFor, resourceapi.ResourceClaimConsumerReference{UID: pod.ObjectMeta.UID})
			_, err = fakeKubeClient.ResourceV1().ResourceClaims(namespace).Create(tCtx, claim, metav1.CreateOptions{})
			require.NoError(t, err)

			draServerInfo.server.prepareResourcesResponse = genPrepareResourcesResponse(claim.UID)

			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DRAOptionalNodeOperations, true)

			prepareCallsBefore := draServerInfo.server.prepareResourceCalls.Load()
			err = manager.PrepareResources(tCtx, pod)
			require.NoError(t, err)
			assert.Equal(t, prepareCallsBefore+1, draServerInfo.server.prepareResourceCalls.Load(), "NodePrepareResources must be called for SkipNodeOperationNodeUnprepareResources")

			err = manager.UnprepareResources(tCtx, pod)
			require.NoError(t, err)
			assert.Equal(t, uint32(0), draServerInfo.server.unprepareResourceCalls.Load(), "NodeUnprepareResources must be skipped for SkipNodeOperationNodeUnprepareResources")
		})

		t.Run("Feature gate disabled during unprepare", func(t *testing.T) {
			const claimName = "claim-skip-unprepare-rollback"
			pod := genTestPodWithClaims(claimName)
			claim := genTestClaimWithSkip(claimName, driverName, deviceName, string(pod.ObjectMeta.UID), resourceapi.SkipNodeOperationNodeUnprepareResources)
			claim.Status.ReservedFor = append(claim.Status.ReservedFor, resourceapi.ResourceClaimConsumerReference{UID: pod.ObjectMeta.UID})
			_, err = fakeKubeClient.ResourceV1().ResourceClaims(namespace).Create(tCtx, claim, metav1.CreateOptions{})
			require.NoError(t, err)

			draServerInfo.server.prepareResourcesResponse = genPrepareResourcesResponse(claim.UID)

			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DRAOptionalNodeOperations, true)
			err = manager.PrepareResources(tCtx, pod)
			require.NoError(t, err)

			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DRAOptionalNodeOperations, false)
			err = manager.UnprepareResources(tCtx, pod)
			require.NoError(t, err, "UnprepareResources must succeed during rollback even if feature gate is disabled")
			assert.Equal(t, uint32(0), draServerInfo.server.unprepareResourceCalls.Load(), "NodeUnprepareResources must be skipped for SkipNodeOperationNodeUnprepareResources")
		})
	})
}
