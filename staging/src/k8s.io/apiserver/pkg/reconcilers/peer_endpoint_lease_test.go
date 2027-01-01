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

package reconcilers

import (
	"context"
	"reflect"
	"sort"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/google/uuid"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/apitesting"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/runtime/serializer"
	utilruntime "k8s.io/apimachinery/pkg/util/runtime"
	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/apiserver/pkg/features"
	"k8s.io/apiserver/pkg/storage"
	etcd3testing "k8s.io/apiserver/pkg/storage/etcd3/testing"
	"k8s.io/apiserver/pkg/storage/storagebackend/factory"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	"k8s.io/ktesting"
)

func init() {
	var scheme = runtime.NewScheme()

	metav1.AddToGroupVersion(scheme, metav1.SchemeGroupVersion)
	utilruntime.Must(corev1.AddToScheme(scheme))
	utilruntime.Must(scheme.SetVersionPriority(corev1.SchemeGroupVersion))

	codecs = serializer.NewCodecFactory(scheme)
}

var codecs serializer.CodecFactory

type serverInfo struct {
	existingIP     string
	id             string
	ports          []corev1.EndpointPort
	newIP          string
	removeLease    bool
	expectEndpoint string
}

func NewFakePeerEndpointReconciler(t *testing.T, baseKey string, s storage.Interface) peerEndpointLeaseReconciler {
	return peerEndpointLeaseReconciler{serverLeases: &peerEndpointLeases{
		storage:   s,
		destroyFn: func() {},
		baseKey:   baseKey,
		leaseTime: 1 * time.Minute, // avoid the lease to timeout on tests
	}}
}

func (f *peerEndpointLeaseReconciler) SetKeys(ctx context.Context, servers []serverInfo) error {
	for _, server := range servers {
		if err := f.UpdateLease(ctx, server.id, server.existingIP, server.ports); err != nil {
			return err
		}
	}
	return nil
}

func TestPeerEndpointLeaseReconciler(t *testing.T) {
	// enable feature flags
	featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
		features.APIServerIdentity: true,
		features.StorageVersionAPI: true,
	})

	server, sc := etcd3testing.NewUnsecuredEtcd3TestClientServer(t)
	t.Cleanup(func() { server.Terminate(t) })

	newFunc := func() runtime.Object { return &corev1.Endpoints{} }
	newListFunc := func() runtime.Object { return &corev1.EndpointsList{} }
	sc.Codec = apitesting.TestStorageCodec(codecs, corev1.SchemeGroupVersion)

	tests := []struct {
		testName     string
		servers      []serverInfo
		expectLeases []string
	}{
		{
			testName: "existing IP satisfy",
			servers: []serverInfo{{
				existingIP:     "4.3.2.1",
				id:             "server-1",
				ports:          []corev1.EndpointPort{{Name: "foo", Port: 8080, Protocol: "TCP"}},
				expectEndpoint: "4.3.2.1:8080",
			}, {
				existingIP:     "1.2.3.4",
				id:             "server-2",
				ports:          []corev1.EndpointPort{{Name: "foo", Port: 8080, Protocol: "TCP"}},
				expectEndpoint: "1.2.3.4:8080",
			}},
			expectLeases: []string{"4.3.2.1", "1.2.3.4"},
		},
		{
			testName: "existing IP + new IP = should return the new IP",
			servers: []serverInfo{{
				existingIP:     "4.3.2.2",
				id:             "server-1",
				ports:          []corev1.EndpointPort{{Name: "foo", Port: 8080, Protocol: "TCP"}},
				newIP:          "4.3.2.1",
				expectEndpoint: "4.3.2.1:8080",
			}, {
				existingIP:     "1.2.3.4",
				id:             "server-2",
				ports:          []corev1.EndpointPort{{Name: "foo", Port: 8080, Protocol: "TCP"}},
				newIP:          "1.1.1.1",
				expectEndpoint: "1.1.1.1:8080",
			}},
			expectLeases: []string{"4.3.2.1", "1.1.1.1"},
		},
		{
			testName: "no existing IP, should return new IP",
			servers: []serverInfo{{
				id:             "server-1",
				ports:          []corev1.EndpointPort{{Name: "foo", Port: 8080, Protocol: "TCP"}},
				newIP:          "1.2.3.4",
				expectEndpoint: "1.2.3.4:8080",
			}},
			expectLeases: []string{"1.2.3.4"},
		},
	}
	for _, test := range tests {
		t.Run(test.testName, func(t *testing.T) {
			tCtx := ktesting.Init(t)
			// use the same base key used by the controlplane, but add a random
			// prefix so we can reuse the etcd instance for subtests independently.
			baseKey := "/" + uuid.New().String() + "/peerserverleases/"
			s, dFunc, err := factory.Create(*sc.ForResource(schema.GroupResource{Resource: "endpoints"}), newFunc, newListFunc, nil, baseKey)
			if err != nil {
				t.Fatalf("Error creating storage: %v", err)
			}
			t.Cleanup(dFunc)

			fakeReconciler := NewFakePeerEndpointReconciler(t, baseKey, s)
			err = fakeReconciler.SetKeys(tCtx, test.servers)
			if err != nil {
				t.Errorf("unexpected error creating keys: %v", err)
			}

			for _, server := range test.servers {
				if server.newIP != "" {
					err = fakeReconciler.UpdateLease(tCtx, server.id, server.newIP, server.ports)
					if err != nil {
						t.Errorf("unexpected error reconciling: %v", err)
					}
				}
			}

			leases, err := fakeReconciler.ListLeases(tCtx)
			if err != nil {
				t.Errorf("unexpected error: %v", err)
			}
			// sort for comparison
			sort.Strings(leases)
			sort.Strings(test.expectLeases)
			if !reflect.DeepEqual(leases, test.expectLeases) {
				t.Errorf("expected %v got: %v", test.expectLeases, leases)
			}

			for _, server := range test.servers {
				endpoint, err := fakeReconciler.GetLease(tCtx, server.id)
				if err != nil {
					t.Errorf("unexpected error: %v", err)
				}
				if endpoint != server.expectEndpoint {
					t.Errorf("expected %v got: %v", server.expectEndpoint, endpoint)
				}
			}
		})
	}
}

func TestPeerLeaseRemoveEndpoints(t *testing.T) {
	// enable feature flags
	featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
		features.APIServerIdentity: true,
		features.StorageVersionAPI: true,
	})

	server, sc := etcd3testing.NewUnsecuredEtcd3TestClientServer(t)
	t.Cleanup(func() { server.Terminate(t) })

	newFunc := func() runtime.Object { return &corev1.Endpoints{} }
	newListFunc := func() runtime.Object { return &corev1.EndpointsList{} }
	sc.Codec = apitesting.TestStorageCodec(codecs, corev1.SchemeGroupVersion)

	stopTests := []struct {
		testName         string
		servers          []serverInfo
		expectLeases     []string
		apiServerStartup bool
	}{
		{
			testName: "successful remove previous endpoints before apiserver starts",
			servers: []serverInfo{
				{
					existingIP:  "1.2.3.4",
					id:          "test-server-1",
					ports:       []corev1.EndpointPort{{Name: "foo", Port: 8080, Protocol: "TCP"}},
					removeLease: true,
				},
				{
					existingIP: "2.4.6.8",
					id:         "test-server-2",
					ports:      []corev1.EndpointPort{{Name: "foo", Port: 8080, Protocol: "TCP"}},
				}},
			expectLeases:     []string{"2.4.6.8"},
			apiServerStartup: true,
		},
		{
			testName: "stop reconciling with new IP not in existing ip list",
			servers: []serverInfo{{
				existingIP: "1.2.3.4",
				newIP:      "4.6.8.9",
				id:         "test-server-1",
				ports:      []corev1.EndpointPort{{Name: "foo", Port: 8080, Protocol: "TCP"}},
			},
				{
					existingIP:  "2.4.6.8",
					id:          "test-server-2",
					ports:       []corev1.EndpointPort{{Name: "foo", Port: 8080, Protocol: "TCP"}},
					removeLease: true,
				}},
			expectLeases: []string{"1.2.3.4"},
		},
	}
	for _, test := range stopTests {
		t.Run(test.testName, func(t *testing.T) {
			tCtx := ktesting.Init(t)
			// use the same base key used by the controlplane, but add a random
			// prefix so we can reuse the etcd instance for subtests independently.
			baseKey := "/" + uuid.New().String() + "/peerserverleases/"
			s, dFunc, err := factory.Create(*sc.ForResource(schema.GroupResource{Resource: "pods"}), newFunc, newListFunc, nil, baseKey)
			if err != nil {
				t.Fatalf("Error creating storage: %v", err)
			}
			t.Cleanup(dFunc)

			fakeReconciler := NewFakePeerEndpointReconciler(t, baseKey, s)
			err = fakeReconciler.SetKeys(tCtx, test.servers)
			if err != nil {
				t.Errorf("unexpected error creating keys: %v", err)
			}
			if !test.apiServerStartup {
				fakeReconciler.StopReconciling()
			}
			for _, server := range test.servers {
				if server.removeLease {
					err = fakeReconciler.RemoveLease(tCtx, server.id)
					// if the ip is not on the endpoints, it must return an storage error and stop reconciling
					if err != nil {
						t.Errorf("unexpected error reconciling: %v", err)
					}
				}
			}

			leases, err := fakeReconciler.ListLeases(tCtx)
			if err != nil {
				t.Errorf("unexpected error: %v", err)
			}
			// sort for comparison
			sort.Strings(leases)
			sort.Strings(test.expectLeases)
			if !reflect.DeepEqual(leases, test.expectLeases) {
				t.Errorf("expected %v got: %v", test.expectLeases, leases)
			}
		})
	}
}

type blockingPeerEndpointLeaseReconciler struct {
	updating            chan struct{}
	release             chan struct{}
	removed             chan struct{}
	updateInFlight      atomic.Bool
	removedDuringUpdate atomic.Bool
	destroyed           atomic.Bool
}

func (r *blockingPeerEndpointLeaseReconciler) GetEndpoint(ctx context.Context, serverID string) (string, error) {
	return "", nil
}

func (r *blockingPeerEndpointLeaseReconciler) UpdateLease(ctx context.Context, serverID string, ip string, endpointPorts []corev1.EndpointPort) error {
	r.updateInFlight.Store(true)
	defer r.updateInFlight.Store(false)
	close(r.updating)
	<-r.release
	return nil
}

func (r *blockingPeerEndpointLeaseReconciler) RemoveLease(ctx context.Context, serverID string) error {
	r.removedDuringUpdate.Store(r.updateInFlight.Load())
	close(r.removed)
	<-r.release
	return nil
}

func (r *blockingPeerEndpointLeaseReconciler) Destroy() {
	r.destroyed.Store(true)
}

func (r *blockingPeerEndpointLeaseReconciler) StopReconciling() {}

func TestPeerEndpointLeaseControllerStopDoesNotBlockOnUpdateInFlight(t *testing.T) {
	tCtx := ktesting.Init(t)
	reconciler := &blockingPeerEndpointLeaseReconciler{
		updating: make(chan struct{}),
		release:  make(chan struct{}),
		removed:  make(chan struct{}),
	}
	release := sync.OnceFunc(func() { close(reconciler.release) })
	t.Cleanup(release)

	c := New("server-1", "1.2.3.4:6443", reconciler, 10*time.Millisecond, nil)
	updated := make(chan error, 1)
	go func() { updated <- c.UpdatePeerEndpointLeases(tCtx) }()

	select {
	case <-reconciler.updating:
	case <-time.After(wait.ForeverTestTimeout):
		t.Fatal("timed out waiting for the lease update to start")
	}

	stopped := make(chan struct{})
	go func() {
		defer close(stopped)
		c.Stop()
	}()

	select {
	case <-stopped:
	case <-time.After(wait.ForeverTestTimeout):
		t.Fatal("Stop() did not return while a lease update was in flight")
	}

	release()
	select {
	case err := <-updated:
		if err != nil {
			t.Fatalf("unexpected error updating the lease: %v", err)
		}
	case <-time.After(wait.ForeverTestTimeout):
		t.Fatal("timed out waiting for the lease update to return")
	}

	select {
	case <-reconciler.removed:
	case <-time.After(wait.ForeverTestTimeout):
		t.Fatal("RemoveLease() did not run after the lease update returned")
	}
	if reconciler.removedDuringUpdate.Load() {
		t.Error("RemoveLease() ran while a lease update was in flight")
	}

	c.Stop()
}

func TestPeerEndpointLeaseControllerStopWaitsForRemoveLease(t *testing.T) {
	reconciler := &blockingPeerEndpointLeaseReconciler{
		release: make(chan struct{}),
		removed: make(chan struct{}),
	}
	release := sync.OnceFunc(func() { close(reconciler.release) })
	t.Cleanup(release)

	c := New("server-1", "1.2.3.4:6443", reconciler, wait.ForeverTestTimeout, nil)
	stopped := make(chan struct{})
	go func() {
		defer close(stopped)
		c.Stop()
	}()

	select {
	case <-reconciler.removed:
	case <-time.After(wait.ForeverTestTimeout):
		t.Fatal("timed out waiting for Stop() to remove the lease")
	}
	select {
	case <-stopped:
		t.Fatal("Stop() returned before RemoveLease() did")
	case <-time.After(100 * time.Millisecond):
	}

	release()
	select {
	case <-stopped:
	case <-time.After(wait.ForeverTestTimeout):
		t.Fatal("Stop() did not return after RemoveLease() did")
	}
	if !reconciler.destroyed.Load() {
		t.Error("Stop() returned before Destroy() ran")
	}
}
