/*
Copyright 2025 The Kubernetes Authors.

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

package csi

import (
	"context"
	"errors"
	"slices"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	csipbv1 "github.com/container-storage-interface/spec/lib/go/csi"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/grpc"
	api "k8s.io/api/core/v1"
	v1 "k8s.io/api/storage/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	utilversion "k8s.io/apimachinery/pkg/util/version"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/client-go/informers"
	fakeclient "k8s.io/client-go/kubernetes/fake"
	"k8s.io/client-go/tools/cache"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	"k8s.io/ktesting"
	"k8s.io/kubernetes/pkg/features"
	fakecsi "k8s.io/kubernetes/pkg/volume/csi/fake"
	"k8s.io/kubernetes/pkg/volume/csi/nodeinfomanager"
	volumetest "k8s.io/kubernetes/pkg/volume/testing"
	"k8s.io/utils/ptr"
)

const (
	testNodeName       = "fakeNode"
	testNodeID         = "test-node-id"
	testMaxVolumes     = int64(10)
	testPeriod         = 60 * time.Second
	testFirstUpdate    = testPeriod / 2      // randN(n) == n/2 in the fixture
	testUpdateJitter   = testPeriod / 25 / 2 // half of the maximum jitter
	testUpdateInterval = testPeriod - testUpdateJitter
)

func TestNewCSINodeUpdater(t *testing.T) {
	updater, err := NewCSINodeUpdater(ktesting.Init(t), nil, nil)
	if err == nil {
		t.Error("expected an error for a nil informer")
	}
	if updater != nil {
		t.Error("expected a nil updater when the constructor fails")
	}
}

func TestCSINodeUpdaterPeriodicUpdate(t *testing.T) {
	periodSeconds := int64(testPeriod / time.Second)
	tCtx := ktesting.Init(t)

	type scenario struct {
		name    string
		drivers []*v1.CSIDriver
		// controllerFlow installs the driver with the ControllerGetNodeInfo flow.
		controllerFlow bool
		// gate enables the CSIControllerGetNodeInfo feature.
		gate bool
		run  func(tCtx ktesting.TContext, f *updaterFixture)
	}
	scenarios := []scenario{
		{
			name:    "the first update is spread evenly in the period",
			drivers: []*v1.CSIDriver{createTestDriver(testDriver, &periodSeconds)},
			run: func(tCtx ktesting.TContext, f *updaterFixture) {
				// The driver reports a new volume attachment limit, so that every update
				// of the CSINode is visible.
				f.nodeClient.setNodeInfo(testMaxVolumes * 2)
				f.updater.start(testDriver)

				synctest.Sleep(testFirstUpdate / 2)
				if calls := f.nodeClient.nodeGetInfoCalls(); calls != 0 {
					tCtx.Fatalf("NodeGetInfo before the scheduled time: %d calls", calls)
				}
				if count := allocatableCount(tCtx, f); count != testMaxVolumes {
					tCtx.Errorf("CSINode updated before the scheduled time: got %d, want %d", count, testMaxVolumes)
				}

				synctest.Sleep(testFirstUpdate)
				if calls := f.nodeClient.nodeGetInfoCalls(); calls != 1 {
					tCtx.Fatalf("NodeGetInfo after the first period (%v): got %d calls, want 1", testFirstUpdate, calls)
				}
				if count := allocatableCount(tCtx, f); count != testMaxVolumes*2 {
					tCtx.Errorf("unexpected volume attachment limit after the first update: got %d, want %d", count, testMaxVolumes*2)
				}

				// Later updates keep the period, minus half of the maximum jitter.
				f.nodeClient.setNodeInfo(testMaxVolumes * 3)
				firstUpdate := f.nodeClient.callTime(tCtx, 0)
				synctest.Sleep(time.Until(firstUpdate.Add(testUpdateInterval).Add(-time.Millisecond)))
				if calls := f.nodeClient.nodeGetInfoCalls(); calls != 1 {
					tCtx.Fatalf("NodeGetInfo before the second period: %d calls", calls)
				}
				synctest.Sleep(2 * time.Millisecond)
				if calls := f.nodeClient.nodeGetInfoCalls(); calls != 2 {
					tCtx.Fatalf("NodeGetInfo after the second period: got %d calls, want 2", calls)
				}
				if count := allocatableCount(tCtx, f); count != testMaxVolumes*3 {
					tCtx.Errorf("unexpected volume attachment limit after the second update: got %d, want %d", count, testMaxVolumes*3)
				}
			},
		},
		{
			name:    "no NodeAllocatableUpdatePeriodSeconds, no updates",
			drivers: []*v1.CSIDriver{createTestDriver(testDriver, nil)},
			run: func(tCtx ktesting.TContext, f *updaterFixture) {
				f.updater.start(testDriver)
				synctest.Sleep(2 * time.Hour)
				if calls := f.nodeClient.nodeGetInfoCalls(); calls != 0 {
					tCtx.Fatalf("unexpected NodeGetInfo calls: %d", calls)
				}
			},
		},
		{
			name:           "the driver reports its node info through the controller",
			drivers:        []*v1.CSIDriver{createTestDriver(testDriver, &periodSeconds)},
			controllerFlow: true,
			// The gate is needed to keep the flow: without it kubelet does not check the
			// NODE_INFO_FROM_CONTROLLER capability and always uses NodeGetInfo.
			gate: true,
			run: func(tCtx ktesting.TContext, f *updaterFixture) {
				f.updater.start(testDriver)
				before := f.csiNode(tCtx).Spec
				synctest.Sleep(2 * time.Hour)
				if calls := f.nodeClient.nodeGetInfoCalls(); calls != 0 {
					tCtx.Fatalf("unexpected NodeGetInfo calls: %d", calls)
				}
				if diff := cmp.Diff(before, f.csiNode(tCtx).Spec); diff != "" {
					tCtx.Errorf("unexpected CSINode change (-before +after):\n%s", diff)
				}
			},
		},
		{
			name:    "a CSIDriver update changes the period",
			drivers: []*v1.CSIDriver{createTestDriver(testDriver, &periodSeconds)},
			run: func(tCtx ktesting.TContext, f *updaterFixture) {
				f.updater.start(testDriver)
				synctest.Sleep(time.Second)
				if calls := f.nodeClient.nodeGetInfoCalls(); calls != 0 {
					tCtx.Fatalf("unexpected NodeGetInfo calls: %d", calls)
				}

				// The scheduled update is too far away for the new period, so the driver is
				// scheduled again uniformly in the new period.
				shortPeriodSeconds := int64(4)
				shortPeriod := time.Duration(shortPeriodSeconds) * time.Second
				f.nodeClient.setNodeInfo(testMaxVolumes * 2)
				f.mustUpdateCSIDriver(tCtx, &shortPeriodSeconds)

				synctest.Sleep(shortPeriod / 2)
				if calls := f.nodeClient.nodeGetInfoCalls(); calls != 1 {
					tCtx.Fatalf("NodeGetInfo after the new period: got %d calls, want 1", calls)
				}
				if count := allocatableCount(tCtx, f); count != testMaxVolumes*2 {
					tCtx.Errorf("unexpected volume attachment limit after the new period: got %d, want %d", count, testMaxVolumes*2)
				}

				// The following updates use the new period, minus half of the jitter.
				f.nodeClient.setNodeInfo(testMaxVolumes * 3)
				firstUpdate := f.nodeClient.callTime(tCtx, 0)
				synctest.Sleep(time.Until(firstUpdate.Add(shortPeriod - shortPeriod/50).Add(-time.Millisecond)))
				if calls := f.nodeClient.nodeGetInfoCalls(); calls != 1 {
					tCtx.Fatalf("NodeGetInfo before the second short period: %d calls", calls)
				}
				synctest.Sleep(2 * time.Millisecond)
				if calls := f.nodeClient.nodeGetInfoCalls(); calls != 2 {
					tCtx.Fatalf("NodeGetInfo after the second short period: got %d calls, want 2", calls)
				}
				if count := allocatableCount(tCtx, f); count != testMaxVolumes*3 {
					tCtx.Errorf("unexpected volume attachment limit after the second update: got %d, want %d", count, testMaxVolumes*3)
				}
			},
		},
		{
			name:    "deleting the CSIDriver disables periodic updates",
			drivers: []*v1.CSIDriver{createTestDriver(testDriver, &periodSeconds)},
			run: func(tCtx ktesting.TContext, f *updaterFixture) {
				f.updater.start(testDriver)
				synctest.Sleep(testFirstUpdate + time.Second)
				if calls := f.nodeClient.nodeGetInfoCalls(); calls != 1 {
					tCtx.Fatalf("updates after the first period: got %d, want 1", calls)
				}

				if err := f.client.StorageV1().CSIDrivers().Delete(tCtx, testDriver, metav1.DeleteOptions{}); err != nil {
					tCtx.Fatalf("failed to delete CSIDriver: %v", err)
				}
				synctest.Wait()

				f.nodeClient.setNodeInfo(testMaxVolumes * 3)
				synctest.Sleep(2 * time.Hour)
				if calls := f.nodeClient.nodeGetInfoCalls(); calls != 1 {
					tCtx.Fatalf("unexpected updates: %d NodeGetInfo calls", calls)
				}
			},
		},
	}

	for _, sc := range scenarios {
		tCtx.SyncTest(sc.name, func(tCtx ktesting.TContext) {
			// Always set the gate explicitly, the default may change.
			featuregatetesting.SetFeatureGateDuringTest(tCtx, utilfeature.DefaultFeatureGate, features.CSIControllerGetNodeInfo, sc.gate)
			f := newUpdaterFixture(tCtx, newTestNodeClient(false), sc.drivers...)
			if sc.controllerFlow {
				registerTestDriverWithControllerFlow(testDriver)
			} else {
				registerTestDriver(testDriver)
			}
			f.install(tCtx, sc.controllerFlow)
			sc.run(tCtx, f)
		})
	}
}

func TestCSINodeUpdaterFlowSwitch(t *testing.T) {
	periodSeconds := int64(testPeriod / time.Second)
	attachNotRequired := getTestCSIDriver(testDriver, nil, new(false), nil)
	attachNotRequired.Spec.NodeAllocatableUpdatePeriodSeconds = &periodSeconds
	tCtx := ktesting.Init(t)

	type scenario struct {
		name    string
		drivers []*v1.CSIDriver
		// register marks the driver as installed in csiDrivers.
		register func()
		// controllerFlow installs the driver into DriverRegistrations instead of Spec.Drivers.
		controllerFlow bool
		run            func(tCtx ktesting.TContext, f *updaterFixture)
	}
	scenarios := []scenario{
		{
			name:           "a CSIDriver without attach switches the driver to the NodeGetInfo flow",
			register:       func() { registerTestDriverWithControllerFlow(testDriver) },
			controllerFlow: true,
			run: func(tCtx ktesting.TContext, f *updaterFixture) {
				f.updater.start(testDriver)
				before := f.csiNode(tCtx).Spec
				synctest.Sleep(time.Hour)
				if diff := cmp.Diff(before, f.csiNode(tCtx).Spec); diff != "" {
					tCtx.Errorf("unexpected CSINode change (-before +after):\n%s", diff)
				}

				f.mustCreateCSIDriver(tCtx, attachNotRequired)

				spec := f.csiNode(tCtx).Spec
				entry := driversEntry(spec)
				if entry == nil {
					tCtx.Fatalf("kubelet did not install the driver into Spec.Drivers: %+v", spec)
				}
				if entry.NodeID != testNodeID {
					tCtx.Errorf("unexpected node ID: got %q, want %q", entry.NodeID, testNodeID)
				}
				if registered(spec) {
					tCtx.Errorf("kubelet did not remove the registration: %+v", spec.DriverRegistrations)
				}
				if driver, _ := csiDrivers.Get(testDriver); driver.nodeInfoFromController {
					tCtx.Error("the driver did not switch to the NodeGetInfo flow")
				}

				// The driver is now updated periodically, which also keeps Spec.Drivers fresh.
				f.nodeClient.setNodeInfo(testMaxVolumes * 2)
				synctest.Sleep(testFirstUpdate + time.Second)
				if count := allocatableCount(tCtx, f); count != testMaxVolumes*2 {
					tCtx.Errorf("unexpected volume attachment limit after the switch: got %d, want %d", count, testMaxVolumes*2)
				}
			},
		},
		{
			name:    "deleting the CSIDriver switches the driver back to the controller flow",
			drivers: []*v1.CSIDriver{attachNotRequired},
			register: func() {
				registerTestDriver(testDriver, func(d *Driver) {
					d.nodeSupportsNodeInfoFromController = true
				})
			},
			run: func(tCtx ktesting.TContext, f *updaterFixture) {
				f.updater.start(testDriver)
				synctest.Sleep(time.Second)
				if calls := f.nodeClient.nodeGetInfoCalls(); calls != 0 {
					tCtx.Fatalf("unexpected NodeGetInfo calls: %d", calls)
				}

				if err := f.client.StorageV1().CSIDrivers().Delete(tCtx, testDriver, metav1.DeleteOptions{}); err != nil {
					tCtx.Fatalf("failed to delete CSIDriver: %v", err)
				}
				synctest.Wait()

				// A missing CSIDriver object means that attach is required.
				spec := f.csiNode(tCtx).Spec
				if !registered(spec) {
					tCtx.Errorf("kubelet did not add the registration: %+v", spec)
				}
				if driversEntry(spec) == nil {
					tCtx.Errorf("kubelet removed Spec.Drivers, external-attacher keeps it up to date now: %+v", spec)
				}
				if driver, _ := csiDrivers.Get(testDriver); !driver.nodeInfoFromController {
					tCtx.Error("the driver did not switch to the controller flow")
				}

				// The driver is not updated periodically anymore. The install itself asked the
				// driver for its node ID, like the registration does.
				calls := f.nodeClient.nodeGetInfoCalls()
				if calls != 1 {
					tCtx.Fatalf("NodeGetInfo calls after the switch: got %d, want 1", calls)
				}
				f.nodeClient.setNodeInfo(testMaxVolumes * 2)
				synctest.Sleep(2 * time.Hour)
				if calls := f.nodeClient.nodeGetInfoCalls(); calls != 1 {
					tCtx.Fatalf("unexpected updates after the switch: %d NodeGetInfo calls", calls)
				}
			},
		},
		{
			name:     "a driver without the capability never switches the flow",
			register: func() { registerTestDriver(testDriver) },
			run: func(tCtx ktesting.TContext, f *updaterFixture) {
				f.updater.start(testDriver)
				before := f.csiNode(tCtx).Spec

				f.mustCreateCSIDriver(tCtx, attachNotRequired)
				synctest.Sleep(time.Hour)
				if diff := cmp.Diff(before, f.csiNode(tCtx).Spec); diff != "" {
					tCtx.Errorf("unexpected CSINode change (-before +after):\n%s", diff)
				}
				if driver, _ := csiDrivers.Get(testDriver); driver.nodeInfoFromController {
					tCtx.Error("the driver switched to the controller flow")
				}
			},
		},
		{
			name:           "a failed install is retried with backoff",
			register:       func() { registerTestDriverWithControllerFlow(testDriver) },
			controllerFlow: true,
			run: func(tCtx ktesting.TContext, f *updaterFixture) {
				// Inject the failure before the install, so that the node info manager is not
				// involved in the retries of the updater.
				f.nodeClient.setErr(errors.New("NodeGetInfo failed"))
				f.updater.start(testDriver)

				f.mustCreateCSIDriver(tCtx, attachNotRequired)
				if calls := f.nodeClient.nodeGetInfoCalls(); calls != 1 {
					tCtx.Fatalf("install attempts after the CSIDriver was created: got %d, want 1", calls)
				}

				// The first retry comes after a second, plus up to 10% jitter.
				synctest.Sleep(999 * time.Millisecond)
				if calls := f.nodeClient.nodeGetInfoCalls(); calls != 1 {
					tCtx.Fatalf("retried too early: %d install attempts", calls)
				}
				synctest.Sleep(101 * time.Millisecond)
				if calls := f.nodeClient.nodeGetInfoCalls(); calls != 2 {
					tCtx.Fatalf("retries after the first backoff: got %d, want 2", calls)
				}

				// The retry loop stops once the driver is installed.
				f.nodeClient.setErr(nil)
				synctest.Sleep(5 * time.Second)
				if calls := f.nodeClient.nodeGetInfoCalls(); calls != 3 {
					tCtx.Fatalf("install attempts after the install succeeded: got %d, want 3", calls)
				}
				spec := f.csiNode(tCtx).Spec
				if driversEntry(spec) == nil || registered(spec) {
					tCtx.Errorf("kubelet did not switch the driver to the NodeGetInfo flow: %+v", spec)
				}
				if driver, _ := csiDrivers.Get(testDriver); driver.nodeInfoFromController {
					tCtx.Error("the driver did not switch to the NodeGetInfo flow")
				}
			},
		},
	}

	for _, sc := range scenarios {
		tCtx.SyncTest(sc.name, func(tCtx ktesting.TContext) {
			featuregatetesting.SetFeatureGateDuringTest(tCtx, utilfeature.DefaultFeatureGate, features.CSIControllerGetNodeInfo, true)
			f := newUpdaterFixture(tCtx, newTestNodeClient(true), sc.drivers...)
			sc.register()
			f.install(tCtx, sc.controllerFlow)
			sc.run(tCtx, f)
		})
	}
}

func TestCSINodeUpdaterWorkerLifecycle(t *testing.T) {
	periodSeconds := int64(testPeriod / time.Second)

	ktesting.Init(t).SyncTest("", func(tCtx ktesting.TContext) {
		f := newUpdaterFixture(tCtx, newTestNodeClient(false), createTestDriver(testDriver, &periodSeconds))
		registerTestDriver(testDriver)
		f.install(tCtx, false)

		f.updater.start(testDriver)
		first := f.mustLoadWorker(tCtx, testDriver)

		// A new registration replaces the worker.
		f.updater.start(testDriver)
		if second := f.mustLoadWorker(tCtx, testDriver); second == first {
			tCtx.Fatal("start did not replace the worker")
		}
		// start waited for the previous worker to return.
		first.wg.Wait()

		// Only the new worker updates the driver.
		f.nodeClient.setNodeInfo(testMaxVolumes * 2)
		synctest.Sleep(testFirstUpdate + time.Second)
		if calls := f.nodeClient.nodeGetInfoCalls(); calls != 1 {
			tCtx.Fatalf("updates of the replaced worker: got %d NodeGetInfo calls, want 1", calls)
		}

		// join stops the worker, which must not update the driver anymore.
		f.updater.join(testDriver)
		if _, ok := f.updater.driverUpdaters.Load(testDriver); ok {
			tCtx.Error("join did not remove the worker")
		}
		f.nodeClient.setNodeInfo(testMaxVolumes * 3)
		synctest.Sleep(2 * time.Hour)
		if calls := f.nodeClient.nodeGetInfoCalls(); calls != 1 {
			tCtx.Fatalf("unexpected updates after join: %d NodeGetInfo calls", calls)
		}
	})
}

// updaterFixture runs a csiNodeUpdater for one node, with the real node info manager on top of a
// fake client.
type updaterFixture struct {
	client     *fakeclient.Clientset
	updater    *csiNodeUpdater
	nim        *nodeinfomanager.NodeInfoManager
	nodeClient *testNodeClient
}

func newUpdaterFixture(tCtx ktesting.TContext, nodeClient *testNodeClient, drivers ...*v1.CSIDriver) *updaterFixture {
	tCtx.Helper()

	objects := []runtime.Object{&api.Node{ObjectMeta: metav1.ObjectMeta{Name: testNodeName}}}
	for _, driver := range drivers {
		objects = append(objects, driver)
	}
	client := fakeclient.NewSimpleClientset(objects...)
	factory := informers.NewSharedInformerFactory(client, 0)
	informer := factory.Storage().V1().CSIDrivers().TypedInformer()
	factory.Start(tCtx.Done())
	if !cache.WaitFor(tCtx, "updater informer", informer.HasSyncedChecker()) {
		tCtx.Fatal("the CSIDriver informer did not sync")
	}
	useFakeNodeClient(tCtx, nodeClient)

	host := volumetest.NewFakeVolumeHostWithCSINodeName(tCtx, tCtx.TempDir(), client, nil, testNodeName, nil, nil)
	nim := nodeinfomanager.NewNodeInfoManager(types.NodeName(testNodeName), host, nil)

	updater, err := NewCSINodeUpdater(tCtx, nim, informer)
	if err != nil {
		tCtx.Fatalf("NewCSINodeUpdater failed: %v", err)
	}
	// Pin the schedule: the first update goes to the middle of the period, and the
	// later ones are moved earlier by half of the maximum jitter.
	updater.randN = func(n time.Duration) time.Duration { return n / 2 }
	updater.Run()

	csiDrivers.Clear()
	tCtx.Cleanup(func() {
		// The context of the bubble is canceled before its cleanup functions run, so the
		// goroutines only need to be waited for.
		updater.driverUpdaters.Range(func(_, value any) bool {
			value.(*updateWorker).wg.Wait()
			return true
		})
		csiDrivers.Clear()
	})

	return &updaterFixture{
		client:     client,
		updater:    updater,
		nim:        nim,
		nodeClient: nodeClient,
	}
}

// install records the driver in CSINode, like kubelet does on registration.
func (f *updaterFixture) install(tCtx ktesting.TContext, controllerFlow bool) {
	tCtx.Helper()
	var err error
	if controllerFlow {
		err = f.nim.InstallCSIDriverRegistration(tCtx, testDriver, testNodeID)
	} else {
		err = f.nim.InstallCSIDriver(tCtx, testDriver, testNodeID, testMaxVolumes, nil)
	}
	if err != nil {
		tCtx.Fatalf("failed to install the driver into CSINode: %v", err)
	}
}

func (f *updaterFixture) mustLoadWorker(tCtx ktesting.TContext, driverName string) *updateWorker {
	tCtx.Helper()
	value, ok := f.updater.driverUpdaters.Load(driverName)
	if !ok {
		tCtx.Fatalf("no worker for driver %s", driverName)
	}
	return value.(*updateWorker)
}

// csiNode returns the CSINode of the node.
func (f *updaterFixture) csiNode(tCtx ktesting.TContext) *v1.CSINode {
	tCtx.Helper()
	csiNode, err := f.client.StorageV1().CSINodes().Get(tCtx, testNodeName, metav1.GetOptions{})
	if err != nil {
		tCtx.Fatalf("failed to get CSINode: %v", err)
	}
	return csiNode
}

// mustCreateCSIDriver creates the CSIDriver and waits until the updater saw it.
func (f *updaterFixture) mustCreateCSIDriver(tCtx ktesting.TContext, csiDriver *v1.CSIDriver) {
	tCtx.Helper()
	if _, err := f.client.StorageV1().CSIDrivers().Create(tCtx, csiDriver, metav1.CreateOptions{}); err != nil {
		tCtx.Fatalf("failed to create CSIDriver: %v", err)
	}
	synctest.Wait()
}

// mustUpdateCSIDriver sets NodeAllocatableUpdatePeriodSeconds of the CSIDriver and waits until
// the updater saw it.
func (f *updaterFixture) mustUpdateCSIDriver(tCtx ktesting.TContext, periodSeconds *int64) {
	tCtx.Helper()
	csiDriver, err := f.client.StorageV1().CSIDrivers().Get(tCtx, testDriver, metav1.GetOptions{})
	if err != nil {
		tCtx.Fatalf("failed to get CSIDriver: %v", err)
	}
	csiDriver.Spec.NodeAllocatableUpdatePeriodSeconds = periodSeconds
	if _, err := f.client.StorageV1().CSIDrivers().Update(tCtx, csiDriver, metav1.UpdateOptions{}); err != nil {
		tCtx.Fatalf("failed to update CSIDriver: %v", err)
	}
	synctest.Wait()
}

// testNodeClient is a fake CSI node client whose node info and errors the test can change while
// the updater reads them.
type testNodeClient struct {
	*fakecsi.NodeClient

	mu        sync.Mutex
	limit     int64
	err       error
	callTimes []time.Time
}

func newTestNodeClient(nodeInfoFromController bool) *testNodeClient {
	return &testNodeClient{
		NodeClient: fakecsi.NewNodeClientWithNodeInfoFromController(nodeInfoFromController),
		limit:      testMaxVolumes,
	}
}

func (c *testNodeClient) NodeGetInfo(ctx context.Context, in *csipbv1.NodeGetInfoRequest, opts ...grpc.CallOption) (*csipbv1.NodeGetInfoResponse, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.callTimes = append(c.callTimes, time.Now())
	if c.err != nil {
		return nil, c.err
	}
	return &csipbv1.NodeGetInfoResponse{NodeId: testNodeID, MaxVolumesPerNode: c.limit}, nil
}

// setNodeInfo changes the volume attachment limit reported by the driver.
func (c *testNodeClient) setNodeInfo(limit int64) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.limit = limit
}

// setErr makes NodeGetInfo fail while err is not nil.
func (c *testNodeClient) setErr(err error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.err = err
}

// callTime returns the time of the nth NodeGetInfo call.
func (c *testNodeClient) callTime(tCtx ktesting.TContext, n int) time.Time {
	tCtx.Helper()
	c.mu.Lock()
	defer c.mu.Unlock()
	if len(c.callTimes) <= n {
		tCtx.Fatalf("only %d NodeGetInfo calls, want at least %d", len(c.callTimes), n+1)
	}
	return c.callTimes[n]
}

func (c *testNodeClient) nodeGetInfoCalls() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.callTimes)
}

// driversEntry returns the Spec.Drivers entry of the test driver, nil if the driver is not installed.
func driversEntry(spec v1.CSINodeSpec) *v1.CSINodeDriver {
	i := slices.IndexFunc(spec.Drivers, func(d v1.CSINodeDriver) bool { return d.Name == testDriver })
	if i < 0 {
		return nil
	}
	return &spec.Drivers[i]
}

// registered returns true if Spec.DriverRegistrations contains the test driver.
func registered(spec v1.CSINodeSpec) bool {
	return slices.ContainsFunc(spec.DriverRegistrations, func(r v1.CSINodeDriverRegistration) bool {
		return r.Name == testDriver
	})
}

// allocatableCount returns the volume attachment limit of the test driver in CSINode.
func allocatableCount(tCtx ktesting.TContext, f *updaterFixture) int64 {
	tCtx.Helper()
	entry := driversEntry(f.csiNode(tCtx).Spec)
	if entry == nil {
		tCtx.Fatal("the driver is not installed in CSINode")
	}
	if entry.Allocatable == nil {
		return 0
	}
	return int64(ptr.Deref(entry.Allocatable.Count, 0))
}

func createTestDriver(name string, updatePeriodSeconds *int64) *v1.CSIDriver {
	return &v1.CSIDriver{
		ObjectMeta: metav1.ObjectMeta{
			Name: name,
		},
		Spec: v1.CSIDriverSpec{
			NodeAllocatableUpdatePeriodSeconds: updatePeriodSeconds,
		},
	}
}

// registerTestDriver marks the driver as installed with the NodeGetInfo flow.
func registerTestDriver(name string, mutate ...func(*Driver)) {
	driver := Driver{
		endpoint:                "test-endpoint",
		timeout:                 csiTimeout,
		highestSupportedVersion: utilversion.MustParseSemantic("1.0.0"),
	}
	for _, m := range mutate {
		m(&driver)
	}
	csiDrivers.Set(name, driver)
}

// registerTestDriverWithControllerFlow marks the driver as installed with the ControllerGetNodeInfo flow.
func registerTestDriverWithControllerFlow(name string) {
	registerTestDriver(name, func(d *Driver) {
		d.nodeSupportsNodeInfoFromController = true
		d.nodeInfoFromController = true
	})
}
