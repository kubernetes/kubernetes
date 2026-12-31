/*
Copyright 2014 The Kubernetes Authors.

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

package status

import (
	"context"
	"fmt"
	"math/rand"
	"reflect"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	clientset "k8s.io/client-go/kubernetes"
	"k8s.io/client-go/kubernetes/fake"
	core "k8s.io/client-go/testing"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	"k8s.io/component-base/metrics/legacyregistry"
	"k8s.io/component-base/metrics/testutil"
	"k8s.io/klog/v2"
	"k8s.io/klog/v2/ktesting"
	podutil "k8s.io/kubernetes/pkg/api/v1/pod"
	api "k8s.io/kubernetes/pkg/apis/core"
	"k8s.io/kubernetes/pkg/features"
	kubecontainer "k8s.io/kubernetes/pkg/kubelet/container"
	"k8s.io/kubernetes/pkg/kubelet/metrics"
	kubepod "k8s.io/kubernetes/pkg/kubelet/pod"
	statustest "k8s.io/kubernetes/pkg/kubelet/status/testing"
	kubetypes "k8s.io/kubernetes/pkg/kubelet/types"
	"k8s.io/kubernetes/pkg/kubelet/util"
	"k8s.io/utils/ptr"
)

type mutablePodManager interface {
	AddPod(*v1.Pod)
	UpdatePod(*v1.Pod)
	RemovePod(*v1.Pod)
}

// Generate new instance of test pod with the same initial value.
func getTestPod() *v1.Pod {
	return &v1.Pod{
		TypeMeta: metav1.TypeMeta{
			Kind:       "Pod",
			APIVersion: "v1",
		},
		ObjectMeta: metav1.ObjectMeta{
			UID:       "12345678",
			Name:      "foo",
			Namespace: "new",
		},
	}
}

// After adding reconciliation, if status in pod manager is different from the cached status, a reconciliation
// will be triggered, which will mess up all the old unit test.
// To simplify the implementation of unit test, we add testSyncBatch() here, it will make sure the statuses in
// pod manager the same with cached ones before syncBatch(true) so as to avoid reconciling.
func (m *manager) testSyncBatch(ctx context.Context) {
	for uid, status := range m.podStatuses {
		pod, ok := m.podManager.GetPodByUID(uid)
		if ok {
			pod.Status = status.status
		}
		pod, ok = m.podManager.GetMirrorPodByPod(pod)
		if ok {
			pod.Status = status.status
		}
	}
	m.syncBatch(ctx, true)
}

func newTestManager(kubeClient clientset.Interface) *manager {
	podManager := kubepod.NewBasicPodManager()
	podManager.(mutablePodManager).AddPod(getTestPod())
	podStartupLatencyTracker := util.NewPodStartupLatencyTracker()
	return NewManager(kubeClient, podManager, &statustest.FakePodDeletionSafetyProvider{}, podStartupLatencyTracker).(*manager)
}

func generateRandomMessage() string {
	return strconv.Itoa(rand.Int())
}

func getRandomPodStatus() v1.PodStatus {
	return v1.PodStatus{
		Message: generateRandomMessage(),
	}
}

func verifyActions(t *testing.T, manager *manager, expectedActions []core.Action) {
	_, ctx := ktesting.NewTestContext(t)
	t.Helper()
	manager.consumeUpdates(ctx)
	actions := manager.kubeClient.(*fake.Clientset).Actions()
	defer manager.kubeClient.(*fake.Clientset).ClearActions()
	if len(actions) != len(expectedActions) {
		t.Fatalf("unexpected actions: %s", cmp.Diff(expectedActions, actions))
	}
	for i := 0; i < len(actions); i++ {
		e := expectedActions[i]
		a := actions[i]
		if !a.Matches(e.GetVerb(), e.GetResource().Resource) || a.GetSubresource() != e.GetSubresource() {
			t.Errorf("unexpected actions: %s", cmp.Diff(expectedActions, actions))
		}
	}
}

func verifyUpdates(t *testing.T, manager *manager, expectedUpdates int) {
	_, ctx := ktesting.NewTestContext(t)
	t.Helper()
	// Consume all updates in the channel.
	numUpdates := manager.consumeUpdates(ctx)
	if numUpdates != expectedUpdates {
		t.Errorf("unexpected number of updates %d, expected %d", numUpdates, expectedUpdates)
	}
}

func (m *manager) consumeUpdates(ctx context.Context) int {
	updates := 0
	for {
		select {
		case <-m.podStatusChannel:
			updates += m.syncBatch(ctx, false)
		default:
			return updates
		}
	}
}

func TestNewStatus(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	syncer := newTestManager(&fake.Clientset{})
	testPod := getTestPod()
	syncer.SetPodStatus(logger, testPod, getRandomPodStatus())
	verifyUpdates(t, syncer, 1)

	status := expectPodStatus(t, syncer, testPod)
	if status.StartTime.IsZero() {
		t.Errorf("SetPodStatus did not set a proper start time value")
	}
}

func TestNewStatusPreservesPodStartTime(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	syncer := newTestManager(&fake.Clientset{})
	pod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			UID:       "12345678",
			Name:      "foo",
			Namespace: "new",
		},
		Status: v1.PodStatus{},
	}
	now := metav1.Now()
	startTime := metav1.NewTime(now.Time.Add(-1 * time.Minute))
	pod.Status.StartTime = &startTime
	syncer.SetPodStatus(logger, pod, getRandomPodStatus())

	status := expectPodStatus(t, syncer, pod)
	if !status.StartTime.Time.Equal(startTime.Rfc3339Copy().Time) {
		t.Errorf("Unexpected start time, expected %v, actual %v", startTime.Rfc3339Copy(), status.StartTime)
	}
}

func getReadyPodStatus() v1.PodStatus {
	return v1.PodStatus{
		Conditions: []v1.PodCondition{
			{
				Type:   v1.PodReady,
				Status: v1.ConditionTrue,
			},
		},
	}
}

func TestNewStatusSetsReadyTransitionTime(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	syncer := newTestManager(&fake.Clientset{})
	podStatus := getReadyPodStatus()
	pod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			UID:       "12345678",
			Name:      "foo",
			Namespace: "new",
		},
		Status: v1.PodStatus{},
	}
	syncer.SetPodStatus(logger, pod, podStatus)
	verifyUpdates(t, syncer, 1)
	status := expectPodStatus(t, syncer, pod)
	readyCondition := podutil.GetPodReadyCondition(status)
	if readyCondition.LastTransitionTime.IsZero() {
		logger.Error(nil, "Unexpected: last transition time not set")
	}
}

func TestChangedStatus(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	syncer := newTestManager(&fake.Clientset{})
	testPod := getTestPod()
	syncer.SetPodStatus(logger, testPod, getRandomPodStatus())
	verifyUpdates(t, syncer, 1)
	syncer.SetPodStatus(logger, testPod, getRandomPodStatus())
	verifyUpdates(t, syncer, 1)
}

func TestChangedStatusKeepsStartTime(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	syncer := newTestManager(&fake.Clientset{})
	testPod := getTestPod()
	now := metav1.Now()
	firstStatus := getRandomPodStatus()
	firstStatus.StartTime = &now
	syncer.SetPodStatus(logger, testPod, firstStatus)
	verifyUpdates(t, syncer, 1)
	syncer.SetPodStatus(logger, testPod, getRandomPodStatus())
	verifyUpdates(t, syncer, 1)
	finalStatus := expectPodStatus(t, syncer, testPod)
	if finalStatus.StartTime.IsZero() {
		t.Errorf("StartTime should not be zero")
	}
	expected := now.Rfc3339Copy()
	if !finalStatus.StartTime.Equal(&expected) {
		t.Errorf("Expected %v, but got %v", expected, finalStatus.StartTime)
	}
}

func TestChangedStatusUpdatesLastTransitionTime(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	syncer := newTestManager(&fake.Clientset{})
	podStatus := getReadyPodStatus()
	pod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			UID:       "12345678",
			Name:      "foo",
			Namespace: "new",
		},
		Status: v1.PodStatus{},
	}
	syncer.SetPodStatus(logger, pod, podStatus)
	verifyUpdates(t, syncer, 1)
	oldStatus := expectPodStatus(t, syncer, pod)
	anotherStatus := getReadyPodStatus()
	anotherStatus.Conditions[0].Status = v1.ConditionFalse
	syncer.SetPodStatus(logger, pod, anotherStatus)
	verifyUpdates(t, syncer, 1)
	newStatus := expectPodStatus(t, syncer, pod)

	oldReadyCondition := podutil.GetPodReadyCondition(oldStatus)
	newReadyCondition := podutil.GetPodReadyCondition(newStatus)
	if newReadyCondition.LastTransitionTime.IsZero() {
		t.Errorf("Unexpected: last transition time not set")
	}
	if newReadyCondition.LastTransitionTime.Before(&oldReadyCondition.LastTransitionTime) {
		t.Errorf("Unexpected: new transition time %s, is before old transition time %s", newReadyCondition.LastTransitionTime, oldReadyCondition.LastTransitionTime)
	}
}

func TestUnchangedStatus(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	syncer := newTestManager(&fake.Clientset{})
	testPod := getTestPod()
	podStatus := getRandomPodStatus()
	syncer.SetPodStatus(logger, testPod, podStatus)
	syncer.SetPodStatus(logger, testPod, podStatus)
	verifyUpdates(t, syncer, 1)
}

func TestUnchangedStatusPreservesLastTransitionTime(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	syncer := newTestManager(&fake.Clientset{})
	podStatus := getReadyPodStatus()
	pod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			UID:       "12345678",
			Name:      "foo",
			Namespace: "new",
		},
		Status: v1.PodStatus{},
	}
	syncer.SetPodStatus(logger, pod, podStatus)
	verifyUpdates(t, syncer, 1)
	oldStatus := expectPodStatus(t, syncer, pod)
	anotherStatus := getReadyPodStatus()
	syncer.SetPodStatus(logger, pod, anotherStatus)
	// No update.
	verifyUpdates(t, syncer, 0)
	newStatus := expectPodStatus(t, syncer, pod)

	oldReadyCondition := podutil.GetPodReadyCondition(oldStatus)
	newReadyCondition := podutil.GetPodReadyCondition(newStatus)
	if newReadyCondition.LastTransitionTime.IsZero() {
		t.Errorf("Unexpected: last transition time not set")
	}
	if !oldReadyCondition.LastTransitionTime.Equal(&newReadyCondition.LastTransitionTime) {
		t.Errorf("Unexpected: new transition time %s, is not equal to old transition time %s", newReadyCondition.LastTransitionTime, oldReadyCondition.LastTransitionTime)
	}
}

func TestSyncPodIgnoresNotFound(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	client := fake.Clientset{}
	syncer := newTestManager(&client)
	client.AddReactor("get", "pods", func(action core.Action) (bool, runtime.Object, error) {
		return true, nil, errors.NewNotFound(api.Resource("pods"), "test-pod")
	})
	syncer.SetPodStatus(logger, getTestPod(), getRandomPodStatus())
	verifyActions(t, syncer, []core.Action{getAction()})
}

func TestSyncPodNotFoundDoesNotFlood(t *testing.T) {
	t.Run("orphaned pod absent from podManager stops 404 GETs even on forced DeletionTimestamp retries", func(t *testing.T) {
		logger, ctx := ktesting.NewTestContext(t)
		now := metav1.Now()
		pod := getTestPod()
		pod.DeletionTimestamp = &now
		otherPod := getTestPod()
		otherPod.UID = "other-uid"
		otherPod.Name = "other-foo"

		client := fake.NewSimpleClientset(otherPod)
		notFoundGets := 0
		client.PrependReactor("get", "pods", func(action core.Action) (bool, runtime.Object, error) {
			if action.(core.GetAction).GetName() == pod.Name {
				notFoundGets++
				return true, nil, errors.NewNotFound(api.Resource("pods"), pod.Name)
			}
			return false, nil, nil
		})
		syncer := newTestManager(client)
		syncer.podManager.(mutablePodManager).UpdatePod(pod)
		syncer.podManager.(mutablePodManager).AddPod(otherPod)

		// While the pod is still in podManager (watch lag), NotFound records the version
		// so unrelated pod syncs do not cause repeated 404 GETs.
		syncer.SetPodStatus(logger, pod, v1.PodStatus{Message: "v1"})
		verifyActions(t, syncer, []core.Action{getAction()})
		assert.Equal(t, 1, notFoundGets)
		assert.Equal(t, uint64(1), syncer.apiStatusVersions[kubetypes.MirrorPodUID(pod.UID)])

		syncer.SetPodStatus(logger, otherPod, v1.PodStatus{Message: "other-v1"})
		verifyActions(t, syncer, []core.Action{getAction(), patchAction()})
		assert.Equal(t, 1, notFoundGets)
		otherStatus, ok := syncer.GetPodStatus(otherPod.UID)
		require.True(t, ok)
		otherPod.Status = otherStatus
		syncer.podManager.(mutablePodManager).UpdatePod(otherPod)

		// Once removed from podManager (after API deletion while local termination keeps retrying
		// on a degraded node), repeated SetPodStatus calls with DeletionTimestamp set bump version
		// via forceUpdate but must not issue any API GETs.
		syncer.podManager.(mutablePodManager).RemovePod(pod)
		for range 3 {
			syncer.SetPodStatus(logger, pod, v1.PodStatus{Message: "v1"})
			verifyActions(t, syncer, []core.Action{})
		}
		assert.Equal(t, 0, syncer.syncBatch(ctx, false))
		assert.Equal(t, 0, syncer.syncBatch(ctx, true))
		verifyActions(t, syncer, []core.Action{})
		assert.Equal(t, 1, notFoundGets)

		// Even if RemoveOrphanedStatuses clears podStatuses and a retrying pod worker re-inserts
		// status at version 1, local GetPodStatus stays updated while API sync issues 0 GETs.
		syncer.RemoveOrphanedStatuses(logger, map[types.UID]bool{otherPod.UID: true})
		syncer.SetPodStatus(logger, pod, v1.PodStatus{Message: "v2"})
		cachedStatus, ok := syncer.GetPodStatus(pod.UID)
		require.True(t, ok)
		assert.Equal(t, "v2", cachedStatus.Message)
		verifyActions(t, syncer, []core.Action{})
		assert.Equal(t, 0, syncer.syncBatch(ctx, true))
		verifyActions(t, syncer, []core.Action{})
		assert.Equal(t, 1, notFoundGets)

		// Once RemoveOrphanedStatuses clears podStatuses and no further updates arrive,
		// periodic sync cleans up apiStatusVersions too.
		syncer.RemoveOrphanedStatuses(logger, map[types.UID]bool{otherPod.UID: true})
		assert.Equal(t, 0, syncer.syncBatch(ctx, true))
		assert.NotContains(t, syncer.apiStatusVersions, kubetypes.MirrorPodUID(pod.UID))
		assert.Contains(t, syncer.apiStatusVersions, kubetypes.MirrorPodUID(otherPod.UID))
	})

	t.Run("static pod records mirror pod UID on NotFound and keeps syncing live mirror pod", func(t *testing.T) {
		logger, ctx := ktesting.NewTestContext(t)
		staticPod := getTestPod()
		staticPod.UID = "static-uid"
		staticPod.Name = "static-foo"
		staticPod.Annotations = map[string]string{kubetypes.ConfigSourceAnnotationKey: "file"}

		mirrorPod1 := getTestPod()
		mirrorPod1.UID = "mirror-uid-1"
		mirrorPod1.Name = staticPod.Name
		mirrorPod1.Annotations = map[string]string{
			kubetypes.ConfigSourceAnnotationKey: "api",
			kubetypes.ConfigMirrorAnnotationKey: "mirror",
		}

		mirrorPod2 := mirrorPod1.DeepCopy()
		mirrorPod2.UID = "mirror-uid-2"

		client := fake.NewSimpleClientset(mirrorPod2)
		returnNotFound := true
		client.PrependReactor("get", "pods", func(action core.Action) (bool, runtime.Object, error) {
			if returnNotFound {
				return true, nil, errors.NewNotFound(api.Resource("pods"), staticPod.Name)
			}
			return false, nil, nil
		})

		syncer := newTestManager(client)
		syncer.podManager.(mutablePodManager).AddPod(staticPod)
		syncer.podManager.(mutablePodManager).AddPod(mirrorPod1)

		syncer.SetPodStatus(logger, staticPod, v1.PodStatus{Message: "v1"})
		verifyActions(t, syncer, []core.Action{getAction()})
		assert.Equal(t, uint64(1), syncer.apiStatusVersions[kubetypes.MirrorPodUID(mirrorPod1.UID)])
		assert.NotContains(t, syncer.apiStatusVersions, kubetypes.MirrorPodUID(staticPod.UID))

		// Mirror pod UID was marked synced, so non-periodic syncs do not repeat 404 GETs.
		assert.Equal(t, 0, syncer.syncBatch(ctx, false))
		verifyActions(t, syncer, []core.Action{})

		// Once a replacement mirror pod with a new UID appears, its status syncs immediately.
		returnNotFound = false
		syncer.podManager.(mutablePodManager).RemovePod(mirrorPod1)
		syncer.podManager.(mutablePodManager).AddPod(mirrorPod2)
		assert.Equal(t, 1, syncer.syncBatch(ctx, false))
		verifyActions(t, syncer, []core.Action{getAction(), patchAction()})

		// Periodic sync cleans up the stale mirrorPod1 entry while keeping mirrorPod2.
		syncedStatus, ok := syncer.GetPodStatus(staticPod.UID)
		require.True(t, ok)
		mirrorPod2.Status = syncedStatus
		syncer.podManager.(mutablePodManager).UpdatePod(mirrorPod2)
		assert.Equal(t, 0, syncer.syncBatch(ctx, true))
		assert.NotContains(t, syncer.apiStatusVersions, kubetypes.MirrorPodUID(mirrorPod1.UID))
		assert.Equal(t, uint64(1), syncer.apiStatusVersions[kubetypes.MirrorPodUID(mirrorPod2.UID)])

		// Removing the static pod while its mirror pod is still present (static pod terminating)
		// must continue syncing status updates to the live mirror pod.
		syncer.podManager.(mutablePodManager).RemovePod(staticPod)
		syncer.SetPodStatus(logger, staticPod, v1.PodStatus{Message: "v2"})
		verifyActions(t, syncer, []core.Action{getAction(), patchAction()})
		assert.Equal(t, uint64(2), syncer.apiStatusVersions[kubetypes.MirrorPodUID(mirrorPod2.UID)])

		// Once the mirror pod is also removed from podManager, further updates stop issuing API GETs.
		syncer.podManager.(mutablePodManager).RemovePod(mirrorPod2)
		syncer.SetPodStatus(logger, staticPod, v1.PodStatus{Message: "v3"})
		verifyActions(t, syncer, []core.Action{})
		assert.Equal(t, 0, syncer.syncBatch(ctx, true))
		verifyActions(t, syncer, []core.Action{})
	})

	t.Run("pod still in podManager reconciles on periodic sync after transient NotFound", func(t *testing.T) {
		logger, ctx := ktesting.NewTestContext(t)
		pod := getTestPod()
		client := fake.NewSimpleClientset(pod)
		returnNotFound := true
		client.PrependReactor("get", "pods", func(action core.Action) (bool, runtime.Object, error) {
			if returnNotFound {
				return true, nil, errors.NewNotFound(api.Resource("pods"), pod.Name)
			}
			return false, nil, nil
		})

		syncer := newTestManager(client)
		syncer.SetPodStatus(logger, pod, v1.PodStatus{Message: "v1"})
		verifyActions(t, syncer, []core.Action{getAction()})

		// Non-periodic sync does not flood while version is unchanged.
		assert.Equal(t, 0, syncer.syncBatch(ctx, false))
		verifyActions(t, syncer, []core.Action{})

		// If NotFound persists on periodic sync, needsReconcile retries once and
		// re-records the version so non-periodic syncs still do not flood.
		assert.Equal(t, 1, syncer.syncBatch(ctx, true))
		verifyActions(t, syncer, []core.Action{getAction()})
		assert.Equal(t, 0, syncer.syncBatch(ctx, false))
		verifyActions(t, syncer, []core.Action{})

		// Once the pod is reachable again, periodic sync reconciles the mismatched status.
		returnNotFound = false
		assert.Equal(t, 1, syncer.syncBatch(ctx, true))
		verifyActions(t, syncer, []core.Action{getAction(), patchAction()})
	})

	t.Run("clears apiStatusVersions when recreated pod UID mismatches after NotFound", func(t *testing.T) {
		logger, _ := ktesting.NewTestContext(t)
		oldPod := getTestPod()
		oldPod.UID = "old-uid"
		recreatedPod := getTestPod()
		recreatedPod.UID = "new-uid"

		client := fake.NewSimpleClientset(recreatedPod)
		returnNotFound := true
		client.PrependReactor("get", "pods", func(action core.Action) (bool, runtime.Object, error) {
			if returnNotFound {
				return true, nil, errors.NewNotFound(api.Resource("pods"), oldPod.Name)
			}
			return false, nil, nil
		})

		syncer := newTestManager(client)
		syncer.podManager.(mutablePodManager).AddPod(oldPod)

		syncer.SetPodStatus(logger, oldPod, v1.PodStatus{Message: "v1"})
		verifyActions(t, syncer, []core.Action{getAction()})
		assert.Equal(t, uint64(1), syncer.apiStatusVersions[kubetypes.MirrorPodUID(oldPod.UID)])

		// Pod is recreated with a different UID on the apiserver; the next status update
		// detects the mismatch and clears both podStatuses and apiStatusVersions for oldPod.
		returnNotFound = false
		syncer.SetPodStatus(logger, oldPod, v1.PodStatus{Message: "v2"})
		verifyActions(t, syncer, []core.Action{getAction()})
		_, ok := syncer.GetPodStatus(oldPod.UID)
		assert.False(t, ok)
		assert.NotContains(t, syncer.apiStatusVersions, kubetypes.MirrorPodUID(oldPod.UID))
	})
}

func TestSyncPod(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	syncer := newTestManager(&fake.Clientset{})
	testPod := getTestPod()
	syncer.kubeClient = fake.NewSimpleClientset(testPod)
	syncer.SetPodStatus(logger, testPod, getRandomPodStatus())
	verifyActions(t, syncer, []core.Action{getAction(), patchAction()})
}

func TestSyncPodChecksMismatchedUID(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	syncer := newTestManager(&fake.Clientset{})
	pod := getTestPod()
	pod.UID = "first"
	syncer.podManager.(mutablePodManager).AddPod(pod)
	differentPod := getTestPod()
	differentPod.UID = "second"
	syncer.podManager.(mutablePodManager).AddPod(differentPod)
	syncer.kubeClient = fake.NewSimpleClientset(pod)
	syncer.SetPodStatus(logger, differentPod, getRandomPodStatus())
	verifyActions(t, syncer, []core.Action{getAction()})
}

func TestSyncPodNoDeadlock(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	client := &fake.Clientset{}
	m := newTestManager(client)
	pod := getTestPod()

	// Setup fake client.
	var ret *v1.Pod
	var err error
	client.AddReactor("*", "pods", func(action core.Action) (bool, runtime.Object, error) {
		switch action := action.(type) {
		case core.GetAction:
			assert.Equal(t, pod.Name, action.GetName(), "Unexpected GetAction: %+v", action)
		case core.UpdateAction:
			assert.Equal(t, pod.Name, action.GetObject().(*v1.Pod).Name, "Unexpected UpdateAction: %+v", action)
		default:
			assert.Fail(t, "Unexpected Action: %+v", action)
		}
		return true, ret, err
	})

	pod.Status.ContainerStatuses = []v1.ContainerStatus{{State: v1.ContainerState{Running: &v1.ContainerStateRunning{}}}}

	t.Logf("Pod not found.")
	ret = nil
	err = errors.NewNotFound(api.Resource("pods"), pod.Name)
	m.SetPodStatus(logger, pod, getRandomPodStatus())
	verifyActions(t, m, []core.Action{getAction()})

	t.Logf("Pod was recreated.")
	ret = getTestPod()
	ret.UID = "other_pod"
	err = nil
	m.SetPodStatus(logger, pod, getRandomPodStatus())
	verifyActions(t, m, []core.Action{getAction()})

	t.Logf("Pod not deleted (success case).")
	ret = getTestPod()
	m.SetPodStatus(logger, pod, getRandomPodStatus())
	verifyActions(t, m, []core.Action{getAction(), patchAction()})

	t.Logf("Pod is terminated, but still running.")
	pod.DeletionTimestamp = &metav1.Time{Time: time.Now()}
	m.SetPodStatus(logger, pod, getRandomPodStatus())
	verifyActions(t, m, []core.Action{getAction(), patchAction()})

	t.Logf("Pod is terminated successfully.")
	pod.Status.ContainerStatuses[0].State.Running = nil
	pod.Status.ContainerStatuses[0].State.Terminated = &v1.ContainerStateTerminated{}
	m.SetPodStatus(logger, pod, getRandomPodStatus())
	verifyActions(t, m, []core.Action{getAction(), patchAction()})

	t.Logf("Error case.")
	ret = nil
	err = fmt.Errorf("intentional test error")
	m.SetPodStatus(logger, pod, getRandomPodStatus())
	verifyActions(t, m, []core.Action{getAction()})
}

func TestStaleUpdates(t *testing.T) {
	logger, ctx := ktesting.NewTestContext(t)
	pod := getTestPod()
	client := fake.NewSimpleClientset(pod)
	m := newTestManager(client)

	status := v1.PodStatus{Message: "initial status"}
	m.SetPodStatus(logger, pod, status)
	status.Message = "first version bump"
	m.SetPodStatus(logger, pod, status)
	status.Message = "second version bump"
	m.SetPodStatus(logger, pod, status)

	t.Logf("sync batch before syncPods pushes latest status, resulting in one update during the batch")
	m.syncBatch(ctx, true)
	verifyUpdates(t, m, 0)
	verifyActions(t, m, []core.Action{getAction(), patchAction()})
	t.Logf("Nothing left in the channel to sync")
	verifyActions(t, m, []core.Action{})

	logger.Info("Unchanged status should not send an update")
	m.SetPodStatus(logger, pod, status)
	verifyUpdates(t, m, 0)

	logger.Info("... even if it's stale as long as nothing changes")
	mirrorPodUID := kubetypes.MirrorPodUID(pod.UID)
	m.apiStatusVersions[mirrorPodUID] = m.apiStatusVersions[mirrorPodUID] - 1

	m.SetPodStatus(logger, pod, status)
	m.syncBatch(ctx, true)
	verifyActions(t, m, []core.Action{getAction()})

	logger.Info("Nothing stuck in the pipe")
	verifyUpdates(t, m, 0)
}

// shuffle returns a new shuffled list of container statuses.
func shuffle(statuses []v1.ContainerStatus) []v1.ContainerStatus {
	numStatuses := len(statuses)
	randIndexes := rand.Perm(numStatuses)
	shuffled := make([]v1.ContainerStatus, numStatuses)
	for i := 0; i < numStatuses; i++ {
		shuffled[i] = statuses[randIndexes[i]]
	}
	return shuffled
}

func TestStatusEquality(t *testing.T) {
	getContainersAndStatuses := func() ([]v1.Container, []v1.ContainerStatus) {
		var containers []v1.Container
		var containerStatuses []v1.ContainerStatus
		for i := 0; i < 10; i++ {
			containerName := fmt.Sprintf("container%d", i)
			containers = append(containers, v1.Container{Name: containerName})
			containerStatuses = append(containerStatuses, v1.ContainerStatus{Name: containerName})
		}
		return containers, containerStatuses
	}
	containers, containerStatuses := getContainersAndStatuses()
	pod := v1.Pod{
		Spec: v1.PodSpec{
			InitContainers: containers,
		},
	}
	podStatus := v1.PodStatus{
		ContainerStatuses:          containerStatuses,
		InitContainerStatuses:      containerStatuses,
		EphemeralContainerStatuses: containerStatuses,
	}
	for i := 0; i < 10; i++ {
		oldPodStatus := v1.PodStatus{
			ContainerStatuses:          shuffle(podStatus.ContainerStatuses),
			InitContainerStatuses:      shuffle(podStatus.InitContainerStatuses),
			EphemeralContainerStatuses: shuffle(podStatus.EphemeralContainerStatuses),
		}
		normalizeStatus(&pod, &oldPodStatus)
		normalizeStatus(&pod, &podStatus)
		if !isPodStatusByKubeletEqual(&oldPodStatus, &podStatus) {
			t.Fatalf("Order of container statuses should not affect normalized equality.")
		}
	}

	oldPodStatus := podStatus
	podStatus.Conditions = append(podStatus.Conditions, v1.PodCondition{
		Type:   v1.PodConditionType("www.example.com/feature"),
		Status: v1.ConditionTrue,
	})

	oldPodStatus.Conditions = append(podStatus.Conditions, v1.PodCondition{
		Type:   v1.PodConditionType("www.example.com/feature"),
		Status: v1.ConditionFalse,
	})

	normalizeStatus(&pod, &oldPodStatus)
	normalizeStatus(&pod, &podStatus)
	if !isPodStatusByKubeletEqual(&oldPodStatus, &podStatus) {
		t.Fatalf("Differences in pod condition not owned by kubelet should not affect normalized equality.")
	}

	claimStatusA := v1.PodResourceClaimStatus{
		Name:              "my-claim",
		ResourceClaimName: ptr.To("claim"),
	}
	extendedClaimStatusA := &v1.PodExtendedResourceClaimStatus{
		RequestMappings: []v1.ContainerExtendedResourceRequest{
			{RequestName: "request", ContainerName: "c", ResourceName: "example.com/gpu"},
		},
		ResourceClaimName: "claim",
	}
	oldPodStatus.ResourceClaimStatuses = []v1.PodResourceClaimStatus{claimStatusA}
	oldPodStatus.ExtendedResourceClaimStatus = extendedClaimStatusA
	oldPodStatus.ExtraNodeAllocatableResources = []v1.ExtraNodeAllocatableResource{
		{
			ContainerName: "",
			Requests:      v1.ResourceList{v1.ResourceMemory: resource.MustParse("100Mi")},
			Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("100Mi")},
		},
		{
			ContainerName: "ctr0",
			Limits:        v1.ResourceList{v1.ResourceMemory: resource.MustParse("100Mi")},
		},
	}

	normalizeStatus(&pod, &oldPodStatus)
	normalizeStatus(&pod, &podStatus)
	if !isPodStatusByKubeletEqual(&oldPodStatus, &podStatus) {
		t.Fatalf("Differences in pod resource claim statuses not owned by kubelet should not affect normalized equality.")
	}
}

// TestIsPodStatusByKubeletEqualFutureProof tests that all fields in v1.PodStatus are
// explicitly categorized as either kubelet-owned or ignored.
func TestIsPodStatusByKubeletEqualFutureProof(t *testing.T) {
	// kubeletOwnedFields are fields in v1.PodStatus owned by the kubelet.
	// Changes to these fields should NOT be ignored by isPodStatusByKubeletEqual.
	kubeletOwnedFields := sets.NewString(
		"Phase",
		"Conditions", // Conditions are specially handled, but considered owned.
		"Message",
		"Reason",
		"NominatedNodeName", // kubelet sets this to empty when pod is scheduled
		"HostIP",
		"HostIPs",
		"PodIP",
		"PodIPs",
		"StartTime",
		"InitContainerStatuses",
		"ContainerStatuses",
		"QOSClass",
		"EphemeralContainerStatuses",
		"Resize",
		"AllocatedResources",
		"ObservedGeneration",
		"Resources",
		"VolumeStatuses",
	)

	// kubeletIgnoredFields are fields in v1.PodStatus not owned by the kubelet.
	// Changes to these fields SHOULD be ignored by isPodStatusByKubeletEqual.
	kubeletIgnoredFields := sets.NewString(
		"ResourceClaimStatuses",
		"ExtendedResourceClaimStatus",
		"ExtraNodeAllocatableResources",
	)

	// Get all fields in v1.PodStatus.
	status := v1.PodStatus{}
	allStructFields := sets.NewString()
	typ := reflect.TypeOf(status)
	for i := 0; i < typ.NumField(); i++ {
		allStructFields.Insert(typ.Field(i).Name)
	}

	// Check that all fields are explicitly categorized.
	knownFields := kubeletOwnedFields.Union(kubeletIgnoredFields)
	unknownFields := allStructFields.Difference(knownFields)
	if unknownFields.Len() > 0 {
		t.Fatalf("New fields found in v1.PodStatus: %v. Please add them to either "+
			"kubeletOwnedFields or kubeletIgnoredFields in TestIsPodStatusByKubeletEqualFutureProof "+
			"and update isPodStatusByKubeletEqual logic if necessary.", unknownFields.List())
	}

	// Verify that changes to fields that are not owned by kubelet are ignored.
	t.Run("ignored fields are ignored", func(t *testing.T) {
		pod := getTestPod()
		base := pod.Status.DeepCopy()

		// Test ResourceClaimStatuses
		claimName := "test-claim-resource"
		modified := base.DeepCopy()
		modified.ResourceClaimStatuses = []v1.PodResourceClaimStatus{{
			Name:              "test-claim",
			ResourceClaimName: &claimName,
		}}
		if !isPodStatusByKubeletEqual(base, modified) {
			t.Error("ResourceClaimStatuses: change should be ignored but was detected")
		}

		// Test ExtendedResourceClaimStatus
		modified = base.DeepCopy()
		modified.ExtendedResourceClaimStatus = &v1.PodExtendedResourceClaimStatus{
			ResourceClaimName: "test-extended-claim",
		}
		if !isPodStatusByKubeletEqual(base, modified) {
			t.Error("ExtendedResourceClaimStatus: change should be ignored but was detected")
		}

		// Test ExtraNodeAllocatableResources
		modified = base.DeepCopy()
		modified.ExtraNodeAllocatableResources = []v1.ExtraNodeAllocatableResource{
			{
				ContainerName: "ctr0",
			},
		}
		if !isPodStatusByKubeletEqual(base, modified) {
			t.Error("ExtraNodeAllocatableResources: change should be ignored but was detected")
		}
	})

	// Verify that changes to fields that are owned by kubelet are not ignored.
	t.Run("owned fields are not ignored", func(t *testing.T) {
		pod := getTestPod()
		base := pod.Status.DeepCopy()

		// Test Phase
		modified := base.DeepCopy()
		modified.Phase = v1.PodSucceeded
		if isPodStatusByKubeletEqual(base, modified) {
			t.Error("Phase: change should be detected but was ignored")
		}

		// Test Conditions
		modified = base.DeepCopy()
		modified.Conditions = append(modified.Conditions, v1.PodCondition{
			Type:   v1.PodReady,
			Status: v1.ConditionTrue,
		})
		if isPodStatusByKubeletEqual(base, modified) {
			t.Error("Conditions: change should be detected but was ignored")
		}

		// Test a condition's ObservedGeneration, e.g. of PodResizeInProgress for a new resize.
		base.Conditions = append(base.Conditions, v1.PodCondition{
			Type:               v1.PodResizeInProgress,
			Status:             v1.ConditionTrue,
			ObservedGeneration: 1,
		})
		modified = base.DeepCopy()
		modified.Conditions[len(modified.Conditions)-1].ObservedGeneration = 2
		if isPodStatusByKubeletEqual(base, modified) {
			t.Error("Conditions: a change of observedGeneration should be detected but was ignored")
		}

		// Test Message
		modified = base.DeepCopy()
		modified.Message = "test message"
		if isPodStatusByKubeletEqual(base, modified) {
			t.Error("Message: change should be detected but was ignored")
		}

		// Test Reason
		modified = base.DeepCopy()
		modified.Reason = "TestReason"
		if isPodStatusByKubeletEqual(base, modified) {
			t.Error("Reason: change should be detected but was ignored")
		}

		// Test NominatedNodeName
		modified = base.DeepCopy()
		modified.NominatedNodeName = "test-node"
		if isPodStatusByKubeletEqual(base, modified) {
			t.Error("NominatedNodeName: change should be detected but was ignored")
		}

		// Test HostIP
		modified = base.DeepCopy()
		modified.HostIP = "192.168.1.1"
		if isPodStatusByKubeletEqual(base, modified) {
			t.Error("HostIP: change should be detected but was ignored")
		}

		// Test HostIPs — type is []v1.HostIP, not []v1.PodIP
		modified = base.DeepCopy()
		modified.HostIPs = []v1.HostIP{{IP: "192.168.1.1"}}
		if isPodStatusByKubeletEqual(base, modified) {
			t.Error("HostIPs: change should be detected but was ignored")
		}

		// Test PodIP
		modified = base.DeepCopy()
		modified.PodIP = "1.2.3.4"
		if isPodStatusByKubeletEqual(base, modified) {
			t.Error("PodIP: change should be detected but was ignored")
		}

		// Test PodIPs
		modified = base.DeepCopy()
		modified.PodIPs = []v1.PodIP{{IP: "1.2.3.5"}}
		if isPodStatusByKubeletEqual(base, modified) {
			t.Error("PodIPs: change should be detected but was ignored")
		}

		// Test StartTime
		modified = base.DeepCopy()
		modified.StartTime = ptr.To(metav1.Now())
		if isPodStatusByKubeletEqual(base, modified) {
			t.Error("StartTime: change should be detected but was ignored")
		}

		// Test InitContainerStatuses
		modified = base.DeepCopy()
		modified.InitContainerStatuses = []v1.ContainerStatus{
			{
				Name:  "init-container",
				State: v1.ContainerState{Running: &v1.ContainerStateRunning{}},
			},
		}
		if isPodStatusByKubeletEqual(base, modified) {
			t.Error("InitContainerStatuses: change should be detected but was ignored")
		}

		// Test ContainerStatuses
		modified = base.DeepCopy()
		modified.ContainerStatuses = []v1.ContainerStatus{
			{
				Name:  "container",
				State: v1.ContainerState{Running: &v1.ContainerStateRunning{}},
			},
		}
		if isPodStatusByKubeletEqual(base, modified) {
			t.Error("ContainerStatuses: change should be detected but was ignored")
		}

		// Test QOSClass
		modified = base.DeepCopy()
		modified.QOSClass = v1.PodQOSGuaranteed
		if isPodStatusByKubeletEqual(base, modified) {
			t.Error("QOSClass: change should be detected but was ignored")
		}

		// Test EphemeralContainerStatuses
		modified = base.DeepCopy()
		modified.EphemeralContainerStatuses = []v1.ContainerStatus{
			{
				Name:  "ephemeral-container",
				State: v1.ContainerState{Running: &v1.ContainerStateRunning{}},
			},
		}
		if isPodStatusByKubeletEqual(base, modified) {
			t.Error("EphemeralContainerStatuses: change should be detected but was ignored")
		}

		// Test Resize — PodResizeStatus is a non-pointer string alias
		modified = base.DeepCopy()
		modified.Resize = v1.PodResizeStatus("InProgress")
		if isPodStatusByKubeletEqual(base, modified) {
			t.Error("Resize: change should be detected but was ignored")
		}

		// Test AllocatedResources
		modified = base.DeepCopy()
		modified.AllocatedResources = map[v1.ResourceName]resource.Quantity{
			v1.ResourceCPU: resource.MustParse("100m"),
		}
		if isPodStatusByKubeletEqual(base, modified) {
			t.Error("AllocatedResources: change should be detected but was ignored")
		}

		// Test ObservedGeneration
		modified = base.DeepCopy()
		modified.ObservedGeneration = 1
		if isPodStatusByKubeletEqual(base, modified) {
			t.Error("ObservedGeneration: change should be detected but was ignored")
		}

		// Test Resources
		modified = base.DeepCopy()
		modified.Resources = &v1.ResourceRequirements{
			Requests: v1.ResourceList{
				v1.ResourceCPU: resource.MustParse("100m"),
			},
		}
		if isPodStatusByKubeletEqual(base, modified) {
			t.Error("Resources: change should be detected but was ignored")
		}
	})
}

func TestStatusNormalizationEnforcesMaxBytes(t *testing.T) {
	pod := v1.Pod{
		Spec: v1.PodSpec{},
	}
	containerStatus := []v1.ContainerStatus{}
	for i := 0; i < 48; i++ {
		s := v1.ContainerStatus{
			Name: fmt.Sprintf("container%d", i),
			LastTerminationState: v1.ContainerState{
				Terminated: &v1.ContainerStateTerminated{
					Message: strings.Repeat("abcdefgh", 24+i%3),
				},
			},
		}
		containerStatus = append(containerStatus, s)
	}
	podStatus := v1.PodStatus{
		InitContainerStatuses:      containerStatus[:16],
		ContainerStatuses:          containerStatus[16:32],
		EphemeralContainerStatuses: containerStatus[32:],
	}
	result := normalizeStatus(&pod, &podStatus)
	count := 0
	for _, s := range result.InitContainerStatuses {
		l := len(s.LastTerminationState.Terminated.Message)
		if l < 192 || l > 256 {
			t.Errorf("container message had length %d", l)
		}
		count += l
	}
	if count > kubecontainer.MaxPodTerminationMessageLogLength {
		t.Errorf("message length not truncated")
	}
}

func TestStatusNormalizationBudgetsRemovedContainers(t *testing.T) {
	message := strings.Repeat("x", kubecontainer.MaxPodTerminationMessageLogLength)
	terminated := func(name string) v1.ContainerStatus {
		return v1.ContainerStatus{
			Name:  name,
			State: v1.ContainerState{Terminated: &v1.ContainerStateTerminated{Message: message}},
		}
	}
	for _, tc := range []struct {
		name          string
		enabled       bool
		expectedBytes int
	}{
		{name: "gate enabled", enabled: true, expectedBytes: kubecontainer.MaxPodTerminationMessageLogLength / 3},
		{name: "gate disabled", enabled: false, expectedBytes: kubecontainer.MaxPodTerminationMessageLogLength},
	} {
		t.Run(tc.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DynamicContainers, tc.enabled)
			pod := &v1.Pod{Spec: v1.PodSpec{Containers: []v1.Container{{Name: "a"}}}}
			status := &v1.PodStatus{ContainerStatuses: []v1.ContainerStatus{
				terminated("a"), terminated("removed-1"), terminated("removed-2"),
			}}
			normalizeStatus(pod, status)
			for _, s := range status.ContainerStatuses {
				assert.Len(t, s.State.Terminated.Message, tc.expectedBytes, s.Name)
			}
		})
	}
}

func TestStatusNormalizeTimeStamp(t *testing.T) {
	pod := v1.Pod{
		Spec: v1.PodSpec{},
	}

	now := metav1.Now()
	podStatus := v1.PodStatus{
		ContainerStatuses: []v1.ContainerStatus{
			{State: v1.ContainerState{Running: &v1.ContainerStateRunning{StartedAt: now}}},
			{State: v1.ContainerState{Terminated: &v1.ContainerStateTerminated{StartedAt: now, FinishedAt: now}}},
		},
		InitContainerStatuses: []v1.ContainerStatus{
			{State: v1.ContainerState{Running: &v1.ContainerStateRunning{StartedAt: now}}},
			{State: v1.ContainerState{Terminated: &v1.ContainerStateTerminated{StartedAt: now, FinishedAt: now}}},
		},
		EphemeralContainerStatuses: []v1.ContainerStatus{
			{State: v1.ContainerState{Running: &v1.ContainerStateRunning{StartedAt: now}}},
			{State: v1.ContainerState{Terminated: &v1.ContainerStateTerminated{StartedAt: now, FinishedAt: now}}},
		},
	}

	expectedTime := now.DeepCopy().Rfc3339Copy()
	expectedPodStatus := v1.PodStatus{
		ContainerStatuses: []v1.ContainerStatus{
			{State: v1.ContainerState{Running: &v1.ContainerStateRunning{StartedAt: expectedTime}}},
			{State: v1.ContainerState{Terminated: &v1.ContainerStateTerminated{StartedAt: expectedTime, FinishedAt: expectedTime}}},
		},
		InitContainerStatuses: []v1.ContainerStatus{
			{State: v1.ContainerState{Running: &v1.ContainerStateRunning{StartedAt: expectedTime}}},
			{State: v1.ContainerState{Terminated: &v1.ContainerStateTerminated{StartedAt: expectedTime, FinishedAt: expectedTime}}},
		},
		EphemeralContainerStatuses: []v1.ContainerStatus{
			{State: v1.ContainerState{Running: &v1.ContainerStateRunning{StartedAt: expectedTime}}},
			{State: v1.ContainerState{Terminated: &v1.ContainerStateTerminated{StartedAt: expectedTime, FinishedAt: expectedTime}}},
		},
	}

	normalizedStatus := normalizeStatus(&pod, &podStatus)
	if !isPodStatusByKubeletEqual(&expectedPodStatus, normalizedStatus) {
		t.Fatalf("The timestamp is not correctly converted to RFC3339 format.")
	}
}

func TestStaticPod(t *testing.T) {
	logger, ctx := ktesting.NewTestContext(t)
	staticPod := getTestPod()
	staticPod.Annotations = map[string]string{kubetypes.ConfigSourceAnnotationKey: "file"}
	mirrorPod := getTestPod()
	mirrorPod.UID = "mirror-12345678"
	mirrorPod.Annotations = map[string]string{
		kubetypes.ConfigSourceAnnotationKey: "api",
		kubetypes.ConfigMirrorAnnotationKey: "mirror",
	}
	client := fake.NewSimpleClientset(mirrorPod)
	m := newTestManager(client)

	t.Logf("Create the static pod")
	m.podManager.(mutablePodManager).AddPod(staticPod)
	assert.True(t, kubetypes.IsStaticPod(staticPod), "SetUp error: staticPod")

	status := getRandomPodStatus()
	now := metav1.Now()
	status.StartTime = &now
	m.SetPodStatus(logger, staticPod, status)

	t.Logf("Should be able to get the static pod status from status manager")
	retrievedStatus := expectPodStatus(t, m, staticPod)
	normalizeStatus(staticPod, &status)
	assert.True(t, isPodStatusByKubeletEqual(&status, &retrievedStatus), "Expected: %+v, Got: %+v", status, retrievedStatus)

	t.Logf("Should not sync pod in syncBatch because there is no corresponding mirror pod for the static pod.")
	m.syncBatch(ctx, true)
	assert.Empty(t, m.kubeClient.(*fake.Clientset).Actions(), "Expected no updates after syncBatch")

	t.Logf("Create the mirror pod")
	m.podManager.(mutablePodManager).AddPod(mirrorPod)
	assert.True(t, kubetypes.IsMirrorPod(mirrorPod), "SetUp error: mirrorPod")
	assert.Equal(t, m.podManager.TranslatePodUID(mirrorPod.UID), kubetypes.ResolvedPodUID(staticPod.UID))

	t.Logf("Should be able to get the mirror pod status from status manager")
	retrievedStatus, _ = m.GetPodStatus(mirrorPod.UID)
	assert.True(t, isPodStatusByKubeletEqual(&status, &retrievedStatus), "Expected: %+v, Got: %+v", status, retrievedStatus)

	t.Logf("Should sync pod because the corresponding mirror pod is created")
	assert.Equal(t, 1, m.syncBatch(ctx, true))
	verifyActions(t, m, []core.Action{getAction(), patchAction()})

	t.Logf("syncBatch should not sync any pods because nothing is changed.")
	m.testSyncBatch(ctx)
	verifyActions(t, m, []core.Action{})

	t.Logf("Change mirror pod identity.")
	m.podManager.(mutablePodManager).RemovePod(mirrorPod)
	mirrorPod.UID = "new-mirror-pod"
	mirrorPod.Status = v1.PodStatus{}
	m.podManager.(mutablePodManager).AddPod(mirrorPod)

	t.Logf("Should not update to mirror pod, because UID has changed.")
	assert.Equal(t, 1, m.syncBatch(ctx, true))
	verifyActions(t, m, []core.Action{getAction()})
}

func TestTerminatePod(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	syncer := newTestManager(&fake.Clientset{})
	testPod := getTestPod()
	testPod.Spec.InitContainers = []v1.Container{
		{Name: "init-test-1"},
		{Name: "init-test-2"},
		{Name: "init-test-3"},
	}
	testPod.Spec.Containers = []v1.Container{
		{Name: "test-1"},
		{Name: "test-2"},
		{Name: "test-3"},
	}
	logger.Info("update the pod's status to Failed.  TerminatePod should preserve this status update.")
	firstStatus := getRandomPodStatus()
	firstStatus.Phase = v1.PodFailed
	firstStatus.InitContainerStatuses = []v1.ContainerStatus{
		{Name: "init-test-1"},
		{Name: "init-test-2", State: v1.ContainerState{Terminated: &v1.ContainerStateTerminated{Reason: "InitTest", ExitCode: 0}}},
		{Name: "init-test-3", State: v1.ContainerState{Terminated: &v1.ContainerStateTerminated{Reason: "InitTest", ExitCode: 3}}},
		// TODO: If the last init container had failed, the pod would not have been
		// able to start any containers. Maybe, we have to separate this test case
		// into two cases, one for init containers and one for containers.
	}
	firstStatus.ContainerStatuses = []v1.ContainerStatus{
		{Name: "test-1"},
		{Name: "test-2", State: v1.ContainerState{Terminated: &v1.ContainerStateTerminated{Reason: "Test", ExitCode: 2}}},
		{Name: "test-3", State: v1.ContainerState{Terminated: &v1.ContainerStateTerminated{Reason: "Test", ExitCode: 0}}},
	}
	syncer.SetPodStatus(logger, testPod, firstStatus)

	logger.Info("set the testPod to a pod with Phase running, to simulate a stale pod")
	testPod.Status = getRandomPodStatus()
	testPod.Status.Phase = v1.PodRunning
	testPod.Status.InitContainerStatuses = []v1.ContainerStatus{
		{Name: "test-1"},
		{Name: "init-test-2", State: v1.ContainerState{Terminated: &v1.ContainerStateTerminated{Reason: "InitTest", ExitCode: 0}}},
		{Name: "init-test-3", State: v1.ContainerState{Terminated: &v1.ContainerStateTerminated{Reason: "InitTest", ExitCode: 0}}},
	}
	testPod.Status.ContainerStatuses = []v1.ContainerStatus{
		{Name: "test-1", State: v1.ContainerState{Running: &v1.ContainerStateRunning{}}},
		{Name: "test-2", State: v1.ContainerState{Running: &v1.ContainerStateRunning{}}},
		{Name: "test-3", State: v1.ContainerState{Running: &v1.ContainerStateRunning{}}},
	}

	syncer.TerminatePod(logger, testPod)

	logger.Info("we expect the container statuses to have changed to terminated")
	newStatus := expectPodStatus(t, syncer, testPod)
	for i := range newStatus.ContainerStatuses {
		assert.NotNil(t, newStatus.ContainerStatuses[i].State.Terminated, "expected containers to be terminated")
	}
	for i := range newStatus.InitContainerStatuses {
		assert.NotNil(t, newStatus.InitContainerStatuses[i].State.Terminated, "expected init containers to be terminated")
	}

	expectUnknownState := v1.ContainerState{Terminated: &v1.ContainerStateTerminated{Reason: kubecontainer.ContainerReasonStatusUnknown, Message: "The container could not be located when the pod was terminated", ExitCode: 137}}
	if !reflect.DeepEqual(newStatus.InitContainerStatuses[0].State, expectUnknownState) {
		logger.Error(nil, "terminated container state not defaulted", "diff", cmp.Diff(newStatus.InitContainerStatuses[0].State, expectUnknownState))
	}
	if !reflect.DeepEqual(newStatus.InitContainerStatuses[1].State, firstStatus.InitContainerStatuses[1].State) {
		logger.Error(nil, "existing terminated container state not preserved", "containerStatuses", newStatus.ContainerStatuses)
	}
	if !reflect.DeepEqual(newStatus.InitContainerStatuses[2].State, firstStatus.InitContainerStatuses[2].State) {
		logger.Error(nil, "existing terminated container state not preserved", "containerStatuses", newStatus.ContainerStatuses)
	}
	if !reflect.DeepEqual(newStatus.ContainerStatuses[0].State, expectUnknownState) {
		logger.Error(nil, "terminated container state not defaulted", "diff", cmp.Diff(newStatus.ContainerStatuses[0].State, expectUnknownState))
	}
	if !reflect.DeepEqual(newStatus.ContainerStatuses[1].State, firstStatus.ContainerStatuses[1].State) {
		logger.Error(nil, "existing terminated container state not preserved", "containerStatuses", newStatus.ContainerStatuses)
	}
	if !reflect.DeepEqual(newStatus.ContainerStatuses[2].State, firstStatus.ContainerStatuses[2].State) {
		logger.Error(nil, "existing terminated container state not preserved", "containerStatuses", newStatus.ContainerStatuses)
	}

	logger.Info("we expect the previous status update to be preserved.")
	assert.Equal(t, newStatus.Phase, firstStatus.Phase)
	assert.Equal(t, newStatus.Message, firstStatus.Message)
}

func TestTerminatePodWaiting(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	syncer := newTestManager(&fake.Clientset{})
	testPod := getTestPod()
	testPod.Spec.InitContainers = []v1.Container{
		{Name: "init-test-1"},
		{Name: "init-test-2"},
		{Name: "init-test-3"},
	}
	testPod.Spec.Containers = []v1.Container{
		{Name: "test-1"},
		{Name: "test-2"},
		{Name: "test-3"},
	}
	logger.Info("update the pod's status to Failed.  TerminatePod should preserve this status update.")
	firstStatus := getRandomPodStatus()
	firstStatus.Phase = v1.PodFailed
	firstStatus.InitContainerStatuses = []v1.ContainerStatus{
		{Name: "init-test-1"},
		{Name: "init-test-2", State: v1.ContainerState{Terminated: &v1.ContainerStateTerminated{Reason: "InitTest", ExitCode: 0}}},
		{Name: "init-test-3", State: v1.ContainerState{Waiting: &v1.ContainerStateWaiting{Reason: "InitTest"}}},
		// TODO: If the last init container had been in a waiting state, it would
		// not have been able to start any containers. Maybe, we have to separate
		// this test case into two cases, one for init containers and one for
		// containers.
	}
	firstStatus.ContainerStatuses = []v1.ContainerStatus{
		{Name: "test-1"},
		{Name: "test-2", State: v1.ContainerState{Terminated: &v1.ContainerStateTerminated{Reason: "Test", ExitCode: 2}}},
		{Name: "test-3", State: v1.ContainerState{Waiting: &v1.ContainerStateWaiting{Reason: "Test"}}},
	}
	syncer.SetPodStatus(logger, testPod, firstStatus)

	logger.Info("set the testPod to a pod with Phase running, to simulate a stale pod")
	testPod.Status = getRandomPodStatus()
	testPod.Status.Phase = v1.PodRunning
	testPod.Status.InitContainerStatuses = []v1.ContainerStatus{
		{Name: "test-1"},
		{Name: "init-test-2", State: v1.ContainerState{Terminated: &v1.ContainerStateTerminated{Reason: "InitTest", ExitCode: 0}}},
		{Name: "init-test-3", State: v1.ContainerState{Terminated: &v1.ContainerStateTerminated{Reason: "InitTest", ExitCode: 0}}},
	}
	testPod.Status.ContainerStatuses = []v1.ContainerStatus{
		{Name: "test-1", State: v1.ContainerState{Running: &v1.ContainerStateRunning{}}},
		{Name: "test-2", State: v1.ContainerState{Running: &v1.ContainerStateRunning{}}},
		{Name: "test-3", State: v1.ContainerState{Running: &v1.ContainerStateRunning{}}},
	}

	syncer.TerminatePod(logger, testPod)

	logger.Info("we expect the container statuses to have changed to terminated")
	newStatus := expectPodStatus(t, syncer, testPod)
	for _, container := range newStatus.ContainerStatuses {
		assert.NotNil(t, container.State.Terminated, "expected containers to be terminated")
	}
	for _, container := range newStatus.InitContainerStatuses[:2] {
		assert.NotNil(t, container.State.Terminated, "expected init containers to be terminated")
	}
	for _, container := range newStatus.InitContainerStatuses[2:] {
		assert.NotNil(t, container.State.Waiting, "expected init containers to be waiting")
	}

	expectUnknownState := v1.ContainerState{Terminated: &v1.ContainerStateTerminated{Reason: kubecontainer.ContainerReasonStatusUnknown, Message: "The container could not be located when the pod was terminated", ExitCode: 137}}
	if !reflect.DeepEqual(newStatus.InitContainerStatuses[0].State, expectUnknownState) {
		logger.Error(nil, "terminated container state not defaulted", "diff", cmp.Diff(newStatus.InitContainerStatuses[0].State, expectUnknownState))
	}
	if !reflect.DeepEqual(newStatus.InitContainerStatuses[1].State, firstStatus.InitContainerStatuses[1].State) {
		logger.Error(nil, "existing terminated container state not preserved", "containerStatuses", newStatus.ContainerStatuses)
	}
	if !reflect.DeepEqual(newStatus.InitContainerStatuses[2].State, firstStatus.InitContainerStatuses[2].State) {
		logger.Error(nil, "waiting container state not defaulted", "diff", cmp.Diff(newStatus.InitContainerStatuses[2].State, firstStatus.InitContainerStatuses[2].State))
	}
	if !reflect.DeepEqual(newStatus.ContainerStatuses[0].State, expectUnknownState) {
		logger.Error(nil, "terminated container state not defaulted", "diff", cmp.Diff(newStatus.ContainerStatuses[0].State, expectUnknownState))
	}
	if !reflect.DeepEqual(newStatus.ContainerStatuses[1].State, firstStatus.ContainerStatuses[1].State) {
		logger.Error(nil, "existing terminated container state not preserved", "containerStatuses", newStatus.ContainerStatuses)
	}
	if !reflect.DeepEqual(newStatus.ContainerStatuses[2].State, expectUnknownState) {
		logger.Error(nil, "waiting container state not defaulted", "diff", cmp.Diff(newStatus.ContainerStatuses[2].State, expectUnknownState))
	}

	logger.Info("we expect the previous status update to be preserved.")
	assert.Equal(t, newStatus.Phase, firstStatus.Phase)
	assert.Equal(t, newStatus.Message, firstStatus.Message)
}

func TestTerminatePod_DefaultUnknownStatus(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	newPod := func(initContainers, containers int, fns ...func(*v1.Pod)) *v1.Pod {
		pod := getTestPod()
		for i := 0; i < initContainers; i++ {
			pod.Spec.InitContainers = append(pod.Spec.InitContainers, v1.Container{
				Name: fmt.Sprintf("init-%d", i),
			})
		}
		for i := 0; i < containers; i++ {
			pod.Spec.Containers = append(pod.Spec.Containers, v1.Container{
				Name: fmt.Sprintf("%d", i),
			})
		}
		pod.Status.StartTime = &metav1.Time{Time: time.Unix(1, 0).UTC()}
		for _, fn := range fns {
			fn(pod)
		}
		return pod
	}
	expectTerminatedUnknown := func(t *testing.T, state v1.ContainerState) {
		t.Helper()
		if state.Terminated == nil || state.Running != nil || state.Waiting != nil {
			logger.Error(nil, "unexpected state", "state", state)
			klog.FlushAndExit(klog.ExitFlushTimeout, 1)
		}
		if state.Terminated.ExitCode != 137 || state.Terminated.Reason != kubecontainer.ContainerReasonStatusUnknown || len(state.Terminated.Message) == 0 {
			logger.Error(nil, "unexpected terminated state", "terminatedState", state.Terminated)
			klog.FlushAndExit(klog.ExitFlushTimeout, 1)
		}
	}
	expectTerminated := func(t *testing.T, state v1.ContainerState, exitCode int32) {
		t.Helper()
		if state.Terminated == nil || state.Running != nil || state.Waiting != nil {
			logger.Error(nil, "unexpected state", "state", state)
			klog.FlushAndExit(klog.ExitFlushTimeout, 1)
		}
		if state.Terminated.ExitCode != exitCode {
			logger.Error(nil, "unexpected terminated state", "terminatedState", state.Terminated)
			klog.FlushAndExit(klog.ExitFlushTimeout, 1)
		}
	}
	expectWaiting := func(t *testing.T, state v1.ContainerState) {
		t.Helper()
		if state.Terminated != nil || state.Running != nil || state.Waiting == nil {
			logger.Error(nil, "unexpected state", "state", state)
			klog.FlushAndExit(klog.ExitFlushTimeout, 1)
		}
	}

	testCases := []struct {
		name     string
		pod      *v1.Pod
		updateFn func(*v1.Pod)
		expectFn func(t *testing.T, status v1.PodStatus)
	}{
		{pod: newPod(0, 1, func(pod *v1.Pod) { pod.Status.Phase = v1.PodFailed })},
		{
			pod: newPod(0, 1, func(pod *v1.Pod) {
				pod.Status.Phase = v1.PodRunning
			}),
			expectFn: func(t *testing.T, status v1.PodStatus) {
				status.Phase = v1.PodFailed
			},
		},
		{
			pod: newPod(0, 1, func(pod *v1.Pod) {
				pod.Status.Phase = v1.PodRunning
				pod.Status.ContainerStatuses = []v1.ContainerStatus{
					{Name: "0", State: v1.ContainerState{Terminated: &v1.ContainerStateTerminated{Reason: "Test", ExitCode: 2}}},
				}
			}),
			expectFn: func(t *testing.T, status v1.PodStatus) {
				status.Phase = v1.PodFailed
			},
		},
		{
			name: "last termination state set",
			pod: newPod(0, 1, func(pod *v1.Pod) {
				pod.Spec.RestartPolicy = v1.RestartPolicyNever
				pod.Status.Phase = v1.PodRunning
				pod.Status.ContainerStatuses = []v1.ContainerStatus{
					{
						Name:                 "0",
						LastTerminationState: v1.ContainerState{Terminated: &v1.ContainerStateTerminated{Reason: "Test", ExitCode: 2}},
						State:                v1.ContainerState{Waiting: &v1.ContainerStateWaiting{}},
					},
				}
			}),
			expectFn: func(t *testing.T, status v1.PodStatus) {
				container := status.ContainerStatuses[0]
				if container.LastTerminationState.Terminated.ExitCode != 2 {
					logger.Error(nil, "unexpected last state", "lastTerminationState", container.LastTerminationState)
					klog.FlushAndExit(klog.ExitFlushTimeout, 1)
				}
				expectTerminatedUnknown(t, container.State)
			},
		},
		{
			name: "no previous state",
			pod: newPod(0, 1, func(pod *v1.Pod) {
				pod.Spec.RestartPolicy = v1.RestartPolicyNever
				pod.Status.Phase = v1.PodRunning
				pod.Status.ContainerStatuses = []v1.ContainerStatus{
					{Name: "0", State: v1.ContainerState{Waiting: &v1.ContainerStateWaiting{}}},
				}
			}),
			expectFn: func(t *testing.T, status v1.PodStatus) {
				expectTerminatedUnknown(t, status.ContainerStatuses[0].State)
			},
		},
		{
			name: "uninitialized pod defaults the first init container",
			pod: newPod(1, 1, func(pod *v1.Pod) {
				pod.Spec.RestartPolicy = v1.RestartPolicyNever
				pod.Status.Phase = v1.PodPending
				pod.Status.InitContainerStatuses = []v1.ContainerStatus{
					{Name: "init-0", State: v1.ContainerState{Waiting: &v1.ContainerStateWaiting{}}},
				}
				pod.Status.ContainerStatuses = []v1.ContainerStatus{
					{Name: "0", State: v1.ContainerState{Waiting: &v1.ContainerStateWaiting{}}},
				}
			}),
			expectFn: func(t *testing.T, status v1.PodStatus) {
				expectTerminatedUnknown(t, status.InitContainerStatuses[0].State)
				expectWaiting(t, status.ContainerStatuses[0].State)
			},
		},
		{
			name: "uninitialized pod defaults only the first init container",
			pod: newPod(2, 1, func(pod *v1.Pod) {
				pod.Spec.RestartPolicy = v1.RestartPolicyNever
				pod.Status.Phase = v1.PodPending
				pod.Status.InitContainerStatuses = []v1.ContainerStatus{
					{Name: "init-0", State: v1.ContainerState{Waiting: &v1.ContainerStateWaiting{}}},
					{Name: "init-1", State: v1.ContainerState{Waiting: &v1.ContainerStateWaiting{}}},
				}
				pod.Status.ContainerStatuses = []v1.ContainerStatus{
					{Name: "0", State: v1.ContainerState{Waiting: &v1.ContainerStateWaiting{}}},
				}
			}),
			expectFn: func(t *testing.T, status v1.PodStatus) {
				expectTerminatedUnknown(t, status.InitContainerStatuses[0].State)
				expectWaiting(t, status.InitContainerStatuses[1].State)
				expectWaiting(t, status.ContainerStatuses[0].State)
			},
		},
		{
			name: "uninitialized pod defaults gaps",
			pod: newPod(4, 1, func(pod *v1.Pod) {
				pod.Spec.RestartPolicy = v1.RestartPolicyNever
				pod.Status.Phase = v1.PodPending
				pod.Status.InitContainerStatuses = []v1.ContainerStatus{
					{Name: "init-0", State: v1.ContainerState{Waiting: &v1.ContainerStateWaiting{}}},
					{Name: "init-1", State: v1.ContainerState{Waiting: &v1.ContainerStateWaiting{}}},
					{Name: "init-2", State: v1.ContainerState{Terminated: &v1.ContainerStateTerminated{ExitCode: 1}}},
					{Name: "init-3", State: v1.ContainerState{Waiting: &v1.ContainerStateWaiting{}}},
				}
				pod.Status.ContainerStatuses = []v1.ContainerStatus{
					{Name: "0", State: v1.ContainerState{Waiting: &v1.ContainerStateWaiting{}}},
				}
			}),
			expectFn: func(t *testing.T, status v1.PodStatus) {
				expectTerminatedUnknown(t, status.InitContainerStatuses[0].State)
				expectTerminatedUnknown(t, status.InitContainerStatuses[1].State)
				expectTerminated(t, status.InitContainerStatuses[2].State, 1)
				expectWaiting(t, status.InitContainerStatuses[3].State)
				expectWaiting(t, status.ContainerStatuses[0].State)
			},
		},
		{
			name: "failed last container is uninitialized",
			pod: newPod(3, 1, func(pod *v1.Pod) {
				pod.Spec.RestartPolicy = v1.RestartPolicyNever
				pod.Status.Phase = v1.PodPending
				pod.Status.InitContainerStatuses = []v1.ContainerStatus{
					{Name: "init-0", State: v1.ContainerState{Waiting: &v1.ContainerStateWaiting{}}},
					{Name: "init-1", State: v1.ContainerState{Waiting: &v1.ContainerStateWaiting{}}},
					{Name: "init-2", State: v1.ContainerState{Terminated: &v1.ContainerStateTerminated{ExitCode: 1}}},
				}
				pod.Status.ContainerStatuses = []v1.ContainerStatus{
					{Name: "0", State: v1.ContainerState{Waiting: &v1.ContainerStateWaiting{}}},
				}
			}),
			expectFn: func(t *testing.T, status v1.PodStatus) {
				expectTerminatedUnknown(t, status.InitContainerStatuses[0].State)
				expectTerminatedUnknown(t, status.InitContainerStatuses[1].State)
				expectTerminated(t, status.InitContainerStatuses[2].State, 1)
				expectWaiting(t, status.ContainerStatuses[0].State)
			},
		},
		{
			name: "successful last container is initialized",
			pod: newPod(3, 1, func(pod *v1.Pod) {
				pod.Spec.RestartPolicy = v1.RestartPolicyNever
				pod.Status.Phase = v1.PodRunning
				pod.Status.InitContainerStatuses = []v1.ContainerStatus{
					{Name: "init-0", State: v1.ContainerState{Waiting: &v1.ContainerStateWaiting{}}},
					{Name: "init-1", State: v1.ContainerState{Waiting: &v1.ContainerStateWaiting{}}},
					{Name: "init-2", State: v1.ContainerState{Terminated: &v1.ContainerStateTerminated{ExitCode: 0}}},
				}
				pod.Status.ContainerStatuses = []v1.ContainerStatus{
					{Name: "0", State: v1.ContainerState{Waiting: &v1.ContainerStateWaiting{}}},
				}
			}),
			expectFn: func(t *testing.T, status v1.PodStatus) {
				expectTerminatedUnknown(t, status.InitContainerStatuses[0].State)
				expectTerminatedUnknown(t, status.InitContainerStatuses[1].State)
				expectTerminated(t, status.InitContainerStatuses[2].State, 0)
				expectTerminatedUnknown(t, status.ContainerStatuses[0].State)
			},
		},
		{
			name: "successful last previous container is initialized, and container state is overwritten",
			pod: newPod(3, 1, func(pod *v1.Pod) {
				pod.Spec.RestartPolicy = v1.RestartPolicyNever
				pod.Status.Phase = v1.PodRunning
				pod.Status.InitContainerStatuses = []v1.ContainerStatus{
					{Name: "init-0", State: v1.ContainerState{Waiting: &v1.ContainerStateWaiting{}}},
					{Name: "init-1", State: v1.ContainerState{Waiting: &v1.ContainerStateWaiting{}}},
					{
						Name:                 "init-2",
						LastTerminationState: v1.ContainerState{Terminated: &v1.ContainerStateTerminated{ExitCode: 0}},
						State:                v1.ContainerState{Waiting: &v1.ContainerStateWaiting{}},
					},
				}
				pod.Status.ContainerStatuses = []v1.ContainerStatus{
					{Name: "0", State: v1.ContainerState{Waiting: &v1.ContainerStateWaiting{}}},
				}
			}),
			expectFn: func(t *testing.T, status v1.PodStatus) {
				expectTerminatedUnknown(t, status.InitContainerStatuses[0].State)
				expectTerminatedUnknown(t, status.InitContainerStatuses[1].State)
				expectTerminatedUnknown(t, status.InitContainerStatuses[2].State)
				expectTerminatedUnknown(t, status.ContainerStatuses[0].State)
			},
		},
		{
			name: "running container proves initialization",
			pod: newPod(1, 1, func(pod *v1.Pod) {
				pod.Spec.RestartPolicy = v1.RestartPolicyNever
				pod.Status.Phase = v1.PodRunning
				pod.Status.InitContainerStatuses = []v1.ContainerStatus{
					{Name: "init-0", State: v1.ContainerState{Waiting: &v1.ContainerStateWaiting{}}},
				}
				pod.Status.ContainerStatuses = []v1.ContainerStatus{
					{Name: "0", State: v1.ContainerState{Running: &v1.ContainerStateRunning{}}},
				}
			}),
			expectFn: func(t *testing.T, status v1.PodStatus) {
				expectTerminatedUnknown(t, status.InitContainerStatuses[0].State)
				expectTerminatedUnknown(t, status.ContainerStatuses[0].State)
			},
		},
		{
			name: "evidence of terminated container proves initialization",
			pod: newPod(1, 1, func(pod *v1.Pod) {
				pod.Spec.RestartPolicy = v1.RestartPolicyNever
				pod.Status.Phase = v1.PodRunning
				pod.Status.InitContainerStatuses = []v1.ContainerStatus{
					{Name: "init-0", State: v1.ContainerState{Waiting: &v1.ContainerStateWaiting{}}},
				}
				pod.Status.ContainerStatuses = []v1.ContainerStatus{
					{Name: "0", State: v1.ContainerState{Terminated: &v1.ContainerStateTerminated{ExitCode: 0}}},
				}
			}),
			expectFn: func(t *testing.T, status v1.PodStatus) {
				expectTerminatedUnknown(t, status.InitContainerStatuses[0].State)
				expectTerminated(t, status.ContainerStatuses[0].State, 0)
			},
		},
		{
			name: "evidence of previously terminated container proves initialization",
			pod: newPod(1, 1, func(pod *v1.Pod) {
				pod.Spec.RestartPolicy = v1.RestartPolicyNever
				pod.Status.Phase = v1.PodRunning
				pod.Status.InitContainerStatuses = []v1.ContainerStatus{
					{Name: "init-0", State: v1.ContainerState{Waiting: &v1.ContainerStateWaiting{}}},
				}
				pod.Status.ContainerStatuses = []v1.ContainerStatus{
					{Name: "0", LastTerminationState: v1.ContainerState{Terminated: &v1.ContainerStateTerminated{ExitCode: 0}}},
				}
			}),
			expectFn: func(t *testing.T, status v1.PodStatus) {
				expectTerminatedUnknown(t, status.InitContainerStatuses[0].State)
				expectTerminatedUnknown(t, status.ContainerStatuses[0].State)
			},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			podManager := kubepod.NewBasicPodManager()
			podStartupLatencyTracker := util.NewPodStartupLatencyTracker()
			syncer := NewManager(&fake.Clientset{}, podManager, &statustest.FakePodDeletionSafetyProvider{}, podStartupLatencyTracker).(*manager)

			original := tc.pod.DeepCopy()
			syncer.SetPodStatus(logger, original, original.Status)

			copied := tc.pod.DeepCopy()
			if tc.updateFn != nil {
				tc.updateFn(copied)
			}
			expected := copied.DeepCopy()

			syncer.TerminatePod(logger, copied)
			status := expectPodStatus(t, syncer, tc.pod.DeepCopy())
			if tc.expectFn != nil {
				tc.expectFn(t, status)
				return
			}
			if !reflect.DeepEqual(expected.Status, status) {
				diff := cmp.Diff(expected.Status, status)
				if len(diff) == 0 {
					logger.Error(nil, "diff returned no results for failed DeepEqual", "expectedStatus", expected.Status, "actualStatus", status)
					klog.FlushAndExit(klog.ExitFlushTimeout, 1)
				}
				logger.Error(nil, "unexpected status", "diff", diff)
				klog.FlushAndExit(klog.ExitFlushTimeout, 1)
			}
		})
	}
}

func TestTerminatePod_EnsurePodPhaseIsTerminal(t *testing.T) {
	testCases := map[string]struct {
		status     v1.PodStatus
		wantStatus v1.PodStatus
	}{
		"Pending pod": {
			status: v1.PodStatus{
				Phase: v1.PodPending,
			},
			wantStatus: v1.PodStatus{
				Phase: v1.PodFailed,
			},
		},
		"Running pod": {
			status: v1.PodStatus{
				Phase: v1.PodRunning,
			},
			wantStatus: v1.PodStatus{
				Phase: v1.PodFailed,
			},
		},
		"Succeeded pod": {
			status: v1.PodStatus{
				Phase: v1.PodSucceeded,
			},
			wantStatus: v1.PodStatus{
				Phase: v1.PodSucceeded,
			},
		},
		"Failed pod": {
			status: v1.PodStatus{
				Phase: v1.PodFailed,
			},
			wantStatus: v1.PodStatus{
				Phase: v1.PodFailed,
			},
		},
		"Unknown pod": {
			status: v1.PodStatus{
				Phase: v1.PodUnknown,
			},
			wantStatus: v1.PodStatus{
				Phase: v1.PodFailed,
			},
		},
		"Unknown phase pod": {
			status: v1.PodStatus{
				Phase: v1.PodPhase("SomeUnknownPhase"),
			},
			wantStatus: v1.PodStatus{
				Phase: v1.PodFailed,
			},
		},
	}
	for name, tc := range testCases {
		t.Run(name, func(t *testing.T) {
			logger, _ := ktesting.NewTestContext(t)
			podManager := kubepod.NewBasicPodManager()
			podStartupLatencyTracker := util.NewPodStartupLatencyTracker()
			syncer := NewManager(&fake.Clientset{}, podManager, &statustest.FakePodDeletionSafetyProvider{}, podStartupLatencyTracker).(*manager)

			pod := getTestPod()
			pod.Status = tc.status
			syncer.TerminatePod(logger, pod)
			gotStatus := expectPodStatus(t, syncer, pod.DeepCopy())
			if diff := cmp.Diff(tc.wantStatus, gotStatus, cmpopts.IgnoreFields(v1.PodStatus{}, "StartTime")); diff != "" {
				logger.Error(nil, "unexpected status", "diff", diff)
				klog.FlushAndExit(klog.ExitFlushTimeout, 1)
			}
		})
	}
}

func TestSetContainerReadiness(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	cID1 := kubecontainer.ContainerID{Type: "test", ID: "1"}
	cID2 := kubecontainer.ContainerID{Type: "test", ID: "2"}
	containerStatuses := []v1.ContainerStatus{
		{
			Name:        "c1",
			ContainerID: cID1.String(),
			Ready:       false,
		}, {
			Name:        "c2",
			ContainerID: cID2.String(),
			Ready:       false,
		},
	}
	status := v1.PodStatus{
		ContainerStatuses: containerStatuses,
		Conditions: []v1.PodCondition{{
			Type:   v1.PodReady,
			Status: v1.ConditionFalse,
		}},
	}
	pod := getTestPod()
	pod.Spec.Containers = []v1.Container{{Name: "c1"}, {Name: "c2"}}

	// Verify expected readiness of containers & pod.
	verifyReadiness := func(step string, status *v1.PodStatus, c1Ready, c2Ready, podReady bool) {
		for _, c := range status.ContainerStatuses {
			switch c.ContainerID {
			case cID1.String():
				if c.Ready != c1Ready {
					t.Errorf("[%s] Expected readiness of c1 to be %v but was %v", step, c1Ready, c.Ready)
				}
			case cID2.String():
				if c.Ready != c2Ready {
					t.Errorf("[%s] Expected readiness of c2 to be %v but was %v", step, c2Ready, c.Ready)
				}
			default:
				t.Fatalf("[%s] Unexpected container: %+v", step, c)
			}
		}
		if status.Conditions[0].Type != v1.PodReady {
			t.Fatalf("[%s] Unexpected condition: %+v", step, status.Conditions[0])
		} else if ready := (status.Conditions[0].Status == v1.ConditionTrue); ready != podReady {
			t.Errorf("[%s] Expected readiness of pod to be %v but was %v", step, podReady, ready)
		}
	}

	m := newTestManager(&fake.Clientset{})
	// Add test pod because the container spec has been changed.
	m.podManager.(mutablePodManager).AddPod(pod)

	t.Log("Setting readiness before status should fail.")
	m.SetContainerReadiness(logger, pod.UID, cID1, true)
	verifyUpdates(t, m, 0)
	if status, ok := m.GetPodStatus(pod.UID); ok {
		t.Errorf("Unexpected PodStatus: %+v", status)
	}

	t.Log("Setting initial status.")
	m.SetPodStatus(logger, pod, status)
	verifyUpdates(t, m, 1)
	status = expectPodStatus(t, m, pod)
	verifyReadiness("initial", &status, false, false, false)

	t.Log("Setting unchanged readiness should do nothing.")
	m.SetContainerReadiness(logger, pod.UID, cID1, false)
	verifyUpdates(t, m, 0)
	status = expectPodStatus(t, m, pod)
	verifyReadiness("unchanged", &status, false, false, false)

	t.Log("Setting container readiness should generate update but not pod readiness.")
	m.SetContainerReadiness(logger, pod.UID, cID1, true)
	verifyUpdates(t, m, 1)
	status = expectPodStatus(t, m, pod)
	verifyReadiness("c1 ready", &status, true, false, false)

	t.Log("Setting both containers to ready should update pod readiness.")
	m.SetContainerReadiness(logger, pod.UID, cID2, true)
	verifyUpdates(t, m, 1)
	status = expectPodStatus(t, m, pod)
	verifyReadiness("all ready", &status, true, true, true)

	t.Log("Setting non-existent container readiness should fail.")
	m.SetContainerReadiness(logger, pod.UID, kubecontainer.ContainerID{Type: "test", ID: "foo"}, true)
	verifyUpdates(t, m, 0)
	status = expectPodStatus(t, m, pod)
	verifyReadiness("ignore non-existent", &status, true, true, true)
}

func TestSetPodVolumeHealth(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.CSIVolumeHealth, true)

	pod := getTestPod()
	pod.Spec.Volumes = []v1.Volume{{Name: "vol1"}, {Name: "vol2"}}
	m := newTestManager(&fake.Clientset{})
	m.podManager.(mutablePodManager).AddPod(pod)

	unhealthy := []v1.VolumeHealthCondition{{
		Status:  v1.VolumeHealthInaccessible,
		Reason:  "TargetPathNotFound",
		Message: "volume path missing",
	}}
	degraded := []v1.VolumeHealthCondition{{
		Status:  v1.VolumeHealthDegraded,
		Reason:  "SlowIO",
		Message: "io latency high",
	}}

	t.Log("Setting volume health before status should fail.")
	if m.SetPodVolumeHealth(logger, pod.UID, "vol1", unhealthy) {
		t.Error("expected no update when pod status is not cached")
	}
	verifyUpdates(t, m, 0)
	if _, ok := m.GetPodStatus(pod.UID); ok {
		t.Error("unexpected PodStatus before SetPodStatus")
	}

	t.Log("Setting initial status.")
	m.SetPodStatus(logger, pod, v1.PodStatus{})
	verifyUpdates(t, m, 1)

	t.Log("Setting volume health should update cached status.")
	if !m.SetPodVolumeHealth(logger, pod.UID, "vol1", unhealthy) {
		t.Fatal("expected update when setting volume health")
	}
	verifyUpdates(t, m, 1)
	status := expectPodStatus(t, m, pod)
	require.NotNil(t, status.VolumeStatuses)
	if len(status.VolumeStatuses) != 1 {
		t.Fatalf("expected 1 volume status entry, got %d", len(status.VolumeStatuses))
	}
	if status.VolumeStatuses[0].Name != "vol1" {
		t.Errorf("unexpected volume name: %q", status.VolumeStatuses[0].Name)
	}
	if !reflect.DeepEqual(status.VolumeStatuses[0].HealthStatus.HealthConditions, unhealthy) {
		t.Errorf("unexpected conditions: %+v", status.VolumeStatuses[0].HealthStatus.HealthConditions)
	}
	if status.VolumeStatuses[0].HealthStatus.LastTransitionTime.IsZero() {
		t.Error("expected LastTransitionTime to be set")
	}
	firstTransition := status.VolumeStatuses[0].HealthStatus.LastTransitionTime

	t.Log("Same (status,reason) with different message should be a no-op.")
	sameIdentity := []v1.VolumeHealthCondition{{
		Status:  v1.VolumeHealthInaccessible,
		Reason:  "TargetPathNotFound",
		Message: "different message",
	}}
	if m.SetPodVolumeHealth(logger, pod.UID, "vol1", sameIdentity) {
		t.Error("expected no update when (status,reason) set is unchanged")
	}
	verifyUpdates(t, m, 0)
	status = expectPodStatus(t, m, pod)
	if status.VolumeStatuses[0].HealthStatus.HealthConditions[0].Message != "volume path missing" {
		t.Errorf("message should be unchanged, got %q", status.VolumeStatuses[0].HealthStatus.HealthConditions[0].Message)
	}
	if !status.VolumeStatuses[0].HealthStatus.LastTransitionTime.Equal(&firstTransition) {
		t.Error("LastTransitionTime should be unchanged on no-op")
	}

	t.Log("Changing (status,reason) should update.")
	if !m.SetPodVolumeHealth(logger, pod.UID, "vol1", degraded) {
		t.Fatal("expected update when (status,reason) changes")
	}
	verifyUpdates(t, m, 1)
	assert.Equal(t, unhealthy, status.VolumeStatuses[0].HealthStatus.HealthConditions, "previous cached status must not be mutated")
	status = expectPodStatus(t, m, pod)
	if !reflect.DeepEqual(status.VolumeStatuses[0].HealthStatus.HealthConditions, degraded) {
		t.Errorf("unexpected conditions after update: %+v", status.VolumeStatuses[0].HealthStatus.HealthConditions)
	}
	if status.VolumeStatuses[0].HealthStatus.LastTransitionTime.IsZero() {
		t.Error("expected LastTransitionTime to be set after condition change")
	}

	t.Log("Clearing conditions (healthy) should update.")
	if !m.SetPodVolumeHealth(logger, pod.UID, "vol1", nil) {
		t.Fatal("expected update when clearing conditions")
	}
	verifyUpdates(t, m, 1)
	status = expectPodStatus(t, m, pod)
	if len(status.VolumeStatuses[0].HealthStatus.HealthConditions) != 0 {
		t.Errorf("expected empty conditions, got %+v", status.VolumeStatuses[0].HealthStatus.HealthConditions)
	}

	t.Log("Multiple volumes on one pod.")
	if !m.SetPodVolumeHealth(logger, pod.UID, "vol1", unhealthy) {
		t.Fatal("expected update for vol1")
	}
	verifyUpdates(t, m, 1)
	if !m.SetPodVolumeHealth(logger, pod.UID, "vol2", degraded) {
		t.Fatal("expected update for vol2")
	}
	verifyUpdates(t, m, 1)
	status = expectPodStatus(t, m, pod)
	if len(status.VolumeStatuses) != 2 {
		t.Fatalf("expected 2 volume status entries, got %d", len(status.VolumeStatuses))
	}
	byName := map[string]v1.PodVolumeStatus{}
	for _, vh := range status.VolumeStatuses {
		byName[vh.Name] = vh
	}
	if !reflect.DeepEqual(byName["vol1"].HealthStatus.HealthConditions, unhealthy) {
		t.Errorf("vol1 conditions: %+v", byName["vol1"].HealthStatus.HealthConditions)
	}
	if !reflect.DeepEqual(byName["vol2"].HealthStatus.HealthConditions, degraded) {
		t.Errorf("vol2 conditions: %+v", byName["vol2"].HealthStatus.HealthConditions)
	}
}

func TestSetPodVolumeHealthEmptyConditions(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	for _, tc := range []struct {
		name           string
		volumeStatuses []v1.PodVolumeStatus
	}{
		{name: "nil volume status"},
		{name: "empty volume statuses", volumeStatuses: []v1.PodVolumeStatus{}},
		{name: "volume without health", volumeStatuses: []v1.PodVolumeStatus{{Name: "vol1"}}},
		{name: "empty health status", volumeStatuses: []v1.PodVolumeStatus{{Name: "vol1", HealthStatus: &v1.VolumeHealthStatus{}}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			pod := getTestPod()
			pod.Spec.Volumes = []v1.Volume{{Name: "vol1"}}
			m := newTestManager(&fake.Clientset{})
			m.podManager.(mutablePodManager).AddPod(pod)
			m.SetPodStatus(logger, pod, v1.PodStatus{VolumeStatuses: tc.volumeStatuses})
			verifyUpdates(t, m, 1)
			before := expectPodStatus(t, m, pod)
			beforeCopy := before.DeepCopy()

			for _, conditions := range [][]v1.VolumeHealthCondition{nil, {}} {
				assert.False(t, m.SetPodVolumeHealth(logger, pod.UID, "vol1", conditions))
				verifyUpdates(t, m, 0)
				assert.Equal(t, *beforeCopy, expectPodStatus(t, m, pod))
			}

			conditions := []v1.VolumeHealthCondition{{Status: v1.VolumeHealthDegraded, Reason: "SlowIO"}}
			require.True(t, m.SetPodVolumeHealth(logger, pod.UID, "vol1", conditions))
			verifyUpdates(t, m, 1)
			status := expectPodStatus(t, m, pod)
			require.NotNil(t, status.VolumeStatuses)
			require.Len(t, status.VolumeStatuses, 1)
			assert.Equal(t, conditions, status.VolumeStatuses[0].HealthStatus.HealthConditions)
			assert.Equal(t, tc.volumeStatuses, before.VolumeStatuses, "input volume status must not be mutated")
			assert.Equal(t, *beforeCopy, before, "previous cached status must not be mutated")
		})
	}
}

func TestVolumeHealthSurvivesPodStatusUpdate(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.CSIVolumeHealth, true)

	pod := getTestPod()
	pod.Spec.Volumes = []v1.Volume{{Name: "vol1"}}
	m := newTestManager(&fake.Clientset{})
	m.podManager.(mutablePodManager).AddPod(pod)

	m.SetPodStatus(logger, pod, v1.PodStatus{Phase: v1.PodRunning})
	verifyUpdates(t, m, 1)

	unhealthy := []v1.VolumeHealthCondition{{
		Status:  v1.VolumeHealthInaccessible,
		Reason:  "TargetPathNotFound",
		Message: "volume path missing",
	}}
	if !m.SetPodVolumeHealth(logger, pod.UID, "vol1", unhealthy) {
		t.Fatal("expected update when setting volume health")
	}
	verifyUpdates(t, m, 1)

	status := expectPodStatus(t, m, pod)
	require.NotNil(t, status.VolumeStatuses)
	if len(status.VolumeStatuses) != 1 {
		t.Fatalf("expected 1 volume status entry, got %d", len(status.VolumeStatuses))
	}

	for _, tc := range []struct {
		name           string
		volumeStatuses []v1.PodVolumeStatus
	}{
		{name: "nil volume status"},
		{name: "empty volume statuses", volumeStatuses: []v1.PodVolumeStatus{}},
		{name: "same volume without health", volumeStatuses: []v1.PodVolumeStatus{{Name: "vol1"}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m.SetPodStatus(logger, pod, v1.PodStatus{Phase: v1.PodRunning, VolumeStatuses: tc.volumeStatuses})
			verifyUpdates(t, m, 0)

			updated := expectPodStatus(t, m, pod)
			require.NotNil(t, updated.VolumeStatuses)
			assert.Equal(t, status.VolumeStatuses, updated.VolumeStatuses)
		})
	}

	degraded := []v1.VolumeHealthCondition{{Status: v1.VolumeHealthDegraded, Reason: "SlowIO"}}
	m.SetPodStatus(logger, pod, v1.PodStatus{
		Phase: v1.PodRunning,
		VolumeStatuses: []v1.PodVolumeStatus{{
			Name:         "vol1",
			HealthStatus: &v1.VolumeHealthStatus{HealthConditions: degraded},
		}},
	})
	verifyUpdates(t, m, 1)
	updated := expectPodStatus(t, m, pod)
	require.NotNil(t, updated.VolumeStatuses)
	require.Len(t, updated.VolumeStatuses, 1)
	assert.Equal(t, degraded, updated.VolumeStatuses[0].HealthStatus.HealthConditions)
	assert.Equal(t, unhealthy, status.VolumeStatuses[0].HealthStatus.HealthConditions)
}

func TestVolumeHealthPreservedWithFeatureGateDisabled(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.CSIVolumeHealth, false)

	for _, tc := range []struct {
		name           string
		volumeStatuses []v1.PodVolumeStatus
	}{
		{name: "nil volume statuses"},
		{name: "empty volume statuses", volumeStatuses: []v1.PodVolumeStatus{}},
		{name: "same volume without health", volumeStatuses: []v1.PodVolumeStatus{{Name: "vol1"}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			logger, _ := ktesting.NewTestContext(t)
			pod := getTestPod()
			pod.Spec.Volumes = []v1.Volume{{Name: "vol1"}}
			pod.Status.VolumeStatuses = []v1.PodVolumeStatus{{
				Name: "vol1",
				HealthStatus: &v1.VolumeHealthStatus{
					HealthConditions:   []v1.VolumeHealthCondition{{Status: v1.VolumeHealthDegraded, Reason: "SlowIO"}},
					LastTransitionTime: metav1.NewTime(time.Unix(123, 0)),
				},
			}}
			m := newTestManager(&fake.Clientset{})
			m.podManager.(mutablePodManager).AddPod(pod)

			// The first update reads persisted status; subsequent updates read the cache.
			for _, message := range []string{"first update after restart", "cached status update"} {
				m.SetPodStatus(logger, pod, v1.PodStatus{
					Phase:          v1.PodRunning,
					Message:        message,
					VolumeStatuses: tc.volumeStatuses,
				})
				updated := expectPodStatus(t, m, pod)
				assert.Equal(t, message, updated.Message)
				assert.Equal(t, pod.Status.VolumeStatuses, updated.VolumeStatuses)
			}
		})
	}
}

func TestPodVolumeHealthTransitionTime(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	initialConditions := []v1.VolumeHealthCondition{
		{Status: v1.VolumeHealthDegraded, Reason: "SlowIO"},
		{Status: v1.VolumeHealthInaccessible, Reason: "PathMissing"},
	}
	initialTime := metav1.NewTime(time.Unix(123, 0))
	for _, tc := range []struct {
		name       string
		conditions []v1.VolumeHealthCondition
		changed    bool
	}{
		{name: "unchanged", conditions: initialConditions},
		{name: "reordered", conditions: []v1.VolumeHealthCondition{initialConditions[1], initialConditions[0]}},
		{name: "message only", conditions: []v1.VolumeHealthCondition{
			{Status: v1.VolumeHealthDegraded, Reason: "SlowIO", Message: "new message"},
			initialConditions[1],
		}},
		{name: "reason changed", conditions: []v1.VolumeHealthCondition{
			{Status: v1.VolumeHealthDegraded, Reason: "DiskSlow"},
			initialConditions[1],
		}, changed: true},
		{name: "recovered", changed: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			pod := getTestPod()
			pod.Spec.Volumes = []v1.Volume{{Name: "vol1"}}
			m := newTestManager(&fake.Clientset{})
			m.podManager.(mutablePodManager).AddPod(pod)
			initialStatus := v1.PodStatus{VolumeStatuses: []v1.PodVolumeStatus{
				{Name: "other"},
				{Name: "vol1", HealthStatus: &v1.VolumeHealthStatus{
					HealthConditions:   initialConditions,
					LastTransitionTime: initialTime,
				}},
			}}
			m.SetPodStatus(logger, pod, initialStatus)
			verifyUpdates(t, m, 1)
			assert.Equal(t, tc.changed, m.SetPodVolumeHealth(logger, pod.UID, "vol1", tc.conditions))
			status := expectPodStatus(t, m, pod)
			require.Len(t, status.VolumeStatuses, 2)
			assert.Equal(t, initialStatus.VolumeStatuses[0], status.VolumeStatuses[0])
			health := status.VolumeStatuses[1].HealthStatus
			require.NotNil(t, health)
			if tc.changed {
				assert.True(t, health.LastTransitionTime.After(initialTime.Time))
				assert.Equal(t, tc.conditions, health.HealthConditions)
			} else {
				assert.Equal(t, initialStatus.VolumeStatuses[1].HealthStatus, health)
			}
			assert.Equal(t, initialTime, initialStatus.VolumeStatuses[1].HealthStatus.LastTransitionTime)
		})
	}
}

func TestVolumeHealthMergesByName(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	pod := getTestPod()
	pod.Spec.Volumes = []v1.Volume{{Name: "vol1"}, {Name: "vol2"}}
	m := newTestManager(&fake.Clientset{})
	m.podManager.(mutablePodManager).AddPod(pod)
	health := &v1.VolumeHealthStatus{
		HealthConditions:   []v1.VolumeHealthCondition{{Status: v1.VolumeHealthDegraded, Reason: "SlowIO"}},
		LastTransitionTime: metav1.NewTime(time.Unix(123, 0)),
	}
	m.SetPodStatus(logger, pod, v1.PodStatus{VolumeStatuses: []v1.PodVolumeStatus{
		{Name: "vol1", HealthStatus: health},
		{Name: "vol2", HealthStatus: health.DeepCopy()},
	}})
	verifyUpdates(t, m, 1)
	incoming := v1.PodStatus{VolumeStatuses: []v1.PodVolumeStatus{{Name: "other"}, {Name: "vol1"}}}
	m.SetPodStatus(logger, pod, incoming)
	verifyUpdates(t, m, 1)
	status := expectPodStatus(t, m, pod)
	require.Len(t, status.VolumeStatuses, 3)
	assert.Equal(t, v1.PodVolumeStatus{Name: "other"}, status.VolumeStatuses[0])
	assert.Equal(t, v1.PodVolumeStatus{Name: "vol1", HealthStatus: health}, status.VolumeStatuses[1])
	assert.Equal(t, v1.PodVolumeStatus{Name: "vol2", HealthStatus: health}, status.VolumeStatuses[2])
	assert.Nil(t, incoming.VolumeStatuses[1].HealthStatus, "input status must not be mutated")
	status.VolumeStatuses[1].HealthStatus.HealthConditions[0].Reason = "Changed"
	assert.Equal(t, "SlowIO", health.HealthConditions[0].Reason)
	assert.Equal(t, "SlowIO", status.VolumeStatuses[2].HealthStatus.HealthConditions[0].Reason)
}

func TestVolumeHealthIsNotRestoredForRemovedVolumes(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.CSIVolumeHealth, true)
	for _, cached := range []bool{false, true} {
		for _, tc := range []struct {
			name           string
			volumeStatuses []v1.PodVolumeStatus
		}{
			{name: "nil volume statuses"},
			{name: "empty volume statuses", volumeStatuses: []v1.PodVolumeStatus{}},
			{name: "retained lifecycle entry", volumeStatuses: []v1.PodVolumeStatus{{Name: "vol1"}}},
		} {
			t.Run(fmt.Sprintf("cached=%t/%s", cached, tc.name), func(t *testing.T) {
				logger, _ := ktesting.NewTestContext(t)
				pod := getTestPod()
				pod.Spec.Volumes = []v1.Volume{{Name: "vol1"}, {Name: "vol2"}}
				health := &v1.VolumeHealthStatus{
					HealthConditions:   []v1.VolumeHealthCondition{{Status: v1.VolumeHealthDegraded, Reason: "SlowIO"}},
					LastTransitionTime: metav1.NewTime(time.Unix(123, 0).UTC()),
				}
				pod.Status.VolumeStatuses = []v1.PodVolumeStatus{
					{Name: "vol1", HealthStatus: health},
					{Name: "vol2", HealthStatus: health.DeepCopy()},
				}
				m := newTestManager(&fake.Clientset{})
				m.podManager.(mutablePodManager).AddPod(pod)
				if cached {
					m.SetPodStatus(logger, pod, pod.Status)
					verifyUpdates(t, m, 1)
				}

				pod = pod.DeepCopy()
				pod.Spec.Volumes = pod.Spec.Volumes[1:]
				m.podManager.(mutablePodManager).UpdatePod(pod)
				incoming := v1.PodStatus{VolumeStatuses: tc.volumeStatuses}
				before := incoming.DeepCopy()
				m.SetPodStatus(logger, pod, incoming)
				verifyUpdates(t, m, 1)

				want := append([]v1.PodVolumeStatus(nil), tc.volumeStatuses...)
				want = append(want, v1.PodVolumeStatus{Name: "vol2", HealthStatus: health})
				assert.Equal(t, want, expectPodStatus(t, m, pod).VolumeStatuses)
				assert.Equal(t, *before, incoming, "input status must not be mutated")
				assert.Equal(t, health, pod.Status.VolumeStatuses[0].HealthStatus, "persisted health must not be mutated")
			})
		}
	}
}

func TestSetPodVolumeHealthIgnoresRemovedVolume(t *testing.T) {
	for _, tc := range []struct {
		name           string
		volumeStatuses []v1.PodVolumeStatus
	}{
		{name: "entry already pruned"},
		{name: "retained lifecycle entry", volumeStatuses: []v1.PodVolumeStatus{{Name: "vol1"}}},
		{name: "cached health", volumeStatuses: []v1.PodVolumeStatus{{Name: "vol1", HealthStatus: &v1.VolumeHealthStatus{
			HealthConditions: []v1.VolumeHealthCondition{{Status: v1.VolumeHealthDegraded, Reason: "SlowIO"}},
		}}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			logger, _ := ktesting.NewTestContext(t)
			pod := getTestPod()
			pod.Spec.Volumes = []v1.Volume{{Name: "vol1"}}
			m := newTestManager(&fake.Clientset{})
			m.podManager.(mutablePodManager).AddPod(pod)
			m.SetPodStatus(logger, pod, v1.PodStatus{VolumeStatuses: tc.volumeStatuses})
			verifyUpdates(t, m, 1)
			before := expectPodStatus(t, m, pod)
			beforeCopy := before.DeepCopy()

			pod = pod.DeepCopy()
			pod.Spec.Volumes = nil
			m.podManager.(mutablePodManager).UpdatePod(pod)
			conditions := []v1.VolumeHealthCondition{{Status: v1.VolumeHealthInaccessible, Reason: "PathMissing"}}
			assert.False(t, m.SetPodVolumeHealth(logger, pod.UID, "vol1", conditions))
			verifyUpdates(t, m, 0)
			assert.Equal(t, *beforeCopy, expectPodStatus(t, m, pod))
		})
	}
}

func TestNormalizeStatusVolumeHealth(t *testing.T) {
	now := metav1.NewTime(time.Date(2026, time.November, 2, 12, 0, 0, 123456789, time.UTC))
	expectedTime := now.DeepCopy().Rfc3339Copy()

	tests := []struct {
		name         string
		featureGate  bool
		expectedTime metav1.Time
	}{
		{
			name:         "feature gate enabled normalizes timestamp",
			featureGate:  true,
			expectedTime: expectedTime,
		},
		{
			name:         "feature gate disabled leaves timestamp unchanged",
			featureGate:  false,
			expectedTime: now,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.CSIVolumeHealth, tc.featureGate)

			pod := getTestPod()
			status := v1.PodStatus{
				VolumeStatuses: []v1.PodVolumeStatus{
					{Name: "without-health"},
					{Name: "empty-health", HealthStatus: &v1.VolumeHealthStatus{}},
					{
						Name: "vol1",
						HealthStatus: &v1.VolumeHealthStatus{
							LastTransitionTime: now,
						},
					},
					{
						Name: "vol2",
						HealthStatus: &v1.VolumeHealthStatus{
							LastTransitionTime: now,
						},
					},
				},
			}

			normalized := normalizeStatus(pod, &status)
			require.Len(t, normalized.VolumeStatuses, 4)
			assert.Nil(t, normalized.VolumeStatuses[0].HealthStatus)
			assert.Equal(t, &v1.VolumeHealthStatus{}, normalized.VolumeStatuses[1].HealthStatus)
			for _, volumeStatus := range normalized.VolumeStatuses[2:] {
				require.NotNil(t, volumeStatus.HealthStatus)
				assert.Equal(t, tc.expectedTime, volumeStatus.HealthStatus.LastTransitionTime, "volume %s", volumeStatus.Name)
			}
		})
	}
}

func TestVolumeStatusesHealthAndHostPhaseCoexist(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.CSIVolumeHealth, true)
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DynamicNodeLocalEphemeralVolumes, true)

	logger, _ := ktesting.NewTestContext(t)
	pod := getTestPod()
	pod.Spec.Volumes = []v1.Volume{{Name: "z-csi"}, {Name: "a-dyn"}}
	m := newTestManager(&fake.Clientset{})
	m.podManager.(mutablePodManager).AddPod(pod)

	// VolumeManager reports HostPhase for dynamic volume a-dyn.
	m.SetPodStatus(logger, pod, v1.PodStatus{
		VolumeStatuses: []v1.PodVolumeStatus{
			{Name: "a-dyn", HostPhase: v1.PodVolumeHostMounted},
		},
	})
	verifyUpdates(t, m, 1)

	// CSI health probe reports HealthStatus for z-csi without clobbering a-dyn HostPhase.
	conditions := []v1.VolumeHealthCondition{{Status: v1.VolumeHealthDegraded, Reason: "SlowIO"}}
	require.True(t, m.SetPodVolumeHealth(logger, pod.UID, "z-csi", conditions))
	verifyUpdates(t, m, 1)

	got := expectPodStatus(t, m, pod)
	require.Len(t, got.VolumeStatuses, 2)
	assert.Equal(t, "a-dyn", got.VolumeStatuses[0].Name)
	assert.Equal(t, v1.PodVolumeHostMounted, got.VolumeStatuses[0].HostPhase)
	assert.Nil(t, got.VolumeStatuses[0].HealthStatus)
	assert.Equal(t, "z-csi", got.VolumeStatuses[1].Name)
	require.NotNil(t, got.VolumeStatuses[1].HealthStatus)
	assert.Equal(t, conditions, got.VolumeStatuses[1].HealthStatus.HealthConditions)

	// Subsequent runtime status update omitting HealthStatus preserves z-csi HealthStatus alongside a-dyn HostPhase.
	m.SetPodStatus(logger, pod, v1.PodStatus{
		VolumeStatuses: []v1.PodVolumeStatus{
			{Name: "a-dyn", HostPhase: v1.PodVolumeHostUnmounting},
		},
	})
	verifyUpdates(t, m, 1)
	gotAfter := expectPodStatus(t, m, pod)
	require.Len(t, gotAfter.VolumeStatuses, 2)
	assert.Equal(t, v1.PodVolumeHostUnmounting, gotAfter.VolumeStatuses[0].HostPhase)
	require.NotNil(t, gotAfter.VolumeStatuses[1].HealthStatus)
	assert.Equal(t, conditions, gotAfter.VolumeStatuses[1].HealthStatus.HealthConditions)

	// TerminatePod clears dynamic HostPhase entries while preserving CSI HealthStatus.
	m.TerminatePod(logger, pod)
	verifyUpdates(t, m, 1)
	gotTerminated := expectPodStatus(t, m, pod)
	require.Len(t, gotTerminated.VolumeStatuses, 1)
	assert.Equal(t, "z-csi", gotTerminated.VolumeStatuses[0].Name)
	assert.Empty(t, gotTerminated.VolumeStatuses[0].HostPhase)
	require.NotNil(t, gotTerminated.VolumeStatuses[0].HealthStatus)
	assert.Equal(t, conditions, gotTerminated.VolumeStatuses[0].HealthStatus.HealthConditions)
}

func TestSetContainerStartup(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	cID1 := kubecontainer.ContainerID{Type: "test", ID: "1"}
	cID2 := kubecontainer.ContainerID{Type: "test", ID: "2"}
	containerStatuses := []v1.ContainerStatus{
		{
			Name:        "c1",
			ContainerID: cID1.String(),
			Ready:       false,
		}, {
			Name:        "c2",
			ContainerID: cID2.String(),
			Ready:       false,
		},
	}
	status := v1.PodStatus{
		ContainerStatuses: containerStatuses,
		Conditions: []v1.PodCondition{{
			Type:   v1.PodReady,
			Status: v1.ConditionFalse,
		}},
	}
	pod := getTestPod()
	pod.Spec.Containers = []v1.Container{{Name: "c1"}, {Name: "c2"}}

	// Verify expected startup of containers & pod.
	verifyStartup := func(step string, status *v1.PodStatus, c1Started, c2Started, podStarted bool) {
		for _, c := range status.ContainerStatuses {
			switch c.ContainerID {
			case cID1.String():
				if (c.Started != nil && *c.Started) != c1Started {
					logger.Error(nil, "Error in startup of c1", "expected", c1Started, "current", c.Started)
				}
			case cID2.String():
				if (c.Started != nil && *c.Started) != c2Started {
					logger.Error(nil, "Error in startup of c2", "step", step, "expected", c2Started, "current", c.Started)
				}
			default:
				logger.Error(nil, "Unexpected container", "step", step, "container", c)
				klog.FlushAndExit(klog.ExitFlushTimeout, 1)
			}
		}
	}

	m := newTestManager(&fake.Clientset{})
	// Add test pod because the container spec has been changed
	m.podManager.(mutablePodManager).AddPod(pod)

	logger.Info("Setting startup before status should fail")
	m.SetContainerStartup(logger, pod.UID, cID1, true)
	verifyUpdates(t, m, 0)
	if status, ok := m.GetPodStatus(pod.UID); ok {
		t.Errorf("Unexpected PodStatus: %+v", status)
	}

	logger.Info("Setting initial status")
	m.SetPodStatus(logger, pod, status)
	verifyUpdates(t, m, 1)
	status = expectPodStatus(t, m, pod)
	verifyStartup("initial", &status, false, false, false)

	logger.Info("Setting unchanged startup should do nothing")
	m.SetContainerStartup(logger, pod.UID, cID1, false)
	verifyUpdates(t, m, 1)
	status = expectPodStatus(t, m, pod)
	verifyStartup("unchanged", &status, false, false, false)

	logger.Info("Setting container startup should generate update but not pod startup")
	m.SetContainerStartup(logger, pod.UID, cID1, true)
	verifyUpdates(t, m, 1) // Started = nil to false
	status = expectPodStatus(t, m, pod)
	verifyStartup("c1 ready", &status, true, false, false)

	logger.Info("Setting both containers to ready should update pod startup")
	m.SetContainerStartup(logger, pod.UID, cID2, true)
	verifyUpdates(t, m, 1)
	status = expectPodStatus(t, m, pod)
	verifyStartup("all ready", &status, true, true, true)

	logger.Info("Setting non-existent container startup should fail")
	m.SetContainerStartup(logger, pod.UID, kubecontainer.ContainerID{Type: "test", ID: "foo"}, true)
	verifyUpdates(t, m, 0)
	status = expectPodStatus(t, m, pod)
	verifyStartup("ignore non-existent", &status, true, true, true)
}

func TestSyncBatchCleanupVersions(t *testing.T) {
	logger, ctx := ktesting.NewTestContext(t)
	m := newTestManager(&fake.Clientset{})
	testPod := getTestPod()
	mirrorPod := getTestPod()
	mirrorPod.UID = "mirror-uid"
	mirrorPod.Name = "mirror_pod"
	mirrorPod.Annotations = map[string]string{
		kubetypes.ConfigSourceAnnotationKey: "api",
		kubetypes.ConfigMirrorAnnotationKey: "mirror",
	}

	t.Logf("Orphaned pods should be removed.")
	m.apiStatusVersions[kubetypes.MirrorPodUID(testPod.UID)] = 100
	m.apiStatusVersions[kubetypes.MirrorPodUID(mirrorPod.UID)] = 200
	m.syncBatch(ctx, true)
	if _, ok := m.apiStatusVersions[kubetypes.MirrorPodUID(testPod.UID)]; ok {
		logger.Error(nil, "Should have cleared status for testPod")
	}
	if _, ok := m.apiStatusVersions[kubetypes.MirrorPodUID(mirrorPod.UID)]; ok {
		logger.Error(nil, "Should have cleared status for mirrorPod")
	}

	t.Logf("Non-orphaned pods should not be removed.")
	m.SetPodStatus(logger, testPod, getRandomPodStatus())
	m.podManager.(mutablePodManager).AddPod(mirrorPod)
	staticPod := mirrorPod
	staticPod.UID = "static-uid"
	staticPod.Annotations = map[string]string{kubetypes.ConfigSourceAnnotationKey: "file"}
	m.podManager.(mutablePodManager).AddPod(staticPod)
	m.apiStatusVersions[kubetypes.MirrorPodUID(testPod.UID)] = 100
	m.apiStatusVersions[kubetypes.MirrorPodUID(mirrorPod.UID)] = 200
	m.testSyncBatch(ctx)
	if _, ok := m.apiStatusVersions[kubetypes.MirrorPodUID(testPod.UID)]; !ok {
		t.Errorf("Should not have cleared status for testPod")
	}
	if _, ok := m.apiStatusVersions[kubetypes.MirrorPodUID(mirrorPod.UID)]; !ok {
		t.Errorf("Should not have cleared status for mirrorPod")
	}
}

func TestReconcilePodStatus(t *testing.T) {
	logger, ctx := ktesting.NewTestContext(t)
	testPod := getTestPod()
	client := fake.NewSimpleClientset(testPod)
	syncer := newTestManager(client)
	syncer.SetPodStatus(logger, testPod, getRandomPodStatus())
	t.Logf("Call syncBatch directly to test reconcile")
	syncer.syncBatch(ctx, true) // The apiStatusVersions should be set now
	client.ClearActions()

	podStatus, ok := syncer.GetPodStatus(testPod.UID)
	if !ok {
		t.Fatalf("Should find pod status for pod: %#v", testPod)
	}
	testPod.Status = podStatus

	t.Logf("If the pod status is the same, a reconciliation is not needed and syncBatch should do nothing")
	syncer.podManager.(mutablePodManager).UpdatePod(testPod)
	if syncer.needsReconcile(logger, testPod.UID, podStatus) {
		t.Fatalf("Pod status is the same, a reconciliation is not needed")
	}
	syncer.SetPodStatus(logger, testPod, podStatus)
	syncer.syncBatch(ctx, true)
	verifyActions(t, syncer, []core.Action{})

	// If the pod status is the same, only the timestamp is in Rfc3339 format (lower precision without nanosecond),
	// a reconciliation is not needed, syncBatch should do nothing.
	// The StartTime should have been set in SetPodStatus().
	// This test is done because the related issue #15262/PR #15263 to move apiserver to RFC339NANO is closed.
	t.Logf("Syncbatch should do nothing, as a reconciliation is not required")
	normalizedStartTime := testPod.Status.StartTime.Rfc3339Copy()
	testPod.Status.StartTime = &normalizedStartTime
	syncer.podManager.(mutablePodManager).UpdatePod(testPod)
	if syncer.needsReconcile(logger, testPod.UID, podStatus) {
		t.Fatalf("Pod status only differs for timestamp format, a reconciliation is not needed")
	}
	syncer.SetPodStatus(logger, testPod, podStatus)
	syncer.syncBatch(ctx, true)
	verifyActions(t, syncer, []core.Action{})

	t.Logf("If the pod status is different, a reconciliation is needed, syncBatch should trigger an update")
	changedPodStatus := getRandomPodStatus()
	syncer.podManager.(mutablePodManager).UpdatePod(testPod)
	if !syncer.needsReconcile(logger, testPod.UID, changedPodStatus) {
		t.Fatalf("Pod status is different, a reconciliation is needed")
	}
	syncer.SetPodStatus(logger, testPod, changedPodStatus)
	syncer.syncBatch(ctx, true)
	verifyActions(t, syncer, []core.Action{getAction(), patchAction()})
}

func expectPodStatus(t *testing.T, m *manager, pod *v1.Pod) v1.PodStatus {
	status, ok := m.GetPodStatus(pod.UID)
	if !ok {
		t.Fatalf("Expected PodStatus for %q not found", pod.UID)
	}
	return status
}

func TestDeletePodBeforeFinished(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	pod := getTestPod()
	t.Logf("Set the deletion timestamp.")
	pod.DeletionTimestamp = &metav1.Time{Time: time.Now()}
	client := fake.NewSimpleClientset(pod)
	m := newTestManager(client)
	m.podManager.(mutablePodManager).AddPod(pod)
	status := getRandomPodStatus()
	status.Phase = v1.PodFailed
	m.SetPodStatus(logger, pod, status)
	t.Logf("Expect not to see a delete action as the pod isn't finished yet (TerminatePod isn't called)")
	verifyActions(t, m, []core.Action{getAction(), patchAction()})
}

func TestDeletePodFinished(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	pod := getTestPod()
	t.Logf("Set the deletion timestamp.")
	pod.DeletionTimestamp = &metav1.Time{Time: time.Now()}
	client := fake.NewSimpleClientset(pod)
	m := newTestManager(client)
	m.podManager.(mutablePodManager).AddPod(pod)
	status := getRandomPodStatus()
	status.Phase = v1.PodFailed
	m.TerminatePod(logger, pod)
	t.Logf("Expect to see a delete action as the pod is finished (TerminatePod called)")
	verifyActions(t, m, []core.Action{getAction(), patchAction(), deleteAction()})
	_, ok := m.GetPodStatus(pod.UID)
	assert.False(t, ok)
	assert.NotContains(t, m.apiStatusVersions, kubetypes.MirrorPodUID(pod.UID))
}

func TestDoNotDeleteMirrorPods(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	staticPod := getTestPod()
	staticPod.Annotations = map[string]string{kubetypes.ConfigSourceAnnotationKey: "file"}
	mirrorPod := getTestPod()
	mirrorPod.UID = "mirror-12345678"
	mirrorPod.Annotations = map[string]string{
		kubetypes.ConfigSourceAnnotationKey: "api",
		kubetypes.ConfigMirrorAnnotationKey: "mirror",
	}
	t.Logf("Set the deletion timestamp.")
	mirrorPod.DeletionTimestamp = &metav1.Time{Time: time.Now()}
	client := fake.NewSimpleClientset(mirrorPod)
	m := newTestManager(client)
	m.podManager.(mutablePodManager).AddPod(staticPod)
	m.podManager.(mutablePodManager).AddPod(mirrorPod)
	t.Logf("Verify setup.")
	assert.True(t, kubetypes.IsStaticPod(staticPod), "SetUp error: staticPod")
	assert.True(t, kubetypes.IsMirrorPod(mirrorPod), "SetUp error: mirrorPod")
	assert.Equal(t, m.podManager.TranslatePodUID(mirrorPod.UID), kubetypes.ResolvedPodUID(staticPod.UID))

	status := getRandomPodStatus()
	now := metav1.Now()
	status.StartTime = &now
	m.SetPodStatus(logger, staticPod, status)

	t.Logf("Expect not to see a delete action.")
	verifyActions(t, m, []core.Action{getAction(), patchAction()})
}

func TestUpdateLastTransitionTime(t *testing.T) {
	// On Windows, time.Now() is not as precise, which means that 2 consecutive calls may
	// return the same timestamp. This test expects the old timestamp to be updated with a
	// newer one, so we set the old timestamp to one second in the past.
	// See: https://github.com/golang/go/issues/8687
	old := metav1.NewTime(time.Now().Add(-time.Second))
	for desc, test := range map[string]struct {
		condition    *v1.PodCondition
		oldCondition *v1.PodCondition
		expectUpdate bool
	}{
		"should do nothing if no corresponding condition": {
			expectUpdate: false,
		},
		"should update last transition time if no old condition": {
			condition: &v1.PodCondition{
				Type:   "test-type",
				Status: v1.ConditionTrue,
			},
			oldCondition: nil,
			expectUpdate: true,
		},
		"should update last transition time if condition is changed": {
			condition: &v1.PodCondition{
				Type:   "test-type",
				Status: v1.ConditionTrue,
			},
			oldCondition: &v1.PodCondition{
				Type:               "test-type",
				Status:             v1.ConditionFalse,
				LastTransitionTime: old,
			},
			expectUpdate: true,
		},
		"should keep last transition time if condition is not changed": {
			condition: &v1.PodCondition{
				Type:   "test-type",
				Status: v1.ConditionFalse,
			},
			oldCondition: &v1.PodCondition{
				Type:               "test-type",
				Status:             v1.ConditionFalse,
				LastTransitionTime: old,
			},
			expectUpdate: false,
		},
	} {
		t.Logf("TestCase %q", desc)
		status := &v1.PodStatus{}
		oldStatus := &v1.PodStatus{}
		if test.condition != nil {
			status.Conditions = []v1.PodCondition{*test.condition}
		}
		if test.oldCondition != nil {
			oldStatus.Conditions = []v1.PodCondition{*test.oldCondition}
		}
		updateLastTransitionTime(status, oldStatus, "test-type")
		if test.expectUpdate {
			assert.True(t, status.Conditions[0].LastTransitionTime.After(old.Time))
		} else if test.condition != nil {
			assert.Equal(t, old, status.Conditions[0].LastTransitionTime)
		}
	}
}

func getAction() core.GetAction {
	return core.GetActionImpl{ActionImpl: core.ActionImpl{Verb: "get", Resource: schema.GroupVersionResource{Resource: "pods"}}}
}

func patchAction() core.PatchAction {
	return core.PatchActionImpl{ActionImpl: core.ActionImpl{Verb: "patch", Resource: schema.GroupVersionResource{Resource: "pods"}, Subresource: "status"}}
}

func deleteAction() core.DeleteAction {
	return core.DeleteActionImpl{ActionImpl: core.ActionImpl{Verb: "delete", Resource: schema.GroupVersionResource{Resource: "pods"}}}
}

func TestMergePodStatus(t *testing.T) {
	useCases := []struct {
		desc                 string
		hasRunningContainers bool
		oldPodStatus         func(input v1.PodStatus) v1.PodStatus
		newPodStatus         func(input v1.PodStatus) v1.PodStatus
		expectPodStatus      v1.PodStatus
	}{
		{
			"no change",
			false,
			func(input v1.PodStatus) v1.PodStatus { return input },
			func(input v1.PodStatus) v1.PodStatus { return input },
			getPodStatus(),
		},
		{
			"add DisruptionTarget condition when transitioning into failed phase",
			false,
			func(input v1.PodStatus) v1.PodStatus { return input },
			func(input v1.PodStatus) v1.PodStatus {
				input.Phase = v1.PodFailed
				input.Conditions = append(input.Conditions, v1.PodCondition{
					Type:   v1.DisruptionTarget,
					Status: v1.ConditionTrue,
					Reason: "TerminationByKubelet",
				})
				return input
			},
			v1.PodStatus{
				Phase: v1.PodFailed,
				Conditions: []v1.PodCondition{
					{
						Type:   v1.DisruptionTarget,
						Status: v1.ConditionTrue,
						Reason: "TerminationByKubelet",
					},
					{
						Type:   v1.PodReady,
						Status: v1.ConditionFalse,
						Reason: "PodFailed",
					},
					{
						Type:   v1.PodScheduled,
						Status: v1.ConditionTrue,
					},
					{
						Type:   v1.ContainersReady,
						Status: v1.ConditionFalse,
						Reason: "PodFailed",
					},
				},
				Message: "Message",
			},
		},
		{
			"don't add DisruptionTarget condition when transitioning into failed phase, but there might still be running containers",
			true,
			func(input v1.PodStatus) v1.PodStatus { return input },
			func(input v1.PodStatus) v1.PodStatus {
				input.Phase = v1.PodFailed
				input.Conditions = append(input.Conditions, v1.PodCondition{
					Type:   v1.DisruptionTarget,
					Status: v1.ConditionTrue,
					Reason: "TerminationByKubelet",
				})
				return input
			},
			v1.PodStatus{
				Phase: v1.PodRunning,
				Conditions: []v1.PodCondition{
					{
						Type:   v1.PodReady,
						Status: v1.ConditionTrue,
					},
					{
						Type:   v1.PodScheduled,
						Status: v1.ConditionTrue,
					},
				},
				Message: "Message",
			},
		},
		{
			"preserve DisruptionTarget condition",
			false,
			func(input v1.PodStatus) v1.PodStatus {
				input.Conditions = append(input.Conditions, v1.PodCondition{
					Type:   v1.DisruptionTarget,
					Status: v1.ConditionTrue,
					Reason: "TerminationByKubelet",
				})
				return input
			},
			func(input v1.PodStatus) v1.PodStatus {
				return input
			},
			v1.PodStatus{
				Phase: v1.PodRunning,
				Conditions: []v1.PodCondition{
					{
						Type:   v1.PodReady,
						Status: v1.ConditionTrue,
					},
					{
						Type:   v1.PodScheduled,
						Status: v1.ConditionTrue,
					},
					{
						Type:   v1.DisruptionTarget,
						Status: v1.ConditionTrue,
						Reason: "TerminationByKubelet",
					},
				},
				Message: "Message",
			},
		},
		{
			"override DisruptionTarget condition",
			false,
			func(input v1.PodStatus) v1.PodStatus {
				input.Conditions = append(input.Conditions, v1.PodCondition{
					Type:   v1.DisruptionTarget,
					Status: v1.ConditionTrue,
					Reason: "EvictedByEvictionAPI",
				})
				return input
			},
			func(input v1.PodStatus) v1.PodStatus {
				input.Phase = v1.PodFailed
				input.Conditions = append(input.Conditions, v1.PodCondition{
					Type:   v1.DisruptionTarget,
					Status: v1.ConditionTrue,
					Reason: "TerminationByKubelet",
				})
				return input
			},
			v1.PodStatus{
				Phase: v1.PodFailed,
				Conditions: []v1.PodCondition{
					{
						Type:   v1.PodReady,
						Status: v1.ConditionFalse,
						Reason: "PodFailed",
					},
					{
						Type:   v1.ContainersReady,
						Status: v1.ConditionFalse,
						Reason: "PodFailed",
					},
					{
						Type:   v1.PodScheduled,
						Status: v1.ConditionTrue,
					},
					{
						Type:   v1.DisruptionTarget,
						Status: v1.ConditionTrue,
						Reason: "TerminationByKubelet",
					},
				},
				Message: "Message",
			},
		},
		{
			"don't override DisruptionTarget condition when remaining in running phase",
			false,
			func(input v1.PodStatus) v1.PodStatus {
				input.Conditions = append(input.Conditions, v1.PodCondition{
					Type:   v1.DisruptionTarget,
					Status: v1.ConditionTrue,
					Reason: "EvictedByEvictionAPI",
				})
				return input
			},
			func(input v1.PodStatus) v1.PodStatus {
				input.Conditions = append(input.Conditions, v1.PodCondition{
					Type:   v1.DisruptionTarget,
					Status: v1.ConditionTrue,
					Reason: "TerminationByKubelet",
				})
				return input
			},
			v1.PodStatus{
				Phase: v1.PodRunning,
				Conditions: []v1.PodCondition{
					{
						Type:   v1.DisruptionTarget,
						Status: v1.ConditionTrue,
						Reason: "EvictedByEvictionAPI",
					},
					{
						Type:   v1.PodReady,
						Status: v1.ConditionTrue,
					},
					{
						Type:   v1.PodScheduled,
						Status: v1.ConditionTrue,
					},
				},
				Message: "Message",
			},
		},
		{
			"don't override DisruptionTarget condition when transitioning to failed phase but there might still be running containers",
			true,
			func(input v1.PodStatus) v1.PodStatus {
				input.Conditions = append(input.Conditions, v1.PodCondition{
					Type:   v1.DisruptionTarget,
					Status: v1.ConditionTrue,
					Reason: "EvictedByEvictionAPI",
				})
				return input
			},
			func(input v1.PodStatus) v1.PodStatus {
				input.Phase = v1.PodFailed
				input.Conditions = append(input.Conditions, v1.PodCondition{
					Type:   v1.DisruptionTarget,
					Status: v1.ConditionTrue,
					Reason: "TerminationByKubelet",
				})
				return input
			},
			v1.PodStatus{
				Phase: v1.PodRunning,
				Conditions: []v1.PodCondition{
					{
						Type:   v1.DisruptionTarget,
						Status: v1.ConditionTrue,
						Reason: "EvictedByEvictionAPI",
					},
					{
						Type:   v1.PodReady,
						Status: v1.ConditionTrue,
					},
					{
						Type:   v1.PodScheduled,
						Status: v1.ConditionTrue,
					},
				},
				Message: "Message",
			},
		},
		{
			"readiness changes",
			false,
			func(input v1.PodStatus) v1.PodStatus { return input },
			func(input v1.PodStatus) v1.PodStatus {
				input.Conditions[0].Status = v1.ConditionFalse
				return input
			},
			v1.PodStatus{
				Phase: v1.PodRunning,
				Conditions: []v1.PodCondition{
					{
						Type:   v1.PodReady,
						Status: v1.ConditionFalse,
					},
					{
						Type:   v1.PodScheduled,
						Status: v1.ConditionTrue,
					},
				},
				Message: "Message",
			},
		},
		{
			"additional pod condition",
			false,
			func(input v1.PodStatus) v1.PodStatus {
				input.Conditions = append(input.Conditions, v1.PodCondition{
					Type:   v1.PodConditionType("example.com/feature"),
					Status: v1.ConditionTrue,
				})
				return input
			},
			func(input v1.PodStatus) v1.PodStatus { return input },
			v1.PodStatus{
				Phase: v1.PodRunning,
				Conditions: []v1.PodCondition{
					{
						Type:   v1.PodReady,
						Status: v1.ConditionTrue,
					},
					{
						Type:   v1.PodScheduled,
						Status: v1.ConditionTrue,
					},
					{
						Type:   v1.PodConditionType("example.com/feature"),
						Status: v1.ConditionTrue,
					},
				},
				Message: "Message",
			},
		},
		{
			"additional pod condition and readiness changes",
			false,
			func(input v1.PodStatus) v1.PodStatus {
				input.Conditions = append(input.Conditions, v1.PodCondition{
					Type:   v1.PodConditionType("example.com/feature"),
					Status: v1.ConditionTrue,
				})
				return input
			},
			func(input v1.PodStatus) v1.PodStatus {
				input.Conditions[0].Status = v1.ConditionFalse
				return input
			},
			v1.PodStatus{
				Phase: v1.PodRunning,
				Conditions: []v1.PodCondition{
					{
						Type:   v1.PodReady,
						Status: v1.ConditionFalse,
					},
					{
						Type:   v1.PodScheduled,
						Status: v1.ConditionTrue,
					},
					{
						Type:   v1.PodConditionType("example.com/feature"),
						Status: v1.ConditionTrue,
					},
				},
				Message: "Message",
			},
		},
		{
			"additional pod condition changes",
			false,
			func(input v1.PodStatus) v1.PodStatus {
				input.Conditions = append(input.Conditions, v1.PodCondition{
					Type:   v1.PodConditionType("example.com/feature"),
					Status: v1.ConditionTrue,
				})
				return input
			},
			func(input v1.PodStatus) v1.PodStatus {
				input.Conditions = append(input.Conditions, v1.PodCondition{
					Type:   v1.PodConditionType("example.com/feature"),
					Status: v1.ConditionFalse,
				})
				return input
			},
			v1.PodStatus{
				Phase: v1.PodRunning,
				Conditions: []v1.PodCondition{
					{
						Type:   v1.PodReady,
						Status: v1.ConditionTrue,
					},
					{
						Type:   v1.PodScheduled,
						Status: v1.ConditionTrue,
					},
					{
						Type:   v1.PodConditionType("example.com/feature"),
						Status: v1.ConditionTrue,
					},
				},
				Message: "Message",
			},
		},
		{
			"phase is transitioning to failed and no containers running",
			false,
			func(input v1.PodStatus) v1.PodStatus {
				input.Phase = v1.PodRunning
				input.Reason = "Unknown"
				input.Message = "Message"
				return input
			},
			func(input v1.PodStatus) v1.PodStatus {
				input.Phase = v1.PodFailed
				input.Reason = "Evicted"
				input.Message = "Was Evicted"
				return input
			},
			v1.PodStatus{
				Phase: v1.PodFailed,
				Conditions: []v1.PodCondition{
					{
						Type:   v1.PodReady,
						Status: v1.ConditionFalse,
						Reason: "PodFailed",
					},
					{
						Type:   v1.ContainersReady,
						Status: v1.ConditionFalse,
						Reason: "PodFailed",
					},
					{
						Type:   v1.PodScheduled,
						Status: v1.ConditionTrue,
					},
				},
				Reason:  "Evicted",
				Message: "Was Evicted",
			},
		},
		{
			"phase is transitioning to failed and containers running",
			true,
			func(input v1.PodStatus) v1.PodStatus {
				input.Phase = v1.PodRunning
				input.Reason = "Unknown"
				input.Message = "Message"
				return input
			},
			func(input v1.PodStatus) v1.PodStatus {
				input.Phase = v1.PodFailed
				input.Reason = "Evicted"
				input.Message = "Was Evicted"
				return input
			},
			v1.PodStatus{
				Phase: v1.PodRunning,
				Conditions: []v1.PodCondition{
					{
						Type:   v1.PodReady,
						Status: v1.ConditionTrue,
					},
					{
						Type:   v1.PodScheduled,
						Status: v1.ConditionTrue,
					},
				},
				Reason:  "Unknown",
				Message: "Message",
			},
		},
	}

	for _, tc := range useCases {
		t.Run(tc.desc, func(t *testing.T) {
			oldPodStatus := tc.oldPodStatus(getPodStatus())
			pod := &v1.Pod{Status: oldPodStatus}
			output := mergePodStatus(pod, oldPodStatus, tc.newPodStatus(getPodStatus()), tc.hasRunningContainers, false)
			if !conditionsEqual(output.Conditions, tc.expectPodStatus.Conditions) || !statusEqual(output, tc.expectPodStatus) {
				t.Fatalf("unexpected output: %s", cmp.Diff(tc.expectPodStatus, output))
			}
		})
	}
}

func TestContainerTerminationMetric(t *testing.T) {
	logger, tCtx := ktesting.NewTestContext(t)
	metrics.Register()
	manager := newTestManager(&fake.Clientset{})
	pod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "metric-pod",
			Namespace: "test",
			UID:       "12345",
		},
		Spec: v1.PodSpec{
			Containers: []v1.Container{
				{Name: "test-container"},
			},
		},
	}
	manager.podManager.(mutablePodManager).AddPod(pod)

	metrics.TerminatedContainersTotal.Reset()

	initialStatus := v1.PodStatus{
		Phase: v1.PodRunning,
		ContainerStatuses: []v1.ContainerStatus{
			{
				Name: "test-container",
				State: v1.ContainerState{
					Running: &v1.ContainerStateRunning{},
				},
			},
		},
	}
	manager.SetPodStatus(logger, pod, initialStatus)

	manager.testSyncBatch(tCtx)

	// Test successful termination (exit code 0)
	successStatus := v1.PodStatus{
		Phase: v1.PodSucceeded,
		ContainerStatuses: []v1.ContainerStatus{
			{
				Name: "test-container",
				State: v1.ContainerState{
					Terminated: &v1.ContainerStateTerminated{
						ExitCode: 0,
						Reason:   "Completed",
					},
				},
			},
		},
	}
	manager.SetPodStatus(logger, pod, successStatus)
	manager.testSyncBatch(tCtx)

	count, err := testutil.GetCounterMetricValue(metrics.TerminatedContainersTotal.WithLabelValues(metrics.Container, "0", "Completed"))
	require.NoError(t, err)
	assert.InDelta(t, 1.0, count, 0)

	// Test error termination (exit code 1) for a second container to verify cumulative behavior
	errorPod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "error-pod",
			Namespace: "test",
			UID:       "67890",
		},
		Spec: v1.PodSpec{
			Containers: []v1.Container{
				{Name: "error-container"},
			},
		},
	}
	manager.podManager.(mutablePodManager).AddPod(errorPod)

	errorStatus := v1.PodStatus{
		Phase: v1.PodFailed,
		ContainerStatuses: []v1.ContainerStatus{
			{
				Name: "error-container",
				State: v1.ContainerState{
					Terminated: &v1.ContainerStateTerminated{
						ExitCode: 1,
						Reason:   "Error",
					},
				},
			},
		},
	}
	manager.SetPodStatus(logger, errorPod, errorStatus)
	manager.testSyncBatch(tCtx)

	count, err = testutil.GetCounterMetricValue(metrics.TerminatedContainersTotal.WithLabelValues(metrics.Container, "1", "Error"))
	require.NoError(t, err)
	assert.InDelta(t, 1.0, count, 0)
}

// TestSetPodResizeInProgressCondition checks when setting the PodResizeInProgress condition starts
// a new resize, and what it keeps of the previous condition.
func TestSetPodResizeInProgressCondition(t *testing.T) {
	m := NewManager(&fake.Clientset{}, kubepod.NewBasicPodManager(), &statustest.FakePodDeletionSafetyProvider{}, util.NewPodStartupLatencyTracker()).(*manager)
	podUID := types.UID("12345")
	condition := func() v1.PodCondition {
		t.Helper()
		c := m.podResizeConditions[podUID].PodResizeInProgress
		require.NotNil(t, c)
		return *c
	}
	past := metav1.NewTime(time.Now().Add(-time.Hour))
	backdate := func() {
		m.podResizeConditions[podUID].PodResizeInProgress.LastTransitionTime = past
	}

	updated, started := m.SetPodResizeInProgressCondition(podUID, "", "", 1)
	assert.True(t, updated, "created")
	assert.True(t, started, "a new condition starts a resize")

	backdate()
	updated, started = m.SetPodResizeInProgressCondition(podUID, "", "", 1)
	assert.False(t, updated, "unchanged")
	assert.False(t, started, "same generation")
	assert.Equal(t, past, condition().LastTransitionTime, "the same resize keeps the transition time")

	updated, started = m.SetPodResizeInProgressCondition(podUID, v1.PodReasonError, "failed", 1)
	assert.True(t, updated, "error set")
	assert.False(t, started, "same generation")

	updated, started = m.SetPodResizeInProgressCondition(podUID, "", "", 1)
	assert.False(t, updated, "the error of the same resize is kept")
	assert.False(t, started)
	assert.Equal(t, v1.PodReasonError, condition().Reason)
	assert.Equal(t, "failed", condition().Message)

	backdate()
	updated, started = m.SetPodResizeInProgressCondition(podUID, "", "", 2)
	assert.True(t, updated, "new generation")
	assert.True(t, started, "a new generation starts a resize")
	assert.Empty(t, condition().Reason, "a new resize resets the error")
	assert.Empty(t, condition().Message)
	assert.Equal(t, int64(2), condition().ObservedGeneration)

	updated, started = m.SetPodResizeInProgressCondition(podUID, v1.PodReasonError, "failed again", 3)
	assert.True(t, updated)
	assert.True(t, started, "an error for a new generation starts a resize too")
	assert.Equal(t, v1.PodReasonError, condition().Reason)
	assert.Equal(t, int64(3), condition().ObservedGeneration)

	updated, started = m.SetPodResizeInProgressCondition(podUID, "", "", 4)
	assert.True(t, updated)
	assert.True(t, started)
	backdate()
	updated, started = m.SetPodResizeInProgressCondition(podUID, v1.PodReasonError, "stale", 3)
	assert.False(t, updated, "an update for an older generation is ignored")
	assert.False(t, started)
	assert.Empty(t, condition().Reason)
	assert.Equal(t, int64(4), condition().ObservedGeneration)

	updated, started = m.SetPodResizeInProgressCondition(podUID, "", "", 0)
	assert.False(t, updated, "an update for an unknown generation applies to the resize in progress")
	assert.False(t, started, "an unknown generation doesn't start a resize")
	assert.Equal(t, past, condition().LastTransitionTime)
	assert.Equal(t, int64(4), condition().ObservedGeneration)

	updated, started = m.SetPodResizeInProgressCondition(podUID, v1.PodReasonError, "unknown", 0)
	assert.True(t, updated, "an update for an unknown generation applies to the resize in progress")
	assert.False(t, started, "an unknown generation doesn't start a resize")
	assert.Equal(t, "unknown", condition().Message)
	assert.Equal(t, int64(4), condition().ObservedGeneration)

	_, cleared := m.ClearPodResizeInProgressCondition(podUID, 3)
	assert.False(t, cleared, "a clear for an older generation is ignored")
	generation, cleared := m.ClearPodResizeInProgressCondition(podUID, 0)
	assert.True(t, cleared, "a clear for an unknown generation clears the condition")
	assert.Equal(t, int64(4), generation)

	updated, started = m.SetPodResizeInProgressCondition(podUID, "", "", 0)
	assert.True(t, updated, "created")
	assert.True(t, started)
	assert.Equal(t, int64(0), condition().ObservedGeneration)

	backdate()
	updated, started = m.SetPodResizeInProgressCondition(podUID, "", "", 5)
	assert.True(t, updated)
	assert.True(t, started)
	assert.True(t, condition().LastTransitionTime.After(past.Time), "a new resize resets the transition time")
	_, cleared = m.ClearPodResizeInProgressCondition(podUID, 6)
	assert.True(t, cleared, "a clear for a newer generation clears the condition")
}

func TestPodResizeConditions(t *testing.T) {
	m := NewManager(&fake.Clientset{}, kubepod.NewBasicPodManager(), &statustest.FakePodDeletionSafetyProvider{}, util.NewPodStartupLatencyTracker())
	podUID := types.UID("12345")

	testCases := []struct {
		name                          string
		updateFunc                    func(types.UID) bool
		expected                      []*v1.PodCondition
		expectedUpdateFuncReturnVal   bool
		expectedIsPodResizeDeferred   bool
		expectedIsPodResizeInfeasible bool
	}{
		{
			name:       "initial empty conditions",
			updateFunc: nil,
			expected:   nil,
		},
		{
			name: "set pod resize in progress condition with reason and message",
			updateFunc: func(podUID types.UID) bool {
				b, _ := m.SetPodResizeInProgressCondition(podUID, "some-reason", "some-message", 1)
				return b
			},
			expectedUpdateFuncReturnVal: true,
			expected: []*v1.PodCondition{
				{
					Type:               v1.PodResizeInProgress,
					Status:             v1.ConditionTrue,
					Reason:             "some-reason",
					Message:            "some-message",
					ObservedGeneration: 1,
				},
			},
		},
		{
			name: "set pod resize in progress condition without reason and message",
			updateFunc: func(podUID types.UID) bool {
				b, _ := m.SetPodResizeInProgressCondition(podUID, "", "", 1)
				return b
			},
			expectedUpdateFuncReturnVal: false,
			expected: []*v1.PodCondition{
				{
					Type:               v1.PodResizeInProgress,
					Status:             v1.ConditionTrue,
					Reason:             "some-reason",
					Message:            "some-message",
					ObservedGeneration: 1,
				},
			},
		},
		{
			name: "set pod resize in progress condition with a new observedGeneration resets reason and message",
			updateFunc: func(podUID types.UID) bool {
				b, _ := m.SetPodResizeInProgressCondition(podUID, "", "", 2)
				return b
			},
			expectedUpdateFuncReturnVal: true,
			expected: []*v1.PodCondition{
				{
					Type:               v1.PodResizeInProgress,
					Status:             v1.ConditionTrue,
					ObservedGeneration: 2,
				},
			},
		},
		{
			name: "clear the pod resize in progress condition and set a new one",
			updateFunc: func(podUID types.UID) bool {
				m.ClearPodResizeInProgressCondition(podUID, 0)
				// Set a new condition with a different observedGeneration
				b, _ := m.SetPodResizeInProgressCondition(podUID, "", "", 2)
				return b
			},
			expectedUpdateFuncReturnVal: true,
			expected: []*v1.PodCondition{
				{
					Type:               v1.PodResizeInProgress,
					Status:             v1.ConditionTrue,
					ObservedGeneration: 2,
				},
			},
		},
		{
			name: "set pod resize pending condition to deferred with message",
			updateFunc: func(podUID types.UID) bool {
				return m.SetPodResizePendingCondition(podUID, "some-reason", "some-message", 1)
			},
			expectedUpdateFuncReturnVal: true,
			expected: []*v1.PodCondition{
				{
					Type:               v1.PodResizePending,
					Status:             v1.ConditionTrue,
					Reason:             v1.PodReasonDeferred,
					Message:            "some-message",
					ObservedGeneration: 1,
				},
				{
					Type:               v1.PodResizeInProgress,
					Status:             v1.ConditionTrue,
					ObservedGeneration: 2,
				},
			},
			expectedIsPodResizeDeferred: true,
		},
		{
			name: "change the deferred message",
			updateFunc: func(podUID types.UID) bool {
				return m.SetPodResizePendingCondition(podUID, v1.PodReasonDeferred, "some-other-message", 1)
			},
			expectedUpdateFuncReturnVal: false,
			expected: []*v1.PodCondition{
				{
					Type:               v1.PodResizePending,
					Status:             v1.ConditionTrue,
					Reason:             v1.PodReasonDeferred,
					Message:            "some-other-message",
					ObservedGeneration: 1,
				},
				{
					Type:               v1.PodResizeInProgress,
					Status:             v1.ConditionTrue,
					ObservedGeneration: 2,
				},
			},
			expectedIsPodResizeDeferred: true,
		},
		{
			name: "set pod resize pending condition to infeasible with message",
			updateFunc: func(podUID types.UID) bool {
				return m.SetPodResizePendingCondition(podUID, v1.PodReasonInfeasible, "some-message", 3)
			},
			expectedUpdateFuncReturnVal: true,
			expected: []*v1.PodCondition{
				{
					Type:               v1.PodResizePending,
					Status:             v1.ConditionTrue,
					Reason:             v1.PodReasonInfeasible,
					Message:            "some-message",
					ObservedGeneration: 3,
				},
				{
					Type:               v1.PodResizeInProgress,
					Status:             v1.ConditionTrue,
					ObservedGeneration: 2,
				},
			},
			expectedIsPodResizeInfeasible: true,
		},
		{
			name: "clear pod resize in progress condition",
			updateFunc: func(podUID types.UID) bool {
				_, b := m.ClearPodResizeInProgressCondition(podUID, 0)
				return b
			},
			expectedUpdateFuncReturnVal: true,
			expected: []*v1.PodCondition{
				{
					Type:               v1.PodResizePending,
					Status:             v1.ConditionTrue,
					Reason:             v1.PodReasonInfeasible,
					Message:            "some-message",
					ObservedGeneration: 3,
				},
			},
			expectedIsPodResizeInfeasible: true,
		},
		{
			name: "clear pod resize pending condition",
			updateFunc: func(podUID types.UID) bool {
				m.ClearPodResizePendingCondition(podUID, metrics.DeferredResizeResolutionAccepted)
				return false
			},
			expected: nil,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			if tc.updateFunc != nil {
				require.Equal(t, tc.expectedUpdateFuncReturnVal, tc.updateFunc(podUID))
			}
			resizeConditions := m.GetPodResizeConditions(podUID)
			if tc.expected == nil {
				require.Nil(t, resizeConditions)
			} else {
				// ignore the last probe and transition times
				for _, c := range resizeConditions {
					c.LastProbeTime = metav1.Time{}
					c.LastTransitionTime = metav1.Time{}
				}
				require.Equal(t, tc.expected, resizeConditions)
			}
			require.Equal(t, tc.expectedIsPodResizeDeferred, m.IsPodResizeDeferred(podUID))
			require.Equal(t, tc.expectedIsPodResizeInfeasible, m.IsPodResizeInfeasible(podUID))
		})
	}
}

func TestClearPodResizeInProgressCondition(t *testing.T) {
	m := NewManager(&fake.Clientset{}, kubepod.NewBasicPodManager(), &statustest.FakePodDeletionSafetyProvider{}, util.NewPodStartupLatencyTracker())
	podUID := types.UID("12345")

	testCases := []struct {
		name               string
		existingConditions podResizeConditions
		expectedConditions []*v1.PodCondition
		expectedGeneration int64
		expectedBool       bool
	}{
		{
			name:               "no existing conditions",
			expectedGeneration: 0,
			expectedBool:       false,
		},
		{
			name: "existing pod resize in progress condition",
			existingConditions: podResizeConditions{
				PodResizeInProgress: &v1.PodCondition{
					Type:               v1.PodResizeInProgress,
					Status:             v1.ConditionTrue,
					ObservedGeneration: 1,
				},
			},
			expectedGeneration: 1,
			expectedBool:       true,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			m.(*manager).podResizeConditions[podUID] = tc.existingConditions
			gen, b := m.ClearPodResizeInProgressCondition(podUID, 0)
			assert.Equal(t, tc.expectedGeneration, gen)
			assert.Equal(t, tc.expectedBool, b)
			resizeConditions := m.GetPodResizeConditions(podUID)
			if tc.expectedConditions == nil {
				require.Nil(t, resizeConditions)
			} else {
				// ignore the last probe and transition times
				for _, c := range resizeConditions {
					c.LastProbeTime = metav1.Time{}
					c.LastTransitionTime = metav1.Time{}
				}
				require.Equal(t, tc.expectedConditions, resizeConditions)
			}
		})
	}
}

func TestRecordInProgressResizeCount(t *testing.T) {
	metrics.Register()

	for _, tc := range []struct {
		name               string
		existingConditions map[types.UID]podResizeConditions
		expected           int
	}{
		{
			name:               "no pods",
			existingConditions: make(map[types.UID]podResizeConditions),
		},
		{
			name: "one pod, no resize status",
			existingConditions: map[types.UID]podResizeConditions{
				"test-pod": {},
			},
		},
		{
			name: "no pods in progress, one pending",
			existingConditions: map[types.UID]podResizeConditions{
				"test-pod": {
					PodResizePending: &v1.PodCondition{
						Type:   v1.PodResizePending,
						Status: v1.ConditionTrue,
					},
				},
			},
		},
		{
			name: "one pod in progress",
			existingConditions: map[types.UID]podResizeConditions{
				"test-pod": {
					PodResizeInProgress: &v1.PodCondition{
						Type:   v1.PodResizeInProgress,
						Status: v1.ConditionTrue,
					},
				},
			},
			expected: 1,
		},
		{
			name: "two pods in progress (one with error)",
			existingConditions: map[types.UID]podResizeConditions{
				"test-pod": {
					PodResizeInProgress: &v1.PodCondition{
						Type:   v1.PodResizeInProgress,
						Status: v1.ConditionTrue,
					},
				},
				"test-pod-2": {
					PodResizeInProgress: &v1.PodCondition{
						Type:    v1.PodResizeInProgress,
						Status:  v1.ConditionTrue,
						Reason:  v1.PodReasonError,
						Message: "some error",
					},
				},
			},
			expected: 2,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			manager := newTestManager(&fake.Clientset{})
			manager.podResizeConditions = tc.existingConditions
			manager.recordInProgressResizeCount()
			expectedFormat := `
				# HELP kubelet_pod_in_progress_resizes [ALPHA] Number of in-progress resizes for pods.
				# TYPE kubelet_pod_in_progress_resizes gauge
				kubelet_pod_in_progress_resizes %d
			`
			expected := fmt.Sprintf(expectedFormat, tc.expected)
			require.NoError(t, testutil.GatherAndCompare(
				legacyregistry.DefaultGatherer, strings.NewReader(expected), "kubelet_pod_in_progress_resizes",
			))
		})
	}
}

func TestRecordPendingResizesCount(t *testing.T) {
	metrics.Register()
	int32Ptr := func(val int32) *int32 { return &val }

	for _, tc := range []struct {
		name               string
		existingPods       []*v1.Pod
		existingConditions map[types.UID]podResizeConditions
		expected           string
	}{
		{
			name: "one pod, no resize status",
			existingConditions: map[types.UID]podResizeConditions{
				"test-pod": {},
			},
		},
		{
			name: "one pod in progress",
			existingConditions: map[types.UID]podResizeConditions{
				"test-pod": {
					PodResizeInProgress: &v1.PodCondition{
						Type:   v1.PodResizeInProgress,
						Status: v1.ConditionTrue,
					},
				},
			},
			expected: "",
		},
		{
			name: "one pod deferred",
			existingPods: []*v1.Pod{
				{ObjectMeta: metav1.ObjectMeta{Name: "test-pod", UID: "test-pod"}},
			},
			existingConditions: map[types.UID]podResizeConditions{
				"test-pod": {
					PodResizePending: &v1.PodCondition{
						Type:    v1.PodResizePending,
						Status:  v1.ConditionTrue,
						Reason:  v1.PodReasonDeferred,
						Message: "some-message",
					},
				},
			},
			expected: `
			    # HELP kubelet_pod_pending_resizes [ALPHA] Number of pending resizes for pods. Label 'priority_bucket' classifies the pod priority (system-critical: >=2000000000, high: 100000..1999999999, medium: 1..99999, normal: 0/default, low: -999..-1, very-low: <=-1000, unknown: nil pod). Label 'reason' describes the state (deferred, infeasible).
				# TYPE kubelet_pod_pending_resizes gauge
				kubelet_pod_pending_resizes{priority_bucket="normal",reason="deferred"} 1
			`,
		},
		{
			name: "2 pods infeasible, each with a different reason",
			existingPods: []*v1.Pod{
				{ObjectMeta: metav1.ObjectMeta{Name: "test-pod-1", UID: "test-pod-1"}},
				{ObjectMeta: metav1.ObjectMeta{Name: "test-pod-2", UID: "test-pod-2"}},
			},
			existingConditions: map[types.UID]podResizeConditions{
				"test-pod-1": {
					PodResizePending: &v1.PodCondition{
						Type:    v1.PodResizePending,
						Status:  v1.ConditionTrue,
						Reason:  v1.PodReasonInfeasible,
						Message: "some-reason-1",
					},
				},
				"test-pod-2": {
					PodResizePending: &v1.PodCondition{
						Type:    v1.PodResizePending,
						Status:  v1.ConditionTrue,
						Reason:  v1.PodReasonInfeasible,
						Message: "some-reason-2",
					},
				},
			},
			expected: `
			    # HELP kubelet_pod_pending_resizes [ALPHA] Number of pending resizes for pods. Label 'priority_bucket' classifies the pod priority (system-critical: >=2000000000, high: 100000..1999999999, medium: 1..99999, normal: 0/default, low: -999..-1, very-low: <=-1000, unknown: nil pod). Label 'reason' describes the state (deferred, infeasible).
				# TYPE kubelet_pod_pending_resizes gauge
				kubelet_pod_pending_resizes{priority_bucket="normal",reason="infeasible"} 2
			`,
		},
		{
			name: "one deferred, one infeasible",
			existingPods: []*v1.Pod{
				{ObjectMeta: metav1.ObjectMeta{Name: "test-pod-1", UID: "test-pod-1"}},
				{ObjectMeta: metav1.ObjectMeta{Name: "test-pod-2", UID: "test-pod-2"}},
			},
			existingConditions: map[types.UID]podResizeConditions{
				"test-pod-1": {
					PodResizePending: &v1.PodCondition{
						Type:    v1.PodResizePending,
						Status:  v1.ConditionTrue,
						Reason:  v1.PodReasonInfeasible,
						Message: "some-reason-1",
					},
				},
				"test-pod-2": {
					PodResizePending: &v1.PodCondition{
						Type:    v1.PodResizePending,
						Status:  v1.ConditionTrue,
						Reason:  v1.PodReasonDeferred,
						Message: "some-reason-2",
					},
				},
			},
			expected: `
			    # HELP kubelet_pod_pending_resizes [ALPHA] Number of pending resizes for pods. Label 'priority_bucket' classifies the pod priority (system-critical: >=2000000000, high: 100000..1999999999, medium: 1..99999, normal: 0/default, low: -999..-1, very-low: <=-1000, unknown: nil pod). Label 'reason' describes the state (deferred, infeasible).
				# TYPE kubelet_pod_pending_resizes gauge
				kubelet_pod_pending_resizes{priority_bucket="normal",reason="deferred"} 1
				kubelet_pod_pending_resizes{priority_bucket="normal",reason="infeasible"} 1
			`,
		},
		{
			name: "multiple pods with different priority classes",
			existingPods: []*v1.Pod{
				{
					ObjectMeta: metav1.ObjectMeta{Name: "pod-sys", UID: "sys-uid"},
					Spec:       v1.PodSpec{Priority: int32Ptr(2000000000)},
				},
				{
					ObjectMeta: metav1.ObjectMeta{Name: "pod-high", UID: "high-uid"},
					Spec:       v1.PodSpec{Priority: int32Ptr(100000)},
				},
				{
					ObjectMeta: metav1.ObjectMeta{Name: "pod-med", UID: "med-uid"},
					Spec:       v1.PodSpec{Priority: int32Ptr(5000)},
				},
				{
					ObjectMeta: metav1.ObjectMeta{Name: "pod-low", UID: "low-uid"},
					Spec:       v1.PodSpec{Priority: int32Ptr(-500)},
				},
				{
					ObjectMeta: metav1.ObjectMeta{Name: "pod-vlow", UID: "vlow-uid"},
					Spec:       v1.PodSpec{Priority: int32Ptr(-1500)},
				},
			},
			existingConditions: map[types.UID]podResizeConditions{
				"sys-uid": {
					PodResizePending: &v1.PodCondition{
						Type:   v1.PodResizePending,
						Status: v1.ConditionTrue,
						Reason: v1.PodReasonDeferred,
					},
				},
				"high-uid": {
					PodResizePending: &v1.PodCondition{
						Type:   v1.PodResizePending,
						Status: v1.ConditionTrue,
						Reason: v1.PodReasonDeferred,
					},
				},
				"med-uid": {
					PodResizePending: &v1.PodCondition{
						Type:   v1.PodResizePending,
						Status: v1.ConditionTrue,
						Reason: v1.PodReasonInfeasible,
					},
				},
				"low-uid": {
					PodResizePending: &v1.PodCondition{
						Type:   v1.PodResizePending,
						Status: v1.ConditionTrue,
						Reason: v1.PodReasonDeferred,
					},
				},
				"vlow-uid": {
					PodResizePending: &v1.PodCondition{
						Type:   v1.PodResizePending,
						Status: v1.ConditionTrue,
						Reason: v1.PodReasonInfeasible,
					},
				},
			},
			expected: `
			    # HELP kubelet_pod_pending_resizes [ALPHA] Number of pending resizes for pods. Label 'priority_bucket' classifies the pod priority (system-critical: >=2000000000, high: 100000..1999999999, medium: 1..99999, normal: 0/default, low: -999..-1, very-low: <=-1000, unknown: nil pod). Label 'reason' describes the state (deferred, infeasible).
				# TYPE kubelet_pod_pending_resizes gauge
				kubelet_pod_pending_resizes{priority_bucket="high",reason="deferred"} 1
				kubelet_pod_pending_resizes{priority_bucket="low",reason="deferred"} 1
				kubelet_pod_pending_resizes{priority_bucket="medium",reason="infeasible"} 1
				kubelet_pod_pending_resizes{priority_bucket="system-critical",reason="deferred"} 1
				kubelet_pod_pending_resizes{priority_bucket="very-low",reason="infeasible"} 1
			`,
		},
		{
			name:               "no pods",
			existingConditions: make(map[types.UID]podResizeConditions),
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			manager := newTestManager(&fake.Clientset{})
			for _, p := range tc.existingPods {
				manager.podManager.(mutablePodManager).AddPod(p)
			}
			manager.podResizeConditions = tc.existingConditions
			manager.observePendingResizeCount()

			require.NoError(t, testutil.GatherAndCompare(
				legacyregistry.DefaultGatherer, strings.NewReader(tc.expected), "kubelet_pod_pending_resizes",
			))
		})
	}
}

func TestBackfillPodResizeConditions(t *testing.T) {
	metrics.Register()

	pods := []*v1.Pod{
		{
			ObjectMeta: metav1.ObjectMeta{
				UID: "pod-in-progress",
			},
			Status: v1.PodStatus{
				Conditions: []v1.PodCondition{
					{
						Type:               v1.PodResizeInProgress,
						Status:             v1.ConditionTrue,
						ObservedGeneration: 1,
					},
				},
			},
		},
		{
			ObjectMeta: metav1.ObjectMeta{
				UID: "pod-in-progress-with-error",
			},
			Status: v1.PodStatus{
				Conditions: []v1.PodCondition{
					{
						Type:               v1.PodResizeInProgress,
						Status:             v1.ConditionTrue,
						ObservedGeneration: 1,
						Reason:             v1.PodReasonError,
						Message:            "error-message",
					},
				},
			},
		},
		{
			ObjectMeta: metav1.ObjectMeta{
				UID: "pod-in-progress-and-pending",
			},
			Status: v1.PodStatus{
				Conditions: []v1.PodCondition{
					{
						Type:               v1.PodResizeInProgress,
						Status:             v1.ConditionTrue,
						ObservedGeneration: 1,
					},
					{
						Type:               v1.PodResizePending,
						Status:             v1.ConditionTrue,
						ObservedGeneration: 1,
						Reason:             v1.PodReasonDeferred,
						Message:            "error-message",
					},
				},
			},
		},
		{
			ObjectMeta: metav1.ObjectMeta{
				UID: "pod-pending",
			},
			Status: v1.PodStatus{
				Conditions: []v1.PodCondition{
					{
						Type:               v1.PodResizePending,
						Status:             v1.ConditionTrue,
						ObservedGeneration: 1,
						Reason:             v1.PodReasonInfeasible,
						Message:            "error-message",
					},
				},
			},
		},
		{
			ObjectMeta: metav1.ObjectMeta{
				UID: "pod-no-resize-conditions",
			},
			Status: v1.PodStatus{
				Conditions: []v1.PodCondition{
					{
						Type:   v1.PodScheduled,
						Status: v1.ConditionTrue,
					},
				},
			},
		},
	}

	manager := newTestManager(&fake.Clientset{})
	for _, p := range pods {
		manager.podManager.(mutablePodManager).AddPod(p)
	}
	manager.BackfillPodResizeConditions(pods)
	actualResizeConditions := manager.podResizeConditions
	expectedResizeConditions := map[types.UID]podResizeConditions{
		"pod-in-progress": {
			PodResizeInProgress: &v1.PodCondition{
				Type:               v1.PodResizeInProgress,
				Status:             v1.ConditionTrue,
				ObservedGeneration: 1,
			},
		},
		"pod-in-progress-with-error": {
			PodResizeInProgress: &v1.PodCondition{
				Type:               v1.PodResizeInProgress,
				Status:             v1.ConditionTrue,
				ObservedGeneration: 1,
				Reason:             v1.PodReasonError,
				Message:            "error-message",
			},
		},
		"pod-in-progress-and-pending": {
			PodResizeInProgress: &v1.PodCondition{
				Type:               v1.PodResizeInProgress,
				Status:             v1.ConditionTrue,
				ObservedGeneration: 1,
			},
			PodResizePending: &v1.PodCondition{
				Type:               v1.PodResizePending,
				Status:             v1.ConditionTrue,
				ObservedGeneration: 1,
				Reason:             v1.PodReasonDeferred,
				Message:            "error-message",
			},
		},
		"pod-pending": {
			PodResizePending: &v1.PodCondition{
				Type:               v1.PodResizePending,
				Status:             v1.ConditionTrue,
				ObservedGeneration: 1,
				Reason:             v1.PodReasonInfeasible,
				Message:            "error-message",
			},
		},
	}

	for _, c := range actualResizeConditions {
		// ignore lastProbeTime and lastTransitionTime
		if c.PodResizeInProgress != nil {
			c.PodResizeInProgress.LastProbeTime = metav1.Time{}
			c.PodResizeInProgress.LastTransitionTime = metav1.Time{}
		}
		if c.PodResizePending != nil {
			c.PodResizePending.LastProbeTime = metav1.Time{}
			c.PodResizePending.LastTransitionTime = metav1.Time{}
		}
	}

	require.Equal(t, expectedResizeConditions, actualResizeConditions)

	expectedMetrics := `
		# HELP kubelet_pod_pending_resizes [ALPHA] Number of pending resizes for pods. Label 'priority_bucket' classifies the pod priority (system-critical: >=2000000000, high: 100000..1999999999, medium: 1..99999, normal: 0/default, low: -999..-1, very-low: <=-1000, unknown: nil pod). Label 'reason' describes the state (deferred, infeasible).
		# TYPE kubelet_pod_pending_resizes gauge
		kubelet_pod_pending_resizes{priority_bucket="normal",reason="deferred"} 1
		kubelet_pod_pending_resizes{priority_bucket="normal",reason="infeasible"} 1
	`
	require.NoError(t, testutil.GatherAndCompare(
		legacyregistry.DefaultGatherer, strings.NewReader(expectedMetrics), "kubelet_pod_pending_resizes",
	))

	expectedMetrics = `
		# HELP kubelet_pod_in_progress_resizes [ALPHA] Number of in-progress resizes for pods.
		# TYPE kubelet_pod_in_progress_resizes gauge
		kubelet_pod_in_progress_resizes 3
	`
	require.NoError(t, testutil.GatherAndCompare(
		legacyregistry.DefaultGatherer, strings.NewReader(expectedMetrics), "kubelet_pod_in_progress_resizes",
	))

}

func statusEqual(left, right v1.PodStatus) bool {
	left.Conditions = nil
	right.Conditions = nil
	return reflect.DeepEqual(left, right)
}

func conditionsEqual(left, right []v1.PodCondition) bool {
	if len(left) != len(right) {
		return false
	}

	for _, l := range left {
		found := false
		for _, r := range right {
			if l.Type == r.Type {
				found = true
				if l.Status != r.Status || l.Reason != r.Reason {
					return false
				}
			}
		}
		if !found {
			return false
		}
	}
	return true
}

func getPodStatus() v1.PodStatus {
	return v1.PodStatus{
		Phase: v1.PodRunning,
		Conditions: []v1.PodCondition{
			{
				Type:   v1.PodReady,
				Status: v1.ConditionTrue,
			},
			{
				Type:   v1.PodScheduled,
				Status: v1.ConditionTrue,
			},
		},
		Message: "Message",
	}
}

func TestPodDeferredResizeDurationSeconds(t *testing.T) {
	metrics.Register()
	int32Ptr := func(val int32) *int32 { return &val }

	testCases := []struct {
		name               string
		podUID             types.UID
		priority           *int32
		conditionReason    string
		action             string // "clear", "delete", "orphan"
		resolution         metrics.DeferredResizeResolution
		expectedResolution metrics.DeferredResizeResolution
		expectedPriority   metrics.PriorityBucket
		expectedCount      int
		podMissing         bool
	}{
		{
			name:               "no condition present - no metric emitted",
			podUID:             "pod-no-cond",
			priority:           int32Ptr(0),
			conditionReason:    "",
			action:             "clear",
			resolution:         metrics.DeferredResizeResolutionAccepted,
			expectedResolution: metrics.DeferredResizeResolutionAccepted,
			expectedPriority:   metrics.PriorityBucketNormal,
			expectedCount:      0,
		},
		{
			name:               "infeasible condition - no metric emitted",
			podUID:             "pod-infeasible",
			priority:           int32Ptr(0),
			conditionReason:    v1.PodReasonInfeasible,
			action:             "clear",
			resolution:         metrics.DeferredResizeResolutionAccepted,
			expectedResolution: metrics.DeferredResizeResolutionAccepted,
			expectedPriority:   metrics.PriorityBucketNormal,
			expectedCount:      0,
		},
		{
			name:               "deferred condition cleared as accepted",
			podUID:             "pod-accepted",
			priority:           int32Ptr(100000),
			conditionReason:    v1.PodReasonDeferred,
			action:             "clear",
			resolution:         metrics.DeferredResizeResolutionAccepted,
			expectedResolution: metrics.DeferredResizeResolutionAccepted,
			expectedPriority:   metrics.PriorityBucketHigh,
			expectedCount:      1,
		},
		{
			name:               "deferred condition cleared as reverted",
			podUID:             "pod-reverted",
			priority:           int32Ptr(-500),
			conditionReason:    v1.PodReasonDeferred,
			action:             "clear",
			resolution:         metrics.DeferredResizeResolutionReverted,
			expectedResolution: metrics.DeferredResizeResolutionReverted,
			expectedPriority:   metrics.PriorityBucketLow,
			expectedCount:      1,
		},
		{
			name:               "deferred condition removed via DeletePodStatus as terminated",
			podUID:             "pod-deleted",
			priority:           int32Ptr(2000000000),
			conditionReason:    v1.PodReasonDeferred,
			action:             "delete",
			expectedResolution: metrics.DeferredResizeResolutionTerminated,
			expectedPriority:   metrics.PriorityBucketSystemCritical,
			expectedCount:      1,
		},
		{
			name:               "deferred condition removed via RemoveOrphanedStatuses as terminated",
			podUID:             "pod-orphaned",
			priority:           int32Ptr(-1500),
			conditionReason:    v1.PodReasonDeferred,
			action:             "orphan",
			expectedResolution: metrics.DeferredResizeResolutionTerminated,
			expectedPriority:   metrics.PriorityBucketVeryLow,
			expectedCount:      1,
		},
		{
			name:               "deferred condition removed via DeletePodStatus as terminated with missing pod (unknown priority)",
			podUID:             "pod-deleted-missing",
			priority:           int32Ptr(0), // Doesn't matter because pod is missing
			conditionReason:    v1.PodReasonDeferred,
			action:             "delete",
			expectedResolution: metrics.DeferredResizeResolutionTerminated,
			expectedPriority:   metrics.PriorityBucketUnknown,
			expectedCount:      1,
			podMissing:         true,
		},
		{
			name:               "deferred condition removed via RemoveOrphanedStatuses as terminated with missing pod (unknown priority)",
			podUID:             "pod-orphaned-missing",
			priority:           int32Ptr(0), // Doesn't matter because pod is missing
			conditionReason:    v1.PodReasonDeferred,
			action:             "orphan",
			expectedResolution: metrics.DeferredResizeResolutionTerminated,
			expectedPriority:   metrics.PriorityBucketUnknown,
			expectedCount:      1,
			podMissing:         true,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			metrics.PodDeferredResizeDurationSeconds.Reset()
			manager := newTestManager(&fake.Clientset{})
			pod := &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{Name: string(tc.podUID), UID: tc.podUID},
				Spec:       v1.PodSpec{Priority: tc.priority},
			}
			if !tc.podMissing {
				manager.podManager.(mutablePodManager).AddPod(pod)
			}

			if tc.conditionReason != "" {
				manager.podResizeConditions[tc.podUID] = podResizeConditions{
					PodResizePending: &v1.PodCondition{
						Type:               v1.PodResizePending,
						Status:             v1.ConditionTrue,
						Reason:             tc.conditionReason,
						LastTransitionTime: metav1.Time{Time: time.Now().Add(-30 * time.Second)},
					},
				}
			}
			if tc.action == "delete" || tc.action == "orphan" {
				manager.podStatuses[tc.podUID] = versionedPodStatus{
					status: v1.PodStatus{Phase: v1.PodRunning},
				}
			}

			switch tc.action {
			case "clear":
				manager.ClearPodResizePendingCondition(tc.podUID, tc.resolution)
			case "delete":
				manager.deletePodStatus(tc.podUID)
			case "orphan":
				manager.RemoveOrphanedStatuses(klog.Background(), map[types.UID]bool{})
			}

			count, err := testutil.GetHistogramMetricCount(
				metrics.PodDeferredResizeDurationSeconds.WithLabelValues(string(tc.expectedResolution), string(tc.expectedPriority)),
			)
			if tc.expectedCount == 0 && err != nil {
				count = 0
			}
			require.Equal(t, uint64(tc.expectedCount), count)
		})
	}
}

// The eviction status set while the containers may still be running is not
// published as terminal; once the containers have stopped, the terminal
// status (as generateAPIPodStatus regenerates it from the stopped containers)
// is published with the Failed phase, the eviction reason and the original
// message, even though the container exited 0.
func TestSyncBatch_EvictionPublishedAfterCleanExit(t *testing.T) {
	logger, ctx := ktesting.NewTestContext(t)
	pod := getTestPod()
	pod.Status = v1.PodStatus{Phase: v1.PodRunning}
	client := fake.NewSimpleClientset(pod)
	podManager := kubepod.NewBasicPodManager()
	podManager.(mutablePodManager).AddPod(pod)
	deletionSafety := &statustest.FakePodDeletionSafetyProvider{HasRunning: true}
	syncer := NewManager(client, podManager, deletionSafety, util.NewPodStartupLatencyTracker()).(*manager)

	apiPod := func() *v1.Pod {
		got, err := client.CoreV1().Pods(pod.Namespace).Get(ctx, pod.Name, metav1.GetOptions{})
		require.NoError(t, err)
		return got
	}
	const message = "Pod ephemeral local storage usage exceeds the total limit of containers 1Gi."
	evicting := v1.PodStatus{
		Phase:             v1.PodFailed,
		Reason:            "Evicted",
		Message:           message,
		ContainerStatuses: []v1.ContainerStatus{{Name: "bar", State: v1.ContainerState{Running: &v1.ContainerStateRunning{}}}},
	}
	syncer.SetPodStatus(logger, pod, evicting)
	syncer.syncBatch(ctx, true)
	published := apiPod()
	assert.Equal(t, v1.PodRunning, published.Status.Phase, "the terminal phase must be withheld while containers may run")
	assert.Empty(t, published.Status.Reason)
	assert.Empty(t, published.Status.Message)

	deletionSafety.HasRunning = false
	terminal := v1.PodStatus{
		Phase:             v1.PodFailed,
		Reason:            "Evicted",
		Message:           message,
		ContainerStatuses: []v1.ContainerStatus{{Name: "bar", State: v1.ContainerState{Terminated: &v1.ContainerStateTerminated{ExitCode: 0}}}},
	}
	syncer.SetPodStatus(logger, pod, terminal)
	syncer.syncBatch(ctx, true)
	published = apiPod()
	assert.Equal(t, v1.PodFailed, published.Status.Phase)
	assert.Equal(t, "Evicted", published.Status.Reason)
	assert.Equal(t, message, published.Status.Message)
	require.Len(t, published.Status.ContainerStatuses, 1)
	require.NotNil(t, published.Status.ContainerStatuses[0].State.Terminated)
	assert.Equal(t, int32(0), published.Status.ContainerStatuses[0].State.Terminated.ExitCode)
}

func TestMergePodStatusSchedulerEvaluationCompleted(t *testing.T) {
	testCases := []struct {
		desc           string
		featureEnabled bool
		reason         string
		dropSEC        bool
		deferred       bool
		expectSEC      bool
	}{
		{desc: "removed when the resize was re-evaluated due to insufficient resources", featureEnabled: true, reason: v1.PodReasonDeferredPodResize, dropSEC: true, deferred: true},
		{desc: "kept while the resize is deferred", featureEnabled: true, reason: v1.PodReasonDeferredPodResize, deferred: true, expectSEC: true},
		{desc: "removed when the resize is not deferred", featureEnabled: true, reason: v1.PodReasonDeferredPodResize},
		{desc: "kept when reason is not DeferredPodResize", featureEnabled: true, reason: "Other", dropSEC: true, deferred: true, expectSEC: true},
		{desc: "kept when the feature is disabled", reason: v1.PodReasonDeferredPodResize, dropSEC: true, expectSEC: true},
	}
	for _, tc := range testCases {
		t.Run(tc.desc, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodVerticalScalingSchedulerPreemption, tc.featureEnabled)

			oldPodStatus := getPodStatus()
			oldPodStatus.Conditions = append(oldPodStatus.Conditions, v1.PodCondition{Type: v1.SchedulerEvaluationCompleted, Status: v1.ConditionTrue, Reason: tc.reason})
			pod := getTestPod()
			pod.Status = oldPodStatus
			m := newTestManager(fake.NewSimpleClientset())
			m.podManager.(mutablePodManager).AddPod(pod)
			if tc.deferred {
				m.SetPodResizePendingCondition(pod.UID, v1.PodReasonDeferred, "", pod.Generation)
				if tc.dropSEC {
					m.ClearSchedulerEvaluationCompletedCondition(pod.UID)
				}
			}

			merged := mergePodStatus(pod, oldPodStatus, getPodStatus(), false, m.getClearSchedEvalCond(pod.UID))

			_, cond := podutil.GetPodCondition(&merged, v1.SchedulerEvaluationCompleted)
			assert.Equal(t, tc.expectSEC, cond != nil)
		})
	}
}

func TestSchedulerEvaluationCompletedRemoval(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodVerticalScalingSchedulerPreemption, true)

	deferred := v1.PodCondition{Type: v1.PodResizePending, Status: v1.ConditionTrue, Reason: v1.PodReasonDeferred, Message: "insufficient cpu"}
	sec := v1.PodCondition{Type: v1.SchedulerEvaluationCompleted, Status: v1.ConditionTrue, Reason: v1.PodReasonDeferredPodResize}
	hasSEC := func(t *testing.T, ctx context.Context, client clientset.Interface, pod *v1.Pod) bool {
		apiPod, err := client.CoreV1().Pods(pod.Namespace).Get(ctx, pod.Name, metav1.GetOptions{})
		require.NoError(t, err)
		_, cond := podutil.GetPodCondition(&apiPod.Status, v1.SchedulerEvaluationCompleted)
		return cond != nil
	}

	t.Run("re-evaluated deferred resize", func(t *testing.T) {
		logger, ctx := ktesting.NewTestContext(t)
		pod := getTestPod()
		pod.Status.Conditions = []v1.PodCondition{deferred}
		client := fake.NewSimpleClientset(pod)
		m := newTestManager(client)
		m.podManager.(mutablePodManager).AddPod(pod)

		// Initial kubelet status before the scheduler sets SchedulerEvaluationCompleted.
		m.SetPodResizePendingCondition(pod.UID, v1.PodReasonDeferred, "insufficient cpu", pod.Generation)
		m.ClearSchedulerEvaluationCompletedCondition(pod.UID)
		m.SetPodStatus(logger, pod, v1.PodStatus{Phase: v1.PodRunning, Conditions: []v1.PodCondition{deferred}})
		m.syncBatch(ctx, false)

		// Re-evaluating the deferred resize before SchedulerEvaluationCompleted is set must not arm clearSchedEvalCond.
		m.SetPodResizePendingCondition(pod.UID, v1.PodReasonDeferred, "insufficient cpu", pod.Generation)
		m.ClearSchedulerEvaluationCompletedCondition(pod.UID)
		m.SetPodStatus(logger, pod, v1.PodStatus{Phase: v1.PodRunning, Conditions: []v1.PodCondition{deferred}})
		m.syncBatch(ctx, false)

		// Scheduler sets SchedulerEvaluationCompleted on the API pod; HandlePodReconcile updates podManager.
		apiPod, err := client.CoreV1().Pods(pod.Namespace).Get(ctx, pod.Name, metav1.GetOptions{})
		require.NoError(t, err)
		apiPod.Status.Conditions = append(apiPod.Status.Conditions, sec)
		apiPod, err = client.CoreV1().Pods(pod.Namespace).UpdateStatus(ctx, apiPod, metav1.UpdateOptions{})
		require.NoError(t, err)
		m.podManager.(mutablePodManager).UpdatePod(apiPod)

		// Periodic reconciliation should not fire while the pod stays Deferred.
		require.Equal(t, 0, m.syncBatch(ctx, true), "expected no reconcile while resize remains deferred")
		require.True(t, hasSEC(t, ctx, client, pod), "expected the condition to be kept while the resize is deferred")

		// Re-evaluating the resize sets clearSchedEvalCond; generateAPIPodStatus copies non-kubelet conditions
		// from apiPod, and SetPodStatus strips SchedulerEvaluationCompleted and forces an immediate status sync.
		m.SetPodResizePendingCondition(pod.UID, v1.PodReasonDeferred, "insufficient cpu", pod.Generation)
		m.ClearSchedulerEvaluationCompletedCondition(pod.UID)
		m.SetPodStatus(logger, apiPod, v1.PodStatus{Phase: v1.PodRunning, Conditions: []v1.PodCondition{deferred, sec}})

		failPatch := true
		client.PrependReactor("patch", "pods", func(action core.Action) (bool, runtime.Object, error) {
			if failPatch {
				return true, nil, fmt.Errorf("patch failed")
			}
			return false, nil, nil
		})
		m.syncBatch(ctx, false)
		assert.True(t, hasSEC(t, ctx, client, pod), "expected the condition to remain when patch fails")

		failPatch = false
		m.syncBatch(ctx, false)
		assert.False(t, hasSEC(t, ctx, client, pod), "expected the condition to be removed on retry after failed patch")
	})

	t.Run("non-capacity deferred resize preserves condition", func(t *testing.T) {
		logger, ctx := ktesting.NewTestContext(t)
		pod := getTestPod()
		pod.Status.Conditions = []v1.PodCondition{deferred}
		client := fake.NewSimpleClientset(pod)
		m := newTestManager(client)
		m.podManager.(mutablePodManager).AddPod(pod)

		m.SetPodResizePendingCondition(pod.UID, "TopologyAffinityError", "Resources cannot be allocated with Topology locality", pod.Generation)
		m.SetPodStatus(logger, pod, v1.PodStatus{Phase: v1.PodRunning, Conditions: []v1.PodCondition{deferred}})
		m.syncBatch(ctx, false)

		apiPod, err := client.CoreV1().Pods(pod.Namespace).Get(ctx, pod.Name, metav1.GetOptions{})
		require.NoError(t, err)
		apiPod.Status.Conditions = append(apiPod.Status.Conditions, sec)
		apiPod, err = client.CoreV1().Pods(pod.Namespace).UpdateStatus(ctx, apiPod, metav1.UpdateOptions{})
		require.NoError(t, err)
		m.podManager.(mutablePodManager).UpdatePod(apiPod)

		// Re-evaluating with a non-capacity deferral reason does not set clearSchedEvalCond.
		m.SetPodResizePendingCondition(pod.UID, "TopologyAffinityError", "Resources cannot be allocated with Topology locality", pod.Generation)
		m.SetPodStatus(logger, apiPod, v1.PodStatus{Phase: v1.PodRunning, Conditions: []v1.PodCondition{deferred, sec}})
		m.syncBatch(ctx, true)
		assert.True(t, hasSEC(t, ctx, client, pod), "expected the condition to be kept when deferral is not due to insufficient resources")
	})

	t.Run("resize not deferred", func(t *testing.T) {
		logger, ctx := ktesting.NewTestContext(t)
		pod := getTestPod()
		client := fake.NewSimpleClientset(pod)
		m := newTestManager(client)
		m.podManager.(mutablePodManager).AddPod(pod)
		m.SetPodStatus(logger, pod, v1.PodStatus{Phase: v1.PodRunning})
		m.syncBatch(ctx, true)

		// The scheduler's condition lands after the kubelet cleared Deferred.
		apiPod, err := client.CoreV1().Pods(pod.Namespace).Get(ctx, pod.Name, metav1.GetOptions{})
		require.NoError(t, err)
		apiPod.Status.Conditions = append(apiPod.Status.Conditions, sec)
		apiPod, err = client.CoreV1().Pods(pod.Namespace).UpdateStatus(ctx, apiPod, metav1.UpdateOptions{})
		require.NoError(t, err)
		m.podManager.(mutablePodManager).UpdatePod(apiPod)

		m.syncBatch(ctx, true)
		assert.False(t, hasSEC(t, ctx, client, pod), "expected the condition to be removed from a pod that isn't deferred")
	})

	t.Run("non-DeferredPodResize reason preserved", func(t *testing.T) {
		logger, ctx := ktesting.NewTestContext(t)
		pod := getTestPod()
		otherSEC := v1.PodCondition{Type: v1.SchedulerEvaluationCompleted, Status: v1.ConditionTrue, Reason: "Other"}
		pod.Status.Conditions = []v1.PodCondition{otherSEC}
		client := fake.NewSimpleClientset(pod)
		m := newTestManager(client)
		m.podManager.(mutablePodManager).AddPod(pod)

		m.SetPodResizePendingCondition(pod.UID, v1.PodReasonDeferred, "insufficient cpu", pod.Generation)
		m.ClearSchedulerEvaluationCompletedCondition(pod.UID)
		m.SetPodStatus(logger, pod, v1.PodStatus{Phase: v1.PodRunning, Conditions: []v1.PodCondition{otherSEC}})
		m.syncBatch(ctx, true)
		assert.True(t, hasSEC(t, ctx, client, pod), "expected SchedulerEvaluationCompleted with non-DeferredPodResize reason to be preserved")
	})
}

// A removed-container status that the kubelet stops reporting (pruned, or its
// runtime container was garbage collected) must be dropped from the API, not
// merged back in from the old API status.
func TestSyncPodDropsRemovedContainerStatus(t *testing.T) {
	logger, ctx := ktesting.NewTestContext(t)
	running := v1.ContainerStatus{
		Name:  "main",
		State: v1.ContainerState{Running: &v1.ContainerStateRunning{}},
	}
	removed := v1.ContainerStatus{
		Name:  "removed",
		State: v1.ContainerState{Terminated: &v1.ContainerStateTerminated{ExitCode: 0}},
	}

	pod := getTestPod()
	pod.Spec.Containers = []v1.Container{{Name: "main"}}
	pod.Status.ContainerStatuses = []v1.ContainerStatus{running, removed}

	syncer := newTestManager(&fake.Clientset{})
	syncer.podManager.(mutablePodManager).AddPod(pod)
	client := fake.NewSimpleClientset(pod)
	syncer.kubeClient = client

	status := *pod.Status.DeepCopy()
	status.ContainerStatuses = []v1.ContainerStatus{running}
	syncer.SetPodStatus(logger, pod, status)
	verifyActions(t, syncer, []core.Action{getAction(), patchAction()})

	updated, err := client.CoreV1().Pods(pod.Namespace).Get(ctx, pod.Name, metav1.GetOptions{})
	require.NoError(t, err)
	var names []string
	for _, s := range updated.Status.ContainerStatuses {
		names = append(names, s.Name)
	}
	assert.Equal(t, []string{"main"}, names)
}
