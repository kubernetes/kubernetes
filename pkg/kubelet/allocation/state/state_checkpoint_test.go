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

package state

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/klog/v2"
	"k8s.io/klog/v2/ktesting"
	podutil "k8s.io/kubernetes/pkg/api/v1/pod"
	"k8s.io/kubernetes/pkg/kubelet/checkpointmanager"
	"k8s.io/kubernetes/pkg/kubelet/checkpointmanager/checksum"
)

const testCheckpoint = "pod_status_manager_state"

func newTestStateCheckpoint(t *testing.T) *stateCheckpoint {
	logger, _ := ktesting.NewTestContext(t)
	testingDir := getTestDir(t)
	cache := newStateMemory(logger, PodMap{}, nil)
	checkpointManager, err := checkpointmanager.NewCheckpointManager(testingDir)
	require.NoError(t, err, "failed to create checkpoint manager")
	checkpointName := "pod_state_checkpoint"
	sc := &stateCheckpoint{
		cache:             cache,
		checkpointManager: checkpointManager,
		checkpointName:    checkpointName,
	}
	return sc
}

func getTestDir(t *testing.T) string {
	testingDir, err := os.MkdirTemp("", "pod_resource_allocation_state_test")
	require.NoError(t, err, "failed to create temp dir")
	t.Cleanup(func() {
		if err := os.RemoveAll(testingDir); err != nil {
			t.Fatal(err)
		}
	})
	return testingDir
}

func verifyPodResourceAllocation(t *testing.T, expected, actual *PodMap, msgAndArgs string) {
	require.Len(t, *actual, len(*expected), msgAndArgs)
	for podUID, expectedPod := range *expected {
		actualPod, exists := (*actual)[podUID]
		require.True(t, exists, "actual state missing pod %s", podUID)

		diff := cmp.Diff(expectedPod, actualPod, cmp.Comparer(func(x, y resource.Quantity) bool {
			return x.Equal(y)
		}))
		require.Empty(t, diff, msgAndArgs)
	}
}

func getPodMap(s State) PodMap {
	pods := PodMap{}
	for _, podUID := range s.GetPodUIDs() {
		pod, _ := s.GetPod(podUID)
		pods[podUID] = pod
	}
	return pods
}

// newTestPod returns a pod with one container that requests the given quantity of CPU and memory.
// It also has pod-level resources and an emptyDir volume with a size limit if asked to.
func newTestPod(uid types.UID, qStr string, podLevel, volumeLimit bool) *v1.Pod {
	requests := func() v1.ResourceList {
		return v1.ResourceList{
			v1.ResourceCPU:    resource.MustParse(qStr),
			v1.ResourceMemory: resource.MustParse(qStr),
		}
	}
	pod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{UID: uid},
		Spec: v1.PodSpec{
			Containers: []v1.Container{
				{Name: "container1", Resources: v1.ResourceRequirements{Requests: requests()}},
			},
		},
	}
	if podLevel {
		pod.Spec.Resources = &v1.ResourceRequirements{Requests: requests()}
	}
	if volumeLimit {
		limit := resource.MustParse(qStr)
		pod.Spec.Volumes = []v1.Volume{
			{Name: "volume1", VolumeSource: v1.VolumeSource{EmptyDir: &v1.EmptyDirVolumeSource{Medium: v1.StorageMediumMemory, SizeLimit: &limit}}},
			{Name: "volume2", VolumeSource: v1.VolumeSource{EmptyDir: &v1.EmptyDirVolumeSource{SizeLimit: &limit}}},
		}
	}
	return pod
}

func Test_stateCheckpoint_storeState(t *testing.T) {
	type args struct {
		podMap PodMap
	}
	type testCase struct {
		name string
		args args
	}

	var tests []testCase
	suffix := []string{"Ki", "Mi", "Gi", "Ti", "Pi", "Ei", "n", "u", "m", "k", "M", "G", "T", "P", "E", ""}
	factor := []string{"1", "0.1", "0.03", "10", "100", "512", "1000", "1024", "700", "10000"}
	for _, fact := range factor {
		for _, suf := range suffix {
			if (suf == "E" || suf == "Ei") && (fact == "1000" || fact == "10000") {
				// when fact is 1000 or 10000, suffix "E" or "Ei", the quantity value is overflow
				// see detail https://github.com/kubernetes/apimachinery/blob/95b78024e3feada7739b40426690b4f287933fd8/pkg/api/resource/quantity.go#L301
				continue
			}
			qStr := fmt.Sprintf("%s%s", fact, suf)

			// Test case 1: All fields populated
			tests = append(tests, testCase{
				name: fmt.Sprintf("resource - %s - all fields populated", qStr),
				args: args{podMap: PodMap{"pod1": newTestPod("pod1", qStr, true, true)}},
			})

			// Test case 2: Only container resources populated (pod level and volume limits are nil)
			tests = append(tests, testCase{
				name: fmt.Sprintf("resource - %s - only container", qStr),
				args: args{podMap: PodMap{"pod1": newTestPod("pod1", qStr, false, false)}},
			})

			// Test case 3: Container resources and volume limits populated (pod level resources is nil)
			tests = append(tests, testCase{
				name: fmt.Sprintf("resource - %s - container and volume limits", qStr),
				args: args{podMap: PodMap{"pod1": newTestPod("pod1", qStr, false, true)}},
			})

			// Test case 3b: Container resources and volume limits populated with nil limit
			podWithNilVolLimit := newTestPod("pod1", qStr, false, false)
			podWithNilVolLimit.Spec.Volumes = []v1.Volume{
				{Name: "volume1", VolumeSource: v1.VolumeSource{EmptyDir: &v1.EmptyDirVolumeSource{Medium: v1.StorageMediumMemory, SizeLimit: nil}}},
			}
			tests = append(tests, testCase{
				name: fmt.Sprintf("resource - %s - container and nil volume limits", qStr),
				args: args{podMap: PodMap{"pod1": podWithNilVolLimit}},
			})

			// Test case 4: Container resources and pod level resources populated (volume limits is nil)
			tests = append(tests, testCase{
				name: fmt.Sprintf("resource - %s - container and pod-level", qStr),
				args: args{podMap: PodMap{"pod1": newTestPod("pod1", qStr, true, false)}},
			})
		}
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			logger, _ := ktesting.NewTestContext(t)
			testDir := getTestDir(t)
			originalSC, err := NewStateCheckpoint(logger, testDir, testCheckpoint, nil)
			require.NoError(t, err)

			for _, pod := range tt.args.podMap {
				err = originalSC.SetPod(logger, pod)
				require.NoError(t, err)
			}

			actual := getPodMap(originalSC)
			verifyPodResourceAllocation(t, &tt.args.podMap, &actual, "stored pod resource allocation is not equal to original pod resource allocation")

			newSC, err := NewStateCheckpoint(logger, testDir, testCheckpoint, nil)
			require.NoError(t, err)

			actual = getPodMap(newSC)
			verifyPodResourceAllocation(t, &tt.args.podMap, &actual, "restored pod resource allocation is not equal to original pod resource allocation")

			checkpointPath := filepath.Join(testDir, testCheckpoint)
			require.FileExists(t, checkpointPath)
			require.NoError(t, os.Remove(checkpointPath)) // Remove the checkpoint file to track whether it's re-written.

			// Setting the pod allocations to the same values should not re-write the checkpoint.
			for _, pod := range tt.args.podMap {
				require.NoError(t, originalSC.SetPod(logger, pod))
				require.NoFileExists(t, checkpointPath, "checkpoint should not be re-written")
			}

			// Setting a new value should update the checkpoint.
			require.NoError(t, originalSC.SetPod(logger, newTestPod("foo-bar", "1", true, true)))
			require.FileExists(t, checkpointPath, "checkpoint should be re-written")
		})
	}
}

func Test_stateCheckpoint_formatUpgraded(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	// Based on the PodResourceAllocationInfo struct, it's mostly possible that new field will be added
	// in struct PodResourceAllocationInfo, rather than in struct PodResourceAllocationInfo.AllocationEntries.
	// Emulate upgrade scenario by pretending that `ResizeStatusEntries` is a new field.
	// The checkpoint content doesn't have it and that shouldn't prevent the checkpoint from being loaded.
	sc := newTestStateCheckpoint(t)

	// prepare old checkpoint, ResizeStatusEntries is unset,
	// pretend that the old checkpoint is unaware for the field ResizeStatusEntries
	const checkpointContent = `{"data":"{\"entries\":{\"pod1\":{\"ContainerResources\":{\"container1\":{\"requests\":{\"cpu\":\"1Ki\",\"memory\":\"1Ki\"}}}}}}","checksum":1178570812}`
	expectedPodResourceAllocation := PodMap{
		"pod1": {
			ObjectMeta: metav1.ObjectMeta{UID: "pod1"},
			Spec: v1.PodSpec{
				Containers: []v1.Container{
					{
						Name: "container1",
						Resources: v1.ResourceRequirements{
							Requests: v1.ResourceList{
								v1.ResourceCPU:    resource.MustParse("1Ki"),
								v1.ResourceMemory: resource.MustParse("1Ki"),
							},
						},
					},
				},
			},
		},
	}
	checkpoint := &Checkpoint{}
	err := checkpoint.UnmarshalCheckpoint([]byte(checkpointContent))
	require.NoError(t, err, "failed to unmarshal checkpoint")

	err = sc.checkpointManager.CreateCheckpoint(sc.checkpointName, checkpoint)
	require.NoError(t, err, "failed to create old checkpoint")

	actualPodResourceAllocation, _, migrated, err := restoreState(logger, sc.checkpointManager, sc.checkpointName)
	require.NoError(t, err, "failed to restore state")
	require.True(t, migrated, "a checkpoint without a version should be migrated")

	verifyPodResourceAllocation(t, &expectedPodResourceAllocation, &actualPodResourceAllocation, "pod resource allocation info is not equal")

	sc.cache = newStateMemory(logger, actualPodResourceAllocation, nil)

	actualPodResourceAllocation = getPodMap(sc.cache)

	verifyPodResourceAllocation(t, &expectedPodResourceAllocation, &actualPodResourceAllocation, "pod resource allocation info is not equal")
}

func Test_stateCheckpoint_migrationIsWrittenOnce(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	testDir := getTestDir(t)
	checkpointPath := filepath.Join(testDir, testCheckpoint)

	const legacyContent = `{"data":"{\"entries\":{\"pod1\":{\"ContainerResources\":{\"container1\":{\"requests\":{\"cpu\":\"1Ki\",\"memory\":\"1Ki\"}}}}}}","checksum":1178570812}`
	require.NoError(t, os.WriteFile(checkpointPath, []byte(legacyContent), 0o600))

	sc, err := NewStateCheckpoint(logger, testDir, testCheckpoint, nil)
	require.NoError(t, err)
	resources, found := sc.GetContainerResources("pod1", "container1")
	require.True(t, found)
	require.True(t, resource.MustParse("1Ki").Equal(*resources.Requests.Cpu()))

	// Starting up converted the checkpoint file.
	checkpointManager, err := checkpointmanager.NewCheckpointManager(testDir)
	require.NoError(t, err)
	checkpoint := &Checkpoint{}
	require.NoError(t, checkpointManager.GetCheckpoint(testCheckpoint, checkpoint))
	require.Equal(t, checkpointVersionV2, checkpoint.Version)

	// The next start finds nothing to migrate.
	_, _, migrated, err := restoreState(logger, checkpointManager, testCheckpoint)
	require.NoError(t, err)
	require.False(t, migrated)
}

func Test_stateCheckpoint_currentFormatIsNotRewritten(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	testDir := getTestDir(t)
	checkpointPath := filepath.Join(testDir, testCheckpoint)

	// The pods are not sorted by UID, so any rewrite of the checkpoint would change the file.
	podList := &v1.PodList{Items: []v1.Pod{*newTestPod("pod-b", "1", false, false), *newTestPod("pod-a", "2", true, true)}}
	protoBytes, err := podList.Marshal()
	require.NoError(t, err)
	data, err := json.Marshal(CheckpointData{PodListProto: protoBytes})
	require.NoError(t, err)
	checkpoint := &Checkpoint{Version: checkpointVersionV2, Data: string(data), Checksum: checksum.New(string(data))}
	blob, err := checkpoint.MarshalCheckpoint()
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(checkpointPath, blob, 0o600))

	sc, err := NewStateCheckpoint(logger, testDir, testCheckpoint, nil)
	require.NoError(t, err)
	require.ElementsMatch(t, []types.UID{"pod-a", "pod-b"}, sc.GetPodUIDs())

	actual, err := os.ReadFile(checkpointPath)
	require.NoError(t, err)
	require.Equal(t, blob, actual, "a checkpoint in the current format should not be rewritten on startup")
}

// Test_stateCheckpoint_keepsGeneration checks that the generation of a pod survives a restore from
// the checkpoint.
func Test_stateCheckpoint_keepsGeneration(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	testDir := getTestDir(t)
	sc, err := NewStateCheckpoint(logger, testDir, testCheckpoint, nil)
	require.NoError(t, err)
	pod := newTestPod("pod1", "1", false, false)
	pod.Generation = 5
	require.NoError(t, sc.SetPod(logger, pod))

	restored, err := NewStateCheckpoint(logger, testDir, testCheckpoint, nil)
	require.NoError(t, err)
	stored, ok := restored.GetPod(pod.UID)
	require.True(t, ok)
	assert.Equal(t, int64(5), stored.Generation)
}

// blockingCheckpointManager holds every write of a checkpoint until release is called, as a slow disk
// would, so that a test can use the state while a write is in progress.
type blockingCheckpointManager struct {
	checkpointmanager.CheckpointManager // Only CreateCheckpoint is called.

	// started receives a value when a write begins, if nothing is waiting on the previous one.
	started  chan struct{}
	released chan struct{}
	release  func()

	mux     sync.Mutex
	written []*Checkpoint
}

func newBlockingCheckpointManager() *blockingCheckpointManager {
	released := make(chan struct{})
	return &blockingCheckpointManager{
		started:  make(chan struct{}, 1),
		released: released,
		release:  sync.OnceFunc(func() { close(released) }),
	}
}

func (m *blockingCheckpointManager) CreateCheckpoint(_ string, checkpoint checkpointmanager.Checkpoint) error {
	select {
	case m.started <- struct{}{}:
	default:
	}
	<-m.released

	m.mux.Lock()
	defer m.mux.Unlock()
	m.written = append(m.written, checkpoint.(*Checkpoint))
	return nil
}

func (m *blockingCheckpointManager) lastWritten() *Checkpoint {
	m.mux.Lock()
	defer m.mux.Unlock()
	return m.written[len(m.written)-1]
}

func Test_stateCheckpoint_slowWriteDoesNotBlockReaders(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	fake := newBlockingCheckpointManager()
	sc := &stateCheckpoint{
		cache:             newStateMemory(logger, PodMap{}, nil),
		checkpointManager: fake,
		checkpointName:    testCheckpoint,
	}

	var wg sync.WaitGroup
	t.Cleanup(func() {
		// Don't leave anything stuck behind the write if the test failed.
		fake.release()
		wg.Wait()
	})

	const pods = 8
	podUID := func(i int) types.UID { return types.UID(fmt.Sprintf("pod%d", i)) }
	setPodErrs := make(chan error, pods)
	setPod := func(i int) {
		wg.Go(func() {
			setPodErrs <- sc.SetPod(logger, newTestPod(podUID(i), "1", true, true))
		})
	}

	// The first write is stuck on the disk.
	setPod(0)
	select {
	case <-fake.started:
	case <-time.After(wait.ForeverTestTimeout):
		t.Fatal("the checkpoint was never written")
	}

	// The other updates still reach the cache, and everything in it can be read, while that write is stuck.
	for i := 1; i < pods; i++ {
		setPod(i)
	}
	readersDone := make(chan struct{})
	wg.Go(func() {
		defer close(readersDone)
		assert.Eventually(t, func() bool { return len(sc.GetPodUIDs()) == pods }, wait.ForeverTestTimeout, time.Millisecond)
		for i := range pods {
			uid := podUID(i)
			assert.True(t, sc.HasPod(uid), "pod %s", uid)
			_, ok := sc.GetPod(uid)
			assert.True(t, ok, "pod %s", uid)
			_, ok = sc.GetContainerResources(uid, "container1")
			assert.True(t, ok, "pod %s", uid)
			_, ok = sc.GetPodLevelResources(uid)
			assert.True(t, ok, "pod %s", uid)
			_, ok = sc.GetEmptyDirVolumeLimit(uid, "volume1")
			assert.True(t, ok, "pod %s", uid)
		}
	})
	select {
	case <-readersDone:
	case <-time.After(wait.ForeverTestTimeout):
		t.Fatal("the state could not be read while the checkpoint was being written")
	}

	// A write reads the state once its turn comes, so it also has what the cache got while it waited,
	// even though the update that added it has not written anything.
	require.NoError(t, sc.cache.SetPod(logger, newTestPod("late", "1", true, true)))

	// Once the disk catches up, the updates complete, and the last write has all of them.
	fake.release()
	wg.Wait()
	close(setPodErrs)
	for err := range setPodErrs {
		require.NoError(t, err)
	}

	podList, _, err := fake.lastWritten().GetPodList()
	require.NoError(t, err)
	expectedUIDs := []types.UID{"late"}
	for i := range pods {
		expectedUIDs = append(expectedUIDs, podUID(i))
	}
	var writtenUIDs []types.UID
	for _, pod := range podList.Items {
		writtenUIDs = append(writtenUIDs, pod.UID)
	}
	require.ElementsMatch(t, expectedUIDs, writtenUIDs, "the last write should have every update")
}

func Test_stateCheckpoint_concurrentUpdates(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	testDir := getTestDir(t)
	sc, err := NewStateCheckpoint(logger, testDir, testCheckpoint, nil)
	require.NoError(t, err)

	const pods, updates = 8, 20
	stop := make(chan struct{})
	var writers, readers sync.WaitGroup
	for i := range pods {
		podUID := types.UID(fmt.Sprintf("pod%d", i))
		writers.Go(func() {
			for j := range updates {
				requests := v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(int64(j+1), resource.DecimalSI)}
				assert.NoError(t, sc.SetContainerResources(logger, podUID, "container1", podutil.Containers, v1.ResourceRequirements{Requests: requests}))
				assert.NoError(t, sc.SetPodLevelResources(logger, podUID, &v1.ResourceRequirements{Requests: requests}))
				limit := resource.MustParse(fmt.Sprintf("%dMi", j+1))
				assert.NoError(t, sc.SetEmptyDirVolumeLimit(logger, podUID, "volume1", &v1.EmptyDirVolumeSource{Medium: v1.StorageMediumMemory, SizeLimit: &limit}))
			}
		})
		readers.Go(func() {
			for {
				select {
				case <-stop:
					return
				default:
				}
				sc.GetPodUIDs()
				sc.HasPod(podUID)
				sc.GetPod(podUID)
				if roPod, ok := sc.GetPodReadOnly(podUID); ok {
					_ = len(roPod.Spec.Containers)
				}
				sc.GetContainerResources(podUID, "container1")
				sc.GetPodLevelResources(podUID)
				sc.GetEmptyDirVolumeLimit(podUID, "volume1")
			}
		})
	}
	writers.Wait()
	close(stop)
	readers.Wait()

	// Whichever write came last, the checkpoint has the final state.
	restored, err := NewStateCheckpoint(logger, testDir, testCheckpoint, nil)
	require.NoError(t, err)
	expected, actual := getPodMap(sc), getPodMap(restored)
	require.Len(t, expected, pods)
	verifyPodResourceAllocation(t, &expected, &actual, "the checkpoint does not have the latest state")
}

// The V2 checkpoint stores whole containers, so a full container spec survives a restart without
// a format change.
func Test_stateCheckpoint_containersSurviveRestart(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	testDir := getTestDir(t)
	podUID := types.UID("pod-1")
	main := &v1.Container{
		Name:         "main",
		Image:        "image",
		VolumeMounts: []v1.VolumeMount{{Name: "vol", MountPath: "/vol"}},
		Lifecycle:    &v1.Lifecycle{PreStop: &v1.LifecycleHandler{Exec: &v1.ExecAction{Command: []string{"stop"}}}},
	}

	sc, err := NewStateCheckpoint(logger, testDir, testCheckpoint, nil)
	require.NoError(t, err)
	require.NoError(t, sc.SetContainer(logger, podUID, podutil.Containers, *main))
	require.NoError(t, sc.SetContainer(logger, podUID, podutil.Containers, v1.Container{Name: "removed", Image: "image"}))
	require.NoError(t, sc.RemoveContainers(logger, podUID, podutil.Containers, "removed"))

	restored, err := NewStateCheckpoint(logger, testDir, testCheckpoint, nil)
	require.NoError(t, err)
	got, ok := restored.GetContainer(podUID, "main", podutil.Containers)
	require.True(t, ok)
	assert.Equal(t, main, got)
	_, ok = restored.GetContainer(podUID, "removed", podutil.Containers)
	assert.False(t, ok)
}

// The actuated state keeps pod-level resources in its V2 pod list but leaves them out of the
// legacy V1 entries, which the allocated state still writes them to.
func Test_stateCheckpoint_v1PodLevelResources(t *testing.T) {
	podResources := requirements("500m", "512Mi")
	for name, tc := range map[string]struct {
		newState func(klog.Logger, string, string, func(*v1.Pod)) (State, error)
		wantV1   *v1.ResourceRequirements
	}{
		"allocated": {newState: NewStateCheckpoint, wantV1: &podResources},
		"actuated":  {newState: NewActuatedStateCheckpoint},
	} {
		t.Run(name, func(t *testing.T) {
			logger, _ := ktesting.NewTestContext(t)
			testDir := getTestDir(t)
			sc, err := tc.newState(logger, testDir, testCheckpoint, nil)
			require.NoError(t, err)
			require.NoError(t, sc.SetPodLevelResources(logger, "pod-1", &podResources))
			require.NoError(t, sc.Flush(logger))

			restored, err := tc.newState(logger, testDir, testCheckpoint, nil)
			require.NoError(t, err)
			got, _ := restored.GetPodLevelResources("pod-1")
			requireNoDiff(t, &podResources, got, "pod-level resources restored from the V2 pod list")

			file, err := os.ReadFile(filepath.Join(testDir, testCheckpoint))
			require.NoError(t, err)
			requireNoDiff(t, tc.wantV1, readLegacyFile(t, file)["pod-1"].PodLevelResources, "pod-level resources in the V1 entries")
		})
	}
}

type hookedCheckpointManager struct {
	checkpointmanager.CheckpointManager
	mu          sync.Mutex
	onCreate    func() error
	createCount atomic.Int32
}

func (h *hookedCheckpointManager) CreateCheckpoint(key string, cp checkpointmanager.Checkpoint) error {
	h.createCount.Add(1)
	h.mu.Lock()
	fn := h.onCreate
	h.mu.Unlock()
	if fn != nil {
		if err := fn(); err != nil {
			return err
		}
	}
	return h.CheckpointManager.CreateCheckpoint(key, cp)
}

func (h *hookedCheckpointManager) setOnCreate(fn func() error) {
	h.mu.Lock()
	h.onCreate = fn
	h.mu.Unlock()
}

func Test_stateCheckpoint_DeferWritesAndFlush(t *testing.T) {
	podA := &v1.Pod{ObjectMeta: metav1.ObjectMeta{UID: "pod-a", Name: "a", Namespace: "ns"}}
	res100m := requirements("100m", "128Mi")
	res200m := requirements("200m", "256Mi")
	diskErr := errors.New("disk full")

	tests := []struct {
		name               string
		omitV1PodLevel     bool
		deferWrites        bool
		run                func(t *testing.T, logger klog.Logger, sc State, mgr *hookedCheckpointManager)
		wantCreateCount    int32
		wantPersistedImage string
		wantPersistedCPU   string
	}{
		{
			name:           "deferWrites batches mutations into one flush and skips unchanged flushes",
			omitV1PodLevel: true,
			deferWrites:    true,
			run: func(t *testing.T, logger klog.Logger, sc State, mgr *hookedCheckpointManager) {
				require.NoError(t, sc.SetPod(logger, podA))
				require.NoError(t, sc.SetContainer(logger, podA.UID, podutil.Containers, v1.Container{Name: "c1", Image: "busybox", Resources: res100m}))
				require.NoError(t, sc.SetPodVolume(logger, podA.UID, v1.Volume{Name: "v1", VolumeSource: v1.VolumeSource{EmptyDir: &v1.EmptyDirVolumeSource{}}}))
				assert.Equal(t, int32(0), mgr.createCount.Load(), "deferred mutations must not write to disk")

				require.NoError(t, sc.Flush(logger))
				assert.Equal(t, int32(1), mgr.createCount.Load())
				require.NoError(t, sc.Flush(logger))
			},
			wantCreateCount:    1,
			wantPersistedImage: "busybox",
		},
		{
			name:           "deferWrites retries after transient flush failure",
			omitV1PodLevel: true,
			deferWrites:    true,
			run: func(t *testing.T, logger klog.Logger, sc State, mgr *hookedCheckpointManager) {
				require.NoError(t, sc.SetContainerResources(logger, podA.UID, "c1", podutil.Containers, res200m))
				mgr.setOnCreate(func() error { return diskErr })
				require.ErrorIs(t, sc.Flush(logger), diskErr)
				assert.Equal(t, int32(1), mgr.createCount.Load())

				mgr.setOnCreate(nil)
				require.NoError(t, sc.Flush(logger))
			},
			wantCreateCount:  2,
			wantPersistedCPU: "200m",
		},
		{
			name:           "deferWrites=false writes immediately and Flush is a no-op",
			omitV1PodLevel: false,
			deferWrites:    false,
			run: func(t *testing.T, logger klog.Logger, sc State, mgr *hookedCheckpointManager) {
				require.NoError(t, sc.SetPodLevelResources(logger, podA.UID, &res100m))
				assert.Equal(t, int32(1), mgr.createCount.Load())
				require.NoError(t, sc.Flush(logger))
			},
			wantCreateCount: 1,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			logger, _ := ktesting.NewTestContext(t)
			testDir := getTestDir(t)
			baseMgr, err := checkpointmanager.NewCheckpointManager(testDir)
			require.NoError(t, err)
			mgr := &hookedCheckpointManager{CheckpointManager: baseMgr}

			sc, err := newStateCheckpointWithManager(logger, testDir, mgr, testCheckpoint, nil, tc.omitV1PodLevel, tc.deferWrites)
			require.NoError(t, err)

			tc.run(t, logger, sc, mgr)
			assert.Equal(t, tc.wantCreateCount, mgr.createCount.Load())

			if tc.wantPersistedImage != "" || tc.wantPersistedCPU != "" {
				restored, err := NewActuatedStateCheckpoint(logger, testDir, testCheckpoint, nil)
				require.NoError(t, err)
				if tc.wantPersistedImage != "" {
					gotCtr, ok := restored.GetContainer(podA.UID, "c1", podutil.Containers)
					require.True(t, ok)
					assert.Equal(t, tc.wantPersistedImage, gotCtr.Image)
				}
				if tc.wantPersistedCPU != "" {
					gotRes, ok := restored.GetContainerResources(podA.UID, "c1")
					require.True(t, ok)
					assert.True(t, gotRes.Requests.Cpu().Equal(resource.MustParse(tc.wantPersistedCPU)))
				}
			}
		})
	}
}

func Test_stateCheckpoint_FlushConcurrent(t *testing.T) {
	t.Run("waiting flusher retries after failure and persists mid-write mutation", func(t *testing.T) {
		logger, _ := ktesting.NewTestContext(t)
		testDir := getTestDir(t)
		baseMgr, err := checkpointmanager.NewCheckpointManager(testDir)
		require.NoError(t, err)
		mgr := &hookedCheckpointManager{CheckpointManager: baseMgr}

		sc, err := newStateCheckpointWithManager(logger, testDir, mgr, testCheckpoint, nil, true, true)
		require.NoError(t, err)

		podUID := types.UID("pod-race")
		require.NoError(t, sc.SetContainerResources(logger, podUID, "c1", podutil.Containers, requirements("100m", "128Mi")))

		writeStarted := make(chan struct{})
		releaseWrite := make(chan struct{})
		diskErr := errors.New("transient write failure")
		var failFirst atomic.Bool
		failFirst.Store(true)
		mgr.setOnCreate(func() error {
			if failFirst.CompareAndSwap(true, false) {
				close(writeStarted)
				<-releaseWrite
				return diskErr
			}
			return nil
		})

		errCh1 := make(chan error, 1)
		go func() {
			errCh1 <- sc.Flush(logger)
		}()
		<-writeStarted

		errCh2 := make(chan error, 1)
		go func() {
			errCh2 <- sc.Flush(logger)
		}()
		require.NoError(t, sc.SetContainerResources(logger, podUID, "c1", podutil.Containers, requirements("250m", "256Mi")))

		close(releaseWrite)
		require.ErrorIs(t, <-errCh1, diskErr)
		require.NoError(t, <-errCh2, "waiting flusher must retry after first write failed and persist latest state")

		restored, err := NewActuatedStateCheckpoint(logger, testDir, testCheckpoint, nil)
		require.NoError(t, err)
		got, ok := restored.GetContainerResources(podUID, "c1")
		require.True(t, ok)
		assert.True(t, got.Requests.Cpu().Equal(resource.MustParse("250m")))
	})

	t.Run("parallel mutations and flushes stay consistent under race detector", func(t *testing.T) {
		logger, _ := ktesting.NewTestContext(t)
		testDir := getTestDir(t)
		sc, err := NewActuatedStateCheckpoint(logger, testDir, testCheckpoint, nil)
		require.NoError(t, err)

		var wg sync.WaitGroup
		for i := range 8 {
			wg.Add(1)
			go func(idx int) {
				defer wg.Done()
				uid := types.UID(fmt.Sprintf("stress-pod-%d", idx%3))
				assert.NoError(t, sc.SetContainerResources(logger, uid, "c1", podutil.Containers, requirements(fmt.Sprintf("%dm", 100+idx*10), "128Mi")))
				assert.NoError(t, sc.Flush(logger))
			}(i)
		}
		wg.Wait()
		require.NoError(t, sc.Flush(logger))

		restored, err := NewActuatedStateCheckpoint(logger, testDir, testCheckpoint, nil)
		require.NoError(t, err)
		expected, actual := getPodMap(sc), getPodMap(restored)
		verifyPodResourceAllocation(t, &expected, &actual, "checkpoint on disk must match in-memory state after concurrent flushes")
	})
}
