//go:build linux

/*
Copyright 2018 The Kubernetes Authors.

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

package kubelet

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"testing"
	"time"

	v1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/klog/v2/ktesting"
	_ "k8s.io/kubernetes/pkg/apis/core/install"
	"k8s.io/kubernetes/pkg/kubelet/cm"
	"k8s.io/mount-utils"
)

func validateDirExists(dir string) error {
	_, err := os.ReadDir(dir)
	if err != nil {
		return err
	}
	return nil
}

func validateDirNotExists(dir string) error {
	_, err := os.ReadDir(dir)
	if os.IsNotExist(err) {
		return nil
	}
	if err != nil {
		return err
	}
	return fmt.Errorf("dir %q still exists", dir)
}

func TestCleanupOrphanedPodDirs(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping test in short mode.")
	}

	testCases := map[string]struct {
		pods         []*v1.Pod
		prepareFunc  func(kubelet *Kubelet) error
		validateFunc func(kubelet *Kubelet) error
		expectErr    bool
	}{
		"nothing-to-do": {},
		"pods-dir-not-found": {
			prepareFunc: func(kubelet *Kubelet) error {
				return os.Remove(kubelet.getPodsDir())
			},
			expectErr: true,
		},
		"pod-doesnot-exist-novolume": {
			prepareFunc: func(kubelet *Kubelet) error {
				podDir := kubelet.getPodDir("pod1uid")
				return os.MkdirAll(filepath.Join(podDir, "not/a/volume"), 0750)
			},
			validateFunc: func(kubelet *Kubelet) error {
				podDir := kubelet.getPodDir("pod1uid")
				return validateDirNotExists(filepath.Join(podDir, "not"))
			},
		},
		"pod-exists-with-volume": {
			pods: []*v1.Pod{
				{
					ObjectMeta: metav1.ObjectMeta{
						Name: "pod1",
						UID:  "pod1uid",
					},
				},
			},
			prepareFunc: func(kubelet *Kubelet) error {
				podDir := kubelet.getPodDir("pod1uid")
				return os.MkdirAll(filepath.Join(podDir, "volumes/plugin/name"), 0750)
			},
			validateFunc: func(kubelet *Kubelet) error {
				podDir := kubelet.getPodDir("pod1uid")
				return validateDirExists(filepath.Join(podDir, "volumes/plugin/name"))
			},
		},
		"pod-doesnot-exist-with-volume": {
			prepareFunc: func(kubelet *Kubelet) error {
				podDir := kubelet.getPodDir("pod1uid")
				return os.MkdirAll(filepath.Join(podDir, "volumes/plugin/name"), 0750)
			},
			validateFunc: func(kubelet *Kubelet) error {
				podDir := kubelet.getPodDir("pod1uid")
				return validateDirNotExists(podDir)
			},
		},
		"pod-doesnot-exist-with-volume-subdir": {
			prepareFunc: func(kubelet *Kubelet) error {
				podDir := kubelet.getPodDir("pod1uid")
				return os.MkdirAll(filepath.Join(podDir, "volumes/plugin/name/subdir"), 0750)
			},
			validateFunc: func(kubelet *Kubelet) error {
				podDir := kubelet.getPodDir("pod1uid")
				return validateDirNotExists(filepath.Join(podDir, "volumes"))
			},
		},
		"pod-doesnot-exist-with-subpath": {
			prepareFunc: func(kubelet *Kubelet) error {
				podDir := kubelet.getPodDir("pod1uid")
				return os.MkdirAll(filepath.Join(podDir, "volume-subpaths/volume/container/index"), 0750)
			},
			validateFunc: func(kubelet *Kubelet) error {
				podDir := kubelet.getPodDir("pod1uid")
				return validateDirNotExists(podDir)
			},
		},
		"pod-doesnot-exist-with-subpath-top": {
			prepareFunc: func(kubelet *Kubelet) error {
				podDir := kubelet.getPodDir("pod1uid")
				return os.MkdirAll(filepath.Join(podDir, "volume-subpaths"), 0750)
			},
			validateFunc: func(kubelet *Kubelet) error {
				podDir := kubelet.getPodDir("pod1uid")
				return validateDirNotExists(podDir)
			},
		},
		"pod-doesnot-exists-with-populated-volume": {
			prepareFunc: func(kubelet *Kubelet) error {
				podDir := kubelet.getPodDir("pod1uid")
				volumePath := filepath.Join(podDir, "volumes/plugin/name")
				if err := os.MkdirAll(volumePath, 0750); err != nil {
					return err
				}
				return os.WriteFile(filepath.Join(volumePath, "test.txt"), []byte("test1"), 0640)
			},
			validateFunc: func(kubelet *Kubelet) error {
				podDir := kubelet.getPodDir("pod1uid")
				return validateDirExists(filepath.Join(podDir, "volumes/plugin/name"))
			},
		},
		"pod-doesnot-exists-with-populated-subpath": {
			prepareFunc: func(kubelet *Kubelet) error {
				podDir := kubelet.getPodDir("pod1uid")
				subPath := filepath.Join(podDir, "volume-subpaths/volume/container/index")
				if err := os.MkdirAll(subPath, 0750); err != nil {
					return err
				}
				return os.WriteFile(filepath.Join(subPath, "test.txt"), []byte("test1"), 0640)
			},
			validateFunc: func(kubelet *Kubelet) error {
				podDir := kubelet.getPodDir("pod1uid")
				return validateDirExists(filepath.Join(podDir, "volume-subpaths/volume/container/index"))
			},
		},
		// TODO: test volume in volume-manager
	}

	for name, tc := range testCases {
		t.Run(name, func(t *testing.T) {
			logger, _ := ktesting.NewTestContext(t)
			testKubelet := newTestKubelet(t, false /* controllerAttachDetachEnabled */)
			defer testKubelet.Cleanup()
			kubelet := testKubelet.kubelet

			if tc.prepareFunc != nil {
				if err := tc.prepareFunc(kubelet); err != nil {
					t.Fatalf("%s failed preparation: %v", name, err)
				}
			}

			err := kubelet.cleanupOrphanedPodDirs(logger, tc.pods, nil, func() (sets.Set[types.UID], bool) { return kubelet.podsWithMounts(logger), true })
			if tc.expectErr && err == nil {
				t.Errorf("%s failed: expected error, got success", name)
			}
			if !tc.expectErr && err != nil {
				t.Errorf("%s failed: got error %v", name, err)
			}

			if tc.validateFunc != nil {
				if err := tc.validateFunc(kubelet); err != nil {
					t.Errorf("%s failed validation: %v", name, err)
				}
			}

		})
	}
}

func TestPodVolumesExistWithMount(t *testing.T) {
	poduid := types.UID("poduid")
	testCases := map[string]struct {
		prepareFunc func(kubelet *Kubelet) error
		expected    bool
	}{
		"noncsivolume-dir-not-exist": {
			prepareFunc: func(kubelet *Kubelet) error {
				return nil
			},
			expected: false,
		},
		"noncsivolume-dir-exist-noplugins": {
			prepareFunc: func(kubelet *Kubelet) error {
				podDir := kubelet.getPodDir(poduid)
				return os.MkdirAll(filepath.Join(podDir, "volumes/"), 0750)
			},
			expected: false,
		},
		"noncsivolume-dir-exist-nomount": {
			prepareFunc: func(kubelet *Kubelet) error {
				podDir := kubelet.getPodDir(poduid)
				return os.MkdirAll(filepath.Join(podDir, "volumes/plugin/name"), 0750)
			},
			expected: false,
		},
		"noncsivolume-dir-exist-with-mount": {
			prepareFunc: func(kubelet *Kubelet) error {
				podDir := kubelet.getPodDir(poduid)
				volumePath := filepath.Join(podDir, "volumes/plugin/name")
				if err := os.MkdirAll(volumePath, 0750); err != nil {
					return err
				}
				fm := mount.NewFakeMounter(
					[]mount.MountPoint{
						{Device: "/dev/sdb", Path: volumePath},
					})
				kubelet.mounter = fm
				return nil
			},
			expected: true,
		},
		"noncsivolume-dir-exist-nomount-withcsimountpath": {
			prepareFunc: func(kubelet *Kubelet) error {
				podDir := kubelet.getPodDir(poduid)
				volumePath := filepath.Join(podDir, "volumes/plugin/name/mount")
				if err := os.MkdirAll(volumePath, 0750); err != nil {
					return err
				}
				fm := mount.NewFakeMounter(
					[]mount.MountPoint{
						{Device: "/dev/sdb", Path: volumePath},
					})
				kubelet.mounter = fm
				return nil
			},
			expected: false,
		},
		"csivolume-dir-exist-nomount": {
			prepareFunc: func(kubelet *Kubelet) error {
				podDir := kubelet.getPodDir(poduid)
				volumePath := filepath.Join(podDir, "volumes/kubernetes.io~csi/name")
				return os.MkdirAll(volumePath, 0750)
			},
			expected: false,
		},
		"csivolume-dir-exist-mount-nocsimountpath": {
			prepareFunc: func(kubelet *Kubelet) error {
				podDir := kubelet.getPodDir(poduid)
				volumePath := filepath.Join(podDir, "volumes/kubernetes.io~csi/name/mount")
				return os.MkdirAll(volumePath, 0750)
			},
			expected: false,
		},
		"csivolume-dir-exist-withcsimountpath": {
			prepareFunc: func(kubelet *Kubelet) error {
				podDir := kubelet.getPodDir(poduid)
				volumePath := filepath.Join(podDir, "volumes/kubernetes.io~csi/name/mount")
				if err := os.MkdirAll(volumePath, 0750); err != nil {
					return err
				}
				fm := mount.NewFakeMounter(
					[]mount.MountPoint{
						{Device: "/dev/sdb", Path: volumePath},
					})
				kubelet.mounter = fm
				return nil
			},
			expected: true,
		},
	}

	for name, tc := range testCases {
		t.Run(name, func(t *testing.T) {
			logger, _ := ktesting.NewTestContext(t)
			testKubelet := newTestKubelet(t, false /* controllerAttachDetachEnabled */)
			defer testKubelet.Cleanup()
			kubelet := testKubelet.kubelet

			if tc.prepareFunc != nil {
				if err := tc.prepareFunc(kubelet); err != nil {
					t.Fatalf("%s failed preparation: %v", name, err)
				}
			}

			exist := kubelet.podVolumesExist(logger, poduid)
			if tc.expected != exist {
				t.Errorf("%s failed: expected %t, got %t", name, tc.expected, exist)
			}
		})
	}
}

func TestPodsWithMounts(t *testing.T) {
	testCases := map[string]struct {
		// mountPaths are relative to the pods dir, unless absolute.
		mountPaths []string
		listErr    bool
		expected   []types.UID
	}{
		"no-mounts": {},
		"csi-volume-mount": {
			mountPaths: []string{"pod1/volumes/kubernetes.io~csi/pv/mount"},
			expected:   []types.UID{"pod1"},
		},
		"non-csi-volume-mount": {
			mountPaths: []string{"pod1/volumes/kubernetes.io~nfs/vol"},
			expected:   []types.UID{"pod1"},
		},
		"subpath-mount": {
			mountPaths: []string{"pod1/volume-subpaths/vol/container/0"},
			expected:   []types.UID{"pod1"},
		},
		"pod-dir-is-mount": {
			mountPaths: []string{"pod1"},
			expected:   []types.UID{"pod1"},
		},
		"uid-prefix-not-confused": {
			mountPaths: []string{"abcd/volumes/kubernetes.io~csi/pv/mount"},
			expected:   []types.UID{"abcd"},
		},
		"mount-outside-pods-dir": {
			mountPaths: []string{"/mnt/data", "/var/lib/kubelet/plugins/x"},
		},
		"list-error": {
			mountPaths: []string{"pod1/volumes/kubernetes.io~csi/pv/mount"},
			listErr:    true,
		},
	}

	for name, tc := range testCases {
		t.Run(name, func(t *testing.T) {
			logger, _ := ktesting.NewTestContext(t)
			testKubelet := newTestKubelet(t, false /* controllerAttachDetachEnabled */)
			defer testKubelet.Cleanup()
			kubelet := testKubelet.kubelet

			var mps []mount.MountPoint
			for _, p := range tc.mountPaths {
				if !filepath.IsAbs(p) {
					p = filepath.Join(kubelet.getPodsDir(), p)
				}
				mps = append(mps, mount.MountPoint{Device: "dev", Path: p})
			}
			fm := &listErrMounter{FakeMounter: mount.NewFakeMounter(mps), listErr: tc.listErr}
			kubelet.mounter = fm

			got := kubelet.podsWithMounts(logger)
			if want := sets.New(tc.expected...); !got.Equal(want) {
				t.Errorf("expected %v, got %v", sets.List(want), sets.List(got))
			}
		})
	}
}

func TestPodsWithMountsSymlinkedRootDir(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	testKubelet := newTestKubelet(t, false /* controllerAttachDetachEnabled */)
	defer testKubelet.Cleanup()
	kubelet := testKubelet.kubelet

	realRoot := t.TempDir()
	if err := os.MkdirAll(filepath.Join(realRoot, "pods"), 0750); err != nil {
		t.Fatal(err)
	}
	linkRoot := filepath.Join(t.TempDir(), "kubelet")
	if err := os.Symlink(realRoot, linkRoot); err != nil {
		t.Fatal(err)
	}
	kubelet.rootDirectory = linkRoot
	realRoot, err := filepath.EvalSymlinks(realRoot)
	if err != nil {
		t.Fatal(err)
	}
	// The mount table shows the resolved path.
	kubelet.mounter = mount.NewFakeMounter([]mount.MountPoint{
		{Device: "dev", Path: filepath.Join(realRoot, "pods/pod1/volumes/kubernetes.io~csi/pv/mount")},
	})

	if got := kubelet.podsWithMounts(logger); !got.Has("pod1") {
		t.Errorf("expected pod1 in %v", sets.List(got))
	}
}

// TestCleanupOrphanedPodDirsSkipsMountedVolumes verifies that an orphaned pod
// whose volume is in the mount table is kept without checking the mount point
// on disk. Checking the mount point stat()s it, which blocks the sync loop if
// the volume is unresponsive.
func TestCleanupOrphanedPodDirsSkipsMountedVolumes(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	testKubelet := newTestKubelet(t, false /* controllerAttachDetachEnabled */)
	defer testKubelet.Cleanup()
	kubelet := testKubelet.kubelet

	mountPath := filepath.Join(kubelet.getPodDir("pod1uid"), "volumes/kubernetes.io~csi/pv/mount")
	if err := os.MkdirAll(mountPath, 0750); err != nil {
		t.Fatal(err)
	}
	fm := &countingMounter{
		FakeMounter: mount.NewFakeMounter([]mount.MountPoint{{Device: "dev", Path: mountPath}}),
		t:           t,
	}
	kubelet.mounter = fm

	mountedPods := sync.OnceValues(func() (sets.Set[types.UID], bool) { return kubelet.podsWithMounts(logger), true })
	if err := kubelet.cleanupOrphanedPodDirs(logger, nil, nil, mountedPods); err != nil {
		t.Fatalf("cleanupOrphanedPodDirs failed: %v", err)
	}
	if _, err := os.Stat(mountPath); err != nil {
		t.Errorf("expected %s to be kept: %v", mountPath, err)
	}
	if fm.listCalls != 1 {
		t.Errorf("expected 1 call to List, got %d", fm.listCalls)
	}
}

func TestCleanupOrphanedPodDirsNoOrphansSkipsMountTable(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	testKubelet := newTestKubelet(t, false /* controllerAttachDetachEnabled */)
	defer testKubelet.Cleanup()
	kubelet := testKubelet.kubelet

	pod := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "pod1", UID: "pod1uid"}}
	if err := os.MkdirAll(filepath.Join(kubelet.getPodDir(pod.UID), "volumes/plugin/name"), 0750); err != nil {
		t.Fatal(err)
	}
	fm := &countingMounter{FakeMounter: mount.NewFakeMounter(nil), t: t}
	kubelet.mounter = fm

	mountedPods := sync.OnceValues(func() (sets.Set[types.UID], bool) { return kubelet.podsWithMounts(logger), true })
	if err := kubelet.cleanupOrphanedPodDirs(logger, []*v1.Pod{pod}, nil, mountedPods); err != nil {
		t.Fatalf("cleanupOrphanedPodDirs failed: %v", err)
	}
	if fm.listCalls != 0 {
		t.Errorf("expected no call to List, got %d", fm.listCalls)
	}
}

type listErrMounter struct {
	*mount.FakeMounter
	listErr bool
}

func (m *listErrMounter) List() ([]mount.MountPoint, error) {
	if m.listErr {
		return nil, fmt.Errorf("list failed")
	}
	return m.FakeMounter.List()
}

// countingMounter counts List calls and fails the test if a mount point is
// checked on disk.
type countingMounter struct {
	*mount.FakeMounter
	t         *testing.T
	listCalls int
}

func (m *countingMounter) List() ([]mount.MountPoint, error) {
	m.listCalls++
	return m.FakeMounter.List()
}

func (m *countingMounter) IsLikelyNotMountPoint(file string) (bool, error) {
	m.t.Errorf("unexpected mount point check on %s", file)
	return m.FakeMounter.IsLikelyNotMountPoint(file)
}

func TestCleanupOrphanedPodCgroupsSkipsMountedPods(t *testing.T) {
	testCases := map[string]struct {
		mounted           bool
		unknown           bool
		expectedReduced   bool
		expectedDestroyed bool
	}{
		"mounted-volume":      {mounted: true, expectedReduced: true, expectedDestroyed: false},
		"no-volume":           {mounted: false, expectedReduced: false, expectedDestroyed: true},
		"unknown-mount-table": {unknown: true, expectedReduced: true, expectedDestroyed: false},
	}

	for name, tc := range testCases {
		t.Run(name, func(t *testing.T) {
			logger, _ := ktesting.NewTestContext(t)
			testKubelet := newTestKubelet(t, false /* controllerAttachDetachEnabled */)
			defer testKubelet.Cleanup()
			kubelet := testKubelet.kubelet

			poduid := types.UID("pod1uid")
			if tc.mounted {
				mountPath := filepath.Join(kubelet.getPodDir(poduid), "volumes/kubernetes.io~csi/pv/mount")
				kubelet.mounter = mount.NewFakeMounter([]mount.MountPoint{{Device: "dev", Path: mountPath}})
			}

			pcm := cm.NewFakePodContainerManager()
			cgroupPods := map[types.UID]cm.CgroupName{poduid: cm.NewCgroupName(cm.RootCgroupName, "kubepods", "pod1")}
			mountedPods := sync.OnceValues(func() (sets.Set[types.UID], bool) {
				if tc.unknown {
					return nil, false
				}
				return kubelet.podsWithMounts(logger), true
			})

			kubelet.cleanupOrphanedPodCgroups(logger, pcm, cgroupPods, map[types.UID]sets.Empty{}, mountedPods)

			calledFunctions := func() []string {
				pcm.Lock()
				defer pcm.Unlock()
				return slices.Clone(pcm.CalledFunctions)
			}

			// Destroy runs in a goroutine.
			if tc.expectedDestroyed {
				if err := wait.PollUntilContextTimeout(t.Context(), 10*time.Millisecond, 5*time.Second, true, func(context.Context) (bool, error) {
					return slices.Contains(calledFunctions(), "Destroy"), nil
				}); err != nil {
					t.Fatalf("Destroy was not called: %v", err)
				}
			}

			gotReduced, gotDestroyed := false, false
			for _, fn := range calledFunctions() {
				switch fn {
				case "ReduceCPULimits":
					gotReduced = true
				case "Destroy":
					gotDestroyed = true
				}
			}
			if gotReduced != tc.expectedReduced || gotDestroyed != tc.expectedDestroyed {
				t.Errorf("expected ReduceCPULimits=%t Destroy=%t, got calls %v", tc.expectedReduced, tc.expectedDestroyed, calledFunctions())
			}
		})
	}
}

// TestCleanupOrphanedPodDirsKeepsOrphanWhenMountTableUnknown verifies that
// housekeeping keeps the orphaned pod directory when the mount table could not
// be read, instead of falling back to stat()ing the mount point.
func TestCleanupOrphanedPodDirsKeepsOrphanWhenMountTableUnknown(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	testKubelet := newTestKubelet(t, false /* controllerAttachDetachEnabled */)
	defer testKubelet.Cleanup()
	kubelet := testKubelet.kubelet

	volumePath := filepath.Join(kubelet.getPodDir("pod1uid"), "volumes/kubernetes.io~csi/pv/mount")
	if err := os.MkdirAll(volumePath, 0750); err != nil {
		t.Fatal(err)
	}
	fm := &countingMounter{FakeMounter: mount.NewFakeMounter(nil), t: t}
	kubelet.mounter = fm

	mountedPods := func() (sets.Set[types.UID], bool) { return nil, false }
	if err := kubelet.cleanupOrphanedPodDirs(logger, nil, nil, mountedPods); err != nil {
		t.Fatalf("cleanupOrphanedPodDirs failed: %v", err)
	}
	if _, err := os.Stat(volumePath); err != nil {
		t.Errorf("expected %s to be kept: %v", volumePath, err)
	}
	if fm.listCalls != 0 {
		t.Errorf("expected no call to List, got %d", fm.listCalls)
	}
}

func TestCountMountPoints(t *testing.T) {
	content := []byte("line\nline\nline\nline\nline\n")
	path := filepath.Join(t.TempDir(), "mounts")
	if err := os.WriteFile(path, content, 0644); err != nil {
		t.Fatal(err)
	}

	testCases := []struct {
		name  string
		limit int
		want  int
	}{
		{name: "under-limit", limit: 10, want: 5},
		{name: "at-limit", limit: 5, want: 5},
		{name: "over-limit", limit: 3, want: 4},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := countMountPoints(path, tc.limit)
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if got != tc.want {
				t.Errorf("expected %d, got %d", tc.want, got)
			}
		})
	}

	if _, err := countMountPoints(filepath.Join(t.TempDir(), "missing"), 10); err == nil {
		t.Error("expected an error for a missing file")
	}
}
