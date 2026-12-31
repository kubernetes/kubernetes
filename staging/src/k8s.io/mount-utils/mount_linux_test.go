//go:build linux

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

package mount

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"sort"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"golang.org/x/sys/unix"
	utilexec "k8s.io/utils/exec"
	testexec "k8s.io/utils/exec/testing"
	"k8s.io/utils/ptr"
)

func fakeBlkid(source string, action testexec.FakeAction) testexec.FakeCommandAction {
	cmd := &testexec.FakeCmd{RunScript: []testexec.FakeAction{action}}
	return makeFakeCmd(cmd, "blkid", "-p", "-s", "TYPE", "-s", "PTTYPE", "-o", "export", source)
}

func TestFormatConfirmationRefusals(t *testing.T) {
	noSignature := testexec.FakeExitError{Status: 2}
	blank := makeFakeOutput("", noSignature)
	for _, tc := range []struct {
		name          string
		first, second testexec.FakeAction
	}{
		{"output on exit 2", makeFakeOutput("unavailable", noSignature), nil},
		{"empty type", makeFakeOutput("TYPE=\n", nil), nil},
		{"conflicting types", makeFakeOutput("TYPE=ext4\nTYPE=xfs\n", nil), nil},
		{"conflicting device names", makeFakeOutput("DEVNAME=/dev/a\nDEVNAME=/dev/b\n", nil), nil},
		{"conflicting partition entries", makeFakeOutput("PART_ENTRY_TYPE=0x83\nPART_ENTRY_TYPE=0x82\n", nil), nil},
		{"first exit 8", makeFakeOutput("", testexec.FakeExitError{Status: 8}), nil},
		{"missing blkid", makeFakeOutput("", utilexec.ErrExecutableNotFound), nil},
		{"second stdout on exit 2", blank, makeFakeOutput("unavailable", noSignature)},
		{"second empty type", blank, makeFakeOutput("TYPE=\n", nil)},
		{"second probe failed", blank, makeFakeOutput("", unix.EIO)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "disk")
			if err := os.WriteFile(path, make([]byte, 4096), 0600); err != nil {
				t.Fatal(err)
			}
			exec := &testexec.FakeExec{ExactOrder: true, CommandScript: []testexec.FakeCommandAction{
				fakeBlkid(path, tc.first),
			}}
			if tc.second != nil {
				exec.CommandScript = append(exec.CommandScript, fakeBlkid(path, tc.second))
			}
			require.Error(t, checkFormatRefused(t, path, exec))
		})
	}
}

func TestFormatProbeStderr(t *testing.T) {
	const denied = "blkid: error: /dev/foo: Permission denied"
	for _, tc := range []struct {
		name    string
		confirm bool
		stderr  string
		err     error
	}{
		{"tag on stderr", false, "TYPE=ext4", nil},
		{"first probe denied", false, denied, testexec.FakeExitError{Status: 2}},
		{"second probe denied", true, denied, testexec.FakeExitError{Status: 2}},
		{"second usage error", true, "blkid: invalid argument", testexec.FakeExitError{Status: 4}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "disk")
			if err := os.WriteFile(path, make([]byte, 4096), 0600); err != nil {
				t.Fatal(err)
			}
			exec := &testexec.FakeExec{ExactOrder: true}
			if tc.confirm {
				blank := makeFakeOutput("", testexec.FakeExitError{Status: 2})
				exec.CommandScript = append(exec.CommandScript, fakeBlkid(path, blank))
			}
			exec.CommandScript = append(exec.CommandScript, fakeBlkid(path, func() ([]byte, []byte, error) {
				return nil, []byte(tc.stderr + "\n"), tc.err
			}))
			err := checkFormatRefused(t, path, exec)
			require.ErrorContains(t, err, tc.stderr)
			if tc.err != nil {
				require.ErrorContains(t, err, tc.err.Error())
			}
		})
	}
}

func TestFormatProbeStderrWithSignature(t *testing.T) {
	source := filepath.Join(t.TempDir(), "disk")
	require.NoError(t, os.WriteFile(source, make([]byte, 4096), 0600))
	fsck := &testexec.FakeCmd{CombinedOutputScript: []testexec.FakeAction{makeFakeOutput("", nil)}}
	fakeExec := &testexec.FakeExec{ExactOrder: true, CommandScript: []testexec.FakeCommandAction{
		fakeBlkid(source, func() ([]byte, []byte, error) {
			return []byte("DEVNAME=" + source + "\nTYPE=ext4\n"), []byte("blkid: unexpected warning\n"), nil
		}),
		makeFakeCmd(fsck, "fsck", "-a", source),
	}}
	fakeMount := NewFakeMounter(nil)
	err := NewSafeFormatAndMount(fakeMount, fakeExec).FormatAndMount(source, t.TempDir(), "ext4", nil)
	require.NoError(t, err)
	require.Len(t, fakeMount.MountPoints, 1)
	require.Equal(t, len(fakeExec.CommandScript), fakeExec.CommandCalls)
}

func TestFormatDeviceChangesDuringProbe(t *testing.T) {
	for _, tc := range []struct {
		name        string
		initialSize int
		change      func(string) error
		wantErr     string
	}{
		{"zero capacity", 0, nil, "capacity is zero"},
		{"path replaced", 4096, func(path string) error {
			if err := os.Rename(path, path+".old"); err != nil {
				return err
			}
			return os.WriteFile(path, make([]byte, 4096), 0600)
		}, "identity changed during probe"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "disk")
			if err := os.WriteFile(path, make([]byte, tc.initialSize), 0600); err != nil {
				t.Fatal(err)
			}
			blank := makeFakeOutput("", testexec.FakeExitError{Status: 2})
			exec := &testexec.FakeExec{ExactOrder: true, CommandScript: []testexec.FakeCommandAction{
				fakeBlkid(path, blank),
			}}
			if tc.change != nil {
				exec.CommandScript = append(exec.CommandScript, fakeBlkid(path, func() ([]byte, []byte, error) {
					if err := tc.change(path); err != nil {
						t.Fatal(err)
					}
					return blank()
				}))
			}
			require.ErrorContains(t, checkFormatRefused(t, path, exec), tc.wantErr)
		})
	}
}

func checkFormatRefused(t *testing.T, path string, exec *testexec.FakeExec) error {
	t.Helper()
	fakeMount := NewFakeMounter(nil)
	mounter := NewSafeFormatAndMount(fakeMount, exec)
	err := mounter.FormatAndMount(path, t.TempDir(), "ext4", nil)
	var mountErr MountError
	if !errors.As(err, &mountErr) || mountErr.Type != GetDiskFormatFailed {
		t.Fatalf("got %v, want GetDiskFormatFailed", err)
	}
	if len(fakeMount.MountPoints) != 0 || exec.CommandCalls != len(exec.CommandScript) {
		t.Fatalf("got %d mounts and %d commands, want no mounts and %d commands", len(fakeMount.MountPoints), exec.CommandCalls, len(exec.CommandScript))
	}
	return err
}

func TestFormatMissingPathRetry(t *testing.T) {
	source := filepath.Join(t.TempDir(), "disk")
	fakeMount := NewFakeMounter(nil)
	fakeExec := &testexec.FakeExec{ExactOrder: true}
	mounter := &SafeFormatAndMount{Interface: fakeMount, Exec: fakeExec}
	err := mounter.FormatAndMount(source, t.TempDir(), "ext4", nil)
	var mountErr MountError
	if !errors.As(err, &mountErr) || mountErr.Type != GetDiskFormatFailed {
		t.Fatalf("missing path returned %v, want GetDiskFormatFailed", err)
	}
	if fakeExec.CommandCalls != 0 {
		t.Fatalf("ran %d commands for a missing path", fakeExec.CommandCalls)
	}
	if err := os.WriteFile(source, make([]byte, 4096), 0600); err != nil {
		t.Fatal(err)
	}
	fsck := &testexec.FakeCmd{CombinedOutputScript: []testexec.FakeAction{makeFakeOutput("", nil)}}
	fakeExec.CommandScript = append(fakeExec.CommandScript,
		fakeBlkid(source, makeFakeOutput("TYPE=ext4\n", nil)),
		makeFakeCmd(fsck, "fsck", "-a", source),
	)
	if err := mounter.FormatAndMount(source, t.TempDir(), "ext4", nil); err != nil {
		t.Fatalf("retry did not mount recovered filesystem: %v", err)
	}
	if len(fakeMount.MountPoints) != 1 || fakeMount.MountPoints[0].Device != source || fakeExec.CommandCalls != len(fakeExec.CommandScript) {
		t.Fatalf("retry: mounts %v, %d commands", fakeMount.MountPoints, fakeExec.CommandCalls)
	}
}

func TestFormatReadOnlyDoesNotConfirm(t *testing.T) {
	for _, sensitive := range []bool{false, true} {
		t.Run(fmt.Sprintf("sensitive=%t", sensitive), func(t *testing.T) {
			source := filepath.Join(t.TempDir(), "absent")
			fakeExec := &testexec.FakeExec{ExactOrder: true}
			fakeExec.CommandScript = []testexec.FakeCommandAction{fakeBlkid(source, makeFakeOutput("", testexec.FakeExitError{Status: 2}))}
			mounter := NewSafeFormatAndMount(NewFakeMounter(nil), fakeExec)
			var err error
			if sensitive {
				err = mounter.FormatAndMountSensitive(source, t.TempDir(), "ext4", nil, []string{"ro"})
			} else {
				err = mounter.FormatAndMount(source, t.TempDir(), "ext4", []string{"ro"})
			}
			var mountErr MountError
			if !errors.As(err, &mountErr) || mountErr.Type != UnformattedReadOnly {
				t.Fatalf("got %v, want UnformattedReadOnly", err)
			}
			if fakeExec.CommandCalls != 1 {
				t.Fatalf("read-only attempt ran %d commands", fakeExec.CommandCalls)
			}
		})
	}
}

func TestFormatIdentityAfterSlotWait(t *testing.T) {
	dir := t.TempDir()
	first := filepath.Join(dir, "first")
	second := filepath.Join(dir, "second")
	link := filepath.Join(dir, "disk")
	for _, path := range []string{first, second} {
		if err := os.WriteFile(path, make([]byte, 4096), 0600); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Symlink(first, link); err != nil {
		t.Fatal(err)
	}
	entered := make(chan struct{})
	cmd := &testexec.FakeCmd{}
	cmd.RunScript = []testexec.FakeAction{func() ([]byte, []byte, error) {
		close(entered)
		return nil, nil, &testexec.FakeExitError{Status: 2}
	}}
	fakeExec := &testexec.FakeExec{ExactOrder: true}
	fakeExec.CommandScript = []testexec.FakeCommandAction{makeFakeCmd(cmd, "blkid", "-p", "-s", "TYPE", "-s", "PTTYPE", "-o", "export", link)}
	fakeMount := NewFakeMounter(nil)
	mounter := NewSafeFormatAndMount(fakeMount, fakeExec, WithMaxConcurrentFormat(1, time.Minute))
	mounter.formatSem <- struct{}{}
	result := make(chan error, 1)
	target := t.TempDir()
	go func() { result <- mounter.FormatAndMount(link, target, "ext4", nil) }()
	<-entered
	if err := os.Remove(link); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(second, link); err != nil {
		t.Fatal(err)
	}
	<-mounter.formatSem
	err := <-result
	var mountErr MountError
	if !errors.As(err, &mountErr) || mountErr.Type != GetDiskFormatFailed {
		t.Fatalf("retargeted path returned %v, want GetDiskFormatFailed", err)
	}
	if fakeExec.CommandCalls != 1 || len(fakeMount.MountPoints) != 0 {
		t.Fatalf("retargeted path ran %d commands, mounted %d times", fakeExec.CommandCalls, len(fakeMount.MountPoints))
	}
	// The refused attempt must not keep the slot indefinitely.
	select {
	case mounter.formatSem <- struct{}{}:
		<-mounter.formatSem
	case <-time.After(time.Second):
		t.Fatal("format slot not released")
	}
}

func TestReadProcMountsFrom(t *testing.T) {
	successCase := `/dev/0 /path/to/0 type0 flags 0 0
/dev/1    /path/to/1   type1	flags 1 1
/dev/2 /path/to/2 type2 flags,1,2=3 2 2
/dev/a\040b\011c\012d\134040 /mnt/a\040b\011c\012d\134040 type3 flags 3 3
`
	// NOTE: readProcMountsFrom has been updated to using fnv.New32a()
	mounts, err := parseProcMounts([]byte(successCase))
	if err != nil {
		t.Errorf("expected success, got %v", err)
	}
	if len(mounts) != 4 {
		t.Fatalf("expected 4 mounts, got %d", len(mounts))
	}
	mp := MountPoint{"/dev/0", "/path/to/0", "type0", []string{"flags"}, 0, 0}
	if !mountPointsEqual(&mounts[0], &mp) {
		t.Errorf("got unexpected MountPoint[0]: %#v", mounts[0])
	}
	mp = MountPoint{"/dev/1", "/path/to/1", "type1", []string{"flags"}, 1, 1}
	if !mountPointsEqual(&mounts[1], &mp) {
		t.Errorf("got unexpected MountPoint[1]: %#v", mounts[1])
	}
	mp = MountPoint{"/dev/2", "/path/to/2", "type2", []string{"flags", "1", "2=3"}, 2, 2}
	if !mountPointsEqual(&mounts[2], &mp) {
		t.Errorf("got unexpected MountPoint[2]: %#v", mounts[2])
	}

	mp = MountPoint{"/dev/a b\tc\nd\\040", "/mnt/a b\tc\nd\\040", "type3", []string{"flags"}, 3, 3}
	if !mountPointsEqual(&mounts[3], &mp) {
		t.Errorf("got unexpected MountPoint[3]: %#v", mounts[3])
	}

	errorCases := []string{
		"/dev/0 /path/to/mount\n",
		"/dev/1 /path/to/mount type flags a 0\n",
		"/dev/2 /path/to/mount type flags 0 b\n",
	}
	for _, ec := range errorCases {
		_, err := parseProcMounts([]byte(ec))
		if err == nil {
			t.Errorf("expected error")
		}
	}
}

func mountPointsEqual(a, b *MountPoint) bool {
	if a.Device != b.Device || a.Path != b.Path || a.Type != b.Type || !reflect.DeepEqual(a.Opts, b.Opts) || a.Pass != b.Pass || a.Freq != b.Freq {
		return false
	}
	return true
}

func TestGetMountRefs(t *testing.T) {
	fm := NewFakeMounter(
		[]MountPoint{
			{Device: "/dev/sdb", Path: "/var/lib/kubelet/plugins/kubernetes.io/gce-pd/mounts/gce-pd"},
			{Device: "/dev/sdb", Path: "/var/lib/kubelet/pods/some-pod/volumes/kubernetes.io~gce-pd/gce-pd-in-pod"},
			{Device: "/dev/sdc", Path: "/var/lib/kubelet/plugins/kubernetes.io/gce-pd/mounts/gce-pd2"},
			{Device: "/dev/sdc", Path: "/var/lib/kubelet/pods/some-pod/volumes/kubernetes.io~gce-pd/gce-pd2-in-pod1"},
			{Device: "/dev/sdc", Path: "/var/lib/kubelet/pods/some-pod/volumes/kubernetes.io~gce-pd/gce-pd2-in-pod2"},
		})

	tests := []struct {
		mountPath    string
		expectedRefs []string
	}{
		{
			"/var/lib/kubelet/pods/some-pod/volumes/kubernetes.io~gce-pd/gce-pd-in-pod",
			[]string{
				"/var/lib/kubelet/plugins/kubernetes.io/gce-pd/mounts/gce-pd",
			},
		},
		{
			"/var/lib/kubelet/pods/some-pod/volumes/kubernetes.io~gce-pd/gce-pd2-in-pod1",
			[]string{
				"/var/lib/kubelet/pods/some-pod/volumes/kubernetes.io~gce-pd/gce-pd2-in-pod2",
				"/var/lib/kubelet/plugins/kubernetes.io/gce-pd/mounts/gce-pd2",
			},
		},
		{
			"/var/fake/directory/that/doesnt/exist",
			[]string{},
		},
	}

	for i, test := range tests {
		if refs, err := fm.GetMountRefs(test.mountPath); err != nil || !setEquivalent(test.expectedRefs, refs) {
			t.Errorf("%d. getMountRefs(%q) = %v, %v; expected %v, nil", i, test.mountPath, refs, err, test.expectedRefs)
		}
	}
}

func setEquivalent(set1, set2 []string) bool {
	map1 := make(map[string]bool)
	map2 := make(map[string]bool)
	for _, s := range set1 {
		map1[s] = true
	}
	for _, s := range set2 {
		map2[s] = true
	}

	for s := range map1 {
		if !map2[s] {
			return false
		}
	}
	for s := range map2 {
		if !map1[s] {
			return false
		}
	}
	return true
}

func TestGetDeviceNameFromMount(t *testing.T) {
	fm := NewFakeMounter(
		[]MountPoint{
			{
				Device: "/dev/disk/by-path/prefix-lun-1",
				Path:   "/mnt/111",
			},
			{
				Device: "/dev/disk/by-path/prefix-lun-1",
				Path:   "/mnt/222",
			},
		})

	tests := []struct {
		mountPath      string
		expectedDevice string
		expectedRefs   int
	}{
		{
			"/mnt/222",
			"/dev/disk/by-path/prefix-lun-1",
			2,
		},
	}

	for i, test := range tests {
		if device, refs, err := GetDeviceNameFromMount(fm, test.mountPath); err != nil || test.expectedRefs != refs || test.expectedDevice != device {
			t.Errorf("%d. GetDeviceNameFromMount(%s) = (%s, %d), %v; expected (%s,%d), nil", i, test.mountPath, device, refs, err, test.expectedDevice, test.expectedRefs)
		}
	}
}

func TestGetMountRefsByDev(t *testing.T) {
	fm := NewFakeMounter(
		[]MountPoint{
			{Device: "/dev/sdb", Path: "/var/lib/kubelet/plugins/kubernetes.io/gce-pd/mounts/gce-pd"},
			{Device: "/dev/sdb", Path: "/var/lib/kubelet/pods/some-pod/volumes/kubernetes.io~gce-pd/gce-pd-in-pod"},
			{Device: "/dev/sdc", Path: "/var/lib/kubelet/plugins/kubernetes.io/gce-pd/mounts/gce-pd2"},
			{Device: "/dev/sdc", Path: "/var/lib/kubelet/pods/some-pod/volumes/kubernetes.io~gce-pd/gce-pd2-in-pod1"},
			{Device: "/dev/sdc", Path: "/var/lib/kubelet/pods/some-pod/volumes/kubernetes.io~gce-pd/gce-pd2-in-pod2"},
		})

	tests := []struct {
		mountPath    string
		expectedRefs []string
	}{
		{
			"/var/lib/kubelet/plugins/kubernetes.io/gce-pd/mounts/gce-pd",
			[]string{
				"/var/lib/kubelet/pods/some-pod/volumes/kubernetes.io~gce-pd/gce-pd-in-pod",
			},
		},
		{
			"/var/lib/kubelet/plugins/kubernetes.io/gce-pd/mounts/gce-pd2",
			[]string{
				"/var/lib/kubelet/pods/some-pod/volumes/kubernetes.io~gce-pd/gce-pd2-in-pod1",
				"/var/lib/kubelet/pods/some-pod/volumes/kubernetes.io~gce-pd/gce-pd2-in-pod2",
			},
		},
	}

	for i, test := range tests {
		if refs, err := getMountRefsByDev(fm, test.mountPath); err != nil || !setEquivalent(test.expectedRefs, refs) {
			t.Errorf("%d. getMountRefsByDev(%q) = %v, %v; expected %v, nil", i, test.mountPath, refs, err, test.expectedRefs)
		}
	}
}

func TestPathWithinBase(t *testing.T) {
	tests := []struct {
		name     string
		fullPath string
		basePath string
		expected bool
	}{
		{
			name:     "good subpath",
			fullPath: "/a/b/c",
			basePath: "/a",
			expected: true,
		},
		{
			name:     "good subpath 2",
			fullPath: "/a/b/c",
			basePath: "/a/b",
			expected: true,
		},
		{
			name:     "good subpath end slash",
			fullPath: "/a/b/c/",
			basePath: "/a/b",
			expected: true,
		},
		{
			name:     "good subpath backticks",
			fullPath: "/a/b/../c",
			basePath: "/a",
			expected: true,
		},
		{
			name:     "good subpath equal",
			fullPath: "/a/b/c",
			basePath: "/a/b/c",
			expected: true,
		},
		{
			name:     "good subpath equal 2",
			fullPath: "/a/b/c/",
			basePath: "/a/b/c",
			expected: true,
		},
		{
			name:     "good subpath root",
			fullPath: "/a",
			basePath: "/",
			expected: true,
		},
		{
			name:     "bad subpath parent",
			fullPath: "/a/b/c",
			basePath: "/a/b/c/d",
			expected: false,
		},
		{
			name:     "bad subpath outside",
			fullPath: "/b/c",
			basePath: "/a/b/c",
			expected: false,
		},
		{
			name:     "bad subpath prefix",
			fullPath: "/a/b/cd",
			basePath: "/a/b/c",
			expected: false,
		},
		{
			name:     "bad subpath backticks",
			fullPath: "/a/../b",
			basePath: "/a",
			expected: false,
		},
		{
			name:     "configmap subpath",
			fullPath: "/var/lib/kubelet/pods/uuid/volumes/kubernetes.io~configmap/config/..timestamp/file.txt",
			basePath: "/var/lib/kubelet/pods/uuid/volumes/kubernetes.io~configmap/config",
			expected: true,
		},
	}
	for _, test := range tests {
		if PathWithinBase(test.fullPath, test.basePath) != test.expected {
			t.Errorf("test %q failed: expected %v", test.name, test.expected)
		}
	}
}

func TestSearchMountPoints(t *testing.T) {
	base := `
19 25 0:18 / /sys rw,nosuid,nodev,noexec,relatime shared:7 - sysfs sysfs rw
20 25 0:4 / /proc rw,nosuid,nodev,noexec,relatime shared:12 - proc proc rw
21 25 0:6 / /dev rw,nosuid,relatime shared:2 - devtmpfs udev rw,size=4058156k,nr_inodes=1014539,mode=755
22 21 0:14 / /dev/pts rw,nosuid,noexec,relatime shared:3 - devpts devpts rw,gid=5,mode=620,ptmxmode=000
23 25 0:19 / /run rw,nosuid,noexec,relatime shared:5 - tmpfs tmpfs rw,size=815692k,mode=755
25 0 252:0 / / rw,relatime shared:1 - ext4 /dev/mapper/ubuntu--vg-root rw,errors=remount-ro,data=ordered
26 19 0:12 / /sys/kernel/security rw,nosuid,nodev,noexec,relatime shared:8 - securityfs securityfs rw
27 21 0:21 / /dev/shm rw,nosuid,nodev shared:4 - tmpfs tmpfs rw
28 23 0:22 / /run/lock rw,nosuid,nodev,noexec,relatime shared:6 - tmpfs tmpfs rw,size=5120k
29 19 0:23 / /sys/fs/cgroup ro,nosuid,nodev,noexec shared:9 - tmpfs tmpfs ro,mode=755
30 29 0:24 / /sys/fs/cgroup/systemd rw,nosuid,nodev,noexec,relatime shared:10 - cgroup cgroup rw,xattr,release_agent=/lib/systemd/systemd-cgroups-agent,name=systemd
31 19 0:25 / /sys/fs/pstore rw,nosuid,nodev,noexec,relatime shared:11 - pstore pstore rw
32 29 0:26 / /sys/fs/cgroup/devices rw,nosuid,nodev,noexec,relatime shared:13 - cgroup cgroup rw,devices
33 29 0:27 / /sys/fs/cgroup/freezer rw,nosuid,nodev,noexec,relatime shared:14 - cgroup cgroup rw,freezer
34 29 0:28 / /sys/fs/cgroup/pids rw,nosuid,nodev,noexec,relatime shared:15 - cgroup cgroup rw,pids
35 29 0:29 / /sys/fs/cgroup/blkio rw,nosuid,nodev,noexec,relatime shared:16 - cgroup cgroup rw,blkio
36 29 0:30 / /sys/fs/cgroup/memory rw,nosuid,nodev,noexec,relatime shared:17 - cgroup cgroup rw,memory
37 29 0:31 / /sys/fs/cgroup/perf_event rw,nosuid,nodev,noexec,relatime shared:18 - cgroup cgroup rw,perf_event
38 29 0:32 / /sys/fs/cgroup/hugetlb rw,nosuid,nodev,noexec,relatime shared:19 - cgroup cgroup rw,hugetlb
39 29 0:33 / /sys/fs/cgroup/cpu,cpuacct rw,nosuid,nodev,noexec,relatime shared:20 - cgroup cgroup rw,cpu,cpuacct
40 29 0:34 / /sys/fs/cgroup/cpuset rw,nosuid,nodev,noexec,relatime shared:21 - cgroup cgroup rw,cpuset
41 29 0:35 / /sys/fs/cgroup/net_cls,net_prio rw,nosuid,nodev,noexec,relatime shared:22 - cgroup cgroup rw,net_cls,net_prio
58 25 7:1 / /mnt/disks/blkvol1 rw,relatime shared:38 - ext4 /dev/loop1 rw,data=ordere
`

	escapedMounts := base + `120 25 0:76 /dir\0401 /mnt/disks/vol\0401 rw - tmpfs vol1 rw
121 25 0:76 /dir\0401 /mnt/disks/ref\0401 rw - tmpfs vol1 rw
`

	testcases := []struct {
		name         string
		source       string
		mountInfos   string
		expectedRefs []string
		expectedErr  error
	}{
		{
			"escaped-mountpoints",
			"/mnt/disks/vol 1",
			escapedMounts,
			[]string{"/mnt/disks/ref 1"},
			nil,
		},
		{
			"literal-escape-is-not-a-mountpoint",
			`/mnt/disks/vol\0401`,
			escapedMounts,
			nil,
			nil,
		},
		{
			"dir",
			"/mnt/disks/vol1",
			base,
			nil,
			nil,
		},
		{
			"dir-used",
			"/mnt/disks/vol1",
			base + `
56 25 252:0 /mnt/disks/vol1 /var/lib/kubelet/pods/1890aef5-5a60-11e8-962f-000c29bb0377/volumes/kubernetes.io~local-volume/local-pv-test rw,relatime shared:1 - ext4 /dev/mapper/ubuntu--vg-root rw,errors=remount-ro,data=ordered
57 25 0:45 / /mnt/disks/vol rw,relatime shared:36 - tmpfs tmpfs rw
`,
			[]string{"/var/lib/kubelet/pods/1890aef5-5a60-11e8-962f-000c29bb0377/volumes/kubernetes.io~local-volume/local-pv-test"},
			nil,
		},
		{
			"tmpfs-vol",
			"/mnt/disks/vol1",
			base + `120 25 0:76 / /mnt/disks/vol1 rw,relatime shared:41 - tmpfs vol1 rw,size=10000k
`,
			nil,
			nil,
		},
		{
			"tmpfs-vol-used-by-two-pods",
			"/mnt/disks/vol1",
			base + `120 25 0:76 / /mnt/disks/vol1 rw,relatime shared:41 - tmpfs vol1 rw,size=10000k
196 25 0:76 / /var/lib/kubelet/pods/ade3ac21-5a5b-11e8-8559-000c29bb0377/volumes/kubernetes.io~local-volume/local-pv-8f263585 rw,relatime shared:41 - tmpfs vol1 rw,size=10000k
228 25 0:76 / /var/lib/kubelet/pods/ac60532d-5a5b-11e8-8559-000c29bb0377/volumes/kubernetes.io~local-volume/local-pv-8f263585 rw,relatime shared:41 - tmpfs vol1 rw,size=10000k
`,
			[]string{
				"/var/lib/kubelet/pods/ade3ac21-5a5b-11e8-8559-000c29bb0377/volumes/kubernetes.io~local-volume/local-pv-8f263585",
				"/var/lib/kubelet/pods/ac60532d-5a5b-11e8-8559-000c29bb0377/volumes/kubernetes.io~local-volume/local-pv-8f263585",
			},
			nil,
		},
		{
			"tmpfs-subdir-used-indirectly-via-bindmount-dir-by-one-pod",
			"/mnt/vol1/foo",
			base + `177 25 0:46 / /mnt/data rw,relatime shared:37 - tmpfs data rw
190 25 0:46 /vol1 /mnt/vol1 rw,relatime shared:37 - tmpfs data rw
191 25 0:46 /vol2 /mnt/vol2 rw,relatime shared:37 - tmpfs data rw
62 25 0:46 /vol1/foo /var/lib/kubelet/pods/e25f2f01-5b06-11e8-8694-000c29bb0377/volumes/kubernetes.io~local-volume/local-pv-test rw,relatime shared:37 - tmpfs data rw
`,
			[]string{"/var/lib/kubelet/pods/e25f2f01-5b06-11e8-8694-000c29bb0377/volumes/kubernetes.io~local-volume/local-pv-test"},
			nil,
		},
		{
			"dir-bindmounted",
			"/mnt/disks/vol2",
			base + `342 25 252:0 /mnt/disks/vol2 /mnt/disks/vol2 rw,relatime shared:1 - ext4 /dev/mapper/ubuntu--vg-root rw,errors=remount-ro,data=ordered
`,
			nil,
			nil,
		},
		{
			"dir-bindmounted-used-by-one-pod",
			"/mnt/disks/vol2",
			base + `342 25 252:0 /mnt/disks/vol2 /mnt/disks/vol2 rw,relatime shared:1 - ext4 /dev/mapper/ubuntu--vg-root rw,errors=remount-ro,data=ordered
77 25 252:0 /mnt/disks/vol2 /var/lib/kubelet/pods/f30dc360-5a5d-11e8-962f-000c29bb0377/volumes/kubernetes.io~local-volume/local-pv-1fb30a1c rw,relatime shared:1 - ext4 /dev/mapper/ubuntu--vg-root rw,errors=remount-ro,data=ordered
`,
			[]string{"/var/lib/kubelet/pods/f30dc360-5a5d-11e8-962f-000c29bb0377/volumes/kubernetes.io~local-volume/local-pv-1fb30a1c"},
			nil,
		},
		{
			"blockfs",
			"/mnt/disks/blkvol1",
			base + `58 25 7:1 / /mnt/disks/blkvol1 rw,relatime shared:38 - ext4 /dev/loop1 rw,data=ordered
`,
			nil,
			nil,
		},
		{
			"blockfs-used-by-one-pod",
			"/mnt/disks/blkvol1",
			base + `58 25 7:1 / /mnt/disks/blkvol1 rw,relatime shared:38 - ext4 /dev/loop1 rw,data=ordered
62 25 7:1 / /var/lib/kubelet/pods/f19fe4e2-5a63-11e8-962f-000c29bb0377/volumes/kubernetes.io~local-volume/local-pv-test rw,relatime shared:38 - ext4 /dev/loop1 rw,data=ordered
`,
			[]string{"/var/lib/kubelet/pods/f19fe4e2-5a63-11e8-962f-000c29bb0377/volumes/kubernetes.io~local-volume/local-pv-test"},
			nil,
		},
		{
			"blockfs-used-by-two-pods",
			"/mnt/disks/blkvol1",
			base + `58 25 7:1 / /mnt/disks/blkvol1 rw,relatime shared:38 - ext4 /dev/loop1 rw,data=ordered
62 25 7:1 / /var/lib/kubelet/pods/f19fe4e2-5a63-11e8-962f-000c29bb0377/volumes/kubernetes.io~local-volume/local-pv-test rw,relatime shared:38 - ext4 /dev/loop1 rw,data=ordered
95 25 7:1 / /var/lib/kubelet/pods/4854a48b-5a64-11e8-962f-000c29bb0377/volumes/kubernetes.io~local-volume/local-pv-test rw,relatime shared:38 - ext4 /dev/loop1 rw,data=ordered
`,
			[]string{
				"/var/lib/kubelet/pods/f19fe4e2-5a63-11e8-962f-000c29bb0377/volumes/kubernetes.io~local-volume/local-pv-test",
				"/var/lib/kubelet/pods/4854a48b-5a64-11e8-962f-000c29bb0377/volumes/kubernetes.io~local-volume/local-pv-test",
			},
			nil,
		},
	}
	tmpFile, err := os.CreateTemp("", "test-get-filetype")
	if err != nil {
		t.Fatal(err)
	}
	defer os.Remove(tmpFile.Name())
	defer tmpFile.Close()
	for _, v := range testcases {
		assert.NoError(t, tmpFile.Truncate(0))
		_, err := tmpFile.Seek(0, 0)
		assert.NoError(t, err)
		_, err = tmpFile.WriteString(v.mountInfos)
		assert.NoError(t, err)
		assert.NoError(t, tmpFile.Sync())
		refs, err := SearchMountPoints(v.source, tmpFile.Name())
		if !reflect.DeepEqual(refs, v.expectedRefs) {
			t.Errorf("test %q: expected Refs: %#v, got %#v", v.name, v.expectedRefs, refs)
		}
		if err != v.expectedErr {
			t.Errorf("test %q: expected err: %v, got %v", v.name, v.expectedErr, err)
		}
	}
}

func TestSensitiveMountOptions(t *testing.T) {
	// Arrange
	testcases := []struct {
		source           string
		target           string
		fstype           string
		options          []string
		sensitiveOptions []string
		mountFlags       []string
		expectedLogStr   string
	}{
		{
			source:           "mySrc",
			target:           "myTarget",
			fstype:           "myFS",
			options:          []string{"o1", "o2"},
			sensitiveOptions: []string{"s1", "s2"},
			mountFlags:       []string{},
			expectedLogStr:   " -t myFS -o o1,o2,<masked>,<masked> mySrc myTarget",
		},
		{
			source:           "mySrc",
			target:           "myTarget",
			fstype:           "myFS",
			options:          []string{},
			sensitiveOptions: []string{"s1", "s2"},
			mountFlags:       []string{},
			expectedLogStr:   " -t myFS -o <masked>,<masked> mySrc myTarget",
		},
		{
			source:           "mySrc",
			target:           "myTarget",
			fstype:           "myFS",
			options:          []string{"o1", "o2"},
			sensitiveOptions: []string{},
			mountFlags:       []string{},
			expectedLogStr:   " -t myFS -o o1,o2 mySrc myTarget",
		},
		{
			source:           "mySrc",
			target:           "myTarget",
			fstype:           "myFS",
			options:          []string{"o1", "o2"},
			sensitiveOptions: []string{"s1", "s2"},
			mountFlags:       []string{"--no-canonicalize"},
			expectedLogStr:   "--no-canonicalize -t myFS -o o1,o2,<masked>,<masked> mySrc myTarget",
		},
	}

	for _, v := range testcases {
		// Act
		mountArgs, mountArgsLogStr := MakeMountArgsSensitiveWithMountFlags(v.source, v.target, v.fstype, v.options, v.sensitiveOptions, v.mountFlags)

		// Assert
		t.Logf("\r\nmountArgs =%q\r\nmountArgsLogStr=%q", mountArgs, mountArgsLogStr)
		for _, mountFlag := range v.mountFlags {
			if found := mountArgsContainString(t, mountArgs, mountFlag); !found {
				t.Errorf("Expected mountFlag (%q) to exist in returned mountArgs (%q), but it does not", mountFlag, mountArgs)
			}
			if !strings.Contains(mountArgsLogStr, mountFlag) {
				t.Errorf("Expected mountFlag (%q) to exist in returned mountArgsLogStr (%q), but it does", mountFlag, mountArgsLogStr)
			}
		}
		for _, option := range v.options {
			if found := mountArgsContainOption(t, mountArgs, option); !found {
				t.Errorf("Expected option (%q) to exist in returned mountArgs (%q), but it does not", option, mountArgs)
			}
			if !strings.Contains(mountArgsLogStr, option) {
				t.Errorf("Expected option (%q) to exist in returned mountArgsLogStr (%q), but it does", option, mountArgsLogStr)
			}
		}
		for _, sensitiveOption := range v.sensitiveOptions {
			if found := mountArgsContainOption(t, mountArgs, sensitiveOption); !found {
				t.Errorf("Expected sensitiveOption (%q) to exist in returned mountArgs (%q), but it does not", sensitiveOption, mountArgs)
			}
			if strings.Contains(mountArgsLogStr, sensitiveOption) {
				t.Errorf("Expected sensitiveOption (%q) to not exist in returned mountArgsLogStr (%q), but it does", sensitiveOption, mountArgsLogStr)
			}
		}
		if v.expectedLogStr != "" && mountArgsLogStr != v.expectedLogStr {
			t.Errorf("Expected mountArgsLogStr to be %q, got %q", v.expectedLogStr, mountArgsLogStr)
		}
	}
}

func TestHasSystemd(t *testing.T) {
	mounter := &Mounter{}
	_ = mounter.hasSystemd()
	if mounter.withSystemd == nil {
		t.Error("Failed to run detectSystemd()")
	}
}

func mountArgsContainString(t *testing.T, mountArgs []string, wanted string) bool {
	for _, mountArg := range mountArgs {
		if mountArg == wanted {
			return true
		}
	}
	return false
}

func mountArgsContainOption(t *testing.T, mountArgs []string, option string) bool {
	optionsIndex := -1
	for i, s := range mountArgs {
		if s == "-o" {
			optionsIndex = i + 1
			break
		}
	}

	if optionsIndex < 0 || optionsIndex >= len(mountArgs) {
		return false
	}

	return strings.Contains(mountArgs[optionsIndex], option)
}

func TestDetectSafeNotMountedBehavior(t *testing.T) {
	// Example output for umount from util-linux 2.30.2
	notMountedOutput := "umount: /foo: not mounted."

	testcases := []struct {
		fakeCommandAction testexec.FakeCommandAction
		expectedSafe      bool
	}{
		{
			fakeCommandAction: makeFakeCommandAction(notMountedOutput, errors.New("any error"), nil),
			expectedSafe:      true,
		},
		{
			fakeCommandAction: makeFakeCommandAction(notMountedOutput, nil, nil),
			expectedSafe:      false,
		},
		{
			fakeCommandAction: makeFakeCommandAction("any output", nil, nil),
			expectedSafe:      false,
		},
		{
			fakeCommandAction: makeFakeCommandAction("any output", errors.New("any error"), nil),
			expectedSafe:      false,
		},
	}

	for _, v := range testcases {
		fakeexec := &testexec.FakeExec{
			LookPathFunc: func(s string) (string, error) {
				return "fake-umount", nil
			},
			CommandScript: []testexec.FakeCommandAction{v.fakeCommandAction},
		}

		if detectSafeNotMountedBehaviorWithExec(fakeexec) != v.expectedSafe {
			var adj string
			if v.expectedSafe {
				adj = "safe"
			} else {
				adj = "unsafe"
			}
			t.Errorf("Expected to detect %s umount behavior, but did not", adj)
		}
	}
}

func TestCheckUmountError(t *testing.T) {
	target := "/test/path"
	withSafeNotMountedBehavior := true
	command := exec.Command("uname", "-r") // dummy command return status 0

	if err := command.Run(); err != nil {
		t.Errorf("Faild to exec dummy command. err: %s", err)
	}

	testcases := []struct {
		output   []byte
		err      error
		expected bool
	}{
		{
			err:      errors.New("wait: no child processes"),
			expected: true,
		},
		{
			output:   []byte("umount: /test/path: not mounted."),
			err:      errors.New("exit status 1"),
			expected: true,
		},
		{
			output:   []byte("umount: /test/path: No such file or directory"),
			err:      errors.New("exit status 1"),
			expected: false,
		},
	}

	for _, v := range testcases {
		if err := checkUmountError(target, command, v.output, v.err, withSafeNotMountedBehavior); (err == nil) != v.expected {
			if v.expected {
				t.Errorf("Expected to return nil, but did not. err: %s", err)
			} else {
				t.Errorf("Expected to return error, but did not.")
			}
		}
	}
}

func TestFormatConcurrency(t *testing.T) {
	for _, max := range []int{2, 3, 4} {
		t.Run(fmt.Sprintf("max=%d", max), func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				testFormatSlots(t, max, false)
			})
		})
	}
}

func TestFormatTimeout(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		testFormatSlots(t, 1, true)
	})
}

func testFormatSlots(t *testing.T, max int, expire bool) {
	const timeout = time.Minute
	fakeExec := &testexec.FakeExec{ExactOrder: true}
	fakeMount := NewFakeMounter(nil)
	mounter := NewSafeFormatAndMount(fakeMount, fakeExec, WithMaxConcurrentFormat(max, timeout))
	started := make(chan struct{}, max+1)
	release := make(chan struct{})
	releaseAll := sync.OnceFunc(func() { close(release) })
	defer releaseAll()
	blank := makeFakeOutput("", testexec.FakeExitError{Status: 2})

	// Start each mount only once the preceding call has blocked in mkfs.
	start := func() <-chan error {
		dir := t.TempDir()
		source := filepath.Join(dir, "disk")
		if err := os.WriteFile(source, make([]byte, 4096), 0600); err != nil {
			t.Fatal(err)
		}
		mkfs := &testexec.FakeCmd{CombinedOutputScript: []testexec.FakeAction{
			func() ([]byte, []byte, error) {
				started <- struct{}{}
				<-release
				return nil, nil, nil
			},
		}}
		fakeExec.CommandScript = append(fakeExec.CommandScript,
			fakeBlkid(source, blank),
			fakeBlkid(source, blank),
			makeFakeCmd(mkfs, "mkfs.ext4", "-F", "-m0", source),
		)
		done := make(chan error, 1)
		go func() { done <- mounter.FormatAndMount(source, dir, "ext4", nil) }()
		synctest.Wait()
		return done
	}

	var pending []<-chan error
	for range max {
		pending = append(pending, start())
	}
	if len(started) != max {
		t.Fatalf("got %d formatters, want %d", len(started), max)
	}
	waiting := start()
	if len(started) != max {
		t.Fatalf("queued mount exceeded the limit of %d formatters", max)
	}
	if expire {
		time.Sleep(timeout)
	} else {
		release <- struct{}{}
	}
	synctest.Wait()
	if len(started) != max+1 {
		t.Fatalf("queued mount did not reach mkfs after slot release, got %d formatters", len(started))
	}
	if expire && len(fakeMount.MountPoints) != 0 {
		t.Fatal("formatter completed before being released")
	}
	releaseAll()
	for _, done := range append(pending, waiting) {
		if err := <-done; err != nil {
			t.Fatal(err)
		}
	}
	if len(fakeMount.MountPoints) != max+1 {
		t.Fatalf("got %d mounts, want %d", len(fakeMount.MountPoints), max+1)
	}
}

func TestFormatSignatureAfterSlotWait(t *testing.T) {
	for _, signature := range []string{"TYPE=ext4", "PTTYPE=gpt"} {
		t.Run(signature, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				source := filepath.Join(t.TempDir(), "disk")
				if err := os.WriteFile(source, make([]byte, 4096), 0600); err != nil {
					t.Fatal(err)
				}
				blank := makeFakeOutput("", testexec.FakeExitError{Status: 2})
				fakeExec := &testexec.FakeExec{ExactOrder: true, CommandScript: []testexec.FakeCommandAction{
					fakeBlkid(source, blank),
					fakeBlkid(source, makeFakeOutput(signature+"\n", nil)),
				}}
				fakeMount := NewFakeMounter(nil)
				mounter := NewSafeFormatAndMount(fakeMount, fakeExec, WithMaxConcurrentFormat(1, time.Minute))
				mounter.formatSem <- struct{}{}
				done := make(chan error, 1)
				target := t.TempDir()
				go func() { done <- mounter.FormatAndMount(source, target, "ext4", nil) }()
				synctest.Wait()
				if fakeExec.CommandCalls != 1 {
					t.Errorf("expected one probe while queued, got %d commands", fakeExec.CommandCalls)
				}
				<-mounter.formatSem
				err := <-done
				var mountErr MountError
				if !errors.As(err, &mountErr) || mountErr.Type != GetDiskFormatFailed {
					t.Fatalf("new signature returned %v, want GetDiskFormatFailed", err)
				}
				synctest.Wait()
				if fakeExec.CommandCalls != 2 || len(fakeMount.MountPoints) != 0 {
					t.Fatalf("after refusal: %d commands, %d mounts", fakeExec.CommandCalls, len(fakeMount.MountPoints))
				}

				next := filepath.Join(t.TempDir(), "blank")
				if err := os.WriteFile(next, make([]byte, 4096), 0600); err != nil {
					t.Fatal(err)
				}
				mkfs := &testexec.FakeCmd{CombinedOutputScript: []testexec.FakeAction{makeFakeOutput("", nil)}}
				fakeExec.CommandScript = append(fakeExec.CommandScript,
					fakeBlkid(next, blank),
					fakeBlkid(next, blank),
					makeFakeCmd(mkfs, "mkfs.ext4", "-F", "-m0", next),
				)
				start := time.Now()
				if err := mounter.FormatAndMount(next, target, "ext4", nil); err != nil {
					t.Fatal(err)
				}
				if time.Since(start) != 0 || mkfs.CombinedOutputCalls != 1 {
					t.Fatal("next mount should format immediately after refusal")
				}
			})
		})
	}
}

// Replicate some types found in "golang.org/x/exp/constraints"
// to avoid a dependency on that package.
type Signed interface {
	~int | ~int8 | ~int16 | ~int32 | ~int64
}

type Unsigned interface {
	~uint | ~uint8 | ~uint16 | ~uint32 | ~uint64 | ~uintptr
}

type Integer interface {
	Signed | Unsigned
}

// Some platforms define unix.Statfs_t.Flags differently.  Our need here is
// pretty constrained, so some aggressive type-conversion is OK.
func mkStatfsFlags[T1 Integer, T2 Integer](orig T1, add T2) T1 {
	return orig | T1(add)
}

func TestGetBindMountOptions(t *testing.T) {
	var testCases = map[string]struct {
		flags        int32 // smallest size used by any platform we care about
		mountoptions string
	}{
		"ro":            {flags: unix.MS_RDONLY, mountoptions: "ro"},
		"nodev":         {flags: unix.MS_NODEV, mountoptions: "nodev"},
		"noexec":        {flags: unix.MS_NOEXEC, mountoptions: "noexec"},
		"nosuid":        {flags: unix.MS_NOSUID, mountoptions: "nosuid"},
		"noatime":       {flags: unix.MS_NOATIME, mountoptions: "noatime"},
		"relatime":      {flags: unix.MS_RELATIME, mountoptions: "relatime"},
		"nodiratime":    {flags: unix.MS_NODIRATIME, mountoptions: "nodiratime"},
		"ronodev":       {flags: unix.MS_RDONLY | unix.MS_NODEV, mountoptions: "nodev,ro"},
		"ronodevnoexec": {flags: unix.MS_RDONLY | unix.MS_NODEV | unix.MS_NOEXEC, mountoptions: "nodev,noexec,ro"},
	}

	statfsMock := func(path string, buf *unix.Statfs_t) (err error) {
		*buf = unix.Statfs_t{}
		buf.Flags = mkStatfsFlags(buf.Flags, testCases[path].flags)
		return nil
	}

	testGetBindMountOptionsSingleCase := func(t *testing.T) {
		path := strings.Split(t.Name(), "/")[1]
		options, _ := getBindMountOptions(path, statfsMock)
		sort.Strings(options)
		optionString := strings.Join(options, ",")
		mountOptions := testCases[path].mountoptions
		if optionString != mountOptions {
			t.Fatalf(`Mountoptions differ. Wanted: %s, returned: %s`, mountOptions, optionString)
		}
	}

	for k := range testCases {
		t.Run(k, testGetBindMountOptionsSingleCase)
	}
}

func makeFakeCommandAction(stdout string, err error, cmdFn func()) testexec.FakeCommandAction {
	c := testexec.FakeCmd{
		CombinedOutputScript: []testexec.FakeAction{
			func() ([]byte, []byte, error) {
				if cmdFn != nil {
					cmdFn()
				}
				return []byte(stdout), nil, err
			},
		},
	}
	return func(cmd string, args ...string) utilexec.Cmd {
		return testexec.InitFakeCmd(&c, cmd, args...)
	}
}

func TestIsLikelyNotMountPoint(t *testing.T) {
	mounter := Mounter{"fake/path", ptr.To(true), true, true}

	tests := []struct {
		fileName       string
		targetLinkName string
		setUp          func(base, fileName, targetLinkName string) error
		cleanUp        func(base, fileName, targetLinkName string) error
		expectedResult bool
		expectError    bool
	}{
		{
			"Dir",
			"",
			func(base, fileName, targetLinkName string) error {
				return os.Mkdir(filepath.Join(base, fileName), 0o750)
			},
			func(base, fileName, targetLinkName string) error {
				return os.Remove(filepath.Join(base, fileName))
			},
			true,
			false,
		},
		{
			"InvalidDir",
			"",
			func(base, fileName, targetLinkName string) error {
				return nil
			},
			func(base, fileName, targetLinkName string) error {
				return nil
			},
			true,
			true,
		},
		{
			"ValidSymLink",
			"targetSymLink",
			func(base, fileName, targetLinkName string) error {
				targeLinkPath := filepath.Join(base, targetLinkName)
				if err := os.Mkdir(targeLinkPath, 0o750); err != nil {
					return err
				}

				filePath := filepath.Join(base, fileName)
				if err := os.Symlink(targeLinkPath, filePath); err != nil {
					return err
				}
				return nil
			},
			func(base, fileName, targetLinkName string) error {
				if err := os.Remove(filepath.Join(base, fileName)); err != nil {
					return err
				}
				return os.Remove(filepath.Join(base, targetLinkName))
			},
			true,
			false,
		},
		{
			"InvalidSymLink",
			"targetSymLink2",
			func(base, fileName, targetLinkName string) error {
				targeLinkPath := filepath.Join(base, targetLinkName)
				if err := os.Mkdir(targeLinkPath, 0o750); err != nil {
					return err
				}

				filePath := filepath.Join(base, fileName)
				if err := os.Symlink(targeLinkPath, filePath); err != nil {
					return err
				}
				return os.Remove(targeLinkPath)
			},
			func(base, fileName, targetLinkName string) error {
				return os.Remove(filepath.Join(base, fileName))
			},
			true,
			true,
		},
	}

	for _, test := range tests {
		// test with absolute and relative path
		baseList := []string{t.TempDir(), "./"}
		for _, base := range baseList {
			if err := test.setUp(base, test.fileName, test.targetLinkName); err != nil {
				t.Fatalf("unexpected error in setUp(%s, %s): %v", test.fileName, test.targetLinkName, err)
			}

			filePath := filepath.Join(base, test.fileName)
			result, err := mounter.IsLikelyNotMountPoint(filePath)
			if result != test.expectedResult {
				t.Errorf("Expect result not equal with IsLikelyNotMountPoint(%s) return: %t, expected: %t", filePath, result, test.expectedResult)
			}

			if base == "./" {
				if err := test.cleanUp(base, test.fileName, test.targetLinkName); err != nil {
					t.Fatalf("unexpected error in cleanUp(%s, %s): %v", test.fileName, test.targetLinkName, err)
				}
			}

			if (err != nil) != test.expectError {
				if test.expectError {
					t.Errorf("Expect error during IsLikelyNotMountPoint(%s)", filePath)
				} else {
					t.Errorf("Expect error is nil during IsLikelyNotMountPoint(%s): %v", filePath, err)
				}
			}
		}
	}
}
