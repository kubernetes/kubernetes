//go:build linux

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

package mount

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"
	"syscall"

	"golang.org/x/sys/unix"

	"k8s.io/klog/v2"
	utilexec "k8s.io/utils/exec"
)

const (
	// formatGuardReadSize is how much of the device head readHead reads
	// before the confirmation probe. It covers the signatures blkid checks
	// at the start of a device, e.g. XFS at 0, ext4 at 1 KiB and btrfs at
	// 64 KiB.
	formatGuardReadSize = 128 << 10
	// formatGuardChunkSize caps the buffer readHead allocates, since
	// formats may run concurrently.
	formatGuardChunkSize = 64 << 10
)

// formatGuard retains the first probe and device identity across a possible
// wait for a format slot. An empty format still requires confirmation before mkfs.
type formatGuard struct {
	path     string
	exec     utilexec.Interface
	original os.FileInfo // nil for read-only mounts
	format   string
}

func newFormatGuard(path string, exec utilexec.Interface, readOnly bool) (*formatGuard, error) {
	g := &formatGuard{path: path, exec: exec}
	if !readOnly {
		info, err := os.Stat(path)
		if err != nil {
			return nil, fmt.Errorf("initial stat failed: %w", err)
		}
		g.original = info
	}
	format, err := g.probe()
	if err != nil {
		return nil, err
	}
	g.format = format
	return g, nil
}

func (g *formatGuard) probe() (string, error) {
	output, stderr, err := runBlkid(g.exec, g.path)
	errorOutput := strings.TrimSuffix(stderr, "\n")
	format := ""
	switch {
	case deviceFormatNotFound(err):
		// blkid exits 2 both when it finds no signature and when it fails to
		// open the device, e.g. with permission denied. Stderr is the only
		// clue, and treating the device as blank may lead to mkfs.
		//
		// Any other output with exit code 2 should also be treated as an error
		// and disk formatting should be stopped.
		if output != "" || errorOutput != "" {
			return "", fmt.Errorf("blkid returned unexpected output with %w: stdout %q, stderr %q", err, output, errorOutput)
		}
		return "", nil
	case err != nil:
		return "", withBlkidStderr(err, errorOutput)
	default:
		format, err = parseDiskFormat(g.path, output)
		if err != nil {
			return "", err
		}
	}
	if errorOutput != "" {
		// If stderr was set and we detected no filesystem, then prevent the formatting
		// of the disk
		if format == "" {
			return "", fmt.Errorf("blkid found no signature but reported: %q", errorOutput)
		}
		// A detected signature never leads to mkfs, so stderr is only informational.
		klog.Warningf("blkid detected %q on %s but reported: %q", format, g.path, errorOutput)
	}
	return format, nil
}

func withBlkidStderr(err error, stderr string) error {
	if stderr == "" {
		return err
	}
	return fmt.Errorf("%w (blkid stderr: %q)", err, stderr)
}

func (g *formatGuard) sameDevice(info os.FileInfo) bool {
	x, okX := g.original.Sys().(*syscall.Stat_t)
	y, okY := info.Sys().(*syscall.Stat_t)
	return okX && okY && x.Dev == y.Dev && x.Ino == y.Ino && x.Rdev == y.Rdev && g.original.Mode().Type() == info.Mode().Type()
}

// diskSize verifies that the opened file is still the probed device, since
// the path may be re-pointed between stat and open. It also returns known
// size of the device, so as we don't format a disk of unknown size.
//
// A non-zero size however does not prove the device is readable: a disk whose paths
// are down usually keeps its size(in Kernel memory), which is why readHead follows.
func (g *formatGuard) diskSize(file *os.File) (int64, error) {
	info, err := file.Stat()
	if err != nil {
		return 0, err
	}
	if !g.sameDevice(info) {
		return 0, fmt.Errorf("opened device identity changed")
	}
	if info.Mode().IsRegular() {
		return info.Size(), nil
	}
	size, err := unix.IoctlGetUint64(int(file.Fd()), unix.BLKGETSIZE64)
	return int64(size), err
}

// blkid exits 2 without any output when reads fail, which is
// indistinguishable from a blank disk. Reading the head of the device
// before file system probing via blkid turns such errors into refusal
// to format the block device.
//
// A successful buffered read also leaves the head in the page cache that blkid reads
// from, so blkid normally inspects the same bytes even if the device fails
// afterwards.
func readHead(r io.ReaderAt, size int64) error {
	end := min(size, formatGuardReadSize)
	buf := make([]byte, min(end, formatGuardChunkSize))
	for off := int64(0); off < end; off += int64(len(buf)) {
		chunk := buf[:min(int64(len(buf)), end-off)]
		if _, err := r.ReadAt(chunk, off); err != nil {
			return err
		}
	}
	return nil
}

// blkid reopens the path, so check that it still names the same device
// on both sides of the confirmation probe.
func (g *formatGuard) confirm(disableReadHead bool) (err error) {
	if g.original == nil {
		return fmt.Errorf("cannot format a read-only volume")
	}
	if g.format != "" {
		return fmt.Errorf("first blkid probe detected %q", g.format)
	}
	info, err := os.Stat(g.path)
	if err != nil {
		return err
	}
	if !g.sameDevice(info) {
		return fmt.Errorf("device identity changed")
	}
	if !info.Mode().IsRegular() && info.Mode().Type() != os.ModeDevice {
		return fmt.Errorf("source is not a block device or regular file")
	}

	file, err := os.Open(g.path)
	if err != nil {
		return err
	}
	defer func() {
		if closeErr := file.Close(); err == nil {
			err = closeErr
		}
	}()

	size, err := g.diskSize(file)
	if err != nil {
		return fmt.Errorf("get capacity failed: %w", err)
	}
	if size <= 0 {
		return fmt.Errorf("device capacity is zero")
	}
	if !disableReadHead {
		if err := readHead(file, size); err != nil {
			return fmt.Errorf("read device failed: %w", err)
		}
	}

	format, err := g.probe()
	if err != nil {
		return fmt.Errorf("second blkid probe failed: %w", err)
	}
	if format != "" {
		return fmt.Errorf("second blkid probe detected %q", format)
	}

	current, err := os.Stat(g.path)
	if err != nil {
		return err
	}
	if !g.sameDevice(current) {
		return fmt.Errorf("device identity changed during probe")
	}
	return nil
}

// GetDiskFormat and resize callers historically treat any blkid exit 2 as
// an empty format. Only the format guard uses the stricter checks before mkfs.
func getDiskFormat(exec utilexec.Interface, disk string) (string, error) {
	output, _, err := runBlkid(exec, disk)
	if deviceFormatNotFound(err) {
		return "", nil
	}
	if err != nil {
		return "", err
	}
	return parseDiskFormat(disk, output)
}

// Checks if blkid returned exit code 2
// usually for blkid an exit status of 2 means no existing filesystem
// format could be found on the device.
//
// But this is not an exclusive error, sometimes if
// blkid can't read the device or device is not available
// same exit code is returned.
func deviceFormatNotFound(err error) bool {
	var exit utilexec.ExitError
	return errors.As(err, &exit) && exit.ExitStatus() == 2
}

func runBlkid(exec utilexec.Interface, disk string) (string, string, error) {
	args := []string{"-p", "-s", "TYPE", "-s", "PTTYPE", "-o", "export", disk}
	klog.V(4).Infof("Attempting to determine if disk %q is formatted using blkid with args: (%v)", disk, args)
	var stdout, stderr bytes.Buffer
	cmd := exec.Command("blkid", args...)
	cmd.SetStdout(&stdout)
	cmd.SetStderr(&stderr)
	err := cmd.Run()
	klog.V(4).Infof("Output: %q", stdout.String())
	return stdout.String(), stderr.String(), err
}

func parseDiskFormat(disk, output string) (string, error) {
	tags := make(map[string]string)
	for line := range strings.SplitSeq(output, "\n") {
		if line == "" {
			continue
		}
		key, value, ok := strings.Cut(line, "=")
		if !ok || strings.Contains(value, "=") || key == "" || value == "" {
			return "", fmt.Errorf("blkid returned invalid output")
		}
		if key != "TYPE" && key != "PTTYPE" && key != "DEVNAME" && !strings.HasPrefix(key, "PART_ENTRY_") {
			return "", fmt.Errorf("blkid returned an unexpected tag %q", key)
		}
		if previous, found := tags[key]; found && previous != value {
			return "", fmt.Errorf("blkid returned conflicting %s tags", key)
		}
		tags[key] = value
	}
	if pttype := tags["PTTYPE"]; pttype != "" {
		klog.V(4).Infof("Disk %s detected partition table type: %s", disk, pttype)
		return "unknown data, probably partitions", nil
	}
	// On an empty partition, blkid can succeed without reporting TYPE or PTTYPE.
	return tags["TYPE"], nil
}
