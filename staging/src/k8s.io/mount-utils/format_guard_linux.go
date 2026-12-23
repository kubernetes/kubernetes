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
	"fmt"
	"os"
	"syscall"

	"golang.org/x/sys/unix"
)

func sameDevice(a, b os.FileInfo) bool {
	x, okX := a.Sys().(*syscall.Stat_t)
	y, okY := b.Sys().(*syscall.Stat_t)
	return okX && okY && x.Dev == y.Dev && x.Ino == y.Ino && x.Rdev == y.Rdev && a.Mode().Type() == b.Mode().Type()
}

func diskSize(file *os.File, original os.FileInfo) (int64, error) {
	info, err := file.Stat()
	if err != nil {
		return 0, err
	}
	if !sameDevice(original, info) {
		return 0, fmt.Errorf("opened device identity changed")
	}
	if info.Mode().IsRegular() {
		return info.Size(), nil
	}
	size, err := unix.IoctlGetUint64(int(file.Fd()), unix.BLKGETSIZE64)
	return int64(size), err
}

// blkid reopens the path, so check that it still names the same device
// on both sides of the confirmation probe.
func (mounter *SafeFormatAndMount) confirmUnformatted(devicePath string, original os.FileInfo) (err error) {
	info, err := os.Stat(devicePath)
	if err != nil {
		return err
	}
	if !sameDevice(original, info) {
		return fmt.Errorf("device identity changed")
	}
	if !info.Mode().IsRegular() && info.Mode().Type() != os.ModeDevice {
		return fmt.Errorf("source is not a block device or regular file")
	}

	file, err := os.Open(devicePath)
	if err != nil {
		return err
	}
	defer func() {
		if closeErr := file.Close(); err == nil {
			err = closeErr
		}
	}()

	size, err := diskSize(file, original)
	if err != nil {
		return fmt.Errorf("get capacity failed: %w", err)
	}
	if size <= 0 {
		return fmt.Errorf("device capacity is zero")
	}

	probe := probeDiskFormat(mounter.Exec, devicePath)
	if err := probe.validateForMount(); err != nil {
		return fmt.Errorf("second blkid probe failed: %w", err)
	}
	// On an empty partition, blkid can exit successfully without reporting TYPE or PTTYPE.
	if probe.format != "" {
		return fmt.Errorf("second blkid probe detected %q", probe.format)
	}

	// post probe check to prevent we are still formatting same device.
	// it is basically a defensive check before final call to mkfs
	current, err := os.Stat(devicePath)
	if err != nil {
		return err
	}
	if !sameDevice(original, current) {
		return fmt.Errorf("device identity changed during probe")
	}
	return nil
}
