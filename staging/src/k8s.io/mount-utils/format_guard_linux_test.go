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
	"io"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"
	"golang.org/x/sys/unix"
	testexec "k8s.io/utils/exec/testing"
)

func TestFormatGuard(t *testing.T) {
	blank := makeFakeOutput("", testexec.FakeExitError{Status: 2})
	formatted := makeFakeOutput("TYPE=ext4\n", nil)
	for _, tc := range []struct {
		name            string
		readOnly        bool
		disableReadHead bool
		first, second   testexec.FakeAction
		wantFormat      string
		confirmError    string
	}{
		{name: "blank", first: blank, second: blank},
		{name: "read-only", readOnly: true, first: blank, confirmError: "read-only"},
		{name: "already formatted", first: formatted, wantFormat: "ext4", confirmError: "first blkid probe detected"},
		{name: "formatted between probes", first: blank, second: formatted, confirmError: "second blkid probe detected"},
		{name: "formatted between probes with head read disabled", disableReadHead: true, first: blank, second: formatted, confirmError: "second blkid probe detected"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "disk")
			require.NoError(t, os.WriteFile(path, make([]byte, 4096), 0600))
			exec := &testexec.FakeExec{ExactOrder: true, CommandScript: []testexec.FakeCommandAction{
				fakeBlkid(path, tc.first),
			}}
			if tc.second != nil {
				exec.CommandScript = append(exec.CommandScript, fakeBlkid(path, tc.second))
			}

			guard, err := newFormatGuard(path, exec, tc.readOnly)
			require.NoError(t, err)
			require.Equal(t, tc.wantFormat, guard.format)
			require.Equal(t, 1, exec.CommandCalls)

			err = guard.confirm(tc.disableReadHead)
			if tc.confirmError != "" {
				require.ErrorContains(t, err, tc.confirmError)
			} else {
				require.NoError(t, err)
			}
			require.Equal(t, len(exec.CommandScript), exec.CommandCalls)
		})
	}
}

type fakeDevice struct {
	readable  int64
	err       error
	requested int64
	largest   int
}

func (d *fakeDevice) ReadAt(p []byte, off int64) (int, error) {
	if off != d.requested {
		return 0, fmt.Errorf("read at offset %d, want sequential offset %d", off, d.requested)
	}
	d.requested += int64(len(p))
	d.largest = max(d.largest, len(p))
	if off+int64(len(p)) <= d.readable {
		return len(p), nil
	}
	return int(max(d.readable-off, 0)), d.err
}

func TestReadHead(t *testing.T) {
	const chunk = formatGuardChunkSize
	for _, tc := range []struct {
		name     string
		size     int64
		device   fakeDevice
		wantRead int64
		wantErr  error
	}{
		{name: "smaller than one chunk", size: 4096, device: fakeDevice{readable: 4096}, wantRead: 4096},
		{name: "partial last chunk", size: chunk + 4096, device: fakeDevice{readable: chunk + 4096}, wantRead: chunk + 4096},
		{name: "larger than read size", size: 1 << 32, device: fakeDevice{readable: 1 << 32}, wantRead: formatGuardReadSize},
		{name: "I/O error in first chunk", size: 1 << 30, device: fakeDevice{readable: 512, err: unix.EIO}, wantRead: chunk, wantErr: unix.EIO},
		{name: "I/O error in later chunk", size: 1 << 30, device: fakeDevice{readable: chunk + 512, err: unix.EIO}, wantRead: 2 * chunk, wantErr: unix.EIO},
		{name: "shorter than reported size", size: 8192, device: fakeDevice{readable: 4096, err: io.EOF}, wantRead: 8192, wantErr: io.EOF},
	} {
		t.Run(tc.name, func(t *testing.T) {
			err := readHead(&tc.device, tc.size)
			require.ErrorIs(t, err, tc.wantErr)
			require.Equal(t, tc.wantRead, tc.device.requested)
			require.LessOrEqual(t, tc.device.largest, chunk)
		})
	}
}
