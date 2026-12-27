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
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"
	testexec "k8s.io/utils/exec/testing"
)

func TestFormatGuard(t *testing.T) {
	blank := makeFakeOutput("", testexec.FakeExitError{Status: 2})
	formatted := makeFakeOutput("TYPE=ext4\n", nil)
	for _, tc := range []struct {
		name          string
		readOnly      bool
		first, second testexec.FakeAction
		wantFormat    string
		confirmError  string
	}{
		{name: "blank", first: blank, second: blank},
		{name: "read-only", readOnly: true, first: blank, confirmError: "read-only"},
		{name: "already formatted", first: formatted, wantFormat: "ext4", confirmError: "first blkid probe detected"},
		{name: "formatted between probes", first: blank, second: formatted, confirmError: "second blkid probe detected"},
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

			err = guard.confirm()
			if tc.confirmError != "" {
				require.ErrorContains(t, err, tc.confirmError)
			} else {
				require.NoError(t, err)
			}
			require.Equal(t, len(exec.CommandScript), exec.CommandCalls)
		})
	}
}
