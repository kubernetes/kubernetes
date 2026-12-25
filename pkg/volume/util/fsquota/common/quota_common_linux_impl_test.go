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

package common

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// fakeQuotaTools replaces lsattr and xfs_quota with scripts. The fake lsattr
// reports currentID for every directory. The fake xfs_quota logs its command to
// the returned file and fails "project", like xfsprogs before 6.17 does on ext4
// when the directory contains regular files.
func fakeQuotaTools(t *testing.T, currentID QuotaID, projectFails bool) string {
	t.Helper()
	dir := t.TempDir()
	log := filepath.Join(dir, "log")
	exitCode := 0
	if projectFails {
		exitCode = 1
	}
	writeScript := func(name, body string) string {
		path := filepath.Join(dir, name)
		if err := os.WriteFile(path, []byte("#!/bin/sh\n"+body), 0755); err != nil {
			t.Fatal(err)
		}
		return path
	}
	lsattr := writeScript("lsattr", fmt.Sprintf("echo \"%d --------------e----P-- $2\"\n", currentID))
	xfsQuota := writeScript("xfs_quota", fmt.Sprintf(`for command; do :; done
echo "$command" >> %s
case "$command" in project*) exit %d;; esac
`, log, exitCode))

	oldLsattrCmd, oldQuotaCmd, oldInitialized := lsattrCmd, quotaCmd, quotaCmdInitialized
	t.Cleanup(func() {
		lsattrCmd, quotaCmd, quotaCmdInitialized = oldLsattrCmd, oldQuotaCmd, oldInitialized
	})
	lsattrCmd, quotaCmd, quotaCmdInitialized = lsattr, xfsQuota, true
	return log
}

func TestSetQuotaOnDir(t *testing.T) {
	id := FirstQuota
	testCases := map[string]struct {
		currentID     QuotaID
		projectFails  bool
		expectProject bool
		expectError   bool
	}{
		"new directory": {
			currentID:     0,
			expectProject: true,
		},
		"directory in another project": {
			currentID:     id + 1,
			expectProject: true,
		},
		"project command fails": {
			currentID:     0,
			projectFails:  true,
			expectProject: true,
			expectError:   true,
		},
		"directory already in the project": {
			currentID:    id,
			projectFails: true,
		},
	}
	for name, tc := range testCases {
		t.Run(name, func(t *testing.T) {
			log := fakeQuotaTools(t, tc.currentID, tc.projectFails)
			applier := linuxVolumeQuotaApplier{mountpoint: "/", maxQuota: 1 << 40}

			err := applier.SetQuotaOnDir("/volume", id, -1)
			if (err != nil) != tc.expectError {
				t.Errorf("expected error: %v, got: %v", tc.expectError, err)
			}

			commands, err := os.ReadFile(log)
			if err != nil {
				t.Fatal(err)
			}
			if !strings.Contains(string(commands), "limit -p") {
				t.Errorf("expected the limit to be set, got commands:\n%s", commands)
			}
			if ranProject := strings.Contains(string(commands), "project -s"); ranProject != tc.expectProject {
				t.Errorf("expected project command: %v, got commands:\n%s", tc.expectProject, commands)
			}
		})
	}
}
