/*
Copyright 2026 The Kubernetes Authors.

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

package phases

import (
	"os"
	"path/filepath"
	"testing"
)

// etcdDirResetData is a resetData that reports a recorded etcd data directory.
type etcdDirResetData struct {
	testData
	etcdDataDir string
	dryRun      bool
}

func (d *etcdDirResetData) EtcdDataDir() string       { return d.etcdDataDir }
func (d *etcdDirResetData) SetEtcdDataDir(dir string) { d.etcdDataDir = dir }
func (d *etcdDirResetData) DryRun() bool              { return d.dryRun }

func TestRunRemoveETCDMemberDirPhase(t *testing.T) {
	tests := []struct {
		name          string
		dryRun        bool
		noRecord      bool
		expectEmptied bool
	}{
		{
			name:          "the contents of the data directory are deleted",
			expectEmptied: true,
		},
		{
			name:          "a dry run keeps the contents of the data directory",
			dryRun:        true,
			expectEmptied: false,
		},
		{
			name:          "nothing is deleted when remove-etcd-member recorded no directory",
			noRecord:      true,
			expectEmptied: false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			dataDir := t.TempDir()
			member := filepath.Join(dataDir, "member")
			if err := os.MkdirAll(filepath.Join(member, "snap"), 0700); err != nil {
				t.Fatalf("failed to populate the etcd data directory: %v", err)
			}
			if err := os.WriteFile(filepath.Join(member, "snap", "db"), []byte("data"), 0600); err != nil {
				t.Fatalf("failed to populate the etcd data directory: %v", err)
			}

			recorded := dataDir
			if tc.noRecord {
				recorded = ""
			}
			data := &etcdDirResetData{etcdDataDir: recorded, dryRun: tc.dryRun}
			if err := runRemoveETCDMemberDirPhase(data); err != nil {
				t.Fatalf("runRemoveETCDMemberDirPhase returned an error: %v", err)
			}

			// The directory itself must survive, etcd is restarted into it on a later init.
			if _, err := os.Stat(dataDir); err != nil {
				t.Errorf("the etcd data directory itself was removed: %v", err)
			}

			empty, err := IsDirEmpty(dataDir)
			if err != nil {
				t.Fatalf("failed to read the etcd data directory: %v", err)
			}
			if empty != tc.expectEmptied {
				t.Errorf("expected the etcd data directory to be empty: %t, got: %t", tc.expectEmptied, empty)
			}
		})
	}
}

func TestRunRemoveETCDMemberDirPhaseInvalidData(t *testing.T) {
	if err := runRemoveETCDMemberDirPhase(nil); err == nil {
		t.Error("expected an error for an invalid data struct, got none")
	}
}
