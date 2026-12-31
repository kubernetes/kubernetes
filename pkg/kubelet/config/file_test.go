/*
Copyright 2016 The Kubernetes Authors.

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

package config

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	apiequality "k8s.io/apimachinery/pkg/api/equality"
	"k8s.io/ktesting"
)

func TestExtractFromBadDataFile(t *testing.T) {
	dirName, err := mkTempDir("file-test")
	if err != nil {
		t.Fatalf("unable to create temp dir: %v", err)
	}
	defer removeAll(dirName, t)

	logger, _ := ktesting.NewTestContext(t)
	fileName := filepath.Join(dirName, "test_pod_config")
	err = os.WriteFile(fileName, []byte{1, 2, 3}, 0555)
	if err != nil {
		t.Fatalf("unable to write test file %#v", err)
	}

	ch := make(chan sourceUpdate, 1)
	lw := newSourceFile(fileName, "localhost", time.Millisecond, ch)
	err = lw.listConfig(logger)
	if err == nil {
		t.Fatalf("expected error, got nil")
	}
	expectEmptyChannel(t, ch)
}

func TestExtractFromEmptyDir(t *testing.T) {
	dirName, err := mkTempDir("file-test")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	defer removeAll(dirName, t)

	logger, _ := ktesting.NewTestContext(t)
	ch := make(chan sourceUpdate, 1)
	lw := newSourceFile(dirName, "localhost", time.Millisecond, ch)
	err = lw.listConfig(logger)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	update, ok := <-ch
	if !ok {
		t.Fatalf("unexpected type: %#v", update)
	}
	expected := createSourceUpdate() // Expect empty update.
	if !apiequality.Semantic.DeepEqual(expected, update) {
		t.Fatalf("expected %#v, got %#v", expected, update)
	}
}

func TestListConfigClearsStoreWhenManifestsDisappear(t *testing.T) {
	const podManifest = `apiVersion: v1
kind: Pod
metadata:
  name: first-pod
spec:
  containers:
  - name: test
    image: test
`
	for _, tc := range []struct {
		name       string
		removePath bool
		wantErr    bool
	}{
		{name: "empty directory"},
		{name: "missing path", removePath: true, wantErr: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dirName, err := mkTempDir("file-test")
			if err != nil {
				t.Fatalf("unable to create temp dir: %v", err)
			}
			defer removeAll(dirName, t)

			manifestPath := filepath.Join(dirName, "pod.yaml")
			if err := os.WriteFile(manifestPath, []byte(podManifest), 0600); err != nil {
				t.Fatalf("unable to write pod manifest: %v", err)
			}

			logger, _ := ktesting.NewTestContext(t)
			ch := make(chan sourceUpdate, 10)
			lw := newSourceFile(dirName, "localhost", time.Hour, ch)

			if err := lw.listConfig(logger); err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			update := <-ch
			if len(update.Pods) != 1 {
				t.Fatalf("expected 1 pod, got %d", len(update.Pods))
			}

			if tc.removePath {
				if err := os.RemoveAll(dirName); err != nil {
					t.Fatalf("unable to remove dir: %v", err)
				}
			} else {
				if err := os.Remove(manifestPath); err != nil {
					t.Fatalf("unable to remove pod manifest: %v", err)
				}
			}

			err = lw.listConfig(logger)
			if tc.wantErr && err == nil {
				t.Fatalf("expected error, got nil")
			}
			if !tc.wantErr && err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			update = <-ch
			if len(update.Pods) != 0 {
				t.Fatalf("expected empty update, got %d pods", len(update.Pods))
			}
			if objects := lw.store.List(); len(objects) != 0 {
				t.Fatalf("expected empty store, got %d objects", len(objects))
			}
		})
	}
}

func mkTempDir(prefix string) (string, error) {
	return os.MkdirTemp(os.TempDir(), prefix)
}

func removeAll(dir string, t *testing.T) {
	if err := os.RemoveAll(dir); err != nil {
		t.Fatalf("unable to remove dir %s: %v", dir, err)
	}
}
