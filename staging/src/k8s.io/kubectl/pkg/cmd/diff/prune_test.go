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

package diff

import (
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"testing"

	"k8s.io/apimachinery/pkg/api/meta"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/cli-runtime/pkg/resource"
)

func TestTrackerMarkVisitedConcurrent(t *testing.T) {
	tr := newTracker()
	const workers = 16
	const perWorker = 50

	var wg sync.WaitGroup
	wg.Add(workers)
	for w := 0; w < workers; w++ {
		go func(workerID int) {
			defer wg.Done()
			for i := 0; i < perWorker; i++ {
				ns := fmt.Sprintf("ns-%d", workerID)
				uid := types.UID(fmt.Sprintf("uid-%d-%d", workerID, i))
				obj := &unstructured.Unstructured{}
				obj.SetUID(uid)
				obj.SetNamespace(ns)
				info := &resource.Info{
					Namespace: ns,
					Mapping: &meta.RESTMapping{
						Scope: meta.RESTScopeNamespace,
					},
					Object: obj,
				}
				tr.MarkVisited(info)
			}
		}(w)
	}
	wg.Wait()

	if got, want := tr.visitedNamespaces.Len(), workers; got != want {
		t.Fatalf("visitedNamespaces.Len() = %d, want %d", got, want)
	}
	if got, want := tr.visitedUids.Len(), workers*perWorker; got != want {
		t.Fatalf("visitedUids.Len() = %d, want %d", got, want)
	}
}

func TestTrackerMarkVisitedWithConcurrentVisitor(t *testing.T) {
	dir := t.TempDir()
	const numFiles = 20
	filenames := make([]string, 0, numFiles)
	for i := 0; i < numFiles; i++ {
		p := filepath.Join(dir, fmt.Sprintf("cm-%02d.yaml", i))
		content := fmt.Sprintf("apiVersion: v1\nkind: ConfigMap\nmetadata:\n  name: cm-%02d\n  namespace: ns-%02d\n  uid: uid-%02d\n", i, i, i)
		if err := os.WriteFile(p, []byte(content), 0600); err != nil {
			t.Fatalf("write manifest %d: %v", i, err)
		}
		filenames = append(filenames, p)
	}

	tr := newTracker()
	r := resource.NewLocalBuilder().
		Unstructured().
		VisitorConcurrency(8).
		FilenameParam(false, &resource.FilenameOptions{Filenames: filenames}).
		Flatten().
		Do()
	if err := r.Err(); err != nil {
		t.Fatalf("builder error: %v", err)
	}

	err := r.Visit(func(info *resource.Info, err error) error {
		if err != nil {
			return err
		}
		tr.MarkVisited(info)
		return nil
	})
	if err != nil {
		t.Fatalf("visit error: %v", err)
	}

	if got, want := tr.visitedNamespaces.Len(), numFiles; got != want {
		t.Fatalf("visitedNamespaces.Len() = %d, want %d", got, want)
	}
	if got, want := tr.visitedUids.Len(), numFiles; got != want {
		t.Fatalf("visitedUids.Len() = %d, want %d", got, want)
	}
}
