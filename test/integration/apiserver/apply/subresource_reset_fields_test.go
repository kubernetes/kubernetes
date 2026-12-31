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

package apiserver

import (
	"context"
	"encoding/json"
	"fmt"
	"testing"

	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
)

// TestApplyPodSubresourceDroppedFieldsNotOwned makes sure that fields the
// pods/resize and pods/ephemeralcontainers strategies drop are not recorded in
// managedFields, and so can't conflict with a later apply on the pod itself.
func TestApplyPodSubresourceDroppedFieldsNotOwned(t *testing.T) {
	client, closeFn := setup(t)
	defer closeFn()

	const ns = "default"
	tests := []struct {
		subresource string
		manager     string
		body        string
		// ownedField is a field the subresource must keep owning.
		ownedPaths [][]string
		// droppedPaths are sent in the payload but not persisted.
		droppedPaths [][]string
	}{
		{
			subresource: "resize",
			manager:     "resizer",
			body: `{"apiVersion":"v1","kind":"Pod","metadata":{"name":"%s","labels":{"team":"x"}},
				"spec":{"activeDeadlineSeconds":4,"containers":[{"name":"c1","image":"nginx:9","resources":{"requests":{"cpu":"150m"}},"resizePolicy":[{"resourceName":"cpu","restartPolicy":"NotRequired"}]}]}}`,
			ownedPaths: [][]string{
				{"f:spec", "f:containers", `k:{"name":"c1"}`, "f:resources"},
				{"f:spec", "f:containers", `k:{"name":"c1"}`, "f:resizePolicy"},
			},
			droppedPaths: [][]string{{"f:spec", "f:containers", `k:{"name":"c1"}`, "f:image"}},
		},
		{
			subresource: "ephemeralcontainers",
			manager:     "debugger",
			body: `{"apiVersion":"v1","kind":"Pod","metadata":{"name":"%s","labels":{"team":"x"}},
				"spec":{"activeDeadlineSeconds":4,"ephemeralContainers":[{"name":"dbg","image":"busybox","terminationMessagePolicy":"File"}]}}`,
			ownedPaths: [][]string{{"f:spec", "f:ephemeralContainers"}},
		},
	}
	for _, tc := range tests {
		t.Run(tc.subresource, func(t *testing.T) {
			name := "p-" + tc.subresource
			pod := `{"apiVersion":"v1","kind":"Pod","metadata":{"name":"` + name + `"},"spec":{"containers":[{"name":"c1","image":"nginx:1","resizePolicy":[{"resourceName":"cpu","restartPolicy":"NotRequired"}],"resources":{"requests":{"cpu":"100m"},"limits":{"cpu":"200m"}}}]}}`
			if _, err := client.CoreV1().RESTClient().Post().Namespace(ns).Resource("pods").
				SetHeader("Content-Type", "application/json").Body([]byte(pod)).Do(context.TODO()).Get(); err != nil {
				t.Fatalf("creating pod: %v", err)
			}

			body := []byte(fmt.Sprintf(tc.body, name))
			if _, err := client.CoreV1().RESTClient().Patch(types.ApplyPatchType).Namespace(ns).Resource("pods").
				Name(name).SubResource(tc.subresource).
				Param("fieldManager", tc.manager).Param("force", "true").
				Body(body).Do(context.TODO()).Get(); err != nil {
				t.Fatalf("applying to %s: %v", tc.subresource, err)
			}

			got, err := client.CoreV1().Pods(ns).Get(context.TODO(), name, metav1.GetOptions{})
			if err != nil {
				t.Fatal(err)
			}
			found := false
			for _, e := range got.ManagedFields {
				if e.Manager != tc.manager || e.Subresource != tc.subresource {
					continue
				}
				found = true
				var fields map[string]any
				if err := json.Unmarshal(e.FieldsV1.GetRawBytes(), &fields); err != nil {
					t.Fatal(err)
				}
				for _, path := range append([][]string{{"f:metadata", "f:labels"}, {"f:spec", "f:activeDeadlineSeconds"}}, tc.droppedPaths...) {
					if hasPath(fields, path) {
						t.Errorf("%s manager owns %v: %s", tc.subresource, path, e.FieldsV1.GetRawBytes())
					}
				}
				for _, path := range tc.ownedPaths {
					if !hasPath(fields, path) {
						t.Errorf("%s manager should own %v: %s", tc.subresource, path, e.FieldsV1.GetRawBytes())
					}
				}
			}
			if !found {
				t.Fatalf("no managedFields entry for manager %q: %v", tc.manager, got.ManagedFields)
			}

			// Applying the dropped fields on the pod itself must not conflict.
			main := `{"apiVersion":"v1","kind":"Pod","metadata":{"name":"` + name + `","labels":{"team":"x"}},"spec":{"activeDeadlineSeconds":4}}`
			_, err = client.CoreV1().RESTClient().Patch(types.ApplyPatchType).Namespace(ns).Resource("pods").
				Name(name).Param("fieldManager", "owner").Body([]byte(main)).Do(context.TODO()).Get()
			if apierrors.IsConflict(err) {
				t.Fatalf("apply on pods conflicted with %s manager: %v", tc.subresource, err)
			}
			if err != nil {
				t.Fatalf("apply on pods: %v", err)
			}
		})
	}
}

func hasPath(fields map[string]any, path []string) bool {
	var cur any = fields
	for _, p := range path {
		m, ok := cur.(map[string]any)
		if !ok {
			return false
		}
		if cur, ok = m[p]; !ok {
			return false
		}
	}
	return true
}
