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

package metadata

import (
	"context"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/rest"
	"k8s.io/klog/v2/ktesting"
)

var invalidSegments = []string{"/", "%", ".", "..", "a/b"}

func TestClientInvalidName(t *testing.T) {
	gvr := schema.GroupVersionResource{Group: "group", Version: "v1", Resource: "resource"}

	contacted, client, ctx := newInvalidInputTestClient(t)

	methods := map[string]func(ctx context.Context, name string) error{
		"Get": func(ctx context.Context, name string) error {
			_, err := client.Resource(gvr).Namespace("ns").Get(ctx, name, metav1.GetOptions{})
			return err
		},
		"Patch": func(ctx context.Context, name string) error {
			_, err := client.Resource(gvr).Namespace("ns").Patch(ctx, name, types.MergePatchType, []byte(`{}`), metav1.PatchOptions{})
			return err
		},
		"Delete": func(ctx context.Context, name string) error {
			return client.Resource(gvr).Namespace("ns").Delete(ctx, name, metav1.DeleteOptions{})
		},
		"DeleteWithResult": func(ctx context.Context, name string) error {
			_, err := client.Resource(gvr).Namespace("ns").DeleteWithResult(ctx, name, metav1.DeleteOptions{})
			return err
		},
	}

	for method, call := range methods {
		for _, bad := range invalidSegments {
			t.Run(method+"/name="+bad, func(t *testing.T) {
				contacted.Store(false)
				if err := call(ctx, bad); err == nil {
					t.Fatalf("%s: expected error for invalid name %q, got nil", method, bad)
				}
				if contacted.Load() {
					t.Fatalf("%s: server was contacted for invalid name %q", method, bad)
				}
			})
		}
	}
}

func TestClientInvalidNamespace(t *testing.T) {
	gvr := schema.GroupVersionResource{Group: "group", Version: "v1", Resource: "resource"}

	contacted, client, ctx := newInvalidInputTestClient(t)

	methods := map[string]func(ctx context.Context, ns string) error{
		"Get": func(ctx context.Context, ns string) error {
			_, err := client.Resource(gvr).Namespace(ns).Get(ctx, "name", metav1.GetOptions{})
			return err
		},
		"List": func(ctx context.Context, ns string) error {
			_, err := client.Resource(gvr).Namespace(ns).List(ctx, metav1.ListOptions{})
			return err
		},
		"Watch": func(ctx context.Context, ns string) error {
			_, err := client.Resource(gvr).Namespace(ns).Watch(ctx, metav1.ListOptions{})
			return err
		},
		"DeleteCollection": func(ctx context.Context, ns string) error {
			return client.Resource(gvr).Namespace(ns).DeleteCollection(ctx, metav1.DeleteOptions{}, metav1.ListOptions{})
		},
	}

	for method, call := range methods {
		for _, bad := range invalidSegments {
			t.Run(method+"/namespace="+bad, func(t *testing.T) {
				contacted.Store(false)
				if err := call(ctx, bad); err == nil {
					t.Fatalf("%s: expected error for invalid namespace %q, got nil", method, bad)
				}
				if contacted.Load() {
					t.Fatalf("%s: server was contacted for invalid namespace %q; validation must fail closed", method, bad)
				}
			})
		}
	}
}

func newInvalidInputTestClient(t *testing.T) (*atomic.Bool, Interface, context.Context) {
	t.Helper()
	var contacted atomic.Bool
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		contacted.Store(true)
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(s.Close)

	_, ctx := ktesting.NewTestContext(t)
	cfg := ConfigFor(&rest.Config{Host: s.URL})
	return &contacted, NewForConfigOrDie(cfg), ctx
}
