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
	"fmt"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/client-go/rest"
	"k8s.io/klog/v2/ktesting"
)

func TestClientWithHTTPClient(t *testing.T) {
	gvr := schema.GroupVersionResource{Group: "group", Version: "v1", Resource: "resource"}

	var otherCalled atomic.Bool
	other := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		otherCalled.Store(true)
		w.WriteHeader(http.StatusOK)
	}))
	defer other.Close()

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		http.Redirect(w, req, other.URL+req.URL.Path, http.StatusFound)
	}))
	defer server.Close()

	_, ctx := ktesting.NewTestContext(t)
	cfg := &rest.Config{Host: server.URL}
	httpClient, err := rest.HTTPClientFor(cfg)
	if err != nil {
		t.Fatal(err)
	}
	httpClient.CheckRedirect = func(req *http.Request, via []*http.Request) error {
		return fmt.Errorf("unexpected redirect to %q", req.URL.String())
	}
	client, err := NewForConfigAndClient(cfg, httpClient)
	if err != nil {
		t.Fatal(err)
	}

	_, err = client.Resource(gvr).Namespace("ns").Get(ctx, "owner", metav1.GetOptions{})
	if err == nil {
		t.Fatal("expected error, got nil")
	}
	if otherCalled.Load() {
		t.Fatal("unexpected request to second server")
	}
}
