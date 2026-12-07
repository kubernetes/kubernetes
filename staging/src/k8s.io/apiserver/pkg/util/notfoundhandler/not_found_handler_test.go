/*
Copyright 2021 The Kubernetes Authors.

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

package notfoundhandler

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/serializer"
	"k8s.io/apimachinery/pkg/util/sets"
	genericapifilters "k8s.io/apiserver/pkg/endpoints/filters"
	apirequest "k8s.io/apiserver/pkg/endpoints/request"
)

func TestNotFoundHandler(t *testing.T) {
	isMuxAndDiscoveryCompleteGlobalValue := true
	isMuxAndDiscoveryCompleteTestFn := func(ctx context.Context) bool { return isMuxAndDiscoveryCompleteGlobalValue }
	serializer := serializer.NewCodecFactory(runtime.NewScheme()).WithoutConversion()
	target := New(serializer, isMuxAndDiscoveryCompleteTestFn)

	// scenario 1: pretend the request has been made after the signal has been ready
	req := httptest.NewRequest("GET", "http://apiserver.com/apis/flowcontrol.apiserver.k8s.io/v1beta1", nil)
	rw := httptest.NewRecorder()

	target.ServeHTTP(rw, req)
	resp := rw.Result()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	bodyStr := strings.TrimSuffix(string(body), "\n")

	if resp.StatusCode != 404 {
		t.Fatalf("unexpected status code %d, expected 404", resp.StatusCode)
	}
	if ct := resp.Header.Get("Content-Type"); ct != "application/json" {
		t.Fatalf("unexpected Content-Type %q, expected application/json", ct)
	}
	expectedMsg := `{"kind":"Status","apiVersion":"v1","metadata":{},"status":"Failure","message":"404 page not found","reason":"NotFound","code":404}`
	if bodyStr != expectedMsg {
		t.Fatalf("unexpected response: %v, expected: %v", bodyStr, expectedMsg)
	}

	// scenario 2: pretend the request has been made before the signal has been ready
	isMuxAndDiscoveryCompleteGlobalValue = false
	rw = httptest.NewRecorder()

	target.ServeHTTP(rw, req)
	resp = rw.Result()
	body, err = io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	bodyStr = strings.TrimSuffix(string(body), "\n")
	if resp.StatusCode != 503 {
		t.Fatalf("unexpected status code %d, expected 503", resp.StatusCode)
	}
	expectedMsg = `{"kind":"Status","apiVersion":"v1","metadata":{},"status":"Failure","message":"the request has been made before all known HTTP paths have been installed, please try again","reason":"ServiceUnavailable","details":{"retryAfterSeconds":5},"code":503}`
	if bodyStr != expectedMsg {
		t.Fatalf("unexpected response: %v, expected: %v", bodyStr, expectedMsg)
	}
}

// identifierRecorder records the identifier of every encoder it hands out.
type identifierRecorder struct {
	runtime.NegotiatedSerializer
	identifiers sets.Set[runtime.Identifier]
}

func (r identifierRecorder) EncoderForVersion(encoder runtime.Encoder, gv runtime.GroupVersioner) runtime.Encoder {
	e := r.NegotiatedSerializer.EncoderForVersion(encoder, gv)
	r.identifiers.Insert(e.Identifier())
	return e
}

func TestNotFoundHandlerEncoderIdentifier(t *testing.T) {
	scheme := runtime.NewScheme()
	metav1.AddToGroupVersion(scheme, metav1.SchemeGroupVersion)
	requestInfoFactory := &apirequest.RequestInfoFactory{APIPrefixes: sets.NewString("apis", "api"), GrouplessAPIPrefixes: sets.NewString("api")}

	for _, tc := range []struct {
		name                      string
		isMuxAndDiscoveryComplete bool
		code                      int
	}{
		{
			name:                      "not found",
			isMuxAndDiscoveryComplete: true,
			code:                      http.StatusNotFound,
		},
		{
			name:                      "mux and discovery not complete",
			isMuxAndDiscoveryComplete: false,
			code:                      http.StatusServiceUnavailable,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// With conversion, as in kube-apiserver: the versioning codec keeps every distinct identifier in a package-level map.
			codecs := identifierRecorder{serializer.NewCodecFactory(scheme), sets.New[runtime.Identifier]()}
			target := genericapifilters.WithRequestInfo(New(codecs, func(context.Context) bool { return tc.isMuxAndDiscoveryComplete }), requestInfoFactory)

			for i := range 100 {
				rw := httptest.NewRecorder()
				target.ServeHTTP(rw, httptest.NewRequest(http.MethodGet, fmt.Sprintf("http://apiserver.com/apis/group%d.example.com/v%d/things", i, i), nil))
				if rw.Code != tc.code {
					t.Fatalf("unexpected status code %d, expected %d", rw.Code, tc.code)
				}
			}
			if codecs.identifiers.Len() != 1 {
				t.Fatalf("expected one encoder identifier for 100 distinct paths, got %d", codecs.identifiers.Len())
			}
		})
	}
}
