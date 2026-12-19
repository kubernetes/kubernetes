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

package server

import (
	"net/http"
	"net/http/httptest"
	"testing"

	apirequest "k8s.io/apiserver/pkg/endpoints/request"
)

func TestLongRunningRequestCheck(t *testing.T) {
	additional := func(_ *http.Request, info *apirequest.RequestInfo) bool {
		return info.Subresource == "stream"
	}
	for _, tc := range []struct {
		name  string
		check apirequest.LongRunningRequestCheck
		info  apirequest.RequestInfo
		want  bool
	}{
		{"default watch", nil, apirequest.RequestInfo{Verb: "watch"}, true},
		{"default exec with extension", additional, apirequest.RequestInfo{IsResourceRequest: true, Subresource: "exec"}, true},
		{"custom subresource", additional, apirequest.RequestInfo{IsResourceRequest: true, Subresource: "stream"}, true},
		{"unconfigured subresource", nil, apirequest.RequestInfo{IsResourceRequest: true, Subresource: "stream"}, false},
		{"ordinary request", additional, apirequest.RequestInfo{IsResourceRequest: true, Verb: "get"}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := longRunningRequestCheck(tc.check)(httptest.NewRequest(http.MethodGet, "/", nil), &tc.info); got != tc.want {
				t.Errorf("long-running = %t, want %t", got, tc.want)
			}
		})
	}
}
