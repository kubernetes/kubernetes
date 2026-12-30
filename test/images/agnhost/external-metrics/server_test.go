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

package externalmetrics

import (
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
)

func serve(handler http.HandlerFunc, target string) int {
	w := httptest.NewRecorder()
	handler(w, httptest.NewRequest(http.MethodGet, target, nil))
	return w.Code
}

func TestUpdateMetricWithLabels(t *testing.T) {
	provider = NewConfigurableProvider()
	const labels = "labels=env=prod,region=us-west,team=a"
	if code := serve(createMetric, "/create/m?value=1&"+labels); code != http.StatusCreated {
		t.Fatalf("create: got status %d", code)
	}
	// Map iteration order is random, so a single request could pass by chance.
	for range 100 {
		if code := serve(setMetric, "/set/m?value=2&"+labels); code != http.StatusOK {
			t.Fatalf("set: got status %d", code)
		}
		if code := serve(failMetric, "/fail/m?fail=false&"+labels); code != http.StatusOK {
			t.Fatalf("fail: got status %d", code)
		}
	}
}

// TestReadWhileUpdating needs -race to catch unsynchronized access.
func TestReadWhileUpdating(t *testing.T) {
	provider = NewConfigurableProvider()
	provider.createMetric("m", nil, 1, false)
	var wg sync.WaitGroup
	for _, request := range []struct {
		handler http.HandlerFunc
		target  string
	}{
		{handleMetrics, "/apis/external.metrics.k8s.io/v1beta1/namespaces/default/m"},
		{setMetric, "/set/m?value=2"},
		{failMetric, "/fail/m?fail=false"},
	} {
		wg.Go(func() {
			for range 100 {
				if code := serve(request.handler, request.target); code != http.StatusOK {
					t.Errorf("%s: got status %d", request.target, code)
				}
			}
		})
	}
	wg.Wait()
}
