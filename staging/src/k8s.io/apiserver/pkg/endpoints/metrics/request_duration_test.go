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

package metrics

import (
	"net/http"
	"net/http/httptest"
	"testing"
	"testing/synctest"
	"time"

	restful "github.com/emicklei/go-restful/v3"
	"github.com/stretchr/testify/require"

	"k8s.io/apiserver/pkg/endpoints/request"
	"k8s.io/component-base/metrics/legacyregistry"
	"k8s.io/component-base/metrics/testutil"
)

func TestInstrumentRouteRequestDuration(t *testing.T) {
	Register()
	for _, tc := range []struct {
		name, query, dryRun string
	}{
		{"persisted", "", ""},
		{"dry run", "?dryRun=All", "All"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			Reset()
			t.Cleanup(Reset)
			synctest.Test(t, func(t *testing.T) {
				ctx := request.WithReceivedTimestamp(t.Context(), time.Now().Add(-1500*time.Millisecond))
				ctx = request.WithLatencyTrackers(ctx)
				// Queue wait is part of the total request duration.
				request.TrackAPFQueueWaitLatency(ctx, 500*time.Millisecond)

				req := httptest.NewRequestWithContext(ctx, http.MethodPost, "/apis/apps/v1/namespaces/ns/deployments"+tc.query, nil)
				handler := InstrumentRouteFunc("POST", "apps", "v1", "deployments", "", "resource", APIServerComponent, false, "",
					func(_ *restful.Request, resp *restful.Response) { resp.WriteHeader(http.StatusCreated) })
				handler(restful.NewRequest(req), restful.NewResponse(httptest.NewRecorder()))

				labels := map[string]string{
					"group": "apps", "version": "v1", "resource": "deployments", "subresource": "",
					"verb": "POST", "scope": "resource", "component": "apiserver", "dry_run": tc.dryRun,
				}
				const name = "apiserver_request_duration_seconds"
				vec, err := testutil.GetHistogramVecFromGatherer(legacyregistry.DefaultGatherer, name, labels)
				require.NoError(t, err)
				require.Len(t, vec, 1, "%s labels %v", name, labels)
				require.Equal(t, uint64(1), vec[0].GetSampleCount(), "%s sample count", name)
				require.Equal(t, 1.5, vec[0].GetSampleSum(), "%s seconds", name)
			})
		})
	}
}
