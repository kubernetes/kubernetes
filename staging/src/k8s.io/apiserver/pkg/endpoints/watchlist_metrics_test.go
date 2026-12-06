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

package endpoints

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/require"

	metainternalversion "k8s.io/apimachinery/pkg/apis/meta/internalversion"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/watch"
	genericapifilters "k8s.io/apiserver/pkg/endpoints/filters"
	"k8s.io/apiserver/pkg/endpoints/metrics"
	genericapitesting "k8s.io/apiserver/pkg/endpoints/testing"
	"k8s.io/apiserver/pkg/registry/rest"
	"k8s.io/component-base/metrics/legacyregistry"
	"k8s.io/component-base/metrics/testutil"
)

// fixedWatchStorage returns the same watcher for every watch request.
type fixedWatchStorage struct {
	SimpleRESTStorage
	watcher watch.Interface
}

func (s *fixedWatchStorage) Watch(context.Context, *metainternalversion.ListOptions) (watch.Interface, error) {
	return s.watcher, nil
}

// watchResponseRecorder adds http.CloseNotifier to httptest.ResponseRecorder.
// Without it the API server's response writer wrappers hide http.Flusher and
// the watch cannot start. A non-nil writeErr fails every body write, like a
// client that disconnects after the watch has started.
type watchResponseRecorder struct {
	*httptest.ResponseRecorder
	writeErr error
}

func (r *watchResponseRecorder) CloseNotify() <-chan bool { return nil }

func (r *watchResponseRecorder) Write(b []byte) (int, error) {
	if r.writeErr != nil {
		return 0, r.writeErr
	}
	return r.ResponseRecorder.Write(b)
}

func TestWatchListDurationMetric(t *testing.T) {
	const metricName = "apiserver_watch_list_duration_seconds"
	const watchListQuery = "?watch=true&sendInitialEvents=true&allowWatchBookmarks=true&resourceVersionMatch=NotOlderThan"

	obj := &genericapitesting.Simple{ObjectMeta: metav1.ObjectMeta{Name: "foo"}}
	bookmark := &genericapitesting.Simple{ObjectMeta: metav1.ObjectMeta{ResourceVersion: "10"}}
	initialEventsEnd := &genericapitesting.Simple{ObjectMeta: metav1.ObjectMeta{
		ResourceVersion: "10",
		Annotations:     map[string]string{metav1.InitialEventsAnnotationKey: "true"},
	}}

	newHandler := func(watcher watch.Interface) http.Handler {
		return genericapifilters.WithRequestReceivedTimestamp(
			handle(map[string]rest.Storage{"simples": &fixedWatchStorage{watcher: watcher}}))
	}

	metrics.Register()

	for _, tc := range []struct {
		name  string
		path  string
		scope string
	}{
		{name: "namespace scope", path: "/apis/test.group/version/namespaces/ns/simples", scope: "namespace"},
		{name: "cluster scope", path: "/apis/test.group/version/simples", scope: "cluster"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				metrics.Reset()
				t.Cleanup(metrics.Reset)

				watcher := watch.NewFake()
				rec := &watchResponseRecorder{ResponseRecorder: httptest.NewRecorder()}
				req := httptest.NewRequestWithContext(t.Context(), http.MethodGet, tc.path+watchListQuery, nil)
				done := make(chan struct{})
				go func() {
					defer close(done)
					newHandler(watcher).ServeHTTP(rec, req)
				}()

				// Initial events and an ordinary bookmark must not be observed.
				watcher.Add(obj)
				watcher.Action(watch.Bookmark, bookmark)
				// Let the initial list take 1.5s of fake time before it completes.
				time.Sleep(1500 * time.Millisecond)
				synctest.Wait()
				testutil.AssertHistogramTotalCount(t, metricName, nil, 0)

				watcher.Action(watch.Bookmark, initialEventsEnd)
				synctest.Wait()
				// The only series must carry the request's GVR and scope.
				testutil.AssertHistogramTotalCount(t, metricName, nil, 1)
				vec, err := testutil.GetHistogramVecFromGatherer(legacyregistry.DefaultGatherer, metricName, map[string]string{
					"group":    "test.group",
					"version":  "version",
					"resource": "simples",
					"scope":    tc.scope,
				})
				require.NoError(t, err)
				require.Len(t, vec, 1)
				require.Equal(t, uint64(1), vec[0].GetSampleCount())
				require.Equal(t, 1.5, vec[0].GetSampleSum())

				// Events after the initial list must not be observed.
				watcher.Modify(obj)
				watcher.Action(watch.Bookmark, bookmark)
				watcher.Stop()
				<-done
				require.Equal(t, http.StatusOK, rec.Code)
				testutil.AssertHistogramTotalCount(t, metricName, nil, 1)
			})
		})
	}

	t.Run("not recorded when the bookmark cannot be written", func(t *testing.T) {
		metrics.Reset()
		t.Cleanup(metrics.Reset)

		watcher := watch.NewFakeWithOptions(watch.FakeOptions{ChannelSize: 1})
		watcher.Action(watch.Bookmark, initialEventsEnd)
		watcher.Stop()
		w := &watchResponseRecorder{ResponseRecorder: httptest.NewRecorder(), writeErr: errors.New("client disconnected")}
		req := httptest.NewRequestWithContext(t.Context(), http.MethodGet, "/apis/test.group/version/namespaces/ns/simples"+watchListQuery, nil)
		newHandler(watcher).ServeHTTP(w, req)

		require.Equal(t, http.StatusOK, w.Code, "the watch stream should have started")
		testutil.AssertHistogramTotalCount(t, metricName, nil, 0)
	})
}
