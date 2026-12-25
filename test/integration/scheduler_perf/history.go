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

package benchmark

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"

	"k8s.io/client-go/ktesting"
)

var (
	// thresholdHistoryURL is the GCS location of the runs of a periodic job,
	// gs://<bucket>/<job path>. If set, thresholds are checked against the
	// median of previous runs and the current run.
	thresholdHistoryURL string
	// thresholdHistoryRuns is the number of previous runs to use.
	thresholdHistoryRuns int
	// thresholdSafetyMargin is the percentage by which thresholds get relaxed
	// when no median is available.
	thresholdSafetyMargin float64

	historyCache   = map[string][]DataItems{}
	historyCacheMu sync.Mutex

	// gcsAPI is a var for mocking in tests.
	gcsAPI = "https://storage.googleapis.com"
)

const (
	// minInspectedBuilds is the minimum number of most recent builds
	// which are checked for runs of a topic.
	minInspectedBuilds = 20

	// minMedianValues is the minimum number of values, including the current
	// one, for which a median is considered meaningful. With fewer values it is
	// too sensitive to individual slow runs.
	minMedianValues = 5

	// historyTimeout limits loading the history as a whole,
	// historyRequestTimeout a single HTTP request.
	historyTimeout        = 2 * time.Minute
	historyRequestTimeout = 30 * time.Second
)

// errTransient marks errors which are likely to go away when retrying
// (network problems, server errors). All other errors indicate a
// misconfiguration or unexpected data and must not be ignored.
var errTransient = errors.New("transient error")

// baselineFunc returns the median of a data item bucket over the previous runs
// and the current one, together with the number of values used.
type baselineFunc func(item DataItem, bucket string) (median float64, samples int, ok bool)

// historyBaseline returns a function which computes the median of a data item
// bucket over previous runs of the job and the current run. It returns nil if the history mode is
// disabled or if the history could not be retrieved because of a transient
// problem. In that case the current value gets used. Invalid configuration
// or unexpected data are returned as error.
func historyBaseline(tCtx ktesting.TContext, topicName string) (baselineFunc, error) {
	if thresholdHistoryURL == "" {
		return nil, nil
	}
	runs, err := loadHistory(tCtx, thresholdHistoryURL, topicName, thresholdHistoryRuns)
	if err != nil {
		if errors.Is(err, errTransient) {
			tCtx.Logf("Falling back to current run for threshold check, loading history from %s failed: %v", thresholdHistoryURL, err)
			return nil, nil
		}
		return nil, fmt.Errorf("loading history from %s: %w", thresholdHistoryURL, err)
	}
	return func(item DataItem, bucket string) (float64, int, bool) {
		var values []float64
		for _, run := range runs {
			for _, old := range run.DataItems {
				if !sameItem(item, old) {
					continue
				}
				if v, ok := old.Data[bucket]; ok {
					values = append(values, v)
				}
				break
			}
		}
		if v, ok := item.Data[bucket]; ok {
			values = append(values, v)
		}
		if len(values) < minMedianValues {
			return 0, 0, false
		}
		return median(values), len(values), true
	}, nil
}

func sameItem(a, b DataItem) bool {
	if len(a.Labels) == 0 || len(b.Labels) == 0 {
		return false
	}
	for k, v := range a.Labels {
		// Labels not present in old data (e.g. newly added ones) are ignored.
		if bv, ok := b.Labels[k]; ok && bv != v {
			return false
		}
	}
	return a.Labels["Name"] == b.Labels["Name"] && a.Labels["Metric"] == b.Labels["Metric"]
}

func median(values []float64) float64 {
	sorted := append([]float64(nil), values...)
	sort.Float64s(sorted)
	n := len(sorted)
	if n%2 == 1 {
		return sorted[n/2]
	}
	return (sorted[n/2-1] + sorted[n/2]) / 2
}

// parseHistoryURL splits a GCS URL like
// gs://kubernetes-ci-logs/logs/job into bucket and prefix.
func parseHistoryURL(historyURL string) (bucket, prefix string, err error) {
	rest, found := strings.CutPrefix(historyURL, "gs://")
	if !found {
		return "", "", fmt.Errorf("%q is not a GCS URL (expected gs://<bucket>/<job path>)", historyURL)
	}
	bucket, prefix, found = strings.Cut(strings.Trim(rest, "/"), "/")
	if !found || bucket == "" || prefix == "" {
		return "", "", fmt.Errorf("%q does not contain bucket and job path (expected gs://<bucket>/<job path>)", historyURL)
	}
	return bucket, prefix, nil
}

// loadHistory returns the data of the most recent finished runs for the given
// topic, newest first. Results are cached because several threshold checks
// share them. Failures are not cached.
func loadHistory(tCtx ktesting.TContext, historyURL, topicName string, maxRuns int) ([]DataItems, error) {
	historyCacheMu.Lock()
	defer historyCacheMu.Unlock()
	key := fmt.Sprintf("%s|%s|%d", historyURL, topicName, maxRuns)
	if runs, ok := historyCache[key]; ok {
		return runs, nil
	}

	bucket, prefix, err := parseHistoryURL(historyURL)
	if err != nil {
		return nil, err
	}

	// A dedicated client with its own transport, so that idle connections can
	// be closed. Otherwise they linger in http.DefaultTransport for 90 seconds
	// and delay the goroutine leak check at the end of the test.
	transport := http.DefaultTransport.(*http.Transport).Clone()
	client := &http.Client{Transport: transport, Timeout: historyRequestTimeout}
	defer transport.CloseIdleConnections()
	ctx, cancel := context.WithTimeout(tCtx, historyTimeout)
	defer cancel()
	gcs := gcsReader{client: client, bucket: bucket}

	ids, err := gcs.listBuilds(ctx, prefix)
	if err != nil {
		return nil, err
	}
	if len(ids) == 0 {
		return nil, fmt.Errorf("no builds found in bucket %q under %q, is the job name correct?", bucket, prefix)
	}

	// A topic which is new or was disabled for a while has fewer than maxRuns
	// runs. Don't walk the entire history for it (two requests per build)
	// and don't mix in stale runs.
	ids = ids[:min(len(ids), max(2*maxRuns, minInspectedBuilds))]

	var runs []DataItems
	for _, id := range ids {
		if len(runs) >= maxRuns {
			break
		}
		items, ok, err := loadRun(ctx, gcs, prefix+"/"+id, topicName)
		if err != nil {
			return nil, fmt.Errorf("run %s: %w", id, err)
		}
		if ok {
			runs = append(runs, items)
		}
	}
	tCtx.Logf("Loaded %d previous runs of topic %q from %s for threshold checks", len(runs), topicName, historyURL)
	historyCache[key] = runs
	return runs, nil
}

// loadRun reads BenchmarkPerfScheduling_benchmark_<topic>_<timestamp>.json from
// the artifacts of one finished run. It returns false if the run is
// unfinished or has no such artifact.
func loadRun(ctx context.Context, gcs gcsReader, runPath, topicName string) (DataItems, bool, error) {
	var items DataItems
	data, found, err := gcs.read(ctx, runPath+"/finished.json")
	if err != nil || !found {
		return items, false, err
	}
	var finished struct{ Result string }
	if err := json.Unmarshal(data, &finished); err != nil {
		return items, false, fmt.Errorf("parse finished.json: %w", err)
	}
	if finished.Result != "SUCCESS" && finished.Result != "FAILURE" {
		return items, false, nil
	}

	artifacts := runPath + "/artifacts/"
	names, err := gcs.listObjects(ctx, artifacts+"BenchmarkPerfScheduling_benchmark_"+topicName+"_")
	if err != nil {
		return items, false, err
	}
	nameRE := artifactRE(topicName)
	for _, name := range names {
		if !nameRE.MatchString(strings.TrimPrefix(name, artifacts)) {
			continue
		}
		data, found, err := gcs.read(ctx, name)
		if err != nil || !found {
			return items, false, err
		}
		if err := json.Unmarshal(data, &items); err != nil {
			return items, false, fmt.Errorf("parse %s: %w", name, err)
		}
		return items, true, nil
	}
	return items, false, nil
}

// artifactRE matches the JSON file name of a topic. Topic names may be
// prefixes of each other (dra, dra_experimental), so insist on the timestamp following.
func artifactRE(topicName string) *regexp.Regexp {
	return regexp.MustCompile(`^BenchmarkPerfScheduling_benchmark_` + regexp.QuoteMeta(topicName) + `_\d{4}-\d\d-\d\dT[^_/]*\.json$`)
}

// gcsReader reads from a public GCS bucket via the JSON API.
type gcsReader struct {
	client *http.Client
	bucket string
}

type gcsListing struct {
	Prefixes      []string
	Items         []struct{ Name string }
	NextPageToken string
}

// listBuilds returns the build IDs below the job prefix, newest first.
// Build IDs are increasing decimal numbers; compare by length first so that
// numeric order holds without parsing.
func (g gcsReader) listBuilds(ctx context.Context, prefix string) ([]string, error) {
	var ids []string
	err := g.list(ctx, url.Values{"prefix": {prefix + "/"}, "delimiter": {"/"}, "fields": {"prefixes,nextPageToken"}}, func(l gcsListing) {
		for _, p := range l.Prefixes {
			if id := strings.Trim(strings.TrimPrefix(p, prefix+"/"), "/"); id != "" {
				ids = append(ids, id)
			}
		}
	})
	sort.Slice(ids, func(i, j int) bool {
		if len(ids[i]) != len(ids[j]) {
			return len(ids[i]) > len(ids[j])
		}
		return ids[i] > ids[j]
	})
	return ids, err
}

// listObjects returns the names of all objects starting with prefix.
func (g gcsReader) listObjects(ctx context.Context, prefix string) ([]string, error) {
	var names []string
	err := g.list(ctx, url.Values{"prefix": {prefix}, "fields": {"items(name),nextPageToken"}}, func(l gcsListing) {
		for _, item := range l.Items {
			names = append(names, item.Name)
		}
	})
	return names, err
}

// list follows all pages of a listing.
func (g gcsReader) list(ctx context.Context, query url.Values, handle func(gcsListing)) error {
	for {
		body, found, err := g.get(ctx, fmt.Sprintf("%s/storage/v1/b/%s/o?%s", gcsAPI, url.PathEscape(g.bucket), query.Encode()))
		if err != nil {
			return err
		}
		if !found {
			return fmt.Errorf("bucket %q not found", g.bucket)
		}
		var l gcsListing
		if err := json.Unmarshal(body, &l); err != nil {
			return fmt.Errorf("parse listing: %w", err)
		}
		handle(l)
		if l.NextPageToken == "" {
			return nil
		}
		query.Set("pageToken", l.NextPageToken)
	}
}

// read returns the content of an object. It returns false if the object does not exist.
func (g gcsReader) read(ctx context.Context, name string) ([]byte, bool, error) {
	return g.get(ctx, fmt.Sprintf("%s/storage/v1/b/%s/o/%s?alt=media", gcsAPI, url.PathEscape(g.bucket), url.PathEscape(name)))
}

func (g gcsReader) get(ctx context.Context, u string) ([]byte, bool, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return nil, false, err
	}
	resp, err := g.client.Do(req)
	if err != nil {
		return nil, false, fmt.Errorf("%w: %w", errTransient, err)
	}
	defer func() { _ = resp.Body.Close() }()
	switch {
	case resp.StatusCode == http.StatusNotFound:
		return nil, false, nil
	case resp.StatusCode == http.StatusOK:
		body, err := io.ReadAll(resp.Body)
		if err != nil {
			return nil, false, fmt.Errorf("%w: reading response of GET %s: %w", errTransient, u, err)
		}
		return body, true, nil
	case resp.StatusCode == http.StatusTooManyRequests || resp.StatusCode >= 500:
		return nil, false, fmt.Errorf("%w: GET %s: %s", errTransient, u, resp.Status)
	default:
		return nil, false, fmt.Errorf("GET %s: %s", u, resp.Status)
	}
}
