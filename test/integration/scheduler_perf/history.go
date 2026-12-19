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
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strings"
	"sync"
	"time"

	"k8s.io/client-go/ktesting"
)

var (
	// thresholdHistoryURL is the Prow job history page of a periodic job.
	// If set, thresholds are checked against the median of previous runs and the current run.
	thresholdHistoryURL string
	// thresholdHistoryRuns is the number of previous runs to use.
	thresholdHistoryRuns int
	// thresholdSafetyMargin is the percentage by which thresholds get relaxed
	// when no median is available.
	thresholdSafetyMargin float64

	historyCache   = map[string][]DataItems{}
	historyCacheMu sync.Mutex

	historyBuildsRE = regexp.MustCompile(`(?s)allBuilds\s*=\s*(\[.*?\]);`)
)

const (
	gcsAPI      = "https://storage.googleapis.com"
	historyHTTP = 2 * time.Minute
)

type historyBuild struct {
	ID     string
	Result string
}

// historyBaseline returns a function which computes the median of a data item
// bucket over previous runs of the job and the current run. It returns nil if the history mode is
// disabled. If the history cannot be retrieved or has no matching data, the
// returned function reports no baseline and the current value gets used.
func historyBaseline(tCtx ktesting.TContext, topicName string) func(DataItem, string) (float64, bool) {
	if thresholdHistoryURL == "" {
		return nil
	}
	runs, err := loadHistory(tCtx, thresholdHistoryURL, topicName, thresholdHistoryRuns)
	if err != nil {
		tCtx.Logf("Falling back to current run for threshold check, loading history from %s failed: %v", thresholdHistoryURL, err)
		return nil
	}
	return func(item DataItem, bucket string) (float64, bool) {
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
		if len(values) < 2 {
			// Only the current run, not a median.
			return 0, false
		}
		return median(values), true
	}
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

// parseHistoryURL splits a Prow job history URL like
// https://prow.k8s.io/job-history/gs/kubernetes-ci-logs/logs/job into bucket and prefix.
func parseHistoryURL(historyURL string) (bucket, prefix string, err error) {
	u, err := url.Parse(historyURL)
	if err != nil {
		return "", "", err
	}
	_, rest, found := strings.Cut(u.Path, "/job-history/gs/")
	if !found {
		return "", "", fmt.Errorf("%q is not a Prow job history URL (expected .../job-history/gs/<bucket>/<path>)", historyURL)
	}
	bucket, prefix, found = strings.Cut(strings.Trim(rest, "/"), "/")
	if !found || bucket == "" || prefix == "" {
		return "", "", fmt.Errorf("%q does not contain bucket and job path", historyURL)
	}
	return bucket, prefix, nil
}

// loadHistory returns the data of the most recent finished runs for the given
// topic. Results are cached because several threshold checks share them.
func loadHistory(tCtx ktesting.TContext, historyURL, topicName string, maxRuns int) ([]DataItems, error) {
	historyCacheMu.Lock()
	defer historyCacheMu.Unlock()
	key := fmt.Sprintf("%s|%s|%d", historyURL, topicName, maxRuns)
	if runs, ok := historyCache[key]; ok {
		return runs, nil
	}

	if dir, ok := strings.CutPrefix(historyURL, "file://"); ok {
		runs, err := loadHistoryFromDir(tCtx, dir, topicName, maxRuns)
		if err == nil {
			historyCache[key] = runs
		}
		return runs, err
	}

	bucket, prefix, err := parseHistoryURL(historyURL)
	if err != nil {
		return nil, err
	}
	ctx, cancel := context.WithTimeout(tCtx, historyHTTP)
	defer cancel()

	page, err := httpGet(ctx, historyURL)
	if err != nil {
		return nil, err
	}
	builds, err := parseBuilds(page)
	if err != nil {
		return nil, err
	}

	// Newest first. Build IDs are increasing decimal numbers; compare by length first so that numeric order holds without parsing.
	sort.Slice(builds, func(i, j int) bool {
		if len(builds[i].ID) != len(builds[j].ID) {
			return len(builds[i].ID) > len(builds[j].ID)
		}
		return builds[i].ID > builds[j].ID
	})

	var runs []DataItems
	for _, build := range builds {
		if len(runs) >= maxRuns {
			break
		}
		if build.Result != "SUCCESS" && build.Result != "FAILURE" {
			continue
		}
		items, err := loadRun(ctx, bucket, prefix+"/"+build.ID, topicName)
		if err != nil {
			tCtx.Logf("Skipping run %s in history: %v", build.ID, err)
			continue
		}
		runs = append(runs, items)
	}
	tCtx.Logf("Loaded %d previous runs of topic %q from %s for threshold checks", len(runs), topicName, historyURL)
	historyCache[key] = runs
	return runs, nil
}

// loadHistoryFromDir reads runs from a local directory laid out like a job in
// GCS: <dir>/<build ID>/finished.json and <dir>/<build ID>/artifacts/*.json.
func loadHistoryFromDir(tCtx ktesting.TContext, dir, topicName string, maxRuns int) ([]DataItems, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	var ids []string
	for _, entry := range entries {
		if entry.IsDir() {
			ids = append(ids, entry.Name())
		}
	}
	sort.Slice(ids, func(i, j int) bool {
		if len(ids[i]) != len(ids[j]) {
			return len(ids[i]) > len(ids[j])
		}
		return ids[i] > ids[j]
	})

	var runs []DataItems
	for _, id := range ids {
		if len(runs) >= maxRuns {
			break
		}
		var finished struct{ Result string }
		if data, err := os.ReadFile(filepath.Join(dir, id, "finished.json")); err != nil || json.Unmarshal(data, &finished) != nil ||
			(finished.Result != "SUCCESS" && finished.Result != "FAILURE") {
			continue
		}
		files, err := filepath.Glob(filepath.Join(dir, id, "artifacts", "BenchmarkPerfScheduling_benchmark_"+topicName+"_*.json"))
		files = slices.DeleteFunc(files, func(f string) bool { return !artifactRE(topicName).MatchString(filepath.Base(f)) })
		if err != nil || len(files) == 0 {
			tCtx.Logf("Skipping run %s in history: no artifact for topic %q", id, topicName)
			continue
		}
		data, err := os.ReadFile(files[0])
		if err != nil {
			return nil, err
		}
		var items DataItems
		if err := json.Unmarshal(data, &items); err != nil {
			return nil, fmt.Errorf("parse %s: %w", files[0], err)
		}
		runs = append(runs, items)
	}
	return runs, nil
}

func parseBuilds(page []byte) ([]historyBuild, error) {
	m := historyBuildsRE.FindSubmatch(page)
	if m == nil {
		return nil, fmt.Errorf("no build list found in job history page")
	}
	var builds []historyBuild
	if err := json.Unmarshal(m[1], &builds); err != nil {
		return nil, fmt.Errorf("parse build list: %w", err)
	}
	return builds, nil
}

// loadRun reads BenchmarkPerfScheduling_benchmark_<topic>_<timestamp>.json from the artifacts of one run.
func loadRun(ctx context.Context, bucket, runPath, topicName string) (DataItems, error) {
	var items DataItems
	artifacts := runPath + "/artifacts/"
	namePrefix := "BenchmarkPerfScheduling_benchmark_" + topicName + "_"
	listURL := fmt.Sprintf("%s/storage/v1/b/%s/o?prefix=%s&fields=items(name)", gcsAPI, url.PathEscape(bucket), url.QueryEscape(artifacts+namePrefix))
	body, err := httpGet(ctx, listURL)
	if err != nil {
		return items, err
	}
	var list struct {
		Items []struct{ Name string }
	}
	if err := json.Unmarshal(body, &list); err != nil {
		return items, fmt.Errorf("parse artifact list: %w", err)
	}
	nameRE := artifactRE(topicName)
	for _, item := range list.Items {
		if !nameRE.MatchString(strings.TrimPrefix(item.Name, artifacts)) {
			continue
		}
		data, err := httpGet(ctx, fmt.Sprintf("%s/%s/%s", gcsAPI, url.PathEscape(bucket), escapePath(item.Name)))
		if err != nil {
			return items, err
		}
		if err := json.Unmarshal(data, &items); err != nil {
			return items, fmt.Errorf("parse %s: %w", item.Name, err)
		}
		return items, nil
	}
	return items, fmt.Errorf("no %s*.json artifact", namePrefix)
}

// artifactRE matches the JSON file name of a topic. Topic names may be
// prefixes of each other (dra, dra_experimental), so insist on the timestamp following.
func artifactRE(topicName string) *regexp.Regexp {
	return regexp.MustCompile(`^BenchmarkPerfScheduling_benchmark_` + regexp.QuoteMeta(topicName) + `_\d{4}-\d\d-\d\dT[^_/]*\.json$`)
}

func escapePath(p string) string {
	parts := strings.Split(p, "/")
	for i, part := range parts {
		parts[i] = url.PathEscape(part)
	}
	return strings.Join(parts, "/")
}

func httpGet(ctx context.Context, u string) ([]byte, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u, nil)
	if err != nil {
		return nil, err
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("GET %s: %s", u, resp.Status)
	}
	return io.ReadAll(resp.Body)
}
