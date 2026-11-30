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

package goroutineleak

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"regexp"
	"runtime/pprof"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/google/pprof/profile"

	v1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/client-go/kubernetes/fake"
	restclient "k8s.io/client-go/rest"
)

// leakProfile encodes samples the way runtime/pprof writes the goroutineleak
// profile. Each sample is a count and a stack of function names, innermost
// first.
func leakProfile(t *testing.T, sampleType string, samples ...sample) []byte {
	t.Helper()
	p := &profile.Profile{
		SampleType: []*profile.ValueType{{Type: sampleType, Unit: "count"}},
		PeriodType: &profile.ValueType{Type: sampleType, Unit: "count"},
		Period:     1,
	}
	functions := map[string]*profile.Function{}
	for _, s := range samples {
		ps := &profile.Sample{Value: []int64{s.count}}
		for _, name := range s.stack {
			fn, ok := functions[name]
			if !ok {
				fn = &profile.Function{ID: uint64(len(functions) + 1), Name: name, Filename: "/src/" + name + ".go"}
				functions[name] = fn
				p.Function = append(p.Function, fn)
			}
			loc := &profile.Location{ID: uint64(len(p.Location) + 1), Line: []profile.Line{{Function: fn, Line: 13}}}
			p.Location = append(p.Location, loc)
			ps.Location = append(ps.Location, loc)
		}
		p.Sample = append(p.Sample, ps)
	}
	var buf bytes.Buffer
	if err := p.Write(&buf); err != nil {
		t.Fatalf("writing profile: %v", err)
	}
	return buf.Bytes()
}

type sample struct {
	count int64
	stack []string
}

func TestParseProfile(t *testing.T) {
	body := leakProfile(t, "goroutineleak",
		sample{1, []string{"runtime.gopark", "runtime.chansend", "main.leakOnSend", "runtime.goexit"}},
		sample{3, []string{"runtime.gopark", "runtime.chanrecv", "main.leakForever", "runtime.goexit"}},
		sample{2, []string{"runtime.gopark", "runtime.goexit"}},
	)
	res, err := Parse("kube-apiserver", body)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if res.Total != 6 {
		t.Errorf("Total = %d, want 6", res.Total)
	}
	// Sorted most frequent first, runtime frames skipped unless nothing else is left.
	want := []Leak{
		{Count: 3, Function: "main.leakForever", Location: "/src/main.leakForever.go:13"},
		{Count: 2, Function: "runtime.gopark", Location: "/src/runtime.gopark.go:13"},
		{Count: 1, Function: "main.leakOnSend", Location: "/src/main.leakOnSend.go:13"},
	}
	if len(res.Leaks) != len(want) {
		t.Fatalf("Leaks = %+v, want %+v", res.Leaks, want)
	}
	for i := range want {
		if res.Leaks[i] != want[i] {
			t.Errorf("Leaks[%d] = %+v, want %+v", i, res.Leaks[i], want[i])
		}
	}
}

func TestParseEmptyProfile(t *testing.T) {
	res, err := Parse("kube-apiserver", leakProfile(t, "goroutineleak"))
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if res.Total != 0 {
		t.Errorf("Total = %d, want 0", res.Total)
	}
	if len(res.Leaks) != 0 {
		t.Errorf("len(Leaks) = %d, want 0", len(res.Leaks))
	}
}

// TestParseUnrecognized guards against silently accepting a different
// response, for example an error page or a different profile.
func TestParseUnrecognized(t *testing.T) {
	for name, body := range map[string][]byte{
		"empty":        nil,
		"html":         []byte("<html><body>404 page not found</body></html>"),
		"wrongProfile": leakProfile(t, "goroutine", sample{195, []string{"main.worker"}}),
	} {
		t.Run(name, func(t *testing.T) {
			if _, err := Parse("kube-apiserver", body); err == nil {
				t.Errorf("expected an error for %q", name)
			}
		})
	}
}

// TestParseRuntimeProfile parses what the Go runtime actually writes, so that
// a change of the profile format fails here instead of hiding leaks.
func TestParseRuntimeProfile(t *testing.T) {
	go leakForTest()

	deadline := time.Now().Add(30 * time.Second)
	for {
		var buf bytes.Buffer
		if err := pprof.Lookup("goroutineleak").WriteTo(&buf, 0); err != nil {
			t.Fatalf("writing profile: %v", err)
		}
		res, err := Parse("test", buf.Bytes())
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		for _, l := range res.Leaks {
			if strings.HasSuffix(l.Function, ".leakForTest") && strings.Contains(l.Location, "invariants_test.go:") {
				return
			}
		}
		if time.Now().After(deadline) {
			t.Fatalf("leaked goroutine not found in:\n%s", Report([]Result{res}))
		}
		time.Sleep(100 * time.Millisecond)
	}
}

// leakForTest blocks forever on a channel which nothing else can reach.
func leakForTest() {
	<-make(chan struct{})
}

func TestFailureEmptyWithoutFindings(t *testing.T) {
	results := []Result{
		{Component: "kube-apiserver", Total: 0},
		{Component: "kubelet/node-1", Total: 0},
	}
	if got := Failure(results); got != "" {
		t.Errorf("expected no failure, got:\n%s", got)
	}
}

// TestFailureReportsScrapeErrors ensures that the check cannot silently stop
// working for a component.
func TestFailureReportsScrapeErrors(t *testing.T) {
	got := Failure([]Result{
		{Component: "kube-apiserver", Total: 0},
		{Component: "kubelet/node-1", Err: errors.New("404 page not found")},
	})
	for _, want := range []string{"1 component(s) not checked", "kubelet/node-1", "404 page not found"} {
		if !strings.Contains(got, want) {
			t.Errorf("failure message missing %q:\n%s", want, got)
		}
	}
}

// TestFailureOptional ensures that Optional only tolerates scrape errors, not
// leaks.
func TestFailureOptional(t *testing.T) {
	scrapeErr := []Result{{Component: "kubelet/node-1", Err: errors.New("connection refused"), Optional: true}}
	if got := Failure(scrapeErr); got != "" {
		t.Errorf("expected no failure for optional scrape error, got:\n%s", got)
	}
	if report := Report(scrapeErr); !strings.Contains(report, "kubelet/node-1 (skipped: connection refused)") || strings.Contains(report, "Failed:") {
		t.Errorf("report should list optional scrape error as skipped:\n%s", report)
	}

	leaks := []Result{{Component: "kubelet/node-1", Total: 1, Leaks: []Leak{{Count: 1, Function: "foo.run", Location: "foo.go:1"}}, Optional: true}}
	if got := Failure(leaks); !strings.Contains(got, "1 leaked goroutine(s)") {
		t.Errorf("expected failure for leaks in optional component, got:\n%s", got)
	}
}

func TestFailureReportsLeaks(t *testing.T) {
	results := []Result{
		{Component: "kube-apiserver", Total: 3, Leaks: []Leak{{Count: 3, Function: "foo.run", Location: "foo.go:1"}}},
		{Component: "kubelet/node-1", Total: 0},
	}
	got := Failure(results)
	if got == "" {
		t.Fatal("expected a failure message")
	}
	for _, want := range []string{"3 leaked goroutine(s)", "foo.run", "foo.go:1", "kube-apiserver"} {
		if !strings.Contains(got, want) {
			t.Errorf("failure message missing %q:\n%s", want, got)
		}
	}
}

// TestReportListsCheckedComponents ensures a check which examined nothing is
// distinguishable from one which passed.
func TestReportListsCheckedComponents(t *testing.T) {
	report := Report([]Result{
		{Component: "kube-apiserver", Total: 0},
		{Component: "kube-system/kube-scheduler-node-1", Err: errors.New("connection refused")},
	})
	if !strings.Contains(report, "kube-apiserver (ok)") {
		t.Errorf("report should list checked components:\n%s", report)
	}
	if !strings.Contains(report, "Failed: kube-system/kube-scheduler-node-1 (connection refused)") {
		t.Errorf("report should list failed components:\n%s", report)
	}
}

func TestCheckKubeletsNoMatchingNode(t *testing.T) {
	client := fake.NewClientset(&v1.Node{ObjectMeta: metav1.ObjectMeta{Name: "node-1"}})
	results := CheckKubelets(context.Background(), client, regexp.MustCompile("^other-node$"))
	if len(results) != 1 || results[0].Component != ComponentKubelet || results[0].Err == nil {
		t.Errorf("results = %+v, want one error for %s", results, ComponentKubelet)
	}
}

// fakeDialer connects every pod to addr, except for unreachable ones.
type fakeDialer struct {
	addr string

	mu    sync.Mutex
	dials []string
}

func (d *fakeDialer) DialPod(ctx context.Context, namespace, podName string, port int) (net.Conn, error) {
	d.mu.Lock()
	d.dials = append(d.dials, fmt.Sprintf("%s/%s:%d", namespace, podName, port))
	d.mu.Unlock()
	if podName == "unreachable" {
		return nil, errors.New("connection refused")
	}
	var dialer net.Dialer
	return dialer.DialContext(ctx, "tcp", d.addr)
}

func TestCheckControlPlanePods(t *testing.T) {
	body := leakProfile(t, "goroutineleak",
		sample{2, []string{"runtime.gopark", "main.leak", "runtime.goexit"}},
	)
	server := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/"+profilePath {
			http.NotFound(w, r)
			return
		}
		_, _ = w.Write(body)
	}))
	defer server.Close()

	pods := []ControlPlanePod{
		{Component: ComponentScheduler, Namespace: "kube-system", Name: "kube-scheduler-node-1", Port: 10259},
		{Component: ComponentScheduler, Namespace: "kube-system", Name: "unreachable", Port: 10259},
		{Component: "disabled", Namespace: "kube-system", Name: "disabled-node-1", Port: 1234},
	}
	dialer := &fakeDialer{addr: server.Listener.Addr().String()}
	components := sets.New(ComponentScheduler, ComponentControllerManager)
	results := CheckControlPlanePods(context.Background(), &restclient.Config{}, dialer, components, pods)

	if len(results) != 3 {
		t.Fatalf("got %d results, want 3: %+v", len(results), results)
	}
	if r := results[0]; r.Err != nil || r.Component != "kube-system/kube-scheduler-node-1" || r.Total != 2 {
		t.Errorf("results[0] = %+v, want 2 leaked goroutines in kube-system/kube-scheduler-node-1", r)
	}
	if r := results[1]; r.Err == nil || r.Component != "kube-system/unreachable" {
		t.Errorf("results[1] = %+v, want an error for kube-system/unreachable", r)
	}
	if r := results[2]; r.Err == nil || r.Component != ComponentControllerManager {
		t.Errorf("results[2] = %+v, want an error for the component without pods", r)
	}

	dialer.mu.Lock()
	defer dialer.mu.Unlock()
	if want := []string{"kube-system/kube-scheduler-node-1:10259", "kube-system/unreachable:10259"}; !slices.Equal(dialer.dials, want) {
		t.Errorf("dialed %v, want %v", dialer.dials, want)
	}
}
