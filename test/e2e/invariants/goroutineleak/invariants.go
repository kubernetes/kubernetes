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

// please speak to SIG-Testing leads before adding anything to this package
// see: https://git.k8s.io/enhancements/keps/sig-testing/5468-invariant-testing

// Package goroutineleak collects the goroutineleak profile added in Go 1.27
// from cluster components and reports permanently leaked goroutines.
//
// The runtime reports a goroutine only when it is blocked on a synchronization
// primitive which is unreachable from any live goroutine, so nothing can ever
// unblock it. Goroutines waiting on network I/O, timers, tickers or channels
// which are still reachable are not reported, so the usual worker and informer
// patterns do not produce findings.
//
// See https://go.dev/blog/goroutine-leak-profiles.
package goroutineleak

import (
	"context"
	"errors"
	"fmt"
	"net"
	"regexp"
	"sort"
	"strings"
	"time"

	"github.com/google/pprof/profile"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/util/sets"
	clientset "k8s.io/client-go/kubernetes"
	restclient "k8s.io/client-go/rest"
)

const (
	// profilePath is the endpoint served by net/http/pprof for the goroutine
	// leak profile added in Go 1.27. Components register it implicitly: both
	// routes.Profiling{}.Install and the API server's profiling routes install
	// pprof.Index on the whole /debug/pprof/ prefix, which dispatches unknown
	// profile names to pprof.Lookup.
	profilePath = "debug/pprof/goroutineleak"

	// scrapeTimeout bounds a single component scrape so that one unresponsive
	// component cannot stall the suite.
	scrapeTimeout = 30 * time.Second
)

// The components which can be checked.
const (
	ComponentAPIServer         = "kube-apiserver"
	ComponentKubelet           = "kubelet"
	ComponentControllerManager = "kube-controller-manager"
	ComponentScheduler         = "kube-scheduler"
)

// ControlPlanePod identifies a control plane component pod and the port of its
// secure status server.
type ControlPlanePod struct {
	Component string
	Namespace string
	Name      string
	Port      int
}

// PodDialer establishes a connection to a port inside a pod. The e2e suite
// provides an implementation backed by the pod portforward subresource, which
// is how the metrics grabber reaches components that listen on localhost.
//
// This is an interface to support mocking the real dialer in unit tests.
type PodDialer interface {
	DialPod(ctx context.Context, namespace, podName string, port int) (net.Conn, error)
}

// Leak is one group of goroutines sharing an identical stack.
type Leak struct {
	// Count is how many goroutines share this stack.
	Count int
	// Function is the innermost function outside the runtime, where the
	// goroutine is blocked, if it could be determined.
	Function string
	// Location is "file:line" for Function, if it could be determined.
	Location string
}

// Result is the outcome of scraping a single component.
type Result struct {
	// Component identifies what was scraped, for example "kube-apiserver" or
	// "kubelet/node-1".
	Component string
	// Total is the number of leaked goroutines reported by the runtime.
	Total int
	// Leaks are the distinct stacks, most frequent first.
	Leaks []Leak
	// Err is non-nil when the component could not be scraped. Unless Optional
	// is set, this is treated as a failure because otherwise the check could
	// stop working for a component without anyone noticing.
	Err error
	// Optional is set when failing to scrape the component is acceptable
	// because the environment is not known to support it. A scrape error is
	// then reported but does not fail the invariant. Leaks still do.
	Optional bool
}

// profileType is the sample type of the goroutineleak profile, see
// printCountProfile in runtime/pprof.
const profileType = "goroutineleak"

// Parse decodes the goroutineleak profile in the protobuf format documented at
// https://github.com/google/pprof/tree/main/proto into a Result.
func Parse(component string, body []byte) (Result, error) {
	res := Result{Component: component}

	p, err := profile.ParseData(body)
	if err != nil {
		return res, fmt.Errorf("parsing goroutineleak profile for %s: %w", component, err)
	}
	// Reject anything else, for example a different profile, so that it
	// cannot be mistaken for a clean result.
	if len(p.SampleType) != 1 || p.SampleType[0].Type != profileType {
		return res, fmt.Errorf("unrecognized profile for %s: sample types %v, want [%s]", component, sampleTypes(p), profileType)
	}

	for _, s := range p.Sample {
		count := int(s.Value[0])
		res.Total += count
		leak := Leak{Count: count}
		if line, ok := blockedFrame(s); ok {
			leak.Function = line.Function.Name
			leak.Location = fmt.Sprintf("%s:%d", line.Function.Filename, line.Line)
		}
		res.Leaks = append(res.Leaks, leak)
	}

	sort.SliceStable(res.Leaks, func(i, j int) bool { return res.Leaks[i].Count > res.Leaks[j].Count })
	return res, nil
}

// blockedFrame returns the innermost frame outside the runtime, which is where
// the goroutine is blocked. This is the frame the debug=1 text form shows
// first, see printStackRecord in runtime/pprof.
func blockedFrame(s *profile.Sample) (profile.Line, bool) {
	var first *profile.Line
	for _, loc := range s.Location {
		// Inlined calls share a location, innermost first.
		for i := range loc.Line {
			line := &loc.Line[i]
			if line.Function == nil || line.Function.Name == "runtime.goexit" {
				continue
			}
			if first == nil {
				first = line
			}
			if !isRuntimeFunction(line.Function.Name) {
				return *line, true
			}
		}
	}
	if first == nil {
		return profile.Line{}, false
	}
	return *first, true
}

func isRuntimeFunction(name string) bool {
	return strings.HasPrefix(name, "runtime.") || strings.HasPrefix(name, "internal/runtime/")
}

func sampleTypes(p *profile.Profile) []string {
	var types []string
	for _, st := range p.SampleType {
		types = append(types, st.Type)
	}
	return types
}

func result(component string, body []byte, err error) Result {
	if err != nil {
		return Result{Component: component, Err: fmt.Errorf("scraping %s: %w", profilePath, err)}
	}
	res, err := Parse(component, body)
	if err != nil {
		return Result{Component: component, Err: err}
	}
	return res
}

// CheckAPIServer collects the leak profile from the API server, the same way
// the metrics invariant scrapes its metrics endpoint.
func CheckAPIServer(ctx context.Context, client clientset.Interface) Result {
	ctx, cancel := context.WithTimeout(ctx, scrapeTimeout)
	defer cancel()

	body, err := client.Discovery().RESTClient().Get().
		AbsPath(profilePath).
		DoRaw(ctx)
	return result(ComponentAPIServer, body, err)
}

// CheckKubelets collects the leak profile from every node matching nodes, via
// the node proxy. This is the mechanism the e2e framework already uses to
// fetch a heap profile from the kubelet. Not finding any such node is an error.
func CheckKubelets(ctx context.Context, client clientset.Interface, nodes *regexp.Regexp) []Result {
	nodeList, err := client.CoreV1().Nodes().List(ctx, metav1.ListOptions{})
	if err != nil {
		return []Result{{Component: ComponentKubelet, Err: fmt.Errorf("listing nodes: %w", err)}}
	}

	var results []Result
	for _, node := range nodeList.Items {
		if nodes != nil && !nodes.MatchString(node.Name) {
			continue
		}
		// Prefer the port the node advertises over the default, as the
		// metrics grabber does.
		port := int(node.Status.DaemonEndpoints.KubeletEndpoint.Port)
		if port <= 0 || port > 65535 {
			results = append(results, Result{
				Component: ComponentKubelet + "/" + node.Name,
				Err:       fmt.Errorf("invalid kubelet port %d", port),
			})
			continue
		}
		results = append(results, checkKubelet(ctx, client, node.Name, port))
	}
	if len(results) == 0 {
		return []Result{{Component: ComponentKubelet, Err: errors.New("no matching node found")}}
	}
	return results
}

func checkKubelet(ctx context.Context, client clientset.Interface, nodeName string, port int) Result {
	ctx, cancel := context.WithTimeout(ctx, scrapeTimeout)
	defer cancel()

	body, err := client.CoreV1().RESTClient().Get().
		Resource("nodes").
		SubResource("proxy").
		Name(fmt.Sprintf("%v:%v", nodeName, port)).
		Suffix(profilePath).
		DoRaw(ctx)
	return result(ComponentKubelet+"/"+nodeName, body, err)
}

// CheckControlPlanePods collects the leak profile from those pods which belong
// to one of the given components. A component without any pod is an error.
//
// Those components bind to localhost and authorize with a delegating
// authorizer, so the API server's pod proxy can neither reach them nor present
// an accepted identity. Connecting through the pod portforward subresource
// while keeping the suite's own credentials solves both, which is how the
// metrics grabber reaches their metrics endpoints.
func CheckControlPlanePods(ctx context.Context, config *restclient.Config, dialer PodDialer, components sets.Set[string], pods []ControlPlanePod) []Result {
	var results []Result
	found := sets.New[string]()
	for _, pod := range pods {
		if !components.Has(pod.Component) {
			continue
		}
		found.Insert(pod.Component)
		results = append(results, checkControlPlanePod(ctx, config, dialer, pod))
	}
	for _, component := range sets.List(components.Difference(found)) {
		results = append(results, Result{Component: component, Err: errors.New("no pod found")})
	}
	return results
}

func checkControlPlanePod(ctx context.Context, config *restclient.Config, dialer PodDialer, pod ControlPlanePod) Result {
	component := pod.Namespace + "/" + pod.Name

	ctx, cancel := context.WithTimeout(ctx, scrapeTimeout)
	defer cancel()

	// Only the dial is replaced, so the request still carries the suite's own
	// credentials and the delegating authorizer accepts it. The component
	// serves a certificate which is not signed by the cluster CA, so
	// verification is disabled, as the metrics grabber does.
	profileConfig := restclient.CopyConfig(config)
	profileConfig.Dial = func(ctx context.Context, network, address string) (net.Conn, error) {
		return dialer.DialPod(ctx, pod.Namespace, pod.Name, pod.Port)
	}
	profileConfig.Host = fmt.Sprintf("%s.%s:%d", pod.Namespace, pod.Name, pod.Port)
	profileConfig.ServerName = "localhost"
	profileConfig.Insecure = true
	profileConfig.CAFile = ""
	profileConfig.CAData = nil

	profileClient, err := clientset.NewForConfig(profileConfig)
	if err != nil {
		return Result{Component: component, Err: fmt.Errorf("building client: %w", err)}
	}

	body, err := profileClient.RESTClient().Get().
		AbsPath(profilePath).
		DoRaw(ctx)
	return result(component, body, err)
}

// Report renders results as human readable text. It always lists what was
// checked, including components which reported no leaks, so that a check which
// examined nothing is distinguishable from one which passed.
func Report(results []Result) string {
	var b strings.Builder
	var checked, failed []string

	for _, r := range results {
		switch {
		case r.Err != nil && r.Optional:
			checked = append(checked, fmt.Sprintf("%s (skipped: %v)", r.Component, r.Err))
		case r.Err != nil:
			failed = append(failed, fmt.Sprintf("%s (%v)", r.Component, r.Err))
		case r.Total == 0:
			checked = append(checked, fmt.Sprintf("%s (ok)", r.Component))
		default:
			checked = append(checked, fmt.Sprintf("%s (%d leaked)", r.Component, r.Total))
		}
	}

	fmt.Fprintf(&b, "Checked: %s\n", strings.Join(checked, ", "))
	if len(failed) > 0 {
		fmt.Fprintf(&b, "Failed: %s\n", strings.Join(failed, ", "))
	}

	for _, r := range results {
		if r.Err != nil || r.Total == 0 {
			continue
		}
		fmt.Fprintf(&b, "\n%d leaked goroutine(s) in %s\n", r.Total, r.Component)
		for _, l := range r.Leaks {
			if l.Function == "" {
				fmt.Fprintf(&b, "  %d x <unknown stack>\n", l.Count)
				continue
			}
			fmt.Fprintf(&b, "  %d x %s\n      %s\n", l.Count, l.Function, l.Location)
		}
	}
	return b.String()
}

// Failure returns a message describing leaked goroutines and components which
// could not be scraped, or an empty string if there are none.
func Failure(results []Result) string {
	var leaked, failed int
	for _, r := range results {
		if r.Err != nil {
			if !r.Optional {
				failed++
			}
			continue
		}
		leaked += r.Total
	}
	if leaked == 0 && failed == 0 {
		return ""
	}
	return fmt.Sprintf(`goroutine leak invariant failed: %d leaked goroutine(s), %d component(s) not checked

%s
If this failed on a pull request, please check if the PR changes may be related to the failure.
If not, you can also search for an existing GitHub issue before filing a new issue.

If this failed in a periodic CI job, please file a bug against the SIG which owns
the component named above. The invariant itself is owned by SIG Testing.

If a component cannot be reached in a job, then that job must not select
the corresponding Feature:Metrics<component> sub-test.`,
		leaked, failed, Report(results))
}
