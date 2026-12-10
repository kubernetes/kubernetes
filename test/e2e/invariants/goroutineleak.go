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
package invariants

import (
	"context"
	"flag"
	"fmt"
	"net"
	"regexp"
	"slices"
	"strings"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/util/sets"
	clientset "k8s.io/client-go/kubernetes"
	restclient "k8s.io/client-go/rest"
	"k8s.io/kubernetes/test/e2e/feature"
	"k8s.io/kubernetes/test/e2e/framework"
	e2emetrics "k8s.io/kubernetes/test/e2e/framework/metrics"
	e2epod "k8s.io/kubernetes/test/e2e/framework/pod"
	"k8s.io/kubernetes/test/e2e/invariants/goroutineleak"

	"github.com/onsi/ginkgo/v2"
	ginkgotypes "github.com/onsi/ginkgo/v2/types"
)

// checks for goroutines which the Go runtime has determined can never be
// unblocked, in other words permanently leaked goroutines
const (
	// invariantGoroutineLeaksTryText is the container for variants which
	// ignore scrape errors.
	invariantGoroutineLeaksTryText = "try checking for goroutine leaks"
	// invariantGoroutineLeaksRequireText is the container for variants which
	// fail when scraping does not work.
	invariantGoroutineLeaksRequireText = "require checking for goroutine leaks"
)

// defaultGoroutineLeakNodesRE is the default regular expression for which
// nodes should have their kubelet checked.
const defaultGoroutineLeakNodesRE = `.*`

// goroutineLeakCheck determines what gets checked.
type goroutineLeakCheck struct {
	// nodes contains a regular expression which determines which nodes have
	// their kubelet checked.
	nodes goroutineLeakRegexp
}

// goroutineLeakRegexp implements flag.Value for a regular expression.
type goroutineLeakRegexp struct {
	re *regexp.Regexp
}

var _ flag.Value = &goroutineLeakRegexp{}

func (r *goroutineLeakRegexp) String() string {
	if r.re == nil {
		return ""
	}
	return r.re.String()
}

func (r *goroutineLeakRegexp) Set(expr string) error {
	re, err := regexp.Compile(expr)
	if err != nil {
		// This already starts with "error parsing regexp" and the caller adds
		// the expression string, so no need to wrap the error here.
		return err
	}
	r.re = re
	return nil
}

var enabledGoroutineLeakCheck = goroutineLeakCheck{
	nodes: goroutineLeakRegexp{re: regexp.MustCompile(defaultGoroutineLeakNodesRE)},
}

// RegisterGoroutineLeakFlags adds command line flags for configuring the
// goroutine leak invariant to the given flag set. They have "goroutineleak"
// as prefix.
func RegisterGoroutineLeakFlags(fs *flag.FlagSet) {
	fs.Var(&enabledGoroutineLeakCheck.nodes, "goroutineleak-nodes-regexp",
		"all kubelets on nodes matching this regular expression get checked")
}

// podDialer adapts the e2e pod dialer to the interface used by the
// goroutineleak package.
type podDialer struct {
	dialer *e2epod.Dialer
}

func (d podDialer) DialPod(ctx context.Context, namespace, podName string, port int) (net.Conn, error) {
	return d.dialer.DialContainerPort(ctx, e2epod.Addr{
		Namespace: namespace,
		PodName:   podName,
		Port:      port,
	})
}

var _ = framework.SIGDescribe("testing")(framework.WithLabel("Invariant"), "Goroutine Leaks", func() {
	// these tests are sentinels for selecting the report after suite logic,
	// with one test per component
	//
	// this allows us to run them by default in most jobs, but each of them can
	// be opted-out, they do not run when selecting Conformance, and they can be
	// tagged Flaky if we encounter issues with them
	ginkgo.Describe(invariantGoroutineLeaksRequireText, func() {
		ginkgo.It(goroutineleak.ComponentAPIServer, func() {})

		for component, label := range map[string]interface{}{
			goroutineleak.ComponentKubelet:           feature.MetricsKubelet,
			goroutineleak.ComponentControllerManager: feature.MetricsKubeControllerManager,
			goroutineleak.ComponentScheduler:         feature.MetricsKubeScheduler,
		} {
			ginkgo.It(component, label, func() {})
		}
	})

	// Metrics grabbing is not supported in all environments. These variants
	// check for leaks, but ignore scrape errors.
	ginkgo.Describe(invariantGoroutineLeaksTryText, func() {
		for _, component := range []string{
			goroutineleak.ComponentKubelet,
			goroutineleak.ComponentControllerManager,
			goroutineleak.ComponentScheduler,
		} {
			ginkgo.It(component, func() {})
		}
	})
})

var _ = ginkgo.ReportAfterSuite("[Invariant] Goroutine Leaks", func(ctx ginkgo.SpecContext, report ginkgo.Report) {
	// skip early if we are in dry-run mode and didn't really run any tests
	if report.SuiteConfig.DryRun {
		return
	}
	// check which 'try/require checking for goroutine leaks' "tests" we ran
	components := sets.New[string]()
	required := sets.New[string]()
	for _, spec := range report.SpecReports {
		isRequire := slices.Contains(spec.ContainerHierarchyTexts, invariantGoroutineLeaksRequireText)
		isTry := slices.Contains(spec.ContainerHierarchyTexts, invariantGoroutineLeaksTryText)
		if (isRequire || isTry) && spec.State.Is(ginkgotypes.SpecStatePassed) {
			// WithFeature appends " [Feature:...]" to the leaf text.
			component, _, _ := strings.Cut(spec.LeafNodeText, " ")
			components.Insert(component)
			if isRequire {
				required.Insert(component)
			}
		}
	}
	// skip if all of the associated "tests" were skipped
	if components.Len() == 0 {
		ginkgo.Skip("sentinel tests were disabled or skipped -> no component checks enabled")
		return
	}
	// otherwise actually check invariants now
	checkInvariantGoroutineLeaks(ctx, components, required)
})

func checkInvariantGoroutineLeaks(ctx context.Context, components, required sets.Set[string]) {
	config, err := framework.LoadConfig()
	if err != nil {
		framework.Failf("error loading client config: %v", err)
	}
	c, err := clientset.NewForConfig(config)
	if err != nil {
		framework.Failf("error loading client config: %v", err)
	}

	var results []goroutineleak.Result
	if components.Has(goroutineleak.ComponentAPIServer) {
		results = append(results, goroutineleak.CheckAPIServer(ctx, c))
	}
	if components.Has(goroutineleak.ComponentKubelet) {
		results = append(results, markOptional(goroutineleak.CheckKubelets(ctx, c, enabledGoroutineLeakCheck.nodes.re), !required.Has(goroutineleak.ComponentKubelet))...)
	}
	for _, component := range []string{goroutineleak.ComponentControllerManager, goroutineleak.ComponentScheduler} {
		if components.Has(component) {
			results = append(results, markOptional(checkControlPlanePods(ctx, c, config, sets.New(component)), !required.Has(component))...)
		}
	}

	// Report what was checked, including components which reported no leaks,
	// so that a check which examined nothing is distinguishable from one
	// which passed.
	ginkgo.GinkgoWriter.Print(goroutineleak.Report(results))

	if failure := goroutineleak.Failure(results); failure != "" {
		framework.Failf("%s", failure)
	}
}

func markOptional(results []goroutineleak.Result, optional bool) []goroutineleak.Result {
	for i := range results {
		results[i].Optional = optional
	}
	return results
}

func checkControlPlanePods(ctx context.Context, c clientset.Interface, config *restclient.Config, components sets.Set[string]) []goroutineleak.Result {
	pods, err := c.CoreV1().Pods(metav1.NamespaceSystem).List(ctx, metav1.ListOptions{})
	if err != nil {
		return []goroutineleak.Result{{Component: "control plane pods", Err: fmt.Errorf("listing pods in %s: %w", metav1.NamespaceSystem, err)}}
	}

	var targets []goroutineleak.ControlPlanePod
	for _, pod := range pods.Items {
		if component, port, ok := e2emetrics.MatchControlPlaneComponent(pod.Name); ok {
			targets = append(targets, goroutineleak.ControlPlanePod{Component: component, Namespace: pod.Namespace, Name: pod.Name, Port: port})
		}
	}

	dialer := podDialer{dialer: e2epod.NewDialer(c, config)}
	return goroutineleak.CheckControlPlanePods(ctx, config, dialer, components, targets)
}
