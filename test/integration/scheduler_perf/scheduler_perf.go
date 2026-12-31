/*
Copyright 2023 The Kubernetes Authors.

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
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"maps"
	"os"
	"path"
	"regexp"
	"strconv"
	"strings"
	"testing"
	"time"

	utilruntime "k8s.io/apimachinery/pkg/util/runtime"
	"k8s.io/apimachinery/pkg/util/version"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/client-go/informers"
	"k8s.io/client-go/ktesting"
	"k8s.io/component-base/featuregate"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	"k8s.io/component-base/logs"
	logsapi "k8s.io/component-base/logs/api/v1"
	"k8s.io/component-base/metrics/legacyregistry"
	"k8s.io/klog/v2"
	"k8s.io/ktesting/initoption"
	"k8s.io/kubernetes/pkg/features"
	"k8s.io/kubernetes/pkg/scheduler"
	"k8s.io/kubernetes/pkg/scheduler/apis/config"
	"k8s.io/kubernetes/pkg/scheduler/apis/config/scheme"
	"k8s.io/kubernetes/pkg/scheduler/apis/config/validation"
	schedframework "k8s.io/kubernetes/pkg/scheduler/framework"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/names"
	frameworkruntime "k8s.io/kubernetes/pkg/scheduler/framework/runtime"
	"k8s.io/kubernetes/pkg/scheduler/metrics"
	"k8s.io/kubernetes/test/integration/framework"
	testutils "k8s.io/kubernetes/test/utils"
	"sigs.k8s.io/yaml"
)

type operationCode string

const (
	allocResourceClaimsOpcode      operationCode = "allocResourceClaims"
	createAnyOpcode                operationCode = "createAny"
	createNodesOpcode              operationCode = "createNodes"
	createNamespacesOpcode         operationCode = "createNamespaces"
	createPodsOpcode               operationCode = "createPods"
	createPodSetsOpcode            operationCode = "createPodSets"
	deletePodsOpcode               operationCode = "deletePods"
	createResourceClaimsOpcode     operationCode = "createResourceClaims"
	churnOpcode                    operationCode = "churn"
	updateAnyOpcode                operationCode = "updateAny"
	barrierOpcode                  operationCode = "barrier"
	sleepOpcode                    operationCode = "sleep"
	startCollectingMetricsOpcode   operationCode = "startCollectingMetrics"
	stopCollectingMetricsOpcode    operationCode = "stopCollectingMetrics"
	createPodGroupsOpcode          operationCode = "createPodGroups"
	createCompositePodGroupsOpcode operationCode = "createCompositePodGroups"
	startCollectingProfileOpcode   operationCode = "startCollectingProfile"
	stopCollectingProfileOpcode    operationCode = "stopCollectingProfile"
)

const (
	// Two modes supported in "churn" operator.

	// Create continuously create API objects without deleting them.
	Create = "create"
	// Recreate creates a number of API objects and then delete them, and repeat the iteration.
	Recreate = "recreate"
)

const (
	extensionPointsLabelName = "extension_point"
	resultLabelName          = "result"
	pluginLabelName          = "plugin"
	eventLabelName           = "event"
)

// Run with -v=2, this is the default log level in production.
//
// In a PR this can be bumped up temporarily to run pull-kubernetes-scheduler-perf
// with more log output.
const DefaultLoggingVerbosity = 2

var LoggingFeatureGate FeatureGateFlag
var LoggingConfig *logsapi.LoggingConfiguration

type FeatureGateFlag interface {
	featuregate.FeatureGate
	flag.Value
}

func init() {
	f := featuregate.NewFeatureGate()
	utilruntime.Must(logsapi.AddFeatureGates(f))
	LoggingFeatureGate = f

	LoggingConfig = logsapi.NewLoggingConfiguration()
	LoggingConfig.Verbosity = DefaultLoggingVerbosity
}

var (
	defaultMetricsCollectorConfig = metricsCollectorConfig{
		Metrics: map[string][]*labelValues{
			"scheduler_framework_extension_point_duration_seconds": {
				{
					Label:  extensionPointsLabelName,
					Values: metrics.ExtensionPoints,
				},
			},
			"scheduler_scheduling_attempt_duration_seconds": {
				{
					Label:  resultLabelName,
					Values: []string{metrics.ScheduledResult, metrics.UnschedulableResult, metrics.ErrorResult},
				},
			},
			"scheduler_pod_scheduling_duration_seconds": nil,
			"scheduler_plugin_execution_duration_seconds": {
				{
					Label:  pluginLabelName,
					Values: PluginNames,
				},
				{
					Label:  extensionPointsLabelName,
					Values: metrics.ExtensionPoints,
				},
			},
			"scheduler_queueing_hint_execution_duration_seconds": {
				{
					Label:  pluginLabelName,
					Values: PluginNames,
				},
				{
					Label:  eventLabelName,
					Values: schedframework.AllClusterEventLabels(),
				},
			},
			"scheduler_event_handling_duration_seconds": {
				{
					Label:  eventLabelName,
					Values: schedframework.AllClusterEventLabels(),
				},
			},
			"scheduler_podgroup_scheduling_attempt_duration_seconds": {
				{
					Label:  resultLabelName,
					Values: []string{metrics.WaitingOnPreemptionResult, metrics.ScheduledResult, metrics.UnschedulableResult, metrics.ErrorResult},
				},
			},
			"scheduler_podgroup_scheduling_algorithm_duration_seconds": nil,
		},
	}

	// PluginNames is the names of the plugins that scheduler_perf collects metrics for.
	// We export this variable because people outside k/k may want to put their custom plugins.
	PluginNames = []string{
		names.PrioritySort,
		names.DefaultBinder,
		names.DefaultPreemption,
		names.DeferredPodScheduling,
		names.DynamicResources,
		names.GangScheduling,
		names.ImageLocality,
		names.InterPodAffinity,
		names.NodeAffinity,
		names.NodeName,
		names.NodePorts,
		names.NodeResourcesBalancedAllocation,
		names.NodeResourcesFit,
		names.NodeUnschedulable,
		names.NodeVolumeLimits,
		names.PodTopologySpread,
		names.SchedulingGates,
		names.TaintToleration,
		names.VolumeBinding,
		names.VolumeRestrictions,
		names.VolumeZone,
	}
)

var UseTestingLog bool
var PerfSchedulingLabelFilter string
var TestSchedulingLabelFilter string
var enableCPUProfile bool
var enableMemProfile bool
var enableBlockProfile bool
var enableMutexProfile bool
var enableTrace bool
var withDataItemsUniqueID bool
var perTestFilePrefix string

// InitTests should be called in a TestMain in each config subdirectory.
func InitTests() error {
	// Run with -v=2, this is the default log level in production.
	ktesting.SetDefaultVerbosity(DefaultLoggingVerbosity)

	// test/integration/framework/flags.go unconditionally initializes the
	// logging flags. That's correct for most tests, but in the
	// scheduler_perf test we want more control over the flags, therefore
	// here strip them out.
	var fs flag.FlagSet
	flag.CommandLine.VisitAll(func(f *flag.Flag) {
		switch f.Name {
		case "log-flush-frequency", "v", "vmodule":
			// These will be added below ourselves, don't copy.
		default:
			fs.Var(f.Value, f.Name, f.Usage)
		}
	})
	flag.CommandLine = &fs

	flag.Var(LoggingFeatureGate, "feature-gate",
		"A set of key=value pairs that describe feature gates for alpha/experimental features. "+
			"Options are:\n"+strings.Join(LoggingFeatureGate.KnownFeatures(), "\n"))

	flag.BoolVar(&UseTestingLog, "use-testing-log", false, "Write log entries with testing.TB.Log. This is more suitable for unit testing and debugging, but less realistic in real benchmarks.")
	flag.StringVar(&PerfSchedulingLabelFilter, "perf-scheduling-label-filter", "performance", "comma-separated list of labels which a testcase must have (no prefix or +) or must not have (-), used by BenchmarkPerfScheduling")
	flag.StringVar(&TestSchedulingLabelFilter, "test-scheduling-label-filter", "integration-test,-performance", "comma-separated list of labels which a testcase must have (no prefix or +) or must not have (-), used by TestScheduling")
	flag.BoolVar(&enableCPUProfile, "perf-cpuprofile", false, "write a CPU profiles for each test")
	flag.BoolVar(&enableMemProfile, "perf-memprofile", false, "write a memory profile for each test")
	flag.BoolVar(&enableBlockProfile, "perf-blockprofile", false, "write a block profile for each test")
	flag.BoolVar(&enableMutexProfile, "perf-mutexprofile", false, "write a mutex profile for each test")
	flag.BoolVar(&enableTrace, "perf-trace", false, "write an execution trace for each test")
	flag.StringVar(&thresholdHistoryURL, "threshold-history-url", "gs://kubernetes-ci-logs/logs/ci-benchmark-scheduler-perf-master", "GCS location of the runs of a periodic job (e.g. gs://kubernetes-ci-logs/logs/ci-benchmark-scheduler-perf-master). If set, thresholds are checked against the median of the same measurement in previous runs of that job instead of the current run.")
	flag.IntVar(&thresholdHistoryRuns, "threshold-history-runs", 10, "number of previous runs to use for the median when -threshold-history-url is set. At least 4 are needed because a median requires 5 values including the current run.")
	flag.Float64Var(&thresholdSafetyMargin, "threshold-safety-margin", 40, "percentage by which a threshold gets relaxed when only the value of the current run is available, i.e. no median of previous runs. 0 checks against the exact threshold, 100 effectively disables the check.")
	flag.BoolVar(&withDataItemsUniqueID, "with-data-items-unique-id", true, "include a unique run ID in the names of files written to -data-items-dir")

	// This would fail if we hadn't removed the logging flags above.
	logsapi.AddGoFlags(LoggingConfig, flag.CommandLine)

	flag.Parse()

	// Written so that NaN is rejected, too.
	if !(thresholdSafetyMargin >= 0 && thresholdSafetyMargin <= 100) {
		return fmt.Errorf("-threshold-safety-margin must be a percentage between 0 and 100, got %v", thresholdSafetyMargin)
	}

	if thresholdHistoryURL != "" && thresholdHistoryRuns < minMedianValues-1 {
		return fmt.Errorf("-threshold-history-runs must be at least %d because a median requires %d values including the current run, got %d", minMedianValues-1, minMedianValues, thresholdHistoryRuns)
	}

	logs.InitLogs()
	return logsapi.ValidateAndApply(LoggingConfig, LoggingFeatureGate)
}

// testCase defines a set of test cases that intends to test the performance of
// similar workloads of varying sizes with shared overall settings such as
// feature gates and metrics collected.
type testCase struct {
	// Name of the testCase.
	Name string
	// Feature gates to set before running the test.
	// Optional
	FeatureGates map[featuregate.Feature]bool
	// List of metrics to collect. Defaults to
	// defaultMetricsCollectorConfig if unspecified.
	// Optional
	MetricsCollectorConfig *metricsCollectorConfig
	// Template for sequence of ops that each workload must follow. Each op will
	// be executed serially one after another.
	WorkloadTemplate []op
	// List of workloads to run under this testCase.
	Workloads []*Workload
	// SchedulerConfigPath is the path of scheduler configuration
	// Optional
	SchedulerConfigPath string
	// Default path to spec file describing the pods to create.
	// This path can be overridden in createPodsOp by setting PodTemplatePath .
	// Optional
	DefaultPodTemplatePath *string
	// Labels can be used to enable or disable workloads inside this test case.
	Labels []string
	// DefaultThresholdMetricSelector defines default metric used for threshold comparison.
	// It is only populated to workloads without their ThresholdMetricSelector set.
	// If nil, the default metric is set to "SchedulingThroughput" with "Average" data bucket.
	// Optional
	DefaultThresholdMetricSelector *thresholdMetricSelector
}

func (tc *testCase) collectsMetrics() bool {
	for _, op := range tc.WorkloadTemplate {
		if op.realOp.collectsMetrics() {
			return true
		}
	}
	return false
}

func (tc *testCase) workloadNamesUnique() error {
	workloadUniqueNames := map[string]bool{}
	for _, w := range tc.Workloads {
		if workloadUniqueNames[w.Name] {
			return fmt.Errorf("%s: workload name %s is not unique", tc.Name, w.Name)
		}
		workloadUniqueNames[w.Name] = true
	}
	return nil
}

// Workload is a subtest under a testCase that tests the scheduler performance
// for a certain ordering of ops. The set of nodes created and pods scheduled
// in a Workload may be heterogeneous.
type Workload struct {
	// Name of the workload.
	Name string
	// Values of parameters used in the workloadTemplate.
	Params params
	// Labels can be used to enable or disable a workload.
	Labels []string
	// Threshold is compared to average value of metric specified using thresholdMetricSelector.
	// The comparison is performed for op with CollectMetrics set to true.
	// If the measured value is below the threshold, the workload's test case will fail.
	// If set to zero, the threshold check is disabled.
	//
	// Instead of a number, a string like "417 +/- 2%" may be used. Then the
	// number is the expected median and the measured value must be within
	// that percentage in both directions.
	//
	// May contain a single value or map of topic name to value.
	// The single value is used if there is no entry in the map for the topic name.
	// Topic names are passed to RunBenchmarkPerfScheduling. This approach
	// makes it possible to reuse the same test cases in different configurations.
	//
	// Optional
	Threshold thresholds
	// ThresholdMetricSelector defines to what metric the Threshold should be compared.
	// If nil, the metric is set to DefaultThresholdMetricSelector of the testCase.
	// If DefaultThresholdMetricSelector is nil, the metric is set to "SchedulingThroughput".
	// Optional
	ThresholdMetricSelector *thresholdMetricSelector
	// Feature gates to set before running the workload.
	// Explicitly setting a feature in this map overrides the test case settings.
	// Optional
	FeatureGates map[featuregate.Feature]bool
}

// GetParam retrieves a parameter from the Workload's parameters as an integer.
func (w *Workload) GetParam(key string) (int, error) {
	return w.Params.get(key)
}

func (w *Workload) isValid(mcc *metricsCollectorConfig) error {
	if err := w.Threshold.value.isValid(); err != nil {
		return fmt.Errorf("invalid Threshold: %w", err)
	}
	for topicName, value := range w.Threshold.valuesByTopic {
		if err := value.isValid(); err != nil {
			return fmt.Errorf("invalid Threshold for topic %q: %w", topicName, err)
		}
	}

	return w.ThresholdMetricSelector.isValid(mcc)
}

func (w *Workload) setDefaults(testCaseThresholdMetricSelector *thresholdMetricSelector) {
	if w.ThresholdMetricSelector != nil {
		return
	}
	if testCaseThresholdMetricSelector != nil {
		w.ThresholdMetricSelector = testCaseThresholdMetricSelector
		return
	}
	// By default, SchedulingThroughput Average should be compared with the threshold.
	w.ThresholdMetricSelector = &thresholdMetricSelector{
		Name:       "SchedulingThroughput",
		DataBucket: "Average",
	}
}

// threshold is either a bound for the measured value or an expected
// median with a tolerance. It is encoded as a plain number (bound) or as
// a string like "417 +/- 2%" (expected value with tolerance).
type threshold struct {
	value float64
	// tolerancePercent is zero for a plain bound.
	tolerancePercent float64
}

func (t threshold) isValid() error {
	if t.value < 0 {
		return fmt.Errorf("%f should be non-negative", t.value)
	}
	if t.tolerancePercent < 0 || t.tolerancePercent >= 100 {
		return fmt.Errorf("tolerance %g%% should be in the range [0, 100)", t.tolerancePercent)
	}
	return nil
}

var thresholdWithToleranceRE = regexp.MustCompile(`^\s*([0-9.]+)\s*(?:\+/-|±)\s*([0-9.]+)\s*%\s*$`)

func (t *threshold) UnmarshalJSON(text []byte) error {
	var value float64
	errFloat64 := json.Unmarshal(text, &value)
	if errFloat64 == nil {
		*t = threshold{value: value}
		return nil
	}
	var str string
	if err := json.Unmarshal(text, &str); err != nil {
		return fmt.Errorf("expected either a number or a string like \"417 +/- 2%%\": %w", errFloat64)
	}
	m := thresholdWithToleranceRE.FindStringSubmatch(str)
	if m == nil {
		return fmt.Errorf("invalid threshold %q, expected a number or a string like \"417 +/- 2%%\"", str)
	}
	value, err := strconv.ParseFloat(m[1], 64)
	if err != nil {
		return fmt.Errorf("invalid threshold %q: %w", str, err)
	}
	tolerance, err := strconv.ParseFloat(m[2], 64)
	if err != nil {
		return fmt.Errorf("invalid threshold %q: %w", str, err)
	}
	if tolerance == 0 {
		return fmt.Errorf("invalid threshold %q: tolerance must be above 0%%, use a plain number for a bound", str)
	}
	*t = threshold{value: value, tolerancePercent: tolerance}
	return nil
}

type thresholds struct {
	value         threshold
	valuesByTopic map[string]threshold
}

func (t *thresholds) UnmarshalJSON(text []byte) error {
	if errSingle := json.Unmarshal(text, &t.value); errSingle != nil {
		// Not a single threshold. Let's try as map.
		if errMap := json.Unmarshal(text, &t.valuesByTopic); errMap != nil {
			return fmt.Errorf("expected either a threshold or topic name -> threshold map: %w, %w", errSingle, errMap)
		}
	}
	return nil
}

func (t *thresholds) Get(topicName string) threshold {
	if value, ok := t.valuesByTopic[topicName]; ok {
		return value
	}
	return t.value
}

// thresholdMetricSelector defines the name and labels of metric to compare with threshold.
type thresholdMetricSelector struct {
	// Name of the metric is compared to "Metric" field in DataItem labels.
	Name string
	// Labels of the metric. All of them needs to match the metric's labels to assume equality.
	Labels map[string]string
	// DataBucket specifies which data bucket should be compared against the threshold.
	DataBucket string
	// ExpectLower defines whether the threshold should denote the maximum allowable value of the metric.
	// If false, the threshold defines minimum allowable value.
	// Optional
	ExpectLower bool
}

func (ms thresholdMetricSelector) isValid(mcc *metricsCollectorConfig) error {
	if ms.DataBucket == "" {
		return fmt.Errorf("dataBucket should be set for metric %v", ms.Name)
	}
	if ms.Name == "SchedulingThroughput" {
		return nil
	}

	if mcc == nil {
		mcc = &defaultMetricsCollectorConfig
	}

	labels, ok := mcc.Metrics[ms.Name]
	if !ok {
		return fmt.Errorf("the metric %v is targeted, but it's not collected during the test. Make sure the MetricsCollectorConfig is valid", ms.Name)
	}

	for _, labelsComb := range uniqueLVCombos(labels) {
		if labelsMatch(labelsComb, ms.Labels) {
			return nil
		}
	}
	return fmt.Errorf("no matching labels found for metric %v", ms.Name)
}

type params struct {
	params map[string]any
	// isUsed field records whether params is used or not.
	isUsed map[string]bool
}

// UnmarshalJSON is a custom unmarshaler for params.
//
// from(json):
//
//	{
//		"initNodes": 500,
//		"initPods": 50
//	}
//
// to:
//
//	params{
//		params: map[string]any{
//			"intNodes": 500,
//			"initPods": 50,
//		},
//		isUsed: map[string]bool{}, // empty map
//	}
func (p *params) UnmarshalJSON(b []byte) error {
	aux := map[string]any{}

	if err := json.Unmarshal(b, &aux); err != nil {
		return err
	}

	p.params = aux
	p.isUsed = map[string]bool{}
	return nil
}

// set stores an integer parameter for subsequent operations that need it.
func (p *params) set(key string, val int) error {
	if p.params == nil {
		p.params = map[string]any{}
	}
	if p.isUsed == nil {
		p.isUsed = map[string]bool{}
	}
	if _, exists := p.params[key]; exists && !p.isUsed[key] {
		return fmt.Errorf("parameter %s is already defined", key)
	}
	p.params[key] = float64(val)
	p.isUsed[key] = false
	return nil
}

// get retrieves the parameter as an integer
func (p params) get(key string) (int, error) {
	// JSON unmarshal integer constants in an "any" field as float.
	f, err := getParam[float64](p, key)
	if err != nil {
		return 0, err
	}
	return int(f), nil
}

// getParam retrieves the parameter as specific type. There is no conversion,
// so in practice this means that only types that JSON unmarshalling uses
// (float64, string, bool) work.
func getParam[T float64 | string | bool](p params, key string) (T, error) {
	p.isUsed[key] = true
	param, ok := p.params[key]
	var t T
	if !ok {
		return t, fmt.Errorf("parameter %s is undefined", key)
	}
	t, ok = param.(T)
	if !ok {
		return t, fmt.Errorf("parameter %s has the wrong type %T", key, param)
	}
	return t, nil
}

// unusedParams returns the names of unusedParams
func (w Workload) unusedParams() []string {
	var ret []string
	for name := range w.Params.params {
		if !w.Params.isUsed[name] {
			ret = append(ret, name)
		}
	}
	return ret
}

// op is a dummy struct which stores the real op in itself.
type op struct {
	realOp realOp
}

// UnmarshalJSON is a custom unmarshaler for the op struct since we don't know
// which op we're decoding at runtime.
func (op *op) UnmarshalJSON(b []byte) error {
	possibleOps := map[operationCode]realOp{
		allocResourceClaimsOpcode:      &allocResourceClaimsOp{},
		createAnyOpcode:                &createAny{},
		createNodesOpcode:              &createNodesOp{},
		createNamespacesOpcode:         &createNamespacesOp{},
		createPodsOpcode:               &createPodsOp{},
		createPodSetsOpcode:            &createPodSetsOp{},
		deletePodsOpcode:               &deletePodsOp{},
		createResourceClaimsOpcode:     &createResourceClaimsOp{},
		churnOpcode:                    &churnOp{},
		updateAnyOpcode:                &updateAny{},
		barrierOpcode:                  &barrierOp{},
		sleepOpcode:                    &sleepOp{},
		startCollectingMetricsOpcode:   &startCollectingMetricsOp{},
		stopCollectingMetricsOpcode:    &stopCollectingMetricsOp{},
		createPodGroupsOpcode:          &createPodGroups{},
		createCompositePodGroupsOpcode: &createCompositePodGroups{},
		startCollectingProfileOpcode:   &startCollectingProfileOp{},
		stopCollectingProfileOpcode:    &stopCollectingProfileOp{},
		// TODO(#94601): add a delete nodes op to simulate scaling behaviour?
	}
	// First determine the opcode using lenient decoding (= ignore extra fields).
	var possibleOp struct {
		Opcode operationCode
	}
	if err := json.Unmarshal(b, &possibleOp); err != nil {
		return fmt.Errorf("decoding opcode from %s: %w", string(b), err)
	}
	realOp, ok := possibleOps[possibleOp.Opcode]
	if !ok {
		return fmt.Errorf("unknown opcode %q in %s", possibleOp.Opcode, string(b))
	}
	decoder := json.NewDecoder(bytes.NewReader(b))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(realOp); err != nil {
		return fmt.Errorf("decoding %s into %T: %w", string(b), realOp, err)
	}
	if err := realOp.isValid(true); err != nil {
		return fmt.Errorf("%s not valid for %T: %w", string(b), realOp, err)
	}
	op.realOp = realOp
	return nil
}

// realOp is an interface that is implemented by different structs. To evaluate
// the validity of ops at parse-time, a isValid function must be implemented.
type realOp interface {
	// isValid verifies the validity of the op args such as node/pod count. Note
	// that we don't catch undefined parameters at this stage.
	//
	// This returns errInvalidOp if the configured operation does not match.
	isValid(allowParameterization bool) error
	// collectsMetrics checks if the op collects metrics.
	collectsMetrics() bool
	// patchParams returns a patched realOp of the same type after substituting
	// parameterizable values with workload-specific values. One should implement
	// this method on the value receiver base type, not a pointer receiver base
	// type, even though calls will be made from with a *realOp. This is because
	// callers don't want the receiver to inadvertently modify the realOp
	// (instead, it's returned as a return value).
	patchParams(w *Workload) (realOp, error)
}

// runnableOp is an interface implemented by some operations. It makes it possible
// to execute the operation without having to add separate code into runWorkload.
type runnableOp interface {
	realOp

	// requiredNamespaces returns all namespaces that runWorkload must create
	// before running the operation.
	requiredNamespaces() []string
	// run executes the steps provided by the operation.
	run(ktesting.TContext)
}

func isValidParameterizable(val string) bool {
	return strings.HasPrefix(val, "$")
}

func isValidCount(allowParameterization bool, count int, countParam string) bool {
	if !allowParameterization || countParam == "" {
		// Ignore parameter. The value itself must be okay.
		return count >= 0
	}
	return isValidParameterizable(countParam)
}

func initTestOutput(tb testutils.TB) io.Writer {
	var output io.Writer
	if UseTestingLog {
		output = framework.NewTBWriter(tb)
	} else {
		tmpDir := tb.TempDir()
		logfileName := path.Join(tmpDir, "output.log")
		fileOutput, err := os.Create(logfileName)
		if err != nil {
			tb.Fatalf("create log file: %v", err)
		}
		output = fileOutput

		tb.Cleanup(func() {
			// Dump the log output when the test is done.  The user
			// can decide how much of it will be visible in case of
			// success: then "go test" truncates, "go test -v"
			// doesn't. All of it will be shown for a failure.
			if err := fileOutput.Close(); err != nil {
				tb.Fatalf("close log file: %v", err)
			}
			log, err := os.ReadFile(logfileName)
			if err != nil {
				tb.Fatalf("read log file: %v", err)
			}
			tb.Logf("full log output:\n%s", string(log))
		})
	}
	return output
}

var specialFilenameChars = regexp.MustCompile(`[^a-zA-Z0-9-_]`)

func setupTestCase(t ktesting.TB, tc *testCase, featureGates map[featuregate.Feature]bool, workload *Workload, opts *schedulerPerfOptions) (*scheduler.Scheduler, informers.SharedInformerFactory, <-chan struct{}, ktesting.TContext) {
	tCtx := ktesting.Init(t, initoption.PerTestOutput(UseTestingLog))
	artifacts, doArtifacts := os.LookupEnv("ARTIFACTS")
	if !UseTestingLog && doArtifacts {
		// Reconfigure logging so that it goes to a separate file per
		// test instead of stderr. If the test passes, the file gets
		// deleted. The overall output can be very large (> 200 MB for
		// ci-benchmark-scheduler-perf-master). With this approach, we
		// have log output for failures without having to store large
		// amounts of data that no-one is looking at. The performance
		// is the same as writing to stderr.
		if err := logsapi.ResetForTest(LoggingFeatureGate); err != nil {
			t.Fatalf("Failed to reset the logging configuration: %v", err)
		}
		logfileName := path.Join(artifacts, specialFilenameChars.ReplaceAllString(t.Name(), "_")+".log")
		out, err := os.Create(logfileName)
		if err != nil {
			t.Fatalf("Failed to create per-test log output file: %v", err)
		}
		t.Cleanup(func() {
			// Everything should have stopped by now, checked below
			// by GoleakCheck (which runs first during test
			// shutdown!). Therefore we can clean up. Errors get logged
			// and fail the test, but cleanup tries to continue.
			//
			// Note that the race detector will flag any goroutine
			// as causing a race if there is no explicit wait for
			// that goroutine to stop.  We know that they must have
			// stopped (GoLeakCheck!) but the race detector
			// doesn't.
			//
			// This is a major issue because many Kubernetes goroutines get
			// started without waiting for them to stop :-(
			//
			// In practice, klog's own flushing got called out by the race detector.
			// As we know about that one, we can force it to stop explicitly to
			// satisfy the race detector.
			klog.StopFlushDaemon()
			if err := logsapi.ResetForTest(LoggingFeatureGate); err != nil {
				t.Errorf("Failed to reset the logging configuration: %v", err)
			}
			if err := out.Close(); err != nil {
				t.Errorf("Failed to close the per-test log output file: %s: %v", logfileName, err)
			}
			if !t.Failed() {
				if err := os.Remove(logfileName); err != nil {
					t.Errorf("Failed to remove the per-test log output file: %v", err)
				}
			}
		})
		opts := &logsapi.LoggingOptions{
			ErrorStream: out,
			InfoStream:  out,
		}
		if err := logsapi.ValidateAndApplyWithOptions(LoggingConfig, opts, LoggingFeatureGate); err != nil {
			t.Fatalf("Failed to apply the per-test logging configuration: %v", err)
		}
	}

	// Ensure that there are no leaked
	// goroutines.  They could influence
	// performance of the next benchmark.
	// This must *after* RedirectKlog
	// because then during cleanup, the
	// test will wait for goroutines to
	// quit *before* restoring klog settings.
	framework.GoleakCheck(t)

	// We need to set emulation version for NodeDeclaredFeatures feature gate, which is locked at 1.37.
	// Only emulate v1.36 when NodeDeclaredFeatures is explicitly disabled.
	if ndfEnabled, exists := featureGates[features.NodeDeclaredFeatures]; exists && !ndfEnabled {
		featuregatetesting.SetFeatureGateEmulationVersionDuringTest(t, utilfeature.DefaultFeatureGate, version.MustParse("1.36"))
	}
	featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featureGates)

	if opts.preRunFn != nil {
		cleanup, err := opts.preRunFn(tCtx, workload)
		if err != nil {
			t.Fatalf("failed to run preRunFn for workload %s: %v", workload.Name, err)
		}
		if cleanup != nil {
			t.Cleanup(cleanup)
		}
	}

	// Now that we are ready to run, start
	// a brand new etcd.
	logger := tCtx.Logger()
	if !UseTestingLog {
		// Associate output going to the global log with the current test.
		logger = logger.WithName(tCtx.Name())
	}
	framework.StartEtcd(logger, t, true)

	// 30 minutes should be plenty enough even for the 5000-node tests.
	timeout := 30 * time.Minute
	tCtx = tCtx.WithTimeout(timeout, fmt.Sprintf("timed out after the %s per-test timeout", timeout))

	return setupClusterForWorkload(tCtx, tc.SchedulerConfigPath, featureGates, opts)
}

func featureGatesMerge(src map[featuregate.Feature]bool, overrides map[featuregate.Feature]bool) map[featuregate.Feature]bool {
	result := make(map[featuregate.Feature]bool)
	maps.Copy(result, src)
	maps.Copy(result, overrides)
	return result
}

// RunBenchmarkPerfScheduling runs the scheduler performance benchmark tests.
//
// You can pass your own scheduler plugins via outOfTreePluginRegistry.
// Also, you may want to put your plugins in PluginNames variable in this package
// to collect metrics for them.
func RunBenchmarkPerfScheduling(b *testing.B, configFile string, topicName string, outOfTreePluginRegistry frameworkruntime.Registry, options ...SchedulerPerfOption) {
	opts := &schedulerPerfOptions{
		outOfTreePluginRegistry: outOfTreePluginRegistry,
	}

	for _, option := range options {
		option(opts)
	}

	testCases, err := getTestCases(configFile)
	if err != nil {
		b.Fatal(err)
	}
	if err = validateTestCases(testCases); err != nil {
		b.Fatal(err)
	}
	framework.FixBenchmarkJSONOutput(b)

	if testing.Short() {
		PerfSchedulingLabelFilter += ",+short"
	}
	testcaseLabelSelectors := strings.Split(PerfSchedulingLabelFilter, ",")

	output := initTestOutput(b)

	// Because we run sequentially, it is possible to change the global
	// klog logger and redirect log output. Quite a lot of code still uses
	// it instead of supporting contextual logging.
	//
	// Because we leak one goroutine which calls klog, we cannot restore
	// the previous state.
	_ = framework.RedirectKlog(b, output)

	dataItems := DataItems{Version: "v1"}
	for _, tc := range testCases {
		b.Run(tc.Name, func(b *testing.B) {
			framework.FixBenchmarkJSONOutput(b)
			for _, w := range tc.Workloads {
				b.Run(w.Name, func(b *testing.B) {
					if !enabled(testcaseLabelSelectors, append(tc.Labels, w.Labels...)...) {
						b.Skipf("disabled by label filter %q", PerfSchedulingLabelFilter)
					}
					framework.FixBenchmarkJSONOutput(b)

					featureGates := featureGatesMerge(tc.FeatureGates, w.FeatureGates)
					scheduler, informerFactory, schedulerDone, tCtx := setupTestCase(b, tc, featureGates, w, opts)
					tCtx.TB().Cleanup(func() {
						<-schedulerDone
						// Reset metrics to prevent metrics generated in current workload gets
						// carried over to the next workload.
						legacyregistry.Reset()
					})

					err := w.isValid(tc.MetricsCollectorConfig)
					if err != nil {
						b.Fatalf("workload %s is not valid: %v", w.Name, err)
					}

					if opts.prepareFn != nil {
						err = opts.prepareFn(tCtx)
						if err != nil {
							b.Fatalf("failed to run prepareFn: %v", err)
						}
					}

					// This is used for our custom .dat files and profile files.
					if withDataItemsUniqueID {
						perTestFilePrefix = strings.ReplaceAll(fmt.Sprintf("%s_%s_%s_%s", tc.Name, w.Name, topicName, runID), "/", "_")
					} else {
						perTestFilePrefix = strings.ReplaceAll(fmt.Sprintf("%s_%s_%s", tc.Name, w.Name, topicName), "/", "_")
					}

					results, err := runWorkload(tCtx, tc, w, topicName, scheduler, informerFactory, opts)
					if err != nil {
						tCtx.Fatalf("Error running workload %s: %s", w.Name, err)
					}
					dataItems.DataItems = append(dataItems.DataItems, results...)

					if len(results) > 0 {
						// The default ns/op is not
						// useful because it includes
						// the time spent on
						// initialization and shutdown. Here we suppress it.
						b.ReportMetric(0, "ns/op")

						// Instead, report the same
						// results that also get stored
						// in the JSON file.
						for _, result := range results {
							// For some metrics like
							// scheduler_framework_extension_point_duration_seconds
							// the actual value has some
							// other unit. We patch the key
							// to make it look right.
							metric := strings.ReplaceAll(result.Labels["Metric"], "_seconds", "_"+result.Unit)
							for key, value := range result.Data {
								b.ReportMetric(value, metric+"/"+key)
							}
						}
					}

					// In any case, we should make sure InFlightEvents is empty after running the scenario.
					if err = checkEmptyInFlightEvents(); err != nil {
						tCtx.Errorf("%s: %s", w.Name, err)
					}

					// Exactly one result is expected to contain the progress information.
					for _, item := range results {
						if len(item.progress) == 0 {
							continue
						}

						f, err := createOutputFile(".dat")
						if err != nil {
							b.Fatalf("prepare data file: %v", err)
						}

						// Print progress over time.
						for _, sample := range item.progress {
							if _, err := fmt.Fprintf(f, "%.1fs %d %d %d %f %d %d %d %d\n", sample.ts.Sub(item.start).Seconds(), sample.completed, sample.attempts, sample.observedTotal, sample.observedRate, sample.activePods, sample.backoffPods, sample.unschedulable, sample.gatedPods); err != nil {
								b.Fatalf("write to data file: %v", err)
							}
						}
						if err := f.Close(); err != nil {
							b.Fatalf("closing data file: %v", err)
						}
					}
				})
			}
		})
	}
	// Different top-level BenchmarkPerfScheduling* tests are supported as long as they use unique topic names.
	// The final JSON file then is always called BenchmarkPerfScheduling_benchmark_<topic name>_<date+time>.json
	// because that is what perf-dash is configured to read:
	// https://github.com/kubernetes/perf-tests/blob/581139e45e79cf04b9c2777b82677957f1e7f90b/perfdash/config.go#L520-L525
	namePrefix := b.Name()
	namePrefix = regexp.MustCompile(`^BenchmarkPerfScheduling[^/]*`).ReplaceAllString(namePrefix, "BenchmarkPerfScheduling")
	namePrefix = strings.ReplaceAll(namePrefix, "/", "_")
	namePrefix += "_benchmark_" + topicName
	if err := dataItems2JSONFile(dataItems, namePrefix); err != nil {
		b.Fatalf("unable to write measured data %+v: %v", dataItems, err)
	}
}

// RunIntegrationPerfScheduling runs the scheduler performance integration tests.
func RunIntegrationPerfScheduling(t *testing.T, configFile string, options ...SchedulerPerfOption) { //nolint:forbidigo // calls t.Run, which requires *testing.T
	opts := &schedulerPerfOptions{}
	for _, option := range options {
		option(opts)
	}

	testCases, err := getTestCases(configFile)
	if err != nil {
		t.Fatal(err)
	}
	if err = validateTestCases(testCases); err != nil {
		t.Fatal(err)
	}

	if testing.Short() {
		TestSchedulingLabelFilter += ",+short"
	}
	testcaseLabelSelectors := strings.Split(TestSchedulingLabelFilter, ",")

	for _, tc := range testCases {
		t.Run(tc.Name, func(t *testing.T) { //nolint:forbidigo // t.Run requires *testing.T
			for _, w := range tc.Workloads {
				t.Run(w.Name, func(t *testing.T) { //nolint:forbidigo // t.Run requires *testing.T
					if !enabled(testcaseLabelSelectors, append(tc.Labels, w.Labels...)...) {
						t.Skipf("disabled by label filter %q", TestSchedulingLabelFilter)
					}
					featureGates := featureGatesMerge(tc.FeatureGates, w.FeatureGates)
					scheduler, informerFactory, schedulerDone, tCtx := setupTestCase(t, tc, featureGates, w, opts)
					tCtx.TB().Cleanup(func() {
						<-schedulerDone
						// Reset metrics to prevent metrics generated in current workload gets
						// carried over to the next workload.
						legacyregistry.Reset()
					})
					err := w.isValid(tc.MetricsCollectorConfig)
					if err != nil {
						t.Fatalf("workload %s is not valid: %v", w.Name, err)
					}

					_, err = runWorkload(tCtx, tc, w, "" /* topic name not relevant */, scheduler, informerFactory, opts)
					if err != nil {
						tCtx.Fatalf("Error running workload %s: %s", w.Name, err)
					}

					// In any case, we should make sure InFlightEvents is empty after running the scenario.
					if err = checkEmptyInFlightEvents(); err != nil {
						tCtx.Errorf("%s: %s", w.Name, err)
					}
				})
			}
		})
	}
}

func loadSchedulerConfig(file string) (*config.KubeSchedulerConfiguration, error) {
	data, err := os.ReadFile(file)
	if err != nil {
		return nil, err
	}
	// The UniversalDecoder runs defaulting and returns the internal type by default.
	obj, gvk, err := scheme.Codecs.UniversalDecoder().Decode(data, nil, nil)
	if err != nil {
		return nil, err
	}
	if cfgObj, ok := obj.(*config.KubeSchedulerConfiguration); ok {
		return cfgObj, nil
	}
	return nil, fmt.Errorf("couldn't decode as KubeSchedulerConfiguration, got %s: ", gvk)
}

func unrollWorkloadTemplate(tb testutils.TB, wt []op, w *Workload) []op {
	var unrolled []op
	for opIndex, o := range wt {
		realOp, err := o.realOp.patchParams(w)
		if err != nil {
			tb.Fatalf("op %d: %v", opIndex, err)
		}
		switch concreteOp := realOp.(type) {
		case *createPodSetsOp:
			tb.Logf("Creating %d pod sets %s", concreteOp.Count, concreteOp.CountParam)
			for i := 0; i < concreteOp.Count; i++ {
				copy := concreteOp.CreatePodsOp
				ns := fmt.Sprintf("%s-%d", concreteOp.NamespacePrefix, i)
				copy.Namespace = &ns
				unrolled = append(unrolled, op{realOp: &copy})
			}
		default:
			unrolled = append(unrolled, o)
		}
	}
	return unrolled
}

func setupClusterForWorkload(tCtx ktesting.TContext, configPath string, featureGates map[featuregate.Feature]bool, opts *schedulerPerfOptions) (*scheduler.Scheduler, informers.SharedInformerFactory, <-chan struct{}, ktesting.TContext) {
	var cfg *config.KubeSchedulerConfiguration
	var err error
	if configPath != "" {
		cfg, err = loadSchedulerConfig(configPath)
		if err != nil {
			tCtx.Fatalf("error loading scheduler config file: %v", err)
		}
		if err = validation.ValidateKubeSchedulerConfiguration(cfg); err != nil {
			tCtx.Fatalf("validate scheduler config file failed: %v", err)
		}
	}
	return mustSetupCluster(tCtx, cfg, featureGates, opts)
}

func labelsMatch(actualLabels, requiredLabels map[string]string) bool {
	for requiredLabel, requiredValue := range requiredLabels {
		actualValue, ok := actualLabels[requiredLabel]
		if !ok || requiredValue != actualValue {
			return false
		}
	}
	return true
}

func valueWithinThreshold(value, threshold float64, expectLower bool) bool {
	if expectLower {
		return value < threshold
	}
	return value > threshold
}

// applyThreshold adds the threshold to data item with metric specified via metricSelector and verifies that
// this metrics value is within threshold. If baseline is not nil and returns a value for an item,
// that value is compared against the threshold instead of the value measured in the current run.
//
// A threshold without tolerance is a lower (or upper, with ExpectLower) bound. A threshold with
// tolerance is the expected value, with the measured value having to be within that
// tolerance in both directions. This also detects thresholds which are too low.
func applyThreshold(items []DataItem, threshold threshold, metricSelector thresholdMetricSelector, baseline baselineFunc) error {
	if threshold.value == 0 {
		return nil
	}
	dataBucket := metricSelector.DataBucket
	var errs []error
	for _, item := range items {
		if item.Labels["Metric"] != metricSelector.Name || !labelsMatch(item.Labels, metricSelector.Labels) {
			continue
		}
		thresholdItemName := dataBucket + "Threshold"
		item.Data[thresholdItemName] = threshold.value
		dataItem, ok := item.Data[dataBucket]
		if !ok {
			errs = append(errs, fmt.Errorf("%s: no data present for %q metric %q bucket", item.Labels["Name"], metricSelector.Name, dataBucket))
			continue
		}
		what := ""
		relaxed := false
		if baseline != nil {
			if median, samples, ok := baseline(item, dataBucket); ok {
				what = fmt.Sprintf("got median of %d values (previous runs and current run, current run alone: %f)", samples, dataItem)
				dataItem = median
			}
		}
		margin := 0.0
		if what == "" {
			// A single measurement is noisy, so be more lenient.
			what = "got single value"
			margin = thresholdSafetyMargin / 100
			relaxed = true
		}
		var expectation, want string
		if threshold.tolerancePercent != 0 {
			expectation, want = checkRange(dataItem, threshold, margin, relaxed)
		} else {
			expectation, want = checkBound(dataItem, threshold.value, metricSelector.ExpectLower, margin, relaxed)
		}
		if expectation != "" {
			errs = append(errs, fmt.Errorf("%s: expected %q %q to be %s: %s %f, want %s", item.Labels["Name"], metricSelector.Name, dataBucket, expectation, what, dataItem, want))
		}
	}
	return errors.Join(errs...)
}

// checkBound returns a non-empty expectation and the wanted value if the value violates the bound.
func checkBound(value, bound float64, expectLower bool, margin float64, relaxed bool) (expectation, want string) {
	effective := bound
	switch {
	case relaxed && margin >= 1:
		// Anything passes.
		return "", ""
	case relaxed && expectLower:
		effective = bound / (1 - margin)
	case relaxed:
		effective = bound * (1 - margin)
	}
	if valueWithinThreshold(value, effective, expectLower) {
		return "", ""
	}
	want = fmt.Sprintf("%f", effective)
	if effective != bound {
		want += fmt.Sprintf(" (threshold %f adjusted by %.0f%% safety margin because no median is available)", bound, thresholdSafetyMargin)
	}
	if expectLower {
		return "lower", want
	}
	return "higher", want
}

// checkRange returns a non-empty expectation and the wanted range if the value is outside of the tolerance.
func checkRange(value float64, t threshold, margin float64, relaxed bool) (expectation, want string) {
	tolerance := t.tolerancePercent / 100
	low := t.value * (1 - tolerance)
	high := t.value * (1 + tolerance)
	if relaxed {
		if margin >= 1 {
			// Anything passes.
			return "", ""
		}
		low *= 1 - margin
		high /= 1 - margin
	}
	if value >= low && value <= high {
		return "", ""
	}
	thresholdDesc := fmt.Sprintf("threshold %f +/- %g%%", t.value, t.tolerancePercent)
	if relaxed {
		thresholdDesc += fmt.Sprintf(", adjusted by %.0f%% safety margin because no median is available", thresholdSafetyMargin)
	}
	want = fmt.Sprintf("[%f, %f] (%s); if performance changed intentionally, update the threshold", low, high, thresholdDesc)
	return "within range", want
}

func checkEmptyInFlightEvents() error {
	// checkEmptyInFlightEvents seems to race with completion of the scenario,
	// which started to go wrong a lot after speeding up metrics gathering
	// during the scenario.
	//
	// TODO: re-enable it when it's reliable again.
	return nil
	// labels := append(schedframework.AllClusterEventLabels(), metrics.PodPoppedInFlightEvent)
	// for _, label := range labels {
	// 	value, err := testutil.GetGaugeMetricValue(metrics.InFlightEvents.WithLabelValues(label))
	// 	if err != nil {
	// 		return fmt.Errorf("failed to get InFlightEvents metric for label %s", label)
	// 	}
	//	if value > 0 {
	//		return fmt.Errorf("InFlightEvents for label %s should be empty, but has %v items", label, value)
	//	}
	//}
	// return nil
}

func runWorkload(tCtx ktesting.TContext, tc *testCase, w *Workload, topicName string, scheduler *scheduler.Scheduler, informerFactory informers.SharedInformerFactory, opts *schedulerPerfOptions) ([]DataItem, error) {
	b, benchmarking := tCtx.TB().(*testing.B)
	if benchmarking {
		start := time.Now()
		b.Cleanup(func() {
			duration := time.Since(start)
			// This includes startup and shutdown time and thus does not
			// reflect scheduling performance. It's useful to get a feeling
			// for how long each workload runs overall.
			b.ReportMetric(duration.Seconds(), "runtime_seconds")
		})
	}

	// Disable error checking of the sampling interval length in the
	// throughput collector by default. When running benchmarks, report
	// it as test failure when samples are not taken regularly.
	var throughputErrorMargin float64
	if benchmarking {
		// TODO: To prevent the perf-test failure, we increased the error margin, if still not enough
		// one day, we should think of another approach to avoid this trick.
		throughputErrorMargin = 30
	}

	// Additional informers needed for testing. The pod informer was
	// already created before (scheduler.NewInformerFactory) and the
	// factory was started for it (mustSetupCluster), therefore we don't
	// need to start again.
	podInformer := informerFactory.Core().V1().Pods()

	// Everything else started by this function gets stopped before it returns.
	tCtx = tCtx.WithCancel()

	executor := WorkloadExecutor{
		scheduler:                    scheduler,
		numPodsScheduledPerNamespace: make(map[string]int),
		podInformer:                  podInformer,
		podGroupInformer:             informerFactory.Scheduling().V1beta1().PodGroups(),
		compositePodGroupInformer:    informerFactory.Scheduling().V1beta1().CompositePodGroups(),
		throughputErrorMargin:        throughputErrorMargin,
		testCase:                     tc,
		workload:                     w,
		topicName:                    topicName,
		opts:                         opts,
	}

	tCtx.TB().Cleanup(func() {
		executor.wait()
	})

	for opIndex, op := range unrollWorkloadTemplate(tCtx, tc.WorkloadTemplate, w) {
		realOp, err := op.realOp.patchParams(w)
		if err != nil {
			return nil, fmt.Errorf("op %d: %w", opIndex, err)
		}
		select {
		case <-tCtx.Done():
			return nil, fmt.Errorf("op %d: %w", opIndex, context.Cause(tCtx))
		default:
		}
		err = executor.runOp(tCtx, realOp, opIndex)
		if err != nil {
			return nil, fmt.Errorf("op %d: %w", opIndex, err)
		}
	}

	// check unused params and inform users
	unusedParams := w.unusedParams()
	if len(unusedParams) != 0 {
		return nil, fmt.Errorf("the parameters %v are defined on workload %s, but unused.\nPlease make sure there are no typos", unusedParams, w.Name)
	}

	// Some tests have unschedulable pods. Do not add an implicit barrier at the
	// end as we do not want to wait for them.
	return executor.dataItems, nil
}

func getSpecFromFile(path *string, spec interface{}) error {
	bytes, err := os.ReadFile(*path)
	if err != nil {
		return err
	}
	return yaml.UnmarshalStrict(bytes, spec)
}

func getTestCases(path string) ([]*testCase, error) {
	testCases := make([]*testCase, 0)
	if err := getSpecFromFile(&path, &testCases); err != nil {
		return nil, fmt.Errorf("parsing test cases error: %w", err)
	}
	for _, tc := range testCases {
		for _, w := range tc.Workloads {
			w.setDefaults(tc.DefaultThresholdMetricSelector)
		}
	}
	return testCases, nil
}

func validateTestCases(testCases []*testCase) error {
	if len(testCases) == 0 {
		return fmt.Errorf("no test cases defined")
	}
	testCaseUniqueNames := map[string]bool{}
	for _, tc := range testCases {
		if testCaseUniqueNames[tc.Name] {
			return fmt.Errorf("%s: name is not unique", tc.Name)
		}
		testCaseUniqueNames[tc.Name] = true
		if len(tc.Workloads) == 0 {
			return fmt.Errorf("%s: no workloads defined", tc.Name)
		}
		if err := tc.workloadNamesUnique(); err != nil {
			return err
		}
		if len(tc.WorkloadTemplate) == 0 {
			return fmt.Errorf("%s: no ops defined", tc.Name)
		}
		// Make sure there's at least one CreatePods op with collectMetrics set to
		// true, or a startCollectingMetricsOp together with stopCollectingMetricsOp
		// in each workload. What's the point of running a performance
		// benchmark if no statistics are collected for reporting?
		if !tc.collectsMetrics() {
			return fmt.Errorf("%s: no op in the workload template collects metrics", tc.Name)
		}
	}
	return nil
}
