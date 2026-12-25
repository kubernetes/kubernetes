# Scheduler Performance Test

This package contains the scheduler performance tests, often called scheduler_perf.
We use it for benchmarking the scheduler with in-tree plugins, which is visible at [perf-dash](https://perf-dash.k8s.io/#/?jobname=scheduler-perf-benchmark&metriccategoryname=Scheduler&metricname=BenchmarkPerfResults&Metric=SchedulingThroughput&Name=SchedulingBasic%2F5000Nodes%2Fnamespace-2&extension_point=not%20applicable&result=not%20applicable).
Also you can use it outside the Kubernetes repository with out-of-tree plugins by making use of `RunBenchmarkPerfScheduling`.

## Motivation

We already have a performance testing system -- Kubemark. However, Kubemark requires setting up and bootstrapping a whole cluster, which takes a lot of time.

We want to have a standard way to reproduce scheduling latency metrics result and benchmark scheduler as simple and fast as possible. We have the following goals:

- Save time on testing
  - The test and benchmark can be run in a single box.
    We only set up components necessary to scheduling without booting up a cluster.
- Profiling runtime metrics to find out bottleneck
  - Write scheduler integration test but focus on performance measurement.
    Take advantage of go profiling tools and collect fine-grained metrics,
    like cpu-profiling, memory-profiling and block-profiling.
- Reproduce test result easily
  - We want to have a known place to do the performance related test for scheduler.
    Developers should just run one script to collect all the information they need.

Currently the test suite has the following:

- benchmark
  - make use of `go test -bench` and report nanosecond/op.
  - schedule b.N pods when the cluster has N nodes and P scheduled pods. Since it takes relatively long time to finish one round, b.N is small: 10 - 100.

## How To Run

### Benchmark tests

To make benchmark results more comparable, the number of cores gets limited to
six in the examples below via `numactl --physcpubind=0-5`.
This is similar to how scheduler_perf is run periodically:
https://github.com/kubernetes/test-infra/blob/45625f266a23ad16629cd64ed77ff6a65455377f/config/jobs/kubernetes/sig-scalability/sig-scalability-periodic-jobs.yaml#L721-L780

Here some explanations for parameters used below:
- `KUBE_CACHE_MUTATION_DETECTOR=false`: prevents enabling the client-go/tools/cache sanity checking,
  which can be expensive (uses DeepEqual) and is off in production
- `KUBE_TIMEOUT=-timeout=1h`: benchmarks may have to run longer than the default 10 minutes
- `FULL_LOG=y`: ensures that benchmark results are shown
- `ARTIFACTS=/tmp`: redirects non-test log output, which is lengthy and breaks parsing by `benchstat`
- `SHORT=-short=false`: enables running benchmarks which run sufficiently long to be meaningful
- `-run=^$`: disables running unit tests
- `-perf-cpuprofile`, `-perf-memprofile`, ..., `-perf-trace`: enable per-test profile or execution trace dumps
- `-data-items-dir`: write data files and profiles into that directory instead of the current directory of each test;
  file names are unique, so it is possible to use the same directory for multiple runs

```shell
# In Kubernetes root path
numactl --physcpubind=0-5 make test-integration WHAT=./test/integration/scheduler_perf/... KUBE_CACHE_MUTATION_DETECTOR=false KUBE_TIMEOUT=-timeout=1h ETCD_LOGLEVEL=warn KUBE_TEST_VMODULE="''" FULL_LOG=y ARTIFACTS=/tmp SHORT=-short=false KUBE_TEST_ARGS='-run=^$ -benchtime=1x -bench=BenchmarkPerfScheduling'
```

The output can used for [`benchstat`](https://pkg.go.dev/golang.org/x/perf/cmd/benchstat)
to summarize results or to do before/after
comparisons. Add `-count=6` to `KUBE_TEST_ARGS` to get statistically relevant
summaries.

The benchmark suite runs all the tests specified under subdirectories split by topic (`<topic>/performance-config.yaml`).
By default, it runs all workloads that have the "performance" label. In the configuration,
labels can be added to a test case and/or individual workloads. Each workload also has
all labels of its test case. The `perf-scheduling-label-filter` command line flag can
be used to select workloads. It works like GitHub label filtering: the flag accepts
a comma-separated list of label names. Each label may have a `+` or `-` as prefix. Labels with
`+` or no prefix must be set for a workload for it to be run. `-` means that the label must not
be set. For example, this runs all performance benchmarks except those that are labeled
as "integration-test":
```shell
numactl --physcpubind=0-5 make test-integration WHAT=./test/integration/scheduler_perf/... KUBE_CACHE_MUTATION_DETECTOR=false KUBE_TIMEOUT=-timeout=1h ETCD_LOGLEVEL=warn KUBE_TEST_VMODULE="''" SHORT=-short=false ARTIFACTS=/tmp FULL_LOG=y KUBE_TEST_ARGS='-run=^$ -benchtime=1x -bench=BenchmarkPerfScheduling -perf-scheduling-label-filter=performance,-integration-test'
```

Once the benchmark is finished, JSON files with metrics are available in the subdirectories (`test/integration/scheduler_perf/config/<topic>`). 
Look for `BenchmarkPerfScheduling_benchmark_YYYY-MM-DDTHH:MM:SSZ.json`.
You can use `-data-items-dir` to generate the metrics files elsewhere.

In case you want to run a specific test in the suite, you can specify the test through `-bench` flag:

Also, bench time is explicitly set to run each test only once (`-benchtime=1x` flag).
Otherwise, the golang benchmark framework will try to run a test more than once in case it ran for less than 1s.

```shell
# In Kubernetes root path
numactl --physcpubind=0-5 make test-integration WHAT=./test/integration/scheduler_perf/... KUBE_CACHE_MUTATION_DETECTOR=false KUBE_TIMEOUT=-timeout=1h ETCD_LOGLEVEL=warn KUBE_TEST_VMODULE="''" SHORT=-short=false ARTIFACTS=/tmp FULL_LOG=y KUBE_TEST_ARGS='-run=^$ -benchtime=1x -bench=BenchmarkPerfScheduling/SchedulingBasic/5000Nodes/5000InitPods/1000PodsToSchedule'
```

It is possible to collect CPU and memory profiles separately for each
profiling step of a test case. This is more useful than `go test -cpuprofile`
or `-mem-profile` because the setup and tear down phases are not included and
because it is possible to investigate different cases individually or
cumulatively. `go tool pprof` automatically merges different profiles of the
same type when it is invoked for more than one file.

The "-delta-mem.prof" file for each test capture the delta between the
allocations from the end of the test and the start of the test, i.e. they only
show allocations which occurred during the profiling step. "-start-mem.prof"
and "-end-mem.prof" are snapshots which include allocations since the start of
the test binary.

Block and mutex profiles and execution traces (includes garbage collection)
are also supported.

```shell
# In Kubernetes root path
rm -rf /tmp/perf-data
numactl --physcpubind=0-5 make test-integration WHAT=./test/integration/scheduler_perf/misc KUBE_CACHE_MUTATION_DETECTOR=false KUBE_TIMEOUT=-timeout=1h ETCD_LOGLEVEL=warn KUBE_TEST_VMODULE="''" FULL_LOG=y ARTIFACTS=/tmp SHORT=-short=false KUBE_TEST_ARGS='-run=^$ -benchtime=1x -bench=BenchmarkPerfScheduling -perf-cpuprofile -perf-memprofile -perf-blockprofile -perf-mutexprofile -perf-trace -data-items-dir=/tmp/perf-data'
go tool pprof -http=:8080 /tmp/perf-data/*-cpu.prof
go tool pprof -http=:8081 /tmp/perf-data/*-delta-mem.prof
go tool trace -http=:8081 /tmp/perf-data/<one file>-trace.out
```

Enabling all profiles and tracing reduces average scheduling throughput by
~8-10% (observed for test/integration/dra). Be careful to only compare results
from runs with identical parameters.

To debug garbage collection, run with `GODEBUG=gctrace=1 FULL_LOG=y`, capture
stdout+stderr, then `grep -e "metrics collection" -e '^gc'`. The garbage
collector output between "Started metrics collection" and "Stopped metrics
collection" is the relevant one for performance.

The `traceparse` tool in `hack/tools/traceparse` summarizes GC activity from
execution trace files. It is useful for comparing two runs and spotting
allocation-driven regressions:

```shell
go -C hack/tools build -o /tmp/traceparse ./traceparse
/tmp/traceparse \
  /tmp/perf-data/before-trace.out \
  /tmp/perf-data/after-trace.out
```

The most diagnostic output is the **GC mark assist** row: it counts goroutine
interruptions caused by allocations outpacing background GC marking. A large
count (or high total duration) in the hot scheduling path directly caps
throughput. See `hack/tools/traceparse/README.md` for details.

For more information, see:
- memory profiles: https://pkg.go.dev/runtime/pprof#Profile
- pprof tool: https://github.com/google/pprof/blob/main/doc/README.md
- traces: https://go.dev/blog/execution-traces-2024
- garbage collector output: https://pkg.go.dev/runtime#hdr-Environment_Variables

### How to configure benchmark tests

Configuration files located under `<topic>/performance-config.yaml` contain a list of templates.
Each template allows to set:
- node manifest
- manifests for initial and testing pod
- number of nodes, number of initial and testing pods
- templates for PVs and PVCs
- feature gates

See `op` data type implementation in [scheduler_perf_test.go](scheduler_perf_test.go) 
for available operations to build `WorkloadTemplate`.

Initial pods create a state of a cluster before the scheduler performance measurement can begin.
Testing pods are then subject to performance measurement.

The configuration files under `<topic>/performance-config.yaml` contain a default list of templates to cover
various scenarios. In case you want to add your own, you can extend the list with new templates.
It's also possible to extend `op` data type, respectively its underlying data types
to extend configuration of possible test cases.

### Logging

The default verbosity is 2 (the recommended value for production). -v can be
used to change this. The log format can be changed with
-logging-format=text|json. The default is to write into a log file (when using
the text format) or stderr (when using JSON). Together these options allow
simulating different real production configurations and to compare their
performance.

During interactive debugging sessions it is possible to enable per-test output
via -use-testing-log.

Log output can be quite large, in particular when running the large benchmarks
and when not using -use-testing-log. For benchmarks, we want to produce that
log output in a realistic way (= write to disk using the normal logging
backends) and only capture the output of a specific test as part of the job
results when that test failed. Therefore each test redirects its own output if
the ARTIFACTS env variable is set to a `$ARTIFACTS/<test name>.log` file and
removes that file only if the test passed.


### Integration tests

To run integration tests, use:
```
make test-integration WHAT=./test/integration/scheduler_perf/... KUBE_TEST_ARGS=-use-testing-log
```

Integration testing uses the same configs (`<topic>/performance-config.yaml`) as
benchmarking. By default, workloads labeled as `integration-test`
are executed as part of integration testing (in ci-kubernetes-integration-master job).
`-test-scheduling-label-filter` can be used to change that.
All test cases should have at least one workload labeled as `integration-test`.

Running the integration tests with command above will only execute the workloads labeled as `short`.
`SHORT=--short=false` variable added to the command can be used to disable this filtering.

We should make each test case with `short` label very small,
so that all tests with the label should take less than 5 min to complete.
The test cases labeled as `short` are executed in pull-kubernetes-integration job.

### Labels used by CI jobs

| CI Job                           | Labels                 |
|----------------------------------|------------------------|
| ci-kubernetes-integration-master | integration-test       |
| pull-kubernetes-integration      | integration-test,short |
| ci-benchmark-scheduler-perf      | performance            |
| pull-kubernetes-scheduler-perf   | performance            |

See the comment on [./misc/performance-config.yaml](./misc/performance-config.yaml) for the details.
Workloads without any labels are good for local usage, because they run faster than performance ones.

## Scheduling throughput thresholds

Thresholds are used to capture scheduler performance regressions in a periodic ci-benchmark-scheduler-perf job. 
Most test cases have a threshold set for the largest `performance` workloads. 
By default, these are defined for the `Average` statistic of the `SchedulingThroughput` metric. 
It is possible to use other metric by configuring `thresholdMetricSelector` per test case or workload. 

If the actual metric value is below the threshold, the test will fail.

A threshold can also be an expected value with a tolerance, written as a string
such as `threshold: "417 +/- 2%"`. Then the value is treated as the expected
median and the test fails if the actual value is outside of that range, in
either direction. This also detects thresholds which have become too low because
performance improved, which would otherwise hide future regressions. It works
the same way in per-topic maps. `thresholdMetricSelector.expectLower` has no
effect for such thresholds.

It's important to note that any test failure will result in a workflow failure,
and consecutive workflow failures will raise an alert.
The thresholds in the `performance-config.yaml` files are ranges (see above):
the expected median plus a tolerance, chosen such that the median of 11
consecutive periodic runs (the 10 previous ones used for the history plus the
current one) stays within the range. Besides regressions, this
also detects improvements, so that the expected value gets updated and does not
hide future regressions.

Thresholds should be adjusted based on the flakiness level and the range observed in the future. 
Remember to set the value for newly added test cases as well, 
but after collecting some data on workload characteristics.

### Checking against the median of previous runs

A single slow periodic run can fail a threshold. With
`-threshold-history-url=gs://kubernetes-ci-logs/logs/ci-benchmark-scheduler-perf-master`
the test reads the results of the most recent finished runs of that job
(`-threshold-history-runs`, default 10, at least 4) from that public GCS bucket via the
GCS JSON API and compares the median of the
corresponding measurement plus the current measurement against the threshold
instead of just the current one.
If the history cannot be loaded because of a network or server problem or has
no matching data, the current value is used. An invalid URL, an unknown job or
unparseable history data fail the test. A median requires at least five values
including the current one, which is why `-threshold-history-runs` must be at
least 4.
The [updating thresholds](#updating-thresholds) instructions take this approach into account.

### Safety margin without history

If no median is available (no `-threshold-history-url`, loading the history
failed because of a network or server problem, or there are fewer than five
matching measurements including the current one), only the current measurement
is checked. An invalid URL, an
unknown job or unparseable history data fail the test instead. A single measurement is noisy, so the threshold gets relaxed by
`-threshold-safety-margin` percent (default 40): a minimum throughput of 100
then becomes 60 and a maximum of 100 becomes 166.7 (100 / (1 - 0.4)).
For a threshold with tolerance, the lower end of the range is reduced and the
upper end increased in the same way.
`-threshold-safety-margin=0` checks against the exact threshold and
`-threshold-safety-margin=100` effectively disables the check.

### How to determine the failed workload

When the workload's scheduling throughput doesn't exceed the threshold, 
the ci-benchmark-scheduler-perf periodic job will fail with an error log such as:

```
--- FAIL: BenchmarkPerfScheduling/SchedulingBasic/5000Nodes_10000Pods
    ...
    scheduler_perf.go:1098: ERROR: op 2: SchedulingBasic/5000Nodes_10000Pods/namespace-2: expected SchedulingThroughput Average to be higher: got 256.12, want 270
```

This allows to analyze which workload failed. Make sure that the failure is not an outlier 
by checking multiple runs of the job. If the failures are not related to any regression, 
but to an incorrect threshold setting, it is reasonable to decrease it.

### Updating Thresholds

These steps can be followed by a human or an AI agent to (re)calculate
thresholds for all `performance` workloads of a test case directory, using the
DRA tests under `dra` as the example. This should be applicable to other
directories because the "Average" "SchedulingThroughput" data point is
typically what the threshold gets defined for.

The last 20 runs are analyzed. The range is chosen as narrow as possible
while the check against the median (see above) would not have failed for any
sliding window of 10 consecutive runs within those 20 runs.

1. **Collect the last 20 runs.** The runs are stored in the `kubernetes-ci-logs`
   GCS bucket. List the run `ID`s with
   `https://storage.googleapis.com/storage/v1/b/kubernetes-ci-logs/o?prefix=logs/ci-benchmark-scheduler-perf-master/&delimiter=/&fields=prefixes,nextPageToken`
   (follow `nextPageToken` until it is gone; IDs sort numerically, newest last).
   Ignore runs whose `<ID>/finished.json` does not have `"result":"SUCCESS"` or
   `"FAILURE"`. For each run, list the artifacts with
   `https://storage.googleapis.com/storage/v1/b/kubernetes-ci-logs/o?prefix=logs/ci-benchmark-scheduler-perf-master/<ID>/artifacts/BenchmarkPerfScheduling_benchmark_dra`
   and download the `BenchmarkPerfScheduling_benchmark_<topic>_<datetime>.json`
   files from `https://storage.googleapis.com/kubernetes-ci-logs/<object name>`.
   There is one file per topic, i.e. the name passed as third parameter to
   `RunBenchmarkPerfScheduling` in the `*_test.go` file
   (for example `dra`, `dra_experimental`, `dra_partitionabledevices`).
   Only the main `dra` directory has two topics (`dra` and `dra_experimental`).
   Use the file whose topic matches the directory. Topic names can be prefixes
   of each other (`dra` and `dra_experimental`), so match the file name
   including the datetime suffix.

2. **Extract the data points.** For each workload with a `threshold`
   in `<dir>/performance-config.yaml`, look in `dataItems` of the matching file
   for the item(s) with `labels.Metric == "SchedulingThroughput"` and
   `labels.Name` starting with `BenchmarkPerfScheduling/<test case>/<workload>/`
   (`BenchmarkPerfSchedulingExperimental/...` for `dra_experimental`).
   The value is `data.Average`. Workloads without such an item (for example
   `PublishResourceSlices`) keep their threshold, if any. If there are several
   items, all of them must pass. The same workload name can occur
   in several test cases, so always match on test case *and* workload.

3. **Calculate the thresholds.** For each item, calculate the median of every
   window of 10 consecutive runs. With fewer values, use all of them. The lowest and
   highest of these medians define the range. The expected value is the
   middle of the range, rounded to an integer (one decimal below 100). The
   tolerance is the smallest percentage with one decimal such that
   `value * (1 - tolerance)` and `value * (1 + tolerance)` cover the whole range,
   but at least 1%. Then add a safety margin of 2 percentage points
   (minimum tolerance therefore 3%): the check uses the median of 11 values
   (10 previous runs plus the current one) and the periodic history only has
   a limited sample of the noise. For workloads with several items, the range must cover
   the medians of all of them. Do not exclude slow runs (for example caused by a
   slow CI node): they happen in the real job, too.

   Slow runs can be clustered (for example a day of slow nodes), in which case
   most of a window is slow and the median is slow, too. If a workload has such
   a "slow mode" (a sizeable share of runs, in streaks, at a similar lower
   level), the range must also cover the individual runs of that mode, not
   just the medians. Isolated outliers do not need to be covered. Describe
   the modes in the comment instead of "covers all 10-run medians". If a run is still
   far below the others, look at the job log
   (`<run>/build-log.txt`, the "pods/s in last interval" lines): a short stall
   is noise, a sustained drop is a regression and must be investigated before
   lowering the threshold. Mention such cases when reporting the result.

   The `pull-kubernetes-scheduler-perf` presubmit enforces the same thresholds
   and is configured like the periodic job (same cluster, 6 CPU / 24Gi, same
   `make test-integration` invocation), but it compares only its own result
   and only gets a handful of runs per PR, so it samples the tail of the noise
   more often than the periodic history suggests. A run that misses many
   unrelated thresholds by a wide margin hit a slow node: retrigger instead of
   lowering all thresholds.

4. **Set the thresholds.** Keep the existing structure: single values stay
   single values, maps stay maps. Each value is a string with the expected
   value and tolerance. In DRA, the map form is used so that the key matches
   the topic name:

   ```yaml
   - name: empty_500nodes
     labels: [performance]
     threshold:
       # <perf-dash URL>
       dra_partitionabledevices: "157 +/- 3.2%" # covers all 10-run medians (155-159) of the last 20 runs, plus 2% margin
   ```

   The comment has the lowest and highest median, the number of runs and
   the margin (`..., plus 2% margin`).
   Calculate every topic separately, also `dra` and `dra_experimental` in
   `dra/performance-config.yaml`.

5. **Add the perf-dash URL** above each map entry for DRA, elsewhere only if requested,
   with the test case and workload substituted into this template (`BenchmarkPerfSchedulingExperimental` for
   `dra_experimental`):

   ```
   https://perf-dash.k8s.io/#/?jobname=scheduler-perf-benchmark&metriccategoryname=Scheduler&metricname=BenchmarkPerfScheduling&Metric=SchedulingThroughput&Name=BenchmarkPerfScheduling%2F<test case>%2F<workload>%2Ftest&event=not%20applicable&extension_point=not%20applicable&plugin=not%20applicable&result=not%20applicable
   ```

6. **Validate.** Parse all `performance-config.yaml` files, check that every
   workload with a threshold still has the same form and the right topic
   key(s), that any URL contains the right
   `<test case>/<workload>`, and run `go test ./test/integration/scheduler_perf/...`
   (at least build) to make sure the configs still load. Check that the
   median of every window of 10 runs is within the new ranges and
   report that together with the table of old and new thresholds.

Do not edit generated files and do not commit the downloaded JSON files.

### Visualization

Some support for visualizing progress over time is built into the
benchmarks. The measurement operation which creates pods writes .dat files like
this:

     test/integration/scheduler_perf/misc/SchedulingBasic_5000Nodes_2023-03-17T14:52:09Z.dat

This file is in a text format that [gnuplot](http://www.gnuplot.info/) can
read. A wrapper script selects some suitable parameters:

     test/integration/scheduler_perf/gnuplot.sh test/integration/scheduler_perf/*/*.dat

It plots in an interactive window by default. To write into a file, use

    test/integration/scheduler_perf/gnuplot.sh \
       -e 'set term png; set output "<output>.png"' \
       test/integration/scheduler_perf/*/*.dat
