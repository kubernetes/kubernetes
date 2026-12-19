/*
Copyright 2021 The Kubernetes Authors.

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

package job

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	batchv1 "k8s.io/api/batch/v1"
	v1 "k8s.io/api/core/v1"
	eventsv1 "k8s.io/api/events/v1"
	schedulingv1 "k8s.io/api/scheduling/v1"
	schedulingv1beta1 "k8s.io/api/scheduling/v1beta1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/apimachinery/pkg/watch"
	"k8s.io/apiserver/pkg/util/feature"
	"k8s.io/client-go/informers"
	clientset "k8s.io/client-go/kubernetes"
	typedv1 "k8s.io/client-go/kubernetes/typed/batch/v1"
	restclient "k8s.io/client-go/rest"
	cache "k8s.io/client-go/tools/cache"
	"k8s.io/client-go/tools/record"
	"k8s.io/client-go/util/retry"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	basemetrics "k8s.io/component-base/metrics"
	"k8s.io/component-base/metrics/testutil"
	"k8s.io/component-helpers/scheduling/schedulingv1/workloadbuilder"
	"k8s.io/klog/v2"
	"k8s.io/klog/v2/ktesting"
	kubeapiservertesting "k8s.io/kubernetes/cmd/kube-apiserver/app/testing"
	podutil "k8s.io/kubernetes/pkg/api/v1/pod"
	apischeduling "k8s.io/kubernetes/pkg/apis/scheduling"
	"k8s.io/kubernetes/pkg/controller"
	jobcontroller "k8s.io/kubernetes/pkg/controller/job"
	"k8s.io/kubernetes/pkg/controller/job/metrics"
	"k8s.io/kubernetes/pkg/controller/scheduling/podgroupprotection"
	"k8s.io/kubernetes/pkg/features"
	"k8s.io/kubernetes/test/integration/framework"
	"k8s.io/kubernetes/test/integration/util"
	"k8s.io/utils/ptr"
)

const waitInterval = time.Second
const fastPodFailureBackoff = 100 * time.Millisecond
const fastSyncJobBatchPeriod = 100 * time.Millisecond

// Time duration used to account for controller latency in tests in which it is
// expected the Job controller does not make a change. In that cases we wait a
// little bit (more than the typical time for a couple of controller syncs) and
// verify there is no change.
const sleepDurationForControllerLatency = 100 * time.Millisecond

const restConfigQPS = 10_000
const restConfigBurst = 10_000

type metricLabelsWithValue struct {
	Labels []string
	Value  int
}

func validateCounterMetric(ctx context.Context, t *testing.T, counterVec *basemetrics.CounterVec, wantMetric metricLabelsWithValue) {
	t.Helper()
	var cmpErr error
	err := wait.PollUntilContextTimeout(ctx, 10*time.Millisecond, 10*time.Second, true, func(ctx context.Context) (bool, error) {
		cmpErr = nil
		value, err := testutil.GetCounterMetricValue(counterVec.WithLabelValues(wantMetric.Labels...))
		if err != nil {
			return true, fmt.Errorf("collecting the %q metric: %w", counterVec.Name, err)
		}
		if wantMetric.Value != int(value) {
			cmpErr = fmt.Errorf("Unexpected metric delta for %q metric with labels %q. want: %v, got: %v", counterVec.Name, wantMetric.Labels, wantMetric.Value, int(value))
			return false, nil
		}
		return true, nil
	})
	if err != nil {
		t.Errorf("Failed waiting for expected metric: %v", err)
	}
	if cmpErr != nil {
		t.Error(cmpErr)
	}
}

func validateTerminatedPodsTrackingFinalizerMetric(ctx context.Context, t *testing.T, want int) {
	validateCounterMetric(ctx, t, metrics.TerminatedPodsTrackingFinalizerTotal, metricLabelsWithValue{
		Value:  want,
		Labels: []string{metrics.Add},
	})
	validateCounterMetric(ctx, t, metrics.TerminatedPodsTrackingFinalizerTotal, metricLabelsWithValue{
		Value:  want,
		Labels: []string{metrics.Delete},
	})
}

// TestJobPodFailurePolicyWithFailedPodDeletedDuringControllerRestart verifies that the job is properly marked as Failed
// in a scenario when the job controller crashes between removing pod finalizers and marking the job as Failed (based on
// the pod failure policy). After the finalizer for the failed pod is removed we remove the failed pod. This step is
// done to simulate what PodGC would do. Then, the test spawns the second instance of the controller to check that it
// will pick up the job state properly and will mark it as Failed, even if th pod triggering the pod failure policy is
// already deleted.
// Note: this scenario requires the use of finalizers. Without finalizers there is no guarantee a failed pod would be
// checked against the pod failure policy rules before its removal by PodGC.
func TestJobPodFailurePolicyWithFailedPodDeletedDuringControllerRestart(t *testing.T) {
	count := int32(3)
	job := batchv1.Job{
		Spec: batchv1.JobSpec{
			Template: v1.PodTemplateSpec{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name:                     "main-container",
							Image:                    "foo",
							ImagePullPolicy:          v1.PullIfNotPresent,
							TerminationMessagePolicy: v1.TerminationMessageFallbackToLogsOnError,
						},
					},
				},
			},
			Parallelism: &count,
			Completions: &count,
			PodFailurePolicy: &batchv1.PodFailurePolicy{
				Rules: []batchv1.PodFailurePolicyRule{
					{
						Action: batchv1.PodFailurePolicyActionFailJob,
						OnExitCodes: &batchv1.PodFailurePolicyOnExitCodesRequirement{
							Operator: batchv1.PodFailurePolicyOnExitCodesOpIn,
							Values:   []int32{5},
						},
					},
				},
			},
		},
	}
	podStatusMatchingOnExitCodesTerminateRule := v1.PodStatus{
		Phase: v1.PodFailed,
		ContainerStatuses: []v1.ContainerStatus{
			{
				Name: "main-container",
				State: v1.ContainerState{
					Terminated: &v1.ContainerStateTerminated{
						ExitCode: 5,
					},
				},
			},
		},
	}
	closeFn, restConfig, cs, ns := setup(t, "simple")
	t.Cleanup(closeFn)

	// Make the job controller significantly slower to trigger race condition.
	restConfig.QPS = 1
	restConfig.Burst = 1
	ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
	t.Cleanup(func() {
		cancel()
	})
	resetMetrics()
	restConfig.QPS = restConfigQPS
	restConfig.Burst = restConfigBurst

	// create a job with a failed pod matching the exit code rule and a couple of successful pods
	jobObj, err := createJobWithDefaults(ctx, cs, ns.Name, &job)
	if err != nil {
		t.Fatalf("Failed to create Job: %v", err)
	}
	validateJobPodsStatus(ctx, t, cs, jobObj, "", podsByStatus{
		Active:      int(count),
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	})

	jobPods, err := getJobPods(ctx, t, cs, jobObj, func(s v1.PodStatus) bool {
		return (s.Phase == v1.PodPending || s.Phase == v1.PodRunning)
	})
	if err != nil {
		t.Fatalf("Failed to list Job Pods: %v", err)
	}

	failedIndex := 1
	wg := sync.WaitGroup{}
	wg.Add(1)

	// Await for the failed pod (with index failedIndex) to have its finalizer
	// removed. The finalizer will be removed by the job controller just after
	// appending the FailureTarget condition to the job to mark it as targeted
	// for failure.
	go func(ctx context.Context) {
		err := wait.PollUntilContextTimeout(ctx, 10*time.Millisecond, time.Minute, true, func(ctx context.Context) (bool, error) {
			failedPodUpdated, err := cs.CoreV1().Pods(jobObj.Namespace).Get(ctx, jobPods[failedIndex].Name, metav1.GetOptions{})
			if err != nil {
				return true, err
			}
			if len(failedPodUpdated.Finalizers) == 0 {
				return true, nil
			}
			return false, nil
		})
		if err != nil {
			t.Logf("Failed awaiting for the finalizer removal for pod %v", klog.KObj(jobPods[failedIndex]))
		}
		wg.Done()
	}(ctx)

	// We update one pod as failed with state matching the pod failure policy rule. This results in removal
	// of the pod finalizer from the pod by the job controller.
	failedPod := jobPods[failedIndex]
	updatedPod := failedPod.DeepCopy()
	updatedPod.Status = podStatusMatchingOnExitCodesTerminateRule
	_, err = updatePodStatuses(ctx, cs, []v1.Pod{*updatedPod})
	if err != nil {
		t.Fatalf("Failed to update pod statuses %q for pods of job %q", err, klog.KObj(jobObj))
	}
	wg.Wait()

	t.Logf("Finalizer is removed for the failed pod %q. Shutting down the controller.", klog.KObj(failedPod))
	// shut down the first job controller as soon as it removed the finalizer for the failed pod. This will
	// likely happen before the first controller is able to mark the job as Failed.
	cancel()

	// Delete the failed pod to make sure it is not used by the second instance of the controller
	_, ctx = ktesting.NewTestContext(t)
	ctx, cancel = context.WithCancel(ctx)
	err = cs.CoreV1().Pods(failedPod.Namespace).Delete(ctx, failedPod.Name, metav1.DeleteOptions{GracePeriodSeconds: ptr.To[int64](0)})
	if err != nil {
		t.Fatalf("Error: '%v' while deleting pod: '%v'", err, klog.KObj(failedPod))
	}
	t.Logf("The failed pod %q is deleted", klog.KObj(failedPod))
	cancel()

	// start the second controller to promote the interim FailureTarget job condition as Failed
	ctx, cancel = startJobControllerAndWaitForCaches(t, restConfig)
	// verify the job is correctly marked as Failed
	validateJobFailed(ctx, t, cs, jobObj)
	validateNoOrphanPodsWithFinalizers(ctx, t, cs, jobObj)
}

// TestJobPodFailurePolicyForPodsDeletedByJobController verifies that FailJob
// rules are not applied to Pods deleted by the Job controller itself, on
// suspend or when lowering parallelism, even if their exit code matches.
func TestJobPodFailurePolicyForPodsDeletedByJobController(t *testing.T) {
	// Keeps the Pods deleted by the Job controller, so that it observes their
	// terminal status, as in the window before kubelet removes the Pod.
	const blockDeletionFinalizerForTest = "fake.example.com/blockDeletion"
	t.Cleanup(setDurationDuringTest(&jobcontroller.SyncJobBatchPeriod, fastSyncJobBatchPeriod))

	testCases := map[string]struct {
		parallelism int32
		completions int32
		// deletePods makes the Job controller delete the Pods.
		deletePods       func(*batchv1.Job)
		wantActive       int
		resume           func(*batchv1.Job)
		wantActiveResume int
	}{
		"suspended Job": {
			parallelism:      1,
			completions:      1,
			deletePods:       func(j *batchv1.Job) { j.Spec.Suspend = new(true) },
			wantActive:       0,
			resume:           func(j *batchv1.Job) { j.Spec.Suspend = new(false) },
			wantActiveResume: 1,
		},
		"lowered parallelism": {
			parallelism: 2,
			completions: 4,
			deletePods:  func(j *batchv1.Job) { j.Spec.Parallelism = ptr.To[int32](1) },
			wantActive:  1,
		},
	}
	closeFn, restConfig, clientSet, ns := setup(t, "pod-failure-policy-deleted-pods")
	t.Cleanup(closeFn)
	for name, tc := range testCases {
		t.Run(name, func(t *testing.T) {
			ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
			t.Cleanup(cancel)

			jobObj, err := createJobWithDefaults(ctx, clientSet, ns.Name, &batchv1.Job{
				Spec: batchv1.JobSpec{
					Parallelism: new(tc.parallelism),
					Completions: new(tc.completions),
					Template: v1.PodTemplateSpec{
						ObjectMeta: metav1.ObjectMeta{
							Finalizers: []string{blockDeletionFinalizerForTest},
						},
					},
					PodFailurePolicy: &batchv1.PodFailurePolicy{
						Rules: []batchv1.PodFailurePolicyRule{
							{
								Action: batchv1.PodFailurePolicyActionFailJob,
								OnExitCodes: &batchv1.PodFailurePolicyOnExitCodesRequirement{
									Operator: batchv1.PodFailurePolicyOnExitCodesOpIn,
									Values:   []int32{143},
								},
							},
						},
					},
				},
			})
			if err != nil {
				t.Fatalf("Failed to create Job: %v", err)
			}
			t.Cleanup(func() {
				if err := cleanUp(ctx, clientSet, jobObj, []string{blockDeletionFinalizerForTest, batchv1.JobTrackingFinalizer}); err != nil {
					t.Errorf("Failed cleanup: %v", err)
				}
			})
			validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
				Active:      int(tc.parallelism),
				Ready:       ptr.To[int32](0),
				Terminating: ptr.To[int32](0),
			})

			jobClient := clientSet.BatchV1().Jobs(ns.Name)
			if _, err := updateJob(ctx, jobClient, jobObj.Name, tc.deletePods); err != nil {
				t.Fatalf("Failed to update Job: %v", err)
			}
			wantTerminating := int(tc.parallelism) - tc.wantActive
			validateJobsPodsStatusOnly(ctx, t, clientSet, jobObj, "after the Job controller deleted Pods", podsByStatus{
				Active:      tc.wantActive,
				Ready:       ptr.To[int32](0),
				Terminating: new(int32(wantTerminating)),
			})

			// The deleted Pods fail with the exit code matching the FailJob rule.
			failDeletedPod := func(p *v1.Pod) bool {
				if p.DeletionTimestamp == nil {
					return false
				}
				p.Status = v1.PodStatus{
					Phase: v1.PodFailed,
					ContainerStatuses: []v1.ContainerStatus{
						{
							Name: "foo",
							State: v1.ContainerState{
								Terminated: &v1.ContainerStateTerminated{
									ExitCode: 143,
								},
							},
						},
					},
				}
				return true
			}
			if _, err := updateJobPodsStatus(ctx, clientSet, jobObj, failDeletedPod, wantTerminating); err != nil {
				t.Fatalf("Failed to update the status of the Pods deleted by the Job controller: %v", err)
			}

			// Terminating drops to 0 once the Job controller observes the failed Pods.
			validateJobsPodsStatusOnly(ctx, t, clientSet, jobObj, "after the deleted Pods failed", podsByStatus{
				Active:      tc.wantActive,
				Ready:       ptr.To[int32](0),
				Terminating: ptr.To[int32](0),
			})
			validateJobNotFailing := func() {
				t.Helper()
				gotJob, err := jobClient.Get(ctx, jobObj.Name, metav1.GetOptions{})
				if err != nil {
					t.Fatalf("Failed to get Job: %v", err)
				}
				for _, cType := range []batchv1.JobConditionType{batchv1.JobFailureTarget, batchv1.JobFailed} {
					if getJobConditionStatus(ctx, gotJob, cType) == v1.ConditionTrue {
						t.Errorf("Unexpected Job condition %q, conditions: %v", cType, gotJob.Status.Conditions)
					}
				}
			}
			validateJobNotFailing()

			if tc.resume != nil {
				if _, err := updateJob(ctx, jobClient, jobObj.Name, tc.resume); err != nil {
					t.Fatalf("Failed to update Job: %v", err)
				}
				validateJobsPodsStatusOnly(ctx, t, clientSet, jobObj, "after resuming the Job", podsByStatus{
					Active:      tc.wantActiveResume,
					Ready:       ptr.To[int32](0),
					Terminating: ptr.To[int32](0),
				})
				validateJobNotFailing()
			}
		})
	}
}

// TestJobPodFailurePolicyFailJobWhenPodDeletionFails verifies that the Job
// still fails by a FailJob rule when deleting the remaining Pods fails in the
// sync matching the rule, as the failed Pod loses its finalizer in that sync.
func TestJobPodFailurePolicyFailJobWhenPodDeletionFails(t *testing.T) {
	t.Cleanup(setDurationDuringTest(&jobcontroller.SyncJobBatchPeriod, fastSyncJobBatchPeriod))

	testCases := map[string]struct {
		// deleteFailedPod deletes the failed Pod before the retry, as PodGC could.
		deleteFailedPod bool
	}{
		"failed Pod remains": {},
		"failed Pod is deleted before the Job controller retries": {
			deleteFailedPod: true,
		},
	}
	closeFn, restConfig, clientSet, ns := setup(t, "pod-failure-policy-pod-deletion-fails")
	t.Cleanup(closeFn)
	for name, tc := range testCases {
		t.Run(name, func(t *testing.T) {
			var failPodDeletions atomic.Bool
			var failedPodDeletions atomic.Int32
			controllerConfig := restclient.CopyConfig(restConfig)
			controllerConfig.WrapTransport = func(rt http.RoundTripper) http.RoundTripper {
				return roundTripperFunc(func(req *http.Request) (*http.Response, error) {
					if failPodDeletions.Load() && req.Method == http.MethodDelete && strings.Contains(req.URL.Path, "/pods/") {
						failedPodDeletions.Add(1)
						return nil, errors.New("injected Pod deletion error")
					}
					return rt.RoundTrip(req)
				})
			}
			ctx, cancel := startJobControllerAndWaitForCaches(t, controllerConfig)
			t.Cleanup(cancel)

			jobObj, err := createJobWithDefaults(ctx, clientSet, ns.Name, &batchv1.Job{
				Spec: batchv1.JobSpec{
					Parallelism: ptr.To[int32](2),
					Completions: ptr.To[int32](2),
					PodFailurePolicy: &batchv1.PodFailurePolicy{
						Rules: []batchv1.PodFailurePolicyRule{
							{
								Action: batchv1.PodFailurePolicyActionFailJob,
								OnExitCodes: &batchv1.PodFailurePolicyOnExitCodesRequirement{
									Operator: batchv1.PodFailurePolicyOnExitCodesOpIn,
									Values:   []int32{5},
								},
							},
						},
					},
				},
			})
			if err != nil {
				t.Fatalf("Failed to create Job: %v", err)
			}
			validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
				Active:      2,
				Ready:       ptr.To[int32](0),
				Terminating: ptr.To[int32](0),
			})
			jobPods, err := getJobPods(ctx, t, clientSet, jobObj, func(s v1.PodStatus) bool {
				return s.Phase == v1.PodPending || s.Phase == v1.PodRunning
			})
			if err != nil {
				t.Fatalf("Failed to list Job Pods: %v", err)
			}

			// One Pod matches the FailJob rule, while deleting the other Pod fails.
			failPodDeletions.Store(true)
			failedPod := jobPods[0].DeepCopy()
			failedPod.Status = v1.PodStatus{
				Phase: v1.PodFailed,
				ContainerStatuses: []v1.ContainerStatus{
					{
						Name: "foo",
						State: v1.ContainerState{
							Terminated: &v1.ContainerStateTerminated{
								ExitCode: 5,
							},
						},
					},
				},
			}
			if _, err := updatePodStatuses(ctx, clientSet, []v1.Pod{*failedPod}); err != nil {
				t.Fatalf("Failed to update Pod status: %v", err)
			}
			podClient := clientSet.CoreV1().Pods(ns.Name)
			if err := wait.PollUntilContextTimeout(ctx, 10*time.Millisecond, wait.ForeverTestTimeout, true, func(ctx context.Context) (bool, error) {
				pod, err := podClient.Get(ctx, failedPod.Name, metav1.GetOptions{})
				if err != nil {
					return false, err
				}
				return !hasJobTrackingFinalizer(pod), nil
			}); err != nil {
				t.Fatalf("Waiting for the finalizer removal from the failed Pod: %v", err)
			}
			if failedPodDeletions.Load() == 0 {
				t.Fatal("The Job controller did not attempt to delete the remaining Pod")
			}

			// The Job status is updated before the finalizer is removed.
			gotJob, err := clientSet.BatchV1().Jobs(ns.Name).Get(ctx, jobObj.Name, metav1.GetOptions{})
			if err != nil {
				t.Fatalf("Failed to get Job: %v", err)
			}
			if getJobConditionStatus(ctx, gotJob, batchv1.JobFailureTarget) != v1.ConditionTrue {
				t.Errorf("Missing the %q condition after the finalizer removal from the failed Pod, conditions: %v", batchv1.JobFailureTarget, gotJob.Status.Conditions)
			}

			if tc.deleteFailedPod {
				if err := podClient.Delete(ctx, failedPod.Name, metav1.DeleteOptions{GracePeriodSeconds: ptr.To[int64](0)}); err != nil {
					t.Fatalf("Failed to delete the failed Pod: %v", err)
				}
			}
			failPodDeletions.Store(false)

			validateJobStatus(ctx, t, clientSet, jobObj, "Terminal", batchv1.JobStatus{
				Failed:      2,
				Ready:       ptr.To[int32](0),
				Terminating: ptr.To[int32](0),
				Conditions: []batchv1.JobCondition{
					{Type: batchv1.JobFailureTarget, Status: v1.ConditionTrue, Reason: batchv1.JobReasonPodFailurePolicy},
					{Type: batchv1.JobFailed, Status: v1.ConditionTrue, Reason: batchv1.JobReasonPodFailurePolicy},
				},
			})
			validateNoOrphanPodsWithFinalizers(ctx, t, clientSet, jobObj)
		})
	}
}

// TestJobPodFailurePolicy tests handling of pod failures with respect to the
// configured pod failure policy rules
func TestJobPodFailurePolicy(t *testing.T) {
	t.Cleanup(setDurationDuringTest(&jobcontroller.DefaultJobPodFailureBackOff, fastPodFailureBackoff))
	job := batchv1.Job{
		Spec: batchv1.JobSpec{
			Template: v1.PodTemplateSpec{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name:                     "main-container",
							Image:                    "foo",
							ImagePullPolicy:          v1.PullIfNotPresent,
							TerminationMessagePolicy: v1.TerminationMessageFallbackToLogsOnError,
						},
					},
				},
			},
			PodFailurePolicy: &batchv1.PodFailurePolicy{
				Rules: []batchv1.PodFailurePolicyRule{
					{
						Action: batchv1.PodFailurePolicyActionIgnore,
						OnPodConditions: []batchv1.PodFailurePolicyOnPodConditionsPattern{
							{
								Type: v1.DisruptionTarget,
							},
						},
					},
					{
						Action: batchv1.PodFailurePolicyActionCount,
						OnExitCodes: &batchv1.PodFailurePolicyOnExitCodesRequirement{
							Operator: batchv1.PodFailurePolicyOnExitCodesOpIn,
							Values:   []int32{10},
						},
					},
					{
						Action: batchv1.PodFailurePolicyActionFailJob,
						OnExitCodes: &batchv1.PodFailurePolicyOnExitCodesRequirement{
							Operator: batchv1.PodFailurePolicyOnExitCodesOpIn,
							Values:   []int32{5, 6, 7},
						},
					},
				},
			},
		},
	}
	podStatusMatchingOnExitCodesTerminateRule := v1.PodStatus{
		Phase: v1.PodFailed,
		ContainerStatuses: []v1.ContainerStatus{
			{
				Name: "main-container",
				State: v1.ContainerState{
					Terminated: &v1.ContainerStateTerminated{
						ExitCode: 5,
					},
				},
			},
		},
	}
	podStatusMatchingOnExitCodesCountRule := v1.PodStatus{
		Phase: v1.PodFailed,
		ContainerStatuses: []v1.ContainerStatus{
			{
				Name: "main-container",
				State: v1.ContainerState{
					Terminated: &v1.ContainerStateTerminated{
						ExitCode: 10,
					},
				},
			},
		},
	}
	podStatusMatchingOnPodConditionsIgnoreRule := v1.PodStatus{
		Phase: v1.PodFailed,
		Conditions: []v1.PodCondition{
			{
				Type:   v1.DisruptionTarget,
				Status: v1.ConditionTrue,
			},
		},
	}
	podStatusNotMatchingAnyRule := v1.PodStatus{
		Phase: v1.PodFailed,
		ContainerStatuses: []v1.ContainerStatus{
			{
				State: v1.ContainerState{
					Terminated: &v1.ContainerStateTerminated{},
				},
			},
		},
	}
	testCases := map[string]struct {
		restartController                        bool
		job                                      batchv1.Job
		podStatus                                v1.PodStatus
		wantActive                               int
		wantFailed                               int
		wantJobConditionType                     batchv1.JobConditionType
		wantJobFinishedMetric                    metricLabelsWithValue
		wantPodFailuresHandledByPolicyRuleMetric *metricLabelsWithValue
	}{
		"pod status matching the configured FailJob rule on exit codes; job terminated": {
			job:                  job,
			podStatus:            podStatusMatchingOnExitCodesTerminateRule,
			wantActive:           0,
			wantFailed:           1,
			wantJobConditionType: batchv1.JobFailed,
			wantJobFinishedMetric: metricLabelsWithValue{
				Labels: []string{"NonIndexed", "failed", "PodFailurePolicy"},
				Value:  1,
			},
			wantPodFailuresHandledByPolicyRuleMetric: &metricLabelsWithValue{
				Labels: []string{"FailJob"},
				Value:  1,
			},
		},
		"pod status matching the configured FailJob rule on exit codes; with controller restart; job terminated": {
			restartController:    true,
			job:                  job,
			podStatus:            podStatusMatchingOnExitCodesTerminateRule,
			wantActive:           0,
			wantFailed:           1,
			wantJobConditionType: batchv1.JobFailed,
			wantJobFinishedMetric: metricLabelsWithValue{
				Labels: []string{"NonIndexed", "failed", "PodFailurePolicy"},
				Value:  1,
			},
		},
		"pod status matching the configured Ignore rule on pod conditions; pod failure not counted": {
			job:                  job,
			podStatus:            podStatusMatchingOnPodConditionsIgnoreRule,
			wantActive:           1,
			wantFailed:           0,
			wantJobConditionType: batchv1.JobComplete,
			wantPodFailuresHandledByPolicyRuleMetric: &metricLabelsWithValue{
				Labels: []string{"Ignore"},
				Value:  1,
			},
			wantJobFinishedMetric: metricLabelsWithValue{
				Labels: []string{"NonIndexed", "succeeded", "CompletionsReached"},
				Value:  1,
			},
		},
		"pod status matching the configured Count rule on exit codes; pod failure counted": {
			job:                  job,
			podStatus:            podStatusMatchingOnExitCodesCountRule,
			wantActive:           1,
			wantFailed:           1,
			wantJobConditionType: batchv1.JobComplete,
			wantJobFinishedMetric: metricLabelsWithValue{
				Labels: []string{"NonIndexed", "succeeded", "CompletionsReached"},
				Value:  1,
			},
			wantPodFailuresHandledByPolicyRuleMetric: &metricLabelsWithValue{
				Labels: []string{"Count"},
				Value:  1,
			},
		},
		"pod status non-matching any configured rule; pod failure counted": {
			job:                  job,
			podStatus:            podStatusNotMatchingAnyRule,
			wantActive:           1,
			wantFailed:           1,
			wantJobConditionType: batchv1.JobComplete,
			wantJobFinishedMetric: metricLabelsWithValue{
				Labels: []string{"NonIndexed", "succeeded", "CompletionsReached"},
				Value:  1,
			},
			wantPodFailuresHandledByPolicyRuleMetric: &metricLabelsWithValue{
				Labels: []string{"Count"},
				Value:  0,
			},
		},
		"pod status matching the configured FailJob rule on a negative exit code - needed for Windows support": {
			job: batchv1.Job{
				Spec: batchv1.JobSpec{
					Template: v1.PodTemplateSpec{
						Spec: v1.PodSpec{
							Containers: []v1.Container{
								{
									Name:                     "main-container",
									Image:                    "foo",
									ImagePullPolicy:          v1.PullIfNotPresent,
									TerminationMessagePolicy: v1.TerminationMessageFallbackToLogsOnError,
								},
							},
						},
					},
					PodFailurePolicy: &batchv1.PodFailurePolicy{
						Rules: []batchv1.PodFailurePolicyRule{
							{
								Action: batchv1.PodFailurePolicyActionFailJob,
								OnExitCodes: &batchv1.PodFailurePolicyOnExitCodesRequirement{
									Operator: batchv1.PodFailurePolicyOnExitCodesOpIn,
									Values:   []int32{-1073741510, 137},
								},
							},
						},
					},
				},
			},
			podStatus: v1.PodStatus{
				Phase: v1.PodFailed,
				ContainerStatuses: []v1.ContainerStatus{
					{
						Name: "main-container",
						State: v1.ContainerState{
							Terminated: &v1.ContainerStateTerminated{
								ExitCode: -1073741510,
							},
						},
					},
				},
			},
			wantActive:           0,
			wantFailed:           1,
			wantJobConditionType: batchv1.JobFailed,
			wantJobFinishedMetric: metricLabelsWithValue{
				Labels: []string{"NonIndexed", "failed", "PodFailurePolicy"},
				Value:  1,
			},
			wantPodFailuresHandledByPolicyRuleMetric: &metricLabelsWithValue{
				Labels: []string{"FailJob"},
				Value:  1,
			},
		},
	}

	closeFn, restConfig, clientSet, ns := setup(t, "pod-failure-policy")
	t.Cleanup(closeFn)
	for name, test := range testCases {
		t.Run(name, func(t *testing.T) {
			resetMetrics()

			ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
			t.Cleanup(func() {
				cancel()
			})

			jobObj, err := createJobWithDefaults(ctx, clientSet, ns.Name, &test.job)
			if err != nil {
				t.Fatalf("Error %q while creating the job %q", err, jobObj.Name)
			}
			validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
				Active:      1,
				Ready:       ptr.To[int32](0),
				Terminating: ptr.To[int32](0),
			})

			op := func(p *v1.Pod) bool {
				p.Status = test.podStatus
				return true
			}

			if _, err := updateJobPodsStatus(ctx, clientSet, jobObj, op, 1); err != nil {
				t.Fatalf("Error %q while updating pod status for Job: %v", err, jobObj.Name)
			}

			if test.restartController {
				cancel()
				ctx, cancel = startJobControllerAndWaitForCaches(t, restConfig)
			}

			validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
				Active:      test.wantActive,
				Failed:      test.wantFailed,
				Ready:       ptr.To[int32](0),
				Terminating: ptr.To[int32](0),
			})

			if test.wantJobConditionType == batchv1.JobComplete {
				if _, err := setJobPodsPhase(ctx, clientSet, jobObj, v1.PodSucceeded, 1); err != nil {
					t.Fatalf("Failed setting phase %q on Job Pod: %v", v1.PodSucceeded, err)
				}
			}
			validateJobCondition(ctx, t, clientSet, jobObj, test.wantJobConditionType)
			validateCounterMetric(ctx, t, metrics.JobFinishedNum, test.wantJobFinishedMetric)
			if test.wantPodFailuresHandledByPolicyRuleMetric != nil {
				validateCounterMetric(ctx, t, metrics.PodFailuresHandledByFailurePolicy, *test.wantPodFailuresHandledByPolicyRuleMetric)
			}
			validateFinishedPodsNoFinalizer(ctx, t, clientSet, jobObj)
		})
	}
}

// TestJobPodFailurePolicyName checks that names appear only in failure messages,
// while condition reasons and metric labels remain unchanged.
func TestJobPodFailurePolicyName(t *testing.T) {
	t.Cleanup(setDurationDuringTest(&jobcontroller.DefaultJobPodFailureBackOff, fastPodFailureBackoff))
	failJobRule := func(name *string, exitCode int32) batchv1.PodFailurePolicyRule {
		return batchv1.PodFailurePolicyRule{
			Name:   name,
			Action: batchv1.PodFailurePolicyActionFailJob,
			OnExitCodes: &batchv1.PodFailurePolicyOnExitCodesRequirement{
				ContainerName: new("main-container"),
				Operator:      batchv1.PodFailurePolicyOnExitCodesOpIn,
				Values:        []int32{exitCode},
			},
		}
	}
	rules := []batchv1.PodFailurePolicyRule{
		failJobRule(new("out-of-quota"), 5),
		failJobRule(nil, 6),
	}

	testCases := map[string]struct {
		enableFeature     bool
		exitCode          int32
		wantRuleNames     []*string
		wantNameInMessage bool
	}{
		"feature enabled, named rule": {
			enableFeature:     true,
			exitCode:          5,
			wantRuleNames:     []*string{new("out-of-quota"), nil},
			wantNameInMessage: true,
		},
		"feature enabled, unnamed rule": {
			enableFeature: true,
			exitCode:      6,
			wantRuleNames: []*string{new("out-of-quota"), nil},
		},
		"feature disabled, rule names are dropped": {
			exitCode:      5,
			wantRuleNames: []*string{nil, nil},
		},
	}

	closeFn, restConfig, clientSet, ns := setup(t, "pod-failure-policy-name")
	t.Cleanup(closeFn)
	for name, tc := range testCases {
		t.Run(name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, feature.DefaultFeatureGate, features.PodFailurePolicyName, tc.enableFeature)
			resetMetrics()

			ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
			t.Cleanup(cancel)

			jobObj, err := createJobWithDefaults(ctx, clientSet, ns.Name, &batchv1.Job{
				Spec: batchv1.JobSpec{
					Template: v1.PodTemplateSpec{
						Spec: v1.PodSpec{
							Containers: []v1.Container{{
								Name:                     "main-container",
								Image:                    "foo",
								ImagePullPolicy:          v1.PullIfNotPresent,
								TerminationMessagePolicy: v1.TerminationMessageFallbackToLogsOnError,
							}},
						},
					},
					PodFailurePolicy: &batchv1.PodFailurePolicy{Rules: slices.Clone(rules)},
				},
			})
			if err != nil {
				t.Fatalf("Failed to create Job: %v", err)
			}
			var gotRuleNames []*string
			for _, rule := range jobObj.Spec.PodFailurePolicy.Rules {
				gotRuleNames = append(gotRuleNames, rule.Name)
			}
			if diff := cmp.Diff(tc.wantRuleNames, gotRuleNames); diff != "" {
				t.Errorf("Unexpected rule names (-want,+got):\n%s", diff)
			}
			validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
				Active:      1,
				Ready:       ptr.To[int32](0),
				Terminating: ptr.To[int32](0),
			})

			op := func(p *v1.Pod) bool {
				p.Status = v1.PodStatus{
					Phase: v1.PodFailed,
					ContainerStatuses: []v1.ContainerStatus{{
						Name:  "main-container",
						State: v1.ContainerState{Terminated: &v1.ContainerStateTerminated{ExitCode: tc.exitCode}},
					}},
				}
				return true
			}
			if _, err := updateJobPodsStatus(ctx, clientSet, jobObj, op, 1); err != nil {
				t.Fatalf("Failed to update pod status for Job %q: %v", jobObj.Name, err)
			}

			validateJobCondition(ctx, t, clientSet, jobObj, batchv1.JobFailed)
			j, err := clientSet.BatchV1().Jobs(jobObj.Namespace).Get(ctx, jobObj.Name, metav1.GetOptions{})
			if err != nil {
				t.Fatalf("Failed to get Job: %v", err)
			}
			for _, cType := range []batchv1.JobConditionType{batchv1.JobFailureTarget, batchv1.JobFailed} {
				var gotReason string
				var gotMessage string
				for _, c := range j.Status.Conditions {
					if c.Type == cType {
						gotReason = c.Reason
						gotMessage = c.Message
					}
				}
				if gotReason != batchv1.JobReasonPodFailurePolicy {
					t.Errorf("Unexpected %s condition reason: want %q, got %q", cType, batchv1.JobReasonPodFailurePolicy, gotReason)
				}
				if strings.Contains(gotMessage, "(out-of-quota)") != tc.wantNameInMessage {
					t.Errorf("Unexpected %s condition message: want named rule %t, got %q", cType, tc.wantNameInMessage, gotMessage)
				}
			}
			validateCounterMetric(ctx, t, metrics.JobFinishedNum, metricLabelsWithValue{
				Labels: []string{"NonIndexed", "failed", batchv1.JobReasonPodFailurePolicy},
				Value:  1,
			})
		})
	}
}

// TestSuccessPolicy tests handling of job and its pods when
// successPolicy is used.
func TestSuccessPolicy(t *testing.T) {
	type podTerminationWithExpectations struct {
		index                int
		status               v1.PodStatus
		wantActive           int
		wantFailed           int
		wantSucceeded        int
		wantActiveIndexes    sets.Set[int]
		wantCompletedIndexes string
		wantFailedIndexes    *string
		wantTerminating      *int32
	}

	podTemplateSpec := v1.PodTemplateSpec{
		Spec: v1.PodSpec{
			Containers: []v1.Container{
				{
					Name:                     "main-container",
					Image:                    "foo",
					ImagePullPolicy:          v1.PullIfNotPresent,
					TerminationMessagePolicy: v1.TerminationMessageFallbackToLogsOnError,
				},
			},
		},
	}
	testCases := map[string]struct {
		job                      batchv1.Job
		podTerminations          []podTerminationWithExpectations
		wantConditionTypes       []batchv1.JobConditionType
		wantJobFinishedNumMetric []metricLabelsWithValue
	}{
		"all indexes succeeded": {
			job: batchv1.Job{
				Spec: batchv1.JobSpec{
					Parallelism:    ptr.To[int32](1),
					Completions:    ptr.To[int32](1),
					CompletionMode: completionModePtr(batchv1.IndexedCompletion),
					Template:       podTemplateSpec,
					SuccessPolicy: &batchv1.SuccessPolicy{
						Rules: []batchv1.SuccessPolicyRule{{
							SucceededIndexes: ptr.To("0"),
						}},
					},
				},
			},
			podTerminations: []podTerminationWithExpectations{
				{
					index: 0,
					status: v1.PodStatus{
						Phase: v1.PodSucceeded,
					},
					wantActive:           0,
					wantFailed:           0,
					wantSucceeded:        1,
					wantCompletedIndexes: "0",
					wantTerminating:      ptr.To[int32](0),
				},
			},
			wantConditionTypes: []batchv1.JobConditionType{batchv1.JobSuccessCriteriaMet, batchv1.JobComplete},
			wantJobFinishedNumMetric: []metricLabelsWithValue{
				{
					Labels: []string{"Indexed", "succeeded", "SuccessPolicy"},
					Value:  1,
				},
			},
		},
		"job without successPolicy; incremented the jobs_finished_total metric with CompletionsReached reason": {
			job: batchv1.Job{
				Spec: batchv1.JobSpec{
					Parallelism:    ptr.To[int32](1),
					Completions:    ptr.To[int32](1),
					CompletionMode: completionModePtr(batchv1.IndexedCompletion),
					Template:       podTemplateSpec,
				},
			},
			podTerminations: []podTerminationWithExpectations{
				{
					index: 0,
					status: v1.PodStatus{
						Phase: v1.PodSucceeded,
					},
					wantActive:           0,
					wantFailed:           0,
					wantSucceeded:        1,
					wantCompletedIndexes: "0",
					wantTerminating:      ptr.To[int32](0),
				},
			},
			wantConditionTypes: []batchv1.JobConditionType{batchv1.JobSuccessCriteriaMet, batchv1.JobComplete},
			wantJobFinishedNumMetric: []metricLabelsWithValue{
				{
					Labels: []string{"Indexed", "succeeded", "CompletionsReached"},
					Value:  1,
				},
			},
		},
		"job with successPolicy with succeededIndexes; job has SuccessCriteriaMet and Complete conditions even if some indexes remain pending": {
			job: batchv1.Job{
				Spec: batchv1.JobSpec{
					Parallelism:    ptr.To[int32](2),
					Completions:    ptr.To[int32](2),
					CompletionMode: completionModePtr(batchv1.IndexedCompletion),
					Template:       podTemplateSpec,
					SuccessPolicy: &batchv1.SuccessPolicy{
						Rules: []batchv1.SuccessPolicyRule{{
							SucceededIndexes: ptr.To("1"),
						}},
					},
				},
			},
			podTerminations: []podTerminationWithExpectations{
				{
					index: 0,
					status: v1.PodStatus{
						Phase: v1.PodPending,
					},
					wantActive:        2,
					wantActiveIndexes: sets.New(0, 1),
					wantFailed:        0,
					wantSucceeded:     0,
					wantTerminating:   ptr.To[int32](0),
				},
				{
					index: 1,
					status: v1.PodStatus{
						Phase: v1.PodSucceeded,
					},
					wantActive:           0,
					wantFailed:           0,
					wantSucceeded:        1,
					wantCompletedIndexes: "1",
					wantTerminating:      ptr.To[int32](0),
				},
			},
			wantConditionTypes: []batchv1.JobConditionType{batchv1.JobSuccessCriteriaMet, batchv1.JobComplete},
			wantJobFinishedNumMetric: []metricLabelsWithValue{
				{
					Labels: []string{"Indexed", "succeeded", "SuccessPolicy"},
					Value:  1,
				},
			},
		},
		"job with successPolicy with succeededCount; job has SuccessCriteriaMet and Complete conditions even if some indexes remain pending": {
			job: batchv1.Job{
				Spec: batchv1.JobSpec{
					Parallelism:    ptr.To[int32](2),
					Completions:    ptr.To[int32](2),
					CompletionMode: completionModePtr(batchv1.IndexedCompletion),
					Template:       podTemplateSpec,
					SuccessPolicy: &batchv1.SuccessPolicy{
						Rules: []batchv1.SuccessPolicyRule{{
							SucceededCount: ptr.To[int32](1),
						}},
					},
				},
			},
			podTerminations: []podTerminationWithExpectations{
				{
					index: 0,
					status: v1.PodStatus{
						Phase: v1.PodPending,
					},
					wantActive:        2,
					wantActiveIndexes: sets.New(0, 1),
					wantFailed:        0,
					wantSucceeded:     0,
					wantTerminating:   ptr.To[int32](0),
				},
				{
					index: 1,
					status: v1.PodStatus{
						Phase: v1.PodSucceeded,
					},
					wantActive:           0,
					wantFailed:           0,
					wantSucceeded:        1,
					wantCompletedIndexes: "1",
					wantTerminating:      ptr.To[int32](0),
				},
			},
			wantConditionTypes: []batchv1.JobConditionType{batchv1.JobSuccessCriteriaMet, batchv1.JobComplete},
			wantJobFinishedNumMetric: []metricLabelsWithValue{
				{
					Labels: []string{"Indexed", "succeeded", "SuccessPolicy"},
					Value:  1,
				},
			},
		},
		"job with successPolicy and backoffLimitPerIndex; job has a Failed condition if job meets backoffLimitPerIndex": {
			job: batchv1.Job{
				Spec: batchv1.JobSpec{
					Parallelism:          ptr.To[int32](2),
					Completions:          ptr.To[int32](2),
					CompletionMode:       completionModePtr(batchv1.IndexedCompletion),
					BackoffLimitPerIndex: ptr.To[int32](0),
					Template:             podTemplateSpec,
					SuccessPolicy: &batchv1.SuccessPolicy{
						Rules: []batchv1.SuccessPolicyRule{{
							SucceededCount: ptr.To[int32](1),
						}},
					},
				},
			},
			podTerminations: []podTerminationWithExpectations{
				{
					index: 0,
					status: v1.PodStatus{
						Phase: v1.PodFailed,
					},
					wantActive:        1,
					wantActiveIndexes: sets.New(1),
					wantFailed:        1,
					wantFailedIndexes: ptr.To("0"),
					wantSucceeded:     0,
					wantTerminating:   ptr.To[int32](0),
				},
				{
					index: 1,
					status: v1.PodStatus{
						Phase: v1.PodSucceeded,
					},
					wantActive:           0,
					wantFailed:           1,
					wantSucceeded:        1,
					wantFailedIndexes:    ptr.To("0"),
					wantCompletedIndexes: "1",
					wantTerminating:      ptr.To[int32](0),
				},
			},
			wantConditionTypes: []batchv1.JobConditionType{batchv1.JobFailed},
		},
	}

	closeFn, restConfig, clientSet, ns := setup(t, "success-policy")
	t.Cleanup(closeFn)
	for name, tc := range testCases {
		t.Run(name, func(t *testing.T) {
			resetMetrics()

			ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
			t.Cleanup(cancel)

			jobObj, err := createJobWithDefaults(ctx, clientSet, ns.Name, &tc.job)
			if err != nil {
				t.Fatalf("Error %v while creating the Job %q", err, jobObj.Name)
			}
			validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
				Active:      int(*tc.job.Spec.Parallelism),
				Ready:       ptr.To[int32](0),
				Terminating: ptr.To[int32](0),
			})
			for _, podTermination := range tc.podTerminations {
				pod, err := getActivePodForIndex(ctx, clientSet, jobObj, podTermination.index)
				if err != nil {
					t.Fatalf("Listing Job Pods: %v", err)
				}
				pod.Status = podTermination.status
				if _, err = clientSet.CoreV1().Pods(pod.Namespace).UpdateStatus(ctx, pod, metav1.UpdateOptions{}); err != nil {
					t.Fatalf("Error updating the Pod %q: %v", klog.KObj(pod), err)
				}
				validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
					Active:      podTermination.wantActive,
					Succeeded:   podTermination.wantSucceeded,
					Failed:      podTermination.wantFailed,
					Ready:       ptr.To[int32](0),
					Terminating: podTermination.wantTerminating,
				})
				validateIndexedJobPods(ctx, t, clientSet, jobObj, podTermination.wantActiveIndexes, podTermination.wantCompletedIndexes, podTermination.wantFailedIndexes)
			}
			for i := range tc.wantConditionTypes {
				validateJobCondition(ctx, t, clientSet, jobObj, tc.wantConditionTypes[i])
			}
			for i := range tc.wantJobFinishedNumMetric {
				validateCounterMetric(ctx, t, metrics.JobFinishedNum, tc.wantJobFinishedNumMetric[i])
			}
			validateFinishedPodsNoFinalizer(ctx, t, clientSet, jobObj)
		})
	}
}

// TestBackoffLimitPerIndex_DelayedPodDeletion tests the pod deletion is delayed
// until the replacement pod is created, so that the replacement pod has the
// index-failure-count annotation bumped, when BackoffLimitPerIndex is used.
func TestBackoffLimitPerIndex_DelayedPodDeletion(t *testing.T) {
	t.Cleanup(setDurationDuringTest(&jobcontroller.DefaultJobPodFailureBackOff, fastPodFailureBackoff))

	closeFn, restConfig, clientSet, ns := setup(t, "backoff-limit-per-index-failed")
	t.Cleanup(closeFn)
	ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
	t.Cleanup(cancel)

	jobObj, err := createJobWithDefaults(ctx, clientSet, ns.Name, &batchv1.Job{
		Spec: batchv1.JobSpec{
			Parallelism:          ptr.To[int32](1),
			Completions:          ptr.To[int32](1),
			BackoffLimitPerIndex: ptr.To[int32](1),
			CompletionMode:       completionModePtr(batchv1.IndexedCompletion),
		},
	})
	if err != nil {
		t.Fatalf("Failed to create Job: %v", err)
	}
	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
		Active:      1,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	})
	validateIndexedJobPods(ctx, t, clientSet, jobObj, sets.New(0), "", ptr.To(""))

	// First pod from index 0 failed.
	if err := setJobPhaseForIndex(ctx, clientSet, jobObj, v1.PodFailed, 0); err != nil {
		t.Fatal("Failed trying to fail pod with index 0")
	}
	// Delete the failed pod
	pod, err := getJobPodForIndex(ctx, clientSet, jobObj, 0, func(_ *v1.Pod) bool { return true })
	if err != nil {
		t.Fatalf("failed to get terminal pod for index: %v", 0)
	}
	if err := clientSet.CoreV1().Pods(pod.Namespace).Delete(ctx, pod.Name, metav1.DeleteOptions{}); err != nil {
		t.Fatalf("failed to delete pod: %v, error: %v", klog.KObj(pod), err)
	}

	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
		Active:      1,
		Failed:      1,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	})
	validateIndexedJobPods(ctx, t, clientSet, jobObj, sets.New(0), "", ptr.To(""))

	// Verify the replacement pod is created and has the index-failure-count
	// annotation bumped.
	replacement, err := getActivePodForIndex(ctx, clientSet, jobObj, 0)
	if err != nil {
		t.Fatalf("Failed to get active replacement pod for index: %v, error: %v", 0, err)
	}
	gotIndexFailureCount, err := getIndexFailureCount(replacement)
	if err != nil {
		t.Fatalf("Failed read the index failure count annotation for pod: %v, error: %v", klog.KObj(replacement), err)
	}
	if diff := cmp.Diff(1, gotIndexFailureCount); diff != "" {
		t.Errorf("Unexpected index failure count for the replacement pod: %s", diff)
	}
	if err := setJobPhaseForIndex(ctx, clientSet, jobObj, v1.PodSucceeded, 0); err != nil {
		t.Fatal("Failed trying to fail pod with index 0")
	}
	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
		Active:      0,
		Succeeded:   1,
		Failed:      1,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	})
	validateJobComplete(ctx, t, clientSet, jobObj)
}

// TestBackoffLimitPerIndex_JobPodsCreatedWithExponentialBackoff tests that the
// pods are recreated with expotential backoff delay computed independently
// per index. Scenario:
// - fail index 0
// - fail index 0
// - fail index 1
// - succeed index 0
// - fail index 1
// - succeed index 1
func TestBackoffLimitPerIndex_JobPodsCreatedWithExponentialBackoff(t *testing.T) {
	t.Cleanup(setDurationDuringTest(&jobcontroller.DefaultJobPodFailureBackOff, 2*time.Second))

	closeFn, restConfig, clientSet, ns := setup(t, "simple")
	t.Cleanup(closeFn)
	ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
	t.Cleanup(cancel)

	jobObj, err := createJobWithDefaults(ctx, clientSet, ns.Name, &batchv1.Job{
		Spec: batchv1.JobSpec{
			Completions:          ptr.To[int32](2),
			Parallelism:          ptr.To[int32](2),
			BackoffLimitPerIndex: ptr.To[int32](2),
			CompletionMode:       completionModePtr(batchv1.IndexedCompletion),
		},
	})
	if err != nil {
		t.Fatalf("Could not create job: %v", err)
	}
	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
		Active:      2,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	})
	validateIndexedJobPods(ctx, t, clientSet, jobObj, sets.New(0, 1), "", ptr.To(""))

	// Fail the first pod for index 0
	if err := setJobPhaseForIndex(ctx, clientSet, jobObj, v1.PodFailed, 0); err != nil {
		t.Fatalf("Failed setting phase %s on Job Pod: %v", v1.PodFailed, err)
	}
	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
		Active:      2,
		Failed:      1,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	})
	validateIndexedJobPods(ctx, t, clientSet, jobObj, sets.New(0, 1), "", ptr.To(""))

	// Fail the second pod for index 0
	if err := setJobPhaseForIndex(ctx, clientSet, jobObj, v1.PodFailed, 0); err != nil {
		t.Fatalf("Failed setting phase %s on Job Pod: %v", v1.PodFailed, err)
	}
	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
		Active:      2,
		Failed:      2,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	})
	validateIndexedJobPods(ctx, t, clientSet, jobObj, sets.New(0, 1), "", ptr.To(""))

	// Fail the first pod for index 1
	if err := setJobPhaseForIndex(ctx, clientSet, jobObj, v1.PodFailed, 1); err != nil {
		t.Fatalf("Failed setting phase %s on Job Pod: %v", v1.PodFailed, err)
	}
	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
		Active:      2,
		Failed:      3,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	})
	validateIndexedJobPods(ctx, t, clientSet, jobObj, sets.New(0, 1), "", ptr.To(""))

	// Succeed the third pod for index 0
	if err := setJobPhaseForIndex(ctx, clientSet, jobObj, v1.PodSucceeded, 0); err != nil {
		t.Fatalf("Failed setting phase %s on Job Pod: %v", v1.PodSucceeded, err)
	}
	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
		Active:      1,
		Failed:      3,
		Succeeded:   1,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	})
	validateIndexedJobPods(ctx, t, clientSet, jobObj, sets.New(1), "0", ptr.To(""))

	// Fail the second pod for index 1
	if err := setJobPhaseForIndex(ctx, clientSet, jobObj, v1.PodFailed, 1); err != nil {
		t.Fatalf("Failed setting phase %s on Job Pod: %v", v1.PodFailed, err)
	}
	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
		Active:      1,
		Failed:      4,
		Succeeded:   1,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	})
	validateIndexedJobPods(ctx, t, clientSet, jobObj, sets.New(1), "0", ptr.To(""))

	// Succeed the third pod for index 1
	if err := setJobPhaseForIndex(ctx, clientSet, jobObj, v1.PodSucceeded, 1); err != nil {
		t.Fatalf("Failed setting phase %s on Job Pod: %v", v1.PodSucceeded, err)
	}
	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
		Active:      0,
		Failed:      4,
		Succeeded:   2,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	})
	validateIndexedJobPods(ctx, t, clientSet, jobObj, sets.New[int](), "0,1", ptr.To(""))
	validateJobComplete(ctx, t, clientSet, jobObj)

	for index := 0; index < int(*jobObj.Spec.Completions); index++ {
		podsForIndex, err := getJobPodsForIndex(ctx, clientSet, jobObj, index, func(_ *v1.Pod) bool { return true })
		if err != nil {
			t.Fatalf("Failed to list job %q pods for index %v, error: %v", klog.KObj(jobObj), index, err)
		}
		validateExpotentialBackoffDelay(t, jobcontroller.DefaultJobPodFailureBackOff, podsForIndex)
	}
}

// TestDelayTerminalPhaseCondition tests the fix for Job controller to delay
// setting the terminal phase conditions (Failed and Complete) until all Pods
// are terminal. The fate of the Job is indicated by the interim Job conditions:
// FailureTarget, or SuccessCriteriaMet.
func TestDelayTerminalPhaseCondition(t *testing.T) {
	const blockDeletionFinalizerForTest string = "fake.example.com/blockDeletion"
	t.Cleanup(setDurationDuringTest(&jobcontroller.DefaultJobPodFailureBackOff, fastPodFailureBackoff))

	podTemplateSpec := v1.PodTemplateSpec{
		ObjectMeta: metav1.ObjectMeta{
			Finalizers: []string{blockDeletionFinalizerForTest},
		},
		Spec: v1.PodSpec{
			Containers: []v1.Container{
				{
					Name:                     "main-container",
					Image:                    "foo",
					ImagePullPolicy:          v1.PullIfNotPresent,
					TerminationMessagePolicy: v1.TerminationMessageFallbackToLogsOnError,
				},
			},
		},
	}
	failOnePod := func(ctx context.Context, clientSet clientset.Interface, jobObj *batchv1.Job) {
		if _, err := setJobPodsPhase(ctx, clientSet, jobObj, v1.PodFailed, 1); err != nil {
			t.Fatalf("Failed setting phase %q on Job Pod: %v", v1.PodFailed, err)
		}
	}
	succeedOnePodAndScaleDown := func(ctx context.Context, clientSet clientset.Interface, jobObj *batchv1.Job) {
		// mark one pod as succeeded
		if err := setJobPhaseForIndex(ctx, clientSet, jobObj, v1.PodSucceeded, 0); err != nil {
			t.Fatalf("Failed setting phase %q on Job Pod: %v", v1.PodSucceeded, err)
		}
		jobClient := clientSet.BatchV1().Jobs(jobObj.Namespace)
		if _, err := updateJob(ctx, jobClient, jobObj.Name, func(j *batchv1.Job) {
			j.Spec.Parallelism = ptr.To[int32](1)
			j.Spec.Completions = ptr.To[int32](1)
		}); err != nil {
			t.Fatalf("Unexpected error when scaling down the job: %v", err)
		}
	}

	testCases := map[string]struct {
		job                batchv1.Job
		action             func(context.Context, clientset.Interface, *batchv1.Job)
		wantInterimStatus  *batchv1.JobStatus
		wantTerminalStatus batchv1.JobStatus
	}{
		"job backoff limit exceeded": {
			job: batchv1.Job{
				Spec: batchv1.JobSpec{
					Parallelism:  ptr.To[int32](2),
					Completions:  ptr.To[int32](2),
					Template:     podTemplateSpec,
					BackoffLimit: ptr.To[int32](0),
				},
			},
			action: failOnePod,
			wantInterimStatus: &batchv1.JobStatus{
				Failed:      2,
				Terminating: ptr.To[int32](1),
				Ready:       ptr.To[int32](0),
				Conditions: []batchv1.JobCondition{
					{
						Type:   batchv1.JobFailureTarget,
						Status: v1.ConditionTrue,
						Reason: batchv1.JobReasonBackoffLimitExceeded,
					},
				},
			},
			wantTerminalStatus: batchv1.JobStatus{
				Failed:      2,
				Terminating: ptr.To[int32](0),
				Ready:       ptr.To[int32](0),
				Conditions: []batchv1.JobCondition{
					{
						Type:   batchv1.JobFailureTarget,
						Status: v1.ConditionTrue,
						Reason: batchv1.JobReasonBackoffLimitExceeded,
					},
					{
						Type:   batchv1.JobFailed,
						Status: v1.ConditionTrue,
						Reason: batchv1.JobReasonBackoffLimitExceeded,
					},
				},
			},
		},
		"job scale down to meet completions": {
			job: batchv1.Job{
				Spec: batchv1.JobSpec{
					Parallelism:    ptr.To[int32](2),
					Completions:    ptr.To[int32](2),
					CompletionMode: ptr.To(batchv1.IndexedCompletion),
					Template:       podTemplateSpec,
				},
			},
			action: succeedOnePodAndScaleDown,
			wantInterimStatus: &batchv1.JobStatus{
				Succeeded:        1,
				Terminating:      ptr.To[int32](1),
				Ready:            ptr.To[int32](0),
				CompletedIndexes: "0",
				Conditions: []batchv1.JobCondition{
					{
						Type:    batchv1.JobSuccessCriteriaMet,
						Status:  v1.ConditionTrue,
						Reason:  batchv1.JobReasonCompletionsReached,
						Message: "Reached expected number of succeeded pods",
					},
				},
			},
			wantTerminalStatus: batchv1.JobStatus{
				Succeeded:        1,
				Terminating:      ptr.To[int32](0),
				Ready:            ptr.To[int32](0),
				CompletedIndexes: "0",
				Conditions: []batchv1.JobCondition{
					{
						Type:    batchv1.JobSuccessCriteriaMet,
						Status:  v1.ConditionTrue,
						Reason:  batchv1.JobReasonCompletionsReached,
						Message: "Reached expected number of succeeded pods",
					},
					{
						Type:    batchv1.JobComplete,
						Status:  v1.ConditionTrue,
						Reason:  batchv1.JobReasonCompletionsReached,
						Message: "Reached expected number of succeeded pods",
					},
				},
			},
		},
	}

	closeFn, restConfig, clientSet, ns := setup(t, "delay-terminal-condition")
	t.Cleanup(closeFn)
	for name, test := range testCases {
		t.Run(name, func(t *testing.T) {
			resetMetrics()

			ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
			t.Cleanup(cancel)

			jobObj, err := createJobWithDefaults(ctx, clientSet, ns.Name, &test.job)
			if err != nil {
				t.Fatalf("Error %q while creating the job %q", err, jobObj.Name)
			}
			t.Cleanup(func() {
				if err := cleanUp(ctx, clientSet, jobObj, []string{blockDeletionFinalizerForTest, batchv1.JobTrackingFinalizer}); err != nil {
					t.Fatalf("Failed cleanup: %v", err)
				}
			})
			jobClient := clientSet.BatchV1().Jobs(jobObj.Namespace)

			waitForPodsToBeActive(ctx, t, jobClient, *jobObj.Spec.Parallelism, jobObj)

			test.action(ctx, clientSet, jobObj)
			if test.wantInterimStatus != nil {
				validateJobStatus(ctx, t, clientSet, jobObj, "Interim", *test.wantInterimStatus)

				// Set terminal phase to all the remaining pods to simulate
				// Kubelet (or other components like PodGC).
				jobPods, err := getJobPods(ctx, t, clientSet, jobObj, func(s v1.PodStatus) bool {
					return (s.Phase == v1.PodPending || s.Phase == v1.PodRunning)
				})
				if err != nil {
					t.Fatalf("Failed to list Job Pods: %v", err)
				}
				if _, err := setJobPodsPhase(ctx, clientSet, jobObj, v1.PodSucceeded, len(jobPods)); err != nil {
					t.Fatalf("Failed setting phase %q on Job Pod: %v", v1.PodSucceeded, err)
				}
			}
			validateJobStatus(ctx, t, clientSet, jobObj, "Terminal", test.wantTerminalStatus)
		})
	}
}

// TestBackoffLimitPerIndex tests handling of job and its pods when
// backoff limit per index is used.
func TestBackoffLimitPerIndex(t *testing.T) {
	t.Cleanup(setDurationDuringTest(&jobcontroller.DefaultJobPodFailureBackOff, fastPodFailureBackoff))

	type podTerminationWithExpectations struct {
		index                          int
		status                         v1.PodStatus
		wantActive                     int
		wantFailed                     int
		wantSucceeded                  int
		wantActiveIndexes              sets.Set[int]
		wantCompletedIndexes           string
		wantFailedIndexes              *string
		wantReplacementPodFailureCount *int
		wantTerminating                *int32
	}

	podTemplateSpec := v1.PodTemplateSpec{
		Spec: v1.PodSpec{
			Containers: []v1.Container{
				{
					Name:                     "main-container",
					Image:                    "foo",
					ImagePullPolicy:          v1.PullIfNotPresent,
					TerminationMessagePolicy: v1.TerminationMessageFallbackToLogsOnError,
				},
			},
		},
	}
	testCases := map[string]struct {
		job                               batchv1.Job
		podTerminations                   []podTerminationWithExpectations
		wantJobConditionType              batchv1.JobConditionType
		wantJobFinishedIndexesTotalMetric []metricLabelsWithValue
	}{
		"job succeeded": {
			job: batchv1.Job{
				Spec: batchv1.JobSpec{
					Parallelism:          ptr.To[int32](2),
					Completions:          ptr.To[int32](2),
					CompletionMode:       completionModePtr(batchv1.IndexedCompletion),
					BackoffLimitPerIndex: ptr.To[int32](1),
					Template:             podTemplateSpec,
				},
			},
			podTerminations: []podTerminationWithExpectations{
				{
					status: v1.PodStatus{
						Phase: v1.PodFailed,
					},
					wantActive:                     2,
					wantFailed:                     1,
					wantActiveIndexes:              sets.New(0, 1),
					wantFailedIndexes:              ptr.To(""),
					wantReplacementPodFailureCount: ptr.To(1),
					wantTerminating:                ptr.To[int32](0),
				},
			},
			wantJobConditionType: batchv1.JobComplete,
			wantJobFinishedIndexesTotalMetric: []metricLabelsWithValue{
				{
					Labels: []string{"succeeded", "perIndex"},
					Value:  2,
				},
			},
		},
		"job index fails due to exceeding backoff limit per index": {
			job: batchv1.Job{
				Spec: batchv1.JobSpec{
					Parallelism:          ptr.To[int32](2),
					Completions:          ptr.To[int32](2),
					CompletionMode:       completionModePtr(batchv1.IndexedCompletion),
					BackoffLimitPerIndex: ptr.To[int32](2),
					Template:             podTemplateSpec,
				},
			},
			podTerminations: []podTerminationWithExpectations{
				{
					status: v1.PodStatus{
						Phase: v1.PodFailed,
					},
					wantActive:                     2,
					wantFailed:                     1,
					wantActiveIndexes:              sets.New(0, 1),
					wantFailedIndexes:              ptr.To(""),
					wantReplacementPodFailureCount: ptr.To(1),
					wantTerminating:                ptr.To[int32](0),
				},
				{
					status: v1.PodStatus{
						Phase: v1.PodFailed,
					},
					wantActive:                     2,
					wantFailed:                     2,
					wantActiveIndexes:              sets.New(0, 1),
					wantFailedIndexes:              ptr.To(""),
					wantReplacementPodFailureCount: ptr.To(2),
					wantTerminating:                ptr.To[int32](0),
				},
				{
					status: v1.PodStatus{
						Phase: v1.PodFailed,
					},
					wantActive:        1,
					wantFailed:        3,
					wantActiveIndexes: sets.New(1),
					wantFailedIndexes: ptr.To("0"),
					wantTerminating:   ptr.To[int32](0),
				},
			},
			wantJobConditionType: batchv1.JobFailed,
			wantJobFinishedIndexesTotalMetric: []metricLabelsWithValue{
				{
					Labels: []string{"failed", "perIndex"},
					Value:  1,
				},
				{
					Labels: []string{"succeeded", "perIndex"},
					Value:  1,
				},
			},
		},
		"job index fails due to exceeding the global backoff limit first": {
			job: batchv1.Job{
				Spec: batchv1.JobSpec{
					Parallelism:          ptr.To[int32](3),
					Completions:          ptr.To[int32](3),
					CompletionMode:       completionModePtr(batchv1.IndexedCompletion),
					BackoffLimitPerIndex: ptr.To[int32](1),
					BackoffLimit:         ptr.To[int32](2),
					Template:             podTemplateSpec,
				},
			},
			podTerminations: []podTerminationWithExpectations{
				{
					index: 0,
					status: v1.PodStatus{
						Phase: v1.PodFailed,
					},
					wantActive:        3,
					wantFailed:        1,
					wantActiveIndexes: sets.New(0, 1, 2),
					wantFailedIndexes: ptr.To(""),
					wantTerminating:   ptr.To[int32](0),
				},
				{
					index: 1,
					status: v1.PodStatus{
						Phase: v1.PodFailed,
					},
					wantActive:        3,
					wantFailed:        2,
					wantActiveIndexes: sets.New(0, 1, 2),
					wantFailedIndexes: ptr.To(""),
					wantTerminating:   ptr.To[int32](0),
				},
				{
					index: 2,
					status: v1.PodStatus{
						Phase: v1.PodFailed,
					},
					wantFailed:        5,
					wantFailedIndexes: ptr.To(""),
					wantTerminating:   ptr.To[int32](0),
				},
			},
			wantJobConditionType: batchv1.JobFailed,
			wantJobFinishedIndexesTotalMetric: []metricLabelsWithValue{
				{
					Labels: []string{"succeeded", "perIndex"},
					Value:  0,
				},
				{
					Labels: []string{"failed", "perIndex"},
					Value:  0,
				},
			},
		},
		"job continues execution after a failed index, the job is marked Failed due to the failed index": {
			job: batchv1.Job{
				Spec: batchv1.JobSpec{
					Parallelism:          ptr.To[int32](2),
					Completions:          ptr.To[int32](2),
					CompletionMode:       completionModePtr(batchv1.IndexedCompletion),
					BackoffLimitPerIndex: ptr.To[int32](0),
					Template:             podTemplateSpec,
				},
			},
			podTerminations: []podTerminationWithExpectations{
				{
					index: 0,
					status: v1.PodStatus{
						Phase: v1.PodFailed,
					},
					wantActive:        1,
					wantFailed:        1,
					wantActiveIndexes: sets.New(1),
					wantFailedIndexes: ptr.To("0"),
					wantTerminating:   ptr.To[int32](0),
				},
				{
					index: 1,
					status: v1.PodStatus{
						Phase: v1.PodSucceeded,
					},
					wantFailed:           1,
					wantSucceeded:        1,
					wantFailedIndexes:    ptr.To("0"),
					wantCompletedIndexes: "1",
					wantTerminating:      ptr.To[int32](0),
				},
			},
			wantJobConditionType: batchv1.JobFailed,
			wantJobFinishedIndexesTotalMetric: []metricLabelsWithValue{
				{
					Labels: []string{"succeeded", "perIndex"},
					Value:  1,
				},
				{
					Labels: []string{"failed", "perIndex"},
					Value:  1,
				},
			},
		},
		"job execution terminated early due to exceeding max failed indexes": {
			job: batchv1.Job{
				Spec: batchv1.JobSpec{
					Parallelism:          ptr.To[int32](3),
					Completions:          ptr.To[int32](3),
					CompletionMode:       completionModePtr(batchv1.IndexedCompletion),
					BackoffLimitPerIndex: ptr.To[int32](0),
					MaxFailedIndexes:     ptr.To[int32](1),
					Template:             podTemplateSpec,
				},
			},
			podTerminations: []podTerminationWithExpectations{
				{
					index: 0,
					status: v1.PodStatus{
						Phase: v1.PodFailed,
					},
					wantActive:        2,
					wantFailed:        1,
					wantActiveIndexes: sets.New(1, 2),
					wantFailedIndexes: ptr.To("0"),
					wantTerminating:   ptr.To[int32](0),
				},
				{
					index: 1,
					status: v1.PodStatus{
						Phase: v1.PodFailed,
					},
					wantActive:        0,
					wantFailed:        3,
					wantFailedIndexes: ptr.To("0,1"),
					wantTerminating:   ptr.To[int32](0),
				},
			},
			wantJobConditionType: batchv1.JobFailed,
			wantJobFinishedIndexesTotalMetric: []metricLabelsWithValue{
				{
					Labels: []string{"failed", "perIndex"},
					Value:  2,
				},
			},
		},
		"pod failure matching pod failure policy rule with FailIndex action": {
			job: batchv1.Job{
				Spec: batchv1.JobSpec{
					Parallelism:          ptr.To[int32](2),
					Completions:          ptr.To[int32](2),
					CompletionMode:       completionModePtr(batchv1.IndexedCompletion),
					BackoffLimitPerIndex: ptr.To[int32](1),
					Template:             podTemplateSpec,
					PodFailurePolicy: &batchv1.PodFailurePolicy{
						Rules: []batchv1.PodFailurePolicyRule{
							{
								Action: batchv1.PodFailurePolicyActionFailIndex,
								OnExitCodes: &batchv1.PodFailurePolicyOnExitCodesRequirement{
									Operator: batchv1.PodFailurePolicyOnExitCodesOpIn,
									Values:   []int32{13},
								},
							},
							{
								Action: batchv1.PodFailurePolicyActionFailIndex,
								OnPodConditions: []batchv1.PodFailurePolicyOnPodConditionsPattern{
									{
										Type:   v1.DisruptionTarget,
										Status: v1.ConditionTrue,
									},
								},
							},
						},
					},
				},
			},
			podTerminations: []podTerminationWithExpectations{
				{
					index: 0,
					status: v1.PodStatus{
						Phase: v1.PodFailed,
						ContainerStatuses: []v1.ContainerStatus{
							{
								State: v1.ContainerState{
									Terminated: &v1.ContainerStateTerminated{
										ExitCode: 13,
									},
								},
							},
						},
					},
					wantActive:        1,
					wantFailed:        1,
					wantActiveIndexes: sets.New(1),
					wantFailedIndexes: ptr.To("0"),
					wantTerminating:   ptr.To[int32](0),
				},
				{
					index: 1,
					status: v1.PodStatus{
						Phase: v1.PodFailed,
						Conditions: []v1.PodCondition{
							{
								Type:   v1.DisruptionTarget,
								Status: v1.ConditionTrue,
							},
						},
					},
					wantFailed:        2,
					wantFailedIndexes: ptr.To("0,1"),
					wantTerminating:   ptr.To[int32](0),
				},
			},
			wantJobConditionType: batchv1.JobFailed,
			wantJobFinishedIndexesTotalMetric: []metricLabelsWithValue{
				{
					Labels: []string{"failed", "perIndex"},
					Value:  2,
				},
			},
		},
	}

	closeFn, restConfig, clientSet, ns := setup(t, "backoff-limit-per-index")
	t.Cleanup(closeFn)
	for name, test := range testCases {
		t.Run(name, func(t *testing.T) {
			resetMetrics()

			ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
			t.Cleanup(cancel)

			jobObj, err := createJobWithDefaults(ctx, clientSet, ns.Name, &test.job)
			if err != nil {
				t.Fatalf("Error %q while creating the job %q", err, jobObj.Name)
			}
			validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
				Active:      int(*test.job.Spec.Parallelism),
				Ready:       ptr.To[int32](0),
				Terminating: ptr.To[int32](0),
			})
			for _, podTermination := range test.podTerminations {
				pod, err := getActivePodForIndex(ctx, clientSet, jobObj, podTermination.index)
				if err != nil {
					t.Fatalf("listing Job Pods: %v", err)
				}
				pod.Status = podTermination.status
				if _, err = clientSet.CoreV1().Pods(pod.Namespace).UpdateStatus(ctx, pod, metav1.UpdateOptions{}); err != nil {
					t.Fatalf("Error updating the pod %q: %v", klog.KObj(pod), err)
				}
				validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
					Active:      podTermination.wantActive,
					Succeeded:   podTermination.wantSucceeded,
					Failed:      podTermination.wantFailed,
					Ready:       ptr.To[int32](0),
					Terminating: podTermination.wantTerminating,
				})
				validateIndexedJobPods(ctx, t, clientSet, jobObj, podTermination.wantActiveIndexes, podTermination.wantCompletedIndexes, podTermination.wantFailedIndexes)
				if podTermination.wantReplacementPodFailureCount != nil {
					replacement, err := getActivePodForIndex(ctx, clientSet, jobObj, podTermination.index)
					if err != nil {
						t.Fatalf("Failed to get active replacement pod for index: %v, error: %v", podTermination.index, err)
					}
					gotReplacementPodFailureCount, err := getIndexFailureCount(replacement)
					if err != nil {
						t.Fatalf("Failed read the index failure count annotation for pod: %v, error: %v", klog.KObj(replacement), err)
					}
					if *podTermination.wantReplacementPodFailureCount != gotReplacementPodFailureCount {
						t.Fatalf("Unexpected value of the index failure count annotation. Want: %v, got: %v", *podTermination.wantReplacementPodFailureCount, gotReplacementPodFailureCount)
					}
				}
			}

			remainingActive := test.podTerminations[len(test.podTerminations)-1].wantActive
			if remainingActive > 0 {
				if _, err := setJobPodsPhase(ctx, clientSet, jobObj, v1.PodSucceeded, remainingActive); err != nil {
					t.Fatalf("Failed setting phase %q on Job Pod: %v", v1.PodSucceeded, err)
				}
			}
			validateJobCondition(ctx, t, clientSet, jobObj, test.wantJobConditionType)
			for _, wantMetricValue := range test.wantJobFinishedIndexesTotalMetric {
				validateCounterMetric(ctx, t, metrics.JobFinishedIndexesTotal, wantMetricValue)
			}
			validateFinishedPodsNoFinalizer(ctx, t, clientSet, jobObj)
		})
	}
}

// TestManagedBy verifies the Job controller correctly makes a decision to
// reconcile or skip reconciliation of the Job depending on the Job's managedBy
// field.
func TestManagedBy(t *testing.T) {
	const blockDeletionFinalizerForTest string = "fake.example.com/blockDeletion"
	customControllerName := "example.com/custom-job-controller"
	podTemplateSpec := v1.PodTemplateSpec{
		Spec: v1.PodSpec{
			Containers: []v1.Container{
				{
					Name:  "main-container",
					Image: "foo",
				},
			},
		},
	}
	testCases := map[string]struct {
		job                                    batchv1.Job
		wantReconciledByBuiltInController      bool
		wantJobByExternalControllerTotalMetric metricLabelsWithValue
	}{
		"the Job controller reconciles jobs without the managedBy": {
			job: batchv1.Job{
				Spec: batchv1.JobSpec{
					Template: podTemplateSpec,
				},
			},
			wantReconciledByBuiltInController: true,
			wantJobByExternalControllerTotalMetric: metricLabelsWithValue{
				// There is no good label value choice to check here, since the
				// values wasn't specified. Let's go with checking for the reserved
				// value just so that all test cases verify the metric.
				Labels: []string{batchv1.JobControllerName},
				Value:  0,
			},
		},
		"the Job controller reconciles jobs with the well known value of the managedBy field": {
			job: batchv1.Job{
				Spec: batchv1.JobSpec{
					Template:  podTemplateSpec,
					ManagedBy: ptr.To(batchv1.JobControllerName),
				},
			},
			wantReconciledByBuiltInController: true,
			wantJobByExternalControllerTotalMetric: metricLabelsWithValue{
				Labels: []string{batchv1.JobControllerName},
				Value:  0,
			},
		},
		"the Job controller does not reconcile an unsuspended with the custom value of managedBy": {
			job: batchv1.Job{
				Spec: batchv1.JobSpec{
					Suspend:   ptr.To(false),
					Template:  podTemplateSpec,
					ManagedBy: ptr.To(customControllerName),
				},
			},
			wantReconciledByBuiltInController: false,
			wantJobByExternalControllerTotalMetric: metricLabelsWithValue{
				Labels: []string{customControllerName},
				Value:  1,
			},
		},
		"the Job controller does not reconcile a suspended with the custom value of managedBy": {
			job: batchv1.Job{
				Spec: batchv1.JobSpec{
					Suspend:   ptr.To(true),
					Template:  podTemplateSpec,
					ManagedBy: ptr.To(customControllerName),
				},
			},
			wantReconciledByBuiltInController: false,
			wantJobByExternalControllerTotalMetric: metricLabelsWithValue{
				Labels: []string{customControllerName},
				Value:  1,
			},
		},
	}

	closeFn, restConfig, clientSet, ns := setup(t, "managed-by")
	t.Cleanup(closeFn)
	for name, test := range testCases {
		t.Run(name, func(t *testing.T) {
			ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
			t.Cleanup(cancel)

			// reset metrics after starting controller to ensure clean state
			// as done in other tests as well
			resetMetrics()

			jobObj, err := createJobWithDefaults(ctx, clientSet, ns.Name, &test.job)
			if err != nil {
				t.Fatalf("Error %v while creating the job %q", err, klog.KObj(jobObj))
			}

			t.Cleanup(func() {
				// Wait for cleanup to finish to prevent this job from affecting metrics
				if err := cleanUp(ctx, clientSet, jobObj, []string{blockDeletionFinalizerForTest, batchv1.JobTrackingFinalizer}); err != nil {
					t.Fatalf("Failed cleanup: %v", err)
				}
			})

			if test.wantReconciledByBuiltInController {
				validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
					Active:      int(*jobObj.Spec.Parallelism),
					Ready:       ptr.To[int32](0),
					Terminating: ptr.To[int32](0),
				})
				validateCounterMetric(ctx, t, metrics.JobByExternalControllerTotal, test.wantJobByExternalControllerTotalMetric)
			} else {
				validateCounterMetric(ctx, t, metrics.JobByExternalControllerTotal, test.wantJobByExternalControllerTotalMetric)

				time.Sleep(sleepDurationForControllerLatency)
				jobObj, err = clientSet.BatchV1().Jobs(jobObj.Namespace).Get(ctx, jobObj.Name, metav1.GetOptions{})
				if err != nil {
					t.Fatalf("Error %v when getting the latest job %v", err, klog.KObj(jobObj))
				}
				if diff := cmp.Diff(batchv1.JobStatus{}, jobObj.Status); diff != "" {
					t.Fatalf("Unexpected status (-want/+got): %s", diff)
				}
			}
		})
	}
}

// TestImmediateJobRecreation verifies that the replacement Job creates the Pods
// quickly after re-creation, see https://github.com/kubernetes/kubernetes/issues/132042.
func TestImmediateJobRecreation(t *testing.T) {
	// set the backoff delay very high to make sure the test does not pass waiting long on asserts
	t.Cleanup(setDurationDuringTest(&jobcontroller.DefaultJobPodFailureBackOff, 2*wait.ForeverTestTimeout))
	closeFn, restConfig, clientSet, ns := setup(t, "recreate-job-immediately")
	t.Cleanup(closeFn)
	ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
	t.Cleanup(cancel)

	baseJob := batchv1.Job{
		ObjectMeta: metav1.ObjectMeta{
			Namespace: ns.Name,
		},
		Spec: batchv1.JobSpec{
			Completions: ptr.To[int32](1),
			Parallelism: ptr.To[int32](1),
			Template: v1.PodTemplateSpec{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name:  "main-container",
							Image: "foo",
						},
					},
				},
			},
		},
	}
	jobSpec := func(idx int) batchv1.Job {
		spec := baseJob.DeepCopy()
		spec.Name = fmt.Sprintf("test-job-%d", idx)
		return *spec
	}

	var jobObjs []*batchv1.Job
	// We create multiple Jobs to make the repro more likely. In particular, we need
	// more Jobs than the number of Job controller workers to make it very unlikely
	// that syncJob executes (and cleans the in-memory state) before the corresponding
	// replacement Jobs are created.
	for i := range 3 {
		jobObj, err := createJobWithDefaults(ctx, clientSet, ns.Name, ptr.To(jobSpec(i)))
		if err != nil {
			t.Fatalf("Error %v when creating the job %q", err, klog.KObj(jobObj))
		}
		jobObjs = append(jobObjs, jobObj)
	}

	for _, jobObj := range jobObjs {
		validateJobsPodsStatusOnly(ctx, t, clientSet, jobObj, "", podsByStatus{
			Active:      1,
			Ready:       ptr.To[int32](0),
			Terminating: ptr.To[int32](0),
		})

		if _, err := setJobPodsPhase(ctx, clientSet, jobObj, v1.PodFailed, 1); err != nil {
			t.Fatalf("Error %v when setting phase %s on the pod of job %v", err, v1.PodFailed, klog.KObj(jobObj))
		}

		// Await to account for the failed Pod
		validateJobsPodsStatusOnly(ctx, t, clientSet, jobObj, "", podsByStatus{
			Failed:      1,
			Ready:       ptr.To[int32](0),
			Terminating: ptr.To[int32](0),
		})
	}

	for i := 0; i < len(jobObjs); i++ {
		jobObj := jobObjs[i]
		jobClient := clientSet.BatchV1().Jobs(jobObj.Namespace)
		if err := jobClient.Delete(ctx, jobObj.Name, metav1.DeleteOptions{
			// Use propagationPolicy=background so that we don't need to wait for the job object to be gone.
			PropagationPolicy: ptr.To(metav1.DeletePropagationBackground),
		}); err != nil {
			t.Fatalf("Error %v when deleting the job %v", err, klog.KObj(jobObj))
		}

		// re-create the job immediately
		jobObj, err := createJobWithDefaults(ctx, clientSet, ns.Name, ptr.To(jobSpec(i)))
		if err != nil {
			t.Fatalf("Error %q while creating the job %q", err, klog.KObj(jobObj))
		}
		jobObjs[i] = jobObj
	}

	// total timeout (3*5s) is less than 2*ForeverTestTimeout.
	for _, jobObj := range jobObjs {
		// wait maks 5s for the Active=1. This assert verifies that the backoff
		// delay is not applied to the replacement instance of the Job.
		validateJobsPodsStatusOnlyWithTimeout(ctx, t, clientSet, jobObj, "", podsByStatus{
			Active:      1,
			Ready:       ptr.To[int32](0),
			Terminating: ptr.To[int32](0),
		}, 5*time.Second)
	}
}

// TestJobRecreationClearsPodExpectations verifies that a replacement Job is
// reconciled after the old Job leaves a pending Pod creation expectation. The
// test blocks the old Pod POST, replaces the Job, waits for the informer to
// observe the replacement UID, releases the POST, and verifies reconciliation.
func TestJobRecreationClearsPodExpectations(t *testing.T) {
	baseJob := batchv1.Job{
		ObjectMeta: metav1.ObjectMeta{Name: "test-job"},
		Spec: batchv1.JobSpec{
			Completions: ptr.To[int32](1),
			Parallelism: ptr.To[int32](1),
		},
	}
	suspendedJob := baseJob.DeepCopy()
	suspendedJob.Spec.Suspend = new(true)
	unsuspendedJob := baseJob.DeepCopy()
	unsuspendedJob.Spec.Suspend = new(false)
	tests := map[string]struct {
		baseJob            batchv1.Job
		replacementJob     batchv1.Job
		wantConditionTypes []batchv1.JobConditionType
		wantPodsStatus     podsByStatus
	}{
		"suspended replacement": {
			baseJob:            *baseJob.DeepCopy(),
			replacementJob:     *suspendedJob,
			wantConditionTypes: []batchv1.JobConditionType{batchv1.JobSuspended},
			wantPodsStatus: podsByStatus{
				Ready:       ptr.To[int32](0),
				Terminating: ptr.To[int32](0),
			},
		},
		"unsuspended replacement": {
			baseJob:        *baseJob.DeepCopy(),
			replacementJob: *unsuspendedJob,
			wantPodsStatus: podsByStatus{
				Active:      1,
				Ready:       ptr.To[int32](0),
				Terminating: ptr.To[int32](0),
			},
		},
	}
	for name, tc := range tests {
		t.Run(name, func(t *testing.T) {
			testJobRecreationClearsPodExpectations(t, tc.baseJob, tc.replacementJob, tc.wantConditionTypes, tc.wantPodsStatus)
		})
	}
}

func testJobRecreationClearsPodExpectations(t *testing.T, baseJob, replacementJob batchv1.Job, wantConditionTypes []batchv1.JobConditionType, wantPodsStatus podsByStatus) {
	closeFn, restConfig, clientSet, ns := setup(t, "recreate-job-expectations")
	t.Cleanup(closeFn)

	// Phase 1: Block the old Job's Pod POST after its expectation is recorded.
	podCreateStarted := make(chan struct{})
	allowPodCreate := make(chan struct{})
	var blockOnce sync.Once
	restConfig.WrapTransport = func(rt http.RoundTripper) http.RoundTripper {
		return roundTripperFunc(func(req *http.Request) (*http.Response, error) {
			if req.Method == http.MethodPost && strings.HasSuffix(req.URL.Path, "/pods") {
				blockOnce.Do(func() {
					close(podCreateStarted)
					<-allowPodCreate
				})
			}
			return rt.RoundTrip(req)
		})
	}
	t.Cleanup(func() {
		select {
		case <-allowPodCreate:
		default:
			close(allowPodCreate)
		}
	})

	informerSet := informers.NewSharedInformerFactoryWithOptions(clientset.NewForConfigOrDie(restclient.AddUserAgent(restConfig, "job-informers")), 0)
	jc, ctx, cancel := createJobControllerWithSharedInformers(t, restConfig, informerSet)
	t.Cleanup(cancel)
	informerSet.Start(ctx.Done())
	go jc.Run(ctx, 1)
	informerSet.WaitForCacheSync(ctx.Done())

	baseJob.Namespace = ns.Name
	oldJob, err := createJobWithDefaults(ctx, clientSet, ns.Name, &baseJob)
	if err != nil {
		t.Fatalf("Failed to create Job: %v", err)
	}

	select {
	case <-podCreateStarted:
	case <-time.After(wait.ForeverTestTimeout):
		t.Fatal("Timed out waiting for the old Job's Pod creation to start")
	}

	// Phase 2: Replace the Job and wait for the informer to observe its new UID.
	jobClient := clientSet.BatchV1().Jobs(ns.Name)
	if err := jobClient.Delete(ctx, oldJob.Name, metav1.DeleteOptions{PropagationPolicy: ptr.To(metav1.DeletePropagationBackground)}); err != nil {
		t.Fatalf("Failed to delete old Job: %v", err)
	}
	replacementJob.Namespace = ns.Name
	newJob, err := createJobWithDefaults(ctx, clientSet, ns.Name, &replacementJob)
	if err != nil {
		t.Fatalf("Failed to create replacement Job: %v", err)
	}

	err = wait.PollUntilContextTimeout(ctx, 10*time.Millisecond, wait.ForeverTestTimeout, true, func(ctx context.Context) (bool, error) {
		cachedJob, err := informerSet.Batch().V1().Jobs().Lister().Jobs(ns.Name).Get(newJob.Name)
		return err == nil && cachedJob.UID == newJob.UID, nil
	})
	if err != nil {
		t.Fatalf("Timed out waiting for the informer to observe the replacement Job: %v", err)
	}
	close(allowPodCreate)

	// Phase 3: Verify the replacement is reconciled after the old POST completes.
	for _, conditionType := range wantConditionTypes {
		validateJobCondition(ctx, t, clientSet, newJob, conditionType)
	}
	validateJobsPodsStatusOnlyWithTimeout(ctx, t, clientSet, newJob, "after recreation", wantPodsStatus, 5*time.Second)
}

type roundTripperFunc func(*http.Request) (*http.Response, error)

func (f roundTripperFunc) RoundTrip(req *http.Request) (*http.Response, error) {
	return f(req)
}

// TestManagedBy_RecreatedJob verifies that the Job controller skips
// reconciliation of a job with managedBy field, when this is a recreated job,
// and there is still a pending sync queued for the previous job.
// In this scenario we first create a job without managedBy field, and we mark
// its pod as succeeded. This queues the Job object sync with 1s delay. Then,
// without waiting for the Job status update we delete and recreate the job under
// the same name, but with managedBy field. The queued update starts to execute
// on the new job, but is skipped.
func TestManagedBy_RecreatedJob(t *testing.T) {
	customControllerName := "example.com/custom-job-controller"
	closeFn, restConfig, clientSet, ns := setup(t, "managed-by-recreate-job")
	t.Cleanup(closeFn)
	ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
	t.Cleanup(cancel)
	resetMetrics()

	baseJob := batchv1.Job{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "custom-job-test",
			Namespace: ns.Name,
		},
		Spec: batchv1.JobSpec{
			Completions: ptr.To[int32](1),
			Parallelism: ptr.To[int32](1),
			Template: v1.PodTemplateSpec{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name:  "main-container",
							Image: "foo",
						},
					},
				},
			},
		},
	}
	jobObj, err := createJobWithDefaults(ctx, clientSet, ns.Name, &baseJob)
	if err != nil {
		t.Fatalf("Error %v when creating the job %q", err, klog.KObj(jobObj))
	}
	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
		Active:      1,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	})

	// Marking the pod as complete queues the job reconciliation
	if _, err := setJobPodsPhase(ctx, clientSet, jobObj, v1.PodSucceeded, 1); err != nil {
		t.Fatalf("Error %v when setting phase %s on the pod of job %v", err, v1.PodSucceeded, klog.KObj(jobObj))
	}

	jobClient := clientSet.BatchV1().Jobs(jobObj.Namespace)
	if err = jobClient.Delete(ctx, jobObj.Name, metav1.DeleteOptions{
		// Use propagationPolicy=background so that we don't need to wait for the job object to be gone.
		PropagationPolicy: ptr.To(metav1.DeletePropagationBackground),
	}); err != nil {
		t.Fatalf("Error %v when deleting the job %v", err, klog.KObj(jobObj))
	}

	jobWithManagedBy := baseJob.DeepCopy()
	jobWithManagedBy.Spec.ManagedBy = ptr.To(customControllerName)
	jobObj, err = createJobWithDefaults(ctx, clientSet, ns.Name, jobWithManagedBy)
	if err != nil {
		t.Fatalf("Error %q while creating the job %q", err, klog.KObj(jobObj))
	}

	validateCounterMetric(ctx, t, metrics.JobByExternalControllerTotal, metricLabelsWithValue{
		Labels: []string{customControllerName},
		Value:  1,
	})

	time.Sleep(sleepDurationForControllerLatency)
	jobObj, err = jobClient.Get(ctx, jobObj.Name, metav1.GetOptions{})
	if err != nil {
		t.Fatalf("Error %v when getting the latest job %v", err, klog.KObj(jobObj))
	}
	if diff := cmp.Diff(batchv1.JobStatus{}, jobObj.Status); diff != "" {
		t.Fatalf("Unexpected status (-want/+got): %s", diff)
	}
}

// TestManagedBy_UsingReservedJobFinalizers documents the behavior of the Job
// controller when there is a job with custom value of the managedBy field, creating
// pods with the batch.kubernetes.io/job-tracking finalizer. The built-in controller
// should not remove the finalizer. Note that, the use of the finalizer in jobs
// managed by external controllers is discouraged, but may potentially happen
// when one forks the controller and does not rename the finalizer.
func TestManagedBy_UsingReservedJobFinalizers(t *testing.T) {
	customControllerName := "example.com/custom-job-controller"
	closeFn, restConfig, clientSet, ns := setup(t, "managed-by-reserved-finalizers")
	t.Cleanup(closeFn)
	ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
	t.Cleanup(cancel)
	resetMetrics()

	jobSpec := batchv1.Job{
		TypeMeta: metav1.TypeMeta{
			APIVersion: "batch/v1",
			Kind:       "Job",
		},
		ObjectMeta: metav1.ObjectMeta{
			Name:      "custom-job-test",
			Namespace: ns.Name,
		},
		Spec: batchv1.JobSpec{
			Completions: ptr.To[int32](1),
			Parallelism: ptr.To[int32](1),
			Template: v1.PodTemplateSpec{
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{
							Name:  "main-container",
							Image: "foo",
						},
					},
				},
			},
			ManagedBy: ptr.To(customControllerName),
		},
	}
	// Create a job with custom managedBy
	jobObj, err := createJobWithDefaults(ctx, clientSet, ns.Name, &jobSpec)
	if err != nil {
		t.Fatalf("Error %v when creating the job %q", err, klog.KObj(jobObj))
	}

	podControl := controller.RealPodControl{
		KubeClient: clientSet,
		Recorder:   &record.FakeRecorder{},
	}

	// Create the pod manually simulating the behavior of the external controller
	// indicated by the managedBy field. We create the pod with the built-in
	// finalizer.
	podTemplate := jobObj.Spec.Template.DeepCopy()
	podTemplate.Finalizers = append(podTemplate.Finalizers, batchv1.JobTrackingFinalizer)
	err = podControl.CreatePodsWithGenerateName(ctx, jobObj.Namespace, podTemplate, jobObj, metav1.NewControllerRef(jobObj, batchv1.SchemeGroupVersion.WithKind("Job")), "pod1")
	if err != nil {
		t.Fatalf("Error %v when creating a pod for job %q", err, klog.KObj(jobObj))
	}

	// Getting the list of pods for the Jobs to obtain the reference to the created pod.
	jobPods, err := getJobPods(ctx, t, clientSet, jobObj, func(ps v1.PodStatus) bool { return true })
	if err != nil {
		t.Fatalf("Error %v getting the list of pods for job %q", err, klog.KObj(jobObj))
	}
	if len(jobPods) != 1 {
		t.Fatalf("Unexpected number (%d) of pods for job: %v", len(jobPods), klog.KObj(jobObj))
	}

	// Marking the pod as finished (succeeded), before marking the parent job as complete.
	podObj := jobPods[0]
	podObj.Status.Phase = v1.PodSucceeded
	podObj, err = clientSet.CoreV1().Pods(ns.Name).UpdateStatus(ctx, podObj, metav1.UpdateOptions{})
	if err != nil {
		t.Fatalf("Error %v when marking the %q pod as succeeded", err, klog.KObj(podObj))
	}

	// Trigger termination for the Job so that the built-in controller receives the
	// UpdateJob event in reaction to each it would remove the pod's finalizer,
	// if not for the custom managedBy field.
	jobObj.Status.Conditions = append(jobObj.Status.Conditions, batchv1.JobCondition{
		Type:   batchv1.JobSuccessCriteriaMet,
		Status: v1.ConditionTrue,
	})
	jobObj.Status.StartTime = ptr.To(metav1.Now())
	if jobObj, err = clientSet.BatchV1().Jobs(jobObj.Namespace).UpdateStatus(ctx, jobObj, metav1.UpdateOptions{}); err != nil {
		t.Fatalf("Error %v when updating the job as finished %v", err, klog.KObj(jobObj))
	}

	podObj, err = clientSet.CoreV1().Pods(ns.Name).Get(ctx, podObj.Name, metav1.GetOptions{})
	if err != nil {
		t.Fatalf("Error %v when getting the latest version of the pod %v", err, klog.KObj(podObj))
	}

	// Update the pod so that the built-in controller receives the UpdatePod event
	// in reaction to each it would remove the pod's finalizer, if not for the
	// custom value of the managedBy field on the job.
	podObj.Status.Conditions = append(podObj.Status.Conditions, v1.PodCondition{
		Type:   v1.PodConditionType("CustomCondition"),
		Status: v1.ConditionTrue,
	})
	podObj, err = clientSet.CoreV1().Pods(ns.Name).UpdateStatus(ctx, podObj, metav1.UpdateOptions{})
	if err != nil {
		t.Fatalf("Error %v when adding a condition to the pod status %v", err, klog.KObj(podObj))
	}

	time.Sleep(sleepDurationForControllerLatency)
	podObj, err = clientSet.CoreV1().Pods(ns.Name).Get(ctx, podObj.Name, metav1.GetOptions{})
	if err != nil {
		t.Fatalf("Error %v when getting the latest version of the pod %v", err, klog.KObj(podObj))
	}

	if diff := cmp.Diff([]string{batchv1.JobTrackingFinalizer}, podObj.Finalizers); diff != "" {
		t.Fatalf("Unexpected change in the set of finalizers for pod %q, because the owner job %q has custom managedBy, diff=%s", klog.KObj(podObj), klog.KObj(jobObj), diff)
	}
}

func getIndexFailureCount(p *v1.Pod) (int, error) {
	if p.Annotations == nil {
		return 0, errors.New("no annotations found")
	}
	v, ok := p.Annotations[batchv1.JobIndexFailureCountAnnotation]
	if !ok {
		return 0, fmt.Errorf("annotation %s not found", batchv1.JobIndexFailureCountAnnotation)
	}
	return strconv.Atoi(v)
}

func completionModePtr(cm batchv1.CompletionMode) *batchv1.CompletionMode {
	return &cm
}

// TestNonParallelJob tests that a Job that only executes one Pod. The test
// recreates the Job controller at some points to make sure a new controller
// is able to pickup.
func TestNonParallelJob(t *testing.T) {
	t.Cleanup(setDurationDuringTest(&jobcontroller.DefaultJobPodFailureBackOff, fastPodFailureBackoff))
	closeFn, restConfig, clientSet, ns := setup(t, "simple")
	t.Cleanup(closeFn)
	ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
	t.Cleanup(func() {
		cancel()
	})
	resetMetrics()

	jobObj, err := createJobWithDefaults(ctx, clientSet, ns.Name, &batchv1.Job{})
	if err != nil {
		t.Fatalf("Failed to create Job: %v", err)
	}
	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
		Active:      1,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	})

	// Restarting controller.
	cancel()
	ctx, cancel = startJobControllerAndWaitForCaches(t, restConfig)

	// Failed Pod is replaced.
	if _, err := setJobPodsPhase(ctx, clientSet, jobObj, v1.PodFailed, 1); err != nil {
		t.Fatalf("Failed setting phase %s on Job Pod: %v", v1.PodFailed, err)
	}
	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
		Active:      1,
		Failed:      1,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	})
	validateCounterMetric(ctx, t, metrics.JobPodsFinished, metricLabelsWithValue{
		Labels: []string{"NonIndexed", "failed"},
		Value:  1,
	})

	// Restarting controller.
	cancel()
	ctx, cancel = startJobControllerAndWaitForCaches(t, restConfig)

	// No more Pods are created after the Pod succeeds.
	if _, err := setJobPodsPhase(ctx, clientSet, jobObj, v1.PodSucceeded, 1); err != nil {
		t.Fatalf("Failed setting phase %s on Job Pod: %v", v1.PodSucceeded, err)
	}
	validateJobComplete(ctx, t, clientSet, jobObj)
	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
		Failed:      1,
		Succeeded:   1,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	})
	validateFinishedPodsNoFinalizer(ctx, t, clientSet, jobObj)
	validateCounterMetric(ctx, t, metrics.JobFinishedNum, metricLabelsWithValue{
		Labels: []string{"NonIndexed", "succeeded", "CompletionsReached"},
		Value:  1,
	})
	validateCounterMetric(ctx, t, metrics.JobPodsFinished, metricLabelsWithValue{
		Labels: []string{"NonIndexed", "succeeded"},
		Value:  1,
	})
}

func TestParallelJob(t *testing.T) {
	t.Cleanup(setDurationDuringTest(&jobcontroller.DefaultJobPodFailureBackOff, fastPodFailureBackoff))
	closeFn, restConfig, clientSet, ns := setup(t, "parallel")
	t.Cleanup(closeFn)
	ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
	t.Cleanup(cancel)
	resetMetrics()

	jobObj, err := createJobWithDefaults(ctx, clientSet, ns.Name, &batchv1.Job{
		Spec: batchv1.JobSpec{
			Parallelism: ptr.To[int32](5),
		},
	})
	if err != nil {
		t.Fatalf("Failed to create Job: %v", err)
	}
	want := podsByStatus{
		Active:      5,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	}
	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", want)

	// Tracks ready pods, if enabled.
	if _, err := setJobPodsReady(ctx, clientSet, jobObj, 2); err != nil {
		t.Fatalf("Failed Marking Pods as ready: %v", err)
	}
	want.Ready = ptr.To[int32](2)
	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", want)

	// Failed Pods are replaced.
	if _, err := setJobPodsPhase(ctx, clientSet, jobObj, v1.PodFailed, 2); err != nil {
		t.Fatalf("Failed setting phase %s on Job Pods: %v", v1.PodFailed, err)
	}
	want = podsByStatus{
		Active:      5,
		Failed:      2,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	}
	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", want)
	// Once one Pod succeeds, no more Pods are created, even if some fail.
	if _, err := setJobPodsPhase(ctx, clientSet, jobObj, v1.PodSucceeded, 1); err != nil {
		t.Fatalf("Failed setting phase %s on Job Pod: %v", v1.PodSucceeded, err)
	}
	want = podsByStatus{
		Failed:      2,
		Succeeded:   1,
		Active:      4,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	}
	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", want)
	if _, err := setJobPodsPhase(ctx, clientSet, jobObj, v1.PodFailed, 2); err != nil {
		t.Fatalf("Failed setting phase %s on Job Pods: %v", v1.PodFailed, err)
	}
	want = podsByStatus{
		Failed:      4,
		Succeeded:   1,
		Active:      2,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	}
	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", want)
	// No more Pods are created after remaining Pods succeed.
	if _, err := setJobPodsPhase(ctx, clientSet, jobObj, v1.PodSucceeded, 2); err != nil {
		t.Fatalf("Failed setting phase %s on Job Pods: %v", v1.PodSucceeded, err)
	}
	validateJobComplete(ctx, t, clientSet, jobObj)
	want = podsByStatus{
		Failed:      4,
		Succeeded:   3,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	}
	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", want)
	validateFinishedPodsNoFinalizer(ctx, t, clientSet, jobObj)
	validateTerminatedPodsTrackingFinalizerMetric(ctx, t, 7)
	validateCounterMetric(ctx, t, metrics.JobFinishedNum, metricLabelsWithValue{
		Labels: []string{"NonIndexed", "succeeded", "CompletionsReached"},
		Value:  1,
	})
	validateCounterMetric(ctx, t, metrics.JobPodsFinished, metricLabelsWithValue{
		Labels: []string{"NonIndexed", "succeeded"},
		Value:  3,
	})
	validateCounterMetric(ctx, t, metrics.JobPodsFinished, metricLabelsWithValue{
		Labels: []string{"NonIndexed", "failed"},
		Value:  4,
	})
}

func TestParallelJobChangingParallelism(t *testing.T) {
	closeFn, restConfig, clientSet, ns := setup(t, "parallel")
	t.Cleanup(closeFn)
	ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
	t.Cleanup(cancel)

	jobObj, err := createJobWithDefaults(ctx, clientSet, ns.Name, &batchv1.Job{
		Spec: batchv1.JobSpec{
			BackoffLimit: ptr.To[int32](2),
			Parallelism:  ptr.To[int32](5),
		},
	})
	if err != nil {
		t.Fatalf("Failed to create Job: %v", err)
	}
	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
		Active:      5,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	})

	// Reduce parallelism by a number greater than backoffLimit.
	patch := []byte(`{"spec":{"parallelism":2}}`)
	jobObj, err = clientSet.BatchV1().Jobs(ns.Name).Patch(ctx, jobObj.Name, types.StrategicMergePatchType, patch, metav1.PatchOptions{})
	if err != nil {
		t.Fatalf("Updating Job: %v", err)
	}
	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
		Active:      2,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	})

	// Increase parallelism again.
	patch = []byte(`{"spec":{"parallelism":4}}`)
	jobObj, err = clientSet.BatchV1().Jobs(ns.Name).Patch(ctx, jobObj.Name, types.StrategicMergePatchType, patch, metav1.PatchOptions{})
	if err != nil {
		t.Fatalf("Updating Job: %v", err)
	}
	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
		Active:      4,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	})

	// Succeed Job
	if _, err := setJobPodsPhase(ctx, clientSet, jobObj, v1.PodSucceeded, 4); err != nil {
		t.Fatalf("Failed setting phase %s on Job Pods: %v", v1.PodSucceeded, err)
	}
	validateJobComplete(ctx, t, clientSet, jobObj)
	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
		Succeeded:   4,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	})
	validateFinishedPodsNoFinalizer(ctx, t, clientSet, jobObj)
}

func TestParallelJobWithCompletions(t *testing.T) {
	// Lower limits for a job sync so that we can test partial updates with a low
	// number of pods.
	t.Cleanup(setDuringTest(&jobcontroller.MaxUncountedPods, 10))
	t.Cleanup(setDuringTest(&jobcontroller.MaxPodCreateDeletePerSync, 10))
	t.Cleanup(setDurationDuringTest(&jobcontroller.DefaultJobPodFailureBackOff, fastPodFailureBackoff))
	closeFn, restConfig, clientSet, ns := setup(t, "completions")
	t.Cleanup(closeFn)
	ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
	t.Cleanup(cancel)
	resetMetrics()

	jobObj, err := createJobWithDefaults(ctx, clientSet, ns.Name, &batchv1.Job{
		Spec: batchv1.JobSpec{
			Parallelism: ptr.To[int32](54),
			Completions: ptr.To[int32](56),
		},
	})
	if err != nil {
		t.Fatalf("Failed to create Job: %v", err)
	}
	want := podsByStatus{
		Active:      54,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	}
	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", want)
	// Tracks ready pods, if enabled.
	if _, err := setJobPodsReady(ctx, clientSet, jobObj, 52); err != nil {
		t.Fatalf("Failed Marking Pods as ready: %v", err)
	}
	want.Ready = ptr.To[int32](52)
	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", want)

	// Failed Pods are replaced.
	if _, err := setJobPodsPhase(ctx, clientSet, jobObj, v1.PodFailed, 2); err != nil {
		t.Fatalf("Failed setting phase %s on Job Pods: %v", v1.PodFailed, err)
	}
	want = podsByStatus{
		Active:      54,
		Failed:      2,
		Ready:       ptr.To[int32](50),
		Terminating: ptr.To[int32](0),
	}
	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", want)
	// Pods are created until the number of succeeded Pods equals completions.
	if _, err := setJobPodsPhase(ctx, clientSet, jobObj, v1.PodSucceeded, 53); err != nil {
		t.Fatalf("Failed setting phase %s on Job Pod: %v", v1.PodSucceeded, err)
	}
	want = podsByStatus{
		Failed:      2,
		Succeeded:   53,
		Active:      3,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	}
	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", want)
	// No more Pods are created after the Job completes.
	if _, err := setJobPodsPhase(ctx, clientSet, jobObj, v1.PodSucceeded, 3); err != nil {
		t.Fatalf("Failed setting phase %s on Job Pods: %v", v1.PodSucceeded, err)
	}
	validateJobComplete(ctx, t, clientSet, jobObj)
	want = podsByStatus{
		Failed:      2,
		Succeeded:   56,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	}
	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", want)
	validateFinishedPodsNoFinalizer(ctx, t, clientSet, jobObj)
	validateCounterMetric(ctx, t, metrics.JobFinishedNum, metricLabelsWithValue{
		Labels: []string{"NonIndexed", "succeeded", "CompletionsReached"},
		Value:  1,
	})
	validateCounterMetric(ctx, t, metrics.JobPodsFinished, metricLabelsWithValue{
		Labels: []string{"NonIndexed", "succeeded"},
		Value:  56,
	})
	validateCounterMetric(ctx, t, metrics.JobPodsFinished, metricLabelsWithValue{
		Labels: []string{"NonIndexed", "failed"},
		Value:  2,
	})
}

func TestIndexedJob(t *testing.T) {
	t.Cleanup(setDurationDuringTest(&jobcontroller.DefaultJobPodFailureBackOff, fastPodFailureBackoff))
	closeFn, restConfig, clientSet, ns := setup(t, "indexed")
	t.Cleanup(closeFn)
	ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
	t.Cleanup(cancel)
	resetMetrics()

	mode := batchv1.IndexedCompletion
	jobObj, err := createJobWithDefaults(ctx, clientSet, ns.Name, &batchv1.Job{
		Spec: batchv1.JobSpec{
			Parallelism:    ptr.To[int32](3),
			Completions:    ptr.To[int32](4),
			CompletionMode: &mode,
		},
	})
	if err != nil {
		t.Fatalf("Failed to create Job: %v", err)
	}
	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
		Active:      3,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	})
	validateIndexedJobPods(ctx, t, clientSet, jobObj, sets.New(0, 1, 2), "", nil)
	validateCounterMetric(ctx, t, metrics.JobFinishedIndexesTotal, metricLabelsWithValue{
		Labels: []string{"succeeded", "global"},
		Value:  0,
	})

	// One Pod succeeds.
	if err := setJobPhaseForIndex(ctx, clientSet, jobObj, v1.PodSucceeded, 1); err != nil {
		t.Fatal("Failed trying to succeed pod with index 1")
	}
	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
		Active:      3,
		Succeeded:   1,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	})
	validateIndexedJobPods(ctx, t, clientSet, jobObj, sets.New(0, 2, 3), "1", nil)
	validateCounterMetric(ctx, t, metrics.JobFinishedIndexesTotal, metricLabelsWithValue{
		Labels: []string{"succeeded", "global"},
		Value:  1,
	})

	// One Pod fails, which should be recreated.
	if err := setJobPhaseForIndex(ctx, clientSet, jobObj, v1.PodFailed, 2); err != nil {
		t.Fatal("Failed trying to succeed pod with index 2")
	}
	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
		Active:      3,
		Failed:      1,
		Succeeded:   1,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	})
	validateIndexedJobPods(ctx, t, clientSet, jobObj, sets.New(0, 2, 3), "1", nil)
	validateCounterMetric(ctx, t, metrics.JobFinishedIndexesTotal, metricLabelsWithValue{
		Labels: []string{"succeeded", "global"},
		Value:  1,
	})

	// Remaining Pods succeed.
	if _, err := setJobPodsPhase(ctx, clientSet, jobObj, v1.PodSucceeded, 3); err != nil {
		t.Fatal("Failed trying to succeed remaining pods")
	}
	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
		Active:      0,
		Failed:      1,
		Succeeded:   4,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	})
	validateIndexedJobPods(ctx, t, clientSet, jobObj, nil, "0-3", nil)
	validateJobComplete(ctx, t, clientSet, jobObj)
	validateFinishedPodsNoFinalizer(ctx, t, clientSet, jobObj)
	validateTerminatedPodsTrackingFinalizerMetric(ctx, t, 5)
	validateCounterMetric(ctx, t, metrics.JobFinishedIndexesTotal, metricLabelsWithValue{
		Labels: []string{"succeeded", "global"},
		Value:  4,
	})
	validateCounterMetric(ctx, t, metrics.JobFinishedNum, metricLabelsWithValue{
		Labels: []string{"Indexed", "succeeded", "CompletionsReached"},
		Value:  1,
	})
	validateCounterMetric(ctx, t, metrics.JobPodsFinished, metricLabelsWithValue{
		Labels: []string{"Indexed", "succeeded"},
		Value:  4,
	})
	validateCounterMetric(ctx, t, metrics.JobPodsFinished, metricLabelsWithValue{
		Labels: []string{"Indexed", "failed"},
		Value:  1,
	})
}

func TestJobPodReplacementPolicy(t *testing.T) {
	const blockDeletionFinalizerForTest string = "fake.example.com/blockDeletion"
	t.Cleanup(setDurationDuringTest(&jobcontroller.DefaultJobPodFailureBackOff, fastPodFailureBackoff))
	indexedCompletion := batchv1.IndexedCompletion
	nonIndexedCompletion := batchv1.NonIndexedCompletion
	var podReplacementPolicy = func(obj batchv1.PodReplacementPolicy) *batchv1.PodReplacementPolicy {
		return &obj
	}
	type jobStatus struct {
		active      int
		failed      int
		terminating *int32
	}
	type jobPodsCreationMetrics struct {
		new                         int
		recreateTerminatingOrFailed int
		recreateFailed              int
	}
	cases := map[string]struct {
		jobSpec                 *batchv1.JobSpec
		wantStatusAfterDeletion jobStatus
		wantStatusAfterFailure  jobStatus
		wantMetrics             jobPodsCreationMetrics
	}{
		"delete & fail pods, recreate terminating pods, and verify job status counters": {
			jobSpec: &batchv1.JobSpec{
				Parallelism:    ptr.To[int32](2),
				Completions:    ptr.To[int32](2),
				CompletionMode: &indexedCompletion,
				Template: v1.PodTemplateSpec{
					ObjectMeta: metav1.ObjectMeta{
						Finalizers: []string{blockDeletionFinalizerForTest},
					},
				},
			},
			wantStatusAfterDeletion: jobStatus{
				active:      2,
				failed:      2,
				terminating: ptr.To[int32](2),
			},
			wantStatusAfterFailure: jobStatus{
				active:      2,
				failed:      2,
				terminating: ptr.To[int32](0),
			},
			wantMetrics: jobPodsCreationMetrics{
				new:                         2,
				recreateTerminatingOrFailed: 2,
			},
		},
		"IndexedJob, TerminatingOrFailed policy, delete & fail pods, recreate terminating pods, and verify job status counters": {
			jobSpec: &batchv1.JobSpec{
				Parallelism:          ptr.To[int32](2),
				Completions:          ptr.To[int32](2),
				CompletionMode:       &indexedCompletion,
				PodReplacementPolicy: podReplacementPolicy(batchv1.TerminatingOrFailed),
				Template: v1.PodTemplateSpec{
					ObjectMeta: metav1.ObjectMeta{
						Finalizers: []string{blockDeletionFinalizerForTest},
					},
				},
			},
			wantStatusAfterDeletion: jobStatus{
				active:      2,
				failed:      2,
				terminating: ptr.To[int32](2),
			},
			wantStatusAfterFailure: jobStatus{
				active:      2,
				failed:      2,
				terminating: ptr.To[int32](0),
			},
			wantMetrics: jobPodsCreationMetrics{
				new:                         2,
				recreateTerminatingOrFailed: 2,
			},
		},
		"NonIndexedJob, TerminatingOrFailed policy, delete & fail pods, recreate terminating pods, and verify job status counters": {
			jobSpec: &batchv1.JobSpec{
				Parallelism:          ptr.To[int32](2),
				Completions:          ptr.To[int32](2),
				CompletionMode:       &nonIndexedCompletion,
				PodReplacementPolicy: podReplacementPolicy(batchv1.TerminatingOrFailed),
				Template: v1.PodTemplateSpec{
					ObjectMeta: metav1.ObjectMeta{
						Finalizers: []string{blockDeletionFinalizerForTest},
					},
				},
			},
			wantStatusAfterDeletion: jobStatus{
				active:      2,
				failed:      2,
				terminating: ptr.To[int32](2),
			},
			wantStatusAfterFailure: jobStatus{
				active:      2,
				failed:      2,
				terminating: ptr.To[int32](0),
			},
			wantMetrics: jobPodsCreationMetrics{
				new:                         2,
				recreateTerminatingOrFailed: 2,
			},
		},
		"Failed policy, delete & fail pods, recreate failed pods, and verify job status counters": {
			jobSpec: &batchv1.JobSpec{
				Parallelism:          ptr.To[int32](2),
				Completions:          ptr.To[int32](2),
				CompletionMode:       &indexedCompletion,
				PodReplacementPolicy: podReplacementPolicy(batchv1.Failed),
				Template: v1.PodTemplateSpec{
					ObjectMeta: metav1.ObjectMeta{
						Finalizers: []string{blockDeletionFinalizerForTest},
					},
				},
			},
			wantStatusAfterDeletion: jobStatus{
				active:      0,
				failed:      0,
				terminating: ptr.To[int32](2),
			},
			wantStatusAfterFailure: jobStatus{
				active:      2,
				failed:      2,
				terminating: ptr.To[int32](0),
			},
			wantMetrics: jobPodsCreationMetrics{
				new:            2,
				recreateFailed: 2,
			},
		},
		"NonIndexedJob, Failed policy, delete & fail pods, recreate failed pods, and verify job status counters": {
			jobSpec: &batchv1.JobSpec{
				Parallelism:          ptr.To[int32](2),
				Completions:          ptr.To[int32](2),
				CompletionMode:       &nonIndexedCompletion,
				PodReplacementPolicy: podReplacementPolicy(batchv1.Failed),
				Template: v1.PodTemplateSpec{
					ObjectMeta: metav1.ObjectMeta{
						Finalizers: []string{blockDeletionFinalizerForTest},
					},
				},
			},
			wantStatusAfterDeletion: jobStatus{
				active:      0,
				failed:      0,
				terminating: ptr.To[int32](2),
			},
			wantStatusAfterFailure: jobStatus{
				active:      2,
				failed:      2,
				terminating: ptr.To[int32](0),
			},
			wantMetrics: jobPodsCreationMetrics{
				new:            2,
				recreateFailed: 2,
			},
		},
	}

	closeFn, restConfig, clientSet, ns := setup(t, "pod-replacement-policy")
	t.Cleanup(closeFn)
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
			t.Cleanup(cancel)
			resetMetrics()

			jobObj, err := createJobWithDefaults(ctx, clientSet, ns.Name, &batchv1.Job{
				Spec: *tc.jobSpec,
			})
			if err != nil {
				t.Fatalf("Failed to create Job: %v", err)
			}
			jobClient := clientSet.BatchV1().Jobs(jobObj.Namespace)

			waitForPodsToBeActive(ctx, t, jobClient, 2, jobObj)
			t.Cleanup(func() {
				if err := cleanUp(ctx, clientSet, jobObj, []string{blockDeletionFinalizerForTest, batchv1.JobTrackingFinalizer}); err != nil {
					t.Fatalf("Failed cleanup: %v", err)
				}
			})

			deletePods(ctx, t, clientSet, ns.Name)

			validateJobsPodsStatusOnly(ctx, t, clientSet, jobObj, "AfterDeletion", podsByStatus{
				Terminating: tc.wantStatusAfterDeletion.terminating,
				Failed:      tc.wantStatusAfterDeletion.failed,
				Active:      tc.wantStatusAfterDeletion.active,
				Ready:       ptr.To[int32](0),
			})

			failTerminatingPods(ctx, t, clientSet, ns.Name)
			validateJobsPodsStatusOnly(ctx, t, clientSet, jobObj, "AfterFailure", podsByStatus{
				Terminating: tc.wantStatusAfterFailure.terminating,
				Failed:      tc.wantStatusAfterFailure.failed,
				Active:      tc.wantStatusAfterFailure.active,
				Ready:       ptr.To[int32](0),
			})

			validateCounterMetric(
				ctx,
				t,
				metrics.JobPodsCreationTotal,
				metricLabelsWithValue{Labels: []string{"new", "succeeded"}, Value: tc.wantMetrics.new},
			)
			validateCounterMetric(
				ctx,
				t,
				metrics.JobPodsCreationTotal,
				metricLabelsWithValue{Labels: []string{"recreate_terminating_or_failed", "succeeded"}, Value: tc.wantMetrics.recreateTerminatingOrFailed},
			)
			validateCounterMetric(
				ctx,
				t,
				metrics.JobPodsCreationTotal,
				metricLabelsWithValue{Labels: []string{"recreate_failed", "succeeded"}, Value: tc.wantMetrics.recreateFailed},
			)
		})
	}
}

func TestElasticIndexedJob(t *testing.T) {
	const initialCompletions int32 = 3
	type jobUpdate struct {
		completions          *int32
		succeedIndexes       []int
		failIndexes          []int
		wantSucceededIndexes string
		wantFailed           int
		wantRemainingIndexes sets.Set[int]
		wantActivePods       int
		wantTerminating      *int32
	}
	cases := map[string]struct {
		jobUpdates []jobUpdate
		wantErr    *apierrors.StatusError
	}{
		"scale up": {
			jobUpdates: []jobUpdate{
				{
					// Scale up completions 3->4 then succeed indexes 0-3
					completions:          ptr.To[int32](4),
					succeedIndexes:       []int{0, 1, 2, 3},
					wantSucceededIndexes: "0-3",
					wantTerminating:      ptr.To[int32](0),
				},
			},
		},
		"scale down": {
			jobUpdates: []jobUpdate{
				// First succeed index 1 and fail index 2 while completions is still original value (3).
				{
					succeedIndexes:       []int{1},
					failIndexes:          []int{2},
					wantSucceededIndexes: "1",
					wantFailed:           1,
					wantRemainingIndexes: sets.New(0, 2),
					wantActivePods:       2,
					wantTerminating:      ptr.To[int32](0),
				},
				// Scale down completions 3->1, verify prev failure out of range still counts
				// but succeeded out of range does not.
				{
					completions:          ptr.To[int32](1),
					succeedIndexes:       []int{0},
					wantSucceededIndexes: "0",
					wantFailed:           1,
					wantTerminating:      ptr.To[int32](0),
				},
			},
		},
		"index finishes successfully, scale down, scale up": {
			jobUpdates: []jobUpdate{
				// First succeed index 2 while completions is still original value (3).
				{
					succeedIndexes:       []int{2},
					wantSucceededIndexes: "2",
					wantRemainingIndexes: sets.New(0, 1),
					wantActivePods:       2,
					wantTerminating:      ptr.To[int32](0),
				},
				// Scale completions down 3->2 to exclude previously succeeded index.
				{
					completions:          ptr.To[int32](2),
					wantRemainingIndexes: sets.New(0, 1),
					wantActivePods:       2,
					wantTerminating:      ptr.To[int32](0),
				},
				// Scale completions back up to include previously succeeded index that was temporarily out of range.
				{
					completions:          ptr.To[int32](3),
					succeedIndexes:       []int{0, 1, 2},
					wantSucceededIndexes: "0-2",
					wantTerminating:      ptr.To[int32](0),
				},
			},
		},
		"scale down to 0, verify that the job succeeds": {
			jobUpdates: []jobUpdate{
				{
					completions:     ptr.To[int32](0),
					wantTerminating: ptr.To[int32](0),
				},
			},
		},
	}

	closeFn, restConfig, clientSet, ns := setup(t, "indexed")
	t.Cleanup(closeFn)
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
			t.Cleanup(cancel)
			resetMetrics()

			// Set up initial Job in Indexed completion mode.
			mode := batchv1.IndexedCompletion
			jobObj, err := createJobWithDefaults(ctx, clientSet, ns.Name, &batchv1.Job{
				Spec: batchv1.JobSpec{
					Parallelism:    ptr.To(initialCompletions),
					Completions:    ptr.To(initialCompletions),
					CompletionMode: &mode,
				},
			})
			if err != nil {
				t.Fatalf("Failed to create Job: %v", err)
			}
			jobClient := clientSet.BatchV1().Jobs(jobObj.Namespace)

			// Wait for pods to start up.
			err = wait.PollUntilContextTimeout(ctx, 5*time.Millisecond, wait.ForeverTestTimeout, true, func(ctx context.Context) (done bool, err error) {
				job, err := jobClient.Get(ctx, jobObj.Name, metav1.GetOptions{})
				if err != nil {
					return false, err
				}
				if job.Status.Active == initialCompletions {
					return true, nil
				}
				return false, nil
			})
			if err != nil {
				t.Fatalf("Error waiting for Job pods to become active: %v", err)
			}

			for _, update := range tc.jobUpdates {
				// Update Job spec if necessary.
				if update.completions != nil {
					if jobObj, err = updateJob(ctx, jobClient, jobObj.Name, func(j *batchv1.Job) {
						j.Spec.Completions = update.completions
						j.Spec.Parallelism = update.completions
					}); err != nil {
						if diff := cmp.Diff(tc.wantErr, err); diff != "" {
							t.Fatalf("Unexpected or missing errors (-want/+got): %s", diff)
						}
						return
					}
				}

				// Succeed specified indexes.
				for _, idx := range update.succeedIndexes {
					if err := setJobPhaseForIndex(ctx, clientSet, jobObj, v1.PodSucceeded, idx); err != nil {
						t.Fatalf("Failed trying to succeed pod with index %d: %v", idx, err)
					}
				}

				// Fail specified indexes.
				for _, idx := range update.failIndexes {
					if err := setJobPhaseForIndex(ctx, clientSet, jobObj, v1.PodFailed, idx); err != nil {
						t.Fatalf("Failed trying to fail pod with index %d: %v", idx, err)
					}
				}

				validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
					Active:      update.wantActivePods,
					Succeeded:   len(update.succeedIndexes),
					Failed:      update.wantFailed,
					Ready:       ptr.To[int32](0),
					Terminating: update.wantTerminating,
				})
				validateIndexedJobPods(ctx, t, clientSet, jobObj, update.wantRemainingIndexes, update.wantSucceededIndexes, nil)
			}

			validateJobComplete(ctx, t, clientSet, jobObj)
		})
	}
}

// BenchmarkLargeIndexedJob benchmarks the completion of an Indexed Job.
// We expect that large jobs are more commonly used as Indexed. And they are
// also faster to track, as they need less API calls.
func BenchmarkLargeIndexedJob(b *testing.B) {
	closeFn, restConfig, clientSet, ns := setup(b, "indexed")
	// During the benchmark, we restrict the client QPS and Burst to ensure that
	// the job-controller performance is fast enough in the limited QPS and Burst situations.
	restConfig.QPS = 100
	restConfig.Burst = 100
	b.Cleanup(closeFn)
	ctx, cancel := startJobControllerAndWaitForCaches(b, restConfig)
	b.Cleanup(cancel)
	backoff := wait.Backoff{
		Duration: time.Second,
		Factor:   1.5,
		Steps:    30,
		Cap:      5 * time.Minute,
	}
	cases := map[string]struct {
		nPods                int32
		backoffLimitPerIndex *int32
	}{
		"regular indexed job without failures; size=10": {
			nPods: 10,
		},
		"job with backoffLimitPerIndex without failures; size=10": {
			nPods:                10,
			backoffLimitPerIndex: ptr.To[int32](1),
		},
		"regular indexed job without failures; size=100": {
			nPods: 100,
		},
		"job with backoffLimitPerIndex without failures; size=100": {
			nPods:                100,
			backoffLimitPerIndex: ptr.To[int32](1),
		},
	}
	mode := batchv1.IndexedCompletion
	for name, tc := range cases {
		b.Run(name, func(b *testing.B) {
			hasJobBackoffLimitPerIndex := tc.backoffLimitPerIndex != nil
			b.ResetTimer()
			for n := 0; n < b.N; n++ {
				b.StartTimer()
				jobObj, err := createJobWithDefaults(ctx, clientSet, ns.Name, &batchv1.Job{
					ObjectMeta: metav1.ObjectMeta{
						Name: fmt.Sprintf("npods-%d-%d-%v", tc.nPods, n, hasJobBackoffLimitPerIndex),
					},
					Spec: batchv1.JobSpec{
						Parallelism:          ptr.To(tc.nPods),
						Completions:          ptr.To(tc.nPods),
						CompletionMode:       &mode,
						BackoffLimitPerIndex: tc.backoffLimitPerIndex,
					},
				})
				if err != nil {
					b.Fatalf("Failed to create Job: %v", err)
				}
				b.Cleanup(func() {
					if err := cleanUp(ctx, clientSet, jobObj, []string{batchv1.JobTrackingFinalizer}); err != nil {
						b.Fatalf("Failed cleanup: %v", err)
					}
				})
				remaining := int(tc.nPods)
				if err := wait.ExponentialBackoff(backoff, func() (done bool, err error) {
					if succ, err := setJobPodsPhase(ctx, clientSet, jobObj, v1.PodSucceeded, remaining); err != nil {
						remaining -= succ
						b.Logf("Transient failure succeeding pods: %v", err)
						return false, nil
					}
					return true, nil
				}); err != nil {
					b.Fatalf("Could not succeed the remaining %d pods: %v", remaining, err)
				}
				validateJobComplete(ctx, b, clientSet, jobObj)
				b.StopTimer()
			}
		})
	}
}

// BenchmarkLargeFailureHandling benchmarks the handling of numerous pod failures
// of an Indexed Job. We set minimal backoff delay to make the job controller
// performance comparable for indexed jobs with global backoffLimit, and those
// with backoffLimit per-index, despite different patterns of handling failures.
func BenchmarkLargeFailureHandling(b *testing.B) {
	b.Cleanup(setDurationDuringTest(&jobcontroller.DefaultJobPodFailureBackOff, fastPodFailureBackoff))
	b.Cleanup(setDurationDuringTest(&jobcontroller.MaxJobPodFailureBackOff, fastPodFailureBackoff))
	closeFn, restConfig, clientSet, ns := setup(b, "indexed")
	// During the benchmark, we restrict the client QPS and Burst to ensure that
	// the job-controller performance is fast enough in the limited QPS and Burst situations.
	restConfig.QPS = 100
	restConfig.Burst = 100
	b.Cleanup(closeFn)
	ctx, cancel := startJobControllerAndWaitForCaches(b, restConfig)
	b.Cleanup(cancel)
	backoff := wait.Backoff{
		Duration: time.Second,
		Factor:   1.5,
		Steps:    30,
		Cap:      5 * time.Minute,
	}
	cases := map[string]struct {
		nPods                int32
		backoffLimitPerIndex *int32
		customTimeout        *time.Duration
	}{
		"regular indexed job with failures; size=10": {
			nPods: 10,
		},
		"job with backoffLimitPerIndex with failures; size=10": {
			nPods:                10,
			backoffLimitPerIndex: ptr.To[int32](1),
		},
		"regular indexed job with failures; size=100": {
			nPods: 100,
		},
		"job with backoffLimitPerIndex with failures; size=100": {
			nPods:                100,
			backoffLimitPerIndex: ptr.To[int32](1),
		},
	}
	mode := batchv1.IndexedCompletion
	for name, tc := range cases {
		b.Run(name, func(b *testing.B) {
			enableJobBackoffLimitPerIndex := tc.backoffLimitPerIndex != nil
			timeout := ptr.Deref(tc.customTimeout, wait.ForeverTestTimeout)
			b.ResetTimer()
			for n := 0; n < b.N; n++ {
				b.StopTimer()
				jobObj, err := createJobWithDefaults(ctx, clientSet, ns.Name, &batchv1.Job{
					ObjectMeta: metav1.ObjectMeta{
						Name: fmt.Sprintf("npods-%d-%d-%v", tc.nPods, n, enableJobBackoffLimitPerIndex),
					},
					Spec: batchv1.JobSpec{
						Parallelism:          ptr.To(tc.nPods),
						Completions:          ptr.To(tc.nPods),
						CompletionMode:       &mode,
						BackoffLimitPerIndex: tc.backoffLimitPerIndex,
						BackoffLimit:         ptr.To(tc.nPods),
					},
				})
				if err != nil {
					b.Fatalf("Failed to create Job: %v", err)
				}
				b.Cleanup(func() {
					if err := cleanUp(ctx, clientSet, jobObj, []string{batchv1.JobTrackingFinalizer}); err != nil {
						b.Fatalf("Failed cleanup: %v", err)
					}
				})
				validateJobsPodsStatusOnlyWithTimeout(ctx, b, clientSet, jobObj, "", podsByStatus{
					Active:      int(tc.nPods),
					Ready:       ptr.To[int32](0),
					Terminating: ptr.To[int32](0),
				}, timeout)

				b.StartTimer()
				remaining := int(tc.nPods)
				if err := wait.ExponentialBackoff(backoff, func() (done bool, err error) {
					if fail, err := setJobPodsPhase(ctx, clientSet, jobObj, v1.PodFailed, remaining); err != nil {
						remaining -= fail
						b.Logf("Transient failure failing pods: %v", err)
						return false, nil
					}
					return true, nil
				}); err != nil {
					b.Fatalf("Could not succeed the remaining %d pods: %v", remaining, err)
				}
				validateJobsPodsStatusOnlyWithTimeout(ctx, b, clientSet, jobObj, "", podsByStatus{
					Active:      int(tc.nPods),
					Ready:       ptr.To[int32](0),
					Failed:      int(tc.nPods),
					Terminating: ptr.To[int32](0),
				}, timeout)
				b.StopTimer()
			}
		})
	}
}

// cleanUp suspends and deletes the job first to prevent recreation, removes the specified pod finalizers, and deletes remaining pods.
func cleanUp(ctx context.Context, clientSet clientset.Interface, jobObj *batchv1.Job, podFinalizersToRemove []string) error {
	ctx, cancel := context.WithTimeout(ctx, wait.ForeverTestTimeout)
	defer cancel()

	jobClient := clientSet.BatchV1().Jobs(jobObj.Namespace)

	// Custom-managed Jobs are ignored by the built-in controller and don't create Pods.
	if managedByBuiltInJobController(jobObj) {
		_, err := updateJob(ctx, jobClient, jobObj.Name, func(j *batchv1.Job) {
			j.Spec.Suspend = new(true)
		})
		if err != nil && !apierrors.IsNotFound(err) {
			return err
		}

		// wait for any condition which will indicate "no more pods"
		if err == nil {
			if err := waitForAnyJobCondition(ctx, jobClient, jobObj.Name,
				batchv1.JobSuspended,
				batchv1.JobFailureTarget,
				batchv1.JobSuccessCriteriaMet,
				batchv1.JobFailed,
				batchv1.JobComplete,
			); err != nil {
				return err
			}
		}
	}

	// Set the propagation policy to background to ensure that the job doesn't receive any finalizer at deletion time,
	// and delete the job first so the controller doesn't create replacement pods while pods are being deleted.
	if err := jobClient.Delete(ctx, jobObj.Name, metav1.DeleteOptions{
		PropagationPolicy: ptr.To(metav1.DeletePropagationBackground),
	}); err != nil && !apierrors.IsNotFound(err) {
		return err
	}
	if err := removePodsFinalizers(ctx, clientSet, jobObj.Namespace, podFinalizersToRemove); err != nil {
		return err
	}
	// Clean up pods in pages, because DeleteCollection might timeout.
	// #90743
	for {
		pods, err := clientSet.CoreV1().Pods(jobObj.Namespace).List(ctx, metav1.ListOptions{Limit: 1})
		if err != nil {
			return err
		}
		if len(pods.Items) == 0 {
			break
		}
		err = clientSet.CoreV1().Pods(jobObj.Namespace).DeleteCollection(ctx,
			metav1.DeleteOptions{},
			metav1.ListOptions{
				Limit: 1000,
			})
		if err != nil {
			return err
		}
	}
	return nil
}

func managedByBuiltInJobController(job *batchv1.Job) bool {
	return job.Spec.ManagedBy == nil || *job.Spec.ManagedBy == batchv1.JobControllerName
}

func waitForAnyJobCondition(ctx context.Context, jobClient typedv1.JobInterface, jobName string, conditions ...batchv1.JobConditionType) error {
	return wait.PollUntilContextTimeout(ctx, 10*time.Millisecond, wait.ForeverTestTimeout, true, func(ctx context.Context) (bool, error) {
		job, err := jobClient.Get(ctx, jobName, metav1.GetOptions{})
		if err != nil {
			if apierrors.IsNotFound(err) {
				return true, nil
			}
			return false, err
		}
		for _, cond := range conditions {
			if getJobConditionStatus(ctx, job, cond) == v1.ConditionTrue {
				return true, nil
			}
		}
		return false, nil
	})
}

func TestOrphanPodsFinalizersClearedWithGC(t *testing.T) {
	cases := map[string]struct {
		policy          metav1.DeletionPropagation
		workloadWithJob bool
	}{
		"Orphan": {
			policy: metav1.DeletePropagationOrphan,
		},
		"Background": {
			policy: metav1.DeletePropagationBackground,
		},
		"Foreground": {
			policy: metav1.DeletePropagationForeground,
		},
		// Pods referencing a terminating PodGroup through spec.schedulingGroup
		// must still be garbage collected, so the PodGroup protection
		// finalizer can be released.
		"Background with WorkloadWithJob": {
			policy:          metav1.DeletePropagationBackground,
			workloadWithJob: true,
		},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			if tc.workloadWithJob {
				featuregatetesting.SetFeatureGatesDuringTest(t, feature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
					features.GenericWorkload: true,
					features.WorkloadWithJob: true,
				})
			}
			closeFn, restConfig, clientSet, ns := setup(t, "orphan-pod-finalizers")
			t.Cleanup(closeFn)
			informerSet := informers.NewSharedInformerFactory(clientset.NewForConfigOrDie(restclient.AddUserAgent(restConfig, "controller-informers")), 0)
			// Make the job controller significantly slower to trigger race condition.
			restConfig.QPS = 1
			restConfig.Burst = 1
			jc, ctx, cancel := createJobControllerWithSharedInformers(t, restConfig, informerSet)
			resetMetrics()
			t.Cleanup(cancel)
			restConfig.QPS = restConfigQPS
			restConfig.Burst = restConfigBurst
			runGC := util.CreateGCController(ctx, t, *restConfig, informerSet)
			if tc.workloadWithJob {
				pgpc, err := podgroupprotection.NewPodGroupProtectionController(klog.FromContext(ctx),
					informerSet.Scheduling().V1beta1().PodGroups(),
					informerSet.Scheduling().V1beta1().CompositePodGroups(),
					informerSet.Core().V1().Pods(),
					clientset.NewForConfigOrDie(restclient.AddUserAgent(restConfig, "podgroup-protection-controller")),
					false)
				if err != nil {
					t.Fatalf("Failed to create PodGroupProtectionController: %v", err)
				}
				go pgpc.Run(ctx, 1)
			}
			informerSet.Start(ctx.Done())
			go jc.Run(ctx, 1)
			runGC()

			jobObj, err := createJobWithDefaults(ctx, clientSet, ns.Name, &batchv1.Job{
				Spec: batchv1.JobSpec{
					Parallelism: ptr.To[int32](2),
				},
			})
			if err != nil {
				t.Fatalf("Failed to create Job: %v", err)
			}
			validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
				Active:      2,
				Ready:       ptr.To[int32](0),
				Terminating: ptr.To[int32](0),
			})
			var podGroup *schedulingv1beta1.PodGroup
			if tc.workloadWithJob {
				podGroup = waitForPodGroup(ctx, t, clientSet, jobObj, false, wait.ForeverTestTimeout)
			}

			// Delete Job. The GC should delete the pods in cascade.
			err = clientSet.BatchV1().Jobs(jobObj.Namespace).Delete(ctx, jobObj.Name, metav1.DeleteOptions{
				PropagationPolicy: &tc.policy,
			})
			if err != nil {
				t.Fatalf("Failed to delete job: %v", err)
			}
			validateNoOrphanPodsWithFinalizers(ctx, t, clientSet, jobObj)
			// Pods never finished, so they are not counted in the metric.
			validateTerminatedPodsTrackingFinalizerMetric(ctx, t, 0)

			if podGroup != nil {
				if err := wait.PollUntilContextTimeout(ctx, waitInterval, wait.ForeverTestTimeout, true, func(ctx context.Context) (bool, error) {
					pods, err := clientSet.CoreV1().Pods(jobObj.Namespace).List(ctx, metav1.ListOptions{
						LabelSelector: metav1.FormatLabelSelector(jobObj.Spec.Selector),
					})
					if err != nil {
						return false, err
					}
					if len(pods.Items) != 0 {
						return false, nil
					}
					_, err = clientSet.SchedulingV1beta1().PodGroups(podGroup.Namespace).Get(ctx, podGroup.Name, metav1.GetOptions{})
					if apierrors.IsNotFound(err) {
						return true, nil
					}
					return false, err
				}); err != nil {
					t.Errorf("Failed waiting for pods and PodGroup %s to be garbage collected: %v", podGroup.Name, err)
				}
			}
		})
	}
}

func TestFinalizersClearedWhenBackoffLimitExceeded(t *testing.T) {
	// Set a maximum number of uncounted pods below parallelism, to ensure it
	// doesn't affect the termination of pods.
	t.Cleanup(setDuringTest(&jobcontroller.MaxUncountedPods, 50))
	closeFn, restConfig, clientSet, ns := setup(t, "simple")
	t.Cleanup(closeFn)
	ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
	t.Cleanup(cancel)

	// Job tracking with finalizers requires less calls in Indexed mode,
	// so it's more likely to process all finalizers before all the pods
	// are visible.
	mode := batchv1.IndexedCompletion
	jobObj, err := createJobWithDefaults(ctx, clientSet, ns.Name, &batchv1.Job{
		Spec: batchv1.JobSpec{
			CompletionMode: &mode,
			Completions:    ptr.To[int32](100),
			Parallelism:    ptr.To[int32](100),
			BackoffLimit:   ptr.To[int32](0),
		},
	})
	if err != nil {
		t.Fatalf("Could not create job: %v", err)
	}

	// Fail a pod ASAP.
	err = wait.PollUntilContextTimeout(ctx, time.Millisecond, wait.ForeverTestTimeout, true, func(ctx context.Context) (done bool, err error) {
		if _, err := setJobPodsPhase(ctx, clientSet, jobObj, v1.PodFailed, 1); err != nil {
			return false, nil
		}
		return true, nil
	})
	if err != nil {
		t.Fatalf("Could not fail pod: %v", err)
	}

	validateJobFailed(ctx, t, clientSet, jobObj)
	validateCounterMetric(ctx, t, metrics.JobFinishedNum, metricLabelsWithValue{
		Labels: []string{"Indexed", "failed", "BackoffLimitExceeded"},
		Value:  1,
	})

	validateNoOrphanPodsWithFinalizers(ctx, t, clientSet, jobObj)
}

func TestJobPodsCreatedWithExponentialBackoff(t *testing.T) {
	t.Cleanup(setDurationDuringTest(&jobcontroller.DefaultJobPodFailureBackOff, 2*time.Second))
	closeFn, restConfig, clientSet, ns := setup(t, "simple")
	t.Cleanup(closeFn)
	ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
	t.Cleanup(cancel)

	jobObj, err := createJobWithDefaults(ctx, clientSet, ns.Name, &batchv1.Job{})
	if err != nil {
		t.Fatalf("Could not create job: %v", err)
	}
	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
		Active:      1,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	})

	// Fail the first pod
	if _, err := setJobPodsPhase(ctx, clientSet, jobObj, v1.PodFailed, 1); err != nil {
		t.Fatalf("Failed setting phase %s on Job Pod: %v", v1.PodFailed, err)
	}
	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
		Active:      1,
		Ready:       ptr.To[int32](0),
		Failed:      1,
		Terminating: ptr.To[int32](0),
	})

	// Fail the second pod
	if _, err := setJobPodsPhase(ctx, clientSet, jobObj, v1.PodFailed, 1); err != nil {
		t.Fatalf("Failed setting phase %s on Job Pod: %v", v1.PodFailed, err)
	}
	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
		Active:      1,
		Ready:       ptr.To[int32](0),
		Failed:      2,
		Terminating: ptr.To[int32](0),
	})

	jobPods, err := getJobPods(ctx, t, clientSet, jobObj, func(ps v1.PodStatus) bool { return true })
	if err != nil {
		t.Fatalf("Failed to list Job Pods: %v", err)
	}
	if len(jobPods) != 3 {
		t.Fatalf("Expected to get %v pods, received %v", 4, len(jobPods))
	}
	validateExpotentialBackoffDelay(t, jobcontroller.DefaultJobPodFailureBackOff, jobPods)
}

func validateExpotentialBackoffDelay(t *testing.T, defaultPodFailureBackoff time.Duration, pods []*v1.Pod) {
	t.Helper()
	creationTime := []time.Time{}
	finishTime := []time.Time{}
	for _, pod := range pods {
		creationTime = append(creationTime, pod.CreationTimestamp.Time)
		if len(pod.Status.ContainerStatuses) > 0 {
			finishTime = append(finishTime, pod.Status.ContainerStatuses[0].State.Terminated.FinishedAt.Time)
		}
	}

	sort.Slice(creationTime, func(i, j int) bool {
		return creationTime[i].Before(creationTime[j])
	})
	sort.Slice(finishTime, func(i, j int) bool {
		return finishTime[i].Before(finishTime[j])
	})

	diff := creationTime[1].Sub(finishTime[0])

	if diff < defaultPodFailureBackoff {
		t.Fatalf("Second pod should be created at least %v seconds after the first pod, time difference: %v", defaultPodFailureBackoff, diff)
	}

	if diff >= 2*defaultPodFailureBackoff {
		t.Fatalf("Second pod should be created before %v seconds after the first pod, time difference: %v", 2*defaultPodFailureBackoff, diff)
	}

	diff = creationTime[2].Sub(finishTime[1])

	if diff < 2*defaultPodFailureBackoff {
		t.Fatalf("Third pod should be created at least %v seconds after the second pod, time difference: %v", 2*defaultPodFailureBackoff, diff)
	}

	if diff >= 4*defaultPodFailureBackoff {
		t.Fatalf("Third pod should be created before %v seconds after the second pod, time difference: %v", 4*defaultPodFailureBackoff, diff)
	}
}

// TestJobFailedWithInterrupts tests that a job were one pod fails and the rest
// succeed is marked as Failed, even if the controller fails in the middle.
func TestJobFailedWithInterrupts(t *testing.T) {
	closeFn, restConfig, clientSet, ns := setup(t, "simple")
	t.Cleanup(closeFn)
	ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
	t.Cleanup(func() {
		cancel()
	})
	jobObj, err := createJobWithDefaults(ctx, clientSet, ns.Name, &batchv1.Job{
		Spec: batchv1.JobSpec{
			Completions:  ptr.To[int32](10),
			Parallelism:  ptr.To[int32](10),
			BackoffLimit: ptr.To[int32](0),
			Template: v1.PodTemplateSpec{
				Spec: v1.PodSpec{
					NodeName: "foo", // Scheduled pods are not deleted immediately.
				},
			},
		},
	})
	if err != nil {
		t.Fatalf("Could not create job: %v", err)
	}
	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
		Active:      10,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	})
	t.Log("Finishing pods")
	if _, err := setJobPodsPhase(ctx, clientSet, jobObj, v1.PodFailed, 1); err != nil {
		t.Fatalf("Could not fail a pod: %v", err)
	}
	remaining := 9
	if err := wait.PollUntilContextTimeout(ctx, 5*time.Millisecond, wait.ForeverTestTimeout, true, func(ctx context.Context) (done bool, err error) {
		if succ, err := setJobPodsPhase(ctx, clientSet, jobObj, v1.PodSucceeded, remaining); err != nil {
			remaining -= succ
			t.Logf("Transient failure succeeding pods: %v", err)
			return false, nil
		}
		return true, nil
	}); err != nil {
		t.Fatalf("Could not succeed the remaining %d pods: %v", remaining, err)
	}
	t.Log("Recreating job controller")
	cancel()
	ctx, cancel = startJobControllerAndWaitForCaches(t, restConfig)
	validateJobCondition(ctx, t, clientSet, jobObj, batchv1.JobFailed)
}

func validateNoOrphanPodsWithFinalizers(ctx context.Context, t *testing.T, clientSet clientset.Interface, jobObj *batchv1.Job) {
	t.Helper()
	orphanPods := 0
	if err := wait.PollUntilContextTimeout(ctx, waitInterval, wait.ForeverTestTimeout, true, func(ctx context.Context) (done bool, err error) {
		pods, err := clientSet.CoreV1().Pods(jobObj.Namespace).List(ctx, metav1.ListOptions{
			LabelSelector: metav1.FormatLabelSelector(jobObj.Spec.Selector),
		})
		if err != nil {
			return false, err
		}
		orphanPods = 0
		for _, pod := range pods.Items {
			if hasJobTrackingFinalizer(&pod) {
				orphanPods++
			}
		}
		return orphanPods == 0, nil
	}); err != nil {
		t.Errorf("Failed waiting for pods to be freed from finalizer: %v", err)
		t.Logf("Last saw %d orphan pods", orphanPods)
	}
}

func TestOrphanPodsFinalizersClearedOnRestart(t *testing.T) {
	// Step 0: create job.
	closeFn, restConfig, clientSet, ns := setup(t, "simple")
	t.Cleanup(closeFn)
	ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
	t.Cleanup(func() {
		cancel()
	})

	jobObj, err := createJobWithDefaults(ctx, clientSet, ns.Name, &batchv1.Job{
		Spec: batchv1.JobSpec{
			Parallelism: ptr.To[int32](1),
		},
	})
	if err != nil {
		t.Fatalf("Failed to create Job: %v", err)
	}
	validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
		Active:      1,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	})

	// Step 2: Delete the Job while the controller is stopped.
	cancel()

	_, ctx = ktesting.NewTestContext(t)
	err = clientSet.BatchV1().Jobs(jobObj.Namespace).Delete(ctx, jobObj.Name, metav1.DeleteOptions{})
	if err != nil {
		t.Fatalf("Failed to delete job: %v", err)
	}

	// Step 3: Restart controller.
	ctx, cancel = startJobControllerAndWaitForCaches(t, restConfig)
	validateNoOrphanPodsWithFinalizers(ctx, t, clientSet, jobObj)
}

func TestSuspendJob(t *testing.T) {
	type step struct {
		flag       bool
		wantActive int
		wantStatus v1.ConditionStatus
		wantReason string
	}
	testCases := []struct {
		featureGate bool
		create      step
		update      step
	}{
		// Exhaustively test all combinations other than trivial true->true and
		// false->false cases.
		{
			create: step{flag: false, wantActive: 2},
			update: step{flag: true, wantActive: 0, wantStatus: v1.ConditionTrue, wantReason: "Suspended"},
		},
		{
			create: step{flag: true, wantActive: 0, wantStatus: v1.ConditionTrue, wantReason: "Suspended"},
			update: step{flag: false, wantActive: 2, wantStatus: v1.ConditionFalse, wantReason: "Resumed"},
		},
	}

	closeFn, restConfig, clientSet, ns := setup(t, "suspend")
	t.Cleanup(closeFn)
	for _, tc := range testCases {
		name := fmt.Sprintf("feature=%v,create=%v,update=%v", tc.featureGate, tc.create.flag, tc.update.flag)
		t.Run(name, func(t *testing.T) {
			ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
			t.Cleanup(cancel)
			events, err := clientSet.EventsV1().Events(ns.Name).Watch(ctx, metav1.ListOptions{})
			if err != nil {
				t.Fatal(err)
			}
			defer events.Stop()

			parallelism := int32(2)
			job, err := createJobWithDefaults(ctx, clientSet, ns.Name, &batchv1.Job{
				Spec: batchv1.JobSpec{
					Parallelism: ptr.To(parallelism),
					Completions: ptr.To[int32](4),
					Suspend:     ptr.To(tc.create.flag),
				},
			})
			if err != nil {
				t.Fatalf("Failed to create Job: %v", err)
			}

			validate := func(s string, active int, status v1.ConditionStatus, reason string) {
				validateJobPodsStatus(ctx, t, clientSet, job, "", podsByStatus{
					Active:      active,
					Ready:       ptr.To[int32](0),
					Terminating: ptr.To[int32](0),
				})
				job, err = clientSet.BatchV1().Jobs(ns.Name).Get(ctx, job.Name, metav1.GetOptions{})
				if err != nil {
					t.Fatalf("Failed to get Job after %s: %v", s, err)
				}
				if got, want := getJobConditionStatus(ctx, job, batchv1.JobSuspended), status; got != want {
					t.Errorf("Unexpected Job condition %q status after %s: got %q, want %q", batchv1.JobSuspended, s, got, want)
				}
				if err := waitForEvent(ctx, events, job.UID, reason); err != nil {
					t.Errorf("Waiting for event with reason %q after %s: %v", reason, s, err)
				}
			}
			validate("create", tc.create.wantActive, tc.create.wantStatus, tc.create.wantReason)

			job.Spec.Suspend = ptr.To(tc.update.flag)
			job, err = clientSet.BatchV1().Jobs(ns.Name).Update(ctx, job, metav1.UpdateOptions{})
			if err != nil {
				t.Fatalf("Failed to update Job: %v", err)
			}
			validate("update", tc.update.wantActive, tc.update.wantStatus, tc.update.wantReason)
		})
	}
}

// TestStartTimeUpdateOnResume verifies that the job controller can update startTime
// when resuming a suspended job (https://github.com/kubernetes/kubernetes/issues/134521).
func TestStartTimeUpdateOnResume(t *testing.T) {
	closeFn, restConfig, clientSet, ns := setup(t, "suspend-starttime-validation")
	t.Cleanup(closeFn)
	ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
	t.Cleanup(cancel)

	job, err := createJobWithDefaults(ctx, clientSet, ns.Name, &batchv1.Job{
		Spec: batchv1.JobSpec{
			Parallelism: ptr.To[int32](1),
			Completions: ptr.To[int32](2),
			Suspend:     ptr.To(false),
		},
	})
	if err != nil {
		t.Fatalf("Failed to create Job: %v", err)
	}

	validateJobsPodsStatusOnly(ctx, t, clientSet, job, "", podsByStatus{
		Active:      1,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	})

	job, err = clientSet.BatchV1().Jobs(ns.Name).Get(ctx, job.Name, metav1.GetOptions{})
	if err != nil {
		t.Fatalf("Failed to get Job: %v", err)
	}
	if job.Status.StartTime == nil {
		t.Fatalf("Job startTime was not set")
	}

	job.Spec.Suspend = ptr.To(true)
	job, err = clientSet.BatchV1().Jobs(ns.Name).Update(ctx, job, metav1.UpdateOptions{})
	if err != nil {
		t.Fatalf("Failed to suspend Job: %v", err)
	}

	validateJobsPodsStatusOnly(ctx, t, clientSet, job, "", podsByStatus{
		Active:      0,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	})

	job, err = clientSet.BatchV1().Jobs(ns.Name).Get(ctx, job.Name, metav1.GetOptions{})
	if err != nil {
		t.Fatalf("Failed to get Job: %v", err)
	}
	if getJobConditionStatus(ctx, job, batchv1.JobSuspended) != v1.ConditionTrue {
		t.Fatalf("JobSuspended condition was not set to True")
	}

	job.Spec.Suspend = ptr.To(false)
	job, err = clientSet.BatchV1().Jobs(ns.Name).Update(ctx, job, metav1.UpdateOptions{})
	if err != nil {
		t.Fatalf("Failed to resume Job: %v", err)
	}

	validateJobsPodsStatusOnly(ctx, t, clientSet, job, "", podsByStatus{
		Active:      1,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	})

	job, err = clientSet.BatchV1().Jobs(ns.Name).Get(ctx, job.Name, metav1.GetOptions{})
	if err != nil {
		t.Fatalf("Failed to get Job: %v", err)
	}
	if getJobConditionStatus(ctx, job, batchv1.JobSuspended) != v1.ConditionFalse {
		t.Error("JobSuspended condition was not set to False")
	}
	if job.Status.StartTime == nil {
		t.Error("Job startTime was not set after resume")
	}
}

// TestSuspendJobWithZeroCompletions verifies the suspended Job with
// completions=0 is marked as Complete.
func TestSuspendJobWithZeroCompletions(t *testing.T) {
	closeFn, restConfig, clientSet, ns := setup(t, "suspended-with-zero-completions")
	t.Cleanup(closeFn)
	ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
	t.Cleanup(func() {
		cancel()
	})
	jobObj, err := createJobWithDefaults(ctx, clientSet, ns.Name, &batchv1.Job{
		Spec: batchv1.JobSpec{
			Completions: ptr.To[int32](0),
			Suspend:     ptr.To(true),
		},
	})
	if err != nil {
		t.Fatalf("Failed to create Job: %v", err)
	}
	for _, condition := range []batchv1.JobConditionType{batchv1.JobSuccessCriteriaMet, batchv1.JobComplete} {
		validateJobCondition(ctx, t, clientSet, jobObj, condition)
	}
}

// TestSuspendedJobFinishesWhenTerminatingPodTerminates verifies that a Job
// suspended while a Pod is already terminating still reaches Failed or Complete
// when that Pod terminates, even though status.startTime was cleared on suspend.
func TestSuspendedJobFinishesWhenTerminatingPodTerminates(t *testing.T) {
	t.Cleanup(setDurationDuringTest(&jobcontroller.SyncJobBatchPeriod, fastSyncJobBatchPeriod))

	testCases := map[string]struct {
		backoffLimit     int32
		podFailurePolicy *batchv1.PodFailurePolicy
		podPhase         v1.PodPhase
		podExitCode      int32
		wantConditions   []batchv1.JobConditionType
		wantReason       string
	}{
		"pod fails and exceeds backoffLimit": {
			backoffLimit:   0,
			podPhase:       v1.PodFailed,
			wantConditions: []batchv1.JobConditionType{batchv1.JobFailureTarget, batchv1.JobFailed},
			wantReason:     batchv1.JobReasonBackoffLimitExceeded,
		},
		"pod fails and matches PodFailurePolicy FailJob rule": {
			backoffLimit: 3,
			podFailurePolicy: &batchv1.PodFailurePolicy{
				Rules: []batchv1.PodFailurePolicyRule{
					{
						Action: batchv1.PodFailurePolicyActionFailJob,
						OnExitCodes: &batchv1.PodFailurePolicyOnExitCodesRequirement{
							Operator: batchv1.PodFailurePolicyOnExitCodesOpIn,
							Values:   []int32{42},
						},
					},
				},
			},
			podPhase:       v1.PodFailed,
			podExitCode:    42,
			wantConditions: []batchv1.JobConditionType{batchv1.JobFailureTarget, batchv1.JobFailed},
			wantReason:     batchv1.JobReasonPodFailurePolicy,
		},
		"pod succeeds and reaches completions": {
			backoffLimit:   0,
			podPhase:       v1.PodSucceeded,
			wantConditions: []batchv1.JobConditionType{batchv1.JobSuccessCriteriaMet, batchv1.JobComplete},
			wantReason:     batchv1.JobReasonCompletionsReached,
		},
	}

	closeFn, restConfig, clientSet, ns := setup(t, "suspended-job-terminating-pod")
	t.Cleanup(closeFn)

	for name, tc := range testCases {
		t.Run(name, func(t *testing.T) {
			ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
			t.Cleanup(cancel)

			jobObj, err := createJobWithDefaults(ctx, clientSet, ns.Name, &batchv1.Job{
				Spec: batchv1.JobSpec{
					Parallelism:          ptr.To[int32](1),
					Completions:          ptr.To[int32](1),
					BackoffLimit:         ptr.To(tc.backoffLimit),
					PodReplacementPolicy: ptr.To(batchv1.Failed),
					PodFailurePolicy:     tc.podFailurePolicy,
				},
			})
			if err != nil {
				t.Fatalf("Failed to create Job: %v", err)
			}
			t.Cleanup(func() {
				if err := cleanUp(ctx, clientSet, jobObj, []string{batchv1.JobTrackingFinalizer}); err != nil {
					t.Errorf("Failed cleanup: %v", err)
				}
			})

			validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
				Active:      1,
				Ready:       ptr.To[int32](0),
				Terminating: ptr.To[int32](0),
			})

			// Delete the Pod externally so it stays terminating with the tracking finalizer.
			pods, err := getJobPods(ctx, t, clientSet, jobObj, func(v1.PodStatus) bool { return true })
			if err != nil {
				t.Fatalf("Failed to list Job Pods: %v", err)
			}
			for _, pod := range pods {
				if err := clientSet.CoreV1().Pods(ns.Name).Delete(ctx, pod.Name, metav1.DeleteOptions{}); err != nil {
					t.Fatalf("Failed to delete Pod %s: %v", pod.Name, err)
				}
			}
			validateJobsPodsStatusOnly(ctx, t, clientSet, jobObj, "", podsByStatus{
				Active:      0,
				Ready:       ptr.To[int32](0),
				Terminating: ptr.To[int32](1),
			})

			// Suspend the Job while the Pod is still terminating; status.startTime is cleared.
			jobClient := clientSet.BatchV1().Jobs(ns.Name)
			if _, err := updateJob(ctx, jobClient, jobObj.Name, func(j *batchv1.Job) {
				j.Spec.Suspend = ptr.To(true)
			}); err != nil {
				t.Fatalf("Failed to suspend Job: %v", err)
			}
			validateJobCondition(ctx, t, clientSet, jobObj, batchv1.JobSuspended)

			gotJob, err := jobClient.Get(ctx, jobObj.Name, metav1.GetOptions{})
			if err != nil {
				t.Fatalf("Failed to get suspended Job: %v", err)
			}
			if gotJob.Status.StartTime != nil {
				t.Fatalf("Expected status.startTime to be cleared when suspended, got %v", gotJob.Status.StartTime)
			}

			// Transition the terminating Pod to its terminal phase.
			if _, err := updateJobPodsStatus(ctx, clientSet, jobObj, func(p *v1.Pod) bool {
				if p.DeletionTimestamp == nil {
					return false
				}
				p.Status.Phase = tc.podPhase
				p.Status.ContainerStatuses = []v1.ContainerStatus{
					{
						Name: "foo",
						State: v1.ContainerState{
							Terminated: &v1.ContainerStateTerminated{
								ExitCode:   tc.podExitCode,
								FinishedAt: metav1.Now(),
							},
						},
					},
				}
				return true
			}, 1); err != nil {
				t.Fatalf("Failed to update terminating Pod status: %v", err)
			}

			for _, cond := range tc.wantConditions {
				validateJobCondition(ctx, t, clientSet, jobObj, cond)
			}

			gotJob, err = jobClient.Get(ctx, jobObj.Name, metav1.GetOptions{})
			if err != nil {
				t.Fatalf("Failed to get finished Job: %v", err)
			}
			if gotJob.Status.StartTime != nil {
				t.Errorf("Expected status.startTime to remain nil, got %v", gotJob.Status.StartTime)
			}
			lastCond := tc.wantConditions[len(tc.wantConditions)-1]
			if lastCond == batchv1.JobComplete && gotJob.Status.CompletionTime == nil {
				t.Errorf("Expected status.completionTime to be set when Complete")
			}
			found := false
			for _, c := range gotJob.Status.Conditions {
				if c.Type == lastCond && c.Status == v1.ConditionTrue {
					found = true
					if c.Reason != tc.wantReason {
						t.Errorf("Condition %s reason = %q, want %q", lastCond, c.Reason, tc.wantReason)
					}
				}
			}
			if !found {
				t.Errorf("Expected condition %s=True on Job, got conditions: %+v", lastCond, gotJob.Status.Conditions)
			}
		})
	}
}

func TestSuspendJobControllerRestart(t *testing.T) {
	closeFn, restConfig, clientSet, ns := setup(t, "suspend")
	t.Cleanup(closeFn)
	ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
	t.Cleanup(cancel)

	job, err := createJobWithDefaults(ctx, clientSet, ns.Name, &batchv1.Job{
		Spec: batchv1.JobSpec{
			Parallelism: ptr.To[int32](2),
			Completions: ptr.To[int32](4),
			Suspend:     ptr.To(true),
		},
	})
	if err != nil {
		t.Fatalf("Failed to create Job: %v", err)
	}
	validateJobPodsStatus(ctx, t, clientSet, job, "", podsByStatus{
		Active:      0,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	})
}

func TestNodeSelectorUpdate(t *testing.T) {
	closeFn, restConfig, clientSet, ns := setup(t, "suspend")

	t.Cleanup(closeFn)
	ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
	t.Cleanup(cancel)

	job, err := createJobWithDefaults(ctx, clientSet, ns.Name, &batchv1.Job{Spec: batchv1.JobSpec{
		Parallelism: ptr.To[int32](1),
		Suspend:     ptr.To(true),
	}})
	if err != nil {
		t.Fatalf("Failed to create Job: %v", err)
	}
	jobName := job.Name
	jobNamespace := job.Namespace
	jobClient := clientSet.BatchV1().Jobs(jobNamespace)

	// Since MutableSchedulingDirectives is set to true, one needs
	// to wait for the suspend condition to be set reflecting that the
	// job is actually suspended.
	waitForPodsToBeActive(ctx, t, jobClient, 0, job)
	validateJobCondition(ctx, t, clientSet, job, batchv1.JobSuspended)

	// (1) set node selector in the same update.

	nodeSelector := map[string]string{"foo": "bar"}
	if _, err := updateJob(ctx, jobClient, jobName, func(j *batchv1.Job) {
		j.Spec.Template.Spec.NodeSelector = nodeSelector
		j.Spec.Suspend = ptr.To(false)
	}); err != nil {
		t.Errorf("Unexpected error: %v", err)
	}

	// (2) Check that the pod was created using the expected node selector.

	var pod *v1.Pod
	if err := wait.PollUntilContextTimeout(ctx, waitInterval, wait.ForeverTestTimeout, true, func(ctx context.Context) (bool, error) {
		pods, err := clientSet.CoreV1().Pods(jobNamespace).List(ctx, metav1.ListOptions{})
		if err != nil {
			t.Fatalf("Failed to list Job Pods: %v", err)
		}
		if len(pods.Items) == 0 {
			return false, nil
		}
		pod = &pods.Items[0]
		return true, nil
	}); err != nil || pod == nil {
		t.Fatalf("pod not found: %v", err)
	}

	// if the feature gate is enabled, then the job should now be unsuspended and
	// the pod has the node selector.
	if diff := cmp.Diff(nodeSelector, pod.Spec.NodeSelector); diff != "" {
		t.Errorf("Unexpected nodeSelector (-want,+got):\n%s", diff)
	}

	// (3) Update node selector again. It should fail since the job is unsuspended.
	_, err = updateJob(ctx, jobClient, jobName, func(j *batchv1.Job) {
		j.Spec.Template.Spec.NodeSelector = map[string]string{"foo": "baz"}
	})

	if err == nil || !strings.Contains(err.Error(), "spec.template: Invalid value") {
		t.Errorf("Expected \"spec.template: Invalid value\" error, got: %v", err)
	}

}

func TestUpdateJobPodResources(t *testing.T) {
	testCases := map[string]struct {
		enableFeatureGate bool
		suspend           bool
		updateResources   bool
		containers        []v1.Container
		expectUpdate      bool
		startThenSuspend  bool
		initialResources  *v1.ResourceRequirements
		jobName           string
	}{
		"suspended job, feature gate enabled, update resources": {
			enableFeatureGate: true,
			suspend:           true,
			updateResources:   true,
			containers: []v1.Container{{
				Name:  "test-container",
				Image: "busybox",
			}},
			expectUpdate: true,
			jobName:      "update-suspend",
		},
		"non-suspended job, feature gate enabled, update resources": {
			enableFeatureGate: true,
			suspend:           false,
			updateResources:   true,
			containers: []v1.Container{{
				Name:  "test-container",
				Image: "busybox",
			}},
			expectUpdate: false,
			jobName:      "update-fail-running",
		},
		"suspended job, feature gate disabled, update resources": {
			enableFeatureGate: false,
			suspend:           true,
			updateResources:   true,
			containers: []v1.Container{{
				Name:  "test-container",
				Image: "busybox",
			}},
			expectUpdate: false,
			jobName:      "no-update-with-feature-disabled",
		},
		"started then suspended job, feature gate enabled, update resources": {
			enableFeatureGate: true,
			suspend:           false,
			updateResources:   true,
			containers: []v1.Container{{
				Name:  "test-container",
				Image: "busybox",
			}},
			expectUpdate:     true,
			startThenSuspend: true,
			jobName:          "suspend-resume-mutate",
		},
	}

	for name, tc := range testCases {
		t.Run(name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, feature.DefaultFeatureGate, features.MutablePodResourcesForSuspendedJobs, tc.enableFeatureGate)

			closeFn, restConfig, cs, ns := setup(t, "update-job-pod-resources")
			defer closeFn()

			ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
			defer cancel()

			job := &batchv1.Job{
				ObjectMeta: metav1.ObjectMeta{
					Name:      tc.jobName,
					Namespace: ns.Name,
				},
				Spec: batchv1.JobSpec{
					Suspend:     ptr.To(tc.suspend),
					Parallelism: ptr.To[int32](1),
					Completions: ptr.To[int32](1),
					Template: v1.PodTemplateSpec{
						Spec: v1.PodSpec{
							Containers:    tc.containers,
							RestartPolicy: v1.RestartPolicyNever,
						},
					},
				},
			}

			job, err := createJobWithDefaults(ctx, cs, ns.Name, job)
			if err != nil {
				t.Fatalf("Failed to create Job: %v", err)
			}

			jobClient := cs.BatchV1().Jobs(ns.Name)

			// Handle start-then-suspend case
			if tc.startThenSuspend {
				t.Logf("Waiting for pods to be active on starting job")
				waitForPodsToBeActive(ctx, t, jobClient, 1, job)
				// Suspend the job
				_, err = updateJob(ctx, jobClient, job.Name, func(j *batchv1.Job) {
					j.Spec.Suspend = ptr.To(true)
				})
				if err != nil {
					t.Fatalf("Failed to suspend Job: %v", err)
				}
			}
			if tc.suspend || tc.startThenSuspend {
				// Wait for the job to be suspended
				waitForPodsToBeActive(ctx, t, jobClient, 0, job)
				validateJobCondition(ctx, t, cs, job, batchv1.JobSuspended)
				t.Logf("job is suspended")
			}

			if tc.updateResources {
				_, err := updateJob(ctx, jobClient, job.Name, func(j *batchv1.Job) {
					for i := range j.Spec.Template.Spec.Containers {
						j.Spec.Template.Spec.Containers[i].Resources = v1.ResourceRequirements{
							Requests: v1.ResourceList{
								v1.ResourceCPU:    resource.MustParse("200m"),
								v1.ResourceMemory: resource.MustParse("256Mi"),
							},
							Limits: v1.ResourceList{
								v1.ResourceCPU:    resource.MustParse("400m"),
								v1.ResourceMemory: resource.MustParse("512Mi"),
							},
						}
					}
				})
				if err != nil && tc.expectUpdate {
					t.Fatalf("Failed to update Job: %v", err)
				}
			}

			// Unsuspend the job if it was suspended or if it's the start-then-suspend case
			if tc.suspend || tc.startThenSuspend {
				_, err = updateJob(ctx, jobClient, job.Name, func(j *batchv1.Job) {
					j.Spec.Suspend = ptr.To(false)
				})
				if err != nil {
					t.Fatalf("Failed to unsuspend Job: %v", err)
				}
			}
			waitForPodsToBeActive(ctx, t, jobClient, 1, job)
			pods, err := getJobPods(ctx, t, cs, job, func(s v1.PodStatus) bool { return true })
			if err != nil {
				t.Fatalf("Failed to get Job pods: %v", err)
			}
			if len(pods) != 1 {
				t.Fatalf("Expected 1 pod, got %d", len(pods))
			}

			pod := pods[0]
			expectedResources := v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("200m"),
					v1.ResourceMemory: resource.MustParse("256Mi"),
				},
				Limits: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("400m"),
					v1.ResourceMemory: resource.MustParse("512Mi"),
				},
			}

			for i := range tc.containers {
				if tc.expectUpdate {
					if diff := cmp.Diff(expectedResources, pod.Spec.Containers[i].Resources); diff != "" {
						t.Errorf("Unexpected resources in pod spec for container %q (-want +got):\n%s", pod.Spec.Containers[i].Name, diff)
					}
				} else {
					if len(pod.Spec.Containers[i].Resources.Requests) > 0 ||
						len(pod.Spec.Containers[i].Resources.Limits) > 0 {
						t.Errorf("Expected no resource updates for container %q, but got: %+v", pod.Spec.Containers[i].Name, pod.Spec.Containers[i].Resources)
					}
				}
			}
		})
	}
}

// TestDelayedJobUpdateEvent tests that a Job only creates one Pod even when
// the job events are delayed. This test verfies the finishedJobStore is working
// correctly and preventing from job controller creating a new pod if the job success
// or fail event is delayed.
func TestDelayedJobUpdateEvent(t *testing.T) {
	t.Cleanup(setDurationDuringTest(&jobcontroller.DefaultJobPodFailureBackOff, fastPodFailureBackoff))
	t.Cleanup(setDurationDuringTest(&jobcontroller.SyncJobBatchPeriod, fastSyncJobBatchPeriod))
	closeFn, restConfig, clientSet, ns := setup(t, "simple")
	t.Cleanup(closeFn)
	// the transform is used to introduce a delay for the job events. Since all the object have to go through
	// transform func first before being added to the informer cache, this would serve as an indirect way to
	// introduce watch event delay.
	transformOpt := informers.WithTransform(cache.TransformFunc(func(obj interface{}) (interface{}, error) {
		_, ok := obj.(*batchv1.Job)
		if ok {
			// This will make sure pod events are processed before the job events occur.
			time.Sleep(2 * fastSyncJobBatchPeriod)
		}
		return obj, nil
	}))

	type jobStatus struct {
		succeeded int
		failed    int
		status    batchv1.JobConditionType
	}

	cases := map[string]struct {
		podReplacementPolicyEnabled bool
		job                         *batchv1.Job
		podUpdate                   func(*v1.Pod) bool
		wantStatus                  jobStatus
	}{
		"job succeeded event delayed": {
			job: &batchv1.Job{},
			podUpdate: func(p *v1.Pod) bool {
				p.Status.Phase = v1.PodSucceeded
				p.Status.ContainerStatuses = []v1.ContainerStatus{
					{
						State: v1.ContainerState{
							Terminated: &v1.ContainerStateTerminated{
								FinishedAt: metav1.Now(),
							},
						},
					},
				}
				return true
			},
			wantStatus: jobStatus{
				succeeded: 1,
				failed:    0,
				status:    batchv1.JobComplete,
			},
		},
		"job failed event delayed": {
			job: &batchv1.Job{
				Spec: batchv1.JobSpec{
					Template: v1.PodTemplateSpec{
						Spec: v1.PodSpec{
							Containers: []v1.Container{
								{
									Name:                     "main-container",
									Image:                    "foo",
									ImagePullPolicy:          v1.PullIfNotPresent,
									TerminationMessagePolicy: v1.TerminationMessageFallbackToLogsOnError,
								},
							},
						},
					},
					BackoffLimit: ptr.To[int32](0),
				},
			},
			podUpdate: func(p *v1.Pod) bool {
				p.Status = v1.PodStatus{
					Phase: v1.PodFailed,
					ContainerStatuses: []v1.ContainerStatus{
						{
							Name: "main-container",
							State: v1.ContainerState{
								Terminated: &v1.ContainerStateTerminated{
									ExitCode: 5,
								},
							},
						},
					},
				}
				return true
			},
			wantStatus: jobStatus{
				succeeded: 0,
				failed:    1,
				status:    batchv1.JobFailed,
			},
		},
	}

	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig, transformOpt)
			t.Cleanup(cancel)
			resetMetrics()

			jobObj, err := createJobWithDefaults(ctx, clientSet, ns.Name, tc.job)
			if err != nil {
				t.Fatalf("Failed to create Job: %v", err)
			}

			validateJobPodsStatus(ctx, t, clientSet, jobObj, "", podsByStatus{
				Active:      1,
				Ready:       ptr.To[int32](0),
				Terminating: ptr.To[int32](0),
			})

			if _, err := updateJobPodsStatus(ctx, clientSet, jobObj, tc.podUpdate, 1); err != nil {
				t.Fatalf("Error %q while updating pod status for Job: %v", err, jobObj.Name)
			}

			validateJobsPodsStatusOnly(ctx, t, clientSet, jobObj, "", podsByStatus{
				Failed:      tc.wantStatus.failed,
				Succeeded:   tc.wantStatus.succeeded,
				Ready:       ptr.To[int32](0),
				Terminating: ptr.To[int32](0),
			})

			validateJobCondition(ctx, t, clientSet, jobObj, tc.wantStatus.status)

			jobPods, err := getJobPods(ctx, t, clientSet, jobObj, func(ps v1.PodStatus) bool { return true })
			if err != nil {
				t.Fatalf("Error %v getting the list of pods for job %q", err, klog.KObj(jobObj))
			}
			if len(jobPods) != 1 {
				t.Errorf("Found %d Pods for the job %q, want 1", len(jobPods), klog.KObj(jobObj))
			}
		})
	}

}

// TestMutableSchedulingDirectivesForSuspendedJobs verifies that scheduling directives
// can be mutated when the feature is enabled for a suspended JOb.
func TestMutableSchedulingDirectivesForSuspendedJobs(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, feature.DefaultFeatureGate, features.MutableSchedulingDirectivesForSuspendedJobs, true)

	closeFn, restConfig, clientSet, ns := setup(t, "mutable-scheduling-directives-for-suspended-jobs")
	t.Cleanup(closeFn)
	ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
	t.Cleanup(cancel)

	job, err := createJobWithDefaults(ctx, clientSet, ns.Name, &batchv1.Job{
		Spec: batchv1.JobSpec{
			Parallelism: ptr.To[int32](1),
			Completions: ptr.To[int32](2),
			Suspend:     ptr.To(false),
		},
	})
	if err != nil {
		t.Fatalf("Failed to create Job: %v", err)
	}

	// await for the Job to be running and the status.startTime set
	validateJobsPodsStatusOnly(ctx, t, clientSet, job, "", podsByStatus{
		Active:      1,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	})

	job, err = clientSet.BatchV1().Jobs(ns.Name).Get(ctx, job.Name, metav1.GetOptions{})
	if err != nil {
		t.Fatalf("Failed to get Job: %v", err)
	}
	if job.Status.StartTime == nil {
		t.Fatalf("Job startTime was not set")
	}

	// verify an update to an unsuspended Job would fail
	jobCopy := job.DeepCopy()
	jobCopy.Spec.Template.Spec.NodeSelector = map[string]string{
		"key": "value",
	}

	_, err = clientSet.BatchV1().Jobs(job.Namespace).Update(ctx, jobCopy, metav1.UpdateOptions{})
	if err == nil {
		t.Fatalf("update of scheduling directives succeeded for unsuspended job %s", klog.KObj(jobCopy))
	}

	// suspend the Job
	job.Spec.Suspend = ptr.To(true)
	job, err = clientSet.BatchV1().Jobs(ns.Name).Update(ctx, job, metav1.UpdateOptions{})
	if err != nil {
		t.Fatalf("Failed to suspend Job: %v", err)
	}

	// await for the Job to have no active Pods and have the JobSuspended condition
	validateJobsPodsStatusOnly(ctx, t, clientSet, job, "", podsByStatus{
		Active:      0,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	})

	job, err = clientSet.BatchV1().Jobs(ns.Name).Get(ctx, job.Name, metav1.GetOptions{})
	if err != nil {
		t.Fatalf("Failed to get Job: %v", err)
	}

	if job.Status.StartTime != nil {
		t.Fatalf("Job startTime was not cleaned")
	}

	if getJobConditionStatus(ctx, job, batchv1.JobSuspended) != v1.ConditionTrue {
		t.Fatalf("JobSuspended condition was not set to True")
	}

	// since the Job is suspended the update is now accepted
	job.Spec.Template.Spec.NodeSelector = map[string]string{
		"key": "value",
	}

	job, err = clientSet.BatchV1().Jobs(job.Namespace).Update(ctx, job, metav1.UpdateOptions{})
	if err != nil {
		t.Fatalf("update of scheduling directives failed for suspended job %s", klog.KObj(job))
	}

	// resume the Job again and the Pods get created
	job.Spec.Suspend = ptr.To(false)
	job, err = clientSet.BatchV1().Jobs(ns.Name).Update(ctx, job, metav1.UpdateOptions{})
	if err != nil {
		t.Fatalf("Failed to resume Job: %v", err)
	}

	// await for the Job to be running again and assert on the status
	validateJobsPodsStatusOnly(ctx, t, clientSet, job, "", podsByStatus{
		Active:      1,
		Ready:       ptr.To[int32](0),
		Terminating: ptr.To[int32](0),
	})

	job, err = clientSet.BatchV1().Jobs(ns.Name).Get(ctx, job.Name, metav1.GetOptions{})
	if err != nil {
		t.Fatalf("Failed to get Job: %v", err)
	}

	if getJobConditionStatus(ctx, job, batchv1.JobSuspended) != v1.ConditionFalse {
		t.Error("JobSuspended condition was not set to False")
	}

	if job.Status.StartTime == nil {
		t.Error("Job startTime was not set after resume")
	}
}

// TestMutableSchedulingDirectivesForSuspendedJobsNotYetStarted verifies that
// scheduling directives can be mutated on a suspended Job that has never started,
// even before the JobSuspended condition is set by the job controller.
func TestMutableSchedulingDirectivesForSuspendedJobsNotYetStarted(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, feature.DefaultFeatureGate, features.MutableSchedulingDirectivesForSuspendedJobs, true)

	closeFn, _, clientSet, ns := setup(t, "mutable-scheduling-directives-not-started")
	t.Cleanup(closeFn)
	// No job controller: its status write sets the JobSuspended condition and conflicts with the update below.
	_, ctx := ktesting.NewTestContext(t)

	// Create a suspended Job.
	job, err := createJobWithDefaults(ctx, clientSet, ns.Name, &batchv1.Job{
		Spec: batchv1.JobSpec{
			Parallelism: ptr.To[int32](1),
			Completions: ptr.To[int32](1),
			Suspend:     ptr.To(true),
		},
	})
	if err != nil {
		t.Fatalf("Failed to create Job: %v", err)
	}

	// Immediately update the nodeSelector without waiting for the JobSuspended
	// condition to be set. This simulates external controllers (e.g. MultiKueue)
	// that inject scheduling directives right after creating a suspended Job.
	nodeSelector := map[string]string{"foo": "bar"}
	job.Spec.Template.Spec.NodeSelector = nodeSelector
	_, err = clientSet.BatchV1().Jobs(ns.Name).Update(ctx, job, metav1.UpdateOptions{})
	if err != nil {
		t.Fatalf("Failed to update scheduling directives on suspended Job that was never started: %v", err)
	}
}

// TestMutablePodResourcesForSuspendedJobsNotYetStarted verifies that
// pod resources can be mutated on a suspended Job that has never started,
// even before the JobSuspended condition is set by the job controller.
func TestMutablePodResourcesForSuspendedJobsNotYetStarted(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, feature.DefaultFeatureGate, features.MutablePodResourcesForSuspendedJobs, true)

	closeFn, _, clientSet, ns := setup(t, "mutable-pod-resources-not-started")
	t.Cleanup(closeFn)
	// No job controller: its status write sets the JobSuspended condition and conflicts with the update below.
	_, ctx := ktesting.NewTestContext(t)

	// Create a suspended Job.
	job, err := createJobWithDefaults(ctx, clientSet, ns.Name, &batchv1.Job{
		Spec: batchv1.JobSpec{
			Parallelism: ptr.To[int32](1),
			Completions: ptr.To[int32](1),
			Suspend:     ptr.To(true),
		},
	})
	if err != nil {
		t.Fatalf("Failed to create Job: %v", err)
	}

	// Immediately update the pod resources without waiting for the JobSuspended
	// condition to be set. This simulates external controllers (e.g. MultiKueue)
	// that inject resource requirements right after creating a suspended Job.
	wantResources := v1.ResourceRequirements{
		Requests: v1.ResourceList{
			v1.ResourceCPU:    resource.MustParse("200m"),
			v1.ResourceMemory: resource.MustParse("256Mi"),
		},
	}
	job.Spec.Template.Spec.Containers[0].Resources = wantResources
	_, err = clientSet.BatchV1().Jobs(ns.Name).Update(ctx, job, metav1.UpdateOptions{})
	if err != nil {
		t.Fatalf("Failed to update pod resources on suspended Job that was never started: %v", err)
	}
}

type podsByStatus struct {
	Active      int
	Ready       *int32
	Failed      int
	Succeeded   int
	Terminating *int32
}

func validateJobsPodsStatusOnly(ctx context.Context, t testing.TB, clientSet clientset.Interface, jobObj *batchv1.Job, statusType string, desired podsByStatus) {
	t.Helper()
	validateJobsPodsStatusOnlyWithTimeout(ctx, t, clientSet, jobObj, statusType, desired, wait.ForeverTestTimeout)
}

func validateJobsPodsStatusOnlyWithTimeout(ctx context.Context, t testing.TB, clientSet clientset.Interface, jobObj *batchv1.Job, statusType string, desired podsByStatus, timeout time.Duration) {
	t.Helper()
	var actualCounts podsByStatus
	if err := wait.PollUntilContextTimeout(ctx, waitInterval, timeout, true, func(ctx context.Context) (bool, error) {
		updatedJob, err := clientSet.BatchV1().Jobs(jobObj.Namespace).Get(ctx, jobObj.Name, metav1.GetOptions{})
		if err != nil {
			t.Logf("Failed to get updated Job: %v", err)
			return false, nil
		}
		actualCounts = podsByStatus{
			Active:      int(updatedJob.Status.Active),
			Ready:       updatedJob.Status.Ready,
			Succeeded:   int(updatedJob.Status.Succeeded),
			Failed:      int(updatedJob.Status.Failed),
			Terminating: updatedJob.Status.Terminating,
		}
		return cmp.Equal(actualCounts, desired), nil
	}); err != nil {
		diff := cmp.Diff(desired, actualCounts)
		t.Errorf("Waiting for Job %s Status: %v\nPods (-want,+got):\n%s", statusType, err, diff)
	}
}

func validateJobStatus(ctx context.Context, t testing.TB, clientSet clientset.Interface, jobObj *batchv1.Job, statusType string, wantStatus batchv1.JobStatus) {
	t.Helper()
	diff := ""
	if err := wait.PollUntilContextTimeout(ctx, waitInterval, wait.ForeverTestTimeout, true, func(ctx context.Context) (bool, error) {
		gotJob, err := clientSet.BatchV1().Jobs(jobObj.Namespace).Get(ctx, jobObj.Name, metav1.GetOptions{})
		if err != nil {
			t.Fatalf("Failed to get updated Job: %v, last status diff (-want,+got):\n%s", err, diff)
		}
		diff = cmp.Diff(wantStatus, gotJob.Status,
			cmpopts.EquateEmpty(),
			cmpopts.IgnoreFields(batchv1.JobStatus{}, "StartTime", "UncountedTerminatedPods", "CompletionTime"),
			cmpopts.IgnoreFields(batchv1.JobCondition{}, "LastProbeTime", "LastTransitionTime", "Message"),
		)
		return diff == "", nil
	}); err != nil {
		t.Fatalf("Waiting for Job %s Status: %v\n, Status diff (-want,+got):\n%s", statusType, err, diff)
	}
}

func validateJobPodsStatus(ctx context.Context, t testing.TB, clientSet clientset.Interface, jobObj *batchv1.Job, statusType string, desired podsByStatus) {
	t.Helper()
	validateJobsPodsStatusOnly(ctx, t, clientSet, jobObj, statusType, desired)
	var active []*v1.Pod
	if err := wait.PollUntilContextTimeout(ctx, waitInterval, time.Second*5, true, func(ctx context.Context) (bool, error) {
		pods, err := clientSet.CoreV1().Pods(jobObj.Namespace).List(ctx, metav1.ListOptions{})
		if err != nil {
			t.Fatalf("Failed to list Job Pods: %v", err)
		}
		active = nil
		for _, pod := range pods.Items {
			phase := pod.Status.Phase
			if metav1.IsControlledBy(&pod, jobObj) && (phase == v1.PodPending || phase == v1.PodRunning) {
				p := pod
				active = append(active, &p)
			}
		}
		return len(active) == desired.Active, nil
	}); err != nil {
		if len(active) != desired.Active {
			t.Errorf("Found %d active Pods, want %d", len(active), desired.Active)
		}
	}
	for _, p := range active {
		if !hasJobTrackingFinalizer(p) {
			t.Errorf("Active pod %s doesn't have tracking finalizer", p.Name)
		}
	}
}

func getJobPods(ctx context.Context, t *testing.T, clientSet clientset.Interface, jobObj *batchv1.Job, filter func(v1.PodStatus) bool) ([]*v1.Pod, error) {
	t.Helper()
	allPods, err := clientSet.CoreV1().Pods(jobObj.Namespace).List(ctx, metav1.ListOptions{})
	if err != nil {
		return nil, err
	}
	jobPods := make([]*v1.Pod, 0)
	for _, pod := range allPods.Items {
		if metav1.IsControlledBy(&pod, jobObj) && filter(pod.Status) {
			p := pod
			jobPods = append(jobPods, &p)
		}
	}
	return jobPods, nil
}

func validateFinishedPodsNoFinalizer(ctx context.Context, t *testing.T, clientSet clientset.Interface, jobObj *batchv1.Job) {
	t.Helper()
	pods, err := clientSet.CoreV1().Pods(jobObj.Namespace).List(ctx, metav1.ListOptions{})
	if err != nil {
		t.Fatalf("Failed to list Job Pods: %v", err)
	}
	for _, pod := range pods.Items {
		phase := pod.Status.Phase
		if metav1.IsControlledBy(&pod, jobObj) && (phase == v1.PodPending || phase == v1.PodRunning) && hasJobTrackingFinalizer(&pod) {
			t.Errorf("Finished pod %s still has a tracking finalizer", pod.Name)
		}
	}
}

// validateIndexedJobPods validates indexes and hostname of
// active and completed Pods of an Indexed Job.
// Call after validateJobPodsStatus
func validateIndexedJobPods(ctx context.Context, t *testing.T, clientSet clientset.Interface, jobObj *batchv1.Job, wantActive sets.Set[int], gotCompleted string, wantFailed *string) {
	t.Helper()
	updatedJob, err := clientSet.BatchV1().Jobs(jobObj.Namespace).Get(ctx, jobObj.Name, metav1.GetOptions{})
	if err != nil {
		t.Fatalf("Failed to get updated Job: %v", err)
	}
	if updatedJob.Status.CompletedIndexes != gotCompleted {
		t.Errorf("Got completed indexes %q, want %q", updatedJob.Status.CompletedIndexes, gotCompleted)
	}
	if diff := cmp.Diff(wantFailed, updatedJob.Status.FailedIndexes); diff != "" {
		t.Errorf("Got unexpected failed indexes: %s", diff)
	}
	pods, err := clientSet.CoreV1().Pods(jobObj.Namespace).List(ctx, metav1.ListOptions{})
	if err != nil {
		t.Fatalf("Failed to list Job Pods: %v", err)
	}
	gotActive := sets.New[int]()
	for _, pod := range pods.Items {
		if metav1.IsControlledBy(&pod, jobObj) {
			if pod.Status.Phase == v1.PodPending || pod.Status.Phase == v1.PodRunning {
				annotationIx, err := getCompletionIndex(pod.Annotations)
				if err != nil {
					t.Errorf("Failed getting completion index in annotations for pod %s: %v", pod.Name, err)
				}
				labelIx, err := getCompletionIndex(pod.Labels)
				if err != nil {
					t.Errorf("Failed getting completion index in labels for pod %s: %v", pod.Name, err)
				}
				if annotationIx != labelIx {
					t.Errorf("Mismatch in value of annotation index: %v and label index: %v", labelIx,
						annotationIx)
				}
				gotActive.Insert(labelIx)
				expectedName := fmt.Sprintf("%s-%d", jobObj.Name, labelIx)
				if diff := cmp.Equal(expectedName, pod.Spec.Hostname); !diff {
					t.Errorf("Got pod hostname %s, want %s", pod.Spec.Hostname, expectedName)
				}
			}
		}
	}
	if wantActive == nil {
		wantActive = sets.New[int]()
	}
	if diff := cmp.Diff(sets.List(wantActive), sets.List(gotActive)); diff != "" {
		t.Errorf("Unexpected active indexes (-want,+got):\n%s", diff)
	}
}

func waitForEvent(ctx context.Context, events watch.Interface, uid types.UID, reason string) error {
	if reason == "" {
		return nil
	}
	return wait.PollUntilContextTimeout(ctx, waitInterval, wait.ForeverTestTimeout, true, func(ctx context.Context) (bool, error) {
		for {
			var ev watch.Event
			select {
			case ev = <-events.ResultChan():
			default:
				return false, nil
			}
			e, ok := ev.Object.(*eventsv1.Event)
			if !ok {
				continue
			}
			ctrl := "job-controller"
			if (e.ReportingController == ctrl || e.DeprecatedSource.Component == ctrl) && e.Reason == reason && e.Regarding.UID == uid {
				return true, nil
			}
		}
	})
}

func getJobConditionStatus(ctx context.Context, job *batchv1.Job, cType batchv1.JobConditionType) v1.ConditionStatus {
	for _, cond := range job.Status.Conditions {
		if cond.Type == cType {
			return cond.Status
		}
	}
	return ""
}

func validateJobFailed(ctx context.Context, t *testing.T, clientSet clientset.Interface, jobObj *batchv1.Job) {
	t.Helper()
	validateJobCondition(ctx, t, clientSet, jobObj, batchv1.JobFailed)
}

func validateJobComplete(ctx context.Context, t testing.TB, clientSet clientset.Interface, jobObj *batchv1.Job) {
	t.Helper()
	validateJobCondition(ctx, t, clientSet, jobObj, batchv1.JobComplete)
}

func validateJobCondition(ctx context.Context, t testing.TB, clientSet clientset.Interface, jobObj *batchv1.Job, cond batchv1.JobConditionType) {
	t.Helper()
	if err := wait.PollUntilContextTimeout(ctx, waitInterval, wait.ForeverTestTimeout, true, func(ctx context.Context) (bool, error) {
		j, err := clientSet.BatchV1().Jobs(jobObj.Namespace).Get(ctx, jobObj.Name, metav1.GetOptions{})
		if err != nil {
			t.Fatalf("Failed to obtain updated Job: %v", err)
		}
		return getJobConditionStatus(ctx, j, cond) == v1.ConditionTrue, nil
	}); err != nil {
		t.Errorf("Waiting for Job to have condition %s: %v", cond, err)
	}
}

func setJobPodsPhase(ctx context.Context, clientSet clientset.Interface, jobObj *batchv1.Job, phase v1.PodPhase, cnt int) (int, error) {
	op := func(p *v1.Pod) bool {
		p.Status.Phase = phase
		if phase == v1.PodFailed || phase == v1.PodSucceeded {
			p.Status.ContainerStatuses = []v1.ContainerStatus{
				{
					State: v1.ContainerState{
						Terminated: &v1.ContainerStateTerminated{
							FinishedAt: metav1.Now(),
						},
					},
				},
			}
		}
		return true
	}
	return updateJobPodsStatus(ctx, clientSet, jobObj, op, cnt)
}

func setJobPodsReady(ctx context.Context, clientSet clientset.Interface, jobObj *batchv1.Job, cnt int) (int, error) {
	op := func(p *v1.Pod) bool {
		if podutil.IsPodReady(p) {
			return false
		}
		p.Status.Conditions = append(p.Status.Conditions, v1.PodCondition{
			Type:   v1.PodReady,
			Status: v1.ConditionTrue,
		})
		return true
	}
	return updateJobPodsStatus(ctx, clientSet, jobObj, op, cnt)
}

func updateJobPodsStatus(ctx context.Context, clientSet clientset.Interface, jobObj *batchv1.Job, op func(*v1.Pod) bool, cnt int) (int, error) {
	pods, err := clientSet.CoreV1().Pods(jobObj.Namespace).List(ctx, metav1.ListOptions{})
	if err != nil {
		return 0, fmt.Errorf("listing Job Pods: %w", err)
	}
	updates := make([]v1.Pod, 0, cnt)
	for _, pod := range pods.Items {
		if len(updates) == cnt {
			break
		}
		if p := pod.Status.Phase; metav1.IsControlledBy(&pod, jobObj) && p != v1.PodFailed && p != v1.PodSucceeded {
			if !op(&pod) {
				continue
			}
			updates = append(updates, pod)
		}
	}
	successful, err := updatePodStatuses(ctx, clientSet, updates)
	if successful != cnt {
		return successful, fmt.Errorf("couldn't set phase on %d Job pods", cnt-successful)
	}
	return successful, err
}

func updatePodStatuses(ctx context.Context, clientSet clientset.Interface, updates []v1.Pod) (int, error) {
	wg := sync.WaitGroup{}
	wg.Add(len(updates))
	errCh := make(chan error, len(updates))
	var updated atomic.Int32

	for _, pod := range updates {
		go func() {
			_, err := clientSet.CoreV1().Pods(pod.Namespace).UpdateStatus(ctx, &pod, metav1.UpdateOptions{})
			if err != nil {
				errCh <- err
			} else {
				updated.Add(1)
			}
			wg.Done()
		}()
	}
	wg.Wait()

	select {
	case err := <-errCh:
		return int(updated.Load()), fmt.Errorf("updating Pod status: %w", err)
	default:
	}
	return int(updated.Load()), nil
}

func setJobPhaseForIndex(ctx context.Context, clientSet clientset.Interface, jobObj *batchv1.Job, phase v1.PodPhase, ix int) error {
	pods, err := clientSet.CoreV1().Pods(jobObj.Namespace).List(ctx, metav1.ListOptions{})
	if err != nil {
		return fmt.Errorf("listing Job Pods: %w", err)
	}
	for _, pod := range pods.Items {
		if p := pod.Status.Phase; !metav1.IsControlledBy(&pod, jobObj) || p == v1.PodFailed || p == v1.PodSucceeded {
			continue
		}
		if pix, err := getCompletionIndex(pod.Annotations); err == nil && pix == ix {
			pod.Status.Phase = phase
			if phase == v1.PodFailed || phase == v1.PodSucceeded {
				pod.Status.ContainerStatuses = []v1.ContainerStatus{
					{
						State: v1.ContainerState{
							Terminated: &v1.ContainerStateTerminated{
								FinishedAt: metav1.Now(),
							},
						},
					},
				}
			}
			_, err := clientSet.CoreV1().Pods(pod.Namespace).UpdateStatus(ctx, &pod, metav1.UpdateOptions{})
			if err != nil {
				return fmt.Errorf("updating pod %s status: %w", pod.Name, err)
			}
			return nil
		}
	}
	return errors.New("no pod matching index found")
}

func getActivePodForIndex(ctx context.Context, clientSet clientset.Interface, jobObj *batchv1.Job, ix int) (*v1.Pod, error) {
	return getJobPodForIndex(ctx, clientSet, jobObj, ix, func(p *v1.Pod) bool {
		return !podutil.IsPodTerminal(p)
	})
}

func getJobPodForIndex(ctx context.Context, clientSet clientset.Interface, jobObj *batchv1.Job, ix int, filter func(*v1.Pod) bool) (*v1.Pod, error) {
	pods, err := getJobPodsForIndex(ctx, clientSet, jobObj, ix, filter)
	if err != nil {
		return nil, err
	}
	if len(pods) == 0 {
		return nil, fmt.Errorf("Pod not found for index: %v", ix)
	}
	return pods[0], nil
}

func getJobPodsForIndex(ctx context.Context, clientSet clientset.Interface, jobObj *batchv1.Job, ix int, filter func(*v1.Pod) bool) ([]*v1.Pod, error) {
	pods, err := clientSet.CoreV1().Pods(jobObj.Namespace).List(ctx, metav1.ListOptions{})
	if err != nil {
		return nil, fmt.Errorf("listing Job Pods: %w", err)
	}
	var result []*v1.Pod
	for _, pod := range pods.Items {
		if !metav1.IsControlledBy(&pod, jobObj) {
			continue
		}
		if !filter(&pod) {
			continue
		}
		if pix, err := getCompletionIndex(pod.Annotations); err == nil && pix == ix {
			result = append(result, &pod)
		}
	}
	return result, nil
}

func getCompletionIndex(lookupMap map[string]string) (int, error) {
	v, ok := lookupMap[batchv1.JobCompletionIndexAnnotation]
	if !ok {
		return 0, fmt.Errorf("key %s not found in lookup Map", batchv1.JobCompletionIndexAnnotation)
	}
	return strconv.Atoi(v)
}

func createJobWithDefaults(ctx context.Context, clientSet clientset.Interface, ns string, jobObj *batchv1.Job) (*batchv1.Job, error) {
	if jobObj.Name == "" {
		jobObj.GenerateName = "test-job"
	}
	if len(jobObj.Spec.Template.Spec.Containers) == 0 {
		jobObj.Spec.Template.Spec.Containers = []v1.Container{
			{Name: "foo", Image: "bar"},
		}
	}
	if jobObj.Spec.Template.Spec.RestartPolicy == "" {
		jobObj.Spec.Template.Spec.RestartPolicy = v1.RestartPolicyNever
	}
	return clientSet.BatchV1().Jobs(ns).Create(ctx, jobObj, metav1.CreateOptions{})
}

func setup(t testing.TB, nsBaseName string) (framework.TearDownFunc, *restclient.Config, clientset.Interface, *v1.Namespace) {
	// Disable ServiceAccount admission plugin as we don't have serviceaccount controller running.
	flags := framework.DefaultTestServerFlags()
	if feature.DefaultFeatureGate.Enabled(features.GenericWorkload) {
		flags = append(flags, "--runtime-config=scheduling.k8s.io/v1beta1=true")
	}
	server := kubeapiservertesting.StartTestServerOrDie(t, nil, flags, framework.SharedEtcd())

	config := restclient.CopyConfig(server.ClientConfig)
	config.QPS = restConfigQPS
	config.Burst = restConfigBurst
	config.Timeout = 0
	clientSet, err := clientset.NewForConfig(config)
	if err != nil {
		t.Fatalf("Error creating clientset: %v", err)
	}

	ns := framework.CreateNamespaceOrDie(clientSet, nsBaseName, t)
	closeFn := func() {
		framework.DeleteNamespaceOrDie(clientSet, ns, t)
		server.TearDownFn()
	}
	return closeFn, config, clientSet, ns
}

func startJobControllerAndWaitForCaches(tb testing.TB, restConfig *restclient.Config, options ...informers.SharedInformerOption) (context.Context, context.CancelFunc) {
	tb.Helper()
	informerSet := informers.NewSharedInformerFactoryWithOptions(clientset.NewForConfigOrDie(restclient.AddUserAgent(restConfig, "job-informers")), 0, options...)
	jc, ctx, cancel := createJobControllerWithSharedInformers(tb, restConfig, informerSet)
	if feature.DefaultFeatureGate.Enabled(features.GenericWorkload) {
		// The PodGroupProtection admission plugin adds a finalizer to every
		// PodGroup, so a deleted PodGroup only goes away while this controller runs.
		pgc, err := podgroupprotection.NewPodGroupProtectionController(klog.FromContext(ctx),
			informerSet.Scheduling().V1beta1().PodGroups(),
			informerSet.Scheduling().V1beta1().CompositePodGroups(),
			informerSet.Core().V1().Pods(),
			clientset.NewForConfigOrDie(restclient.AddUserAgent(restConfig, "podgroup-protection")),
			feature.DefaultFeatureGate.Enabled(features.CompositePodGroup))
		if err != nil {
			tb.Fatalf("Error creating PodGroup protection controller: %v", err)
		}
		go pgc.Run(ctx, 1)
	}
	informerSet.Start(ctx.Done())
	go jc.Run(ctx, 1)

	// since this method starts the controller in a separate goroutine
	// and the tests don't check /readyz there is no way
	// the tests can tell it is safe to call the server and requests won't be rejected
	// thus we wait until caches have synced
	informerSet.WaitForCacheSync(ctx.Done())
	return ctx, cancel
}

func resetMetrics() {
	metrics.TerminatedPodsTrackingFinalizerTotal.Reset()
	metrics.JobFinishedNum.Reset()
	metrics.JobPodsFinished.Reset()
	metrics.PodFailuresHandledByFailurePolicy.Reset()
	metrics.JobFinishedIndexesTotal.Reset()
	metrics.JobPodsCreationTotal.Reset()
	metrics.JobByExternalControllerTotal.Reset()
}

func createJobControllerWithSharedInformers(tb testing.TB, restConfig *restclient.Config, informerSet informers.SharedInformerFactory) (*jobcontroller.Controller, context.Context, context.CancelFunc) {
	tb.Helper()
	clientSet := clientset.NewForConfigOrDie(restclient.AddUserAgent(restConfig, "job-controller"))
	_, ctx := ktesting.NewTestContext(tb)
	ctx, cancel := context.WithCancel(ctx)

	var jc *jobcontroller.Controller
	var err error
	if feature.DefaultFeatureGate.Enabled(features.WorkloadWithJob) {
		jc, err = jobcontroller.NewController(ctx, clientSet, informerSet.Core().V1().Pods(), informerSet.Batch().V1().Jobs(),
			informerSet.Scheduling().V1beta1().Workloads(),
			informerSet.Scheduling().V1beta1().PodGroups())
	} else {
		jc, err = jobcontroller.NewController(ctx, clientSet, informerSet.Core().V1().Pods(), informerSet.Batch().V1().Jobs(), nil, nil)
	}
	if err != nil {
		tb.Fatalf("Error creating Job controller: %v", err)
	}
	return jc, ctx, cancel
}

func hasJobTrackingFinalizer(obj metav1.Object) bool {
	for _, fin := range obj.GetFinalizers() {
		if fin == batchv1.JobTrackingFinalizer {
			return true
		}
	}
	return false
}

func setDuringTest(val *int, newVal int) func() {
	origVal := *val
	*val = newVal
	return func() {
		*val = origVal
	}
}

func setDurationDuringTest(val *time.Duration, newVal time.Duration) func() {
	origVal := *val
	*val = newVal
	return func() {
		*val = origVal
	}
}

func updateJob(ctx context.Context, jobClient typedv1.JobInterface, jobName string, updateFunc func(*batchv1.Job)) (*batchv1.Job, error) {
	var job *batchv1.Job
	err := retry.RetryOnConflict(retry.DefaultBackoff, func() error {
		newJob, err := jobClient.Get(ctx, jobName, metav1.GetOptions{})
		if err != nil {
			return err
		}
		updateFunc(newJob)
		job, err = jobClient.Update(ctx, newJob, metav1.UpdateOptions{})
		return err
	})
	return job, err
}

func waitForPodsToBeActive(ctx context.Context, t *testing.T, jobClient typedv1.JobInterface, podCount int32, jobObj *batchv1.Job) {
	t.Helper()
	err := wait.PollUntilContextTimeout(ctx, 5*time.Millisecond, wait.ForeverTestTimeout, true, func(context.Context) (done bool, err error) {
		job, err := jobClient.Get(ctx, jobObj.Name, metav1.GetOptions{})
		if err != nil {
			return false, err
		}
		return job.Status.Active == podCount, nil
	})
	if err != nil {
		t.Fatalf("Error waiting for Job pods to become active: %v", err)
	}
}

// waitForWorkload waits for a Workload owned by the given Job to appear
// (expectAbsent=false) or to not exist (expectAbsent=true).
func waitForWorkload(ctx context.Context, t *testing.T, clientSet clientset.Interface, job *batchv1.Job, expectAbsent bool, timeout time.Duration) *schedulingv1beta1.Workload {
	t.Helper()
	var workload *schedulingv1beta1.Workload
	err := wait.PollUntilContextTimeout(ctx, waitInterval, timeout, true, func(ctx context.Context) (bool, error) {
		workloads, listErr := clientSet.SchedulingV1beta1().Workloads(job.Namespace).List(ctx, metav1.ListOptions{})
		if listErr != nil {
			return false, listErr
		}
		for i := range workloads.Items {
			for _, ref := range workloads.Items[i].OwnerReferences {
				if ref.UID == job.UID && ref.Kind == "Job" {
					if expectAbsent {
						return false, nil
					}
					workload = &workloads.Items[i]
					return true, nil
				}
			}
		}
		return expectAbsent, nil
	})
	if err != nil {
		t.Fatalf("Timed out waiting for Workload owned by Job %q (expectAbsent=%v): %v", job.Name, expectAbsent, err)
	}
	return workload
}

// waitForPodGroup waits for a PodGroup owned by the given Job to appear
// (expectAbsent=false) or to not exist (expectAbsent=true).
func waitForPodGroup(ctx context.Context, t *testing.T, clientSet clientset.Interface, job *batchv1.Job, expectAbsent bool, timeout time.Duration) *schedulingv1beta1.PodGroup {
	t.Helper()
	var podGroup *schedulingv1beta1.PodGroup
	err := wait.PollUntilContextTimeout(ctx, waitInterval, timeout, true, func(ctx context.Context) (bool, error) {
		podGroups, listErr := clientSet.SchedulingV1beta1().PodGroups(job.Namespace).List(ctx, metav1.ListOptions{})
		if listErr != nil {
			return false, listErr
		}
		for i := range podGroups.Items {
			for _, ref := range podGroups.Items[i].OwnerReferences {
				if ref.UID == job.UID && ref.Kind == "Job" {
					if expectAbsent {
						return false, nil
					}
					podGroup = &podGroups.Items[i]
					return true, nil
				}
			}
		}
		return expectAbsent, nil
	})
	if err != nil {
		t.Fatalf("Timed out waiting for PodGroup owned by Job %q (expectAbsent=%v): %v", job.Name, expectAbsent, err)
	}
	return podGroup
}

func waitForSchedulingBlocked(ctx context.Context, t *testing.T, clientSet clientset.Interface, job *batchv1.Job, status v1.ConditionStatus, reason string) {
	t.Helper()
	var lastConditions []batchv1.JobCondition
	if err := wait.PollUntilContextTimeout(ctx, waitInterval, wait.ForeverTestTimeout, true, func(ctx context.Context) (bool, error) {
		j, err := clientSet.BatchV1().Jobs(job.Namespace).Get(ctx, job.Name, metav1.GetOptions{})
		if err != nil {
			return false, err
		}
		lastConditions = j.Status.Conditions
		for _, c := range j.Status.Conditions {
			if c.Type == batchv1.JobSchedulingBlocked {
				return c.Status == status && c.Reason == reason, nil
			}
		}
		return false, nil
	}); err != nil {
		t.Fatalf("Timed out waiting for Job %s SchedulingBlocked=%s with reason %q: %v; last observed conditions: %+v",
			job.Name, status, reason, err, lastConditions)
	}
}

func deletePods(ctx context.Context, t *testing.T, clientSet clientset.Interface, namespace string) {
	t.Helper()
	err := clientSet.CoreV1().Pods(namespace).DeleteCollection(ctx,
		metav1.DeleteOptions{},
		metav1.ListOptions{
			Limit: 1000,
		})
	if err != nil {
		t.Fatalf("Failed to cleanup Pods: %v", err)
	}
}

func removePodsFinalizers(ctx context.Context, clientSet clientset.Interface, namespace string, finalizersNames []string) error {
	pods, err := clientSet.CoreV1().Pods(namespace).List(ctx, metav1.ListOptions{})
	if err != nil {
		return err
	}

	finalizersSet := sets.New(finalizersNames...)
	return updatePod(ctx, clientSet, pods.Items, func(pod *v1.Pod) {
		podFinalizers := []string{}
		for _, podFinalizer := range pod.Finalizers {
			if _, found := finalizersSet[podFinalizer]; !found {
				podFinalizers = append(podFinalizers, podFinalizer)
			}
		}
		pod.Finalizers = podFinalizers
	})
}

func updatePod(ctx context.Context, clientSet clientset.Interface, pods []v1.Pod, updateFunc func(*v1.Pod)) error {
	for _, val := range pods {
		if err := retry.RetryOnConflict(retry.DefaultBackoff, func() error {
			newPod, err := clientSet.CoreV1().Pods(val.Namespace).Get(ctx, val.Name, metav1.GetOptions{})
			if err != nil {
				return err
			}
			updateFunc(newPod)
			_, err = clientSet.CoreV1().Pods(val.Namespace).Update(ctx, newPod, metav1.UpdateOptions{})
			return err
		}); err != nil {
			return err
		}
	}
	return nil
}

func failTerminatingPods(ctx context.Context, t *testing.T, clientSet clientset.Interface, namespace string) {
	t.Helper()
	pods, err := clientSet.CoreV1().Pods(namespace).List(ctx, metav1.ListOptions{})
	if err != nil {
		t.Fatalf("Failed to list pods: %v", err)
	}
	var terminatingPods []v1.Pod
	for _, pod := range pods.Items {
		if pod.DeletionTimestamp != nil {
			pod.Status.Phase = v1.PodFailed
			terminatingPods = append(terminatingPods, pod)
		}
	}
	_, err = updatePodStatuses(ctx, clientSet, terminatingPods)
	if err != nil {
		t.Fatalf("Failed to update pod statuses: %v", err)
	}
}

// TestMutablePodResourcesWithPodReplacementPolicyFailed tests that when a job with
// PodReplacementPolicy=Failed is suspended and pods are terminating, resource updates
// can be made to the job but new pods are only created after terminating pods are removed.
// The new pods should have the updated resources.
func TestMutablePodResourcesWithPodReplacementPolicyFailed(t *testing.T) {
	const blockDeletionFinalizerForTest string = "fake.example.com/blockDeletion"

	// Enable MutablePodResourcesForSuspendedJobs feature gate
	featuregatetesting.SetFeatureGateDuringTest(t, feature.DefaultFeatureGate, features.MutablePodResourcesForSuspendedJobs, true)

	closeFn, restConfig, cs, ns := setup(t, "mutable-resources-pod-replacement")
	defer closeFn()

	ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
	defer cancel()

	// Create a job with PodReplacementPolicy=Failed and a finalizer to block pod deletion
	job := &batchv1.Job{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "test-job",
			Namespace: ns.Name,
		},
		Spec: batchv1.JobSpec{
			Parallelism:          ptr.To[int32](2),
			Completions:          ptr.To[int32](2),
			PodReplacementPolicy: ptr.To(batchv1.Failed),
			Template: v1.PodTemplateSpec{
				ObjectMeta: metav1.ObjectMeta{
					Finalizers: []string{blockDeletionFinalizerForTest},
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{{
						Name:  "test-container",
						Image: "busybox",
						Resources: v1.ResourceRequirements{
							Requests: v1.ResourceList{
								v1.ResourceCPU:    resource.MustParse("100m"),
								v1.ResourceMemory: resource.MustParse("128Mi"),
							},
							Limits: v1.ResourceList{
								v1.ResourceCPU:    resource.MustParse("200m"),
								v1.ResourceMemory: resource.MustParse("256Mi"),
							},
						},
					}},
					RestartPolicy: v1.RestartPolicyNever,
				},
			},
		},
	}

	job, err := createJobWithDefaults(ctx, cs, ns.Name, job)
	if err != nil {
		t.Fatalf("Failed to create Job: %v", err)
	}

	jobClient := cs.BatchV1().Jobs(ns.Name)

	// Wait for pods to be active
	t.Log("Waiting for 2 pods to be active")
	waitForPodsToBeActive(ctx, t, jobClient, 2, job)

	// Suspend the job
	t.Log("Suspending the job")
	_, err = updateJob(ctx, jobClient, job.Name, func(j *batchv1.Job) {
		j.Spec.Suspend = ptr.To(true)
	})
	if err != nil {
		t.Fatalf("Failed to suspend Job: %v", err)
	}

	// Wait for the job to be suspended
	err = wait.PollUntilContextTimeout(ctx, time.Second, wait.ForeverTestTimeout, true, func(ctx context.Context) (bool, error) {
		j, err := jobClient.Get(ctx, job.Name, metav1.GetOptions{})
		if err != nil {
			return false, err
		}
		return j.Spec.Suspend != nil && *j.Spec.Suspend, nil
	})
	if err != nil {
		t.Fatalf("Failed to wait for job to be suspended: %v", err)
	}
	t.Log("Job is suspended")

	// Delete the pods to make them go to Terminating state
	t.Log("Deleting pods to make them go to Terminating state")
	deletePods(ctx, t, cs, ns.Name)

	// Verify pods are in Terminating state (because of the finalizer)
	validateJobsPodsStatusOnly(ctx, t, cs, job, "", podsByStatus{
		Terminating: ptr.To[int32](2),
		Active:      0,
		Ready:       ptr.To[int32](0),
	})
	t.Log("Pods are in Terminating state")

	// Update the job's pod template with new resources
	t.Log("Updating job resources")
	_, err = updateJob(ctx, jobClient, job.Name, func(j *batchv1.Job) {
		for i := range j.Spec.Template.Spec.Containers {
			j.Spec.Template.Spec.Containers[i].Resources = v1.ResourceRequirements{
				Requests: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("300m"),
					v1.ResourceMemory: resource.MustParse("384Mi"),
				},
				Limits: v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("600m"),
					v1.ResourceMemory: resource.MustParse("768Mi"),
				},
			}
		}
	})
	if err != nil {
		t.Fatalf("Failed to update Job resources: %v", err)
	}
	t.Log("Job resources updated")

	// Wait a bit to ensure the controller has time to process the update
	// With PodReplacementPolicy=Failed, no new pods should be created while old pods are terminating
	time.Sleep(sleepDurationForControllerLatency)

	// Verify that no new pods are created while old pods are terminating
	validateJobsPodsStatusOnly(ctx, t, cs, job, "", podsByStatus{
		Terminating: ptr.To[int32](2),
		Active:      0,
		Ready:       ptr.To[int32](0),
	})
	t.Log("Verified: No new pods created while old pods are terminating")

	// Remove the finalizers to allow pods to finish terminating
	t.Log("Removing finalizers from terminating pods")
	err = removePodsFinalizers(ctx, cs, ns.Name, []string{blockDeletionFinalizerForTest})
	if err != nil {
		t.Fatalf("Failed to remove finalizers: %v", err)
	}

	// Wait for pods to be deleted and verify terminating count drops to 0
	err = wait.PollUntilContextTimeout(ctx, time.Second, wait.ForeverTestTimeout, true, func(ctx context.Context) (bool, error) {
		updatedJob, err := jobClient.Get(ctx, job.Name, metav1.GetOptions{})
		if err != nil {
			return false, err
		}
		return updatedJob.Status.Terminating == nil || *updatedJob.Status.Terminating == 0, nil
	})
	if err != nil {
		t.Fatalf("Failed to wait for terminating pods to be removed: %v", err)
	}
	t.Log("Terminating pods have been removed")

	// Unsuspend the job
	t.Log("Unsuspending the job")
	_, err = updateJob(ctx, jobClient, job.Name, func(j *batchv1.Job) {
		j.Spec.Suspend = ptr.To(false)
	})
	if err != nil {
		t.Fatalf("Failed to unsuspend Job: %v", err)
	}

	// Wait for new pods to be created
	waitForPodsToBeActive(ctx, t, jobClient, 2, job)
	t.Log("New pods are active")

	// Verify that the new pods have the updated resources
	pods, err := getJobPods(ctx, t, cs, job, func(s v1.PodStatus) bool { return true })
	if err != nil {
		t.Fatalf("Failed to get Job pods: %v", err)
	}
	if len(pods) != 2 {
		t.Fatalf("Expected 2 pods, got %d", len(pods))
	}

	expectedResources := v1.ResourceRequirements{
		Requests: v1.ResourceList{
			v1.ResourceCPU:    resource.MustParse("300m"),
			v1.ResourceMemory: resource.MustParse("384Mi"),
		},
		Limits: v1.ResourceList{
			v1.ResourceCPU:    resource.MustParse("600m"),
			v1.ResourceMemory: resource.MustParse("768Mi"),
		},
	}

	for _, pod := range pods {
		for i := range pod.Spec.Containers {
			if diff := cmp.Diff(expectedResources, pod.Spec.Containers[i].Resources); diff != "" {
				t.Errorf("Unexpected resources in pod %s for container %q (-want +got):\n%s", pod.Name, pod.Spec.Containers[i].Name, diff)
			}
		}
	}
	t.Log("Verified: New pods have the updated resources")
}

func TestJobGangScheduling(t *testing.T) {
	featuregatetesting.SetFeatureGatesDuringTest(t, feature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
		features.GenericWorkload:                 true,
		features.WorkloadWithJob:                 true,
		features.TopologyAwareWorkloadScheduling: true,
	})

	cases := map[string]struct {
		jobName        string
		jobSpec        batchv1.JobSpec
		expectWorkload bool
		expectPodGroup bool
		wantActivePods int32
		suspend        bool
		// restarts the controller after the Workload is created
		// and verifies the Workload UID is preserved.
		simulateRestart     bool
		conflictingWorkload bool
		conflictingPodGroup bool
		wantTemplateName    string
		wantGangMinCount    *int32
		wantDisruptionAll   bool
		wantTopologyKey     string
	}{
		"eligible job creates workload and podgroup": {
			jobSpec: batchv1.JobSpec{
				Parallelism:    ptr.To[int32](4),
				Completions:    ptr.To[int32](4),
				CompletionMode: new(batchv1.IndexedCompletion),
			},
			expectWorkload: true,
			expectPodGroup: true,
			wantActivePods: 4,
		},
		"non-indexed basic job still materializes objects (Universal Representation)": {
			jobSpec: batchv1.JobSpec{
				Parallelism: ptr.To[int32](3),
			},
			expectWorkload: true,
			expectPodGroup: true,
			wantActivePods: 3,
		},
		"non-indexed job with dots in name creates workload and podgroup": {
			jobName: "backup.daily",
			jobSpec: batchv1.JobSpec{
				Parallelism: ptr.To[int32](1),
			},
			expectWorkload:   true,
			expectPodGroup:   true,
			wantActivePods:   1,
			wantTemplateName: "backup-daily-pgt-0",
		},
		"single-pod basic job materializes objects": {
			jobSpec: batchv1.JobSpec{
				Parallelism:    ptr.To[int32](1),
				Completions:    ptr.To[int32](1),
				CompletionMode: new(batchv1.IndexedCompletion),
			},
			expectWorkload: true,
			expectPodGroup: true,
			wantActivePods: 1,
		},
		"completions != parallelism basic job materializes objects": {
			jobSpec: batchv1.JobSpec{
				Parallelism:    ptr.To[int32](2),
				Completions:    ptr.To[int32](5),
				CompletionMode: new(batchv1.IndexedCompletion),
			},
			expectWorkload: true,
			expectPodGroup: true,
			wantActivePods: 2,
		},
		"high-level controller owns scheduling objects via existing schedulingGroup": {
			jobSpec: batchv1.JobSpec{
				Parallelism:    ptr.To[int32](4),
				Completions:    ptr.To[int32](4),
				CompletionMode: new(batchv1.IndexedCompletion),
				Template: v1.PodTemplateSpec{
					Spec: v1.PodSpec{
						SchedulingGroup: &v1.PodSchedulingGroup{
							PodGroupName: new("external-pod-group"),
						},
						Containers:    []v1.Container{{Name: "foo", Image: "bar"}},
						RestartPolicy: v1.RestartPolicyNever,
					},
				},
			},
			wantActivePods: 4,
		},
		"suspended job creates workload before pods": {
			jobSpec: batchv1.JobSpec{
				Parallelism:    ptr.To[int32](4),
				Completions:    ptr.To[int32](4),
				CompletionMode: new(batchv1.IndexedCompletion),
				Suspend:        new(true),
			},
			expectWorkload: true,
			expectPodGroup: true,
			wantActivePods: 4,
			suspend:        true,
		},
		"controller restart preserves workload": {
			jobSpec: batchv1.JobSpec{
				Parallelism:    ptr.To[int32](4),
				Completions:    ptr.To[int32](4),
				CompletionMode: new(batchv1.IndexedCompletion),
			},
			expectWorkload:  true,
			expectPodGroup:  true,
			wantActivePods:  4,
			simulateRestart: true,
		},
		"Workload name taken by another owner blocks until it is deleted": {
			jobSpec: batchv1.JobSpec{
				Parallelism:    ptr.To[int32](4),
				Completions:    ptr.To[int32](4),
				CompletionMode: new(batchv1.IndexedCompletion),
			},
			conflictingWorkload: true,
			expectWorkload:      true,
			expectPodGroup:      true,
			wantActivePods:      4,
		},
		"PodGroup name taken by another template blocks until it is deleted": {
			jobSpec: batchv1.JobSpec{
				Parallelism:    ptr.To[int32](4),
				Completions:    ptr.To[int32](4),
				CompletionMode: new(batchv1.IndexedCompletion),
			},
			conflictingPodGroup: true,
			expectWorkload:      true,
			expectPodGroup:      true,
			wantActivePods:      4,
		},
		"gang job with all-or-nothing disruption mode": {
			jobSpec: batchv1.JobSpec{
				Parallelism:    ptr.To[int32](4),
				Completions:    ptr.To[int32](4),
				CompletionMode: new(batchv1.IndexedCompletion),
				Scheduling: &batchv1.JobSchedulingConfiguration{
					SchedulingPolicy: &schedulingv1.WorkloadPodGroupSchedulingPolicy{
						Gang: &schedulingv1.WorkloadPodGroupGangSchedulingPolicy{MinCount: ptr.To[int32](4)},
					},
					DisruptionMode: &schedulingv1.WorkloadPodGroupDisruptionMode{
						All: &schedulingv1.WorkloadPodGroupAllDisruptionMode{},
					},
				},
			},
			expectWorkload:    true,
			expectPodGroup:    true,
			wantActivePods:    4,
			wantGangMinCount:  ptr.To[int32](4),
			wantDisruptionAll: true,
		},
		"gang job with topology constraint": {
			jobSpec: batchv1.JobSpec{
				Parallelism:    ptr.To[int32](4),
				Completions:    ptr.To[int32](4),
				CompletionMode: new(batchv1.IndexedCompletion),
				Scheduling: &batchv1.JobSchedulingConfiguration{
					SchedulingPolicy: &schedulingv1.WorkloadPodGroupSchedulingPolicy{
						Gang: &schedulingv1.WorkloadPodGroupGangSchedulingPolicy{
							MinCount: new(int32(2)),
						},
					},
					SchedulingConstraints: &schedulingv1.WorkloadPodGroupSchedulingConstraints{
						Topology: []schedulingv1.WorkloadTopologyConstraint{
							{
								Key: "topology.kubernetes.io/rack",
							},
						},
					},
				},
			},
			expectWorkload:   true,
			expectPodGroup:   true,
			wantActivePods:   4,
			wantGangMinCount: ptr.To[int32](2),
			wantTopologyKey:  "topology.kubernetes.io/rack",
		},
		"gang job with disruption and topology": {
			jobSpec: batchv1.JobSpec{
				Parallelism:    ptr.To[int32](6),
				Completions:    ptr.To[int32](6),
				CompletionMode: new(batchv1.IndexedCompletion),
				Scheduling: &batchv1.JobSchedulingConfiguration{
					SchedulingPolicy: &schedulingv1.WorkloadPodGroupSchedulingPolicy{
						Gang: &schedulingv1.WorkloadPodGroupGangSchedulingPolicy{
							MinCount: new(int32(6)),
						},
					},
					DisruptionMode: &schedulingv1.WorkloadPodGroupDisruptionMode{
						All: &schedulingv1.WorkloadPodGroupAllDisruptionMode{},
					},
					SchedulingConstraints: &schedulingv1.WorkloadPodGroupSchedulingConstraints{
						Topology: []schedulingv1.WorkloadTopologyConstraint{
							{
								Key: "topology.kubernetes.io/zone",
							},
						},
					},
				},
			},
			expectWorkload:    true,
			expectPodGroup:    true,
			wantActivePods:    6,
			wantGangMinCount:  ptr.To[int32](6),
			wantDisruptionAll: true,
			wantTopologyKey:   "topology.kubernetes.io/zone",
		},
	}

	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			closeFn, restConfig, clientSet, ns := setup(t, "gang-scheduling")
			t.Cleanup(closeFn)

			jobObj, err := createJobWithDefaults(t.Context(), clientSet, ns.Name, &batchv1.Job{
				ObjectMeta: metav1.ObjectMeta{Name: tc.jobName},
				Spec:       tc.jobSpec,
			})
			if err != nil {
				t.Fatalf("Failed to create Job: %v", err)
			}
			workloadClient := clientSet.SchedulingV1beta1().Workloads(ns.Name)
			podGroupClient := clientSet.SchedulingV1beta1().PodGroups(ns.Name)
			workloadName := workloadbuilder.GenerateWorkloadName(jobObj.Name, jobObj.UID)
			templateName := fmt.Sprintf("%s-pgt-0", jobObj.Name)
			basicPolicy := schedulingv1beta1.PodGroupSchedulingPolicy{Basic: &schedulingv1beta1.BasicSchedulingPolicy{}}
			var deleteConflict func(ctx context.Context) error
			if tc.conflictingWorkload {
				wl, err := workloadClient.Create(t.Context(), &schedulingv1beta1.Workload{
					ObjectMeta: metav1.ObjectMeta{Name: workloadName},
					Spec: schedulingv1beta1.WorkloadSpec{
						ControllerRef: &schedulingv1beta1.TypedLocalObjectReference{
							APIGroup: batchv1.GroupName,
							Kind:     "Job",
							Name:     "other-job",
						},
						PodGroupTemplates: []schedulingv1beta1.PodGroupTemplate{{
							Name:             templateName,
							SchedulingPolicy: basicPolicy,
						}},
					},
				}, metav1.CreateOptions{})
				if err != nil {
					t.Fatalf("Failed to create conflicting Workload: %v", err)
				}
				deleteConflict = func(ctx context.Context) error {
					return workloadClient.Delete(ctx, wl.Name, metav1.DeleteOptions{})
				}
			}
			if tc.conflictingPodGroup {
				pg, err := podGroupClient.Create(t.Context(), &schedulingv1beta1.PodGroup{
					ObjectMeta: metav1.ObjectMeta{Name: workloadbuilder.GeneratePodGroupName(workloadName, templateName, jobObj.UID)},
					Spec: schedulingv1beta1.PodGroupSpec{
						WorkloadRef: &schedulingv1beta1.WorkloadReference{
							WorkloadName: workloadName,
							TemplateName: "other-template",
						},
						SchedulingPolicy: basicPolicy,
					},
				}, metav1.CreateOptions{})
				if err != nil {
					t.Fatalf("Failed to create conflicting PodGroup: %v", err)
				}
				deleteConflict = func(ctx context.Context) error {
					return podGroupClient.Delete(ctx, pg.Name, metav1.DeleteOptions{})
				}
			}
			var byoPodGroup *schedulingv1beta1.PodGroup
			if sg := tc.jobSpec.Template.Spec.SchedulingGroup; sg != nil {
				byoPodGroup, err = podGroupClient.Create(t.Context(), &schedulingv1beta1.PodGroup{
					ObjectMeta: metav1.ObjectMeta{Name: *sg.PodGroupName},
					Spec:       schedulingv1beta1.PodGroupSpec{SchedulingPolicy: basicPolicy},
				}, metav1.CreateOptions{})
				if err != nil {
					t.Fatalf("Failed to create user PodGroup: %v", err)
				}
			}

			ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
			t.Cleanup(cancel)

			if deleteConflict != nil {
				waitForSchedulingBlocked(ctx, t, clientSet, jobObj, v1.ConditionTrue, jobcontroller.ReasonInvalidSchedulingObjects)
				validateJobsPodsStatusOnly(ctx, t, clientSet, jobObj, "", podsByStatus{
					Active: 0, Ready: ptr.To[int32](0), Terminating: ptr.To[int32](0),
				})
				if err := deleteConflict(ctx); err != nil {
					t.Fatalf("Failed to delete the conflicting object: %v", err)
				}
				waitForSchedulingBlocked(ctx, t, clientSet, jobObj, v1.ConditionFalse, jobcontroller.ReasonSchedulingObjectsValid)
			}

			// verify scheduling objects exist before pods, then unsuspend.
			if tc.suspend {
				if tc.expectWorkload {
					waitForWorkload(ctx, t, clientSet, jobObj, false, wait.ForeverTestTimeout)
				}
				jobPods, err := getJobPods(ctx, t, clientSet, jobObj, func(v1.PodStatus) bool { return true })
				if err != nil {
					t.Fatalf("Failed to get job pods: %v", err)
				}
				if len(jobPods) != 0 {
					t.Errorf("Expected 0 pods for suspended job, got %d", len(jobPods))
				}
				_, err = updateJob(ctx, clientSet.BatchV1().Jobs(ns.Name), jobObj.Name, func(j *batchv1.Job) {
					j.Spec.Suspend = new(false)
				})
				if err != nil {
					t.Fatalf("Failed to unsuspend job: %v", err)
				}
			}

			// Handle controller restart, verify Workload UID is preserved.
			if tc.simulateRestart {
				originalWorkloadUID := waitForWorkload(ctx, t, clientSet, jobObj, false, wait.ForeverTestTimeout).UID

				cancel()
				ctx, cancel = startJobControllerAndWaitForCaches(t, restConfig)
				t.Cleanup(cancel)

				_, err = updateJob(ctx, clientSet.BatchV1().Jobs(ns.Name), jobObj.Name, func(j *batchv1.Job) {
					if j.Annotations == nil {
						j.Annotations = make(map[string]string)
					}
					j.Annotations["test-resync"] = "true"
				})
				if err != nil {
					t.Fatalf("Failed to update job: %v", err)
				}

				workload := waitForWorkload(ctx, t, clientSet, jobObj, false, wait.ForeverTestTimeout)
				if workload.UID != originalWorkloadUID {
					t.Errorf("Workload UID changed after restart: got %v, want %v", workload.UID, originalWorkloadUID)
				}
			}

			// Wait for Workload and PodGroup (present or absent).
			absentTimeout := 10 * time.Second
			var workload *schedulingv1beta1.Workload
			var podGroup *schedulingv1beta1.PodGroup
			if tc.expectWorkload {
				workload = waitForWorkload(ctx, t, clientSet, jobObj, false, wait.ForeverTestTimeout)
			} else {
				waitForWorkload(ctx, t, clientSet, jobObj, true, absentTimeout)
			}
			if tc.expectPodGroup {
				podGroup = waitForPodGroup(ctx, t, clientSet, jobObj, false, wait.ForeverTestTimeout)
			} else {
				waitForPodGroup(ctx, t, clientSet, jobObj, true, absentTimeout)
			}

			// Validate pod status.
			validateJobsPodsStatusOnly(ctx, t, clientSet, jobObj, "", podsByStatus{
				Active:      int(tc.wantActivePods),
				Ready:       ptr.To[int32](0),
				Terminating: ptr.To[int32](0),
			})

			// Validate PodGroup ownerRefs and pod schedulingGroup.
			if workload != nil && podGroup != nil {
				expectedOwnerRefs := map[types.UID]string{
					jobObj.UID:   "Job",
					workload.UID: "Workload",
				}
				for _, ref := range podGroup.OwnerReferences {
					delete(expectedOwnerRefs, ref.UID)
				}
				for uid, kind := range expectedOwnerRefs {
					t.Errorf("PodGroup missing %s ownerReference (UID %v)", kind, uid)
				}

				pods, err := getJobPods(ctx, t, clientSet, jobObj, func(v1.PodStatus) bool { return true })
				if err != nil {
					t.Fatalf("Failed to get job pods: %v", err)
				}
				for _, pod := range pods {
					if pod.Spec.SchedulingGroup == nil || pod.Spec.SchedulingGroup.PodGroupName == nil {
						t.Errorf("Pod %s missing schedulingGroup", pod.Name)
						continue
					}
					if *pod.Spec.SchedulingGroup.PodGroupName != podGroup.Name {
						t.Errorf("Pod %s schedulingGroup = %q, want %q", pod.Name, *pod.Spec.SchedulingGroup.PodGroupName, podGroup.Name)
					}
					if slices.ContainsFunc(pod.OwnerReferences, func(ref metav1.OwnerReference) bool { return ref.Kind == "PodGroup" }) {
						t.Errorf("Pod %s ownerReferences = %+v, want no PodGroup owner", pod.Name, pod.OwnerReferences)
					}
				}
			}

			// A user-provided PodGroup is used as is, without ownerReferences to or from it.
			if byoPodGroup != nil {
				got, err := podGroupClient.Get(ctx, byoPodGroup.Name, metav1.GetOptions{})
				if err != nil {
					t.Fatalf("Failed to get user PodGroup %s: %v", byoPodGroup.Name, err)
				}
				if len(got.OwnerReferences) != 0 {
					t.Errorf("User PodGroup %s ownerReferences = %+v, want none", got.Name, got.OwnerReferences)
				}
				pods, err := getJobPods(ctx, t, clientSet, jobObj, func(v1.PodStatus) bool { return true })
				if err != nil {
					t.Fatalf("Failed to get job pods: %v", err)
				}
				for _, pod := range pods {
					if slices.ContainsFunc(pod.OwnerReferences, func(ref metav1.OwnerReference) bool { return ref.Kind == "PodGroup" }) {
						t.Errorf("Pod %s ownerReferences = %+v, want no PodGroup owner", pod.Name, pod.OwnerReferences)
					}
				}
			}

			if workload != nil && podGroup != nil {
				if len(workload.Spec.PodGroupTemplates) != 1 {
					t.Fatalf("expected exactly one PodGroupTemplate, got %d", len(workload.Spec.PodGroupTemplates))
				}
				pgt := workload.Spec.PodGroupTemplates[0]

				if tc.wantTemplateName != "" && pgt.Name != tc.wantTemplateName {
					t.Errorf("Workload template name = %q, want %q", pgt.Name, tc.wantTemplateName)
				}

				if tc.wantGangMinCount != nil {
					if pgt.SchedulingPolicy.Gang == nil || pgt.SchedulingPolicy.Gang.MinCount != *tc.wantGangMinCount {
						t.Errorf("Workload gang = %+v, want minCount %d", pgt.SchedulingPolicy.Gang, *tc.wantGangMinCount)
					}
					if podGroup.Spec.SchedulingPolicy.Gang == nil || podGroup.Spec.SchedulingPolicy.Gang.MinCount != *tc.wantGangMinCount {
						t.Errorf("PodGroup gang = %+v, want minCount %d", podGroup.Spec.SchedulingPolicy.Gang, *tc.wantGangMinCount)
					}
				}

				if tc.wantDisruptionAll {
					if pgt.DisruptionMode == nil || pgt.DisruptionMode.All == nil {
						t.Errorf("Workload disruptionMode = %+v, want All", pgt.DisruptionMode)
					}
					if podGroup.Spec.DisruptionMode == nil || podGroup.Spec.DisruptionMode.All == nil {
						t.Errorf("PodGroup disruptionMode = %+v, want All", podGroup.Spec.DisruptionMode)
					}
				}

				if tc.wantTopologyKey != "" {
					if pgt.SchedulingConstraints == nil || len(pgt.SchedulingConstraints.Topology) != 1 ||
						pgt.SchedulingConstraints.Topology[0].Key != tc.wantTopologyKey {
						t.Errorf("Workload topology = %+v, want key %q", pgt.SchedulingConstraints, tc.wantTopologyKey)
					}
					if podGroup.Spec.SchedulingConstraints == nil || len(podGroup.Spec.SchedulingConstraints.Topology) != 1 ||
						podGroup.Spec.SchedulingConstraints.Topology[0].Key != tc.wantTopologyKey {
						t.Errorf("PodGroup topology = %+v, want key %q", podGroup.Spec.SchedulingConstraints, tc.wantTopologyKey)
					}
				}
			}

		})
	}
}

func TestJobGangSchedulingElasticScaling(t *testing.T) {
	featuregatetesting.SetFeatureGatesDuringTest(t, feature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
		features.GenericWorkload: true,
		features.WorkloadWithJob: true,
	})

	closeFn, restConfig, clientSet, ns := setup(t, "gang-elastic")
	t.Cleanup(closeFn)
	ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
	t.Cleanup(cancel)

	jobObj, err := createJobWithDefaults(ctx, clientSet, ns.Name, &batchv1.Job{
		Spec: batchv1.JobSpec{
			Parallelism:    ptr.To[int32](8),
			Completions:    ptr.To[int32](8),
			CompletionMode: new(batchv1.IndexedCompletion),
			Scheduling: &batchv1.JobSchedulingConfiguration{
				SchedulingPolicy: &schedulingv1.WorkloadPodGroupSchedulingPolicy{
					Gang: &schedulingv1.WorkloadPodGroupGangSchedulingPolicy{MinCount: ptr.To[int32](4)},
				},
			},
		},
	})
	if err != nil {
		t.Fatalf("Failed to create Job: %v", err)
	}

	workload := waitForWorkload(ctx, t, clientSet, jobObj, false, wait.ForeverTestTimeout)
	podGroup := waitForPodGroup(ctx, t, clientSet, jobObj, false, wait.ForeverTestTimeout)

	// The compiled objects carry the requested gang minCount.
	if len(workload.Spec.PodGroupTemplates) != 1 || workload.Spec.PodGroupTemplates[0].SchedulingPolicy.Gang == nil {
		t.Fatalf("expected a single gang PodGroupTemplate, got %+v", workload.Spec.PodGroupTemplates)
	}
	if got := workload.Spec.PodGroupTemplates[0].SchedulingPolicy.Gang.MinCount; got != 4 {
		t.Errorf("Workload gang minCount = %d, want 4", got)
	}
	if podGroup.Spec.SchedulingPolicy.Gang == nil || podGroup.Spec.SchedulingPolicy.Gang.MinCount != 4 {
		t.Errorf("PodGroup gang minCount = %+v, want 4", podGroup.Spec.SchedulingPolicy.Gang)
	}

	// Elastic scaling: bump minCount and verify it propagates to both objects.
	if _, err := updateJob(ctx, clientSet.BatchV1().Jobs(ns.Name), jobObj.Name, func(j *batchv1.Job) {
		j.Spec.Scheduling.SchedulingPolicy.Gang.MinCount = ptr.To[int32](6)
	}); err != nil {
		t.Fatalf("Failed to update gang minCount: %v", err)
	}

	if err := wait.PollUntilContextTimeout(ctx, 100*time.Millisecond, wait.ForeverTestTimeout, true, func(ctx context.Context) (bool, error) {
		wl, err := clientSet.SchedulingV1beta1().Workloads(ns.Name).Get(ctx, workload.Name, metav1.GetOptions{})
		if err != nil {
			return false, err
		}
		pg, err := clientSet.SchedulingV1beta1().PodGroups(ns.Name).Get(ctx, podGroup.Name, metav1.GetOptions{})
		if err != nil {
			return false, err
		}
		wlGang := wl.Spec.PodGroupTemplates[0].SchedulingPolicy.Gang
		pgGang := pg.Spec.SchedulingPolicy.Gang
		return wlGang != nil && wlGang.MinCount == 6 && pgGang != nil && pgGang.MinCount == 6, nil
	}); err != nil {
		t.Errorf("Workload/PodGroup gang minCount not updated to 6: %v", err)
	}
}

func TestJobGangSchedulingSuspendResume(t *testing.T) {
	featuregatetesting.SetFeatureGatesDuringTest(t, feature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
		features.GenericWorkload: true,
		features.WorkloadWithJob: true,
	})

	cases := map[string]struct {
		holdPodGroupOnSuspend  bool
		succeededBeforeSuspend int
		minCountWhileSuspended *int32
	}{
		"resume recreates the PodGroup deleted on suspend": {},
		"resume waits for a terminating PodGroup before creating pods": {
			holdPodGroupOnSuspend: true,
		},
		"completed pods left behind do not keep the PodGroup from being deleted": {
			succeededBeforeSuspend: 2,
		},
		"gang resized while suspended is recreated with the new minCount": {
			minCountWhileSuspended: ptr.To[int32](2),
		},
	}

	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			closeFn, restConfig, clientSet, ns := setup(t, "gang-suspend")
			t.Cleanup(closeFn)
			ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
			t.Cleanup(cancel)

			jobObj, err := createJobWithDefaults(ctx, clientSet, ns.Name, &batchv1.Job{
				Spec: batchv1.JobSpec{
					Parallelism:    new(int32(4)),
					Completions:    new(int32(4)),
					CompletionMode: new(batchv1.IndexedCompletion),
					Suspend:        new(true),
					Scheduling: &batchv1.JobSchedulingConfiguration{
						SchedulingPolicy: &schedulingv1.WorkloadPodGroupSchedulingPolicy{
							Gang: &schedulingv1.WorkloadPodGroupGangSchedulingPolicy{MinCount: ptr.To[int32](4)},
						},
					},
				},
			})
			if err != nil {
				t.Fatalf("Failed to create Job: %v", err)
			}

			podGroupClient := clientSet.SchedulingV1beta1().PodGroups(ns.Name)
			setSuspend := func(suspend bool) {
				if _, err := updateJob(ctx, clientSet.BatchV1().Jobs(ns.Name), jobObj.Name, func(j *batchv1.Job) {
					j.Spec.Suspend = new(suspend)
				}); err != nil {
					t.Fatalf("Failed to set suspend=%v: %v", suspend, err)
				}
			}
			setHoldFinalizer := func(name string, hold bool) {
				if err := retry.RetryOnConflict(retry.DefaultRetry, func() error {
					pg, err := podGroupClient.Get(ctx, name, metav1.GetOptions{})
					if err != nil {
						return err
					}
					pg.Finalizers = slices.DeleteFunc(pg.Finalizers, func(f string) bool { return f == "example.com/hold-podgroup" })
					if hold {
						pg.Finalizers = append(pg.Finalizers, "example.com/hold-podgroup")
					}
					_, err = podGroupClient.Update(ctx, pg, metav1.UpdateOptions{})
					return err
				}); err != nil {
					t.Fatalf("Failed to set hold=%v on PodGroup %s: %v", hold, name, err)
				}
			}
			// waitForLivePodGroup waits for a non-terminating PodGroup owned by the
			// Job whose UID differs from oldUID.
			waitForLivePodGroup := func(oldUID types.UID) *schedulingv1beta1.PodGroup {
				var podGroup *schedulingv1beta1.PodGroup
				if err := wait.PollUntilContextTimeout(ctx, waitInterval, wait.ForeverTestTimeout, true, func(ctx context.Context) (bool, error) {
					list, err := podGroupClient.List(ctx, metav1.ListOptions{})
					if err != nil {
						return false, err
					}
					for i := range list.Items {
						pg := &list.Items[i]
						if metav1.IsControlledBy(pg, jobObj) && pg.UID != oldUID && pg.DeletionTimestamp == nil {
							podGroup = pg
							return true, nil
						}
					}
					return false, nil
				}); err != nil {
					t.Fatalf("Timed out waiting for a live PodGroup for Job %s other than UID %q: %v", jobObj.Name, oldUID, err)
				}
				return podGroup
			}
			verifyPodsInPodGroup := func(stage string, podGroup *schedulingv1beta1.PodGroup) {
				pods, err := getJobPods(ctx, t, clientSet, jobObj, func(s v1.PodStatus) bool {
					return s.Phase != v1.PodSucceeded && s.Phase != v1.PodFailed
				})
				if err != nil {
					t.Fatalf("[%s] Failed to get job pods: %v", stage, err)
				}
				for _, pod := range pods {
					if pod.Spec.SchedulingGroup == nil || pod.Spec.SchedulingGroup.PodGroupName == nil ||
						*pod.Spec.SchedulingGroup.PodGroupName != podGroup.Name {
						t.Errorf("[%s] Pod %s schedulingGroup = %+v, want podGroupName %q", stage, pod.Name, pod.Spec.SchedulingGroup, podGroup.Name)
					}
					if slices.ContainsFunc(pod.OwnerReferences, func(ref metav1.OwnerReference) bool { return ref.Kind == "PodGroup" }) {
						t.Errorf("[%s] Pod %s ownerReferences = %+v, want no PodGroup owner", stage, pod.Name, pod.OwnerReferences)
					}
				}
			}

			// A Job created suspended gets its Workload, but no PodGroup until it is resumed.
			workloadUID := waitForWorkload(ctx, t, clientSet, jobObj, false, wait.ForeverTestTimeout).UID
			waitForPodGroup(ctx, t, clientSet, jobObj, true, wait.ForeverTestTimeout)
			validateJobsPodsStatusOnly(ctx, t, clientSet, jobObj, "", podsByStatus{
				Active: 0, Ready: new(int32(0)), Terminating: new(int32(0)),
			})
			verifyWorkloadRetained := func(stage string) {
				if wl := waitForWorkload(ctx, t, clientSet, jobObj, false, wait.ForeverTestTimeout); wl.UID != workloadUID {
					t.Errorf("[%s] Workload UID = %v, want %v", stage, wl.UID, workloadUID)
				}
			}

			setSuspend(false)
			podGroup := waitForLivePodGroup("")
			validateJobsPodsStatusOnly(ctx, t, clientSet, jobObj, "", podsByStatus{
				Active: 4, Ready: new(int32(0)), Terminating: new(int32(0)),
			})
			verifyPodsInPodGroup("after first resume", podGroup)

			succeeded := tc.succeededBeforeSuspend
			if succeeded > 0 {
				if _, err := setJobPodsPhase(ctx, clientSet, jobObj, v1.PodSucceeded, succeeded); err != nil {
					t.Fatalf("Failed to mark %d pods succeeded: %v", succeeded, err)
				}
				validateJobsPodsStatusOnly(ctx, t, clientSet, jobObj, "", podsByStatus{
					Active: 4 - succeeded, Succeeded: succeeded, Ready: new(int32(0)), Terminating: new(int32(0)),
				})
			}
			if tc.holdPodGroupOnSuspend {
				setHoldFinalizer(podGroup.Name, true)
			}

			// Suspend deletes the PodGroup in the same sync as the pods and keeps the Workload.
			setSuspend(true)
			validateJobsPodsStatusOnly(ctx, t, clientSet, jobObj, "", podsByStatus{
				Active: 0, Succeeded: succeeded, Ready: new(int32(0)), Terminating: new(int32(0)),
			})
			verifyWorkloadRetained("after suspend")
			if tc.holdPodGroupOnSuspend {
				if err := wait.PollUntilContextTimeout(ctx, waitInterval, wait.ForeverTestTimeout, true, func(ctx context.Context) (bool, error) {
					pg, err := podGroupClient.Get(ctx, podGroup.Name, metav1.GetOptions{})
					if err != nil {
						return false, err
					}
					return pg.DeletionTimestamp != nil, nil
				}); err != nil {
					t.Fatalf("Timed out waiting for PodGroup %s to be terminating: %v", podGroup.Name, err)
				}
			} else {
				waitForPodGroup(ctx, t, clientSet, jobObj, true, wait.ForeverTestTimeout)
			}

			wantMinCount := int32(4)
			if tc.minCountWhileSuspended != nil {
				wantMinCount = *tc.minCountWhileSuspended
				if _, err := updateJob(ctx, clientSet.BatchV1().Jobs(ns.Name), jobObj.Name, func(j *batchv1.Job) {
					j.Spec.Scheduling.SchedulingPolicy.Gang.MinCount = tc.minCountWhileSuspended
				}); err != nil {
					t.Fatalf("Failed to resize the gang while suspended: %v", err)
				}
				// The retained Workload follows the resize while no PodGroup exists.
				workloadName := workloadbuilder.GenerateWorkloadName(jobObj.Name, jobObj.UID)
				if err := wait.PollUntilContextTimeout(ctx, waitInterval, wait.ForeverTestTimeout, true, func(ctx context.Context) (bool, error) {
					wl, err := clientSet.SchedulingV1beta1().Workloads(ns.Name).Get(ctx, workloadName, metav1.GetOptions{})
					if err != nil {
						return false, err
					}
					gang := wl.Spec.PodGroupTemplates[0].SchedulingPolicy.Gang
					return gang != nil && gang.MinCount == wantMinCount, nil
				}); err != nil {
					t.Fatalf("Timed out waiting for the Workload minCount to become %d: %v", wantMinCount, err)
				}
				waitForPodGroup(ctx, t, clientSet, jobObj, true, wait.ForeverTestTimeout)
			}

			setSuspend(false)
			if tc.holdPodGroupOnSuspend {
				// The controller requeues the Job while the PodGroup is terminating;
				// cover a couple of requeues before releasing it.
				err := wait.PollUntilContextTimeout(ctx, waitInterval, 2*jobcontroller.DefaultJobApiBackOff+waitInterval, true, func(_ context.Context) (bool, error) {
					// This poll is expected to run into its deadline. Use the test ctx
					// rather than the poll ctx. A List started right before the deadline
					// can fail with a client rate-limiter error, which wait.Interrupted
					// does not recognize.
					pods, err := getJobPods(ctx, t, clientSet, jobObj, func(v1.PodStatus) bool { return true })
					if err != nil {
						return false, err
					}
					if len(pods) != 0 {
						return false, fmt.Errorf("%d pods created while PodGroup %s is terminating", len(pods), podGroup.Name)
					}
					return false, nil
				})
				if !wait.Interrupted(err) {
					t.Fatalf("Pods must not be created while the PodGroup is terminating: %v", err)
				}
				setHoldFinalizer(podGroup.Name, false)
			}

			// Resume creates a replacement PodGroup from the retained Workload.
			replacement := waitForLivePodGroup(podGroup.UID)
			if replacement.Name != podGroup.Name {
				t.Errorf("Replacement PodGroup name = %q, want %q", replacement.Name, podGroup.Name)
			}
			if gang := replacement.Spec.SchedulingPolicy.Gang; gang == nil || gang.MinCount != wantMinCount {
				t.Errorf("Replacement PodGroup gang = %+v, want minCount %d", gang, wantMinCount)
			}
			validateJobsPodsStatusOnly(ctx, t, clientSet, jobObj, "", podsByStatus{
				Active: 4 - succeeded, Succeeded: succeeded, Ready: new(int32(0)), Terminating: new(int32(0)),
			})
			verifyPodsInPodGroup("after second resume", replacement)
			verifyWorkloadRetained("after second resume")
		})
	}
}

// TestJobGangSchedulingFeatureGateReEnable verifies a gang Job while the
// WorkloadWithJob gate is enabled, disabled and re-enabled, with a controller
// restart at each step. The scheduling objects are kept while the gate is off,
// and a gang never mixes pods with and without a schedulingGroup.
func TestJobGangSchedulingFeatureGateReEnable(t *testing.T) {
	featuregatetesting.SetFeatureGatesDuringTest(t, feature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
		features.GenericWorkload: true,
		features.WorkloadWithJob: true,
	})
	t.Cleanup(setDurationDuringTest(&jobcontroller.DefaultJobPodFailureBackOff, fastPodFailureBackoff))

	closeFn, restConfig, clientSet, ns := setup(t, "gang-gate-reenable")
	t.Cleanup(closeFn)
	ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
	t.Cleanup(func() { cancel() })

	events, err := clientSet.EventsV1().Events(ns.Name).Watch(t.Context(), metav1.ListOptions{})
	if err != nil {
		t.Fatalf("Failed to watch events: %v", err)
	}
	defer events.Stop()

	jobObj, err := createJobWithDefaults(ctx, clientSet, ns.Name, &batchv1.Job{
		Spec: batchv1.JobSpec{
			Parallelism:    new(int32(4)),
			Completions:    new(int32(4)),
			CompletionMode: new(batchv1.IndexedCompletion),
			Scheduling: &batchv1.JobSchedulingConfiguration{
				SchedulingPolicy: &schedulingv1.WorkloadPodGroupSchedulingPolicy{
					Gang: &schedulingv1.WorkloadPodGroupGangSchedulingPolicy{MinCount: ptr.To[int32](4)},
				},
			},
		},
	})
	if err != nil {
		t.Fatalf("Failed to create Job: %v", err)
	}
	workload := waitForWorkload(ctx, t, clientSet, jobObj, false, wait.ForeverTestTimeout)
	podGroup := waitForPodGroup(ctx, t, clientSet, jobObj, false, wait.ForeverTestTimeout)
	validateJobsPodsStatusOnly(ctx, t, clientSet, jobObj, "", podsByStatus{
		Active: 4, Ready: new(int32(0)), Terminating: new(int32(0)),
	})

	restartController := func(gateEnabled bool) {
		cancel()
		featuregatetesting.SetFeatureGateDuringTest(t, feature.DefaultFeatureGate, features.WorkloadWithJob, gateEnabled)
		ctx, cancel = startJobControllerAndWaitForCaches(t, restConfig)
	}
	setIndexPhase := func(ix int, phase v1.PodPhase) {
		if err := setJobPhaseForIndex(ctx, clientSet, jobObj, phase, ix); err != nil {
			t.Fatalf("Failed to set phase %s for index %d: %v", phase, ix, err)
		}
	}
	// checks whether the active pod for the index joined the original PodGroup
	// through both its schedulingGroup and its ownerReference.
	verifyIndexGrouped := func(stage string, ix int, wantGrouped bool) {
		pods, err := getJobPods(ctx, t, clientSet, jobObj, func(s v1.PodStatus) bool {
			return s.Phase != v1.PodSucceeded && s.Phase != v1.PodFailed
		})
		if err != nil {
			t.Fatalf("[%s] Failed to get job pods: %v", stage, err)
		}
		for _, pod := range pods {
			if pix, err := getCompletionIndex(pod.Annotations); err != nil || pix != ix {
				continue
			}
			sg := pod.Spec.SchedulingGroup
			hasGroup := sg != nil && sg.PodGroupName != nil && *sg.PodGroupName == podGroup.Name
			if hasGroup != wantGrouped {
				t.Errorf("[%s] Pod %s for index %d: schedulingGroup = %+v, want grouped = %v", stage, pod.Name, ix, sg, wantGrouped)
			}
			if slices.ContainsFunc(pod.OwnerReferences, func(ref metav1.OwnerReference) bool { return ref.Kind == "PodGroup" }) {
				t.Errorf("[%s] Pod %s ownerReferences = %+v, want no PodGroup owner", stage, pod.Name, pod.OwnerReferences)
			}
			return
		}
		t.Fatalf("[%s] No active pod for index %d", stage, ix)
	}
	verifySchedulingObjectsKept := func(stage string) {
		if got := waitForWorkload(ctx, t, clientSet, jobObj, false, wait.ForeverTestTimeout); got.UID != workload.UID {
			t.Errorf("[%s] Workload UID = %v, want %v", stage, got.UID, workload.UID)
		}
		if got := waitForPodGroup(ctx, t, clientSet, jobObj, false, wait.ForeverTestTimeout); got.UID != podGroup.UID {
			t.Errorf("[%s] PodGroup UID = %v, want %v", stage, got.UID, podGroup.UID)
		}
	}

	for ix := range 4 {
		verifyIndexGrouped("gate enabled", ix, true)
	}

	// With the gate off, a replacement pod is created without a schedulingGroup.
	restartController(false)
	setIndexPhase(0, v1.PodFailed)
	validateJobsPodsStatusOnly(ctx, t, clientSet, jobObj, "", podsByStatus{
		Active: 4, Failed: 1, Ready: new(int32(0)), Terminating: new(int32(0)),
	})
	verifyIndexGrouped("gate disabled", 0, false)
	verifySchedulingObjectsKept("gate disabled")

	// After re-enabling, the ungrouped pod keeps new pods out of the PodGroup.
	restartController(true)
	setIndexPhase(1, v1.PodFailed)
	validateJobsPodsStatusOnly(ctx, t, clientSet, jobObj, "", podsByStatus{
		Active: 4, Failed: 2, Ready: new(int32(0)), Terminating: new(int32(0)),
	})
	verifyIndexGrouped("gate re-enabled with an ungrouped pod", 1, false)
	if err := waitForEvent(t.Context(), events, jobObj.UID, "MixedSchedulingGroup"); err != nil {
		t.Errorf("Waiting for the MixedSchedulingGroup event: %v", err)
	}
	verifySchedulingObjectsKept("gate re-enabled")

	// Once the ungrouped pods finish, new pods join the PodGroup again.
	setIndexPhase(0, v1.PodSucceeded)
	setIndexPhase(1, v1.PodSucceeded)
	validateJobsPodsStatusOnly(ctx, t, clientSet, jobObj, "", podsByStatus{
		Active: 2, Succeeded: 2, Failed: 2, Ready: new(int32(0)), Terminating: new(int32(0)),
	})
	setIndexPhase(2, v1.PodFailed)
	validateJobsPodsStatusOnly(ctx, t, clientSet, jobObj, "", podsByStatus{
		Active: 2, Succeeded: 2, Failed: 3, Ready: new(int32(0)), Terminating: new(int32(0)),
	})
	verifyIndexGrouped("ungrouped pods finished", 2, true)
}

// TestJobDelegatedPodGroup verifies Jobs that select a template in an external
// Workload through the workload-name and group-template-name annotations. The
// controller creates only the runtime PodGroup, from the persisted template,
// and blocks while the Workload or the template does not exist.
func TestJobDelegatedPodGroup(t *testing.T) {
	featuregatetesting.SetFeatureGatesDuringTest(t, feature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
		features.GenericWorkload: true,
		features.WorkloadWithJob: true,
	})

	const (
		parentKind       = "SuperJob"
		parentGroup      = "example.com"
		parentName       = "parent-superjob"
		workloadName     = "parent-workload"
		templateName     = "workers"
		templateMinCount = int32(3)
		parallelism      = int32(3)
	)

	cases := map[string]struct {
		ownedByParent   bool
		jobCount        int
		initialTemplate string
		suspend         bool
		wantBlockReason string
	}{
		"parent-owned Workload": {
			ownedByParent:   true,
			jobCount:        1,
			initialTemplate: templateName,
		},
		// spec.scheduling together with the delegation annotations is
		// rejected by validation, so a standalone delegated Job relies on
		// the external Workload alone.
		"standalone Job with a bring-your-own Workload": {
			jobCount:        1,
			initialTemplate: templateName,
		},
		"sibling Jobs selecting the same template get their own PodGroups": {
			ownedByParent:   true,
			jobCount:        2,
			initialTemplate: templateName,
		},
		"Job created before its Workload blocks, then recovers": {
			ownedByParent:   true,
			jobCount:        1,
			wantBlockReason: jobcontroller.ReasonSchedulingDependencyNotFound,
		},
		"Job created before its template blocks, then recovers": {
			ownedByParent:   true,
			jobCount:        1,
			initialTemplate: "other",
			wantBlockReason: jobcontroller.ReasonSchedulingDependencyNotFound,
		},
		"suspended Job created before its Workload blocks, then gets its PodGroup on resume": {
			ownedByParent:   true,
			jobCount:        1,
			suspend:         true,
			wantBlockReason: jobcontroller.ReasonSchedulingDependencyNotFound,
		},
	}

	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			closeFn, restConfig, clientSet, ns := setup(t, "delegated-podgroup")
			t.Cleanup(closeFn)
			ctx, cancel := startJobControllerAndWaitForCaches(t, restConfig)
			t.Cleanup(cancel)

			workloadClient := clientSet.SchedulingV1beta1().Workloads(ns.Name)
			createWorkload := func(template string) {
				wl := &schedulingv1beta1.Workload{
					ObjectMeta: metav1.ObjectMeta{Name: workloadName, Namespace: ns.Name},
					Spec: schedulingv1beta1.WorkloadSpec{
						PodGroupTemplates: []schedulingv1beta1.PodGroupTemplate{{
							Name: template,
							SchedulingPolicy: schedulingv1beta1.PodGroupSchedulingPolicy{
								Gang: &schedulingv1beta1.GangSchedulingPolicy{MinCount: templateMinCount},
							},
						}},
					},
				}
				if tc.ownedByParent {
					wl.Spec.ControllerRef = &schedulingv1beta1.TypedLocalObjectReference{
						APIGroup: parentGroup,
						Kind:     parentKind,
						Name:     parentName,
					}
				}
				if _, err := workloadClient.Create(ctx, wl, metav1.CreateOptions{}); err != nil {
					t.Fatalf("Failed to create Workload with template %q: %v", template, err)
				}
			}
			if tc.initialTemplate != "" {
				createWorkload(tc.initialTemplate)
			}

			jobs := make([]*batchv1.Job, tc.jobCount)
			for i := range jobs {
				job := &batchv1.Job{
					ObjectMeta: metav1.ObjectMeta{
						Name: fmt.Sprintf("delegated-job-%d", i),
						Annotations: map[string]string{
							apischeduling.WorkloadNameAnnotation:      workloadName,
							apischeduling.GroupTemplateNameAnnotation: templateName,
						},
					},
					Spec: batchv1.JobSpec{
						Parallelism:    new(parallelism),
						Completions:    new(parallelism),
						CompletionMode: new(batchv1.IndexedCompletion),
						Suspend:        new(tc.suspend),
					},
				}
				if tc.ownedByParent {
					job.OwnerReferences = []metav1.OwnerReference{{
						APIVersion: parentGroup + "/v1",
						Kind:       parentKind,
						Name:       parentName,
						UID:        types.UID("parent-superjob-uid"),
						Controller: new(true),
					}}
				}
				var err error
				if jobs[i], err = createJobWithDefaults(ctx, clientSet, ns.Name, job); err != nil {
					t.Fatalf("Failed to create Job %s: %v", job.Name, err)
				}
			}

			if tc.wantBlockReason != "" {
				for _, job := range jobs {
					waitForSchedulingBlocked(ctx, t, clientSet, job, v1.ConditionTrue, tc.wantBlockReason)
					validateJobsPodsStatusOnly(ctx, t, clientSet, job, "", podsByStatus{
						Active: 0, Ready: new(int32(0)), Terminating: new(int32(0)),
					})
					waitForPodGroup(ctx, t, clientSet, job, true, wait.ForeverTestTimeout)
				}
				// Templates cannot be added to an existing Workload, so it is recreated.
				if tc.initialTemplate != "" {
					if err := workloadClient.Delete(ctx, workloadName, metav1.DeleteOptions{}); err != nil {
						t.Fatalf("Failed to delete Workload %s: %v", workloadName, err)
					}
				}
				createWorkload(templateName)
				for _, job := range jobs {
					waitForSchedulingBlocked(ctx, t, clientSet, job, v1.ConditionFalse, jobcontroller.ReasonSchedulingObjectsValid)
				}
			}

			if tc.suspend {
				for _, job := range jobs {
					waitForPodGroup(ctx, t, clientSet, job, true, wait.ForeverTestTimeout)
					if _, err := updateJob(ctx, clientSet.BatchV1().Jobs(ns.Name), job.Name, func(j *batchv1.Job) {
						j.Spec.Suspend = new(false)
					}); err != nil {
						t.Fatalf("Failed to resume Job %s: %v", job.Name, err)
					}
				}
			}

			podGroupNames := sets.New[string]()
			for _, job := range jobs {
				podGroup := waitForPodGroup(ctx, t, clientSet, job, false, wait.ForeverTestTimeout)
				podGroupNames.Insert(podGroup.Name)
				if ref := podGroup.Spec.WorkloadRef; ref == nil || ref.WorkloadName != workloadName || ref.TemplateName != templateName {
					t.Errorf("Job %s: PodGroup workloadRef = %+v, want workload %q template %q", job.Name, ref, workloadName, templateName)
				}
				if gang := podGroup.Spec.SchedulingPolicy.Gang; gang == nil || gang.MinCount != templateMinCount {
					t.Errorf("Job %s: PodGroup gang = %+v, want minCount %d from the template", job.Name, gang, templateMinCount)
				}
				for _, ref := range podGroup.OwnerReferences {
					if ref.Kind == "Workload" {
						t.Errorf("Job %s: PodGroup links the external Workload %q as an owner", job.Name, ref.Name)
					}
				}
				if !metav1.IsControlledBy(podGroup, job) {
					t.Errorf("Job %s: PodGroup is not controlled by the Job; ownerReferences %+v", job.Name, podGroup.OwnerReferences)
				}
				waitForWorkload(ctx, t, clientSet, job, true, wait.ForeverTestTimeout)

				validateJobsPodsStatusOnly(ctx, t, clientSet, job, "", podsByStatus{
					Active: int(parallelism), Ready: new(int32(0)), Terminating: new(int32(0)),
				})
				pods, err := getJobPods(ctx, t, clientSet, job, func(v1.PodStatus) bool { return true })
				if err != nil {
					t.Fatalf("Failed to get pods of Job %s: %v", job.Name, err)
				}
				for _, pod := range pods {
					if sg := pod.Spec.SchedulingGroup; sg == nil || sg.PodGroupName == nil || *sg.PodGroupName != podGroup.Name {
						t.Errorf("Job %s: pod %s schedulingGroup = %+v, want podGroupName %q", job.Name, pod.Name, sg, podGroup.Name)
					}
				}
			}
			if podGroupNames.Len() != len(jobs) {
				t.Errorf("Got %d distinct PodGroups for %d Jobs: %v", podGroupNames.Len(), len(jobs), sets.List(podGroupNames))
			}

			// The external Workload is neither adopted nor reconciled from spec.scheduling.
			wl, err := workloadClient.Get(ctx, workloadName, metav1.GetOptions{})
			if err != nil {
				t.Fatalf("Failed to get Workload %s: %v", workloadName, err)
			}
			for _, job := range jobs {
				for _, ref := range wl.OwnerReferences {
					if ref.UID == job.UID {
						t.Errorf("Workload %s is owned by Job %s", workloadName, job.Name)
					}
				}
			}
			if gang := wl.Spec.PodGroupTemplates[0].SchedulingPolicy.Gang; gang == nil || gang.MinCount != templateMinCount {
				t.Errorf("Workload %s template gang = %+v, want minCount %d unchanged", workloadName, gang, templateMinCount)
			}
		})
	}
}
