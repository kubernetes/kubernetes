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

package prober

import (
	"context"
	"fmt"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"

	v1 "k8s.io/api/core/v1"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/client-go/tools/record"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	"k8s.io/ktesting"
	"k8s.io/kubernetes/pkg/features"
	kubecontainer "k8s.io/kubernetes/pkg/kubelet/container"
	"k8s.io/kubernetes/pkg/kubelet/prober/results"
	"k8s.io/kubernetes/pkg/probe"
	"k8s.io/utils/exec"
)

func enableMutableProbes(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ContainerScopedProbes, true)
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DynamicContainers, true)
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.MutableContainerProbes, true)
}

func TestMutableBoundProbeLifecycle(t *testing.T) {
	enableMutableProbes(t)
	for _, typ := range []probeType{readiness, liveness, startup} {
		t.Run(typ.String(), func(t *testing.T) {
			ktesting.Init(t).SyncTest("", func(tCtx ktesting.TContext) {
				m := newTestContainerBoundManager(tCtx)
				defer m.CleanupPods(nil)
				pod := probedTestPod(typ)
				id := testID("mutable")
				status := runtimePodStatus(testContainerName, id, kubecontainer.ContainerStateRunning)
				startTestProbes(tCtx, m, pod, id)
				w := mustGetWorker(tCtx, m, pod.UID, testContainerName, typ)
				tCtx.Wait()
				updated := pod.DeepCopy()
				spec := probeSpec(typ, &updated.Spec.Containers[0])
				spec.TimeoutSeconds = 2
				spec.FailureThreshold = 2
				m.SyncPod(tCtx, updated, status)
				if got := mustGetWorker(tCtx, m, pod.UID, testContainerName, typ); got != w {
					tCtx.Fatal("configuration update replaced the worker")
				}
				tCtx.Wait()
				assertResult(tCtx, m, id, typ, initialValue(typ))
				wantResult := results.Failure
				if typ == readiness {
					testExecProber(m).set(probe.Success, nil)
					wantResult = results.Success
				}
				time.Sleep(time.Second)
				tCtx.Wait()
				assertResult(tCtx, m, id, typ, wantResult)
				old := <-m.resultsManager(typ).Updates()
				removed := pod.DeepCopy()
				removed.Spec.Containers[0].ReadinessProbe = nil
				removed.Spec.Containers[0].LivenessProbe = nil
				removed.Spec.Containers[0].StartupProbe = nil
				m.SyncPod(tCtx, removed, status)
				assertNoResult(tCtx, m, id, typ)
				if m.resultsManager(typ).IsCurrent(old) {
					tCtx.Fatal("removed probe result remains current")
				}
				m.SyncPod(tCtx, pod, status)
				if got := mustGetWorker(tCtx, m, pod.UID, testContainerName, typ); got != w {
					tCtx.Fatal("reenabling replaced the worker")
				}
				assertResult(tCtx, m, id, typ, results.Success)
				replacement := testID("replacement")
				m.SyncPod(tCtx, pod, runtimePodStatus(testContainerName, replacement, kubecontainer.ContainerStateRunning))
				if got := mustGetWorker(tCtx, m, pod.UID, testContainerName, typ); got == w || got.containerID != replacement {
					tCtx.Fatal("replacement did not get its own worker")
				}
				assertNoResult(tCtx, m, id, typ)
			})
		})
	}
}

func TestMutableReadinessAdditionPreservesReady(t *testing.T) {
	enableMutableProbes(t)
	ktesting.Init(t).SyncTest("", func(tCtx ktesting.TContext) {
		m := newTestContainerBoundManager(tCtx)
		defer m.CleanupPods(nil)
		pod := probedTestPod()
		id := testID("running")
		status := runtimePodStatus(testContainerName, id, kubecontainer.ContainerStateRunning)
		startTestProbes(tCtx, m, pod, id)
		apiStatus := v1.PodStatus{ContainerStatuses: []v1.ContainerStatus{reportedStatus(id.String(), nil, true)}}
		checkReady := func(p *v1.Pod, ready bool) {
			tCtx.Helper()
			tCtx.Wait()
			m.UpdatePodStatus(tCtx, p, nil, &apiStatus)
			assertContainerStatus(tCtx, apiStatus.ContainerStatuses[0], true, ready)
		}
		updated := pod.DeepCopy()
		setTestProbe(updated, readiness, v1.Probe{InitialDelaySeconds: 5, FailureThreshold: 2})
		m.SyncPod(tCtx, updated, status)
		checkReady(updated, true)
		time.Sleep(5 * time.Second)
		checkReady(updated, true)
		time.Sleep(time.Second)
		checkReady(updated, false)

		m.SyncPod(tCtx, pod, status)
		checkReady(pod, true)
		m.SyncPod(tCtx, updated, status)
		checkReady(updated, true)
		time.Sleep(time.Second)
		checkReady(updated, false)
	})
}

func TestMutableProbeChangeEvents(t *testing.T) {
	enableMutableProbes(t)
	ktesting.Init(t).SyncTest("", func(tCtx ktesting.TContext) {
		m := newTestContainerBoundManager(tCtx)
		defer m.CleanupPods(nil)
		recorder := record.NewFakeRecorder(10)
		m.prober.recorder = recorder
		pod := probedTestPod(startup, liveness)
		pod.Kind, pod.APIVersion = "Pod", "v1"
		pod.Spec.Containers[0].StartupProbe.InitialDelaySeconds = 60
		id := testID("running")
		status := runtimePodStatus(testContainerName, id, kubecontainer.ContainerStateRunning)
		startTestProbes(tCtx, m, pod, id)
		updated := pod.DeepCopy()
		updated.Spec.Containers[0].StartupProbe.TimeoutSeconds++
		updated.Spec.Containers[0].LivenessProbe = nil
		setTestProbe(updated, readiness, testProbeSpec)
		m.SyncPod(tCtx, updated, status)
		m.SyncPod(tCtx, updated.DeepCopy(), status)
		assertNoResult(tCtx, m, id, readiness)
		var got []string
		for len(recorder.Events) > 0 {
			got = append(got, <-recorder.Events)
		}
		assert.ElementsMatch(tCtx, []string{
			"Normal ContainerProbeChanged Updated Startup probe for container " + testContainerName,
			"Normal ContainerProbeChanged Added Readiness probe for container " + testContainerName,
			"Normal ContainerProbeChanged Removed Liveness probe for container " + testContainerName,
		}, got)
	})
}

func TestMutableStopProbesRetainsResultsUntilReconciliation(t *testing.T) {
	enableMutableProbes(t)
	ktesting.Init(t).SyncTest("", func(tCtx ktesting.TContext) {
		m := newTestContainerBoundManager(tCtx)
		defer m.CleanupPods(nil)
		pod := probedTestPod(readiness, liveness)
		id := testID("stopped")
		startTestProbes(tCtx, m, pod, id)
		m.StopProbes(id, kubecontainer.AllProbes)
		tCtx.Wait()

		assertResult(tCtx, m, id, readiness, results.Failure)
		assertResult(tCtx, m, id, liveness, results.Success)
		key := containerKey{pod.UID, testContainerName}
		if target, ok := m.targets[key]; !ok || target.containerID != id {
			tCtx.Fatal("stopping probes discarded the tracked mutable target")
		}

		m.SyncPod(tCtx, pod, runtimePodStatus(testContainerName, id, kubecontainer.ContainerStateExited))
		assertNoResult(tCtx, m, id, readiness, liveness)
		if _, ok := m.targets[key]; ok {
			tCtx.Fatal("reconciliation retained the exited container's mutable target")
		}
		if got := trackedContainerCount(m); got != 0 {
			tCtx.Fatalf("tracked container count after exit = %d, want 0", got)
		}
	})
}

func TestMutableStartupUsesLatestConfiguration(t *testing.T) {
	enableMutableProbes(t)
	ktesting.Init(t).SyncTest("", func(tCtx ktesting.TContext) {
		m := newTestContainerBoundManager(tCtx)
		defer m.CleanupPods(nil)
		pod := probedTestPod(startup, readiness, liveness)
		id := testID("startup")
		status := runtimePodStatus(testContainerName, id, kubecontainer.ContainerStateRunning)
		startTestProbes(tCtx, m, pod, id)
		tCtx.Wait()
		updated := pod.DeepCopy()
		updated.Spec.Containers[0].ReadinessProbe.SuccessThreshold = 2
		m.SyncPod(tCtx, updated, status)
		// A repeated runtime hook must not replace the reconciled configuration.
		startTestProbes(tCtx, m, pod, id)
		testExecProber(m).set(probe.Success, nil)
		time.Sleep(time.Second)
		tCtx.Wait()
		w := mustGetWorker(tCtx, m, pod.UID, testContainerName, readiness)
		assertResult(tCtx, m, id, readiness, results.Failure)
		time.Sleep(time.Second)
		tCtx.Wait()
		assertResult(tCtx, m, id, readiness, results.Success)
		completed := mustGetWorker(tCtx, m, pod.UID, testContainerName, startup)
		updated = updated.DeepCopy()
		updated.Spec.Containers[0].StartupProbe.TimeoutSeconds = 42
		updated.Spec.Containers[0].StartupProbe.FailureThreshold = 1
		testExecProber(m).set(probe.Failure, nil)
		m.SyncPod(tCtx, updated, status)
		time.Sleep(time.Second)
		tCtx.Wait()
		assertResult(tCtx, m, id, startup, results.Success)
		m.StopLivenessAndStartup(updated)
		// A startup callback arriving after termination must not restart probing.
		m.onStartupSucceeded(completed)
		for _, typ := range []probeType{startup, liveness} {
			if _, ok := getContainerBoundWorker(m, pod.UID, testContainerName, typ); ok {
				tCtx.Fatalf("late startup callback left a %v worker after termination", typ)
			}
		}
		if got, ok := getContainerBoundWorker(m, pod.UID, testContainerName, readiness); !ok || got != w {
			tCtx.Fatal("termination stopped or replaced readiness worker")
		}
	})
}

type mutableHeldCall struct {
	canceled <-chan struct{}
	command  string
}
type mutableHeldRunner struct {
	calls   chan mutableHeldCall
	release chan struct{}
}

func (r *mutableHeldRunner) RunInContainer(ctx context.Context, _ kubecontainer.ContainerID, command []string, _ time.Duration) ([]byte, error) {
	r.calls <- mutableHeldCall{ctx.Done(), command[0]}
	<-r.release
	return []byte("ok"), nil
}

func TestMutableBoundCancellation(t *testing.T) {
	enableMutableProbes(t)
	for _, action := range []string{"handler", "remove", "replace", "stop"} {
		t.Run(action, func(t *testing.T) {
			ktesting.Init(t).SyncTest("", func(tCtx ktesting.TContext) {
				m := newTestContainerBoundManager(tCtx)
				runner := &mutableHeldRunner{make(chan mutableHeldCall, 10), make(chan struct{})}
				m.prober = newProber(runner, &record.FakeRecorder{})
				pod := probedTestPod(readiness)
				pod.Spec.Containers[0].ReadinessProbe.Exec.Command = []string{"old"}
				id := testID("held")
				status := runtimePodStatus(testContainerName, id, kubecontainer.ContainerStateRunning)
				startTestProbes(tCtx, m, pod, id)
				call := <-runner.calls
				updated := pod.DeepCopy()
				switch action {
				case "handler":
					updated.Spec.Containers[0].ReadinessProbe.Exec.Command = []string{"new"}
					m.SyncPod(tCtx, updated, status)
				case "remove":
					updated.Spec.Containers[0].ReadinessProbe = nil
					m.SyncPod(tCtx, updated, status)
					reenabled := pod.DeepCopy()
					reenabled.Spec.Containers[0].ReadinessProbe.Exec.Command = []string{"new"}
					m.SyncPod(tCtx, reenabled, status)
				case "replace":
					m.SyncPod(tCtx, updated, runtimePodStatus(testContainerName, testID("new"), kubecontainer.ContainerStateRunning))
				case "stop":
					m.RemovePod(pod)
				}
				<-call.canceled
				tCtx.Wait()
				if action == "handler" || action == "remove" {
					if len(runner.calls) != 0 {
						tCtx.Fatal("configuration change overlapped a cancelled call")
					}
					runner.release <- struct{}{}
					next := <-runner.calls
					if next.command != "new" {
						tCtx.Fatalf("probe after update ran %q, want new", next.command)
					}
					want := results.Failure
					if action == "remove" {
						want = results.Success
					}
					assertResult(tCtx, m, id, readiness, want)
				}
				m.RemovePod(pod)
				close(runner.release)
				tCtx.Wait()
				assertNoResult(tCtx, m, id, readiness)
				assertNoResult(tCtx, m, testID("new"), readiness)
			})
		})
	}
}

func TestMutableBoundSchedule(t *testing.T) {
	enableMutableProbes(t)
	for _, change := range []string{"period", "overdue period", "initial delay", "handler"} {
		t.Run(change, func(t *testing.T) {
			ktesting.Init(t).SyncTest("", func(tCtx ktesting.TContext) {
				m := newTestContainerBoundManager(tCtx)
				defer m.CleanupPods(nil)
				handler := &countingExecProber{result: probe.Success}
				m.prober.exec = handler
				pod := probedTestPod(readiness)
				spec := pod.Spec.Containers[0].ReadinessProbe
				spec.PeriodSeconds = 100
				if change == "initial delay" {
					spec.InitialDelaySeconds = 100
				}
				id := testID("schedule")
				startTestProbes(tCtx, m, pod, id)
				time.Sleep(6 * time.Second)
				tCtx.Wait()
				before := handler.count()
				wantBefore := 1
				if change == "initial delay" {
					wantBefore = 0
				}
				if before != wantBefore {
					tCtx.Fatalf("%d probes before update, want %d", before, wantBefore)
				}
				updated := pod.DeepCopy()
				spec = updated.Spec.Containers[0].ReadinessProbe
				var wait time.Duration
				switch change {
				case "period":
					spec.PeriodSeconds = 8
					wait = 3 * time.Second // First probe completed at t=1.
				case "overdue period":
					spec.PeriodSeconds = 3
				case "initial delay":
					spec.InitialDelaySeconds = 8
					wait = 2 * time.Second // Initial delay is measured from container start.
				case "handler":
					spec.TimeoutSeconds = 2
					spec.PeriodSeconds = 200
				}
				m.SyncPod(tCtx, updated, runtimePodStatus(testContainerName, id, kubecontainer.ContainerStateRunning))
				if wait > 0 {
					time.Sleep(wait - time.Nanosecond)
					tCtx.Wait()
					if got := handler.count(); got != before {
						tCtx.Fatalf("%d probes before new deadline, want %d", got, before)
					}
					time.Sleep(time.Nanosecond)
				}
				tCtx.Wait()
				if got := handler.count(); got != before+1 {
					tCtx.Fatalf("%d probes at new deadline, want %d", got, before+1)
				}
			})
		})
	}
}

func TestMutableBoundFeatureGate(t *testing.T) {
	for _, enabled := range []bool{false, true} {
		t.Run(fmt.Sprint(enabled), func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ContainerScopedProbes, true)
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DynamicContainers, true)
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.MutableContainerProbes, enabled)
			ktesting.Init(t).SyncTest("", func(tCtx ktesting.TContext) {
				m := newTestContainerBoundManager(tCtx)
				defer m.CleanupPods(nil)
				// Keep the container tracked when readiness is removed, even with mutable probes disabled.
				pod := probedTestPod(readiness, liveness)
				id := testID("gate")
				startTestProbes(tCtx, m, pod, id)
				updated := pod.DeepCopy()
				updated.Spec.Containers[0].ReadinessProbe = nil
				m.SyncPod(tCtx, updated, runtimePodStatus(testContainerName, id, kubecontainer.ContainerStateRunning))
				_, cached := m.readinessManager.Get(id)
				if cached == enabled {
					tCtx.Fatalf("cached result=%v with mutable gate=%v", cached, enabled)
				}
			})
		})
	}
}

func TestMutableBoundPreservesTerminalFailure(t *testing.T) {
	enableMutableProbes(t)
	for _, typ := range []probeType{startup, liveness} {
		t.Run(typ.String(), func(t *testing.T) {
			ktesting.Init(t).SyncTest("", func(tCtx ktesting.TContext) {
				m := newTestContainerBoundManager(tCtx)
				defer m.CleanupPods(nil)
				pod := probedTestPod(typ)
				probeSpec(typ, &pod.Spec.Containers[0]).FailureThreshold = 1
				id := testID("failed")
				startTestProbes(tCtx, m, pod, id)
				tCtx.Wait()
				update := <-m.resultsManager(typ).Updates()
				changed := pod.DeepCopy()
				probeSpec(typ, &changed.Spec.Containers[0]).TimeoutSeconds = 12
				m.SyncPod(tCtx, changed, runtimePodStatus(testContainerName, id, kubecontainer.ContainerStateRunning))
				tCtx.Wait()
				if !m.resultsManager(typ).IsCurrent(update) {
					tCtx.Fatal("handler update discarded the published terminal failure")
				}
				testExecProber(m).set(probe.Success, nil)
				time.Sleep(2 * time.Second)
				tCtx.Wait()
				assertResult(tCtx, m, id, typ, results.Failure)
			})
		})
	}
}

func TestMutableBoundThresholdReset(t *testing.T) {
	enableMutableProbes(t)
	ktesting.Init(t).SyncTest("", func(tCtx ktesting.TContext) {
		m := newTestContainerBoundManager(tCtx)
		defer m.CleanupPods(nil)
		pod := probedTestPod(readiness)
		pod.Spec.Containers[0].ReadinessProbe.FailureThreshold = 3
		id := testID("threshold")
		testExecProber(m).set(probe.Success, nil)
		startTestProbes(tCtx, m, pod, id)
		time.Sleep(time.Second)
		tCtx.Wait()
		assertResult(tCtx, m, id, readiness, results.Success)
		testExecProber(m).set(probe.Failure, nil)
		time.Sleep(2 * time.Second)
		tCtx.Wait()
		status := runtimePodStatus(testContainerName, id, kubecontainer.ContainerStateRunning)
		changed := pod.DeepCopy()
		changed.Spec.Containers[0].ReadinessProbe.FailureThreshold = 2
		m.SyncPod(tCtx, changed, status)
		m.SyncPod(tCtx, pod, status)
		assertResult(tCtx, m, id, readiness, results.Success)
		time.Sleep(time.Second)
		tCtx.Wait()
		changed = pod.DeepCopy()
		changed.Spec.Containers[0].ReadinessProbe.InitialDelaySeconds = 1000
		m.SyncPod(tCtx, changed, status)
		time.Sleep(time.Second)
		tCtx.Wait()
		assertResult(tCtx, m, id, readiness, results.Success)
		time.Sleep(time.Second)
		tCtx.Wait()
		assertResult(tCtx, m, id, readiness, results.Failure)
	})
}

func TestMutableBoundSidecarAdoption(t *testing.T) {
	enableMutableProbes(t)
	ktesting.Init(t).SyncTest("", func(tCtx ktesting.TContext) {
		m := newTestContainerBoundManager(tCtx)
		defer m.CleanupPods(nil)
		pod := probedTestPod(startup, readiness)
		sidecar := pod.Spec.Containers[0]
		restart := v1.ContainerRestartPolicyAlways
		sidecar.RestartPolicy = &restart
		pod.Spec.InitContainers = []v1.Container{sidecar}
		pod.Spec.Containers = nil
		id := testID("sidecar")
		started := true
		pod.Status.InitContainerStatuses = []v1.ContainerStatus{reportedStatus(id.String(), &started, true)}
		pod.Status.Conditions = []v1.PodCondition{{Type: v1.PodReady, Status: v1.ConditionTrue}}
		status := runtimePodStatus(testContainerName, id, kubecontainer.ContainerStateRunning)
		m.SyncPod(tCtx, pod, status)
		assertResult(tCtx, m, id, startup, results.Success)
		assertResult(tCtx, m, id, readiness, results.Success)
		updated := pod.DeepCopy()
		updated.Spec.InitContainers[0].ReadinessProbe = nil
		m.SyncPod(tCtx, updated, status)
		assertNoResult(tCtx, m, id, readiness)
		updated = updated.DeepCopy()
		updated.Status.InitContainerStatuses[0].State.Running = &v1.ContainerStateRunning{}
		m.UpdatePodStatus(tCtx, updated, &pod.Status, &updated.Status)
		assertContainerStatus(tCtx, updated.Status.InitContainerStatuses[0], true, true)
		updated.Spec.InitContainers[0].ReadinessProbe = pod.Spec.InitContainers[0].ReadinessProbe.DeepCopy()
		m.SyncPod(tCtx, updated, status)
		assertResult(tCtx, m, id, readiness, results.Success)
	})
}

type mutableTimedProber struct{ calls chan time.Time }

func (p *mutableTimedProber) Probe(exec.Cmd) (probe.Result, string, error) {
	p.calls <- time.Now()
	time.Sleep(3 * time.Second)
	return probe.Success, "", nil
}

func TestContainerBoundWorkerPeriodDuringSlowProbe(t *testing.T) {
	for _, tc := range []struct {
		name         string
		mutable      bool
		updatePeriod int32
		wantInterval time.Duration
	}{
		{name: "fixed ticker cadence", wantInterval: 10 * time.Second},
		{name: "period after completion", mutable: true, wantInterval: 13 * time.Second},
		{name: "period changed during attempt", mutable: true, updatePeriod: 4, wantInterval: 7 * time.Second},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if tc.mutable {
				enableMutableProbes(t)
			} else {
				featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.MutableContainerProbes, false)
			}
			ktesting.Init(t).SyncTest("", func(tCtx ktesting.TContext) {
				m := newTestContainerBoundManager(tCtx)
				defer m.CleanupPods(nil)
				p := &mutableTimedProber{calls: make(chan time.Time, 2)}
				m.prober.exec = p
				pod := probedTestPod(readiness)
				pod.Spec.Containers[0].ReadinessProbe.PeriodSeconds = 10
				id := testID("timing")
				startTestProbes(tCtx, m, pod, id)
				first := <-p.calls
				if tc.updatePeriod != 0 {
					updated := pod.DeepCopy()
					updated.Spec.Containers[0].ReadinessProbe.PeriodSeconds = tc.updatePeriod
					m.SyncPod(tCtx, updated, runtimePodStatus(testContainerName, id, kubecontainer.ContainerStateRunning))
				}
				second := <-p.calls
				if got := second.Sub(first); got != tc.wantInterval {
					tCtx.Fatalf("probe interval = %v, want %v", got, tc.wantInterval)
				}
				assertResult(tCtx, m, id, readiness, results.Success)
				time.Sleep(3 * time.Second)
				tCtx.Wait()
			})
		})
	}
}

func TestMutableStartupAdditionAppliesOnNextContainer(t *testing.T) {
	enableMutableProbes(t)
	ktesting.Init(t).SyncTest("", func(tCtx ktesting.TContext) {
		m := newTestContainerBoundManager(tCtx)
		defer m.CleanupPods(nil)
		pod := probedTestPod()
		id := testID("started")
		startTestProbes(tCtx, m, pod, id)
		updated := pod.DeepCopy()
		setTestProbe(updated, startup, testProbeSpec)
		setTestProbe(updated, readiness, testProbeSpec)
		m.SyncPod(tCtx, updated, runtimePodStatus(testContainerName, id, kubecontainer.ContainerStateRunning))
		assertResult(tCtx, m, id, startup, results.Success)
		if _, ok := getContainerBoundWorker(m, pod.UID, testContainerName, startup); ok {
			tCtx.Fatal("adding startup probed an already started container")
		}
		mustGetWorker(tCtx, m, pod.UID, testContainerName, readiness)
		replacement := testID("replacement")
		m.SyncPod(tCtx, updated, runtimePodStatus(testContainerName, replacement, kubecontainer.ContainerStateRunning))
		assertResult(tCtx, m, replacement, startup, results.Unknown)
		mustGetWorker(tCtx, m, pod.UID, testContainerName, startup)
		if _, ok := getContainerBoundWorker(m, pod.UID, testContainerName, readiness); ok {
			tCtx.Fatal("replacement readiness bypassed startup")
		}
	})
}
