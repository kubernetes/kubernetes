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

package flowcontrol

import (
	"context"
	"sync"
	"testing"
	"time"

	flowcontrol "k8s.io/api/flowcontrol/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/apiserver/pkg/endpoints/request"
	fq "k8s.io/apiserver/pkg/util/flowcontrol/fairqueuing"
	fqs "k8s.io/apiserver/pkg/util/flowcontrol/fairqueuing/queueset"
	"k8s.io/apiserver/pkg/util/flowcontrol/fairqueuing/testing/eventclock"
	"k8s.io/apiserver/pkg/util/flowcontrol/metrics"
	fcrequest "k8s.io/apiserver/pkg/util/flowcontrol/request"
	"k8s.io/client-go/informers"
	clientsetfake "k8s.io/client-go/kubernetes/fake"
	"k8s.io/utils/ptr"
)

// startTestController starts a controller that classifies the returned RequestDigest into "test-pl".
func startTestController(t *testing.T, serverConcurrencyLimit int) (*configController, *eventclock.Fake, RequestDigest) {
	t.Helper()

	var fsObj *flowcontrol.FlowSchema
	var plcObj *flowcontrol.PriorityLevelConfiguration
	cfgObjs := []runtime.Object{}

	plName := "test-pl"
	username := "test-user"
	fsName := "test-fs"
	lendable := int32(0)
	borrowingLimit := int32(0)
	fsObj = &flowcontrol.FlowSchema{
		ObjectMeta: metav1.ObjectMeta{
			Name: fsName,
		},
		Spec: flowcontrol.FlowSchemaSpec{
			MatchingPrecedence: 100,
			PriorityLevelConfiguration: flowcontrol.PriorityLevelConfigurationReference{
				Name: plName,
			},
			DistinguisherMethod: &flowcontrol.FlowDistinguisherMethod{
				Type: flowcontrol.FlowDistinguisherMethodByUserType,
			},
			Rules: []flowcontrol.PolicyRulesWithSubjects{{
				Subjects: []flowcontrol.Subject{{
					Kind: flowcontrol.SubjectKindUser,
					User: &flowcontrol.UserSubject{Name: username},
				}},
				NonResourceRules: []flowcontrol.NonResourcePolicyRule{{
					Verbs:           []string{"*"},
					NonResourceURLs: []string{"*"},
				}},
			}},
		},
	}
	plcObj = &flowcontrol.PriorityLevelConfiguration{
		ObjectMeta: metav1.ObjectMeta{
			Name: plName,
		},
		Spec: flowcontrol.PriorityLevelConfigurationSpec{
			Type: flowcontrol.PriorityLevelEnablementLimited,
			Limited: &flowcontrol.LimitedPriorityLevelConfiguration{
				NominalConcurrencyShares: ptr.To(int32(100)),
				LendablePercent:          &lendable,
				BorrowingLimitPercent:    &borrowingLimit,
				LimitResponse: flowcontrol.LimitResponse{
					Type: flowcontrol.LimitResponseTypeQueue,
					Queuing: &flowcontrol.QueuingConfiguration{
						Queues:           10,
						HandSize:         2,
						QueueLengthLimit: 10,
					},
				},
			},
		},
	}
	cfgObjs = append(cfgObjs, fsObj, plcObj)

	clientset := clientsetfake.NewSimpleClientset(cfgObjs...)
	informerFactory := informers.NewSharedInformerFactory(clientset, time.Second)
	flowcontrolClient := clientset.FlowcontrolV1()
	clk, _ := eventclock.NewFake(time.Now(), 0, nil)
	controller := newTestableController(TestableConfig{
		Name:                   "Controller",
		Clock:                  clk,
		AsFieldManager:         ConfigConsumerAsFieldManager,
		FoundToDangling:        func(found bool) bool { return !found },
		InformerFactory:        informerFactory,
		FlowcontrolClient:      flowcontrolClient,
		ServerConcurrencyLimit: serverConcurrencyLimit,
		ReqsGaugeVec:           metrics.PriorityLevelConcurrencyGaugeVec,
		ExecSeatsGaugeVec:      metrics.PriorityLevelExecutionSeatsGaugeVec,
		QueueSetFactory:        fqs.NewQueueSetFactory(clk),
	})

	stopCh := make(chan struct{})
	t.Cleanup(func() { close(stopCh) })

	informerFactory.Start(stopCh)
	status := informerFactory.WaitForCacheSync(stopCh)
	if names := unsynced(status); len(names) > 0 {
		t.Fatalf("WaitForCacheSync did not successfully complete, resources=%#v", names)
	}

	go func() {
		controller.Run(stopCh)
	}()

	// ensure that the controller has run its first loop.
	err := wait.PollUntilContextTimeout(context.Background(), 100*time.Millisecond, 5*time.Second, true, func(ctx context.Context) (bool, error) {
		return controller.hasPriorityLevelState(plcObj.Name), nil
	})
	if err != nil {
		t.Fatalf("expected the controller to reconcile the priority level configuration object: %s, error: %s", plcObj.Name, err)
	}

	reqInfo := &request.RequestInfo{
		IsResourceRequest: false,
		Path:              "/foobar",
		Verb:              "GET",
	}
	rd := RequestDigest{
		RequestInfo: reqInfo,
		User:        testUser{name: username},
	}
	return controller, clk, rd
}

// TestQueueWaitTimeLatencyTracker tests the queue wait times recorded by the P&F latency tracker
// when calling Handle.
func TestQueueWaitTimeLatencyTracker(t *testing.T) {
	metrics.Register()

	controller, clk, rd := startTestController(t, 24)

	noteFn := func(fs *flowcontrol.FlowSchema, plc *flowcontrol.PriorityLevelConfiguration, fd string) {}
	workEstr := func() fcrequest.WorkEstimate { return fcrequest.WorkEstimate{InitialSeats: 1} }

	// Add 1 second to the fake clock during QueueNoteFn
	startTime := clk.Now()
	newTime := startTime.Add(time.Second)
	qnf := fq.QueueNoteFn(func(bool) { clk.FakePassiveClock.SetTime(newTime) })
	ctx := request.WithLatencyTrackers(context.Background())
	controller.Handle(ctx, rd, noteFn, workEstr, qnf, func() {})

	latencyTracker, ok := request.LatencyTrackersFrom(ctx)
	if !ok {
		t.Fatalf("error getting latency tracker")
	}

	expectedLatency := time.Second // newTime - startTime
	latency := latencyTracker.APFQueueWaitTracker.GetLatency()
	if latency != expectedLatency {
		t.Errorf("unexpected latency, got %s, expected %s", latency, expectedLatency)
	}
}

// occupySeat holds a seat of "test-pl" with a request until the returned function or cleanup ends it.
func occupySeat(t *testing.T, controller *configController, rd RequestDigest) func() {
	t.Helper()

	noteFn := func(fs *flowcontrol.FlowSchema, plc *flowcontrol.PriorityLevelConfiguration, fd string) {}
	workEstr := func() fcrequest.WorkEstimate { return fcrequest.WorkEstimate{InitialSeats: 1} }

	ctx, cancel := context.WithCancel(context.Background())
	executing, hold, done := make(chan struct{}), make(chan struct{}), make(chan struct{})
	go func() {
		defer close(done)
		controller.Handle(ctx, rd, noteFn, workEstr, func(bool) {}, func() {
			close(executing)
			<-hold
		})
	}()
	release := sync.OnceFunc(func() {
		close(hold)
		cancel()
		<-done
	})
	t.Cleanup(release)
	select {
	case <-executing:
	case <-time.After(wait.ForeverTestTimeout):
		t.Fatal("the first request did not start executing")
	}
	return release
}

// TestQueueWaitDurationExecuteLabel tests the execute label of
// apiserver_flowcontrol_request_wait_duration_seconds at the three
// places where Handle records it.
func TestQueueWaitDurationExecuteLabel(t *testing.T) {
	metrics.Register()

	noteFn := func(fs *flowcontrol.FlowSchema, plc *flowcontrol.PriorityLevelConfiguration, fd string) {}
	workEstr := func() fcrequest.WorkEstimate { return fcrequest.WorkEstimate{InitialSeats: 1} }
	const header = `
		# HELP apiserver_flowcontrol_request_wait_duration_seconds [BETA] Length of time a request spent waiting in its queue
		# TYPE apiserver_flowcontrol_request_wait_duration_seconds histogram
`

	t.Run("canceled while queued", func(t *testing.T) {
		metrics.Reset()
		// With one seat, the second request has to wait in a queue.
		controller, clk, rd := startTestController(t, 1)
		occupySeat(t, controller, rd)

		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		var queued, executed bool
		qnf := fq.QueueNoteFn(func(inQueue bool) {
			if inQueue {
				queued = true
				clk.FakePassiveClock.SetTime(clk.Now().Add(2 * time.Second))
				cancel()
			}
		})
		controller.Handle(ctx, rd, noteFn, workEstr, qnf, func() { executed = true })
		if !queued || executed {
			t.Fatalf("expected the second request to be queued and not executed, got queued=%v, executed=%v", queued, executed)
		}

		// The first request ran without waiting. The second one waited 2s and did not run.
		expected := header + `
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="false",flow_schema="test-fs",priority_level="test-pl",le="0"} 0
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="false",flow_schema="test-fs",priority_level="test-pl",le="0.005"} 0
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="false",flow_schema="test-fs",priority_level="test-pl",le="0.02"} 0
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="false",flow_schema="test-fs",priority_level="test-pl",le="0.05"} 0
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="false",flow_schema="test-fs",priority_level="test-pl",le="0.1"} 0
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="false",flow_schema="test-fs",priority_level="test-pl",le="0.2"} 0
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="false",flow_schema="test-fs",priority_level="test-pl",le="0.5"} 0
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="false",flow_schema="test-fs",priority_level="test-pl",le="1"} 0
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="false",flow_schema="test-fs",priority_level="test-pl",le="2"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="false",flow_schema="test-fs",priority_level="test-pl",le="5"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="false",flow_schema="test-fs",priority_level="test-pl",le="10"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="false",flow_schema="test-fs",priority_level="test-pl",le="15"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="false",flow_schema="test-fs",priority_level="test-pl",le="30"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="false",flow_schema="test-fs",priority_level="test-pl",le="+Inf"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_sum{execute="false",flow_schema="test-fs",priority_level="test-pl"} 2
			apiserver_flowcontrol_request_wait_duration_seconds_count{execute="false",flow_schema="test-fs",priority_level="test-pl"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="0"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="0.005"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="0.02"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="0.05"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="0.1"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="0.2"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="0.5"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="1"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="2"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="5"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="10"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="15"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="30"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="+Inf"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_sum{execute="true",flow_schema="test-fs",priority_level="test-pl"} 0
			apiserver_flowcontrol_request_wait_duration_seconds_count{execute="true",flow_schema="test-fs",priority_level="test-pl"} 1
		`
		if err := metrics.GatherAndCompare(expected, "apiserver_flowcontrol_request_wait_duration_seconds"); err != nil {
			t.Error(err)
		}
	})

	t.Run("dispatched after waiting", func(t *testing.T) {
		metrics.Reset()
		controller, clk, rd := startTestController(t, 1)
		release := occupySeat(t, controller, rd)

		ctx, cancel := context.WithCancel(context.Background())
		queued, done := make(chan struct{}), make(chan struct{})
		var executed bool
		qnf := fq.QueueNoteFn(func(inQueue bool) {
			if inQueue {
				clk.FakePassiveClock.SetTime(clk.Now().Add(3 * time.Second))
				close(queued)
			}
		})
		go func() {
			defer close(done)
			controller.Handle(ctx, rd, noteFn, workEstr, qnf, func() { executed = true })
		}()
		t.Cleanup(func() {
			cancel()
			<-done
		})
		select {
		case <-queued:
		case <-time.After(wait.ForeverTestTimeout):
			t.Fatal("the second request was not queued")
		}
		release()
		select {
		case <-done:
		case <-time.After(wait.ForeverTestTimeout):
			t.Fatal("the second request did not finish")
		}
		if !executed {
			t.Fatal("expected the second request to be executed")
		}

		// The first request ran without waiting. The second one ran after waiting 3s.
		expected := header + `
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="0"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="0.005"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="0.02"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="0.05"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="0.1"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="0.2"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="0.5"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="1"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="2"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="5"} 2
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="10"} 2
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="15"} 2
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="30"} 2
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="+Inf"} 2
			apiserver_flowcontrol_request_wait_duration_seconds_sum{execute="true",flow_schema="test-fs",priority_level="test-pl"} 3
			apiserver_flowcontrol_request_wait_duration_seconds_count{execute="true",flow_schema="test-fs",priority_level="test-pl"} 2
		`
		if err := metrics.GatherAndCompare(expected, "apiserver_flowcontrol_request_wait_duration_seconds"); err != nil {
			t.Error(err)
		}
	})

	t.Run("rejected when the queues are full", func(t *testing.T) {
		metrics.Reset()
		controller, _, rd := startTestController(t, 1)
		occupySeat(t, controller, rd)

		// The hand of the flow has two queues, each with QueueLengthLimit 10.
		const queueCapacity = 2 * 10
		ctx, cancel := context.WithCancel(context.Background())
		var wg sync.WaitGroup
		t.Cleanup(func() {
			cancel()
			wg.Wait()
		})
		queued := make(chan struct{}, queueCapacity)
		for range queueCapacity {
			wg.Go(func() {
				controller.Handle(ctx, rd, noteFn, workEstr, func(inQueue bool) {
					if inQueue {
						queued <- struct{}{}
					}
				}, func() {})
			})
		}
		for range queueCapacity {
			select {
			case <-queued:
			case <-time.After(wait.ForeverTestTimeout):
				t.Fatal("a request was not queued")
			}
		}

		lastCtx, cancelLast := context.WithCancel(context.Background())
		defer cancelLast()
		var lastQueued, executed bool
		qnf := fq.QueueNoteFn(func(inQueue bool) {
			if inQueue {
				lastQueued = true
				cancelLast()
			}
		})
		controller.Handle(lastCtx, rd, noteFn, workEstr, qnf, func() { executed = true })
		if lastQueued || executed {
			t.Fatalf("expected the last request to be rejected, got queued=%v, executed=%v", lastQueued, executed)
		}

		// The first request ran without waiting. The last one was rejected
		// without waiting. The queued ones have not been observed yet.
		expected := header + `
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="false",flow_schema="test-fs",priority_level="test-pl",le="0"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="false",flow_schema="test-fs",priority_level="test-pl",le="0.005"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="false",flow_schema="test-fs",priority_level="test-pl",le="0.02"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="false",flow_schema="test-fs",priority_level="test-pl",le="0.05"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="false",flow_schema="test-fs",priority_level="test-pl",le="0.1"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="false",flow_schema="test-fs",priority_level="test-pl",le="0.2"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="false",flow_schema="test-fs",priority_level="test-pl",le="0.5"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="false",flow_schema="test-fs",priority_level="test-pl",le="1"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="false",flow_schema="test-fs",priority_level="test-pl",le="2"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="false",flow_schema="test-fs",priority_level="test-pl",le="5"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="false",flow_schema="test-fs",priority_level="test-pl",le="10"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="false",flow_schema="test-fs",priority_level="test-pl",le="15"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="false",flow_schema="test-fs",priority_level="test-pl",le="30"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="false",flow_schema="test-fs",priority_level="test-pl",le="+Inf"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_sum{execute="false",flow_schema="test-fs",priority_level="test-pl"} 0
			apiserver_flowcontrol_request_wait_duration_seconds_count{execute="false",flow_schema="test-fs",priority_level="test-pl"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="0"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="0.005"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="0.02"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="0.05"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="0.1"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="0.2"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="0.5"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="1"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="2"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="5"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="10"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="15"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="30"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_bucket{execute="true",flow_schema="test-fs",priority_level="test-pl",le="+Inf"} 1
			apiserver_flowcontrol_request_wait_duration_seconds_sum{execute="true",flow_schema="test-fs",priority_level="test-pl"} 0
			apiserver_flowcontrol_request_wait_duration_seconds_count{execute="true",flow_schema="test-fs",priority_level="test-pl"} 1
		`
		if err := metrics.GatherAndCompare(expected, "apiserver_flowcontrol_request_wait_duration_seconds"); err != nil {
			t.Error(err)
		}
	})
}
