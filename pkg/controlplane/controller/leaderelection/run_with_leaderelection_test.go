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

package leaderelection

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/client-go/kubernetes/fake"
	"k8s.io/client-go/rest"
	k8stesting "k8s.io/client-go/testing"
	"k8s.io/ktesting"
)

func TestWaitForNamespace(t *testing.T) {
	tCtx := ktesting.Init(t)

	responseCases := []struct {
		name            string
		responses       []error // nil means namespace exists
		expectedCalls   int32
		expectedElapsed time.Duration
	}{
		{
			name:            "namespace already exists",
			responses:       []error{nil},
			expectedCalls:   1,
			expectedElapsed: 0,
		},
		{
			name: "retries on not found until namespace exists",
			responses: []error{
				apierrors.NewNotFound(schema.GroupResource{Resource: "namespaces"}, metav1.NamespaceSystem),
				apierrors.NewNotFound(schema.GroupResource{Resource: "namespaces"}, metav1.NamespaceSystem),
				apierrors.NewNotFound(schema.GroupResource{Resource: "namespaces"}, metav1.NamespaceSystem),
				nil,
			},
			expectedCalls:   4,
			expectedElapsed: 3 * namespaceWaitInterval,
		},
		{
			name: "retries on transient error then not found until namespace exists",
			responses: []error{
				apierrors.NewServiceUnavailable("apiserver starting"),
				apierrors.NewNotFound(schema.GroupResource{Resource: "namespaces"}, metav1.NamespaceSystem),
				nil,
			},
			expectedCalls:   3,
			expectedElapsed: 2 * namespaceWaitInterval,
		},
		{
			name: "prolonged not found logs periodic status",
			responses: func() []error {
				res := make([]error, 102)
				for i := range 101 {
					res[i] = apierrors.NewNotFound(schema.GroupResource{Resource: "namespaces"}, metav1.NamespaceSystem)
				}
				res[101] = nil
				return res
			}(),
			expectedCalls:   102,
			expectedElapsed: 101 * namespaceWaitInterval,
		},
		{
			name: "repeated transient errors rate-limit and re-log",
			responses: func() []error {
				res := make([]error, 102)
				for i := range 101 {
					res[i] = apierrors.NewServiceUnavailable("apiserver starting")
				}
				res[101] = nil
				return res
			}(),
			expectedCalls:   102,
			expectedElapsed: 101 * namespaceWaitInterval,
		},
	}

	for _, tc := range responseCases {
		tCtx.SyncTest(tc.name, func(tCtx ktesting.TContext) {
			client := fake.NewSimpleClientset()
			var calls atomic.Int32
			client.PrependReactor("get", "namespaces", func(action k8stesting.Action) (bool, runtime.Object, error) {
				idx := int(calls.Add(1)) - 1
				if idx >= len(tc.responses) {
					tCtx.Errorf("unexpected extra Get call #%d", idx+1)
					return true, nil, apierrors.NewInternalError(errors.New("unexpected extra call"))
				}
				if err := tc.responses[idx]; err != nil {
					return true, nil, err
				}
				return true, &corev1.Namespace{
					ObjectMeta: metav1.ObjectMeta{Name: metav1.NamespaceSystem},
				}, nil
			})

			start := time.Now()
			err := waitForNamespace(tCtx, client.CoreV1().Namespaces(), metav1.NamespaceSystem)
			elapsed := time.Since(start)
			if err != nil {
				tCtx.Fatalf("expected nil error, got %v", err)
			}
			if got := calls.Load(); got != tc.expectedCalls {
				tCtx.Fatalf("expected %d Get calls, got %d", tc.expectedCalls, got)
			}
			if elapsed != tc.expectedElapsed {
				tCtx.Fatalf("expected elapsed %v, got %v", tc.expectedElapsed, elapsed)
			}
			for i, action := range client.Actions() {
				getAction, ok := action.(k8stesting.GetAction)
				if !ok {
					tCtx.Fatalf("action %d: expected GetAction, got %T", i, action)
				}
				if getAction.GetName() != metav1.NamespaceSystem {
					tCtx.Fatalf("action %d: expected namespace %q, got %q", i, metav1.NamespaceSystem, getAction.GetName())
				}
			}
		})
	}

	tCtx.SyncTest("context already canceled", func(tCtx ktesting.TContext) {
		cancelCtx, cancel := context.WithCancel(tCtx)
		cancel()

		client := fake.NewSimpleClientset()
		var calls atomic.Int32
		client.PrependReactor("get", "namespaces", func(action k8stesting.Action) (bool, runtime.Object, error) {
			calls.Add(1)
			return true, nil, apierrors.NewNotFound(schema.GroupResource{Resource: "namespaces"}, metav1.NamespaceSystem)
		})

		start := time.Now()
		err := waitForNamespace(cancelCtx, client.CoreV1().Namespaces(), metav1.NamespaceSystem)
		elapsed := time.Since(start)
		if !errors.Is(err, context.Canceled) {
			tCtx.Fatalf("expected context.Canceled, got %v", err)
		}
		if got := calls.Load(); got != 0 {
			tCtx.Fatalf("expected 0 Get calls, got %d", got)
		}
		if elapsed != 0 {
			tCtx.Fatalf("expected elapsed 0, got %v", elapsed)
		}
	})

	tCtx.SyncTest("context deadline exceeded", func(tCtx ktesting.TContext) {
		deadlineCtx, cancel := context.WithTimeout(tCtx, 250*time.Millisecond)
		defer cancel()

		client := fake.NewSimpleClientset()
		var calls atomic.Int32
		client.PrependReactor("get", "namespaces", func(action k8stesting.Action) (bool, runtime.Object, error) {
			calls.Add(1)
			return true, nil, apierrors.NewNotFound(schema.GroupResource{Resource: "namespaces"}, metav1.NamespaceSystem)
		})

		start := time.Now()
		err := waitForNamespace(deadlineCtx, client.CoreV1().Namespaces(), metav1.NamespaceSystem)
		elapsed := time.Since(start)
		if !errors.Is(err, context.DeadlineExceeded) {
			tCtx.Fatalf("expected context.DeadlineExceeded, got %v", err)
		}
		if got := calls.Load(); got != 3 {
			tCtx.Fatalf("expected 3 Get calls, got %d", got)
		}
		if elapsed != 250*time.Millisecond {
			tCtx.Fatalf("expected elapsed 250ms, got %v", elapsed)
		}
	})

	tCtx.SyncTest("context canceled while waiting between retries", func(tCtx ktesting.TContext) {
		cancelCtx, cancel := context.WithCancel(tCtx)
		defer cancel()

		client := fake.NewSimpleClientset()
		var calls atomic.Int32
		client.PrependReactor("get", "namespaces", func(action k8stesting.Action) (bool, runtime.Object, error) {
			calls.Add(1)
			return true, nil, apierrors.NewNotFound(schema.GroupResource{Resource: "namespaces"}, metav1.NamespaceSystem)
		})

		start := time.Now()
		errCh := make(chan error, 1)
		go func() {
			errCh <- waitForNamespace(cancelCtx, client.CoreV1().Namespaces(), metav1.NamespaceSystem)
		}()

		tCtx.Wait()
		cancel()

		err := <-errCh
		elapsed := time.Since(start)
		if !errors.Is(err, context.Canceled) {
			tCtx.Fatalf("expected context.Canceled, got %v", err)
		}
		if elapsed != 0 {
			tCtx.Fatalf("expected elapsed 0, got %v", elapsed)
		}
		if got := calls.Load(); got != 1 {
			tCtx.Fatalf("expected 1 Get call, got %d", got)
		}
		actions := client.Actions()
		if len(actions) != 1 {
			tCtx.Fatalf("expected 1 client action, got %d", len(actions))
		}
		getAction, ok := actions[0].(k8stesting.GetAction)
		if !ok || getAction.GetName() != metav1.NamespaceSystem {
			tCtx.Fatalf("expected GetAction for %q, got %#v", metav1.NamespaceSystem, actions[0])
		}
	})

	tCtx.SyncTest("context canceled in-flight during Get", func(tCtx ktesting.TContext) {
		cancelCtx, cancel := context.WithCancel(tCtx)
		defer cancel()

		client := fake.NewSimpleClientset()
		var calls atomic.Int32
		client.PrependReactor("get", "namespaces", func(action k8stesting.Action) (bool, runtime.Object, error) {
			calls.Add(1)
			cancel()
			return true, nil, apierrors.NewServiceUnavailable("canceled in flight")
		})

		start := time.Now()
		err := waitForNamespace(cancelCtx, client.CoreV1().Namespaces(), metav1.NamespaceSystem)
		elapsed := time.Since(start)
		if !errors.Is(err, context.Canceled) {
			tCtx.Fatalf("expected context.Canceled, got %v", err)
		}
		if got := calls.Load(); got != 1 {
			tCtx.Fatalf("expected 1 Get call, got %d", got)
		}
		if elapsed != 0 {
			tCtx.Fatalf("expected elapsed 0, got %v", elapsed)
		}
	})
}

func TestRunWithLeaderElection(t *testing.T) {
	tCtx := ktesting.Init(t)
	timers := LeaderElectionTimers{
		LeaseDuration: 5 * time.Second,
		RenewDeadline: 3 * time.Second,
		RetryPeriod:   1 * time.Second,
	}

	tCtx.Run("nil config", func(tCtx ktesting.TContext) {
		var runnerCalled atomic.Bool
		RunWithLeaderElection(tCtx, nil, func() (func(context.Context, int), error) {
			runnerCalled.Store(true)
			return nil, nil
		}, timers)
		if runnerCalled.Load() {
			tCtx.Fatal("did not expect runner to be called for nil config")
		}
	})

	tCtx.Run("invalid config", func(tCtx ktesting.TContext) {
		var runnerCalled atomic.Bool
		invalidCfg := &rest.Config{
			Host:            "https://127.0.0.1",
			TLSClientConfig: rest.TLSClientConfig{CAData: []byte("invalid")},
		}
		RunWithLeaderElection(tCtx, invalidCfg, func() (func(context.Context, int), error) {
			runnerCalled.Store(true)
			return nil, nil
		}, timers)
		if runnerCalled.Load() {
			tCtx.Fatal("did not expect runner to be called for invalid config")
		}
	})

	tCtx.Run("waits for kube-system before attempting lease lock", func(tCtx ktesting.TContext) {
		cancelCtx, cancel := context.WithCancel(tCtx)
		defer cancel()

		var nsGets atomic.Int32
		var nsReady atomic.Bool
		var leaseReqs atomic.Int32
		var leaseBeforeNS atomic.Bool
		var sawUserAgent atomic.Bool

		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			switch {
			case r.Method == http.MethodGet && r.URL.Path == "/api/v1/namespaces/"+metav1.NamespaceSystem:
				if strings.Contains(r.UserAgent(), controllerName) {
					sawUserAgent.Store(true)
				}
				if nsGets.Add(1) < 3 {
					w.WriteHeader(http.StatusNotFound)
					_ = json.NewEncoder(w).Encode(apierrors.NewNotFound(corev1.Resource("namespaces"), metav1.NamespaceSystem).Status())
					return
				}
				nsReady.Store(true)
				w.WriteHeader(http.StatusOK)
				_ = json.NewEncoder(w).Encode(&corev1.Namespace{
					TypeMeta:   metav1.TypeMeta{APIVersion: "v1", Kind: "Namespace"},
					ObjectMeta: metav1.ObjectMeta{Name: metav1.NamespaceSystem},
				})
			case strings.HasPrefix(r.URL.Path, "/apis/coordination.k8s.io/"):
				if !nsReady.Load() {
					leaseBeforeNS.Store(true)
				}
				leaseReqs.Add(1)
				cancel()
				w.WriteHeader(http.StatusNotFound)
				_ = json.NewEncoder(w).Encode(apierrors.NewNotFound(schema.GroupResource{Group: "coordination.k8s.io", Resource: "leases"}, controllerName).Status())
			default:
				tCtx.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
				w.WriteHeader(http.StatusNotFound)
			}
		}))
		defer srv.Close()

		const originalTimeout = 30 * time.Second
		cfg := &rest.Config{
			Host:    srv.URL,
			Timeout: originalTimeout,
		}

		done := make(chan struct{})
		go func() {
			defer close(done)
			RunWithLeaderElection(cancelCtx, cfg, func() (func(context.Context, int), error) {
				return func(ctx context.Context, workers int) { <-ctx.Done() }, nil
			}, timers)
		}()

		select {
		case <-done:
		case <-time.After(wait.ForeverTestTimeout):
			tCtx.Fatal("timed out waiting for RunWithLeaderElection to return")
		}

		if cfg.Timeout != originalTimeout {
			tCtx.Fatalf("expected caller config.Timeout %v to be preserved, got %v", originalTimeout, cfg.Timeout)
		}
		if !sawUserAgent.Load() {
			tCtx.Fatalf("expected namespace GET User-Agent to contain %q", controllerName)
		}
		if leaseBeforeNS.Load() {
			tCtx.Fatal("observed lease request before kube-system namespace existed")
		}
		if got := nsGets.Load(); got < 3 {
			tCtx.Fatalf("expected at least 3 namespace GETs, got %d", got)
		}
		if got := leaseReqs.Load(); got < 1 {
			tCtx.Fatalf("expected at least 1 lease request after namespace existed, got %d", got)
		}
	})

	tCtx.Run("cancels while waiting for kube-system", func(tCtx ktesting.TContext) {
		cancelCtx, cancel := context.WithCancel(tCtx)
		defer cancel()

		var leaseReqs atomic.Int32
		var runnerCalled atomic.Bool
		firstNSGet := make(chan struct{})
		var once sync.Once

		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			switch {
			case r.Method == http.MethodGet && r.URL.Path == "/api/v1/namespaces/"+metav1.NamespaceSystem:
				once.Do(func() { close(firstNSGet) })
				w.WriteHeader(http.StatusNotFound)
				_ = json.NewEncoder(w).Encode(apierrors.NewNotFound(corev1.Resource("namespaces"), metav1.NamespaceSystem).Status())
			case strings.HasPrefix(r.URL.Path, "/apis/coordination.k8s.io/"):
				leaseReqs.Add(1)
				w.WriteHeader(http.StatusNotFound)
				_ = json.NewEncoder(w).Encode(apierrors.NewNotFound(schema.GroupResource{Group: "coordination.k8s.io", Resource: "leases"}, controllerName).Status())
			default:
				tCtx.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
				w.WriteHeader(http.StatusNotFound)
			}
		}))
		defer srv.Close()

		cfg := &rest.Config{Host: srv.URL}
		done := make(chan struct{})
		go func() {
			defer close(done)
			RunWithLeaderElection(cancelCtx, cfg, func() (func(context.Context, int), error) {
				runnerCalled.Store(true)
				return func(ctx context.Context, workers int) { <-ctx.Done() }, nil
			}, timers)
		}()

		select {
		case <-firstNSGet:
		case <-time.After(wait.ForeverTestTimeout):
			tCtx.Fatal("timed out waiting for first namespace GET")
		}
		cancel()

		select {
		case <-done:
		case <-time.After(wait.ForeverTestTimeout):
			tCtx.Fatal("timed out waiting for RunWithLeaderElection to return after cancellation")
		}

		if got := leaseReqs.Load(); got != 0 {
			tCtx.Fatalf("expected 0 lease requests, got %d", got)
		}
		if runnerCalled.Load() {
			tCtx.Fatal("did not expect runner to be called")
		}
	})
}
