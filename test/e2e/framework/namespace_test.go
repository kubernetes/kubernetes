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

package framework

import (
	"context"
	"errors"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	v1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"
)

func TestCreateTestingNSLabels(t *testing.T) {
	origVerifySA := TestContext.VerifyServiceAccount
	TestContext.VerifyServiceAccount = false
	t.Cleanup(func() {
		TestContext.VerifyServiceAccount = origVerifySA
	})

	tests := []struct {
		name      string
		baseName  string
		inLabels  map[string]string
		wantLabel string
	}{
		{
			name:      "nil labels gets framework label",
			baseName:  "my-test",
			inLabels:  nil,
			wantLabel: "my-test",
		},
		{
			name:      "custom labels gets framework label without mutating caller map",
			baseName:  "other-test",
			inLabels:  map[string]string{"custom": "val"},
			wantLabel: "other-test",
		},
		{
			name:      "explicit framework label is preserved",
			baseName:  "my-test",
			inLabels:  map[string]string{FrameworkNamespaceLabel: "explicit-val"},
			wantLabel: "explicit-val",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			client := fake.NewClientset()
			ns, err := CreateTestingNS(t.Context(), tc.baseName, client, tc.inLabels)
			if err != nil {
				t.Fatalf("CreateTestingNS failed: %v", err)
			}
			if got := ns.Labels[FrameworkNamespaceLabel]; got != tc.wantLabel {
				t.Errorf("expected label %q=%q, got %q", FrameworkNamespaceLabel, tc.wantLabel, got)
			}
			if got := ns.Labels["e2e-run"]; got != string(RunID) {
				t.Errorf("expected label e2e-run=%q, got %q", string(RunID), got)
			}
			if tc.inLabels != nil {
				if _, exists := tc.inLabels["e2e-run"]; exists {
					t.Errorf("CreateTestingNS mutated caller labels map")
				}
			}
		})
	}
}

func TestFrameworkCreateNamespaceLabels(t *testing.T) {
	origVerifySA := TestContext.VerifyServiceAccount
	origDockerCfg := TestContext.E2EDockerConfigFile
	origCreateNS := TestContext.CreateTestingNS
	TestContext.VerifyServiceAccount = false
	TestContext.E2EDockerConfigFile = ""
	TestContext.CreateTestingNS = nil
	t.Cleanup(func() {
		TestContext.VerifyServiceAccount = origVerifySA
		TestContext.E2EDockerConfigFile = origDockerCfg
		TestContext.CreateTestingNS = origCreateNS
	})

	client := fake.NewClientset()
	f := &Framework{
		BaseName:  "test-base",
		ClientSet: client,
	}

	ns, err := f.CreateNamespace(t.Context(), "extra-ns", nil)
	if err != nil {
		t.Fatalf("CreateNamespace failed: %v", err)
	}
	if got := ns.Labels[FrameworkNamespaceLabel]; got != "extra-ns" {
		t.Errorf("expected label %q=%q, got %q", FrameworkNamespaceLabel, "extra-ns", got)
	}

	ns2, err := f.CreateNamespace(t.Context(), "extra-ns", map[string]string{FrameworkNamespaceLabel: "custom-fw"})
	if err != nil {
		t.Fatalf("CreateNamespace failed: %v", err)
	}
	if got := ns2.Labels[FrameworkNamespaceLabel]; got != "custom-fw" {
		t.Errorf("expected label %q=%q, got %q", FrameworkNamespaceLabel, "custom-fw", got)
	}
}

func TestWaitForTerminatingFrameworkNamespaces(t *testing.T) {
	now := metav1.Now()

	t.Run("ignores active framework namespaces and terminating non-framework namespaces", func(t *testing.T) {
		client := fake.NewClientset(
			&v1.Namespace{
				ObjectMeta: metav1.ObjectMeta{
					Name:   "img-puller-1234",
					Labels: map[string]string{FrameworkNamespaceLabel: "img-puller"},
				},
				Status: v1.NamespaceStatus{Phase: v1.NamespaceActive},
			},
			&v1.Namespace{
				ObjectMeta: metav1.ObjectMeta{
					Name:              "user-terminating-ns",
					DeletionTimestamp: &now,
				},
				Status: v1.NamespaceStatus{Phase: v1.NamespaceTerminating},
			},
		)

		if err := waitForTerminatingFrameworkNamespaces(t.Context(), client, 5*time.Millisecond, 100*time.Millisecond); err != nil {
			t.Fatalf("expected no error, got: %v", err)
		}
	})

	t.Run("waits until terminating framework namespaces vanish", func(t *testing.T) {
		client := fake.NewClientset(
			&v1.Namespace{
				ObjectMeta: metav1.ObjectMeta{
					Name:              "parallel-test-1",
					Labels:            map[string]string{FrameworkNamespaceLabel: "parallel-test"},
					DeletionTimestamp: &now,
				},
				Status: v1.NamespaceStatus{Phase: v1.NamespaceTerminating},
			},
			&v1.Namespace{
				ObjectMeta: metav1.ObjectMeta{
					Name:   "parallel-test-2",
					Labels: map[string]string{FrameworkNamespaceLabel: "parallel-test"},
				},
				Status: v1.NamespaceStatus{Phase: v1.NamespaceTerminating},
			},
		)

		var listCalls atomic.Int32
		client.PrependReactor("list", "namespaces", func(action k8stesting.Action) (bool, runtime.Object, error) {
			if listCalls.Add(1) >= 3 {
				return true, &v1.NamespaceList{}, nil
			}
			return false, nil, nil
		})

		if err := waitForTerminatingFrameworkNamespaces(t.Context(), client, 5*time.Millisecond, time.Second); err != nil {
			t.Fatalf("expected no error after namespaces vanish, got: %v", err)
		}
		if got := listCalls.Load(); got < 3 {
			t.Errorf("expected at least 3 list polls before completion, got %d", got)
		}
	})

	t.Run("times out with stuck namespace names and wrapped deadline error", func(t *testing.T) {
		client := fake.NewClientset(
			&v1.Namespace{
				ObjectMeta: metav1.ObjectMeta{
					Name:              "stuck-ns-9999",
					Labels:            map[string]string{FrameworkNamespaceLabel: "stuck"},
					DeletionTimestamp: &now,
				},
				Status: v1.NamespaceStatus{Phase: v1.NamespaceTerminating},
			},
		)

		err := waitForTerminatingFrameworkNamespaces(t.Context(), client, 5*time.Millisecond, 30*time.Millisecond)
		if err == nil {
			t.Fatal("expected timeout error, got nil")
		}
		if !errors.Is(err, context.DeadlineExceeded) {
			t.Errorf("expected wrapped context.DeadlineExceeded, got: %v", err)
		}
		if !strings.Contains(err.Error(), "stuck-ns-9999") {
			t.Errorf("expected error to mention stuck namespace, got: %v", err)
		}
	})

	t.Run("wraps list error", func(t *testing.T) {
		wantErr := errors.New("apiserver unavailable")
		client := fake.NewClientset()
		client.PrependReactor("list", "namespaces", func(action k8stesting.Action) (bool, runtime.Object, error) {
			return true, nil, wantErr
		})

		err := waitForTerminatingFrameworkNamespaces(t.Context(), client, 5*time.Millisecond, 100*time.Millisecond)
		if err == nil {
			t.Fatal("expected error, got nil")
		}
		if !errors.Is(err, wantErr) {
			t.Errorf("expected wrapped error %v, got: %v", wantErr, err)
		}
	})
}
