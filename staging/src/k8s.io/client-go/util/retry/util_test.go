/*
Copyright 2016 The Kubernetes Authors.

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

package retry

import (
	"context"
	stderrors "errors"
	"fmt"
	"testing"
	"time"

	"k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/util/wait"
)

func TestRetryOnConflict(t *testing.T) {
	opts := wait.Backoff{Factor: 1.0, Steps: 3}
	conflictErr := errors.NewConflict(schema.GroupResource{Resource: "test"}, "other", nil)

	// never returns
	err := RetryOnConflict(opts, func() error {
		return conflictErr
	})
	if err != conflictErr {
		t.Errorf("unexpected error: %v", err)
	}

	// returns immediately
	i := 0
	err = RetryOnConflict(opts, func() error {
		i++
		return nil
	})
	if err != nil || i != 1 {
		t.Errorf("unexpected error: %v", err)
	}

	// returns immediately on error
	testErr := fmt.Errorf("some other error")
	err = RetryOnConflict(opts, func() error {
		return testErr
	})
	if err != testErr {
		t.Errorf("unexpected error: %v", err)
	}

	// keeps retrying
	i = 0
	err = RetryOnConflict(opts, func() error {
		if i < 2 {
			i++
			return errors.NewConflict(schema.GroupResource{Resource: "test"}, "other", nil)
		}
		return nil
	})
	if err != nil || i != 2 {
		t.Errorf("unexpected error: %v", err)
	}
}

func TestRetryOnConflictPreservesContextErrorWithoutLastError(t *testing.T) {
	err := RetryOnConflict(DefaultBackoff, func() error {
		return context.Canceled
	})
	if !stderrors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", err)
	}
}

// --- OnErrorWithContext tests ---

func TestOnErrorWithContextCanceledBeforeFirstAttempt(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	calls := 0
	err := OnErrorWithContext(ctx, DefaultBackoff, func(error) bool { return true }, func(context.Context) error {
		calls++
		return nil
	})
	if !stderrors.Is(err, context.Canceled) {
		t.Errorf("expected context.Canceled, got %v", err)
	}
	if calls != 0 {
		t.Errorf("expected fn to run 0 times, ran %d times", calls)
	}
}

func TestOnErrorWithContextCanceledDuringBackoff(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	// A backoff long enough that the test only finishes in time if cancellation
	// interrupts the wait.
	backoff := wait.Backoff{Steps: 5, Duration: time.Hour, Factor: 1.0}
	conflictErr := errors.NewConflict(schema.GroupResource{Resource: "test"}, "other", nil)
	firstAttempt := make(chan struct{})
	calls := 0

	result := make(chan error, 1)
	go func() {
		result <- OnErrorWithContext(ctx, backoff, errors.IsConflict, func(context.Context) error {
			calls++
			if calls == 1 {
				close(firstAttempt)
			}
			return conflictErr
		})
	}()

	<-firstAttempt
	cancel()

	select {
	case err := <-result:
		if !stderrors.Is(err, context.Canceled) {
			t.Errorf("expected context.Canceled, got %v", err)
		}
		if errors.IsConflict(err) {
			t.Errorf("expected cancellation to be distinguishable from the earlier conflict, got %v", err)
		}
		if calls != 1 {
			t.Errorf("expected fn to run 1 time, ran %d times", calls)
		}
	case <-time.After(wait.ForeverTestTimeout):
		t.Fatal("OnErrorWithContext did not return promptly after cancellation")
	}
}

func TestOnErrorWithContextDeadlineExceeded(t *testing.T) {
	ctx, cancel := context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
	defer cancel()

	calls := 0
	err := OnErrorWithContext(ctx, DefaultBackoff, func(error) bool { return true }, func(context.Context) error {
		calls++
		return nil
	})
	if !stderrors.Is(err, context.DeadlineExceeded) {
		t.Errorf("expected context.DeadlineExceeded, got %v", err)
	}
	if calls != 0 {
		t.Errorf("expected fn to run 0 times, ran %d times", calls)
	}
}

type testContextKey struct{}

func TestOnErrorWithContextSucceedsAfterRetry(t *testing.T) {
	ctx := context.WithValue(context.Background(), testContextKey{}, "caller")
	retryableErr := fmt.Errorf("retryable")

	calls := 0
	err := OnErrorWithContext(ctx, wait.Backoff{Steps: 3, Factor: 1.0}, func(err error) bool { return stderrors.Is(err, retryableErr) }, func(fnCtx context.Context) error {
		calls++
		if got := fnCtx.Value(testContextKey{}); got != "caller" {
			t.Errorf("attempt %d: fn did not receive the caller's context, value = %v", calls, got)
		}
		if calls < 2 {
			return retryableErr
		}
		return nil
	})
	if err != nil {
		t.Errorf("unexpected error: %v", err)
	}
	if calls != 2 {
		t.Errorf("expected fn to run 2 times, ran %d times", calls)
	}
}

func TestOnErrorWithContextNonRetriableError(t *testing.T) {
	testErr := fmt.Errorf("some other error")

	calls := 0
	err := OnErrorWithContext(context.Background(), wait.Backoff{Steps: 3, Duration: time.Hour, Factor: 1.0}, func(error) bool { return false }, func(context.Context) error {
		calls++
		return testErr
	})
	if !stderrors.Is(err, testErr) {
		t.Errorf("expected %v, got %v", testErr, err)
	}
	if calls != 1 {
		t.Errorf("expected fn to run 1 time, ran %d times", calls)
	}
}

func TestOnErrorWithContextExhaustsRetries(t *testing.T) {
	var lastErr error
	calls := 0
	err := OnErrorWithContext(context.Background(), wait.Backoff{Steps: 3, Factor: 1.0}, func(error) bool { return true }, func(context.Context) error {
		calls++
		lastErr = fmt.Errorf("retryable error %d", calls)
		return lastErr
	})
	if !stderrors.Is(err, lastErr) {
		t.Errorf("expected the last retryable error %v, got %v", lastErr, err)
	}
	if calls != 3 {
		t.Errorf("expected fn to run 3 times, ran %d times", calls)
	}
}

func TestOnErrorWithContextZeroStepsPreservesWaitError(t *testing.T) {
	calls := 0
	err := OnErrorWithContext(context.Background(), wait.Backoff{Steps: 0}, func(error) bool { return true }, func(context.Context) error {
		calls++
		return nil
	})
	if !wait.Interrupted(err) {
		t.Errorf("expected the wait error, got %v", err)
	}
	if stderrors.Is(err, context.Canceled) || stderrors.Is(err, context.DeadlineExceeded) {
		t.Errorf("expected a timeout rather than a context error, got %v", err)
	}
	if calls != 0 {
		t.Errorf("expected fn to run 0 times, ran %d times", calls)
	}
}

func TestOnErrorWithContextReturnsNonRetriableErrorAfterRetry(t *testing.T) {
	retryableErr := fmt.Errorf("retryable")
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	tests := []struct {
		name          string
		nonRetriable  error
		expectedMatch error
	}{
		{
			// wait.Interrupted matches this error, so it must not be mistaken for retry exhaustion.
			name:          "error matching wait.Interrupted",
			nonRetriable:  fmt.Errorf("inner poll: %w", wait.ErrorInterrupted(stderrors.New("inner timeout"))),
			expectedMatch: nil,
		},
		{
			name:          "error wrapping context.Canceled",
			nonRetriable:  fmt.Errorf("request aborted: %w", context.Canceled),
			expectedMatch: context.Canceled,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			calls := 0
			err := OnErrorWithContext(ctx, wait.Backoff{Steps: 3, Factor: 1.0}, func(err error) bool { return stderrors.Is(err, retryableErr) }, func(context.Context) error {
				calls++
				if calls == 1 {
					return retryableErr
				}
				return tc.nonRetriable
			})
			if !stderrors.Is(err, tc.nonRetriable) {
				t.Errorf("expected %v, got %v", tc.nonRetriable, err)
			}
			if tc.expectedMatch != nil && !stderrors.Is(err, tc.expectedMatch) {
				t.Errorf("expected error to match %v, got %v", tc.expectedMatch, err)
			}
			if calls != 2 {
				t.Errorf("expected fn to run 2 times, ran %d times", calls)
			}
		})
	}
}

// --- RetryOnConflictWithContext tests ---

func TestRetryOnConflictWithContext(t *testing.T) {
	opts := wait.Backoff{Factor: 1.0, Steps: 3}
	conflictErr := errors.NewConflict(schema.GroupResource{Resource: "test"}, "other", nil)
	ctx := context.Background()

	// never succeeds
	calls := 0
	err := RetryOnConflictWithContext(ctx, opts, func(context.Context) error {
		calls++
		return conflictErr
	})
	if !stderrors.Is(err, conflictErr) || calls != 3 {
		t.Errorf("expected %v after 3 calls, got %v after %d calls", conflictErr, err, calls)
	}

	// returns immediately on a non-conflict error
	testErr := fmt.Errorf("some other error")
	calls = 0
	err = RetryOnConflictWithContext(ctx, opts, func(context.Context) error {
		calls++
		return testErr
	})
	if !stderrors.Is(err, testErr) || calls != 1 {
		t.Errorf("expected %v after 1 call, got %v after %d calls", testErr, err, calls)
	}

	// retries conflicts until success
	calls = 0
	err = RetryOnConflictWithContext(ctx, opts, func(context.Context) error {
		calls++
		if calls < 3 {
			return conflictErr
		}
		return nil
	})
	if err != nil || calls != 3 {
		t.Errorf("expected success after 3 calls, got %v after %d calls", err, calls)
	}

	// a non-conflict error after a conflict is returned without further retries
	calls = 0
	err = RetryOnConflictWithContext(ctx, opts, func(context.Context) error {
		calls++
		if calls == 1 {
			return conflictErr
		}
		return testErr
	})
	if !stderrors.Is(err, testErr) || calls != 2 {
		t.Errorf("expected %v after 2 calls, got %v after %d calls", testErr, err, calls)
	}
}
