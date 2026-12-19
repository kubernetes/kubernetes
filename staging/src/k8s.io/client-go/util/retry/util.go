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
	"time"

	"k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/util/wait"
)

// DefaultRetry is the recommended retry for a conflict where multiple clients
// are making changes to the same resource.
var DefaultRetry = wait.Backoff{
	Steps:    5,
	Duration: 10 * time.Millisecond,
	Factor:   1.0,
	Jitter:   0.1,
}

// DefaultBackoff is the recommended backoff for a conflict where a client
// may be attempting to make an unrelated modification to a resource under
// active management by one or more controllers.
var DefaultBackoff = wait.Backoff{
	Steps:    4,
	Duration: 10 * time.Millisecond,
	Factor:   5.0,
	Jitter:   0.1,
}

// OnError allows the caller to retry fn in case the error returned by fn is retriable
// according to the provided function. backoff defines the maximum retries and the wait
// interval between two retries.
func OnError(backoff wait.Backoff, retriable func(error) bool, fn func() error) error {
	return OnErrorWithContext(context.Background(), backoff, retriable, func(_ context.Context) error {
		return fn()
	})
}

// RetryOnConflict is used to make an update to a resource when you have to worry about
// conflicts caused by other code making unrelated updates to the resource at the same
// time. fn should fetch the resource to be modified, make appropriate changes to it, try
// to update it, and return (unmodified) the error from the update function. On a
// successful update, RetryOnConflict will return nil. If the update function returns a
// "Conflict" error, RetryOnConflict will wait some amount of time as described by
// backoff, and then try again. On a non-"Conflict" error, or if it retries too many times
// and gives up, RetryOnConflict will return an error to the caller.
//
//	err := retry.RetryOnConflict(retry.DefaultRetry, func() error {
//	    // Fetch the resource here; you need to refetch it on every try, since
//	    // if you got a conflict on the last update attempt then you need to get
//	    // the current version before making your own changes.
//	    pod, err := c.Pods("mynamespace").Get(name, metav1.GetOptions{})
//	    if err != nil {
//	        return err
//	    }
//
//	    // Make whatever updates to the resource are needed
//	    pod.Status.Phase = v1.PodFailed
//
//	    // Try to update
//	    _, err = c.Pods("mynamespace").UpdateStatus(pod)
//	    // You have to return err itself here (not wrapped inside another error)
//	    // so that RetryOnConflict can identify it correctly.
//	    return err
//	})
//	if err != nil {
//	    // May be conflict if max retries were hit, or may be something unrelated
//	    // like permissions or a network error
//	    return err
//	}
//	...
//
// TODO: Make Backoff an interface?
func RetryOnConflict(backoff wait.Backoff, fn func() error) error {
	return OnError(backoff, errors.IsConflict, fn)
}

// OnErrorWithContext is like OnError but accepts a context and passes it to fn.
// If the context is cancelled or its deadline is exceeded while waiting between
// retries, the context error is returned immediately without waiting for the
// full backoff duration to elapse.
//
// If ctx is done before an attempt starts or while waiting between attempts, the
// context error (context.Canceled or context.DeadlineExceeded) is returned, even
// if an earlier attempt returned a retriable error. If fn returns a non-retriable
// error, that error is returned immediately. If all attempts return retriable
// errors, the last retriable error is returned.
func OnErrorWithContext(ctx context.Context, backoff wait.Backoff, retriable func(error) bool, fn func(ctx context.Context) error) error {
	var lastErr, terminalErr error
	err := wait.ExponentialBackoffWithContext(ctx, backoff, func(ctx context.Context) (bool, error) {
		err := fn(ctx)
		switch {
		case err == nil:
			return true, nil
		case retriable(err):
			lastErr = err
			return false, nil
		default:
			terminalErr = err
			return false, err
		}
	})
	// Substitute the last retriable error only when the backoff ran out of steps.
	// Context errors must stay visible to callers — that is the main reason to
	// use a context-aware variant — and terminal errors returned by fn must not
	// be replaced either (even if they happen to match wait.Interrupted, e.g.
	// because fn wraps another wait helper).
	if err != nil && terminalErr == nil && lastErr != nil &&
		!stderrors.Is(err, context.Canceled) && !stderrors.Is(err, context.DeadlineExceeded) {
		err = lastErr
	}
	return err
}

// RetryOnConflictWithContext is like RetryOnConflict but accepts a context and
// passes it to fn. If the context is cancelled or its deadline is exceeded
// while waiting between retries, the context error is returned immediately
// without waiting for the full backoff duration to elapse. See
// OnErrorWithContext for how errors are returned.
//
//	err := retry.RetryOnConflictWithContext(ctx, retry.DefaultRetry, func(ctx context.Context) error {
//	    pod, err := c.Pods("mynamespace").Get(ctx, name, metav1.GetOptions{})
//	    if err != nil {
//	        return err
//	    }
//	    pod.Status.Phase = v1.PodFailed
//	    _, err = c.Pods("mynamespace").UpdateStatus(ctx, pod)
//	    return err
//	})
func RetryOnConflictWithContext(ctx context.Context, backoff wait.Backoff, fn func(ctx context.Context) error) error {
	return OnErrorWithContext(ctx, backoff, errors.IsConflict, fn)
}
