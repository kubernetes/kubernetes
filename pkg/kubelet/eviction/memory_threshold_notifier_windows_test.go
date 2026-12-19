//go:build windows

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

package eviction

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"k8s.io/klog/v2/ktesting"
	evictionapi "k8s.io/kubernetes/pkg/kubelet/eviction/api"
	"k8s.io/kubernetes/pkg/kubelet/winstats"
)

func testMemoryThreshold(quantity string) evictionapi.Threshold {
	return evictionapi.Threshold{
		Signal:   evictionapi.SignalMemoryAvailable,
		Operator: evictionapi.OpLessThan,
		Value: evictionapi.ThresholdValue{
			Quantity: quantityMustParse(quantity),
		},
	}
}

func TestWindowsMemoryThresholdNotifierStartCancellation(t *testing.T) {
	t.Run("cancels promptly while waiting on default refresh interval", func(t *testing.T) {
		logger, tCtx := ktesting.NewTestContext(t)
		ctx, cancel := context.WithCancel(tCtx)
		defer cancel()

		notifier, err := NewMemoryThresholdNotifier(logger, testMemoryThreshold("1Gi"), "", nil, func(string) {})
		if err != nil {
			t.Fatalf("unexpected error creating notifier: %v", err)
		}

		done := make(chan struct{})
		go func() {
			defer close(done)
			notifier.Start(ctx)
		}()

		cancel()

		select {
		case <-done:
		case <-time.After(2 * time.Second):
			t.Fatal("Start did not exit promptly after context cancellation")
		}
	})

	t.Run("exits immediately when context is already cancelled", func(t *testing.T) {
		_, tCtx := ktesting.NewTestContext(t)
		ctx, cancel := context.WithCancel(tCtx)
		cancel()

		var perfCalls atomic.Int32
		var handlerCalls atomic.Int32
		m := newWindowsMemoryThresholdNotifier(
			testMemoryThreshold("1Gi"),
			func(string) { handlerCalls.Add(1) },
			5*time.Millisecond,
			func() (*winstats.PerformanceInformation, error) {
				perfCalls.Add(1)
				return &winstats.PerformanceInformation{
					PageSize:         4096,
					CommitLimitPages: 1024,
					CommitTotalPages: 1024,
				}, nil
			},
		)

		done := make(chan struct{})
		go func() {
			defer close(done)
			m.Start(ctx)
		}()

		select {
		case <-done:
		case <-time.After(2 * time.Second):
			t.Fatal("Start did not exit promptly for already-cancelled context")
		}

		assert.Zero(t, perfCalls.Load())
		assert.Zero(t, handlerCalls.Load())
	})

	t.Run("cancels without deadlocking while threshold notifications are firing", func(t *testing.T) {
		_, tCtx := ktesting.NewTestContext(t)
		ctx, cancel := context.WithCancel(tCtx)
		defer cancel()

		const pageSize = uint64(4096)
		const totalPages = uint64(1024 * 1024) // 4 GiB

		var handlerCalls atomic.Int32
		m := newWindowsMemoryThresholdNotifier(
			testMemoryThreshold("1Gi"),
			func(string) {
				if handlerCalls.Add(1) >= 2 {
					cancel()
				}
			},
			2*time.Millisecond,
			func() (*winstats.PerformanceInformation, error) {
				return &winstats.PerformanceInformation{
					PageSize:         pageSize,
					CommitLimitPages: totalPages,
					CommitTotalPages: totalPages - (128 * 1024 * 1024 / pageSize), // 128 MiB available
				}, nil
			},
		)

		done := make(chan struct{})
		go func() {
			defer close(done)
			m.Start(ctx)
		}()

		select {
		case <-done:
		case <-time.After(2 * time.Second):
			t.Fatal("Start deadlocked or failed to exit after context cancellation")
		}

		assert.GreaterOrEqual(t, handlerCalls.Load(), int32(2))
	})
}

func TestWindowsMemoryThresholdNotifierCheckMemoryUsageCancellation(t *testing.T) {
	logger, tCtx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(tCtx)

	const pageSize = uint64(4096)
	const totalPages = uint64(1024 * 1024) // 4 GiB

	m := newWindowsMemoryThresholdNotifier(
		testMemoryThreshold("1Gi"),
		func(string) {},
		notifierRefreshInterval,
		func() (*winstats.PerformanceInformation, error) {
			// Cancel context while no goroutine is receiving from m.events.
			cancel()
			return &winstats.PerformanceInformation{
				PageSize:         pageSize,
				CommitLimitPages: totalPages,
				CommitTotalPages: totalPages, // 0 available, crosses 1Gi threshold
			}, nil
		},
	)

	done := make(chan struct{})
	go func() {
		defer close(done)
		m.checkMemoryUsage(ctx, logger)
	}()

	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("checkMemoryUsage blocked on m.events send after context cancellation")
	}
}

func TestWindowsMemoryThresholdNotifierThresholdCrossing(t *testing.T) {
	const pageSize = uint64(4096)
	const limitPages = uint64(4 * 1024 * 1024 * 1024 / pageSize) // 4 GiB

	testCases := []struct {
		name           string
		threshold      evictionapi.Threshold
		availableBytes uint64
		expectNotified bool
	}{
		{
			name:           "notifies when available memory is below threshold",
			threshold:      testMemoryThreshold("1Gi"),
			availableBytes: 512 * 1024 * 1024, // 512 MiB <= 1 GiB
			expectNotified: true,
		},
		{
			name:           "notifies when available memory equals threshold",
			threshold:      testMemoryThreshold("1Gi"),
			availableBytes: 1024 * 1024 * 1024, // 1 GiB == 1 GiB
			expectNotified: true,
		},
		{
			name:           "does not notify when available memory is above threshold",
			threshold:      testMemoryThreshold("1Gi"),
			availableBytes: 2 * 1024 * 1024 * 1024, // 2 GiB > 1 GiB
			expectNotified: false,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			_, tCtx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(tCtx)
			defer cancel()

			var mu sync.Mutex
			var messages []string
			var perfCalls atomic.Int32
			enoughPolls := make(chan struct{})
			var closeOnce sync.Once

			m := newWindowsMemoryThresholdNotifier(
				tc.threshold,
				func(msg string) {
					mu.Lock()
					messages = append(messages, msg)
					mu.Unlock()
					cancel()
				},
				5*time.Millisecond,
				func() (*winstats.PerformanceInformation, error) {
					if perfCalls.Add(1) >= 3 {
						closeOnce.Do(func() { close(enoughPolls) })
					}
					return &winstats.PerformanceInformation{
						PageSize:         pageSize,
						CommitLimitPages: limitPages,
						CommitTotalPages: limitPages - (tc.availableBytes / pageSize),
					}, nil
				},
			)

			done := make(chan struct{})
			go func() {
				defer close(done)
				m.Start(ctx)
			}()

			if !tc.expectNotified {
				select {
				case <-enoughPolls:
				case <-time.After(2 * time.Second):
					t.Fatal("timed out waiting for memory polling ticks")
				}
				cancel()
			}

			select {
			case <-done:
			case <-time.After(2 * time.Second):
				t.Fatal("Start did not exit after context cancellation")
			}

			mu.Lock()
			defer mu.Unlock()
			if tc.expectNotified {
				assert.NotEmpty(t, messages)
				expectedMsg := fmt.Sprintf("eviction manager: %s crossed", m.Description())
				assert.Equal(t, expectedMsg, messages[0])
			} else {
				assert.Empty(t, messages)
			}
		})
	}
}

func TestWindowsMemoryThresholdNotifierGetPerformanceInfoError(t *testing.T) {
	_, tCtx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(tCtx)
	defer cancel()

	const pageSize = uint64(4096)
	const limitPages = uint64(4 * 1024 * 1024 * 1024 / pageSize) // 4 GiB

	var perfCalls atomic.Int32
	var handlerCalls atomic.Int32

	m := newWindowsMemoryThresholdNotifier(
		testMemoryThreshold("1Gi"),
		func(string) {
			handlerCalls.Add(1)
			cancel()
		},
		5*time.Millisecond,
		func() (*winstats.PerformanceInformation, error) {
			call := perfCalls.Add(1)
			if call <= 2 {
				return nil, errors.New("simulated GetPerformanceInfo failure")
			}
			return &winstats.PerformanceInformation{
				PageSize:         pageSize,
				CommitLimitPages: limitPages,
				CommitTotalPages: limitPages - (256 * 1024 * 1024 / pageSize), // 256 MiB available
			}, nil
		},
	)

	done := make(chan struct{})
	go func() {
		defer close(done)
		m.Start(ctx)
	}()

	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("Start did not recover from GetPerformanceInfo error and exit on cancellation")
	}

	assert.GreaterOrEqual(t, perfCalls.Load(), int32(3))
	assert.Equal(t, int32(1), handlerCalls.Load())
}
