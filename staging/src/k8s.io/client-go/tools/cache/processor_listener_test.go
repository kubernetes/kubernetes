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

package cache

import (
	"context"
	"sync"
	"testing"
	"time"

	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/klog/v2"
)

const (
	concurrencyLevel = 5
)

type mockSynced struct {
	context.Context
	cancel func()
}

func newMockSynced(tb testing.TB, synced bool) *mockSynced {
	m := &mockSynced{}
	m.Context, m.cancel = context.WithCancel(context.Background())
	if synced {
		m.cancel()
	}
	tb.Cleanup(m.cancel)
	return m
}

func (m *mockSynced) Name() string {
	return "mock"
}

func BenchmarkListener(b *testing.B) {
	var notification addNotification

	var swg sync.WaitGroup
	swg.Add(b.N)
	b.SetParallelism(concurrencyLevel)
	// Preallocate enough space so that benchmark does not run out of it
	pl := newProcessListener(klog.Background(), &ResourceEventHandlerFuncs{
		AddFunc: func(obj interface{}) {
			swg.Done()
		},
	}, 0, 0, time.Now(), 1024*1024, newMockSynced(b, true))
	var wg wait.Group
	defer wg.Wait()       // Wait for .run and .pop to stop
	defer close(pl.addCh) // Tell .run and .pop to stop
	wg.Start(pl.run)
	wg.Start(pl.pop)

	b.ReportAllocs()
	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		for pb.Next() {
			pl.add(notification)
		}
	})
	swg.Wait() // Block until all notifications have been received
	b.StopTimer()
}

func TestNotificationRingLazyAndShrink(t *testing.T) {
	t.Run("lazy zero allocation when initialSize is 0", func(t *testing.T) {
		r := newNotificationRing(0)
		if r.data != nil {
			t.Fatalf("expected nil backing slice for lazy ring, got len=%d", len(r.data))
		}
		if got, ok := r.ReadOne(); ok || got != nil {
			t.Fatalf("expected empty read (nil, false), got (%v, %v)", got, ok)
		}
	})

	t.Run("small burst retains steady-state buffer and clears popped slots", func(t *testing.T) {
		r := newNotificationRing(0)
		for i := 0; i < initialNotificationRingCapacity; i++ {
			r.WriteOne(i)
		}
		if len(r.data) != initialNotificationRingCapacity {
			t.Fatalf("expected capacity %d, got %d", initialNotificationRingCapacity, len(r.data))
		}
		for i := 0; i < initialNotificationRingCapacity; i++ {
			got, ok := r.ReadOne()
			if !ok || got != i {
				t.Fatalf("ReadOne() #%d = (%v, %v), want (%d, true)", i, got, ok, i)
			}
		}
		if r.data == nil || len(r.data) != initialNotificationRingCapacity {
			t.Fatalf("expected steady-state buffer of len %d to be retained, got len=%d", initialNotificationRingCapacity, len(r.data))
		}
		for idx, slot := range r.data {
			if slot != nil {
				t.Fatalf("expected slot %d to be nil after drain, got %v", idx, slot)
			}
		}
	})

	t.Run("wrap-around growth preserves FIFO and releases large burst slice on drain", func(t *testing.T) {
		r := newNotificationRing(0)
		// Advance head into the middle of the initial buffer before forcing growth.
		for i := 0; i < 10; i++ {
			r.WriteOne(i)
		}
		for i := 0; i < 6; i++ {
			got, ok := r.ReadOne()
			if !ok || got != i {
				t.Fatalf("pre-wrap ReadOne() = (%v, %v), want (%d, true)", got, ok, i)
			}
		}
		// Now head=6, count=4 (items 6..9). Write enough items to wrap and grow multiple times.
		const total = 100
		for i := 10; i < total; i++ {
			r.WriteOne(i)
		}
		if len(r.data) <= maxRetainedNotificationRingCapacity {
			t.Fatalf("expected grown backing slice > %d, got %d", maxRetainedNotificationRingCapacity, len(r.data))
		}
		for i := 6; i < total; i++ {
			got, ok := r.ReadOne()
			if !ok || got != i {
				t.Fatalf("post-growth ReadOne() = (%v, %v), want (%d, true)", got, ok, i)
			}
		}
		if got, ok := r.ReadOne(); ok || got != nil {
			t.Fatalf("expected empty ring after full drain, got (%v, %v)", got, ok)
		}
		if r.data != nil {
			t.Fatalf("expected burst-grown backing slice to be released to nil on drain, got len=%d", len(r.data))
		}
		// Verify subsequent reuse works cleanly after release.
		r.WriteOne("reused")
		if got, ok := r.ReadOne(); !ok || got != "reused" {
			t.Fatalf("reuse ReadOne() = (%v, %v), want (reused, true)", got, ok)
		}
	})

	t.Run("explicit positive initialSize preserves preallocated backing slice", func(t *testing.T) {
		const prealloc = 64
		r := newNotificationRing(prealloc)
		if len(r.data) != prealloc {
			t.Fatalf("expected preallocated len %d, got %d", prealloc, len(r.data))
		}
		for i := 0; i < prealloc; i++ {
			r.WriteOne(i)
		}
		for i := 0; i < prealloc; i++ {
			got, ok := r.ReadOne()
			if !ok || got != i {
				t.Fatalf("ReadOne() = (%v, %v), want (%d, true)", got, ok, i)
			}
		}
		if len(r.data) != prealloc {
			t.Fatalf("expected preallocated slice of len %d to remain retained, got %d", prealloc, len(r.data))
		}
	})
}
