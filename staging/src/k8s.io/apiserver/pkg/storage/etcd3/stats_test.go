/*
Copyright 2025 The Kubernetes Authors.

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

package etcd3

import (
	"context"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.etcd.io/etcd/api/v3/mvccpb"

	"k8s.io/apiserver/pkg/storage"
)

func TestStatsCachePrefix(t *testing.T) {
	for _, prefix := range []string{"", "/", "/registry", "/registry/", "/custom/backend"} {
		t.Run(prefix, func(t *testing.T) {
			storageKey := strings.TrimSuffix(prefix, "/") + "/pods/ns/pod"
			for _, key := range []string{storageKey, "/pods/ns/pod", "pods/ns/pod"} {
				t.Run(key, func(t *testing.T) {
					estimator := newResourceSizeEstimator(prefix, func(context.Context) ([]string, error) {
						return []string{key}, nil
					})
					t.Cleanup(estimator.Close)
					estimator.UpdateKey(&mvccpb.KeyValue{Key: []byte(storageKey), Value: []byte("abc"), ModRevision: 1})

					// Both full etcd keys and resource-relative cacher keys must retain the entry.
					stats, err := estimator.Stats(t.Context())
					require.NoError(t, err)
					assert.Equal(t, int64(1), stats.ObjectCount)
					assert.Equal(t, int64(3), stats.EstimatedAverageObjectSizeBytes)
				})
			}
		})
	}
}

func TestStatsCache(t *testing.T) {
	ctx := t.Context()
	store := newResourceSizeEstimator("/prefix", func(ctx context.Context) ([]string, error) { return []string{}, nil })
	defer store.Close()

	stats, err := store.Stats(ctx)
	require.NoError(t, err)
	assert.Equal(t, int64(0), stats.EstimatedAverageObjectSizeBytes)

	store.UpdateKey(&mvccpb.KeyValue{Key: []byte("/prefix/foo1"), Value: []byte("0123456789"), ModRevision: 2})
	store.getKeys = func(ctx context.Context) ([]string, error) { return []string{"/prefix/foo1"}, nil }
	stats, err = store.Stats(ctx)
	require.NoError(t, err)
	assert.Equal(t, int64(10), stats.EstimatedAverageObjectSizeBytes)

	store.UpdateKey(&mvccpb.KeyValue{Key: []byte("/prefix/foo2"), Value: []byte("01234567890123456789"), ModRevision: 3})
	store.getKeys = func(ctx context.Context) ([]string, error) { return []string{"/prefix/foo1", "/prefix/foo2"}, nil }
	stats, err = store.Stats(ctx)
	require.NoError(t, err)
	assert.Equal(t, int64(15), stats.EstimatedAverageObjectSizeBytes)

	store.UpdateKey(&mvccpb.KeyValue{Key: []byte("/prefix/foo1"), Value: []byte("012345678901234567890123456789"), ModRevision: 4})
	stats, err = store.Stats(ctx)
	require.NoError(t, err)
	assert.Equal(t, int64(25), stats.EstimatedAverageObjectSizeBytes)

	store.UpdateKey(&mvccpb.KeyValue{Key: []byte("/prefix/foo2"), Value: []byte("0123456789"), ModRevision: 5})
	stats, err = store.Stats(ctx)
	require.NoError(t, err)
	assert.Equal(t, int64(20), stats.EstimatedAverageObjectSizeBytes)

	store.DeleteKey(&mvccpb.KeyValue{Key: []byte("/prefix/foo1"), ModRevision: 6})
	store.getKeys = func(ctx context.Context) ([]string, error) { return []string{"/prefix/foo2"}, nil }
	stats, err = store.Stats(ctx)
	require.NoError(t, err)
	assert.Equal(t, int64(10), stats.EstimatedAverageObjectSizeBytes)

	// Snapshot revision from revision 3
	store.Update([]*mvccpb.KeyValue{
		{Key: []byte("/prefix/foo1"), Value: []byte("0123456789"), ModRevision: 2},
		{Key: []byte("/prefix/foo2"), Value: []byte("01234567890123456789"), ModRevision: 3},
	})
	stats, err = store.Stats(ctx)
	require.NoError(t, err)
	assert.Equal(t, int64(10), stats.EstimatedAverageObjectSizeBytes)

	// Replay from revision 2
	store.UpdateKey(&mvccpb.KeyValue{Key: []byte("/prefix/foo1"), Value: []byte("0123456789"), ModRevision: 2})
	stats, err = store.Stats(ctx)
	require.NoError(t, err)
	assert.Equal(t, int64(10), stats.EstimatedAverageObjectSizeBytes)

	store.UpdateKey(&mvccpb.KeyValue{Key: []byte("/prefix/foo2"), Value: []byte("01234567890123456789"), ModRevision: 3})
	stats, err = store.Stats(ctx)
	require.NoError(t, err)
	assert.Equal(t, int64(10), stats.EstimatedAverageObjectSizeBytes)

	store.UpdateKey(&mvccpb.KeyValue{Key: []byte("/prefix/foo1"), Value: []byte("012345678901234567890123456789"), ModRevision: 4})
	stats, err = store.Stats(ctx)
	require.NoError(t, err)
	assert.Equal(t, int64(10), stats.EstimatedAverageObjectSizeBytes)

	store.UpdateKey(&mvccpb.KeyValue{Key: []byte("/prefix/foo2"), Value: []byte("0123456789"), ModRevision: 5})
	stats, err = store.Stats(ctx)
	require.NoError(t, err)
	assert.Equal(t, int64(10), stats.EstimatedAverageObjectSizeBytes)

	store.DeleteKey(&mvccpb.KeyValue{Key: []byte("/prefix/foo1"), ModRevision: 6})
	stats, err = store.Stats(ctx)
	require.NoError(t, err)
	assert.Equal(t, int64(10), stats.EstimatedAverageObjectSizeBytes)

	store.DeleteKey(&mvccpb.KeyValue{Key: []byte("/prefix/foo1"), ModRevision: 7})
	store.getKeys = func(ctx context.Context) ([]string, error) { return []string{}, nil }
	stats, err = store.Stats(ctx)
	require.NoError(t, err)
	assert.Equal(t, int64(0), stats.EstimatedAverageObjectSizeBytes)

	// Old snapshot might restore old revision if keys were recreated
	store.getKeys = func(ctx context.Context) ([]string, error) { return []string{"foo1", "foo2"}, nil }
	store.Update([]*mvccpb.KeyValue{
		{Key: []byte("/prefix/foo1"), Value: []byte("0123456789"), ModRevision: 2},
		{Key: []byte("/prefix/foo2"), Value: []byte("01234567890123456789"), ModRevision: 3},
	})
	stats, err = store.Stats(ctx)
	require.NoError(t, err)
	assert.Equal(t, int64(15), stats.EstimatedAverageObjectSizeBytes)

	// Cleanup if keys were deleted
	store.getKeys = func(ctx context.Context) ([]string, error) { return []string{}, nil }
	stats, err = store.Stats(ctx)
	require.NoError(t, err)
	assert.Equal(t, int64(0), stats.EstimatedAverageObjectSizeBytes)
}

func TestStatsRefreshCancellation(t *testing.T) {
	var sc *resourceSizeEstimator
	sc = newResourceSizeEstimator("/prefix", func(context.Context) ([]string, error) {
		// Another caller must be able to leave while the key list is still in flight.
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		_, err := sc.Stats(ctx)
		require.ErrorIs(t, err, context.Canceled)
		sc.cleanKeysIfNeeded(t.Context())
		return nil, nil
	})
	defer sc.Close()
	_, err := sc.Stats(t.Context())
	require.NoError(t, err)
}

func TestStatsRefreshConcurrentChanges(t *testing.T) {
	for _, fail := range []bool{false, true} {
		t.Run(fmt.Sprintf("error=%t", fail), func(t *testing.T) {
			started, resume := make(chan struct{}), make(chan struct{})
			sc := newResourceSizeEstimator("/prefix", func(context.Context) ([]string, error) {
				close(started)
				<-resume
				if fail {
					return nil, context.Canceled
				}
				return []string{"a", "/b", "/prefix/c"}, nil
			})
			defer sc.Close()
			kv := func(key string, rev int64, size int) *mvccpb.KeyValue {
				return &mvccpb.KeyValue{Key: []byte("/prefix/" + key), Value: make([]byte, size), ModRevision: rev}
			}
			sc.Update([]*mvccpb.KeyValue{kv("a", 2, 10), kv("b", 2, 20), kv("c", 2, 30), kv("obsolete", 2, 40)})
			done := make(chan error, 1)
			go func() {
				_, err := sc.Stats(t.Context())
				done <- err
			}()
			<-started
			sc.UpdateKey(kv("a", 4, 11))
			sc.DeleteKey(kv("b", 6, 0))
			sc.Update([]*mvccpb.KeyValue{kv("b", 5, 99), kv("a", 3, 99), kv("new", 7, 22)})
			sc.DeleteKey(kv("c", 1, 0))
			close(resume)
			err := <-done
			want := map[string]sizeRevision{"/prefix/a": {11, 4}, "/prefix/c": {30, 2}, "/prefix/new": {22, 7}}
			if fail {
				require.ErrorIs(t, err, context.Canceled)
				want["/prefix/obsolete"] = sizeRevision{40, 2}
			} else {
				require.NoError(t, err)
			}
			var total int64
			for _, entry := range want {
				total += entry.sizeBytes
			}
			want["/prefix/b"] = sizeRevision{-1, 6}
			require.Equal(t, want, sc.keys)
			require.Equal(t, len(want)-1, sc.samples)
			require.Equal(t, total, sc.totalBytes)
			require.Nil(t, sc.pending)
		})
	}
}

func TestStatsRefreshBulkUpdate(t *testing.T) {
	var sc *resourceSizeEstimator
	var page []*mvccpb.KeyValue
	var keys []string
	const count = 2*sizeUpdateBatch + 1
	for i := range count {
		key := fmt.Sprintf("/prefix/%d", i)
		keys = append(keys, key)
		page = append(page, &mvccpb.KeyValue{Key: []byte(key), Value: []byte("abc"), ModRevision: 1})
	}
	sc = newResourceSizeEstimator("/prefix", func(context.Context) ([]string, error) {
		sc.Update(page)
		return keys, nil
	})
	defer sc.Close()
	stats, err := sc.Stats(t.Context())
	require.NoError(t, err)
	require.Equal(t, int64(count), stats.ObjectCount)
	require.Equal(t, int64(3), stats.EstimatedAverageObjectSizeBytes)
	require.Len(t, sc.keys, count)
}

func TestStatsRefreshReplay(t *testing.T) {
	// Model writes after the pending changes have been detached. A newer
	// Watch event must win even when its replay batch is processed last.
	sc := &resourceSizeEstimator{
		keys:       map[string]sizeRevision{"a": {10, 1}, "b": {20, 2}},
		totalBytes: 30,
		samples:    2,
		snapshotRV: 2,
	}
	sc.UpdateKey(&mvccpb.KeyValue{Key: []byte("a"), Value: []byte("new"), ModRevision: 3})
	sc.UpdateKey(&mvccpb.KeyValue{Key: []byte("b"), Value: []byte("newer"), ModRevision: 6})
	sc.UpdateKey(&mvccpb.KeyValue{Key: []byte("c"), Value: []byte("added"), ModRevision: 7})
	sc.Update([]*mvccpb.KeyValue{{Key: []byte("missing"), Value: []byte("stale"), ModRevision: 2}})
	sc.keysLock.Lock()
	sc.replayLocked(map[string]sizeRevision{"a": {10, 2}, "b": {-1, 5}})
	sc.keysLock.Unlock()
	require.Equal(t, int64(13), sc.totalBytes)
	require.Equal(t, 3, sc.samples)
	require.NotContains(t, sc.keys, "missing")
}

func TestStatsCloseCancelsRefresh(t *testing.T) {
	started := make(chan struct{})
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	sc := newResourceSizeEstimator("/prefix", func(ctx context.Context) ([]string, error) {
		close(started)
		<-ctx.Done()
		return nil, ctx.Err()
	})
	done := make(chan error, 1)
	go func() {
		_, err := sc.Stats(ctx)
		done <- err
	}()
	<-started
	sc.Close()
	select {
	case err := <-done:
		require.ErrorIs(t, err, context.Canceled)
	case <-time.After(5 * time.Second):
		t.Fatal("Close did not cancel the in-flight key scan")
	}
	_, err := sc.Stats(t.Context())
	require.ErrorIs(t, err, context.Canceled)
}

func TestStatsDeleteAcrossReplayBatches(t *testing.T) {
	// Simulate a late page from a LIST that started before the deletion.
	sc := &resourceSizeEstimator{
		keys:       map[string]sizeRevision{"a": {10, 1}, "b": {20, 2}},
		totalBytes: 30,
		samples:    2,
		snapshotRV: 2,
	}
	sc.DeleteKey(&mvccpb.KeyValue{Key: []byte("a"), ModRevision: 6})
	sc.Update([]*mvccpb.KeyValue{{Key: []byte("a"), Value: []byte("stale"), ModRevision: 5}})
	require.Equal(t, int64(20), sc.totalBytes)
	sc.UpdateKey(&mvccpb.KeyValue{Key: []byte("a"), Value: []byte("new"), ModRevision: 8})
	require.Equal(t, int64(23), sc.totalBytes)
}

func TestStatsDeleteAfterRefresh(t *testing.T) {
	for _, fail := range []bool{false, true} {
		t.Run(fmt.Sprintf("error=%t", fail), func(t *testing.T) {
			var sc *resourceSizeEstimator
			sc = newResourceSizeEstimator("/prefix", func(context.Context) ([]string, error) {
				sc.DeleteKey(&mvccpb.KeyValue{Key: []byte("/prefix/a"), ModRevision: 6})
				if fail {
					return nil, context.Canceled
				}
				return []string{"a", "b"}, nil
			})
			defer sc.Close()
			sc.Update([]*mvccpb.KeyValue{
				{Key: []byte("/prefix/a"), Value: []byte("old"), ModRevision: 2},
				{Key: []byte("/prefix/b"), Value: []byte("live"), ModRevision: 3},
			})
			stats, err := sc.Stats(t.Context())
			if fail {
				require.ErrorIs(t, err, context.Canceled)
			} else {
				require.NoError(t, err)
				require.Equal(t, int64(4), stats.EstimatedAverageObjectSizeBytes)
			}
			sc.Update([]*mvccpb.KeyValue{{Key: []byte("/prefix/a"), Value: []byte("stale"), ModRevision: 5}})
			require.Equal(t, int64(4), sc.totalBytes)
			sc.UpdateKey(&mvccpb.KeyValue{Key: []byte("/prefix/a"), Value: []byte("new"), ModRevision: 7})
			require.Equal(t, int64(7), sc.totalBytes)
			require.Equal(t, 2, sc.samples)
		})
	}
}

func TestStatsHistoricalListDuringRefresh(t *testing.T) {
	for _, fail := range []bool{false, true} {
		t.Run(fmt.Sprintf("error=%t", fail), func(t *testing.T) {
			var sc *resourceSizeEstimator
			sc = newResourceSizeEstimator("/prefix", func(ctx context.Context) ([]string, error) {
				storage.RecordKeySnapshotVersion(ctx, 5)
				sc.Update([]*mvccpb.KeyValue{
					{Key: []byte("/prefix/gone"), Value: []byte("stale"), ModRevision: 2},
					{Key: []byte("/prefix/kept"), Value: []byte("live"), ModRevision: 3},
					{Key: []byte("/prefix/new"), Value: []byte("old"), ModRevision: 4},
				})
				sc.UpdateKey(&mvccpb.KeyValue{Key: []byte("/prefix/new"), Value: []byte("latest"), ModRevision: 6})
				if fail {
					return nil, context.Canceled
				}
				return []string{"kept", "unknown"}, nil
			})
			defer sc.Close()
			stats, err := sc.Stats(t.Context())
			if fail {
				require.ErrorIs(t, err, context.Canceled)
				require.Equal(t, int64(15), sc.totalBytes)
				return
			}
			require.NoError(t, err)
			require.NotContains(t, sc.keys, "/prefix/gone")
			require.Equal(t, int64(10), sc.totalBytes)
			require.Equal(t, int64(5), stats.EstimatedAverageObjectSizeBytes)
		})
	}
}

func TestStatsSnapshotRevision(t *testing.T) {
	var sc *resourceSizeEstimator
	sc = newResourceSizeEstimator("/prefix", func(ctx context.Context) ([]string, error) {
		storage.RecordKeySnapshotVersion(ctx, 10)
		sc.UpdateKey(&mvccpb.KeyValue{Key: []byte("/prefix/old-watch"), Value: []byte("stale"), ModRevision: 9})
		sc.Update([]*mvccpb.KeyValue{
			{Key: []byte("/prefix/old-list"), Value: []byte("stale"), ModRevision: 10},
			{Key: []byte("/prefix/new-list"), Value: []byte("new"), ModRevision: 11},
			{Key: []byte("/prefix/kept"), Value: []byte("known"), ModRevision: 4},
		})
		return []string{"kept"}, nil
	})
	defer sc.Close()
	stats, err := sc.Stats(t.Context())
	require.NoError(t, err)
	require.NotContains(t, sc.keys, "/prefix/old-watch")
	require.NotContains(t, sc.keys, "/prefix/old-list")
	require.Equal(t, sizeRevision{3, 11}, sc.keys["/prefix/new-list"])
	require.Equal(t, int64(4), stats.EstimatedAverageObjectSizeBytes)
}

func TestStatsRecreatedKeyIgnoresEarlierList(t *testing.T) {
	var rv uint64
	sc := newResourceSizeEstimator("/prefix", func(ctx context.Context) ([]string, error) {
		storage.RecordKeySnapshotVersion(ctx, rv)
		if rv == 10 {
			return nil, nil
		}
		return []string{"a"}, nil
	})
	defer sc.Close()
	rv = 10
	_, err := sc.Stats(t.Context())
	require.NoError(t, err)
	rv = 15
	_, err = sc.Stats(t.Context())
	require.NoError(t, err)
	sc.Update([]*mvccpb.KeyValue{{Key: []byte("/prefix/a"), Value: []byte("stale"), ModRevision: 7}})
	require.Zero(t, sc.samples)
	sc.UpdateKey(&mvccpb.KeyValue{Key: []byte("/prefix/a"), Value: []byte("new"), ModRevision: 12})
	require.Equal(t, int64(3), sc.totalBytes)
}

func TestStatsCanceledScanPreservesPendingUpdates(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	var sc *resourceSizeEstimator
	sc = newResourceSizeEstimator("/prefix", func(ctx context.Context) ([]string, error) {
		storage.RecordKeySnapshotVersion(ctx, 10)
		sc.UpdateKey(&mvccpb.KeyValue{Key: []byte("/prefix/new"), ModRevision: 3, Value: []byte("new")})
		cancel()
		return []string{"other"}, nil
	})
	defer sc.Close()
	sc.UpdateKey(&mvccpb.KeyValue{Key: []byte("/prefix/live"), ModRevision: 2, Value: []byte("live")})
	_, err := sc.Stats(ctx)
	require.ErrorIs(t, err, context.Canceled)
	require.Zero(t, sc.snapshotRV)
	require.True(t, sc.lastKeyCleanup.IsZero())
	require.Equal(t, 2, sc.samples)
	require.Equal(t, int64(7), sc.totalBytes)
	require.Nil(t, sc.pending)
}
