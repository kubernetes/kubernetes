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
	"strings"
	"sync"
	"time"

	"go.etcd.io/etcd/api/v3/mvccpb"

	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/apiserver/pkg/storage"
	"k8s.io/klog/v2"
)

const sizerRefreshInterval = time.Minute

// Bound the number of keys processed under the watch update lock.
const sizeUpdateBatch = 128

func newResourceSizeEstimator(prefix string, getKeys storage.KeysFunc) *resourceSizeEstimator {
	if !strings.HasSuffix(prefix, "/") {
		prefix += "/"
	}
	stopCtx, stop := context.WithCancel(context.Background())
	sc := &resourceSizeEstimator{
		prefix:     prefix,
		getKeys:    getKeys,
		stopCtx:    stopCtx,
		stop:       stop,
		refreshing: make(chan struct{}, 1),
		keys:       make(map[string]sizeRevision),
	}
	sc.wg.Add(1)
	go func() {
		defer sc.wg.Done()
		sc.run()
	}()
	return sc
}

// resourceSizeEstimator efficiently estimates the average object size
// based on the last observed state of individual keys.
// By plugging resourceSizeEstimator into GetList and Watch functions,
// a fairly accurate estimate of object sizes can be maintained
// without additional requests to the underlying storage.
// To handle potential out-of-order or incomplete data,
// it uses a per-key revision to identify the newer state.
// This approach may leak keys if delete events are not observed,
// thus we run a background goroutine to periodically cleanup keys if needed.
type resourceSizeEstimator struct {
	// prefix is the backend prefix with a trailing '/' so key matching respects
	// path boundaries. Unlike store.pathPrefix, it is '/' for the root.
	prefix  string
	stopCtx context.Context
	stop    context.CancelFunc
	wg      sync.WaitGroup
	getKeys storage.KeysFunc

	// Serialize full scans without blocking Watch or making a canceled
	// caller wait for an unrelated scan to finish.
	refreshing     chan struct{}
	lastKeyCleanup time.Time

	keysLock sync.Mutex
	keys     map[string]sizeRevision
	// While keys is frozen, keep the latest revision per key. The last
	// successful snapshot provides a revision floor for absent keys.
	pending    map[string]sizeRevision
	snapshotRV uint64
	totalBytes int64
	samples    int
}

type sizeRevision struct {
	sizeBytes int64
	revision  int64
}

// A scan can discover a key before its size is known. Neither these
// placeholders nor deleted keys contribute to the average.
func (s sizeRevision) sampled() bool {
	return s.revision > 0 && s.sizeBytes >= 0
}

func (sc *resourceSizeEstimator) Stats(ctx context.Context) (storage.Stats, error) {
	select {
	case sc.refreshing <- struct{}{}:
		defer func() { <-sc.refreshing }()
	case <-ctx.Done():
		return storage.Stats{}, ctx.Err()
	case <-sc.stopCtx.Done():
		return storage.Stats{}, context.Canceled
	}

	// The registry may poll with a context that outlives this store.
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	stop := context.AfterFunc(sc.stopCtx, cancel)
	defer stop()
	if sc.stopCtx.Err() != nil {
		return storage.Stats{}, context.Canceled
	}
	if err := ctx.Err(); err != nil {
		return storage.Stats{}, err
	}
	return sc.refresh(ctx, sc.getKeys)
}

func (sc *resourceSizeEstimator) Close() {
	sc.stop()
	sc.wg.Wait()
}

func (sc *resourceSizeEstimator) run() {
	jitter := 0.5 // Period between [interval, interval * (1.0 + jitter)]
	sliding := true
	// wait.JitterUntilWithContext starts work immediately, so wait first.
	select {
	case <-time.After(wait.Jitter(sizerRefreshInterval, jitter)):
	case <-sc.stopCtx.Done():
		return
	}
	wait.JitterUntilWithContext(sc.stopCtx, sc.cleanKeysIfNeeded, sizerRefreshInterval, jitter, sliding)
}

func (sc *resourceSizeEstimator) cleanKeysIfNeeded(ctx context.Context) {
	// An active Stats call already performs the same cleanup. In
	// particular, shutdown must not wait for that call through sc.wg.
	select {
	case sc.refreshing <- struct{}{}:
		defer func() { <-sc.refreshing }()
	default:
		return
	}
	if ctx.Err() != nil || time.Since(sc.lastKeyCleanup) < sizerRefreshInterval {
		return
	}
	if _, err := sc.refresh(ctx, sc.getKeys); err != nil {
		klog.InfoS("Error getting keys", "err", err)
	}
}

// The caller holds the refresh slot. Freeze before fetching keys, since the
// snapshot may already be stale by the time getKeys returns.
func (sc *resourceSizeEstimator) refresh(ctx context.Context, getKeys storage.KeysFunc) (storage.Stats, error) {
	sc.keysLock.Lock()
	sc.pending = make(map[string]sizeRevision)
	base := sc.keys
	sc.keysLock.Unlock()

	keep, rv, err := getKeys.WithResourceVersion(ctx)
	next := base
	var total int64
	var samples int
	if err == nil {
		err = ctx.Err()
	}
	if err == nil {
		next = make(map[string]sizeRevision, len(keep))
		for i, key := range keep {
			if i > 0 && i%sizeUpdateBatch == 0 {
				if err = ctx.Err(); err != nil {
					break
				}
			}
			if !strings.HasPrefix(key, sc.prefix) {
				key = sc.prefix + strings.TrimPrefix(key, "/")
			}
			if _, duplicate := next[key]; duplicate {
				continue
			}
			entry, known := base[key]
			if !known {
				// A newly discovered key was absent at the previous scan.
				// Do not accept a sample from before that absence.
				entry = sizeRevision{sizeBytes: -1, revision: int64(sc.snapshotRV)}
			}
			next[key] = entry
			if entry.sampled() {
				samples++
				total += entry.sizeBytes
			}
		}
	}

	// Replay only changes observed during this refresh. On failure the
	// original table is still authoritative and needs the same updates.
	sc.keysLock.Lock()
	defer sc.keysLock.Unlock()
	if err == nil {
		err = ctx.Err()
	}
	if err == nil {
		sc.keys, sc.totalBytes, sc.samples = next, total, samples
		sc.snapshotRV = rv
	}
	// Detach before replay so writes between batches cannot extend it.
	// Always finish replay, even after cancellation, to preserve updates.
	changes := sc.pending
	sc.pending = nil
	sc.replayLocked(changes)
	if err != nil {
		return storage.Stats{}, err
	}
	if err := ctx.Err(); err != nil {
		return storage.Stats{}, err
	}
	sc.lastKeyCleanup = time.Now()
	stats := storage.Stats{ObjectCount: int64(len(keep))}
	if sc.samples > 0 && len(keep) > 0 {
		stats.EstimatedAverageObjectSizeBytes = sc.totalBytes / int64(sc.samples)
	}
	return stats, nil
}

func (sc *resourceSizeEstimator) replayLocked(changes map[string]sizeRevision) {
	n := 0
	for key, entry := range changes {
		sc.recordLocked(key, entry)
		n++
		if n%sizeUpdateBatch == 0 {
			sc.keysLock.Unlock()
			sc.keysLock.Lock()
		}
	}
}

func (sc *resourceSizeEstimator) Update(kvs []*mvccpb.KeyValue) {
	// Large LIST pages must also yield to Watch between batches.
	for len(kvs) > 0 {
		n := min(sizeUpdateBatch, len(kvs))
		sc.keysLock.Lock()
		for _, kv := range kvs[:n] {
			sc.recordLocked(string(kv.Key), sizeRevision{int64(len(kv.Value)), kv.ModRevision})
		}
		sc.keysLock.Unlock()
		kvs = kvs[n:]
	}
}

func (sc *resourceSizeEstimator) UpdateKey(kv *mvccpb.KeyValue) {
	sc.keysLock.Lock()
	defer sc.keysLock.Unlock()
	sc.recordLocked(string(kv.Key), sizeRevision{int64(len(kv.Value)), kv.ModRevision})
}

func (sc *resourceSizeEstimator) DeleteKey(kv *mvccpb.KeyValue) {
	sc.keysLock.Lock()
	defer sc.keysLock.Unlock()
	sc.recordLocked(string(kv.Key), sizeRevision{-1, kv.ModRevision})
}

// Keep the delete revision until a successful scan omits the key.
// A stale LIST page can arrive even after the delete has been replayed.
func (sc *resourceSizeEstimator) recordLocked(key string, entry sizeRevision) {
	previous, exists := sc.keys[key]
	if previous.revision >= entry.revision || (!exists && uint64(entry.revision) <= sc.snapshotRV) {
		return
	}
	if sc.pending != nil {
		if sc.pending[key].revision < entry.revision {
			sc.pending[key] = entry
		}
		return
	}
	if previous.sampled() {
		sc.samples--
		sc.totalBytes -= previous.sizeBytes
	}
	sc.keys[key] = entry
	if entry.sampled() {
		sc.samples++
		sc.totalBytes += entry.sizeBytes
	}
}
