/*
Copyright 2014 The Kubernetes Authors.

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
	"fmt"
	"reflect"
	"slices"
	"strconv"
	"sync"
	"time"

	"k8s.io/apimachinery/pkg/api/meta"
	"k8s.io/apimachinery/pkg/util/sets"
	clientgofeaturegate "k8s.io/client-go/features"
	utiltrace "k8s.io/utils/trace"
)

// ThreadSafeStore is an interface that allows concurrent indexed
// access to a storage backend.  It is like Indexer but does not
// (necessarily) know how to extract the Store key from a given
// object.
//
// TL;DR caveats: you must not modify anything returned by Get or List as it will break
// the indexing feature in addition to not being thread safe.
//
// The guarantees of thread safety provided by List/Get are only valid if the caller
// treats returned items as read-only. For example, a pointer inserted in the store
// through `Add` will be returned as is by `Get`. Multiple clients might invoke `Get`
// on the same key and modify the pointer in a non-thread-safe way. Also note that
// modifying objects stored by the indexers (if any) will *not* automatically lead
// to a re-index. So it's not a good idea to directly modify the objects returned by
// Get/List, in general.
type ThreadSafeStore interface {
	Add(key string, obj interface{})
	Update(key string, obj interface{})
	// Delete is equivalent to calling DeleteWithObject(key, nil) however it is
	// not recommended to use this function as it will not update the resource
	// version of the store, possibly causing it to be out of date.
	Delete(key string)
	DeleteWithObject(key string, obj interface{})
	Get(key string) (item interface{}, exists bool)
	List() []interface{}
	ListKeys() []string
	Replace(map[string]interface{}, string)
	Index(indexName string, obj interface{}) ([]interface{}, error)
	IndexKeys(indexName, indexedValue string) ([]string, error)
	Bookmark(rv string)
	LastStoreSyncResourceVersion() string
	ListIndexFuncValues(name string) []string
	ByIndex(indexName, indexedValue string) ([]interface{}, error)
	GetIndexers() Indexers

	// AddIndexers adds more indexers to this store. This supports adding indexes after the store already has items.
	AddIndexers(newIndexers Indexers) error
	// Resync is a no-op and is deprecated
	Resync() error
}

// ThreadSafeStoreWithTransaction is a store that can batch execute multiple transactions.
type ThreadSafeStoreWithTransaction interface {
	ThreadSafeStore
	// Transaction allows performing multiple writes in one call.
	Transaction(fns ...ThreadSafeStoreTransaction)
}

// ThreadSafeStoreTransaction embeds a Transaction and includes the specific Key identifying the affected object.
type ThreadSafeStoreTransaction struct {
	Transaction
	Key string
}

type ThreadSafeStoreOption = func(*threadSafeMap)

func WithThreadSafeStoreMetrics(identifier InformerNameAndResource, metricsProvider InformerMetricsProvider) ThreadSafeStoreOption {
	return func(c *threadSafeMap) {
		c.metrics = newStoreMetrics(identifier, metricsProvider)
	}
}

var metaNamespaceIndexFuncPtr = reflect.ValueOf(MetaNamespaceIndexFunc).Pointer()

func isMetaNamespaceIndexFunc(fn IndexFunc) bool {
	return fn != nil && reflect.ValueOf(fn).Pointer() == metaNamespaceIndexFuncPtr
}

// storeIndex implements the indexing functionality for Store interface
type storeIndex struct {
	// indexers maps a name to an IndexFunc
	indexers Indexers
	// indices maps a name to an Index
	indices Indices
	// hasMetaNamespaceIndex is true when indexers[NamespaceIndex] is
	// MetaNamespaceIndexFunc, enabling allocation-free namespace index operations.
	hasMetaNamespaceIndex bool
}

func (i *storeIndex) reset() {
	i.indices = Indices{}
}

func (i *storeIndex) getKeysFromIndex(indexName string, obj interface{}) (sets.Set[string], error) {
	if indexName == NamespaceIndex && i.hasMetaNamespaceIndex {
		acc, err := meta.Accessor(obj)
		if err != nil {
			return nil, fmt.Errorf("object has no meta: %v", err)
		}
		return i.indices[NamespaceIndex][acc.GetNamespace()], nil
	}

	indexFunc := i.indexers[indexName]
	if indexFunc == nil {
		return nil, fmt.Errorf("Index with name %s does not exist", indexName)
	}

	indexedValues, err := indexFunc(obj)
	if err != nil {
		return nil, err
	}
	index := i.indices[indexName]

	var storeKeySet sets.Set[string]
	if len(indexedValues) == 1 {
		// In majority of cases, there is exactly one value matching.
		// Optimize the most common path - deduping is not needed here.
		storeKeySet = index[indexedValues[0]]
	} else {
		// Need to de-dupe the return list.
		// Since multiple keys are allowed, this can happen.
		storeKeySet = sets.Set[string]{}
		for _, indexedValue := range indexedValues {
			for key := range index[indexedValue] {
				storeKeySet.Insert(key)
			}
		}
	}

	return storeKeySet, nil
}

func (i *storeIndex) getKeysByIndex(indexName, indexedValue string) (sets.Set[string], error) {
	indexFunc := i.indexers[indexName]
	if indexFunc == nil {
		return nil, fmt.Errorf("Index with name %s does not exist", indexName)
	}

	index := i.indices[indexName]
	return index[indexedValue], nil
}

func (i *storeIndex) getIndexValues(indexName string) []string {
	index := i.indices[indexName]
	names := make([]string, 0, len(index))
	for key := range index {
		names = append(names, key)
	}
	return names
}

func (i *storeIndex) addIndexers(newIndexers Indexers) error {
	oldKeys := sets.KeySet(i.indexers)
	newKeys := sets.KeySet(newIndexers)

	if oldKeys.HasAny(sets.List(newKeys)...) {
		return fmt.Errorf("indexer conflict: %v", oldKeys.Intersection(newKeys))
	}

	for k, v := range newIndexers {
		i.indexers[k] = v
		if k == NamespaceIndex {
			i.hasMetaNamespaceIndex = isMetaNamespaceIndexFunc(v)
		}
	}
	return nil
}

func (i *storeIndex) updateMetaNamespaceIndex(oldObj, newObj interface{}, key string) {
	var oldNS, newNS string
	if oldObj != nil {
		acc, err := meta.Accessor(oldObj)
		if err != nil {
			panic(fmt.Errorf("unable to calculate an index entry for key %q on index %q: object has no meta: %v", key, NamespaceIndex, err))
		}
		oldNS = acc.GetNamespace()
	}
	if newObj != nil {
		acc, err := meta.Accessor(newObj)
		if err != nil {
			panic(fmt.Errorf("unable to calculate an index entry for key %q on index %q: object has no meta: %v", key, NamespaceIndex, err))
		}
		newNS = acc.GetNamespace()
	}

	idx := i.indices[NamespaceIndex]
	if idx == nil {
		idx = index{}
		i.indices[NamespaceIndex] = idx
	}

	if oldObj != nil && newObj != nil && oldNS == newNS {
		return
	}
	if oldObj != nil {
		i.deleteKeyFromIndex(key, oldNS, idx)
	}
	if newObj != nil {
		i.addKeyToIndex(key, newNS, idx)
	}
}

// updateSingleIndex modifies the objects location in the named index:
// - for create you must provide only the newObj
// - for update you must provide both the oldObj and the newObj
// - for delete you must provide only the oldObj
// updateSingleIndex must be called from a function that already has a lock on the cache
func (i *storeIndex) updateSingleIndex(name string, oldObj interface{}, newObj interface{}, key string) {
	if name == NamespaceIndex && i.hasMetaNamespaceIndex {
		i.updateMetaNamespaceIndex(oldObj, newObj, key)
		return
	}
	var oldIndexValues, indexValues []string
	indexFunc, ok := i.indexers[name]
	if !ok {
		// Should never happen. Caller is responsible for ensuring this exists, and should call with lock
		// held to avoid any races.
		panic(fmt.Errorf("indexer %q does not exist", name))
	}
	if oldObj != nil {
		var err error
		oldIndexValues, err = indexFunc(oldObj)
		if err != nil {
			panic(fmt.Errorf("unable to calculate an index entry for key %q on index %q: %v", key, name, err))
		}
	} else {
		oldIndexValues = oldIndexValues[:0]
	}

	if newObj != nil {
		var err error
		indexValues, err = indexFunc(newObj)
		if err != nil {
			panic(fmt.Errorf("unable to calculate an index entry for key %q on index %q: %v", key, name, err))
		}
	} else {
		indexValues = indexValues[:0]
	}

	idx := i.indices[name]
	if idx == nil {
		idx = index{}
		i.indices[name] = idx
	}

	if slices.Equal(indexValues, oldIndexValues) {
		// We optimize for the common case where indexFunc returns values which have not been changed
		return
	}

	for _, value := range oldIndexValues {
		i.deleteKeyFromIndex(key, value, idx)
	}
	for _, value := range indexValues {
		i.addKeyToIndex(key, value, idx)
	}
}

// updateIndices modifies the objects location in the managed indexes:
// - for create you must provide only the newObj
// - for update you must provide both the oldObj and the newObj
// - for delete you must provide only the oldObj
// updateIndices must be called from a function that already has a lock on the cache
func (i *storeIndex) updateIndices(oldObj interface{}, newObj interface{}, key string) {
	for name := range i.indexers {
		i.updateSingleIndex(name, oldObj, newObj, key)
	}
}

func (i *storeIndex) addKeyToIndex(key, indexValue string, index index) {
	set := index[indexValue]
	if set == nil {
		set = sets.Set[string]{}
		index[indexValue] = set
	}
	set.Insert(key)
}

func (i *storeIndex) deleteKeyFromIndex(key, indexValue string, index index) {
	set := index[indexValue]
	if set == nil {
		return
	}
	set.Delete(key)
	// If we don't delete the set when zero, indices with high cardinality
	// short lived resources can cause memory to increase over time from
	// unused empty sets. See `kubernetes/kubernetes/issues/84959`.
	if len(set) == 0 {
		delete(index, indexValue)
	}
}

// threadSafeMap implements ThreadSafeStore
type threadSafeMap struct {
	lock  sync.RWMutex
	items map[string]interface{}

	// index implements the indexing functionality
	index *storeIndex
	rv    string

	// metrics is used to expose metrics about the store
	// and must be non-nil. If not provided, a noop implementation will be used.
	metrics *storeMetrics
}

func (c *threadSafeMap) Transaction(txns ...ThreadSafeStoreTransaction) {
	if len(txns) == 0 {
		return
	}
	finalObj := txns[len(txns)-1].Object
	rv, rvErr := rvFromObject(finalObj)
	rvInt, parseErr := parseRVForMetricsWithTruncation(rv)
	// A key can occur multiple times in a transaction. Only its last write is applied, which
	// avoids indexing objects that are overwritten within the same transaction.
	lastWrite := make(map[string]int, len(txns))
	for i, txn := range txns {
		lastWrite[txn.Key] = i
	}
	c.lock.Lock()
	defer c.lock.Unlock()
	trace := utiltrace.New("ThreadSafeMap Transaction Process",
		utiltrace.Field{Key: "Size", Value: len(txns)},
		utiltrace.Field{Key: "Reason", Value: "Slow batch process due to too many items"})
	defer trace.LogIfLong(min(500*time.Millisecond*time.Duration(len(txns)), 5*time.Second))

	for i, txn := range txns {
		if lastWrite[txn.Key] != i {
			continue
		}
		switch txn.Type {
		case TransactionTypeAdd, TransactionTypeUpdate:
			c.updateLocked(txn.Key, txn.Object)
		case TransactionTypeDelete:
			c.deleteLocked(txn.Key)
		}
	}
	if rvErr == nil {
		c.rv = rv
		if parseErr == nil {
			c.metrics.storeResourceVersion.Set(float64(rvInt))
		}
	}
}

func (c *threadSafeMap) Add(key string, obj interface{}) {
	c.Update(key, obj)
}

func (c *threadSafeMap) Update(key string, obj interface{}) {
	rv, rvErr := rvFromObject(obj)
	rvInt, parseErr := parseRVForMetricsWithTruncation(rv)
	c.lock.Lock()
	defer c.lock.Unlock()
	c.updateLocked(key, obj)
	if rvErr == nil {
		c.rv = rv
		if parseErr == nil {
			c.metrics.storeResourceVersion.Set(float64(rvInt))
		}
	}
}

func (c *threadSafeMap) updateLocked(key string, obj interface{}) {
	oldObject := c.items[key]
	c.items[key] = obj
	c.index.updateIndices(oldObject, obj, key)
}

func (c *threadSafeMap) Delete(key string) {
	c.DeleteWithObject(key, nil)
}

func (c *threadSafeMap) DeleteWithObject(key string, obj interface{}) {
	var rv string
	var rvInt int64
	var rvErr, parseErr error
	if obj != nil {
		rv, rvErr = rvFromObject(obj)
		rvInt, parseErr = parseRVForMetricsWithTruncation(rv)
	}
	c.lock.Lock()
	defer c.lock.Unlock()
	c.deleteLocked(key)
	if obj != nil && rvErr == nil {
		c.rv = rv
		if parseErr == nil {
			c.metrics.storeResourceVersion.Set(float64(rvInt))
		}
	}
}

func (c *threadSafeMap) deleteLocked(key string) {
	if obj, exists := c.items[key]; exists {
		c.index.updateIndices(obj, nil, key)
		delete(c.items, key)
	}
}

func (c *threadSafeMap) Get(key string) (item interface{}, exists bool) {
	c.lock.RLock()
	defer c.lock.RUnlock()
	item, exists = c.items[key]
	return item, exists
}

func (c *threadSafeMap) List() []interface{} {
	c.lock.RLock()
	defer c.lock.RUnlock()
	list := make([]interface{}, 0, len(c.items))
	for _, item := range c.items {
		list = append(list, item)
	}
	return list
}

// ListKeys returns a list of all the keys of the objects currently
// in the threadSafeMap.
func (c *threadSafeMap) ListKeys() []string {
	c.lock.RLock()
	defer c.lock.RUnlock()
	list := make([]string, 0, len(c.items))
	for key := range c.items {
		list = append(list, key)
	}
	return list
}

func (c *threadSafeMap) Replace(items map[string]interface{}, resourceVersion string) {
	var rvInt int64
	var parseErr error
	if resourceVersion != "" {
		rvInt, parseErr = parseRVForMetricsWithTruncation(resourceVersion)
	}
	c.lock.Lock()
	defer c.lock.Unlock()
	c.items = items
	c.rv = resourceVersion
	if parseErr == nil {
		c.metrics.storeResourceVersion.Set(float64(rvInt))
	}
	// rebuild any index
	c.index.reset()
	for key, item := range c.items {
		c.index.updateIndices(nil, item, key)
	}
}

func rvFromObject(obj interface{}) (rv string, err error) {
	meta, err := meta.Accessor(obj)
	if err != nil {
		return "", err
	}
	rv = meta.GetResourceVersion()
	return rv, nil
}

// Index returns a list of items that match the given object on the index function.
// Index is thread-safe so long as you treat all items as immutable.
func (c *threadSafeMap) Index(indexName string, obj interface{}) ([]interface{}, error) {
	c.lock.RLock()
	defer c.lock.RUnlock()

	storeKeySet, err := c.index.getKeysFromIndex(indexName, obj)
	if err != nil {
		return nil, err
	}

	list := make([]interface{}, 0, storeKeySet.Len())
	for storeKey := range storeKeySet {
		list = append(list, c.items[storeKey])
	}
	return list, nil
}

// LastStoreSyncResourceVersion returns the latest resource version that the store has seen.
func (c *threadSafeMap) LastStoreSyncResourceVersion() string {
	// We cannot return the resource version if the AtomicFIFO feature gate is not enabled.
	if !clientgofeaturegate.FeatureGates().Enabled(clientgofeaturegate.AtomicFIFO) {
		return ""
	}
	c.lock.RLock()
	defer c.lock.RUnlock()
	return c.rv
}

// Bookmark sets the latest resource version that the store has seen.
func (c *threadSafeMap) Bookmark(rv string) {
	var rvInt int64
	var parseErr error
	if rv != "" {
		rvInt, parseErr = parseRVForMetricsWithTruncation(rv)
	}
	c.lock.Lock()
	defer c.lock.Unlock()
	c.rv = rv
	if parseErr == nil {
		c.metrics.storeResourceVersion.Set(float64(rvInt))
	}
}

// ByIndex returns a list of the items whose indexed values in the given index include the given indexed value
func (c *threadSafeMap) ByIndex(indexName, indexedValue string) ([]interface{}, error) {
	c.lock.RLock()
	defer c.lock.RUnlock()

	set, err := c.index.getKeysByIndex(indexName, indexedValue)
	if err != nil {
		return nil, err
	}
	list := make([]interface{}, 0, set.Len())
	for key := range set {
		list = append(list, c.items[key])
	}

	return list, nil
}

// ByIndexCount returns the number of items whose indexed values in the given index include the given indexed value
// without allocating a result slice.
func (c *threadSafeMap) ByIndexCount(indexName, indexedValue string) (int, error) {
	c.lock.RLock()
	defer c.lock.RUnlock()

	set, err := c.index.getKeysByIndex(indexName, indexedValue)
	if err != nil {
		return 0, err
	}
	return set.Len(), nil
}

// IndexKeys returns a list of the Store keys of the objects whose indexed values in the given index include the given indexed value.
// IndexKeys is thread-safe so long as you treat all items as immutable.
func (c *threadSafeMap) IndexKeys(indexName, indexedValue string) ([]string, error) {
	c.lock.RLock()
	defer c.lock.RUnlock()

	set, err := c.index.getKeysByIndex(indexName, indexedValue)
	if err != nil {
		return nil, err
	}
	return sets.List(set), nil
}

func (c *threadSafeMap) ListIndexFuncValues(indexName string) []string {
	c.lock.RLock()
	defer c.lock.RUnlock()

	return c.index.getIndexValues(indexName)
}

func (c *threadSafeMap) GetIndexers() Indexers {
	return c.index.indexers
}

func (c *threadSafeMap) AddIndexers(newIndexers Indexers) error {
	c.lock.Lock()
	defer c.lock.Unlock()

	if err := c.index.addIndexers(newIndexers); err != nil {
		return err
	}

	// If there are already items, index them
	for key, item := range c.items {
		for name := range newIndexers {
			c.index.updateSingleIndex(name, nil, item, key)
		}
	}

	return nil
}

func (c *threadSafeMap) Resync() error {
	// Nothing to do
	return nil
}

func NewThreadSafeStore(indexers Indexers, indices Indices, opts ...ThreadSafeStoreOption) ThreadSafeStore {
	store := &threadSafeMap{
		items: map[string]interface{}{},
		index: &storeIndex{
			indexers:              indexers,
			indices:               indices,
			hasMetaNamespaceIndex: isMetaNamespaceIndexFunc(indexers[NamespaceIndex]),
		},
	}
	for _, opt := range opts {
		opt(store)
	}
	if store.metrics == nil {
		store.metrics = newStoreMetrics(InformerNameAndResource{}, noopInformerMetricsProvider{})
	}
	return store
}

func parseRVForMetricsWithTruncation(rv string) (int64, error) {
	if rv == "" {
		return 0, nil
	}
	// Truncate to last 15 digits to ensure metrics are always less than 2^53-1
	// and avoid imprecise float64 representation.
	if len(rv) > 15 {
		rv = rv[len(rv)-15:]
	}
	return strconv.ParseInt(rv, 10, 64)
}
