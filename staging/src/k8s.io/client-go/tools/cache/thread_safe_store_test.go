/*
Copyright 2019 The Kubernetes Authors.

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
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/util/sets"
)

func TestThreadSafeStoreDeleteRemovesEmptySetsFromIndex(t *testing.T) {
	testIndexer := "testIndexer"

	indexers := Indexers{
		testIndexer: func(obj interface{}) (strings []string, e error) {
			indexes := []string{obj.(string)}
			return indexes, nil
		},
	}

	indices := Indices{}
	store := NewThreadSafeStore(indexers, indices).(*threadSafeMap)

	testKey := "testKey"

	store.Add(testKey, testKey)

	// Assumption check, there should be a set for the `testKey` with one element in the added index
	set := store.index.indices[testIndexer][testKey]

	if len(set) != 1 {
		t.Errorf("Initial assumption of index backing string set having 1 element failed. Actual elements: %d", len(set))
		return
	}

	store.Delete(testKey)
	set, present := store.index.indices[testIndexer][testKey]

	if present {
		t.Errorf("Index backing string set not deleted from index. Set length: %d", len(set))
	}
}

func TestThreadSafeStoreAddKeepsNonEmptySetPostDeleteFromIndex(t *testing.T) {
	testIndexer := "testIndexer"
	testIndex := "testIndex"

	indexers := Indexers{
		testIndexer: func(obj interface{}) (strings []string, e error) {
			indexes := []string{testIndex}
			return indexes, nil
		},
	}

	indices := Indices{}
	store := NewThreadSafeStore(indexers, indices).(*threadSafeMap)

	store.Add("retain", "retain")
	store.Add("delete", "delete")

	// Assumption check, there should be a set for the `testIndex` with two elements
	set := store.index.indices[testIndexer][testIndex]

	if len(set) != 2 {
		t.Errorf("Initial assumption of index backing string set having 2 elements failed. Actual elements: %d", len(set))
		return
	}

	store.Delete("delete")
	set, present := store.index.indices[testIndexer][testIndex]

	if !present {
		t.Errorf("Index backing string set erroneously deleted from index.")
		return
	}

	if len(set) != 1 {
		t.Errorf("Index backing string set has incorrect length, expect 1. Set length: %d", len(set))
	}
}

func TestThreadSafeStoreIndexingFunctionsWithMultipleValues(t *testing.T) {
	testIndexer := "testIndexer"

	indexers := Indexers{
		testIndexer: func(obj interface{}) ([]string, error) {
			return strings.Split(obj.(string), ","), nil
		},
	}

	indices := Indices{}
	store := NewThreadSafeStore(indexers, indices).(*threadSafeMap)

	store.Add("key1", "foo")
	store.Add("key2", "bar")

	assert := assert.New(t)

	compare := func(key string, expected []string) error {
		values := sets.List(store.index.indices[testIndexer][key])
		if cmp.Equal(values, expected) {
			return nil
		}
		return fmt.Errorf("unexpected index for key %s, diff=%s", key, cmp.Diff(values, expected))
	}

	assert.NoError(compare("foo", []string{"key1"}))
	assert.NoError(compare("bar", []string{"key2"}))

	store.Update("key2", "foo,bar")

	assert.NoError(compare("foo", []string{"key1", "key2"}))
	assert.NoError(compare("bar", []string{"key2"}))

	store.Update("key1", "foo,bar")

	assert.NoError(compare("foo", []string{"key1", "key2"}))
	assert.NoError(compare("bar", []string{"key1", "key2"}))

	store.Add("key3", "foo,bar,baz")

	assert.NoError(compare("foo", []string{"key1", "key2", "key3"}))
	assert.NoError(compare("bar", []string{"key1", "key2", "key3"}))
	assert.NoError(compare("baz", []string{"key3"}))

	store.Update("key1", "foo")

	assert.NoError(compare("foo", []string{"key1", "key2", "key3"}))
	assert.NoError(compare("bar", []string{"key2", "key3"}))
	assert.NoError(compare("baz", []string{"key3"}))

	store.Update("key2", "bar")

	assert.NoError(compare("foo", []string{"key1", "key3"}))
	assert.NoError(compare("bar", []string{"key2", "key3"}))
	assert.NoError(compare("baz", []string{"key3"}))

	store.Delete("key1")

	assert.NoError(compare("foo", []string{"key3"}))
	assert.NoError(compare("bar", []string{"key2", "key3"}))
	assert.NoError(compare("baz", []string{"key3"}))

	store.Delete("key3")

	assert.NoError(compare("foo", []string{}))
	assert.NoError(compare("bar", []string{"key2"}))
	assert.NoError(compare("baz", []string{}))
}

func TestThreadSafeStoreRV(t *testing.T) {
	t.Run("Initial state", func(t *testing.T) {
		store := NewThreadSafeStore(Indexers{}, Indices{}).(*threadSafeMap)
		if rv := store.LastStoreSyncResourceVersion(); rv != "" {
			t.Errorf("Expected initial RV to be \"\", got %q", rv)
		}
	})

	t.Run("Add Update and Delete", func(t *testing.T) {
		store := NewThreadSafeStore(Indexers{}, Indices{}).(*threadSafeMap)

		// Add obj with RV "10"
		store.Add("key1", &metav1.ObjectMeta{ResourceVersion: "10"})
		if rv := store.LastStoreSyncResourceVersion(); rv != "10" {
			t.Errorf("Expected RV to be \"10\", got %q", rv)
		}

		// Add obj with same RV "10"
		store.Add("key3", &metav1.ObjectMeta{ResourceVersion: "10"})
		if rv := store.LastStoreSyncResourceVersion(); rv != "10" {
			t.Errorf("Expected RV to remain \"10\" after adding same RV, got %q", rv)
		}

		// Add obj with higher RV "20"
		store.Add("key4", &metav1.ObjectMeta{ResourceVersion: "20"})
		if rv := store.LastStoreSyncResourceVersion(); rv != "20" {
			t.Errorf("Expected RV to be \"20\", got %q", rv)
		}

		// Delete an earlier object with a newer RV
		store.DeleteWithObject("key4", &metav1.ObjectMeta{ResourceVersion: "30"})
		if rv := store.LastStoreSyncResourceVersion(); rv != "30" {
			t.Errorf("Expected RV to become \"30\" after deletion %q", rv)
		}

		// Add non-meta object, should not be updated
		store.Add("key5", "just a string")
		if rv := store.LastStoreSyncResourceVersion(); rv != "30" {
			t.Errorf("Expected RV to remain \"30\" after adding non-meta object, got %q", rv)
		}

		// Add obj with RV "40"
		store.Add("key6", &metav1.ObjectMeta{ResourceVersion: "40"})
		if rv := store.LastStoreSyncResourceVersion(); rv != "40" {
			t.Errorf("Expected RV to be \"40\", got %q", rv)
		}

		// Nil delete
		store.Delete("key6")
		if rv := store.LastStoreSyncResourceVersion(); rv != "40" {
			t.Errorf("Expected RV to remain \"40\" after delete, got %q", rv)
		}

		txns := []ThreadSafeStoreTransaction{
			{
				Transaction{
					Object: &metav1.ObjectMeta{ResourceVersion: "40"},
					Type:   TransactionTypeUpdate,
				},
				"key9",
			},
			{
				Transaction{
					Object: &metav1.ObjectMeta{ResourceVersion: "30"},
					Type:   TransactionTypeUpdate,
				},
				"key10",
			},
			{
				Transaction{
					Object: &metav1.ObjectMeta{ResourceVersion: "50"},
					Type:   TransactionTypeUpdate,
				},
				"key11",
			},
		}
		store.Transaction(txns...)
		if rv := store.LastStoreSyncResourceVersion(); rv != "50" {
			t.Errorf("Expected RV to be \"50\" after transaction, got %q", rv)
		}
	})

	t.Run("Replace", func(t *testing.T) {
		store := NewThreadSafeStore(Indexers{}, Indices{}).(*threadSafeMap)
		store.Add("key1", &metav1.ObjectMeta{ResourceVersion: "10"})

		if rv := store.LastStoreSyncResourceVersion(); rv != "10" {
			t.Fatalf("Setup failed, expected RV \"10\", got %q", rv)
		}

		items := map[string]interface{}{
			"key3": &metav1.ObjectMeta{ResourceVersion: "40"},
			"key2": &metav1.ObjectMeta{ResourceVersion: "30"},
		}

		store.Replace(items, "50")

		if rv := store.LastStoreSyncResourceVersion(); rv != "50" {
			t.Errorf("Expected RV to be \"50\" after Replace(), got %q", rv)
		}
	})

	t.Run("Delete", func(t *testing.T) {
		store := NewThreadSafeStore(Indexers{}, Indices{}).(*threadSafeMap)
		store.Add("key1", &metav1.ObjectMeta{ResourceVersion: "10"})

		if rv := store.LastStoreSyncResourceVersion(); rv != "10" {
			t.Fatalf("Setup failed, expected RV \"10\", got %q", rv)
		}

		store.DeleteWithObject("key1", &metav1.ObjectMeta{ResourceVersion: "20"})

		if rv := store.LastStoreSyncResourceVersion(); rv != "20" {
			t.Errorf("Expected RV to be \"20\" after Delete(), got %q", rv)
		}
	})
}

func TestThreadSafeStoreTransactionRepeatedKeys(t *testing.T) {
	newIndexers := func(indexed *[]string) Indexers {
		return Indexers{
			"byValue": func(obj interface{}) ([]string, error) {
				if indexed != nil {
					*indexed = append(*indexed, obj.(string))
				}
				return strings.Split(obj.(string), ","), nil
			},
		}
	}
	update := func(key, obj string) ThreadSafeStoreTransaction {
		return ThreadSafeStoreTransaction{Transaction{Type: TransactionTypeUpdate, Object: obj}, key}
	}
	del := func(key string) ThreadSafeStoreTransaction {
		return ThreadSafeStoreTransaction{Transaction{Type: TransactionTypeDelete}, key}
	}

	testCases := []struct {
		name    string
		initial map[string]string
		txns    []ThreadSafeStoreTransaction
		// expectedIndexed are the objects passed to the index function by the transaction:
		// only the original and the final object of every key, never an intermediate one.
		expectedIndexed []string
	}{
		{
			name:            "repeated updates of a new key",
			txns:            []ThreadSafeStoreTransaction{update("a", "x"), update("a", "y,z"), update("a", "z")},
			expectedIndexed: []string{"z"},
		},
		{
			name:            "repeated updates of a stored key back to its original object",
			initial:         map[string]string{"a": "x"},
			txns:            []ThreadSafeStoreTransaction{update("a", "y"), update("a", "x")},
			expectedIndexed: []string{"x", "x"},
		},
		{
			name: "add then delete",
			txns: []ThreadSafeStoreTransaction{update("a", "x"), del("a")},
		},
		{
			name:            "delete then add",
			initial:         map[string]string{"a": "x,y"},
			txns:            []ThreadSafeStoreTransaction{del("a"), update("a", "y,z")},
			expectedIndexed: []string{"x,y", "y,z"},
		},
		{
			name:            "interleaved keys sharing index values",
			initial:         map[string]string{"b": "x"},
			txns:            []ThreadSafeStoreTransaction{update("a", "x"), update("b", "y"), update("a", "y"), del("b"), update("a", "x,y")},
			expectedIndexed: []string{"x", "x,y"},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			var indexed []string
			store := NewThreadSafeStore(newIndexers(&indexed), Indices{}).(*threadSafeMap)
			individual := NewThreadSafeStore(newIndexers(nil), Indices{}).(*threadSafeMap)
			for key, obj := range tc.initial {
				store.Add(key, obj)
				individual.Add(key, obj)
			}
			indexed = nil // ignore the calls made by the initial Adds

			store.Transaction(tc.txns...)
			for _, txn := range tc.txns {
				if txn.Type == TransactionTypeDelete {
					individual.Delete(txn.Key)
				} else {
					individual.Update(txn.Key, txn.Object)
				}
			}

			assert.ElementsMatch(t, tc.expectedIndexed, indexed)
			assert.Equal(t, individual.items, store.items)
			values := individual.ListIndexFuncValues("byValue")
			assert.ElementsMatch(t, values, store.ListIndexFuncValues("byValue"))
			for _, value := range values {
				want, err := individual.IndexKeys("byValue", value)
				require.NoError(t, err)
				got, err := store.IndexKeys("byValue", value)
				require.NoError(t, err)
				assert.ElementsMatch(t, want, got, "index value %q", value)
			}
		})
	}
}

func BenchmarkIndexer(b *testing.B) {
	// The following benchmark imitates what is happening in indexes
	// used in storage layer, where indexing is mostly static (e.g.
	// indexing objects by their (namespace, name)).
	// The 5000 number imitates indexing nodes in 5000-node cluster.
	for _, valuesPerObject := range []int{1, 10} {
		b.Run(fmt.Sprintf("valuesPerObject=%d", valuesPerObject), func(b *testing.B) {
			testIndexer := "testIndexer"
			indexers := Indexers{
				testIndexer: func(obj interface{}) ([]string, error) {
					return append([]string(nil), obj.([]string)...), nil
				},
			}

			store := NewThreadSafeStore(indexers, Indices{}).(*threadSafeMap)
			objectCount := 5000
			keys := make([]string, objectCount)
			objects := make([][]string, objectCount)
			for i := range objectCount {
				keys[i] = fmt.Sprintf("object-number-%d", i)
				vals := make([]string, valuesPerObject)
				for v := range valuesPerObject {
					vals[v] = fmt.Sprintf("object-number-%d-val-%d", i, v)
				}
				objects[i] = vals
				store.Add(keys[i], objects[i])
			}

			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				idx := i % objectCount
				store.Update(keys[idx], objects[idx])
			}
		})
	}
}

func TestMetaNamespaceIndexFastPath(t *testing.T) {
	store := NewThreadSafeStore(Indexers{NamespaceIndex: MetaNamespaceIndexFunc}, Indices{}).(*threadSafeMap)
	require.True(t, store.index.hasMetaNamespaceIndex)

	obj1 := &metav1.PartialObjectMetadata{ObjectMeta: metav1.ObjectMeta{Namespace: "ns1", Name: "a"}}
	obj1UpdatedSameNS := &metav1.PartialObjectMetadata{ObjectMeta: metav1.ObjectMeta{Namespace: "ns1", Name: "a", ResourceVersion: "2"}}
	obj1UpdatedDiffNS := &metav1.PartialObjectMetadata{ObjectMeta: metav1.ObjectMeta{Namespace: "ns2", Name: "a", ResourceVersion: "3"}}
	obj2 := &metav1.PartialObjectMetadata{ObjectMeta: metav1.ObjectMeta{Namespace: "ns1", Name: "b"}}

	store.Add("ns1/a", obj1)
	store.Add("ns1/b", obj2)

	got, err := store.ByIndex(NamespaceIndex, "ns1")
	require.NoError(t, err)
	assert.Len(t, got, 2)

	// Same-namespace update preserves index without creating extra entries.
	store.Update("ns1/a", obj1UpdatedSameNS)
	keys, err := store.IndexKeys(NamespaceIndex, "ns1")
	require.NoError(t, err)
	assert.ElementsMatch(t, []string{"ns1/a", "ns1/b"}, keys)

	// Cross-namespace update moves key cleanly.
	store.Update("ns1/a", obj1UpdatedDiffNS)
	keysNS1, err := store.IndexKeys(NamespaceIndex, "ns1")
	require.NoError(t, err)
	assert.ElementsMatch(t, []string{"ns1/b"}, keysNS1)
	keysNS2, err := store.IndexKeys(NamespaceIndex, "ns2")
	require.NoError(t, err)
	assert.ElementsMatch(t, []string{"ns1/a"}, keysNS2)

	// Index(NamespaceIndex, obj) continues to work identically.
	indexed, err := store.Index(NamespaceIndex, &metav1.ObjectMeta{Namespace: "ns2"})
	require.NoError(t, err)
	assert.Len(t, indexed, 1)

	// Delete removes the empty namespace bucket.
	store.Delete("ns1/a")
	_, exists := store.index.indices[NamespaceIndex]["ns2"]
	assert.False(t, exists)

	// Custom indexer under NamespaceIndex must not enable the MetaNamespaceIndexFunc fast path.
	customStore := NewThreadSafeStore(Indexers{
		NamespaceIndex: func(obj interface{}) ([]string, error) {
			return []string{"custom"}, nil
		},
	}, Indices{}).(*threadSafeMap)
	require.False(t, customStore.index.hasMetaNamespaceIndex)
	customStore.Add("k1", obj1)
	customKeys, err := customStore.IndexKeys(NamespaceIndex, "custom")
	require.NoError(t, err)
	assert.ElementsMatch(t, []string{"k1"}, customKeys)
}

func TestByIndexCount(t *testing.T) {
	indexers := Indexers{
		"byGroup": func(obj interface{}) ([]string, error) {
			return []string{obj.(string)}, nil
		},
	}
	rawIdx := NewIndexer(func(obj interface{}) (string, error) {
		return obj.(string), nil
	}, indexers)

	counter, ok := rawIdx.(interface {
		ByIndexCount(indexName, indexedValue string) (int, error)
	})
	require.True(t, ok, "NewIndexer must implement ByIndexCount")
	idx := rawIdx.(*cache)

	// Missing index returns error matching ByIndex.
	if _, err := counter.ByIndexCount("missing", "a"); err == nil {
		t.Fatalf("expected error for missing index")
	}
	if n, err := counter.ByIndexCount("byGroup", "g1"); err != nil || n != 0 {
		t.Fatalf("expected (0, nil), got (%d, %v)", n, err)
	}

	store := idx.cacheStorage.(*threadSafeMap)
	store.Add("k1", "g1")
	store.Add("k2", "g1")
	store.Add("k3", "g2")

	if n, err := counter.ByIndexCount("byGroup", "g1"); err != nil || n != 2 {
		t.Fatalf("expected (2, nil) for g1, got (%d, %v)", n, err)
	}
	if n, err := counter.ByIndexCount("byGroup", "g2"); err != nil || n != 1 {
		t.Fatalf("expected (1, nil) for g2, got (%d, %v)", n, err)
	}
	store.Delete("k1")
	if n, err := counter.ByIndexCount("byGroup", "g1"); err != nil || n != 1 {
		t.Fatalf("expected (1, nil) for g1 after delete, got (%d, %v)", n, err)
	}
}
