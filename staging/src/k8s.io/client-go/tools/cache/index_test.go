/*
Copyright 2015 The Kubernetes Authors.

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
	"runtime"
	"slices"
	"strings"
	"testing"

	"k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/util/sets"
)

func testIndexFunc(obj interface{}) ([]string, error) {
	pod := obj.(*v1.Pod)
	return []string{pod.Labels["foo"]}, nil
}

func TestGetIndexFuncValues(t *testing.T) {
	index := NewIndexer(MetaNamespaceKeyFunc, Indexers{"testmodes": testIndexFunc})

	pod1 := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "one", Labels: map[string]string{"foo": "bar"}}}
	pod2 := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "two", Labels: map[string]string{"foo": "bar"}}}
	pod3 := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "tre", Labels: map[string]string{"foo": "biz"}}}

	index.Add(pod1)
	index.Add(pod2)
	index.Add(pod3)

	keys := index.ListIndexFuncValues("testmodes")
	if len(keys) != 2 {
		t.Errorf("Expected 2 keys but got %v", len(keys))
	}

	for _, key := range keys {
		if key != "bar" && key != "biz" {
			t.Errorf("Expected only 'bar' or 'biz' but got %s", key)
		}
	}
}

func testUsersIndexFunc(obj interface{}) ([]string, error) {
	pod := obj.(*v1.Pod)
	usersString := pod.Annotations["users"]

	return strings.Split(usersString, ","), nil
}

func TestMultiIndexKeys(t *testing.T) {
	index := NewIndexer(MetaNamespaceKeyFunc, Indexers{"byUser": testUsersIndexFunc})

	pod1 := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "one", Annotations: map[string]string{"users": "ernie,bert"}}}
	pod2 := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "two", Annotations: map[string]string{"users": "bert,oscar"}}}
	pod3 := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "tre", Annotations: map[string]string{"users": "ernie,elmo"}}}

	index.Add(pod1)
	index.Add(pod2)
	index.Add(pod3)

	expected := map[string]sets.Set[string]{}
	expected["ernie"] = sets.New("one", "tre")
	expected["bert"] = sets.New("one", "two")
	expected["elmo"] = sets.New("tre")
	expected["oscar"] = sets.New("two")
	expected["elmo1"] = sets.Set[string]{}
	{
		for k, v := range expected {
			found := sets.Set[string]{}
			indexResults, err := index.ByIndex("byUser", k)
			if err != nil {
				t.Errorf("Unexpected error %v", err)
			}
			for _, item := range indexResults {
				found.Insert(item.(*v1.Pod).Name)
			}
			if !found.Equal(v) {
				t.Errorf("missing items, index %s, expected %v but found %v", k, sets.List(v), sets.List(found))
			}
		}
	}

	index.Delete(pod3)
	erniePods, err := index.ByIndex("byUser", "ernie")
	if err != nil {
		t.Errorf("unexpected error: %v", err)
	}
	if len(erniePods) != 1 {
		t.Errorf("Expected 1 pods but got %v", len(erniePods))
	}
	for _, erniePod := range erniePods {
		if erniePod.(*v1.Pod).Name != "one" {
			t.Errorf("Expected only 'one' but got %s", erniePod.(*v1.Pod).Name)
		}
	}

	elmoPods, err := index.ByIndex("byUser", "elmo")
	if err != nil {
		t.Errorf("unexpected error: %v", err)
	}
	if len(elmoPods) != 0 {
		t.Errorf("Expected 0 pods but got %v", len(elmoPods))
	}

	copyOfPod2 := pod2.DeepCopy()
	copyOfPod2.Annotations["users"] = "oscar"
	index.Update(copyOfPod2)
	bertPods, err := index.ByIndex("byUser", "bert")
	if err != nil {
		t.Errorf("unexpected error: %v", err)
	}
	if len(bertPods) != 1 {
		t.Errorf("Expected 1 pods but got %v", len(bertPods))
	}
	for _, bertPod := range bertPods {
		if bertPod.(*v1.Pod).Name != "one" {
			t.Errorf("Expected only 'one' but got %s", bertPod.(*v1.Pod).Name)
		}
	}
}

func TestKeySet(t *testing.T) {
	var s keySet
	check := func(step string, want []string, inline bool) {
		t.Helper()
		if got := s.list(); !slices.Equal(got, want) {
			t.Errorf("%s: list() = %v, want %v", step, got, want)
		}
		if s.len() != len(want) {
			t.Errorf("%s: len() = %d, want %d", step, s.len(), len(want))
		}
		if all := slices.Sorted(s.all); !slices.Equal(all, want) {
			t.Errorf("%s: all() = %v, want %v", step, all, want)
		}
		if (s.set == nil) != inline {
			t.Errorf("%s: set allocated = %v, want %v", step, s.set != nil, !inline)
		}
	}

	check("empty", []string{}, true)
	s = s.insert("a")
	check("one key", []string{"a"}, true)
	s = s.insert("a")
	check("same key again", []string{"a"}, true)
	s = s.insert("b")
	check("two keys", []string{"a", "b"}, false)
	s = s.insert("c")
	check("three keys", []string{"a", "b", "c"}, false)
	s = s.delete("b")
	check("two keys left", []string{"a", "c"}, false)
	s = s.delete("a")
	check("one key left", []string{"c"}, true)
	s = s.delete("x")
	check("delete a missing key", []string{"c"}, true)
	s = s.delete("c")
	check("all deleted", []string{}, true)

	// The empty key always lives in the set, so that the zero keySet is empty.
	s = s.insert("")
	check("empty key", []string{""}, false)
	s = s.insert("a")
	check("empty key and another", []string{"", "a"}, false)
	s = s.delete("a")
	check("empty key left", []string{""}, false)
	s = s.delete("")
	check("empty key deleted", []string{}, true)
	s = s.insert("a").insert("")
	s = s.delete("")
	check("other key left", []string{"a"}, true)
}

// BenchmarkIndex measures a store with an index whose values are unique, such
// as a pod IP, and one whose values ten objects share.
func BenchmarkIndex(b *testing.B) {
	const n = 10000
	keys := make([]string, n)
	for i := range keys {
		keys[i] = fmt.Sprintf("ns/obj-%05d", i)
	}
	newStore := func() Indexer {
		return NewIndexer(func(obj interface{}) (string, error) { return obj.(string), nil }, Indexers{
			"unique": func(obj interface{}) ([]string, error) { return []string{obj.(string)}, nil },
			"shared": func(obj interface{}) ([]string, error) {
				key := obj.(string)
				return []string{key[:len(key)-1]}, nil
			},
		})
	}
	filled := func(b *testing.B) Indexer {
		store := newStore()
		for _, key := range keys {
			if err := store.Add(key); err != nil {
				b.Fatal(err)
			}
		}
		b.ReportAllocs()
		return store
	}

	b.Run("Fill", func(b *testing.B) {
		var stores []Indexer
		var before, after runtime.MemStats
		runtime.GC()
		runtime.ReadMemStats(&before)
		for b.Loop() {
			stores = append(stores, filled(b))
		}
		runtime.GC()
		runtime.ReadMemStats(&after)
		b.ReportMetric(float64(after.HeapAlloc-before.HeapAlloc)/float64(len(stores))/n, "retained-B/obj")
		runtime.KeepAlive(stores)
	})
	b.Run("ByIndexUnique", func(b *testing.B) {
		store, i := filled(b), 0
		for b.Loop() {
			_, _ = store.ByIndex("unique", keys[i%n])
			i++
		}
	})
	b.Run("ByIndexShared", func(b *testing.B) {
		store, i := filled(b), 0
		for b.Loop() {
			key := keys[i%n]
			_, _ = store.ByIndex("shared", key[:len(key)-1])
			i++
		}
	})
	b.Run("IndexKeysUnique", func(b *testing.B) {
		store, i := filled(b), 0
		for b.Loop() {
			_, _ = store.IndexKeys("unique", keys[i%n])
			i++
		}
	})
	b.Run("DeleteAdd", func(b *testing.B) {
		store, i := filled(b), 0
		for b.Loop() {
			key := keys[i%n]
			_ = store.Delete(key)
			_ = store.Add(key)
			i++
		}
	})
}
