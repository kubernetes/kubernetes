/*
Copyright 2017 The Kubernetes Authors.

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

package assumecache

import (
	"errors"
	"fmt"
	"testing"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/client-go/tools/cache"
	"k8s.io/klog/v2/ktesting"
)

// sufficient for one assume cache.
type testInformer struct {
	handler cache.ResourceEventHandler
	indexer cache.Indexer
	t       *testing.T
}

func (i *testInformer) AddEventHandler(handler cache.ResourceEventHandler) (cache.ResourceEventHandlerRegistration, error) {
	i.handler = handler
	return &fakeRegistration{}, nil
}

func (i *testInformer) GetIndexer() cache.Indexer {
	return i.indexer
}

func (i *testInformer) add(obj interface{}) {
	if err := i.indexer.Add(obj); err != nil {
		i.t.Fatalf("failed to add object into indexer: %v", err)
	}
	i.handler.OnAdd(obj, false)
}

func (i *testInformer) update(oldObj, obj interface{}) {
	if err := i.indexer.Update(obj); err != nil {
		i.t.Fatalf("failed to update object to indexer: %v", err)
	}
	i.handler.OnUpdate(oldObj, obj)
}

func (i *testInformer) delete(obj interface{}) {
	if err := i.indexer.Delete(obj); err != nil {
		i.t.Fatalf("failed to delete object from indexer: %v", err)
	}
	i.handler.OnDelete(obj)
}

func verifyList(t *testing.T, cache testCache, expected map[string]*testObj, indexedValue string) {
	t.Helper()
	got, err := cache.ByIndex(testIndex, indexedValue)
	if err != nil {
		t.Fatalf("failed to get indexed objects: %v", err)
	}
	if len(got) != len(expected) {
		t.Errorf("ByIndex() returned %v objects, expected %v", len(got), len(expected))
	}
	for _, obj := range got {
		expected, ok := expected[obj.Name]
		if !ok {
			t.Errorf("ByIndex() returned unexpected object %q", obj.Name)
		}
		if expected != obj {
			t.Errorf("ByIndex() returned object %p, expected %p", obj, expected)
		}
	}
}

func TestBasicCache(t *testing.T) {
	informer, cache := newTestCache(t)

	// Get object that doesn't exist
	obj, err := cache.Get("nothere")
	if err == nil {
		t.Errorf("Get() returned unexpected success")
	}
	if obj != nil {
		t.Errorf("Get() returned unexpected PV %q", obj.Name)
	}

	// Add a bunch of objects
	objects := map[string]*testObj{}
	for i := range 10 {
		obj := makeObj(fmt.Sprintf("test-%v", i), "1", "")
		objects[obj.Name] = obj
		informer.add(obj)
	}

	// List them
	verifyList(t, cache, objects, "")

	// Update an object
	updated := makeObj("test-3", "1", "")
	informer.update(objects["test-3"], updated)
	objects[updated.Name] = updated

	// List them
	verifyList(t, cache, objects, "")

	// Delete an object
	deleted := objects["test-7"]
	delete(objects, deleted.Name)
	informer.delete(deleted)

	// List them
	verifyList(t, cache, objects, "")
}

func TestPVCacheWithIndex(t *testing.T) {
	informer, cache := newTestCache(t)

	// Add a bunch of objects
	objects1 := map[string]*testObj{}
	for i := range 10 {
		obj := makeObj(fmt.Sprintf("test-%v", i), "1", "")
		obj.Annotations["test"] = "test1"
		objects1[obj.Name] = obj
		informer.add(obj)
	}

	// Add a bunch of objects
	objects2 := map[string]*testObj{}
	for i := range 10 {
		obj := makeObj(fmt.Sprintf("test2-%v", i), "1", "")
		obj.Annotations["test"] = "test2"
		objects2[obj.Name] = obj
		informer.add(obj)
	}

	// List them
	verifyList(t, cache, objects1, "test1")
	verifyList(t, cache, objects2, "test2")

	// Update an object
	updated := makeObj("test-3", "2", "")
	updated.Annotations["test"] = "test1"
	informer.update(objects1[updated.Name], updated)
	objects1[updated.Name] = updated

	// List them
	verifyList(t, cache, objects1, "test1")
	verifyList(t, cache, objects2, "test2")

	// Delete an object
	deletedPV := objects1["test-7"]
	delete(objects1, deletedPV.Name)
	informer.delete(deletedPV)

	// List them
	verifyList(t, cache, objects1, "test1")
	verifyList(t, cache, objects2, "test2")
}

type testObj = metav1.ObjectMeta

func makeObj(name, version, namespace string) *testObj {
	return &testObj{
		Name:            name,
		Namespace:       namespace,
		ResourceVersion: version,
		Annotations:     map[string]string{},
	}
}

type testCache = *AssumeCache[*testObj]

func verifyObj(cache testCache, key string, expected *testObj) error {
	obj, err := cache.Get(key)
	if err != nil {
		return err
	}
	if obj != expected {
		return fmt.Errorf("Get() returned %p, expected %p", obj, expected)
	}
	return nil
}

const testIndex = "testIndex"

const testAnnotationKey = "volume.kubernetes.io/selected-node"

func newTestCache(t *testing.T) (*testInformer, testCache) {
	logger, _ := ktesting.NewTestContext(t)
	informer := &testInformer{
		indexer: cache.NewIndexer(cache.MetaNamespaceKeyFunc, cache.Indexers{
			testIndex: func(obj interface{}) ([]string, error) {
				return []string{obj.(*testObj).Annotations["test"]}, nil
			},
		}),
		t: t,
	}
	cache, err := NewAssumeCache[*testObj](logger, informer, schema.GroupResource{Resource: "tests"})
	if err != nil {
		t.Fatalf("NewAssumeCache() failed: %v", err)
	}
	return informer, cache
}

func TestAssume(t *testing.T) {
	scenarios := map[string]struct {
		old           *testObj
		new           *testObj
		shouldSucceed bool
	}{
		"success-same-version": {
			old:           makeObj("pvc1", "5", "ns1"),
			new:           makeObj("pvc1", "5", "ns1"),
			shouldSucceed: true,
		},
		"fail-new-higher-version": {
			// A higher ResourceVersion is a written object; it must go through
			// AssumeWritten, not the optimistic Assume.
			old:           makeObj("pvc1", "5", "ns1"),
			new:           makeObj("pvc1", "6", "ns1"),
			shouldSucceed: false,
		},
		"fail-old-not-found": {
			old:           makeObj("pvc2", "5", "ns1"),
			new:           makeObj("pvc1", "5", "ns1"),
			shouldSucceed: false,
		},
		"fail-new-lower-version": {
			old:           makeObj("pvc1", "5", "ns1"),
			new:           makeObj("pvc1", "4", "ns1"),
			shouldSucceed: false,
		},
		"fail-new-bad-version": {
			old:           makeObj("pvc1", "5", "ns1"),
			new:           makeObj("pvc1", "a", "ns1"),
			shouldSucceed: false,
		},
		"fail-old-bad-version": {
			old:           makeObj("pvc1", "a", "ns1"),
			new:           makeObj("pvc1", "5", "ns1"),
			shouldSucceed: false,
		},
	}

	for name, scenario := range scenarios {
		t.Run(name, func(t *testing.T) {
			informer, cache := newTestCache(t)

			// Add old to cache
			informer.add(scenario.old)
			if err := verifyObj(cache, keyOf(scenario.old), scenario.old); err != nil {
				t.Fatalf("Failed to Get() after initial update: %v", err)
			}

			// Assume new
			err := cache.Assume(scenario.new)
			if scenario.shouldSucceed && err != nil {
				t.Errorf("Test %q failed: Assume() returned error %v", name, err)
			}
			if !scenario.shouldSucceed && err == nil {
				t.Errorf("Test %q failed: Assume() returned success but expected error", name)
			}

			// Check that Get returns correct version
			expectedPV := scenario.new
			if !scenario.shouldSucceed {
				expectedPV = scenario.old
			}
			if err := verifyObj(cache, keyOf(scenario.old), expectedPV); err != nil {
				t.Errorf("Failed to Get() after initial update: %v", err)
			}
		})
	}
}

func TestRestore(t *testing.T) {
	informer, cache := newTestCache(t)

	old := makeObj("pvc1", "5", "ns1")
	new := makeObj("pvc1", "5", "ns1")

	// Restore object that doesn't exist
	cache.Restore(&testObj{})

	// Add old to cache
	informer.add(old)
	if err := verifyObj(cache, keyOf(old), old); err != nil {
		t.Fatalf("Failed to Get() after initial update: %v", err)
	}

	// Restore
	cache.Restore(old)
	if err := verifyObj(cache, keyOf(old), old); err != nil {
		t.Fatalf("Failed to Get() after initial restore: %v", err)
	}

	// Assume new
	if err := cache.Assume(new); err != nil {
		t.Fatalf("Assume() returned error %v", err)
	}
	if err := verifyObj(cache, keyOf(old), new); err != nil {
		t.Fatalf("Failed to Get() after Assume: %v", err)
	}

	// Restore
	cache.Restore(new)
	if err := verifyObj(cache, keyOf(old), old); err != nil {
		t.Fatalf("Failed to Get() after restore: %v", err)
	}
}

func TestConcurrentAssume(t *testing.T) {
	informer, cache := newTestCache(t)

	obj1 := makeObj("pvc1", "5", "ns1")
	obj1Update := makeObj("pvc1", "5", "ns1")
	// Add object to cache
	informer.add(obj1)

	// Update obj 1
	if err := cache.Assume(obj1Update); err != nil {
		t.Fatalf("Assume() returned error %v", err)
	}
	if err := verifyObj(cache, keyOf(obj1Update), obj1Update); err != nil {
		t.Fatalf("Failed to Get() after Assume: %v", err)
	}

	obj2 := makeObj("pvc1", "7", "ns1")
	obj2Update := makeObj("pvc1", "7", "ns1")
	// obj updated externally
	informer.add(obj2)

	// Update obj 2
	if err := cache.Assume(obj2Update); err != nil {
		t.Fatalf("Assume() returned error %v", err)
	}
	// obj 1 failed with conflict
	cache.Restore(obj1Update)
	// Should still have obj 2 in cache
	if err := verifyObj(cache, keyOf(obj2Update), obj2Update); err != nil {
		t.Fatalf("Failed to Get() after restore: %v", err)
	}
}

func TestAssumeUpdateCache(t *testing.T) {
	informer, cache := newTestCache(t)

	// Add a object
	obj := makeObj("test-pvc0", "1", "test-ns")
	informer.add(obj)
	if err := verifyObj(cache, keyOf(obj), obj); err != nil {
		t.Fatalf("failed to get: %v", err)
	}

	// Assume
	newObj := obj.DeepCopy()
	newObj.Annotations[testAnnotationKey] = "test-node"
	if err := cache.Assume(newObj); err != nil {
		t.Fatalf("failed to assume: %v", err)
	}
	if err := verifyObj(cache, keyOf(obj), newObj); err != nil {
		t.Fatalf("failed to get after assume: %v", err)
	}

	// Add old
	informer.add(obj)
	if err := verifyObj(cache, keyOf(obj), newObj); err != nil {
		t.Fatalf("failed to get after old added: %v", err)
	}
}

func TestDelayedInformerEvent(t *testing.T) {
	informer, cache := newTestCache(t)

	obj1 := makeObj("test-pvc0", "1", "test-ns")
	obj2 := makeObj("test-pvc0", "2", "test-ns")
	// Only add indexer, simulating delayed informer event
	if err := informer.indexer.Add(obj2); err != nil {
		t.Fatalf("failed to add: %v", err)
	}

	newObj := obj2.DeepCopy()
	newObj.Annotations[testAnnotationKey] = "test-node"
	if err := cache.Assume(newObj); err != nil {
		t.Fatalf("failed to assume: %v", err)
	}

	// Send the delayed event
	informer.handler.OnAdd(obj1, false)
	informer.handler.OnDelete(obj1)
	informer.handler.OnAdd(obj2, false)
	// Expect assumed version not overwritten
	if err := verifyObj(cache, keyOf(newObj), newObj); err != nil {
		t.Fatalf("failed to get after assume: %v", err)
	}
}

// TestAssumeWritten verifies the no-op paths and the basic behavior of
// assuming an object that was already written to the apiserver.
func TestAssumeWritten(t *testing.T) {
	informer, cache := newTestCache(t)

	// Object absent from the informer: no-op, and must not create a phantom.
	if err := cache.AssumeWritten(makeObj("pvc1", "5", "ns1")); err != nil {
		t.Fatalf("AssumeWritten(absent) returned error: %v", err)
	}
	if _, err := cache.Get(keyOf(makeObj("pvc1", "5", "ns1"))); err == nil {
		t.Fatalf("AssumeWritten created a phantom for an object absent from the informer")
	}

	base := makeObj("pvc1", "5", "ns1")
	informer.add(base)

	// Informer already holds the same version: no-op, informer object is served.
	if err := cache.AssumeWritten(makeObj("pvc1", "5", "ns1")); err != nil {
		t.Fatalf("AssumeWritten(same) returned error: %v", err)
	}
	if err := verifyObj(cache, keyOf(base), base); err != nil {
		t.Fatalf("expected informer object after no-op AssumeWritten: %v", err)
	}

	// Newer written version: assumed and served until the informer catches up.
	newer := makeObj("pvc1", "7", "ns1")
	if err := cache.AssumeWritten(newer); err != nil {
		t.Fatalf("AssumeWritten(newer) returned error: %v", err)
	}
	if err := verifyObj(cache, keyOf(newer), newer); err != nil {
		t.Fatalf("expected assumed written object: %v", err)
	}
}

// TestGetAssumed verifies that GetAssumed reports whether the served object
// came from an assumption or from the informer store.
func TestGetAssumed(t *testing.T) {
	informer, cache := newTestCache(t)

	base := makeObj("pvc1", "5", "ns1")
	informer.add(base)

	// Informer object: assumed is false.
	if obj, assumed, err := cache.GetAssumed(keyOf(base)); err != nil || assumed || obj != base {
		t.Fatalf("GetAssumed(informer) = (%v, %v, %v), want (%v, false, nil)", obj, assumed, err, base)
	}

	// Written object not yet observed by the informer: assumed is true.
	newer := makeObj("pvc1", "7", "ns1")
	if err := cache.AssumeWritten(newer); err != nil {
		t.Fatalf("AssumeWritten(newer) returned error: %v", err)
	}
	if obj, assumed, err := cache.GetAssumed(keyOf(newer)); err != nil || !assumed || obj != newer {
		t.Fatalf("GetAssumed(assumed) = (%v, %v, %v), want (%v, true, nil)", obj, assumed, err, newer)
	}

	// Informer catches up: the assumption expires, assumed is false again.
	informer.add(newer)
	if obj, assumed, err := cache.GetAssumed(keyOf(newer)); err != nil || assumed || obj != newer {
		t.Fatalf("GetAssumed(caught up) = (%v, %v, %v), want (%v, false, nil)", obj, assumed, err, newer)
	}
}

// TestAssumeWrittenNotRevertedByIntermediateEvent verifies that when the
// controller writes an object several times in a row (e.g. spec then status)
// and assumes each server-returned version, a later informer event for an
// intermediate version does not revert the assumed newer version.
func TestAssumeWrittenNotRevertedByIntermediateEvent(t *testing.T) {
	informer, cache := newTestCache(t)

	// Base object at RV 100.
	informer.add(makeObj("pvc1", "100", "ns1"))

	// Two consecutive writes 100 -> 105 -> 106, each assumed while the informer
	// is still behind.
	if err := cache.AssumeWritten(makeObj("pvc1", "105", "ns1")); err != nil {
		t.Fatalf("AssumeWritten(105) failed: %v", err)
	}
	obj106 := makeObj("pvc1", "106", "ns1")
	if err := cache.AssumeWritten(obj106); err != nil {
		t.Fatalf("AssumeWritten(106) failed: %v", err)
	}
	if err := verifyObj(cache, keyOf(obj106), obj106); err != nil {
		t.Fatalf("Get after Assume(106): %v", err)
	}

	// The informer now delivers the intermediate version 105 first. The assumed
	// 106 must not be reverted to 105.
	informer.add(makeObj("pvc1", "105", "ns1"))
	if err := verifyObj(cache, keyOf(obj106), obj106); err != nil {
		t.Fatalf("assumed 106 was reverted by intermediate informer event: %v", err)
	}

	// Once the informer catches up to 106, the assumption expires and the
	// informer object is served.
	final106 := makeObj("pvc1", "106", "ns1")
	informer.add(final106)
	if err := verifyObj(cache, keyOf(final106), final106); err != nil {
		t.Fatalf("Get after informer caught up to 106: %v", err)
	}
}

// TestAssumeWrittenExpiredOnDelete verifies that a written (post-write)
// assumption does not resurrect an object that has been deleted from the
// informer.
func TestAssumeWrittenExpiredOnDelete(t *testing.T) {
	informer, cache := newTestCache(t)

	base := makeObj("pvc1", "100", "ns1")
	informer.add(base)

	// Assume a written version newer than the informer's.
	if err := cache.AssumeWritten(makeObj("pvc1", "105", "ns1")); err != nil {
		t.Fatalf("AssumeWritten(105) failed: %v", err)
	}

	// The object is deleted from the informer.
	informer.delete(base)

	// The assumed object must not survive the delete.
	if _, err := cache.Get(keyOf(base)); err == nil {
		t.Fatalf("Get() returned success after delete; assumed object was resurrected")
	}
}

// fakeRegistration is a minimal ResourceEventHandlerRegistration stub used by
// removableTestInformer to identify the registered handler across Add and Remove.
type fakeRegistration struct {
	cache.ResourceEventHandlerRegistration
}

// removableTestInformer extends testInformer with RemoveEventHandler support and
// optional AddEventHandler error injection so tests can verify AssumeCache.Close
// unregisters handlers cleanly.
type removableTestInformer struct {
	testInformer
	addErr      error
	removeErr   error
	activeReg   cache.ResourceEventHandlerRegistration
	removeCalls int
}

func (i *removableTestInformer) AddEventHandler(handler cache.ResourceEventHandler) (cache.ResourceEventHandlerRegistration, error) {
	if i.addErr != nil {
		return nil, i.addErr
	}
	i.handler = handler
	i.activeReg = &fakeRegistration{}
	return i.activeReg, nil
}

func (i *removableTestInformer) RemoveEventHandler(reg cache.ResourceEventHandlerRegistration) error {
	i.removeCalls++
	if i.removeErr != nil {
		return i.removeErr
	}
	if reg == i.activeReg {
		i.activeReg = nil
		i.handler = nil
	}
	return nil
}

// TestAssumeCacheClose creates an AssumeCache backed by an informer that
// supports RemoveEventHandler, calls Close twice, and verifies the handler is
// removed on the first call and the second call is an idempotent no-op.
func TestAssumeCacheClose(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	informer := &removableTestInformer{
		testInformer: testInformer{
			indexer: cache.NewIndexer(cache.MetaNamespaceKeyFunc, cache.Indexers{}),
			t:       t,
		},
	}

	ac, err := NewAssumeCache[*testObj](logger, informer, schema.GroupResource{Resource: "tests"})
	if err != nil {
		t.Fatalf("NewAssumeCache() error = %v", err)
	}
	if informer.activeReg == nil {
		t.Fatalf("expected active handler registration after NewAssumeCache")
	}

	if err := ac.Close(); err != nil {
		t.Fatalf("first Close() error = %v", err)
	}
	if informer.activeReg != nil {
		t.Errorf("expected handler registration to be removed after Close()")
	}

	// Second Close must be a safe no-op.
	if err := ac.Close(); err != nil {
		t.Fatalf("second Close() error = %v", err)
	}
	if informer.removeCalls != 1 {
		t.Errorf("RemoveEventHandler called %d times, want 1", informer.removeCalls)
	}
}

// TestAssumeCacheCloseNoOp verifies Close is a safe no-op when called on a nil
// AssumeCache receiver or on an AssumeCache whose Informer does not implement
// RemoveEventHandler.
func TestAssumeCacheCloseNoOp(t *testing.T) {
	var nilCache *AssumeCache[*testObj]
	if err := nilCache.Close(); err != nil {
		t.Errorf("nil Close() error = %v, want nil", err)
	}

	_, ac := newTestCache(t)
	if err := ac.Close(); err != nil {
		t.Errorf("Close() on minimal Informer error = %v, want nil", err)
	}
}

// TestNewAssumeCacheAddEventHandlerError verifies NewAssumeCache returns a nil
// cache and propagates the error when AddEventHandler fails.
func TestNewAssumeCacheAddEventHandlerError(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	wantErr := errors.New("add handler failed")
	informer := &removableTestInformer{
		testInformer: testInformer{
			indexer: cache.NewIndexer(cache.MetaNamespaceKeyFunc, cache.Indexers{}),
			t:       t,
		},
		addErr: wantErr,
	}

	ac, err := NewAssumeCache[*testObj](logger, informer, schema.GroupResource{Resource: "tests"})
	if !errors.Is(err, wantErr) {
		t.Fatalf("NewAssumeCache() error = %v, want %v", err, wantErr)
	}
	if ac != nil {
		t.Errorf("NewAssumeCache() returned non-nil cache on error")
	}
}

// TestAssumeCacheCloseError verifies Close propagates errors returned by the
// underlying informer's RemoveEventHandler.
func TestAssumeCacheCloseError(t *testing.T) {
	logger, _ := ktesting.NewTestContext(t)
	wantErr := errors.New("remove handler failed")
	informer := &removableTestInformer{
		testInformer: testInformer{
			indexer: cache.NewIndexer(cache.MetaNamespaceKeyFunc, cache.Indexers{}),
			t:       t,
		},
		removeErr: wantErr,
	}

	ac, err := NewAssumeCache[*testObj](logger, informer, schema.GroupResource{Resource: "tests"})
	if err != nil {
		t.Fatalf("NewAssumeCache() error = %v", err)
	}

	if err := ac.Close(); !errors.Is(err, wantErr) {
		t.Errorf("Close() error = %v, want %v", err, wantErr)
	}
}
