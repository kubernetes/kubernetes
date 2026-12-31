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

package cacher

import (
	"context"
	"crypto/rand"
	"errors"
	"fmt"
	"reflect"
	goruntime "runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"go.uber.org/goleak"

	apiequality "k8s.io/apimachinery/pkg/api/equality"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	"k8s.io/apimachinery/pkg/apis/meta/internalversion"
	"k8s.io/apimachinery/pkg/apis/meta/internalversion/validation"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/fields"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/sharding"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/apimachinery/pkg/watch"
	"k8s.io/apiserver/pkg/apis/example"
	examplev1 "k8s.io/apiserver/pkg/apis/example/v1"
	"k8s.io/apiserver/pkg/endpoints/request"
	"k8s.io/apiserver/pkg/features"
	"k8s.io/apiserver/pkg/storage"
	"k8s.io/apiserver/pkg/storage/cacher/delegator"
	"k8s.io/apiserver/pkg/storage/cacher/metrics"
	cachertesting "k8s.io/apiserver/pkg/storage/cacher/testing"
	etcd3testing "k8s.io/apiserver/pkg/storage/etcd3/testing"
	etcdfeature "k8s.io/apiserver/pkg/storage/feature"
	storagemetrics "k8s.io/apiserver/pkg/storage/metrics"
	storagetesting "k8s.io/apiserver/pkg/storage/testing"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	utilflowcontrol "k8s.io/apiserver/pkg/util/flowcontrol"
	clientfeatures "k8s.io/client-go/features"
	clientfeaturestesting "k8s.io/client-go/features/testing"
	"k8s.io/client-go/tools/cache"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	k8smetrics "k8s.io/component-base/metrics"
	"k8s.io/component-base/metrics/legacyregistry"
	"k8s.io/component-base/metrics/testutil"
	"k8s.io/utils/clock"
	testingclock "k8s.io/utils/clock/testing"
	"k8s.io/utils/ptr"
)

func newTestCacherWithoutSyncing(s storage.Interface, c clock.WithTicker) (*Cacher, storage.Versioner, error) {
	return newTestCacherWithoutSyncingAndIndexers(s, c, nil)
}

func newTestCacherConfig(s storage.Interface) Config {
	prefix := "/pods/"
	return Config{
		Storage:             s,
		Versioner:           storage.APIObjectVersioner{},
		GroupResource:       schema.GroupResource{Resource: "pods"},
		EventsHistoryWindow: DefaultEventFreshDuration,
		ResourcePrefix:      prefix,
		KeyFunc:             func(obj runtime.Object) (string, error) { return storage.NamespaceKeyFunc(prefix, obj) },
		GetAttrsFunc: func(obj runtime.Object) (labels.Set, fields.Set, error) {
			pod, ok := obj.(*example.Pod)
			if !ok {
				return storage.DefaultNamespaceScopedAttr(obj)
			}
			labelsSet, fieldsSet, err := storage.DefaultNamespaceScopedAttr(obj)
			if err != nil {
				return nil, nil, err
			}
			fieldsSet["spec.nodeName"] = pod.Spec.NodeName
			return labelsSet, fieldsSet, nil
		},
		NewFunc:     func() runtime.Object { return &example.Pod{} },
		NewListFunc: func() runtime.Object { return &example.PodList{} },
		Codec:       cachertesting.Codecs.LegacyCodec(examplev1.SchemeGroupVersion),
		Clock:       clock.RealClock{},
	}
}

func newTestCacherWithoutSyncingAndIndexers(s storage.Interface, c clock.WithTicker, indexers *cache.Indexers) (*Cacher, storage.Versioner, error) {
	config := newTestCacherConfig(s)
	config.Indexers = indexers
	config.Clock = c
	cacher, err := NewCacherFromConfig(config)

	return cacher, storage.APIObjectVersioner{}, err
}

func newTestCacher(s storage.Interface) (*Cacher, storage.Versioner, error) {
	return newTestCacherWithIndexers(s, nil)
}

func newTestCacherWithIndexers(s storage.Interface, indexers *cache.Indexers) (*Cacher, storage.Versioner, error) {
	cacher, versioner, err := newTestCacherWithoutSyncingAndIndexers(s, clock.RealClock{}, indexers)
	if err != nil {
		return nil, versioner, err
	}

	// The tests assume that Get/GetList/Watch calls shouldn't fail.
	// However, 429 error can now be returned if watchcache is under initialization.
	// To avoid rewriting all tests, we wait for watcache to initialize.
	if err := cacher.Wait(context.Background()); err != nil {
		return nil, storage.APIObjectVersioner{}, err
	}
	return cacher, versioner, nil
}

func podIndexers() *cache.Indexers {
	return &cache.Indexers{
		"f:spec.nodeName": func(obj interface{}) ([]string, error) {
			pod := obj.(*example.Pod)
			return []string{pod.Spec.NodeName}, nil
		},
		"f:metadata.namespace": func(obj interface{}) ([]string, error) {
			pod := obj.(*example.Pod)
			return []string{pod.ObjectMeta.Namespace}, nil
		},
	}
}

func TestNewCacherFromConfigRejectsInvalidWatchCacheMaxEvents(t *testing.T) {
	for _, maxEvents := range []int{-1, MinWatchCacheMaxEvents - 1} {
		t.Run(fmt.Sprintf("maxEvents=%d", maxEvents), func(t *testing.T) {
			config := Config{
				Versioner:           storage.APIObjectVersioner{},
				GroupResource:       schema.GroupResource{Resource: "pods"},
				EventsHistoryWindow: DefaultEventFreshDuration,
				WatchCacheMaxEvents: maxEvents,
				ResourcePrefix:      "/pods/",
				NewFunc:             func() runtime.Object { return &example.Pod{} },
				NewListFunc:         func() runtime.Object { return &example.PodList{} },
				Codec:               cachertesting.Codecs.LegacyCodec(examplev1.SchemeGroupVersion),
			}

			_, err := NewCacherFromConfig(config)
			if err == nil {
				t.Fatalf("expected an error for WatchCacheMaxEvents=%d, got nil", maxEvents)
			}
			if !strings.Contains(err.Error(), "WatchCacheMaxEvents") {
				t.Errorf("expected error about WatchCacheMaxEvents, got: %v", err)
			}
		})
	}
}

func TestShouldDelegateList(t *testing.T) {
	type opts struct {
		Recursive            bool
		ResourceVersion      string
		ResourceVersionMatch metav1.ResourceVersionMatch
		Limit                int64
		Continue             string
	}
	toInternalOpts := func(opt opts) *internalversion.ListOptions {
		return &internalversion.ListOptions{
			ResourceVersion:      opt.ResourceVersion,
			ResourceVersionMatch: opt.ResourceVersionMatch,
			Limit:                opt.Limit,
			Continue:             opt.Continue,
		}
	}

	toStorageOpts := func(opt opts) storage.ListOptions {
		return storage.ListOptions{
			Recursive:            opt.Recursive,
			ResourceVersion:      opt.ResourceVersion,
			ResourceVersionMatch: opt.ResourceVersionMatch,
			Predicate: storage.SelectionPredicate{
				Continue: opt.Continue,
				Limit:    opt.Limit,
			},
		}
	}
	oldRV := "80"
	cacheRV := "100"
	etcdRV := "120"

	keyPrefix := "/pods/"
	continueOnOldRV, err := storage.EncodeContinue(keyPrefix+"foo", keyPrefix, int64(mustAtoi(oldRV)))
	if err != nil {
		t.Fatalf("Unexpected error: %v", err)
	}
	continueOnCacheRV, err := storage.EncodeContinue(keyPrefix+"foo", keyPrefix, int64(mustAtoi(cacheRV)))
	if err != nil {
		t.Fatalf("Unexpected error: %v", err)
	}
	// Continue from different apiserver that is forward in RVs
	continueOnEtcdRV, err := storage.EncodeContinue(keyPrefix+"foo", keyPrefix, int64(mustAtoi(etcdRV)))
	if err != nil {
		t.Fatalf("Unexpected error: %v", err)
	}

	continueOnNegativeRV, err := storage.EncodeContinue(keyPrefix+"foo", keyPrefix, -1)
	if err != nil {
		t.Fatalf("Unexpected error: %v", err)
	}
	testCases := map[opts]bool{}
	testCases[opts{}] = true
	testCases[opts{Limit: 100}] = true
	testCases[opts{ResourceVersion: "0"}] = false
	testCases[opts{ResourceVersion: "0", Limit: 100}] = false
	testCases[opts{ResourceVersion: "0", ResourceVersionMatch: metav1.ResourceVersionMatchNotOlderThan}] = false
	testCases[opts{ResourceVersion: "0", ResourceVersionMatch: metav1.ResourceVersionMatchNotOlderThan, Limit: 100}] = false
	// Continue
	for _, continueToken := range []string{continueOnOldRV, continueOnCacheRV, continueOnEtcdRV, continueOnNegativeRV} {
		testCases[opts{Continue: continueToken}] = true
		testCases[opts{Limit: 100, Continue: continueToken}] = true
		testCases[opts{ResourceVersion: "0", Continue: continueToken}] = true
		testCases[opts{ResourceVersion: "0", Limit: 100, Continue: continueToken}] = true
	}
	// With RV
	for _, rv := range []string{oldRV, cacheRV, etcdRV} {
		testCases[opts{ResourceVersion: rv}] = false
		testCases[opts{ResourceVersion: rv, Limit: 100}] = true
		testCases[opts{ResourceVersion: rv, ResourceVersionMatch: metav1.ResourceVersionMatchExact}] = true
		testCases[opts{ResourceVersion: rv, ResourceVersionMatch: metav1.ResourceVersionMatchExact, Limit: 100}] = true
		testCases[opts{ResourceVersion: rv, ResourceVersionMatch: metav1.ResourceVersionMatchNotOlderThan}] = false
		testCases[opts{ResourceVersion: rv, ResourceVersionMatch: metav1.ResourceVersionMatchNotOlderThan, Limit: 100}] = false
	}

	// Bypass for most requests doesn't depend on Recursive
	for opts, expectBypass := range testCases {
		opts.Recursive = true
		testCases[opts] = expectBypass
	}
	// Continue is ignored on non recursive LIST
	for _, rv := range []string{oldRV, etcdRV} {
		for _, continueToken := range []string{continueOnOldRV, continueOnCacheRV, continueOnEtcdRV, continueOnNegativeRV} {
			testCases[opts{ResourceVersion: rv, Continue: continueToken}] = true
			testCases[opts{ResourceVersion: rv, Continue: continueToken, Limit: 100}] = true
		}
	}

	for _, rv := range []string{"", "0", oldRV, etcdRV} {
		for _, match := range []metav1.ResourceVersionMatch{"", metav1.ResourceVersionMatchExact, metav1.ResourceVersionMatchNotOlderThan} {
			for _, continueKey := range []string{"", continueOnOldRV, continueOnCacheRV, continueOnEtcdRV, continueOnNegativeRV} {
				for _, limit := range []int64{0, 100} {
					for _, recursive := range []bool{true, false} {
						opt := opts{
							Recursive:            recursive,
							ResourceVersion:      rv,
							ResourceVersionMatch: match,
							Limit:                limit,
							Continue:             continueKey,
						}
						if errs := validation.ValidateListOptions(toInternalOpts(opt), false); len(errs) != 0 {
							continue
						}
						if _, _, err = storage.ValidateListOptions(keyPrefix, storage.APIObjectVersioner{}, toStorageOpts(opt)); err != nil {
							continue
						}
						_, found := testCases[opt]
						if !found {
							t.Errorf("Test case not covered, but passes validation: %+v", opt)
						}
					}

				}
			}
		}
	}

	for opt := range testCases {
		if errs := validation.ValidateListOptions(toInternalOpts(opt), false); len(errs) != 0 {
			t.Errorf("Invalid LIST request that should not be tested %+v", opt)
			continue
		}
		if _, _, err = storage.ValidateListOptions(keyPrefix, storage.APIObjectVersioner{}, toStorageOpts(opt)); err != nil {
			t.Errorf("Invalid LIST request that should not be tested %+v", opt)
			continue
		}
	}

	runTestCases := func(t *testing.T, snapshotAvailable bool, testcases map[opts]bool, overrides ...map[opts]bool) {
		for opt, expectBypass := range testCases {
			for _, override := range overrides {
				if bypass, ok := override[opt]; ok {
					expectBypass = bypass
				}
			}
			backingStorage := &cachertesting.MockStorage{}
			backingStorage.GetListFn = func(_ context.Context, _ string, _ storage.ListOptions, listObj runtime.Object) error {
				podList := listObj.(*example.PodList)
				podList.ListMeta = metav1.ListMeta{ResourceVersion: cacheRV}
				return nil
			}
			cacher, _, err := newTestCacher(backingStorage)
			if err != nil {
				t.Fatalf("Couldn't create cacher: %v", err)
			}
			defer cacher.Stop()
			oldPod := &example.Pod{
				ObjectMeta: metav1.ObjectMeta{
					Namespace:       "ns",
					Name:            "pod1",
					ResourceVersion: oldRV,
				},
			}
			latestPod := &example.Pod{
				ObjectMeta: metav1.ObjectMeta{
					Namespace:       "ns",
					Name:            "pod1",
					ResourceVersion: cacheRV,
				},
			}
			if snapshotAvailable {
				if err := cacher.watchCache.Add(oldPod); err != nil {
					t.Fatal(err)
				}
				if err := cacher.watchCache.Update(latestPod); err != nil {
					t.Fatal(err)
				}
			} else {
				if err := cacher.watchCache.Add(latestPod); err != nil {
					t.Fatal(err)
				}
			}
			result, err := delegator.ShouldDelegateList(toStorageOpts(opt), cacher)
			if err != nil {
				t.Fatal(err)
			}
			if result.ShouldDelegate != expectBypass {
				t.Errorf("Unexpected bypass result for List request with options %+v, bypass expected: %v, got: %v", opt, expectBypass, result.ShouldDelegate)
			}
		}
	}

	// Exacts and continue on current cache RV.
	listFromSnapshotEnabledOverrides := map[opts]bool{}
	listFromSnapshotEnabledOverrides[opts{Recursive: true, ResourceVersion: cacheRV, Limit: 100}] = false
	listFromSnapshotEnabledOverrides[opts{Recursive: true, ResourceVersion: cacheRV, ResourceVersionMatch: metav1.ResourceVersionMatchExact}] = false
	listFromSnapshotEnabledOverrides[opts{Recursive: true, ResourceVersion: cacheRV, Limit: 100, ResourceVersionMatch: metav1.ResourceVersionMatchExact}] = false
	listFromSnapshotEnabledOverrides[opts{Recursive: true, ResourceVersion: "0", Limit: 100, Continue: continueOnCacheRV}] = false
	listFromSnapshotEnabledOverrides[opts{Recursive: true, ResourceVersion: "0", Continue: continueOnCacheRV}] = false
	listFromSnapshotEnabledOverrides[opts{Recursive: true, Limit: 100, Continue: continueOnCacheRV}] = false
	listFromSnapshotEnabledOverrides[opts{Recursive: true, Continue: continueOnCacheRV}] = false

	// Exacts and continue RV with a snapshot.
	snapshotAvailableOverrides := map[opts]bool{}
	snapshotAvailableOverrides[opts{Recursive: true, Continue: continueOnOldRV}] = false
	snapshotAvailableOverrides[opts{Recursive: true, Limit: 100, Continue: continueOnOldRV}] = false
	snapshotAvailableOverrides[opts{Recursive: true, ResourceVersion: "0", Continue: continueOnOldRV}] = false
	snapshotAvailableOverrides[opts{Recursive: true, ResourceVersion: "0", Limit: 100, Continue: continueOnOldRV}] = false
	snapshotAvailableOverrides[opts{Recursive: true, ResourceVersion: oldRV, Limit: 100}] = false
	snapshotAvailableOverrides[opts{Recursive: true, ResourceVersion: oldRV, ResourceVersionMatch: metav1.ResourceVersionMatchExact}] = false
	snapshotAvailableOverrides[opts{Recursive: true, ResourceVersion: oldRV, ResourceVersionMatch: metav1.ResourceVersionMatchExact, Limit: 100}] = false

	// TODO(p0lyn0mial): the following tests assume that etcdfeature.DefaultFeatureSupportChecker.Supports(storage.RequestWatchProgress)
	// evaluates to true. Otherwise the cache will be bypassed and the test will fail.
	//
	// If you were to run only TestGetListCacheBypass you would see that the test fail.
	// However in CI all test are run and there must be a test(s) that properly
	// initialize the storage layer so that the mentioned method evaluates to true
	cachertesting.ForceRequestWatchProgressSupport(t)

	consistentListFromCacheOverrides := map[opts]bool{}
	for _, recursive := range []bool{true, false} {
		consistentListFromCacheOverrides[opts{Recursive: recursive}] = false
		consistentListFromCacheOverrides[opts{Limit: 100, Recursive: recursive}] = false
	}

	t.Run("ListFromCacheSnapshot=false", func(t *testing.T) {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ListFromCacheSnapshot, false)
		runTestCases(t, false, testCases, consistentListFromCacheOverrides)
	})
	t.Run("ListFromCacheSnapshot=true", func(t *testing.T) {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ListFromCacheSnapshot, true)

		consistentReadWithSnapshotOverrides := map[opts]bool{}
		// Continues with negative RV are same as consistent read.
		consistentReadWithSnapshotOverrides[opts{Recursive: true, Limit: 0, Continue: continueOnNegativeRV}] = false
		consistentReadWithSnapshotOverrides[opts{Recursive: true, Limit: 100, Continue: continueOnNegativeRV}] = false
		consistentReadWithSnapshotOverrides[opts{Recursive: true, ResourceVersion: "0", Limit: 0, Continue: continueOnNegativeRV}] = false
		consistentReadWithSnapshotOverrides[opts{Recursive: true, ResourceVersion: "0", Limit: 100, Continue: continueOnNegativeRV}] = false
		// Exact on RV not yet observed by cache
		consistentReadWithSnapshotOverrides[opts{Recursive: true, ResourceVersion: etcdRV, Limit: 100}] = false
		consistentReadWithSnapshotOverrides[opts{Recursive: true, ResourceVersion: etcdRV, ResourceVersionMatch: metav1.ResourceVersionMatchExact}] = false
		consistentReadWithSnapshotOverrides[opts{Recursive: true, ResourceVersion: etcdRV, ResourceVersionMatch: metav1.ResourceVersionMatchExact, Limit: 100}] = false
		consistentReadWithSnapshotOverrides[opts{Recursive: true, Continue: continueOnEtcdRV}] = false
		consistentReadWithSnapshotOverrides[opts{Recursive: true, ResourceVersion: "0", Continue: continueOnEtcdRV}] = false
		consistentReadWithSnapshotOverrides[opts{Recursive: true, Continue: continueOnEtcdRV, Limit: 100}] = false
		consistentReadWithSnapshotOverrides[opts{Recursive: true, ResourceVersion: "0", Continue: continueOnEtcdRV, Limit: 100}] = false
		t.Run("SnapshotAvailable=false", func(t *testing.T) {
			runTestCases(t, false, testCases, listFromSnapshotEnabledOverrides, consistentListFromCacheOverrides, consistentReadWithSnapshotOverrides)
		})
		t.Run("SnapshotAvailable=true", func(t *testing.T) {
			runTestCases(t, true, testCases, listFromSnapshotEnabledOverrides, consistentListFromCacheOverrides, consistentReadWithSnapshotOverrides, snapshotAvailableOverrides)
		})
	})
}

func mustAtoi(s string) int {
	value, err := strconv.Atoi(s)
	if err != nil {
		panic(err)
	}
	return value
}

func TestConsistentReadFallback(t *testing.T) {
	tcs := []struct {
		name                string
		getOnly             bool
		notFound            bool
		withoutRequestInfo  bool
		skipStorageFallback bool
		watchCacheRV        string
		storageRV           string
		fallbackError       bool

		expectError             bool
		expectNotFound          bool
		expectTooManyRequests   bool
		expectRV                string
		expectBlock             bool
		expectRequestsToStorage int
		expectMetric            string
	}{
		{
			name:                    "Success",
			watchCacheRV:            "42",
			storageRV:               "42",
			expectRV:                "42",
			expectRequestsToStorage: 1,
			expectMetric: `
# HELP apiserver_watch_cache_consistent_read_total [ALPHA] Counter for consistent reads from cache.
# TYPE apiserver_watch_cache_consistent_read_total counter
apiserver_watch_cache_consistent_read_total{fallback="false", group="", resource="pods", success="true", verb="%s"} 1
`,
		},
		{
			name:                    "Success without RequestInfo",
			withoutRequestInfo:      true,
			watchCacheRV:            "42",
			storageRV:               "42",
			expectRV:                "42",
			expectRequestsToStorage: 1,
			expectMetric: `
# HELP apiserver_watch_cache_consistent_read_total [ALPHA] Counter for consistent reads from cache.
# TYPE apiserver_watch_cache_consistent_read_total counter
apiserver_watch_cache_consistent_read_total{fallback="false", group="", resource="pods", success="true", verb="%s"} 1
`,
		},
		{
			name:                    "Success NotFound",
			getOnly:                 true,
			notFound:                true,
			watchCacheRV:            "42",
			storageRV:               "42",
			expectError:             true,
			expectNotFound:          true,
			expectRequestsToStorage: 1,
			expectMetric: `
# HELP apiserver_watch_cache_consistent_read_total [ALPHA] Counter for consistent reads from cache.
# TYPE apiserver_watch_cache_consistent_read_total counter
apiserver_watch_cache_consistent_read_total{fallback="false", group="", resource="pods", success="true", verb="%s"} 1
`,
		},
		{
			name:                    "Fallback",
			watchCacheRV:            "2",
			storageRV:               "42",
			expectRV:                "42",
			expectBlock:             true,
			expectRequestsToStorage: 2,
			expectMetric: `
# HELP apiserver_watch_cache_consistent_read_total [ALPHA] Counter for consistent reads from cache.
# TYPE apiserver_watch_cache_consistent_read_total counter
apiserver_watch_cache_consistent_read_total{fallback="true", group="", resource="pods", success="true", verb="%s"} 1
`,
		},
		{
			name:                    "Fallback NotFound",
			getOnly:                 true,
			notFound:                true,
			watchCacheRV:            "2",
			storageRV:               "42",
			expectError:             true,
			expectNotFound:          true,
			expectBlock:             true,
			expectRequestsToStorage: 2,
			expectMetric: `
# HELP apiserver_watch_cache_consistent_read_total [ALPHA] Counter for consistent reads from cache.
# TYPE apiserver_watch_cache_consistent_read_total counter
apiserver_watch_cache_consistent_read_total{fallback="true", group="", resource="pods", success="true", verb="%s"} 1
`,
		},
		{
			name:                    "Fallback Failure",
			watchCacheRV:            "2",
			storageRV:               "42",
			fallbackError:           true,
			expectError:             true,
			expectBlock:             true,
			expectRequestsToStorage: 2,
			expectMetric: `
# HELP apiserver_watch_cache_consistent_read_total [ALPHA] Counter for consistent reads from cache.
# TYPE apiserver_watch_cache_consistent_read_total counter
apiserver_watch_cache_consistent_read_total{fallback="true", group="", resource="pods", success="false", verb="%s"} 1
`,
		},
		{
			name:                    "Skip Storage Fallback",
			skipStorageFallback:     true,
			watchCacheRV:            "2",
			storageRV:               "42",
			expectError:             true,
			expectTooManyRequests:   true,
			expectBlock:             true,
			expectRequestsToStorage: 1,
			expectMetric: `
# HELP apiserver_watch_cache_consistent_read_total [ALPHA] Counter for consistent reads from cache.
# TYPE apiserver_watch_cache_consistent_read_total counter
apiserver_watch_cache_consistent_read_total{fallback="skipped", group="", resource="pods", success="false", verb="%s"} 1
`,
		},
	}

	for _, tc := range tcs {
		t.Run(tc.name, func(t *testing.T) {
			if !tc.getOnly {
				t.Run("GetList", func(t *testing.T) {
					delegator, fakeClock, requestToStorageCount, registry := setupConsistentReadFallback(t, tc.watchCacheRV, tc.storageRV, tc.fallbackError, tc.skipStorageFallback)
					testConsistentListFallback(t, delegator, fakeClock, requestToStorageCount, registry, tc.withoutRequestInfo, tc.expectRV, tc.expectBlock, tc.expectError, tc.expectTooManyRequests, tc.expectRequestsToStorage, tc.expectMetric)
				})
			}
			t.Run("Get", func(t *testing.T) {
				delegator, fakeClock, requestToStorageCount, registry := setupConsistentReadFallback(t, tc.watchCacheRV, tc.storageRV, tc.fallbackError, tc.skipStorageFallback)
				testConsistentGetFallback(t, delegator, fakeClock, requestToStorageCount, registry, tc.notFound, tc.withoutRequestInfo, tc.expectRV, tc.expectBlock, tc.expectError, tc.expectNotFound, tc.expectTooManyRequests, tc.expectRequestsToStorage, tc.expectMetric)
			})
		})
	}
}

func setupConsistentReadFallback(t *testing.T, watchCacheRV, storageRV string, fallbackError, skipStorageFallback bool) (*CacheDelegator, *testingclock.FakeClock, *int, k8smetrics.KubeRegistry) {
	t.Helper()
	cachertesting.ForceRequestWatchProgressSupport(t)
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ConsistentGetFromCache, true)
	if skipStorageFallback {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ConsistentListFromCacheSkipTimeoutFallback, true)
	}

	registry := k8smetrics.NewKubeRegistry()
	metrics.ConsistentReadTotal.Reset()
	t.Cleanup(metrics.ConsistentReadTotal.Reset)
	if err := registry.Register(metrics.ConsistentReadTotal); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	backingStorage := &cachertesting.MockStorage{}
	backingStorage.GetListFn = func(_ context.Context, key string, opts storage.ListOptions, listObj runtime.Object) error {
		podList := listObj.(*example.PodList)
		podList.ResourceVersion = watchCacheRV
		podList.Items = []example.Pod{{
			ObjectMeta: metav1.ObjectMeta{
				Name:            "pod1",
				Namespace:       "ns",
				ResourceVersion: watchCacheRV,
			},
		}}
		return nil
	}
	fakeClock := testingclock.NewFakeClock(time.Now())
	cacher, _, err := newTestCacherWithoutSyncing(backingStorage, fakeClock)
	if err != nil {
		t.Fatalf("Couldn't create cacher: %v", err)
	}
	t.Cleanup(cacher.Stop)
	delegator := NewCacheDelegator(cacher, backingStorage)
	t.Cleanup(delegator.Stop)
	if err := cacher.ready.wait(context.Background()); err != nil {
		t.Fatalf("unexpected error waiting for the cache to be ready")
	}

	if fmt.Sprintf("%d", cacher.watchCache.resourceVersion) != watchCacheRV {
		t.Fatalf("Expected watch cache RV to equal watchCacheRV, got: %d, want: %s", cacher.watchCache.resourceVersion, watchCacheRV)
	}
	requestToStorageCount := 0
	backingStorage.GetListFn = func(_ context.Context, key string, opts storage.ListOptions, listObj runtime.Object) error {
		requestToStorageCount += 1
		podList := listObj.(*example.PodList)
		if key == cacher.resourcePrefix {
			podList.ResourceVersion = storageRV
			return nil
		}
		if fallbackError {
			return errDummy
		}
		podList.ResourceVersion = storageRV
		return nil
	}
	backingStorage.GetFn = func(_ context.Context, key string, opts storage.GetOptions, objPtr runtime.Object) error {
		requestToStorageCount += 1
		if fallbackError {
			return errDummy
		}
		if key != "/pods/ns/pod1" {
			return storage.NewKeyNotFoundError(key, int64(mustAtoi(storageRV)))
		}
		pod := objPtr.(*example.Pod)
		*pod = example.Pod{
			ObjectMeta: metav1.ObjectMeta{
				Name:            "pod1",
				Namespace:       "ns",
				ResourceVersion: storageRV,
			},
		}
		return nil
	}
	backingStorage.GetRVFn = func(_ context.Context) (uint64, error) {
		requestToStorageCount += 1
		rv, err := strconv.Atoi(storageRV)
		if err != nil {
			t.Fatalf("failed to parse RV: %s", err)
		}
		return uint64(rv), nil
	}
	return delegator, fakeClock, &requestToStorageCount, registry
}

func testConsistentListFallback(t *testing.T, delegator *CacheDelegator, fakeClock *testingclock.FakeClock, requestToStorageCount *int, registry k8smetrics.KubeRegistry, withoutRequestInfo bool, expectRV string, expectBlock, expectError, expectTooManyRequests bool, expectRequestsToStorage int, expectMetric string) {
	t.Helper()
	ctx := context.TODO()
	expectVerb := ""
	if !withoutRequestInfo {
		ctx = request.WithRequestInfo(ctx, &request.RequestInfo{Verb: "list"})
		expectVerb = "LIST"
	}
	testConsistentReadFallback(t, fakeClock, requestToStorageCount, registry, func() (string, error) {
		result := &example.PodList{}
		err := delegator.GetList(ctx, "/pods/ns", storage.ListOptions{ResourceVersion: "", Recursive: true}, result)
		return result.ResourceVersion, err
	}, expectRV, expectBlock, expectError, false, expectTooManyRequests, expectRequestsToStorage, fmt.Sprintf(expectMetric, expectVerb))
}

func testConsistentGetFallback(t *testing.T, delegator *CacheDelegator, fakeClock *testingclock.FakeClock, requestToStorageCount *int, registry k8smetrics.KubeRegistry, notFound, withoutRequestInfo bool, expectRV string, expectBlock, expectError, expectNotFound, expectTooManyRequests bool, expectRequestsToStorage int, expectMetric string) {
	t.Helper()
	key := "/pods/ns/pod1"
	if notFound {
		key = "/pods/ns/missing"
	}
	ctx := context.TODO()
	expectVerb := ""
	if !withoutRequestInfo {
		ctx = request.WithRequestInfo(ctx, &request.RequestInfo{Verb: "get"})
		expectVerb = "GET"
	}
	testConsistentReadFallback(t, fakeClock, requestToStorageCount, registry, func() (string, error) {
		result := &example.Pod{}
		err := delegator.Get(ctx, key, storage.GetOptions{ResourceVersion: ""}, result)
		return result.ResourceVersion, err
	}, expectRV, expectBlock, expectError, expectNotFound, expectTooManyRequests, expectRequestsToStorage, fmt.Sprintf(expectMetric, expectVerb))
}

func testConsistentReadFallback(t *testing.T, fakeClock *testingclock.FakeClock, requestToStorageCount *int, registry k8smetrics.KubeRegistry, readFn func() (string, error), expectRV string, expectBlock, expectError, expectNotFound, expectTooManyRequests bool, expectRequestsToStorage int, expectMetric string) {
	t.Helper()
	ctx, clockStepCancelFn := context.WithTimeout(context.TODO(), time.Minute)
	defer clockStepCancelFn()
	if expectBlock {
		go func(ctx context.Context) {
			for {
				select {
				case <-ctx.Done():
					return
				default:
					if fakeClock.HasWaiters() {
						fakeClock.Step(blockTimeout)
					}
					time.Sleep(time.Millisecond)
				}
			}
		}(ctx)
	}

	start := fakeClock.Now()
	gotRV, err := readFn()
	clockStepCancelFn()
	duration := fakeClock.Since(start)
	if (err != nil) != expectError {
		t.Fatalf("Unexpected error err: %v", err)
	}
	if expectNotFound && !storage.IsNotFound(err) {
		t.Fatalf("Unexpected error, got: %v, want NotFound", err)
	}
	if expectTooManyRequests && !apierrors.IsTooManyRequests(err) {
		t.Fatalf("Unexpected error, got: %v, want TooManyRequests", err)
	}
	if gotRV != expectRV {
		t.Fatalf("Unexpected response RV, got: %q, want: %q", gotRV, expectRV)
	}
	if *requestToStorageCount != expectRequestsToStorage {
		t.Fatalf("Unexpected number of requests to storage, got: %d, want: %d", *requestToStorageCount, expectRequestsToStorage)
	}
	blocked := duration >= blockTimeout
	if blocked != expectBlock {
		t.Fatalf("Unexpected block, got: %v, want: %v", blocked, expectBlock)
	}

	if err := testutil.GatherAndCompare(registry, strings.NewReader(expectMetric), "apiserver_watch_cache_consistent_read_total"); err != nil {
		t.Errorf("unexpected error: %v", err)
	}
}

func TestConsistentReadTxnMetrics(t *testing.T) {
	noopUpdate := storage.SimpleUpdate(func(in runtime.Object) (runtime.Object, error) {
		return in, nil
	})

	tcs := []struct {
		name                string
		verb                string
		skipStorageFallback bool
		expectBlock         bool
		run                 func(t *testing.T, ctx context.Context, delegator *CacheDelegator, cacher *Cacher, backingStorage *cachertesting.MockStorage) error
		expectError         bool
		expectNotFound      bool
		expectTooMany       bool
		expectMetric        string
	}{
		{
			name: "Delete fast path skips metric",
			verb: "delete",
			run: func(t *testing.T, ctx context.Context, delegator *CacheDelegator, _ *Cacher, backingStorage *cachertesting.MockStorage) error {
				backingStorage.DeleteOnceFn = func(_ context.Context, _ string, _ *storage.ObjState, _ runtime.Object) error {
					return nil
				}
				return delegator.Delete(ctx, "/pods/ns/pod1", &example.Pod{}, nil, storage.ValidateAllObjectFunc, nil, storage.DeleteOptions{})
			},
			expectMetric: "",
		},
		{
			name: "GuaranteedUpdate fast path skips metric",
			verb: "update",
			run: func(t *testing.T, ctx context.Context, delegator *CacheDelegator, _ *Cacher, backingStorage *cachertesting.MockStorage) error {
				backingStorage.UpdateOnceFn = func(_ context.Context, _ string, origState *storage.ObjState, _ runtime.Object, _ uint64, _ runtime.Object, _ bool) (*storage.ObjState, error) {
					return origState, nil
				}
				return delegator.GuaranteedUpdate(ctx, "/pods/ns/pod1", &example.Pod{}, false, nil, noopUpdate, nil)
			},
			expectMetric: "",
		},
		{
			name: "Delete cache miss NotFound",
			verb: "delete",
			run: func(t *testing.T, ctx context.Context, delegator *CacheDelegator, _ *Cacher, _ *cachertesting.MockStorage) error {
				return delegator.Delete(ctx, "/pods/ns/missing", &example.Pod{}, nil, storage.ValidateAllObjectFunc, nil, storage.DeleteOptions{})
			},
			expectError:    true,
			expectNotFound: true,
			expectMetric: `
# HELP apiserver_watch_cache_consistent_read_total [ALPHA] Counter for consistent reads from cache.
# TYPE apiserver_watch_cache_consistent_read_total counter
apiserver_watch_cache_consistent_read_total{fallback="false", group="", resource="pods", success="true", verb="DELETE"} 1
`,
		},
		{
			name: "GuaranteedUpdate cache miss ignoreNotFound",
			verb: "update",
			run: func(t *testing.T, ctx context.Context, delegator *CacheDelegator, _ *Cacher, backingStorage *cachertesting.MockStorage) error {
				backingStorage.UpdateOnceFn = func(_ context.Context, _ string, origState *storage.ObjState, _ runtime.Object, _ uint64, _ runtime.Object, _ bool) (*storage.ObjState, error) {
					return origState, nil
				}
				return delegator.GuaranteedUpdate(ctx, "/pods/ns/missing", &example.Pod{}, true, nil, noopUpdate, nil)
			},
			expectMetric: `
# HELP apiserver_watch_cache_consistent_read_total [ALPHA] Counter for consistent reads from cache.
# TYPE apiserver_watch_cache_consistent_read_total counter
apiserver_watch_cache_consistent_read_total{fallback="false", group="", resource="pods", success="true", verb="UPDATE"} 1
`,
		},
		{
			name: "GuaranteedUpdate cache miss without RequestInfo",
			verb: "",
			run: func(t *testing.T, ctx context.Context, delegator *CacheDelegator, _ *Cacher, backingStorage *cachertesting.MockStorage) error {
				backingStorage.UpdateOnceFn = func(_ context.Context, _ string, origState *storage.ObjState, _ runtime.Object, _ uint64, _ runtime.Object, _ bool) (*storage.ObjState, error) {
					return origState, nil
				}
				return delegator.GuaranteedUpdate(ctx, "/pods/ns/missing", &example.Pod{}, true, nil, noopUpdate, nil)
			},
			expectMetric: `
# HELP apiserver_watch_cache_consistent_read_total [ALPHA] Counter for consistent reads from cache.
# TYPE apiserver_watch_cache_consistent_read_total counter
apiserver_watch_cache_consistent_read_total{fallback="false", group="", resource="pods", success="true", verb=""} 1
`,
		},
		{
			name: "Delete refreshOnError",
			verb: "delete",
			run: func(t *testing.T, ctx context.Context, delegator *CacheDelegator, cacher *Cacher, backingStorage *cachertesting.MockStorage) error {
				backingStorage.GetRVFn = func(_ context.Context) (uint64, error) { return 42, nil }
				backingStorage.DeleteOnceFn = func(_ context.Context, _ string, _ *storage.ObjState, _ runtime.Object) error {
					return nil
				}
				validate := func(_ context.Context, obj runtime.Object) error {
					if obj.(*example.Pod).ResourceVersion == "10" {
						require.NoError(t, cacher.watchCache.Update(&example.Pod{
							ObjectMeta: metav1.ObjectMeta{Name: "pod1", Namespace: "ns", ResourceVersion: "42"},
						}))
						return errDummy
					}
					return nil
				}
				return delegator.Delete(ctx, "/pods/ns/pod1", &example.Pod{}, nil, validate, nil, storage.DeleteOptions{})
			},
			expectMetric: `
# HELP apiserver_watch_cache_consistent_read_total [ALPHA] Counter for consistent reads from cache.
# TYPE apiserver_watch_cache_consistent_read_total counter
apiserver_watch_cache_consistent_read_total{fallback="false", group="", resource="pods", success="true", verb="DELETE"} 1
`,
		},
		{
			name: "GuaranteedUpdate refreshOnError",
			verb: "patch",
			run: func(t *testing.T, ctx context.Context, delegator *CacheDelegator, cacher *Cacher, backingStorage *cachertesting.MockStorage) error {
				backingStorage.GetRVFn = func(_ context.Context) (uint64, error) { return 42, nil }
				backingStorage.UpdateOnceFn = func(_ context.Context, _ string, origState *storage.ObjState, _ runtime.Object, _ uint64, _ runtime.Object, _ bool) (*storage.ObjState, error) {
					return origState, nil
				}
				tryUpdate := storage.SimpleUpdate(func(in runtime.Object) (runtime.Object, error) {
					if in.(*example.Pod).ResourceVersion == "10" {
						require.NoError(t, cacher.watchCache.Update(&example.Pod{
							ObjectMeta: metav1.ObjectMeta{Name: "pod1", Namespace: "ns", ResourceVersion: "42"},
						}))
						return nil, errDummy
					}
					return in, nil
				})
				return delegator.GuaranteedUpdate(ctx, "/pods/ns/pod1", &example.Pod{}, false, nil, tryUpdate, nil)
			},
			expectMetric: `
# HELP apiserver_watch_cache_consistent_read_total [ALPHA] Counter for consistent reads from cache.
# TYPE apiserver_watch_cache_consistent_read_total counter
apiserver_watch_cache_consistent_read_total{fallback="false", group="", resource="pods", success="true", verb="PATCH"} 1
`,
		},
		{
			name: "Delete conflict",
			verb: "delete",
			run: func(t *testing.T, ctx context.Context, delegator *CacheDelegator, cacher *Cacher, backingStorage *cachertesting.MockStorage) error {
				calls := 0
				backingStorage.DeleteOnceFn = func(_ context.Context, key string, _ *storage.ObjState, _ runtime.Object) error {
					calls++
					if calls == 1 {
						require.NoError(t, cacher.watchCache.Update(&example.Pod{
							ObjectMeta: metav1.ObjectMeta{Name: "pod1", Namespace: "ns", ResourceVersion: "42"},
						}))
						return storage.NewResourceVersionConflictsError(key, 42)
					}
					return nil
				}
				return delegator.Delete(ctx, "/pods/ns/pod1", &example.Pod{}, nil, storage.ValidateAllObjectFunc, nil, storage.DeleteOptions{})
			},
			expectMetric: `
# HELP apiserver_watch_cache_consistent_read_total [ALPHA] Counter for consistent reads from cache.
# TYPE apiserver_watch_cache_consistent_read_total counter
apiserver_watch_cache_consistent_read_total{fallback="false", group="", resource="pods", success="true", verb="DELETE"} 1
`,
		},
		{
			name: "GuaranteedUpdate multiple conflicts increments per consistent read",
			verb: "update",
			run: func(t *testing.T, ctx context.Context, delegator *CacheDelegator, cacher *Cacher, backingStorage *cachertesting.MockStorage) error {
				calls := 0
				backingStorage.UpdateOnceFn = func(_ context.Context, key string, origState *storage.ObjState, _ runtime.Object, _ uint64, _ runtime.Object, _ bool) (*storage.ObjState, error) {
					calls++
					switch calls {
					case 1:
						require.NoError(t, cacher.watchCache.Update(&example.Pod{
							ObjectMeta: metav1.ObjectMeta{Name: "pod1", Namespace: "ns", ResourceVersion: "41"},
						}))
						return nil, storage.NewResourceVersionConflictsError(key, 41)
					case 2:
						require.NoError(t, cacher.watchCache.Update(&example.Pod{
							ObjectMeta: metav1.ObjectMeta{Name: "pod1", Namespace: "ns", ResourceVersion: "42"},
						}))
						return nil, storage.NewResourceVersionConflictsError(key, 42)
					default:
						return origState, nil
					}
				}
				return delegator.GuaranteedUpdate(ctx, "/pods/ns/pod1", &example.Pod{}, false, nil, noopUpdate, nil)
			},
			expectMetric: `
# HELP apiserver_watch_cache_consistent_read_total [ALPHA] Counter for consistent reads from cache.
# TYPE apiserver_watch_cache_consistent_read_total counter
apiserver_watch_cache_consistent_read_total{fallback="false", group="", resource="pods", success="true", verb="UPDATE"} 2
`,
		},
		{
			name:        "Delete timeout fallback",
			verb:        "delete",
			expectBlock: true,
			run: func(t *testing.T, ctx context.Context, delegator *CacheDelegator, _ *Cacher, backingStorage *cachertesting.MockStorage) error {
				backingStorage.DeleteOnceFn = func(_ context.Context, key string, _ *storage.ObjState, _ runtime.Object) error {
					return storage.NewResourceVersionConflictsError(key, 42)
				}
				backingStorage.DeleteFn = func(_ context.Context, _ string, _ runtime.Object, _ *storage.Preconditions, _ storage.ValidateObjectFunc, _ runtime.Object, _ storage.DeleteOptions) error {
					return nil
				}
				return delegator.Delete(ctx, "/pods/ns/pod1", &example.Pod{}, nil, storage.ValidateAllObjectFunc, nil, storage.DeleteOptions{})
			},
			expectMetric: `
# HELP apiserver_watch_cache_consistent_read_total [ALPHA] Counter for consistent reads from cache.
# TYPE apiserver_watch_cache_consistent_read_total counter
apiserver_watch_cache_consistent_read_total{fallback="true", group="", resource="pods", success="true", verb="DELETE"} 1
`,
		},
		{
			name:        "Delete timeout fallback NotFound",
			verb:        "delete",
			expectBlock: true,
			run: func(t *testing.T, ctx context.Context, delegator *CacheDelegator, _ *Cacher, backingStorage *cachertesting.MockStorage) error {
				backingStorage.GetRVFn = func(_ context.Context) (uint64, error) { return 42, nil }
				backingStorage.DeleteFn = func(_ context.Context, key string, _ runtime.Object, _ *storage.Preconditions, _ storage.ValidateObjectFunc, _ runtime.Object, _ storage.DeleteOptions) error {
					return storage.NewKeyNotFoundError(key, 42)
				}
				return delegator.Delete(ctx, "/pods/ns/missing", &example.Pod{}, nil, storage.ValidateAllObjectFunc, nil, storage.DeleteOptions{})
			},
			expectError:    true,
			expectNotFound: true,
			expectMetric: `
# HELP apiserver_watch_cache_consistent_read_total [ALPHA] Counter for consistent reads from cache.
# TYPE apiserver_watch_cache_consistent_read_total counter
apiserver_watch_cache_consistent_read_total{fallback="true", group="", resource="pods", success="true", verb="DELETE"} 1
`,
		},
		{
			name:        "Delete timeout fallback failure",
			verb:        "delete",
			expectBlock: true,
			run: func(t *testing.T, ctx context.Context, delegator *CacheDelegator, _ *Cacher, backingStorage *cachertesting.MockStorage) error {
				backingStorage.DeleteOnceFn = func(_ context.Context, key string, _ *storage.ObjState, _ runtime.Object) error {
					return storage.NewResourceVersionConflictsError(key, 42)
				}
				backingStorage.DeleteFn = func(_ context.Context, _ string, _ runtime.Object, _ *storage.Preconditions, _ storage.ValidateObjectFunc, _ runtime.Object, _ storage.DeleteOptions) error {
					return errDummy
				}
				return delegator.Delete(ctx, "/pods/ns/pod1", &example.Pod{}, nil, storage.ValidateAllObjectFunc, nil, storage.DeleteOptions{})
			},
			expectError: true,
			expectMetric: `
# HELP apiserver_watch_cache_consistent_read_total [ALPHA] Counter for consistent reads from cache.
# TYPE apiserver_watch_cache_consistent_read_total counter
apiserver_watch_cache_consistent_read_total{fallback="true", group="", resource="pods", success="false", verb="DELETE"} 1
`,
		},
		{
			name:                "Delete skip storage fallback",
			verb:                "delete",
			skipStorageFallback: true,
			expectBlock:         true,
			run: func(t *testing.T, ctx context.Context, delegator *CacheDelegator, _ *Cacher, backingStorage *cachertesting.MockStorage) error {
				backingStorage.DeleteOnceFn = func(_ context.Context, key string, _ *storage.ObjState, _ runtime.Object) error {
					return storage.NewResourceVersionConflictsError(key, 42)
				}
				return delegator.Delete(ctx, "/pods/ns/pod1", &example.Pod{}, nil, storage.ValidateAllObjectFunc, nil, storage.DeleteOptions{})
			},
			expectError:   true,
			expectTooMany: true,
			expectMetric: `
# HELP apiserver_watch_cache_consistent_read_total [ALPHA] Counter for consistent reads from cache.
# TYPE apiserver_watch_cache_consistent_read_total counter
apiserver_watch_cache_consistent_read_total{fallback="skipped", group="", resource="pods", success="false", verb="DELETE"} 1
`,
		},
		{
			name:        "GuaranteedUpdate conflict then timeout fallback",
			verb:        "update",
			expectBlock: true,
			run: func(t *testing.T, ctx context.Context, delegator *CacheDelegator, cacher *Cacher, backingStorage *cachertesting.MockStorage) error {
				calls := 0
				backingStorage.UpdateOnceFn = func(_ context.Context, key string, _ *storage.ObjState, _ runtime.Object, _ uint64, _ runtime.Object, _ bool) (*storage.ObjState, error) {
					calls++
					if calls == 1 {
						require.NoError(t, cacher.watchCache.Update(&example.Pod{
							ObjectMeta: metav1.ObjectMeta{Name: "pod1", Namespace: "ns", ResourceVersion: "41"},
						}))
						return nil, storage.NewResourceVersionConflictsError(key, 41)
					}
					return nil, storage.NewResourceVersionConflictsError(key, 42)
				}
				backingStorage.GuaranteedUpdateFn = func(_ context.Context, _ string, _ runtime.Object, _ bool, _ *storage.Preconditions, _ storage.UpdateFunc, _ runtime.Object) error {
					return nil
				}
				return delegator.GuaranteedUpdate(ctx, "/pods/ns/pod1", &example.Pod{}, false, nil, noopUpdate, nil)
			},
			expectMetric: `
# HELP apiserver_watch_cache_consistent_read_total [ALPHA] Counter for consistent reads from cache.
# TYPE apiserver_watch_cache_consistent_read_total counter
apiserver_watch_cache_consistent_read_total{fallback="false", group="", resource="pods", success="true", verb="UPDATE"} 1
apiserver_watch_cache_consistent_read_total{fallback="true", group="", resource="pods", success="true", verb="UPDATE"} 1
`,
		},
		{
			name:        "GuaranteedUpdate timeout fallback failure",
			verb:        "update",
			expectBlock: true,
			run: func(t *testing.T, ctx context.Context, delegator *CacheDelegator, _ *Cacher, backingStorage *cachertesting.MockStorage) error {
				backingStorage.UpdateOnceFn = func(_ context.Context, key string, _ *storage.ObjState, _ runtime.Object, _ uint64, _ runtime.Object, _ bool) (*storage.ObjState, error) {
					return nil, storage.NewResourceVersionConflictsError(key, 42)
				}
				backingStorage.GuaranteedUpdateFn = func(_ context.Context, _ string, _ runtime.Object, _ bool, _ *storage.Preconditions, _ storage.UpdateFunc, _ runtime.Object) error {
					return errDummy
				}
				return delegator.GuaranteedUpdate(ctx, "/pods/ns/pod1", &example.Pod{}, false, nil, noopUpdate, nil)
			},
			expectError: true,
			expectMetric: `
# HELP apiserver_watch_cache_consistent_read_total [ALPHA] Counter for consistent reads from cache.
# TYPE apiserver_watch_cache_consistent_read_total counter
apiserver_watch_cache_consistent_read_total{fallback="true", group="", resource="pods", success="false", verb="UPDATE"} 1
`,
		},
		{
			name:                "GuaranteedUpdate skip storage fallback",
			verb:                "update",
			skipStorageFallback: true,
			expectBlock:         true,
			run: func(t *testing.T, ctx context.Context, delegator *CacheDelegator, _ *Cacher, backingStorage *cachertesting.MockStorage) error {
				backingStorage.UpdateOnceFn = func(_ context.Context, key string, _ *storage.ObjState, _ runtime.Object, _ uint64, _ runtime.Object, _ bool) (*storage.ObjState, error) {
					return nil, storage.NewResourceVersionConflictsError(key, 42)
				}
				return delegator.GuaranteedUpdate(ctx, "/pods/ns/pod1", &example.Pod{}, false, nil, noopUpdate, nil)
			},
			expectError:   true,
			expectTooMany: true,
			expectMetric: `
# HELP apiserver_watch_cache_consistent_read_total [ALPHA] Counter for consistent reads from cache.
# TYPE apiserver_watch_cache_consistent_read_total counter
apiserver_watch_cache_consistent_read_total{fallback="skipped", group="", resource="pods", success="false", verb="UPDATE"} 1
`,
		},
	}

	for _, tc := range tcs {
		t.Run(tc.name, func(t *testing.T) {
			cachertesting.ForceRequestWatchProgressSupport(t)
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ConsistentGetFromCache, true)
			if tc.skipStorageFallback {
				featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ConsistentListFromCacheSkipTimeoutFallback, true)
			}

			registry := k8smetrics.NewKubeRegistry()
			metrics.ConsistentReadTotal.Reset()
			t.Cleanup(metrics.ConsistentReadTotal.Reset)
			require.NoError(t, registry.Register(metrics.ConsistentReadTotal))

			backingStorage := &cachertesting.MockStorage{
				GetListFn: func(_ context.Context, _ string, _ storage.ListOptions, listObj runtime.Object) error {
					podList := listObj.(*example.PodList)
					podList.ResourceVersion = "10"
					podList.Items = []example.Pod{{
						ObjectMeta: metav1.ObjectMeta{
							Name:            "pod1",
							Namespace:       "ns",
							ResourceVersion: "10",
						},
					}}
					return nil
				},
				GetRVFn: func(_ context.Context) (uint64, error) {
					return 10, nil
				},
			}

			fakeClock := testingclock.NewFakeClock(time.Now())
			cacher, _, err := newTestCacherWithoutSyncing(backingStorage, fakeClock)
			require.NoError(t, err)
			t.Cleanup(cacher.Stop)
			delegator := NewCacheDelegator(cacher, backingStorage)
			t.Cleanup(delegator.Stop)
			require.NoError(t, cacher.ready.wait(context.Background()))

			stepCtx, cancelStep := context.WithTimeout(context.Background(), time.Minute)
			defer cancelStep()
			if tc.expectBlock {
				go func() {
					for {
						select {
						case <-stepCtx.Done():
							return
						default:
							if fakeClock.HasWaiters() {
								fakeClock.Step(blockTimeout)
							}
							time.Sleep(time.Millisecond)
						}
					}
				}()
			}

			reqCtx := context.Background()
			if tc.verb != "" {
				reqCtx = request.WithRequestInfo(reqCtx, &request.RequestInfo{Verb: tc.verb})
			}

			err = tc.run(t, reqCtx, delegator, cacher, backingStorage)
			cancelStep()
			if tc.expectError {
				require.Error(t, err)
			} else {
				require.NoError(t, err)
			}
			if tc.expectNotFound {
				require.True(t, storage.IsNotFound(err), "expected NotFound error, got %v", err)
			}
			if tc.expectTooMany {
				require.True(t, apierrors.IsTooManyRequests(err), "expected TooManyRequests error, got %v", err)
			}

			require.NoError(t, testutil.GatherAndCompare(registry, strings.NewReader(tc.expectMetric), "apiserver_watch_cache_consistent_read_total"))
		})
	}
}

func TestMatchExactResourceVersionFallback(t *testing.T) {
	for _, snapshotAvailable := range []bool{false, true} {
		t.Run(fmt.Sprintf("SnapshotAvailable=%t", snapshotAvailable), func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ListFromCacheSnapshot, true)
			backingStorage := &cachertesting.MockStorage{}
			expectStoreRequests := 0
			backingStorage.GetListFn = func(_ context.Context, key string, opts storage.ListOptions, listObj runtime.Object) error {
				expectStoreRequests++
				podList := listObj.(*example.PodList)
				switch opts.ResourceVersionMatch {
				case "":
					podList.ResourceVersion = "42"
				case metav1.ResourceVersionMatchExact:
					podList.ResourceVersion = opts.ResourceVersion
				}
				return nil
			}

			cacher, _, err := newTestCacherWithoutSyncing(backingStorage, clock.RealClock{})
			if err != nil {
				t.Fatalf("Couldn't create cacher: %v", err)
			}
			defer cacher.Stop()

			if err := cacher.ready.wait(context.Background()); err != nil {
				t.Fatalf("unexpected error waiting for the cache to be ready")
			}
			delegator := NewCacheDelegator(cacher, backingStorage)
			defer delegator.Stop()

			if snapshotAvailable {
				oldPod := &example.Pod{
					ObjectMeta: metav1.ObjectMeta{
						Namespace:       "ns",
						Name:            "pod1",
						ResourceVersion: "20",
					},
				}
				if err := cacher.watchCache.Add(oldPod); err != nil {
					t.Fatal(err)
				}
			}

			result := &example.PodList{}
			err = delegator.GetList(context.TODO(), "/pods/ns", storage.ListOptions{ResourceVersion: "20", ResourceVersionMatch: metav1.ResourceVersionMatchExact, Recursive: true, Predicate: storage.Everything}, result)
			if err != nil {
				t.Fatalf("Unexpected error: %v", err)
			}
			if result.ResourceVersion != "20" {
				t.Fatalf("Unexpected List response RV, got: %q, want: %d", result.ResourceVersion, 20)
			}
			expectStoreRequestsVal := 2
			if snapshotAvailable {
				expectStoreRequestsVal = 1
			}
			if expectStoreRequests != expectStoreRequestsVal {
				t.Fatalf("Unexpected number of requests to storage, got: %d, want: %d", expectStoreRequests, expectStoreRequestsVal)
			}
		})
	}
}

func TestGetListNonRecursiveCacheWithConsistentListFromCache(t *testing.T) {
	// Set feature gates once at the beginning since we only care about ListFromCacheSnapshot=false
	featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
		features.ListFromCacheSnapshot: false,
	})
	cachertesting.ForceRequestWatchProgressSupport(t)

	tests := []struct {
		name                    string
		consistentListFromCache bool
		expectGetListCallCount  int
		expectGetCurrentRV      bool
		injectRVError           bool
		expectedError           error
	}{
		{
			name:                    "ConsistentListFromCache enabled - served from cache",
			consistentListFromCache: true,
			expectGetListCallCount:  1,
			expectGetCurrentRV:      true,
			injectRVError:           false,
			expectedError:           nil,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var getListCount, getCurrentRVCount int
			backingStorage := &cachertesting.MockStorage{}

			backingStorage.GetListFn = func(ctx context.Context, key string, opts storage.ListOptions, listObj runtime.Object) error {
				getListCount++
				if tc.injectRVError {
					return errDummy
				}
				podList := listObj.(*example.PodList)
				podList.ListMeta = metav1.ListMeta{ResourceVersion: "100"}
				return nil
			}

			backingStorage.GetRVFn = func(ctx context.Context) (uint64, error) {
				getCurrentRVCount++
				rv := uint64(100)
				err := error(nil)
				if tc.injectRVError {
					err = errDummy
					return 0, err
				}
				return rv, nil
			}

			cacher, v, err := newTestCacher(backingStorage)
			if err != nil {
				t.Fatalf("Couldn't create cacher: %v", err)
			}
			defer cacher.Stop()

			// Wait for cacher to be ready before injecting errors
			if err := cacher.ready.wait(context.Background()); err != nil {
				t.Fatalf("unexpected error waiting for the cache to be ready: %v", err)
			}
			delegator := NewCacheDelegator(cacher, backingStorage)
			defer delegator.Stop()

			// Setup test object
			key := "/pods/ns"
			input := &example.Pod{ObjectMeta: metav1.ObjectMeta{Name: "foo", Namespace: "ns"}}
			if err := v.UpdateObject(input, 100); err != nil {
				t.Fatalf("Unexpected error: %v", err)
			}

			// Put object into the store
			if err := cacher.watchCache.Add(input); err != nil {
				t.Fatalf("Unexpected error: %v", err)
			}

			pred := storage.SelectionPredicate{
				Label: labels.Everything(),
				Field: fields.Everything(),
				Limit: 500,
			}
			result := &example.PodList{}

			// Make the list call with empty RV - delegator will get current RV and use it
			err = delegator.GetList(context.TODO(), key, storage.ListOptions{
				ResourceVersion: "",
				Predicate:       pred,
				Recursive:       true,
			}, result)

			// Verify error matches expectation
			if !errors.Is(err, tc.expectedError) {
				t.Errorf("Expected error %v, got: %v", tc.expectedError, err)
			}

			// Verify the correct storage method was called
			if getListCount != tc.expectGetListCallCount {
				t.Errorf("Expected GetList to be called %d times, but it was called %d times", tc.expectGetListCallCount, getListCount)
			}
			if tc.expectGetCurrentRV && getCurrentRVCount == 0 {
				t.Error("Expected GetCurrentResourceVersion to be called, but it wasn't")
			}
			if !tc.expectGetCurrentRV && getCurrentRVCount > 0 {
				t.Errorf("Expected GetCurrentResourceVersion not to be called, but it was called %d times", getCurrentRVCount)
			}

			// For successful cache reads, verify the resource version
			if err == nil {
				resultRV, err := cacher.versioner.ParseResourceVersion(result.ResourceVersion)
				if err != nil {
					t.Fatalf("Failed to parse result resource version: %v", err)
				}
				expectedRV := uint64(100)
				if resultRV != expectedRV {
					t.Errorf("Expected RV %d but got %d", expectedRV, resultRV)
				}
			}
		})
	}
}

func TestGetCacheBypass(t *testing.T) {
	scenarios := []struct {
		name                          string
		consistentGetFromCache        bool
		watchProgressSupported        bool
		disableConsistentGetFromCache bool
		expectConsistentBypass        bool
	}{
		{
			name:                   "ConsistentGetFromCache=true,RequestWatchProgress=true",
			consistentGetFromCache: true,
			watchProgressSupported: true,
			expectConsistentBypass: false,
		},
		{
			name:                   "ConsistentGetFromCache=true,RequestWatchProgress=false",
			consistentGetFromCache: true,
			watchProgressSupported: false,
			expectConsistentBypass: true,
		},
		{
			name:                   "ConsistentGetFromCache=false,RequestWatchProgress=true",
			consistentGetFromCache: false,
			watchProgressSupported: true,
			expectConsistentBypass: true,
		},
		{
			name:                          "ConsistentGetFromCache=true,RequestWatchProgress=true,DisableConsistentGetFromCache=true",
			consistentGetFromCache:        true,
			watchProgressSupported:        true,
			disableConsistentGetFromCache: true,
			expectConsistentBypass:        true,
		},
	}
	for _, scenario := range scenarios {
		t.Run(scenario.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ConsistentGetFromCache, scenario.consistentGetFromCache)
			if scenario.watchProgressSupported {
				cachertesting.ForceRequestWatchProgressSupport(t)
			} else {
				origChecker := etcdfeature.DefaultFeatureSupportChecker
				etcdfeature.DefaultFeatureSupportChecker = etcdfeature.NewDefaultFeatureSupportChecker()
				t.Cleanup(func() {
					etcdfeature.DefaultFeatureSupportChecker = origChecker
				})
			}

			backingStorage := &cachertesting.MockStorage{
				DeleteFn: func(_ context.Context, _ string, _ runtime.Object, _ *storage.Preconditions, _ storage.ValidateObjectFunc, _ runtime.Object, _ storage.DeleteOptions) error {
					return errDummy
				},
				GuaranteedUpdateFn: func(_ context.Context, _ string, _ runtime.Object, _ bool, _ *storage.Preconditions, _ storage.UpdateFunc, _ runtime.Object) error {
					return errDummy
				},
			}
			config := newTestCacherConfig(backingStorage)
			config.DisableConsistentGetFromCache = scenario.disableConsistentGetFromCache
			cacher, err := NewCacherFromConfig(config)
			if err != nil {
				t.Fatalf("Couldn't create cacher: %v", err)
			}
			defer cacher.Stop()
			if err := cacher.Wait(context.Background()); err != nil {
				t.Fatalf("Couldn't initialize cacher: %v", err)
			}
			delegator := NewCacheDelegator(cacher, backingStorage)
			defer delegator.Stop()

			result := &example.Pod{}

			backingStorage.InjectGetListError(errDummy)
			tcs := []struct {
				resourceVersion string
				expectBypass    bool
			}{
				{resourceVersion: "", expectBypass: scenario.expectConsistentBypass},
				{resourceVersion: "0", expectBypass: false},
				{resourceVersion: "100", expectBypass: false},
			}
			for _, tc := range tcs {
				t.Run(fmt.Sprintf("RV=%s", tc.resourceVersion), func(t *testing.T) {
					newTestGetCacheBypass(t, delegator, result, tc.resourceVersion, tc.expectBypass)
				})
			}
			t.Run("Delete", func(t *testing.T) {
				err := delegator.Delete(context.TODO(), "/pods/ns/pod-0", result, nil, storage.ValidateAllObjectFunc, nil, storage.DeleteOptions{})
				if errors.Is(err, errDummy) != scenario.expectConsistentBypass {
					t.Errorf("Unexpected bypass result for Delete, expectBypass=%v, err=%v", scenario.expectConsistentBypass, err)
				}
			})
			t.Run("GuaranteedUpdate", func(t *testing.T) {
				err := delegator.GuaranteedUpdate(context.TODO(), "/pods/ns/pod-0", result, false, nil, storage.SimpleUpdate(func(in runtime.Object) (runtime.Object, error) {
					return in, nil
				}), nil)
				if errors.Is(err, errDummy) != scenario.expectConsistentBypass {
					t.Errorf("Unexpected bypass result for GuaranteedUpdate, expectBypass=%v, err=%v", scenario.expectConsistentBypass, err)
				}
			})
		})
	}
}
func newTestGetCacheBypass(t *testing.T, delegator *CacheDelegator, result *example.Pod, resourceVersion string, expectBypass bool) {
	err := delegator.Get(context.TODO(), "/pods/ns/pod-0", storage.GetOptions{
		IgnoreNotFound:  true,
		ResourceVersion: resourceVersion,
	}, result)
	if errors.Is(err, errDummy) != expectBypass {
		t.Errorf("Unexpected bypass result for Get with RV=%q, expectBypass=%v, err=%v", resourceVersion, expectBypass, err)
	}
}

func TestListMetrics(t *testing.T) {
	backingStorage := &cachertesting.MockStorage{}
	cacher, _, err := newTestCacherWithIndexers(backingStorage, podIndexers())
	if err != nil {
		t.Fatalf("Couldn't create cacher: %v", err)
	}
	defer cacher.Stop()
	delegator := NewCacheDelegator(cacher, backingStorage)
	defer delegator.Stop()

	storagemetrics.Register()
	legacyregistry.Reset()
	t.Cleanup(legacyregistry.Reset)

	pod := &example.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: "pod-1", Namespace: "ns"},
		Spec:       example.PodSpec{NodeName: "node"},
	}
	if err := (storage.APIObjectVersioner{}).UpdateObject(pod, 100); err != nil {
		t.Fatal(err)
	}
	if err := cacher.watchCache.Add(pod); err != nil {
		t.Fatal(err)
	}

	pred := storagetesting.CreatePodPredicate(fields.ParseSelectorOrDie("spec.nodeName=node"), true, []string{"spec.nodeName"})
	result := &example.PodList{}
	if err := delegator.GetList(context.Background(), "/pods/ns", storage.ListOptions{
		ResourceVersion: "0",
		Predicate:       pred,
		Recursive:       true,
	}, result); err != nil {
		t.Fatal(err)
	}

	expected := `# HELP apiserver_storage_list_evaluated_objects_total [ALPHA] Number of objects tested in the course of serving a LIST request from storage
# TYPE apiserver_storage_list_evaluated_objects_total counter
apiserver_storage_list_evaluated_objects_total{group="",resource="pods",storage="watchcache"} 0
# HELP apiserver_storage_list_fetched_objects_total [ALPHA] Number of objects read from storage in the course of serving a LIST request
# TYPE apiserver_storage_list_fetched_objects_total counter
apiserver_storage_list_fetched_objects_total{group="",index="f:spec.nodeName",resource="pods",storage="watchcache"} 1
# HELP apiserver_storage_list_returned_objects_total [ALPHA] Number of objects returned for a LIST request from storage
# TYPE apiserver_storage_list_returned_objects_total counter
apiserver_storage_list_returned_objects_total{group="",resource="pods",storage="watchcache"} 1
# HELP apiserver_storage_list_total [ALPHA] Number of LIST requests served from storage
# TYPE apiserver_storage_list_total counter
apiserver_storage_list_total{group="",index="f:spec.nodeName",resource="pods",storage="watchcache"} 1
`
	if err := testutil.GatherAndCompare(legacyregistry.DefaultGatherer, strings.NewReader(expected),
		"apiserver_storage_list_total",
		"apiserver_storage_list_fetched_objects_total",
		"apiserver_storage_list_evaluated_objects_total",
		"apiserver_storage_list_returned_objects_total",
	); err != nil {
		t.Fatal(err)
	}
}

type sizeEstimationFailingStorage struct {
	*cachertesting.MockStorage
}

func (sizeEstimationFailingStorage) EnableResourceSizeEstimation(storage.KeysFunc) error {
	return errDummy
}

// watchCacheCapacityReported returns whether gatherer reports the watch cache capacity of groupResource.
func watchCacheCapacityReported(t *testing.T, gatherer k8smetrics.Gatherer, groupResource schema.GroupResource) bool {
	t.Helper()

	families, err := gatherer.Gather()
	require.NoError(t, err)
	labels := map[string]string{"group": groupResource.Group, "resource": groupResource.Resource}
	for _, family := range families {
		for _, metric := range family.GetMetric() {
			if testutil.LabelsMatch(metric, labels) {
				return true
			}
		}
	}
	return false
}

func TestWatchCacheGaugesDeleted(t *testing.T) {
	registry := k8smetrics.NewKubeRegistry()
	require.NoError(t, registry.Register(metrics.WatchCacheCapacity))

	// No other test uses these resource types, so only the cachers below report their gauges.
	t.Run("with the last cacher", func(t *testing.T) {
		groupResource := schema.GroupResource{Group: "example.com", Resource: "widgets"}
		config := newTestCacherConfig(&cachertesting.MockStorage{})
		config.GroupResource = groupResource

		// A custom resource with two versions has two cachers.
		first, err := NewCacherFromConfig(config)
		require.NoError(t, err)
		defer first.Stop()
		second, err := NewCacherFromConfig(config)
		require.NoError(t, err)
		defer second.Stop()
		require.True(t, watchCacheCapacityReported(t, registry, groupResource))

		// Stopping a cacher twice must not count as stopping two of them.
		first.Stop()
		first.Stop()
		require.True(t, watchCacheCapacityReported(t, registry, groupResource), "after stopping one of two cachers")

		second.Stop()
		require.False(t, watchCacheCapacityReported(t, registry, groupResource), "after stopping the last cacher")
	})

	t.Run("when cacher creation fails", func(t *testing.T) {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.SizeBasedListCostEstimate, true)
		groupResource := schema.GroupResource{Group: "example.com", Resource: "gadgets"}
		config := newTestCacherConfig(sizeEstimationFailingStorage{&cachertesting.MockStorage{}})
		config.GroupResource = groupResource

		_, err := NewCacherFromConfig(config)
		require.ErrorIs(t, err, errDummy)
		require.False(t, watchCacheCapacityReported(t, registry, groupResource))
	})
}

func TestWatchCacheBypass(t *testing.T) {
	backingStorage := &cachertesting.MockStorage{}
	cacher, _, err := newTestCacher(backingStorage)
	if err != nil {
		t.Fatalf("Couldn't create cacher: %v", err)
	}
	defer cacher.Stop()
	delegator := NewCacheDelegator(cacher, backingStorage)
	defer delegator.Stop()

	_, err = delegator.Watch(context.TODO(), "/pods/ns", storage.ListOptions{
		ResourceVersion: "0",
		Predicate:       storage.Everything,
		Recursive:       true,
	})
	if err != nil {
		t.Errorf("Watch with RV=0 should be served from cache: %v", err)
	}

	_, err = delegator.Watch(context.TODO(), "/pods/ns", storage.ListOptions{
		ResourceVersion: "",
		Predicate:       storage.Everything,
		Recursive:       true,
	})
	if err != nil {
		t.Errorf("Watch without RV=0 should be served from cache: %v", err)
	}
}

func TestEmptyWatchEventCache(t *testing.T) {
	for _, watchCacheStallResume := range []bool{true, false} {
		t.Run(fmt.Sprintf("WatchCacheStallResume=%v", watchCacheStallResume), func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.WatchCacheStallResume, watchCacheStallResume)
			testEmptyWatchEventCache(t)
		})
	}
}

func testEmptyWatchEventCache(t *testing.T) {
	server, etcdStorage := cachertesting.NewEtcdTestStorage(t, etcd3testing.PathPrefix())
	defer server.Terminate(t)

	// add a few objects
	v := storage.APIObjectVersioner{}
	lastRV := uint64(0)
	for i := 0; i < 5; i++ {
		pod := &example.Pod{ObjectMeta: metav1.ObjectMeta{Name: fmt.Sprintf("foo-%d", i), Namespace: "test-ns"}}
		out := &example.Pod{}
		key := cachertesting.ComputePodKey(pod)
		if err := etcdStorage.Create(context.Background(), key, pod, out, 0); err != nil {
			t.Fatalf("Create failed: %v", err)
		}
		var err error
		if lastRV, err = v.ParseResourceVersion(out.ResourceVersion); err != nil {
			t.Fatalf("Unexpected error: %v", err)
		}
	}

	cacher, _, err := newTestCacher(etcdStorage)
	if err != nil {
		t.Fatalf("Couldn't create cacher: %v", err)
	}
	defer cacher.Stop()

	// Given that cacher is always initialized from the "current" version of etcd,
	// we now have a cacher with an empty cache of watch events and a resourceVersion of rv.
	// It should support establishing watches from rv and higher, but not older.

	expectedResourceExpiredError := apierrors.NewResourceExpired("").ErrStatus
	tests := []struct {
		name            string
		resourceVersion uint64
		expectedEvent   *watch.Event
	}{
		{
			name:            "RV-1",
			resourceVersion: lastRV - 1,
			expectedEvent:   &watch.Event{Type: watch.Error, Object: &expectedResourceExpiredError},
		},
		{
			name:            "RV",
			resourceVersion: lastRV,
		},
		{
			name:            "RV+1",
			resourceVersion: lastRV + 1,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			opts := storage.ListOptions{
				ResourceVersion: strconv.Itoa(int(tt.resourceVersion)),
				Predicate:       storage.Everything,
				Recursive:       true,
			}
			opts.Predicate.AllowWatchBookmarks = true
			watcher, err := cacher.Watch(context.Background(), "/pods/test-ns", opts)
			if err != nil {
				t.Fatalf("Failed to create watch: %v", err)
			}
			defer watcher.Stop()
			select {
			case event := <-watcher.ResultChan():
				if tt.expectedEvent == nil {
					t.Errorf("Unexpected event: type=%#v, object=%#v", event.Type, event.Object)
					break
				}
				if e, a := tt.expectedEvent.Type, event.Type; e != a {
					t.Errorf("Expected: %s, got: %s", e, a)
				}
				if e, a := tt.expectedEvent.Object, event.Object; !apiequality.Semantic.DeepDerivative(e, a) {
					t.Errorf("Expected: %#v, got: %#v", e, a)
				}
				select {
				case event, ok := <-watcher.ResultChan():
					if ok {
						t.Errorf("Expected ResultChan() to be closed after error event, got: %#v", event)
					}
				case <-time.After(wait.ForeverTestTimeout):
					t.Errorf("Timed out waiting for ResultChan() to close")
				}
				cacher.Lock()
				if len(cacher.watchers.scopeWatchers) != 0 || len(cacher.watchers.indexWatchers) != 0 || len(cacher.bookmarkWatchers.watchersBuckets) != 0 {
					t.Errorf("Expected no watchers registered in cacher, got: %#v, %#v", cacher.watchers, cacher.bookmarkWatchers)
				}
				cacher.Unlock()
			case <-time.After(1 * time.Second):
				// the watch was established otherwise
				// we would be blocking on cache.Watch(...)
				// in addition to that, the tests are serial in nature,
				// meaning that there is no other actor
				// that could add items to the database,
				// which could result in receiving new items.
				// given that waiting 1s seems okay
				if tt.expectedEvent != nil {
					t.Errorf("Failed to get an event")
				}
				// watch remained established successfully
			}
		})
	}
}

// TestWatchSelectorNilField verifies that watchSelector handles nil Predicate.Field without panicking
// (https://github.com/kubernetes/kubernetes/issues/144471).
func TestWatchSelectorNilField(t *testing.T) {
	nodeTrigger := &indexedTriggerFunc{
		indexName: "spec.nodeName",
		indexerFunc: func(obj runtime.Object) string {
			if pod, ok := obj.(*example.Pod); ok {
				return pod.Spec.NodeName
			}
			return ""
		},
	}
	cacher := &Cacher{
		groupResource:  schema.GroupResource{Resource: "pods"},
		indexedTrigger: nodeTrigger,
	}

	testCases := []struct {
		name          string
		cacher        *Cacher
		ctx           context.Context
		predicate     storage.SelectionPredicate
		expectedScope namespacedName
		expectedIndex *string
	}{
		{
			name:   "nil field selector with empty context does not panic",
			cacher: cacher,
			ctx:    context.Background(),
			predicate: storage.SelectionPredicate{
				IndexFields: []string{"spec.nodeName"},
			},
			expectedScope: namespacedName{},
			expectedIndex: nil,
		},
		{
			name:   "nil field selector with request context",
			cacher: cacher,
			ctx: request.WithRequestInfo(
				request.WithNamespace(context.Background(), "test-ns"),
				&request.RequestInfo{Name: "test-pod"},
			),
			predicate: storage.SelectionPredicate{
				IndexFields: []string{"spec.nodeName"},
			},
			expectedScope: namespacedName{namespace: "test-ns", name: "test-pod"},
			expectedIndex: nil,
		},
		{
			name:   "exact match from field selector",
			cacher: cacher,
			ctx:    context.Background(),
			predicate: storage.SelectionPredicate{
				Field:       fields.Set{"metadata.namespace": "field-ns", "metadata.name": "field-pod", "spec.nodeName": "node-1"}.AsSelector(),
				IndexFields: []string{"spec.nodeName"},
			},
			expectedScope: namespacedName{namespace: "field-ns", name: "field-pod"},
			expectedIndex: new("node-1"),
		},
		{
			name: "core namespace resource with matching namespace and name clears namespace",
			cacher: &Cacher{
				groupResource: coreNamespaceResource,
			},
			ctx: context.Background(),
			predicate: storage.SelectionPredicate{
				Field: fields.Set{"metadata.namespace": "foo", "metadata.name": "foo"}.AsSelector(),
			},
			expectedScope: namespacedName{name: "foo"},
			expectedIndex: nil,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got := tc.cacher.watchSelector(tc.ctx, tc.predicate)
			require.Equal(t, tc.expectedScope, got.scope)
			if tc.expectedIndex == nil {
				require.Nil(t, got.indexValue)
			} else {
				require.NotNil(t, got.indexValue)
				require.Equal(t, *tc.expectedIndex, *got.indexValue)
			}
		})
	}
}

func TestWatchNotHangingOnStartupFailure(t *testing.T) {
	// Configure cacher so that it can't initialize, because of
	// constantly failing lists to the underlying storage.
	dummyErr := fmt.Errorf("dummy")
	backingStorage := &cachertesting.MockStorage{WatchErr: dummyErr}
	cacher, _, err := newTestCacherWithoutSyncing(backingStorage, testingclock.NewFakeClock(time.Now()))
	if err != nil {
		t.Fatalf("Couldn't create cacher: %v", err)
	}
	defer cacher.Stop()

	ctx, cancel := context.WithCancel(context.Background())
	// Cancel the watch after some time to check if it will properly
	// terminate instead of hanging forever.
	go func() {
		defer cancel()
		cacher.clock.Sleep(1 * time.Second)
	}()

	// Watch hangs waiting on watchcache being initialized.
	// Ensure that it terminates when its context is cancelled
	// (e.g. the request is terminated for whatever reason).
	_, err = cacher.Watch(ctx, "/pods/ns", storage.ListOptions{ResourceVersion: "0", Recursive: true})
	if err == nil || !strings.Contains(err.Error(), "storage is (re)initializing") {
		t.Errorf("Unexpected error: %#v", err)
	}
}

func TestWatcherNotGoingBackInTime(t *testing.T) {
	t.Parallel()
	backingStorage := &cachertesting.MockStorage{}
	cacher, v, err := newTestCacher(backingStorage)
	if err != nil {
		t.Fatalf("Couldn't create cacher: %v", err)
	}
	defer cacher.Stop()

	// Ensure there is some budget for slowing down processing.
	cacher.dispatchTimeoutBudget.returnUnused(100 * time.Millisecond)

	makePod := func(i int) *examplev1.Pod {
		return &examplev1.Pod{
			ObjectMeta: metav1.ObjectMeta{
				Name:            fmt.Sprintf("pod-%d", 1000+i),
				Namespace:       "ns",
				ResourceVersion: fmt.Sprintf("%d", 1000+i),
			},
		}
	}
	if err := cacher.watchCache.Add(makePod(0)); err != nil {
		t.Errorf("error: %v", err)
	}

	totalPods := 100

	// Create watcher that will be slowing down reading.
	w1, err := cacher.Watch(context.TODO(), "/pods/ns", storage.ListOptions{
		ResourceVersion: "999",
		Predicate:       storage.Everything,
		Recursive:       true,
	})
	if err != nil {
		t.Fatalf("Failed to create watch: %v", err)
	}
	defer w1.Stop()
	go func() {
		a := 0
		for range w1.ResultChan() {
			time.Sleep(time.Millisecond)
			a++
			if a == 100 {
				break
			}
		}
	}()

	// Now push a ton of object to cache.
	for i := 1; i < totalPods; i++ {
		cacher.watchCache.Add(makePod(i))
	}

	// Create fast watcher and ensure it will get each object exactly once.
	w2, err := cacher.Watch(context.TODO(), "/pods/ns", storage.ListOptions{ResourceVersion: "999", Predicate: storage.Everything, Recursive: true})
	if err != nil {
		t.Fatalf("Failed to create watch: %v", err)
	}
	defer w2.Stop()

	shouldContinue := true
	currentRV := uint64(0)
	for shouldContinue {
		select {
		case event, ok := <-w2.ResultChan():
			if !ok {
				shouldContinue = false
				break
			}
			rv, err := v.ParseResourceVersion(event.Object.(metaRuntimeInterface).GetResourceVersion())
			if err != nil {
				t.Errorf("unexpected parsing error: %v", err)
			} else {
				if rv < currentRV {
					t.Errorf("watcher going back in time")
				}
				currentRV = rv
			}
		case <-time.After(time.Second):
			w2.Stop()
		}
	}
}

func TestCacherDontAcceptRequestsStopped(t *testing.T) {
	cachertesting.ForceRequestWatchProgressSupport(t)
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ConsistentGetFromCache, true)
	backingStorage := &cachertesting.MockStorage{}
	cacher, _, err := newTestCacher(backingStorage)
	if err != nil {
		t.Fatalf("Couldn't create cacher: %v", err)
	}
	delegator := NewCacheDelegator(cacher, backingStorage)
	defer delegator.Stop()

	w, err := delegator.Watch(context.Background(), "/pods/ns", storage.ListOptions{ResourceVersion: "0", Predicate: storage.Everything, Recursive: true})
	if err != nil {
		t.Fatalf("Failed to create watch: %v", err)
	}

	watchClosed := make(chan struct{})
	go func() {
		defer close(watchClosed)
		for event := range w.ResultChan() {
			switch event.Type {
			case watch.Added, watch.Modified, watch.Deleted:
				// ok
			default:
				t.Errorf("unexpected event %#v", event)
			}
		}
	}()

	cacher.Stop()

	_, err = delegator.Watch(context.Background(), "/pods/ns", storage.ListOptions{ResourceVersion: "0", Predicate: storage.Everything, Recursive: true})
	if err == nil {
		t.Fatalf("Success to create Watch: %v", err)
	}

	for _, rv := range []string{"", "1"} {
		result := &example.Pod{}
		err = delegator.Get(context.TODO(), "/pods/ns/pod-0", storage.GetOptions{
			IgnoreNotFound:  true,
			ResourceVersion: rv,
		}, result)
		if err != nil {
			t.Fatalf("Failed to get object with RV=%q: %v", rv, err)
		}
	}

	listResult := &example.PodList{}
	err = delegator.GetList(context.TODO(), "/pods/ns", storage.ListOptions{
		ResourceVersion: "1",
		Recursive:       true,
		Predicate: storage.SelectionPredicate{
			Limit: 500,
		},
	}, listResult)
	if err != nil {
		t.Fatalf("Failed to list objects: %v", err)
	}

	select {
	case <-watchClosed:
	case <-time.After(wait.ForeverTestTimeout):
		t.Errorf("timed out waiting for watch to close")
	}
}

func TestCacherStopImmediately(t *testing.T) {
	for _, watchCacheStallResume := range []bool{true, false} {
		t.Run(fmt.Sprintf("WatchCacheStallResume=%v", watchCacheStallResume), func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.WatchCacheStallResume, watchCacheStallResume)
			backingStorage := &cachertesting.MockStorage{}
			for range 100 {
				cacher, _, err := newTestCacherWithoutSyncing(backingStorage, clock.RealClock{})
				require.NoError(t, err)
				cacher.Stop()
			}
		})
	}
}

func TestCacherDontMissEventsOnReinitialization(t *testing.T) {
	for _, watchCacheStallResume := range []bool{true, false} {
		t.Run(fmt.Sprintf("WatchCacheStallResume=%v", watchCacheStallResume), func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.WatchCacheStallResume, watchCacheStallResume)
			testCacherDontMissEventsOnReinitialization(t)
		})
	}
}

func testCacherDontMissEventsOnReinitialization(t *testing.T) {
	makePod := func(i int) *example.Pod {
		return &example.Pod{
			ObjectMeta: metav1.ObjectMeta{
				Name:            fmt.Sprintf("pod-%d", i),
				Namespace:       "ns",
				ResourceVersion: fmt.Sprintf("%d", i),
			},
		}
	}

	listCalls, watchCalls := 0, 0
	backingStorage := &cachertesting.MockStorage{
		GetListFn: func(_ context.Context, _ string, _ storage.ListOptions, listObj runtime.Object) error {
			podList := listObj.(*example.PodList)
			var err error
			switch listCalls {
			case 0:
				podList.ListMeta = metav1.ListMeta{ResourceVersion: "1"}
			case 1:
				podList.ListMeta = metav1.ListMeta{ResourceVersion: "10"}
			default:
				t.Errorf("unexpected list call: %d", listCalls)
				err = fmt.Errorf("unexpected list call")
			}
			listCalls++
			return err
		},
		WatchFn: func(_ context.Context, _ string, _ storage.ListOptions) (watch.Interface, error) {
			var w *watch.FakeWatcher
			var err error
			switch watchCalls {
			case 0:
				w = watch.NewFakeWithChanSize(10, false)
				for i := 2; i < 8; i++ {
					w.Add(makePod(i))
				}
				// Emit an error to force relisting.
				w.Error(nil)
				w.Stop()
			case 1:
				w = watch.NewFakeWithChanSize(10, false)
				for i := 12; i < 18; i++ {
					w.Add(makePod(i))
				}
				// Keep the watch open to avoid another reinitialization,
				// but register it for cleanup.
				t.Cleanup(func() { w.Stop() })
			default:
				t.Errorf("unexpected watch call: %d", watchCalls)
				err = fmt.Errorf("unexpected watch call")
			}
			watchCalls++
			return w, err
		},
	}
	cacher, _, err := newTestCacher(backingStorage)
	if err != nil {
		t.Fatalf("Couldn't create cacher: %v", err)
	}
	defer cacher.Stop()

	concurrency := 1000
	wg := sync.WaitGroup{}
	wg.Add(concurrency)

	// Ensure that test doesn't deadlock if cacher already processed everything
	// and get back into Pending state before some watches get called.
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()

	for i := 0; i < concurrency; i++ {
		go func() {
			defer wg.Done()
			w, err := cacher.Watch(ctx, "/pods/", storage.ListOptions{ResourceVersion: "1", Predicate: storage.Everything, Recursive: true})
			if err != nil {
				// Watch failed to initialize (this most probably means that cacher
				// already moved back to Pending state before watch initialized.
				// Ignore this case.
				return
			}
			defer w.Stop()

			prevRV := -1
			for event := range w.ResultChan() {
				if event.Type == watch.Error {
					break
				}
				object := event.Object
				if co, ok := object.(runtime.CacheableObject); ok {
					object = co.GetObject()
				}
				rv, err := strconv.Atoi(object.(*example.Pod).ResourceVersion)
				if err != nil {
					t.Errorf("incorrect resource version: %v", err)
					return
				}
				if prevRV != -1 && prevRV+1 != rv {
					t.Errorf("unexpected event received, prevRV=%d, rv=%d", prevRV, rv)
					return
				}
				prevRV = rv
			}

		}()
	}
	wg.Wait()
}

func TestCacherNoLeakWithMultipleWatchers(t *testing.T) {
	t.Parallel()
	backingStorage := &cachertesting.MockStorage{}
	cacher, _, err := newTestCacher(backingStorage)
	if err != nil {
		t.Fatalf("Couldn't create cacher: %v", err)
	}
	defer cacher.Stop()

	pred := storage.Everything
	pred.AllowWatchBookmarks = true

	// run the collision test for 3 seconds to let ~2 buckets expire
	stopCh := make(chan struct{})
	var watchErr error
	time.AfterFunc(3*time.Second, func() { close(stopCh) })

	wg := &sync.WaitGroup{}

	wg.Add(1)
	go func() {
		defer wg.Done()
		for {
			select {
			case <-stopCh:
				return
			default:
				ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
				defer cancel()
				w, err := cacher.Watch(ctx, "/pods/ns", storage.ListOptions{ResourceVersion: "0", Predicate: pred, Recursive: true})
				if err != nil {
					watchErr = fmt.Errorf("Failed to create watch: %v", err)
					return
				}
				w.Stop()
			}
		}
	}()

	wg.Add(1)
	go func() {
		defer wg.Done()
		for {
			select {
			case <-stopCh:
				return
			default:
				cacher.Lock()
				cacher.bookmarkWatchers.popExpiredWatchersThreadUnsafe()
				cacher.Unlock()
			}
		}
	}()

	// wait for adding/removing watchers to end
	wg.Wait()

	if watchErr != nil {
		t.Fatal(watchErr)
	}

	// wait out the expiration period and pop expired watchers
	time.Sleep(2 * time.Second)
	cacher.Lock()
	defer cacher.Unlock()
	cacher.bookmarkWatchers.popExpiredWatchersThreadUnsafe()
	if len(cacher.bookmarkWatchers.watchersBuckets) != 0 {
		numWatchers := 0
		for bucketID, v := range cacher.bookmarkWatchers.watchersBuckets {
			numWatchers += len(v)
			t.Errorf("there are %v watchers at bucket Id %v with start Id %v", len(v), bucketID, cacher.bookmarkWatchers.startBucketID)
		}
		t.Errorf("unexpected bookmark watchers %v", numWatchers)
	}
}

func testCacherSendBookmarkEvents(t *testing.T, allowWatchBookmarks, expectedBookmarks bool) {
	backingStorage := &cachertesting.MockStorage{}
	cacher, _, err := newTestCacher(backingStorage)
	if err != nil {
		t.Fatalf("Couldn't create cacher: %v", err)
	}
	defer cacher.Stop()

	pred := storage.Everything
	pred.AllowWatchBookmarks = allowWatchBookmarks

	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	w, err := cacher.Watch(ctx, "/pods/ns", storage.ListOptions{ResourceVersion: "0", Predicate: pred, Recursive: true})
	if err != nil {
		t.Fatalf("Failed to create watch: %v", err)
	}

	resourceVersion := uint64(1000)
	errc := make(chan error, 1)
	go func() {
		deadline := time.Now().Add(time.Second)
		for i := 0; time.Now().Before(deadline); i++ {
			err := cacher.watchCache.Add(&examplev1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					Name:            fmt.Sprintf("pod-%d", i),
					Namespace:       "ns",
					ResourceVersion: fmt.Sprintf("%v", resourceVersion+uint64(i)),
				}})
			if err != nil {
				errc <- fmt.Errorf("failed to add a pod: %v", err)
				return
			}
			time.Sleep(100 * time.Millisecond)
		}
	}()

	timeoutCh := time.After(2 * time.Second)
	lastObservedRV := uint64(0)
	for {
		select {
		case err := <-errc:
			t.Fatal(err)
			return
		case event, ok := <-w.ResultChan():
			if !ok {
				t.Fatal("Unexpected closed")
			}
			rv, err := cacher.versioner.ObjectResourceVersion(event.Object)
			if err != nil {
				t.Errorf("failed to parse resource version from %#v: %v", event.Object, err)
			}
			if event.Type == watch.Bookmark {
				if !expectedBookmarks {
					t.Fatalf("Unexpected bookmark events received")
				}

				if rv < lastObservedRV {
					t.Errorf("Unexpected bookmark event resource version %v (last %v)", rv, lastObservedRV)
				}
				return
			}
			lastObservedRV = rv
		case <-timeoutCh:
			if expectedBookmarks {
				t.Fatal("Unexpected timeout to receive a bookmark event")
			}
			return
		}
	}
}

func TestCacherSendBookmarkEvents(t *testing.T) {
	t.Parallel()
	testCases := []struct {
		allowWatchBookmarks bool
		expectedBookmarks   bool
	}{
		{
			allowWatchBookmarks: true,
			expectedBookmarks:   true,
		},
		{
			allowWatchBookmarks: false,
			expectedBookmarks:   false,
		},
	}

	for _, tc := range testCases {
		testCacherSendBookmarkEvents(t, tc.allowWatchBookmarks, tc.expectedBookmarks)
	}
}

func TestInitialEventsEndBookmark(t *testing.T) {
	for _, watchCacheStallResume := range []bool{true, false} {
		t.Run(fmt.Sprintf("WatchCacheStallResume=%v", watchCacheStallResume), func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.WatchCacheStallResume, watchCacheStallResume)
			testInitialEventsEndBookmark(t)
		})
	}
}

func testInitialEventsEndBookmark(t *testing.T) {
	for _, listFromCacheSnapshot := range []bool{true, false} {
		t.Run(fmt.Sprintf("ListFromCacheSnapshot=%v", listFromCacheSnapshot), func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.WatchList, true)
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ListFromCacheSnapshot, listFromCacheSnapshot)
			cachertesting.ForceRequestWatchProgressSupport(t)

			backingStorage := &cachertesting.MockStorage{}
			cacher, _, err := newTestCacher(backingStorage)
			if err != nil {
				t.Fatalf("Couldn't create cacher: %v", err)
			}
			defer cacher.Stop()

			makePod := func(index uint64) *example.Pod {
				return &example.Pod{
					ObjectMeta: metav1.ObjectMeta{
						Name:            fmt.Sprintf("pod-%d", index),
						Namespace:       "ns",
						ResourceVersion: fmt.Sprintf("%v", 100+index),
					},
				}
			}

			numberOfPods := 3
			var expectedPodEvents []watch.Event
			for i := 1; i <= numberOfPods; i++ {
				pod := makePod(uint64(i))
				if err := cacher.watchCache.Add(pod); err != nil {
					t.Fatalf("failed to add a pod: %v", err)
				}
				expectedPodEvents = append(expectedPodEvents, watch.Event{Type: watch.Added, Object: pod})
			}
			var currentResourceVersion uint64 = 100 + 3

			trueVal, falseVal := true, false

			scenarios := []struct {
				name                string
				allowWatchBookmarks bool
				sendInitialEvents   *bool
			}{
				{
					name:                "allowWatchBookmarks=false, sendInitialEvents=false",
					allowWatchBookmarks: false,
					sendInitialEvents:   &falseVal,
				},
				{
					name:                "allowWatchBookmarks=false, sendInitialEvents=true",
					allowWatchBookmarks: false,
					sendInitialEvents:   &trueVal,
				},
				{
					name:                "allowWatchBookmarks=true, sendInitialEvents=true",
					allowWatchBookmarks: true,
					sendInitialEvents:   &trueVal,
				},
				{
					name:                "allowWatchBookmarks=true, sendInitialEvents=false",
					allowWatchBookmarks: true,
					sendInitialEvents:   &falseVal,
				},
				{
					name:                "allowWatchBookmarks=false, sendInitialEvents=nil",
					allowWatchBookmarks: true,
				},
			}

			for _, scenario := range scenarios {
				t.Run(scenario.name, func(t *testing.T) {
					expectedWatchEvents := expectedPodEvents
					if scenario.allowWatchBookmarks && scenario.sendInitialEvents != nil && *scenario.sendInitialEvents {
						expectedWatchEvents = append(expectedWatchEvents, watch.Event{
							Type: watch.Bookmark,
							Object: &example.Pod{
								ObjectMeta: metav1.ObjectMeta{
									ResourceVersion: strconv.FormatUint(currentResourceVersion, 10),
									Annotations:     map[string]string{metav1.InitialEventsAnnotationKey: "true"},
								},
							},
						})
					}

					pred := storage.Everything
					pred.AllowWatchBookmarks = scenario.allowWatchBookmarks
					ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
					defer cancel()
					w, err := cacher.Watch(ctx, "/pods/ns", storage.ListOptions{ResourceVersion: "100", SendInitialEvents: scenario.sendInitialEvents, Predicate: pred, Recursive: true})
					if err != nil {
						t.Fatalf("Failed to create watch: %v", err)
					}
					storagetesting.ExpectWatchEventsExact(expectedWatchEvents).Check(t, w)
					storagetesting.TestCheckNoMoreResultsWithIgnoreFunc(t, w, nil)
				})
			}
		})
	}
}

func TestCacherSendsMultipleWatchBookmarks(t *testing.T) {
	for _, watchCacheStallResume := range []bool{true, false} {
		t.Run(fmt.Sprintf("WatchCacheStallResume=%v", watchCacheStallResume), func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.WatchCacheStallResume, watchCacheStallResume)
			testCacherSendsMultipleWatchBookmarks(t)
		})
	}
}

func testCacherSendsMultipleWatchBookmarks(t *testing.T) {
	backingStorage := &cachertesting.MockStorage{}
	cacher, _, err := newTestCacher(backingStorage)
	if err != nil {
		t.Fatalf("Couldn't create cacher: %v", err)
	}
	defer cacher.Stop()
	// Update bookmarkFrequency to speed up test.
	// Note that the frequency lower than 1s doesn't change much due to
	// resolution how frequency we recompute.
	cacher.bookmarkWatchers.bookmarkFrequency = time.Second

	pred := storage.Everything
	pred.AllowWatchBookmarks = true

	makePod := func(index int) *examplev1.Pod {
		return &examplev1.Pod{
			ObjectMeta: metav1.ObjectMeta{
				Name:            fmt.Sprintf("pod-%d", index),
				Namespace:       "ns",
				ResourceVersion: fmt.Sprintf("%v", 100+index),
			},
		}
	}

	// Create pod to initialize watch cache.
	if err := cacher.watchCache.Add(makePod(0)); err != nil {
		t.Fatalf("failed to add a pod: %v", err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	w, err := cacher.Watch(ctx, "/pods/ns", storage.ListOptions{ResourceVersion: "100", Predicate: pred, Recursive: true})
	if err != nil {
		t.Fatalf("Failed to create watch: %v", err)
	}

	// Create one more pod, to ensure that current RV is higher and thus
	// bookmarks will be delievere (events are delivered for RV higher
	// than the max from init events).
	if err := cacher.watchCache.Add(makePod(1)); err != nil {
		t.Fatalf("failed to add a pod: %v", err)
	}

	timeoutCh := time.After(5 * time.Second)
	lastObservedRV := uint64(0)
	// Ensure that a watcher gets two bookmarks.
	for observedBookmarks := 0; observedBookmarks < 2; {
		select {
		case event, ok := <-w.ResultChan():
			if !ok {
				t.Fatal("Unexpected closed")
			}
			rv, err := cacher.versioner.ObjectResourceVersion(event.Object)
			if err != nil {
				t.Errorf("failed to parse resource version from %#v: %v", event.Object, err)
			}
			if event.Type == watch.Bookmark {
				observedBookmarks++
				if rv < lastObservedRV {
					t.Errorf("Unexpected bookmark event resource version %v (last %v)", rv, lastObservedRV)
				}
			}
			lastObservedRV = rv
		case <-timeoutCh:
			t.Fatal("Unexpected timeout to receive bookmark events")
		}
	}
}

func TestDispatchingBookmarkEventsWithConcurrentStop(t *testing.T) {
	for _, watchCacheStallResume := range []bool{true, false} {
		t.Run(fmt.Sprintf("WatchCacheStallResume=%v", watchCacheStallResume), func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.WatchCacheStallResume, watchCacheStallResume)
			testDispatchingBookmarkEventsWithConcurrentStop(t)
		})
	}
}

func testDispatchingBookmarkEventsWithConcurrentStop(t *testing.T) {
	backingStorage := &cachertesting.MockStorage{}
	cacher, _, err := newTestCacher(backingStorage)
	if err != nil {
		t.Fatalf("Couldn't create cacher: %v", err)
	}
	defer cacher.Stop()

	// Ensure there is some budget for slowing down processing.
	cacher.dispatchTimeoutBudget.returnUnused(100 * time.Millisecond)

	resourceVersion := uint64(1000)
	err = cacher.watchCache.Add(&examplev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:            "pod-0",
			Namespace:       "ns",
			ResourceVersion: fmt.Sprintf("%v", resourceVersion),
		}})
	if err != nil {
		t.Fatalf("failed to add a pod: %v", err)
	}
	readyGeneration, _, err := cacher.ready.checkAndReadGeneration()
	if err != nil {
		t.Fatal(err)
	}

	for i := 0; i < 1000; i++ {
		pred := storage.Everything
		pred.AllowWatchBookmarks = true
		ctx, cancel := context.WithTimeout(context.Background(), time.Second)
		defer cancel()
		w, err := cacher.watch(ctx, "/pods/ns", 999, readyGeneration, storage.ListOptions{ResourceVersion: "999", Predicate: pred, Recursive: true})
		if err != nil {
			t.Fatalf("Failed to create watch: %v", err)
		}
		go w.process(ctx)
		bookmark := &watchCacheEvent{
			Type:            watch.Bookmark,
			ResourceVersion: uint64(i),
			Object:          cacher.newFunc(),
		}
		err = cacher.versioner.UpdateObject(bookmark.Object, bookmark.ResourceVersion)
		if err != nil {
			t.Fatalf("failure to update version of object (%d) %#v", bookmark.ResourceVersion, bookmark.Object)
		}

		wg := sync.WaitGroup{}
		wg.Add(2)
		go func() {
			cacher.processEvent(bookmark)
			wg.Done()
		}()

		go func() {
			w.Stop()
			wg.Done()
		}()

		done := make(chan struct{})
		go func() {
			for range w.ResultChan() {
			}
			close(done)
		}()

		select {
		case <-done:
		case <-time.After(time.Second):
			t.Fatal("receive result timeout")
		}
		w.Stop()
		wg.Wait()
	}
}

func TestBookmarksOnResourceVersionUpdates(t *testing.T) {
	for _, watchCacheStallResume := range []bool{true, false} {
		t.Run(fmt.Sprintf("WatchCacheStallResume=%v", watchCacheStallResume), func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.WatchCacheStallResume, watchCacheStallResume)
			testBookmarksOnResourceVersionUpdates(t)
		})
	}
}

func testBookmarksOnResourceVersionUpdates(t *testing.T) {
	backingStorage := &cachertesting.MockStorage{}
	cacher, _, err := newTestCacher(backingStorage)
	if err != nil {
		t.Fatalf("Couldn't create cacher: %v", err)
	}
	defer cacher.Stop()

	// Ensure that bookmarks are sent more frequently than every 1m.
	cacher.bookmarkWatchers = newTimeBucketWatchers(clock.RealClock{}, 2*time.Second)

	makePod := func(i int) *examplev1.Pod {
		return &examplev1.Pod{
			ObjectMeta: metav1.ObjectMeta{
				Name:            fmt.Sprintf("pod-%d", i),
				Namespace:       "ns",
				ResourceVersion: fmt.Sprintf("%d", i),
			},
		}
	}
	if err := cacher.watchCache.Add(makePod(1000)); err != nil {
		t.Errorf("error: %v", err)
	}

	pred := storage.Everything
	pred.AllowWatchBookmarks = true

	w, err := cacher.Watch(context.TODO(), "/pods/ns", storage.ListOptions{
		ResourceVersion: "1000",
		Predicate:       pred,
		Recursive:       true,
	})
	if err != nil {
		t.Fatalf("Failed to create watch: %v", err)
	}

	expectedRV := 2000

	var rcErr error

	wg := sync.WaitGroup{}
	wg.Add(1)
	go func() {
		defer wg.Done()
		for {
			event, ok := <-w.ResultChan()
			if !ok {
				rcErr = errors.New("Unexpected closed channel")
				return
			}
			rv, err := cacher.versioner.ObjectResourceVersion(event.Object)
			if err != nil {
				t.Errorf("failed to parse resource version from %#v: %v", event.Object, err)
			}
			if event.Type == watch.Bookmark && rv == uint64(expectedRV) {
				return
			}
		}
	}()

	// Simulate progress notify event.
	cacher.watchCache.UpdateResourceVersion(strconv.Itoa(expectedRV))

	wg.Wait()
	if rcErr != nil {
		t.Fatal(rcErr)
	}
}

type fakeTimeBudget struct{}

func (f *fakeTimeBudget) takeAvailable() time.Duration {
	return 2 * time.Second
}

func (f *fakeTimeBudget) returnUnused(_ time.Duration) {}

func TestStartingResourceVersion(t *testing.T) {
	backingStorage := &cachertesting.MockStorage{}
	cacher, _, err := newTestCacher(backingStorage)
	if err != nil {
		t.Fatalf("Couldn't create cacher: %v", err)
	}
	defer cacher.Stop()

	// Ensure there is some budget for slowing down processing.
	// We use the fakeTimeBudget to prevent this test from flaking under
	// the following conditions:
	// 1) in total we create 11 events that has to be processed by the watcher
	// 2) the size of the channels are set to 10 for the watcher
	// 3) if the test is cpu-starved and the internal goroutine is not picking
	//    up these events from the channel, after consuming the whole time
	//    budget (defaulted to 100ms) on waiting, we will simply close the watch,
	//    which will cause the test failure
	// Using fakeTimeBudget gives us always a budget to wait and have a test
	// pick up something from ResultCh in the meantime.
	//
	// The same can potentially happen in production, but in that case a watch
	// can be resumed by the client. This doesn't work in the case of this test,
	// because we explicitly want to test the behavior that object changes are
	// happening after the watch was initiated.
	cacher.dispatchTimeoutBudget = &fakeTimeBudget{}

	makePod := func(i int) *examplev1.Pod {
		return &examplev1.Pod{
			ObjectMeta: metav1.ObjectMeta{
				Name:            "foo",
				Namespace:       "ns",
				Labels:          map[string]string{"foo": strconv.Itoa(i)},
				ResourceVersion: fmt.Sprintf("%d", i),
			},
		}
	}

	if err := cacher.watchCache.Add(makePod(1000)); err != nil {
		t.Errorf("error: %v", err)
	}
	// Advance RV by 10.
	startVersion := uint64(1010)

	watcher, err := cacher.Watch(context.TODO(), "/pods/ns/foo", storage.ListOptions{ResourceVersion: strconv.FormatUint(startVersion, 10), Predicate: storage.Everything})
	if err != nil {
		t.Fatalf("Unexpected error: %v", err)
	}
	defer watcher.Stop()

	for i := 1; i <= 11; i++ {
		if err := cacher.watchCache.Update(makePod(1000 + i)); err != nil {
			t.Errorf("error: %v", err)
		}
	}

	e, ok := <-watcher.ResultChan()
	if !ok {
		t.Errorf("unexpectedly closed watch")
	}
	object := e.Object
	if co, ok := object.(runtime.CacheableObject); ok {
		object = co.GetObject()
	}
	pod := object.(*examplev1.Pod)
	podRV, err := cacher.versioner.ParseResourceVersion(pod.ResourceVersion)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// event should have at least rv + 1, since we're starting the watch at rv
	if podRV <= startVersion {
		t.Errorf("expected event with resourceVersion of at least %d, got %d", startVersion+1, podRV)
	}
}

func TestDispatchEventWillNotBeBlockedByTimedOutWatcher(t *testing.T) {
	for _, watchCacheStallResume := range []bool{true, false} {
		t.Run(fmt.Sprintf("WatchCacheStallResume=%v", watchCacheStallResume), func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.WatchCacheStallResume, watchCacheStallResume)
			testDispatchEventWillNotBeBlockedByTimedOutWatcher(t)
		})
	}
}

func testDispatchEventWillNotBeBlockedByTimedOutWatcher(t *testing.T) {
	backingStorage := &cachertesting.MockStorage{}
	cacher, _, err := newTestCacher(backingStorage)
	if err != nil {
		t.Fatalf("Couldn't create cacher: %v", err)
	}
	defer cacher.Stop()

	// Ensure there is some budget for slowing down processing.
	// We use the fakeTimeBudget to prevent this test from flaking under
	// the following conditions:
	// 1) the watch w1 is blocked, so we were consuming the whole budget once
	//    its buffer was filled in (10 items)
	// 2) the budget is refreshed once per second, so it basically wasn't
	//    happening in the test at all
	// 3) if the test was cpu-starved and we weren't able to consume events
	//    from w2 ResultCh it could have happened that its buffer was also
	//    filling in and given we no longer had timeBudget (consumed in (1))
	//    trying to put next item was simply breaking the watch
	// Using fakeTimeBudget gives us always a budget to wait and have a test
	// pick up something from ResultCh in the meantime.
	cacher.dispatchTimeoutBudget = &fakeTimeBudget{}

	makePod := func(i int) *examplev1.Pod {
		return &examplev1.Pod{
			ObjectMeta: metav1.ObjectMeta{
				Name:            fmt.Sprintf("pod-%d", 1000+i),
				Namespace:       "ns",
				ResourceVersion: fmt.Sprintf("%d", 1000+i),
			},
		}
	}
	if err := cacher.watchCache.Add(makePod(0)); err != nil {
		t.Errorf("error: %v", err)
	}

	totalPods := 50

	createWatch := func() watch.Interface {
		initSignal := utilflowcontrol.NewInitializationSignal()
		ctx := utilflowcontrol.WithInitializationSignal(context.Background(), initSignal)
		w, err := cacher.Watch(ctx, "/pods/ns", storage.ListOptions{ResourceVersion: "999", Predicate: storage.Everything, Recursive: true})
		if err != nil {
			t.Fatalf("Failed to create watch: %v", err)
		}
		initSignal.Wait()
		return w
	}

	// Create watcher that will be blocked.
	w1 := createWatch()
	defer w1.Stop()

	// Create fast watcher and ensure it will get all objects.
	w2 := createWatch()
	defer w2.Stop()

	// Now push a ton of object to cache.
	for i := 1; i < totalPods; i++ {
		cacher.watchCache.Add(makePod(i))
	}

	shouldContinue := true
	eventsCount := 0
	for shouldContinue {
		select {
		case event, ok := <-w2.ResultChan():
			if !ok {
				shouldContinue = false
				break
			}
			if event.Type == watch.Added {
				eventsCount++
				if eventsCount == totalPods {
					shouldContinue = false
				}
			}
		case <-time.After(wait.ForeverTestTimeout):
			shouldContinue = false
			w2.Stop()
		}
	}
	if eventsCount != totalPods {
		t.Errorf("watcher is blocked by slower one (count: %d)", eventsCount)
	}
}

func verifyEvents(t *testing.T, w watch.Interface, events []watch.Event, strictOrder bool) {
	_, _, line, _ := goruntime.Caller(1)
	actualEvents := make([]watch.Event, len(events))
	for idx := range events {
		select {
		case event := <-w.ResultChan():
			actualEvents[idx] = event
		case <-time.After(wait.ForeverTestTimeout):
			t.Logf("(called from line %d)", line)
			t.Errorf("Timed out waiting for an event")
		}
	}
	validateEvents := func(expected, actual watch.Event) (bool, []string) {
		errors := []string{}
		if e, a := expected.Type, actual.Type; e != a {
			errors = append(errors, fmt.Sprintf("Expected: %s, got: %s", e, a))
		}
		actualObject := actual.Object
		if co, ok := actualObject.(runtime.CacheableObject); ok {
			actualObject = co.GetObject()
		}
		if e, a := expected.Object, actualObject; !apiequality.Semantic.DeepEqual(e, a) {
			errors = append(errors, fmt.Sprintf("Expected: %#v, got: %#v", e, a))
		}
		return len(errors) == 0, errors
	}

	if len(events) != len(actualEvents) {
		t.Fatalf("unexpected number of events: %d, expected: %d, acutalEvents: %#v, expectedEvents:%#v", len(actualEvents), len(events), actualEvents, events)
	}

	if strictOrder {
		for idx, expectedEvent := range events {
			valid, errors := validateEvents(expectedEvent, actualEvents[idx])
			if !valid {
				t.Logf("(called from line %d)", line)
				for _, err := range errors {
					t.Error(err)
				}
			}
		}
	}
	for _, expectedEvent := range events {
		validated := false
		for _, actualEvent := range actualEvents {
			if validated, _ = validateEvents(expectedEvent, actualEvent); validated {
				break
			}
		}
		if !validated {
			t.Fatalf("Expected: %#v but didn't find", expectedEvent)
		}
	}
}

func TestCachingDeleteEvents(t *testing.T) {
	for _, watchCacheStallResume := range []bool{true, false} {
		t.Run(fmt.Sprintf("WatchCacheStallResume=%v", watchCacheStallResume), func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.WatchCacheStallResume, watchCacheStallResume)
			testCachingDeleteEvents(t)
		})
	}
}

func testCachingDeleteEvents(t *testing.T) {
	backingStorage := &cachertesting.MockStorage{}
	cacher, _, err := newTestCacher(backingStorage)
	if err != nil {
		t.Fatalf("Couldn't create cacher: %v", err)
	}
	defer cacher.Stop()

	fooPredicate := storage.SelectionPredicate{
		Label: labels.SelectorFromSet(map[string]string{"foo": "true"}),
		Field: fields.Everything(),
	}
	barPredicate := storage.SelectionPredicate{
		Label: labels.SelectorFromSet(map[string]string{"bar": "true"}),
		Field: fields.Everything(),
	}

	createWatch := func(pred storage.SelectionPredicate) watch.Interface {
		initSignal := utilflowcontrol.NewInitializationSignal()
		ctx := utilflowcontrol.WithInitializationSignal(context.Background(), initSignal)
		w, err := cacher.Watch(ctx, "/pods/ns", storage.ListOptions{ResourceVersion: "999", Predicate: pred, Recursive: true})
		if err != nil {
			t.Fatalf("Failed to create watch: %v", err)
		}
		initSignal.Wait()
		return w
	}

	allEventsWatcher := createWatch(storage.Everything)
	defer allEventsWatcher.Stop()
	fooEventsWatcher := createWatch(fooPredicate)
	defer fooEventsWatcher.Stop()
	barEventsWatcher := createWatch(barPredicate)
	defer barEventsWatcher.Stop()

	makePod := func(labels map[string]string, rv string) *examplev1.Pod {
		return &examplev1.Pod{
			ObjectMeta: metav1.ObjectMeta{
				Name:            "pod",
				Namespace:       "ns",
				Labels:          labels,
				ResourceVersion: rv,
			},
		}
	}
	pod1 := makePod(map[string]string{"foo": "true", "bar": "true"}, "1001")
	pod2 := makePod(map[string]string{"foo": "true"}, "1002")
	pod3 := makePod(map[string]string{}, "1003")
	pod4 := makePod(map[string]string{}, "1004")
	pod1DeletedAt2 := pod1.DeepCopyObject().(*examplev1.Pod)
	pod1DeletedAt2.ResourceVersion = "1002"
	pod2DeletedAt3 := pod2.DeepCopyObject().(*examplev1.Pod)
	pod2DeletedAt3.ResourceVersion = "1003"

	allEvents := []watch.Event{
		{Type: watch.Added, Object: pod1.DeepCopy()},
		{Type: watch.Modified, Object: pod2.DeepCopy()},
		{Type: watch.Modified, Object: pod3.DeepCopy()},
		{Type: watch.Deleted, Object: pod4.DeepCopy()},
	}
	fooEvents := []watch.Event{
		{Type: watch.Added, Object: pod1.DeepCopy()},
		{Type: watch.Modified, Object: pod2.DeepCopy()},
		{Type: watch.Deleted, Object: pod2DeletedAt3.DeepCopy()},
	}
	barEvents := []watch.Event{
		{Type: watch.Added, Object: pod1.DeepCopy()},
		{Type: watch.Deleted, Object: pod1DeletedAt2.DeepCopy()},
	}

	cacher.watchCache.Add(pod1)
	cacher.watchCache.Update(pod2)
	cacher.watchCache.Update(pod3)
	cacher.watchCache.Delete(pod4)

	verifyEvents(t, allEventsWatcher, allEvents, true)
	verifyEvents(t, fooEventsWatcher, fooEvents, true)
	verifyEvents(t, barEventsWatcher, barEvents, true)
}

func testCachingObjects(t *testing.T, watchersCount int) {
	backingStorage := &cachertesting.MockStorage{}
	cacher, _, err := newTestCacher(backingStorage)
	if err != nil {
		t.Fatalf("Couldn't create cacher: %v", err)
	}
	defer cacher.Stop()

	dispatchedEvents := []*watchCacheEvent{}
	cacher.watchCache.config.eventHandler = func(event *watchCacheEvent) {
		dispatchedEvents = append(dispatchedEvents, event)
		cacher.processEvent(event)
	}

	watchers := make([]watch.Interface, 0, watchersCount)
	for i := 0; i < watchersCount; i++ {
		initSignal := utilflowcontrol.NewInitializationSignal()
		ctx := utilflowcontrol.WithInitializationSignal(context.Background(), initSignal)
		w, err := cacher.Watch(ctx, "/pods/ns", storage.ListOptions{ResourceVersion: "1000", Predicate: storage.Everything, Recursive: true})
		if err != nil {
			t.Fatalf("Failed to create watch: %v", err)
		}
		defer w.Stop()
		initSignal.Wait()
		watchers = append(watchers, w)
	}

	makePod := func(name, rv string) *examplev1.Pod {
		return &examplev1.Pod{
			ObjectMeta: metav1.ObjectMeta{
				Name:            name,
				Namespace:       "ns",
				ResourceVersion: rv,
			},
		}
	}
	pod1 := makePod("pod", "1001")
	pod2 := makePod("pod", "1002")
	pod3 := makePod("pod", "1003")

	cacher.watchCache.Add(pod1)
	cacher.watchCache.Update(pod2)
	cacher.watchCache.Delete(pod3)

	// At this point, we already have dispatchedEvents fully propagated.

	verifyEvents := func(w watch.Interface) {
		var event watch.Event
		for index := range dispatchedEvents {
			select {
			case event = <-w.ResultChan():
			case <-time.After(wait.ForeverTestTimeout):
				t.Fatalf("timeout watiching for the event")
			}

			var object runtime.Object
			if _, ok := event.Object.(runtime.CacheableObject); !ok {
				t.Fatalf("Object in %s event should support caching: %#v", event.Type, event.Object)
			}
			object = event.Object.(runtime.CacheableObject).GetObject()

			if event.Type == watch.Deleted {
				resourceVersion, err := cacher.versioner.ObjectResourceVersion(cacher.watchCache.history.cache[index].PrevObject)
				if err != nil {
					t.Fatalf("Failed to parse resource version: %v", err)
				}
				updateResourceVersion(object, cacher.versioner, resourceVersion)
			}

			var e runtime.Object
			switch event.Type {
			case watch.Added, watch.Modified:
				e = cacher.watchCache.history.cache[index].Object
			case watch.Deleted:
				e = cacher.watchCache.history.cache[index].PrevObject
			default:
				t.Errorf("unexpected watch event: %#v", event)
			}
			if a := object; !reflect.DeepEqual(a, e) {
				t.Errorf("event object messed up for %s: %#v, expected: %#v", event.Type, a, e)
			}
		}
	}

	for i := range watchers {
		verifyEvents(watchers[i])
	}
}

func TestCachingObjects(t *testing.T) {
	for _, watchCacheStallResume := range []bool{true, false} {
		t.Run(fmt.Sprintf("WatchCacheStallResume=%v", watchCacheStallResume), func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.WatchCacheStallResume, watchCacheStallResume)
			t.Run("single watcher", func(t *testing.T) { testCachingObjects(t, 1) })
			t.Run("many watcher", func(t *testing.T) { testCachingObjects(t, 3) })
		})
	}
}

func TestCacheIntervalInvalidationStopsWatch(t *testing.T) {
	backingStorage := &cachertesting.MockStorage{}
	cacher, _, err := newTestCacher(backingStorage)
	if err != nil {
		t.Fatalf("Couldn't create cacher: %v", err)
	}
	defer cacher.Stop()

	// Ensure there is enough budget for slow processing since
	// the entire watch cache is going to be served through the
	// interval and events won't be popped from the cacheWatcher's
	// input channel until much later.
	cacher.dispatchTimeoutBudget.returnUnused(100 * time.Millisecond)

	// We define a custom index validator such that the interval is
	// able to serve the first bufferSize elements successfully, but
	// on trying to fill it's buffer again, the indexValidator simulates
	// an invalidation leading to the watch being closed and the number
	// of events we actually process to be bufferSize, each event of
	// type watch.Added.
	valid := true
	invalidateCacheInterval := func() {
		valid = false
	}
	once := sync.Once{}
	indexValidator := func(index int) bool {
		isValid := valid && (index >= cacher.watchCache.history.startIndex)
		once.Do(invalidateCacheInterval)
		return isValid
	}
	cacher.watchCache.config.indexValidator = indexValidator

	makePod := func(i int) *examplev1.Pod {
		return &examplev1.Pod{
			ObjectMeta: metav1.ObjectMeta{
				Name:            fmt.Sprintf("pod-%d", 1000+i),
				Namespace:       "ns",
				ResourceVersion: fmt.Sprintf("%d", 1000+i),
			},
		}
	}

	// 250 is arbitrary, point is to have enough elements such that
	// it generates more than bufferSize number of events allowing
	// us to simulate the invalidation of the cache interval.
	totalPods := 250
	for i := 0; i < totalPods; i++ {
		err := cacher.watchCache.Add(makePod(i))
		if err != nil {
			t.Errorf("error: %v", err)
		}
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	w, err := cacher.Watch(ctx, "/pods/ns", storage.ListOptions{
		ResourceVersion: "999",
		Predicate:       storage.Everything,
		Recursive:       true,
	})
	if err != nil {
		t.Fatalf("Failed to create watch: %v", err)
	}
	defer w.Stop()

	received := 0
	resChan := w.ResultChan()
	for event := range resChan {
		received++
		t.Logf("event type: %v, events received so far: %d", event.Type, received)
		if event.Type != watch.Added {
			t.Errorf("unexpected event type, expected: %s, got: %s, event: %v", watch.Added, event.Type, event)
		}
	}
	// Since the watch is stopped after the interval is invalidated,
	// we should have processed exactly bufferSize number of elements.
	if received != bufferSize {
		t.Errorf("unexpected number of events received, expected: %d, got: %d", bufferSize+1, received)
	}
}

func TestWaitUntilWatchCacheFreshAndForceAllEvents(t *testing.T) {
	featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
		features.WatchList: true,
	})
	cachertesting.ForceRequestWatchProgressSupport(t)

	scenarios := []struct {
		name               string
		opts               storage.ListOptions
		backingStorage     *cachertesting.MockStorage
		verifyBackingStore func(t *testing.T, s *cachertesting.MockStorage)
	}{
		{
			name: "allowWatchBookmarks=true, sendInitialEvents=true, RV=105",
			opts: storage.ListOptions{
				Predicate: func() storage.SelectionPredicate {
					p := storage.Everything
					p.AllowWatchBookmarks = true
					return p
				}(),
				SendInitialEvents: ptr.To(true),
				ResourceVersion:   "105",
				Recursive:         true,
			},
			verifyBackingStore: func(t *testing.T, s *cachertesting.MockStorage) {
				require.NotEqual(t, 0, s.GetRequestWatchProgressCounter(), "expected store.RequestWatchProgressCounter to be > 0. It looks like watch progress wasn't requested!")
			},
		},

		{
			name: "legacy: allowWatchBookmarks=false, sendInitialEvents=true, RV=unset",
			opts: storage.ListOptions{
				Predicate: func() storage.SelectionPredicate {
					p := storage.Everything
					p.AllowWatchBookmarks = false
					return p
				}(),
				SendInitialEvents: ptr.To(true),
				Recursive:         true,
			},
			backingStorage: func() *cachertesting.MockStorage {
				hasBeenPrimed := false
				s := &cachertesting.MockStorage{}
				s.GetListFn = func(_ context.Context, key string, opts storage.ListOptions, listObj runtime.Object) error {
					listAccessor, err := meta.ListAccessor(listObj)
					if err != nil {
						return err
					}
					// the first call to this function
					// primes the cacher
					if !hasBeenPrimed {
						listAccessor.SetResourceVersion("100")
						hasBeenPrimed = true
						return nil
					}
					listAccessor.SetResourceVersion("105")
					return nil
				}
				s.GetRVFn = func(_ context.Context) (uint64, error) {
					// the first call to this function
					// primes the cacher
					if !hasBeenPrimed {
						hasBeenPrimed = true
						return 100, nil
					}
					return 105, nil
				}
				return s
			}(),
			verifyBackingStore: func(t *testing.T, s *cachertesting.MockStorage) {
				require.NotEqual(t, 0, s.GetRequestWatchProgressCounter(), "expected store.RequestWatchProgressCounter to be > 0. It looks like watch progress wasn't requested!")
			},
		},

		{
			name: "allowWatchBookmarks=true, sendInitialEvents=true, RV=unset",
			opts: storage.ListOptions{
				Predicate: func() storage.SelectionPredicate {
					p := storage.Everything
					p.AllowWatchBookmarks = true
					return p
				}(),
				SendInitialEvents: ptr.To(true),
				Recursive:         true,
			},
			backingStorage: func() *cachertesting.MockStorage {
				hasBeenPrimed := false
				s := &cachertesting.MockStorage{}
				s.GetListFn = func(_ context.Context, key string, opts storage.ListOptions, listObj runtime.Object) error {
					listAccessor, err := meta.ListAccessor(listObj)
					if err != nil {
						return err
					}
					// the first call to this function
					// primes the cacher
					if !hasBeenPrimed {
						listAccessor.SetResourceVersion("100")
						hasBeenPrimed = true
						return nil
					}
					listAccessor.SetResourceVersion("105")
					return nil
				}
				s.GetRVFn = func(_ context.Context) (uint64, error) {
					// the first call to this function
					// primes the cacher
					if !hasBeenPrimed {
						hasBeenPrimed = true
						return 100, nil
					}
					return 105, nil
				}
				return s
			}(),
			verifyBackingStore: func(t *testing.T, s *cachertesting.MockStorage) {
				require.NotEqual(t, 0, s.GetRequestWatchProgressCounter(), "expected store.RequestWatchProgressCounter to be > 0. It looks like watch progress wasn't requested!")
			},
		},
	}

	for _, scenario := range scenarios {
		t.Run(scenario.name, func(t *testing.T) {
			t.Parallel()
			var backingStorage *cachertesting.MockStorage
			if scenario.backingStorage != nil {
				backingStorage = scenario.backingStorage
			} else {
				backingStorage = &cachertesting.MockStorage{}
			}
			cacher, _, err := newTestCacher(backingStorage)
			if err != nil {
				t.Fatalf("Couldn't create cacher: %v", err)
			}
			defer cacher.Stop()

			w, err := cacher.Watch(context.Background(), "/pods/ns", scenario.opts)
			require.NoError(t, err, "failed to create watch: %v")
			defer w.Stop()
			var expectedErr *apierrors.StatusError
			if !errors.As(storage.NewTooLargeResourceVersionError(105, 100, resourceVersionTooHighRetrySeconds), &expectedErr) {
				t.Fatalf("Unable to convert NewTooLargeResourceVersionError to apierrors.StatusError")
			}
			verifyEvents(t, w, []watch.Event{
				{
					Type: watch.Error,
					Object: &metav1.Status{
						Status:  metav1.StatusFailure,
						Message: expectedErr.Error(),
						Details: expectedErr.ErrStatus.Details,
						Reason:  metav1.StatusReasonTimeout,
						Code:    504,
					},
				},
			}, true)

			go func(t *testing.T) {
				err := cacher.watchCache.Add(makeTestPodDetails("pod1", 105, "node1", map[string]string{"label": "value1"}))
				if err != nil {
					t.Errorf("failed adding a pod to the watchCache %v", err)
				}
			}(t)
			w, err = cacher.Watch(context.Background(), "/pods/ns", scenario.opts)
			require.NoError(t, err, "failed to create watch: %v")
			defer w.Stop()
			verifyEvents(t, w, []watch.Event{
				{
					Type:   watch.Added,
					Object: makeTestPodDetails("pod1", 105, "node1", map[string]string{"label": "value1"}),
				},
			}, true)
			if scenario.verifyBackingStore != nil {
				scenario.verifyBackingStore(t, backingStorage)
			}
		})
	}
}

func BenchmarkCacher_GetList(b *testing.B) {
	testCases := []struct {
		totalObjectNum  int
		expectObjectNum int
	}{
		{
			totalObjectNum:  5000,
			expectObjectNum: 50,
		},
		{
			totalObjectNum:  5000,
			expectObjectNum: 500,
		},
		{
			totalObjectNum:  5000,
			expectObjectNum: 1000,
		},
		{
			totalObjectNum:  5000,
			expectObjectNum: 2500,
		},
		{
			totalObjectNum:  5000,
			expectObjectNum: 5000,
		},
	}
	for _, tc := range testCases {
		b.Run(
			fmt.Sprintf("totalObjectNum=%d, expectObjectNum=%d", tc.totalObjectNum, tc.expectObjectNum),
			func(b *testing.B) {
				// create sample pods
				fakePods := make([]example.Pod, tc.totalObjectNum, tc.totalObjectNum)
				for i := range fakePods {
					fakePods[i].Namespace = "default"
					fakePods[i].Name = fmt.Sprintf("pod-%d", i)
					fakePods[i].ResourceVersion = strconv.Itoa(i)
					if i%(tc.totalObjectNum/tc.expectObjectNum) == 0 {
						fakePods[i].Spec.NodeName = "node-0"
					}
					data := make([]byte, 1024*2, 1024*2) // 2k labels
					rand.Read(data)
					fakePods[i].Spec.NodeSelector = map[string]string{
						"key": string(data),
					}
				}

				// build test cacher
				delegator := newDelegatorWithPods(b, fakePods)

				// prepare result and pred
				parsedField, err := fields.ParseSelector("spec.nodeName=node-0")
				if err != nil {
					b.Fatalf("parse selector: %v", err)
				}
				pred := storage.SelectionPredicate{
					Label: labels.Everything(),
					Field: parsedField,
				}

				// now we start benchmarking
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					result := &example.PodList{}
					err = delegator.GetList(context.TODO(), "/pods/", storage.ListOptions{
						Predicate:       pred,
						Recursive:       true,
						ResourceVersion: "12345",
					}, result)
					if err != nil {
						b.Fatalf("GetList cache: %v", err)
					}
					if len(result.Items) != tc.expectObjectNum {
						b.Fatalf("expect %d but got %d", tc.expectObjectNum, len(result.Items))
					}
				}
			})
	}
}

func benchmarkPods(n int) []example.Pod {
	pods := make([]example.Pod, n)
	for i := range pods {
		pods[i].Namespace = "default"
		pods[i].Name = fmt.Sprintf("pod-%d", i)
		pods[i].ResourceVersion = strconv.Itoa(i)
		// Give each pod ~2KB of unique payload so the benchmark operates on
		// realistically sized objects.
		data := make([]byte, 1024*2)
		rand.Read(data)
		pods[i].Spec.NodeSelector = map[string]string{
			"key": string(data),
		}
	}
	return pods
}

func newDelegatorWithPods(tb testing.TB, pods []example.Pod) *CacheDelegator {
	store := &cachertesting.MockStorage{
		GetListFn: func(_ context.Context, _ string, _ storage.ListOptions, listObj runtime.Object) error {
			podList := listObj.(*example.PodList)
			podList.ListMeta = metav1.ListMeta{ResourceVersion: "12345"}
			podList.Items = pods
			return nil
		},
		GetRVFn: func(_ context.Context) (uint64, error) { return 12345, nil },
	}
	cacher, _, err := newTestCacher(store)
	if err != nil {
		tb.Fatalf("new cacher: %v", err)
	}
	tb.Cleanup(cacher.Stop)
	delegator := NewCacheDelegator(cacher, store)
	tb.Cleanup(delegator.Stop)
	return delegator
}

func BenchmarkCacher_GetList_AllPods(b *testing.B) {
	totalObjectNum := 10_000
	delegator := newDelegatorWithPods(b, benchmarkPods(totalObjectNum))

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		result := &example.PodList{}
		err := delegator.GetList(context.TODO(), "/pods/", storage.ListOptions{
			Predicate:       storage.Everything,
			Recursive:       true,
			ResourceVersion: "12345",
		}, result)
		if err != nil {
			b.Fatalf("GetList cache: %v", err)
		}
		if len(result.Items) != totalObjectNum {
			b.Fatalf("expect %d but got %d", totalObjectNum, len(result.Items))
		}
	}
}

// TestWatchListIsSynchronisedWhenNoEventsFromStoreReceived makes sure that
// a bookmark event will be delivered even if the cacher has not received an event.
func TestWatchListIsSynchronisedWhenNoEventsFromStoreReceived(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.WatchList, true)
	backingStorage := &cachertesting.MockStorage{}
	cacher, _, err := newTestCacher(backingStorage)
	require.NoError(t, err, "failed to create cacher")
	defer cacher.Stop()

	pred := storage.Everything
	pred.AllowWatchBookmarks = true
	opts := storage.ListOptions{
		Predicate:         pred,
		SendInitialEvents: ptr.To(true),
		Recursive:         true,
	}
	w, err := cacher.Watch(context.Background(), "/pods/ns", opts)
	require.NoError(t, err, "failed to create watch: %v")
	defer w.Stop()

	verifyEvents(t, w, []watch.Event{
		{Type: watch.Bookmark, Object: &example.Pod{
			ObjectMeta: metav1.ObjectMeta{
				ResourceVersion: "100",
				Annotations:     map[string]string{metav1.InitialEventsAnnotationKey: "true"},
			},
		}},
	}, true)
}

func TestStartDispatchingSelectsWatchers(t *testing.T) {
	nodeNameTrigger := &indexedTriggerFunc{
		indexName:   "spec.nodeName",
		indexerFunc: func(obj runtime.Object) string { return obj.(*example.Pod).Spec.NodeName },
	}
	podOnNode := func(nodeName string) *example.Pod {
		return &example.Pod{Spec: example.PodSpec{NodeName: nodeName}}
	}

	scenarios := []struct {
		name           string
		indexedTrigger *indexedTriggerFunc
		event          *watchCacheEvent
		expected       []string
	}{
		{
			name:           "namespaced object, trigger value unchanged",
			indexedTrigger: nodeNameTrigger,
			event: &watchCacheEvent{
				Type:       watch.Modified,
				Object:     podOnNode("node-a"),
				PrevObject: podOnNode("node-a"),
				ObjFields:  fields.Set{"metadata.namespace": "ns", "metadata.name": "pod"},
			},
			expected: []string{"ns/pod", "ns/", "/pod", "/", "node-a"},
		},
		{
			name:           "namespaced object, trigger value changed",
			indexedTrigger: nodeNameTrigger,
			event: &watchCacheEvent{
				Type:       watch.Modified,
				Object:     podOnNode("node-a"),
				PrevObject: podOnNode("node-b"),
				ObjFields:  fields.Set{"metadata.namespace": "ns", "metadata.name": "pod"},
			},
			expected: []string{"ns/pod", "ns/", "/pod", "/", "node-a", "node-b"},
		},
		{
			name:           "cluster-scoped object",
			indexedTrigger: nodeNameTrigger,
			event: &watchCacheEvent{
				Type:      watch.Added,
				Object:    podOnNode("node-c"),
				ObjFields: fields.Set{"metadata.name": "pod"},
			},
			expected: []string{"/pod", "/", "node-c"},
		},
		{
			name:           "no name field",
			indexedTrigger: nodeNameTrigger,
			event: &watchCacheEvent{
				Type:      watch.Added,
				Object:    podOnNode("node-without-watcher"),
				ObjFields: fields.Set{"metadata.namespace": "ns"},
			},
			expected: []string{"ns/", "/"},
		},
		{
			name: "trigger not supported",
			event: &watchCacheEvent{
				Type:      watch.Added,
				Object:    podOnNode("node-a"),
				ObjFields: fields.Set{"metadata.namespace": "ns", "metadata.name": "pod"},
			},
			expected: []string{"ns/pod", "ns/", "/pod", "/", "node-a", "node-b", "node-c"},
		},
	}
	for _, scenario := range scenarios {
		t.Run(scenario.name, func(t *testing.T) {
			cacher := &Cacher{
				indexedTrigger: scenario.indexedTrigger,
				watchers: indexedWatchers{
					scopeWatchers: map[namespacedName]watchersMap{},
					indexWatchers: map[string]watchersMap{},
				},
			}
			// Two watchers per key, so the test catches a key that yields only one of its watchers.
			number := 0
			for _, scope := range []namespacedName{
				{namespace: "ns", name: "pod"}, {namespace: "ns"}, {name: "pod"}, {},
				{namespace: "other-ns", name: "pod"}, {namespace: "ns", name: "other-pod"}, {namespace: "other-ns"}, {name: "other-pod"},
			} {
				for range 2 {
					cacher.watchers.addWatcher(&cacheWatcher{id: number, identifier: scope.namespace + "/" + scope.name, selector: watchSelector{scope: scope}})
					number++
				}
			}
			for _, value := range []string{"node-a", "node-b", "node-c"} {
				for range 2 {
					cacher.watchers.addWatcher(&cacheWatcher{id: number, identifier: value, selector: watchSelector{indexValue: &value}})
					number++
				}
			}

			cacher.startDispatching(scenario.event)
			defer cacher.finishDispatching()

			var selected []string
			for _, w := range cacher.watchersBuffer {
				selected = append(selected, w.identifier)
			}
			require.ElementsMatch(t, slices.Concat(scenario.expected, scenario.expected), selected)

			triggerValues, triggerSupported := cacher.triggerValuesThreadUnsafe(scenario.event)
			count := 0
			for range cacher.watchers.allMatchingWatchers(scenario.event.ObjFields["metadata.namespace"], scenario.event.ObjFields["metadata.name"], triggerValues, triggerSupported) {
				count++
				break
			}
			require.Equal(t, 1, count)
		})
	}
}

func TestForEachSelectionKey(t *testing.T) {
	scenarios := []struct {
		name             string
		namespace        string
		objName          string
		triggerValues    []string
		triggerSupported bool
		expected         []string
	}{
		{
			name:             "namespace and name",
			namespace:        "ns",
			objName:          "pod",
			triggerValues:    []string{"node-a"},
			triggerSupported: true,
			expected:         []string{"scope ns/pod", "scope ns/", "scope /pod", "scope /", "index value node-a"},
		},
		{
			name:             "namespace only",
			namespace:        "ns",
			triggerValues:    []string{"node-a"},
			triggerSupported: true,
			expected:         []string{"scope ns/", "scope /", "index value node-a"},
		},
		{
			name:             "name only",
			objName:          "pod",
			triggerValues:    []string{"node-a"},
			triggerSupported: true,
			expected:         []string{"scope /pod", "scope /", "index value node-a"},
		},
		{
			name:             "neither namespace nor name",
			triggerSupported: true,
			expected:         []string{"scope /"},
		},
		{
			name:             "trigger value changed",
			namespace:        "ns",
			objName:          "pod",
			triggerValues:    []string{"node-a", "node-b"},
			triggerSupported: true,
			expected:         []string{"scope ns/pod", "scope ns/", "scope /pod", "scope /", "index value node-a", "index value node-b"},
		},
		{
			// The fan-out ignores trigger values, if any.
			name:          "trigger not supported",
			namespace:     "ns",
			objName:       "pod",
			triggerValues: []string{"node-a"},
			expected:      []string{"scope ns/pod", "scope ns/", "scope /pod", "scope /", "all index values"},
		},
	}
	for _, scenario := range scenarios {
		t.Run(scenario.name, func(t *testing.T) {
			var calls []string
			forEachSelectionKey(scenario.namespace, scenario.objName, scenario.triggerValues, scenario.triggerSupported,
				func(scope namespacedName) { calls = append(calls, "scope "+scope.namespace+"/"+scope.name) },
				func(indexValue string) { calls = append(calls, "index value "+indexValue) },
				func() { calls = append(calls, "all index values") })
			require.Equal(t, scenario.expected, calls)
		})
	}
}

func TestForgetWatcher(t *testing.T) {
	backingStorage := &cachertesting.MockStorage{}
	cacher, _, err := newTestCacher(backingStorage)
	require.NoError(t, err)
	defer cacher.Stop()

	assertCacherInternalState := func(expectedWatchersCounter, expectedValueWatchersCounter int) {
		cacher.Lock()
		defer cacher.Unlock()

		require.Len(t, cacher.watchers.scopeWatchers, expectedWatchersCounter)
		require.Len(t, cacher.watchers.indexWatchers, expectedValueWatchersCounter)
	}
	assertCacherInternalState(0, 0)

	var forgetWatcherFn func(bool)
	var forgetCounter int
	forgetWatcherWrapped := func(drainWatcher bool) {
		forgetCounter++
		forgetWatcherFn(drainWatcher)
	}
	w := newCacheWatcher(
		0,
		filterAny,
		nil,
		storage.APIObjectVersioner{},
		testingclock.NewFakeClock(time.Now()).Now().Add(2*time.Minute),
		true,
		schema.GroupResource{Resource: "pods"},
		metrics.NewNoopWatcherMetricsObservers(),
		testingclock.NewFakeClock(time.Now()),
		"1",
		watchSelector{},
		0,
		nil,
	)
	forgetWatcherFn = forgetWatcher(cacher, w)
	addWatcher := func(w *cacheWatcher) {
		cacher.Lock()
		defer cacher.Unlock()

		cacher.watchers.addWatcher(w)
	}

	addWatcher(w)
	assertCacherInternalState(1, 0)

	forgetWatcherWrapped(false)
	assertCacherInternalState(0, 0)
	require.Equal(t, 1, forgetCounter)

	forgetWatcherWrapped(false)
	assertCacherInternalState(0, 0)
	require.Equal(t, 2, forgetCounter)
}

// stopDuringDispatchBudget calls stop when dispatchEvent takes its time budget:
// the dispatch has started and a watcher is blocked on a full input channel.
// It grants no time, so the dispatch closes the blocked watcher right after
// stop. It closes done when the dispatch returns the budget, which is after
// that close. It serves one blocked dispatch.
type stopDuringDispatchBudget struct {
	stop func()
	done chan struct{}
}

func (b *stopDuringDispatchBudget) takeAvailable() time.Duration {
	b.stop()
	return 0
}

func (b *stopDuringDispatchBudget) returnUnused(_ time.Duration) {
	close(b.done)
}

// TestWatchListStopDuringDispatch verifies that the watcher goroutine ends.
// A watch-list watcher has received its initial-events-end bookmark but not
// sent it, because the client does not read. A dispatch blocks on the
// watcher, the watcher may be stopped, and the dispatch then closes the watcher
// for unresponsiveness in draining mode. A stop must stay final. After a client
// Stop, a draining close would leave the watcher goroutine waiting forever to
// send to a client that is gone.
func TestWatchListStopDuringDispatch(t *testing.T) {
	// Exercises dispatchTimeoutBudget, which is unused when WatchCacheStallResume is enabled.
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.WatchCacheStallResume, false)
	cachertesting.ForceRequestWatchProgressSupport(t)
	// Only this goroutine counts. Etcd clients of earlier tests can start
	// goroutines at any time, so goleak may report those as well.
	const watcherGoroutine = "cacher.(*cacheWatcher).process"

	scenarios := []struct {
		name   string
		stop   func(cacher *Cacher, w watch.Interface)
		drains bool
	}{
		{
			name: "client Stop",
			stop: func(_ *Cacher, w watch.Interface) { w.Stop() },
		},
		{
			// It asks for an immediate stop, which must not become a drain.
			name: "terminateAllWatchers",
			stop: func(cacher *Cacher, _ watch.Interface) { cacher.terminateAllWatchers() },
		},
		{
			// Nothing stops the watcher, so the dispatch closes it in draining
			// mode and the client still gets the bookmark.
			name:   "no stop",
			stop:   func(_ *Cacher, _ watch.Interface) {},
			drains: true,
		},
	}
	for _, scenario := range scenarios {
		t.Run(scenario.name, func(t *testing.T) {
			ignoreRunning := goleak.IgnoreCurrent()

			makePod := func(rv int) *example.Pod {
				return &example.Pod{ObjectMeta: metav1.ObjectMeta{
					Name:            fmt.Sprintf("pod-%d", rv),
					Namespace:       "ns",
					ResourceVersion: strconv.Itoa(rv),
				}}
			}
			// More initial events than the result channel holds block the
			// watcher goroutine before it reads its input channel.
			const initialEvents = minWatchChanSize + 2
			backingStorage := &cachertesting.MockStorage{
				GetListFn: func(_ context.Context, _ string, _ storage.ListOptions, listObj runtime.Object) error {
					podList := listObj.(*example.PodList)
					podList.ListMeta = metav1.ListMeta{ResourceVersion: "100"}
					for rv := 1; rv <= initialEvents; rv++ {
						podList.Items = append(podList.Items, *makePod(rv))
					}
					return nil
				},
			}
			// On a fake clock the cacher sends bookmarks only when the test steps it.
			fakeClock := testingclock.NewFakeClock(time.Now())
			cacher, _, err := newTestCacherWithoutSyncing(backingStorage, fakeClock)
			require.NoError(t, err)
			require.NoError(t, cacher.Wait(context.Background()))

			pred := storage.Everything
			pred.AllowWatchBookmarks = true
			// The client never reads from this watcher.
			w, err := cacher.Watch(context.Background(), "/pods/ns", storage.ListOptions{
				ResourceVersion:   "100",
				SendInitialEvents: new(true),
				Predicate:         pred,
				Recursive:         true,
			})
			require.NoError(t, err)
			// A bookmark that is received but not sent makes the dispatch close
			// the watcher in draining mode.
			require.NoError(t, wait.PollUntilContextTimeout(context.Background(), 10*time.Millisecond, wait.ForeverTestTimeout, true, func(_ context.Context) (bool, error) {
				fakeClock.Step(2 * time.Second)
				return w.(*cacheWatcher).wasBookmarkAfterRvReceived(), nil
			}))
			require.False(t, w.(*cacheWatcher).wasBookmarkAfterRvSent())

			budget := &stopDuringDispatchBudget{stop: func() { scenario.stop(cacher, w) }, done: make(chan struct{})}
			cacher.dispatchTimeoutBudget = budget
			// Events fill the input channel of w until a dispatch blocks on it.
			timeout := time.After(wait.ForeverTestTimeout)
		fill:
			for rv := 101; ; rv++ {
				select {
				case <-budget.done:
					break fill
				case <-timeout:
					t.Fatal("no dispatch blocked on the watcher")
				default:
					require.NoError(t, cacher.watchCache.Add(makePod(rv)))
				}
			}

			cacher.Stop()
			if scenario.drains {
				bookmarks := 0
				for event := range w.ResultChan() {
					if event.Type == watch.Bookmark {
						bookmarks++
					}
				}
				require.Positive(t, bookmarks, "the watcher did not drain")
				return
			}
			if err := goleak.Find(ignoreRunning); err != nil {
				require.NotContains(t, err.Error(), watcherGoroutine)
			}
		})
	}
}

// TestGetWatchCacheResourceVersion test the following cases:
//
// +-----------------+---------------------+-----------------------+
// | ResourceVersion | AllowWatchBookmarks | SendInitialEvents     |
// +=================+=====================+=======================+
// | Unset           | true/false          | nil/true/false        |
// | 0               | true/false          | nil/true/false        |
// | 95             | true/false          | nil/true/false         |
// +-----------------+---------------------+-----------------------+
// where:
// - false indicates the value of the param was set to "false" by a test case
// - true  indicates the value of the param was set to "true" by a test case
func TestGetWatchCacheResourceVersion(t *testing.T) {
	listOptions := func(allowBookmarks bool, sendInitialEvents *bool, rv string) storage.ListOptions {
		p := storage.Everything
		p.AllowWatchBookmarks = allowBookmarks

		opts := storage.ListOptions{}
		opts.Predicate = p
		opts.SendInitialEvents = sendInitialEvents
		opts.ResourceVersion = rv
		return opts
	}

	scenarios := []struct {
		name string
		opts storage.ListOptions

		expectedWatchResourceVersion int
	}{
		// +-----------------+---------------------+-----------------------+
		// | ResourceVersion | AllowWatchBookmarks | SendInitialEvents     |
		// +=================+=====================+=======================+
		// | Unset           | true/false          | nil/true/false        |
		// +-----------------+---------------------+-----------------------+
		{
			name: "RV=unset, allowWatchBookmarks=true, sendInitialEvents=nil",
			opts: listOptions(true, nil, ""),
			// Expecting RV 0, due to https://github.com/kubernetes/kubernetes/pull/123935 reverted to serving those requests from watch cache.
			// Set to 100, when WatchFromStorageWithoutResourceVersion is set to true.
			expectedWatchResourceVersion: 0,
		},
		{
			name:                         "RV=unset, allowWatchBookmarks=true, sendInitialEvents=true",
			opts:                         listOptions(true, ptr.To(true), ""),
			expectedWatchResourceVersion: 100,
		},
		{
			name:                         "RV=unset, allowWatchBookmarks=true, sendInitialEvents=false",
			opts:                         listOptions(true, ptr.To(false), ""),
			expectedWatchResourceVersion: 100,
		},
		{
			name: "RV=unset, allowWatchBookmarks=false, sendInitialEvents=nil",
			opts: listOptions(false, nil, ""),
			// Expecting RV 0, due to https://github.com/kubernetes/kubernetes/pull/123935 reverted to serving those requests from watch cache.
			// Set to 100, when WatchFromStorageWithoutResourceVersion is set to true.
			expectedWatchResourceVersion: 0,
		},
		{
			name:                         "RV=unset, allowWatchBookmarks=false, sendInitialEvents=true, legacy",
			opts:                         listOptions(false, ptr.To(true), ""),
			expectedWatchResourceVersion: 100,
		},
		{
			name:                         "RV=unset, allowWatchBookmarks=false, sendInitialEvents=false",
			opts:                         listOptions(false, ptr.To(false), ""),
			expectedWatchResourceVersion: 100,
		},
		// +-----------------+---------------------+-----------------------+
		// | ResourceVersion | AllowWatchBookmarks | SendInitialEvents     |
		// +=================+=====================+=======================+
		// | 0               | true/false          | nil/true/false        |
		// +-----------------+---------------------+-----------------------+
		{
			name:                         "RV=0, allowWatchBookmarks=true, sendInitialEvents=nil",
			opts:                         listOptions(true, nil, "0"),
			expectedWatchResourceVersion: 0,
		},
		{
			name:                         "RV=0, allowWatchBookmarks=true, sendInitialEvents=true",
			opts:                         listOptions(true, ptr.To(true), "0"),
			expectedWatchResourceVersion: 0,
		},
		{
			name:                         "RV=0, allowWatchBookmarks=true, sendInitialEvents=false",
			opts:                         listOptions(true, ptr.To(false), "0"),
			expectedWatchResourceVersion: 0,
		},
		{
			name:                         "RV=0, allowWatchBookmarks=false, sendInitialEvents=nil",
			opts:                         listOptions(false, nil, "0"),
			expectedWatchResourceVersion: 0,
		},
		{
			name:                         "RV=0, allowWatchBookmarks=false, sendInitialEvents=true",
			opts:                         listOptions(false, ptr.To(true), "0"),
			expectedWatchResourceVersion: 0,
		},
		{
			name:                         "RV=0, allowWatchBookmarks=false, sendInitialEvents=false",
			opts:                         listOptions(false, ptr.To(false), "0"),
			expectedWatchResourceVersion: 0,
		},
		// +-----------------+---------------------+-----------------------+
		// | ResourceVersion | AllowWatchBookmarks | SendInitialEvents     |
		// +=================+=====================+=======================+
		// | 95             | true/false          | nil/true/false         |
		// +-----------------+---------------------+-----------------------+
		{
			name:                         "RV=95, allowWatchBookmarks=true, sendInitialEvents=nil",
			opts:                         listOptions(true, nil, "95"),
			expectedWatchResourceVersion: 95,
		},
		{
			name:                         "RV=95, allowWatchBookmarks=true, sendInitialEvents=true",
			opts:                         listOptions(true, ptr.To(true), "95"),
			expectedWatchResourceVersion: 95,
		},
		{
			name:                         "RV=95, allowWatchBookmarks=true, sendInitialEvents=false",
			opts:                         listOptions(true, ptr.To(false), "95"),
			expectedWatchResourceVersion: 95,
		},
		{
			name:                         "RV=95, allowWatchBookmarks=false, sendInitialEvents=nil",
			opts:                         listOptions(false, nil, "95"),
			expectedWatchResourceVersion: 95,
		},
		{
			name:                         "RV=95, allowWatchBookmarks=false, sendInitialEvents=true",
			opts:                         listOptions(false, ptr.To(true), "95"),
			expectedWatchResourceVersion: 95,
		},
		{
			name:                         "RV=95, allowWatchBookmarks=false, sendInitialEvents=false",
			opts:                         listOptions(false, ptr.To(false), "95"),
			expectedWatchResourceVersion: 95,
		},
	}

	for _, scenario := range scenarios {
		t.Run(scenario.name, func(t *testing.T) {
			backingStorage := &cachertesting.MockStorage{}
			cacher, _, err := newTestCacher(backingStorage)
			require.NoError(t, err, "couldn't create cacher")
			defer cacher.Stop()

			parsedResourceVersion := 0
			if len(scenario.opts.ResourceVersion) > 0 {
				parsedResourceVersion, err = strconv.Atoi(scenario.opts.ResourceVersion)
				require.NoError(t, err)
			}

			actualResourceVersion, err := cacher.getWatchCacheResourceVersion(context.TODO(), uint64(parsedResourceVersion), scenario.opts)
			require.NoError(t, err)
			require.Equal(t, uint64(scenario.expectedWatchResourceVersion), actualResourceVersion, "received unexpected ResourceVersion")
		})
	}
}

func TestComputeListLimit(t *testing.T) {
	scenarios := []struct {
		name          string
		opts          storage.ListOptions
		expectedLimit int64
	}{
		{
			name: "limit is zero",
			opts: storage.ListOptions{
				Predicate: storage.SelectionPredicate{
					Limit: 0,
				},
			},
			expectedLimit: 0,
		},
		{
			name: "limit is positive, RV is unset",
			opts: storage.ListOptions{
				Predicate: storage.SelectionPredicate{
					Limit: 1,
				},
				ResourceVersion: "",
			},
			expectedLimit: 1,
		},
		{
			name: "limit is positive, RV = 100",
			opts: storage.ListOptions{
				Predicate: storage.SelectionPredicate{
					Limit: 1,
				},
				ResourceVersion: "100",
			},
			expectedLimit: 1,
		},
		{
			name: "legacy case: limit is positive, RV = 0",
			opts: storage.ListOptions{
				Predicate: storage.SelectionPredicate{
					Limit: 1,
				},
				ResourceVersion: "0",
			},
			expectedLimit: 0,
		},
	}

	for _, scenario := range scenarios {
		t.Run(scenario.name, func(t *testing.T) {
			actualLimit := computeListLimit(scenario.opts)
			if actualLimit != scenario.expectedLimit {
				t.Errorf("computeListLimit returned = %v, expected %v", actualLimit, scenario.expectedLimit)
			}
		})
	}
}

func TestListIndexer(t *testing.T) {
	backingStorage := &cachertesting.MockStorage{}
	cacher, _, err := newTestCacherWithIndexers(backingStorage, podIndexers())
	if err != nil {
		t.Fatalf("Couldn't create cacher: %v", err)
	}
	defer cacher.Stop()
	tests := []struct {
		name               string
		requestedName      string
		requestedNamespace string
		recursive          bool
		fieldSelector      fields.Selector
		indexFields        []string
		expectIndex        string
	}{
		{
			name:          "request without namespace, without field selector",
			recursive:     true,
			fieldSelector: fields.Everything(),
		},
		{
			name:          "request without namespace, field selector with metadata.namespace",
			recursive:     true,
			fieldSelector: fields.ParseSelectorOrDie("metadata.namespace=namespace"),
		},
		{
			name:          "request without namespace, field selector with spec.nodename",
			recursive:     true,
			fieldSelector: fields.ParseSelectorOrDie("spec.nodeName=node"),
			indexFields:   []string{"spec.nodeName"},
			expectIndex:   "f:spec.nodeName",
		},
		{
			name:          "request without namespace, field selector with spec.nodename to filter out",
			recursive:     true,
			fieldSelector: fields.ParseSelectorOrDie("spec.nodeName!=node"),
			indexFields:   []string{"spec.nodeName"},
		},
		{
			name:               "request with namespace, without field selector",
			requestedNamespace: "namespace",
			recursive:          true,
			fieldSelector:      fields.Everything(),
		},
		{
			name:               "request with namespace, field selector with matched metadata.namespace",
			requestedNamespace: "namespace",
			recursive:          true,
			fieldSelector:      fields.ParseSelectorOrDie("metadata.namespace=namespace"),
		},
		{
			name:               "request with namespace, field selector with non-matched metadata.namespace",
			requestedNamespace: "namespace",
			recursive:          true,
			fieldSelector:      fields.ParseSelectorOrDie("metadata.namespace=other"),
		},
		{
			name:               "request with namespace, field selector with spec.nodename",
			requestedNamespace: "namespace",
			recursive:          true,
			fieldSelector:      fields.ParseSelectorOrDie("spec.nodeName=node"),
			indexFields:        []string{"spec.nodeName"},
			expectIndex:        "f:spec.nodeName",
		},
		{
			name:               "request with namespace, field selector with spec.nodename to filter out",
			requestedNamespace: "namespace",
			recursive:          true,
			fieldSelector:      fields.ParseSelectorOrDie("spec.nodeName!=node"),
			indexFields:        []string{"spec.nodeName"},
		},
		{
			name:          "request without namespace, field selector with metadata.name",
			recursive:     true,
			fieldSelector: fields.ParseSelectorOrDie("metadata.name=name"),
		},
		{
			name:      "request without namespace, field selector with metadata.name and metadata.namespace",
			recursive: true,
			fieldSelector: fields.SelectorFromSet(fields.Set{
				"metadata.name":      "name",
				"metadata.namespace": "namespace",
			}),
		},
		{
			name:      "request without namespace, field selector with metadata.name and spec.nodeName",
			recursive: true,
			fieldSelector: fields.SelectorFromSet(fields.Set{
				"metadata.name": "name",
				"spec.nodeName": "node",
			}),
			indexFields: []string{"spec.nodeName"},
			expectIndex: "f:spec.nodeName",
		},
		{
			name:      "request without namespace, field selector with metadata.name, and with spec.nodeName to filter out watch",
			recursive: true,
			fieldSelector: fields.AndSelectors(
				fields.ParseSelectorOrDie("spec.nodeName!=node"),
				fields.SelectorFromSet(fields.Set{"metadata.name": "name"}),
			),
			indexFields: []string{"spec.nodeName"},
		},
		{
			name:               "request with namespace, with field selector metadata.name",
			requestedNamespace: "namespace",
			recursive:          true,
			fieldSelector:      fields.ParseSelectorOrDie("metadata.name=name"),
		},
		{
			name:               "request with namespace, with field selector metadata.name and metadata.namespace",
			requestedNamespace: "namespace",
			recursive:          true,
			fieldSelector: fields.SelectorFromSet(fields.Set{
				"metadata.name":      "name",
				"metadata.namespace": "namespace",
			}),
		},
		{
			name:               "request with namespace, with field selector metadata.name and non-matched metadata.namespace",
			requestedNamespace: "namespace",
			recursive:          true,
			fieldSelector: fields.SelectorFromSet(fields.Set{
				"metadata.name":      "name",
				"metadata.namespace": "other",
			}),
		},
		{
			name:               "request with namespace, with field selector metadata.name, metadata.namespace and spec.nodename",
			requestedNamespace: "namespace",
			recursive:          true,
			fieldSelector: fields.SelectorFromSet(fields.Set{
				"metadata.name":      "name",
				"metadata.namespace": "namespace",
				"spec.nodeName":      "node",
			}),
			indexFields: []string{"spec.nodeName"},
			expectIndex: "f:spec.nodeName",
		},
		{
			name:               "request with namespace, with field selector metadata.name, metadata.namespace, and with spec.nodename to filter out",
			requestedNamespace: "namespace",
			recursive:          true,
			fieldSelector: fields.AndSelectors(
				fields.ParseSelectorOrDie("spec.nodeName!=node"),
				fields.SelectorFromSet(fields.Set{"metadata.name": "name", "metadata.namespace": "namespace"}),
			),
			indexFields: []string{"spec.nodeName"},
		},
		{
			name:               "non-recursive, request with name, request with namespace, without field selector",
			requestedName:      "name",
			requestedNamespace: "namespace",
			recursive:          false,
			fieldSelector:      fields.Everything(),
		},
		{
			name:               "non-recursive, request with name, request with namespace, field selector with matched metadata.namespace",
			requestedName:      "name",
			requestedNamespace: "namespace",
			recursive:          false,
			fieldSelector:      fields.ParseSelectorOrDie("metadata.namespace=namespace"),
		},
		{
			name:               "non-recursive, request with name, request with namespace, field selector with non-matched metadata.namespace",
			requestedName:      "name",
			requestedNamespace: "namespace",
			recursive:          false,
			fieldSelector:      fields.ParseSelectorOrDie("metadata.namespace=other"),
		},
		{
			name:               "non-recursive, request with name, request with namespace, with field selector matched metadata.name",
			requestedName:      "name",
			requestedNamespace: "namespace",
			recursive:          false,
			fieldSelector:      fields.ParseSelectorOrDie("metadata.name=name"),
		},
		{
			name:               "non-recursive, request with name, request with namespace, with field selector matched metadata.name and matched metadata.namespace",
			requestedName:      "name",
			requestedNamespace: "namespace",
			recursive:          false,
			fieldSelector: fields.SelectorFromSet(fields.Set{
				"metadata.name":      "name",
				"metadata.namespace": "namespace",
			}),
		},
		{
			name:               "non-recursive, request with name, request with namespace, with field selector matched metadata.name and non-matched metadata.namespace",
			requestedName:      "name",
			requestedNamespace: "namespace",
			recursive:          false,
			fieldSelector: fields.SelectorFromSet(fields.Set{
				"metadata.name":      "name",
				"metadata.namespace": "other",
			}),
		},
		{
			name:               "non-recursive, request with name, request with namespace, with field selector non-matched metadata.name",
			requestedName:      "name",
			requestedNamespace: "namespace",
			recursive:          false,
			fieldSelector:      fields.ParseSelectorOrDie("metadata.name=other"),
		},
		{
			name:               "non-recursive, request with name, request with namespace, with field selector non-matched metadata.name and matched metadata.namespace",
			requestedName:      "name",
			requestedNamespace: "namespace",
			recursive:          false,
			fieldSelector: fields.SelectorFromSet(fields.Set{
				"metadata.name":      "other",
				"metadata.namespace": "namespace",
			}),
		},
		{
			name:               "non-recursive, request with name, request with namespace, with field selector non-matched metadata.name and non-matched metadata.namespace",
			requestedName:      "name",
			requestedNamespace: "namespace",
			recursive:          false,
			fieldSelector: fields.SelectorFromSet(fields.Set{
				"metadata.name":      "other",
				"metadata.namespace": "other",
			}),
		},
		{
			name:               "non-recursive, request with name, request with namespace, with field selector metadata.name, metadata.namespace and spec.nodename",
			requestedName:      "name",
			requestedNamespace: "namespace",
			recursive:          false,
			fieldSelector: fields.SelectorFromSet(fields.Set{
				"metadata.name":      "name",
				"metadata.namespace": "namespace",
				"spec.nodeName":      "node",
			}),
			indexFields: []string{"spec.nodeName"},
		},
		{
			name:               "non-recursive, request with name, request with namespace, with field selector metadata.name, metadata.namespace, and with spec.nodename to filter out",
			requestedName:      "name",
			requestedNamespace: "namespace",
			recursive:          false,
			fieldSelector: fields.AndSelectors(
				fields.ParseSelectorOrDie("spec.nodeName!=node"),
				fields.SelectorFromSet(fields.Set{"metadata.name": "name", "metadata.namespace": "namespace"}),
			),
			indexFields: []string{"spec.nodeName"},
		},
		{
			name:               "recursive, request with name, request with namespace, without field selector",
			requestedName:      "name",
			requestedNamespace: "namespace",
			recursive:          true,
			fieldSelector:      fields.Everything(),
		},
		{
			name:               "recursive, request with name, request with namespace, field selector with matched metadata.namespace",
			requestedName:      "name",
			requestedNamespace: "namespace",
			recursive:          true,
			fieldSelector:      fields.ParseSelectorOrDie("metadata.namespace=namespace"),
		},
		{
			name:               "recursive, request with name, request with namespace, field selector with non-matched metadata.namespace",
			requestedName:      "name",
			requestedNamespace: "namespace",
			recursive:          true,
			fieldSelector:      fields.ParseSelectorOrDie("metadata.namespace=other"),
		},
		{
			name:               "recursive, request with name, request with namespace, with field selector matched metadata.name",
			requestedName:      "name",
			requestedNamespace: "namespace",
			recursive:          true,
			fieldSelector:      fields.ParseSelectorOrDie("metadata.name=name"),
		},
		{
			name:               "recursive, request with name, request with namespace, with field selector matched metadata.name and matched metadata.namespace",
			requestedName:      "name",
			requestedNamespace: "namespace",
			recursive:          true,
			fieldSelector: fields.SelectorFromSet(fields.Set{
				"metadata.name":      "name",
				"metadata.namespace": "namespace",
			}),
		},
		{
			name:               "recursive, request with name, request with namespace, with field selector matched metadata.name and non-matched metadata.namespace",
			requestedName:      "name",
			requestedNamespace: "namespace",
			recursive:          true,
			fieldSelector: fields.SelectorFromSet(fields.Set{
				"metadata.name":      "name",
				"metadata.namespace": "other",
			}),
		},
		{
			name:               "recursive, request with name, request with namespace, with field selector non-matched metadata.name",
			requestedName:      "name",
			requestedNamespace: "namespace",
			recursive:          true,
			fieldSelector:      fields.ParseSelectorOrDie("metadata.name=other"),
		},
		{
			name:               "recursive, request with name, request with namespace, with field selector non-matched metadata.name and matched metadata.namespace",
			requestedName:      "name",
			requestedNamespace: "namespace",
			recursive:          true,
			fieldSelector: fields.SelectorFromSet(fields.Set{
				"metadata.name":      "other",
				"metadata.namespace": "namespace",
			}),
		},
		{
			name:               "recursive, request with name, request with namespace, with field selector non-matched metadata.name and non-matched metadata.namespace",
			requestedName:      "name",
			requestedNamespace: "namespace",
			recursive:          true,
			fieldSelector: fields.SelectorFromSet(fields.Set{
				"metadata.name":      "other",
				"metadata.namespace": "other",
			}),
		},
		{
			name:          "non-recursive, request without namespace, without field selector",
			recursive:     false,
			fieldSelector: fields.Everything(),
		},
		{
			name:          "non-recursive, request without namespace, field selector with metadata.namespace",
			recursive:     false,
			fieldSelector: fields.ParseSelectorOrDie("metadata.namespace=namespace"),
		},
		{
			name:          "non-recursive, request without namespace, field selector with metadata.name",
			recursive:     false,
			fieldSelector: fields.ParseSelectorOrDie("metadata.name=name"),
		},
		{
			name:      "non-recursive, request without namespace, field selector with metadata.name and metadata.namespace",
			recursive: false,
			fieldSelector: fields.SelectorFromSet(fields.Set{
				"metadata.name":      "name",
				"metadata.namespace": "namespace",
			}),
		},
		{
			name:               "non-recursive, request with namespace, without field selector",
			requestedNamespace: "namespace",
			recursive:          false,
			fieldSelector:      fields.Everything(),
		},
		{
			name:               "non-recursive, request with namespace, field selector with matched metadata.namespace",
			requestedNamespace: "namespace",
			recursive:          false,
			fieldSelector:      fields.ParseSelectorOrDie("metadata.namespace=namespace"),
		},
		{
			name:               "non-recursive, request with namespace, field selector with non-matched metadata.namespace",
			requestedNamespace: "namespace",
			recursive:          false,
			fieldSelector:      fields.ParseSelectorOrDie("metadata.namespace=other"),
		},
		{
			name:               "non-recursive, request with namespace, with field selector metadata.name",
			requestedNamespace: "namespace",
			recursive:          false,
			fieldSelector:      fields.ParseSelectorOrDie("metadata.name=name"),
		},
		{
			name:               "non-recursive, request with namespace, with field selector metadata.name and matched metadata.namespace",
			requestedNamespace: "namespace",
			recursive:          false,
			fieldSelector: fields.SelectorFromSet(fields.Set{
				"metadata.name":      "name",
				"metadata.namespace": "namespace",
			}),
		},
		{
			name:               "non-recursive, request with namespace, with field selector metadata.name and non-matched metadata.namespace",
			requestedNamespace: "namespace",
			recursive:          false,
			fieldSelector: fields.SelectorFromSet(fields.Set{
				"metadata.name":      "name",
				"metadata.namespace": "other",
			}),
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			pred := storagetesting.CreatePodPredicate(tt.fieldSelector, true, tt.indexFields)
			path := "/pods/"
			if tt.requestedNamespace != "" {
				path += tt.requestedNamespace
				if tt.requestedName != "" {
					path += "/" + tt.requestedName
				}
			}
			_, usedIndex, err := cacher.watchCache.WaitUntilFreshAndGetList(context.Background(), path, storage.ListOptions{Predicate: pred, Recursive: tt.recursive})
			if err != nil {
				t.Errorf("Unexpected error: %v", err)
			}
			if usedIndex != tt.expectIndex {
				t.Errorf("Index doesn't match, expected: %q, got: %q", tt.expectIndex, usedIndex)
			}
		})
	}
}

func TestRetryAfterForUnreadyCache(t *testing.T) {
	backingStorage := &cachertesting.MockStorage{}
	clock := testingclock.NewFakeClock(time.Now())
	cacher, _, err := newTestCacherWithoutSyncing(backingStorage, clock)
	if err != nil {
		t.Fatalf("Couldn't create cacher: %v", err)
	}
	defer cacher.Stop()
	if err = cacher.ready.wait(context.Background()); err != nil {
		t.Fatalf("Unexpected error waiting for the cache to be ready")
	}

	cacher.ready.setError(nil)
	clock.Step(14 * time.Second)

	opts := storage.ListOptions{
		ResourceVersion: "0",
		Predicate:       storage.Everything,
	}
	result := &example.PodList{}
	delegator := NewCacheDelegator(cacher, backingStorage)
	defer delegator.Stop()
	err = delegator.GetList(context.TODO(), "/pods/ns", opts, result)

	if !apierrors.IsTooManyRequests(err) {
		t.Fatalf("Unexpected GetList error: %v", err)
	}
	var statusError apierrors.APIStatus
	if !errors.As(err, &statusError) {
		t.Fatalf("Unexpected error: %v, expected apierrors.APIStatus", err)
	}
	if statusError.Status().Details == nil {
		t.Fatalf("Expected to get status details, got none")
	}
	if statusError.Status().Details.RetryAfterSeconds != 2 {
		t.Fatalf("Unexpected retry after: %v", statusError.Status().Details.RetryAfterSeconds)
	}
}

func TestWatchListSemanticsSimple(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.WatchList, true)
	clientfeaturestesting.SetFeatureDuringTest(t, clientfeatures.WatchListClient, true)

	// The dummyStore doesn’t support WatchList semantics,
	// so we don’t need to prepare a response.
	backingStorage := &cachertesting.MockStorage{}
	clock := testingclock.NewFakeClock(time.Now())
	cacher, _, err := newTestCacherWithoutSyncing(backingStorage, clock)
	if err != nil {
		t.Fatalf("couldn't create cacher: %v", err)
	}
	defer cacher.Stop()
	ctx, cancel := context.WithTimeout(context.TODO(), 5*time.Second)
	defer cancel()
	if err = cacher.ready.wait(ctx); err != nil {
		t.Fatalf("error waiting for the cache to be ready, err: %v", err)
	}
}

// selectorIncludingUID builds a shard selector whose range contains the hash of uid.
func selectorIncludingUID(uid string) sharding.Selector {
	hash := "0x" + sharding.HashField(uid)
	return sharding.NewSelector(sharding.ShardRangeRequirement{
		Key:   "object.metadata.uid",
		Start: hash,
		End:   incrementHex(hash),
	})
}

// selectorExcludingUID builds a shard selector whose range does NOT contain the hash of uid.
func selectorExcludingUID(uid string) sharding.Selector {
	hash := "0x" + sharding.HashField(uid)
	return sharding.NewSelector(sharding.ShardRangeRequirement{
		Key:   "object.metadata.uid",
		Start: "0x0000000000000000",
		End:   hash,
	})
}

func incrementHex(hex string) string {
	b := []byte(hex)
	for i := len(b) - 1; i >= 2; i-- {
		if b[i] < '9' {
			b[i]++
			return string(b)
		} else if b[i] == '9' {
			b[i] = 'a'
			return string(b)
		} else if b[i] < 'f' {
			b[i]++
			return string(b)
		}
		b[i] = '0'
	}
	return "0x10000000000000000"
}

func makeExamplePod(name, namespace, uid string, podLabels map[string]string) *example.Pod {
	return &example.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      name,
			Namespace: namespace,
			UID:       types.UID(uid),
			Labels:    podLabels,
		},
	}
}

func TestFilterWithAttrsAndPrefixFunction_ShardMatchAndLabels(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ShardedListAndWatch, true)
	uid := "test-uid-1"
	pod := makeExamplePod("pod1", "default", uid, map[string]string{"app": "web"})
	gr := schema.GroupResource{Resource: "pods"}

	pred := storage.SelectionPredicate{
		Label:         labels.SelectorFromSet(labels.Set{"app": "web"}),
		Field:         fields.Everything(),
		ShardSelector: selectorIncludingUID(uid),
		GetAttrs:      storage.DefaultNamespaceScopedAttr,
	}
	filter := newWatchEventFilter("/pods/", storage.ListOptions{Predicate: pred, Recursive: true}, gr)

	if !filter.filterWithAttrsAndPrefix("/pods/default/pod1", labels.Set{"app": "web"}, fields.Set{"metadata.name": "pod1", "metadata.namespace": "default"}, pod) {
		t.Error("expected filter to match: shard matches and labels match")
	}
}

func TestFilterWithAttrsAndPrefixFunction_ShardMatchButLabelMismatch(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ShardedListAndWatch, true)
	uid := "test-uid-2"
	pod := makeExamplePod("pod2", "default", uid, map[string]string{"app": "api"})
	gr := schema.GroupResource{Resource: "pods"}

	pred := storage.SelectionPredicate{
		Label:         labels.SelectorFromSet(labels.Set{"app": "web"}),
		Field:         fields.Everything(),
		ShardSelector: selectorIncludingUID(uid),
		GetAttrs:      storage.DefaultNamespaceScopedAttr,
	}
	filter := newWatchEventFilter("/pods/", storage.ListOptions{Predicate: pred, Recursive: true}, gr)

	if filter.filterWithAttrsAndPrefix("/pods/default/pod2", labels.Set{"app": "api"}, fields.Set{"metadata.name": "pod2", "metadata.namespace": "default"}, pod) {
		t.Error("expected filter to reject: shard matches but labels don't")
	}
}

func TestFilterWithAttrsAndPrefixFunction_ShardMismatch(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ShardedListAndWatch, true)
	registry := k8smetrics.NewKubeRegistry()
	metrics.WatchFilteredEventsTotal.Reset()
	require.NoError(t, registry.Register(metrics.WatchFilteredEventsTotal))

	uid := "test-uid-3"
	pod := makeExamplePod("pod3", "default", uid, map[string]string{"app": "web"})
	gr := schema.GroupResource{Resource: "pods"}

	pred := storage.SelectionPredicate{
		Label:         labels.SelectorFromSet(labels.Set{"app": "web"}),
		Field:         fields.Everything(),
		ShardSelector: selectorExcludingUID(uid),
		GetAttrs:      storage.DefaultNamespaceScopedAttr,
	}
	filter := newWatchEventFilter("/pods/", storage.ListOptions{Predicate: pred, Recursive: true}, gr)

	if filter.filterWithAttrsAndPrefix("/pods/default/pod3", labels.Set{"app": "api"}, fields.Set{"metadata.name": "pod3", "metadata.namespace": "default"}, pod) {
		t.Error("expected filter to reject: neither labels nor shard match")
	}
	if err := testutil.GatherAndCompare(registry, strings.NewReader(""), "apiserver_watch_filtered_events_total"); err != nil {
		t.Errorf("expected no shard-filtered metric when label selector rejects first: %v", err)
	}

	if filter.filterWithAttrsAndPrefix("/pods/default/pod3", labels.Set{"app": "web"}, fields.Set{"metadata.name": "pod3", "metadata.namespace": "default"}, pod) {
		t.Error("expected filter to reject: shard does not match")
	}
	expectedMetric := `
# HELP apiserver_watch_filtered_events_total [ALPHA] Counter of events filtered out by shard selector during watch dispatch, broken by resource type.
# TYPE apiserver_watch_filtered_events_total counter
apiserver_watch_filtered_events_total{group="",resource="pods"} 1
`
	if err := testutil.GatherAndCompare(registry, strings.NewReader(expectedMetric), "apiserver_watch_filtered_events_total"); err != nil {
		t.Errorf("unexpected metric error: %v", err)
	}
}

func TestFilterWithAttrsAndPrefixFunction_NilShardSelector(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ShardedListAndWatch, true)
	pod := makeExamplePod("pod4", "default", "uid-4", map[string]string{"app": "web"})
	gr := schema.GroupResource{Resource: "pods"}

	pred := storage.SelectionPredicate{
		Label:    labels.SelectorFromSet(labels.Set{"app": "web"}),
		Field:    fields.Everything(),
		GetAttrs: storage.DefaultNamespaceScopedAttr,
	}
	filter := newWatchEventFilter("/pods/", storage.ListOptions{Predicate: pred, Recursive: true}, gr)

	if !filter.filterWithAttrsAndPrefix("/pods/default/pod4", labels.Set{"app": "web"}, fields.Set{"metadata.name": "pod4", "metadata.namespace": "default"}, pod) {
		t.Error("expected filter to match: nil ShardSelector should pass everything through")
	}
}

func TestFilterWithAttrsAndPrefixFunction_EverythingSelector(t *testing.T) {
	pod := makeExamplePod("pod5", "default", "uid-5", nil)
	gr := schema.GroupResource{Resource: "pods"}

	pred := storage.SelectionPredicate{
		Label:         labels.Everything(),
		Field:         fields.Everything(),
		ShardSelector: sharding.Everything(),
		GetAttrs:      storage.DefaultNamespaceScopedAttr,
	}
	filter := newWatchEventFilter("/pods/", storage.ListOptions{Predicate: pred, Recursive: true}, gr)

	if !filter.filterWithAttrsAndPrefix("/pods/default/pod5", labels.Set{}, fields.Set{"metadata.name": "pod5", "metadata.namespace": "default"}, pod) {
		t.Error("expected filter to match: Everything() selector should pass all objects")
	}
}

func TestFilterWithAttrsAndPrefixFunction_WrongPrefix(t *testing.T) {
	uid := "test-uid-6"
	pod := makeExamplePod("pod6", "default", uid, nil)
	gr := schema.GroupResource{Resource: "pods"}

	pred := storage.SelectionPredicate{
		Label:         labels.Everything(),
		Field:         fields.Everything(),
		ShardSelector: selectorIncludingUID(uid),
		GetAttrs:      storage.DefaultNamespaceScopedAttr,
	}
	filter := newWatchEventFilter("/pods/", storage.ListOptions{Predicate: pred, Recursive: true}, gr)

	if filter.filterWithAttrsAndPrefix("/configmaps/default/cm1", nil, nil, pod) {
		t.Error("expected filter to reject: key prefix doesn't match")
	}
}

func TestFilterWithAttrsAndPrefixFunction_ShardErrorDropsEvent(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ShardedListAndWatch, true)
	obj := &runtime.Unknown{}
	gr := schema.GroupResource{Resource: "pods"}

	pred := storage.SelectionPredicate{
		Label: labels.Everything(),
		Field: fields.Everything(),
		ShardSelector: sharding.NewSelector(sharding.ShardRangeRequirement{
			Key:   "object.metadata.uid",
			Start: "0x0000000000000000",
			End:   "0x10000000000000000",
		}),
		GetAttrs: storage.DefaultNamespaceScopedAttr,
	}
	filter := newWatchEventFilter("/pods/", storage.ListOptions{Predicate: pred, Recursive: true}, gr)

	if filter.filterWithAttrsAndPrefix("/pods/default/pod-err", nil, nil, obj) {
		t.Error("expected filter to reject: shard matching should fail on unstructured object")
	}
}

func TestFilterWithAttrsAndPrefixFunction_NamespaceSharding(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ShardedListAndWatch, true)
	ns := "my-namespace"
	pod := makeExamplePod("pod-ns", ns, "some-uid", nil)

	nsHash := "0x" + sharding.HashField(ns)
	sel := sharding.NewSelector(sharding.ShardRangeRequirement{
		Key:   "object.metadata.namespace",
		Start: nsHash,
		End:   incrementHex(nsHash),
	})

	gr := schema.GroupResource{Resource: "pods"}
	pred := storage.SelectionPredicate{
		Label:         labels.Everything(),
		Field:         fields.Everything(),
		ShardSelector: sel,
		GetAttrs:      storage.DefaultNamespaceScopedAttr,
	}
	filter := newWatchEventFilter("/pods/", storage.ListOptions{Predicate: pred, Recursive: true}, gr)

	if !filter.filterWithAttrsAndPrefix("/pods/my-namespace/pod-ns", labels.Set{}, fields.Set{"metadata.name": "pod-ns", "metadata.namespace": ns}, pod) {
		t.Error("expected filter to match: namespace-based shard selector should match")
	}
}

func TestFilterWithAttrsAndPrefixFunction_NamespaceShardingMismatch(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ShardedListAndWatch, true)
	ns := "other-namespace"
	pod := makeExamplePod("pod-ns2", ns, "some-uid-2", nil)

	targetHash := "0x" + sharding.HashField("my-namespace")
	sel := sharding.NewSelector(sharding.ShardRangeRequirement{
		Key:   "object.metadata.namespace",
		Start: targetHash,
		End:   incrementHex(targetHash),
	})

	gr := schema.GroupResource{Resource: "pods"}
	pred := storage.SelectionPredicate{
		Label:         labels.Everything(),
		Field:         fields.Everything(),
		ShardSelector: sel,
		GetAttrs:      storage.DefaultNamespaceScopedAttr,
	}
	filter := newWatchEventFilter("/pods/", storage.ListOptions{Predicate: pred, Recursive: true}, gr)

	if filter.filterWithAttrsAndPrefix("/pods/other-namespace/pod-ns2", labels.Set{}, fields.Set{"metadata.name": "pod-ns2", "metadata.namespace": ns}, pod) {
		t.Error("expected filter to reject: namespace hash doesn't fall in shard range")
	}
}

// --- Sharding unit tests for Cacher.GetList ---

// selectorExcludingOnlyUID builds a shard selector covering the entire hash
// space except the hash of uid, so it matches every object but that one.
func selectorExcludingOnlyUID(uid string) sharding.Selector {
	hash := "0x" + sharding.HashField(uid)
	return sharding.NewSelector(
		sharding.ShardRangeRequirement{
			Key:   "object.metadata.uid",
			Start: "0x0000000000000000",
			End:   hash,
		},
		sharding.ShardRangeRequirement{
			Key:   "object.metadata.uid",
			Start: incrementHex(hash),
			End:   "0x10000000000000000",
		},
	)
}

func shardTestPods(n int) []example.Pod {
	pods := make([]example.Pod, n)
	for i := range pods {
		pods[i].Namespace = "default"
		pods[i].Name = fmt.Sprintf("pod-%d", i)
		pods[i].UID = types.UID(fmt.Sprintf("uid-%d", i))
		pods[i].ResourceVersion = strconv.Itoa(i + 1)
	}
	return pods
}

func TestGetListWithShardedListAndWatch(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ShardedListAndWatch, true)
	delegator := newDelegatorWithPods(t, shardTestPods(3))

	testCases := map[string]struct {
		shardSelector   sharding.Selector
		expectPodNames  []string
		expectShardInfo bool
	}{
		"nil shard selector returns all items": {
			shardSelector:  nil,
			expectPodNames: []string{"pod-0", "pod-1", "pod-2"},
		},
		"empty shard selector returns all items": {
			shardSelector:  sharding.Everything(),
			expectPodNames: []string{"pod-0", "pod-1", "pod-2"},
		},
		"shard selector returns only the matching shard": {
			shardSelector:   selectorIncludingUID("uid-1"),
			expectPodNames:  []string{"pod-1"},
			expectShardInfo: true,
		},
		"shard selector excludes items outside the shard": {
			shardSelector:   selectorExcludingOnlyUID("uid-1"),
			expectPodNames:  []string{"pod-0", "pod-2"},
			expectShardInfo: true,
		},
	}
	for name, tc := range testCases {
		t.Run(name, func(t *testing.T) {
			result := &example.PodList{}
			err := delegator.GetList(context.TODO(), "/pods/", storage.ListOptions{
				Predicate: storage.SelectionPredicate{
					Label:         labels.Everything(),
					Field:         fields.Everything(),
					ShardSelector: tc.shardSelector,
				},
				Recursive:       true,
				ResourceVersion: "12345",
			}, result)
			if err != nil {
				t.Fatalf("GetList failed: %v", err)
			}
			gotNames := make([]string, 0, len(result.Items))
			for _, pod := range result.Items {
				gotNames = append(gotNames, pod.Name)
			}
			if !reflect.DeepEqual(tc.expectPodNames, gotNames) {
				t.Errorf("expected pods %v, got %v", tc.expectPodNames, gotNames)
			}
			if tc.expectShardInfo {
				if result.ShardInfo == nil {
					t.Error("expected ShardInfo to be set on the list")
				} else if want := tc.shardSelector.String(); result.ShardInfo.Selector != want {
					t.Errorf("expected ShardInfo selector %q, got %q", want, result.ShardInfo.Selector)
				}
			} else if result.ShardInfo != nil {
				t.Errorf("expected no ShardInfo on the list, got %+v", result.ShardInfo)
			}
		})
	}
}

func TestCacherWatchChannelSize(t *testing.T) {
	backingStorage := &cachertesting.MockStorage{}
	cacher, _, err := newTestCacher(backingStorage)
	require.NoError(t, err)
	defer cacher.Stop()

	cacher.watchCache.Lock()
	cacher.watchCache.history.doCacheResizeLocked(75000)
	cacher.watchCache.Unlock()

	nodeNameTrigger := &indexedTriggerFunc{
		indexName:   "spec.nodeName",
		indexerFunc: func(obj runtime.Object) string { return obj.(*example.Pod).Spec.NodeName },
	}
	testCases := []struct {
		name           string
		indexedTrigger *indexedTriggerFunc
		predicate      storage.SelectionPredicate
		expectedSize   int
	}{
		{
			name:         "unscoped watch without custom indexed trigger",
			predicate:    storage.Everything,
			expectedSize: 1000,
		},
		{
			name: "metadata.name watch without custom indexed trigger",
			predicate: storage.SelectionPredicate{
				Label: labels.Everything(),
				Field: fields.OneTermEqualSelector("metadata.name", "pod-1"),
			},
			expectedSize: 10,
		},
		{
			name:           "metadata.name watch with custom indexed trigger",
			indexedTrigger: nodeNameTrigger,
			predicate: storage.SelectionPredicate{
				Label:       labels.Everything(),
				Field:       fields.OneTermEqualSelector("metadata.name", "pod-1"),
				IndexFields: []string{"spec.nodeName"},
			},
			expectedSize: 10,
		},
		{
			name:           "indexed-field watch with custom indexed trigger",
			indexedTrigger: nodeNameTrigger,
			predicate: storage.SelectionPredicate{
				Label:       labels.Everything(),
				Field:       fields.OneTermEqualSelector("spec.nodeName", "node-1"),
				IndexFields: []string{"spec.nodeName"},
			},
			expectedSize: 10,
		},
	}

	for _, testCase := range testCases {
		t.Run(testCase.name, func(t *testing.T) {
			cacher.indexedTrigger = testCase.indexedTrigger
			watcher, err := cacher.Watch(context.Background(), "/pods/ns", storage.ListOptions{
				ResourceVersion: "0",
				Predicate:       testCase.predicate,
				Recursive:       true,
			})
			require.NoError(t, err)
			defer watcher.Stop()

			cachedWatcher := watcher.(*cacheWatcher)
			require.Equal(t, testCase.expectedSize, cap(cachedWatcher.input))
			require.Equal(t, testCase.expectedSize, cap(cachedWatcher.result))
		})
	}
}
