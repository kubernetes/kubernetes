/*
Copyright 2018 The Kubernetes Authors.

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

package metadatainformer

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"

	appsv1 "k8s.io/api/apps/v1"
	"k8s.io/apimachinery/pkg/api/equality"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/sharding"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/json"
	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/apimachinery/pkg/watch"
	clientfeatures "k8s.io/client-go/features"
	clientfeaturestesting "k8s.io/client-go/features/testing"
	"k8s.io/client-go/metadata"
	"k8s.io/client-go/metadata/fake"
	"k8s.io/client-go/rest"
	clientgotesting "k8s.io/client-go/testing"
	"k8s.io/client-go/tools/cache"
	"k8s.io/ktesting"
)

func TestWatchListSemanticsSimple(t *testing.T) {
	clientfeaturestesting.SetFeatureDuringTest(t, clientfeatures.WatchListClient, true)

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if _, ok := req.URL.Query()["watch"]; !ok {
			t.Errorf("expected a watch request, params: %v", req.URL.Query())
			http.Error(w, fmt.Errorf("unexpected request").Error(), http.StatusInternalServerError)
			return
		}

		obj := &metav1.PartialObjectMetadata{
			TypeMeta: metav1.TypeMeta{
				APIVersion: "meta.k8s.io/v1",
				Kind:       "PartialObjectMetadata",
			},
			ObjectMeta: metav1.ObjectMeta{
				Annotations: map[string]string{
					metav1.InitialEventsAnnotationKey: "true",
				},
			},
		}
		rawObj, err := json.Marshal(obj)
		if err != nil {
			t.Errorf("failed to marshal rawObj: %v", err)
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}

		watchEvent := &metav1.WatchEvent{
			Type:   string(watch.Bookmark),
			Object: runtime.RawExtension{Raw: rawObj},
		}
		rawRsp, err := json.Marshal(watchEvent)
		if err != nil {
			t.Errorf("failed to marshal watchEvent: %v", err)
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, err = w.Write(rawRsp)
		if err != nil {
			t.Fatalf("failed to write response: %v", err)
		}
	}))
	defer server.Close()

	cfg := &rest.Config{Host: server.URL}
	client, err := metadata.NewForConfig(cfg)
	if err != nil {
		t.Fatal(err)
	}

	factory := NewFilteredSharedInformerFactory(client, 0, "ns", nil)
	_ = factory.ForResource(schema.GroupVersionResource{Group: "apps", Version: "v1", Resource: "deployments"})

	tCtx := ktesting.Init(t).WithTimeout(5*time.Second, "test timeout")
	factory.StartWithContext(tCtx)

	if err := factory.WaitForCacheSyncWithContext(tCtx).AsError(); err != nil {
		t.Fatalf("failed to wait for caches to sync: %v", err)
	}
}

func TestUnSupportWatchListSemantics(t *testing.T) {
	clientfeaturestesting.SetFeatureDuringTest(t, clientfeatures.WatchListClient, true)
	scheme := runtime.NewScheme()
	if err := appsv1.AddToScheme(scheme); err != nil {
		t.Fatalf("failed to add appsv1 to scheme: %v", err)
	}
	// The fake client doesn’t support WatchList semantics,
	// so we don’t need to prepare a response.
	fakeClient := fake.NewSimpleMetadataClient(scheme)
	factory := NewFilteredSharedInformerFactory(fakeClient, 0, "ns", nil)
	_ = factory.ForResource(schema.GroupVersionResource{Group: "apps", Version: "v1", Resource: "deployments"})

	tCtx := ktesting.Init(t).WithTimeout(5*time.Second, "test timeout")
	factory.StartWithContext(tCtx)

	if err := factory.WaitForCacheSyncWithContext(tCtx).AsError(); err != nil {
		t.Fatalf("failed to wait for caches to sync: %v", err)
	}
}

func TestMetadataSharedInformerFactory(t *testing.T) {
	scenarios := []struct {
		name        string
		existingObj *metav1.PartialObjectMetadata
		gvr         schema.GroupVersionResource
		ns          string
		trigger     func(ctx context.Context, gvr schema.GroupVersionResource, ns string, fakeClient *fake.FakeMetadataClient, testObject *metav1.PartialObjectMetadata) *metav1.PartialObjectMetadata
		handler     func(rcvCh chan<- *metav1.PartialObjectMetadata) *cache.ResourceEventHandlerFuncs
	}{
		// scenario 1
		{
			name: "scenario 1: test if adding an object triggers AddFunc",
			ns:   "ns-foo",
			gvr:  schema.GroupVersionResource{Group: "extensions", Version: "v1beta1", Resource: "deployments"},
			trigger: func(_ context.Context, gvr schema.GroupVersionResource, ns string, fakeClient *fake.FakeMetadataClient, _ *metav1.PartialObjectMetadata) *metav1.PartialObjectMetadata {
				testObject := newPartialObjectMetadata("extensions/v1beta1", "Deployment", "ns-foo", "name-foo")
				createdObj, err := fakeClient.Resource(gvr).Namespace(ns).(fake.MetadataClient).CreateFake(testObject, metav1.CreateOptions{})
				if err != nil {
					t.Error(err)
				}
				return createdObj
			},
			handler: func(rcvCh chan<- *metav1.PartialObjectMetadata) *cache.ResourceEventHandlerFuncs {
				return &cache.ResourceEventHandlerFuncs{
					AddFunc: func(obj interface{}) {
						rcvCh <- obj.(*metav1.PartialObjectMetadata)
					},
				}
			},
		},

		// scenario 2
		{
			name:        "scenario 2: tests if updating an object triggers UpdateFunc",
			ns:          "ns-foo",
			gvr:         schema.GroupVersionResource{Group: "extensions", Version: "v1beta1", Resource: "deployments"},
			existingObj: newPartialObjectMetadata("extensions/v1beta1", "Deployment", "ns-foo", "name-foo"),
			trigger: func(_ context.Context, gvr schema.GroupVersionResource, ns string, fakeClient *fake.FakeMetadataClient, testObject *metav1.PartialObjectMetadata) *metav1.PartialObjectMetadata {
				if testObject.Annotations == nil {
					testObject.Annotations = make(map[string]string)
				}
				testObject.Annotations["test"] = "updatedName"
				updatedObj, err := fakeClient.Resource(gvr).Namespace(ns).(fake.MetadataClient).UpdateFake(testObject, metav1.UpdateOptions{})
				if err != nil {
					t.Error(err)
				}
				return updatedObj
			},
			handler: func(rcvCh chan<- *metav1.PartialObjectMetadata) *cache.ResourceEventHandlerFuncs {
				return &cache.ResourceEventHandlerFuncs{
					UpdateFunc: func(old, updated interface{}) {
						rcvCh <- updated.(*metav1.PartialObjectMetadata)
					},
				}
			},
		},

		// scenario 3
		{
			name:        "scenario 3: test if deleting an object triggers DeleteFunc",
			ns:          "ns-foo",
			gvr:         schema.GroupVersionResource{Group: "extensions", Version: "v1beta1", Resource: "deployments"},
			existingObj: newPartialObjectMetadata("extensions/v1beta1", "Deployment", "ns-foo", "name-foo"),
			trigger: func(ctx context.Context, gvr schema.GroupVersionResource, ns string, fakeClient *fake.FakeMetadataClient, testObject *metav1.PartialObjectMetadata) *metav1.PartialObjectMetadata {
				err := fakeClient.Resource(gvr).Namespace(ns).Delete(ctx, testObject.GetName(), metav1.DeleteOptions{})
				if err != nil {
					t.Error(err)
				}
				return testObject
			},
			handler: func(rcvCh chan<- *metav1.PartialObjectMetadata) *cache.ResourceEventHandlerFuncs {
				return &cache.ResourceEventHandlerFuncs{
					DeleteFunc: func(obj interface{}) {
						rcvCh <- obj.(*metav1.PartialObjectMetadata)
					},
				}
			},
		},
	}

	for _, ts := range scenarios {
		t.Run(ts.name, func(t *testing.T) {
			// test data
			timeout := time.Duration(3 * time.Second)
			tCtx := ktesting.Init(t).WithTimeout(timeout, "test timeout")
			scheme := fake.NewTestScheme()
			metav1.AddMetaToScheme(scheme)
			informerReciveObjectCh := make(chan *metav1.PartialObjectMetadata, 1)
			objs := []runtime.Object{}
			if ts.existingObj != nil {
				objs = append(objs, ts.existingObj)
			}
			fakeClient := fake.NewSimpleMetadataClient(scheme, objs...)
			target := NewSharedInformerFactory(fakeClient, 0)

			// act
			informerListerForGvr := target.ForResource(ts.gvr)
			logger := tCtx.Logger()
			_, _ = informerListerForGvr.Informer().AddEventHandlerWithOptions(ts.handler(informerReciveObjectCh), cache.HandlerOptions{Logger: &logger})
			target.StartWithContext(tCtx)
			if result := target.WaitForCacheSyncWithContext(tCtx); result.Err != nil || !result.Synced[ts.gvr] {
				t.Fatalf("informer for %s hasn't synced: %v", ts.gvr, result.Err)
			}

			testObject := ts.trigger(tCtx, ts.gvr, ts.ns, fakeClient, ts.existingObj)
			select {
			case objFromInformer := <-informerReciveObjectCh:
				if !equality.Semantic.DeepEqual(testObject, objFromInformer) {
					t.Fatalf("%v", cmp.Diff(testObject, objFromInformer))
				}
			case <-tCtx.Done():
				t.Errorf("tested informer haven't received an object, waited %v", timeout)
			}
		})
	}
}

func newPartialObjectMetadata(apiVersion, kind, namespace, name string) *metav1.PartialObjectMetadata {
	return &metav1.PartialObjectMetadata{
		TypeMeta: metav1.TypeMeta{
			APIVersion: apiVersion,
			Kind:       kind,
		},
		ObjectMeta: metav1.ObjectMeta{
			Namespace: namespace,
			Name:      name,
		},
	}
}

func TestMetadataSharedInformerFactoryWithShardSelector(t *testing.T) {
	tCtx := ktesting.Init(t).WithTimeout(5*time.Second, "test timeout")

	gvr := schema.GroupVersionResource{Group: "apps", Version: "v1", Resource: "deployments"}
	const initialObjects = 12
	objs := make([]runtime.Object, 0, initialObjects)
	for i := range initialObjects {
		obj := newPartialObjectMetadata("apps/v1", "Deployment", "ns-foo", fmt.Sprintf("deploy-%02d", i))
		obj.UID = types.UID(fmt.Sprintf("%d-uid-deploy", i))
		objs = append(objs, obj)
	}

	scheme := fake.NewTestScheme()
	if err := metav1.AddMetaToScheme(scheme); err != nil {
		t.Fatalf("AddMetaToScheme: %v", err)
	}
	fakeClient := fake.NewSimpleMetadataClient(scheme, objs...)

	const totalShards = 3
	factories := make([]SharedInformerFactory, totalShards)
	selectors := make([]sharding.Selector, totalShards)
	seenInitial := make(map[string]int, initialObjects)

	for shard := range totalShards {
		sel, err := sharding.NewShardRangeSelector("object.metadata.uid", shard, totalShards)
		if err != nil {
			t.Fatalf("NewShardRangeSelector: %v", err)
		}
		selectors[shard] = sel

		factories[shard] = NewSharedInformerFactoryWithOptions(fakeClient, 0, WithShardSelector(sel))
		informer := factories[shard].ForResource(gvr)
		_ = informer.Informer()
		factories[shard].StartWithContext(tCtx)
		t.Cleanup(factories[shard].Shutdown)
		if result := factories[shard].WaitForCacheSyncWithContext(tCtx); result.Err != nil || !result.Synced[gvr] {
			t.Fatalf("shard %d informer for %s failed to sync: %v", shard, gvr, result.Err)
		}

		items, err := informer.Lister().ByNamespace("ns-foo").List(labels.Everything())
		if err != nil {
			t.Fatalf("shard %d lister failed: %v", shard, err)
		}
		for _, item := range items {
			metaObj := item.(*metav1.PartialObjectMetadata)
			uid := string(metaObj.UID)
			if matched, err := sel.Matches(metaObj); err != nil || !matched {
				t.Errorf("shard %d cached out-of-shard object %s (uid %s, err %v)", shard, metaObj.Name, uid, err)
			}
			if prev, dup := seenInitial[uid]; dup {
				t.Errorf("object %s (uid %s) seen in both shard %d and %d", metaObj.Name, uid, prev, shard)
			}
			seenInitial[uid] = shard
		}
	}
	if len(seenInitial) != initialObjects {
		t.Errorf("expected %d total initial objects across shards, got %d", initialObjects, len(seenInitial))
	}

	const watchObjects = 6
	for offset := range watchObjects {
		i := initialObjects + offset
		obj := newPartialObjectMetadata("apps/v1", "Deployment", "ns-foo", fmt.Sprintf("deploy-%02d", i))
		obj.UID = types.UID(fmt.Sprintf("%d-uid-deploy", i))
		if _, err := fakeClient.Resource(gvr).Namespace("ns-foo").(fake.MetadataClient).CreateFake(obj, metav1.CreateOptions{}); err != nil {
			t.Fatalf("CreateFake: %v", err)
		}
	}

	if err := wait.PollUntilContextCancel(tCtx, 10*time.Millisecond, true, func(_ context.Context) (bool, error) {
		total := 0
		for shard := range totalShards {
			items, err := factories[shard].ForResource(gvr).Lister().ByNamespace("ns-foo").List(labels.Everything())
			if err != nil {
				return false, err
			}
			for _, item := range items {
				metaObj := item.(*metav1.PartialObjectMetadata)
				if matched, err := selectors[shard].Matches(metaObj); err != nil || !matched {
					return false, fmt.Errorf("shard %d cached out-of-shard object %s", shard, metaObj.Name)
				}
			}
			total += len(items)
		}
		return total == initialObjects+watchObjects, nil
	}); err != nil {
		t.Fatalf("failed waiting for sharded watch events across informers: %v", err)
	}
}

// TestWatchListClientWithManualListWatch is a regression test for
// https://github.com/kubernetes/kubernetes/issues/135895.
// When a user constructs a cache.ListWatch directly (without
// ToListWatcherWithWatchListSemantics) using a fake metadata client,
// the informer must still sync when WatchListClient is enabled.
func TestWatchListClientWithManualListWatch(t *testing.T) {
	clientfeaturestesting.SetFeatureDuringTest(t, clientfeatures.WatchListClient, true)

	scheme := fake.NewTestScheme()
	_ = metav1.AddMetaToScheme(scheme)
	existingObj := newPartialObjectMetadata("apps/v1", "Deployment", "ns-foo", "dep-1")
	fakeClient := fake.NewSimpleMetadataClient(scheme, existingObj)

	gvr := schema.GroupVersionResource{Group: "apps", Version: "v1", Resource: "deployments"}

	// Construct ListWatch manually without ToListWatcherWithWatchListSemantics,
	// reproducing the pattern from the issue report.
	lw := &cache.ListWatch{
		ListFunc: func(options metav1.ListOptions) (runtime.Object, error) {
			return fakeClient.Resource(gvr).Namespace("ns-foo").List(context.Background(), options)
		},
		WatchFunc: func(options metav1.ListOptions) (watch.Interface, error) {
			return fakeClient.Resource(gvr).Namespace("ns-foo").Watch(context.Background(), options)
		},
	}

	informer := cache.NewSharedIndexInformer(lw, &metav1.PartialObjectMetadata{}, 0, cache.Indexers{})

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	go informer.RunWithContext(ctx)

	if !cache.WaitForCacheSync(ctx.Done(), informer.HasSynced) {
		t.Fatal("informer did not sync; WatchListClient with a manual ListWatch and fake metadata client is broken")
	}

	items := informer.GetStore().List()
	if len(items) != 1 {
		t.Fatalf("expected 1 item in store, got %d", len(items))
	}
}

func TestMetadataInformerObjectDescription(t *testing.T) {
	_, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithTimeout(ctx, wait.ForeverTestTimeout)
	defer cancel()

	gvr := schema.GroupVersionResource{Group: "apps", Version: "v1", Resource: "deployments"}
	client := fake.NewSimpleMetadataClient(fake.NewTestScheme())
	client.PrependReactor("list", "*", func(clientgotesting.Action) (bool, runtime.Object, error) {
		return true, nil, errors.New("list failed")
	})

	informer := NewFilteredMetadataInformer(client, gvr, metav1.NamespaceAll, 0, cache.Indexers{}, nil).Informer()
	got := make(chan string, 1)
	if err := informer.SetWatchErrorHandlerWithContext(func(_ context.Context, r *cache.Reflector, _ error) {
		select {
		case got <- r.TypeDescription():
		default:
		}
	}); err != nil {
		t.Fatal(err)
	}
	go informer.RunWithContext(ctx)

	select {
	case description := <-got:
		if description != gvr.String() {
			t.Errorf("expected type description %q, got %q", gvr.String(), description)
		}
	case <-ctx.Done():
		t.Fatal("the watch error handler was not called")
	}
}
