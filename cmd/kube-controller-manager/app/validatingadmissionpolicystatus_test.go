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

package app

import (
	"context"
	"errors"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apiserver/pkg/cel/openapi/resolver"
	"k8s.io/client-go/discovery"
	"k8s.io/client-go/openapi"
	"k8s.io/kube-openapi/pkg/validation/spec"
)

type stubSchemaResolver struct {
	calls atomic.Int32
	fn    func(gvk schema.GroupVersionKind) (*spec.Schema, error)
}

func (s *stubSchemaResolver) ResolveSchema(gvk schema.GroupVersionKind) (*spec.Schema, error) {
	s.calls.Add(1)
	if s.fn != nil {
		return s.fn(gvk)
	}
	return &spec.Schema{}, nil
}

func TestLazySchemaResolverCachesEvictsAndStops(t *testing.T) {
	var builds atomic.Int32
	var innerCalls atomic.Int32

	r := newLazySchemaResolver(func() resolver.SchemaResolver {
		builds.Add(1)
		return &stubSchemaResolver{
			fn: func(gvk schema.GroupVersionKind) (*spec.Schema, error) {
				innerCalls.Add(1)
				if gvk.Kind == "Missing" {
					return nil, resolver.ErrSchemaNotFound
				}
				return &spec.Schema{SchemaProps: spec.SchemaProps{ID: gvk.Kind}}, nil
			},
		}
	}, 40*time.Millisecond)
	defer r.Stop()

	if builds.Load() != 0 {
		t.Fatalf("expected 0 eager builds, got %d", builds.Load())
	}

	gvk := schema.GroupVersionKind{Group: "apps", Version: "v1", Kind: "Deployment"}

	// Concurrent cold-start callers should trigger exactly one build.
	var wg sync.WaitGroup
	for i := 0; i < 5; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			s, err := r.ResolveSchema(gvk)
			if err != nil || s == nil || s.ID != "Deployment" {
				t.Errorf("unexpected schema result: (%v, %v)", s, err)
			}
		}()
	}
	wg.Wait()

	if builds.Load() != 1 {
		t.Fatalf("expected 1 build across concurrent burst, got %d", builds.Load())
	}

	callsAfterBurst := innerCalls.Load()
	// Warm GVK cache hit should not invoke inner resolver again.
	if s, err := r.ResolveSchema(gvk); err != nil || s == nil || s.ID != "Deployment" {
		t.Fatalf("unexpected cached schema result: (%v, %v)", s, err)
	}
	if innerCalls.Load() != callsAfterBurst {
		t.Fatalf("expected warm GVK cache hit without extra inner call, got %d -> %d", callsAfterBurst, innerCalls.Load())
	}

	// Misses must not be cached as valid schemas.
	missingGVK := schema.GroupVersionKind{Group: "example.com", Version: "v1", Kind: "Missing"}
	if _, err := r.ResolveSchema(missingGVK); !errors.Is(err, resolver.ErrSchemaNotFound) {
		t.Fatalf("expected ErrSchemaNotFound, got %v", err)
	}

	// Wait past idle TTL and verify eviction reclaims inner and gvkCache.
	deadline := time.Now().Add(time.Second)
	for time.Now().Before(deadline) {
		r.mu.Lock()
		evicted := r.inner == nil && r.gvkCache == nil && r.timer == nil
		r.mu.Unlock()
		if evicted {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	r.mu.Lock()
	if r.inner != nil || r.gvkCache != nil {
		r.mu.Unlock()
		t.Fatalf("expected lazySchemaResolver to evict after idle TTL")
	}
	r.mu.Unlock()

	// Next call rebuilds cleanly.
	if s, err := r.ResolveSchema(gvk); err != nil || s == nil {
		t.Fatalf("unexpected post-eviction schema result: (%v, %v)", s, err)
	}
	if builds.Load() != 2 {
		t.Fatalf("expected rebuild after eviction, got %d builds", builds.Load())
	}

	// Stop clears state and cancels any armed timer.
	r.Stop()
	r.mu.Lock()
	if r.inner != nil || r.gvkCache != nil || r.timer != nil || !r.stopped {
		r.mu.Unlock()
		t.Fatalf("expected Stop() to clear state and cancel timer")
	}
	r.mu.Unlock()
}

type fakeOpenAPIGV struct {
	url   string
	calls atomic.Int32
	fail  atomic.Bool
}

func (g *fakeOpenAPIGV) ServerRelativeURL() string { return g.url }

func (g *fakeOpenAPIGV) Schema(contentType string) ([]byte, error) {
	return g.SchemaWithContext(context.Background(), contentType)
}

func (g *fakeOpenAPIGV) SchemaWithContext(_ context.Context, contentType string) ([]byte, error) {
	g.calls.Add(1)
	if g.fail.Load() {
		return nil, errors.New("transient schema error")
	}
	return []byte("schema:" + contentType), nil
}

type fakeOpenAPIClient struct {
	pathsCalls atomic.Int32
	failPaths  atomic.Bool
	gv         *fakeOpenAPIGV
}

func (c *fakeOpenAPIClient) Paths() (map[string]openapi.GroupVersion, error) {
	c.pathsCalls.Add(1)
	if c.failPaths.Load() {
		return nil, errors.New("transient paths error")
	}
	return map[string]openapi.GroupVersion{"apis/apo.gke.io/v1alpha1": c.gv}, nil
}

type fakeOpenAPIV3Discovery struct {
	discovery.DiscoveryInterface
	client openapi.Client
}

func (d *fakeOpenAPIV3Discovery) OpenAPIV3() openapi.Client {
	return d.client
}

func TestCachedOpenAPIV3DiscoveryDoesNotCacheErrorsAndNilSafe(t *testing.T) {
	// Nil discovery / nil OpenAPIV3 client must not panic.
	if c := newCachedOpenAPIV3Discovery(nil).OpenAPIV3(); c != nil {
		t.Fatalf("expected nil OpenAPIV3 client for nil discovery, got %v", c)
	}
	if c := newCachedOpenAPIV3Discovery(&fakeOpenAPIV3Discovery{client: nil}).OpenAPIV3(); c != nil {
		t.Fatalf("expected nil OpenAPIV3 client when underlying returns nil, got %v", c)
	}

	gv := &fakeOpenAPIGV{url: "/openapi/v3/apis/apo.gke.io/v1alpha1"}
	rawClient := &fakeOpenAPIClient{gv: gv}
	rawClient.failPaths.Store(true)
	gv.fail.Store(true)

	cachedDisc := newCachedOpenAPIV3Discovery(&fakeOpenAPIV3Discovery{client: rawClient})
	oapi := cachedDisc.OpenAPIV3()

	// Transient Paths error must not be cached.
	if _, err := oapi.Paths(); err == nil {
		t.Fatalf("expected initial Paths error")
	}
	rawClient.failPaths.Store(false)
	paths1, err := oapi.Paths()
	if err != nil {
		t.Fatalf("expected retry Paths to succeed, got %v", err)
	}
	paths2, err := oapi.Paths()
	if err != nil {
		t.Fatalf("expected cached Paths to succeed, got %v", err)
	}
	if rawClient.pathsCalls.Load() != 2 {
		t.Fatalf("expected 2 underlying Paths calls (1 failed + 1 cached), got %d", rawClient.pathsCalls.Load())
	}
	if len(paths1) != 1 || len(paths2) != 1 {
		t.Fatalf("unexpected paths map lengths: %d, %d", len(paths1), len(paths2))
	}

	// Transient Schema error must not be cached, while success is cached.
	cachedGV := paths1["apis/apo.gke.io/v1alpha1"]
	if _, err := cachedGV.Schema("application/json"); err == nil {
		t.Fatalf("expected initial Schema error")
	}
	gv.fail.Store(false)
	b1, err := cachedGV.Schema("application/json")
	if err != nil || string(b1) != "schema:application/json" {
		t.Fatalf("unexpected schema bytes: (%q, %v)", string(b1), err)
	}
	b2, err := cachedGV.Schema("application/json")
	if err != nil || string(b2) != "schema:application/json" {
		t.Fatalf("unexpected cached schema bytes: (%q, %v)", string(b2), err)
	}
	if gv.calls.Load() != 2 {
		t.Fatalf("expected 2 underlying Schema calls (1 failed + 1 cached), got %d", gv.calls.Load())
	}
}
