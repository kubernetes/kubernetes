/*
Copyright 2023 The Kubernetes Authors.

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
	"fmt"
	"sync"
	"time"

	apiextensionsscheme "k8s.io/apiextensions-api/pkg/client/clientset/clientset/scheme"
	"k8s.io/apimachinery/pkg/runtime/schema"
	pluginvalidatingadmissionpolicy "k8s.io/apiserver/pkg/admission/plugin/policy/validating"
	"k8s.io/apiserver/pkg/cel/openapi/resolver"
	"k8s.io/client-go/discovery"
	k8sscheme "k8s.io/client-go/kubernetes/scheme"
	clientopenapi "k8s.io/client-go/openapi"
	"k8s.io/component-base/featuregate"
	"k8s.io/kube-openapi/pkg/validation/spec"
	"k8s.io/kubernetes/cmd/kube-controller-manager/names"
	"k8s.io/kubernetes/pkg/controller/validatingadmissionpolicystatus"
	"k8s.io/kubernetes/pkg/generated/openapi"
)

const defaultOpenAPISchemaResolverIdleTTL = 3 * time.Second

func newValidatingAdmissionPolicyStatusControllerDescriptor() *ControllerDescriptor {
	return &ControllerDescriptor{
		name:                 names.ValidatingAdmissionPolicyStatusController,
		constructor:          newValidatingAdmissionPolicyStatusController,
		requiredFeatureGates: []featuregate.Feature{},
	}
}

func newValidatingAdmissionPolicyStatusController(ctx context.Context, controllerContext ControllerContext, controllerName string) (Controller, error) {
	discoveryClient, err := controllerContext.ClientBuilder.DiscoveryClient(names.ValidatingAdmissionPolicyStatusController)
	if err != nil {
		return nil, fmt.Errorf("failed to create discovery client for %s: %w", controllerName, err)
	}

	schemaResolver := newLazySchemaResolver(func() resolver.SchemaResolver {
		defResolver := resolver.NewDefinitionsSchemaResolver(openapi.GetOpenAPIDefinitions, k8sscheme.Scheme, apiextensionsscheme.Scheme)
		if discoveryClient == nil {
			return defResolver
		}
		return defResolver.Combine(&resolver.ClientDiscoveryResolver{
			Discovery: newCachedOpenAPIV3Discovery(discoveryClient),
		})
	}, defaultOpenAPISchemaResolverIdleTTL)

	typeChecker := &pluginvalidatingadmissionpolicy.TypeChecker{
		SchemaResolver: schemaResolver,
		RestMapper:     controllerContext.RESTMapper,
	}

	client, err := controllerContext.NewClient(names.ValidatingAdmissionPolicyStatusController)
	if err != nil {
		return nil, err
	}

	c, err := validatingadmissionpolicystatus.NewController(
		ctx,
		controllerContext.InformerFactory.Admissionregistration().V1().ValidatingAdmissionPolicies(),
		client.AdmissionregistrationV1().ValidatingAdmissionPolicies(),
		typeChecker,
	)
	if err != nil {
		return nil, err
	}

	return newControllerLoop(func(ctx context.Context) {
		defer schemaResolver.Stop()
		c.Run(ctx, int(controllerContext.ComponentConfig.ValidatingAdmissionPolicyStatusController.ConcurrentPolicySyncs))
	}, controllerName), nil
}

// lazySchemaResolver defers materialization of the large built-in OpenAPI
// definitions map and per-burst discovery caches until a policy actually needs
// type checking, caches resolved schemas across contiguous reconciliation bursts,
// and releases all strong references after idleTTL so GC can reclaim the heap.
type lazySchemaResolver struct {
	build   func() resolver.SchemaResolver
	idleTTL time.Duration

	buildMu sync.Mutex

	mu         sync.Mutex
	inner      resolver.SchemaResolver
	gvkCache   map[schema.GroupVersionKind]*spec.Schema
	active     int
	generation uint64
	timer      *time.Timer
	stopped    bool
}

var _ resolver.SchemaResolver = (*lazySchemaResolver)(nil)

func newLazySchemaResolver(build func() resolver.SchemaResolver, idleTTL time.Duration) *lazySchemaResolver {
	return &lazySchemaResolver{
		build:   build,
		idleTTL: idleTTL,
	}
}

func (r *lazySchemaResolver) ResolveSchema(gvk schema.GroupVersionKind) (*spec.Schema, error) {
	r.mu.Lock()
	if r.inner != nil && r.gvkCache != nil {
		if cached, ok := r.gvkCache[gvk]; ok {
			if r.timer != nil {
				r.timer.Stop()
				r.timer = nil
			}
			if r.active == 0 && !r.stopped && r.idleTTL > 0 {
				r.generation++
				evictGen := r.generation
				r.timer = time.AfterFunc(r.idleTTL, func() {
					r.evict(evictGen)
				})
			}
			r.mu.Unlock()
			return cached, nil
		}
	}
	r.mu.Unlock()

	inner, gen := r.acquire()
	defer r.release(gen)

	s, err := inner.ResolveSchema(gvk)
	if err == nil && s != nil && gen != 0 {
		r.mu.Lock()
		if !r.stopped && r.inner != nil && r.generation == gen {
			if r.gvkCache == nil {
				r.gvkCache = make(map[schema.GroupVersionKind]*spec.Schema)
			}
			r.gvkCache[gvk] = s
		}
		r.mu.Unlock()
	}
	return s, err
}

func (r *lazySchemaResolver) acquire() (resolver.SchemaResolver, uint64) {
	r.mu.Lock()
	if r.inner != nil {
		r.active++
		if r.timer != nil {
			r.timer.Stop()
			r.timer = nil
		}
		inner := r.inner
		gen := r.generation
		r.mu.Unlock()
		return inner, gen
	}
	r.mu.Unlock()

	r.buildMu.Lock()
	defer r.buildMu.Unlock()

	r.mu.Lock()
	if r.inner != nil {
		r.active++
		if r.timer != nil {
			r.timer.Stop()
			r.timer = nil
		}
		inner := r.inner
		gen := r.generation
		r.mu.Unlock()
		return inner, gen
	}
	r.mu.Unlock()

	built := r.build()

	r.mu.Lock()
	if r.stopped {
		r.mu.Unlock()
		return built, 0
	}
	r.inner = built
	r.gvkCache = make(map[schema.GroupVersionKind]*spec.Schema)
	r.generation++
	r.active++
	gen := r.generation
	r.mu.Unlock()
	return built, gen
}

func (r *lazySchemaResolver) release(gen uint64) {
	if gen == 0 {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.active > 0 {
		r.active--
	}
	if r.active == 0 && r.inner != nil {
		if r.stopped || r.idleTTL <= 0 {
			r.inner = nil
			r.gvkCache = nil
			return
		}
		r.generation++
		evictGen := r.generation
		if r.timer != nil {
			r.timer.Stop()
		}
		r.timer = time.AfterFunc(r.idleTTL, func() {
			r.evict(evictGen)
		})
	}
}

func (r *lazySchemaResolver) evict(gen uint64) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.stopped || r.active > 0 || r.generation != gen {
		return
	}
	r.inner = nil
	r.gvkCache = nil
	r.timer = nil
}

func (r *lazySchemaResolver) Stop() {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.stopped = true
	r.generation++
	if r.timer != nil {
		r.timer.Stop()
		r.timer = nil
	}
	r.inner = nil
	r.gvkCache = nil
}

// cachedOpenAPIV3Discovery wraps a discovery.DiscoveryInterface so OpenAPIV3
// paths and group-version documents are cached for the lifetime of a single
// lazySchemaResolver epoch without caching transient errors.
type cachedOpenAPIV3Discovery struct {
	discovery.DiscoveryInterface

	mu     sync.Mutex
	client clientopenapi.Client
}

func newCachedOpenAPIV3Discovery(d discovery.DiscoveryInterface) discovery.DiscoveryInterface {
	return &cachedOpenAPIV3Discovery{DiscoveryInterface: d}
}

func (d *cachedOpenAPIV3Discovery) OpenAPIV3() clientopenapi.Client {
	d.mu.Lock()
	if d.client != nil {
		c := d.client
		d.mu.Unlock()
		return c
	}
	d.mu.Unlock()

	if d.DiscoveryInterface == nil {
		return nil
	}
	raw := d.DiscoveryInterface.OpenAPIV3()
	if raw == nil {
		return nil
	}

	wrapped := &cachedOpenAPIV3Client{delegate: raw}

	d.mu.Lock()
	if d.client == nil {
		d.client = wrapped
	}
	c := d.client
	d.mu.Unlock()
	return c
}

type cachedOpenAPIV3Client struct {
	delegate clientopenapi.Client

	mu           sync.Mutex
	pathsLegacy  map[string]clientopenapi.GroupVersion
	pathsWithCtx map[string]clientopenapi.GroupVersionWithContext
}

var (
	_ clientopenapi.Client            = (*cachedOpenAPIV3Client)(nil)
	_ clientopenapi.ClientWithContext = (*cachedOpenAPIV3Client)(nil)
)

func (c *cachedOpenAPIV3Client) Paths() (map[string]clientopenapi.GroupVersion, error) {
	legacy, _, err := c.ensurePaths(context.Background())
	return legacy, err
}

func (c *cachedOpenAPIV3Client) PathsWithContext(ctx context.Context) (map[string]clientopenapi.GroupVersionWithContext, error) {
	_, withCtx, err := c.ensurePaths(ctx)
	return withCtx, err
}

func (c *cachedOpenAPIV3Client) ensurePaths(ctx context.Context) (map[string]clientopenapi.GroupVersion, map[string]clientopenapi.GroupVersionWithContext, error) {
	c.mu.Lock()
	if c.pathsLegacy != nil {
		legacy, withCtx := c.pathsLegacy, c.pathsWithCtx
		c.mu.Unlock()
		return legacy, withCtx, nil
	}
	c.mu.Unlock()

	var (
		legacy  map[string]clientopenapi.GroupVersion
		withCtx map[string]clientopenapi.GroupVersionWithContext
	)
	if cwc, ok := c.delegate.(clientopenapi.ClientWithContext); ok {
		rawPaths, err := cwc.PathsWithContext(ctx)
		if err != nil {
			return nil, nil, err
		}
		legacy = make(map[string]clientopenapi.GroupVersion, len(rawPaths))
		withCtx = make(map[string]clientopenapi.GroupVersionWithContext, len(rawPaths))
		for k, gv := range rawPaths {
			gvLegacy, _ := gv.(clientopenapi.GroupVersion)
			wrapped := &cachedOpenAPIV3GroupVersion{
				delegate:        gvLegacy,
				delegateWithCtx: gv,
			}
			legacy[k] = wrapped
			withCtx[k] = wrapped
		}
	} else {
		rawPaths, err := c.delegate.Paths()
		if err != nil {
			return nil, nil, err
		}
		legacy = make(map[string]clientopenapi.GroupVersion, len(rawPaths))
		withCtx = make(map[string]clientopenapi.GroupVersionWithContext, len(rawPaths))
		for k, gv := range rawPaths {
			gvWithCtx, _ := gv.(clientopenapi.GroupVersionWithContext)
			wrapped := &cachedOpenAPIV3GroupVersion{
				delegate:        gv,
				delegateWithCtx: gvWithCtx,
			}
			legacy[k] = wrapped
			withCtx[k] = wrapped
		}
	}

	c.mu.Lock()
	if c.pathsLegacy == nil {
		c.pathsLegacy = legacy
		c.pathsWithCtx = withCtx
	}
	outLegacy, outWithCtx := c.pathsLegacy, c.pathsWithCtx
	c.mu.Unlock()
	return outLegacy, outWithCtx, nil
}

type cachedOpenAPIV3GroupVersion struct {
	delegate        clientopenapi.GroupVersion
	delegateWithCtx clientopenapi.GroupVersionWithContext

	mu   sync.Mutex
	docs map[string][]byte
}

var (
	_ clientopenapi.GroupVersion            = (*cachedOpenAPIV3GroupVersion)(nil)
	_ clientopenapi.GroupVersionWithContext = (*cachedOpenAPIV3GroupVersion)(nil)
)

func (g *cachedOpenAPIV3GroupVersion) ServerRelativeURL() string {
	if g.delegate != nil {
		return g.delegate.ServerRelativeURL()
	}
	return g.delegateWithCtx.ServerRelativeURL()
}

func (g *cachedOpenAPIV3GroupVersion) Schema(contentType string) ([]byte, error) {
	return g.SchemaWithContext(context.Background(), contentType)
}

func (g *cachedOpenAPIV3GroupVersion) SchemaWithContext(ctx context.Context, contentType string) ([]byte, error) {
	g.mu.Lock()
	if data, ok := g.docs[contentType]; ok {
		g.mu.Unlock()
		return data, nil
	}
	g.mu.Unlock()

	var (
		data []byte
		err  error
	)
	if g.delegateWithCtx != nil {
		data, err = g.delegateWithCtx.SchemaWithContext(ctx, contentType)
	} else {
		data, err = g.delegate.Schema(contentType)
	}
	if err != nil {
		return nil, err
	}

	g.mu.Lock()
	if g.docs == nil {
		g.docs = make(map[string][]byte, 1)
	}
	g.docs[contentType] = data
	g.mu.Unlock()
	return data, nil
}
