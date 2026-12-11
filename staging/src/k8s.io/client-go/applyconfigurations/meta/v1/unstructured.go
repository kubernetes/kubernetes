/*
Copyright 2021 The Kubernetes Authors.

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

package v1

import (
	"context"
	"encoding/json"
	"fmt"
	"sync"
	"time"

	"sigs.k8s.io/structured-merge-diff/v7/typed"

	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/util/managedfields"
	"k8s.io/client-go/discovery"
	"k8s.io/client-go/openapi"
	"k8s.io/kube-openapi/pkg/spec3"
)

// openAPISchemaTTL is how frequently we need to check
// whether the open API schema has changed or not.
const openAPISchemaTTL = time.Minute

// UnstructuredExtractor enables extracting the applied configuration state from object for fieldManager into an
// unstructured object type.
//
// UnstructuredExtractorWithContext is a better alternative because it supports contextual logging and cancellation.
type UnstructuredExtractor interface {
	//logcheck:context // ExtractWithContext should be used instead of Extract in code which supports contextual logging.
	Extract(object *unstructured.Unstructured, fieldManager string) (*unstructured.Unstructured, error)
	//logcheck:context // ExtractStatusWithContext should be used instead of ExtractStatus in code which supports contextual logging.
	ExtractStatus(object *unstructured.Unstructured, fieldManager string) (*unstructured.Unstructured, error)
}

// UnstructuredExtractorWithContext is the same as UnstructuredExtractor, but its methods take a context
// which supports contextual logging and cancellation.
type UnstructuredExtractorWithContext interface {
	ExtractWithContext(ctx context.Context, object *unstructured.Unstructured, fieldManager string) (*unstructured.Unstructured, error)
	ExtractStatusWithContext(ctx context.Context, object *unstructured.Unstructured, fieldManager string) (*unstructured.Unstructured, error)
}

// ToUnstructuredExtractorWithContext returns an UnstructuredExtractorWithContext for e.
// If e already implements UnstructuredExtractorWithContext, it is returned as is.
func ToUnstructuredExtractorWithContext(e UnstructuredExtractor) UnstructuredExtractorWithContext {
	if e == nil {
		return nil
	}
	if e, ok := e.(UnstructuredExtractorWithContext); ok {
		return e
	}
	return &unstructuredExtractorWrapper{delegate: e}
}

type unstructuredExtractorWrapper struct {
	delegate UnstructuredExtractor
}

func (w *unstructuredExtractorWrapper) ExtractWithContext(ctx context.Context, object *unstructured.Unstructured, fieldManager string) (*unstructured.Unstructured, error) {
	//nolint:logcheck // Wrapper around an UnstructuredExtractor without context support.
	return w.delegate.Extract(object, fieldManager) //nolint:forbidigo
}

func (w *unstructuredExtractorWrapper) ExtractStatusWithContext(ctx context.Context, object *unstructured.Unstructured, fieldManager string) (*unstructured.Unstructured, error) {
	//nolint:logcheck // Wrapper around an UnstructuredExtractor without context support.
	return w.delegate.ExtractStatus(object, fieldManager) //nolint:forbidigo
}

// gvkParserCache caches one GvkParser per group-version, built from the
// OpenAPI v3 schema of that group-version the first time an object of it is
// extracted, so that only the schemas of group-versions actually extracted
// from are downloaded and parsed.
type gvkParserCache struct {
	// client fetches the OpenAPI v3 discovery listing and per-group-version schemas
	client openapi.ClientWithContext
	// mu protects the fields below
	mu sync.Mutex
	// paths is the OpenAPI v3 discovery listing, refreshed every openAPISchemaTTL
	paths map[string]openapi.GroupVersionWithContext
	// lastChecked is the last time paths was refreshed
	lastChecked time.Time
	// parsers is keyed by the schema URL from the listing, which embeds a hash
	// of the schema: a changed schema has a new URL, so it misses the cache,
	// and parsers whose URL has left the listing are dropped on refresh.
	parsers map[string]*managedfields.GvkParser
}

// gvPathKey returns the key of gv in the OpenAPI v3 discovery listing,
// e.g. "api/v1" or "apis/apps/v1".
func gvPathKey(gv schema.GroupVersion) string {
	if gv.Group == "" {
		return "api/" + gv.Version
	}
	return "apis/" + gv.Group + "/" + gv.Version
}

// objectTypeForGVK retrieves the typed.ParseableType for a given gvk from the cache
func (c *gvkParserCache) objectTypeForGVK(ctx context.Context, gvk schema.GroupVersionKind) (*typed.ParseableType, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	// if the ttl on the discovery listing has expired, refresh it to observe
	// schema changes, and drop the parsers of schemas that are gone
	if time.Since(c.lastChecked) > openAPISchemaTTL {
		paths, err := c.client.PathsWithContext(ctx)
		if err != nil {
			return nil, fmt.Errorf("failed to list openapi v3 group versions: %w", err)
		}
		c.paths = paths
		c.lastChecked = time.Now()
		current := map[string]bool{}
		for _, gvPath := range paths {
			current[gvPath.ServerRelativeURL()] = true
		}
		for url := range c.parsers {
			if !current[url] {
				delete(c.parsers, url)
			}
		}
	}
	gvPath, ok := c.paths[gvPathKey(gvk.GroupVersion())]
	if !ok {
		return nil, fmt.Errorf("no openapi v3 schema found for %v", gvk.GroupVersion())
	}
	url := gvPath.ServerRelativeURL()
	parser, ok := c.parsers[url]
	if !ok {
		data, err := gvPath.SchemaWithContext(ctx, "application/json")
		if err != nil {
			return nil, fmt.Errorf("failed to download openapi v3 schema for %v: %w", gvk.GroupVersion(), err)
		}
		var doc spec3.OpenAPI
		if err := json.Unmarshal(data, &doc); err != nil {
			return nil, fmt.Errorf("failed to parse openapi v3 schema for %v: %w", gvk.GroupVersion(), err)
		}
		if doc.Components == nil {
			return nil, fmt.Errorf("openapi v3 schema for %v has no components", gvk.GroupVersion())
		}
		parser, err = managedfields.NewGVKParserFromOpenAPIV3(doc.Components.Schemas, false)
		if err != nil {
			return nil, fmt.Errorf("failed to build type information for %v: %w", gvk.GroupVersion(), err)
		}
		c.parsers[url] = parser
	}
	objectType := parser.Type(gvk)
	if objectType == nil {
		return nil, fmt.Errorf("no type found for %v", gvk)
	}
	return objectType, nil
}

type extractor struct {
	cache *gvkParserCache
}

// NewUnstructuredExtractor creates the extractor with which you can extract the applied configuration
// for a given manager from an unstructured object.
//
// NewUnstructuredExtractorWithContext is a better alternative because it supports contextual logging and cancellation.
//
//logcheck:context // Use NewUnstructuredExtractorWithContext instead of NewUnstructuredExtractor in code which supports contextual logging.
func NewUnstructuredExtractor(dc discovery.DiscoveryInterface) (UnstructuredExtractor, error) {
	e, err := newExtractor(context.Background(), discovery.ToDiscoveryInterfaceWithContext(dc))
	if err != nil {
		return nil, err
	}
	return e, nil
}

// NewUnstructuredExtractorWithContext creates the extractor with which you can extract the applied configuration
// for a given manager from an unstructured object. The context is used for retrieving the initial OpenAPI v3
// group versions; later requests use the context passed to the extraction methods.
func NewUnstructuredExtractorWithContext(ctx context.Context, dc discovery.DiscoveryInterfaceWithContext) (UnstructuredExtractorWithContext, error) {
	e, err := newExtractor(ctx, dc)
	if err != nil {
		return nil, err
	}
	return e, nil
}

func newExtractor(ctx context.Context, dc discovery.DiscoveryInterfaceWithContext) (*extractor, error) {
	client := dc.OpenAPIV3WithContext(ctx)
	paths, err := client.PathsWithContext(ctx)
	if err != nil {
		return nil, fmt.Errorf("failed to list openapi v3 group versions: %w", err)
	}
	return &extractor{
		cache: &gvkParserCache{
			client:      client,
			paths:       paths,
			lastChecked: time.Now(),
			parsers:     map[string]*managedfields.GvkParser{},
		},
	}, nil
}

// Extract extracts the applied configuration owned by fieldManager from an unstructured object.
// Note that the apply configuration itself is also an unstructured object.
func (e *extractor) Extract(object *unstructured.Unstructured, fieldManager string) (*unstructured.Unstructured, error) {
	return e.ExtractWithContext(context.Background(), object, fieldManager) //nolint:forbidigo
}

// ExtractWithContext is like Extract, with a context.
func (e *extractor) ExtractWithContext(ctx context.Context, object *unstructured.Unstructured, fieldManager string) (*unstructured.Unstructured, error) {
	return e.extractUnstructured(ctx, object, fieldManager, "")
}

// ExtractStatus is the same as ExtractUnstructured except
// that it extracts the status subresource applied configuration.
// Experimental!
func (e *extractor) ExtractStatus(object *unstructured.Unstructured, fieldManager string) (*unstructured.Unstructured, error) {
	return e.ExtractStatusWithContext(context.Background(), object, fieldManager) //nolint:forbidigo
}

// ExtractStatusWithContext is like ExtractStatus, with a context.
func (e *extractor) ExtractStatusWithContext(ctx context.Context, object *unstructured.Unstructured, fieldManager string) (*unstructured.Unstructured, error) {
	return e.extractUnstructured(ctx, object, fieldManager, "status")
}

func (e *extractor) extractUnstructured(ctx context.Context, object *unstructured.Unstructured, fieldManager string, subresource string) (*unstructured.Unstructured, error) {
	gvk := object.GetObjectKind().GroupVersionKind()
	objectType, err := e.cache.objectTypeForGVK(ctx, gvk)
	if err != nil {
		return nil, fmt.Errorf("failed to fetch the objectType: %w", err)
	}
	result := &unstructured.Unstructured{}
	err = managedfields.ExtractInto(object, *objectType, fieldManager, result, subresource) //nolint:forbidigo
	if err != nil {
		return nil, fmt.Errorf("failed calling ExtractInto for unstructured: %w", err)
	}
	result.SetName(object.GetName())
	result.SetNamespace(object.GetNamespace())
	result.SetKind(object.GetKind())
	result.SetAPIVersion(object.GetAPIVersion())
	return result, nil
}
