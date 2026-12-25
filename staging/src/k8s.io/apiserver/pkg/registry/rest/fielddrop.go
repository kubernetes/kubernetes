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

package rest

import (
	"context"
	"fmt"
	"maps"
	"reflect"
	"sync"

	apiequality "k8s.io/apimachinery/pkg/api/equality"
	"k8s.io/apimachinery/pkg/api/operation"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/component-base/featuregate"
)

type versionedObjectCacheKey struct{}

type versionedObjectCacheEntryKey struct {
	scheme *runtime.Scheme
	gv     schema.GroupVersion
	srcPtr uintptr
}

type cachedVersionedObject struct {
	versionedObjectCacheEntryKey
	versioned runtime.Object
}

type cachedResolvedOptions struct {
	versionedObjectCacheEntryKey
	// explicit is compared on lookup because PrepareForCreate or PrepareForUpdate
	// may change the strategy's options.
	explicit map[string]bool
	options  map[string]bool
	inUse    map[string]bool
}

// versionedObjectCache reuses the converted old object and resolved options
// between field dropping and validation.
type versionedObjectCache struct {
	mu      sync.Mutex
	entries []cachedVersionedObject
	options []cachedResolvedOptions
}

func withVersionedObjectCache(ctx context.Context) context.Context {
	if ctx.Value(versionedObjectCacheKey{}) != nil {
		return ctx
	}
	return context.WithValue(ctx, versionedObjectCacheKey{}, &versionedObjectCache{})
}

func versionedObjectCacheFrom(ctx context.Context) *versionedObjectCache {
	cache, _ := ctx.Value(versionedObjectCacheKey{}).(*versionedObjectCache)
	return cache
}

func cacheEntryKey(scheme *runtime.Scheme, gv schema.GroupVersion, obj runtime.Object) (versionedObjectCacheEntryKey, bool) {
	if obj == nil {
		return versionedObjectCacheEntryKey{}, false
	}
	v := reflect.ValueOf(obj)
	if v.Kind() != reflect.Pointer {
		return versionedObjectCacheEntryKey{}, false
	}
	return versionedObjectCacheEntryKey{scheme: scheme, gv: gv, srcPtr: v.Pointer()}, true
}

func (c *versionedObjectCache) get(scheme *runtime.Scheme, gv schema.GroupVersion, obj runtime.Object) (runtime.Object, bool) {
	key, ok := cacheEntryKey(scheme, gv, obj)
	if !ok {
		return nil, false
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	for _, entry := range c.entries {
		if entry.versionedObjectCacheEntryKey == key {
			return entry.versioned, true
		}
	}
	return nil, false
}

func (c *versionedObjectCache) set(scheme *runtime.Scheme, gv schema.GroupVersion, obj, versioned runtime.Object) {
	key, ok := cacheEntryKey(scheme, gv, obj)
	if !ok {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	for i := range c.entries {
		if c.entries[i].versionedObjectCacheEntryKey == key {
			c.entries[i].versioned = versioned
			return
		}
	}
	c.entries = append(c.entries, cachedVersionedObject{versionedObjectCacheEntryKey: key, versioned: versioned})
}

func (c *versionedObjectCache) getOptions(scheme *runtime.Scheme, gv schema.GroupVersion, obj runtime.Object, explicit map[string]bool) (map[string]bool, map[string]bool, bool) {
	key, ok := cacheEntryKey(scheme, gv, obj)
	if !ok {
		return nil, nil, false
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	for _, entry := range c.options {
		if entry.versionedObjectCacheEntryKey == key && maps.Equal(entry.explicit, explicit) {
			return entry.options, entry.inUse, true
		}
	}
	return nil, nil, false
}

func (c *versionedObjectCache) setOptions(scheme *runtime.Scheme, gv schema.GroupVersion, obj runtime.Object, explicit, options, inUse map[string]bool) {
	key, ok := cacheEntryKey(scheme, gv, obj)
	if !ok {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	for i := range c.options {
		if c.options[i].versionedObjectCacheEntryKey == key {
			c.options[i].explicit = explicit
			c.options[i].options = options
			c.options[i].inUse = inUse
			return
		}
	}
	c.options = append(c.options, cachedResolvedOptions{versionedObjectCacheEntryKey: key, explicit: explicit, options: options, inUse: inUse})
}

func cachedResolvedOptionsFrom(ctx context.Context, scheme *runtime.Scheme, gv schema.GroupVersion, obj runtime.Object, explicit map[string]bool) (map[string]bool, map[string]bool, bool) {
	cache := versionedObjectCacheFrom(ctx)
	if cache == nil {
		return nil, nil, false
	}
	return cache.getOptions(scheme, gv, obj, explicit)
}

func cacheResolvedOptions(ctx context.Context, scheme *runtime.Scheme, gv schema.GroupVersion, obj runtime.Object, explicit, options, inUse map[string]bool) {
	if cache := versionedObjectCacheFrom(ctx); cache != nil {
		cache.setOptions(scheme, gv, obj, explicit, options, inUse)
	}
}

func convertToVersionCached(ctx context.Context, scheme *runtime.Scheme, obj runtime.Object, gv schema.GroupVersion) (runtime.Object, error) {
	if cache := versionedObjectCacheFrom(ctx); cache != nil {
		if cached, ok := cache.get(scheme, gv, obj); ok {
			return cached, nil
		}
		versioned, err := scheme.UnsafeConvertToVersion(obj, gv)
		if err != nil {
			return nil, err
		}
		cache.set(scheme, gv, obj, versioned)
		return versioned, nil
	}
	return scheme.UnsafeConvertToVersion(obj, gv)
}

// DeclarativeDropFieldsStrategy defines how a strategy may opt-in to declarative field dropping.
// BeforeCreate and BeforeUpdate invoke it before PrepareForCreate or PrepareForUpdate.
type DeclarativeDropFieldsStrategy interface {
	// DropFieldsDeclaratively clears disabled fields on obj using generated
	// field-dropping functions. Callers must reject the request if this returns an
	// error.
	DropFieldsDeclaratively(ctx context.Context, obj, oldObj runtime.Object, opType operation.Type, config DeclarativeValidationConfig) error
}

// DeclarativeFieldDropper is an implementation of DeclarativeDropFieldsStrategy that
// provides a convenient way for a strategy to opt-in to declarative field dropping.
//
// For example:
//
//		type podStrategy struct {
//		  rest.DeclarativeFieldDropper
//		  names.NameGenerator
//		}
//	    var Strategy = podStrategy{rest.DeclarativeFieldDropper{Scheme: legacyscheme.Scheme}, names.SimpleNameGenerator}
//
// Once a strategy opts-in this way, any generated declarative field dropping code is run automatically.
type DeclarativeFieldDropper struct {
	*runtime.Scheme
	// FeatureGate is used to look up +k8s:dropField options not already set in
	// DeclarativeValidationConfig.Options. If nil, utilfeature.DefaultFeatureGate is used.
	FeatureGate featuregate.FeatureGate
}

func (d DeclarativeFieldDropper) DropFieldsDeclaratively(ctx context.Context, obj, oldObj runtime.Object, opType operation.Type, config DeclarativeValidationConfig) error {
	if d.Scheme == nil {
		return nil
	}
	gv, subresources, err := requestInfo(ctx, config.SubresourceGVKMapper)
	if err != nil {
		return fmt.Errorf("declarative field dropping: %w", err)
	}
	gvks, _, err := d.Scheme.ObjectKinds(obj)
	if err != nil {
		return fmt.Errorf("declarative field dropping: %w", err)
	}
	if len(gvks) == 0 {
		return fmt.Errorf("declarative field dropping: no kind registered for %T", obj)
	}
	gvk := gv.WithKind(gvks[0].Kind)
	if !d.Scheme.HasDropFields(gvk) {
		return nil
	}
	// Do not cache obj because PrepareForCreate or PrepareForUpdate may mutate it before validation.
	versionedObj, err := d.Scheme.UnsafeConvertToVersion(obj, gv)
	if err != nil {
		return fmt.Errorf("declarative field dropping: converting %T to %s: %w", obj, gvk, err)
	}
	var versionedOldObj runtime.Object
	if oldObj != nil {
		versionedOldObj, err = convertToVersionCached(ctx, d.Scheme, oldObj, gv)
		if err != nil {
			return fmt.Errorf("declarative field dropping: converting old %T to %s: %w", oldObj, gvk, err)
		}
	}
	options, inUse, err := ResolveFeatureGateOptions(d.Scheme, featureGateOrDefault(d.FeatureGate), versionedObj, versionedOldObj, subresources, config.Options)
	if err != nil {
		return fmt.Errorf("declarative field dropping: %w", err)
	}
	cacheResolvedOptions(ctx, d.Scheme, gv, obj, config.Options, options, inUse)
	op := operation.Operation{Type: opType, Request: operation.Request{Subresources: subresources}, Options: options, InUse: inUse}
	if !d.Scheme.DropFields(op, versionedObj) {
		return nil
	}
	// UnsafeConvertToVersion returns obj directly when it is already the target
	// version.
	if versionedObj == obj {
		return nil
	}
	if err := d.Scheme.Convert(versionedObj, obj, nil); err != nil {
		return fmt.Errorf("declarative field dropping: converting %s back to %T: %w", gvk, obj, err)
	}
	// Convert back to the request's version to verify the dropped fields were actually cleared.
	check, err := d.Scheme.ConvertToVersion(obj, gv)
	if err != nil {
		return fmt.Errorf("declarative field dropping: re-converting %T to %s after drop: %w", obj, gvk, err)
	}
	check.GetObjectKind().SetGroupVersionKind(versionedObj.GetObjectKind().GroupVersionKind())
	if !apiequality.Semantic.DeepEqual(check, versionedObj) {
		return fmt.Errorf("declarative field dropping: the reverse conversion from %s to %T did not apply the dropped fields; reverse conversions must overwrite every field", gvk, obj)
	}
	return nil
}
