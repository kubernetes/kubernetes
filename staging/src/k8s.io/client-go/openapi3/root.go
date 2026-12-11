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

package openapi3

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sort"
	"strings"
	"sync"

	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/client-go/openapi"
	"k8s.io/kube-openapi/pkg/spec3"
)

// Root interface defines functions implemented against the root
// OpenAPI V3 document. The root OpenAPI V3 document maps the
// API Server relative url for all GroupVersions to the relative
// url for the OpenAPI relative url. Example for single GroupVersion
// apps/v1:
//
//	"apis/apps/v1": {
//	    "ServerRelativeURL": "/openapi/v3/apis/apps/v1?hash=<HASH>"
//	}
//
// RootWithContext is a better alternative because it supports contextual logging and cancellation.
type Root interface {
	// GroupVersions returns every GroupVersion for which there is an
	// OpenAPI V3 GroupVersion document. Returns an error for problems
	// retrieving or parsing the OpenAPI V3 root document.
	//
	//logcheck:context // GroupVersionsWithContext should be used instead of GroupVersions in code which supports contextual logging.
	GroupVersions() ([]schema.GroupVersion, error)
	// GVSpec returns the specification for all the resources in a
	// GroupVersion as a pointer to a spec3.OpenAPI struct.
	// Returns an error for problems retrieving or parsing the root
	// document or GroupVersion OpenAPI V3 document.
	//
	//logcheck:context // GVSpecWithContext should be used instead of GVSpec in code which supports contextual logging.
	GVSpec(gv schema.GroupVersion) (*spec3.OpenAPI, error)
	// GVSpecAsMap returns the specification for all the resources in a
	// GroupVersion as unstructured bytes. Returns an error for
	// problems retrieving or parsing the root or GroupVersion
	// OpenAPI V3 document.
	//
	//logcheck:context // GVSpecAsMapWithContext should be used instead of GVSpecAsMap in code which supports contextual logging.
	GVSpecAsMap(gv schema.GroupVersion) (map[string]interface{}, error)
}

// RootWithContext is the same as Root, but its methods take a context
// which supports contextual logging and cancellation.
type RootWithContext interface {
	// GroupVersionsWithContext returns every GroupVersion for which there is an
	// OpenAPI V3 GroupVersion document. Returns an error for problems
	// retrieving or parsing the OpenAPI V3 root document.
	GroupVersionsWithContext(ctx context.Context) ([]schema.GroupVersion, error)
	// GVSpecWithContext returns the specification for all the resources in a
	// GroupVersion as a pointer to a spec3.OpenAPI struct.
	// Returns an error for problems retrieving or parsing the root
	// document or GroupVersion OpenAPI V3 document.
	GVSpecWithContext(ctx context.Context, gv schema.GroupVersion) (*spec3.OpenAPI, error)
	// GVSpecAsMapWithContext returns the specification for all the resources in a
	// GroupVersion as unstructured bytes. Returns an error for
	// problems retrieving or parsing the root or GroupVersion
	// OpenAPI V3 document.
	GVSpecAsMapWithContext(ctx context.Context, gv schema.GroupVersion) (map[string]interface{}, error)
}

// ToRootWithContext returns a RootWithContext for r.
// If r already implements RootWithContext, it is returned as is.
func ToRootWithContext(r Root) RootWithContext {
	if r == nil {
		return nil
	}
	if r, ok := r.(RootWithContext); ok {
		return r
	}
	return &rootWrapper{delegate: r}
}

type rootWrapper struct {
	delegate Root
}

func (w *rootWrapper) GroupVersionsWithContext(ctx context.Context) ([]schema.GroupVersion, error) {
	//nolint:logcheck // Wrapper around a Root without context support.
	return w.delegate.GroupVersions()
}

func (w *rootWrapper) GVSpecWithContext(ctx context.Context, gv schema.GroupVersion) (*spec3.OpenAPI, error) {
	//nolint:logcheck // Wrapper around a Root without context support.
	return w.delegate.GVSpec(gv)
}

func (w *rootWrapper) GVSpecAsMapWithContext(ctx context.Context, gv schema.GroupVersion) (map[string]interface{}, error) {
	//nolint:logcheck // Wrapper around a Root without context support.
	return w.delegate.GVSpecAsMap(gv)
}

// root implements the Root and Resources interfaces, and encapsulates the
// fields to retrieve, store the parsed OpenAPI V3 root document.
type root struct {
	// OpenAPI client to retrieve the OpenAPI V3 documents.
	client openapi.ClientWithContext

	mu    sync.Mutex
	cache map[schema.GroupVersion]*gvCacheEntry
}

// Validate root implements the Root and RootWithContext interfaces.
var (
	_ Root            = &root{}
	_ RootWithContext = &root{}
)

// NewRoot returns a structure implementing the Root interface,
// created with the passed rest client.
// Prefer NewRootAndResources when GVK-indexed Resources lookups are also needed.
//
// NewRootWithContext is a better alternative because it supports contextual logging and cancellation.
//
//logcheck:context // Use NewRootWithContext instead of NewRoot in code which supports contextual logging.
func NewRoot(client openapi.Client) Root {
	return &root{client: openapi.ToClientWithContext(client)}
}

// NewRootWithContext returns a structure implementing the RootWithContext interface,
// created with the passed rest client.
// Prefer NewRootAndResourcesWithContext when GVK-indexed Resources lookups are also needed.
func NewRootWithContext(client openapi.ClientWithContext) RootWithContext {
	return &root{client: client}
}

func (r *root) GroupVersions() ([]schema.GroupVersion, error) {
	return r.GroupVersionsWithContext(context.Background())
}

func (r *root) GroupVersionsWithContext(ctx context.Context) ([]schema.GroupVersion, error) {
	paths, err := r.client.PathsWithContext(ctx)
	if err != nil {
		return nil, err
	}
	// Example GroupVersion API path: "apis/apps/v1"
	gvs := make([]schema.GroupVersion, 0, len(paths))
	for gvAPIPath := range paths {
		gv, err := pathToGroupVersion(gvAPIPath)
		if err != nil {
			// Ignore paths which do not parse to GroupVersion
			continue
		}
		gvs = append(gvs, gv)
	}
	// Sort GroupVersions alphabetically
	sort.Slice(gvs, func(i, j int) bool {
		return gvs[i].String() < gvs[j].String()
	})
	return gvs, nil
}

func (r *root) GVSpec(gv schema.GroupVersion) (*spec3.OpenAPI, error) {
	return r.GVSpecWithContext(context.Background(), gv)
}

func (r *root) GVSpecWithContext(ctx context.Context, gv schema.GroupVersion) (*spec3.OpenAPI, error) {
	openAPISchemaBytes, err := r.retrieveGVBytes(ctx, gv)
	if err != nil {
		return nil, err
	}
	// Unmarshal the downloaded Group/Version bytes into the spec3.OpenAPI struct.
	var parsedV3Schema spec3.OpenAPI
	err = json.Unmarshal(openAPISchemaBytes, &parsedV3Schema)
	return &parsedV3Schema, err
}

func (r *root) GVSpecAsMap(gv schema.GroupVersion) (map[string]interface{}, error) {
	return r.GVSpecAsMapWithContext(context.Background(), gv)
}

func (r *root) GVSpecAsMapWithContext(ctx context.Context, gv schema.GroupVersion) (map[string]interface{}, error) {
	gvOpenAPIBytes, err := r.retrieveGVBytes(ctx, gv)
	if err != nil {
		return nil, err
	}
	// GroupVersion bytes into unstructured map[string] -> empty interface.
	var gvMap map[string]interface{}
	err = json.Unmarshal(gvOpenAPIBytes, &gvMap)
	return gvMap, err
}

// retrieveGVBytes returns the schema for a passed GroupVersion as an
// unstructured slice of bytes or an error if there is a problem downloading
// or if the passed GroupVersion is not supported.
func (r *root) retrieveGVBytes(ctx context.Context, gv schema.GroupVersion) ([]byte, error) {
	paths, err := r.client.PathsWithContext(ctx)
	if err != nil {
		return nil, err
	}
	apiPath := gvToAPIPath(gv)
	gvOpenAPI, found := paths[apiPath]
	if !found {
		return nil, &GroupVersionNotFoundError{gv: gv}
	}
	return fetchGVBytes(ctx, gv, gvOpenAPI)
}

// fetchGVBytes downloads the OpenAPI V3 document for gv. A GroupVersion listed
// in the root document can stop being served before its document is fetched
// (for example, a CRD deleted or re-created, or an APIService removed, before
// the server's root listing refreshes), so a 404 or an empty body is reported
// as *GroupVersionNotFoundError, the same as a GroupVersion missing from the
// root document.
func fetchGVBytes(ctx context.Context, gv schema.GroupVersion, gvOpenAPI openapi.GroupVersionWithContext) ([]byte, error) {
	b, err := gvOpenAPI.SchemaWithContext(ctx, runtime.ContentTypeJSON)
	if apierrors.IsNotFound(err) {
		return nil, &GroupVersionNotFoundError{gv: gv, err: err}
	}
	if err != nil {
		return nil, err
	}
	if len(b) == 0 {
		return nil, &GroupVersionNotFoundError{gv: gv, err: errors.New("empty OpenAPI V3 document")}
	}
	return b, nil
}

// gvToAPIPath maps the passed GroupVersion to a relative api
// server url. Example:
//
//	GroupVersion{Group: "apps", Version: "v1"} -> "apis/apps/v1".
func gvToAPIPath(gv schema.GroupVersion) string {
	var resourcePath string
	if len(gv.Group) == 0 {
		resourcePath = fmt.Sprintf("api/%s", gv.Version)
	} else {
		resourcePath = fmt.Sprintf("apis/%s/%s", gv.Group, gv.Version)
	}
	return resourcePath
}

// pathToGroupVersion is a helper function parsing the passed relative
// url into a GroupVersion.
//
//	Example: apis/apps/v1 -> GroupVersion{Group: "apps", Version: "v1"}
//	Example: api/v1 -> GroupVersion{Group: "", Version: "v1"}
func pathToGroupVersion(path string) (schema.GroupVersion, error) {
	var gv schema.GroupVersion
	parts := strings.Split(path, "/")
	if len(parts) < 2 {
		return gv, fmt.Errorf("Unable to parse api relative path: %s", path)
	}
	apiPrefix := parts[0]
	if apiPrefix == "apis" {
		// Example: apis/apps (without version)
		if len(parts) < 3 {
			return gv, fmt.Errorf("Group without Version not allowed")
		}
		gv.Group = parts[1]
		gv.Version = parts[2]
	} else if apiPrefix == "api" {
		gv.Version = parts[1]
	} else {
		return gv, fmt.Errorf("Unable to parse api relative path: %s", path)
	}
	return gv, nil
}

// Encapsulates GroupVersion not found as one of the paths
// at OpenAPI V3 endpoint, or listed there but not served.
type GroupVersionNotFoundError struct {
	gv schema.GroupVersion
	// err is the underlying cause when the GroupVersion was listed in the
	// root document but its document was not served; nil otherwise.
	err error
}

func (r *GroupVersionNotFoundError) Error() string {
	return fmt.Sprintf("GroupVersion (%v) not found as OpenAPI V3 path", r.gv)
}

// Unwrap returns the underlying cause (for example, the server's 404), so
// callers can still inspect it with errors.Is and errors.As.
func (r *GroupVersionNotFoundError) Unwrap() error {
	return r.err
}
