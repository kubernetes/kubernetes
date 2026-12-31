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

package apply

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/cli-runtime/pkg/resource"
	openapiclient "k8s.io/client-go/openapi"
	"k8s.io/client-go/openapi/openapitest"
	"k8s.io/client-go/openapi3"
	"k8s.io/client-go/rest/fake"
	cmdtesting "k8s.io/kubectl/pkg/cmd/testing"
)

func TestPreviewMigration(t *testing.T) {
	configMap := &meta.RESTMapping{
		Resource:         schema.GroupVersionResource{Version: "v1", Resource: "configmaps"},
		GroupVersionKind: schema.GroupVersionKind{Version: "v1", Kind: "ConfigMap"},
		Scope:            meta.RESTScopeNamespace,
	}
	deployment := &meta.RESTMapping{
		Resource:         schema.GroupVersionResource{Group: "apps", Version: "v1", Resource: "deployments"},
		GroupVersionKind: schema.GroupVersionKind{Group: "apps", Version: "v1", Kind: "Deployment"},
		Scope:            meta.RESTScopeNamespace,
	}
	widget := &meta.RESTMapping{
		Resource:         schema.GroupVersionResource{Group: "example.com", Version: "v1", Resource: "widgets"},
		GroupVersionKind: schema.GroupVersionKind{Group: "example.com", Version: "v1", Kind: "Widget"},
		Scope:            meta.RESTScopeNamespace,
	}

	const (
		lastApplied = `"annotations":{"kubectl.kubernetes.io/last-applied-configuration":"{}"}`

		cmApplied = `{"apiVersion":"v1","kind":"ConfigMap","metadata":{"name":"cm","namespace":"test"},"data":{"a":"1"}}`
		cmSSA     = `{"manager":"other","operation":"Apply","apiVersion":"v1","fieldsType":"FieldsV1","fieldsV1":{"f:data":{"f:a":{}}}}`
		cmCSA     = `{"manager":"kubectl-client-side-apply","operation":"Update","apiVersion":"v1","fieldsType":"FieldsV1","fieldsV1":{"f:data":{".":{},"f:a":{},"f:b":{}},"f:metadata":{"f:annotations":{".":{},"f:kubectl.kubernetes.io/last-applied-configuration":{}}}}}`
		cmV1beta1 = `{"manager":"legacy","operation":"Update","apiVersion":"v1beta1","fieldsType":"FieldsV1","fieldsV1":{"f:metadata":{"f:labels":{"f:x":{}}}}}`

		// The server left status out of the managed fields of "other"
		// because Deployment has a status subresource.
		deployApplied = `{"apiVersion":"apps/v1","kind":"Deployment","metadata":{"name":"d","namespace":"test"},
"spec":{"selector":{"matchLabels":{"app":"d"}},"template":{"metadata":{"labels":{"app":"d"}},"spec":{"containers":[{"name":"c","image":"i"}]}}},
"status":{"replicas":2}}`
		deployFields = `{"f:spec":{"f:selector":{},"f:template":{"f:metadata":{"f:labels":{"f:app":{}}},"f:spec":{"f:containers":{"k:{\"name\":\"c\"}":{".":{},"f:image":{},"f:name":{}}}}}}}`
		deployLive   = `{"apiVersion":"apps/v1","kind":"Deployment","metadata":{"name":"d","namespace":"test","resourceVersion":"1",` + lastApplied + `,"managedFields":[
{"manager":"other","operation":"Apply","apiVersion":"apps/v1","fieldsType":"FieldsV1","fieldsV1":` + deployFields + `},
{"manager":"kubectl-client-side-apply","operation":"Update","apiVersion":"apps/v1","fieldsType":"FieldsV1","fieldsV1":{"f:metadata":{"f:annotations":{".":{},"f:kubectl.kubernetes.io/last-applied-configuration":{}}},
"f:spec":{"f:selector":{},"f:template":{"f:metadata":{"f:labels":{".":{},"f:app":{}}},"f:spec":{"f:containers":{"k:{\"name\":\"c\"}":{".":{},"f:image":{},"f:name":{}},"k:{\"name\":\"old\"}":{".":{},"f:image":{},"f:name":{}}}}}}}},
{"manager":"kube-controller-manager","operation":"Update","apiVersion":"apps/v1","fieldsType":"FieldsV1","fieldsV1":{"f:status":{"f:replicas":{}}},"subresource":"status"}]},
"spec":{"selector":{"matchLabels":{"app":"d"}},"template":{"metadata":{"labels":{"app":"d"}},"spec":{"containers":[{"name":"c","image":"i"},{"name":"old","image":"i"}]}}},
"status":{"replicas":1}}`

		widgetSpec   = `{"f:spec":{"f:a":{}}}`
		widgetStatus = `{"f:spec":{"f:a":{}},"f:status":{"f:phase":{}}}`
	)
	cmLive := func(managedFields string) string {
		return `{"apiVersion":"v1","kind":"ConfigMap","metadata":{"name":"cm","namespace":"test","resourceVersion":"1",` + lastApplied +
			`,"managedFields":[` + managedFields + `]},"data":{"a":"1","b":"2"}}`
	}
	widgetApplied := func(phase string) string {
		return `{"apiVersion":"example.com/v1","kind":"Widget","metadata":{"name":"w","namespace":"test"},"spec":{"a":"1"},"status":{"phase":"` + phase + `"}}`
	}
	// widgetLive returns a Widget whose managed fields of "other" are
	// otherFields, or none if otherFields is empty, and whose status is
	// written by a controller.
	widgetLive := func(otherFields, controllerSubresource string) string {
		other := ""
		if otherFields != "" {
			other = `{"manager":"other","operation":"Apply","apiVersion":"example.com/v1","fieldsType":"FieldsV1","fieldsV1":` + otherFields + `},`
		}
		return `{"apiVersion":"example.com/v1","kind":"Widget","metadata":{"name":"w","namespace":"test","resourceVersion":"1",` + lastApplied + `,"managedFields":[
` + other + `
{"manager":"kubectl-client-side-apply","operation":"Update","apiVersion":"example.com/v1","fieldsType":"FieldsV1","fieldsV1":{"f:metadata":{"f:annotations":{".":{},"f:kubectl.kubernetes.io/last-applied-configuration":{}}},"f:spec":{".":{},"f:a":{},"f:b":{}}}},
{"manager":"controller","operation":"Update","apiVersion":"example.com/v1","fieldsType":"FieldsV1","fieldsV1":{"f:status":{".":{},"f:phase":{}}},"subresource":"` + controllerSubresource + `"}]},
"spec":{"a":"1","b":"2"},"status":{"phase":"old"}}`
	}

	openAPI, err := FakeOpenAPISchema.OpenAPIV3ClientFunc()
	require.NoError(t, err)
	fakeClient := func(path string, doc []byte) openapiclient.Client {
		c := openapitest.NewFakeClient()
		c.PathsMap[path] = &countingGroupVersion{delegate: openapitest.FakeGroupVersion{GVSpec: doc}}
		return c
	}
	crd := fakeClient("apis/example.com/v1", widgetOpenAPIV3(t))
	noSchemas := fakeClient("api/v1", []byte(`{"openapi":"3.0.0","info":{"title":"Kubernetes","version":"v1"},"paths":{}}`))

	tests := []struct {
		name    string
		mapping *meta.RESTMapping
		root    openapi3.RootAndResources
		applied string
		live    string
		// Status code of the dry-run update.
		updateStatus int
		// wantPath is a field of the result and want is its value. A nil
		// want means that obj is returned unchanged.
		wantPath     []string
		want         interface{}
		wantManagers []string
		// wantGone is a field that must not be in the result.
		wantGone []string
		// wantApplied is the managed fields of "other" in the result.
		wantApplied string
		wantErr     string
	}{
		{
			name:         "migrates and prunes",
			mapping:      configMap,
			root:         openapi3.NewRootAndResources(openAPI),
			applied:      cmApplied,
			live:         cmLive(cmSSA + "," + cmCSA),
			wantPath:     []string{"data"},
			want:         map[string]interface{}{"a": "1"},
			wantManagers: []string{"other/Apply"},
			wantApplied:  `{"f:data":{"f:a":{}}}`,
		},
		{
			name:    "no client-side apply manager",
			mapping: configMap,
			root:    openapi3.NewRootAndResources(openAPI),
			applied: cmApplied,
			live:    cmLive(cmSSA),
		},
		{
			name:    "manager recorded at another version",
			mapping: configMap,
			root:    openapi3.NewRootAndResources(openAPI),
			applied: cmApplied,
			live:    cmLive(cmSSA + "," + cmCSA + "," + cmV1beta1),
			wantErr: "managed fields recorded at v1beta1 cannot be converted to v1 locally",
		},
		{
			name:    "no OpenAPI V3",
			mapping: configMap,
			applied: cmApplied,
			live:    cmLive(cmSSA + "," + cmCSA),
			wantErr: "OpenAPI V3 is not available",
		},
		{
			name:    "no schema for the group version",
			mapping: configMap,
			root:    openapi3.NewRootAndResources(openapitest.NewFakeClient()),
			applied: cmApplied,
			live:    cmLive(cmSSA + "," + cmCSA),
			wantErr: "not found",
		},
		{
			name:    "no schemas in the group version document",
			mapping: configMap,
			root:    openapi3.NewRootAndResources(noSchemas),
			applied: cmApplied,
			live:    cmLive(cmSSA + "," + cmCSA),
			wantErr: "no corresponding type for /v1, Kind=ConfigMap",
		},
		{
			name:         "update rejected",
			mapping:      configMap,
			root:         openapi3.NewRootAndResources(openAPI),
			applied:      cmApplied,
			live:         cmLive(cmSSA + "," + cmCSA),
			updateStatus: http.StatusForbidden,
			wantErr:      "dry-run update: configmaps \"cm\" is forbidden",
		},
		{
			name:         "status left out by the server",
			mapping:      deployment,
			root:         openapi3.NewRootAndResources(openAPI),
			applied:      deployApplied,
			live:         deployLive,
			wantPath:     []string{"spec", "template", "spec", "containers"},
			want:         []interface{}{map[string]interface{}{"name": "c", "image": "i"}},
			wantManagers: []string{"other/Apply", "kube-controller-manager/Update"},
			wantApplied:  deployFields,
		},
		{
			name:         "custom resource, status left out by the server",
			mapping:      widget,
			root:         openapi3.NewRootAndResources(crd),
			applied:      widgetApplied("new"),
			live:         widgetLive(widgetSpec, "status"),
			wantPath:     []string{"spec"},
			want:         map[string]interface{}{"a": "1"},
			wantManagers: []string{"other/Apply", "controller/Update"},
			wantApplied:  widgetSpec,
		},
		{
			name:         "custom resource, status applied by the server",
			mapping:      widget,
			root:         openapi3.NewRootAndResources(crd),
			applied:      widgetApplied("old"),
			live:         widgetLive(widgetStatus, ""),
			wantPath:     []string{"spec"},
			want:         map[string]interface{}{"a": "1"},
			wantManagers: []string{"other/Apply", "controller/Update"},
			wantApplied:  widgetStatus,
		},
		{
			// The server records no field for "other" and drops its entry.
			name:         "custom resource, only status applied",
			mapping:      widget,
			root:         openapi3.NewRootAndResources(crd),
			applied:      `{"apiVersion":"example.com/v1","kind":"Widget","metadata":{"name":"w","namespace":"test"},"status":{"phase":"old"}}`,
			live:         widgetLive("", "status"),
			wantPath:     []string{"status"},
			want:         map[string]interface{}{"phase": "old"},
			wantGone:     []string{"spec"},
			wantManagers: []string{"controller/Update"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			client := &fake.RESTClient{
				NegotiatedSerializer: resource.UnstructuredPlusDefaultContentConfig().NegotiatedSerializer,
				Client: fake.CreateHTTPClient(func(req *http.Request) (*http.Response, error) {
					require.Equal(t, http.MethodPut, req.Method)
					require.Equal(t, "All", req.URL.Query().Get("dryRun"))
					if tc.updateStatus != 0 {
						body := []byte(`{"kind":"Status","apiVersion":"v1","status":"Failure","reason":"Forbidden","code":403,"message":"configmaps \"cm\" is forbidden"}`)
						return &http.Response{StatusCode: tc.updateStatus, Header: cmdtesting.DefaultHeader(), Body: io.NopCloser(bytes.NewReader(body))}, nil
					}
					body, err := io.ReadAll(req.Body)
					require.NoError(t, err)
					// Add an entry like the server does for an update.
					u := &unstructured.Unstructured{}
					require.NoError(t, json.Unmarshal(body, &u.Object))
					u.SetManagedFields(append(u.GetManagedFields(), metav1.ManagedFieldsEntry{Manager: "dry-run-update", Operation: metav1.ManagedFieldsOperationUpdate}))
					body, err = json.Marshal(u)
					require.NoError(t, err)
					return &http.Response{StatusCode: http.StatusOK, Header: cmdtesting.DefaultHeader(), Body: io.NopCloser(bytes.NewReader(body))}, nil
				}),
			}
			// The update must be a dry run even if the helper is not.
			helper := resource.NewHelper(client, tc.mapping)
			live := &unstructured.Unstructured{}
			require.NoError(t, json.Unmarshal([]byte(tc.live), &live.Object))

			got, err := PreviewMigration(helper, tc.root, live, []byte(tc.applied), "other", false)
			if tc.wantErr != "" {
				require.ErrorContains(t, err, tc.wantErr)
				return
			}
			require.NoError(t, err)
			if tc.want == nil {
				require.Same(t, live, got)
				return
			}
			u := got.(*unstructured.Unstructured)
			value, _, _ := unstructured.NestedFieldNoCopy(u.Object, tc.wantPath...)
			require.Equal(t, tc.want, value)
			if tc.wantGone != nil {
				_, found, _ := unstructured.NestedFieldNoCopy(u.Object, tc.wantGone...)
				require.False(t, found, "%v must be removed", tc.wantGone)
			}
			require.Empty(t, u.GetAnnotations(), "the annotation was owned by client-side apply only")
			managers := []string{}
			for _, entry := range u.GetManagedFields() {
				managers = append(managers, entry.Manager+"/"+string(entry.Operation))
				if entry.Manager == "other" && tc.wantApplied != "" {
					require.JSONEq(t, tc.wantApplied, entry.FieldsV1.String())
				}
			}
			require.ElementsMatch(t, tc.wantManagers, managers)
		})
	}
}

// widgetOpenAPIV3 returns an OpenAPI V3 document shaped like the one the
// server publishes for a custom resource.
func widgetOpenAPIV3(t *testing.T) []byte {
	t.Helper()
	apps := map[string]interface{}{}
	require.NoError(t, json.Unmarshal(fakeOpenAPIV3AppsV1.SchemaBytesOrDie(), &apps))
	schemas := map[string]interface{}{}
	for name, s := range apps["components"].(map[string]interface{})["schemas"].(map[string]interface{}) {
		if strings.HasPrefix(name, "io.k8s.apimachinery.pkg.apis.meta.v1.") {
			schemas[name] = s
		}
	}
	var widget interface{}
	require.NoError(t, json.Unmarshal([]byte(`{
"type":"object",
"x-kubernetes-group-version-kind":[{"group":"example.com","kind":"Widget","version":"v1"}],
"properties":{
  "apiVersion":{"type":"string"},
  "kind":{"type":"string"},
  "metadata":{"allOf":[{"$ref":"#/components/schemas/io.k8s.apimachinery.pkg.apis.meta.v1.ObjectMeta"}]},
  "spec":{"type":"object","properties":{"a":{"type":"string"},"b":{"type":"string"}}},
  "status":{"type":"object","properties":{"phase":{"type":"string"}}}}}`), &widget))
	schemas["com.example.v1.Widget"] = widget
	doc, err := json.Marshal(map[string]interface{}{
		"openapi":    "3.0.0",
		"info":       map[string]interface{}{"title": "Kubernetes CRD Swagger", "version": "v0.1.0"},
		"paths":      map[string]interface{}{"/apis/example.com/v1/namespaces/{namespace}/widgets/{name}": map[string]interface{}{}},
		"components": map[string]interface{}{"schemas": schemas},
	})
	require.NoError(t, err)
	return doc
}
