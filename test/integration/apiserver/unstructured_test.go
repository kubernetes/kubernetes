/*
Copyright 2024 The Kubernetes Authors.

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

package apiserver

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"testing"

	"golang.org/x/net/http2"

	appsv1 "k8s.io/api/apps/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	appsv1applyconfigurations "k8s.io/client-go/applyconfigurations/apps/v1"
	clientset "k8s.io/client-go/kubernetes"
	"k8s.io/client-go/rest"
	kubeapiservertesting "k8s.io/kubernetes/cmd/kube-apiserver/app/testing"
	"k8s.io/kubernetes/test/integration/framework"
)

// TestRequestObjectConvertibleToUnstructured tests that write requests fail if the request object
// is not convertible to unstructured. The ability to convert an object to unstructured ensures that
// it can be encoded as JSON and that field managers can be determined.
func TestRequestObjectConvertibleToUnstructured(t *testing.T) {
	server := kubeapiservertesting.StartTestServerOrDie(t, nil, []string{}, framework.SharedEtcd())
	defer server.TearDownFn()

	for i, raw := range []string{
		``,
		`"`,
		`{`,
		`[`,
		`1z`,
		`z`,
	} {
		// The Protobuf request encoding is required. Invalid JSON cannot be embedded in a
		// JSON object or array without making the containing object or array also invalid.
		protoConfig := server.ClientConfig
		protoConfig.ContentConfig.ContentType = runtime.ContentTypeProtobuf
		protoConfig.ContentConfig.AcceptContentTypes = runtime.ContentTypeProtobuf
		protoClient, err := clientset.NewForConfig(protoConfig)
		if err != nil {
			t.Fatalf("unexpected error creating proto client: %v", err)
		}

		createError := new(http2.StreamError)
		if _, err := protoClient.AppsV1().ControllerRevisions("default").Create(context.TODO(), &appsv1.ControllerRevision{
			ObjectMeta: metav1.ObjectMeta{
				Name: fmt.Sprintf("test-revision-create-%d", i),
			},
			Data: runtime.RawExtension{Raw: []byte(raw)},
		}, metav1.CreateOptions{}); errors.As(err, createError) && createError.Code == http2.ErrCodeInternal {
			t.Logf("create returned internal error as expected with rawextension %#v: %v", raw, err)
		} else {
			t.Errorf("create returned unexpected error: %#v", err)
		}

		var marshalerError *json.MarshalerError
		if _, err := protoClient.AppsV1().ControllerRevisions("default").Apply(context.TODO(), appsv1applyconfigurations.ControllerRevision("test-revision-apply", "default").
			WithData(runtime.RawExtension{Raw: []byte(raw)}),
			metav1.ApplyOptions{}); errors.As(err, &marshalerError) {
			// In this case the error is currently client-side, since apply request
			// bodies must be encoded as JSON. Included here to cover the future
			// possibility of Protobuf-encoded apply configurations.
			t.Logf("apply returned client-side marshaler error as expected with rawextension %#v: %v", raw, err)
		} else {
			t.Errorf("apply returned unexpected error: %#v", err)
		}

		// Create an object to be updated. If the object does not exist, then the update
		// will short-circuit on "not found" before it encounters the error that is
		// interesting to this test.
		existing, err := protoClient.AppsV1().ControllerRevisions("default").Create(context.TODO(), &appsv1.ControllerRevision{
			ObjectMeta: metav1.ObjectMeta{
				Name: fmt.Sprintf("test-revision-update-%d", i),
			},
			Data: runtime.RawExtension{Raw: []byte(`{}`)},
		}, metav1.CreateOptions{})
		if err != nil {
			t.Errorf("expected nil create error, got: %v", err)
			continue
		}

		updateError := new(http2.StreamError)
		existing.Data = runtime.RawExtension{Raw: []byte(raw)}
		if _, err := protoClient.AppsV1().ControllerRevisions(existing.Namespace).Update(context.TODO(), existing, metav1.UpdateOptions{}); errors.As(err, updateError) && updateError.Code == http2.ErrCodeInternal {
			t.Logf("update returned internal error as expected with rawextension %#v: %v", raw, err)
		} else {
			t.Errorf("update returned unexpected error: %#v", err)
		}
	}
}

func TestApplyPreservesOpaqueLargeInteger(t *testing.T) {
	server := kubeapiservertesting.StartTestServerOrDie(t, nil, nil, framework.SharedEtcd())
	defer server.TearDownFn()
	config := *server.ClientConfig
	config.AcceptContentTypes = runtime.ContentTypeJSON
	client := clientset.NewForConfigOrDie(&config).CoreV1().RESTClient()

	const number = "18446744073709551615"
	const revisions = "/apis/apps/v1/namespaces/default/controllerrevisions"
	const classes = "/apis/resource.k8s.io/v1/deviceclasses"
	const opaque = `{"opaque":{"driver":"example.com","parameters":{"id":` + number + `}}}`
	const revision = `,"revision":1,"data":{"id":` + number + `}`
	for _, tc := range []struct {
		name, path, version, kind string
		seed, patch, extraCheck   string
	}{
		{"deviceclass", classes, "resource.k8s.io/v1", "DeviceClass", `,"spec":{"config":[` + opaque + `]}`, `,"spec":{}`, `"generation":1,`},
		{"controllerrevision", revisions, "apps/v1", "ControllerRevision", revision, `,"revision":1`, ""},
		{"resourceclaim", "/apis/resource.k8s.io/v1/namespaces/default/resourceclaims", "resource.k8s.io/v1", "ResourceClaim", `,"spec":{"devices":{"requests":[{"name":"device","exactly":{"deviceClassName":"example"}}],"config":[` + opaque + `]}}`, "", ""},
		{"create-json", revisions, "apps/v1", "ControllerRevision", "", revision, `"f:data":{}`},
		{"create-yaml", revisions, "apps/v1", "ControllerRevision", "", "", `"f:data":{}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			jsonBody := func(metadata, fields string) []byte {
				return []byte(fmt.Sprintf(`{"apiVersion":%q,"kind":%q,"metadata":{"name":%q%s}%s}`, tc.version, tc.kind, tc.name, metadata, fields))
			}
			if tc.seed != "" {
				if err := client.Post().AbsPath(tc.path).SetHeader("Content-Type", runtime.ContentTypeJSON).Body(jsonBody("", tc.seed)).Do(t.Context()).Error(); err != nil {
					t.Fatal(err)
				}
			}
			patch := jsonBody(`,"labels":{"tier":"gpu"}`, tc.patch)
			if tc.name == "create-yaml" {
				patch = []byte("apiVersion: apps/v1\nkind: ControllerRevision\nmetadata: {name: create-yaml, labels: {tier: gpu}}\nrevision: 1\ndata: {id: " + number + "}\n")
			}
			var status int
			result := client.Patch(types.ApplyYAMLPatchType).AbsPath(tc.path, tc.name).Param("fieldManager", "apply").Body(patch).Do(t.Context()).StatusCode(&status)
			if err := result.Error(); err != nil || (tc.seed == "" && status != http.StatusCreated) {
				t.Fatalf("apply returned HTTP %d: %v", status, err)
			}
			stored, err := client.Get().AbsPath(tc.path, tc.name).DoRaw(t.Context())
			if err != nil {
				t.Fatal(err)
			}
			for _, want := range []string{`"id":` + number + `}`, `"tier":"gpu"`, tc.extraCheck} {
				if want != "" && !bytes.Contains(stored, []byte(want)) {
					t.Errorf("stored object missing %s: %s", want, stored)
				}
			}
		})
	}
	for _, tc := range []struct {
		name, initial, revision string
		wantInvalid             bool
	}{
		{"ordinary-json", `"data":{"z": 1, "a": 2},"revision":1`, "2", false},
		{"overflowing-revision", `"data":{"a":1},"revision":9223372036854775807`, "9223372036854775808", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			apply := func(manager, labels, fields string) rest.Result {
				patch := []byte(fmt.Sprintf(`{"apiVersion":"apps/v1","kind":"ControllerRevision","metadata":{"name":%q%s},%s}`, tc.name, labels, fields))
				return client.Patch(types.ApplyYAMLPatchType).AbsPath(revisions, tc.name).Param("fieldManager", manager).Param("force", "true").Body(patch).Do(t.Context())
			}
			if err := apply("creator", "", tc.initial).Error(); err != nil {
				t.Fatal(err)
			}
			result := apply("updater", `,"labels":{"tier":"gpu"}`, `"revision":`+tc.revision)
			if tc.wantInvalid {
				if err := result.Error(); !apierrors.IsInvalid(err) {
					t.Fatalf("overflowing revision: got %v, want invalid request", err)
				}
				return
			}
			var updated appsv1.ControllerRevision
			if err := result.Into(&updated); err != nil || fmt.Sprint(updated.Revision) != tc.revision {
				t.Fatalf("update returned revision %d, want %s: %v", updated.Revision, tc.revision, err)
			}
		})
	}
	t.Run("prune-owned-selectors", func(t *testing.T) {
		for _, spec := range []string{`,"spec":{"selectors":[{"cel":{"expression":"true"}}]}`, ""} {
			patch := []byte(`{"apiVersion":"resource.k8s.io/v1","kind":"DeviceClass","metadata":{"name":"prune"}` + spec + `}`)
			result, err := client.Patch(types.ApplyYAMLPatchType).AbsPath(classes, "prune").Param("fieldManager", "apply").Body(patch).DoRaw(t.Context())
			if err != nil || bytes.Contains(result, []byte(`"selectors"`)) != (spec != "") {
				t.Fatalf("unexpected apply result for spec %q: %v, %s", spec, err, result)
			}
		}
	})
}
