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

package polymorphichelpers

import (
	"encoding/json"
	"reflect"
	"testing"

	"github.com/google/go-cmp/cmp"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	apiequality "k8s.io/apimachinery/pkg/api/equality"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes/fake"
	testcore "k8s.io/client-go/testing"
	cmdutil "k8s.io/kubectl/pkg/cmd/util"
	"k8s.io/utils/ptr"
)

var rollbackTests = map[schema.GroupKind]reflect.Type{
	{Group: "apps", Kind: "DaemonSet"}:   reflect.TypeOf(&DaemonSetRollbacker{}),
	{Group: "apps", Kind: "StatefulSet"}: reflect.TypeOf(&StatefulSetRollbacker{}),
	{Group: "apps", Kind: "Deployment"}:  reflect.TypeOf(&DeploymentRollbacker{}),
}

func TestRollbackerFor(t *testing.T) {
	fakeClientset := &fake.Clientset{}

	for kind, expectedType := range rollbackTests {
		result, err := RollbackerFor(kind, fakeClientset)
		if err != nil {
			t.Fatalf("error getting Rollbacker for a %v: %v", kind.String(), err)
		}

		if reflect.TypeOf(result) != expectedType {
			t.Fatalf("unexpected output type (%v was expected but got %v)", expectedType, reflect.TypeOf(result))
		}
	}
}

func TestGetDeploymentPatch(t *testing.T) {
	patchType, patchBytes, err := getDeploymentPatch(&corev1.PodTemplateSpec{
		Spec: corev1.PodSpec{
			Containers: []corev1.Container{{Image: "foo"}}}}, map[string]string{"a": "true"})
	if err != nil {
		t.Error(err)
	}
	if patchType != types.JSONPatchType {
		t.Errorf("expected strategic merge patch, got %v", patchType)
	}
	expectedPatch := `[` +
		`{"op":"replace","path":"/spec/template","value":{"metadata":{},"spec":{"containers":[{"name":"","image":"foo","resources":{}}]}}},` +
		`{"op":"replace","path":"/metadata/annotations","value":{"a":"true"}}` +
		`]`
	if string(patchBytes) != expectedPatch {
		t.Errorf("expected:\n%s\ngot\n%s", expectedPatch, string(patchBytes))
	}
}

func TestStatefulSetApplyRevision(t *testing.T) {
	tests := []struct {
		name     string
		source   *appsv1.StatefulSet
		expected *appsv1.StatefulSet
	}{
		{
			"test_less",
			&appsv1.StatefulSet{
				Spec: appsv1.StatefulSetSpec{
					Template: corev1.PodTemplateSpec{
						ObjectMeta: metav1.ObjectMeta{
							Annotations: map[string]string{"version": "v3"},
						},
						Spec: corev1.PodSpec{
							InitContainers: []corev1.Container{{Name: "i0"}},
							Containers:     []corev1.Container{{Name: "c0"}},
							Volumes:        []corev1.Volume{{Name: "v0"}},
							NodeSelector:   map[string]string{"1dsa": "n0"},
						},
					},
				},
			},
			&appsv1.StatefulSet{
				Spec: appsv1.StatefulSetSpec{
					Template: corev1.PodTemplateSpec{
						Spec: corev1.PodSpec{
							Containers: []corev1.Container{{Name: "c1"}},
							// keep diversity field, eg: nil or empty slice
							InitContainers: []corev1.Container{},
						},
					},
				},
			},
		},
		{
			"test_more",
			&appsv1.StatefulSet{
				Spec: appsv1.StatefulSetSpec{
					Template: corev1.PodTemplateSpec{
						Spec: corev1.PodSpec{
							InitContainers: []corev1.Container{{Name: "i0"}},
						},
					},
				},
			},
			&appsv1.StatefulSet{
				Spec: appsv1.StatefulSetSpec{
					Template: corev1.PodTemplateSpec{
						ObjectMeta: metav1.ObjectMeta{
							Annotations: map[string]string{"version": "v3"},
						},
						Spec: corev1.PodSpec{
							InitContainers: []corev1.Container{{Name: "i1"}},
							Containers:     []corev1.Container{{Name: "c1"}},
							Volumes:        []corev1.Volume{{Name: "v1"}},
						},
					},
				},
			},
		},
		{
			"test_equal",
			&appsv1.StatefulSet{
				Spec: appsv1.StatefulSetSpec{
					Template: corev1.PodTemplateSpec{
						ObjectMeta: metav1.ObjectMeta{
							Annotations: map[string]string{"version": "v3"},
						},
						Spec: corev1.PodSpec{
							Containers:     []corev1.Container{{Name: "c1"}},
							InitContainers: []corev1.Container{{Name: "i0"}},
							Volumes:        []corev1.Volume{{Name: "v0"}},
						},
					},
				},
			},
			&appsv1.StatefulSet{
				Spec: appsv1.StatefulSetSpec{
					Template: corev1.PodTemplateSpec{
						ObjectMeta: metav1.ObjectMeta{
							Annotations: map[string]string{"version": "v2"},
						},
						Spec: corev1.PodSpec{
							InitContainers: []corev1.Container{{Name: "i1"}},
							Containers:     []corev1.Container{{Name: "c1"}},
							Volumes:        []corev1.Volume{{Name: "v1"}},
						},
					},
				},
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			patch, err := getTemplatePatch(tt.expected)
			if err != nil {
				t.Errorf("getTemplatePatch failed : %v", err)
			}
			tt.source, err = applyStatefulSetHistory(tt.source, patch)
			if err != nil {
				t.Errorf("applyStatefulSetHistory failed : %v", err)
			}
			if !apiequality.Semantic.DeepEqual(tt.source.Spec, tt.expected.Spec) {
				t.Errorf("expected out [%v]  but get [%v]", tt.expected.Spec, tt.source.Spec)
			}
		})
	}
}

func podTemplate(image string) corev1.PodTemplateSpec {
	return corev1.PodTemplateSpec{
		ObjectMeta: metav1.ObjectMeta{Labels: map[string]string{"app": "web"}},
		Spec:       corev1.PodSpec{Containers: []corev1.Container{{Name: "c", Image: image}}},
	}
}

// templatePatch returns revision data as the DaemonSet and StatefulSet
// controllers write it: a patch that replaces spec.template.
func templatePatch(t *testing.T, image string) map[string]interface{} {
	t.Helper()
	b, err := json.Marshal(podTemplate(image))
	if err != nil {
		t.Fatal(err)
	}
	var template map[string]interface{}
	if err := json.Unmarshal(b, &template); err != nil {
		t.Fatal(err)
	}
	template["$patch"] = "replace"
	return map[string]interface{}{"spec": map[string]interface{}{"template": template}}
}

// withForeignFields adds fields to revision data that the controllers never
// record in a revision.
func withForeignFields(data map[string]interface{}) map[string]interface{} {
	data["metadata"] = map[string]interface{}{
		"annotations": map[string]interface{}{"injected": "true"},
		"labels":      map[string]interface{}{"injected": "true"},
	}
	spec := data["spec"].(map[string]interface{})
	spec["replicas"] = 10
	spec["minReadySeconds"] = 30
	spec["persistentVolumeClaimRetentionPolicy"] = map[string]interface{}{"whenDeleted": "Delete"}
	return data
}

func rawData(t *testing.T, data interface{}) []byte {
	t.Helper()
	raw, err := json.Marshal(data)
	if err != nil {
		t.Fatal(err)
	}
	return raw
}

func TestRollbackRevisionData(t *testing.T) {
	selector := &metav1.LabelSelector{MatchLabels: map[string]string{"app": "web"}}
	sts := &appsv1.StatefulSet{
		ObjectMeta: metav1.ObjectMeta{Name: "web", Namespace: "default", UID: "sts-uid"},
		Spec: appsv1.StatefulSetSpec{
			Replicas: ptr.To[int32](3),
			Selector: selector,
			Template: podTemplate("v2"),
		},
	}
	ds := &appsv1.DaemonSet{
		ObjectMeta: metav1.ObjectMeta{Name: "web", Namespace: "default", UID: "ds-uid"},
		Spec: appsv1.DaemonSetSpec{
			Selector: selector,
			Template: podTemplate("v2"),
		},
	}
	noTemplate := rawData(t, map[string]interface{}{"metadata": map[string]interface{}{"annotations": map[string]interface{}{"injected": "true"}}})
	v1Template := podTemplate("v1")
	printedV1Template, err := printPodTemplate(&v1Template)
	if err != nil {
		t.Fatal(err)
	}

	tests := []struct {
		name string
		obj  metav1.Object
		// data is the revision data of revision 1, the rollback target.
		data    []byte
		dryRun  cmdutil.DryRunStrategy
		want    string
		wantErr string
		// wantPatch is the patch sent to the API server, if any.
		wantPatch string
	}{
		{
			name:      "StatefulSet: only the pod template is restored",
			obj:       sts,
			data:      rawData(t, withForeignFields(templatePatch(t, "v1"))),
			want:      rollbackSuccess,
			wantPatch: string(rawData(t, templatePatch(t, "v1"))),
		},
		{
			name:      "DaemonSet: only the pod template is restored",
			obj:       ds,
			data:      rawData(t, withForeignFields(templatePatch(t, "v1"))),
			want:      rollbackSuccess,
			wantPatch: string(rawData(t, templatePatch(t, "v1"))),
		},
		{
			name:      "integers in the pod template are not rounded",
			obj:       sts,
			data:      []byte(`{"spec":{"template":{"$patch":"replace","spec":{"activeDeadlineSeconds":9007199254740993}}}}`),
			want:      rollbackSuccess,
			wantPatch: `{"spec":{"template":{"$patch":"replace","spec":{"activeDeadlineSeconds":9007199254740993}}}}`,
		},
		{
			name: "StatefulSet: revision equal to the live template is skipped",
			obj:  sts,
			data: rawData(t, templatePatch(t, "v2")),
			want: rollbackSkipped + " (current template already matches revision 1)",
		},
		{
			name: "DaemonSet: revision equal to the live template is skipped",
			obj:  ds,
			data: rawData(t, templatePatch(t, "v2")),
			want: rollbackSkipped + " (current template already matches revision 1)",
		},
		{
			name:    "StatefulSet: revision without a pod template is rejected",
			obj:     sts,
			data:    noTemplate,
			wantErr: "revision 1 has no pod template",
		},
		{
			name:    "DaemonSet: revision without a pod template is rejected",
			obj:     ds,
			data:    noTemplate,
			wantErr: "revision 1 has no pod template",
		},
		{
			name:   "StatefulSet: client dry-run prints the restored pod template",
			obj:    sts,
			data:   rawData(t, withForeignFields(templatePatch(t, "v1"))),
			dryRun: cmdutil.DryRunClient,
			want:   printedV1Template,
		},
		{
			name:   "DaemonSet: client dry-run prints the restored pod template",
			obj:    ds,
			data:   rawData(t, withForeignFields(templatePatch(t, "v1"))),
			dryRun: cmdutil.DryRunClient,
			want:   printedV1Template,
		},
		{
			name:    "StatefulSet: client dry-run rejects a revision without a pod template",
			obj:     sts,
			data:    noTemplate,
			dryRun:  cmdutil.DryRunClient,
			wantErr: "revision 1 has no pod template",
		},
		{
			name:    "DaemonSet: client dry-run rejects a revision without a pod template",
			obj:     ds,
			data:    noTemplate,
			dryRun:  cmdutil.DryRunClient,
			wantErr: "revision 1 has no pod template",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			obj := tc.obj.(runtime.Object)
			kind := "StatefulSet"
			if _, ok := obj.(*appsv1.DaemonSet); ok {
				kind = "DaemonSet"
			}
			revision := func(name string, number int64, data []byte) *appsv1.ControllerRevision {
				return &appsv1.ControllerRevision{
					ObjectMeta: metav1.ObjectMeta{
						Name:            name,
						Namespace:       tc.obj.GetNamespace(),
						Labels:          map[string]string{"app": "web"},
						OwnerReferences: []metav1.OwnerReference{*metav1.NewControllerRef(tc.obj, appsv1.SchemeGroupVersion.WithKind(kind))},
					},
					Data:     runtime.RawExtension{Raw: data},
					Revision: number,
				}
			}
			client := fake.NewClientset(obj,
				revision("web-1", 1, tc.data),
				revision("web-2", 2, rawData(t, templatePatch(t, "v2"))),
			)
			rollbacker, err := RollbackerFor(schema.GroupKind{Group: "apps", Kind: kind}, client)
			if err != nil {
				t.Fatal(err)
			}

			got, err := rollbacker.Rollback(obj, nil, 1, tc.dryRun)
			var gotErr string
			if err != nil {
				gotErr = err.Error()
			}
			if gotErr != tc.wantErr {
				t.Fatalf("Rollback() error = %q, want %q", gotErr, tc.wantErr)
			}
			if got != tc.want {
				t.Errorf("Rollback() = %q, want %q", got, tc.want)
			}

			var patches []string
			for _, action := range client.Actions() {
				if patch, ok := action.(testcore.PatchAction); ok {
					patches = append(patches, string(patch.GetPatch()))
				}
			}
			var wantPatches []string
			if tc.wantPatch != "" {
				wantPatches = append(wantPatches, tc.wantPatch)
			}
			if diff := cmp.Diff(wantPatches, patches); diff != "" {
				t.Errorf("unexpected patches (-want +got):\n%s", diff)
			}
		})
	}
}
