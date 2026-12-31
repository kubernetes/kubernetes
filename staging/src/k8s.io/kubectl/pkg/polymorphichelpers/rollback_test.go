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
	"errors"
	"reflect"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	appsv1 "k8s.io/api/apps/v1"
	appsv1beta1 "k8s.io/api/apps/v1beta1"
	appsv1beta2 "k8s.io/api/apps/v1beta2"
	corev1 "k8s.io/api/core/v1"
	extensionsv1beta1 "k8s.io/api/extensions/v1beta1"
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

// TestRollbackRecordedVersion verifies that rollout undo restores a revision
// through the API version recorded in its controller owner reference, falls
// back to apps/v1 when that version is no longer served, and reports
// unsupported versions clearly.
func TestRollbackRecordedVersion(t *testing.T) {
	selector := &metav1.LabelSelector{MatchLabels: map[string]string{"app": "web"}}
	newWorkload := func(kind string) runtime.Object {
		if kind == "DaemonSet" {
			return &appsv1.DaemonSet{
				ObjectMeta: metav1.ObjectMeta{Name: "web", Namespace: "default", UID: "ds-uid"},
				Spec:       appsv1.DaemonSetSpec{Selector: selector, Template: podTemplate("v2")},
			}
		}
		return &appsv1.StatefulSet{
			ObjectMeta: metav1.ObjectMeta{Name: "web", Namespace: "default", UID: "sts-uid"},
			Spec:       appsv1.StatefulSetSpec{Selector: selector, Template: podTemplate("v2")},
		}
	}
	// newLegacyObject returns the workload as stored at a legacy API version.
	newLegacyObject := func(kind, version string, uid types.UID) runtime.Object {
		objectMeta := metav1.ObjectMeta{Name: "web", Namespace: "default", UID: uid}
		switch kind + "/" + version {
		case "DaemonSet/apps/v1beta2":
			return &appsv1beta2.DaemonSet{ObjectMeta: objectMeta, Spec: appsv1beta2.DaemonSetSpec{Template: podTemplate("v2")}}
		case "DaemonSet/extensions/v1beta1":
			return &extensionsv1beta1.DaemonSet{ObjectMeta: objectMeta, Spec: extensionsv1beta1.DaemonSetSpec{Template: podTemplate("v2")}}
		case "StatefulSet/apps/v1beta1":
			return &appsv1beta1.StatefulSet{ObjectMeta: objectMeta, Spec: appsv1beta1.StatefulSetSpec{Template: podTemplate("v2")}}
		case "StatefulSet/apps/v1beta2":
			return &appsv1beta2.StatefulSet{ObjectMeta: objectMeta, Spec: appsv1beta2.StatefulSetSpec{Template: podTemplate("v2")}}
		default:
			return nil
		}
	}
	v1Template := podTemplate("v1")
	printedV1Template, err := printPodTemplate(&v1Template)
	if err != nil {
		t.Fatal(err)
	}

	tests := []struct {
		name string
		kind string
		// recordedVersion and recordedKind are the owner reference of the
		// selected revision; they default to apps/v1 and kind.
		recordedVersion string
		recordedKind    string
		// served makes fake discovery serve the recorded version's resource.
		served bool
		// legacyUID registers the workload at the recorded version with this
		// UID; empty means the recorded endpoint has no object.
		legacyUID    string
		discoveryErr error
		legacyGetErr error
		dryRun       cmdutil.DryRunStrategy
		want         string
		wantErr      string
		// wantPatches and wantGets list the resources (group/version,
		// resource) that receive a PATCH or a GET, in order.
		wantPatches []string
		wantGets    []string
	}{
		{
			name:        "DaemonSet apps/v1",
			kind:        "DaemonSet",
			want:        rollbackSuccess,
			wantPatches: []string{"apps/v1, Resource=daemonsets"},
			wantGets:    []string{"apps/v1, Resource=daemonsets"},
		},
		{
			name:        "StatefulSet apps/v1",
			kind:        "StatefulSet",
			want:        rollbackSuccess,
			wantPatches: []string{"apps/v1, Resource=statefulsets"},
			wantGets:    []string{"apps/v1, Resource=statefulsets"},
		},
		{
			name:            "DaemonSet apps/v1beta2 served",
			kind:            "DaemonSet",
			recordedVersion: "apps/v1beta2",
			served:          true,
			legacyUID:       "ds-uid",
			want:            rollbackSuccess,
			wantPatches:     []string{"apps/v1beta2, Resource=daemonsets"},
			wantGets:        []string{"apps/v1, Resource=daemonsets", "apps/v1beta2, Resource=daemonsets"},
		},
		{
			name:            "DaemonSet apps/v1beta2 not served falls back to apps/v1",
			kind:            "DaemonSet",
			recordedVersion: "apps/v1beta2",
			want:            rollbackSuccess,
			wantPatches:     []string{"apps/v1, Resource=daemonsets"},
			wantGets:        []string{"apps/v1, Resource=daemonsets"},
		},
		{
			name:            "DaemonSet extensions/v1beta1 served",
			kind:            "DaemonSet",
			recordedVersion: "extensions/v1beta1",
			served:          true,
			legacyUID:       "ds-uid",
			want:            rollbackSuccess,
			wantPatches:     []string{"extensions/v1beta1, Resource=daemonsets"},
			wantGets:        []string{"apps/v1, Resource=daemonsets", "extensions/v1beta1, Resource=daemonsets"},
		},
		{
			name:            "DaemonSet extensions/v1beta1 not served falls back to apps/v1",
			kind:            "DaemonSet",
			recordedVersion: "extensions/v1beta1",
			want:            rollbackSuccess,
			wantPatches:     []string{"apps/v1, Resource=daemonsets"},
			wantGets:        []string{"apps/v1, Resource=daemonsets"},
		},
		{
			name:            "StatefulSet apps/v1beta1 served",
			kind:            "StatefulSet",
			recordedVersion: "apps/v1beta1",
			served:          true,
			legacyUID:       "sts-uid",
			want:            rollbackSuccess,
			wantPatches:     []string{"apps/v1beta1, Resource=statefulsets"},
			wantGets:        []string{"apps/v1, Resource=statefulsets", "apps/v1beta1, Resource=statefulsets"},
		},
		{
			name:            "StatefulSet apps/v1beta2 not served falls back to apps/v1",
			kind:            "StatefulSet",
			recordedVersion: "apps/v1beta2",
			want:            rollbackSuccess,
			wantPatches:     []string{"apps/v1, Resource=statefulsets"},
			wantGets:        []string{"apps/v1, Resource=statefulsets"},
		},
		{
			name:            "DaemonSet unsupported version",
			kind:            "DaemonSet",
			recordedVersion: "apps/v9",
			wantErr:         `recorded for DaemonSet API version "apps/v9"`,
			wantGets:        []string{"apps/v1, Resource=daemonsets"},
		},
		{
			name:            "StatefulSet unsupported version",
			kind:            "StatefulSet",
			recordedVersion: "example.com/v1",
			wantErr:         `recorded for StatefulSet API version "example.com/v1"`,
			wantGets:        []string{"apps/v1, Resource=statefulsets"},
		},
		{
			name:         "DaemonSet owner reference kind mismatch",
			kind:         "DaemonSet",
			recordedKind: "Deployment",
			wantErr:      "does not reference a DaemonSet controller",
			wantGets:     []string{"apps/v1, Resource=daemonsets"},
		},
		{
			name:            "DaemonSet invalid recorded API version",
			kind:            "DaemonSet",
			recordedVersion: "apps/v1/extra",
			wantErr:         `invalid controller API version "apps/v1/extra"`,
			wantGets:        []string{"apps/v1, Resource=daemonsets"},
		},
		{
			name:            "DaemonSet legacy endpoint has a different UID",
			kind:            "DaemonSet",
			recordedVersion: "apps/v1beta2",
			served:          true,
			legacyUID:       "other-uid",
			wantErr:         "has a different UID",
			wantGets:        []string{"apps/v1, Resource=daemonsets", "apps/v1beta2, Resource=daemonsets"},
		},
		{
			name:            "DaemonSet legacy endpoint get fails",
			kind:            "DaemonSet",
			recordedVersion: "apps/v1beta2",
			served:          true,
			legacyUID:       "ds-uid",
			legacyGetErr:    errors.New("legacy endpoint unavailable"),
			wantErr:         `failed to retrieve DaemonSet "web" using API version "apps/v1beta2"`,
			wantGets:        []string{"apps/v1, Resource=daemonsets", "apps/v1beta2, Resource=daemonsets"},
		},
		{
			name:            "DaemonSet discovery fails",
			kind:            "DaemonSet",
			recordedVersion: "apps/v1beta2",
			discoveryErr:    errors.New("discovery forbidden"),
			wantErr:         `cannot check whether API version "apps/v1beta2" is still served`,
			wantGets:        []string{"apps/v1, Resource=daemonsets"},
		},
		{
			name:            "DaemonSet client dry-run ignores the recorded version",
			kind:            "DaemonSet",
			recordedVersion: "apps/v1beta2",
			dryRun:          cmdutil.DryRunClient,
			want:            printedV1Template,
			wantGets:        []string{"apps/v1, Resource=daemonsets"},
		},
		{
			name:            "StatefulSet client dry-run ignores the recorded version",
			kind:            "StatefulSet",
			recordedVersion: "apps/v1beta1",
			dryRun:          cmdutil.DryRunClient,
			want:            printedV1Template,
			wantGets:        []string{"apps/v1, Resource=statefulsets"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			resource := "daemonsets"
			workloadUID := types.UID("ds-uid")
			if tc.kind == "StatefulSet" {
				resource = "statefulsets"
				workloadUID = "sts-uid"
			}
			recordedVersion := tc.recordedVersion
			if recordedVersion == "" {
				recordedVersion = "apps/v1"
			}
			recordedKind := tc.recordedKind
			if recordedKind == "" {
				recordedKind = tc.kind
			}

			workload := newWorkload(tc.kind)
			revision := &appsv1.ControllerRevision{
				ObjectMeta: metav1.ObjectMeta{
					Name:      "web-1",
					Namespace: "default",
					Labels:    map[string]string{"app": "web"},
					OwnerReferences: []metav1.OwnerReference{{
						APIVersion: recordedVersion,
						Kind:       recordedKind,
						Name:       "web",
						UID:        workloadUID,
						Controller: ptr.To(true),
					}},
				},
				Data:     runtime.RawExtension{Raw: rawData(t, templatePatch(t, "v1"))},
				Revision: 1,
			}
			objects := []runtime.Object{workload, revision}
			if tc.legacyUID != "" {
				objects = append(objects, newLegacyObject(tc.kind, recordedVersion, types.UID(tc.legacyUID)))
			}
			client := fake.NewClientset(objects...)
			if tc.served {
				client.Resources = []*metav1.APIResourceList{{
					GroupVersion: recordedVersion,
					APIResources: []metav1.APIResource{{Name: resource, Namespaced: true, Kind: tc.kind}},
				}}
			}
			if tc.discoveryErr != nil {
				client.PrependReactor("get", "resource", func(action testcore.Action) (bool, runtime.Object, error) {
					return true, nil, tc.discoveryErr
				})
			}
			if tc.legacyGetErr != nil {
				client.PrependReactor("get", resource, func(action testcore.Action) (bool, runtime.Object, error) {
					if action.GetResource().GroupVersion().String() == recordedVersion {
						return true, nil, tc.legacyGetErr
					}
					return false, nil, nil
				})
			}

			rollbacker, err := RollbackerFor(schema.GroupKind{Group: "apps", Kind: tc.kind}, client)
			if err != nil {
				t.Fatal(err)
			}
			got, err := rollbacker.Rollback(workload, nil, 1, tc.dryRun)
			var gotErr string
			if err != nil {
				gotErr = err.Error()
			}
			if tc.wantErr == "" && gotErr != "" {
				t.Fatalf("Rollback() unexpected error = %q", gotErr)
			}
			if tc.wantErr != "" && !strings.Contains(gotErr, tc.wantErr) {
				t.Errorf("Rollback() error = %q, want substring %q", gotErr, tc.wantErr)
			}
			if got != tc.want {
				t.Errorf("Rollback() = %q, want %q", got, tc.want)
			}

			var patches, gets []string
			for _, action := range client.Actions() {
				switch action.GetVerb() {
				case "patch":
					patches = append(patches, action.GetResource().String())
				case "get":
					if action.GetResource().Resource == resource {
						gets = append(gets, action.GetResource().String())
					}
				}
			}
			if diff := cmp.Diff(tc.wantPatches, patches); diff != "" {
				t.Errorf("unexpected patches (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(tc.wantGets, gets); diff != "" {
				t.Errorf("unexpected gets (-want +got):\n%s", diff)
			}
		})
	}
}
