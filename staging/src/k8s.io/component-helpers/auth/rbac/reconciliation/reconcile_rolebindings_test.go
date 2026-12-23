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

package reconciliation

import (
	"strings"
	"testing"

	rbacv1 "k8s.io/api/rbac/v1"
	apiequality "k8s.io/apimachinery/pkg/api/equality"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/client-go/kubernetes/fake"
	clienttesting "k8s.io/client-go/testing"
)

func binding(roleRef rbacv1.RoleRef, subjects []rbacv1.Subject) *rbacv1.ClusterRoleBinding {
	return &rbacv1.ClusterRoleBinding{RoleRef: roleRef, Subjects: subjects}
}

func ref(name string) rbacv1.RoleRef {
	return rbacv1.RoleRef{Name: name}
}

func subject(name string) rbacv1.Subject {
	return rbacv1.Subject{Name: name}
}

func subjects(names ...string) []rbacv1.Subject {
	r := []rbacv1.Subject{}
	for _, name := range names {
		r = append(r, subject(name))
	}
	return r
}

func TestDiffObjectReferenceLists(t *testing.T) {
	tests := map[string]struct {
		A             []rbacv1.Subject
		B             []rbacv1.Subject
		ExpectedOnlyA []rbacv1.Subject
		ExpectedOnlyB []rbacv1.Subject
	}{
		"empty": {},

		"matching, order-independent": {
			A: subjects("foo", "bar"),
			B: subjects("bar", "foo"),
		},

		"partial match": {
			A:             subjects("foo", "bar"),
			B:             subjects("foo", "baz"),
			ExpectedOnlyA: subjects("bar"),
			ExpectedOnlyB: subjects("baz"),
		},

		"missing": {
			A:             subjects("foo"),
			B:             subjects("bar"),
			ExpectedOnlyA: subjects("foo"),
			ExpectedOnlyB: subjects("bar"),
		},

		"remove duplicates": {
			A:             subjects("foo", "foo"),
			B:             subjects("bar", "bar"),
			ExpectedOnlyA: subjects("foo"),
			ExpectedOnlyB: subjects("bar"),
		},
	}

	for k, tc := range tests {
		onlyA, onlyB := diffSubjectLists(tc.A, tc.B)
		if !apiequality.Semantic.DeepEqual(onlyA, tc.ExpectedOnlyA) {
			t.Errorf("%s: Expected %#v, got %#v", k, tc.ExpectedOnlyA, onlyA)
		}
		if !apiequality.Semantic.DeepEqual(onlyB, tc.ExpectedOnlyB) {
			t.Errorf("%s: Expected %#v, got %#v", k, tc.ExpectedOnlyB, onlyB)
		}
	}
}

func TestComputeUpdate(t *testing.T) {
	tests := map[string]struct {
		ExpectedBinding     *rbacv1.ClusterRoleBinding
		ActualBinding       *rbacv1.ClusterRoleBinding
		RemoveExtraSubjects bool

		ExpectedUpdatedBinding *rbacv1.ClusterRoleBinding
		ExpectedUpdateNeeded   bool
	}{
		"match without union": {
			ExpectedBinding:     binding(ref("role"), subjects("a")),
			ActualBinding:       binding(ref("role"), subjects("a")),
			RemoveExtraSubjects: true,

			ExpectedUpdatedBinding: nil,
			ExpectedUpdateNeeded:   false,
		},
		"match with union": {
			ExpectedBinding:     binding(ref("role"), subjects("a")),
			ActualBinding:       binding(ref("role"), subjects("a")),
			RemoveExtraSubjects: false,

			ExpectedUpdatedBinding: nil,
			ExpectedUpdateNeeded:   false,
		},

		"different roleref with identical subjects": {
			ExpectedBinding:     binding(ref("role"), subjects("a")),
			ActualBinding:       binding(ref("differentRole"), subjects("a")),
			RemoveExtraSubjects: false,

			ExpectedUpdatedBinding: binding(ref("role"), subjects("a")),
			ExpectedUpdateNeeded:   true,
		},

		"extra subjects without union": {
			ExpectedBinding:     binding(ref("role"), subjects("a")),
			ActualBinding:       binding(ref("role"), subjects("a", "b")),
			RemoveExtraSubjects: true,

			ExpectedUpdatedBinding: binding(ref("role"), subjects("a")),
			ExpectedUpdateNeeded:   true,
		},
		"extra subjects with union": {
			ExpectedBinding:     binding(ref("role"), subjects("a")),
			ActualBinding:       binding(ref("role"), subjects("a", "b")),
			RemoveExtraSubjects: false,

			ExpectedUpdatedBinding: nil,
			ExpectedUpdateNeeded:   false,
		},

		"missing subjects without union": {
			ExpectedBinding:     binding(ref("role"), subjects("a", "c")),
			ActualBinding:       binding(ref("role"), subjects("a", "b")),
			RemoveExtraSubjects: true,

			ExpectedUpdatedBinding: binding(ref("role"), subjects("a", "c")),
			ExpectedUpdateNeeded:   true,
		},
		"missing subjects with union": {
			ExpectedBinding:     binding(ref("role"), subjects("a", "c")),
			ActualBinding:       binding(ref("role"), subjects("a", "b")),
			RemoveExtraSubjects: false,

			ExpectedUpdatedBinding: binding(ref("role"), subjects("a", "b", "c")),
			ExpectedUpdateNeeded:   true,
		},
	}

	for k, tc := range tests {
		actualRoleBinding := ClusterRoleBindingAdapter{ClusterRoleBinding: tc.ActualBinding}
		expectedRoleBinding := ClusterRoleBindingAdapter{ClusterRoleBinding: tc.ExpectedBinding}
		result, err := computeReconciledRoleBinding(actualRoleBinding, expectedRoleBinding, tc.RemoveExtraSubjects)
		if err != nil {
			t.Errorf("%s: %v", k, err)
			continue
		}
		updateNeeded := result.Operation != ReconcileNone
		updatedBinding := result.RoleBinding.(ClusterRoleBindingAdapter).ClusterRoleBinding
		if updateNeeded != tc.ExpectedUpdateNeeded {
			t.Errorf("%s: Expected\n\t%v\ngot\n\t%v (%v)", k, tc.ExpectedUpdateNeeded, updateNeeded, result.Operation)
			continue
		}
		if updateNeeded && !apiequality.Semantic.DeepEqual(updatedBinding, tc.ExpectedUpdatedBinding) {
			t.Errorf("%s: Expected\n\t%v %v\ngot\n\t%v %v", k, tc.ExpectedUpdatedBinding.RoleRef, tc.ExpectedUpdatedBinding.Subjects, updatedBinding.RoleRef, updatedBinding.Subjects)
		}
	}
}

func TestRecreateChecksCreateBeforeDelete(t *testing.T) {
	resource := schema.GroupResource{Group: rbacv1.GroupName, Resource: "bindings"}
	tests := []struct {
		name string
		// dryRunErr is what the server answers to the dry-run create.
		dryRunErr error
		wantRole  string
		wantErr   bool
	}{
		{name: "existing binding found", dryRunErr: apierrors.NewAlreadyExists(resource, "b"), wantRole: "new"},
		{name: "existing binding deleted meanwhile", wantRole: "new"},
		{name: "role can't be granted", dryRunErr: apierrors.NewForbidden(resource, "b", nil), wantRole: "old", wantErr: true},
		{name: "role not found", dryRunErr: apierrors.NewNotFound(resource, "new"), wantRole: "old", wantErr: true},
		{name: "invalid subject", dryRunErr: apierrors.NewInvalid(schema.GroupKind{}, "b", nil), wantRole: "old", wantErr: true},
		{name: "server error", dryRunErr: apierrors.NewInternalError(apierrors.NewTimeoutError("webhook", 0)), wantRole: "old", wantErr: true},
	}
	for _, tc := range tests {
		for _, namespace := range []string{"", "ns"} {
			t.Run(tc.name+"/namespace="+namespace, func(t *testing.T) {
				// an exported binding has a resourceVersion
				meta := metav1.ObjectMeta{Name: "b", Namespace: namespace, ResourceVersion: "1"}
				client := fake.NewClientset(
					&rbacv1.ClusterRoleBinding{ObjectMeta: metav1.ObjectMeta{Name: "b"}, RoleRef: ref("old")},
					&rbacv1.RoleBinding{ObjectMeta: metav1.ObjectMeta{Name: "b", Namespace: "ns"}, RoleRef: ref("old")},
				)
				client.PrependReactor("create", "*", func(action clienttesting.Action) (bool, runtime.Object, error) {
					create := action.(clienttesting.CreateActionImpl)
					if len(create.CreateOptions.DryRun) > 0 {
						return true, create.Object, tc.dryRunErr
					}
					if tc.wantErr {
						return true, nil, tc.dryRunErr
					}
					if create.Object.(metav1.Object).GetResourceVersion() != "" {
						return true, nil, apierrors.NewBadRequest("resourceVersion should not be set on objects to be created")
					}
					return false, nil, nil
				})

				options := ReconcileRoleBindingOptions{
					Confirm:     true,
					RoleBinding: ClusterRoleBindingAdapter{&rbacv1.ClusterRoleBinding{ObjectMeta: meta, RoleRef: ref("new")}},
					Client:      ClusterRoleBindingClientAdapter{Client: client.RbacV1().ClusterRoleBindings()},
				}
				if namespace != "" {
					options.RoleBinding = RoleBindingAdapter{&rbacv1.RoleBinding{ObjectMeta: meta, RoleRef: ref("new")}}
					options.Client = RoleBindingClientAdapter{Client: client.RbacV1(), NamespaceClient: client.CoreV1().Namespaces()}
				}

				if _, err := options.Run(); (err != nil) != tc.wantErr {
					t.Errorf("Run() error = %v, want error: %v", err, tc.wantErr)
				}
				live, err := options.Client.Get(namespace, "b")
				if err != nil {
					t.Fatalf("binding is gone: %v", err)
				}
				if role := live.GetRoleRef().Name; role != tc.wantRole {
					t.Errorf("roleRef = %q, want %q", role, tc.wantRole)
				}
			})
		}
	}
}

// If the create fails after the delete, reconciling the same binding again has to repair it.
func TestRecreateCreateFailsAfterDelete(t *testing.T) {
	client := fake.NewClientset(&rbacv1.ClusterRoleBinding{ObjectMeta: metav1.ObjectMeta{Name: "b"}, RoleRef: ref("old")})
	failCreate := true
	client.PrependReactor("create", "clusterrolebindings", func(action clienttesting.Action) (bool, runtime.Object, error) {
		create := action.(clienttesting.CreateActionImpl)
		switch {
		case len(create.CreateOptions.DryRun) > 0:
			return true, create.Object, nil
		case failCreate:
			failCreate = false
			return true, nil, apierrors.NewServiceUnavailable("unavailable")
		case create.Object.(metav1.Object).GetResourceVersion() != "":
			return true, nil, apierrors.NewBadRequest("resourceVersion should not be set on objects to be created")
		}
		return false, nil, nil
	})
	expected := &rbacv1.ClusterRoleBinding{ObjectMeta: metav1.ObjectMeta{Name: "b", ResourceVersion: "1"}, RoleRef: ref("new")}
	options := ReconcileRoleBindingOptions{
		Confirm:     true,
		RoleBinding: ClusterRoleBindingAdapter{expected},
		Client:      ClusterRoleBindingClientAdapter{Client: client.RbacV1().ClusterRoleBindings()},
	}

	// The API server retries its bootstrap bindings on ServiceUnavailable, so the reason must survive.
	_, err := options.Run()
	if !apierrors.IsServiceUnavailable(err) || !strings.Contains(err.Error(), "deleted the existing binding") {
		t.Fatalf("Run() error = %v, want ServiceUnavailable that mentions the deleted binding", err)
	}
	if _, err := options.Run(); err != nil {
		t.Fatalf("second Run() error = %v", err)
	}
	live, err := options.Client.Get("", "b")
	if err != nil {
		t.Fatal(err)
	}
	if role := live.GetRoleRef().Name; role != "new" {
		t.Errorf("roleRef = %q, want %q", role, "new")
	}
	if expected.ResourceVersion != "1" {
		t.Errorf("Run() changed the caller's binding")
	}
}
