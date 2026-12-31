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

package integration

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	apiextensionsv1 "k8s.io/apiextensions-api/pkg/apis/apiextensions/v1"
	apiextensionshelpers "k8s.io/apiextensions-apiserver/pkg/apihelpers"
	"k8s.io/apiextensions-apiserver/test/integration/fixtures"
	"k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/utils/ptr"
)

const (
	testNamespace = "not-the-default"
	testFinalizer = "noxu.example.com/finalizer"
)

func TestFinalization(t *testing.T) {
	tearDown, apiExtensionClient, dynamicClient, err := fixtures.StartDefaultServerWithClients(t)
	require.NoError(t, err)
	defer tearDown()

	noxuDefinition := fixtures.NewNoxuV1CustomResourceDefinition(apiextensionsv1.ClusterScoped)
	noxuDefinition, err = fixtures.CreateNewV1CustomResourceDefinition(noxuDefinition, apiExtensionClient, dynamicClient)
	require.NoError(t, err)

	ns := testNamespace
	name := "foo123"
	noxuResourceClient := newNamespacedCustomResourceClient(ns, dynamicClient, noxuDefinition)

	instance := fixtures.NewNoxuInstance(ns, name)
	instance.SetFinalizers([]string{testFinalizer})
	createdNoxuInstance, err := instantiateCustomResource(t, instance, noxuResourceClient, noxuDefinition)
	require.NoError(t, err)

	uid := createdNoxuInstance.GetUID()
	err = noxuResourceClient.Delete(context.TODO(), name, metav1.DeleteOptions{
		Preconditions: &metav1.Preconditions{
			UID: &uid,
		},
	})
	require.NoError(t, err)

	// Deleting something with a finalizer sets deletion timestamp to a not-nil value but does not
	// remove the object from the API server. Here we read it to confirm this.
	gottenNoxuInstance, err := noxuResourceClient.Get(context.TODO(), name, metav1.GetOptions{})
	require.NoError(t, err)

	require.NotNil(t, gottenNoxuInstance.GetDeletionTimestamp())

	// Trying to delete it again to confirm it will not remove the object because finalizer is still there.
	err = noxuResourceClient.Delete(context.TODO(), name, metav1.DeleteOptions{
		Preconditions: &metav1.Preconditions{
			UID: &uid,
		},
	})
	require.NoError(t, err)

	// Removing the finalizers to allow the following delete remove the object.
	// This step will fail if previous delete wrongly removed the object. The
	// object will be deleted as part of the finalizer update.
	for {
		gottenNoxuInstance.SetFinalizers(nil)
		_, err = noxuResourceClient.Update(context.TODO(), gottenNoxuInstance, metav1.UpdateOptions{})
		if err == nil {
			break
		}
		if !errors.IsConflict(err) {
			require.NoError(t, err) // Fail on unexpected error
		}
		gottenNoxuInstance, err = noxuResourceClient.Get(context.TODO(), name, metav1.GetOptions{})
		require.NoError(t, err)
	}

	// Check that the object is actually gone.
	_, err = noxuResourceClient.Get(context.TODO(), name, metav1.GetOptions{})
	require.Error(t, err)
	require.True(t, errors.IsNotFound(err), "%#v", err)
}

func TestFinalizationAndDeletion(t *testing.T) {
	tearDown, apiExtensionClient, dynamicClient, err := fixtures.StartDefaultServerWithClients(t)
	require.NoError(t, err)
	defer tearDown()

	// Create a CRD.
	noxuDefinition := fixtures.NewNoxuV1CustomResourceDefinition(apiextensionsv1.ClusterScoped)
	noxuDefinition, err = fixtures.CreateNewV1CustomResourceDefinition(noxuDefinition, apiExtensionClient, dynamicClient)
	require.NoError(t, err)

	// Create a CR with a finalizer.
	ns := testNamespace
	name := "foo123"
	noxuResourceClient := newNamespacedCustomResourceClient(ns, dynamicClient, noxuDefinition)

	instance := fixtures.NewNoxuInstance(ns, name)
	instance.SetFinalizers([]string{testFinalizer})
	createdNoxuInstance, err := instantiateCustomResource(t, instance, noxuResourceClient, noxuDefinition)
	require.NoError(t, err)

	// Delete a CR. Because there's a finalizer, it will not get deleted now.
	uid := createdNoxuInstance.GetUID()
	err = noxuResourceClient.Delete(context.TODO(), name, metav1.DeleteOptions{
		Preconditions: &metav1.Preconditions{
			UID: &uid,
		},
	})
	require.NoError(t, err)

	// Check is the CR scheduled for deletion.
	gottenNoxuInstance, err := noxuResourceClient.Get(context.TODO(), name, metav1.GetOptions{})
	require.NoError(t, err)
	require.NotNil(t, gottenNoxuInstance.GetDeletionTimestamp())

	// Delete the CRD.
	fixtures.DeleteV1CustomResourceDefinition(noxuDefinition, apiExtensionClient)

	// Check is CR still there after the CRD deletion.
	gottenNoxuInstance, err = noxuResourceClient.Get(context.TODO(), name, metav1.GetOptions{})
	require.NoError(t, err)

	// Update the CR to remove the finalizer.
	for {
		gottenNoxuInstance.SetFinalizers(nil)
		_, err = noxuResourceClient.Update(context.TODO(), gottenNoxuInstance, metav1.UpdateOptions{})
		if err == nil {
			break
		}
		if !errors.IsConflict(err) {
			require.NoError(t, err) // Fail on unexpected error
		}
		gottenNoxuInstance, err = noxuResourceClient.Get(context.TODO(), name, metav1.GetOptions{})
		require.NoError(t, err)
	}

	// Verify the CR is gone.
	// It should return the NonFound error.
	_, err = noxuResourceClient.Get(context.TODO(), name, metav1.GetOptions{})
	if !errors.IsNotFound(err) {
		t.Fatalf("unable to delete cr: %v", err)
	}

	err = wait.Poll(500*time.Millisecond, wait.ForeverTestTimeout, func() (bool, error) {
		_, err = apiExtensionClient.ApiextensionsV1().CustomResourceDefinitions().Get(context.TODO(), noxuDefinition.Name, metav1.GetOptions{})
		return errors.IsNotFound(err), err
	})
	if !errors.IsNotFound(err) {
		t.Fatalf("unable to delete crd: %v", err)
	}
}

func TestApplyCRDuringCRDFinalization(t *testing.T) {
	tearDown, apiExtensionClient, dynamicClient, err := fixtures.StartDefaultServerWithClients(t)
	require.NoError(t, err)
	defer tearDown()

	// Create a CRD with a finalizer which will stall deletion
	noxuDefinition := fixtures.NewNoxuV1CustomResourceDefinition(apiextensionsv1.ClusterScoped)
	noxuDefinition.SetFinalizers([]string{testFinalizer})
	noxuDefinition, err = fixtures.CreateNewV1CustomResourceDefinition(noxuDefinition, apiExtensionClient, dynamicClient)
	require.NoError(t, err)

	// Delete the CRD. Since it has a finalizer it will be stuck in terminating state
	err = apiExtensionClient.ApiextensionsV1().CustomResourceDefinitions().Delete(t.Context(), noxuDefinition.Name, metav1.DeleteOptions{})
	require.NoError(t, err)

	// Wait for the CRD to have the Terminating condition set to True.
	// The handler checks IsCRDConditionTrue(crd, apiextensionsv1.Terminating) to block
	// CR creation, and this condition is set asynchronously by the CRD finalizer controller
	// after it observes the DeletionTimestamp. Without this wait, the Apply could succeed
	// if it races ahead of the controller setting the condition.
	err = wait.PollUntilContextTimeout(t.Context(), 100*time.Millisecond, wait.ForeverTestTimeout, true, func(ctx context.Context) (bool, error) {
		crd, err := apiExtensionClient.ApiextensionsV1().CustomResourceDefinitions().Get(ctx, noxuDefinition.Name, metav1.GetOptions{})
		if err != nil {
			return false, err
		}
		return apiextensionshelpers.IsCRDConditionTrue(crd, apiextensionsv1.Terminating), nil
	})
	require.NoError(t, err, "timed out waiting for CRD Terminating condition to be set")

	// Try to create a CR using SSA. This should fail due to the CRD validation
	ns := testNamespace
	name := "foo123"
	noxuResourceClient := newNamespacedCustomResourceClient(ns, dynamicClient, noxuDefinition)

	wantErr := `create not allowed while custom resource definition is terminating`
	var applyErr error
	instance := fixtures.NewNoxuInstance(ns, name)
	// The CRD handler uses its informer cache to decide whether creates are blocked.
	// The CRD GET above can observe deletion before that cache does, so wait
	// through the same dry-run apply path that this test is validating.
	err = wait.PollUntilContextTimeout(t.Context(), 100*time.Millisecond, wait.ForeverTestTimeout, true, func(ctx context.Context) (bool, error) {
		_, applyErr = noxuResourceClient.Apply(ctx, name, instance, metav1.ApplyOptions{DryRun: []string{"All"}, FieldManager: "manager"})
		if applyErr == nil {
			return false, nil
		}
		if !errors.IsForbidden(applyErr) {
			return false, applyErr
		}
		return true, nil
	})
	require.NoError(t, err, "timed out waiting for CR apply to be rejected while CRD is deleting")
	require.ErrorContains(t, applyErr, wantErr)
}

// TestFinalizerRequeuesOnTerminatingOnlyConflict forces the CRD finalizer's status updates to
// conflict with writes that only touch the Terminating condition. The finalizer's informer handler
// filters out Terminating-only changes, so if the finalizer drops a conflicting sync instead of
// requeueing it, nothing ever wakes it up again and the CRD is stuck terminating forever.
func TestFinalizerRequeuesOnTerminatingOnlyConflict(t *testing.T) {
	tearDown, apiExtensionClient, dynamicClient, err := fixtures.StartDefaultServerWithClients(t)
	require.NoError(t, err)
	defer tearDown()

	noxuDefinition := fixtures.NewNoxuV1CustomResourceDefinition(apiextensionsv1.ClusterScoped)
	noxuDefinition, err = fixtures.CreateNewV1CustomResourceDefinition(noxuDefinition, apiExtensionClient, dynamicClient)
	require.NoError(t, err)

	// Instances make deleteInstances do real work, widening the window between the finalizer's two status writes.
	noxuResourceClient := newNamespacedCustomResourceClient(testNamespace, dynamicClient, noxuDefinition)
	for i := 0; i < 5; i++ {
		_, err := instantiateCustomResource(t, fixtures.NewNoxuInstance(testNamespace, fmt.Sprintf("foo%d", i)), noxuResourceClient, noxuDefinition)
		require.NoError(t, err)
	}

	crdClient := apiExtensionClient.ApiextensionsV1().CustomResourceDefinitions()
	stompCtx, stopStomping := context.WithCancel(t.Context())
	defer stopStomping()

	var (
		wg                 sync.WaitGroup
		stomps             atomic.Int64
		unexpectedStompErr atomic.Bool
	)
	// Server-side apply needs no resourceVersion, so every stomp lands without a Get round trip,
	// and the finalizer's lister copy is almost always stale by the time it writes.
	for w := range 4 {
		wg.Go(func() {
			for n := 0; stompCtx.Err() == nil; n++ {
				// Same status/reason the finalizer writes before deleting instances, so only the message differs.
				patch := fmt.Sprintf(`{"apiVersion":"apiextensions.k8s.io/v1","kind":"CustomResourceDefinition","metadata":{"name":%q},`+
					`"status":{"conditions":[{"type":"Terminating","status":"True","reason":"InstanceDeletionInProgress",`+
					`"message":"stomp %d-%d","lastTransitionTime":%q}]}}`, noxuDefinition.Name, w, n, time.Now().UTC().Format(time.RFC3339))
				_, err := crdClient.Patch(stompCtx, noxuDefinition.Name, types.ApplyPatchType, []byte(patch),
					metav1.PatchOptions{FieldManager: "stomper", Force: ptr.To(true)}, "status")
				if err == nil {
					stomps.Add(1)
				} else if errors.IsNotFound(err) {
					return
				} else if !errors.IsConflict(err) {
					t.Logf("unexpected error: %s", err.Error())
					unexpectedStompErr.Store(true)
					stopStomping()
					return
				}
			}
		})
	}

	// Let the stompers get going so the deletion event lands in the middle of the churn.
	time.Sleep(200 * time.Millisecond)
	require.NoError(t, crdClient.Delete(t.Context(), noxuDefinition.Name, metav1.DeleteOptions{}))

	// Stomp only briefly: every conflicting retry doubles the workqueue backoff (5ms * 2^n), so a long
	// stomp would push the fixed finalizer's next retry past the poll below. A dropped sync, by contrast,
	// stays stuck until the informer resync (minutes), so a short stomp still separates the two.
	time.Sleep(time.Second)
	stopStomping()
	wg.Wait()
	if unexpectedStompErr.Load() {
		t.FailNow()
	}
	t.Logf("stompers landed %d Terminating-only status updates", stomps.Load())

	// Wait for CRD to fully terminate. In previous versions, the terminating-only updates would delay CRDFinalizer until the next resync.
	// Expect to see termination finish quickly after conflict is resolved.
	var last *apiextensionsv1.CustomResourceDefinition
	err = wait.PollUntilContextTimeout(t.Context(), 100*time.Millisecond, min(30*time.Second, wait.ForeverTestTimeout), true, func(ctx context.Context) (bool, error) {
		crd, err := crdClient.Get(ctx, noxuDefinition.Name, metav1.GetOptions{})
		if errors.IsNotFound(err) {
			return true, nil
		}
		if err != nil {
			return false, err
		}
		last = crd
		return false, nil
	})
	if err != nil {
		var finalizers []string
		var conds []apiextensionsv1.CustomResourceDefinitionCondition
		if last != nil {
			finalizers, conds = last.Finalizers, last.Status.Conditions
		}
		t.Fatalf("CRD %s still present after Terminating-only conflicts (finalizer sync was likely dropped): %v; finalizers=%v conditions=%+v",
			noxuDefinition.Name, err, finalizers, conds)
	}
}
