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

package storageversionmigrator

import (
	"encoding/json"
	"errors"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	svmv1 "k8s.io/api/storagemigration/v1"
	apiextensionsv1 "k8s.io/apiextensions-api/pkg/apis/apiextensions/v1"
	apiextensionsfake "k8s.io/apiextensions-api/pkg/client/clientset/clientset/fake"
	apiextensionsscheme "k8s.io/apiextensions-api/pkg/client/clientset/clientset/scheme"
	"k8s.io/apiextensions-apiserver/pkg/apihelpers"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/serializer"
	"k8s.io/apimachinery/pkg/types"
	svminformers "k8s.io/client-go/informers"
	kubefake "k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"
	"k8s.io/ktesting"
)

func init() {
	_ = apiextensionsv1.AddToScheme(apiextensionsscheme.Scheme)
}

func TestCustomResourceController_Sync(t *testing.T) {
	newSVM := func(name, group, resource string, conditions ...metav1.Condition) *svmv1.StorageVersionMigration {
		return &svmv1.StorageVersionMigration{
			ObjectMeta: metav1.ObjectMeta{
				Name: name,
			},
			Spec: svmv1.StorageVersionMigrationSpec{
				Resource: metav1.GroupResource{Group: group, Resource: resource},
			},
			Status: svmv1.StorageVersionMigrationStatus{
				Conditions: conditions,
			},
		}
	}

	newCRD := func(name string, generation int64, storageVersion string) *apiextensionsv1.CustomResourceDefinition {
		return &apiextensionsv1.CustomResourceDefinition{
			ObjectMeta: metav1.ObjectMeta{
				Name:       name,
				Generation: generation,
			},
			Spec: apiextensionsv1.CustomResourceDefinitionSpec{
				Versions: []apiextensionsv1.CustomResourceDefinitionVersion{
					{Name: "v1", Storage: storageVersion == "v1"},
					{Name: "v2", Storage: storageVersion == "v2"},
				},
			},
			Status: apiextensionsv1.CustomResourceDefinitionStatus{
				StoredVersions: []string{"v1", "v2"},
			},
		}
	}

	withOwnedStatus := func(crd *apiextensionsv1.CustomResourceDefinition, statusFields string) *apiextensionsv1.CustomResourceDefinition {
		owned := metav1.ManagedFieldsEntry{
			Manager:     MigrationRunnerControllerName,
			Operation:   metav1.ManagedFieldsOperationApply,
			Subresource: "status",
			APIVersion:  apiextensionsv1.SchemeGroupVersion.String(),
			FieldsType:  "FieldsV1",
			FieldsV1:    metav1.NewFieldsV1(`{"f:status":{` + statusFields + `}}`),
		}

		// Only the entry of the controller's own status applies counts, not similar ones.
		other := owned
		other.FieldsV1 = metav1.NewFieldsV1(`{"f:status":{"f:storedVersions":{}}}`)
		otherManager, otherOperation, otherSubresource := other, other, other
		otherManager.Manager = "other"
		otherOperation.Operation = metav1.ManagedFieldsOperationUpdate
		otherSubresource.Subresource = ""

		crd.ManagedFields = []metav1.ManagedFieldsEntry{otherManager, otherOperation, otherSubresource, owned}
		return crd
	}
	const ownedConditionsField = `"f:conditions":{"k:{\"type\":\"StorageMigrating\"}":{".":{},"f:lastTransitionTime":{},"f:message":{},"f:observedGeneration":{},"f:reason":{},"f:status":{},"f:type":{}}}`

	// ownedConditions makes the controller the owner of only its condition, as before the first successful migration.
	ownedConditions := func(crd *apiextensionsv1.CustomResourceDefinition) *apiextensionsv1.CustomResourceDefinition {
		return withOwnedStatus(crd, ownedConditionsField)
	}

	// ownedStoredVersions makes the controller also the owner of storedVersions, as after a successful migration.
	ownedStoredVersions := func(crd *apiextensionsv1.CustomResourceDefinition) *apiextensionsv1.CustomResourceDefinition {
		return withOwnedStatus(crd, ownedConditionsField+`,"f:storedVersions":{}`)
	}

	newMigratingCRD := func(name string, generation, observedGeneration int64, storageVersion string) *apiextensionsv1.CustomResourceDefinition {
		crd := newCRD(name, generation, storageVersion)
		crd.Status.Conditions = []apiextensionsv1.CustomResourceDefinitionCondition{
			{
				Type:               apiextensionsv1.StorageMigrating,
				Status:             apiextensionsv1.ConditionTrue,
				ObservedGeneration: observedGeneration,
				Reason:             "MigrationRunning",
			},
		}
		return ownedConditions(crd)
	}

	newCRDPatchAction := func(name string, conditions []apiextensionsv1.CustomResourceDefinitionCondition, storedVersions []string) k8stesting.PatchAction {
		statusMap := map[string]interface{}{
			"conditions": conditions,
		}
		if storedVersions != nil {
			statusMap["storedVersions"] = storedVersions
		}
		patchObj := map[string]interface{}{
			"status": statusMap,
		}
		patch, err := json.Marshal(patchObj)
		if err != nil {
			panic(err)
		}
		return k8stesting.NewPatchAction(
			apiextensionsv1.SchemeGroupVersion.WithResource("customresourcedefinitions"),
			"",
			name,
			types.MergePatchType,
			patch,
		)
	}

	testCases := []struct {
		name              string
		svms              []*svmv1.StorageVersionMigration
		crd               *apiextensionsv1.CustomResourceDefinition
		expectErr         bool
		expectKubeActions []k8stesting.Action
		expectCRDActions  []k8stesting.Action
	}{
		{
			name:      "Initial sync: CRD missing",
			svms:      []*svmv1.StorageVersionMigration{newSVM("test-svm", "example.com", "widgets")},
			expectErr: false,
			expectKubeActions: []k8stesting.Action{
				k8stesting.NewUpdateAction(
					svmv1.SchemeGroupVersion.WithResource("storageversionmigrations"),
					"",
					newSVM("test-svm", "example.com", "widgets", metav1.Condition{
						Type:    string(svmv1.MigrationRunning),
						Status:  metav1.ConditionTrue,
						Reason:  "MigrationRunning",
						Message: "The migration is running",
					}),
				),
			},
		},
		{
			name:      "Initial sync: CRD exists",
			svms:      []*svmv1.StorageVersionMigration{newSVM("test-svm", "example.com", "widgets")},
			crd:       newCRD("widgets.example.com", 1, "v2"),
			expectErr: false,
			expectKubeActions: []k8stesting.Action{
				k8stesting.NewUpdateAction(
					svmv1.SchemeGroupVersion.WithResource("storageversionmigrations"),
					"",
					newSVM("test-svm", "example.com", "widgets", metav1.Condition{
						Type:    string(svmv1.MigrationRunning),
						Status:  metav1.ConditionTrue,
						Reason:  "MigrationRunning",
						Message: "The migration is running",
					}),
				),
			},
			expectCRDActions: []k8stesting.Action{
				newCRDPatchAction(
					"widgets.example.com",
					[]apiextensionsv1.CustomResourceDefinitionCondition{
						{
							Type:    apiextensionsv1.StorageMigrating,
							Status:  apiextensionsv1.ConditionTrue,
							Reason:  "MigrationRunning",
							Message: "Migration test-svm is running",
						},
					},
					nil,
				),
			},
		},
		{
			name:      "Initial sync: an earlier migration of the CRD failed",
			svms:      []*svmv1.StorageVersionMigration{newSVM("test-svm", "example.com", "widgets")},
			crd:       ownedConditions(newCRD("widgets.example.com", 1, "v2")),
			expectErr: false,
			expectKubeActions: []k8stesting.Action{
				k8stesting.NewUpdateAction(
					svmv1.SchemeGroupVersion.WithResource("storageversionmigrations"),
					"",
					newSVM("test-svm", "example.com", "widgets", metav1.Condition{
						Type:    string(svmv1.MigrationRunning),
						Status:  metav1.ConditionTrue,
						Reason:  "MigrationRunning",
						Message: "The migration is running",
					}),
				),
			},
			expectCRDActions: []k8stesting.Action{
				newCRDPatchAction(
					"widgets.example.com",
					[]apiextensionsv1.CustomResourceDefinitionCondition{
						{
							Type:    apiextensionsv1.StorageMigrating,
							Status:  apiextensionsv1.ConditionTrue,
							Reason:  "MigrationRunning",
							Message: "Migration test-svm is running",
						},
					},
					nil,
				),
			},
		},
		{
			name:      "Initial sync: CRD was migrated before",
			svms:      []*svmv1.StorageVersionMigration{newSVM("test-svm", "example.com", "widgets")},
			crd:       ownedStoredVersions(newCRD("widgets.example.com", 1, "v2")),
			expectErr: false,
			expectKubeActions: []k8stesting.Action{
				k8stesting.NewUpdateAction(
					svmv1.SchemeGroupVersion.WithResource("storageversionmigrations"),
					"",
					newSVM("test-svm", "example.com", "widgets", metav1.Condition{
						Type:    string(svmv1.MigrationRunning),
						Status:  metav1.ConditionTrue,
						Reason:  "MigrationRunning",
						Message: "The migration is running",
					}),
				),
			},
			expectCRDActions: []k8stesting.Action{
				newCRDPatchAction(
					"widgets.example.com",
					[]apiextensionsv1.CustomResourceDefinitionCondition{
						{
							Type:    apiextensionsv1.StorageMigrating,
							Status:  apiextensionsv1.ConditionTrue,
							Reason:  "MigrationRunning",
							Message: "Migration test-svm is running",
						},
					},
					[]string{"v1", "v2"},
				),
			},
		},
		{
			name: "Migration running (No-op)",
			svms: []*svmv1.StorageVersionMigration{newSVM("test-svm", "example.com", "widgets", metav1.Condition{
				Type:   string(svmv1.MigrationRunning),
				Status: metav1.ConditionTrue,
			}, metav1.Condition{
				Type:   string(svmv1.MigrationRunning),
				Status: metav1.ConditionTrue,
			})},
			crd:       newCRD("widgets.example.com", 1, "v2"),
			expectErr: false,
		},
		{
			name: "Migration succeeded: Update CRD stored versions",
			svms: []*svmv1.StorageVersionMigration{newSVM("test-svm", "example.com", "widgets",
				metav1.Condition{
					Type:   string(svmv1.MigrationSucceeded),
					Status: metav1.ConditionTrue,
				},
				metav1.Condition{
					Type:   string(svmv1.MigrationRunning),
					Status: metav1.ConditionTrue,
				},
			)},
			crd: func() *apiextensionsv1.CustomResourceDefinition {
				c := newCRD("widgets.example.com", 1, "v2")
				c.Status.Conditions = []apiextensionsv1.CustomResourceDefinitionCondition{
					{
						Type:               apiextensionsv1.StorageMigrating,
						Status:             apiextensionsv1.ConditionTrue,
						ObservedGeneration: 1,
						Reason:             "MigrationRunning",
					},
				}
				return c
			}(),
			expectErr: false,
			expectCRDActions: []k8stesting.Action{
				newCRDPatchAction(
					"widgets.example.com",
					[]apiextensionsv1.CustomResourceDefinitionCondition{
						{
							Type:    apiextensionsv1.StorageMigrating,
							Status:  apiextensionsv1.ConditionFalse,
							Reason:  "MigrationSucceeded",
							Message: "The migration has succeeded and the stored versions have been updated",
						},
					},
					[]string{"v2"},
				),
			},
		},
		{
			name: "Migration succeeded: CRD generation mismatch (No update)",
			svms: []*svmv1.StorageVersionMigration{newSVM("test-svm", "example.com", "widgets",
				metav1.Condition{
					Type:   string(svmv1.MigrationSucceeded),
					Status: metav1.ConditionTrue,
				},
				metav1.Condition{
					Type:   string(svmv1.MigrationRunning),
					Status: metav1.ConditionTrue,
				},
			)},
			crd:       newMigratingCRD("widgets.example.com", 2, 1, "v2"),
			expectErr: false,
			expectCRDActions: []k8stesting.Action{
				newCRDPatchAction(
					"widgets.example.com",
					[]apiextensionsv1.CustomResourceDefinitionCondition{
						{
							Type:    apiextensionsv1.StorageMigrating,
							Status:  apiextensionsv1.ConditionFalse,
							Reason:  "MigrationSucceeded",
							Message: "The migration has succeeded but the stored versions have not been updated due to a generation mismatch",
						},
					},
					nil,
				),
			},
		},
		{
			name: "Migration succeeded: CRD generation mismatch, CRD was migrated before",
			svms: []*svmv1.StorageVersionMigration{newSVM("test-svm", "example.com", "widgets",
				metav1.Condition{
					Type:   string(svmv1.MigrationSucceeded),
					Status: metav1.ConditionTrue,
				},
				metav1.Condition{
					Type:   string(svmv1.MigrationRunning),
					Status: metav1.ConditionTrue,
				},
			)},
			crd:       ownedStoredVersions(newMigratingCRD("widgets.example.com", 2, 1, "v2")),
			expectErr: false,
			expectCRDActions: []k8stesting.Action{
				newCRDPatchAction(
					"widgets.example.com",
					[]apiextensionsv1.CustomResourceDefinitionCondition{
						{
							Type:    apiextensionsv1.StorageMigrating,
							Status:  apiextensionsv1.ConditionFalse,
							Reason:  "MigrationSucceeded",
							Message: "The migration has succeeded but the stored versions have not been updated due to a generation mismatch",
						},
					},
					[]string{"v1", "v2"},
				),
			},
		},
		{
			name: "Migration failed: CRD condition updated, stored versions kept",
			svms: []*svmv1.StorageVersionMigration{newSVM("test-svm", "example.com", "widgets",
				metav1.Condition{
					Type:   string(svmv1.MigrationFailed),
					Status: metav1.ConditionTrue,
				},
				metav1.Condition{
					Type:   string(svmv1.MigrationRunning),
					Status: metav1.ConditionTrue,
				},
			)},
			crd:       newMigratingCRD("widgets.example.com", 1, 1, "v2"),
			expectErr: false,
			expectCRDActions: []k8stesting.Action{
				newCRDPatchAction(
					"widgets.example.com",
					[]apiextensionsv1.CustomResourceDefinitionCondition{
						{
							Type:    apiextensionsv1.StorageMigrating,
							Status:  apiextensionsv1.ConditionFalse,
							Reason:  "MigrationFailed",
							Message: "The migration has failed",
						},
					},
					nil,
				),
			},
		},
		{
			name: "Migration failed: CRD condition updated, stored versions kept, CRD was migrated before",
			svms: []*svmv1.StorageVersionMigration{newSVM("test-svm", "example.com", "widgets",
				metav1.Condition{
					Type:   string(svmv1.MigrationFailed),
					Status: metav1.ConditionTrue,
				},
				metav1.Condition{
					Type:   string(svmv1.MigrationRunning),
					Status: metav1.ConditionTrue,
				},
			)},
			crd:       ownedStoredVersions(newMigratingCRD("widgets.example.com", 1, 1, "v2")),
			expectErr: false,
			expectCRDActions: []k8stesting.Action{
				newCRDPatchAction(
					"widgets.example.com",
					[]apiextensionsv1.CustomResourceDefinitionCondition{
						{
							Type:    apiextensionsv1.StorageMigrating,
							Status:  apiextensionsv1.ConditionFalse,
							Reason:  "MigrationFailed",
							Message: "The migration has failed",
						},
					},
					[]string{"v1", "v2"},
				),
			},
		},
		{
			name: "Cleanup admission updates SVM condition",
			svms: []*svmv1.StorageVersionMigration{newSVM("test-svm", "example.com", "widgets",
				metav1.Condition{
					Type:   string(svmv1.MigrationSucceeded),
					Status: metav1.ConditionTrue,
				},
				metav1.Condition{
					Type:               string(svmv1.MigrationRunning),
					Status:             metav1.ConditionTrue,
					Reason:             "MigrationRunning",
					ObservedGeneration: 1,
				},
			)},
			expectErr: false,
			expectKubeActions: []k8stesting.Action{
				k8stesting.NewUpdateSubresourceAction(
					svmv1.SchemeGroupVersion.WithResource("storageversionmigrations"),
					"status",
					"",
					newSVM("test-svm", "example.com", "widgets",
						metav1.Condition{
							Type:   string(svmv1.MigrationSucceeded),
							Status: metav1.ConditionTrue,
						},
						metav1.Condition{
							Type:   string(svmv1.MigrationRunning),
							Status: metav1.ConditionFalse,
							Reason: "MigrationCompleted",
						},
					),
				),
			},
		},
		{
			name: "Promote older SVM first",
			svms: []*svmv1.StorageVersionMigration{
				func() *svmv1.StorageVersionMigration {
					svm := newSVM("test-svm-newer", "example.com", "widgets")
					svm.CreationTimestamp = metav1.Time{Time: time.Now().Add(1 * time.Hour)}
					return svm
				}(),
				func() *svmv1.StorageVersionMigration {
					svm := newSVM("test-svm-older", "example.com", "widgets")
					svm.CreationTimestamp = metav1.Time{Time: time.Now().Add(-1 * time.Hour)}
					return svm
				}(),
			},
			expectErr: false,
			expectKubeActions: []k8stesting.Action{
				k8stesting.NewUpdateAction(
					svmv1.SchemeGroupVersion.WithResource("storageversionmigrations"),
					"",
					newSVM("test-svm-older", "example.com", "widgets", metav1.Condition{
						Type:    string(svmv1.MigrationRunning),
						Status:  metav1.ConditionTrue,
						Reason:  "MigrationRunning",
						Message: "The migration is running",
					}),
				),
			},
		},
	}

	filterActions := func(actions []k8stesting.Action) []k8stesting.Action {
		var ret []k8stesting.Action
		for _, action := range actions {
			if action.GetVerb() == "list" || action.GetVerb() == "watch" || action.GetVerb() == "get" {
				continue
			}
			ret = append(ret, action)
		}
		return ret
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			logger, ctx := ktesting.NewTestContext(t)
			var initialSVMs []runtime.Object
			for _, svm := range tc.svms {
				initialSVMs = append(initialSVMs, svm)
			}
			kubeClient := kubefake.NewClientset(initialSVMs...)

			kubeInformerFactory := svminformers.NewSharedInformerFactory(kubeClient, 0)
			svmInformer := kubeInformerFactory.Storagemigration().V1().StorageVersionMigrations()
			for _, svm := range tc.svms {
				err := svmInformer.Informer().GetStore().Add(svm)
				require.NoError(t, err)
			}

			var initialCRDs []runtime.Object
			if tc.crd != nil {
				initialCRDs = append(initialCRDs, tc.crd)
			}
			crdClientSet := apiextensionsfake.NewClientset(initialCRDs...)

			crdScheme := runtime.NewScheme()
			_ = apiextensionsv1.AddToScheme(crdScheme)
			crdTracker := k8stesting.NewObjectTrackerWithLogger(logger, crdScheme, serializer.NewCodecFactory(crdScheme).UniversalDecoder())

			for _, obj := range initialCRDs {
				_ = crdTracker.Add(obj)
			}

			crdClientSet.PrependReactor("*", "*", k8stesting.ObjectReaction(crdTracker))

			controller := NewCustomResourceController(
				ctx,
				kubeClient,
				svmInformer,
				crdClientSet.ApiextensionsV1().CustomResourceDefinitions(),
			)
			defer controller.queue.ShutDown()

			resource := metav1.GroupResource{Group: "example.com", Resource: "widgets"}
			if len(tc.svms) > 0 {
				resource = tc.svms[0].Spec.Resource
			}

			err := controller.sync(ctx, resource)

			if tc.expectErr {
				require.Error(t, err)
			} else {
				require.NoError(t, err)
			}

			if tc.expectKubeActions != nil {
				kubeActions := filterActions(kubeClient.Actions())
				require.Len(t, kubeActions, len(tc.expectKubeActions), "mismatched number of kube client actions")

				for i, expected := range tc.expectKubeActions {
					actual := kubeActions[i]
					require.Equal(t, expected.GetVerb(), actual.GetVerb(), "kube action %d: verb mismatch", i)
					require.Equal(t, expected.GetResource(), actual.GetResource(), "kube action %d: resource mismatch", i)

					if updateAction, ok := actual.(k8stesting.UpdateAction); ok {
						actualObj := updateAction.GetObject().(*svmv1.StorageVersionMigration)
						expectedObj := expected.(k8stesting.UpdateAction).GetObject().(*svmv1.StorageVersionMigration)

						require.Equal(t, expectedObj.Name, actualObj.Name, "object name mismatch")
						require.Len(t, actualObj.Status.Conditions, len(expectedObj.Status.Conditions), "condition count mismatch")
						for j, expCond := range expectedObj.Status.Conditions {
							actCond := actualObj.Status.Conditions[j]
							require.Equal(t, expCond.Type, actCond.Type, "condition type mismatch")
							require.Equal(t, expCond.Status, actCond.Status, "condition status mismatch")
							if expCond.Reason != "" {
								require.Equal(t, expCond.Reason, actCond.Reason, "condition reason mismatch")
							}
						}
					}
				}
			}

			// Verify CRD status updates
			if tc.expectCRDActions != nil {
				crdActions := filterActions(crdClientSet.Actions())
				require.Len(t, crdActions, len(tc.expectCRDActions), "mismatched number of crd client actions")

				for i, expected := range tc.expectCRDActions {
					actual := crdActions[i]
					require.Equal(t, expected.GetVerb(), actual.GetVerb(), "crd action %d: verb mismatch", i)

					if patchAction, ok := actual.(k8stesting.PatchAction); ok {
						actualPatch := patchAction.GetPatch()
						expectedPatch := expected.(k8stesting.PatchAction).GetPatch()

						var actualMap, expectedMap map[string]interface{}
						require.NoError(t, json.Unmarshal(actualPatch, &actualMap))
						require.NoError(t, json.Unmarshal(expectedPatch, &expectedMap))

						// Helper to verify conditions ignoring LastTransitionTime
						actualStatus := actualMap["status"].(map[string]interface{})
						expectedStatus := expectedMap["status"].(map[string]interface{})

						if expectedConds, ok := expectedStatus["conditions"].([]interface{}); ok {
							actualConds := actualStatus["conditions"].([]interface{})
							require.Len(t, actualConds, len(expectedConds))
							for k, expC := range expectedConds {
								expCondMap := expC.(map[string]interface{})
								actCondMap := actualConds[k].(map[string]interface{})
								require.Equal(t, expCondMap["type"], actCondMap["type"])
								require.Equal(t, expCondMap["status"], actCondMap["status"])
								require.Equal(t, expCondMap["reason"], actCondMap["reason"])
								require.Equal(t, expCondMap["message"], actCondMap["message"])
							}
							// Remove conditions for deep equal of the rest
							delete(actualStatus, "conditions")
							delete(expectedStatus, "conditions")
						}

						require.Equal(t, expectedStatus, actualStatus)
					}
				}
			}
		})
	}
}

// TestCustomResourceController_SyncRetry plays the syncs of whole migrations, in which an SVM
// status update fails. The fake clientset doesn't record the subresource of an apply, so the
// controller never sees itself as the owner of storedVersions here. TestCustomResourceController_Sync
// and the integration test cover that.
func TestCustomResourceController_SyncRetry(t *testing.T) {
	const crdName = "widgets.example.com"
	resource := metav1.GroupResource{Group: "example.com", Resource: "widgets"}
	allVersions := []string{"v1", "v2"}

	type harness struct {
		// sync runs the controller once, with the SVMs the informer saw last.
		sync func() error
		// updateInformer makes the informer see the current SVMs.
		updateInformer func()
		// failNextUpdate makes the next status update of the SVM fail.
		failNextUpdate func(svmName string)
		succeed        func(svmName string)
		changeCRDSpec  func()
		isRunning      func(svmName string) bool
		// expectCRD checks the stored versions and the status of the StorageMigrating condition.
		expectCRD func(storedVersions []string, migrating apiextensionsv1.ConditionStatus)
	}

	setup := func(t *testing.T, svmNames ...string) harness {
		_, ctx := ktesting.NewTestContext(t)

		var svms []runtime.Object
		for i, name := range svmNames {
			svms = append(svms, &svmv1.StorageVersionMigration{
				ObjectMeta: metav1.ObjectMeta{Name: name, CreationTimestamp: metav1.Unix(int64(i), 0)},
				Spec:       svmv1.StorageVersionMigrationSpec{Resource: resource},
			})
		}
		kubeClient := kubefake.NewClientset(svms...)
		svmClient := kubeClient.StoragemigrationV1().StorageVersionMigrations()
		failures := map[string]int{}
		kubeClient.PrependReactor("update", "storageversionmigrations", func(action k8stesting.Action) (bool, runtime.Object, error) {
			name := action.(k8stesting.UpdateAction).GetObject().(*svmv1.StorageVersionMigration).Name
			if failures[name] == 0 {
				return false, nil, nil
			}
			failures[name]--
			return true, nil, errors.New("injected failure")
		})

		crdClient := apiextensionsfake.NewClientset(&apiextensionsv1.CustomResourceDefinition{
			ObjectMeta: metav1.ObjectMeta{Name: crdName, Generation: 1},
			Spec: apiextensionsv1.CustomResourceDefinitionSpec{
				Versions: []apiextensionsv1.CustomResourceDefinitionVersion{
					{Name: "v1"},
					{Name: "v2", Storage: true},
				},
			},
			Status: apiextensionsv1.CustomResourceDefinitionStatus{StoredVersions: allVersions},
		}).ApiextensionsV1().CustomResourceDefinitions()

		svmInformer := svminformers.NewSharedInformerFactory(kubeClient, 0).Storagemigration().V1().StorageVersionMigrations()
		controller := NewCustomResourceController(ctx, kubeClient, svmInformer, crdClient)
		t.Cleanup(controller.queue.ShutDown)

		h := harness{
			sync: func() error { return controller.sync(ctx, resource) },
			updateInformer: func() {
				list, err := svmClient.List(ctx, metav1.ListOptions{})
				require.NoError(t, err)
				for i := range list.Items {
					require.NoError(t, svmInformer.Informer().GetStore().Update(&list.Items[i]))
				}
			},
			failNextUpdate: func(svmName string) { failures[svmName]++ },
			succeed: func(svmName string) {
				svm, err := svmClient.Get(ctx, svmName, metav1.GetOptions{})
				require.NoError(t, err)
				svm = setStatusConditions(svm, svmv1.MigrationSucceeded, migrationSuccessStatusReason, "")
				_, err = svmClient.UpdateStatus(ctx, svm, metav1.UpdateOptions{})
				require.NoError(t, err)
			},
			changeCRDSpec: func() {
				crd, err := crdClient.Get(ctx, crdName, metav1.GetOptions{})
				require.NoError(t, err)
				crd.Generation++
				_, err = crdClient.Update(ctx, crd, metav1.UpdateOptions{})
				require.NoError(t, err)
			},
			isRunning: func(svmName string) bool {
				svm, err := svmClient.Get(ctx, svmName, metav1.GetOptions{})
				require.NoError(t, err)
				return isRunning(svm)
			},
			expectCRD: func(storedVersions []string, migrating apiextensionsv1.ConditionStatus) {
				t.Helper()
				crd, err := crdClient.Get(ctx, crdName, metav1.GetOptions{})
				require.NoError(t, err)
				require.Equal(t, storedVersions, crd.Status.StoredVersions)
				cond := apihelpers.FindCRDCondition(crd, apiextensionsv1.StorageMigrating)
				require.NotNil(t, cond)
				require.Equal(t, migrating, cond.Status, cond.Message)
			},
		}
		h.updateInformer()
		return h
	}

	t.Run("update of the finished SVM fails", func(t *testing.T) {
		h := setup(t, "a")
		require.NoError(t, h.sync())
		h.expectCRD(allVersions, apiextensionsv1.ConditionTrue)

		h.changeCRDSpec()
		h.succeed("a")
		h.updateInformer()
		h.failNextUpdate("a")
		require.Error(t, h.sync())
		h.expectCRD(allVersions, apiextensionsv1.ConditionFalse)
		require.True(t, h.isRunning("a"))

		// The CRD condition has the current generation now, but the CRD changed during the migration.
		require.NoError(t, h.sync())
		h.expectCRD(allVersions, apiextensionsv1.ConditionFalse)
		require.False(t, h.isRunning("a"))
	})

	t.Run("update of the next SVM fails and the informer is stale", func(t *testing.T) {
		h := setup(t, "a", "b")
		require.NoError(t, h.sync())
		require.True(t, h.isRunning("a"))
		require.False(t, h.isRunning("b"))

		h.changeCRDSpec()
		h.succeed("a")
		h.updateInformer()
		h.failNextUpdate("b")
		// If this already starts b, the injected failure makes it return an error and be retried.
		_ = h.sync()
		h.expectCRD(allVersions, apiextensionsv1.ConditionFalse)

		// The informer still shows a as running. A real server would reject the update of a
		// with a conflict, but only after the CRD was handled.
		require.NoError(t, h.sync())
		h.expectCRD(allVersions, apiextensionsv1.ConditionFalse)
		require.False(t, h.isRunning("a"))
		require.False(t, h.isRunning("b"))

		h.updateInformer()
		require.Error(t, h.sync())
		h.expectCRD(allVersions, apiextensionsv1.ConditionTrue)
		require.NoError(t, h.sync())
		h.expectCRD(allVersions, apiextensionsv1.ConditionTrue)
		require.True(t, h.isRunning("b"))

		h.succeed("b")
		h.updateInformer()
		require.NoError(t, h.sync())
		h.expectCRD([]string{"v2"}, apiextensionsv1.ConditionFalse)
	})
}
