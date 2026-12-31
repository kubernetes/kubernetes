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

package mutating

import (
	"context"
	"github.com/google/go-cmp/cmp"
	"testing"
	"time"

	admissionregistrationv1 "k8s.io/api/admissionregistration/v1"
	appsv1 "k8s.io/api/apps/v1"
	autoscalingv1 "k8s.io/api/autoscaling/v1"
	autoscalingv2 "k8s.io/api/autoscaling/v2"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/equality"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/conversion"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/util/managedfields"
	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/apiserver/pkg/admission"
	"k8s.io/apiserver/pkg/admission/plugin/policy/matching"
	"k8s.io/apiserver/pkg/admission/plugin/policy/mutating/patch"
	"k8s.io/client-go/informers"
	"k8s.io/client-go/kubernetes/fake"
	"k8s.io/client-go/openapi/openapitest"
	"k8s.io/utils/ptr"
)

func TestDispatcher(t *testing.T) {
	deploymentGVK := schema.GroupVersionKind{Group: "apps", Version: "v1", Kind: "Deployment"}
	deploymentGVR := schema.GroupVersionResource{Group: "apps", Version: "v1", Resource: "deployments"}
	testCases := []struct {
		name              string
		object, oldObject runtime.Object
		gvk               schema.GroupVersionKind
		gvr               schema.GroupVersionResource
		params            []runtime.Object // All params are expected to be ConfigMap for this test.
		policyHooks       []PolicyHook
		expect            runtime.Object
	}{
		{
			name: "simple patch",
			gvk:  deploymentGVK,
			gvr:  deploymentGVR,
			object: &appsv1.Deployment{
				TypeMeta: metav1.TypeMeta{
					Kind:       "Deployment",
					APIVersion: "apps/v1",
				},
				ObjectMeta: metav1.ObjectMeta{
					Name:      "d1",
					Namespace: "default",
				},
				Spec: appsv1.DeploymentSpec{
					Replicas: ptr.To[int32](1),
					Template: corev1.PodTemplateSpec{
						Spec: corev1.PodSpec{
							Volumes: []corev1.Volume{{Name: "x"}},
						},
					},
				}},
			policyHooks: []PolicyHook{
				{
					Policy: mutations(matchConstraints(policy("policy1"), &admissionregistrationv1.MatchResources{
						MatchPolicy:       ptr.To(admissionregistrationv1.Equivalent),
						NamespaceSelector: &metav1.LabelSelector{},
						ObjectSelector:    &metav1.LabelSelector{},
						ResourceRules: []admissionregistrationv1.NamedRuleWithOperations{
							{
								RuleWithOperations: admissionregistrationv1.RuleWithOperations{
									Rule: admissionregistrationv1.Rule{
										APIGroups:   []string{"apps"},
										APIVersions: []string{"v1"},
										Resources:   []string{"deployments"},
									},
									Operations: []admissionregistrationv1.OperationType{"*"},
								},
							},
						},
					}), admissionregistrationv1.Mutation{
						PatchType: admissionregistrationv1.PatchTypeApplyConfiguration,
						ApplyConfiguration: &admissionregistrationv1.ApplyConfiguration{
							Expression: `Object{
									spec: Object.spec{
										replicas: object.spec.replicas + 100
									}
								}`,
						}}),
					Bindings: []*admissionregistrationv1.MutatingAdmissionPolicyBinding{{
						ObjectMeta: metav1.ObjectMeta{Name: "binding"},
						Spec: admissionregistrationv1.MutatingAdmissionPolicyBindingSpec{
							PolicyName: "policy1",
						},
					}},
				},
			},
			expect: &appsv1.Deployment{
				ObjectMeta: metav1.ObjectMeta{
					Name:      "d1",
					Namespace: "default",
				},
				Spec: appsv1.DeploymentSpec{
					Replicas: ptr.To[int32](101),
					Template: corev1.PodTemplateSpec{
						Spec: corev1.PodSpec{
							Volumes: []corev1.Volume{{Name: "x"}},
						},
					},
					Strategy: appsv1.DeploymentStrategy{
						Type: appsv1.RollingUpdateDeploymentStrategyType,
					},
				}},
		},
		{
			name: "with param",
			gvk:  deploymentGVK,
			gvr:  deploymentGVR,
			object: &appsv1.Deployment{
				TypeMeta: metav1.TypeMeta{
					Kind:       "Deployment",
					APIVersion: "apps/v1",
				},
				ObjectMeta: metav1.ObjectMeta{
					Name:      "d1",
					Namespace: "default",
				},
				Spec: appsv1.DeploymentSpec{
					Replicas: ptr.To[int32](1),
					Template: corev1.PodTemplateSpec{
						Spec: corev1.PodSpec{
							Volumes: []corev1.Volume{{Name: "x"}},
						},
					},
					Strategy: appsv1.DeploymentStrategy{
						Type: appsv1.RollingUpdateDeploymentStrategyType,
					},
				}},
			params: []runtime.Object{
				&corev1.ConfigMap{
					TypeMeta: metav1.TypeMeta{
						APIVersion: "v1",
						Kind:       "ConfigMap",
					},
					ObjectMeta: metav1.ObjectMeta{
						Name:      "cm1",
						Namespace: "default",
					},
					Data: map[string]string{
						"key": "10",
					},
				},
			},
			policyHooks: []PolicyHook{
				{
					Policy: paramKind(mutations(matchConstraints(policy("policy1"), &admissionregistrationv1.MatchResources{
						MatchPolicy:       ptr.To(admissionregistrationv1.Equivalent),
						NamespaceSelector: &metav1.LabelSelector{},
						ObjectSelector:    &metav1.LabelSelector{},
						ResourceRules: []admissionregistrationv1.NamedRuleWithOperations{
							{
								RuleWithOperations: admissionregistrationv1.RuleWithOperations{
									Rule: admissionregistrationv1.Rule{
										APIGroups:   []string{"apps"},
										APIVersions: []string{"v1"},
										Resources:   []string{"deployments"},
									},
									Operations: []admissionregistrationv1.OperationType{"*"},
								},
							},
						}}),
						admissionregistrationv1.Mutation{
							PatchType: admissionregistrationv1.PatchTypeApplyConfiguration,
							ApplyConfiguration: &admissionregistrationv1.ApplyConfiguration{
								Expression: `Object{
									spec: Object.spec{
										replicas: object.spec.replicas + int(params.data['key'])
									}
								}`,
							}}),
						&admissionregistrationv1.ParamKind{
							APIVersion: "v1",
							Kind:       "ConfigMap",
						}),
					Bindings: []*admissionregistrationv1.MutatingAdmissionPolicyBinding{{
						ObjectMeta: metav1.ObjectMeta{Name: "binding"},
						Spec: admissionregistrationv1.MutatingAdmissionPolicyBindingSpec{
							PolicyName: "policy1",
							ParamRef:   &admissionregistrationv1.ParamRef{Name: "cm1", Namespace: "default"},
						},
					}},
				},
			},
			expect: &appsv1.Deployment{
				ObjectMeta: metav1.ObjectMeta{
					Name:      "d1",
					Namespace: "default",
				},
				Spec: appsv1.DeploymentSpec{
					Replicas: ptr.To[int32](11),
					Template: corev1.PodTemplateSpec{
						Spec: corev1.PodSpec{
							Volumes: []corev1.Volume{{Name: "x"}},
						},
					},
					Strategy: appsv1.DeploymentStrategy{
						Type: appsv1.RollingUpdateDeploymentStrategyType,
					},
				}},
		},
		{
			name: "both policies reinvoked",
			gvk:  deploymentGVK,
			gvr:  deploymentGVR,
			object: &appsv1.Deployment{
				TypeMeta: metav1.TypeMeta{
					Kind:       "Deployment",
					APIVersion: "apps/v1",
				},
				ObjectMeta: metav1.ObjectMeta{
					Name:      "d1",
					Namespace: "default",
				},
				Spec: appsv1.DeploymentSpec{
					Template: corev1.PodTemplateSpec{
						Spec: corev1.PodSpec{
							Volumes: []corev1.Volume{{Name: "x"}},
						},
					},
					Strategy: appsv1.DeploymentStrategy{
						Type: appsv1.RollingUpdateDeploymentStrategyType,
					},
				}},
			policyHooks: []PolicyHook{
				{
					Policy: mutations(matchConstraints(policy("policy1"), &admissionregistrationv1.MatchResources{
						MatchPolicy:       ptr.To(admissionregistrationv1.Equivalent),
						NamespaceSelector: &metav1.LabelSelector{},
						ObjectSelector:    &metav1.LabelSelector{},
						ResourceRules: []admissionregistrationv1.NamedRuleWithOperations{
							{
								RuleWithOperations: admissionregistrationv1.RuleWithOperations{
									Rule: admissionregistrationv1.Rule{
										APIGroups:   []string{"apps"},
										APIVersions: []string{"v1"},
										Resources:   []string{"deployments"},
									},
									Operations: []admissionregistrationv1.OperationType{"*"},
								},
							},
						},
					}), admissionregistrationv1.Mutation{
						PatchType: admissionregistrationv1.PatchTypeApplyConfiguration,
						ApplyConfiguration: &admissionregistrationv1.ApplyConfiguration{
							Expression: `Object{
									metadata: Object.metadata{
										labels: {"policy1": string(int(object.?metadata.labels["count"].orValue("1")) + 1)}
									}
								}`,
						}}),
					Bindings: []*admissionregistrationv1.MutatingAdmissionPolicyBinding{{
						ObjectMeta: metav1.ObjectMeta{Name: "binding"},
						Spec: admissionregistrationv1.MutatingAdmissionPolicyBindingSpec{
							PolicyName: "policy1",
						},
					}},
				},
				{
					Policy: mutations(matchConstraints(policy("policy2"), &admissionregistrationv1.MatchResources{
						MatchPolicy:       ptr.To(admissionregistrationv1.Equivalent),
						NamespaceSelector: &metav1.LabelSelector{},
						ObjectSelector:    &metav1.LabelSelector{},
						ResourceRules: []admissionregistrationv1.NamedRuleWithOperations{
							{
								RuleWithOperations: admissionregistrationv1.RuleWithOperations{
									Rule: admissionregistrationv1.Rule{
										APIGroups:   []string{"apps"},
										APIVersions: []string{"v1"},
										Resources:   []string{"deployments"},
									},
									Operations: []admissionregistrationv1.OperationType{"*"},
								},
							},
						},
					}), admissionregistrationv1.Mutation{
						PatchType: admissionregistrationv1.PatchTypeApplyConfiguration,
						ApplyConfiguration: &admissionregistrationv1.ApplyConfiguration{
							Expression: `Object{
									metadata: Object.metadata{
										labels: {"policy2": string(int(object.?metadata.labels["count"].orValue("1")) + 1)}
									}
								}`,
						}}),
					Bindings: []*admissionregistrationv1.MutatingAdmissionPolicyBinding{{
						ObjectMeta: metav1.ObjectMeta{Name: "binding"},
						Spec: admissionregistrationv1.MutatingAdmissionPolicyBindingSpec{
							PolicyName: "policy2",
						},
					}},
				},
			},
			expect: &appsv1.Deployment{
				ObjectMeta: metav1.ObjectMeta{
					Name:      "d1",
					Namespace: "default",
					Labels: map[string]string{
						"policy1": "2",
						"policy2": "2",
					},
				},
				Spec: appsv1.DeploymentSpec{
					Template: corev1.PodTemplateSpec{
						Spec: corev1.PodSpec{
							Volumes: []corev1.Volume{{Name: "x"}},
						},
					},
					Strategy: appsv1.DeploymentStrategy{
						Type: appsv1.RollingUpdateDeploymentStrategyType,
					},
				}},
		},
		{
			name: "1st policy sets match condition that 2nd policy matches",
			gvk:  deploymentGVK,
			gvr:  deploymentGVR,
			object: &appsv1.Deployment{
				TypeMeta: metav1.TypeMeta{
					Kind:       "Deployment",
					APIVersion: "apps/v1",
				},
				ObjectMeta: metav1.ObjectMeta{
					Name:      "d1",
					Namespace: "default",
				},
				Spec: appsv1.DeploymentSpec{
					Template: corev1.PodTemplateSpec{
						Spec: corev1.PodSpec{
							Volumes: []corev1.Volume{{Name: "x"}},
						},
					},
					Strategy: appsv1.DeploymentStrategy{
						Type: appsv1.RollingUpdateDeploymentStrategyType,
					},
				}},
			policyHooks: []PolicyHook{
				{
					Policy: &admissionregistrationv1.MutatingAdmissionPolicy{
						ObjectMeta: metav1.ObjectMeta{
							Name: "policy1",
						},
						Spec: admissionregistrationv1.MutatingAdmissionPolicySpec{
							MatchConstraints: &admissionregistrationv1.MatchResources{
								MatchPolicy:       ptr.To(admissionregistrationv1.Equivalent),
								NamespaceSelector: &metav1.LabelSelector{},
								ObjectSelector:    &metav1.LabelSelector{},
								ResourceRules: []admissionregistrationv1.NamedRuleWithOperations{
									{
										RuleWithOperations: admissionregistrationv1.RuleWithOperations{
											Rule: admissionregistrationv1.Rule{
												APIGroups:   []string{"apps"},
												APIVersions: []string{"v1"},
												Resources:   []string{"deployments"},
											},
											Operations: []admissionregistrationv1.OperationType{"*"},
										},
									},
								},
							},
							Mutations: []admissionregistrationv1.Mutation{{
								PatchType: admissionregistrationv1.PatchTypeApplyConfiguration,
								ApplyConfiguration: &admissionregistrationv1.ApplyConfiguration{
									Expression: `Object{
									metadata: Object.metadata{
										labels: {"environment": "production"}
									}
								}`}},
							},
						},
					},
					Bindings: []*admissionregistrationv1.MutatingAdmissionPolicyBinding{{
						ObjectMeta: metav1.ObjectMeta{Name: "binding"},
						Spec: admissionregistrationv1.MutatingAdmissionPolicyBindingSpec{
							PolicyName: "policy1",
						},
					}},
				},
				{
					Policy: &admissionregistrationv1.MutatingAdmissionPolicy{
						ObjectMeta: metav1.ObjectMeta{
							Name: "policy2",
						},
						Spec: admissionregistrationv1.MutatingAdmissionPolicySpec{
							MatchConstraints: &admissionregistrationv1.MatchResources{
								MatchPolicy:       ptr.To(admissionregistrationv1.Equivalent),
								NamespaceSelector: &metav1.LabelSelector{},
								ObjectSelector:    &metav1.LabelSelector{},
								ResourceRules: []admissionregistrationv1.NamedRuleWithOperations{
									{
										RuleWithOperations: admissionregistrationv1.RuleWithOperations{
											Rule: admissionregistrationv1.Rule{
												APIGroups:   []string{"apps"},
												APIVersions: []string{"v1"},
												Resources:   []string{"deployments"},
											},
											Operations: []admissionregistrationv1.OperationType{"*"},
										},
									},
								},
							},
							MatchConditions: []admissionregistrationv1.MatchCondition{
								{
									Name:       "prodonly",
									Expression: `object.?metadata.labels["environment"].orValue("") == "production"`,
								},
							},
							Mutations: []admissionregistrationv1.Mutation{{
								PatchType: admissionregistrationv1.PatchTypeApplyConfiguration,
								ApplyConfiguration: &admissionregistrationv1.ApplyConfiguration{
									Expression: `Object{
									metadata: Object.metadata{
										labels: {"policy1invoked": "true"}
									}
								}`}},
							},
						},
					},
					Bindings: []*admissionregistrationv1.MutatingAdmissionPolicyBinding{{
						ObjectMeta: metav1.ObjectMeta{Name: "binding"},
						Spec: admissionregistrationv1.MutatingAdmissionPolicyBindingSpec{
							PolicyName: "policy2",
						},
					}},
				},
			},
			expect: &appsv1.Deployment{
				ObjectMeta: metav1.ObjectMeta{
					Name:      "d1",
					Namespace: "default",
					Labels: map[string]string{
						"environment":    "production",
						"policy1invoked": "true",
					},
				},
				Spec: appsv1.DeploymentSpec{
					Template: corev1.PodTemplateSpec{
						Spec: corev1.PodSpec{
							Volumes: []corev1.Volume{{Name: "x"}},
						},
					},
					Strategy: appsv1.DeploymentStrategy{
						Type: appsv1.RollingUpdateDeploymentStrategyType,
					},
				}},
		},
		{
			// TODO: This behavior pre-exists with webhook match conditions but should be reconsidered
			name: "1st policy still does not match after 2nd policy sets match condition",
			gvk:  deploymentGVK,
			gvr:  deploymentGVR,
			object: &appsv1.Deployment{
				TypeMeta: metav1.TypeMeta{
					Kind:       "Deployment",
					APIVersion: "apps/v1",
				},
				ObjectMeta: metav1.ObjectMeta{
					Name:      "d1",
					Namespace: "default",
				},
				Spec: appsv1.DeploymentSpec{
					Template: corev1.PodTemplateSpec{
						Spec: corev1.PodSpec{
							Volumes: []corev1.Volume{{Name: "x"}},
						},
					},
					Strategy: appsv1.DeploymentStrategy{
						Type: appsv1.RollingUpdateDeploymentStrategyType,
					},
				}},
			policyHooks: []PolicyHook{
				{
					Policy: &admissionregistrationv1.MutatingAdmissionPolicy{
						ObjectMeta: metav1.ObjectMeta{
							Name: "policy1",
						},
						Spec: admissionregistrationv1.MutatingAdmissionPolicySpec{
							MatchConstraints: &admissionregistrationv1.MatchResources{
								MatchPolicy:       ptr.To(admissionregistrationv1.Equivalent),
								NamespaceSelector: &metav1.LabelSelector{},
								ObjectSelector:    &metav1.LabelSelector{},
								ResourceRules: []admissionregistrationv1.NamedRuleWithOperations{
									{
										RuleWithOperations: admissionregistrationv1.RuleWithOperations{
											Rule: admissionregistrationv1.Rule{
												APIGroups:   []string{"apps"},
												APIVersions: []string{"v1"},
												Resources:   []string{"deployments"},
											},
											Operations: []admissionregistrationv1.OperationType{"*"},
										},
									},
								},
							},
							MatchConditions: []admissionregistrationv1.MatchCondition{
								{
									Name:       "prodonly",
									Expression: `object.?metadata.labels["environment"].orValue("") == "production"`,
								},
							},
							Mutations: []admissionregistrationv1.Mutation{{
								PatchType: admissionregistrationv1.PatchTypeApplyConfiguration,
								ApplyConfiguration: &admissionregistrationv1.ApplyConfiguration{
									Expression: `Object{
									metadata: Object.metadata{
										labels: {"policy1invoked": "true"}
									}
								}`}},
							},
						},
					},
					Bindings: []*admissionregistrationv1.MutatingAdmissionPolicyBinding{{
						ObjectMeta: metav1.ObjectMeta{Name: "binding"},
						Spec: admissionregistrationv1.MutatingAdmissionPolicyBindingSpec{
							PolicyName: "policy1",
						},
					}},
				},
				{
					Policy: &admissionregistrationv1.MutatingAdmissionPolicy{
						ObjectMeta: metav1.ObjectMeta{
							Name: "policy2",
						},
						Spec: admissionregistrationv1.MutatingAdmissionPolicySpec{
							MatchConstraints: &admissionregistrationv1.MatchResources{
								MatchPolicy:       ptr.To(admissionregistrationv1.Equivalent),
								NamespaceSelector: &metav1.LabelSelector{},
								ObjectSelector:    &metav1.LabelSelector{},
								ResourceRules: []admissionregistrationv1.NamedRuleWithOperations{
									{
										RuleWithOperations: admissionregistrationv1.RuleWithOperations{
											Rule: admissionregistrationv1.Rule{
												APIGroups:   []string{"apps"},
												APIVersions: []string{"v1"},
												Resources:   []string{"deployments"},
											},
											Operations: []admissionregistrationv1.OperationType{"*"},
										},
									},
								},
							},
							Mutations: []admissionregistrationv1.Mutation{{
								PatchType: admissionregistrationv1.PatchTypeApplyConfiguration,
								ApplyConfiguration: &admissionregistrationv1.ApplyConfiguration{
									Expression: `Object{
									metadata: Object.metadata{
										labels: {"environment": "production"}
									}
								}`}},
							},
						},
					},
					Bindings: []*admissionregistrationv1.MutatingAdmissionPolicyBinding{{
						ObjectMeta: metav1.ObjectMeta{Name: "binding"},
						Spec: admissionregistrationv1.MutatingAdmissionPolicyBindingSpec{
							PolicyName: "policy2",
						},
					}},
				},
			},
			expect: &appsv1.Deployment{
				ObjectMeta: metav1.ObjectMeta{
					Name:      "d1",
					Namespace: "default",
					Labels: map[string]string{
						"environment": "production",
					},
				},
				Spec: appsv1.DeploymentSpec{
					Template: corev1.PodTemplateSpec{
						Spec: corev1.PodSpec{
							Volumes: []corev1.Volume{{Name: "x"}},
						},
					},
					Strategy: appsv1.DeploymentStrategy{
						Type: appsv1.RollingUpdateDeploymentStrategyType,
					},
				}},
		},
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	tcManager := patch.NewTypeConverterManager(nil, openapitest.NewEmbeddedFileClient())
	go tcManager.Run(ctx)

	err := wait.PollUntilContextTimeout(ctx, 100*time.Millisecond, time.Second, true, func(context.Context) (done bool, err error) {
		converter := tcManager.GetTypeConverter(deploymentGVK)
		return converter != nil, nil
	})
	if err != nil {
		t.Fatal(err)
	}

	scheme := runtime.NewScheme()
	err = appsv1.AddToScheme(scheme)
	if err != nil {
		t.Fatal(err)
	}
	err = corev1.AddToScheme(scheme)
	if err != nil {
		t.Fatal(err)
	}

	// Register a fake defaulter since registering the full defaulter adds noise
	// and creates dep cycles.
	scheme.AddTypeDefaultingFunc(&appsv1.Deployment{},
		func(obj interface{}) { fakeSetDefaultForDeployment(obj.(*appsv1.Deployment)) })

	objectInterfaces := admission.NewObjectInterfacesFromScheme(scheme)

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			client := fake.NewClientset(tc.params...)

			// always include default namespace
			err := client.Tracker().Add(&corev1.Namespace{
				TypeMeta: metav1.TypeMeta{
					APIVersion: "v1",
					Kind:       "Namespace",
				},
				ObjectMeta: metav1.ObjectMeta{
					Name: "default",
				},
				Spec: corev1.NamespaceSpec{},
			})
			if err != nil {
				t.Fatal(err)
			}

			informerFactory := informers.NewSharedInformerFactory(client, 0)
			matcher := matching.NewMatcher(informerFactory.Core().V1().Namespaces().Lister(), client)
			paramInformer, err := informerFactory.ForResource(schema.GroupVersionResource{Version: "v1", Resource: "configmaps"})
			if err != nil {
				t.Fatal(err)
			}
			informerFactory.Start(ctx.Done())
			informerFactory.WaitForCacheSync(ctx.Done())
			for i, h := range tc.policyHooks {
				tc.policyHooks[i].ParamInformer = paramInformer
				tc.policyHooks[i].ParamScope = testParamScope{}
				tc.policyHooks[i].Evaluator = compilePolicy(h.Policy)
			}

			dispatcher := NewDispatcher(fakeAuthorizer{}, matcher, tcManager)
			err = dispatcher.Start(ctx)
			if err != nil {
				t.Fatalf("error starting dispatcher: %v", err)
			}

			metaAccessor, err := meta.Accessor(tc.object)
			if err != nil {
				t.Fatal(err)
			}

			attrs := admission.NewAttributesRecord(tc.object, tc.oldObject, tc.gvk,
				metaAccessor.GetNamespace(), metaAccessor.GetName(), tc.gvr,
				"", admission.Create, &metav1.CreateOptions{}, false, nil)
			vAttrs := &admission.VersionedAttributes{
				Attributes:         attrs,
				VersionedKind:      tc.gvk,
				VersionedObject:    admission.NewLazyObject(tc.object),
				VersionedOldObject: admission.NewLazyObject(tc.oldObject),
			}

			err = dispatcher.Dispatch(ctx, vAttrs, objectInterfaces, tc.policyHooks)
			if err != nil {
				t.Fatalf("error dispatching policy hooks: %v", err)
			}

			obj := vAttrs.VersionedObject.Object()
			if !equality.Semantic.DeepEqual(obj, tc.expect) {
				t.Errorf("unexpected result, got diff:\n%s\n", cmp.Diff(tc.expect, obj))
			}
		})
	}
}

type testParamScope struct{}

func (t testParamScope) Name() meta.RESTScopeName {
	return meta.RESTScopeNameNamespace
}

var _ meta.RESTScope = testParamScope{}

func fakeSetDefaultForDeployment(obj *appsv1.Deployment) {
	// Just default strategy type so the tests have a defaulted field to observe
	strategy := &obj.Spec.Strategy
	if strategy.Type == "" {
		strategy.Type = appsv1.RollingUpdateDeploymentStrategyType
	}
}

type deducedTypeConverterManager struct {
	converter managedfields.TypeConverter
}

func (m *deducedTypeConverterManager) GetTypeConverter(_ schema.GroupVersionKind) managedfields.TypeConverter {
	return m.converter
}

func (m *deducedTypeConverterManager) Run(_ context.Context) {}

func TestDispatcherEquivalentGVKs(t *testing.T) {
	hpaV1GVK := autoscalingv1.SchemeGroupVersion.WithKind("HorizontalPodAutoscaler")
	hpaV1GVR := autoscalingv1.SchemeGroupVersion.WithResource("horizontalpodautoscalers")
	hpaV2GVK := autoscalingv2.SchemeGroupVersion.WithKind("HorizontalPodAutoscaler")
	hpaV2GVR := autoscalingv2.SchemeGroupVersion.WithResource("horizontalpodautoscalers")

	scheme := runtime.NewScheme()
	if err := autoscalingv1.AddToScheme(scheme); err != nil {
		t.Fatal(err)
	}
	if err := autoscalingv2.AddToScheme(scheme); err != nil {
		t.Fatal(err)
	}
	if err := corev1.AddToScheme(scheme); err != nil {
		t.Fatal(err)
	}
	if err := scheme.AddConversionFunc((*autoscalingv1.HorizontalPodAutoscaler)(nil), (*autoscalingv2.HorizontalPodAutoscaler)(nil), func(a, b interface{}, _ conversion.Scope) error {
		src := a.(*autoscalingv1.HorizontalPodAutoscaler)
		dst := b.(*autoscalingv2.HorizontalPodAutoscaler)
		src.ObjectMeta.DeepCopyInto(&dst.ObjectMeta)
		if src.Spec.MinReplicas != nil {
			dst.Spec.MinReplicas = ptr.To(*src.Spec.MinReplicas)
		} else {
			dst.Spec.MinReplicas = nil
		}
		dst.Spec.MaxReplicas = src.Spec.MaxReplicas
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	if err := scheme.AddConversionFunc((*autoscalingv2.HorizontalPodAutoscaler)(nil), (*autoscalingv1.HorizontalPodAutoscaler)(nil), func(a, b interface{}, _ conversion.Scope) error {
		src := a.(*autoscalingv2.HorizontalPodAutoscaler)
		dst := b.(*autoscalingv1.HorizontalPodAutoscaler)
		src.ObjectMeta.DeepCopyInto(&dst.ObjectMeta)
		if src.Spec.MinReplicas != nil {
			dst.Spec.MinReplicas = ptr.To(*src.Spec.MinReplicas)
		} else {
			dst.Spec.MinReplicas = nil
		}
		dst.Spec.MaxReplicas = src.Spec.MaxReplicas
		return nil
	}); err != nil {
		t.Fatal(err)
	}

	mapper := runtime.NewEquivalentResourceRegistryWithIdentity(func(resource schema.GroupResource) string {
		if resource.Resource == "horizontalpodautoscalers" {
			return "/horizontalpodautoscalers"
		}
		return ""
	})
	mapper.RegisterKindFor(hpaV1GVR, "", hpaV1GVK)
	mapper.RegisterKindFor(hpaV2GVR, "", hpaV2GVK)

	objectInterfaces := &admission.RuntimeObjectInterfaces{
		ObjectCreater:            scheme,
		ObjectTyper:              scheme,
		ObjectDefaulter:          scheme,
		ObjectConvertor:          scheme,
		EquivalentResourceMapper: mapper,
	}

	hpaRule := func(version string) *admissionregistrationv1.MatchResources {
		return &admissionregistrationv1.MatchResources{
			MatchPolicy:       ptr.To(admissionregistrationv1.Equivalent),
			NamespaceSelector: &metav1.LabelSelector{},
			ObjectSelector:    &metav1.LabelSelector{},
			ResourceRules: []admissionregistrationv1.NamedRuleWithOperations{
				{
					RuleWithOperations: admissionregistrationv1.RuleWithOperations{
						Rule: admissionregistrationv1.Rule{
							APIGroups:   []string{"autoscaling"},
							APIVersions: []string{version},
							Resources:   []string{"horizontalpodautoscalers"},
						},
						Operations: []admissionregistrationv1.OperationType{"*"},
					},
				},
			},
		}
	}

	applyLabel := func(name, version, key, val string) PolicyHook {
		return PolicyHook{
			Policy: mutations(matchConstraints(policy(name), hpaRule(version)), admissionregistrationv1.Mutation{
				PatchType: admissionregistrationv1.PatchTypeApplyConfiguration,
				ApplyConfiguration: &admissionregistrationv1.ApplyConfiguration{
					Expression: `Object{metadata: Object.metadata{labels: {"` + key + `": "` + val + `"}}}`,
				},
			}),
			Bindings: []*admissionregistrationv1.MutatingAdmissionPolicyBinding{{
				ObjectMeta: metav1.ObjectMeta{Name: name + "-binding"},
				Spec: admissionregistrationv1.MutatingAdmissionPolicyBindingSpec{
					PolicyName: name,
				},
			}},
		}
	}

	testCases := []struct {
		name        string
		policyHooks []PolicyHook
		expect      map[string]string
	}{
		{
			name: "mutations across equivalent GVKs are both preserved",
			policyHooks: []PolicyHook{
				applyLabel("policy1", "v1", "policy1", "v1"),
				applyLabel("policy2", "v2", "policy2", "v2"),
			},
			expect: map[string]string{
				"policy1": "v1",
				"policy2": "v2",
			},
		},
		{
			name: "subsequent policy matchConditions see earlier mutation on different equivalent GVK",
			policyHooks: []PolicyHook{
				applyLabel("policy1", "v1", "env", "prod"),
				func() PolicyHook {
					h := applyLabel("policy2", "v2", "policy2", "matched")
					h.Policy.Spec.MatchConditions = []admissionregistrationv1.MatchCondition{{
						Name:       "need-env-prod",
						Expression: `object.?metadata.labels["env"].orValue("") == "prod"`,
					}}
					return h
				}(),
			},
			expect: map[string]string{
				"env":     "prod",
				"policy2": "matched",
			},
		},
		{
			name: "earlier mutation preserved when later policy on different GVK fails with failurePolicy Ignore",
			policyHooks: []PolicyHook{
				applyLabel("policy1", "v1", "policy1", "v1"),
				func() PolicyHook {
					p := mutations(matchConstraints(policy("policy2"), hpaRule("v2")), admissionregistrationv1.Mutation{
						PatchType: admissionregistrationv1.PatchTypeJSONPatch,
						JSONPatch: &admissionregistrationv1.JSONPatch{
							Expression: `[JSONPatch{op: "remove", path: "/metadata/labels/missing"}]`,
						},
					})
					p.Spec.FailurePolicy = ptr.To(admissionregistrationv1.Ignore)
					return PolicyHook{
						Policy: p,
						Bindings: []*admissionregistrationv1.MutatingAdmissionPolicyBinding{{
							ObjectMeta: metav1.ObjectMeta{Name: "policy2-binding"},
							Spec: admissionregistrationv1.MutatingAdmissionPolicyBindingSpec{
								PolicyName: "policy2",
							},
						}},
					}
				}(),
			},
			expect: map[string]string{
				"policy1": "v1",
			},
		},
		{
			name: "earlier mutation preserved when later policy on different GVK skips via matchConditions",
			policyHooks: []PolicyHook{
				applyLabel("policy1", "v1", "policy1", "v1"),
				func() PolicyHook {
					h := applyLabel("policy2", "v2", "policy2", "skipped")
					h.Policy.Spec.MatchConditions = []admissionregistrationv1.MatchCondition{{
						Name:       "never-matches",
						Expression: `object.metadata.name == "other"`,
					}}
					return h
				}(),
			},
			expect: map[string]string{
				"policy1": "v1",
			},
		},
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	tcManager := &deducedTypeConverterManager{converter: managedfields.NewDeducedTypeConverter()}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			client := fake.NewClientset()
			err := client.Tracker().Add(&corev1.Namespace{
				TypeMeta:   metav1.TypeMeta{APIVersion: "v1", Kind: "Namespace"},
				ObjectMeta: metav1.ObjectMeta{Name: "default"},
			})
			if err != nil {
				t.Fatal(err)
			}

			informerFactory := informers.NewSharedInformerFactory(client, 0)
			matcher := matching.NewMatcher(informerFactory.Core().V1().Namespaces().Lister(), client)
			informerFactory.Start(ctx.Done())
			informerFactory.WaitForCacheSync(ctx.Done())

			for i, h := range tc.policyHooks {
				tc.policyHooks[i].Evaluator = compilePolicy(h.Policy)
			}

			dispatcher := NewDispatcher(fakeAuthorizer{}, matcher, tcManager)
			if err := dispatcher.Start(ctx); err != nil {
				t.Fatalf("error starting dispatcher: %v", err)
			}

			obj := &autoscalingv1.HorizontalPodAutoscaler{
				TypeMeta: metav1.TypeMeta{
					APIVersion: autoscalingv1.SchemeGroupVersion.String(),
					Kind:       "HorizontalPodAutoscaler",
				},
				ObjectMeta: metav1.ObjectMeta{
					Name:      "hpa1",
					Namespace: "default",
				},
				Spec: autoscalingv1.HorizontalPodAutoscalerSpec{
					MaxReplicas: 5,
				},
			}

			attrs := admission.NewAttributesRecord(obj, nil, hpaV1GVK, "default", "hpa1", hpaV1GVR, "", admission.Create, &metav1.CreateOptions{}, false, nil)
			vAttrs := &admission.VersionedAttributes{
				Attributes:      attrs,
				VersionedKind:   hpaV1GVK,
				VersionedObject: admission.NewLazyObject(obj),
			}

			if err := dispatcher.Dispatch(ctx, vAttrs, objectInterfaces, tc.policyHooks); err != nil {
				t.Fatalf("error dispatching policy hooks: %v", err)
			}

			got := vAttrs.VersionedObject.Object().(*autoscalingv1.HorizontalPodAutoscaler)
			if diff := cmp.Diff(tc.expect, got.Labels); diff != "" {
				t.Errorf("unexpected labels diff (-want +got):\n%s", diff)
			}
		})
	}
}
