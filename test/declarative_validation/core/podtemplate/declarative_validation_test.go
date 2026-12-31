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

package podtemplate

import (
	"testing"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/util/validation/field"
	genericapirequest "k8s.io/apiserver/pkg/endpoints/request"
	podtest "k8s.io/kubernetes/pkg/api/pod/testing"
	apitesting "k8s.io/kubernetes/pkg/api/testing"
	api "k8s.io/kubernetes/pkg/apis/core"
	registry "k8s.io/kubernetes/pkg/registry/core/podtemplate"
	poddeclarativevalidation "k8s.io/kubernetes/test/declarative_validation/core/pod"
	"k8s.io/kubernetes/test/declarative_validation/meta"
)

func mkPodTemplate(podTweaks ...podtest.Tweak) *api.PodTemplate {
	return &api.PodTemplate{
		ObjectMeta: metav1.ObjectMeta{Name: "foo", Namespace: metav1.NamespaceDefault},
		Template: api.PodTemplateSpec{
			ObjectMeta: metav1.ObjectMeta{Labels: map[string]string{"a": "b"}},
			Spec:       podtest.MakePodSpec(podTweaks...),
		},
	}
}

func TestDeclarativeValidate(t *testing.T) {
	for _, apiVersion := range apiVersions {
		ctx := genericapirequest.WithRequestInfo(genericapirequest.NewDefaultContext(), &genericapirequest.RequestInfo{
			APIPrefix:         "api",
			APIGroup:          "",
			APIVersion:        apiVersion,
			IsResourceRequest: true,
			Verb:              "create",
		})
		type testCase struct {
			input        *api.PodTemplate
			expectedErrs field.ErrorList
		}
		testCases := map[string]testCase{
			"valid": {
				input: mkPodTemplate(),
			},
			"valid toleration key": {
				input: mkPodTemplate(podtest.SetTolerations(api.Toleration{Key: "example.com/valid-key", Operator: api.TolerationOpExists})),
			},
			"valid toleration key without prefix": {
				input: mkPodTemplate(podtest.SetTolerations(api.Toleration{Key: "simple-key", Operator: api.TolerationOpExists})),
			},
			"invalid toleration key format": {
				input: mkPodTemplate(podtest.SetTolerations(api.Toleration{Key: "invalid key", Operator: api.TolerationOpExists})),
				expectedErrs: field.ErrorList{
					field.Invalid(field.NewPath("template", "spec", "tolerations").Index(0).Child("key"), nil, "").WithOrigin("format=k8s-label-key").MarkBeta(),
				},
			},
			"activeDeadlineSeconds minimum boundary violation": {
				input: func() *api.PodTemplate {
					pt := mkPodTemplate()
					deadline := int64(0)
					pt.Template.Spec.ActiveDeadlineSeconds = &deadline
					return pt
				}(),
				expectedErrs: field.ErrorList{
					field.Invalid(field.NewPath("template", "spec", "activeDeadlineSeconds"), int64(0), "").WithOrigin("minimum").MarkAlpha(),
				},
			},
			"activeDeadlineSeconds maximum boundary violation": {
				input: func() *api.PodTemplate {
					pt := mkPodTemplate()
					deadline := int64(2147483648)
					pt.Template.Spec.ActiveDeadlineSeconds = &deadline
					return pt
				}(),
				expectedErrs: field.ErrorList{
					field.Invalid(field.NewPath("template", "spec", "activeDeadlineSeconds"), int64(2147483648), "").WithOrigin("maximum").MarkAlpha(),
				},
			},
		}

		for _, tc := range poddeclarativevalidation.InvalidPodSpecTestcases(field.NewPath("template", "spec")) {
			testCases["podspec:"+tc.ID] = testCase{
				input:        mkPodTemplate(tc.Tweaks...),
				expectedErrs: tc.ExpectedErrs,
			}
		}

		for k, tc := range testCases {
			t.Run(k, func(t *testing.T) {
				apitesting.VerifyValidationEquivalence(t, ctx, tc.input, registry.Strategy, tc.expectedErrs)
			})
		}
		obj := *mkPodTemplate()
		meta.RunObjectMetaTestCases(t, ctx, &obj, registry.Strategy, meta.WithStringentFinalizerValidation())
		poddeclarativevalidation.RunDeclarativeValidateEvictionRespondersTestCases(t, ctx, registry.Strategy, field.NewPath("template", "spec"), mkPodTemplate(), func(baseObj *api.PodTemplate, responders []api.EvictionResponder, schedulingGroup *api.PodSchedulingGroup) {
			baseObj.Template.Spec.EvictionResponders = responders
			baseObj.Template.Spec.SchedulingGroup = schedulingGroup
		})
	}
}

func TestDeclarativeValidateUpdate(t *testing.T) {
	for _, apiVersion := range apiVersions {
		ctx := genericapirequest.WithRequestInfo(genericapirequest.NewDefaultContext(), &genericapirequest.RequestInfo{
			APIPrefix:         "api",
			APIGroup:          "",
			APIVersion:        apiVersion,
			Name:              "valid-obj",
			IsResourceRequest: true,
			Verb:              "update",
		})
		updateObj := *mkPodTemplate()
		meta.RunObjectMetaUpdateTestCases(t, ctx, &updateObj, registry.Strategy, meta.WithStringentFinalizerValidation())

		policyPath := field.NewPath("template", "spec", "securityContext", "fsGroupChangePolicy")
		testCases := map[string]struct {
			oldPolicy    *api.PodFSGroupChangePolicy
			newPolicy    *api.PodFSGroupChangePolicy
			expectedErrs field.ErrorList
		}{
			"fsGroupChangePolicy unchanged valid": {
				oldPolicy: new(api.FSGroupChangeAlways),
				newPolicy: new(api.FSGroupChangeAlways),
			},
			"fsGroupChangePolicy nil to valid": {
				oldPolicy: nil,
				newPolicy: new(api.FSGroupChangeOnRootMismatch),
			},
			"fsGroupChangePolicy valid to valid": {
				oldPolicy: new(api.FSGroupChangeAlways),
				newPolicy: new(api.FSGroupChangeOnRootMismatch),
			},
			"fsGroupChangePolicy valid to nil": {
				oldPolicy: new(api.FSGroupChangeAlways),
				newPolicy: nil,
			},
			"fsGroupChangePolicy nil to invalid": {
				oldPolicy: nil,
				newPolicy: new(api.PodFSGroupChangePolicy("Invalid")),
				expectedErrs: field.ErrorList{
					field.NotSupported(policyPath, api.PodFSGroupChangePolicy("Invalid"), []api.PodFSGroupChangePolicy{}).MarkAlpha(),
				},
			},
			"fsGroupChangePolicy valid to empty": {
				oldPolicy: new(api.FSGroupChangeAlways),
				newPolicy: new(api.PodFSGroupChangePolicy("")),
				expectedErrs: field.ErrorList{
					field.NotSupported(policyPath, api.PodFSGroupChangePolicy(""), []api.PodFSGroupChangePolicy{}).MarkAlpha(),
				},
			},
		}
		for k, tc := range testCases {
			t.Run(k, func(t *testing.T) {
				oldObj := mkPodTemplate(podtest.SetSecurityContext(&api.PodSecurityContext{
					FSGroupChangePolicy: tc.oldPolicy,
				}))
				oldObj.ResourceVersion = "1"
				newObj := oldObj.DeepCopy()
				newObj.Template.Spec.SecurityContext = &api.PodSecurityContext{
					FSGroupChangePolicy: tc.newPolicy,
				}
				apitesting.VerifyUpdateValidationEquivalence(t, ctx, newObj, oldObj, registry.Strategy, tc.expectedErrs)
			})
		}
	}
}
