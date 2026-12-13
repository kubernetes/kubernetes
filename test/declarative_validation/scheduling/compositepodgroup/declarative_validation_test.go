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

package compositepodgroup

import (
	"fmt"
	"strings"
	"testing"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/util/validation/field"
	genericapirequest "k8s.io/apiserver/pkg/endpoints/request"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	apitesting "k8s.io/kubernetes/pkg/api/testing"
	"k8s.io/kubernetes/pkg/apis/scheduling"
	"k8s.io/kubernetes/pkg/features"
	registry "k8s.io/kubernetes/pkg/registry/scheduling/compositepodgroup"
	"k8s.io/kubernetes/test/declarative_validation/meta"

	// Ensure all API groups are registered with the scheme
	_ "k8s.io/kubernetes/pkg/apis/scheduling/install"
)

func TestDeclarativeValidate(t *testing.T) {
	for _, apiVersion := range apiVersions {
		t.Run(apiVersion, func(t *testing.T) {
			testDeclarativeValidate(t, apiVersion)
		})
	}
}

func testDeclarativeValidate(t *testing.T, apiVersion string) {
	ctx := genericapirequest.WithRequestInfo(genericapirequest.NewDefaultContext(), &genericapirequest.RequestInfo{
		APIGroup:          "scheduling.k8s.io",
		APIVersion:        apiVersion,
		Resource:          "compositepodgroups",
		IsResourceRequest: true,
		Verb:              "create",
	})
	strategy := registry.NewStrategy()

	claimsPath := field.NewPath("spec", "resourceClaims")
	testCases := map[string]struct {
		input        scheduling.CompositePodGroup
		expectedErrs field.ErrorList
	}{
		"invalid composite claim sources and names": {
			input: mkValidCompositePodGroup(setCompositeClaims(
				scheduling.PodGroupResourceClaim{Name: "both", ResourceClaimName: new("claim"), ResourceClaimTemplateName: new("template")},
				scheduling.PodGroupResourceClaim{Name: "bad/name", ResourceClaimName: new("bad/ref")},
				scheduling.PodGroupResourceClaim{ResourceClaimTemplateName: new("bad/template")},
			)),
			expectedErrs: field.ErrorList{
				field.Invalid(claimsPath.Index(0), nil, "").WithOrigin("union"),
				field.Invalid(claimsPath.Index(1).Child("name"), nil, "").WithOrigin("format=k8s-short-name"),
				field.Invalid(claimsPath.Index(1).Child("resourceClaimName"), nil, "").WithOrigin("format=k8s-long-name"),
				field.Required(claimsPath.Index(2).Child("name"), ""),
				field.Invalid(claimsPath.Index(2).Child("resourceClaimTemplateName"), nil, "").WithOrigin("format=k8s-long-name"),
			},
		},
		"duplicate composite claim name": {
			input: mkValidCompositePodGroup(setCompositeClaims(
				scheduling.PodGroupResourceClaim{Name: "fabric", ResourceClaimName: new("claim")},
				scheduling.PodGroupResourceClaim{Name: "fabric", ResourceClaimTemplateName: new("template")},
			)),
			expectedErrs: field.ErrorList{field.Duplicate(claimsPath.Index(1), nil)},
		},
		"too many composite claims": {
			input:        mkValidCompositePodGroup(setCompositeClaims(manyCompositeClaims()...)),
			expectedErrs: field.ErrorList{field.TooMany(claimsPath, scheduling.MaxPodGroupResourceClaims+1, scheduling.MaxPodGroupResourceClaims).WithOrigin("maxItems")},
		},
		"valid": {
			input: mkValidCompositePodGroup(),
		},
		"parentCompositePodGroupName invalid": {
			input:        mkValidCompositePodGroup(setParentCompositePodGroupName("invalid/name")),
			expectedErrs: field.ErrorList{field.Invalid(field.NewPath("spec", "parentCompositePodGroupName"), nil, "").WithOrigin("format=k8s-long-name")},
		},
		"valid priority above user-defined maximum": {
			input: mkValidCompositePodGroup(setPriority(scheduling.HighestUserDefinablePriority + 1)),
		},
		"valid system-cluster-critical priority": {
			input: mkValidCompositePodGroup(setPriority(scheduling.SystemCriticalPriority)),
		},
		"valid system-node-critical priority": {
			input: mkValidCompositePodGroup(setPriority(scheduling.SystemCriticalPriority + 1000)),
		},
		"priorityClassName invalid": {
			input:        mkValidCompositePodGroup(setPriorityClassName("invalid/name")),
			expectedErrs: field.ErrorList{field.Invalid(field.NewPath("spec", "priorityClassName"), nil, "").WithOrigin("format=k8s-long-name")},
		},
		"schedulingPolicy invalid union": {
			input:        mkValidCompositePodGroup(clearSchedulingPolicy()),
			expectedErrs: field.ErrorList{field.Invalid(field.NewPath("spec", "schedulingPolicy"), nil, "").WithOrigin("union")},
		},
		"policy with both basic and gang": {
			input:        mkValidCompositePodGroup(setBothPolicies()),
			expectedErrs: field.ErrorList{field.Invalid(field.NewPath("spec", "schedulingPolicy"), nil, "").WithOrigin("union")},
		},
		"schedulingPolicy gang minGroupCount zero": {
			input:        mkValidCompositePodGroup(setGangPolicy(0)),
			expectedErrs: field.ErrorList{field.Required(field.NewPath("spec", "schedulingPolicy", "gang", "minGroupCount"), "")},
		},
		"schedulingPolicy gang minGroupCount negative": {
			input:        mkValidCompositePodGroup(setGangPolicy(-1)),
			expectedErrs: field.ErrorList{field.Invalid(field.NewPath("spec", "schedulingPolicy", "gang", "minGroupCount"), nil, "").WithOrigin("minimum")},
		},
		"no workloadRef": {
			input:        mkValidCompositePodGroup(clearWorkloadRef()),
			expectedErrs: field.ErrorList{field.Required(field.NewPath("spec", "workloadRef"), "")},
		},
		"workloadRef empty templateName": {
			input:        mkValidCompositePodGroup(setWorkloadRef("", "workload")),
			expectedErrs: field.ErrorList{field.Required(field.NewPath("spec", "workloadRef", "templateName"), "")},
		},
		"workloadRef empty workloadName": {
			input:        mkValidCompositePodGroup(setWorkloadRef("template", "")),
			expectedErrs: field.ErrorList{field.Required(field.NewPath("spec", "workloadRef", "workloadName"), "")},
		},
		"workloadRef invalid templateName": {
			input:        mkValidCompositePodGroup(setWorkloadRef("invalid/template", "workload")),
			expectedErrs: field.ErrorList{field.Invalid(field.NewPath("spec", "workloadRef", "templateName"), nil, "").WithOrigin("format=k8s-short-name")},
		},
		"workloadRef invalid workloadName": {
			input:        mkValidCompositePodGroup(setWorkloadRef("template", "invalid/workload")),
			expectedErrs: field.ErrorList{field.Invalid(field.NewPath("spec", "workloadRef", "workloadName"), nil, "").WithOrigin("format=k8s-long-name")},
		},
		"valid with schedulingConstraints": {
			input: mkValidCompositePodGroup(addTopologyConstraint("foo")),
		},
		"schedulingConstraints with multiple topology constraints": {
			input:        mkValidCompositePodGroup(addTopologyConstraint("foo"), addTopologyConstraint("bar")),
			expectedErrs: field.ErrorList{field.TooMany(field.NewPath("spec", "schedulingConstraints", "topology"), 2, 1).WithOrigin("maxItems")},
		},
		"valid with empty schedulingConstraints": {
			input: mkValidCompositePodGroup(setSchedulingConstraints()),
		},
		"topologyConstraint with empty topology key": {
			input:        mkValidCompositePodGroup(addTopologyConstraint("")),
			expectedErrs: field.ErrorList{field.Required(field.NewPath("spec", "schedulingConstraints", "topology").Index(0).Child("key"), "")},
		},
		"valid with topology key with DNS prefix": {
			input: mkValidCompositePodGroup(addTopologyConstraint("example.com/Foo")),
		},
		"valid with topology key with prefix with max length": {
			input: mkValidCompositePodGroup(addTopologyConstraint(strings.Repeat("a", 253) + "/" + strings.Repeat("b", 63))),
		},
		"with topology key with prefix exceending max prefix length": {
			input:        mkValidCompositePodGroup(addTopologyConstraint(strings.Repeat("a", 254) + "/foo")),
			expectedErrs: field.ErrorList{field.Invalid(field.NewPath("spec", "schedulingConstraints", "topology").Index(0).Child("key"), nil, "").WithOrigin("format=k8s-label-key")},
		},
		"with topology key with prefix exceending max name length": {
			input:        mkValidCompositePodGroup(addTopologyConstraint("foo/" + strings.Repeat("b", 64))),
			expectedErrs: field.ErrorList{field.Invalid(field.NewPath("spec", "schedulingConstraints", "topology").Index(0).Child("key"), nil, "").WithOrigin("format=k8s-label-key")},
		},
		"with topology key without prefix exceeding max length": {
			input:        mkValidCompositePodGroup(addTopologyConstraint(strings.Repeat("b", 64))),
			expectedErrs: field.ErrorList{field.Invalid(field.NewPath("spec", "schedulingConstraints", "topology").Index(0).Child("key"), nil, "").WithOrigin("format=k8s-label-key")},
		},
		"with topology key with invalid characters": {
			input:        mkValidCompositePodGroup(addTopologyConstraint("Example.com/Foo")),
			expectedErrs: field.ErrorList{field.Invalid(field.NewPath("spec", "schedulingConstraints", "topology").Index(0).Child("key"), nil, "").WithOrigin("format=k8s-label-key")},
		},
		"composite pod group disruption mode all": {
			input: mkValidCompositePodGroup(setGangPolicy(1), setDisruptionModeAll()),
		},
		"basic policy with disruption mode all": {
			input: mkValidCompositePodGroup(setDisruptionModeAll()),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "disruptionMode"), nil, `cannot have "all" disruption mode when scheduling policy is other than "gang"`).MarkFromImperative(),
			},
		},
		"neither basic nor gang policy with disruption mode all": {
			input: mkValidCompositePodGroup(clearSchedulingPolicy(), setDisruptionModeAll()),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "schedulingPolicy"), nil, "").WithOrigin("union"),
				field.Invalid(field.NewPath("spec", "disruptionMode"), nil, `cannot have "all" disruption mode when scheduling policy is other than "gang"`).MarkFromImperative(),
			},
		},
		"both basic and gang policy with disruption mode all": {
			input: mkValidCompositePodGroup(setBothPolicies(), setDisruptionModeAll()),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "schedulingPolicy"), nil, "").WithOrigin("union"),
			},
		},
		"disruption mode with neither single nor all": {
			input:        mkValidCompositePodGroup(setDisruptionModeNeither()),
			expectedErrs: field.ErrorList{field.Invalid(field.NewPath("spec", "disruptionMode"), nil, "").WithOrigin("union")},
		},
		"disruption mode with both single and all": {
			input: mkValidCompositePodGroup(setGangPolicy(1), setDisruptionModeBoth()),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "disruptionMode"), nil, "").WithOrigin("union"),
			},
		},
		"composite pod group without disruption mode": {
			input:        mkValidCompositePodGroup(clearDisruptionMode()),
			expectedErrs: field.ErrorList{field.Required(field.NewPath("spec", "disruptionMode"), "")},
		},
		"valid preemption policy (Never)": {
			input: mkValidCompositePodGroup(setPreemptionPolicy(scheduling.PreemptNever)),
		},
		"invalid preemption policy": {
			input: mkValidCompositePodGroup(setPreemptionPolicy(scheduling.PreemptionPolicy("Invalid"))),
			expectedErrs: field.ErrorList{
				field.NotSupported(field.NewPath("spec", "preemptionPolicy"), scheduling.PreemptionPolicy("Invalid"), []string{"Never", "PreemptLowerPriority"}),
			},
		},
		"composite pod group without preemption policy": {
			input: mkValidCompositePodGroup(clearPreemptionPolicy()),
		},
	}

	for k, tc := range testCases {
		t.Run(k, func(t *testing.T) {
			featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
				features.GenericWorkload:                 true,
				features.CompositePodGroup:               true,
				features.TopologyAwareWorkloadScheduling: true,
			})
			apitesting.VerifyValidationEquivalence(t, ctx, &tc.input, strategy, tc.expectedErrs)
		})
	}

	obj := mkValidCompositePodGroup()
	meta.RunObjectMetaTestCases(t, ctx, &obj, strategy, meta.WithStringentFinalizerValidation())
}

func TestDeclarativeValidateUpdate(t *testing.T) {
	for _, apiVersion := range apiVersions {
		t.Run(apiVersion, func(t *testing.T) {
			testDeclarativeValidateUpdate(t, apiVersion)
		})
	}
}

func testDeclarativeValidateUpdate(t *testing.T, apiVersion string) {
	ctx := genericapirequest.WithRequestInfo(genericapirequest.NewDefaultContext(), &genericapirequest.RequestInfo{
		APIPrefix:         "apis",
		APIGroup:          "scheduling.k8s.io",
		APIVersion:        apiVersion,
		Resource:          "compositepodgroups",
		Name:              "valid-compositepodgroup",
		IsResourceRequest: true,
		Verb:              "update",
	})

	testCases := map[string]struct {
		oldObj       scheduling.CompositePodGroup
		updateObj    scheduling.CompositePodGroup
		expectedErrs field.ErrorList
	}{
		"composite claims are immutable": {
			oldObj: mkValidCompositePodGroup(setResourceVersion("1")),
			updateObj: mkValidCompositePodGroup(setResourceVersion("1"), setCompositeClaims(
				scheduling.PodGroupResourceClaim{Name: "fabric", ResourceClaimName: new("claim")},
			)),
			expectedErrs: field.ErrorList{field.Invalid(field.NewPath("spec", "resourceClaims"), nil, "").WithOrigin("immutable")},
		},
		"valid update": {
			oldObj:    mkValidCompositePodGroup(setResourceVersion("1")),
			updateObj: mkValidCompositePodGroup(setResourceVersion("1"), setLabel("foo", "bar")),
		},
		"valid update with existing basic policy and disruption mode all": {
			oldObj:    mkValidCompositePodGroup(setResourceVersion("1"), setBasicPolicy(), setDisruptionModeAll()),
			updateObj: mkValidCompositePodGroup(setResourceVersion("1"), setBasicPolicy(), setDisruptionModeAll(), setLabel("foo", "bar")),
		},
		"invalid parentCompositePodGroupName update": {
			oldObj:    mkValidCompositePodGroup(setResourceVersion("1"), setParentCompositePodGroupName("parent1")),
			updateObj: mkValidCompositePodGroup(setResourceVersion("1"), setParentCompositePodGroupName("parent2")),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "parentCompositePodGroupName"), nil, "").WithOrigin("immutable"),
			},
		},
		"invalid priority update": {
			oldObj:    mkValidCompositePodGroup(setResourceVersion("1"), setPriority(100)),
			updateObj: mkValidCompositePodGroup(setResourceVersion("1"), setPriority(200)),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "priority"), nil, "").WithOrigin("immutable"),
			},
		},
		"invalid priorityClassName update": {
			oldObj:    mkValidCompositePodGroup(setResourceVersion("1"), setPriorityClassName("low-priority")),
			updateObj: mkValidCompositePodGroup(setResourceVersion("1"), setPriorityClassName("high-priority")),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "priorityClassName"), nil, "").WithOrigin("immutable"),
			},
		},
		"valid update of gang minGroupCount": {
			oldObj:    mkValidCompositePodGroup(setResourceVersion("1"), setGangPolicy(5)),
			updateObj: mkValidCompositePodGroup(setResourceVersion("1"), setGangPolicy(3)),
		},
		"invalid update of gang minGroupCount to 0": {
			oldObj:    mkValidCompositePodGroup(setResourceVersion("1"), setGangPolicy(5)),
			updateObj: mkValidCompositePodGroup(setResourceVersion("1"), setGangPolicy(0)),
			expectedErrs: field.ErrorList{
				field.Required(field.NewPath("spec", "schedulingPolicy", "gang", "minGroupCount"), ""),
			},
		},
		"invalid update of gang minGroupCount": {
			oldObj:    mkValidCompositePodGroup(setResourceVersion("1"), setGangPolicy(5)),
			updateObj: mkValidCompositePodGroup(setResourceVersion("1"), setGangPolicy(-1)),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "schedulingPolicy", "gang", "minGroupCount"), nil, "").WithOrigin("minimum"),
			},
		},
		"invalid update from gang to basic policy": {
			oldObj:    mkValidCompositePodGroup(setResourceVersion("1"), setGangPolicy(5)),
			updateObj: mkValidCompositePodGroup(setResourceVersion("1"), setBasicPolicy()),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "schedulingPolicy", "basic"), nil, "").WithOrigin("immutable"),
				field.Invalid(field.NewPath("spec", "schedulingPolicy", "gang"), nil, "").WithOrigin("update"),
			},
		},
		"invalid update from basic to gang policy": {
			oldObj:    mkValidCompositePodGroup(setResourceVersion("1"), setBasicPolicy()),
			updateObj: mkValidCompositePodGroup(setResourceVersion("1"), setGangPolicy(5)),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "schedulingPolicy", "basic"), nil, "").WithOrigin("immutable"),
				field.Invalid(field.NewPath("spec", "schedulingPolicy", "gang"), nil, "").WithOrigin("update"),
			},
		},
		"invalid update with neither basic nor gang": {
			oldObj:    mkValidCompositePodGroup(setResourceVersion("1"), setGangPolicy(5)),
			updateObj: mkValidCompositePodGroup(setResourceVersion("1"), clearSchedulingPolicy()),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "schedulingPolicy"), nil, "").WithOrigin("union"),
				field.Invalid(field.NewPath("spec", "schedulingPolicy", "gang"), nil, "").WithOrigin("update"),
			},
		},
		"invalid update with both basic and gang": {
			oldObj:    mkValidCompositePodGroup(setResourceVersion("1"), setGangPolicy(5)),
			updateObj: mkValidCompositePodGroup(setResourceVersion("1"), setBothPolicies()),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "schedulingPolicy"), nil, "").WithOrigin("union"),
				field.Invalid(field.NewPath("spec", "schedulingPolicy", "basic"), nil, "").WithOrigin("immutable"),
			},
		},
		"invalid update from basic policy with neither basic nor gang": {
			oldObj:    mkValidCompositePodGroup(setResourceVersion("1"), setBasicPolicy()),
			updateObj: mkValidCompositePodGroup(setResourceVersion("1"), clearSchedulingPolicy()),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "schedulingPolicy"), nil, "").WithOrigin("union"),
				field.Invalid(field.NewPath("spec", "schedulingPolicy", "basic"), nil, "").WithOrigin("immutable"),
			},
		},
		"invalid update from basic policy with both basic and gang": {
			oldObj:    mkValidCompositePodGroup(setResourceVersion("1"), setBasicPolicy()),
			updateObj: mkValidCompositePodGroup(setResourceVersion("1"), setBothPolicies()),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "schedulingPolicy"), nil, "").WithOrigin("union"),
				field.Invalid(field.NewPath("spec", "schedulingPolicy", "gang"), nil, "").WithOrigin("update"),
			},
		},
		"invalid workloadRef update": {
			oldObj:    mkValidCompositePodGroup(setResourceVersion("1")),
			updateObj: mkValidCompositePodGroup(setResourceVersion("1"), clearWorkloadRef()),
			expectedErrs: field.ErrorList{
				field.Required(field.NewPath("spec", "workloadRef"), ""),
				field.Invalid(field.NewPath("spec", "workloadRef"), nil, "").WithOrigin("immutable"),
			},
		},
		"invalid workloadRef.templateName update": {
			oldObj:    mkValidCompositePodGroup(setResourceVersion("1")),
			updateObj: mkValidCompositePodGroup(setResourceVersion("1"), setWorkloadRef("other-template", "workload")),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "workloadRef"), nil, "").WithOrigin("immutable"),
			},
		},
		"invalid workloadRef.workloadName update": {
			oldObj:    mkValidCompositePodGroup(setResourceVersion("1")),
			updateObj: mkValidCompositePodGroup(setResourceVersion("1"), setWorkloadRef("template", "other-workload")),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "workloadRef"), nil, "").WithOrigin("immutable"),
			},
		},
		"valid update with unchanged scheduling constraints": {
			oldObj:    mkValidCompositePodGroup(setResourceVersion("1"), addTopologyConstraint("foo")),
			updateObj: mkValidCompositePodGroup(setResourceVersion("1"), addTopologyConstraint("foo"), setLabel("foo", "bar")),
		},
		"invalid update to scheduling constraints": {
			oldObj:       mkValidCompositePodGroup(setResourceVersion("1"), addTopologyConstraint("foo")),
			updateObj:    mkValidCompositePodGroup(setResourceVersion("1"), setSchedulingConstraints()),
			expectedErrs: field.ErrorList{field.Invalid(field.NewPath("spec", "schedulingConstraints"), nil, "field is immutable").WithOrigin("immutable")},
		},
		"invalid update to topology constraints": {
			oldObj:       mkValidCompositePodGroup(setResourceVersion("1"), addTopologyConstraint("foo")),
			updateObj:    mkValidCompositePodGroup(setResourceVersion("1"), addTopologyConstraint("foo"), addTopologyConstraint("bar")),
			expectedErrs: field.ErrorList{field.Invalid(field.NewPath("spec", "schedulingConstraints"), nil, "field is immutable").WithOrigin("immutable")},
		},
		"invalid update to topology key": {
			oldObj:       mkValidCompositePodGroup(setResourceVersion("1"), addTopologyConstraint("foo")),
			updateObj:    mkValidCompositePodGroup(setResourceVersion("1"), addTopologyConstraint("bar")),
			expectedErrs: field.ErrorList{field.Invalid(field.NewPath("spec", "schedulingConstraints"), nil, "field is immutable").WithOrigin("immutable")},
		},
		"invalid update of disruption mode": {
			oldObj:       mkValidCompositePodGroup(setResourceVersion("1")),
			updateObj:    mkValidCompositePodGroup(setResourceVersion("1"), setDisruptionModeAll()),
			expectedErrs: field.ErrorList{field.Invalid(field.NewPath("spec", "disruptionMode"), &scheduling.CompositeDisruptionMode{All: &scheduling.AllCompositeDisruptionMode{}}, "field is immutable").WithOrigin("immutable")},
		},
		"valid update with unchanged PreemptionPolicy": {
			oldObj:    mkValidCompositePodGroup(setResourceVersion("1"), setPreemptionPolicy(scheduling.PreemptLowerPriority)),
			updateObj: mkValidCompositePodGroup(setResourceVersion("1"), setPreemptionPolicy(scheduling.PreemptLowerPriority), setLabel("foo", "bar")),
		},
		"invalid update of PreemptionPolicy": {
			oldObj:    mkValidCompositePodGroup(setResourceVersion("1"), setPreemptionPolicy(scheduling.PreemptLowerPriority)),
			updateObj: mkValidCompositePodGroup(setResourceVersion("1"), setPreemptionPolicy(scheduling.PreemptNever)),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("spec", "preemptionPolicy"), nil, "").WithOrigin("immutable"),
			},
		},
	}

	for k, tc := range testCases {
		t.Run(k, func(t *testing.T) {
			featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
				features.GenericWorkload:                 true,
				features.CompositePodGroup:               true,
				features.TopologyAwareWorkloadScheduling: true,
			})
			strategy := registry.NewStrategy()
			apitesting.VerifyUpdateValidationEquivalence(t, ctx, &tc.updateObj, &tc.oldObj, strategy, tc.expectedErrs)
		})
	}

	updateObj := mkValidCompositePodGroup(setResourceVersion("1"))
	meta.RunObjectMetaUpdateTestCases(t, ctx, &updateObj, registry.NewStrategy(), meta.WithStringentFinalizerValidation())

}

func TestDeclarativeValidateStatusUpdate(t *testing.T) {
	for _, apiVersion := range apiVersions {
		t.Run(apiVersion, func(t *testing.T) {
			testDeclarativeValidateStatusUpdate(t, apiVersion)
		})
	}
}

func testDeclarativeValidateStatusUpdate(t *testing.T, apiVersion string) {
	ctx := genericapirequest.WithRequestInfo(genericapirequest.NewDefaultContext(), &genericapirequest.RequestInfo{
		APIPrefix:   "apis",
		APIGroup:    "scheduling.k8s.io",
		APIVersion:  apiVersion,
		Resource:    "compositepodgroups",
		Subresource: "status",
		Verb:        "update",
	})
	statusPath := field.NewPath("status", "resourceClaimStatuses")
	claim := scheduling.PodGroupResourceClaim{Name: "fabric", ResourceClaimTemplateName: new("template")}
	testCases := map[string]struct {
		oldObj       scheduling.CompositePodGroup
		updateObj    scheduling.CompositePodGroup
		expectedErrs field.ErrorList
	}{
		"invalid generated claim and duplicate status": {
			oldObj: mkValidCompositePodGroup(setResourceVersion("1"), setCompositeClaims(claim)),
			updateObj: mkValidCompositePodGroup(setResourceVersion("1"), setCompositeClaims(claim), func(group *scheduling.CompositePodGroup) {
				group.Status.ResourceClaimStatuses = []scheduling.PodGroupResourceClaimStatus{
					{Name: "fabric", ResourceClaimName: new("bad/ref")},
					{Name: "fabric", ResourceClaimName: new("another")},
				}
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(statusPath.Index(0).Child("resourceClaimName"), nil, "").WithOrigin("format=k8s-long-name"),
				field.Duplicate(statusPath.Index(1), nil),
			},
		},
		"too many composite claim statuses": {
			oldObj: mkValidCompositePodGroup(setResourceVersion("1"), setCompositeClaims(manyCompositeClaims()...)),
			updateObj: mkValidCompositePodGroup(setResourceVersion("1"), setCompositeClaims(manyCompositeClaims()...), func(group *scheduling.CompositePodGroup) {
				for _, declared := range group.Spec.ResourceClaims {
					group.Status.ResourceClaimStatuses = append(group.Status.ResourceClaimStatuses, scheduling.PodGroupResourceClaimStatus{Name: declared.Name})
				}
			}),
			expectedErrs: field.ErrorList{field.TooMany(statusPath, scheduling.MaxPodGroupResourceClaims+1, scheduling.MaxPodGroupResourceClaims).WithOrigin("maxItems")},
		},
		"invalid status condition observedGeneration minimum": {
			oldObj: mkValidCompositePodGroup(setResourceVersion("1")),
			updateObj: mkValidCompositePodGroup(setResourceVersion("1"), func(obj *scheduling.CompositePodGroup) {
				obj.Status.Conditions = []metav1.Condition{{
					Type:               "Scheduled",
					Status:             metav1.ConditionTrue,
					LastTransitionTime: metav1.Now(),
					Reason:             "Scheduled",
					ObservedGeneration: -1,
				}}
			}),
			expectedErrs: field.ErrorList{
				field.Invalid(field.NewPath("status", "conditions").Index(0).Child("observedGeneration"), nil, "").WithOrigin("minimum").MarkBeta(),
			},
		},
		"valid noop update": {
			oldObj:    mkValidCompositePodGroup(setResourceVersion("1")),
			updateObj: mkValidCompositePodGroup(setResourceVersion("1")),
		},
		"valid status update": {
			oldObj:    mkValidCompositePodGroup(setResourceVersion("1")),
			updateObj: mkValidCompositePodGroup(setResourceVersion("1"), addCondition("CompositePodGroupInitiallyScheduled")),
		},
	}
	for k, tc := range testCases {
		t.Run(k, func(t *testing.T) {
			strategy := registry.NewStatusStrategy(registry.NewStrategy())
			apitesting.VerifyUpdateValidationEquivalence(t, ctx, &tc.updateObj, &tc.oldObj, strategy, tc.expectedErrs, apitesting.WithSubResources("status"))
		})
	}

	meta.RunConditionTestCases(t, ctx, field.NewPath("status", "conditions"), &scheduling.CompositePodGroup{}, registry.NewStatusStrategy(registry.NewStrategy()), func(obj *scheduling.CompositePodGroup, c []metav1.Condition) {
		*obj = mkValidCompositePodGroup(setResourceVersion("1"), func(cpg *scheduling.CompositePodGroup) { cpg.Status.Conditions = c })
	})
}

func mkValidCompositePodGroup(tweaks ...func(cpg *scheduling.CompositePodGroup)) scheduling.CompositePodGroup {
	obj := scheduling.CompositePodGroup{
		ObjectMeta: metav1.ObjectMeta{Name: "cpg", Namespace: "ns"},
		Spec: scheduling.CompositePodGroupSpec{
			WorkloadRef: &scheduling.WorkloadReference{
				WorkloadName: "workload",
				TemplateName: "template",
			},
			SchedulingPolicy: scheduling.CompositePodGroupSchedulingPolicy{
				Basic: &scheduling.CompositeBasicSchedulingPolicy{},
			},
			DisruptionMode: &scheduling.CompositeDisruptionMode{
				Single: &scheduling.SingleCompositeDisruptionMode{},
			},
		},
	}
	for _, tweak := range tweaks {
		tweak(&obj)
	}
	return obj
}

func setResourceVersion(v string) func(obj *scheduling.CompositePodGroup) {
	return func(obj *scheduling.CompositePodGroup) {
		obj.ResourceVersion = v
	}
}

func setParentCompositePodGroupName(name string) func(obj *scheduling.CompositePodGroup) {
	return func(obj *scheduling.CompositePodGroup) {
		obj.Spec.ParentCompositePodGroupName = &name
	}
}

func setDisruptionModeAll() func(obj *scheduling.CompositePodGroup) {
	return func(obj *scheduling.CompositePodGroup) {
		obj.Spec.DisruptionMode = &scheduling.CompositeDisruptionMode{
			All: &scheduling.AllCompositeDisruptionMode{},
		}
	}
}

func setDisruptionModeNeither() func(obj *scheduling.CompositePodGroup) {
	return func(obj *scheduling.CompositePodGroup) {
		obj.Spec.DisruptionMode = &scheduling.CompositeDisruptionMode{}
	}
}

func setDisruptionModeBoth() func(obj *scheduling.CompositePodGroup) {
	return func(obj *scheduling.CompositePodGroup) {
		obj.Spec.DisruptionMode = &scheduling.CompositeDisruptionMode{
			Single: &scheduling.SingleCompositeDisruptionMode{},
			All:    &scheduling.AllCompositeDisruptionMode{},
		}
	}
}

func clearDisruptionMode() func(obj *scheduling.CompositePodGroup) {
	return func(obj *scheduling.CompositePodGroup) {
		obj.Spec.DisruptionMode = nil
	}
}

func setPreemptionPolicy(policy scheduling.PreemptionPolicy) func(obj *scheduling.CompositePodGroup) {
	return func(obj *scheduling.CompositePodGroup) {
		obj.Spec.PreemptionPolicy = &policy
	}
}

func clearPreemptionPolicy() func(obj *scheduling.CompositePodGroup) {
	return func(obj *scheduling.CompositePodGroup) {
		obj.Spec.PreemptionPolicy = nil
	}
}

func setPriority(priority int32) func(obj *scheduling.CompositePodGroup) {
	return func(obj *scheduling.CompositePodGroup) {
		obj.Spec.Priority = &priority
	}
}

func setPriorityClassName(priorityClassName string) func(obj *scheduling.CompositePodGroup) {
	return func(obj *scheduling.CompositePodGroup) {
		obj.Spec.PriorityClassName = priorityClassName
	}
}

func clearSchedulingPolicy() func(obj *scheduling.CompositePodGroup) {
	return func(obj *scheduling.CompositePodGroup) {
		obj.Spec.SchedulingPolicy = scheduling.CompositePodGroupSchedulingPolicy{}
	}
}

func setGangPolicy(minGroupCount int32) func(obj *scheduling.CompositePodGroup) {
	return func(obj *scheduling.CompositePodGroup) {
		obj.Spec.SchedulingPolicy = scheduling.CompositePodGroupSchedulingPolicy{
			Gang: &scheduling.CompositeGangSchedulingPolicy{
				MinGroupCount: minGroupCount,
			},
		}
	}
}

func setBasicPolicy() func(obj *scheduling.CompositePodGroup) {
	return func(obj *scheduling.CompositePodGroup) {
		obj.Spec.SchedulingPolicy = scheduling.CompositePodGroupSchedulingPolicy{
			Basic: &scheduling.CompositeBasicSchedulingPolicy{},
		}
	}
}

func setBothPolicies() func(obj *scheduling.CompositePodGroup) {
	return func(obj *scheduling.CompositePodGroup) {
		obj.Spec.SchedulingPolicy = scheduling.CompositePodGroupSchedulingPolicy{
			Basic: &scheduling.CompositeBasicSchedulingPolicy{},
			Gang: &scheduling.CompositeGangSchedulingPolicy{
				MinGroupCount: 5,
			},
		}
	}
}

func clearWorkloadRef() func(obj *scheduling.CompositePodGroup) {
	return func(obj *scheduling.CompositePodGroup) {
		obj.Spec.WorkloadRef = nil
	}
}

func setWorkloadRef(templateName, workloadName string) func(obj *scheduling.CompositePodGroup) {
	return func(obj *scheduling.CompositePodGroup) {
		obj.Spec.WorkloadRef = &scheduling.WorkloadReference{
			TemplateName: templateName,
			WorkloadName: workloadName,
		}
	}
}

func addCondition(conditionType string) func(*scheduling.CompositePodGroup) {
	return func(cpg *scheduling.CompositePodGroup) {
		cpg.Status.Conditions = append(cpg.Status.Conditions, metav1.Condition{
			Type:               conditionType,
			Status:             metav1.ConditionTrue,
			LastTransitionTime: metav1.Now(),
			Reason:             "Reason",
			Message:            "Message",
		})
	}
}

func setSchedulingConstraints() func(obj *scheduling.CompositePodGroup) {
	return func(obj *scheduling.CompositePodGroup) {
		obj.Spec.SchedulingConstraints = &scheduling.CompositePodGroupSchedulingConstraints{}
	}
}

func addTopologyConstraint(value string) func(obj *scheduling.CompositePodGroup) {
	return func(obj *scheduling.CompositePodGroup) {
		if obj.Spec.SchedulingConstraints == nil {
			setSchedulingConstraints()(obj)
		}
		obj.Spec.SchedulingConstraints.Topology = append(obj.Spec.SchedulingConstraints.Topology, scheduling.TopologyConstraint{Key: value})
	}
}

func setLabel(k, v string) func(obj *scheduling.CompositePodGroup) {
	return func(obj *scheduling.CompositePodGroup) {
		if obj.Labels == nil {
			obj.Labels = make(map[string]string)
		}
		obj.Labels[k] = v
	}
}

func setCompositeClaims(claims ...scheduling.PodGroupResourceClaim) func(*scheduling.CompositePodGroup) {
	return func(obj *scheduling.CompositePodGroup) {
		obj.Spec.ResourceClaims = claims
	}
}

func manyCompositeClaims() []scheduling.PodGroupResourceClaim {
	claims := make([]scheduling.PodGroupResourceClaim, scheduling.MaxPodGroupResourceClaims+1)
	for i := range claims {
		claims[i] = scheduling.PodGroupResourceClaim{Name: fmt.Sprintf("claim-%d", i), ResourceClaimTemplateName: new("template")}
	}
	return claims
}
