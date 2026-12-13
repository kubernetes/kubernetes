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

package validation

import (
	"fmt"
	"slices"
	"strings"

	apimachineryvalidation "k8s.io/apimachinery/pkg/api/validation"
	metav1validation "k8s.io/apimachinery/pkg/apis/meta/v1/validation"
	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/apimachinery/pkg/util/validation/field"
	apivalidation "k8s.io/kubernetes/pkg/apis/core/validation"
	"k8s.io/kubernetes/pkg/apis/scheduling"
	schedulingapiv1 "k8s.io/kubernetes/pkg/apis/scheduling/v1"
	"k8s.io/utils/ptr"
)

// validateWorkloadName can be used to check whether the given
// name for a Workload is valid.
var validateWorkloadName = apimachineryvalidation.NameIsDNSSubdomain

// validateCompositePodGroupName can be used to check whether the given
// name for a CompositePodGroup is valid.
var validateCompositePodGroupName = apimachineryvalidation.NameIsDNSSubdomain

const nonGangDisruptionModeAllErrorMsg = `cannot have "all" disruption mode when scheduling policy is other than "gang"`

// ValidatePriorityClass tests whether required fields in the PriorityClass are
// set correctly.
func ValidatePriorityClass(pc *scheduling.PriorityClass) field.ErrorList {
	allErrs := field.ErrorList{}
	allErrs = append(allErrs, apivalidation.ValidateObjectMeta(&pc.ObjectMeta, false, apimachineryvalidation.NameIsDNSSubdomain, field.NewPath("metadata"))...)
	// If the priorityClass starts with a system prefix, it must be one of the
	// predefined system priority classes.
	if strings.HasPrefix(pc.Name, scheduling.SystemPriorityClassPrefix) {
		if is, err := schedulingapiv1.IsKnownSystemPriorityClass(pc.Name, pc.Value, pc.GlobalDefault); !is {
			allErrs = append(allErrs, field.Forbidden(field.NewPath("metadata", "name"), "priority class names with '"+scheduling.SystemPriorityClassPrefix+"' prefix are reserved for system use only. error: "+err.Error()))
		}
	} else if pc.Value > scheduling.HighestUserDefinablePriority {
		// Non-system critical priority classes are not allowed to have a value larger than HighestUserDefinablePriority.
		allErrs = append(allErrs, field.Forbidden(field.NewPath("value"), fmt.Sprintf("maximum allowed value of a user defined priority is %v", scheduling.HighestUserDefinablePriority)))
	}
	if pc.PreemptionPolicy != nil {
		allErrs = append(allErrs, apivalidation.ValidatePreemptionPolicy(pc.PreemptionPolicy, field.NewPath("preemptionPolicy"))...)
	}
	return allErrs
}

// ValidatePriorityClassUpdate tests if required fields in the PriorityClass are
// set and are valid. PriorityClass does not allow updating name, value, and preemptionPolicy.
func ValidatePriorityClassUpdate(pc, oldPc *scheduling.PriorityClass) field.ErrorList {
	// name is immutable and is checked by the ObjectMeta validator.
	allErrs := apivalidation.ValidateObjectMetaUpdate(&pc.ObjectMeta, &oldPc.ObjectMeta, field.NewPath("metadata"))
	allErrs = append(allErrs, apivalidation.ValidateImmutableField(pc.Value, oldPc.Value, field.NewPath("value")).WithOrigin("immutable").MarkCoveredByDeclarative()...)
	allErrs = append(allErrs, apivalidation.ValidateImmutableField(pc.PreemptionPolicy, oldPc.PreemptionPolicy, field.NewPath("preemptionPolicy"))...)
	return allErrs
}

// ValidatePodGroup tests if all fields in a PodGroup are set correctly.
func ValidatePodGroup(podGroup *scheduling.PodGroup) field.ErrorList {
	allErrs := apivalidation.ValidateObjectMeta(&podGroup.ObjectMeta, true, apivalidation.ValidatePodGroupName, field.NewPath("metadata"))
	// This manual validation is required until the +k8s:dependentRequired tag
	// for workloadRef graduates from Alpha to Standard and is fully enforced declaratively.
	if podGroup.Spec.ParentCompositePodGroupName != nil && podGroup.Spec.WorkloadRef == nil {
		allErrs = append(allErrs, field.Required(field.NewPath("spec", "workloadRef"), "must be set when parentCompositePodGroupName is set").WithOrigin("dependentRequired").MarkCoveredByDeclarative())
	}
	if podGroup.Spec.SchedulingPolicy.Gang == nil && podGroup.Spec.DisruptionMode != nil && podGroup.Spec.DisruptionMode.All != nil {
		allErrs = append(allErrs, field.Invalid(field.NewPath("spec", "disruptionMode"), field.OmitValueType{}, nonGangDisruptionModeAllErrorMsg))
	}
	return allErrs
}

// ValidatePodGroupUpdate tests if an update to PodGroup is valid.
func ValidatePodGroupUpdate(podGroup, oldPodGroup *scheduling.PodGroup) field.ErrorList {
	return apivalidation.ValidateObjectMetaUpdate(&podGroup.ObjectMeta, &oldPodGroup.ObjectMeta, field.NewPath("metadata"))
}

// WorkloadValidationOptions is a struct that can be passed to ValidateWorkloadSpec to record the validate options.
type WorkloadValidationOptions struct {
	// Allow templates whose preemptionPolicy values differ.
	AllowMismatchedPreemptionPolicy bool
	// Allow templates with non-"gang" scheduling policy and "all" disruption mode.
	AllowAllDisruptionModeWithNonGangPolicy bool
}

// ValidateWorkload tests if all fields in a Workload are set correctly.
func ValidateWorkload(workload *scheduling.Workload) field.ErrorList {
	allErrs := apivalidation.ValidateObjectMeta(&workload.ObjectMeta, true, validateWorkloadName, field.NewPath("metadata"))
	allErrs = append(allErrs, ValidateWorkloadSpec(&workload.Spec, field.NewPath("spec"), WorkloadValidationOptions{})...)
	return allErrs
}

// ValidateWorkloadUpdate tests if an update to Workload is valid.
func ValidateWorkloadUpdate(workload, oldWorkload *scheduling.Workload) field.ErrorList {
	allErrs := apivalidation.ValidateObjectMetaUpdate(&workload.ObjectMeta, &oldWorkload.ObjectMeta, field.NewPath("metadata"))
	opts := WorkloadValidationOptions{
		// Template preemptionPolicy is immutable and new templates cannot be added on update.
		// Workloads stored before the consistency check may mix values. Tolerate them on update.
		AllowMismatchedPreemptionPolicy: true,
		// schedulingPolicy and disruptionMode are immutable, tolerate existing persisted values on update.
		AllowAllDisruptionModeWithNonGangPolicy: true,
	}
	allErrs = append(allErrs, ValidateWorkloadSpec(&workload.Spec, field.NewPath("spec"), opts)...)
	return allErrs
}

// ValidateWorkloadSpec tests if the following conditions are satisfied:
// - All template names are unique.
// - Depth of the CompositePodGroupTemplates tree is not higher than 5.
// - All templates in the hierarchy share the same priority and PriorityClassName.
// - All templates in the hierarchy share the same PreemptionPolicy unless opts.AllowMismatchedPreemptionPolicy is set.
// - All composite pod group templates in the hierarchy have at least one child.
// - CompositePodGroupTemplates with "gang" scheduling policy must have all their child templates with "gang" scheduling policy as well.
// - CompositePodGroupTemplates with "all" disruption mode must have all their child templates with "all" disruption mode as well.
// - Templates with non-"gang" scheduling policy must not have "all" disruption mode unless opts.AllowAllDisruptionModeWithNonGangPolicy is set.
func ValidateWorkloadSpec(spec *scheduling.WorkloadSpec, fldPath *field.Path, opts WorkloadValidationOptions) field.ErrorList {
	var allErrs field.ErrorList
	allErrs = append(allErrs, validateWorkloadTemplateNamesUniqueness(spec, fldPath)...)
	allErrs = append(allErrs, validateWorkloadTemplatesDepth(spec, fldPath.Child("compositePodGroupTemplates"))...)
	allErrs = append(allErrs, validateWorkloadPriority(spec, fldPath, opts)...)
	for i, pgt := range spec.PodGroupTemplates {
		allErrs = append(allErrs, validatePodGroupTemplate(&pgt, fldPath.Child("podGroupTemplates").Index(i), opts)...)
	}
	for i, cpgt := range spec.CompositePodGroupTemplates {
		allErrs = append(allErrs, validateCompositePodGroupTemplate(&cpgt, fldPath.Child("compositePodGroupTemplates").Index(i), opts)...)
	}
	return allErrs
}

// validateWorkloadTemplateNamesUniqueness checks if all template names are unique within the workload.
// We must be careful here, because declarative validation already returns an error for duplicated names
// in the same list. We cannot do this.
func validateWorkloadTemplateNamesUniqueness(spec *scheduling.WorkloadSpec, fldPath *field.Path) field.ErrorList {
	var allErrs field.ErrorList
	names := sets.New[string]()
	for _, pg := range spec.PodGroupTemplates {
		names.Insert(pg.Name)
	}

	allErrs = append(allErrs, validateCompositePodGroupTemplateListNames(fldPath, spec.CompositePodGroupTemplates, names)...)
	return allErrs
}

func validateCompositePodGroupTemplateNames(cpg *scheduling.CompositePodGroupTemplate, fldPath *field.Path, names sets.Set[string]) field.ErrorList {
	var allErrs field.ErrorList
	listNames := sets.New[string]()

	for i, child := range cpg.PodGroupTemplates {
		childPath := fldPath.Child("podGroupTemplates").Index(i)
		if names.Has(child.Name) {
			allErrs = append(allErrs, field.Duplicate(childPath.Child("name"), child.Name))
		}
		listNames.Insert(child.Name)
	}
	for name := range listNames {
		names.Insert(name)
	}

	allErrs = append(allErrs, validateCompositePodGroupTemplateListNames(fldPath, cpg.CompositePodGroupTemplates, names)...)
	return allErrs
}

func validateCompositePodGroupTemplateListNames(fldPath *field.Path, templates []scheduling.CompositePodGroupTemplate, names sets.Set[string]) field.ErrorList {
	var allErrs field.ErrorList
	listNames := sets.New[string]()

	// First pass to validate if names of CPGs are not duplicated cross list.
	for i, child := range templates {
		childPath := fldPath.Child("compositePodGroupTemplates").Index(i)
		if names.Has(child.Name) {
			allErrs = append(allErrs, field.Duplicate(childPath.Child("name"), child.Name))
		}
		listNames.Insert(child.Name)
	}
	for name := range listNames {
		names.Insert(name)
	}

	for i, child := range templates {
		allErrs = append(allErrs, validateCompositePodGroupTemplateNames(&child, fldPath.Child("compositePodGroupTemplates").Index(i), names)...)
	}
	return allErrs
}

func validateWorkloadTemplatesDepth(spec *scheduling.WorkloadSpec, fldPath *field.Path) field.ErrorList {
	var walk func(*scheduling.CompositePodGroupTemplate, int) bool
	walk = func(cpg *scheduling.CompositePodGroupTemplate, depth int) bool {
		if depth == scheduling.WorkloadMaxTemplateDepth {
			return false
		}
		for _, child := range cpg.CompositePodGroupTemplates {
			if !walk(&child, depth+1) {
				return false
			}
		}
		return true
	}

	var allErrs field.ErrorList
	for i, cpg := range spec.CompositePodGroupTemplates {
		if !walk(&cpg, 1) {
			allErrs = append(allErrs, field.Invalid(fldPath.Index(i), cpg.CompositePodGroupTemplates, fmt.Sprintf("maximum template hierarchy depth is %d", scheduling.WorkloadMaxTemplateDepth)))
		}
	}
	return allErrs
}

// validateWorkloadPriority checks that all templates in the Workload hierarchy
// share the same priorityClassName, priority, and preemptionPolicy values.
// Keep in sync with Builder.validatePriorityClassName in
// k8s.io/component-helpers/scheduling/schedulingv1/workloadbuilder.
func validateWorkloadPriority(spec *scheduling.WorkloadSpec, fldPath *field.Path, opts WorkloadValidationOptions) field.ErrorList {
	var firstClassName *string
	var firstPriority *int32
	var firstPreemptionPolicy *scheduling.PreemptionPolicy
	var hasFirst bool

	checkPriority := func(className string, priority *int32, preemptionPolicy *scheduling.PreemptionPolicy) bool {
		if !hasFirst {
			firstClassName = &className
			firstPriority = priority
			firstPreemptionPolicy = preemptionPolicy
			hasFirst = true
			return true
		}
		if *firstClassName != className {
			return false
		}
		if !ptr.Equal(firstPriority, priority) {
			return false
		}
		if !opts.AllowMismatchedPreemptionPolicy && !ptr.Equal(firstPreemptionPolicy, preemptionPolicy) {
			return false
		}
		return true
	}

	for _, pg := range spec.PodGroupTemplates {
		if !checkPriority(pg.PriorityClassName, pg.Priority, pg.PreemptionPolicy) {
			return field.ErrorList{field.Invalid(fldPath, nil, "all priority, priorityClassName, and preemptionPolicy values must be identical, detected multiple values")}
		}
	}

	var checkCpg func(cpg *scheduling.CompositePodGroupTemplate) bool
	checkCpg = func(cpg *scheduling.CompositePodGroupTemplate) bool {
		if !checkPriority(cpg.PriorityClassName, cpg.Priority, cpg.PreemptionPolicy) {
			return false
		}
		for _, child := range cpg.CompositePodGroupTemplates {
			if !checkCpg(&child) {
				return false
			}
		}
		for _, child := range cpg.PodGroupTemplates {
			if !checkPriority(child.PriorityClassName, child.Priority, child.PreemptionPolicy) {
				return false
			}
		}
		return true
	}

	for _, cpg := range spec.CompositePodGroupTemplates {
		if !checkCpg(&cpg) {
			return field.ErrorList{field.Invalid(fldPath, nil, "all priority, priorityClassName, and preemptionPolicy values must be identical, detected multiple values")}
		}
	}

	return nil
}

// validatePodGroupTemplate verifies that the template with non-"gang" scheduling policy does not specify the "all" disruption mode.
func validatePodGroupTemplate(pgt *scheduling.PodGroupTemplate, fldPath *field.Path, opts WorkloadValidationOptions) field.ErrorList {
	var allErrs field.ErrorList
	if !opts.AllowAllDisruptionModeWithNonGangPolicy && pgt.SchedulingPolicy.Gang == nil && pgt.DisruptionMode != nil && pgt.DisruptionMode.All != nil {
		allErrs = append(allErrs, field.Invalid(fldPath.Child("disruptionMode"), field.OmitValueType{}, nonGangDisruptionModeAllErrorMsg))
	}
	return allErrs
}

// validateCompositePodGroupTemplate recursively verifies that:
// - each CompositePodGroupTemplate specifies at least one child PodGroupTemplate or CompositePodGroupTemplate.
// - each CompositePodGroupTemplate with "gang" scheduling policy specifies child templates with the "gang" scheduling policy only.
// - each CompositePodGroupTemplate with "all" disruption mode specifies child templates with the "all" disruption mode only.
// - each CompositePodGroupTemplate with non-"gang" scheduling policy does not specify the "all" disruption mode.
func validateCompositePodGroupTemplate(cpgt *scheduling.CompositePodGroupTemplate, fldPath *field.Path, opts WorkloadValidationOptions) field.ErrorList {
	var allErrs field.ErrorList
	if len(cpgt.PodGroupTemplates) == 0 && len(cpgt.CompositePodGroupTemplates) == 0 {
		allErrs = append(allErrs, field.Invalid(fldPath, cpgt.Name, "must have at least one child PodGroupTemplate or CompositePodGroupTemplate"))
	}

	parentIsGang := cpgt.SchedulingPolicy.Gang != nil
	parentIsAll := cpgt.DisruptionMode != nil && cpgt.DisruptionMode.All != nil

	if !opts.AllowAllDisruptionModeWithNonGangPolicy && !parentIsGang && parentIsAll {
		allErrs = append(allErrs, field.Invalid(fldPath.Child("disruptionMode"), field.OmitValueType{}, nonGangDisruptionModeAllErrorMsg))
	}

	validateChild := func(childIsGang, childIsAll bool, childPath *field.Path) field.ErrorList {
		var errs field.ErrorList
		if parentIsGang && !childIsGang {
			errs = append(errs, field.Invalid(childPath.Child("schedulingPolicy"), field.OmitValueType{}, `must have "gang" scheduling policy when parent compositePodGroupTemplate has "gang" scheduling policy`))
		}
		if parentIsAll && !childIsAll {
			errs = append(errs, field.Invalid(childPath.Child("disruptionMode"), field.OmitValueType{}, `must have "all" disruption mode when parent compositePodGroupTemplate has "all" disruption mode`))
		}
		return errs
	}

	for i := range cpgt.CompositePodGroupTemplates {
		child := &cpgt.CompositePodGroupTemplates[i]
		childPath := fldPath.Child("compositePodGroupTemplates").Index(i)
		childIsGang := child.SchedulingPolicy.Gang != nil
		childIsAll := child.DisruptionMode != nil && child.DisruptionMode.All != nil
		allErrs = append(allErrs, validateChild(childIsGang, childIsAll, childPath)...)
		allErrs = append(allErrs, validateCompositePodGroupTemplate(child, childPath, opts)...)
	}

	for i := range cpgt.PodGroupTemplates {
		child := &cpgt.PodGroupTemplates[i]
		childPath := fldPath.Child("podGroupTemplates").Index(i)
		childIsGang := child.SchedulingPolicy.Gang != nil
		childIsAll := child.DisruptionMode != nil && child.DisruptionMode.All != nil
		allErrs = append(allErrs, validateChild(childIsGang, childIsAll, childPath)...)
		allErrs = append(allErrs, validatePodGroupTemplate(child, childPath, opts)...)
	}

	return allErrs
}

// ValidatePodGroupStatusUpdate tests if an update to the status of a PodGroup is valid.
func ValidatePodGroupStatusUpdate(podGroup, oldPodGroup *scheduling.PodGroup) field.ErrorList {
	allErrs := apivalidation.ValidateObjectMetaUpdate(&podGroup.ObjectMeta, &oldPodGroup.ObjectMeta, field.NewPath("metadata"))
	fldPath := field.NewPath("status")
	allErrs = append(allErrs, metav1validation.ValidateConditions(podGroup.Status.Conditions, fldPath.Child("conditions"))...)
	allErrs = append(allErrs, validatePodGroupResourceClaimStatuses(podGroup.Status.ResourceClaimStatuses, podGroup.Spec.ResourceClaims, fldPath.Child("resourceClaimStatuses"))...)
	return allErrs
}

func validatePodGroupResourceClaimStatuses(statuses []scheduling.PodGroupResourceClaimStatus, podGroupClaims []scheduling.PodGroupResourceClaim, fldPath *field.Path) field.ErrorList {
	var allErrs field.ErrorList

	for i, status := range statuses {
		idxPath := fldPath.Index(i)
		// There's no need to check the content of the name. If it matches an entry,
		// then it is valid, otherwise we reject it here.
		if !havePodGroupClaim(podGroupClaims, status.Name) {
			allErrs = append(allErrs, field.Invalid(idxPath.Child("name"), status.Name, "must match the name of an entry in `spec.resourceClaims`"))
		}
	}

	return allErrs
}

func havePodGroupClaim(podGroupClaims []scheduling.PodGroupResourceClaim, name string) bool {
	return slices.ContainsFunc(podGroupClaims, func(podGroupClaim scheduling.PodGroupResourceClaim) bool {
		return podGroupClaim.Name == name
	})
}

// ValidateCompositePodGroup tests if all fields in a CompositePodGroup are set correctly.
func ValidateCompositePodGroup(compositePodGroup *scheduling.CompositePodGroup) field.ErrorList {
	allErrs := apivalidation.ValidateObjectMeta(&compositePodGroup.ObjectMeta, true, validateCompositePodGroupName, field.NewPath("metadata"))
	if compositePodGroup.Spec.SchedulingPolicy.Gang == nil && compositePodGroup.Spec.DisruptionMode != nil && compositePodGroup.Spec.DisruptionMode.All != nil {
		allErrs = append(allErrs, field.Invalid(field.NewPath("spec", "disruptionMode"), field.OmitValueType{}, nonGangDisruptionModeAllErrorMsg))
	}
	return allErrs
}

// ValidateCompositePodGroupUpdate tests if an update to CompositePodGroup is valid.
func ValidateCompositePodGroupUpdate(compositePodGroup, oldCompositePodGroup *scheduling.CompositePodGroup) field.ErrorList {
	return apivalidation.ValidateObjectMetaUpdate(&compositePodGroup.ObjectMeta, &oldCompositePodGroup.ObjectMeta, field.NewPath("metadata"))
}

// ValidateCompositePodGroupStatusUpdate tests if an update to the status of a CompositePodGroup is valid.
func ValidateCompositePodGroupStatusUpdate(compositePodGroup, oldCompositePodGroup *scheduling.CompositePodGroup) field.ErrorList {
	allErrs := apivalidation.ValidateObjectMetaUpdate(&compositePodGroup.ObjectMeta, &oldCompositePodGroup.ObjectMeta, field.NewPath("metadata"))
	fldPath := field.NewPath("status")
	allErrs = append(allErrs, metav1validation.ValidateConditions(compositePodGroup.Status.Conditions, fldPath.Child("conditions"))...)
	allErrs = append(allErrs, validatePodGroupResourceClaimStatuses(compositePodGroup.Status.ResourceClaimStatuses, compositePodGroup.Spec.ResourceClaims, fldPath.Child("resourceClaimStatuses"))...)
	return allErrs
}
