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

package validation

import (
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	metavalidation "k8s.io/apimachinery/pkg/apis/meta/v1/validation"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/component-base/featuregate"
	podutil "k8s.io/kubernetes/pkg/api/pod"
	"k8s.io/kubernetes/pkg/apis/core"
	"k8s.io/kubernetes/pkg/apis/core/helper"
	"k8s.io/kubernetes/pkg/features"
)

// PodValidationOptions contains the different settings for pod validation
type PodValidationOptions struct {
	// Allow invalid pod-deletion-cost annotation value for backward compatibility.
	AllowInvalidPodDeletionCost bool
	// Allow invalid label-value in LabelSelector
	AllowInvalidLabelValueInSelector bool
	// Allow pod spec to use non-integer multiple of huge page unit size
	AllowIndivisibleHugePagesValues bool
	// Allow invalid topologySpreadConstraint labelSelector for backward compatibility
	AllowInvalidTopologySpreadConstraintLabelSelector bool
	// Allow projected token volumes with non-local paths
	AllowNonLocalProjectedTokenPath bool
	// Allow namespaced sysctls in hostNet and hostIPC pods
	AllowNamespacedSysctlsForHostNetAndHostIPC bool
	// The top-level resource being validated is a Pod, not just a PodSpec
	// embedded in some other resource.
	ResourceIsPod bool
	// Allow only Recursive value of SELinuxChangePolicy.
	AllowOnlyRecursiveSELinuxChangePolicy bool
	// Indicates whether PodLevelResources feature is enabled or disabled.
	PodLevelResourcesEnabled bool
	// Allow pod-level PID limits (spec.resources.limits.pids).
	AllowPodPIDLimit bool
	// Indicates whether InPlacePodLevelResourcesVerticalScaling feature is enabled
	// or disabled.
	InPlacePodLevelResourcesVerticalScalingEnabled bool
	// Indicates whether InPlacePodVerticalScalingMemoryBackedVolumes feature is enabled
	// or disabled.
	InPlacePodVerticalScalingMemoryBackedVolumesEnabled bool
	// Indicates whether DynamicContainers feature is enabled or disabled.
	DynamicContainersEnabled bool
	// Indicates whether DynamicNodeLocalEphemeralVolumes feature is enabled or disabled.
	DynamicNodeLocalEphemeralVolumesEnabled bool
	// Allow invalid label-value in RequiredNodeSelector
	AllowInvalidLabelValueInRequiredNodeAffinity bool
	// Validate topology spread MatchLabelKeys using the selector merge rules.
	UseTopologySpreadSelectorMergeValidation bool
	// Stored constraints whose unchanged selectors and match label keys may use the alternate selector merge rules.
	oldTopologySpreadConstraints []core.TopologySpreadConstraint
	// Allows containers to consume environment variables via environment variable files.
	AllowEnvFilesValidation bool
	// Allows containers have restart policy and restart policy rules.
	AllowContainerRestartPolicyRules bool
	// Allow existing RestartContainer resize policy for non-sidecar init containers for backward compatibility
	AllowExistingRestartContainerForNonSidecarInitContainer bool
	// Allow user namespaces with volume devices, even though they will not function properly (should only be tolerated in updates of objects which already have this invalid configuration).
	AllowUserNamespacesWithVolumeDevices bool
	// Allow taint toleration comparison operators (Lt, Gt)
	AllowTaintTolerationComparisonOperators bool
	// Allow hostNetwork pods to use user namespaces
	AllowUserNamespacesHostNetworkSupport bool
	// Allow spec.podNetwork to be set (NetworkIsolatedPods gate enabled, or the object already sets it)
	AllowPodNetwork bool
	// Allow containers to have restart policy rule with RestartAllContainers action, applicable for init, sidecar, and regular containers.
	AllowRestartAllContainers bool
	// Allows container statuses to contain image volume digest
	AllowImageVolumeWithDigest bool
	// Allow empty image volume reference for backward compatibility
	AllowEmptyImageVolumeReference bool
	// Allow containers to have CAP_SYS_ADMIN even if AllowPrivilegeEscalation is false
	AllowSysAdminWhenPrivilegeEscalationFalse bool
	// Allow seccomp profiles of type OCI
	AllowSecurityProfileOCI bool
	// Allow podCertificate volumes to specify ML-DSA algorithms in the keyType field
	AllowMLDSAPodCertificateKeyTypes bool
	// Allow init container limits to exceed pod-level limits for backward compatibility on update
	AllowInitContainerLimitsExceedingPodLimits bool
	// Allow containers and pods to specify swap resource limits (KEP-5359)
	AllowWorkloadControlledSwap bool
}

func hasIndivisibleHugePagesValue(list core.ResourceList) bool {
	for resourceName, quantity := range list {
		if helper.IsHugePageResourceName(resourceName) && !helper.IsHugePageResourceValueDivisible(resourceName, quantity) {
			return true
		}
	}

	return false
}

func checkContainerUseIndivisibleHugePagesValues(container core.Container) bool {
	return hasIndivisibleHugePagesValue(container.Resources.Limits) ||
		hasIndivisibleHugePagesValue(container.Resources.Requests)
}

// usesIndivisibleHugePagesValues returns true if the pod spec asks for a non-integer
// multiple of huge page unit size anywhere validation checks for one.
func usesIndivisibleHugePagesValues(podSpec *core.PodSpec) bool {
	foundIndivisibleHugePagesValue := false
	podutil.VisitContainers(podSpec, podutil.AllContainers, func(c *core.Container, containerType podutil.ContainerType) bool {
		if checkContainerUseIndivisibleHugePagesValues(*c) {
			foundIndivisibleHugePagesValue = true
		}
		return !foundIndivisibleHugePagesValue // continue visiting if we haven't seen an invalid value yet
	})

	if foundIndivisibleHugePagesValue {
		return true
	}

	// Pod-level resources go through the same check, so an old pod carrying an
	// indivisible one has to stay updatable.
	if podSpec.Resources != nil {
		if hasIndivisibleHugePagesValue(podSpec.Resources.Limits) ||
			hasIndivisibleHugePagesValue(podSpec.Resources.Requests) {
			return true
		}
	}

	return hasIndivisibleHugePagesValue(podSpec.Overhead)
}

// hasInvalidTopologySpreadConstraintLabelSelector return true if spec.TopologySpreadConstraints have any entry with invalid labelSelector
func hasInvalidTopologySpreadConstraintLabelSelector(spec *core.PodSpec) bool {
	for _, constraint := range spec.TopologySpreadConstraints {
		errs := metavalidation.ValidateLabelSelector(constraint.LabelSelector, metavalidation.LabelSelectorValidationOptions{AllowInvalidLabelValueInSelector: false}, nil)
		if len(errs) != 0 {
			return true
		}
	}
	return false
}

// hasNonLocalProjectedTokenPath return true if spec.Volumes have any entry with non-local projected token path
func hasNonLocalProjectedTokenPath(spec *core.PodSpec) bool {
	for _, volume := range spec.Volumes {
		if volume.Projected != nil {
			for _, source := range volume.Projected.Sources {
				if source.ServiceAccountToken == nil {
					continue
				}
				errs := ValidateLocalNonReservedPath(source.ServiceAccountToken.Path, nil)
				if len(errs) != 0 {
					return true
				}
			}
		}
	}
	return false
}

// GetValidationOptionsFromPodSpecAndMeta returns the feature gate defaults for
// pod validation, with allowances for data in the existing pod spec and metadata.
func GetValidationOptionsFromPodSpecAndMeta(_ *core.PodSpec, oldPodSpec *core.PodSpec, _ *metav1.ObjectMeta, oldPodMeta *metav1.ObjectMeta) PodValidationOptions {
	opts := podValidationOptionsForFeatureGates(utilfeature.DefaultFeatureGate)
	if oldPodSpec != nil {
		opts.allowExistingPodSpec(oldPodSpec)
	}
	if oldPodMeta != nil && !opts.AllowInvalidPodDeletionCost {
		if _, err := helper.GetDeletionCostFromPodAnnotations(oldPodMeta.Annotations); err != nil {
			opts.AllowInvalidPodDeletionCost = true
		}
	}
	return opts
}

// Options for grandfathered data start at their zero value unless controlled by
// a feature gate. ResourceIsPod is set by callers that validate a Pod resource.
func podValidationOptionsForFeatureGates(gates featuregate.FeatureGate) PodValidationOptions {
	return PodValidationOptions{
		AllowInvalidPodDeletionCost:                         !gates.Enabled(features.PodDeletionCost),
		AllowOnlyRecursiveSELinuxChangePolicy:               !gates.Enabled(features.SELinuxMount),
		PodLevelResourcesEnabled:                            gates.Enabled(features.PodLevelResources),
		AllowPodPIDLimit:                                    gates.Enabled(features.PerPodPIDLimit),
		InPlacePodLevelResourcesVerticalScalingEnabled:      gates.Enabled(features.InPlacePodLevelResourcesVerticalScaling),
		InPlacePodVerticalScalingMemoryBackedVolumesEnabled: gates.Enabled(features.InPlacePodVerticalScalingMemoryBackedVolumes),
		DynamicContainersEnabled:                            gates.Enabled(features.DynamicContainers),
		DynamicNodeLocalEphemeralVolumesEnabled:             gates.Enabled(features.DynamicNodeLocalEphemeralVolumes),
		UseTopologySpreadSelectorMergeValidation: gates.Enabled(features.MatchLabelKeysInPodTopologySpread) &&
			gates.Enabled(features.MatchLabelKeysInPodTopologySpreadSelectorMerge),
		AllowEnvFilesValidation:                    gates.Enabled(features.EnvFiles),
		AllowContainerRestartPolicyRules:           gates.Enabled(features.ContainerRestartRules),
		AllowTaintTolerationComparisonOperators:    gates.Enabled(features.TaintTolerationComparisonOperators),
		AllowUserNamespacesHostNetworkSupport:      gates.Enabled(features.UserNamespacesHostNetworkSupport),
		AllowPodNetwork:                            gates.Enabled(features.NetworkIsolatedPods),
		AllowRestartAllContainers:                  gates.Enabled(features.RestartAllContainersOnContainerExits),
		AllowImageVolumeWithDigest:                 gates.Enabled(features.ImageVolumeWithDigest),
		AllowSecurityProfileOCI:                    gates.Enabled(features.SecurityProfileOCI),
		AllowMLDSAPodCertificateKeyTypes:           gates.Enabled(features.PodCertificateMLDSA),
		AllowInitContainerLimitsExceedingPodLimits: !gates.Enabled(features.PodLevelResourcesFixInitContainerLimits),
		AllowWorkloadControlledSwap:                gates.Enabled(features.WorkloadControlledSwap),
	}
}

// allowExistingPodSpec adds compatibility allowances to the feature gate defaults.
func (opts *PodValidationOptions) allowExistingPodSpec(oldPodSpec *core.PodSpec) {
	opts.AllowIndivisibleHugePagesValues = opts.AllowIndivisibleHugePagesValues || usesIndivisibleHugePagesValues(oldPodSpec)
	opts.AllowInvalidLabelValueInSelector = opts.AllowInvalidLabelValueInSelector || hasInvalidLabelValueInAffinitySelector(oldPodSpec)
	opts.AllowInvalidLabelValueInRequiredNodeAffinity = opts.AllowInvalidLabelValueInRequiredNodeAffinity || hasInvalidLabelValueInRequiredNodeAffinity(oldPodSpec)
	opts.AllowInvalidTopologySpreadConstraintLabelSelector = opts.AllowInvalidTopologySpreadConstraintLabelSelector || hasInvalidTopologySpreadConstraintLabelSelector(oldPodSpec)
	opts.oldTopologySpreadConstraints = oldPodSpec.TopologySpreadConstraints
	opts.AllowNonLocalProjectedTokenPath = opts.AllowNonLocalProjectedTokenPath || hasNonLocalProjectedTokenPath(oldPodSpec)
	opts.AllowNamespacedSysctlsForHostNetAndHostIPC = opts.AllowNamespacedSysctlsForHostNetAndHostIPC || hasNamespacedSysctlsForHostNetAndHostIPC(oldPodSpec)
	opts.AllowPodPIDLimit = opts.AllowPodPIDLimit || podPIDLimitInUse(oldPodSpec)
	opts.AllowContainerRestartPolicyRules = opts.AllowContainerRestartPolicyRules || podutil.ContainerRestartRulesInUse(oldPodSpec)
	opts.AllowRestartAllContainers = opts.AllowRestartAllContainers || restartAllContainersActionInUse(oldPodSpec)
	opts.AllowExistingRestartContainerForNonSidecarInitContainer = opts.AllowExistingRestartContainerForNonSidecarInitContainer || hasRestartContainerForNonSidecarInitContainer(oldPodSpec)
	opts.AllowUserNamespacesWithVolumeDevices = opts.AllowUserNamespacesWithVolumeDevices || hasUserNamespacesWithVolumeDevices(oldPodSpec)
	opts.AllowEmptyImageVolumeReference = opts.AllowEmptyImageVolumeReference || hasEmptyImageVolumeReference(oldPodSpec)
	opts.AllowSysAdminWhenPrivilegeEscalationFalse = opts.AllowSysAdminWhenPrivilegeEscalationFalse || sysAdminWithPrivilegeEscalationFalseInUse(oldPodSpec)
	opts.AllowMLDSAPodCertificateKeyTypes = opts.AllowMLDSAPodCertificateKeyTypes || hasMLDSAPodCertificateProjection(oldPodSpec.Volumes)
	opts.AllowSecurityProfileOCI = opts.AllowSecurityProfileOCI || seccompProfileOCIInUse(oldPodSpec)
	opts.AllowInitContainerLimitsExceedingPodLimits = opts.AllowInitContainerLimitsExceedingPodLimits || hasInitContainerLimitsExceedingPodLimits(oldPodSpec)
	opts.AllowWorkloadControlledSwap = opts.AllowWorkloadControlledSwap || swapLimitInUse(oldPodSpec)
	opts.AllowEnvFilesValidation = opts.AllowEnvFilesValidation || envFilesInUse(oldPodSpec)
	opts.AllowUserNamespacesHostNetworkSupport = opts.AllowUserNamespacesHostNetworkSupport || userNamespacesHostNetworkInUse(oldPodSpec)
	opts.AllowPodNetwork = opts.AllowPodNetwork || podutil.PodNetworkInUse(oldPodSpec)
	opts.AllowTaintTolerationComparisonOperators = opts.AllowTaintTolerationComparisonOperators || taintTolerationComparisonOperatorsInUse(oldPodSpec)

	// An existing SELinux change policy permits all supported policy values.
	opts.AllowOnlyRecursiveSELinuxChangePolicy = opts.AllowOnlyRecursiveSELinuxChangePolicy && !podutil.SELinuxChangePolicyInUse(oldPodSpec)
}

func hasNamespacedSysctlsForHostNetAndHostIPC(spec *core.PodSpec) bool {
	if spec.SecurityContext != nil {
		for _, sysctl := range spec.SecurityContext.Sysctls {
			if ValidateHostSysctl(sysctl.Name, spec, nil) != nil {
				return true
			}
		}
	}
	return false
}

func userNamespacesHostNetworkInUse(spec *core.PodSpec) bool {
	return spec.HostNetwork && spec.HostUsers != nil && !*spec.HostUsers
}

func envFilesInUse(spec *core.PodSpec) bool {
	for c := range podutil.ContainerIter(spec, podutil.AllContainers) {
		if hasEnvFileKeyRef(c.Env) {
			return true
		}
	}
	return false
}

func hasEnvFileKeyRef(envs []core.EnvVar) bool {
	for _, env := range envs {
		if env.ValueFrom != nil && env.ValueFrom.FileKeyRef != nil {
			return true
		}
	}
	return false
}

func sysAdminWithPrivilegeEscalationFalseInUse(spec *core.PodSpec) bool {
	for c := range podutil.ContainerIter(spec, podutil.AllContainers) {
		if hasSysAdminAndPrivilegeEscalationFalse(c.SecurityContext) {
			return true
		}
	}

	return false
}

func hasSysAdminAndPrivilegeEscalationFalse(sc *core.SecurityContext) bool {
	if sc == nil {
		return false
	}
	if sc.AllowPrivilegeEscalation != nil && *sc.AllowPrivilegeEscalation {
		return false
	}
	if sc.Capabilities == nil {
		return false
	}
	for _, c := range sc.Capabilities.Add {
		if string(c) == "CAP_SYS_ADMIN" {
			return true
		}
	}
	return false
}

func hasMLDSAPodCertificateProjection(volumes []core.Volume) bool {
	for _, volume := range volumes {
		if volume.Projected != nil {
			for _, source := range volume.Projected.Sources {
				if source.PodCertificate != nil && (source.PodCertificate.KeyType == "MLDSA44" || source.PodCertificate.KeyType == "MLDSA65" || source.PodCertificate.KeyType == "MLDSA87") {
					return true
				}
			}
		}
	}

	return false
}

// podPIDLimitInUse returns true if the pod spec has a pid limit set at the pod level.
func podPIDLimitInUse(podSpec *core.PodSpec) bool {
	if podSpec == nil || podSpec.Resources == nil {
		return false
	}
	_, ok := podSpec.Resources.Limits[core.ResourcePID]
	return ok
}

// GetValidationOptionsFromPodTemplate will return pod validation options for specified template.
func GetValidationOptionsFromPodTemplate(podTemplate, oldPodTemplate *core.PodTemplateSpec) PodValidationOptions {
	var newPodSpec, oldPodSpec *core.PodSpec
	var newPodMeta, oldPodMeta *metav1.ObjectMeta
	// we have to be careful about nil pointers here
	// replication controller in particular is prone to passing nil
	if podTemplate != nil {
		newPodSpec = &podTemplate.Spec
		newPodMeta = &podTemplate.ObjectMeta
	}
	if oldPodTemplate != nil {
		oldPodSpec = &oldPodTemplate.Spec
		oldPodMeta = &oldPodTemplate.ObjectMeta
	}
	return GetValidationOptionsFromPodSpecAndMeta(newPodSpec, oldPodSpec, newPodMeta, oldPodMeta)
}

func hasInvalidLabelValueInAffinitySelector(spec *core.PodSpec) bool {
	if spec.Affinity != nil {
		if spec.Affinity.PodAffinity != nil {
			for _, term := range spec.Affinity.PodAffinity.RequiredDuringSchedulingIgnoredDuringExecution {
				allErrs := ValidatePodAffinityTermSelector(term, false, nil)
				if len(allErrs) != 0 {
					return true
				}
			}
			for _, term := range spec.Affinity.PodAffinity.PreferredDuringSchedulingIgnoredDuringExecution {
				allErrs := ValidatePodAffinityTermSelector(term.PodAffinityTerm, false, nil)
				if len(allErrs) != 0 {
					return true
				}
			}
		}
		if spec.Affinity.PodAntiAffinity != nil {
			for _, term := range spec.Affinity.PodAntiAffinity.RequiredDuringSchedulingIgnoredDuringExecution {
				allErrs := ValidatePodAffinityTermSelector(term, false, nil)
				if len(allErrs) != 0 {
					return true
				}
			}
			for _, term := range spec.Affinity.PodAntiAffinity.PreferredDuringSchedulingIgnoredDuringExecution {
				allErrs := ValidatePodAffinityTermSelector(term.PodAffinityTerm, false, nil)
				if len(allErrs) != 0 {
					return true
				}
			}
		}
	}
	return false
}

func hasInvalidLabelValueInRequiredNodeAffinity(spec *core.PodSpec) bool {
	if spec == nil ||
		spec.Affinity == nil ||
		spec.Affinity.NodeAffinity == nil ||
		spec.Affinity.NodeAffinity.RequiredDuringSchedulingIgnoredDuringExecution == nil {
		return false
	}
	return helper.HasInvalidLabelValueInNodeSelectorTerms(spec.Affinity.NodeAffinity.RequiredDuringSchedulingIgnoredDuringExecution.NodeSelectorTerms)
}

func taintTolerationComparisonOperatorsInUse(podSpec *core.PodSpec) bool {
	if podSpec == nil {
		return false
	}
	for _, toleration := range podSpec.Tolerations {
		if toleration.Operator == core.TolerationOpLt || toleration.Operator == core.TolerationOpGt {
			return true
		}
	}
	return false
}

func hasUserNamespacesWithVolumeDevices(podSpec *core.PodSpec) bool {
	if podSpec.HostUsers == nil || *podSpec.HostUsers {
		return false
	}

	hasVolumeDevices := false
	podutil.VisitContainers(podSpec, podutil.AllContainers, func(c *core.Container, _ podutil.ContainerType) bool {
		if len(c.VolumeDevices) > 0 {
			hasVolumeDevices = true
			return false // stop iterating
		}
		return true // keep iterating
	})
	return hasVolumeDevices
}

// hasEmptyImageVolumeReference returns true if the pod spec has any image volume with an empty reference.
func hasEmptyImageVolumeReference(podSpec *core.PodSpec) bool {
	if podSpec == nil {
		return false
	}
	for _, v := range podSpec.Volumes {
		if v.Image != nil && len(v.Image.Reference) == 0 {
			return true
		}
	}
	return false
}

func restartAllContainersActionInUse(oldPodSpec *core.PodSpec) bool {
	if oldPodSpec == nil {
		return false
	}
	for _, c := range oldPodSpec.Containers {
		for _, rule := range c.RestartPolicyRules {
			if rule.Action == core.ContainerRestartRuleActionRestartAllContainers {
				return true
			}
		}
	}
	for _, c := range oldPodSpec.InitContainers {
		for _, rule := range c.RestartPolicyRules {
			if rule.Action == core.ContainerRestartRuleActionRestartAllContainers {
				return true
			}
		}
		// This feature also allows sidecar containers to have rules.
		if c.RestartPolicy != nil && *c.RestartPolicy == core.ContainerRestartPolicyAlways && len(c.RestartPolicyRules) > 0 {
			return true
		}
	}
	return false
}

// hasRestartContainerForNonSidecarInitContainer returns true if any non-sidecar init container
// has a RestartContainer resize policy.
func hasRestartContainerForNonSidecarInitContainer(spec *core.PodSpec) bool {
	if spec == nil {
		return false
	}
	for _, c := range spec.InitContainers {
		if !podutil.IsRestartableInitContainer(&c) {
			for _, p := range c.ResizePolicy {
				if p.RestartPolicy == core.RestartContainer {
					return true
				}
			}
		}
	}
	return false
}

// seccompProfileOCIInUse returns true if the pod spec or any of its containers
// uses a seccomp profile of type OCI.
func seccompProfileOCIInUse(podSpec *core.PodSpec) bool {
	if podSpec == nil {
		return false
	}
	usesOCI := func(p *core.SeccompProfile) bool {
		return p != nil && p.Type == core.SeccompProfileTypeOCI
	}
	if podSpec.SecurityContext != nil && usesOCI(podSpec.SecurityContext.SeccompProfile) {
		return true
	}
	var inUse bool
	podutil.VisitContainers(podSpec, podutil.AllContainers, func(c *core.Container, containerType podutil.ContainerType) bool {
		if c.SecurityContext != nil && usesOCI(c.SecurityContext.SeccompProfile) {
			inUse = true
			return false
		}
		return true
	})
	return inUse
}

// hasInitContainerLimitsExceedingPodLimits returns true if any init container limit
// exceeds the corresponding pod-level limit.
func hasInitContainerLimitsExceedingPodLimits(spec *core.PodSpec) bool {
	if spec == nil || spec.Resources == nil || len(spec.Resources.Limits) == 0 {
		return false
	}
	for _, ctr := range spec.InitContainers {
		for resourceName, ctrLimit := range ctr.Resources.Limits {
			if podLimit, exists := spec.Resources.Limits[resourceName]; exists && ctrLimit.Cmp(podLimit) > 0 {
				return true
			}
		}
	}
	return false
}

// swapLimitInUse returns true if the pod spec sets limits.swap at pod level or
// on any container.
func swapLimitInUse(podSpec *core.PodSpec) bool {
	if podSpec == nil {
		return false
	}
	if podSpec.Resources != nil {
		if _, ok := podSpec.Resources.Limits[core.ResourceSwap]; ok {
			return true
		}
	}
	var inUse bool
	podutil.VisitContainers(podSpec, podutil.AllContainers, func(c *core.Container, _ podutil.ContainerType) bool {
		if _, ok := c.Resources.Limits[core.ResourceSwap]; ok {
			inUse = true
			return false
		}
		return true
	})
	return inUse
}
