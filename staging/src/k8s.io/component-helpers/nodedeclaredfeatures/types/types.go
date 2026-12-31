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

package types

import (
	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/util/version"
)

// PodInfo is an extensible data structure that wraps the pod object
// and can be expanded in the future to include ancillary resources
// like ResourceClaims or PVCs.
type PodInfo struct {
	// Spec is the Pod's specification.
	Spec *v1.PodSpec
	// Status is the Pod's current status. This field can be nil, for example,
	// when this struct represents a pod not yet created.
	// (e.g., during scheduling).
	Status *v1.PodStatus
	// Add other ancillary resources here in the future as needed.
	// Example: ResourceClaims []*v1.ResourceClaim
}

// Feature encapsulates all logic for a given declared feature.
type Feature interface {
	// Name returns the feature's well-known name.
	Name() string

	// Discover checks if a node provides the feature based on its configuration.
	Discover(cfg *NodeConfiguration) bool

	// Requirements returns the feature's feature gate and static config dependencies.
	Requirements() *FeatureRequirements

	// InferForScheduling checks if pod scheduling requires the feature.
	// It must depend only on the pod spec (podInfo.Spec), not pod status.
	// Framework.InferForPodUpdate automatically infers a feature on update if
	// InferForScheduling(newPodInfo) && !InferForScheduling(oldPodInfo).
	InferForScheduling(podInfo *PodInfo) bool

	// InferForUpdate checks if a pod update requires the feature for update-specific
	// transitions not already covered by InferForScheduling(newPodInfo) && !InferForScheduling(oldPodInfo).
	InferForUpdate(oldPodInfo, newPodInfo *PodInfo) bool

	// MaxVersion specifies the upper bound Kubernetes version (inclusive) for this feature's relevance
	// as a scheduling factor. Should be set based on the feature's GA version
	// and the cluster's version skew policy. Nil means no upper version bound.
	// Comparisons use the full semantic versioning scheme.
	MaxVersion() *version.Version
}

// FeatureRequirements lists the potential dependencies of a feature.
type FeatureRequirements struct {
	// EnabledFeatureGates lists feature gate strings that the feature depends on.
	EnabledFeatureGates []string
	// RequiredRuntimeFeatures lists runtime capabilities that must be true for the
	// feature to be declared. Nil means the feature has no runtime requirements.
	RequiredRuntimeFeatures *RuntimeFeatures
	// SupportedOperatingSystems lists the operating systems (for example, "linux" or "windows")
	// that the feature supports. Empty or nil means the feature is OS-independent.
	SupportedOperatingSystems []string
}

// FeatureGate is an interface that abstracts feature gate checking.
type FeatureGate interface {
	// Enabled returns true if the named feature gate is enabled.
	Enabled(key string) bool
}

// RuntimeFeatures provides information about CRI runtime-level capabilities.
type RuntimeFeatures struct {
	// UserNamespacesHostNetwork indicates if the runtime supports user namespaces with host network.
	UserNamespacesHostNetwork bool
	// MountOptions indicates if the runtime supports additional bind mount options on container mounts.
	MountOptions bool
	// SeccompProfileOCI indicates if the runtime supports seccomp profiles pulled from OCI registries.
	SeccompProfileOCI bool
	// CgroupMountMode indicates if the runtime supports the cgroup_mount_mode
	// field of LinuxContainerSecurityContext.
	CgroupMountMode bool
	// PodNetworkIsolated indicates if the runtime supports sandboxes that are not
	// attached to the pod network (PodSandboxConfig.pod_network = POD_NETWORK_ISOLATED).
	PodNetworkIsolated bool
	// CgroupNamespaces indicates if the default runtime handler supports specifying
	// whether to use the host cgroup namespace.
	CgroupNamespaces bool
}

// StaticConfiguration provides a view of a node's static configuration required for feature discovery.
type StaticConfiguration struct {
	// OperatingSystem specifies the node's operating system (for example, "linux" or "windows",
	// matching runtime.GOOS and node.status.nodeInfo.operatingSystem).
	// An empty value is treated as "linux" for backward compatibility with callers that do not set it.
	OperatingSystem string
}

// EffectiveOperatingSystem returns the configured operating system, defaulting to "linux"
// when OperatingSystem is empty.
func (c StaticConfiguration) EffectiveOperatingSystem() string {
	if c.OperatingSystem == "" {
		return string(v1.Linux)
	}
	return c.OperatingSystem
}

// NodeConfiguration provides a generic view of a node's static configuration.
type NodeConfiguration struct {
	// FeatureGates holds an implementation of the FeatureGate interface.
	FeatureGates FeatureGate
	// StaticConfig holds node static configuration.
	StaticConfig StaticConfiguration
	// Version holds the current node version. This is used for full semantic version comparisons
	// with Feature.MaxVersion() to determine if a feature needs to be reported.
	Version *version.Version
	// RuntimeFeatures holds runtime-level capabilities discovered from CRI.
	RuntimeFeatures RuntimeFeatures
}

// FeatureGateMap is provided as a convenience implementation of FeatureGate
type FeatureGateMap map[string]bool

func (m FeatureGateMap) Enabled(key string) bool {
	return m[key]
}

var _ FeatureGate = FeatureGateMap{}
