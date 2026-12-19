/*
Copyright 2019 The Kubernetes Authors.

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

package topologymanager

import (
	"context"
	"fmt"
	"time"

	cadvisorapi "github.com/google/cadvisor/lib/model"
	v1 "k8s.io/api/core/v1"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/klog/v2"
	"k8s.io/kubernetes/pkg/features"
	"k8s.io/kubernetes/pkg/kubelet/cm/topologymanager/bitmask"
	"k8s.io/kubernetes/pkg/kubelet/lifecycle"
	"k8s.io/kubernetes/pkg/kubelet/metrics"
)

const (
	// defaultMaxAllowableNUMANodes specifies the maximum number of NUMA Nodes that
	// the TopologyManager supports on the underlying machine.
	//
	// At present, having more than this number of NUMA Nodes will result in a
	// state explosion when trying to enumerate possible NUMAAffinity masks and
	// generate hints for them. As such, if more NUMA Nodes than this are
	// present on a machine and the TopologyManager is enabled, an error will
	// be returned and the TopologyManager will not be loaded.
	defaultMaxAllowableNUMANodes = 8
	// ErrorTopologyAffinity represents the type for a TopologyAffinityError
	ErrorTopologyAffinity = "TopologyAffinityError"
)

// TopologyAffinityError represents an resource alignment error
type TopologyAffinityError struct {
	operation lifecycle.Operation
}

// NewTopologyAffinityError returns a new TopologyAffinityError for the given operation.
func NewTopologyAffinityError(operation lifecycle.Operation) *TopologyAffinityError {
	return &TopologyAffinityError{operation: operation}
}

func (e TopologyAffinityError) Error() string {
	return "Resources cannot be allocated with Topology locality"
}

func (e TopologyAffinityError) Type() string {
	return ErrorTopologyAffinity
}

// RejectionType returns RejectionBlocked for a pod add because topology hints are generated from
// the currently available resources, so alignment may succeed once other pods release resources.
// It returns RejectionInfeasible for a pod update when InPlacePodVerticalScalingExclusiveCPUs is
// enabled, so a resize that can't be aligned is rejected and not retried. With the feature gate
// disabled, a pod update is rejected with RejectionBlocked, like a pod add.
// TODO: Return RejectionInfeasible when the resources can't be aligned even on an otherwise empty node.
// TODO: Return RejectionBlocked for a pod update when alignment may succeed once other pods
// release resources.
// TODO: Return RejectionInfeasible only for a pod update that resizes exclusive CPUs. With the
// feature gate enabled, other pod updates get it as well, e.g. a container added with
// DynamicContainers or a resize with InPlacePodVerticalScalingExclusiveMemory.
func (e TopologyAffinityError) RejectionType() lifecycle.RejectionType {
	return rejectionTypeForOperation(e.operation)
}

// PodLevelTopologyAffinityError represents a pod-level resource alignment error.
type PodLevelTopologyAffinityError struct {
	message   string
	operation lifecycle.Operation
}

// NewPodLevelTopologyAffinityError returns a new PodLevelTopologyAffinityError for the given operation.
func NewPodLevelTopologyAffinityError(message string, operation lifecycle.Operation) *PodLevelTopologyAffinityError {
	return &PodLevelTopologyAffinityError{message: message, operation: operation}
}

func (e *PodLevelTopologyAffinityError) Error() string {
	if e.message != "" {
		return "Pod Scope " + e.message
	}
	return "Pod Scope Resources cannot be allocated with Topology locality"
}

func (e *PodLevelTopologyAffinityError) Type() string {
	return ErrorTopologyAffinity
}

// RejectionType returns the same rejection type as TopologyAffinityError.RejectionType, for the
// same reasons.
func (e *PodLevelTopologyAffinityError) RejectionType() lifecycle.RejectionType {
	return rejectionTypeForOperation(e.operation)
}

// rejectionTypeForOperation returns the rejection type of a resource alignment error raised by
// the given operation.
func rejectionTypeForOperation(operation lifecycle.Operation) lifecycle.RejectionType {
	if operation == lifecycle.UpdateOperation && utilfeature.DefaultFeatureGate.Enabled(features.InPlacePodVerticalScalingExclusiveCPUs) {
		return lifecycle.RejectionInfeasible
	}
	return lifecycle.RejectionBlocked
}

// Manager interface provides methods for Kubelet to manage pod topology hints
type Manager interface {
	// PodAdmitHandler is implemented by Manager
	lifecycle.PodAdmitHandler
	// PodAdmitTransactionalHandler is implemented by Manager, so that hint providers
	// can take part in the transaction of an admission.
	lifecycle.PodAdmitTransactionalHandler
	// AddHintProvider adds a hint provider to manager to indicate the hint provider
	// wants to be consulted with when making topology hints
	AddHintProvider(logger klog.Logger, h HintProvider)
	// AddContainer adds pod to Manager for tracking
	AddContainer(logger klog.Logger, pod *v1.Pod, container *v1.Container, containerID string)
	// RemoveContainer removes pod from Manager tracking
	RemoveContainer(logger klog.Logger, containerID string) error
	// Store is the interface for storing pod topology hints
	Store
}

type manager struct {
	//Topology Manager Scope
	scope Scope
}

// HintProvider is an interface for components that want to collaborate to
// achieve globally optimal concrete resource alignment with respect to
// NUMA locality.
type HintProvider interface {
	// GetTopologyHints returns a map of resource names to a list of possible
	// concrete resource allocations in terms of NUMA locality hints. Each hint
	// is optionally marked "preferred" and indicates the set of NUMA nodes
	// involved in the hypothetical allocation. The topology manager calls
	// this function for each hint provider, and merges the hints to produce
	// a consensus "best" hint. The hint providers may subsequently query the
	// topology manager to influence actual resource assignment.
	GetTopologyHints(logger klog.Logger, pod *v1.Pod, container *v1.Container, operation lifecycle.Operation) map[string][]TopologyHint
	// GetPodTopologyHints returns a map of resource names to a list of possible
	// concrete resource allocations per Pod in terms of NUMA locality hints.
	GetPodTopologyHints(logger klog.Logger, pod *v1.Pod, operation lifecycle.Operation) map[string][]TopologyHint
	// AllocatePod is called to trigger the allocation of resources to a pod.
	// dryRun is set in a dry run of the admission, see Allocate.
	AllocatePod(logger klog.Logger, pod *v1.Pod, operation lifecycle.Operation, dryRun bool) error
	// Allocate triggers resource allocation to occur on the HintProvider after
	// all hints have been gathered and the aggregated Hint is available via a
	// call to Store.GetAffinity().
	// dryRun is set in a dry run of the admission, which the Topology Manager
	// runs only for an AdmitTransactionalHintProvider and an update. The
	// provider prepares the assignment as in a real admission, but must not
	// count it in the metrics of the admission attempts.
	Allocate(ctx context.Context, pod *v1.Pod, container *v1.Container, operation lifecycle.Operation, dryRun bool) error
}

// AdmitTransactionalHintProvider is an optional extension of HintProvider for providers
// that only prepare an assignment in Allocate and AllocatePod when the
// operation is lifecycle.UpdateOperation. The Topology Manager forwards to
// them the calls of lifecycle.PodAdmitTransactionalHandler, which are made
// only for that operation. For lifecycle.AddOperation, CompleteAdmit is not
// called, so the assignment made in Allocate and AllocatePod must be
// effective at once.
type AdmitTransactionalHintProvider interface {
	// CompleteAdmit makes the assignment prepared for the pod effective on
	// lifecycle.AdmitSuccess, and discards it on lifecycle.AdmitFailure. It
	// cannot fail, like lifecycle.PodAdmitTransactionalHandler.CompleteAdmit:
	// an inconsistency found here is an implementation bug, which the
	// provider logs. On lifecycle.AdmitFailure, it must do nothing if nothing
	// was prepared for the pod, also when the Topology Manager did not get
	// the hints of the pod or did not call Allocate and AllocatePod for it.
	// In a dry run of an update, the Topology Manager calls Allocate and
	// AllocatePod with dryRun set; the dry run always ends with
	// lifecycle.AdmitFailure.
	CompleteAdmit(ctx context.Context, pod *v1.Pod, operation lifecycle.Operation, result lifecycle.AdmitResult)
}

// Store interface is to allow Hint Providers to retrieve pod affinity
type Store interface {
	GetAffinity(logger klog.Logger, podUID string, containerName string) TopologyHint
	GetPolicy() Policy
	Name() string
}

// AuthoritativeStore is an optional extension of Store that reports whether the
// affinity hint for a container is authoritative. When IsHintAuthoritative
// returns true, the consumer must use the hint as-is and must not extend it to
// additional NUMA nodes.
//
// This is used on Windows, where memory placement has to follow the CPU
// manager's NUMA decision (Windows has no cpuset.mems): the affinity Store is a
// wrapper that owns the CPU-following knowledge, so the coupling between the CPU
// and memory managers passes through the Store rather than being a peer-to-peer
// dependency between the two managers.
type AuthoritativeStore interface {
	Store
	IsHintAuthoritative(podUID, containerName string) bool
}

// TopologyHint is a struct containing the NUMANodeAffinity for a Container
type TopologyHint struct {
	NUMANodeAffinity bitmask.BitMask
	// Preferred is set to true when the NUMANodeAffinity encodes a preferred
	// allocation for the Container. It is set to false otherwise.
	Preferred bool
	// Score is an optional utilization signal in the range [0,100].
	// 0 means no packing signal is provided. A non-zero value (1–100)
	// represents the fraction of allocated resources on the NUMA node(s)
	// covered by NUMANodeAffinity; higher values indicate more allocated.
	// Score is populated by HintProviders and aggregated during merge,
	// but does not influence hint selection in the current policy.
	Score int64
}

// IsEqual checks if TopologyHint are equal
func (th *TopologyHint) IsEqual(topologyHint TopologyHint) bool {
	if th.Preferred == topologyHint.Preferred {
		if th.NUMANodeAffinity == nil || topologyHint.NUMANodeAffinity == nil {
			return th.NUMANodeAffinity == topologyHint.NUMANodeAffinity
		}
		return th.NUMANodeAffinity.IsEqual(topologyHint.NUMANodeAffinity)
	}
	return false
}

// LessThan checks if TopologyHint `a` is less than TopologyHint `b`
// this means that either `a` is a preferred hint and `b` is not
// or `a` NUMANodeAffinity attribute is narrower than `b` NUMANodeAffinity attribute.
func (th *TopologyHint) LessThan(other TopologyHint) bool {
	if th.Preferred != other.Preferred {
		return th.Preferred
	}
	return th.NUMANodeAffinity.IsNarrowerThan(other.NUMANodeAffinity)
}

var _ Manager = &manager{}

// NewManager creates a new TopologyManager based on provided policy and scope
func NewManager(logger klog.Logger, topology []cadvisorapi.Node, topologyPolicyName string, topologyScopeName string, topologyPolicyOptions map[string]string) (Manager, error) {
	// When policy is none, the scope is not relevant, so we can short circuit here.
	if topologyPolicyName == PolicyNone {
		logger.Info("Creating topology manager with none policy")
		return &manager{scope: NewNoneScope()}, nil
	}

	opts, err := NewPolicyOptions(logger, topologyPolicyOptions)
	if err != nil {
		return nil, err
	}

	logger.Info("Creating topology manager with policy per scope", "topologyPolicyName", topologyPolicyName, "topologyScopeName", topologyScopeName, "topologyPolicyOptions", opts)

	numaInfo, err := NewNUMAInfo(topology, opts)
	if err != nil {
		return nil, fmt.Errorf("cannot discover NUMA topology: %w", err)
	}

	if topologyPolicyName != PolicyNone && len(numaInfo.Nodes) > opts.MaxAllowableNUMANodes {
		return nil, fmt.Errorf("unsupported on machines with more than %v NUMA Nodes", opts.MaxAllowableNUMANodes)
	}

	var policy Policy
	switch topologyPolicyName {

	case PolicyBestEffort:
		policy = NewBestEffortPolicy(numaInfo, opts)

	case PolicyRestricted:
		policy = NewRestrictedPolicy(numaInfo, opts)

	case PolicySingleNumaNode:
		policy = NewSingleNumaNodePolicy(numaInfo, opts)

	default:
		return nil, fmt.Errorf("unknown policy: \"%s\"", topologyPolicyName)
	}

	var scope Scope
	switch topologyScopeName {

	case ContainerTopologyScope:
		scope = NewContainerScope(policy)

	case PodTopologyScope:
		scope = NewPodScope(policy)

	default:
		return nil, fmt.Errorf("unknown scope: \"%s\"", topologyScopeName)
	}

	manager := &manager{
		scope: scope,
	}

	manager.initializeMetrics()

	return manager, nil
}

func (m *manager) initializeMetrics() {
	// ensure the values exist
	metrics.ContainerAlignedComputeResources.WithLabelValues(metrics.AlignScopeContainer, metrics.AlignedNUMANode).Add(0)
	metrics.ContainerAlignedComputeResources.WithLabelValues(metrics.AlignScopePod, metrics.AlignedNUMANode).Add(0)
	metrics.ContainerAlignedComputeResourcesFailure.WithLabelValues(metrics.AlignScopeContainer, metrics.AlignedNUMANode).Add(0)
	metrics.ContainerAlignedComputeResourcesFailure.WithLabelValues(metrics.AlignScopePod, metrics.AlignedNUMANode).Add(0)
}

func (m *manager) GetAffinity(logger klog.Logger, podUID string, containerName string) TopologyHint {
	return m.scope.GetAffinity(logger, podUID, containerName)
}

func (m *manager) GetPolicy() Policy {
	return m.scope.GetPolicy()
}

func (m *manager) Name() string {
	return m.scope.Name()
}

func (m *manager) AddHintProvider(logger klog.Logger, h HintProvider) {
	m.scope.AddHintProvider(logger, h)
}

func (m *manager) AddContainer(_ klog.Logger, pod *v1.Pod, container *v1.Container, containerID string) {
	m.scope.AddContainer(pod, container, containerID)
}

func (m *manager) RemoveContainer(logger klog.Logger, containerID string) error {
	return m.scope.RemoveContainer(logger, containerID)
}

func (m *manager) Admit(ctx context.Context, attrs *lifecycle.PodAdmitAttributes) lifecycle.PodAdmitResult {
	logger := klog.FromContext(ctx)
	logger.V(4).Info("Topology manager admission check", "pod", klog.KObj(attrs.Pod))
	// The admission metrics are not counted in dry run: another admit handler already
	// rejected the pod, so the dry run is not an admission request of its own.
	if !attrs.DryRun {
		metrics.TopologyManagerAdmissionRequestsTotal.Inc()
	}

	startTime := time.Now()
	// In dry run, the hint providers still garbage collect the state of inactive pods when
	// generating hints, and the providers for which skipAllocationInDryRun holds do not allocate.
	podAdmitResult := m.scope.Admit(ctx, attrs.Pod, attrs.Operation, attrs.DryRun)
	if !attrs.DryRun {
		metrics.TopologyManagerAdmissionDuration.Observe(float64(time.Since(startTime).Milliseconds()))
	}

	logger.V(4).Info("Pod Admit Result", "Message", podAdmitResult.Message, "pod", klog.KObj(attrs.Pod))
	return podAdmitResult
}

func (m *manager) CompleteAdmit(ctx context.Context, attrs *lifecycle.PodAdmitAttributes, result lifecycle.AdmitResult) {
	logger := klog.FromContext(ctx)
	logger.V(4).Info("Topology manager admission transaction completion started", "pod", klog.KObj(attrs.Pod), "result", result)

	m.scope.CompleteAdmit(ctx, attrs.Pod, attrs.Operation, result)

	logger.V(4).Info("Topology manager admission transaction completion finished", "pod", klog.KObj(attrs.Pod), "result", result)
}
