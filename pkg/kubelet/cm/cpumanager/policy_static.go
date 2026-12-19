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

package cpumanager

import (
	"fmt"
	"strconv"
	"strings"

	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	resourcehelper "k8s.io/component-helpers/resource"
	"k8s.io/klog/v2"
	podutil "k8s.io/kubernetes/pkg/api/v1/pod"
	v1qos "k8s.io/kubernetes/pkg/apis/core/v1/helper/qos"
	"k8s.io/kubernetes/pkg/features"
	"k8s.io/kubernetes/pkg/kubelet/cm/admission"
	"k8s.io/kubernetes/pkg/kubelet/cm/cpumanager/state"
	"k8s.io/kubernetes/pkg/kubelet/cm/cpumanager/topology"
	cmqos "k8s.io/kubernetes/pkg/kubelet/cm/qos"
	"k8s.io/kubernetes/pkg/kubelet/cm/topologymanager"
	"k8s.io/kubernetes/pkg/kubelet/cm/topologymanager/bitmask"
	"k8s.io/kubernetes/pkg/kubelet/lifecycle"
	"k8s.io/kubernetes/pkg/kubelet/metrics"
	"k8s.io/utils/cpuset"
)

const (
	// PolicyStatic is the name of the static policy.
	// Should options be given, these will be ignored and backward (up to 1.21 included)
	// compatible behaviour will be enforced
	PolicyStatic policyName = "static"
	// ErrorSMTAlignment represents the type of an SMTAlignmentError
	ErrorSMTAlignment = "SMTAlignmentError"
	// ErrorResizeFeasibility represents the type of a resizeFeasibilityError
	ErrorResizeFeasibility = "ResizeFeasibilityError"
	// ErrorResizeCPUAllocation represents the type of a resizeCPUAllocationError
	ErrorResizeCPUAllocation = "ResizeCPUAllocationError"
)

// SMTAlignmentError represents an error due to SMT alignment
type SMTAlignmentError struct {
	RequestedCPUs         int
	CpusPerCore           int
	AvailablePhysicalCPUs int
	CausedByPhysicalCPUs  bool
	CausedByResize        bool
}

func (e SMTAlignmentError) Error() string {
	if e.CausedByPhysicalCPUs {
		return fmt.Sprintf("SMT Alignment Error: not enough free physical CPUs: available physical CPUs = %d, requested CPUs = %d, CPUs per core = %d", e.AvailablePhysicalCPUs, e.RequestedCPUs, e.CpusPerCore)
	}
	return fmt.Sprintf("SMT Alignment Error: requested %d cpus not multiple cpus per core = %d", e.RequestedCPUs, e.CpusPerCore)
}

// Type returns human-readable type of this error. Used in the admission control to populate Admission Failure reason.
func (e SMTAlignmentError) Type() string {
	return ErrorSMTAlignment
}

// RejectionType returns the rejection type of this error. A request that is not a multiple of the CPUs
// per core can never be aligned, while a shortage of free physical CPUs may resolve once other
// pods release CPUs.
// Return always `RejectionInfeasible` when the error is due to an attempt to resize. A resize can never
// succeed for the requested CPUs.
// TODO: Return RejectionInfeasible when the request exceeds the physical CPUs available on an
// otherwise empty node.
func (e SMTAlignmentError) RejectionType() lifecycle.RejectionType {
	if e.CausedByResize {
		return lifecycle.RejectionInfeasible
	}
	if e.CausedByPhysicalCPUs {
		return lifecycle.RejectionBlocked
	}
	return lifecycle.RejectionInfeasible
}

type resizeFeasibility struct {
	requestedCPUsByPodContainer int
	cpusInUseByPodContainer     cpuset.CPUSet
	baselineCPUs                cpuset.CPUSet
	skipResize                  bool
	err                         error
}

// resizeFeasibilityError represents an error due to a
// a not feasible attempt to resize a container
// The resize is not feasible, cannot succeed, so it is Infeasible.
type resizeFeasibilityError struct {
	PodUID        string
	ContainerName string
	CausedBy      string
}

// Type returns human-readable type of this error. Used in the admission control to populate Admission Failure reason.
// It is also the reason_detail of pod_infeasible_resizes_total, which does not count a reason equal to
// v1.PodReasonInfeasible, since the resize admit handler counts these rejections itself.
func (e resizeFeasibilityError) Type() string {
	return ErrorResizeFeasibility
}

func (e resizeFeasibilityError) RejectionType() lifecycle.RejectionType {
	return lifecycle.RejectionInfeasible
}

func (e resizeFeasibilityError) Error() string {
	return fmt.Sprintf("Resize is not feasible, nothing to be done, (podUID = %s, containerName = %s, resizeError = %s)", e.PodUID, e.ContainerName, e.CausedBy)
}

// resizeCPUAllocationError represents an error due to a container
// resize attempt which failed to allocate container's CPU exclusive pool.
// The resize cannot succeed for the requested CPUs, so it is Infeasible.
type resizeCPUAllocationError struct {
	PodUID        string
	ContainerName string
	TopologyError string
}

// Type returns human-readable type of this error. Used in the admission control to populate Admission Failure reason.
// It is also the reason_detail of pod_infeasible_resizes_total, see resizeFeasibilityError.Type.
func (e resizeCPUAllocationError) Type() string {
	return ErrorResizeCPUAllocation
}

func (e resizeCPUAllocationError) RejectionType() lifecycle.RejectionType {
	return lifecycle.RejectionInfeasible
}

func (e resizeCPUAllocationError) Error() string {
	return fmt.Sprintf("Unable to resize container exclusively allocated pool, (podUID = %s, containerName = %s, topologyError = %s)", e.PodUID, e.ContainerName, e.TopologyError)
}

// staticPolicy is a CPU manager policy that does not change CPU
// assignments for exclusively pinned guaranteed containers after the main
// container process starts.
//
// This policy allocates CPUs exclusively for a container if all the following
// conditions are met:
//
// - The pod QoS class is Guaranteed.
// - The CPU request is a positive integer.
//
// The static policy maintains the following sets of logical CPUs:
//
//   - SHARED: Burstable, BestEffort, and non-integral Guaranteed containers
//     run here. Initially this contains all CPU IDs on the system. As
//     exclusive allocations are created and destroyed, this CPU set shrinks
//     and grows, accordingly. This is stored in the state as the default
//     CPU set.
//
//   - RESERVED: A subset of the shared pool which is not exclusively
//     allocatable. The membership of this pool is static for the lifetime of
//     the Kubelet. The size of the reserved pool is
//     ceil(systemreserved.cpu + kubereserved.cpu).
//     Reserved CPUs are taken topologically starting with lowest-indexed
//     physical core, as reported by cAdvisor.
//
//   - ASSIGNABLE: Equal to SHARED - RESERVED. Exclusive CPUs are allocated
//     from this pool.
//
//   - EXCLUSIVE ALLOCATIONS: CPU sets assigned exclusively to one container.
//     These are stored as explicit assignments in the state.
//
// When an exclusive allocation is made, the static policy also updates the
// default cpuset in the state abstraction. The CPU manager's periodic
// reconcile loop takes care of rewriting the cpuset in cgroupfs for any
// containers that may be running in the shared pool. For this reason,
// applications running within exclusively-allocated containers must tolerate
// potentially sharing their allocated CPUs for up to the CPU manager
// reconcile period.
type staticPolicy struct {
	// cpu socket topology
	topology *topology.CPUTopology
	// set of CPUs that is not available for exclusive assignment
	reservedCPUs cpuset.CPUSet
	// Superset of reservedCPUs. It includes not just the reservedCPUs themselves,
	// but also any siblings of those reservedCPUs on the same physical die.
	// NOTE: If the reserved set includes full physical CPUs from the beginning
	// (e.g. only reserved pairs of core siblings) this set is expected to be
	// identical to the reserved set.
	reservedPhysicalCPUs cpuset.CPUSet
	// topology manager reference to get container Topology affinity
	affinity topologymanager.Store
	// set of CPUs to reuse across allocations in a pod
	cpusToReuse map[string]cpuset.CPUSet
	// options allow to fine-tune the behaviour of the policy
	options StaticPolicyOptions
	// we compute this value multiple time, and it's not supposed to change
	// at runtime - the cpumanager can't deal with runtime topology changes anyway.
	cpuGroupSize int
	// sorted list of NUMA nodes known to the topology; computed once at initialization
	// and reused for metric updates and deterministic topology hints generation.
	numaNodes []int
}

// Ensure staticPolicy implements Policy interface
var _ Policy = &staticPolicy{}

// NewStaticPolicy returns a CPU manager policy that does not change CPU
// assignments for exclusively pinned guaranteed containers after the main
// container process starts.
func NewStaticPolicy(logger klog.Logger, topology *topology.CPUTopology, numReservedCPUs int, reservedCPUs cpuset.CPUSet, affinity topologymanager.Store, cpuPolicyOptions map[string]string) (Policy, error) {
	opts, err := NewStaticPolicyOptions(cpuPolicyOptions)
	if err != nil {
		return nil, err
	}
	err = ValidateStaticPolicyOptions(opts, topology, affinity)
	if err != nil {
		return nil, err
	}

	cpuGroupSize := topology.CPUsPerCore()
	numaNodes := topology.CPUDetails.NUMANodes().List()
	logger.Info("created with configuration", "options", opts, "cpuGroupSize", cpuGroupSize, "numaNodes", numaNodes)

	policy := &staticPolicy{
		topology:     topology,
		affinity:     affinity,
		cpusToReuse:  make(map[string]cpuset.CPUSet),
		options:      opts,
		cpuGroupSize: cpuGroupSize,
		numaNodes:    numaNodes,
	}

	allCPUs := topology.CPUDetails.CPUs()
	var reserved cpuset.CPUSet
	if reservedCPUs.Size() > 0 {
		reserved = reservedCPUs
	} else {
		// takeByTopology allocates CPUs associated with low-numbered cores from
		// allCPUs.
		//
		// For example: Given a system with 8 CPUs available and HT enabled,
		// if numReservedCPUs=2, then reserved={0,4}
		reserved, _ = policy.takeByTopology(logger, allCPUs, numReservedCPUs, 0)
	}

	if reserved.Size() != numReservedCPUs {
		err := fmt.Errorf("[cpumanager] unable to reserve the required amount of CPUs (size of %s did not equal %d)", reserved, numReservedCPUs)
		return nil, err
	}

	var reservedPhysicalCPUs cpuset.CPUSet
	for _, cpu := range reserved.UnsortedList() {
		core, err := topology.CPUCoreID(cpu)
		if err != nil {
			return nil, fmt.Errorf("[cpumanager] unable to build the reserved physical CPUs from the reserved set: %w", err)
		}
		reservedPhysicalCPUs = reservedPhysicalCPUs.Union(topology.CPUDetails.CPUsInCores(core))
	}

	logger.Info("Reserved CPUs not available for exclusive assignment", "reservedSize", reserved.Size(), "reserved", reserved, "reservedPhysicalCPUs", reservedPhysicalCPUs)
	policy.reservedCPUs = reserved
	policy.reservedPhysicalCPUs = reservedPhysicalCPUs

	return policy, nil
}

func (p *staticPolicy) Name() string {
	return string(PolicyStatic)
}

func (p *staticPolicy) Start(logger klog.Logger, s state.State) error {
	if err := p.validateState(logger, s); err != nil {
		logger.Error(err, "invalid state, please drain node and remove policy state file")
		return err
	}
	p.initializeMetrics(logger, s)
	return nil
}

func (p *staticPolicy) validateState(logger klog.Logger, s state.State) error {
	var tmpAssignments state.ContainerCPUAssignments
	var tmpBaselines state.ContainerCPUBaselines

	tmpAssignments = s.GetCPUAssignments()
	if utilfeature.DefaultFeatureGate.Enabled(features.InPlacePodVerticalScalingExclusiveCPUs) {
		tmpBaselines = s.GetCPUBaselines()
	}

	tmpDefaultCPUset := s.GetDefaultCPUSet()

	allCPUs := p.topology.CPUDetails.CPUs()
	if p.options.StrictCPUReservation {
		allCPUs = allCPUs.Difference(p.reservedCPUs)
	}

	// Default cpuset cannot be empty when assignments exist
	if tmpDefaultCPUset.IsEmpty() {
		if len(tmpAssignments) != 0 {
			return fmt.Errorf("default cpuset cannot be empty when assignments exist")
		}
		if utilfeature.DefaultFeatureGate.Enabled(features.InPlacePodVerticalScalingExclusiveCPUs) {
			if len(tmpBaselines) != 0 {
				return fmt.Errorf("default cpuset cannot be empty when baselines exist and assignments don't exist")
			}
		}
		// state is empty initialize
		s.SetDefaultCPUSet(allCPUs)
		logger.Info("Static policy initialized", "defaultCPUSet", allCPUs)
		return nil
	}

	// State has already been initialized from file (is not empty)
	// 1. Check if the reserved cpuset is not part of default cpuset because:
	// - kube/system reserved have changed (increased) - may lead to some containers not being able to start
	// - user tampered with file
	if p.options.StrictCPUReservation {
		if !p.reservedCPUs.Intersection(tmpDefaultCPUset).IsEmpty() {
			return fmt.Errorf("some of strictly reserved cpus: %q are present in defaultCpuSet: %q",
				p.reservedCPUs.Intersection(tmpDefaultCPUset).String(), tmpDefaultCPUset.String())
		}
	} else {
		if !p.reservedCPUs.Intersection(tmpDefaultCPUset).Equals(p.reservedCPUs) {
			return fmt.Errorf("not all reserved cpus: %q are present in defaultCpuSet: %q",
				p.reservedCPUs.String(), tmpDefaultCPUset.String())
		}
	}

	// 2. Check if state for static policy is consistent
	for pod := range tmpAssignments {
		for container, cset := range tmpAssignments[pod] {
			// None of the cpu in DEFAULT cset should be in s.assignments
			if !tmpDefaultCPUset.Intersection(cset).IsEmpty() {
				return fmt.Errorf("pod: %s, container: %s cpuset: %q overlaps with default cpuset %q",
					pod, container, cset.String(), tmpDefaultCPUset.String())
			}
		}
	}

	// 3. It's possible that the set of available CPUs has changed since
	// the state was written. This can be due to for example
	// offlining a CPU when kubelet is not running. If this happens,
	// CPU manager will run into trouble when later it tries to
	// assign non-existent CPUs to containers. Validate that the
	// topology that was received during CPU manager startup matches with
	// the set of CPUs stored in the state.
	totalKnownCPUs := tmpDefaultCPUset.Clone()
	tmpCPUSets := []cpuset.CPUSet{}
	for pod := range tmpAssignments {
		for _, cset := range tmpAssignments[pod] {
			tmpCPUSets = append(tmpCPUSets, cset)
		}
	}
	if utilfeature.DefaultFeatureGate.Enabled(features.PodLevelResourceManagers) {
		for _, podAssigments := range s.GetPodCPUAssignments() {
			tmpCPUSets = append(tmpCPUSets, podAssigments.CPUSet)
		}
	}
	totalKnownCPUs = totalKnownCPUs.Union(tmpCPUSets...)
	if !totalKnownCPUs.Equals(allCPUs) {
		return fmt.Errorf("current set of available CPUs %q doesn't match with CPUs in state %q",
			allCPUs.String(), totalKnownCPUs.String())

	}

	return nil
}

// GetAllocatableCPUs returns the total set of CPUs available for allocation.
func (p *staticPolicy) GetAllocatableCPUs(_ state.State) cpuset.CPUSet {
	return p.topology.CPUDetails.CPUs().Difference(p.reservedCPUs)
}

// GetAvailableCPUs returns the set of unassigned CPUs minus the reserved set.
func (p *staticPolicy) GetAvailableCPUs(s state.State) cpuset.CPUSet {
	return s.GetDefaultCPUSet().Difference(p.reservedCPUs)
}

func (p *staticPolicy) updateCPUsToReuse(pod *v1.Pod, container *v1.Container, cset cpuset.CPUSet) {
	// If pod entries to m.cpusToReuse other than the current pod exist, delete them.
	for podUID := range p.cpusToReuse {
		if podUID != string(pod.UID) {
			delete(p.cpusToReuse, podUID)
		}
	}
	// If no cpuset exists for cpusToReuse by this pod yet, create one.
	if _, ok := p.cpusToReuse[string(pod.UID)]; !ok {
		p.cpusToReuse[string(pod.UID)] = cpuset.New()
	}
	// Check if the container is an init container.
	// If so, add its cpuset to the cpuset of reusable CPUs for any new allocations.
	for _, initContainer := range pod.Spec.InitContainers {
		if container.Name == initContainer.Name {
			if podutil.IsRestartableInitContainer(&initContainer) {
				// If the container is a restartable init container, we should not
				// reuse its cpuset, as a restartable init container can run with
				// regular containers.
				break
			}
			p.cpusToReuse[string(pod.UID)] = p.cpusToReuse[string(pod.UID)].Union(cset)
			return
		}
	}
	// Otherwise it is an app container.
	// Remove its cpuset from the cpuset of reusable CPUs for any new allocations.
	p.cpusToReuse[string(pod.UID)] = p.cpusToReuse[string(pod.UID)].Difference(cset)
}

// validatePodScopeResources checks for the "empty shared pool" scenario. This occurs
// when the sum of exclusive container CPU requests consumes the entire pod-level
// budget, leaving no CPUs for containers that require a shared pool. Such a
// configuration is invalid because it would lead to containers in the shared
// pool having an empty cpuset, causing them to run on the node's shared pool
// and breaking NUMA affinity.
func (p *staticPolicy) validatePodScopeResources(logger klog.Logger, pod *v1.Pod) error {
	podTotalCPUs := p.podGuaranteedCPUs(logger, pod)

	hasSharedLongRunningContainers := false
	// Sum CPU requests for all containers that run for the full pod lifetime
	// (main containers and restartable init containers) to determine the
	// total exclusive CPU usage that might impact the shared pool.
	sumOfLongRunningExclusiveCPUs := 0

	// Check for empty shared pool for standard init containers.
	for _, container := range pod.Spec.InitContainers {
		guaranteedCPUs := p.guaranteedCPUs(logger, pod, &container)

		if !podutil.IsRestartableInitContainer(&container) {
			if guaranteedCPUs == 0 && sumOfLongRunningExclusiveCPUs >= podTotalCPUs {
				// This check ensures that if there are any standard init containers that need a
				// shared pool, that pool is not empty. An empty pool would occur if the pod
				// budget is fully consumed by sidecars.
				return fmt.Errorf("pod rejected, pod has shared init containers but no cpus available for them")
			}
		} else {
			// If there are restartable init containers, keep track for the empty shared pool check.
			if guaranteedCPUs == 0 {
				hasSharedLongRunningContainers = true
			} else {
				sumOfLongRunningExclusiveCPUs += guaranteedCPUs
			}
		}
	}

	// Check for empty shared pool for concurrently running containers (app and restartable init containers).
	for _, container := range pod.Spec.Containers {
		guaranteedCPUs := p.guaranteedCPUs(logger, pod, &container)

		if guaranteedCPUs == 0 {
			hasSharedLongRunningContainers = true
		} else {
			sumOfLongRunningExclusiveCPUs += guaranteedCPUs
		}
	}

	// This check ensures that if there are any standard containers that need a shared
	// pool, that pool is not empty. An empty pool would occur if the pod budget is
	// fully consumed by sidecars and main containers with exclusive resources.
	if hasSharedLongRunningContainers && sumOfLongRunningExclusiveCPUs >= podTotalCPUs {
		return fmt.Errorf("pod rejected, sum of exclusive container cpu requests equals pod budget, leaving no cpus for shared containers")
	}

	return nil
}

// This function is the entry point for pod-level resource allocation.
// It's called once per pod by the Topology Manager's pod-scope admit handler.
// The logic here allocates a single "bubble" of CPUs for the entire pod
// and then partitions that bubble among the containers.
func (p *staticPolicy) AllocatePod(logger klog.Logger, s state.State, pod *v1.Pod, operation lifecycle.Operation) (rerr error) {
	logger = klog.LoggerWithValues(logger, "pod", klog.KObj(pod), "podUID", pod.UID, "operation", operation)
	logger.V(4).Info("AllocatePod called for pod-level managed pod")

	// Static policy supports only Add pod-level resource allocation operation.
	switch operation {
	case lifecycle.AddOperation:
		return p.allocatePodForAdd(logger, s, pod)
	default:
		logger.V(2).Info("CPU Manager pod-level resource allocation skipped, operation not supported by the static CPU manager policy")
		return nil
	}
}

func (p *staticPolicy) allocatePodForAdd(logger klog.Logger, s state.State, pod *v1.Pod) (rerr error) {
	podUID := string(pod.UID)
	// 1. Calculate the total number of CPUs required for the pod, considering init container reuse.
	totalPodCPUs := p.podGuaranteedCPUs(logger, pod)
	if totalPodCPUs == 0 {
		// pod belongs in the shared pool (nothing to do; use default cpuset)
		return nil
	}
	logger.V(4).Info("Calculated total pod CPUs", "totalCPUs", totalPodCPUs)

	defer func() {
		if rerr != nil {
			metrics.CPUManagerPinningErrorsTotal.Inc()
			metrics.ResourceManagerAllocationErrorsTotal.WithLabelValues(metrics.ResourceManagerCPU, metrics.ResourceManagerPod).Inc()
		}
	}()

	// Checking the checkpoint state before any validation means that existing
	// allocations are preserved even if they violate the current policy: after
	// a kubelet restart the pod must keep the exact same CPUs it had before.
	// This mirrors the container-scope behavior (see allocateForAdd).
	if podCPUSet, ok := s.GetPodCPUSet(podUID); ok && !podCPUSet.IsEmpty() {
		switch podAllocationStaleness(s, pod, podCPUSet) {
		case notStale:
			logger.V(4).Info("Static policy: pod-level CPU set already present in state, restoring", "podCPUSet", podCPUSet)
			return p.restorePodAllocation(logger, s, pod, podCPUSet)
		case staleOverlap:
			// The pod-level CPU set overlaps the default CPU set: the kubelet
			// stopped in the middle of an interrupted release (see the failure
			// path of restorePodAllocation and the pod-level branch of
			// RemoveContainer), after the CPUs went back to the default CPU
			// set but before the pod-level entry was dropped. Restoring the
			// entry would hand out CPUs which are also in the shared pool, so
			// complete the release instead and allocate from scratch.
			logger.V(4).Info("Static policy: dropping the stale pod-level CPU set overlapping the default CPU set",
				"podCPUSet", podCPUSet, "defaultCPUSet", s.GetDefaultCPUSet(), "overlap", podCPUSet.Intersection(s.GetDefaultCPUSet()))
			s.DeletePod(podUID)
			p.updateMetricsFromState(logger, s)
		case staleNonPrefix:
			// The allocation paths write the container assignments in spec
			// order, one checkpoint write at a time, so the assignments of a
			// partially admitted pod always cover a prefix of its containers.
			// Any other shape is a leftover of the interrupted cleanup of a
			// previous, already terminated instance of the pod:
			// removeStaleState deletes the assignments of an inactive pod in
			// no particular order, and a pod re-created with the same UID
			// (e.g. a static pod re-created from an identical manifest) can
			// then be re-admitted over such leftovers. No container is running
			// with those CPUs anymore, so release everything and allocate from
			// scratch.
			logger.V(4).Info("Static policy: releasing the stale pod-level allocation, the restored container assignments do not form a prefix of the pod spec", "podCPUSet", podCPUSet)
			p.releasePodAllocation(logger, s, podUID, podCPUSet)
		default:
			// Unknown staleness kind: treat the allocation as stale and
			// release it. Falling back to restoring an allocation which was
			// not explicitly classified as restorable could hand out CPUs
			// which are no longer exclusively owned by the pod.
			logger.Info("Static policy: releasing the pod-level allocation, unknown staleness classification", "podCPUSet", podCPUSet)
			p.releasePodAllocation(logger, s, podUID, podCPUSet)
		}
	}

	// 2. Validate for the "empty shared pool" case.
	// Even though this is checked during hint generation, we must re-evaluate it here.
	// If the Topology Manager is running with the "best-effort" or "none" policies,
	// it will still admit the pod even if GetPodTopologyHints returns an empty hint list.
	// This ensures we explicitly reject the pod during allocation to prevent Kubelet
	// from attempting to create invalid cgroups (e.g., an empty cpuset.cpus) for shared containers.
	if err := p.validatePodScopeResources(logger, pod); err != nil {
		return admission.NewEmptyPodSharedPoolError(err)
	}

	// 3. Enforce SMT alignment policy if FullPhysicalCPUsOnly is enabled.
	if err := p.enforceSMTAlignment(s, totalPodCPUs, 0, cpuset.New(), lifecycle.AddOperation); err != nil {
		return err
	}

	// 4. Allocate the entire CPU "bubble" for the pod using the hint from the Topology Manager.
	firstContainerName := pod.Spec.Containers[0].Name
	if len(pod.Spec.InitContainers) > 0 {
		firstContainerName = pod.Spec.InitContainers[0].Name
	}
	hint := p.affinity.GetAffinity(logger, podUID, firstContainerName)
	numaHintCount := 0
	if hint.NUMANodeAffinity != nil {
		numaHintCount = hint.NUMANodeAffinity.Count()
	}
	podAllocation, err := p.allocateCPUs(logger, s, totalPodCPUs, hint.NUMANodeAffinity, cpuset.New())
	if err != nil {
		logger.Error(err, "Unable to allocate CPUs for pod", "totalPodCPUs", totalPodCPUs)
		return err
	}
	logger.V(4).Info("Allocated pod-level CPU bubble", "allocation", podAllocation.CPUs)

	// Store the pod-level allocation in the state.
	s.SetPodCPUSet(podUID, podAllocation.CPUs)

	// Update metrics after the pod-level allocation is set, as metrics recalculation requires it.
	p.updateMetricsOnAllocate(logger, s, podAllocation)

	// From this point on the pod owns the whole bubble: if the partitioning
	// below fails, every CPU taken from the default CPU set must go back to
	// it, or the CPUs would leak out of the shared pool with no pod able to
	// ever use them again.
	defer func() {
		if rerr == nil {
			return
		}
		p.releasePodAllocation(logger, s, podUID, podAllocation.CPUs)
		logger.Error(rerr, "Incomplete pod-level CPU allocation rolled back, released pod CPUs", "podCPUSet", podAllocation.CPUs)
	}()

	// 5. Partition the pod's allocation, handling init container CPU reuse correctly.
	result, err := p.partitionPodCPUs(logger, pod, podAllocation.CPUs, nil, numaHintCount)
	if err != nil {
		return err
	}
	logger.V(4).Info("Partitioned pod-level CPU allocation", "exclusiveCPUs", podCPUAllocationToString(result.exclusiveCPUs), "podSharedPool", result.podSharedPool)

	// 6. Save all container assignments to the state.
	p.savePodContainerAssignments(s, podUID, pod, result, nil)

	return nil
}

// podPartitionResult holds the output of partitioning a pod-level CPU set
// among the pod's containers.
type podPartitionResult struct {
	// exclusiveCPUs maps each container name with exclusive CPUs to its CPU set.
	exclusiveCPUs map[string]cpuset.CPUSet
	// podSharedPool is the set of CPUs available to containers that don't have
	// an exclusive allocation.
	podSharedPool cpuset.CPUSet
	// missing is the number of containers whose assignment was not found in the
	// restored map and had to be freshly allocated.
	missing int
}

// partitionPodCPUs partitions the given pod-level CPU set among the pod's
// containers, mirroring the logic used by allocatePodForAdd.
//
// If restored is non-nil (restorePodAllocation path), each container's
// assignment is first looked up in restored: if present, the checkpointed
// CPU set is reused as-is; otherwise it is freshly allocated from the
// pod-level CPU set with takeByTopology. The caller must guarantee that
// restored assignments form a prefix of the pod's containers in spec order
// (see assignmentsFormSpecPrefix), so that pinning and allocating in spec
// order can never hand a restored CPU to a missing container.
//
// If restored is nil (allocatePodForAdd path), every container's assignment
// is freshly allocated.
func (p *staticPolicy) partitionPodCPUs(logger klog.Logger, pod *v1.Pod, podCPUSet cpuset.CPUSet, restored map[string]cpuset.CPUSet, numaHintCount int) (*podPartitionResult, error) {
	exclusiveCPUs := make(map[string]cpuset.CPUSet)
	sidecarCPUs := cpuset.New()
	missing := 0

	// isRestore is true when we are restoring from a checkpoint.
	isRestore := restored != nil

	// First, iterate through all init containers and allocate their CPUs from the initial pod bubble.
	for _, c := range pod.Spec.InitContainers {
		if numCPUs := p.guaranteedCPUs(logger, pod, &c); numCPUs > 0 {
			metrics.CPUManagerPinningRequestsTotal.Inc()
			cset, ok := restored[c.Name]
			if !ok {
				// The pool available for this init container is the entire pod
				// allocation minus what's already taken by sidecars. Exclusive
				// CPUs of app containers are not excluded on purpose: regular
				// init containers run before app containers, so they can share
				// the same CPUs. Every restored sidecar is already accounted in
				// sidecarCPUs: the restored assignments form a prefix of the
				// spec order, so no container after this missing one is
				// restored.
				var err error
				cset, err = p.takeByTopology(logger, podCPUSet.Difference(sidecarCPUs), numCPUs, numaHintCount)
				if err != nil {
					return nil, err
				}
				missing++
				metrics.ResourceManagerContainerAssignments.WithLabelValues(metrics.ResourceManagerCPU, metrics.ResourceManagerExclusivePod).Inc()
				if isRestore {
					logger.V(4).Info("Allocated CPUs for init container missing from the restored state", "containerName", c.Name, "cpus", cset)
				}
			}
			exclusiveCPUs[c.Name] = cset

			// If it's a restartable sidecar, its CPUs are permanently consumed.
			if podutil.IsRestartableInitContainer(&c) {
				sidecarCPUs = sidecarCPUs.Union(cset)
			}
			continue
		}

		// Restartable init containers without exclusive CPUs use the pod shared
		// pool, assigned in the final loop in savePodContainerAssignments.
		if podutil.IsRestartableInitContainer(&c) {
			if _, ok := restored[c.Name]; !ok {
				missing++
			}
			continue
		}

		// Non-restartable init containers have access to the whole pod-level
		// CPU set minus the sidecar exclusive CPUs known up to this point.
		if cset, ok := restored[c.Name]; ok {
			exclusiveCPUs[c.Name] = cset
		} else {
			exclusiveCPUs[c.Name] = podCPUSet.Difference(sidecarCPUs)
			missing++
			metrics.ResourceManagerContainerAssignments.WithLabelValues(metrics.ResourceManagerCPU, metrics.ResourceManagerSharedPod).Inc()
		}
	}

	// The pool app containers draw their exclusive CPUs from: the whole
	// pod-level CPU set minus the sidecar CPUs. Exclusive CPUs of regular init
	// containers are deliberately not excluded: app containers reuse them,
	// exactly like in allocatePodForAdd. Restored assignments always precede
	// the missing ones (prefix), so pinning and allocating in spec order can
	// never hand a restored CPU to a missing container.
	podSharedPool := podCPUSet.Difference(sidecarCPUs)

	// Second, iterate through regular containers, allocating from the remaining pool.
	for _, c := range pod.Spec.Containers {
		numCPUs := p.guaranteedCPUs(logger, pod, &c)
		if numCPUs == 0 {
			// Shared pod pool consumer, assigned in the final loop in savePodContainerAssignments.
			if _, ok := restored[c.Name]; !ok {
				missing++
			}
			continue
		}
		metrics.CPUManagerPinningRequestsTotal.Inc()
		if cset, ok := restored[c.Name]; ok {
			exclusiveCPUs[c.Name] = cset
			podSharedPool = podSharedPool.Difference(cset)
			continue
		}
		cset, err := p.takeByTopology(logger, podSharedPool, numCPUs, numaHintCount)
		if err != nil {
			return nil, err
		}
		missing++
		metrics.ResourceManagerContainerAssignments.WithLabelValues(metrics.ResourceManagerCPU, metrics.ResourceManagerExclusivePod).Inc()
		if isRestore {
			logger.V(4).Info("Allocated CPUs for app container missing from the restored state", "containerName", c.Name, "cpus", cset)
		}
		exclusiveCPUs[c.Name] = cset
		podSharedPool = podSharedPool.Difference(cset)
	}

	return &podPartitionResult{
		exclusiveCPUs: exclusiveCPUs,
		podSharedPool: podSharedPool,
		missing:       missing,
	}, nil
}

// savePodContainerAssignments writes all container assignments to the state.
// Containers with exclusive CPUs get their exclusive set; all others get the
// pod shared pool.
//
// If restored is non-nil (restorePodAllocation path), metrics are only
// incremented for containers that were not present in the checkpoint (the
// freshly allocated ones). If restored is nil (allocatePodForAdd path),
// metrics are incremented for every container.
func (p *staticPolicy) savePodContainerAssignments(s state.State, podUID string, pod *v1.Pod, result *podPartitionResult, restored map[string]cpuset.CPUSet) {
	for c := range podutil.ContainerIter(&pod.Spec, podutil.InitContainers|podutil.Containers) {
		if cset, isExclusive := result.exclusiveCPUs[c.Name]; isExclusive {
			s.SetCPUSet(podUID, c.Name, cset)
		} else {
			s.SetCPUSet(podUID, c.Name, result.podSharedPool)
			if _, ok := restored[c.Name]; !ok {
				metrics.ResourceManagerContainerAssignments.WithLabelValues(metrics.ResourceManagerCPU, metrics.ResourceManagerSharedPod).Inc()
			}
		}

		if _, ok := restored[c.Name]; !ok {
			metrics.ResourceManagerAllocationsTotal.WithLabelValues(metrics.ResourceManagerCPU, metrics.ResourceManagerPod).Inc()
		}
	}
}

// restorePodAllocation completes the CPU allocation of a pod whose pod-level
// CPU set is already present in the state, restored from the checkpoint file
// (e.g. when the pod is re-admitted after a kubelet restart).
//
// All the container assignments found in the state are preserved exactly as
// they were checkpointed and are never re-allocated. Only the assignments
// which are missing (because the kubelet stopped after checkpointing the
// pod-level CPU set but before checkpointing all the container assignments)
// are computed here, carving the CPUs out of the restored pod-level CPU set
// with the same partitioning logic used by allocatePodForAdd.
//
// The restored assignments are guaranteed by the caller to form a prefix of
// the pod's containers in spec order (see assignmentsFormSpecPrefix): once a
// container is missing, everything after it is missing too. The partitioning
// below relies on this: pinning and allocating in spec order can never hand
// a restored CPU to a missing container.
//
// If a missing assignment cannot be satisfied, all the resources held by the
// pod are released back to the default CPU set and a regular allocation error
// is returned, so the pod admission fails and no CPU is leaked: the union of
// the default CPU set and of all the pod-level CPU sets keeps covering all
// the CPUs.
func (p *staticPolicy) restorePodAllocation(logger klog.Logger, s state.State, pod *v1.Pod, podCPUSet cpuset.CPUSet) (rerr error) {
	podUID := string(pod.UID)
	restored := s.GetCPUAssignments()[podUID]

	defer func() {
		if rerr == nil {
			return
		}
		// The pod cannot be admitted. Release everything it holds so no CPU
		// is leaked.
		p.releasePodAllocation(logger, s, podUID, podCPUSet)
		logger.Error(rerr, "Unable to complete restored pod-level CPU allocation, released pod CPUs", "podCPUSet", podCPUSet)
	}()

	// Acquire hints for whole pod - same as during regular pod allocation.
	firstContainerName := pod.Spec.Containers[0].Name
	if len(pod.Spec.InitContainers) > 0 {
		firstContainerName = pod.Spec.InitContainers[0].Name
	}
	hint := p.affinity.GetAffinity(logger, podUID, firstContainerName)
	numaHintCount := 0
	if hint.NUMANodeAffinity != nil {
		numaHintCount = hint.NUMANodeAffinity.Count()
	}
	// Re-partition the pod-level CPU set mirroring allocatePodForAdd, pinning
	// the assignments restored from the checkpoint.
	result, err := p.partitionPodCPUs(logger, pod, podCPUSet, restored, numaHintCount)
	if err != nil {
		return err
	}

	if result.missing == 0 {
		// The full allocation was restored from the checkpoint, nothing to update.
		logger.V(2).Info("Pod-level CPU allocation fully restored from checkpoint", "podCPUSet", podCPUSet)
		return nil
	}

	logger.V(4).Info("Completed partially restored pod-level CPU allocation", "exclusiveCPUs", podCPUAllocationToString(result.exclusiveCPUs), "podSharedPool", result.podSharedPool)

	// Save the assignments of all containers to the state. Restored assignments
	// are written back unchanged; containers without exclusive CPUs get the
	// recomputed pod shared pool, which accounts for the newly allocated CPUs.
	p.savePodContainerAssignments(s, podUID, pod, result, restored)
	p.updateMetricsFromState(logger, s)

	return nil
}

// staleKind classifies the state of a pod-level CPU set found in the
// checkpoint during (re-)admission.
type staleKind int

const (
	// notStale means the pod-level CPU set is valid and should be restored.
	notStale staleKind = iota
	// staleOverlap means the pod-level CPU set overlaps the default CPU set:
	// an interrupted release left the CPUs in the shared pool but did not drop
	// the pod-level entry.
	staleOverlap
	// staleNonPrefix means the container assignments do not form a prefix of
	// the pod spec: leftovers of an interrupted cleanup of a previous pod
	// instance.
	staleNonPrefix
)

// podAllocationStaleness classifies a pod-level CPU set found in the state
// during (re-)admission. It is shared by allocatePodForAdd (which cleans up
// stale state before allocating) and getPodTopologyHintsForAdd (which must
// avoid regenerating hints from a pod CPU set that allocatePodForAdd will
// later classify as stale, or the Topology Manager could reject the pod
// before the cleanup runs).
func podAllocationStaleness(s state.State, pod *v1.Pod, podCPUSet cpuset.CPUSet) staleKind {
	if overlap := podCPUSet.Intersection(s.GetDefaultCPUSet()); !overlap.IsEmpty() {
		return staleOverlap
	}
	if !assignmentsFormSpecPrefix(pod, s.GetCPUAssignments()[string(pod.UID)]) {
		return staleNonPrefix
	}
	return notStale
}

// assignmentsFormSpecPrefix reports whether the container assignments cover a
// prefix of the pod's containers in spec order (init containers first, then
// app containers) and contain no container unknown to the pod. The allocation
// paths write the assignments in this exact order, one checkpoint write at a
// time, so the assignments of a partially admitted pod always form such a
// prefix; any other shape is a leftover of an interrupted cleanup.
func assignmentsFormSpecPrefix(pod *v1.Pod, assignments map[string]cpuset.CPUSet) bool {
	matched := 0
	missingSeen := false
	for c := range podutil.ContainerIter(&pod.Spec, podutil.InitContainers|podutil.Containers) {
		if _, ok := assignments[c.Name]; !ok {
			missingSeen = true
			continue
		}
		if missingSeen {
			return false
		}
		matched++
	}
	return matched == len(assignments)
}

// releasePodAllocation releases every CPU resource the pod holds in the
// state: the container assignments are dropped and the whole pod-level CPU
// set goes back to the default CPU set. The default CPU set is updated before
// the pod-level entry is removed: every mutation is a separate checkpoint
// write, and each intermediate state must keep all the CPUs accounted for, or
// validateState would refuse to start the policy after a crash between the
// writes.
func (p *staticPolicy) releasePodAllocation(logger klog.Logger, s state.State, podUID string, podCPUSet cpuset.CPUSet) {
	for containerName := range s.GetCPUAssignments()[podUID] {
		s.Delete(podUID, containerName)
	}
	s.SetDefaultCPUSet(s.GetDefaultCPUSet().Union(podCPUSet))
	s.DeletePod(podUID)
	p.updateMetricsFromState(logger, s)
}

func podCPUAllocationToString(alloc map[string]cpuset.CPUSet) string {
	if len(alloc) == 0 {
		return ""
	}
	var sb strings.Builder
	for name, cset := range alloc {
		fmt.Fprintf(&sb, ",%s={%s}", name, cset)
	}
	// if we gone so far, it means we have at least 1 alloc, so the cut is safe
	repr := sb.String()[1:]
	return "<" + repr + ">"
}

// enforceSMTAlignment checks that numCPUs can be allocated as full physical cores. On resize,
// currentlyAssignedCPUs is the number of CPUs the container has already, and reusableCPUs are the
// other CPUs it can take over from its pod, e.g. the CPUs of terminated init containers.
func (p *staticPolicy) enforceSMTAlignment(s state.State, numCPUs int, currentlyAssignedCPUs int, reusableCPUs cpuset.CPUSet, operation lifecycle.Operation) error {
	if !p.options.FullPhysicalCPUsOnly {
		return nil
	}

	if (numCPUs % p.cpuGroupSize) != 0 {
		// Since CPU Manager has been enabled requesting strict SMT alignment, it means a guaranteed pod can only be admitted
		// if the CPU requested is a multiple of the number of virtual cpus per physical cores.
		// In case CPU request is not a multiple of the number of virtual cpus per physical cores the Pod will be put
		// in Failed state, with SMTAlignmentError as reason. Since the allocation happens in terms of physical cores
		// and the scheduler is responsible for ensuring that the workload goes to a node that has enough CPUs,
		// the pod would be placed on a node where there are enough physical cores available to be allocated.
		// Just like the behaviour in case of static policy, takeByTopology will try to first allocate CPUs from the same socket
		// and only in case the request cannot be sattisfied on a single socket, CPU allocation is done for a workload to occupy all
		// CPUs on a physical core. Allocation of individual threads would never have to occur.
		return SMTAlignmentError{
			RequestedCPUs:        numCPUs,
			CpusPerCore:          p.cpuGroupSize,
			CausedByPhysicalCPUs: false,
			CausedByResize:       operation == lifecycle.UpdateOperation,
		}
	}

	availablePhysicalCPUs := s.GetDefaultCPUSet().Union(reusableCPUs).Difference(p.reservedPhysicalCPUs).Size() + currentlyAssignedCPUs

	// It's legal to reserve CPUs which are not core siblings. In this case the CPU allocator can descend to single cores
	// when picking CPUs. This will void the guarantee of FullPhysicalCPUsOnly. To prevent this, we need to additionally consider
	// all the core siblings of the reserved CPUs as unavailable when computing the free CPUs, before to start the actual allocation.
	// This way, by construction all possible CPUs allocation whose number is multiple of the SMT level are now correct again.
	if numCPUs > availablePhysicalCPUs {
		return SMTAlignmentError{
			RequestedCPUs:         numCPUs,
			CpusPerCore:           p.cpuGroupSize,
			AvailablePhysicalCPUs: availablePhysicalCPUs,
			CausedByPhysicalCPUs:  true,
			CausedByResize:        operation == lifecycle.UpdateOperation,
		}
	}
	return nil
}

func (p *staticPolicy) Allocate(logger klog.Logger, s state.State, pod *v1.Pod, container *v1.Container, operation lifecycle.Operation) (rerr error) {
	logger = klog.LoggerWithValues(logger, "pod", klog.KObj(pod), "podUID", pod.UID, "containerName", container.Name, "operation", operation)
	logger.Info("Allocate start") // V=0 for backward compatibility
	defer logger.V(2).Info("Allocate end")

	switch operation {
	case lifecycle.AddOperation:
		return p.allocateForAdd(logger, s, pod, container)
	case lifecycle.UpdateOperation:
		return p.allocateForResize(logger, s, pod, container, operation)
	default:
		logger.V(2).Info("CPU Manager container-level resource allocation skipped, operation not supported by the static CPU manager policy")
		return nil
	}
}

func (p *staticPolicy) allocateForAdd(logger klog.Logger, s state.State, pod *v1.Pod, container *v1.Container) (rerr error) {
	numCPUs := p.guaranteedCPUs(logger, pod, container)
	if numCPUs == 0 {
		// container belongs in the shared pool (nothing to do; use default cpuset)
		return nil
	}

	if (!utilfeature.DefaultFeatureGate.Enabled(features.PodLevelResourceManagers) || !utilfeature.DefaultFeatureGate.Enabled(features.PodLevelResources)) && resourcehelper.IsPodLevelResourcesSet(pod) {
		logger.V(2).Info("CPU Manager allocation skipped, pod is using pod-level resources but the PodLevelResourceManagers feature gate is not enabled", "pod", klog.KObj(pod), "podUID", pod.UID)
		return nil
	}

	// container belongs in an exclusively allocated pool
	metrics.CPUManagerPinningRequestsTotal.Inc()
	defer func() {
		if rerr != nil {
			metrics.CPUManagerPinningErrorsTotal.Inc()
			metrics.ResourceManagerAllocationErrorsTotal.WithLabelValues(metrics.ResourceManagerCPU, metrics.ResourceManagerNode).Inc()
			if p.options.FullPhysicalCPUsOnly {
				metrics.ContainerAlignedComputeResourcesFailure.WithLabelValues(metrics.AlignScopeContainer, metrics.AlignedPhysicalCPU).Inc()
			}
			return
		}
		// TODO: move in updateMetricsOnAllocate
		if p.options.FullPhysicalCPUsOnly {
			// increment only if we know we allocate aligned resources
			metrics.ContainerAlignedComputeResources.WithLabelValues(metrics.AlignScopeContainer, metrics.AlignedPhysicalCPU).Inc()
		}
	}()

	// Checking the checkpoint state before SMT alignment validation means that
	// existing allocations are preserved even if they violate the current policy.
	// For example, if kubelet previously ran with full-pcpus-only=false and is
	// restarted with full-pcpus-only=true, checkpointed allocations that don't
	// satisfy SMT alignment are accepted to avoid disrupting running workloads.
	if cset, ok := s.GetCPUSet(string(pod.UID), container.Name); ok {
		if cset.Size() != numCPUs && utilfeature.DefaultFeatureGate.Enabled(features.InPlacePodVerticalScalingExclusiveCPUs) {
			// The pod is admitted again, for example after a kubelet restart,
			// with allocated resources that differ from its CPU assignment: a
			// resize was admitted, but its CPU assignment was not changed.
			// Handle it as a resize, which aligns the assignment if possible;
			// see resizeTransaction for when it may not be possible.
			// Without InPlacePodVerticalScalingExclusiveCPUs the assignment is
			// kept, as any other assignment present in the state.
			logger.Info("Static policy: container already present in state with a different number of CPUs, resizing", "cpuset", cset, "requestedSize", numCPUs)
			if err := p.allocateForResize(logger, s, pod, container, lifecycle.AddOperation); err != nil {
				return err
			}
			// The resize may have changed the CPU set of the container.
			cset, _ = s.GetCPUSet(string(pod.UID), container.Name)
		} else {
			logger.Info("Static policy: container already present in state, skipping")
		}
		p.updateCPUsToReuse(pod, container, cset)
		return nil
	}

	if err := p.enforceSMTAlignment(s, numCPUs, 0, cpuset.New(), lifecycle.AddOperation); err != nil {
		return err
	}

	// Call Topology Manager to get the aligned socket affinity across all hint providers.
	hint := p.affinity.GetAffinity(logger, string(pod.UID), container.Name)
	logger.Info("Topology Affinity", "affinity", hint)

	// Allocate CPUs according to the NUMA affinity contained in the hint.
	cpuAllocation, err := p.allocateCPUs(logger, s, numCPUs, hint.NUMANodeAffinity, p.cpusToReuse[string(pod.UID)])
	if err != nil {
		logger.Error(err, "Unable to allocate CPUs", "numCPUs", numCPUs)
		return err
	}

	s.SetCPUSet(string(pod.UID), container.Name, cpuAllocation.CPUs)
	p.updateCPUsToReuse(pod, container, cpuAllocation.CPUs)
	p.updateMetricsOnAllocate(logger, s, cpuAllocation)
	metrics.ResourceManagerAllocationsTotal.WithLabelValues(metrics.ResourceManagerCPU, metrics.ResourceManagerNode).Inc()
	metrics.ResourceManagerContainerAssignments.WithLabelValues(metrics.ResourceManagerCPU, metrics.ResourceManagerExclusiveNode).Inc()

	logger.V(4).Info("Allocated exclusive CPUs for Add", "cpuset", cpuAllocation.CPUs.String())
	return nil
}

// allocateForResize changes the exclusive CPUs of a container to its allocated
// resources. The operation tells who calls it:
//   - lifecycle.UpdateOperation: the admission of a resize, on its scratch state.
//     The metrics derived from the result are published once the resize is
//     committed, see ResizeCommitted;
//   - lifecycle.AddOperation: allocateForAdd, for a pod admitted again with a
//     resize that was not applied, on the state. allocateForAdd counts the
//     attempt, so only the metrics derived from the result are published here.
func (p *staticPolicy) allocateForResize(logger klog.Logger, s state.State, pod *v1.Pod, container *v1.Container, operation lifecycle.Operation) (rerr error) {
	logger = klog.LoggerWithValues(logger, "podUID", pod.UID, "containerName", container.Name)

	resizeFeasibility := p.checkResizeFeasibility(logger, s, pod, container)
	if resizeFeasibility.err != nil {
		logger.Error(resizeFeasibility.err, "Static policy: Infeasible to resize allocated CPUs")
		return resizeFeasibility.err
	}
	if resizeFeasibility.skipResize {
		return nil
	}
	// The exclusive CPUs of the container do not change, e.g. only memory is
	// resized or another container of the pod is. The topology manager calls
	// Allocate for every container on every resize attempt, so return before
	// touching the counters: they track allocations, not admission attempts.
	if resizeFeasibility.requestedCPUsByPodContainer == resizeFeasibility.cpusInUseByPodContainer.Size() {
		logger.V(4).Info("Static policy: exclusive CPUs unchanged, skipping resize allocation", "cpuset", resizeFeasibility.cpusInUseByPodContainer.String())
		return nil
	}

	// container belongs in an exclusively allocated pool
	if operation == lifecycle.UpdateOperation {
		metrics.CPUManagerPinningRequestsTotal.Inc()
		defer func() {
			if rerr != nil {
				metrics.CPUManagerPinningErrorsTotal.Inc()
				metrics.ResourceManagerAllocationErrorsTotal.WithLabelValues(metrics.ResourceManagerCPU, metrics.ResourceManagerNode).Inc()
				if p.options.FullPhysicalCPUsOnly {
					metrics.ContainerAlignedComputeResourcesFailure.WithLabelValues(metrics.AlignScopeContainer, metrics.AlignedPhysicalCPU).Inc()
				}
			}
		}()
	}

	// Get a list of reusable CPUs (e.g. CPUs reused from initContainers). It may include CPUs
	// the container has already, which the SMT alignment check counts separately.
	reusableCPUs := getReusableCPUsForResizeByPodContainer(s, pod, container)
	if err := p.enforceSMTAlignment(s, resizeFeasibility.requestedCPUsByPodContainer, resizeFeasibility.cpusInUseByPodContainer.Size(), reusableCPUs.Difference(resizeFeasibility.cpusInUseByPodContainer), operation); err != nil {
		return err
	}
	logger.V(4).Info("Static policy: container already present in state, attempting InPlacePodVerticalScaling")
	// Call Topology Manager to get the aligned socket affinity across all hint providers.
	hint := p.affinity.GetAffinity(logger, string(pod.UID), container.Name)
	logger.Info("Topology Affinity", "affinity", hint)
	// Attempt new allocation ( reusing allocated CPUs ) according to the NUMA affinity contained in the hint
	// Since NUMA affinity container in the hint is unmutable already allocated CPUs pass the criteria
	newallocatedcpuset, witherr := p.allocateCPUsForResize(logger, s, resizeFeasibility.requestedCPUsByPodContainer, hint.NUMANodeAffinity, reusableCPUs, resizeFeasibility.cpusInUseByPodContainer, resizeFeasibility.baselineCPUs)
	if witherr != nil {
		err := resizeCPUAllocationError{
			PodUID:        string(pod.UID),
			ContainerName: container.Name,
			TopologyError: witherr.Error(),
		}
		return err
	}

	// Update the CPUSet of the container and the shared CPUSet. GetCPUAffinity reads the state
	// without the CPU manager lock, so order the updates to never have a CPU both assigned to
	// the container and in the shared CPUSet.
	if resizeFeasibility.cpusInUseByPodContainer.Size() < newallocatedcpuset.CPUs.Size() {
		// Scale up, remove the CPUs from the shared CPUSet first, as allocateCPUs does.
		s.SetDefaultCPUSet(s.GetDefaultCPUSet().Difference(newallocatedcpuset.CPUs))
		s.SetCPUSet(string(pod.UID), container.Name, newallocatedcpuset.CPUs)
	} else {
		// Scale down. CPUs released may still be assigned to a sibling, e.g. CPUs of a
		// terminated non-restartable init container taken from reusableCPUs on a previous
		// scale up, so keep them out of the shared CPUSet, as RemoveContainer does.
		s.SetCPUSet(string(pod.UID), container.Name, newallocatedcpuset.CPUs)
		cpusToRelease := resizeFeasibility.cpusInUseByPodContainer.Difference(newallocatedcpuset.CPUs).Difference(getAssignedCPUsOfSiblings(s, string(pod.UID), container.Name))
		s.SetDefaultCPUSet(s.GetDefaultCPUSet().Union(cpusToRelease))
	}
	// A resize changes the assignment of a container, but does not add one, so
	// the count of container assignments does not change.
	if operation == lifecycle.AddOperation {
		p.updateMetricsOnAllocate(logger, s, newallocatedcpuset)
		metrics.ResourceManagerAllocationsTotal.WithLabelValues(metrics.ResourceManagerCPU, metrics.ResourceManagerNode).Inc()
	}

	logger.V(4).Info("Allocated exclusive CPUs for resize", "cpuset", newallocatedcpuset.CPUs.String())
	// For an add, s is the live state, and the assignment is committed immediately.
	// For a resize, s is the scratch state of the admission. The CPU manager
	// commits it to the state once every admit handler admitted the pod and
	// the pod allocation is persisted, see CompleteAdmit.
	return nil
}

// ResizeCommitted publishes the metrics of a resize allocated by
// allocateForResize, once the CPU manager committed it to the state.
func (p *staticPolicy) ResizeCommitted(logger klog.Logger, s state.State, pending state.PendingResize) {
	if !utilfeature.DefaultFeatureGate.Enabled(features.InPlacePodVerticalScalingExclusiveCPUs) {
		return
	}

	for containerName, cset := range pending.ContainerCPUSets {
		if cset.IsEmpty() {
			continue
		}
		logger.V(4).Info("Static policy: resize committed", "podUID", pending.PodUID, "containerName", containerName, "cpuset", cset)
		metrics.ResourceManagerAllocationsTotal.WithLabelValues(metrics.ResourceManagerCPU, metrics.ResourceManagerNode).Inc()
		if p.options.FullPhysicalCPUsOnly {
			// allocateForResize enforces the SMT alignment.
			metrics.ContainerAlignedComputeResources.WithLabelValues(metrics.AlignScopeContainer, metrics.AlignedPhysicalCPU).Inc()
		}
		if p.topology.CheckAlignment(cset).UncoreCache {
			metrics.ContainerAlignedComputeResources.WithLabelValues(metrics.AlignScopeContainer, metrics.AlignedUncoreCache).Inc()
		}
	}
	p.updateMetricsFromState(logger, s)
}

// getAssignedCPUsOfSiblings returns assigned cpus of given container's siblings(all containers other than the given container) in the given pod `podUID`.
func getAssignedCPUsOfSiblings(s state.State, podUID string, containerName string) cpuset.CPUSet {
	assignments := s.GetCPUAssignments()
	cset := cpuset.New()
	for name, cpus := range assignments[podUID] {
		if containerName == name {
			continue
		}
		cset = cset.Union(cpus)
	}
	return cset
}

// getReusableCPUsForResizeByContainer returns the CPUs the given container may take over on resize:
// the CPUs of the non-restartable init containers of the pod that run before the container (all of them
// for an app container), minus the CPUs of any other container of the pod.
//
// p.cpusToReuse is not used on resize: it is rebuilt container by container while the topology
// manager admits the pod, and during a resize every container is already allocated, so it still
// holds the CPUs of the containers not visited yet.
func getReusableCPUsForResizeByPodContainer(s state.State, pod *v1.Pod, container *v1.Container) cpuset.CPUSet {
	podUID := string(pod.UID)
	reusable := cpuset.New()
	inUse := cpuset.New()
	runsBefore := true
	for c, containerType := range podutil.ContainerIter(&pod.Spec, podutil.InitContainers|podutil.Containers) {
		if c.Name == container.Name {
			runsBefore = false
			continue
		}
		cset, exists := s.GetCPUSet(podUID, c.Name)
		if !exists {
			continue
		}
		if runsBefore && containerType == podutil.InitContainers && !podutil.IsRestartableInitContainer(c) {
			reusable = reusable.Union(cset)
		} else {
			inUse = inUse.Union(cset)
		}
	}
	return reusable.Difference(inUse)
}

func (p *staticPolicy) RemoveContainer(logger klog.Logger, s state.State, podUID string, containerName string) error {
	logger = klog.LoggerWithValues(logger, "podUID", podUID, "containerName", containerName)
	logger.Info("RemoveContainer start") // backward compatibility
	defer logger.V(4).Info("RemoveContainer start")
	toRelease, ok := s.GetCPUSet(podUID, containerName)
	if !ok {
		return nil
	}
	s.Delete(podUID, containerName)

	// Check if this pod is managed with pod-level CPUs.
	if utilfeature.DefaultFeatureGate.Enabled(features.PodLevelResourceManagers) {
		if podCPUSet, isPodLevel := s.GetPodCPUSet(podUID); isPodLevel {
			// If this was the last container for the pod, then release the entire pod-level CPU set.
			if len(s.GetCPUAssignments()[podUID]) == 0 {
				updatedCPUSets := s.GetDefaultCPUSet().Union(podCPUSet)
				s.SetDefaultCPUSet(updatedCPUSets)
				s.DeletePod(podUID) // Clean up all state for the pod.
				p.updateMetricsFromState(logger, s)
				logger.Info("Released pod-level CPUs", "defaultCPUSet", updatedCPUSets)
			}
			// If other containers still exist, do not release any CPUs yet.
			// The pod-level CPUs will be released when the last container is removed.
			return nil
		}
	}

	cpusInUse := getAssignedCPUsOfSiblings(s, podUID, containerName)
	// Mutate the shared pool, adding released cpus.
	toRelease = toRelease.Difference(cpusInUse)
	updatedCPUs := s.GetDefaultCPUSet().Union(toRelease)
	s.SetDefaultCPUSet(updatedCPUs)
	p.updateMetricsFromState(logger, s)
	logger.Info("RemoveContainer end", "defaultCPUSet", updatedCPUs)
	return nil
}

func (p *staticPolicy) allocateCPUsForResize(logger klog.Logger, s state.State, requestedCPUs int, numaAffinity bitmask.BitMask, reusableCPUs cpuset.CPUSet, currentlyAllocatedCPUs cpuset.CPUSet, baselineCPUs cpuset.CPUSet) (topology.Allocation, error) {
	logger = klog.LoggerWithValues(logger, "requestedCPUs", requestedCPUs, "socket", numaAffinity)
	logger.Info("AllocateCPUs")

	// We don't check if currentlyAllocatedCPUs or baselineCPUs are empty,
	// and if requested CPUs is less than size of baselineCPUs.
	// Those were checked at checkResizeFeasibility function and returned error
	// for pod container using exclusive CPUs, making the resize Infeasible.
	//
	// Set the CPUs that can be allocated and initiate result with CPUs that must be kept:
	// * scale up: available and reusable CPUs can be added, currently allocated CPUs are kept;
	// * scale down: only currently allocated CPUs can be used, baseline CPUs are kept.
	var allocatableCPUs cpuset.CPUSet
	result := topology.EmptyAllocation()
	if requestedCPUs >= currentlyAllocatedCPUs.Size() {
		allocatableCPUs = baselineCPUs.Union(p.GetAvailableCPUs(s)).Union(reusableCPUs).Union(currentlyAllocatedCPUs)
		result.CPUs = currentlyAllocatedCPUs.Clone()
	} else {
		allocatableCPUs = currentlyAllocatedCPUs.Clone()
		result.CPUs = baselineCPUs.Clone()
	}

	// Protect against CPU leaks by failing early
	if !result.CPUs.IsSubsetOf(allocatableCPUs) {
		return topology.EmptyAllocation(), fmt.Errorf("retained CPUs %s are not a subset of allocatable CPUs %s", result.CPUs.String(), allocatableCPUs.String())
	}
	numRetainedCPUs := result.CPUs.Size()
	// If there are aligned CPUs in numaAffinity, attempt to take those first.
	if numaAffinity != nil && requestedCPUs > result.CPUs.Size() {
		alignedCPUs := p.getAlignedCPUs(numaAffinity, allocatableCPUs.Difference(result.CPUs))
		numAlignedToAlloc := min(requestedCPUs-result.CPUs.Size(), alignedCPUs.Size())

		if numAlignedToAlloc > 0 {
			allocatedCPUs, err := p.takeByTopologyForResize(logger, alignedCPUs, result.CPUs.Size()+numAlignedToAlloc, result.CPUs, baselineCPUs, numaAffinity.Count())
			if err != nil {
				return topology.EmptyAllocation(), fmt.Errorf("unable to take %d of %d requested CPUs from NUMA affinity %s (%d CPUs retained): %w",
					numAlignedToAlloc, requestedCPUs, numaAffinity, numRetainedCPUs, err)
			}
			result.CPUs = allocatedCPUs
		}
	}

	if requestedCPUs > result.CPUs.Size() {
		// Get any remaining CPUs from what's leftover after attempting to grab aligned ones.
		remainingCPUs, err := p.takeByTopologyForResize(logger, allocatableCPUs.Difference(result.CPUs), requestedCPUs, result.CPUs, baselineCPUs, 0)
		if err != nil {
			if numaAffinity == nil {
				return topology.EmptyAllocation(), fmt.Errorf("unable to take %d of %d requested CPUs (%d CPUs retained): %w",
					requestedCPUs-result.CPUs.Size(), requestedCPUs, numRetainedCPUs, err)
			}
			return topology.EmptyAllocation(), fmt.Errorf("unable to take remaining %d of %d requested CPUs outside of NUMA affinity %s (%d CPUs retained, %d CPUs taken from NUMA affinity): %w",
				requestedCPUs-result.CPUs.Size(), requestedCPUs, numaAffinity, numRetainedCPUs, result.CPUs.Size()-numRetainedCPUs, err)
		}
		result.CPUs = remainingCPUs
	}

	if requestedCPUs > currentlyAllocatedCPUs.Size() && p.options.StrictCPUReservation && s.GetDefaultCPUSet().Difference(result.CPUs).IsEmpty() {
		// Topology selection can consume the last shared CPU even when init CPUs
		// could be reused instead. Retry with reusable CPUs before rejecting.
		retryCPUs := allocatableCPUs.Difference(currentlyAllocatedCPUs)
		if numaAffinity != nil {
			alignedCPUs := p.getAlignedCPUs(numaAffinity, retryCPUs)
			if alignedCPUs.Size() >= requestedCPUs-currentlyAllocatedCPUs.Size() {
				retryCPUs = alignedCPUs
			}
		}
		reusableCandidates := reusableCPUs.Intersection(retryCPUs)
		if !reusableCandidates.IsEmpty() {
			retryResult := currentlyAllocatedCPUs.Clone()
			numReusedToTake := min(requestedCPUs-retryResult.Size(), reusableCandidates.Size())
			retryResult, err := p.takeByTopologyForResize(logger, reusableCandidates, retryResult.Size()+numReusedToTake, retryResult, baselineCPUs, 0)
			if err != nil {
				return topology.EmptyAllocation(), err
			}
			if requestedCPUs > retryResult.Size() {
				retryResult, err = p.takeByTopologyForResize(logger, retryCPUs.Difference(retryResult), requestedCPUs, retryResult, baselineCPUs, 0)
				if err != nil {
					return topology.EmptyAllocation(), err
				}
			}
			result.CPUs = retryResult
		}
		if s.GetDefaultCPUSet().Difference(result.CPUs).IsEmpty() {
			return topology.EmptyAllocation(), fmt.Errorf("exclusive CPU allocation would empty the shared CPU pool")
		}
	}

	// We don't check if baselineCPUs are empty,
	// This was checked at checkResizeFeasibility function and returned error
	// for pod container using exclusive CPUs, making the resize Infeasible.
	if !baselineCPUs.IsSubsetOf(result.CPUs) {
		return topology.EmptyAllocation(), fmt.Errorf("requested CPUs to be retained %s are not a subset of resulted CPUs %s", baselineCPUs.String(), result.CPUs.String())
	}
	result.Aligned = p.topology.CheckAlignment(result.CPUs)

	logger.Info("AllocateCPUs", "result", result.String())
	return result, nil
}

func (p *staticPolicy) allocateCPUs(logger klog.Logger, s state.State, numCPUs int, numaAffinity bitmask.BitMask, reusableCPUs cpuset.CPUSet) (topology.Allocation, error) {
	logger.Info("AllocateCPUs", "numCPUs", numCPUs, "socket", numaAffinity)

	allocatableCPUs := p.GetAvailableCPUs(s).Union(reusableCPUs)

	// If there are aligned CPUs in numaAffinity, attempt to take those first.
	result := topology.EmptyAllocation()
	if numaAffinity != nil {
		alignedCPUs := p.getAlignedCPUs(numaAffinity, allocatableCPUs)

		numAlignedToAlloc := alignedCPUs.Size()
		if numCPUs < numAlignedToAlloc {
			numAlignedToAlloc = numCPUs
		}

		allocatedCPUs, err := p.takeByTopology(logger, alignedCPUs, numAlignedToAlloc, numaAffinity.Count())
		if err != nil {
			return topology.EmptyAllocation(), err
		}

		result.CPUs = result.CPUs.Union(allocatedCPUs)
	}

	// Get any remaining CPUs from what's leftover after attempting to grab aligned ones.
	remainingCPUs, err := p.takeByTopology(logger, allocatableCPUs.Difference(result.CPUs), numCPUs-result.CPUs.Size(), 0)
	if err != nil {
		return topology.EmptyAllocation(), err
	}
	result.CPUs = result.CPUs.Union(remainingCPUs)
	result.Aligned = p.topology.CheckAlignment(result.CPUs)

	updatedDefaultCPUSet := s.GetDefaultCPUSet().Difference(result.CPUs)
	if p.options.StrictCPUReservation && updatedDefaultCPUSet.IsEmpty() {
		// Topology selection can consume the last shared CPU even when init CPUs
		// could be reused instead. Retry with reusable CPUs before rejecting.
		retryCPUs := allocatableCPUs
		if numaAffinity != nil {
			alignedCPUs := p.getAlignedCPUs(numaAffinity, allocatableCPUs)
			if alignedCPUs.Size() >= numCPUs {
				retryCPUs = alignedCPUs
			}
		}
		reusableCPUs = reusableCPUs.Intersection(retryCPUs)
		reusedCPUs, err := p.takeByTopology(logger, reusableCPUs, min(numCPUs, reusableCPUs.Size()), 0)
		if err != nil {
			return topology.EmptyAllocation(), err
		}
		remainingCPUs, err := p.takeByTopology(logger, retryCPUs.Difference(reusedCPUs), numCPUs-reusedCPUs.Size(), 0)
		if err != nil {
			return topology.EmptyAllocation(), err
		}
		result.CPUs = reusedCPUs.Union(remainingCPUs)
		result.Aligned = p.topology.CheckAlignment(result.CPUs)
		updatedDefaultCPUSet = s.GetDefaultCPUSet().Difference(result.CPUs)
		if updatedDefaultCPUSet.IsEmpty() {
			return topology.EmptyAllocation(), fmt.Errorf("exclusive CPU allocation would empty the shared CPU pool")
		}
	}

	// Remove allocated CPUs from the shared CPUSet.
	s.SetDefaultCPUSet(updatedDefaultCPUSet)

	logger.Info("AllocateCPUs", "result", result.String())
	return result, nil
}

func isIntegralCPUAmount(cpuQuantity resource.Quantity) bool {
	return cpuQuantity.Value()*1000 == cpuQuantity.MilliValue()
}

func inExclusiveCPUPool(cpuQuantity resource.Quantity) bool {
	return cpuQuantity.MilliValue() > 0 && isIntegralCPUAmount(cpuQuantity)
}

func (p *staticPolicy) guaranteedCPUs(logger klog.Logger, pod *v1.Pod, container *v1.Container) int {
	qos := v1qos.GetPodQOS(pod)
	if qos != v1.PodQOSGuaranteed {
		logger.V(5).Info("Exclusive CPU allocation skipped, pod QoS is not guaranteed", "qos", qos)
		return 0
	}

	cpuQuantity := container.Resources.Requests[v1.ResourceCPU]

	// For pod-level resource management, a container is only considered for exclusive
	// CPUs if its request equals its limit for both the CPU and Memory. This
	// aligns with the Guaranteed QoS requirement for container-level resources.
	if utilfeature.DefaultFeatureGate.Enabled(features.PodLevelResourceManagers) && resourcehelper.IsPodLevelResourcesSet(pod) && !cmqos.IsContainerEquivalentQOSGuaranteed(container) {
		logger.V(5).Info("Exclusive CPU allocation skipped, container is not eligible, request and limit are not equal", "pod", klog.KObj(pod), "containerName", container.Name)
		return 0
	}

	cpuValue := cpuQuantity.Value()
	if !isIntegralCPUAmount(cpuQuantity) {
		logger.V(5).Info("Exclusive CPU allocation skipped, container requested non-integral CPUs", "pod", klog.KObj(pod), "containerName", container.Name, "cpu", cpuValue)
		return 0
	}
	// Safe downcast to do for all systems with < 2.1 billion CPUs.
	// Per the language spec, `int` is guaranteed to be at least 32 bits wide.
	// https://golang.org/ref/spec#Numeric_types
	return int(cpuValue)
}

func (p *staticPolicy) podGuaranteedCPUs(logger klog.Logger, pod *v1.Pod) int {
	// If pod-level resources are set, use them directly.
	// This check is important because this function is called from GetPodTopologyHints,
	// which runs before the main feature gate check in AllocatePod.
	if utilfeature.DefaultFeatureGate.Enabled(features.PodLevelResourceManagers) && resourcehelper.IsPodLevelResourcesSet(pod) {
		qos := v1qos.GetPodQOS(pod)
		if qos != v1.PodQOSGuaranteed {
			return 0
		}

		if cpuQuantity, ok := pod.Spec.Resources.Requests[v1.ResourceCPU]; ok {
			// We only consider integer CPU requests for guaranteed CPUs at the pod level.
			if isIntegralCPUAmount(cpuQuantity) {
				return int(cpuQuantity.Value())
			}
		}
		return 0
	}

	// The maximum of requested CPUs by init containers.
	requestedByInitContainers := 0
	requestedByRestartableInitContainers := 0
	for _, container := range pod.Spec.InitContainers {
		if _, ok := container.Resources.Requests[v1.ResourceCPU]; !ok {
			continue
		}
		requestedCPU := p.guaranteedCPUs(logger, pod, &container)
		// See https://github.com/kubernetes/enhancements/tree/master/keps/sig-node/753-sidecar-containers#resources-calculation-for-scheduling-and-pod-admission
		// for the detail.
		if podutil.IsRestartableInitContainer(&container) {
			requestedByRestartableInitContainers += requestedCPU
		} else if requestedByRestartableInitContainers+requestedCPU > requestedByInitContainers {
			requestedByInitContainers = requestedByRestartableInitContainers + requestedCPU
		}
	}

	// The sum of requested CPUs by app containers.
	requestedByAppContainers := 0
	for _, container := range pod.Spec.Containers {
		if _, ok := container.Resources.Requests[v1.ResourceCPU]; !ok {
			continue
		}
		requestedByAppContainers += p.guaranteedCPUs(logger, pod, &container)
	}

	requestedByLongRunningContainers := requestedByAppContainers + requestedByRestartableInitContainers
	if requestedByInitContainers > requestedByLongRunningContainers {
		return requestedByInitContainers
	}
	return requestedByLongRunningContainers
}

func (p *staticPolicy) takeByTopology(logger klog.Logger, availableCPUs cpuset.CPUSet, numCPUs int, minNUMAsFromHint int) (cpuset.CPUSet, error) {
	cpuSortingStrategy := CPUSortingStrategyPacked
	if p.options.DistributeCPUsAcrossCores {
		cpuSortingStrategy = CPUSortingStrategySpread
	}

	if p.options.DistributeCPUsAcrossNUMA {
		cpuGroupSize := 1
		if p.options.FullPhysicalCPUsOnly {
			cpuGroupSize = p.cpuGroupSize
		}
		return takeByTopologyNUMADistributed(logger, p.topology, availableCPUs, numCPUs, cpuGroupSize, cpuSortingStrategy, p.options.AlignBySocket, minNUMAsFromHint)
	}

	return takeByTopologyNUMAPacked(logger, p.topology, availableCPUs, numCPUs, cpuSortingStrategy, p.options.PreferAlignByUncoreCacheOption)
}

func (p *staticPolicy) GetTopologyHints(logger klog.Logger, s state.State, pod *v1.Pod, container *v1.Container, operation lifecycle.Operation) map[string][]topologymanager.TopologyHint {
	logger = klog.LoggerWithValues(logger, "pod", klog.KObj(pod), "podUID", pod.UID, "containerName", container.Name, "operation", operation)
	switch operation {
	case lifecycle.AddOperation:
		return p.getTopologyHintsForAdd(logger, s, pod, container)
	case lifecycle.UpdateOperation:
		return p.getTopologyHintsForResize(logger, s, pod, container)
	default:
		logger.V(2).Info("CPU Manager container-level hint generation skipped, operation not supported by the static CPU manager policy")
		return nil
	}
}

func (p *staticPolicy) getTopologyHintsForAdd(logger klog.Logger, s state.State, pod *v1.Pod, container *v1.Container) map[string][]topologymanager.TopologyHint {

	// Get a count of how many guaranteed CPUs have been requested.
	requested := p.guaranteedCPUs(logger, pod, container)

	// Number of required CPUs is not an integer or a container is not part of the Guaranteed QoS class.
	// It will be treated by the TopologyManager as having no preference and cause it to ignore this
	// resource when considering pod alignment.
	// In terms of hints, this is equal to: TopologyHints[NUMANodeAffinity: nil, Preferred: true].
	if requested == 0 {
		return nil
	}

	// If the pod has pod-level resources but the feature gate is disabled,
	// log it and return nil hints to admit the pod without alignment.
	if (!utilfeature.DefaultFeatureGate.Enabled(features.PodLevelResourceManagers) || !utilfeature.DefaultFeatureGate.Enabled(features.PodLevelResources)) && resourcehelper.IsPodLevelResourcesSet(pod) {
		logger.V(3).Info("CPU Manager hint generation skipped, pod is using pod-level resources but the PodLevelResourceManagers feature gate is not enabled")
		return nil
	}

	// Short circuit to regenerate the same hints if there are already
	// guaranteed CPUs allocated to the Container. This might happen after a
	// kubelet restart, for example.
	if allocated, exists := s.GetCPUSet(string(pod.UID), container.Name); exists {
		if allocated.Size() != requested {
			if utilfeature.DefaultFeatureGate.Enabled(features.InPlacePodVerticalScalingExclusiveCPUs) {
				// Handled as a resize, see allocateForAdd.
				logger.Info("CPUs already allocated to container with different number than request, generating hints for a resize", "requestedSize", requested, "allocatedSize", allocated.Size())
				return p.getTopologyHintsForResize(logger, s, pod, container)
			}
			logger.Info("CPUs already allocated to container with different number than request", "requestedSize", requested, "allocatedSize", allocated.Size())
			// An empty list of hints will be treated as a preference that cannot be satisfied.
			// In definition of hints this is equal to: TopologyHint[NUMANodeAffinity: nil, Preferred: false].
			// For all but the best-effort policy, the Topology Manager will throw a pod-admission error.
			return map[string][]topologymanager.TopologyHint{
				string(v1.ResourceCPU): {},
			}
		}
		logger.Info("Regenerating TopologyHints for CPUs already allocated")
		// The already allocated CPUs stand in for the usable set so that the same
		// hints come back out, but the Score still has to be read off the real
		// free pool.
		return map[string][]topologymanager.TopologyHint{
			string(v1.ResourceCPU): p.generateCPUTopologyHints(allocated, cpuset.New(), p.GetAvailableCPUs(s), requested),
		}
	}

	// Get a list of available CPUs.
	available := p.GetAvailableCPUs(s)

	// Get a list of reusable CPUs (e.g. CPUs reused from initContainers).
	// It should be an empty CPUSet for a newly created pod.
	reusable := p.cpusToReuse[string(pod.UID)]

	// Generate hints. Outside of regeneration the usable CPUs are exactly the
	// free ones, so the same set drives both feasibility and the Score.
	cpuHints := p.generateCPUTopologyHints(available, reusable, available, requested)
	logger.Info("TopologyHints generated", "cpuHints", cpuHints)

	return map[string][]topologymanager.TopologyHint{
		string(v1.ResourceCPU): cpuHints,
	}
}

func (p *staticPolicy) GetPodTopologyHints(logger klog.Logger, s state.State, pod *v1.Pod, operation lifecycle.Operation) map[string][]topologymanager.TopologyHint {
	logger = klog.LoggerWithValues(logger, "pod", klog.KObj(pod), "podUID", pod.UID, "operation", operation)
	switch operation {
	case lifecycle.AddOperation:
		return p.getPodTopologyHintsForAdd(logger, s, pod)
	case lifecycle.UpdateOperation:
		return p.getPodTopologyHintsForResize(logger, s, pod)
	default:
		logger.V(2).Info("CPU Manager pod hint generation skipped, operation not supported by the static CPU manager policy")
		return nil
	}
}

func (p *staticPolicy) getPodTopologyHintsForAdd(logger klog.Logger, s state.State, pod *v1.Pod) map[string][]topologymanager.TopologyHint {
	logger = klog.LoggerWithValues(logger, "pod", klog.KObj(pod), "podUID", pod.UID)

	// Get a count of how many guaranteed CPUs have been requested by Pod.
	requested := p.podGuaranteedCPUs(logger, pod)

	// Number of required CPUs is not an integer or a pod is not part of the Guaranteed QoS class.
	// It will be treated by the TopologyManager as having no preference and cause it to ignore this
	// resource when considering pod alignment.
	// In terms of hints, this is equal to: TopologyHints[NUMANodeAffinity: nil, Preferred: true].
	if requested == 0 {
		return nil
	}

	// If the pod has pod-level resources but the feature gate is disabled,
	// log it and return nil hints to admit the pod without alignment.
	if (!utilfeature.DefaultFeatureGate.Enabled(features.PodLevelResourceManagers) || !utilfeature.DefaultFeatureGate.Enabled(features.PodLevelResources)) && resourcehelper.IsPodLevelResourcesSet(pod) {
		logger.V(3).Info("CPU Manager pod hint generation skipped, pod is using pod-level resources but the PodLevelResourceManagers feature gate is not enabled", "podUID", pod.UID)
		return nil
	}

	// Short circuit to regenerate the same hints if a pod-level CPU set is
	// already assigned to the pod in the state. This might happen after a
	// kubelet restart, when the allocation is restored from the checkpoint,
	// even if not all the container assignments were checkpointed before the
	// restart. The restored pod-level CPU set defines the alignment of the
	// whole pod, so it takes precedence over the container assignments.
	//
	// Do not regenerate hints from a stale pod-level CPU set: allocatePodForAdd
	// will classify it as stale (interrupted release or non-prefix leftovers)
	// and release the CPUs back to the default pool before allocating from
	// scratch. Regenerating hints from the stale set would constrain the NUMA
	// affinity to the old CPUs, which may conflict with other hint providers
	// under the restricted policy and reject the pod before the cleanup runs.
	// Fall through to the normal hint generation, which accounts for the CPUs
	// that will be released back to the default pool.
	staleCPUs := cpuset.New()
	if utilfeature.DefaultFeatureGate.Enabled(features.PodLevelResourceManagers) && resourcehelper.IsPodLevelResourcesSet(pod) {
		if allocated, exists := s.GetPodCPUSet(string(pod.UID)); exists && !allocated.IsEmpty() {
			if podAllocationStaleness(s, pod, allocated) == notStale {
				if allocated.Size() != requested {
					logger.V(2).Info("Pod-level CPUs already allocated with a different number than requested", "requested", requested, "allocated", allocated.Size())
					// An empty list of hints will be treated as a preference that cannot be satisfied.
					// In definition of hints this is equal to: TopologyHint[NUMANodeAffinity: nil, Preferred: false].
					// For all but the best-effort policy, the Topology Manager will throw a pod-admission error.
					return map[string][]topologymanager.TopologyHint{
						string(v1.ResourceCPU): {},
					}
				}
				logger.V(2).Info("Regenerating TopologyHints for pod-level CPUs already allocated")
				// As in the container-level path: the allocated CPUs stand in
				// for the usable set, but the Score is read off the real free
				// pool.
				return map[string][]topologymanager.TopologyHint{
					string(v1.ResourceCPU): p.generateCPUTopologyHints(allocated, cpuset.New(), p.GetAvailableCPUs(s), requested),
				}
			}
			// The pod-level CPU set is stale: allocatePodForAdd will release it
			// back to the default CPU set before allocating from scratch. Keep
			// the CPUs around so the fresh hints below are generated for the
			// pool as it will look then. The container assignments of the pod
			// are stale as well and will be dropped by the same release, so
			// they must not be taken into account either.
			staleCPUs = allocated
			logger.V(2).Info("Pod-level CPU set is stale, generating fresh hints accounting for the CPUs to be released", "podCPUSet", staleCPUs)
		}

		// Validate that if a pod has containers that will be placed in a shared pool,
		// there are actually CPUs left over for that pool after accounting for all
		// exclusive allocations. If the sum of exclusive CPU requests consumes the
		// entire pod-level CPU budget, no hints will be generated, causing the pod
		// to be rejected by the Topology Manager.
		if err := p.validatePodScopeResources(logger, pod); err != nil {
			logger.V(2).Info("Invalid pod spec. Sum of exclusive container requests equals pod budget, leaving no CPUs for shared containers")
			return map[string][]topologymanager.TopologyHint{
				string(v1.ResourceCPU): {},
			}
		}
	}

	assignedCPUs := cpuset.New()
	// The container assignments are only meaningful as long as the pod-level
	// allocation they belong to is not stale. Stale assignments are about to be
	// released, so taking them into account here could reject the pod (a
	// non-guaranteed container holds a shared pool CPU set which never matches
	// its zero request) or constrain the NUMA affinity to CPUs the pod is not
	// going to keep.
	if staleCPUs.IsEmpty() {
		for container := range podutil.ContainerIter(&pod.Spec, podutil.InitContainers|podutil.Containers) {
			logger_ := klog.LoggerWithValues(logger, "containerName", container.Name)

			requestedByContainer := p.guaranteedCPUs(logger, pod, container)
			// Short circuit to regenerate the same hints if there are already
			// guaranteed CPUs allocated to the Container. This might happen after a
			// kubelet restart, for example.
			if allocated, exists := s.GetCPUSet(string(pod.UID), container.Name); exists {
				if allocated.Size() != requestedByContainer {
					if utilfeature.DefaultFeatureGate.Enabled(features.InPlacePodVerticalScalingExclusiveCPUs) {
						// Handled as a resize, see allocateForAdd.
						logger_.Info("CPUs already allocated to container with different number than request, generating hints for a resize", "requestedByContainer", requestedByContainer, "allocatedSize", allocated.Size())
						if hints := p.getPodTopologyHintsForResize(logger, s, pod); hints != nil {
							return hints
						}
						// The resize of the readmitted pod gets no pod-level
						// preference, because it is not feasible or not supported.
						// Unlike an update, Allocate does not reject the pod then:
						// allocateForAdd returns before it looks at the state for a
						// container with no exclusive CPU request. Fall through to
						// the hints that cannot be satisfied, as without the feature
						// gate, so that the pod is not admitted without alignment.
						logger_.V(2).Info("Resize of the readmitted pod has no pod-level preference, generating hints that cannot be satisfied")
					}
					logger_.Info("CPUs already allocated to container with different number than request", "requestedByContainer", requestedByContainer, "allocatedSize", allocated.Size())
					// An empty list of hints will be treated as a preference that cannot be satisfied.
					// In definition of hints this is equal to: TopologyHint[NUMANodeAffinity: nil, Preferred: false].
					// For all but the best-effort policy, the Topology Manager will throw a pod-admission error.
					return map[string][]topologymanager.TopologyHint{
						string(v1.ResourceCPU): {},
					}
				}
				// A set of CPUs already assigned to containers in this pod
				assignedCPUs = assignedCPUs.Union(allocated)
			}
		}
		if assignedCPUs.Size() == requested {
			logger.Info("Regenerating TopologyHints for CPUs already allocated")
			// As in the container-level path: the assigned CPUs stand in for the
			// usable set, but the Score is read off the real free pool.
			return map[string][]topologymanager.TopologyHint{
				string(v1.ResourceCPU): p.generateCPUTopologyHints(assignedCPUs, cpuset.New(), p.GetAvailableCPUs(s), requested),
			}
		}
	}

	// Get a list of available CPUs.
	available := p.GetAvailableCPUs(s)
	if !staleCPUs.IsEmpty() {
		// The stale pod-level CPU set will be released back to the default CPU
		// set during the allocation, so the pool the pod will actually be
		// allocated from is the default CPU set plus those CPUs, minus the
		// reserved ones. Computing it this way, instead of unioning the stale
		// CPUs into the available set, keeps the reserved CPUs out even if the
		// reserved set changed while the stale entry was sitting in the
		// checkpoint.
		available = s.GetDefaultCPUSet().Union(staleCPUs).Difference(p.reservedCPUs)
	}

	// Get a list of reusable CPUs (e.g. CPUs reused from initContainers).
	// It should be an empty CPUSet for a newly created pod.
	reusable := p.cpusToReuse[string(pod.UID)]

	// Ensure any CPUs already assigned to containers in this pod are included as part of the hint generation.
	reusable = reusable.Union(assignedCPUs)

	// Generate hints. Outside of regeneration the usable CPUs are exactly the
	// free ones, so the same set drives both feasibility and the Score.
	cpuHints := p.generateCPUTopologyHints(available, reusable, available, requested)
	logger.Info("TopologyHints generated", "cpuHints", cpuHints)

	return map[string][]topologymanager.TopologyHint{
		string(v1.ResourceCPU): cpuHints,
	}
}

// getPodTopologyHintsForResize generates CPU topology hint of pod scope for container-level resize
// Known limitation: Only one container can resize per operation.
// Will consider multi-containers resize in Beta stage.
func (p *staticPolicy) getPodTopologyHintsForResize(logger klog.Logger, s state.State, pod *v1.Pod) map[string][]topologymanager.TopologyHint {
	logger = klog.LoggerWithValues(logger, "pod", klog.KObj(pod), "podUID", pod.UID)

	if !utilfeature.DefaultFeatureGate.Enabled(features.InPlacePodVerticalScalingExclusiveCPUs) {
		logger.V(2).Info("CPU Manager pod hint generation skipped, operation not supported by the static CPU manager policy, InPlacePodVerticalScalingExclusiveCPUs is not enabled")
		return nil
	}

	if resourcehelper.IsPodLevelResourcesSet(pod) {
		logger.V(2).Info("CPU Manager hint generation skipped, pod is using pod-level resources which are not supported for resize operations with static CPU manager policy")
		return nil
	}

	requestedCPUsByPod := p.podGuaranteedCPUs(logger, pod)

	// Number of required CPUs is not an integer or a pod is not part of the Guaranteed QoS class.
	// It will be treated by the TopologyManager as having no preference and cause it to ignore this
	// resource when considering pod alignment.
	// In terms of hints, this is equal to: TopologyHints[NUMANodeAffinity: nil, Preferred: true].
	if requestedCPUsByPod == 0 {
		logger.V(2).Info("CPU Manager hint generation skipped, number of required CPUs is not an integer or pod is not part of the Guaranteed QoS class which are not supported for resize operations with static CPU manager policy")
		return nil
	}

	// Get a list of CPUs available on the node.
	availableCPUsOnNode := p.GetAvailableCPUs(s)

	availableCPUs := cpuset.New()
	// CPUs reusable by the scaling up container, empty on scale down.
	reusableCPUsByPod := cpuset.New()
	retainedCPUsByPod := cpuset.New()
	freeCPUs := cpuset.New()
	hasContainerResize := false
	for container := range podutil.ContainerIter(&pod.Spec, podutil.InitContainers|podutil.Containers) {
		logger_ := klog.LoggerWithValues(logger, "containerName", container.Name)

		// A resize that checkResizeFeasibility rejects for any container gets no pod-level
		// preference. This way the topology manager doesn't reject it with a generic affinity
		// error and Allocate reports the precise reason, e.g. a container moving from the
		// shared to the exclusive pool.
		if feasibility := p.checkResizeFeasibility(logger_, s, pod, container); feasibility.err != nil {
			logger_.V(2).Info("CPU Manager pod hint generation skipped, resize is not feasible", "err", feasibility.err)
			return nil
		}

		requestedCPUsByPodContainer := p.guaranteedCPUs(logger, pod, container)

		cpusInUseByPodContainer, exists := s.GetCPUSet(string(pod.UID), container.Name)
		if !exists {
			logger_.V(4).Info("CPU Manager pod hint generation skips the container, it has no exclusive CPUs allocated")
			continue
		}

		// The baseline exists, checkResizeFeasibility fails for assigned CPUs without a baseline.
		baselineCPUsByPodContainer, _ := s.GetBaselineCPUSet(string(pod.UID), container.Name)

		if cpusInUseByPodContainer.Size() == requestedCPUsByPodContainer {
			retainedCPUsByPod = retainedCPUsByPod.Union(cpusInUseByPodContainer)
			continue
		}

		// Known limitation: Only one container can resize per operation; anything beyond
		// that is not supported and gets no pod-level preference. With the restricted and
		// single-numa-node policies such a resize is rejected by checkResizeFeasibility.
		if hasContainerResize {
			logger_.V(2).Info("CPU Manager pod hint generation skipped, resizing more than one container in a single operation is not supported")
			return nil
		}
		hasContainerResize = true
		if cpusInUseByPodContainer.Size() > requestedCPUsByPodContainer { // scale down
			retainedCPUsByPod = retainedCPUsByPod.Union(baselineCPUsByPodContainer)
			freeCPUs = availableCPUsOnNode.Union(cpusInUseByPodContainer.Difference(baselineCPUsByPodContainer))
			availableCPUs = availableCPUs.Union(cpusInUseByPodContainer.Difference(baselineCPUsByPodContainer))
		} else { // scale up
			// Get a list of reusable CPUs (e.g. CPUs reused from initContainers).
			reusableCPUsByPod = getReusableCPUsForResizeByPodContainer(s, pod, container)
			retainedCPUsByPod = retainedCPUsByPod.Union(cpusInUseByPodContainer)
			availableCPUs = availableCPUsOnNode
			freeCPUs = availableCPUs
		}
	}

	if !hasContainerResize {
		logger.Info("Regenerating TopologyHints for CPUs already allocated")
		return map[string][]topologymanager.TopologyHint{
			string(v1.ResourceCPU): p.generateCPUTopologyHintsForResize(retainedCPUsByPod, cpuset.New(), retainedCPUsByPod, availableCPUsOnNode, requestedCPUsByPod),
		}
	}

	// Ensure any CPUs already retained CPUs to containers in this pod are included as part of the hint generation.
	reusableCPUsByPod = reusableCPUsByPod.Union(retainedCPUsByPod)
	// On scale down the CPUs released by the container may still be assigned to a sibling,
	// e.g. CPUs of a terminated non-restartable init container taken on a previous scale up.
	// They are already counted as reusable, so keep them out of the available and free CPUs.
	availableCPUs = availableCPUs.Difference(reusableCPUsByPod)
	freeCPUs = freeCPUs.Difference(reusableCPUsByPod)

	// Generate hints. Outside of regeneration the usable CPUs are exactly the
	// free ones, so the same set drives both feasibility and the Score.
	cpuHints := p.generateCPUTopologyHintsForResize(availableCPUs, reusableCPUsByPod, retainedCPUsByPod, freeCPUs, requestedCPUsByPod)
	logger.Info("TopologyHints generated", "cpuHints", cpuHints)

	return map[string][]topologymanager.TopologyHint{
		string(v1.ResourceCPU): cpuHints,
	}

}

// generateCPUTopologyHints generates a set of TopologyHints given the set of
// CPUs usable for this request and the number of CPUs being requested.
//
// usableCPUs and reusableCPUs decide which NUMA node combinations can satisfy the
// request. freeCPUs is the set of CPUs actually unassigned on the node and feeds
// the utilization Score only. The two differ on the hint regeneration path, where
// the usable set is the allocation the container already holds: those CPUs are not
// free, and scoring them as such would report the node as emptier than it is.
//
// It follows the convention of marking all hints that have the same number of
// bits set as the narrowest matching NUMANodeAffinity with 'Preferred: true', and
// marking all others with 'Preferred: false'.
func (p *staticPolicy) generateCPUTopologyHints(usableCPUs cpuset.CPUSet, reusableCPUs cpuset.CPUSet, freeCPUs cpuset.CPUSet, request int) []topologymanager.TopologyHint {
	// Initialize minAffinitySize to include all NUMA Nodes.
	minAffinitySize := len(p.numaNodes)

	// Resolve once rather than per mask: the answer is a property of the
	// topology manager policy, which does not change while we iterate.
	scoreHints := topologymanager.HintScoresNeeded(p.affinity)

	// Iterate through all combinations of numa nodes bitmask and build hints from them.
	hints := []topologymanager.TopologyHint{}
	bitmask.IterateBitMasks(p.numaNodes, func(mask bitmask.BitMask) {
		// First, update minAffinitySize for the current request size.
		cpusInMaskSet := p.topology.CPUDetails.CPUsInNUMANodes(mask.GetBits()...)
		cpusInMask := cpusInMaskSet.Size()
		if cpusInMask >= request && mask.Count() < minAffinitySize {
			minAffinitySize = mask.Count()
		}

		// Then check to see if we have enough CPUs available on the current
		// numa node bitmask to satisfy the CPU request.
		numMatching := 0
		for _, c := range reusableCPUs.List() {
			// Disregard this mask if its NUMANode isn't part of it.
			if !mask.IsSet(p.topology.CPUDetails[c].NUMANodeID) {
				return
			}
			numMatching++
		}

		// Finally, check to see if enough available CPUs remain on the current
		// NUMA node combination to satisfy the CPU request.
		for _, c := range usableCPUs.List() {
			if mask.IsSet(p.topology.CPUDetails[c].NUMANodeID) {
				numMatching++
			}
		}

		// If they don't, then move onto the next combination.
		if numMatching < request {
			return
		}

		// Compute the utilization score for this NUMA combination. Score is a
		// snapshot of node state, so everything outside the free pool counts as
		// assigned: CPUs this pod's init containers still hold and will hand
		// over (reusableCPUs), and on the regeneration path the container's own
		// allocation. Both are genuinely in use, and both raise the score of the
		// NUMA node the pod is already tied to, which is where a packing policy
		// should want it. It follows that the score must not depend on
		// usableCPUs, which on the regeneration path describes the caller
		// rather than the node.
		//
		// A hint spanning several NUMA nodes scores the span as a whole:
		// everything assigned across those nodes over everything allocatable
		// across them. That is not the mean of the per-node scores once the
		// nodes differ in size.
		var score int64
		if scoreHints {
			allocatable := cpusInMaskSet.Difference(p.reservedCPUs).Size()
			free := freeCPUs.Intersection(cpusInMaskSet).Size()
			score = topologymanager.UtilizationScore(int64(allocatable), int64(allocatable-free))
		}

		// Otherwise, create a new hint from the numa node bitmask and add it to the
		// list of hints.  We set all hint preferences to 'false' on the first
		// pass through.
		hints = append(hints, topologymanager.TopologyHint{
			NUMANodeAffinity: mask,
			Preferred:        false,
			Score:            score,
		})
	})

	// Loop back through all hints and update the 'Preferred' field based on
	// counting the number of bits sets in the affinity mask and comparing it
	// to the minAffinitySize. Only those with an equal number of bits set (and
	// with a minimal set of numa nodes) will be considered preferred.
	for i := range hints {
		if p.options.AlignBySocket && p.isHintSocketAligned(hints[i], minAffinitySize) {
			hints[i].Preferred = true
			continue
		}
		if hints[i].NUMANodeAffinity.Count() == minAffinitySize {
			hints[i].Preferred = true
		}
	}

	return hints
}

// isHintSocketAligned function return true if numa nodes in hint are socket aligned.
func (p *staticPolicy) isHintSocketAligned(hint topologymanager.TopologyHint, minAffinitySize int) bool {
	numaNodesBitMask := hint.NUMANodeAffinity.GetBits()
	numaNodesPerSocket := p.topology.NumNUMANodes / p.topology.NumSockets
	if numaNodesPerSocket == 0 {
		return false
	}
	// minSockets refers to minimum number of socket required to satify allocation.
	// A hint is considered socket aligned if sockets across which numa nodes span is equal to minSockets
	minSockets := (minAffinitySize + numaNodesPerSocket - 1) / numaNodesPerSocket
	return p.topology.CPUDetails.SocketsInNUMANodes(numaNodesBitMask...).Size() == minSockets
}

// getAlignedCPUs return set of aligned CPUs based on numa affinity mask and configured policy options.
func (p *staticPolicy) getAlignedCPUs(numaAffinity bitmask.BitMask, allocatableCPUs cpuset.CPUSet) cpuset.CPUSet {
	alignedCPUs := cpuset.New()
	numaBits := numaAffinity.GetBits()

	// If align-by-socket policy option is enabled, NUMA based hint is expanded to
	// socket aligned hint. It will ensure that first socket aligned available CPUs are
	// allocated before we try to find CPUs across socket to satisfy allocation request.
	if p.options.AlignBySocket {
		socketBits := p.topology.CPUDetails.SocketsInNUMANodes(numaBits...).UnsortedList()
		for _, socketID := range socketBits {
			alignedCPUs = alignedCPUs.Union(allocatableCPUs.Intersection(p.topology.CPUDetails.CPUsInSockets(socketID)))
		}
		return alignedCPUs
	}

	for _, numaNodeID := range numaBits {
		alignedCPUs = alignedCPUs.Union(allocatableCPUs.Intersection(p.topology.CPUDetails.CPUsInNUMANodes(numaNodeID)))
	}

	return alignedCPUs
}

func (p *staticPolicy) initializeMetrics(logger klog.Logger, s state.State) {
	metrics.ContainerAlignedComputeResourcesFailure.WithLabelValues(metrics.AlignScopeContainer, metrics.AlignedPhysicalCPU).Add(0) // ensure the value exists
	metrics.ContainerAlignedComputeResources.WithLabelValues(metrics.AlignScopeContainer, metrics.AlignedPhysicalCPU).Add(0)        // ensure the value exists
	metrics.ContainerAlignedComputeResources.WithLabelValues(metrics.AlignScopeContainer, metrics.AlignedUncoreCache).Add(0)        // ensure the value exists
	p.updateMetricsFromState(logger, s)
}

// updateMetricsFromState recomputes from the state the gauges tracking the
// exclusive CPU allocations: the size of the shared CPU pool, the number of
// exclusively allocated CPUs and their distribution across NUMA nodes.
// Deriving the values from the state, rather than applying deltas on every
// allocation and release, guarantees the gauges always match what has been
// taken out of the default CPU set (a CPU reused from an init container is
// counted once) and keeps them consistent across kubelet restarts. It must
// be called only once the state mutation is complete.
func (p *staticPolicy) updateMetricsFromState(logger klog.Logger, s state.State) {
	metrics.CPUManagerSharedPoolSizeMilliCores.Set(float64(p.GetAvailableCPUs(s).Size() * 1000))
	totalExclusiveCPUs := getTotalAssignedExclusiveCPUs(s)
	metrics.CPUManagerExclusiveCPUsAllocationCount.Set(float64(totalExclusiveCPUs.Size()))
	updateAllocationPerNUMAMetric(logger, p.topology, totalExclusiveCPUs, p.numaNodes)
}

func (p *staticPolicy) updateMetricsOnAllocate(logger klog.Logger, s state.State, cpuAlloc topology.Allocation) {
	if cpuAlloc.Aligned.UncoreCache {
		metrics.ContainerAlignedComputeResources.WithLabelValues(metrics.AlignScopeContainer, metrics.AlignedUncoreCache).Inc()
	}
	p.updateMetricsFromState(logger, s)
}

// getTotalAssignedExclusiveCPUs returns the set of CPUs exclusively allocated on the node.
// This is union of all CPU sets allocated for containers using exclusive CPUs and
// pods using pod-level exclusive CPU sets (the "bubble" allocation for whole pod is used).
func getTotalAssignedExclusiveCPUs(s state.State) cpuset.CPUSet {
	totalAssignedCPUs := cpuset.New()
	for _, assignment := range s.GetCPUAssignments() {
		for _, cset := range assignment {
			totalAssignedCPUs = totalAssignedCPUs.Union(cset)
		}
	}
	if utilfeature.DefaultFeatureGate.Enabled(features.PodLevelResourceManagers) {
		for _, podEntry := range s.GetPodCPUAssignments() {
			totalAssignedCPUs = totalAssignedCPUs.Union(podEntry.CPUSet)
		}
	}
	return totalAssignedCPUs
}

func updateAllocationPerNUMAMetric(logger klog.Logger, topo *topology.CPUTopology, allocatedCPUs cpuset.CPUSet, numaNodes []int) {
	numaCount := make(map[int]int)

	// Count CPUs allocated per NUMA node
	for _, cpuID := range allocatedCPUs.UnsortedList() {
		numaNode, err := topo.CPUNUMANodeID(cpuID)
		if err != nil {
			//NOTE: We are logging the error but it is highly unlikely to happen as the CPUset
			//      is already computed, evaluated and there is no room for user tampering.
			logger.Error(err, "Unable to determine NUMA node", "cpuID", cpuID)
		}
		numaCount[numaNode]++
	}

	// Update the metric for every NUMA node known to the topology: a NUMA
	// node with no allocated CPUs must be explicitly reset to zero, or the
	// gauge would keep reporting the last non-zero value after all the CPUs
	// of that node went back to the shared pool.
	for _, numaNode := range numaNodes {
		metrics.CPUManagerAllocationPerNUMA.WithLabelValues(strconv.Itoa(numaNode)).Set(float64(numaCount[numaNode]))
	}
}

func (p *staticPolicy) CanAllocateExclusively() bool {
	return true
}

// alignmentRequiredForPodScope returns whether the topology manager uses the pod scope with a
// policy that guarantees the NUMA alignment, i.e. restricted or single-numa-node.
func (p *staticPolicy) alignmentRequiredForPodScope() bool {
	if p.affinity == nil || p.affinity.Name() != topologymanager.PodTopologyScope || p.affinity.GetPolicy() == nil {
		return false
	}
	switch p.affinity.GetPolicy().Name() {
	case topologymanager.PolicyRestricted, topologymanager.PolicySingleNumaNode:
		return true
	}
	return false
}

// countContainersResizingExclusiveCPUs returns the number of containers of the pod whose
// exclusive CPUs differ from the requested CPUs, i.e. that are resized in this operation.
func (p *staticPolicy) countContainersResizingExclusiveCPUs(logger klog.Logger, s state.State, pod *v1.Pod) int {
	count := 0
	for container := range podutil.ContainerIter(&pod.Spec, podutil.InitContainers|podutil.Containers) {
		if cset, exists := s.GetCPUSet(string(pod.UID), container.Name); exists && cset.Size() != p.guaranteedCPUs(logger, pod, container) {
			count++
		}
	}
	return count
}

// checkResizeFeasibility checks if staticPolicy is capable of performing the requested resize.
// If not applicable, return resizeFeasibility struct with nil error and skipResize to true.
// If applicable and not capable, return resizeFeasibility struct with the appropriate Error.
// If applicable and capable, return resizeFeasibility struct with nil error, skipResize false with
// requestedCPUs and checkpointed baseline and assigned CPUs used for this check.
func (p *staticPolicy) checkResizeFeasibility(logger klog.Logger, s state.State, pod *v1.Pod, container *v1.Container) resizeFeasibility {

	requestedCPUsQuantity := container.Resources.Requests[v1.ResourceCPU]
	requestedCPUsValue := requestedCPUsQuantity.Value()
	// Safe downcast to do for all systems with < 2.1 billion CPUs.
	// Per the language spec, `int` is guaranteed to be at least 32 bits wide.
	// https://golang.org/ref/spec#Numeric_types
	requestedCPUsByPodContainer := int(requestedCPUsValue)

	if !utilfeature.DefaultFeatureGate.Enabled(features.InPlacePodVerticalScalingExclusiveCPUs) {
		logger.V(2).Info("CPU Manager container-level resource allocation skipped, InPlacePodVerticalScalingExclusiveCPUs is not enabled")
		return resizeFeasibility{
			requestedCPUsByPodContainer: requestedCPUsByPodContainer,
			cpusInUseByPodContainer:     cpuset.New(),
			baselineCPUs:                cpuset.New(),
			skipResize:                  true,
			err:                         nil,
		}
	}

	// Known limitation, pod level resources are handled in allocation manager, the resize admit handler
	// derives exclusive CPUs from the pod spec alone and does not know the topology manager scope,
	// so it applies both the pod-level and the container-level rule in every scope.
	// As a result, two kinds of resize that do not affect any exclusive CPUs are rejected as Infeasible:
	// in container scope, a change of the pod-level CPU request to or from an integer value; and in
	// pod scope, when the pod-level CPU request is fractional and the pod therefore has no exclusive CPUs,
	// a resize of a container that would hold exclusive CPUs in container scope.
	// TODO: Re-evaluate into later stages handling with Pod-Level Resources, this is different from integration
	// with PLR as this is out of scope for KEP-5554 alphav1.
	if resourcehelper.IsPodLevelResourcesSet(pod) {
		logger.V(2).Info("CPU Manager container-level resource allocation skipped, pod is using pod-level resources")
		return resizeFeasibility{
			requestedCPUsByPodContainer: requestedCPUsByPodContainer,
			cpusInUseByPodContainer:     cpuset.New(),
			baselineCPUs:                cpuset.New(),
			skipResize:                  true,
			err:                         nil,
		}
	}

	qos := v1qos.GetPodQOS(pod)
	if qos != v1.PodQOSGuaranteed {
		logger.V(2).Info("CPU Manager container-level resource allocation skipped, pod QoS class is not Guaranteed")
		return resizeFeasibility{
			requestedCPUsByPodContainer: requestedCPUsByPodContainer,
			cpusInUseByPodContainer:     cpuset.New(),
			baselineCPUs:                cpuset.New(),
			skipResize:                  true,
			err:                         nil,
		}
	}

	cpusInUseByPodContainer, assignedExist := s.GetCPUSet(string(pod.UID), container.Name)
	if !assignedExist {

		_, baselineExist := s.GetBaselineCPUSet(string(pod.UID), container.Name)
		if baselineExist {
			return resizeFeasibility{
				requestedCPUsByPodContainer: requestedCPUsByPodContainer,
				cpusInUseByPodContainer:     cpuset.New(),
				baselineCPUs:                cpuset.New(),
				skipResize:                  true,
				err: resizeFeasibilityError{
					PodUID:        string(pod.UID),
					ContainerName: container.Name,
					CausedBy:      "inconsistent recorded state, baseline cpus exist while assigned is missing",
				},
			}
		}

		if inExclusiveCPUPool(requestedCPUsQuantity) {
			return resizeFeasibility{
				requestedCPUsByPodContainer: requestedCPUsByPodContainer,
				cpusInUseByPodContainer:     cpuset.New(),
				baselineCPUs:                cpuset.New(),
				skipResize:                  true,
				err: resizeFeasibilityError{
					PodUID:        string(pod.UID),
					ContainerName: container.Name,
					CausedBy:      "cannot move container from shared to exclusive pool, (requested CPUs = " + requestedCPUsQuantity.String() + ")",
				},
			}
		}

		logger.V(2).Info("CPU Manager container-level resource allocation skipped, pod is using shared pool CPUs or recorded state is inconsistent")
		return resizeFeasibility{
			requestedCPUsByPodContainer: requestedCPUsByPodContainer,
			cpusInUseByPodContainer:     cpuset.New(),
			baselineCPUs:                cpuset.New(),
			skipResize:                  true,
			err:                         nil,
		}
	}

	// Known limitation, resize of regular non restartable init-containers, with exclusive CPUs is not supported.
	// TODO: Re-evaluate into later stages
	isNonRestartableInitContainer := !podutil.VisitContainers(&pod.Spec, podutil.InitContainers,
		func(initContainer *v1.Container, _ podutil.ContainerType) (shouldContinue bool) {
			return initContainer.Name != container.Name || podutil.IsRestartableInitContainer(initContainer)
		})

	// Compare milli-CPUs, requestedCPUsByPodContainer is rounded up for a fractional request,
	// so it can be equal to the number of assigned CPUs also when the request changed.
	if isNonRestartableInitContainer && requestedCPUsQuantity.MilliValue() != int64(cpusInUseByPodContainer.Size())*1000 {
		return resizeFeasibility{
			requestedCPUsByPodContainer: requestedCPUsByPodContainer,
			cpusInUseByPodContainer:     cpuset.New(),
			baselineCPUs:                cpuset.New(),
			skipResize:                  true,
			err: resizeFeasibilityError{
				PodUID:        string(pod.UID),
				ContainerName: container.Name,
				CausedBy:      "not allowed to resize non-restartable init-container with exclusively allocated pool, (requestedCPUs = " + requestedCPUsQuantity.String() + ", assignedCPUs = " + cpusInUseByPodContainer.String() + ")",
			},
		}
	}

	baselineCPUs, baselineExist := s.GetBaselineCPUSet(string(pod.UID), container.Name)
	if !baselineExist {
		return resizeFeasibility{
			requestedCPUsByPodContainer: requestedCPUsByPodContainer,
			cpusInUseByPodContainer:     cpuset.New(),
			baselineCPUs:                cpuset.New(),
			skipResize:                  true,
			err: resizeFeasibilityError{
				PodUID:        string(pod.UID),
				ContainerName: container.Name,
				CausedBy:      "inconsistent recorded state, recorded baseline CPUs are missing but assigned CPUs exist",
			},
		}
	}

	if cpusInUseByPodContainer.IsEmpty() {
		return resizeFeasibility{
			requestedCPUsByPodContainer: requestedCPUsByPodContainer,
			cpusInUseByPodContainer:     cpuset.New(),
			baselineCPUs:                cpuset.New(),
			skipResize:                  true,
			err: resizeFeasibilityError{
				PodUID:        string(pod.UID),
				ContainerName: container.Name,
				CausedBy:      "inconsistent recorded state, assigned CPUs are empty",
			},
		}
	}

	if baselineCPUs.IsEmpty() {
		return resizeFeasibility{
			requestedCPUsByPodContainer: requestedCPUsByPodContainer,
			cpusInUseByPodContainer:     cpuset.New(),
			baselineCPUs:                cpuset.New(),
			skipResize:                  true,
			err: resizeFeasibilityError{
				PodUID:        string(pod.UID),
				ContainerName: container.Name,
				CausedBy:      "inconsistent recorded state, baseline CPUs are empty while assigned CPUs exist",
			},
		}
	}

	if cpusInUseByPodContainer.Size() < baselineCPUs.Size() {
		return resizeFeasibility{
			requestedCPUsByPodContainer: requestedCPUsByPodContainer,
			cpusInUseByPodContainer:     cpuset.New(),
			baselineCPUs:                cpuset.New(),
			skipResize:                  true,
			err: resizeFeasibilityError{
				PodUID:        string(pod.UID),
				ContainerName: container.Name,
				CausedBy:      "inconsistent recorded state, baseline CPUs are more than assigned CPUs",
			},
		}
	}

	if !baselineCPUs.IsSubsetOf(cpusInUseByPodContainer) {
		return resizeFeasibility{
			requestedCPUsByPodContainer: requestedCPUsByPodContainer,
			cpusInUseByPodContainer:     cpuset.New(),
			baselineCPUs:                cpuset.New(),
			skipResize:                  true,
			err: resizeFeasibilityError{
				PodUID:        string(pod.UID),
				ContainerName: container.Name,
				CausedBy:      "inconsistent recorded state, baseline CPUs are not a subset of assigned CPUs",
			},
		}
	}

	// Checked before the comparison with the baseline, requestedCPUsByPodContainer is rounded up
	// for a fractional request, so the comparison would report a number of CPUs never requested.
	if !inExclusiveCPUPool(requestedCPUsQuantity) {
		return resizeFeasibility{
			requestedCPUsByPodContainer: requestedCPUsByPodContainer,
			cpusInUseByPodContainer:     cpuset.New(),
			baselineCPUs:                cpuset.New(),
			skipResize:                  true,
			err: resizeFeasibilityError{
				PodUID:        string(pod.UID),
				ContainerName: container.Name,
				CausedBy:      "cannot move container from exclusive to shared pool, (requested CPUs = " + requestedCPUsQuantity.String() + ")",
			},
		}
	}

	baselineCPUsQuantity := baselineCPUs.Size()
	if requestedCPUsByPodContainer < baselineCPUsQuantity {
		return resizeFeasibility{
			requestedCPUsByPodContainer: requestedCPUsByPodContainer,
			cpusInUseByPodContainer:     cpuset.New(),
			baselineCPUs:                cpuset.New(),
			skipResize:                  true,
			err: resizeFeasibilityError{
				PodUID:        string(pod.UID),
				ContainerName: container.Name,
				CausedBy:      "not allowed to reduce container exclusively allocated pool below baseline, (baseline CPUs = " + strconv.Itoa(baselineCPUsQuantity) + ", requested CPUs = " + strconv.Itoa(requestedCPUsByPodContainer) + ")",
			},
		}
	}

	// Known limitation: with the pod scope only one container can resize per operation, see
	// getPodTopologyHintsForResize. A resize of more than one container gets no preference, so it
	// would be allocated without the NUMA alignment that the restricted and single-numa-node
	// policies guarantee. Reject it instead.
	if requestedCPUsByPodContainer != cpusInUseByPodContainer.Size() && p.alignmentRequiredForPodScope() && p.countContainersResizingExclusiveCPUs(logger, s, pod) > 1 {
		return resizeFeasibility{
			requestedCPUsByPodContainer: requestedCPUsByPodContainer,
			cpusInUseByPodContainer:     cpuset.New(),
			baselineCPUs:                cpuset.New(),
			skipResize:                  true,
			err: resizeFeasibilityError{
				PodUID:        string(pod.UID),
				ContainerName: container.Name,
				CausedBy:      "not allowed to resize exclusive CPUs of more than one container in a single operation with the pod scope and the " + p.affinity.GetPolicy().Name() + " topology manager policy",
			},
		}
	}

	return resizeFeasibility{
		requestedCPUsByPodContainer: requestedCPUsByPodContainer,
		cpusInUseByPodContainer:     cpusInUseByPodContainer,
		baselineCPUs:                baselineCPUs,
		skipResize:                  false,
		err:                         nil,
	}
}

// takeByTopologyForResize attempts to satisfy requestedCPUs, as follows:
//   - for scale up, attempts to allocate the necessary
//     additional CPUs from availableCPUs keeping currentlyAllocatedCPUs,
//   - for scale down, attempts to release necessary CPUs from currentlyAllocatedCPUs
//     keeping baselineCPUs.
//
// We don't check if currentlyAllocatedCPUs or baselineCPUs are empty, this was checked at
// checkResizeFeasibility function and returned error for pod container using exclusive CPUs,
// making the resize Infeasible.
func (p *staticPolicy) takeByTopologyForResize(logger klog.Logger, availableCPUs cpuset.CPUSet, requestedCPUs int, currentlyAllocatedCPUs cpuset.CPUSet, baselineCPUs cpuset.CPUSet, minNUMAsFromHint int) (cpuset.CPUSet, error) {

	cpuSortingStrategy := CPUSortingStrategyPacked
	if p.options.DistributeCPUsAcrossCores {
		cpuSortingStrategy = CPUSortingStrategySpread
	}

	if p.options.DistributeCPUsAcrossNUMA {
		cpuGroupSize := 1
		if p.options.FullPhysicalCPUsOnly {
			cpuGroupSize = p.cpuGroupSize
		}
		return takeByTopologyNUMADistributedForResize(logger, p.topology, availableCPUs, requestedCPUs, cpuGroupSize, cpuSortingStrategy, p.options.AlignBySocket, currentlyAllocatedCPUs, baselineCPUs, minNUMAsFromHint)
	}

	return takeByTopologyNUMAPackedForResize(logger, p.topology, availableCPUs, requestedCPUs, cpuSortingStrategy, p.options.PreferAlignByUncoreCacheOption, currentlyAllocatedCPUs, baselineCPUs)
}

func (p *staticPolicy) getTopologyHintsForResize(logger klog.Logger, s state.State, pod *v1.Pod, container *v1.Container) map[string][]topologymanager.TopologyHint {

	if !utilfeature.DefaultFeatureGate.Enabled(features.InPlacePodVerticalScalingExclusiveCPUs) {
		logger.V(2).Info("CPU Manager container-level hint generation skipped, operation not supported by the static CPU manager policy, InPlacePodVerticalScalingExclusiveCPUs is not enabled")
		return nil
	}

	if resourcehelper.IsPodLevelResourcesSet(pod) {
		logger.V(2).Info("CPU Manager container-level hint generation skipped, pod is using pod-level resources which are not supported for resize operations by the static CPU manager policy")
		return nil
	}

	requestedCPUsByPodContainer := p.guaranteedCPUs(logger, pod, container)

	// Number of required CPUs is not an integer or a container is not part of the Guaranteed QoS class.
	// It will be treated by the TopologyManager as having no preference and cause it to ignore this
	// resource when considering pod alignment.
	// In terms of hints, this is equal to: TopologyHints[NUMANodeAffinity: nil, Preferred: true].
	if requestedCPUsByPodContainer == 0 {
		logger.V(2).Info("CPU Manager hint generation skipped, number of required CPUs is not an integer or pod is not part of the Guaranteed QoS class which are not supported for resize operations with static CPU manager policy")
		return nil
	}

	// A resize that checkResizeFeasibility rejects gets no preference. This way the topology
	// manager doesn't reject it with a generic affinity error and Allocate reports the precise
	// reason, e.g. a container moving from the shared to the exclusive pool.
	if feasibility := p.checkResizeFeasibility(logger, s, pod, container); feasibility.err != nil {
		logger.V(2).Info("CPU Manager hint generation skipped, resize is not feasible", "containerName", container.Name, "err", feasibility.err)
		return nil
	}

	retained := cpuset.New()

	// Get a list of available CPUs.
	available := p.GetAvailableCPUs(s)

	// Short circuit to regenerate the same hints if there are already
	// guaranteed CPUs allocated to the Container. This might happen after a
	// kubelet restart, for example.
	if allocated, exists := s.GetCPUSet(string(pod.UID), container.Name); exists {

		// The baseline exists, checkResizeFeasibility fails for assigned CPUs without a baseline.
		baselineCPUs, _ := s.GetBaselineCPUSet(string(pod.UID), container.Name)

		if allocated.Size() != requestedCPUsByPodContainer {
			if allocated.Size() < requestedCPUsByPodContainer {
				retained = retained.Union(allocated)
			} else {
				freeCPUs := available.Union(allocated.Difference(baselineCPUs))
				cpuHints := p.generateCPUTopologyHintsForResize(allocated.Difference(baselineCPUs), baselineCPUs, baselineCPUs, freeCPUs, requestedCPUsByPodContainer)
				logger.Info("TopologyHints generated", "cpuHints", cpuHints)

				return map[string][]topologymanager.TopologyHint{
					string(v1.ResourceCPU): cpuHints,
				}
			}
		} else {
			logger.Info("Regenerating TopologyHints for CPUs already allocated")
			return map[string][]topologymanager.TopologyHint{
				string(v1.ResourceCPU): p.generateCPUTopologyHintsForResize(allocated, cpuset.New(), allocated, available, requestedCPUsByPodContainer),
			}
		}
	}

	// Get a list of reusable CPUs (e.g. CPUs reused from initContainers).
	reusable := retained.Union(getReusableCPUsForResizeByPodContainer(s, pod, container))

	// Generate hints. Outside of regeneration the usable CPUs are exactly the
	// free ones, so the same set drives both feasibility and the Score.
	cpuHints := p.generateCPUTopologyHintsForResize(available, reusable, retained, available, requestedCPUsByPodContainer)
	logger.Info("TopologyHints generated", "cpuHints", cpuHints)

	return map[string][]topologymanager.TopologyHint{
		string(v1.ResourceCPU): cpuHints,
	}
}

// It follows the convention of marking all hints that have the same number of
// bits set as the narrowest matching NUMANodeAffinity with 'Preferred: true', and
// marking all others with 'Preferred: false'.
// On top of that, the hint whose NUMANodeAffinity matches exactly the retained CPUs is marked preferred as well.
// Known limitation for scale-down: the resized allocation must be a subset of the container's current CPUs,
// while the preferred hints follow the narrowest NUMA nodes the node could fit the new request into, not the
// NUMA nodes the container already runs on. If the container's CPUs on the narrowest NUMA nodes are not enough
// for the new request, no preferred hint is generated, which the restricted policy rejects.
// Example: on a node with 2 NUMA nodes of 6 CPUs each (NUMA node 0: {0,2,4,6,8,10}, NUMA node 1: {1,3,5,7,9,11}),
// a container with allocation {0,1,2,3,5,6,7,8} ({0,2,6,8} on NUMA node 0 and {1,3,5,7} on NUMA node 1)
// and baseline {0,6} scales down from 8 to 5 CPUs. 5 CPUs fit into a single NUMA node, so only single NUMA node
// hints are preferred. NUMA node 0 alone is not possible, because the container holds only 4 CPUs there, and
// NUMA node 1 alone is not possible, because the baseline is on NUMA node 0. So only the hint with NUMA node
// mask {0,1} is generated, it is not preferred and the restricted policy rejects it, even though the container
// already runs on both NUMA nodes. The topology manager rejects the resize as infeasible, so it is not retried.
func (p *staticPolicy) generateCPUTopologyHintsForResize(availableCPUs cpuset.CPUSet, reusableCPUs cpuset.CPUSet, retainedCPUs cpuset.CPUSet, freeCPUs cpuset.CPUSet, request int) []topologymanager.TopologyHint {
	// Initialize minAffinitySize to include all NUMA Nodes.
	minAffinitySize := p.topology.CPUDetails.NUMANodes().Size()

	// Resolve once rather than per mask: the answer is a property of the
	// topology manager policy, which does not change while we iterate.
	scoreHints := topologymanager.HintScoresNeeded(p.affinity)

	// Iterate through all combinations of numa nodes bitmask and build hints from them.
	hints := []topologymanager.TopologyHint{}
	bitmask.IterateBitMasks(p.topology.CPUDetails.NUMANodes().List(), func(mask bitmask.BitMask) {
		// First, update minAffinitySize for the current request size.
		cpusInMaskSet := p.topology.CPUDetails.CPUsInNUMANodes(mask.GetBits()...)
		cpusInMask := cpusInMaskSet.Size()
		if cpusInMask >= request && mask.Count() < minAffinitySize {
			minAffinitySize = mask.Count()
		}

		// Then check to see if we have enough CPUs available on the current
		// numa node bitmask to satisfy the CPU request.
		numMatching := 0
		for _, c := range reusableCPUs.List() {
			// Disregard this mask if its NUMANode isn't part of it.
			if !mask.IsSet(p.topology.CPUDetails[c].NUMANodeID) {
				return
			}
			numMatching++
		}

		// Finally, check to see if enough available CPUs remain on the current
		// NUMA node combination to satisfy the CPU request.
		for _, c := range availableCPUs.List() {
			if mask.IsSet(p.topology.CPUDetails[c].NUMANodeID) {
				numMatching++
			}
		}

		// If they don't, then move onto the next combination.
		if numMatching < request {
			return
		}

		// Compute the utilization score for this NUMA combination for resize.
		var score int64
		if scoreHints {
			allocatable := cpusInMaskSet.Difference(p.reservedCPUs).Size()
			free := freeCPUs.Intersection(cpusInMaskSet).Size()
			score = topologymanager.UtilizationScore(int64(allocatable), int64(allocatable-free))
		}

		// Otherwise, create a new hint from the numa node bitmask and add it to the
		// list of hints.  We set all hint preferences to 'false' on the first
		// pass through, and add the computed utilization score for this resize.
		hints = append(hints, topologymanager.TopologyHint{
			NUMANodeAffinity: mask,
			Preferred:        false,
			Score:            score,
		})
	})

	retainedNUMANodes := p.topology.CPUDetails.KeepOnly(retainedCPUs).NUMANodes()
	// Loop back through all hints and update the 'Preferred' field. A hint is
	// considered preferred when any of the following conditions is met:
	// 1. with the AlignBySocket option configured, the hint is socket-aligned;
	// 2. the hint's NUMANodeAffinity matches exactly the retained CPUs;
	// 3. the number of bits set in the hint's NUMANodeAffinity equals minAffinitySize.
	for i := range hints {
		if p.options.AlignBySocket && p.isHintSocketAligned(hints[i], minAffinitySize) {
			hints[i].Preferred = true
			continue
		}
		hintNUMANodes := cpuset.New(hints[i].NUMANodeAffinity.GetBits()...)
		if retainedNUMANodes.Equals(hintNUMANodes) {
			hints[i].Preferred = true
			continue
		}
		if hints[i].NUMANodeAffinity.Count() == minAffinitySize {
			hints[i].Preferred = true
		}
	}

	return hints
}
