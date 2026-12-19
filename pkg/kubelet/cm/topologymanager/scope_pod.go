/*
Copyright 2020 The Kubernetes Authors.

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

	v1 "k8s.io/api/core/v1"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	resourcehelper "k8s.io/component-helpers/resource"
	"k8s.io/klog/v2"
	podutil "k8s.io/kubernetes/pkg/api/v1/pod"
	"k8s.io/kubernetes/pkg/features"
	"k8s.io/kubernetes/pkg/kubelet/cm/admission"
	"k8s.io/kubernetes/pkg/kubelet/cm/containermap"
	"k8s.io/kubernetes/pkg/kubelet/lifecycle"
	"k8s.io/kubernetes/pkg/kubelet/metrics"
)

type podScope struct {
	scope
}

// Ensure podScope implements Scope interface
var _ Scope = &podScope{}

// NewPodScope returns a pod scope.
func NewPodScope(policy Policy) Scope {
	return &podScope{
		scope{
			name:             PodTopologyScope,
			podTopologyHints: podTopologyHints{},
			policy:           policy,
			podMap:           containermap.NewContainerMap(),
		},
	}
}

func (s *podScope) Admit(ctx context.Context, pod *v1.Pod, operation lifecycle.Operation, dryRun bool) lifecycle.PodAdmitResult {
	// If the PodLevelResourceManagers feature is enabled, delegate the resource
	// allocation to the hint providers (CPU and Memory managers) via the AllocatePod call.
	// This is a one-time allocation for the entire pod.
	if utilfeature.DefaultFeatureGate.Enabled(features.PodLevelResourceManagers) && resourcehelper.IsPodLevelResourcesSet(pod) {
		return s.admitUsingPodResources(ctx, pod, operation, dryRun)
	}
	return s.admitUsingContainerResources(ctx, pod, operation, dryRun)
}

func (s *podScope) admitUsingContainerResources(ctx context.Context, pod *v1.Pod, operation lifecycle.Operation, dryRun bool) lifecycle.PodAdmitResult {
	logger := klog.FromContext(ctx)

	bestHint, admit := s.checkAffinity(logger, pod, operation)
	if !admit {
		return admission.GetPodAdmitResult(NewTopologyAffinityError(operation))
	}
	if dryRun {
		return admission.GetPodAdmitResult(nil)
	}

	for container := range podutil.ContainerIter(&pod.Spec, podutil.InitContainers|podutil.Containers) {
		logger.Info("Topology Affinity", "bestHint", bestHint, "pod", klog.KObj(pod), "containerName", container.Name)
		s.setTopologyHints(string(pod.UID), container.Name, bestHint)

		err := s.allocateAlignedResources(ctx, pod, container, operation)
		if err != nil {
			metrics.TopologyManagerAdmissionErrorsTotal.Inc()
			return admission.GetPodAdmitResult(err)
		}
	}

	// An update is counted once it is committed, see CompleteAdmit.
	if operation != lifecycle.UpdateOperation {
		s.updateSuccessMetrics(logger, pod)
	}
	return admission.GetPodAdmitResult(nil)
}

func (s *podScope) admitUsingPodResources(ctx context.Context, pod *v1.Pod, operation lifecycle.Operation, dryRun bool) lifecycle.PodAdmitResult {
	logger := klog.FromContext(ctx)

	bestHint, admit := s.checkAffinity(logger, pod, operation)
	if !admit {
		return admission.GetPodAdmitResult(NewPodLevelTopologyAffinityError("pod with pod-level resources failed admission under pod-scope topology manager", operation))
	}
	if dryRun {
		return admission.GetPodAdmitResult(nil)
	}

	// If the PodLevelResourceManagers feature is enabled, delegate the resource
	// allocation to the hint providers (CPU and Memory managers) via the AllocatePod call.
	// This is a one-time allocation for the entire pod.
	logger.V(4).Info("Calling AllocatePod on hint providers", "pod", klog.KObj(pod))

	// Store the best hint for all containers.
	for container := range podutil.ContainerIter(&pod.Spec, podutil.InitContainers|podutil.Containers) {
		logger.Info("Topology Affinity", "bestHint", bestHint, "pod", klog.KObj(pod), "containerName", container.Name)
		s.setTopologyHints(string(pod.UID), container.Name, bestHint)
	}

	err := s.allocatePodAlignedResources(logger, pod, operation)
	if err != nil {
		logger.Error(err, "Pod-level allocation failed", "pod", klog.KObj(pod))
		metrics.TopologyManagerAdmissionErrorsTotal.Inc()
		return admission.GetPodAdmitResult(err)
	}

	// An update is counted once it is committed, see CompleteAdmit.
	if operation != lifecycle.UpdateOperation {
		s.updateSuccessMetrics(logger, pod)
	}
	return admission.GetPodAdmitResult(nil)
}

func (s *podScope) checkAffinity(logger klog.Logger, pod *v1.Pod, operation lifecycle.Operation) (TopologyHint, bool) {
	// Calculate the best NUMA affinity for the pod as a whole.
	bestHint, admit := s.calculateAffinity(logger, pod, operation)
	logger.Info("Best TopologyHint", "bestHint", bestHint, "pod", klog.KObj(pod), "operation", operation)
	if !admit {
		if IsAlignmentGuaranteed(s.policy) {
			// Increment failure metric only if alignment was guaranteed.
			metrics.ContainerAlignedComputeResourcesFailure.WithLabelValues(metrics.AlignScopePod, metrics.AlignedNUMANode).Inc()
		}
		metrics.TopologyManagerAdmissionErrorsTotal.Inc()

		return TopologyHint{}, false
	}
	return bestHint, true
}

// CompleteAdmit completes the admission of the pod in the hint providers, see
// scope.CompleteAdmit, and counts the aligned pod of an update that was
// admitted. Admit does not count it: an update admitted by the Topology
// Manager can still be rejected by a later admit handler, and it is then
// retried, so it would be counted on every retry without being allocated.
func (s *podScope) CompleteAdmit(ctx context.Context, pod *v1.Pod, operation lifecycle.Operation, result lifecycle.AdmitResult) {
	s.scope.CompleteAdmit(ctx, pod, operation, result)

	if operation != lifecycle.UpdateOperation || result != lifecycle.AdmitSuccess {
		return
	}
	s.updateSuccessMetrics(klog.FromContext(ctx), pod)
}

func (s *podScope) updateSuccessMetrics(logger klog.Logger, pod *v1.Pod) {
	if IsAlignmentGuaranteed(s.policy) {
		// Increment success metric only if alignment was guaranteed.
		logger.V(4).Info("Resource alignment at pod scope guaranteed", "pod", klog.KObj(pod))
		metrics.ContainerAlignedComputeResources.WithLabelValues(metrics.AlignScopePod, metrics.AlignedNUMANode).Inc()
	}
}

func (s *podScope) accumulateProvidersHints(logger klog.Logger, pod *v1.Pod, operation lifecycle.Operation) []map[string][]TopologyHint {
	var providersHints []map[string][]TopologyHint

	for _, provider := range s.hintProviders {
		// Get the TopologyHints for a Pod from a provider.
		hints := provider.GetPodTopologyHints(logger, pod, operation)
		providersHints = append(providersHints, hints)
		logger.Info("TopologyHints", "hints", hints, "pod", klog.KObj(pod), "operation", operation)
	}
	return providersHints
}

func (s *podScope) calculateAffinity(logger klog.Logger, pod *v1.Pod, operation lifecycle.Operation) (TopologyHint, bool) {
	providersHints := s.accumulateProvidersHints(logger, pod, operation)
	bestHint, admit := s.policy.Merge(logger, providersHints)
	logger.Info("PodTopologyHint", "bestHint", bestHint, "pod", klog.KObj(pod), "operation", operation)
	return bestHint, admit
}
