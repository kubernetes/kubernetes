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

package cpumanager

import (
	"runtime"
	"slices"
	"testing"

	"github.com/stretchr/testify/require"
	v1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	"k8s.io/klog/v2"
	"k8s.io/ktesting"

	podutil "k8s.io/kubernetes/pkg/api/v1/pod"
	pkgfeatures "k8s.io/kubernetes/pkg/features"
	"k8s.io/kubernetes/pkg/kubelet/cm/containermap"
	"k8s.io/kubernetes/pkg/kubelet/cm/cpumanager/state"
	"k8s.io/kubernetes/pkg/kubelet/cm/topologymanager"
	"k8s.io/kubernetes/pkg/kubelet/lifecycle"
	"k8s.io/utils/cpuset"
)

// resizingPolicy assigns the CPUs in resized to the containers it allocates,
// and the CPUs in resizedPod to the pods it allocates, moving the difference
// between them and the default CPU set. It returns the CPUs of the containers
// it removes to the default CPU set, except for the CPUs that other containers
// of the pod share with them.
type resizingPolicy struct {
	mockPolicy
	resized    map[string]cpuset.CPUSet
	resizedPod cpuset.CPUSet
	// hintsSaw records the CPUs of the pod visible to each GetTopologyHints call.
	hintsSaw []cpuset.CPUSet
	// hintStates records the state given to each GetTopologyHints and
	// GetPodTopologyHints call.
	hintStates []state.Reader
}

func (p *resizingPolicy) Allocate(_ klog.Logger, s state.State, pod *v1.Pod, container *v1.Container, _ lifecycle.Operation) error {
	target, ok := p.resized[container.Name]
	if !ok {
		return nil
	}
	current, _ := s.GetCPUSet(string(pod.UID), container.Name)
	s.SetCPUSet(string(pod.UID), container.Name, target)
	s.SetDefaultCPUSet(s.GetDefaultCPUSet().Union(current.Difference(target)).Difference(target))
	return nil
}

func (p *resizingPolicy) AllocatePod(_ klog.Logger, s state.State, pod *v1.Pod, _ lifecycle.Operation) error {
	if p.resizedPod.IsEmpty() {
		return nil
	}
	current, _ := s.GetPodCPUSet(string(pod.UID))
	s.SetPodCPUSet(string(pod.UID), p.resizedPod)
	s.SetDefaultCPUSet(s.GetDefaultCPUSet().Union(current.Difference(p.resizedPod)).Difference(p.resizedPod))
	return nil
}

func (p *resizingPolicy) RemoveContainer(_ klog.Logger, s state.State, podUID string, containerName string) error {
	released, ok := s.GetCPUSet(podUID, containerName)
	if !ok {
		return nil
	}
	s.Delete(podUID, containerName)
	if podSet, ok := s.GetPodCPUSet(podUID); ok {
		// The pod-level CPUs are released with the last container of the pod.
		if len(s.GetCPUAssignments()[podUID]) > 0 {
			return nil
		}
		s.DeletePod(podUID)
		released = podSet
	}
	released = released.Difference(assignedPodCPUs(s, podUID))
	s.SetDefaultCPUSet(s.GetDefaultCPUSet().Union(released))
	return nil
}

func (p *resizingPolicy) GetTopologyHints(_ klog.Logger, s state.State, pod *v1.Pod, _ *v1.Container, _ lifecycle.Operation) map[string][]topologymanager.TopologyHint {
	p.hintsSaw = append(p.hintsSaw, assignedPodCPUs(s, string(pod.UID)))
	p.hintStates = append(p.hintStates, s)
	return nil
}

func (p *resizingPolicy) GetPodTopologyHints(_ klog.Logger, s state.State, _ *v1.Pod, _ lifecycle.Operation) map[string][]topologymanager.TopologyHint {
	p.hintStates = append(p.hintStates, s)
	return nil
}

// assignedPodCPUs returns all the CPUs assigned to the pod and its containers.
func assignedPodCPUs(s state.Reader, podUID string) cpuset.CPUSet {
	cpus, _ := s.GetPodCPUSet(podUID)
	for _, cset := range s.GetCPUAssignments()[podUID] {
		cpus = cpus.Union(cset)
	}
	return cpus
}

// writeRecordingState records the writes to the state.
type writeRecordingState struct {
	state.State
	writes []string
}

func (s *writeRecordingState) SetCPUSet(podUID string, containerName string, cset cpuset.CPUSet) {
	s.writes = append(s.writes, "SetCPUSet")
	s.State.SetCPUSet(podUID, containerName, cset)
}

func (s *writeRecordingState) SetDefaultCPUSet(cset cpuset.CPUSet) {
	s.writes = append(s.writes, "SetDefaultCPUSet")
	s.State.SetDefaultCPUSet(cset)
}

func (s *writeRecordingState) SetCPUAssignments(a state.ContainerCPUAssignments) {
	s.writes = append(s.writes, "SetCPUAssignments")
	s.State.SetCPUAssignments(a)
}

func (s *writeRecordingState) ReleaseContainer(podUID, containerName string, releasedCPUSet cpuset.CPUSet) {
	s.writes = append(s.writes, "ReleaseContainer")
	s.State.ReleaseContainer(podUID, containerName, releasedCPUSet)
}

func (s *writeRecordingState) Delete(podUID string, containerName string) {
	s.writes = append(s.writes, "Delete")
	s.State.Delete(podUID, containerName)
}

func (s *writeRecordingState) ClearState() {
	s.writes = append(s.writes, "ClearState")
	s.State.ClearState()
}

func (s *writeRecordingState) SetPodCPUSet(podUID string, cset cpuset.CPUSet) {
	s.writes = append(s.writes, "SetPodCPUSet")
	s.State.SetPodCPUSet(podUID, cset)
}

func (s *writeRecordingState) SetPodCPUAssignments(a state.PodCPUAssignments) {
	s.writes = append(s.writes, "SetPodCPUAssignments")
	s.State.SetPodCPUAssignments(a)
}

func (s *writeRecordingState) DeletePod(podUID string) {
	s.writes = append(s.writes, "DeletePod")
	s.State.DeletePod(podUID)
}

func (s *writeRecordingState) SetCPUBaselines(a state.ContainerCPUBaselines) {
	s.writes = append(s.writes, "SetCPUBaselines")
	s.State.SetCPUBaselines(a)
}

func (s *writeRecordingState) CommitPendingResize(pending state.PendingResize) {
	s.writes = append(s.writes, "CommitPendingResize")
	s.State.CommitPendingResize(pending)
}

const otherPodUID = "other-pod"

func newResizeTestPod(uid types.UID) *v1.Pod {
	return &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{UID: uid, Name: string(uid), Namespace: "ns"},
		Spec:       v1.PodSpec{Containers: []v1.Container{{Name: "c1"}, {Name: "c2"}}},
	}
}

// newResizeTestManager returns a manager where the pod has c1={1,2} and
// c2={3}, another pod has {7} and {4,5,6} are free. All these pods are active.
func newResizeTestManager(logger klog.Logger, policy Policy, pods ...*v1.Pod) *manager {
	s := state.NewMemoryState(logger)
	s.SetCPUSet(string(pods[0].UID), "c1", cpuset.New(1, 2))
	s.SetCPUSet(string(pods[0].UID), "c2", cpuset.New(3))
	s.SetCPUSet(otherPodUID, "c", cpuset.New(7))
	s.SetDefaultCPUSet(cpuset.New(4, 5, 6))
	otherPod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{UID: otherPodUID, Name: otherPodUID, Namespace: "ns"},
		Spec:       v1.PodSpec{Containers: []v1.Container{{Name: "c"}}},
	}
	return &manager{
		policy:          policy,
		state:           s,
		lastUpdateState: state.NewMemoryState(logger),
		containerMap:    containermap.NewContainerMap(),
		sourcesReady:    &sourcesReadyStub{},
		activePods:      func() []*v1.Pod { return append([]*v1.Pod{otherPod}, pods...) },
	}
}

func TestResizeAdmitTransaction(t *testing.T) {
	tests := []struct {
		name    string
		resized map[string]cpuset.CPUSet
		// between changes the state after the resize is prepared, as other pods would.
		between       func(s state.State)
		result        lifecycle.AdmitResult
		expectC1      cpuset.CPUSet
		expectC2      cpuset.CPUSet
		expectDefault cpuset.CPUSet
		// expectCommit tells whether the resize is written to the state.
		expectCommit bool
	}{
		{
			name:          "scale up is committed",
			resized:       map[string]cpuset.CPUSet{"c1": cpuset.New(1, 2, 4)},
			result:        lifecycle.AdmitSuccess,
			expectC1:      cpuset.New(1, 2, 4),
			expectC2:      cpuset.New(3),
			expectDefault: cpuset.New(5, 6),
			expectCommit:  true,
		},
		{
			name:          "scale down is committed",
			resized:       map[string]cpuset.CPUSet{"c1": cpuset.New(1)},
			result:        lifecycle.AdmitSuccess,
			expectC1:      cpuset.New(1),
			expectC2:      cpuset.New(3),
			expectDefault: cpuset.New(2, 4, 5, 6),
			expectCommit:  true,
		},
		{
			name:          "a failure leaves the state untouched",
			resized:       map[string]cpuset.CPUSet{"c1": cpuset.New(1, 2, 4)},
			result:        lifecycle.AdmitFailure,
			expectC1:      cpuset.New(1, 2),
			expectC2:      cpuset.New(3),
			expectDefault: cpuset.New(4, 5, 6),
		},
		{
			name:    "the commit keeps the CPUs released meanwhile",
			resized: map[string]cpuset.CPUSet{"c1": cpuset.New(1, 2, 4)},
			between: func(s state.State) {
				s.Delete(otherPodUID, "c")
				s.SetDefaultCPUSet(s.GetDefaultCPUSet().Union(cpuset.New(7)))
			},
			result:        lifecycle.AdmitSuccess,
			expectC1:      cpuset.New(1, 2, 4),
			expectC2:      cpuset.New(3),
			expectDefault: cpuset.New(5, 6, 7),
			expectCommit:  true,
		},
		{
			name:    "a CPU taken meanwhile leaves the assignment unchanged",
			resized: map[string]cpuset.CPUSet{"c1": cpuset.New(1, 2, 4)},
			between: func(s state.State) {
				s.SetCPUSet(otherPodUID, "c", cpuset.New(4, 7))
				s.SetDefaultCPUSet(s.GetDefaultCPUSet().Difference(cpuset.New(4)))
			},
			result:        lifecycle.AdmitSuccess,
			expectC1:      cpuset.New(1, 2),
			expectC2:      cpuset.New(3),
			expectDefault: cpuset.New(5, 6),
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			logger, ctx := ktesting.NewTestContext(t)
			pod := newResizeTestPod("pod")
			policy := &resizingPolicy{resized: tc.resized}
			m := newResizeTestManager(logger, policy, pod)

			for container := range podutil.ContainerIter(&pod.Spec, podutil.InitContainers|podutil.Containers) {
				m.GetTopologyHints(logger, pod, container, lifecycle.UpdateOperation)
				require.NoError(t, m.Allocate(ctx, pod, container, lifecycle.UpdateOperation))
			}
			c1, _ := m.State().GetCPUSet(string(pod.UID), "c1")
			require.True(t, c1.Equals(cpuset.New(1, 2)), "the resize must not change the state before it is committed, c1 is %s", c1)
			require.Len(t, policy.hintsSaw, len(pod.Spec.Containers), "the hints of every container must reach the policy")
			// c2 keeps {3}, and its hints see c1 as prepared by the resize.
			prepared := tc.resized["c1"].Union(cpuset.New(3))
			require.True(t, policy.hintsSaw[1].Equals(prepared), "the hints of c2 must see what was prepared for c1, expected %s, saw %s", prepared, policy.hintsSaw[1])
			for _, s := range policy.hintStates {
				require.NotSame(t, m.State(), s, "the hints of a resize must not be computed on the state")
			}

			if tc.between != nil {
				tc.between(m.state)
			}
			recorder := &writeRecordingState{State: m.state}
			m.state = recorder
			m.CompleteAdmit(ctx, pod, lifecycle.UpdateOperation, tc.result)
			if tc.expectCommit {
				require.Equal(t, []string{"CommitPendingResize"}, recorder.writes, "the commit must write the state once")
			} else {
				require.Empty(t, recorder.writes, "the state must not be written")
			}

			c1, _ = m.State().GetCPUSet(string(pod.UID), "c1")
			require.True(t, tc.expectC1.Equals(c1), "expected c1 %s, got %s", tc.expectC1, c1)
			c2, _ := m.State().GetCPUSet(string(pod.UID), "c2")
			require.True(t, tc.expectC2.Equals(c2), "expected c2 %s, got %s", tc.expectC2, c2)
			require.True(t, tc.expectDefault.Equals(m.state.GetDefaultCPUSet()), "expected default %s, got %s", tc.expectDefault, m.state.GetDefaultCPUSet())
			require.Nil(t, m.pendingResize, "CompleteAdmit must end the transaction")
		})
	}
}

func TestResizeAdmitTransactionPodLevel(t *testing.T) {
	tests := []struct {
		name          string
		resizedPod    cpuset.CPUSet
		result        lifecycle.AdmitResult
		expectPod     cpuset.CPUSet
		expectDefault cpuset.CPUSet
	}{
		{
			name:          "scale up is committed",
			resizedPod:    cpuset.New(1, 2, 3, 4, 5),
			result:        lifecycle.AdmitSuccess,
			expectPod:     cpuset.New(1, 2, 3, 4, 5),
			expectDefault: cpuset.New(6),
		},
		{
			name:          "scale down is committed",
			resizedPod:    cpuset.New(1, 2, 3),
			result:        lifecycle.AdmitSuccess,
			expectPod:     cpuset.New(1, 2, 3),
			expectDefault: cpuset.New(4, 5, 6),
		},
		{
			name:          "a failed scale up leaves the state untouched",
			resizedPod:    cpuset.New(1, 2, 3, 4, 5),
			result:        lifecycle.AdmitFailure,
			expectPod:     cpuset.New(1, 2, 3, 4),
			expectDefault: cpuset.New(5, 6),
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			logger, ctx := ktesting.NewTestContext(t)
			pod := newResizeTestPod("pod")
			policy := &resizingPolicy{resizedPod: tc.resizedPod}
			m := newResizeTestManager(logger, policy, pod)
			// The pod-level assignment holds the CPUs of its containers and CPU 4,
			// which none of them uses.
			m.state.SetPodCPUSet(string(pod.UID), cpuset.New(1, 2, 3, 4))
			m.state.SetDefaultCPUSet(cpuset.New(5, 6))

			m.GetPodTopologyHints(logger, pod, lifecycle.UpdateOperation)
			require.NoError(t, m.AllocatePod(logger, pod, lifecycle.UpdateOperation))
			podSet, _ := m.State().GetPodCPUSet(string(pod.UID))
			require.True(t, podSet.Equals(cpuset.New(1, 2, 3, 4)), "the resize must not change the state before it is committed, the pod has %s", podSet)
			require.Len(t, policy.hintStates, 1, "GetPodTopologyHints must reach the policy")
			require.Same(t, m.pendingResize.scratch, policy.hintStates[0], "the pod hints of a resize must be computed on the scratch state")

			m.CompleteAdmit(ctx, pod, lifecycle.UpdateOperation, tc.result)

			podSet, _ = m.State().GetPodCPUSet(string(pod.UID))
			require.True(t, tc.expectPod.Equals(podSet), "expected pod %s, got %s", tc.expectPod, podSet)
			require.True(t, tc.expectDefault.Equals(m.state.GetDefaultCPUSet()), "expected default %s, got %s", tc.expectDefault, m.state.GetDefaultCPUSet())
			require.Nil(t, m.pendingResize, "CompleteAdmit must end the transaction")
		})
	}
}

// TestResizeAdmitTransactionContainerRemoved checks that the commit does not
// restore an assignment that was removed from the state after the resize of
// its pod was prepared, as when the pod terminates during the admission.
func TestResizeAdmitTransactionContainerRemoved(t *testing.T) {
	tests := []struct {
		name string
		// resized and resizedPod are the resize prepared by the policy.
		resized    map[string]cpuset.CPUSet
		resizedPod cpuset.CPUSet
		// podLevel gives the pod the pod-level assignment {1,2,3,4}, which
		// leaves {5,6} free.
		podLevel bool
		// initContainers gives the pod the init container init={1,2}, which
		// shares its CPUs with c1, and the restartable init container
		// sidecar={4}, which leaves {5,6} free.
		initContainers bool
		// active are the containers still in the spec of the pod when the stale
		// state is removed. The pod is not active anymore if there are none.
		active []string
		result lifecycle.AdmitResult
		// expect are the assignments of the containers of the pod. A container
		// that is not listed must have no assignment.
		expect        map[string]cpuset.CPUSet
		expectDefault cpuset.CPUSet
		// expectCommit tells whether the resize is written to the state.
		expectCommit bool
	}{
		{
			name:          "a pod that is not active anymore is not restored",
			resized:       map[string]cpuset.CPUSet{"c1": cpuset.New(1, 2, 4)},
			result:        lifecycle.AdmitSuccess,
			expectDefault: cpuset.New(1, 2, 3, 4, 5, 6),
		},
		{
			name:          "a removed container is not restored, the resize of the other one is committed",
			resized:       map[string]cpuset.CPUSet{"c1": cpuset.New(1, 2, 4)},
			active:        []string{"c1"},
			result:        lifecycle.AdmitSuccess,
			expect:        map[string]cpuset.CPUSet{"c1": cpuset.New(1, 2, 4)},
			expectDefault: cpuset.New(3, 5, 6),
			expectCommit:  true,
		},
		{
			name:          "a failure keeps the removal",
			resized:       map[string]cpuset.CPUSet{"c1": cpuset.New(1, 2, 4)},
			active:        []string{"c1"},
			result:        lifecycle.AdmitFailure,
			expect:        map[string]cpuset.CPUSet{"c1": cpuset.New(1, 2)},
			expectDefault: cpuset.New(3, 4, 5, 6),
		},
		{
			name:          "the pod-level assignment of a pod that is not active anymore is not restored",
			resizedPod:    cpuset.New(1, 2, 3, 4, 5),
			podLevel:      true,
			result:        lifecycle.AdmitSuccess,
			expectDefault: cpuset.New(1, 2, 3, 4, 5, 6),
		},
		{
			name:           "the init containers of a pod that is not active anymore are not restored",
			resized:        map[string]cpuset.CPUSet{"c1": cpuset.New(1, 2, 5), "sidecar": cpuset.New(4, 6)},
			initContainers: true,
			result:         lifecycle.AdmitSuccess,
			expectDefault:  cpuset.New(1, 2, 3, 4, 5, 6),
		},
		{
			name:           "a removed init container is not restored, the CPUs it shares stay assigned",
			resized:        map[string]cpuset.CPUSet{"sidecar": cpuset.New(4, 6)},
			initContainers: true,
			active:         []string{"sidecar", "c1", "c2"},
			result:         lifecycle.AdmitSuccess,
			expect: map[string]cpuset.CPUSet{
				"sidecar": cpuset.New(4, 6),
				"c1":      cpuset.New(1, 2),
				"c2":      cpuset.New(3),
			},
			expectDefault: cpuset.New(5),
			expectCommit:  true,
		},
		{
			name:           "the pod-level assignment of a pod with init containers that is not active anymore is not restored",
			resizedPod:     cpuset.New(1, 2, 3, 4, 5),
			podLevel:       true,
			initContainers: true,
			result:         lifecycle.AdmitSuccess,
			expectDefault:  cpuset.New(1, 2, 3, 4, 5, 6),
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			logger, ctx := ktesting.NewTestContext(t)
			pod := newResizeTestPod("pod")
			podUID := string(pod.UID)
			m := newResizeTestManager(logger, &resizingPolicy{resized: tc.resized, resizedPod: tc.resizedPod}, pod)
			if tc.initContainers {
				restartAlways := v1.ContainerRestartPolicyAlways
				pod.Spec.InitContainers = []v1.Container{{Name: "init"}, {Name: "sidecar", RestartPolicy: &restartAlways}}
				m.state.SetCPUSet(podUID, "init", cpuset.New(1, 2))
				m.state.SetCPUSet(podUID, "sidecar", cpuset.New(4))
				m.state.SetDefaultCPUSet(cpuset.New(5, 6))
			}
			if tc.podLevel {
				m.state.SetPodCPUSet(podUID, cpuset.New(1, 2, 3, 4))
				m.state.SetDefaultCPUSet(cpuset.New(5, 6))
			}

			require.NoError(t, m.AllocatePod(logger, pod, lifecycle.UpdateOperation))
			for container := range podutil.ContainerIter(&pod.Spec, podutil.InitContainers|podutil.Containers) {
				require.NoError(t, m.Allocate(ctx, pod, container, lifecycle.UpdateOperation))
			}
			require.NotNil(t, m.pendingResize, "the resize must be prepared")

			// The stale state is removed before the admission is completed.
			activePods := m.activePods
			m.activePods = func() []*v1.Pod {
				var active []*v1.Pod
				for _, p := range activePods() {
					if p.UID != pod.UID {
						active = append(active, p)
						continue
					}
					if len(tc.active) == 0 {
						continue
					}
					p = p.DeepCopy()
					removed := func(c v1.Container) bool { return !slices.Contains(tc.active, c.Name) }
					p.Spec.InitContainers = slices.DeleteFunc(p.Spec.InitContainers, removed)
					p.Spec.Containers = slices.DeleteFunc(p.Spec.Containers, removed)
					active = append(active, p)
				}
				return active
			}
			m.removeStaleState(logger)

			recorder := &writeRecordingState{State: m.state}
			m.state = recorder
			m.CompleteAdmit(ctx, pod, lifecycle.UpdateOperation, tc.result)
			if tc.expectCommit {
				require.Equal(t, []string{"CommitPendingResize"}, recorder.writes, "the commit must write the state once")
			} else {
				require.Empty(t, recorder.writes, "the state must not be written")
			}

			for container := range podutil.ContainerIter(&pod.Spec, podutil.InitContainers|podutil.Containers) {
				cset, ok := m.State().GetCPUSet(podUID, container.Name)
				expected, assigned := tc.expect[container.Name]
				if !assigned {
					require.False(t, ok, "%s must have no assignment, got %s", container.Name, cset)
					continue
				}
				require.True(t, ok && expected.Equals(cset), "expected %s %s, got %s", container.Name, expected, cset)
			}
			podSet, ok := m.State().GetPodCPUSet(podUID)
			require.False(t, ok, "the pod must have no pod-level assignment, got %s", podSet)
			require.True(t, tc.expectDefault.Equals(m.State().GetDefaultCPUSet()), "expected default %s, got %s", tc.expectDefault, m.State().GetDefaultCPUSet())
			require.Nil(t, m.pendingResize, "CompleteAdmit must end the transaction")
		})
	}
}

// TestResizeAdmitTransactionDeletedAssignment checks that a resize is not
// committed, not even in part, if an assignment of the pod was deleted on the
// scratch state, which the commit does not support.
func TestResizeAdmitTransactionDeletedAssignment(t *testing.T) {
	tests := []struct {
		name string
		// podLevel gives the pod the pod-level assignment {1,2,3,4}, which
		// leaves {5,6} free.
		podLevel bool
		// deleteAssignment deletes an assignment of the pod on the scratch
		// state, as a policy could do while it allocates the resize.
		deleteAssignment func(scratch state.State, podUID string)
	}{
		{
			name:             "a container assignment",
			deleteAssignment: func(scratch state.State, podUID string) { scratch.Delete(podUID, "c2") },
		},
		{
			name:             "the pod-level assignment",
			podLevel:         true,
			deleteAssignment: func(scratch state.State, podUID string) { scratch.DeletePod(podUID) },
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			logger, ctx := ktesting.NewTestContext(t)
			pod := newResizeTestPod("pod")
			podUID := string(pod.UID)
			m := newResizeTestManager(logger, &resizingPolicy{resized: map[string]cpuset.CPUSet{"c1": cpuset.New(1, 2, 4)}}, pod)
			if tc.podLevel {
				m.state.SetPodCPUSet(podUID, cpuset.New(1, 2, 3, 4))
				m.state.SetDefaultCPUSet(cpuset.New(5, 6))
			}

			require.NoError(t, m.AllocatePod(logger, pod, lifecycle.UpdateOperation))
			for container := range podutil.ContainerIter(&pod.Spec, podutil.InitContainers|podutil.Containers) {
				require.NoError(t, m.Allocate(ctx, pod, container, lifecycle.UpdateOperation))
			}
			require.NotNil(t, m.pendingResize, "the resize must be prepared")
			tc.deleteAssignment(m.pendingResize.scratch, podUID)

			recorder := &writeRecordingState{State: m.state}
			m.state = recorder
			m.CompleteAdmit(ctx, pod, lifecycle.UpdateOperation, lifecycle.AdmitSuccess)
			require.Empty(t, recorder.writes, "the state must not be written")
			cset, _ := m.State().GetCPUSet(podUID, "c1")
			require.True(t, cpuset.New(1, 2).Equals(cset), "expected c1 1-2, got %s", cset)
			require.Nil(t, m.pendingResize, "CompleteAdmit must end the transaction")
		})
	}
}

// TestCompleteAdmitEndsTransaction checks that the next resize admission of the
// pod starts from the state, not from the scratch state of the completed one.
func TestCompleteAdmitEndsTransaction(t *testing.T) {
	for _, result := range []lifecycle.AdmitResult{lifecycle.AdmitSuccess, lifecycle.AdmitFailure} {
		t.Run(string(result), func(t *testing.T) {
			logger, ctx := ktesting.NewTestContext(t)
			pod := newResizeTestPod("pod")
			policy := &resizingPolicy{resized: map[string]cpuset.CPUSet{"c1": cpuset.New(1, 2, 4)}}
			m := newResizeTestManager(logger, policy, pod)
			m.GetTopologyHints(logger, pod, &pod.Spec.Containers[0], lifecycle.UpdateOperation)
			require.NoError(t, m.Allocate(ctx, pod, &pod.Spec.Containers[0], lifecycle.UpdateOperation))
			m.CompleteAdmit(ctx, pod, lifecycle.UpdateOperation, result)

			m.GetTopologyHints(logger, pod, &pod.Spec.Containers[0], lifecycle.UpdateOperation)
			require.Len(t, policy.hintStates, 2, "the hints must reach the policy")
			require.NotSame(t, policy.hintStates[0], policy.hintStates[1], "the next admission must not reuse the scratch state of the completed one")
			expected := assignedPodCPUs(m.State(), string(pod.UID))
			require.True(t, policy.hintsSaw[1].Equals(expected), "the next admission must start from the state %s, saw %s", expected, policy.hintsSaw[1])
		})
	}
}

// TestResizeAdmitTransactionOfAnotherPod is a defensive test of conditions that
// should never happen: the allocation manager admits one pod at a time and
// completes every admission before it starts the next one. If a transaction is
// left uncompleted anyway, the next admission of another pod discards it without
// applying it, both when it starts a transaction and when it is only completed.
// As it checks the transaction itself, it reads the internal fields of the manager.
func TestResizeAdmitTransactionOfAnotherPod(t *testing.T) {
	for _, result := range []lifecycle.AdmitResult{lifecycle.AdmitSuccess, lifecycle.AdmitFailure} {
		t.Run(string(result), func(t *testing.T) {
			logger, ctx := ktesting.NewTestContext(t)
			pod := newResizeTestPod("pod")
			another := newResizeTestPod("another")
			m := newResizeTestManager(logger, &resizingPolicy{resized: map[string]cpuset.CPUSet{"c1": cpuset.New(1, 2, 4)}}, pod, another)

			require.NoError(t, m.Allocate(ctx, pod, &pod.Spec.Containers[0], lifecycle.UpdateOperation))
			// The transaction of pod is never completed, so the one of another replaces it.
			require.NoError(t, m.Allocate(ctx, another, &another.Spec.Containers[1], lifecycle.UpdateOperation))
			require.Equal(t, string(another.UID), m.pendingResize.podUID)

			// The transaction of another is never completed either, so completing
			// an admission of pod discards it.
			recorder := &writeRecordingState{State: m.state}
			m.state = recorder
			m.CompleteAdmit(ctx, pod, lifecycle.UpdateOperation, result)
			require.Nil(t, m.pendingResize, "the stale transaction must be discarded")
			require.Empty(t, recorder.writes, "the discarded resize must not be committed")

			c1, _ := m.State().GetCPUSet(string(pod.UID), "c1")
			require.True(t, c1.Equals(cpuset.New(1, 2)), "the discarded resize must not be committed, c1 is %s", c1)
		})
	}
}

func TestAddAdmitWithoutTransaction(t *testing.T) {
	logger, ctx := ktesting.NewTestContext(t)
	pod := newResizeTestPod("pod")
	policy := &resizingPolicy{resized: map[string]cpuset.CPUSet{"c1": cpuset.New(1, 2, 4)}}
	m := newResizeTestManager(logger, policy, pod)

	m.GetTopologyHints(logger, pod, &pod.Spec.Containers[0], lifecycle.AddOperation)
	m.GetPodTopologyHints(logger, pod, lifecycle.AddOperation)
	require.Len(t, policy.hintStates, 2, "the hints must reach the policy")
	for _, s := range policy.hintStates {
		require.Same(t, m.State(), s, "the hints of an added pod must be computed on the state")
	}
	require.NoError(t, m.Allocate(ctx, pod, &pod.Spec.Containers[0], lifecycle.AddOperation))
	require.Nil(t, m.pendingResize)
	c1, _ := m.state.GetCPUSet(string(pod.UID), "c1")
	require.True(t, c1.Equals(cpuset.New(1, 2, 4)), "the allocation must be applied to the state, c1 is %s", c1)

	m.CompleteAdmit(ctx, pod, lifecycle.AddOperation, lifecycle.AdmitSuccess)
	m.CompleteAdmit(ctx, pod, lifecycle.AddOperation, lifecycle.AdmitFailure)
	c1, _ = m.State().GetCPUSet(string(pod.UID), "c1")
	require.True(t, c1.Equals(cpuset.New(1, 2, 4)), "the transaction must not change the allocation, c1 is %s", c1)
}

// TestCompleteAdmitWithoutTransaction completes the admission of a resize for
// which nothing was prepared, as when an earlier admit handler rejects the pod.
func TestCompleteAdmitWithoutTransaction(t *testing.T) {
	for _, result := range []lifecycle.AdmitResult{lifecycle.AdmitSuccess, lifecycle.AdmitFailure} {
		t.Run(string(result), func(t *testing.T) {
			logger, ctx := ktesting.NewTestContext(t)
			pod := newResizeTestPod("pod")
			m := newResizeTestManager(logger, &resizingPolicy{}, pod)
			recorder := &writeRecordingState{State: m.state}
			m.state = recorder

			m.CompleteAdmit(ctx, pod, lifecycle.UpdateOperation, result)

			require.Empty(t, recorder.writes, "the state must not be written")
			c1, _ := m.State().GetCPUSet(string(pod.UID), "c1")
			require.True(t, c1.Equals(cpuset.New(1, 2)), "expected c1 to keep its CPUs, got %s", c1)
			require.True(t, m.State().GetDefaultCPUSet().Equals(cpuset.New(4, 5, 6)), "expected default 4-6, got %s", m.State().GetDefaultCPUSet())
		})
	}
}

// TestResizeWithStaticPolicy checks the resize transaction with the static
// policy. With InPlacePodVerticalScalingExclusiveCPUs disabled, the policy skips
// an update, so admitting a resize leaves the state exactly as before. With the
// feature gate enabled, the resize is applied only if the admission succeeds.
func TestResizeWithStaticPolicy(t *testing.T) {
	if runtime.GOOS == "windows" {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.WindowsCPUAndMemoryAffinity, true)
	}

	tests := []struct {
		name                string
		exclusiveCPUsResize bool
		result              lifecycle.AdmitResult
		expectResized       bool
	}{
		{name: "feature gate disabled, success", result: lifecycle.AdmitSuccess},
		{name: "feature gate disabled, failure", result: lifecycle.AdmitFailure},
		{name: "feature gate enabled, success", exclusiveCPUsResize: true, result: lifecycle.AdmitSuccess, expectResized: true},
		{name: "feature gate enabled, failure", exclusiveCPUsResize: true, result: lifecycle.AdmitFailure},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.InPlacePodVerticalScalingExclusiveCPUs, tc.exclusiveCPUsResize)
			logger, ctx := ktesting.NewTestContext(t)
			policy, err := NewStaticPolicy(logger, topoSingleSocketHT, 1, cpuset.New(), topologymanager.NewFakeManager(logger), nil)
			require.NoError(t, err)
			pod := makePod("pod", "c1", "2", "2")
			m := &manager{
				policy:          policy,
				state:           state.NewMemoryState(logger),
				lastUpdateState: state.NewMemoryState(logger),
				containerMap:    containermap.NewContainerMap(),
				sourcesReady:    &sourcesReadyStub{},
				activePods:      func() []*v1.Pod { return []*v1.Pod{pod} },
			}
			require.NoError(t, policy.Start(logger, m.state))
			require.NoError(t, m.Allocate(ctx, pod, &pod.Spec.Containers[0], lifecycle.AddOperation))
			c1, _ := m.State().GetCPUSet("pod", "c1")
			require.Equal(t, 2, c1.Size(), "the pod must get exclusive CPUs, c1 is %s", c1)
			before := cloneState(logger, m.State())

			resized := makePod("pod", "c1", "4", "4")
			m.GetTopologyHints(logger, resized, &resized.Spec.Containers[0], lifecycle.UpdateOperation)
			require.NoError(t, m.Allocate(ctx, resized, &resized.Spec.Containers[0], lifecycle.UpdateOperation))
			require.Equal(t, before.GetCPUAssignments(), m.State().GetCPUAssignments(), "the resize must not change the state before it is committed")
			m.CompleteAdmit(ctx, resized, lifecycle.UpdateOperation, tc.result)

			if !tc.expectResized {
				require.Equal(t, before.GetCPUAssignments(), m.State().GetCPUAssignments(), "assignments")
				require.True(t, before.GetDefaultCPUSet().Equals(m.State().GetDefaultCPUSet()), "expected default %s, got %s", before.GetDefaultCPUSet(), m.State().GetDefaultCPUSet())
				return
			}
			resizedC1, _ := m.State().GetCPUSet("pod", "c1")
			require.Equal(t, 4, resizedC1.Size(), "c1 must get the resized number of CPUs, got %s", resizedC1)
			require.True(t, c1.IsSubsetOf(resizedC1), "c1 must keep %s, got %s", c1, resizedC1)
			expectDefault := before.GetDefaultCPUSet().Difference(resizedC1)
			require.True(t, expectDefault.Equals(m.State().GetDefaultCPUSet()), "expected default %s, got %s", expectDefault, m.State().GetDefaultCPUSet())
		})
	}
}

// TestResizeWithStaticPolicyPartialFailure checks that the resize of a pod
// changes nothing when the static policy allocates the resize of one container,
// but fails to allocate the resize of the next one: the first resize stays on
// the scratch state, which the failed admission drops.
func TestResizeWithStaticPolicyPartialFailure(t *testing.T) {
	if runtime.GOOS == "windows" {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.WindowsCPUAndMemoryAffinity, true)
	}
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, pkgfeatures.InPlacePodVerticalScalingExclusiveCPUs, true)
	logger, ctx := ktesting.NewTestContext(t)
	// 8 CPUs, CPU 0 is reserved.
	policy, err := NewStaticPolicy(logger, topoSingleSocketHT, 1, cpuset.New(), topologymanager.NewFakeManager(logger), nil)
	require.NoError(t, err)
	pod := makeMultiContainerPod(nil, []struct{ request, limit string }{{"2", "2"}, {"2", "2"}})
	m := &manager{
		policy:          policy,
		state:           state.NewMemoryState(logger),
		lastUpdateState: state.NewMemoryState(logger),
		containerMap:    containermap.NewContainerMap(),
		sourcesReady:    &sourcesReadyStub{},
		activePods:      func() []*v1.Pod { return []*v1.Pod{pod} },
	}
	require.NoError(t, policy.Start(logger, m.state))
	for i := range pod.Spec.Containers {
		require.NoError(t, m.Allocate(ctx, pod, &pod.Spec.Containers[i], lifecycle.AddOperation))
	}
	before := cloneState(logger, m.State())
	free := before.GetDefaultCPUSet().Difference(cpuset.New(0))
	require.Equal(t, 3, free.Size(), "3 CPUs must stay free, got %s", free)

	// Each container asks for 2 more CPUs: the first one gets 2 of the 3 free
	// CPUs, so there is not enough left for the second one.
	resized := makeMultiContainerPod(nil, []struct{ request, limit string }{{"4", "4"}, {"4", "4"}})
	for i := range resized.Spec.Containers {
		m.GetTopologyHints(logger, resized, &resized.Spec.Containers[i], lifecycle.UpdateOperation)
	}
	require.NoError(t, m.Allocate(ctx, resized, &resized.Spec.Containers[0], lifecycle.UpdateOperation))
	require.Error(t, m.Allocate(ctx, resized, &resized.Spec.Containers[1], lifecycle.UpdateOperation))
	require.Equal(t, before.GetCPUAssignments(), m.State().GetCPUAssignments(), "the resize must not change the state before it is committed")
	m.CompleteAdmit(ctx, resized, lifecycle.UpdateOperation, lifecycle.AdmitFailure)

	require.Equal(t, before.GetCPUAssignments(), m.State().GetCPUAssignments(), "assignments")
	require.True(t, before.GetDefaultCPUSet().Equals(m.State().GetDefaultCPUSet()), "expected default %s, got %s", before.GetDefaultCPUSet(), m.State().GetDefaultCPUSet())
}
