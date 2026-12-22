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

package preemption

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	v1 "k8s.io/api/core/v1"
	schedulingv1beta1 "k8s.io/api/scheduling/v1beta1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/apimachinery/pkg/util/validation/field"
	"k8s.io/apimachinery/pkg/util/wait"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/client-go/informers"
	clientsetfake "k8s.io/client-go/kubernetes/fake"
	"k8s.io/client-go/kubernetes/scheme"
	clienttesting "k8s.io/client-go/testing"
	"k8s.io/client-go/tools/events"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	componentmetrics "k8s.io/component-base/metrics"
	"k8s.io/component-base/metrics/testutil"
	"k8s.io/component-helpers/resource"
	"k8s.io/klog/v2"
	"k8s.io/klog/v2/ktesting"
	extenderv1 "k8s.io/kube-scheduler/extender/v1"
	fwk "k8s.io/kube-scheduler/framework"
	"k8s.io/kubernetes/pkg/features"
	apicache "k8s.io/kubernetes/pkg/scheduler/backend/api_cache"
	apidispatcher "k8s.io/kubernetes/pkg/scheduler/backend/api_dispatcher"
	internalcache "k8s.io/kubernetes/pkg/scheduler/backend/cache"
	internalqueue "k8s.io/kubernetes/pkg/scheduler/backend/queue"
	"k8s.io/kubernetes/pkg/scheduler/framework"
	apicalls "k8s.io/kubernetes/pkg/scheduler/framework/api_calls"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/defaultbinder"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/feature"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/queuesort"
	frameworkruntime "k8s.io/kubernetes/pkg/scheduler/framework/runtime"
	"k8s.io/kubernetes/pkg/scheduler/metrics"
	st "k8s.io/kubernetes/pkg/scheduler/testing"
	tf "k8s.io/kubernetes/pkg/scheduler/testing/framework"
)

type fakeHandleForLister struct {
	fwk.Handle
	informerFactory informers.SharedInformerFactory
	snapshot        fwk.SharedLister
}

func (f *fakeHandleForLister) SharedInformerFactory() informers.SharedInformerFactory {
	return f.informerFactory
}

func (f *fakeHandleForLister) SnapshotSharedLister() fwk.SharedLister {
	return f.snapshot
}

func TestIsPodRunningPreemption(t *testing.T) {
	var (
		victim1 = st.MakePod().Namespace("ns").Name("victim1").UID("victim1").
			Node("node").SchedulerName("sch").Priority(midPriority).
			Containers([]v1.Container{st.MakeContainer().Name("container1").Obj()}).
			Obj()

		victim2 = st.MakePod().Namespace("ns").Name("victim2").UID("victim2").
			Node("node").SchedulerName("sch").Priority(midPriority).
			Containers([]v1.Container{st.MakeContainer().Name("container1").Obj()}).
			Obj()

		victimWithDeletionTimestamp = st.MakePod().Namespace("ns").Name("victim-deleted").UID("victim-deleted").
						Node("node").SchedulerName("sch").Priority(midPriority).
						Terminating().
						Containers([]v1.Container{st.MakeContainer().Name("container1").Obj()}).
						Obj()
	)

	tests := []struct {
		name            string
		preemptorUID    types.UID
		preemptingSet   sets.Set[types.UID]
		lastVictimSet   map[types.UID]pendingVictim
		podsInPodLister map[string]*v1.Pod
		// draPreemption means that DRAPreemption was enabled when the
		// preemptors in preemptingSet started to preempt.
		draPreemption  bool
		expectedResult bool
		// expectedNeedsActivation is whether the executor recorded that it
		// has to activate the preemptor when it is done (DRAPreemption).
		expectedNeedsActivation bool
	}{
		{
			name:           "preemptor not in preemptingSet",
			preemptorUID:   "preemptor",
			preemptingSet:  sets.New[types.UID](),
			lastVictimSet:  map[types.UID]pendingVictim{},
			expectedResult: false,
		},
		{
			name:          "preemptor not in preemptingSet, lastVictimSet not empty",
			preemptorUID:  "preemptor",
			preemptingSet: sets.New[types.UID](),
			lastVictimSet: map[types.UID]pendingVictim{
				"preemptor": {
					namespace: "ns",
					name:      "victim1",
				},
			},
			expectedResult: false,
		},
		{
			name:          "preemptor in preemptingSet, no lastVictim for preemptor",
			preemptorUID:  "preemptor",
			preemptingSet: sets.New[types.UID]("preemptor"),
			lastVictimSet: map[types.UID]pendingVictim{
				"otherPod": {
					namespace: "ns",
					name:      "victim1",
				},
			},
			expectedResult: true,
		},
		{
			name:          "preemptor in preemptingSet, victim in lastVictimSet, not in PodLister",
			preemptorUID:  "preemptor",
			preemptingSet: sets.New[types.UID]("preemptor"),
			lastVictimSet: map[types.UID]pendingVictim{
				"preemptor": {
					namespace: "ns",
					name:      "victim1",
				},
			},
			podsInPodLister: map[string]*v1.Pod{},
			expectedResult:  false,
		},
		{
			name:          "preemptor in preemptingSet, victim in lastVictimSet and in PodLister",
			preemptorUID:  "preemptor",
			preemptingSet: sets.New[types.UID]("preemptor"),
			lastVictimSet: map[types.UID]pendingVictim{
				"preemptor": {
					namespace: "ns",
					name:      "victim1",
				},
			},
			podsInPodLister: map[string]*v1.Pod{
				"victim1": victim1,
				"victim2": victim2,
			},
			expectedResult: true,
		},
		{
			name:          "preemptor in preemptingSet, victim in lastVictimSet and in PodLister with deletion timestamp",
			preemptorUID:  "preemptor",
			preemptingSet: sets.New[types.UID]("preemptor"),
			lastVictimSet: map[types.UID]pendingVictim{
				"preemptor": {
					namespace: "ns",
					name:      "victim-deleted",
				},
			},
			podsInPodLister: map[string]*v1.Pod{
				"victim1":        victim1,
				"victim-deleted": victimWithDeletionTimestamp,
			},
			expectedResult: false,
		},
		{
			name:                    "DRAPreemption, preemptor in preemptingSet, no lastVictim for preemptor",
			preemptorUID:            "preemptor",
			preemptingSet:           sets.New[types.UID]("preemptor"),
			lastVictimSet:           map[types.UID]pendingVictim{},
			draPreemption:           true,
			expectedResult:          true,
			expectedNeedsActivation: true,
		},
		{
			name:          "DRAPreemption, victim in lastVictimSet, not in PodLister",
			preemptorUID:  "preemptor",
			preemptingSet: sets.New[types.UID]("preemptor"),
			lastVictimSet: map[types.UID]pendingVictim{
				"preemptor": {
					namespace: "ns",
					name:      "victim1",
				},
			},
			podsInPodLister:         map[string]*v1.Pod{},
			draPreemption:           true,
			expectedResult:          true,
			expectedNeedsActivation: true,
		},
		{
			name:          "DRAPreemption, victim in lastVictimSet and in PodLister with deletion timestamp",
			preemptorUID:  "preemptor",
			preemptingSet: sets.New[types.UID]("preemptor"),
			lastVictimSet: map[types.UID]pendingVictim{
				"preemptor": {
					namespace: "ns",
					name:      "victim-deleted",
				},
			},
			podsInPodLister: map[string]*v1.Pod{
				"victim-deleted": victimWithDeletionTimestamp,
			},
			draPreemption:           true,
			expectedResult:          true,
			expectedNeedsActivation: true,
		},
		{
			name:          "DRAPreemption, victim in lastVictimSet and in PodLister",
			preemptorUID:  "preemptor",
			preemptingSet: sets.New[types.UID]("preemptor"),
			lastVictimSet: map[types.UID]pendingVictim{
				"preemptor": {
					namespace: "ns",
					name:      "victim1",
				},
			},
			podsInPodLister: map[string]*v1.Pod{
				"victim1": victim1,
			},
			draPreemption:           true,
			expectedResult:          true,
			expectedNeedsActivation: true,
		},
		{
			name:           "DRAPreemption, preemptor not in preemptingSet",
			preemptorUID:   "preemptor",
			preemptingSet:  sets.New[types.UID]("other"),
			lastVictimSet:  map[types.UID]pendingVictim{},
			draPreemption:  true,
			expectedResult: false,
		},
	}

	for _, tt := range tests {
		t.Run(fmt.Sprintf("%v", tt.name), func(t *testing.T) {

			client := clientsetfake.NewSimpleClientset()
			informerFactory := informers.NewSharedInformerFactory(client, 0)
			for _, pod := range tt.podsInPodLister {
				err := informerFactory.Core().V1().Pods().Informer().GetIndexer().Add(pod)
				if err != nil {
					t.Errorf("Failed to add pod %v to indexer: %v", pod, err)
				}
			}
			a := &Executor{
				fh:                           &fakeHandleForLister{informerFactory: informerFactory},
				podLister:                    informerFactory.Core().V1().Pods().Lister(),
				preempting:                   tt.preemptingSet,
				lastVictimsPendingPreemption: tt.lastVictimSet,
				needsActivation:              make(map[types.UID]*atomic.Bool),
			}
			if tt.draPreemption {
				for uid := range tt.preemptingSet {
					a.needsActivation[uid] = &atomic.Bool{}
				}
			}

			if result := a.IsPodRunningPreemption(tt.preemptorUID); tt.expectedResult != result {
				t.Errorf("Expected IsPodRunningPreemption to return %v but got %v", tt.expectedResult, result)
			}
			needsActivation, ok := a.needsActivation[tt.preemptorUID]
			if got := ok && needsActivation.Load(); got != tt.expectedNeedsActivation {
				t.Errorf("Expected the executor to record that the preemptor needs activation: %v, got %v", tt.expectedNeedsActivation, got)
			}
		})
	}
}

type fakePodActivator struct {
	activatedPods            map[string]*v1.Pod
	mu                       *sync.RWMutex
	activatedCh              chan struct{}
	activatedOnce            sync.Once
	isPreempting             func() bool
	activatedWhilePreempting bool
}

func (f *fakePodActivator) Activate(logger klog.Logger, pods map[string]*v1.Pod) {
	f.mu.Lock()
	defer f.mu.Unlock()
	for name, pod := range pods {
		f.activatedPods[name] = pod
	}
	if f.isPreempting != nil && f.isPreempting() {
		f.activatedWhilePreempting = true
	}
	if f.activatedCh != nil {
		f.activatedOnce.Do(func() {
			close(f.activatedCh)
		})
	}
}

type fakePodNominator struct {
	// embed it so that we can only override NominatedPodsForNode
	internalqueue.SchedulingQueue

	// fakePodNominator doesn't respond to NominatedPodsForNode() until the channel is closed.
	requestStopper chan struct{}

	nominatedPods map[string][]fwk.PodInfo
}

func (f *fakePodNominator) NominatedPodsForNode(logger klog.Logger, nodeName string) []fwk.PodInfo {
	<-f.requestStopper
	return f.nominatedPods[nodeName]
}

func TestPrepareCandidate(t *testing.T) {
	var (
		node1Name            = "node1"
		node2Name            = "node2"
		node3Name            = "node3"
		defaultSchedulerName = "default-scheduler"
	)
	condition := v1.PodCondition{
		Type:    v1.DisruptionTarget,
		Status:  v1.ConditionTrue,
		Reason:  v1.PodReasonPreemptionByScheduler,
		Message: fmt.Sprintf("%s: preempting to accommodate a higher priority pod", defaultSchedulerName),
	}
	podGroupCondition := v1.PodCondition{
		Type:    v1.DisruptionTarget,
		Status:  v1.ConditionTrue,
		Reason:  v1.PodReasonPreemptionByScheduler,
		Message: fmt.Sprintf("%s: preempting to accommodate a higher priority podgroup", defaultSchedulerName),
	}

	var (
		victim1 = st.MakePod().Name("victim1").UID("victim1").
			Node(node1Name).SchedulerName(defaultSchedulerName).Priority(midPriority).
			Containers([]v1.Container{st.MakeContainer().Name("container1").Obj()}).
			Obj()

		notFoundVictim1 = st.MakePod().Name("not-found-victim").UID("victim1").
				Node(node1Name).SchedulerName(defaultSchedulerName).Priority(midPriority).
				Containers([]v1.Container{st.MakeContainer().Name("container1").Obj()}).
				Obj()

		// The status patch carries the victim's uid as a precondition, so a victim that
		// was recreated under the same name is rejected as invalid.
		invalidVictim1 = st.MakePod().Name("invalid-victim").UID("victim1").
				Node(node1Name).SchedulerName(defaultSchedulerName).Priority(midPriority).
				Containers([]v1.Container{st.MakeContainer().Name("container1").Obj()}).
				Obj()

		// The delete carries the victim's uid as a precondition, so a victim that
		// was recreated under the same name before DeletePod is rejected with Conflict.
		conflictVictim1 = st.MakePod().Name("conflict-victim").UID("victim1").
				Node(node1Name).SchedulerName(defaultSchedulerName).Priority(midPriority).
				Containers([]v1.Container{st.MakeContainer().Name("container1").Obj()}).
				Obj()

		conflictVictim1WithMatchingCondition = st.MakePod().Name("conflict-victim").UID("victim1").
							Node(node1Name).SchedulerName(defaultSchedulerName).Priority(midPriority).
							Conditions([]v1.PodCondition{condition}).
							Containers([]v1.Container{st.MakeContainer().Name("container1").Obj()}).
							Obj()

		failVictim = st.MakePod().Name("fail-victim").UID("victim1").
				Node(node1Name).SchedulerName(defaultSchedulerName).Priority(midPriority).
				Containers([]v1.Container{st.MakeContainer().Name("container1").Obj()}).
				Obj()

		victim2 = st.MakePod().Name("victim2").UID("victim2").
			Node(node1Name).SchedulerName(defaultSchedulerName).Priority(50000).
			Containers([]v1.Container{st.MakeContainer().Name("container1").Obj()}).
			Obj()

		victim1WithMatchingCondition = st.MakePod().Name("victim1").UID("victim1").
						Node(node1Name).SchedulerName(defaultSchedulerName).Priority(midPriority).
						Conditions([]v1.PodCondition{condition}).
						Containers([]v1.Container{st.MakeContainer().Name("container1").Obj()}).
						Obj()

		failVictim1WithMatchingCondition = st.MakePod().Name("fail-victim").UID("victim1").
							Node(node1Name).SchedulerName(defaultSchedulerName).Priority(midPriority).
							Conditions([]v1.PodCondition{condition}).
							Containers([]v1.Container{st.MakeContainer().Name("container1").Obj()}).
							Obj()

		failVictim1WithMatchingPodGroupCondition = st.MakePod().Name("fail-victim").UID("victim1").
								Node(node1Name).SchedulerName(defaultSchedulerName).Priority(midPriority).
								Conditions([]v1.PodCondition{podGroupCondition}).
								Containers([]v1.Container{st.MakeContainer().Name("container1").Obj()}).
								Obj()

		nomPod1Node1 = st.MakePod().Name("nom-pod1-node1").UID("nom-pod1-node1").
				Priority(lowPriority).NominatedNodeName(node1Name).
				Containers([]v1.Container{st.MakeContainer().Name("container1").Obj()}).
				Obj()

		nomPod2Node2 = st.MakePod().Name("nom-pod2-node2").UID("nom-pod2-node2").
				Priority(midPriority).NominatedNodeName(node2Name).
				Containers([]v1.Container{st.MakeContainer().Name("container1").Obj()}).
				Obj()

		nomPod3Node3 = st.MakePod().Name("nom-pod3-node3").UID("nom-pod3-node3").
				Priority(lowPriority).NominatedNodeName(node3Name).
				Containers([]v1.Container{st.MakeContainer().Name("container1").Obj()}).
				Obj()

		nomPodHighPriNode1 = st.MakePod().Name("nom-pod-high-pri-node1").UID("nom-pod-high-pri-node1").
					Priority(highPriority).NominatedNodeName(node1Name).
					Containers([]v1.Container{st.MakeContainer().Name("container1").Obj()}).
					Obj()

		preemptor = st.MakePod().Name("preemptor").UID("preemptor").
				SchedulerName(defaultSchedulerName).Priority(highPriority).
				Containers([]v1.Container{st.MakeContainer().Name("container1").Obj()}).
				Obj()

		podGroupPreemptor = &schedulingv1beta1.PodGroup{
			ObjectMeta: metav1.ObjectMeta{Name: "pg1", Namespace: "default", UID: "pg1"},
			Spec:       schedulingv1beta1.PodGroupSpec{Priority: &highPriority},
		}
		compositePodGroupPreemptor = &schedulingv1beta1.CompositePodGroup{
			ObjectMeta: metav1.ObjectMeta{Name: "cpg1", Namespace: "default", UID: "cpg1"},
			Spec:       schedulingv1beta1.CompositePodGroupSpec{Priority: &highPriority},
		}

		errDeletePodFailed   = errors.New("delete pod failed")
		errPatchStatusFailed = errors.New("patch pod status failed")
	)

	victimWithDeletionTimestamp := victim1.DeepCopy()
	victimWithDeletionTimestamp.Name = "victim1-with-deletion-timestamp"
	victimWithDeletionTimestamp.UID = "victim1-with-deletion-timestamp"
	victimWithDeletionTimestamp.DeletionTimestamp = &metav1.Time{Time: time.Now().Add(-100 * time.Second)}
	victimWithDeletionTimestamp.Finalizers = []string{"test"}

	victimOnNode2WithDeletionTimestamp := victimWithDeletionTimestamp.DeepCopy()
	victimOnNode2WithDeletionTimestamp.Name = "victim2-with-deletion-timestamp"
	victimOnNode2WithDeletionTimestamp.UID = "victim2-with-deletion-timestamp"
	victimOnNode2WithDeletionTimestamp.Spec.NodeName = node2Name

	tests := []struct {
		name                     string
		nodeNames                []string
		candidate                fwk.PreemptionCandidate
		preemptor                *v1.Pod
		preemptorGenericPodGroup *fwk.GenericPodGroup
		testPods                 []*v1.Pod
		// expectedDeletedPod is the pod name that is expected to be deleted.
		//
		// You can set multiple pod name if there're multiple possibilities.
		// Both empty and "" means no pod is expected to be deleted.
		expectedDeletedPod []string
		// expectedClearedNominatedPods is the list of pod names that are expected to have
		// their NominatedNodeName cleared during preemption.
		expectedClearedNominatedPods []string
		expectedDeletionError        bool
		expectedPatchError           bool
		// Only compared when async preemption is disabled.
		expectedStatus *fwk.Status
		// Only compared when async preemption is enabled.
		expectedPreemptingMap  sets.Set[types.UID]
		expectedActivatedPods  map[string]*v1.Pod
		skipPreemptingMapCheck bool
		// expectedDisruptions is the expected preemption_workload_disruptions sum per victim type.
		expectedDisruptions map[fwk.EntityKeyType]int
	}{
		{
			name: "no victims",
			candidate: &candidate{
				victims: &extenderv1.Victims{},
			},
			preemptor: preemptor,
			testPods: []*v1.Pod{
				victim1,
			},
			nodeNames:      []string{node1Name},
			expectedStatus: nil,
		},
		{
			name: "one victim without condition",

			candidate: newCandidate(&extenderv1.Victims{
				Pods: []*v1.Pod{
					victim1,
				},
			}, node1Name, nil, node1Name),
			preemptor: preemptor,
			testPods: []*v1.Pod{
				victim1,
			},
			nodeNames:             []string{node1Name},
			expectedDeletedPod:    []string{"victim1"},
			expectedStatus:        nil,
			expectedPreemptingMap: sets.New(types.UID("preemptor")),
		},
		{
			name: "podgroup preemptor, one victim without condition",

			candidate: newCandidate(&extenderv1.Victims{
				Pods: []*v1.Pod{
					victim1,
				},
			}, node1Name, nil, node1Name),
			preemptor:                preemptor,
			preemptorGenericPodGroup: fwk.NewGenericPodGroup(podGroupPreemptor),
			testPods: []*v1.Pod{
				victim1,
			},
			nodeNames:             []string{node1Name},
			expectedDeletedPod:    []string{"victim1"},
			expectedStatus:        nil,
			expectedPreemptingMap: sets.New(types.UID("pg1")),
		},
		{
			name: "compositepodgroup preemptor, one victim without condition",

			candidate: newCandidate(&extenderv1.Victims{
				Pods: []*v1.Pod{
					victim1,
				},
			}, node1Name, nil, node1Name),
			preemptor:                preemptor,
			preemptorGenericPodGroup: fwk.NewGenericCompositePodGroup(compositePodGroupPreemptor),
			testPods: []*v1.Pod{
				victim1,
			},
			nodeNames:             []string{node1Name},
			expectedDeletedPod:    []string{"victim1"},
			expectedStatus:        nil,
			expectedPreemptingMap: sets.New(types.UID("cpg1")),
		},
		{
			name: "one victim, but victim is already being deleted",

			candidate: newCandidate(&extenderv1.Victims{
				Pods: []*v1.Pod{
					victimWithDeletionTimestamp,
				},
			}, node1Name, nil, node1Name),
			preemptor: preemptor,
			testPods: []*v1.Pod{
				victimWithDeletionTimestamp,
				nomPod1Node1,
			},
			nodeNames:                    []string{node1Name},
			expectedClearedNominatedPods: []string{"nom-pod1-node1"},
			expectedStatus:               nil,
			expectedPreemptingMap:        sets.New(types.UID("preemptor")),
		},
		{
			name: "podgroup preemptor, all victims already being deleted clears lower priority nominated pods across candidate nodes",
			candidate: newCandidate(&extenderv1.Victims{
				Pods: []*v1.Pod{
					victimWithDeletionTimestamp,
					victimOnNode2WithDeletionTimestamp,
				},
			}, "cluster", nil, node1Name, node2Name),
			preemptor:                preemptor,
			preemptorGenericPodGroup: fwk.NewGenericPodGroup(podGroupPreemptor),
			testPods: []*v1.Pod{
				victimWithDeletionTimestamp,
				victimOnNode2WithDeletionTimestamp,
				nomPod1Node1,
				nomPod2Node2,
				nomPod3Node3,
				nomPodHighPriNode1,
			},
			nodeNames:                    []string{node1Name, node2Name, node3Name},
			expectedClearedNominatedPods: []string{"nom-pod1-node1", "nom-pod2-node2"},
			expectedStatus:               nil,
			expectedPreemptingMap:        sets.New(types.UID("pg1")),
		},
		{
			name: "one victim, but victim is already deleted",

			candidate: newCandidate(&extenderv1.Victims{
				Pods: []*v1.Pod{
					notFoundVictim1,
				},
			}, node1Name, nil, node1Name),
			preemptor:             preemptor,
			testPods:              []*v1.Pod{},
			nodeNames:             []string{node1Name},
			expectedStatus:        nil,
			expectedPreemptingMap: sets.New(types.UID("preemptor")),
			expectedActivatedPods: map[string]*v1.Pod{preemptor.Name: preemptor},
		},
		{
			name: "one victim, but victim was recreated before the status patch",
			candidate: newCandidate(&extenderv1.Victims{
				Pods: []*v1.Pod{
					invalidVictim1,
				},
			}, node1Name, nil, node1Name),
			preemptor:             preemptor,
			testPods:              []*v1.Pod{},
			nodeNames:             []string{node1Name},
			expectedStatus:        nil,
			expectedPreemptingMap: sets.New(types.UID("preemptor")),
			expectedActivatedPods: map[string]*v1.Pod{preemptor.Name: preemptor},
		},
		{
			name: "one victim, but victim was recreated between status patch and pod deletion",
			candidate: newCandidate(&extenderv1.Victims{
				Pods: []*v1.Pod{
					conflictVictim1,
				},
			}, node1Name, nil, node1Name),
			preemptor:             preemptor,
			testPods:              []*v1.Pod{},
			nodeNames:             []string{node1Name},
			expectedStatus:        nil,
			expectedPreemptingMap: sets.New(types.UID("preemptor")),
			expectedActivatedPods: map[string]*v1.Pod{preemptor.Name: preemptor},
		},
		{
			name: "one victim with same condition, but victim was recreated before pod deletion",
			candidate: newCandidate(&extenderv1.Victims{
				Pods: []*v1.Pod{
					conflictVictim1WithMatchingCondition,
				},
			}, node1Name, nil, node1Name),
			preemptor:             preemptor,
			testPods:              []*v1.Pod{},
			nodeNames:             []string{node1Name},
			expectedStatus:        nil,
			expectedPreemptingMap: sets.New(types.UID("preemptor")),
			expectedActivatedPods: map[string]*v1.Pod{preemptor.Name: preemptor},
		},
		{
			name: "one victim with same condition",

			candidate: newCandidate(&extenderv1.Victims{
				Pods: []*v1.Pod{
					victim1WithMatchingCondition,
				},
			}, node1Name, nil, node1Name),
			preemptor: preemptor,
			testPods: []*v1.Pod{
				victim1WithMatchingCondition,
			},
			nodeNames:             []string{node1Name},
			expectedDeletedPod:    []string{"victim1"},
			expectedStatus:        nil,
			expectedPreemptingMap: sets.New(types.UID("preemptor")),
		},
		{
			name: "one victim, not-found victim error is ignored when patching",

			candidate: newCandidate(&extenderv1.Victims{
				Pods: []*v1.Pod{
					victim1WithMatchingCondition,
				},
			}, node1Name, nil, node1Name),
			preemptor:             preemptor,
			testPods:              []*v1.Pod{},
			nodeNames:             []string{node1Name},
			expectedDeletedPod:    []string{"victim1"},
			expectedStatus:        nil,
			expectedPreemptingMap: sets.New(types.UID("preemptor")),
		},
		{
			name: "one victim, but pod deletion failed",

			candidate: newCandidate(&extenderv1.Victims{
				Pods: []*v1.Pod{
					failVictim1WithMatchingCondition,
				},
			}, node1Name, nil, node1Name),
			preemptor:             preemptor,
			testPods:              []*v1.Pod{},
			expectedDeletionError: true,
			nodeNames:             []string{node1Name},
			expectedStatus:        fwk.AsStatus(errDeletePodFailed),
			expectedPreemptingMap: sets.New(types.UID("preemptor")),
			expectedActivatedPods: map[string]*v1.Pod{preemptor.Name: preemptor},
		},
		{
			name: "podgroup preemptor, one victim, but pod deletion failed",

			candidate: newCandidate(&extenderv1.Victims{
				Pods: []*v1.Pod{
					failVictim1WithMatchingPodGroupCondition,
				},
			}, node1Name, nil, node1Name),
			preemptorGenericPodGroup: fwk.NewGenericPodGroup(podGroupPreemptor),
			preemptor:                preemptor,
			testPods:                 []*v1.Pod{},
			expectedDeletionError:    true,
			nodeNames:                []string{node1Name},
			expectedStatus:           fwk.AsStatus(errDeletePodFailed),
			expectedPreemptingMap:    sets.New(types.UID("pg1")),
			expectedActivatedPods:    map[string]*v1.Pod{preemptor.Name: preemptor},
		},
		{
			name: "one victim, not-found victim error is ignored when deleting",

			candidate: newCandidate(&extenderv1.Victims{
				Pods: []*v1.Pod{
					victim1,
				},
			}, node1Name, nil, node1Name),
			preemptor:             preemptor,
			testPods:              []*v1.Pod{},
			nodeNames:             []string{node1Name},
			expectedDeletedPod:    []string{"victim1"},
			expectedStatus:        nil,
			expectedPreemptingMap: sets.New(types.UID("preemptor")),
		},
		{
			name: "one victim, but patch pod failed",

			candidate: newCandidate(&extenderv1.Victims{
				Pods: []*v1.Pod{
					failVictim,
				},
			}, node1Name, nil, node1Name),
			preemptor:             preemptor,
			testPods:              []*v1.Pod{},
			expectedPatchError:    true,
			nodeNames:             []string{node1Name},
			expectedStatus:        fwk.AsStatus(errPatchStatusFailed),
			expectedPreemptingMap: sets.New(types.UID("preemptor")),
			expectedActivatedPods: map[string]*v1.Pod{preemptor.Name: preemptor},
		},
		{
			name: "two victims without condition, one passes successfully and the second fails",

			candidate: newCandidate(&extenderv1.Victims{
				Pods: []*v1.Pod{
					failVictim,
					victim2,
				},
			}, node1Name, nil, node1Name),
			preemptor: preemptor,
			testPods: []*v1.Pod{
				victim1,
			},
			nodeNames:          []string{node1Name},
			expectedPatchError: true,
			expectedDeletedPod: []string{
				"victim2",
				// The first victim could fail before the deletion of the second victim happens,
				// which results in the second victim not being deleted.
				"",
			},
			expectedStatus:        fwk.AsStatus(errPatchStatusFailed),
			expectedPreemptingMap: sets.New(types.UID("preemptor")),
			expectedActivatedPods: map[string]*v1.Pod{preemptor.Name: preemptor},
		},
		{
			name: "metrics: podgroup preemptor with workload disruptions",
			candidate: newCandidate(&extenderv1.Victims{
				Pods: []*v1.Pod{
					victim1,
				},
			}, node1Name, map[fwk.EntityKeyType]int{fwk.PodGroupKeyType: 2}, node1Name),
			preemptor:                preemptor,
			preemptorGenericPodGroup: fwk.NewGenericPodGroup(podGroupPreemptor),
			testPods: []*v1.Pod{
				victim1,
			},
			nodeNames:             []string{node1Name},
			expectedDeletedPod:    []string{"victim1"},
			expectedStatus:        nil,
			expectedPreemptingMap: sets.New(types.UID("pg1")),
			expectedDisruptions:   map[fwk.EntityKeyType]int{fwk.PodGroupKeyType: 2},
		},
		{
			name: "metrics: pod preemptor with PDB violations",
			// The preemptor is a pod (no preemptorGenericPodGroup), so preemption_workload_disruptions
			// must not be recorded even though the candidate carries disruptions.
			candidate: newCandidate(&extenderv1.Victims{
				Pods: []*v1.Pod{
					victim1,
				},
				NumPDBViolations: 3,
			}, node1Name, map[fwk.EntityKeyType]int{fwk.PodKeyType: 1}, node1Name),
			preemptor: preemptor,
			testPods: []*v1.Pod{
				victim1,
			},
			nodeNames:             []string{node1Name},
			expectedDeletedPod:    []string{"victim1"},
			expectedStatus:        nil,
			expectedPreemptingMap: sets.New(types.UID("preemptor")),
		},
		{
			name: "metrics: deferred resize pod preemptor with PDB violations",
			candidate: newCandidate(&extenderv1.Victims{
				Pods: []*v1.Pod{
					victim1,
				},
				NumPDBViolations: 3,
			}, node1Name, nil, node1Name),
			preemptor: st.MakePod().Name("preemptor").UID("preemptor").Node(node1Name).SchedulerName(defaultSchedulerName).
				Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj(),
			testPods: []*v1.Pod{
				victim1,
			},
			nodeNames:             []string{node1Name},
			expectedDeletedPod:    []string{"victim1"},
			expectedStatus:        nil,
			expectedPreemptingMap: sets.New(types.UID("preemptor")),
		},
		{
			name: "metrics: podgroup preemptor with PDB violations and disruptions",
			candidate: newCandidate(&extenderv1.Victims{
				Pods: []*v1.Pod{
					victim1,
				},
				NumPDBViolations: 1,
			}, node1Name, map[fwk.EntityKeyType]int{fwk.CompositePodGroupKeyType: 1}, node1Name),
			preemptor:                preemptor,
			preemptorGenericPodGroup: fwk.NewGenericPodGroup(podGroupPreemptor),
			testPods: []*v1.Pod{
				victim1,
			},
			nodeNames:             []string{node1Name},
			expectedDeletedPod:    []string{"victim1"},
			expectedStatus:        nil,
			expectedPreemptingMap: sets.New(types.UID("pg1")),
			expectedDisruptions:   map[fwk.EntityKeyType]int{fwk.CompositePodGroupKeyType: 1},
		},
		{
			name: "metrics: compositepodgroup preemptor with PDB violations and disruptions",
			candidate: newCandidate(&extenderv1.Victims{
				Pods: []*v1.Pod{
					victim1,
				},
				NumPDBViolations: 1,
			}, node1Name, map[fwk.EntityKeyType]int{fwk.PodKeyType: 1, fwk.PodGroupKeyType: 1}, node1Name),
			preemptor:                preemptor,
			preemptorGenericPodGroup: fwk.NewGenericCompositePodGroup(compositePodGroupPreemptor),
			testPods: []*v1.Pod{
				victim1,
			},
			nodeNames:             []string{node1Name},
			expectedDeletedPod:    []string{"victim1"},
			expectedStatus:        nil,
			expectedPreemptingMap: sets.New(types.UID("cpg1")),
			expectedDisruptions:   map[fwk.EntityKeyType]int{fwk.PodKeyType: 1, fwk.PodGroupKeyType: 1},
		},
		{
			name: "podgroup preemptor, candidate with multiple nodes clears lower priority nominated pods across candidate nodes",
			candidate: newCandidate(&extenderv1.Victims{
				Pods: []*v1.Pod{
					victim1,
				},
			}, "cluster", nil, node1Name, node2Name),
			preemptor:                preemptor,
			preemptorGenericPodGroup: fwk.NewGenericPodGroup(podGroupPreemptor),
			testPods: []*v1.Pod{
				victim1,
				nomPod1Node1,
				nomPod2Node2,
				nomPod3Node3,
				nomPodHighPriNode1,
			},
			nodeNames:                    []string{node1Name, node2Name, node3Name},
			expectedDeletedPod:           []string{"victim1"},
			expectedClearedNominatedPods: []string{"nom-pod1-node1", "nom-pod2-node2"},
			expectedStatus:               nil,
			expectedPreemptingMap:        sets.New(types.UID("pg1")),
		},
		{
			name: "candidate without nodes does not clear nominated pods even if candidate name matches",
			candidate: &candidate{
				name: node1Name,
				victims: &extenderv1.Victims{
					Pods: []*v1.Pod{
						victim1,
					},
				},
			},
			preemptor: preemptor,
			testPods: []*v1.Pod{
				victim1,
				nomPod1Node1,
			},
			nodeNames:          []string{node1Name},
			expectedDeletedPod: []string{"victim1"},
			expectedStatus:     nil,
			// We cannot rely on block on NominatedPodsForNode
			// We can skip the check as we care only about cleared nominated pods being empty.
			skipPreemptingMapCheck: true,
		},
	}

	for _, asyncPreemptionEnabled := range []bool{true, false} {
		for _, asyncAPICallsEnabled := range []bool{true, false} {
			for _, tt := range tests {
				t.Run(fmt.Sprintf("%v (Async preemption enabled: %v, Async API calls enabled: %v)", tt.name, asyncPreemptionEnabled, asyncAPICallsEnabled), func(t *testing.T) {
					featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.GenericWorkload, true)
					testRegistry := componentmetrics.NewKubeRegistry()
					testRegistry.MustRegister(metrics.WorkloadPreemptionVictims)
					testRegistry.MustRegister(metrics.PreemptionVictims)
					testRegistry.MustRegister(metrics.ResizePreemptionVictims)
					testRegistry.MustRegister(metrics.PreemptionWorkloadDisruptions)
					testRegistry.MustRegister(metrics.PreemptionPDBViolations)
					logger, ctx := ktesting.NewTestContext(t)
					ctx, cancel := context.WithCancel(ctx)
					defer cancel()

					nodes := make([]*v1.Node, len(tt.nodeNames))
					for i, nodeName := range tt.nodeNames {
						nodes[i] = st.MakeNode().Name(nodeName).Capacity(veryLargeRes).Obj()
					}
					registeredPlugins := append([]tf.RegisterPluginFunc{
						tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New)},
						tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
					)
					var objs []runtime.Object
					for _, pod := range tt.testPods {
						objs = append(objs, pod)
					}

					mu := &sync.RWMutex{}
					deletedPods := sets.New[string]()
					deletionFailure := false // whether any request to delete pod failed
					patchFailure := false    // whether any request to patch pod status failed

					cs := clientsetfake.NewClientset(objs...)
					cs.PrependReactor("delete", "pods", func(action clienttesting.Action) (bool, runtime.Object, error) {
						mu.Lock()
						defer mu.Unlock()
						name := action.(clienttesting.DeleteAction).GetName()
						if name == "fail-victim" {
							deletionFailure = true
							return true, nil, errDeletePodFailed
						}
						// fake clientset does not return an error for not-found pods, so we simulate it here.
						if name == "not-found-victim" {
							// Simulate a not-found error.
							return true, nil, apierrors.NewNotFound(v1.Resource("pods"), name)
						}
						// The fake clientset does not enforce the uid precondition on delete,
						// so simulate the Conflict returned by a real API server.
						if name == "conflict-victim" {
							return true, nil, apierrors.NewConflict(v1.Resource("pods"), name, errors.New("uid precondition failed"))
						}

						deletedPods.Insert(name)
						return true, nil, nil
					})

					clearedNominatedPods := sets.New[string]()
					cs.PrependReactor("patch", "pods", func(action clienttesting.Action) (bool, runtime.Object, error) {
						mu.Lock()
						defer mu.Unlock()
						patchAction := action.(clienttesting.PatchAction)
						name := patchAction.GetName()
						if strings.Contains(string(patchAction.GetPatch()), "nominatedNodeName") {
							clearedNominatedPods.Insert(name)
						}
						if name == "fail-victim" {
							patchFailure = true
							return true, nil, errPatchStatusFailed
						}
						// fake clientset does not return an error for not-found pods, so we simulate it here.
						if name == "not-found-victim" {
							return true, nil, apierrors.NewNotFound(v1.Resource("pods"), "not-found-victim")
						}
						// The fake clientset does not enforce the uid precondition either, so
						// simulate what a real API server returns for a victim that is gone.
						if action.(clienttesting.PatchAction).GetName() == "invalid-victim" {
							return true, nil, apierrors.NewInvalid(v1.SchemeGroupVersion.WithKind("Pod").GroupKind(), "invalid-victim",
								field.ErrorList{field.Invalid(field.NewPath("metadata").Child("uid"), "victim1", "field is immutable")})
						}
						return true, nil, nil
					})

					informerFactory := informers.NewSharedInformerFactory(cs, 0)
					eventBroadcaster := events.NewBroadcaster(&events.EventSinkImpl{Interface: cs.EventsV1()})
					fakeActivator := &fakePodActivator{activatedPods: make(map[string]*v1.Pod), mu: mu}

					nominatedPods := make(map[string][]fwk.PodInfo)
					for _, pod := range tt.testPods {
						if pod.Status.NominatedNodeName != "" {
							pInfo, err := framework.NewPodInfo(pod)
							if err != nil {
								t.Fatal(err)
							}
							nominatedPods[pod.Status.NominatedNodeName] = append(nominatedPods[pod.Status.NominatedNodeName], pInfo)
						}
					}

					var apiDispatcher *apidispatcher.APIDispatcher
					var queueOpts []internalqueue.Option
					if asyncAPICallsEnabled {
						apiDispatcher = apidispatcher.New(cs, 16, apicalls.Relevances)
						apiDispatcher.Run(logger)
						defer apiDispatcher.Close()
						queueOpts = append(queueOpts, internalqueue.WithAPIDispatcher(apiDispatcher))
					}

					// Note: NominatedPodsForNode is called at the beginning of the goroutine if a candidate has any nodes set.
					// fakePodNominator can delay the response of NominatedPodsForNode until the channel is closed,
					// which allows us to test the preempting map before the goroutine does nothing yet.
					requestStopper := make(chan struct{})
					nominator := &fakePodNominator{
						SchedulingQueue: internalqueue.NewSchedulingQueue(nil, informerFactory, queueOpts...),
						requestStopper:  requestStopper,
						nominatedPods:   nominatedPods,
					}

					schedFramework, err := tf.NewFramework(
						ctx,
						registeredPlugins, "",
						frameworkruntime.WithClientSet(cs),
						frameworkruntime.WithAPIDispatcher(apiDispatcher),
						frameworkruntime.WithLogger(logger),
						frameworkruntime.WithInformerFactory(informerFactory),
						frameworkruntime.WithWaitingPods(frameworkruntime.NewWaitingPodsMap()),
						frameworkruntime.WithPodsInPreBind(frameworkruntime.NewPodsInPreBindMap()),
						frameworkruntime.WithSnapshotSharedLister(internalcache.NewSnapshot(tt.testPods, nodes)),
						frameworkruntime.WithPodNominator(nominator),
						frameworkruntime.WithEventRecorder(eventBroadcaster.NewRecorder(scheme.Scheme, "test-scheduler")),
						frameworkruntime.WithPodActivator(fakeActivator),
					)
					if err != nil {
						t.Fatal(err)
					}
					informerFactory.StartWithContext(ctx)
					informerFactory.WaitForCacheSyncWithContext(ctx)
					if asyncAPICallsEnabled {
						cache := internalcache.New(ctx, apiDispatcher, false, false)
						schedFramework.SetAPICacher(apicache.New(nominator, cache))
					}

					executor := NewExecutor(schedFramework, feature.Features{EnableAsyncPreemption: asyncPreemptionEnabled})

					var preemptor ExecutorPreemptor
					if tt.preemptorGenericPodGroup != nil {
						pgInfo := &framework.PodGroupInfo{GenericPodGroup: tt.preemptorGenericPodGroup}
						preemptor = &podGroupExecutorPreemptor{PodGroupInfo: pgInfo, pods: []*v1.Pod{tt.preemptor}}
					} else {
						preemptor = &podExecutorPreemptor{Pod: tt.preemptor, isResize: resource.IsPodResizeDeferred(tt.preemptor)}
					}
					metricsBefore := capturePreemptionMetricsState(testRegistry, preemptor)

					if asyncPreemptionEnabled {
						executor.prepareCandidateAsync(tt.candidate, preemptor, "test-plugin")
						executor.mu.Lock()

						expectedMap := tt.expectedPreemptingMap

						// The preempting map should be registered synchronously
						// so we don't need wait.Poll.
						if !tt.skipPreemptingMapCheck && !expectedMap.Equal(executor.preempting) {
							t.Errorf("expected preempting map %v, got %v", expectedMap, executor.preempting)
							close(requestStopper)
							executor.mu.Unlock()
							return
						}
						executor.mu.Unlock()
						// make the requests complete
						close(requestStopper)
					} else {
						close(requestStopper) // no need to stop requests
						status := executor.prepareCandidate(ctx, tt.candidate, preemptor, "test-plugin")
						if tt.expectedStatus == nil {
							if status != nil {
								t.Errorf("expect nil status, but got %v", status)
							}
						} else {
							if !cmp.Equal(status, tt.expectedStatus) {
								t.Errorf("expect status %v, but got %v", tt.expectedStatus, status)
							}
						}
					}

					var lastErrMsg string
					if err := wait.PollUntilContextTimeout(ctx, time.Millisecond*200, wait.ForeverTestTimeout, false, func(ctx context.Context) (bool, error) {
						mu.RLock()
						defer mu.RUnlock()

						executor.mu.Lock()
						defer executor.mu.Unlock()
						if len(executor.preempting) != 0 {
							// The preempting map should be empty after the goroutine in all test cases.
							lastErrMsg = fmt.Sprintf("expected no preempting pods, got %v", executor.preempting)
							return false, nil
						}

						if tt.expectedDeletionError != deletionFailure {
							lastErrMsg = fmt.Sprintf("expected deletion error %v, got %v", tt.expectedDeletionError, deletionFailure)
							return false, nil
						}
						if tt.expectedPatchError != patchFailure {
							lastErrMsg = fmt.Sprintf("expected patch error %v, got %v", tt.expectedPatchError, patchFailure)
							return false, nil
						}

						expectedClearedPods := sets.New(tt.expectedClearedNominatedPods...)
						if !expectedClearedPods.Equal(clearedNominatedPods) {
							lastErrMsg = fmt.Sprintf("expected cleared nominated pods %v, got %v", expectedClearedPods.UnsortedList(), clearedNominatedPods.UnsortedList())
							return false, nil
						}

						if asyncPreemptionEnabled {
							if diff := cmp.Diff(tt.expectedActivatedPods, fakeActivator.activatedPods); tt.expectedActivatedPods != nil && diff != "" {
								lastErrMsg = fmt.Sprintf("Unexpected activated pods (-want,+got):\n%s", diff)
								return false, nil
							}
							if tt.expectedActivatedPods == nil && len(fakeActivator.activatedPods) != 0 {
								lastErrMsg = fmt.Sprintf("expected no activated pods, got %v", fakeActivator.activatedPods)
								return false, nil
							}
						}

						if deletedPods.Len() > 1 {
							// For now, we only expect at most one pod to be deleted in all test cases.
							// If we need to test multiple pods deletion, we need to update the test table definition.
							return false, fmt.Errorf("expected at most one pod to be deleted, got %v", deletedPods.UnsortedList())
						}

						if len(tt.expectedDeletedPod) == 0 {
							if deletedPods.Len() != 0 {
								// When tt.expectedDeletedPod is empty, we expect no pod to be deleted.
								return false, fmt.Errorf("expected no pod to be deleted, got %v", deletedPods.UnsortedList())
							}
							// nothing further to check.
							return true, nil
						}

						found := false
						for _, podName := range tt.expectedDeletedPod {
							if deletedPods.Has(podName) ||
								// If podName is empty, we expect no pod to be deleted.
								(deletedPods.Len() == 0 && podName == "") {
								found = true
							}
						}
						if !found {
							lastErrMsg = fmt.Sprintf("expected pod %v to be deleted, but %v is deleted", strings.Join(tt.expectedDeletedPod, " or "), deletedPods.UnsortedList())
							return false, nil
						}

						return true, nil
					}); err != nil {
						t.Fatal(lastErrMsg)
					}

					verifyPreemptionMetricsDelta(t, testRegistry, preemptor, tt.candidate, tt.expectedDisruptions, metricsBefore)
				})
			}
		}

	}
}

func TestPrepareCandidateAsyncSetsPreemptingSets(t *testing.T) {
	var (
		node1Name            = "node1"
		defaultSchedulerName = "default-scheduler"
	)

	var (
		victim1 = st.MakePod().Name("victim1").UID("victim1").
			Node(node1Name).SchedulerName(defaultSchedulerName).Priority(midPriority).
			Containers([]v1.Container{st.MakeContainer().Name("container1").Obj()}).
			Obj()

		victim2 = st.MakePod().Name("victim2").UID("victim2").
			Node(node1Name).SchedulerName(defaultSchedulerName).Priority(midPriority).
			Containers([]v1.Container{st.MakeContainer().Name("container1").Obj()}).
			Obj()

		preemptor = st.MakePod().Name("preemptor").UID("preemptor").
				SchedulerName(defaultSchedulerName).Priority(highPriority).
				Containers([]v1.Container{st.MakeContainer().Name("container1").Obj()}).
				Obj()
		preemptorPodGroups = map[fwk.EntityKeyType]*fwk.GenericPodGroup{
			fwk.PodGroupKeyType:          fwk.NewGenericPodGroup(&schedulingv1beta1.PodGroup{ObjectMeta: metav1.ObjectMeta{Name: "pg1", Namespace: "default", UID: "pg1"}}),
			fwk.CompositePodGroupKeyType: fwk.NewGenericCompositePodGroup(&schedulingv1beta1.CompositePodGroup{ObjectMeta: metav1.ObjectMeta{Name: "cpg1", Namespace: "default", UID: "cpg1"}}),
		}
		testPods = []*v1.Pod{
			victim1,
			victim2,
		}
		nodeNames = []string{node1Name}
	)

	tests := []struct {
		name       string
		candidate  fwk.PreemptionCandidate
		lastVictim *v1.Pod
		preemptor  *v1.Pod
	}{
		{
			name: "no victims",
			candidate: &candidate{
				victims: &extenderv1.Victims{},
			},
			lastVictim: nil,
			preemptor:  preemptor,
		},
		{
			name: "one victim",
			candidate: &candidate{
				name: node1Name,
				victims: &extenderv1.Victims{
					Pods: []*v1.Pod{
						victim1,
					},
				},
			},
			lastVictim: victim1,
			preemptor:  preemptor,
		},
		{
			name: "two victims",
			candidate: &candidate{
				name: node1Name,
				victims: &extenderv1.Victims{
					Pods: []*v1.Pod{
						victim1,
						victim2,
					},
				},
			},
			lastVictim: victim2,
			preemptor:  preemptor,
		},
	}

	for _, preemptorType := range []fwk.EntityKeyType{fwk.PodKeyType, fwk.PodGroupKeyType, fwk.CompositePodGroupKeyType} {
		for _, asyncAPICallsEnabled := range []bool{true, false} {
			for _, tt := range tests {
				t.Run(fmt.Sprintf("%v (preemptorType: %v, Async API calls enabled: %v)", tt.name, preemptorType, asyncAPICallsEnabled), func(t *testing.T) {
					metrics.Register()
					logger, ctx := ktesting.NewTestContext(t)
					ctx, cancel := context.WithCancel(ctx)
					defer cancel()

					nodes := make([]*v1.Node, len(nodeNames))
					for i, nodeName := range nodeNames {
						nodes[i] = st.MakeNode().Name(nodeName).Capacity(veryLargeRes).Obj()
					}
					registeredPlugins := append([]tf.RegisterPluginFunc{
						tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New)},
						tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
					)
					var objs []runtime.Object
					for _, pod := range testPods {
						objs = append(objs, pod)
					}

					cs := clientsetfake.NewClientset(objs...)

					informerFactory := informers.NewSharedInformerFactory(cs, 0)
					eventBroadcaster := events.NewBroadcaster(&events.EventSinkImpl{Interface: cs.EventsV1()})

					var apiDispatcher *apidispatcher.APIDispatcher
					if asyncAPICallsEnabled {
						apiDispatcher = apidispatcher.New(cs, 16, apicalls.Relevances)
						apiDispatcher.Run(logger)
						defer apiDispatcher.Close()
					}

					schedFramework, err := tf.NewFramework(
						ctx,
						registeredPlugins, "",
						frameworkruntime.WithClientSet(cs),
						frameworkruntime.WithAPIDispatcher(apiDispatcher),
						frameworkruntime.WithLogger(logger),
						frameworkruntime.WithInformerFactory(informerFactory),
						frameworkruntime.WithWaitingPods(frameworkruntime.NewWaitingPodsMap()),
						frameworkruntime.WithPodsInPreBind(frameworkruntime.NewPodsInPreBindMap()),
						frameworkruntime.WithSnapshotSharedLister(internalcache.NewSnapshot(testPods, nodes)),
						frameworkruntime.WithEventRecorder(eventBroadcaster.NewRecorder(scheme.Scheme, "test-scheduler")),
						frameworkruntime.WithPodNominator(internalqueue.NewSchedulingQueue(nil, informerFactory)),
					)
					if err != nil {
						t.Fatal(err)
					}
					informerFactory.StartWithContext(ctx)
					if asyncAPICallsEnabled {
						cache := internalcache.New(ctx, apiDispatcher, false, false)
						schedFramework.SetAPICacher(apicache.New(nil, cache))
					}

					executor := NewExecutor(schedFramework, feature.Features{EnableAsyncPreemption: true})

					var preemptor ExecutorPreemptor
					if gpg, ok := preemptorPodGroups[preemptorType]; ok {
						pgInfo := &framework.PodGroupInfo{GenericPodGroup: gpg}
						preemptor = &podGroupExecutorPreemptor{PodGroupInfo: pgInfo, pods: []*v1.Pod{tt.preemptor}}
					} else {
						preemptor = &podExecutorPreemptor{Pod: tt.preemptor}
					}
					expectedPreemptorUID := preemptor.UID()
					// preemptPodCallsCounter helps verify if the last victim pod gets preempted after other victims.
					preemptPodCallsCounter := 0
					preemptFunc := executor.PreemptPod
					executor.PreemptPod = func(ctx context.Context, c fwk.PreemptionCandidate, preemptor ExecutorPreemptor, victim *v1.Pod, pluginName string) (bool, error) {
						// Verify contents of the sets: preempting and lastVictimsPendingPreemption before preemption of subsequent pods.
						executor.mu.RLock()
						preemptPodCallsCounter++

						if !executor.preempting.Has(expectedPreemptorUID) {
							t.Errorf("Expected preempting set to be contain %v before preempting victim %v but got set: %v", expectedPreemptorUID, victim.Name, executor.preempting)
						}

						victimCount := len(tt.candidate.Victims().Pods)
						if victim.Name == tt.lastVictim.Name {
							if victimCount != preemptPodCallsCounter {
								t.Errorf("Expected PreemptPod for last victim %v to be called last (call no. %v), but it was called as no. %v", victim.Name, victimCount, preemptPodCallsCounter)
							}

							if v, ok := executor.lastVictimsPendingPreemption[expectedPreemptorUID]; !ok || tt.lastVictim.Name != v.name {
								t.Errorf("Expected lastVictimsPendingPreemption map to contain victim %v for preemptor UID %v when preempting the last victim, but got map: %v",
									tt.lastVictim.Name, expectedPreemptorUID, executor.lastVictimsPendingPreemption)
							}
						} else {
							if preemptPodCallsCounter >= victimCount {
								t.Errorf("Expected PreemptPod for victim %v to be called earlier, but it was called as last - no. %v", victim.Name, preemptPodCallsCounter)
							}
							if _, ok := executor.lastVictimsPendingPreemption[expectedPreemptorUID]; ok {
								t.Errorf("Expected lastVictimsPendingPreemption map to not contain values for preemptor UID %v when not preempting the last victim, but got map: %v",
									expectedPreemptorUID, executor.lastVictimsPendingPreemption)
							}
						}
						executor.mu.RUnlock()

						return preemptFunc(ctx, c, preemptor, victim, pluginName)
					}

					executor.mu.RLock()
					if len(executor.preempting) > 0 {
						t.Errorf("Expected preempting set to be empty before prepareCandidateAsync but got %v", executor.preempting)
					}
					if len(executor.lastVictimsPendingPreemption) > 0 {
						t.Errorf("Expected lastVictimsPendingPreemption map to be empty before prepareCandidateAsync but got %v", executor.lastVictimsPendingPreemption)
					}
					executor.mu.RUnlock()

					executor.prepareCandidateAsync(tt.candidate, preemptor, "test-plugin")

					// Perform the checks when there are no victims left to preempt.
					t.Log("Waiting for async preemption goroutine to finish cleanup...")

					err = wait.PollUntilContextTimeout(ctx, 10*time.Millisecond, 2*time.Second, false, func(ctx context.Context) (bool, error) {
						// Check if the preemptor is removed from the ev.preempting set.
						executor.mu.RLock()
						defer executor.mu.RUnlock()
						return !executor.preempting.Has(expectedPreemptorUID), nil
					})
					if err != nil {
						t.Errorf("Timed out waiting for preemptingSet to become empty. %v", err)
					}

					executor.mu.RLock()
					if _, ok := executor.lastVictimsPendingPreemption[expectedPreemptorUID]; ok {
						t.Errorf("Expected lastVictimsPendingPreemption map to not contain values for %v after completing preemption, but got map: %v",
							expectedPreemptorUID, executor.lastVictimsPendingPreemption)
					}
					if victimCount := len(tt.candidate.Victims().Pods); victimCount != preemptPodCallsCounter {
						t.Errorf("Expected PreemptPod to be called %v times during prepareCandidateAsync but got %v", victimCount, preemptPodCallsCounter)
					}
					executor.mu.RUnlock()
				})
			}
		}
	}
}

func TestAsyncPreemptionFailure(t *testing.T) {
	metrics.Register()
	var (
		node1Name            = "node1"
		defaultSchedulerName = "default-scheduler"
		failVictimNamePrefix = "fail-victim"
	)

	makePod := func(name string, priority int32) *v1.Pod {
		return st.MakePod().Name(name).UID(name).
			Node(node1Name).SchedulerName(defaultSchedulerName).Priority(priority).
			Containers([]v1.Container{st.MakeContainer().Name("container1").Obj()}).
			Obj()
	}

	preemptorPod := makePod("preemptor", highPriority)

	makeVictim := func(name string) *v1.Pod {
		return makePod(name, midPriority)
	}

	tests := []struct {
		name                                 string
		victims                              []*v1.Pod
		preemptorGenericPodGroup             *fwk.GenericPodGroup
		preemptorPods                        []*v1.Pod
		expectSuccessfulPreemption           bool
		expectPreemptionAttemptForLastVictim bool
	}{
		{
			name: "Failure with a single victim",
			victims: []*v1.Pod{
				makeVictim(failVictimNamePrefix),
			},
			expectSuccessfulPreemption:           false,
			expectPreemptionAttemptForLastVictim: true,
		},
		{
			name: "Success with a single victim",
			victims: []*v1.Pod{
				makeVictim("victim1"),
			},
			expectSuccessfulPreemption:           true,
			expectPreemptionAttemptForLastVictim: true,
		},
		{
			name: "Failure in first of three victims",
			victims: []*v1.Pod{
				makeVictim(failVictimNamePrefix),
				makeVictim("victim2"),
				makeVictim("victim3"),
			},
			expectSuccessfulPreemption:           false,
			expectPreemptionAttemptForLastVictim: false,
		},
		{
			name: "Failure in second of three victims",
			victims: []*v1.Pod{
				makeVictim("victim1"),
				makeVictim(failVictimNamePrefix),
				makeVictim("victim3"),
			},
			expectSuccessfulPreemption:           false,
			expectPreemptionAttemptForLastVictim: false,
		},
		{
			name: "Failure in first two of three victims",
			victims: []*v1.Pod{
				makeVictim(failVictimNamePrefix + "1"),
				makeVictim(failVictimNamePrefix + "2"),
				makeVictim("victim3"),
			},
			expectSuccessfulPreemption:           false,
			expectPreemptionAttemptForLastVictim: false,
		},
		{
			name: "Failure in third of three victims",
			victims: []*v1.Pod{
				makeVictim("victim1"),
				makeVictim("victim2"),
				makeVictim(failVictimNamePrefix),
			},
			expectSuccessfulPreemption:           false,
			expectPreemptionAttemptForLastVictim: true,
		},
		{
			name: "Success with three victims",
			victims: []*v1.Pod{
				makeVictim("victim1"),
				makeVictim("victim2"),
				makeVictim("victim3"),
			},
			expectSuccessfulPreemption:           true,
			expectPreemptionAttemptForLastVictim: true,
		},
		{
			name: "Failure with a single victim for pod group",
			victims: []*v1.Pod{
				makeVictim(failVictimNamePrefix),
			},
			preemptorGenericPodGroup:             fwk.NewGenericPodGroup(&schedulingv1beta1.PodGroup{ObjectMeta: metav1.ObjectMeta{Name: "pg1", Namespace: "default"}}),
			preemptorPods:                        []*v1.Pod{makePod("pod1", highPriority), makePod("pod2", highPriority)},
			expectSuccessfulPreemption:           false,
			expectPreemptionAttemptForLastVictim: true,
		},
		{
			name: "Failure with a single victim for composite pod group",
			victims: []*v1.Pod{
				makeVictim(failVictimNamePrefix),
			},
			preemptorGenericPodGroup:             fwk.NewGenericCompositePodGroup(&schedulingv1beta1.CompositePodGroup{ObjectMeta: metav1.ObjectMeta{Name: "cpg1", Namespace: "default"}}),
			preemptorPods:                        []*v1.Pod{makePod("pod1", highPriority), makePod("pod2", highPriority)},
			expectSuccessfulPreemption:           false,
			expectPreemptionAttemptForLastVictim: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			logger, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			candidate := &candidate{
				name: node1Name,
				victims: &extenderv1.Victims{
					Pods: tt.victims,
				},
			}

			// Set up the fake clientset.
			preemptionAttemptedPods := sets.New[string]()
			deletedPods := sets.New[string]()
			mu := &sync.RWMutex{}
			objs := []runtime.Object{preemptorPod}
			for _, v := range tt.victims {
				objs = append(objs, v)
			}
			for _, p := range tt.preemptorPods {
				objs = append(objs, p)
			}

			cs := clientsetfake.NewClientset(objs...)
			cs.PrependReactor("delete", "pods", func(action clienttesting.Action) (bool, runtime.Object, error) {
				mu.Lock()
				defer mu.Unlock()
				name := action.(clienttesting.DeleteAction).GetName()
				preemptionAttemptedPods.Insert(name)
				if strings.HasPrefix(name, failVictimNamePrefix) {
					return true, nil, errors.New("delete pod failed")
				}
				deletedPods.Insert(name)
				return true, nil, nil
			})

			// Set up the framework.
			informerFactory := informers.NewSharedInformerFactory(cs, 0)
			eventBroadcaster := events.NewBroadcaster(&events.EventSinkImpl{Interface: cs.EventsV1()})
			fakeActivator := &fakePodActivator{activatedPods: make(map[string]*v1.Pod), mu: mu}

			registeredPlugins := append([]tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New)},
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
			)

			snapshotPods := append([]*v1.Pod{preemptorPod}, tt.victims...)
			schedFramework, err := tf.NewFramework(
				ctx,
				registeredPlugins, "",
				frameworkruntime.WithClientSet(cs),
				frameworkruntime.WithLogger(logger),
				frameworkruntime.WithInformerFactory(informerFactory),
				frameworkruntime.WithPodNominator(internalqueue.NewSchedulingQueue(nil, informerFactory)),
				frameworkruntime.WithEventRecorder(eventBroadcaster.NewRecorder(scheme.Scheme, "test-scheduler")),
				frameworkruntime.WithPodActivator(fakeActivator),
				frameworkruntime.WithWaitingPods(frameworkruntime.NewWaitingPodsMap()),
				frameworkruntime.WithPodsInPreBind(frameworkruntime.NewPodsInPreBindMap()),
				frameworkruntime.WithSnapshotSharedLister(internalcache.NewSnapshot(snapshotPods, []*v1.Node{st.MakeNode().Name(node1Name).Obj()})),
			)
			if err != nil {
				t.Fatal(err)
			}
			informerFactory.StartWithContext(ctx)
			informerFactory.WaitForCacheSyncWithContext(ctx)

			executor := NewExecutor(schedFramework, feature.Features{EnableAsyncPreemption: true})

			var preemptor ExecutorPreemptor
			if tt.preemptorGenericPodGroup != nil {
				pgInfo := &framework.PodGroupInfo{GenericPodGroup: tt.preemptorGenericPodGroup}
				preemptor = &podGroupExecutorPreemptor{PodGroupInfo: pgInfo, pods: tt.preemptorPods}
			} else {
				preemptor = &podExecutorPreemptor{Pod: preemptorPod}
			}
			executor.prepareCandidateAsync(candidate, preemptor, "test-plugin")

			// Wait for the async preemption to finish.
			err = wait.PollUntilContextTimeout(ctx, 10*time.Millisecond, 5*time.Second, false, func(ctx context.Context) (bool, error) {
				// Check if the preemptor is removed from the executor.preempting set.
				executor.mu.RLock()
				defer executor.mu.RUnlock()
				return len(executor.preempting) == 0, nil
			})
			if err != nil {
				t.Fatalf("Timed out waiting for async preemption to finish: %v", err)
			}

			mu.RLock()
			defer mu.RUnlock()

			lastVictimName := tt.victims[len(tt.victims)-1].Name
			if tt.expectPreemptionAttemptForLastVictim != preemptionAttemptedPods.Has(lastVictimName) {
				t.Errorf("Last victim's preemption attempted - wanted: %v, got: %v", tt.expectPreemptionAttemptForLastVictim, preemptionAttemptedPods.Has(lastVictimName))
			}
			// Verify that the preemption of the last victim is attempted if and only if
			// the preemption of all of the preceding victims succeeds.
			precedingVictimsPreempted := true
			for _, victim := range tt.victims[:len(tt.victims)-1] {
				if !preemptionAttemptedPods.Has(victim.Name) || !deletedPods.Has(victim.Name) {
					precedingVictimsPreempted = false
				}
			}
			if precedingVictimsPreempted != preemptionAttemptedPods.Has(lastVictimName) {
				t.Errorf("Last victim's preemption attempted - wanted: %v, got: %v", precedingVictimsPreempted, preemptionAttemptedPods.Has(lastVictimName))
			}

			// Verify that the preemptor is activated if and only if the async preemption fails.
			if tt.preemptorGenericPodGroup != nil {
				if len(fakeActivator.activatedPods) != len(tt.preemptorPods) {
					t.Errorf("Expected %d pods to be activated, but got %v", len(tt.preemptorPods), fakeActivator.activatedPods)
				}
				for _, p := range tt.preemptorPods {
					if _, ok := fakeActivator.activatedPods[p.Name]; !ok {
						t.Errorf("Expected preemptor pod %s to be activated, but got %v", p.Name, fakeActivator.activatedPods)
					}
				}
			} else {
				if _, ok := fakeActivator.activatedPods[preemptorPod.Name]; ok != !tt.expectSuccessfulPreemption {
					t.Errorf("Preemptor activated - wanted: %v, got: %v", !tt.expectSuccessfulPreemption, ok)
				}
			}

			// Verify if the last victim got deleted as expected.
			if tt.expectSuccessfulPreemption != deletedPods.Has(lastVictimName) {
				t.Errorf("Last victim deleted - wanted: %v, got: %v", tt.expectSuccessfulPreemption, deletedPods.Has(lastVictimName))
			}
		})
	}
}

func TestRemoveNominatedNodeName(t *testing.T) {
	tests := []struct {
		name                     string
		currentNominatedNodeName string
		newNominatedNodeName     string
		patchErr                 error
		expectPatchRequest       bool
		expectedPatchData        string
	}{
		{
			name:                     "Should make patch request to clear node name",
			currentNominatedNodeName: "node1",
			expectPatchRequest:       true,
			expectedPatchData:        `{"metadata":{"uid":"foo-uid"},"status":{"nominatedNodeName":null}}`,
		},
		{
			name:                     "Should not make patch request if nominated node is already cleared",
			currentNominatedNodeName: "",
			expectPatchRequest:       false,
		},
		{
			name:                     "Should ignore NotFound error when clearing nominated node name",
			currentNominatedNodeName: "node1",
			patchErr:                 apierrors.NewNotFound(v1.Resource("pods"), "foo"),
			expectPatchRequest:       true,
			expectedPatchData:        `{"metadata":{"uid":"foo-uid"},"status":{"nominatedNodeName":null}}`,
		},
		{
			name:                     "Should ignore Invalid error when clearing nominated node name of recreated pod",
			currentNominatedNodeName: "node1",
			patchErr: apierrors.NewInvalid(v1.SchemeGroupVersion.WithKind("Pod").GroupKind(), "foo",
				field.ErrorList{field.Invalid(field.NewPath("metadata").Child("uid"), "foo-uid", "field is immutable")}),
			expectPatchRequest: true,
			expectedPatchData:  `{"metadata":{"uid":"foo-uid"},"status":{"nominatedNodeName":null}}`,
		},
	}
	for _, asyncAPICallsEnabled := range []bool{true, false} {
		for _, test := range tests {
			t.Run(test.name, func(t *testing.T) {
				logger, ctx := ktesting.NewTestContext(t)
				actualPatchRequests := 0
				var actualPatchData string
				cs := &clientsetfake.Clientset{}
				patchCalled := make(chan struct{}, 1)
				cs.AddReactor("patch", "pods", func(action clienttesting.Action) (bool, runtime.Object, error) {
					actualPatchRequests++
					patch := action.(clienttesting.PatchAction)
					actualPatchData = string(patch.GetPatch())
					patchCalled <- struct{}{}
					if test.patchErr != nil {
						return true, nil, test.patchErr
					}
					// For this test, we don't care about the result of the patched pod, just that we got the expected
					// patch request, so just returning &v1.Pod{} here is OK because scheduler doesn't use the response.
					return true, &v1.Pod{}, nil
				})

				pod := &v1.Pod{
					ObjectMeta: metav1.ObjectMeta{Name: "foo", UID: "foo-uid"},
					Status:     v1.PodStatus{NominatedNodeName: test.currentNominatedNodeName},
				}

				ctx, cancel := context.WithCancel(ctx)
				defer cancel()

				var apiCacher fwk.APICacher
				if asyncAPICallsEnabled {
					apiDispatcher := apidispatcher.New(cs, 16, apicalls.Relevances)
					apiDispatcher.Run(logger)
					defer apiDispatcher.Close()

					informerFactory := informers.NewSharedInformerFactory(cs, 0)
					queue := internalqueue.NewSchedulingQueue(nil, informerFactory, internalqueue.WithAPIDispatcher(apiDispatcher))
					apiCacher = apicache.New(queue, nil)
				}

				if err := clearNominatedNodeName(ctx, cs, apiCacher, pod); err != nil {
					t.Fatalf("Error calling removeNominatedNodeName: %v", err)
				}

				if test.expectPatchRequest {
					select {
					case <-patchCalled:
					case <-time.After(time.Second):
						t.Fatalf("Timed out while waiting for patch to be called")
					}
					if actualPatchData != test.expectedPatchData {
						t.Fatalf("Patch data mismatch: Actual was %v, but expected %v", actualPatchData, test.expectedPatchData)
					}
				} else {
					select {
					case <-patchCalled:
						t.Fatalf("Expected patch not to be called, actual patch data: %v", actualPatchData)
					case <-time.After(time.Second):
					}
				}
			})
		}
	}
}

func TestPreemptPod(t *testing.T) {
	preemptorPod := st.MakePod().Name("p").UID("p").Priority(highPriority).Obj()
	preemptorPodGroups := map[fwk.EntityKeyType]*fwk.GenericPodGroup{
		fwk.PodGroupKeyType:          fwk.NewGenericPodGroup(&schedulingv1beta1.PodGroup{ObjectMeta: metav1.ObjectMeta{Name: "pg", Namespace: "default"}}),
		fwk.CompositePodGroupKeyType: fwk.NewGenericCompositePodGroup(&schedulingv1beta1.CompositePodGroup{ObjectMeta: metav1.ObjectMeta{Name: "cpg", Namespace: "default"}}),
	}
	preemptorPods := []*v1.Pod{st.MakePod().Name("p1").UID("p1").Priority(highPriority).Obj(), st.MakePod().Name("p2").UID("p2").Priority(highPriority).Obj()}

	victimPod := st.MakePod().Name("v").UID("v").Priority(midPriority).Obj()

	tests := []struct {
		name               string
		addVictimToPrebind bool
		addVictimToWaiting bool
		expectCancel       bool
		expectedActions    []string
	}{
		{
			name:               "victim is in preBind, context should be cancelled",
			addVictimToPrebind: true,
			addVictimToWaiting: false,
			expectCancel:       true,
			expectedActions:    []string{},
		},
		{
			name:               "victim is in waiting pods, it should be rejected (no calls to apiserver)",
			addVictimToPrebind: false,
			addVictimToWaiting: true,
			expectCancel:       false,
			expectedActions:    []string{},
		},
		{
			name:               "victim is not in waiting/preBind pods, pod should be deleted",
			addVictimToPrebind: false,
			addVictimToWaiting: false,
			expectCancel:       false,
			expectedActions:    []string{"patch", "delete"},
		},
	}

	for _, preemptorType := range []fwk.EntityKeyType{fwk.PodKeyType, fwk.PodGroupKeyType, fwk.CompositePodGroupKeyType} {
		for _, tt := range tests {
			t.Run(fmt.Sprintf("%v (preemptorType: %v)", tt.name, preemptorType), func(t *testing.T) {
				podsInPreBind := frameworkruntime.NewPodsInPreBindMap()
				waitingPods := frameworkruntime.NewWaitingPodsMap()
				registeredPlugins := append([]tf.RegisterPluginFunc{
					tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New)},
					tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
					tf.RegisterPermitPlugin(waitingPermitPluginName, newWaitingPermitPlugin),
				)
				objs := []runtime.Object{preemptorPod, victimPod}
				if preemptorType != fwk.PodKeyType {
					for _, p := range preemptorPods {
						objs = append(objs, p)
					}
				}
				cs := clientsetfake.NewClientset(objs...)
				informerFactory := informers.NewSharedInformerFactory(cs, 0)
				eventBroadcaster := events.NewBroadcaster(&events.EventSinkImpl{Interface: cs.EventsV1()})
				logger, ctx := ktesting.NewTestContext(t)

				schedFramework, err := tf.NewFramework(
					ctx,
					registeredPlugins, "",
					frameworkruntime.WithClientSet(cs),
					frameworkruntime.WithSnapshotSharedLister(internalcache.NewSnapshot([]*v1.Pod{}, []*v1.Node{})),
					frameworkruntime.WithInformerFactory(informerFactory),
					frameworkruntime.WithWaitingPods(waitingPods),
					frameworkruntime.WithPodsInPreBind(podsInPreBind),
					frameworkruntime.WithLogger(logger),
					frameworkruntime.WithEventRecorder(eventBroadcaster.NewRecorder(scheme.Scheme, "test-scheduler")),
				)
				if err != nil {
					t.Fatal(err)
				}
				var victimCtx context.Context
				var cancel context.CancelCauseFunc
				if tt.addVictimToPrebind {
					victimCtx, cancel = context.WithCancelCause(context.Background())
					schedFramework.AddPodInPreBind(victimPod.UID, cancel)
				}
				if tt.addVictimToWaiting {
					pluginsWaitTime, status := schedFramework.RunPermitPlugins(ctx, framework.NewCycleState(), victimPod, "fake-node")
					if !status.IsWait() {
						t.Fatalf("Failed to add a pod to waiting list")
					}
					schedFramework.AddWaitingPod(victimPod, pluginsWaitTime)
				}
				pe := NewExecutor(schedFramework, feature.Features{})

				var preemptor ExecutorPreemptor
				if gpg, ok := preemptorPodGroups[preemptorType]; ok {
					pgInfo := &framework.PodGroupInfo{GenericPodGroup: gpg}
					preemptor = &podGroupExecutorPreemptor{PodGroupInfo: pgInfo, pods: preemptorPods}
				} else {
					preemptor = &podExecutorPreemptor{Pod: preemptorPod}
				}

				willProduceDeletionEvent, err := pe.PreemptPod(ctx, &candidate{name: "fake-node"}, preemptor, victimPod, "test-plugin")
				if err != nil {
					t.Fatal(err)
				}
				if willProduceDeletionEvent != (!tt.addVictimToPrebind && !tt.addVictimToWaiting) {
					t.Errorf("PreemptPod() willProduceDeletionEvent = %v, want %v", willProduceDeletionEvent, !tt.addVictimToPrebind && !tt.addVictimToWaiting)
				}
				if tt.expectCancel {
					if victimCtx.Err() == nil {
						t.Errorf("Context of a binding pod should be cancelled")
					}
				} else {
					if victimCtx != nil && victimCtx.Err() != nil {
						t.Errorf("Context of a normal pod should not be cancelled")
					}
				}

				// check if the API call was made
				actions := cs.Actions()
				if len(actions) != len(tt.expectedActions) {
					t.Errorf("Expected %d actions, but got %d", len(tt.expectedActions), len(actions))
				}
				for i, action := range actions {
					if action.GetVerb() != tt.expectedActions[i] {
						t.Errorf("Expected action %s, but got %s", tt.expectedActions[i], action.GetVerb())
					}
				}
			})
		}
	}
}

func TestPrepareCandidateAsyncActivatesPreemptorWithoutVictimDeletionEvent(t *testing.T) {
	metrics.Register()
	testRegistry := componentmetrics.NewKubeRegistry()
	testRegistry.MustRegister(metrics.PreemptionGoroutinesExecutionTotal)

	preemptorPod := st.MakePod().Name("p").UID("p").Priority(highPriority).Obj()
	secondPreemptorPod := st.MakePod().Name("p2").UID("p2").Priority(highPriority).Obj()
	preemptorPodGroup := &schedulingv1beta1.PodGroup{ObjectMeta: metav1.ObjectMeta{Name: "pg", UID: "pg"}}
	preemptorCompositePodGroup := &schedulingv1beta1.CompositePodGroup{ObjectMeta: metav1.ObjectMeta{Name: "cpg", UID: "cpg"}}
	waitingVictim := st.MakePod().Name("waiting-v").UID("waiting-v").Priority(midPriority).Node("node1").Obj()
	preBindVictim := st.MakePod().Name("prebind-v").UID("prebind-v").Priority(midPriority).Node("node1").Obj()
	apiVictim := st.MakePod().Name("api-v").UID("api-v").Priority(midPriority).Node("node1").Obj()
	secondAPIVictim := st.MakePod().Name("api-v2").UID("api-v2").Priority(midPriority).Node("node1").Obj()
	terminatingVictim := st.MakePod().Name("terminating-v").UID("terminating-v").Priority(midPriority).Node("node1").Terminating().Obj()
	secondTerminatingVictim := st.MakePod().Name("terminating-v2").UID("terminating-v2").Priority(midPriority).Node("node1").Terminating().Obj()

	tests := []struct {
		name                        string
		victimPods                  []*v1.Pod
		inMemoryVictim              *v1.Pod
		notFoundOnPatchVictim       *v1.Pod
		notFoundOnDeleteVictim      *v1.Pod
		addVictimToPrebind          bool
		addVictimToPrebindOnPreempt bool
		addVictimToWaiting          bool
		deleteVictimsDuringCleanup  int
		preemptorGenericPodGroup    *fwk.GenericPodGroup
		preemptorPods               []*v1.Pod
		wantPreemptorActivate       bool
	}{
		{
			name:       "terminating victim still present",
			victimPods: []*v1.Pod{terminatingVictim.DeepCopy()},
		},
		{
			name:                     "terminating victim still present for pod group",
			victimPods:               []*v1.Pod{terminatingVictim.DeepCopy()},
			preemptorGenericPodGroup: fwk.NewGenericPodGroup(preemptorPodGroup),
			preemptorPods:            []*v1.Pod{preemptorPod.DeepCopy(), secondPreemptorPod.DeepCopy()},
		},
		{
			name:                     "terminating victim still present for composite pod group",
			victimPods:               []*v1.Pod{terminatingVictim.DeepCopy()},
			preemptorGenericPodGroup: fwk.NewGenericCompositePodGroup(preemptorCompositePodGroup),
			preemptorPods:            []*v1.Pod{preemptorPod.DeepCopy(), secondPreemptorPod.DeepCopy()},
		},
		{
			name:                       "one terminating victim deleted while another still exists",
			victimPods:                 []*v1.Pod{terminatingVictim.DeepCopy(), secondTerminatingVictim.DeepCopy()},
			deleteVictimsDuringCleanup: 1,
		},
		{
			name:                       "all terminating victims deleted during cleanup",
			victimPods:                 []*v1.Pod{terminatingVictim.DeepCopy(), secondTerminatingVictim.DeepCopy()},
			deleteVictimsDuringCleanup: 2,
			wantPreemptorActivate:      true,
		},
		{
			name:                       "terminating victim deleted during cleanup",
			victimPods:                 []*v1.Pod{terminatingVictim},
			deleteVictimsDuringCleanup: 1,
			wantPreemptorActivate:      true,
		},
		{
			name:                       "terminating victim deleted during cleanup for pod group",
			victimPods:                 []*v1.Pod{terminatingVictim.DeepCopy()},
			deleteVictimsDuringCleanup: 1,
			preemptorGenericPodGroup:   fwk.NewGenericPodGroup(preemptorPodGroup),
			preemptorPods:              []*v1.Pod{preemptorPod.DeepCopy(), secondPreemptorPod.DeepCopy()},
			wantPreemptorActivate:      true,
		},
		{
			name:                       "terminating victim deleted during cleanup for composite pod group",
			victimPods:                 []*v1.Pod{terminatingVictim.DeepCopy()},
			deleteVictimsDuringCleanup: 1,
			preemptorGenericPodGroup:   fwk.NewGenericCompositePodGroup(preemptorCompositePodGroup),
			preemptorPods:              []*v1.Pod{preemptorPod.DeepCopy(), secondPreemptorPod.DeepCopy()},
			wantPreemptorActivate:      true,
		},
		{
			name:                  "last waiting pod",
			victimPods:            []*v1.Pod{waitingVictim},
			inMemoryVictim:        waitingVictim,
			addVictimToWaiting:    true,
			wantPreemptorActivate: true,
		},
		{
			name:                  "last preBind pod",
			victimPods:            []*v1.Pod{preBindVictim},
			inMemoryVictim:        preBindVictim,
			addVictimToPrebind:    true,
			wantPreemptorActivate: true,
		},
		{
			name:                        "last pod enters preBind during preemption",
			victimPods:                  []*v1.Pod{preBindVictim.DeepCopy()},
			inMemoryVictim:              preBindVictim.DeepCopy(),
			addVictimToPrebindOnPreempt: true,
			wantPreemptorActivate:       true,
		},
		{
			name:                  "last waiting pod after API-deleted victim",
			victimPods:            []*v1.Pod{apiVictim.DeepCopy(), waitingVictim.DeepCopy()},
			inMemoryVictim:        waitingVictim.DeepCopy(),
			addVictimToWaiting:    true,
			wantPreemptorActivate: true,
		},
		{
			name:                     "last waiting pod for pod group",
			victimPods:               []*v1.Pod{waitingVictim.DeepCopy()},
			inMemoryVictim:           waitingVictim.DeepCopy(),
			addVictimToWaiting:       true,
			preemptorGenericPodGroup: fwk.NewGenericPodGroup(preemptorPodGroup),
			preemptorPods:            []*v1.Pod{preemptorPod.DeepCopy(), secondPreemptorPod.DeepCopy()},
			wantPreemptorActivate:    true,
		},
		{
			name:                     "last waiting pod for composite pod group",
			victimPods:               []*v1.Pod{waitingVictim.DeepCopy()},
			inMemoryVictim:           waitingVictim.DeepCopy(),
			addVictimToWaiting:       true,
			preemptorGenericPodGroup: fwk.NewGenericCompositePodGroup(preemptorCompositePodGroup),
			preemptorPods:            []*v1.Pod{preemptorPod.DeepCopy(), secondPreemptorPod.DeepCopy()},
			wantPreemptorActivate:    true,
		},
		{
			name:                  "last victim already deleted on patch",
			victimPods:            []*v1.Pod{apiVictim.DeepCopy()},
			notFoundOnPatchVictim: apiVictim,
			wantPreemptorActivate: true,
		},
		{
			name:                   "last victim already deleted on delete",
			victimPods:             []*v1.Pod{apiVictim.DeepCopy()},
			notFoundOnDeleteVictim: apiVictim,
			wantPreemptorActivate:  true,
		},
		{
			name:                   "last victim already deleted after API-deleted victim",
			victimPods:             []*v1.Pod{apiVictim.DeepCopy(), secondAPIVictim.DeepCopy()},
			notFoundOnDeleteVictim: secondAPIVictim,
			wantPreemptorActivate:  true,
		},
		{
			name:               "non-last waiting pod",
			victimPods:         []*v1.Pod{waitingVictim.DeepCopy(), apiVictim.DeepCopy()},
			inMemoryVictim:     waitingVictim.DeepCopy(),
			addVictimToWaiting: true,
		},
		{
			name:               "non-last preBind pod",
			victimPods:         []*v1.Pod{preBindVictim.DeepCopy(), apiVictim.DeepCopy()},
			inMemoryVictim:     preBindVictim.DeepCopy(),
			addVictimToPrebind: true,
		},
		{
			name:                   "non-last already deleted pod",
			victimPods:             []*v1.Pod{secondAPIVictim.DeepCopy(), apiVictim.DeepCopy()},
			notFoundOnDeleteVictim: secondAPIVictim,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			logger, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			mu := &sync.RWMutex{}
			fakeActivator := &fakePodActivator{activatedPods: make(map[string]*v1.Pod), mu: mu, activatedCh: make(chan struct{})}
			podsInPreBind := frameworkruntime.NewPodsInPreBindMap()
			waitingPods := frameworkruntime.NewWaitingPodsMap()
			registeredPlugins := append([]tf.RegisterPluginFunc{
				tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New)},
				tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
				tf.RegisterPermitPlugin(waitingPermitPluginName, newWaitingPermitPlugin),
			)
			preemptorPods := tt.preemptorPods
			if len(preemptorPods) == 0 {
				preemptorPods = []*v1.Pod{preemptorPod.DeepCopy()}
			}
			var preemptor ExecutorPreemptor
			if tt.preemptorGenericPodGroup != nil {
				pgInfo := &framework.PodGroupInfo{GenericPodGroup: tt.preemptorGenericPodGroup}
				preemptor = &podGroupExecutorPreemptor{PodGroupInfo: pgInfo, pods: preemptorPods}
			} else {
				preemptor = &podExecutorPreemptor{Pod: preemptorPods[0]}
			}

			objects := make([]runtime.Object, 0, len(preemptorPods)+len(tt.victimPods))
			for _, pod := range preemptorPods {
				objects = append(objects, pod)
			}
			podsForSnapshot := make([]*v1.Pod, 0, len(tt.victimPods))
			for _, pod := range tt.victimPods {
				objects = append(objects, pod)
				podsForSnapshot = append(podsForSnapshot, pod)
			}
			cs := clientsetfake.NewClientset(objects...)
			if tt.notFoundOnPatchVictim != nil {
				cs.PrependReactor("patch", "pods", func(action clienttesting.Action) (bool, runtime.Object, error) {
					if action.(clienttesting.PatchAction).GetName() == tt.notFoundOnPatchVictim.Name {
						return true, nil, apierrors.NewNotFound(v1.Resource("pods"), tt.notFoundOnPatchVictim.Name)
					}
					return false, nil, nil
				})
			}
			if tt.notFoundOnDeleteVictim != nil {
				cs.PrependReactor("delete", "pods", func(action clienttesting.Action) (bool, runtime.Object, error) {
					if action.(clienttesting.DeleteAction).GetName() == tt.notFoundOnDeleteVictim.Name {
						return true, nil, apierrors.NewNotFound(v1.Resource("pods"), tt.notFoundOnDeleteVictim.Name)
					}
					return false, nil, nil
				})
			}
			informerFactory := informers.NewSharedInformerFactory(cs, 0)
			eventBroadcaster := events.NewBroadcaster(&events.EventSinkImpl{Interface: cs.EventsV1()})
			requestStopper := make(chan struct{})
			unblockCleanup := sync.OnceFunc(func() { close(requestStopper) })
			defer unblockCleanup()
			if tt.deleteVictimsDuringCleanup == 0 {
				unblockCleanup()
			}
			nominator := &fakePodNominator{
				SchedulingQueue: internalqueue.NewSchedulingQueue(nil, informerFactory),
				requestStopper:  requestStopper,
			}

			schedFwk, err := tf.NewFramework(
				ctx,
				registeredPlugins, "",
				frameworkruntime.WithClientSet(cs),
				frameworkruntime.WithSnapshotSharedLister(internalcache.NewSnapshot(podsForSnapshot, []*v1.Node{st.MakeNode().Name("node1").Obj()})),
				frameworkruntime.WithInformerFactory(informerFactory),
				frameworkruntime.WithWaitingPods(waitingPods),
				frameworkruntime.WithPodsInPreBind(podsInPreBind),
				frameworkruntime.WithLogger(logger),
				frameworkruntime.WithEventRecorder(eventBroadcaster.NewRecorder(scheme.Scheme, "test-scheduler")),
				frameworkruntime.WithPodActivator(fakeActivator),
				frameworkruntime.WithPodNominator(nominator),
			)
			if err != nil {
				t.Fatal(err)
			}

			var victimCtx context.Context
			var cancelVictim context.CancelCauseFunc
			if tt.addVictimToPrebind {
				victimCtx, cancelVictim = context.WithCancelCause(context.Background())
				schedFwk.AddPodInPreBind(tt.inMemoryVictim.UID, cancelVictim)
			}
			if tt.addVictimToWaiting {
				pluginsWaitTime, status := schedFwk.RunPermitPlugins(ctx, framework.NewCycleState(), tt.inMemoryVictim, "node1")
				if !status.IsWait() {
					t.Fatalf("Failed to add a pod to waiting list")
				}
				schedFwk.AddWaitingPod(tt.inMemoryVictim, pluginsWaitTime)
			}

			executor := NewExecutor(schedFwk, feature.Features{EnableAsyncPreemption: true})
			fakeActivator.isPreempting = func() bool {
				executor.mu.RLock()
				defer executor.mu.RUnlock()
				return executor.preempting.Has(preemptor.UID())
			}
			if tt.addVictimToPrebindOnPreempt {
				preemptFunc := executor.PreemptPod
				executor.PreemptPod = func(ctx context.Context, c fwk.PreemptionCandidate, preemptor ExecutorPreemptor, victim *v1.Pod, pluginName string) (bool, error) {
					if victim.UID == tt.inMemoryVictim.UID {
						victimCtx, cancelVictim = context.WithCancelCause(context.Background())
						schedFwk.AddPodInPreBind(victim.UID, cancelVictim)
					}
					return preemptFunc(ctx, c, preemptor, victim, pluginName)
				}
			}
			candidate := newCandidate(&extenderv1.Victims{Pods: tt.victimPods}, "node1", nil, "node1")
			victimIndexer := informerFactory.Core().V1().Pods().Informer().GetIndexer()
			for _, victim := range tt.victimPods {
				if err := victimIndexer.Add(victim); err != nil {
					t.Fatalf("Failed to add victim to informer cache: %v", err)
				}
			}
			completedGoroutines := metrics.PreemptionGoroutinesExecutionTotal.WithLabelValues(metrics.GoroutineResultSuccess, metrics.OperationToLabel(preemptor.IsResize()))
			completedBefore, err := testutil.GetCounterMetricValue(completedGoroutines)
			if err != nil {
				t.Fatalf("Failed to get completed preemption goroutines: %v", err)
			}
			executor.prepareCandidateAsync(candidate, preemptor, "test-plugin")

			if tt.deleteVictimsDuringCleanup > 0 {
				// Observe the final deletion while nomination cleanup still gates the preemptor.
				for _, victim := range tt.victimPods[:tt.deleteVictimsDuringCleanup] {
					if err := victimIndexer.Delete(victim); err != nil {
						t.Fatalf("Failed to remove terminating victim from informer cache: %v", err)
					}
				}
				if !executor.isRunningPreemption(preemptor.UID()) {
					t.Fatal("Preemptor should remain gated until nomination cleanup completes")
				}
				unblockCleanup()
			}

			if tt.wantPreemptorActivate {
				select {
				case <-fakeActivator.activatedCh:
				case <-time.After(wait.ForeverTestTimeout):
					t.Fatal("Timed out waiting for preemptor activation")
				}
			}
			// The counter is incremented after the deferred activation has completed.
			if err := wait.PollUntilContextTimeout(ctx, 10*time.Millisecond, wait.ForeverTestTimeout, false, func(ctx context.Context) (bool, error) {
				completed, err := testutil.GetCounterMetricValue(completedGoroutines)
				return completed > completedBefore, err
			}); err != nil {
				t.Fatalf("Timed out waiting for async preemption to finish: %v", err)
			}

			mu.RLock()
			defer mu.RUnlock()
			if fakeActivator.activatedWhilePreempting {
				t.Fatal("Preemptor was activated before its preempting state was cleared")
			}
			wantActivatedPods := 0
			if tt.wantPreemptorActivate {
				wantActivatedPods = len(preemptor.Pods())
			}
			if len(fakeActivator.activatedPods) != wantActivatedPods {
				t.Fatalf("Activated pod count = %d, want %d; activated pods: %v", len(fakeActivator.activatedPods), wantActivatedPods, fakeActivator.activatedPods)
			}
			for name := range preemptor.Pods() {
				_, gotActivated := fakeActivator.activatedPods[name]
				if gotActivated != tt.wantPreemptorActivate {
					t.Fatalf("Preemptor pod %q activation = %v, want %v; activated pods: %v", name, gotActivated, tt.wantPreemptorActivate, fakeActivator.activatedPods)
				}
			}
			if (tt.addVictimToPrebind || tt.addVictimToPrebindOnPreempt) && (victimCtx == nil || victimCtx.Err() == nil) {
				t.Fatalf("Expected preBind victim context to be cancelled")
			}
		})
	}
}

// TestPrepareCandidateAsyncGatesPreemptorUntilAssumeVictim checks PreEnqueue
// for a preemptor whose asynchronous preemption is still running. With
// DRAPreemption, the preemptor must stay gated until AssumeVictim told plugins
// about the victim, also when the informer shows the last victim deleted or
// terminating before the delete call returned. Otherwise it could preempt more
// pods while the resources of the victim are still being released. It must get
// activated afterwards whenever PreEnqueue gated it, because the events which
// follow may not run PreEnqueue for it again.
func TestPrepareCandidateAsyncGatesPreemptorUntilAssumeVictim(t *testing.T) {
	preemptorPod := st.MakePod().Name("p").Namespace("ns").UID("p").Priority(highPriority).Obj()
	victim := st.MakePod().Name("v").Namespace("ns").UID("v").Priority(midPriority).Node("node1").Obj()
	assumeCall := "AssumeVictim ns/v"

	// What the informer shows for the victim when PreEnqueue runs, before
	// the delete call returned.
	const (
		victimRunning     = "running"
		victimTerminating = "terminating"
		victimGone        = "gone"
	)

	for _, tc := range []struct {
		name          string
		draPreemption bool
		victimState   string
		wantGated     bool
		wantActivated bool
		wantCalls     []string
	}{
		{
			name:          "DRAPreemption, victim gone",
			draPreemption: true,
			victimState:   victimGone,
			wantGated:     true,
			wantActivated: true,
			wantCalls:     []string{assumeCall},
		},
		{
			name:          "DRAPreemption, victim terminating",
			draPreemption: true,
			victimState:   victimTerminating,
			wantGated:     true,
			wantActivated: true,
			wantCalls:     []string{assumeCall},
		},
		{
			// Without the activation, the preemptor stays gated by
			// DefaultPreemption until an event requeues it, which a pod
			// rejected only by another plugin may not get.
			name:          "DRAPreemption, victim running",
			draPreemption: true,
			victimState:   victimRunning,
			wantGated:     true,
			wantActivated: true,
			wantCalls:     []string{assumeCall},
		},
		{
			name:        "without DRAPreemption, victim gone",
			victimState: victimGone,
		},
		{
			name:        "without DRAPreemption, victim running",
			victimState: victimRunning,
			wantGated:   true,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DRAPreemption, tc.draPreemption)
			metrics.Register()
			logger, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			cs := clientsetfake.NewClientset(preemptorPod.DeepCopy(), victim.DeepCopy())
			informerFactory := informers.NewSharedInformerFactory(cs, 0)
			podStore := informerFactory.Core().V1().Pods().Informer().GetStore()
			for _, pod := range []*v1.Pod{preemptorPod, victim} {
				if err := podStore.Add(pod.DeepCopy()); err != nil {
					t.Fatal(err)
				}
			}

			mu := &sync.RWMutex{}
			fakeActivator := &fakePodActivator{activatedPods: make(map[string]*v1.Pod), mu: mu, activatedCh: make(chan struct{})}
			nominationExtensions := &tf.FakeNominationExtensionsPlugin{}
			schedFwk, err := tf.NewFramework(
				ctx,
				[]tf.RegisterPluginFunc{
					tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
					tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
					tf.RegisterPreFilterPlugin(nominationExtensions.Name(), tf.NewFakeNominationExtensionsPlugin(nominationExtensions)),
				}, "",
				frameworkruntime.WithClientSet(cs),
				frameworkruntime.WithSnapshotSharedLister(internalcache.NewSnapshot([]*v1.Pod{victim}, []*v1.Node{st.MakeNode().Name("node1").Obj()})),
				frameworkruntime.WithInformerFactory(informerFactory),
				frameworkruntime.WithWaitingPods(frameworkruntime.NewWaitingPodsMap()),
				frameworkruntime.WithPodsInPreBind(frameworkruntime.NewPodsInPreBindMap()),
				frameworkruntime.WithLogger(logger),
				frameworkruntime.WithEventRecorder(&events.FakeRecorder{}),
				frameworkruntime.WithPodActivator(fakeActivator),
				frameworkruntime.WithPodNominator(internalqueue.NewSchedulingQueue(nil, informerFactory)),
			)
			if err != nil {
				t.Fatal(err)
			}
			executor := NewExecutor(schedFwk, feature.Features{EnableAsyncPreemption: true, EnableDRAPreemption: tc.draPreemption})
			fakeActivator.isPreempting = func() bool {
				executor.mu.RLock()
				defer executor.mu.RUnlock()
				return executor.preempting.Has(preemptorPod.UID)
			}

			type observation struct {
				gated bool
				calls []string
			}
			observed := make(chan observation, 1)
			cs.PrependReactor("delete", "pods", func(action clienttesting.Action) (bool, runtime.Object, error) {
				// The watch event may reach the informer before the response
				// of the delete call reaches the executor.
				switch tc.victimState {
				case victimGone:
					if err := podStore.Delete(victim); err != nil {
						t.Error(err)
					}
				case victimTerminating:
					terminating := victim.DeepCopy()
					now := metav1.Now()
					terminating.DeletionTimestamp = &now
					if err := podStore.Update(terminating); err != nil {
						t.Error(err)
					}
				}
				observed <- observation{
					gated: executor.IsPodRunningPreemption(preemptorPod.UID),
					calls: nominationExtensions.Calls(),
				}
				return true, nil, nil
			})

			executor.prepareCandidateAsync(&candidate{
				name:    "node1",
				victims: &extenderv1.Victims{Pods: []*v1.Pod{victim}},
			}, &podExecutorPreemptor{Pod: preemptorPod}, "test-plugin")

			select {
			case o := <-observed:
				if o.gated != tc.wantGated {
					t.Errorf("Preemptor gated before the delete call returned: %v, want %v", o.gated, tc.wantGated)
				}
				if len(o.calls) != 0 {
					t.Errorf("Unexpected calls before the delete call returned: %v", o.calls)
				}
			case <-time.After(wait.ForeverTestTimeout):
				t.Fatal("Timed out waiting for the deletion of the victim")
			}
			if tc.wantActivated {
				select {
				case <-fakeActivator.activatedCh:
				case <-time.After(wait.ForeverTestTimeout):
					t.Fatal("Timed out waiting for preemptor activation")
				}
			} else if err := wait.PollUntilContextTimeout(ctx, 10*time.Millisecond, wait.ForeverTestTimeout, true /* immediate */, func(context.Context) (bool, error) {
				executor.mu.RLock()
				defer executor.mu.RUnlock()
				return len(executor.preempting) == 0, nil
			}); err != nil {
				t.Fatalf("Timed out waiting for async preemption to finish: %v", err)
			}

			mu.RLock()
			defer mu.RUnlock()
			if fakeActivator.activatedWhilePreempting {
				t.Error("Preemptor was activated before its preempting state was cleared")
			}
			if _, activated := fakeActivator.activatedPods[preemptorPod.Name]; activated != tc.wantActivated {
				t.Errorf("Preemptor activated: %v, want %v", activated, tc.wantActivated)
			}
			if diff := cmp.Diff(tc.wantCalls, nominationExtensions.Calls()); diff != "" {
				t.Errorf("Unexpected calls (-want, +got):\n%s", diff)
			}
		})
	}
}

// waitingPermitPlugin is a PermitPlugin that always returns Wait.
type waitingPermitPlugin struct{}

var _ fwk.PermitPlugin = &waitingPermitPlugin{}

const waitingPermitPluginName = "waitingPermitPlugin"

func newWaitingPermitPlugin(_ context.Context, _ runtime.Object, _ fwk.Handle) (fwk.Plugin, error) {
	return &waitingPermitPlugin{}, nil
}

func (pl *waitingPermitPlugin) Name() string {
	return waitingPermitPluginName
}

func (pl *waitingPermitPlugin) Permit(ctx context.Context, _ fwk.CycleState, _ *v1.Pod, nodeName string) (*fwk.Status, time.Duration) {
	return fwk.NewStatus(fwk.Wait, ""), 10 * time.Second
}

func TestIsPodGroupRunningPreemption(t *testing.T) {
	var (
		victim1 = st.MakePod().Namespace("ns").Name("victim1").UID("victim1").
			Node("node").SchedulerName("sch").Priority(midPriority).
			Containers([]v1.Container{st.MakeContainer().Name("container1").Obj()}).
			Obj()

		victim2 = st.MakePod().Namespace("ns").Name("victim2").UID("victim2").
			Node("node").SchedulerName("sch").Priority(midPriority).
			Containers([]v1.Container{st.MakeContainer().Name("container1").Obj()}).
			Obj()

		victimWithDeletionTimestamp = st.MakePod().Namespace("ns").Name("victim-deleted").UID("victim-deleted").
						Node("node").SchedulerName("sch").Priority(midPriority).
						Terminating().
						Containers([]v1.Container{st.MakeContainer().Name("container1").Obj()}).
						Obj()
	)

	tests := []struct {
		name            string
		preemptorID     types.UID
		preemptingSet   sets.Set[types.UID]
		lastVictimSet   map[types.UID]pendingVictim
		podsInPodLister map[string]*v1.Pod
		expectedResult  bool
	}{
		{
			name:           "preemptor not in preemptingSet",
			preemptorID:    "preemptor",
			preemptingSet:  sets.New[types.UID](),
			lastVictimSet:  map[types.UID]pendingVictim{},
			expectedResult: false,
		},
		{
			name:          "preemptor not in preemptingSet, lastVictimSet not empty",
			preemptorID:   "preemptor",
			preemptingSet: sets.New[types.UID](),
			lastVictimSet: map[types.UID]pendingVictim{
				"preemptor": {
					namespace: "ns",
					name:      "victim1",
				},
			},
			expectedResult: false,
		},
		{
			name:          "preemptor in preemptingSet, no lastVictim for preemptor",
			preemptorID:   "preemptor",
			preemptingSet: sets.New[types.UID]("preemptor"),
			lastVictimSet: map[types.UID]pendingVictim{
				"otherPod": {
					namespace: "ns",
					name:      "victim1",
				},
			},
			expectedResult: true,
		},
		{
			name:          "preemptor in preemptingSet, victim in lastVictimSet, not in PodLister",
			preemptorID:   "preemptor",
			preemptingSet: sets.New[types.UID]("preemptor"),
			lastVictimSet: map[types.UID]pendingVictim{
				"preemptor": {
					namespace: "ns",
					name:      "victim1",
				},
			},
			podsInPodLister: map[string]*v1.Pod{},
			expectedResult:  false,
		},
		{
			name:          "preemptor in preemptingSet, victim in lastVictimSet and in PodLister",
			preemptorID:   "preemptor",
			preemptingSet: sets.New[types.UID]("preemptor"),
			lastVictimSet: map[types.UID]pendingVictim{
				"preemptor": {
					namespace: "ns",
					name:      "victim1",
				},
			},
			podsInPodLister: map[string]*v1.Pod{
				"victim1": victim1,
				"victim2": victim2,
			},
			expectedResult: true,
		},
		{
			name:          "preemptor in preemptingSet, victim in lastVictimSet and in PodLister with deletion timestamp",
			preemptorID:   "preemptor",
			preemptingSet: sets.New[types.UID]("preemptor"),
			lastVictimSet: map[types.UID]pendingVictim{
				"preemptor": {
					namespace: "ns",
					name:      "victim-deleted",
				},
			},
			podsInPodLister: map[string]*v1.Pod{
				"victim1":        victim1,
				"victim-deleted": victimWithDeletionTimestamp,
			},
			expectedResult: false,
		},
	}

	for _, tt := range tests {
		t.Run(fmt.Sprintf("%v", tt.name), func(t *testing.T) {

			client := clientsetfake.NewSimpleClientset()
			informerFactory := informers.NewSharedInformerFactory(client, 0)
			for _, pod := range tt.podsInPodLister {
				err := informerFactory.Core().V1().Pods().Informer().GetIndexer().Add(pod)
				if err != nil {
					t.Errorf("Failed to add pod %v to indexer: %v", pod, err)
				}
			}
			a := &Executor{
				fh:                           &fakeHandleForLister{informerFactory: informerFactory},
				podLister:                    informerFactory.Core().V1().Pods().Lister(),
				preempting:                   tt.preemptingSet,
				lastVictimsPendingPreemption: tt.lastVictimSet,
			}

			if result := a.IsPodGroupRunningPreemption(tt.preemptorID); tt.expectedResult != result {
				t.Errorf("Expected IsPodGroupRunningPreemption to return %v but got %v", tt.expectedResult, result)
			}
		})
	}
}

type histogramState struct {
	name  string
	count uint64
	sum   float64
}

func newHistogramState(g componentmetrics.Gatherer, name string, labels map[string]string) histogramState {
	count, sum, err := getHistogramFromGatherer(g, name, labels)
	if err != nil {
		return histogramState{name: name}
	}
	return histogramState{name: name, count: count, sum: sum}
}

func (h histogramState) assertDelta(t *testing.T, before histogramState, expectedCount uint64, expectedSum float64) {
	t.Helper()
	diffCount := h.count - before.count
	if diffCount != expectedCount {
		t.Errorf("Expected %s count delta to be %d, got %d (before=%d, after=%d)", h.name, expectedCount, diffCount, before.count, h.count)
	}
	diffSum := h.sum - before.sum
	if diffSum != expectedSum {
		t.Errorf("Expected %s sum delta to be %f, got %f (before=%f, after=%f)", h.name, expectedSum, diffSum, before.sum, h.sum)
	}
}

type counterState struct {
	name string
	val  float64
}

func newCounterState(g componentmetrics.Gatherer, name string, labels map[string]string, labelName string, key string) counterState {
	vals, err := testutil.GetCounterValuesFromGatherer(g, name, labels, labelName)
	if err != nil {
		return counterState{name: name}
	}
	return counterState{name: fmt.Sprintf("%s{%s=%s}", name, labelName, key), val: vals[key]}
}

func (c counterState) assertDelta(t *testing.T, before counterState, expectedDiffVal float64) {
	t.Helper()
	diffVal := c.val - before.val
	if diffVal != expectedDiffVal {
		t.Errorf("Expected %s delta to be %f, got %f (before=%f, after=%f)", c.name, expectedDiffVal, diffVal, before.val, c.val)
	}
}

type preemptionMetricsState struct {
	workloadPreemptionVictims histogramState
	preemptionVictims         histogramState
	resizePreemptionVictims   histogramState
	workloadDisruptions       map[fwk.EntityKeyType]histogramState
	pdbViolations             counterState
	otherOpPdbViolations      counterState
}

var victimTypes = []fwk.EntityKeyType{fwk.PodKeyType, fwk.PodGroupKeyType, fwk.CompositePodGroupKeyType}

func capturePreemptionMetricsState(g componentmetrics.Gatherer, preemptor ExecutorPreemptor) preemptionMetricsState {
	preemptorType := metrics.EntityTypeToLabel(preemptor.Type())
	operation := metrics.OperationToLabel(preemptor.IsResize())
	otherOperation := metrics.OperationToLabel(!preemptor.IsResize())
	disruptions := make(map[fwk.EntityKeyType]histogramState, len(victimTypes))
	for _, vt := range victimTypes {
		disruptions[vt] = newHistogramState(g, "scheduler_preemption_workload_disruptions", map[string]string{"preemptor": preemptorType, "victim": metrics.EntityTypeToLabel(vt)})
	}
	return preemptionMetricsState{
		workloadPreemptionVictims: newHistogramState(g, "scheduler_workload_preemption_victims", map[string]string{"preemptor": preemptorType}),
		preemptionVictims:         newHistogramState(g, "scheduler_preemption_victims", map[string]string{}),
		resizePreemptionVictims:   newHistogramState(g, "scheduler_resize_preemption_victims", map[string]string{}),
		workloadDisruptions:       disruptions,
		pdbViolations:             newCounterState(g, "scheduler_preemption_pdb_violations_total", map[string]string{"operation": operation}, "preemptor", preemptorType),
		otherOpPdbViolations:      newCounterState(g, "scheduler_preemption_pdb_violations_total", map[string]string{"operation": otherOperation}, "preemptor", preemptorType),
	}
}

func verifyPreemptionMetricsDelta(t *testing.T, reg componentmetrics.KubeRegistry, preemptor ExecutorPreemptor, c fwk.PreemptionCandidate, expectedDisruptions map[fwk.EntityKeyType]int, before preemptionMetricsState) {
	t.Helper()
	preemptorType := preemptor.Type()
	after := capturePreemptionMetricsState(reg, preemptor)

	numVictims := float64(len(c.Victims().Pods))
	numPDBViolations := float64(c.Victims().NumPDBViolations)

	if preemptorType == fwk.PodKeyType {
		if preemptor.IsResize() {
			after.resizePreemptionVictims.assertDelta(t, before.resizePreemptionVictims, 1, numVictims)
			after.preemptionVictims.assertDelta(t, before.preemptionVictims, 0, 0)
		} else {
			after.preemptionVictims.assertDelta(t, before.preemptionVictims, 1, numVictims)
			after.resizePreemptionVictims.assertDelta(t, before.resizePreemptionVictims, 0, 0)
		}
		after.workloadPreemptionVictims.assertDelta(t, before.workloadPreemptionVictims, 0, 0)
	} else {
		after.workloadPreemptionVictims.assertDelta(t, before.workloadPreemptionVictims, 1, numVictims)
		after.preemptionVictims.assertDelta(t, before.preemptionVictims, 0, 0)
		after.resizePreemptionVictims.assertDelta(t, before.resizePreemptionVictims, 0, 0)
	}

	for _, vt := range victimTypes {
		n := expectedDisruptions[vt]
		expectedObservations := uint64(0)
		if n > 0 {
			expectedObservations = 1
		}
		after.workloadDisruptions[vt].assertDelta(t, before.workloadDisruptions[vt], expectedObservations, float64(n))
	}

	after.pdbViolations.assertDelta(t, before.pdbViolations, numPDBViolations)
	after.otherOpPdbViolations.assertDelta(t, before.otherOpPdbViolations, 0)
}

func TestPreemptionExecutionDurationMetric(t *testing.T) {
	nodeName := "node1"

	victim := st.MakePod().Name("victim").UID("victim").Node(nodeName).Priority(midPriority).Obj()
	preemptor := st.MakePod().Name("preemptor").UID("preemptor").Priority(highPriority).Obj()

	preemptors := []struct {
		name                     string
		isResize                 bool
		preemptorGenericPodGroup *fwk.GenericPodGroup
	}{
		{
			name: metrics.Pod,
		},
		{
			name:     "deferred resize pod",
			isResize: true,
		},
		{
			name:                     metrics.PodGroup,
			preemptorGenericPodGroup: fwk.NewGenericPodGroup(&schedulingv1beta1.PodGroup{ObjectMeta: metav1.ObjectMeta{Name: "pg1", Namespace: "default", UID: "pg1"}}),
		},
		{
			name:                     metrics.CompositePodGroup,
			preemptorGenericPodGroup: fwk.NewGenericCompositePodGroup(&schedulingv1beta1.CompositePodGroup{ObjectMeta: metav1.ObjectMeta{Name: "cpg1", Namespace: "default", UID: "cpg1"}}),
		},
	}

	tests := []struct {
		name                string
		injectDeletionError bool
		expectedResult      string
	}{
		{
			name:           "success",
			expectedResult: "success",
		},
		{
			name:                "error",
			injectDeletionError: true,
			expectedResult:      "error",
		},
	}

	for _, async := range []bool{false, true} {
		for _, p := range preemptors {
			for _, tt := range tests {
				t.Run(fmt.Sprintf("%s preemptor, %s (async=%v)", p.name, tt.name, async), func(t *testing.T) {
					testRegistry := componentmetrics.NewKubeRegistry()
					testRegistry.MustRegister(metrics.PreemptionExecutionDuration)
					testRegistry.MustRegister(metrics.PreemptionGoroutinesExecutionTotal)

					_, ctx := ktesting.NewTestContext(t)
					ctx, cancel := context.WithCancel(ctx)
					defer cancel()

					cs := clientsetfake.NewClientset(victim)
					if tt.injectDeletionError {
						cs.PrependReactor("delete", "pods", func(action clienttesting.Action) (bool, runtime.Object, error) {
							return true, nil, errors.New("delete failed")
						})
					}

					informerFactory := informers.NewSharedInformerFactory(cs, 0)
					eventBroadcaster := events.NewBroadcaster(&events.EventSinkImpl{Interface: cs.EventsV1()})

					queue := internalqueue.NewSchedulingQueue(nil, informerFactory)
					fwk, err := tf.NewFramework(
						ctx,
						[]tf.RegisterPluginFunc{
							tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
							tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
						},
						"",
						frameworkruntime.WithClientSet(cs),
						frameworkruntime.WithInformerFactory(informerFactory),
						frameworkruntime.WithWaitingPods(frameworkruntime.NewWaitingPodsMap()),
						frameworkruntime.WithPodsInPreBind(frameworkruntime.NewPodsInPreBindMap()),
						frameworkruntime.WithSnapshotSharedLister(internalcache.NewSnapshot([]*v1.Pod{victim}, []*v1.Node{st.MakeNode().Name(nodeName).Capacity(veryLargeRes).Obj()})),
						frameworkruntime.WithEventRecorder(eventBroadcaster.NewRecorder(scheme.Scheme, "test-scheduler")),
						frameworkruntime.WithPodNominator(queue),
						frameworkruntime.WithPodActivator(queue),
					)
					if err != nil {
						t.Fatal(err)
					}
					informerFactory.StartWithContext(ctx)

					executor := NewExecutor(fwk, feature.Features{EnableAsyncPreemption: async})
					var execPreemptor ExecutorPreemptor
					if p.preemptorGenericPodGroup != nil {
						pgInfo := &framework.PodGroupInfo{GenericPodGroup: p.preemptorGenericPodGroup}
						execPreemptor = &podGroupExecutorPreemptor{PodGroupInfo: pgInfo, pods: []*v1.Pod{preemptor}}
					} else {
						preemptorPod := preemptor
						if p.isResize {
							preemptorPod = st.MakePod().Name("preemptor").UID("preemptor").Node(nodeName).Priority(highPriority).
								Condition(v1.PodResizePending, v1.ConditionTrue, v1.PodReasonDeferred).Obj()
						}
						execPreemptor = &podExecutorPreemptor{Pod: preemptorPod, isResize: p.isResize}
					}
					candidate := &candidate{
						name: nodeName,
						victims: &extenderv1.Victims{
							Pods: []*v1.Pod{victim},
						},
					}

					// Capture metrics before
					preemptorType := execPreemptor.Type()
					operation := metrics.OperationToLabel(execPreemptor.IsResize())
					otherOperation := metrics.OperationToLabel(!execPreemptor.IsResize())
					stateBefore := captureExecutionDurationMetric(testRegistry, preemptorType, operation, tt.expectedResult)
					otherStateBefore := captureExecutionDurationMetric(testRegistry, preemptorType, otherOperation, tt.expectedResult)
					goroutinesBefore := newCounterState(testRegistry, "scheduler_preemption_goroutines_execution_total", map[string]string{"operation": operation}, "result", tt.expectedResult)
					otherGoroutinesBefore := newCounterState(testRegistry, "scheduler_preemption_goroutines_execution_total", map[string]string{"operation": otherOperation}, "result", tt.expectedResult)

					if async {
						executor.prepareCandidateAsync(candidate, execPreemptor, "test-plugin")
						// Wait for async preemption to complete
						err := wait.PollUntilContextTimeout(ctx, time.Millisecond*50, wait.ForeverTestTimeout, false, func(ctx context.Context) (bool, error) {
							executor.mu.Lock()
							defer executor.mu.Unlock()
							return len(executor.preempting) == 0, nil
						})
						if err != nil {
							t.Fatal("async preemption did not complete in time")
						}
					} else {
						executor.prepareCandidate(ctx, candidate, execPreemptor, "test-plugin")
					}

					// Capture metrics after
					stateAfter := captureExecutionDurationMetric(testRegistry, preemptorType, operation, tt.expectedResult)
					otherStateAfter := captureExecutionDurationMetric(testRegistry, preemptorType, otherOperation, tt.expectedResult)
					goroutinesAfter := newCounterState(testRegistry, "scheduler_preemption_goroutines_execution_total", map[string]string{"operation": operation}, "result", tt.expectedResult)
					otherGoroutinesAfter := newCounterState(testRegistry, "scheduler_preemption_goroutines_execution_total", map[string]string{"operation": otherOperation}, "result", tt.expectedResult)

					diff := stateAfter.count - stateBefore.count
					if diff != 1 {
						t.Errorf("Expected %s count delta for %s preemptor (operation=%s) to be 1, got %d", tt.expectedResult, preemptorType, operation, diff)
					}
					if otherDiff := otherStateAfter.count - otherStateBefore.count; otherDiff != 0 {
						t.Errorf("Expected %s count delta for %s preemptor (operation=%s) to be 0, got %d", tt.expectedResult, preemptorType, otherOperation, otherDiff)
					}
					if async {
						goroutinesAfter.assertDelta(t, goroutinesBefore, 1)
						otherGoroutinesAfter.assertDelta(t, otherGoroutinesBefore, 0)
					}
				})
			}
		}
	}
}

type executionDurationMetricState struct {
	count uint64
}

func captureExecutionDurationMetric(g componentmetrics.Gatherer, preemptorType fwk.EntityKeyType, operation, status string) executionDurationMetricState {
	state := executionDurationMetricState{}
	if count, _, err := getHistogramFromGatherer(g, "scheduler_preemption_execution_duration_seconds", map[string]string{"preemptor": metrics.EntityTypeToLabel(preemptorType), "operation": operation, "result": status}); err == nil {
		state.count = count
	}
	return state
}

func TestIsPodGroupWaitingForVictims(t *testing.T) {
	nodes := []*v1.Node{
		st.MakeNode().Name("node1").Obj(),
		st.MakeNode().Name("node2").Obj(),
	}

	makeTerminatingVictim := func(name, nodeName string, priority int32) *st.PodWrapper {
		return st.MakePod().Name(name).UID(name).Namespace("default").Node(nodeName).Priority(priority).
			Condition(v1.DisruptionTarget, v1.ConditionTrue, v1.PodReasonPreemptionByScheduler).
			Terminating()
	}
	makePreemptor := func(priority int32, nominatedNodes ...string) fwk.PodGroupInfo {
		var pods []*v1.Pod
		for i, nnn := range nominatedNodes {
			p := st.MakePod().Name(fmt.Sprintf("p-%d", i)).UID(fmt.Sprintf("p-%d", i)).Namespace("default").Priority(priority)
			if nnn != "" {
				p = p.NominatedNodeName(nnn)
			}
			pods = append(pods, p.Obj())
		}
		return newTestPodGroupInfo(
			st.MakePodGroup().Name("preemptor-pg").Namespace("default").Priority(priority).Obj(),
			nil,
			pods,
		)
	}
	makeGangPreemptor := func(name string, minCount int32, nominatedNodes ...string) *framework.PodGroupInfo {
		return &framework.PodGroupInfo{
			GenericPodGroup: fwk.NewGenericPodGroup(st.MakePodGroup().Name(name).Namespace("default").Priority(highPriority).MinCount(minCount).Obj()),
			UnscheduledPods: makePreemptor(highPriority, nominatedNodes...).GetAllUnscheduledPods(),
		}
	}
	makeCompositePreemptor := func(name string, minGroupCount int32, children ...*framework.PodGroupInfo) *framework.PodGroupInfo {
		return framework.NewPodGroupInfo(
			fwk.NewGenericCompositePodGroup(st.MakeCompositePodGroup().Name(name).Namespace("default").Priority(highPriority).MinGroupCount(minGroupCount).Obj()),
			children...,
		)
	}

	tests := []struct {
		name                    string
		enableCompositePodGroup bool
		initPods                []*v1.Pod
		initPodGroups           []*schedulingv1beta1.PodGroup
		initCompositePodGroups  []*schedulingv1beta1.CompositePodGroup
		preemptor               fwk.PodGroupInfo
		want                    bool
	}{
		{
			name: "returns true when member has nominated node with lower-priority pod terminating by preemption",
			initPods: []*v1.Pod{
				makeTerminatingVictim("victim", "node1", lowPriority).Obj(),
			},
			preemptor: makePreemptor(highPriority, "node1"),
			want:      true,
		},
		{
			name: "returns true when not all preemptor pods have nominations, but one nominated node has a terminating victim",
			initPods: []*v1.Pod{
				st.MakePod().Name("running-pod").UID("running-pod").Namespace("default").Node("node1").Priority(lowPriority).Obj(),
				makeTerminatingVictim("victim", "node2", lowPriority).Obj(),
			},
			preemptor: makePreemptor(highPriority, "", "node1", "node2"),
			want:      true,
		},
		{
			name: "returns false when remaining nominations cannot satisfy the gang's minCount",
			initPods: []*v1.Pod{
				makeTerminatingVictim("victim", "node2", lowPriority).Obj(),
			},
			preemptor: makeGangPreemptor("preemptor-pg", 2, "", "node2"),
			want:      false,
		},
		{
			name: "returns true when all gang members are nominated",
			initPods: []*v1.Pod{
				makeTerminatingVictim("victim1", "node1", lowPriority).Obj(),
				makeTerminatingVictim("victim2", "node2", lowPriority).Obj(),
			},
			preemptor: makeGangPreemptor("preemptor-pg", 2, "node1", "node2"),
			want:      true,
		},
		{
			name: "returns true when remaining nominations still satisfy the gang's minCount",
			initPods: []*v1.Pod{
				makeTerminatingVictim("victim", "node2", lowPriority).Obj(),
			},
			preemptor: makeGangPreemptor("preemptor-pg", 1, "", "node2"),
			want:      true,
		},
		{
			name: "returns true when multiple gang members are nominated to the same node",
			initPods: []*v1.Pod{
				makeTerminatingVictim("victim", "node2", lowPriority).Obj(),
			},
			preemptor: makeGangPreemptor("preemptor-pg", 2, "node2", "node2"),
			want:      true,
		},
		{
			name: "returns true when scheduled members and remaining nominations satisfy the gang's minCount",
			initPods: []*v1.Pod{
				st.MakePod().Name("scheduled").UID("scheduled").Namespace("default").Node("node1").Priority(highPriority).PodGroupName("preemptor-pg").Obj(),
				makeTerminatingVictim("victim", "node2", lowPriority).Obj(),
			},
			preemptor: makeGangPreemptor("preemptor-pg", 2, "", "node2"),
			want:      true,
		},
		{
			name: "returns false when scheduled members and remaining nominations cannot satisfy the gang's minCount",
			initPods: []*v1.Pod{
				st.MakePod().Name("scheduled").UID("scheduled").Namespace("default").Node("node1").Priority(highPriority).PodGroupName("preemptor-pg").Obj(),
				makeTerminatingVictim("victim", "node2", lowPriority).Obj(),
			},
			preemptor: makeGangPreemptor("preemptor-pg", 3, "", "node2"),
			want:      false,
		},
		{
			name:                    "returns false when remaining nominations cannot satisfy minGroupCount",
			enableCompositePodGroup: true,
			initPods: []*v1.Pod{
				makeTerminatingVictim("victim", "node2", lowPriority).Obj(),
			},
			preemptor: makeCompositePreemptor("preemptor-cpg", 2,
				makeGangPreemptor("child1", 1, ""),
				makeGangPreemptor("child2", 1, "node2"),
			),
			want: false,
		},
		{
			name:                    "returns false when nominated pods satisfy minGroupCount but nominated child groups do not",
			enableCompositePodGroup: true,
			initPods: []*v1.Pod{
				makeTerminatingVictim("victim", "node2", lowPriority).Obj(),
			},
			preemptor: makeCompositePreemptor("preemptor-cpg", 2,
				makeGangPreemptor("child1", 2, "node2", "node2"),
				makeGangPreemptor("child2", 1, ""),
			),
			want: false,
		},
		{
			name:                    "returns true when remaining nominated child groups still satisfy minGroupCount",
			enableCompositePodGroup: true,
			initPods: []*v1.Pod{
				makeTerminatingVictim("victim", "node2", lowPriority).Obj(),
			},
			preemptor: makeCompositePreemptor("preemptor-cpg", 1,
				makeGangPreemptor("child1", 1, ""),
				makeGangPreemptor("child2", 1, "node2"),
			),
			want: true,
		},
		{
			name:                    "returns true when scheduled child groups and nominations satisfy minGroupCount",
			enableCompositePodGroup: true,
			initPods: []*v1.Pod{
				st.MakePod().Name("scheduled").UID("scheduled").Namespace("default").Node("node1").Priority(highPriority).PodGroupName("child1").Obj(),
				makeTerminatingVictim("victim", "node2", lowPriority).Obj(),
			},
			preemptor: makeCompositePreemptor("preemptor-cpg", 2,
				makeGangPreemptor("child1", 1),
				makeGangPreemptor("child2", 1, "node2"),
			),
			want: true,
		},
		{
			name:                    "returns false when scheduled child members do not satisfy their minCount",
			enableCompositePodGroup: true,
			initPods: []*v1.Pod{
				st.MakePod().Name("scheduled").UID("scheduled").Namespace("default").Node("node1").Priority(highPriority).PodGroupName("child1").Obj(),
				makeTerminatingVictim("victim", "node2", lowPriority).Obj(),
			},
			preemptor: makeCompositePreemptor("preemptor-cpg", 2,
				makeGangPreemptor("child1", 2),
				makeGangPreemptor("child2", 1, "node2"),
			),
			want: false,
		},
		{
			name:                    "returns false when nested composite pod group cannot satisfy minGroupCount",
			enableCompositePodGroup: true,
			initPods: []*v1.Pod{
				makeTerminatingVictim("victim", "node2", lowPriority).Obj(),
			},
			preemptor: makeCompositePreemptor("preemptor-cpg", 1,
				makeCompositePreemptor("child-cpg", 2,
					makeGangPreemptor("child1", 1, ""),
					makeGangPreemptor("child2", 1, "node2"),
				),
			),
			want: false,
		},
		{
			name:                    "returns true when nested composite pod group and scheduled child satisfy minGroupCount",
			enableCompositePodGroup: true,
			initPods: []*v1.Pod{
				st.MakePod().Name("scheduled").UID("scheduled").Namespace("default").Node("node1").Priority(highPriority).PodGroupName("child3").Obj(),
				makeTerminatingVictim("victim", "node2", lowPriority).Obj(),
			},
			preemptor: makeCompositePreemptor("preemptor-cpg", 2,
				makeCompositePreemptor("child-cpg", 1,
					makeGangPreemptor("child1", 1, ""),
					makeGangPreemptor("child2", 1, "node2"),
				),
				makeGangPreemptor("child3", 1),
			),
			want: true,
		},
		{
			name: "returns false when no member has NominatedNodeName set",
			initPods: []*v1.Pod{
				makeTerminatingVictim("victim", "node1", lowPriority).Obj(),
			},
			preemptor: makePreemptor(highPriority, "", ""),
			want:      false,
		},
		{
			name: "returns false when nominated node is not found in snapshot",
			initPods: []*v1.Pod{
				makeTerminatingVictim("victim", "node1", lowPriority).Obj(),
			},
			preemptor: makePreemptor(highPriority, "non-existent-node"),
			want:      false,
		},
		{
			name: "returns false when terminating pod is on non-nominated node",
			initPods: []*v1.Pod{
				makeTerminatingVictim("victim", "node2", lowPriority).Obj(),
				st.MakePod().Name("other-pod").UID("other-pod").Namespace("default").Node("node1").Priority(lowPriority).Obj(),
			},
			preemptor: makePreemptor(highPriority, "", "node1"),
			want:      false,
		},
		{
			name: "returns false when pod on nominated node is terminating without preemption condition",
			initPods: []*v1.Pod{
				st.MakePod().Name("victim").UID("victim").Namespace("default").Node("node1").Priority(lowPriority).Terminating().Obj(),
			},
			preemptor: makePreemptor(highPriority, "node1"),
			want:      false,
		},
		{
			name: "returns false when pod on nominated node has preemption condition but is not terminating",
			initPods: []*v1.Pod{
				st.MakePod().Name("victim").UID("victim").Namespace("default").Node("node1").Priority(lowPriority).
					Condition(v1.DisruptionTarget, v1.ConditionTrue, v1.PodReasonPreemptionByScheduler).Obj(),
			},
			preemptor: makePreemptor(highPriority, "node1"),
			want:      false,
		},
		{
			name: "returns false when terminating pod on nominated node has equal or higher priority",
			initPods: []*v1.Pod{
				makeTerminatingVictim("equal-victim", "node1", midPriority).Obj(),
				makeTerminatingVictim("higher-victim", "node2", highPriority).Obj(),
			},
			preemptor: makePreemptor(midPriority, "node1", "node2"),
			want:      false,
		},
		{
			name: "returns true when terminating pod on nominated node belongs to a lower-priority PodGroup with DisruptionModeAll",
			initPods: []*v1.Pod{
				makeTerminatingVictim("victim", "node1", lowPriority).PodGroupName("victim-pg").Obj(),
			},
			initPodGroups: []*schedulingv1beta1.PodGroup{
				st.MakePodGroup().Name("victim-pg").Namespace("default").UID("victim-pg").Priority(lowPriority).DisruptionModeAll().Obj(),
			},
			preemptor: makePreemptor(highPriority, "node1"),
			want:      true,
		},
		{
			name: "returns true when terminating pod on nominated node belongs to a lower-priority PodGroup with DisruptionModeSingle",
			initPods: []*v1.Pod{
				makeTerminatingVictim("victim", "node1", lowPriority).PodGroupName("victim-pg").Obj(),
			},
			initPodGroups: []*schedulingv1beta1.PodGroup{
				st.MakePodGroup().Name("victim-pg").Namespace("default").UID("victim-pg").Priority(lowPriority).DisruptionModeSingle().Obj(),
			},
			preemptor: makePreemptor(highPriority, "node1"),
			want:      true,
		},
		{
			name: "returns false when terminating pod on nominated node belongs to a higher-priority PodGroup with DisruptionModeAll",
			initPods: []*v1.Pod{
				makeTerminatingVictim("victim", "node1", highPriority).PodGroupName("victim-pg").Obj(),
			},
			initPodGroups: []*schedulingv1beta1.PodGroup{
				st.MakePodGroup().Name("victim-pg").Namespace("default").UID("victim-pg").Priority(highPriority).DisruptionModeAll().Obj(),
			},
			preemptor: makePreemptor(midPriority, "node1"),
			want:      false,
		},
		{
			name: "returns false when terminating pod on nominated node belongs to a higher-priority PodGroup with DisruptionModeSingle",
			initPods: []*v1.Pod{
				makeTerminatingVictim("victim", "node1", highPriority).PodGroupName("victim-pg").Obj(),
			},
			initPodGroups: []*schedulingv1beta1.PodGroup{
				st.MakePodGroup().Name("victim-pg").Namespace("default").UID("victim-pg").Priority(highPriority).DisruptionModeSingle().Obj(),
			},
			preemptor: makePreemptor(midPriority, "node1"),
			want:      false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
				features.GenericWorkload:                 true,
				features.TopologyAwareWorkloadScheduling: true,
				features.CompositePodGroup:               tt.enableCompositePodGroup,
			})
			client := clientsetfake.NewSimpleClientset()
			informerFactory := informers.NewSharedInformerFactory(client, 0)
			var addPreemptorGroups func(fwk.PodGroupInfo)
			addPreemptorGroups = func(pgInfo fwk.PodGroupInfo) {
				if pg := pgInfo.GetPodGroup(); pg != nil {
					tt.initPodGroups = append(tt.initPodGroups, pg)
					return
				}
				tt.initCompositePodGroups = append(tt.initCompositePodGroups, pgInfo.GetCompositePodGroup())
				for _, child := range pgInfo.GetChildren() {
					addPreemptorGroups(child)
				}
			}
			addPreemptorGroups(tt.preemptor)
			snapshot := internalcache.NewTestSnapshotWithPodGroups(tt.initPods, nodes, tt.initPodGroups, tt.initCompositePodGroups)
			fh := &fakeHandleForLister{
				informerFactory: informerFactory,
				snapshot:        snapshot,
			}
			executor := NewExecutor(fh, feature.NewSchedulerFeaturesFromGates(utilfeature.DefaultFeatureGate))

			_, ctx := ktesting.NewTestContext(t)
			if got := executor.IsPodGroupWaitingForVictims(ctx, tt.preemptor); got != tt.want {
				t.Errorf("IsPodGroupWaitingForVictims() = %v, want %v", got, tt.want)
			}
		})
	}
}
