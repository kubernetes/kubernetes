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

package evictionrequest

import (
	"slices"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"

	v1 "k8s.io/api/core/v1"
	lifecyclev1alpha1 "k8s.io/api/lifecycle/v1alpha1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	lifecycleapply "k8s.io/client-go/applyconfigurations/lifecycle/v1alpha1"
	metav1ac "k8s.io/client-go/applyconfigurations/meta/v1"
	"k8s.io/client-go/informers"
	"k8s.io/client-go/kubernetes/fake"
	testingclock "k8s.io/utils/clock/testing"
)

// TesValidate tests early validation
func TestValidate(t *testing.T) {
	now := time.Now()
	clock := testingclock.NewFakePassiveClock(now)
	oldClock := testingclock.NewFakePassiveClock(now.Add(-time.Minute))
	tests := []struct {
		name                        string
		hasEvictions                bool
		target                      lifecyclev1alpha1.EvictionTarget
		pod                         *v1.Pod
		conditions                  []metav1.Condition
		isDuplicate                 bool
		testEviction                bool
		testEvictionRequest         bool
		evictionRequestCreationTime time.Time
		expected                    []metav1ac.ConditionApplyConfiguration
		expectChanged               bool
		expectAddAfter              *time.Duration
	}{
		{
			name:                "valid_pod",
			target:              mkValidPodTarget("my-pod", "uid-1"),
			pod:                 mkValidPod("my-pod", "uid-1"),
			expected:            nil,
			testEvictionRequest: true,
		},

		{
			name:                "pod_not_found_after_eviction",
			hasEvictions:        true,
			target:              mkValidPodTarget("my-pod", "uid-1"),
			expected:            nil,
			testEvictionRequest: true,
		},
		{
			name:                "UID_mismatch_after_eviction",
			hasEvictions:        true,
			target:              mkValidPodTarget("my-pod", "uid-1"),
			pod:                 mkValidPod("my-pod", "uid-2"),
			expected:            nil,
			testEvictionRequest: true,
		},
		{
			name:                        "pod_not_found_after_eviction_request_creation(race_prevention)",
			target:                      mkValidPodTarget("my-pod", "uid-1"),
			pod:                         nil,
			evictionRequestCreationTime: clock.Now().Add(-time.Second),
			expectAddAfter:              new(2 * time.Second),
		},
		{
			name:   "pod_not_found",
			target: mkValidPodTarget("my-pod", "uid-1"),
			pod:    nil,
			expected: []metav1ac.ConditionApplyConfiguration{
				*conditionApplyConf(clock.Now(), lifecyclev1alpha1.EvictionConditionFailed,
					metav1.ConditionTrue, lifecyclev1alpha1.EvictionConditionReasonEvictionInvalid,
					"Target pod not found."),
				*conditionApplyConf(clock.Now(), lifecyclev1alpha1.EvictionConditionTargetEvicted,
					metav1.ConditionFalse, lifecyclev1alpha1.EvictionConditionReasonEvictionFailed, ""),
			},
			evictionRequestCreationTime: clock.Now().Add(3 * -time.Second),
			expectChanged:               true,
			testEvictionRequest:         true,
		},
		{
			name:   "UID_mismatch",
			target: mkValidPodTarget("my-pod", "uid-1"),
			pod:    mkValidPod("my-pod", "uid-2"),
			expected: []metav1ac.ConditionApplyConfiguration{
				*conditionApplyConf(clock.Now(), lifecyclev1alpha1.EvictionConditionFailed,
					metav1.ConditionTrue, lifecyclev1alpha1.EvictionConditionReasonEvictionInvalid,
					"Target pod UID mismatch: expected uid-1, got uid-2."),
				*conditionApplyConf(clock.Now(), lifecyclev1alpha1.EvictionConditionTargetEvicted,
					metav1.ConditionFalse, lifecyclev1alpha1.EvictionConditionReasonEvictionFailed, ""),
			},
			expectChanged:       true,
			testEvictionRequest: true,
		},
		{
			name:   "pod_with_PodGroup",
			target: mkValidPodTarget("my-pod", "uid-1"),
			pod: func() *v1.Pod {
				pod := mkValidPod("my-pod", "uid-1")
				pod.Spec.SchedulingGroup = &v1.PodSchedulingGroup{PodGroupName: new("my-podgroup")}
				return pod
			}(),
			expected: []metav1ac.ConditionApplyConfiguration{
				*conditionApplyConf(clock.Now(), lifecyclev1alpha1.EvictionConditionFailed,
					metav1.ConditionTrue, lifecyclev1alpha1.EvictionConditionReasonEvictionInvalid,
					"Target pod references a SchedulingGroup. Eviction is currently not supported."),
				*conditionApplyConf(clock.Now(), lifecyclev1alpha1.EvictionConditionTargetEvicted,
					metav1.ConditionFalse, lifecyclev1alpha1.EvictionConditionReasonEvictionFailed, ""),
			},
			expectChanged:       true,
			testEviction:        true,
			testEvictionRequest: true,
		},
		{
			name:        "duplicate_eviction",
			target:      mkValidPodTarget("my-pod", "uid-1"),
			pod:         mkValidPod("my-pod", "uid-1"),
			isDuplicate: true,
			expected: []metav1ac.ConditionApplyConfiguration{
				*conditionApplyConf(clock.Now(), lifecyclev1alpha1.EvictionConditionFailed,
					metav1.ConditionTrue, lifecyclev1alpha1.EvictionConditionReasonEvictionInvalid,
					"Active Eviction already exists for the same target."),
				*conditionApplyConf(clock.Now(), lifecyclev1alpha1.EvictionConditionTargetEvicted,
					metav1.ConditionFalse, lifecyclev1alpha1.EvictionConditionReasonEvictionFailed, ""),
			},
			expectChanged: true,
			testEviction:  true,
		},
		{
			name:   "empty_target",
			target: lifecyclev1alpha1.EvictionTarget{},
			pod:    nil,
			expected: []metav1ac.ConditionApplyConfiguration{
				*conditionApplyConf(clock.Now(), lifecyclev1alpha1.EvictionConditionFailed,
					metav1.ConditionTrue, lifecyclev1alpha1.EvictionConditionReasonEvictionInvalid,
					"Unsupported target type."),
				*conditionApplyConf(clock.Now(), lifecyclev1alpha1.EvictionConditionTargetEvicted,
					metav1.ConditionFalse, lifecyclev1alpha1.EvictionConditionReasonEvictionFailed, ""),
			},
			expectChanged:       true,
			testEviction:        true,
			testEvictionRequest: true,
		},
		{
			name:   "empty_target(condition_already_set)",
			target: lifecyclev1alpha1.EvictionTarget{},
			pod:    nil,
			conditions: []metav1.Condition{
				{
					Type:    string(lifecyclev1alpha1.EvictionConditionTargetEvicted),
					Status:  metav1.ConditionFalse,
					Reason:  string(lifecyclev1alpha1.EvictionConditionReasonEvictionFailed),
					Message: "",
				},
				{
					Type:    string(lifecyclev1alpha1.EvictionConditionFailed),
					Status:  metav1.ConditionTrue,
					Reason:  string(lifecyclev1alpha1.EvictionConditionReasonEvictionInvalid),
					Message: "Unsupported target type.",
				},
			},
			expected: []metav1ac.ConditionApplyConfiguration{
				*conditionApplyConf(clock.Now(), lifecyclev1alpha1.EvictionConditionFailed,
					metav1.ConditionTrue, lifecyclev1alpha1.EvictionConditionReasonEvictionInvalid,
					"Unsupported target type."),
				*conditionApplyConf(clock.Now(), lifecyclev1alpha1.EvictionConditionTargetEvicted,
					metav1.ConditionFalse, lifecyclev1alpha1.EvictionConditionReasonEvictionFailed, ""),
			},
			testEviction:        true,
			testEvictionRequest: true,
		},
		{
			name:   "empty_target(updates_existing_condition)",
			target: lifecyclev1alpha1.EvictionTarget{},
			pod:    nil,
			conditions: []metav1.Condition{
				{
					Type:               string(lifecyclev1alpha1.EvictionConditionFailed),
					Status:             metav1.ConditionFalse,
					Reason:             string(lifecyclev1alpha1.EvictionConditionReasonEvictionInvalid),
					Message:            "Unsupported target type.",
					LastTransitionTime: metav1.Time{Time: oldClock.Now()},
				},
			},
			expected: []metav1ac.ConditionApplyConfiguration{
				*conditionApplyConf(clock.Now(), lifecyclev1alpha1.EvictionConditionFailed,
					metav1.ConditionTrue, lifecyclev1alpha1.EvictionConditionReasonEvictionInvalid,
					"Unsupported target type."),
				*conditionApplyConf(clock.Now(), lifecyclev1alpha1.EvictionConditionTargetEvicted,
					metav1.ConditionFalse, lifecyclev1alpha1.EvictionConditionReasonEvictionFailed, ""),
			},
			expectChanged:       true,
			testEviction:        true,
			testEvictionRequest: true,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			// always test EvictionRequest, Eviction has only a subset of validations
			if tc.testEviction {
				eviction := &lifecyclev1alpha1.Eviction{
					Status: lifecyclev1alpha1.EvictionStatus{
						Conditions: tc.conditions,
					},
				}
				failed, evicted, changed := validateEviction(clock.Now(), eviction, newTargetInfoForEviction(tc.target, tc.pod), tc.isDuplicate)
				var got []metav1ac.ConditionApplyConfiguration
				if failed != nil {
					got = append(got, *failed)
				}
				if evicted != nil {
					got = append(got, *evicted)
				}
				if diff := cmp.Diff(tc.expected, got); diff != "" {
					t.Errorf("unexpected conditions update for validateEviction (-want +got):\n%s", diff)
				}
				if tc.expectChanged != changed {
					t.Errorf("got changed %v, want %v", changed, tc.expectChanged)
				}
			}
			if tc.testEvictionRequest {
				evictionRequest := &lifecyclev1alpha1.EvictionRequest{
					CreationTimestamp: metav1.Time{Time: tc.evictionRequestCreationTime},
					Status: lifecyclev1alpha1.EvictionRequestStatus{
						Conditions: tc.conditions,
					},
				}
				failed, evicted, changed, addAfter := validateEvictionRequest(clock.Now(), evictionRequest,
					newTargetInfoForEviction(tc.target, tc.pod), tc.hasEvictions)
				var got []metav1ac.ConditionApplyConfiguration
				if failed != nil {
					got = append(got, *failed)
				}
				if evicted != nil {
					got = append(got, *evicted)
				}
				if diff := cmp.Diff(tc.expected, got); diff != "" {
					t.Errorf("unexpected conditions update for validateEvictionRequest (-want +got):\n%s", diff)
				}
				if tc.expectChanged != changed {
					t.Errorf("got changed %v, want %v", changed, tc.expectChanged)
				}
				if diff := cmp.Diff(tc.expectAddAfter, addAfter); diff != "" {
					t.Errorf("unexpected addAfter for validateEvictionRequest (-want +got):\n%s", diff)
				}
			}
		})
	}
}

func TestComputeEvictionConditions(t *testing.T) {
	now := time.Now()
	clock := testingclock.NewFakePassiveClock(now)
	oldClock := testingclock.NewFakePassiveClock(now.Add(-time.Minute))
	tests := []struct {
		name                        string
		conditions                  []metav1.Condition
		isWaitingForResponderUpdate bool
		isGone                      bool
		isTerminal                  bool
		isCanceled                  bool
		isProgressionDone           bool
		expected                    []metav1ac.ConditionApplyConfiguration
		expectChanged               bool
	}{
		{
			name:   "pod_deleted",
			isGone: true,
			expected: []metav1ac.ConditionApplyConfiguration{
				*conditionApplyConf(clock.Now(), lifecyclev1alpha1.EvictionConditionFailed,
					metav1.ConditionFalse, lifecyclev1alpha1.EvictionConditionReasonSucceeded,
					""),
				*conditionApplyConf(clock.Now(), lifecyclev1alpha1.EvictionConditionTargetEvicted,
					metav1.ConditionTrue, lifecyclev1alpha1.EvictionConditionReasonPodDeleted, "Target pod has been deleted."),
			},
			expectChanged: true,
		},
		{
			name:                        "pod_deleted(waiting)",
			isGone:                      true,
			isWaitingForResponderUpdate: true,
			expected: []metav1ac.ConditionApplyConfiguration{
				*conditionApplyConf(clock.Now(), lifecyclev1alpha1.EvictionConditionFailed,
					metav1.ConditionFalse, lifecyclev1alpha1.EvictionConditionReasonAwaitingEviction,
					""),
				*conditionApplyConf(clock.Now(), lifecyclev1alpha1.EvictionConditionTargetEvicted,
					metav1.ConditionFalse, lifecyclev1alpha1.EvictionConditionReasonAwaitingEviction, "Target is evicted, but waiting for the last active responder update."),
			},
			expectChanged: true,
		},

		{
			name:       "pod_terminal",
			isTerminal: true,
			expected: []metav1ac.ConditionApplyConfiguration{
				*conditionApplyConf(clock.Now(), lifecyclev1alpha1.EvictionConditionFailed,
					metav1.ConditionFalse, lifecyclev1alpha1.EvictionConditionReasonSucceeded, ""),
				*conditionApplyConf(clock.Now(), lifecyclev1alpha1.EvictionConditionTargetEvicted,
					metav1.ConditionTrue, lifecyclev1alpha1.EvictionConditionReasonPodTerminal, "Pod has reached terminal state."),
			},
			expectChanged: true,
		},
		{
			name:                        "pod_terminal(waiting)",
			isTerminal:                  true,
			isWaitingForResponderUpdate: true,
			expected: []metav1ac.ConditionApplyConfiguration{
				*conditionApplyConf(clock.Now(), lifecyclev1alpha1.EvictionConditionFailed,
					metav1.ConditionFalse, lifecyclev1alpha1.EvictionConditionReasonAwaitingEviction, ""),
				*conditionApplyConf(clock.Now(), lifecyclev1alpha1.EvictionConditionTargetEvicted,
					metav1.ConditionFalse, lifecyclev1alpha1.EvictionConditionReasonAwaitingEviction, "Target is evicted, but waiting for the last active responder update."),
			},
			expectChanged: true,
		},
		{
			name:       "is_canceled",
			isCanceled: true,
			expected: []metav1ac.ConditionApplyConfiguration{
				*conditionApplyConf(clock.Now(), lifecyclev1alpha1.EvictionConditionFailed,
					metav1.ConditionTrue, lifecyclev1alpha1.EvictionConditionReasonCanceledDueToNoRequesters, "No active requesters with eviction intent."),
				*conditionApplyConf(clock.Now(), lifecyclev1alpha1.EvictionConditionTargetEvicted,
					metav1.ConditionFalse, lifecyclev1alpha1.EvictionConditionReasonEvictionFailed, ""),
			},
			expectChanged: true,
		},
		{
			name:              "no_progress",
			isProgressionDone: true,
			expected: []metav1ac.ConditionApplyConfiguration{
				*conditionApplyConf(clock.Now(), lifecyclev1alpha1.EvictionConditionFailed,
					metav1.ConditionTrue, lifecyclev1alpha1.EvictionConditionReasonNoFurtherResponder, "All responders have completed without evicting the target."),
				*conditionApplyConf(clock.Now(), lifecyclev1alpha1.EvictionConditionTargetEvicted,
					metav1.ConditionFalse, lifecyclev1alpha1.EvictionConditionReasonEvictionFailed, ""),
			},
			expectChanged: true,
		},
		{
			name: "pending",
			expected: []metav1ac.ConditionApplyConfiguration{
				*conditionApplyConf(clock.Now(), lifecyclev1alpha1.EvictionConditionFailed,
					metav1.ConditionFalse, lifecyclev1alpha1.EvictionConditionReasonAwaitingEviction, ""),
				*conditionApplyConf(clock.Now(), lifecyclev1alpha1.EvictionConditionTargetEvicted,
					metav1.ConditionFalse, lifecyclev1alpha1.EvictionConditionReasonAwaitingEviction, ""),
			},
			expectChanged: true,
		},
		{
			name:              "no_progress(condition_already_set)",
			isProgressionDone: true,
			conditions: []metav1.Condition{
				{
					Type:    string(lifecyclev1alpha1.EvictionConditionTargetEvicted),
					Status:  metav1.ConditionFalse,
					Reason:  string(lifecyclev1alpha1.EvictionConditionReasonEvictionFailed),
					Message: "",
				},
				{
					Type:    string(lifecyclev1alpha1.EvictionConditionFailed),
					Status:  metav1.ConditionTrue,
					Reason:  string(lifecyclev1alpha1.EvictionConditionReasonNoFurtherResponder),
					Message: "All responders have completed without evicting the target.",
				},
			},
			expected: []metav1ac.ConditionApplyConfiguration{
				*conditionApplyConf(clock.Now(), lifecyclev1alpha1.EvictionConditionFailed,
					metav1.ConditionTrue, lifecyclev1alpha1.EvictionConditionReasonNoFurtherResponder, "All responders have completed without evicting the target."),
				*conditionApplyConf(clock.Now(), lifecyclev1alpha1.EvictionConditionTargetEvicted,
					metav1.ConditionFalse, lifecyclev1alpha1.EvictionConditionReasonEvictionFailed, ""),
			},
		},

		{
			name:              "no_progress(updates_existing_condition)",
			isProgressionDone: true,
			conditions: []metav1.Condition{
				{
					Type:               string(lifecyclev1alpha1.EvictionConditionFailed),
					Status:             metav1.ConditionFalse,
					Reason:             string(lifecyclev1alpha1.EvictionConditionReasonAwaitingEviction),
					Message:            "",
					LastTransitionTime: metav1.Time{Time: oldClock.Now()},
				},
			},
			expected: []metav1ac.ConditionApplyConfiguration{
				*conditionApplyConf(clock.Now(), lifecyclev1alpha1.EvictionConditionFailed,
					metav1.ConditionTrue, lifecyclev1alpha1.EvictionConditionReasonNoFurtherResponder, "All responders have completed without evicting the target."),
				*conditionApplyConf(clock.Now(), lifecyclev1alpha1.EvictionConditionTargetEvicted,
					metav1.ConditionFalse, lifecyclev1alpha1.EvictionConditionReasonEvictionFailed, ""),
			},
			expectChanged: true,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			eviction := &lifecyclev1alpha1.Eviction{
				Status: lifecyclev1alpha1.EvictionStatus{
					Conditions: tc.conditions,
				},
			}
			failed, evicted, changed := computeEvictionConditions(clock.Now(), eviction,
				tc.isWaitingForResponderUpdate, tc.isGone, tc.isTerminal, tc.isCanceled, tc.isProgressionDone)
			var got []metav1ac.ConditionApplyConfiguration
			if failed != nil {
				got = append(got, *failed)
			}
			if evicted != nil {
				got = append(got, *evicted)
			}
			if diff := cmp.Diff(tc.expected, got); diff != "" {
				t.Errorf("unexpected conditions update (-want +got):\n%s", diff)
			}
			if tc.expectChanged != changed {
				t.Errorf("got changed %v, want %v", changed, tc.expectChanged)
			}
		})
	}
}

func TestUpdateRequestersForEvictionStatusApply(t *testing.T) {
	testCases := []struct {
		name                       string
		existingRequesters         []lifecyclev1alpha1.Requester
		requests                   []*lifecyclev1alpha1.EvictionRequest
		limit                      int
		expectedApplyConfiguration *lifecycleapply.EvictionStatusApplyConfiguration
		expectChanged              bool
	}{
		{
			name:                       "no_requesters",
			expectedApplyConfiguration: lifecycleapply.EvictionStatus(),
		},
		{
			name: "keep_existing_requesters_and_withdraw_if_the_old_ones_are_missing",
			existingRequesters: []lifecyclev1alpha1.Requester{
				{Name: "foo.example.com/2", Intent: lifecyclev1alpha1.RequesterIntentEviction},
				{Name: "foo.example.com/1", Intent: lifecyclev1alpha1.RequesterIntentWithdrawn},
			},
			limit: 100,
			expectedApplyConfiguration: lifecycleapply.EvictionStatus().WithRequesters(
				lifecycleapply.Requester().WithName("foo.example.com/1").WithIntent(lifecyclev1alpha1.RequesterIntentWithdrawn),
				lifecycleapply.Requester().WithName("foo.example.com/2").WithIntent(lifecyclev1alpha1.RequesterIntentWithdrawn),
			),
			expectChanged: true,
		},
		{
			name: "keep_existing_requesters_and_withdraw_if_the_old_is_deleted",
			existingRequesters: []lifecyclev1alpha1.Requester{
				{Name: "foo.example.com/2", Intent: lifecyclev1alpha1.RequesterIntentEviction},
				{Name: "foo.example.com/1", Intent: lifecyclev1alpha1.RequesterIntentWithdrawn},
			},
			requests: []*lifecyclev1alpha1.EvictionRequest{
				mkValidEvictionRequest("requester-2", "pod-2", setERRequester("foo.example.com/2"),
					setERDeletionTimestamp(new(metav1.Now()))),
			},
			limit: 100,
			expectedApplyConfiguration: lifecycleapply.EvictionStatus().WithRequesters(
				lifecycleapply.Requester().WithName("foo.example.com/2").WithIntent(lifecyclev1alpha1.RequesterIntentWithdrawn),
				lifecycleapply.Requester().WithName("foo.example.com/1").WithIntent(lifecyclev1alpha1.RequesterIntentWithdrawn),
			),
			expectChanged: true,
		},
		{
			name: "add_and_delete_requesters_and_change_intents",
			existingRequesters: []lifecyclev1alpha1.Requester{
				{Name: "foo.example.com/2", Intent: lifecyclev1alpha1.RequesterIntentEviction},
				{Name: "foo.example.com/3", Intent: lifecyclev1alpha1.RequesterIntentEviction},
				{Name: "foo.example.com/5", Intent: lifecyclev1alpha1.RequesterIntentEviction},
				{Name: "foo.example.com/1", Intent: lifecyclev1alpha1.RequesterIntentWithdrawn},
				{Name: "foo.example.com/4", Intent: lifecyclev1alpha1.RequesterIntentWithdrawn},
				{Name: "foo.example.com/6", Intent: lifecyclev1alpha1.RequesterIntentWithdrawn},
			},
			requests: []*lifecyclev1alpha1.EvictionRequest{
				mkValidEvictionRequest("requester-1", "pod-1", setERRequester("foo.example.com/1")),
				mkValidEvictionRequest("requester-3", "pod-3", setERRequester("foo.example.com/3")),
				mkValidEvictionRequest("requester-5", "pod-5", setERRequester("foo.example.com/5"),
					setERDeletionTimestamp(new(metav1.Now()))),
				mkValidEvictionRequest("requester-7", "pod-7", setERRequester("foo.example.com/7")),
				mkValidEvictionRequest("requester-6", "pod-6", setERRequester("foo.example.com/6"),
					setERIntent(lifecyclev1alpha1.EvictionRequestIntentWithdrawn)),
				mkValidEvictionRequest("requester-8", "pod-8", setERRequester("foo.example.com/8"),
					setERDeletionTimestamp(new(metav1.Now()))),
			},
			limit: 100,
			expectedApplyConfiguration: lifecycleapply.EvictionStatus().WithRequesters(
				lifecycleapply.Requester().WithName("foo.example.com/1").WithIntent(lifecyclev1alpha1.RequesterIntentEviction), // evictions always first
				lifecycleapply.Requester().WithName("foo.example.com/3").WithIntent(lifecyclev1alpha1.RequesterIntentEviction),
				lifecycleapply.Requester().WithName("foo.example.com/7").WithIntent(lifecyclev1alpha1.RequesterIntentEviction),
				lifecycleapply.Requester().WithName("foo.example.com/6").WithIntent(lifecyclev1alpha1.RequesterIntentWithdrawn), // non deleted
				lifecycleapply.Requester().WithName("foo.example.com/5").WithIntent(lifecyclev1alpha1.RequesterIntentWithdrawn), // deletionTimestamp
				lifecycleapply.Requester().WithName("foo.example.com/8").WithIntent(lifecyclev1alpha1.RequesterIntentWithdrawn),
				lifecycleapply.Requester().WithName("foo.example.com/2").WithIntent(lifecyclev1alpha1.RequesterIntentWithdrawn), // moved to the end, since it has no EvictionRequest assigned
				lifecycleapply.Requester().WithName("foo.example.com/4").WithIntent(lifecyclev1alpha1.RequesterIntentWithdrawn),
			),
			expectChanged: true,
		},
		{
			name: "add_and_delete_requesters_and_change_intents_with_limit",
			existingRequesters: []lifecyclev1alpha1.Requester{
				{Name: "foo.example.com/2", Intent: lifecyclev1alpha1.RequesterIntentEviction},
				{Name: "foo.example.com/3", Intent: lifecyclev1alpha1.RequesterIntentEviction},
				{Name: "foo.example.com/5", Intent: lifecyclev1alpha1.RequesterIntentEviction},
				{Name: "foo.example.com/1", Intent: lifecyclev1alpha1.RequesterIntentWithdrawn},
				{Name: "foo.example.com/4", Intent: lifecyclev1alpha1.RequesterIntentWithdrawn},
				{Name: "foo.example.com/6", Intent: lifecyclev1alpha1.RequesterIntentWithdrawn},
			},
			requests: []*lifecyclev1alpha1.EvictionRequest{
				mkValidEvictionRequest("requester-1", "pod-1", setERRequester("foo.example.com/1")),
				mkValidEvictionRequest("requester-3", "pod-3", setERRequester("foo.example.com/3")),
				mkValidEvictionRequest("requester-5", "pod-5", setERRequester("foo.example.com/5"),
					setERDeletionTimestamp(new(metav1.Now()))),
				mkValidEvictionRequest("requester-7", "pod-7", setERRequester("foo.example.com/7")),
				mkValidEvictionRequest("requester-6", "pod-6", setERRequester("foo.example.com/6"),
					setERIntent(lifecyclev1alpha1.EvictionRequestIntentWithdrawn)),
				mkValidEvictionRequest("requester-8", "pod-8", setERRequester("foo.example.com/8"),
					setERDeletionTimestamp(new(metav1.Now()))),
			},
			limit: 5,
			expectedApplyConfiguration: lifecycleapply.EvictionStatus().WithRequesters(
				lifecycleapply.Requester().WithName("foo.example.com/1").WithIntent(lifecyclev1alpha1.RequesterIntentEviction), // evictions always first
				lifecycleapply.Requester().WithName("foo.example.com/3").WithIntent(lifecyclev1alpha1.RequesterIntentEviction),
				lifecycleapply.Requester().WithName("foo.example.com/7").WithIntent(lifecyclev1alpha1.RequesterIntentEviction),
				lifecycleapply.Requester().WithName("foo.example.com/6").WithIntent(lifecyclev1alpha1.RequesterIntentWithdrawn), // non deleted
				lifecycleapply.Requester().WithName("foo.example.com/5").WithIntent(lifecyclev1alpha1.RequesterIntentWithdrawn), // deletionTimestamp
			),
			expectChanged: true,
		},
		{
			name: "process_duplicates_with_limit",
			existingRequesters: []lifecyclev1alpha1.Requester{
				{Name: "foo.example.com/1", Intent: lifecyclev1alpha1.RequesterIntentEviction},
				{Name: "foo.example.com/2", Intent: lifecyclev1alpha1.RequesterIntentEviction},
				{Name: "foo.example.com/3", Intent: lifecyclev1alpha1.RequesterIntentEviction},
			},
			requests: []*lifecyclev1alpha1.EvictionRequest{
				mkValidEvictionRequest("requester-1", "pod-1", setERRequester("foo.example.com/1")),
			},
			limit: 2,
			expectedApplyConfiguration: lifecycleapply.EvictionStatus().WithRequesters(
				lifecycleapply.Requester().WithName("foo.example.com/1").WithIntent(lifecyclev1alpha1.RequesterIntentEviction),
				lifecycleapply.Requester().WithName("foo.example.com/2").WithIntent(lifecyclev1alpha1.RequesterIntentWithdrawn),
			),
			expectChanged: true,
		},
		{
			name: "no_changes_in_requesters",
			existingRequesters: []lifecyclev1alpha1.Requester{
				{Name: "foo.example.com/2", Intent: lifecyclev1alpha1.RequesterIntentEviction},
				{Name: "foo.example.com/1", Intent: lifecyclev1alpha1.RequesterIntentWithdrawn},
			},
			requests: []*lifecyclev1alpha1.EvictionRequest{
				mkValidEvictionRequest("requester-2", "pod-2", setERRequester("foo.example.com/2")),
			},
			limit: 100,
			expectedApplyConfiguration: lifecycleapply.EvictionStatus().WithRequesters(
				lifecycleapply.Requester().WithName("foo.example.com/2").WithIntent(lifecyclev1alpha1.RequesterIntentEviction),
				lifecycleapply.Requester().WithName("foo.example.com/1").WithIntent(lifecyclev1alpha1.RequesterIntentWithdrawn),
			),
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			eviction := mkValidEviction("foo", "foo", "foo-1")
			eviction.Status.Requesters = tc.existingRequesters
			result := lifecycleapply.EvictionStatus()
			changed := updateRequestersForEvictionStatusApply(eviction, tc.requests, tc.limit, result)
			if diff := cmp.Diff(tc.expectedApplyConfiguration, result); len(diff) > 0 {
				t.Fatalf("unexpected ApplyConfiguration (-want +got):\n%s", diff)
			}
			if tc.expectChanged != changed {
				t.Errorf("got changed %v, want %v", changed, tc.expectChanged)
			}
		})
	}
}

func conditionApplyConf(
	now time.Time,
	conditionType lifecyclev1alpha1.EvictionConditionType,
	status metav1.ConditionStatus,
	reason lifecyclev1alpha1.EvictionConditionReason,
	message string,
) *metav1ac.ConditionApplyConfiguration {
	return metav1ac.Condition().
		WithType(string(conditionType)).
		WithStatus(status).
		WithReason(string(reason)).
		WithMessage(message).
		WithLastTransitionTime(metav1.Time{Time: now})
}

// TestEvictionCreationPreservesExistingOwners keeps the eviction informer stale while two
// requests sync, then advances it to verify that metadata reconciliation attaches both owners.
func TestEvictionCreationPreservesExistingOwners(t *testing.T) {
	ctx := t.Context()
	client := fake.NewClientset()
	factory := informers.NewSharedInformerFactory(client, 0)
	evictions := factory.Lifecycle().V1alpha1().Evictions()
	requests := factory.Lifecycle().V1alpha1().EvictionRequests()
	pods := factory.Core().V1().Pods()
	c, err := NewController(ctx, "evictionrequest-controller", evictions, requests, pods, client)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		c.evictionQueue.ShutDown()
		c.evictionRequestQueue.ShutDown()
		c.evictionMetaRefreshQueue.ShutDown()
	})
	pod := mkValidPod("target", "pod-uid")
	pod.Namespace = "ns"
	if err := pods.Informer().GetStore().Add(pod); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"a", "b"} {
		request := mkValidEvictionRequest(pod.Name, string(pod.UID), setERRequester(name+".example.com/requester"))
		request.Name = name
		request.Namespace = pod.Namespace
		request.UID = types.UID(name)
		request.Generation = 1
		if err := requests.Informer().GetStore().Add(request); err != nil {
			t.Fatal(err)
		}
	}
	if err := c.syncEvictionRequest(ctx, "ns/a"); err != nil {
		t.Fatal(err)
	}
	before, err := client.LifecycleV1alpha1().Evictions("ns").Get(ctx, "pod-1-target", metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if len(before.OwnerReferences) != 1 || before.OwnerReferences[0].Name != "a" {
		t.Fatalf("invalid initial owners: %v", before.OwnerReferences)
	}
	if err := c.syncEvictionRequest(ctx, "ns/b"); err != nil {
		t.Fatal(err)
	}
	after, err := client.LifecycleV1alpha1().Evictions("ns").Get(ctx, before.Name, metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if diff := cmp.Diff(before, after); diff != "" {
		t.Errorf("creation collision changed the existing eviction (-before,+after):\n%s", diff)
	}
	if err := evictions.Informer().GetStore().Add(after); err != nil {
		t.Fatal(err)
	}
	if err := c.syncEvictionMetaRefresh(ctx, "ns/"+after.Name); err != nil {
		t.Fatal(err)
	}
	reconciled, err := client.LifecycleV1alpha1().Evictions("ns").Get(ctx, after.Name, metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	var ownerUIDs []types.UID
	for _, owner := range reconciled.OwnerReferences {
		ownerUIDs = append(ownerUIDs, owner.UID)
	}
	slices.Sort(ownerUIDs)
	if diff := cmp.Diff([]types.UID{"a", "b"}, ownerUIDs); diff != "" {
		t.Errorf("unexpected reconciled owner UIDs (-want +got):\n%s", diff)
	}
	if reconciled.Labels["a.example.com/requester"] != "requester" || reconciled.Labels["b.example.com/requester"] != "requester" {
		t.Fatalf("metadata reconciliation did not attach both requesters: %#v", reconciled)
	}
}
