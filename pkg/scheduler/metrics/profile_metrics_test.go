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

package metrics

import (
	"strings"
	"testing"

	"k8s.io/component-base/metrics"
	"k8s.io/component-base/metrics/testutil"
)

func TestRecordGeneratedPlacements(t *testing.T) {
	Register()
	registry := metrics.NewKubeRegistry()
	registry.MustRegister(GeneratedPlacementsTotal)
	GeneratedPlacementsTotal.Reset()

	RecordGeneratedPlacements("test-profile", PodGroup, 3)
	RecordGeneratedPlacements("test-profile", PodGroup, 2)
	RecordGeneratedPlacements("test-profile-2", PodGroup, 4)
	RecordGeneratedPlacements("test-profile", CompositePodGroup, 1)

	want := `
		# HELP scheduler_generated_placements_total [ALPHA] Number of candidate placements generated when scheduling pod groups, by scheduler profile and entity type. For pod groups nested in a composite pod group, placements are generated and counted once per evaluated parent placement.
		# TYPE scheduler_generated_placements_total counter
		scheduler_generated_placements_total{entity="compositepodgroup",profile="test-profile"} 1
		scheduler_generated_placements_total{entity="podgroup",profile="test-profile"} 5
		scheduler_generated_placements_total{entity="podgroup",profile="test-profile-2"} 4
	`
	if err := testutil.GatherAndCompare(registry, strings.NewReader(want), "scheduler_generated_placements_total"); err != nil {
		t.Errorf("unexpected generated_placements_total metric output:\n%v", err)
	}
}

func TestObservePlacementEvaluation(t *testing.T) {
	Register()
	registry := metrics.NewKubeRegistry()
	registry.MustRegister(PlacementEvaluations)
	registry.MustRegister(PlacementEvaluationDuration)
	PlacementEvaluations.Reset()
	PlacementEvaluationDuration.Reset()

	ObservePlacementEvaluation(FeasibleResult, "test-profile", PodGroup, 0.5)
	ObservePlacementEvaluation(FeasibleResult, "test-profile", PodGroup, 0.5)
	ObservePlacementEvaluation(InfeasibleResult, "test-profile", PodGroup, 0.1)
	ObservePlacementEvaluation(FeasibleResult, "test-profile-2", PodGroup, 0.2)
	ObservePlacementEvaluation(InfeasibleResult, "test-profile-2", PodGroup, 0.3)
	ObservePlacementEvaluation(FeasibleResult, "test-profile", CompositePodGroup, 0.4)
	ObservePlacementEvaluation(InfeasibleResult, "test-profile", CompositePodGroup, 0.6)

	wantCounter := `
		# HELP scheduler_placement_evaluations_total [ALPHA] Number of candidate placements evaluated when scheduling pod groups, by result, scheduler profile, and entity type. 'feasible' means the pod group fit into the placement, while 'infeasible' means it did not. For composite pod groups, nested evaluations of child groups are also counted separately under their own entity type.
		# TYPE scheduler_placement_evaluations_total counter
		scheduler_placement_evaluations_total{entity="compositepodgroup",profile="test-profile",result="feasible"} 1
		scheduler_placement_evaluations_total{entity="compositepodgroup",profile="test-profile",result="infeasible"} 1
		scheduler_placement_evaluations_total{entity="podgroup",profile="test-profile",result="feasible"} 2
		scheduler_placement_evaluations_total{entity="podgroup",profile="test-profile",result="infeasible"} 1
		scheduler_placement_evaluations_total{entity="podgroup",profile="test-profile-2",result="feasible"} 1
		scheduler_placement_evaluations_total{entity="podgroup",profile="test-profile-2",result="infeasible"} 1
	`
	if err := testutil.GatherAndCompare(registry, strings.NewReader(wantCounter), "scheduler_placement_evaluations_total"); err != nil {
		t.Errorf("unexpected placement_evaluations_total metric output:\n%v", err)
	}

	// The duration histogram is recorded alongside the counter, so its sample
	// count per profile/result/type must match the number of evaluations recorded above.
	for _, tc := range []struct {
		profile    string
		result     string
		entityType string
		wantCount  uint64
	}{
		{"test-profile", FeasibleResult, PodGroup, 2},
		{"test-profile", InfeasibleResult, PodGroup, 1},
		{"test-profile-2", FeasibleResult, PodGroup, 1},
		{"test-profile-2", InfeasibleResult, PodGroup, 1},
		{"test-profile", FeasibleResult, CompositePodGroup, 1},
		{"test-profile", InfeasibleResult, CompositePodGroup, 1},
	} {
		gotCount, err := testutil.GetHistogramMetricCount(PlacementEvaluationDuration.WithLabelValues(tc.result, tc.profile, tc.entityType))
		if err != nil {
			t.Errorf("Failed to get sample count for placement_evaluation_duration_seconds{profile=%q,result=%q,type=%q}: %v", tc.profile, tc.result, tc.entityType, err)
			continue
		}
		if gotCount != tc.wantCount {
			t.Errorf("placement_evaluation_duration_seconds{profile=%q,result=%q,type=%q}: got %d samples, want %d", tc.profile, tc.result, tc.entityType, gotCount, tc.wantCount)
		}
	}
}

func TestObservePodScheduleAttemptAndLatency(t *testing.T) {
	Register()
	scheduleAttempts.Reset()
	schedulingLatency.Reset()

	// Observations are chosen to be exactly representable as float64 so that the
	// histogram sums can be compared without a tolerance.
	PodScheduled("test-profile", 0.5)
	PodScheduled("test-profile", 0.25)
	PodUnschedulable("test-profile", 2)
	PodScheduleError("test-profile", 4)
	PodScheduled("test-profile-2", 8)

	for _, tc := range []struct {
		profile   string
		result    string
		wantCount uint64
		wantSum   float64
	}{
		{"test-profile", ScheduledResult, 2, 0.75},
		{"test-profile", UnschedulableResult, 1, 2},
		{"test-profile", ErrorResult, 1, 4},
		{"test-profile-2", ScheduledResult, 1, 8},
		// Combinations that were never recorded must stay empty.
		{"test-profile-2", UnschedulableResult, 0, 0},
		{"test-profile-2", ErrorResult, 0, 0},
		{"unknown-profile", ScheduledResult, 0, 0},
	} {
		t.Run(tc.profile+"_"+tc.result, func(t *testing.T) {
			gotCount, err := testutil.GetHistogramMetricCount(schedulingLatency.WithLabelValues(tc.result, tc.profile))
			if err != nil {
				t.Fatalf("Failed to get sample count for scheduling_attempt_duration_seconds{profile=%q,result=%q}: %v", tc.profile, tc.result, err)
			}
			if gotCount != tc.wantCount {
				t.Errorf("scheduling_attempt_duration_seconds{profile=%q,result=%q}: got %d samples, want %d", tc.profile, tc.result, gotCount, tc.wantCount)
			}
			gotSum, err := testutil.GetHistogramMetricValue(schedulingLatency.WithLabelValues(tc.result, tc.profile))
			if err != nil {
				t.Fatalf("Failed to get sample sum for scheduling_attempt_duration_seconds{profile=%q,result=%q}: %v", tc.profile, tc.result, err)
			}
			if gotSum != tc.wantSum {
				t.Errorf("scheduling_attempt_duration_seconds{profile=%q,result=%q}: got sum %v, want %v", tc.profile, tc.result, gotSum, tc.wantSum)
			}

			// Every observed latency must be accompanied by exactly one increment
			// of schedule_attempts_total with the same labels.
			gotAttempts, err := testutil.GetCounterMetricValue(scheduleAttempts.WithLabelValues(tc.result, tc.profile))
			if err != nil {
				t.Fatalf("Failed to get value for schedule_attempts_total{profile=%q,result=%q}: %v", tc.profile, tc.result, err)
			}
			if gotAttempts != float64(tc.wantCount) {
				t.Errorf("schedule_attempts_total{profile=%q,result=%q}: got %v, want %d", tc.profile, tc.result, gotAttempts, tc.wantCount)
			}
		})
	}
}

func TestObservePodGroupScheduleAttemptAndLatency(t *testing.T) {
	Register()
	registry := metrics.NewKubeRegistry()
	registry.MustRegister(PodGroupScheduleAttempts, PodGroupSchedulingLatency)
	PodGroupScheduleAttempts.Reset()
	PodGroupSchedulingLatency.Reset()

	PodGroupScheduled("test-profile", PodGroup, 0.5)
	PodGroupScheduled("test-profile", CompositePodGroup, 0.6)
	PodGroupUnschedulable("test-profile", PodGroup, 0.2)
	PodGroupUnschedulable("test-profile", CompositePodGroup, 0.25)
	PodGroupWaitingOnPreemption("test-profile", PodGroup, 0.3)
	PodGroupWaitingOnPreemption("test-profile", CompositePodGroup, 0.35)
	PodGroupScheduleError("test-profile", PodGroup, 0.1)
	PodGroupScheduleError("test-profile", CompositePodGroup, 0.15)

	want := `
		# HELP scheduler_podgroup_schedule_attempts_total [ALPHA] Number of attempts to schedule pod group, by the result, scheduler profile and entity type ('podgroup' or 'compositepodgroup'). 'unschedulable' means a pod group could not be scheduled, while 'error' means an internal scheduler problem.
		# TYPE scheduler_podgroup_schedule_attempts_total counter
		scheduler_podgroup_schedule_attempts_total{entity="compositepodgroup",profile="test-profile",result="error"} 1
		scheduler_podgroup_schedule_attempts_total{entity="podgroup",profile="test-profile",result="error"} 1
		scheduler_podgroup_schedule_attempts_total{entity="compositepodgroup",profile="test-profile",result="scheduled"} 1
		scheduler_podgroup_schedule_attempts_total{entity="podgroup",profile="test-profile",result="scheduled"} 1
		scheduler_podgroup_schedule_attempts_total{entity="compositepodgroup",profile="test-profile",result="unschedulable"} 1
		scheduler_podgroup_schedule_attempts_total{entity="podgroup",profile="test-profile",result="unschedulable"} 1
		scheduler_podgroup_schedule_attempts_total{entity="compositepodgroup",profile="test-profile",result="waiting_on_preemption"} 1
		scheduler_podgroup_schedule_attempts_total{entity="podgroup",profile="test-profile",result="waiting_on_preemption"} 1
	`
	if err := testutil.GatherAndCompare(registry, strings.NewReader(want), "scheduler_podgroup_schedule_attempts_total"); err != nil {
		t.Errorf("unexpected podgroup_schedule_attempts_total metric output:\n%v", err)
	}

	for _, tc := range []struct {
		profile    string
		result     string
		entityType string
		wantCount  uint64
	}{
		{"test-profile", ScheduledResult, PodGroup, 1},
		{"test-profile", ScheduledResult, CompositePodGroup, 1},
		{"test-profile", UnschedulableResult, PodGroup, 1},
		{"test-profile", UnschedulableResult, CompositePodGroup, 1},
		{"test-profile", WaitingOnPreemptionResult, PodGroup, 1},
		{"test-profile", WaitingOnPreemptionResult, CompositePodGroup, 1},
		{"test-profile", ErrorResult, PodGroup, 1},
		{"test-profile", ErrorResult, CompositePodGroup, 1},
	} {
		gotCount, err := testutil.GetHistogramMetricCount(PodGroupSchedulingLatency.WithLabelValues(tc.result, tc.profile, tc.entityType))
		if err != nil {
			t.Errorf("Failed to get sample count for podgroup_scheduling_attempt_duration_seconds{profile=%q,result=%q,entity=%q}: %v", tc.profile, tc.result, tc.entityType, err)
			continue
		}
		if gotCount != tc.wantCount {
			t.Errorf("podgroup_scheduling_attempt_duration_seconds{profile=%q,result=%q,entity=%q}: got %d samples, want %d", tc.profile, tc.result, tc.entityType, gotCount, tc.wantCount)
		}
	}
}

func TestPodGroupAlgorithmLatency(t *testing.T) {
	Register()
	registry := metrics.NewKubeRegistry()
	registry.MustRegister(PodGroupSchedulingAlgorithmLatency)
	PodGroupSchedulingAlgorithmLatency.Reset()

	PodGroupAlgorithmLatency("test-profile", PodGroup, 0.1)
	PodGroupAlgorithmLatency("test-profile", CompositePodGroup, 0.2)
	PodGroupAlgorithmLatency("test-profile-2", CompositePodGroup, 0.3)

	for _, tc := range []struct {
		profile    string
		entityType string
		wantCount  uint64
	}{
		{"test-profile", PodGroup, 1},
		{"test-profile", CompositePodGroup, 1},
		{"test-profile-2", CompositePodGroup, 1},
	} {
		labels := map[string]string{"profile": tc.profile, "entity": tc.entityType}
		vec, err := testutil.GetHistogramVecFromGatherer(registry, "scheduler_podgroup_scheduling_algorithm_duration_seconds", labels)
		if err != nil {
			t.Errorf("Failed to get sample count for podgroup_scheduling_algorithm_duration_seconds{profile=%q,entity=%q}: %v", tc.profile, tc.entityType, err)
			continue
		}
		if gotCount := vec.GetAggregatedSampleCount(); gotCount != tc.wantCount {
			t.Errorf("podgroup_scheduling_algorithm_duration_seconds{profile=%q,entity=%q}: got %d samples, want %d", tc.profile, tc.entityType, gotCount, tc.wantCount)
		}
	}
}
