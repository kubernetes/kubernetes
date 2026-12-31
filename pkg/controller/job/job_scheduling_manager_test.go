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

package job

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"

	batch "k8s.io/api/batch/v1"
	v1 "k8s.io/api/core/v1"
	schedulingv1 "k8s.io/api/scheduling/v1"
	schedulingv1beta1 "k8s.io/api/scheduling/v1beta1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/validation"
	"k8s.io/apiserver/pkg/util/feature"
	"k8s.io/client-go/informers"
	"k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	metricstestutil "k8s.io/component-base/metrics/testutil"
	workloadbuilder "k8s.io/component-helpers/scheduling/schedulingv1/workloadbuilder"
	"k8s.io/klog/v2/ktesting"
	apischeduling "k8s.io/kubernetes/pkg/apis/scheduling"
	"k8s.io/kubernetes/pkg/controller"
	"k8s.io/kubernetes/pkg/controller/job/metrics"
	"k8s.io/kubernetes/pkg/features"
)

// newGangSchedulingJob creates a Job that opts into gang scheduling via
// spec.scheduling with minCount equal to parallelism.
func newGangSchedulingJob(name string, parallelism int32) *batch.Job {
	indexed := batch.IndexedCompletion
	return &batch.Job{
		ObjectMeta: metav1.ObjectMeta{
			Name:      name,
			Namespace: metav1.NamespaceDefault,
			UID:       types.UID(name + "-uid"),
		},
		Spec: batch.JobSpec{
			Parallelism:    new(parallelism),
			Completions:    new(parallelism),
			CompletionMode: &indexed,
			Scheduling: &batch.JobSchedulingConfiguration{
				SchedulingPolicy: &schedulingv1.WorkloadPodGroupSchedulingPolicy{
					Gang: &schedulingv1.WorkloadPodGroupGangSchedulingPolicy{MinCount: new(parallelism)},
				},
			},
			Selector: &metav1.LabelSelector{
				MatchLabels: map[string]string{"job-name": name},
			},
			Template: v1.PodTemplateSpec{
				ObjectMeta: metav1.ObjectMeta{
					Labels: map[string]string{"job-name": name},
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{{Image: "test"}},
				},
			},
		},
	}
}

func newWorkloadJobControllerRef(jobName string) *schedulingv1beta1.TypedLocalObjectReference {
	return &schedulingv1beta1.TypedLocalObjectReference{
		APIGroup: batch.SchemeGroupVersion.Group,
		Kind:     "Job",
		Name:     jobName,
	}
}

// newControllerWithSchedulingInformers creates a Job controller with Workload and PodGroup
// informers wired up, suitable for testing scheduling manager functionality.
func newControllerWithSchedulingInformers(ctx context.Context, t *testing.T, kubeClient *fake.Clientset) (*Controller, informers.SharedInformerFactory) {
	t.Helper()
	featuregatetesting.SetFeatureGatesDuringTest(t, feature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
		features.GenericWorkload: true,
		features.WorkloadWithJob: true,
	})
	sharedInformers := informers.NewSharedInformerFactory(kubeClient, controller.NoResyncPeriodFunc())
	jm, err := newControllerWithClock(ctx,
		kubeClient,
		realClock,
		sharedInformers.Core().V1().Pods(),
		sharedInformers.Batch().V1().Jobs(),
		sharedInformers.Scheduling().V1beta1().Workloads(),
		sharedInformers.Scheduling().V1beta1().PodGroups(),
	)
	if err != nil {
		t.Fatalf("Error creating Job controller: %v", err)
	}
	jm.podControl = &controller.FakePodControl{}
	jm.podStoreSynced = alwaysReady
	jm.jobStoreSynced = alwaysReady
	jm.workloadStoreSynced = alwaysReady
	jm.podGroupStoreSynced = alwaysReady
	return jm, sharedInformers
}

func TestShouldManageWorkloadForJob(t *testing.T) {
	parentWorkloadOwner := []metav1.OwnerReference{{
		APIVersion: "jobset.x-k8s.io/v1alpha2",
		Kind:       "JobSet",
		Name:       "js",
		Controller: new(true),
	}}
	cronJobOwner := []metav1.OwnerReference{{
		APIVersion: "batch/v1",
		Kind:       "CronJob",
		Name:       "cj",
		Controller: new(true),
	}}

	tests := map[string]struct {
		workloadWithJob bool
		job             *batch.Job
		wantMode        managementMode
	}{
		"gate enabled, standalone Job -> managed (Universal Representation)": {
			workloadWithJob: true,
			job:             &batch.Job{Spec: batch.JobSpec{Parallelism: new(int32(4))}},
			wantMode:        manageBoth,
		},
		"gate enabled, basic single-pod Job -> still managed": {
			workloadWithJob: true,
			job:             &batch.Job{Spec: batch.JobSpec{Parallelism: new(int32(1))}},
			wantMode:        manageBoth,
		},
		"feature gate disabled -> not managed": {
			workloadWithJob: false,
			job:             &batch.Job{Spec: batch.JobSpec{Parallelism: new(int32(4))}},
			wantMode:        manageNone,
		},
		"BYO PodGroup via pod template schedulingGroup -> not managed": {
			workloadWithJob: true,
			job: &batch.Job{
				Spec: batch.JobSpec{
					Parallelism: new(int32(4)),
					Template: v1.PodTemplateSpec{
						Spec: v1.PodSpec{
							SchedulingGroup: &v1.PodSchedulingGroup{PodGroupName: new("existing-pg")},
						},
					},
				},
			},
			wantMode: manageNone,
		},
		"BYO schedulingGroup takes precedence over delegation annotation -> not managed": {
			workloadWithJob: true,
			job: &batch.Job{
				ObjectMeta: metav1.ObjectMeta{
					OwnerReferences: parentWorkloadOwner,
					Annotations:     map[string]string{apischeduling.GroupTemplateNameAnnotation: "workers"},
				},
				Spec: batch.JobSpec{
					Parallelism: new(int32(4)),
					Template: v1.PodTemplateSpec{
						Spec: v1.PodSpec{
							SchedulingGroup: &v1.PodSchedulingGroup{PodGroupName: new("existing-pg")},
						},
					},
				},
			},
			wantMode: manageNone,
		},
		"parent-owned Workload without delegation annotation -> not managed": {
			workloadWithJob: true,
			job: &batch.Job{
				ObjectMeta: metav1.ObjectMeta{OwnerReferences: parentWorkloadOwner},
				Spec:       batch.JobSpec{Parallelism: new(int32(4))},
			},
			wantMode: manageNone,
		},
		"parent-owned Workload with delegation annotation -> managed (delegated PodGroup)": {
			workloadWithJob: true,
			job: &batch.Job{
				ObjectMeta: metav1.ObjectMeta{
					OwnerReferences: parentWorkloadOwner,
					Annotations:     map[string]string{apischeduling.GroupTemplateNameAnnotation: "workers"},
				},
				Spec: batch.JobSpec{Parallelism: new(int32(4))},
			},
			wantMode: managePodGroupOnly,
		},
		"CronJob-owned Job without spec.scheduling -> not managed": {
			workloadWithJob: true,
			job: &batch.Job{
				ObjectMeta: metav1.ObjectMeta{OwnerReferences: cronJobOwner},
				Spec:       batch.JobSpec{Parallelism: new(int32(4))},
			},
			wantMode: manageNone,
		},
		"CronJob-owned Job with spec.scheduling -> managed": {
			workloadWithJob: true,
			job: &batch.Job{
				ObjectMeta: metav1.ObjectMeta{OwnerReferences: cronJobOwner},
				Spec: batch.JobSpec{
					Parallelism: new(int32(4)),
					Scheduling:  &batch.JobSchedulingConfiguration{},
				},
			},
			wantMode: manageBoth,
		},
		"parent-owned Job with spec.scheduling -> managed": {
			workloadWithJob: true,
			job: &batch.Job{
				ObjectMeta: metav1.ObjectMeta{OwnerReferences: parentWorkloadOwner},
				Spec: batch.JobSpec{
					Parallelism: new(int32(4)),
					Scheduling:  &batch.JobSchedulingConfiguration{},
				},
			},
			wantMode: manageBoth,
		},
		"BYO schedulingGroup takes precedence over spec.scheduling -> not managed": {
			workloadWithJob: true,
			job: &batch.Job{
				Spec: batch.JobSpec{
					Parallelism: new(int32(4)),
					Scheduling:  &batch.JobSchedulingConfiguration{},
					Template: v1.PodTemplateSpec{
						Spec: v1.PodSpec{
							SchedulingGroup: &v1.PodSchedulingGroup{PodGroupName: new("existing-pg")},
						},
					},
				},
			},
			wantMode: manageNone,
		},
		"standalone Job with only workload-name uses the external Workload": {
			workloadWithJob: true,
			job: &batch.Job{
				ObjectMeta: metav1.ObjectMeta{
					Annotations: map[string]string{apischeduling.WorkloadNameAnnotation: "training"},
				},
				Spec: batch.JobSpec{Parallelism: new(int32(4))},
			},
			wantMode: managePodGroupOnly,
		},
		"standalone Job with group-template-name uses the external Workload": {
			workloadWithJob: true,
			job: &batch.Job{
				ObjectMeta: metav1.ObjectMeta{
					Annotations: map[string]string{apischeduling.GroupTemplateNameAnnotation: "workers"},
				},
				Spec: batch.JobSpec{Parallelism: new(int32(4))},
			},
			wantMode: managePodGroupOnly,
		},
		"standalone Job with only parent-compositepodgroup stays root-managed": {
			workloadWithJob: true,
			job: &batch.Job{
				ObjectMeta: metav1.ObjectMeta{
					Annotations: map[string]string{apischeduling.ParentCompositePodGroupAnnotation: "parent-cpg"},
				},
				Spec: batch.JobSpec{Parallelism: new(int32(4))},
			},
			wantMode: manageBoth,
		},
		"Job with spec.scheduling and only parent-compositepodgroup stays root-managed": {
			workloadWithJob: true,
			job: &batch.Job{
				ObjectMeta: metav1.ObjectMeta{
					Annotations: map[string]string{apischeduling.ParentCompositePodGroupAnnotation: "parent-cpg"},
				},
				Spec: batch.JobSpec{
					Parallelism: new(int32(4)),
					Scheduling:  &batch.JobSchedulingConfiguration{},
				},
			},
			wantMode: manageBoth,
		},
		"parent-owned Job with only parent-compositepodgroup -> not managed": {
			workloadWithJob: true,
			job: &batch.Job{
				ObjectMeta: metav1.ObjectMeta{
					OwnerReferences: parentWorkloadOwner,
					Annotations:     map[string]string{apischeduling.ParentCompositePodGroupAnnotation: "parent-cpg"},
				},
				Spec: batch.JobSpec{Parallelism: new(int32(4))},
			},
			wantMode: manageNone,
		},
	}

	for name, tc := range tests {
		t.Run(name, func(t *testing.T) {
			featuregatetesting.SetFeatureGatesDuringTest(t, feature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
				features.GenericWorkload: tc.workloadWithJob,
				features.WorkloadWithJob: tc.workloadWithJob,
			})
			if got := getManagementMode(tc.job); got != tc.wantMode {
				t.Errorf("getManagementMode() = %v, want %v", got, tc.wantMode)
			}
			want := tc.wantMode != manageNone
			if got := shouldManageWorkloadForJob(tc.job); got != want {
				t.Errorf("shouldManageWorkloadForJob() = %v, want %v", got, want)
			}
		})
	}
}

func TestPodGroupTemplateName(t *testing.T) {
	tests := map[string]struct {
		jobName string
		want    string
	}{
		"short name is unchanged": {
			jobName: "test-job",
			want:    "test-job-pgt-0",
		},
		"dots are replaced with hyphens": {
			jobName: "backup.daily",
			want:    "backup-daily-pgt-0",
		},
		"multiple dots are replaced with hyphens": {
			jobName: "db-migrate-v1.4.0",
			want:    "db-migrate-v1-4-0-pgt-0",
		},
		"dot at truncation boundary is replaced with a hyphen": {
			jobName: strings.Repeat("a", 56) + ".daily",
			want:    strings.Repeat("a", 56) + "--pgt-0",
		},
		"name and suffix exactly fit the limit": {
			jobName: strings.Repeat("a", 57),
			want:    strings.Repeat("a", 57) + "-pgt-0",
		},
		"name and suffix exceed the limit by one": {
			jobName: strings.Repeat("a", 58),
			want:    strings.Repeat("a", 57) + "-pgt-0",
		},
		"maximum length job name": {
			jobName: strings.Repeat("a", 63),
			want:    strings.Repeat("a", 57) + "-pgt-0",
		},
		"truncation preserves the job name prefix": {
			jobName: strings.Repeat("a", 56) + "bcdefgh",
			want:    strings.Repeat("a", 56) + "b-pgt-0",
		},
	}
	for name, tc := range tests {
		t.Run(name, func(t *testing.T) {
			job := &batch.Job{ObjectMeta: metav1.ObjectMeta{Name: tc.jobName}}
			got := podGroupTemplateName(job)
			if got != tc.want {
				t.Errorf("podGroupTemplateName() = %q, want %q", got, tc.want)
			}
			if errs := validation.IsDNS1123Label(got); len(errs) > 0 {
				t.Errorf("template name %q is not a valid DNS label: %v", got, errs)
			}
		})
	}
}

func TestGenerateWorkload(t *testing.T) {
	newJob := func(name string, parallelism int32, scheduling *batch.JobSchedulingConfiguration) *batch.Job {
		return &batch.Job{
			ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: metav1.NamespaceDefault, UID: types.UID(name + "-uid")},
			Spec:       batch.JobSpec{Parallelism: new(parallelism), Scheduling: scheduling},
		}
	}

	testCases := map[string]struct {
		job                   *batch.Job
		wantErr               bool
		wantBasic             bool
		wantGangMinCount      int32
		wantTopologyKey       string
		wantAllDisrupt        bool
		wantClaimNames        []string
		wantPriorityClassName string
	}{
		"nil scheduling defaults to Basic": {
			job:       newJob("basic-default", 4, nil),
			wantBasic: true,
		},
		"scheduling set but policy nil defaults to Basic": {
			job:       newJob("basic-nil-policy", 4, &batch.JobSchedulingConfiguration{}),
			wantBasic: true,
		},
		"explicit basic policy": {
			job: newJob("basic-explicit", 4, &batch.JobSchedulingConfiguration{
				SchedulingPolicy: &schedulingv1.WorkloadPodGroupSchedulingPolicy{Basic: &schedulingv1.WorkloadPodGroupBasicSchedulingPolicy{}},
			}),
			wantBasic: true,
		},
		"gang with explicit minCount": {
			job: newJob("gang", 4, &batch.JobSchedulingConfiguration{
				SchedulingPolicy: &schedulingv1.WorkloadPodGroupSchedulingPolicy{Gang: &schedulingv1.WorkloadPodGroupGangSchedulingPolicy{MinCount: new(int32(3))}},
			}),
			wantGangMinCount: 3,
		},
		"gang without minCount defaults to parallelism": {
			job: newJob("gang-zero", 4, &batch.JobSchedulingConfiguration{
				SchedulingPolicy: &schedulingv1.WorkloadPodGroupSchedulingPolicy{Gang: &schedulingv1.WorkloadPodGroupGangSchedulingPolicy{}},
			}),
			wantGangMinCount: 4,
		},
		"gang without minCount and zero parallelism clamps to 1": {
			job: newJob("gang-zero-parallelism", 0, &batch.JobSchedulingConfiguration{
				SchedulingPolicy: &schedulingv1.WorkloadPodGroupSchedulingPolicy{Gang: &schedulingv1.WorkloadPodGroupGangSchedulingPolicy{}},
			}),
			wantGangMinCount: 1,
		},
		"gang, topology, disruption, and claims passthrough": {
			job: newJob("full", 4, &batch.JobSchedulingConfiguration{
				SchedulingPolicy: &schedulingv1.WorkloadPodGroupSchedulingPolicy{Gang: &schedulingv1.WorkloadPodGroupGangSchedulingPolicy{MinCount: new(int32(4))}},
				SchedulingConstraints: &schedulingv1.WorkloadPodGroupSchedulingConstraints{
					Topology: []schedulingv1.WorkloadTopologyConstraint{{Key: "topology.kubernetes.io/zone"}},
				},
				DisruptionMode: &schedulingv1.WorkloadPodGroupDisruptionMode{All: &schedulingv1.WorkloadPodGroupAllDisruptionMode{}},
				ResourceClaims: []schedulingv1.WorkloadPodGroupResourceClaim{{Name: "gpu", ResourceClaimName: new("my-claim")}},
			}),
			wantGangMinCount: 4,
			wantTopologyKey:  "topology.kubernetes.io/zone",
			wantAllDisrupt:   true,
			wantClaimNames:   []string{"gpu"},
		},
		"priorityClassName copied from pod template": {
			job: func() *batch.Job {
				j := newJob("prio", 4, nil)
				j.Spec.Template.Spec.PriorityClassName = "high-priority"
				return j
			}(),
			wantBasic:             true,
			wantPriorityClassName: "high-priority",
		},
		"long job name yields a valid template name": {
			job:       newJob(strings.Repeat("a", 58), 4, nil),
			wantBasic: true,
		},
		"job name with dots yields a valid template name": {
			job:       newJob("backup.daily", 4, nil),
			wantBasic: true,
		},
	}

	for name, tc := range testCases {
		t.Run(name, func(t *testing.T) {
			wl, err := generateWorkload(tc.job)
			if tc.wantErr {
				if err == nil {
					t.Fatal("expected error, got none")
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if len(wl.Spec.PodGroupTemplates) != 1 {
				t.Fatalf("expected 1 template, got %d", len(wl.Spec.PodGroupTemplates))
			}
			tpl := wl.Spec.PodGroupTemplates[0]
			if tpl.Name != podGroupTemplateName(tc.job) {
				t.Errorf("template name = %q, want %q", tpl.Name, podGroupTemplateName(tc.job))
			}
			// spec.podGroupTemplates[].name is a DNS label, limited to 63 bytes,
			// so it must stay bounded regardless of Job name length.
			for _, msg := range validation.IsDNS1123Label(tpl.Name) {
				t.Errorf("template name %q is not a valid DNS label: %s", tpl.Name, msg)
			}
			if tc.wantBasic {
				if tpl.SchedulingPolicy.Basic == nil {
					t.Errorf("expected Basic policy, got %+v", tpl.SchedulingPolicy)
				}
			} else {
				if tpl.SchedulingPolicy.Gang == nil {
					t.Fatalf("expected Gang policy, got %+v", tpl.SchedulingPolicy)
				}
				if tpl.SchedulingPolicy.Gang.MinCount != tc.wantGangMinCount {
					t.Errorf("gang minCount = %d, want %d", tpl.SchedulingPolicy.Gang.MinCount, tc.wantGangMinCount)
				}
			}
			if tc.wantTopologyKey != "" {
				if tpl.SchedulingConstraints == nil || len(tpl.SchedulingConstraints.Topology) != 1 ||
					tpl.SchedulingConstraints.Topology[0].Key != tc.wantTopologyKey {
					t.Errorf("topology = %+v, want key %q", tpl.SchedulingConstraints, tc.wantTopologyKey)
				}
			}
			if tc.wantAllDisrupt && (tpl.DisruptionMode == nil || tpl.DisruptionMode.All == nil) {
				t.Errorf("expected All disruption mode, got %+v", tpl.DisruptionMode)
			}
			if len(tc.wantClaimNames) > 0 {
				if len(tpl.ResourceClaims) != len(tc.wantClaimNames) {
					t.Fatalf("resourceClaims = %d, want %d", len(tpl.ResourceClaims), len(tc.wantClaimNames))
				}
				for i, want := range tc.wantClaimNames {
					if tpl.ResourceClaims[i].Name != want {
						t.Errorf("claim[%d].Name = %q, want %q", i, tpl.ResourceClaims[i].Name, want)
					}
				}
			}
			if tpl.PriorityClassName != tc.wantPriorityClassName {
				t.Errorf("priorityClassName = %q, want %q", tpl.PriorityClassName, tc.wantPriorityClassName)
			}
			if wl.Spec.ControllerRef == nil || wl.Spec.ControllerRef.Name != tc.job.Name {
				t.Errorf("unexpected controllerRef: %+v", wl.Spec.ControllerRef)
			}
		})
	}
}

func TestEnsureWorkloadAndPodGroup(t *testing.T) {
	_, ctx := ktesting.NewTestContext(t)

	baseJob := newGangSchedulingJob("test-job", 4)
	workloadName := workloadbuilder.GenerateWorkloadName(baseJob.Name, baseJob.UID)
	templateName := podGroupTemplateName(baseJob)
	podGroupName := workloadbuilder.GeneratePodGroupName(workloadName, templateName, baseJob.UID)

	makeWorkload := func(name, jobName string) *schedulingv1beta1.Workload {
		return &schedulingv1beta1.Workload{
			ObjectMeta: metav1.ObjectMeta{
				Name:            name,
				Namespace:       metav1.NamespaceDefault,
				UID:             types.UID(name + "-uid"),
				OwnerReferences: []metav1.OwnerReference{*metav1.NewControllerRef(baseJob, controllerKind)},
			},
			Spec: schedulingv1beta1.WorkloadSpec{
				ControllerRef: newWorkloadJobControllerRef(jobName),
				PodGroupTemplates: []schedulingv1beta1.PodGroupTemplate{
					{
						Name: templateName,
						SchedulingPolicy: schedulingv1beta1.PodGroupSchedulingPolicy{
							Gang: &schedulingv1beta1.GangSchedulingPolicy{MinCount: 4},
						},
					},
				},
			},
		}
	}

	makePodGroup := func(name, wlName string) *schedulingv1beta1.PodGroup {
		return &schedulingv1beta1.PodGroup{
			ObjectMeta: metav1.ObjectMeta{
				Name:            name,
				Namespace:       metav1.NamespaceDefault,
				UID:             types.UID(name + "-uid"),
				OwnerReferences: []metav1.OwnerReference{*metav1.NewControllerRef(baseJob, controllerKind)},
			},
			Spec: schedulingv1beta1.PodGroupSpec{
				WorkloadRef: &schedulingv1beta1.WorkloadReference{
					WorkloadName: wlName,
					TemplateName: templateName,
				},
			},
		}
	}

	cronJobOwnerRef := metav1.OwnerReference{
		APIVersion: "batch/v1",
		Kind:       "CronJob",
		Name:       "test-cron",
		UID:        types.UID("test-cron-uid"),
		Controller: new(true),
	}

	delegatedJob := baseJob.DeepCopy()
	delegatedJob.OwnerReferences = []metav1.OwnerReference{{
		APIVersion: "jobset.x-k8s.io/v1alpha2",
		Kind:       "JobSet",
		Name:       "parent-js",
		UID:        types.UID("parent-js-uid"),
		Controller: new(true),
	}}
	delegatedJob.Annotations = map[string]string{
		apischeduling.WorkloadNameAnnotation:      "parent-workload",
		apischeduling.GroupTemplateNameAnnotation: "workers",
	}

	makeParentWorkload := func(minCount int32) *schedulingv1beta1.Workload {
		return &schedulingv1beta1.Workload{
			ObjectMeta: metav1.ObjectMeta{
				Name:      "parent-workload",
				Namespace: metav1.NamespaceDefault,
				UID:       types.UID("parent-wl-uid"),
			},
			Spec: schedulingv1beta1.WorkloadSpec{
				ControllerRef: &schedulingv1beta1.TypedLocalObjectReference{
					APIGroup: "jobset.x-k8s.io",
					Kind:     "JobSet",
					Name:     "parent-js",
				},
				PodGroupTemplates: []schedulingv1beta1.PodGroupTemplate{{
					Name: "workers",
					SchedulingPolicy: schedulingv1beta1.PodGroupSchedulingPolicy{
						Gang: &schedulingv1beta1.GangSchedulingPolicy{MinCount: minCount},
					},
				}},
			},
		}
	}
	makeCompositeParentWorkload := func(minCount int32) *schedulingv1beta1.Workload {
		return &schedulingv1beta1.Workload{
			ObjectMeta: metav1.ObjectMeta{
				Name:      "parent-workload",
				Namespace: metav1.NamespaceDefault,
				UID:       types.UID("parent-wl-uid"),
			},
			Spec: schedulingv1beta1.WorkloadSpec{
				ControllerRef: &schedulingv1beta1.TypedLocalObjectReference{
					APIGroup: "jobset.x-k8s.io",
					Kind:     "JobSet",
					Name:     "parent-js",
				},
				CompositePodGroupTemplates: []schedulingv1beta1.CompositePodGroupTemplate{
					{
						Name: "root",
						CompositePodGroupTemplates: []schedulingv1beta1.CompositePodGroupTemplate{
							{
								Name: "sub-group",
								PodGroupTemplates: []schedulingv1beta1.PodGroupTemplate{{
									Name: "workers",
									SchedulingPolicy: schedulingv1beta1.PodGroupSchedulingPolicy{
										Gang: &schedulingv1beta1.GangSchedulingPolicy{MinCount: minCount},
									},
								}},
							},
						},
					},
				},
			},
		}
	}
	delegatedPodGroupName := workloadbuilder.GeneratePodGroupName("parent-workload", "workers", delegatedJob.UID)
	makeDelegatedPodGroup := func(minCount int32) *schedulingv1beta1.PodGroup {
		return &schedulingv1beta1.PodGroup{
			ObjectMeta: metav1.ObjectMeta{
				Name:            delegatedPodGroupName,
				Namespace:       metav1.NamespaceDefault,
				UID:             types.UID("delegated-pg-uid"),
				OwnerReferences: []metav1.OwnerReference{*metav1.NewControllerRef(delegatedJob, controllerKind)},
			},
			Spec: schedulingv1beta1.PodGroupSpec{
				WorkloadRef: &schedulingv1beta1.WorkloadReference{
					WorkloadName: "parent-workload",
					TemplateName: "workers",
				},
				SchedulingPolicy: schedulingv1beta1.PodGroupSchedulingPolicy{
					Gang: &schedulingv1beta1.GangSchedulingPolicy{MinCount: minCount},
				},
			},
		}
	}

	activePod := &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "pod-0", Namespace: metav1.NamespaceDefault}}
	succeededPod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: "pod-0", Namespace: metav1.NamespaceDefault},
		Status:     v1.PodStatus{Phase: v1.PodSucceeded},
	}
	terminatingPodGroup := makePodGroup(podGroupName, workloadName)
	terminatingPodGroup.DeletionTimestamp = new(metav1.Now())
	terminatingPodGroup.Finalizers = []string{"scheduling.k8s.io/podgroup-protection"}

	suspendedJob := baseJob.DeepCopy()
	suspendedJob.Spec.Suspend = new(true)
	suspendedDelegatedJob := delegatedJob.DeepCopy()
	suspendedDelegatedJob.Spec.Suspend = new(true)

	type objectSync struct{ kind, action, result string }

	testCases := map[string]struct {
		job               *batch.Job
		pods              []*v1.Pod
		existingWorkloads []*schedulingv1beta1.Workload
		existingPodGroups []*schedulingv1beta1.PodGroup
		compositePodGroup bool

		simulateCreateError        bool
		simulatePGCreateError      bool
		simulatePGDeleteNotFound   bool
		simulateWorkloadPatchError bool

		wantPodGroup                bool
		wantPodGroupName            string
		wantPodGroupGangMinCount    *int32
		wantWorkloadGangMinCount    *int32
		wantNoPodGroupPatch         bool
		wantParentCompositePodGroup string
		wantWorkload                *bool
		wantUnownedWorkload         bool
		wantUnownedPodGroup         bool
		wantErr                     bool
		wantErrContains             string
		wantBlockReason             string
		wantBlockMessage            string
		wantWorkloadsInAPI          []string
		wantPodGroupsInAPI          []string
		wantSchedulingObjectSyncs   map[objectSync]int
	}{
		"CronJob-owned Job with spec.scheduling gets a Workload and PodGroup": {
			job: func() *batch.Job {
				j := baseJob.DeepCopy()
				j.OwnerReferences = []metav1.OwnerReference{cronJobOwnerRef}
				return j
			}(),
			wantWorkload:     new(true),
			wantPodGroup:     true,
			wantPodGroupName: podGroupName,
		},
		"CronJob-owned Job without spec.scheduling gets neither object": {
			job: func() *batch.Job {
				j := baseJob.DeepCopy()
				j.OwnerReferences = []metav1.OwnerReference{cronJobOwnerRef}
				j.Spec.Scheduling = nil
				return j
			}(),
			wantWorkload: new(false),
		},
		"root Job ignores parent-compositepodgroup annotation": {
			job: func() *batch.Job {
				j := baseJob.DeepCopy()
				j.Annotations = map[string]string{apischeduling.ParentCompositePodGroupAnnotation: "parent-cpg"}
				return j
			}(),
			wantPodGroup:                true,
			wantPodGroupName:            podGroupName,
			wantParentCompositePodGroup: "",
		},
		"delegated Job attaches its PodGroup to the parent CompositePodGroup": {
			job: func() *batch.Job {
				j := delegatedJob.DeepCopy()
				j.Annotations[apischeduling.ParentCompositePodGroupAnnotation] = "parent-cpg"
				return j
			}(),
			existingWorkloads:           []*schedulingv1beta1.Workload{makeParentWorkload(4)},
			wantPodGroup:                true,
			wantPodGroupName:            delegatedPodGroupName,
			wantParentCompositePodGroup: "parent-cpg",
		},
		"delegated Job omits empty parent-compositepodgroup annotation": {
			job: func() *batch.Job {
				j := delegatedJob.DeepCopy()
				j.Annotations[apischeduling.ParentCompositePodGroupAnnotation] = ""
				return j
			}(),
			existingWorkloads:           []*schedulingv1beta1.Workload{makeParentWorkload(4)},
			wantPodGroup:                true,
			wantPodGroupName:            delegatedPodGroupName,
			wantParentCompositePodGroup: "",
		},
		"creates both Workload and PodGroup when no pods exist": {
			job:              baseJob,
			wantPodGroup:     true,
			wantPodGroupName: podGroupName,
			wantSchedulingObjectSyncs: map[objectSync]int{
				{metrics.Workload, metrics.Create, metrics.Success}: 1,
				{metrics.PodGroup, metrics.Create, metrics.Success}: 1,
			},
		},
		"skips creation when Job has pods but no Workload": {
			job:  baseJob,
			pods: []*v1.Pod{{ObjectMeta: metav1.ObjectMeta{Name: "pod-0", Namespace: metav1.NamespaceDefault}}},
		},
		"started Job without pods does not get a Workload": {
			job: func() *batch.Job {
				j := baseJob.DeepCopy()
				j.Status.StartTime = new(metav1.Now())
				return j
			}(),
			wantWorkloadsInAPI: []string{},
			wantPodGroupsInAPI: []string{},
		},
		"Job with succeeded pods in status does not get a Workload": {
			job: func() *batch.Job {
				j := baseJob.DeepCopy()
				j.Status.Succeeded = 1
				return j
			}(),
			wantWorkloadsInAPI: []string{},
			wantPodGroupsInAPI: []string{},
		},
		"Job with failed pods in status does not get a Workload": {
			job: func() *batch.Job {
				j := baseJob.DeepCopy()
				j.Status.Failed = 1
				return j
			}(),
			wantWorkloadsInAPI: []string{},
			wantPodGroupsInAPI: []string{},
		},
		"started Job with a retained Workload recreates only the PodGroup": {
			job: func() *batch.Job {
				j := baseJob.DeepCopy()
				j.Status.StartTime = new(metav1.Now())
				j.Status.Failed = 1
				return j
			}(),
			existingWorkloads: []*schedulingv1beta1.Workload{makeWorkload(workloadName, baseJob.Name)},
			wantPodGroup:      true,
			wantPodGroupName:  podGroupName,
		},
		"terminal pods close the Workload creation window": {
			job:                baseJob,
			pods:               []*v1.Pod{succeededPod},
			wantWorkloadsInAPI: []string{},
			wantPodGroupsInAPI: []string{},
		},
		"discovers existing Workload and PodGroup": {
			job:               baseJob,
			existingWorkloads: []*schedulingv1beta1.Workload{makeWorkload(workloadName, baseJob.Name)},
			existingPodGroups: []*schedulingv1beta1.PodGroup{makePodGroup(podGroupName, workloadName)},
			wantPodGroup:      true,
			wantPodGroupName:  podGroupName,
		},
		"discovers existing objects even when pods exist": {
			job:               baseJob,
			pods:              []*v1.Pod{{ObjectMeta: metav1.ObjectMeta{Name: "pod-0", Namespace: metav1.NamespaceDefault}}},
			existingWorkloads: []*schedulingv1beta1.Workload{makeWorkload(workloadName, baseJob.Name)},
			existingPodGroups: []*schedulingv1beta1.PodGroup{makePodGroup(podGroupName, workloadName)},
			wantPodGroup:      true,
			wantPodGroupName:  podGroupName,
		},
		"workload found but no PodGroup creates one": {
			job:               baseJob,
			existingWorkloads: []*schedulingv1beta1.Workload{makeWorkload(workloadName, baseJob.Name)},
			wantPodGroup:      true,
			wantPodGroupName:  podGroupName,
		},
		"resumed Job with only terminal pods recreates the PodGroup from the retained Workload": {
			job:               baseJob,
			pods:              []*v1.Pod{succeededPod},
			existingWorkloads: []*schedulingv1beta1.Workload{makeWorkload(workloadName, baseJob.Name)},
			wantPodGroup:      true,
			wantPodGroupName:  podGroupName,
		},
		"first sync after resume still carries Suspended=True and recreates the PodGroup": {
			job: func() *batch.Job {
				j := baseJob.DeepCopy()
				j.Status.Conditions = []batch.JobCondition{{Type: batch.JobSuspended, Status: v1.ConditionTrue}}
				return j
			}(),
			existingWorkloads: []*schedulingv1beta1.Workload{makeWorkload(workloadName, baseJob.Name)},
			wantPodGroup:      true,
			wantPodGroupName:  podGroupName,
		},
		"active pods keep a missing PodGroup from being created": {
			job:                baseJob,
			pods:               []*v1.Pod{activePod},
			existingWorkloads:  []*schedulingv1beta1.Workload{makeWorkload(workloadName, baseJob.Name)},
			wantPodGroupsInAPI: []string{},
		},
		"terminating PodGroup is returned and not recreated": {
			job:                baseJob,
			existingWorkloads:  []*schedulingv1beta1.Workload{makeWorkload(workloadName, baseJob.Name)},
			existingPodGroups:  []*schedulingv1beta1.PodGroup{terminatingPodGroup},
			wantPodGroup:       true,
			wantPodGroupName:   podGroupName,
			wantPodGroupsInAPI: []string{podGroupName},
		},
		"Job created suspended gets a Workload but no PodGroup": {
			job:                suspendedJob,
			wantWorkloadsInAPI: []string{workloadName},
			wantPodGroupsInAPI: []string{},
		},
		"suspend deletes the controlled PodGroup and keeps the Workload": {
			job:                suspendedJob,
			existingWorkloads:  []*schedulingv1beta1.Workload{makeWorkload(workloadName, baseJob.Name)},
			existingPodGroups:  []*schedulingv1beta1.PodGroup{makePodGroup(podGroupName, workloadName)},
			wantWorkloadsInAPI: []string{workloadName},
			wantPodGroupsInAPI: []string{},
			wantSchedulingObjectSyncs: map[objectSync]int{
				{metrics.PodGroup, metrics.Delete, metrics.Success}: 1,
			},
		},
		"suspend treats a NotFound PodGroup delete as a successful sync": {
			job:                      suspendedJob,
			existingWorkloads:        []*schedulingv1beta1.Workload{makeWorkload(workloadName, baseJob.Name)},
			existingPodGroups:        []*schedulingv1beta1.PodGroup{makePodGroup(podGroupName, workloadName)},
			simulatePGDeleteNotFound: true,
			wantWorkloadsInAPI:       []string{workloadName},
			// The lister still sees the PodGroup, only the API delete raced to NotFound.
			wantPodGroupsInAPI: []string{podGroupName},
			wantSchedulingObjectSyncs: map[objectSync]int{
				{metrics.PodGroup, metrics.Delete, metrics.Success}: 1,
			},
		},
		"suspend leaves a PodGroup the Job does not control": {
			job:               suspendedJob,
			existingWorkloads: []*schedulingv1beta1.Workload{makeWorkload(workloadName, baseJob.Name)},
			existingPodGroups: []*schedulingv1beta1.PodGroup{
				func() *schedulingv1beta1.PodGroup {
					pg := makePodGroup(podGroupName, workloadName)
					pg.OwnerReferences = nil
					return pg
				}(),
			},
			wantWorkloadsInAPI: []string{workloadName},
			wantPodGroupsInAPI: []string{podGroupName},
		},
		"suspended root Job whose Workload is invalid still deletes its PodGroup": {
			job: suspendedJob,
			existingWorkloads: []*schedulingv1beta1.Workload{
				func() *schedulingv1beta1.Workload {
					wl := makeWorkload(workloadName, baseJob.Name)
					wl.Spec.PodGroupTemplates = append(wl.Spec.PodGroupTemplates, schedulingv1beta1.PodGroupTemplate{Name: "extra"})
					return wl
				}(),
			},
			existingPodGroups:  []*schedulingv1beta1.PodGroup{makePodGroup(podGroupName, workloadName)},
			wantErr:            true,
			wantBlockReason:    ReasonInvalidSchedulingObjects,
			wantWorkloadsInAPI: []string{workloadName},
			wantPodGroupsInAPI: []string{},
		},
		"suspended root Job whose Workload controllerRef is not the Job still deletes its PodGroup": {
			job:                suspendedJob,
			existingWorkloads:  []*schedulingv1beta1.Workload{makeWorkload(workloadName, "someone-else")},
			existingPodGroups:  []*schedulingv1beta1.PodGroup{makePodGroup(podGroupName, workloadName)},
			wantErr:            true,
			wantBlockReason:    ReasonInvalidSchedulingObjects,
			wantWorkloadsInAPI: []string{workloadName},
			wantPodGroupsInAPI: []string{},
		},
		"suspend deletes the PodGroup of a reused Workload whose template name differs from the Job's": {
			job: suspendedJob,
			existingWorkloads: []*schedulingv1beta1.Workload{
				func() *schedulingv1beta1.Workload {
					wl := makeWorkload(workloadName, baseJob.Name)
					wl.Spec.PodGroupTemplates[0].Name = "byo-template"
					return wl
				}(),
			},
			existingPodGroups: []*schedulingv1beta1.PodGroup{
				func() *schedulingv1beta1.PodGroup {
					pg := makePodGroup(workloadbuilder.GeneratePodGroupName(workloadName, "byo-template", baseJob.UID), workloadName)
					pg.Spec.WorkloadRef.TemplateName = "byo-template"
					return pg
				}(),
			},
			wantWorkloadsInAPI: []string{workloadName},
			wantPodGroupsInAPI: []string{},
		},
		"suspended started root Job whose Workload is gone still deletes its PodGroup": {
			job: func() *batch.Job {
				j := suspendedJob.DeepCopy()
				j.Status.StartTime = new(metav1.Now())
				return j
			}(),
			existingPodGroups:  []*schedulingv1beta1.PodGroup{makePodGroup(podGroupName, workloadName)},
			wantWorkloadsInAPI: []string{},
			wantPodGroupsInAPI: []string{},
		},
		"suspend deletes the controlled delegated PodGroup": {
			job:                suspendedDelegatedJob,
			existingWorkloads:  []*schedulingv1beta1.Workload{makeParentWorkload(4)},
			existingPodGroups:  []*schedulingv1beta1.PodGroup{makeDelegatedPodGroup(4)},
			wantWorkloadsInAPI: []string{"parent-workload"},
			wantPodGroupsInAPI: []string{},
		},
		"suspended delegated Job whose Workload does not exist still blocks": {
			job:             suspendedDelegatedJob,
			wantErr:         true,
			wantBlockReason: ReasonSchedulingDependencyNotFound,
		},
		"suspended delegated Job whose Workload is gone still deletes its PodGroup": {
			job:                suspendedDelegatedJob,
			existingPodGroups:  []*schedulingv1beta1.PodGroup{makeDelegatedPodGroup(4)},
			wantErr:            true,
			wantBlockReason:    ReasonSchedulingDependencyNotFound,
			wantPodGroupsInAPI: []string{},
		},
		"suspended delegated Job whose template is gone still deletes its PodGroup": {
			job: suspendedDelegatedJob,
			existingWorkloads: []*schedulingv1beta1.Workload{
				func() *schedulingv1beta1.Workload {
					wl := makeParentWorkload(4)
					wl.Spec.PodGroupTemplates[0].Name = "other"
					return wl
				}(),
			},
			existingPodGroups:  []*schedulingv1beta1.PodGroup{makeDelegatedPodGroup(4)},
			wantErr:            true,
			wantBlockReason:    ReasonSchedulingDependencyNotFound,
			wantPodGroupsInAPI: []string{},
		},
		"suspended resize updates the retained Workload without a PodGroup": {
			job: func() *batch.Job {
				j := suspendedJob.DeepCopy()
				j.Spec.Scheduling.SchedulingPolicy.Gang.MinCount = new(int32(6))
				return j
			}(),
			existingWorkloads:        []*schedulingv1beta1.Workload{makeWorkload(workloadName, baseJob.Name)},
			wantWorkloadGangMinCount: new(int32(6)),
			wantPodGroupsInAPI:       []string{},
			wantSchedulingObjectSyncs: map[objectSync]int{
				{metrics.Workload, metrics.Update, metrics.Success}: 1,
			},
		},
		"Workload minCount patch error propagates": {
			job: func() *batch.Job {
				j := suspendedJob.DeepCopy()
				j.Spec.Scheduling.SchedulingPolicy.Gang.MinCount = new(int32(6))
				return j
			}(),
			existingWorkloads:          []*schedulingv1beta1.Workload{makeWorkload(workloadName, baseJob.Name)},
			simulateWorkloadPatchError: true,
			wantErr:                    true,
			wantErrContains:            "synthetic Workload patch error",
			wantSchedulingObjectSyncs: map[objectSync]int{
				{metrics.Workload, metrics.Update, metrics.Error}: 1,
			},
		},
		"resume after a suspended resize creates the PodGroup with the new minCount in one write": {
			job: func() *batch.Job {
				j := baseJob.DeepCopy()
				j.Spec.Scheduling.SchedulingPolicy.Gang.MinCount = new(int32(6))
				return j
			}(),
			existingWorkloads:        []*schedulingv1beta1.Workload{makeWorkload(workloadName, baseJob.Name)},
			wantPodGroup:             true,
			wantPodGroupName:         podGroupName,
			wantWorkloadGangMinCount: new(int32(6)),
			wantPodGroupGangMinCount: new(int32(6)),
			wantNoPodGroupPatch:      true,
		},

		"BYO Workload at the Job's name is reused without adding an ownerRef": {
			job: baseJob,
			existingWorkloads: []*schedulingv1beta1.Workload{
				{
					ObjectMeta: metav1.ObjectMeta{
						Name:      workloadName,
						Namespace: metav1.NamespaceDefault,
						UID:       types.UID("user-wl-uid"),
					},
					Spec: schedulingv1beta1.WorkloadSpec{
						ControllerRef: newWorkloadJobControllerRef(baseJob.Name),
						PodGroupTemplates: []schedulingv1beta1.PodGroupTemplate{
							{
								Name: templateName,
								SchedulingPolicy: schedulingv1beta1.PodGroupSchedulingPolicy{
									Gang: &schedulingv1beta1.GangSchedulingPolicy{MinCount: 4},
								},
							},
						},
					},
				},
			},
			wantWorkload:        new(true),
			wantUnownedWorkload: true,
			wantPodGroup:        true,
			wantPodGroupName:    podGroupName,
		},
		"workloads at other names are ignored and the controller creates its own": {
			job: baseJob,
			existingWorkloads: []*schedulingv1beta1.Workload{
				makeWorkload("workload-1", baseJob.Name),
				makeWorkload("workload-2", baseJob.Name),
			},
			wantPodGroup:     true,
			wantPodGroupName: podGroupName,
		},
		"root Workload at the Job name whose controllerRef is not the Job blocks": {
			job: baseJob,
			existingWorkloads: []*schedulingv1beta1.Workload{
				makeWorkload(workloadName, "someone-else"),
			},
			wantErr:         true,
			wantBlockReason: ReasonInvalidSchedulingObjects,
		},
		"BYO PodGroup at the Job's name is reused without adding an ownerRef": {
			job:               baseJob,
			existingWorkloads: []*schedulingv1beta1.Workload{makeWorkload(workloadName, baseJob.Name)},
			existingPodGroups: []*schedulingv1beta1.PodGroup{
				{
					ObjectMeta: metav1.ObjectMeta{
						Name:      podGroupName,
						Namespace: metav1.NamespaceDefault,
						UID:       types.UID("ext-pg-uid"),
					},
					Spec: schedulingv1beta1.PodGroupSpec{
						WorkloadRef: &schedulingv1beta1.WorkloadReference{
							WorkloadName: workloadName,
							TemplateName: templateName,
						},
					},
				},
			},
			wantPodGroup:        true,
			wantPodGroupName:    podGroupName,
			wantUnownedPodGroup: true,
		},
		"pod groups at other names are ignored and the controller creates its own": {
			job:               baseJob,
			existingWorkloads: []*schedulingv1beta1.Workload{makeWorkload(workloadName, baseJob.Name)},
			existingPodGroups: []*schedulingv1beta1.PodGroup{
				makePodGroup("pg-1", workloadName),
				makePodGroup("pg-2", workloadName),
			},
			wantPodGroup:     true,
			wantPodGroupName: podGroupName,
		},
		"pod group at the Job's name that does not reference the template blocks": {
			job:               baseJob,
			existingWorkloads: []*schedulingv1beta1.Workload{makeWorkload(workloadName, baseJob.Name)},
			existingPodGroups: []*schedulingv1beta1.PodGroup{
				makePodGroup(podGroupName, "other-workload"),
			},
			wantErr:         true,
			wantBlockReason: ReasonInvalidSchedulingObjects,
		},
		"unsupported PodGroupTemplate count blocks": {
			job: baseJob,
			existingWorkloads: []*schedulingv1beta1.Workload{
				{
					ObjectMeta: metav1.ObjectMeta{
						Name:            workloadName,
						Namespace:       metav1.NamespaceDefault,
						UID:             types.UID(workloadName + "-uid"),
						OwnerReferences: []metav1.OwnerReference{*metav1.NewControllerRef(baseJob, controllerKind)},
					},
					Spec: schedulingv1beta1.WorkloadSpec{
						ControllerRef: newWorkloadJobControllerRef(baseJob.Name),
						PodGroupTemplates: []schedulingv1beta1.PodGroupTemplate{
							{Name: "group-a"},
							{Name: "group-b"},
						},
					},
				},
			},
			wantErr:                   true,
			wantBlockReason:           ReasonInvalidSchedulingObjects,
			wantSchedulingObjectSyncs: map[objectSync]int{},
		},
		"Workload with a bad template count and a foreign controllerRef reports both problems": {
			job: baseJob,
			existingWorkloads: []*schedulingv1beta1.Workload{
				func() *schedulingv1beta1.Workload {
					wl := makeWorkload(workloadName, "someone-else")
					wl.Spec.PodGroupTemplates = append(wl.Spec.PodGroupTemplates, schedulingv1beta1.PodGroupTemplate{Name: "extra"})
					return wl
				}(),
			},
			wantErr:         true,
			wantBlockReason: ReasonInvalidSchedulingObjects,
			wantBlockMessage: fmt.Sprintf("workload %s/%s for job %s/%s: has 2 PodGroupTemplates, want exactly 1, controllerRef does not point at job %s/%s",
				metav1.NamespaceDefault, workloadName, baseJob.Namespace, baseJob.Name, baseJob.Namespace, baseJob.Name),
		},

		"Workload create error propagates": {
			job:                 baseJob,
			simulateCreateError: true,
			wantErr:             true,
			wantSchedulingObjectSyncs: map[objectSync]int{
				{metrics.Workload, metrics.Create, metrics.Error}: 1,
			},
		},

		"PodGroup create error propagates": {
			job:                   baseJob,
			existingWorkloads:     []*schedulingv1beta1.Workload{makeWorkload(workloadName, baseJob.Name)},
			simulatePGCreateError: true,
			wantErr:               true,
			wantSchedulingObjectSyncs: map[objectSync]int{
				{metrics.PodGroup, metrics.Create, metrics.Error}: 1,
			},
		},
		"delegated Job creates the PodGroup from the parent's template": {
			job:                      delegatedJob,
			existingWorkloads:        []*schedulingv1beta1.Workload{makeParentWorkload(4)},
			wantPodGroup:             true,
			wantPodGroupName:         delegatedPodGroupName,
			wantPodGroupGangMinCount: new(int32(4)),
		},
		"delegated PodGroup follows a parent Workload minCount change": {
			job:                      delegatedJob,
			existingWorkloads:        []*schedulingv1beta1.Workload{makeParentWorkload(7)},
			existingPodGroups:        []*schedulingv1beta1.PodGroup{makeDelegatedPodGroup(4)},
			wantPodGroup:             true,
			wantPodGroupName:         delegatedPodGroupName,
			wantPodGroupGangMinCount: new(int32(7)),
			wantSchedulingObjectSyncs: map[objectSync]int{
				{metrics.PodGroup, metrics.Update, metrics.Success}: 1,
			},
		},
		"delegated PodGroup already matching the parent template is left unchanged": {
			job:                      delegatedJob,
			existingWorkloads:        []*schedulingv1beta1.Workload{makeParentWorkload(4)},
			existingPodGroups:        []*schedulingv1beta1.PodGroup{makeDelegatedPodGroup(4)},
			wantPodGroup:             true,
			wantPodGroupName:         delegatedPodGroupName,
			wantPodGroupGangMinCount: new(int32(4)),
		},
		"delegated Job without workload-name blocks": {
			job: func() *batch.Job {
				j := delegatedJob.DeepCopy()
				delete(j.Annotations, apischeduling.WorkloadNameAnnotation)
				return j
			}(),
			wantErr:         true,
			wantErrContains: "missing or has an empty " + apischeduling.WorkloadNameAnnotation,
			wantBlockReason: ReasonInvalidSchedulingObjects,
		},
		"delegated Job without group-template-name blocks before the Workload lookup": {
			job: func() *batch.Job {
				j := delegatedJob.DeepCopy()
				delete(j.Annotations, apischeduling.GroupTemplateNameAnnotation)
				return j
			}(),
			wantErr:         true,
			wantErrContains: "missing or has an empty " + apischeduling.GroupTemplateNameAnnotation,
			wantBlockReason: ReasonInvalidSchedulingObjects,
		},
		"delegated Job with an empty group-template-name blocks instead of picking a template": {
			job: func() *batch.Job {
				j := delegatedJob.DeepCopy()
				j.Annotations[apischeduling.GroupTemplateNameAnnotation] = ""
				return j
			}(),
			existingWorkloads: []*schedulingv1beta1.Workload{makeParentWorkload(4)},
			wantErr:           true,
			wantErrContains:   "missing or has an empty " + apischeduling.GroupTemplateNameAnnotation,
			wantBlockReason:   ReasonInvalidSchedulingObjects,
		},
		"delegated PodGroup that does not reference the parent template blocks": {
			job:               delegatedJob,
			existingWorkloads: []*schedulingv1beta1.Workload{makeParentWorkload(4)},
			existingPodGroups: []*schedulingv1beta1.PodGroup{
				func() *schedulingv1beta1.PodGroup {
					pg := makeDelegatedPodGroup(4)
					pg.Spec.WorkloadRef.TemplateName = "other"
					return pg
				}(),
			},
			wantErr:         true,
			wantErrContains: "does not reference Workload",
			wantBlockReason: ReasonInvalidSchedulingObjects,
		},
		"delegated Job whose Workload does not exist yet blocks": {
			job:             delegatedJob,
			wantErr:         true,
			wantBlockReason: ReasonSchedulingDependencyNotFound,
		},
		"delegated Job whose PodGroupTemplate is missing blocks": {
			job: delegatedJob,
			existingWorkloads: []*schedulingv1beta1.Workload{
				func() *schedulingv1beta1.Workload {
					wl := makeParentWorkload(4)
					wl.Spec.PodGroupTemplates[0].Name = "other"
					return wl
				}(),
			},
			wantErr:         true,
			wantBlockReason: ReasonSchedulingDependencyNotFound,
		},
		"standalone BYO Workload is used and only the PodGroup is created": {
			job: func() *batch.Job {
				j := baseJob.DeepCopy()
				j.Annotations = map[string]string{
					apischeduling.WorkloadNameAnnotation:      "training-template",
					apischeduling.GroupTemplateNameAnnotation: "workers",
				}
				return j
			}(),
			existingWorkloads: []*schedulingv1beta1.Workload{
				func() *schedulingv1beta1.Workload {
					wl := makeParentWorkload(4)
					wl.Name = "training-template"
					return wl
				}(),
			},
			wantPodGroup:     true,
			wantPodGroupName: workloadbuilder.GeneratePodGroupName("training-template", "workers", baseJob.UID),
		},
		"delegated Job with composite Workload blocks when CompositePodGroup is disabled": {
			job:               delegatedJob,
			existingWorkloads: []*schedulingv1beta1.Workload{makeCompositeParentWorkload(4)},
			existingPodGroups: []*schedulingv1beta1.PodGroup{makeDelegatedPodGroup(4)},
			wantErr:           true,
			wantBlockReason:   ReasonSchedulingDependencyNotFound,
		},
		"delegated Job creates the PodGroup from a nested template in composite Workload": {
			job: func() *batch.Job {
				j := delegatedJob.DeepCopy()
				j.Annotations[apischeduling.ParentCompositePodGroupAnnotation] = "parent-cpg"
				return j
			}(),
			existingWorkloads:           []*schedulingv1beta1.Workload{makeCompositeParentWorkload(4)},
			compositePodGroup:           true,
			wantPodGroup:                true,
			wantPodGroupName:            delegatedPodGroupName,
			wantPodGroupGangMinCount:    new(int32(4)),
			wantParentCompositePodGroup: "parent-cpg",
			wantSchedulingObjectSyncs: map[objectSync]int{
				{metrics.PodGroup, metrics.Create, metrics.Success}: 1,
			},
		},
		"delegated PodGroup follows minCount change from nested template in composite Workload": {
			job:                      delegatedJob,
			existingWorkloads:        []*schedulingv1beta1.Workload{makeCompositeParentWorkload(7)},
			existingPodGroups:        []*schedulingv1beta1.PodGroup{makeDelegatedPodGroup(4)},
			compositePodGroup:        true,
			wantPodGroup:             true,
			wantPodGroupName:         delegatedPodGroupName,
			wantPodGroupGangMinCount: new(int32(7)),
			wantSchedulingObjectSyncs: map[objectSync]int{
				{metrics.PodGroup, metrics.Update, metrics.Success}: 1,
			},
		},
		"delegated Job targeting a CompositePodGroupTemplate name blocks": {
			job: func() *batch.Job {
				j := delegatedJob.DeepCopy()
				j.Annotations[apischeduling.GroupTemplateNameAnnotation] = "sub-group"
				return j
			}(),
			existingWorkloads: []*schedulingv1beta1.Workload{makeCompositeParentWorkload(4)},
			compositePodGroup: true,
			wantErr:           true,
			wantBlockReason:   ReasonSchedulingDependencyNotFound,
		},
		"suspend deletes controlled delegated PodGroup for composite Workload": {
			job:                suspendedDelegatedJob,
			existingWorkloads:  []*schedulingv1beta1.Workload{makeCompositeParentWorkload(4)},
			existingPodGroups:  []*schedulingv1beta1.PodGroup{makeDelegatedPodGroup(4)},
			compositePodGroup:  true,
			wantWorkloadsInAPI: []string{"parent-workload"},
			wantPodGroupsInAPI: []string{},
		},
	}

	for name, tc := range testCases {
		t.Run(name, func(t *testing.T) {
			var objs []runtime.Object
			for _, wl := range tc.existingWorkloads {
				objs = append(objs, wl)
			}
			for _, pg := range tc.existingPodGroups {
				objs = append(objs, pg)
			}
			clientSet := fake.NewClientset(objs...)
			jm, sharedInformers := newControllerWithSchedulingInformers(ctx, t, clientSet)
			if tc.compositePodGroup {
				featuregatetesting.SetFeatureGatesDuringTest(t, feature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
					features.TopologyAwareWorkloadScheduling: true,
					features.CompositePodGroup:               true,
				})
			} else {
				featuregatetesting.SetFeatureGatesDuringTest(t, feature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
					features.CompositePodGroup: false,
				})
			}
			metrics.JobSchedulingObjectSyncsTotal.Reset()

			if tc.simulateCreateError {
				clientSet.PrependReactor("create", "workloads", func(action k8stesting.Action) (bool, runtime.Object, error) {
					return true, nil, fmt.Errorf("synthetic API error")
				})
			}

			if tc.simulatePGCreateError {
				clientSet.PrependReactor("create", "podgroups", func(action k8stesting.Action) (bool, runtime.Object, error) {
					return true, nil, fmt.Errorf("synthetic PG API error")
				})
			}

			if tc.simulatePGDeleteNotFound {
				clientSet.PrependReactor("delete", "podgroups", func(action k8stesting.Action) (bool, runtime.Object, error) {
					return true, nil, apierrors.NewNotFound(schedulingv1beta1.Resource("podgroups"), action.(k8stesting.DeleteAction).GetName())
				})
			}

			if tc.simulateWorkloadPatchError {
				clientSet.PrependReactor("patch", "workloads", func(action k8stesting.Action) (bool, runtime.Object, error) {
					return true, nil, fmt.Errorf("synthetic Workload patch error")
				})
			}

			sharedInformers.StartWithContext(ctx)
			sharedInformers.WaitForCacheSyncWithContext(ctx)

			// The shared fixture Jobs must not leak state across cases.
			job := tc.job.DeepCopy()
			pg, err := jm.ensureWorkloadAndPodGroup(ctx, job, tc.pods)
			if tc.wantSchedulingObjectSyncs != nil {
				for _, kind := range []string{metrics.Workload, metrics.PodGroup} {
					for _, action := range []string{metrics.Create, metrics.Update, metrics.Delete} {
						for _, result := range []string{metrics.Success, metrics.Error} {
							got, metricErr := metricstestutil.GetCounterMetricValue(metrics.JobSchedulingObjectSyncsTotal.WithLabelValues(kind, action, result))
							if metricErr != nil {
								t.Fatalf("reading job_scheduling_object_syncs_total{%s,%s,%s}: %v", kind, action, result, metricErr)
							}
							if want := tc.wantSchedulingObjectSyncs[objectSync{kind, action, result}]; int(got) != want {
								t.Errorf("job_scheduling_object_syncs_total{kind=%s,action=%s,result=%s} = %v, want %d", kind, action, result, got, want)
							}
						}
					}
				}
			}
			blockedErr, blocked := errors.AsType[*schedulingBlockedError](err)
			if tc.wantBlockReason != "" {
				if !blocked {
					t.Fatalf("error = %v, want it to wrap *schedulingBlockedError", err)
				}
				if blockedErr.reason != tc.wantBlockReason {
					t.Errorf("blocked reason = %q, want %q", blockedErr.reason, tc.wantBlockReason)
				}
				if tc.wantBlockMessage != "" && blockedErr.message != tc.wantBlockMessage {
					t.Errorf("blocked message = %q, want %q", blockedErr.message, tc.wantBlockMessage)
				}
			} else if blocked {
				t.Fatalf("unexpected schedulingBlockedError: %v", err)
			}
			if tc.wantErr {
				if err == nil {
					t.Fatal("expected error, got nil")
				}
				if !strings.Contains(err.Error(), tc.wantErrContains) {
					t.Errorf("error = %q, want it to contain %q", err, tc.wantErrContains)
				}
			} else if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if tc.wantWorkload != nil {
				wl, err := clientSet.SchedulingV1beta1().Workloads(metav1.NamespaceDefault).Get(ctx, workloadName, metav1.GetOptions{})
				if *tc.wantWorkload {
					if err != nil {
						t.Fatalf("get Workload %q: %v", workloadName, err)
					}
					if ref := metav1.GetControllerOf(wl); tc.wantUnownedWorkload && ref != nil {
						t.Errorf("Workload %q gained a controller ownerRef: %+v", workloadName, ref)
					}
				} else if !apierrors.IsNotFound(err) {
					t.Errorf("expected no Workload %q, got err=%v", workloadName, err)
				}
			}
			if tc.wantPodGroup {
				if pg == nil {
					t.Fatal("expected non-nil PodGroup")
				}
				if tc.wantPodGroupName != "" && pg.Name != tc.wantPodGroupName {
					t.Errorf("PodGroup name = %q, want %q", pg.Name, tc.wantPodGroupName)
				}
				if ref := metav1.GetControllerOf(pg); tc.wantUnownedPodGroup && ref != nil {
					t.Errorf("PodGroup %q gained a controller ownerRef: %+v", pg.Name, ref)
				}
				if tc.wantParentCompositePodGroup == "" {
					if pg.Spec.ParentCompositePodGroupName != nil {
						t.Errorf("PodGroup parentCompositePodGroupName = %q, want nil", *pg.Spec.ParentCompositePodGroupName)
					}
				} else if pg.Spec.ParentCompositePodGroupName == nil || *pg.Spec.ParentCompositePodGroupName != tc.wantParentCompositePodGroup {
					t.Errorf("PodGroup parentCompositePodGroupName = %v, want %q", pg.Spec.ParentCompositePodGroupName, tc.wantParentCompositePodGroup)
				}
			} else if pg != nil {
				t.Errorf("expected nil PodGroup, got %v", pg)
			}
			if tc.wantPodGroupGangMinCount != nil {
				gotPG, err := clientSet.SchedulingV1beta1().PodGroups(metav1.NamespaceDefault).Get(ctx, tc.wantPodGroupName, metav1.GetOptions{})
				if err != nil {
					t.Fatalf("get podGroup %q: %v", tc.wantPodGroupName, err)
				}
				if gotPG.Spec.SchedulingPolicy.Gang == nil {
					t.Fatalf("podGroup %q has no gang policy", tc.wantPodGroupName)
				}
				if got := gotPG.Spec.SchedulingPolicy.Gang.MinCount; got != *tc.wantPodGroupGangMinCount {
					t.Errorf("podGroup gang minCount = %d, want %d", got, *tc.wantPodGroupGangMinCount)
				}
			}
			if tc.wantWorkloadGangMinCount != nil {
				gotWL, err := clientSet.SchedulingV1beta1().Workloads(metav1.NamespaceDefault).Get(ctx, workloadName, metav1.GetOptions{})
				if err != nil {
					t.Fatalf("get workload %q: %v", workloadName, err)
				}
				if got := gotWL.Spec.PodGroupTemplates[0].SchedulingPolicy.Gang.MinCount; got != *tc.wantWorkloadGangMinCount {
					t.Errorf("workload gang minCount = %d, want %d", got, *tc.wantWorkloadGangMinCount)
				}
			}
			if tc.wantNoPodGroupPatch {
				for _, action := range clientSet.Actions() {
					if action.Matches("patch", "podgroups") {
						t.Errorf("unexpected PodGroup patch; the PodGroup should be created with the final minCount: %v", action)
					}
				}
			}
			if tc.wantWorkloadsInAPI != nil {
				list, err := clientSet.SchedulingV1beta1().Workloads(metav1.NamespaceDefault).List(ctx, metav1.ListOptions{})
				if err != nil {
					t.Fatalf("list workloads: %v", err)
				}
				var got []string
				for _, wl := range list.Items {
					got = append(got, wl.Name)
				}
				if diff := cmp.Diff(tc.wantWorkloadsInAPI, got, cmpopts.EquateEmpty()); diff != "" {
					t.Errorf("unexpected Workloads in the API (-want +got):\n%s", diff)
				}
			}
			if tc.wantPodGroupsInAPI != nil {
				list, err := clientSet.SchedulingV1beta1().PodGroups(metav1.NamespaceDefault).List(ctx, metav1.ListOptions{})
				if err != nil {
					t.Fatalf("list podGroups: %v", err)
				}
				var got []string
				for _, pg := range list.Items {
					got = append(got, pg.Name)
				}
				if diff := cmp.Diff(tc.wantPodGroupsInAPI, got, cmpopts.EquateEmpty()); diff != "" {
					t.Errorf("unexpected PodGroups in the API (-want +got):\n%s", diff)
				}
			}
		})
	}
}

func TestCreateWorkloadForJob(t *testing.T) {
	_, ctx := ktesting.NewTestContext(t)
	clientSet := fake.NewClientset()
	jm, _ := newControllerWithSchedulingInformers(ctx, t, clientSet)
	job := newGangSchedulingJob("my-job", 8)

	wl, err := jm.createWorkloadForJob(ctx, job)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	expectedName := workloadbuilder.GenerateWorkloadName(job.Name, job.UID)
	if wl.Name != expectedName {
		t.Errorf("workload name = %q, want %q", wl.Name, expectedName)
	}
	if wl.Namespace != job.Namespace {
		t.Errorf("workload namespace = %q, want %q", wl.Namespace, job.Namespace)
	}

	if wl.Spec.ControllerRef == nil {
		t.Fatal("expected controllerRef")
	}
	if diff := cmp.Diff(wl.Spec.ControllerRef, newWorkloadJobControllerRef(job.Name)); diff != "" {
		t.Errorf("unexpected controllerRef (-got +want):\n%s", diff)
	}

	if len(wl.Spec.PodGroupTemplates) != 1 {
		t.Fatalf("expected 1 template, got %d", len(wl.Spec.PodGroupTemplates))
	}
	tpl := wl.Spec.PodGroupTemplates[0]
	if tpl.SchedulingPolicy.Gang == nil || tpl.SchedulingPolicy.Gang.MinCount != 8 {
		t.Errorf("expected gang minCount=8, got %+v", tpl.SchedulingPolicy)
	}

	if len(wl.OwnerReferences) != 1 || wl.OwnerReferences[0].Name != job.Name {
		t.Errorf("unexpected ownerReferences: %v", wl.OwnerReferences)
	}
}

func TestCreatePodGroup(t *testing.T) {
	_, ctx := ktesting.NewTestContext(t)
	clientSet := fake.NewClientset()
	jm, _ := newControllerWithSchedulingInformers(ctx, t, clientSet)
	job := newGangSchedulingJob("my-job", 4)
	templateName := podGroupTemplateName(job)

	testCases := map[string]struct {
		workloadName        string
		linkWorkloadOwner   bool
		jobAnnotations      map[string]string
		parentComposite     string
		wantParentComposite string
		wantOwnerRefs       int
	}{
		"root Job links the Workload as a non-controller owner": {
			workloadName:      "root-workload",
			linkWorkloadOwner: true,
			wantOwnerRefs:     2,
		},
		"root Job ignores parent-compositepodgroup annotation": {
			workloadName:      "root-workload-with-parent-annotation",
			linkWorkloadOwner: true,
			jobAnnotations:    map[string]string{apischeduling.ParentCompositePodGroupAnnotation: "parent-cpg"},
			wantOwnerRefs:     2,
		},
		"delegated Job does not link the parent-owned Workload": {
			workloadName:      "delegated-workload",
			linkWorkloadOwner: false,
			wantOwnerRefs:     1,
		},
		"delegated Job attaches PodGroup to parent CompositePodGroup": {
			workloadName:        "composite-workload",
			linkWorkloadOwner:   false,
			parentComposite:     "parent-cpg",
			wantParentComposite: "parent-cpg",
			wantOwnerRefs:       1,
		},
		"delegated Job omits empty parent-compositepodgroup": {
			workloadName:      "composite-workload-empty-parent",
			linkWorkloadOwner: false,
			jobAnnotations:    map[string]string{apischeduling.ParentCompositePodGroupAnnotation: ""},
			parentComposite:   "",
			wantOwnerRefs:     1,
		},
	}

	for name, tc := range testCases {
		t.Run(name, func(t *testing.T) {
			workload := &schedulingv1beta1.Workload{
				ObjectMeta: metav1.ObjectMeta{
					Name:      tc.workloadName,
					Namespace: job.Namespace,
					UID:       "wl-uid",
				},
				Spec: schedulingv1beta1.WorkloadSpec{
					PodGroupTemplates: []schedulingv1beta1.PodGroupTemplate{
						{
							Name: templateName,
							SchedulingPolicy: schedulingv1beta1.PodGroupSchedulingPolicy{
								Gang: &schedulingv1beta1.GangSchedulingPolicy{MinCount: 4},
							},
							PriorityClassName: "high-priority",
							Priority:          new(int32(1000)),
						},
					},
				},
			}

			job := job.DeepCopy()
			job.Annotations = tc.jobAnnotations
			pg, err := jm.createPodGroup(ctx, job, workload, templateName, tc.parentComposite, tc.linkWorkloadOwner)
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}

			expectedName := workloadbuilder.GeneratePodGroupName(workload.Name, templateName, job.UID)
			if pg.Name != expectedName {
				t.Errorf("PodGroup name = %q, want %q", pg.Name, expectedName)
			}
			if len(pg.OwnerReferences) != tc.wantOwnerRefs {
				t.Fatalf("expected %d ownerReferences, got %d", tc.wantOwnerRefs, len(pg.OwnerReferences))
			}

			var parentName *string
			if tc.wantParentComposite != "" {
				parentName = &tc.wantParentComposite
			}
			wantSpec := schedulingv1beta1.PodGroupSpec{
				ParentCompositePodGroupName: parentName,
				WorkloadRef: &schedulingv1beta1.WorkloadReference{
					WorkloadName: tc.workloadName,
					TemplateName: templateName,
				},
				SchedulingPolicy: schedulingv1beta1.PodGroupSchedulingPolicy{
					Gang: &schedulingv1beta1.GangSchedulingPolicy{MinCount: 4},
				},
				PriorityClassName: "high-priority",
				Priority:          new(int32(1000)),
			}
			if diff := cmp.Diff(wantSpec, pg.Spec); diff != "" {
				t.Errorf("unexpected PodGroup spec (-want +got):\n%s", diff)
			}
		})
	}
}

func TestSyncGangMinCount(t *testing.T) {
	_, ctx := ktesting.NewTestContext(t)

	// The Job opts into gang with minCount=5, so the desired runtime size is 5.
	job := newGangSchedulingJob("scale-job", 5)
	wlName := workloadbuilder.GenerateWorkloadName(job.Name, job.UID)
	tmplName := podGroupTemplateName(job)
	pgName := workloadbuilder.GeneratePodGroupName(wlName, tmplName, job.UID)

	makeWL := func(minCount int32) *schedulingv1beta1.Workload {
		return &schedulingv1beta1.Workload{
			ObjectMeta: metav1.ObjectMeta{
				Name:            wlName,
				Namespace:       job.Namespace,
				UID:             "wl-uid",
				OwnerReferences: []metav1.OwnerReference{*metav1.NewControllerRef(job, controllerKind)},
			},
			Spec: schedulingv1beta1.WorkloadSpec{
				ControllerRef: newWorkloadJobControllerRef(job.Name),
				PodGroupTemplates: []schedulingv1beta1.PodGroupTemplate{{
					Name:             tmplName,
					SchedulingPolicy: schedulingv1beta1.PodGroupSchedulingPolicy{Gang: &schedulingv1beta1.GangSchedulingPolicy{MinCount: minCount}},
				}},
			},
		}
	}
	makePG := func(minCount int32) *schedulingv1beta1.PodGroup {
		return &schedulingv1beta1.PodGroup{
			ObjectMeta: metav1.ObjectMeta{
				Name:            pgName,
				Namespace:       job.Namespace,
				UID:             "pg-uid",
				OwnerReferences: []metav1.OwnerReference{*metav1.NewControllerRef(job, controllerKind)},
			},
			Spec: schedulingv1beta1.PodGroupSpec{
				WorkloadRef:      &schedulingv1beta1.WorkloadReference{WorkloadName: wlName, TemplateName: tmplName},
				SchedulingPolicy: schedulingv1beta1.PodGroupSchedulingPolicy{Gang: &schedulingv1beta1.GangSchedulingPolicy{MinCount: minCount}},
			},
		}
	}

	notControlledWL := makeWL(2)
	notControlledWL.OwnerReferences = nil
	notControlledPG := makePG(2)
	notControlledPG.OwnerReferences = nil

	testCases := map[string]struct {
		job                  *batch.Job
		workload             *schedulingv1beta1.Workload
		podGroup             *schedulingv1beta1.PodGroup
		wantTemplateMinCount int32
		wantPodGroupMinCount int32
	}{
		"controller-owned objects are resized to the Job's minCount": {
			job: job, workload: makeWL(2), podGroup: makePG(2), wantTemplateMinCount: 5, wantPodGroupMinCount: 5,
		},
		"already at desired minCount is left unchanged": {
			job: job, workload: makeWL(5), podGroup: makePG(5), wantTemplateMinCount: 5, wantPodGroupMinCount: 5,
		},
		"objects not controlled by the Job are not resized": {
			job: job, workload: notControlledWL, podGroup: notControlledPG, wantTemplateMinCount: 2, wantPodGroupMinCount: 2,
		},
		"PodGroup follows a Workload not controlled by the Job, not the Job's minCount": {
			job: job, workload: notControlledWL, podGroup: makePG(3), wantTemplateMinCount: 2, wantPodGroupMinCount: 2,
		},
		"Job without a gang policy leaves the Workload alone and syncs the PodGroup to it": {
			job: func() *batch.Job {
				j := job.DeepCopy()
				j.Spec.Scheduling = nil
				return j
			}(),
			workload: makeWL(2), podGroup: makePG(3), wantTemplateMinCount: 2, wantPodGroupMinCount: 2,
		},
	}

	for name, tc := range testCases {
		t.Run(name, func(t *testing.T) {
			clientSet := fake.NewClientset(tc.workload, tc.podGroup)
			jm, sharedInformers := newControllerWithSchedulingInformers(ctx, t, clientSet)
			if err := sharedInformers.Scheduling().V1beta1().Workloads().Informer().GetIndexer().Add(tc.workload); err != nil {
				t.Fatalf("add workload to informer: %v", err)
			}
			if err := sharedInformers.Scheduling().V1beta1().PodGroups().Informer().GetIndexer().Add(tc.podGroup); err != nil {
				t.Fatalf("add podGroup to informer: %v", err)
			}

			if _, err := jm.ensureWorkloadAndPodGroup(ctx, tc.job, nil); err != nil {
				t.Fatalf("unexpected error: %v", err)
			}

			gotWL, err := clientSet.SchedulingV1beta1().Workloads(job.Namespace).Get(ctx, wlName, metav1.GetOptions{})
			if err != nil {
				t.Fatalf("get workload: %v", err)
			}
			if got := gotWL.Spec.PodGroupTemplates[0].SchedulingPolicy.Gang.MinCount; got != tc.wantTemplateMinCount {
				t.Errorf("workload template minCount = %d, want %d", got, tc.wantTemplateMinCount)
			}
			gotPG, err := clientSet.SchedulingV1beta1().PodGroups(job.Namespace).Get(ctx, pgName, metav1.GetOptions{})
			if err != nil {
				t.Fatalf("get podGroup: %v", err)
			}
			if got := gotPG.Spec.SchedulingPolicy.Gang.MinCount; got != tc.wantPodGroupMinCount {
				t.Errorf("podGroup minCount = %d, want %d", got, tc.wantPodGroupMinCount)
			}
		})
	}
}

func TestGetPodGroupTemplateByName(t *testing.T) {
	topLevelWorkload := &schedulingv1beta1.Workload{
		Spec: schedulingv1beta1.WorkloadSpec{
			PodGroupTemplates: []schedulingv1beta1.PodGroupTemplate{
				{
					Name: "leader",
					SchedulingPolicy: schedulingv1beta1.PodGroupSchedulingPolicy{
						Gang: &schedulingv1beta1.GangSchedulingPolicy{MinCount: 1},
					},
				},
				{
					Name: "workers",
					SchedulingPolicy: schedulingv1beta1.PodGroupSchedulingPolicy{
						Gang: &schedulingv1beta1.GangSchedulingPolicy{MinCount: 4},
					},
				},
			},
		},
	}

	singleLevelCompositeWorkload := &schedulingv1beta1.Workload{
		Spec: schedulingv1beta1.WorkloadSpec{
			CompositePodGroupTemplates: []schedulingv1beta1.CompositePodGroupTemplate{
				{
					Name: "root-composite",
					PodGroupTemplates: []schedulingv1beta1.PodGroupTemplate{
						{
							Name: "workers",
							SchedulingPolicy: schedulingv1beta1.PodGroupSchedulingPolicy{
								Gang: &schedulingv1beta1.GangSchedulingPolicy{MinCount: 8},
							},
						},
					},
				},
			},
		},
	}

	mixedCompositeWorkload := &schedulingv1beta1.Workload{
		Spec: schedulingv1beta1.WorkloadSpec{
			CompositePodGroupTemplates: []schedulingv1beta1.CompositePodGroupTemplate{
				{
					Name: "root-composite",
					PodGroupTemplates: []schedulingv1beta1.PodGroupTemplate{
						{
							Name: "direct-leader",
							SchedulingPolicy: schedulingv1beta1.PodGroupSchedulingPolicy{
								Gang: &schedulingv1beta1.GangSchedulingPolicy{MinCount: 1},
							},
						},
						{
							Name: "direct-workers",
							SchedulingPolicy: schedulingv1beta1.PodGroupSchedulingPolicy{
								Gang: &schedulingv1beta1.GangSchedulingPolicy{MinCount: 6},
							},
						},
					},
					CompositePodGroupTemplates: []schedulingv1beta1.CompositePodGroupTemplate{
						{
							Name: "child-composite-a",
							PodGroupTemplates: []schedulingv1beta1.PodGroupTemplate{
								{
									Name: "child-a-workers",
									SchedulingPolicy: schedulingv1beta1.PodGroupSchedulingPolicy{
										Gang: &schedulingv1beta1.GangSchedulingPolicy{MinCount: 3},
									},
								},
							},
						},
						{
							Name: "child-composite-b",
							PodGroupTemplates: []schedulingv1beta1.PodGroupTemplate{
								{
									Name: "child-b-workers",
									SchedulingPolicy: schedulingv1beta1.PodGroupSchedulingPolicy{
										Gang: &schedulingv1beta1.GangSchedulingPolicy{MinCount: 5},
									},
								},
							},
						},
					},
				},
			},
		},
	}

	deepCompositeWorkload := &schedulingv1beta1.Workload{
		Spec: schedulingv1beta1.WorkloadSpec{
			CompositePodGroupTemplates: []schedulingv1beta1.CompositePodGroupTemplate{
				{
					Name: "branch-a",
					CompositePodGroupTemplates: []schedulingv1beta1.CompositePodGroupTemplate{
						{
							Name: "mid-a",
							PodGroupTemplates: []schedulingv1beta1.PodGroupTemplate{
								{
									Name: "leaf-a",
									SchedulingPolicy: schedulingv1beta1.PodGroupSchedulingPolicy{
										Gang: &schedulingv1beta1.GangSchedulingPolicy{MinCount: 2},
									},
								},
							},
						},
					},
				},
				{
					Name: "branch-b",
					CompositePodGroupTemplates: []schedulingv1beta1.CompositePodGroupTemplate{
						{
							Name: "mid-b",
							CompositePodGroupTemplates: []schedulingv1beta1.CompositePodGroupTemplate{
								{
									Name: "inner-b",
									PodGroupTemplates: []schedulingv1beta1.PodGroupTemplate{
										{
											Name: "deep-workers",
											SchedulingPolicy: schedulingv1beta1.PodGroupSchedulingPolicy{
												Gang: &schedulingv1beta1.GangSchedulingPolicy{MinCount: 16},
											},
										},
									},
								},
							},
						},
					},
				},
			},
		},
	}

	testCases := map[string]struct {
		workload          *schedulingv1beta1.Workload
		templateName      string
		compositePodGroup bool
		wantFound         bool
		wantMinCount      int32
	}{
		"top-level template found with CompositePodGroup enabled": {
			workload:          topLevelWorkload,
			templateName:      "workers",
			compositePodGroup: true,
			wantFound:         true,
			wantMinCount:      4,
		},
		"top-level template found with CompositePodGroup disabled": {
			workload:          topLevelWorkload,
			templateName:      "workers",
			compositePodGroup: false,
			wantFound:         true,
			wantMinCount:      4,
		},
		"leaf template in CompositePodGroupTemplate found with gate enabled": {
			workload:          singleLevelCompositeWorkload,
			templateName:      "workers",
			compositePodGroup: true,
			wantFound:         true,
			wantMinCount:      8,
		},
		"leaf template in CompositePodGroupTemplate not found with gate disabled": {
			workload:          singleLevelCompositeWorkload,
			templateName:      "workers",
			compositePodGroup: false,
			wantFound:         false,
		},
		"non-first direct leaf template in CompositePodGroupTemplate found": {
			workload:          mixedCompositeWorkload,
			templateName:      "direct-workers",
			compositePodGroup: true,
			wantFound:         true,
			wantMinCount:      6,
		},
		"leaf template in sibling child CompositePodGroupTemplate found when direct leaves exist": {
			workload:          mixedCompositeWorkload,
			templateName:      "child-b-workers",
			compositePodGroup: true,
			wantFound:         true,
			wantMinCount:      5,
		},
		"deeply nested leaf template found with gate enabled": {
			workload:          deepCompositeWorkload,
			templateName:      "deep-workers",
			compositePodGroup: true,
			wantFound:         true,
			wantMinCount:      16,
		},
		"deeply nested leaf template not found with gate disabled": {
			workload:          deepCompositeWorkload,
			templateName:      "deep-workers",
			compositePodGroup: false,
			wantFound:         false,
		},
		"top-level CompositePodGroupTemplate name is not matched": {
			workload:          deepCompositeWorkload,
			templateName:      "branch-b",
			compositePodGroup: true,
			wantFound:         false,
		},
		"nested CompositePodGroupTemplate name is not matched": {
			workload:          deepCompositeWorkload,
			templateName:      "inner-b",
			compositePodGroup: true,
			wantFound:         false,
		},
		"missing template name in top-level workload": {
			workload:          topLevelWorkload,
			templateName:      "missing",
			compositePodGroup: true,
			wantFound:         false,
		},
		"missing template name in composite workload": {
			workload:          deepCompositeWorkload,
			templateName:      "missing",
			compositePodGroup: true,
			wantFound:         false,
		},
		"empty workload returns nil": {
			workload:          &schedulingv1beta1.Workload{},
			templateName:      "workers",
			compositePodGroup: true,
			wantFound:         false,
		},
	}

	for name, tc := range testCases {
		t.Run(name, func(t *testing.T) {
			if tc.compositePodGroup {
				featuregatetesting.SetFeatureGatesDuringTest(t, feature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
					features.GenericWorkload:                 true,
					features.TopologyAwareWorkloadScheduling: true,
					features.CompositePodGroup:               true,
				})
			} else {
				featuregatetesting.SetFeatureGatesDuringTest(t, feature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
					features.CompositePodGroup: false,
				})
			}

			got := getPodGroupTemplateByName(tc.workload, tc.templateName)
			if !tc.wantFound {
				if got != nil {
					t.Fatalf("getPodGroupTemplateByName(%q) = %+v, want nil", tc.templateName, got)
				}
				return
			}
			if got == nil {
				t.Fatalf("getPodGroupTemplateByName(%q) = nil, want non-nil", tc.templateName)
			}
			if got.Name != tc.templateName {
				t.Errorf("template name = %q, want %q", got.Name, tc.templateName)
			}
			if got.SchedulingPolicy.Gang == nil || got.SchedulingPolicy.Gang.MinCount != tc.wantMinCount {
				t.Errorf("template gang minCount = %+v, want %d", got.SchedulingPolicy.Gang, tc.wantMinCount)
			}
		})
	}
}
