/*
Copyright 2018 The Kubernetes Authors.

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

package create

import (
	"strings"
	"testing"

	batchv1 "k8s.io/api/batch/v1"
	corev1 "k8s.io/api/core/v1"
	apiequality "k8s.io/apimachinery/pkg/api/equality"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/cli-runtime/pkg/genericiooptions"
	restclient "k8s.io/client-go/rest"
	cmdtesting "k8s.io/kubectl/pkg/cmd/testing"
)

func TestCreateCronJob(t *testing.T) {
	cronjobName := "test-job"
	tests := map[string]struct {
		image    string
		command  []string
		schedule string
		restart  string
		expected *batchv1.CronJob
	}{
		"just image and OnFailure restart policy": {
			image:    "busybox",
			schedule: "0/5 * * * ?",
			restart:  "OnFailure",
			expected: &batchv1.CronJob{
				TypeMeta: metav1.TypeMeta{APIVersion: batchv1.SchemeGroupVersion.String(), Kind: "CronJob"},
				ObjectMeta: metav1.ObjectMeta{
					Name: cronjobName,
				},
				Spec: batchv1.CronJobSpec{
					Schedule: "0/5 * * * ?",
					JobTemplate: batchv1.JobTemplateSpec{
						ObjectMeta: metav1.ObjectMeta{
							Name: cronjobName,
						},
						Spec: batchv1.JobSpec{
							Template: corev1.PodTemplateSpec{
								Spec: corev1.PodSpec{
									Containers: []corev1.Container{
										{
											Name:  cronjobName,
											Image: "busybox",
										},
									},
									RestartPolicy: corev1.RestartPolicyOnFailure,
								},
							},
						},
					},
				},
			},
		},
		"image, command , schedule and Never restart policy": {
			image:    "busybox",
			command:  []string{"date"},
			schedule: "0/5 * * * ?",
			restart:  "Never",
			expected: &batchv1.CronJob{
				TypeMeta: metav1.TypeMeta{APIVersion: batchv1.SchemeGroupVersion.String(), Kind: "CronJob"},
				ObjectMeta: metav1.ObjectMeta{
					Name: cronjobName,
				},
				Spec: batchv1.CronJobSpec{
					Schedule: "0/5 * * * ?",
					JobTemplate: batchv1.JobTemplateSpec{
						ObjectMeta: metav1.ObjectMeta{
							Name: cronjobName,
						},
						Spec: batchv1.JobSpec{
							Template: corev1.PodTemplateSpec{
								Spec: corev1.PodSpec{
									Containers: []corev1.Container{
										{
											Name:    cronjobName,
											Image:   "busybox",
											Command: []string{"date"},
										},
									},
									RestartPolicy: corev1.RestartPolicyNever,
								},
							},
						},
					},
				},
			},
		},
	}

	for name, tc := range tests {
		t.Run(name, func(t *testing.T) {
			o := &CreateCronJobOptions{
				Name:     cronjobName,
				Image:    tc.image,
				Command:  tc.command,
				Schedule: tc.schedule,
				Restart:  tc.restart,
			}
			cronjob := o.createCronJob()
			if !apiequality.Semantic.DeepEqual(cronjob, tc.expected) {
				t.Errorf("expected:\n%#v\ngot:\n%#v", tc.expected, cronjob)
			}
		})
	}
}

func TestCreateCronJobCompleteRejectsEmptyRequiredValues(t *testing.T) {
	tests := []struct {
		name     string
		image    string
		schedule string
		wantFlag string
	}{
		{name: "empty image", schedule: "0/5 * * * ?", wantFlag: "--image"},
		{name: "empty schedule", image: "busybox", wantFlag: "--schedule"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tf := cmdtesting.NewTestFactory().WithNamespace("test")
			t.Cleanup(tf.Cleanup)
			tf.ClientConfigVal = &restclient.Config{}

			streams, _, _, _ := genericiooptions.NewTestIOStreams()
			cmd := NewCmdCreateCronJob(tf, streams)
			if err := cmd.ParseFlags([]string{"--image=" + tt.image, "--schedule=" + tt.schedule, "--dry-run=client", "test-job"}); err != nil {
				t.Fatal(err)
			}
			opts := NewCreateCronJobOptions(streams)
			opts.Image = tt.image
			opts.Schedule = tt.schedule

			err := opts.Complete(tf, cmd, cmd.Flags().Args())
			if err == nil || !strings.Contains(err.Error(), tt.wantFlag) {
				t.Fatalf("expected an error about %s, got %v", tt.wantFlag, err)
			}
		})
	}
}
