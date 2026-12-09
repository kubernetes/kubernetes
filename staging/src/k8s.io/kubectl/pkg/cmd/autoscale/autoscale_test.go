/*
Copyright 2024 The Kubernetes Authors.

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

package autoscale

import (
	"errors"
	"fmt"
	"net/http"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	appsv1 "k8s.io/api/apps/v1"
	autoscalingv1 "k8s.io/api/autoscaling/v1"
	autoscalingv2 "k8s.io/api/autoscaling/v2"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/meta"
	apiresource "k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/cli-runtime/pkg/genericiooptions"
	"k8s.io/cli-runtime/pkg/printers"
	"k8s.io/cli-runtime/pkg/resource"
	kubernetesfake "k8s.io/client-go/kubernetes/fake"
	restfake "k8s.io/client-go/rest/fake"
	clienttesting "k8s.io/client-go/testing"
	cmdtesting "k8s.io/kubectl/pkg/cmd/testing"
	"k8s.io/kubectl/pkg/scheme"
	"k8s.io/utils/ptr"
)

type validateTestCase struct {
	name          string
	options       *AutoscaleOptions
	expectedError error
}

func TestAutoscaleValidate(t *testing.T) {
	tests := []validateTestCase{
		{
			name: "valid options",
			options: &AutoscaleOptions{
				Max: 10,
				Min: 1,
			},
			expectedError: nil,
		},
		{
			name: "max less than 1",
			options: &AutoscaleOptions{
				Max: 0,
				Min: 1,
			},
			expectedError: fmt.Errorf("--max=MAXPODS is required and must be at least 1, max: 0"),
		},
		{
			name: "min greater than max",
			options: &AutoscaleOptions{
				Max: 1,
				Min: 2,
			},
			expectedError: fmt.Errorf("--max=MAXPODS must be larger or equal to --min=MINPODS, max: 1, min: 2"),
		},
		{
			name: "zero min replicas",
			options: &AutoscaleOptions{
				Max: 5,
				Min: 0,
			},
			expectedError: nil,
		},
		{
			name: "negative min replicas",
			options: &AutoscaleOptions{
				Max: 5,
				Min: -2,
			},
			expectedError: nil,
		},
		{
			name: "CPUPercent appears with CPU",
			options: &AutoscaleOptions{
				Max:        5,
				Min:        0,
				CPU:        "800",
				CPUPercent: 20,
			},
			expectedError: fmt.Errorf("--cpu-percent and --cpu are mutually exclusive"),
		},
		{
			name: "CPUPercent default (-1) with CPU",
			options: &AutoscaleOptions{
				Max:        5,
				Min:        0,
				CPU:        "800",
				CPUPercent: -1,
			},
			expectedError: nil,
		},
		{
			name: "valid CPU percentage",
			options: &AutoscaleOptions{
				Max: 5,
				CPU: "70%",
			},
			expectedError: nil,
		},
		{
			name: "valid CPU numeric without unit",
			options: &AutoscaleOptions{
				Max: 5,
				CPU: "500",
			},
			expectedError: nil,
		},
		{
			name: "valid CPU with unit",
			options: &AutoscaleOptions{
				Max: 5,
				CPU: "500m",
			},
			expectedError: nil,
		},
		{
			name: "invalid CPU value (non-numeric)",
			options: &AutoscaleOptions{
				Max: 5,
				CPU: "abc",
			},
			expectedError: fmt.Errorf("invalid resource cpu value: abc"),
		},
		{
			name: "invalid CPU value (malformed unit)",
			options: &AutoscaleOptions{
				Max: 5,
				CPU: "500xyz",
			},
			expectedError: fmt.Errorf("invalid resource cpu value: 500xyz"),
		},
		{
			name: "valid memory percentage",
			options: &AutoscaleOptions{
				Max:    5,
				Memory: "60%",
			},
			expectedError: nil,
		},
		{
			name: "valid memory numeric without unit",
			options: &AutoscaleOptions{
				Max:    5,
				Memory: "512",
			},
			expectedError: nil,
		},
		{
			name: "valid memory with unit",
			options: &AutoscaleOptions{
				Max:    5,
				Memory: "512Mi",
			},
			expectedError: nil,
		},
		{
			name: "invalid memory value (non-numeric)",
			options: &AutoscaleOptions{
				Max:    5,
				Memory: "xyz",
			},
			expectedError: fmt.Errorf("invalid resource memory value: xyz"),
		},
		{
			name: "invalid memory value (MiB unit)",
			options: &AutoscaleOptions{
				Max:    5,
				Memory: "512MiB",
			},
			expectedError: fmt.Errorf("invalid resource memory value: 512MiB"),
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			errorGot := tc.options.Validate()
			if errorGot != nil {
				assert.Equal(t, tc.expectedError.Error(), errorGot.Error())
			}
		})
	}
}

type createHorizontalPodAutoscalerTestCase struct {
	name          string
	options       *AutoscaleOptions
	refName       string
	mapping       *meta.RESTMapping
	expectedHPAV2 *autoscalingv2.HorizontalPodAutoscaler
	expectedHPAV1 *autoscalingv1.HorizontalPodAutoscaler
}

func TestCreateHorizontalPodAutoscalerV2(t *testing.T) {
	cpu500m := apiresource.MustParse("500m")
	mem512Mi := apiresource.MustParse("512Mi")
	cpu2000m := apiresource.MustParse("2000m")
	mem3Gi := apiresource.MustParse("3Gi")
	tests := []createHorizontalPodAutoscalerTestCase{
		{
			name: "create with all options",
			options: &AutoscaleOptions{
				Name:       "custom-name",
				Max:        10,
				Min:        2,
				CPUPercent: 80,
			},
			refName: "deployment-1",
			mapping: &meta.RESTMapping{
				GroupVersionKind: schema.GroupVersionKind{
					Group:   "apps",
					Version: "v1",
					Kind:    "Deployment",
				},
			},
			expectedHPAV2: &autoscalingv2.HorizontalPodAutoscaler{
				ObjectMeta: metav1.ObjectMeta{
					Name: "custom-name",
				},
				Spec: autoscalingv2.HorizontalPodAutoscalerSpec{
					ScaleTargetRef: autoscalingv2.CrossVersionObjectReference{
						APIVersion: "apps/v1",
						Kind:       "Deployment",
						Name:       "deployment-1",
					},
					MinReplicas: ptr.To(int32(2)),
					MaxReplicas: int32(10),
					Metrics: []autoscalingv2.MetricSpec{
						// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#MetricSpec
						{
							Type: autoscalingv2.ResourceMetricSourceType,
							Resource: &autoscalingv2.ResourceMetricSource{
								// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#ResourceMetricSource
								Name: corev1.ResourceCPU,
								Target: autoscalingv2.MetricTarget{
									// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#MetricTarget
									Type:               autoscalingv2.UtilizationMetricType,
									AverageUtilization: ptr.To(int32(80)),
								},
							},
						},
					},
				},
			},
		},
		{
			name: "create without min replicas",
			options: &AutoscaleOptions{
				Name:       "custom-name-2",
				Max:        10,
				Min:        -1,
				CPUPercent: 80,
			},
			refName: "deployment-2",
			mapping: &meta.RESTMapping{
				GroupVersionKind: schema.GroupVersionKind{
					Group:   "apps",
					Version: "v1",
					Kind:    "Deployment",
				},
			},
			expectedHPAV2: &autoscalingv2.HorizontalPodAutoscaler{
				ObjectMeta: metav1.ObjectMeta{
					Name: "custom-name-2",
				},
				Spec: autoscalingv2.HorizontalPodAutoscalerSpec{
					ScaleTargetRef: autoscalingv2.CrossVersionObjectReference{
						APIVersion: "apps/v1",
						Kind:       "Deployment",
						Name:       "deployment-2",
					},
					MinReplicas: nil,
					MaxReplicas: int32(10),
					Metrics: []autoscalingv2.MetricSpec{
						// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#MetricSpec
						{
							Type: autoscalingv2.ResourceMetricSourceType,
							Resource: &autoscalingv2.ResourceMetricSource{
								// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#ResourceMetricSource
								Name: corev1.ResourceCPU,
								Target: autoscalingv2.MetricTarget{
									// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#MetricTarget
									Type:               autoscalingv2.UtilizationMetricType,
									AverageUtilization: ptr.To(int32(80)),
								},
							},
						},
					},
				},
			},
		},
		{
			name: "create without max replicas",
			options: &AutoscaleOptions{
				Name:       "custom-name-3",
				Max:        -1,
				Min:        2,
				CPUPercent: 80,
			},
			refName: "deployment-3",
			mapping: &meta.RESTMapping{
				GroupVersionKind: schema.GroupVersionKind{
					Group:   "apps",
					Version: "v1",
					Kind:    "Deployment",
				},
			},
			expectedHPAV2: &autoscalingv2.HorizontalPodAutoscaler{
				ObjectMeta: metav1.ObjectMeta{
					Name: "custom-name-3",
				},
				Spec: autoscalingv2.HorizontalPodAutoscalerSpec{
					ScaleTargetRef: autoscalingv2.CrossVersionObjectReference{
						APIVersion: "apps/v1",
						Kind:       "Deployment",
						Name:       "deployment-3",
					},
					MinReplicas: ptr.To(int32(2)),
					MaxReplicas: int32(-1),
					Metrics: []autoscalingv2.MetricSpec{
						// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#MetricSpec
						{
							Type: autoscalingv2.ResourceMetricSourceType,
							Resource: &autoscalingv2.ResourceMetricSource{
								// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#ResourceMetricSource
								Name: corev1.ResourceCPU,
								Target: autoscalingv2.MetricTarget{
									// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#MetricTarget
									Type:               autoscalingv2.UtilizationMetricType,
									AverageUtilization: ptr.To(int32(80)),
								},
							},
						},
					},
				},
			},
		},
		{
			name: "create without cpu utilization",
			options: &AutoscaleOptions{
				Name:       "custom-name-4",
				Max:        10,
				Min:        2,
				CPUPercent: -1,
			},
			refName: "deployment-4",
			mapping: &meta.RESTMapping{
				GroupVersionKind: schema.GroupVersionKind{
					Group:   "apps",
					Version: "v1",
					Kind:    "Deployment",
				},
			},
			expectedHPAV2: &autoscalingv2.HorizontalPodAutoscaler{
				ObjectMeta: metav1.ObjectMeta{
					Name: "custom-name-4",
				},
				Spec: autoscalingv2.HorizontalPodAutoscalerSpec{
					ScaleTargetRef: autoscalingv2.CrossVersionObjectReference{
						APIVersion: "apps/v1",
						Kind:       "Deployment",
						Name:       "deployment-4",
					},
					MinReplicas: ptr.To(int32(2)),
					MaxReplicas: int32(10),
				},
			},
		},
		{
			name: "create with replicaset reference",
			options: &AutoscaleOptions{
				Name:       "replicaset-hpa",
				Max:        5,
				Min:        1,
				CPUPercent: 70,
			},
			refName: "frontend",
			mapping: &meta.RESTMapping{
				GroupVersionKind: schema.GroupVersionKind{
					Group:   "apps",
					Version: "v1",
					Kind:    "ReplicaSet",
				},
			},
			expectedHPAV2: &autoscalingv2.HorizontalPodAutoscaler{
				ObjectMeta: metav1.ObjectMeta{
					Name: "replicaset-hpa",
				},
				Spec: autoscalingv2.HorizontalPodAutoscalerSpec{
					ScaleTargetRef: autoscalingv2.CrossVersionObjectReference{
						APIVersion: "apps/v1",
						Kind:       "ReplicaSet",
						Name:       "frontend",
					},
					MinReplicas: ptr.To(int32(1)),
					MaxReplicas: int32(5),
					Metrics: []autoscalingv2.MetricSpec{
						// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#MetricSpec
						{
							Type: autoscalingv2.ResourceMetricSourceType,
							Resource: &autoscalingv2.ResourceMetricSource{
								// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#ResourceMetricSource
								Name: corev1.ResourceCPU,
								Target: autoscalingv2.MetricTarget{
									// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#MetricTarget
									Type:               autoscalingv2.UtilizationMetricType,
									AverageUtilization: ptr.To(int32(70)),
								},
							},
						},
					},
				},
			},
		},
		{
			name: "create with statefulset reference",
			options: &AutoscaleOptions{
				Name:       "statefulset-hpa",
				Max:        8,
				Min:        2,
				CPUPercent: 60,
			},
			refName: "web",
			mapping: &meta.RESTMapping{
				GroupVersionKind: schema.GroupVersionKind{
					Group:   "apps",
					Version: "v1",
					Kind:    "StatefulSet",
				},
			},
			expectedHPAV2: &autoscalingv2.HorizontalPodAutoscaler{
				ObjectMeta: metav1.ObjectMeta{
					Name: "statefulset-hpa",
				},
				Spec: autoscalingv2.HorizontalPodAutoscalerSpec{
					ScaleTargetRef: autoscalingv2.CrossVersionObjectReference{
						APIVersion: "apps/v1",
						Kind:       "StatefulSet",
						Name:       "web",
					},
					MinReplicas: ptr.To(int32(2)),
					MaxReplicas: int32(8),
					Metrics: []autoscalingv2.MetricSpec{
						// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#MetricSpec
						{
							Type: autoscalingv2.ResourceMetricSourceType,
							Resource: &autoscalingv2.ResourceMetricSource{
								// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#ResourceMetricSource
								Name: corev1.ResourceCPU,
								Target: autoscalingv2.MetricTarget{
									// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#MetricTarget
									Type:               autoscalingv2.UtilizationMetricType,
									AverageUtilization: ptr.To(int32(60)),
								},
							},
						},
					},
				},
			},
		},
		{
			name: "create with memory(use %) options",
			options: &AutoscaleOptions{
				Name:   "custom-name",
				Max:    10,
				Min:    2,
				Memory: "50%",
			},
			refName: "deployment-1",
			mapping: &meta.RESTMapping{
				GroupVersionKind: schema.GroupVersionKind{
					Group:   "apps",
					Version: "v1",
					Kind:    "Deployment",
				},
			},
			expectedHPAV2: &autoscalingv2.HorizontalPodAutoscaler{
				ObjectMeta: metav1.ObjectMeta{
					Name: "custom-name",
				},
				Spec: autoscalingv2.HorizontalPodAutoscalerSpec{
					ScaleTargetRef: autoscalingv2.CrossVersionObjectReference{
						APIVersion: "apps/v1",
						Kind:       "Deployment",
						Name:       "deployment-1",
					},
					MinReplicas: ptr.To(int32(2)),
					MaxReplicas: int32(10),
					Metrics: []autoscalingv2.MetricSpec{
						// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#MetricSpec
						{
							Type: autoscalingv2.ResourceMetricSourceType,
							Resource: &autoscalingv2.ResourceMetricSource{
								// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#ResourceMetricSource
								Name: corev1.ResourceMemory,
								Target: autoscalingv2.MetricTarget{
									// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#MetricTarget
									Type:               autoscalingv2.UtilizationMetricType,
									AverageUtilization: ptr.To(int32(50)),
								},
							},
						},
					},
				},
			},
		},
		{
			name: "create with both cpu(use %) and memory(use %) options",
			options: &AutoscaleOptions{
				Name:   "custom-name",
				Max:    10,
				Min:    2,
				CPU:    "70%",
				Memory: "50%",
			},
			refName: "deployment-1",
			mapping: &meta.RESTMapping{
				GroupVersionKind: schema.GroupVersionKind{
					Group:   "apps",
					Version: "v1",
					Kind:    "Deployment",
				},
			},
			expectedHPAV2: &autoscalingv2.HorizontalPodAutoscaler{
				ObjectMeta: metav1.ObjectMeta{
					Name: "custom-name",
				},
				Spec: autoscalingv2.HorizontalPodAutoscalerSpec{
					ScaleTargetRef: autoscalingv2.CrossVersionObjectReference{
						APIVersion: "apps/v1",
						Kind:       "Deployment",
						Name:       "deployment-1",
					},
					MinReplicas: ptr.To(int32(2)),
					MaxReplicas: int32(10),
					Metrics: []autoscalingv2.MetricSpec{
						// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#MetricSpec
						{
							Type: autoscalingv2.ResourceMetricSourceType,
							Resource: &autoscalingv2.ResourceMetricSource{
								// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#ResourceMetricSource
								Name: corev1.ResourceCPU,
								Target: autoscalingv2.MetricTarget{
									// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#MetricTarget
									Type:               autoscalingv2.UtilizationMetricType,
									AverageUtilization: ptr.To(int32(70)),
								},
							},
						},
						{
							Type: autoscalingv2.ResourceMetricSourceType,
							Resource: &autoscalingv2.ResourceMetricSource{
								// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#ResourceMetricSource
								Name: corev1.ResourceMemory,
								Target: autoscalingv2.MetricTarget{
									// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#MetricTarget
									Type:               autoscalingv2.UtilizationMetricType,
									AverageUtilization: ptr.To(int32(50)),
								},
							},
						},
					},
				},
			},
		},
		{
			name: "create with both cpu(use m unit) and memory(use %) options",
			options: &AutoscaleOptions{
				Name:   "custom-name",
				Max:    10,
				Min:    2,
				CPU:    "500m",
				Memory: "50%",
			},
			refName: "deployment-1",
			mapping: &meta.RESTMapping{
				GroupVersionKind: schema.GroupVersionKind{
					Group:   "apps",
					Version: "v1",
					Kind:    "Deployment",
				},
			},
			expectedHPAV2: &autoscalingv2.HorizontalPodAutoscaler{
				ObjectMeta: metav1.ObjectMeta{
					Name: "custom-name",
				},
				Spec: autoscalingv2.HorizontalPodAutoscalerSpec{
					ScaleTargetRef: autoscalingv2.CrossVersionObjectReference{
						APIVersion: "apps/v1",
						Kind:       "Deployment",
						Name:       "deployment-1",
					},
					MinReplicas: ptr.To(int32(2)),
					MaxReplicas: int32(10),
					Metrics: []autoscalingv2.MetricSpec{
						// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#MetricSpec
						{
							Type: autoscalingv2.ResourceMetricSourceType,
							Resource: &autoscalingv2.ResourceMetricSource{
								// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#ResourceMetricSource
								Name: corev1.ResourceCPU,
								Target: autoscalingv2.MetricTarget{
									// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#MetricTarget
									Type:         autoscalingv2.AverageValueMetricType,
									AverageValue: &cpu500m,
								},
							},
						},
						{
							Type: autoscalingv2.ResourceMetricSourceType,
							Resource: &autoscalingv2.ResourceMetricSource{
								// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#ResourceMetricSource
								Name: corev1.ResourceMemory,
								Target: autoscalingv2.MetricTarget{
									// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#MetricTarget
									Type:               autoscalingv2.UtilizationMetricType,
									AverageUtilization: ptr.To(int32(50)),
								},
							},
						},
					},
				},
			},
		},
		{
			name: "create with both cpu(no use unit) and memory(use %) options",
			options: &AutoscaleOptions{
				Name:   "custom-name",
				Max:    10,
				Min:    2,
				CPU:    "500",
				Memory: "50%",
			},
			refName: "deployment-1",
			mapping: &meta.RESTMapping{
				GroupVersionKind: schema.GroupVersionKind{
					Group:   "apps",
					Version: "v1",
					Kind:    "Deployment",
				},
			},
			expectedHPAV2: &autoscalingv2.HorizontalPodAutoscaler{
				ObjectMeta: metav1.ObjectMeta{
					Name: "custom-name",
				},
				Spec: autoscalingv2.HorizontalPodAutoscalerSpec{
					ScaleTargetRef: autoscalingv2.CrossVersionObjectReference{
						APIVersion: "apps/v1",
						Kind:       "Deployment",
						Name:       "deployment-1",
					},
					MinReplicas: ptr.To(int32(2)),
					MaxReplicas: int32(10),
					Metrics: []autoscalingv2.MetricSpec{
						// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#MetricSpec
						{
							Type: autoscalingv2.ResourceMetricSourceType,
							Resource: &autoscalingv2.ResourceMetricSource{
								// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#ResourceMetricSource
								Name: corev1.ResourceCPU,
								Target: autoscalingv2.MetricTarget{
									// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#MetricTarget
									Type:         autoscalingv2.AverageValueMetricType,
									AverageValue: &cpu500m,
								},
							},
						},
						{
							Type: autoscalingv2.ResourceMetricSourceType,
							Resource: &autoscalingv2.ResourceMetricSource{
								// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#ResourceMetricSource
								Name: corev1.ResourceMemory,
								Target: autoscalingv2.MetricTarget{
									// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#MetricTarget
									Type:               autoscalingv2.UtilizationMetricType,
									AverageUtilization: ptr.To(int32(50)),
								},
							},
						},
					},
				},
			},
		},
		{
			name: "create with memory(no use unit) options",
			options: &AutoscaleOptions{
				Name:   "custom-name",
				Max:    10,
				Min:    2,
				Memory: "512",
			},
			refName: "deployment-1",
			mapping: &meta.RESTMapping{
				GroupVersionKind: schema.GroupVersionKind{
					Group:   "apps",
					Version: "v1",
					Kind:    "Deployment",
				},
			},
			expectedHPAV2: &autoscalingv2.HorizontalPodAutoscaler{
				ObjectMeta: metav1.ObjectMeta{
					Name: "custom-name",
				},
				Spec: autoscalingv2.HorizontalPodAutoscalerSpec{
					ScaleTargetRef: autoscalingv2.CrossVersionObjectReference{
						APIVersion: "apps/v1",
						Kind:       "Deployment",
						Name:       "deployment-1",
					},
					MinReplicas: ptr.To(int32(2)),
					MaxReplicas: int32(10),
					Metrics: []autoscalingv2.MetricSpec{
						{
							Type: autoscalingv2.ResourceMetricSourceType,
							Resource: &autoscalingv2.ResourceMetricSource{
								// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#ResourceMetricSource
								Name: corev1.ResourceMemory,
								Target: autoscalingv2.MetricTarget{
									// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#MetricTarget
									Type:         autoscalingv2.AverageValueMetricType,
									AverageValue: &mem512Mi,
								},
							},
						},
					},
				},
			},
		},
		{
			name: "create with cpu(no use unit) and memory(no use unit) options",
			options: &AutoscaleOptions{
				Name:   "custom-name",
				Max:    10,
				Min:    2,
				CPU:    "500",
				Memory: "512",
			},
			refName: "deployment-1",
			mapping: &meta.RESTMapping{
				GroupVersionKind: schema.GroupVersionKind{
					Group:   "apps",
					Version: "v1",
					Kind:    "Deployment",
				},
			},
			expectedHPAV2: &autoscalingv2.HorizontalPodAutoscaler{
				ObjectMeta: metav1.ObjectMeta{
					Name: "custom-name",
				},
				Spec: autoscalingv2.HorizontalPodAutoscalerSpec{
					ScaleTargetRef: autoscalingv2.CrossVersionObjectReference{
						APIVersion: "apps/v1",
						Kind:       "Deployment",
						Name:       "deployment-1",
					},
					MinReplicas: ptr.To(int32(2)),
					MaxReplicas: int32(10),
					Metrics: []autoscalingv2.MetricSpec{
						// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#MetricSpec
						{
							Type: autoscalingv2.ResourceMetricSourceType,
							Resource: &autoscalingv2.ResourceMetricSource{
								// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#ResourceMetricSource
								Name: corev1.ResourceCPU,
								Target: autoscalingv2.MetricTarget{
									// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#MetricTarget
									Type:         autoscalingv2.AverageValueMetricType,
									AverageValue: &cpu500m,
								},
							},
						},
						{
							Type: autoscalingv2.ResourceMetricSourceType,
							Resource: &autoscalingv2.ResourceMetricSource{
								// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#ResourceMetricSource
								Name: corev1.ResourceMemory,
								Target: autoscalingv2.MetricTarget{
									// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#MetricTarget
									Type:         autoscalingv2.AverageValueMetricType,
									AverageValue: &mem512Mi,
								},
							},
						},
					},
				},
			},
		},
		{
			name: "create with both cpu(use m unit) and memory(use Gi unit) options",
			options: &AutoscaleOptions{
				Name:   "custom-name",
				Max:    10,
				Min:    2,
				CPU:    "2000m",
				Memory: "3Gi",
			},
			refName: "deployment-1",
			mapping: &meta.RESTMapping{
				GroupVersionKind: schema.GroupVersionKind{
					Group:   "apps",
					Version: "v1",
					Kind:    "Deployment",
				},
			},
			expectedHPAV2: &autoscalingv2.HorizontalPodAutoscaler{
				ObjectMeta: metav1.ObjectMeta{
					Name: "custom-name",
				},
				Spec: autoscalingv2.HorizontalPodAutoscalerSpec{
					ScaleTargetRef: autoscalingv2.CrossVersionObjectReference{
						APIVersion: "apps/v1",
						Kind:       "Deployment",
						Name:       "deployment-1",
					},
					MinReplicas: ptr.To(int32(2)),
					MaxReplicas: int32(10),
					Metrics: []autoscalingv2.MetricSpec{
						// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#MetricSpec
						{
							Type: autoscalingv2.ResourceMetricSourceType,
							Resource: &autoscalingv2.ResourceMetricSource{
								// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#ResourceMetricSource
								Name: corev1.ResourceCPU,
								Target: autoscalingv2.MetricTarget{
									// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#MetricTarget
									Type:         autoscalingv2.AverageValueMetricType,
									AverageValue: &cpu2000m,
								},
							},
						},
						{
							Type: autoscalingv2.ResourceMetricSourceType,
							Resource: &autoscalingv2.ResourceMetricSource{
								// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#ResourceMetricSource
								Name: corev1.ResourceMemory,
								Target: autoscalingv2.MetricTarget{
									// Reference: https://pkg.go.dev/k8s.io/api/autoscaling/v2#MetricTarget
									Type:         autoscalingv2.AverageValueMetricType,
									AverageValue: &mem3Gi,
								},
							},
						},
					},
				},
			},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			hpa, _ := tc.options.createHorizontalPodAutoscalerV2(tc.refName, tc.mapping)
			assert.Equal(t, tc.expectedHPAV2, hpa)
		})
	}
}

func TestCreateHorizontalPodAutoscalerV1(t *testing.T) {
	tests := []createHorizontalPodAutoscalerTestCase{
		{
			name: "create with all options",
			options: &AutoscaleOptions{
				Name:       "custom-name",
				Max:        10,
				Min:        2,
				CPUPercent: 80,
			},
			refName: "deployment-1",
			mapping: &meta.RESTMapping{
				GroupVersionKind: schema.GroupVersionKind{
					Group:   "apps",
					Version: "v1",
					Kind:    "Deployment",
				},
			},
			expectedHPAV1: &autoscalingv1.HorizontalPodAutoscaler{
				ObjectMeta: metav1.ObjectMeta{
					Name: "custom-name",
				},
				Spec: autoscalingv1.HorizontalPodAutoscalerSpec{
					ScaleTargetRef: autoscalingv1.CrossVersionObjectReference{
						APIVersion: "apps/v1",
						Kind:       "Deployment",
						Name:       "deployment-1",
					},
					MinReplicas:                    ptr.To(int32(2)),
					MaxReplicas:                    int32(10),
					TargetCPUUtilizationPercentage: ptr.To(int32(80)),
				},
			},
		},
		{
			name: "create without min replicas",
			options: &AutoscaleOptions{
				Name:       "custom-name-2",
				Max:        10,
				Min:        -1,
				CPUPercent: 80,
			},
			refName: "deployment-2",
			mapping: &meta.RESTMapping{
				GroupVersionKind: schema.GroupVersionKind{
					Group:   "apps",
					Version: "v1",
					Kind:    "Deployment",
				},
			},
			expectedHPAV1: &autoscalingv1.HorizontalPodAutoscaler{
				ObjectMeta: metav1.ObjectMeta{
					Name: "custom-name-2",
				},
				Spec: autoscalingv1.HorizontalPodAutoscalerSpec{
					ScaleTargetRef: autoscalingv1.CrossVersionObjectReference{
						APIVersion: "apps/v1",
						Kind:       "Deployment",
						Name:       "deployment-2",
					},
					MinReplicas:                    nil,
					MaxReplicas:                    int32(10),
					TargetCPUUtilizationPercentage: ptr.To(int32(80)),
				},
			},
		},
		{
			name: "create without max replicas",
			options: &AutoscaleOptions{
				Name:       "custom-name-3",
				Max:        -1,
				Min:        2,
				CPUPercent: 80,
			},
			refName: "deployment-3",
			mapping: &meta.RESTMapping{
				GroupVersionKind: schema.GroupVersionKind{
					Group:   "apps",
					Version: "v1",
					Kind:    "Deployment",
				},
			},
			expectedHPAV1: &autoscalingv1.HorizontalPodAutoscaler{
				ObjectMeta: metav1.ObjectMeta{
					Name: "custom-name-3",
				},
				Spec: autoscalingv1.HorizontalPodAutoscalerSpec{
					ScaleTargetRef: autoscalingv1.CrossVersionObjectReference{
						APIVersion: "apps/v1",
						Kind:       "Deployment",
						Name:       "deployment-3",
					},
					MinReplicas:                    ptr.To(int32(2)),
					MaxReplicas:                    int32(-1),
					TargetCPUUtilizationPercentage: ptr.To(int32(80)),
				},
			},
		},
		{
			name: "create without cpu utilization",
			options: &AutoscaleOptions{
				Name:       "custom-name-4",
				Max:        10,
				Min:        2,
				CPUPercent: -1,
			},
			refName: "deployment-4",
			mapping: &meta.RESTMapping{
				GroupVersionKind: schema.GroupVersionKind{
					Group:   "apps",
					Version: "v1",
					Kind:    "Deployment",
				},
			},
			expectedHPAV1: &autoscalingv1.HorizontalPodAutoscaler{
				ObjectMeta: metav1.ObjectMeta{
					Name: "custom-name-4",
				},
				Spec: autoscalingv1.HorizontalPodAutoscalerSpec{
					ScaleTargetRef: autoscalingv1.CrossVersionObjectReference{
						APIVersion: "apps/v1",
						Kind:       "Deployment",
						Name:       "deployment-4",
					},
					MinReplicas: ptr.To(int32(2)),
					MaxReplicas: int32(10),
				},
			},
		},
		{
			name: "create with replicaset reference",
			options: &AutoscaleOptions{
				Name:       "replicaset-hpa",
				Max:        5,
				Min:        1,
				CPUPercent: 70,
			},
			refName: "frontend",
			mapping: &meta.RESTMapping{
				GroupVersionKind: schema.GroupVersionKind{
					Group:   "apps",
					Version: "v1",
					Kind:    "ReplicaSet",
				},
			},
			expectedHPAV1: &autoscalingv1.HorizontalPodAutoscaler{
				ObjectMeta: metav1.ObjectMeta{
					Name: "replicaset-hpa",
				},
				Spec: autoscalingv1.HorizontalPodAutoscalerSpec{
					ScaleTargetRef: autoscalingv1.CrossVersionObjectReference{
						APIVersion: "apps/v1",
						Kind:       "ReplicaSet",
						Name:       "frontend",
					},
					MinReplicas:                    ptr.To(int32(1)),
					MaxReplicas:                    int32(5),
					TargetCPUUtilizationPercentage: ptr.To(int32(70)),
				},
			},
		},
		{
			name: "create with statefulset reference",
			options: &AutoscaleOptions{
				Name:       "statefulset-hpa",
				Max:        8,
				Min:        2,
				CPUPercent: 60,
			},
			refName: "web",
			mapping: &meta.RESTMapping{
				GroupVersionKind: schema.GroupVersionKind{
					Group:   "apps",
					Version: "v1",
					Kind:    "StatefulSet",
				},
			},
			expectedHPAV1: &autoscalingv1.HorizontalPodAutoscaler{
				ObjectMeta: metav1.ObjectMeta{
					Name: "statefulset-hpa",
				},
				Spec: autoscalingv1.HorizontalPodAutoscalerSpec{
					ScaleTargetRef: autoscalingv1.CrossVersionObjectReference{
						APIVersion: "apps/v1",
						Kind:       "StatefulSet",
						Name:       "web",
					},
					MinReplicas:                    ptr.To(int32(2)),
					MaxReplicas:                    int32(8),
					TargetCPUUtilizationPercentage: ptr.To(int32(60)),
				},
			},
		},
		{
			name: "create with cpu utilization",
			options: &AutoscaleOptions{
				Name:       "cpu-utilization-hpa",
				Max:        5,
				Min:        1,
				CPUPercent: -1,
				CPU:        "70%",
			},
			refName: "deployment-1",
			mapping: &meta.RESTMapping{
				GroupVersionKind: schema.GroupVersionKind{
					Group:   "apps",
					Version: "v1",
					Kind:    "Deployment",
				},
			},
			expectedHPAV1: &autoscalingv1.HorizontalPodAutoscaler{
				ObjectMeta: metav1.ObjectMeta{
					Name: "cpu-utilization-hpa",
				},
				Spec: autoscalingv1.HorizontalPodAutoscalerSpec{
					ScaleTargetRef: autoscalingv1.CrossVersionObjectReference{
						APIVersion: "apps/v1",
						Kind:       "Deployment",
						Name:       "deployment-1",
					},
					MinReplicas:                    ptr.To(int32(1)),
					MaxReplicas:                    int32(5),
					TargetCPUUtilizationPercentage: ptr.To(int32(70)),
				},
			},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			hpa := tc.options.createHorizontalPodAutoscalerV1(tc.refName, tc.mapping)
			assert.Equal(t, tc.expectedHPAV1, hpa)
		})
	}
}

func TestCanCreateHPAV1(t *testing.T) {
	tests := []struct {
		name     string
		options  *AutoscaleOptions
		expected bool
	}{
		{
			name:     "no metric targets",
			options:  &AutoscaleOptions{CPUPercent: -1},
			expected: true,
		},
		{
			name:     "cpu-percent only",
			options:  &AutoscaleOptions{CPUPercent: 80},
			expected: true,
		},
		{
			name:     "cpu as utilization",
			options:  &AutoscaleOptions{CPUPercent: -1, CPU: "70%"},
			expected: true,
		},
		{
			name:     "cpu as quantity",
			options:  &AutoscaleOptions{CPUPercent: -1, CPU: "500m"},
			expected: false,
		},
		{
			name:     "cpu as bare number",
			options:  &AutoscaleOptions{CPUPercent: -1, CPU: "500"},
			expected: false,
		},
		{
			name:     "memory only",
			options:  &AutoscaleOptions{CPUPercent: -1, Memory: "200Mi"},
			expected: false,
		},
		{
			name:     "cpu-percent and memory",
			options:  &AutoscaleOptions{CPUPercent: 80, Memory: "60%"},
			expected: false,
		},
		{
			name:     "cpu utilization and memory",
			options:  &AutoscaleOptions{CPUPercent: -1, CPU: "70%", Memory: "60%"},
			expected: false,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.expected, tc.options.canCreateHPAV1())
		})
	}
}

type testScaleKindResolver struct{}

func (testScaleKindResolver) ScaleForResource(schema.GroupVersionResource) (schema.GroupVersionKind, error) {
	return schema.GroupVersionKind{Group: "autoscaling", Version: "v1", Kind: "Scale"}, nil
}

func newRunTestOptions(t *testing.T, v2Error error) (*AutoscaleOptions, *kubernetesfake.Clientset) {
	t.Helper()
	tf := cmdtesting.NewTestFactory().WithNamespace("test")
	t.Cleanup(tf.Cleanup)
	codec := scheme.Codecs.LegacyCodec(scheme.Scheme.PrioritizedVersionsAllGroups()...)
	tf.UnstructuredClient = &restfake.RESTClient{
		NegotiatedSerializer: resource.UnstructuredPlusDefaultContentConfig().NegotiatedSerializer,
		Client: restfake.CreateHTTPClient(func(req *http.Request) (*http.Response, error) {
			require.Equal(t, http.MethodGet, req.Method)
			require.Equal(t, "/namespaces/test/deployments/example", req.URL.Path)
			deployment := &appsv1.Deployment{ObjectMeta: metav1.ObjectMeta{Name: "example", Namespace: "test"}}
			return &http.Response{StatusCode: http.StatusOK, Header: cmdtesting.DefaultHeader(), Body: cmdtesting.ObjBody(codec, deployment)}, nil
		}),
	}

	client := kubernetesfake.NewClientset()
	client.PrependReactor("create", "horizontalpodautoscalers", func(action clienttesting.Action) (bool, runtime.Object, error) {
		if action.GetResource().Version == "v2" {
			return true, nil, v2Error
		}
		return false, nil, nil
	})
	streams, _, _, _ := genericiooptions.NewTestIOStreams()
	options := NewAutoscaleOptions(streams)
	options.builder = tf.NewBuilder()
	options.args = []string{"deployment", "example"}
	options.namespace = "test"
	options.scaleKindResolver = testScaleKindResolver{}
	options.HPAClientV1 = client.AutoscalingV1()
	options.HPAClientV2 = client.AutoscalingV2()
	options.Max = 5
	options.CPUPercent = -1
	options.ToPrinter = func(operation string) (printers.ResourcePrinter, error) {
		options.PrintFlags.NamePrintFlags.Operation = operation
		return options.PrintFlags.ToPrinter()
	}
	return options, client
}

func TestRunIncompatibleV1Fallback(t *testing.T) {
	tests := []struct {
		name   string
		cpu    string
		memory string
	}{
		{name: "cpu quantity", cpu: "500m"},
		{name: "memory target", memory: "200Mi"},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			v2Error := errors.New("v2 creation failed")
			options, client := newRunTestOptions(t, v2Error)
			options.CPU = tc.cpu
			options.Memory = tc.memory

			err := options.Run()
			require.ErrorIs(t, err, v2Error)
			require.ErrorContains(t, err, "cannot fall back to autoscaling/v1 with the requested configuration")
			require.ErrorContains(t, err, v2Error.Error())
			actions := client.Actions()
			require.Len(t, actions, 1)
			assert.Equal(t, "v2", actions[0].GetResource().Version)
		})
	}
}

func TestRunV1Fallback(t *testing.T) {
	tests := []struct {
		name       string
		cpu        string
		cpuPercent int32
		wantTarget *int32
	}{
		{name: "default target", cpuPercent: -1},
		{name: "cpu-percent target", cpuPercent: 80, wantTarget: ptr.To(int32(80))},
		{name: "cpu utilization target", cpu: "70%", cpuPercent: -1, wantTarget: ptr.To(int32(70))},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			options, client := newRunTestOptions(t, errors.New("v2 creation failed"))
			options.CPU = tc.cpu
			options.CPUPercent = tc.cpuPercent

			require.NoError(t, options.Run())
			actions := client.Actions()
			require.Len(t, actions, 2)
			assert.Equal(t, "v2", actions[0].GetResource().Version)
			assert.Equal(t, "v1", actions[1].GetResource().Version)
			create, ok := actions[1].(clienttesting.CreateAction)
			require.True(t, ok)
			hpa, ok := create.GetObject().(*autoscalingv1.HorizontalPodAutoscaler)
			require.True(t, ok)
			assert.Equal(t, "example", hpa.Spec.ScaleTargetRef.Name)
			assert.Equal(t, int32(5), hpa.Spec.MaxReplicas)
			assert.Equal(t, tc.wantTarget, hpa.Spec.TargetCPUUtilizationPercentage)
		})
	}
}
