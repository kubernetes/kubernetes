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
	"bytes"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	autoscalingv1 "k8s.io/api/autoscaling/v1"
	autoscalingv2 "k8s.io/api/autoscaling/v2"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	apiresource "k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/cli-runtime/pkg/genericclioptions"
	"k8s.io/cli-runtime/pkg/genericiooptions"
	"k8s.io/cli-runtime/pkg/printers"
	"k8s.io/cli-runtime/pkg/resource"
	k8sfake "k8s.io/client-go/kubernetes/fake"
	"k8s.io/client-go/rest/fake"
	k8stesting "k8s.io/client-go/testing"
	cmdtesting "k8s.io/kubectl/pkg/cmd/testing"
	cmdutil "k8s.io/kubectl/pkg/cmd/util"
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
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			hpa := tc.options.createHorizontalPodAutoscalerV1(tc.refName, tc.mapping)
			assert.Equal(t, tc.expectedHPAV1, hpa)
		})
	}
}

type fakeScaleKindResolver struct{}

func (fakeScaleKindResolver) ScaleForResource(res schema.GroupVersionResource) (schema.GroupVersionKind, error) {
	return schema.GroupVersionKind{Group: "autoscaling", Version: "v1", Kind: "Scale"}, nil
}

func TestAutoscaleRunNamespace(t *testing.T) {
	manifest := `apiVersion: apps/v1
kind: Deployment
metadata:
  name: web
  namespace: prod
spec:
  selector:
    matchLabels:
      app: web
  template:
    metadata:
      labels:
        app: web
    spec:
      containers:
      - name: web
        image: nginx
`
	manifestPath := filepath.Join(t.TempDir(), "deploy.yaml")
	require.NoError(t, os.WriteFile(manifestPath, []byte(manifest), 0600))

	newTestOptions := func(t *testing.T, dryRun cmdutil.DryRunStrategy, fakeClient *k8sfake.Clientset) (*AutoscaleOptions, *cmdtesting.TestFactory, *bytes.Buffer) {
		t.Helper()
		tf := cmdtesting.NewTestFactory().WithNamespace("default")
		codec := unstructured.UnstructuredJSONScheme
		tf.UnstructuredClient = &fake.RESTClient{
			GroupVersion:         schema.GroupVersion{Group: "apps", Version: "v1"},
			NegotiatedSerializer: resource.UnstructuredPlusDefaultContentConfig().NegotiatedSerializer,
			Client: fake.CreateHTTPClient(func(req *http.Request) (*http.Response, error) {
				if req.Method == http.MethodGet && req.URL.Path == "/namespaces/prod/deployments/web" {
					obj := &unstructured.Unstructured{
						Object: map[string]interface{}{
							"apiVersion": "apps/v1",
							"kind":       "Deployment",
							"metadata": map[string]interface{}{
								"name":      "web",
								"namespace": "prod",
							},
						},
					}
					return &http.Response{StatusCode: http.StatusOK, Header: cmdtesting.DefaultHeader(), Body: cmdtesting.ObjBody(codec, obj)}, nil
				}
				return nil, fmt.Errorf("unexpected request: %s %s", req.Method, req.URL.Path)
			}),
		}

		ioStreams, _, outBuf, _ := genericiooptions.NewTestIOStreams()
		printFlags := genericclioptions.NewPrintFlags("autoscaled").WithTypeSetter(scheme.Scheme)
		opts := &AutoscaleOptions{
			FilenameOptions: &resource.FilenameOptions{
				Filenames: []string{manifestPath},
			},
			Max:               5,
			Min:               2,
			CPU:               "80%",
			CPUPercent:        -1,
			IOStreams:         ioStreams,
			PrintFlags:        printFlags,
			Recorder:          genericclioptions.NoopRecorder{},
			builder:           tf.NewBuilder(),
			scaleKindResolver: fakeScaleKindResolver{},
			HPAClientV2:       fakeClient.AutoscalingV2(),
			HPAClientV1:       fakeClient.AutoscalingV1(),
			namespace:         "default",
			enforceNamespace:  false,
			dryRunStrategy:    dryRun,
			ToPrinter: func(operation string) (printers.ResourcePrinter, error) {
				printFlags.NamePrintFlags.Operation = operation
				cmdutil.PrintFlagsWithDryRunStrategy(printFlags, dryRun)
				return printFlags.ToPrinter()
			},
		}
		return opts, tf, outBuf
	}

	t.Run("creates v2 HPA in resource namespace from manifest", func(t *testing.T) {
		fakeClient := k8sfake.NewClientset()
		opts, tf, _ := newTestOptions(t, cmdutil.DryRunNone, fakeClient)
		defer tf.Cleanup()

		require.NoError(t, opts.Run())
		actions := fakeClient.Actions()
		require.Len(t, actions, 1)
		assert.Equal(t, "prod", actions[0].GetNamespace())
	})

	t.Run("falls back to v1 HPA in resource namespace from manifest", func(t *testing.T) {
		fakeClient := k8sfake.NewClientset()
		fakeClient.PrependReactor("create", "horizontalpodautoscalers", func(action k8stesting.Action) (bool, runtime.Object, error) {
			if action.GetResource().Version == "v2" {
				return true, nil, apierrors.NewNotFound(schema.GroupResource{Group: "autoscaling", Resource: "horizontalpodautoscalers"}, "web")
			}
			return false, nil, nil
		})
		opts, tf, _ := newTestOptions(t, cmdutil.DryRunNone, fakeClient)
		defer tf.Cleanup()

		require.NoError(t, opts.Run())
		actions := fakeClient.Actions()
		require.Len(t, actions, 2)
		assert.Equal(t, "prod", actions[0].GetNamespace())
		assert.Equal(t, "prod", actions[1].GetNamespace())
	})

	t.Run("dry-run=client preserves resource namespace from manifest", func(t *testing.T) {
		fakeClient := k8sfake.NewClientset()
		opts, tf, outBuf := newTestOptions(t, cmdutil.DryRunClient, fakeClient)
		defer tf.Cleanup()
		yamlFormat := "yaml"
		opts.PrintFlags.OutputFormat = &yamlFormat

		require.NoError(t, opts.Run())
		assert.Contains(t, outBuf.String(), "namespace: prod")
	})
}
