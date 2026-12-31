/*
Copyright 2016 The Kubernetes Authors.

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

package podautoscaler

import (
	"context"
	"fmt"
	"math"
	"testing"
	"time"

	autoscalingv2 "k8s.io/api/autoscaling/v2"
	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/meta/testrestmapper"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/apimachinery/pkg/util/version"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/client-go/informers"
	"k8s.io/client-go/kubernetes/fake"
	core "k8s.io/client-go/testing"
	"k8s.io/client-go/tools/cache"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	"k8s.io/ktesting"
	"k8s.io/kubernetes/pkg/api/legacyscheme"
	"k8s.io/kubernetes/pkg/controller"
	metricsclient "k8s.io/kubernetes/pkg/controller/podautoscaler/metrics"
	"k8s.io/kubernetes/pkg/features"
	cmapi "k8s.io/metrics/pkg/apis/custom_metrics/v1beta2"
	emapi "k8s.io/metrics/pkg/apis/external_metrics/v1beta1"
	metricsapi "k8s.io/metrics/pkg/apis/metrics/v1beta1"
	metricsfake "k8s.io/metrics/pkg/client/clientset/versioned/fake"
	cmfake "k8s.io/metrics/pkg/client/custom_metrics/fake"
	emfake "k8s.io/metrics/pkg/client/external_metrics/fake"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const (
	testNamespace       = "test-namespace"
	podNamePrefix       = "test-pod"
	numContainersPerPod = 2
)

// testDeploymentRef is the default object reference
var testDeploymentRef = &autoscalingv2.CrossVersionObjectReference{
	Kind:       "Deployment",
	APIVersion: "apps/v1",
	Name:       "some-deployment",
}

var testExternalSelector = &metav1.LabelSelector{MatchLabels: map[string]string{"label": "value"}}

// cpuResource describes the per-container CPU requests and the pod-level metric
// levels that shape the fake pod/metrics clients for resource-based tests.
type cpuResource struct {
	// requests is the per-pod CPU request. len(requests) is the number of pods.
	requests []resource.Quantity
	// levels[i][j] is the usage of container j in pod i. Out-of-range values
	// simulate pods with missing metrics.
	levels [][]int64
	// podNames, if non-empty, overrides the pod name returned by the fake
	// metrics client for index i.
	podNames []string
}

// customMetric describes how the fake custom - or external-metrics client should
// respond in metric-based tests.
type customMetric struct {
	name string
	// levels are the values returned by the metrics client, one per pod
	// (or one per external-metric sample).
	levels []int64
	// singleObject is required for object and objectPerPod metric tests.
	singleObject *autoscalingv2.CrossVersionObjectReference
	// selector is required for external and externalPerPod metric tests.
	selector *metav1.LabelSelector
}

// calcScenario is a pure input bundle: it describes what pods exist, what
// metrics they report, and what readiness/phase they are in.
type calcScenario struct {
	currentReplicas int32

	// Exactly one of resource or metric is set.
	resource *cpuResource
	metric   *customMetric

	// container, if set, scopes GetResourceReplicas to a specific container.
	container string

	// timestamp used by the fake metrics clients for all returned samples.
	timestamp time.Time

	// Per-pod state. When non-nil, each slice must be at least currentReplicas
	// long (or longer if the fixture is also describing failed/deleted pods
	// that aren't counted in currentReplicas).
	podReadiness []v1.ConditionStatus
	// podResources and podStatusResources set pod.spec.resources and
	// pod.status.resources (pod-level, spec vs. actuated) respectively.
	podResources       []v1.ResourceRequirements
	podStatusResources []v1.ResourceRequirements
	// podContainerStatusResources sets status.resources on every container status
	// of the pod (the actuated container-level resources).
	podContainerStatusResources []v1.ResourceRequirements
	// podResizeInfeasible marks every pod with PodResizePending=Infeasible.
	podResizeInfeasible  bool
	podStartTime         []metav1.Time
	podPhase             []v1.PodPhase
	podDeletionTimestamp []bool
}

// cpuRequests returns n identical CPU resource quantities parsed from val.
func cpuRequests(n int, val string) []resource.Quantity {
	requests := make([]resource.Quantity, n)
	for i := range requests {
		requests[i] = resource.MustParse(val)
	}
	return requests
}

// makePodMetricLevels returns a [pod][container]int64 where every container in
// pod i reports the same usage containerMetric[i].
func makePodMetricLevels(containerMetric ...int64) [][]int64 {
	metrics := make([][]int64, len(containerMetric))
	for i := range containerMetric {
		metrics[i] = make([]int64, numContainersPerPod)
		for j := range numContainersPerPod {
			metrics[i][j] = containerMetric[i]
		}
	}
	return metrics
}

func assertMetricReplicas(t *testing.T, wantReplicas int32, wantUsage int64, wantTimestamp time.Time, wantErr error,
	gotReplicas int32, gotUsage int64, gotTimestamp time.Time, gotErr error) {
	t.Helper()
	if wantErr != nil {
		require.Error(t, gotErr, "there should be an error calculating the replica count")
		assert.ErrorContains(t, gotErr, wantErr.Error(), "error message should contain expected text")
		return
	}
	require.NoError(t, gotErr, "there should not have been an error calculating the replica count")
	assert.Equal(t, wantReplicas, gotReplicas, "replicas should be as expected")
	assert.Equal(t, wantUsage, gotUsage, "usage should be as expected")
	assert.True(t, wantTimestamp.Equal(gotTimestamp), "timestamp should be as expected")
}

// replicaCalcSetup holds a ReplicaCalculator and the fake clients it uses.
// Tests call methods on .calc and check the result.
type replicaCalcSetup struct {
	calc       *ReplicaCalculator
	ctx        context.Context
	selector   labels.Selector
	namespace  string
	tolerances Tolerances
}

// resourceCase bundles a single input fixture with expected outputs for the resource-based replica tests.
type resourceCase struct {
	name    string
	fixture calcScenario

	targetUtilization   int32
	expectedReplicas    int32
	expectedUtilization int32
	expectedRawValue    int64
	expectedError       error

	// tolerances, if non-nil, overrides the default setup tolerances.
	tolerances *Tolerances

	// enableInPlaceResizeGates turns on PodLevelResources and InPlacePodLevelResourcesVerticalScaling for the case.
	enableInPlaceResizeGates bool
}

// metricCase bundles a single input fixture with expected outputs for pod-metric-based, object-metric-based, and external-metric-based replica tests.
type metricCase struct {
	name    string
	fixture calcScenario

	targetUsage      int64
	expectedReplicas int32
	expectedUsage    int64
	expectedError    error

	// tolerances, if non-nil, overrides the default setup tolerances.
	tolerances *Tolerances
}

// perPodMetricCase bundles a single input fixture with expected outputs for object-per-pod-metric-based and external-per-pod-metric-based replica tests.
type perPodMetricCase struct {
	name    string
	fixture calcScenario

	perPodTargetUsage int64
	expectedReplicas  int32
	expectedUsage     int64
	expectedError     error

	// tolerances, if non-nil, overrides the default setup tolerances.
	tolerances *Tolerances
}

// newReplicaCalcSetup creates fake pod, metrics, custom-metrics, and
// external-metrics clients and adds them to ReplicaCalculator within replicaCalcSetup.
func newReplicaCalcSetup(t *testing.T, f *calcScenario) *replicaCalcSetup {
	t.Helper()

	tCtx := ktesting.Init(t)

	podClient := newFakePodClient(f)
	metricsClient := metricsclient.NewRESTMetricsClient(
		newFakeResourceMetricsClient(f).MetricsV1beta1(),
		newFakeCustomMetricsClient(t, f),
		newFakeExternalMetricsClient(t, f),
	)

	informerFactory := informers.NewSharedInformerFactory(podClient, controller.NoResyncPeriodFunc())
	informer := informerFactory.Core().V1().Pods()

	calc := NewReplicaCalculator(metricsClient, informer.Lister(),
		defaultTestingCPUInitializationPeriod, defaultTestingDelayOfInitialReadinessStatus)

	informerFactory.StartWithContext(tCtx)

	syncCtx, cancel := context.WithTimeout(tCtx, 10*time.Second)
	defer cancel()
	if !cache.WaitForNamedCacheSyncWithContext(syncCtx, informer.Informer().HasSynced) {
		tCtx.Fatal("Failed to sync informer cache within the 10s timeout")
	}

	selector, err := metav1.LabelSelectorAsSelector(&metav1.LabelSelector{
		MatchLabels: map[string]string{"name": podNamePrefix},
	})
	require.NoError(t, err, "test pod label selector should parse")

	return &replicaCalcSetup{
		calc:       calc,
		ctx:        tCtx,
		selector:   selector,
		namespace:  testNamespace,
		tolerances: Tolerances{defaultTestingTolerance, defaultTestingTolerance},
	}
}

// newFakePodClient returns a fake Kubernetes clientset that lists pods.
func newFakePodClient(f *calcScenario) *fake.Clientset {
	fakeClient := &fake.Clientset{}
	fakeClient.AddReactor("list", "pods", func(action core.Action) (handled bool, ret runtime.Object, err error) {
		obj := &v1.PodList{}
		podsCount := int(f.currentReplicas)
		// Terminal pods aren't included in currentReplicas.
		if f.podPhase != nil && len(f.podPhase) > podsCount {
			podsCount = len(f.podPhase)
		}
		for i := 0; i < podsCount; i++ {
			obj.Items = append(obj.Items, buildFakePod(f, i))
		}
		return true, obj, nil
	})
	return fakeClient
}

// buildFakePod build a fake pod based on calcScenario's pod index.
func buildFakePod(f *calcScenario, i int) v1.Pod {
	podReadiness := v1.ConditionTrue
	if f.podReadiness != nil && i < len(f.podReadiness) {
		podReadiness = f.podReadiness[i]
	}
	var podStartTime metav1.Time
	if f.podStartTime != nil {
		podStartTime = f.podStartTime[i]
	}
	podPhase := v1.PodRunning
	if f.podPhase != nil {
		podPhase = f.podPhase[i]
	}
	deleted := f.podDeletionTimestamp != nil && f.podDeletionTimestamp[i]

	pod := v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      fmt.Sprintf("%s-%d", podNamePrefix, i),
			Namespace: testNamespace,
			Labels:    map[string]string{"name": podNamePrefix},
		},
		Status: v1.PodStatus{
			Phase:     podPhase,
			StartTime: &podStartTime,
			Conditions: []v1.PodCondition{
				{Type: v1.PodReady, Status: podReadiness},
			},
		},
		Spec: v1.PodSpec{
			Containers: []v1.Container{{Name: "container1"}, {Name: "container2"}},
		},
	}
	if deleted {
		pod.DeletionTimestamp = &metav1.Time{Time: time.Now()}
	}
	if i < len(f.podResources) {
		pod.Spec.Resources = &f.podResources[i]
	}
	if i < len(f.podStatusResources) {
		pod.Status.Resources = &f.podStatusResources[i]
	}
	if f.podResizeInfeasible {
		pod.Status.Conditions = append(pod.Status.Conditions, v1.PodCondition{
			Type:   v1.PodResizePending,
			Status: v1.ConditionTrue,
			Reason: v1.PodReasonInfeasible,
		})
	}
	if i < len(f.podContainerStatusResources) {
		for _, c := range pod.Spec.Containers {
			pod.Status.ContainerStatuses = append(pod.Status.ContainerStatuses, v1.ContainerStatus{
				Name:      c.Name,
				Resources: &f.podContainerStatusResources[i],
			})
		}
	}
	if f.resource != nil && i < len(f.resource.requests) {
		req := v1.ResourceRequirements{
			Requests: v1.ResourceList{v1.ResourceCPU: f.resource.requests[i]},
		}
		pod.Spec.Containers[0].Resources = req
		pod.Spec.Containers[1].Resources = req
	}
	return pod
}

// newFakeResourceMetricsClient returns a fake metrics.k8s.io client.
func newFakeResourceMetricsClient(f *calcScenario) *metricsfake.Clientset {
	fakeMetricsClient := &metricsfake.Clientset{}
	fakeMetricsClient.AddReactor("list", "pods", func(action core.Action) (handled bool, ret runtime.Object, err error) {
		if f.resource == nil {
			return true, nil, fmt.Errorf("no pod resource metrics specified in test client")
		}
		metrics := &metricsapi.PodMetricsList{}
		for i, resValue := range f.resource.levels {
			podName := fmt.Sprintf("%s-%d", podNamePrefix, i)
			if len(f.resource.podNames) > i {
				podName = f.resource.podNames[i]
			}
			// The list reactor does label-selector filtering for us, so the
			// returned pod metrics must match the selector.
			podMetric := metricsapi.PodMetrics{
				ObjectMeta: metav1.ObjectMeta{
					Name:      podName,
					Namespace: testNamespace,
					Labels:    map[string]string{"name": podNamePrefix},
				},
				Timestamp:  metav1.Time{Time: f.timestamp},
				Window:     metav1.Duration{Duration: time.Minute},
				Containers: make([]metricsapi.ContainerMetrics, numContainersPerPod),
			}
			for j, m := range resValue {
				podMetric.Containers[j] = metricsapi.ContainerMetrics{
					Name: fmt.Sprintf("container%v", j+1),
					Usage: v1.ResourceList{
						v1.ResourceCPU: *resource.NewMilliQuantity(m, resource.DecimalSI),
					},
				}
			}
			metrics.Items = append(metrics.Items, podMetric)
		}
		return true, metrics, nil
	})
	return fakeMetricsClient
}

// newFakeCustomMetricsClient returns a fake custom-metrics client.
func newFakeCustomMetricsClient(t *testing.T, f *calcScenario) *cmfake.FakeCustomMetricsClient {
	fakeCMClient := &cmfake.FakeCustomMetricsClient{}
	fakeCMClient.AddReactor("get", "*", func(action core.Action) (handled bool, ret runtime.Object, err error) {
		getForAction, wasGetFor := action.(cmfake.GetForAction)
		if !wasGetFor {
			return true, nil, fmt.Errorf("expected a get-for action, got %v instead", action)
		}
		if f.metric == nil {
			return true, nil, fmt.Errorf("no custom metrics specified in test client")
		}
		assert.Equal(t, f.metric.name, getForAction.GetMetricName(), "the metric requested should have matched the one specified")

		if getForAction.GetName() == "*" {
			// Multiple-pod query.
			assert.Equal(t, "pods", getForAction.GetResource().Resource, "the type of object that we requested multiple metrics for should have been pods")
			metrics := cmapi.MetricValueList{}
			for i, level := range f.metric.levels {
				metrics.Items = append(metrics.Items, cmapi.MetricValue{
					DescribedObject: v1.ObjectReference{
						Kind:      "Pod",
						Name:      fmt.Sprintf("%s-%d", podNamePrefix, i),
						Namespace: testNamespace,
					},
					Timestamp: metav1.Time{Time: f.timestamp},
					Metric:    cmapi.MetricIdentifier{Name: f.metric.name},
					Value:     *resource.NewMilliQuantity(level, resource.DecimalSI),
				})
			}
			return true, &metrics, nil
		}

		// Single-object query.
		name := getForAction.GetName()
		assert.NotNil(t, f.metric.singleObject, "should have only requested a single-object metric when calling GetObjectMetricReplicas")
		mapper := testrestmapper.TestOnlyStaticRESTMapper(legacyscheme.Scheme)
		gk := schema.FromAPIVersionAndKind(f.metric.singleObject.APIVersion, f.metric.singleObject.Kind).GroupKind()
		mapping, err := mapper.RESTMapping(gk)
		if err != nil {
			return true, nil, fmt.Errorf("unable to get mapping for %s: %w", gk.String(), err)
		}
		assert.Equal(t, mapping.Resource.GroupResource().String(), getForAction.GetResource().Resource, "should have requested metrics for the resource matching the GroupKind passed in")
		assert.Equal(t, f.metric.singleObject.Name, name, "should have requested metrics for the object matching the name passed in")

		return true, &cmapi.MetricValueList{
			Items: []cmapi.MetricValue{{
				DescribedObject: v1.ObjectReference{
					Kind:       f.metric.singleObject.Kind,
					APIVersion: f.metric.singleObject.APIVersion,
					Name:       name,
				},
				Timestamp: metav1.Time{Time: f.timestamp},
				Metric:    cmapi.MetricIdentifier{Name: f.metric.name},
				Value:     *resource.NewMilliQuantity(f.metric.levels[0], resource.DecimalSI),
			}},
		}, nil
	})
	return fakeCMClient
}

// newFakeExternalMetricsClient returns a fake external-metrics client.
func newFakeExternalMetricsClient(t *testing.T, f *calcScenario) *emfake.FakeExternalMetricsClient {
	fakeEMClient := &emfake.FakeExternalMetricsClient{}
	fakeEMClient.AddReactor("list", "*", func(action core.Action) (handled bool, ret runtime.Object, err error) {
		listAction, wasList := action.(core.ListAction)
		if !wasList {
			return true, nil, fmt.Errorf("expected a list-for action, got %v instead", action)
		}
		if f.metric == nil {
			return true, nil, fmt.Errorf("no external metrics specified in test client")
		}
		assert.Equal(t, f.metric.name, listAction.GetResource().Resource, "the metric requested should have matched the one specified")

		selector, err := metav1.LabelSelectorAsSelector(f.metric.selector)
		if err != nil {
			return true, nil, fmt.Errorf("failed to convert label selector specified in test client")
		}
		assert.Equal(t, selector, listAction.GetListRestrictions().Labels, "the metric selector should have matched the one specified")

		metrics := emapi.ExternalMetricValueList{}
		for _, level := range f.metric.levels {
			metrics.Items = append(metrics.Items, emapi.ExternalMetricValue{
				Timestamp:  metav1.Time{Time: f.timestamp},
				MetricName: f.metric.name,
				Value:      *resource.NewMilliQuantity(level, resource.DecimalSI),
			})
		}
		return true, &metrics, nil
	})
	return fakeEMClient
}

// assertResourceReplicas checks the result of GetResourceReplicas against
// expected values (or expected error) and verifies the metric timestamp.
func assertResourceReplicas(t *testing.T, wantReplicas int32, wantUtilization int32, wantRawValue int64, wantTimestamp time.Time, wantErr error,
	gotReplicas int32, gotUtilization int32, gotRawValue int64, gotTimestamp time.Time, gotErr error) {
	t.Helper()
	if wantErr != nil {
		require.Error(t, gotErr, "there should be an error calculating the replica count")
		assert.ErrorContains(t, gotErr, wantErr.Error(), "error message should contain expected text")
		return
	}
	require.NoError(t, gotErr, "there should not have been an error calculating the replica count")
	assert.Equal(t, wantReplicas, gotReplicas, "replicas should be as expected")
	assert.Equal(t, wantUtilization, gotUtilization, "utilization should be as expected")
	assert.Equal(t, wantRawValue, gotRawValue, "raw value should be as expected")
	assert.True(t, wantTimestamp.Equal(gotTimestamp), "timestamp should be as expected")
}

// TestReplicaCalcResourceScale covers scale-up, scale-down, and no-scale scenarios for GetResourceReplicas.
func TestReplicaCalcResourceScale(t *testing.T) {
	testCases := []resourceCase{
		{
			name: "scale up",
			fixture: calcScenario{
				currentReplicas: 3,
				resource: &cpuResource{
					requests: cpuRequests(3, "1.0"),
					levels:   makePodMetricLevels(300, 500, 700),
				},
			},
			targetUtilization:   30,
			expectedReplicas:    5,
			expectedUtilization: 50,
			expectedRawValue:    numContainersPerPod * 500,
		},
		{
			name: "scale up: container metric",
			fixture: calcScenario{
				currentReplicas: 3,
				container:       "container2",
				resource: &cpuResource{
					requests: cpuRequests(3, "1.0"),
					levels:   [][]int64{{1000, 300}, {1000, 500}, {1000, 700}},
				},
			},
			targetUtilization:   30,
			expectedReplicas:    5,
			expectedUtilization: 50,
			expectedRawValue:    500,
		},
		{
			name: "scale up: unready pod scales less",
			fixture: calcScenario{
				currentReplicas: 3,
				podReadiness:    []v1.ConditionStatus{v1.ConditionFalse, v1.ConditionTrue, v1.ConditionTrue},
				resource: &cpuResource{
					requests: cpuRequests(3, "1.0"),
					levels:   makePodMetricLevels(300, 500, 700),
				},
			},
			targetUtilization:   30,
			expectedReplicas:    4,
			expectedUtilization: 60,
			expectedRawValue:    numContainersPerPod * 600,
		},
		{
			name: "scale up: replica count overflow saturates to MaxInt32",
			fixture: calcScenario{
				currentReplicas: 3,
				resource: &cpuResource{
					requests: cpuRequests(3, "1.0"),
					levels:   makePodMetricLevels(15_000_000_000, 15_000_000_000, 15_000_000_000),
				},
			},
			targetUtilization:   1,
			expectedReplicas:    math.MaxInt32,
			expectedUtilization: 1_500_000_000,
			expectedRawValue:    numContainersPerPod * 15_000_000_000,
		},
		{
			name: "scale up: replica count overflow with unready pod saturates to MaxInt32",
			fixture: calcScenario{
				currentReplicas: 3,
				podReadiness:    []v1.ConditionStatus{v1.ConditionFalse, v1.ConditionTrue, v1.ConditionTrue},
				resource: &cpuResource{
					requests: cpuRequests(3, "1.0"),
					levels:   makePodMetricLevels(15_000_000_000, 15_000_000_000, 15_000_000_000),
				},
			},
			targetUtilization:   1,
			expectedReplicas:    math.MaxInt32,
			expectedUtilization: 1_500_000_000,
			expectedRawValue:    numContainersPerPod * 15_000_000_000,
		},
		{
			name: "scale up: hot-CPU container scales less",
			fixture: calcScenario{
				currentReplicas: 3,
				podStartTime:    []metav1.Time{timeNow(), time3MinsAgo(), time3MinsAgo()},
				container:       "container2",
				resource: &cpuResource{
					requests: cpuRequests(3, "1.0"),
					levels:   [][]int64{{0, 300}, {0, 500}, {0, 700}},
				},
			},
			targetUtilization:   30,
			expectedReplicas:    4,
			expectedUtilization: 60,
			expectedRawValue:    600,
		},
		{
			name: "scale up: hot-CPU pod scales less",
			fixture: calcScenario{
				currentReplicas: 3,
				podStartTime:    []metav1.Time{timeNow(), time3MinsAgo(), time3MinsAgo()},
				resource: &cpuResource{
					requests: cpuRequests(3, "1.0"),
					levels:   makePodMetricLevels(300, 500, 700),
				},
			},
			targetUtilization:   30,
			expectedReplicas:    4,
			expectedUtilization: 60,
			expectedRawValue:    numContainersPerPod * 600,
		},
		{
			name: "no scale: unready pods ignored",
			fixture: calcScenario{
				currentReplicas: 3,
				podReadiness:    []v1.ConditionStatus{v1.ConditionTrue, v1.ConditionFalse, v1.ConditionFalse},
				resource: &cpuResource{
					requests: cpuRequests(3, "1.0"),
					levels:   makePodMetricLevels(400, 500, 700),
				},
			},
			targetUtilization:   30,
			expectedReplicas:    3,
			expectedUtilization: 40,
			expectedRawValue:    numContainersPerPod * 400,
		},
		{
			name: "no scale: hot-CPU pods ignored",
			fixture: calcScenario{
				currentReplicas: 3,
				podReadiness:    []v1.ConditionStatus{v1.ConditionTrue, v1.ConditionFalse, v1.ConditionFalse},
				podStartTime:    []metav1.Time{time3MinsAgo(), timeNow(), timeNow()},
				resource: &cpuResource{
					requests: cpuRequests(3, "1.0"),
					levels:   makePodMetricLevels(400, 500, 700),
				},
			},
			targetUtilization:   30,
			expectedReplicas:    3,
			expectedUtilization: 40,
			expectedRawValue:    numContainersPerPod * 400,
		},
		{
			name: "scale up: failed pods ignored",
			fixture: calcScenario{
				currentReplicas: 2,
				podReadiness:    []v1.ConditionStatus{v1.ConditionTrue, v1.ConditionTrue, v1.ConditionFalse, v1.ConditionFalse},
				podPhase:        []v1.PodPhase{v1.PodRunning, v1.PodRunning, v1.PodFailed, v1.PodFailed},
				resource: &cpuResource{
					requests: cpuRequests(4, "1.0"),
					levels:   makePodMetricLevels(500, 700),
				},
			},
			targetUtilization:   30,
			expectedReplicas:    4,
			expectedUtilization: 60,
			expectedRawValue:    numContainersPerPod * 600,
		},
		{
			name: "scale up: failed pods ignored with missing container metric",
			fixture: calcScenario{
				currentReplicas: 2,
				podReadiness:    []v1.ConditionStatus{v1.ConditionTrue, v1.ConditionTrue, v1.ConditionFalse, v1.ConditionFalse},
				podPhase:        []v1.PodPhase{v1.PodRunning, v1.PodRunning, v1.PodFailed, v1.PodFailed},
				container:       "container2",
				resource: &cpuResource{
					requests: cpuRequests(4, "1.0"),
					levels:   [][]int64{{1000, 500}, {9000, 700}, {1000}, {9000}},
				},
			},
			targetUtilization:   30,
			expectedReplicas:    4,
			expectedUtilization: 60,
			expectedRawValue:    600,
		},
		{
			name: "scale up: container metrics with failed pods ignored",
			fixture: calcScenario{
				currentReplicas: 2,
				podReadiness:    []v1.ConditionStatus{v1.ConditionTrue, v1.ConditionTrue, v1.ConditionFalse, v1.ConditionFalse},
				podPhase:        []v1.PodPhase{v1.PodRunning, v1.PodRunning, v1.PodFailed, v1.PodFailed},
				container:       "container2",
				resource: &cpuResource{
					requests: cpuRequests(4, "1.0"),
					levels:   [][]int64{{1000, 500}, {9000, 700}},
				},
			},
			targetUtilization:   30,
			expectedReplicas:    4,
			expectedUtilization: 60,
			expectedRawValue:    600,
		},
		{
			name: "scale up: succeeded pods ignored",
			fixture: calcScenario{
				currentReplicas: 2,
				podReadiness:    []v1.ConditionStatus{v1.ConditionTrue, v1.ConditionTrue, v1.ConditionFalse, v1.ConditionFalse},
				podPhase:        []v1.PodPhase{v1.PodRunning, v1.PodRunning, v1.PodSucceeded, v1.PodSucceeded},
				resource: &cpuResource{
					requests: cpuRequests(4, "1.0"),
					levels:   makePodMetricLevels(500, 700),
				},
			},
			targetUtilization:   30,
			expectedReplicas:    4,
			expectedUtilization: 60,
			expectedRawValue:    numContainersPerPod * 600,
		},
		{
			name: "scale up: container metric with succeeded pods ignored",
			fixture: calcScenario{
				currentReplicas: 2,
				podReadiness:    []v1.ConditionStatus{v1.ConditionTrue, v1.ConditionTrue, v1.ConditionFalse, v1.ConditionFalse},
				podPhase:        []v1.PodPhase{v1.PodRunning, v1.PodRunning, v1.PodSucceeded, v1.PodSucceeded},
				container:       "container2",
				resource: &cpuResource{
					requests: cpuRequests(4, "1.0"),
					levels:   [][]int64{{1000, 500}, {9000, 700}},
				},
			},
			targetUtilization:   30,
			expectedReplicas:    4,
			expectedUtilization: 60,
			expectedRawValue:    600,
		},
		{
			name: "scale up: pods being deleted are ignored",
			fixture: calcScenario{
				currentReplicas:      2,
				podReadiness:         []v1.ConditionStatus{v1.ConditionTrue, v1.ConditionTrue, v1.ConditionFalse, v1.ConditionFalse},
				podPhase:             []v1.PodPhase{v1.PodRunning, v1.PodRunning, v1.PodRunning, v1.PodRunning},
				podDeletionTimestamp: []bool{false, false, true, true},
				resource: &cpuResource{
					requests: cpuRequests(4, "1.0"),
					levels:   makePodMetricLevels(500, 700),
				},
			},
			targetUtilization:   30,
			expectedReplicas:    4,
			expectedUtilization: 60,
			expectedRawValue:    numContainersPerPod * 600,
		},
		{
			name: "scale up: container metrics with pods being deleted ignored",
			fixture: calcScenario{
				currentReplicas:      2,
				podReadiness:         []v1.ConditionStatus{v1.ConditionTrue, v1.ConditionTrue, v1.ConditionFalse, v1.ConditionFalse},
				podPhase:             []v1.PodPhase{v1.PodRunning, v1.PodRunning, v1.PodRunning, v1.PodRunning},
				podDeletionTimestamp: []bool{false, false, true, true},
				container:            "container1",
				resource: &cpuResource{
					requests: cpuRequests(4, "1.0"),
					levels:   makePodMetricLevels(500, 700), // TODO: This test is broken and works only because of missing metrics.
				},
			},
			targetUtilization:   30,
			expectedReplicas:    4,
			expectedUtilization: 60,
			expectedRawValue:    600,
		},
		{
			name: "scale down",
			fixture: calcScenario{
				currentReplicas: 5,
				resource: &cpuResource{
					requests: cpuRequests(5, "1.0"),
					levels:   makePodMetricLevels(100, 300, 500, 250, 250),
				},
			},
			targetUtilization:   50,
			expectedReplicas:    3,
			expectedUtilization: 28,
			expectedRawValue:    numContainersPerPod * 280,
		},
		{
			name: "scale down: container metric",
			fixture: calcScenario{
				currentReplicas: 5,
				container:       "container2",
				resource: &cpuResource{
					requests: cpuRequests(5, "1.0"),
					levels:   [][]int64{{1000, 100}, {1000, 300}, {1000, 500}, {1000, 250}, {1000, 250}},
				},
			},
			targetUtilization:   50,
			expectedReplicas:    3,
			expectedUtilization: 28,
			expectedRawValue:    280,
		},
		{
			name: "scale down: exclude unready pods",
			fixture: calcScenario{
				currentReplicas: 5,
				podReadiness:    []v1.ConditionStatus{v1.ConditionTrue, v1.ConditionTrue, v1.ConditionTrue, v1.ConditionFalse, v1.ConditionFalse},
				resource: &cpuResource{
					requests: cpuRequests(5, "1.0"),
					levels:   makePodMetricLevels(100, 300, 500, 250, 250),
				},
			},
			targetUtilization:   50,
			expectedReplicas:    2,
			expectedUtilization: 30,
			expectedRawValue:    numContainersPerPod * 300,
		},
		{
			name: "scale down: container metric excludes unready pods",
			fixture: calcScenario{
				currentReplicas: 5,
				podReadiness:    []v1.ConditionStatus{v1.ConditionTrue, v1.ConditionTrue, v1.ConditionTrue, v1.ConditionFalse, v1.ConditionFalse},
				container:       "container2",
				resource: &cpuResource{
					requests: cpuRequests(5, "1.0"),
					levels:   [][]int64{{1000, 100}, {1000, 300}, {1000, 500}, {1000, 250}, {1000, 250}},
				},
			},
			targetUtilization:   50,
			expectedReplicas:    2,
			expectedUtilization: 30,
			expectedRawValue:    300,
		},
		{
			name: "scale down: exclude unscheduled pods",
			fixture: calcScenario{
				currentReplicas: 5,
				podReadiness:    []v1.ConditionStatus{v1.ConditionTrue, v1.ConditionFalse, v1.ConditionFalse, v1.ConditionFalse, v1.ConditionFalse},
				podPhase:        []v1.PodPhase{v1.PodRunning, v1.PodPending, v1.PodPending, v1.PodPending, v1.PodPending},
				resource: &cpuResource{
					requests: cpuRequests(5, "1.0"),
					levels:   makePodMetricLevels(100),
				},
			},
			targetUtilization:   50,
			expectedReplicas:    1,
			expectedUtilization: 10,
			expectedRawValue:    numContainersPerPod * 100,
		},
		{
			name: "scale down: container metric excludes unscheduled pods",
			fixture: calcScenario{
				currentReplicas: 5,
				podReadiness:    []v1.ConditionStatus{v1.ConditionTrue, v1.ConditionFalse, v1.ConditionFalse, v1.ConditionFalse, v1.ConditionFalse},
				podPhase:        []v1.PodPhase{v1.PodRunning, v1.PodPending, v1.PodPending, v1.PodPending, v1.PodPending},
				container:       "container2",
				resource: &cpuResource{
					requests: cpuRequests(5, "1.0"),
					levels:   [][]int64{{1000, 100}, {1000, 300}, {1000, 500}, {1000, 250}, {1000, 250}},
				},
			},
			targetUtilization:   50,
			expectedReplicas:    1,
			expectedUtilization: 10,
			expectedRawValue:    100,
		},
		{
			name: "scale down: ignore hot-CPU pods",
			fixture: calcScenario{
				currentReplicas: 5,
				podStartTime:    []metav1.Time{time3MinsAgo(), time3MinsAgo(), time3MinsAgo(), timeNow(), timeNow()},
				resource: &cpuResource{
					requests: cpuRequests(5, "1.0"),
					levels:   makePodMetricLevels(100, 300, 500, 250, 250),
				},
			},
			targetUtilization:   50,
			expectedReplicas:    2,
			expectedUtilization: 30,
			expectedRawValue:    numContainersPerPod * 300,
		},
		{
			name: "scale down: container metric ignores hot-CPU pods",
			fixture: calcScenario{
				currentReplicas: 5,
				podStartTime:    []metav1.Time{time3MinsAgo(), time3MinsAgo(), time3MinsAgo(), timeNow(), timeNow()},
				container:       "container2",
				resource: &cpuResource{
					requests: cpuRequests(5, "1.0"),
					levels:   [][]int64{{1000, 100}, {1000, 300}, {1000, 500}, {1000, 1000}, {1000, 1000}},
				},
			},
			targetUtilization:   50,
			expectedReplicas:    2,
			expectedUtilization: 30,
			expectedRawValue:    300,
		},
		{
			name: "scale down: failed pods ignored",
			fixture: calcScenario{
				currentReplicas: 5,
				podReadiness:    []v1.ConditionStatus{v1.ConditionTrue, v1.ConditionTrue, v1.ConditionTrue, v1.ConditionTrue, v1.ConditionTrue, v1.ConditionFalse, v1.ConditionFalse},
				podPhase:        []v1.PodPhase{v1.PodRunning, v1.PodRunning, v1.PodRunning, v1.PodRunning, v1.PodRunning, v1.PodFailed, v1.PodFailed},
				resource: &cpuResource{
					requests: cpuRequests(7, "1.0"),
					levels:   makePodMetricLevels(100, 300, 500, 250, 250),
				},
			},
			targetUtilization:   50,
			expectedReplicas:    3,
			expectedUtilization: 28,
			expectedRawValue:    numContainersPerPod * 280,
		},
		{
			name: "scale down: container metric with failed pods ignored",
			fixture: calcScenario{
				currentReplicas: 5,
				podReadiness:    []v1.ConditionStatus{v1.ConditionTrue, v1.ConditionTrue, v1.ConditionTrue, v1.ConditionTrue, v1.ConditionTrue, v1.ConditionFalse, v1.ConditionFalse},
				podPhase:        []v1.PodPhase{v1.PodRunning, v1.PodRunning, v1.PodRunning, v1.PodRunning, v1.PodRunning, v1.PodFailed, v1.PodFailed},
				container:       "container2",
				resource: &cpuResource{
					requests: cpuRequests(7, "1.0"),
					levels:   [][]int64{{1000, 100}, {1000, 300}, {1000, 500}, {1000, 250}, {1000, 250}}, // TODO: Test is broken.
				},
			},
			targetUtilization:   50,
			expectedReplicas:    3,
			expectedUtilization: 28,
			expectedRawValue:    280,
		},
		{
			name: "scale down: succeeded pods ignored",
			fixture: calcScenario{
				currentReplicas: 5,
				podReadiness:    []v1.ConditionStatus{v1.ConditionTrue, v1.ConditionTrue, v1.ConditionTrue, v1.ConditionTrue, v1.ConditionTrue, v1.ConditionFalse, v1.ConditionFalse},
				podPhase:        []v1.PodPhase{v1.PodRunning, v1.PodRunning, v1.PodRunning, v1.PodRunning, v1.PodRunning, v1.PodSucceeded, v1.PodSucceeded},
				resource: &cpuResource{
					requests: cpuRequests(7, "1.0"),
					levels:   makePodMetricLevels(100, 300, 500, 250, 250),
				},
			},
			targetUtilization:   50,
			expectedReplicas:    3,
			expectedUtilization: 28,
			expectedRawValue:    numContainersPerPod * 280,
		},
		{
			name: "scale down: container metric with succeeded pods ignored",
			fixture: calcScenario{
				currentReplicas: 5,
				podReadiness:    []v1.ConditionStatus{v1.ConditionTrue, v1.ConditionTrue, v1.ConditionTrue, v1.ConditionTrue, v1.ConditionTrue, v1.ConditionFalse, v1.ConditionFalse},
				podPhase:        []v1.PodPhase{v1.PodRunning, v1.PodRunning, v1.PodRunning, v1.PodRunning, v1.PodRunning, v1.PodSucceeded, v1.PodSucceeded},
				container:       "container2",
				resource: &cpuResource{
					requests: cpuRequests(7, "1.0"),
					levels:   [][]int64{{1000, 100}, {1000, 300}, {1000, 500}, {1000, 250}, {1000, 250}},
				},
			},
			targetUtilization:   50,
			expectedReplicas:    3,
			expectedUtilization: 28,
			expectedRawValue:    280,
		},
		{
			name: "scale down: pods being deleted are ignored",
			fixture: calcScenario{
				currentReplicas:      5,
				podReadiness:         []v1.ConditionStatus{v1.ConditionTrue, v1.ConditionTrue, v1.ConditionTrue, v1.ConditionTrue, v1.ConditionTrue, v1.ConditionFalse, v1.ConditionFalse},
				podPhase:             []v1.PodPhase{v1.PodRunning, v1.PodRunning, v1.PodRunning, v1.PodRunning, v1.PodRunning, v1.PodRunning, v1.PodRunning},
				podDeletionTimestamp: []bool{false, false, false, false, false, true, true},
				resource: &cpuResource{
					requests: cpuRequests(7, "1.0"),
					levels:   makePodMetricLevels(100, 300, 500, 250, 250),
				},
			},
			targetUtilization:   50,
			expectedReplicas:    3,
			expectedUtilization: 28,
			expectedRawValue:    numContainersPerPod * 280,
		},
		{
			// Regression test for https://github.com/kubernetes/kubernetes/issues/83561.
			name: "scale down: still-running pods being deleted are ignored",
			fixture: calcScenario{
				currentReplicas:      5,
				podReadiness:         []v1.ConditionStatus{v1.ConditionTrue, v1.ConditionTrue, v1.ConditionTrue, v1.ConditionTrue, v1.ConditionTrue, v1.ConditionFalse, v1.ConditionFalse},
				podPhase:             []v1.PodPhase{v1.PodRunning, v1.PodRunning, v1.PodRunning, v1.PodRunning, v1.PodRunning, v1.PodRunning, v1.PodRunning},
				podDeletionTimestamp: []bool{false, false, false, false, false, true, true},
				container:            "container2",
				resource: &cpuResource{
					requests: cpuRequests(7, "1.0"),
					levels:   [][]int64{{1000, 100}, {1000, 300}, {1000, 500}, {1000, 250}, {1000, 250}},
				},
			},
			targetUtilization:   50,
			expectedReplicas:    3,
			expectedUtilization: 28,
			expectedRawValue:    280,
		},
		{
			name: "scale up: pod-level in-flight resize uses actuated requests",
			fixture: calcScenario{
				currentReplicas: 1,
				resource: &cpuResource{
					levels: makePodMetricLevels(900),
				},
				podResources: []v1.ResourceRequirements{
					{Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("8")}},
				},
				podStatusResources: []v1.ResourceRequirements{
					{Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")}},
				},
			},
			enableInPlaceResizeGates: true,
			targetUtilization:        80,
			expectedReplicas:         2,
			expectedUtilization:      90,
			expectedRawValue:         numContainersPerPod * 900,
		},
		{
			name: "scale down: pod-level in-flight resize uses actuated requests",
			fixture: calcScenario{
				currentReplicas: 3,
				resource: &cpuResource{
					levels: makePodMetricLevels(300, 300, 300),
				},
				podResources: []v1.ResourceRequirements{
					{Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")}},
					{Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")}},
					{Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1")}},
				},
				podStatusResources: []v1.ResourceRequirements{
					{Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")}},
					{Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")}},
					{Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("2")}},
				},
			},
			enableInPlaceResizeGates: true,
			targetUtilization:        60,
			expectedReplicas:         2,
			expectedUtilization:      30,
			expectedRawValue:         numContainersPerPod * 300,
		},
		{
			name: "scale up: container-level in-flight resize uses actuated status.Resources instead of spec",
			fixture: calcScenario{
				currentReplicas: 1,
				resource: &cpuResource{
					requests: cpuRequests(1, "4.0"),
					levels:   makePodMetricLevels(900),
				},
				podContainerStatusResources: []v1.ResourceRequirements{
					{Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1.0")}},
				},
			},
			targetUtilization:   80,
			expectedReplicas:    2,
			expectedUtilization: 90,
			expectedRawValue:    numContainersPerPod * 900,
		},
		{
			name: "scale down: container-level in-flight resize uses actuated status.Resources instead of spec",
			fixture: calcScenario{
				currentReplicas: 3,
				resource: &cpuResource{
					requests: cpuRequests(3, "0.5"),
					levels:   makePodMetricLevels(300, 300, 300),
				},
				podContainerStatusResources: []v1.ResourceRequirements{
					{Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1.0")}},
					{Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1.0")}},
					{Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1.0")}},
				},
			},
			targetUtilization:   60,
			expectedReplicas:    2,
			expectedUtilization: 30,
			expectedRawValue:    numContainersPerPod * 300,
		},
		{
			name: "container-level resize adding a cpu request falls back to spec until status reports it",
			fixture: calcScenario{
				currentReplicas: 1,
				resource: &cpuResource{
					requests: cpuRequests(1, "1.0"),
					levels:   makePodMetricLevels(900),
				},
				podContainerStatusResources: []v1.ResourceRequirements{
					{Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")}},
				},
			},
			targetUtilization:   80,
			expectedReplicas:    2,
			expectedUtilization: 90,
			expectedRawValue:    numContainersPerPod * 900,
		},
		{
			name: "container-level infeasible resize uses actuated status.Resources, not the unreachable spec",
			fixture: calcScenario{
				currentReplicas: 1,
				resource: &cpuResource{
					requests: cpuRequests(1, "4.0"),
					levels:   makePodMetricLevels(900),
				},
				podContainerStatusResources: []v1.ResourceRequirements{
					{Requests: v1.ResourceList{v1.ResourceCPU: resource.MustParse("1.0")}},
				},
				podResizeInfeasible: true,
			},
			targetUtilization:   80,
			expectedReplicas:    2,
			expectedUtilization: 90,
			expectedRawValue:    numContainersPerPod * 900,
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			if tc.enableInPlaceResizeGates {
				featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.PodLevelResources, true)
				featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodLevelResourcesVerticalScaling, true)
			}
			h := newReplicaCalcSetup(t, &tc.fixture)
			if tc.tolerances != nil {
				h.tolerances = *tc.tolerances
			}
			replicas, util, raw, ts, err := h.calc.GetResourceReplicas(
				h.ctx, tc.fixture.currentReplicas, tc.targetUtilization,
				v1.ResourceCPU, h.tolerances, h.namespace, h.selector, tc.fixture.container,
			)
			assertResourceReplicas(t,
				tc.expectedReplicas, tc.expectedUtilization, tc.expectedRawValue, tc.fixture.timestamp, tc.expectedError,
				replicas, util, raw, ts, err,
			)
		})
	}
}

// TestReplicaCalcExternalPerPodMetric covers GetExternalPerPodMetricReplicas scale-up/down
func TestReplicaCalcExternalPerPodMetric(t *testing.T) {
	externalPerPodMetric := func(levels ...int64) *customMetric {
		return &customMetric{name: "qps", levels: levels, selector: testExternalSelector}
	}

	cases := []perPodMetricCase{
		{
			name: "replica count overflow saturates to MaxInt32",
			fixture: calcScenario{
				currentReplicas: 1,
				metric:          externalPerPodMetric(math.MaxInt64),
			},
			// Targeting a 1:1 ratio between metric value and number of pods.
			perPodTargetUsage: 1,
			expectedReplicas:  math.MaxInt32,
			expectedUsage:     math.MaxInt64,
		},
		{
			name: "usage overflow with huge target leaves replicas unchanged",
			fixture: calcScenario{
				currentReplicas: 1,
				metric:          externalPerPodMetric(math.MaxInt64),
			},
			// Targeting a high value:1 ratio between metric value and number of pods.
			perPodTargetUsage: math.MaxInt64,
			expectedReplicas:  1,
			expectedUsage:     math.MaxInt64,
		},
		{
			name: "statusReplicas zero does not overflow usage",
			fixture: calcScenario{
				currentReplicas: 0,
				metric:          externalPerPodMetric(20000),
			},
			perPodTargetUsage: 5000,
			expectedReplicas:  4,
			expectedUsage:     0,
		},
		{
			name: "statusReplicas zero and metric zero does not underflow",
			fixture: calcScenario{
				currentReplicas: 0,
				metric:          externalPerPodMetric(0),
			},
			perPodTargetUsage: 5000,
			expectedReplicas:  0,
			expectedUsage:     0,
		},
		{
			name: "scale up",
			fixture: calcScenario{
				currentReplicas: 3,
				metric:          externalPerPodMetric(8600),
			},
			perPodTargetUsage: 2150,
			expectedReplicas:  4,
			expectedUsage:     2867,
		},
		{
			name: "scale down",
			fixture: calcScenario{
				currentReplicas: 5,
				metric:          externalPerPodMetric(8600),
			},
			perPodTargetUsage: 2867,
			expectedReplicas:  3,
			expectedUsage:     1720,
		},
		{
			name: "within default tolerance",
			fixture: calcScenario{
				currentReplicas: 3,
				metric:          externalPerPodMetric(8600),
			},
			perPodTargetUsage: 2900,
			expectedReplicas:  3,
			expectedUsage:     2867,
		},
		{
			name:       "outside configurable 1% tolerance",
			tolerances: &Tolerances{defaultTestingTolerance, .01},
			fixture: calcScenario{
				currentReplicas: 3,
				metric:          externalPerPodMetric(8600),
			},
			perPodTargetUsage: 2800,
			expectedReplicas:  4,
			expectedUsage:     2867,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			h := newReplicaCalcSetup(t, &tc.fixture)
			if tc.tolerances != nil {
				h.tolerances = *tc.tolerances
			}
			replicas, usage, ts, err := h.calc.GetExternalPerPodMetricReplicas(
				tc.fixture.currentReplicas, tc.perPodTargetUsage, tc.fixture.metric.name,
				h.tolerances, h.namespace, tc.fixture.metric.selector,
			)
			assertMetricReplicas(t,
				tc.expectedReplicas, tc.expectedUsage, tc.fixture.timestamp, tc.expectedError,
				replicas, usage, ts, err,
			)
		})
	}
}

// TestReplicaCalcPodMetric covers GetMetricReplicas scale-up/down.
func TestReplicaCalcPodMetric(t *testing.T) {
	podMetric := func(levels ...int64) *customMetric {
		return &customMetric{name: "qps", levels: levels}
	}
	testCases := []metricCase{
		{
			name: "scale up",
			fixture: calcScenario{
				currentReplicas: 3,
				metric:          podMetric(20000, 10000, 30000),
			},
			targetUsage:      15000,
			expectedReplicas: 4,
			expectedUsage:    20000,
		},
		{
			name: "scale up: replica count overflow saturates to MaxInt32",
			fixture: calcScenario{
				currentReplicas: 2,
				metric:          podMetric(1_500_000_000, 1_500_000_000),
			},
			targetUsage:      1,
			expectedReplicas: math.MaxInt32,
			expectedUsage:    1_500_000_000,
		},
		{
			name: "scale up: replica count overflow with missing metric saturates to MaxInt32",
			fixture: calcScenario{
				currentReplicas: 3,
				metric:          podMetric(1_500_000_000, 1_500_000_000),
			},
			targetUsage:      1,
			expectedReplicas: math.MaxInt32,
			expectedUsage:    1_500_000_000,
		},
		{
			name: "scale up: replica count overflow with unready pod saturates to MaxInt32",
			fixture: calcScenario{
				currentReplicas: 3,
				podPhase:        []v1.PodPhase{v1.PodRunning, v1.PodRunning, v1.PodPending},
				metric:          podMetric(1_500_000_000, 1_500_000_000, 1_500_000_000),
			},
			targetUsage:      1,
			expectedReplicas: math.MaxInt32,
			expectedUsage:    1_500_000_000,
		},
		{
			name: "scale up: unready hot-CPU pod scales less",
			fixture: calcScenario{
				currentReplicas: 3,
				podReadiness:    []v1.ConditionStatus{v1.ConditionTrue, v1.ConditionTrue, v1.ConditionFalse},
				podStartTime:    []metav1.Time{time3MinsAgo(), time3MinsAgo(), timeNow()},
				metric:          podMetric(50000, 10000, 30000),
			},
			targetUsage:      15000,
			expectedReplicas: 6,
			expectedUsage:    30000,
		},
		{
			name: "scale up: unready hot-CPU pods avoid scale-down",
			fixture: calcScenario{
				currentReplicas: 3,
				podReadiness:    []v1.ConditionStatus{v1.ConditionFalse, v1.ConditionTrue, v1.ConditionFalse},
				podStartTime:    []metav1.Time{timeNow(), time3MinsAgo(), timeNow()},
				metric:          podMetric(50000, 15000, 30000),
			},
			targetUsage:      15000,
			expectedReplicas: 7,
			expectedUsage:    31666,
		},
		{
			name: "scale down",
			fixture: calcScenario{
				currentReplicas: 5,
				metric:          podMetric(12000, 12000, 12000, 12000, 12000),
			},
			targetUsage:      20000,
			expectedReplicas: 3,
			expectedUsage:    12000,
		},
		{
			name: "within default tolerance",
			fixture: calcScenario{
				currentReplicas: 3,
				metric:          podMetric(20000, 21000, 21000),
			},
			targetUsage:      20000,
			expectedReplicas: 3,
			expectedUsage:    20666,
		},
		{
			name:       "outside configurable 1% tolerance",
			tolerances: &Tolerances{defaultTestingTolerance, .01},
			fixture: calcScenario{
				currentReplicas: 3,
				metric:          podMetric(20000, 21000, 21000),
			},
			targetUsage:      20000,
			expectedReplicas: 4,
			expectedUsage:    20666,
		},
		{
			name: "no change: missing metrics",
			fixture: calcScenario{
				currentReplicas: 5,
				metric:          podMetric(20000, 19000, 21000),
			},
			targetUsage:      20000,
			expectedReplicas: 5,
			expectedUsage:    20000,
		},
		{
			name: "rolling update with maxSurge: extra pod missing metric",
			fixture: calcScenario{
				currentReplicas: 2,
				podPhase:        []v1.PodPhase{v1.PodRunning, v1.PodRunning, v1.PodRunning},
				metric:          podMetric(10000, 10000),
			},
			targetUsage:      17000,
			expectedReplicas: 2,
			expectedUsage:    10000,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			h := newReplicaCalcSetup(t, &tc.fixture)
			if tc.tolerances != nil {
				h.tolerances = *tc.tolerances
			}
			replicas, usage, ts, err := h.calc.GetMetricReplicas(
				tc.fixture.currentReplicas, tc.targetUsage, tc.fixture.metric.name,
				h.tolerances, h.namespace, h.selector, nil,
			)
			assertMetricReplicas(t,
				tc.expectedReplicas, tc.expectedUsage, tc.fixture.timestamp, tc.expectedError,
				replicas, usage, ts, err,
			)
		})
	}
}

// TestReplicaCalcObjectMetric covers GetObjectMetricReplicas scale-up/down.
func TestReplicaCalcObjectMetric(t *testing.T) {
	objectMetric := func(level int64) *customMetric {
		return &customMetric{name: "qps", levels: []int64{level}, singleObject: testDeploymentRef}
	}

	cases := []metricCase{
		{
			name: "scale up",
			fixture: calcScenario{
				currentReplicas: 3,
				metric:          objectMetric(20000),
			},
			targetUsage:      15000,
			expectedReplicas: 4,
			expectedUsage:    20000,
		},
		{
			name: "scale up: very large metric saturates replicas to MaxInt32",
			fixture: calcScenario{
				currentReplicas: 3,
				metric:          objectMetric(math.MaxInt64), // MaxInt64 to force a very large value.
			},
			targetUsage:      1, // Very low target forces high scaling.
			expectedReplicas: math.MaxInt32,
			expectedUsage:    math.MaxInt64,
		},
		{
			name: "scale up from zero: replica count overflow saturates to MaxInt32",
			fixture: calcScenario{
				currentReplicas: 0,
				metric:          objectMetric(math.MaxInt32 + 1),
			},
			targetUsage:      1,
			expectedReplicas: math.MaxInt32,
			expectedUsage:    math.MaxInt32 + 1,
		},
		{
			name: "scale up: ignores unready pods",
			fixture: calcScenario{
				currentReplicas: 3,
				podReadiness:    []v1.ConditionStatus{v1.ConditionFalse, v1.ConditionTrue, v1.ConditionFalse},
				metric:          objectMetric(50000),
			},
			targetUsage:      10000,
			expectedReplicas: 5,
			expectedUsage:    50000,
		},
		{
			name: "scale down",
			fixture: calcScenario{
				currentReplicas: 5,
				metric:          objectMetric(12000),
			},
			targetUsage:      20000,
			expectedReplicas: 3,
			expectedUsage:    12000,
		},
		{
			name: "within default tolerance",
			fixture: calcScenario{
				currentReplicas: 3,
				metric:          objectMetric(20666),
			},
			targetUsage:      20000,
			expectedReplicas: 3,
			expectedUsage:    20666,
		},
		{
			name:       "outside configurable 1% tolerance",
			tolerances: &Tolerances{defaultTestingTolerance, .01},
			fixture: calcScenario{
				currentReplicas: 3,
				metric:          objectMetric(20666),
			},
			targetUsage:      20000,
			expectedReplicas: 4,
			expectedUsage:    20666,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			h := newReplicaCalcSetup(t, &tc.fixture)
			if tc.tolerances != nil {
				h.tolerances = *tc.tolerances
			}
			replicas, usage, ts, err := h.calc.GetObjectMetricReplicas(
				tc.fixture.currentReplicas, tc.targetUsage, tc.fixture.metric.name,
				h.tolerances, h.namespace, tc.fixture.metric.singleObject, h.selector, nil,
			)
			assertMetricReplicas(t,
				tc.expectedReplicas, tc.expectedUsage, tc.fixture.timestamp, tc.expectedError,
				replicas, usage, ts, err,
			)
		})
	}
}

// TestReplicaCalcObjectPerPodMetric covers GetObjectPerPodMetricReplicas scale-up/down and tolerance behavior.
func TestReplicaCalcObjectPerPodMetric(t *testing.T) {
	perPodMetric := func(level int64) *customMetric {
		return &customMetric{name: "qps", levels: []int64{level}, singleObject: testDeploymentRef}
	}

	cases := []perPodMetricCase{
		{
			name: "usage overflow with huge target leaves replicas unchanged",
			fixture: calcScenario{
				currentReplicas: 1,
				metric:          perPodMetric(math.MaxInt64),
			},
			perPodTargetUsage: math.MaxInt64,
			expectedReplicas:  1,
			expectedUsage:     math.MaxInt64,
		},
		{
			name: "scale up",
			fixture: calcScenario{
				currentReplicas: 3,
				metric:          perPodMetric(20000),
			},
			perPodTargetUsage: 5000,
			expectedReplicas:  4,
			expectedUsage:     6667,
		},
		{
			name: "scale up: replica count overflow saturates to MaxInt32",
			fixture: calcScenario{
				currentReplicas: 3,
				metric:          perPodMetric(math.MaxInt32 + 1),
			},
			perPodTargetUsage: 1,
			expectedReplicas:  math.MaxInt32,
			expectedUsage:     715827883, // ceil((MaxInt32 + 1) / 3)
		},
		{
			name: "scale down",
			fixture: calcScenario{
				currentReplicas: 5,
				metric:          perPodMetric(6000),
			},
			perPodTargetUsage: 2000,
			expectedReplicas:  3,
			expectedUsage:     1200,
		},
		{
			name: "within default tolerance",
			fixture: calcScenario{
				currentReplicas: 4,
				metric:          perPodMetric(20166),
			},
			perPodTargetUsage: 5000,
			expectedReplicas:  4,
			expectedUsage:     5042,
		},
		{
			name:       "outside configurable 1% tolerance",
			tolerances: &Tolerances{defaultTestingTolerance, .01},
			fixture: calcScenario{
				currentReplicas: 4,
				metric:          perPodMetric(20208),
			},
			perPodTargetUsage: 5000,
			expectedReplicas:  5,
			expectedUsage:     5052,
		},
		{
			name: "statusReplicas zero does not overflow usage",
			fixture: calcScenario{
				currentReplicas: 0,
				metric:          perPodMetric(20000),
			},
			perPodTargetUsage: 5000,
			expectedReplicas:  4,
			expectedUsage:     0,
		},
		{
			name: "statusReplicas zero and metric zero does not underflow",
			fixture: calcScenario{
				currentReplicas: 0,
				metric:          perPodMetric(0),
			},
			perPodTargetUsage: 5000,
			expectedReplicas:  0,
			expectedUsage:     0,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			h := newReplicaCalcSetup(t, &tc.fixture)
			if tc.tolerances != nil {
				h.tolerances = *tc.tolerances
			}
			replicas, usage, ts, err := h.calc.GetObjectPerPodMetricReplicas(
				tc.fixture.currentReplicas, tc.perPodTargetUsage, tc.fixture.metric.name,
				h.tolerances, h.namespace, tc.fixture.metric.singleObject, nil,
			)
			assertMetricReplicas(t,
				tc.expectedReplicas, tc.expectedUsage, tc.fixture.timestamp, tc.expectedError,
				replicas, usage, ts, err,
			)
		})
	}
}

// TestReplicaCalcExternalMetric covers GetExternalMetricReplicas scale-up/down.
func TestReplicaCalcExternalMetric(t *testing.T) {
	externalMetric := func(levels ...int64) *customMetric {
		return &customMetric{name: "qps", levels: levels, selector: testExternalSelector}
	}

	cases := []metricCase{
		{
			name: "scale down: ignores unready pods (would otherwise scale up)",
			fixture: calcScenario{
				currentReplicas: 3,
				podReadiness:    []v1.ConditionStatus{v1.ConditionFalse, v1.ConditionTrue, v1.ConditionFalse},
				metric:          externalMetric(8600),
			},
			targetUsage:      4400,
			expectedReplicas: 2, // Would be 6 if we didn't ignore unready pods.
			expectedUsage:    8600,
		},
		{
			name: "scale down",
			fixture: calcScenario{
				currentReplicas: 5,
				metric:          externalMetric(8600),
			},
			targetUsage:      14334,
			expectedReplicas: 3,
			expectedUsage:    8600,
		},
		{
			name: "within default tolerance",
			fixture: calcScenario{
				currentReplicas: 3,
				metric:          externalMetric(8600),
			},
			targetUsage:      8888,
			expectedReplicas: 3,
			expectedUsage:    8600,
		},
		{
			name:       "outside configurable 1% tolerance",
			tolerances: &Tolerances{defaultTestingTolerance, .01},
			fixture: calcScenario{
				currentReplicas: 3,
				metric:          externalMetric(8900),
			},
			targetUsage:      8800,
			expectedReplicas: 4,
			expectedUsage:    8900,
		},
		{
			name: "usage overflow caps at MaxInt64",
			fixture: calcScenario{
				currentReplicas: 3,
				// Two values that when added together would overflow int64.
				metric: externalMetric(math.MaxInt64/2+1, math.MaxInt64/2+1),
			},
			targetUsage:      math.MaxInt64, // High target.
			expectedReplicas: 3,
			expectedUsage:    math.MaxInt64, // Capped.
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			h := newReplicaCalcSetup(t, &tc.fixture)
			if tc.tolerances != nil {
				h.tolerances = *tc.tolerances
			}
			replicas, usage, ts, err := h.calc.GetExternalMetricReplicas(
				tc.fixture.currentReplicas, tc.targetUsage, tc.fixture.metric.name,
				h.tolerances, h.namespace, tc.fixture.metric.selector, h.selector,
			)
			assertMetricReplicas(t,
				tc.expectedReplicas, tc.expectedUsage, tc.fixture.timestamp, tc.expectedError,
				replicas, usage, ts, err,
			)
		})
	}
}

// TestReplicaCalcResourceTolerance covers default and configurable tolerance behavior of GetResourceReplicas.
func TestReplicaCalcResourceTolerance(t *testing.T) {
	mixedRequests := []resource.Quantity{resource.MustParse("0.9"), resource.MustParse("1.0"), resource.MustParse("1.1")}
	testCases := []resourceCase{
		{
			name: "within default tolerance",
			fixture: calcScenario{
				currentReplicas: 3,
				resource: &cpuResource{
					requests: mixedRequests,
					levels:   makePodMetricLevels(1010, 1030, 1020),
				},
			},
			targetUtilization:   100,
			expectedReplicas:    3,
			expectedUtilization: 102,
			expectedRawValue:    numContainersPerPod * 1020,
		},
		{
			name:       "outside 0% tolerance",
			tolerances: &Tolerances{0., 0.},
			fixture: calcScenario{
				currentReplicas: 3,
				resource: &cpuResource{
					requests: mixedRequests,
					levels:   makePodMetricLevels(909, 1010, 1111),
				},
			},
			targetUtilization:   100,
			expectedReplicas:    4,
			expectedUtilization: 101,
			expectedRawValue:    numContainersPerPod * 1010,
		},
		{
			name:       "within 200% scale-up tolerance",
			tolerances: &Tolerances{defaultTestingTolerance, 2.},
			fixture: calcScenario{
				currentReplicas: 3,
				resource: &cpuResource{
					requests: mixedRequests,
					levels:   makePodMetricLevels(1890, 1910, 1900),
				},
			},
			targetUtilization:   100,
			expectedReplicas:    3,
			expectedUtilization: 190,
			expectedRawValue:    numContainersPerPod * 1900,
		},
		{
			name:       "outside 8% scale-up tolerance (superfluous scale-down tolerance)",
			tolerances: &Tolerances{2., .08},
			fixture: calcScenario{
				currentReplicas: 3,
				resource: &cpuResource{
					requests: mixedRequests,
					levels:   makePodMetricLevels(1100, 1080, 1090),
				},
			},
			targetUtilization:   100,
			expectedReplicas:    4,
			expectedUtilization: 109,
			expectedRawValue:    numContainersPerPod * 1090,
		},
		{
			name:       "within 36% scale-down tolerance",
			tolerances: &Tolerances{.36, defaultTestingTolerance},
			fixture: calcScenario{
				currentReplicas: 3,
				resource: &cpuResource{
					requests: mixedRequests,
					levels:   makePodMetricLevels(660, 640, 650),
				},
			},
			targetUtilization:   100,
			expectedReplicas:    3,
			expectedUtilization: 65,
			expectedRawValue:    numContainersPerPod * 650,
		},
		{
			name:       "outside 34% scale-down tolerance",
			tolerances: &Tolerances{.34, defaultTestingTolerance},
			fixture: calcScenario{
				currentReplicas: 3,
				resource: &cpuResource{
					requests: mixedRequests,
					levels:   makePodMetricLevels(660, 640, 650),
				},
			},
			targetUtilization:   100,
			expectedReplicas:    2,
			expectedUtilization: 65,
			expectedRawValue:    numContainersPerPod * 650,
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			h := newReplicaCalcSetup(t, &tc.fixture)
			if tc.tolerances != nil {
				h.tolerances = *tc.tolerances
			}
			replicas, util, raw, ts, err := h.calc.GetResourceReplicas(
				h.ctx, tc.fixture.currentReplicas, tc.targetUtilization,
				v1.ResourceCPU, h.tolerances, h.namespace, h.selector, tc.fixture.container,
			)
			assertResourceReplicas(t,
				tc.expectedReplicas, tc.expectedUtilization, tc.expectedRawValue, tc.fixture.timestamp, tc.expectedError,
				replicas, util, raw, ts, err,
			)
		})
	}
}

// TestReplicaCalcResourceMissingMetrics covers GetResourceReplicas behavior when metric data is incomplete, superfluous, or otherwise partial and error paths.
func TestReplicaCalcResourceMissingMetrics(t *testing.T) {
	testCases := []resourceCase{
		{
			name: "superfluous metrics counted",
			fixture: calcScenario{
				currentReplicas: 4,
				resource: &cpuResource{
					requests: cpuRequests(4, "1.0"),
					levels:   makePodMetricLevels(4000, 9500, 3000, 7000, 3200, 2000),
				},
			},
			targetUtilization:   100,
			expectedReplicas:    24,
			expectedUtilization: 587,
			expectedRawValue:    numContainersPerPod * 5875,
		},
		{
			name: "some pods missing metrics scales down",
			fixture: calcScenario{
				currentReplicas: 4,
				resource: &cpuResource{
					requests: cpuRequests(4, "1.0"),
					levels:   makePodMetricLevels(400, 95),
				},
			},
			targetUtilization:   100,
			expectedReplicas:    3,
			expectedUtilization: 24,
			expectedRawValue:    495, // numContainersPerPod * 247, for sufficiently large values of 247.
		},
		{
			name: "some pods missing metrics: replica count overflow saturates to MaxInt32",
			fixture: calcScenario{
				currentReplicas: 3,
				resource: &cpuResource{
					requests: cpuRequests(3, "1.0"),
					levels:   makePodMetricLevels(15_000_000_000, 15_000_000_000),
				},
			},
			targetUtilization:   1,
			expectedReplicas:    math.MaxInt32,
			expectedUtilization: 1_500_000_000,
			expectedRawValue:    numContainersPerPod * 15_000_000_000,
		},
		{
			name: "no change: metric equal to target",
			fixture: calcScenario{
				currentReplicas: 2,
				resource: &cpuResource{
					requests: cpuRequests(2, "1.0"),
					levels:   makePodMetricLevels(1000),
				},
			},
			targetUtilization:   100,
			expectedReplicas:    2,
			expectedUtilization: 100,
			expectedRawValue:    numContainersPerPod * 1000,
		},
		{
			name: "no change: metric above target",
			fixture: calcScenario{
				currentReplicas: 2,
				resource: &cpuResource{
					requests: cpuRequests(2, "1.0"),
					levels:   makePodMetricLevels(1900),
				},
			},
			targetUtilization:   100,
			expectedReplicas:    2,
			expectedUtilization: 190,
			expectedRawValue:    numContainersPerPod * 1900,
		},
		{
			name: "no change: metric below target",
			fixture: calcScenario{
				currentReplicas: 2,
				resource: &cpuResource{
					requests: cpuRequests(2, "1.0"),
					levels:   makePodMetricLevels(600),
				},
			},
			targetUtilization:   100,
			expectedReplicas:    2,
			expectedUtilization: 60,
			expectedRawValue:    numContainersPerPod * 600,
		},
		{
			name: "no change: unready pod metric missing",
			fixture: calcScenario{
				currentReplicas: 3,
				podReadiness:    []v1.ConditionStatus{v1.ConditionFalse, v1.ConditionTrue, v1.ConditionTrue},
				resource: &cpuResource{
					requests: cpuRequests(3, "1.0"),
					levels:   makePodMetricLevels(100, 450),
				},
			},
			targetUtilization:   50,
			expectedReplicas:    3,
			expectedUtilization: 45,
			expectedRawValue:    numContainersPerPod * 450,
		},
		{
			name: "no change: hot-CPU pod metric missing",
			fixture: calcScenario{
				currentReplicas: 3,
				podStartTime:    []metav1.Time{timeNow(), time3MinsAgo(), time3MinsAgo()},
				resource: &cpuResource{
					requests: cpuRequests(3, "1.0"),
					levels:   makePodMetricLevels(100, 450),
				},
			},
			targetUtilization:   50,
			expectedReplicas:    3,
			expectedUtilization: 45,
			expectedRawValue:    numContainersPerPod * 450,
		},
		{
			name: "scale up: unready pod metric missing",
			fixture: calcScenario{
				currentReplicas: 3,
				podReadiness:    []v1.ConditionStatus{v1.ConditionFalse, v1.ConditionTrue, v1.ConditionTrue},
				resource: &cpuResource{
					requests: cpuRequests(3, "1.0"),
					levels:   makePodMetricLevels(100, 2000),
				},
			},
			targetUtilization:   50,
			expectedReplicas:    4,
			expectedUtilization: 200,
			expectedRawValue:    numContainersPerPod * 2000,
		},
		{
			name: "scale up: hot-CPU pod metric missing",
			fixture: calcScenario{
				currentReplicas: 3,
				podReadiness:    []v1.ConditionStatus{v1.ConditionFalse, v1.ConditionTrue, v1.ConditionTrue},
				podStartTime:    []metav1.Time{timeNow(), time3MinsAgo(), time3MinsAgo()},
				resource: &cpuResource{
					requests: cpuRequests(3, "1.0"),
					levels:   makePodMetricLevels(100, 2000),
				},
			},
			targetUtilization:   50,
			expectedReplicas:    4,
			expectedUtilization: 200,
			expectedRawValue:    numContainersPerPod * 2000,
		},
		{
			name: "scale down: unready pod metric missing",
			fixture: calcScenario{
				currentReplicas: 4,
				podReadiness:    []v1.ConditionStatus{v1.ConditionFalse, v1.ConditionTrue, v1.ConditionTrue, v1.ConditionTrue},
				resource: &cpuResource{
					requests: cpuRequests(4, "1.0"),
					levels:   makePodMetricLevels(100, 100, 100),
				},
			},
			targetUtilization:   50,
			expectedReplicas:    3,
			expectedUtilization: 10,
			expectedRawValue:    numContainersPerPod * 100,
		},
		{
			name: "scale down: target over 100",
			fixture: calcScenario{
				currentReplicas: 4,
				podReadiness:    []v1.ConditionStatus{v1.ConditionFalse, v1.ConditionTrue, v1.ConditionTrue, v1.ConditionTrue},
				resource: &cpuResource{
					requests: []resource.Quantity{resource.MustParse("1.0"), resource.MustParse("1.0"), resource.MustParse("2.0"), resource.MustParse("2.0")},
					levels:   makePodMetricLevels(200, 100, 100),
				},
			},
			targetUtilization:   300,
			expectedReplicas:    2,
			expectedUtilization: 6,
			expectedRawValue:    numContainersPerPod * 100,
		},
		{
			name: "rolling update with maxSurge: extra pod missing metric",
			fixture: calcScenario{
				currentReplicas: 2,
				podPhase:        []v1.PodPhase{v1.PodRunning, v1.PodRunning, v1.PodRunning},
				resource: &cpuResource{
					requests: cpuRequests(3, "1.0"),
					levels:   makePodMetricLevels(100, 100),
				},
			},
			targetUtilization:   50,
			expectedReplicas:    2,
			expectedUtilization: 10,
			expectedRawValue:    numContainersPerPod * 100,
		},
		{
			name: "disjoint pod and metric names",
			fixture: calcScenario{
				currentReplicas: 1,
				resource: &cpuResource{
					requests: cpuRequests(1, "1.0"),
					levels:   makePodMetricLevels(100),
					podNames: []string{"an-older-pod-name"},
				},
			},
			targetUtilization: 100,
			expectedError:     fmt.Errorf("no metrics returned matched known pods"),
		},
		{
			name: "no metrics returned from metrics API",
			fixture: calcScenario{
				currentReplicas: 4,
				resource: &cpuResource{
					requests: cpuRequests(3, "1.0"),
					levels:   makePodMetricLevels(),
				},
			},
			targetUtilization: 100,
			expectedError:     fmt.Errorf("unable to get metrics for resource cpu: no metrics returned from resource metrics API"),
		},
		{
			name: "missing CPU request on container",
			fixture: calcScenario{
				currentReplicas: 1,
				resource: &cpuResource{
					requests: []resource.Quantity{},
					levels:   makePodMetricLevels(200),
				},
			},
			targetUtilization: 100,
			expectedError:     fmt.Errorf("missing request for"),
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			h := newReplicaCalcSetup(t, &tc.fixture)
			if tc.tolerances != nil {
				h.tolerances = *tc.tolerances
			}
			replicas, util, raw, ts, err := h.calc.GetResourceReplicas(
				h.ctx, tc.fixture.currentReplicas, tc.targetUtilization,
				v1.ResourceCPU, h.tolerances, h.namespace, h.selector, tc.fixture.container,
			)
			assertResourceReplicas(t,
				tc.expectedReplicas, tc.expectedUtilization, tc.expectedRawValue, tc.fixture.timestamp, tc.expectedError,
				replicas, util, raw, ts, err,
			)
		})
	}
}

// TestComputedToleranceAlgImplementation is a regression test which
// back-calculates a minimal percentage for downscaling based on a small percentage
// increase in pod utilization which is calibrated against the tolerance value.
func TestReplicaCalcComputedToleranceAlgImplementation(t *testing.T) {

	startPods := int32(10)
	// 150 mCPU per pod.
	totalUsedCPUOfAllPods := int64(startPods * 150)
	// Each pod starts out asking for 2X what is really needed.
	// This means we will have a 50% ratio of used/requested
	totalRequestedCPUOfAllPods := int32(2 * totalUsedCPUOfAllPods)
	requestedToUsed := float64(totalRequestedCPUOfAllPods / int32(totalUsedCPUOfAllPods))
	// Spread the amount we ask over 10 pods.  We can add some jitter later in reportedLevels.
	perPodRequested := totalRequestedCPUOfAllPods / startPods

	// Force a minimal scaling event by satisfying  (tolerance < 1 - resourcesUsedRatio).
	target := math.Abs(1/(requestedToUsed*(1-defaultTestingTolerance))) + .01
	finalCPUPercentTarget := int32(target * 100)
	resourcesUsedRatio := float64(totalUsedCPUOfAllPods) / float64(float64(totalRequestedCPUOfAllPods)*target)

	// i.e. .60 * 20 -> scaled down expectation.
	finalPods := int32(math.Ceil(resourcesUsedRatio * float64(startPods)))

	// To breach tolerance we will create a utilization ratio difference of tolerance to usageRatioToleranceValue)
	buildFixture := func() calcScenario {
		return calcScenario{
			currentReplicas: startPods,
			resource: &cpuResource{
				levels: makePodMetricLevels(
					totalUsedCPUOfAllPods/10,
					totalUsedCPUOfAllPods/10,
					totalUsedCPUOfAllPods/10,
					totalUsedCPUOfAllPods/10,
					totalUsedCPUOfAllPods/10,
					totalUsedCPUOfAllPods/10,
					totalUsedCPUOfAllPods/10,
					totalUsedCPUOfAllPods/10,
					totalUsedCPUOfAllPods/10,
					totalUsedCPUOfAllPods/10,
				),
				requests: []resource.Quantity{
					resource.MustParse(fmt.Sprint(perPodRequested+100) + "m"),
					resource.MustParse(fmt.Sprint(perPodRequested-100) + "m"),
					resource.MustParse(fmt.Sprint(perPodRequested+10) + "m"),
					resource.MustParse(fmt.Sprint(perPodRequested-10) + "m"),
					resource.MustParse(fmt.Sprint(perPodRequested+2) + "m"),
					resource.MustParse(fmt.Sprint(perPodRequested-2) + "m"),
					resource.MustParse(fmt.Sprint(perPodRequested+1) + "m"),
					resource.MustParse(fmt.Sprint(perPodRequested-1) + "m"),
					resource.MustParse(fmt.Sprint(perPodRequested) + "m"),
					resource.MustParse(fmt.Sprint(perPodRequested) + "m"),
				},
			},
		}
	}

	expectedUtilization := int32(totalUsedCPUOfAllPods*100) / totalRequestedCPUOfAllPods
	expectedRawValue := numContainersPerPod * totalUsedCPUOfAllPods / 10
	f1 := buildFixture()
	h1 := newReplicaCalcSetup(t, &f1)
	replicas, util, raw, ts, err := h1.calc.GetResourceReplicas(
		h1.ctx, f1.currentReplicas, finalCPUPercentTarget,
		v1.ResourceCPU, h1.tolerances, h1.namespace, h1.selector, f1.container,
	)
	assertResourceReplicas(t,
		finalPods, expectedUtilization, expectedRawValue, f1.timestamp, nil,
		replicas, util, raw, ts, err,
	)

	// Reuse the data structure above, now testing "unscaling".
	// Now, we test that no scaling happens if we are in a very close margin to the tolerance
	target = math.Abs(1/(requestedToUsed*(1-defaultTestingTolerance))) + .004
	finalCPUPercentTarget = int32(target * 100)

	f2 := buildFixture()
	h2 := newReplicaCalcSetup(t, &f2)
	replicas, util, raw, ts, err = h2.calc.GetResourceReplicas(
		h2.ctx, f2.currentReplicas, finalCPUPercentTarget,
		v1.ResourceCPU, h2.tolerances, h2.namespace, h2.selector, f2.container,
	)
	assertResourceReplicas(t,
		startPods, expectedUtilization, expectedRawValue, f2.timestamp, nil,
		replicas, util, raw, ts, err,
	)
}

func TestGroupPods(t *testing.T) {
	tests := []struct {
		name                string
		pods                []*v1.Pod
		metrics             metricsclient.PodMetricsInfo
		resource            v1.ResourceName
		expectReadyPodCount int
		expectUnreadyPods   sets.Set[string]
		expectMissingPods   sets.Set[string]
		expectIgnoredPods   sets.Set[string]
	}{
		{
			name:                "void",
			pods:                []*v1.Pod{},
			metrics:             metricsclient.PodMetricsInfo{},
			resource:            v1.ResourceCPU,
			expectReadyPodCount: 0,
			expectUnreadyPods:   sets.New[string](),
			expectMissingPods:   sets.New[string](),
			expectIgnoredPods:   sets.New[string](),
		}, {
			name: "count in a ready pod - memory",
			pods: []*v1.Pod{
				{
					ObjectMeta: metav1.ObjectMeta{
						Name: "bentham",
					},
					Status: v1.PodStatus{
						Phase: v1.PodRunning,
					},
				},
			},
			metrics: metricsclient.PodMetricsInfo{
				"bentham": metricsclient.PodMetric{Value: 1, Timestamp: time.Now(), Window: time.Minute},
			},
			resource:            v1.ResourceMemory,
			expectReadyPodCount: 1,
			expectUnreadyPods:   sets.New[string](),
			expectMissingPods:   sets.New[string](),
			expectIgnoredPods:   sets.New[string](),
		}, {
			name: "unready a pod without ready condition - CPU",
			pods: []*v1.Pod{
				{
					ObjectMeta: metav1.ObjectMeta{
						Name: "lucretius",
					},
					Status: v1.PodStatus{
						Phase: v1.PodRunning,
						StartTime: &metav1.Time{
							Time: time.Now(),
						},
					},
				},
			},
			metrics: metricsclient.PodMetricsInfo{
				"lucretius": metricsclient.PodMetric{Value: 1},
			},
			resource:            v1.ResourceCPU,
			expectReadyPodCount: 0,
			expectUnreadyPods:   sets.New[string]("lucretius"),
			expectMissingPods:   sets.New[string](),
			expectIgnoredPods:   sets.New[string](),
		}, {
			name: "count in a ready pod with fresh metrics during initialization period - CPU",
			pods: []*v1.Pod{
				{
					ObjectMeta: metav1.ObjectMeta{
						Name: "bentham",
					},
					Status: v1.PodStatus{
						Phase: v1.PodRunning,
						StartTime: &metav1.Time{
							Time: time.Now().Add(-1 * time.Minute),
						},
						Conditions: []v1.PodCondition{
							{
								Type:               v1.PodReady,
								LastTransitionTime: metav1.Time{Time: time.Now().Add(-30 * time.Second)},
								Status:             v1.ConditionTrue,
							},
						},
					},
				},
			},
			metrics: metricsclient.PodMetricsInfo{
				"bentham": metricsclient.PodMetric{Value: 1, Timestamp: time.Now(), Window: 30 * time.Second},
			},
			resource:            v1.ResourceCPU,
			expectReadyPodCount: 1,
			expectUnreadyPods:   sets.New[string](),
			expectMissingPods:   sets.New[string](),
			expectIgnoredPods:   sets.New[string](),
		}, {
			name: "unready a ready pod without fresh metrics during initialization period - CPU",
			pods: []*v1.Pod{
				{
					ObjectMeta: metav1.ObjectMeta{
						Name: "bentham",
					},
					Status: v1.PodStatus{
						Phase: v1.PodRunning,
						StartTime: &metav1.Time{
							Time: time.Now().Add(-1 * time.Minute),
						},
						Conditions: []v1.PodCondition{
							{
								Type:               v1.PodReady,
								LastTransitionTime: metav1.Time{Time: time.Now().Add(-30 * time.Second)},
								Status:             v1.ConditionTrue,
							},
						},
					},
				},
			},
			metrics: metricsclient.PodMetricsInfo{
				"bentham": metricsclient.PodMetric{Value: 1, Timestamp: time.Now(), Window: 60 * time.Second},
			},
			resource:            v1.ResourceCPU,
			expectReadyPodCount: 0,
			expectUnreadyPods:   sets.New[string]("bentham"),
			expectMissingPods:   sets.New[string](),
			expectIgnoredPods:   sets.New[string](),
		}, {
			name: "unready an unready pod during initialization period - CPU",
			pods: []*v1.Pod{
				{
					ObjectMeta: metav1.ObjectMeta{
						Name: "lucretius",
					},
					Status: v1.PodStatus{
						Phase: v1.PodRunning,
						StartTime: &metav1.Time{
							Time: time.Now().Add(-10 * time.Minute),
						},
						Conditions: []v1.PodCondition{
							{
								Type:               v1.PodReady,
								LastTransitionTime: metav1.Time{Time: time.Now().Add(-9*time.Minute - 54*time.Second)},
								Status:             v1.ConditionFalse,
							},
						},
					},
				},
			},
			metrics: metricsclient.PodMetricsInfo{
				"lucretius": metricsclient.PodMetric{Value: 1},
			},
			resource:            v1.ResourceCPU,
			expectReadyPodCount: 0,
			expectUnreadyPods:   sets.New[string]("lucretius"),
			expectMissingPods:   sets.New[string](),
			expectIgnoredPods:   sets.New[string](),
		}, {
			name: "count in a ready pod without fresh metrics after initialization period - CPU",
			pods: []*v1.Pod{
				{
					ObjectMeta: metav1.ObjectMeta{
						Name: "bentham",
					},
					Status: v1.PodStatus{
						Phase: v1.PodRunning,
						StartTime: &metav1.Time{
							Time: time.Now().Add(-3 * time.Minute),
						},
						Conditions: []v1.PodCondition{
							{
								Type:               v1.PodReady,
								LastTransitionTime: metav1.Time{Time: time.Now().Add(-3 * time.Minute)},
								Status:             v1.ConditionTrue,
							},
						},
					},
				},
			},
			metrics: metricsclient.PodMetricsInfo{
				"bentham": metricsclient.PodMetric{Value: 1, Timestamp: time.Now().Add(-2 * time.Minute), Window: time.Minute},
			},
			resource:            v1.ResourceCPU,
			expectReadyPodCount: 1,
			expectUnreadyPods:   sets.New[string](),
			expectMissingPods:   sets.New[string](),
			expectIgnoredPods:   sets.New[string](),
		}, {
			name: "count in an unready pod that was ready after initialization period - CPU",
			pods: []*v1.Pod{
				{
					ObjectMeta: metav1.ObjectMeta{
						Name: "lucretius",
					},
					Status: v1.PodStatus{
						Phase: v1.PodRunning,
						StartTime: &metav1.Time{
							Time: time.Now().Add(-10 * time.Minute),
						},
						Conditions: []v1.PodCondition{
							{
								Type:               v1.PodReady,
								LastTransitionTime: metav1.Time{Time: time.Now().Add(-9 * time.Minute)},
								Status:             v1.ConditionFalse,
							},
						},
					},
				},
			},
			metrics: metricsclient.PodMetricsInfo{
				"lucretius": metricsclient.PodMetric{Value: 1},
			},
			resource:            v1.ResourceCPU,
			expectReadyPodCount: 1,
			expectUnreadyPods:   sets.New[string](),
			expectMissingPods:   sets.New[string](),
			expectIgnoredPods:   sets.New[string](),
		}, {
			name: "unready pod that has never been ready after initialization period - CPU",
			pods: []*v1.Pod{
				{
					ObjectMeta: metav1.ObjectMeta{
						Name: "lucretius",
					},
					Status: v1.PodStatus{
						Phase: v1.PodRunning,
						StartTime: &metav1.Time{
							Time: time.Now().Add(-10 * time.Minute),
						},
						Conditions: []v1.PodCondition{
							{
								Type:               v1.PodReady,
								LastTransitionTime: metav1.Time{Time: time.Now().Add(-9*time.Minute - 50*time.Second)},
								Status:             v1.ConditionFalse,
							},
						},
					},
				},
			},
			metrics: metricsclient.PodMetricsInfo{
				"lucretius": metricsclient.PodMetric{Value: 1},
			},
			resource:            v1.ResourceCPU,
			expectReadyPodCount: 1,
			expectUnreadyPods:   sets.New[string](),
			expectMissingPods:   sets.New[string](),
			expectIgnoredPods:   sets.New[string](),
		}, {
			name: "a missing pod",
			pods: []*v1.Pod{
				{
					ObjectMeta: metav1.ObjectMeta{
						Name: "epicurus",
					},
					Status: v1.PodStatus{
						Phase: v1.PodRunning,
						StartTime: &metav1.Time{
							Time: time.Now().Add(-3 * time.Minute),
						},
					},
				},
			},
			metrics:             metricsclient.PodMetricsInfo{},
			resource:            v1.ResourceCPU,
			expectReadyPodCount: 0,
			expectUnreadyPods:   sets.New[string](),
			expectMissingPods:   sets.New[string]("epicurus"),
			expectIgnoredPods:   sets.New[string](),
		}, {
			name: "several pods",
			pods: []*v1.Pod{
				{
					ObjectMeta: metav1.ObjectMeta{
						Name: "lucretius",
					},
					Status: v1.PodStatus{
						Phase: v1.PodRunning,
						StartTime: &metav1.Time{
							Time: time.Now(),
						},
					},
				},
				{
					ObjectMeta: metav1.ObjectMeta{
						Name: "niccolo",
					},
					Status: v1.PodStatus{
						Phase: v1.PodRunning,
						StartTime: &metav1.Time{
							Time: time.Now().Add(-3 * time.Minute),
						},
						Conditions: []v1.PodCondition{
							{
								Type:               v1.PodReady,
								LastTransitionTime: metav1.Time{Time: time.Now().Add(-3 * time.Minute)},
								Status:             v1.ConditionTrue,
							},
						},
					},
				},
				{
					ObjectMeta: metav1.ObjectMeta{
						Name: "epicurus",
					},
					Status: v1.PodStatus{
						Phase: v1.PodRunning,
						StartTime: &metav1.Time{
							Time: time.Now().Add(-3 * time.Minute),
						},
					},
				},
			},
			metrics: metricsclient.PodMetricsInfo{
				"lucretius": metricsclient.PodMetric{Value: 1},
				"niccolo":   metricsclient.PodMetric{Value: 1},
			},
			resource:            v1.ResourceCPU,
			expectReadyPodCount: 1,
			expectUnreadyPods:   sets.New[string]("lucretius"),
			expectMissingPods:   sets.New[string]("epicurus"),
			expectIgnoredPods:   sets.New[string](),
		}, {
			name: "pending pods are unreadied",
			pods: []*v1.Pod{
				{
					ObjectMeta: metav1.ObjectMeta{
						Name: "unscheduled",
					},
					Status: v1.PodStatus{
						Phase: v1.PodPending,
					},
				},
			},
			metrics:             metricsclient.PodMetricsInfo{},
			resource:            v1.ResourceCPU,
			expectReadyPodCount: 0,
			expectUnreadyPods:   sets.New[string]("unscheduled"),
			expectMissingPods:   sets.New[string](),
			expectIgnoredPods:   sets.New[string](),
		}, {
			name: "ignore pods with deletion timestamps",
			pods: []*v1.Pod{
				{
					ObjectMeta: metav1.ObjectMeta{
						Name:              "deleted",
						DeletionTimestamp: &metav1.Time{Time: time.Unix(1, 0)},
					},
					Status: v1.PodStatus{
						Phase: v1.PodPending,
					},
				},
			},
			metrics: metricsclient.PodMetricsInfo{
				"deleted": metricsclient.PodMetric{Value: 1},
			},
			resource:            v1.ResourceCPU,
			expectReadyPodCount: 0,
			expectUnreadyPods:   sets.New[string](),
			expectMissingPods:   sets.New[string](),
			expectIgnoredPods:   sets.New[string]("deleted"),
		}, {
			name: "ignore pods in a failed state",
			pods: []*v1.Pod{
				{
					ObjectMeta: metav1.ObjectMeta{
						Name: "failed",
					},
					Status: v1.PodStatus{
						Phase: v1.PodFailed,
					},
				},
			},
			metrics: metricsclient.PodMetricsInfo{
				"failed": metricsclient.PodMetric{Value: 1},
			},
			resource:            v1.ResourceCPU,
			expectReadyPodCount: 0,
			expectUnreadyPods:   sets.New[string](),
			expectMissingPods:   sets.New[string](),
			expectIgnoredPods:   sets.New[string]("failed"),
		}, {
			name: "ignore pods in a succeeded state",
			pods: []*v1.Pod{
				{
					ObjectMeta: metav1.ObjectMeta{
						Name: "succeeded",
					},
					Status: v1.PodStatus{
						Phase: v1.PodSucceeded,
					},
				},
			},
			metrics: metricsclient.PodMetricsInfo{
				"succeeded": metricsclient.PodMetric{Value: 1},
			},
			resource:            v1.ResourceCPU,
			expectReadyPodCount: 0,
			expectUnreadyPods:   sets.New[string](),
			expectMissingPods:   sets.New[string](),
			expectIgnoredPods:   sets.New[string]("succeeded"),
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			readyPodCount, unreadyPods, missingPods, ignoredPods := groupPods(tc.pods, tc.metrics, tc.resource, defaultTestingCPUInitializationPeriod, defaultTestingDelayOfInitialReadinessStatus)
			if readyPodCount != tc.expectReadyPodCount {
				t.Errorf("%s got readyPodCount %d, expected %d", tc.name, readyPodCount, tc.expectReadyPodCount)
			}
			if !unreadyPods.Equal(tc.expectUnreadyPods) {
				t.Errorf("%s got unreadyPods %v, expected %v", tc.name, unreadyPods, tc.expectUnreadyPods)
			}
			if !missingPods.Equal(tc.expectMissingPods) {
				t.Errorf("%s got missingPods %v, expected %v", tc.name, missingPods, tc.expectMissingPods)
			}
			if !ignoredPods.Equal(tc.expectIgnoredPods) {
				t.Errorf("%s got ignoredPods %v, expected %v", tc.name, ignoredPods, tc.expectIgnoredPods)
			}
		})
	}
}

func TestCalculateRequests(t *testing.T) {
	containerRestartPolicyAlways := v1.ContainerRestartPolicyAlways
	testPod := "test-pod"

	tests := []struct {
		name                              string
		pods                              []*v1.Pod
		container                         string
		resource                          v1.ResourceName
		enablePodLevelResources           bool
		enableDRANodeAllocatableResources bool
		expectedRequests                  map[string]int64
		expectedError                     error
	}{
		{
			name:             "void",
			pods:             []*v1.Pod{},
			container:        "",
			resource:         v1.ResourceCPU,
			expectedRequests: map[string]int64{},
			expectedError:    nil,
		},
		{
			name: "Sum container requests if pod-level feature is disabled",
			pods: []*v1.Pod{{
				ObjectMeta: metav1.ObjectMeta{
					Name:      testPod,
					Namespace: testNamespace,
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{Name: "container1", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(100, resource.DecimalSI)}}},
						{Name: "container2", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(50, resource.DecimalSI)}}},
					},
				},
			}},
			container:        "",
			resource:         v1.ResourceCPU,
			expectedRequests: map[string]int64{testPod: 150},
			expectedError:    nil,
		},
		{
			name:                    "Pod-level resources are enabled, but not set: fallback to sum container requests",
			enablePodLevelResources: true,
			pods: []*v1.Pod{{
				ObjectMeta: metav1.ObjectMeta{
					Name:      testPod,
					Namespace: testNamespace,
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{Name: "container1", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(100, resource.DecimalSI)}}},
						{Name: "container2", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(50, resource.DecimalSI)}}},
					},
				},
			}},
			container:        "",
			resource:         v1.ResourceCPU,
			expectedRequests: map[string]int64{testPod: 150},
			expectedError:    nil,
		},
		{
			name:                    "Pod-level resources override container requests when feature enabled and pod resources specified",
			enablePodLevelResources: true,
			pods: []*v1.Pod{{

				ObjectMeta: metav1.ObjectMeta{
					Name:      testPod,
					Namespace: testNamespace,
				},
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(800, resource.DecimalSI)},
					},
					Containers: []v1.Container{
						{Name: "container1", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(100, resource.DecimalSI)}}},
						{Name: "container2", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(50, resource.DecimalSI)}}},
					},
				},
			}},
			container:        "",
			resource:         v1.ResourceCPU,
			expectedRequests: map[string]int64{testPod: 800},
			expectedError:    nil,
		},
		{
			name: "Fail if at least one of the containers is missing requests and pod-level feature/requests are not set",
			pods: []*v1.Pod{{
				ObjectMeta: metav1.ObjectMeta{
					Name:      testPod,
					Namespace: testNamespace,
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{Name: "container1"},
						{Name: "container2", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(50, resource.DecimalSI)}}},
					},
				},
			}},
			container:        "",
			resource:         v1.ResourceCPU,
			expectedRequests: nil,
			expectedError:    fmt.Errorf("missing request for %s in container %s of Pod %s", v1.ResourceCPU, "container1", testPod),
		},
		{
			name:                    "Pod-level resources override missing container requests when feature enabled and pod resources specified",
			enablePodLevelResources: true,
			pods: []*v1.Pod{{
				ObjectMeta: metav1.ObjectMeta{
					Name:      testPod,
					Namespace: testNamespace,
				},
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(800, resource.DecimalSI)},
					},
					Containers: []v1.Container{
						{Name: "container1"},
						{Name: "container2", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(50, resource.DecimalSI)}}},
					},
				},
			}},
			container:        "",
			resource:         v1.ResourceCPU,
			expectedRequests: map[string]int64{testPod: 800},
			expectedError:    nil,
		},
		{
			name:                    "Pod-level requests set only for cpu: memory falls back to the sum of container requests",
			enablePodLevelResources: true,
			pods: []*v1.Pod{{
				ObjectMeta: metav1.ObjectMeta{
					Name:      testPod,
					Namespace: testNamespace,
				},
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(800, resource.DecimalSI)},
					},
					Containers: []v1.Container{
						{Name: "container1", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("100Mi")}}},
						{Name: "container2", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("50Mi")}}},
					},
				},
			}},
			container:        "",
			resource:         v1.ResourceMemory,
			expectedRequests: map[string]int64{testPod: 150 * 1024 * 1024 * 1000}, // 150Mi as a milli-value
			expectedError:    nil,
		},
		{
			name:                    "Pod-level requests set only for cpu: cpu still uses the pod-level request",
			enablePodLevelResources: true,
			pods: []*v1.Pod{{
				ObjectMeta: metav1.ObjectMeta{
					Name:      testPod,
					Namespace: testNamespace,
				},
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(800, resource.DecimalSI)},
					},
					Containers: []v1.Container{
						{Name: "container1", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("100Mi")}}},
						{Name: "container2", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("50Mi")}}},
					},
				},
			}},
			container:        "",
			resource:         v1.ResourceCPU,
			expectedRequests: map[string]int64{testPod: 800},
			expectedError:    nil,
		},
		{
			name:                    "Pod-level requests set only for cpu: memory missing from a container is an error",
			enablePodLevelResources: true,
			pods: []*v1.Pod{{
				ObjectMeta: metav1.ObjectMeta{
					Name:      testPod,
					Namespace: testNamespace,
				},
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(800, resource.DecimalSI)},
					},
					Containers: []v1.Container{
						{Name: "container1"},
						{Name: "container2", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("50Mi")}}},
					},
				},
			}},
			container:        "",
			resource:         v1.ResourceMemory,
			expectedRequests: nil,
			expectedError:    fmt.Errorf("missing request for %s in container %s of Pod %s", v1.ResourceMemory, "container1", testPod),
		},
		{
			name: "Container: if a container name is specified, calculate requests only for that container",
			pods: []*v1.Pod{{
				ObjectMeta: metav1.ObjectMeta{
					Name:      testPod,
					Namespace: testNamespace,
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{Name: "container1", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(100, resource.DecimalSI)}}},
						{Name: "container2", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(50, resource.DecimalSI)}}},
					},
				},
			}},
			container:        "container1",
			resource:         v1.ResourceCPU,
			expectedRequests: map[string]int64{testPod: 100},
			expectedError:    nil,
		},
		{
			name:                    "Container: if a container name is specified, calculate requests only for that container and ignore pod-level requests",
			enablePodLevelResources: true,
			pods: []*v1.Pod{{
				ObjectMeta: metav1.ObjectMeta{
					Name:      testPod,
					Namespace: testNamespace,
				},
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(800, resource.DecimalSI)},
					},
					Containers: []v1.Container{
						{Name: "container1", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(100, resource.DecimalSI)}}},
						{Name: "container2", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(50, resource.DecimalSI)}}},
					},
				},
			}},
			container:        "container1",
			resource:         v1.ResourceCPU,
			expectedRequests: map[string]int64{testPod: 100},
			expectedError:    nil,
		},
		{
			name: "pod with restartable init containers",
			pods: []*v1.Pod{{
				ObjectMeta: metav1.ObjectMeta{
					Name:      testPod,
					Namespace: testNamespace,
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{Name: "container1", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(100, resource.DecimalSI)}}},
					},
					InitContainers: []v1.Container{
						{Name: "init-container1", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(20, resource.DecimalSI)}}},
						{Name: "restartable-container1", RestartPolicy: &containerRestartPolicyAlways, Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(50, resource.DecimalSI)}}},
					},
				},
			}},
			container:        "",
			resource:         v1.ResourceCPU,
			expectedRequests: map[string]int64{testPod: 150},
			expectedError:    nil,
		},
		{
			name:                    "Pod-level resources exclude overhead when calculating requests",
			enablePodLevelResources: true,
			pods: []*v1.Pod{{
				ObjectMeta: metav1.ObjectMeta{
					Name:      testPod,
					Namespace: testNamespace,
				},
				Spec: v1.PodSpec{
					Overhead: v1.ResourceList{
						v1.ResourceCPU: *resource.NewMilliQuantity(200, resource.DecimalSI),
					},
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(800, resource.DecimalSI)},
					},
					Containers: []v1.Container{
						{Name: "container1"},
					},
				},
			}},
			container:        "",
			resource:         v1.ResourceCPU,
			expectedRequests: map[string]int64{testPod: 800},
			expectedError:    nil,
		},
		{
			name:                    "Container requests exclude overhead when calculating requests",
			enablePodLevelResources: true,
			pods: []*v1.Pod{{
				ObjectMeta: metav1.ObjectMeta{
					Name:      testPod,
					Namespace: testNamespace,
				},
				Spec: v1.PodSpec{
					Overhead: v1.ResourceList{
						v1.ResourceCPU: *resource.NewMilliQuantity(200, resource.DecimalSI),
					},
					Containers: []v1.Container{
						{Name: "container1", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(100, resource.DecimalSI)}}},
					},
				},
			}},
			container:        "",
			resource:         v1.ResourceCPU,
			expectedRequests: map[string]int64{testPod: 100},
			expectedError:    nil,
		},
		{
			name:                    "Pod-level request set only for another resource: fail if a container is missing the request",
			enablePodLevelResources: true,
			pods: []*v1.Pod{{
				ObjectMeta: metav1.ObjectMeta{
					Name:      testPod,
					Namespace: testNamespace,
				},
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
					},
					Containers: []v1.Container{
						{Name: "container1"},
						{Name: "container2", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(50, resource.DecimalSI)}}},
					},
				},
			}},
			container:        "",
			resource:         v1.ResourceCPU,
			expectedRequests: nil,
			expectedError:    fmt.Errorf("missing request for %s in container %s of Pod %s", v1.ResourceCPU, "container1", testPod),
		},
		{
			name:                    "Pod-level request set only for another resource: sum container requests, ignoring non-restartable init containers",
			enablePodLevelResources: true,
			pods: []*v1.Pod{{
				ObjectMeta: metav1.ObjectMeta{
					Name:      testPod,
					Namespace: testNamespace,
				},
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceMemory: resource.MustParse("1Gi")},
					},
					Containers: []v1.Container{
						{Name: "container1", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(100, resource.DecimalSI)}}},
					},
					InitContainers: []v1.Container{
						{Name: "init-container1", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(500, resource.DecimalSI)}}},
					},
				},
			}},
			container:        "",
			resource:         v1.ResourceCPU,
			expectedRequests: map[string]int64{testPod: 100},
			expectedError:    nil,
		},
		{
			name:                              "DRA node allocatable resources added to container spec requests",
			enableDRANodeAllocatableResources: true,
			pods: []*v1.Pod{{
				ObjectMeta: metav1.ObjectMeta{
					Name:      testPod,
					Namespace: testNamespace,
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{Name: "container1", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(100, resource.DecimalSI)}}},
						{Name: "container2", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(50, resource.DecimalSI)}}},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("400m")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("400m")},
						},
						{
							ContainerName: "container1",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("25m")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("375m")},
						},
						{
							ContainerName: "container2",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("25m")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("375m")},
						},
					},
				},
			}},
			container:        "",
			resource:         v1.ResourceCPU,
			expectedRequests: map[string]int64{testPod: 550},
			expectedError:    nil,
		},
		{
			name:                              "DRA-only pod with no pod.spec CPU request succeeds when DRANodeAllocatableResources enabled",
			enableDRANodeAllocatableResources: true,
			pods: []*v1.Pod{{
				ObjectMeta: metav1.ObjectMeta{
					Name:      testPod,
					Namespace: testNamespace,
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{Name: "container1"},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("400m")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("400m")},
						},
						{
							ContainerName: "container1",
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("400m")},
						},
					},
				},
			}},
			container:        "",
			resource:         v1.ResourceCPU,
			expectedRequests: map[string]int64{testPod: 400},
			expectedError:    nil,
		},
		{
			name:                              "DRA-only pod fails when DRANodeAllocatableResources is disabled",
			enableDRANodeAllocatableResources: false,
			pods: []*v1.Pod{{
				ObjectMeta: metav1.ObjectMeta{
					Name:      testPod,
					Namespace: testNamespace,
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{Name: "container1"},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("400m")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("400m")},
						},
						{
							ContainerName: "container1",
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("400m")},
						},
					},
				},
			}},
			container:        "",
			resource:         v1.ResourceCPU,
			expectedRequests: nil,
			expectedError:    fmt.Errorf("missing request for %s in container %s of Pod %s", v1.ResourceCPU, "container1", testPod),
		},
		{
			name:                              "Multi-container pod fails if one container lacks both spec and DRA request",
			enableDRANodeAllocatableResources: true,
			pods: []*v1.Pod{{
				ObjectMeta: metav1.ObjectMeta{
					Name:      testPod,
					Namespace: testNamespace,
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{Name: "container1"},
						{Name: "container2"},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("400m")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("400m")},
						},
						{
							ContainerName: "container1",
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("400m")},
						},
					},
				},
			}},
			container:        "",
			resource:         v1.ResourceCPU,
			expectedRequests: nil,
			expectedError:    fmt.Errorf("missing request for %s in container %s of Pod %s", v1.ResourceCPU, "container2", testPod),
		},
		{
			name:                              "Pod-level resources cover DRA without double-counting",
			enablePodLevelResources:           true,
			enableDRANodeAllocatableResources: true,
			pods: []*v1.Pod{{
				ObjectMeta: metav1.ObjectMeta{
					Name:      testPod,
					Namespace: testNamespace,
				},
				Spec: v1.PodSpec{
					Resources: &v1.ResourceRequirements{
						Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(800, resource.DecimalSI)},
					},
					Containers: []v1.Container{
						{Name: "container1", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(100, resource.DecimalSI)}}},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("400m")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("400m")},
						},
						{
							ContainerName: "container1",
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("400m")},
						},
					},
				},
			}},
			container:        "",
			resource:         v1.ResourceCPU,
			expectedRequests: map[string]int64{testPod: 800},
			expectedError:    nil,
		},
		{
			name:                              "Container includes DRA allocation for target container",
			enableDRANodeAllocatableResources: true,
			pods: []*v1.Pod{{
				ObjectMeta: metav1.ObjectMeta{
					Name:      testPod,
					Namespace: testNamespace,
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{Name: "container1", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(100, resource.DecimalSI)}}},
						{Name: "container2", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(50, resource.DecimalSI)}}},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("300m")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("300m")},
						},
						{
							ContainerName: "container1",
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("300m")},
						},
					},
				},
			}},
			container:        "container1",
			resource:         v1.ResourceCPU,
			expectedRequests: map[string]int64{testPod: 400},
			expectedError:    nil,
		},
		{
			name:                              "DRA-only target container with no spec request",
			enableDRANodeAllocatableResources: true,
			pods: []*v1.Pod{{
				ObjectMeta: metav1.ObjectMeta{
					Name:      testPod,
					Namespace: testNamespace,
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{Name: "container1"},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("300m")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("300m")},
						},
						{
							ContainerName: "container1",
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("300m")},
						},
					},
				},
			}},
			container:        "container1",
			resource:         v1.ResourceCPU,
			expectedRequests: map[string]int64{testPod: 300},
			expectedError:    nil,
		},
		{
			name:                              "shared DRA claim counts in full for the target container",
			enableDRANodeAllocatableResources: true,
			pods: []*v1.Pod{{
				ObjectMeta: metav1.ObjectMeta{
					Name:      testPod,
					Namespace: testNamespace,
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{Name: "container1", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(100, resource.DecimalSI)}}},
						{Name: "container2", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(200, resource.DecimalSI)}}},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("600m")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("600m")},
						},
						{
							ContainerName: "container1",
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("600m")},
						},
						{
							ContainerName: "container2",
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("600m")},
						},
					},
				},
			}},
			container:        "container1",
			resource:         v1.ResourceCPU,
			expectedRequests: map[string]int64{testPod: 700}, // 100m spec + 600m claim
			expectedError:    nil,
		},
		{
			name:                              "shared DRA claim counted once for pod",
			enableDRANodeAllocatableResources: true,
			pods: []*v1.Pod{{
				ObjectMeta: metav1.ObjectMeta{
					Name:      testPod,
					Namespace: testNamespace,
				},
				Spec: v1.PodSpec{
					Containers: []v1.Container{
						{Name: "container1", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(100, resource.DecimalSI)}}},
						{Name: "container2"},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("600m")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("600m")},
						},
						{
							ContainerName: "container1",
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("600m")},
						},
						{
							ContainerName: "container2",
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("600m")},
						},
					},
				},
			}},
			container:        "",
			resource:         v1.ResourceCPU,
			expectedRequests: map[string]int64{testPod: 700}, // 100m spec + 600m claim, once
			expectedError:    nil,
		},
		{
			name:                              "DRA claim used only by plain init container is excluded while sidecar init container claim is included",
			enableDRANodeAllocatableResources: true,
			pods: []*v1.Pod{{
				ObjectMeta: metav1.ObjectMeta{
					Name:      testPod,
					Namespace: testNamespace,
				},
				Spec: v1.PodSpec{
					InitContainers: []v1.Container{
						{Name: "init1", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(500, resource.DecimalSI)}}},
						{Name: "sidecar1", RestartPolicy: &containerRestartPolicyAlways, Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(200, resource.DecimalSI)}}},
					},
					Containers: []v1.Container{
						{Name: "container1", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(100, resource.DecimalSI)}}},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("2300m")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("2300m")},
						},
						{
							ContainerName: "init1",
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("2000m")},
						},
						{
							ContainerName: "sidecar1",
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("300m")},
						},
					},
				},
			}},
			container:        "",
			resource:         v1.ResourceCPU,
			expectedRequests: map[string]int64{testPod: 600}, // 100m container1 + 200m sidecar1 + 300m sidecar-claim (init-only-claim excluded)
			expectedError:    nil,
		},
		{
			name:                              "per-container overhead of a sidecar claim counts once when a claim used only by a plain init container is excluded",
			enableDRANodeAllocatableResources: true,
			pods: []*v1.Pod{{
				ObjectMeta: metav1.ObjectMeta{
					Name:      testPod,
					Namespace: testNamespace,
				},
				Spec: v1.PodSpec{
					InitContainers: []v1.Container{
						{Name: "init1", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(500, resource.DecimalSI)}}},
						{Name: "sidecar1", RestartPolicy: &containerRestartPolicyAlways, Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(200, resource.DecimalSI)}}},
					},
					Containers: []v1.Container{
						{Name: "container1", Resources: v1.ResourceRequirements{Requests: v1.ResourceList{v1.ResourceCPU: *resource.NewMilliQuantity(100, resource.DecimalSI)}}},
					},
				},
				Status: v1.PodStatus{
					ExtraNodeAllocatableResources: []v1.ExtraNodeAllocatableResource{
						{
							ContainerName: "",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("2350m")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("2350m")},
						},
						{
							ContainerName: "init1",
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("2000m")},
						},
						{
							ContainerName: "sidecar1",
							Requests:      v1.ResourceList{v1.ResourceCPU: resource.MustParse("50m")},
							Limits:        v1.ResourceList{v1.ResourceCPU: resource.MustParse("350m")},
						},
					},
				},
			}},
			container:        "",
			resource:         v1.ResourceCPU,
			expectedRequests: map[string]int64{testPod: 650}, // 100m container1 + 200m sidecar1 + 50m sidecar1 per-container + 300m sidecar-claim mapping
			expectedError:    nil,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if !tc.enablePodLevelResources {
				featuregatetesting.SetFeatureGateEmulationVersionDuringTest(t, utilfeature.DefaultFeatureGate, version.MustParse("1.37"))
			}
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.PodLevelResources, tc.enablePodLevelResources)
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DRANodeAllocatableResources, tc.enableDRANodeAllocatableResources)

			requests, err := calculateRequests(tc.pods, tc.container, tc.resource)
			assert.Equal(t, tc.expectedRequests, requests, "requests should be as expected")
			assert.Equal(t, tc.expectedError, err, "error should be as expected")
		})
	}
}
func TestCalculatePodRequestsFromContainers_NonExistentContainer(t *testing.T) {
	pod := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "test-pod",
			Namespace: testNamespace,
		},
		Spec: v1.PodSpec{
			Containers: []v1.Container{
				{
					Name: "container1",
					Resources: v1.ResourceRequirements{
						Requests: v1.ResourceList{
							v1.ResourceCPU: resource.MustParse("100m"),
						},
					},
				},
			},
		},
	}

	request, err := calculatePodRequestsFromContainers(pod, "non-existent-container", v1.ResourceCPU, false)

	require.Error(t, err, "expected error for non-existent container")
	expectedErr := "container non-existent-container not found in Pod test-pod"
	assert.Equal(t, expectedErr, err.Error(), "error message should match expected format")
	assert.Equal(t, int64(0), request, "request should be 0 when container does not exist")
}

// TestGetPerPodUsage tests the per-pod usage helper function.
func TestGetPerPodUsage(t *testing.T) {
	cases := []struct {
		name           string
		usage          int64
		statusReplicas int32
		expected       int64
	}{
		{
			name:           "zero replicas returns zero",
			usage:          20000,
			statusReplicas: 0,
			expected:       0,
		},
		{
			name:           "normal division with ceiling",
			usage:          1000,
			statusReplicas: 3,
			expected:       334,
		},
		{
			name:           "overflow returns MaxInt64",
			usage:          math.MaxInt64,
			statusReplicas: 1,
			expected:       math.MaxInt64,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			actual := getPerPodUsage(tc.usage, tc.statusReplicas)
			assert.Equal(t, tc.expected, actual, "unexpected usage value")
		})
	}
}

func TestCeilToInt32(t *testing.T) {
	testCases := []struct {
		name     string
		input    float64
		expected int32
	}{
		{name: "rounds up", input: 1.1, expected: 2},
		{name: "rounds up for negatives", input: -1.9, expected: -1},
		{name: "ceiling crosses max int32", input: float64(math.MaxInt32) + 0.5, expected: math.MaxInt32},
		{name: "positive overflow", input: 5e9, expected: math.MaxInt32},
		{name: "positive infinity", input: math.Inf(1), expected: math.MaxInt32},
		{name: "negative overflow", input: -5e9, expected: math.MinInt32},
		{name: "negative infinity", input: math.Inf(-1), expected: math.MinInt32},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			if got := ceilToInt32(tc.input); got != tc.expected {
				t.Errorf("ceilToInt32(%v) = %d, want %d", tc.input, got, tc.expected)
			}
		})
	}
}
