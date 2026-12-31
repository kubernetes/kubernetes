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

package topologymanager

import (
	"testing"

	cadvisorapi "github.com/google/cadvisor/lib/model"
	"github.com/stretchr/testify/require"

	"k8s.io/component-base/metrics/legacyregistry"
	"k8s.io/ktesting"
	"k8s.io/kubernetes/pkg/kubelet/metrics"
)

// gatherNUMAAlignmentScopes returns the value of every series of the given
// alignment metric reported for the NUMA node boundary, keyed by its scope.
func gatherNUMAAlignmentScopes(t *testing.T, metricName string) map[string]float64 {
	t.Helper()
	families, err := legacyregistry.DefaultGatherer.Gather()
	require.NoError(t, err)

	scopes := map[string]float64{}
	for _, family := range families {
		if family.GetName() != metricName {
			continue
		}
		for _, metric := range family.GetMetric() {
			labels := map[string]string{}
			for _, label := range metric.GetLabel() {
				labels[label.GetName()] = label.GetValue()
			}
			if labels["boundary"] == metrics.AlignedNUMANode {
				scopes[labels["scope"]] = metric.GetCounter().GetValue()
			}
		}
	}
	return scopes
}

func TestStartInitializesAlignmentMetrics(t *testing.T) {
	alignedName := metrics.KubeletSubsystem + "_" + metrics.ContainerAlignedComputeResourcesNameKey
	failureName := metrics.KubeletSubsystem + "_" + metrics.ContainerAlignedComputeResourcesFailureNameKey
	zeroInBothScopes := map[string]float64{
		metrics.AlignScopeContainer: 0,
		metrics.AlignScopePod:       0,
	}

	testCases := []struct {
		name     string
		policy   string
		expected map[string]float64
	}{
		{
			name:     "none policy reports no alignment",
			policy:   PolicyNone,
			expected: map[string]float64{},
		},
		{
			name:     "best-effort policy",
			policy:   PolicyBestEffort,
			expected: zeroInBothScopes,
		},
		{
			name:     "restricted policy",
			policy:   PolicyRestricted,
			expected: zeroInBothScopes,
		},
		{
			name:     "single-numa-node policy",
			policy:   PolicySingleNumaNode,
			expected: zeroInBothScopes,
		},
	}

	// The kubelet creates the manager first, registers the metrics next and
	// starts the manager at the end. The test cannot follow this order: the
	// metrics are registered once per process and cannot be unregistered, so
	// only the first manager created in the test binary could see them not
	// registered. The metrics are registered up front instead, so that every
	// test case runs in the same conditions.
	metrics.Register()

	const delta = 0.001
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			logger, _ := ktesting.NewTestContext(t)
			metrics.ContainerAlignedComputeResources.Reset()
			metrics.ContainerAlignedComputeResourcesFailure.Reset()

			mngr, err := NewManager(logger, []cadvisorapi.Node{{Id: 0}, {Id: 1}}, tc.policy, ContainerTopologyScope, nil)
			require.NoError(t, err)

			// Creating the manager must not initialize the metrics, because in
			// the kubelet they are not registered yet at that point.
			require.Empty(t, gatherNUMAAlignmentScopes(t, alignedName), "aligned resources before the start")
			require.Empty(t, gatherNUMAAlignmentScopes(t, failureName), "alignment failures before the start")

			mngr.Start()

			require.InDeltaMapValues(t, tc.expected, gatherNUMAAlignmentScopes(t, alignedName), delta, "aligned resources after the start")
			require.InDeltaMapValues(t, tc.expected, gatherNUMAAlignmentScopes(t, failureName), delta, "alignment failures after the start")
		})
	}
}
