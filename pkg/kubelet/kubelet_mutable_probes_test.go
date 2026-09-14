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

package kubelet

import (
	"context"
	"fmt"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	v1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/util/wait"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	"k8s.io/ktesting"
	"k8s.io/kubernetes/pkg/features"
	kubecontainer "k8s.io/kubernetes/pkg/kubelet/container"
	"k8s.io/kubernetes/pkg/kubelet/prober/results"
)

type probeSyncRecorder struct {
	SyncHandler
	pods []*v1.Pod
}

func (r *probeSyncRecorder) HandlePodSyncs(_ context.Context, pods []*v1.Pod) {
	r.pods = append(r.pods, pods...)
}

func TestProbeResultValidation(t *testing.T) {
	for _, enabled := range []bool{false, true} {
		for _, kind := range []kubecontainer.ProbeType{kubecontainer.LivenessProbe, kubecontainer.ReadinessProbe, kubecontainer.StartupProbe} {
			t.Run(fmt.Sprintf("enabled=%v/%v", enabled, kind), func(t *testing.T) {
				featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ContainerScopedProbes, true)
				featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DynamicContainers, true)
				featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.MutableContainerProbes, enabled)
				ctx := ktesting.Init(t)
				testKubelet := newTestKubelet(t, false)
				defer testKubelet.Cleanup()
				kl := testKubelet.kubelet
				var cache results.Manager
				switch kind {
				case kubecontainer.LivenessProbe:
					cache = kl.livenessManager
				case kubecontainer.ReadinessProbe:
					cache = kl.readinessManager
				case kubecontainer.StartupProbe:
					cache = kl.startupManager
				}
				pod := &v1.Pod{ObjectMeta: metav1.ObjectMeta{UID: "pod"}}
				kl.podManager.AddPod(pod)
				id := kubecontainer.ContainerID{Type: "test", ID: "container"}
				cache.Set(ctx, id, results.Failure, pod)
				// Invalidate the result after dispatch but before the sync loop consumes it.
				require.Eventually(t, func() bool { return len(cache.Updates()) == 1 }, wait.ForeverTestTimeout, time.Millisecond)
				cache.Remove(id)

				handler := &probeSyncRecorder{SyncHandler: kl}
				kl.syncLoopIteration(ctx, nil, handler, nil, nil, nil)
				if enabled {
					require.Empty(t, handler.pods)
				} else {
					require.Equal(t, []*v1.Pod{pod}, handler.pods)
				}
			})
		}
	}
}
