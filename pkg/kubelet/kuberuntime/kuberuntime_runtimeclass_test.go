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

package kuberuntime

import (
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	v1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes/fake"
	"k8s.io/client-go/util/flowcontrol"
	"k8s.io/ktesting"
	kubecontainer "k8s.io/kubernetes/pkg/kubelet/container"
	containertest "k8s.io/kubernetes/pkg/kubelet/container/testing"
	"k8s.io/kubernetes/pkg/kubelet/runtimeclass"
	rctest "k8s.io/kubernetes/pkg/kubelet/runtimeclass/testing"
)

func TestSyncPodDeletedRuntimeClass(t *testing.T) {
	const className, handler = "test-class", "test-handler"

	for _, tc := range []struct {
		name        string
		hostUsers   *bool
		stopSandbox bool
		expectErr   bool
	}{
		{name: "hostUsers unset"},
		{name: "hostUsers true", hostUsers: new(true)},
		// The handler is still needed to check user namespace support.
		{name: "hostUsers false", hostUsers: new(false), expectErr: true},
		{name: "new sandbox needed", stopSandbox: true, expectErr: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tCtx := ktesting.Init(t)
			client := fake.NewClientset(rctest.NewRuntimeClass(className, handler))
			rcm := runtimeclass.NewManager(client)
			defer rctest.StartManagerSync(tCtx, rcm)()

			fakeRuntime, _, m, err := createTestRuntimeManager(tCtx)
			require.NoError(t, err)
			m.runtimeClassManager = rcm
			m.runtimeHelper = &containertest.FakeRuntimeHelper{RuntimeHandlers: map[string]kubecontainer.RuntimeHandler{
				handler: {Name: handler, SupportsUserNamespaces: true},
			}}

			pod := &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{UID: "12345678", Name: "foo", Namespace: "new"},
				Spec: v1.PodSpec{
					RuntimeClassName: new(className),
					HostUsers:        tc.hostUsers,
					RestartPolicy:    v1.RestartPolicyAlways,
					SecurityContext:  &v1.PodSecurityContext{},
					Containers:       []v1.Container{{Name: "app", Image: "busybox", ImagePullPolicy: v1.PullIfNotPresent}},
				},
			}
			backOff := flowcontrol.NewBackOff(time.Second, time.Minute)
			result := m.SyncPod(tCtx, pod, &kubecontainer.PodStatus{}, nil, backOff, false)
			require.NoError(t, result.Error())
			require.Len(t, fakeRuntime.Containers, 1)

			for id := range fakeRuntime.Containers {
				require.NoError(t, fakeRuntime.StopContainer(tCtx, id, 0))
			}
			if tc.stopSandbox {
				for id := range fakeRuntime.Sandboxes {
					require.NoError(t, fakeRuntime.StopPodSandbox(tCtx, id))
				}
			}
			require.NoError(t, client.NodeV1().RuntimeClasses().Delete(tCtx, className, metav1.DeleteOptions{}))
			require.Eventually(t, func() bool {
				_, err := rcm.LookupRuntimeHandler(pod.Spec.RuntimeClassName)
				return err != nil
			}, 10*time.Second, 10*time.Millisecond, "RuntimeClass deletion not seen")

			runtimePod, err := m.GetPod(tCtx, pod.UID)
			require.NoError(t, err)
			podStatus, err := m.GetPodStatus(tCtx, runtimePod)
			require.NoError(t, err)
			result = m.SyncPod(tCtx, pod, podStatus, nil, backOff, false)
			require.Len(t, fakeRuntime.Sandboxes, 1)
			if tc.expectErr {
				require.ErrorContains(t, result.Error(), "not found")
				require.Len(t, fakeRuntime.Containers, 1)
				return
			}
			require.NoError(t, result.Error())
			require.Len(t, fakeRuntime.Containers, 2, "container was not restarted")
		})
	}
}
