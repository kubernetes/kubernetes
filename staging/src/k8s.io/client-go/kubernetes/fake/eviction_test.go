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

package fake

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	corev1 "k8s.io/api/core/v1"
	policyv1 "k8s.io/api/policy/v1"
	policyv1beta1 "k8s.io/api/policy/v1beta1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
)

func makeEvictionTestPod(name string) *corev1.Pod {
	return &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: "default"}}
}

func listEvictionTestPods(t *testing.T, client *Clientset) []string {
	pods, err := client.CoreV1().Pods("default").List(context.Background(), metav1.ListOptions{})
	require.NoError(t, err)
	names := make([]string, 0, len(pods.Items))
	for _, pod := range pods.Items {
		names = append(names, pod.Name)
	}
	return names
}

func TestSimpleClientsetEvictionDeletesPod(t *testing.T) {
	testEvictionDeletesPod(t, func(pods ...*corev1.Pod) *Clientset {
		objs := make([]runtime.Object, 0, len(pods))
		for _, pod := range pods {
			objs = append(objs, pod)
		}
		return NewSimpleClientset(objs...)
	})
}

func TestClientsetEvictionDeletesPod(t *testing.T) {
	testEvictionDeletesPod(t, func(pods ...*corev1.Pod) *Clientset {
		objs := make([]runtime.Object, 0, len(pods))
		for _, pod := range pods {
			objs = append(objs, pod)
		}
		return NewClientset(objs...)
	})
}

// testEvictionDeletesPod verifies that evicting a pod through every client
// path removes the pod from the tracker, like the real API server does.
func testEvictionDeletesPod(t *testing.T, newClientset func(pods ...*corev1.Pod) *Clientset) {
	ctx := context.Background()

	for _, tc := range []struct {
		name     string
		podName  string
		eviction func(client *Clientset, name string) error
	}{
		{
			name:    "core/v1 client, policy/v1 eviction",
			podName: "pod-core-v1",
			eviction: func(client *Clientset, name string) error {
				return client.CoreV1().Pods("default").EvictV1(ctx, &policyv1.Eviction{ObjectMeta: metav1.ObjectMeta{Name: name}})
			},
		},
		{
			name:    "core/v1 client, policy/v1beta1 eviction",
			podName: "pod-core-v1beta1",
			eviction: func(client *Clientset, name string) error {
				return client.CoreV1().Pods("default").EvictV1beta1(ctx, &policyv1beta1.Eviction{ObjectMeta: metav1.ObjectMeta{Name: name}})
			},
		},
		{
			name:    "core/v1 client, deprecated Evict",
			podName: "pod-core-deprecated",
			eviction: func(client *Clientset, name string) error {
				return client.CoreV1().Pods("default").Evict(ctx, &policyv1beta1.Eviction{ObjectMeta: metav1.ObjectMeta{Name: name}})
			},
		},
		{
			name:    "policy/v1 client",
			podName: "pod-policy-v1",
			eviction: func(client *Clientset, name string) error {
				return client.PolicyV1().Evictions("default").Evict(ctx, &policyv1.Eviction{ObjectMeta: metav1.ObjectMeta{Name: name}})
			},
		},
		{
			name:    "policy/v1beta1 client",
			podName: "pod-policy-v1beta1",
			eviction: func(client *Clientset, name string) error {
				return client.PolicyV1beta1().Evictions("default").Evict(ctx, &policyv1beta1.Eviction{ObjectMeta: metav1.ObjectMeta{Name: name}})
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			client := newClientset(makeEvictionTestPod(tc.podName))
			require.NoError(t, tc.eviction(client, tc.podName))
			assert.Empty(t, listEvictionTestPods(t, client))
		})
	}

	t.Run("evicting a missing pod returns an error", func(t *testing.T) {
		client := newClientset(makeEvictionTestPod("pod-1"))
		require.Error(t, client.CoreV1().Pods("default").EvictV1(ctx, &policyv1.Eviction{ObjectMeta: metav1.ObjectMeta{Name: "pod-does-not-exist"}}))
		assert.Equal(t, []string{"pod-1"}, listEvictionTestPods(t, client))
	})

	t.Run("dry-run eviction keeps the pod", func(t *testing.T) {
		client := newClientset(makeEvictionTestPod("pod-1"))
		require.NoError(t, client.CoreV1().Pods("default").EvictV1(ctx, &policyv1.Eviction{
			ObjectMeta:    metav1.ObjectMeta{Name: "pod-1"},
			DeleteOptions: &metav1.DeleteOptions{DryRun: []string{metav1.DryRunAll}},
		}))
		assert.Equal(t, []string{"pod-1"}, listEvictionTestPods(t, client))
	})
}

func TestSimpleClientsetEvictionRecordsSingleAction(t *testing.T) {
	ctx := context.Background()
	client := NewSimpleClientset(makeEvictionTestPod("pod-1"))

	require.NoError(t, client.CoreV1().Pods("default").EvictV1(ctx, &policyv1.Eviction{ObjectMeta: metav1.ObjectMeta{Name: "pod-1"}}))

	actions := client.Actions()
	require.Len(t, actions, 1)
	assert.Equal(t, "create", actions[0].GetVerb())
	assert.Equal(t, "pods", actions[0].GetResource().Resource)
	assert.Equal(t, "eviction", actions[0].GetSubresource())
}
