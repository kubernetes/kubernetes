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

package app

import (
	"testing"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/tools/cache"
)

func newTrimTestNode() *corev1.Node {
	return &corev1.Node{
		ObjectMeta: metav1.ObjectMeta{
			Name:          "node1",
			Labels:        map[string]string{"zone": "z1"},
			ManagedFields: []metav1.ManagedFieldsEntry{{Manager: "kubelet"}},
		},
		Spec: corev1.NodeSpec{
			Taints: []corev1.Taint{{Key: "k", Effect: corev1.TaintEffectNoSchedule}},
		},
		Status: corev1.NodeStatus{
			Capacity:   corev1.ResourceList{corev1.ResourceCPU: resource.MustParse("2")},
			Conditions: []corev1.NodeCondition{{Type: corev1.NodeReady, Status: corev1.ConditionTrue}},
			Images:     []corev1.ContainerImage{{Names: []string{"registry/img:v1"}, SizeBytes: 100}},
		},
	}
}

func TestTrimSharedInformerObject(t *testing.T) {
	for _, dropManagedFields := range []bool{false, true} {
		transform := trimSharedInformerObject(dropManagedFields)

		node := newTrimTestNode()
		out, err := transform(node)
		if err != nil {
			t.Fatalf("dropManagedFields=%v: unexpected error: %v", dropManagedFields, err)
		}
		got, ok := out.(*corev1.Node)
		if !ok || got != node {
			t.Fatalf("dropManagedFields=%v: expected the same *Node to be returned, got %T", dropManagedFields, out)
		}
		if got.Status.Images != nil {
			t.Errorf("dropManagedFields=%v: expected Status.Images to be dropped, got %v", dropManagedFields, got.Status.Images)
		}
		if len(got.Status.Conditions) != 1 || got.Status.Capacity.Cpu().String() != "2" || len(got.Spec.Taints) != 1 || got.Labels["zone"] != "z1" {
			t.Errorf("dropManagedFields=%v: expected other Node fields to be preserved, got %+v", dropManagedFields, got)
		}
		if dropManagedFields && got.ManagedFields != nil {
			t.Errorf("expected ManagedFields to be dropped, got %v", got.ManagedFields)
		}
		if !dropManagedFields && len(got.ManagedFields) != 1 {
			t.Errorf("expected ManagedFields to be preserved, got %v", got.ManagedFields)
		}

		// Non-Node objects only have ManagedFields handled.
		pod := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "p", ManagedFields: []metav1.ManagedFieldsEntry{{Manager: "m"}}}}
		if _, err := transform(pod); err != nil {
			t.Fatalf("dropManagedFields=%v: unexpected error for pod: %v", dropManagedFields, err)
		}
		if dropManagedFields != (pod.ManagedFields == nil) {
			t.Errorf("dropManagedFields=%v: unexpected pod ManagedFields %v", dropManagedFields, pod.ManagedFields)
		}

		// Tombstones are passed through unchanged.
		tombstoneNode := newTrimTestNode()
		tombstone := cache.DeletedFinalStateUnknown{Key: "node1", Obj: tombstoneNode}
		out, err = transform(tombstone)
		if err != nil {
			t.Fatalf("dropManagedFields=%v: unexpected error for tombstone: %v", dropManagedFields, err)
		}
		if _, ok := out.(cache.DeletedFinalStateUnknown); !ok {
			t.Errorf("dropManagedFields=%v: expected tombstone to be returned, got %T", dropManagedFields, out)
		}
	}
}
