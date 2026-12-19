/*
Copyright 2026 The Kubernetes Authors.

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

package pod

import (
	"reflect"
	"testing"

	v1 "k8s.io/api/core/v1"
)

func TestVisitPodSecretNamesStopsAfterContainerReference(t *testing.T) {
	pod := &v1.Pod{Spec: v1.PodSpec{
		Containers: []v1.Container{{
			EnvFrom: []v1.EnvFromSource{{
				SecretRef: &v1.SecretEnvSource{LocalObjectReference: v1.LocalObjectReference{Name: "container-secret"}},
			}},
		}},
		Volumes: []v1.Volume{{
			VolumeSource: v1.VolumeSource{Secret: &v1.SecretVolumeSource{SecretName: "volume-secret"}},
		}},
	}}

	var got []string
	completed := VisitPodSecretNames(pod, func(name string) bool {
		got = append(got, name)
		return false
	})

	if completed {
		t.Fatal("VisitPodSecretNames returned true after the visitor stopped traversal")
	}
	if want := []string{"container-secret"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("visitor calls = %v, want %v", got, want)
	}
}

func TestVisitPodConfigmapNamesStopsAfterContainerReference(t *testing.T) {
	pod := &v1.Pod{Spec: v1.PodSpec{
		Containers: []v1.Container{{
			EnvFrom: []v1.EnvFromSource{{
				ConfigMapRef: &v1.ConfigMapEnvSource{LocalObjectReference: v1.LocalObjectReference{Name: "container-configmap"}},
			}},
		}},
		Volumes: []v1.Volume{{
			VolumeSource: v1.VolumeSource{ConfigMap: &v1.ConfigMapVolumeSource{LocalObjectReference: v1.LocalObjectReference{Name: "volume-configmap"}}},
		}},
	}}

	var got []string
	completed := VisitPodConfigmapNames(pod, func(name string) bool {
		got = append(got, name)
		return false
	})

	if completed {
		t.Fatal("VisitPodConfigmapNames returned true after the visitor stopped traversal")
	}
	if want := []string{"container-configmap"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("visitor calls = %v, want %v", got, want)
	}
}
