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

	api "k8s.io/kubernetes/pkg/apis/core"
)

func TestVisitPodSecretNamesStopsAfterContainerReference(t *testing.T) {
	pod := &api.Pod{Spec: api.PodSpec{
		Containers: []api.Container{{
			EnvFrom: []api.EnvFromSource{{
				SecretRef: &api.SecretEnvSource{LocalObjectReference: api.LocalObjectReference{Name: "container-secret"}},
			}},
		}},
		Volumes: []api.Volume{{
			VolumeSource: api.VolumeSource{Secret: &api.SecretVolumeSource{SecretName: "volume-secret"}},
		}},
	}}

	var got []string
	completed := VisitPodSecretNames(pod, func(name string) bool {
		got = append(got, name)
		return false
	}, AllContainers)

	if completed {
		t.Fatal("VisitPodSecretNames returned true after the visitor stopped traversal")
	}
	if want := []string{"container-secret"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("visitor calls = %v, want %v", got, want)
	}
}

func TestVisitPodConfigmapNamesStopsAfterContainerReference(t *testing.T) {
	pod := &api.Pod{Spec: api.PodSpec{
		Containers: []api.Container{{
			EnvFrom: []api.EnvFromSource{{
				ConfigMapRef: &api.ConfigMapEnvSource{LocalObjectReference: api.LocalObjectReference{Name: "container-configmap"}},
			}},
		}},
		Volumes: []api.Volume{{
			VolumeSource: api.VolumeSource{ConfigMap: &api.ConfigMapVolumeSource{LocalObjectReference: api.LocalObjectReference{Name: "volume-configmap"}}},
		}},
	}}

	var got []string
	completed := VisitPodConfigmapNames(pod, func(name string) bool {
		got = append(got, name)
		return false
	}, AllContainers)

	if completed {
		t.Fatal("VisitPodConfigmapNames returned true after the visitor stopped traversal")
	}
	if want := []string{"container-configmap"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("visitor calls = %v, want %v", got, want)
	}
}
