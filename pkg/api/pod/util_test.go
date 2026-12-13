/*
Copyright 2017 The Kubernetes Authors.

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
	"fmt"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/stretchr/testify/assert"
	"k8s.io/component-base/featuregate"

	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/intstr"
	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/apimachinery/pkg/util/validation/field"
	"k8s.io/apimachinery/pkg/util/version"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	api "k8s.io/kubernetes/pkg/apis/core"
	"k8s.io/kubernetes/pkg/features"
	"k8s.io/utils/ptr"
)

func TestVisitContainers(t *testing.T) {
	setAllFeatureEnabledContainersDuringTest := ContainerType(0)
	testCases := []struct {
		desc           string
		spec           *api.PodSpec
		wantContainers []string
		mask           ContainerType
	}{
		{
			desc:           "empty podspec",
			spec:           &api.PodSpec{},
			wantContainers: []string{},
			mask:           AllContainers,
		},
		{
			desc: "regular containers",
			spec: &api.PodSpec{
				Containers: []api.Container{
					{Name: "c1"},
					{Name: "c2"},
				},
				InitContainers: []api.Container{
					{Name: "i1"},
					{Name: "i2"},
				},
				EphemeralContainers: []api.EphemeralContainer{
					{EphemeralContainerCommon: api.EphemeralContainerCommon{Name: "e1"}},
					{EphemeralContainerCommon: api.EphemeralContainerCommon{Name: "e2"}},
				},
			},
			wantContainers: []string{"c1", "c2"},
			mask:           Containers,
		},
		{
			desc: "init containers",
			spec: &api.PodSpec{
				Containers: []api.Container{
					{Name: "c1"},
					{Name: "c2"},
				},
				InitContainers: []api.Container{
					{Name: "i1"},
					{Name: "i2"},
				},
				EphemeralContainers: []api.EphemeralContainer{
					{EphemeralContainerCommon: api.EphemeralContainerCommon{Name: "e1"}},
					{EphemeralContainerCommon: api.EphemeralContainerCommon{Name: "e2"}},
				},
			},
			wantContainers: []string{"i1", "i2"},
			mask:           InitContainers,
		},
		{
			desc: "ephemeral containers",
			spec: &api.PodSpec{
				Containers: []api.Container{
					{Name: "c1"},
					{Name: "c2"},
				},
				InitContainers: []api.Container{
					{Name: "i1"},
					{Name: "i2"},
				},
				EphemeralContainers: []api.EphemeralContainer{
					{EphemeralContainerCommon: api.EphemeralContainerCommon{Name: "e1"}},
					{EphemeralContainerCommon: api.EphemeralContainerCommon{Name: "e2"}},
				},
			},
			wantContainers: []string{"e1", "e2"},
			mask:           EphemeralContainers,
		},
		{
			desc: "all container types",
			spec: &api.PodSpec{
				Containers: []api.Container{
					{Name: "c1"},
					{Name: "c2"},
				},
				InitContainers: []api.Container{
					{Name: "i1"},
					{Name: "i2"},
				},
				EphemeralContainers: []api.EphemeralContainer{
					{EphemeralContainerCommon: api.EphemeralContainerCommon{Name: "e1"}},
					{EphemeralContainerCommon: api.EphemeralContainerCommon{Name: "e2"}},
				},
			},
			wantContainers: []string{"i1", "i2", "c1", "c2", "e1", "e2"},
			mask:           AllContainers,
		},
		{
			desc: "all feature enabled container types with ephemeral containers enabled",
			spec: &api.PodSpec{
				Containers: []api.Container{
					{Name: "c1"},
					{Name: "c2", SecurityContext: &api.SecurityContext{}},
				},
				InitContainers: []api.Container{
					{Name: "i1"},
					{Name: "i2", SecurityContext: &api.SecurityContext{}},
				},
				EphemeralContainers: []api.EphemeralContainer{
					{EphemeralContainerCommon: api.EphemeralContainerCommon{Name: "e1"}},
					{EphemeralContainerCommon: api.EphemeralContainerCommon{Name: "e2"}},
				},
			},
			wantContainers: []string{"i1", "i2", "c1", "c2", "e1", "e2"},
			mask:           setAllFeatureEnabledContainersDuringTest,
		},
		{
			desc: "dropping fields",
			spec: &api.PodSpec{
				Containers: []api.Container{
					{Name: "c1"},
					{Name: "c2", SecurityContext: &api.SecurityContext{}},
				},
				InitContainers: []api.Container{
					{Name: "i1"},
					{Name: "i2", SecurityContext: &api.SecurityContext{}},
				},
				EphemeralContainers: []api.EphemeralContainer{
					{EphemeralContainerCommon: api.EphemeralContainerCommon{Name: "e1"}},
					{EphemeralContainerCommon: api.EphemeralContainerCommon{Name: "e2", SecurityContext: &api.SecurityContext{}}},
				},
			},
			wantContainers: []string{"i1", "i2", "c1", "c2", "e1", "e2"},
			mask:           AllContainers,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.desc, func(t *testing.T) {
			if tc.mask == setAllFeatureEnabledContainersDuringTest {
				tc.mask = AllFeatureEnabledContainers()
			}

			gotContainers := []string{}
			VisitContainers(tc.spec, tc.mask, func(c *api.Container, containerType ContainerType) bool {
				gotContainers = append(gotContainers, c.Name)
				if c.SecurityContext != nil {
					c.SecurityContext = nil
				}
				return true
			})
			if !cmp.Equal(gotContainers, tc.wantContainers) {
				t.Errorf("VisitContainers() = %+v, want %+v", gotContainers, tc.wantContainers)
			}
			for _, c := range tc.spec.Containers {
				if c.SecurityContext != nil {
					t.Errorf("VisitContainers() did not drop SecurityContext for container %q", c.Name)
				}
			}
			for _, c := range tc.spec.InitContainers {
				if c.SecurityContext != nil {
					t.Errorf("VisitContainers() did not drop SecurityContext for init container %q", c.Name)
				}
			}
			for _, c := range tc.spec.EphemeralContainers {
				if c.SecurityContext != nil {
					t.Errorf("VisitContainers() did not drop SecurityContext for ephemeral container %q", c.Name)
				}
			}
		})
	}
}

func TestContainerIter(t *testing.T) {
	testCases := []struct {
		desc           string
		spec           *api.PodSpec
		wantContainers []string
		mask           ContainerType
	}{
		{
			desc:           "empty podspec",
			spec:           &api.PodSpec{},
			wantContainers: []string{},
			mask:           AllContainers,
		},
		{
			desc: "regular containers",
			spec: &api.PodSpec{
				Containers: []api.Container{
					{Name: "c1"},
					{Name: "c2"},
				},
				InitContainers: []api.Container{
					{Name: "i1"},
					{Name: "i2"},
				},
				EphemeralContainers: []api.EphemeralContainer{
					{EphemeralContainerCommon: api.EphemeralContainerCommon{Name: "e1"}},
					{EphemeralContainerCommon: api.EphemeralContainerCommon{Name: "e2"}},
				},
			},
			wantContainers: []string{"c1", "c2"},
			mask:           Containers,
		},
		{
			desc: "init containers",
			spec: &api.PodSpec{
				Containers: []api.Container{
					{Name: "c1"},
					{Name: "c2"},
				},
				InitContainers: []api.Container{
					{Name: "i1"},
					{Name: "i2"},
				},
				EphemeralContainers: []api.EphemeralContainer{
					{EphemeralContainerCommon: api.EphemeralContainerCommon{Name: "e1"}},
					{EphemeralContainerCommon: api.EphemeralContainerCommon{Name: "e2"}},
				},
			},
			wantContainers: []string{"i1", "i2"},
			mask:           InitContainers,
		},
		{
			desc: "init + main containers",
			spec: &api.PodSpec{
				Containers: []api.Container{
					{Name: "c1"},
					{Name: "c2"},
				},
				InitContainers: []api.Container{
					{Name: "i1"},
					{Name: "i2"},
				},
				EphemeralContainers: []api.EphemeralContainer{
					{EphemeralContainerCommon: api.EphemeralContainerCommon{Name: "e1"}},
					{EphemeralContainerCommon: api.EphemeralContainerCommon{Name: "e2"}},
				},
			},
			wantContainers: []string{"i1", "i2", "c1", "c2"},
			mask:           InitContainers | Containers,
		},
		{
			desc: "ephemeral containers",
			spec: &api.PodSpec{
				Containers: []api.Container{
					{Name: "c1"},
					{Name: "c2"},
				},
				InitContainers: []api.Container{
					{Name: "i1"},
					{Name: "i2"},
				},
				EphemeralContainers: []api.EphemeralContainer{
					{EphemeralContainerCommon: api.EphemeralContainerCommon{Name: "e1"}},
					{EphemeralContainerCommon: api.EphemeralContainerCommon{Name: "e2"}},
				},
			},
			wantContainers: []string{"e1", "e2"},
			mask:           EphemeralContainers,
		},
		{
			desc: "all container types",
			spec: &api.PodSpec{
				Containers: []api.Container{
					{Name: "c1"},
					{Name: "c2"},
				},
				InitContainers: []api.Container{
					{Name: "i1"},
					{Name: "i2"},
				},
				EphemeralContainers: []api.EphemeralContainer{
					{EphemeralContainerCommon: api.EphemeralContainerCommon{Name: "e1"}},
					{EphemeralContainerCommon: api.EphemeralContainerCommon{Name: "e2"}},
				},
			},
			wantContainers: []string{"i1", "i2", "c1", "c2", "e1", "e2"},
			mask:           AllContainers,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.desc, func(t *testing.T) {
			gotContainers := []string{}
			for c, containerType := range ContainerIter(tc.spec, tc.mask) {
				gotContainers = append(gotContainers, c.Name)

				switch containerType {
				case InitContainers:
					if c.Name[0] != 'i' {
						t.Errorf("ContainerIter() yielded container type InitContainers for container %q", c.Name)
					}
				case Containers:
					if c.Name[0] != 'c' {
						t.Errorf("ContainerIter() yielded container type Containers for container %q", c.Name)
					}
				case EphemeralContainers:
					if c.Name[0] != 'e' {
						t.Errorf("ContainerIter() yielded container type EphemeralContainers for container %q", c.Name)
					}
				default:
					t.Errorf("ContainerIter() yielded unknown container type %d", containerType)
				}
			}

			if !cmp.Equal(gotContainers, tc.wantContainers) {
				t.Errorf("ContainerIter() = %+v, want %+v", gotContainers, tc.wantContainers)
			}
		})
	}
}

func TestPodSecrets(t *testing.T) {
	// Stub containing all possible secret references in a pod.
	// The names of the referenced secrets match struct paths detected by reflection.
	pod := &api.Pod{
		Spec: api.PodSpec{
			Containers: []api.Container{{
				EnvFrom: []api.EnvFromSource{{
					SecretRef: &api.SecretEnvSource{
						LocalObjectReference: api.LocalObjectReference{
							Name: "Spec.Containers[*].EnvFrom[*].SecretRef"}}}},
				Env: []api.EnvVar{{
					ValueFrom: &api.EnvVarSource{
						SecretKeyRef: &api.SecretKeySelector{
							LocalObjectReference: api.LocalObjectReference{
								Name: "Spec.Containers[*].Env[*].ValueFrom.SecretKeyRef"}}}}}}},
			ImagePullSecrets: []api.LocalObjectReference{{
				Name: "Spec.ImagePullSecrets"}},
			InitContainers: []api.Container{{
				EnvFrom: []api.EnvFromSource{{
					SecretRef: &api.SecretEnvSource{
						LocalObjectReference: api.LocalObjectReference{
							Name: "Spec.InitContainers[*].EnvFrom[*].SecretRef"}}}},
				Env: []api.EnvVar{{
					ValueFrom: &api.EnvVarSource{
						SecretKeyRef: &api.SecretKeySelector{
							LocalObjectReference: api.LocalObjectReference{
								Name: "Spec.InitContainers[*].Env[*].ValueFrom.SecretKeyRef"}}}}}}},
			Volumes: []api.Volume{{
				VolumeSource: api.VolumeSource{
					AzureFile: &api.AzureFileVolumeSource{
						SecretName: "Spec.Volumes[*].VolumeSource.AzureFile.SecretName"}}}, {
				VolumeSource: api.VolumeSource{
					CephFS: &api.CephFSVolumeSource{
						SecretRef: &api.LocalObjectReference{
							Name: "Spec.Volumes[*].VolumeSource.CephFS.SecretRef"}}}}, {
				VolumeSource: api.VolumeSource{
					Cinder: &api.CinderVolumeSource{
						SecretRef: &api.LocalObjectReference{
							Name: "Spec.Volumes[*].VolumeSource.Cinder.SecretRef"}}}}, {
				VolumeSource: api.VolumeSource{
					FlexVolume: &api.FlexVolumeSource{
						SecretRef: &api.LocalObjectReference{
							Name: "Spec.Volumes[*].VolumeSource.FlexVolume.SecretRef"}}}}, {
				VolumeSource: api.VolumeSource{
					Projected: &api.ProjectedVolumeSource{
						Sources: []api.VolumeProjection{{
							Secret: &api.SecretProjection{
								LocalObjectReference: api.LocalObjectReference{
									Name: "Spec.Volumes[*].VolumeSource.Projected.Sources[*].Secret"}}}}}}}, {
				VolumeSource: api.VolumeSource{
					RBD: &api.RBDVolumeSource{
						SecretRef: &api.LocalObjectReference{
							Name: "Spec.Volumes[*].VolumeSource.RBD.SecretRef"}}}}, {
				VolumeSource: api.VolumeSource{
					Secret: &api.SecretVolumeSource{
						SecretName: "Spec.Volumes[*].VolumeSource.Secret.SecretName"}}}, {
				VolumeSource: api.VolumeSource{
					Secret: &api.SecretVolumeSource{
						SecretName: "Spec.Volumes[*].VolumeSource.Secret"}}}, {
				VolumeSource: api.VolumeSource{
					ScaleIO: &api.ScaleIOVolumeSource{
						SecretRef: &api.LocalObjectReference{
							Name: "Spec.Volumes[*].VolumeSource.ScaleIO.SecretRef"}}}}, {
				VolumeSource: api.VolumeSource{
					ISCSI: &api.ISCSIVolumeSource{
						SecretRef: &api.LocalObjectReference{
							Name: "Spec.Volumes[*].VolumeSource.ISCSI.SecretRef"}}}}, {
				VolumeSource: api.VolumeSource{
					StorageOS: &api.StorageOSVolumeSource{
						SecretRef: &api.LocalObjectReference{
							Name: "Spec.Volumes[*].VolumeSource.StorageOS.SecretRef"}}}}, {
				VolumeSource: api.VolumeSource{
					CSI: &api.CSIVolumeSource{
						NodePublishSecretRef: &api.LocalObjectReference{
							Name: "Spec.Volumes[*].VolumeSource.CSI.NodePublishSecretRef"}}}}},
			EphemeralContainers: []api.EphemeralContainer{{
				EphemeralContainerCommon: api.EphemeralContainerCommon{
					EnvFrom: []api.EnvFromSource{{
						SecretRef: &api.SecretEnvSource{
							LocalObjectReference: api.LocalObjectReference{
								Name: "Spec.EphemeralContainers[*].EphemeralContainerCommon.EnvFrom[*].SecretRef"}}}},
					Env: []api.EnvVar{{
						ValueFrom: &api.EnvVarSource{
							SecretKeyRef: &api.SecretKeySelector{
								LocalObjectReference: api.LocalObjectReference{
									Name: "Spec.EphemeralContainers[*].EphemeralContainerCommon.Env[*].ValueFrom.SecretKeyRef"}}}}}}}},
		},
	}
	extractedNames := sets.New[string]()
	VisitPodSecretNames(pod, func(name string) bool {
		extractedNames.Insert(name)
		return true
	}, AllContainers)

	// excludedSecretPaths holds struct paths to fields with "secret" in the name that are not actually references to secret API objects
	excludedSecretPaths := sets.New[string](
		"Spec.Volumes[*].VolumeSource.CephFS.SecretFile",
	)
	// expectedSecretPaths holds struct paths to fields with "secret" in the name that are references to secret API objects.
	// every path here should be represented as an example in the Pod stub above, with the secret name set to the path.
	expectedSecretPaths := sets.New[string](
		"Spec.Containers[*].EnvFrom[*].SecretRef",
		"Spec.Containers[*].Env[*].ValueFrom.SecretKeyRef",
		"Spec.EphemeralContainers[*].EphemeralContainerCommon.EnvFrom[*].SecretRef",
		"Spec.EphemeralContainers[*].EphemeralContainerCommon.Env[*].ValueFrom.SecretKeyRef",
		"Spec.ImagePullSecrets",
		"Spec.InitContainers[*].EnvFrom[*].SecretRef",
		"Spec.InitContainers[*].Env[*].ValueFrom.SecretKeyRef",
		"Spec.Volumes[*].VolumeSource.AzureFile.SecretName",
		"Spec.Volumes[*].VolumeSource.CephFS.SecretRef",
		"Spec.Volumes[*].VolumeSource.Cinder.SecretRef",
		"Spec.Volumes[*].VolumeSource.FlexVolume.SecretRef",
		"Spec.Volumes[*].VolumeSource.Projected.Sources[*].Secret",
		"Spec.Volumes[*].VolumeSource.RBD.SecretRef",
		"Spec.Volumes[*].VolumeSource.Secret",
		"Spec.Volumes[*].VolumeSource.Secret.SecretName",
		"Spec.Volumes[*].VolumeSource.ScaleIO.SecretRef",
		"Spec.Volumes[*].VolumeSource.ISCSI.SecretRef",
		"Spec.Volumes[*].VolumeSource.StorageOS.SecretRef",
		"Spec.Volumes[*].VolumeSource.CSI.NodePublishSecretRef",
	)
	secretPaths := collectResourcePaths(t, "secret", nil, "", reflect.TypeOf(&api.Pod{}))
	secretPaths = secretPaths.Difference(excludedSecretPaths)
	if missingPaths := expectedSecretPaths.Difference(secretPaths); len(missingPaths) > 0 {
		t.Logf("Missing expected secret paths:\n%s", strings.Join(sets.List[string](missingPaths), "\n"))
		t.Error("Missing expected secret paths. Verify VisitPodSecretNames() is correctly finding the missing paths, then correct expectedSecretPaths")
	}
	if extraPaths := secretPaths.Difference(expectedSecretPaths); len(extraPaths) > 0 {
		t.Logf("Extra secret paths:\n%s", strings.Join(sets.List[string](extraPaths), "\n"))
		t.Error("Extra fields with 'secret' in the name found. Verify VisitPodSecretNames() is including these fields if appropriate, then correct expectedSecretPaths")
	}

	if missingNames := expectedSecretPaths.Difference(extractedNames); len(missingNames) > 0 {
		t.Logf("Missing expected secret names:\n%s", strings.Join(sets.List[string](missingNames), "\n"))
		t.Error("Missing expected secret names. Verify the pod stub above includes these references, then verify VisitPodSecretNames() is correctly finding the missing names")
	}
	if extraNames := extractedNames.Difference(expectedSecretPaths); len(extraNames) > 0 {
		t.Logf("Extra secret names:\n%s", strings.Join(sets.List[string](extraNames), "\n"))
		t.Error("Extra secret names extracted. Verify VisitPodSecretNames() is correctly extracting secret names")
	}

	// emptyPod is a stub containing empty object names
	emptyPod := &api.Pod{
		Spec: api.PodSpec{
			Containers: []api.Container{{
				EnvFrom: []api.EnvFromSource{{
					SecretRef: &api.SecretEnvSource{
						LocalObjectReference: api.LocalObjectReference{
							Name: ""}}}}}},
		},
	}
	VisitPodSecretNames(emptyPod, func(name string) bool {
		t.Fatalf("expected no empty names collected, got %q", name)
		return false
	}, AllContainers)
}

// collectResourcePaths traverses the object, computing all the struct paths that lead to fields with resourcename in the name.
func collectResourcePaths(t *testing.T, resourcename string, path *field.Path, name string, tp reflect.Type) sets.Set[string] {
	resourcename = strings.ToLower(resourcename)
	resourcePaths := sets.New[string]()

	if tp.Kind() == reflect.Pointer {
		resourcePaths.Insert(sets.List[string](collectResourcePaths(t, resourcename, path, name, tp.Elem()))...)
		return resourcePaths
	}

	if strings.Contains(strings.ToLower(name), resourcename) {
		resourcePaths.Insert(path.String())
	}

	switch tp.Kind() {
	case reflect.Pointer:
		resourcePaths.Insert(sets.List[string](collectResourcePaths(t, resourcename, path, name, tp.Elem()))...)
	case reflect.Struct:
		// ObjectMeta is generic and therefore should never have a field with a specific resource's name;
		// it contains cycles so it's easiest to just skip it.
		if name == "ObjectMeta" {
			break
		}
		for i := 0; i < tp.NumField(); i++ {
			field := tp.Field(i)
			resourcePaths.Insert(sets.List[string](collectResourcePaths(t, resourcename, path.Child(field.Name), field.Name, field.Type))...)
		}
	case reflect.Interface:
		t.Errorf("cannot find %s fields in interface{} field %s", resourcename, path.String())
	case reflect.Map:
		resourcePaths.Insert(sets.List[string](collectResourcePaths(t, resourcename, path.Key("*"), "", tp.Elem()))...)
	case reflect.Slice:
		resourcePaths.Insert(sets.List[string](collectResourcePaths(t, resourcename, path.Key("*"), "", tp.Elem()))...)
	default:
		// all primitive types
	}

	return resourcePaths
}

func TestPodConfigmaps(t *testing.T) {
	// Stub containing all possible ConfigMap references in a pod.
	// The names of the referenced ConfigMaps match struct paths detected by reflection.
	pod := &api.Pod{
		Spec: api.PodSpec{
			Containers: []api.Container{{
				EnvFrom: []api.EnvFromSource{{
					ConfigMapRef: &api.ConfigMapEnvSource{
						LocalObjectReference: api.LocalObjectReference{
							Name: "Spec.Containers[*].EnvFrom[*].ConfigMapRef"}}}},
				Env: []api.EnvVar{{
					ValueFrom: &api.EnvVarSource{
						ConfigMapKeyRef: &api.ConfigMapKeySelector{
							LocalObjectReference: api.LocalObjectReference{
								Name: "Spec.Containers[*].Env[*].ValueFrom.ConfigMapKeyRef"}}}}}}},
			EphemeralContainers: []api.EphemeralContainer{{
				EphemeralContainerCommon: api.EphemeralContainerCommon{
					EnvFrom: []api.EnvFromSource{{
						ConfigMapRef: &api.ConfigMapEnvSource{
							LocalObjectReference: api.LocalObjectReference{
								Name: "Spec.EphemeralContainers[*].EphemeralContainerCommon.EnvFrom[*].ConfigMapRef"}}}},
					Env: []api.EnvVar{{
						ValueFrom: &api.EnvVarSource{
							ConfigMapKeyRef: &api.ConfigMapKeySelector{
								LocalObjectReference: api.LocalObjectReference{
									Name: "Spec.EphemeralContainers[*].EphemeralContainerCommon.Env[*].ValueFrom.ConfigMapKeyRef"}}}}}}}},
			InitContainers: []api.Container{{
				EnvFrom: []api.EnvFromSource{{
					ConfigMapRef: &api.ConfigMapEnvSource{
						LocalObjectReference: api.LocalObjectReference{
							Name: "Spec.InitContainers[*].EnvFrom[*].ConfigMapRef"}}}},
				Env: []api.EnvVar{{
					ValueFrom: &api.EnvVarSource{
						ConfigMapKeyRef: &api.ConfigMapKeySelector{
							LocalObjectReference: api.LocalObjectReference{
								Name: "Spec.InitContainers[*].Env[*].ValueFrom.ConfigMapKeyRef"}}}}}}},
			Volumes: []api.Volume{{
				VolumeSource: api.VolumeSource{
					Projected: &api.ProjectedVolumeSource{
						Sources: []api.VolumeProjection{{
							ConfigMap: &api.ConfigMapProjection{
								LocalObjectReference: api.LocalObjectReference{
									Name: "Spec.Volumes[*].VolumeSource.Projected.Sources[*].ConfigMap"}}}}}}}, {
				VolumeSource: api.VolumeSource{
					ConfigMap: &api.ConfigMapVolumeSource{
						LocalObjectReference: api.LocalObjectReference{
							Name: "Spec.Volumes[*].VolumeSource.ConfigMap"}}}}},
		},
	}
	extractedNames := sets.New[string]()
	VisitPodConfigmapNames(pod, func(name string) bool {
		extractedNames.Insert(name)
		return true
	}, AllContainers)

	// expectedPaths holds struct paths to fields with "ConfigMap" in the name that are references to ConfigMap API objects.
	// every path here should be represented as an example in the Pod stub above, with the ConfigMap name set to the path.
	expectedPaths := sets.New[string](
		"Spec.Containers[*].EnvFrom[*].ConfigMapRef",
		"Spec.Containers[*].Env[*].ValueFrom.ConfigMapKeyRef",
		"Spec.EphemeralContainers[*].EphemeralContainerCommon.EnvFrom[*].ConfigMapRef",
		"Spec.EphemeralContainers[*].EphemeralContainerCommon.Env[*].ValueFrom.ConfigMapKeyRef",
		"Spec.InitContainers[*].EnvFrom[*].ConfigMapRef",
		"Spec.InitContainers[*].Env[*].ValueFrom.ConfigMapKeyRef",
		"Spec.Volumes[*].VolumeSource.Projected.Sources[*].ConfigMap",
		"Spec.Volumes[*].VolumeSource.ConfigMap",
	)
	collectPaths := collectResourcePaths(t, "ConfigMap", nil, "", reflect.TypeOf(&api.Pod{}))
	if missingPaths := expectedPaths.Difference(collectPaths); len(missingPaths) > 0 {
		t.Logf("Missing expected paths:\n%s", strings.Join(sets.List[string](missingPaths), "\n"))
		t.Error("Missing expected paths. Verify VisitPodConfigmapNames() is correctly finding the missing paths, then correct expectedPaths")
	}
	if extraPaths := collectPaths.Difference(expectedPaths); len(extraPaths) > 0 {
		t.Logf("Extra paths:\n%s", strings.Join(sets.List[string](extraPaths), "\n"))
		t.Error("Extra fields with resource in the name found. Verify VisitPodConfigmapNames() is including these fields if appropriate, then correct expectedPaths")
	}

	if missingNames := expectedPaths.Difference(extractedNames); len(missingNames) > 0 {
		t.Logf("Missing expected names:\n%s", strings.Join(sets.List[string](missingNames), "\n"))
		t.Error("Missing expected names. Verify the pod stub above includes these references, then verify VisitPodConfigmapNames() is correctly finding the missing names")
	}
	if extraNames := extractedNames.Difference(expectedPaths); len(extraNames) > 0 {
		t.Logf("Extra names:\n%s", strings.Join(sets.List[string](extraNames), "\n"))
		t.Error("Extra names extracted. Verify VisitPodConfigmapNames() is correctly extracting resource names")
	}

	// emptyPod is a stub containing empty object names
	emptyPod := &api.Pod{
		Spec: api.PodSpec{
			Containers: []api.Container{{
				EnvFrom: []api.EnvFromSource{{
					ConfigMapRef: &api.ConfigMapEnvSource{
						LocalObjectReference: api.LocalObjectReference{
							Name: ""}}}}}},
		},
	}
	VisitPodConfigmapNames(emptyPod, func(name string) bool {
		t.Fatalf("expected no empty names collected, got %q", name)
		return false
	}, AllContainers)
}

func TestDropFSGroupFields(t *testing.T) {
	nofsGroupPod := func() *api.Pod {
		return &api.Pod{
			Spec: api.PodSpec{
				Containers: []api.Container{
					{
						Name:  "container1",
						Image: "testimage",
					},
				},
			},
		}
	}

	var podFSGroup int64 = 100
	changePolicy := api.FSGroupChangeAlways

	fsGroupPod := func() *api.Pod {
		return &api.Pod{
			Spec: api.PodSpec{
				Containers: []api.Container{
					{
						Name:  "container1",
						Image: "testimage",
					},
				},
				SecurityContext: &api.PodSecurityContext{
					FSGroup:             &podFSGroup,
					FSGroupChangePolicy: &changePolicy,
				},
			},
		}
	}
	podInfos := []struct {
		description                  string
		newPodHasFSGroupChangePolicy bool
		pod                          func() *api.Pod
		expectPolicyInPod            bool
	}{
		{
			description:                  "oldPod.FSGroupChangePolicy=nil, feature=true, newPod.FSGroupChangePolicy=true",
			pod:                          nofsGroupPod,
			newPodHasFSGroupChangePolicy: true,
			expectPolicyInPod:            true,
		},
		{
			description:                  "oldPod=nil, feature=true, newPod.FSGroupChangePolicy=true",
			pod:                          func() *api.Pod { return nil },
			newPodHasFSGroupChangePolicy: true,
			expectPolicyInPod:            true,
		},
		{
			description:                  "oldPod.FSGroupChangePolicy=true, feature=true, newPod.FSGroupChangePolicy=false",
			pod:                          fsGroupPod,
			newPodHasFSGroupChangePolicy: false,
			expectPolicyInPod:            false,
		},
	}
	for _, podInfo := range podInfos {
		t.Run(podInfo.description, func(t *testing.T) {
			oldPod := podInfo.pod()
			newPod := oldPod.DeepCopy()
			if oldPod == nil && podInfo.newPodHasFSGroupChangePolicy {
				newPod = fsGroupPod()
			}

			if oldPod != nil {
				if podInfo.newPodHasFSGroupChangePolicy {
					newPod.Spec.SecurityContext = &api.PodSecurityContext{
						FSGroup:             &podFSGroup,
						FSGroupChangePolicy: &changePolicy,
					}
				} else {
					newPod.Spec.SecurityContext = &api.PodSecurityContext{}
				}
			}
			DropDisabledPodFields(newPod, oldPod)

			if podInfo.expectPolicyInPod {
				secContext := newPod.Spec.SecurityContext
				if secContext == nil || secContext.FSGroupChangePolicy == nil {
					t.Errorf("for %s, expected fsGroupChangepolicy found none", podInfo.description)
				}
			} else {
				secContext := newPod.Spec.SecurityContext
				if secContext != nil && secContext.FSGroupChangePolicy != nil {
					t.Errorf("for %s, unexpected fsGroupChangepolicy set", podInfo.description)
				}
			}
		})
	}

}

func TestDropProcMount(t *testing.T) {
	procMount := api.UnmaskedProcMount
	defaultProcMount := api.DefaultProcMount
	podWithProcMount := func() *api.Pod {
		return &api.Pod{
			Spec: api.PodSpec{
				RestartPolicy:  api.RestartPolicyNever,
				Containers:     []api.Container{{Name: "container1", Image: "testimage", SecurityContext: &api.SecurityContext{ProcMount: &procMount}}},
				InitContainers: []api.Container{{Name: "container1", Image: "testimage", SecurityContext: &api.SecurityContext{ProcMount: &procMount}}},
			},
		}
	}
	podWithDefaultProcMount := func() *api.Pod {
		return &api.Pod{
			Spec: api.PodSpec{
				RestartPolicy:  api.RestartPolicyNever,
				Containers:     []api.Container{{Name: "container1", Image: "testimage", SecurityContext: &api.SecurityContext{ProcMount: &defaultProcMount}}},
				InitContainers: []api.Container{{Name: "container1", Image: "testimage", SecurityContext: &api.SecurityContext{ProcMount: &defaultProcMount}}},
			},
		}
	}
	podWithoutProcMount := func() *api.Pod {
		return &api.Pod{
			Spec: api.PodSpec{
				RestartPolicy:  api.RestartPolicyNever,
				Containers:     []api.Container{{Name: "container1", Image: "testimage", SecurityContext: &api.SecurityContext{ProcMount: nil}}},
				InitContainers: []api.Container{{Name: "container1", Image: "testimage", SecurityContext: &api.SecurityContext{ProcMount: nil}}},
			},
		}
	}

	podInfo := []struct {
		description  string
		hasProcMount bool
		pod          func() *api.Pod
	}{
		{
			description:  "has ProcMount",
			hasProcMount: true,
			pod:          podWithProcMount,
		},
		{
			description:  "has default ProcMount",
			hasProcMount: false,
			pod:          podWithDefaultProcMount,
		},
		{
			description:  "does not have ProcMount",
			hasProcMount: false,
			pod:          podWithoutProcMount,
		},
		{
			description:  "is nil",
			hasProcMount: false,
			pod:          func() *api.Pod { return nil },
		},
	}

	for _, enabled := range []bool{true, false} {
		for _, oldPodInfo := range podInfo {
			for _, newPodInfo := range podInfo {
				oldPodHasProcMount, oldPod := oldPodInfo.hasProcMount, oldPodInfo.pod()
				newPodHasProcMount, newPod := newPodInfo.hasProcMount, newPodInfo.pod()
				if newPod == nil {
					continue
				}

				t.Run(fmt.Sprintf("feature enabled=%v, old pod %v, new pod %v", enabled, oldPodInfo.description, newPodInfo.description), func(t *testing.T) {
					if !enabled {
						featuregatetesting.SetFeatureGateEmulationVersionDuringTest(t, utilfeature.DefaultFeatureGate, version.MustParse("1.35"))
						featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ProcMountType, enabled)
					}

					var oldPodSpec *api.PodSpec
					if oldPod != nil {
						oldPodSpec = &oldPod.Spec
					}
					dropDisabledFields(&newPod.Spec, nil, oldPodSpec, nil)

					// old pod should never be changed
					if !reflect.DeepEqual(oldPod, oldPodInfo.pod()) {
						t.Errorf("old pod changed: %v", cmp.Diff(oldPod, oldPodInfo.pod()))
					}

					switch {
					case enabled || oldPodHasProcMount:
						// new pod should not be changed if the feature is enabled, or if the old pod had ProcMount
						if !reflect.DeepEqual(newPod, newPodInfo.pod()) {
							t.Errorf("new pod changed: %v", cmp.Diff(newPod, newPodInfo.pod()))
						}
					case newPodHasProcMount:
						// new pod should be changed
						if reflect.DeepEqual(newPod, newPodInfo.pod()) {
							t.Errorf("new pod was not changed")
						}
						// new pod should not have ProcMount
						if procMountInUse(&newPod.Spec) {
							t.Errorf("new pod had ProcMount: %#v", &newPod.Spec)
						}
					default:
						// new pod should not need to be changed
						if !reflect.DeepEqual(newPod, newPodInfo.pod()) {
							t.Errorf("new pod changed: %v", cmp.Diff(newPod, newPodInfo.pod()))
						}
					}
				})
			}
		}
	}
}

func TestDropDynamicResourceAllocation(t *testing.T) {
	resourceClaimName := "external-claim"

	podWithClaims := &api.Pod{
		Spec: api.PodSpec{
			Containers: []api.Container{
				{
					Resources: api.ResourceRequirements{
						Claims: []api.ResourceClaim{{Name: "my-claim"}},
					},
				},
			},
			InitContainers: []api.Container{
				{
					Resources: api.ResourceRequirements{
						Claims: []api.ResourceClaim{{Name: "my-claim"}},
					},
				},
			},
			EphemeralContainers: []api.EphemeralContainer{
				{
					EphemeralContainerCommon: api.EphemeralContainerCommon{
						Resources: api.ResourceRequirements{
							Claims: []api.ResourceClaim{{Name: "my-claim"}},
						},
					},
				},
			},
			ResourceClaims: []api.PodResourceClaim{
				{
					Name:              "my-claim",
					ResourceClaimName: &resourceClaimName,
				},
			},
		},
		Status: api.PodStatus{
			ResourceClaimStatuses: []api.PodResourceClaimStatus{
				{Name: "my-claim", ResourceClaimName: ptr.To("pod-my-claim")},
			},
		},
	}
	podWithoutClaims := &api.Pod{
		Spec: api.PodSpec{
			Containers:          []api.Container{{}},
			InitContainers:      []api.Container{{}},
			EphemeralContainers: []api.EphemeralContainer{{}},
		},
	}
	podWithExtendedResource := &api.Pod{
		Spec: api.PodSpec{
			Containers:          []api.Container{{}},
			InitContainers:      []api.Container{{}},
			EphemeralContainers: []api.EphemeralContainer{{}},
		},
		Status: api.PodStatus{
			ExtendedResourceClaimStatus: &api.PodExtendedResourceClaimStatus{
				ResourceClaimName: "resource-claim-name",
				RequestMappings: []api.ContainerExtendedResourceRequest{
					{
						ContainerName: "c",
						ResourceName:  "e",
						RequestName:   "c-0-r-0",
					},
				},
			},
		},
	}
	podWithDRANodeAllocatableResourceStatus := &api.Pod{
		Spec: api.PodSpec{
			Containers: []api.Container{
				{
					Resources: api.ResourceRequirements{
						Claims: []api.ResourceClaim{{Name: "my-claim"}},
					},
				},
			},
			InitContainers:      []api.Container{{}},
			EphemeralContainers: []api.EphemeralContainer{{}},
			ResourceClaims: []api.PodResourceClaim{
				{
					Name:              "my-claim",
					ResourceClaimName: &resourceClaimName,
				},
			},
		},
		Status: api.PodStatus{
			ExtraNodeAllocatableResources: []api.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      api.ResourceList{api.ResourceMemory: resource.MustParse("100Mi")},
					Limits:        api.ResourceList{api.ResourceMemory: resource.MustParse("100Mi")},
				},
			},
		},
	}

	podWithDRANodeAllocatableResourceStatusOverhead := &api.Pod{
		Spec: api.PodSpec{
			Containers: []api.Container{
				{
					Resources: api.ResourceRequirements{
						Claims: []api.ResourceClaim{{Name: "my-claim"}},
					},
				},
			},
			InitContainers:      []api.Container{{}},
			EphemeralContainers: []api.EphemeralContainer{{}},
			ResourceClaims: []api.PodResourceClaim{
				{
					Name:              "my-claim",
					ResourceClaimName: &resourceClaimName,
				},
			},
		},
		Status: api.PodStatus{
			ExtraNodeAllocatableResources: []api.ExtraNodeAllocatableResource{
				{
					ContainerName: "",
					Requests:      api.ResourceList{api.ResourceMemory: resource.MustParse("100Mi")},
					Limits:        api.ResourceList{api.ResourceMemory: resource.MustParse("100Mi")},
				},
			},
		},
	}

	podWithoutDRANodeAllocatableResourceStatus := &api.Pod{
		Spec: api.PodSpec{
			Containers: []api.Container{
				{
					Resources: api.ResourceRequirements{
						Claims: []api.ResourceClaim{{Name: "my-claim"}},
					},
				},
			},
			InitContainers:      []api.Container{{}},
			EphemeralContainers: []api.EphemeralContainer{{}},
			ResourceClaims: []api.PodResourceClaim{
				{
					Name:              "my-claim",
					ResourceClaimName: &resourceClaimName,
				},
			},
		},
	}

	var noPod *api.Pod

	testcases := []struct {
		description                      string
		extendedEnabled                  bool
		enableDRANodeAllocatableResouces bool
		oldPod                           *api.Pod
		newPod                           *api.Pod
		wantPod                          *api.Pod
	}{
		{
			description: "old with claims / new with claims",
			oldPod:      podWithClaims,
			newPod:      podWithClaims,
			wantPod:     podWithClaims,
		},
		{
			description: "old without claims / new with claims",
			oldPod:      podWithoutClaims,
			newPod:      podWithClaims,
			wantPod:     podWithClaims,
		},
		{
			description: "no old pod / new with claims",
			oldPod:      noPod,
			newPod:      podWithClaims,
			wantPod:     podWithClaims,
		},

		{
			description: "old with claims / new without claims",
			oldPod:      podWithClaims,
			newPod:      podWithoutClaims,
			wantPod:     podWithoutClaims,
		},
		{
			description: "old without claims / new without claims",
			oldPod:      podWithoutClaims,
			newPod:      podWithoutClaims,
			wantPod:     podWithoutClaims,
		},
		{
			description: "no old pod / new without claims",
			oldPod:      noPod,
			newPod:      podWithoutClaims,
			wantPod:     podWithoutClaims,
		},
		{
			description:     "extended resource / no old pod/ new with extended resource / extended disabled only",
			extendedEnabled: false,
			oldPod:          noPod,
			newPod:          podWithExtendedResource,
			wantPod:         podWithoutClaims,
		},
		{
			description:     "extended resource / old without claim / new with extended resource / extended disabled only",
			extendedEnabled: false,
			oldPod:          podWithoutClaims,
			newPod:          podWithExtendedResource,
			wantPod:         podWithoutClaims,
		},
		{
			description:     "extended resource / no old pod/ new with extended resource / enabled",
			extendedEnabled: true,
			oldPod:          noPod,
			newPod:          podWithExtendedResource,
			wantPod:         podWithExtendedResource,
		},
		{
			description:     "extended resource / old without claim / new with extended resource / enabled",
			extendedEnabled: true,
			oldPod:          podWithoutClaims,
			newPod:          podWithExtendedResource,
			wantPod:         podWithExtendedResource,
		},
		{
			description:                      "DRA node allocatable resources / no old pod / new with DRA node allocatable resource / disabled",
			enableDRANodeAllocatableResouces: false,
			oldPod:                           noPod,
			newPod:                           podWithDRANodeAllocatableResourceStatus,
			wantPod:                          podWithoutDRANodeAllocatableResourceStatus,
		},
		{
			description:                      "DRA node allocatable resources / no old pod / new with DRA node allocatable resource / enabled",
			enableDRANodeAllocatableResouces: true,
			oldPod:                           noPod,
			newPod:                           podWithDRANodeAllocatableResourceStatus,
			wantPod:                          podWithDRANodeAllocatableResourceStatus,
		},
		{
			description:                      "DRA node allocatable resources / old without node allocatable resource status / new with node allocatable resource status / disabled",
			enableDRANodeAllocatableResouces: false,
			oldPod:                           podWithoutDRANodeAllocatableResourceStatus,
			newPod:                           podWithDRANodeAllocatableResourceStatus,
			wantPod:                          podWithoutDRANodeAllocatableResourceStatus,
		},
		{
			description:                      "DRA node allocatable resources / old without node allocatable resource status / new with node allocatable resource status / enabled",
			enableDRANodeAllocatableResouces: true,
			oldPod:                           podWithoutDRANodeAllocatableResourceStatus,
			newPod:                           podWithDRANodeAllocatableResourceStatus,
			wantPod:                          podWithDRANodeAllocatableResourceStatus,
		},
		{
			description:                      "DRA node allocatable resources (overhead) / no old pod / new with DRA node allocatable resource (overhead) / disabled",
			enableDRANodeAllocatableResouces: false,
			oldPod:                           noPod,
			newPod:                           podWithDRANodeAllocatableResourceStatusOverhead,
			wantPod:                          podWithoutDRANodeAllocatableResourceStatus,
		},
		{
			description:                      "DRA node allocatable resources (overhead) / no old pod / new with DRA node allocatable resource (overhead) / enabled",
			enableDRANodeAllocatableResouces: true,
			oldPod:                           noPod,
			newPod:                           podWithDRANodeAllocatableResourceStatusOverhead,
			wantPod:                          podWithDRANodeAllocatableResourceStatusOverhead,
		},
		{
			description:                      "DRA node allocatable resources (overhead) / old without node allocatable resource status / new with node allocatable resource (overhead) status / disabled",
			enableDRANodeAllocatableResouces: false,
			oldPod:                           podWithoutDRANodeAllocatableResourceStatus,
			newPod:                           podWithDRANodeAllocatableResourceStatusOverhead,
			wantPod:                          podWithoutDRANodeAllocatableResourceStatus,
		},
		{
			description:                      "DRA node allocatable resources (overhead) / old without node allocatable resource status / new with node allocatable resource (overhead) status / enabled",
			enableDRANodeAllocatableResouces: true,
			oldPod:                           podWithoutDRANodeAllocatableResourceStatus,
			newPod:                           podWithDRANodeAllocatableResourceStatusOverhead,
			wantPod:                          podWithDRANodeAllocatableResourceStatusOverhead,
		},
	}

	for _, tc := range testcases {
		t.Run(tc.description, func(t *testing.T) {
			if !tc.extendedEnabled {
				featuregatetesting.SetFeatureGateEmulationVersionDuringTest(t, utilfeature.DefaultFeatureGate, version.MustParse("1.36"))
			}
			overrides := featuregatetesting.FeatureOverrides{
				features.DRAExtendedResource: tc.extendedEnabled,
			}
			if tc.enableDRANodeAllocatableResouces {
				overrides[features.DRANodeAllocatableResources] = true
			}
			featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, overrides)

			oldPod := tc.oldPod.DeepCopy()
			newPod := tc.newPod.DeepCopy()
			wantPod := tc.wantPod
			DropDisabledPodFields(newPod, oldPod)

			// old pod should never be changed
			if diff := cmp.Diff(oldPod, tc.oldPod); diff != "" {
				t.Errorf("old pod changed: %s", diff)
			}

			if diff := cmp.Diff(wantPod, newPod); diff != "" {
				t.Errorf("new pod changed (- want, + got): %s", diff)
			}
		})
	}
}

func TestDropDisabledPodStatusFields_HostIPs(t *testing.T) {
	podWithHostIPs := func() *api.PodStatus {
		return &api.PodStatus{
			HostIPs: makeHostIPs("10.0.0.1", "fd00:10::1"),
		}
	}

	podWithoutHostIPs := func() *api.PodStatus {
		return &api.PodStatus{
			HostIPs: nil,
		}
	}

	tests := []struct {
		name          string
		podStatus     *api.PodStatus
		oldPodStatus  *api.PodStatus
		wantPodStatus *api.PodStatus
	}{
		{
			name:         "old=without, new=without",
			oldPodStatus: podWithoutHostIPs(),
			podStatus:    podWithoutHostIPs(),

			wantPodStatus: podWithoutHostIPs(),
		},
		{
			name:         "old=without, new=with",
			oldPodStatus: podWithoutHostIPs(),
			podStatus:    podWithHostIPs(),

			wantPodStatus: podWithHostIPs(),
		},
		{
			name:         "old=with, new=without",
			oldPodStatus: podWithHostIPs(),
			podStatus:    podWithoutHostIPs(),

			wantPodStatus: podWithoutHostIPs(),
		},
		{
			name:         "old=with, new=with",
			oldPodStatus: podWithHostIPs(),
			podStatus:    podWithHostIPs(),

			wantPodStatus: podWithHostIPs(),
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dropDisabledPodStatusFields(tt.podStatus, tt.oldPodStatus, &api.PodSpec{}, &api.PodSpec{})

			if !reflect.DeepEqual(tt.podStatus, tt.wantPodStatus) {
				t.Errorf("dropDisabledStatusFields() = %v, want %v", tt.podStatus, tt.wantPodStatus)
			}
		})
	}
}

func makeHostIPs(ips ...string) []api.HostIP {
	ret := []api.HostIP{}
	for _, ip := range ips {
		ret = append(ret, api.HostIP{IP: ip})
	}
	return ret
}

func TestDropDisabledPodStatusFields_ObservedGeneration(t *testing.T) {
	now := metav1.NewTime(time.Now())

	podWithObservedGen := func() *api.PodStatus {
		return &api.PodStatus{
			ObservedGeneration: 1,
			Conditions: []api.PodCondition{{
				LastProbeTime:      now,
				LastTransitionTime: now,
			}},
		}
	}
	podWithObservedGenInConditions := func() *api.PodStatus {
		return &api.PodStatus{
			Conditions: []api.PodCondition{{
				LastProbeTime:      now,
				LastTransitionTime: now,
				ObservedGeneration: 1,
			}},
		}
	}

	podWithoutObservedGen := func() *api.PodStatus {
		return &api.PodStatus{
			Conditions: []api.PodCondition{{
				LastProbeTime:      now,
				LastTransitionTime: now,
			}},
		}
	}

	tests := []struct {
		name          string
		podStatus     *api.PodStatus
		oldPodStatus  *api.PodStatus
		wantPodStatus *api.PodStatus
	}{
		{
			name:          "old=without, new=without / feature gate on",
			oldPodStatus:  podWithoutObservedGen(),
			podStatus:     podWithoutObservedGen(),
			wantPodStatus: podWithoutObservedGen(),
		},
		{
			name:          "old=with, new=without / feature gate on",
			oldPodStatus:  podWithObservedGen(),
			podStatus:     podWithoutObservedGen(),
			wantPodStatus: podWithoutObservedGen(),
		},
		{
			name:          "old=with, new=with / feature gate on",
			oldPodStatus:  podWithObservedGen(),
			podStatus:     podWithObservedGen(),
			wantPodStatus: podWithObservedGen(),
		},
		{
			name:          "old=without, new=withInConditions / feature gate on",
			oldPodStatus:  podWithoutObservedGen(),
			podStatus:     podWithObservedGenInConditions(),
			wantPodStatus: podWithObservedGenInConditions(),
		},
		{
			name:          "old=withInConditions, new=without / feature gate on",
			oldPodStatus:  podWithObservedGenInConditions(),
			podStatus:     podWithoutObservedGen(),
			wantPodStatus: podWithoutObservedGen(),
		},
		{
			name:          "old=withInConditions, new=withInCondtions / feature gate on",
			oldPodStatus:  podWithObservedGenInConditions(),
			podStatus:     podWithObservedGenInConditions(),
			wantPodStatus: podWithObservedGenInConditions(),
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dropDisabledPodStatusFields(tt.podStatus, tt.oldPodStatus, &api.PodSpec{}, &api.PodSpec{})
			if !reflect.DeepEqual(tt.podStatus, tt.wantPodStatus) {
				t.Errorf("dropDisabledStatusFields() = %v, want %v", tt.podStatus, tt.wantPodStatus)
			}
		})
	}
}

func TestDropNodeInclusionPolicyFields(t *testing.T) {
	ignore := api.NodeInclusionPolicyIgnore
	honor := api.NodeInclusionPolicyHonor

	tests := []struct {
		name        string
		enabled     bool
		podSpec     *api.PodSpec
		oldPodSpec  *api.PodSpec
		wantPodSpec *api.PodSpec
	}{
		{
			name:    "feature disabled, both pods don't use the fields",
			enabled: false,
			oldPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{},
			},
			podSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{},
			},
			wantPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{},
			},
		},
		{
			name:    "feature disabled, only old pod use NodeAffinityPolicy field",
			enabled: false,
			oldPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{
					{NodeAffinityPolicy: &honor},
				},
			},
			podSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{},
			},
			wantPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{},
			},
		},
		{
			name:    "feature disabled, only old pod use NodeTaintsPolicy field",
			enabled: false,
			oldPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{
					{NodeTaintsPolicy: &ignore},
				},
			},
			podSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{},
			},
			wantPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{},
			},
		},
		{
			name:    "feature disabled, only current pod use NodeAffinityPolicy field",
			enabled: false,
			oldPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{},
			},
			podSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{
					{NodeAffinityPolicy: &honor},
				},
			},
			wantPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{{
					NodeAffinityPolicy: nil,
				}},
			},
		},
		{
			name:    "feature disabled, only current pod use NodeTaintsPolicy field",
			enabled: false,
			oldPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{},
			},
			podSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{
					{NodeTaintsPolicy: &ignore},
				},
			},
			wantPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{
					{NodeTaintsPolicy: nil},
				},
			},
		},
		{
			name:    "feature disabled, both pods use NodeAffinityPolicy fields",
			enabled: false,
			oldPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{
					{NodeAffinityPolicy: &honor},
				},
			},
			podSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{
					{NodeAffinityPolicy: &ignore},
				},
			},
			wantPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{
					{NodeAffinityPolicy: &ignore},
				},
			},
		},
		{
			name:    "feature disabled, both pods use NodeTaintsPolicy fields",
			enabled: false,
			oldPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{
					{NodeTaintsPolicy: &ignore},
				},
			},
			podSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{
					{NodeTaintsPolicy: &honor},
				},
			},
			wantPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{
					{NodeTaintsPolicy: &honor},
				},
			},
		},
		{
			name:    "feature enabled, both pods use the fields",
			enabled: true,
			oldPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{
					{
						NodeAffinityPolicy: &ignore,
						NodeTaintsPolicy:   &honor,
					},
				},
			},
			podSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{
					{
						NodeAffinityPolicy: &honor,
						NodeTaintsPolicy:   &ignore,
					},
				},
			},
			wantPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{
					{
						NodeAffinityPolicy: &honor,
						NodeTaintsPolicy:   &ignore,
					},
				},
			},
		},
		{
			name:    "feature enabled, only old pod use NodeAffinityPolicy field",
			enabled: true,
			oldPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{
					{
						NodeAffinityPolicy: &honor,
					},
				},
			},
			podSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{},
			},
			wantPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{},
			},
		},
		{
			name:    "feature enabled, only old pod use NodeTaintsPolicy field",
			enabled: true,
			oldPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{
					{
						NodeTaintsPolicy: &ignore,
					},
				},
			},
			podSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{},
			},
			wantPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{},
			},
		},
		{
			name:    "feature enabled, only current pod use NodeAffinityPolicy field",
			enabled: true,
			oldPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{},
			},
			podSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{
					{
						NodeAffinityPolicy: &ignore,
					},
				},
			},
			wantPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{
					{
						NodeAffinityPolicy: &ignore,
					},
				},
			},
		},
		{
			name:    "feature enabled, only current pod use NodeTaintsPolicy field",
			enabled: true,
			oldPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{},
			},
			podSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{
					{
						NodeTaintsPolicy: &honor,
					},
				},
			},
			wantPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{
					{
						NodeTaintsPolicy: &honor,
					},
				},
			},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			if !test.enabled {
				// TODO: this will be removed in 1.36
				featuregatetesting.SetFeatureGateEmulationVersionDuringTest(t, utilfeature.DefaultFeatureGate, version.MustParse("1.32"))
				featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.NodeInclusionPolicyInPodTopologySpread, test.enabled)
			}

			dropDisabledFields(test.podSpec, nil, test.oldPodSpec, nil)
			if diff := cmp.Diff(test.wantPodSpec, test.podSpec); diff != "" {
				t.Errorf("unexpected pod spec (-want, +got):\n%s", diff)
			}
		})
	}
}

func Test_dropDisabledMatchLabelKeysFieldInTopologySpread(t *testing.T) {
	tests := []struct {
		name        string
		enabled     bool
		podSpec     *api.PodSpec
		oldPodSpec  *api.PodSpec
		wantPodSpec *api.PodSpec
	}{
		{
			name:    "feature disabled, both pods don't use MatchLabelKeys fields",
			enabled: false,
			oldPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{},
			},
			podSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{},
			},
			wantPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{},
			},
		},
		{
			name:    "feature disabled, only old pod uses MatchLabelKeys field",
			enabled: false,
			oldPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{
					{MatchLabelKeys: []string{"foo"}},
				},
			},
			podSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{},
			},
			wantPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{},
			},
		},
		{
			name:    "feature disabled, only current pod uses MatchLabelKeys field",
			enabled: false,
			oldPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{},
			},
			podSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{
					{MatchLabelKeys: []string{"foo"}},
				},
			},
			wantPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{{}},
			},
		},
		{
			name:    "feature disabled, both pods use MatchLabelKeys fields",
			enabled: false,
			oldPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{
					{MatchLabelKeys: []string{"foo"}},
				},
			},
			podSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{
					{MatchLabelKeys: []string{"foo"}},
				},
			},
			wantPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{
					{MatchLabelKeys: []string{"foo"}},
				},
			},
		},
		{
			name:    "feature enabled, only old pod uses MatchLabelKeys field",
			enabled: true,
			oldPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{
					{MatchLabelKeys: []string{"foo"}},
				},
			},
			podSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{},
			},
			wantPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{},
			},
		},
		{
			name:    "feature enabled, only current pod uses MatchLabelKeys field",
			enabled: true,
			oldPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{},
			},
			podSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{
					{MatchLabelKeys: []string{"foo"}},
				},
			},
			wantPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{
					{MatchLabelKeys: []string{"foo"}},
				},
			},
		},
		{
			name:    "feature enabled, both pods use MatchLabelKeys fields",
			enabled: false,
			oldPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{
					{MatchLabelKeys: []string{"foo"}},
				},
			},
			podSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{
					{MatchLabelKeys: []string{"foo"}},
				},
			},
			wantPodSpec: &api.PodSpec{
				TopologySpreadConstraints: []api.TopologySpreadConstraint{
					{MatchLabelKeys: []string{"foo"}},
				},
			},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.MatchLabelKeysInPodTopologySpread, test.enabled)

			dropDisabledFields(test.podSpec, nil, test.oldPodSpec, nil)
			if diff := cmp.Diff(test.wantPodSpec, test.podSpec); diff != "" {
				t.Errorf("unexpected pod spec (-want, +got):\n%s", diff)
			}
		})
	}
}

func TestDropHostUsers(t *testing.T) {
	falseVar := false
	trueVar := true

	podWithoutHostUsers := func() *api.Pod {
		return &api.Pod{
			Spec: api.PodSpec{},
		}
	}
	podWithHostUsersFalse := func() *api.Pod {
		return &api.Pod{
			Spec: api.PodSpec{
				HostUsers: &falseVar,
			},
		}
	}
	podWithHostUsersTrue := func() *api.Pod {
		return &api.Pod{
			Spec: api.PodSpec{
				HostUsers: &trueVar,
			},
		}
	}

	podInfo := []struct {
		description  string
		hasHostUsers bool
		pod          func() *api.Pod
	}{
		{
			description:  "with hostUsers=true",
			hasHostUsers: true,
			pod:          podWithHostUsersTrue,
		},
		{
			description:  "with hostUsers=false",
			hasHostUsers: true,
			pod:          podWithHostUsersFalse,
		},
		{
			description: "with hostUsers=nil",
			pod:         func() *api.Pod { return nil },
		},
	}

	for _, enabled := range []bool{true, false} {
		for _, oldPodInfo := range podInfo {
			for _, newPodInfo := range podInfo {
				oldPodHasHostUsers, oldPod := oldPodInfo.hasHostUsers, oldPodInfo.pod()
				newPodHasHostUsers, newPod := newPodInfo.hasHostUsers, newPodInfo.pod()
				if newPod == nil {
					continue
				}

				t.Run(fmt.Sprintf("feature enabled=%v, old pod %v, new pod %v", enabled, oldPodInfo.description, newPodInfo.description), func(t *testing.T) {
					// Set emulation version so that the feature gate can be disabled in the test
					if !enabled {
						featuregatetesting.SetFeatureGateEmulationVersionDuringTest(t, utilfeature.DefaultFeatureGate, version.MustParse("1.35"))
						featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.UserNamespacesSupport, enabled)
					}

					DropDisabledPodFields(newPod, oldPod)

					// old pod should never be changed
					if !reflect.DeepEqual(oldPod, oldPodInfo.pod()) {
						t.Errorf("old pod changed: %v", cmp.Diff(oldPod, oldPodInfo.pod()))
					}

					switch {
					case enabled || oldPodHasHostUsers:
						// new pod should not be changed if the feature is enabled, or if the old pod had hostUsers
						if !reflect.DeepEqual(newPod, newPodInfo.pod()) {
							t.Errorf("new pod changed: %v", cmp.Diff(newPod, newPodInfo.pod()))
						}
					case newPodHasHostUsers:
						// new pod should be changed
						if reflect.DeepEqual(newPod, newPodInfo.pod()) {
							t.Errorf("new pod was not changed")
						}
						// new pod should not have hostUsers
						if exp := podWithoutHostUsers(); !reflect.DeepEqual(newPod, exp) {
							t.Errorf("new pod had hostUsers: %v", cmp.Diff(newPod, exp))
						}
					default:
						// new pod should not need to be changed
						if !reflect.DeepEqual(newPod, newPodInfo.pod()) {
							t.Errorf("new pod changed: %v", cmp.Diff(newPod, newPodInfo.pod()))
						}
					}
				})
			}
		}
	}

}

func TestDropGRPCContainerProbeTLS(t *testing.T) {
	grpcProbeModeTLS := func() *api.GRPCProbeMode {
		mode := api.GRPCProbeModeTLS
		return &mode
	}
	grpcTLSProbe := func() *api.Probe {
		return &api.Probe{
			ProbeHandler: api.ProbeHandler{
				GRPC: &api.GRPCAction{Port: 8443, Mode: grpcProbeModeTLS()},
			},
		}
	}
	grpcNoTLSProbe := func() *api.Probe {
		return &api.Probe{
			ProbeHandler: api.ProbeHandler{
				GRPC: &api.GRPCAction{Port: 8443},
			},
		}
	}
	podWithGRPCTLS := func() *api.Pod {
		return &api.Pod{
			Spec: api.PodSpec{
				Containers: []api.Container{
					{
						Name:           "container1",
						Image:          "image",
						LivenessProbe:  grpcTLSProbe(),
						ReadinessProbe: grpcTLSProbe(),
						StartupProbe:   grpcTLSProbe(),
					},
				},
				InitContainers: []api.Container{
					{
						Name:           "initcontainer1",
						Image:          "image",
						LivenessProbe:  grpcTLSProbe(),
						ReadinessProbe: grpcTLSProbe(),
						StartupProbe:   grpcTLSProbe(),
					},
				},
				EphemeralContainers: []api.EphemeralContainer{
					{
						EphemeralContainerCommon: api.EphemeralContainerCommon{
							Name:           "ephemeral1",
							Image:          "image",
							LivenessProbe:  grpcTLSProbe(),
							ReadinessProbe: grpcTLSProbe(),
							StartupProbe:   grpcTLSProbe(),
						},
					},
				},
			},
		}
	}
	podWithGRPCNoTLS := func() *api.Pod {
		return &api.Pod{
			Spec: api.PodSpec{
				Containers: []api.Container{
					{
						Name:           "container1",
						Image:          "image",
						LivenessProbe:  grpcNoTLSProbe(),
						ReadinessProbe: grpcNoTLSProbe(),
						StartupProbe:   grpcNoTLSProbe(),
					},
				},
				InitContainers: []api.Container{
					{
						Name:           "initcontainer1",
						Image:          "image",
						LivenessProbe:  grpcNoTLSProbe(),
						ReadinessProbe: grpcNoTLSProbe(),
						StartupProbe:   grpcNoTLSProbe(),
					},
				},
				EphemeralContainers: []api.EphemeralContainer{
					{
						EphemeralContainerCommon: api.EphemeralContainerCommon{
							Name:           "ephemeral1",
							Image:          "image",
							LivenessProbe:  grpcNoTLSProbe(),
							ReadinessProbe: grpcNoTLSProbe(),
							StartupProbe:   grpcNoTLSProbe(),
						},
					},
				},
			},
		}
	}

	podInfo := []struct {
		description string
		hasTLS      bool
		pod         func() *api.Pod
	}{
		{
			description: "with gRPC TLS",
			hasTLS:      true,
			pod:         podWithGRPCTLS,
		},
		{
			description: "without gRPC TLS",
			hasTLS:      false,
			pod:         podWithGRPCNoTLS,
		},
		{
			description: "nil pod",
			hasTLS:      false,
			pod:         func() *api.Pod { return nil },
		},
	}

	for _, enabled := range []bool{true, false} {
		for _, oldPodInfo := range podInfo {
			for _, newPodInfo := range podInfo {
				oldPodHasTLS, oldPod := oldPodInfo.hasTLS, oldPodInfo.pod()
				newPodHasTLS, newPod := newPodInfo.hasTLS, newPodInfo.pod()
				if newPod == nil {
					continue
				}

				t.Run(fmt.Sprintf("feature enabled=%v, old pod %v, new pod %v", enabled, oldPodInfo.description, newPodInfo.description), func(t *testing.T) {
					featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.GRPCContainerProbeTLS, enabled)

					DropDisabledPodFields(newPod, oldPod)

					// old pod should never be changed
					if !reflect.DeepEqual(oldPod, oldPodInfo.pod()) {
						t.Errorf("old pod changed: %v", cmp.Diff(oldPod, oldPodInfo.pod()))
					}

					switch {
					case enabled || oldPodHasTLS:
						// new pod should not be changed if the feature is enabled, or if the old pod had TLS
						if !reflect.DeepEqual(newPod, newPodInfo.pod()) {
							t.Errorf("new pod changed: %v", cmp.Diff(newPod, newPodInfo.pod()))
						}
					case newPodHasTLS:
						// new pod should be changed
						if reflect.DeepEqual(newPod, newPodInfo.pod()) {
							t.Errorf("new pod was not changed")
						}
						// new pod should not have TLS
						if exp := podWithGRPCNoTLS(); !reflect.DeepEqual(newPod, exp) {
							t.Errorf("new pod had TLS: %v", cmp.Diff(newPod, exp))
						}
					default:
						// new pod should not need to be changed
						if !reflect.DeepEqual(newPod, newPodInfo.pod()) {
							t.Errorf("new pod changed: %v", cmp.Diff(newPod, newPodInfo.pod()))
						}
					}
				})
			}
		}
	}
}

func TestDropAtomicWriteVolumeUserFields(t *testing.T) {
	volumesWithUserFields := func() *[]api.Volume {
		return &[]api.Volume{
			{
				Name: "secret",
				VolumeSource: api.VolumeSource{
					Secret: &api.SecretVolumeSource{
						DefaultUser: ptr.To[int64](1000),
						Items: []api.KeyToPath{
							{
								Key:  "key",
								Path: "filename",
								User: ptr.To[int64](1001),
							},
						},
					},
				},
			},
			{
				Name: "downwardapi",
				VolumeSource: api.VolumeSource{
					DownwardAPI: &api.DownwardAPIVolumeSource{
						DefaultUser: ptr.To[int64](1000),
						Items: []api.DownwardAPIVolumeFile{
							{
								FieldRef: &api.ObjectFieldSelector{APIVersion: "v1", FieldPath: "metadata.name"},
								Path:     "filename",
								User:     ptr.To[int64](1001),
							},
						},
					},
				},
			},
			{
				Name: "configmap",
				VolumeSource: api.VolumeSource{
					ConfigMap: &api.ConfigMapVolumeSource{
						DefaultUser: ptr.To[int64](1000),
						Items: []api.KeyToPath{
							{
								Key:  "key",
								Path: "filename",
								User: ptr.To[int64](1001),
							},
						},
					},
				},
			},
			{
				Name: "projected",
				VolumeSource: api.VolumeSource{
					Projected: &api.ProjectedVolumeSource{
						DefaultUser: ptr.To[int64](1000),
						Sources: []api.VolumeProjection{
							{
								Secret: &api.SecretProjection{
									Items: []api.KeyToPath{
										{
											Key:  "key",
											Path: "filename",
											User: ptr.To[int64](1001),
										},
									},
								},
							},
							{
								DownwardAPI: &api.DownwardAPIProjection{
									Items: []api.DownwardAPIVolumeFile{
										{
											FieldRef: &api.ObjectFieldSelector{APIVersion: "v1", FieldPath: "metadata.name"},
											Path:     "filename",
											User:     ptr.To[int64](1001),
										},
									},
								},
							},
							{
								ConfigMap: &api.ConfigMapProjection{
									Items: []api.KeyToPath{
										{
											Key:  "key",
											Path: "filename",
											User: ptr.To[int64](1001),
										},
									},
								},
							},
							{
								ServiceAccountToken: &api.ServiceAccountTokenProjection{
									Path: "foo",
									User: ptr.To[int64](1001),
								},
							},
							{
								ClusterTrustBundle: &api.ClusterTrustBundleProjection{
									Name: new("foo"),
									User: ptr.To[int64](1001),
								},
							},
							{
								PodCertificate: &api.PodCertificateProjection{
									SignerName: "foo.example.com/bar",
									User:       ptr.To[int64](1001),
								},
							},
						},
					},
				},
			},
		}
	}

	volumesWithoutUserFields := func() *[]api.Volume {
		return &[]api.Volume{
			{
				Name: "secret",
				VolumeSource: api.VolumeSource{
					Secret: &api.SecretVolumeSource{
						Items: []api.KeyToPath{
							{
								Key:  "key",
								Path: "filename",
							},
						},
					},
				},
			},
			{
				Name: "downwardapi",
				VolumeSource: api.VolumeSource{
					DownwardAPI: &api.DownwardAPIVolumeSource{
						Items: []api.DownwardAPIVolumeFile{
							{
								FieldRef: &api.ObjectFieldSelector{APIVersion: "v1", FieldPath: "metadata.name"},
								Path:     "filename",
							},
						},
					},
				},
			},
			{
				Name: "configmap",
				VolumeSource: api.VolumeSource{
					ConfigMap: &api.ConfigMapVolumeSource{
						Items: []api.KeyToPath{
							{
								Key:  "key",
								Path: "filename",
							},
						},
					},
				},
			},
			{
				Name: "projected",
				VolumeSource: api.VolumeSource{
					Projected: &api.ProjectedVolumeSource{
						Sources: []api.VolumeProjection{
							{
								Secret: &api.SecretProjection{
									Items: []api.KeyToPath{
										{
											Key:  "key",
											Path: "filename",
										},
									},
								},
							},
							{
								DownwardAPI: &api.DownwardAPIProjection{
									Items: []api.DownwardAPIVolumeFile{
										{
											FieldRef: &api.ObjectFieldSelector{APIVersion: "v1", FieldPath: "metadata.name"},
											Path:     "filename",
										},
									},
								},
							},
							{
								ConfigMap: &api.ConfigMapProjection{
									Items: []api.KeyToPath{
										{
											Key:  "key",
											Path: "filename",
										},
									},
								},
							},
							{
								ServiceAccountToken: &api.ServiceAccountTokenProjection{
									Path: "foo",
								},
							},
							{
								ClusterTrustBundle: &api.ClusterTrustBundleProjection{
									Name: new("foo"),
								},
							},
							{
								PodCertificate: &api.PodCertificateProjection{
									SignerName: "foo.example.com/bar",
								},
							},
						},
					},
				},
			},
		}
	}

	testCases := []struct {
		description    string
		featureEnabled bool
		oldPod         *api.PodSpec
		newPod         *api.PodSpec
		wantPod        *api.PodSpec
	}{
		{
			description: "feature gate disabled, can keep user fields on volumes",
			oldPod: &api.PodSpec{
				Volumes: *volumesWithUserFields(),
			},
			newPod: &api.PodSpec{
				Volumes: *volumesWithUserFields(),
			},
			wantPod: &api.PodSpec{
				Volumes: *volumesWithUserFields(),
			},
		},
		{
			description: "feature gate disabled, cannot add user fields to volumes",
			oldPod: &api.PodSpec{
				Volumes: []api.Volume{},
			},
			newPod: &api.PodSpec{
				Volumes: *volumesWithUserFields(),
			},
			wantPod: &api.PodSpec{
				Volumes: *volumesWithoutUserFields(),
			},
		},
		{
			description:    "feature gate enabled, can keep user fields on volumes",
			featureEnabled: true,
			oldPod: &api.PodSpec{
				Volumes: *volumesWithUserFields(),
			},
			newPod: &api.PodSpec{
				Volumes: *volumesWithUserFields(),
			},
			wantPod: &api.PodSpec{
				Volumes: *volumesWithUserFields(),
			},
		},
		{
			description:    "feature gate enabled, can add user fields to volumes",
			featureEnabled: true,
			oldPod: &api.PodSpec{
				Volumes: []api.Volume{},
			},
			newPod: &api.PodSpec{
				Volumes: *volumesWithUserFields(),
			},
			wantPod: &api.PodSpec{
				Volumes: *volumesWithUserFields(),
			},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.description, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.AtomicWriteVolumeUserFields, tc.featureEnabled)

			dropDisabledAtomicWriteVolumeUserFields(tc.newPod, tc.oldPod)
			if diff := cmp.Diff(tc.newPod, tc.wantPod); diff != "" {
				t.Fatalf("Unexpected modification to new pod; diff (-got +want)\n%s", diff)
			}
		})
	}
}

func TestDropPodLevelResources(t *testing.T) {
	containers := []api.Container{
		{
			Name:  "c1",
			Image: "image",
			Resources: api.ResourceRequirements{
				Requests: api.ResourceList{api.ResourceCPU: resource.MustParse("100m")},
				Limits:   api.ResourceList{api.ResourceCPU: resource.MustParse("200m")},
			},
		},
	}
	podWithPodLevelResources := func() *api.Pod {
		return &api.Pod{
			Spec: api.PodSpec{
				Resources: &api.ResourceRequirements{
					Requests: api.ResourceList{
						api.ResourceCPU:    resource.MustParse("100m"),
						api.ResourceMemory: resource.MustParse("50Gi"),
					},
					Limits: api.ResourceList{
						api.ResourceCPU:    resource.MustParse("100m"),
						api.ResourceMemory: resource.MustParse("50Gi"),
					},
				},
				Containers: containers,
			},
		}
	}

	podWithoutPodLevelResources := func() *api.Pod {
		return &api.Pod{
			Spec: api.PodSpec{
				Containers: containers,
			},
		}
	}

	podInfo := []struct {
		description          string
		hasPodLevelResources bool
		pod                  func() *api.Pod
	}{
		{
			description:          "has pod-level resources",
			hasPodLevelResources: true,
			pod:                  podWithPodLevelResources,
		},
		{
			description:          "does not have pod-level resources",
			hasPodLevelResources: false,
			pod:                  podWithoutPodLevelResources,
		},
		{
			description:          "is nil",
			hasPodLevelResources: false,
			pod:                  func() *api.Pod { return nil },
		},
		{
			description:          "is empty struct",
			hasPodLevelResources: false,
			// refactor to generalize and use podWithPodLevelResources()
			pod: func() *api.Pod {
				return &api.Pod{
					Spec: api.PodSpec{
						Resources:  &api.ResourceRequirements{},
						Containers: containers,
					},
				}
			},
		},
		{
			description:          "is empty Requests list",
			hasPodLevelResources: false,
			pod: func() *api.Pod {
				return &api.Pod{
					Spec: api.PodSpec{Resources: &api.ResourceRequirements{
						Requests: api.ResourceList{},
					}}}
			},
		},
		{
			description:          "is empty Limits list",
			hasPodLevelResources: false,
			pod: func() *api.Pod {
				return &api.Pod{
					Spec: api.PodSpec{Resources: &api.ResourceRequirements{
						Limits: api.ResourceList{},
					}}}
			},
		},
	}

	for _, enabled := range []bool{true, false} {
		for _, oldPodInfo := range podInfo {
			for _, newPodInfo := range podInfo {
				oldPodHasPodLevelResources, oldPod := oldPodInfo.hasPodLevelResources, oldPodInfo.pod()
				newPodHasPodLevelResources, newPod := newPodInfo.hasPodLevelResources, newPodInfo.pod()
				if newPod == nil {
					continue
				}

				t.Run(fmt.Sprintf("feature enabled=%v, old pod %v, new pod %v", enabled, oldPodInfo.description, newPodInfo.description), func(t *testing.T) {
					if !enabled {
						featuregatetesting.SetFeatureGateEmulationVersionDuringTest(t, utilfeature.DefaultFeatureGate, version.MustParse("1.37"))
					}
					featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.PodLevelResources, enabled)

					var oldPodSpec *api.PodSpec
					if oldPod != nil {
						oldPodSpec = &oldPod.Spec
					}

					dropDisabledFields(&newPod.Spec, nil, oldPodSpec, nil)

					// old pod should never be changed
					if !reflect.DeepEqual(oldPod, oldPodInfo.pod()) {
						t.Errorf("old pod changed: %v", cmp.Diff(oldPod, oldPodInfo.pod()))
					}

					switch {
					case enabled || oldPodHasPodLevelResources:
						// new pod shouldn't change if feature enabled or if old pod has
						// any pod level resources
						if !reflect.DeepEqual(newPod, newPodInfo.pod()) {
							t.Errorf("new pod changed: %v", cmp.Diff(newPod, newPodInfo.pod()))
						}
					case newPodHasPodLevelResources:
						// new pod should be changed
						if reflect.DeepEqual(newPod, newPodInfo.pod()) {
							t.Errorf("new pod was not changed")
						}
						// new pod should not have any pod-level resources
						if !reflect.DeepEqual(newPod, podWithoutPodLevelResources()) {
							t.Errorf("new pod has pod-level resources: %v", cmp.Diff(newPod, podWithoutPodLevelResources()))
						}
					default:
						if newPod.Spec.Resources != nil {
							t.Errorf("expected nil, got: %v", newPod.Spec.Resources)
						}
					}
				})
			}
		}
	}
}

func TestDropClusterTrustBundleProjectedVolumes(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ClusterTrustBundle, true)

	testCases := []struct {
		description                         string
		clusterTrustBundleProjectionEnabled bool
		oldPod                              *api.PodSpec
		newPod                              *api.PodSpec
		wantPod                             *api.PodSpec
	}{
		{
			description: "feature gate disabled, cannot add CTB volume to pod",
			oldPod: &api.PodSpec{
				Volumes: []api.Volume{},
			},
			newPod: &api.PodSpec{
				Volumes: []api.Volume{
					{
						Name: "foo",
						VolumeSource: api.VolumeSource{
							Projected: &api.ProjectedVolumeSource{
								Sources: []api.VolumeProjection{
									{
										ClusterTrustBundle: &api.ClusterTrustBundleProjection{
											Name: ptr.To("foo"),
										},
									},
								},
							}},
					},
				},
			},
			wantPod: &api.PodSpec{
				Volumes: []api.Volume{
					{
						Name: "foo",
						VolumeSource: api.VolumeSource{
							Projected: &api.ProjectedVolumeSource{
								Sources: []api.VolumeProjection{
									{},
								},
							}},
					},
				},
			},
		},
		{
			description: "feature gate disabled, can keep CTB volume on pod",
			oldPod: &api.PodSpec{
				Volumes: []api.Volume{
					{
						Name: "foo",
						VolumeSource: api.VolumeSource{
							Projected: &api.ProjectedVolumeSource{
								Sources: []api.VolumeProjection{
									{
										ClusterTrustBundle: &api.ClusterTrustBundleProjection{
											Name: ptr.To("foo"),
										},
									},
								},
							}},
					},
				},
			},
			newPod: &api.PodSpec{
				Volumes: []api.Volume{
					{
						Name: "foo",
						VolumeSource: api.VolumeSource{
							Projected: &api.ProjectedVolumeSource{
								Sources: []api.VolumeProjection{
									{
										ClusterTrustBundle: &api.ClusterTrustBundleProjection{
											Name: ptr.To("foo"),
										},
									},
								},
							}},
					},
				},
			},
			wantPod: &api.PodSpec{
				Volumes: []api.Volume{
					{
						Name: "foo",
						VolumeSource: api.VolumeSource{
							Projected: &api.ProjectedVolumeSource{
								Sources: []api.VolumeProjection{
									{
										ClusterTrustBundle: &api.ClusterTrustBundleProjection{
											Name: ptr.To("foo"),
										},
									},
								},
							}},
					},
				},
			},
		},
		{
			description:                         "feature gate enabled, can add CTB volume to pod",
			clusterTrustBundleProjectionEnabled: true,
			oldPod: &api.PodSpec{
				Volumes: []api.Volume{},
			},
			newPod: &api.PodSpec{
				Volumes: []api.Volume{
					{
						Name: "foo",
						VolumeSource: api.VolumeSource{
							Projected: &api.ProjectedVolumeSource{
								Sources: []api.VolumeProjection{
									{
										ClusterTrustBundle: &api.ClusterTrustBundleProjection{
											Name: ptr.To("foo"),
										},
									},
								},
							}},
					},
				},
			},
			wantPod: &api.PodSpec{
				Volumes: []api.Volume{
					{
						Name: "foo",
						VolumeSource: api.VolumeSource{
							Projected: &api.ProjectedVolumeSource{
								Sources: []api.VolumeProjection{
									{
										ClusterTrustBundle: &api.ClusterTrustBundleProjection{
											Name: ptr.To("foo"),
										},
									},
								},
							}},
					},
				},
			},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.description, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ClusterTrustBundleProjection, tc.clusterTrustBundleProjectionEnabled)

			dropDisabledClusterTrustBundleProjection(tc.newPod, tc.oldPod)
			if diff := cmp.Diff(tc.newPod, tc.wantPod); diff != "" {
				t.Fatalf("Unexpected modification to new pod; diff (-got +want)\n%s", diff)
			}
		})
	}
}

func TestDropPodCertificateProjectedVolumes(t *testing.T) {
	testCases := []struct {
		description                     string
		podCertificateProjectionEnabled bool
		oldPod                          *api.PodSpec
		newPod                          *api.PodSpec
		wantPod                         *api.PodSpec
	}{
		{
			description: "feature gate disabled, cannot add volume to pod",
			oldPod: &api.PodSpec{
				Volumes: []api.Volume{},
			},
			newPod: &api.PodSpec{
				Volumes: []api.Volume{
					{
						Name: "foo",
						VolumeSource: api.VolumeSource{
							Projected: &api.ProjectedVolumeSource{
								Sources: []api.VolumeProjection{
									{
										PodCertificate: &api.PodCertificateProjection{
											SignerName: "foo.example.com/bar",
										},
									},
								},
							}},
					},
				},
			},
			wantPod: &api.PodSpec{
				Volumes: []api.Volume{
					{
						Name: "foo",
						VolumeSource: api.VolumeSource{
							Projected: &api.ProjectedVolumeSource{
								Sources: []api.VolumeProjection{
									{},
								},
							}},
					},
				},
			},
		},
		{
			description: "feature gate disabled, can keep volume on pod",
			oldPod: &api.PodSpec{
				Volumes: []api.Volume{
					{
						Name: "foo",
						VolumeSource: api.VolumeSource{
							Projected: &api.ProjectedVolumeSource{
								Sources: []api.VolumeProjection{
									{
										PodCertificate: &api.PodCertificateProjection{
											SignerName: "foo.example.com/bar",
										},
									},
								},
							}},
					},
				},
			},
			newPod: &api.PodSpec{
				Volumes: []api.Volume{
					{
						Name: "foo",
						VolumeSource: api.VolumeSource{
							Projected: &api.ProjectedVolumeSource{
								Sources: []api.VolumeProjection{
									{
										PodCertificate: &api.PodCertificateProjection{
											SignerName: "foo.example.com/bar",
										},
									},
								},
							}},
					},
				},
			},
			wantPod: &api.PodSpec{
				Volumes: []api.Volume{
					{
						Name: "foo",
						VolumeSource: api.VolumeSource{
							Projected: &api.ProjectedVolumeSource{
								Sources: []api.VolumeProjection{
									{
										PodCertificate: &api.PodCertificateProjection{
											SignerName: "foo.example.com/bar",
										},
									},
								},
							}},
					},
				},
			},
		},
		{
			description:                     "feature gate enabled, can add volume to pod",
			podCertificateProjectionEnabled: true,
			oldPod: &api.PodSpec{
				Volumes: []api.Volume{},
			},
			newPod: &api.PodSpec{
				Volumes: []api.Volume{
					{
						Name: "foo",
						VolumeSource: api.VolumeSource{
							Projected: &api.ProjectedVolumeSource{
								Sources: []api.VolumeProjection{
									{
										PodCertificate: &api.PodCertificateProjection{
											SignerName: "foo.example.com/bar",
										},
									},
								},
							}},
					},
				},
			},
			wantPod: &api.PodSpec{
				Volumes: []api.Volume{
					{
						Name: "foo",
						VolumeSource: api.VolumeSource{
							Projected: &api.ProjectedVolumeSource{
								Sources: []api.VolumeProjection{
									{
										PodCertificate: &api.PodCertificateProjection{
											SignerName: "foo.example.com/bar",
										},
									},
								},
							}},
					},
				},
			},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.description, func(t *testing.T) {
			if !tc.podCertificateProjectionEnabled {
				featuregatetesting.SetFeatureGateEmulationVersionDuringTest(t, utilfeature.DefaultFeatureGate, version.MajorMinor(1, 37))
				featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.PodCertificateRequest, tc.podCertificateProjectionEnabled)
			}

			dropDisabledPodCertificateProjection(tc.newPod, tc.oldPod)
			if diff := cmp.Diff(tc.newPod, tc.wantPod); diff != "" {
				t.Fatalf("Unexpected modification to new pod; diff (-got +want)\n%s", diff)
			}
		})
	}
}

func TestDropContainerStopSignals(t *testing.T) {
	makeContainer := func(lifecycle *api.Lifecycle) api.Container {
		container := api.Container{Name: "foo"}
		if lifecycle != nil {
			container.Lifecycle = lifecycle
		}
		return container
	}

	makeEphemeralContainer := func(lifecycle *api.Lifecycle) api.EphemeralContainer {
		container := api.EphemeralContainer{
			EphemeralContainerCommon: api.EphemeralContainerCommon{Name: "foo"},
		}
		if lifecycle != nil {
			container.Lifecycle = lifecycle
		}
		return container
	}

	makePod := func(os api.OSName, containers []api.Container, initContainers []api.Container, ephemeralContainers []api.EphemeralContainer) *api.PodSpec {
		return &api.PodSpec{
			OS:                  &api.PodOS{Name: os},
			Containers:          containers,
			InitContainers:      initContainers,
			EphemeralContainers: ephemeralContainers,
		}
	}

	testCases := []struct {
		featuregateEnabled bool
		oldLifecycle       *api.Lifecycle
		newLifecycle       *api.Lifecycle
		expectedLifecycle  *api.Lifecycle
	}{
		// feature gate is turned on and stopsignal is not in use - Lifecycle stays nil
		{
			featuregateEnabled: true,
			oldLifecycle:       nil,
			newLifecycle:       nil,
			expectedLifecycle:  nil,
		},
		// feature gate is turned off and StopSignal is in use - StopSignal is not dropped
		{
			featuregateEnabled: false,
			oldLifecycle:       &api.Lifecycle{StopSignal: ptr.To(api.SIGTERM)},
			newLifecycle:       &api.Lifecycle{StopSignal: ptr.To(api.SIGTERM)},
			expectedLifecycle:  &api.Lifecycle{StopSignal: ptr.To(api.SIGTERM)},
		},
		// feature gate is turned off and StopSignal is not in use - Entire lifecycle is dropped
		{
			featuregateEnabled: false,
			oldLifecycle:       &api.Lifecycle{StopSignal: nil},
			newLifecycle:       &api.Lifecycle{StopSignal: ptr.To(api.SIGTERM)},
			expectedLifecycle:  nil,
		},
		// feature gate is turned on and StopSignal is in use - StopSignal is not dropped
		{
			featuregateEnabled: true,
			oldLifecycle:       &api.Lifecycle{StopSignal: nil},
			newLifecycle:       &api.Lifecycle{StopSignal: ptr.To(api.SIGTERM)},
			expectedLifecycle:  &api.Lifecycle{StopSignal: ptr.To(api.SIGTERM)},
		},
		// feature gate is turned off and PreStop is in use - StopSignal alone is dropped
		{
			featuregateEnabled: false,
			oldLifecycle: &api.Lifecycle{StopSignal: nil, PreStop: &api.LifecycleHandler{
				Exec: &api.ExecAction{Command: []string{"foo"}},
			}},
			newLifecycle: &api.Lifecycle{StopSignal: ptr.To(api.SIGTERM), PreStop: &api.LifecycleHandler{
				Exec: &api.ExecAction{Command: []string{"foo"}},
			}},
			expectedLifecycle: &api.Lifecycle{StopSignal: nil, PreStop: &api.LifecycleHandler{
				Exec: &api.ExecAction{Command: []string{"foo"}},
			}},
		},
		// feature gate is turned on and PreStop is in use - StopSignal is not dropped
		{
			featuregateEnabled: true,
			oldLifecycle: &api.Lifecycle{StopSignal: nil, PreStop: &api.LifecycleHandler{
				Exec: &api.ExecAction{Command: []string{"foo"}},
			}},
			newLifecycle: &api.Lifecycle{StopSignal: ptr.To(api.SIGTERM), PreStop: &api.LifecycleHandler{
				Exec: &api.ExecAction{Command: []string{"foo"}},
			}},
			expectedLifecycle: &api.Lifecycle{StopSignal: ptr.To(api.SIGTERM), PreStop: &api.LifecycleHandler{
				Exec: &api.ExecAction{Command: []string{"foo"}},
			}},
		},
		// feature gate is turned off and PreStop and StopSignal are in use - nothing is dropped
		{
			featuregateEnabled: true,
			oldLifecycle: &api.Lifecycle{StopSignal: ptr.To(api.SIGTERM), PreStop: &api.LifecycleHandler{
				Exec: &api.ExecAction{Command: []string{"foo"}},
			}},
			newLifecycle: &api.Lifecycle{StopSignal: ptr.To(api.SIGTERM), PreStop: &api.LifecycleHandler{
				Exec: &api.ExecAction{Command: []string{"foo"}},
			}},
			expectedLifecycle: &api.Lifecycle{StopSignal: ptr.To(api.SIGTERM), PreStop: &api.LifecycleHandler{
				Exec: &api.ExecAction{Command: []string{"foo"}},
			}},
		},
	}

	for i, tc := range testCases {
		t.Run(fmt.Sprintf("test_%d", i), func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ContainerStopSignals, tc.featuregateEnabled)
			// Containers
			{
				oldPod := makePod(api.Linux, []api.Container{makeContainer(tc.oldLifecycle.DeepCopy())}, nil, nil)
				newPod := makePod(api.Linux, []api.Container{makeContainer(tc.newLifecycle.DeepCopy())}, nil, nil)
				expectedPod := makePod(api.Linux, []api.Container{makeContainer(tc.expectedLifecycle.DeepCopy())}, nil, nil)
				dropDisabledFields(newPod, nil, oldPod, nil)

				if diff := cmp.Diff(expectedPod, newPod); diff != "" {
					t.Fatalf("Unexpected modification to new pod; diff (-got +want)\n%s", diff)
				}
			}
			// InitContainers
			{
				oldPod := makePod(api.Linux, nil, []api.Container{makeContainer(tc.oldLifecycle.DeepCopy())}, nil)
				newPod := makePod(api.Linux, nil, []api.Container{makeContainer(tc.newLifecycle.DeepCopy())}, nil)
				expectPod := makePod(api.Linux, nil, []api.Container{makeContainer(tc.expectedLifecycle.DeepCopy())}, nil)
				dropDisabledFields(newPod, nil, oldPod, nil)
				if diff := cmp.Diff(expectPod, newPod); diff != "" {
					t.Fatalf("Unexpected modification to new pod; diff (-got +want)\n%s", diff)
				}
			}
			// EphemeralContainers
			{
				oldPod := makePod(api.Linux, nil, nil, []api.EphemeralContainer{makeEphemeralContainer(tc.oldLifecycle.DeepCopy())})
				newPod := makePod(api.Linux, nil, nil, []api.EphemeralContainer{makeEphemeralContainer(tc.newLifecycle.DeepCopy())})
				expectPod := makePod(api.Linux, nil, nil, []api.EphemeralContainer{makeEphemeralContainer(tc.expectedLifecycle.DeepCopy())})
				dropDisabledFields(newPod, nil, oldPod, nil)
				if diff := cmp.Diff(expectPod, newPod); diff != "" {
					t.Fatalf("Unexpected modification to new pod; diff (-got +want)\n%s", diff)
				}
			}

		})
	}
}

func TestDropHTTPProbeProtocol(t *testing.T) {
	h2c := api.HTTPProtocolHTTP2

	makePodSpec := func(proto *api.HTTPProtocol) *api.PodSpec {
		return &api.PodSpec{
			Containers: []api.Container{{
				Name: "test",
				LivenessProbe: &api.Probe{
					ProbeHandler: api.ProbeHandler{
						HTTPGet: &api.HTTPGetAction{
							Path:     "/",
							Port:     intstr.FromInt32(80),
							Scheme:   api.URISchemeHTTP,
							Protocol: proto,
						},
					},
				},
			}},
		}
	}

	tests := []struct {
		name     string
		gate     bool
		oldProto *api.HTTPProtocol
		newProto *api.HTTPProtocol
		wantDrop bool
	}{
		{
			name:     "gate on, protocol set - keep",
			gate:     true,
			newProto: &h2c,
		},
		{
			name:     "gate off, old had protocol - keep (in use)",
			gate:     false,
			oldProto: &h2c,
			newProto: &h2c,
		},
		{
			name:     "gate off, old did not have protocol - drop protocol field only",
			gate:     false,
			newProto: &h2c,
			wantDrop: true,
		},
		{
			name: "gate off, both nil - no change",
			gate: false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.H2CContainerProbe, tc.gate)

			oldPodSpec := makePodSpec(tc.oldProto)
			newPodSpec := makePodSpec(tc.newProto)

			var expectedPodSpec *api.PodSpec
			if tc.wantDrop {
				expectedPodSpec = makePodSpec(nil)
			} else {
				expectedPodSpec = makePodSpec(tc.newProto)
			}

			dropDisabledFields(newPodSpec, nil, oldPodSpec, nil)

			if diff := cmp.Diff(expectedPodSpec, newPodSpec); diff != "" {
				t.Fatalf("unexpected result (-want +got):\n%s", diff)
			}
		})
	}
}

func TestSupplementalGroupsPolicyNotDropped(t *testing.T) {
	supplementalGroupsPolicyMerge := api.SupplementalGroupsPolicyMerge
	podWithSupplementalGroupsPolicy := func() *api.Pod {
		return &api.Pod{
			Spec: api.PodSpec{
				SecurityContext: &api.PodSecurityContext{
					SupplementalGroupsPolicy: &supplementalGroupsPolicyMerge,
				},
				Containers: []api.Container{
					{
						Name:  "c1",
						Image: "image",
					},
				},
			},
			Status: api.PodStatus{
				ContainerStatuses: []api.ContainerStatus{
					{
						Name:  "c1",
						Image: "image",
						User: &api.ContainerUser{
							Linux: &api.LinuxContainerUser{
								UID:                0,
								GID:                0,
								SupplementalGroups: []int64{0, 1000},
							},
						},
					},
				},
			},
		}
	}
	podWithoutSupplementalGroupsPolicy := func() *api.Pod {
		return &api.Pod{
			Spec: api.PodSpec{
				SecurityContext: &api.PodSecurityContext{},
				Containers: []api.Container{
					{
						Name:  "c1",
						Image: "image",
					},
				},
			},
			Status: api.PodStatus{
				ContainerStatuses: []api.ContainerStatus{
					{
						Name:  "c1",
						Image: "image",
					},
				},
			},
		}
	}

	podInfo := []struct {
		description string
		pod         func() *api.Pod
	}{
		{
			description: "with SupplementalGroupsPolicy and User",
			pod:         podWithSupplementalGroupsPolicy,
		},
		{
			description: "without SupplementalGroupsPolicy and User",
			pod:         podWithoutSupplementalGroupsPolicy,
		},
		{
			description: "is nil",
			pod:         func() *api.Pod { return nil },
		},
	}

	for _, oldPodInfo := range podInfo {
		for _, newPodInfo := range podInfo {
			oldPod := oldPodInfo.pod()
			newPod := newPodInfo.pod()
			if newPod == nil {
				continue
			}

			t.Run(
				fmt.Sprintf("old pod %v, new pod %v", oldPodInfo.description, newPodInfo.description),
				func(t *testing.T) {
					var oldPodSpec *api.PodSpec
					var oldPodStatus *api.PodStatus
					if oldPod != nil {
						oldPodSpec = &oldPod.Spec
						oldPodStatus = &oldPod.Status
					}
					dropDisabledFields(&newPod.Spec, nil, oldPodSpec, nil)
					dropDisabledPodStatusFields(&newPod.Status, oldPodStatus, &newPod.Spec, oldPodSpec)

					// SupplementalGroupsPolicy is GA and its feature gate has been
					// removed, so neither PodSpec.SecurityContext.SupplementalGroupsPolicy
					// nor ContainerStatus.User must ever be dropped.

					// old pod should never be changed
					if !reflect.DeepEqual(oldPod, oldPodInfo.pod()) {
						t.Errorf("old pod changed: %v", cmp.Diff(oldPod, oldPodInfo.pod()))
					}
					// new pod should never be changed
					if !reflect.DeepEqual(newPod, newPodInfo.pod()) {
						t.Errorf("new pod changed: %v", cmp.Diff(newPod, newPodInfo.pod()))
					}
				},
			)
		}
	}
}

func TestDropCgroupOptions(t *testing.T) {
	emptyCgroupOptions := &api.SecurityContext{CgroupOptions: &api.CgroupOptions{}}
	readOnlyCgroups := &api.SecurityContext{
		CgroupOptions: &api.CgroupOptions{MountMode: ptr.To(api.CgroupMountModeReadOnly)},
	}
	readWriteCgroups := &api.SecurityContext{
		CgroupOptions: &api.CgroupOptions{MountMode: ptr.To(api.CgroupMountModeReadWrite)},
	}
	makePod := func(initSC, containerSC, ephemeralSC *api.SecurityContext) *api.Pod {
		return &api.Pod{
			Spec: api.PodSpec{
				InitContainers: []api.Container{{Name: "i1", Image: "image", SecurityContext: initSC}},
				Containers:     []api.Container{{Name: "c1", Image: "image", SecurityContext: containerSC}},
				EphemeralContainers: []api.EphemeralContainer{{
					EphemeralContainerCommon: api.EphemeralContainerCommon{Name: "e1", Image: "image", SecurityContext: ephemeralSC},
				}},
			},
		}
	}
	podWithEmptyCgroupOptions := makePod(emptyCgroupOptions, emptyCgroupOptions, emptyCgroupOptions)
	podWithReadOnlyCgroups := makePod(readOnlyCgroups, readOnlyCgroups, readOnlyCgroups)
	podWithCgroupOptions := makePod(readWriteCgroups, readWriteCgroups, readWriteCgroups)
	podWithEphemeralCgroupOptions := makePod(&api.SecurityContext{}, &api.SecurityContext{}, readWriteCgroups)
	podWithoutCgroupOptions := makePod(&api.SecurityContext{}, &api.SecurityContext{}, &api.SecurityContext{})

	testcases := []struct {
		description string
		enabled     bool
		oldPod      *api.Pod
		newPod      *api.Pod
		wantPod     *api.Pod
	}{
		{
			description: "old with cgroupOptions / new with cgroupOptions / disabled",
			oldPod:      podWithCgroupOptions,
			newPod:      podWithCgroupOptions,
			wantPod:     podWithCgroupOptions,
		},
		{
			description: "old with empty cgroupOptions / new with cgroupOptions / disabled",
			oldPod:      podWithEmptyCgroupOptions,
			newPod:      podWithCgroupOptions,
			wantPod:     podWithCgroupOptions,
		},
		{
			description: "old with read-only cgroupOptions / new with cgroupOptions / disabled",
			oldPod:      podWithReadOnlyCgroups,
			newPod:      podWithCgroupOptions,
			wantPod:     podWithCgroupOptions,
		},
		{
			description: "old with cgroupOptions on the ephemeral container only / new with cgroupOptions / disabled",
			oldPod:      podWithEphemeralCgroupOptions,
			newPod:      podWithCgroupOptions,
			wantPod:     podWithCgroupOptions,
		},
		{
			description: "old without cgroupOptions / new with cgroupOptions / disabled",
			oldPod:      podWithoutCgroupOptions,
			newPod:      podWithCgroupOptions,
			wantPod:     podWithoutCgroupOptions,
		},
		{
			description: "nil old pod / new with cgroupOptions / disabled",
			oldPod:      nil,
			newPod:      podWithCgroupOptions,
			wantPod:     podWithoutCgroupOptions,
		},
		{
			description: "old without cgroupOptions / new with cgroupOptions on the ephemeral container only / disabled",
			oldPod:      podWithoutCgroupOptions,
			newPod:      podWithEphemeralCgroupOptions,
			wantPod:     podWithoutCgroupOptions,
		},
		{
			description: "old with cgroupOptions / new without cgroupOptions / disabled",
			oldPod:      podWithCgroupOptions,
			newPod:      podWithoutCgroupOptions,
			wantPod:     podWithoutCgroupOptions,
		},
		{
			description: "old without cgroupOptions / new without cgroupOptions / disabled",
			oldPod:      podWithoutCgroupOptions,
			newPod:      podWithoutCgroupOptions,
			wantPod:     podWithoutCgroupOptions,
		},

		{
			description: "old without cgroupOptions / new with cgroupOptions / enabled",
			enabled:     true,
			oldPod:      podWithoutCgroupOptions,
			newPod:      podWithCgroupOptions,
			wantPod:     podWithCgroupOptions,
		},
		{
			description: "nil old pod / new with cgroupOptions / enabled",
			enabled:     true,
			oldPod:      nil,
			newPod:      podWithCgroupOptions,
			wantPod:     podWithCgroupOptions,
		},
		{
			description: "old with cgroupOptions / new without cgroupOptions / enabled",
			enabled:     true,
			oldPod:      podWithCgroupOptions,
			newPod:      podWithoutCgroupOptions,
			wantPod:     podWithoutCgroupOptions,
		},
	}

	for _, tc := range testcases {
		t.Run(tc.description, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.CgroupOptions, tc.enabled)

			oldPod := tc.oldPod.DeepCopy()
			newPod := tc.newPod.DeepCopy()
			DropDisabledPodFields(newPod, oldPod)

			if diff := cmp.Diff(oldPod, tc.oldPod); diff != "" {
				t.Errorf("old pod changed: %s", diff)
			}

			if diff := cmp.Diff(tc.wantPod, newPod); diff != "" {
				t.Errorf("new pod changed (- want, + got): %s", diff)
			}
		})
	}
}

func TestDropImageVolumes(t *testing.T) {
	const (
		volumeNameImage = "volume"
		volumeNameOther = "volume-other"
	)
	anotherVolume := api.Volume{Name: volumeNameOther, VolumeSource: api.VolumeSource{HostPath: &api.HostPathVolumeSource{}}}
	podWithVolume := &api.Pod{
		Spec: api.PodSpec{
			Volumes: []api.Volume{
				{Name: volumeNameImage, VolumeSource: api.VolumeSource{Image: &api.ImageVolumeSource{}}},
				anotherVolume,
			},
			Containers: []api.Container{{
				VolumeMounts: []api.VolumeMount{{Name: volumeNameImage}, {Name: volumeNameOther}},
			}},
			InitContainers: []api.Container{{
				VolumeMounts: []api.VolumeMount{{Name: volumeNameImage}},
			}},
			EphemeralContainers: []api.EphemeralContainer{
				{EphemeralContainerCommon: api.EphemeralContainerCommon{
					VolumeMounts: []api.VolumeMount{{Name: volumeNameImage}},
				}},
			},
		},
	}

	podWithoutVolume := &api.Pod{
		Spec: api.PodSpec{
			Volumes:             []api.Volume{anotherVolume},
			Containers:          []api.Container{{VolumeMounts: []api.VolumeMount{{Name: volumeNameOther}}}},
			InitContainers:      []api.Container{{}},
			EphemeralContainers: []api.EphemeralContainer{{}},
		},
	}

	noPod := &api.Pod{}

	testcases := []struct {
		description string
		enabled     bool
		oldPod      *api.Pod
		newPod      *api.Pod
		wantPod     *api.Pod
	}{
		{
			description: "old with volume / new with volume / disabled",
			oldPod:      podWithVolume,
			newPod:      podWithVolume,
			wantPod:     podWithVolume,
		},
		{
			description: "old without volume / new with volume / disabled",
			oldPod:      podWithoutVolume,
			newPod:      podWithVolume,
			wantPod:     podWithoutVolume,
		},
		{
			description: "no old pod/ new with volume / disabled",
			oldPod:      noPod,
			newPod:      podWithVolume,
			wantPod:     podWithoutVolume,
		},
		{
			description: "nil old pod/ new with volume / disabled",
			oldPod:      nil,
			newPod:      podWithVolume,
			wantPod:     podWithoutVolume,
		},
		{
			description: "old with volume / new without volume / disabled",
			oldPod:      podWithVolume,
			newPod:      podWithoutVolume,
			wantPod:     podWithoutVolume,
		},
		{
			description: "old without volume / new without volume / disabled",
			oldPod:      podWithoutVolume,
			newPod:      podWithoutVolume,
			wantPod:     podWithoutVolume,
		},
		{
			description: "no old pod/ new without volume / disabled",
			oldPod:      noPod,
			newPod:      podWithoutVolume,
			wantPod:     podWithoutVolume,
		},

		{
			description: "old with volume / new with volume / enabled",
			enabled:     true,
			oldPod:      podWithVolume,
			newPod:      podWithVolume,
			wantPod:     podWithVolume,
		},
		{
			description: "old without volume / new with volume / enabled",
			enabled:     true,
			oldPod:      podWithoutVolume,
			newPod:      podWithVolume,
			wantPod:     podWithVolume,
		},
		{
			description: "no old pod/ new with volume / enabled",
			enabled:     true,
			oldPod:      noPod,
			newPod:      podWithVolume,
			wantPod:     podWithVolume,
		},

		{
			description: "old with volume / new without volume / enabled",
			enabled:     true,
			oldPod:      podWithVolume,
			newPod:      podWithoutVolume,
			wantPod:     podWithoutVolume,
		},
		{
			description: "old without volume / new without volume / enabled",
			enabled:     true,
			oldPod:      podWithoutVolume,
			newPod:      podWithoutVolume,
			wantPod:     podWithoutVolume,
		},
		{
			description: "no old pod/ new without volume / enabled",
			enabled:     true,
			oldPod:      noPod,
			newPod:      podWithoutVolume,
			wantPod:     podWithoutVolume,
		},
	}

	for _, tc := range testcases {
		t.Run(tc.description, func(t *testing.T) {
			if !tc.enabled {
				// Set emulation version to v1.35 (last version before GA) to allow disabling the feature gate
				featuregatetesting.SetFeatureGateEmulationVersionDuringTest(t, utilfeature.DefaultFeatureGate, version.MustParse("1.35"))
			}
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ImageVolume, tc.enabled)

			oldPod := tc.oldPod.DeepCopy()
			newPod := tc.newPod.DeepCopy()
			wantPod := tc.wantPod
			DropDisabledPodFields(newPod, oldPod)

			// old pod should never be changed
			if diff := cmp.Diff(oldPod, tc.oldPod); diff != "" {
				t.Errorf("old pod changed: %s", diff)
			}

			if diff := cmp.Diff(wantPod, newPod); diff != "" {
				t.Errorf("new pod changed (- want, + got): %s", diff)
			}
		})
	}
}

func TestDropSELinuxChangePolicy(t *testing.T) {
	podRecursive := &api.Pod{
		Spec: api.PodSpec{
			SecurityContext: &api.PodSecurityContext{
				SELinuxChangePolicy: ptr.To(api.SELinuxChangePolicyRecursive),
			},
		},
	}
	podMountOption := &api.Pod{
		Spec: api.PodSpec{
			SecurityContext: &api.PodSecurityContext{
				SELinuxChangePolicy: ptr.To(api.SELinuxChangePolicyMountOption),
			},
		},
	}
	podNull := &api.Pod{
		Spec: api.PodSpec{
			SecurityContext: &api.PodSecurityContext{
				SELinuxChangePolicy: nil,
			},
		},
	}

	tests := []struct {
		name    string
		oldPod  *api.Pod
		newPod  *api.Pod
		gates   []featuregate.Feature
		wantPod *api.Pod
	}{
		{
			name:    "no old pod, new pod with Recursive, all features disabled",
			oldPod:  nil,
			newPod:  podRecursive,
			gates:   nil,
			wantPod: podNull,
		},
		{
			name:    "no old pod, new pod with MountOption, all features disabled",
			oldPod:  nil,
			newPod:  podMountOption,
			gates:   nil,
			wantPod: podNull,
		},
		{
			name:    "old pod with Recursive, new pod with Recursive, all features disabled",
			oldPod:  podRecursive,
			newPod:  podRecursive,
			gates:   nil,
			wantPod: podRecursive,
		},
		{
			name:    "old pod with MountOption, new pod with Recursive, all features disabled",
			oldPod:  podMountOption,
			newPod:  podRecursive,
			gates:   nil,
			wantPod: podRecursive,
		},
		{
			name:    "no old pod, new pod with Recursive, SELinuxChangePolicy feature enabled",
			oldPod:  nil,
			newPod:  podRecursive,
			gates:   []featuregate.Feature{features.SELinuxChangePolicy},
			wantPod: podRecursive,
		},
		{
			name:    "no old pod, new pod with MountOption, SELinuxChangePolicy feature enabled",
			oldPod:  nil,
			newPod:  podMountOption,
			gates:   []featuregate.Feature{features.SELinuxChangePolicy},
			wantPod: podMountOption,
		},
		{
			name:    "old pod with Recursive, new pod with Recursive, SELinuxChangePolicy feature enabled",
			oldPod:  podRecursive,
			newPod:  podRecursive,
			gates:   []featuregate.Feature{features.SELinuxChangePolicy},
			wantPod: podRecursive,
		},
		{
			name:    "old pod with MountOption, new pod with Recursive, SELinuxChangePolicy feature enabled",
			oldPod:  podMountOption,
			newPod:  podRecursive,
			gates:   []featuregate.Feature{features.SELinuxChangePolicy},
			wantPod: podRecursive,
		},
		// In theory, SELinuxMount does not have any effect on dropping SELinuxChangePolicy field, but for completeness:
		{
			name:    "no old pod, new pod with Recursive, SELinuxChangePolicy + SELinuxMount features enabled",
			oldPod:  nil,
			newPod:  podRecursive,
			gates:   []featuregate.Feature{features.SELinuxChangePolicy, features.SELinuxMount},
			wantPod: podRecursive,
		},
		{
			name:    "no old pod, new pod with MountOption, SELinuxChangePolicy + SELinuxMount features enabled",
			oldPod:  nil,
			newPod:  podMountOption,
			gates:   []featuregate.Feature{features.SELinuxChangePolicy, features.SELinuxMount},
			wantPod: podMountOption,
		},
		{
			name:    "old pod with Recursive, new pod with Recursive, SELinuxChangePolicy + SELinuxMount features enabled",
			oldPod:  podRecursive,
			newPod:  podRecursive,
			gates:   []featuregate.Feature{features.SELinuxChangePolicy, features.SELinuxMount},
			wantPod: podRecursive,
		},
		{
			name:    "old pod with MountOption, new pod with Recursive, SELinuxChangePolicy + SELinuxMount features enabled",
			oldPod:  podMountOption,
			newPod:  podRecursive,
			gates:   []featuregate.Feature{features.SELinuxChangePolicy, features.SELinuxMount},
			wantPod: podRecursive,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			// un-lock locked feature gates, if necessary
			if !slices.Contains(tc.gates, features.SELinuxChangePolicy) {
				featuregatetesting.SetFeatureGateEmulationVersionDuringTest(t, utilfeature.DefaultFeatureGate, version.MustParse("1.35"))
			}
			// Set feature gates for the test. *Disable* those that are not in tc.gates.
			allGates := []featuregate.Feature{features.SELinuxChangePolicy, features.SELinuxMount}
			enabledGates := sets.New(tc.gates...)
			for _, gate := range allGates {
				enable := enabledGates.Has(gate)
				featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, gate, enable)
			}

			oldPod := tc.oldPod.DeepCopy()
			newPod := tc.newPod.DeepCopy()
			DropDisabledPodFields(newPod, oldPod)

			// old pod should never be changed
			if diff := cmp.Diff(oldPod, tc.oldPod); diff != "" {
				t.Errorf("old pod changed: %s", diff)
			}

			if diff := cmp.Diff(tc.wantPod, newPod); diff != "" {
				t.Errorf("new pod changed (- want, + got): %s", diff)
			}
		})
	}
}

func TestDefaultPodLevelResourcesLimitOnly(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.PodLevelResources, true)

	containersWithResources := []api.Container{
		{
			Name: "c1",
			Resources: api.ResourceRequirements{
				Requests: api.ResourceList{
					api.ResourceCPU:    resource.MustParse("100m"),
					api.ResourceMemory: resource.MustParse("100Mi"),
				},
				Limits: api.ResourceList{
					api.ResourceCPU:    resource.MustParse("100m"),
					api.ResourceMemory: resource.MustParse("100Mi"),
				},
			},
		},
	}
	containersWithHugePages := []api.Container{
		{
			Name: "c1",
			Resources: api.ResourceRequirements{
				Requests: api.ResourceList{
					api.ResourceCPU:                   resource.MustParse("100m"),
					api.ResourceName("hugepages-2Mi"): resource.MustParse("4Mi"),
					api.ResourceMemory:                resource.MustParse("100Mi"),
				},
				Limits: api.ResourceList{
					api.ResourceCPU:                   resource.MustParse("100m"),
					api.ResourceName("hugepages-2Mi"): resource.MustParse("4Mi"),
					api.ResourceMemory:                resource.MustParse("100Mi"),
				},
			},
		},
	}

	testCases := []struct {
		name              string
		containers        []api.Container
		podResources      *api.ResourceRequirements
		expectedResources *api.ResourceRequirements
	}{
		{
			// A pod whose only pod-level entry is limits.pids must come out of
			// defaulting untouched: no requests materialized from container
			// aggregates, no hugepage limits added.
			name:         "pids-only pod-level limits are not expanded",
			containers:   containersWithResources,
			podResources: &api.ResourceRequirements{Limits: api.ResourceList{api.ResourcePID: resource.MustParse("2048")}},
			expectedResources: &api.ResourceRequirements{
				Limits: api.ResourceList{api.ResourcePID: resource.MustParse("2048")},
			},
		},
		{
			name:         "pids-only pod-level limits with hugepage containers are not expanded",
			containers:   containersWithHugePages,
			podResources: &api.ResourceRequirements{Limits: api.ResourceList{api.ResourcePID: resource.MustParse("2048")}},
			expectedResources: &api.ResourceRequirements{
				Limits: api.ResourceList{api.ResourcePID: resource.MustParse("2048")},
			},
		},
		{
			// Control: a pod-level cpu limit still triggers normal defaulting
			// (requests from container aggregates, then the memory limit from
			// aggregated container limits).
			name:         "pod-level cpu limit still defaults requests",
			containers:   containersWithResources,
			podResources: &api.ResourceRequirements{Limits: api.ResourceList{api.ResourceCPU: resource.MustParse("200m")}},
			expectedResources: &api.ResourceRequirements{
				Requests: api.ResourceList{
					api.ResourceCPU:    resource.MustParse("100m"),
					api.ResourceMemory: resource.MustParse("100Mi"),
				},
				Limits: api.ResourceList{
					api.ResourceCPU:    resource.MustParse("200m"),
					api.ResourceMemory: resource.MustParse("100Mi"),
				},
			},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			pod := &api.Pod{
				Spec: api.PodSpec{
					Containers: tc.containers,
					Resources:  tc.podResources,
				},
			}
			DefaultPodLevelResources(pod)
			assert.Equal(t, tc.expectedResources, pod.Spec.Resources)
		})
	}
}

func TestHasAPIReferences(t *testing.T) {
	tests := []struct {
		name            string
		pod             *api.Pod
		expectRejection bool
		resource        string
	}{
		{
			name:            "Empty ServiceAccount in Static Pod",
			pod:             &api.Pod{Spec: api.PodSpec{}},
			expectRejection: false,
		},
		{
			name:            "Non empty ServiceAccount",
			pod:             &api.Pod{Spec: api.PodSpec{ServiceAccountName: "default"}},
			expectRejection: true,
			resource:        "serviceaccounts",
		},
		{
			name:            "Empty Volume list",
			pod:             &api.Pod{Spec: api.PodSpec{Volumes: nil}},
			expectRejection: false,
		},
		{
			name: "Non empty volume list with HostPath volume",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-hostpath", VolumeSource: api.VolumeSource{HostPath: &api.HostPathVolumeSource{}}},
			}}},
			expectRejection: false,
		},
		{
			name: "Non empty volume list with EmptyDir volume",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-emptydir", VolumeSource: api.VolumeSource{EmptyDir: &api.EmptyDirVolumeSource{}}},
			}}},
			expectRejection: false,
		},
		{
			name: "Non empty volume list with Secret volume",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-secret", VolumeSource: api.VolumeSource{Secret: &api.SecretVolumeSource{}}},
			}}},
			expectRejection: true,
			resource:        "secrets (via secret volumes)",
		},
		{
			name: "Non empty volume list with ConfigMap volume",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-configmap", VolumeSource: api.VolumeSource{ConfigMap: &api.ConfigMapVolumeSource{}}},
			}}},
			expectRejection: true,
			resource:        "configmaps (via configmap volumes)",
		},
		{
			name: "Non empty volume list with GCEPersistentDisk volume",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-gce", VolumeSource: api.VolumeSource{GCEPersistentDisk: &api.GCEPersistentDiskVolumeSource{}}},
			}}},
			expectRejection: false,
		},
		{
			name: "Non empty volume list with AWSElasticBlockStore volume",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-aws", VolumeSource: api.VolumeSource{AWSElasticBlockStore: &api.AWSElasticBlockStoreVolumeSource{}}},
			}}},
			expectRejection: false,
		},
		{
			name: "Non empty volume list with GitRepo volume",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-gitrepo", VolumeSource: api.VolumeSource{GitRepo: &api.GitRepoVolumeSource{}}},
			}}},
			expectRejection: false,
		},
		{
			name: "Non empty volume list with NFS volume",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-nfs", VolumeSource: api.VolumeSource{NFS: &api.NFSVolumeSource{}}},
			}}},
			expectRejection: false,
		},
		{
			name: "Non empty volume list with ISCSI volume",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-iscsi", VolumeSource: api.VolumeSource{ISCSI: &api.ISCSIVolumeSource{}}},
			}}},
			expectRejection: false,
		},
		{
			name: "Non empty volume list with Glusterfs volume",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-glusterfs", VolumeSource: api.VolumeSource{Glusterfs: &api.GlusterfsVolumeSource{}}},
			}}},
			expectRejection: true,
			resource:        "endpoints (via glusterFS volumes)",
		},
		{
			name: "Non empty volume list with PersistentVolumeClaim",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-pvc", VolumeSource: api.VolumeSource{PersistentVolumeClaim: &api.PersistentVolumeClaimVolumeSource{}}},
			}}},
			expectRejection: true,
			resource:        "persistentvolumeclaims",
		},
		{
			name: "Non empty volume list with RBD volume",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-rbd", VolumeSource: api.VolumeSource{RBD: &api.RBDVolumeSource{}}},
			}}},
			expectRejection: false,
		},
		{
			name: "Non empty volume list with FlexVolume volume",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-flexvolume", VolumeSource: api.VolumeSource{FlexVolume: &api.FlexVolumeSource{}}},
			}}},
			expectRejection: false,
		},
		{
			name: "Non empty volume list with Cinder volume",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-cinder", VolumeSource: api.VolumeSource{Cinder: &api.CinderVolumeSource{}}},
			}}},
			expectRejection: false,
		},
		{
			name: "Non empty volume list with CephFS volume",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-cephfs", VolumeSource: api.VolumeSource{CephFS: &api.CephFSVolumeSource{}}},
			}}},
			expectRejection: false,
		},
		{
			name: "Non empty volume list with Flocker volume",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-flocker", VolumeSource: api.VolumeSource{Flocker: &api.FlockerVolumeSource{}}},
			}}},
			expectRejection: false,
		},
		{
			name: "Non empty volume list with DownwardAPI volume",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-downwardapi", VolumeSource: api.VolumeSource{DownwardAPI: &api.DownwardAPIVolumeSource{}}},
			}}},
			expectRejection: false,
		},
		{
			name: "Non empty volume list with FC volume",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-fc", VolumeSource: api.VolumeSource{FC: &api.FCVolumeSource{}}},
			}}},
			expectRejection: false,
		},
		{
			name: "Non empty volume list with AzureFile volume",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-azurefile", VolumeSource: api.VolumeSource{AzureFile: &api.AzureFileVolumeSource{}}},
			}}},
			expectRejection: true,
			resource:        "secrets (via azureFile volumes)",
		},
		{
			name: "Non empty volume list with VsphereVolume volume",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-vsphere", VolumeSource: api.VolumeSource{VsphereVolume: &api.VsphereVirtualDiskVolumeSource{}}},
			}}},
			expectRejection: false,
		},
		{
			name: "Non empty volume list with Quobyte volume",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-quobyte", VolumeSource: api.VolumeSource{Quobyte: &api.QuobyteVolumeSource{}}},
			}}},
			expectRejection: false,
		},
		{
			name: "Non empty volume list with AzureDisk volume",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-azuredisk", VolumeSource: api.VolumeSource{AzureDisk: &api.AzureDiskVolumeSource{}}},
			}}},
			expectRejection: false,
		},
		{
			name: "Non empty volume list with PhotonPersistentDisk volume",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-photon", VolumeSource: api.VolumeSource{PhotonPersistentDisk: &api.PhotonPersistentDiskVolumeSource{}}},
			}}},
			expectRejection: false,
		},
		{
			name: "Non empty volume list with Projected volume with clustertrustbundles",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-projected", VolumeSource: api.VolumeSource{Projected: &api.ProjectedVolumeSource{Sources: []api.VolumeProjection{{ClusterTrustBundle: &api.ClusterTrustBundleProjection{}}}}}},
			}}},
			expectRejection: true,
			resource:        "clustertrustbundles",
		},
		{
			name: "Non empty volume list with Projected volume with podcertificates",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-projected", VolumeSource: api.VolumeSource{Projected: &api.ProjectedVolumeSource{Sources: []api.VolumeProjection{{PodCertificate: &api.PodCertificateProjection{}}}}}},
			}}},
			expectRejection: true,
			resource:        "podcertificates",
		},
		{
			name: "Non empty volume list with Projected volume with secrets",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-projected", VolumeSource: api.VolumeSource{Projected: &api.ProjectedVolumeSource{Sources: []api.VolumeProjection{{Secret: &api.SecretProjection{}}}}}},
			}}},
			expectRejection: true,
			resource:        "secrets (via projected volumes)",
		},
		{
			name: "Non empty volume list with Projected volume with configmap",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-projected", VolumeSource: api.VolumeSource{Projected: &api.ProjectedVolumeSource{Sources: []api.VolumeProjection{{ConfigMap: &api.ConfigMapProjection{}}}}}},
			}}},
			expectRejection: true,
			resource:        "configmaps (via projected volumes)",
		},
		{
			name: "Non empty volume list with Projected volume with serviceaccounttoken",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-projected", VolumeSource: api.VolumeSource{Projected: &api.ProjectedVolumeSource{Sources: []api.VolumeProjection{{ServiceAccountToken: &api.ServiceAccountTokenProjection{}}}}}},
			}}},
			expectRejection: true,
			resource:        "serviceaccounts (via projected volumes)",
		},
		{
			name: "Non empty volume list with Projected volume with downwardapi",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-projected", VolumeSource: api.VolumeSource{Projected: &api.ProjectedVolumeSource{Sources: []api.VolumeProjection{{DownwardAPI: &api.DownwardAPIProjection{}}}}}},
			}}},
			expectRejection: false,
		},
		{
			name: "Non empty volume list with Portworx volume",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-portworx", VolumeSource: api.VolumeSource{PortworxVolume: &api.PortworxVolumeSource{}}},
			}}},
			expectRejection: false,
		},
		{
			name: "Non empty volume list with ScaleIO volume",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-scaleio", VolumeSource: api.VolumeSource{ScaleIO: &api.ScaleIOVolumeSource{}}},
			}}},
			expectRejection: false,
		},
		{
			name: "Non empty volume list with StorageOS volume",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-storageos", VolumeSource: api.VolumeSource{StorageOS: &api.StorageOSVolumeSource{}}},
			}}},
			expectRejection: false,
		},
		{
			name: "Non empty volume list with CSI volume",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-csi", VolumeSource: api.VolumeSource{CSI: &api.CSIVolumeSource{}}},
			}}},
			expectRejection: true,
			resource:        "csidrivers (via CSI volumes)",
		},
		{
			name: "Non empty volume list with Ephemeral volume",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-ephemeral", VolumeSource: api.VolumeSource{Ephemeral: &api.EphemeralVolumeSource{}}},
			}}},
			expectRejection: true,
			resource:        "persistentvolumeclaims (via ephemeral volumes)",
		},
		{
			name: "Non empty volume list with Image volume",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-image", VolumeSource: api.VolumeSource{Image: &api.ImageVolumeSource{}}},
			}}},
			expectRejection: false,
		},
		{
			name:            "No envs",
			pod:             &api.Pod{Spec: api.PodSpec{}},
			expectRejection: false,
		},
		{
			name: "Non empty Env with value",
			pod: &api.Pod{Spec: api.PodSpec{
				Containers: []api.Container{
					{
						Name: "test-container",
						Env: []api.EnvVar{
							{
								Name:  "test-env",
								Value: "TEST_ENV_VAL",
							},
						},
					},
				},
			}},
			expectRejection: false,
		},
		{
			name: "Non empty EnvFrom with ConfigMap",
			pod: &api.Pod{Spec: api.PodSpec{
				Containers: []api.Container{
					{
						Name: "test-container",
						EnvFrom: []api.EnvFromSource{
							{ConfigMapRef: &api.ConfigMapEnvSource{LocalObjectReference: api.LocalObjectReference{Name: "test"}}},
						},
					},
				},
			}},
			expectRejection: true,
			resource:        "configmaps",
		},
		{
			name: "Non empty EnvFrom with Secret",
			pod: &api.Pod{Spec: api.PodSpec{
				Containers: []api.Container{
					{
						Name: "test-container",
						EnvFrom: []api.EnvFromSource{
							{SecretRef: &api.SecretEnvSource{LocalObjectReference: api.LocalObjectReference{Name: "test"}}},
						},
					},
				},
			}},
			expectRejection: true,
			resource:        "secrets",
		},
		{
			name: "Non empty Env with ConfigMap",
			pod: &api.Pod{Spec: api.PodSpec{
				Containers: []api.Container{
					{
						Name: "test-container",
						Env: []api.EnvVar{
							{
								Name:      "test-env",
								ValueFrom: &api.EnvVarSource{ConfigMapKeyRef: &api.ConfigMapKeySelector{LocalObjectReference: api.LocalObjectReference{Name: "test"}}},
							},
						},
					},
				},
			}},
			expectRejection: true,
			resource:        "configmaps",
		},
		{
			name: "Non empty Env with Secret",
			pod: &api.Pod{Spec: api.PodSpec{
				Containers: []api.Container{
					{
						Name: "test-container",
						Env: []api.EnvVar{
							{
								Name:      "test-env",
								ValueFrom: &api.EnvVarSource{SecretKeyRef: &api.SecretKeySelector{LocalObjectReference: api.LocalObjectReference{Name: "test"}}},
							},
						},
					},
				},
			}},
			expectRejection: true,
			resource:        "secrets",
		},
		{
			name: "Multiple volume list where invalid volume comes after valid volume source",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-portworx", VolumeSource: api.VolumeSource{PortworxVolume: &api.PortworxVolumeSource{}}},
				{Name: "test-volume-configmap", VolumeSource: api.VolumeSource{ConfigMap: &api.ConfigMapVolumeSource{}}},
			}}},
			expectRejection: true,
			resource:        "configmaps (via configmap volumes)",
		},
		{
			name: "Multiple volume list where invalid configmap volume comes after valid downwardapi projected volume",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-projected", VolumeSource: api.VolumeSource{Projected: &api.ProjectedVolumeSource{Sources: []api.VolumeProjection{{DownwardAPI: &api.DownwardAPIProjection{}}}}}},
				{Name: "test-volume-configmap", VolumeSource: api.VolumeSource{ConfigMap: &api.ConfigMapVolumeSource{}}},
			}}},
			expectRejection: true,
			resource:        "configmaps (via configmap volumes)",
		},
		{
			name: "Multiple volume list where invalid configmap projected volume comes after valid downwardapi projected volume",
			pod: &api.Pod{Spec: api.PodSpec{Volumes: []api.Volume{
				{Name: "test-volume-projected", VolumeSource: api.VolumeSource{Projected: &api.ProjectedVolumeSource{Sources: []api.VolumeProjection{{DownwardAPI: &api.DownwardAPIProjection{}}}}}},
				{Name: "test-volume-projected", VolumeSource: api.VolumeSource{Projected: &api.ProjectedVolumeSource{Sources: []api.VolumeProjection{{ConfigMap: &api.ConfigMapProjection{}}}}}},
			}}},
			expectRejection: true,
			resource:        "configmaps (via projected volumes)",
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			actualResult, resource, _ := HasAPIObjectReference(test.pod)
			if test.expectRejection != actualResult || resource != test.resource {
				t.Errorf("unexpected result, expected %v but got %v, expected resource %v, but got %v", test.expectRejection, actualResult, test.resource, resource)
			}
		})
	}
}

func TestDropHostnameOverride(t *testing.T) {
	podWithoutHostnameOverride := func() *api.Pod {
		return &api.Pod{
			Spec: api.PodSpec{},
		}
	}

	podWithHostnameOverride := func() *api.Pod {
		return &api.Pod{
			Spec: api.PodSpec{
				HostnameOverride: ptr.To("custom-hostname"),
			},
		}
	}

	oldPodInfo := []struct {
		description         string
		hasHostnameOverride bool
		pod                 func() *api.Pod
	}{
		{
			description:         "with HostnameOverride=true",
			hasHostnameOverride: true,
			pod:                 podWithHostnameOverride,
		},
		{
			description:         "with HostnameOverride=nil",
			hasHostnameOverride: false,
			pod:                 podWithoutHostnameOverride,
		},
	}

	newPodInfo := []struct {
		description         string
		hasHostnameOverride bool
		pod                 func() *api.Pod
	}{
		{
			description:         "with HostnameOverride=true",
			hasHostnameOverride: true,
			pod:                 podWithHostnameOverride,
		},
		{
			description:         "with HostnameOverride=nil",
			hasHostnameOverride: false,
			pod:                 podWithoutHostnameOverride,
		},
	}

	for _, enabled := range []bool{true, false} {
		for _, oldPodInfo := range oldPodInfo {
			for _, newPodInfo := range newPodInfo {
				oldPodHasHostnameOverride, oldPod := oldPodInfo.hasHostnameOverride, oldPodInfo.pod()
				newPodHasHostnameOverride, newPod := newPodInfo.hasHostnameOverride, newPodInfo.pod()

				t.Run(fmt.Sprintf("feature enabled=%v, old pod %v, new pod %v", enabled, oldPodInfo.description, newPodInfo.description), func(t *testing.T) {
					if !enabled {
						featuregatetesting.SetFeatureGateEmulationVersionDuringTest(t, utilfeature.DefaultFeatureGate, version.MustParse("1.36"))
					}
					featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.HostnameOverride, enabled)

					DropDisabledPodFields(newPod, oldPod)

					if !reflect.DeepEqual(oldPod, oldPodInfo.pod()) {
						t.Errorf("old pod changed: %v", cmp.Diff(oldPod, oldPodInfo.pod()))
					}

					switch {
					case enabled || oldPodHasHostnameOverride:
						if !reflect.DeepEqual(newPod, newPodInfo.pod()) {
							t.Errorf("new pod changed: %v", cmp.Diff(newPod, newPodInfo.pod()))
						}
					case newPodHasHostnameOverride:
						if exp := podWithoutHostnameOverride(); !reflect.DeepEqual(newPod, exp) {
							t.Errorf("new pod had HostnameOverride: %v", cmp.Diff(newPod, exp))
						}
					default:
						if !reflect.DeepEqual(newPod, newPodInfo.pod()) {
							t.Errorf("new pod changed: %v", cmp.Diff(newPod, newPodInfo.pod()))
						}
					}
				})
			}
		}
	}
}

func TestDropPodNetworkDefault(t *testing.T) {
	def := new(api.PodNetworkDefault)
	isolated := new(api.PodNetworkIsolated)
	for _, tc := range []struct {
		name    string
		enabled bool
		in, old *api.PodNetwork
		want    *api.PodNetwork
	}{
		{name: "gate enabled, Default kept", enabled: true, in: def, want: def},
		{name: "gate enabled, Isolated kept", enabled: true, in: isolated, want: isolated},
		{name: "gate disabled, Default dropped", enabled: false, in: def, want: nil},
		{name: "gate disabled, Default kept on update of a Default object", enabled: false, in: def, old: def, want: def},
		{name: "gate disabled, Default kept on update of an Isolated object", enabled: false, in: def, old: isolated, want: def},
		{name: "gate disabled, Isolated kept for validation", enabled: false, in: isolated, want: isolated},
		{name: "gate disabled, unset", enabled: false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.NetworkIsolatedPods, tc.enabled)
			pod := &api.Pod{Spec: api.PodSpec{PodNetwork: tc.in}}
			var oldPod *api.Pod
			if tc.old != nil {
				oldPod = &api.Pod{Spec: api.PodSpec{PodNetwork: tc.old}}
			}
			DropDisabledPodFields(pod, oldPod)
			if diff := cmp.Diff(tc.want, pod.Spec.PodNetwork); diff != "" {
				t.Errorf("unexpected podNetwork (-want +got):\n%s", diff)
			}
		})
	}
}

func TestSyncPodNetworkOnUpdate(t *testing.T) {
	spec := func(podNetwork *api.PodNetwork, hostNetwork bool) *api.PodSpec {
		return &api.PodSpec{PodNetwork: podNetwork, HostNetwork: hostNetwork}
	}
	def := new(api.PodNetworkDefault)
	isolated := new(api.PodNetworkIsolated)

	for _, tc := range []struct {
		name     string
		old, new *api.PodSpec
		want     *api.PodSpec
	}{
		// Nothing changed.
		{name: "unchanged unset", old: spec(nil, false), new: spec(nil, false), want: spec(nil, false)},
		{name: "unchanged Default", old: spec(def, false), new: spec(def, false), want: spec(def, false)},
		{name: "unchanged Isolated", old: spec(isolated, false), new: spec(isolated, false), want: spec(isolated, false)},
		{name: "unset to Isolated", old: spec(nil, false), new: spec(isolated, false), want: spec(isolated, false)},

		// A client that does not know the field sends the object back
		// without it: the stored value is kept.
		{name: "Isolated cleared by old client is kept", old: spec(isolated, false), new: spec(nil, false), want: spec(isolated, false)},
		{name: "Default cleared by old client is kept", old: spec(def, false), new: spec(nil, false), want: spec(def, false)},

		// The same kind of client turns hostNetwork on: the stored value gives
		// way, whether the request omitted the field (PUT) or carried the
		// stored value through (PATCH).
		{name: "old client PUT turns hostNetwork on, Isolated", old: spec(isolated, false), new: spec(nil, true), want: spec(nil, true)},
		{name: "old client PATCH turns hostNetwork on, Isolated", old: spec(isolated, false), new: spec(isolated, true), want: spec(nil, true)},
		{name: "old client PUT turns hostNetwork on, Default", old: spec(def, false), new: spec(nil, true), want: spec(nil, true)},
		{name: "old client PATCH turns hostNetwork on, Default", old: spec(def, false), new: spec(def, true), want: spec(nil, true)},

		// A value set in the same request as hostNetwork: true, on an object
		// that did not have that value: left for validation.
		{name: "Isolated set while turning hostNetwork on", old: spec(nil, false), new: spec(isolated, true), want: spec(isolated, true)},
		{name: "Isolated set on a hostNetwork object", old: spec(nil, true), new: spec(isolated, true), want: spec(isolated, true)},
		{name: "Default to Isolated while turning hostNetwork on", old: spec(def, false), new: spec(isolated, true), want: spec(isolated, true)},
		{name: "Isolated to Default while turning hostNetwork on", old: spec(isolated, false), new: spec(def, true), want: spec(def, true)},

		// hostNetwork already on, or turned off: nothing to reconcile.
		{name: "hostNetwork stays on, field omitted", old: spec(isolated, true), new: spec(nil, true), want: spec(isolated, true)},
		{name: "hostNetwork turned off, field omitted", old: spec(isolated, true), new: spec(nil, false), want: spec(isolated, false)},

		// Isolation is turned off with "Default".
		{name: "Isolated to Default", old: spec(isolated, false), new: spec(def, false), want: spec(def, false)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			oldCopy := tc.old.DeepCopy()
			got := tc.new.DeepCopy()
			SyncPodNetworkOnUpdate(got, tc.old)
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("unexpected spec (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(oldCopy, tc.old); diff != "" {
				t.Errorf("old spec changed (-want +got):\n%s", diff)
			}
		})
	}

	t.Run("nil specs", func(t *testing.T) {
		SyncPodNetworkOnUpdate(nil, spec(isolated, false))
		SyncPodNetworkOnUpdate(spec(isolated, false), nil)
		SyncPodNetworkOnTemplateUpdate(nil, nil)
	})

	t.Run("template", func(t *testing.T) {
		newTemplate := &api.PodTemplateSpec{Spec: *spec(nil, true)}
		SyncPodNetworkOnTemplateUpdate(newTemplate, &api.PodTemplateSpec{Spec: *spec(isolated, false)})
		if diff := cmp.Diff(spec(nil, true), &newTemplate.Spec); diff != "" {
			t.Errorf("unexpected template spec (-want +got):\n%s", diff)
		}
	})
}

func TestDropEmptyDirVolumeMode(t *testing.T) {
	mode := int32(0o755)

	podWithMode := func() *api.Pod {
		return &api.Pod{
			Spec: api.PodSpec{
				Volumes: []api.Volume{
					{
						Name: "vol",
						VolumeSource: api.VolumeSource{
							EmptyDir: &api.EmptyDirVolumeSource{Mode: &mode},
						},
					},
				},
			},
		}
	}
	podWithoutMode := func() *api.Pod {
		return &api.Pod{
			Spec: api.PodSpec{
				Volumes: []api.Volume{
					{
						Name: "vol",
						VolumeSource: api.VolumeSource{
							EmptyDir: &api.EmptyDirVolumeSource{},
						},
					},
				},
			},
		}
	}

	oldPodInfo := []struct {
		description string
		hasMode     bool
		pod         func() *api.Pod
	}{
		{
			description: "old pod with mode",
			hasMode:     true,
			pod:         podWithMode,
		},
		{
			description: "old pod without mode",
			hasMode:     false,
			pod:         podWithoutMode,
		},
	}

	newPodInfo := []struct {
		description string
		hasMode     bool
		pod         func() *api.Pod
	}{
		{
			description: "new pod with mode",
			hasMode:     true,
			pod:         podWithMode,
		},
		{
			description: "new pod without mode",
			hasMode:     false,
			pod:         podWithoutMode,
		},
	}

	for _, enabled := range []bool{true, false} {
		for _, oldPodInfo := range oldPodInfo {
			for _, newPodInfo := range newPodInfo {
				oldPodHasMode, oldPod := oldPodInfo.hasMode, oldPodInfo.pod()
				newPodHasMode, newPod := newPodInfo.hasMode, newPodInfo.pod()

				t.Run(fmt.Sprintf("feature enabled=%v, old pod %v, new pod %v", enabled, oldPodInfo.description, newPodInfo.description), func(t *testing.T) {
					featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.EmptyDirVolumeMode, enabled)

					DropDisabledPodFields(newPod, oldPod)

					if !reflect.DeepEqual(oldPod, oldPodInfo.pod()) {
						t.Errorf("old pod changed: %v", cmp.Diff(oldPod, oldPodInfo.pod()))
					}

					switch {
					case enabled || oldPodHasMode:
						if !reflect.DeepEqual(newPod, newPodInfo.pod()) {
							t.Errorf("new pod changed: %v", cmp.Diff(newPod, newPodInfo.pod()))
						}
					case newPodHasMode:
						if exp := podWithoutMode(); !reflect.DeepEqual(newPod, exp) {
							t.Errorf("new pod had EmptyDir Mode but should have been stripped: %v", cmp.Diff(newPod, exp))
						}
					default:
						if !reflect.DeepEqual(newPod, newPodInfo.pod()) {
							t.Errorf("new pod changed: %v", cmp.Diff(newPod, newPodInfo.pod()))
						}
					}
				})
			}
		}
	}
}

func TestDropHostCgroupNamespace(t *testing.T) {
	podWithHostCgroupNamespace := func() *api.Pod {
		return &api.Pod{
			Spec: api.PodSpec{
				InitContainers:      []api.Container{{Name: "init", HostCgroupNamespace: new(false)}},
				Containers:          []api.Container{{Name: "ctr", HostCgroupNamespace: new(true)}},
				EphemeralContainers: []api.EphemeralContainer{{EphemeralContainerCommon: api.EphemeralContainerCommon{Name: "eph", HostCgroupNamespace: new(true)}}},
			},
		}
	}
	podWithoutHostCgroupNamespace := func() *api.Pod {
		return &api.Pod{
			Spec: api.PodSpec{
				InitContainers:      []api.Container{{Name: "init"}},
				Containers:          []api.Container{{Name: "ctr"}},
				EphemeralContainers: []api.EphemeralContainer{{EphemeralContainerCommon: api.EphemeralContainerCommon{Name: "eph"}}},
			},
		}
	}

	podInfo := []struct {
		description string
		hasField    bool
		pod         func() *api.Pod
	}{
		{
			description: "pod with hostCgroupNamespace",
			hasField:    true,
			pod:         podWithHostCgroupNamespace,
		},
		{
			description: "pod without hostCgroupNamespace",
			hasField:    false,
			pod:         podWithoutHostCgroupNamespace,
		},
		{
			description: "is nil",
			hasField:    false,
			pod:         func() *api.Pod { return nil },
		},
	}

	for _, enabled := range []bool{true, false} {
		for _, oldPodInfo := range podInfo {
			for _, newPodInfo := range podInfo {
				oldPodHasField, oldPod := oldPodInfo.hasField, oldPodInfo.pod()
				newPodHasField, newPod := newPodInfo.hasField, newPodInfo.pod()
				if newPod == nil {
					continue
				}

				t.Run(fmt.Sprintf("feature enabled=%v, old pod %v, new pod %v", enabled, oldPodInfo.description, newPodInfo.description), func(t *testing.T) {
					featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.CgroupNamespacesSupport, enabled)

					var oldPodSpec *api.PodSpec
					if oldPod != nil {
						oldPodSpec = &oldPod.Spec
					}
					dropDisabledFields(&newPod.Spec, nil, oldPodSpec, nil)

					if !reflect.DeepEqual(oldPod, oldPodInfo.pod()) {
						t.Errorf("old pod changed: %v", cmp.Diff(oldPod, oldPodInfo.pod()))
					}

					switch {
					case enabled || oldPodHasField:
						if !reflect.DeepEqual(newPod, newPodInfo.pod()) {
							t.Errorf("new pod changed: %v", cmp.Diff(newPod, newPodInfo.pod()))
						}
					case newPodHasField:
						if exp := podWithoutHostCgroupNamespace(); !reflect.DeepEqual(newPod, exp) {
							t.Errorf("new pod had hostCgroupNamespace but should have been stripped: %v", cmp.Diff(newPod, exp))
						}
					default:
						if !reflect.DeepEqual(newPod, newPodInfo.pod()) {
							t.Errorf("new pod changed: %v", cmp.Diff(newPod, newPodInfo.pod()))
						}
					}
				})
			}
		}
	}
}

func TestDropVolumeBindMountOptions(t *testing.T) {
	podWithBindMountOptions := func() *api.Pod {
		return &api.Pod{
			Spec: api.PodSpec{
				Containers: []api.Container{
					{
						VolumeMounts: []api.VolumeMount{
							{Name: "vol", MountPath: "/mnt", BindMountOptions: []string{"noexec"}},
						},
					},
				},
			},
		}
	}
	podWithoutBindMountOptions := func() *api.Pod {
		return &api.Pod{
			Spec: api.PodSpec{
				Containers: []api.Container{
					{
						VolumeMounts: []api.VolumeMount{
							{Name: "vol", MountPath: "/mnt"},
						},
					},
				},
			},
		}
	}

	oldPodInfo := []struct {
		description         string
		hasBindMountOptions bool
		pod                 func() *api.Pod
	}{
		{
			description:         "old pod with bindMountOptions",
			hasBindMountOptions: true,
			pod:                 podWithBindMountOptions,
		},
		{
			description:         "old pod without bindMountOptions",
			hasBindMountOptions: false,
			pod:                 podWithoutBindMountOptions,
		},
	}

	newPodInfo := []struct {
		description         string
		hasBindMountOptions bool
		pod                 func() *api.Pod
	}{
		{
			description:         "new pod with bindMountOptions",
			hasBindMountOptions: true,
			pod:                 podWithBindMountOptions,
		},
		{
			description:         "new pod without bindMountOptions",
			hasBindMountOptions: false,
			pod:                 podWithoutBindMountOptions,
		},
	}

	for _, enabled := range []bool{true, false} {
		for _, oldPodInfo := range oldPodInfo {
			for _, newPodInfo := range newPodInfo {
				oldPodHasBindMountOptions, oldPod := oldPodInfo.hasBindMountOptions, oldPodInfo.pod()
				newPodHasBindMountOptions, newPod := newPodInfo.hasBindMountOptions, newPodInfo.pod()

				t.Run(fmt.Sprintf("feature enabled=%v, %v, %v", enabled, oldPodInfo.description, newPodInfo.description), func(t *testing.T) {
					featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.VolumeBindMountOptions, enabled)

					DropDisabledPodFields(newPod, oldPod)

					if !reflect.DeepEqual(oldPod, oldPodInfo.pod()) {
						t.Errorf("old pod changed: %v", cmp.Diff(oldPod, oldPodInfo.pod()))
					}

					switch {
					case enabled || oldPodHasBindMountOptions:
						if !reflect.DeepEqual(newPod, newPodInfo.pod()) {
							t.Errorf("new pod changed: %v", cmp.Diff(newPod, newPodInfo.pod()))
						}
					case newPodHasBindMountOptions:
						if exp := podWithoutBindMountOptions(); !reflect.DeepEqual(newPod, exp) {
							t.Errorf("new pod had bindMountOptions but should have been stripped: %v", cmp.Diff(newPod, exp))
						}
					default:
						if !reflect.DeepEqual(newPod, newPodInfo.pod()) {
							t.Errorf("new pod changed: %v", cmp.Diff(newPod, newPodInfo.pod()))
						}
					}
				})
			}
		}
	}
}

func TestDropFileKeyRefInUse(t *testing.T) {
	testCases := []struct {
		name           string
		featureEnabled bool
		oldPodSpec     *api.PodSpec
		newPodSpec     *api.PodSpec
		expectedSpec   *api.PodSpec
	}{
		{
			name:           "feature enabled - should not drop FileKeyRef",
			featureEnabled: true,
			oldPodSpec:     nil,
			newPodSpec: &api.PodSpec{
				Containers: []api.Container{
					{
						Name: "test-container",
						Env: []api.EnvVar{
							{
								Name: "TEST_ENV",
								ValueFrom: &api.EnvVarSource{
									FileKeyRef: &api.FileKeySelector{
										VolumeName: "test-volume",
										Path:       "/path/to/file",
										Key:        "test-key",
									},
								},
							},
						},
					},
				},
			},
			expectedSpec: &api.PodSpec{
				Containers: []api.Container{
					{
						Name: "test-container",
						Env: []api.EnvVar{
							{
								Name: "TEST_ENV",
								ValueFrom: &api.EnvVarSource{
									FileKeyRef: &api.FileKeySelector{
										VolumeName: "test-volume",
										Path:       "/path/to/file",
										Key:        "test-key",
									},
								},
							},
						},
					},
				},
			},
		},
		{
			name:           "feature disabled - old pod has FileKeyRef - should not drop",
			featureEnabled: false,
			oldPodSpec: &api.PodSpec{
				Containers: []api.Container{
					{
						Name: "old-container",
						Env: []api.EnvVar{
							{
								Name: "OLD_ENV",
								ValueFrom: &api.EnvVarSource{
									FileKeyRef: &api.FileKeySelector{
										VolumeName: "old-volume",
										Path:       "/old/path",
										Key:        "old-key",
									},
								},
							},
						},
					},
				},
			},
			newPodSpec: &api.PodSpec{
				Containers: []api.Container{
					{
						Name: "new-container",
						Env: []api.EnvVar{
							{
								Name: "NEW_ENV",
								ValueFrom: &api.EnvVarSource{
									FileKeyRef: &api.FileKeySelector{
										VolumeName: "new-volume",
										Path:       "/new/path",
										Key:        "new-key",
									},
								},
							},
						},
					},
				},
			},
			expectedSpec: &api.PodSpec{
				Containers: []api.Container{
					{
						Name: "new-container",
						Env: []api.EnvVar{
							{
								Name: "NEW_ENV",
								ValueFrom: &api.EnvVarSource{
									FileKeyRef: &api.FileKeySelector{
										VolumeName: "new-volume",
										Path:       "/new/path",
										Key:        "new-key",
									},
								},
							},
						},
					},
				},
			},
		},
		{
			name:           "feature disabled - old pod has no FileKeyRef - should drop",
			featureEnabled: false,
			oldPodSpec: &api.PodSpec{
				Containers: []api.Container{
					{
						Name: "old-container",
						Env: []api.EnvVar{
							{
								Name:  "OLD_ENV",
								Value: "old-value",
							},
						},
					},
				},
			},
			newPodSpec: &api.PodSpec{
				Containers: []api.Container{
					{
						Name: "new-container",
						Env: []api.EnvVar{
							{
								Name: "NEW_ENV",
								ValueFrom: &api.EnvVarSource{
									FileKeyRef: &api.FileKeySelector{
										VolumeName: "new-volume",
										Path:       "/new/path",
										Key:        "new-key",
									},
								},
							},
							{
								Name:  "REGULAR_ENV",
								Value: "regular-value",
							},
						},
					},
				},
			},
			expectedSpec: &api.PodSpec{
				Containers: []api.Container{
					{
						Name: "new-container",
						Env: []api.EnvVar{
							{
								Name: "NEW_ENV",
								ValueFrom: &api.EnvVarSource{
									FileKeyRef: nil,
								},
							},
							{
								Name:  "REGULAR_ENV",
								Value: "regular-value",
							},
						},
					},
				},
			},
		},
		{
			name:           "feature disabled - old pod is nil - should drop",
			featureEnabled: false,
			oldPodSpec:     nil,
			newPodSpec: &api.PodSpec{
				Containers: []api.Container{
					{
						Name: "test-container",
						Env: []api.EnvVar{
							{
								Name: "TEST_ENV",
								ValueFrom: &api.EnvVarSource{
									FileKeyRef: &api.FileKeySelector{
										VolumeName: "test-volume",
										Path:       "/path/to/file",
										Key:        "test-key",
									},
								},
							},
						},
					},
				},
			},
			expectedSpec: &api.PodSpec{
				Containers: []api.Container{
					{
						Name: "test-container",
						Env: []api.EnvVar{
							{
								Name: "TEST_ENV",
								ValueFrom: &api.EnvVarSource{
									FileKeyRef: nil,
								},
							},
						},
					},
				},
			},
		},
		{
			name:           "feature disabled - multiple containers with FileKeyRef - should drop all",
			featureEnabled: false,
			oldPodSpec:     nil,
			newPodSpec: &api.PodSpec{
				Containers: []api.Container{
					{
						Name: "container1",
						Env: []api.EnvVar{
							{
								Name: "ENV1",
								ValueFrom: &api.EnvVarSource{
									FileKeyRef: &api.FileKeySelector{
										VolumeName: "volume1",
										Path:       "/path1",
										Key:        "key1",
									},
								},
							},
						},
					},
					{
						Name: "container2",
						Env: []api.EnvVar{
							{
								Name: "ENV2",
								ValueFrom: &api.EnvVarSource{
									FileKeyRef: &api.FileKeySelector{
										VolumeName: "volume2",
										Path:       "/path2",
										Key:        "key2",
									},
								},
							},
						},
					},
				},
				InitContainers: []api.Container{
					{
						Name: "init-container",
						Env: []api.EnvVar{
							{
								Name: "INIT_ENV",
								ValueFrom: &api.EnvVarSource{
									FileKeyRef: &api.FileKeySelector{
										VolumeName: "init-volume",
										Path:       "/init/path",
										Key:        "init-key",
									},
								},
							},
						},
					},
				},
				EphemeralContainers: []api.EphemeralContainer{
					{
						EphemeralContainerCommon: api.EphemeralContainerCommon{
							Name: "ephemeral-container",
							Env: []api.EnvVar{
								{
									Name: "EPHEMERAL_ENV",
									ValueFrom: &api.EnvVarSource{
										FileKeyRef: &api.FileKeySelector{
											VolumeName: "ephemeral-volume",
											Path:       "/ephemeral/path",
											Key:        "ephemeral-key",
										},
									},
								},
							},
						},
					},
				},
			},
			expectedSpec: &api.PodSpec{
				Containers: []api.Container{
					{
						Name: "container1",
						Env: []api.EnvVar{
							{
								Name: "ENV1",
								ValueFrom: &api.EnvVarSource{
									FileKeyRef: nil,
								},
							},
						},
					},
					{
						Name: "container2",
						Env: []api.EnvVar{
							{
								Name: "ENV2",
								ValueFrom: &api.EnvVarSource{
									FileKeyRef: nil,
								},
							},
						},
					},
				},
				InitContainers: []api.Container{
					{
						Name: "init-container",
						Env: []api.EnvVar{
							{
								Name: "INIT_ENV",
								ValueFrom: &api.EnvVarSource{
									FileKeyRef: nil,
								},
							},
						},
					},
				},
				EphemeralContainers: []api.EphemeralContainer{
					{
						EphemeralContainerCommon: api.EphemeralContainerCommon{
							Name: "ephemeral-container",
							Env: []api.EnvVar{
								{
									Name: "EPHEMERAL_ENV",
									ValueFrom: &api.EnvVarSource{
										FileKeyRef: nil,
									},
								},
							},
						},
					},
				},
			},
		},
		{
			name:           "feature disabled - mixed env vars - should only drop FileKeyRef",
			featureEnabled: false,
			oldPodSpec:     nil,
			newPodSpec: &api.PodSpec{
				Containers: []api.Container{
					{
						Name: "test-container",
						Env: []api.EnvVar{
							{
								Name:  "REGULAR_ENV",
								Value: "regular-value",
							},
							{
								Name: "FILE_KEY_ENV",
								ValueFrom: &api.EnvVarSource{
									FileKeyRef: &api.FileKeySelector{
										VolumeName: "test-volume",
										Path:       "/path/to/file",
										Key:        "test-key",
									},
								},
							},
							{
								Name: "SECRET_ENV",
								ValueFrom: &api.EnvVarSource{
									SecretKeyRef: &api.SecretKeySelector{
										LocalObjectReference: api.LocalObjectReference{
											Name: "test-secret",
										},
										Key: "secret-key",
									},
								},
							},
						},
					},
				},
			},
			expectedSpec: &api.PodSpec{
				Containers: []api.Container{
					{
						Name: "test-container",
						Env: []api.EnvVar{
							{
								Name:  "REGULAR_ENV",
								Value: "regular-value",
							},
							{
								Name: "FILE_KEY_ENV",
								ValueFrom: &api.EnvVarSource{
									FileKeyRef: nil,
								},
							},
							{
								Name: "SECRET_ENV",
								ValueFrom: &api.EnvVarSource{
									SecretKeyRef: &api.SecretKeySelector{
										LocalObjectReference: api.LocalObjectReference{
											Name: "test-secret",
										},
										Key: "secret-key",
									},
								},
							},
						},
					},
				},
			},
		},
		{
			name:           "feature disabled - container with nil Env - should not panic",
			featureEnabled: false,
			oldPodSpec:     nil,
			newPodSpec: &api.PodSpec{
				Containers: []api.Container{
					{
						Name: "test-container",
						Env:  nil,
					},
				},
			},
			expectedSpec: &api.PodSpec{
				Containers: []api.Container{
					{
						Name: "test-container",
						Env:  nil,
					},
				},
			},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.EnvFiles, tc.featureEnabled)
			newPodSpecCopy := tc.newPodSpec.DeepCopy()
			dropFileKeyRefInUse(newPodSpecCopy, tc.oldPodSpec)

			if diff := cmp.Diff(tc.expectedSpec, newPodSpecCopy); diff != "" {
				t.Errorf("new pod changed (- want, + got): %s", diff)
			}

			if tc.oldPodSpec != nil {
				oldPodSpecCopy := tc.oldPodSpec.DeepCopy()
				// old pod should never be changed
				if diff := cmp.Diff(tc.oldPodSpec, oldPodSpecCopy); diff != "" {
					t.Errorf("old pod changed: %s", diff)
				}
			}
		})
	}
}

// TestPodFileKeyRefInUse tests the podFileKeyRefInUse function
func TestPodFileKeyRefInUse(t *testing.T) {
	testCases := []struct {
		name     string
		podSpec  *api.PodSpec
		expected bool
	}{
		{
			name:     "nil pod spec",
			podSpec:  nil,
			expected: false,
		},
		{
			name: "pod spec with FileKeyRef in container",
			podSpec: &api.PodSpec{
				Containers: []api.Container{
					{
						Name: "test-container",
						Env: []api.EnvVar{
							{
								Name: "TEST_ENV",
								ValueFrom: &api.EnvVarSource{
									FileKeyRef: &api.FileKeySelector{
										VolumeName: "test-volume",
										Path:       "/path/to/file",
										Key:        "test-key",
									},
								},
							},
						},
					},
				},
			},
			expected: true,
		},
		{
			name: "pod spec with FileKeyRef in init container",
			podSpec: &api.PodSpec{
				InitContainers: []api.Container{
					{
						Name: "init-container",
						Env: []api.EnvVar{
							{
								Name: "INIT_ENV",
								ValueFrom: &api.EnvVarSource{
									FileKeyRef: &api.FileKeySelector{
										VolumeName: "init-volume",
										Path:       "/init/path",
										Key:        "init-key",
									},
								},
							},
						},
					},
				},
			},
			expected: true,
		},
		{
			name: "pod spec with FileKeyRef in ephemeral container",
			podSpec: &api.PodSpec{
				EphemeralContainers: []api.EphemeralContainer{
					{
						EphemeralContainerCommon: api.EphemeralContainerCommon{
							Name: "ephemeral-container",
							Env: []api.EnvVar{
								{
									Name: "EPHEMERAL_ENV",
									ValueFrom: &api.EnvVarSource{
										FileKeyRef: &api.FileKeySelector{
											VolumeName: "ephemeral-volume",
											Path:       "/ephemeral/path",
											Key:        "ephemeral-key",
										},
									},
								},
							},
						},
					},
				},
			},
			expected: true,
		},
		{
			name: "pod spec without FileKeyRef",
			podSpec: &api.PodSpec{
				Containers: []api.Container{
					{
						Name: "test-container",
						Env: []api.EnvVar{
							{
								Name:  "REGULAR_ENV",
								Value: "regular-value",
							},
							{
								Name: "SECRET_ENV",
								ValueFrom: &api.EnvVarSource{
									SecretKeyRef: &api.SecretKeySelector{
										LocalObjectReference: api.LocalObjectReference{
											Name: "test-secret",
										},
										Key: "secret-key",
									},
								},
							},
						},
					},
				},
			},
			expected: false,
		},
		{
			name: "pod spec with nil Env in container",
			podSpec: &api.PodSpec{
				Containers: []api.Container{
					{
						Name: "test-container",
						Env:  nil,
					},
				},
			},
			expected: false,
		},
		{
			name: "pod spec with env var without ValueFrom",
			podSpec: &api.PodSpec{
				Containers: []api.Container{
					{
						Name: "test-container",
						Env: []api.EnvVar{
							{
								Name:  "REGULAR_ENV",
								Value: "regular-value",
							},
						},
					},
				},
			},
			expected: false,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			result := podFileKeyRefInUse(tc.podSpec)
			if result != tc.expected {
				t.Errorf("expected %v, got %v", tc.expected, result)
			}
		})
	}
}

func Test_dropContainerRestartRules(t *testing.T) {
	var (
		always = api.ContainerRestartPolicyAlways
		rules  = []api.ContainerRestartRule{{
			Action: api.ContainerRestartRuleActionRestart,
			ExitCodes: &api.ContainerRestartRuleOnExitCodes{
				Operator: api.ContainerRestartRuleOnExitCodesOpIn,
				Values:   []int32{42},
			},
		}}
	)

	initContainerWithRules := &api.Pod{
		Spec: api.PodSpec{
			InitContainers: []api.Container{{
				RestartPolicy:      &always,
				RestartPolicyRules: rules,
			}},
		},
	}
	initContainerWithoutRules := &api.Pod{
		Spec: api.PodSpec{
			InitContainers: []api.Container{{
				RestartPolicy: &always,
			}},
		},
	}
	regularContainerWithRules := &api.Pod{
		Spec: api.PodSpec{
			Containers: []api.Container{{
				RestartPolicy:      &always,
				RestartPolicyRules: rules,
			}},
		},
	}
	regularContainerWithoutRules := &api.Pod{
		Spec: api.PodSpec{
			Containers: []api.Container{{}},
		},
	}
	ephemeralContainerWithRules := &api.Pod{
		Spec: api.PodSpec{
			EphemeralContainers: []api.EphemeralContainer{{
				EphemeralContainerCommon: api.EphemeralContainerCommon{
					RestartPolicy:      &always,
					RestartPolicyRules: rules,
				},
			}},
		},
	}
	ephemeralContainerWithoutRules := &api.Pod{
		Spec: api.PodSpec{
			EphemeralContainers: []api.EphemeralContainer{{}},
		},
	}

	cases := []struct {
		name           string
		oldPod         *api.Pod
		newPod         *api.Pod
		featureEnabled bool
		expected       *api.Pod
	}{
		{
			name:     "drop init container rules",
			newPod:   initContainerWithRules,
			expected: initContainerWithoutRules,
		},
		{
			name:     "drop regular container rules",
			newPod:   regularContainerWithRules,
			expected: regularContainerWithoutRules,
		},
		{
			name:     "drop ephemeral container rules",
			newPod:   ephemeralContainerWithRules,
			expected: ephemeralContainerWithoutRules,
		},
		{
			name:           "not drop init container rules when feature gate enabled",
			newPod:         initContainerWithRules,
			featureEnabled: true,
			expected:       initContainerWithRules,
		},
		{
			name:           "not drop regular container rules when feature gate enabled",
			newPod:         regularContainerWithRules,
			featureEnabled: true,
			expected:       regularContainerWithRules,
		},
		{
			name:     "not drop regular container rules when old container has rules",
			oldPod:   regularContainerWithRules,
			newPod:   regularContainerWithRules,
			expected: regularContainerWithRules,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ContainerRestartRules, tc.featureEnabled)

			oldPod := tc.oldPod.DeepCopy()
			newPod := tc.newPod.DeepCopy()
			wantPod := tc.expected
			DropDisabledPodFields(newPod, oldPod)

			// old pod should never be changed
			if diff := cmp.Diff(oldPod, tc.oldPod); diff != "" {
				t.Errorf("old pod changed: %s", diff)
			}

			if diff := cmp.Diff(wantPod, newPod); diff != "" {
				t.Errorf("new pod changed (- want, + got): %s", diff)
			}
		})
	}
}

func TestDisabledSchedulingGroup(t *testing.T) {
	podWithSchedulingGroup := &api.Pod{
		Spec: api.PodSpec{
			SchedulingGroup: &api.PodSchedulingGroup{
				PodGroupName: new("pg"),
			},
		},
	}
	podWithoutSchedulingGroup := &api.Pod{
		Spec: api.PodSpec{},
	}

	tests := []struct {
		name    string
		enabled bool
		oldPod  *api.Pod
		newPod  *api.Pod
		wantPod *api.Pod
	}{
		{
			name:    "old with scheduling group / new with scheduling group / disabled",
			oldPod:  podWithSchedulingGroup,
			newPod:  podWithSchedulingGroup,
			wantPod: podWithSchedulingGroup,
		},
		{
			name:    "old without scheduling group / new with scheduling group / disabled",
			oldPod:  podWithoutSchedulingGroup,
			newPod:  podWithSchedulingGroup,
			wantPod: podWithoutSchedulingGroup,
		},
		{
			name:    "old with scheduling group / new without scheduling group / disabled",
			oldPod:  podWithSchedulingGroup,
			newPod:  podWithoutSchedulingGroup,
			wantPod: podWithoutSchedulingGroup,
		},
		{
			name:    "old without scheduling group / new without scheduling group / disabled",
			oldPod:  podWithoutSchedulingGroup,
			newPod:  podWithoutSchedulingGroup,
			wantPod: podWithoutSchedulingGroup,
		},
		{
			name:    "old with scheduling group / new with scheduling group / enabled",
			enabled: true,
			oldPod:  podWithSchedulingGroup,
			newPod:  podWithSchedulingGroup,
			wantPod: podWithSchedulingGroup,
		},
		{
			name:    "old without scheduling group / new with scheduling group / enabled",
			enabled: true,
			oldPod:  podWithoutSchedulingGroup,
			newPod:  podWithSchedulingGroup,
			wantPod: podWithSchedulingGroup,
		},
		{
			name:    "old with scheduling group / new without scheduling group / enabled",
			enabled: true,
			oldPod:  podWithSchedulingGroup,
			newPod:  podWithoutSchedulingGroup,
			wantPod: podWithoutSchedulingGroup,
		},
		{
			name:    "old without scheduling group / new without scheduling group / enabled",
			enabled: true,
			oldPod:  podWithoutSchedulingGroup,
			newPod:  podWithoutSchedulingGroup,
			wantPod: podWithoutSchedulingGroup,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.GenericWorkload, tc.enabled)

			oldPod := tc.oldPod.DeepCopy()
			newPod := tc.newPod.DeepCopy()
			wantPod := tc.wantPod
			DropDisabledPodFields(newPod, oldPod)

			// Old pod should be never changed
			if diff := cmp.Diff(oldPod, tc.oldPod); diff != "" {
				t.Errorf("Old pod changed (-want,+got): %s", diff)
			}

			if diff := cmp.Diff(wantPod, newPod); diff != "" {
				t.Errorf("New pod changed (-want,+got): %s", diff)
			}
		})
	}
}

func TestDropDisabledPodStatusFields_InPlacePodLevelResourcesVerticalScaling(t *testing.T) {
	testCases := []struct {
		description                                string
		hasInPlacePodLevelResourcesVerticalScaling bool
		pod                                        func() *api.Pod
	}{
		{
			description: "without pod-level status resources",
			hasInPlacePodLevelResourcesVerticalScaling: false,
			pod: func() *api.Pod {
				return &api.Pod{
					Spec: api.PodSpec{
						Containers: []api.Container{
							{
								Name:  "c1",
								Image: "image",
								Resources: api.ResourceRequirements{
									Requests: api.ResourceList{api.ResourceCPU: resource.MustParse("100m")},
									Limits:   api.ResourceList{api.ResourceCPU: resource.MustParse("200m")},
								},
								ResizePolicy: []api.ContainerResizePolicy{
									{ResourceName: api.ResourceCPU, RestartPolicy: api.NotRequired},
									{ResourceName: api.ResourceMemory, RestartPolicy: api.RestartContainer},
								},
							},
						},
					},
					Status: api.PodStatus{
						Resize: api.PodResizeStatusInProgress,
						ContainerStatuses: []api.ContainerStatus{
							{
								Name:               "c1",
								Image:              "image",
								AllocatedResources: api.ResourceList{api.ResourceCPU: resource.MustParse("100m")},
								Resources: &api.ResourceRequirements{
									Requests: api.ResourceList{api.ResourceCPU: resource.MustParse("200m")},
									Limits:   api.ResourceList{api.ResourceCPU: resource.MustParse("300m")},
								},
							},
						},
					},
				}
			},
		},
		{
			description: "with pod-level status resources",
			hasInPlacePodLevelResourcesVerticalScaling: true,
			pod: func() *api.Pod {
				return &api.Pod{
					Spec: api.PodSpec{
						Containers: []api.Container{
							{
								Name:  "c1",
								Image: "image",
								Resources: api.ResourceRequirements{
									Requests: api.ResourceList{api.ResourceCPU: resource.MustParse("100m")},
									Limits:   api.ResourceList{api.ResourceCPU: resource.MustParse("200m")},
								},
								ResizePolicy: []api.ContainerResizePolicy{
									{ResourceName: api.ResourceCPU, RestartPolicy: api.NotRequired},
									{ResourceName: api.ResourceMemory, RestartPolicy: api.RestartContainer},
								},
							},
						},
					},
					Status: api.PodStatus{
						Resources: &api.ResourceRequirements{
							Requests: api.ResourceList{api.ResourceCPU: resource.MustParse("200m")},
							Limits:   api.ResourceList{api.ResourceCPU: resource.MustParse("300m")},
						},
						AllocatedResources: api.ResourceList{api.ResourceCPU: resource.MustParse("100m")},
						Resize:             api.PodResizeStatusInProgress,
						ContainerStatuses: []api.ContainerStatus{
							{
								Name:               "c1",
								Image:              "image",
								AllocatedResources: api.ResourceList{api.ResourceCPU: resource.MustParse("100m")},
								Resources: &api.ResourceRequirements{
									Requests: api.ResourceList{api.ResourceCPU: resource.MustParse("200m")},
									Limits:   api.ResourceList{api.ResourceCPU: resource.MustParse("300m")},
								},
							},
						},
					},
				}
			},
		},
		{
			description: "is nil",
			hasInPlacePodLevelResourcesVerticalScaling: false,
			pod: func() *api.Pod { return nil },
		},
	}
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.NodeDeclaredFeatures, true)
	for _, ippvsEnabled := range []bool{true, false} {
		t.Run(fmt.Sprintf("InPlacePodLevelResourcesVerticalScaling=%t", ippvsEnabled), func(t *testing.T) {
			if !ippvsEnabled {
				featuregatetesting.SetFeatureGateEmulationVersionDuringTest(t, utilfeature.DefaultFeatureGate, version.MustParse("1.37"))
			}
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.InPlacePodLevelResourcesVerticalScaling, ippvsEnabled)
			for _, oldPodInfo := range testCases {
				for _, newPodInfo := range testCases {
					oldPodHasInPlacePodLevelResourcesVerticalScaling, oldPod := oldPodInfo.hasInPlacePodLevelResourcesVerticalScaling, oldPodInfo.pod()
					newPodHasInPlacePodLevelResourcesVerticalScaling, newPod := newPodInfo.hasInPlacePodLevelResourcesVerticalScaling, newPodInfo.pod()
					if newPod == nil {
						continue
					}
					t.Run(fmt.Sprintf("old pod %v, new pod %v", oldPodInfo.description, newPodInfo.description), func(t *testing.T) {
						var oldPodSpec *api.PodSpec
						var oldPodStatus *api.PodStatus
						if oldPod != nil {
							oldPodSpec = &oldPod.Spec
							oldPodStatus = &oldPod.Status
						}
						dropDisabledPodStatusFields(&newPod.Status, oldPodStatus, &newPod.Spec, oldPodSpec)

						// old pod should never be changed
						if !reflect.DeepEqual(oldPod, oldPodInfo.pod()) {
							t.Errorf("old pod changed: %v", cmp.Diff(oldPod, oldPodInfo.pod()))
						}

						switch {
						case ippvsEnabled || oldPodHasInPlacePodLevelResourcesVerticalScaling:
							// new pod shouldn't change if feature enabled
							expected := newPodInfo.pod()
							if !reflect.DeepEqual(newPod, expected) {
								t.Errorf("new pod changed: %v %t", cmp.Diff(newPod, expected), ippvsEnabled)
							}
						case newPodHasInPlacePodLevelResourcesVerticalScaling:
							// new pod should be changed
							if reflect.DeepEqual(newPod, newPodInfo.pod()) {
								t.Errorf("new pod was not changed")
							}
						default:
							// new pod should not need to be changed
							if !reflect.DeepEqual(newPod, newPodInfo.pod()) {
								t.Errorf("new pod changed: %v %t", cmp.Diff(newPod, newPodInfo.pod()), newPodHasInPlacePodLevelResourcesVerticalScaling)
							}
						}
					})
				}
			}
		})
	}
}

func TestResourceHealthStatusInUse(t *testing.T) {
	testCases := []struct {
		name      string
		podStatus *api.PodStatus
		expected  bool
	}{
		{
			name:      "nil pod status",
			podStatus: nil,
			expected:  false,
		},
		{
			name: "empty pod status",
			podStatus: &api.PodStatus{
				ContainerStatuses: []api.ContainerStatus{},
			},
			expected: false,
		},
		{
			name: "pod status with AllocatedResourcesStatus in container",
			podStatus: &api.PodStatus{
				ContainerStatuses: []api.ContainerStatus{
					{
						Name: "test-container",
						AllocatedResourcesStatus: []api.ResourceStatus{
							{
								Name: "example.com/device",
								Resources: []api.ResourceHealth{
									{
										ResourceID: "device-1",
										Health:     api.ResourceHealthStatusHealthy,
									},
								},
							},
						},
					},
				},
			},
			expected: true,
		},
		{
			name: "pod status with AllocatedResourcesStatus in init container",
			podStatus: &api.PodStatus{
				InitContainerStatuses: []api.ContainerStatus{
					{
						Name: "init-container",
						AllocatedResourcesStatus: []api.ResourceStatus{
							{
								Name: "example.com/device",
								Resources: []api.ResourceHealth{
									{
										ResourceID: "device-1",
										Health:     api.ResourceHealthStatusHealthy,
									},
								},
							},
						},
					},
				},
			},
			expected: true,
		},
		{
			name: "pod status with AllocatedResourcesStatus in ephemeral container",
			podStatus: &api.PodStatus{
				EphemeralContainerStatuses: []api.ContainerStatus{
					{
						Name: "ephemeral-container",
						AllocatedResourcesStatus: []api.ResourceStatus{
							{
								Name: "example.com/device",
								Resources: []api.ResourceHealth{
									{
										ResourceID: "device-1",
										Health:     api.ResourceHealthStatusHealthy,
									},
								},
							},
						},
					},
				},
			},
			expected: true,
		},
		{
			name: "pod status without AllocatedResourcesStatus",
			podStatus: &api.PodStatus{
				ContainerStatuses: []api.ContainerStatus{
					{
						Name: "test-container",
					},
				},
				InitContainerStatuses: []api.ContainerStatus{
					{
						Name: "init-container",
					},
				},
				EphemeralContainerStatuses: []api.ContainerStatus{
					{
						Name: "ephemeral-container",
					},
				},
			},
			expected: false,
		},
		{
			name: "pod status with empty AllocatedResourcesStatus array",
			podStatus: &api.PodStatus{
				ContainerStatuses: []api.ContainerStatus{
					{
						Name:                     "test-container",
						AllocatedResourcesStatus: []api.ResourceStatus{},
					},
				},
			},
			expected: false,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			result := resourceHealthStatusInUse(tc.podStatus)
			if result != tc.expected {
				t.Errorf("resourceHealthStatusInUse() = %v, want %v", result, tc.expected)
			}
		})
	}
}

func TestDropDisabledPodStatusFields_ResourceHealthStatus(t *testing.T) {
	podStatusWithResourceHealth := func() *api.PodStatus {
		return &api.PodStatus{
			ContainerStatuses: []api.ContainerStatus{
				{
					Name: "container1",
					AllocatedResourcesStatus: []api.ResourceStatus{
						{
							Name: "example.com/device",
							Resources: []api.ResourceHealth{
								{
									ResourceID: "device-1",
									Health:     api.ResourceHealthStatusHealthy,
								},
							},
						},
					},
				},
			},
			InitContainerStatuses: []api.ContainerStatus{
				{
					Name: "init-container",
					AllocatedResourcesStatus: []api.ResourceStatus{
						{
							Name: "example.com/gpu",
							Resources: []api.ResourceHealth{
								{
									ResourceID: "gpu-1",
									Health:     api.ResourceHealthStatusUnhealthy,
								},
							},
						},
					},
				},
			},
			EphemeralContainerStatuses: []api.ContainerStatus{
				{
					Name: "ephemeral-container",
					AllocatedResourcesStatus: []api.ResourceStatus{
						{
							Name: "example.com/nic",
							Resources: []api.ResourceHealth{
								{
									ResourceID: "nic-1",
									Health:     api.ResourceHealthStatusHealthy,
								},
							},
						},
					},
				},
			},
		}
	}

	podStatusWithoutResourceHealth := func() *api.PodStatus {
		return &api.PodStatus{
			ContainerStatuses: []api.ContainerStatus{
				{
					Name: "container1",
				},
			},
			InitContainerStatuses: []api.ContainerStatus{
				{
					Name: "init-container",
				},
			},
			EphemeralContainerStatuses: []api.ContainerStatus{
				{
					Name: "ephemeral-container",
				},
			},
		}
	}

	podStatusNilResourceHealth := func() *api.PodStatus {
		return &api.PodStatus{
			ContainerStatuses: []api.ContainerStatus{
				{
					Name:                     "container1",
					AllocatedResourcesStatus: nil,
				},
			},
			InitContainerStatuses: []api.ContainerStatus{
				{
					Name:                     "init-container",
					AllocatedResourcesStatus: nil,
				},
			},
			EphemeralContainerStatuses: []api.ContainerStatus{
				{
					Name:                     "ephemeral-container",
					AllocatedResourcesStatus: nil,
				},
			},
		}
	}

	tests := []struct {
		name          string
		enabled       bool
		podStatus     *api.PodStatus
		oldPodStatus  *api.PodStatus
		wantPodStatus *api.PodStatus
	}{
		{
			name:          "feature enabled, old=without, new=without",
			enabled:       true,
			oldPodStatus:  podStatusWithoutResourceHealth(),
			podStatus:     podStatusWithoutResourceHealth(),
			wantPodStatus: podStatusWithoutResourceHealth(),
		},
		{
			name:          "feature enabled, old=with, new=with",
			enabled:       true,
			oldPodStatus:  podStatusWithResourceHealth(),
			podStatus:     podStatusWithResourceHealth(),
			wantPodStatus: podStatusWithResourceHealth(),
		},
		{
			name:          "feature enabled, old=without, new=with",
			enabled:       true,
			oldPodStatus:  podStatusWithoutResourceHealth(),
			podStatus:     podStatusWithResourceHealth(),
			wantPodStatus: podStatusWithResourceHealth(),
		},
		{
			name:          "feature disabled, old=without, new=without",
			enabled:       false,
			oldPodStatus:  podStatusWithoutResourceHealth(),
			podStatus:     podStatusWithoutResourceHealth(),
			wantPodStatus: podStatusNilResourceHealth(),
		},
		{
			name:          "feature disabled, old=without, new=with (should drop)",
			enabled:       false,
			oldPodStatus:  podStatusWithoutResourceHealth(),
			podStatus:     podStatusWithResourceHealth(),
			wantPodStatus: podStatusNilResourceHealth(),
		},
		{
			name:          "feature disabled, old=with, new=with (should preserve - bug fix)",
			enabled:       false,
			oldPodStatus:  podStatusWithResourceHealth(),
			podStatus:     podStatusWithResourceHealth(),
			wantPodStatus: podStatusWithResourceHealth(),
		},
		{
			name:          "feature disabled, old=with, new=without (should preserve nil)",
			enabled:       false,
			oldPodStatus:  podStatusWithResourceHealth(),
			podStatus:     podStatusWithoutResourceHealth(),
			wantPodStatus: podStatusWithoutResourceHealth(),
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ResourceHealthStatus, tt.enabled)
			dropDisabledPodStatusFields(tt.podStatus, tt.oldPodStatus, &api.PodSpec{}, &api.PodSpec{})
			if !reflect.DeepEqual(tt.podStatus, tt.wantPodStatus) {
				t.Errorf("dropDisabledPodStatusFields() = %v, want %v\ndiff: %v",
					tt.podStatus, tt.wantPodStatus, cmp.Diff(tt.wantPodStatus, tt.podStatus))
			}
		})
	}
}

func TestResourceHealthStatusMessageInUse(t *testing.T) {
	message := "test message"
	testCases := []struct {
		name      string
		podStatus *api.PodStatus
		expected  bool
	}{
		{
			name:      "nil pod status",
			podStatus: nil,
			expected:  false,
		},
		{
			name: "empty pod status",
			podStatus: &api.PodStatus{
				ContainerStatuses: []api.ContainerStatus{},
			},
			expected: false,
		},
		{
			name: "pod status with message in container",
			podStatus: &api.PodStatus{
				ContainerStatuses: []api.ContainerStatus{
					{
						Name: "test-container",
						AllocatedResourcesStatus: []api.ResourceStatus{
							{
								Name: "example.com/device",
								Resources: []api.ResourceHealth{
									{
										ResourceID: "device-1",
										Health:     api.ResourceHealthStatusHealthy,
										Message:    &message,
									},
								},
							},
						},
					},
				},
			},
			expected: true,
		},
		{
			name: "pod status with message in init container",
			podStatus: &api.PodStatus{
				InitContainerStatuses: []api.ContainerStatus{
					{
						Name: "init-container",
						AllocatedResourcesStatus: []api.ResourceStatus{
							{
								Name: "example.com/device",
								Resources: []api.ResourceHealth{
									{
										ResourceID: "device-1",
										Health:     api.ResourceHealthStatusHealthy,
										Message:    &message,
									},
								},
							},
						},
					},
				},
			},
			expected: true,
		},
		{
			name: "pod status with message in ephemeral container",
			podStatus: &api.PodStatus{
				EphemeralContainerStatuses: []api.ContainerStatus{
					{
						Name: "ephemeral-container",
						AllocatedResourcesStatus: []api.ResourceStatus{
							{
								Name: "example.com/device",
								Resources: []api.ResourceHealth{
									{
										ResourceID: "device-1",
										Health:     api.ResourceHealthStatusHealthy,
										Message:    &message,
									},
								},
							},
						},
					},
				},
			},
			expected: true,
		},
		{
			name: "pod status without message (nil pointer)",
			podStatus: &api.PodStatus{
				ContainerStatuses: []api.ContainerStatus{
					{
						Name: "test-container",
						AllocatedResourcesStatus: []api.ResourceStatus{
							{
								Name: "example.com/device",
								Resources: []api.ResourceHealth{
									{
										ResourceID: "device-1",
										Health:     api.ResourceHealthStatusHealthy,
										Message:    nil,
									},
								},
							},
						},
					},
				},
			},
			expected: false,
		},
		{
			name: "pod status with AllocatedResourcesStatus but no message",
			podStatus: &api.PodStatus{
				ContainerStatuses: []api.ContainerStatus{
					{
						Name: "test-container",
						AllocatedResourcesStatus: []api.ResourceStatus{
							{
								Name: "example.com/device",
								Resources: []api.ResourceHealth{
									{
										ResourceID: "device-1",
										Health:     api.ResourceHealthStatusHealthy,
									},
								},
							},
						},
					},
				},
			},
			expected: false,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			result := resourceHealthStatusMessageInUse(tc.podStatus)
			if result != tc.expected {
				t.Errorf("resourceHealthStatusMessageInUse() = %v, want %v", result, tc.expected)
			}
		})
	}
}

func TestDropDisabledPodStatusFields_ResourceHealthStatusMessage(t *testing.T) {
	message1 := "ECC error detected"
	message2 := "GPU temperature high"
	message3 := "NIC link down"

	podStatusWithMessage := func() *api.PodStatus {
		return &api.PodStatus{
			ContainerStatuses: []api.ContainerStatus{
				{
					Name: "container1",
					AllocatedResourcesStatus: []api.ResourceStatus{
						{
							Name: "example.com/device",
							Resources: []api.ResourceHealth{
								{
									ResourceID: "device-1",
									Health:     api.ResourceHealthStatusHealthy,
									Message:    &message1,
								},
							},
						},
					},
				},
			},
			InitContainerStatuses: []api.ContainerStatus{
				{
					Name: "init-container",
					AllocatedResourcesStatus: []api.ResourceStatus{
						{
							Name: "example.com/gpu",
							Resources: []api.ResourceHealth{
								{
									ResourceID: "gpu-1",
									Health:     api.ResourceHealthStatusUnhealthy,
									Message:    &message2,
								},
							},
						},
					},
				},
			},
			EphemeralContainerStatuses: []api.ContainerStatus{
				{
					Name: "ephemeral-container",
					AllocatedResourcesStatus: []api.ResourceStatus{
						{
							Name: "example.com/nic",
							Resources: []api.ResourceHealth{
								{
									ResourceID: "nic-1",
									Health:     api.ResourceHealthStatusHealthy,
									Message:    &message3,
								},
							},
						},
					},
				},
			},
		}
	}

	podStatusWithoutMessage := func() *api.PodStatus {
		return &api.PodStatus{
			ContainerStatuses: []api.ContainerStatus{
				{
					Name: "container1",
					AllocatedResourcesStatus: []api.ResourceStatus{
						{
							Name: "example.com/device",
							Resources: []api.ResourceHealth{
								{
									ResourceID: "device-1",
									Health:     api.ResourceHealthStatusHealthy,
									Message:    nil,
								},
							},
						},
					},
				},
			},
			InitContainerStatuses: []api.ContainerStatus{
				{
					Name: "init-container",
					AllocatedResourcesStatus: []api.ResourceStatus{
						{
							Name: "example.com/gpu",
							Resources: []api.ResourceHealth{
								{
									ResourceID: "gpu-1",
									Health:     api.ResourceHealthStatusUnhealthy,
									Message:    nil,
								},
							},
						},
					},
				},
			},
			EphemeralContainerStatuses: []api.ContainerStatus{
				{
					Name: "ephemeral-container",
					AllocatedResourcesStatus: []api.ResourceStatus{
						{
							Name: "example.com/nic",
							Resources: []api.ResourceHealth{
								{
									ResourceID: "nic-1",
									Health:     api.ResourceHealthStatusHealthy,
									Message:    nil,
								},
							},
						},
					},
				},
			},
		}
	}

	tests := []struct {
		name          string
		enabled       bool
		podStatus     *api.PodStatus
		oldPodStatus  *api.PodStatus
		wantPodStatus *api.PodStatus
	}{
		{
			name:          "feature enabled, old=without, new=without",
			enabled:       true,
			oldPodStatus:  podStatusWithoutMessage(),
			podStatus:     podStatusWithoutMessage(),
			wantPodStatus: podStatusWithoutMessage(),
		},
		{
			name:          "feature enabled, old=with, new=with",
			enabled:       true,
			oldPodStatus:  podStatusWithMessage(),
			podStatus:     podStatusWithMessage(),
			wantPodStatus: podStatusWithMessage(),
		},
		{
			name:          "feature enabled, old=without, new=with",
			enabled:       true,
			oldPodStatus:  podStatusWithoutMessage(),
			podStatus:     podStatusWithMessage(),
			wantPodStatus: podStatusWithMessage(),
		},
		{
			name:          "feature disabled, old=without, new=without",
			enabled:       false,
			oldPodStatus:  podStatusWithoutMessage(),
			podStatus:     podStatusWithoutMessage(),
			wantPodStatus: podStatusWithoutMessage(),
		},
		{
			name:          "feature disabled, old=without, new=with (should drop)",
			enabled:       false,
			oldPodStatus:  podStatusWithoutMessage(),
			podStatus:     podStatusWithMessage(),
			wantPodStatus: podStatusWithoutMessage(),
		},
		{
			name:          "feature disabled, old=with, new=with (should preserve - bug fix)",
			enabled:       false,
			oldPodStatus:  podStatusWithMessage(),
			podStatus:     podStatusWithMessage(),
			wantPodStatus: podStatusWithMessage(),
		},
		{
			name:          "feature disabled, old=with, new=without (should preserve nil)",
			enabled:       false,
			oldPodStatus:  podStatusWithMessage(),
			podStatus:     podStatusWithoutMessage(),
			wantPodStatus: podStatusWithoutMessage(),
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// Enable ResourceHealthStatus as well since ResourceHealthStatusMessage depends on it
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ResourceHealthStatus, true)
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.ResourceHealthStatusMessage, tt.enabled)
			dropDisabledPodStatusFields(tt.podStatus, tt.oldPodStatus, &api.PodSpec{}, &api.PodSpec{})
			if !reflect.DeepEqual(tt.podStatus, tt.wantPodStatus) {
				t.Errorf("dropDisabledPodStatusFields() = %v, want %v\ndiff: %v",
					tt.podStatus, tt.wantPodStatus, cmp.Diff(tt.wantPodStatus, tt.podStatus))
			}
		})
	}
}

func TestDropDisabledPodStatusFields_VolumeHealth(t *testing.T) {
	podStatusWithVolumeHealth := func() *api.PodStatus {
		return &api.PodStatus{
			VolumeStatuses: []api.PodVolumeStatus{
				{
					Name: "vol1",
					HealthStatus: &api.VolumeHealthStatus{HealthConditions: []api.VolumeHealthCondition{
						{
							Status: api.VolumeHealthDegraded,
							Reason: "DiskSlow",
						},
					}},
				},
			},
		}
	}
	podStatusWithoutVolumeHealth := func() *api.PodStatus {
		return &api.PodStatus{}
	}

	tests := []struct {
		name          string
		featureGate   bool
		podStatus     *api.PodStatus
		oldPodStatus  *api.PodStatus
		wantPodStatus *api.PodStatus
	}{
		{
			name:          "gate=off, old=nil, new=with; should drop",
			featureGate:   false,
			podStatus:     podStatusWithVolumeHealth(),
			oldPodStatus:  nil,
			wantPodStatus: podStatusWithoutVolumeHealth(),
		},
		{
			name:          "gate=off, old=without, new=with; should drop",
			featureGate:   false,
			podStatus:     podStatusWithVolumeHealth(),
			oldPodStatus:  podStatusWithoutVolumeHealth(),
			wantPodStatus: podStatusWithoutVolumeHealth(),
		},
		{
			name:          "gate=off, old=volume without health, new=with; should drop",
			featureGate:   false,
			podStatus:     podStatusWithVolumeHealth(),
			oldPodStatus:  &api.PodStatus{VolumeStatuses: []api.PodVolumeStatus{{Name: "vol1"}}},
			wantPodStatus: podStatusWithoutVolumeHealth(),
		},
		{
			name:          "gate=off, old=nil, new=volume without health; should drop",
			featureGate:   false,
			podStatus:     &api.PodStatus{VolumeStatuses: []api.PodVolumeStatus{{Name: "vol1"}}},
			oldPodStatus:  nil,
			wantPodStatus: podStatusWithoutVolumeHealth(),
		},
		{
			name:          "gate=off, old=with, new=with; should keep (backward compat)",
			featureGate:   false,
			podStatus:     podStatusWithVolumeHealth(),
			oldPodStatus:  podStatusWithVolumeHealth(),
			wantPodStatus: podStatusWithVolumeHealth(),
		},
		{
			name:          "gate=on, old=nil, new=with; should keep",
			featureGate:   true,
			podStatus:     podStatusWithVolumeHealth(),
			oldPodStatus:  nil,
			wantPodStatus: podStatusWithVolumeHealth(),
		},
		{
			name:          "gate=on, old=without, new=with; should keep",
			featureGate:   true,
			podStatus:     podStatusWithVolumeHealth(),
			oldPodStatus:  podStatusWithoutVolumeHealth(),
			wantPodStatus: podStatusWithVolumeHealth(),
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
				features.CSIVolumeHealth: tt.featureGate,
			})
			dropDisabledPodStatusFields(tt.podStatus, tt.oldPodStatus, &api.PodSpec{}, &api.PodSpec{})
			if !reflect.DeepEqual(tt.podStatus, tt.wantPodStatus) {
				t.Errorf("dropDisabledPodStatusFields() = %v, want %v", tt.podStatus, tt.wantPodStatus)
			}
		})
	}
}

func TestDisableEvictionResponders(t *testing.T) {
	podWithResponders := &api.Pod{
		Spec: api.PodSpec{
			EvictionResponders: []api.EvictionResponder{
				{Name: "graceful-eviction.raspberry.io"},
			},
		},
	}
	podWithoutResponders := &api.Pod{
		Spec: api.PodSpec{},
	}

	tests := []struct {
		name    string
		enabled bool
		oldPod  *api.Pod
		newPod  *api.Pod
		wantPod *api.Pod
	}{
		{
			name:    "old with responders / new with responders / disabled",
			oldPod:  podWithResponders,
			newPod:  podWithResponders,
			wantPod: podWithResponders,
		},
		{
			name:    "old without responders / new with responders / disabled",
			oldPod:  podWithoutResponders,
			newPod:  podWithResponders,
			wantPod: podWithoutResponders,
		},
		{
			name:    "old with responders / new without responders / disabled",
			oldPod:  podWithResponders,
			newPod:  podWithoutResponders,
			wantPod: podWithoutResponders,
		},
		{
			name:    "old without responders / new without responders / disabled",
			oldPod:  podWithoutResponders,
			newPod:  podWithoutResponders,
			wantPod: podWithoutResponders,
		},
		{
			name:    "old with responders / new with responders / enabled",
			enabled: true,
			oldPod:  podWithResponders,
			newPod:  podWithResponders,
			wantPod: podWithResponders,
		},
		{
			name:    "old without responders / new with responders / enabled",
			enabled: true,
			oldPod:  podWithoutResponders,
			newPod:  podWithResponders,
			wantPod: podWithResponders,
		},
		{
			name:    "old with responders / new without responders / enabled",
			enabled: true,
			oldPod:  podWithResponders,
			newPod:  podWithoutResponders,
			wantPod: podWithoutResponders,
		},
		{
			name:    "old without responders / new without responders / enabled",
			enabled: true,
			oldPod:  podWithoutResponders,
			newPod:  podWithoutResponders,
			wantPod: podWithoutResponders,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.EvictionRequestAPI, tc.enabled)

			oldPod := tc.oldPod.DeepCopy()
			newPod := tc.newPod.DeepCopy()
			wantPod := tc.wantPod
			DropDisabledPodFields(newPod, oldPod)

			// Old pod should be never changed
			if diff := cmp.Diff(oldPod, tc.oldPod); diff != "" {
				t.Errorf("Old pod changed (-want,+got): %s", diff)
			}

			if diff := cmp.Diff(wantPod, newPod); diff != "" {
				t.Errorf("New pod changed (-want,+got): %s", diff)
			}
		})
	}
}

func TestContainerPairs(t *testing.T) {
	containers := func(names ...string) []api.Container {
		var containers []api.Container
		for _, name := range names {
			containers = append(containers, api.Container{Name: name})
		}
		return containers
	}
	ephemeralContainers := func(names ...string) []api.EphemeralContainer {
		var containers []api.EphemeralContainer
		for _, name := range names {
			containers = append(containers, api.EphemeralContainer{EphemeralContainerCommon: api.EphemeralContainerCommon{Name: name}})
		}
		return containers
	}
	// pairs returns each pair as "type:new/old", with "-" for a missing container.
	pairs := func(spec, oldSpec *api.PodSpec, mask ContainerType) []string {
		name := func(c *api.Container) string {
			if c == nil {
				return "-"
			}
			return c.Name
		}
		typeNames := map[ContainerType]string{InitContainers: "init", Containers: "main", EphemeralContainers: "ephemeral"}
		var pairs []string
		for pair, containerType := range ContainerPairs(&api.Pod{Spec: *spec}, &api.Pod{Spec: *oldSpec}, mask) {
			pairs = append(pairs, typeNames[containerType]+":"+name(pair.New)+"/"+name(pair.Old))
		}
		return pairs
	}

	t.Run("main containers", func(t *testing.T) {
		tests := []struct {
			name          string
			names, old    []string
			expectedPairs []string
		}{
			{name: "no containers"},
			{name: "unchanged", names: []string{"a", "b"}, old: []string{"a", "b"}, expectedPairs: []string{"a/a", "b/b"}},
			{name: "added to an empty list", names: []string{"a"}, expectedPairs: []string{"a/-"}},
			{name: "all removed", old: []string{"a", "b"}, expectedPairs: []string{"-/a", "-/b"}},
			{name: "added first", names: []string{"x", "a", "b"}, old: []string{"a", "b"}, expectedPairs: []string{"x/-", "a/a", "b/b"}},
			{name: "added in the middle", names: []string{"a", "x", "b"}, old: []string{"a", "b"}, expectedPairs: []string{"a/a", "x/-", "b/b"}},
			{name: "added last", names: []string{"a", "b", "x"}, old: []string{"a", "b"}, expectedPairs: []string{"a/a", "b/b", "x/-"}},
			{name: "removed first", names: []string{"b", "c"}, old: []string{"a", "b", "c"}, expectedPairs: []string{"b/b", "c/c", "-/a"}},
			{name: "removed in the middle", names: []string{"a", "c"}, old: []string{"a", "b", "c"}, expectedPairs: []string{"a/a", "c/c", "-/b"}},
			{name: "removed last", names: []string{"a", "b"}, old: []string{"a", "b", "c"}, expectedPairs: []string{"a/a", "b/b", "-/c"}},
			{name: "replaced", names: []string{"a", "x", "c"}, old: []string{"a", "b", "c"}, expectedPairs: []string{"a/a", "x/-", "c/c", "-/b"}},
			{
				name:          "added and removed in several places",
				names:         []string{"x", "b", "y", "d", "z"},
				old:           []string{"a", "b", "c", "d", "e"},
				expectedPairs: []string{"x/-", "b/b", "y/-", "d/d", "z/-", "-/a", "-/c", "-/e"},
			},
			{name: "reordered", names: []string{"c", "a", "b"}, old: []string{"a", "b", "c"}, expectedPairs: []string{"c/c", "a/a", "b/b"}},
			{name: "reordered with added", names: []string{"b", "x", "a"}, old: []string{"a", "b"}, expectedPairs: []string{"b/b", "x/-", "a/a"}},
			{name: "reordered with removed", names: []string{"c", "a"}, old: []string{"a", "b", "c"}, expectedPairs: []string{"c/c", "a/a", "-/b"}},
		}
		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				var expected []string
				for _, pair := range tc.expectedPairs {
					expected = append(expected, "main:"+pair)
				}
				assert.Equal(t, expected, pairs(&api.PodSpec{Containers: containers(tc.names...)}, &api.PodSpec{Containers: containers(tc.old...)}, Containers))
			})
		}
	})

	t.Run("mask", func(t *testing.T) {
		spec := &api.PodSpec{
			InitContainers:      containers("init"),
			Containers:          containers("a", "x"),
			EphemeralContainers: ephemeralContainers("debug", "debug2"),
		}
		oldSpec := &api.PodSpec{
			InitContainers:      containers("init"),
			Containers:          containers("a", "b"),
			EphemeralContainers: ephemeralContainers("debug"),
		}
		initPairs := []string{"init:init/init"}
		mainPairs := []string{"main:a/a", "main:x/-", "main:-/b"}
		ephemeralPairs := []string{"ephemeral:debug/debug", "ephemeral:debug2/-"}
		assert.Equal(t, initPairs, pairs(spec, oldSpec, InitContainers))
		assert.Equal(t, ephemeralPairs, pairs(spec, oldSpec, EphemeralContainers))
		assert.Equal(t, slices.Concat(initPairs, mainPairs, ephemeralPairs), pairs(spec, oldSpec, AllContainers))
	})

	t.Run("pairs point into the specs", func(t *testing.T) {
		pod := &api.Pod{Spec: api.PodSpec{
			InitContainers:      containers("init"),
			Containers:          containers("a"),
			EphemeralContainers: ephemeralContainers("debug"),
		}}
		oldPod := pod.DeepCopy()
		for pair, containerType := range ContainerPairs(pod, oldPod, AllContainers) {
			if containerType == Containers {
				assert.Same(t, &pod.Spec.Containers[0], pair.New)
				assert.Same(t, &oldPod.Spec.Containers[0], pair.Old)
			}
		}
		allocs := testing.AllocsPerRun(100, func() {
			for range ContainerPairs(pod, oldPod, AllContainers) {
			}
		})
		assert.Zero(t, allocs)
	})
}

func TestVolumePairs(t *testing.T) {
	volumes := func(names ...string) []api.Volume {
		var vols []api.Volume
		for _, name := range names {
			vols = append(vols, api.Volume{Name: name})
		}
		return vols
	}
	// pairs returns each pair as "new/old", with "-" for a missing volume.
	pairs := func(pod, oldPod *api.Pod) []string {
		name := func(v *api.Volume) string {
			if v == nil {
				return "-"
			}
			return v.Name
		}
		var out []string
		for pair := range VolumePairs(pod, oldPod) {
			out = append(out, name(pair.New)+"/"+name(pair.Old))
		}
		return out
	}

	tests := []struct {
		name          string
		names, old    []string
		expectedPairs []string
	}{
		{name: "no volumes"},
		{name: "unchanged", names: []string{"a", "b"}, old: []string{"a", "b"}, expectedPairs: []string{"a/a", "b/b"}},
		{name: "added to an empty list", names: []string{"a"}, expectedPairs: []string{"a/-"}},
		{name: "all removed", old: []string{"a", "b"}, expectedPairs: []string{"-/a", "-/b"}},
		{name: "added first", names: []string{"x", "a", "b"}, old: []string{"a", "b"}, expectedPairs: []string{"x/-", "a/a", "b/b"}},
		{name: "added in the middle", names: []string{"a", "x", "b"}, old: []string{"a", "b"}, expectedPairs: []string{"a/a", "x/-", "b/b"}},
		{name: "added last", names: []string{"a", "b", "x"}, old: []string{"a", "b"}, expectedPairs: []string{"a/a", "b/b", "x/-"}},
		{name: "removed first", names: []string{"b", "c"}, old: []string{"a", "b", "c"}, expectedPairs: []string{"b/b", "c/c", "-/a"}},
		{name: "removed in the middle", names: []string{"a", "c"}, old: []string{"a", "b", "c"}, expectedPairs: []string{"a/a", "c/c", "-/b"}},
		{name: "removed last", names: []string{"a", "b"}, old: []string{"a", "b", "c"}, expectedPairs: []string{"a/a", "b/b", "-/c"}},
		{name: "replaced", names: []string{"a", "x", "c"}, old: []string{"a", "b", "c"}, expectedPairs: []string{"a/a", "x/-", "c/c", "-/b"}},
		{
			name:          "added and removed in several places",
			names:         []string{"x", "b", "y", "d", "z"},
			old:           []string{"a", "b", "c", "d", "e"},
			expectedPairs: []string{"x/-", "b/b", "y/-", "d/d", "z/-", "-/a", "-/c", "-/e"},
		},
		{name: "reordered", names: []string{"c", "a", "b"}, old: []string{"a", "b", "c"}, expectedPairs: []string{"c/c", "a/a", "b/b"}},
		{name: "reordered with added", names: []string{"b", "x", "a"}, old: []string{"a", "b"}, expectedPairs: []string{"b/b", "x/-", "a/a"}},
		{name: "reordered with removed", names: []string{"c", "a"}, old: []string{"a", "b", "c"}, expectedPairs: []string{"c/c", "a/a", "-/b"}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			pod := &api.Pod{Spec: api.PodSpec{Volumes: volumes(tc.names...)}}
			oldPod := &api.Pod{Spec: api.PodSpec{Volumes: volumes(tc.old...)}}
			assert.Equal(t, tc.expectedPairs, pairs(pod, oldPod))
		})
	}

	t.Run("nil oldPod yields all volumes as added", func(t *testing.T) {
		pod := &api.Pod{Spec: api.PodSpec{Volumes: volumes("a", "b")}}
		assert.Equal(t, []string{"a/-", "b/-"}, pairs(pod, nil))
	})

	t.Run("pairs point into the specs and do not allocate", func(t *testing.T) {
		pod := &api.Pod{Spec: api.PodSpec{Volumes: volumes("a", "x", "c")}}
		oldPod := &api.Pod{Spec: api.PodSpec{Volumes: volumes("a", "b", "c")}}
		first := true
		for pair := range VolumePairs(pod, oldPod) {
			if first {
				assert.Same(t, &pod.Spec.Volumes[0], pair.New)
				assert.Same(t, &oldPod.Spec.Volumes[0], pair.Old)
				first = false
			}
		}
		allocs := testing.AllocsPerRun(100, func() {
			for range VolumePairs(pod, oldPod) {
			}
		})
		assert.Zero(t, allocs)
	})

	t.Run("early break", func(t *testing.T) {
		pod := &api.Pod{Spec: api.PodSpec{Volumes: volumes("x", "b", "z")}}
		oldPod := &api.Pod{Spec: api.PodSpec{Volumes: volumes("a", "b", "c")}}
		for stopAfter := 1; stopAfter <= 5; stopAfter++ {
			count := 0
			for range VolumePairs(pod, oldPod) {
				count++
				if count == stopAfter {
					break
				}
			}
			assert.Equal(t, stopAfter, count)
		}
	})
}

func TestGetContainerStatus(t *testing.T) {
	statuses := []api.ContainerStatus{{Name: "c1", Image: "image1"}, {Name: "c2", Image: "image2"}}
	status, ok := GetContainerStatus(statuses, "c2")
	assert.True(t, ok)
	assert.Equal(t, statuses[1], status)
	status, ok = GetContainerStatus(statuses, "c3")
	assert.False(t, ok)
	assert.Equal(t, api.ContainerStatus{}, status)
}

func TestDropDisabledDynamicNodeLocalEphemeralVolumesFields(t *testing.T) {
	volStatuses := []api.PodVolumeStatus{{Name: "v1", HostPhase: api.PodVolumeHostPending}}

	withStatusFields := func() *api.Pod {
		return &api.Pod{
			Spec: api.PodSpec{
				Containers: []api.Container{{Name: "c1"}},
			},
			Status: api.PodStatus{
				VolumeStatuses: []api.PodVolumeStatus{{Name: "v1", HostPhase: api.PodVolumeHostPending}},
			},
		}
	}
	withoutFields := func() *api.Pod {
		return &api.Pod{
			Spec: api.PodSpec{
				Containers: []api.Container{{Name: "c1"}},
			},
		}
	}

	t.Run("disabled and not in use drops HostPhase in status", func(t *testing.T) {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DynamicNodeLocalEphemeralVolumes, false)
		pod := withStatusFields()
		DropDisabledPodFields(pod, nil)
		if diff := cmp.Diff(withoutFields(), pod); diff != "" {
			t.Errorf("unexpected pod (-want, +got):\n%s", diff)
		}
	})

	t.Run("disabled but already in use in oldPod preserves fields", func(t *testing.T) {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DynamicNodeLocalEphemeralVolumes, false)
		oldPod := &api.Pod{
			Spec:   api.PodSpec{Containers: []api.Container{{Name: "c1"}}},
			Status: api.PodStatus{VolumeStatuses: volStatuses},
		}
		pod := withStatusFields()
		DropDisabledPodFields(pod, oldPod)
		if diff := cmp.Diff(withStatusFields(), pod); diff != "" {
			t.Errorf("unexpected pod (-want, +got):\n%s", diff)
		}
	})

	t.Run("enabled preserves fields", func(t *testing.T) {
		featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.DynamicNodeLocalEphemeralVolumes, true)
		pod := withStatusFields()
		DropDisabledPodFields(pod, nil)
		if diff := cmp.Diff(withStatusFields(), pod); diff != "" {
			t.Errorf("unexpected pod (-want, +got):\n%s", diff)
		}
	})

	t.Run("selective subfield dropping across CSIVolumeHealth and DynamicNodeLocalEphemeralVolumes", func(t *testing.T) {
		health := &api.VolumeHealthStatus{
			HealthConditions: []api.VolumeHealthCondition{{Status: api.VolumeHealthHealthy, Reason: "VolumeHealthy"}},
		}
		combined := func() *api.Pod {
			return &api.Pod{
				Spec: api.PodSpec{
					Containers: []api.Container{{Name: "c1"}},
				},
				Status: api.PodStatus{
					VolumeStatuses: []api.PodVolumeStatus{
						{Name: "csi-only", HealthStatus: health.DeepCopy()},
						{Name: "dyn-only", HostPhase: api.PodVolumeHostMounted},
						{Name: "both", HealthStatus: health.DeepCopy(), HostPhase: api.PodVolumeHostMounted},
						{Name: "empty-only"},
					},
				},
			}
		}

		cases := []struct {
			name        string
			csiGate     bool
			dynGate     bool
			oldStatus   *api.PodStatus
			wantEntries []api.PodVolumeStatus
		}{
			{
				name:        "both disabled and unused drops VolumeStatuses entirely",
				csiGate:     false,
				dynGate:     false,
				wantEntries: nil,
			},
			{
				name:    "CSIVolumeHealth=true, DynamicNodeLocalEphemeralVolumes=false keeps HealthStatus and name-only entries while pruning HostPhase-only",
				csiGate: true,
				dynGate: false,
				wantEntries: []api.PodVolumeStatus{
					{Name: "csi-only", HealthStatus: health.DeepCopy()},
					{Name: "both", HealthStatus: health.DeepCopy()},
					{Name: "empty-only"},
				},
			},
			{
				name:    "CSIVolumeHealth=false, DynamicNodeLocalEphemeralVolumes=true keeps HostPhase and name-only entries while pruning HealthStatus-only",
				csiGate: false,
				dynGate: true,
				wantEntries: []api.PodVolumeStatus{
					{Name: "dyn-only", HostPhase: api.PodVolumeHostMounted},
					{Name: "both", HostPhase: api.PodVolumeHostMounted},
					{Name: "empty-only"},
				},
			},
			{
				name:    "both enabled keeps all entries",
				csiGate: true,
				dynGate: true,
				wantEntries: []api.PodVolumeStatus{
					{Name: "csi-only", HealthStatus: health.DeepCopy()},
					{Name: "dyn-only", HostPhase: api.PodVolumeHostMounted},
					{Name: "both", HealthStatus: health.DeepCopy(), HostPhase: api.PodVolumeHostMounted},
					{Name: "empty-only"},
				},
			},
			{
				name:    "both disabled but oldStatus uses HostPhase preserves HostPhase and name-only entries",
				csiGate: false,
				dynGate: false,
				oldStatus: &api.PodStatus{
					VolumeStatuses: []api.PodVolumeStatus{{Name: "dyn-only", HostPhase: api.PodVolumeHostPending}},
				},
				wantEntries: []api.PodVolumeStatus{
					{Name: "dyn-only", HostPhase: api.PodVolumeHostMounted},
					{Name: "both", HostPhase: api.PodVolumeHostMounted},
					{Name: "empty-only"},
				},
			},
			{
				name:    "both disabled but oldStatus uses HealthStatus preserves HealthStatus and name-only entries",
				csiGate: false,
				dynGate: false,
				oldStatus: &api.PodStatus{
					VolumeStatuses: []api.PodVolumeStatus{{Name: "csi-only", HealthStatus: health.DeepCopy()}},
				},
				wantEntries: []api.PodVolumeStatus{
					{Name: "csi-only", HealthStatus: health.DeepCopy()},
					{Name: "both", HealthStatus: health.DeepCopy()},
					{Name: "empty-only"},
				},
			},
			{
				name:    "CSIVolumeHealth=true, DynamicNodeLocalEphemeralVolumes=false with oldStatus using HostPhase preserves both",
				csiGate: true,
				dynGate: false,
				oldStatus: &api.PodStatus{
					VolumeStatuses: []api.PodVolumeStatus{{Name: "dyn-only", HostPhase: api.PodVolumeHostPending}},
				},
				wantEntries: []api.PodVolumeStatus{
					{Name: "csi-only", HealthStatus: health.DeepCopy()},
					{Name: "dyn-only", HostPhase: api.PodVolumeHostMounted},
					{Name: "both", HealthStatus: health.DeepCopy(), HostPhase: api.PodVolumeHostMounted},
					{Name: "empty-only"},
				},
			},
			{
				name:    "CSIVolumeHealth=false, DynamicNodeLocalEphemeralVolumes=true with oldStatus using HealthStatus preserves both",
				csiGate: false,
				dynGate: true,
				oldStatus: &api.PodStatus{
					VolumeStatuses: []api.PodVolumeStatus{{Name: "csi-only", HealthStatus: health.DeepCopy()}},
				},
				wantEntries: []api.PodVolumeStatus{
					{Name: "csi-only", HealthStatus: health.DeepCopy()},
					{Name: "dyn-only", HostPhase: api.PodVolumeHostMounted},
					{Name: "both", HealthStatus: health.DeepCopy(), HostPhase: api.PodVolumeHostMounted},
					{Name: "empty-only"},
				},
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, featuregatetesting.FeatureOverrides{
					features.CSIVolumeHealth:                  tc.csiGate,
					features.DynamicNodeLocalEphemeralVolumes: tc.dynGate,
				})
				got := combined()
				var oldPod *api.Pod
				if tc.oldStatus != nil {
					oldPod = &api.Pod{
						Spec:   api.PodSpec{Containers: []api.Container{{Name: "c1"}}},
						Status: *tc.oldStatus,
					}
				}
				DropDisabledPodFields(got, oldPod)
				want := combined()
				want.Status.VolumeStatuses = tc.wantEntries
				if diff := cmp.Diff(want, got); diff != "" {
					t.Errorf("unexpected pod (-want, +got):\n%s", diff)
				}
			})
		}
	})
}

func TestIsSupportedDynamicVolumeSource(t *testing.T) {
	tests := []struct {
		name     string
		source   *api.VolumeSource
		expected bool
	}{
		{name: "nil", source: nil, expected: false},
		{name: "empty", source: &api.VolumeSource{}, expected: false},
		{name: "configMap", source: &api.VolumeSource{ConfigMap: &api.ConfigMapVolumeSource{}}, expected: true},
		{name: "secret", source: &api.VolumeSource{Secret: &api.SecretVolumeSource{}}, expected: true},
		{name: "projected", source: &api.VolumeSource{Projected: &api.ProjectedVolumeSource{}}, expected: true},
		{name: "emptyDir", source: &api.VolumeSource{EmptyDir: &api.EmptyDirVolumeSource{}}, expected: true},
		{name: "image", source: &api.VolumeSource{Image: &api.ImageVolumeSource{}}, expected: true},
		{name: "hostPath", source: &api.VolumeSource{HostPath: &api.HostPathVolumeSource{}}, expected: false},
		{name: "pvc", source: &api.VolumeSource{PersistentVolumeClaim: &api.PersistentVolumeClaimVolumeSource{}}, expected: false},
		{name: "downwardAPI", source: &api.VolumeSource{DownwardAPI: &api.DownwardAPIVolumeSource{}}, expected: false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := IsSupportedDynamicVolumeSource(tc.source); got != tc.expected {
				t.Errorf("IsSupportedDynamicVolumeSource() = %v, want %v", got, tc.expected)
			}
		})
	}
}

func TestDropDisabledCompositePodGroupUID(t *testing.T) {
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.CompositePodGroup, false)
	current := &api.PodStatus{ResourceClaimStatuses: []api.PodResourceClaimStatus{
		{Name: "existing", ResourceClaimName: ptr.To("fabric"), CompositePodGroupUID: ptr.To(types.UID("parent"))},
	}}
	update := current.DeepCopy()
	update.ResourceClaimStatuses = append(update.ResourceClaimStatuses, api.PodResourceClaimStatus{
		Name: "new", ResourceClaimName: ptr.To("other"), CompositePodGroupUID: ptr.To(types.UID("parent")),
	})
	dropDisabledPodStatusFields(update, current, &api.PodSpec{}, &api.PodSpec{})
	assert.Equal(t, current.ResourceClaimStatuses[0], update.ResourceClaimStatuses[0])
	assert.Nil(t, update.ResourceClaimStatuses[1].CompositePodGroupUID)
	assert.Equal(t, "other", *update.ResourceClaimStatuses[1].ResourceClaimName)
}
