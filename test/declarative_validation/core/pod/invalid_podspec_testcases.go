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

package pod

import (
	"k8s.io/apimachinery/pkg/util/validation/field"
	podtest "k8s.io/kubernetes/pkg/api/pod/testing"
	"k8s.io/kubernetes/pkg/apis/core"
)

// PodSpecTestcase holds a declarative validation testcase for podspec validation
type PodSpecTestcase struct {
	// ID of the testcase, so callers can filter or augment specific tests
	ID string
	// Tweaks to apply to the pod spec to make it invalid
	Tweaks []podtest.Tweak
	// ExpectedErrs are the expected declarative validation errors
	ExpectedErrs field.ErrorList
}

func InvalidPodSpecTestcases(fldPath *field.Path) []PodSpecTestcase {
	testcases := []PodSpecTestcase{
		{
			ID:     "containers_required",
			Tweaks: []podtest.Tweak{podtest.SetContainers()},
			ExpectedErrs: field.ErrorList{
				field.Required(fldPath.Child("containers"), "").MarkAlpha(),
			},
		},
		{
			ID: "securityContext_cgroupOptions_mountMode_notSupported",
			Tweaks: []podtest.Tweak{func(pod *core.Pod) {
				c := pod.Spec.Containers[0]
				c.SecurityContext = &core.SecurityContext{CgroupOptions: &core.CgroupOptions{MountMode: new(core.CgroupMountMode("Invalid"))}}

				c.Name = "container0"
				pod.Spec.Containers = []core.Container{c}

				c.Name = "initcontainer0"
				pod.Spec.InitContainers = []core.Container{c}
			}},
			ExpectedErrs: field.ErrorList{
				field.NotSupported(fldPath.Child("containers").Index(0).Child("securityContext", "cgroupOptions", "mountMode"), "Invalid", []string{}),
				field.NotSupported(fldPath.Child("initContainers").Index(0).Child("securityContext", "cgroupOptions", "mountMode"), "Invalid", []string{}),
			},
		},
		{
			ID:     "podNetwork_unsupported_value",
			Tweaks: []podtest.Tweak{podtest.SetPodNetwork(core.PodNetwork("Bridge"))},
			ExpectedErrs: field.ErrorList{
				field.Forbidden(fldPath.Child("podNetwork"), "").MarkFromImperative(),
				field.NotSupported(fldPath.Child("podNetwork"), core.PodNetwork("Bridge"), []core.PodNetwork{}),
			},
		},
	}
	probe := core.Probe{
		ProbeHandler:        core.ProbeHandler{Exec: &core.ExecAction{Command: []string{"true"}}},
		InitialDelaySeconds: -1,
		TimeoutSeconds:      -1,
		PeriodSeconds:       -1,
		FailureThreshold:    -1,
		SuccessThreshold:    1,
	}
	container := podtest.MakeContainer("app", podtest.SetContainerLivenessProbe(probe), podtest.SetContainerReadinessProbe(probe), podtest.SetContainerStartupProbe(probe))
	sidecar := *container.DeepCopy()
	sidecar.Name = "sidecar"
	sidecar.RestartPolicy = new(core.ContainerRestartPolicyAlways)
	for _, tc := range []struct {
		field string
		tweak podtest.Tweak
	}{
		{"containers", podtest.SetContainers(container)},
		{"initContainers", podtest.SetInitContainers(sidecar)},
	} {
		var errs field.ErrorList
		for _, probe := range []string{"livenessProbe", "readinessProbe", "startupProbe"} {
			path := fldPath.Child(tc.field).Index(0).Child(probe)
			for _, name := range []string{"initialDelaySeconds", "timeoutSeconds", "periodSeconds", "failureThreshold"} {
				err := field.Invalid(path.Child(name), int32(-1), "").WithOrigin("minimum")
				if tc.field == "containers" {
					err.MarkAlpha()
				} else {
					err.MarkFromImperative()
				}
				errs = append(errs, err)
			}
		}
		testcases = append(testcases, PodSpecTestcase{
			ID:           "probe_negative_values_" + tc.field,
			Tweaks:       []podtest.Tweak{tc.tweak},
			ExpectedErrs: errs,
		})
	}
	return append(testcases, securityProfileOCITestcases(fldPath)...)
}
