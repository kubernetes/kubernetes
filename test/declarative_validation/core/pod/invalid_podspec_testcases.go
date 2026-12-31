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
	for _, list := range []string{"containers", "initContainers", "ephemeralContainers"} {
		portsPath := fldPath.Child(list).Index(0).Child("ports")
		ctr := podtest.MakeContainer("port-test", podtest.SetContainerPorts(
			core.ContainerPort{Protocol: core.ProtocolTCP},
			core.ContainerPort{ContainerPort: -1, HostPort: -1, Protocol: core.ProtocolTCP},
			core.ContainerPort{ContainerPort: 65536, HostPort: 65536, Protocol: core.ProtocolTCP},
		))
		tc := PodSpecTestcase{
			ID: list + "_port_numbers",
			ExpectedErrs: field.ErrorList{
				field.Required(portsPath.Index(0).Child("containerPort"), "").MarkAlpha(),
				field.Invalid(portsPath.Index(1).Child("containerPort"), int32(-1), "").WithOrigin("minimum").MarkAlpha(),
				field.Invalid(portsPath.Index(1).Child("hostPort"), int32(-1), "").WithOrigin("minimum").MarkAlpha(),
				field.Invalid(portsPath.Index(2).Child("containerPort"), int32(65536), "").WithOrigin("maximum").MarkAlpha(),
				field.Invalid(portsPath.Index(2).Child("hostPort"), int32(65536), "").WithOrigin("maximum").MarkAlpha(),
			},
		}
		switch list {
		case "containers":
			tc.Tweaks = []podtest.Tweak{podtest.SetContainers(ctr)}
		case "initContainers":
			tc.Tweaks = []podtest.Tweak{podtest.SetInitContainers(ctr)}
		case "ephemeralContainers":
			tc.Tweaks = []podtest.Tweak{podtest.SetEphemeralContainers(core.EphemeralContainer{EphemeralContainerCommon: core.EphemeralContainerCommon(ctr)})}
			// Ephemeral containers cannot be created with a pod, and cannot expose ports.
			tc.ExpectedErrs = append(tc.ExpectedErrs,
				field.Forbidden(fldPath.Child(list), "").MarkFromImperative(),
				field.Forbidden(portsPath, "").MarkFromImperative(),
			)
		}
		testcases = append(testcases, tc)
	}
	return append(testcases, securityProfileOCITestcases(fldPath)...)
}
