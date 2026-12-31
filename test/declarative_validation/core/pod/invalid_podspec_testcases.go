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
			ID:     "schedulingGates_name_required",
			Tweaks: []podtest.Tweak{podtest.SetSchedulingGates(core.PodSchedulingGate{Name: ""})},
			ExpectedErrs: field.ErrorList{
				field.Required(fldPath.Child("schedulingGates").Index(0).Child("name"), "").MarkAlpha(),
			},
		},
		{
			ID: "schedulingGates_name_invalid",
			Tweaks: []podtest.Tweak{podtest.SetSchedulingGates(
				core.PodSchedulingGate{Name: "example.com/valid"},
				core.PodSchedulingGate{Name: "invalid/gate/name"},
			)},
			ExpectedErrs: field.ErrorList{
				field.Invalid(fldPath.Child("schedulingGates").Index(1).Child("name"), nil, "").WithOrigin("format=k8s-label-key").MarkAlpha(),
			},
		},
		{
			ID: "schedulingGates_name_duplicate",
			Tweaks: []podtest.Tweak{podtest.SetSchedulingGates(
				core.PodSchedulingGate{Name: "example.com/foo"},
				core.PodSchedulingGate{Name: "example.com/bar"},
				core.PodSchedulingGate{Name: "example.com/foo"},
			)},
			ExpectedErrs: field.ErrorList{
				field.Duplicate(fldPath.Child("schedulingGates").Index(2), nil).MarkAlpha(),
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
	return append(testcases, securityProfileOCITestcases(fldPath)...)
}
