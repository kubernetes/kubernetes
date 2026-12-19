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

package scheduling

import (
	schedulingv1beta1 "k8s.io/api/scheduling/v1beta1"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/kubernetes/pkg/features"
)

// GetPodGroupTemplateByName returns the named PodGroupTemplate from the Workload,
// or nil if there is none. When the CompositePodGroup feature gate is enabled,
// it also searches recursively through CompositePodGroupTemplates.
func GetPodGroupTemplateByName(workload *schedulingv1beta1.Workload, name string) *schedulingv1beta1.PodGroupTemplate {
	if workload == nil {
		return nil
	}
	for i := range workload.Spec.PodGroupTemplates {
		if workload.Spec.PodGroupTemplates[i].Name == name {
			return &workload.Spec.PodGroupTemplates[i]
		}
	}
	if !utilfeature.DefaultFeatureGate.Enabled(features.CompositePodGroup) {
		return nil
	}
	return findPodGroupTemplateInComposites(workload.Spec.CompositePodGroupTemplates, name)
}

func findPodGroupTemplateInComposites(composites []schedulingv1beta1.CompositePodGroupTemplate, name string) *schedulingv1beta1.PodGroupTemplate {
	for i := range composites {
		for j := range composites[i].PodGroupTemplates {
			if composites[i].PodGroupTemplates[j].Name == name {
				return &composites[i].PodGroupTemplates[j]
			}
		}
		if tpl := findPodGroupTemplateInComposites(composites[i].CompositePodGroupTemplates, name); tpl != nil {
			return tpl
		}
	}
	return nil
}
