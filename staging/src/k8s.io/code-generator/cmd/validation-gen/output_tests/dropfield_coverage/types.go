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

package dropfieldcoverage

// +k8s:supportsSubresource="/status"
type Widget struct {
	TypeMeta int
	Spec     WidgetSpec   `json:"spec"`
	Status   WidgetStatus `json:"status"`
}

type WidgetSpec struct {
	// +k8s:featureGate=SharedGate
	// +k8s:unlessInUse=+k8s:dropField
	// +k8s:optional
	SharedX *string `json:"sharedX,omitempty"`

	// +k8s:optional
	// +k8s:listType=map
	// +k8s:listMapKey=name
	Items []WidgetItem `json:"items,omitempty"`

	// +k8s:optional
	// +k8s:listType=atomic
	AtomicItems []WidgetItem `json:"atomicItems,omitempty"`
}

type WidgetStatus struct {
	// +k8s:featureGate=SharedGate
	// +k8s:unlessInUse=+k8s:dropField
	// +k8s:optional
	SharedX *string `json:"sharedX,omitempty"`
}

type WidgetItem struct {
	Name string `json:"name"`

	// +k8s:featureGate=ItemGate
	// +k8s:unlessInUse=+k8s:dropField
	// +k8s:optional
	Flag *bool `json:"flag,omitempty"`
}
