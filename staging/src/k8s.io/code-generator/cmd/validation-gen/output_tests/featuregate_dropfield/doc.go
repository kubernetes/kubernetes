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

// +k8s:validation-gen=TypesWithField=TypeMeta
// +k8s:validation-gen-scheme-registry=k8s.io/code-generator/cmd/validation-gen/testscheme.Scheme

// This is a test package.
package featuregatedropfield

import "k8s.io/code-generator/cmd/validation-gen/testscheme"

var localSchemeBuilder = testscheme.New()

// +k8s:supportsSubresource="/status"
type Root struct {
	TypeMeta int
	Spec     RootSpec
	Status   RootStatus
}

type RootSpec struct {
	// +k8s:featureGate=SharedGate
	// +k8s:unlessInUse=+k8s:dropField
	// +k8s:optional
	A *string `json:"a,omitempty"`

	// +k8s:featureGate=SharedGate
	// +k8s:unlessInUse=+k8s:dropField
	// +k8s:optional
	B *string `json:"b,omitempty"`

	// +k8s:featureGate=SpecStatusGate
	// +k8s:unlessInUse=+k8s:dropField
	// +k8s:optional
	Shared *string `json:"shared,omitempty"`

	// +k8s:optional
	// +k8s:listType=atomic
	AtomicItems []Item `json:"atomicItems,omitempty"`

	// +k8s:optional
	// +k8s:listType=set
	SetItems []Item `json:"setItems,omitempty"`

	// +k8s:optional
	// +k8s:listType=map
	// +k8s:listMapKey=name
	KeyedItems []Item `json:"keyedItems,omitempty"`

	// +k8s:optional
	Loop *Loop `json:"loop,omitempty"`
}

type RootStatus struct {
	// +k8s:featureGate=SpecStatusGate
	// +k8s:unlessInUse=+k8s:dropField
	// +k8s:optional
	Shared *string `json:"shared,omitempty"`
}

type Item struct {
	// +k8s:required
	Name string `json:"name"`

	// +k8s:featureGate=ItemGate
	// +k8s:unlessInUse=+k8s:dropField
	// +k8s:optional
	Flag *string `json:"flag,omitempty"`
}

type Loop struct {
	// +k8s:featureGate=LoopGate
	// +k8s:unlessInUse=+k8s:dropField
	// +k8s:optional
	Flag *string `json:"flag,omitempty"`

	// +k8s:optional
	Child *LoopChild `json:"child,omitempty"`
}

type LoopChild struct {
	// +k8s:optional
	Loop *Loop `json:"loop,omitempty"`
}
