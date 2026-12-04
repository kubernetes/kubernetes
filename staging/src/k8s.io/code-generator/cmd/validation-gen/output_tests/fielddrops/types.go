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

package fielddrops

// +k8s:supportsSubresource="/status"
type Root struct {
	TypeMeta int
	Spec     RootSpec
	Status   RootStatus
}

// RootWithoutStatus intentionally omits +k8s:supportsSubresource="/status"
// so its Status field stays in DropDisabledFields_RootWithoutStatus.
type RootWithoutStatus struct {
	TypeMeta int
	Spec     RootSpec
	Status   RootStatus
}

// +k8s:supportsSubresource="/status"
// +k8s:supportsSubresource="/scale"
type MultiSubresourceRoot struct {
	TypeMeta int
	Spec     RootSpec
	Status   RootStatus
}

// +k8s:isSubresource="/status"
type IsSubresourceRoot struct {
	TypeMeta int
	Status   RootStatus
}

type RootStatus struct {
	// +k8s:ifDisabled(StatusGate)=+k8s:dropField
	// +k8s:optional
	Allocation *Allocation `json:"allocation,omitempty"`

	// +k8s:ifDisabled(SharedGate)=+k8s:dropField
	// +k8s:ifDisabled(SharedGate)=+k8s:immutable
	// +k8s:optional
	SharedX *string `json:"sharedX,omitempty"`
}

type Allocation struct {
	Device string `json:"device"`
}

type RootSpec struct {
	// +k8s:ifDisabled(PointerLeafGate)=+k8s:dropField
	// +k8s:ifDisabled(PointerLeafGate)=+k8s:immutable
	// +k8s:optional
	Priority *bool `json:"priority,omitempty"`

	// +k8s:ifDisabled(SharedGate)=+k8s:dropField
	// +k8s:ifDisabled(SharedGate)=+k8s:immutable
	// +k8s:optional
	SharedX *string `json:"sharedX,omitempty"`

	// +k8s:ifDisabled(ValueLeafGate)=+k8s:dropField
	// +k8s:optional
	Mode string `json:"mode,omitempty"`

	// +k8s:optional
	// +k8s:listType=map
	// +k8s:listMapKey=name
	Requests []Request `json:"requests,omitempty"`

	// +k8s:optional
	NamedRequests map[string]Exactly `json:"namedRequests,omitempty"`

	// +k8s:optional
	// +k8s:listType=map
	// +k8s:listMapKey=name
	MapRequests []MapRequest `json:"mapRequests,omitempty"`

	// +k8s:optional
	// +k8s:listType=map
	// +k8s:listMapKey=name
	PtrMapRequests []*MapRequest `json:"ptrMapRequests,omitempty"`

	// +k8s:optional
	// +k8s:listType=map
	// +k8s:listMapKey=ns
	// +k8s:listMapKey=name
	CompositeMapRequests []CompositeMapRequest `json:"compositeMapRequests,omitempty"`

	// +k8s:optional
	AliasedExactly *ExactlyAlias `json:"aliasedExactly,omitempty"`

	// +k8s:optional
	// +k8s:opaqueType
	OpaqueExactly *Exactly `json:"opaqueExactly,omitempty"`

	// +k8s:ifDisabled(OuterGate)=+k8s:dropField
	// +k8s:optional
	NestedDrop *NestedDropStruct `json:"nestedDrop,omitempty"`

	// +k8s:optional
	// +k8s:listType=set
	SetRequests []MapRequest `json:"setRequests,omitempty"`

	// +k8s:optional
	// +k8s:listType=atomic
	AtomicRequests []MapRequest `json:"atomicRequests,omitempty"`
}

type ExactlyAlias Exactly

type NestedDropStruct struct {
	// +k8s:ifDisabled(InnerGate)=+k8s:dropField
	// +k8s:optional
	Inner *string `json:"inner,omitempty"`
}

type MapRequest struct {
	Name string `json:"name"`

	// +k8s:ifDisabled(MultiLeafGate)=+k8s:dropField
	// +k8s:optional
	Feature *string `json:"feature,omitempty"`
}

type CompositeMapRequest struct {
	NS   *string `json:"ns,omitempty"`
	Name string  `json:"name"`

	// +k8s:ifDisabled(MultiLeafGate)=+k8s:dropField
	// +k8s:optional
	Config *string `json:"config,omitempty"`
}

type Request struct {
	Name string `json:"name"`

	// +k8s:ifDisabled(MultiLeafGate)=+k8s:dropField
	// +k8s:optional
	// +k8s:listType=atomic
	Tolerations []Toleration `json:"tolerations,omitempty"`

	// +k8s:optional
	Exactly *Exactly `json:"exactly,omitempty"`
}

type Exactly struct {
	// +k8s:ifDisabled(MultiLeafGate)=+k8s:dropField
	// +k8s:optional
	// +k8s:listType=atomic
	Tolerations []Toleration `json:"tolerations,omitempty"`
}

type Toleration struct {
	Key string `json:"key"`
}
