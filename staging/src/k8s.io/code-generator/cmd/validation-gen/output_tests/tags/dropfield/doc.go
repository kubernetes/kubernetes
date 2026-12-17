/*
Copyright 2025 The Kubernetes Authors.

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
package dropfield

import "k8s.io/code-generator/cmd/validation-gen/testscheme"

var localSchemeBuilder = testscheme.New()

type Struct struct {
	TypeMeta int

	// +k8s:featureGate=MyGate
	// +k8s:unlessInUse=+k8s:dropField
	// +k8s:optional
	StringPtrField *string `json:"stringPtrField"`
}

type FreezeStruct struct {
	TypeMeta int

	// +k8s:featureGate=FreezeGate
	// +k8s:unlessInUse=+k8s:dropField
	// +k8s:ifDisabled=+k8s:immutable
	// +k8s:optional
	Mode *string `json:"mode"`
}
