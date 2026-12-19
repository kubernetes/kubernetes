/*
Copyright 2024 The Kubernetes Authors.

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

package operation

import (
	"strings"
)

// Operation provides contextual information about a validation request and the API
// operation being validated.
// This type is intended for use with generate validation code and may be enhanced
// in the future to include other information needed to validate requests.
type Operation struct {
	// Type is the category of operation being validated.  This does not
	// differentiate between HTTP verbs like PUT and PATCH, but rather merges
	// those into a single "Update" category.
	Type Type

	// Options are the validation options in effect for this operation, mapping
	// option name to whether it is enabled. Option names typically match raw
	// feature gate states. For feature gate in-use state, use the InUse field.
	//
	// Every option a validation tag references must be defined in Options or
	// OptionGetter; any option that is not defined is an error (see HasOption).
	Options map[string]bool

	// OptionGetter is similar to Options - it indicates the validation options
	// in effect for this operation.  HasOption will first check Options, and
	// if the requested option is defined there it will be used (regardless of
	// the value).  If an option is not defined in Options, OptionGetter will
	// be checked (as long as it is not nil).
	OptionGetter OptionGetter

	// InUse maps feature gate names to whether each gate is in use for this
	// operation. A gate is in use when it is enabled or already used on the
	// stored object. Every gate referenced by an in-use check must be defined
	// here (see HasInUse).
	InUse map[string]bool

	// Request provides information about the request being validated.
	Request Request
}

// OptionGetter checks whether a named validation option is enabled.
type OptionGetter interface {
	Get(option string) (enabled, defined bool)
}

// HasOption returns whether the named option is enabled and whether it is defined,
// checking Options first and then OptionGetter. Every option a validation tag references
// must be defined; callers treat an undefined option as an internal error (see
// validate.IfOption) rather than silently as disabled.
func (o Operation) HasOption(option string) (enabled, defined bool) {
	if enabled, defined = o.Options[option]; defined {
		return enabled, true
	}
	if o.OptionGetter != nil {
		return o.OptionGetter.Get(option)
	}
	return false, false
}

// HasInUse returns whether the named feature gate is in use. If the in-use
// state has not been set, defined is returned as false.
func (o Operation) HasInUse(gate string) (inUse, defined bool) {
	inUse, defined = o.InUse[gate]
	return inUse, defined
}

// Request provides information about the request being validated.
type Request struct {
	// Subresources identifies the subresource path components of the request. For
	// example, Subresources for a request to `/api/v1/pods/my-pod/status` would be
	// `["status"]`. For `/api/v1/widget/my-widget/x/y/z`, it would be `["x", "y",
	// "z"]`. For a root resource (`/api/v1/pods/my-pod`), Subresources will be an
	// empty slice.
	//
	// Validation logic should only consult this field if the validation rules for a
	// particular field differ depending on whether the main resource or a specific
	// subresource is being accessed. For example:
	//
	// Updates to a Pod resource (`/`) normally cannot change container resource
	// requests/limits after the Pod is created (they are immutable). However, when
	// accessing the Pod's "resize" subresource (`/resize`), these specific fields
	// are allowed to be modified. In this scenario, the validation logic for
	// `spec.container[*].resources` must check `Subresources` to permit changes only
	// when the request targets the "resize" subresource.
	//
	// Note: This field should not be used to control which fields a subresource
	// operation is allowed to write. This is the responsibility of "field wiping".
	// Field wiping logic is expected to be handled in resource strategies by
	// modifying the incoming object before it is validated.
	Subresources []string
}

// SubresourcePath returns the path is a slash-separated list of subresource
// names. For example, `/status`, `/resize`, or `/x/y/z`.
func (r Request) SubresourcePath() string {
	if len(r.Subresources) == 0 {
		return "/"
	}
	return "/" + strings.Join(r.Subresources, "/")
}

// Code is the request operation to be validated.
type Type uint32

const (
	// Create indicates the request being validated is for a resource create operation.
	Create Type = iota

	// Update indicates the request being validated is for a resource update operation.
	Update
)
