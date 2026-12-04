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

package rest

import (
	"context"
	"maps"

	"k8s.io/apimachinery/pkg/api/operation"
	"k8s.io/apimachinery/pkg/runtime"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/component-base/featuregate"
	"k8s.io/klog/v2"
)

// DeclarativeDropFieldsStrategy defines how a strategy may opt-in to declarative field dropping.
type DeclarativeDropFieldsStrategy interface {
	// DropFieldsDeclaratively clears +k8s:ifDisabled(<option>)=+k8s:dropField tagged
	// fields of obj when the option is set. The option typically has the same name as a feature gate, and is
	// enabled or the feature has been detected as already in use.
	DropFieldsDeclaratively(ctx context.Context, obj, oldObj runtime.Object, opType operation.Type, config DeclarativeValidationConfig)
}

// DeclarativeFieldDropper is an implementation of DeclarativeDropFieldsStrategy that
// provides a convenient way for a strategy to opt-in to declarative field dropping.
//
// For example:
//
//		type podStrategy struct {
//		  rest.DeclarativeFieldDropper
//		  names.NameGenerator
//		}
//	    var Strategy = podStrategy{rest.DeclarativeFieldDropper{Scheme: legacyscheme.Scheme}, names.SimpleNameGenerator}
//
// Once a strategy opts-in this way, any generated declarative field dropping code is run automatically.
type DeclarativeFieldDropper struct {
	*runtime.Scheme
}

func (d DeclarativeFieldDropper) DropFieldsDeclaratively(ctx context.Context, obj, oldObj runtime.Object, opType operation.Type, config DeclarativeValidationConfig) {
	if d.Scheme == nil {
		return
	}
	logger := klog.FromContext(ctx)
	gv, subresources, err := requestInfo(ctx, config.SubresourceGVKMapper)
	if err != nil {
		logger.Error(err, "skipping declarative field dropping: cannot determine request version")
		return
	}
	gvks, _, err := d.Scheme.ObjectKinds(obj)
	if err != nil || len(gvks) == 0 {
		return
	}
	gvk := gv.WithKind(gvks[0].Kind)
	// Skip the conversion round-trip when nothing is registered for this version.
	if !d.Scheme.HasDropFields(gvk) {
		return
	}
	// DropFieldsDeclaratively runs on every create and update and may mutate
	// the input to avoid the overhead of defensive copy operations.
	versionedObj, err := d.Scheme.UnsafeConvertToVersion(obj, gv)
	if err != nil {
		logger.Error(err, "skipping declarative field dropping: convert to versioned failed")
		return
	}
	var versionedOldObj runtime.Object
	if oldObj != nil {
		versionedOldObj, err = d.Scheme.UnsafeConvertToVersion(oldObj, gv)
		if err != nil {
			logger.Error(err, "skipping declarative field dropping: convert old object to versioned failed")
			return
		}
	}
	options := dropOptions(d.Scheme.DropFieldOptions(gvk), config.Options)
	op := operation.Operation{Type: opType, Request: operation.Request{Subresources: subresources}, Options: options}
	if !d.Scheme.DropFields(op, versionedObj, versionedOldObj) {
		return
	}
	// Avoid self-conversion when UnsafeConvertToVersion returned obj directly without a defensive copy.
	if versionedObj == obj {
		return
	}
	if err := d.Scheme.Convert(versionedObj, obj, nil); err != nil {
		logger.Error(err, "declarative field dropping: convert back to internal failed")
	}
}

func dropOptions(registered []string, configOptions map[string]bool) map[string]bool {
	options := maps.Clone(configOptions)
	if len(registered) == 0 {
		return options
	}
	if options == nil {
		options = make(map[string]bool, len(registered))
	}
	for _, opt := range registered {
		if _, explicitlySet := options[opt]; !explicitlySet {
			options[opt] = utilfeature.DefaultFeatureGate.Enabled(featuregate.Feature(opt))
		}
	}
	return options
}
