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

import (
	"testing"

	"k8s.io/apimachinery/pkg/api/operation"
)

func TestDropFieldCoverageEndToEnd(t *testing.T) {
	ctx := t.Context()
	optsOff := map[string]bool{"SharedGate": false, "ItemGate": false}
	optsOn := map[string]bool{"SharedGate": true, "ItemGate": true}
	statusOptsOn := map[string]bool{"SharedGate": true, "ItemGate": false}

	createDrop := &Widget{
		Spec: WidgetSpec{
			SharedX:     new("v1"),
			Items:       []WidgetItem{{Name: "a", Flag: new(true)}},
			AtomicItems: []WidgetItem{{Name: "b", Flag: new(true)}},
		},
	}
	localSchemeBuilder.DropDisabledFields(operation.Operation{Type: operation.Create, InUse: optsOff}, createDrop)
	if createDrop.Spec.SharedX != nil || createDrop.Spec.Items[0].Flag != nil || createDrop.Spec.AtomicItems[0].Flag != nil {
		t.Fatal("expected disabled fields dropped on create")
	}

	createKeep := &Widget{
		Spec: WidgetSpec{
			SharedX:     new("v1"),
			Items:       []WidgetItem{{Name: "a", Flag: new(true)}},
			AtomicItems: []WidgetItem{{Name: "b", Flag: new(true)}},
		},
	}
	localSchemeBuilder.DropDisabledFields(operation.Operation{Type: operation.Create, InUse: optsOn}, createKeep)
	if createKeep.Spec.SharedX == nil || createKeep.Spec.Items[0].Flag == nil || createKeep.Spec.AtomicItems[0].Flag == nil {
		t.Fatal("expected enabled fields preserved on create")
	}

	oldSpecInUse := &Widget{
		Spec: WidgetSpec{
			SharedX:     new("v1"),
			Items:       []WidgetItem{{Name: "a", Flag: new(true)}},
			AtomicItems: []WidgetItem{{Name: "b", Flag: new(true)}},
		},
	}
	updateMutate := &Widget{
		Spec: WidgetSpec{
			SharedX:     new("v2"),
			Items:       []WidgetItem{{Name: "a", Flag: new(true)}},
			AtomicItems: []WidgetItem{{Name: "b", Flag: new(true)}},
		},
	}
	inUseRawOpts, inUseOpts := localSchemeBuilder.ResolveOptions(&Widget{}, oldSpecInUse)
	localSchemeBuilder.DropDisabledFields(operation.Operation{Type: operation.Update, Options: inUseRawOpts, InUse: inUseOpts}, updateMutate)
	if updateMutate.Spec.SharedX == nil || *updateMutate.Spec.SharedX != "v2" || updateMutate.Spec.Items[0].Flag == nil || updateMutate.Spec.AtomicItems[0].Flag == nil {
		t.Fatal("expected in-use fields preserved on update")
	}
	if errs := localSchemeBuilder.ValidateOperation(ctx, operation.Operation{Type: operation.Update, Options: inUseRawOpts, InUse: inUseOpts}, updateMutate, oldSpecInUse); len(errs) != 0 {
		t.Fatalf("expected mutating in-use spec.sharedX allowed, got: %v", errs)
	}

	statusOpOff := operation.Operation{Type: operation.Update, Request: operation.Request{Subresources: []string{"status"}}, InUse: optsOff}
	statusOpOn := operation.Operation{Type: operation.Update, Request: operation.Request{Subresources: []string{"status"}}, InUse: statusOptsOn}

	statusDrop := &Widget{Status: WidgetStatus{SharedX: new("ready")}}
	localSchemeBuilder.DropDisabledFields(statusOpOff, statusDrop)
	if statusDrop.Status.SharedX != nil {
		t.Fatal("expected status.sharedX dropped when unused and SharedGate off")
	}

	statusKeep := &Widget{Status: WidgetStatus{SharedX: new("ready")}}
	localSchemeBuilder.DropDisabledFields(statusOpOn, statusKeep)
	if statusKeep.Status.SharedX == nil {
		t.Fatal("expected status.sharedX kept when SharedGate enabled")
	}

	oldStatusInUse := &Widget{Status: WidgetStatus{SharedX: new("ready")}}
	statusMutate := &Widget{Status: WidgetStatus{SharedX: new("done")}}
	statusRawOpts, statusInUseOpts := localSchemeBuilder.ResolveOptions(&Widget{}, oldStatusInUse, "status")
	statusUpdateOp := operation.Operation{Type: operation.Update, Request: operation.Request{Subresources: []string{"status"}}, Options: statusRawOpts, InUse: statusInUseOpts}
	localSchemeBuilder.DropDisabledFields(statusUpdateOp, statusMutate)
	if statusMutate.Status.SharedX == nil || *statusMutate.Status.SharedX != "done" {
		t.Fatal("expected in-use status.sharedX preserved")
	}
	if errs := localSchemeBuilder.ValidateOperation(ctx, statusUpdateOp, statusMutate, oldStatusInUse); len(errs) != 0 {
		t.Fatalf("expected /status mutation allowed when in use, got: %v", errs)
	}

	// Cover declared list-map uniqueness rule on spec.items[*].
	dupItems := &Widget{
		Spec: WidgetSpec{
			Items: []WidgetItem{{Name: "dup"}, {Name: "dup"}},
		},
	}
	if errs := localSchemeBuilder.Validate(ctx, optsOff, dupItems); len(errs) == 0 {
		t.Fatal("expected duplicate map item key error")
	}
}
