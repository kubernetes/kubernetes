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

package tracker

import (
	stdcmp "cmp"
	"context"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	g "github.com/onsi/gomega"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	v1 "k8s.io/api/core/v1"
	resourceapi "k8s.io/api/resource/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/informers"
	resourceinformers "k8s.io/client-go/informers/resource/v1"
	"k8s.io/client-go/kubernetes/fake"
	"k8s.io/client-go/tools/cache"
	draapi "k8s.io/dynamic-resource-allocation/api"
	"k8s.io/klog/v2"
	"k8s.io/ktesting"
	"k8s.io/utils/ptr"
)

type handlerEventType string

const (
	handlerEventAdd    handlerEventType = "add"
	handlerEventUpdate handlerEventType = "update"
	handlerEventDelete handlerEventType = "delete"
)

type handlerEvent struct {
	event  handlerEventType
	oldObj *draapi.ResourceSlice
	newObj *draapi.ResourceSlice
}

func add[T any](obj *T) [2]*T {
	return [2]*T{nil, obj}
}

func remove[T any](obj *T) [2]*T {
	return [2]*T{obj, nil}
}

func update[T any](oldObj, newObj *T) [2]*T {
	return [2]*T{oldObj, newObj}
}

// removeRule(<name>) removes a DeviceTaintRule by name.
type removeRule string

func runInputEvents(tCtx *testContext, events []any, permutation []int) {
	for _, i := range permutation {
		event, name := lookupEvent(events, i)
		stepCtx := tCtx.withLoggerName(fmt.Sprintf("event #%s", name))
		applyEventPair(stepCtx, event)
	}
}

// lookupEvent is the opposite of flatten: it takes an index
// after flattening and maps it back to the event in the original
// event hierarchy. To do so, it descends into the second level where necessary.
func lookupEvent(events []any, index int) (any, string) {
	numEvents := 0
	for i := range events {
		if e, ok := events[i].([]any); ok {
			for j := range e {
				if numEvents == index {
					return e[j], fmt.Sprintf("%d/%d", i, j)
				}
				numEvents++
			}
		} else {
			if numEvents == index {
				return events[i], fmt.Sprintf("%d", i)
			}
			numEvents++
		}
	}
	panic(fmt.Sprintf("invalid event index #%d", index))
}

func applyEventPair(tCtx *testContext, event any) {
	switch pair := event.(type) {
	case [2]*resourceapi.ResourceSlice:
		store := tCtx.resourceSlices.GetStore()
		var converted [2]draapi.ResourceSlice
		for i := range pair {
			if pair[i] != nil {
				require.NoError(tCtx, draapi.Convert_v1_ResourceSlice_To_api_ResourceSlice(pair[i], &converted[i], nil))
			}
		}
		switch {
		case pair[0] != nil && pair[1] != nil:
			err := store.Update(&converted[1])
			tCtx.ExpectNoError(err)
			tCtx.resourceSliceUpdate(tCtx.Context)(&converted[0], &converted[1])
		case pair[0] != nil:
			err := store.Delete(&converted[0])
			tCtx.ExpectNoError(err)
			tCtx.resourceSliceDelete(tCtx.Context)(draapi.DeletedResourceSlice{OptionalObj: &converted[0]})
		default:
			err := store.Add(&converted[1])
			tCtx.ExpectNoError(err)
			tCtx.resourceSliceAdd(tCtx.Context)(&converted[1])
		}
	case [2]*resourceapi.DeviceTaintRule:
		store := tCtx.deviceTaints.GetStore()
		switch {
		case pair[0] != nil && pair[1] != nil:
			err := store.Update(pair[1])
			tCtx.ExpectNoError(err)
			tCtx.deviceTaintUpdate(tCtx.Context)(pair[0], pair[1])
		case pair[0] != nil:
			err := store.Delete(pair[0])
			tCtx.ExpectNoError(err)
			tCtx.deviceTaintDelete(tCtx.Context)(resourceinformers.DeletedDeviceTaintRule{OptionalObj: pair[0]})
		default:
			err := store.Add(pair[1])
			tCtx.ExpectNoError(err)
			tCtx.deviceTaintAdd(tCtx.Context)(pair[1])
		}
	case removeRule:
		name := string(pair)
		store := tCtx.deviceTaints.GetStore()
		obj, exists, err := store.GetByKey(name)
		tCtx.ExpectNoError(err)
		if !exists {
			tCtx.Fatalf("cannot delete %s, not found", name)
		}
		err = store.Delete(obj)
		tCtx.ExpectNoError(err)
		// Let's pretend we don't have it...
		tCtx.deviceTaintDelete(tCtx.Context)(resourceinformers.DeletedDeviceTaintRule{FinalStateUnknown: &cache.DeletedFinalStateUnknown{Key: name}})
	}
}

type testContext struct {
	ktesting.TContext
	*Tracker
	*fake.Clientset
}

func (tCtx *testContext) withLoggerName(name string) *testContext {
	logger := klog.LoggerWithName(tCtx.Logger(), name)
	return &testContext{
		TContext:  tCtx.WithLogger(logger),
		Tracker:   tCtx.Tracker,
		Clientset: tCtx.Clientset,
	}
}

var (
	now, _      = time.Parse(time.RFC3339, "2006-01-02T15:04:05Z")
	driver1     = "driver1.example.com"
	driver2     = "driver2.example.com"
	pool1       = "pool-1"
	pool2       = "pool-2"
	device0Name = "device-0"
	device1Name = "device-1"
	device2Name = "device-2"

	sliceWithDevices = func(slice *resourceapi.ResourceSlice, devices []resourceapi.Device) *resourceapi.ResourceSlice {
		slice = slice.DeepCopy()
		slice.Spec.Devices = devices
		return slice
	}
	slice1NoDevices = &resourceapi.ResourceSlice{
		ObjectMeta: metav1.ObjectMeta{
			Name: "s1",
		},
		Spec: resourceapi.ResourceSliceSpec{
			Driver: driver1,
			Pool: resourceapi.ResourcePool{
				Name: pool1,
			},
		},
	}
	slice2NoDevices = &resourceapi.ResourceSlice{
		ObjectMeta: metav1.ObjectMeta{
			Name: "s2",
		},
		Spec: resourceapi.ResourceSliceSpec{
			Driver: driver2,
			Pool: resourceapi.ResourcePool{
				Name: pool2,
			},
		},
	}
	unchangedSlice = &resourceapi.ResourceSlice{ObjectMeta: metav1.ObjectMeta{Name: "no-change"}}

	deviceWithName = func(device resourceapi.Device, name string) resourceapi.Device {
		device.Name = name
		return device
	}
	deviceWithTaints = func(device resourceapi.Device, taints []resourceapi.DeviceTaint) resourceapi.Device {
		device.Taints = taints
		return device
	}
	emptyDevice = resourceapi.Device{}
	device0     = deviceWithName(emptyDevice, device0Name)
	device1     = deviceWithName(emptyDevice, device1Name)
	device2     = deviceWithName(emptyDevice, device2Name)

	deviceTaint1 = resourceapi.DeviceTaint{
		Key:       "example.com/taint",
		Value:     "tainted",
		Effect:    resourceapi.DeviceTaintEffectNoExecute,
		TimeAdded: &metav1.Time{Time: now},
	}
	deviceTaint2 = resourceapi.DeviceTaint{
		Key:       "example.com/taint2",
		Value:     "tainted2",
		Effect:    resourceapi.DeviceTaintEffectNoExecute,
		TimeAdded: &metav1.Time{Time: now},
	}
	deviceTaints   = []resourceapi.DeviceTaint{deviceTaint1}
	device1Tainted = deviceWithTaints(device1, deviceTaints)
	device2Tainted = deviceWithTaints(device2, deviceTaints)
	devices        = []resourceapi.Device{device1}
	threeDevices   = []resourceapi.Device{
		device0,
		device1,
		device2,
	}
	threeDevicesOneTainted = []resourceapi.Device{
		device0,
		device1Tainted,
		device2,
	}
	devices2        = []resourceapi.Device{device2}
	taintedDevices  = []resourceapi.Device{device1Tainted}
	taintedDevices2 = []resourceapi.Device{device2Tainted}

	existingDeviceTaints   = []resourceapi.DeviceTaint{deviceTaint2}
	existingDevice1Tainted = deviceWithTaints(device1, existingDeviceTaints)
	existingTaintedDevices = []resourceapi.Device{existingDevice1Tainted}
	mergedDeviceTaints     = []resourceapi.DeviceTaint{deviceTaint2, deviceTaint1}
	mergedDevice1Tainted   = deviceWithTaints(device1, mergedDeviceTaints)
	mergedTaintedDevices   = []resourceapi.Device{mergedDevice1Tainted}

	slice1               = sliceWithDevices(slice1NoDevices, devices)
	slice1Tainted        = sliceWithDevices(slice1, taintedDevices)
	slice1AlreadyTainted = sliceWithDevices(slice1, existingTaintedDevices)
	slice1MergedTaints   = sliceWithDevices(slice1, mergedTaintedDevices)
	slice2               = sliceWithDevices(slice2NoDevices, devices2)
	slice2Tainted        = sliceWithDevices(slice2, taintedDevices2)

	deviceTaint = func(taint resourceapi.DeviceTaint) resourceapi.DeviceTaint {
		return resourceapi.DeviceTaint{
			Key:       taint.Key,
			Value:     taint.Value,
			Effect:    resourceapi.DeviceTaintEffect(taint.Effect),
			TimeAdded: taint.TimeAdded,
		}
	}
	taintAllDevicesRule = &resourceapi.DeviceTaintRule{
		ObjectMeta: metav1.ObjectMeta{
			Name: "rule",
		},
		Spec: resourceapi.DeviceTaintRuleSpec{
			DeviceSelector: &resourceapi.DeviceTaintSelector{},
			Taint:          deviceTaint(deviceTaint1),
		},
	}
	taintNoSelectorRule = &resourceapi.DeviceTaintRule{
		ObjectMeta: metav1.ObjectMeta{
			Name: "rule-no-selector",
		},
		Spec: resourceapi.DeviceTaintRuleSpec{
			Taint: deviceTaint(deviceTaint1),
		},
	}
	taintPoolDevicesRule = func(rule *resourceapi.DeviceTaintRule, pool string) *resourceapi.DeviceTaintRule {
		rule = rule.DeepCopy()
		rule.Spec.DeviceSelector = &resourceapi.DeviceTaintSelector{
			Pool: &pool,
		}
		return rule
	}
	taintDriverDevicesRule = func(rule *resourceapi.DeviceTaintRule, driver string) *resourceapi.DeviceTaintRule {
		rule = rule.DeepCopy()
		rule.Spec.DeviceSelector = &resourceapi.DeviceTaintSelector{
			Driver: &driver,
		}
		return rule
	}
	taintNamedDevicesRule = func(rule *resourceapi.DeviceTaintRule, name string) *resourceapi.DeviceTaintRule {
		rule = rule.DeepCopy()
		rule.Spec.DeviceSelector = &resourceapi.DeviceTaintSelector{
			Device: &name,
		}
		return rule
	}
	taintPool1DevicesRule   = taintPoolDevicesRule(taintAllDevicesRule, pool1)
	taintPool2DevicesRule   = taintPoolDevicesRule(taintAllDevicesRule, pool2)
	taintDriver1DevicesRule = taintDriverDevicesRule(taintAllDevicesRule, driver1)
	taintDevice1Rule        = taintNamedDevicesRule(taintAllDevicesRule, device1Name)
)

func apiSlice(in *resourceapi.ResourceSlice) *draapi.ResourceSlice {
	if in == nil {
		return nil
	}
	var out draapi.ResourceSlice
	if err := draapi.Convert_v1_ResourceSlice_To_api_ResourceSlice(in, &out, nil); err != nil {
		panic(err)
	}
	return &out
}

func TestListPatchedResourceSlices(t *testing.T) {
	testListPatchedResourceSlices(ktesting.Init(t))
}

func testListPatchedResourceSlices(tCtx ktesting.TContext) {
	type test struct {
		// events contains pairs of old and new objects which will
		// be passed to event handler methods.
		// Objects can be slices and device taint rules.
		// [add], [remove], and [update] can be used to produce
		// such pairs.
		//
		// Alternatively, it can also contain a list of such pairs.
		// Those will be applied in the order in which they appear
		// in each event entry, but not necessarily in consecutive
		// order. Other events may be placed in between as long as
		// the order in those nested lists is preserved.
		events                []any
		expectedPatchedSlices []*resourceapi.ResourceSlice
		// The exact events that are emitted for a sequence of events is
		// highly dependent on the order in which those events are received.
		// We punt on determining a set of validation criteria for every
		// possible sequence and only check them against the first
		// permutation: the order in which the events are defined.
		expectedHandlerEvents []handlerEvent
		expectEvents          func(t *assert.CollectT, events *v1.EventList)
		expectUnhandledErrors func(tCtx ktesting.TContext, errs []error)
	}
	tests := map[string]test{
		"add-slices-no-patches": {
			events: []any{
				add(slice1),
				add(slice2),
			},
			expectedPatchedSlices: []*resourceapi.ResourceSlice{
				slice1,
				slice2,
			},
			expectedHandlerEvents: []handlerEvent{
				{event: handlerEventAdd, newObj: apiSlice(slice1)},
				{event: handlerEventAdd, newObj: apiSlice(slice2)},
			},
		},
		"update-slices-no-patches": {
			events: []any{
				[]any{
					add(slice1NoDevices),
					update(slice1NoDevices, slice1),
				},
				[]any{
					add(slice2NoDevices),
					update(slice2NoDevices, slice2),
				},
				add(unchangedSlice),
			},
			expectedPatchedSlices: []*resourceapi.ResourceSlice{
				slice1,
				slice2,
				unchangedSlice,
			},
			expectedHandlerEvents: []handlerEvent{
				{event: handlerEventAdd, newObj: apiSlice(slice1NoDevices)},
				{event: handlerEventUpdate, oldObj: apiSlice(slice1NoDevices), newObj: apiSlice(slice1)},
				{event: handlerEventAdd, newObj: apiSlice(slice2NoDevices)},
				{event: handlerEventUpdate, oldObj: apiSlice(slice2NoDevices), newObj: apiSlice(slice2)},
				{event: handlerEventAdd, newObj: apiSlice(unchangedSlice)},
			},
		},
		"delete-slices": {
			events: []any{
				[]any{add(slice1), remove(slice1)},
				[]any{add(slice2), remove(slice2)},
				add(unchangedSlice),
			},
			expectedPatchedSlices: []*resourceapi.ResourceSlice{
				unchangedSlice,
			},
			expectedHandlerEvents: []handlerEvent{
				{event: handlerEventAdd, newObj: apiSlice(slice1)},
				{event: handlerEventDelete, oldObj: apiSlice(slice1)},
				{event: handlerEventAdd, newObj: apiSlice(slice2)},
				{event: handlerEventDelete, oldObj: apiSlice(slice2)},
				{event: handlerEventAdd, newObj: apiSlice(unchangedSlice)},
			},
		},
		"patch-all-slices": {
			events: []any{
				add(slice1),
				add(taintAllDevicesRule),
			},
			expectedPatchedSlices: []*resourceapi.ResourceSlice{
				slice1Tainted,
			},
			expectedHandlerEvents: []handlerEvent{
				{event: handlerEventAdd, newObj: apiSlice(slice1)},
				{event: handlerEventUpdate, oldObj: apiSlice(slice1), newObj: apiSlice(slice1Tainted)},
			},
		},
		"update-patch": {
			events: []any{
				[]any{
					add(taintPool1DevicesRule),
					update(taintPool1DevicesRule, taintPool2DevicesRule),
				},
				add(slice1),
				add(slice2),
			},
			expectedPatchedSlices: []*resourceapi.ResourceSlice{
				slice1,
				slice2Tainted,
			},
			expectedHandlerEvents: []handlerEvent{
				{event: handlerEventAdd, newObj: apiSlice(slice1)},
				{event: handlerEventAdd, newObj: apiSlice(slice2Tainted)},
			},
		},
		"remove-patch-known-deleted-rule": {
			events: []any{[]any{
				add(taintPool2DevicesRule),
				add(slice1),
				add(slice2),
				remove(taintPool2DevicesRule),
			}},
			expectedPatchedSlices: []*resourceapi.ResourceSlice{
				slice1,
				slice2,
			},
			expectedHandlerEvents: []handlerEvent{
				{event: handlerEventAdd, newObj: apiSlice(slice1)},
				{event: handlerEventAdd, newObj: apiSlice(slice2Tainted)},
				{event: handlerEventUpdate, oldObj: apiSlice(slice2Tainted), newObj: apiSlice(slice2)},
			},
		},
		"remove-patch-unknown-deleted-rule": {
			events: []any{[]any{
				add(taintPool2DevicesRule),
				add(slice1),
				add(slice2),
				removeRule(taintPool2DevicesRule.Name),
			}},
			expectedPatchedSlices: []*resourceapi.ResourceSlice{
				slice1,
				slice2,
			},
			expectedHandlerEvents: []handlerEvent{
				{event: handlerEventAdd, newObj: apiSlice(slice1)},
				{event: handlerEventAdd, newObj: apiSlice(slice2Tainted)},
				{event: handlerEventUpdate, oldObj: apiSlice(slice2Tainted), newObj: apiSlice(slice2)},
			},
		},
		"merge-taints": {
			events: []any{
				add(taintAllDevicesRule),
				add(slice1AlreadyTainted),
			},
			expectedPatchedSlices: []*resourceapi.ResourceSlice{
				slice1MergedTaints,
			},
			expectedHandlerEvents: []handlerEvent{
				{event: handlerEventAdd, newObj: apiSlice(slice1MergedTaints)},
			},
		},
		"add-taint-for-driver": {
			events: []any{
				add(taintDriver1DevicesRule),
				add(slice1),
				add(slice2),
			},
			expectedPatchedSlices: []*resourceapi.ResourceSlice{
				slice1Tainted,
				slice2,
			},
			expectedHandlerEvents: []handlerEvent{
				{event: handlerEventAdd, newObj: apiSlice(slice1Tainted)},
				{event: handlerEventAdd, newObj: apiSlice(slice2)},
			},
		},
		"add-taint-for-pool": {
			events: []any{
				add(taintPool1DevicesRule),
				add(slice1),
				add(slice2),
			},
			expectedPatchedSlices: []*resourceapi.ResourceSlice{
				slice1Tainted,
				slice2,
			},
			expectedHandlerEvents: []handlerEvent{
				{event: handlerEventAdd, newObj: apiSlice(slice1Tainted)},
				{event: handlerEventAdd, newObj: apiSlice(slice2)},
			},
		},
		"add-taint-for-device": {
			events: []any{
				add(taintDevice1Rule),
				add(slice1),
				add(slice2),
			},
			expectedPatchedSlices: []*resourceapi.ResourceSlice{
				slice1Tainted,
				slice2,
			},
			expectedHandlerEvents: []handlerEvent{
				{event: handlerEventAdd, newObj: apiSlice(slice1Tainted)},
				{event: handlerEventAdd, newObj: apiSlice(slice2)},
			},
		},
		"filter-all-criteria": {
			events: []any{
				add(
					taintDriverDevicesRule(
						taintPoolDevicesRule(
							taintNamedDevicesRule(
								taintAllDevicesRule,
								device1Name,
							),
							pool1,
						),
						driver1,
					),
				),
				add(slice1),
				add(slice2),
			},
			expectedPatchedSlices: []*resourceapi.ResourceSlice{
				slice1Tainted,
				slice2,
			},
			expectedHandlerEvents: []handlerEvent{
				{event: handlerEventAdd, newObj: apiSlice(slice1Tainted)},
				{event: handlerEventAdd, newObj: apiSlice(slice2)},
			},
		},
		"patch-one-of-multiple-devices": {
			events: []any{[]any{
				add(sliceWithDevices(slice1, threeDevices)),
				add(taintDevice1Rule),
				remove(taintDevice1Rule),
			}},
			expectedPatchedSlices: []*resourceapi.ResourceSlice{
				sliceWithDevices(slice1, threeDevices),
			},
			expectedHandlerEvents: []handlerEvent{
				{event: handlerEventAdd, newObj: apiSlice(sliceWithDevices(slice1, threeDevices))},
				{event: handlerEventUpdate, oldObj: apiSlice(sliceWithDevices(slice1, threeDevices)), newObj: apiSlice(sliceWithDevices(slice1, threeDevicesOneTainted))},
				{event: handlerEventUpdate, oldObj: apiSlice(sliceWithDevices(slice1, threeDevicesOneTainted)), newObj: apiSlice(sliceWithDevices(slice1, threeDevices))},
			},
		},
		"update-patched-slice": {
			events: []any{
				add(taintDevice1Rule),
				[]any{
					add(slice1),
					update(slice1, sliceWithDevices(slice1, threeDevices)),
				},
				[]any{
					add(sliceWithDevices(slice2, threeDevices)),
					update(sliceWithDevices(slice2, threeDevices), sliceWithDevices(slice2, devices)),
				},
			},
			expectedPatchedSlices: []*resourceapi.ResourceSlice{
				sliceWithDevices(slice1, threeDevicesOneTainted),
				sliceWithDevices(slice2, taintedDevices),
			},
			expectedHandlerEvents: []handlerEvent{
				{event: handlerEventAdd, newObj: apiSlice(slice1Tainted)},
				{event: handlerEventUpdate, oldObj: apiSlice(slice1Tainted), newObj: apiSlice(sliceWithDevices(slice1, threeDevicesOneTainted))},
				{event: handlerEventAdd, newObj: apiSlice(sliceWithDevices(slice2, threeDevicesOneTainted))},
				{event: handlerEventUpdate, oldObj: apiSlice(sliceWithDevices(slice2, threeDevicesOneTainted)), newObj: apiSlice(sliceWithDevices(slice2, taintedDevices))},
			},
		},
		"nil-selector-matches-none": {
			events: []any{
				add(slice1),
				add(slice2),
				add(taintNoSelectorRule),
			},
			expectedPatchedSlices: []*resourceapi.ResourceSlice{
				slice1,
				slice2,
			},
			expectedHandlerEvents: []handlerEvent{
				{event: handlerEventAdd, newObj: apiSlice(slice1)},
				{event: handlerEventAdd, newObj: apiSlice(slice2)},
			},
		},
	}

	setup := func(tCtx ktesting.TContext) *testContext {
		kubeClient := fake.NewSimpleClientset()
		informerFactory := informers.NewSharedInformerFactoryWithOptions(kubeClient, 10*time.Minute)
		sliceInformer := draapi.NewInformerForResourceSlice(informerFactory)

		opts := Options{
			EnableDeviceTaintRules: true,
			SliceLister:            draapi.NewResourceSliceLister(sliceInformer.GetIndexer()),
			SliceInformer:          sliceInformer,
			TaintInformer:          informerFactory.Resource().V1().DeviceTaintRules(),
			KubeClient:             kubeClient,
		}
		tracker, err := newTracker(tCtx, opts)
		tCtx.ExpectNoError(err)

		return &testContext{
			TContext:  tCtx,
			Tracker:   tracker,
			Clientset: kubeClient,
		}
	}

	testHandlers := func(tCtx *testContext, test test, permutation []int) {
		isPermutated := false
		for i, j := range permutation {
			if i != j {
				isPermutated = true
				break
			}
		}

		var handlerEvents []handlerEvent
		handler := cache.ResourceEventHandlerFuncs{
			AddFunc: func(obj interface{}) {
				handlerEvents = append(handlerEvents, handlerEvent{event: handlerEventAdd, newObj: obj.(*draapi.ResourceSlice)})
			},
			UpdateFunc: func(oldObj, newObj interface{}) {
				handlerEvents = append(handlerEvents, handlerEvent{event: handlerEventUpdate, oldObj: oldObj.(*draapi.ResourceSlice), newObj: newObj.(*draapi.ResourceSlice)})
			},
			DeleteFunc: func(obj interface{}) {
				handlerEvents = append(handlerEvents, handlerEvent{event: handlerEventDelete, oldObj: obj.(*draapi.ResourceSlice)})
			},
		}
		_, _ = tCtx.AddEventHandler(handler)

		var unhandledErrors []error
		tCtx.handleError = func(_ context.Context, err error, _ string, _ ...any) {
			unhandledErrors = append(unhandledErrors, err)
		}

		runInputEvents(tCtx, test.events, permutation)

		if !isPermutated {
			tCtx.Assert(handlerEvents).To(g.Equal(test.expectedHandlerEvents))
		}

		expectUnhandledErrors := test.expectUnhandledErrors
		if expectUnhandledErrors == nil {
			expectUnhandledErrors = func(tCtx ktesting.TContext, errs []error) {
				tCtx.Assert(errs).To(g.BeEmpty())
			}
		}
		expectUnhandledErrors(tCtx.TContext, unhandledErrors)

		// Check ResourceSlices
		patchedResourceSlices, err := tCtx.ListPatchedResourceSlices()
		require.NoError(tCtx, err, "list patched resource slices")
		expectedPatchedSlices := make([]*draapi.ResourceSlice, len(test.expectedPatchedSlices))
		for i, in := range test.expectedPatchedSlices {
			expectedPatchedSlices[i] = apiSlice(in)
		}
		sortResourceSlicesFunc := func(s1, s2 *draapi.ResourceSlice) int {
			return stdcmp.Compare(s1.Name, s2.Name)
		}
		slices.SortFunc(expectedPatchedSlices, sortResourceSlicesFunc)
		slices.SortFunc(patchedResourceSlices, sortResourceSlicesFunc)
		tCtx.Assert(patchedResourceSlices).To(g.Equal(expectedPatchedSlices))
		expectEvents := test.expectEvents
		if expectEvents == nil {
			expectEvents = func(t *assert.CollectT, events *v1.EventList) {
				assert.Empty(t, events.Items)
			}
		}
		// Events are generated asynchronously. While shutting down the event recorder will flush all
		// pending events, it is not possible to determine when exactly that flush is complete.
		assert.EventuallyWithT(
			tCtx,
			func(t *assert.CollectT) {
				events, err := tCtx.CoreV1().Events("").List(tCtx, metav1.ListOptions{})
				require.NoError(t, err, "list events")
				expectEvents(t, events)
			},
			1*time.Second,
			10*time.Millisecond,
			"did not observe expected events",
		)
	}

	for name, tc := range tests {
		tCtx.Run(name, func(tCtx ktesting.TContext) {
			// flatten does one level of flattening of events, counting all events.
			// It also returns a slice of pairs of indices representing ranges which were
			// flattened (= came from the second level) and which therefore must
			// remain in that order.
			flatten := func(events []any) (int, [][2]int) {
				numEvents := 0
				var ranges [][2]int
				for _, e := range events {
					switch e := e.(type) {
					case []any:
						ranges = append(ranges, [2]int{numEvents, numEvents + len(e)})
						numEvents += len(e)
					default:
						numEvents++
					}
				}
				return numEvents, ranges
			}
			numEvents, constraints := flatten(tc.events)

			if len(tc.events) <= 1 {
				// No permutations possible.
				var permutation []int
				for i := 0; i < numEvents; i++ {
					permutation = append(permutation, i)
				}
				tContext := setup(tCtx)
				testHandlers(tContext, tc, permutation)
				return
			}

			permutation := make([]int, numEvents)
			var permutate func(depth int)
			permutate = func(depth int) {
				if depth >= numEvents {
					// Define a sub-test which runs the current permutation of events.
					name := strings.Trim(fmt.Sprintf("%v", permutation), "[]")
					tCtx.Run(name, func(tCtx ktesting.TContext) {
						tContext := setup(tCtx)
						// No need to clone the slice, we don't run in parallel.
						testHandlers(tContext, tc, permutation)
					})
					return
				}
			nexti:
				for i := range numEvents {
					if slices.Contains(permutation[0:depth], i) {
						// Already taken.
						continue
					}
					for _, constraint := range constraints {
						if i < constraint[0] || i > constraint[1] {
							continue
						}
						for j := i + 1; j < constraint[1]; j++ {
							if slices.Contains(permutation[0:depth], j) {
								// Invalid permutation, would change order
								// of sub-events.
								continue nexti
							}
						}
					}

					// Pick it for the current position in permutation,
					// continue with next position.
					permutation[depth] = i
					permutate(depth + 1)
				}
			}
			permutate(0)
		})
	}
}

func TestPatchChangedDeviceList(t *testing.T) {
	testPatchChangedDeviceList(ktesting.Init(t))
}

func testPatchChangedDeviceList(tCtx ktesting.TContext) {
	kubeClient := fake.NewSimpleClientset()
	informerFactory := informers.NewSharedInformerFactoryWithOptions(kubeClient, 10*time.Minute)
	sliceInformer := draapi.NewInformerForResourceSlice(informerFactory)
	tracker, err := newTracker(tCtx, Options{
		EnableDeviceTaintRules: true,
		SliceLister:            draapi.NewResourceSliceLister(sliceInformer.GetIndexer()),
		SliceInformer:          sliceInformer,
		TaintInformer:          informerFactory.Resource().V1().DeviceTaintRules(),
		KubeClient:             kubeClient,
	})
	tCtx.ExpectNoError(err)

	var handlerEvents []handlerEvent
	_, err = tracker.AddEventHandler(cache.ResourceEventHandlerFuncs{
		AddFunc: func(obj interface{}) {
			handlerEvents = append(handlerEvents, handlerEvent{event: handlerEventAdd, newObj: obj.(*draapi.ResourceSlice)})
		},
		UpdateFunc: func(oldObj, newObj interface{}) {
			handlerEvents = append(handlerEvents, handlerEvent{event: handlerEventUpdate, oldObj: oldObj.(*draapi.ResourceSlice), newObj: newObj.(*draapi.ResourceSlice)})
		},
		DeleteFunc: func(obj interface{}) {
			handlerEvents = append(handlerEvents, handlerEvent{event: handlerEventDelete, oldObj: obj.(*draapi.ResourceSlice)})
		},
	})
	tCtx.ExpectNoError(err)

	// The tracker starts with a slice that has one device.
	store := tracker.resourceSlices.GetStore()
	tCtx.ExpectNoError(store.Add(apiSlice(slice1)))
	tracker.resourceSliceAdd(tCtx)(apiSlice(slice1))

	// The slice then grows to three devices. Only the informer store is
	// updated here, which is the state that other event handlers can see
	// before the ResourceSlice handler runs.
	tCtx.ExpectNoError(store.Update(apiSlice(sliceWithDevices(slice1, threeDevices))))
	tCtx.ExpectNoError(tracker.deviceTaints.GetStore().Add(taintDevice1Rule))
	tracker.deviceTaintAdd(tCtx)(taintDevice1Rule)

	patchedSlices, err := tracker.ListPatchedResourceSlices()
	tCtx.ExpectNoError(err)
	tCtx.Expect(patchedSlices).To(g.Equal([]*draapi.ResourceSlice{apiSlice(sliceWithDevices(slice1, threeDevicesOneTainted))}))
	// A changed device list must be reported to listeners.
	tCtx.Expect(handlerEvents).To(g.Equal([]handlerEvent{
		{event: handlerEventAdd, newObj: apiSlice(slice1)},
		{event: handlerEventUpdate, oldObj: apiSlice(slice1), newObj: apiSlice(sliceWithDevices(slice1, threeDevicesOneTainted))},
	}))
}

type countingSliceStore struct {
	cache.Store
	calls atomic.Int32
}

func (s *countingSliceStore) List() []any {
	s.calls.Add(1)
	return s.Store.List()
}

func TestListPatchedResourceSlicesCache(t *testing.T) {
	testListPatchedResourceSlicesCache(ktesting.Init(t))
}

func testListPatchedResourceSlicesCache(tCtx ktesting.TContext) {
	kubeClient := fake.NewSimpleClientset()
	informerFactory := informers.NewSharedInformerFactoryWithOptions(kubeClient, 10*time.Minute)
	sliceInformer := draapi.NewInformerForResourceSlice(informerFactory)
	tracker, err := newTracker(tCtx, Options{
		EnableDeviceTaintRules: true,
		SliceLister:            draapi.NewResourceSliceLister(sliceInformer.GetIndexer()),
		SliceInformer:          sliceInformer,
		TaintInformer:          informerFactory.Resource().V1().DeviceTaintRules(),
		KubeClient:             kubeClient,
	})
	tCtx.ExpectNoError(err)

	store := tracker.resourceSlices.GetStore()
	tCtx.ExpectNoError(store.Add(apiSlice(slice1)))
	tracker.resourceSliceAdd(tCtx)(apiSlice(slice1))
	tCtx.ExpectNoError(store.Add(apiSlice(slice2)))
	tracker.resourceSliceAdd(tCtx)(apiSlice(slice2))

	byName := func(list []*draapi.ResourceSlice) map[string]*draapi.ResourceSlice {
		result := make(map[string]*draapi.ResourceSlice, len(list))
		for _, slice := range list {
			result[slice.Name] = slice
		}
		return result
	}
	taintCount := func(list []*draapi.ResourceSlice) int {
		count := 0
		for _, slice := range list {
			for _, device := range slice.Spec.Devices {
				count += len(device.Taints)
			}
		}
		return count
	}

	counted := &countingSliceStore{Store: tracker.patchedResourceSlices}
	tracker.patchedResourceSlices = counted
	expected := []*draapi.ResourceSlice{apiSlice(slice1), apiSlice(slice2)}

	first, err := tracker.ListPatchedResourceSlices()
	tCtx.ExpectNoError(err)
	require.ElementsMatch(tCtx, expected, first)
	first[0] = nil

	second, err := tracker.ListPatchedResourceSlices()
	tCtx.ExpectNoError(err)
	require.ElementsMatch(tCtx, expected, second)
	require.Equal(tCtx, int32(1), counted.calls.Load())

	updatedSlice1 := sliceWithDevices(slice1, threeDevices)
	tCtx.ExpectNoError(store.Update(apiSlice(updatedSlice1)))
	tracker.resourceSliceUpdate(tCtx)(apiSlice(slice1), apiSlice(updatedSlice1))
	afterUpdate, err := tracker.ListPatchedResourceSlices()
	tCtx.ExpectNoError(err)
	require.Equal(tCtx, int32(2), counted.calls.Load())
	require.Len(tCtx, byName(afterUpdate)[slice1.Name].Spec.Devices, 3)
	require.Equal(tCtx, 0, taintCount(afterUpdate))

	tCtx.ExpectNoError(tracker.deviceTaints.GetStore().Add(taintAllDevicesRule))
	tracker.deviceTaintAdd(tCtx)(taintAllDevicesRule)
	afterTaintAdd, err := tracker.ListPatchedResourceSlices()
	tCtx.ExpectNoError(err)
	require.Equal(tCtx, int32(3), counted.calls.Load())
	require.Equal(tCtx, 4, taintCount(afterTaintAdd))

	tCtx.ExpectNoError(tracker.deviceTaints.GetStore().Delete(taintAllDevicesRule))
	tracker.deviceTaintDelete(tCtx)(resourceinformers.DeletedDeviceTaintRule{OptionalObj: taintAllDevicesRule})
	afterTaintDelete, err := tracker.ListPatchedResourceSlices()
	tCtx.ExpectNoError(err)
	require.Equal(tCtx, int32(4), counted.calls.Load())
	require.Equal(tCtx, 0, taintCount(afterTaintDelete))
	require.Len(tCtx, byName(afterTaintDelete)[slice1.Name].Spec.Devices, 3)

	var wg sync.WaitGroup
	for range 4 {
		wg.Go(func() {
			for range 200 {
				list, err := tracker.ListPatchedResourceSlices()
				if err != nil || len(list) != 2 || list[0] == nil || list[1] == nil {
					tCtx.Errorf("concurrent ListPatchedResourceSlices() = %v, err %v", list, err)
					return
				}
			}
		})
	}
	for range 50 {
		tCtx.ExpectNoError(store.Update(apiSlice(updatedSlice1)))
		tracker.resourceSliceUpdate(tCtx)(apiSlice(updatedSlice1), apiSlice(updatedSlice1))
	}
	wg.Wait()

	tCtx.ExpectNoError(store.Delete(apiSlice(slice2)))
	tracker.resourceSliceDelete(tCtx)(draapi.DeletedResourceSlice{OptionalObj: apiSlice(slice2)})
	afterDelete, err := tracker.ListPatchedResourceSlices()
	tCtx.ExpectNoError(err)
	require.Len(tCtx, afterDelete, 1)
	require.Equal(tCtx, slice1.Name, afterDelete[0].Name)
	require.Len(tCtx, afterDelete[0].Spec.Devices, 3)
	require.Equal(tCtx, 0, taintCount(afterDelete))

	final, err := tracker.ListPatchedResourceSlices()
	tCtx.ExpectNoError(err)
	require.Equal(tCtx, afterDelete, final)
}

func BenchmarkEventHandlers(b *testing.B) { benchmarkEventHandlers(ktesting.Init(b)) }
func benchmarkEventHandlers(tCtx ktesting.TContext) {
	now := time.Now()
	benchmarks := map[string]struct {
		resourceSlices []*resourceapi.ResourceSlice
		taintRules     []*resourceapi.DeviceTaintRule
		loop           func(ctx context.Context, b *testing.B, tracker *Tracker, resourceSlices []*resourceapi.ResourceSlice, taintRules []*resourceapi.DeviceTaintRule, i int)
	}{
		"resource-slice-add-no-taint-rules": {
			resourceSlices: func() []*resourceapi.ResourceSlice {
				resourceSlices := make([]*resourceapi.ResourceSlice, 1000)
				for i := range resourceSlices {
					resourceSlices[i] = &resourceapi.ResourceSlice{
						ObjectMeta: metav1.ObjectMeta{
							Name: "slice-" + strconv.Itoa(i),
						},
						Spec: resourceapi.ResourceSliceSpec{
							Devices: slices.Repeat([]resourceapi.Device{}, 64),
						},
					}
				}
				return resourceSlices
			}(),
			loop: func(ctx context.Context, b *testing.B, tracker *Tracker, resourceSlices []*resourceapi.ResourceSlice, _ []*resourceapi.DeviceTaintRule, i int) {
				tracker.resourceSliceAdd(ctx)(apiSlice(resourceSlices[i%len(resourceSlices)]))
			},
		},
		"one-patch-to-many-slices-add-taint-rule": {
			resourceSlices: func() []*resourceapi.ResourceSlice {
				resourceSlices := make([]*resourceapi.ResourceSlice, 500)
				for i := range resourceSlices {
					resourceSlices[i] = &resourceapi.ResourceSlice{
						ObjectMeta: metav1.ObjectMeta{
							Name: "slice-" + strconv.Itoa(i),
						},
						Spec: resourceapi.ResourceSliceSpec{
							Devices: slices.Repeat([]resourceapi.Device{{}}, 64),
						},
					}
				}
				return resourceSlices
			}(),
			taintRules: []*resourceapi.DeviceTaintRule{
				{
					ObjectMeta: metav1.ObjectMeta{
						Name: "taintRule",
					},
					Spec: resourceapi.DeviceTaintRuleSpec{
						DeviceSelector: &resourceapi.DeviceTaintSelector{}, // all slices
						Taint: resourceapi.DeviceTaint{
							Key:       "example.com/taint",
							Value:     "tainted",
							Effect:    resourceapi.DeviceTaintEffectNoExecute,
							TimeAdded: &metav1.Time{Time: now},
						},
					},
				},
			},
			loop: func(ctx context.Context, b *testing.B, tracker *Tracker, resourceSlices []*resourceapi.ResourceSlice, taintRules []*resourceapi.DeviceTaintRule, i int) {
				tracker.deviceTaintAdd(ctx)(taintRules[i%len(taintRules)])
			},
		},
		"one-patch-to-many-slices-add-slice": {
			resourceSlices: func() []*resourceapi.ResourceSlice {
				resourceSlices := make([]*resourceapi.ResourceSlice, 500)
				for i := range resourceSlices {
					resourceSlices[i] = &resourceapi.ResourceSlice{
						ObjectMeta: metav1.ObjectMeta{
							Name: "slice-" + strconv.Itoa(i),
						},
						Spec: resourceapi.ResourceSliceSpec{
							Devices: slices.Repeat([]resourceapi.Device{{}}, 64),
						},
					}
				}
				return resourceSlices
			}(),
			taintRules: []*resourceapi.DeviceTaintRule{
				{
					ObjectMeta: metav1.ObjectMeta{
						Name: "taintRule",
					},
					Spec: resourceapi.DeviceTaintRuleSpec{
						DeviceSelector: &resourceapi.DeviceTaintSelector{}, // all slices
						Taint: resourceapi.DeviceTaint{
							Key:       "example.com/taint",
							Value:     "tainted",
							Effect:    resourceapi.DeviceTaintEffectNoExecute,
							TimeAdded: &metav1.Time{Time: now},
						},
					},
				},
			},
			loop: func(ctx context.Context, b *testing.B, tracker *Tracker, resourceSlices []*resourceapi.ResourceSlice, _ []*resourceapi.DeviceTaintRule, i int) {
				tracker.resourceSliceAdd(ctx)(apiSlice(resourceSlices[i%len(resourceSlices)]))
			},
		},
		"one-patched-device-among-many-slices-add-taint-rule": {
			resourceSlices: func() []*resourceapi.ResourceSlice {
				nSlices := 500
				nDevices := 64
				resourceSlices := make([]*resourceapi.ResourceSlice, nSlices)
				for i := range resourceSlices {
					resourceSlices[i] = &resourceapi.ResourceSlice{
						ObjectMeta: metav1.ObjectMeta{
							Name: "slice-" + strconv.Itoa(i),
						},
						Spec: resourceapi.ResourceSliceSpec{
							Pool: resourceapi.ResourcePool{
								Name: "pool-" + strconv.Itoa(i),
							},
							Devices: func() []resourceapi.Device {
								devices := make([]resourceapi.Device, nDevices)
								for j := range devices {
									devices[j] = resourceapi.Device{
										Name: "device-" + strconv.Itoa(j),
									}
								}
								return devices
							}(),
						},
					}
				}
				resourceSlices[nSlices/2].Spec.Devices[nDevices/2].Name = "patchme"
				return resourceSlices
			}(),
			taintRules: []*resourceapi.DeviceTaintRule{
				{
					ObjectMeta: metav1.ObjectMeta{
						Name: "taintRule",
					},
					Spec: resourceapi.DeviceTaintRuleSpec{
						DeviceSelector: &resourceapi.DeviceTaintSelector{
							Device: ptr.To("patchme"),
						},
						Taint: resourceapi.DeviceTaint{
							Key:       "example.com/taint",
							Value:     "tainted",
							Effect:    resourceapi.DeviceTaintEffectNoExecute,
							TimeAdded: &metav1.Time{Time: now},
						},
					},
				},
			},
			loop: func(ctx context.Context, b *testing.B, tracker *Tracker, resourceSlices []*resourceapi.ResourceSlice, taintRules []*resourceapi.DeviceTaintRule, i int) {
				tracker.deviceTaintAdd(ctx)(taintRules[i%len(taintRules)])
			},
		},
		"one-patched-device-among-many-slices-add-slice": {
			resourceSlices: func() []*resourceapi.ResourceSlice {
				resourceSlices := make([]*resourceapi.ResourceSlice, 500)
				for i := range resourceSlices {
					resourceSlices[i] = &resourceapi.ResourceSlice{
						ObjectMeta: metav1.ObjectMeta{
							Name: "slice-" + strconv.Itoa(i),
						},
						Spec: resourceapi.ResourceSliceSpec{
							Pool: resourceapi.ResourcePool{
								Name: "pool-" + strconv.Itoa(i),
							},
							Devices: func() []resourceapi.Device {
								nDevices := 64
								devices := slices.Repeat([]resourceapi.Device{{}}, nDevices)
								devices[nDevices/2].Name = "patchme"
								return devices
							}(),
						},
					}
				}
				return resourceSlices
			}(),
			taintRules: []*resourceapi.DeviceTaintRule{
				{
					ObjectMeta: metav1.ObjectMeta{
						Name: "patch",
					},
					Spec: resourceapi.DeviceTaintRuleSpec{
						DeviceSelector: &resourceapi.DeviceTaintSelector{
							Pool:   ptr.To("pool-250"),
							Device: ptr.To("patchme"),
						},
						Taint: resourceapi.DeviceTaint{
							Key:       "example.com/taint",
							Value:     "tainted",
							Effect:    resourceapi.DeviceTaintEffectNoExecute,
							TimeAdded: &metav1.Time{Time: now},
						},
					},
				},
			},
			loop: func(ctx context.Context, b *testing.B, tracker *Tracker, resourceSlices []*resourceapi.ResourceSlice, patches []*resourceapi.DeviceTaintRule, i int) {
				tracker.resourceSliceAdd(ctx)(apiSlice(resourceSlices[250])) // the slice affected by the patch
			},
		},
		"one-patch-for-each-of-many-slices-add-taint-rule": {
			resourceSlices: func() []*resourceapi.ResourceSlice {
				resourceSlices := make([]*resourceapi.ResourceSlice, 500)
				for i := range resourceSlices {
					resourceSlices[i] = &resourceapi.ResourceSlice{
						ObjectMeta: metav1.ObjectMeta{
							Name: "slice-" + strconv.Itoa(i),
						},
						Spec: resourceapi.ResourceSliceSpec{
							Pool: resourceapi.ResourcePool{
								Name: "pool-" + strconv.Itoa(i),
							},
							Devices: slices.Repeat([]resourceapi.Device{{}}, 64),
						},
					}
				}
				return resourceSlices
			}(),
			taintRules: func() []*resourceapi.DeviceTaintRule {
				patches := make([]*resourceapi.DeviceTaintRule, 500)
				for i := range patches {
					patches[i] = &resourceapi.DeviceTaintRule{
						ObjectMeta: metav1.ObjectMeta{
							Name: "taint-rule-" + strconv.Itoa(i),
						},
						Spec: resourceapi.DeviceTaintRuleSpec{
							DeviceSelector: &resourceapi.DeviceTaintSelector{
								Pool: ptr.To("pool-" + strconv.Itoa(i)),
							},
							Taint: resourceapi.DeviceTaint{
								Key:       "example.com/taint",
								Value:     "tainted",
								Effect:    resourceapi.DeviceTaintEffectNoExecute,
								TimeAdded: &metav1.Time{Time: now},
							},
						},
					}
				}
				return patches
			}(),
			loop: func(ctx context.Context, b *testing.B, tracker *Tracker, resourceSlices []*resourceapi.ResourceSlice, taintRules []*resourceapi.DeviceTaintRule, i int) {
				tracker.deviceTaintAdd(ctx)(taintRules[i%len(taintRules)])
			},
		},
	}

	newBenchTracker := func(ctx context.Context) *Tracker {
		kubeClient := fake.NewSimpleClientset()
		informerFactory := informers.NewSharedInformerFactoryWithOptions(kubeClient, 10*time.Minute)
		sliceInformer := draapi.NewInformerForResourceSlice(informerFactory)

		opts := Options{
			EnableDeviceTaintRules: true,
			SliceLister:            draapi.NewResourceSliceLister(sliceInformer.GetIndexer()),
			SliceInformer:          sliceInformer,
			TaintInformer:          informerFactory.Resource().V1().DeviceTaintRules(),
			KubeClient:             kubeClient,
		}
		tracker, err := newTracker(ctx, opts)
		tCtx.ExpectNoError(err)
		tracker.handleError = func(_ context.Context, err error, _ string, _ ...any) {
			tCtx.AssertNoError(err, "tracker error")
		}
		return tracker
	}

	for name, benchmark := range benchmarks {
		tCtx.Run(name, func(tCtx ktesting.TContext) {
			logger := tCtx.Logger().V(2)
			tCtx = tCtx.WithLogger(logger)
			tracker := newBenchTracker(tCtx)

			for _, slice := range benchmark.resourceSlices {
				err := tracker.resourceSlices.GetIndexer().Add(slice)
				tCtx.ExpectNoError(err)
			}

			for _, taintRule := range benchmark.taintRules {
				err := tracker.deviceTaints.GetIndexer().Add(taintRule)
				tCtx.ExpectNoError(err)
			}

			b := tCtx.TB().(*testing.B)
			b.ResetTimer()
			for i := range b.N {
				benchmark.loop(tCtx, b, tracker, benchmark.resourceSlices, benchmark.taintRules, i)
			}
		})
	}
}
