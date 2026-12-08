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

package scheduler

import (
	"context"
	"errors"
	"testing"

	"github.com/google/go-cmp/cmp"

	v1 "k8s.io/api/core/v1"
	resourceapi "k8s.io/api/resource/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/util/version"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/client-go/informers"
	"k8s.io/client-go/kubernetes/fake"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	"k8s.io/klog/v2/ktesting"
	"k8s.io/kubernetes/pkg/features"
	st "k8s.io/kubernetes/pkg/scheduler/testing"
)

func TestFrameworkComponentsWaitForHandlersSync(t *testing.T) {
	deviceClass := &resourceapi.DeviceClass{
		ObjectMeta: metav1.ObjectMeta{Name: "gpu-class"},
		Spec: resourceapi.DeviceClassSpec{
			ExtendedResourceName: new("example.com/gpu"),
		},
	}
	claim := st.MakeResourceClaim().
		Name("test-claim").
		Namespace("default").
		UID("claim-uid-1").
		Obj()
	claim.ResourceVersion = "1"
	slice := st.MakeResourceSlice("node-1", "driver.example.com").
		Devices("dev-1").
		Obj()

	tests := []struct {
		name            string
		emulatedVersion string
		overrides       featuregatetesting.FeatureOverrides
		wantDeviceClass *resourceapi.DeviceClass
	}{
		{
			name:            "DRAExtendedResource enabled",
			wantDeviceClass: deviceClass,
		},
		{
			name:            "DRAExtendedResource disabled",
			emulatedVersion: "1.36",
			overrides: featuregatetesting.FeatureOverrides{
				features.DRAExtendedResource: false,
			},
			wantDeviceClass: nil,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if tt.emulatedVersion != "" {
				featuregatetesting.SetFeatureGateEmulationVersionDuringTest(t, utilfeature.DefaultFeatureGate, version.MustParse(tt.emulatedVersion))
			}
			featuregatetesting.SetFeatureGatesDuringTest(t, utilfeature.DefaultFeatureGate, tt.overrides)

			_, ctx := ktesting.NewTestContext(t)
			ctx, cancel := context.WithCancel(ctx)
			defer cancel()

			client := fake.NewClientset(deviceClass, claim, slice)
			informerFactory := informers.NewSharedInformerFactory(client, 0)

			comps, err := NewFrameworkComponents(ctx, client, informerFactory)
			if err != nil {
				t.Fatalf("NewFrameworkComponents() error = %v", err)
			}

			// Before informers start, handlers are not synced yet, so WaitForHandlersSync
			// must fail with context.Canceled rather than returning nil.
			canceledCtx, cancelNow := context.WithCancel(ctx)
			cancelNow()
			if err := comps.WaitForHandlersSync(canceledCtx); !errors.Is(err, context.Canceled) {
				t.Fatalf("WaitForHandlersSync() before Start error = %v, want context.Canceled", err)
			}

			informerFactory.StartWithContext(ctx)
			if err := informerFactory.WaitForCacheSyncWithContext(ctx).AsError(); err != nil {
				t.Fatalf("WaitForCacheSyncWithContext() error = %v", err)
			}
			if err := comps.WaitForHandlersSync(ctx); err != nil {
				t.Fatalf("WaitForHandlersSync() after Start error = %v", err)
			}

			// After WaitForHandlersSync completes, extendedResourceCache, resourceClaimCache,
			// and resourceSliceTracker must all reflect the initial objects.
			gotClass := comps.draManager.DeviceClassResolver().GetDeviceClass(v1.ResourceName("example.com/gpu"))
			if diff := cmp.Diff(tt.wantDeviceClass, gotClass); diff != "" {
				t.Errorf("DeviceClassResolver().GetDeviceClass() mismatch (-want +got):\n%s", diff)
			}
			gotClaim, err := comps.draManager.ResourceClaims().Get("default", "test-claim")
			if err != nil {
				t.Fatalf("ResourceClaims().Get() error = %v", err)
			}
			if diff := cmp.Diff(claim, gotClaim); diff != "" {
				t.Errorf("ResourceClaims().Get() mismatch (-want +got):\n%s", diff)
			}
			gotSlices, err := comps.draManager.ResourceSlices().ListWithDeviceTaintRules()
			if err != nil {
				t.Fatalf("ResourceSlices().ListWithDeviceTaintRules() error = %v", err)
			}
			if len(gotSlices) != 1 || gotSlices[0].Name != slice.Name {
				t.Errorf("ResourceSlices().ListWithDeviceTaintRules() = %v, want single slice %q", gotSlices, slice.Name)
			}
		})
	}
}

// TestNewFrameworkComponentsDeviceClassHandlerError verifies that when
// registering extendedResourceCache on the DeviceClasses informer fails,
// NewFrameworkComponents returns an error and stops resourceSliceTracker cleanly.
func TestNewFrameworkComponentsDeviceClassHandlerError(t *testing.T) {
	_, ctx := ktesting.NewTestContext(t)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	client := fake.NewClientset()
	informerFactory := informers.NewSharedInformerFactory(client, 0)

	// Instantiate and shut down only the DeviceClasses informer so
	// newFrameworkComponents succeeds on ResourceClaims/ResourceSlices while
	// DeviceClasses().Informer().AddEventHandlerWithOptions fails.
	_ = informerFactory.Resource().V1().DeviceClasses().Informer()
	stoppedCtx, stopNow := context.WithCancel(ctx)
	stopNow()
	informerFactory.StartWithContext(stoppedCtx)
	informerFactory.Shutdown()

	comps, err := NewFrameworkComponents(ctx, client, informerFactory)
	if err == nil {
		t.Fatalf("NewFrameworkComponents() succeeded, want DeviceClasses handler error")
	}
	if comps != nil {
		t.Errorf("NewFrameworkComponents() returned non-nil components on error")
	}
}
