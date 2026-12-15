//go:build windows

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

package pidlimit

import (
	"errors"
	"math"
	"testing"

	"k8s.io/apimachinery/pkg/api/resource"
	"k8s.io/kubernetes/pkg/kubelet/winstats"
)

func TestStatsWindowsGetPerformanceInfoMocked(t *testing.T) {
	originalGetPerformanceInfo := getPerformanceInfo
	t.Cleanup(func() {
		getPerformanceInfo = originalGetPerformanceInfo
	})
	getPerformanceInfo = func() (*winstats.PerformanceInformation, error) {
		return &winstats.PerformanceInformation{ProcessCount: 123}, nil
	}

	stats, err := Stats()
	if err != nil {
		t.Fatalf("Stats() returned unexpected error: %v", err)
	}
	if stats == nil || stats.MaxPID == nil || stats.NumOfRunningProcesses == nil {
		t.Fatalf("Stats() returned incomplete RlimitStats: %+v", stats)
	}
	if *stats.NumOfRunningProcesses != 123 {
		t.Fatalf("NumOfRunningProcesses = %d, want 123", *stats.NumOfRunningProcesses)
	}
	if *stats.MaxPID != math.MaxInt32 {
		t.Fatalf("MaxPID = %d, want %d", *stats.MaxPID, math.MaxInt32)
	}
	// Verify MaxPID does not overflow resource.Quantity milli-value calculations.
	q := resource.NewQuantity(*stats.MaxPID, resource.DecimalSI)
	if q.MilliValue() <= 0 {
		t.Fatalf("MaxPID Quantity.MilliValue() overflowed: %d", q.MilliValue())
	}
}

func TestStatsWindowsGetPerformanceInfoError(t *testing.T) {
	originalGetPerformanceInfo := getPerformanceInfo
	t.Cleanup(func() {
		getPerformanceInfo = originalGetPerformanceInfo
	})
	getPerformanceInfo = func() (*winstats.PerformanceInformation, error) {
		return nil, errors.New("performance info unavailable")
	}

	stats, err := Stats()
	if err != nil {
		t.Fatalf("Stats() must suppress performance info errors to preserve the summary, got: %v", err)
	}
	if stats != nil {
		t.Fatalf("Stats() must omit unavailable PID rlimit stats, got: %+v", stats)
	}
}

func TestStatsWindows(t *testing.T) {
	stats, err := Stats()
	if err != nil {
		t.Fatalf("Stats() returned an unexpected error: %v", err)
	}
	if stats == nil {
		t.Fatal("Stats() returned a nil RlimitStats")
	}
	if stats.MaxPID == nil {
		t.Fatal("Stats() returned a nil MaxPID")
	}
	if *stats.MaxPID <= 0 {
		t.Fatalf("Stats() returned a non-positive MaxPID: %d", *stats.MaxPID)
	}
	if stats.NumOfRunningProcesses == nil {
		t.Fatal("Stats() returned a nil NumOfRunningProcesses")
	}
	if *stats.NumOfRunningProcesses < 0 {
		t.Fatalf("Stats() returned a negative NumOfRunningProcesses: %d", *stats.NumOfRunningProcesses)
	}
	if stats.Time.IsZero() {
		t.Fatal("Stats() returned a zero timestamp")
	}
}
