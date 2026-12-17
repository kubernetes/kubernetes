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

package eviction

import (
	"context"
	"fmt"
	"sync"
	"time"

	"k8s.io/apimachinery/pkg/api/resource"
	"k8s.io/klog/v2"
	statsapi "k8s.io/kubelet/pkg/apis/stats/v1alpha1"
	evictionapi "k8s.io/kubernetes/pkg/kubelet/eviction/api"
	"k8s.io/kubernetes/pkg/kubelet/winstats"
)

type windowsMemoryThresholdNotifier struct {
	threshold       evictionapi.Threshold
	events          chan struct{}
	handler         func(string)
	refreshInterval time.Duration
	getPerfInfo     func() (*winstats.PerformanceInformation, error)
}

var _ ThresholdNotifier = &windowsMemoryThresholdNotifier{}

func NewMemoryThresholdNotifier(logger klog.Logger, threshold evictionapi.Threshold, cgroupRoot string, factory NotifierFactory, handler func(string)) (ThresholdNotifier, error) {
	logger.Info("Eviction manager: creating new WindowsMemoryThresholdNotifier")
	return newWindowsMemoryThresholdNotifier(threshold, handler, notifierRefreshInterval, winstats.GetPerformanceInfo), nil
}

func newWindowsMemoryThresholdNotifier(
	threshold evictionapi.Threshold,
	handler func(string),
	refreshInterval time.Duration,
	getPerfInfo func() (*winstats.PerformanceInformation, error),
) *windowsMemoryThresholdNotifier {
	return &windowsMemoryThresholdNotifier{
		threshold:       threshold,
		events:          make(chan struct{}),
		handler:         handler,
		refreshInterval: refreshInterval,
		getPerfInfo:     getPerfInfo,
	}
}

func (m *windowsMemoryThresholdNotifier) Start(ctx context.Context) {
	logger := klog.FromContext(ctx)
	logger.Info("Eviction manager: starting windowsMemoryThresholdNotifier", "notifier", m.Description())

	refreshInterval := m.refreshInterval
	if refreshInterval <= 0 {
		refreshInterval = notifierRefreshInterval
	}

	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		ticker := time.NewTicker(refreshInterval)
		defer ticker.Stop()

		for {
			select {
			case <-ctx.Done():
				return
			default:
			}
			select {
			case <-ctx.Done():
				return
			case <-ticker.C:
				m.checkMemoryUsage(ctx, logger)
			}
		}
	}()
	defer wg.Wait()

	for {
		select {
		case <-ctx.Done():
			return
		default:
		}
		select {
		case <-ctx.Done():
			return
		case <-m.events:
			m.handler(fmt.Sprintf("eviction manager: %s crossed", m.Description()))
		}
	}
}

func (m *windowsMemoryThresholdNotifier) checkMemoryUsage(ctx context.Context, logger klog.Logger) {
	select {
	case <-ctx.Done():
		return
	default:
	}

	getPerfInfo := m.getPerfInfo
	if getPerfInfo == nil {
		getPerfInfo = winstats.GetPerformanceInfo
	}

	// Get global commit limit
	perfInfo, err := getPerfInfo()
	if err != nil {
		logger.Error(err, "Eviction manager: error getting global memory status for node")
		return
	}

	commitLimitBytes := perfInfo.CommitLimitPages * perfInfo.PageSize
	capacity := resource.NewQuantity(int64(commitLimitBytes), resource.BinarySI)
	evictionThresholdQuantity := evictionapi.GetThresholdQuantity(m.threshold.Value, capacity)

	commitTotalBytes := perfInfo.CommitTotalPages * perfInfo.PageSize
	var commitAvailableBytes uint64
	if commitLimitBytes > commitTotalBytes {
		commitAvailableBytes = commitLimitBytes - commitTotalBytes
	}

	if commitAvailableBytes <= uint64(evictionThresholdQuantity.Value()) {
		select {
		case m.events <- struct{}{}:
		case <-ctx.Done():
		}
	}
}

func (m *windowsMemoryThresholdNotifier) UpdateThreshold(ctx context.Context, summary *statsapi.Summary) error {
	// Windows doesn't use cgroup notifiers to trigger eviction, so this function is a no-op.
	// Instead the go-routine set up in Start() will poll the system for memory usage and
	// trigger eviction when the threshold is crossed.
	return nil
}

func (m *windowsMemoryThresholdNotifier) Description() string {
	var hard, allocatable string
	if isHardEvictionThreshold(m.threshold) {
		hard = "hard"
	} else {
		hard = "soft"
	}
	if isAllocatableEvictionThreshold(m.threshold) {
		allocatable = "allocatable"
	}
	return fmt.Sprintf("%s %s memory eviction threshold", hard, allocatable)
}
