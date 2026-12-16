/*
Copyright 2023 The Kubernetes Authors.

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

package progress

import (
	"context"
	"sync"
	"time"

	"google.golang.org/grpc/metadata"

	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/apiserver/pkg/storage"
	etcdfeature "k8s.io/apiserver/pkg/storage/feature"

	"k8s.io/klog/v2"
	"k8s.io/utils/clock"
)

// progressRequestPeriod limits retries while readers are still waiting.
const progressRequestPeriod = 100 * time.Millisecond

func NewConditionalProgressRequester(requestWatchProgress WatchProgressRequester, clock TickerFactory, contextMetadata metadata.MD) *ConditionalProgressRequester {
	return &ConditionalProgressRequester{
		clock:                clock,
		requestWatchProgress: requestWatchProgress,
		contextMetadata:      contextMetadata,
		requestCh:            make(chan struct{}, 1),
	}
}

type WatchProgressRequester func(ctx context.Context) error

type TickerFactory interface {
	NewTimer(time.Duration) clock.Timer
}

// ConditionalProgressRequester requests progress when the first reader starts
// waiting for the watch cache to catch up and retries while readers remain.
type ConditionalProgressRequester struct {
	clock                TickerFactory
	requestWatchProgress WatchProgressRequester
	contextMetadata      metadata.MD

	mux       sync.Mutex
	requestCh chan struct{}
	waiting   int
}

func (pr *ConditionalProgressRequester) Run(stopCh <-chan struct{}) {
	ctx := wait.ContextForChannel(stopCh)
	if pr.contextMetadata != nil {
		ctx = metadata.NewOutgoingContext(ctx, pr.contextMetadata)
	}
	timer := pr.clock.NewTimer(progressRequestPeriod)
	defer timer.Stop()
	for {
		select {
		case <-stopCh:
			return
		case <-pr.requestCh:
			if !timer.Stop() {
				select {
				case <-timer.C():
				default:
				}
			}
		case <-timer.C():
		}
		if ctx.Err() != nil {
			return
		}

		pr.mux.Lock()
		// A retry and the first waiter of a new batch may be ready together.
		// One progress request covers all readers registered so far.
		select {
		case <-pr.requestCh:
		default:
		}
		waiting := pr.waiting > 0
		pr.mux.Unlock()
		if !waiting {
			continue
		}

		timer.Reset(progressRequestPeriod)
		if etcdfeature.DefaultFeatureSupportChecker.Supports(storage.RequestWatchProgress) {
			if err := pr.requestWatchProgress(ctx); err != nil {
				klog.V(4).InfoS("Error requesting bookmark", "err", err)
			}
		}
	}
}

func (pr *ConditionalProgressRequester) Add() {
	pr.mux.Lock()
	defer pr.mux.Unlock()
	pr.waiting++
	// A new batch must not inherit the previous batch's retry delay.
	if pr.waiting == 1 {
		select {
		case pr.requestCh <- struct{}{}:
		default:
		}
	}
}

func (pr *ConditionalProgressRequester) Remove() {
	pr.mux.Lock()
	defer pr.mux.Unlock()
	pr.waiting--
}
