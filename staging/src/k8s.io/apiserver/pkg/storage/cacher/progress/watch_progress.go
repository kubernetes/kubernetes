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

const (
	// progressRequestPeriod determines period of requesting progress
	// from etcd when there is a request waiting for watch cache to be fresh.
	progressRequestPeriod = 100 * time.Millisecond
)

func NewConditionalProgressRequester(requestWatchProgress WatchProgressRequester, clock TickerFactory, contextMetadata metadata.MD) *ConditionalProgressRequester {
	return &ConditionalProgressRequester{
		clock:                clock,
		requestWatchProgress: requestWatchProgress,
		contextMetadata:      contextMetadata,
		notifyCh:             make(chan struct{}, 1),
	}
}

type WatchProgressRequester func(ctx context.Context) error

type TickerFactory interface {
	NewTimer(time.Duration) clock.Timer
}

// ConditionalProgressRequester will request progress notification if there
// is a request waiting for watch cache to be fresh.
type ConditionalProgressRequester struct {
	clock                TickerFactory
	requestWatchProgress WatchProgressRequester
	contextMetadata      metadata.MD

	mux              sync.Mutex
	waiting          int
	requestImmediate bool
	notifyCh         chan struct{}
}

func (pr *ConditionalProgressRequester) Run(stopCh <-chan struct{}) {
	ctx := wait.ContextForChannel(stopCh)
	if pr.contextMetadata != nil {
		ctx = metadata.NewOutgoingContext(ctx, pr.contextMetadata)
	}
	timer := pr.clock.NewTimer(progressRequestPeriod)
	defer timer.Stop()
	for {
		immediate, waiting := pr.claimImmediateRequest()
		if !waiting {
			select {
			case <-pr.notifyCh:
				continue
			case <-stopCh:
				return
			}
		}

		if !immediate {
			select {
			case <-timer.C():
			case <-pr.notifyCh:
				// A 0 -> 1 waiting transition arrived while waiting on the timer;
				// restart the loop so we request progress immediately instead of
				// waiting out the remainder of progressRequestPeriod.
				continue
			case <-stopCh:
				return
			}
		}

		if !pr.claimPendingRequest() {
			continue
		}

		select {
		case <-stopCh:
			return
		default:
		}

		resetTimer(timer, progressRequestPeriod)
		if etcdfeature.DefaultFeatureSupportChecker.Supports(storage.RequestWatchProgress) {
			err := pr.requestWatchProgress(ctx)
			if err != nil {
				klog.V(4).InfoS("Error requesting bookmark", "err", err)
			}
		}
	}
}

func (pr *ConditionalProgressRequester) claimImmediateRequest() (immediate bool, waiting bool) {
	pr.mux.Lock()
	defer pr.mux.Unlock()
	immediate = pr.requestImmediate
	pr.requestImmediate = false
	pr.drainNotifyLocked()
	return immediate, pr.waiting > 0
}

func (pr *ConditionalProgressRequester) claimPendingRequest() bool {
	pr.mux.Lock()
	defer pr.mux.Unlock()
	if pr.waiting == 0 {
		return false
	}
	pr.requestImmediate = false
	pr.drainNotifyLocked()
	return true
}

func (pr *ConditionalProgressRequester) drainNotifyLocked() {
	select {
	case <-pr.notifyCh:
	default:
	}
}

func (pr *ConditionalProgressRequester) Add() {
	pr.mux.Lock()
	defer pr.mux.Unlock()
	if pr.waiting == 0 {
		pr.requestImmediate = true
		select {
		case pr.notifyCh <- struct{}{}:
		default:
		}
	}
	pr.waiting += 1
}

func (pr *ConditionalProgressRequester) Remove() {
	pr.mux.Lock()
	defer pr.mux.Unlock()
	pr.waiting -= 1
	if pr.waiting == 0 {
		pr.requestImmediate = false
	}
}

func resetTimer(timer clock.Timer, d time.Duration) {
	if !timer.Stop() {
		select {
		case <-timer.C():
		default:
		}
	}
	timer.Reset(d)
}
