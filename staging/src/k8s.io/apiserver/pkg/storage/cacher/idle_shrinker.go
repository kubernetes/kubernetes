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

package cacher

import (
	"time"

	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/utils/clock"
)

// idleShrinkJitterFactor spreads idle-shrink ticks so the watch caches for
// every resource, including every CRD, do not take their write locks together.
const idleShrinkJitterFactor = 0.25

// idleShrinker periodically asks a watch cache to shrink its event ring
// after the resource goes idle. See watchCacheHistory.shrinkIfIdleLocked.
type idleShrinker struct {
	clock  clock.Clock
	wc     *watchCache
	period time.Duration
}

func newIdleShrinker(wc *watchCache, clk clock.Clock, period time.Duration) *idleShrinker {
	if period <= 0 {
		period = DefaultEventFreshDuration
	}
	return &idleShrinker{clock: clk, wc: wc, period: period}
}

// Run blocks until stopCh is closed, ticking about once per period.
// Jitter only lengthens the wait, so a tick is never earlier than period.
func (s *idleShrinker) Run(stopCh <-chan struct{}) {
	timer := s.clock.NewTimer(wait.Jitter(s.period, idleShrinkJitterFactor))
	defer timer.Stop()
	for {
		select {
		case <-stopCh:
			return
		case <-timer.C():
			s.wc.shrinkHistoryIfIdle(s.clock.Now())
			timer.Reset(wait.Jitter(s.period, idleShrinkJitterFactor))
		}
	}
}
