//go:build linux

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

package watchdog

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"
	"time"

	"github.com/coreos/go-systemd/v22/daemon"

	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/apiserver/pkg/server/healthz"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/klog/v2"
	"k8s.io/kubernetes/pkg/features"
)

// WatchdogClient defines the interface for interacting with the systemd watchdog.
type WatchdogClient interface {
	SdWatchdogEnabled(unsetEnvironment bool) (time.Duration, error)
	SdNotify(unsetEnvironment bool) (bool, error)
}

// DefaultWatchdogClient implements the WatchdogClient interface using the actual systemd daemon functions.
type DefaultWatchdogClient struct{}

var _ WatchdogClient = &DefaultWatchdogClient{}

func (d *DefaultWatchdogClient) SdWatchdogEnabled(unsetEnvironment bool) (time.Duration, error) {
	return daemon.SdWatchdogEnabled(unsetEnvironment)
}

func (d *DefaultWatchdogClient) SdNotify(unsetEnvironment bool) (bool, error) {
	return daemon.SdNotify(unsetEnvironment, daemon.SdNotifyWatchdog)
}

// Option defines optional parameters for initializing the healthChecker
// structure.
type Option func(*healthChecker)

func WithWatchdogClient(watchdog WatchdogClient) Option {
	return func(hc *healthChecker) {
		hc.watchdog = watchdog
	}
}

type healthChecker struct {
	checkers       atomic.Value
	retryBackoff   wait.Backoff
	interval       time.Duration
	watchdog       WatchdogClient
	diagnosticMu   sync.Mutex
	lastDiagnostic map[string]time.Time
}

var _ HealthChecker = &healthChecker{}

const minimalNotifyInterval = time.Second
const diagnosticLogInterval = time.Minute

// NewHealthChecker creates a new HealthChecker instance.
// This function initializes the health checker and configures its behavior based on the status of the systemd watchdog.
// If the watchdog is not enabled, the function returns an error.
func NewHealthChecker(logger klog.Logger, opts ...Option) (HealthChecker, error) {
	hc := &healthChecker{
		watchdog: &DefaultWatchdogClient{},
	}
	for _, o := range opts {
		o(hc)
	}

	// get watchdog information
	watchdogVal, err := hc.watchdog.SdWatchdogEnabled(false)
	if err != nil {
		// Failed to get watchdog configuration information.
		// This occurs when we want to start the watchdog but the configuration is incorrect,
		// for example, the time is not configured correctly.
		return nil, fmt.Errorf("configure watchdog: %w", err)
	}
	if watchdogVal == 0 {
		logger.Info("Systemd watchdog is not enabled")
		return &healthChecker{}, nil
	}
	if watchdogVal <= minimalNotifyInterval {
		return nil, fmt.Errorf("configure watchdog timeout too small: %v", watchdogVal)
	}

	retryBackoff := wait.Backoff{
		Duration: time.Second,
		Factor:   2.0,
		Jitter:   0.1,
		Steps:    2,
	}
	hc.retryBackoff = retryBackoff
	hc.interval = watchdogVal / 2

	return hc, nil
}

func (hc *healthChecker) SetHealthCheckers(syncLoop syncLoopHealthChecker, checkers []healthz.HealthChecker) {
	// Define the default set of health checkers that should always be present
	defaultCheckers := []healthz.HealthChecker{
		healthz.PingHealthz,
		healthz.LogHealthz,
		healthz.NamedCheck("syncloop", syncLoop.SyncLoopHealthCheck),
	}

	var combined []healthz.HealthChecker
	combined = append(combined, defaultCheckers...)
	combined = append(combined, checkers...)
	hc.checkers.Store(combined)
}

func (hc *healthChecker) getHealthCheckers() []healthz.HealthChecker {
	if v := hc.checkers.Load(); v != nil {
		return v.([]healthz.HealthChecker)
	}
	return []healthz.HealthChecker{}
}

func (hc *healthChecker) Start(ctx context.Context) {
	logger := klog.FromContext(ctx)
	if hc.interval <= 0 {
		logger.Info("Systemd watchdog is not enabled or the interval is invalid, so health checking will not be started.")
		return
	}
	logger.Info("Starting systemd watchdog with interval", "interval", hc.interval)

	go wait.UntilWithContext(ctx, hc.runOnce, hc.interval)
}

func (hc *healthChecker) runOnce(ctx context.Context) {
	logger := klog.FromContext(ctx)
	diagnosticsEnabled := utilfeature.DefaultFeatureGate.Enabled(features.KubeletWatchdogDiagnostics)
	if !diagnosticsEnabled {
		hc.resetDiagnosticRateLimit()
	}
	checker, checkErr := hc.doCheck(diagnosticsEnabled)
	if checkErr != nil {
		if diagnosticsEnabled {
			if hc.shouldLogDiagnostic("checker:" + checker) {
				logger.Error(checkErr, "Watchdog health check failed", "operation", "watchdog_health_check", "checker", checker, "result", "error", "watchdog_interval", hc.interval)
			}
		} else {
			logger.Error(checkErr, "Do not notify watchdog this iteration as the kubelet is reportedly not healthy")
		}
		return
	}

	var attempt int
	var lastNotifyErr error
	err := wait.ExponentialBackoffWithContext(ctx, hc.retryBackoff, func(_ context.Context) (bool, error) {
		attempt++
		ack, err := hc.watchdog.SdNotify(false)
		if err != nil {
			lastNotifyErr = err
			logger.V(5).Info("Failed to notify systemd watchdog, retrying", "error", err)
			if diagnosticsEnabled {
				if hc.shouldLogDiagnostic("notify-error") {
					logger.Error(err, "Watchdog notification failed", "operation", "watchdog_notify", "attempt", attempt, "result", "error", "watchdog_interval", hc.interval)
				}
			}
			return false, nil
		}
		if !ack {
			return false, fmt.Errorf("failed to notify systemd watchdog, notification not supported - (i.e. NOTIFY_SOCKET is unset)")
		}

		if diagnosticsEnabled {
			hc.resetDiagnosticRateLimit("notify-error", "notify-summary")
		}
		logger.V(5).Info("Watchdog plugin notified", "acknowledgment", ack, "state", daemon.SdNotifyWatchdog)
		return true, nil
	})
	if err != nil {
		if diagnosticsEnabled && wait.Interrupted(err) && attempt == hc.retryBackoff.Steps && lastNotifyErr != nil {
			if hc.shouldLogDiagnostic("notify-summary") {
				logger.Error(lastNotifyErr, "Watchdog notification retries exhausted", "operation", "watchdog_notify", "attempts", attempt, "result", "retry_exhausted", "watchdog_interval", hc.interval)
			}
		} else {
			logger.Error(err, "Failed to notify watchdog")
		}
	}
}

func (hc *healthChecker) shouldLogDiagnostic(key string) bool {
	hc.diagnosticMu.Lock()
	defer hc.diagnosticMu.Unlock()
	if hc.lastDiagnostic == nil {
		hc.lastDiagnostic = make(map[string]time.Time)
	}
	now := time.Now()
	if last, ok := hc.lastDiagnostic[key]; ok && now.Sub(last) < diagnosticLogInterval {
		return false
	}
	hc.lastDiagnostic[key] = now
	return true
}

func (hc *healthChecker) resetDiagnosticRateLimit(keys ...string) {
	hc.diagnosticMu.Lock()
	defer hc.diagnosticMu.Unlock()
	if len(keys) == 0 {
		clear(hc.lastDiagnostic)
		return
	}
	for _, key := range keys {
		delete(hc.lastDiagnostic, key)
	}
}

func (hc *healthChecker) doCheck(diagnosticsEnabled bool) (string, error) {
	for _, checker := range hc.getHealthCheckers() {
		if err := checker.Check(nil); err != nil {
			return checker.Name(), fmt.Errorf("checker %s failed: %w", checker.Name(), err)
		}
		if diagnosticsEnabled {
			hc.resetDiagnosticRateLimit("checker:" + checker.Name())
		}
	}
	return "", nil
}
