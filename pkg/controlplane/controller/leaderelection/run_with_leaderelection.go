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

package leaderelection

import (
	"context"
	"os"
	"time"

	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/util/uuid"
	"k8s.io/apimachinery/pkg/util/wait"
	corev1client "k8s.io/client-go/kubernetes/typed/core/v1"
	"k8s.io/client-go/rest"
	"k8s.io/client-go/tools/leaderelection"
	"k8s.io/client-go/tools/leaderelection/resourcelock"
	"k8s.io/klog/v2"
)

const (
	namespaceWaitInterval              = 100 * time.Millisecond
	defaultNamespaceWaitRequestTimeout = 5 * time.Second
	namespaceWaitLogInterval           = 10 * time.Second
)

type LeaderElectionTimers struct {
	LeaseDuration time.Duration
	RenewDeadline time.Duration
	RetryPeriod   time.Duration
}

type NewRunner func() (func(ctx context.Context, workers int), error)

// RunWithLeaderElection runs the provided runner function with leader election.
// newRunnerFn might be called multiple times, and it should return another
// controller instance's Run method each time.
// RunWithLeaderElection only returns when the context is done, or initial
// leader election fails.
func RunWithLeaderElection(ctx context.Context, config *rest.Config, newRunnerFn NewRunner, timers LeaderElectionTimers) {
	hostname, err := os.Hostname()
	if err != nil {
		klog.Infof("Error parsing hostname: %v", err)
		return
	}
	identity := hostname + "_" + string(uuid.NewUUID())

	logger := klog.FromContext(ctx)
	if config == nil {
		logger.Error(nil, "Cannot start leader election: rest config is nil", "controller", controllerName)
		return
	}
	clientConfig := rest.AddUserAgent(rest.CopyConfig(config), controllerName)
	if clientConfig.Timeout <= 0 {
		clientConfig.Timeout = defaultNamespaceWaitRequestTimeout
	}
	coreClient, err := corev1client.NewForConfig(clientConfig)
	if err != nil {
		logger.Error(err, "Cannot start leader election: failed to create corev1 client", "controller", controllerName)
		return
	}
	if err := waitForNamespace(ctx, coreClient.Namespaces(), metav1.NamespaceSystem); err != nil {
		return
	}

	wait.UntilWithContext(ctx, func(ctx context.Context) {
		callbacks := leaderelection.LeaderCallbacks{
			OnStartedLeading: func(ctx context.Context) {
				var err error
				run, err := newRunnerFn()
				if err != nil {
					klog.Infof("Error creating runner: %v", err)
					return
				}
				run(ctx, 1)
			},
			OnStoppedLeading: func() {
			},
		}

		rl, err := resourcelock.NewFromKubeconfig(
			"leases",
			metav1.NamespaceSystem,
			controllerName,
			resourcelock.ResourceLockConfig{
				Identity: identity,
			},
			config,
			timers.RenewDeadline,
		)
		if err != nil {
			klog.Infof("Error creating resourcelock: %v", err)
			return
		}

		le, err := leaderelection.NewLeaderElector(leaderelection.LeaderElectionConfig{
			Lock:            rl,
			LeaseDuration:   timers.LeaseDuration,
			RenewDeadline:   timers.RenewDeadline,
			RetryPeriod:     timers.RetryPeriod,
			Callbacks:       callbacks,
			Name:            controllerName,
			ReleaseOnCancel: true,
		})
		if err != nil {
			klog.Infof("Error creating leader elector: %v", err)
			return
		}
		le.Run(ctx)
	}, timers.RetryPeriod)
}

// waitForNamespace waits until the named namespace exists or ctx is canceled.
// This avoids triggering leader election's retry backoff on startup if the
// system namespaces controller has not created it yet.
func waitForNamespace(ctx context.Context, client corev1client.NamespaceInterface, namespace string) error {
	logger := klog.FromContext(ctx)
	lastNotFoundLog := time.Now()
	var lastErrLog time.Time
	return wait.PollUntilContextCancel(ctx, namespaceWaitInterval, true, func(ctx context.Context) (bool, error) {
		if err := ctx.Err(); err != nil {
			return false, err
		}
		_, err := client.Get(ctx, namespace, metav1.GetOptions{})
		if err == nil {
			return true, nil
		}
		if err := ctx.Err(); err != nil {
			return false, err
		}
		if apierrors.IsNotFound(err) {
			if time.Since(lastNotFoundLog) >= namespaceWaitLogInterval {
				logger.Info("Still waiting for namespace before starting leader election", "namespace", namespace, "controller", controllerName)
				lastNotFoundLog = time.Now()
			} else {
				logger.V(4).Info("Waiting for namespace before starting leader election", "namespace", namespace)
			}
		} else {
			if lastErrLog.IsZero() || time.Since(lastErrLog) >= namespaceWaitLogInterval {
				logger.Error(err, "Failed to get namespace before starting leader election, will retry", "namespace", namespace, "controller", controllerName)
				lastErrLog = time.Now()
			} else {
				logger.V(4).Info("Failed to get namespace before starting leader election, will retry", "namespace", namespace, "err", err)
			}
		}
		return false, nil
	})
}
