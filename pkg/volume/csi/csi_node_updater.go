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

package csi

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"sync"
	"time"

	v1 "k8s.io/api/storage/v1"
	utilruntime "k8s.io/apimachinery/pkg/util/runtime"
	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/client-go/tools/cache"
	"k8s.io/klog/v2"
	"k8s.io/kubernetes/pkg/volume/csi/nodeinfomanager"
)

// updateWorker is the goroutine that keeps the CSINode entry of one installed CSI driver up to date.
type updateWorker struct {
	wg    sync.WaitGroup
	stop  context.CancelCauseFunc
	dirty chan<- struct{}
}

// csiNodeUpdater watches for changes to CSIDriver objects and manages the lifecycle
// of per-driver goroutines that install a CSI driver into CSINode and periodically update
// CSINodeDriver.Allocatable information based on the NodeAllocatableUpdatePeriodSeconds setting.
type csiNodeUpdater struct {
	// Informer for CSIDriver objects
	driverInformer cache.TypedSharedIndexInformer[*v1.CSIDriver]

	// nim records the node info and the installed driver in the cluster
	nim *nodeinfomanager.NodeInfoManager

	// ctx is the lifetime of the per-driver goroutines.
	ctx context.Context

	// Map of driver names to *updateWorker
	driverUpdaters sync.Map

	// Ensures the updater is only started once
	once sync.Once

	// randN returns a pseudo-random duration in [0, n). Tests pin it.
	randN func(n time.Duration) time.Duration
}

// NewCSINodeUpdater creates a new csiNodeUpdater. All per-driver goroutines are stopped
// when ctx is done.
func NewCSINodeUpdater(ctx context.Context, nim *nodeinfomanager.NodeInfoManager, driverInformer cache.TypedSharedIndexInformer[*v1.CSIDriver]) (*csiNodeUpdater, error) {
	if driverInformer == nil {
		return nil, fmt.Errorf("driverInformer must not be nil")
	}
	return &csiNodeUpdater{
		driverInformer: driverInformer,
		nim:            nim,
		ctx:            ctx,
		driverUpdaters: sync.Map{},
		randN:          rand.N[time.Duration],
	}, nil
}

// Run starts the csiNodeUpdater by registering event handlers.
func (u *csiNodeUpdater) Run() {
	u.once.Do(func() {
		logger := klog.FromContext(u.ctx)
		_, err := u.driverInformer.AddTypedEventHandler(cache.TypedResourceEventHandlerFuncs[*v1.CSIDriver]{
			AddFunc:    func(obj *v1.CSIDriver) { u.onDriverEvent(logger, obj.Name) },
			UpdateFunc: func(oldObj, newObj *v1.CSIDriver) { u.onDriverEvent(logger, newObj.Name) },
			DeleteFunc: func(obj cache.DeletedObject[*v1.CSIDriver]) { u.onDriverEvent(logger, obj.GetName()) },
		}, cache.HandlerOptions{Logger: &logger})
		if err != nil {
			logger.Error(err, "Failed to add event handler for CSI driver informer")
			return
		}
		logger.V(4).Info("csiNodeUpdater initialized successfully")
	})
}

// onDriverEvent wakes up the goroutine of the driver so that it re-reads the CSIDriver object.
// A second event is dropped when the first one is still pending, re-reading once is enough.
func (u *csiNodeUpdater) onDriverEvent(logger klog.Logger, driverName string) {
	logger.V(7).Info("onDriverEvent", "driver", driverName)
	if worker, ok := u.driverUpdaters.Load(driverName); ok {
		worker := worker.(*updateWorker)
		select {
		case worker.dirty <- struct{}{}:
		default: // already dirty
		}
	}
}

// start starts the goroutine of a registered CSI driver, replacing the goroutine of a previous
// registration if there is one.
func (u *csiNodeUpdater) start(driverName string) {
	ctx, stop := context.WithCancelCause(u.ctx)
	// Buffered, so that an event which arrives after the goroutine read the CSIDriver object
	// but before it waits is not lost.
	dirty := make(chan struct{}, 1)
	worker := &updateWorker{
		stop:  stop,
		dirty: dirty,
	}

	prev, loaded := u.driverUpdaters.Swap(driverName, worker)
	if loaded {
		prev := prev.(*updateWorker)
		prev.stop(errors.New("replaced by a new registration"))
		prev.wg.Wait()
	}

	// Start after the previous goroutine returned, so that the two never update the same driver
	// concurrently.
	worker.wg.Go(func() {
		logger := klog.FromContext(ctx).WithValues("driver", driverName)
		u.runWorker(klog.NewContext(ctx, logger), driverName, dirty)
	})
}

// join stops the goroutine of a de-registering CSI driver and waits until it returned, so that
// a node info update in flight cannot add the driver back to CSINode after it was uninstalled.
func (u *csiNodeUpdater) join(driverName string) {
	if prev, loaded := u.driverUpdaters.LoadAndDelete(driverName); loaded {
		prev := prev.(*updateWorker)
		prev.stop(errors.New("driver de-registering"))
		prev.wg.Wait()
	}
}

// runWorker assumes that the informer cache is synced: RegisterPlugin waits for the CSIDriver
// lister before it calls start, which shares the informer cache with driverInformer.
func (u *csiNodeUpdater) runWorker(ctx context.Context, driverName string, dirty <-chan struct{}) {
	var scheduledAt time.Time
	var installBackoff *wait.Backoff
	var install <-chan time.Time

	logger := klog.FromContext(ctx)
	for {
		obj, exist, err := u.driverInformer.GetIndexer().GetByKey(driverName)
		if err != nil {
			utilruntime.HandleErrorWithContext(ctx, err, "get from informer")
			return
		}
		var csiDriver *v1.CSIDriver
		if exist {
			csiDriver = obj.(*v1.CSIDriver)
		}

		driver, ok := csiDrivers.Get(driverName)
		if !ok {
			logger.V(4).Info("Stopping CSI node update worker, CSI driver not registered")
			return
		}

		fromController := nodeInfoFromController(driver.nodeSupportsNodeInfoFromController, csiDriver)
		if fromController != driver.nodeInfoFromController && install == nil {
			// CSIDriver.attachRequired is immutable, so only a new CSIDriver object can
			// change the flow of the driver.
			install = time.After(0)
		}

		now := time.Now()
		period := getNodeAllocatableUpdatePeriod(csiDriver)
		var update <-chan time.Time
		if period > 0 && !driver.nodeInfoFromController {
			// (Re)schedule new nodes or nodes that was scheduled too far away.
			// Uniformly distribute them in the period. This is nice because:
			// - cluster load reaches steady state immediately after kubelet/csi restarts or period decreases.
			// - the expectation of the residual age of a uniformly-phased periodic update is period/2,
			//   so this keeps the expectation between update at period even across restart.
			if scheduledAt.IsZero() || scheduledAt.After(now.Add(period)) {
				scheduledAt = now.Add(u.randN(period))
			}
			update = time.After(scheduledAt.Sub(now))
		} else if !scheduledAt.After(now) {
			scheduledAt = time.Time{} // we no longer update periodically
		}

		select {
		case <-ctx.Done():
			logger.V(4).Info("Stopping CSI node update worker", "cause", context.Cause(ctx))
			return
		case <-update:
			if err := updateCSIDriver(ctx, u.nim, driverName); err != nil {
				logger.Error(err, "Failed to update CSIDriver")
			}
			// Keep the cadence of the ticker this replaced: measure from the scheduled time,
			// not from the time the update returned, so that the update period does not
			// depend on how long it took. The jitter only goes backwards, which keeps the
			// next update inside of the period.
			scheduledAt = scheduledAt.Add(period - u.randN(period/25))
		case <-install:
			if err := syncNodeInfoFromController(ctx, u.nim, driverName, driver, csiDriver); err != nil {
				logger.Error(err, "Failed to switch the node info flow")
				if installBackoff == nil {
					installBackoff = &wait.Backoff{
						Duration: 1 * time.Second,
						Factor:   2,
						Jitter:   0.1,
						Steps:    math.MaxInt32,
						Cap:      5 * time.Minute,
					}
				}
				install = time.After(installBackoff.Step())
				// Retry until we get a success response, so that we ended up in a deterministic state.
				// kubelet don't have a CSINode informer, so we cannot react to its state.
			} else {
				installBackoff = nil
				install = nil
			}
		case <-dirty:
			// continue to re-check period and nodeInfoFromController
		}
	}
}

// getNodeAllocatableUpdatePeriod returns the NodeAllocatableUpdatePeriodSeconds value from the CSIDriver
func getNodeAllocatableUpdatePeriod(driver *v1.CSIDriver) time.Duration {
	if driver == nil || driver.Spec.NodeAllocatableUpdatePeriodSeconds == nil {
		return 0
	}
	return time.Duration(*driver.Spec.NodeAllocatableUpdatePeriodSeconds) * time.Second
}
