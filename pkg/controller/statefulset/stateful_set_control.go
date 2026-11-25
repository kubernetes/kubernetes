/*
Copyright 2016 The Kubernetes Authors.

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

package statefulset

import (
	"context"
	"fmt"
	"slices"
	"sort"
	"sync"
	"sync/atomic"
	"time"

	"k8s.io/klog/v2"
	"k8s.io/utils/lru"

	apps "k8s.io/api/apps/v1"
	v1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	utilerrors "k8s.io/apimachinery/pkg/util/errors"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/kubernetes/pkg/api/legacyscheme"
	"k8s.io/kubernetes/pkg/controller/history"
	"k8s.io/kubernetes/pkg/controller/statefulset/metrics"
	"k8s.io/kubernetes/pkg/features"
)

// Realistic value for maximum in-flight requests when processing in parallel mode.
const MaxBatchSize = 500

// MaxPodsToCreatePerSync is the maximum number of missing Pods a Parallel
// StatefulSet will build and create in a single sync.
const MaxPodsToCreatePerSync = 500

// StatefulSetControl implements the control logic for updating StatefulSets and their children Pods. It is implemented
// as an interface to allow for extensions that provide different semantics. Currently, there is only one implementation.
type StatefulSetControlInterface interface {
	// UpdateStatefulSet implements the control logic for Pod creation, update, and deletion, and
	// persistent volume creation, update, and deletion.
	// If an implementation returns a non-nil error, the invocation will be retried using a rate-limited strategy.
	// Implementors should sink any errors that they do not wish to trigger a retry, and they may feel free to
	// exit exceptionally at any point provided they wish the update to be re-run at a later point in time.
	UpdateStatefulSet(ctx context.Context, set *apps.StatefulSet, pods []*v1.Pod, now time.Time) (*apps.StatefulSetStatus, error)
	// ListRevisions returns a array of the ControllerRevisions that represent the revisions of set. If the returned
	// error is nil, the returns slice of ControllerRevisions is valid.
	ListRevisions(set *apps.StatefulSet) ([]*apps.ControllerRevision, error)
	// AdoptOrphanRevisions adopts any orphaned ControllerRevisions that match set's Selector. If all adoptions are
	// successful the returned error is nil.
	AdoptOrphanRevisions(set *apps.StatefulSet, revisions []*apps.ControllerRevision) error
}

// NewDefaultStatefulSetControl returns a new instance of the default implementation StatefulSetControlInterface that
// implements the documented semantics for StatefulSets. podControl is the PodControlInterface used to create, update,
// and delete Pods and to create PersistentVolumeClaims. statusUpdater is the StatefulSetStatusUpdaterInterface used
// to update the status of StatefulSets. You should use an instance returned from NewRealStatefulPodControl() for any
// scenario other than testing.
func NewDefaultStatefulSetControl(
	podControl *StatefulPodControl,
	statusUpdater StatefulSetStatusUpdaterInterface,
	controllerHistory history.Interface) StatefulSetControlInterface {
	return &defaultStatefulSetControl{podControl, statusUpdater, controllerHistory, lru.New(maxRevisionEqualityCacheEntries)}
}

type defaultStatefulSetControl struct {
	podControl        *StatefulPodControl
	statusUpdater     StatefulSetStatusUpdaterInterface
	controllerHistory history.Interface

	revisionEqualityCache *lru.Cache
}

// UpdateStatefulSet executes the core logic loop for a stateful set, applying the predictable and
// consistent monotonic update strategy by default - scale up proceeds in ordinal order, no new pod
// is created while any pod is unhealthy, and pods are terminated in descending order. The burst
// strategy allows these constraints to be relaxed - pods will be created and deleted eagerly and
// in no particular order. Clients using the burst strategy should be careful to ensure they
// understand the consistency implications of having unpredictable numbers of pods available.
func (ssc *defaultStatefulSetControl) UpdateStatefulSet(ctx context.Context, set *apps.StatefulSet, pods []*v1.Pod, now time.Time) (*apps.StatefulSetStatus, error) {
	set = set.DeepCopy() // set is modified when a new revision is created in performUpdate. Make a copy now to avoid mutation errors.

	// list all revisions and sort them
	revisions, err := ssc.ListRevisions(set)
	if err != nil {
		return nil, err
	}
	history.SortControllerRevisions(revisions)

	currentRevision, updateRevision, status, err := ssc.performUpdate(ctx, set, pods, revisions, now)
	if err != nil {
		errs := []error{err}
		if agg, ok := err.(utilerrors.Aggregate); ok {
			errs = agg.Errors()
		}
		return nil, utilerrors.NewAggregate(append(errs, ssc.truncateHistory(set, pods, revisions, currentRevision, updateRevision)))
	}

	// maintain the set's revision history limit
	return status, ssc.truncateHistory(set, pods, revisions, currentRevision, updateRevision)
}

func (ssc *defaultStatefulSetControl) performUpdate(
	ctx context.Context, set *apps.StatefulSet, pods []*v1.Pod, revisions []*apps.ControllerRevision, now time.Time) (*apps.ControllerRevision, *apps.ControllerRevision, *apps.StatefulSetStatus, error) {
	var currentStatus *apps.StatefulSetStatus
	logger := klog.FromContext(ctx)
	// get the current, and update revisions
	currentRevision, updateRevision, collisionCount, err := ssc.getStatefulSetRevisions(set, revisions)
	if err != nil {
		return currentRevision, updateRevision, currentStatus, err
	}

	// perform the main update function and get the status
	currentStatus, err = ssc.updateStatefulSet(ctx, set, currentRevision, updateRevision, collisionCount, pods, now)
	if err != nil && currentStatus == nil {
		return currentRevision, updateRevision, nil, err
	}

	// make sure to update the latest status even if there is an error with non-nil currentStatus
	statusErr := ssc.updateStatefulSetStatus(ctx, set, currentStatus)
	if statusErr == nil {
		logger.V(4).Info("Updated status", "statefulSet", klog.KObj(set),
			"replicas", currentStatus.Replicas,
			"readyReplicas", currentStatus.ReadyReplicas,
			"currentReplicas", currentStatus.CurrentReplicas,
			"updatedReplicas", currentStatus.UpdatedReplicas)
	}

	switch {
	case err != nil && statusErr != nil:
		logger.Error(statusErr, "Could not update status", "statefulSet", klog.KObj(set))
		return currentRevision, updateRevision, currentStatus, err
	case err != nil:
		return currentRevision, updateRevision, currentStatus, err
	case statusErr != nil:
		return currentRevision, updateRevision, currentStatus, statusErr
	}

	logger.V(4).Info("StatefulSet revisions", "statefulSet", klog.KObj(set),
		"currentRevision", currentStatus.CurrentRevision,
		"updateRevision", currentStatus.UpdateRevision)

	return currentRevision, updateRevision, currentStatus, nil
}

func (ssc *defaultStatefulSetControl) ListRevisions(set *apps.StatefulSet) ([]*apps.ControllerRevision, error) {
	selector, err := metav1.LabelSelectorAsSelector(set.Spec.Selector)
	if err != nil {
		return nil, err
	}
	return ssc.controllerHistory.ListControllerRevisions(set, controllerKind, selector)
}

func (ssc *defaultStatefulSetControl) AdoptOrphanRevisions(
	set *apps.StatefulSet,
	revisions []*apps.ControllerRevision) error {
	for i := range revisions {
		adopted, err := ssc.controllerHistory.AdoptControllerRevision(set, controllerKind, revisions[i])
		if err != nil {
			return err
		}
		revisions[i] = adopted
	}
	return nil
}

// truncateHistory truncates any non-live ControllerRevisions in revisions from set's history. The UpdateRevision and
// CurrentRevision in set's Status are considered to be live. Any revisions associated with the Pods in pods are also
// considered to be live. Non-live revisions are deleted, starting with the revision with the lowest Revision, until
// only RevisionHistoryLimit revisions remain. If the returned error is nil the operation was successful. This method
// expects that revisions is sorted when supplied.
func (ssc *defaultStatefulSetControl) truncateHistory(
	set *apps.StatefulSet,
	pods []*v1.Pod,
	revisions []*apps.ControllerRevision,
	current *apps.ControllerRevision,
	update *apps.ControllerRevision) error {
	history := make([]*apps.ControllerRevision, 0, len(revisions))
	// mark all live revisions
	live := map[string]bool{}
	if current != nil {
		live[current.Name] = true
	}
	if update != nil {
		live[update.Name] = true
	}
	for i := range pods {
		live[getPodRevision(pods[i])] = true
	}
	// collect live revisions and historic revisions
	for i := range revisions {
		if !live[revisions[i].Name] {
			history = append(history, revisions[i])
		}
	}
	historyLen := len(history)
	historyLimit := int(*set.Spec.RevisionHistoryLimit)
	if historyLimit < 0 || historyLen <= historyLimit {
		return nil
	}
	// delete any non-live history to maintain the revision limit.
	history = history[:(historyLen - historyLimit)]
	for i := 0; i < len(history); i++ {
		if err := ssc.controllerHistory.DeleteControllerRevision(history[i]); err != nil {
			return err
		}
	}
	return nil
}

// maxRevisionEqualityCacheEntries is the size of the memory cache for equal set/controllerrevisions.
// Allowing up to 10,000 entries takes ~1MB. Each entry consumes up to ~111 bytes:
// - 40 bytes for the cache key (revisionEqualityKey{})
// - 16 for the cache value (interface{} --> struct{}{})
// - 36 bytes for the setUID string
// - 19 bytes for the revisionResourceVersion string
const maxRevisionEqualityCacheEntries = 10_000

// revisionEqualityKey is the cache key for remembering a particular revision RV
// is equal to the revision that results from a particular set UID at a particular set generation.
type revisionEqualityKey struct {
	setUID                  types.UID
	setGeneration           int64
	revisionResourceVersion string
}

// setMatchesLatestExistingRevision returns true if the set/proposedRevision already matches what would be produced from restoring latestExistingRevision.
func setMatchesLatestExistingRevision(set *apps.StatefulSet, proposedRevision *apps.ControllerRevision, latestExistingRevision *apps.ControllerRevision, memory *lru.Cache) bool {
	if !utilfeature.DefaultFeatureGate.Enabled(features.StatefulSetSemanticRevisionComparison) {
		return false
	}
	equalityCacheKey := revisionEqualityKey{setUID: set.UID, setGeneration: set.Generation, revisionResourceVersion: latestExistingRevision.ResourceVersion}
	if _, ok := memory.Get(equalityCacheKey); ok {
		return true
	}
	// see if reverting to the latest existing revision would produce the same thing as proposedRevision
	latestSet, err := ApplyRevision(set, latestExistingRevision)
	if err != nil {
		return false
	}
	legacyscheme.Scheme.Default(latestSet)
	reconstructedLatestRevision, err := newRevision(latestSet, -1, nil)
	if err != nil {
		return false
	}
	// if they match, cache this combination of set(uid,generation)+revision(resourceVersion) to minimize expensive comparisons in steady state
	if history.EqualRevision(proposedRevision, reconstructedLatestRevision) {
		memory.Add(equalityCacheKey, struct{}{})
		return true
	}
	return false
}

// getStatefulSetRevisions returns the current and update ControllerRevisions for set. It also
// returns a collision count that records the number of name collisions set saw when creating
// new ControllerRevisions. This count is incremented on every name collision and is used in
// building the ControllerRevision names for name collision avoidance. This method may create
// a new revision, or modify the Revision of an existing revision if an update to set is detected.
// This method expects that revisions is sorted when supplied.
func (ssc *defaultStatefulSetControl) getStatefulSetRevisions(
	set *apps.StatefulSet,
	revisions []*apps.ControllerRevision) (*apps.ControllerRevision, *apps.ControllerRevision, int32, error) {
	var currentRevision, updateRevision *apps.ControllerRevision

	revisionCount := len(revisions)
	history.SortControllerRevisions(revisions)

	// Use a local copy of set.Status.CollisionCount to avoid modifying set.Status directly.
	// This copy is returned so the value gets carried over to set.Status in updateStatefulSet.
	var collisionCount int32
	if set.Status.CollisionCount != nil {
		collisionCount = *set.Status.CollisionCount
	}

	// create a new revision from the current set
	updateRevision, err := newRevision(set, nextRevision(revisions), &collisionCount)
	if err != nil {
		return nil, nil, collisionCount, err
	}

	// find any equivalent revisions
	equalRevisions := history.FindEqualRevisions(revisions, updateRevision)
	equalCount := len(equalRevisions)

	if equalCount > 0 && history.EqualRevision(revisions[revisionCount-1], equalRevisions[equalCount-1]) {
		// if the equivalent revision is immediately prior the update revision has not changed
		updateRevision = revisions[revisionCount-1]
	} else if equalCount > 0 {
		// if the equivalent revision is not immediately prior we will roll back by incrementing the
		// Revision of the equivalent revision
		updateRevision, err = ssc.controllerHistory.UpdateControllerRevision(
			equalRevisions[equalCount-1],
			updateRevision.Revision)
		if err != nil {
			return nil, nil, collisionCount, err
		}
	} else if revisionCount > 0 && setMatchesLatestExistingRevision(set, updateRevision, revisions[revisionCount-1], ssc.revisionEqualityCache) {
		// the update revision has not changed
		updateRevision = revisions[revisionCount-1]
	} else {
		//if there is no equivalent revision we create a new one
		updateRevision, err = ssc.controllerHistory.CreateControllerRevision(set, updateRevision, &collisionCount)
		if err != nil {
			return nil, nil, collisionCount, err
		}
	}

	// attempt to find the revision that corresponds to the current revision
	for i := range revisions {
		if revisions[i].Name == set.Status.CurrentRevision {
			currentRevision = revisions[i]
			break
		}
	}

	// if the current revision is nil we initialize the history by setting it to the update revision
	if currentRevision == nil {
		currentRevision = updateRevision
	}

	return currentRevision, updateRevision, collisionCount, nil
}

func slowStartBatch(initialBatchSize int, remaining int, fn func(int) (bool, error)) (int, error) {
	successes := 0
	j := 0
	for batchSize := min(remaining, initialBatchSize); batchSize > 0; batchSize = min(min(2*batchSize, remaining), MaxBatchSize) {
		errCh := make(chan error, batchSize)
		var wg sync.WaitGroup
		wg.Add(batchSize)
		for i := 0; i < batchSize; i++ {
			go func(k int) {
				defer wg.Done()
				// Ignore the first parameter - relevant for monotonic only.
				if _, err := fn(k); err != nil {
					errCh <- err
				}
			}(j)
			j++
		}
		wg.Wait()
		successes += batchSize - len(errCh)
		close(errCh)
		if len(errCh) > 0 {
			errs := make([]error, 0)
			for err := range errCh {
				errs = append(errs, err)
			}
			return successes, utilerrors.NewAggregate(errs)
		}
		remaining -= batchSize
	}
	return successes, nil
}

type replicaStatus struct {
	replicas          int32
	readyReplicas     int32
	availableReplicas int32
	currentReplicas   int32
	updatedReplicas   int32
}

func computeReplicaStatus(pods []*v1.Pod, minReadySeconds int32, currentRevision, updateRevision *apps.ControllerRevision, now time.Time) replicaStatus {
	status := replicaStatus{}
	for _, pod := range pods {
		if isCreated(pod) {
			status.replicas++
		}

		// count the number of running and ready replicas
		if isRunningAndReady(pod) {
			status.readyReplicas++
			// count the number of running and available replicas
			if isRunningAndAvailable(pod, minReadySeconds, now) {
				status.availableReplicas++
			}

		}

		// count the number of current and update replicas
		if isCreated(pod) && !isTerminating(pod) {
			revision := getPodRevision(pod)
			if revision == currentRevision.Name {
				status.currentReplicas++
			}
			if revision == updateRevision.Name {
				status.updatedReplicas++
			}
		}
	}
	return status
}

func updateStatus(status *apps.StatefulSetStatus, minReadySeconds int32, currentRevision, updateRevision *apps.ControllerRevision, now time.Time, podLists ...[]*v1.Pod) {
	status.Replicas = 0
	status.ReadyReplicas = 0
	status.AvailableReplicas = 0
	status.CurrentReplicas = 0
	status.UpdatedReplicas = 0
	for _, list := range podLists {
		replicaStatus := computeReplicaStatus(list, minReadySeconds, currentRevision, updateRevision, now)
		status.Replicas += replicaStatus.replicas
		status.ReadyReplicas += replicaStatus.readyReplicas
		status.AvailableReplicas += replicaStatus.availableReplicas
		status.CurrentReplicas += replicaStatus.currentReplicas
		status.UpdatedReplicas += replicaStatus.updatedReplicas
	}
}

func (ssc *defaultStatefulSetControl) processReplica(ctx context.Context, set *apps.StatefulSet, updateSet *apps.StatefulSet, monotonic bool, replicas []*v1.Pod, i int, now time.Time) (bool, error) {
	logger := klog.FromContext(ctx)

	// Note that pods with phase Succeeded will also trigger this event. This is
	// because final pod phase of evicted or otherwise forcibly stopped pods
	// (e.g. terminated on node reboot) is determined by the exit code of the
	// container, not by the reason for pod termination. We should restart the pod
	// regardless of the exit code.
	if isTerminalPhase(replicas[i]) {
		if replicas[i].DeletionTimestamp == nil {
			if err := ssc.podControl.DeleteStatefulPod(set, replicas[i]); err != nil {
				return true, err
			}
		}
		// New pod should be generated on the next sync after the current pod is removed from etcd.
		return true, nil
	}
	// If we find a Pod that has not been created we create the Pod
	if !isCreated(replicas[i]) {
		if isStale, err := ssc.podControl.PodClaimIsStale(set, replicas[i]); err != nil {
			return true, err
		} else if isStale {
			// If a pod has a stale PVC, no more work can be done this round.
			return true, err
		}
		if err := ssc.podControl.CreateStatefulPod(ctx, set, replicas[i]); err != nil {
			return true, err
		}
		if monotonic {
			// if the set does not allow bursting, return immediately
			return true, nil
		}
	}

	// If the Pod is in pending state then trigger PVC creation to create missing PVCs
	if isPending(replicas[i]) {
		logger.V(4).Info(
			"StatefulSet is triggering PVC creation for pending Pod",
			"statefulSet", klog.KObj(set), "pod", klog.KObj(replicas[i]))
		if err := ssc.podControl.createMissingPersistentVolumeClaims(ctx, set, replicas[i]); err != nil {
			return true, err
		}
	}

	// If we find a Pod that is currently terminating, we must wait until graceful deletion
	// completes before we continue to make progress.
	if isTerminating(replicas[i]) && monotonic {
		logger.V(4).Info("StatefulSet is waiting for Pod to Terminate",
			"statefulSet", klog.KObj(set), "pod", klog.KObj(replicas[i]))
		return true, nil
	}

	// If we have a Pod that has been created but is not running and ready we can not make progress.
	// We must ensure that all for each Pod, when we create it, all of its predecessors, with respect to its
	// ordinal, are Running and Ready.
	if !isRunningAndReady(replicas[i]) && monotonic {
		logger.V(4).Info("StatefulSet is waiting for Pod to be Running and Ready",
			"statefulSet", klog.KObj(set), "pod", klog.KObj(replicas[i]))
		return true, nil
	}

	// If we have a Pod that has been created but is not available we can not make progress.
	// We must ensure that all for each Pod, when we create it, all of its predecessors, with respect to its
	// ordinal, are Available.
	if !isRunningAndAvailable(replicas[i], set.Spec.MinReadySeconds, now) && monotonic {
		logger.V(4).Info("StatefulSet is waiting for Pod to be Available",
			"statefulSet", klog.KObj(set), "pod", klog.KObj(replicas[i]))
		return true, nil
	}

	// Enforce the StatefulSet invariants
	retentionMatch, err := ssc.podControl.ClaimsMatchRetentionPolicy(ctx, updateSet, replicas[i])
	// An error is expected if the pod is not yet fully updated, and so return is treated as matching.
	if err != nil {
		retentionMatch = true
	}

	if identityMatches(set, replicas[i]) && storageMatches(set, replicas[i]) && retentionMatch {
		return false, nil
	}

	// Make a deep copy so we don't mutate the shared cache
	replica := replicas[i].DeepCopy()
	if err := ssc.podControl.UpdateStatefulPod(ctx, updateSet, replica); err != nil {
		return true, err
	}

	return false, nil
}

func (ssc *defaultStatefulSetControl) processCondemned(ctx context.Context, set *apps.StatefulSet, firstUnhealthyPod *v1.Pod, monotonic bool, condemned []*v1.Pod, i int, now time.Time) (bool, error) {
	logger := klog.FromContext(ctx)
	if isTerminating(condemned[i]) {
		// if we are in monotonic mode, block and wait for terminating pods to expire
		if monotonic {
			logger.V(4).Info("StatefulSet is waiting for Pod to Terminate prior to scale down",
				"statefulSet", klog.KObj(set), "pod", klog.KObj(condemned[i]))
			return true, nil
		}
		return false, nil
	}
	// if we are in monotonic mode and the condemned target is not the first unhealthy Pod block
	if !isRunningAndReady(condemned[i]) && monotonic && condemned[i] != firstUnhealthyPod {
		logger.V(4).Info("StatefulSet is waiting for Pod to be Running and Ready prior to scale down",
			"statefulSet", klog.KObj(set), "pod", klog.KObj(firstUnhealthyPod))
		return true, nil
	}
	// if we are in monotonic mode and the condemned target is not the first unhealthy Pod, block.
	if !isRunningAndAvailable(condemned[i], set.Spec.MinReadySeconds, now) && monotonic && condemned[i] != firstUnhealthyPod {
		logger.V(4).Info("StatefulSet is waiting for Pod to be Available prior to scale down",
			"statefulSet", klog.KObj(set), "pod", klog.KObj(firstUnhealthyPod))
		return true, nil
	}

	logger.V(2).Info("Pod of StatefulSet is terminating for scale down",
		"statefulSet", klog.KObj(set), "pod", klog.KObj(condemned[i]))
	return true, ssc.podControl.DeleteStatefulPod(set, condemned[i])
}

// processCondemnedPods fixes retention-policy claims and processes Pods
// whose ordinals are outside the desired replica range.
func (ssc *defaultStatefulSetControl) processCondemnedPods(
	ctx context.Context,
	set *apps.StatefulSet,
	updateSet *apps.StatefulSet,
	firstUnavailablePod *v1.Pod,
	monotonic bool,
	condemned []*v1.Pod,
	now time.Time,
) (bool, error) {
	fixPodClaim := func(i int) (bool, error) {
		matchPolicy, err := ssc.podControl.ClaimsMatchRetentionPolicy(ctx, updateSet, condemned[i])
		if err != nil {
			return true, err
		}

		if !matchPolicy {
			if err := ssc.podControl.UpdatePodClaimForRetentionPolicy(ctx, updateSet, condemned[i]); err != nil {
				return true, err
			}
		}

		return false, nil
	}

	if shouldExit, err := runForAll(condemned, fixPodClaim, monotonic); shouldExit || err != nil {
		return shouldExit, err
	}

	processCondemnedFn := func(i int) (bool, error) {
		return ssc.processCondemned(
			ctx,
			set,
			firstUnavailablePod,
			monotonic,
			condemned,
			i,
			now,
		)
	}

	return runForAll(condemned, processCondemnedFn, monotonic)
}

func maxReplicasToCreatePerSync(monotonic bool) int {
	if monotonic {
		return 1
	}
	return MaxPodsToCreatePerSync
}

// partitionReplicas splits pods into the replicas and condemned slices used by
// updateStatefulSet.
//
// replicas holds, in ascending ordinal order, every Pod whose ordinal is in
// [start, end], plus a newly built Pod for each of the lowest missing ordinals,
// up to maxCreate of them. Missing ordinals beyond that limit are not built;
// their count is returned as pendingReplicas. When pendingReplicas is 0,
// replicas is dense: len(replicas) == set.Spec.Replicas and replicas[i] has
// ordinal getStartOrdinal(set)+i.
//
// condemned holds every Pod with a valid ordinal outside [start, end], in no
// particular order. Pods whose ordinal cannot be parsed are ignored.
func partitionReplicas(
	set, currentSet, updateSet *apps.StatefulSet,
	currentRevision, updateRevision *apps.ControllerRevision,
	pods []*v1.Pod,
	maxCreate int,
) (replicas, condemned []*v1.Pod, pendingReplicas int) {
	start, end := getStartOrdinal(set), getEndOrdinal(set)
	replicaCount := int(*set.Spec.Replicas)
	condemned = make([]*v1.Pod, 0, len(pods))
	newPod := func(ord int) *v1.Pod {
		return newVersionedStatefulSetPod(currentSet, updateSet, currentRevision.Name, updateRevision.Name, ord)
	}

	// Fast path when replicaCount is already bounded by len(pods)+maxCreate:
	// index directly by ordinal to avoid a map allocation and sort on steady-state syncs.
	if replicaCount-len(pods) <= maxCreate {
		replicas = make([]*v1.Pod, replicaCount)
		existingCount := 0
		for _, pod := range pods {
			ord := getOrdinal(pod)
			if ord >= start && ord <= end {
				if replicas[ord-start] == nil {
					existingCount++
				}
				replicas[ord-start] = pod
			} else if ord >= 0 {
				condemned = append(condemned, pod)
			}
		}

		missing := replicaCount - existingCount
		created := 0
		for idx := 0; idx < replicaCount && created < maxCreate; idx++ {
			if replicas[idx] == nil {
				replicas[idx] = newPod(start + idx)
				created++
			}
		}
		if pending := missing - created; pending > 0 {
			// Condemned or unparsable Pods can make len(pods) large enough to
			// enter the fast path even when missing > maxCreate.
			n := 0
			for _, pod := range replicas {
				if pod != nil {
					replicas[n] = pod
					n++
				}
			}
			return replicas[:n], condemned, pending
		}
		return replicas, condemned, 0
	}

	existing := make(map[int]*v1.Pod, len(pods))
	for _, pod := range pods {
		ord := getOrdinal(pod)
		if ord >= start && ord <= end {
			existing[ord] = pod
		} else if ord >= 0 {
			condemned = append(condemned, pod)
		}
	}
	existingOrdinals := make([]int, 0, len(existing))
	for ord := range existing {
		existingOrdinals = append(existingOrdinals, ord)
	}
	sort.Ints(existingOrdinals)

	missing := replicaCount - len(existing)
	toCreate := min(missing, maxCreate)
	replicas = make([]*v1.Pod, 0, len(existing)+toCreate)

	// Merge existing Pods with the lowest missing ordinals. Gaps are walked only
	// while create budget remains, keeping work bounded by len(pods)+maxCreate.
	created := 0
	next := start
	for _, ord := range existingOrdinals {
		for ; next < ord && created < toCreate; next++ {
			replicas = append(replicas, newPod(next))
			created++
		}
		replicas = append(replicas, existing[ord])
		next = ord + 1
	}
	for ; next <= end && created < toCreate; next++ {
		replicas = append(replicas, newPod(next))
		created++
	}

	return replicas, condemned, missing - created
}

func runForAll(pods []*v1.Pod, fn func(i int) (bool, error), monotonic bool) (bool, error) {
	if monotonic {
		for i := range pods {
			if shouldExit, err := fn(i); shouldExit || err != nil {
				return true, err
			}
		}
	} else {
		if _, err := slowStartBatch(1, len(pods), fn); err != nil {
			return true, err
		}
	}
	return false, nil
}

// updateStatefulSet performs the update function for a StatefulSet. This method creates, updates, and deletes Pods in
// the set in order to conform the system to the target state for the set. The target state always contains
// set.Spec.Replicas Pods with a Ready Condition. If the UpdateStrategy.Type for the set is
// RollingUpdateStatefulSetStrategyType then all Pods in the set must be at set.Status.CurrentRevision.
// If the UpdateStrategy.Type for the set is OnDeleteStatefulSetStrategyType, the target state implies nothing about
// the revisions of Pods in the set. If the UpdateStrategy.Type for the set is PartitionStatefulSetStrategyType, then
// all Pods with ordinal less than UpdateStrategy.Partition.Ordinal must be at Status.CurrentRevision and all other
// Pods must be at Status.UpdateRevision. If the returned error is nil, the returned StatefulSetStatus is valid and the
// update must be recorded. If the error is not nil, the method should be retried until successful.
func (ssc *defaultStatefulSetControl) updateStatefulSet(ctx context.Context, set *apps.StatefulSet, currentRevision *apps.ControllerRevision, updateRevision *apps.ControllerRevision, collisionCount int32, pods []*v1.Pod, now time.Time) (*apps.StatefulSetStatus, error) {
	logger := klog.FromContext(ctx)
	// get the current and update revisions of the set.
	currentSet, err := ApplyRevision(set, currentRevision)
	if err != nil {
		return nil, err
	}
	updateSet, err := ApplyRevision(set, updateRevision)
	if err != nil {
		return nil, err
	}

	// emit a warning and return if Recreate strategy is used and the feature gate is off
	if set.Spec.UpdateStrategy.Type == apps.RecreateStatefulSetStrategyType && !utilfeature.DefaultFeatureGate.Enabled(features.StatefulSetRecreateStrategy) {
		errMsg := fmt.Errorf("statefulset %s/%s uses Recreate strategy but feature gate %s is disabled", set.Namespace, set.Name, features.StatefulSetRecreateStrategy)
		ssc.podControl.recorder.Event(set, v1.EventTypeWarning, "UnknownStrategy", errMsg.Error())
		return nil, errMsg
	}

	// set the generation, and revisions in the returned status
	status := apps.StatefulSetStatus{}
	status.ObservedGeneration = set.Generation
	status.CurrentRevision = currentRevision.Name
	status.UpdateRevision = updateRevision.Name
	status.CollisionCount = new(int32)
	*status.CollisionCount = collisionCount

	status.Conditions = append(status.Conditions, set.Status.Conditions...)

	updateStatus(&status, set.Spec.MinReadySeconds, currentRevision, updateRevision, now, pods)

	monotonic := !allowsBurst(set)

	// Build only the missing ordinals that can be created in this sync so work
	// and memory stay bounded by len(pods) plus the per-sync create limit.
	replicas, condemned, pendingReplicas := partitionReplicas(set, currentSet, updateSet, currentRevision, updateRevision, pods, maxReplicasToCreatePerSync(monotonic))
	unavailable := 0
	var firstUnavailablePod *v1.Pod

	// sort the condemned Pods by their ordinals
	sort.Sort(descendingOrdinal(condemned))

	// find the first unhealthy Pod
	for i := range replicas {
		if isUnavailable(replicas[i], set.Spec.MinReadySeconds, now) {
			unavailable++
			if firstUnavailablePod == nil {
				firstUnavailablePod = replicas[i]
			}
		}
	}
	unavailable += pendingReplicas

	// or the first unhealthy condemned Pod (condemned are sorted in descending order for ease of use)
	for i := len(condemned) - 1; i >= 0; i-- {
		if isUnavailable(condemned[i], set.Spec.MinReadySeconds, now) {
			unavailable++
			if firstUnavailablePod == nil {
				firstUnavailablePod = condemned[i]
			}
		}
	}

	if unavailable > 0 {
		logger.V(4).Info("StatefulSet has unavailable Pods", "statefulSet", klog.KObj(set), "unavailableReplicas", unavailable, "pod", klog.KObj(firstUnavailablePod))
	}

	// If the StatefulSet is being deleted, don't do anything other than updating
	// status.
	if set.DeletionTimestamp != nil {
		return &status, nil
	}

	if set.Spec.UpdateStrategy.Type == apps.RecreateStatefulSetStrategyType {
		if !utilfeature.DefaultFeatureGate.Enabled(features.StatefulSetRecreateStrategy) {
			errMsg := fmt.Errorf("statefulset %s/%s uses Recreate strategy but feature gate %s is disabled", set.Namespace, set.Name, features.StatefulSetRecreateStrategy)
			ssc.podControl.recorder.Event(set, v1.EventTypeWarning, "UnknownStrategy", errMsg.Error())
			return &status, errMsg
		}

		allOldPodsTerminated, err := ssc.recreateDeleteAndWait(ctx, set, updateRevision, replicas, condemned, &status)
		if err != nil {
			updateStatus(&status, set.Spec.MinReadySeconds, currentRevision, updateRevision, now, replicas, condemned)
			return &status, err
		}
		// Return if any pod with old revision has not been completely terminated
		if !allOldPodsTerminated {
			updateStatus(&status, set.Spec.MinReadySeconds, currentRevision, updateRevision, now, replicas, condemned)
			return &status, nil
		}
		if currentRevision.Name != updateRevision.Name {
			setProgressingCondition(&status, v1.ConditionTrue, RecreateInProgressReason, "Waiting for new-revision pods to be created")
		}
	}

	// Parallel Pod management does not require ordered processing. Process
	// condemned Pods first so scale down can release resources before the
	// controller attempts to create missing Pods in the desired ordinal range.

	processCondemnedPodsFn := func() (bool, error) {
		return ssc.processCondemnedPods(
			ctx,
			set,
			updateSet,
			firstUnavailablePod,
			monotonic,
			condemned,
			now,
		)
	}

	if !monotonic {
		if shouldExit, err := processCondemnedPodsFn(); shouldExit || err != nil {
			updateStatus(&status, set.Spec.MinReadySeconds, currentRevision, updateRevision, now, replicas, condemned)
			return &status, err
		}
	}

	// Process each living replica. Exit if we run into an error or something
	// blocking in monotonic mode.
	processReplicaFn := func(i int) (bool, error) {
		return ssc.processReplica(ctx, set, updateSet, monotonic, replicas, i, now)
	}
	if shouldExit, err := runForAll(replicas, processReplicaFn, monotonic); shouldExit || err != nil {
		updateStatus(&status, set.Spec.MinReadySeconds, currentRevision, updateRevision, now, replicas, condemned)
		return &status, err
	}

	// Missing ordinals remain beyond the per-sync creation limit. Return now so
	// rolling-update logic only runs once replicas is dense and every ordinal in
	// range is accounted for; informer events for the newly created Pods will
	// requeue the StatefulSet.
	if pendingReplicas > 0 {
		logger.V(4).Info("StatefulSet has Pods remaining to be created", "statefulSet", klog.KObj(set), "pendingReplicas", pendingReplicas)
		updateStatus(&status, set.Spec.MinReadySeconds, currentRevision, updateRevision, now, replicas, condemned)
		return &status, nil
	}

	// Preserve the existing processing order for OrderedReady StatefulSets.
	if monotonic {
		// We will wait for all predecessors to be Running and Available prior to attempting a deletion.
		// We will terminate Pods in a monotonically decreasing order.
		// Note that we do not resurrect Pods in this interval. Also note that scaling will take precedence over
		// updates.
		if shouldExit, err := processCondemnedPodsFn(); shouldExit || err != nil {
			updateStatus(&status, set.Spec.MinReadySeconds, currentRevision, updateRevision, now, replicas, condemned)
			return &status, err
		}
	}

	updateStatus(&status, set.Spec.MinReadySeconds, currentRevision, updateRevision, now, replicas, condemned)

	// for the OnDelete or Recreate strategy we short circuit.
	if set.Spec.UpdateStrategy.Type == apps.OnDeleteStatefulSetStrategyType || set.Spec.UpdateStrategy.Type == apps.RecreateStatefulSetStrategyType {
		return &status, nil
	}

	if utilfeature.DefaultFeatureGate.Enabled(features.MaxUnavailableStatefulSet) {
		return updateStatefulSetAfterInvariantEstablished(ctx,
			ssc,
			set,
			replicas,
			updateRevision,
			status,
			now,
		)
	}

	// we compute the minimum ordinal of the target sequence for a destructive update based on the strategy.
	updateMin := 0
	if set.Spec.UpdateStrategy.RollingUpdate != nil {
		updateMin = int(*set.Spec.UpdateStrategy.RollingUpdate.Partition)
	}
	// we terminate the Pod with the largest ordinal that does not match the update revision.
	for target := len(replicas) - 1; target >= updateMin; target-- {

		// delete the Pod if it is not already terminating and does not match the update revision.
		if getPodRevision(replicas[target]) != updateRevision.Name && !isTerminating(replicas[target]) {
			logger.V(2).Info("Pod of StatefulSet is terminating for update",
				"statefulSet", klog.KObj(set), "pod", klog.KObj(replicas[target]))
			if err := ssc.podControl.DeleteStatefulPod(set, replicas[target]); err != nil {
				return &status, err
			}
			status.CurrentReplicas--
			return &status, err
		}

		if isUnavailable(replicas[target], set.Spec.MinReadySeconds, now) {
			logger.V(4).Info("StatefulSet is waiting for Pod to update",
				"statefulSet", klog.KObj(set), "pod", klog.KObj(replicas[target]))
			return &status, nil
		}

	}
	return &status, nil
}

// recreateDeleteAndWait handles the first two phases of the Recreate update strategy:
//  1. NeedsDeletion: Delete all created, non-terminating pods not on the update revision.
//  2. WaitingTermination: Wait for all old-revision pods to be fully removed.
//
// Returns true when all old-revision pods are gone and creation can proceed
// via the shared reconcile loop. Returns false when deletion or termination
// is still in progress.
func (ssc *defaultStatefulSetControl) recreateDeleteAndWait(ctx context.Context, set *apps.StatefulSet, updateRevision *apps.ControllerRevision, replicas, condemned []*v1.Pod, status *apps.StatefulSetStatus) (bool, error) {
	logger := klog.FromContext(ctx)

	allPods := slices.Concat(replicas, condemned)

	var recreateInProgress atomic.Bool
	// process pods in non monotonic mode
	processRecreateFn := func(i int) (bool, error) {
		if allPods[i] == nil || !isCreated(allPods[i]) {
			return false, nil
		}
		if getPodRevision(allPods[i]) != updateRevision.Name {
			// as long as there are pods still with old updateRevision then recreate has not yet completed
			recreateInProgress.Store(true)

			if isTerminating(allPods[i]) {
				return false, nil
			}
			logger.V(4).Info("Recreate: deleting old revision pod", "statefulSet", klog.KObj(set), "pod", klog.KObj(allPods[i]))
			if err := ssc.podControl.DeleteStatefulPod(set, allPods[i]); err != nil {
				if !apierrors.IsNotFound(err) {
					return false, err
				}
			}
		}
		return true, nil
	}

	if _, err := runForAll(allPods, processRecreateFn, false); err != nil {
		return false, err
	}

	if recreateInProgress.Load() {
		setProgressingCondition(status, v1.ConditionTrue, RecreateInProgressReason, "Deleting old revision pods")
		return false, nil
	}

	return true, nil
}

func updateStatefulSetAfterInvariantEstablished(ctx context.Context, ssc *defaultStatefulSetControl, set *apps.StatefulSet, replicas []*v1.Pod, updateRevision *apps.ControllerRevision, status apps.StatefulSetStatus, now time.Time) (*apps.StatefulSetStatus, error) {

	logger := klog.FromContext(ctx)
	replicaCount := int(*set.Spec.Replicas)
	podManagementPolicy := string(set.Spec.PodManagementPolicy)
	// we compute the minimum ordinal of the target sequence for a destructive update based on the strategy.
	updateMin := 0
	maxUnavailable := 1
	if set.Spec.UpdateStrategy.RollingUpdate != nil {
		updateMin = int(*set.Spec.UpdateStrategy.RollingUpdate.Partition)

		// if the feature was enabled and then later disabled, MaxUnavailable may have a value
		// more than 1. Ignore the passed in value and Use maxUnavailable as 1 to enforce
		// expected behavior when feature gate is not enabled.
		// Percent MaxUnavailable is scaled from the update range (Replicas - Partition), not
		// from all replicas — matching the partition-scoped budget below.
		var err error
		maxUnavailable, err = getStatefulSetMaxUnavailable(set.Spec.UpdateStrategy.RollingUpdate.MaxUnavailable, max(0, replicaCount-updateMin))
		if err != nil {
			return &status, err
		}
	}

	// Walk all replicas for UnavailableReplicas. Only pods in the
	// update range (ordinals >= partition / updateMin) consume the maxUnavailable budget
	// (KEP-961); pods below the partition are not rolling-update candidates. Then select
	// up to (maxUnavailable - unavailable) pods in that range for termination, high ordinal first.
	unavailablePods := 0
	unavailablePodsTotal := 0
	// For Parallel pod management, additionally count old and unavailable, within the maxUnavailable limit.
	unavailablePodsNeedingUpdate := 0
	for target := len(replicas) - 1; target >= 0; target-- {
		pod := replicas[target]
		if !isUnavailable(pod, set.Spec.MinReadySeconds, now) {
			continue
		}
		unavailablePodsTotal++
		if target < updateMin {
			continue
		}
		unavailablePods++
		if set.Spec.PodManagementPolicy == apps.ParallelPodManagement &&
			getPodRevision(pod) != updateRevision.Name &&
			!isTerminating(pod) {
			unavailablePodsNeedingUpdate++
		}
	}
	metrics.UnavailableReplicas.WithLabelValues(set.Namespace, set.Name, podManagementPolicy).Set(float64(unavailablePodsTotal))

	// short circuit only when we're above the maxUnavailable budget and for
	// Parallel pod management there is no chance to make progress
	if unavailablePods >= maxUnavailable && unavailablePodsNeedingUpdate == 0 {
		// log only when a true violation occurs.
		if unavailablePods > maxUnavailable {
			logger.V(4).Info("StatefulSet found unavailablePods, more than the allowed maxUnavailable",
				"statefulSet", klog.KObj(set),
				"unavailablePods", unavailablePods,
				"unavailablePodsNeedingUpdate", unavailablePodsNeedingUpdate,
				"maxUnavailable", maxUnavailable)
		}
		return &status, nil
	}

	if set.Spec.PodManagementPolicy == apps.ParallelPodManagement {
		// Two-phase deletion for Parallel mode avoids excessive disruption when some
		// pods are already unavailable on the old revision. A single high-to-low loop
		// could spend the entire budget on good pods and never reach the already-
		// unavailable pods at the bottom, causing total disruption >> maxUnavailable.
		//
		// Phase 1: delete pods that are already unavailable on the old revision.
		for target := len(replicas) - 1; target >= updateMin; target-- {
			pod := replicas[target]
			if getPodRevision(pod) != updateRevision.Name &&
				!isRunningAndAvailable(pod, set.Spec.MinReadySeconds, now) &&
				!isTerminating(pod) {
				logger.V(2).Info("StatefulSet terminating unavailable Pod for update",
					"statefulSet", klog.KObj(set), "pod", klog.KObj(pod))
				if err := ssc.podControl.DeleteStatefulPod(set, pod); err != nil {
					return &status, err
				}
				status.CurrentReplicas--
			}
		}

		// Phase 2: delete additional available pods, limited by remaining budget,
		// to always stay under the maxUnavailable.
		remainingBudget := maxUnavailable - unavailablePods
		for target := len(replicas) - 1; target >= updateMin && remainingBudget > 0; target-- {
			pod := replicas[target]
			if getPodRevision(pod) != updateRevision.Name &&
				!isUnavailable(pod, set.Spec.MinReadySeconds, now) {
				logger.V(2).Info("StatefulSet terminating Pod for update",
					"statefulSet", klog.KObj(set), "pod", klog.KObj(pod))
				if err := ssc.podControl.DeleteStatefulPod(set, pod); err != nil {
					return &status, err
				}
				remainingBudget--
				status.CurrentReplicas--
			}
		}
		return &status, nil
	}

	// OrderedReady pod management: original single-pass high-to-low logic.
	// effectiveUnavailable == unavailablePods here (no exemption for unavailable pods).
	podsToDelete := maxUnavailable - unavailablePods
	deletedPods := 0
	for target := len(replicas) - 1; target >= updateMin && deletedPods < podsToDelete; target-- {
		// delete the Pod if it is not already terminating and the revision does not match the target
		if getPodRevision(replicas[target]) != updateRevision.Name && !isTerminating(replicas[target]) {
			logger.V(2).Info("StatefulSet terminating Pod for update",
				"statefulSet", klog.KObj(set),
				"pod", klog.KObj(replicas[target]))
			if err := ssc.podControl.DeleteStatefulPod(set, replicas[target]); err != nil {
				return &status, err
			}
			deletedPods++
			status.CurrentReplicas--
		}
	}
	return &status, nil
}

// updateStatefulSetStatus updates set's Status to be equal to status. If status indicates a complete update, it is
// mutated to indicate completion. If status is semantically equivalent to set's Status no update is performed. If the
// returned error is nil, the update is successful.
func (ssc *defaultStatefulSetControl) updateStatefulSetStatus(
	ctx context.Context,
	set *apps.StatefulSet,
	status *apps.StatefulSetStatus) error {
	// complete any in progress update if necessary
	completeUpdate(set, status)

	if utilfeature.DefaultFeatureGate.Enabled(features.MaxUnavailableStatefulSet) {
		// Update metrics - this ensures metrics are always updated regardless of update strategy
		podManagementPolicy := string(set.Spec.PodManagementPolicy)
		replicaCount := int(*set.Spec.Replicas)

		var err error
		maxUnavailable := 1
		if set.Spec.UpdateStrategy.RollingUpdate != nil {
			updateMin := int(*set.Spec.UpdateStrategy.RollingUpdate.Partition)
			maxUnavailable, err = getStatefulSetMaxUnavailable(set.Spec.UpdateStrategy.RollingUpdate.MaxUnavailable, max(0, replicaCount-updateMin))
			if err != nil {
				return err
			}
		}
		metrics.MaxUnavailable.WithLabelValues(set.Namespace, set.Name, podManagementPolicy).Set(float64(maxUnavailable))
	}
	// if the status is not inconsistent do not perform an update
	if !inconsistentStatus(set, status) {
		return nil
	}

	// copy set and update its status
	set = set.DeepCopy()
	if err := ssc.statusUpdater.UpdateStatefulSetStatus(ctx, set, status); err != nil {
		return err
	}

	return nil
}

var _ StatefulSetControlInterface = &defaultStatefulSetControl{}
