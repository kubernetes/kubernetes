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

package runtime

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"math/rand"
	"slices"
	"sync"
	"time"

	v1 "k8s.io/api/core/v1"
	"k8s.io/klog/v2"
	fwk "k8s.io/kube-scheduler/framework"
	"k8s.io/kubernetes/pkg/scheduler/framework"
	"k8s.io/kubernetes/pkg/scheduler/metrics"
)

// batchHandle is the subset of framework.Framework that OpportunisticBatch requires.
type batchHandle interface {
	ProfileName() string
	SnapshotSharedLister() fwk.SharedLister
	NominatedNodeName(pod *v1.Pod) string
	RunFilterPlugins(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeInfo fwk.NodeInfo) *fwk.Status
	RunRankNodesPlugins(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodes []fwk.NodeInfo) ([]framework.NodeWithRank, *fwk.Status)
	RunPreScorePlugins(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodes []fwk.NodeInfo) *fwk.Status
	RunRawScorePlugins(ctx context.Context, state fwk.CycleState, pod *v1.Pod, nodeInfo fwk.NodeInfo) ([]fwk.PluginScore, *fwk.Status)
	NormalizeScores(ctx context.Context, state fwk.CycleState, pod *v1.Pod, scores []fwk.NodePluginScores) *fwk.Status
}

// OpportunisticBatching caches results from filtering and scoring when possible to optimize
// scheduling of common pods.
type OpportunisticBatch struct {
	state       *batchState
	lastCycle   schedulingCycle
	handle      batchHandle
	maxBatchAge time.Duration
	disabled    bool

	// rankInvalidation tracks pending node rank invalidations reported by plugins.
	rankInvalidation rankInvalidation

	// consecutiveZeroHitRankedFlushes counts consecutive ranked batches flushed
	// within the same PodGroup scheduling cycle without serving any used hint
	// (due to rank_invalidated, pod_incompatible, or pod_nominated). Once it
	// reaches rankedBatchBackoffThreshold, KeepsHigherRanks returns false until
	// hits resume or an unrelated flush/cycle change resets the streak.
	consecutiveZeroHitRankedFlushes int

	// Used primarily for tests, count the total pods we
	// have successfully batched.
	batchedPods int64

	genericWorkloadEnabled bool
}

// rankInvalidation records pending node rank invalidations reported by plugins.
// Unlike the rest of OpportunisticBatch, it is guarded by a mutex because plugins
// may report invalidations concurrently from binding cycles.
type rankInvalidation struct {
	mu       sync.Mutex
	all      bool
	nodeName string
}

func (r *rankInvalidation) invalidateAll() {
	r.mu.Lock()
	r.all = true
	r.nodeName = ""
	r.mu.Unlock()
}

// invalidateNode records that nodeName's rank may have changed. An empty
// nodeName or a second distinct nodeName before the next take or reset
// escalates to invalidating all nodes. Safe for concurrent use.
func (r *rankInvalidation) invalidateNode(nodeName string) {
	if nodeName == "" {
		r.invalidateAll()
		return
	}
	r.mu.Lock()
	if !r.all {
		if r.nodeName == "" {
			r.nodeName = nodeName
		} else if r.nodeName != nodeName {
			r.all = true
			r.nodeName = ""
		}
	}
	r.mu.Unlock()
}

func (r *rankInvalidation) reset() {
	r.mu.Lock()
	r.all = false
	r.nodeName = ""
	r.mu.Unlock()
}

// take atomically returns and clears any pending invalidation. When all is
// true, nodeName is empty. Safe for concurrent use.
func (r *rankInvalidation) take() (all bool, nodeName string) {
	r.mu.Lock()
	all, nodeName = r.all, r.nodeName
	r.all = false
	r.nodeName = ""
	r.mu.Unlock()
	return all, nodeName
}

type batchState struct {
	signature    fwk.PodSignature
	sortedNodes  framework.SortedScoredNodes
	creationTime time.Time
	// hintPending is set when GetNodeHint provides a hint and cleared when
	// StoreScheduleResults commits the result. If a pod fails after receiving
	// a hint without calling StoreScheduleResults, the next GetNodeHint
	// flushes the batch instead of skipping the hinted candidate.
	hintPending bool
	// directHintRank and hasDirectHintRank hold the rank of a hint returned
	// directly without popping from sortedNodes (when the last chosen node
	// strictly beats the cached heap top by rank).
	directHintRank    int
	hasDirectHintRank bool
	// hadHit reports whether this batch has served at least one used hint.
	hadHit bool
}

type schedulingCycle struct {
	cycleCount        int64
	chosenNode        string
	chosenNodeRank    int
	hasChosenNodeRank bool
}

const (
	// DefaultMaxBatchAge defines the default maximum duration a batch state is considered valid.
	DefaultMaxBatchAge = 500 * time.Millisecond
	// rankedBatchBackoffThreshold is the number of consecutive zero-hit ranked
	// batch flushes (rank_invalidated, pod_incompatible, or pod_nominated within
	// a PodGroup scheduling cycle) before seeding pods stop keeping feasible nodes
	// beyond the lowest rank. Using 2 avoids backing off on disjoint multi-node
	// victim groups, which hit after a single invalidation once a victim group is
	// condemned.
	rankedBatchBackoffThreshold = 2
)

// SetDisabled disables or re-enables opportunistic batching and clears any cached batch state.
func (b *OpportunisticBatch) SetDisabled(disabled bool) {
	if b == nil {
		return
	}
	b.disabled = disabled
	b.flush()
}

// IsDisabled reports whether opportunistic batching is currently disabled.
func (b *OpportunisticBatch) IsDisabled() bool {
	return b == nil || b.disabled
}

// flush drops the cached results without counting a flush in the metrics. It is meant for
// callers whose cluster view changes (such as switching placements) or that revert tentative
// reservations after a failed evaluation: nothing is wrong with the results, they just no
// longer describe the snapshot state.
func (b *OpportunisticBatch) flush() {
	if b == nil {
		return
	}
	b.state = nil
	b.lastCycle = schedulingCycle{}
	b.rankInvalidation.reset()
	b.consecutiveZeroHitRankedFlushes = 0
}

// KeepsHigherRanks reports whether a pod seeding a batch should keep feasible nodes
// beyond the lowest rank.
func (b *OpportunisticBatch) KeepsHigherRanks() bool {
	return b != nil && !b.disabled && b.consecutiveZeroHitRankedFlushes < rankedBatchBackoffThreshold
}

// InvalidateNodeRanks records that node ranks may have changed since a RankNodes plugin
// returned them. Safe for concurrent use.
func (b *OpportunisticBatch) InvalidateNodeRanks() {
	if b == nil {
		return
	}
	b.rankInvalidation.invalidateAll()
}

// InvalidateNodeRank records that the rank of nodeName alone may have changed since a
// RankNodes plugin returned it. An empty nodeName escalates to invalidating all nodes.
// Safe for concurrent use.
func (b *OpportunisticBatch) InvalidateNodeRank(nodeName string) {
	if b == nil {
		return
	}
	b.rankInvalidation.invalidateNode(nodeName)
}

// GetNodeHint provides a hint for the pod based on the filtering and scoring results of previous cycles. Caching works
// only for consecutive pods with the same signature (pods of one PodGroup scheduling cycle also qualify). The node
// chosen for the previous pod is re-checked first: if it is still feasible it is rescored (and re-ranked if its rank
// was invalidated) and competes with the cached candidates, otherwise the cached order is reused as it stands. Returns
// "" and drops the state when it can't be used.
func (b *OpportunisticBatch) GetNodeHint(ctx context.Context, pod *v1.Pod, signature fwk.PodSignature, state fwk.CycleState, cycleCount int64) string {
	if b.disabled {
		return ""
	}
	logger := klog.FromContext(ctx)
	var hint string

	startTime := time.Now()
	defer func() {
		hinted := "hint"
		if hint == "" {
			hinted = "no_hint"
			metrics.BatchAttemptStats.WithLabelValues(b.handle.ProfileName(), metrics.BatchAttemptNoHint).Inc()
			logger.V(4).Info("OpportunisticBatch no node hint available for pod",
				"profile", b.handle.ProfileName(), "pod", klog.KObj(pod), "cycleCount", cycleCount)
		}
		metrics.GetNodeHintDuration.WithLabelValues(hinted, b.handle.ProfileName()).Observe(metrics.SinceInSeconds(startTime))
	}()

	// Invalidations are taken even when there is nothing to drop,
	// so that they can't hit a state that is created after them.
	allRanksInvalidated, invalidatedNode := b.rankInvalidation.take()

	// Backoff is scoped to a single PodGroup scheduling cycle.
	if !state.IsPodGroupSchedulingCycle() || cycleCount != b.lastCycle.cycleCount {
		b.consecutiveZeroHitRankedFlushes = 0
	}

	// If we don't have state that we can use, then return an empty hint.
	// The state is dropped, otherwise the following pods would find it unusable again and
	// report the same incompatibility.
	if !b.batchStateCompatible(ctx, pod, signature, state, cycleCount, allRanksInvalidated, invalidatedNode) {
		b.state = nil
		return ""
	}

	// Re-check the previously chosen node and rescore (and re-rank if needed) if still feasible.
	lastChosenNodeRankInvalidated := invalidatedNode != "" && invalidatedNode == b.lastCycle.chosenNode
	directHint, directHintRank, ok := b.refreshHintCandidates(ctx, pod, cycleCount, state, lastChosenNodeRankInvalidated)
	if !ok {
		b.state = nil
		return ""
	}

	if directHint != "" {
		hint = directHint
		b.state.directHintRank = directHintRank
		b.state.hasDirectHintRank = true
	} else {
		// Otherwise, pop the head of the list in our state and return it as
		// a hint. Also record it in our data to compare on storage.
		hint = b.state.sortedNodes.Pop().Name
		b.state.hasDirectHintRank = false
	}
	b.state.hintPending = true
	logger.V(3).Info("OpportunisticBatch provided node hint",
		"profile", b.handle.ProfileName(), "pod", klog.KObj(pod), "cycleCount", cycleCount, "hint", hint,
		"remainingNodes", b.state.sortedNodes.Len())

	return hint
}

// StoreScheduleResults stores results from scheduling for use as a batch later.
func (b *OpportunisticBatch) StoreScheduleResults(ctx context.Context, signature fwk.PodSignature, hintedNode, chosenNode string, otherNodes framework.SortedScoredNodes, cycleCount int64) {
	if b.disabled {
		return
	}
	logger := klog.FromContext(ctx)

	defer metrics.StoreScheduleResultsDuration.ObserveSince(time.Now(), b.handle.ProfileName())()
	var chosenNodeRank int
	var hasChosenNodeRank bool
	if hintedNode == chosenNode {
		if b.state != nil {
			if b.state.hasDirectHintRank {
				chosenNodeRank, hasChosenNodeRank = b.state.directHintRank, true
				b.state.hasDirectHintRank = false
			} else if b.state.sortedNodes != nil {
				chosenNodeRank, hasChosenNodeRank = b.state.sortedNodes.LastPoppedRank(chosenNode)
			}
		}
	} else if otherNodes != nil {
		chosenNodeRank, hasChosenNodeRank = otherNodes.LastPoppedRank(chosenNode)
	}
	// Set our cycle information for next time.
	b.lastCycle = schedulingCycle{
		cycleCount:        cycleCount,
		chosenNode:        chosenNode,
		chosenNodeRank:    chosenNodeRank,
		hasChosenNodeRank: hasChosenNodeRank,
	}
	logger.V(4).Info("OpportunisticBatch set cycle state",
		"profile", b.handle.ProfileName(), "cycleCount", cycleCount, "hintedNode", hintedNode, "chosenNode", chosenNode)

	if hintedNode == chosenNode {
		if b.state != nil {
			b.state.hintPending = false
			b.state.hadHit = true
		}
		b.consecutiveZeroHitRankedFlushes = 0
		logger.V(4).Info("OpportunisticBatch skipping set state because hint was provided",
			"profile", b.handle.ProfileName(), "cycleCount", cycleCount, "chosenNode", chosenNode)
		metrics.BatchAttemptStats.WithLabelValues(b.handle.ProfileName(), metrics.BatchAttemptHintUsed).Inc()
		b.batchedPods++
		return
	}

	// Only store new results if we didn't give a hint or it wasn't used.
	// Track the somewhat unusual case where we gave a hint and it wasn't used.
	if hintedNode != "" {
		metrics.BatchAttemptStats.WithLabelValues(b.handle.ProfileName(), metrics.BatchAttemptHintNotUsed).Inc()
		logger.V(4).Info("OpportunisticBatch hint not used",
			"profile", b.handle.ProfileName(), "cycleCount", b.lastCycle.cycleCount, "hint", hintedNode, "chosen", chosenNode)
	}

	// If this pod is batchable, set our results as state.
	// We will check this against the next pod when we give the
	// next hint.
	if signature != nil && otherNodes != nil && otherNodes.Len() > 0 {
		b.state = &batchState{
			signature:    signature,
			sortedNodes:  otherNodes,
			creationTime: time.Now(),
		}
		metrics.StoreScheduleResultsTotal.WithLabelValues(b.handle.ProfileName(), metrics.StoreResultStored).Inc()
		if loggerV := logger.V(6); loggerV.Enabled() {
			loggerV.Info("OpportunisticBatch set batch information",
				"profile", b.handle.ProfileName(), "signature", b.state.signature, "nodes", otherNodes.Len(), "cycleCount", cycleCount)
		} else {
			logger.V(4).Info("OpportunisticBatch set batch information",
				"profile", b.handle.ProfileName(), "nodes", otherNodes.Len(), "cycleCount", cycleCount)
		}
	} else {
		result := metrics.StoreResultEmptyList
		if signature == nil {
			result = metrics.StoreResultPodNotBatchable
		}
		metrics.StoreScheduleResultsTotal.WithLabelValues(b.handle.ProfileName(), result).Inc()
		b.state = nil
	}
}

// logUnusableState our batch state because we can't keep it up to date.
// Record the reason for our invalidation in the stats.
func (b *OpportunisticBatch) logUnusableState(logger klog.Logger, cycleCount int64, reason string, err ...error) {
	if reason != metrics.BatchFlushRankInvalidated && reason != metrics.BatchFlushPodIncompatible && reason != metrics.BatchFlushPodNominated {
		b.consecutiveZeroHitRankedFlushes = 0
	}
	metrics.BatchCacheFlushed.WithLabelValues(b.handle.ProfileName(), reason).Inc()
	keysAndValues := []any{"profile", b.handle.ProfileName(), "cycleCount", cycleCount, "reason", reason}
	if joinedErr := errors.Join(err...); joinedErr != nil {
		keysAndValues = append(keysAndValues, "err", joinedErr)
	}
	logger.V(4).Info("OpportunisticBatch found unusable state", keysAndValues...)
}

// recordZeroHitRankedFlush updates the zero-hit ranked flush streak for flush reasons
// that can repeat across seeding pods within a PodGroup scheduling cycle
// (rank_invalidated, pod_incompatible, or pod_nominated).
func (b *OpportunisticBatch) recordZeroHitRankedFlush(state fwk.CycleState, cycleCount int64) {
	if b.state.sortedNodes.Ranked() && state.IsPodGroupSchedulingCycle() && cycleCount == b.lastCycle.cycleCount {
		if !b.state.hadHit {
			b.consecutiveZeroHitRankedFlushes++
		}
		return
	}
	b.consecutiveZeroHitRankedFlushes = 0
}

// batchStateCompatible checks whether the cached batch state is still valid for the new pod.
// allRanksInvalidated and invalidatedNode report any rank invalidations received since the last hint.
func (b *OpportunisticBatch) batchStateCompatible(ctx context.Context, pod *v1.Pod, signature fwk.PodSignature,
	state fwk.CycleState, cycleCount int64, allRanksInvalidated bool, invalidatedNode string) bool {
	// Just return if we don't have any state to use.
	if b.stateEmpty() {
		return false
	}
	logger := klog.FromContext(ctx)

	// In this case, a previous pod was scheduled by another profile or failed to schedule
	// (including popping a hint without committing a result in StoreScheduleResults),
	// meaning we can't use the state anymore.
	sameCycleAllowed := b.genericWorkloadEnabled && cycleCount == b.lastCycle.cycleCount
	if b.state.hintPending || (cycleCount != b.lastCycle.cycleCount+1 && !sameCycleAllowed) {
		b.logUnusableState(logger, cycleCount, metrics.BatchFlushPodSkipped)
		return false
	}

	// Pods with a nominated node should bypass opportunistic batching.
	if b.handle.NominatedNodeName(pod) != "" {
		b.recordZeroHitRankedFlush(state, cycleCount)
		b.logUnusableState(logger, cycleCount, metrics.BatchFlushPodNominated)
		return false
	}

	// If the new pod is incompatible with the current state, throw the state away.
	if signature == nil || !bytes.Equal(signature, b.state.signature) {
		b.recordZeroHitRankedFlush(state, cycleCount)
		b.logUnusableState(logger, cycleCount, metrics.BatchFlushPodIncompatible)
		return false
	}

	// If the state is too old, throw the state away. This is to avoid
	// cases where we either have huge numbers of compatible pods in a
	// row or we have a long wait between pods.
	if time.Now().After(b.state.creationTime.Add(b.maxBatchAge)) {
		b.logUnusableState(logger, cycleCount, metrics.BatchFlushExpired)
		return false
	}

	// Ranked batches belong to one PodGroup scheduling cycle and hold only while no
	// node other than the previously chosen one had its rank invalidated.
	if b.state.sortedNodes.Ranked() {
		otherNodeInvalidated := allRanksInvalidated || (invalidatedNode != "" && invalidatedNode != b.lastCycle.chosenNode)
		if !state.IsPodGroupSchedulingCycle() || cycleCount != b.lastCycle.cycleCount || otherNodeInvalidated {
			b.recordZeroHitRankedFlush(state, cycleCount)
			b.logUnusableState(logger, cycleCount, metrics.BatchFlushRankInvalidated)
			return false
		}
	}

	// Our state matches with our new pod and is useable
	return true
}

// refreshHintCandidates checks if the last chosen node is still feasible for the new pod,
// and if so, either returns it directly as directHint when its rank strictly beats the best
// remaining cached candidate, or rescores it and adds it back into the candidate list so it can
// compete for the next hint. directHintRank is meaningful only when directHint is non-empty,
// and may hold a synthetic topRank - 1 rank strictly below the cached heap top after a
// single-node rank invalidation. Returns ok=false if a required node is missing or
// re-evaluation fails.
func (b *OpportunisticBatch) refreshHintCandidates(ctx context.Context, pod *v1.Pod, cycleCount int64,
	state fwk.CycleState, lastChosenNodeRankInvalidated bool) (directHint string, directHintRank int, ok bool) {
	logger := klog.FromContext(ctx)
	lastChosenNode, err := b.handle.SnapshotSharedLister().NodeInfos().Get(b.lastCycle.chosenNode)
	if lastChosenNode == nil || err != nil {
		b.logUnusableState(logger, cycleCount, metrics.BatchFlushNodeMissing, err)
		return "", 0, false
	}

	status := b.handle.RunFilterPlugins(ctx, state, pod, lastChosenNode)
	if status.IsSuccess() {
		topName, topRank, hasTop := b.state.sortedNodes.TopRanked()
		skipRankNodes := false
		chosenNodeRank := b.lastCycle.chosenNodeRank
		reuseCachedRanks := hasTop && !lastChosenNodeRankInvalidated && b.lastCycle.hasChosenNodeRank
		if reuseCachedRanks && chosenNodeRank < topRank {
			return b.lastCycle.chosenNode, chosenNodeRank, true
		}
		if hasTop && lastChosenNodeRankInvalidated && topName != b.lastCycle.chosenNode {
			topNode, err := b.handle.SnapshotSharedLister().NodeInfos().Get(topName)
			if topNode == nil || err != nil {
				b.logUnusableState(logger, cycleCount, metrics.BatchFlushNodeMissing, err)
				return "", 0, false
			}
			ranks, rankStatus := b.rankCandidates(ctx, pod, state.Clone(), []fwk.NodeInfo{lastChosenNode, topNode})
			if !rankStatus.IsSuccess() {
				b.logUnusableState(logger, cycleCount, metrics.BatchFlushRankError, rankStatus.AsError())
				return "", 0, false
			}
			if len(ranks) == 0 {
				skipRankNodes = true
			} else if ranks[0] < ranks[1] {
				// topRank-1 is strictly less than topRank and is never inserted into the heap,
				// so subsequent packing pods stay on the direct-hint fast path while any future
				// invalidation re-checks against the heap top.
				return b.lastCycle.chosenNode, topRank - 1, true
			} else if ranks[0] == ranks[1] {
				// The invalidated node tied the cached heap top whose rank is unchanged, so it
				// shares topRank and we can reuse cached ranks without a second RankNodes call.
				chosenNodeRank = topRank
				reuseCachedRanks = true
			} else if b.state.sortedNodes.Len() == 1 {
				// ranks[0] > ranks[1]: the sole cached candidate strictly beats the demoted last chosen node.
				// Omit it so it cannot later be hinted ahead of uncached intermediate ranks
				// when the batch cached only a prefix of feasible ranks.
				return "", 0, true
			}
		}
		// The last chosen node is still feasible — rescore it so it can compete
		// against the cached candidates for the next hint.
		return "", 0, b.rescoreHintedNode(ctx, pod, state, cycleCount, lastChosenNode, lastChosenNodeRankInvalidated, skipRankNodes, chosenNodeRank, reuseCachedRanks)
	}
	if !status.IsRejected() {
		b.logUnusableState(logger, cycleCount, metrics.BatchFlushFilterError, status.AsError())
		return "", 0, false
	}
	return "", 0, true
}

// rescoreHintedNode re-runs Score() for the last chosen node. It adds the node back into the candidate
// list with fresh scores, reuses or recomputes ranks, re-normalizes across all candidates, then rebuilds
// the sorted list.
func (b *OpportunisticBatch) rescoreHintedNode(ctx context.Context, pod *v1.Pod, state fwk.CycleState, cycleCount int64,
	lastChosenNodeInfo fwk.NodeInfo, lastChosenNodeRankInvalidated, skipRankNodes bool, chosenNodeRank int, reuseCachedRanks bool) bool {
	logger := klog.FromContext(ctx)
	defer metrics.BatchRescoreDuration.ObserveSince(time.Now(), b.handle.ProfileName())()
	metrics.BatchRescoreAttempts.WithLabelValues(b.handle.ProfileName()).Inc()

	nodeInfos, filteredScores, cachedRanks, ok := b.resolveCachedCandidates(reuseCachedRanks)
	if !ok {
		b.logUnusableState(logger, cycleCount, metrics.BatchFlushNodeMissing)
		return false
	}
	// PreScore must be called with full candidate set, including the node being rescored.
	nodeInfos = append(nodeInfos, lastChosenNodeInfo)

	// Clone the live CycleState so writes from the rescore path don't leak back.
	rescoreState := state.Clone()

	var ranks []int
	if b.state.sortedNodes.Ranked() && !skipRankNodes {
		if reuseCachedRanks && cachedRanks != nil && len(cachedRanks) == len(filteredScores) {
			ranks = make([]int, len(cachedRanks)+1)
			copy(ranks, cachedRanks)
			ranks[len(cachedRanks)] = chosenNodeRank
		} else {
			// The last chosen node's rank may have changed (or wasn't recorded). Ranks from
			// different RankNodes calls can't be compared, hence all candidates are ranked together.
			var status *fwk.Status
			ranks, status = b.rankCandidates(ctx, pod, rescoreState, nodeInfos)
			if !status.IsSuccess() {
				b.logUnusableState(logger, cycleCount, metrics.BatchFlushRankError, status.AsError())
				return false
			}
			if lastChosenNodeRankInvalidated && len(ranks) > 1 {
				maxCachedRank := slices.Max(ranks[:len(ranks)-1])
				if ranks[len(ranks)-1] > maxCachedRank {
					// Cached ranked batches may hold only a prefix of feasible ranks (e.g. due
					// to numNodesToFind or backoff), so reinserting a demoted node worse than
					// all remaining cached candidates could schedule it ahead of uncached
					// intermediate ranks. Leaving sortedNodes intact preserves the cached prefix
					// and falls back to a full search once it drains.
					return true
				}
			}
		}
	}

	status := b.handle.RunPreScorePlugins(ctx, rescoreState, pod, nodeInfos)
	if !status.IsSuccess() {
		b.logUnusableState(logger, cycleCount, metrics.BatchFlushPreScoreError, status.AsError())
		return false
	}

	freshScores, status := b.handle.RunRawScorePlugins(ctx, rescoreState, pod, lastChosenNodeInfo)
	if !status.IsSuccess() {
		b.logUnusableState(logger, cycleCount, metrics.BatchFlushRescoreError, status.AsError())
		return false
	}

	// Add the last chosen node and its fresh scores so filteredScores
	// stays in sync with nodeInfos, and re-normalize across all candidates.
	filteredScores = append(filteredScores,
		fwk.NodePluginScores{
			Name:      lastChosenNodeInfo.Node().Name,
			RawScores: freshScores,
		},
	)

	if status := b.handle.NormalizeScores(ctx, rescoreState, pod, filteredScores); !status.IsSuccess() {
		b.logUnusableState(logger, cycleCount, metrics.BatchFlushNormalizeError, status.AsError())
		return false
	}

	// Re-randomize all candidates, not just the rescored node: keeping old
	// Randomizer values while repeatedly popping the max and inserting a fresh
	// draw ratchets the cached maximum down toward 0 and biases ties toward
	// the last chosen node.
	for i := range filteredScores {
		filteredScores[i].Randomizer = rand.Int()
	}

	b.state.sortedNodes = framework.NewSortedRankedNodes(filteredScores, ranks)
	return true
}

// rankCandidates returns the rank of each of the given nodes, or nil when no RankNodes plugin
// ranks nodes for the pod.
func (b *OpportunisticBatch) rankCandidates(ctx context.Context, pod *v1.Pod, state fwk.CycleState, nodeInfos []fwk.NodeInfo) ([]int, *fwk.Status) {
	rankedNodes, status := b.handle.RunRankNodesPlugins(ctx, state, pod, nodeInfos)
	if !status.IsSuccess() || len(rankedNodes) == 0 {
		return nil, status
	}
	rankByNode := make(map[string]int, len(rankedNodes))
	for _, n := range rankedNodes {
		rankByNode[n.NodeInfo.Node().Name] = n.Rank
	}
	ranks := make([]int, len(nodeInfos))
	for i, nodeInfo := range nodeInfos {
		rank, ok := rankByNode[nodeInfo.Node().Name]
		if !ok {
			return nil, fwk.AsStatus(fmt.Errorf("RankNodes plugins returned no rank for node %q", nodeInfo.Node().Name))
		}
		ranks[i] = rank
	}
	return ranks, nil
}

// resolveCachedCandidates resolves the cached sorted nodes to NodeInfos paired
// with their NodePluginScores (and cached ranks when includeRanks is true).
// Returns false if any cached node is no longer present in the snapshot.
func (b *OpportunisticBatch) resolveCachedCandidates(includeRanks bool) ([]fwk.NodeInfo, []fwk.NodePluginScores, []int, bool) {
	cached := b.state.sortedNodes.UnorderedList()
	var cachedRanks []int
	if includeRanks {
		cachedRanks = b.state.sortedNodes.UnorderedRanks()
	}
	nodeInfos := make([]fwk.NodeInfo, 0, len(cached)+1)
	scores := make([]fwk.NodePluginScores, 0, len(cached)+1)
	lister := b.handle.SnapshotSharedLister().NodeInfos()
	for _, ns := range cached {
		ni, err := lister.Get(ns.Name)
		if err != nil || ni == nil {
			return nil, nil, nil, false
		}
		nodeInfos = append(nodeInfos, ni)
		scores = append(scores, ns)
	}
	return nodeInfos, scores, cachedRanks, true
}

// Irritatingly we can end up with a variety of different configurations that are all "empty".
// Rather than trying to normalize all cases when they happen, we just check them all.
func (b *OpportunisticBatch) stateEmpty() bool {
	return b.state == nil || b.state.sortedNodes == nil || b.state.sortedNodes.Len() == 0
}

func newOpportunisticBatch(h batchHandle, genericWorkloadEnabled bool, maxBatchAge time.Duration) *OpportunisticBatch {
	return &OpportunisticBatch{
		handle:                 h,
		genericWorkloadEnabled: genericWorkloadEnabled,
		maxBatchAge:            maxBatchAge,
	}
}
