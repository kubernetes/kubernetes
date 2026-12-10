/*
Copyright 2019 The Kubernetes Authors.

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

package cache

import (
	"fmt"
	"maps"
	"slices"

	v1 "k8s.io/api/core/v1"
	schedulingv1beta1 "k8s.io/api/scheduling/v1beta1"
	utilruntime "k8s.io/apimachinery/pkg/util/runtime"
	"k8s.io/apimachinery/pkg/util/sets"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/klog/v2"
	fwk "k8s.io/kube-scheduler/framework"
	"k8s.io/kubernetes/pkg/features"
	"k8s.io/kubernetes/pkg/scheduler/framework"
)

// placementNodes stores nodes that are present in the current placement.
// Placement is a limited set of nodes that is used in the pod group scheduling cycle.
type placementNodes struct {
	// placement is the placement object used to assume this placement.
	placement *fwk.Placement
	// nodeInfoSet contains the set of nodes in the placement.
	// This is useful for quickly checking if a node belongs the the placement.
	nodeInfoSet sets.Set[string]
}

// snapshotBackupData stores shallow copies of original snapshot data.
type snapshotBackupData struct {
	nodeInfoMap                                               map[string]*framework.NodeInfo
	nodeInfoList                                              []fwk.NodeInfo
	havePodsWithAffinityNodeInfoList                          []fwk.NodeInfo
	havePodsWithRequiredAntiAffinityNodeInfoList              []fwk.NodeInfo
	havePodsWithRequiredNonHostScopedAntiAffinityNodeInfoList []fwk.NodeInfo
	usedPVCRefCounts                                          map[string]int
	podGroupStates                                            map[fwk.EntityKey]*podGroupStateSnapshot
}

// newSnapshotBackupData is creating a snapshotBackupData struct and it is filling it with original data from snapshot.
// NOTE: This is a shallow copy. When using this method we must make sure that the data in the snapshot is deep copied after creating the backup.
func newSnapshotBackupData(s *Snapshot) *snapshotBackupData {
	return &snapshotBackupData{
		nodeInfoMap:                      s.nodeInfoMap,
		nodeInfoList:                     s.nodeInfoList,
		havePodsWithAffinityNodeInfoList: s.havePodsWithAffinityNodeInfoList,
		havePodsWithRequiredAntiAffinityNodeInfoList:              s.havePodsWithRequiredAntiAffinityNodeInfoList,
		havePodsWithRequiredNonHostScopedAntiAffinityNodeInfoList: s.havePodsWithRequiredNonHostScopedAntiAffinityNodeInfoList,
		usedPVCRefCounts: s.usedPVCRefCounts,
		podGroupStates:   s.podGroupStates,
	}
}

// restore is restoring snapshot data from backupData struct.
func (b *snapshotBackupData) restore(s *Snapshot) {
	s.nodeInfoMap = b.nodeInfoMap
	s.nodeInfoList = b.nodeInfoList
	s.havePodsWithAffinityNodeInfoList = b.havePodsWithAffinityNodeInfoList
	s.havePodsWithRequiredAntiAffinityNodeInfoList = b.havePodsWithRequiredAntiAffinityNodeInfoList
	s.havePodsWithRequiredNonHostScopedAntiAffinityNodeInfoList = b.havePodsWithRequiredNonHostScopedAntiAffinityNodeInfoList
	s.usedPVCRefCounts = b.usedPVCRefCounts
	s.podGroupStates = b.podGroupStates
}

// Snapshot is a snapshot of cache NodeInfo and NodeTree order. The scheduler takes a
// snapshot at the beginning of each scheduling cycle and uses it for its operations in that cycle.
type Snapshot struct {
	// nodeInfoMap a map of node name to a snapshot of its NodeInfo.
	nodeInfoMap map[string]*framework.NodeInfo
	// nodeInfoList is the list of nodes as ordered in the cache's nodeTree.
	nodeInfoList []fwk.NodeInfo
	// havePodsWithAffinityNodeInfoList is the list of nodes with at least one pod declaring affinity terms.
	havePodsWithAffinityNodeInfoList []fwk.NodeInfo
	// havePodsWithRequiredAntiAffinityNodeInfoList is the list of nodes with at least one pod declaring
	// required anti-affinity terms.
	havePodsWithRequiredAntiAffinityNodeInfoList []fwk.NodeInfo
	// havePodsWithRequiredNonHostScopedAntiAffinityNodeInfoList is the list of nodes with at least one pod declaring
	// required anti-affinity terms that have a topology key other than kubernetes.io/hostname.
	// This list must be empty when the InterPodAffinityHostnameFastPath feature gate is disabled.
	havePodsWithRequiredNonHostScopedAntiAffinityNodeInfoList []fwk.NodeInfo
	// usedPVCRefCounts contains the number of nodes using each PVC across the cluster,
	// keyed in the format "namespace/name".
	usedPVCRefCounts map[string]int
	generation       int64
	// assumedPodStates maps a pod key to its assume-time state during a single pod
	// group scheduling cycle. The state records exactly what AssumePod added
	// to the snapshot-wide indexes so that ForgetPod can revert it without
	// rescanning the snapshot. This map should be emptied before the next cycle starts.
	assumedPodStates map[string]*assumedPodState
	// assumedPodKeys records the keys of assumed pods in assume order. It lets
	// forgetAllAssumedPods revert leftover pods in reverse assume order, which the
	// LIFO contract documented on assumedPodState relies on.
	assumedPodKeys []string
	// podGroupStates maps a pod group key to a snapshot of its state, used during a pod group scheduling cycle.
	podGroupStates map[fwk.EntityKey]*podGroupStateSnapshot
	// compositePodGroupStates maps a pod group key to a snapshot of its state, used during a pod group scheduling cycle.
	compositePodGroupStates map[fwk.EntityKey]*compositePodGroupStateSnapshot
	// placementNodes stores nodes that are present in the current placement.
	// If placement is not set, this is nil.
	// It should only be set in the pod group scheduling cycle, when checking if pod group can be scheduled within the placement.
	// This field should be cleared once the pod group has been checked for the placement.
	placementNodes *placementNodes
	// genericWorkloadEnabled stores the GenericWorkload feature gate value.
	genericWorkloadEnabled bool
	// snapshotBackup is used for storing original
	// snapshot info before mutations. It is only used during the mutation session.
	// StartMutation will fill it and EndMutation will restore data from it.
	snapshotBackup *snapshotBackupData
	// compositePodGroupEnabled stores the CompositePodGroup feature gate value.
	compositePodGroupEnabled bool
}

var _ fwk.SharedLister = &Snapshot{}
var _ fwk.MutableSnapshotSharedLister = &Snapshot{}

// assumedPodState captures what an AssumePod call added to the snapshot's
// shared affinity indexes (havePodsWithAffinityNodeInfoList,
// havePodsWithRequiredAntiAffinityNodeInfoList, and
// havePodsWithRequiredNonHostScopedAntiAffinityNodeInfoList).
// If the InterPodAffinityHostnameFastPath feature gate is enabled,
// havePodsWithRequiredNonHostScopedAntiAffinityNodeInfoList is correctly populated.
// If the flag is disabled, it remains empty.
// ForgetPod reads it to undo exactly those additions in O(1) per index. The PVC index is reference
// counted (usedPVCRefCounts) and reverted directly from the pod's volumes, so
// it needs no per-pod bookkeeping here.
//
// This relies on the contract of snapshot-level Assume/Forget:
//  1. ForgetPod is only called for a pod that was previously assumed.
//  2. Pods are forgotten in reverse order of being assumed.
//  3. No other snapshot mutations happen between AssumePod and ForgetPod
//     of the same pod.
type assumedPodState struct {
	// pod is the assumed pod. It is retained so forgetAllAssumedPods can
	// revert leftover pods without the caller re-supplying them.
	pod *v1.Pod
	// addedToAffinityList is true if AssumePod appended the pod's node to the
	// snapshot's affinity list (the node had no pods with affinity terms
	// before this pod was assumed).
	addedToAffinityList bool
	// addedToAntiAffinityList is true if AssumePod appended the pod's node to
	// the snapshot's required anti-affinity list (the node had no pods with
	// required anti-affinity terms before this pod was assumed).
	addedToAntiAffinityList bool
	// addedToNonHostScopedAntiAffinityList is true if AssumePod appended the
	// pod's node to the snapshot's required non-host-scoped anti-affinity list
	// (the node had no such pods before this pod was assumed).
	// If the InterPodAffinityHostnameFastPath feature gate is enabled, it tracks updates to
	// havePodsWithRequiredNonHostScopedAntiAffinityNodeInfoList. If disabled, it's always false.
	addedToNonHostScopedAntiAffinityList bool
}

// NewEmptySnapshot initializes a Snapshot struct and returns it.
func NewEmptySnapshot() *Snapshot {
	return &Snapshot{
		nodeInfoMap:              make(map[string]*framework.NodeInfo),
		usedPVCRefCounts:         make(map[string]int),
		assumedPodStates:         make(map[string]*assumedPodState),
		podGroupStates:           make(map[fwk.EntityKey]*podGroupStateSnapshot),
		compositePodGroupStates:  make(map[fwk.EntityKey]*compositePodGroupStateSnapshot),
		genericWorkloadEnabled:   utilfeature.DefaultFeatureGate.Enabled(features.GenericWorkload),
		compositePodGroupEnabled: utilfeature.DefaultFeatureGate.Enabled(features.CompositePodGroup),
	}
}

// NewSnapshot initializes a Snapshot struct and returns it.
// Nodes are listed in the order of nodes, followed by the node names that only
// appear in pods, in pod order.
// It should be used only in the tests.
func NewSnapshot(pods []*v1.Pod, nodes []*v1.Node) *Snapshot {
	nodeInfoMap, nodeNames := createNodeInfoMap(pods, nodes)
	nodeInfoList := make([]fwk.NodeInfo, 0, len(nodeInfoMap))
	havePodsWithAffinityNodeInfoList := make([]fwk.NodeInfo, 0, len(nodeInfoMap))
	havePodsWithRequiredAntiAffinityNodeInfoList := make([]fwk.NodeInfo, 0, len(nodeInfoMap))
	havePodsWithRequiredNonHostScopedAntiAffinityNodeInfoList := make([]fwk.NodeInfo, 0, len(nodeInfoMap))
	for _, nodeName := range nodeNames {
		v := nodeInfoMap[nodeName]
		nodeInfoList = append(nodeInfoList, v)
		if len(v.PodsWithAffinity) > 0 {
			havePodsWithAffinityNodeInfoList = append(havePodsWithAffinityNodeInfoList, v)
		}
		if len(v.PodsWithRequiredAntiAffinity) > 0 {
			havePodsWithRequiredAntiAffinityNodeInfoList = append(havePodsWithRequiredAntiAffinityNodeInfoList, v)
		}
		if len(v.PodsWithRequiredNonHostScopedAntiAffinity) > 0 {
			havePodsWithRequiredNonHostScopedAntiAffinityNodeInfoList = append(havePodsWithRequiredNonHostScopedAntiAffinityNodeInfoList, v)
		}
	}

	s := NewEmptySnapshot()
	s.nodeInfoMap = nodeInfoMap
	s.nodeInfoList = nodeInfoList
	s.havePodsWithAffinityNodeInfoList = havePodsWithAffinityNodeInfoList
	s.havePodsWithRequiredAntiAffinityNodeInfoList = havePodsWithRequiredAntiAffinityNodeInfoList
	s.havePodsWithRequiredNonHostScopedAntiAffinityNodeInfoList = havePodsWithRequiredNonHostScopedAntiAffinityNodeInfoList
	s.usedPVCRefCounts = createUsedPVCRefCounts(nodeInfoMap)
	if s.genericWorkloadEnabled {
		s.podGroupStates = createPodGroupStates(pods)
	}
	if s.compositePodGroupEnabled {
		s.compositePodGroupStates = make(map[fwk.EntityKey]*compositePodGroupStateSnapshot)
	}

	return s
}

// NewTestSnapshotWithPodGroups initializes a Snapshot struct with pod groups and composite pod groups and returns it.
// It should be used only in the tests.
func NewTestSnapshotWithPodGroups(pods []*v1.Pod, nodes []*v1.Node, podGroups []*schedulingv1beta1.PodGroup, compositePodGroups []*schedulingv1beta1.CompositePodGroup) *Snapshot {
	s := NewSnapshot(pods, nodes)
	genericPodGroups := make([]*fwk.GenericPodGroup, 0, len(compositePodGroups)+len(podGroups))
	for _, cpg := range compositePodGroups {
		genericPodGroups = append(genericPodGroups, fwk.NewGenericCompositePodGroup(cpg))
	}
	for _, pg := range podGroups {
		genericPodGroups = append(genericPodGroups, fwk.NewGenericPodGroup(pg))
	}
	for _, genericPodGroup := range genericPodGroups {
		if err := s.AddGenericPodGroup(genericPodGroup); err != nil {
			return nil
		}
	}
	return s
}

// createPodGroupStates builds the initial pod group state snapshot map from a list of pods.
func createPodGroupStates(pods []*v1.Pod) map[fwk.EntityKey]*podGroupStateSnapshot {
	podGroupStates := make(map[fwk.EntityKey]*podGroupStateSnapshot)
	for _, pod := range pods {
		if pod.Spec.SchedulingGroup == nil {
			continue
		}
		key := fwk.PodGroupKey(pod.Namespace, *pod.Spec.SchedulingGroup.PodGroupName)
		pgs, ok := podGroupStates[key]
		if !ok {
			pgs = &podGroupStateSnapshot{podGroupStateData: newPodGroupStateData()}
			podGroupStates[key] = pgs
		}
		pgs.addPod(pod)
	}
	return podGroupStates
}

// StartMutations starts a mutation session by backing up the current snapshot state.
// This function should be used for mutating the snapshot during a single pod group scheduling cycle.
// This function does deep copies of the snapshot and saves the original objects to restore them when EndMutations is called.
// StartMutations cannot be called when the previous mutation session has not ended.
func (s *Snapshot) StartMutations() error {
	if s.snapshotBackup != nil {
		return fmt.Errorf("cannot stack mutations")
	}
	s.snapshotBackup = newSnapshotBackupData(s)

	s.nodeInfoMap = make(map[string]*framework.NodeInfo)
	for k, v := range s.snapshotBackup.nodeInfoMap {
		s.nodeInfoMap[k] = v.Snapshot().(*framework.NodeInfo)
	}

	s.nodeInfoList = make([]fwk.NodeInfo, 0, len(s.nodeInfoMap))
	s.havePodsWithAffinityNodeInfoList = make([]fwk.NodeInfo, 0, len(s.nodeInfoMap))
	s.havePodsWithRequiredAntiAffinityNodeInfoList = make([]fwk.NodeInfo, 0, len(s.nodeInfoMap))
	s.havePodsWithRequiredNonHostScopedAntiAffinityNodeInfoList = make([]fwk.NodeInfo, 0, len(s.nodeInfoMap))

	for _, v := range s.snapshotBackup.nodeInfoList {
		clonedNode := s.nodeInfoMap[v.Node().Name]
		s.nodeInfoList = append(s.nodeInfoList, clonedNode)
		if len(clonedNode.PodsWithAffinity) > 0 {
			s.havePodsWithAffinityNodeInfoList = append(s.havePodsWithAffinityNodeInfoList, clonedNode)
		}
		if len(clonedNode.PodsWithRequiredAntiAffinity) > 0 {
			s.havePodsWithRequiredAntiAffinityNodeInfoList = append(s.havePodsWithRequiredAntiAffinityNodeInfoList, clonedNode)
		}
		if len(clonedNode.PodsWithRequiredNonHostScopedAntiAffinity) > 0 {
			s.havePodsWithRequiredNonHostScopedAntiAffinityNodeInfoList = append(s.havePodsWithRequiredNonHostScopedAntiAffinityNodeInfoList, clonedNode)
		}
	}

	s.usedPVCRefCounts = make(map[string]int)
	maps.Copy(s.usedPVCRefCounts, s.snapshotBackup.usedPVCRefCounts)

	if s.genericWorkloadEnabled {
		s.podGroupStates = make(map[fwk.EntityKey]*podGroupStateSnapshot)
		for k, v := range s.snapshotBackup.podGroupStates {
			s.podGroupStates[k] = v.Clone()
		}
	}

	return nil
}

// EndMutations ends the mutation session and restores the snapshot state from before StartMutations.
// If StartMutation was not called before EndMutation, EndMutation will do nothing.
func (s *Snapshot) EndMutations() error {
	if s.snapshotBackup == nil {
		return fmt.Errorf("no mutation session started")
	}

	s.snapshotBackup.restore(s)
	s.snapshotBackup = nil
	return nil
}

// createNodeInfoMap obtains a list of pods and pivots that list into a map
// where the keys are node names and the values are the aggregated information
// for that node. It also returns the map's keys in the order of nodes, followed
// by the node names that only appear in pods, in pod order.
func createNodeInfoMap(pods []*v1.Pod, nodes []*v1.Node) (map[string]*framework.NodeInfo, []string) {
	nodeNameToInfo := make(map[string]*framework.NodeInfo)
	nodeNames := make([]string, 0, len(nodes))
	// getOrCreate is the only place that adds to nodeNameToInfo, so nodeNames
	// holds each of its keys exactly once.
	getOrCreate := func(nodeName string) *framework.NodeInfo {
		nodeInfo, ok := nodeNameToInfo[nodeName]
		if !ok {
			nodeInfo = framework.NewNodeInfo()
			nodeNameToInfo[nodeName] = nodeInfo
			nodeNames = append(nodeNames, nodeName)
		}
		return nodeInfo
	}

	imageExistenceMap := createImageExistenceMap(nodes)
	for _, node := range nodes {
		nodeInfo := getOrCreate(node.Name)
		nodeInfo.SetNode(node)
		nodeInfo.ImageStates = getNodeImageStates(node, imageExistenceMap)
	}
	for _, pod := range pods {
		getOrCreate(pod.Spec.NodeName).AddPod(pod)
	}
	return nodeNameToInfo, nodeNames
}

func createUsedPVCRefCounts(nodeInfoMap map[string]*framework.NodeInfo) map[string]int {
	usedPVCRefCounts := make(map[string]int)
	for _, nodeInfo := range nodeInfoMap {
		for pvcKey, count := range nodeInfo.PVCRefCounts {
			usedPVCRefCounts[pvcKey] += count
		}
	}
	return usedPVCRefCounts
}

// getNodeImageStates returns the given node's image states based on the given imageExistence map.
func getNodeImageStates(node *v1.Node, imageExistenceMap map[string]sets.Set[string]) map[string]*fwk.ImageStateSummary {
	imageStates := make(map[string]*fwk.ImageStateSummary)

	for _, image := range node.Status.Images {
		for _, name := range image.Names {
			imageStates[name] = &fwk.ImageStateSummary{
				Size:     image.SizeBytes,
				NumNodes: imageExistenceMap[name].Len(),
			}
		}
	}
	return imageStates
}

// createImageExistenceMap returns a map recording on which nodes the images exist, keyed by the images' names.
func createImageExistenceMap(nodes []*v1.Node) map[string]sets.Set[string] {
	imageExistenceMap := make(map[string]sets.Set[string])
	for _, node := range nodes {
		for _, image := range node.Status.Images {
			for _, name := range image.Names {
				if _, ok := imageExistenceMap[name]; !ok {
					imageExistenceMap[name] = sets.New(node.Name)
				} else {
					imageExistenceMap[name].Insert(node.Name)
				}
			}
		}
	}
	return imageExistenceMap
}

// NodeInfos returns a NodeInfoLister.
func (s *Snapshot) NodeInfos() fwk.NodeInfoLister {
	return s
}

// StorageInfos returns a StorageInfoLister.
func (s *Snapshot) StorageInfos() fwk.StorageInfoLister {
	return s
}

// PodGroupStates returns a PodGroupStateLister.
func (s *Snapshot) PodGroupStates() fwk.PodGroupStateLister {
	return &podGroupStateSnapshotLister{podGroupStates: s.podGroupStates}
}

// PodGroups returns a PodGroupLister.
func (s *Snapshot) PodGroups() fwk.PodGroupLister {
	return &podGroupSnapshotListerImpl{snapshot: s}
}

type podGroupSnapshotListerImpl struct {
	snapshot *Snapshot
}

func (l *podGroupSnapshotListerImpl) Get(namespace, name string) (*schedulingv1beta1.PodGroup, error) {
	if !l.snapshot.genericWorkloadEnabled {
		return nil, fmt.Errorf("generic workload feature gate is disabled")
	}
	key := fwk.PodGroupKey(namespace, name)
	pgs, exists := l.snapshot.podGroupStates[key]
	if !exists {
		return nil, fmt.Errorf("pod group state not found for pod group %s", key)
	}
	pg := pgs.podGroup
	if pg == nil {
		return nil, fmt.Errorf("pod group object not found for pod group %s", key)
	}
	return pg, nil
}

// CompositePodGroupStates returns a CompositePodGroupStateLister.
func (s *Snapshot) CompositePodGroupStates() fwk.CompositePodGroupStateLister {
	return &compositePodGroupStateSnapshotLister{compositePodGroupStates: s.compositePodGroupStates}
}

// CompositePodGroups returns a CompositePodGroupLister.
func (s *Snapshot) CompositePodGroups() fwk.CompositePodGroupLister {
	return &compositePodGroupSnapshotListerImpl{snapshot: s}
}

var _ fwk.CompositePodGroupLister = &compositePodGroupSnapshotListerImpl{}

type compositePodGroupSnapshotListerImpl struct {
	snapshot *Snapshot
}

func (l *compositePodGroupSnapshotListerImpl) Get(namespace string, name string) (*schedulingv1beta1.CompositePodGroup, error) {
	if !l.snapshot.compositePodGroupEnabled {
		return nil, fmt.Errorf("composite pod group feature gate is disabled")
	}
	key := fwk.CompositePodGroupKey(namespace, name)
	pgs, exists := l.snapshot.compositePodGroupStates[key]
	if !exists {
		return nil, fmt.Errorf("composite pod group not found in snapshot: %v", key)
	}
	cpg := pgs.compositePodGroup
	if cpg == nil {
		return nil, fmt.Errorf("composite pod group object not found for pod group %q", key)
	}
	return cpg, nil
}

var _ fwk.CompositePodGroupStateLister = &compositePodGroupStateSnapshotLister{}

type compositePodGroupStateSnapshotLister struct {
	compositePodGroupStates map[fwk.EntityKey]*compositePodGroupStateSnapshot
}

// Get returns the composite pod group state from the snapshot for the given pod group.
func (l *compositePodGroupStateSnapshotLister) Get(namespace string, name string) (fwk.CompositePodGroupState, error) {
	key := fwk.CompositePodGroupKey(namespace, name)
	state, ok := l.compositePodGroupStates[key]
	if !ok {
		return nil, fmt.Errorf("composite pod group state not found for pod group %s/%s", namespace, name)
	}
	return state, nil
}

var _ fwk.PodGroupStateLister = &podGroupStateSnapshotLister{}

type podGroupStateSnapshotLister struct {
	podGroupStates map[fwk.EntityKey]*podGroupStateSnapshot
}

// Get returns the pod group state from the snapshot for the given pod group.
func (l *podGroupStateSnapshotLister) Get(namespace string, podGroupName string) (fwk.PodGroupState, error) {
	key := fwk.PodGroupKey(namespace, podGroupName)
	state, ok := l.podGroupStates[key]
	if !ok {
		return nil, fmt.Errorf("pod group state not found for pod group %s/%s", namespace, podGroupName)
	}
	return state, nil
}

// NumNodesInPlacement returns the number of nodes in the snapshot for the current placement.
// If no placement is set, it returns the number of nodes in the snapshot.
// This function is not thread safe so it should be executed when no other routines can write to the snapshot.
func (s *Snapshot) NumNodesInPlacement() int {
	if s.placementNodes != nil {
		return len(s.placementNodes.placement.Nodes)
	}
	return len(s.nodeInfoList)
}

// List returns the list of nodes in the snapshot.
func (s *Snapshot) List() ([]fwk.NodeInfo, error) {
	return s.nodeInfoList, nil
}

// HavePodsWithAffinityList returns the list of nodes with at least one pod with inter-pod affinity
func (s *Snapshot) HavePodsWithAffinityList() ([]fwk.NodeInfo, error) {
	return s.havePodsWithAffinityNodeInfoList, nil
}

// HavePodsWithRequiredAntiAffinityList returns the list of nodes with at least one pod with
// required inter-pod anti-affinity
func (s *Snapshot) HavePodsWithRequiredAntiAffinityList() ([]fwk.NodeInfo, error) {
	return s.havePodsWithRequiredAntiAffinityNodeInfoList, nil
}

// HavePodsWithRequiredNonHostScopedAntiAffinityList returns the list of nodes with at least one pod with
// required inter-pod anti-affinity that has a topology key other than kubernetes.io/hostname.
// It returns an empty list and no error if the InterPodAffinityHostnameFastPath feature gate is disabled.
func (s *Snapshot) HavePodsWithRequiredNonHostScopedAntiAffinityList() ([]fwk.NodeInfo, error) {
	return s.havePodsWithRequiredNonHostScopedAntiAffinityNodeInfoList, nil
}

// Get returns the NodeInfo of the given node name.
func (s *Snapshot) Get(nodeName string) (fwk.NodeInfo, error) {
	if v, ok := s.nodeInfoMap[nodeName]; ok && v.Node() != nil {
		return v, nil
	}
	return nil, fmt.Errorf("nodeinfo not found for node name %q", nodeName)
}

func (s *Snapshot) IsPVCUsedByPods(key string) bool {
	return s.usedPVCRefCounts[key] > 0
}

// AssumePod assumes a given pod in the snapshot. In addition to adding the
// pod to its node's NodeInfo, it keeps the snapshot-wide affinity, anti-affinity
// and PVC indexes (havePodsWithAffinityNodeInfoList,
// havePodsWithRequiredAntiAffinityNodeInfoList,
// havePodsWithRequiredNonHostScopedAntiAffinityNodeInfoList, usedPVCRefCounts)
// consistent so that scheduling plugins observe up-to-date state during the pod group cycle.
// Note that havePodsWithRequiredNonHostScopedAntiAffinityNodeInfoList is only populated
// if the InterPodAffinityHostnameFastPath feature gate is enabled. If disabled, it remains
// unused. The affinity additions are recorded in assumedPodState so ForgetPod can undo
// them directly.
// ForgetPod should be called on the snapshot before syncing it with the cache.
// This function is not thread safe, so it should be executed when no other routines can write/read from the snapshot.
func (s *Snapshot) AssumePod(podInfo *framework.PodInfo) error {
	pod := podInfo.Pod
	key, err := framework.GetPodKey(pod)
	if err != nil {
		return err
	}
	nodeInfo, ok := s.nodeInfoMap[pod.Spec.NodeName]
	if !ok {
		nodeInfo = framework.NewNodeInfo()
		s.nodeInfoMap[pod.Spec.NodeName] = nodeInfo
	}
	// Calling AddPodInfo increases the Generation number of the nodeInfo.
	// Since this operation only affects the snapshot,
	// we should keep the old number to remain consistent with the cached value.
	oldGeneration := nodeInfo.Generation
	hadPodsWithAffinity := len(nodeInfo.PodsWithAffinity) > 0
	hadPodsWithRequiredAntiAffinity := len(nodeInfo.PodsWithRequiredAntiAffinity) > 0
	hadPodsWithRequiredNonHostScopedAntiAffinity := len(nodeInfo.PodsWithRequiredNonHostScopedAntiAffinity) > 0
	nodeInfo.AddPodInfo(podInfo)
	nodeInfo.Generation = oldGeneration
	// nodeInfo.AddPodInfo maintains the NodeInfo's affinity and PVC indexes;
	// the snapshot-wide indexes must be updated to match, otherwise inter-pod
	// (anti-)affinity and VolumeRestrictions plugins observe stale state.
	state := &assumedPodState{pod: pod}
	if !hadPodsWithAffinity && len(nodeInfo.PodsWithAffinity) > 0 {
		s.havePodsWithAffinityNodeInfoList = append(s.havePodsWithAffinityNodeInfoList, nodeInfo)
		state.addedToAffinityList = true
	}
	if !hadPodsWithRequiredAntiAffinity && len(nodeInfo.PodsWithRequiredAntiAffinity) > 0 {
		s.havePodsWithRequiredAntiAffinityNodeInfoList = append(s.havePodsWithRequiredAntiAffinityNodeInfoList, nodeInfo)
		state.addedToAntiAffinityList = true
	}
	if !hadPodsWithRequiredNonHostScopedAntiAffinity && len(nodeInfo.PodsWithRequiredNonHostScopedAntiAffinity) > 0 {
		s.havePodsWithRequiredNonHostScopedAntiAffinityNodeInfoList = append(s.havePodsWithRequiredNonHostScopedAntiAffinityNodeInfoList, nodeInfo)
		state.addedToNonHostScopedAntiAffinityList = true
	}
	for pvcKey := range framework.PodPVCKeys(pod) {
		s.usedPVCRefCounts[pvcKey]++
	}
	s.assumedPodStates[key] = state
	s.assumedPodKeys = append(s.assumedPodKeys, key)
	// Update the pod group state in the snapshot if the pod belongs to a pod group.
	if !s.genericWorkloadEnabled || pod.Spec.SchedulingGroup == nil {
		return nil
	}
	pgKey := fwk.PodGroupKey(pod.Namespace, *pod.Spec.SchedulingGroup.PodGroupName)
	if pgs, ok := s.podGroupStates[pgKey]; ok {
		pgs.assumePod(pod)
	}
	return nil
}

// ForgetPod forgets a given pod from the snapshot. In addition to removing
// the pod from its node's NodeInfo, it reverts the snapshot-wide index
// additions recorded by AssumePod (havePodsWithAffinityNodeInfoList,
// havePodsWithRequiredAntiAffinityNodeInfoList,
// havePodsWithRequiredNonHostScopedAntiAffinityNodeInfoList, usedPVCRefCounts).
// Reverting havePodsWithRequiredNonHostScopedAntiAffinityNodeInfoList applies only if
// the InterPodAffinityHostnameFastPath feature gate is enabled, otherwise it's skipped.
// Reverting the affinity lists relies on the LIFO Assume/Forget contract documented on
// assumedPodState.
// This function is not thread safe, so it should be executed when no other routines can write/read from the snapshot.
func (s *Snapshot) ForgetPod(logger klog.Logger, pod *v1.Pod) error {
	key, err := framework.GetPodKey(pod)
	if err != nil {
		return err
	}
	state, ok := s.assumedPodStates[key]
	if !ok {
		return fmt.Errorf("assumed pod %q not found in the snapshot", key)
	}
	delete(s.assumedPodStates, key)
	// The LIFO Assume/Forget contract (see assumedPodState) guarantees the pod
	// being forgotten is the last assumed one, so its key is popped from the end.
	if n := len(s.assumedPodKeys); n > 0 && s.assumedPodKeys[n-1] == key {
		s.assumedPodKeys = s.assumedPodKeys[:n-1]
	} else {
		utilruntime.HandleErrorWithLogger(logger, nil, "Cannot remove assumed pod key on ForgetPod: the pod is not the last assumed one", "pod", klog.KObj(pod))
	}
	assumedPod := state.pod
	nodeName := assumedPod.Spec.NodeName
	if nodeInfo, ok := s.nodeInfoMap[nodeName]; ok {
		// Calling RemovePod increases the Generation number of the nodeInfo.
		// Since this operation only affects the snapshot,
		// we should keep the old number to remain consistent with the cached value.
		oldGeneration := nodeInfo.Generation
		err := nodeInfo.RemovePod(logger, pod)
		if err != nil {
			return err
		}
		nodeInfo.Generation = oldGeneration
		// Undo only what this pod's AssumePod added to the snapshot-wide
		// indexes; the NodeInfo's own indexes are maintained by RemovePod.
		if state.addedToAffinityList {
			s.havePodsWithAffinityNodeInfoList = removeAssumedNodeInfo(logger, s.havePodsWithAffinityNodeInfoList, nodeInfo, "havePodsWithAffinityNodeInfoList", pod)
		}
		if state.addedToAntiAffinityList {
			s.havePodsWithRequiredAntiAffinityNodeInfoList = removeAssumedNodeInfo(logger, s.havePodsWithRequiredAntiAffinityNodeInfoList, nodeInfo, "havePodsWithRequiredAntiAffinityNodeInfoList", pod)
		}
		if state.addedToNonHostScopedAntiAffinityList {
			s.havePodsWithRequiredNonHostScopedAntiAffinityNodeInfoList = removeAssumedNodeInfo(logger, s.havePodsWithRequiredNonHostScopedAntiAffinityNodeInfoList, nodeInfo, "havePodsWithRequiredNonHostScopedAntiAffinityNodeInfoList", pod)
		}
		for pvcKey := range framework.PodPVCKeys(pod) {
			s.usedPVCRefCounts[pvcKey]--
			if s.usedPVCRefCounts[pvcKey] <= 0 {
				delete(s.usedPVCRefCounts, pvcKey)
			}
		}
		if len(nodeInfo.Pods) == 0 && nodeInfo.Node() == nil {
			delete(s.nodeInfoMap, nodeName)
		}
	}
	// Update the pod group state in the snapshot if the pod belongs to a pod group.
	if !s.genericWorkloadEnabled || pod.Spec.SchedulingGroup == nil {
		return nil
	}
	pgKey := fwk.PodGroupKey(assumedPod.Namespace, *assumedPod.Spec.SchedulingGroup.PodGroupName)
	if pgs, ok := s.podGroupStates[pgKey]; ok {
		pgs.forgetPod(assumedPod.UID)
	}
	return nil
}

// forgetAllAssumedPods forgets all assumed pods from the snapshot.
// This function is not thread safe, so it should be executed when no other routines can write/read from the snapshot.
func (s *Snapshot) forgetAllAssumedPods(logger klog.Logger) {
	if len(s.assumedPodStates) == 0 {
		return
	}
	logger.Error(nil, "Found assumed pods in the snapshot that were not forgotten", "assumedPodsCount", len(s.assumedPodStates))
	// Forget in reverse assume order to honor the LIFO contract that ForgetPod
	// relies on to revert the snapshot-wide indexes (see assumedPodState).
	keys := slices.Clone(s.assumedPodKeys)
	for i := len(keys) - 1; i >= 0; i-- {
		state, ok := s.assumedPodStates[keys[i]]
		if !ok {
			utilruntime.HandleErrorWithLogger(logger, nil, "Assumed pod state not found for the recorded assumed pod key", "podKey", keys[i])
			continue
		}
		if err := s.ForgetPod(logger, state.pod); err != nil {
			utilruntime.HandleErrorWithLogger(logger, err, "Failed to forget assumed pod")
		}
	}
}

// removeAssumedNodeInfo removes nodeInfo from the end of list. AssumePod only
// ever appends to these lists, and the LIFO Assume/Forget contract guarantees
// the entry added for the pod now being forgotten is the last one. If the last
// entry is not nodeInfo the contract was violated: the error is reported and
// list is returned unchanged.
func removeAssumedNodeInfo(logger klog.Logger, list []fwk.NodeInfo, nodeInfo fwk.NodeInfo, listName string, pod *v1.Pod) []fwk.NodeInfo {
	if len(list) == 0 || list[len(list)-1] != nodeInfo {
		utilruntime.HandleErrorWithLogger(logger, nil, "Cannot revert snapshot index on ForgetPod: list does not end with the assumed pod's node", "list", listName, "pod", klog.KObj(pod), "node", nodeInfo.Node().Name)
		return list
	}
	list[len(list)-1] = nil
	return list[:len(list)-1]
}

// GetPlacement returns the placement object of the currently assumed placement.
// Returns nil if no placement was assumed.
func (s *Snapshot) GetPlacement() *fwk.Placement {
	if s.placementNodes != nil {
		return s.placementNodes.placement
	}
	return nil
}

// AssumePlacement sets placement context in the snapshot.
// The snapshot should not be updated if a placement is assumed.
// The placement should be unset with ForgetPlacement once it's no longer needed.
// Subsequent calls to AssumePlacement will overwrite the previously assumed placement.
// This function should only be used by the scheduler to limit the node candidates for scheduling.
// This function is not thread safe, so it should be executed when no other routines can write/read from the snapshot.
func (s *Snapshot) AssumePlacement(placement *fwk.Placement) error {
	if placement == nil {
		s.ForgetPlacement()
		return nil
	}
	if len(placement.Nodes) == len(s.nodeInfoList) {
		// All nodes in placement, meaning we can treat it the same as no placement and avoid copying the buffer.
		s.ForgetPlacement()
		return nil
	}
	s.placementNodes = &placementNodes{
		placement:   placement,
		nodeInfoSet: sets.New[string](),
	}
	for _, node := range placement.Nodes {
		snapshotNode, ok := s.nodeInfoMap[node.Node().Name]
		if !ok {
			s.ForgetPlacement()
			return fmt.Errorf("node %s in placement is not present in snapshot", node.Node().Name)
		}
		if snapshotNode != node {
			s.ForgetPlacement()
			return fmt.Errorf("node %s in placement is not the same instance as in the snapshot", node.Node().Name)
		}
		s.placementNodes.nodeInfoSet.Insert(node.Node().Name)
	}
	return nil
}

// ForgetPlacement clears placement.
// This function should only be used by the scheduler once the pods have been considered for that placement.
// This function is not thread safe, so it should be executed when no other routines can write/read from the snapshot.
func (s *Snapshot) ForgetPlacement() {
	s.placementNodes = nil
}

// GetNodeInPlacement returns the NodeInfo of the given node name within the current placement.
// If no placement is set, this is equivalent to Get.
// Placement is typically set in the pod group scheduling cycle.
// This function should only be used by the scheduler to limit the node candidates for scheduling.
// Plugins normally do not need this information.
// This function is not thread safe so it should be executed when no other routines can write to the snapshot.
func (s *Snapshot) GetNodeInPlacement(nodeName string) (fwk.NodeInfo, error) {
	if s.placementNodes == nil || s.placementNodes.nodeInfoSet.Has(nodeName) {
		return s.Get(nodeName)
	}
	return nil, fmt.Errorf("node %q not found in placement", nodeName)
}

// ListNodesInPlacement returns the list of nodes in the snapshot within the current placement.
// If no placement is set, this is equivalent to List.
// Placement is typically set in the pod group scheduling cycle.
// This function should only be used by the scheduler to limit the node candidates for scheduling.
// Plugins normally do not need this information.
// This function is not thread safe so it should be executed when no other routines can write to the snapshot.
func (s *Snapshot) ListNodesInPlacement() ([]fwk.NodeInfo, error) {
	if s.placementNodes == nil {
		return s.List()
	}
	return s.placementNodes.placement.Nodes, nil
}

// AddPod adds a pod to the snapshot.
// AddPod should be called only if the mutation was started via StartMutations.
// Compared to the AssumePod() function, the AddPod does not have to be reverted
// via RemovePod(). The state will be reverted when EndMutation is called.
// This function is not thread safe, so it should be executed when no other routines can write/read from the snapshot.
func (s *Snapshot) AddPod(podInfo fwk.PodInfo, nodeName string) error {
	if s.snapshotBackup == nil {
		return fmt.Errorf("AddPod() called outside of mutation session")
	}
	return s.addPod(podInfo, nodeName)
}

// AddPodOutsideMutations adds a pod to the snapshot outside of a mutation session.
// It updates the same state as AddPod, but keeps the Generation number of the NodeInfo, like AssumePod does.
// The node is taken from pod.Spec.NodeName, so the pod has to be bound.
// It returns an error if a mutation session is in progress, if the pod has no UID, if the pod is not bound,
// if its node is not in the snapshot or if the pod is already assumed in the snapshot.
// The change is not reverted by EndMutations or Cache.UpdateSnapshot.
// The caller must revert it via RemovePodOutsideMutations before calling Cache.UpdateSnapshot.
// TODO(#144852): fix ForgetPod. If this function is called between AssumePod and ForgetPod of a pod,
// ForgetPod can leave the snapshot-wide affinity lists wrong, even when the change is reverted first.
// NOTE: this function is meant to be used by tests and simulation library ONLY.
// This function is not thread safe, so it should be executed when no other routines can write/read from the snapshot.
func (s *Snapshot) AddPodOutsideMutations(podInfo fwk.PodInfo) error {
	if s.snapshotBackup != nil {
		return fmt.Errorf("AddPodOutsideMutations() called inside of mutation session")
	}
	pod := podInfo.GetPod()
	// A pod without a UID could be added, but not removed afterwards.
	key, err := framework.GetPodKey(pod)
	if err != nil {
		return err
	}
	// The pod is already on its node, and only ForgetPod can take it out.
	if _, ok := s.assumedPodStates[key]; ok {
		return fmt.Errorf("pod %s is already assumed in the snapshot", klog.KObj(pod))
	}
	nodeName := pod.Spec.NodeName
	if nodeName == "" {
		return fmt.Errorf("pod %s is not bound to a node", klog.KObj(pod))
	}
	nodeInfo, ok := s.nodeInfoMap[nodeName]
	if !ok || nodeInfo.Node() == nil {
		return fmt.Errorf("node %q not found in the snapshot", nodeName)
	}
	// Adding the pod increases the Generation number of the nodeInfo.
	// Since this operation only affects the snapshot,
	// we should keep the old number to remain consistent with the cached value.
	oldGeneration := nodeInfo.Generation
	err = s.addPod(podInfo, nodeName)
	nodeInfo.Generation = oldGeneration
	return err
}

// addPod adds a pod to the given node and updates the snapshot-wide indexes and the pod group state to match.
func (s *Snapshot) addPod(podInfo fwk.PodInfo, nodeName string) error {
	nodeInfo, ok := s.nodeInfoMap[nodeName]
	if !ok {
		nodeInfo = framework.NewNodeInfo()
		s.nodeInfoMap[nodeName] = nodeInfo
	}

	hadPodsWithAffinity := len(nodeInfo.PodsWithAffinity) > 0
	hadPodsWithRequiredAntiAffinity := len(nodeInfo.PodsWithRequiredAntiAffinity) > 0
	hadPodsWithRequiredNonHostScopedAntiAffinity := len(nodeInfo.PodsWithRequiredNonHostScopedAntiAffinity) > 0

	pod := podInfo.GetPod()
	nodeInfo.AddPodInfo(podInfo)

	// nodeInfo.AddPodInfo maintains the NodeInfo's affinity and PVC indexes;
	// the snapshot-wide indexes must be updated to match, otherwise inter-pod
	// (anti-)affinity and VolumeRestrictions plugins observe stale state.
	if !hadPodsWithAffinity && len(nodeInfo.PodsWithAffinity) > 0 {
		s.havePodsWithAffinityNodeInfoList = append(s.havePodsWithAffinityNodeInfoList, nodeInfo)
	}
	if !hadPodsWithRequiredAntiAffinity && len(nodeInfo.PodsWithRequiredAntiAffinity) > 0 {
		s.havePodsWithRequiredAntiAffinityNodeInfoList = append(s.havePodsWithRequiredAntiAffinityNodeInfoList, nodeInfo)
	}
	if !hadPodsWithRequiredNonHostScopedAntiAffinity && len(nodeInfo.PodsWithRequiredNonHostScopedAntiAffinity) > 0 {
		s.havePodsWithRequiredNonHostScopedAntiAffinityNodeInfoList = append(s.havePodsWithRequiredNonHostScopedAntiAffinityNodeInfoList, nodeInfo)
	}

	for pvcKey := range framework.PodPVCKeys(pod) {
		s.usedPVCRefCounts[pvcKey]++
	}

	if s.genericWorkloadEnabled && pod.Spec.SchedulingGroup != nil {
		pgKey := fwk.PodGroupKey(pod.Namespace, *pod.Spec.SchedulingGroup.PodGroupName)
		s.getOrCreatePodGroupState(pgKey).addPod(pod)
	}

	return nil
}

// RemovePod removes a pod from the snapshot.
// RemovePod should be called only if the mutation was started via StartMutation.
// The state will be reverted when EndMutation is called.
// This function is not thread safe, so it should be executed when no other routines can write/read from the snapshot.
func (s *Snapshot) RemovePod(logger klog.Logger, pod *v1.Pod, nodeName string) error {
	if s.snapshotBackup == nil {
		return fmt.Errorf("RemovePod() called outside of mutation session")
	}
	return s.removePod(logger, pod, nodeName)
}

// RemovePodOutsideMutations removes a pod from the snapshot outside of a mutation session.
// It updates the same state as RemovePod, but keeps the Generation number of the NodeInfo, like ForgetPod does.
// The node is taken from pod.Spec.NodeName, so the pod has to be bound.
// It returns an error if a mutation session is in progress, if the pod is not bound,
// if its node is not in the snapshot or if the pod is assumed in the snapshot (use ForgetPod for it).
// The change is not reverted by EndMutations or Cache.UpdateSnapshot.
// The caller must revert it via AddPodOutsideMutations before calling Cache.UpdateSnapshot.
// TODO(#144852): fix ForgetPod. If this function is called between AssumePod and ForgetPod of a pod,
// ForgetPod can leave the snapshot-wide affinity lists wrong, even when the change is reverted first.
// NOTE: this function is meant to be used by tests and simulation library ONLY.
// This function is not thread safe, so it should be executed when no other routines can write/read from the snapshot.
func (s *Snapshot) RemovePodOutsideMutations(logger klog.Logger, pod *v1.Pod) error {
	if s.snapshotBackup != nil {
		return fmt.Errorf("RemovePodOutsideMutations() called inside of mutation session")
	}
	key, err := framework.GetPodKey(pod)
	if err != nil {
		return err
	}
	// ForgetPod needs the pod on its node to revert what AssumePod recorded for it.
	if _, ok := s.assumedPodStates[key]; ok {
		return fmt.Errorf("pod %s is assumed in the snapshot, use ForgetPod to remove it", klog.KObj(pod))
	}
	nodeName := pod.Spec.NodeName
	if nodeName == "" {
		return fmt.Errorf("pod %s is not bound to a node", klog.KObj(pod))
	}
	nodeInfo, ok := s.nodeInfoMap[nodeName]
	if !ok || nodeInfo.Node() == nil {
		return fmt.Errorf("node %q not found in the snapshot", nodeName)
	}
	// Removing the pod increases the Generation number of the nodeInfo.
	// Since this operation only affects the snapshot,
	// we should keep the old number to remain consistent with the cached value.
	oldGeneration := nodeInfo.Generation
	if err := s.removePod(logger, pod, nodeName); err != nil {
		return err
	}
	nodeInfo.Generation = oldGeneration
	return nil
}

// removePod removes a pod from the given node and updates the snapshot-wide indexes and the pod group state to match.
func (s *Snapshot) removePod(logger klog.Logger, pod *v1.Pod, nodeName string) error {
	nodeInfo, ok := s.nodeInfoMap[nodeName]
	if !ok {
		return fmt.Errorf("node %q not found in the snapshot", nodeName)
	}

	hadPodsWithAffinity := len(nodeInfo.PodsWithAffinity) > 0
	hadPodsWithRequiredAntiAffinity := len(nodeInfo.PodsWithRequiredAntiAffinity) > 0
	hadPodsWithRequiredNonHostScopedAntiAffinity := len(nodeInfo.PodsWithRequiredNonHostScopedAntiAffinity) > 0

	if err := nodeInfo.RemovePod(logger, pod); err != nil {
		return err
	}

	havePodsWithAffinity := len(nodeInfo.PodsWithAffinity) > 0
	havePodsWithRequiredAntiAffinity := len(nodeInfo.PodsWithRequiredAntiAffinity) > 0
	havePodsWithRequiredNonHostScopedAntiAffinity := len(nodeInfo.PodsWithRequiredNonHostScopedAntiAffinity) > 0

	if hadPodsWithAffinity && !havePodsWithAffinity {
		s.havePodsWithAffinityNodeInfoList = removeNodeInfoFromList(logger, s.havePodsWithAffinityNodeInfoList, nodeInfo)
	}
	if hadPodsWithRequiredAntiAffinity && !havePodsWithRequiredAntiAffinity {
		s.havePodsWithRequiredAntiAffinityNodeInfoList = removeNodeInfoFromList(logger, s.havePodsWithRequiredAntiAffinityNodeInfoList, nodeInfo)
	}
	if hadPodsWithRequiredNonHostScopedAntiAffinity && !havePodsWithRequiredNonHostScopedAntiAffinity {
		s.havePodsWithRequiredNonHostScopedAntiAffinityNodeInfoList = removeNodeInfoFromList(logger, s.havePodsWithRequiredNonHostScopedAntiAffinityNodeInfoList, nodeInfo)
	}
	for pvcKey := range framework.PodPVCKeys(pod) {
		s.usedPVCRefCounts[pvcKey]--
		if s.usedPVCRefCounts[pvcKey] <= 0 {
			delete(s.usedPVCRefCounts, pvcKey)
		}
	}

	if s.genericWorkloadEnabled && pod.Spec.SchedulingGroup != nil {
		pgKey := fwk.PodGroupKey(pod.Namespace, *pod.Spec.SchedulingGroup.PodGroupName)
		if pgs, ok := s.podGroupStates[pgKey]; ok {
			pgs.deletePod(pod.UID)
			if pgs.empty() {
				delete(s.podGroupStates, pgKey)
			}
		}
	}

	if len(nodeInfo.Pods) == 0 && nodeInfo.Node() == nil {
		delete(s.nodeInfoMap, nodeName)
	}
	return nil
}

// removeNodeInfoFromList quickly removes a NodeInfo from a list without respecting the order of the list.
func removeNodeInfoFromList(logger klog.Logger, list []fwk.NodeInfo, nodeInfoToRemove fwk.NodeInfo) []fwk.NodeInfo {
	for i, nodeInfo := range list {
		if nodeInfo == nodeInfoToRemove {
			list[i] = list[len(list)-1]
			list[len(list)-1] = nil
			return list[:len(list)-1]
		}
	}
	logger.Error(nil, "NodeInfo not found in the list", "nodeInfo", nodeInfoToRemove)
	return list
}

// AddGenericPodGroup adds generic pod group object to the snapshot,
// linking it to its parent composite pod group if CompositePodGroup is enabled.
// NOTE: this function is meant to be use by tests and simulation library ONLY.
func (s *Snapshot) AddGenericPodGroup(genericPodGroup *fwk.GenericPodGroup) error {
	key := genericPodGroup.GetKey()

	switch genericPodGroup.GetType() {
	case fwk.PodGroupKeyType:
		pgs := s.getOrCreatePodGroupState(key)
		if pgs.podGroup != nil {
			return fmt.Errorf("pod group %s already exists in snapshot", key)
		}
		pgs.setPodGroup(genericPodGroup.PodGroup)
	case fwk.CompositePodGroupKeyType:
		cpgs := s.getOrCreateCompositePodGroupState(key)
		if cpgs.compositePodGroup != nil {
			return fmt.Errorf("composite pod group %s already exists in snapshot", key)
		}
		cpgs.setCompositePodGroup(genericPodGroup.CompositePodGroup)
	default:
		return fmt.Errorf("unsupported generic pod group type %q for %s", genericPodGroup.GetType(), key)
	}

	if s.compositePodGroupEnabled {
		if parentKey, hasParent := genericPodGroup.GetParentKey(); hasParent {
			parent := s.getOrCreateCompositePodGroupState(parentKey)
			parent.addChild(key)
		}
	}

	return nil
}

// RemoveGenericPodGroup removes a generic pod group object from the snapshot,
// unlinking it from its parent composite pod group if CompositePodGroup is enabled.
// NOTE: this function is meant to be use by simulation library ONLY.
func (s *Snapshot) RemoveGenericPodGroup(gpg *fwk.GenericPodGroup) error {
	key := gpg.GetKey()

	switch gpg.GetType() {
	case fwk.PodGroupKeyType:
		pgs, exists := s.podGroupStates[key]
		if !exists || pgs.podGroup == nil {
			return fmt.Errorf("pod group %s not found in snapshot", key)
		}
		pgs.removePodGroup()
		if pgs.empty() {
			delete(s.podGroupStates, key)
		}
	case fwk.CompositePodGroupKeyType:
		cpgs, exists := s.compositePodGroupStates[key]
		if !exists || cpgs.compositePodGroup == nil {
			return fmt.Errorf("composite pod group %s not found in snapshot", key)
		}
		cpgs.removeCompositePodGroup()
		if cpgs.empty() {
			delete(s.compositePodGroupStates, key)
		}
	default:
		return fmt.Errorf("unsupported generic pod group type %q for %s", gpg.GetType(), key)
	}

	if s.compositePodGroupEnabled {
		if parentKey, hasParent := gpg.GetParentKey(); hasParent {
			if parent, exists := s.compositePodGroupStates[parentKey]; exists {
				parent.removeChild(key)
				if parent.empty() {
					delete(s.compositePodGroupStates, parentKey)
				}
			}
		}
	}

	return nil
}

// AddPodGroupMember adds the pod to its pod group state in the snapshot,
// creating the state if it does not exist yet.
// Depending on the NodeName, the pod is tracked as either assigned or unscheduled.
// It returns an error if the pod is already in its pod group state.
// The pod is stored by reference and must not be mutated afterwards.
// The change only affects the snapshot and is reverted by the next Cache.UpdateSnapshot.
// NOTE: this function is meant to be used by tests and simulation library ONLY.
// This function is not thread safe, so it should be executed when no other routines can write/read from the snapshot.
func (s *Snapshot) AddPodGroupMember(pod *v1.Pod) error {
	if !s.genericWorkloadEnabled {
		return fmt.Errorf("generic workload feature gate is disabled")
	}
	key, err := podGroupKeyOf(pod)
	if err != nil {
		return err
	}
	pgs := s.getOrCreatePodGroupState(key)
	if _, ok := pgs.allPods[pod.UID]; ok {
		return fmt.Errorf("pod %s already exists in pod group state %s", klog.KObj(pod), key)
	}
	pgs.addPod(pod)
	return nil
}

// UpdatePodGroupMember updates the pod in its pod group state in the snapshot.
// In case of binding, it moves the pod to the assigned pods.
// It returns an error if oldPod and newPod differ in UID or pod group, if oldPod's node differs
// from the stored pod's, or if an assigned pod would be moved to another node or unbound.
// newPod is stored by reference and must not be mutated afterwards.
// The change only affects the snapshot and is reverted by the next Cache.UpdateSnapshot.
// NOTE: this function is meant to be used by tests and simulation library ONLY.
// This function is not thread safe, so it should be executed when no other routines can write/read from the snapshot.
func (s *Snapshot) UpdatePodGroupMember(oldPod, newPod *v1.Pod) error {
	if !s.genericWorkloadEnabled {
		return fmt.Errorf("generic workload feature gate is disabled")
	}
	oldKey, err := podGroupKeyOf(oldPod)
	if err != nil {
		return err
	}
	key, err := podGroupKeyOf(newPod)
	if err != nil {
		return err
	}
	if oldPod.UID != newPod.UID {
		return fmt.Errorf("old pod does not match pod %s: it has a different UID", klog.KObj(newPod))
	}
	if oldKey != key {
		return fmt.Errorf("cannot move pod %s from pod group %s to %s", klog.KObj(newPod), oldKey, key)
	}
	pgs, err := s.podGroupStateWithMember(key, newPod)
	if err != nil {
		return err
	}
	storedPod := pgs.allPods[newPod.UID]
	if oldPod.Spec.NodeName != storedPod.Spec.NodeName {
		return fmt.Errorf("old pod node %q does not match stored pod node %q for pod %s", oldPod.Spec.NodeName, storedPod.Spec.NodeName, klog.KObj(newPod))
	}
	if storedPod.Spec.NodeName != "" && storedPod.Spec.NodeName != newPod.Spec.NodeName {
		return fmt.Errorf("cannot change node of assigned pod %s from %q to %q", klog.KObj(newPod), storedPod.Spec.NodeName, newPod.Spec.NodeName)
	}
	pgs.updatePod(storedPod, newPod)
	return nil
}

// RemovePodGroupMember removes the pod from its pod group state in the snapshot,
// deleting the state once it has neither pods nor a PodGroup object.
// The change only affects the snapshot and is reverted by the next Cache.UpdateSnapshot.
// NOTE: this function is meant to be used by tests and simulation library ONLY.
// This function is not thread safe, so it should be executed when no other routines can write/read from the snapshot.
func (s *Snapshot) RemovePodGroupMember(pod *v1.Pod) error {
	if !s.genericWorkloadEnabled {
		return fmt.Errorf("generic workload feature gate is disabled")
	}
	key, err := podGroupKeyOf(pod)
	if err != nil {
		return err
	}
	pgs, err := s.podGroupStateWithMember(key, pod)
	if err != nil {
		return err
	}
	pgs.deletePod(pod.UID)
	if pgs.empty() {
		delete(s.podGroupStates, key)
	}
	return nil
}

// podGroupKeyOf returns the key of the pod group that the pod belongs to.
func podGroupKeyOf(pod *v1.Pod) (fwk.EntityKey, error) {
	if len(pod.UID) == 0 {
		return fwk.EntityKey{}, fmt.Errorf("pod %s has an empty UID", klog.KObj(pod))
	}
	if pod.Spec.SchedulingGroup == nil || pod.Spec.SchedulingGroup.PodGroupName == nil {
		return fwk.EntityKey{}, fmt.Errorf("pod %s does not belong to a pod group", klog.KObj(pod))
	}
	return fwk.PodGroupKey(pod.Namespace, *pod.Spec.SchedulingGroup.PodGroupName), nil
}

// podGroupStateWithMember returns the pod group state with the given key, provided that it contains the pod.
func (s *Snapshot) podGroupStateWithMember(key fwk.EntityKey, pod *v1.Pod) (*podGroupStateSnapshot, error) {
	pgs, ok := s.podGroupStates[key]
	if !ok {
		return nil, fmt.Errorf("pod group state %s not found in snapshot", key)
	}
	// updatePod on an unknown pod would track it in allPods only, outside of any of the state sets.
	if _, ok := pgs.allPods[pod.UID]; !ok {
		return nil, fmt.Errorf("pod %s not found in pod group state %s", klog.KObj(pod), key)
	}
	return pgs, nil
}

func (s *Snapshot) getOrCreatePodGroupState(key fwk.EntityKey) *podGroupStateSnapshot {
	pgs, exists := s.podGroupStates[key]
	if !exists {
		pgs = &podGroupStateSnapshot{podGroupStateData: newPodGroupStateData()}
		s.podGroupStates[key] = pgs
	}
	return pgs
}

func (s *Snapshot) getOrCreateCompositePodGroupState(key fwk.EntityKey) *compositePodGroupStateSnapshot {
	cpgs, exists := s.compositePodGroupStates[key]
	if !exists {
		cpgs = &compositePodGroupStateSnapshot{compositePodGroupStateData: newCompositePodGroupStateData()}
		s.compositePodGroupStates[key] = cpgs
	}
	return cpgs
}
