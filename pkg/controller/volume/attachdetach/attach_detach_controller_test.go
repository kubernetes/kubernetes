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

package attachdetach

import (
	"context"
	"fmt"
	"runtime"
	"slices"
	"sync"
	"testing"
	"time"

	v1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/client-go/informers"
	"k8s.io/client-go/kubernetes/fake"
	kcache "k8s.io/client-go/tools/cache"
	"k8s.io/ktesting"
	"k8s.io/kubernetes/pkg/controller"
	"k8s.io/kubernetes/pkg/controller/volume/attachdetach/cache"
	controllervolumetesting "k8s.io/kubernetes/pkg/controller/volume/attachdetach/testing"
	"k8s.io/kubernetes/pkg/volume"
	"k8s.io/kubernetes/pkg/volume/csi"
	volumetesting "k8s.io/kubernetes/pkg/volume/testing"
	"k8s.io/kubernetes/pkg/volume/util"
)

const (
	intreePDUniqueNamePrefix = "kubernetes.io/gce-pd/"
	csiPDUniqueNamePrefix    = "kubernetes.io/csi/pd.csi.storage.gke.io^projects/UNSPECIFIED/zones/UNSPECIFIED/disks/"
)

func createADC(t testing.TB, tCtx ktesting.TContext, fakeKubeClient *fake.Clientset,
	informerFactory informers.SharedInformerFactory, plugins []volume.VolumePlugin) *attachDetachController {

	adcObj, err := NewAttachDetachController(
		tCtx,
		fakeKubeClient,
		informerFactory.Core().V1().Pods(),
		informerFactory.Core().V1().Nodes(),
		informerFactory.Core().V1().PersistentVolumeClaims(),
		informerFactory.Core().V1().PersistentVolumes(),
		informerFactory.Storage().V1().CSINodes(),
		informerFactory.Storage().V1().CSIDrivers(),
		informerFactory.Storage().V1().VolumeAttachments(),
		plugins,
		nil, /* prober */
		false,
		1*time.Second,
		false,
		DefaultTimerConfig,
	)

	if err != nil {
		t.Fatalf("Run failed with error. Expected: <no error> Actual: <%v>", err)
	}
	return adcObj.(*attachDetachController)
}

func Test_NewAttachDetachController_Positive(t *testing.T) {
	tCtx := ktesting.Init(t)

	// Arrange
	fakeKubeClient := controllervolumetesting.CreateTestClient(tCtx.Logger())
	informerFactory := informers.NewSharedInformerFactory(fakeKubeClient, controller.NoResyncPeriodFunc())

	// Act
	createADC(t, tCtx, fakeKubeClient, informerFactory, nil)
}

func Test_AttachDetachControllerStateOfWorldPopulators_Positive(t *testing.T) {
	tCtx := ktesting.Init(t)
	logger := tCtx.Logger()

	// Arrange
	fakeKubeClient := controllervolumetesting.CreateTestClient(logger)
	informerFactory := informers.NewSharedInformerFactory(fakeKubeClient, controller.NoResyncPeriodFunc())

	var plugins []volume.VolumePlugin
	plugins = append(plugins, controllervolumetesting.CreateTestPlugin(false)...)
	plugins = append(plugins, csi.ProbeVolumePlugins()...)

	adc := createADC(t, tCtx, fakeKubeClient, informerFactory, plugins)

	// Act
	informerFactory.StartWithContext(tCtx)
	informerFactory.WaitForCacheSyncWithContext(tCtx)

	err := adc.populateActualStateOfWorld(logger)
	if err != nil {
		t.Fatalf("Run failed with error. Expected: <no error> Actual: <%v>", err)
	}

	err = adc.populateDesiredStateOfWorld(logger)
	if err != nil {
		t.Fatalf("Run failed with error. Expected: <no error> Actual: %v", err)
	}

	// Test the ActualStateOfWorld contains all the node volumes
	nodes, err := adc.nodeLister.List(labels.Everything())
	if err != nil {
		t.Fatalf("Failed to list nodes in indexer. Expected: <no error> Actual: %v", err)
	}

	for _, node := range nodes {
		nodeName := types.NodeName(node.Name)
		inUseVolumes := sets.New(node.Status.VolumesInUse...)
		allAttachedVolumes := map[v1.UniqueVolumeName]cache.AttachedVolume{}
		for _, v := range adc.actualStateOfWorld.GetAttachedVolumesForNode(nodeName) {
			allAttachedVolumes[v.VolumeName] = v
		}

		for _, attachedVolume := range node.Status.VolumesAttached {
			attachedState := adc.actualStateOfWorld.GetAttachState(attachedVolume.Name, nodeName)
			if attachedState != cache.AttachStateAttached {
				t.Fatalf("Run failed with error. Node %s, volume %s not found", nodeName, attachedVolume.Name)
			}
			inUse := inUseVolumes.Has(attachedVolume.Name)
			mounted := allAttachedVolumes[attachedVolume.Name].MountedByNode
			if mounted != inUse {
				t.Fatalf("Node %s, volume %s MountedByNode %v unexpected", nodeName, attachedVolume.Name, mounted)
			}
		}
	}

	pods, err := adc.podLister.List(labels.Everything())
	if err != nil {
		t.Fatalf("Run failed with error. Expected: <no error> Actual: %v", err)
	}
	for _, pod := range pods {
		// All pods in fakeKubeClient have only one volume and share the same volume.
		// pdName is the part of the translated volume name after csi migration.
		volumeName := v1.UniqueVolumeName(csiPDUniqueNamePrefix + "pdName")
		nodeName := types.NodeName(pod.Spec.NodeName)
		found := adc.desiredStateOfWorld.VolumeExists(volumeName, nodeName)
		if !found {
			t.Fatalf("Run failed with error. Volume %s, node %s not found in DesiredStateOfWorld",
				pod.Spec.Volumes[0].Name,
				pod.Spec.NodeName)
		}
	}
}

func largeClusterClient(t testing.TB, numNodes int) *fake.Clientset {
	// Arrange
	fakeKubeClient := fake.NewSimpleClientset()

	// populate numNodes nodes, each with 100 volumes
	for i := 0; i < numNodes; i++ {
		nodeName := fmt.Sprintf("node-%d", i)
		node := &v1.Node{
			ObjectMeta: metav1.ObjectMeta{
				Name: nodeName,
				Labels: map[string]string{
					"name": nodeName,
				},
				Annotations: map[string]string{
					util.ControllerManagedAttachAnnotation: "true",
				},
			},
		}
		for j := 0; j < 100; j++ {
			volumeName := v1.UniqueVolumeName(fmt.Sprintf("test-volume/vol-%d-%d", i, j))
			node.Status.VolumesAttached = append(node.Status.VolumesAttached, v1.AttachedVolume{
				Name:       volumeName,
				DevicePath: fmt.Sprintf("/dev/disk/by-id/vol-%d-%d", i, j),
			})
			node.Status.VolumesInUse = append(node.Status.VolumesInUse, volumeName)
			_, err := fakeKubeClient.CoreV1().PersistentVolumes().Create(context.Background(), &v1.PersistentVolume{
				ObjectMeta: metav1.ObjectMeta{
					Name: fmt.Sprintf("vol-%d-%d", i, j),
				},
			}, metav1.CreateOptions{})
			if err != nil {
				t.Fatalf("failed to create PV: %v", err)
			}
		}
		_, err := fakeKubeClient.CoreV1().Nodes().Create(context.Background(), node, metav1.CreateOptions{})
		if err != nil {
			t.Fatalf("failed to create node: %v", err)
		}
	}

	return fakeKubeClient
}

func BenchmarkPopulateActualStateOfWorld(b *testing.B) {
	fakeKubeClient := largeClusterClient(b, 10000)
	informerFactory := informers.NewSharedInformerFactory(fakeKubeClient, controller.NoResyncPeriodFunc())

	tCtx := ktesting.Init(b)
	adc := createADC(b, tCtx, fakeKubeClient, informerFactory, nil)

	// Act
	informerFactory.StartWithContext(tCtx)
	informerFactory.WaitForCacheSyncWithContext(tCtx)

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		err := adc.populateActualStateOfWorld(tCtx.Logger())
		if err != nil {
			b.Fatalf("Run failed with error. Expected: <no error> Actual: <%v>", err)
		}
	}
}

func BenchmarkNodeUpdate(b *testing.B) {
	fakeKubeClient := largeClusterClient(b, 3000)
	informerFactory := informers.NewSharedInformerFactory(fakeKubeClient, controller.NoResyncPeriodFunc())

	tCtx := ktesting.Init(b)
	logger := tCtx.Logger()
	adc := createADC(b, tCtx, fakeKubeClient, informerFactory, nil)

	informerFactory.StartWithContext(tCtx)
	informerFactory.WaitForCacheSyncWithContext(tCtx)

	err := adc.populateActualStateOfWorld(logger.V(2))
	if err != nil {
		b.Fatalf("Run failed with error. Expected: <no error> Actual: <%v>", err)
	}

	node, err := fakeKubeClient.CoreV1().Nodes().Get(context.Background(), "node-123", metav1.GetOptions{})
	if err != nil {
		b.Fatalf("Run failed with error. Expected: <no error> Actual: <%v>", err)
	}
	// Act
	runtime.GC()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		adc.nodeUpdate(logger, node, node)
	}
}

func Test_AttachDetachControllerRecovery(t *testing.T) {
	testCases := []struct {
		testName   string
		extraPods1 []*v1.Pod
		extraPods2 []*v1.Pod
	}{
		{
			testName: "No extra pods",
		},
		{
			testName:   "Add a new pod between ASW and DSW ppoulators",
			extraPods1: []*v1.Pod{controllervolumetesting.NewPodWithVolume("newpod-1", "volumeName2", "mynode-1")},
		},
		{
			testName:   "Add a new pod between DSW ppoulator and reconciler run",
			extraPods2: []*v1.Pod{controllervolumetesting.NewPodWithVolume("newpod-1", "volumeName2", "mynode-1")},
		},
		{
			testName: "Add a new pod between ASW and DSW ppoulators and another between DSW ppoulator and reconciler run",
			// All the pods share the same underlying volume, including pre-existing pods. It means that the volume
			// will be translated to the same persistent volume name. But each "extra pods" is running on a different node.
			// So the expected attached volumes should be 1+extraPodsNum.
			extraPods1: []*v1.Pod{controllervolumetesting.NewPodWithVolume("newpod-1", "volumeName2", "mynode-1")},
			extraPods2: []*v1.Pod{controllervolumetesting.NewPodWithVolume("newpod-2", "volumeName3", "mynode-2")},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.testName, func(t *testing.T) {
			t.Parallel()
			attachDetachRecoveryTestCase(t, tc.extraPods1, tc.extraPods2)
		})
	}
}

func attachDetachRecoveryTestCase(t *testing.T, extraPods1 []*v1.Pod, extraPods2 []*v1.Pod) {
	tCtx := ktesting.Init(t)
	logger := tCtx.Logger()

	fakeKubeClient := controllervolumetesting.CreateTestClient(logger)
	informerFactory := informers.NewSharedInformerFactory(fakeKubeClient, time.Second*1)
	plugins := controllervolumetesting.CreateTestPlugin(true)
	var prober volume.DynamicPluginProber = nil // TODO (#51147) inject mock
	nodeInformer := informerFactory.Core().V1().Nodes().Informer()
	csiNodeInformer := informerFactory.Storage().V1().CSINodes().Informer()
	podInformer := informerFactory.Core().V1().Pods().Informer()
	var podsNum, extraPodsNum, nodesNum, i int

	// Create the controller
	var wg sync.WaitGroup
	tCtx.Cleanup(wg.Wait)

	adcObj, err := NewAttachDetachController(
		tCtx,
		fakeKubeClient,
		informerFactory.Core().V1().Pods(),
		informerFactory.Core().V1().Nodes(),
		informerFactory.Core().V1().PersistentVolumeClaims(),
		informerFactory.Core().V1().PersistentVolumes(),
		informerFactory.Storage().V1().CSINodes(),
		informerFactory.Storage().V1().CSIDrivers(),
		informerFactory.Storage().V1().VolumeAttachments(),
		plugins,
		prober,
		false,
		1*time.Second,
		false,
		DefaultTimerConfig,
	)

	if err != nil {
		t.Fatalf("Run failed with error. Expected: <no error> Actual: <%v>", err)
	}

	adc := adcObj.(*attachDetachController)

	pods, err := fakeKubeClient.CoreV1().Pods(v1.NamespaceAll).List(tCtx, metav1.ListOptions{})
	if err != nil {
		t.Fatalf("Run failed with error. Expected: <no error> Actual: %v", err)
	}

	for _, pod := range pods.Items {
		_ = podInformer.GetIndexer().Add(&pod)
		podsNum++
	}
	nodes, err := fakeKubeClient.CoreV1().Nodes().List(tCtx, metav1.ListOptions{})
	if err != nil {
		t.Fatalf("Run failed with error. Expected: <no error> Actual: %v", err)
	}
	for _, node := range nodes.Items {
		_ = nodeInformer.GetIndexer().Add(&node)
		nodesNum++
	}

	csiNodes, err := fakeKubeClient.StorageV1().CSINodes().List(tCtx, metav1.ListOptions{})
	if err != nil {
		t.Fatalf("Run failed with error. Expected: <no error> Actual: %v", err)
	}
	for _, csiNode := range csiNodes.Items {
		_ = csiNodeInformer.GetIndexer().Add(&csiNode)
	}

	informerFactory.StartWithContext(tCtx)

	if !kcache.WaitForNamedCacheSyncWithContext(tCtx,
		informerFactory.Core().V1().Pods().Informer().HasSynced,
		informerFactory.Core().V1().Nodes().Informer().HasSynced,
		informerFactory.Storage().V1().CSINodes().Informer().HasSynced) {
		t.Fatalf("Error waiting for the informer caches to sync")
	}

	// Make sure the nodes and pods are in the informer cache
	i = 0
	nodeList, err := informerFactory.Core().V1().Nodes().Lister().List(labels.Everything())
	for len(nodeList) < nodesNum {
		if err != nil {
			t.Fatalf("Error getting list of nodes %v", err)
		}
		if i > 100 {
			t.Fatalf("Time out while waiting for the node informer sync: found %d nodes, expected %d nodes", len(nodeList), nodesNum)
		}
		time.Sleep(100 * time.Millisecond)
		nodeList, err = informerFactory.Core().V1().Nodes().Lister().List(labels.Everything())
		i++
	}
	i = 0
	podList, err := informerFactory.Core().V1().Pods().Lister().List(labels.Everything())
	for len(podList) < podsNum {
		if err != nil {
			t.Fatalf("Error getting list of nodes %v", err)
		}
		if i > 100 {
			t.Fatalf("Time out while waiting for the pod informer sync: found %d pods, expected %d pods", len(podList), podsNum)
		}
		time.Sleep(100 * time.Millisecond)
		podList, err = informerFactory.Core().V1().Pods().Lister().List(labels.Everything())
		i++
	}
	i = 0
	csiNodesList, err := informerFactory.Storage().V1().CSINodes().Lister().List(labels.Everything())
	for len(csiNodesList) < nodesNum {
		if err != nil {
			t.Fatalf("Error getting list of csi nodes %v", err)
		}
		if i > 100 {
			t.Fatalf("Time out while waiting for the csinodes informer sync: found %d csinodes, expected %d csinodes", len(csiNodesList), nodesNum)
		}
		time.Sleep(100 * time.Millisecond)
		csiNodesList, err = informerFactory.Storage().V1().CSINodes().Lister().List(labels.Everything())
		i++
	}

	// Populate ASW
	err = adc.populateActualStateOfWorld(logger)
	if err != nil {
		t.Fatalf("Run failed with error. Expected: <no error> Actual: <%v>", err)
	}

	for _, newPod := range extraPods1 {
		// Add a new pod between ASW and DSW ppoulators
		_, err = adc.kubeClient.CoreV1().Pods(newPod.ObjectMeta.Namespace).Create(tCtx, newPod, metav1.CreateOptions{})
		if err != nil {
			t.Fatalf("Run failed with error. Failed to create a new pod: <%v>", err)
		}
		extraPodsNum++
		podInformer.GetIndexer().Add(newPod)

	}

	// Populate DSW
	err = adc.populateDesiredStateOfWorld(logger)
	if err != nil {
		t.Fatalf("Run failed with error. Expected: <no error> Actual: %v", err)
	}

	for _, newPod := range extraPods2 {
		// Add a new pod between DSW ppoulator and reconciler run
		_, err = adc.kubeClient.CoreV1().Pods(newPod.ObjectMeta.Namespace).Create(tCtx, newPod, metav1.CreateOptions{})
		if err != nil {
			t.Fatalf("Run failed with error. Failed to create a new pod: <%v>", err)
		}
		extraPodsNum++
		podInformer.GetIndexer().Add(newPod)
	}

	wg.Go(func() {
		adc.reconciler.Run(tCtx)
	})
	wg.Go(func() {
		adc.desiredStateOfWorldPopulator.Run(tCtx)
	})

	time.Sleep(time.Second * 1) // Wait so the reconciler calls sync at least once

	testPlugin := plugins[0].(*controllervolumetesting.TestPlugin)
	for i = 0; i <= 10; i++ {
		var attachedVolumesNum int = 0
		var detachedVolumesNum int = 0

		time.Sleep(time.Second * 1) // Wait for a second
		for _, volumeList := range testPlugin.GetAttachedVolumes() {
			attachedVolumesNum += len(volumeList)
		}
		for _, volumeList := range testPlugin.GetDetachedVolumes() {
			detachedVolumesNum += len(volumeList)
		}

		// All the "extra pods" should result in volume to be attached, the pods all share one volume
		// which should be attached (+1), the volumes found only in the nodes status should be detached
		if attachedVolumesNum == 1+extraPodsNum && detachedVolumesNum == nodesNum {
			break
		}
		if i == 10 { // 10 seconds time out
			t.Fatalf("Waiting for the volumes to attach/detach timed out: attached %d (expected %d); detached %d (%d)",
				attachedVolumesNum, 1+extraPodsNum, detachedVolumesNum, nodesNum)
		}
	}

	if testPlugin.GetErrorEncountered() {
		t.Fatalf("Fatal error encountered in the testing volume plugin")
	}
}

type vaTest struct {
	testName               string
	volName                string
	podName                string
	podNodeName            string
	pvName                 string
	vaName                 string
	vaNodeName             string
	vaAttachStatus         bool
	csiMigration           bool
	csiPlugin              bool
	expected_attaches      map[string][]string
	expected_detaches      map[string][]string
	expectedASWAttachState cache.AttachState
}

func Test_ADC_VolumeAttachmentRecovery(t *testing.T) {
	for _, tc := range []vaTest{
		{ // pod is deleted, attach status:true, verify dangling volume is detached
			testName:          "VA status is attached",
			volName:           "vol1",
			pvName:            "pv1",
			vaName:            "va1",
			vaNodeName:        "mynode-1",
			vaAttachStatus:    true,
			expected_attaches: map[string][]string{},
			expected_detaches: map[string][]string{"mynode-1": {"vol1"}},
		},
		{ // pod is deleted, attach status:false, verify dangling volume is detached
			testName:          "VA status is unattached",
			volName:           "vol1",
			pvName:            "pv1",
			vaName:            "va1",
			vaNodeName:        "mynode-1",
			vaAttachStatus:    false,
			expected_attaches: map[string][]string{},
			expected_detaches: map[string][]string{"mynode-1": {"vol1"}},
		},
		{ // pod is scheduled, volume is migrated, attach status:false, verify volume is marked as attached
			testName:               "Scheduled Pod with migrated PV",
			volName:                "vol1",
			podNodeName:            "mynode-1",
			pvName:                 "pv1",
			vaName:                 "va1",
			vaNodeName:             "mynode-1",
			vaAttachStatus:         false,
			csiMigration:           true,
			expectedASWAttachState: cache.AttachStateAttached,
		},
		{ // pod is deleted, volume is migrated, attach status:false, verify volume is marked as uncertain
			testName:               "Deleted Pod with migrated PV",
			volName:                "vol1",
			pvName:                 "pv1",
			vaName:                 "va1",
			vaNodeName:             "mynode-1",
			vaAttachStatus:         false,
			csiMigration:           true,
			expectedASWAttachState: cache.AttachStateUncertain,
		},
		{ // pod is scheduled, volume changes from attachable to non-attachable, attach status:false, verify volume is marked as uncertain
			testName:               "Scheduled Pod with non-attachable PV",
			volName:                "csi-driver1^vol-handle1",
			podNodeName:            "mynode-1",
			pvName:                 "pv1",
			vaName:                 "va1",
			vaNodeName:             "mynode-1",
			vaAttachStatus:         false,
			csiMigration:           false,
			csiPlugin:              true,
			expectedASWAttachState: cache.AttachStateUncertain,
		},
	} {
		t.Run(tc.testName, func(t *testing.T) {
			volumeAttachmentRecoveryTestCase(t, tc)
		})
	}
}

func volumeAttachmentRecoveryTestCase(t *testing.T, tc vaTest) {
	tCtx := ktesting.Init(t)
	logger := tCtx.Logger()

	fakeKubeClient := controllervolumetesting.CreateTestClient(logger)
	informerFactory := informers.NewSharedInformerFactory(fakeKubeClient, time.Second*1)
	var plugins []volume.VolumePlugin

	plugins = append(plugins, controllervolumetesting.CreateTestPlugin(false)...)
	plugins = append(plugins, csi.ProbeVolumePlugins()...)

	nodeInformer := informerFactory.Core().V1().Nodes().Informer()
	podInformer := informerFactory.Core().V1().Pods().Informer()
	pvInformer := informerFactory.Core().V1().PersistentVolumes().Informer()
	vaInformer := informerFactory.Storage().V1().VolumeAttachments().Informer()
	csiDriverInformer := informerFactory.Storage().V1().CSIDrivers().Informer()

	// Create the controller
	var wg sync.WaitGroup
	tCtx.Cleanup(wg.Wait)

	adc := createADC(t, tCtx, fakeKubeClient, informerFactory, plugins)

	// Add existing objects (created by testplugin) to the respective informers
	pods, err := fakeKubeClient.CoreV1().Pods(v1.NamespaceAll).List(tCtx, metav1.ListOptions{})
	if err != nil {
		t.Fatalf("Run failed with error. Expected: <no error> Actual: %v", err)
	}
	for _, pod := range pods.Items {
		_ = podInformer.GetIndexer().Add(&pod)
	}
	nodes, err := fakeKubeClient.CoreV1().Nodes().List(tCtx, metav1.ListOptions{})
	if err != nil {
		t.Fatalf("Run failed with error. Expected: <no error> Actual: %v", err)
	}
	for _, node := range nodes.Items {
		_ = nodeInformer.GetIndexer().Add(&node)
	}

	if tc.csiMigration {
		newNode := &v1.Node{
			ObjectMeta: metav1.ObjectMeta{
				Name: tc.podNodeName,
				Labels: map[string]string{
					"name": tc.podNodeName,
				},
				Annotations: map[string]string{
					util.ControllerManagedAttachAnnotation: "true",
				},
			},
			Status: v1.NodeStatus{
				VolumesAttached: []v1.AttachedVolume{
					{
						Name:       v1.UniqueVolumeName(csiPDUniqueNamePrefix + tc.volName),
						DevicePath: "fake/path",
					},
				},
			},
		}
		_, err = adc.kubeClient.CoreV1().Nodes().Update(tCtx, newNode, metav1.UpdateOptions{})
		if err != nil {
			t.Fatalf("Run failed with error. Failed to create a new pod: <%v>", err)
		}
		nodeInformer.GetIndexer().Add(&newNode)
	}
	if tc.csiPlugin {
		newCsiDriver := controllervolumetesting.NewCSIDriver("csi-driver1", "csi-driver1", false)
		_, err = adc.kubeClient.StorageV1().CSIDrivers().Create(tCtx, newCsiDriver, metav1.CreateOptions{})
		if err != nil {
			t.Fatalf("Run failed with error. Failed to create a new csidriver: <%v>", err)
		}
		_ = csiDriverInformer.GetIndexer().Add(newCsiDriver)
	}
	// Create and add objects requested by the test
	if tc.podName != "" {
		newPod := controllervolumetesting.NewPodWithVolume(tc.podName, tc.volName, tc.podNodeName)
		_, err = adc.kubeClient.CoreV1().Pods(newPod.ObjectMeta.Namespace).Create(tCtx, newPod, metav1.CreateOptions{})
		if err != nil {
			t.Fatalf("Run failed with error. Failed to create a new pod: <%v>", err)
		}
		podInformer.GetIndexer().Add(newPod)
	}

	if tc.pvName != "" {
		var newPv *v1.PersistentVolume
		if tc.csiMigration {
			// NewPV returns a GCEPersistentDisk volume, which is migrated.
			newPv = controllervolumetesting.NewPV(tc.pvName, tc.volName)
		} else if tc.csiPlugin {
			newPv = controllervolumetesting.NewCSIPV(tc.pvName)
		} else {
			// Otherwise use NFS, which is not subject to migration.
			newPv = controllervolumetesting.NewNFSPV(tc.pvName, tc.volName)
		}
		_, err = adc.kubeClient.CoreV1().PersistentVolumes().Create(tCtx, newPv, metav1.CreateOptions{})
		if err != nil {
			t.Fatalf("Run failed with error. Failed to create a new pv: <%v>", err)
		}
		pvInformer.GetIndexer().Add(newPv)
	}
	if tc.vaName != "" {
		newVa := controllervolumetesting.NewVolumeAttachment(tc.vaName, tc.pvName, tc.vaNodeName, tc.vaAttachStatus)
		_, err = adc.kubeClient.StorageV1().VolumeAttachments().Create(tCtx, newVa, metav1.CreateOptions{})
		if err != nil {
			t.Fatalf("Run failed with error. Failed to create a new volumeAttachment: <%v>", err)
		}
		vaInformer.GetIndexer().Add(newVa)
	}

	// Makesure the informer cache is synced
	informerFactory.StartWithContext(tCtx)

	if !kcache.WaitForNamedCacheSyncWithContext(tCtx,
		informerFactory.Core().V1().Pods().Informer().HasSynced,
		informerFactory.Core().V1().Nodes().Informer().HasSynced,
		informerFactory.Core().V1().PersistentVolumes().Informer().HasSynced,
		informerFactory.Storage().V1().VolumeAttachments().Informer().HasSynced,
		informerFactory.Storage().V1().CSIDrivers().Informer().HasSynced) {
		t.Fatalf("Error waiting for the informer caches to sync")
	}

	// Populate ASW
	err = adc.populateActualStateOfWorld(logger)
	if err != nil {
		t.Fatalf("Run failed with error. Expected: <no error> Actual: <%v>", err)
	}

	// Populate DSW
	err = adc.populateDesiredStateOfWorld(logger)
	if err != nil {
		t.Fatalf("Run failed with error. Expected: <no error> Actual: %v", err)
	}
	// Run reconciler and DSW populator loops
	wg.Go(func() {
		adc.reconciler.Run(tCtx)
	})
	wg.Go(func() {
		adc.desiredStateOfWorldPopulator.Run(tCtx)
	})
	if tc.csiMigration {
		verifyExpectedVolumeState(t, adc, tc)
	} else if tc.csiPlugin {
		attachedState := adc.actualStateOfWorld.GetAttachState(
			v1.UniqueVolumeName(csi.CSIPluginName+"/"+tc.volName), types.NodeName(tc.vaNodeName))
		if attachedState != tc.expectedASWAttachState {
			t.Fatalf("Expected attachedState %v, but it is %v", tc.expectedASWAttachState, attachedState)
		}
	} else {
		// Verify if expected attaches and detaches have happened
		testPlugin := plugins[0].(*controllervolumetesting.TestPlugin)
		verifyAttachDetachCalls(t, testPlugin, tc)
	}
}

func verifyExpectedVolumeState(t *testing.T, adc *attachDetachController, tc vaTest) {
	// Since csi migration is turned on, the attach state for the PV should be in CSI format.
	attachedState := adc.actualStateOfWorld.GetAttachState(
		v1.UniqueVolumeName(csiPDUniqueNamePrefix+tc.volName), types.NodeName(tc.vaNodeName))
	if attachedState != tc.expectedASWAttachState {
		t.Fatalf("Expected attachedState %v, but it is %v", tc.expectedASWAttachState, attachedState)
	}

	// kubernetes.io/gce-pd/<volName> should not be marked when CSI Migration is on
	// so it should be in detach status
	attachedState = adc.actualStateOfWorld.GetAttachState(
		v1.UniqueVolumeName(intreePDUniqueNamePrefix+tc.volName), types.NodeName(tc.vaNodeName))
	if attachedState != cache.AttachStateDetached {
		t.Fatalf("Expected attachedState not to be %v, but it is %v", cache.AttachStateDetached, attachedState)
	}
}

func verifyAttachDetachCalls(t *testing.T, testPlugin *controllervolumetesting.TestPlugin, tc vaTest) {
	for tries := 0; tries <= 10; tries++ { // wait & try few times before failing the test
		expected_op_map := tc.expected_attaches
		plugin_map := testPlugin.GetAttachedVolumes()
		verify_op := "attach"
		volFound, nodeFound := false, false
		for i := 0; i <= 1; i++ { // verify attaches and detaches
			if i == 1 {
				expected_op_map = tc.expected_detaches
				plugin_map = testPlugin.GetDetachedVolumes()
				verify_op = "detach"
			}
			// Verify every (node, volume) in the expected_op_map is in the
			// plugin_map
			for expectedNode, expectedVolumeList := range expected_op_map {
				var volumeList []string
				volumeList, nodeFound = plugin_map[expectedNode]
				if !nodeFound && tries == 10 {
					t.Fatalf("Expected node not found, node:%v, op: %v, tries: %d",
						expectedNode, verify_op, tries)
				}
				for _, expectedVolume := range expectedVolumeList {
					volFound = slices.Contains(volumeList, expectedVolume)
					if !volFound && tries == 10 {
						t.Fatalf("Expected %v operation not found, node:%v, volume: %v, tries: %d",
							verify_op, expectedNode, expectedVolume, tries)
					}
				}
			}
		}
		if nodeFound && volFound {
			break
		}
		time.Sleep(time.Second * 1)
	}

	if testPlugin.GetErrorEncountered() {
		t.Fatalf("Fatal error encountered in the testing volume plugin")
	}
}

func TestPodDelete_Tombstone(t *testing.T) {
	tCtx := ktesting.Init(t)
	logger := tCtx.Logger()

	fakeKubeClient := controllervolumetesting.CreateTestClient(logger)
	informerFactory := informers.NewSharedInformerFactory(fakeKubeClient, controller.NoResyncPeriodFunc())

	adc := createADC(t, tCtx, fakeKubeClient, informerFactory,
		append(controllervolumetesting.CreateTestPlugin(false), csi.ProbeVolumePlugins()...))

	pod := controllervolumetesting.NewPodWithVolume("pod1", "vol1", "node1")
	volumeName := v1.UniqueVolumeName(csiPDUniqueNamePrefix + "pdName")

	adc.desiredStateOfWorld.AddNode("node1")
	adc.podAdd(logger, pod)

	if !adc.desiredStateOfWorld.VolumeExists(volumeName, "node1") {
		t.Fatalf("expected volume %s to exist in dsw", volumeName)
	}

	// Tombstone
	adc.podDelete(logger, kcache.DeletedFinalStateUnknown{Key: "mynamespace/pod1", Obj: pod})

	if adc.desiredStateOfWorld.VolumeExists(volumeName, "node1") {
		t.Errorf("expected volume %s to be removed from dsw", volumeName)
	}
}

func TestNodeDelete(t *testing.T) {
	node1 := &v1.Node{ObjectMeta: metav1.ObjectMeta{Name: "node1"}}
	tests := []struct {
		name string
		obj  interface{}
		// podOnNode keeps a pod volume scheduled on node1, as happens before PodGC
		// deletes the pods of a deleted node.
		podOnNode       bool
		expectNodeInDSW bool
		expectMounted   bool
	}{
		{
			name: "node",
			obj:  node1,
		},
		{
			name: "tombstone",
			obj:  kcache.DeletedFinalStateUnknown{Key: "node1", Obj: node1},
		},
		{
			name:            "tombstone with pods still scheduled on the node",
			obj:             kcache.DeletedFinalStateUnknown{Key: "node1", Obj: node1},
			podOnNode:       true,
			expectNodeInDSW: true,
		},
		{
			name:            "tombstone without object",
			obj:             kcache.DeletedFinalStateUnknown{Key: "node1"},
			expectNodeInDSW: true,
			expectMounted:   true,
		},
		{
			name:            "tombstone with non-node object",
			obj:             kcache.DeletedFinalStateUnknown{Key: "node1", Obj: &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "node1"}}},
			expectNodeInDSW: true,
			expectMounted:   true,
		},
		{
			name:            "non-node object",
			obj:             &v1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "node1"}},
			expectNodeInDSW: true,
			expectMounted:   true,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			tCtx := ktesting.Init(t)
			logger := tCtx.Logger()

			fakeKubeClient := controllervolumetesting.CreateTestClient(logger)
			informerFactory := informers.NewSharedInformerFactory(fakeKubeClient, controller.NoResyncPeriodFunc())

			adc := createADC(t, tCtx, fakeKubeClient, informerFactory,
				append(controllervolumetesting.CreateTestPlugin(false), csi.ProbeVolumePlugins()...))

			// node2 must be left untouched by the deletion of node1.
			volumes := map[types.NodeName]v1.UniqueVolumeName{
				"node1": "fake-plugin/vol1",
				"node2": "fake-plugin/vol2",
			}
			for nodeName, volumeName := range volumes {
				adc.desiredStateOfWorld.AddNode(nodeName)
				if err := adc.actualStateOfWorld.MarkVolumeAsAttached(logger, volumeName, nil, nodeName, ""); err != nil {
					t.Fatalf("MarkVolumeAsAttached failed: %v", err)
				}
				adc.actualStateOfWorld.SetVolumesMountedByNode(logger, []v1.UniqueVolumeName{volumeName}, nodeName)
			}
			if tc.podOnNode {
				adc.podAdd(logger, controllervolumetesting.NewPodWithVolume("pod1", "vol1", "node1"))
			}

			adc.nodeDelete(logger, tc.obj)

			if got := adc.desiredStateOfWorld.NodeExists("node1"); got != tc.expectNodeInDSW {
				t.Errorf("node1 in dsw: expected %v, got %v", tc.expectNodeInDSW, got)
			}
			if got := isMountedByNode(t, adc, "node1", volumes["node1"]); got != tc.expectMounted {
				t.Errorf("volume %s mounted by node1: expected %v, got %v", volumes["node1"], tc.expectMounted, got)
			}
			if !adc.desiredStateOfWorld.NodeExists("node2") {
				t.Errorf("expected node2 to stay in dsw")
			}
			if !isMountedByNode(t, adc, "node2", volumes["node2"]) {
				t.Errorf("expected volume %s to stay mounted by node2", volumes["node2"])
			}
		})
	}
}

func isMountedByNode(t *testing.T, adc *attachDetachController, nodeName types.NodeName, volumeName v1.UniqueVolumeName) bool {
	t.Helper()
	for _, vol := range adc.actualStateOfWorld.GetAttachedVolumesForNode(nodeName) {
		if vol.VolumeName == volumeName {
			return vol.MountedByNode
		}
	}
	t.Fatalf("volume %s not attached to node %s", volumeName, nodeName)
	return false
}

// A volume still marked as mounted by a node blocks detach. With force detach
// disabled, only the node delete can unblock it, even when the delete arrives
// as a tombstone.
func TestNodeDelete_TombstoneUnblocksDetach(t *testing.T) {
	tCtx := ktesting.Init(t)
	logger := tCtx.Logger()

	// The API server has no node1: it was deleted.
	fakeKubeClient := fake.NewClientset()
	informerFactory := informers.NewSharedInformerFactory(fakeKubeClient, controller.NoResyncPeriodFunc())
	plugins := volumetesting.ProbeVolumePlugins(volume.VolumeConfig{})
	fakePlugin := plugins[0].(*volumetesting.FakeVolumePlugin)

	adcObj, err := NewAttachDetachController(
		tCtx,
		fakeKubeClient,
		informerFactory.Core().V1().Pods(),
		informerFactory.Core().V1().Nodes(),
		informerFactory.Core().V1().PersistentVolumeClaims(),
		informerFactory.Core().V1().PersistentVolumes(),
		informerFactory.Storage().V1().CSINodes(),
		informerFactory.Storage().V1().CSIDrivers(),
		informerFactory.Storage().V1().VolumeAttachments(),
		plugins,
		nil,  /* prober */
		true, /* disableReconciliationSync */
		1*time.Second,
		true, /* disableForceDetachOnTimeout */
		DefaultTimerConfig,
	)
	if err != nil {
		t.Fatalf("NewAttachDetachController failed: %v", err)
	}
	adc := adcObj.(*attachDetachController)

	// The volume is attached to node1 and mounted there, and no pod needs it any more.
	spec := controllervolumetesting.GetTestVolumeSpec("vol1", "vol1")
	attacher, err := fakePlugin.NewAttacher()
	if err != nil {
		t.Fatalf("NewAttacher failed: %v", err)
	}
	if _, err := attacher.Attach(spec, "node1"); err != nil {
		t.Fatalf("Attach failed: %v", err)
	}
	volumeName, err := adc.actualStateOfWorld.AddVolumeNode(logger, "", spec, "node1", "", true)
	if err != nil {
		t.Fatalf("AddVolumeNode failed: %v", err)
	}
	adc.actualStateOfWorld.SetVolumesMountedByNode(logger, []v1.UniqueVolumeName{volumeName}, "node1")

	node := &v1.Node{ObjectMeta: metav1.ObjectMeta{Name: "node1"}}
	adc.nodeDelete(logger, kcache.DeletedFinalStateUnknown{Key: "node1", Obj: node})

	ctx, cancel := context.WithCancel(tCtx)
	var wg sync.WaitGroup
	defer func() {
		cancel()
		wg.Wait()
	}()
	wg.Go(func() {
		adc.reconciler.Run(ctx)
	})

	err = wait.PollUntilContextTimeout(ctx, 10*time.Millisecond, wait.ForeverTestTimeout, true, func(context.Context) (bool, error) {
		for _, detacher := range fakePlugin.GetDetachers() {
			if detacher.GetDetachCallCount() > 0 {
				return true, nil
			}
		}
		return false, nil
	})
	if err != nil {
		t.Fatalf("volume %s was not detached after node1 was deleted: %v", volumeName, err)
	}
}
