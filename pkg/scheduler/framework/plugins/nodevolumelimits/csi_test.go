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

package nodevolumelimits

import (
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"

	"github.com/google/go-cmp/cmp"

	v1 "k8s.io/api/core/v1"
	storagev1 "k8s.io/api/storage/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/util/rand"
	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/client-go/informers"
	"k8s.io/client-go/kubernetes/fake"
	"k8s.io/client-go/tools/cache"
	csitrans "k8s.io/csi-translation-lib"
	csilibplugins "k8s.io/csi-translation-lib/plugins"
	"k8s.io/klog/v2"
	klogtesting "k8s.io/klog/v2/ktesting"
	"k8s.io/ktesting"
	fwk "k8s.io/kube-scheduler/framework"
	"k8s.io/kubernetes/pkg/scheduler/framework"
	st "k8s.io/kubernetes/pkg/scheduler/testing"
	tf "k8s.io/kubernetes/pkg/scheduler/testing/framework"
	"k8s.io/utils/ptr"
)

const (
	ebsCSIDriverName = csilibplugins.AWSEBSDriverName
	gceCSIDriverName = csilibplugins.GCEPDDriverName

	hostpathInTreePluginName = "kubernetes.io/hostpath"
)

var (
	scName = "csi-sc"
)

var statusCmpOpts = []cmp.Option{
	cmp.Comparer(func(s1 *fwk.Status, s2 *fwk.Status) bool {
		if s1 == nil || s2 == nil {
			return s1.IsSuccess() && s2.IsSuccess()
		}
		if s1.Code() == fwk.Error {
			return s1.AsError().Error() == s2.AsError().Error()
		}
		return s1.Code() == s2.Code() && s1.Plugin() == s2.Plugin() && s1.Message() == s2.Message()
	}),
}

func TestCSILimits(t *testing.T) {
	runningPod := st.MakePod().PVC("csi-ebs.csi.aws.com-3").Obj()
	pendingVolumePod := st.MakePod().PVC("csi-4").Obj()

	// Different pod than pendingVolumePod, but using the same unbound PVC
	unboundPVCPod2 := st.MakePod().PVC("csi-4").Obj()

	missingPVPod := st.MakePod().PVC("csi-6").Obj()
	noSCPVCPod := st.MakePod().PVC("csi-5").Obj()

	gceTwoVolPod := st.MakePod().PVC("csi-pd.csi.storage.gke.io-1").PVC("csi-pd.csi.storage.gke.io-2").Obj()

	// In-tree volumes
	inTreeOneVolPod := st.MakePod().PVC("csi-kubernetes.io/aws-ebs-0").Obj()
	inTreeTwoVolPod := st.MakePod().PVC("csi-kubernetes.io/aws-ebs-1").PVC("csi-kubernetes.io/aws-ebs-2").Obj()

	// pods with matching csi driver names
	csiEBSOneVolPod := st.MakePod().PVC("csi-ebs.csi.aws.com-0").Obj()
	csiEBSTwoVolPod := st.MakePod().PVC("csi-ebs.csi.aws.com-1").PVC("csi-ebs.csi.aws.com-2").Obj()

	inTreeNonMigratableOneVolPod := st.MakePod().PVC("csi-kubernetes.io/hostpath-0").Obj()

	ephemeralVolumePod := st.MakePod().Name("abc").Namespace("test").UID("12345").Volume(
		v1.Volume{
			Name: "xyz",
			VolumeSource: v1.VolumeSource{
				Ephemeral: &v1.EphemeralVolumeSource{},
			},
		}).Obj()

	controller := true
	ephemeralClaim := &v1.PersistentVolumeClaim{
		ObjectMeta: metav1.ObjectMeta{
			Namespace: ephemeralVolumePod.Namespace,
			Name:      ephemeralVolumePod.Name + "-" + ephemeralVolumePod.Spec.Volumes[0].Name,
			OwnerReferences: []metav1.OwnerReference{
				{
					Kind:       "Pod",
					Name:       ephemeralVolumePod.Name,
					UID:        ephemeralVolumePod.UID,
					Controller: &controller,
				},
			},
		},
		Spec: v1.PersistentVolumeClaimSpec{
			StorageClassName: &scName,
		},
	}
	conflictingClaim := ephemeralClaim.DeepCopy()
	conflictingClaim.OwnerReferences = nil

	ephemeralTwoVolumePod := st.MakePod().Name("abc").Namespace("test").UID("12345II").Volume(v1.Volume{
		Name: "x",
		VolumeSource: v1.VolumeSource{
			Ephemeral: &v1.EphemeralVolumeSource{},
		},
	}).Volume(v1.Volume{
		Name: "y",
		VolumeSource: v1.VolumeSource{
			Ephemeral: &v1.EphemeralVolumeSource{},
		},
	}).Obj()

	ephemeralClaimX := &v1.PersistentVolumeClaim{
		ObjectMeta: metav1.ObjectMeta{
			Namespace: ephemeralTwoVolumePod.Namespace,
			Name:      ephemeralTwoVolumePod.Name + "-" + ephemeralTwoVolumePod.Spec.Volumes[0].Name,
			OwnerReferences: []metav1.OwnerReference{
				{
					Kind:       "Pod",
					Name:       ephemeralTwoVolumePod.Name,
					UID:        ephemeralTwoVolumePod.UID,
					Controller: &controller,
				},
			},
		},
		Spec: v1.PersistentVolumeClaimSpec{
			StorageClassName: &scName,
		},
	}
	ephemeralClaimY := &v1.PersistentVolumeClaim{
		ObjectMeta: metav1.ObjectMeta{
			Namespace: ephemeralTwoVolumePod.Namespace,
			Name:      ephemeralTwoVolumePod.Name + "-" + ephemeralTwoVolumePod.Spec.Volumes[1].Name,
			OwnerReferences: []metav1.OwnerReference{
				{
					Kind:       "Pod",
					Name:       ephemeralTwoVolumePod.Name,
					UID:        ephemeralTwoVolumePod.UID,
					Controller: &controller,
				},
			},
		},
		Spec: v1.PersistentVolumeClaimSpec{
			StorageClassName: &scName,
		},
	}
	inTreeInlineVolPod := &v1.Pod{
		Spec: v1.PodSpec{
			Volumes: []v1.Volume{
				{
					VolumeSource: v1.VolumeSource{
						AWSElasticBlockStore: &v1.AWSElasticBlockStoreVolumeSource{
							VolumeID: "aws-inline1",
						},
					},
				},
			},
		},
	}
	inTreeInlineVolPodWithSameCSIVolumeID := &v1.Pod{
		Spec: v1.PodSpec{
			Volumes: []v1.Volume{
				{
					VolumeSource: v1.VolumeSource{
						AWSElasticBlockStore: &v1.AWSElasticBlockStoreVolumeSource{
							VolumeID: "csi-ebs.csi.aws.com-1",
						},
					},
				},
			},
		},
	}
	onlyConfigmapAndSecretVolPod := &v1.Pod{
		Spec: v1.PodSpec{
			Volumes: []v1.Volume{
				{
					VolumeSource: v1.VolumeSource{
						ConfigMap: &v1.ConfigMapVolumeSource{},
					},
				},
				{
					VolumeSource: v1.VolumeSource{
						Secret: &v1.SecretVolumeSource{},
					},
				},
			},
		},
	}
	pvcPodWithConfigmapAndSecret := &v1.Pod{
		Spec: v1.PodSpec{
			Volumes: []v1.Volume{
				{
					VolumeSource: v1.VolumeSource{
						ConfigMap: &v1.ConfigMapVolumeSource{},
					},
				},
				{
					VolumeSource: v1.VolumeSource{
						Secret: &v1.SecretVolumeSource{},
					},
				},
				{
					VolumeSource: v1.VolumeSource{
						PersistentVolumeClaim: &v1.PersistentVolumeClaimVolumeSource{ClaimName: "csi-ebs.csi.aws.com-0"},
					},
				},
			},
		},
	}
	ephemeralPodWithConfigmapAndSecret := &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Namespace: ephemeralVolumePod.Namespace,
			Name:      ephemeralVolumePod.Name,
		},
		Spec: v1.PodSpec{
			Volumes: []v1.Volume{
				{
					VolumeSource: v1.VolumeSource{
						ConfigMap: &v1.ConfigMapVolumeSource{},
					},
				},
				{
					VolumeSource: v1.VolumeSource{
						Secret: &v1.SecretVolumeSource{},
					},
				},
				{
					Name: "xyz",
					VolumeSource: v1.VolumeSource{
						Ephemeral: &v1.EphemeralVolumeSource{},
					},
				},
			},
		},
	}
	inlineMigratablePodWithConfigmapAndSecret := &v1.Pod{
		Spec: v1.PodSpec{
			Volumes: []v1.Volume{
				{
					VolumeSource: v1.VolumeSource{
						ConfigMap: &v1.ConfigMapVolumeSource{},
					},
				},
				{
					VolumeSource: v1.VolumeSource{
						Secret: &v1.SecretVolumeSource{},
					},
				},
				{
					VolumeSource: v1.VolumeSource{
						AWSElasticBlockStore: &v1.AWSElasticBlockStoreVolumeSource{
							VolumeID: "aws-inline1",
						},
					},
				},
			},
		},
	}
	tests := []struct {
		newPod              *v1.Pod
		existingPods        []*v1.Pod
		extraClaims         []v1.PersistentVolumeClaim
		filterName          string
		maxVols             int32
		vaCount             int
		driverNames         []string
		test                string
		migrationEnabled    bool
		ephemeralEnabled    bool
		limitSource         string
		wantStatus          *fwk.Status
		wantPreFilterStatus *fwk.Status
	}{
		{
			newPod:       csiEBSOneVolPod,
			existingPods: []*v1.Pod{},
			filterName:   "csi",
			maxVols:      2,
			driverNames:  []string{ebsCSIDriverName},
			vaCount:      2,
			test:         "should count VolumeAttachments towards volume limit when no pods exist",
			limitSource:  "csinode",
			wantStatus:   fwk.NewStatus(fwk.Unschedulable, ErrReasonMaxVolumeCountExceeded),
		},
		{
			newPod:       csiEBSOneVolPod,
			existingPods: []*v1.Pod{},
			filterName:   "csi",
			maxVols:      2,
			driverNames:  []string{ebsCSIDriverName},
			vaCount:      1,
			test:         "should schedule pod when VolumeAttachments count does not exceed limit",
			limitSource:  "csinode",
		},
		{
			newPod:       csiEBSOneVolPod,
			existingPods: []*v1.Pod{runningPod, csiEBSTwoVolPod},
			filterName:   "csi",
			maxVols:      4,
			driverNames:  []string{ebsCSIDriverName},
			test:         "fits when node volume limit >= new pods CSI volume",
			limitSource:  "csinode",
		},
		{
			newPod:       csiEBSOneVolPod,
			existingPods: []*v1.Pod{runningPod, csiEBSTwoVolPod},
			filterName:   "csi",
			maxVols:      2,
			driverNames:  []string{ebsCSIDriverName},
			test:         "doesn't when node volume limit <= pods CSI volume",
			limitSource:  "csinode",
			wantStatus:   fwk.NewStatus(fwk.Unschedulable, ErrReasonMaxVolumeCountExceeded),
		},
		{
			newPod:       csiEBSOneVolPod,
			existingPods: []*v1.Pod{runningPod, csiEBSTwoVolPod},
			filterName:   "csi",
			maxVols:      2,
			driverNames:  []string{ebsCSIDriverName},
			test:         "should when driver does not support volume limits",
			limitSource:  "csinode-with-no-limit",
		},
		// should count pending PVCs
		{
			newPod:       csiEBSOneVolPod,
			existingPods: []*v1.Pod{pendingVolumePod, csiEBSTwoVolPod},
			filterName:   "csi",
			maxVols:      2,
			driverNames:  []string{ebsCSIDriverName},
			test:         "count pending PVCs towards volume limit <= pods CSI volume",
			limitSource:  "csinode",
			wantStatus:   fwk.NewStatus(fwk.Unschedulable, ErrReasonMaxVolumeCountExceeded),
		},
		// two same pending PVCs should be counted as 1
		{
			newPod:       csiEBSOneVolPod,
			existingPods: []*v1.Pod{pendingVolumePod, unboundPVCPod2, csiEBSTwoVolPod},
			filterName:   "csi",
			maxVols:      4,
			driverNames:  []string{ebsCSIDriverName},
			test:         "count multiple pending pvcs towards volume limit >= pods CSI volume",
			limitSource:  "csinode",
		},
		// should count PVCs with invalid PV name but valid SC
		{
			newPod:       csiEBSOneVolPod,
			existingPods: []*v1.Pod{missingPVPod, csiEBSTwoVolPod},
			filterName:   "csi",
			maxVols:      2,
			driverNames:  []string{ebsCSIDriverName},
			test:         "should count PVCs with invalid PV name but valid SC",
			limitSource:  "csinode",
			wantStatus:   fwk.NewStatus(fwk.Unschedulable, ErrReasonMaxVolumeCountExceeded),
		},
		// don't count a volume which has storageclass missing
		{
			newPod:       csiEBSOneVolPod,
			existingPods: []*v1.Pod{runningPod, noSCPVCPod},
			filterName:   "csi",
			maxVols:      2,
			driverNames:  []string{ebsCSIDriverName},
			test:         "don't count pvcs with missing SC towards volume limit",
			limitSource:  "csinode",
		},
		// don't count multiple volume types
		{
			newPod:       csiEBSOneVolPod,
			existingPods: []*v1.Pod{gceTwoVolPod, csiEBSTwoVolPod},
			filterName:   "csi",
			maxVols:      2,
			driverNames:  []string{ebsCSIDriverName, gceCSIDriverName},
			test:         "count pvcs with the same type towards volume limit",
			limitSource:  "csinode",
			wantStatus:   fwk.NewStatus(fwk.Unschedulable, ErrReasonMaxVolumeCountExceeded),
		},
		{
			newPod:       gceTwoVolPod,
			existingPods: []*v1.Pod{csiEBSTwoVolPod, runningPod},
			filterName:   "csi",
			maxVols:      2,
			driverNames:  []string{ebsCSIDriverName, gceCSIDriverName},
			test:         "don't count pvcs with different type towards volume limit",
			limitSource:  "csinode",
		},
		// Tests for in-tree volume migration
		{
			newPod:           inTreeOneVolPod,
			existingPods:     []*v1.Pod{inTreeTwoVolPod},
			filterName:       "csi",
			maxVols:          2,
			driverNames:      []string{csilibplugins.AWSEBSInTreePluginName, ebsCSIDriverName},
			migrationEnabled: true,
			limitSource:      "csinode",
			test:             "should count in-tree volumes if migration is enabled",
			wantStatus:       fwk.NewStatus(fwk.Unschedulable, ErrReasonMaxVolumeCountExceeded),
		},
		{
			newPod:           inTreeInlineVolPod,
			existingPods:     []*v1.Pod{inTreeTwoVolPod},
			filterName:       "csi",
			driverNames:      []string{csilibplugins.AWSEBSInTreePluginName, ebsCSIDriverName},
			migrationEnabled: true,
			test:             "nil csi node",
		},
		{
			newPod:           pendingVolumePod,
			existingPods:     []*v1.Pod{inTreeTwoVolPod},
			filterName:       "csi",
			maxVols:          2,
			driverNames:      []string{csilibplugins.AWSEBSInTreePluginName, ebsCSIDriverName},
			migrationEnabled: true,
			limitSource:      "csinode",
			test:             "should count unbound in-tree volumes if migration is enabled",
			wantStatus:       fwk.NewStatus(fwk.Unschedulable, ErrReasonMaxVolumeCountExceeded),
		},
		{
			newPod:           inTreeOneVolPod,
			existingPods:     []*v1.Pod{inTreeTwoVolPod},
			filterName:       "csi",
			maxVols:          2,
			driverNames:      []string{csilibplugins.AWSEBSInTreePluginName, ebsCSIDriverName},
			migrationEnabled: true,
			limitSource:      "csinode-with-no-limit",
			test:             "should not limit pod if volume used does not report limits",
		},
		{
			newPod:           inTreeNonMigratableOneVolPod,
			existingPods:     []*v1.Pod{csiEBSTwoVolPod},
			filterName:       "csi",
			maxVols:          2,
			driverNames:      []string{hostpathInTreePluginName, ebsCSIDriverName},
			migrationEnabled: true,
			limitSource:      "csinode",
			test:             "should not count non-migratable in-tree volumes",
		},
		{
			newPod:           inTreeInlineVolPod,
			existingPods:     []*v1.Pod{inTreeTwoVolPod},
			filterName:       "csi",
			maxVols:          2,
			driverNames:      []string{csilibplugins.AWSEBSInTreePluginName, ebsCSIDriverName},
			migrationEnabled: true,
			limitSource:      "csinode",
			test:             "should count in-tree inline volumes if migration is enabled",
			wantStatus:       fwk.NewStatus(fwk.Unschedulable, ErrReasonMaxVolumeCountExceeded),
		},
		// mixed volumes
		{
			newPod:           inTreeOneVolPod,
			existingPods:     []*v1.Pod{csiEBSTwoVolPod},
			filterName:       "csi",
			maxVols:          2,
			driverNames:      []string{csilibplugins.AWSEBSInTreePluginName, ebsCSIDriverName},
			migrationEnabled: true,
			limitSource:      "csinode",
			test:             "should count in-tree and csi volumes if migration is enabled (when scheduling in-tree volumes)",
			wantStatus:       fwk.NewStatus(fwk.Unschedulable, ErrReasonMaxVolumeCountExceeded),
		},
		{
			newPod:           inTreeInlineVolPod,
			existingPods:     []*v1.Pod{csiEBSTwoVolPod, inTreeOneVolPod},
			filterName:       "csi",
			maxVols:          3,
			driverNames:      []string{csilibplugins.AWSEBSInTreePluginName, ebsCSIDriverName},
			migrationEnabled: true,
			limitSource:      "csinode",
			test:             "should count in-tree, inline and csi volumes if migration is enabled (when scheduling in-tree volumes)",
			wantStatus:       fwk.NewStatus(fwk.Unschedulable, ErrReasonMaxVolumeCountExceeded),
		},
		{
			newPod:           inTreeInlineVolPodWithSameCSIVolumeID,
			existingPods:     []*v1.Pod{csiEBSTwoVolPod, inTreeOneVolPod},
			filterName:       "csi",
			maxVols:          3,
			driverNames:      []string{csilibplugins.AWSEBSInTreePluginName, ebsCSIDriverName},
			migrationEnabled: true,
			limitSource:      "csinode",
			test:             "should not count in-tree, inline and csi volumes if migration is enabled (when scheduling in-tree volumes)",
		},
		{
			newPod:           csiEBSOneVolPod,
			existingPods:     []*v1.Pod{inTreeTwoVolPod},
			filterName:       "csi",
			maxVols:          2,
			driverNames:      []string{csilibplugins.AWSEBSInTreePluginName, ebsCSIDriverName},
			migrationEnabled: true,
			limitSource:      "csinode",
			test:             "should count in-tree and csi volumes if migration is enabled (when scheduling csi volumes)",
			wantStatus:       fwk.NewStatus(fwk.Unschedulable, ErrReasonMaxVolumeCountExceeded),
		},
		// ephemeral volumes
		{
			newPod:           ephemeralVolumePod,
			filterName:       "csi",
			ephemeralEnabled: true,
			driverNames:      []string{ebsCSIDriverName},
			limitSource:      "csinode-with-no-limit",
			test:             "ephemeral volume missing",
			wantStatus:       fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `looking up PVC test/abc-xyz: persistentvolumeclaims "abc-xyz" not found`),
		},
		{
			newPod:           ephemeralVolumePod,
			filterName:       "csi",
			ephemeralEnabled: true,
			extraClaims:      []v1.PersistentVolumeClaim{*conflictingClaim},
			driverNames:      []string{ebsCSIDriverName},
			limitSource:      "csinode-with-no-limit",
			test:             "ephemeral volume not owned",
			wantStatus:       fwk.AsStatus(errors.New("PVC test/abc-xyz was not created for pod test/abc (pod is not owner)")),
		},
		{
			newPod:           ephemeralVolumePod,
			filterName:       "csi",
			ephemeralEnabled: true,
			extraClaims:      []v1.PersistentVolumeClaim{*ephemeralClaim},
			driverNames:      []string{ebsCSIDriverName},
			limitSource:      "csinode-with-no-limit",
			test:             "ephemeral volume unbound",
		},
		{
			newPod:           ephemeralVolumePod,
			filterName:       "csi",
			ephemeralEnabled: true,
			extraClaims:      []v1.PersistentVolumeClaim{*ephemeralClaim},
			driverNames:      []string{ebsCSIDriverName},
			existingPods:     []*v1.Pod{runningPod, csiEBSTwoVolPod},
			maxVols:          2,
			limitSource:      "csinode",
			test:             "ephemeral doesn't when node volume limit <= pods CSI volume",
			wantStatus:       fwk.NewStatus(fwk.Unschedulable, ErrReasonMaxVolumeCountExceeded),
		},
		{
			newPod:           csiEBSOneVolPod,
			filterName:       "csi",
			ephemeralEnabled: true,
			extraClaims:      []v1.PersistentVolumeClaim{*ephemeralClaimX, *ephemeralClaimY},
			driverNames:      []string{ebsCSIDriverName},
			existingPods:     []*v1.Pod{runningPod, ephemeralTwoVolumePod},
			maxVols:          2,
			limitSource:      "csinode",
			test:             "ephemeral doesn't when node volume limit <= pods ephemeral CSI volume",
			wantStatus:       fwk.NewStatus(fwk.Unschedulable, ErrReasonMaxVolumeCountExceeded),
		},
		{
			newPod:           csiEBSOneVolPod,
			filterName:       "csi",
			ephemeralEnabled: false,
			extraClaims:      []v1.PersistentVolumeClaim{*ephemeralClaim},
			driverNames:      []string{ebsCSIDriverName},
			existingPods:     []*v1.Pod{runningPod, ephemeralVolumePod, csiEBSTwoVolPod},
			maxVols:          3,
			limitSource:      "csinode",
			test:             "persistent doesn't when node volume limit <= pods ephemeral CSI volume + persistent volume, ephemeral disabled",
			wantStatus:       fwk.NewStatus(fwk.Unschedulable, ErrReasonMaxVolumeCountExceeded),
		},
		{
			newPod:           csiEBSOneVolPod,
			filterName:       "csi",
			ephemeralEnabled: true,
			extraClaims:      []v1.PersistentVolumeClaim{*ephemeralClaim},
			driverNames:      []string{ebsCSIDriverName},
			existingPods:     []*v1.Pod{runningPod, ephemeralVolumePod, csiEBSTwoVolPod},
			maxVols:          3,
			limitSource:      "csinode",
			test:             "persistent doesn't when node volume limit <= pods ephemeral CSI volume + persistent volume",
			wantStatus:       fwk.NewStatus(fwk.Unschedulable, ErrReasonMaxVolumeCountExceeded),
		},
		{
			newPod:           csiEBSOneVolPod,
			filterName:       "csi",
			ephemeralEnabled: true,
			extraClaims:      []v1.PersistentVolumeClaim{*ephemeralClaim},
			driverNames:      []string{ebsCSIDriverName},
			existingPods:     []*v1.Pod{runningPod, ephemeralVolumePod, csiEBSTwoVolPod},
			maxVols:          5,
			limitSource:      "csinode",
			test:             "persistent okay when node volume limit > pods ephemeral CSI volume + persistent volume",
		},
		{
			newPod:              onlyConfigmapAndSecretVolPod,
			filterName:          "csi",
			maxVols:             2,
			driverNames:         []string{ebsCSIDriverName},
			test:                "skip Filter when the pod only uses secrets and configmaps",
			limitSource:         "csinode",
			wantPreFilterStatus: fwk.NewStatus(fwk.Skip),
		},
		{
			newPod:      pvcPodWithConfigmapAndSecret,
			filterName:  "csi",
			maxVols:     2,
			driverNames: []string{ebsCSIDriverName},
			test:        "don't skip Filter when the pod has pvcs",
			limitSource: "csinode",
		},
		{
			newPod:           ephemeralPodWithConfigmapAndSecret,
			filterName:       "csi",
			ephemeralEnabled: true,
			driverNames:      []string{ebsCSIDriverName},
			limitSource:      "csinode-with-no-limit",
			test:             "don't skip Filter when the pod has ephemeral volumes",
			wantStatus:       fwk.NewStatus(fwk.UnschedulableAndUnresolvable, `looking up PVC test/abc-xyz: persistentvolumeclaims "abc-xyz" not found`),
		},
		{
			newPod:           inlineMigratablePodWithConfigmapAndSecret,
			existingPods:     []*v1.Pod{inTreeTwoVolPod},
			filterName:       "csi",
			maxVols:          2,
			driverNames:      []string{csilibplugins.AWSEBSInTreePluginName, ebsCSIDriverName},
			migrationEnabled: true,
			limitSource:      "csinode",
			test:             "don't skip Filter when the pod has inline migratable volumes",
			wantStatus:       fwk.NewStatus(fwk.Unschedulable, ErrReasonMaxVolumeCountExceeded),
		},
	}

	// running attachable predicate tests with feature gate and limit present on nodes
	for _, test := range tests {
		t.Run(test.test, func(t *testing.T) {
			node, csiNode := getNodeWithPodAndVolumeLimits(test.limitSource, test.existingPods, test.maxVols, test.driverNames...)
			if csiNode != nil {
				enableMigrationOnNode(csiNode, csilibplugins.AWSEBSInTreePluginName)
			}
			csiTranslator := csitrans.New()
			fakecli := buildFakeClientWithVALister(test.vaCount, test.driverNames...)
			informerFactory := informers.NewSharedInformerFactory(fakecli, 0)
			if err := informerFactory.Storage().V1().VolumeAttachments().Informer().AddIndexers(cache.Indexers{vaIndexKey: volumeAttachmentIndexer}); err != nil {
				t.Error(err)
			}
			_, ctx := ktesting.NewTestContext(t)
			informerFactory.StartWithContext(ctx)
			informerFactory.WaitForCacheSyncWithContext(ctx)
			p := &CSILimits{
				csiManager:           NewCSIManager(getFakeCSINodeLister(csiNode)),
				pvLister:             getFakeCSIPVLister(test.filterName, test.driverNames...),
				pvcLister:            append(getFakeCSIPVCLister(test.filterName, scName, test.driverNames...), test.extraClaims...),
				scLister:             getFakeCSIStorageClassLister(scName, test.driverNames[0]),
				vaIndexer:            informerFactory.Storage().V1().VolumeAttachments().Informer().GetIndexer(),
				randomVolumeIDPrefix: rand.String(32),
				translator:           csiTranslator,
			}
			state := framework.NewCycleState()
			_, gotPreFilterStatus := p.PreFilter(ctx, state, test.newPod, nil)
			if diff := cmp.Diff(test.wantPreFilterStatus, gotPreFilterStatus, statusCmpOpts...); diff != "" {
				t.Errorf("PreFilter status does not match (-want, +got):\n%s", diff)
			}
			if gotPreFilterStatus.Code() != fwk.Skip {
				gotStatus := p.Filter(ctx, state, test.newPod, node)
				if diff := cmp.Diff(test.wantStatus, gotStatus, statusCmpOpts...); diff != "" {
					t.Errorf("Filter status with CycleState does not match (-want, +got):\n%s", diff)
				}
				gotClonedStatus := p.Filter(ctx, state.Clone(), test.newPod, node)
				if diff := cmp.Diff(test.wantStatus, gotClonedStatus, statusCmpOpts...); diff != "" {
					t.Errorf("Filter status with cloned CycleState does not match (-want, +got):\n%s", diff)
				}
				gotFallbackStatus := p.Filter(ctx, nil, test.newPod, node)
				if diff := cmp.Diff(test.wantStatus, gotFallbackStatus, statusCmpOpts...); diff != "" {
					t.Errorf("Filter fallback status does not match (-want, +got):\n%s", diff)
				}
			}
		})
	}
}

func TestCSILimitsUnrelatedDrivers(t *testing.T) {
	tests := []struct {
		name                 string
		pod                  *v1.Pod
		wantStatus           *fwk.Status
		wantAttachmentLookup bool
	}{
		{
			name: "only unlimited drivers",
			pod:  st.MakePod().PVC("csi-pd.csi.storage.gke.io-1").Obj(),
		},
		{
			name:                 "limited and unlimited drivers",
			pod:                  st.MakePod().PVC("csi-pd.csi.storage.gke.io-1").PVC("csi-ebs.csi.aws.com-1").Obj(),
			wantStatus:           fwk.NewStatus(fwk.Unschedulable, ErrReasonMaxVolumeCountExceeded),
			wantAttachmentLookup: true,
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			// EBS is limited to two volumes; GCE is unlimited. The existing pod and
			// VolumeAttachment fill the EBS limit, so another EBS volume must be rejected.
			runningPod := st.MakePod().PVC("csi-ebs.csi.aws.com-3").Obj()
			node, csiNode := getNodeWithPodAndVolumeLimits("csinode", []*v1.Pod{runningPod}, 2, ebsCSIDriverName, gceCSIDriverName)
			csiNode.Spec.Drivers[1].Allocatable = nil
			vaIndexer := &trackingVolumeAttachmentIndexer{
				Indexer: cache.NewIndexer(cache.MetaNamespaceKeyFunc, cache.Indexers{vaIndexKey: volumeAttachmentIndexer}),
			}
			va := st.MakeVolumeAttachment().Name("va").NodeName(node.Node().Name).Attacher(ebsCSIDriverName).
				Source(storagev1.VolumeAttachmentSource{PersistentVolumeName: new("csi-ebs.csi.aws.com-0")}).Obj()
			if err := vaIndexer.Add(va); err != nil {
				t.Fatal(err)
			}
			p := &CSILimits{
				csiManager: NewCSIManager(getFakeCSINodeLister(csiNode)),
				pvLister:   getFakeCSIPVLister("csi", ebsCSIDriverName, gceCSIDriverName),
				pvcLister:  getFakeCSIPVCLister("csi", scName, ebsCSIDriverName, gceCSIDriverName),
				vaIndexer:  vaIndexer,
				translator: csitrans.New(),
			}
			_, ctx := ktesting.NewTestContext(t)
			if diff := cmp.Diff(test.wantStatus, p.Filter(ctx, nil, test.pod, node), statusCmpOpts...); diff != "" {
				t.Errorf("Filter status does not match (-want, +got):\n%s", diff)
			}
			if vaIndexer.lookupCalled != test.wantAttachmentLookup {
				t.Errorf("VolumeAttachment lookup = %v, want %v", vaIndexer.lookupCalled, test.wantAttachmentLookup)
			}
		})
	}
}

// Track lookups because the unlimited-driver pod succeeds with or without the guard.
type trackingVolumeAttachmentIndexer struct {
	cache.Indexer
	lookupCalled bool
}

func (i *trackingVolumeAttachmentIndexer) ByIndex(indexName, indexedValue string) ([]interface{}, error) {
	i.lookupCalled = true
	return i.Indexer.ByIndex(indexName, indexedValue)
}

func TestCSILimitsQHint(t *testing.T) {
	podEbs := st.MakePod().PVC("csi-ebs.csi.aws.com-2")

	tests := []struct {
		newPod                 *v1.Pod
		deletedPod             *v1.Pod
		deletedPodNotScheduled bool
		test                   string
		wantQHint              fwk.QueueingHint
	}{
		{
			newPod:     podEbs.Obj(),
			deletedPod: st.MakePod().PVC("placeholder").Obj(),
			test:       "return a Queue when a deleted pod has a PVC",
			wantQHint:  fwk.Queue,
		},
		{
			newPod:     podEbs.Obj(),
			deletedPod: st.MakePod().Volume(v1.Volume{VolumeSource: v1.VolumeSource{AWSElasticBlockStore: &v1.AWSElasticBlockStoreVolumeSource{}}}).Obj(),
			test:       "return a Queue when a deleted pod has a inline migratable volume",
			wantQHint:  fwk.Queue,
		},
		{
			newPod:     podEbs.Obj(),
			deletedPod: st.MakePod().Obj(),
			test:       "return a QueueSkip when a deleted pod doesn't have any volume",
			wantQHint:  fwk.QueueSkip,
		},
		{
			newPod:                 podEbs.Obj(),
			deletedPod:             st.MakePod().PVC("csi-ebs.csi.aws.com-0").Obj(),
			deletedPodNotScheduled: true,
			test:                   "return a QueueSkip when a deleted pod is not scheduled.",
			wantQHint:              fwk.QueueSkip,
		},
	}

	for _, test := range tests {
		t.Run(test.test, func(t *testing.T) {
			node, csiNode := getNodeWithPodAndVolumeLimits("csiNode", []*v1.Pod{}, 1, "")
			if csiNode != nil {
				enableMigrationOnNode(csiNode, csilibplugins.AWSEBSDriverName)
			}
			if !test.deletedPodNotScheduled {
				test.deletedPod.Spec.NodeName = node.Node().Name
			} else {
				test.deletedPod.Spec.NodeName = ""
			}

			p := &CSILimits{
				randomVolumeIDPrefix: rand.String(32),
				translator:           csitrans.New(),
			}
			logger, _ := ktesting.NewTestContext(t)
			qhint, err := p.isSchedulableAfterAssignedPodDeleted(logger, test.newPod, test.deletedPod, nil)
			if err != nil {
				t.Errorf("isSchedulableAfterAssignedPodDeleted failed: %v", err)
			}
			if qhint != test.wantQHint {
				t.Errorf("QHint does not match: %v, want: %v", qhint, test.wantQHint)
			}
		})
	}
}

func TestCSILimitsAddedPVCQHint(t *testing.T) {
	tests := []struct {
		test      string
		newPod    *v1.Pod
		addedPvc  *v1.PersistentVolumeClaim
		wantQHint fwk.QueueingHint
	}{
		{
			test:      "a pod isn't in the same namespace as an added PVC",
			newPod:    st.MakePod().Namespace("ns1").Obj(),
			addedPvc:  st.MakePersistentVolumeClaim().Namespace("ns2").Obj(),
			wantQHint: fwk.QueueSkip,
		},
		{
			test: "a pod is in the same namespace as an added PVC",
			newPod: st.MakePod().Namespace("ns1").Volume(
				v1.Volume{
					VolumeSource: v1.VolumeSource{
						PersistentVolumeClaim: &v1.PersistentVolumeClaimVolumeSource{
							ClaimName: "pvc1",
						},
					},
				}).Obj(),
			addedPvc:  st.MakePersistentVolumeClaim().Name("pvc1").Namespace("ns1").Obj(),
			wantQHint: fwk.Queue,
		},
		{
			test: "a pod has an ephemeral volume related to an added PVC",
			newPod: st.MakePod().Name("pod1").Namespace("ns1").Volume(
				v1.Volume{
					Name: "ephemeral",
					VolumeSource: v1.VolumeSource{
						Ephemeral: &v1.EphemeralVolumeSource{},
					},
				},
			).Obj(),
			addedPvc:  st.MakePersistentVolumeClaim().Name("pod1-ephemeral").Namespace("ns1").Obj(),
			wantQHint: fwk.Queue,
		},
		{
			test: "a pod doesn't have the same PVC as an added PVC",
			newPod: st.MakePod().Namespace("ns1").Volume(
				v1.Volume{
					VolumeSource: v1.VolumeSource{
						PersistentVolumeClaim: &v1.PersistentVolumeClaimVolumeSource{
							ClaimName: "pvc1",
						},
					},
				},
			).Obj(),
			addedPvc:  st.MakePersistentVolumeClaim().Name("pvc2").Namespace("ns1").Obj(),
			wantQHint: fwk.QueueSkip,
		},
		{
			test:      "a pod doesn't have any PVC attached",
			newPod:    st.MakePod().Namespace("ns1").Obj(),
			addedPvc:  st.MakePersistentVolumeClaim().Name("pvc2").Namespace("ns1").Obj(),
			wantQHint: fwk.QueueSkip,
		},
	}

	for _, test := range tests {
		t.Run(test.test, func(t *testing.T) {
			p := &CSILimits{}
			logger, _ := ktesting.NewTestContext(t)

			qhint, err := p.isSchedulableAfterPVCAdded(logger, test.newPod, nil, test.addedPvc)
			if err != nil {
				t.Errorf("isSchedulableAfterPVCAdded failed: %v", err)
			}
			if qhint != test.wantQHint {
				t.Errorf("QHint does not match: %v, want: %v", qhint, test.wantQHint)
			}
		})
	}
}

func TestCSILimitsDeletedVolumeAttachmentQHint(t *testing.T) {
	tests := []struct {
		test        string
		newPod      *v1.Pod
		existingPVC *v1.PersistentVolumeClaim
		deletedVA   *storagev1.VolumeAttachment
		wantQHint   fwk.QueueingHint
	}{
		{
			test: "a pod has PVC when VolumeAttachment is deleting",
			newPod: st.MakePod().Namespace("ns1").Volume(
				v1.Volume{
					VolumeSource: v1.VolumeSource{
						PersistentVolumeClaim: &v1.PersistentVolumeClaimVolumeSource{
							ClaimName: "pvc1",
						},
					},
				},
			).Obj(),
			existingPVC: st.MakePersistentVolumeClaim().Name("pvc1").Namespace("ns1").
				VolumeName("pv1").Obj(),
			deletedVA: st.MakeVolumeAttachment().Name("volumeattachment1").
				NodeName("fake-node").
				Attacher("test.storage.gke.io").
				Source(storagev1.VolumeAttachmentSource{PersistentVolumeName: ptr.To("pv1")}).Obj(),
			wantQHint: fwk.Queue,
		},
		{
			test: "a pod has an Inline Migratable volume (AWSEBSDriver) when VolumeAttachment (AWSEBSDriver) is deleting (match)",
			newPod: st.MakePod().Namespace("ns1").Volume(
				v1.Volume{
					VolumeSource: v1.VolumeSource{
						AWSElasticBlockStore: &v1.AWSElasticBlockStoreVolumeSource{
							VolumeID: "test",
						},
					},
				},
			).Obj(),
			deletedVA: st.MakeVolumeAttachment().Name("volumeattachment1").
				NodeName("fake-node").
				Attacher("ebs.csi.aws.com").
				Source(storagev1.VolumeAttachmentSource{
					InlineVolumeSpec: &v1.PersistentVolumeSpec{
						PersistentVolumeSource: v1.PersistentVolumeSource{
							CSI: &v1.CSIPersistentVolumeSource{
								Driver: "ebs.csi.aws.com",
							},
						},
					},
				}).Obj(),
			wantQHint: fwk.Queue,
		},
		{
			test: "a pod has an Inline Migratable volume (GCEPDDriver) when VolumeAttachment (AWSEBSDriver) is deleting (no match)",
			newPod: st.MakePod().Namespace("ns1").Volume(
				v1.Volume{
					VolumeSource: v1.VolumeSource{
						GCEPersistentDisk: &v1.GCEPersistentDiskVolumeSource{
							PDName: "test",
						},
					},
				},
			).Obj(),
			deletedVA: st.MakeVolumeAttachment().Name("volumeattachment1").
				NodeName("fake-node").
				Attacher("ebs.csi.aws.com").
				Source(storagev1.VolumeAttachmentSource{
					InlineVolumeSpec: &v1.PersistentVolumeSpec{
						PersistentVolumeSource: v1.PersistentVolumeSource{
							CSI: &v1.CSIPersistentVolumeSource{
								Driver: "ebs.csi.aws.com",
							},
						},
					},
				}).Obj(),
			wantQHint: fwk.QueueSkip,
		},
		{
			test: "a pod has an Inline Migratable volume (AWSEBSDriver) and PVC when VolumeAttachment (AWSEBSDriver) is deleting",
			newPod: st.MakePod().Namespace("ns1").Volume(
				v1.Volume{
					VolumeSource: v1.VolumeSource{
						AWSElasticBlockStore: &v1.AWSElasticBlockStoreVolumeSource{
							VolumeID: "test",
						},
					},
				},
			).Volume(
				v1.Volume{
					VolumeSource: v1.VolumeSource{
						PersistentVolumeClaim: &v1.PersistentVolumeClaimVolumeSource{
							ClaimName: "pvc1",
						},
					},
				},
			).Obj(),
			existingPVC: st.MakePersistentVolumeClaim().Name("pvc1").Namespace("ns1").
				VolumeName("pv1").Obj(),
			deletedVA: st.MakeVolumeAttachment().Name("volumeattachment1").
				NodeName("fake-node").
				Attacher("ebs.csi.aws.com").
				Source(storagev1.VolumeAttachmentSource{
					InlineVolumeSpec: &v1.PersistentVolumeSpec{
						PersistentVolumeSource: v1.PersistentVolumeSource{
							CSI: &v1.CSIPersistentVolumeSource{
								Driver: "ebs.csi.aws.com",
							},
						},
					},
				}).Obj(),
			wantQHint: fwk.Queue,
		},
		{
			test: "a pod has an Inline Migratable volume (AWSEBSDriver) and PVC when VolumeAttachment (AWSEBSDriver)  is deleting",
			newPod: st.MakePod().Namespace("ns1").Volume(
				v1.Volume{
					VolumeSource: v1.VolumeSource{
						AWSElasticBlockStore: &v1.AWSElasticBlockStoreVolumeSource{
							VolumeID: "test",
						},
					},
				},
			).Volume(
				v1.Volume{
					VolumeSource: v1.VolumeSource{
						PersistentVolumeClaim: &v1.PersistentVolumeClaimVolumeSource{
							ClaimName: "pvc1",
						},
					},
				},
			).Obj(),
			existingPVC: st.MakePersistentVolumeClaim().Name("pvc1").Namespace("ns1").
				VolumeName("pv1").Obj(),
			deletedVA: st.MakeVolumeAttachment().Name("volumeattachment1").
				NodeName("fake-node").
				Attacher("test.storage.gke.io").
				Source(storagev1.VolumeAttachmentSource{PersistentVolumeName: ptr.To("pv1")}).Obj(),
			wantQHint: fwk.Queue,
		},
		{
			test:   "a pod has no PVC when VolumeAttachment is deleting",
			newPod: st.MakePod().Namespace("ns1").Obj(),
			deletedVA: st.MakeVolumeAttachment().Name("volumeattachment1").
				NodeName("fake-node").
				Attacher("test.storage.gke.io").
				Source(storagev1.VolumeAttachmentSource{PersistentVolumeName: ptr.To("pv1")}).Obj(),
			wantQHint: fwk.QueueSkip,
		},
	}

	for _, test := range tests {
		t.Run(test.test, func(t *testing.T) {
			var pvcList tf.PersistentVolumeClaimLister
			if test.existingPVC != nil {
				pvcList = append(pvcList, *test.existingPVC)
			}
			p := &CSILimits{
				pvcLister:  pvcList,
				translator: csitrans.New(),
			}
			logger, _ := ktesting.NewTestContext(t)

			qhint, err := p.isSchedulableAfterVolumeAttachmentDeleted(logger, test.newPod, test.deletedVA, nil)
			if err != nil {
				t.Errorf("isSchedulableAfterVolumeAttachmentDeleted failed: %v", err)
			}
			if qhint != test.wantQHint {
				t.Errorf("QHint does not match: %v, want: %v", qhint, test.wantQHint)
			}
		})
	}
}

func TestCSILimitsAfterCSINodeUpdatedQHint(t *testing.T) {
	p := &CSILimits{}
	testPod := st.MakePod().Name("test-pod").Namespace("ns1").
		PVC("csi-ebs.csi.aws.com-0").Obj()

	logger, _ := ktesting.NewTestContext(t)

	tests := []struct {
		name       string
		oldDrivers []storagev1.CSINodeDriver
		newDrivers []storagev1.CSINodeDriver
		wantQHint  fwk.QueueingHint
	}{
		{
			name: "limit raised, queue",
			oldDrivers: []storagev1.CSINodeDriver{{
				Name:   "ebs.csi.aws.com",
				NodeID: "test-node",
				Allocatable: &storagev1.VolumeNodeResources{
					Count: ptr.To(int32(1)),
				},
			}},
			newDrivers: []storagev1.CSINodeDriver{{
				Name:   "ebs.csi.aws.com",
				NodeID: "test-node",
				Allocatable: &storagev1.VolumeNodeResources{
					Count: ptr.To(int32(2)),
				},
			}},
			wantQHint: fwk.Queue,
		},
		{
			name: "limit decreased, skip queueing",
			oldDrivers: []storagev1.CSINodeDriver{{
				Name:   "ebs.csi.aws.com",
				NodeID: "test-node",
				Allocatable: &storagev1.VolumeNodeResources{
					Count: ptr.To(int32(2)),
				},
			}},
			newDrivers: []storagev1.CSINodeDriver{{
				Name:   "ebs.csi.aws.com",
				NodeID: "test-node",
				Allocatable: &storagev1.VolumeNodeResources{
					Count: ptr.To(int32(1)),
				},
			}},
			wantQHint: fwk.QueueSkip,
		},
		{
			name: "limit unchanged, skip queueing",
			oldDrivers: []storagev1.CSINodeDriver{{
				Name:   "ebs.csi.aws.com",
				NodeID: "test-node",
				Allocatable: &storagev1.VolumeNodeResources{
					Count: ptr.To(int32(1)),
				},
			}},
			newDrivers: []storagev1.CSINodeDriver{{
				Name:   "ebs.csi.aws.com",
				NodeID: "test-node",
				Allocatable: &storagev1.VolumeNodeResources{
					Count: ptr.To(int32(1)),
				},
			}},
			wantQHint: fwk.QueueSkip,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			oldCSINode := &storagev1.CSINode{
				ObjectMeta: metav1.ObjectMeta{Name: "test-node"},
				Spec: storagev1.CSINodeSpec{
					Drivers: tt.oldDrivers,
				},
			}
			newCSINode := &storagev1.CSINode{
				ObjectMeta: metav1.ObjectMeta{Name: "test-node"},
				Spec: storagev1.CSINodeSpec{
					Drivers: tt.newDrivers,
				},
			}
			qhint, err := p.isSchedulableAfterCSINodeUpdated(logger, testPod, oldCSINode, newCSINode)
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if qhint != tt.wantQHint {
				t.Errorf("wrong qhint: got=%v, want=%v", qhint, tt.wantQHint)
			}
		})
	}
}

func buildFakeClientWithVALister(count int, driverNames ...string) *fake.Clientset {
	vas := []runtime.Object{}
	for _, driver := range driverNames {
		for j := 0; j < count; j++ {
			pvName := fmt.Sprintf("csi-%s-%d", driver, j)
			va := &storagev1.VolumeAttachment{
				ObjectMeta: metav1.ObjectMeta{
					Name: fmt.Sprintf("va-%s-%d", driver, j),
				},
				Spec: storagev1.VolumeAttachmentSpec{
					NodeName: "node-for-max-pd-test-1",
					Attacher: driver,
					Source: storagev1.VolumeAttachmentSource{
						PersistentVolumeName: &pvName,
					},
				},
			}
			vas = append(vas, va)
		}
	}
	fakeCli := fake.NewClientset(vas...)
	return fakeCli
}

func getFakeCSIPVLister(volumeName string, driverNames ...string) tf.PersistentVolumeLister {
	pvLister := tf.PersistentVolumeLister{}
	for _, driver := range driverNames {
		for j := 0; j < 4; j++ {
			volumeHandle := fmt.Sprintf("%s-%s-%d", volumeName, driver, j)
			pv := v1.PersistentVolume{
				ObjectMeta: metav1.ObjectMeta{Name: volumeHandle},
				Spec: v1.PersistentVolumeSpec{
					PersistentVolumeSource: v1.PersistentVolumeSource{
						CSI: &v1.CSIPersistentVolumeSource{
							Driver:       driver,
							VolumeHandle: volumeHandle,
						},
					},
				},
			}

			switch driver {
			case csilibplugins.AWSEBSInTreePluginName:
				pv.Spec.PersistentVolumeSource = v1.PersistentVolumeSource{
					AWSElasticBlockStore: &v1.AWSElasticBlockStoreVolumeSource{
						VolumeID: volumeHandle,
					},
				}
			case hostpathInTreePluginName:
				pv.Spec.PersistentVolumeSource = v1.PersistentVolumeSource{
					HostPath: &v1.HostPathVolumeSource{
						Path: "/tmp",
					},
				}
			default:
				pv.Spec.PersistentVolumeSource = v1.PersistentVolumeSource{
					CSI: &v1.CSIPersistentVolumeSource{
						Driver:       driver,
						VolumeHandle: volumeHandle,
					},
				}
			}
			pvLister = append(pvLister, pv)
		}
	}

	return pvLister
}

func getFakeCSIPVCLister(volumeName, scName string, driverNames ...string) tf.PersistentVolumeClaimLister {
	pvcLister := tf.PersistentVolumeClaimLister{}
	for _, driver := range driverNames {
		for j := 0; j < 4; j++ {
			v := fmt.Sprintf("%s-%s-%d", volumeName, driver, j)
			pvc := v1.PersistentVolumeClaim{
				ObjectMeta: metav1.ObjectMeta{Name: v},
				Spec:       v1.PersistentVolumeClaimSpec{VolumeName: v},
			}
			pvcLister = append(pvcLister, pvc)
		}
	}

	pvcLister = append(pvcLister, v1.PersistentVolumeClaim{
		ObjectMeta: metav1.ObjectMeta{Name: volumeName + "-4"},
		Spec:       v1.PersistentVolumeClaimSpec{StorageClassName: &scName},
	})
	pvcLister = append(pvcLister, v1.PersistentVolumeClaim{
		ObjectMeta: metav1.ObjectMeta{Name: volumeName + "-5"},
		Spec:       v1.PersistentVolumeClaimSpec{},
	})
	// a pvc with missing PV but available storageclass.
	pvcLister = append(pvcLister, v1.PersistentVolumeClaim{
		ObjectMeta: metav1.ObjectMeta{Name: volumeName + "-6"},
		Spec:       v1.PersistentVolumeClaimSpec{StorageClassName: &scName, VolumeName: "missing-in-action"},
	})
	return pvcLister
}

func enableMigrationOnNode(csiNode *storagev1.CSINode, pluginName string) {
	nodeInfoAnnotations := csiNode.GetAnnotations()
	if nodeInfoAnnotations == nil {
		nodeInfoAnnotations = map[string]string{}
	}

	newAnnotationSet := sets.New[string]()
	newAnnotationSet.Insert(pluginName)
	nas := strings.Join(sets.List(newAnnotationSet), ",")
	nodeInfoAnnotations[v1.MigratedPluginsAnnotationKey] = nas

	csiNode.Annotations = nodeInfoAnnotations
}

func getFakeCSIStorageClassLister(scName, provisionerName string) tf.StorageClassLister {
	return tf.StorageClassLister{
		{
			ObjectMeta:  metav1.ObjectMeta{Name: scName},
			Provisioner: provisionerName,
		},
	}
}

func getFakeCSINodeLister(csiNode *storagev1.CSINode) tf.CSINodeLister {
	csiNodeLister := tf.CSINodeLister{}
	if csiNode != nil {
		csiNodeLister = append(csiNodeLister, *csiNode.DeepCopy())
	}
	return csiNodeLister
}

func getNodeWithPodAndVolumeLimits(limitSource string, pods []*v1.Pod, limit int32, driverNames ...string) (fwk.NodeInfo, *storagev1.CSINode) {
	nodeInfo := framework.NewNodeInfo(pods...)
	node := &v1.Node{
		ObjectMeta: metav1.ObjectMeta{Name: "node-for-max-pd-test-1"},
		Status: v1.NodeStatus{
			Allocatable: v1.ResourceList{},
		},
	}
	var csiNode *storagev1.CSINode

	initCSINode := func() {
		csiNode = &storagev1.CSINode{
			ObjectMeta: metav1.ObjectMeta{Name: "node-for-max-pd-test-1"},
			Spec: storagev1.CSINodeSpec{
				Drivers: []storagev1.CSINodeDriver{},
			},
		}
	}

	addDriversCSINode := func(addLimits bool) {
		initCSINode()
		for _, driver := range driverNames {
			driver := storagev1.CSINodeDriver{
				Name:   driver,
				NodeID: "node-for-max-pd-test-1",
			}
			if addLimits {
				driver.Allocatable = &storagev1.VolumeNodeResources{
					Count: ptr.To(limit),
				}
			}
			csiNode.Spec.Drivers = append(csiNode.Spec.Drivers, driver)
		}
	}

	switch limitSource {
	case "csinode":
		addDriversCSINode(true)
	case "csinode-with-no-limit":
		addDriversCSINode(false)
	case "no-csi-driver":
		initCSINode()
	default:
		// Do nothing.
	}

	nodeInfo.SetNode(node)
	return nodeInfo, csiNode
}

// fakeCSIDriverLister is a minimal lister for CSIDriver used in tests.
type fakeCSIDriverLister []storagev1.CSIDriver

func (l fakeCSIDriverLister) Get(name string) (*storagev1.CSIDriver, error) {
	for i := range l {
		if l[i].Name == name {
			return &l[i], nil
		}
	}
	return nil, apierrors.NewNotFound(schema.GroupResource{Group: "storage.k8s.io", Resource: "csidrivers"}, name)
}

func (l fakeCSIDriverLister) List(selector labels.Selector) ([]*storagev1.CSIDriver, error) {
	return nil, fmt.Errorf("not implemented")
}

func getFakeCSIDriverLister(driverNames ...string) fakeCSIDriverLister {
	var list fakeCSIDriverLister
	for _, name := range driverNames {
		list = append(list, storagev1.CSIDriver{ObjectMeta: metav1.ObjectMeta{Name: name}})
	}
	return list
}

func getFakeCSIDriverListerWithPreventPodSchedulingIfMissing(driverNames ...string) fakeCSIDriverLister {
	var list fakeCSIDriverLister
	for _, name := range driverNames {
		list = append(list, storagev1.CSIDriver{
			ObjectMeta: metav1.ObjectMeta{Name: name},
			Spec: storagev1.CSIDriverSpec{
				PreventPodSchedulingIfMissing: ptr.To(true),
			},
		})
	}
	return list
}

func TestVolumeLimitScalingGate(t *testing.T) {
	// Pod uses a PVC that resolves to the EBS CSI driver via PV
	newPod := st.MakePod().PVC("csi-ebs.csi.aws.com-0").Obj()

	cases := []struct {
		name                          string
		enableVolumeLimitScaling      bool
		limitSource                   string
		limit                         int32
		csiDriverPresent              bool
		preventPodSchedulingIfMissing bool
		wantStatus                    *fwk.Status
	}{
		{
			name:                          "gate enabled - allow scheduling when CSIDriver exists but PreventPodSchedulingIfMissing is not set",
			enableVolumeLimitScaling:      true,
			limitSource:                   "no-csi-driver",
			limit:                         0,
			csiDriverPresent:              true,
			preventPodSchedulingIfMissing: false,
			wantStatus:                    nil,
		},
		{
			name:                          "gate enabled - fail when driver not installed and PreventPodSchedulingIfMissing is true",
			enableVolumeLimitScaling:      true,
			limitSource:                   "no-csi-driver",
			limit:                         0,
			csiDriverPresent:              true,
			preventPodSchedulingIfMissing: true,
			wantStatus:                    fwk.NewStatus(fwk.Unschedulable, fmt.Sprintf("%s CSI driver is not installed on the node", ebsCSIDriverName)),
		},
		{
			name:                          "gate disabled - skip driver presence check (regardless of CSIDriver presence)",
			enableVolumeLimitScaling:      false,
			limitSource:                   "no-csi-driver",
			limit:                         0,
			csiDriverPresent:              true,
			preventPodSchedulingIfMissing: true,
			wantStatus:                    nil,
		},
		{
			name:                          "gate enabled - driver installed within limit",
			enableVolumeLimitScaling:      true,
			limitSource:                   "csinode",
			limit:                         2,
			csiDriverPresent:              true,
			preventPodSchedulingIfMissing: true,
			wantStatus:                    nil,
		},
		{
			name:                          "gate enabled - allow scheduling when CSIDriver object missing",
			enableVolumeLimitScaling:      true,
			limitSource:                   "no-csi-driver",
			limit:                         0,
			csiDriverPresent:              false,
			preventPodSchedulingIfMissing: false,
			wantStatus:                    nil,
		},
	}

	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			node, csiNode := getNodeWithPodAndVolumeLimits(tt.limitSource, []*v1.Pod{}, tt.limit, ebsCSIDriverName)
			fakecli := buildFakeClientWithVALister(0, ebsCSIDriverName)
			informerFactory := informers.NewSharedInformerFactory(fakecli, 0)
			if err := informerFactory.Storage().V1().VolumeAttachments().Informer().AddIndexers(cache.Indexers{vaIndexKey: volumeAttachmentIndexer}); err != nil {
				t.Error(err)
			}
			_, ctx := ktesting.NewTestContext(t)
			informerFactory.StartWithContext(ctx)
			informerFactory.WaitForCacheSyncWithContext(ctx)

			csiTranslator := csitrans.New()
			p := &CSILimits{
				csiManager: NewCSIManager(getFakeCSINodeLister(csiNode)),
				pvLister:   getFakeCSIPVLister("csi", ebsCSIDriverName),
				pvcLister:  getFakeCSIPVCLister("csi", scName, ebsCSIDriverName),
				scLister:   getFakeCSIStorageClassLister(scName, ebsCSIDriverName),
				vaLister:   informerFactory.Storage().V1().VolumeAttachments().Lister(),
				vaIndexer:  informerFactory.Storage().V1().VolumeAttachments().Informer().GetIndexer(),
				csiDriverLister: func() fakeCSIDriverLister {
					if tt.csiDriverPresent {
						if tt.preventPodSchedulingIfMissing {
							return getFakeCSIDriverListerWithPreventPodSchedulingIfMissing(ebsCSIDriverName)
						}
						return getFakeCSIDriverLister(ebsCSIDriverName)
					}
					return getFakeCSIDriverLister()
				}(),
				enableVolumeLimitScaling: tt.enableVolumeLimitScaling,
				randomVolumeIDPrefix:     rand.String(32),
				translator:               csiTranslator,
			}

			// Ensure PreFilter doesn't skip
			state := framework.NewCycleState()
			_, preStatus := p.PreFilter(ctx, state, newPod, nil)
			if preStatus.Code() == fwk.Skip {
				t.Fatalf("unexpected PreFilter Skip")
			}
			gotStatus := p.Filter(ctx, state, newPod, node)
			if diff := cmp.Diff(tt.wantStatus, gotStatus, statusCmpOpts...); diff != "" {
				t.Errorf("Filter status with CycleState does not match (-want, +got):\n%s", diff)
			}
			gotFallbackStatus := p.Filter(ctx, nil, newPod, node)
			if diff := cmp.Diff(tt.wantStatus, gotFallbackStatus, statusCmpOpts...); diff != "" {
				t.Errorf("Filter fallback status does not match (-want, +got):\n%s", diff)
			}
		})
	}
}

type errCSIDriverLister struct {
	err error
}

func (l errCSIDriverLister) Get(string) (*storagev1.CSIDriver, error) {
	return nil, l.err
}

func (l errCSIDriverLister) List(labels.Selector) ([]*storagev1.CSIDriver, error) {
	return nil, l.err
}

func TestCSILimitsPreFilterCycleStateParity(t *testing.T) {
	t.Run("multi-node CycleState immutability and concurrent Clone", func(t *testing.T) {
		newPod := st.MakePod().PVC("csi-ebs.csi.aws.com-0").PVC("csi-ebs.csi.aws.com-0").Obj()
		statelessPod := st.MakePod().Name("stateless").Obj()
		missingPVCPod := st.MakePod().Name("missing-pvc").PVC("does-not-exist").Obj()
		sharedPodA := st.MakePod().Name("shared-a").PVC("csi-ebs.csi.aws.com-0").Obj()
		sharedPodADup := st.MakePod().Name("shared-a-dup").PVC("csi-ebs.csi.aws.com-0").Obj()
		existingPod1 := st.MakePod().Name("existing-1").PVC("csi-ebs.csi.aws.com-1").Obj()
		existingPod2 := st.MakePod().Name("existing-2").PVC("csi-ebs.csi.aws.com-2").Obj()
		inlineExistingPod := st.MakePod().Name("inline-existing").Volume(v1.Volume{
			Name: "aws-inline",
			VolumeSource: v1.VolumeSource{
				//nolint:staticcheck // SA1019: intentionally testing deprecated in-tree AWSElasticBlockStore CSI migration
				AWSElasticBlockStore: &v1.AWSElasticBlockStoreVolumeSource{VolumeID: "aws-inline-vol"},
			},
		}).Obj()

		makeNode := func(name string, limit int32, pods ...*v1.Pod) (*framework.NodeInfo, *storagev1.CSINode) {
			ni := framework.NewNodeInfo(pods...)
			ni.SetNode(&v1.Node{ObjectMeta: metav1.ObjectMeta{Name: name}})
			cn := &storagev1.CSINode{
				ObjectMeta: metav1.ObjectMeta{Name: name},
				Spec: storagev1.CSINodeSpec{
					Drivers: []storagev1.CSINodeDriver{
						{
							Name:        ebsCSIDriverName,
							NodeID:      name,
							Allocatable: &storagev1.VolumeNodeResources{Count: new(limit)},
						},
					},
				},
			}
			enableMigrationOnNode(cn, csilibplugins.AWSEBSInTreePluginName)
			return ni, cn
		}

		// nodeA: over limit (3 attached vs limit 1), but newPod shares csi-ebs.csi.aws.com-0 -> newCount == 0 -> Success.
		nodeA, csiNodeA := makeNode("node-a", 1, statelessPod, missingPVCPod, sharedPodA, sharedPodADup, existingPod1, existingPod2)
		// nodeB: at limit (1 existing pod + 1 VolumeAttachment = 2 vs limit 2), newCount == 1 -> Unschedulable.
		nodeB, csiNodeB := makeNode("node-b", 2, existingPod1)
		// nodeC: under limit (1 inline migratable existing pod + 1 PVC pod = 2 vs limit 3), newCount == 1 -> Success.
		nodeC, csiNodeC := makeNode("node-c", 3, inlineExistingPod, existingPod1)

		pvNameB := "csi-ebs.csi.aws.com-2"
		vaB := &storagev1.VolumeAttachment{
			ObjectMeta: metav1.ObjectMeta{Name: "va-node-b"},
			Spec: storagev1.VolumeAttachmentSpec{
				NodeName: "node-b",
				Attacher: ebsCSIDriverName,
				Source:   storagev1.VolumeAttachmentSource{PersistentVolumeName: &pvNameB},
			},
		}
		fakecli := fake.NewClientset(csiNodeA, csiNodeB, csiNodeC, vaB)
		informerFactory := informers.NewSharedInformerFactory(fakecli, 0)
		if err := informerFactory.Storage().V1().VolumeAttachments().Informer().AddIndexers(cache.Indexers{vaIndexKey: volumeAttachmentIndexer}); err != nil {
			t.Fatal(err)
		}
		// Register CSINode informer before starting.
		csiNodeLister := informerFactory.Storage().V1().CSINodes().Lister()
		_, ctx := ktesting.NewTestContext(t)
		informerFactory.StartWithContext(ctx)
		informerFactory.WaitForCacheSyncWithContext(ctx)

		p := &CSILimits{
			csiManager:               NewCSIManager(csiNodeLister),
			pvLister:                 getFakeCSIPVLister("csi", ebsCSIDriverName),
			pvcLister:                getFakeCSIPVCLister("csi", scName, ebsCSIDriverName),
			scLister:                 getFakeCSIStorageClassLister(scName, ebsCSIDriverName),
			vaLister:                 informerFactory.Storage().V1().VolumeAttachments().Lister(),
			vaIndexer:                informerFactory.Storage().V1().VolumeAttachments().Informer().GetIndexer(),
			csiDriverLister:          getFakeCSIDriverListerWithPreventPodSchedulingIfMissing(ebsCSIDriverName),
			enableVolumeLimitScaling: true,
			randomVolumeIDPrefix:     rand.String(32),
			translator:               csitrans.New(),
		}

		nodes := []fwk.NodeInfo{nodeA, nodeB, nodeC}
		wantCodes := []fwk.Code{fwk.Success, fwk.Unschedulable, fwk.Success}

		state := framework.NewCycleState()
		_, preStatus := p.PreFilter(ctx, state, newPod, nodes)
		if !preStatus.IsSuccess() {
			t.Fatalf("unexpected PreFilter status: %v", preStatus)
		}

		var wg sync.WaitGroup
		for range 8 {
			wg.Go(func() {
				cloned := state.Clone()
				for i, n := range nodes {
					gotState := p.Filter(ctx, state, newPod, n)
					gotClone := p.Filter(ctx, cloned, newPod, n)
					gotFallback := p.Filter(ctx, nil, newPod, n)
					if gotState.Code() != wantCodes[i] {
						t.Errorf("node %d CycleState code = %v, want %v", i, gotState.Code(), wantCodes[i])
					}
					if diff := cmp.Diff(gotFallback, gotState, statusCmpOpts...); diff != "" {
						t.Errorf("node %d CycleState parity mismatch:\n%s", i, diff)
					}
					if diff := cmp.Diff(gotFallback, gotClone, statusCmpOpts...); diff != "" {
						t.Errorf("node %d cloned CycleState parity mismatch:\n%s", i, diff)
					}
				}
			})
		}
		wg.Wait()
	})

	t.Run("multi-limited CSI drivers and CSIDriver lister error", func(t *testing.T) {
		multiPod := st.MakePod().
			PVC("csi-ebs.csi.aws.com-0").
			PVC("csi-ebs.csi.aws.com-1").
			PVC("csi-pd.csi.storage.gke.io-0").
			Obj()
		existingGCEPod := st.MakePod().Name("existing-gce").PVC("csi-pd.csi.storage.gke.io-1").Obj()
		drivers := []string{ebsCSIDriverName, gceCSIDriverName}

		for _, limit := range []int32{2, 3} {
			node, csiNode := getNodeWithPodAndVolumeLimits("csinode", []*v1.Pod{existingGCEPod}, limit, drivers...)
			fakecli := buildFakeClientWithVALister(1, gceCSIDriverName)
			informerFactory := informers.NewSharedInformerFactory(fakecli, 0)
			if err := informerFactory.Storage().V1().VolumeAttachments().Informer().AddIndexers(cache.Indexers{vaIndexKey: volumeAttachmentIndexer}); err != nil {
				t.Fatal(err)
			}
			_, ctx := ktesting.NewTestContext(t)
			informerFactory.StartWithContext(ctx)
			informerFactory.WaitForCacheSyncWithContext(ctx)

			p := &CSILimits{
				csiManager:               NewCSIManager(getFakeCSINodeLister(csiNode)),
				pvLister:                 getFakeCSIPVLister("csi", drivers...),
				pvcLister:                getFakeCSIPVCLister("csi", scName, drivers...),
				scLister:                 getFakeCSIStorageClassLister(scName, ebsCSIDriverName),
				vaLister:                 informerFactory.Storage().V1().VolumeAttachments().Lister(),
				vaIndexer:                informerFactory.Storage().V1().VolumeAttachments().Informer().GetIndexer(),
				csiDriverLister:          getFakeCSIDriverListerWithPreventPodSchedulingIfMissing(drivers...),
				enableVolumeLimitScaling: true,
				randomVolumeIDPrefix:     rand.String(32),
				translator:               csitrans.New(),
			}

			state := framework.NewCycleState()
			_, preStatus := p.PreFilter(ctx, state, multiPod, []fwk.NodeInfo{node})
			if !preStatus.IsSuccess() {
				t.Fatalf("unexpected PreFilter status: %v", preStatus)
			}
			gotWithState := p.Filter(ctx, state, multiPod, node)
			gotWithoutState := p.Filter(ctx, nil, multiPod, node)
			if diff := cmp.Diff(gotWithoutState, gotWithState, statusCmpOpts...); diff != "" {
				t.Errorf("limit=%d multi-driver parity mismatch (-withoutState +withState):\n%s", limit, diff)
			}

			// Verify CSIDriverLister non-NotFound error parity.
			p.csiDriverLister = errCSIDriverLister{err: errors.New("synthetic csidriver lister failure")}
			errState := framework.NewCycleState()
			_, _ = p.PreFilter(ctx, errState, multiPod, []fwk.NodeInfo{node})
			gotErrWithState := p.Filter(ctx, errState, multiPod, node)
			gotErrWithoutState := p.Filter(ctx, nil, multiPod, node)
			if diff := cmp.Diff(gotErrWithoutState, gotErrWithState, statusCmpOpts...); diff != "" {
				t.Errorf("CSIDriverLister error parity mismatch (-withoutState +withState):\n%s", diff)
			}
		}
	})

	t.Run("V(5) limit logging parity", func(t *testing.T) {
		newPod := st.MakePod().PVC("csi-ebs.csi.aws.com-0").Obj()
		hasLimitLog := func(t *testing.T, existing []*v1.Pod, useCycleState bool) bool {
			t.Helper()
			logger := klogtesting.NewLogger(t, klogtesting.NewConfig(klogtesting.Verbosity(5), klogtesting.BufferLogs(true)))
			ctx := klog.NewContext(t.Context(), logger)
			node, csiNode := getNodeWithPodAndVolumeLimits("csinode", existing, 2, ebsCSIDriverName)
			fakecli := buildFakeClientWithVALister(0, ebsCSIDriverName)
			informerFactory := informers.NewSharedInformerFactory(fakecli, 0)
			if err := informerFactory.Storage().V1().VolumeAttachments().Informer().AddIndexers(cache.Indexers{vaIndexKey: volumeAttachmentIndexer}); err != nil {
				t.Fatal(err)
			}
			informerFactory.StartWithContext(ctx)
			informerFactory.WaitForCacheSyncWithContext(ctx)

			p := &CSILimits{
				csiManager:           NewCSIManager(getFakeCSINodeLister(csiNode)),
				pvLister:             getFakeCSIPVLister("csi", ebsCSIDriverName),
				pvcLister:            getFakeCSIPVCLister("csi", scName, ebsCSIDriverName),
				scLister:             getFakeCSIStorageClassLister(scName, ebsCSIDriverName),
				vaIndexer:            informerFactory.Storage().V1().VolumeAttachments().Informer().GetIndexer(),
				randomVolumeIDPrefix: rand.String(32),
				translator:           csitrans.New(),
			}

			var state fwk.CycleState
			if useCycleState {
				state = framework.NewCycleState()
				_, _ = p.PreFilter(ctx, state, newPod, []fwk.NodeInfo{node})
			}
			if st := p.Filter(ctx, state, newPod, node); !st.IsSuccess() {
				t.Fatalf("unexpected Filter status: %v", st)
			}
			underlier, ok := logger.GetSink().(klogtesting.Underlier)
			if !ok {
				t.Fatal("expected klogtesting.Underlier log sink")
			}
			for _, entry := range underlier.GetBuffer().Data() {
				if entry.Message == "Found plugin volume limits" {
					return true
				}
			}
			return false
		}

		// Empty node (newCount == 1): both CycleState fast path and Fallback must log at V(5).
		if !hasLimitLog(t, nil, true) || !hasLimitLog(t, nil, false) {
			t.Errorf("expected V(5) 'Found plugin volume limits' log on empty node when newCount > 0")
		}
		// Shared RWX volume already attached (newCount == 0): neither path should log at V(5).
		sharedExisting := []*v1.Pod{st.MakePod().Name("existing-shared").PVC("csi-ebs.csi.aws.com-0").Obj()}
		if hasLimitLog(t, sharedExisting, true) || hasLimitLog(t, sharedExisting, false) {
			t.Errorf("unexpected V(5) 'Found plugin volume limits' log when newCount == 0")
		}
	})
}

func BenchmarkCSILimitsFilter(b *testing.B) {
	ctx := b.Context()
	newPod := st.MakePod().Namespace("default").PVC("csi-ebs.csi.aws.com-0").Obj()

	var objs []runtime.Object
	objs = append(objs,
		&storagev1.StorageClass{
			ObjectMeta:  metav1.ObjectMeta{Name: scName},
			Provisioner: ebsCSIDriverName,
		},
		&storagev1.CSIDriver{
			ObjectMeta: metav1.ObjectMeta{Name: ebsCSIDriverName},
		},
	)
	for j := range 4 {
		volName := fmt.Sprintf("csi-%s-%d", ebsCSIDriverName, j)
		objs = append(objs,
			&v1.PersistentVolume{
				ObjectMeta: metav1.ObjectMeta{Name: volName},
				Spec: v1.PersistentVolumeSpec{
					PersistentVolumeSource: v1.PersistentVolumeSource{
						CSI: &v1.CSIPersistentVolumeSource{
							Driver:       ebsCSIDriverName,
							VolumeHandle: volName,
						},
					},
				},
			},
			&v1.PersistentVolumeClaim{
				ObjectMeta: metav1.ObjectMeta{Namespace: "default", Name: volName},
				Spec:       v1.PersistentVolumeClaimSpec{VolumeName: volName},
			},
		)
	}

	const numNodes = 100
	nodes := make([]fwk.NodeInfo, numNodes)
	for i := range numNodes {
		nodeName := fmt.Sprintf("node-%d", i)
		objs = append(objs, &storagev1.CSINode{
			ObjectMeta: metav1.ObjectMeta{Name: nodeName},
			Spec: storagev1.CSINodeSpec{
				Drivers: []storagev1.CSINodeDriver{
					{
						Name:        ebsCSIDriverName,
						NodeID:      nodeName,
						Allocatable: &storagev1.VolumeNodeResources{Count: new(int32(10))},
					},
				},
			},
		})
		pods := make([]*v1.Pod, 0, 21)
		for pIdx := range 20 {
			pods = append(pods, st.MakePod().Namespace("default").Name(fmt.Sprintf("%s-stateless-%d", nodeName, pIdx)).Obj())
		}
		pods = append(pods, st.MakePod().Namespace("default").Name(fmt.Sprintf("%s-csi", nodeName)).PVC("csi-ebs.csi.aws.com-1").Obj())
		ni := framework.NewNodeInfo(pods...)
		ni.SetNode(&v1.Node{ObjectMeta: metav1.ObjectMeta{Name: nodeName}})
		nodes[i] = ni
	}

	fakecli := fake.NewClientset(objs...)
	informerFactory := informers.NewSharedInformerFactory(fakecli, 0)
	if err := informerFactory.Storage().V1().VolumeAttachments().Informer().AddIndexers(cache.Indexers{vaIndexKey: volumeAttachmentIndexer}); err != nil {
		b.Fatal(err)
	}
	pvLister := informerFactory.Core().V1().PersistentVolumes().Lister()
	pvcLister := informerFactory.Core().V1().PersistentVolumeClaims().Lister()
	scLister := informerFactory.Storage().V1().StorageClasses().Lister()
	vaLister := informerFactory.Storage().V1().VolumeAttachments().Lister()
	csiDriverLister := informerFactory.Storage().V1().CSIDrivers().Lister()
	csiNodeLister := informerFactory.Storage().V1().CSINodes().Lister()
	informerFactory.StartWithContext(ctx)
	informerFactory.WaitForCacheSyncWithContext(ctx)

	p := &CSILimits{
		csiManager:               NewCSIManager(csiNodeLister),
		pvLister:                 pvLister,
		pvcLister:                pvcLister,
		scLister:                 scLister,
		vaLister:                 vaLister,
		vaIndexer:                informerFactory.Storage().V1().VolumeAttachments().Informer().GetIndexer(),
		csiDriverLister:          csiDriverLister,
		enableVolumeLimitScaling: true,
		randomVolumeIDPrefix:     rand.String(32),
		translator:               csitrans.New(),
	}

	b.Run("Fallback", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			for _, n := range nodes {
				if st := p.Filter(ctx, nil, newPod, n); !st.IsSuccess() {
					b.Fatalf("unexpected Filter status: %v", st)
				}
			}
		}
	})

	b.Run("PreFilterCycleState", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			state := framework.NewCycleState()
			_, preStatus := p.PreFilter(ctx, state, newPod, nodes)
			if !preStatus.IsSuccess() {
				b.Fatalf("unexpected PreFilter status: %v", preStatus)
			}
			for _, n := range nodes {
				if st := p.Filter(ctx, state, newPod, n); !st.IsSuccess() {
					b.Fatalf("unexpected Filter status: %v", st)
				}
			}
		}
	})
}
