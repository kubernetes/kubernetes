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

package dra

import (
	"time"

	"github.com/onsi/gomega"
	"github.com/stretchr/testify/assert"

	v1 "k8s.io/api/core/v1"
	resourceapi "k8s.io/api/resource/v1"
	schedulingapi "k8s.io/api/scheduling/v1beta1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/ktesting"
	st "k8s.io/kubernetes/pkg/scheduler/testing"
)

// testWorkloadResourceClaims creates a PodGroup with resource claims and a
// Pod referencing those claims and then checks whether those claims getting
// dropped when the DRAWorkloadResourceClaims feature is enabled.
func testWorkloadResourceClaims(tCtx ktesting.TContext, workloadAPIEnabled, workloadResourceClaimsEnabled bool) {
	tCtx.Parallel()

	namespace := createTestNamespace(tCtx, nil)

	startScheduler(tCtx)
	startClaimController(tCtx)

	// controllerTimeout is the longest the ResourceClaim controller is expected
	// to take to respond.
	controllerTimeout := 15 * time.Second

	class, driverName := createTestClass(tCtx, namespace)

	slice := st.MakeResourceSlice("worker-0", driverName).Devices(device1, device2)
	_ = createSlice(tCtx, slice.Obj())

	podGroupResourceClaim := createClaim(tCtx, namespace, "-podgroup", class, claim)
	podResourceClaim := createClaim(tCtx, namespace, "", class, claim)

	podGroupName := "podgroup"
	schedGroup := &v1.PodSchedulingGroup{
		PodGroupName: &podGroupName,
	}
	podGroup := &schedulingapi.PodGroup{
		ObjectMeta: metav1.ObjectMeta{
			Name:      podGroupName,
			Namespace: namespace,
		},
		Spec: schedulingapi.PodGroupSpec{
			SchedulingPolicy: schedulingapi.PodGroupSchedulingPolicy{
				Basic: &schedulingapi.BasicSchedulingPolicy{},
			},
			ResourceClaims: []schedulingapi.PodGroupResourceClaim{
				{
					Name:              podGroupResourceClaim.Name,
					ResourceClaimName: &podGroupResourceClaim.Name,
				},
			},
		},
	}
	podGroup, err := tCtx.Client().SchedulingV1beta1().PodGroups(namespace).Create(tCtx, podGroup, metav1.CreateOptions{FieldValidation: "Strict"})
	if workloadAPIEnabled {
		tCtx.ExpectNoError(err, "create PodGroup")
		if workloadResourceClaimsEnabled {
			assert.NotEmpty(tCtx, podGroup.Spec.ResourceClaims, "should store resource claims in PodGroup spec")
		} else {
			assert.Empty(tCtx, podGroup.Spec.ResourceClaims, "should drop resource claims from PodGroup spec")
		}
	} else {
		assert.True(tCtx, apierrors.IsNotFound(err), "PodGroup API should not be available")
	}

	tCtx.Log("Creating the first Pod")
	pod := podWithClaimName.DeepCopy()
	pod.Spec.SchedulingGroup = schedGroup
	pod = createPod(tCtx, namespace, "-1", pod, podResourceClaim, podGroupResourceClaim)

	waitForClaimAllocatedToDevice(tCtx, namespace, podResourceClaim.Name, schedulingTimeout)
	waitForClaim(tCtx, namespace, podResourceClaim.Name, schedulingTimeout,
		gomega.HaveField(
			"Status.ReservedFor",
			gomega.ConsistOf(gomega.HaveField("UID", gomega.Equal(pod.UID))),
		),
		"Claim should have been reserved for the Pod.",
	)
	if workloadResourceClaimsEnabled {
		waitForClaimAllocatedToDevice(tCtx, namespace, podGroupResourceClaim.Name, schedulingTimeout)
		waitForClaim(tCtx, namespace, podGroupResourceClaim.Name, schedulingTimeout,
			gomega.HaveField(
				"Status.ReservedFor",
				gomega.ConsistOf(gomega.HaveField("UID", gomega.Equal(podGroup.UID))),
			),
			"Claim should have been reserved for the PodGroup.",
		)
	}

	waitForPodScheduled(tCtx, namespace, pod.Name)

	tCtx.Log("Creating the second Pod")
	secondPod := podWithClaimName.DeepCopy()
	secondPod.Spec.SchedulingGroup = schedGroup
	secondPod = createPod(tCtx, namespace, "-2", secondPod, podResourceClaim, podGroupResourceClaim)

	waitForClaim(tCtx, namespace, podResourceClaim.Name, schedulingTimeout,
		gomega.HaveField(
			"Status.ReservedFor",
			gomega.ConsistOf(
				gomega.HaveField("UID", gomega.Equal(pod.UID)),
				gomega.HaveField("UID", gomega.Equal(secondPod.UID)),
			),
		),
		"Claim should have been reserved for both Pods.",
	)
	if workloadResourceClaimsEnabled {
		waitForClaim(tCtx, namespace, podGroupResourceClaim.Name, schedulingTimeout,
			gomega.HaveField(
				"Status.ReservedFor",
				gomega.ConsistOf(gomega.HaveField("UID", gomega.Equal(podGroup.UID))),
			),
			"Claim should stay reserved only for the PodGroup after creating another Pod.",
		)
	}

	waitForPodScheduled(tCtx, namespace, secondPod.Name)

	tCtx.Log("Deleting the first Pod")
	deleteAndWait(tCtx, tCtx.Client().CoreV1().Pods(namespace).Delete, tCtx.Client().CoreV1().Pods(namespace).Get, pod.Name)

	waitForClaim(tCtx, namespace, podResourceClaim.Name, controllerTimeout,
		gomega.HaveField(
			"Status.ReservedFor",
			gomega.ConsistOf(
				gomega.HaveField("UID", gomega.Equal(secondPod.UID)),
			),
		),
		"Claim should only be reserved for the second Pod.",
	)
	if workloadResourceClaimsEnabled {
		tCtx.Consistently(func(tCtx ktesting.TContext) (*resourceapi.ResourceClaim, error) {
			c, err := tCtx.Client().ResourceV1().ResourceClaims(namespace).Get(tCtx, podGroupResourceClaim.Name, metav1.GetOptions{})
			return c, err
		}).
			WithTimeout(controllerTimeout).
			WithPolling(time.Second).
			Should(
				gomega.HaveField(
					"Status.ReservedFor",
					gomega.ConsistOf(gomega.HaveField("UID", gomega.Equal(podGroup.UID))),
				),
				"Claim should stay reserved for the PodGroup after deleting the first Pod.",
			)
	}

	tCtx.Log("Deleting the second Pod")
	deleteAndWait(tCtx, tCtx.Client().CoreV1().Pods(namespace).Delete, tCtx.Client().CoreV1().Pods(namespace).Get, secondPod.Name)

	waitForClaim(tCtx, namespace, podResourceClaim.Name, controllerTimeout,
		gomega.HaveField(
			"Status.ReservedFor",
			gomega.BeEmpty(),
		),
		"Claim should not be reserved after deleting the second Pod.",
	)
	if workloadResourceClaimsEnabled {
		tCtx.Consistently(func(tCtx ktesting.TContext) (*resourceapi.ResourceClaim, error) {
			c, err := tCtx.Client().ResourceV1().ResourceClaims(namespace).Get(tCtx, podGroupResourceClaim.Name, metav1.GetOptions{})
			return c, err
		}).
			WithTimeout(controllerTimeout).
			WithPolling(time.Second).
			Should(
				gomega.HaveField(
					"Status.ReservedFor",
					gomega.ConsistOf(gomega.HaveField("UID", gomega.Equal(podGroup.UID))),
				),
				"Claim should stay reserved for the PodGroup after deleting all of its Pods.",
			)

		tCtx.Log("Deleting the PodGroup")
		// Remove the finalizer. The podgroupprotection controller isn't running
		// to remove it.
		patch := []byte(`{"metadata": {"finalizers": null}}`)
		podGroup, err = tCtx.Client().SchedulingV1beta1().PodGroups(namespace).Patch(tCtx, podGroup.Name, types.StrategicMergePatchType, patch, metav1.PatchOptions{})
		tCtx.ExpectNoError(err)
		deleteAndWait(tCtx, tCtx.Client().SchedulingV1beta1().PodGroups(namespace).Delete, tCtx.Client().SchedulingV1beta1().PodGroups(namespace).Get, podGroup.Name)

		waitForClaim(tCtx, namespace, podGroupResourceClaim.Name, controllerTimeout,
			gomega.HaveField(
				"Status.ReservedFor",
				gomega.BeEmpty(),
			),
			"Claim should not be reserved for the PodGroup after deleting it.",
		)
	}
}

// testWorkloadResourceClaimsRecreate deletes one of two ResourceClaims of a
// PodGroup while a Pod is waiting for them. The controller must replace it, keep
// the other one in the PodGroup status and update the Pod so that it can be
// scheduled.
func testWorkloadResourceClaimsRecreate(tCtx ktesting.TContext) {
	tCtx.Parallel()

	namespace := createTestNamespace(tCtx, nil)

	startScheduler(tCtx)
	startClaimController(tCtx)

	controllerTimeout := 15 * time.Second

	class, driverName := createTestClass(tCtx, namespace)

	templateName := "template"
	podGroup := &schedulingapi.PodGroup{
		ObjectMeta: metav1.ObjectMeta{Name: "podgroup", Namespace: namespace},
		Spec: schedulingapi.PodGroupSpec{
			SchedulingPolicy: schedulingapi.PodGroupSchedulingPolicy{
				Basic: &schedulingapi.BasicSchedulingPolicy{},
			},
			ResourceClaims: []schedulingapi.PodGroupResourceClaim{
				{Name: "claim-a", ResourceClaimTemplateName: &templateName},
				{Name: "claim-b", ResourceClaimTemplateName: &templateName},
			},
		},
	}
	podGroup, err := tCtx.Client().SchedulingV1beta1().PodGroups(namespace).Create(tCtx, podGroup, metav1.CreateOptions{FieldValidation: "Strict"})
	tCtx.ExpectNoError(err, "create PodGroup")

	// The controller adopts these claims. It cannot create them itself because
	// the template does not exist yet. This matters because a claim created by
	// the controller may still be in its mutation cache when it gets deleted
	// and then would not be replaced until that cache entry expires.
	claimSpec := claim.Spec.DeepCopy()
	claimSpec.Devices.Requests[0].Exactly.DeviceClassName = class.Name
	oldNames := make(map[string]string)
	for _, podGroupClaim := range podGroup.Spec.ResourceClaims {
		oldNames[podGroupClaim.Name] = "old-" + podGroupClaim.Name
		_, err := tCtx.Client().ResourceV1().ResourceClaims(namespace).Create(tCtx, &resourceapi.ResourceClaim{
			ObjectMeta: metav1.ObjectMeta{
				Name:            oldNames[podGroupClaim.Name],
				Namespace:       namespace,
				Annotations:     map[string]string{resourceapi.PodResourceClaimAnnotation: podGroupClaim.Name},
				OwnerReferences: []metav1.OwnerReference{*metav1.NewControllerRef(podGroup, schedulingapi.SchemeGroupVersion.WithKind("PodGroup"))},
			},
			Spec: *claimSpec,
		}, metav1.CreateOptions{FieldValidation: "Strict"})
		tCtx.ExpectNoError(err, "create ResourceClaim")
	}

	pod := podWithClaimName.DeepCopy()
	pod.Name = "pod"
	pod.Namespace = namespace
	pod.Spec.SchedulingGroup = &v1.PodSchedulingGroup{PodGroupName: &podGroup.Name}
	pod.Spec.ResourceClaims = nil
	pod.Spec.Containers[0].Resources.Claims = nil
	for _, podGroupClaim := range podGroup.Spec.ResourceClaims {
		pod.Spec.ResourceClaims = append(pod.Spec.ResourceClaims, v1.PodResourceClaim{Name: podGroupClaim.Name, ResourceClaimTemplateName: &templateName})
		pod.Spec.Containers[0].Resources.Claims = append(pod.Spec.Containers[0].Resources.Claims, v1.ResourceClaim{Name: podGroupClaim.Name})
	}
	// There are no devices yet, so the Pod stays pending.
	_, err = tCtx.Client().CoreV1().Pods(namespace).Create(tCtx, pod, metav1.CreateOptions{FieldValidation: "Strict"})
	tCtx.ExpectNoError(err, "create Pod")

	podGroupClaimNames := func(tCtx ktesting.TContext) map[string]string {
		podGroup, err := tCtx.Client().SchedulingV1beta1().PodGroups(namespace).Get(tCtx, podGroup.Name, metav1.GetOptions{})
		tCtx.ExpectNoError(err, "get PodGroup")
		names := make(map[string]string)
		for _, status := range podGroup.Status.ResourceClaimStatuses {
			names[status.Name] = *status.ResourceClaimName
		}
		return names
	}
	podClaimNames := func(tCtx ktesting.TContext) map[string]string {
		pod, err := tCtx.Client().CoreV1().Pods(namespace).Get(tCtx, pod.Name, metav1.GetOptions{})
		tCtx.ExpectNoError(err, "get Pod")
		names := make(map[string]string)
		for _, status := range pod.Status.ResourceClaimStatuses {
			names[status.Name] = *status.ResourceClaimName
		}
		return names
	}
	tCtx.Eventually(podGroupClaimNames).WithTimeout(controllerTimeout).Should(gomega.Equal(oldNames), "PodGroup should have both claims.")
	tCtx.Eventually(podClaimNames).WithTimeout(controllerTimeout).Should(gomega.Equal(oldNames), "Pod should have both claims.")

	tCtx.Log("Deleting one claim")
	template := &resourceapi.ResourceClaimTemplate{
		ObjectMeta: metav1.ObjectMeta{Name: templateName, Namespace: namespace},
		Spec:       resourceapi.ResourceClaimTemplateSpec{Spec: *claimSpec},
	}
	_, err = tCtx.Client().ResourceV1().ResourceClaimTemplates(namespace).Create(tCtx, template, metav1.CreateOptions{FieldValidation: "Strict"})
	tCtx.ExpectNoError(err, "create ResourceClaimTemplate")
	err = tCtx.Client().ResourceV1().ResourceClaims(namespace).Delete(tCtx, oldNames["claim-a"], metav1.DeleteOptions{})
	tCtx.ExpectNoError(err, "delete ResourceClaim")

	haveReplacedClaim := gomega.And(
		gomega.HaveLen(2),
		gomega.HaveKeyWithValue("claim-a", gomega.Not(gomega.Equal(oldNames["claim-a"]))),
		gomega.HaveKeyWithValue("claim-b", oldNames["claim-b"]),
	)
	tCtx.Eventually(podGroupClaimNames).WithTimeout(controllerTimeout).Should(haveReplacedClaim, "PodGroup should have the new and the remaining claim.")
	newNames := podGroupClaimNames(tCtx)
	tCtx.Eventually(podClaimNames).WithTimeout(controllerTimeout).Should(gomega.Equal(newNames), "Pod should have the same claims as the PodGroup.")
	tCtx.Consistently(podGroupClaimNames).WithTimeout(2*time.Second).WithPolling(50*time.Millisecond).Should(gomega.Equal(newNames), "PodGroup status should be stable.")

	tCtx.Log("Adding devices")
	createSlice(tCtx, st.MakeResourceSlice("worker-0", driverName).Devices(device1, device2).Obj())
	waitForPodScheduled(tCtx, namespace, pod.Name)
}
