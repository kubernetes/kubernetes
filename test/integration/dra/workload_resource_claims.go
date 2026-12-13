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

// The two gangs have to pass Reserve before either can bind. With only one
// device, a second allocation or waiting for the first PreBind would deadlock.
func testCompositePodGroupResourceClaims(tCtx ktesting.TContext) {
	tCtx.Parallel()
	startScheduler(tCtx)
	startClaimController(tCtx)

	for _, source := range []string{"named", "template", "binding-failure"} {
		tCtx.Run(source, func(tCtx ktesting.TContext) {
			namespace := createTestNamespace(tCtx, nil)
			class, driver := createTestClass(tCtx, namespace)
			slice := st.MakeResourceSliceWithAllNodes("fabric", driver).Devices(device1).Obj()
			if source == "binding-failure" {
				slice.Spec.Devices[0].BindingConditions = []string{bindingCondition}
				slice.Spec.Devices[0].BindingFailureConditions = []string{failureCondition}
			}
			createSlice(tCtx, slice)
			scheduling := tCtx.Client().SchedulingV1beta1()
			resources := tCtx.Client().ResourceV1()
			ref := v1.PodResourceClaim{Name: "fabric"}
			if source != "template" {
				shared := createClaim(tCtx, namespace, "-shared", class, claim)
				ref.ResourceClaimName = &shared.Name
			} else {
				template, err := resources.ResourceClaimTemplates(namespace).Create(tCtx, &resourceapi.ResourceClaimTemplate{
					ObjectMeta: metav1.ObjectMeta{Name: "fabric"},
					Spec:       resourceapi.ResourceClaimTemplateSpec{Spec: st.MakeResourceClaim().Request(class.Name).Obj().Spec},
				}, metav1.CreateOptions{})
				tCtx.ExpectNoError(err, "create template")
				ref.ResourceClaimTemplateName = &template.Name
			}

			group, err := scheduling.CompositePodGroups(namespace).Create(tCtx, &schedulingapi.CompositePodGroup{
				ObjectMeta: metav1.ObjectMeta{Name: "inference"},
				Spec: schedulingapi.CompositePodGroupSpec{
					WorkloadRef: &schedulingapi.WorkloadReference{WorkloadName: "inference", TemplateName: "inference"},
					SchedulingPolicy: schedulingapi.CompositePodGroupSchedulingPolicy{
						Gang: &schedulingapi.CompositeGangSchedulingPolicy{MinGroupCount: 2},
					},
					ResourceClaims: []schedulingapi.PodGroupResourceClaim{{
						Name: ref.Name, ResourceClaimName: ref.ResourceClaimName, ResourceClaimTemplateName: ref.ResourceClaimTemplateName,
					}},
				},
			}, metav1.CreateOptions{FieldValidation: "Strict"})
			tCtx.ExpectNoError(err, "create CompositePodGroup")

			var pods []*v1.Pod
			for i, role := range []string{"prefill", "decode"} {
				leaf, err := scheduling.PodGroups(namespace).Create(tCtx, &schedulingapi.PodGroup{
					ObjectMeta: metav1.ObjectMeta{Name: role},
					Spec: schedulingapi.PodGroupSpec{
						ParentCompositePodGroupName: &group.Name,
						WorkloadRef:                 &schedulingapi.WorkloadReference{WorkloadName: "inference", TemplateName: role},
						SchedulingPolicy: schedulingapi.PodGroupSchedulingPolicy{
							Gang: &schedulingapi.GangSchedulingPolicy{MinCount: 1},
						},
					},
				}, metav1.CreateOptions{FieldValidation: "Strict"})
				tCtx.ExpectNoError(err, "create child PodGroup")
				pod := podWithClaimName.DeepCopy()
				pod.Spec.SchedulingGroup = &v1.PodSchedulingGroup{PodGroupName: &leaf.Name}
				pod.Spec.ResourceClaims = []v1.PodResourceClaim{ref}
				pod.Spec.NodeSelector = map[string]string{v1.LabelHostname: []string{"worker-0", "worker-1"}[i]}
				pods = append(pods, createPod(tCtx, namespace, "-"+role, pod))
			}
			if source == "binding-failure" {
				// Neither gang can bind until the scheduler has discarded the
				// failed allocation and the driver has prepared its replacement.
				name := *ref.ResourceClaimName
				setCondition := func(condition string) {
					current := waitForClaimAllocatedToDevice(tCtx, namespace, name, schedulingTimeout)
					device := current.Status.Allocation.Devices.Results[0]
					current.Status.Devices = []resourceapi.AllocatedDeviceStatus{{
						Driver: device.Driver, Pool: device.Pool, Device: device.Device,
						Conditions: []metav1.Condition{{
							Type: condition, Status: metav1.ConditionTrue, Reason: "Testing",
							ObservedGeneration: current.Generation, LastTransitionTime: metav1.Now(),
						}},
					}}
					_, err := resources.ResourceClaims(namespace).UpdateStatus(tCtx, current, metav1.UpdateOptions{})
					tCtx.ExpectNoError(err, "set device condition %s", condition)
				}
				setCondition(failureCondition)
				waitForClaim(tCtx, namespace, name, schedulingTimeout, gomega.HaveField("Status.Devices", gomega.BeEmpty()), "scheduler should release the failed allocation")
				setCondition(bindingCondition)
			}
			for i, pod := range pods {
				pods[i] = waitForPodScheduled(tCtx, namespace, pod.Name)
			}
			assert.NotEqual(tCtx, pods[0].Spec.NodeName, pods[1].Spec.NodeName)
			claims, err := resources.ResourceClaims(namespace).List(tCtx, metav1.ListOptions{})
			tCtx.ExpectNoError(err, "list shared claims")
			if !assert.Len(tCtx, claims.Items, 1) {
				return
			}
			shared := &claims.Items[0]
			assert.NotNil(tCtx, shared.Status.Allocation)
			assert.Equal(tCtx, []resourceapi.ResourceClaimConsumerReference{{
				APIGroup: schedulingapi.GroupName, Resource: "compositepodgroups", Name: group.Name, UID: group.UID,
			}}, shared.Status.ReservedFor)
			if source == "template" {
				assert.True(tCtx, metav1.IsControlledBy(shared, group))
			}
			for _, pod := range pods {
				assert.Equal(tCtx, []v1.PodResourceClaimStatus{{
					Name: ref.Name, ResourceClaimName: &shared.Name, CompositePodGroupUID: &group.UID,
				}}, pod.Status.ResourceClaimStatuses)
			}

			// This test starts the claim controller without the group protection
			// controller, so remove the protection finalizers after the Pods exit.
			patch := []byte(`{"metadata":{"finalizers":null}}`)
			for _, pod := range pods {
				client := tCtx.Client().CoreV1().Pods(namespace)
				deleteAndWait(tCtx, client.Delete, client.Get, pod.Name)
				leaf := *pod.Spec.SchedulingGroup.PodGroupName
				_, err := scheduling.PodGroups(namespace).Patch(tCtx, leaf, types.MergePatchType, patch, metav1.PatchOptions{})
				tCtx.ExpectNoError(err)
				deleteAndWait(tCtx, scheduling.PodGroups(namespace).Delete, scheduling.PodGroups(namespace).Get, leaf)
			}
			shared, err = resources.ResourceClaims(namespace).Get(tCtx, shared.Name, metav1.GetOptions{})
			tCtx.ExpectNoError(err)
			assert.Len(tCtx, shared.Status.ReservedFor, 1, "removing both leaves must not release the parent's reservation")
			_, err = scheduling.CompositePodGroups(namespace).Patch(tCtx, group.Name, types.MergePatchType, patch, metav1.PatchOptions{})
			tCtx.ExpectNoError(err)
			deleteAndWait(tCtx, scheduling.CompositePodGroups(namespace).Delete, scheduling.CompositePodGroups(namespace).Get, group.Name)
			waitForClaim(tCtx, namespace, shared.Name, 15*time.Second, gomega.HaveField("Status.ReservedFor", gomega.BeEmpty()), "deleting the owner releases the reservation")
		})
	}
}
