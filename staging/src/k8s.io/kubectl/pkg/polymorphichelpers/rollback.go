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

package polymorphichelpers

import (
	"bytes"
	"context"
	"fmt"
	"slices"
	"sort"

	appsv1 "k8s.io/api/apps/v1"
	appsv1beta1 "k8s.io/api/apps/v1beta1"
	appsv1beta2 "k8s.io/api/apps/v1beta2"
	corev1 "k8s.io/api/core/v1"
	extensionsv1beta1 "k8s.io/api/extensions/v1beta1"
	apiequality "k8s.io/apimachinery/pkg/api/equality"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/json"
	"k8s.io/client-go/discovery"
	"k8s.io/client-go/kubernetes"
	"k8s.io/kubectl/pkg/apps"
	cmdutil "k8s.io/kubectl/pkg/cmd/util"
	deploymentutil "k8s.io/kubectl/pkg/util/deployment"
)

const (
	rollbackSuccess = "rolled back"
	rollbackSkipped = "skipped rollback"
)

// Rollbacker provides an interface for resources that can be rolled back.
type Rollbacker interface {
	Rollback(obj runtime.Object, updatedAnnotations map[string]string, toRevision int64, dryRunStrategy cmdutil.DryRunStrategy) (string, error)
}

type RollbackVisitor struct {
	clientset kubernetes.Interface
	result    Rollbacker
}

func (v *RollbackVisitor) VisitDeployment(elem apps.GroupKindElement) {
	v.result = &DeploymentRollbacker{v.clientset}
}

func (v *RollbackVisitor) VisitStatefulSet(kind apps.GroupKindElement) {
	v.result = &StatefulSetRollbacker{v.clientset}
}

func (v *RollbackVisitor) VisitDaemonSet(kind apps.GroupKindElement) {
	v.result = &DaemonSetRollbacker{v.clientset}
}

func (v *RollbackVisitor) VisitJob(kind apps.GroupKindElement)                   {}
func (v *RollbackVisitor) VisitPod(kind apps.GroupKindElement)                   {}
func (v *RollbackVisitor) VisitReplicaSet(kind apps.GroupKindElement)            {}
func (v *RollbackVisitor) VisitReplicationController(kind apps.GroupKindElement) {}
func (v *RollbackVisitor) VisitCronJob(kind apps.GroupKindElement)               {}

// RollbackerFor returns an implementation of Rollbacker interface for the given schema kind
func RollbackerFor(kind schema.GroupKind, c kubernetes.Interface) (Rollbacker, error) {
	elem := apps.GroupKindElement(kind)
	visitor := &RollbackVisitor{
		clientset: c,
	}

	err := elem.Accept(visitor)

	if err != nil {
		return nil, fmt.Errorf("error retrieving rollbacker for %q, %v", kind.String(), err)
	}

	if visitor.result == nil {
		return nil, fmt.Errorf("no rollbacker has been implemented for %q", kind)
	}

	return visitor.result, nil
}

type DeploymentRollbacker struct {
	c kubernetes.Interface
}

func (r *DeploymentRollbacker) Rollback(obj runtime.Object, updatedAnnotations map[string]string, toRevision int64, dryRunStrategy cmdutil.DryRunStrategy) (string, error) {
	if toRevision < 0 {
		return "", revisionNotFoundErr(toRevision)
	}
	accessor, err := meta.Accessor(obj)
	if err != nil {
		return "", fmt.Errorf("failed to create accessor for kind %v: %w", obj.GetObjectKind(), err)
	}
	name := accessor.GetName()
	namespace := accessor.GetNamespace()

	// TODO: Fix this after kubectl has been removed from core. It is not possible to convert the runtime.Object
	// to the external appsv1 Deployment without round-tripping through an internal version of Deployment. We're
	// currently getting rid of all internal versions of resources. So we specifically request the appsv1 version
	// here. This follows the same pattern as for DaemonSet and StatefulSet.
	deployment, err := r.c.AppsV1().Deployments(namespace).Get(context.TODO(), name, metav1.GetOptions{})
	if err != nil {
		return "", fmt.Errorf("failed to retrieve Deployment %s: %v", name, err)
	}

	rsForRevision, err := deploymentRevision(deployment, r.c, toRevision)
	if err != nil {
		return "", err
	}
	if dryRunStrategy == cmdutil.DryRunClient {
		return printTemplate(&rsForRevision.Spec.Template)
	}
	if deployment.Spec.Paused {
		return "", fmt.Errorf("you cannot rollback a paused deployment; resume it first with 'kubectl rollout resume' and try again")
	}

	// Skip if the revision already matches current Deployment
	if equalIgnoreHash(&rsForRevision.Spec.Template, &deployment.Spec.Template) {
		return fmt.Sprintf("%s (current template already matches revision %d)", rollbackSkipped, toRevision), nil
	}

	// remove hash label before patching back into the deployment
	delete(rsForRevision.Spec.Template.Labels, appsv1.DefaultDeploymentUniqueLabelKey)

	// compute deployment annotations
	annotations := map[string]string{}
	for k := range annotationsToSkip {
		if v, ok := deployment.Annotations[k]; ok {
			annotations[k] = v
		}
	}
	for k, v := range rsForRevision.Annotations {
		if !annotationsToSkip[k] {
			annotations[k] = v
		}
	}

	// make patch to restore
	patchType, patch, err := getDeploymentPatch(&rsForRevision.Spec.Template, annotations)
	if err != nil {
		return "", fmt.Errorf("failed restoring revision %d: %v", toRevision, err)
	}

	patchOptions := metav1.PatchOptions{}
	if dryRunStrategy == cmdutil.DryRunServer {
		patchOptions.DryRun = []string{metav1.DryRunAll}
	}
	// Restore revision
	if _, err = r.c.AppsV1().Deployments(namespace).Patch(context.TODO(), name, patchType, patch, patchOptions); err != nil {
		return "", fmt.Errorf("failed restoring revision %d: %v", toRevision, err)
	}
	return rollbackSuccess, nil
}

// equalIgnoreHash returns true if two given podTemplateSpec are equal, ignoring the diff in value of Labels[pod-template-hash]
// We ignore pod-template-hash because:
//  1. The hash result would be different upon podTemplateSpec API changes
//     (e.g. the addition of a new field will cause the hash code to change)
//  2. The deployment template won't have hash labels
func equalIgnoreHash(template1, template2 *corev1.PodTemplateSpec) bool {
	t1Copy := template1.DeepCopy()
	t2Copy := template2.DeepCopy()
	// Remove hash labels from template.Labels before comparing
	delete(t1Copy.Labels, appsv1.DefaultDeploymentUniqueLabelKey)
	delete(t2Copy.Labels, appsv1.DefaultDeploymentUniqueLabelKey)
	return apiequality.Semantic.DeepEqual(t1Copy, t2Copy)
}

// Workload-aware scheduling delegation annotations.
const (
	workloadNameAnnotation            = "scheduling.k8s.io/workload-name"
	groupTemplateNameAnnotation       = "scheduling.k8s.io/group-template-name"
	parentCompositePodGroupAnnotation = "scheduling.k8s.io/parent-compositepodgroup"
)

// annotationsToSkip lists the annotations that should be preserved from the deployment and not
// copied from the replicaset when rolling a deployment back
var annotationsToSkip = map[string]bool{
	corev1.LastAppliedConfigAnnotation:       true,
	deploymentutil.RevisionAnnotation:        true,
	deploymentutil.RevisionHistoryAnnotation: true,
	deploymentutil.DesiredReplicasAnnotation: true,
	deploymentutil.MaxReplicasAnnotation:     true,
	appsv1.DeprecatedRollbackTo:              true,
	workloadNameAnnotation:                   true,
	groupTemplateNameAnnotation:              true,
	parentCompositePodGroupAnnotation:        true,
}

// getPatch returns a patch that can be applied to restore a Deployment to a
// previous version. If the returned error is nil the patch is valid.
func getDeploymentPatch(podTemplate *corev1.PodTemplateSpec, annotations map[string]string) (types.PatchType, []byte, error) {
	// Create a patch of the Deployment that replaces spec.template
	patch, err := json.Marshal([]interface{}{
		map[string]interface{}{
			"op":    "replace",
			"path":  "/spec/template",
			"value": podTemplate,
		},
		map[string]interface{}{
			"op":    "replace",
			"path":  "/metadata/annotations",
			"value": annotations,
		},
	})
	return types.JSONPatchType, patch, err
}

func deploymentRevision(deployment *appsv1.Deployment, c kubernetes.Interface, toRevision int64) (revision *appsv1.ReplicaSet, err error) {

	_, allOldRSs, newRS, err := deploymentutil.GetAllReplicaSets(deployment, c.AppsV1())
	if err != nil {
		return nil, fmt.Errorf("failed to retrieve replica sets from deployment %s: %v", deployment.Name, err)
	}
	allRSs := allOldRSs
	if newRS != nil {
		allRSs = append(allRSs, newRS)
	}

	var (
		latestReplicaSet   *appsv1.ReplicaSet
		latestRevision     = int64(-1)
		previousReplicaSet *appsv1.ReplicaSet
		previousRevision   = int64(-1)
	)
	for _, rs := range allRSs {
		if v, err := deploymentutil.Revision(rs); err == nil {
			if toRevision == 0 {
				if latestRevision < v {
					// newest one we've seen so far
					previousRevision = latestRevision
					previousReplicaSet = latestReplicaSet
					latestRevision = v
					latestReplicaSet = rs
				} else if previousRevision < v {
					// second newest one we've seen so far
					previousRevision = v
					previousReplicaSet = rs
				}
			} else if toRevision == v {
				return rs, nil
			}
		}
	}

	if toRevision > 0 {
		return nil, revisionNotFoundErr(toRevision)
	}

	if previousReplicaSet == nil {
		return nil, fmt.Errorf("no rollout history found for deployment %q", deployment.Name)
	}
	return previousReplicaSet, nil
}

type DaemonSetRollbacker struct {
	c kubernetes.Interface
}

func (r *DaemonSetRollbacker) Rollback(obj runtime.Object, updatedAnnotations map[string]string, toRevision int64, dryRunStrategy cmdutil.DryRunStrategy) (string, error) {
	if toRevision < 0 {
		return "", revisionNotFoundErr(toRevision)
	}
	accessor, err := meta.Accessor(obj)
	if err != nil {
		return "", fmt.Errorf("failed to create accessor for kind %v: %w", obj.GetObjectKind(), err)
	}
	ds, history, err := daemonSetHistory(r.c.AppsV1(), accessor.GetNamespace(), accessor.GetName())
	if err != nil {
		return "", err
	}
	if toRevision == 0 && len(history) <= 1 {
		return "", fmt.Errorf("no last revision to roll back to")
	}

	toHistory := findHistory(toRevision, history)
	if toHistory == nil {
		return "", revisionNotFoundErr(toRevision)
	}

	// The revision patch was written for the API version recorded in the
	// controller owner reference; restore it through that version.
	gvk, err := controllerRevisionGVK(toHistory, "DaemonSet")
	if err != nil {
		return "", err
	}

	patch, err := getTemplatePatch(toHistory)
	if err != nil {
		return "", err
	}

	if dryRunStrategy == cmdutil.DryRunClient {
		// The patch only replaces spec.template, so the result is the same
		// regardless of the API version that recorded the revision.
		appliedDS, err := applyDaemonSetHistory(ds, patch)
		if err != nil {
			return "", err
		}
		return printPodTemplate(&appliedDS.Spec.Template)
	}

	// Skip if the revision already matches current DaemonSet
	done, err := templateMatches(ds, patch)
	if err != nil {
		return "", err
	}
	if done {
		return fmt.Sprintf("%s (current template already matches revision %d)", rollbackSkipped, toRevision), nil
	}

	patchOptions := metav1.PatchOptions{}
	if dryRunStrategy == cmdutil.DryRunServer {
		patchOptions.DryRun = []string{metav1.DryRunAll}
	}
	ctx := context.TODO()
	stableClient := r.c.AppsV1().DaemonSets(ds.Namespace)
	switch gvk.GroupVersion() {
	case appsv1.SchemeGroupVersion:
		_, err = stableClient.Patch(ctx, ds.Name, types.StrategicMergePatchType, patch, patchOptions)
	case appsv1beta2.SchemeGroupVersion:
		err = patchRecordedVersion[*appsv1beta2.DaemonSet, *appsv1.DaemonSet](ctx, r.c.Discovery(), r.c.AppsV1beta2().DaemonSets(ds.Namespace), stableClient, ds, gvk, "daemonsets", patch, patchOptions)
	case extensionsv1beta1.SchemeGroupVersion:
		err = patchRecordedVersion[*extensionsv1beta1.DaemonSet, *appsv1.DaemonSet](ctx, r.c.Discovery(), r.c.ExtensionsV1beta1().DaemonSets(ds.Namespace), stableClient, ds, gvk, "daemonsets", patch, patchOptions)
	default:
		return "", unsupportedRollbackVersion(toHistory, gvk)
	}
	if err != nil {
		return "", fmt.Errorf("failed restoring revision %d: %w", toRevision, err)
	}

	return rollbackSuccess, nil
}

type StatefulSetRollbacker struct {
	c kubernetes.Interface
}

// toRevision is a non-negative integer, with 0 being reserved to indicate rolling back to previous configuration
func (r *StatefulSetRollbacker) Rollback(obj runtime.Object, updatedAnnotations map[string]string, toRevision int64, dryRunStrategy cmdutil.DryRunStrategy) (string, error) {
	if toRevision < 0 {
		return "", revisionNotFoundErr(toRevision)
	}
	accessor, err := meta.Accessor(obj)
	if err != nil {
		return "", fmt.Errorf("failed to create accessor for kind %v: %w", obj.GetObjectKind(), err)
	}
	sts, history, err := statefulSetHistory(r.c.AppsV1(), accessor.GetNamespace(), accessor.GetName())
	if err != nil {
		return "", err
	}
	if toRevision == 0 && len(history) <= 1 {
		return "", fmt.Errorf("no last revision to roll back to")
	}

	toHistory := findHistory(toRevision, history)
	if toHistory == nil {
		return "", revisionNotFoundErr(toRevision)
	}

	// The revision patch was written for the API version recorded in the
	// controller owner reference; restore it through that version.
	gvk, err := controllerRevisionGVK(toHistory, "StatefulSet")
	if err != nil {
		return "", err
	}

	patch, err := getTemplatePatch(toHistory)
	if err != nil {
		return "", err
	}

	if dryRunStrategy == cmdutil.DryRunClient {
		// The patch only replaces spec.template, so the result is the same
		// regardless of the API version that recorded the revision.
		appliedSS, err := applyStatefulSetHistory(sts, patch)
		if err != nil {
			return "", err
		}
		return printPodTemplate(&appliedSS.Spec.Template)
	}

	// Skip if the revision already matches current StatefulSet
	done, err := templateMatches(sts, patch)
	if err != nil {
		return "", err
	}
	if done {
		return fmt.Sprintf("%s (current template already matches revision %d)", rollbackSkipped, toRevision), nil
	}

	patchOptions := metav1.PatchOptions{}
	if dryRunStrategy == cmdutil.DryRunServer {
		patchOptions.DryRun = []string{metav1.DryRunAll}
	}
	ctx := context.TODO()
	stableClient := r.c.AppsV1().StatefulSets(sts.Namespace)
	switch gvk.GroupVersion() {
	case appsv1.SchemeGroupVersion:
		_, err = stableClient.Patch(ctx, sts.Name, types.StrategicMergePatchType, patch, patchOptions)
	case appsv1beta1.SchemeGroupVersion:
		err = patchRecordedVersion[*appsv1beta1.StatefulSet, *appsv1.StatefulSet](ctx, r.c.Discovery(), r.c.AppsV1beta1().StatefulSets(sts.Namespace), stableClient, sts, gvk, "statefulsets", patch, patchOptions)
	case appsv1beta2.SchemeGroupVersion:
		err = patchRecordedVersion[*appsv1beta2.StatefulSet, *appsv1.StatefulSet](ctx, r.c.Discovery(), r.c.AppsV1beta2().StatefulSets(sts.Namespace), stableClient, sts, gvk, "statefulsets", patch, patchOptions)
	default:
		return "", unsupportedRollbackVersion(toHistory, gvk)
	}
	if err != nil {
		return "", fmt.Errorf("failed restoring revision %d: %w", toRevision, err)
	}

	return rollbackSuccess, nil
}

// controllerRevisionGVK returns the GroupVersionKind recorded in the revision's
// controller owner reference. The API version in that reference is the only
// record of which API version the revision patch was written for.
func controllerRevisionGVK(revision *appsv1.ControllerRevision, kind string) (schema.GroupVersionKind, error) {
	owner := metav1.GetControllerOfNoCopy(revision)
	if owner == nil || owner.Kind != kind {
		return schema.GroupVersionKind{}, fmt.Errorf("controller revision %q does not reference a %s controller", revision.Name, kind)
	}
	gv, err := schema.ParseGroupVersion(owner.APIVersion)
	if err != nil {
		return schema.GroupVersionKind{}, fmt.Errorf("controller revision %q has invalid controller API version %q: %w", revision.Name, owner.APIVersion, err)
	}
	return gv.WithKind(owner.Kind), nil
}

func unsupportedRollbackVersion(revision *appsv1.ControllerRevision, gvk schema.GroupVersionKind) error {
	return fmt.Errorf("controller revision %q was recorded for %s API version %q, which kubectl cannot roll back to", revision.Name, gvk.Kind, gvk.GroupVersion())
}

// rollbackWorkload is a DaemonSet or StatefulSet in any API version.
type rollbackWorkload interface {
	runtime.Object
	metav1.Object
}

// rollbackClient is the subset of a typed workload client that rollback uses.
type rollbackClient[T rollbackWorkload] interface {
	Get(context.Context, string, metav1.GetOptions) (T, error)
	Patch(context.Context, string, types.PatchType, []byte, metav1.PatchOptions, ...string) (T, error)
}

// patchRecordedVersion restores a revision through the API version recorded in
// its controller owner reference. When that version is no longer served, the
// patch is sent through apps/v1 instead: rollback patches only replace
// spec.template, which is a core/v1 PodTemplateSpec in every API version of
// these workloads.
func patchRecordedVersion[T, S rollbackWorkload](
	ctx context.Context,
	discoveryClient discovery.DiscoveryInterface,
	recordedClient rollbackClient[T],
	stableClient rollbackClient[S],
	workload S,
	gvk schema.GroupVersionKind,
	resource string,
	patch []byte,
	patchOptions metav1.PatchOptions,
) error {
	version := gvk.GroupVersion().String()
	served, err := isServed(ctx, discoveryClient, version, resource)
	if err != nil {
		return fmt.Errorf("cannot check whether API version %q is still served: %w", version, err)
	}
	if !served {
		_, err := stableClient.Patch(ctx, workload.GetName(), types.StrategicMergePatchType, patch, patchOptions)
		return err
	}
	current, err := recordedClient.Get(ctx, workload.GetName(), metav1.GetOptions{})
	if err != nil {
		return fmt.Errorf("failed to retrieve %s %q using API version %q: %w", gvk.Kind, workload.GetName(), version, err)
	}
	if current.GetUID() != workload.GetUID() {
		return fmt.Errorf("%s %q has a different UID than the workload that owns the revision; refusing to roll back through API version %q", gvk.Kind, workload.GetName(), version)
	}
	_, err = recordedClient.Patch(ctx, workload.GetName(), types.StrategicMergePatchType, patch, patchOptions)
	return err
}

// isServed reports whether resource is served at the given group/version.
func isServed(ctx context.Context, discoveryClient discovery.DiscoveryInterface, version, resource string) (bool, error) {
	resources, err := discovery.ToServerResourcesInterfaceWithContext(discoveryClient).ServerResourcesForGroupVersionWithContext(ctx, version)
	if err != nil {
		if apierrors.IsNotFound(err) {
			return false, nil
		}
		return false, err
	}
	return slices.ContainsFunc(resources.APIResources, func(r metav1.APIResource) bool {
		return r.Name == resource
	}), nil
}

// templateMatches checks if the pod template of the given DaemonSet or
// StatefulSet matches the given revision patch.
func templateMatches(obj runtime.Object, revisionPatch []byte) (bool, error) {
	patch, err := getTemplatePatch(obj)
	if err != nil {
		return false, err
	}
	return bytes.Equal(patch, revisionPatch), nil
}

// getTemplatePatch returns a strategic merge patch that replaces spec.template.
// For a DaemonSet or StatefulSet the patch restores its current pod template.
// For a ControllerRevision it restores the pod template recorded in the
// revision. The DaemonSet and StatefulSet controllers record nothing else in a
// revision, so any other field in its data was not written by them and must
// not be applied to the live object.
func getTemplatePatch(obj runtime.Object) ([]byte, error) {
	var data []byte
	var source string
	switch o := obj.(type) {
	case *appsv1.ControllerRevision:
		data = o.Data.Raw
		source = fmt.Sprintf("revision %d", o.Revision)
	case *appsv1.DaemonSet:
		var err error
		if data, err = json.Marshal(o); err != nil {
			return nil, err
		}
		source = "DaemonSet " + o.Name
	case *appsv1.StatefulSet:
		var err error
		if data, err = json.Marshal(o); err != nil {
			return nil, err
		}
		source = "StatefulSet " + o.Name
	default:
		return nil, fmt.Errorf("unsupported type %T", obj)
	}
	var raw map[string]interface{}
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, fmt.Errorf("failed to decode %s: %w", source, err)
	}
	spec, _ := raw["spec"].(map[string]interface{})
	template, ok := spec["template"].(map[string]interface{})
	if !ok {
		return nil, fmt.Errorf("%s has no pod template", source)
	}
	template["$patch"] = "replace"
	return json.Marshal(map[string]interface{}{"spec": map[string]interface{}{"template": template}})
}

// findHistory returns a controllerrevision of a specific revision from the given controllerrevisions.
// It returns nil if no such controllerrevision exists.
// If toRevision is 0, the last previously used history is returned.
func findHistory(toRevision int64, allHistory []*appsv1.ControllerRevision) *appsv1.ControllerRevision {
	if toRevision == 0 && len(allHistory) <= 1 {
		return nil
	}

	// Find the history to rollback to
	var toHistory *appsv1.ControllerRevision
	if toRevision == 0 {
		// If toRevision == 0, find the latest revision (2nd max)
		sort.Sort(historiesByRevision(allHistory))
		toHistory = allHistory[len(allHistory)-2]
	} else {
		for _, h := range allHistory {
			if h.Revision == toRevision {
				// If toRevision != 0, find the history with matching revision
				return h
			}
		}
	}

	return toHistory
}

// printPodTemplate converts a given pod template into a human-readable string.
func printPodTemplate(specTemplate *corev1.PodTemplateSpec) (string, error) {
	podSpec, err := printTemplate(specTemplate)
	if err != nil {
		return "", err
	}
	return fmt.Sprintf("will roll back to %s", podSpec), nil
}

func revisionNotFoundErr(r int64) error {
	return fmt.Errorf("unable to find specified revision %v in history", r)
}

// TODO: copied from daemon controller, should extract to a library
type historiesByRevision []*appsv1.ControllerRevision

func (h historiesByRevision) Len() int      { return len(h) }
func (h historiesByRevision) Swap(i, j int) { h[i], h[j] = h[j], h[i] }
func (h historiesByRevision) Less(i, j int) bool {
	return h[i].Revision < h[j].Revision
}
