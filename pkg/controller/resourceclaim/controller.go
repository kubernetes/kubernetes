/*
Copyright 2020 The Kubernetes Authors.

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

package resourceclaim

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"sync"
	"time"

	v1 "k8s.io/api/core/v1"
	resourceapi "k8s.io/api/resource/v1"
	schedulingapi "k8s.io/api/scheduling/v1beta1"
	apiequality "k8s.io/apimachinery/pkg/api/equality"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/runtime"
	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/apimachinery/pkg/util/wait"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	corev1apply "k8s.io/client-go/applyconfigurations/core/v1"
	schedulingapply "k8s.io/client-go/applyconfigurations/scheduling/v1beta1"
	v1informers "k8s.io/client-go/informers/core/v1"
	resourceinformers "k8s.io/client-go/informers/resource/v1"
	schedulinginformers "k8s.io/client-go/informers/scheduling/v1beta1"
	clientset "k8s.io/client-go/kubernetes"
	"k8s.io/client-go/kubernetes/scheme"
	v1core "k8s.io/client-go/kubernetes/typed/core/v1"
	v1listers "k8s.io/client-go/listers/core/v1"
	resourcelisters "k8s.io/client-go/listers/resource/v1"
	schedulinglisters "k8s.io/client-go/listers/scheduling/v1beta1"
	"k8s.io/client-go/tools/cache"
	"k8s.io/client-go/tools/record"
	"k8s.io/client-go/util/workqueue"
	"k8s.io/component-base/metrics"
	"k8s.io/dynamic-resource-allocation/resourceclaim"
	resourceclaimmetrics "k8s.io/dynamic-resource-allocation/resourceclaim/metrics"
	"k8s.io/klog/v2"
	podutil "k8s.io/kubernetes/pkg/api/v1/pod"
	controllermetrics "k8s.io/kubernetes/pkg/controller/resourceclaim/metrics"
	"k8s.io/kubernetes/pkg/features"
	"k8s.io/utils/ptr"
)

const (
	// podResourceClaimIndex is the lookup name for the index function which indexes by pod ResourceClaim.
	podResourceClaimIndex = "podResourceClaim"

	// podResourceClaimTemplateIndex is the lookup name for the index function which indexes only by pod ResourceClaim templates.
	podResourceClaimTemplateIndex = "podResourceClaimTemplate"

	// podGroupResourceClaimIndex is the lookup name for the index function
	// which indexes by PodGroup ResourceClaim.
	podGroupResourceClaimIndex = "podGroupResourceClaim"

	// podGroupResourceClaimTemplateIndex is the lookup name for the index
	// function which indexes only by PodGroup ResourceClaim templates.
	podGroupResourceClaimTemplateIndex = "podGroupResourceClaimTemplate"

	// claimPodOwnerIndex is used to find ResourceClaims which have
	// a specific pod as owner. Values for this index are the pod "namespace/UID".
	claimPodOwnerIndex = "claimPodOwner"

	// claimPodGroupOwnerIndex is used to find ResourceClaims which have a
	// specific PodGroup as owner. Values for this index are the PodGroup
	// "namespace/UID".
	claimPodGroupOwnerIndex = "claimPodGroupOwner"

	// podGroupMembersIndex is used to find Pods in a given PodGroup.
	podGroupMembersIndex = "podGroupMembers"

	// claimMutationCacheSize is the size of the LRU in the claim mutation cache.
	claimMutationCacheSize = 1000

	// Field manager used to update the pod status.
	fieldManager = "ResourceClaimController"

	maxUIDCacheEntries = 500

	schedulingAPIGroupPrefix = schedulingapi.GroupName + "/"
)

// Controller creates ResourceClaims for ResourceClaimTemplates in a pod spec.
type Controller struct {
	// features defines the feature gates that are enabled.
	features controllerFeatures

	// kubeClient is the kube API client used to communicate with the API
	// server.
	kubeClient clientset.Interface

	// claimLister is the shared ResourceClaim lister used to fetch and store ResourceClaim
	// objects from the API server. It is shared with other controllers and
	// therefore the ResourceClaim objects in its store should be treated as immutable.
	claimLister  resourcelisters.ResourceClaimLister
	claimsSynced cache.InformerSynced
	claimCache   cache.MutationCache

	// podLister is the shared Pod lister used to fetch Pod
	// objects from the API server. It is shared with other controllers and
	// therefore the Pod objects in its store should be treated as immutable.
	podLister v1listers.PodLister
	podSynced cache.InformerSynced

	// podGroupLister is the shared PodGroup lister used to fetch PodGroup
	// objects from the API server. It is shared with other controllers and
	// therefore the PodGroup objects in its store should be treated as immutable.
	podGroupLister schedulinglisters.PodGroupLister
	podGroupSynced cache.InformerSynced

	compositeLister  schedulinglisters.CompositePodGroupLister
	compositeIndexer cache.Indexer
	compositeSynced  cache.InformerSynced

	// templateLister is the shared ResourceClaimTemplate lister used to
	// fetch template objects from the API server. It is shared with other
	// controllers and therefore the objects in its store should be treated
	// as immutable.
	templateLister  resourcelisters.ResourceClaimTemplateLister
	templatesSynced cache.InformerSynced

	// podIndexer has the common PodResourceClaim indexer installed To
	// limit iteration over pods to those of interest.
	podIndexer cache.Indexer

	// podGroupIndexer has the common PodGroupResourceClaim indexer installed To
	// limit iteration over PodGroups to those of interest.
	podGroupIndexer cache.Indexer

	// recorder is used to record events in the API server
	recorder record.EventRecorder

	// syncHandlerFunc runs for each item in the workqueue. It is replaced in
	// some tests that exercise the workqueue.
	syncHandlerFunc func(context.Context, string) error
	queue           workqueue.TypedRateLimitingInterface[string]

	// The deletedObjects cache keeps track of Pods for which we know that
	// they have existed and have been removed. For those we can be sure
	// that a ReservedFor entry needs to be removed.
	deletedObjects *uidCache
}

const (
	claimKeyPrefix     = "claim:"
	podKeyPrefix       = "pod:"
	podGroupKeyPrefix  = "podgroup:"
	compositeKeyPrefix = "compositepodgroup:"
)

// controllerFeatures defines which features should be enabled in the controller.
type controllerFeatures struct {
	AdminAccess            bool
	GenericWorkload        bool
	PrioritizedList        bool
	WorkloadResourceClaims bool
	CompositePodGroup      bool
}

// String describes the features suitably for unit test names.
func (f controllerFeatures) String() string {
	enabled := func(b bool) string {
		if b {
			return "enabled"
		}
		return "disabled"
	}
	return fmt.Sprintf(
		"adminaccess-%s-genericworkload-%s-prioritizedlist-%s-workloadresourceclaims-%s-compositepodgroup-%s",
		enabled(f.AdminAccess),
		enabled(f.GenericWorkload),
		enabled(f.PrioritizedList),
		enabled(f.WorkloadResourceClaims),
		enabled(f.CompositePodGroup),
	)
}

// nonRetryableError is an error for a key in the workqueue that will not be requeued.
type nonRetryableError struct {
	error
}

// NewController creates a ResourceClaim controller.
func NewController(
	logger klog.Logger,
	kubeClient clientset.Interface,
	podInformer v1informers.PodInformer,
	schedulingInformers schedulinginformers.Interface,
	claimInformer resourceinformers.ResourceClaimInformer,
	templateInformer resourceinformers.ResourceClaimTemplateInformer) (*Controller, error) {
	return newControllerWithFeatures(
		logger,
		kubeClient,
		podInformer,
		schedulingInformers,
		claimInformer,
		templateInformer,
		controllerFeatures{
			AdminAccess:            utilfeature.DefaultFeatureGate.Enabled(features.DRAAdminAccess),
			GenericWorkload:        utilfeature.DefaultFeatureGate.Enabled(features.GenericWorkload),
			PrioritizedList:        utilfeature.DefaultFeatureGate.Enabled(features.DRAPrioritizedList),
			WorkloadResourceClaims: utilfeature.DefaultFeatureGate.Enabled(features.DRAWorkloadResourceClaims),
			CompositePodGroup:      utilfeature.DefaultFeatureGate.Enabled(features.CompositePodGroup),
		},
	)
}

func newControllerWithFeatures(
	logger klog.Logger,
	kubeClient clientset.Interface,
	podInformer v1informers.PodInformer,
	schedulingInformers schedulinginformers.Interface,
	claimInformer resourceinformers.ResourceClaimInformer,
	templateInformer resourceinformers.ResourceClaimTemplateInformer,
	features controllerFeatures) (*Controller, error) {

	ec := &Controller{
		features:        features,
		kubeClient:      kubeClient,
		podLister:       podInformer.Lister(),
		podIndexer:      podInformer.Informer().GetIndexer(),
		podSynced:       podInformer.Informer().HasSynced,
		claimLister:     claimInformer.Lister(),
		claimsSynced:    claimInformer.Informer().HasSynced,
		templateLister:  templateInformer.Lister(),
		templatesSynced: templateInformer.Informer().HasSynced,
		queue: workqueue.NewTypedRateLimitingQueueWithConfig(
			workqueue.DefaultTypedControllerRateLimiter[string](),
			workqueue.TypedRateLimitingQueueConfig[string]{
				Logger: &logger,
				Name:   "resource_claim",
			},
		),
		deletedObjects: newUIDCache(maxUIDCacheEntries),
	}
	ec.syncHandlerFunc = ec.syncHandler

	resourceclaimmetrics.RegisterMetrics()
	controllermetrics.RegisterMetrics(newCustomCollector(ec.claimLister, getAdminAccessMetricLabel, logger))

	if _, err := podInformer.Informer().AddEventHandlerWithOptions(cache.ResourceEventHandlerFuncs{
		AddFunc: func(obj any) {
			ec.enqueuePod(logger, obj, false)
		},
		UpdateFunc: func(old, updated any) {
			ec.enqueuePod(logger, updated, false)
		},
		DeleteFunc: func(obj any) {
			ec.enqueuePod(logger, obj, true)
		},
	}, cache.HandlerOptions{Logger: &logger}); err != nil {
		return nil, err
	}
	if _, err := claimInformer.Informer().AddEventHandlerWithOptions(cache.ResourceEventHandlerFuncs{
		AddFunc: func(obj any) {
			logger.V(6).Info("New claim", "claimDump", obj)
			ec.enqueueResourceClaim(logger, nil, obj)
		},
		UpdateFunc: func(old, updated any) {
			logger.V(6).Info("Updated claim", "claimDump", updated)
			ec.enqueueResourceClaim(logger, old, updated)
		},
		DeleteFunc: func(obj any) {
			logger.V(6).Info("Deleted claim", "claimDump", obj)
			ec.enqueueResourceClaim(logger, obj, nil)
		},
	}, cache.HandlerOptions{Logger: &logger}); err != nil {
		return nil, err
	}
	if _, err := templateInformer.Informer().AddEventHandlerWithOptions(cache.ResourceEventHandlerFuncs{
		AddFunc: func(obj any) {
			logger.V(6).Info("New claim template", "claimTemplateDump", obj)
			ec.enqueueResourceClaimTemplate(logger, obj)
		},
		UpdateFunc: func(old, updated any) {
			logger.V(6).Info("Updated claim template", "claimTemplateDump", updated)
			ec.enqueueResourceClaimTemplate(logger, updated)
		},
		DeleteFunc: func(obj any) {
			logger.V(6).Info("Deleted claim template", "claimTemplateDump", obj)
		},
	}, cache.HandlerOptions{Logger: &logger}); err != nil {
		return nil, err
	}
	if err := ec.podIndexer.AddIndexers(cache.Indexers{podResourceClaimIndex: podResourceClaimIndexFunc}); err != nil {
		return nil, fmt.Errorf("could not initialize ResourceClaim controller: %w", err)
	}

	if err := ec.podIndexer.AddIndexers(cache.Indexers{podResourceClaimTemplateIndex: podResourceClaimTemplateIndexFunc}); err != nil {
		return nil, fmt.Errorf("could not initialize ResourceClaim controller: %w", err)
	}

	podGroupInformer := schedulingInformers.PodGroups()
	if features.GenericWorkload {
		ec.podGroupLister = podGroupInformer.Lister()
	}
	ec.podGroupSynced = func() bool { return true }
	if features.WorkloadResourceClaims || features.CompositePodGroup {
		ec.podGroupSynced = podGroupInformer.Informer().HasSynced
	}
	if features.WorkloadResourceClaims {
		ec.podGroupIndexer = podGroupInformer.Informer().GetIndexer()

		addPodGroup := func(group *schedulingapi.PodGroup) {
			// Pods may be waiting for a group with no local declarations.
			if len(group.Spec.ResourceClaims) == 0 {
				ec.enqueueGroupMembers(logger, group)
				return
			}
			ec.enqueuePodGroup(logger, group, false)
		}
		if _, err := podGroupInformer.TypedInformer().AddTypedEventHandler(schedulinginformers.PodGroupHandlerFuncs{
			AddFunc: addPodGroup,
			UpdateFunc: func(old, group *schedulingapi.PodGroup) {
				if old.UID != group.UID {
					ec.enqueuePodGroup(logger, old, true)
					addPodGroup(group)
					return
				}
				ec.enqueuePodGroup(logger, group, false)
			},
			DeleteFunc: func(deleted schedulinginformers.DeletedPodGroup) {
				if deleted.OptionalObj != nil {
					ec.enqueuePodGroup(logger, deleted.OptionalObj, true)
				}
			},
		}, cache.HandlerOptions{Logger: &logger}); err != nil {
			return nil, err
		}

		if err := ec.podGroupIndexer.AddIndexers(cache.Indexers{podGroupResourceClaimIndex: podGroupResourceClaimIndexFunc}); err != nil {
			return nil, fmt.Errorf("could not initialize ResourceClaim controller: %w", err)
		}
		if err := ec.podGroupIndexer.AddIndexers(cache.Indexers{podGroupResourceClaimTemplateIndex: podGroupResourceClaimTemplateIndexFunc}); err != nil {
			return nil, fmt.Errorf("could not initialize ResourceClaim controller: %w", err)
		}

		if err := ec.podIndexer.AddIndexers(cache.Indexers{podGroupMembersIndex: podGroupMemberIndexFunc}); err != nil {
			return nil, fmt.Errorf("could not initialize ResourceClaim controller: %w", err)
		}

		if err := claimInformer.Informer().GetIndexer().AddIndexers(cache.Indexers{claimPodGroupOwnerIndex: claimPodGroupOwnerIndexFunc}); err != nil {
			return nil, fmt.Errorf("could not initialize ResourceClaim controller: %w", err)
		}
	}

	ec.compositeSynced = func() bool { return true }
	// After a downgrade, a parent can still declare claims. Keep reading
	// the hierarchy to distinguish inherited claims from private templates.
	composites := schedulingInformers.CompositePodGroups()
	if features.CompositePodGroup {
		ec.compositeLister = composites.Lister()
		ec.compositeSynced = composites.Informer().HasSynced
	}
	if features.WorkloadResourceClaims && features.CompositePodGroup {
		ec.compositeIndexer = composites.Informer().GetIndexer()
		if err := ec.podGroupIndexer.AddIndexers(cache.Indexers{groupParentIndex: groupParentIndexFunc}); err != nil {
			return nil, err
		}
		if err := ec.compositeIndexer.AddIndexers(cache.Indexers{
			podGroupResourceClaimTemplateIndex: podGroupResourceClaimTemplateIndexFunc,
			groupParentIndex:                   groupParentIndexFunc,
		}); err != nil {
			return nil, err
		}
		if _, err := composites.TypedInformer().AddTypedEventHandler(schedulinginformers.CompositePodGroupHandlerFuncs{
			AddFunc: func(group *schedulingapi.CompositePodGroup) {
				ec.enqueueComposite(logger, group)
			},
			UpdateFunc: func(old, group *schedulingapi.CompositePodGroup) {
				// A relist can report a delete and recreate as a single update.
				if old.UID != group.UID {
					ec.deleteComposite(old)
				} else if apiequality.Semantic.DeepEqual(old.Status.ResourceClaimStatuses, group.Status.ResourceClaimStatuses) {
					return
				}
				ec.enqueueComposite(logger, group)
			},
			DeleteFunc: func(deleted schedulinginformers.DeletedCompositePodGroup) {
				if deleted.OptionalObj != nil {
					ec.deleteComposite(deleted.OptionalObj)
				}
			},
		}, cache.HandlerOptions{Logger: &logger}); err != nil {
			return nil, err
		}
	}

	// The mutation cache acts as an additional layer for the informer
	// cache and after a create made by the controller returns that
	// object until the informer catches up. That is necessary
	// when a ResourceClaim got created, updating the pod status fails,
	// and then a retry occurs before the informer cache is updated.
	// In that scenario, the controller would create another claim
	// instead of continuing with the existing one.
	claimInformerCache := claimInformer.Informer().GetIndexer()
	if err := claimInformerCache.AddIndexers(cache.Indexers{claimPodOwnerIndex: claimPodOwnerIndexFunc}); err != nil {
		return nil, fmt.Errorf("could not initialize ResourceClaim controller: %w", err)
	}
	ec.claimCache = cache.NewIntegerResourceVersionMutationCacheWithOptions(logger, claimInformerCache, cache.MutationCacheOptions{
		Indexer: claimInformerCache,
		// Very long time to live, unlikely to be needed because
		// the informer cache should get updated soon.
		TTL: time.Hour,
		// Allow storing objects not in the underlying cache - that's the point...
		// It's safe because in case of a race (claim is in mutation cache, claim
		// gets deleted, controller updates status based on mutation cache) the
		// "bad" pod status will get detected and fixed when the informer catches up.
		IncludeAdds: true,
		// Tracks more recently mutated objects than the default (100)
		// so that lookups still succeed locally while the informer cache lags
		// behind etcd, avoiding the fallback GET against the apiserver.
		MaxCacheSize: claimMutationCacheSize,
	},
	)

	return ec, nil
}

func (ec *Controller) enqueueResourceClaimTemplate(logger klog.Logger, obj any) {
	if d, ok := obj.(cache.DeletedFinalStateUnknown); ok {
		obj = d.Obj
	}
	template, ok := obj.(*resourceapi.ResourceClaimTemplate)
	if !ok {
		// Not a template,return
		runtime.HandleErrorWithLogger(logger, nil, "EnqueueResourceClaimTemplate called for unexpected object", "type", fmt.Sprintf("%T", obj))
		return
	}

	logger.V(6).Info("ResourceClaimTemplate added or updated", "resourceClaimTemplate", klog.KObj(template))

	// Enqueue all pods with this template name
	objects, err := ec.podIndexer.ByIndex(podResourceClaimTemplateIndex, fmt.Sprintf("%s/%s", template.Namespace, template.Name))
	if err != nil {
		runtime.HandleErrorWithLogger(logger, err, "Unable to list pods for claim template", "resourceClaimTemplate", klog.KObj(template))
		return
	}
	if len(objects) == 0 {
		logger.V(6).Info("ResourceClaimTemplate change unrelated to any known pod", "resourceClaimTemplate", klog.KObj(template))
	}

	for _, object := range objects {
		pod, ok1 := object.(*v1.Pod)
		if !ok1 {
			// Not a pod?!
			runtime.HandleErrorWithLogger(logger, nil, "unexpected type in Pod cache", "type", fmt.Sprintf("%T", object))
			return
		}
		logger.V(4).Info(
			"Enqueuing pod due to ResourceClaimTemplate change",
			"resourceClaimTemplate", klog.KObj(template),
			"pod", klog.KObj(pod),
		)
		ec.enqueuePod(logger, object, false)
	}

	if ec.compositeIndexer != nil {
		groups, err := ec.compositeIndexer.ByIndex(podGroupResourceClaimTemplateIndex, template.Namespace+"/"+template.Name)
		if err != nil {
			runtime.HandleErrorWithLogger(logger, err, "Unable to list CompositePodGroups for claim template", "resourceClaimTemplate", klog.KObj(template))
			return
		}
		for _, obj := range groups {
			group := obj.(*schedulingapi.CompositePodGroup)
			ec.queue.Add(compositeKeyPrefix + group.Namespace + "/" + group.Name)
		}
	}

	if ec.features.WorkloadResourceClaims {
		// Enqueue all PodGroups with this template name
		objects, err := ec.podGroupIndexer.ByIndex(podGroupResourceClaimTemplateIndex, fmt.Sprintf("%s/%s", template.Namespace, template.Name))
		if err != nil {
			runtime.HandleErrorWithLogger(logger, err, "Unable to list PodGroups for claim template", "resourceClaimTemplate", klog.KObj(template))
			return
		}
		if len(objects) == 0 {
			logger.V(6).Info("ResourceClaimTemplate change unrelated to any known PodGroup", "resourceClaimTemplate", klog.KObj(template))
		}
		for _, object := range objects {
			podGroup, ok := object.(*schedulingapi.PodGroup)
			if !ok {
				// Not a PodGroup?!
				runtime.HandleErrorWithLogger(logger, nil, "unexpected type in PodGroup cache", "type", fmt.Sprintf("%T", object))
				return
			}
			logger.V(4).Info(
				"Enqueuing PodGroup due to ResourceClaimTemplate change",
				"resourceClaimTemplate", klog.KObj(template),
				"podgroup", klog.KObj(podGroup),
			)
			ec.enqueuePodGroup(logger, podGroup, false)
		}
	}
}

func (ec *Controller) enqueuePod(logger klog.Logger, obj any, deleted bool) {
	if d, ok := obj.(cache.DeletedFinalStateUnknown); ok {
		obj = d.Obj
	}
	pod, ok := obj.(*v1.Pod)
	if !ok {
		// Not a pod?!
		logger.Error(nil, "EnqueuePod called for unexpected object", "type", fmt.Sprintf("%T", obj))
		return
	}

	// Check if pod has any resource claims to process.
	// Extended resource claims are stored in pod.Status.ExtendedResourceClaimStatus,
	// not in pod.Spec.ResourceClaims, so we need to check both locations.
	hasResourceClaims := len(pod.Spec.ResourceClaims) > 0
	// For cleanup of extended resource claims, we must consider claims present
	// in pod status regardless of the current feature gate state. The claim may
	// have been created when the feature was enabled and still needs cleanup.
	hasExtendedResourceClaims := pod.Status.ExtendedResourceClaimStatus != nil
	if !hasResourceClaims && !hasExtendedResourceClaims {
		// Nothing to do for it at all.
		return
	}

	if deleted {
		logger.V(6).Info("Pod got deleted", "pod", klog.KObj(pod))
		ec.deletedObjects.Add(pod.UID)
	}

	logger.V(6).Info("Pod with resource claims changed", "pod", klog.KObj(pod), "deleted", deleted)

	// Release reservations of a deleted or completed pod?
	needsClaims, reason := podNeedsClaims(pod, deleted)
	if needsClaims {
		logger.V(6).Info("Not touching claims", "pod", klog.KObj(pod), "reason", reason)
	} else {
		for claimName := range resourceclaim.PodClaims(pod) {
			key := claimKeyPrefix + pod.Namespace + "/" + claimName
			logger.V(6).Info("Process claim", "pod", klog.KObj(pod), "claim", klog.KRef(pod.Namespace, claimName), "key", key, "reason", reason)
			ec.queue.Add(key)
		}
	}

	needsWork, reason := ec.podNeedsWork(pod)
	if needsWork {
		logger.V(6).Info("Enqueueing pod", "pod", klog.KObj(pod), "reason", reason)
		ec.queue.Add(podKeyPrefix + pod.Namespace + "/" + pod.Name)
		return
	}
	logger.V(6).Info("Not enqueueing pod", "pod", klog.KObj(pod), "reason", reason)
}

func podNeedsClaims(pod *v1.Pod, deleted bool) (bool, string) {
	if deleted {
		return false, "pod got removed"
	}
	if podutil.IsPodTerminal(pod) {
		return false, "pod has terminated"
	}
	if pod.DeletionTimestamp != nil && pod.Spec.NodeName == "" {
		return false, "pod got deleted before scheduling"
	}
	// Still needs claims.
	return true, "pod might run"
}

// podNeedsWork checks whether a new or modified pod needs to be processed
// further by a worker. It returns a boolean with the result and an explanation
// for it.
func (ec *Controller) podNeedsWork(pod *v1.Pod) (bool, string) {
	if pod.DeletionTimestamp != nil {
		// Nothing else to do for the pod.
		return false, "pod is deleted"
	}
	if podutil.IsPodTerminal(pod) {
		return false, "pod has terminated"
	}

	var pg *schedulingapi.PodGroup
	if (ec.features.WorkloadResourceClaims || ec.features.CompositePodGroup) && pod.Spec.SchedulingGroup != nil && len(pod.Spec.ResourceClaims) > 0 {
		var err error
		pg, err = ec.getPodGroup(pod)
		if apierrors.IsNotFound(err) && ec.features.WorkloadResourceClaims {
			return false, "waiting for PodGroup"
		}
		if err != nil {
			return true, err.Error()
		}
	}

	var doNothingReasons []string
	for _, podClaim := range pod.Spec.ResourceClaims {
		binding, update, err := ec.resolveBinding(pod, pg, &podClaim)
		if _, disabled := errors.AsType[nonRetryableError](err); disabled {
			return false, err.Error()
		}
		if apierrors.IsNotFound(err) && ec.features.WorkloadResourceClaims {
			return false, "waiting for CompositePodGroup"
		}
		if errors.Is(err, resourceclaim.ErrClaimNotFound) {
			// The group's status update will enqueue Pods waiting on this template.
			continue
		}
		if err != nil {
			return true, err.Error()
		}
		if update != nil {
			return true, "resolve CompositePodGroup claim " + podClaim.Name
		}
		claimName, checkOwner, err := resourceclaim.Name(pod, &podClaim)
		if err != nil {
			return true, err.Error()
		}
		// If the claimName is nil, then it has been determined before
		// that the claim is not needed.
		if claimName == nil {
			doNothingReasons = append(doNothingReasons, fmt.Sprintf("claim %s is not needed", podClaim.Name))
			continue
		}
		claim, err := ec.claimLister.ResourceClaims(pod.Namespace).Get(*claimName)
		if apierrors.IsNotFound(err) {
			if podClaim.ResourceClaimTemplateName != nil {
				if binding.APIGroup == schedulingapi.GroupName {
					doNothingReasons = append(doNothingReasons, fmt.Sprintf("waiting for group claim %s", podClaim.Name))
					continue
				}
				return true, "must create ResourceClaim from template"
			}
			// User needs to create claim.
			doNothingReasons = append(doNothingReasons, "ResourceClaim for claim %s is missing and must be created by user", podClaim.Name)
			continue
		}
		if err != nil {
			// Shouldn't happen.
			return true, fmt.Sprintf("internal error while checking for claim: %v", err)
		}

		if checkOwner {
			if err := resourceclaim.IsForPod(pod, claim, ec.features.WorkloadResourceClaims); err != nil {
				// Cannot proceed with the pod unless that other claim gets deleted.
				doNothingReasons = append(doNothingReasons, fmt.Sprintf("claim %s: %v", podClaim.Name, err))
				continue
			}
		}

		// This check skips over the reasons below that only apply
		// when a pod has been scheduled already. We need to keep checking
		// for more claims that might need to be created.
		if pod.Spec.NodeName == "" {
			continue
		}

		if claim.Status.Allocation != nil &&
			!resourceclaim.IsReservedForPod(pod, claim, ec.features.WorkloadResourceClaims) &&
			resourceclaim.CanBeReserved(claim) {
			// Need to reserve it.
			return true, fmt.Sprintf("need to reserve claim %s for pod", klog.KObj(claim))
		}
	}

	return false, "nothing to do for any claim: " + strings.Join(doNothingReasons, ", ")
}

func (ec *Controller) enqueuePodGroup(logger klog.Logger, podGroup *schedulingapi.PodGroup, deleted bool) {
	if len(podGroup.Spec.ResourceClaims) == 0 {
		return
	}

	if deleted {
		logger.V(6).Info("PodGroup got deleted", "podgroup", klog.KObj(podGroup))
		ec.deletedObjects.Add(podGroup.UID)
	}

	logger.V(6).Info("PodGroup with resource claims changed", "podgroup", klog.KObj(podGroup), "deleted", deleted)

	// Release reservations of a deleted PodGroup?
	needsClaims, reason := podGroupNeedsClaims(podGroup, deleted)
	if needsClaims {
		logger.V(6).Info("Not touching claims", "podgroup", klog.KObj(podGroup), "reason", reason)
	} else {
		for _, podGroupClaim := range podGroup.Spec.ResourceClaims {
			claimName, _, err := resourceclaim.NameFromPodGroup(podGroup, &podGroupClaim)
			switch {
			case err != nil:
				// Either the claim was not created (nothing to do here) or
				// the API changed. The later will also get reported elsewhere,
				// so here it's just a debug message.
				logger.V(6).Info("Nothing to do for claim during PodGroup change", "podgroup", klog.KObj(podGroup), "podGroupClaim", podGroupClaim.Name, "err", err, "reason", reason)
			case claimName != nil:
				key := claimKeyPrefix + podGroup.Namespace + "/" + *claimName
				logger.V(6).Info("Process claim", "podgroup", klog.KObj(podGroup), "claim", klog.KRef(podGroup.Namespace, *claimName), "key", key, "reason", reason)
				ec.queue.Add(key)
			default:
				// Nothing to do, claim wasn't generated.
				logger.V(6).Info("Nothing to do for skipped claim during PodGroup change", "podgroup", klog.KObj(podGroup), "podGroupClaim", podGroupClaim.Name, "reason", reason)
			}
		}
	}

	needsWork, reason := ec.podGroupNeedsWork(podGroup)
	if needsWork {
		logger.V(6).Info("Enqueueing PodGroup", "podgroup", klog.KObj(podGroup), "reason", reason)
		ec.queue.Add(podGroupKeyPrefix + podGroup.Namespace + "/" + podGroup.Name)
	} else {
		logger.V(6).Info("Not enqueueing PodGroup", "podgroup", klog.KObj(podGroup), "reason", reason)
	}

	// A PodGroup status update may make ResourceClaims allocated for the
	// PodGroup available to the group's Pods. Pods enqueued here will have
	// their status updated to reflect the status of their claims which match
	// the PodGroup's to bootstrap the ResourceClaim->Pod index.
	ec.enqueueGroupMembers(logger, podGroup)
}

func (ec *Controller) enqueueGroupMembers(logger klog.Logger, podGroup *schedulingapi.PodGroup) {
	objects, err := ec.podIndexer.ByIndex(podGroupMembersIndex, podGroup.Namespace+"/"+podGroup.Name)
	if err != nil {
		runtime.HandleErrorWithLogger(logger, err, "Unable to list Pods for PodGroup", "podgroup", klog.KObj(podGroup))
		return
	}
	if len(objects) == 0 {
		logger.V(6).Info("PodGroup change unrelated to any known Pod", "podgroup", klog.KObj(podGroup))
	}
	for _, object := range objects {
		pod, ok := object.(*v1.Pod)
		if !ok {
			// Not a pod?!
			runtime.HandleErrorWithLogger(logger, nil, "unexpected object in Pod indexer", "type", fmt.Sprintf("%T", object))
			return
		}
		logger.V(6).Info(
			"Enqueuing Pod due to PodGroup change",
			"podgroup", klog.KObj(podGroup),
			"pod", klog.KObj(pod),
		)
		ec.enqueuePod(logger, object, false)
	}
}

func podGroupNeedsClaims(_ *schedulingapi.PodGroup, deleted bool) (bool, string) {
	if deleted {
		return false, "PodGroup got removed"
	}
	// Still needs claims.
	return true, "Pods in the PodGroup might run"
}

// podGroupNeedsWork checks whether a new or modified PodGroup needs to be processed
// further by a worker. It returns a boolean with the result and an explanation
// for it.
func (ec *Controller) podGroupNeedsWork(podGroup *schedulingapi.PodGroup) (bool, string) {
	if podGroup.DeletionTimestamp != nil {
		// Nothing else to do for the PodGroup.
		return false, "PodGroup is deleted"
	}

	var doNothingReasons []string

	for _, podGroupClaim := range podGroup.Spec.ResourceClaims {
		claimName, checkOwner, err := resourceclaim.NameFromPodGroup(podGroup, &podGroupClaim)
		if err != nil {
			return true, err.Error()
		}
		// If the claimName is nil, then it has been determined before
		// that the claim is not needed.
		if claimName == nil {
			doNothingReasons = append(doNothingReasons, fmt.Sprintf("claim %s is not needed", podGroupClaim.Name))
			continue
		}
		claim, err := ec.claimLister.ResourceClaims(podGroup.Namespace).Get(*claimName)
		if apierrors.IsNotFound(err) {
			if podGroupClaim.ResourceClaimTemplateName != nil {
				return true, "must create ResourceClaim from template"
			}
			// User needs to create claim.
			doNothingReasons = append(doNothingReasons, "ResourceClaim claim %s is missing and must be created by user", *claimName, podGroupClaim.Name)
			continue
		}
		if err != nil {
			// Shouldn't happen.
			return true, fmt.Sprintf("internal error while checking for claim: %v", err)
		}

		if checkOwner {
			if err := resourceclaim.IsForPodGroup(podGroup, claim); err != nil {
				// Cannot proceed with the PodGroup unless that other claim gets deleted.
				doNothingReasons = append(doNothingReasons, fmt.Sprintf("claim %s: %v", podGroupClaim.Name, err))
				continue
			}
		}
	}

	return false, "nothing to do for any claim: " + strings.Join(doNothingReasons, ", ")
}

func (ec *Controller) enqueueResourceClaim(logger klog.Logger, oldObj, newObj any) {
	deleted := newObj == nil
	if d, ok := oldObj.(cache.DeletedFinalStateUnknown); ok {
		oldObj = d.Obj
	}
	oldClaim, ok := oldObj.(*resourceapi.ResourceClaim)
	if oldObj != nil && !ok {
		return
	}
	newClaim, ok := newObj.(*resourceapi.ResourceClaim)
	if newObj != nil && !ok {
		return
	}

	// Check if both the old and new claim are nil in case DeletedFinalStateUnknown.Obj can be nil.
	if oldClaim == nil && newClaim == nil {
		return
	}

	if ec.compositeIndexer != nil && oldClaim != nil && (deleted || oldClaim.UID != newClaim.UID) {
		if owner := metav1.GetControllerOfNoCopy(oldClaim); owner != nil && owner.Kind == "CompositePodGroup" && strings.HasPrefix(owner.APIVersion, schedulingAPIGroupPrefix) {
			// A late Create response must not hide the deletion from syncComposite.
			ec.claimCache.OnDelete(oldClaim)
			ec.queue.Add(compositeKeyPrefix + oldClaim.Namespace + "/" + owner.Name)
		}
	}

	claim := newClaim
	if claim == nil {
		claim = oldClaim
	}
	if !deleted {
		// When starting up, we have to check all claims to find those with
		// stale pods in ReservedFor. During an update, a pod might get added
		// that already no longer exists.
		key := claimKeyPrefix + claim.Namespace + "/" + claim.Name
		logger.V(6).Info("Enqueueing new or updated claim", "claim", klog.KObj(claim), "key", key)
		ec.queue.Add(key)
	} else {
		logger.V(6).Info("Not enqueueing deleted claim", "claim", klog.KObj(claim))
	}

	// Also check whether this causes work for any of the currently
	// known pods which use the ResourceClaim.
	objs, err := ec.podIndexer.ByIndex(podResourceClaimIndex, fmt.Sprintf("%s/%s", claim.Namespace, claim.Name))
	if err != nil {
		logger.Error(err, "Failed to list pods from cache")
		return
	}
	if len(objs) == 0 {
		logger.V(6).Info("ResourceClaim change unrelated to any known pod", "claim", klog.KObj(claim))
	}
	for _, obj := range objs {
		ec.enqueuePod(logger, obj, false)
	}

	if ec.features.WorkloadResourceClaims {
		// Also check whether this causes work for any of the currently
		// known PodGroups which use the ResourceClaim.
		podGroups, err := ec.podGroupIndexer.ByIndex(podGroupResourceClaimIndex, fmt.Sprintf("%s/%s", claim.Namespace, claim.Name))
		if err != nil {
			logger.Error(err, "Failed to list PodGroups from cache")
			return
		}
		if len(podGroups) == 0 {
			logger.V(6).Info("ResourceClaim change unrelated to any known PodGroup", "claim", klog.KObj(claim))
		}
		for _, obj := range podGroups {
			ec.enqueuePodGroup(logger, obj.(*schedulingapi.PodGroup), false)
		}
	}
}

func (ec *Controller) Run(ctx context.Context, workers int) {
	defer runtime.HandleCrashWithContext(ctx)

	eventBroadcaster := record.NewBroadcaster(record.WithContext(ctx))
	eventBroadcaster.StartLogging(klog.Infof)
	eventBroadcaster.StartRecordingToSink(&v1core.EventSinkImpl{Interface: ec.kubeClient.CoreV1().Events("")})
	ec.recorder = eventBroadcaster.NewRecorder(scheme.Scheme, v1.EventSource{Component: "resource_claim"})
	defer eventBroadcaster.Shutdown()

	logger := klog.FromContext(ctx)
	logger.Info("Starting resource claim controller")

	var wg sync.WaitGroup
	defer func() {
		logger.Info("Shutting down resource claim controller")
		ec.queue.ShutDown()
		wg.Wait()
	}()

	if !cache.WaitForNamedCacheSyncWithContext(ctx, ec.podSynced, ec.podGroupSynced, ec.compositeSynced, ec.claimsSynced, ec.templatesSynced) {
		return
	}

	for range workers {
		wg.Go(func() {
			wait.UntilWithContext(ctx, ec.runWorker, time.Second)
		})
	}
	<-ctx.Done()
}

func (ec *Controller) runWorker(ctx context.Context) {
	for ec.processNextWorkItem(ctx) {
	}
}

func (ec *Controller) processNextWorkItem(ctx context.Context) bool {
	key, shutdown := ec.queue.Get()
	if shutdown {
		return false
	}
	defer ec.queue.Done(key)

	err := ec.syncHandlerFunc(ctx, key)
	_, nonRetryable := errors.AsType[nonRetryableError](err)
	if nonRetryable {
		runtime.HandleErrorWithContext(ctx, err, "Work item failed, will not retry", "item", key)
	}
	if err == nil || nonRetryable {
		ec.queue.Forget(key)
		return true
	}

	runtime.HandleErrorWithContext(ctx, err, "Work item failed", "item", key)
	ec.queue.AddRateLimited(key)

	return true
}

// syncHandler is invoked for each work item which might need to be processed.
// If an error is returned from this function, the item will be requeued.
func (ec *Controller) syncHandler(ctx context.Context, key string) error {
	sep := strings.Index(key, ":")
	if sep < 0 {
		return fmt.Errorf("unexpected key: %s", key)
	}
	prefix, object := key[0:sep+1], key[sep+1:]
	namespace, name, err := cache.SplitMetaNamespaceKey(object)
	if err != nil {
		return err
	}

	switch prefix {
	case podKeyPrefix:
		return ec.syncPod(ctx, namespace, name)
	case compositeKeyPrefix:
		return ec.syncComposite(ctx, namespace, name)
	case podGroupKeyPrefix:
		return ec.syncPodGroup(ctx, namespace, name)
	case claimKeyPrefix:
		return ec.syncClaim(ctx, namespace, name)
	default:
		return fmt.Errorf("unexpected key prefix: %s", prefix)
	}

}

func (ec *Controller) syncPod(ctx context.Context, namespace, name string) error {
	logger := klog.LoggerWithValues(klog.FromContext(ctx), "pod", klog.KRef(namespace, name))
	ctx = klog.NewContext(ctx, logger)
	pod, err := ec.podLister.Pods(namespace).Get(name)
	if err != nil {
		if apierrors.IsNotFound(err) {
			logger.V(5).Info("Nothing to do for pod, it is gone")
			return nil
		}
		return err
	}

	// Ignore pods which are already getting deleted or have terminated. A
	// terminal Pod must not reserve an allocated claim again after syncClaim
	// removed its stale reservation.
	if pod.DeletionTimestamp != nil {
		logger.V(5).Info("Nothing to do for pod, it is marked for deletion")
		return nil
	}
	if podutil.IsPodTerminal(pod) {
		logger.V(5).Info("Nothing to do for pod, it has terminated")
		return nil
	}

	podGroup, err := ec.getPodGroup(pod)
	if err != nil {
		return fmt.Errorf("get PodGroup for Pod %s/%s: %w", pod.Namespace, pod.Name, err)
	}
	if podGroup != nil {
		logger = klog.LoggerWithValues(logger, "podgroup", klog.KObj(podGroup))
		ctx = klog.NewContext(ctx, logger)
	}

	// A nil value removes a stale group reference from the apply set.
	updates := make(map[string]*v1.PodResourceClaimStatus)
	for _, podClaim := range pod.Spec.ResourceClaims {
		if err := ec.handleClaim(ctx, pod, podGroup, podClaim, updates); err != nil {
			if ec.recorder != nil {
				ec.recorder.Event(pod, v1.EventTypeWarning, "FailedResourceClaimCreation", fmt.Sprintf("PodResourceClaim %s: %v", podClaim.Name, err))
			}
			return fmt.Errorf("pod %s/%s, PodResourceClaim %s: %w", namespace, name, podClaim.Name, err)
		}
	}

	if len(updates) > 0 {
		// Keep all entries owned by this field manager on a partial update.
		for i := range pod.Status.ResourceClaimStatuses {
			status := &pod.Status.ResourceClaimStatuses[i]
			if _, changed := updates[status.Name]; !changed {
				updates[status.Name] = status
			}
		}
		statuses := make([]*corev1apply.PodResourceClaimStatusApplyConfiguration, 0, len(updates))
		for _, key := range slices.Sorted(maps.Keys(updates)) {
			status := updates[key]
			if status == nil {
				continue
			}
			entry := corev1apply.PodResourceClaimStatus().WithName(key)
			// A name-only entry records that the template was intentionally skipped.
			if status.ResourceClaimName != nil {
				entry.WithResourceClaimName(*status.ResourceClaimName)
			}
			if status.CompositePodGroupUID != nil {
				entry.WithCompositePodGroupUID(*status.CompositePodGroupUID)
			}
			statuses = append(statuses, entry)
		}
		podApply := corev1apply.Pod(name, namespace).WithUID(pod.UID).WithStatus(corev1apply.PodStatus().WithResourceClaimStatuses(statuses...))
		pod, err = ec.kubeClient.CoreV1().Pods(namespace).ApplyStatus(ctx, podApply, metav1.ApplyOptions{FieldManager: fieldManager, Force: true})
		if err != nil {
			return fmt.Errorf("update pod %s/%s ResourceClaimStatuses: %w", namespace, name, err)
		}
	}

	if pod.Spec.NodeName == "" {
		// Scheduler will handle reservations.
		logger.V(5).Info("Nothing to do for pod, scheduler will deal with it")
		return nil
	}

	for _, podClaim := range pod.Spec.ResourceClaims {
		claimName, checkOwner, err := resourceclaim.Name(pod, &podClaim)
		if err != nil {
			return err
		}
		// If nil, then it has been determined that the claim is not needed
		// and can be skipped.
		if claimName == nil {
			continue
		}
		claim, err := ec.claimLister.ResourceClaims(pod.Namespace).Get(*claimName)
		if err != nil {
			if apierrors.IsNotFound(err) {
				return nil
			}
			return fmt.Errorf("retrieve claim: %v", err)
		}
		if checkOwner {
			if err := resourceclaim.IsForPod(pod, claim, ec.features.WorkloadResourceClaims); err != nil {
				return err
			}
		}
		if claim.Status.Allocation != nil &&
			!resourceclaim.IsReservedForPod(pod, claim, ec.features.WorkloadResourceClaims) &&
			resourceclaim.CanBeReserved(claim) {
			bindTo, update, err := ec.resolveBinding(pod, podGroup, &podClaim)
			if err != nil {
				return err
			}
			if update != nil {
				// A group changed since the status update. Resolve it on the next sync.
				continue
			}
			if isPodGroupClaim(bindTo) && !ec.features.WorkloadResourceClaims {
				// It's not expected for ResourceClaims to remain allocated but
				// unreserved for too long. This message is logged at a lower
				// verbosity threshold so cluster admins can more easily
				// identify when that happens because of this feature gate in
				// normal production clusters.
				logger.V(3).Info("Not reserving PodGroup ResourceClaim because feature is disabled", "feature", features.DRAWorkloadResourceClaims, "resourceClaim", klog.KObj(claim))
				continue
			}
			logger.V(5).Info("Reserve claim", "resourceClaim", klog.KObj(claim), "reservedForResource", bindTo.Resource)
			if err := ec.reserveFor(ctx, bindTo, claim); err != nil {
				return err
			}
		}
	}

	return nil
}

func (ec *Controller) resolveBinding(pod *v1.Pod, pg *schedulingapi.PodGroup, claim *v1.PodResourceClaim) (resourceapi.ResourceClaimConsumerReference, *v1.PodResourceClaimStatus, error) {
	binding, update, err := resourceclaim.ResolveBinding(pod, pg, claim, ec.getComposite)
	if !ec.features.WorkloadResourceClaims && (resourceclaim.IsCompositeConsumer(binding) || errors.Is(err, resourceclaim.ErrStaleCompositeClaim)) {
		return binding, nil, nonRetryableError{fmt.Errorf("claim %s is a CompositePodGroup claim but the %s feature is disabled", claim.Name, features.DRAWorkloadResourceClaims)}
	}
	return binding, update, err
}

// handleClaim is invoked for each resource claim of a pod.
func (ec *Controller) handleClaim(ctx context.Context, pod *v1.Pod, podGroup *schedulingapi.PodGroup, podClaim v1.PodResourceClaim, updates map[string]*v1.PodResourceClaimStatus) error {
	logger := klog.LoggerWithValues(klog.FromContext(ctx), "podClaim", podClaim.Name)
	ctx = klog.NewContext(ctx, logger)
	logger.V(5).Info("Checking", "podClaim", podClaim.Name)

	bindTo, update, err := ec.resolveBinding(pod, podGroup, &podClaim)
	if errors.Is(err, resourceclaim.ErrStaleCompositeClaim) {
		updates[podClaim.Name] = nil
		return nil
	}
	if errors.Is(err, resourceclaim.ErrClaimNotFound) {
		return nil // The group controller will publish the generated name.
	}
	if err != nil {
		return err
	}
	if resourceclaim.IsCompositeConsumer(bindTo) {
		if update != nil {
			updates[podClaim.Name] = update
		}
		return nil
	}

	// resourceclaim.Name checks for the situation that the client doesn't
	// know some future addition to the API. Therefore it gets called here
	// even if there is no template to work on, because if some new field
	// gets added, the expectation might be that the controller does
	// something for it.
	claimName, mustCheckOwner, err := resourceclaim.Name(pod, &podClaim)
	switch {
	case errors.Is(err, resourceclaim.ErrClaimNotFound):
		// Continue below.
	case err != nil:
		return fmt.Errorf("checking for claim before creating it: %v", err)
	case claimName == nil:
		// Nothing to do, no claim needed.
		return nil
	case *claimName != "":
		claimName := *claimName
		// The ResourceClaim should exist because it is recorded in the pod.status.resourceClaimStatuses,
		// but perhaps it was deleted accidentally. In that case we re-create it.
		checkClaimOwnedByPod := func(claim *resourceapi.ResourceClaim) bool {
			if mustCheckOwner {
				if err := resourceclaim.IsForPod(pod, claim, ec.features.WorkloadResourceClaims); err != nil {
					logger.Error(err, "Claim that was created for the pod is no longer owned by the pod, creating a new one",
						"podClaim", podClaim.Name, "resourceClaim", claimName)
					return false
				}
			}

			return true
		}

		exists, err := ec.claimExists(ctx, pod.Namespace, claimName, checkClaimOwnedByPod)
		if err != nil {
			return fmt.Errorf("checking claim existence: %w", err)
		}
		if exists {
			// Already created, nothing more to do.
			logger.V(5).Info("Claim already created", "podClaim", podClaim.Name, "resourceClaim", claimName)
			return nil
		}
	}

	templateName := podClaim.ResourceClaimTemplateName
	if templateName == nil {
		// Nothing to do.
		return nil
	}

	var claim *resourceapi.ResourceClaim
	if isPodGroupClaim(bindTo) {
		if !ec.features.WorkloadResourceClaims {
			return nonRetryableError{fmt.Errorf("claim %s is a PodGroup claim but the %s feature is disabled", podClaim.Name, features.DRAWorkloadResourceClaims)}
		}
		claim, err = ec.findGroupResourceClaim(podGroup, podClaim.Name)
		if err != nil {
			return fmt.Errorf("finding ResourceClaim for claim %s in PodGroup %s/%s failed: %w", podClaim.Name, podGroup.Namespace, podGroup.Name, err)
		}
	} else {
		// Before we create a new ResourceClaim, check if there is an orphaned one.
		// This covers the case that the controller has created it, but then fails
		// before it can update the pod status.
		claim, err = ec.findPodResourceClaim(pod, podClaim)
		if err != nil {
			return fmt.Errorf("finding ResourceClaim for claim %s in pod %s/%s failed: %w", podClaim.Name, pod.Namespace, pod.Name, err)
		}

		if claim == nil {
			template, err := ec.templateLister.ResourceClaimTemplates(pod.Namespace).Get(*templateName)
			if err != nil {
				return fmt.Errorf("resource claim template %q: %w", *templateName, err)
			}

			if !ec.features.AdminAccess && needsAdminAccess(template) {
				return errors.New("admin access is requested, but the feature is disabled")
			}

			if !ec.features.PrioritizedList && hasPrioritizedList(template) {
				return errors.New("template includes a prioritized list of subrequests, but the feature is disabled")
			}

			// Create the ResourceClaim with pod as owner, with a generated name that uses
			// <pod>-<claim name> as base.
			isTrue := true
			annotations := maps.Clone(template.Spec.ObjectMeta.Annotations)
			if annotations == nil {
				annotations = make(map[string]string)
			}
			annotations[resourceapi.PodResourceClaimAnnotation] = podClaim.Name
			generateName := pod.Name + "-" + podClaim.Name + "-"
			maxBaseLen := 57 // Leave space for hyphen and 5 random characters in a name with 63 characters.
			if len(generateName) > maxBaseLen {
				// We could leave truncation to the apiserver, but as
				// it removes at the end, we would loose everything
				// from the pod claim name when the pod name is long.
				// We can do better and truncate both strings,
				// proportional to their length.
				generateName = pod.Name[0:len(pod.Name)*maxBaseLen/len(generateName)] +
					"-" +
					podClaim.Name[0:len(podClaim.Name)*maxBaseLen/len(generateName)]
			}
			claim = &resourceapi.ResourceClaim{
				ObjectMeta: metav1.ObjectMeta{
					GenerateName: generateName,
					OwnerReferences: []metav1.OwnerReference{
						{
							APIVersion: "v1",
							Kind:       "Pod",
							Name:       pod.Name,
							UID:        pod.UID,
							Controller: &isTrue,
						},
					},
					Annotations: annotations,
					Labels:      template.Spec.ObjectMeta.Labels,
				},
				Spec: template.Spec.Spec,
			}
			getMetricLabels := getClaimCreateMetricLabels(claim)
			claimName := claim.Name
			claim, err = ec.kubeClient.ResourceV1().ResourceClaims(pod.Namespace).Create(ctx, claim, metav1.CreateOptions{})
			if err != nil {
				resourceclaimmetrics.ResourceClaimCreate.WithLabelValues(getMetricLabels("failure")...).Inc()
				return fmt.Errorf("create ResourceClaim %s: %w", claimName, err)
			}
			resourceclaimmetrics.ResourceClaimCreate.WithLabelValues(getMetricLabels("success")...).Inc()
			logger.V(4).Info("Created ResourceClaim", "claim", klog.KObj(claim), "pod", klog.KObj(pod))
			ec.claimCache.Mutation(claim)
		}
	}

	// Remember the new ResourceClaim for a batch PodStatus update in our caller.
	if claim != nil {
		updates[podClaim.Name] = &v1.PodResourceClaimStatus{Name: podClaim.Name, ResourceClaimName: &claim.Name}
	}

	return nil
}

func needsAdminAccess(claimTemplate *resourceapi.ResourceClaimTemplate) bool {
	for _, request := range claimTemplate.Spec.Spec.Devices.Requests {
		if request.Exactly != nil && ptr.Deref(request.Exactly.AdminAccess, false) {
			return true
		}
	}
	return false
}

func hasPrioritizedList(claimTemplate *resourceapi.ResourceClaimTemplate) bool {
	for _, request := range claimTemplate.Spec.Spec.Devices.Requests {
		if len(request.FirstAvailable) > 0 {
			return true
		}
	}
	return false
}

// findPodResourceClaim looks for an existing ResourceClaim with the right
// annotation (ties it to the pod claim) and the right ownership (ties it to
// the pod).
func (ec *Controller) findPodResourceClaim(pod *v1.Pod, podClaim v1.PodResourceClaim) (*resourceapi.ResourceClaim, error) {
	// Only claims owned by the pod will get returned here.
	claims, err := ec.claimCache.ByIndex(claimPodOwnerIndex, pod.Namespace+"/"+string(pod.UID))
	if err != nil {
		return nil, err
	}
	for _, claimObj := range claims {
		claim, ok := claimObj.(*resourceapi.ResourceClaim)
		if !ok {
			return nil, fmt.Errorf("unexpected object of type %T returned by claim cache", claimObj)
		}
		podClaimName, ok := claim.Annotations[resourceapi.PodResourceClaimAnnotation]
		// No annotation? Then it cannot be an automatically generated claim
		// and we need to ignore it.
		if !ok {
			continue
		}

		// Not the claim for this particular pod claim?
		if podClaimName != podClaim.Name {
			continue
		}

		// Pick the first one that matches. There shouldn't be more than one. If there is,
		// then all others will be ignored until the pod gets deleted. Then they also get
		// cleaned up.
		return claim, nil
	}

	return nil, nil
}

func (ec *Controller) reserveFor(ctx context.Context, consumer resourceapi.ResourceClaimConsumerReference, claim *resourceapi.ResourceClaim) error {
	claim = claim.DeepCopy()
	claim.Status.ReservedFor = append(claim.Status.ReservedFor, consumer)
	if _, err := ec.kubeClient.ResourceV1().ResourceClaims(claim.Namespace).UpdateStatus(ctx, claim, metav1.UpdateOptions{}); err != nil {
		return fmt.Errorf("reserve claim %s: %w", klog.KObj(claim), err)
	}
	return nil
}

func (ec *Controller) syncPodGroup(ctx context.Context, namespace, name string) error {
	logger := klog.LoggerWithValues(klog.FromContext(ctx), "podgroup", klog.KRef(namespace, name))
	ctx = klog.NewContext(ctx, logger)
	podGroup, err := ec.podGroupLister.PodGroups(namespace).Get(name)
	if err != nil {
		if apierrors.IsNotFound(err) {
			logger.V(5).Info("Nothing to do for PodGroup, it is gone")
			return nil
		}
		return err
	}

	// Ignore PodGroups which are already getting deleted.
	if podGroup.DeletionTimestamp != nil {
		logger.V(5).Info("Nothing to do for PodGroup, it is marked for deletion")
		return nil
	}

	var newPodGroupClaims map[string]string
	for _, podGroupClaim := range podGroup.Spec.ResourceClaims {
		if err := ec.handlePodGroupClaim(ctx, podGroup, podGroupClaim, &newPodGroupClaims); err != nil {
			if ec.recorder != nil {
				ec.recorder.Event(podGroup, v1.EventTypeWarning, "FailedResourceClaimCreation", fmt.Sprintf("PodGroupResourceClaim %s: %v", podGroupClaim.Name, err))
			}
			return fmt.Errorf("PodGroup %s/%s, PodGroupResourceClaim %s: %w", namespace, name, podGroupClaim.Name, err)
		}
	}

	if newPodGroupClaims != nil {
		// Patch the PodGroup status with the new information about
		// generated ResourceClaims.
		statuses := make([]*schedulingapply.PodGroupResourceClaimStatusApplyConfiguration, 0, len(newPodGroupClaims))
		for podGroupClaimName, resourceClaimName := range newPodGroupClaims {
			statuses = append(statuses, schedulingapply.PodGroupResourceClaimStatus().WithName(podGroupClaimName).WithResourceClaimName(resourceClaimName))
		}
		podGroupApply := schedulingapply.PodGroup(name, namespace).WithStatus(schedulingapply.PodGroupStatus().WithResourceClaimStatuses(statuses...))
		if _, err := ec.kubeClient.SchedulingV1beta1().PodGroups(namespace).ApplyStatus(ctx, podGroupApply, metav1.ApplyOptions{FieldManager: fieldManager, Force: true}); err != nil {
			return fmt.Errorf("update PodGroup %s/%s ResourceClaimStatuses: %w", namespace, name, err)
		}
	}

	return nil
}

// handlePodGroupClaim is invoked for each resource claim of a PodGroup.
func (ec *Controller) handlePodGroupClaim(ctx context.Context, podGroup *schedulingapi.PodGroup, podGroupClaim schedulingapi.PodGroupResourceClaim, newPodGroupClaims *map[string]string) error {
	logger := klog.LoggerWithValues(klog.FromContext(ctx), "podGroupClaim", podGroupClaim.Name)
	ctx = klog.NewContext(ctx, logger)
	logger.V(5).Info("Checking", "podGroupClaim", podGroupClaim.Name)

	// resourceclaim.Name checks for the situation that the client doesn't
	// know some future addition to the API. Therefore it gets called here
	// even if there is no template to work on, because if some new field
	// gets added, the expectation might be that the controller does
	// something for it.
	claimName, mustCheckOwner, err := resourceclaim.NameFromPodGroup(podGroup, &podGroupClaim)
	switch {
	case errors.Is(err, resourceclaim.ErrClaimNotFound):
		// Continue below.
	case err != nil:
		return fmt.Errorf("checking for claim before creating it: %w", err)
	case claimName == nil:
		// Nothing to do, no claim needed.
		return nil
	case *claimName != "":
		claimName := *claimName
		// The ResourceClaim should exist because it is recorded in the podgroup.status.resourceClaimStatuses,
		// but perhaps it was deleted accidentally. In that case we re-create it.
		checkClaimOwnedByPodGroup := func(claim *resourceapi.ResourceClaim) bool {
			if mustCheckOwner {
				if err := resourceclaim.IsForPodGroup(podGroup, claim); err != nil {
					logger.Error(err, "Claim that was created for the PodGroup is no longer owned by the PodGroup, creating a new one",
						"podGroupClaim", podGroupClaim.Name, "resourceClaim", claimName)
					return false
				}
			}

			return true
		}

		exists, err := ec.claimExists(ctx, podGroup.Namespace, claimName, checkClaimOwnedByPodGroup)
		if err != nil {
			return fmt.Errorf("checking claim existence: %w", err)
		}
		if exists {
			// Already created, nothing more to do.
			logger.V(5).Info("Claim already created", "podGroupClaim", podGroupClaim.Name, "resourceClaim", claimName)
			return nil
		}
	}

	templateName := podGroupClaim.ResourceClaimTemplateName
	if templateName == nil {
		// Nothing to do.
		return nil
	}

	claim, err := ec.ensureGroupClaim(ctx, podGroup, "PodGroup", podGroupClaim)
	if err != nil {
		return err
	}
	if *newPodGroupClaims == nil {
		*newPodGroupClaims = make(map[string]string)
	}
	(*newPodGroupClaims)[podGroupClaim.Name] = claim.Name
	return nil
}

func (ec *Controller) ensureGroupClaim(ctx context.Context, group metav1.Object, kind string, podGroupClaim schedulingapi.PodGroupResourceClaim) (*resourceapi.ResourceClaim, error) {
	logger := klog.FromContext(ctx)
	templateName := podGroupClaim.ResourceClaimTemplateName
	// Before we create a new ResourceClaim, check if there is an orphaned one.
	// A previous sync may have created it without publishing the group status.
	claim, err := ec.findGroupResourceClaim(group, podGroupClaim.Name)
	if err != nil {
		return nil, fmt.Errorf("finding ResourceClaim for claim %s in %s %s/%s failed: %w", podGroupClaim.Name, kind, group.GetNamespace(), group.GetName(), err)
	}

	if claim == nil {
		template, err := ec.templateLister.ResourceClaimTemplates(group.GetNamespace()).Get(*templateName)
		if err != nil {
			return nil, fmt.Errorf("resource claim template %q: %w", *templateName, err)
		}

		if !ec.features.AdminAccess && needsAdminAccess(template) {
			return nil, errors.New("admin access is requested, but the feature is disabled")
		}

		if !ec.features.PrioritizedList && hasPrioritizedList(template) {
			return nil, errors.New("template includes a prioritized list of subrequests, but the feature is disabled")
		}

		// Create the ResourceClaim with the group as owner, with a generated name that uses
		// <podgroup>-<claim name> as base.
		isTrue := true
		annotations := maps.Clone(template.Spec.ObjectMeta.Annotations)
		if annotations == nil {
			annotations = make(map[string]string)
		}
		annotations[resourceapi.PodResourceClaimAnnotation] = podGroupClaim.Name
		generateName := group.GetName() + "-" + podGroupClaim.Name + "-"
		maxBaseLen := 57 // Leave space for hyphen and 5 random characters in a name with 63 characters.
		if len(generateName) > maxBaseLen {
			// We could leave truncation to the apiserver, but as
			// it removes at the end, we would loose everything
			// from the pod group claim name when the pod group name is long.
			// We can do better and truncate both strings,
			// proportional to their length.
			generateName = group.GetName()[0:len(group.GetName())*maxBaseLen/len(generateName)] +
				"-" +
				podGroupClaim.Name[0:len(podGroupClaim.Name)*maxBaseLen/len(generateName)]
		}
		claim = &resourceapi.ResourceClaim{
			ObjectMeta: metav1.ObjectMeta{
				GenerateName: generateName,
				OwnerReferences: []metav1.OwnerReference{
					{
						APIVersion: schedulingapi.SchemeGroupVersion.String(),
						Kind:       kind,
						Name:       group.GetName(),
						UID:        group.GetUID(),
						Controller: &isTrue,
					},
				},
				Annotations: annotations,
				Labels:      template.Spec.ObjectMeta.Labels,
			},
			Spec: template.Spec.Spec,
		}
		getMetricLabels := getClaimCreateMetricLabels(claim)
		claimName := claim.Name
		claim, err = ec.kubeClient.ResourceV1().ResourceClaims(group.GetNamespace()).Create(ctx, claim, metav1.CreateOptions{})
		if err != nil {
			resourceclaimmetrics.ResourceClaimCreate.WithLabelValues(getMetricLabels("failure")...).Inc()
			return nil, fmt.Errorf("create ResourceClaim %s: %w", claimName, err)
		}
		resourceclaimmetrics.ResourceClaimCreate.WithLabelValues(getMetricLabels("success")...).Inc()
		logger.V(4).Info("Created ResourceClaim", "claim", klog.KObj(claim), "group", klog.KObj(group))
		ec.claimCache.Mutation(claim)
	}

	return claim, nil
}

type checkClaimOwnerFunc func(claim *resourceapi.ResourceClaim) bool

// claimExists reports whether the named ResourceClaim still exists and is owned by the expected object.
// It looks in the mutation cache first and falls back to the apiserver if the claim is not found there.
// A false result means the claim is gone (e.g. deleted by accident) and the caller should re-create it.
func (ec *Controller) claimExists(ctx context.Context, namespace, claimName string, checkClaimOwner checkClaimOwnerFunc) (bool, error) {
	key := cache.NewObjectName(namespace, claimName)

	// This may incorrectly return a claim from the mutation cache that
	// was already deleted again on the apiserver. The sync logic for the
	// mutation cache (checking after TTL for created
	// claims, reacting to informer events) will detect that eventually.
	claim, exists, err := ec.claimCache.GetByKey(key.String())
	if err != nil && !apierrors.IsNotFound(err) {
		return false, err
	}

	if !exists {
		// Missing from the mutation cache and informer (e.g. evicted): fall back to the apiserver.
		claim, err = ec.kubeClient.ResourceV1().ResourceClaims(namespace).Get(ctx, claimName, metav1.GetOptions{})
		if err != nil {
			if apierrors.IsNotFound(err) {
				return false, nil
			}

			return false, err
		}
	}

	if !checkClaimOwner(claim.(*resourceapi.ResourceClaim)) {
		return false, nil
	}

	return true, nil
}

// findGroupResourceClaim looks for an existing ResourceClaim with the right
// annotation (ties it to the pod group claim) and the right ownership (ties it to
// the pod group).
func (ec *Controller) findGroupResourceClaim(group metav1.Object, claimName string) (*resourceapi.ResourceClaim, error) {
	// Only claims owned by the group will get returned here.
	claims, err := ec.claimCache.ByIndex(claimPodGroupOwnerIndex, group.GetNamespace()+"/"+string(group.GetUID()))
	if err != nil {
		return nil, err
	}
	for _, claimObj := range claims {
		claim, ok := claimObj.(*resourceapi.ResourceClaim)
		if !ok {
			return nil, fmt.Errorf("unexpected object of type %T returned by claim cache", claimObj)
		}
		podGroupClaimName, ok := claim.Annotations[resourceapi.PodResourceClaimAnnotation]
		// No annotation? Then it cannot be an automatically generated claim
		// and we need to ignore it.
		if !ok {
			continue
		}

		// Not the claim for this particular group claim?
		if podGroupClaimName != claimName {
			continue
		}

		// Pick the first one that matches. There shouldn't be more than one. If there is,
		// then all others will be ignored until the group gets deleted. Then they also get
		// cleaned up.
		return claim, nil
	}
	return nil, nil
}

func (ec *Controller) syncClaim(ctx context.Context, namespace, name string) error {
	logger := klog.LoggerWithValues(klog.FromContext(ctx), "claim", klog.KRef(namespace, name))
	ctx = klog.NewContext(ctx, logger)
	claim, err := ec.claimLister.ResourceClaims(namespace).Get(name)
	if err != nil {
		if apierrors.IsNotFound(err) {
			logger.V(5).Info("Nothing to do for claim, it is gone")
			return nil
		}
		return err
	}

	// Check if the ReservedFor entries are all still valid. Essentially we are
	// validating and potentially removing pod references, but just leaving any
	// non-pod references in the list.
	remaining := make([]resourceapi.ResourceClaimConsumerReference, 0, len(claim.Status.ReservedFor))
	for _, reservedFor := range claim.Status.ReservedFor {
		if reservedFor.APIGroup == "" &&
			reservedFor.Resource == "pods" {
			// A pod falls into one of three categories:
			// - we have it in our cache -> don't remove it until we are told that it got removed
			// - we don't have it in our cache anymore, but we have seen it before -> it was deleted, remove it
			// - not in our cache, not seen -> double-check with API server before removal

			keepEntry := true

			// Tracking deleted pods in the LRU cache is an
			// optimization. Without this cache, the code would
			// have to do the API call below for every deleted pod
			// to ensure that the pod really doesn't exist. With
			// the cache, most of the time the pod will be recorded
			// as deleted and the API call can be avoided.
			if ec.deletedObjects.Has(reservedFor.UID) {
				// We know that the pod was deleted. This is
				// easy to check and thus is done first.
				keepEntry = false
			} else {
				pod, err := ec.podLister.Pods(claim.Namespace).Get(reservedFor.Name)
				switch {
				case err != nil && !apierrors.IsNotFound(err):
					return err
				case err != nil:
					// We might not have it in our informer cache
					// yet. Removing the pod while the scheduler is
					// scheduling it would be bad. We have to be
					// absolutely sure and thus have to check with
					// the API server.
					pod, err := ec.kubeClient.CoreV1().Pods(claim.Namespace).Get(ctx, reservedFor.Name, metav1.GetOptions{})
					if err != nil && !apierrors.IsNotFound(err) {
						return err
					}
					if pod == nil || pod.UID != reservedFor.UID {
						logger.V(6).Info("Remove reservation because pod is gone or got replaced", "pod", klog.KObj(pod), "claim", klog.KRef(namespace, name))
						keepEntry = false
					}
				case pod.UID != reservedFor.UID:
					logger.V(6).Info("Remove reservation because pod got replaced with new instance", "pod", klog.KObj(pod), "claim", klog.KRef(namespace, name))
					keepEntry = false
				case isPodDone(pod):
					logger.V(6).Info("Remove reservation because pod will not run anymore", "pod", klog.KObj(pod), "claim", klog.KRef(namespace, name))
					keepEntry = false
				}
			}

			if keepEntry {
				remaining = append(remaining, reservedFor)
			}
			continue
		}
		if ec.compositeIndexer != nil && resourceclaim.IsCompositeConsumer(reservedFor) {
			if ec.deletedObjects.Has(reservedFor.UID) {
				continue
			}
			group, err := ec.getComposite(namespace, reservedFor.Name)
			// The claim watch may deliver a new reservation before the group
			// watch observes a same-name replacement. Confirm both cache misses
			// and UID mismatches before releasing the allocation.
			if apierrors.IsNotFound(err) || (err == nil && group.UID != reservedFor.UID) {
				group, err = ec.kubeClient.SchedulingV1beta1().CompositePodGroups(namespace).Get(ctx, reservedFor.Name, metav1.GetOptions{})
			}
			if err != nil && !apierrors.IsNotFound(err) {
				return err
			}
			if err == nil && group.UID == reservedFor.UID {
				remaining = append(remaining, reservedFor)
			}
			continue
		}
		if ec.features.WorkloadResourceClaims &&
			reservedFor.APIGroup == schedulingapi.GroupName &&
			reservedFor.Resource == "podgroups" {
			// A podgroup falls into one of three categories:
			// - we have it in our cache -> don't remove it until we are told that it got removed
			// - we don't have it in our cache anymore, but we have seen it before -> it was deleted, remove it
			// - not in our cache, not seen -> double-check with API server before removal

			keepEntry := true

			// Tracking deleted PodGroups in the LRU cache is an
			// optimization. Without this cache, the code would
			// have to do the API call below for every deleted PodGroup
			// to ensure that the PodGroup really doesn't exist. With
			// the cache, most of the time the PodGroup will be recorded
			// as deleted and the API call can be avoided.
			if ec.deletedObjects.Has(reservedFor.UID) {
				// We know that the PodGroup was deleted. This is
				// easy to check and thus is done first.
				keepEntry = false
			} else {
				podGroup, err := ec.podGroupLister.PodGroups(claim.Namespace).Get(reservedFor.Name)
				switch {
				case err != nil && !apierrors.IsNotFound(err):
					return err
				case err != nil:
					// We might not have it in our informer cache
					// yet. Removing the PodGroup while the scheduler is
					// scheduling its Pods would be bad. We have to be
					// absolutely sure and thus have to check with
					// the API server.
					podGroup, err := ec.kubeClient.SchedulingV1beta1().PodGroups(claim.Namespace).Get(ctx, reservedFor.Name, metav1.GetOptions{})
					if err != nil && !apierrors.IsNotFound(err) {
						return err
					}
					if podGroup == nil || podGroup.UID != reservedFor.UID {
						logger.V(6).Info("Remove reservation because PodGroup is gone or got replaced", "podgroup", klog.KObj(podGroup), "claim", klog.KRef(namespace, name))
						keepEntry = false
					}
				case podGroup.UID != reservedFor.UID:
					logger.V(6).Info("Remove reservation because PodGroup got replaced with new instance", "podgroup", klog.KObj(podGroup), "claim", klog.KRef(namespace, name))
					keepEntry = false
				}
			}

			if keepEntry {
				remaining = append(remaining, reservedFor)
			}
			continue
		}

		// We don't know how to check this entry, so we just keep it to avoid
		// accidentally removing a reservation for an unknown consumer type that we
		// don't support yet.
		remaining = append(remaining, reservedFor)
	}

	builtinControllerFinalizer := slices.Index(claim.Finalizers, resourceapi.Finalizer)
	logger.V(5).Info("Claim reserved for counts", "currentCount", len(claim.Status.ReservedFor), "claim", klog.KRef(namespace, name), "updatedCount", len(remaining), "builtinController", builtinControllerFinalizer >= 0)
	if len(remaining) < len(claim.Status.ReservedFor) {
		// This is not using a patch because we want the update to fail if anything
		// changed in the meantime.
		claim := claim.DeepCopy()
		claim.Status.ReservedFor = remaining

		// DRA always performs delayed allocations. Relatedly, it also
		// deallocates a claim as soon as the last consumer stops using
		// it. This ensures that the claim can be allocated again as needed by
		// some future consumer instead of trying to schedule that consumer
		// onto the node that was chosen for the previous consumer. It also
		// releases the underlying resources for use by other claims.
		//
		// This has to be triggered by the transition from "was being used" to
		// "is not used anymore" because a DRA driver is not required to set
		// `status.reservedFor` together with `status.allocation`, i.e. a claim
		// that is "currently unused" should not get deallocated.
		//
		// This does not matter for claims that were created for a pod. For
		// those, the resource claim controller will trigger deletion when the
		// pod is done. However, it doesn't hurt to also trigger deallocation
		// for such claims and not checking for them keeps this code simpler.
		if len(remaining) == 0 {
			// This is a sanity check. There shouldn't be any claims without this
			// finalizer because there's no longer any other way of allocating claims.
			// Classic DRA was the alternative earlier.
			if builtinControllerFinalizer >= 0 {
				// Allocated by scheduler with structured parameters. We can "deallocate"
				// by clearing the allocation.
				claim.Status.Allocation = nil
			}
		}

		claim, err := ec.kubeClient.ResourceV1().ResourceClaims(claim.Namespace).UpdateStatus(ctx, claim, metav1.UpdateOptions{})
		if err != nil {
			return err
		}
		logger.V(5).Info("Removed consumers", "claim", klog.KRef(namespace, name), "currentCount", len(claim.Status.ReservedFor), "allocated", claim.Status.Allocation != nil)

		// Now also remove the finalizer if it is not needed anymore.
		// Note that the index may have changed as a result of the UpdateStatus call.
		builtinControllerFinalizer := slices.Index(claim.Finalizers, resourceapi.Finalizer)
		if builtinControllerFinalizer >= 0 && claim.Status.Allocation == nil {
			claim.Finalizers = slices.Delete(claim.Finalizers, builtinControllerFinalizer, builtinControllerFinalizer+1)
			if _, err := ec.kubeClient.ResourceV1().ResourceClaims(claim.Namespace).Update(ctx, claim, metav1.UpdateOptions{}); err != nil {
				return err
			}
			logger.V(5).Info("Removed finalizer after removing consumers", "claim", klog.KRef(namespace, name))
		}
	} else if builtinControllerFinalizer >= 0 && claim.DeletionTimestamp != nil && len(remaining) == 0 {
		claim := claim.DeepCopy()
		if claim.Status.Allocation != nil {
			// This can happen when a claim with immediate allocation
			// stopped being used, remained allocated, and then got
			// deleted. As above we then need to clear the allocation.
			claim.Status.Allocation = nil
			var err error
			claim, err = ec.kubeClient.ResourceV1().ResourceClaims(claim.Namespace).UpdateStatus(ctx, claim, metav1.UpdateOptions{})
			if err != nil {
				return err
			}
			logger.V(5).Info("Removed allocation because not needed", "claim", klog.KRef(namespace, name))
		}
		// Whether it was allocated or not, remove the finalizer to unblock removal.
		claim.Finalizers = slices.Delete(claim.Finalizers, builtinControllerFinalizer, builtinControllerFinalizer+1)
		_, err := ec.kubeClient.ResourceV1().ResourceClaims(claim.Namespace).Update(ctx, claim, metav1.UpdateOptions{})
		if err != nil {
			return err
		}
		logger.V(5).Info("Removed finalizer because not needed", "claim", klog.KRef(namespace, name))
	}

	if len(remaining) == 0 {
		// Claim is not reserved. If it was generated for a pod and
		// that pod is not going to run, the claim can be
		// deleted. Normally the garbage collector does that, but the
		// pod itself might not get deleted for a while.
		podName, podUID := owningPod(claim)
		if podName != "" {
			pod, err := ec.podLister.Pods(claim.Namespace).Get(podName)
			switch {
			case err == nil:
				// Pod already replaced or not going to run?
				if pod.UID != podUID || isPodDone(pod) {
					// We are certain that the owning pod is not going to need
					// the claim and therefore remove the claim.
					err := ec.kubeClient.ResourceV1().ResourceClaims(claim.Namespace).Delete(ctx, claim.Name, metav1.DeleteOptions{})
					if err != nil {
						return fmt.Errorf("delete unused generated claim %s: %w", klog.KObj(claim), err)
					}
					logger.V(5).Info("Deleted unused generated claim", "claim", klog.KObj(claim), "pod", klog.KObj(pod))
				} else {
					logger.V(6).Info("Wrong pod content, not deleting claim", "claim", klog.KObj(claim), "podUID", podUID, "podContent", pod)
				}
			case apierrors.IsNotFound(err):
				// We might not know the pod *yet*. Instead of doing an expensive API call,
				// let the garbage collector handle the case that the pod is truly gone.
				logger.V(5).Info("Pod for claim not found", "claim", klog.KObj(claim), "pod", klog.KRef(claim.Namespace, podName))
			default:
				return fmt.Errorf("lookup pod: %v", err)
			}
		} else {
			logger.V(5).Info("Claim not generated for a pod", "claim", klog.KObj(claim))
		}
	}

	return nil
}

func (ec *Controller) getPodGroup(pod *v1.Pod) (*schedulingapi.PodGroup, error) {
	if pod.Spec.SchedulingGroup == nil ||
		pod.Spec.SchedulingGroup.PodGroupName == nil {
		// Pod is not a member of a PodGroup.
		return nil, nil
	}
	if !ec.features.GenericWorkload {
		return nil, nonRetryableError{fmt.Errorf("Pod is a member of PodGroup %s but %s feature is disabled", *pod.Spec.SchedulingGroup.PodGroupName, features.GenericWorkload)}
	}
	return ec.podGroupLister.PodGroups(pod.Namespace).Get(*pod.Spec.SchedulingGroup.PodGroupName)
}

func owningPod(claim *resourceapi.ResourceClaim) (string, types.UID) {
	for _, owner := range claim.OwnerReferences {
		if ptr.Deref(owner.Controller, false) &&
			owner.APIVersion == "v1" &&
			owner.Kind == "Pod" {
			return owner.Name, owner.UID
		}
	}
	return "", ""
}

func podResourceClaimTemplateIndexFunc(obj any) ([]string, error) {
	pod, ok := obj.(*v1.Pod)
	if !ok {
		return nil, nil
	}

	keySet := sets.New[string]()

	for _, podClaim := range pod.Spec.ResourceClaims {
		if podClaim.ResourceClaimTemplateName != nil {
			resourceTemplate := *podClaim.ResourceClaimTemplateName
			keySet.Insert(fmt.Sprintf("%s/%s", pod.Namespace, resourceTemplate))
		}
	}

	return sets.List(keySet), nil
}

// podResourceClaimIndexFunc is an index function that returns ResourceClaim keys (=
// namespace/name) for ResourceClaim or ResourceClaimTemplates in a given pod.
// Extended resource claims in pod.Status.ExtendedResourceClaimStatus are
// intentionally not indexed because the scheduler creates and reserves them
// during PreBind, and claim cleanup is triggered directly by Pod or
// ResourceClaim events.
func podResourceClaimIndexFunc(obj any) ([]string, error) {
	pod, ok := obj.(*v1.Pod)
	if !ok {
		return nil, nil
	}
	keySet := sets.New[string]()
	for _, podClaim := range pod.Spec.ResourceClaims {
		claimName, _, err := resourceclaim.Name(pod, &podClaim)
		if err != nil || claimName == nil {
			// Index functions are not supposed to fail, the caller will panic.
			// For both error reasons (claim not created yet, unknown API)
			// we simply don't index.
			continue
		}
		keySet.Insert(fmt.Sprintf("%s/%s", pod.Namespace, *claimName))
	}
	return sets.List(keySet), nil
}

// podGroupMemberIndexFunc is an index function that returns PodGroup keys (=
// namespace/name) for Pods in a given group.
func podGroupMemberIndexFunc(obj any) ([]string, error) {
	pod, ok := obj.(*v1.Pod)
	if !ok {
		return nil, nil
	}
	var keys []string
	if pod.Spec.SchedulingGroup != nil && pod.Spec.SchedulingGroup.PodGroupName != nil {
		keys = []string{pod.Namespace + "/" + *pod.Spec.SchedulingGroup.PodGroupName}
	}
	return keys, nil
}

// podGroupResourceClaimTemplateIndexFunc is an index function that returns
// ResourceClaimTemplate keys (= namespace/name) for a given PodGroup.
func podGroupResourceClaimTemplateIndexFunc(obj any) ([]string, error) {
	var namespace string
	var claims []schedulingapi.PodGroupResourceClaim
	switch group := obj.(type) {
	case *schedulingapi.PodGroup:
		namespace, claims = group.Namespace, group.Spec.ResourceClaims
	case *schedulingapi.CompositePodGroup:
		namespace, claims = group.Namespace, group.Spec.ResourceClaims
	default:
		return nil, nil
	}
	keys := sets.New[string]()
	for _, claim := range claims {
		if claim.ResourceClaimTemplateName != nil {
			keys.Insert(namespace + "/" + *claim.ResourceClaimTemplateName)
		}
	}
	return sets.List(keys), nil
}

// podGroupResourceClaimIndexFunc is an index function that returns
// ResourceClaim keys (= namespace/name) for ResourceClaim or
// ResourceClaimTemplates in a given PodGroup.
func podGroupResourceClaimIndexFunc(obj any) ([]string, error) {
	podGroup, ok := obj.(*schedulingapi.PodGroup)
	if !ok {
		return nil, nil
	}
	keySet := sets.New[string]()
	for _, podGroupClaim := range podGroup.Spec.ResourceClaims {
		claimName, _, err := resourceclaim.NameFromPodGroup(podGroup, &podGroupClaim)
		if err != nil || claimName == nil {
			// Index functions are not supposed to fail, the caller will panic.
			// For both error reasons (claim not created yet, unknown API)
			// we simply don't index.
			continue
		}
		keySet.Insert(fmt.Sprintf("%s/%s", podGroup.Namespace, *claimName))
	}
	return sets.List(keySet), nil
}

// isPodDone returns true if it is certain that none of the containers are running and never will run.
func isPodDone(pod *v1.Pod) bool {
	return podutil.IsPodPhaseTerminal(pod.Status.Phase) ||
		// Deleted and not scheduled:
		pod.DeletionTimestamp != nil && pod.Spec.NodeName == ""
}

// claimPodOwnerIndexFunc is an index function that returns the pod UIDs of
// all pods which own the resource claim. Should only be one, though.
func claimPodOwnerIndexFunc(obj any) ([]string, error) {
	claim, ok := obj.(*resourceapi.ResourceClaim)
	if !ok {
		return nil, nil
	}
	var keys []string
	for _, owner := range claim.OwnerReferences {
		if owner.Controller != nil &&
			*owner.Controller &&
			owner.APIVersion == "v1" &&
			owner.Kind == "Pod" {
			keys = append(keys, claim.Namespace+"/"+string(owner.UID))
		}
	}
	return keys, nil
}

// claimPodGroupOwnerIndexFunc is an index function that returns the PodGroup UIDs of
// all PodGroups which own the resource claim. Should only be one, though.
func claimPodGroupOwnerIndexFunc(obj any) ([]string, error) {
	claim, ok := obj.(*resourceapi.ResourceClaim)
	if !ok {
		return nil, nil
	}
	controller := metav1.GetControllerOfNoCopy(claim)
	if controller == nil || (controller.Kind != "PodGroup" && controller.Kind != "CompositePodGroup") || !strings.HasPrefix(controller.APIVersion, schedulingAPIGroupPrefix) {
		return nil, nil
	}
	return []string{claim.Namespace + "/" + string(controller.UID)}, nil
}

// getClaimCreateMetricLabels returns the labels for the
// [resourceclaimmetrics.ResourceClaimCreate] metric.
func getClaimCreateMetricLabels(claim *resourceapi.ResourceClaim) func(string) []string {
	return func(status string) []string {
		adminAccess := getAdminAccessMetricLabel(claim)
		ownerGroup, ownerKind := getOwnerKindMetricLabels(claim)
		return []string{status, adminAccess, ownerGroup, ownerKind}
	}
}

func getAdminAccessMetricLabel(claim *resourceapi.ResourceClaim) string {
	if claim == nil {
		return "false"
	}
	for _, request := range claim.Spec.Devices.Requests {
		// Sub-requests in FirstAvailable don't have admin access.
		if request.Exactly != nil && ptr.Deref(request.Exactly.AdminAccess, false) {
			return "true"
		}
	}
	return "false"
}

func getOwnerKindMetricLabels(claim *resourceapi.ResourceClaim) (group string, kind string) {
	controller := metav1.GetControllerOfNoCopy(claim)
	if controller == nil {
		return
	}
	group, _, found := strings.Cut(controller.APIVersion, "/")
	if !found {
		group = ""
	}
	return group, controller.Kind
}

func isPodGroupClaim(bindTo resourceapi.ResourceClaimConsumerReference) bool {
	return bindTo.APIGroup == schedulingapi.GroupName && bindTo.Resource == "podgroups"
}

func newCustomCollector(rcLister resourcelisters.ResourceClaimLister, adminAccessFunc func(*resourceapi.ResourceClaim) string, logger klog.Logger) metrics.StableCollector {
	return &customCollector{
		rcLister:        rcLister,
		adminAccessFunc: adminAccessFunc,
		logger:          logger,
	}
}

type customCollector struct {
	metrics.BaseStableCollector
	rcLister        resourcelisters.ResourceClaimLister
	adminAccessFunc func(*resourceapi.ResourceClaim) string
	logger          klog.Logger
}

var _ metrics.StableCollector = &customCollector{}

func (collector *customCollector) DescribeWithStability(ch chan<- *metrics.Desc) {
	ch <- controllermetrics.NumResourceClaimsDesc
}

func (collector *customCollector) CollectWithStability(ch chan<- metrics.Metric) {
	rcMetrics := make(map[controllermetrics.NumResourceClaimLabels]int)
	rcList, err := collector.rcLister.List(labels.Everything())
	if err != nil {
		collector.logger.Error(err, "failed to list resource claims for metrics collection")
		return
	}
	for _, rc := range rcList {
		// Determine if the ResourceClaim is allocated
		allocated := "false"
		if rc.Status.Allocation != nil {
			allocated = "true"
		}
		adminAccess := collector.adminAccessFunc(rc)
		source := ""
		if val, ok := rc.Annotations[resourceapi.ExtendedResourceClaimAnnotation]; ok && val == "true" {
			source = "extended_resource"
		} else if val, ok := rc.Annotations[resourceapi.PodResourceClaimAnnotation]; ok && val != "" {
			source = "resource_claim_template"
		}
		rcMetrics[controllermetrics.NumResourceClaimLabels{Allocated: allocated, AdminAccess: adminAccess, Source: source}]++
	}
	for rcLabels, count := range rcMetrics {
		ch <- metrics.NewLazyConstMetric(
			controllermetrics.NumResourceClaimsDesc,
			metrics.GaugeValue,
			float64(count),
			rcLabels.Allocated,
			rcLabels.AdminAccess,
			rcLabels.Source,
		)
	}
}
