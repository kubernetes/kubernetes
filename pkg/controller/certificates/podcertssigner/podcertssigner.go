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

package podcertssigner

import (
	"context"
	"crypto/rand"
	"crypto/rsa"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/pem"
	"errors"
	"fmt"
	"math"
	"math/big"
	"strings"
	"sync"
	"time"

	certv1 "k8s.io/api/certificates/v1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/equality"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/fields"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/types"
	utilruntime "k8s.io/apimachinery/pkg/util/runtime"
	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/apiserver/pkg/server/dynamiccertificates"
	certv1informers "k8s.io/client-go/informers/certificates/v1"
	corev1informers "k8s.io/client-go/informers/core/v1"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/kubernetes/scheme"
	certv1clients "k8s.io/client-go/kubernetes/typed/certificates/v1"
	corev1clients "k8s.io/client-go/kubernetes/typed/core/v1"
	certv1listers "k8s.io/client-go/listers/certificates/v1"
	corev1listers "k8s.io/client-go/listers/core/v1"
	"k8s.io/client-go/tools/cache"
	"k8s.io/client-go/tools/record"
	certutil "k8s.io/client-go/util/cert"
	"k8s.io/client-go/util/workqueue"
	"k8s.io/klog/v2"

	// for unverifiedUserAnnotation keys, to be added to v1 API when the feature goes stable
	internalcerts "k8s.io/kubernetes/pkg/apis/certificates"
)

const (
	signerMaxExpirationSeconds = 14 * 24 * 60 * 60 // 2 weeks

	refServiceNotFoundReason      = "ServiceNotFound"
	serviceLabelsNotMatchedReason = "ServiceNotMatched"
)

type TemplateMapperDeniedError struct {
	err    error
	reason string
}

func NewTemplateMapperDeniedError(err error, reason string) error {
	return &TemplateMapperDeniedError{
		err:    err,
		reason: reason,
	}
}

func (e *TemplateMapperDeniedError) Error() string {
	return e.err.Error()
}

func (e *TemplateMapperDeniedError) Reason() string {
	return e.reason
}

func (e *TemplateMapperDeniedError) Unwrap() error {
	return e.err
}

// X509TemplateMapper is used to map PodCertificateRequest object to a *x509.Certificate
// that will used to sign the resulting certificate.
type X509TemplateMapper interface {
	// HookEvents serves for the mapper to be able to add items to the controller's
	// workqueue in case it depends on some external conditions that might only
	// be fullfiled after a PCR was created.
	// This helps us deal with Kubernetes' eventual consistency.
	HookEvents(workqueue.TypedRateLimitingInterface[types.NamespacedName])
	// WaitUntilReady is called from within the PodCertsSignerController.Run() method
	// to wait for anything that the template mapper might need before the first call
	// of MapPodCertRequestToX509Template().
	// Typically, this would wait for informers for resources the mapper might
	// need.
	WaitUntilReady(ctx context.Context) error
	MapPodCertRequestToX509Template(context.Context, *certv1.PodCertificateRequest, *corev1.Pod) (*x509.Certificate, *SigningErrorEvent, error)
}

type SigningErrorEvent struct {
	Reason  string
	Message string
}

type KubeServiceCATemplateMapper struct {
	serviceLister   corev1listers.ServiceLister
	serviceInformer cache.SharedIndexInformer
	serviceClient   corev1clients.ServicesGetter

	clusterDomain string

	missingServicesLock sync.RWMutex
	missingServices     map[types.NamespacedName]sets.Set[types.NamespacedName]
}

type PodCertsSignerController struct {
	signerName        string
	signerCertKeyPair *dynamiccertificates.DynamicCertKeyPairContent

	podsLister              corev1listers.PodLister
	podCertRequestsInformer cache.SharedIndexInformer
	podCertRequestsLister   certv1listers.PodCertificateRequestLister

	podCertRequestsClient certv1clients.PodCertificateRequestsGetter

	podCertRequestsListerSynced func() bool
	podListerSynced             func() bool

	certTemplateMapper X509TemplateMapper

	eventBroadcaster record.EventBroadcaster
	eventRecorder    record.EventRecorder
	eventsClient     corev1clients.EventInterface

	queue workqueue.TypedRateLimitingInterface[types.NamespacedName]
}

func NewPodCertificatesSigner(
	ctx context.Context,
	signerName string,
	caCertPath string,
	caKeyPath string,
	certTemplateMapper X509TemplateMapper,
	kubeClient kubernetes.Interface,
	podInformers corev1informers.PodInformer,
) (*PodCertsSignerController, error) {
	// Notice _ServingContent_ from files does not exactly match _SigningContent_ we would
	// expect. However, the constructor is just checking its cert/key pair is valid, so
	// it's more universal and we can use it here too.
	certs, err := dynamiccertificates.NewDynamicServingContentFromFiles("service CA", caCertPath, caKeyPath)
	if err != nil {
		return nil, fmt.Errorf("failed to create dynamic cert/key pair: %w", err)
	}
	if err := certs.RunOnce(ctx); err != nil {
		return nil, fmt.Errorf("failed to init certificate reloader: %w", err)
	}

	podCertRequestsInformer := certv1informers.NewFilteredPodCertificateRequestInformer(kubeClient, metav1.NamespaceAll, 0, cache.Indexers{},
		func(options *metav1.ListOptions) {
			options.FieldSelector = fields.OneTermEqualSelector("spec.signerName", signerName).String()
		})

	c := &PodCertsSignerController{
		signerName:         signerName,
		signerCertKeyPair:  certs,
		certTemplateMapper: certTemplateMapper,

		podsLister:              podInformers.Lister(),
		podCertRequestsInformer: podCertRequestsInformer,
		podCertRequestsLister:   certv1listers.NewPodCertificateRequestLister(podCertRequestsInformer.GetIndexer()),

		podCertRequestsClient: kubeClient.CertificatesV1(),

		podCertRequestsListerSynced: podCertRequestsInformer.HasSynced,
		podListerSynced:             podInformers.Informer().HasSynced,

		eventsClient: kubeClient.CoreV1().Events(""),
	}
	c.queue = workqueue.NewTypedRateLimitingQueueWithConfig(
		workqueue.DefaultTypedControllerRateLimiter[types.NamespacedName](),
		workqueue.TypedRateLimitingQueueConfig[types.NamespacedName]{
			Name:   c.Name(),
			Logger: new(klog.LoggerWithName(klog.FromContext(ctx), c.Name())),
		},
	)
	c.eventBroadcaster = record.NewBroadcaster(record.WithContext(ctx))
	c.eventRecorder = c.eventBroadcaster.NewRecorder(scheme.Scheme, corev1.EventSource{Component: c.Name()})

	certTemplateMapper.HookEvents(c.queue)

	_, _ = podCertRequestsInformer.AddEventHandler(cache.ResourceEventHandlerFuncs{
		// PCR objects are immutable so we only really ever care about them being added or deleted
		AddFunc: func(obj any) { c.enqueue(obj) },
		DeleteFunc: func(obj any) {
			if d, ok := obj.(cache.DeletedFinalStateUnknown); ok {
				obj = d.Obj
			}
			pcr, ok := obj.(*certv1.PodCertificateRequest)
			if !ok {
				return
			}
			if cleaner, ok := c.certTemplateMapper.(interface {
				ForgetPodCertificateRequest(types.NamespacedName)
			}); ok {
				cleaner.ForgetPodCertificateRequest(types.NamespacedName{
					Namespace: pcr.Namespace,
					Name:      pcr.Name,
				})
			}
		},
	})

	return c, nil
}

func (s *PodCertsSignerController) enqueue(obj any) {
	pcr, ok := obj.(*certv1.PodCertificateRequest)
	if !ok {
		panic(fmt.Errorf("unexpected object type: %T", obj))
	}

	if isPCRInFinalState(&pcr.Status) {
		return
	}

	objRef, err := cache.ObjectToName(pcr)
	if err != nil {
		utilruntime.HandleError(err)
		return
	}
	s.queue.Add(objRef.AsNamespacedName())
}

func (s *PodCertsSignerController) Name() string {
	return fmt.Sprintf("pod-certs-signer-controller[%s]", s.signerName)
}

func (s *PodCertsSignerController) Run(ctx context.Context, workers int) {
	defer utilruntime.HandleCrashWithContext(ctx)

	s.eventBroadcaster.StartLogging(klog.Infof)
	s.eventBroadcaster.StartRecordingToSink(&corev1clients.EventSinkImpl{Interface: s.eventsClient})
	defer s.eventBroadcaster.Shutdown()

	logger := klog.FromContext(ctx)
	logger.Info("Starting PodCertsSignerController certificate signing controller", "signerName", s.signerName)

	var wg sync.WaitGroup
	defer func() {
		logger.Info("Shutting down PodCertsSignerController certificate signing controller", "signerName", s.signerName)
		s.queue.ShutDown()
		wg.Wait()
	}()

	wg.Go(func() { s.signerCertKeyPair.Run(ctx, 1) })
	wg.Go(func() { s.podCertRequestsInformer.RunWithContext(ctx) })

	if !cache.WaitForNamedCacheSyncWithContext(ctx, s.podCertRequestsListerSynced, s.podListerSynced) {
		return
	}

	if err := s.certTemplateMapper.WaitUntilReady(ctx); err != nil {
		utilruntime.HandleErrorWithContext(ctx, err, "failed to wait for the certTemplateMapper to become ready")
		return
	}
	for range workers {
		wg.Go(func() { wait.UntilWithContext(ctx, s.runWorker(), time.Second) })
	}
	<-ctx.Done()
}

func (s *PodCertsSignerController) runWorker() func(context.Context) {
	return func(ctx context.Context) {
		for s.processNextWorkItem(ctx) {
		}
	}
}

func (s *PodCertsSignerController) processNextWorkItem(ctx context.Context) bool {
	key, quit := s.queue.Get()
	if quit {
		return false
	}
	defer s.queue.Done(key)

	logger := klog.FromContext(ctx).WithValues("key", key)
	ctx = klog.NewContext(ctx, logger)

	if err := s.syncPodCertificateRequest(ctx, key); err != nil {
		utilruntime.HandleError(fmt.Errorf("syncing %q failed: %w", key, err))
		s.queue.AddRateLimited(key)
		return true
	}

	s.queue.Forget(key)
	return true
}

// syncPodCertificate request processes a PodCertificate request and mints a certificate
// if the request is valid.
//
// On success, it updates the PodCertificate's "Issued" condition to true.
// When the certTemplateMapper returns `TemplateMapperDeniedError`, it will set the PCR "Denied"
// condition to true, meaning the PCR is in final state and the Pod will never
// become available. This should only ever be done in case the global state will
// never recover, e.g. immutable pod fields are set to invalid configuration for
// the certificate.
// Any other errors lead to backoff retry.
func (s *PodCertsSignerController) syncPodCertificateRequest(ctx context.Context, key types.NamespacedName) error {
	logger := klog.FromContext(ctx)

	certReq, err := s.podCertRequestsLister.PodCertificateRequests(key.Namespace).Get(key.Name)
	if apierrors.IsNotFound(err) {
		return nil
	} else if err != nil {
		return fmt.Errorf("failed to fetch PodCertificateRequest %v: %w", key, err)
	}

	if certReq.DeletionTimestamp != nil {
		logger.V(5).Info("PodCertificateRequest is scheduled for deletion", "namespacedName", key)
		return nil
	}

	if isPCRInFinalState(&certReq.Status) {
		return nil
	}

	// this would mean a bug in the informer setup
	if certReq.Spec.SignerName != s.signerName {
		return fmt.Errorf("the PodCertificateRequest's signer name doesn't match the expected name - got: %q", certReq.Spec.SignerName)
	}

	// make sure we've got the correct pod
	requestingPod, err := s.podsLister.Pods(certReq.Namespace).Get(certReq.Spec.PodName)
	if err != nil {
		return fmt.Errorf("failed to find a pod requesting a cert via PodCertificateRequest '%v'", key)
	}

	if requestingPod.UID != certReq.Spec.PodUID {
		return fmt.Errorf("pod UIDs don't match for PodCertificateRequest '%v'", key)
	}

	templateToSign, event, err := s.certTemplateMapper.MapPodCertRequestToX509Template(ctx, certReq, requestingPod)
	if err != nil {
		denied, isDenied := errors.AsType[*TemplateMapperDeniedError](err)
		if !isDenied {
			return err
		}
		// denied error - set PCR status to failed
		certReqCopy := certReq.DeepCopy()
		certReqCopy.Status.Conditions = []metav1.Condition{{
			Type:               certv1.PodCertificateRequestConditionTypeDenied,
			Status:             metav1.ConditionTrue,
			Reason:             denied.Reason(),
			LastTransitionTime: metav1.Now(),
			Message:            denied.Error(),
		}}
		_, err = s.podCertRequestsClient.PodCertificateRequests(certReqCopy.Namespace).UpdateStatus(ctx, certReqCopy, metav1.UpdateOptions{})
		return err
	}
	if event != nil {
		s.eventRecorder.Event(requestingPod, corev1.EventTypeWarning, event.Reason, event.Message)
	}
	if templateToSign == nil {
		return nil
	}

	caCert, caPrivKey := s.signerCertKeyPair.CurrentCertKeyDeserialized()
	cert, err := x509.CreateCertificate(rand.Reader, templateToSign, caCert, templateToSign.PublicKey, caPrivKey)
	if err != nil {
		return fmt.Errorf("failed to sign cert: %w", err)
	}
	caPEMBytes, err := certutil.EncodeCertificates(caCert)
	if err != nil {
		return err
	}
	certChainPEMBytes := append(pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: cert}), '\n')
	certChainPEMBytes = append(certChainPEMBytes, caPEMBytes...)

	certReqCopy := certReq.DeepCopy()
	certReqCopy.Status.CertificateChain = string(certChainPEMBytes)
	certReqCopy.Status.NotBefore = &metav1.Time{Time: templateToSign.NotBefore}
	certReqCopy.Status.NotAfter = &metav1.Time{Time: templateToSign.NotAfter}

	// start refreshing certs at 60% of their lifetime
	certLifetime := templateToSign.NotAfter.Sub(templateToSign.NotBefore)
	certReqCopy.Status.BeginRefreshAt = &metav1.Time{Time: templateToSign.NotBefore.Add(certLifetime * 3 / 5)}
	certReqCopy.Status.Conditions = []metav1.Condition{
		{
			Type:               certv1.PodCertificateRequestConditionTypeIssued,
			Status:             metav1.ConditionTrue,
			Reason:             "ValidRequest",
			LastTransitionTime: metav1.NewTime(time.Now()),
			Message:            "All is well",
		},
	}

	_, err = s.podCertRequestsClient.PodCertificateRequests(certReqCopy.Namespace).UpdateStatus(ctx, certReqCopy, metav1.UpdateOptions{})
	return err
}

func NewKubeServiceCATemplateMapper(
	serviceClient corev1clients.ServicesGetter,
	serviceInformer cache.SharedIndexInformer,
	serviceLister corev1listers.ServiceLister,
	clusterDomain string,
) *KubeServiceCATemplateMapper {
	return &KubeServiceCATemplateMapper{
		serviceClient:   serviceClient,
		serviceInformer: serviceInformer,
		serviceLister:   serviceLister,
		clusterDomain:   clusterDomain,

		missingServicesLock: sync.RWMutex{},
		missingServices:     map[types.NamespacedName]sets.Set[types.NamespacedName]{},
	}
}

func (m *KubeServiceCATemplateMapper) HookEvents(q workqueue.TypedRateLimitingInterface[types.NamespacedName]) {
	_, _ = m.serviceInformer.AddEventHandler(cache.ResourceEventHandlerFuncs{
		AddFunc: func(obj any) {
			svc := obj.(metav1.Object)
			m.enqueueForService(q, svc)
		},
		UpdateFunc: func(oldObj, newObj any) {
			oldSvc := oldObj.(*corev1.Service)
			newSvc := newObj.(*corev1.Service)

			// we really only care about type and selector changes as that make the difference
			// in whether pods matched or not
			if oldSvc.Spec.Type == newSvc.Spec.Type &&
				equality.Semantic.DeepEqual(oldSvc.Spec.Selector, newSvc.Spec.Selector) {
				return
			}
			m.enqueueForService(q, newSvc)

		},
	})
}

func (m *KubeServiceCATemplateMapper) enqueueForService(q workqueue.TypedRateLimitingInterface[types.NamespacedName], svc metav1.Object) {
	m.missingServicesLock.Lock()
	defer m.missingServicesLock.Unlock()

	svcKey := types.NamespacedName{Namespace: svc.GetNamespace(), Name: svc.GetName()}
	pcrs, ok := m.missingServices[svcKey]
	if !ok {
		return
	}
	for pcrKey := range pcrs {
		q.AddRateLimited(pcrKey)
	}
	delete(m.missingServices, svcKey)
}

func (m *KubeServiceCATemplateMapper) ForgetPodCertificateRequest(pcrKey types.NamespacedName) {
	m.missingServicesLock.Lock()
	defer m.missingServicesLock.Unlock()

	for svcKey, pcrs := range m.missingServices {
		pcrs.Delete(pcrKey)
		if pcrs.Len() == 0 {
			delete(m.missingServices, svcKey)
		}
	}
}

func (m *KubeServiceCATemplateMapper) WaitUntilReady(ctx context.Context) error {
	if !cache.WaitForNamedCacheSyncWithContext(ctx, m.serviceInformer.HasSynced) {
		return fmt.Errorf("failed to wait for services informer sync")
	}
	return nil
}

func (m *KubeServiceCATemplateMapper) MapPodCertRequestToX509Template(ctx context.Context, pcr *certv1.PodCertificateRequest, pod *corev1.Pod) (*x509.Certificate, *SigningErrorEvent, error) {
	logger := klog.LoggerWithName(klog.FromContext(ctx), "service-ca-template-mapper")
	logger.WithValues("podNamespace", pod.Namespace, "podName", pod.Name)
	ctx = klog.NewContext(ctx, logger)

	template, err := templateFor(pcr.Spec.StubPKCS10Request, *pcr.Spec.MaxExpirationSeconds)
	if err != nil {
		return nil, nil, err
	}

	dnsNames := sets.New[string]()

	if addPodFQDNVal := pcr.Spec.UnverifiedUserAnnotations[internalcerts.AddPodFQDNKey]; addPodFQDNVal == "true" {
		subdomain := pod.Spec.Subdomain
		if len(subdomain) == 0 {
			return nil, nil, NewTemplateMapperDeniedError(
				fmt.Errorf("subdomain must be configured for pods requesting pod FQDN in certificates"),
				"PodSubdomainMissing",
			)
		}

		hostname := pod.Name
		if len(pod.Spec.Hostname) > 0 {
			hostname = pod.Spec.Hostname
		}
		fqdn := strings.Join([]string{hostname, subdomain, pod.Namespace, "svc", m.clusterDomain}, ".")
		dnsNames.Insert(fqdn)
	}

	if serviceNames := pcr.Spec.UnverifiedUserAnnotations[internalcerts.ServiceNamesKey]; len(serviceNames) > 0 {
		serviceNamesSlice := strings.SplitSeq(serviceNames, ",")
		for svcName := range serviceNamesSlice {
			event, err := m.checkServiceForPod(ctx, pcr.Namespace, svcName, pcr.Name, pod)
			if err != nil || event != nil {
				return nil, event, err
			}
			// We expect this signer to mint certificates for webhooks and APIServices.
			// Aside from the proper FQDN for the service that contains the cluster domain,
			// the kube-apiserver also uses the shorter form when reach out to these as
			// webhooks/APIServices.
			serviceDNSName := strings.Join([]string{svcName, pcr.Namespace, "svc"}, ".")
			dnsNames.Insert(
				serviceDNSName,
				serviceDNSName+"."+m.clusterDomain,
			)
		}
	}

	if len(dnsNames) == 0 {
		return nil, nil, NewTemplateMapperDeniedError(
			fmt.Errorf("the config from UnverifiedUserAnnotations would end up in a certificate without any SubjectAlternativeNames, thus being unusable for TLS serving"),
			"PodCertificateConfigurationInvalid",
		)
	}
	template.DNSNames = sets.List(dnsNames)

	return template, nil, nil
}

func (m *KubeServiceCATemplateMapper) checkServiceForPod(ctx context.Context, namespace, svcName, pcrName string, pod *corev1.Pod) (event *SigningErrorEvent, err error) {
	m.missingServicesLock.Lock() // TODO: could use striped locking
	defer m.missingServicesLock.Unlock()

	defer func() {
		if event != nil && err == nil {
			key := types.NamespacedName{Namespace: namespace, Name: svcName}
			if m.missingServices[key] == nil {
				m.missingServices[key] = sets.New[types.NamespacedName]()
			}
			m.missingServices[key].Insert(types.NamespacedName{Namespace: namespace, Name: pcrName})
		}
	}()

	var svc *corev1.Service
	svc, err = liveFallbackGet(ctx, m.serviceLister, m.serviceClient, namespace, svcName)
	if apierrors.IsNotFound(err) {
		return &SigningErrorEvent{Reason: refServiceNotFoundReason, Message: fmt.Sprintf("service %q for the pod not found", svcName)}, nil
	} else if err != nil {
		return nil, err
	}

	return selectorMatchesLabels(svc, pod), nil
}

// liveFallbackGet attempts to fetch a service in cache, and then in client if cache lookup fails.
//
// WARNING: The returned service can be a pointer to the local cache and is not safe to be written into!
func liveFallbackGet(ctx context.Context, lister corev1listers.ServiceLister, client corev1clients.ServicesGetter, svcNamespace, svcName string) (*corev1.Service, error) {
	svc, err := lister.Services(svcNamespace).Get(svcName)
	if err == nil {
		return svc, err
	}
	return client.Services(svcNamespace).Get(ctx, svcName, metav1.GetOptions{})

}

func isPCRInFinalState(pcr *certv1.PodCertificateRequestStatus) bool {
	for _, c := range pcr.Conditions {
		switch c.Type {
		case certv1.PodCertificateRequestConditionTypeIssued,
			certv1.PodCertificateRequestConditionTypeDenied,
			certv1.PodCertificateRequestConditionTypeFailed:
			if c.Status == metav1.ConditionTrue {
				return true
			}
		}
	}
	return false
}

func selectorMatchesLabels(svc *corev1.Service, pod *corev1.Pod) *SigningErrorEvent {
	selector := svc.Spec.Selector
	matcher := labels.Set(selector).AsSelectorPreValidated()

	if len(selector) == 0 || !matcher.Matches(labels.Set(pod.Labels)) {
		return &SigningErrorEvent{Reason: serviceLabelsNotMatchedReason, Message: fmt.Sprintf("pod does not match %q service's selector", svc.Name)}
	}
	return nil
}

func templateFor(csrBytes []byte, requestedMaxExpirationSeconds int32) (*x509.Certificate, error) {
	csr, err := x509.ParseCertificateRequest(csrBytes)
	if err != nil {
		return nil, fmt.Errorf("failed to parse CSR: %w", err)
	}

	keyUsages := x509.KeyUsageDigitalSignature
	if _, isRSAKey := csr.PublicKey.(*rsa.PublicKey); isRSAKey {
		keyUsages |= x509.KeyUsageKeyEncipherment
	}

	serial, err := serialGen()
	if err != nil {
		return nil, fmt.Errorf("failed to generate serial number: %w", err)
	}

	issuanceTime := time.Now().Add(-2 * time.Minute)
	certLifetimeSeconds := min(requestedMaxExpirationSeconds, signerMaxExpirationSeconds)
	template := &x509.Certificate{
		SerialNumber:       serial,
		Subject:            pkix.Name{},
		NotBefore:          issuanceTime,
		NotAfter:           issuanceTime.Add(time.Duration(certLifetimeSeconds) * time.Second),
		PublicKeyAlgorithm: csr.PublicKeyAlgorithm,
		PublicKey:          csr.PublicKey,
		ExtKeyUsage:        []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth},
		KeyUsage:           keyUsages,
	}

	return template, nil
}

func serialGen() (*big.Int, error) {
	// returns a uniform random value in [0, max-1), then add 1 to serial to make it a uniform random value in [1, max).
	serial, err := rand.Int(rand.Reader, new(big.Int).SetInt64(math.MaxInt64-1))
	if err != nil {
		return nil, err
	}
	return new(big.Int).Add(serial, big.NewInt(1)), nil
}
