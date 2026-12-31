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

// Package webhook implements the authorizer.Authorizer interface using HTTP webhooks.
package webhook

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"reflect"
	"strconv"
	"time"

	admissionv1 "k8s.io/api/admission/v1"
	authenticationv1 "k8s.io/api/authentication/v1"
	authorizationv1 "k8s.io/api/authorization/v1"
	authorizationv1alpha1 "k8s.io/api/authorization/v1alpha1"
	authorizationv1beta1 "k8s.io/api/authorization/v1beta1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/selection"
	"k8s.io/apimachinery/pkg/util/cache"
	utilnet "k8s.io/apimachinery/pkg/util/net"
	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/apimachinery/pkg/util/uuid"
	"k8s.io/apimachinery/pkg/util/validation/field"
	"k8s.io/apimachinery/pkg/util/wait"
	apiserverauthorizationv1 "k8s.io/apiserver/pkg/apis/authorization/v1"
	authorizationvalidation "k8s.io/apiserver/pkg/apis/authorization/validation"
	"k8s.io/apiserver/pkg/authentication/user"
	"k8s.io/apiserver/pkg/authorization/authorizer"
	genericfeatures "k8s.io/apiserver/pkg/features"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/apiserver/pkg/util/webhook"
	"k8s.io/apiserver/plugin/pkg/authorizer/webhook/metrics"
	"k8s.io/client-go/kubernetes/scheme"
	authorizationv1client "k8s.io/client-go/kubernetes/typed/authorization/v1"
	authorizationv1alpha1client "k8s.io/client-go/kubernetes/typed/authorization/v1alpha1"
	"k8s.io/client-go/rest"
	"k8s.io/klog/v2"
)

const (
	// The maximum length of requester-controlled attributes to allow caching.
	maxControlledAttrCacheSize = 10000

	// maxResponseSize is the maximum size of a SubjectAccessReview response body
	// accepted from a webhook. client-go reads the whole body into memory, so an
	// unbounded response from a misbehaving webhook could exhaust apiserver memory.
	maxResponseSize = 10 * 1024 * 1024
)

// errResponseTooLarge is returned when a webhook response body exceeds maxResponseSize.
var errResponseTooLarge = fmt.Errorf("webhook response exceeds the maximum size of %d bytes", maxResponseSize)

// limitedBody fails reads once more than limit bytes have been returned.
type limitedBody struct {
	io.ReadCloser
	remaining int64
}

func (b *limitedBody) Read(p []byte) (int, error) {
	if b.remaining < 0 {
		return 0, errResponseTooLarge
	}
	// Read one byte past the limit so an oversized body is detected
	// rather than silently truncated.
	if int64(len(p)) > b.remaining+1 {
		p = p[:b.remaining+1]
	}
	n, err := b.ReadCloser.Read(p)
	b.remaining -= int64(n)
	if b.remaining < 0 {
		return n, errResponseTooLarge
	}
	return n, err
}

type limitResponseRoundTripper struct {
	delegate http.RoundTripper
}

func (rt *limitResponseRoundTripper) RoundTrip(req *http.Request) (*http.Response, error) {
	resp, err := rt.delegate.RoundTrip(req)
	if err != nil || resp == nil || resp.Body == nil {
		return resp, err
	}
	resp.Body = &limitedBody{ReadCloser: resp.Body, remaining: maxResponseSize}
	return resp, nil
}

func (rt *limitResponseRoundTripper) WrappedRoundTripper() http.RoundTripper { return rt.delegate }

// DefaultRetryBackoff returns the default backoff parameters for webhook retry.
func DefaultRetryBackoff() *wait.Backoff {
	backoff := webhook.DefaultRetryBackoffWithInitialDelay(500 * time.Millisecond)
	return &backoff
}

// Ensure Webhook implements the authorizer.Authorizer interface.
var _ authorizer.Authorizer = (*WebhookAuthorizer)(nil)

type subjectAccessReviewer interface {
	Create(context.Context, *authorizationv1.SubjectAccessReview, metav1.CreateOptions) (*authorizationv1.SubjectAccessReview, int, error)
}

type authorizationConditionsReviewer interface {
	Create(context.Context, *authorizationv1alpha1.AuthorizationConditionsReview, metav1.CreateOptions) (*authorizationv1alpha1.AuthorizationConditionsReview, int, error)
}

// Matcher is the compiled form of the webhook's match conditions. The caller builds
// it so this package does not depend on CEL; nil consults the webhook for every request.
type Matcher interface {
	Eval(ctx context.Context, r *authorizationv1.SubjectAccessReview) (bool, error)
}

type WebhookAuthorizer struct {
	subjectAccessReview               subjectAccessReviewer
	authorizationConditionsReviewer   authorizationConditionsReviewer
	responseCache                     *cache.LRUExpireCache
	authorizedTTL                     time.Duration
	unauthorizedTTL                   time.Duration
	retryBackoff                      wait.Backoff
	decisionOnError                   authorizer.Decision
	metrics                           metrics.AuthorizerMetrics
	matcher                           Matcher
	name                              string
	builtinConditionsEvaluatorBuilder authorizer.BuiltinConditionsEvaluatorBuilder
}

// NewFromInterface creates a WebhookAuthorizer using the given subjectAccessReview client.
// If conditionsWebhookConfig is non-nil, an AuthorizationConditionsReview client will be
// built from it to support conditional authorization evaluation.
func NewFromInterface(subjectAccessReview authorizationv1client.AuthorizationV1Interface, authorizedTTL, unauthorizedTTL time.Duration, retryBackoff wait.Backoff, decisionOnError authorizer.Decision, metrics metrics.AuthorizerMetrics, authorizationV1Alpha1Interface authorizationv1alpha1client.AuthorizationV1alpha1Interface, builtinConditionsEvaluatorBuilder authorizer.BuiltinConditionsEvaluatorBuilder) (*WebhookAuthorizer, error) {
	var conditionsReviewer authorizationConditionsReviewer
	if authorizationV1Alpha1Interface != nil {
		conditionsReviewer = &authorizationConditionsReviewV1Alpha1Client{authorizationV1Alpha1Interface.RESTClient()}
	}
	return newWithBackoff(&subjectAccessReviewV1Client{subjectAccessReview.RESTClient()}, authorizedTTL, unauthorizedTTL, retryBackoff, decisionOnError, nil, metrics, "", conditionsReviewer, builtinConditionsEvaluatorBuilder)
}

// New creates a new WebhookAuthorizer from the provided kubeconfig file.
// TODO(luxas): This does not _actually_ build from the KubeConfig file, should we move the logic from reloadableAuthorizerResolver here?
// The config's cluster field is used to refer to the remote service, user refers to the returned authorizer.
//
//	# clusters refers to the remote service.
//	clusters:
//	- name: name-of-remote-authz-service
//	  cluster:
//	    certificate-authority: /path/to/ca.pem      # CA for verifying the remote service.
//	    server: https://authz.example.com/authorize # URL of remote service to query. Must use 'https'.
//
//	# users refers to the API server's webhook configuration.
//	users:
//	- name: name-of-api-server
//	  user:
//	    client-certificate: /path/to/cert.pem # cert for the webhook plugin to use
//	    client-key: /path/to/key.pem          # key matching the cert
//
// For additional HTTP configuration, refer to the kubeconfig documentation
// https://kubernetes.io/docs/user-guide/kubeconfig-file/.
func New(sarConfig *rest.Config, sarVersion string, authorizedTTL, unauthorizedTTL time.Duration, retryBackoff wait.Backoff, decisionOnError authorizer.Decision, matcher Matcher, name string, metrics metrics.AuthorizerMetrics, conditionsReviewConfig *rest.Config, conditionsReviewVersion string, builtinConditionsEvaluatorBuilder authorizer.BuiltinConditionsEvaluatorBuilder) (*WebhookAuthorizer, error) {
	subjectAccessReview, err := subjectAccessReviewInterfaceFromConfig(sarConfig, sarVersion, retryBackoff)
	if err != nil {
		return nil, err
	}
	var conditionsReviewer authorizationConditionsReviewer
	if conditionsReviewConfig != nil {
		conditionsReviewer, err = authorizationConditionsReviewInterfaceFromConfig(conditionsReviewConfig, conditionsReviewVersion, retryBackoff)
		if err != nil {
			return nil, err
		}
	}

	return newWithBackoff(subjectAccessReview, authorizedTTL, unauthorizedTTL, retryBackoff, decisionOnError, matcher, metrics, name, conditionsReviewer, builtinConditionsEvaluatorBuilder)
}

// newWithBackoff allows tests to skip the sleep.
func newWithBackoff(subjectAccessReview subjectAccessReviewer, authorizedTTL, unauthorizedTTL time.Duration, retryBackoff wait.Backoff, decisionOnError authorizer.Decision, matcher Matcher, am metrics.AuthorizerMetrics, name string, acr authorizationConditionsReviewer, builtinConditionsEvaluatorBuilder authorizer.BuiltinConditionsEvaluatorBuilder) (*WebhookAuthorizer, error) {
	// Only set the authorizationConditionsReviewer field if the feature gate is on.
	var usedAuthorizationConditionsReviewer authorizationConditionsReviewer
	if utilfeature.DefaultFeatureGate.Enabled(genericfeatures.ConditionalAuthorization) {
		usedAuthorizationConditionsReviewer = acr
	}
	return &WebhookAuthorizer{
		subjectAccessReview:               subjectAccessReview,
		authorizationConditionsReviewer:   usedAuthorizationConditionsReviewer,
		responseCache:                     cache.NewLRUExpireCache(8192),
		authorizedTTL:                     authorizedTTL,
		unauthorizedTTL:                   unauthorizedTTL,
		retryBackoff:                      retryBackoff,
		decisionOnError:                   decisionOnError,
		metrics:                           am,
		matcher:                           matcher,
		name:                              name,
		builtinConditionsEvaluatorBuilder: builtinConditionsEvaluatorBuilder,
	}, nil
}

// Authorize makes a REST request to the remote service describing the attempted action as a JSON
// serialized api.authorization.v1beta1.SubjectAccessReview object. An example request body is
// provided below.
//
//	{
//	  "apiVersion": "authorization.k8s.io/v1beta1",
//	  "kind": "SubjectAccessReview",
//	  "spec": {
//	    "resourceAttributes": {
//	      "namespace": "kittensandponies",
//	      "verb": "GET",
//	      "group": "group3",
//	      "resource": "pods"
//	    },
//	    "user": "jane",
//	    "group": [
//	      "group1",
//	      "group2"
//	    ]
//	  }
//	}
//
// The remote service is expected to fill the SubjectAccessReviewStatus field to either allow or
// disallow access. A permissive response would return:
//
//	{
//	  "apiVersion": "authorization.k8s.io/v1beta1",
//	  "kind": "SubjectAccessReview",
//	  "status": {
//	    "allowed": true
//	  }
//	}
//
// To disallow access, the remote service would return:
//
//	{
//	  "apiVersion": "authorization.k8s.io/v1beta1",
//	  "kind": "SubjectAccessReview",
//	  "status": {
//	    "allowed": false,
//	    "reason": "user does not have read access to the namespace"
//	  }
//	}
//
// TODO(mikedanese): We should eventually support failing closed when we
// encounter an error. We are failing open now to preserve backwards compatible
// behavior.
func (w *WebhookAuthorizer) Authorize(ctx context.Context, attr authorizer.Attributes) (decision authorizer.Decision, reason string, err error) {
	r := &authorizationv1.SubjectAccessReview{}
	if user := attr.GetUser(); user != nil {
		r.Spec = authorizationv1.SubjectAccessReviewSpec{
			User:   user.GetName(),
			UID:    user.GetUID(),
			Groups: user.GetGroups(),
			Extra:  convertToSARExtra(user.GetExtra()),
		}
	}

	if attr.IsResourceRequest() {
		r.Spec.ResourceAttributes = resourceAttributesFrom(attr)
	} else {
		r.Spec.NonResourceAttributes = &authorizationv1.NonResourceAttributes{
			Path: attr.GetPath(),
			Verb: attr.GetVerb(),
		}
	}
	// Process Match Conditions before calling the webhook
	matches, err := w.match(ctx, r)
	// If at least one matchCondition evaluates to an error (but none are FALSE):
	// If failurePolicy=Deny, then the webhook rejects the request
	// If failurePolicy=NoOpinion, then the error is ignored and the webhook is skipped
	if err != nil {
		return w.decisionOnError, "", err
	}
	// If at least one matchCondition successfully evaluates to FALSE,
	// then the webhook is skipped.
	if !matches {
		return authorizer.DecisionNoOpinion, "", nil
	}

	r.Status, err = w.sendSARWebhook(ctx, r, attr, false)
	if err != nil {
		return w.decisionOnError, "", err
	}

	switch {
	case r.Status.Denied && r.Status.Allowed:
		return authorizer.DecisionDeny, r.Status.Reason, fmt.Errorf("webhook subject access review returned both allow and deny response")
	// An explicit deny must win over an (unrequested) conditional decision, whose failure decision might only be NoOpinion.
	case r.Status.Denied:
		return authorizer.DecisionDeny, r.Status.Reason, nil
	case r.Status.ConditionalDecision != nil:
		// Parse the conditional decision so we know how to fail closed, reusing the existing code.
		gotDecision := apiserverauthorizationv1.ToAuthorizerConditionsAwareDecision(*r.Status.ConditionalDecision, w.conditionsAwareFailureDecision)
		return gotDecision.FailureDecision(), r.Status.Reason, fmt.Errorf("webhook subject access review returned unrequested conditional decision")
	case r.Status.Allowed:
		return authorizer.DecisionAllow, r.Status.Reason, nil
	default:
		return authorizer.DecisionNoOpinion, r.Status.Reason, nil
	}
}

func (w *WebhookAuthorizer) ConditionsAwareAuthorize(ctx context.Context, attr authorizer.Attributes) authorizer.ConditionsAwareDecision {
	r := &authorizationv1.SubjectAccessReview{}
	if user := attr.GetUser(); user != nil {
		r.Spec = authorizationv1.SubjectAccessReviewSpec{
			User:   user.GetName(),
			UID:    user.GetUID(),
			Groups: user.GetGroups(),
			Extra:  convertToSARExtra(user.GetExtra()),
		}
	}
	// Only advertise conditional decision support if the conditions can later be evaluated through EvaluateConditions;
	// otherwise every conditional response would just fail closed, while the webhook could have answered unconditionally.
	handlesConditional := w.authorizationConditionsReviewer != nil
	if handlesConditional {
		r.Spec.AuthorizationOptions = &authorizationv1.AuthorizationOptions{
			HandledDecisionTypes: authorizationv1.ConditionalAuthorizationDecisionTypesList(),
		}
	}

	if attr.IsResourceRequest() {
		r.Spec.ResourceAttributes = resourceAttributesFrom(attr)
	} else {
		r.Spec.NonResourceAttributes = &authorizationv1.NonResourceAttributes{
			Path: attr.GetPath(),
			Verb: attr.GetVerb(),
		}
	}

	// Process Match Conditions before calling the webhook
	matches, err := w.match(ctx, r)
	// If at least one matchCondition evaluates to an error (but none are FALSE):
	// If failurePolicy=Deny, then the webhook rejects the request
	// If failurePolicy=NoOpinion, then the error is ignored and the webhook is skipped
	if err != nil {
		return w.conditionsAwareFailureDecision(err)
	}
	// If at least one matchCondition successfully evaluates to FALSE,
	// then the webhook is skipped.
	if !matches {
		return authorizer.ConditionsAwareDecisionNoOpinion("", nil)
	}

	r.Status, err = w.sendSARWebhook(ctx, r, attr, handlesConditional)
	if err != nil {
		return w.conditionsAwareFailureDecision(err)
	}

	// Preserve the exact same error as in the Authorize codepath above; Validation also covers this case but formats the error differently
	if r.Status.Denied && r.Status.Allowed {
		return authorizer.ConditionsAwareDecisionDeny(r.Status.Reason, fmt.Errorf("webhook subject access review returned both allow and deny response"))
	}

	if errs := authorizationvalidation.CombinedValidateSubjectAccessReviewCreate(ctx, r); len(errs) > 0 {
		return w.conditionsAwareFailureDecision(errs.ToAggregate())
	}

	var evaluationErr error
	if len(r.Status.EvaluationError) != 0 {
		evaluationErr = errors.New(r.Status.EvaluationError)
	}

	switch {
	// ordered by least permissive first for safety. Validation above ensures the status is well-formed and mutually exclusive options are not set.
	case r.Status.Denied:
		return authorizer.ConditionsAwareDecisionDeny(r.Status.Reason, evaluationErr)
	case r.Status.ConditionalDecision != nil:
		return apiserverauthorizationv1.ToAuthorizerConditionsAwareDecision(*r.Status.ConditionalDecision, w.conditionsAwareFailureDecision)
	case r.Status.Allowed:
		return authorizer.ConditionsAwareDecisionAllow(r.Status.Reason, evaluationErr)
	default:
		return authorizer.ConditionsAwareDecisionNoOpinion(r.Status.Reason, evaluationErr)
	}
}

func (w *WebhookAuthorizer) conditionsAwareFailureDecision(err error) authorizer.ConditionsAwareDecision {
	if w.decisionOnError == authorizer.DecisionNoOpinion {
		return authorizer.ConditionsAwareDecisionNoOpinion("failed closed", err)
	}
	return authorizer.ConditionsAwareDecisionDeny("failed closed", err)
}

func (w *WebhookAuthorizer) sendSARWebhook(ctx context.Context, r *authorizationv1.SubjectAccessReview, attr authorizer.Attributes, handlesConditional bool) (authorizationv1.SubjectAccessReviewStatus, error) {
	// If all evaluated successfully and ALL matchConditions evaluate to TRUE,
	// then the webhook is called.
	key, err := json.Marshal(r.Spec)
	if err != nil {
		return authorizationv1.SubjectAccessReviewStatus{}, err
	}
	if entry, ok := w.responseCache.Get(string(key)); ok {
		return entry.(authorizationv1.SubjectAccessReviewStatus), nil
	} else {
		var result *authorizationv1.SubjectAccessReview
		var metricsResult string
		// WithExponentialBackoff will return SAR create error (sarErr) if any.
		if err := webhook.WithExponentialBackoff(ctx, w.retryBackoff, func() error {
			var sarErr error
			var statusCode int

			start := time.Now()
			result, statusCode, sarErr = w.subjectAccessReview.Create(ctx, r, metav1.CreateOptions{})
			latency := time.Since(start)

			switch {
			case sarErr == nil:
				metricsResult = "success"
			case ctx.Err() != nil:
				metricsResult = "canceled"
			case utilnet.IsTimeout(sarErr) || errors.Is(sarErr, context.DeadlineExceeded) || apierrors.IsTimeout(sarErr) || statusCode == http.StatusGatewayTimeout:
				metricsResult = "timeout"
			default:
				metricsResult = "error"
			}
			w.metrics.RecordWebhookEvaluation(ctx, w.name, metricsResult)
			w.metrics.RecordWebhookDuration(ctx, w.name, metricsResult, latency.Seconds())

			if statusCode != 0 {
				w.metrics.RecordRequestTotal(ctx, strconv.Itoa(statusCode))
				w.metrics.RecordRequestLatency(ctx, strconv.Itoa(statusCode), latency.Seconds())
				return sarErr
			}

			if sarErr != nil {
				w.metrics.RecordRequestTotal(ctx, "<error>")
				w.metrics.RecordRequestLatency(ctx, "<error>", latency.Seconds())
			}

			return sarErr
		}, webhook.DefaultShouldRetry); err != nil {
			klog.Errorf("Failed to make webhook authorizer request: %v", err)

			// we're returning NoOpinion, and the parent context has not timed out or been canceled
			if w.decisionOnError == authorizer.DecisionNoOpinion && ctx.Err() == nil {
				w.metrics.RecordWebhookFailOpen(ctx, w.name, metricsResult)
			}

			return authorizationv1.SubjectAccessReviewStatus{}, err
		}

		if shouldCache(attr) {
			if result.Status.Allowed || (handlesConditional && result.Status.ConditionalDecision != nil) {
				w.responseCache.Add(string(key), result.Status, w.authorizedTTL)
			} else {
				w.responseCache.Add(string(key), result.Status, w.unauthorizedTTL)
			}
		}
		return result.Status, nil
	}
}

// EvaluateConditions receives the decision that ConditionsAwareAuthorize authored, but first evaluates as many
// conditions as possible in-process. If not all conditions could be evaluated, the webhook receives the refined
// decision, where conditions that evaluated to false are removed. If all Deny conditions evaluated to false, the
// FailureDecision of the refined decision drops from Deny to NoOpinion, which is fine, as NoOpinion is then the
// worst possible outcome.
func (w *WebhookAuthorizer) EvaluateConditions(ctx context.Context, decisionToEvaluate authorizer.ConditionsAwareDecision, data authorizer.ConditionsData) (authorizer.Decision, string, error) {
	if decisionToEvaluate.IsUnconditional() {
		return decisionToEvaluate.FailureDecision(), "failed closed", fmt.Errorf("got unconditional decisionToEvaluate in EvaluateConditions")
	}

	// EvaluateConditions must be handed data to evaluate against. Without any
	// data there is nothing for the remote authorizer to condition on, and no
	// AdmissionRequest UID to correlate the response with. Fail closed.
	if data == nil {
		return decisionToEvaluate.FailureDecision(), "failed closed", fmt.Errorf("data must be non-nil in EvaluateConditions")
	}

	// Fail closed when evaluation is not supported
	if w.authorizationConditionsReviewer == nil {
		return decisionToEvaluate.FailureDecision(), "failed closed", fmt.Errorf("no authorization conditions review client configured for the webhook authorizer, cannot evaluate conditions")
	}

	decisionToEvaluate, unconditional := w.tryEvaluateUsingBuiltins(ctx, decisionToEvaluate, data)
	// If we were successful in evaluating the conditions in-process to an unconditional Allow/Deny/NoOpinion, return that
	if unconditional {
		return decisionToEvaluate.UnconditionalPartsOrError()
	}

	r := &authorizationv1alpha1.AuthorizationConditionsReview{
		Request: &authorizationv1alpha1.AuthorizationConditionsRequest{
			Decision: apiserverauthorizationv1.FromAuthorizerConditionsAwareDecision(decisionToEvaluate),
		},
	}

	// The webhook authorizer cannot convert objects to a versioned form, so they must already carry apiVersion and kind;
	// otherwise the webhook would receive objects it cannot interpret.
	for fieldName, obj := range map[string]runtime.Object{
		"object":    data.GetObject(),
		"oldObject": data.GetOldObject(),
	} {
		if obj == nil {
			continue
		}
		// Callers may hand over typed nil pointers (e.g. no old object on create)
		if v := reflect.ValueOf(obj); v.Kind() == reflect.Pointer && v.IsNil() {
			continue
		}
		if gvk := obj.GetObjectKind().GroupVersionKind(); len(gvk.Version) == 0 || len(gvk.Kind) == 0 {
			return decisionToEvaluate.FailureDecision(), "failed closed", fmt.Errorf("%s of type %T must have apiVersion and kind set to be sent to the webhook authorizer", fieldName, obj)
		}
	}

	evaluateRequestUUID := uuid.NewUUID()

	var serializedUserInfo authenticationv1.UserInfo
	if userInfo := data.GetUserInfo(); userInfo != nil {
		serializedUserInfo = authenticationv1.UserInfo{
			Username: userInfo.GetName(),
			Groups:   userInfo.GetGroups(),
			UID:      userInfo.GetUID(),
			Extra:    convertToAuthenticationExtra(userInfo.GetExtra()),
		}
	}
	r.Request.AdmissionRequest = &admissionv1.AdmissionRequest{
		UID:                evaluateRequestUUID,
		Kind:               metav1.GroupVersionKind(data.GetKind()),
		Resource:           metav1.GroupVersionResource(data.GetResource()),
		SubResource:        data.GetSubresource(),
		RequestKind:        new(metav1.GroupVersionKind(data.GetKind())),
		RequestResource:    new(metav1.GroupVersionResource(data.GetResource())),
		RequestSubResource: data.GetSubresource(),
		Name:               data.GetName(),
		Namespace:          data.GetNamespace(),
		Operation:          admissionv1.Operation(data.GetOperation()),
		UserInfo:           serializedUserInfo,
		Object: runtime.RawExtension{
			Object: data.GetObject(),
		},
		OldObject: runtime.RawExtension{
			Object: data.GetOldObject(),
		},
		DryRun: new(data.IsDryRun()),
		Options: runtime.RawExtension{
			Object: data.GetOperationOptions(),
		},
	}

	var result *authorizationv1alpha1.AuthorizationConditionsReview
	// WithExponentialBackoff will return SAR create error (sarErr) if any.
	if err := webhook.WithExponentialBackoff(ctx, w.retryBackoff, func() error {
		var acrErr error
		result, _, acrErr = w.authorizationConditionsReviewer.Create(ctx, r, metav1.CreateOptions{})
		// TODO(luxas): add metrics

		return acrErr
	}, webhook.DefaultShouldRetry); err != nil {
		klog.Errorf("Failed to make webhook authorizer condition evaluation request: %v", err)

		return decisionToEvaluate.FailureDecision(), "failed closed", err
	}

	if result.Response == nil {
		return decisionToEvaluate.FailureDecision(), "failed closed", field.Required(field.NewPath("response"), "must be set in AuthorizationConditionsReview responses")
	}

	if errs := authorizationvalidation.CombinedValidateAuthorizationConditionsReviewCreate(ctx, result); len(errs) > 0 {
		return decisionToEvaluate.FailureDecision(), "failed closed", errs.ToAggregate()
	}

	// Verify that the webhook authorizer set UID correctly for the request.
	if result.Response.UID != evaluateRequestUUID {
		return decisionToEvaluate.FailureDecision(), "failed closed", field.Invalid(field.NewPath("response", "uid"), result.Response.UID, fmt.Sprintf("mismatch, expected %q that was given in request.admissionRequest.uid", evaluateRequestUUID))
	}

	switch result.Response.Decision.Type {
	case authorizationv1.ConditionsAwareDecisionTypeDeny:
		if !decisionToEvaluate.PossibleDecisions().Has(authorizer.DecisionDeny) {
			return decisionToEvaluate.FailureDecision(), "failed closed", fmt.Errorf("webhook authorizer tried to return Deny from EvaluateConditions, but the possible outcomes were %v", sets.List(decisionToEvaluate.PossibleDecisions()))
		}
		return authorizer.DecisionDeny, apiserverauthorizationv1.UnconditionalReason(result.Response.Decision.Deny), apiserverauthorizationv1.UnconditionalEvaluationError(result.Response.Decision.Deny)
	case authorizationv1.ConditionsAwareDecisionTypeNoOpinion:
		if !decisionToEvaluate.PossibleDecisions().Has(authorizer.DecisionNoOpinion) {
			return decisionToEvaluate.FailureDecision(), "failed closed", fmt.Errorf("webhook authorizer tried to return NoOpinion from EvaluateConditions, but the possible outcomes were %v", sets.List(decisionToEvaluate.PossibleDecisions()))
		}
		return authorizer.DecisionNoOpinion, apiserverauthorizationv1.UnconditionalReason(result.Response.Decision.NoOpinion), apiserverauthorizationv1.UnconditionalEvaluationError(result.Response.Decision.NoOpinion)
	case authorizationv1.ConditionsAwareDecisionTypeAllow:
		if !decisionToEvaluate.PossibleDecisions().Has(authorizer.DecisionAllow) {
			return decisionToEvaluate.FailureDecision(), "failed closed", fmt.Errorf("webhook authorizer tried to return Allow from EvaluateConditions, but the possible outcomes were %v", sets.List(decisionToEvaluate.PossibleDecisions()))
		}
		return authorizer.DecisionAllow, apiserverauthorizationv1.UnconditionalReason(result.Response.Decision.Allow), apiserverauthorizationv1.UnconditionalEvaluationError(result.Response.Decision.Allow)
	default:
		return decisionToEvaluate.FailureDecision(), "failed closed", fmt.Errorf("unrecognized decisionToEvaluate type %q", result.Response.Decision.Type)
	}
}

func resourceAttributesFrom(attr authorizer.Attributes) *authorizationv1.ResourceAttributes {
	ret := &authorizationv1.ResourceAttributes{
		Namespace:   attr.GetNamespace(),
		Verb:        attr.GetVerb(),
		Group:       attr.GetAPIGroup(),
		Version:     attr.GetAPIVersion(),
		Resource:    attr.GetResource(),
		Subresource: attr.GetSubresource(),
		Name:        attr.GetName(),
	}

	// If we are able to get any requirements while parsing selectors, use them, even if there's an error.
	// This is because selectors only narrow, so if a subset of selector requirements are available, the request can be allowed.
	if selectorRequirements, _ := fieldSelectorToAuthorizationAPI(attr); len(selectorRequirements) > 0 {
		ret.FieldSelector = &authorizationv1.FieldSelectorAttributes{
			Requirements: selectorRequirements,
		}
	}

	if selectorRequirements, _ := labelSelectorToAuthorizationAPI(attr); len(selectorRequirements) > 0 {
		ret.LabelSelector = &authorizationv1.LabelSelectorAttributes{
			Requirements: selectorRequirements,
		}
	}

	return ret
}

func fieldSelectorToAuthorizationAPI(attr authorizer.Attributes) ([]metav1.FieldSelectorRequirement, error) {
	requirements, getFieldSelectorErr := attr.GetFieldSelector()
	if len(requirements) == 0 {
		return nil, getFieldSelectorErr
	}

	retRequirements := []metav1.FieldSelectorRequirement{}
	for _, requirement := range requirements {
		retRequirement := metav1.FieldSelectorRequirement{}
		switch {
		case requirement.Operator == selection.Equals || requirement.Operator == selection.DoubleEquals || requirement.Operator == selection.In:
			retRequirement.Operator = metav1.FieldSelectorOpIn
			retRequirement.Key = requirement.Field
			retRequirement.Values = []string{requirement.Value}
		case requirement.Operator == selection.NotEquals || requirement.Operator == selection.NotIn:
			retRequirement.Operator = metav1.FieldSelectorOpNotIn
			retRequirement.Key = requirement.Field
			retRequirement.Values = []string{requirement.Value}
		default:
			// ignore this particular requirement. since requirements are AND'd, it is safe to ignore unknown requirements
			// for authorization since the resulting check will only be as broad or broader than the intended.
			continue
		}
		retRequirements = append(retRequirements, retRequirement)
	}

	if len(retRequirements) == 0 {
		// this means that all requirements were dropped (likely due to unknown operators), so we are checking the broader
		// unrestricted action.
		return nil, getFieldSelectorErr
	}
	return retRequirements, getFieldSelectorErr
}

func labelSelectorToAuthorizationAPI(attr authorizer.Attributes) ([]metav1.LabelSelectorRequirement, error) {
	requirements, getLabelSelectorErr := attr.GetLabelSelector()
	if len(requirements) == 0 {
		return nil, getLabelSelectorErr
	}

	retRequirements := []metav1.LabelSelectorRequirement{}
	for _, requirement := range requirements {
		retRequirement := metav1.LabelSelectorRequirement{
			Key: requirement.Key(),
		}
		if values := requirement.ValuesUnsorted(); len(values) > 0 {
			retRequirement.Values = values
		}
		switch requirement.Operator() {
		case selection.Equals, selection.DoubleEquals, selection.In:
			retRequirement.Operator = metav1.LabelSelectorOpIn
		case selection.NotEquals, selection.NotIn:
			retRequirement.Operator = metav1.LabelSelectorOpNotIn
		case selection.Exists:
			retRequirement.Operator = metav1.LabelSelectorOpExists
		case selection.DoesNotExist:
			retRequirement.Operator = metav1.LabelSelectorOpDoesNotExist
		default:
			// ignore this particular requirement. since requirements are AND'd, it is safe to ignore unknown requirements
			// for authorization since the resulting check will only be as broad or broader than the intended.
			continue
		}
		retRequirements = append(retRequirements, retRequirement)
	}

	if len(retRequirements) == 0 {
		// this means that all requirements were dropped (likely due to unknown operators), so we are checking the broader
		// unrestricted action.
		return nil, getLabelSelectorErr
	}
	return retRequirements, getLabelSelectorErr
}

// TODO: need to finish the method to get the rules when using webhook mode
func (w *WebhookAuthorizer) RulesFor(ctx context.Context, user user.Info, namespace string) ([]authorizer.ResourceRuleInfo, []authorizer.NonResourceRuleInfo, bool, error) {
	var (
		resourceRules    []authorizer.ResourceRuleInfo
		nonResourceRules []authorizer.NonResourceRuleInfo
	)
	incomplete := true
	return resourceRules, nonResourceRules, incomplete, fmt.Errorf("webhook authorizer does not support user rule resolution")
}

// Match is used to evaluate the SubjectAccessReviewSpec against
// the authorizer's matchConditions in the form of cel expressions
// to return match or no match found, which then is used to
// determine if the webhook should be skipped.
func (w *WebhookAuthorizer) match(ctx context.Context, r *authorizationv1.SubjectAccessReview) (bool, error) {
	if w.matcher == nil {
		return true, nil
	}
	return w.matcher.Eval(ctx, r)
}

func convertToSARExtra(extra map[string][]string) map[string]authorizationv1.ExtraValue {
	if extra == nil {
		return nil
	}
	ret := map[string]authorizationv1.ExtraValue{}
	for k, v := range extra {
		ret[k] = authorizationv1.ExtraValue(v)
	}

	return ret
}

func convertToAuthenticationExtra(extra map[string][]string) map[string]authenticationv1.ExtraValue {
	if extra == nil {
		return nil
	}
	ret := map[string]authenticationv1.ExtraValue{}
	for k, v := range extra {
		ret[k] = authenticationv1.ExtraValue(v)
	}

	return ret
}

func authorizationConditionsReviewInterfaceFromConfig(config *rest.Config, version string, retryBackoff wait.Backoff) (*authorizationConditionsClientGW, error) {
	localScheme := runtime.NewScheme()
	if err := authorizationv1alpha1.AddToScheme(localScheme); err != nil {
		return nil, err
	}
	switch version {
	case authorizationv1alpha1.SchemeGroupVersion.Version:
		groupVersions := []schema.GroupVersion{authorizationv1alpha1.SchemeGroupVersion}
		if err := localScheme.SetVersionPriority(groupVersions...); err != nil {
			return nil, err
		}
		gw, err := webhook.NewGenericWebhook(localScheme, scheme.Codecs, config, groupVersions, retryBackoff)
		if err != nil {
			return nil, err
		}
		return &authorizationConditionsClientGW{gw.RestClient}, nil
	default:
		return nil, fmt.Errorf(
			"unsupported webhook conditions review version %q, supported versions are %v",
			version,
			[]string{authorizationv1alpha1.SchemeGroupVersion.Version},
		)
	}
}

// subjectAccessReviewInterfaceFromConfig builds a client from the specified kubeconfig file,
// and returns a SubjectAccessReviewInterface that uses that client. Note that the client submits SubjectAccessReview
// requests to the exact path specified in the kubeconfig file, so arbitrary non-API servers can be targeted.
func subjectAccessReviewInterfaceFromConfig(config *rest.Config, version string, retryBackoff wait.Backoff) (subjectAccessReviewer, error) {
	// client-go reads the entire response body into memory, so bound it here.
	config = rest.CopyConfig(config)
	config.Wrap(func(rt http.RoundTripper) http.RoundTripper {
		return &limitResponseRoundTripper{delegate: rt}
	})

	localScheme := runtime.NewScheme()
	if err := scheme.AddToScheme(localScheme); err != nil {
		return nil, err
	}

	switch version {
	case authorizationv1.SchemeGroupVersion.Version:
		groupVersions := []schema.GroupVersion{authorizationv1.SchemeGroupVersion}
		if err := localScheme.SetVersionPriority(groupVersions...); err != nil {
			return nil, err
		}
		gw, err := webhook.NewGenericWebhook(localScheme, scheme.Codecs, config, groupVersions, retryBackoff)
		if err != nil {
			return nil, err
		}
		return &subjectAccessReviewV1ClientGW{gw.RestClient}, nil

	case authorizationv1beta1.SchemeGroupVersion.Version:
		groupVersions := []schema.GroupVersion{authorizationv1beta1.SchemeGroupVersion}
		if err := localScheme.SetVersionPriority(groupVersions...); err != nil {
			return nil, err
		}
		gw, err := webhook.NewGenericWebhook(localScheme, scheme.Codecs, config, groupVersions, retryBackoff)
		if err != nil {
			return nil, err
		}
		return &subjectAccessReviewV1beta1ClientGW{gw.RestClient}, nil

	default:
		return nil, fmt.Errorf(
			"unsupported webhook authorizer version %q, supported versions are %v",
			version,
			[]string{
				authorizationv1.SchemeGroupVersion.Version,
				authorizationv1beta1.SchemeGroupVersion.Version,
			},
		)
	}
}

type subjectAccessReviewV1Client struct {
	client rest.Interface
}

func (t *subjectAccessReviewV1Client) Create(ctx context.Context, subjectAccessReview *authorizationv1.SubjectAccessReview, opts metav1.CreateOptions) (result *authorizationv1.SubjectAccessReview, statusCode int, err error) {
	result = &authorizationv1.SubjectAccessReview{}

	restResult := t.client.Post().
		Resource("subjectaccessreviews").
		VersionedParams(&opts, scheme.ParameterCodec).
		Body(subjectAccessReview).
		Do(ctx)

	restResult.StatusCode(&statusCode)
	err = restResult.Into(result)
	return
}

type authorizationConditionsReviewV1Alpha1Client struct {
	client rest.Interface
}

func (t *authorizationConditionsReviewV1Alpha1Client) Create(ctx context.Context, authorizationConditionsReview *authorizationv1alpha1.AuthorizationConditionsReview, opts metav1.CreateOptions) (result *authorizationv1alpha1.AuthorizationConditionsReview, statusCode int, err error) {
	result = &authorizationv1alpha1.AuthorizationConditionsReview{}

	restResult := t.client.Post().
		Resource("authorizationconditionsreviews").
		VersionedParams(&opts, scheme.ParameterCodec).
		Body(authorizationConditionsReview).
		Do(ctx)

	// TODO(luxas): Enforce a limited read here?
	restResult.StatusCode(&statusCode)
	err = restResult.Into(result)
	return
}

// authorizationConditionsClientGW used by the generic webhook, doesn't specify GVR.
type authorizationConditionsClientGW struct {
	client rest.Interface
}

func (t *authorizationConditionsClientGW) Create(ctx context.Context, authorizationConditionsReview *authorizationv1alpha1.AuthorizationConditionsReview, _ metav1.CreateOptions) (*authorizationv1alpha1.AuthorizationConditionsReview, int, error) {
	var statusCode int
	result := &authorizationv1alpha1.AuthorizationConditionsReview{}

	restResult := t.client.Post().Body(authorizationConditionsReview).Do(ctx)

	restResult.StatusCode(&statusCode)
	err := restResult.Into(result)

	return result, statusCode, err
}

// subjectAccessReviewV1ClientGW used by the generic webhook, doesn't specify GVR.
type subjectAccessReviewV1ClientGW struct {
	client rest.Interface
}

func (t *subjectAccessReviewV1ClientGW) Create(ctx context.Context, subjectAccessReview *authorizationv1.SubjectAccessReview, _ metav1.CreateOptions) (*authorizationv1.SubjectAccessReview, int, error) {
	var statusCode int
	result := &authorizationv1.SubjectAccessReview{}

	restResult := t.client.Post().Body(subjectAccessReview).Do(ctx)

	restResult.StatusCode(&statusCode)
	err := restResult.Into(result)

	return result, statusCode, err
}

// subjectAccessReviewV1beta1ClientGW used by the generic webhook, doesn't specify GVR.
type subjectAccessReviewV1beta1ClientGW struct {
	client rest.Interface
}

func (t *subjectAccessReviewV1beta1ClientGW) Create(ctx context.Context, subjectAccessReview *authorizationv1.SubjectAccessReview, _ metav1.CreateOptions) (*authorizationv1.SubjectAccessReview, int, error) {
	var statusCode int
	v1beta1Review := &authorizationv1beta1.SubjectAccessReview{Spec: v1SpecToV1beta1Spec(&subjectAccessReview.Spec)}
	v1beta1Result := &authorizationv1beta1.SubjectAccessReview{}

	restResult := t.client.Post().Body(v1beta1Review).Do(ctx)

	restResult.StatusCode(&statusCode)
	err := restResult.Into(v1beta1Result)
	if err == nil {
		subjectAccessReview.Status = v1beta1StatusToV1Status(&v1beta1Result.Status)
	}
	return subjectAccessReview, statusCode, err
}

// shouldCache determines whether it is safe to cache the given request attributes. If the
// requester-controlled attributes are too large, this may be a DoS attempt, so we skip the cache.
func shouldCache(attr authorizer.Attributes) bool {
	controlledAttrSize := int64(len(attr.GetNamespace())) +
		int64(len(attr.GetVerb())) +
		int64(len(attr.GetAPIGroup())) +
		int64(len(attr.GetAPIVersion())) +
		int64(len(attr.GetResource())) +
		int64(len(attr.GetSubresource())) +
		int64(len(attr.GetName())) +
		int64(len(attr.GetPath()))
	fieldRequirements, _ := attr.GetFieldSelector()
	for _, requirement := range fieldRequirements {
		controlledAttrSize += int64(len(requirement.Field))
		controlledAttrSize += int64(len(requirement.Value))
		controlledAttrSize += int64(len(requirement.Operator))
		if controlledAttrSize >= maxControlledAttrCacheSize {
			return false
		}
	}

	labelRequirements, _ := attr.GetLabelSelector()
	for _, requirement := range labelRequirements {
		controlledAttrSize += int64(len(requirement.Key()))
		controlledAttrSize += int64(len(requirement.Operator()))
		for value := range requirement.ValuesIter() {
			controlledAttrSize += int64(len(value))
		}
		if controlledAttrSize >= maxControlledAttrCacheSize {
			return false
		}
	}

	return controlledAttrSize < maxControlledAttrCacheSize
}

func v1beta1StatusToV1Status(in *authorizationv1beta1.SubjectAccessReviewStatus) authorizationv1.SubjectAccessReviewStatus {
	return authorizationv1.SubjectAccessReviewStatus{
		Allowed:         in.Allowed,
		Denied:          in.Denied,
		Reason:          in.Reason,
		EvaluationError: in.EvaluationError,
		// ConditionalDecision does not exist in v1beta1 in, thus left as nil
	}
}

func v1SpecToV1beta1Spec(in *authorizationv1.SubjectAccessReviewSpec) authorizationv1beta1.SubjectAccessReviewSpec {
	return authorizationv1beta1.SubjectAccessReviewSpec{
		ResourceAttributes:    v1ResourceAttributesToV1beta1ResourceAttributes(in.ResourceAttributes),
		NonResourceAttributes: v1NonResourceAttributesToV1beta1NonResourceAttributes(in.NonResourceAttributes),
		User:                  in.User,
		Groups:                in.Groups,
		Extra:                 v1ExtraToV1beta1Extra(in.Extra),
		UID:                   in.UID,
		// AuthorizationOptions are unrepresentable in v1beta1, treated as {HandledDecisionTypes: [Allow, Deny, NoOpinion]} in terms of the new API.
		// Even if in.AuthorizationOptions would support a superset of [Allow, Deny, NoOpinion], the fact that we send the webhook to a v1beta1 client
		// automatically "downgrades" us to the always-supported unconditional-responses-only mode.
		// Covered by TestConditionsAwareAuthorize_V1beta1Downgrade.
	}
}

func v1ResourceAttributesToV1beta1ResourceAttributes(in *authorizationv1.ResourceAttributes) *authorizationv1beta1.ResourceAttributes {
	if in == nil {
		return nil
	}
	return &authorizationv1beta1.ResourceAttributes{
		Namespace:     in.Namespace,
		Verb:          in.Verb,
		Group:         in.Group,
		Version:       in.Version,
		Resource:      in.Resource,
		Subresource:   in.Subresource,
		Name:          in.Name,
		FieldSelector: in.FieldSelector,
		LabelSelector: in.LabelSelector,
	}
}

func v1NonResourceAttributesToV1beta1NonResourceAttributes(in *authorizationv1.NonResourceAttributes) *authorizationv1beta1.NonResourceAttributes {
	if in == nil {
		return nil
	}
	return &authorizationv1beta1.NonResourceAttributes{
		Path: in.Path,
		Verb: in.Verb,
	}
}

func v1ExtraToV1beta1Extra(in map[string]authorizationv1.ExtraValue) map[string]authorizationv1beta1.ExtraValue {
	if in == nil {
		return nil
	}
	ret := make(map[string]authorizationv1beta1.ExtraValue, len(in))
	for k, v := range in {
		ret[k] = authorizationv1beta1.ExtraValue(v)
	}
	return ret
}

// tryEvaluateUsingBuiltins evaluates as much as possible of the conditional decision in-process using builtinConditionsEvaluatorBuilder.
// If the decision cannot be fully evaluated to unconditional (bool=true), a possibly refined decision and false is returned, to be evaluated by the webhook.
func (w *WebhookAuthorizer) tryEvaluateUsingBuiltins(ctx context.Context, unevaluatedDecision authorizer.ConditionsAwareDecision, data authorizer.ConditionsData) (authorizer.ConditionsAwareDecision, bool) {
	if w.builtinConditionsEvaluatorBuilder == nil {
		return unevaluatedDecision, false // no simplification possible, perform webhook
	}
	// Skip building the evaluator (e.g. namespace lookup and CEL activation setup) when it cannot make progress.
	if !authorizer.CouldBenefitFromBuiltinEvaluation(unevaluatedDecision, w.builtinConditionsEvaluatorBuilder.Recognizes) {
		return unevaluatedDecision, false
	}

	builtinConditionsEvaluator, err := w.builtinConditionsEvaluatorBuilder.EvaluatorForData(ctx, data)
	if err != nil {
		// TODO(luxas): Add metrics for how many times this error occurred, should be zero.
		klog.Warningf("unexpected error from builtinConditionsEvaluatorBuilder.EvaluatorForData: %v", err)
		return unevaluatedDecision, false // no simplification possible, perform webhook
	}

	evaluatedDecision := authorizer.PartiallyEvaluateConditionsAwareDecision(ctx, unevaluatedDecision, data, func(ctx context.Context, cond authorizer.Condition, data authorizer.ConditionsData) authorizer.ConditionEvaluationResult {
		res := builtinConditionsEvaluator.EvaluateCondition(ctx, cond)
		// Builtin evaluation could fail e.g. due to version skew, when the authorizer e.g. uses a newer CEL environment with a function/variable
		// that the builtin CEL evaluator wouldn't recognize. In that case, builtin evaluation would fail, even though evaluation would succeed
		// if the webhook to the authorizer is performed. Thus, defer to the authorizer for webhook evaluation in case of any builtin errors.
		if res.IsError() {
			return authorizer.ConditionsEvaluationResultUnevaluatable()
		}
		return res // True/False/Unevaluatable
	})
	return evaluatedDecision, evaluatedDecision.IsUnconditional()
}
