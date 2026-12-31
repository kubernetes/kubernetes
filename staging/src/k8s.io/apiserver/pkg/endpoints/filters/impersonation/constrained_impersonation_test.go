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

package impersonation

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"hash/fnv"
	"io"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	authenticationv1 "k8s.io/api/authentication/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/serializer"
	auditinternal "k8s.io/apiserver/pkg/apis/audit"
	"k8s.io/apiserver/pkg/audit/policy"
	"k8s.io/apiserver/pkg/authentication/authenticator"
	"k8s.io/apiserver/pkg/authentication/serviceaccount"
	"k8s.io/apiserver/pkg/authentication/user"
	"k8s.io/apiserver/pkg/authorization/authorizer"
	"k8s.io/apiserver/pkg/endpoints/filters"
	"k8s.io/apiserver/pkg/endpoints/request"
	"k8s.io/client-go/transport"
)

type constrainedImpersonationTest struct {
	t testing.TB

	constrainedImpersonationHandler *constrainedImpersonationHandler
	authzChecks                     []authzCheck
	echoCalled                      bool
	auditEvents                     []*auditinternal.Event

	attemptMode          string
	attemptDecision      string
	authorizationMetrics map[string]int // "mode/decision" -> count

	// only used for parallelHandler
	lock sync.Mutex
}

type authzCheck struct {
	attributes authorizer.AttributesRecord
	decision   authorizer.Decision
}

func (c *constrainedImpersonationTest) ProcessEvents(evs ...*auditinternal.Event) bool {
	for _, e := range evs {
		c.auditEvents = append(c.auditEvents, e.DeepCopy()) // event is mutated in place so capture its current state
	}
	return true
}

func (c *constrainedImpersonationTest) Authorize(ctx context.Context, a authorizer.Attributes) (decision authorizer.Decision, reason string, err error) {
	u := a.GetUser()

	defer func() {
		c.lock.Lock()
		c.authzChecks = append(c.authzChecks, authzCheck{
			attributes: comparableAttributes(a),
			decision:   decision,
		})
		c.lock.Unlock()
	}()

	if u.GetName() == "sa-impersonater" && a.GetVerb() == "impersonate:serviceaccount" && a.GetResource() == "serviceaccounts" {
		return authorizer.DecisionAllow, "", nil
	}

	if u.GetName() == "system:serviceaccount:default:node" && a.GetVerb() == "impersonate:arbitrary-node" && a.GetResource() == "nodes" {
		return authorizer.DecisionAllow, "", nil
	}

	if u.GetName() == "node-impersonater" && a.GetVerb() == "impersonate:arbitrary-node" && a.GetResource() == "nodes" {
		return authorizer.DecisionAllow, "", nil
	}

	if len(u.GetGroups()) > 0 && u.GetGroups()[0] == "associate-node-impersonater" && a.GetVerb() == "impersonate:associated-node" && a.GetResource() == "nodes" {
		return authorizer.DecisionAllow, "", nil
	}

	if u.GetName() == "user-impersonater" && a.GetVerb() == "impersonate:user-info" && a.GetResource() == "users" {
		return authorizer.DecisionAllow, "", nil
	}

	if u.GetName() == "user-impersonater" && a.GetVerb() == "impersonate:user-info" && a.GetResource() == "uids" {
		return authorizer.DecisionAllow, "", nil
	}

	if len(u.GetGroups()) > 0 && u.GetGroups()[0] == "group-impersonater" && a.GetVerb() == "impersonate:user-info" && a.GetResource() == "groups" {
		return authorizer.DecisionAllow, "", nil
	}

	if len(u.GetGroups()) > 0 && u.GetGroups()[0] == "extra-setter-scopes" && a.GetVerb() == "impersonate:user-info" && a.GetResource() == "userextras" && a.GetSubresource() == "pandas.io/scopes" {
		return authorizer.DecisionAllow, "", nil
	}

	if u.GetName() == "legacy-impersonater" && a.GetVerb() == "impersonate" {
		return authorizer.DecisionAllow, "", nil
	}

	if u.GetName() != "legacy-impersonator" &&
		strings.HasPrefix(a.GetVerb(), "impersonate-on:") &&
		(strings.HasSuffix(a.GetVerb(), "list") || strings.HasSuffix(a.GetVerb(), "get")) {
		return authorizer.DecisionAllow, "", nil
	}

	// many-groups-impersonater: can impersonate users and any groups via wildcard
	if u.GetName() == "many-groups-impersonater" && a.GetVerb() == "impersonate:user-info" && a.GetResource() == "users" {
		return authorizer.DecisionAllow, "", nil
	}
	if u.GetName() == "many-groups-impersonater" && a.GetVerb() == "impersonate:user-info" && a.GetResource() == "groups" && a.GetName() == "*" {
		return authorizer.DecisionAllow, "", nil
	}

	// many-extras-impersonater: can impersonate users and any extras via wildcard
	if u.GetName() == "many-extras-impersonater" && a.GetVerb() == "impersonate:user-info" && a.GetResource() == "users" {
		return authorizer.DecisionAllow, "", nil
	}
	if u.GetName() == "many-extras-impersonater" && a.GetVerb() == "impersonate:user-info" && a.GetResource() == "userextras" && a.GetSubresource() == "*" && a.GetName() == "*" {
		return authorizer.DecisionAllow, "", nil
	}

	// mixed-impersonater: can impersonate users, specific groups, and specific extras (but NOT via wildcards)
	if u.GetName() == "mixed-impersonater" && a.GetVerb() == "impersonate:user-info" && a.GetResource() == "users" {
		return authorizer.DecisionAllow, "", nil
	}
	// Allow specific group names, but NOT wildcard
	if u.GetName() == "mixed-impersonater" && a.GetVerb() == "impersonate:user-info" && a.GetResource() == "groups" && a.GetName() != "*" {
		return authorizer.DecisionAllow, "", nil
	}
	// Allow specific extras for tags.io/env, but NOT wildcard
	if u.GetName() == "mixed-impersonater" && a.GetVerb() == "impersonate:user-info" && a.GetResource() == "userextras" &&
		a.GetSubresource() == "tags.io/env" && a.GetName() != "*" {
		return authorizer.DecisionAllow, "", nil
	}

	return authorizer.DecisionNoOpinion, "deny by default", nil
}

func (c *constrainedImpersonationTest) echoUserInfoHandler() http.HandlerFunc {
	return func(w http.ResponseWriter, req *http.Request) {
		c.lock.Lock()
		c.echoCalled = true
		c.lock.Unlock()

		u, ok := request.UserFrom(req.Context())
		if !ok {
			c.t.Fatal("user not found in request")
		}

		_ = json.NewEncoder(w).Encode(comparableUser(u))

		if _, ok := req.Header[authenticationv1.ImpersonateUserHeader]; ok {
			c.t.Fatal("user header still present")
		}
		if _, ok := req.Header[authenticationv1.ImpersonateUIDHeader]; ok {
			c.t.Fatal("uid header still present")
		}
		if _, ok := req.Header[authenticationv1.ImpersonateGroupHeader]; ok {
			c.t.Fatal("group header still present")
		}
		for key := range req.Header {
			if strings.HasPrefix(key, authenticationv1.ImpersonateUserExtraHeaderPrefix) {
				c.t.Fatalf("extra header still present: %v", key)
			}
		}
	}
}

func (c *constrainedImpersonationTest) authenticationHandler(handler http.Handler) http.Handler {
	return filters.WithAuthentication(handler, authenticator.RequestFunc(func(req *http.Request) (*authenticator.Response, bool, error) {
		userData := req.Header.Get(testUserHeader)
		if len(userData) == 0 {
			c.t.Fatal("missing user header")
		}
		var u user.DefaultInfo
		if err := json.Unmarshal([]byte(userData), &u); err != nil {
			c.t.Fatal(err)
		}
		return &authenticator.Response{User: &u}, true, nil
	}), nil, nil, nil)
}

func (c *constrainedImpersonationTest) requestInfoHandler(handler http.Handler) http.Handler {
	return filters.WithRequestInfo(handler, requestInfoFunc(func(req *http.Request) (*request.RequestInfo, error) {
		requestInfoData := req.Header.Get(testRequestInfoHeader)
		if len(requestInfoData) == 0 {
			c.t.Fatal("missing request info header")
		}
		var r request.RequestInfo
		if err := json.Unmarshal([]byte(requestInfoData), &r); err != nil {
			c.t.Fatal(err)
		}
		return &r, nil
	}))
}

type requestInfoFunc func(*http.Request) (*request.RequestInfo, error)

func (f requestInfoFunc) NewRequestInfo(req *http.Request) (*request.RequestInfo, error) {
	return f(req)
}

const (
	testUserHeader        = "insecure-test-user-json"
	testRequestInfoHeader = "insecure-test-request-info-json"
)

func (c *constrainedImpersonationTest) handler() http.Handler {
	s := runtime.NewScheme()
	metav1.AddToGroupVersion(s, metav1.SchemeGroupVersion)
	addImpersonation := WithConstrainedImpersonation(c.echoUserInfoHandler(), c, serializer.NewCodecFactory(s))
	c.constrainedImpersonationHandler = addImpersonation.(*constrainedImpersonationHandler)

	recordAttempt := c.constrainedImpersonationHandler.recordAttempt
	c.constrainedImpersonationHandler.recordAttempt = func(ctx context.Context, mode, decision string, duration time.Duration) {
		c.attemptMode = mode
		c.attemptDecision = decision
		recordAttempt(ctx, mode, decision, duration)
	}
	c.constrainedImpersonationHandler.metricsAuthorizer.recordAuthorizationCall = func(mode, decision string, _ time.Duration) {
		if c.authorizationMetrics == nil {
			c.authorizationMetrics = map[string]int{}
		}
		c.authorizationMetrics[mode+"/"+decision]++
	}

	fakeRuleEvaluator := policy.NewFakePolicyRuleEvaluator(auditinternal.LevelRequestResponse, nil)

	// follow the same handler chain order as DefaultBuildHandlerChain
	addAudit := filters.WithAudit(addImpersonation, c, fakeRuleEvaluator, nil)
	addAuthentication := c.authenticationHandler(addAudit)
	addLatencyTrackers := filters.WithLatencyTrackers(addAuthentication)
	addRequestInfo := c.requestInfoHandler(addLatencyTrackers)
	// set received timestamp >500ms in the past so audit annotations are emitted
	addReceivedTimestamp := http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		req = req.WithContext(request.WithReceivedTimestamp(req.Context(), time.Now().Add(-time.Hour)))
		addRequestInfo.ServeHTTP(w, req)
	})
	addAuditInit := filters.WithAuditInit(addReceivedTimestamp)
	return addAuditInit
}

func (c *constrainedImpersonationTest) parallelHandler() http.Handler {
	s := runtime.NewScheme()
	metav1.AddToGroupVersion(s, metav1.SchemeGroupVersion)
	addImpersonation := WithConstrainedImpersonation(c.echoUserInfoHandler(), c, serializer.NewCodecFactory(s))
	c.constrainedImpersonationHandler = addImpersonation.(*constrainedImpersonationHandler)

	c.constrainedImpersonationHandler.recordAttempt = func(ctx context.Context, mode, decision string, _ time.Duration) {}
	c.constrainedImpersonationHandler.metricsAuthorizer.recordAuthorizationCall = func(mode, decision string, _ time.Duration) {}

	addAuthentication := c.authenticationHandler(addImpersonation)
	addRequestInfo := c.requestInfoHandler(addAuthentication)
	return addRequestInfo
}

type testRoundTripper struct {
	user        *user.DefaultInfo
	requestInfo *request.RequestInfo
	delegate    http.RoundTripper
}

func (t *testRoundTripper) RoundTrip(r *http.Request) (*http.Response, error) {
	userData, err := json.Marshal(t.user)
	if err != nil {
		return nil, err
	}
	requestInfoData, err := json.Marshal(t.requestInfo)
	if err != nil {
		return nil, err
	}
	r.Header.Set(testUserHeader, string(userData))
	r.Header.Set(testRequestInfoHeader, string(requestInfoData))
	return t.delegate.RoundTrip(r)
}

func (c *constrainedImpersonationTest) assertAttributes(r testRequest) {
	authzChecks := c.authzChecks
	c.authzChecks = nil

	require.Len(c.t, authzChecks, len(r.expectedAuthzChecks))

	// normally all authorization checks are done against the requestor
	// but in some cases such as associated-node, we check against a slightly different user
	expectedAttributesUser := r.expectedAttributesUser
	if expectedAttributesUser == nil {
		expectedAttributesUser = r.requestor
	}

	for i := range len(r.expectedAuthzChecks) {
		expectedAttributes := withUser(r.expectedAuthzChecks[i].attributes, expectedAttributesUser)
		require.Equal(c.t, expectedAttributes, authzChecks[i].attributes, "authz check %d: attributes mismatch", i)
		require.Equal(c.t, r.expectedAuthzChecks[i].decision, authzChecks[i].decision, "authz check %d: decision mismatch", i)
	}
}

func comparableAttributes(attributes authorizer.Attributes) authorizer.AttributesRecord {
	fs, errFS := attributes.GetFieldSelector()
	ls, errLS := attributes.GetLabelSelector()
	return authorizer.AttributesRecord{
		User:                      comparableUser(attributes.GetUser()),
		Verb:                      attributes.GetVerb(),
		Namespace:                 attributes.GetNamespace(),
		APIGroup:                  attributes.GetAPIGroup(),
		APIVersion:                attributes.GetAPIVersion(),
		Resource:                  attributes.GetResource(),
		Subresource:               attributes.GetSubresource(),
		Name:                      attributes.GetName(),
		ResourceRequest:           attributes.IsResourceRequest(),
		Path:                      attributes.GetPath(),
		FieldSelectorRequirements: fs,
		FieldSelectorParsingErr:   errFS,
		LabelSelectorRequirements: ls,
		LabelSelectorParsingErr:   errLS,
	}
}

func comparableAuditUser(u *authenticationv1.UserInfo) *user.DefaultInfo {
	if u == nil {
		return nil
	}
	var extra map[string][]string
	if len(u.Extra) > 0 {
		extra = make(map[string][]string, len(u.Extra))
		for k, v := range u.Extra {
			extra[k] = v
		}
	}
	return &user.DefaultInfo{
		Name:   u.Username,
		UID:    u.UID,
		Groups: u.Groups,
		Extra:  extra,
	}
}

func comparableUser(u user.Info) *user.DefaultInfo {
	return &user.DefaultInfo{
		Name:   u.GetName(),
		UID:    u.GetUID(),
		Groups: u.GetGroups(),
		Extra:  u.GetExtra(),
	}
}

func (c *constrainedImpersonationTest) assertEchoCalled(expectedCalled bool) {
	called := c.echoCalled
	c.echoCalled = false
	require.Equal(c.t, expectedCalled, called)
}

func (c *constrainedImpersonationTest) assertMetrics(r testRequest) {
	c.t.Helper()

	attemptMode := c.attemptMode
	attemptDecision := c.attemptDecision
	authorizationMetrics := c.authorizationMetrics
	c.attemptMode = ""
	c.attemptDecision = ""
	c.authorizationMetrics = nil

	require.Equal(c.t, r.expectedAttemptMode, attemptMode, "unexpected attempt mode")
	require.Equal(c.t, r.expectedAttemptDecision, attemptDecision, "unexpected attempt decision")
	require.Equal(c.t, r.expectedAuthorizationMetrics, authorizationMetrics, "unexpected authorization metrics")
}

func (c *constrainedImpersonationTest) assertAuditEvents(r testRequest) {
	c.t.Helper()

	events := c.auditEvents
	c.auditEvents = nil

	require.Len(c.t, events, 2)

	requestReceived := events[0]
	responseComplete := events[1]

	require.Empty(c.t, requestReceived.Annotations["apiserver.latency.k8s.io/impersonation"])
	require.Regexp(c.t, "^[0-9.]+[µnm]s$", responseComplete.Annotations["apiserver.latency.k8s.io/impersonation"])

	require.Nil(c.t, requestReceived.ImpersonatedUser)
	require.Equal(c.t, r.expectedImpersonatedUser, comparableAuditUser(responseComplete.ImpersonatedUser))

	require.Nil(c.t, requestReceived.ResponseStatus)
	require.Equal(c.t, r.expectedMessage, responseComplete.ResponseStatus.Message)

	require.Nil(c.t, requestReceived.AuthenticationMetadata)
	var expectedAuthenticationMetadata *auditinternal.AuthenticationMetadata
	if r.expectedCode == http.StatusOK && r.expectedAttemptMode != "legacy" {
		expectedAuthenticationMetadata = &auditinternal.AuthenticationMetadata{
			ImpersonationConstraint: "impersonate:" + r.expectedAttemptMode,
		}
	}
	require.Equal(c.t, expectedAuthenticationMetadata, responseComplete.AuthenticationMetadata)
}

func (c *constrainedImpersonationTest) assertCache(r testRequest) {
	rr := require.New(c.t)

	tracker := c.constrainedImpersonationHandler.tracker
	idxCacheInternals := tracker.idxCache.cache

	if r.expectedCache == nil {
		rr.Zero(idxCacheInternals.Len())
		for _, mode := range tracker.modes {
			outer, inner := mode.cachesForTests()
			rr.Zero(outer.cache.Len())
			rr.Zero(inner.cache.Len())
		}
		return
	}

	rr.Equal(len(r.expectedCache.modeIdx), idxCacheInternals.Len())
	for username, expectedVerb := range r.expectedCache.modeIdx {
		modeIdx, ok := idxCacheInternals.Get(usernameHash(username))
		rr.True(ok)
		actualVerb := tracker.modes[modeIdx.(int)].verbForTests()
		rr.Equal(expectedVerb, actualVerb)
	}

	for _, mode := range tracker.modes {
		verb := mode.verbForTests()
		outer, inner := mode.cachesForTests()
		expectedMode, ok := r.expectedCache.modes[verb]
		if !ok {
			rr.Zero(outer.cache.Len())
			rr.Zero(inner.cache.Len())
			continue
		}
		rr.Equal(len(expectedMode.outer), outer.cache.Len())
		for expectedKey, expectedUser := range expectedMode.outer {
			c.checkCacheEntry(outer, expectedKey.wantedUser, expectedKey.attributes, expectedKey.rawKey, expectedUser, verb)
		}

		rr.Equal(len(expectedMode.inner), inner.cache.Len())
		for expectedKey, expectedUser := range expectedMode.inner {
			c.checkCacheEntry(inner, expectedKey.wantedUser, authorizer.AttributesRecord{User: expectedKey.requestor}, expectedKey.rawKey, expectedUser, verb)
		}
	}
}

func usernameHash(username string) string {
	hash := fnvSum128a([]byte(username))
	return fmt.Sprintf("%x", hash)
}

func fnvSum128a(data []byte) []byte {
	h := fnv.New128a()
	h.Write(data)
	var sum [16]byte
	return h.Sum(sum[:0])
}

func (c *constrainedImpersonationTest) checkCacheEntry(cache *impersonationCache, wantedUser *user.DefaultInfo, attributes authorizer.Attributes, rawKey string, expectedUser *user.DefaultInfo, expectedVerb string) {
	rr := require.New(c.t)
	keyString, err := buildKey(wantedUser, attributes)
	rr.NoError(err)
	val, ok := cache.cache.Get(keyString)
	rr.True(ok)
	impersonatedUser := val.(*impersonatedUserInfo)
	rr.Equal(expectedVerb, impersonatedUser.constraint)
	rr.Equal(expectedUser, impersonatedUser.user)
	rr.Equal(keyHash(rawKey)+"/"+attributes.GetUser().GetName(), keyString, "hash of %q does not match", rawKey)
}

func keyHash(rawKey string) string {
	hash := sha256.Sum256([]byte(rawKey))
	return fmt.Sprintf("%x", hash[:])
}

func withConstrainedImpersonationAttributes(a authorizer.AttributesRecord, mode string) authorizer.AttributesRecord {
	a.Verb = "impersonate:" + mode
	a.APIGroup = "authentication.k8s.io"
	a.APIVersion = "v1"
	a.ResourceRequest = true
	return a
}

func withImpersonateOnAttributes(requestInfo *request.RequestInfo, mode string) authorizer.AttributesRecord {
	a := requestInfoToAttributes(requestInfo)
	a.Verb = "impersonate-on:" + mode + ":" + a.Verb
	return a
}

func requestInfoToAttributes(requestInfo *request.RequestInfo) authorizer.AttributesRecord {
	requestCtx := request.WithRequestInfo(context.Background(), requestInfo)
	attrs, err := filters.GetAuthorizerAttributes(requestCtx)
	if err != nil {
		panic(err)
	}
	return *(attrs.(*authorizer.AttributesRecord))
}

func withLegacyImpersonateAttributes(a authorizer.AttributesRecord) authorizer.AttributesRecord {
	a.Verb = "impersonate"
	a.APIVersion = "v1"
	a.ResourceRequest = true
	return a
}

func withUser(a authorizer.AttributesRecord, u *user.DefaultInfo) authorizer.AttributesRecord {
	a.User = u
	return a
}

func expectAuthzCheck(attributes authorizer.AttributesRecord, decision authorizer.Decision) authzCheck {
	return authzCheck{
		attributes: attributes,
		decision:   decision,
	}
}

func expectAllow(attributes authorizer.AttributesRecord) authzCheck {
	return expectAuthzCheck(attributes, authorizer.DecisionAllow)
}

func expectDeny(attributes authorizer.AttributesRecord) authzCheck {
	return expectAuthzCheck(attributes, authorizer.DecisionNoOpinion)
}

func outerCacheKey(wantedUser, requestor *user.DefaultInfo, req *request.RequestInfo, rawKey string) outerKey {
	attributes := withUser(requestInfoToAttributes(req), requestor)
	return outerKey{
		wantedUser: wantedUser,
		attributes: &attributes, // use a *authorizer.AttributesRecord so that it can be used in a map key
		rawKey:     rawKey,
	}
}

type expectedCache struct {
	modeIdx map[string]string            // username -> mode verb
	modes   map[string]expectedModeCache // mode verb -> cache
}

type expectedModeCache struct {
	outer map[outerKey]*user.DefaultInfo
	inner map[innerKey]*user.DefaultInfo
}

type outerKey struct {
	wantedUser *user.DefaultInfo
	attributes *authorizer.AttributesRecord
	rawKey     string
}

type innerKey struct {
	wantedUser, requestor *user.DefaultInfo
	rawKey                string
}

type testRequest struct {
	request          *request.RequestInfo
	requestor        *user.DefaultInfo
	impersonatedUser *user.DefaultInfo

	expectedImpersonatedUser *user.DefaultInfo
	expectedMessage          string

	expectedAttributesUser *user.DefaultInfo // nil means use requestor
	expectedAuthzChecks    []authzCheck
	expectedCache          *expectedCache
	expectedCode           int

	expectedAttemptMode          string
	expectedAttemptDecision      string
	expectedAuthorizationMetrics map[string]int
}

func associatedNodeTestCase() []testRequest {
	getSecretRequest := &request.RequestInfo{
		IsResourceRequest: true,
		Verb:              "get",
		APIVersion:        "v1",
		Resource:          "secrets",
		Name:              "foo",
		Namespace:         "bar",
	}
	getPodRequest := &request.RequestInfo{
		IsResourceRequest: true,
		Verb:              "get",
		APIVersion:        "v1",
		Resource:          "pods",
		Name:              "foo",
		Namespace:         "bar",
	}
	saDefaultOnNode1 := &user.DefaultInfo{
		Name:   "system:serviceaccount:default:default",
		Groups: []string{"associate-node-impersonater"},
		Extra: map[string][]string{
			serviceaccount.PodNameKey:  {"pod1"},
			serviceaccount.PodUIDKey:   {"pod1-uid"},
			serviceaccount.NodeNameKey: {"node1"},
		},
	}
	saDefaultOnNode2 := &user.DefaultInfo{
		Name:   "system:serviceaccount:default:default",
		Groups: []string{"associate-node-impersonater"},
		Extra: map[string][]string{
			serviceaccount.PodNameKey:  {"pod2"},
			serviceaccount.PodUIDKey:   {"pod2-uid"},
			serviceaccount.NodeNameKey: {"node2"},
		},
	}
	saDefaultOnAnyNode := &user.DefaultInfo{
		Name:   "system:serviceaccount:default:default",
		Groups: []string{"associate-node-impersonater"},
		Extra: map[string][]string{
			"authentication.kubernetes.io/associated-node-keys": {
				"authentication.kubernetes.io/node-name",
				"authentication.kubernetes.io/pod-name",
				"authentication.kubernetes.io/pod-uid",
			},
		},
	}
	node1FullUserInfo := &user.DefaultInfo{
		Name:   "system:node:node1",
		Groups: []string{user.NodesGroup, "system:authenticated"},
	}
	node2FullUserInfo := &user.DefaultInfo{
		Name:   "system:node:node2",
		Groups: []string{user.NodesGroup, "system:authenticated"},
	}
	cacheWithOnlyNode1Data := &expectedCache{
		modeIdx: map[string]string{
			"system:serviceaccount:default:default": "impersonate:associated-node",
		},
		modes: map[string]expectedModeCache{
			"impersonate:associated-node": {
				outer: map[outerKey]*user.DefaultInfo{
					outerCacheKey(&user.DefaultInfo{Name: "system:node:*"}, saDefaultOnAnyNode, getSecretRequest,
						"\x00\x00\x00\x1d\x00\x00\x00\rsystem:node:*\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x01\x08\x00\x00\x00%system:serviceaccount:default:default\x00\x00\x00\x00\x00\x00\x00\x1f\x00\x00\x00\x1bassociate-node-impersonater\x00\x00\x00\xb4\x00\x00\x001authentication.kubernetes.io/associated-node-keys\x00\x00\x00{\x00\x00\x00&authentication.kubernetes.io/node-name\x00\x00\x00%authentication.kubernetes.io/pod-name\x00\x00\x00$authentication.kubernetes.io/pod-uid\x00\x00\x004\x00\x00\x00\x03get\x01\x00\x00\x00\x03bar\x00\x00\x00\asecrets\x00\x00\x00\x00\x00\x00\x00\x03foo\x00\x00\x00\x00\x00\x00\x00\x02v1\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
					): node1FullUserInfo,
				},
				inner: map[innerKey]*user.DefaultInfo{
					{
						wantedUser: &user.DefaultInfo{Name: "system:node:*"},
						requestor:  saDefaultOnAnyNode,
						rawKey:     "\x00\x00\x00\x1d\x00\x00\x00\rsystem:node:*\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x01\x08\x00\x00\x00%system:serviceaccount:default:default\x00\x00\x00\x00\x00\x00\x00\x1f\x00\x00\x00\x1bassociate-node-impersonater\x00\x00\x00\xb4\x00\x00\x001authentication.kubernetes.io/associated-node-keys\x00\x00\x00{\x00\x00\x00&authentication.kubernetes.io/node-name\x00\x00\x00%authentication.kubernetes.io/pod-name\x00\x00\x00$authentication.kubernetes.io/pod-uid\x00\x00\x00\"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
					}: node1FullUserInfo,
				},
			},
		},
	}
	cacheWithMultipleRequests := &expectedCache{
		modeIdx: cacheWithOnlyNode1Data.modeIdx,
		modes: map[string]expectedModeCache{
			"impersonate:associated-node": {
				outer: map[outerKey]*user.DefaultInfo{
					outerCacheKey(&user.DefaultInfo{Name: "system:node:*"}, saDefaultOnAnyNode, getSecretRequest,
						"\x00\x00\x00\x1d\x00\x00\x00\rsystem:node:*\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x01\x08\x00\x00\x00%system:serviceaccount:default:default\x00\x00\x00\x00\x00\x00\x00\x1f\x00\x00\x00\x1bassociate-node-impersonater\x00\x00\x00\xb4\x00\x00\x001authentication.kubernetes.io/associated-node-keys\x00\x00\x00{\x00\x00\x00&authentication.kubernetes.io/node-name\x00\x00\x00%authentication.kubernetes.io/pod-name\x00\x00\x00$authentication.kubernetes.io/pod-uid\x00\x00\x004\x00\x00\x00\x03get\x01\x00\x00\x00\x03bar\x00\x00\x00\asecrets\x00\x00\x00\x00\x00\x00\x00\x03foo\x00\x00\x00\x00\x00\x00\x00\x02v1\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
					): node1FullUserInfo,
					// even though this request was made on node2, since the inner cache matched it returned a value for node1
					outerCacheKey(&user.DefaultInfo{Name: "system:node:*"}, saDefaultOnAnyNode, getPodRequest,
						"\x00\x00\x00\x1d\x00\x00\x00\rsystem:node:*\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x01\x08\x00\x00\x00%system:serviceaccount:default:default\x00\x00\x00\x00\x00\x00\x00\x1f\x00\x00\x00\x1bassociate-node-impersonater\x00\x00\x00\xb4\x00\x00\x001authentication.kubernetes.io/associated-node-keys\x00\x00\x00{\x00\x00\x00&authentication.kubernetes.io/node-name\x00\x00\x00%authentication.kubernetes.io/pod-name\x00\x00\x00$authentication.kubernetes.io/pod-uid\x00\x00\x001\x00\x00\x00\x03get\x01\x00\x00\x00\x03bar\x00\x00\x00\x04pods\x00\x00\x00\x00\x00\x00\x00\x03foo\x00\x00\x00\x00\x00\x00\x00\x02v1\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
					): node1FullUserInfo,
				},
				inner: cacheWithOnlyNode1Data.modes["impersonate:associated-node"].inner,
			},
		},
	}
	return []testRequest{
		{
			request:                  getSecretRequest,
			requestor:                saDefaultOnNode1,
			impersonatedUser:         &user.DefaultInfo{Name: "system:node:node1"}, // node matches
			expectedImpersonatedUser: node1FullUserInfo,
			expectedAttributesUser:   saDefaultOnAnyNode,
			expectedAuthzChecks: []authzCheck{
				expectAllow(withImpersonateOnAttributes(getSecretRequest, "associated-node")),
				expectAllow(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "nodes", Name: "*"}, "associated-node")),
			},
			expectedCache:           cacheWithOnlyNode1Data,
			expectedCode:            http.StatusOK,
			expectedAttemptMode:     "associated-node",
			expectedAttemptDecision: "allowed",
			expectedAuthorizationMetrics: map[string]int{
				"associated-node/allowed": 2, // impersonate-on + impersonate:associated-node
			},
		},
		{
			request:                      getSecretRequest,
			requestor:                    saDefaultOnNode2,
			impersonatedUser:             &user.DefaultInfo{Name: "system:node:node2"}, // node matches
			expectedImpersonatedUser:     node2FullUserInfo,
			expectedAttributesUser:       saDefaultOnAnyNode,
			expectedAuthzChecks:          nil, // no authz checks for the second request
			expectedCache:                cacheWithOnlyNode1Data,
			expectedCode:                 http.StatusOK,
			expectedAttemptMode:          "associated-node",
			expectedAttemptDecision:      "allowed",
			expectedAuthorizationMetrics: nil, // full cache hit
		},
		{
			request:                getSecretRequest,
			requestor:              saDefaultOnNode2,
			impersonatedUser:       &user.DefaultInfo{Name: "system:node:node1"}, // node does not match
			expectedMessage:        `nodes.authentication.k8s.io "node1" is forbidden: User "system:serviceaccount:default:default" cannot impersonate:arbitrary-node resource "nodes" in API group "authentication.k8s.io" at the cluster scope: deny by default`,
			expectedAttributesUser: nil,
			expectedAuthzChecks: []authzCheck{
				expectAllow(withImpersonateOnAttributes(getSecretRequest, "arbitrary-node")),
				expectDeny(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "nodes", Name: "node1"}, "arbitrary-node")),
				expectDeny(withLegacyImpersonateAttributes(authorizer.AttributesRecord{Resource: "users", Name: "system:node:node1"})),
			},
			expectedCache:           cacheWithOnlyNode1Data,
			expectedCode:            http.StatusForbidden,
			expectedAttemptMode:     "",
			expectedAttemptDecision: "denied",
			expectedAuthorizationMetrics: map[string]int{
				"arbitrary-node/allowed": 1, // impersonate-on:arbitrary-node:get
				"arbitrary-node/denied":  1, // impersonate:arbitrary-node nodes
				"legacy/denied":          1, // impersonate users
			},
		},
		{
			request:                  getPodRequest,
			requestor:                saDefaultOnNode2,
			impersonatedUser:         &user.DefaultInfo{Name: "system:node:node2"}, // node matches
			expectedImpersonatedUser: node2FullUserInfo,
			expectedAttributesUser:   saDefaultOnAnyNode,
			expectedAuthzChecks: []authzCheck{
				expectAllow(withImpersonateOnAttributes(getPodRequest, "associated-node")), // one authz check because different request info
			},
			expectedCache:           cacheWithMultipleRequests,
			expectedCode:            http.StatusOK,
			expectedAttemptMode:     "associated-node",
			expectedAttemptDecision: "allowed",
			expectedAuthorizationMetrics: map[string]int{
				"associated-node/allowed": 1, // impersonate-on only (inner cache hit)
			},
		},
		{
			request:                      getPodRequest,
			requestor:                    saDefaultOnNode1,
			impersonatedUser:             &user.DefaultInfo{Name: "system:node:node1"}, // node matches
			expectedImpersonatedUser:     node1FullUserInfo,
			expectedAttributesUser:       nil,
			expectedAuthzChecks:          nil, // no authz checks for pod request via node1
			expectedCache:                cacheWithMultipleRequests,
			expectedCode:                 http.StatusOK,
			expectedAttemptMode:          "associated-node",
			expectedAttemptDecision:      "allowed",
			expectedAuthorizationMetrics: nil, // full cache hit
		},
	}
}

func TestRequesterAssociatedWithRequestedNodeUsernameRequiresPodBinding(t *testing.T) {
	testCases := []struct {
		name      string
		requestor user.Info
		expected  bool
	}{
		{
			name: "pod-bound service account",
			requestor: &user.DefaultInfo{
				Name: "system:serviceaccount:default:agent",
				Extra: map[string][]string{
					serviceaccount.PodNameKey:  {"agent-node1"},
					serviceaccount.PodUIDKey:   {"pod-uid"},
					serviceaccount.NodeNameKey: {"node1"},
					serviceaccount.NodeUIDKey:  {"node-uid"},
					user.CredentialIDKey:       {"JTI=credential-id"},
				},
			},
			expected: true,
		},
		{
			name: "direct Node-bound service account",
			requestor: &user.DefaultInfo{
				Name: "system:serviceaccount:default:agent",
				Extra: map[string][]string{
					serviceaccount.NodeNameKey: {"node1"},
					serviceaccount.NodeUIDKey:  {"node-uid"},
					user.CredentialIDKey:       {"JTI=credential-id"},
				},
			},
			expected: false,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			if actual := requesterAssociatedWithRequestedNodeUsername(tc.requestor, "system:node:node1"); actual != tc.expected {
				t.Errorf("expected %t, got %t", tc.expected, actual)
			}
		})
	}
}

type impersonationTestCase struct {
	name     string
	requests []testRequest
}

func constrainedImpersonationTestCases() []impersonationTestCase {
	getPodRequest := &request.RequestInfo{
		IsResourceRequest: true,
		Verb:              "get",
		APIVersion:        "v1",
		Resource:          "pods",
		Name:              "foo",
		Namespace:         "bar",
	}

	getAnotherPodRequest := &request.RequestInfo{
		IsResourceRequest: true,
		Verb:              "get",
		APIVersion:        "v1",
		Resource:          "pods",
		Name:              "foo1",
		Namespace:         "bar1",
	}

	createPodRequest := &request.RequestInfo{
		IsResourceRequest: true,
		Verb:              "create",
		APIVersion:        "v1",
		Resource:          "pods",
		Name:              "foo",
		Namespace:         "bar",
	}

	getDeploymentRequest := &request.RequestInfo{
		IsResourceRequest: true,
		Verb:              "get",
		APIVersion:        "v1",
		APIGroup:          "apps",
		Resource:          "deployments",
		Name:              "foo",
		Namespace:         "bar",
	}

	anyone := &user.DefaultInfo{Name: "anyone"}
	anyoneAuthenticated := &user.DefaultInfo{Name: "anyone", Groups: []string{"system:authenticated"}}
	saUser := &user.DefaultInfo{Name: "system:serviceaccount:default:default"}
	saUserAuthenticated := &user.DefaultInfo{
		Name:   "system:serviceaccount:default:default",
		Groups: []string{"system:serviceaccounts", "system:serviceaccounts:default", "system:authenticated"}}
	nodeUser := &user.DefaultInfo{Name: "system:node:node1"}
	nodeUserAuthenticated := &user.DefaultInfo{
		Name:   "system:node:node1",
		Groups: []string{user.NodesGroup, "system:authenticated"},
	}

	userImpersonator := &user.DefaultInfo{Name: "user-impersonater"}
	saImpersonator := &user.DefaultInfo{Name: "sa-impersonater"}
	nodeImpersonator := &user.DefaultInfo{Name: "node-impersonater"}

	testCases := []impersonationTestCase{
		{
			name: "impersonating-error",
			requests: []testRequest{
				{
					request:          getPodRequest,
					requestor:        &user.DefaultInfo{Name: "tester"},
					impersonatedUser: anyone,
					expectedAuthzChecks: []authzCheck{
						expectAllow(withImpersonateOnAttributes(getPodRequest, "user-info")),
						expectDeny(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "users", Name: "anyone"}, "user-info")),
						expectDeny(withLegacyImpersonateAttributes(authorizer.AttributesRecord{Resource: "users", Name: "anyone"})),
					},
					expectedCache:           nil,
					expectedCode:            http.StatusForbidden,
					expectedMessage:         `users.authentication.k8s.io "anyone" is forbidden: User "tester" cannot impersonate:user-info resource "users" in API group "authentication.k8s.io" at the cluster scope: deny by default`,
					expectedAttemptMode:     "",
					expectedAttemptDecision: "denied",
					expectedAuthorizationMetrics: map[string]int{
						"user-info/allowed": 1, // impersonate-on:user-info:get
						"user-info/denied":  1, // impersonate:user-info users
						"legacy/denied":     1, // impersonate users
					},
				},
			},
		},
		{
			name: "impersonating-user-get-allowed-create-disallowed",
			requests: []testRequest{
				{
					request:                  getPodRequest,
					requestor:                userImpersonator,
					impersonatedUser:         anyone,
					expectedImpersonatedUser: anyoneAuthenticated,
					expectedAuthzChecks: []authzCheck{
						expectAllow(withImpersonateOnAttributes(getPodRequest, "user-info")),
						expectAllow(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "users", Name: "anyone"}, "user-info")),
					},
					expectedCache: &expectedCache{
						modeIdx: map[string]string{
							userImpersonator.Name: "impersonate:user-info",
						},
						modes: map[string]expectedModeCache{
							"impersonate:user-info": {
								outer: map[outerKey]*user.DefaultInfo{
									outerCacheKey(anyone, userImpersonator, getPodRequest,
										"\x00\x00\x00\x16\x00\x00\x00\x06anyone\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00!\x00\x00\x00\x11user-impersonater\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x001\x00\x00\x00\x03get\x01\x00\x00\x00\x03bar\x00\x00\x00\x04pods\x00\x00\x00\x00\x00\x00\x00\x03foo\x00\x00\x00\x00\x00\x00\x00\x02v1\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
									): anyoneAuthenticated,
								},
								inner: map[innerKey]*user.DefaultInfo{
									{
										wantedUser: anyone,
										requestor:  userImpersonator,
										rawKey:     "\x00\x00\x00\x16\x00\x00\x00\x06anyone\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00!\x00\x00\x00\x11user-impersonater\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
									}: anyoneAuthenticated,
								},
							},
						},
					},
					expectedCode:            http.StatusOK,
					expectedAttemptMode:     "user-info",
					expectedAttemptDecision: "allowed",
					expectedAuthorizationMetrics: map[string]int{
						"user-info/allowed": 2, // impersonate-on + impersonate:user-info
					},
				},
				{
					request:                  getAnotherPodRequest,
					requestor:                userImpersonator,
					impersonatedUser:         anyone,
					expectedImpersonatedUser: anyoneAuthenticated,
					expectedAuthzChecks: []authzCheck{
						expectAllow(withImpersonateOnAttributes(getAnotherPodRequest, "user-info")),
					},
					expectedCache: &expectedCache{
						modeIdx: map[string]string{
							userImpersonator.Name: "impersonate:user-info",
						},
						modes: map[string]expectedModeCache{
							"impersonate:user-info": {
								outer: map[outerKey]*user.DefaultInfo{
									outerCacheKey(anyone, userImpersonator, getPodRequest,
										"\x00\x00\x00\x16\x00\x00\x00\x06anyone\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00!\x00\x00\x00\x11user-impersonater\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x001\x00\x00\x00\x03get\x01\x00\x00\x00\x03bar\x00\x00\x00\x04pods\x00\x00\x00\x00\x00\x00\x00\x03foo\x00\x00\x00\x00\x00\x00\x00\x02v1\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
									): anyoneAuthenticated,
									outerCacheKey(anyone, userImpersonator, getAnotherPodRequest,
										"\x00\x00\x00\x16\x00\x00\x00\x06anyone\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00!\x00\x00\x00\x11user-impersonater\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x003\x00\x00\x00\x03get\x01\x00\x00\x00\x04bar1\x00\x00\x00\x04pods\x00\x00\x00\x00\x00\x00\x00\x04foo1\x00\x00\x00\x00\x00\x00\x00\x02v1\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
									): anyoneAuthenticated,
								},
								inner: map[innerKey]*user.DefaultInfo{
									{
										wantedUser: anyone,
										requestor:  userImpersonator,
										rawKey:     "\x00\x00\x00\x16\x00\x00\x00\x06anyone\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00!\x00\x00\x00\x11user-impersonater\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
									}: anyoneAuthenticated,
								},
							},
						},
					},
					expectedCode:            http.StatusOK,
					expectedAttemptMode:     "user-info",
					expectedAttemptDecision: "allowed",
					expectedAuthorizationMetrics: map[string]int{
						"user-info/allowed": 1, // impersonate-on (inner cache hit skips impersonate:user-info)
					},
				},
				{
					request:          createPodRequest,
					requestor:        userImpersonator,
					impersonatedUser: anyone,
					expectedAuthzChecks: []authzCheck{
						expectDeny(withImpersonateOnAttributes(createPodRequest, "user-info")),
						expectDeny(withLegacyImpersonateAttributes(authorizer.AttributesRecord{Resource: "users", Name: "anyone"})),
					},
					expectedCache: &expectedCache{
						modeIdx: map[string]string{
							userImpersonator.Name: "impersonate:user-info",
						},
						modes: map[string]expectedModeCache{
							"impersonate:user-info": {
								outer: map[outerKey]*user.DefaultInfo{
									outerCacheKey(anyone, userImpersonator, getPodRequest,
										"\x00\x00\x00\x16\x00\x00\x00\x06anyone\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00!\x00\x00\x00\x11user-impersonater\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x001\x00\x00\x00\x03get\x01\x00\x00\x00\x03bar\x00\x00\x00\x04pods\x00\x00\x00\x00\x00\x00\x00\x03foo\x00\x00\x00\x00\x00\x00\x00\x02v1\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
									): anyoneAuthenticated,
									outerCacheKey(anyone, userImpersonator, getAnotherPodRequest,
										"\x00\x00\x00\x16\x00\x00\x00\x06anyone\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00!\x00\x00\x00\x11user-impersonater\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x003\x00\x00\x00\x03get\x01\x00\x00\x00\x04bar1\x00\x00\x00\x04pods\x00\x00\x00\x00\x00\x00\x00\x04foo1\x00\x00\x00\x00\x00\x00\x00\x02v1\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
									): anyoneAuthenticated,
								},
								inner: map[innerKey]*user.DefaultInfo{
									{
										wantedUser: anyone,
										requestor:  userImpersonator,
										rawKey:     "\x00\x00\x00\x16\x00\x00\x00\x06anyone\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00!\x00\x00\x00\x11user-impersonater\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
									}: anyoneAuthenticated,
								},
							},
						},
					},
					expectedCode:            http.StatusForbidden,
					expectedMessage:         `pods "foo" is forbidden: User "user-impersonater" cannot impersonate-on:user-info:create resource "pods" in API group "" in the namespace "bar": deny by default`,
					expectedAttemptMode:     "",
					expectedAttemptDecision: "denied",
					expectedAuthorizationMetrics: map[string]int{
						"user-info/denied": 1, // impersonate-on:user-info:create
						"legacy/denied":    1, // impersonate users
					},
				},
			},
		},
		{
			name: "impersonating-sa-allowed",
			requests: []testRequest{
				{
					request:                  getPodRequest,
					requestor:                saImpersonator,
					impersonatedUser:         saUser,
					expectedImpersonatedUser: saUserAuthenticated,
					expectedAuthzChecks: []authzCheck{
						expectAllow(withImpersonateOnAttributes(getPodRequest, "serviceaccount")),
						expectAllow(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "serviceaccounts", Namespace: "default", Name: "default"}, "serviceaccount")),
					},
					expectedCache: &expectedCache{
						modeIdx: map[string]string{
							saImpersonator.Name: "impersonate:serviceaccount",
						},
						modes: map[string]expectedModeCache{
							"impersonate:serviceaccount": {
								outer: map[outerKey]*user.DefaultInfo{
									outerCacheKey(saUser, saImpersonator, getPodRequest,
										"\x00\x00\x005\x00\x00\x00%system:serviceaccount:default:default\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x1f\x00\x00\x00\x0fsa-impersonater\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x001\x00\x00\x00\x03get\x01\x00\x00\x00\x03bar\x00\x00\x00\x04pods\x00\x00\x00\x00\x00\x00\x00\x03foo\x00\x00\x00\x00\x00\x00\x00\x02v1\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
									): saUserAuthenticated,
								},
								inner: map[innerKey]*user.DefaultInfo{
									{
										wantedUser: saUser,
										requestor:  saImpersonator,
										rawKey:     "\x00\x00\x005\x00\x00\x00%system:serviceaccount:default:default\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x1f\x00\x00\x00\x0fsa-impersonater\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
									}: saUserAuthenticated,
								},
							},
						},
					},
					expectedCode:            http.StatusOK,
					expectedAttemptMode:     "serviceaccount",
					expectedAttemptDecision: "allowed",
					expectedAuthorizationMetrics: map[string]int{
						"serviceaccount/allowed": 2, // impersonate-on + impersonate:serviceaccount
					},
				},
			},
		},
		{
			name: "impersonating-node-not-allowed",
			requests: []testRequest{
				{
					request:          getPodRequest,
					requestor:        saImpersonator,
					impersonatedUser: nodeUser,
					expectedAuthzChecks: []authzCheck{
						expectAllow(withImpersonateOnAttributes(getPodRequest, "arbitrary-node")),
						expectDeny(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "nodes", Name: "node1"}, "arbitrary-node")),
						expectDeny(withLegacyImpersonateAttributes(authorizer.AttributesRecord{Resource: "users", Name: "system:node:node1"})),
					},
					expectedCache:           nil,
					expectedCode:            http.StatusForbidden,
					expectedMessage:         `nodes.authentication.k8s.io "node1" is forbidden: User "sa-impersonater" cannot impersonate:arbitrary-node resource "nodes" in API group "authentication.k8s.io" at the cluster scope: deny by default`,
					expectedAttemptMode:     "",
					expectedAttemptDecision: "denied",
					expectedAuthorizationMetrics: map[string]int{
						"arbitrary-node/allowed": 1, // impersonate-on:arbitrary-node:get
						"arbitrary-node/denied":  1, // impersonate:arbitrary-node nodes
						"legacy/denied":          1, // impersonate users
					},
				},
			},
		},
		{
			name: "impersonating-node-not-allowed-action",
			requests: []testRequest{
				{
					request:          createPodRequest,
					requestor:        nodeImpersonator,
					impersonatedUser: nodeUser,
					expectedAuthzChecks: []authzCheck{
						expectDeny(withImpersonateOnAttributes(createPodRequest, "arbitrary-node")),
						expectDeny(withLegacyImpersonateAttributes(authorizer.AttributesRecord{Resource: "users", Name: "system:node:node1"})),
					},
					expectedCache:           nil,
					expectedCode:            http.StatusForbidden,
					expectedMessage:         `pods "foo" is forbidden: User "node-impersonater" cannot impersonate-on:arbitrary-node:create resource "pods" in API group "" in the namespace "bar": deny by default`,
					expectedAttemptMode:     "",
					expectedAttemptDecision: "denied",
					expectedAuthorizationMetrics: map[string]int{
						"arbitrary-node/denied": 1, // impersonate-on:arbitrary-node:create
						"legacy/denied":         1, // impersonate users
					},
				},
			},
		},
		{
			name: "impersonating-node-allowed",
			requests: []testRequest{
				{
					request:                  getPodRequest,
					requestor:                nodeImpersonator,
					impersonatedUser:         nodeUser,
					expectedImpersonatedUser: nodeUserAuthenticated,
					expectedAuthzChecks: []authzCheck{
						expectAllow(withImpersonateOnAttributes(getPodRequest, "arbitrary-node")),
						expectAllow(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "nodes", Name: "node1"}, "arbitrary-node")),
					},
					expectedCache: &expectedCache{
						modeIdx: map[string]string{
							nodeImpersonator.Name: "impersonate:arbitrary-node",
						},
						modes: map[string]expectedModeCache{
							"impersonate:arbitrary-node": {
								outer: map[outerKey]*user.DefaultInfo{
									outerCacheKey(nodeUser, nodeImpersonator, getPodRequest,
										"\x00\x00\x00!\x00\x00\x00\x11system:node:node1\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00!\x00\x00\x00\x11node-impersonater\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x001\x00\x00\x00\x03get\x01\x00\x00\x00\x03bar\x00\x00\x00\x04pods\x00\x00\x00\x00\x00\x00\x00\x03foo\x00\x00\x00\x00\x00\x00\x00\x02v1\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
									): nodeUserAuthenticated,
								},
								inner: map[innerKey]*user.DefaultInfo{
									{
										wantedUser: nodeUser,
										requestor:  nodeImpersonator,
										rawKey:     "\x00\x00\x00!\x00\x00\x00\x11system:node:node1\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00!\x00\x00\x00\x11node-impersonater\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
									}: nodeUserAuthenticated,
								},
							},
						},
					},
					expectedCode:            http.StatusOK,
					expectedAttemptMode:     "arbitrary-node",
					expectedAttemptDecision: "allowed",
					expectedAuthorizationMetrics: map[string]int{
						"arbitrary-node/allowed": 2, // impersonate-on + impersonate:arbitrary-node
					},
				},
			},
		},
		{
			name: "disallowed-userextra-3",
			requests: []testRequest{
				{
					request: getPodRequest,
					requestor: &user.DefaultInfo{
						Name:   "user-impersonater",
						Groups: []string{"group-impersonater"},
					},
					impersonatedUser: &user.DefaultInfo{
						Name:   "system:admin",
						Groups: []string{"extra-setter-scopes"},
						Extra:  map[string][]string{"pandas.io/scopes": {"scope-a", "scope-b"}},
					},
					expectedAuthzChecks: []authzCheck{
						expectAllow(withImpersonateOnAttributes(getPodRequest, "user-info")),
						expectAllow(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "users", Name: "system:admin"}, "user-info")),
						expectAllow(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "groups", Name: "extra-setter-scopes"}, "user-info")),
						expectDeny(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "userextras", Subresource: "pandas.io/scopes", Name: "scope-a"}, "user-info")),
						expectDeny(withLegacyImpersonateAttributes(authorizer.AttributesRecord{Resource: "users", Name: "system:admin"})),
					},
					expectedCache:           nil,
					expectedCode:            http.StatusForbidden,
					expectedMessage:         `userextras.authentication.k8s.io "scope-a" is forbidden: User "user-impersonater" cannot impersonate:user-info resource "userextras/pandas.io/scopes" in API group "authentication.k8s.io" at the cluster scope: deny by default`,
					expectedAttemptMode:     "",
					expectedAttemptDecision: "denied",
					expectedAuthorizationMetrics: map[string]int{
						"user-info/allowed": 3, // impersonate-on:get + users + groups
						"user-info/denied":  1, // userextras scope-a
						"legacy/denied":     1, // impersonate users
					},
				},
			},
		},
		{
			name: "allowed-userextras",
			requests: []testRequest{
				{
					request: getPodRequest,
					requestor: &user.DefaultInfo{
						Name:   "user-impersonater",
						Groups: []string{"extra-setter-scopes"},
					},
					impersonatedUser: &user.DefaultInfo{
						Name:  "system:admin",
						Extra: map[string][]string{"pandas.io/scopes": {"scope-a", "scope-b", "5", "4", "3", "2", "1"}},
					},
					expectedImpersonatedUser: &user.DefaultInfo{
						Name:   "system:admin",
						Groups: []string{"system:authenticated"},
						Extra:  map[string][]string{"pandas.io/scopes": {"scope-a", "scope-b", "5", "4", "3", "2", "1"}},
					},
					expectedAuthzChecks: []authzCheck{
						expectAllow(withImpersonateOnAttributes(getPodRequest, "user-info")),
						expectAllow(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "users", Name: "system:admin"}, "user-info")),
						expectDeny(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "userextras", Subresource: "*", Name: "*"}, "user-info")),
						expectAllow(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "userextras", Subresource: "pandas.io/scopes", Name: "scope-a"}, "user-info")),
						expectAllow(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "userextras", Subresource: "pandas.io/scopes", Name: "scope-b"}, "user-info")),
						expectAllow(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "userextras", Subresource: "pandas.io/scopes", Name: "5"}, "user-info")),
						expectAllow(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "userextras", Subresource: "pandas.io/scopes", Name: "4"}, "user-info")),
						expectAllow(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "userextras", Subresource: "pandas.io/scopes", Name: "3"}, "user-info")),
						expectAllow(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "userextras", Subresource: "pandas.io/scopes", Name: "2"}, "user-info")),
						expectAllow(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "userextras", Subresource: "pandas.io/scopes", Name: "1"}, "user-info")),
					},
					expectedCache: &expectedCache{
						modeIdx: map[string]string{
							userImpersonator.Name: "impersonate:user-info",
						},
						modes: map[string]expectedModeCache{
							"impersonate:user-info": {
								outer: map[outerKey]*user.DefaultInfo{
									outerCacheKey(
										&user.DefaultInfo{
											Name:  "system:admin",
											Extra: map[string][]string{"pandas.io/scopes": {"scope-a", "scope-b", "5", "4", "3", "2", "1"}},
										},
										&user.DefaultInfo{
											Name:   "user-impersonater",
											Groups: []string{"extra-setter-scopes"},
										},
										getPodRequest, "\x00\x00\x00c\x00\x00\x00\fsystem:admin\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00G\x00\x00\x00\x10pandas.io/scopes\x00\x00\x00/\x00\x00\x00\ascope-a\x00\x00\x00\ascope-b\x00\x00\x00\x015\x00\x00\x00\x014\x00\x00\x00\x013\x00\x00\x00\x012\x00\x00\x00\x011\x00\x00\x008\x00\x00\x00\x11user-impersonater\x00\x00\x00\x00\x00\x00\x00\x17\x00\x00\x00\x13extra-setter-scopes\x00\x00\x00\x00\x00\x00\x001\x00\x00\x00\x03get\x01\x00\x00\x00\x03bar\x00\x00\x00\x04pods\x00\x00\x00\x00\x00\x00\x00\x03foo\x00\x00\x00\x00\x00\x00\x00\x02v1\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"): {
										Name:   "system:admin",
										Groups: []string{"system:authenticated"},
										Extra:  map[string][]string{"pandas.io/scopes": {"scope-a", "scope-b", "5", "4", "3", "2", "1"}},
									},
								},
								inner: map[innerKey]*user.DefaultInfo{
									{
										wantedUser: &user.DefaultInfo{
											Name:  "system:admin",
											Extra: map[string][]string{"pandas.io/scopes": {"scope-a", "scope-b", "5", "4", "3", "2", "1"}},
										},
										requestor: &user.DefaultInfo{
											Name:   "user-impersonater",
											Groups: []string{"extra-setter-scopes"},
										},
										rawKey: "\x00\x00\x00c\x00\x00\x00\fsystem:admin\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00G\x00\x00\x00\x10pandas.io/scopes\x00\x00\x00/\x00\x00\x00\ascope-a\x00\x00\x00\ascope-b\x00\x00\x00\x015\x00\x00\x00\x014\x00\x00\x00\x013\x00\x00\x00\x012\x00\x00\x00\x011\x00\x00\x008\x00\x00\x00\x11user-impersonater\x00\x00\x00\x00\x00\x00\x00\x17\x00\x00\x00\x13extra-setter-scopes\x00\x00\x00\x00\x00\x00\x00\"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
									}: {
										Name:   "system:admin",
										Groups: []string{"system:authenticated"},
										Extra:  map[string][]string{"pandas.io/scopes": {"scope-a", "scope-b", "5", "4", "3", "2", "1"}},
									},
								},
							},
						},
					},
					expectedCode:            http.StatusOK,
					expectedAttemptMode:     "user-info",
					expectedAttemptDecision: "allowed",
					expectedAuthorizationMetrics: map[string]int{
						"user-info/allowed": 9, // impersonate-on:get + users + 7 individual extra values
						"user-info/denied":  1, // wildcard userextras check
					},
				},
			},
		},
		{
			name:     "allowed-associate-node",
			requests: associatedNodeTestCase(),
		},
		{
			name: "disallowed-associate-node-without-sa",
			requests: []testRequest{
				{
					request: getPodRequest,
					requestor: &user.DefaultInfo{
						Name:   "user-impersonater",
						Groups: []string{"associate-node-impersonater"},
						Extra: map[string][]string{
							serviceaccount.NodeNameKey: {"node1"},
						},
					},
					impersonatedUser: &user.DefaultInfo{Name: "system:node:node1"},
					expectedAuthzChecks: []authzCheck{
						expectAllow(withImpersonateOnAttributes(getPodRequest, "arbitrary-node")),
						expectDeny(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "nodes", Name: "node1"}, "arbitrary-node")),
						expectDeny(withLegacyImpersonateAttributes(authorizer.AttributesRecord{Resource: "users", Name: "system:node:node1"})),
					},
					expectedCache:           nil,
					expectedCode:            http.StatusForbidden,
					expectedMessage:         `nodes.authentication.k8s.io "node1" is forbidden: User "user-impersonater" cannot impersonate:arbitrary-node resource "nodes" in API group "authentication.k8s.io" at the cluster scope: deny by default`,
					expectedAttemptMode:     "",
					expectedAttemptDecision: "denied",
					expectedAuthorizationMetrics: map[string]int{
						"arbitrary-node/allowed": 1, // impersonate-on:arbitrary-node:get
						"arbitrary-node/denied":  1, // impersonate:arbitrary-node nodes
						"legacy/denied":          1, // impersonate users
					},
				},
			},
		},
		{
			name: "allowed-legacy-impersonator",
			requests: []testRequest{
				{
					request:          getPodRequest,
					requestor:        &user.DefaultInfo{Name: "legacy-impersonater"},
					impersonatedUser: &user.DefaultInfo{Name: "system:admin"},
					expectedImpersonatedUser: &user.DefaultInfo{
						Name:   "system:admin",
						Groups: []string{"system:authenticated"},
					},
					expectedAuthzChecks: []authzCheck{
						expectAllow(withImpersonateOnAttributes(getPodRequest, "user-info")),
						expectDeny(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "users", Name: "system:admin"}, "user-info")),
						expectAllow(withLegacyImpersonateAttributes(authorizer.AttributesRecord{Resource: "users", Name: "system:admin"})),
					},
					expectedCache: &expectedCache{
						modeIdx: map[string]string{
							"legacy-impersonater": "impersonate",
						},
						modes: nil, // legacy impersonation does not cache
					},
					expectedCode:            http.StatusOK,
					expectedAttemptMode:     "legacy",
					expectedAttemptDecision: "allowed",
					expectedAuthorizationMetrics: map[string]int{
						"user-info/allowed": 1, // impersonate-on:user-info:get
						"user-info/denied":  1, // impersonate:user-info users
						"legacy/allowed":    1, // impersonate users
					},
				},
			},
		},
		{
			name: "system:masters-group-not-allowed",
			requests: []testRequest{
				{
					request:   getPodRequest,
					requestor: userImpersonator,
					impersonatedUser: &user.DefaultInfo{
						Name:   "admin-user",
						Groups: []string{user.SystemPrivilegedGroup},
					},
					expectedAuthzChecks: []authzCheck{
						expectAllow(withImpersonateOnAttributes(getPodRequest, "user-info")),
						expectAllow(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "users", Name: "admin-user"}, "user-info")),
						expectDeny(withLegacyImpersonateAttributes(authorizer.AttributesRecord{Resource: "users", Name: "admin-user"})),
					},
					expectedCache:           nil,
					expectedCode:            http.StatusForbidden,
					expectedMessage:         `groups.authentication.k8s.io "system:masters" is forbidden: User "user-impersonater" cannot impersonate:user-info resource "groups" in API group "authentication.k8s.io" at the cluster scope: impersonating the system:masters group is not allowed`,
					expectedAttemptMode:     "",
					expectedAttemptDecision: "denied",
					expectedAuthorizationMetrics: map[string]int{
						"user-info/allowed": 2, // impersonate-on:user-info:get, impersonate:user-info users
						"legacy/denied":     1, // impersonate users
					},
				},
			},
		},
		{
			name: "many-groups-wildcard-allowed",
			requests: []testRequest{
				{
					request: getPodRequest,
					requestor: &user.DefaultInfo{
						Name: "many-groups-impersonater",
					},
					impersonatedUser: &user.DefaultInfo{
						Name:   "bob",
						Groups: []string{"group1", "group2", "group3", "group4"},
					},
					expectedImpersonatedUser: &user.DefaultInfo{
						Name:   "bob",
						Groups: []string{"group1", "group2", "group3", "group4", "system:authenticated"},
					},
					expectedAuthzChecks: []authzCheck{
						expectAllow(withImpersonateOnAttributes(getPodRequest, "user-info")),
						expectAllow(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "users", Name: "bob"}, "user-info")),
						expectAllow(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "groups", Name: "*"}, "user-info")),
					},
					expectedCache: &expectedCache{
						modeIdx: map[string]string{
							"many-groups-impersonater": "impersonate:user-info",
						},
						modes: map[string]expectedModeCache{
							"impersonate:user-info": {
								outer: map[outerKey]*user.DefaultInfo{
									outerCacheKey(&user.DefaultInfo{
										Name:   "bob",
										Groups: []string{"group1", "group2", "group3", "group4"},
									}, &user.DefaultInfo{Name: "many-groups-impersonater"}, getPodRequest,
										"\x00\x00\x00;\x00\x00\x00\x03bob\x00\x00\x00\x00\x00\x00\x00(\x00\x00\x00\x06group1\x00\x00\x00\x06group2\x00\x00\x00\x06group3\x00\x00\x00\x06group4\x00\x00\x00\x00\x00\x00\x00(\x00\x00\x00\x18many-groups-impersonater\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x001\x00\x00\x00\x03get\x01\x00\x00\x00\x03bar\x00\x00\x00\x04pods\x00\x00\x00\x00\x00\x00\x00\x03foo\x00\x00\x00\x00\x00\x00\x00\x02v1\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
									): {
										Name:   "bob",
										Groups: []string{"group1", "group2", "group3", "group4", "system:authenticated"},
									},
								},
								inner: map[innerKey]*user.DefaultInfo{
									{
										wantedUser: &user.DefaultInfo{
											Name:   "bob",
											Groups: []string{"group1", "group2", "group3", "group4"},
										},
										requestor: &user.DefaultInfo{Name: "many-groups-impersonater"},
										rawKey:    "\x00\x00\x00;\x00\x00\x00\x03bob\x00\x00\x00\x00\x00\x00\x00(\x00\x00\x00\x06group1\x00\x00\x00\x06group2\x00\x00\x00\x06group3\x00\x00\x00\x06group4\x00\x00\x00\x00\x00\x00\x00(\x00\x00\x00\x18many-groups-impersonater\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
									}: {
										Name:   "bob",
										Groups: []string{"group1", "group2", "group3", "group4", "system:authenticated"},
									},
								},
							},
						},
					},
					expectedCode:            http.StatusOK,
					expectedAttemptMode:     "user-info",
					expectedAttemptDecision: "allowed",
					expectedAuthorizationMetrics: map[string]int{
						"user-info/allowed": 3, // impersonate-on:user-info:get, impersonate:user-info users/groups
					},
				},
			},
		},
		{
			name: "many-extras-wildcard-allowed",
			requests: []testRequest{
				{
					request: getPodRequest,
					requestor: &user.DefaultInfo{
						Name: "many-extras-impersonater",
					},
					impersonatedUser: &user.DefaultInfo{
						Name: "alice",
						Extra: map[string][]string{
							"scopes.example.com/key1": {"val1"},
							"scopes.example.com/key2": {"val2"},
							"scopes.example.com/key3": {"val3"},
							"scopes.example.com/key4": {"val4"},
						},
					},
					expectedImpersonatedUser: &user.DefaultInfo{
						Name:   "alice",
						Groups: []string{"system:authenticated"},
						Extra: map[string][]string{
							"scopes.example.com/key1": {"val1"},
							"scopes.example.com/key2": {"val2"},
							"scopes.example.com/key3": {"val3"},
							"scopes.example.com/key4": {"val4"},
						},
					},
					expectedAuthzChecks: []authzCheck{
						expectAllow(withImpersonateOnAttributes(getPodRequest, "user-info")),
						expectAllow(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "users", Name: "alice"}, "user-info")),
						expectAllow(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "userextras", Subresource: "*", Name: "*"}, "user-info")),
					},
					expectedCache: &expectedCache{
						modeIdx: map[string]string{
							"many-extras-impersonater": "impersonate:user-info",
						},
						modes: map[string]expectedModeCache{
							"impersonate:user-info": {
								outer: map[outerKey]*user.DefaultInfo{
									outerCacheKey(&user.DefaultInfo{
										Name: "alice",
										Extra: map[string][]string{
											"scopes.example.com/key1": {"val1"},
											"scopes.example.com/key2": {"val2"},
											"scopes.example.com/key3": {"val3"},
											"scopes.example.com/key4": {"val4"},
										},
									}, &user.DefaultInfo{Name: "many-extras-impersonater"}, getPodRequest,
										"\x00\x00\x00\xb1\x00\x00\x00\x05alice\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x9c\x00\x00\x00\x17scopes.example.com/key1\x00\x00\x00\b\x00\x00\x00\x04val1\x00\x00\x00\x17scopes.example.com/key2\x00\x00\x00\b\x00\x00\x00\x04val2\x00\x00\x00\x17scopes.example.com/key3\x00\x00\x00\b\x00\x00\x00\x04val3\x00\x00\x00\x17scopes.example.com/key4\x00\x00\x00\b\x00\x00\x00\x04val4\x00\x00\x00(\x00\x00\x00\x18many-extras-impersonater\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x001\x00\x00\x00\x03get\x01\x00\x00\x00\x03bar\x00\x00\x00\x04pods\x00\x00\x00\x00\x00\x00\x00\x03foo\x00\x00\x00\x00\x00\x00\x00\x02v1\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
									): {
										Name:   "alice",
										Groups: []string{"system:authenticated"},
										Extra: map[string][]string{
											"scopes.example.com/key1": {"val1"},
											"scopes.example.com/key2": {"val2"},
											"scopes.example.com/key3": {"val3"},
											"scopes.example.com/key4": {"val4"},
										},
									},
								},
								inner: map[innerKey]*user.DefaultInfo{
									{
										wantedUser: &user.DefaultInfo{
											Name: "alice",
											Extra: map[string][]string{
												"scopes.example.com/key1": {"val1"},
												"scopes.example.com/key2": {"val2"},
												"scopes.example.com/key3": {"val3"},
												"scopes.example.com/key4": {"val4"},
											},
										},
										requestor: &user.DefaultInfo{Name: "many-extras-impersonater"},
										rawKey:    "\x00\x00\x00\xb1\x00\x00\x00\x05alice\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x9c\x00\x00\x00\x17scopes.example.com/key1\x00\x00\x00\b\x00\x00\x00\x04val1\x00\x00\x00\x17scopes.example.com/key2\x00\x00\x00\b\x00\x00\x00\x04val2\x00\x00\x00\x17scopes.example.com/key3\x00\x00\x00\b\x00\x00\x00\x04val3\x00\x00\x00\x17scopes.example.com/key4\x00\x00\x00\b\x00\x00\x00\x04val4\x00\x00\x00(\x00\x00\x00\x18many-extras-impersonater\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
									}: {
										Name:   "alice",
										Groups: []string{"system:authenticated"},
										Extra: map[string][]string{
											"scopes.example.com/key1": {"val1"},
											"scopes.example.com/key2": {"val2"},
											"scopes.example.com/key3": {"val3"},
											"scopes.example.com/key4": {"val4"},
										},
									},
								},
							},
						},
					},
					expectedCode:            http.StatusOK,
					expectedAttemptMode:     "user-info",
					expectedAttemptDecision: "allowed",
					expectedAuthorizationMetrics: map[string]int{
						"user-info/allowed": 3, // impersonate-on:user-info:get, impersonate:user-info users/extras
					},
				},
			},
		},
		{
			name: "mixed-groups-extras-wildcard-denied-individuals-allowed",
			requests: []testRequest{
				{
					request: getPodRequest,
					requestor: &user.DefaultInfo{
						Name: "mixed-impersonater",
					},
					impersonatedUser: &user.DefaultInfo{
						Name:   "frank",
						Groups: []string{"dev", "ops", "security", "audit"},
						Extra: map[string][]string{
							"tags.io/env": {"prod", "staging", "dev"},
						},
					},
					expectedImpersonatedUser: &user.DefaultInfo{
						Name:   "frank",
						Groups: []string{"dev", "ops", "security", "audit", "system:authenticated"},
						Extra: map[string][]string{
							"tags.io/env": {"prod", "staging", "dev"},
						},
					},
					expectedAuthzChecks: []authzCheck{
						// impersonate-on check passes
						expectAllow(withImpersonateOnAttributes(getPodRequest, "user-info")),
						// user check passes
						expectAllow(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "users", Name: "frank"}, "user-info")),
						// wildcard groups check FAILS (mixed-impersonater doesn't allow wildcard groups)
						expectDeny(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "groups", Name: "*"}, "user-info")),
						// individual group checks PASS - demonstrating fallback after wildcard failure
						expectAllow(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "groups", Name: "dev"}, "user-info")),
						expectAllow(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "groups", Name: "ops"}, "user-info")),
						expectAllow(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "groups", Name: "security"}, "user-info")),
						expectAllow(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "groups", Name: "audit"}, "user-info")),
						// individual extra checks PASS (wildcard not attempted for extras with single subresource)
						expectAllow(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "userextras", Subresource: "tags.io/env", Name: "prod"}, "user-info")),
						expectAllow(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "userextras", Subresource: "tags.io/env", Name: "staging"}, "user-info")),
						expectAllow(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "userextras", Subresource: "tags.io/env", Name: "dev"}, "user-info")),
					},
					expectedCache: &expectedCache{
						modeIdx: map[string]string{
							"mixed-impersonater": "impersonate:user-info",
						},
						modes: map[string]expectedModeCache{
							"impersonate:user-info": {
								outer: map[outerKey]*user.DefaultInfo{
									outerCacheKey(&user.DefaultInfo{
										Name:   "frank",
										Groups: []string{"dev", "ops", "security", "audit"},
										Extra: map[string][]string{
											"tags.io/env": {"prod", "staging", "dev"},
										},
									}, &user.DefaultInfo{Name: "mixed-impersonater"}, getPodRequest,
										"\x00\x00\x00e\x00\x00\x00\x05frank\x00\x00\x00\x00\x00\x00\x00#\x00\x00\x00\x03dev\x00\x00\x00\x03ops\x00\x00\x00\bsecurity\x00\x00\x00\x05audit\x00\x00\x00-\x00\x00\x00\vtags.io/env\x00\x00\x00\x1a\x00\x00\x00\x04prod\x00\x00\x00\astaging\x00\x00\x00\x03dev\x00\x00\x00\"\x00\x00\x00\x12mixed-impersonater\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x001\x00\x00\x00\x03get\x01\x00\x00\x00\x03bar\x00\x00\x00\x04pods\x00\x00\x00\x00\x00\x00\x00\x03foo\x00\x00\x00\x00\x00\x00\x00\x02v1\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
									): {
										Name:   "frank",
										Groups: []string{"dev", "ops", "security", "audit", "system:authenticated"},
										Extra: map[string][]string{
											"tags.io/env": {"prod", "staging", "dev"},
										},
									},
								},
								inner: map[innerKey]*user.DefaultInfo{
									{
										wantedUser: &user.DefaultInfo{
											Name:   "frank",
											Groups: []string{"dev", "ops", "security", "audit"},
											Extra: map[string][]string{
												"tags.io/env": {"prod", "staging", "dev"},
											},
										},
										requestor: &user.DefaultInfo{Name: "mixed-impersonater"},
										rawKey:    "\x00\x00\x00e\x00\x00\x00\x05frank\x00\x00\x00\x00\x00\x00\x00#\x00\x00\x00\x03dev\x00\x00\x00\x03ops\x00\x00\x00\bsecurity\x00\x00\x00\x05audit\x00\x00\x00-\x00\x00\x00\vtags.io/env\x00\x00\x00\x1a\x00\x00\x00\x04prod\x00\x00\x00\astaging\x00\x00\x00\x03dev\x00\x00\x00\"\x00\x00\x00\x12mixed-impersonater\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
									}: {
										Name:   "frank",
										Groups: []string{"dev", "ops", "security", "audit", "system:authenticated"},
										Extra: map[string][]string{
											"tags.io/env": {"prod", "staging", "dev"},
										},
									},
								},
							},
						},
					},
					expectedCode:            http.StatusOK,
					expectedAttemptMode:     "user-info",
					expectedAttemptDecision: "allowed",
					expectedAuthorizationMetrics: map[string]int{
						"user-info/allowed": 9, // impersonate-on:user-info:get; impersonate:user-info users; 4*impersonate:user-info groups; 3*impersonate:user-info extras
						"user-info/denied":  1, // impersonate:user-info groups "*"
					},
				},
			},
		},
		{
			name: "continuous-same-allowed-user-requests",
			requests: []testRequest{
				{
					request:          getDeploymentRequest,
					requestor:        userImpersonator,
					impersonatedUser: &user.DefaultInfo{Name: "bob"},
					expectedImpersonatedUser: &user.DefaultInfo{
						Name:   "bob",
						Groups: []string{"system:authenticated"},
					},
					expectedAuthzChecks: []authzCheck{
						expectAllow(withImpersonateOnAttributes(getDeploymentRequest, "user-info")),
						expectAllow(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "users", Name: "bob"}, "user-info")),
					},
					expectedCache: &expectedCache{
						modeIdx: map[string]string{
							userImpersonator.Name: "impersonate:user-info",
						},
						modes: map[string]expectedModeCache{
							"impersonate:user-info": {
								outer: map[outerKey]*user.DefaultInfo{
									outerCacheKey(&user.DefaultInfo{Name: "bob"}, userImpersonator, getDeploymentRequest,
										"\x00\x00\x00\x13\x00\x00\x00\x03bob\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00!\x00\x00\x00\x11user-impersonater\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00<\x00\x00\x00\x03get\x01\x00\x00\x00\x03bar\x00\x00\x00\vdeployments\x00\x00\x00\x00\x00\x00\x00\x03foo\x00\x00\x00\x04apps\x00\x00\x00\x02v1\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
									): {
										Name:   "bob",
										Groups: []string{"system:authenticated"},
									},
								},
								inner: map[innerKey]*user.DefaultInfo{
									{
										wantedUser: &user.DefaultInfo{Name: "bob"},
										requestor:  userImpersonator,
										rawKey:     "\x00\x00\x00\x13\x00\x00\x00\x03bob\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00!\x00\x00\x00\x11user-impersonater\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
									}: {
										Name:   "bob",
										Groups: []string{"system:authenticated"},
									},
								},
							},
						},
					},
					expectedCode:            http.StatusOK,
					expectedAttemptMode:     "user-info",
					expectedAttemptDecision: "allowed",
					expectedAuthorizationMetrics: map[string]int{
						"user-info/allowed": 2, // impersonate-on + impersonate:user-info
					},
				},
				{
					request:          getDeploymentRequest,
					requestor:        userImpersonator,
					impersonatedUser: &user.DefaultInfo{Name: "bob"},
					expectedImpersonatedUser: &user.DefaultInfo{
						Name:   "bob",
						Groups: []string{"system:authenticated"},
					},
					expectedAuthzChecks: nil, // no authz checks for cached request
					expectedCode:        http.StatusOK,
					expectedCache: &expectedCache{
						modeIdx: map[string]string{
							userImpersonator.Name: "impersonate:user-info",
						},
						modes: map[string]expectedModeCache{
							"impersonate:user-info": {
								outer: map[outerKey]*user.DefaultInfo{
									outerCacheKey(&user.DefaultInfo{Name: "bob"}, userImpersonator, getDeploymentRequest,
										"\x00\x00\x00\x13\x00\x00\x00\x03bob\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00!\x00\x00\x00\x11user-impersonater\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00<\x00\x00\x00\x03get\x01\x00\x00\x00\x03bar\x00\x00\x00\vdeployments\x00\x00\x00\x00\x00\x00\x00\x03foo\x00\x00\x00\x04apps\x00\x00\x00\x02v1\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
									): {
										Name:   "bob",
										Groups: []string{"system:authenticated"},
									},
								},
								inner: map[innerKey]*user.DefaultInfo{
									{
										wantedUser: &user.DefaultInfo{Name: "bob"},
										requestor:  userImpersonator,
										rawKey:     "\x00\x00\x00\x13\x00\x00\x00\x03bob\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00!\x00\x00\x00\x11user-impersonater\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
									}: {
										Name:   "bob",
										Groups: []string{"system:authenticated"},
									},
								},
							},
						},
					},
					expectedAttemptMode:          "user-info",
					expectedAttemptDecision:      "allowed",
					expectedAuthorizationMetrics: nil, // full cache hit
				},
			},
		},
		{
			name: "impersonating-user-with-uid",
			requests: []testRequest{
				{
					request:   getPodRequest,
					requestor: &user.DefaultInfo{Name: "user-impersonater", UID: "requestor-uid-123"},
					impersonatedUser: &user.DefaultInfo{
						Name: "anyone",
						UID:  "wanted-uid-456",
					},
					expectedImpersonatedUser: &user.DefaultInfo{
						Name:   "anyone",
						UID:    "wanted-uid-456",
						Groups: []string{"system:authenticated"},
					},
					expectedAuthzChecks: []authzCheck{
						expectAllow(withImpersonateOnAttributes(getPodRequest, "user-info")),
						expectAllow(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "users", Name: "anyone"}, "user-info")),
						expectAllow(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "uids", Name: "wanted-uid-456"}, "user-info")),
					},
					expectedCache: &expectedCache{
						modeIdx: map[string]string{
							"user-impersonater": "impersonate:user-info",
						},
						modes: map[string]expectedModeCache{
							"impersonate:user-info": {
								outer: map[outerKey]*user.DefaultInfo{
									outerCacheKey(
										&user.DefaultInfo{Name: "anyone", UID: "wanted-uid-456"},
										&user.DefaultInfo{Name: "user-impersonater", UID: "requestor-uid-123"},
										getPodRequest,
										"\x00\x00\x00$\x00\x00\x00\x06anyone\x00\x00\x00\x0ewanted-uid-456\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x002\x00\x00\x00\x11user-impersonater\x00\x00\x00\x11requestor-uid-123\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x001\x00\x00\x00\x03get\x01\x00\x00\x00\x03bar\x00\x00\x00\x04pods\x00\x00\x00\x00\x00\x00\x00\x03foo\x00\x00\x00\x00\x00\x00\x00\x02v1\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
									): {
										Name:   "anyone",
										UID:    "wanted-uid-456",
										Groups: []string{"system:authenticated"},
									},
								},
								inner: map[innerKey]*user.DefaultInfo{
									{
										wantedUser: &user.DefaultInfo{Name: "anyone", UID: "wanted-uid-456"},
										requestor:  &user.DefaultInfo{Name: "user-impersonater", UID: "requestor-uid-123"},
										rawKey:     "\x00\x00\x00$\x00\x00\x00\x06anyone\x00\x00\x00\x0ewanted-uid-456\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x002\x00\x00\x00\x11user-impersonater\x00\x00\x00\x11requestor-uid-123\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
									}: {
										Name:   "anyone",
										UID:    "wanted-uid-456",
										Groups: []string{"system:authenticated"},
									},
								},
							},
						},
					},
					expectedCode:            http.StatusOK,
					expectedAttemptMode:     "user-info",
					expectedAttemptDecision: "allowed",
					expectedAuthorizationMetrics: map[string]int{
						"user-info/allowed": 3, // impersonate-on + impersonate:user-info users + uids
					},
				},
			},
		},
		{
			name: "impersonating-user-subresource-request",
			requests: []testRequest{
				{
					request: &request.RequestInfo{
						IsResourceRequest: true,
						Verb:              "get",
						APIVersion:        "v1",
						Resource:          "pods",
						Subresource:       "status",
						Name:              "foo",
						Namespace:         "bar",
					},
					requestor:                userImpersonator,
					impersonatedUser:         anyone,
					expectedImpersonatedUser: anyoneAuthenticated,
					expectedAuthzChecks: []authzCheck{
						expectAllow(withImpersonateOnAttributes(&request.RequestInfo{
							IsResourceRequest: true,
							Verb:              "get",
							APIVersion:        "v1",
							Resource:          "pods",
							Subresource:       "status",
							Name:              "foo",
							Namespace:         "bar",
						}, "user-info")),
						expectAllow(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "users", Name: "anyone"}, "user-info")),
					},
					expectedCache: &expectedCache{
						modeIdx: map[string]string{
							userImpersonator.Name: "impersonate:user-info",
						},
						modes: map[string]expectedModeCache{
							"impersonate:user-info": {
								outer: map[outerKey]*user.DefaultInfo{
									outerCacheKey(anyone, userImpersonator, &request.RequestInfo{
										IsResourceRequest: true,
										Verb:              "get",
										APIVersion:        "v1",
										Resource:          "pods",
										Subresource:       "status",
										Name:              "foo",
										Namespace:         "bar",
									},
										"\x00\x00\x00\x16\x00\x00\x00\x06anyone\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00!\x00\x00\x00\x11user-impersonater\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x007\x00\x00\x00\x03get\x01\x00\x00\x00\x03bar\x00\x00\x00\x04pods\x00\x00\x00\x06status\x00\x00\x00\x03foo\x00\x00\x00\x00\x00\x00\x00\x02v1\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
									): anyoneAuthenticated,
								},
								inner: map[innerKey]*user.DefaultInfo{
									{
										wantedUser: anyone,
										requestor:  userImpersonator,
										rawKey:     "\x00\x00\x00\x16\x00\x00\x00\x06anyone\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00!\x00\x00\x00\x11user-impersonater\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
									}: anyoneAuthenticated,
								},
							},
						},
					},
					expectedCode:            http.StatusOK,
					expectedAttemptMode:     "user-info",
					expectedAttemptDecision: "allowed",
					expectedAuthorizationMetrics: map[string]int{
						"user-info/allowed": 2, // impersonate-on + impersonate:user-info
					},
				},
			},
		},
		{
			name: "impersonating-user-non-resource-request",
			requests: []testRequest{
				{
					request: &request.RequestInfo{
						IsResourceRequest: false,
						Verb:              "get",
						Path:              "/healthz",
					},
					requestor:                userImpersonator,
					impersonatedUser:         anyone,
					expectedImpersonatedUser: anyoneAuthenticated,
					expectedAuthzChecks: []authzCheck{
						expectAllow(withImpersonateOnAttributes(&request.RequestInfo{
							IsResourceRequest: false,
							Verb:              "get",
							Path:              "/healthz",
						}, "user-info")),
						expectAllow(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "users", Name: "anyone"}, "user-info")),
					},
					expectedCache: &expectedCache{
						modeIdx: map[string]string{
							userImpersonator.Name: "impersonate:user-info",
						},
						modes: map[string]expectedModeCache{
							"impersonate:user-info": {
								outer: map[outerKey]*user.DefaultInfo{
									outerCacheKey(anyone, userImpersonator, &request.RequestInfo{
										IsResourceRequest: false,
										Verb:              "get",
										Path:              "/healthz",
									},
										"\x00\x00\x00\x16\x00\x00\x00\x06anyone\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00!\x00\x00\x00\x11user-impersonater\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00-\x00\x00\x00\x03get\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\b/healthz\x00\x00\x00\x00\x00\x00\x00\x00",
									): anyoneAuthenticated,
								},
								inner: map[innerKey]*user.DefaultInfo{
									{
										wantedUser: anyone,
										requestor:  userImpersonator,
										rawKey:     "\x00\x00\x00\x16\x00\x00\x00\x06anyone\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00!\x00\x00\x00\x11user-impersonater\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
									}: anyoneAuthenticated,
								},
							},
						},
					},
					expectedCode:            http.StatusOK,
					expectedAttemptMode:     "user-info",
					expectedAttemptDecision: "allowed",
					expectedAuthorizationMetrics: map[string]int{
						"user-info/allowed": 2, // impersonate-on + impersonate:user-info
					},
				},
			},
		},
		{
			name: "impersonating-user-with-field-and-label-selectors",
			requests: []testRequest{
				{
					request: &request.RequestInfo{
						IsResourceRequest: true,
						Verb:              "list",
						APIVersion:        "v1",
						Resource:          "pods",
						Namespace:         "bar",
						FieldSelector:     "spec.nodeName=node1",
						LabelSelector:     "app=web",
					},
					requestor:                userImpersonator,
					impersonatedUser:         anyone,
					expectedImpersonatedUser: anyoneAuthenticated,
					expectedAuthzChecks: []authzCheck{
						expectAllow(withImpersonateOnAttributes(&request.RequestInfo{
							IsResourceRequest: true,
							Verb:              "list",
							APIVersion:        "v1",
							Resource:          "pods",
							Namespace:         "bar",
							FieldSelector:     "spec.nodeName=node1",
							LabelSelector:     "app=web",
						}, "user-info")),
						expectAllow(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "users", Name: "anyone"}, "user-info")),
					},
					expectedCache: &expectedCache{
						modeIdx: map[string]string{
							userImpersonator.Name: "impersonate:user-info",
						},
						modes: map[string]expectedModeCache{
							"impersonate:user-info": {
								outer: map[outerKey]*user.DefaultInfo{
									outerCacheKey(anyone, userImpersonator, &request.RequestInfo{
										IsResourceRequest: true,
										Verb:              "list",
										APIVersion:        "v1",
										Resource:          "pods",
										Namespace:         "bar",
										FieldSelector:     "spec.nodeName=node1",
										LabelSelector:     "app=web",
									}, "\x00\x00\x00\x16\x00\x00\x00\x06anyone\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00!\x00\x00\x00\x11user-impersonater\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00/\x00\x00\x00\x04list\x01\x00\x00\x00\x03bar\x00\x00\x00\x04pods\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x02v1\x01\x00\x00\x00\x00\x00\x00\x00#\x00\x00\x00\x1f\x00\x00\x00\rspec.nodeName\x00\x00\x00\x01=\x00\x00\x00\x05node1\x00\x00\x00\v\x00\x00\x00\aapp=web"): anyoneAuthenticated,
								},
								inner: map[innerKey]*user.DefaultInfo{
									{
										wantedUser: anyone,
										requestor:  userImpersonator,
										rawKey:     "\x00\x00\x00\x16\x00\x00\x00\x06anyone\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00!\x00\x00\x00\x11user-impersonater\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
									}: anyoneAuthenticated,
								},
							},
						},
					},
					expectedCode:            http.StatusOK,
					expectedAttemptMode:     "user-info",
					expectedAttemptDecision: "allowed",
					expectedAuthorizationMetrics: map[string]int{
						"user-info/allowed": 2, // impersonate-on + impersonate:user-info
					},
				},
			},
		},
		{
			name: "legacy-fallback",
			requests: []testRequest{
				{
					request:          getPodRequest,
					requestor:        &user.DefaultInfo{Name: "legacy-impersonater"},
					impersonatedUser: anyone,
					expectedImpersonatedUser: &user.DefaultInfo{
						Name:   "anyone",
						Groups: []string{"system:authenticated"},
					},
					expectedAuthzChecks: []authzCheck{
						expectAllow(withImpersonateOnAttributes(getPodRequest, "user-info")),
						expectDeny(withConstrainedImpersonationAttributes(authorizer.AttributesRecord{Resource: "users", Name: "anyone"}, "user-info")),
						expectAllow(withLegacyImpersonateAttributes(authorizer.AttributesRecord{Resource: "users", Name: "anyone"})),
					},
					expectedCache: &expectedCache{
						modeIdx: map[string]string{
							"legacy-impersonater": "impersonate",
						},
						modes: nil, // legacy impersonation does not cache
					},
					expectedCode:            http.StatusOK,
					expectedAttemptMode:     "legacy",
					expectedAttemptDecision: "allowed",
					expectedAuthorizationMetrics: map[string]int{
						"user-info/allowed": 1, // impersonate-on:user-info:get
						"user-info/denied":  1, // impersonate:user-info users
						"legacy/allowed":    1, // impersonate users
					},
				},
				{
					request:          getDeploymentRequest,
					requestor:        &user.DefaultInfo{Name: "legacy-impersonater"},
					impersonatedUser: anyone,
					expectedImpersonatedUser: &user.DefaultInfo{
						Name:   "anyone",
						Groups: []string{"system:authenticated"},
					},
					expectedAuthzChecks: []authzCheck{
						expectAllow(withLegacyImpersonateAttributes(authorizer.AttributesRecord{Resource: "users", Name: "anyone"})),
					},
					expectedCache: &expectedCache{
						modeIdx: map[string]string{
							"legacy-impersonater": "impersonate",
						},
						modes: nil, // legacy impersonation does not cache
					},
					expectedCode:            http.StatusOK,
					expectedAttemptMode:     "legacy",
					expectedAttemptDecision: "allowed",
					expectedAuthorizationMetrics: map[string]int{
						"legacy/allowed": 1, // impersonate users (mode index cache hit skips constrained checks)
					},
				},
			},
		},
	}
	return testCases
}

func TestConstrainedImpersonationFilter(t *testing.T) {
	testCases := constrainedImpersonationTestCases()

	var mux http.ServeMux
	tests := make([]*constrainedImpersonationTest, len(testCases))
	handlers := make([]http.Handler, len(testCases))
	for i := range len(testCases) {
		mux.Handle("/"+strconv.Itoa(i), http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
			handlers[i].ServeHTTP(w, req)
		}))
	}

	server := httptest.NewServer(&mux)
	t.Cleanup(server.Close)

	for i, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			test := &constrainedImpersonationTest{t: t}
			tests[i] = test
			handlers[i] = test.handler()

			for _, r := range tc.requests {
				resp := doImpersonationRequest(t, http.DefaultTransport, server.URL+"/"+strconv.Itoa(i), r, r.expectedCode)

				body, err := io.ReadAll(resp.Body)
				require.NoError(t, err)
				_ = resp.Body.Close()

				if r.expectedCode == http.StatusOK {
					var actualUser user.DefaultInfo
					if err := json.Unmarshal(body, &actualUser); err != nil {
						t.Errorf("unexpected error: %v, body=\n%s", err, string(body))
					}

					require.Equal(t, r.expectedImpersonatedUser, &actualUser)
					test.assertEchoCalled(true)
					require.NotNil(t, r.expectedImpersonatedUser) // sanity check test data
					require.Empty(t, r.expectedMessage)           // sanity check test data
				} else {
					var status metav1.Status
					if err := json.Unmarshal(body, &status); err != nil {
						t.Errorf("unexpected error: %v, body=\n%s", err, string(body))
					}
					require.Equal(t, r.expectedMessage, status.Message)
					test.assertEchoCalled(false)
					require.NotEmpty(t, r.expectedMessage)     // sanity check test data
					require.Nil(t, r.expectedImpersonatedUser) // sanity check test data
				}

				test.assertAttributes(r)
				test.assertCache(r)
				test.assertMetrics(r)
				test.assertAuditEvents(r)
			}
		})
	}
}

func TestConstrainedImpersonationParallel(t *testing.T) {
	// This test verifies goroutine safety by sending concurrent requests.
	// Each test case defines multiple requests that are sent in parallel,
	// ensuring no data races or request interference occurs.

	// Common request infos
	getPods := &request.RequestInfo{IsResourceRequest: true, Verb: "get", APIVersion: "v1", Resource: "pods"}
	listServices := &request.RequestInfo{IsResourceRequest: true, Verb: "list", APIVersion: "v1", Resource: "services"}
	createConfigMaps := &request.RequestInfo{IsResourceRequest: true, Verb: "create", APIVersion: "v1", Resource: "configmaps"}
	createSecrets := &request.RequestInfo{IsResourceRequest: true, Verb: "create", APIVersion: "v1", Resource: "secrets"}

	type parallelRequest struct {
		requestor                *user.DefaultInfo
		impersonatedUser         string
		requestInfo              *request.RequestInfo
		expectedStatusCode       int
		expectedImpersonatedUser *user.DefaultInfo
	}

	testCases := []struct {
		name     string
		requests []parallelRequest
	}{
		{
			name: "different-users-same-target",
			requests: []parallelRequest{
				{
					requestor:          &user.DefaultInfo{Name: "sa-impersonater"},
					impersonatedUser:   "system:serviceaccount:default:my-sa",
					requestInfo:        getPods,
					expectedStatusCode: http.StatusOK,
					expectedImpersonatedUser: &user.DefaultInfo{
						Name:   "system:serviceaccount:default:my-sa",
						Groups: []string{"system:serviceaccounts", "system:serviceaccounts:default", "system:authenticated"},
					},
				},
				{
					requestor:          &user.DefaultInfo{Name: "node-impersonater"},
					impersonatedUser:   "system:serviceaccount:default:my-sa",
					requestInfo:        getPods,
					expectedStatusCode: http.StatusForbidden,
				},
				{
					requestor:          &user.DefaultInfo{Name: "user-impersonater"},
					impersonatedUser:   "system:serviceaccount:default:my-sa",
					requestInfo:        getPods,
					expectedStatusCode: http.StatusForbidden,
				},
			},
		},
		{
			name: "same-user-same-targets",
			requests: []parallelRequest{
				{
					requestor:          &user.DefaultInfo{Name: "sa-impersonater"},
					impersonatedUser:   "system:serviceaccount:default:my-sa",
					requestInfo:        getPods,
					expectedStatusCode: http.StatusOK,
					expectedImpersonatedUser: &user.DefaultInfo{
						Name:   "system:serviceaccount:default:my-sa",
						Groups: []string{"system:serviceaccounts", "system:serviceaccounts:default", "system:authenticated"},
					},
				},
				{
					requestor:          &user.DefaultInfo{Name: "sa-impersonater"},
					impersonatedUser:   "system:serviceaccount:default:my-sa",
					requestInfo:        getPods,
					expectedStatusCode: http.StatusOK,
					expectedImpersonatedUser: &user.DefaultInfo{
						Name:   "system:serviceaccount:default:my-sa",
						Groups: []string{"system:serviceaccounts", "system:serviceaccounts:default", "system:authenticated"},
					},
				},
			},
		},
		{
			name: "same-user-different-targets",
			requests: []parallelRequest{
				{
					requestor:          &user.DefaultInfo{Name: "sa-impersonater"},
					impersonatedUser:   "system:serviceaccount:default:sa1",
					requestInfo:        getPods,
					expectedStatusCode: http.StatusOK,
					expectedImpersonatedUser: &user.DefaultInfo{
						Name:   "system:serviceaccount:default:sa1",
						Groups: []string{"system:serviceaccounts", "system:serviceaccounts:default", "system:authenticated"},
					},
				},
				{
					requestor:          &user.DefaultInfo{Name: "sa-impersonater"},
					impersonatedUser:   "system:serviceaccount:kube-system:sa2",
					requestInfo:        getPods,
					expectedStatusCode: http.StatusOK,
					expectedImpersonatedUser: &user.DefaultInfo{
						Name:   "system:serviceaccount:kube-system:sa2",
						Groups: []string{"system:serviceaccounts", "system:serviceaccounts:kube-system", "system:authenticated"},
						Extra:  map[string][]string{},
					},
				},
				{
					requestor:          &user.DefaultInfo{Name: "sa-impersonater"},
					impersonatedUser:   "system:node:node-1",
					requestInfo:        getPods,
					expectedStatusCode: http.StatusForbidden,
				},
			},
		},
		{
			name: "same-user-same-target-different-operations",
			requests: []parallelRequest{
				{
					requestor:          &user.DefaultInfo{Name: "sa-impersonater"},
					impersonatedUser:   "system:serviceaccount:default:my-sa",
					requestInfo:        getPods,
					expectedStatusCode: http.StatusOK,
					expectedImpersonatedUser: &user.DefaultInfo{
						Name:   "system:serviceaccount:default:my-sa",
						Groups: []string{"system:serviceaccounts", "system:serviceaccounts:default", "system:authenticated"},
					},
				},
				{
					requestor:          &user.DefaultInfo{Name: "sa-impersonater"},
					impersonatedUser:   "system:serviceaccount:default:my-sa",
					requestInfo:        listServices,
					expectedStatusCode: http.StatusOK,
					expectedImpersonatedUser: &user.DefaultInfo{
						Name:   "system:serviceaccount:default:my-sa",
						Groups: []string{"system:serviceaccounts", "system:serviceaccounts:default", "system:authenticated"},
					},
				},
				{
					requestor:          &user.DefaultInfo{Name: "sa-impersonater"},
					impersonatedUser:   "system:serviceaccount:default:my-sa",
					requestInfo:        createConfigMaps,
					expectedStatusCode: http.StatusForbidden,
				},
				{
					requestor:          &user.DefaultInfo{Name: "sa-impersonater"},
					impersonatedUser:   "system:serviceaccount:default:my-sa",
					requestInfo:        createSecrets,
					expectedStatusCode: http.StatusForbidden,
				},
			},
		},
		{
			name: "mixed-scenarios",
			requests: []parallelRequest{
				{
					requestor:          &user.DefaultInfo{Name: "sa-impersonater"},
					impersonatedUser:   "system:serviceaccount:default:sa1",
					requestInfo:        getPods,
					expectedStatusCode: http.StatusOK,
					expectedImpersonatedUser: &user.DefaultInfo{
						Name:   "system:serviceaccount:default:sa1",
						Groups: []string{"system:serviceaccounts", "system:serviceaccounts:default", "system:authenticated"},
					},
				},
				{
					requestor:          &user.DefaultInfo{Name: "node-impersonater"},
					impersonatedUser:   "system:node:node-1",
					requestInfo:        listServices,
					expectedStatusCode: http.StatusOK,
					expectedImpersonatedUser: &user.DefaultInfo{
						Name:   "system:node:node-1",
						Groups: []string{"system:nodes", "system:authenticated"},
						Extra:  map[string][]string{},
					},
				},
				{
					requestor:          &user.DefaultInfo{Name: "user-impersonater"},
					impersonatedUser:   "alice",
					requestInfo:        createConfigMaps,
					expectedStatusCode: http.StatusForbidden,
				},
				{
					requestor:          &user.DefaultInfo{Name: "unauthorized-user"},
					impersonatedUser:   "bob",
					requestInfo:        getPods,
					expectedStatusCode: http.StatusForbidden,
				},
			},
		},
	}

	type resultType struct {
		requestIdx int
		statusCode int
		body       []byte
		err        error
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			test := &constrainedImpersonationTest{t: t}
			server := httptest.NewServer(test.parallelHandler())
			defer server.Close()

			var wg sync.WaitGroup
			results := make(chan resultType, len(tc.requests))

			// Send all requests concurrently
			for idx, req := range tc.requests {
				wg.Go(func() {
					rt := &testRoundTripper{
						user:        req.requestor,
						requestInfo: req.requestInfo,
						delegate:    http.DefaultTransport,
					}
					client := &http.Client{Transport: rt}

					httpReq, err := http.NewRequest(http.MethodGet, server.URL, nil)
					if err != nil {
						results <- resultType{requestIdx: idx, err: err}
						return
					}

					if len(req.impersonatedUser) > 0 {
						httpReq.Header.Add(authenticationv1.ImpersonateUserHeader, req.impersonatedUser)
					}

					resp, err := client.Do(httpReq)
					if err != nil {
						results <- resultType{requestIdx: idx, err: err}
						return
					}
					defer func() {
						err := resp.Body.Close()
						if err != nil {
							results <- resultType{requestIdx: idx, err: err}
						}
					}()

					body, err := io.ReadAll(resp.Body)
					if err != nil {
						results <- resultType{requestIdx: idx, err: err}
						return
					}

					results <- resultType{
						requestIdx: idx,
						statusCode: resp.StatusCode,
						body:       body,
					}
				})
			}

			// Wait for all requests to complete
			wg.Wait()
			close(results)

			// Collect results
			resultMap := make(map[int]resultType)
			for res := range results {
				require.NoError(t, res.err, "request %d: unexpected error", res.requestIdx)
				_, ok := resultMap[res.requestIdx]
				require.False(t, ok, "request %d: should not duplicate in the result", res.requestIdx)
				resultMap[res.requestIdx] = res
			}

			// Verify each request's result
			for idx, req := range tc.requests {
				res, ok := resultMap[idx]
				require.True(t, ok, "request %d: missing result", idx)

				require.Equal(t, req.expectedStatusCode, res.statusCode,
					"request %d: status code mismatch (requestor: %s, target: %s, verb: %s, resource: %s)",
					idx, req.requestor.Name, req.impersonatedUser, req.requestInfo.Verb, req.requestInfo.Resource)

				if req.expectedImpersonatedUser != nil {
					// Success case - verify impersonated user
					var actualUser user.DefaultInfo
					err := json.Unmarshal(res.body, &actualUser)
					require.NoError(t, err, "request %d: failed to unmarshal user", idx)
					require.Equal(t, req.expectedImpersonatedUser.Name, actualUser.Name,
						"request %d: user name mismatch", idx)
					require.ElementsMatch(t, req.expectedImpersonatedUser.Groups, actualUser.Groups,
						"request %d: groups mismatch", idx)
				}
			}
		})
	}
}

func (c *constrainedImpersonationTest) benchmarkHandler(withImpersonation func(http.Handler, authorizer.UnconditionalAuthorizer, runtime.NegotiatedSerializer) http.Handler) http.Handler {
	s := runtime.NewScheme()
	metav1.AddToGroupVersion(s, metav1.SchemeGroupVersion)
	addImpersonation := withImpersonation(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {}), c, serializer.NewCodecFactory(s))
	h := addImpersonation.(*constrainedImpersonationHandler)
	h.recordAttempt = func(ctx context.Context, mode, decision string, _ time.Duration) {}
	h.metricsAuthorizer.recordAuthorizationCall = func(mode, decision string, _ time.Duration) {}
	addAuthentication := c.authenticationHandler(addImpersonation)
	addRequestInfo := c.requestInfoHandler(addAuthentication)
	return addRequestInfo
}

func BenchmarkImpersonation(b *testing.B) {
	testCases := constrainedImpersonationTestCases()

	type impersonationHandler struct {
		name     string
		fn       func(http.Handler, authorizer.UnconditionalAuthorizer, runtime.NegotiatedSerializer) http.Handler
		isLegacy bool
	}

	impersonators := []impersonationHandler{
		{
			name: "constrained",
			fn:   WithConstrainedImpersonation,
		},
		{
			name:     "legacy",
			fn:       WithImpersonation,
			isLegacy: true,
		},
	}

	for _, imp := range impersonators {
		b.Run(imp.name, func(b *testing.B) {
			for _, tc := range testCases {
				b.Run(tc.name, func(b *testing.B) {
					test := &constrainedImpersonationTest{t: b}
					handler := test.benchmarkHandler(imp.fn)

					server := httptest.NewServer(handler)
					defer server.Close()

					baseTransport := &http.Transport{
						DisableKeepAlives: true,
					}

					b.ResetTimer()
					for b.Loop() {
						for _, r := range tc.requests {
							resp := doImpersonationRequest(b, baseTransport, server.URL, r, benchmarkExpectedCode(r, imp.isLegacy))
							_ = resp.Body.Close()
						}
					}
					b.StopTimer()
				})
			}
		})
	}
}

func benchmarkExpectedCode(r testRequest, isLegacy bool) int {
	if isLegacy && r.expectedCode == http.StatusOK && r.requestor.Name != "legacy-impersonater" {
		// legacy WithImpersonation denies any requestor that only has constrained impersonation verbs
		return http.StatusForbidden
	}
	return r.expectedCode
}

func doImpersonationRequest(tb testing.TB, baseTransport http.RoundTripper, url string, r testRequest, expectedCode int) *http.Response {
	tb.Helper()

	client := &http.Client{
		Transport: &testRoundTripper{
			user:        r.requestor,
			requestInfo: r.request,
			delegate: transport.NewImpersonatingRoundTripper(
				transport.ImpersonationConfig{
					UserName: r.impersonatedUser.Name,
					UID:      r.impersonatedUser.UID,
					Groups:   r.impersonatedUser.Groups,
					Extra:    r.impersonatedUser.Extra,
				},
				baseTransport,
			),
		},
	}

	req, err := http.NewRequest(http.MethodGet, url, nil)
	require.NoError(tb, err)

	resp, err := client.Do(req)
	require.NoError(tb, err)
	require.Equal(tb, expectedCode, resp.StatusCode)

	return resp
}
