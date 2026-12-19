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

package tokenreview

import (
	"context"
	"testing"

	"k8s.io/apiserver/pkg/authentication/authenticator"
	"k8s.io/apiserver/pkg/authentication/request/anonymous"
	"k8s.io/apiserver/pkg/authentication/request/bearertoken"
	"k8s.io/apiserver/pkg/authentication/request/union"
	"k8s.io/apiserver/pkg/authentication/user"
	"k8s.io/kubernetes/pkg/apis/authentication"
)

func TestCreateNeverReturnsAnonymous(t *testing.T) {
	// The same chain the apiserver builds: a bearer token authenticator, then
	// the anonymous fallback.
	tokenAuth := authenticator.TokenFunc(func(ctx context.Context, token string) (*authenticator.Response, bool, error) {
		if token == "good" {
			return &authenticator.Response{User: &user.DefaultInfo{Name: "alice"}}, true, nil
		}
		return nil, false, nil
	})
	chain := union.NewFailOnError(bearertoken.New(tokenAuth), anonymous.NewAuthenticator(nil))
	storage := NewREST(chain, nil)

	testCases := []struct {
		name              string
		token             string
		wantAuthenticated bool
		wantUsername      string
	}{
		{name: "valid token", token: "good", wantAuthenticated: true, wantUsername: "alice"},
		{name: "unknown token", token: "bad"},
		{name: "single space", token: " "},
		{name: "leading space before a valid token", token: " good"},
		{name: "leading space before an unknown token", token: " bad"},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			review := &authentication.TokenReview{Spec: authentication.TokenReviewSpec{Token: tc.token}}
			obj, err := storage.Create(context.Background(), review, nil, nil)
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			got := obj.(*authentication.TokenReview)
			if got.Status.Authenticated != tc.wantAuthenticated {
				t.Errorf("authenticated: got %v, want %v", got.Status.Authenticated, tc.wantAuthenticated)
			}
			if got.Status.User.Username != tc.wantUsername {
				t.Errorf("username: got %q, want %q", got.Status.User.Username, tc.wantUsername)
			}
		})
	}
}
