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

package app

import (
	"net"
	"strings"
	"testing"

	"k8s.io/client-go/tools/cache"
	"k8s.io/kubernetes/cmd/kube-apiserver/app/options"
)

func TestRunReleasesDefaultInformerNameOnConfigError(t *testing.T) {
	t.Cleanup(cache.ResetInformerNamesForTesting)
	listener, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = listener.Close() })

	addr := listener.Addr().(*net.TCPAddr)
	opts := options.NewServerRunOptions()
	opts.SecureServing.BindAddress = addr.IP
	opts.SecureServing.BindPort = addr.Port
	opts.SecureServing.ServerCert.CertDirectory = ""
	completed, err := opts.Complete(t.Context())
	if err != nil {
		t.Fatalf("completing options: %v", err)
	}
	if err := Run(t.Context(), completed); err == nil || !strings.Contains(err.Error(), "failed to create listener") {
		t.Fatalf("Run() error = %v, want a listener creation error", err)
	}

	name, err := cache.NewInformerName("kube-apiserver")
	if err != nil {
		t.Fatalf("informer name still reserved after configuration failure: %v", err)
	}
	name.Release()
}
