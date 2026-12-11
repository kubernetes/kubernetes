/*
Copyright 2026 The Kubernetes Authors.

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

package cmd

import (
	"bytes"
	"crypto/ed25519"
	"crypto/rand"
	"crypto/x509"
	"encoding/pem"
	"math/big"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"k8s.io/cli-runtime/pkg/genericclioptions"
	"k8s.io/client-go/rest"
)

func testClientCertificatePEM(t *testing.T, from, until time.Time) []byte {
	t.Helper()
	public, private, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	template := &x509.Certificate{SerialNumber: big.NewInt(1), NotBefore: from, NotAfter: until}
	der, err := x509.CreateCertificate(rand.Reader, template, template, public, private)
	if err != nil {
		t.Fatal(err)
	}
	return pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der})
}

func TestClientCertificateWarning(t *testing.T) {
	now := time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC)
	expired := testClientCertificatePEM(t, now.Add(-2*time.Hour), now.Add(-time.Hour))
	future := testClientCertificatePEM(t, now.Add(time.Hour), now.Add(2*time.Hour))
	valid := testClientCertificatePEM(t, now.Add(-time.Hour), now.Add(time.Hour))
	path := filepath.Join(t.TempDir(), "client.crt")
	if err := os.WriteFile(path, expired, 0600); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name    string
		tls     rest.TLSClientConfig
		warning string
	}{
		{"expired file", rest.TLSClientConfig{CertFile: path}, "expired at 2026-01-02T02:04:05Z"},
		{"future data", rest.TLSClientConfig{CertData: future}, "not valid until 2026-01-02T04:04:05Z"},
		{"valid data overrides file", rest.TLSClientConfig{CertData: valid, CertFile: path}, ""},
		{"inspect leaf only", rest.TLSClientConfig{CertData: append(append([]byte(nil), valid...), expired...)}, ""},
		{"no certificate", rest.TLSClientConfig{}, ""},
		{"bad certificate", rest.TLSClientConfig{CertData: []byte("invalid")}, ""},
		{"missing certificate file", rest.TLSClientConfig{CertFile: path + ".missing"}, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := clientCertificateWarning(&rest.Config{TLSClientConfig: tc.tls}, now)
			if (tc.warning == "" && got != "") || (tc.warning != "" && !strings.Contains(got, tc.warning)) {
				t.Errorf("warning = %q, want %q", got, tc.warning)
			}
		})
	}
}

func TestClientCertificateWarningPrintsOnce(t *testing.T) {
	now := time.Now()
	config := &rest.Config{TLSClientConfig: rest.TLSClientConfig{
		CertData: testClientCertificatePEM(t, now.Add(-2*time.Hour), now.Add(-time.Hour)),
	}}
	var stderr bytes.Buffer
	flags := genericclioptions.NewConfigFlags(true).WithWrapConfigFn(func(*rest.Config) *rest.Config { return config })
	addClientCertificateWarning(flags, &stderr)
	for i := 0; i < 2; i++ {
		if got := flags.WrapConfigFn(&rest.Config{}); got != config {
			t.Fatalf("warning hook did not preserve the existing wrapper's result")
		}
	}
	if got := strings.Count(stderr.String(), "Warning: The configured client certificate expired at "); got != 1 {
		t.Errorf("printed %d warnings, want 1: %q", got, stderr.String())
	}
}

func TestClientCertificateWarningPreservesNilWrappedConfig(t *testing.T) {
	var stderr bytes.Buffer
	flags := genericclioptions.NewConfigFlags(true).WithWrapConfigFn(func(*rest.Config) *rest.Config { return nil })
	addClientCertificateWarning(flags, &stderr)
	if got := flags.WrapConfigFn(&rest.Config{}); got != nil || stderr.Len() != 0 {
		t.Fatalf("got config %v and stderr %q; want nil and no warning", got, stderr.String())
	}
}

func TestClientCertificateWarningWithoutStderr(t *testing.T) {
	var wrapped bool
	flags := genericclioptions.NewConfigFlags(true).WithWrapConfigFn(func(config *rest.Config) *rest.Config {
		wrapped = true
		return config
	})
	addClientCertificateWarning(flags, nil)
	now := time.Now()
	config := &rest.Config{TLSClientConfig: rest.TLSClientConfig{
		CertData: testClientCertificatePEM(t, now.Add(-2*time.Hour), now.Add(-time.Hour)),
	}}
	if got := flags.WrapConfigFn(config); got != config || !wrapped {
		t.Fatal("expected the original wrapper to run and preserve the config")
	}
}
