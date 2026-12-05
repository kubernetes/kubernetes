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

package options

import (
	"crypto"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/mldsa"
	"crypto/rsa"
	"crypto/tls"
	"net"
	"os"
	"strings"
	"testing"

	"k8s.io/apiserver/pkg/server"
	"k8s.io/client-go/rest"
	certutil "k8s.io/client-go/util/cert"
	netutils "k8s.io/utils/net"
)

func TestValidateSelfSignedKeyAlgorithm(t *testing.T) {
	testCases := []struct {
		name          string
		algorithm     string
		minTLSVersion string
		wantErr       string
	}{
		{name: "unset"},
		{name: "RSA-3072", algorithm: "RSA-3072"},
		{name: "ECDSA-P384", algorithm: "ECDSA-P384"},
		{name: "unknown", algorithm: "Ed25519", wantErr: `unsupported key algorithm "Ed25519"`},
		{name: "ML-DSA without min version", algorithm: "ML-DSA-65", wantErr: "requires --tls-min-version=VersionTLS13"},
		{name: "ML-DSA with TLS 1.2", algorithm: "ML-DSA-65", minTLSVersion: "VersionTLS12", wantErr: "requires --tls-min-version=VersionTLS13"},
		{name: "ML-DSA with TLS 1.3", algorithm: "ML-DSA-65", minTLSVersion: "VersionTLS13"},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			s := NewSecureServingOptions()
			s.SelfSignedKeyAlgorithm = tc.algorithm
			s.MinTLSVersion = tc.minTLSVersion
			errs := s.Validate()
			if tc.wantErr == "" {
				if len(errs) != 0 {
					t.Fatalf("unexpected errors: %v", errs)
				}
				return
			}
			if len(errs) != 1 || !strings.Contains(errs[0].Error(), tc.wantErr) {
				t.Fatalf("expected one error containing %q, got %v", tc.wantErr, errs)
			}
		})
	}
}

func TestMaybeDefaultWithSelfSignedCertsKeyAlgorithm(t *testing.T) {
	testCases := []struct {
		algorithm string
		check     func(t *testing.T, pub crypto.PublicKey)
	}{
		{
			algorithm: "",
			check: func(t *testing.T, pub crypto.PublicKey) {
				if k, ok := pub.(*rsa.PublicKey); !ok || k.N.BitLen() != 2048 {
					t.Errorf("expected RSA-2048 key, got %T", pub)
				}
			},
		},
		{
			algorithm: "RSA-3072",
			check: func(t *testing.T, pub crypto.PublicKey) {
				if k, ok := pub.(*rsa.PublicKey); !ok || k.N.BitLen() != 3072 {
					t.Errorf("expected RSA-3072 key, got %T", pub)
				}
			},
		},
		{
			algorithm: "ECDSA-P384",
			check: func(t *testing.T, pub crypto.PublicKey) {
				if k, ok := pub.(*ecdsa.PublicKey); !ok || k.Curve != elliptic.P384() {
					t.Errorf("expected ECDSA P-384 key, got %T", pub)
				}
			},
		},
		{
			algorithm: "ML-DSA-65",
			check: func(t *testing.T, pub crypto.PublicKey) {
				if k, ok := pub.(*mldsa.PublicKey); !ok || k.Parameters() != mldsa.MLDSA65() {
					t.Errorf("expected ML-DSA-65 key, got %T", pub)
				}
			},
		},
	}
	for _, tc := range testCases {
		t.Run("algorithm="+tc.algorithm, func(t *testing.T) {
			s := NewSecureServingOptions()
			s.ServerCert.CertDirectory = t.TempDir()
			s.SelfSignedKeyAlgorithm = tc.algorithm
			if err := s.MaybeDefaultWithSelfSignedCerts("localhost", nil, nil); err != nil {
				t.Fatal(err)
			}

			certPEM, err := os.ReadFile(s.ServerCert.CertKey.CertFile)
			if err != nil {
				t.Fatal(err)
			}
			keyPEM, err := os.ReadFile(s.ServerCert.CertKey.KeyFile)
			if err != nil {
				t.Fatal(err)
			}
			// Proves the key file on disk matches the certificate and is loadable.
			if _, err := tls.X509KeyPair(certPEM, keyPEM); err != nil {
				t.Fatalf("generated cert/key pair does not load: %v", err)
			}
			certs, err := certutil.ParseCertsPEM(certPEM)
			if err != nil {
				t.Fatal(err)
			}
			tc.check(t, certs[0].PublicKey)
		})
	}
}

// TestLoopbackMLDSAHandshake checks that the loopback client config can complete
// a TLS handshake against an ML-DSA loopback certificate.
func TestLoopbackMLDSAHandshake(t *testing.T) {
	secureServingInfo := &server.SecureServingInfo{}
	var loopbackClientConfig *rest.Config

	s := (&SecureServingOptions{
		BindAddress:            netutils.ParseIPSloppy("127.0.0.1"),
		MinTLSVersion:          "VersionTLS13",
		SelfSignedKeyAlgorithm: "ML-DSA-65",
	}).WithLoopback()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = ln.Close() }()
	s.Listener = ln
	s.BindPort = ln.Addr().(*net.TCPAddr).Port

	if err := s.ApplyTo(&secureServingInfo, &loopbackClientConfig); err != nil {
		t.Fatal(err)
	}

	certPEM, keyPEM := secureServingInfo.SNICerts[0].CurrentCertKeyContent()
	serverCert, err := tls.X509KeyPair(certPEM, keyPEM)
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := serverCert.PrivateKey.(*mldsa.PrivateKey); !ok {
		t.Fatalf("expected ML-DSA loopback key, got %T", serverCert.PrivateKey)
	}

	clientTLS, err := rest.TLSConfigFor(loopbackClientConfig)
	if err != nil {
		t.Fatal(err)
	}

	clientConn, serverConn := net.Pipe()
	defer func() { _ = clientConn.Close() }()
	defer func() { _ = serverConn.Close() }()

	serverErr := make(chan error, 1)
	go func() {
		serverErr <- tls.Server(serverConn, &tls.Config{
			Certificates: []tls.Certificate{serverCert},
			MinVersion:   tls.VersionTLS13,
		}).Handshake()
	}()

	client := tls.Client(clientConn, clientTLS)
	if err := client.Handshake(); err != nil {
		t.Fatalf("client handshake: %v", err)
	}
	if err := <-serverErr; err != nil {
		t.Fatalf("server handshake: %v", err)
	}
	if _, ok := client.ConnectionState().PeerCertificates[0].PublicKey.(*mldsa.PublicKey); !ok {
		t.Fatal("expected the client to verify an ML-DSA certificate")
	}
}
