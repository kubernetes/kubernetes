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

package server

import (
	"crypto/tls"
	"crypto/x509"
	"fmt"
	"net"
	"net/http"
	"strconv"
	"strings"
	"testing"
	"time"

	"k8s.io/apiserver/pkg/endpoints/metrics"
	"k8s.io/apiserver/pkg/server/dynamiccertificates"
	certutil "k8s.io/client-go/util/cert"
	"k8s.io/component-base/metrics/legacyregistry"
	"k8s.io/component-base/metrics/testutil"
	netutils "k8s.io/utils/net"
)

func TestSecureServingIdentityHeaders(t *testing.T) {
	certPEM, keyPEM, err := certutil.GenerateSelfSignedCertKey("localhost", []net.IP{netutils.ParseIPSloppy("127.0.0.1")}, nil)
	if err != nil {
		t.Fatal(err)
	}
	cert, err := dynamiccertificates.NewStaticCertKeyContent("serving-cert", certPEM, keyPEM)
	if err != nil {
		t.Fatal(err)
	}
	roots := x509.NewCertPool()
	if !roots.AppendCertsFromPEM(certPEM) {
		t.Fatal("failed to add serving certificate to trust roots")
	}

	for _, tc := range []struct {
		name         string
		disableHTTP2 bool
		protocol     int
	}{
		{name: "HTTP/1.1", disableHTTP2: true, protocol: 1},
		{name: "HTTP/2", protocol: 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			listener, err := net.Listen("tcp", "127.0.0.1:0")
			if err != nil {
				t.Fatal(err)
			}
			stopCh := make(chan struct{})
			serving := &SecureServingInfo{Listener: listener, Cert: cert, DisableHTTP2: tc.disableHTTP2}
			stoppedCh, listenerStoppedCh, err := serving.Serve(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Group-Count", strconv.Itoa(len(r.Header.Values("Impersonate-Group"))))
				w.WriteHeader(http.StatusOK)
			}), 5*time.Second, stopCh)
			if err != nil {
				_ = listener.Close()
				t.Fatal(err)
			}
			t.Cleanup(func() {
				close(stopCh)
				<-listenerStoppedCh
				<-stoppedCh
			})

			transport := &http.Transport{
				TLSClientConfig:   &tls.Config{RootCAs: roots},
				ForceAttemptHTTP2: !tc.disableHTTP2,
			}
			defer transport.CloseIdleConnections()
			client := &http.Client{Transport: transport, Timeout: 10 * time.Second}
			for _, count := range []int{1000, maxHeaderValueCount - 50, maxHeaderValueCount + 1} {
				req, err := http.NewRequest(http.MethodGet, "https://"+listener.Addr().String(), nil)
				if err != nil {
					t.Fatal(err)
				}
				for i := range count {
					req.Header.Add("Impersonate-Group", fmt.Sprintf("group-%d", i))
				}
				resp, err := client.Do(req)
				if err != nil {
					t.Fatal(err)
				}
				if err := resp.Body.Close(); err != nil {
					t.Fatal(err)
				}
				if resp.ProtoMajor != tc.protocol {
					t.Errorf("%d headers: protocol = %s, want HTTP/%d", count, resp.Proto, tc.protocol)
				}
				want := http.StatusOK
				if count > maxHeaderValueCount {
					want = http.StatusRequestHeaderFieldsTooLarge
				}
				if resp.StatusCode != want {
					t.Errorf("%d headers: status = %d, want %d", count, resp.StatusCode, want)
				}
				if want == http.StatusOK {
					if got := resp.Header.Get("Group-Count"); got != strconv.Itoa(count) {
						t.Errorf("%d headers: handler received %s group header values", count, got)
					}
				}
			}
		})
	}
}

func TestSecureServingTLSConnectionStateMetric(t *testing.T) {
	certPEM, keyPEM, err := certutil.GenerateSelfSignedCertKey("localhost", []net.IP{netutils.ParseIPSloppy("127.0.0.1")}, nil)
	if err != nil {
		t.Fatal(err)
	}
	cert, err := dynamiccertificates.NewStaticCertKeyContent("serving-cert", certPEM, keyPEM)
	if err != nil {
		t.Fatal(err)
	}
	roots := x509.NewCertPool()
	if !roots.AppendCertsFromPEM(certPEM) {
		t.Fatal("failed to add serving certificate to trust roots")
	}

	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	stopCh := make(chan struct{})
	serving := &SecureServingInfo{Listener: listener, Cert: cert}
	stoppedCh, listenerStoppedCh, err := serving.Serve(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}), 5*time.Second, stopCh)
	if err != nil {
		_ = listener.Close()
		t.Fatal(err)
	}
	t.Cleanup(func() {
		close(stopCh)
		<-listenerStoppedCh
		<-stoppedCh
	})

	metrics.Register()
	metrics.TLSConnectionStateCounter.Reset()
	t.Cleanup(metrics.TLSConnectionStateCounter.Reset)

	for _, tc := range []struct {
		name        string
		version     uint16
		wantVersion string
		curveID     tls.CurveID
	}{
		{name: "TLS 1.2", version: tls.VersionTLS12, wantVersion: "TLS_1.2", curveID: tls.CurveP256},
		{name: "TLS 1.3", version: tls.VersionTLS13, wantVersion: "TLS_1.3", curveID: tls.X25519},
	} {
		t.Run(tc.name, func(t *testing.T) {
			metrics.TLSConnectionStateCounter.Reset()

			transport := &http.Transport{
				TLSClientConfig: &tls.Config{
					RootCAs:          roots,
					MinVersion:       tc.version,
					MaxVersion:       tc.version,
					CurvePreferences: []tls.CurveID{tc.curveID},
				},
			}
			defer transport.CloseIdleConnections()
			client := &http.Client{Transport: transport, Timeout: 10 * time.Second}

			resp, err := client.Get("https://" + listener.Addr().String())
			if err != nil {
				t.Fatal(err)
			}
			if err := resp.Body.Close(); err != nil {
				t.Fatal(err)
			}
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("status = %d, want %d", resp.StatusCode, http.StatusOK)
			}
			if resp.TLS == nil {
				t.Fatal("expected non-nil TLS connection state on response")
			}

			// Go selects the TLS 1.3 cipher suite based on CPU hardware support,
			// so match whichever suite the handshake actually negotiated.
			want := fmt.Sprintf(`
				# HELP apiserver_tls_handshakes_total [ALPHA] Number of TLS handshakes, partitioned by tls_version, curve_id, and cipher_suite. Includes resumed sessions and handshakes recorded before final verification completes.
				# TYPE apiserver_tls_handshakes_total counter
				apiserver_tls_handshakes_total{cipher_suite=%q,curve_id=%q,tls_version=%q} 1
			`, tls.CipherSuiteName(resp.TLS.CipherSuite), tc.curveID.String(), tc.wantVersion)
			if err := testutil.GatherAndCompare(legacyregistry.DefaultGatherer, strings.NewReader(want), "apiserver_tls_handshakes_total"); err != nil {
				t.Fatal(err)
			}
		})
	}
}
