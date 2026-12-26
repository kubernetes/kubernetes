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
	"crypto/tls"
	"crypto/x509"
	"encoding/json"
	"encoding/pem"
	"fmt"
	"io"
	"math/big"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"k8s.io/cli-runtime/pkg/genericclioptions"
	"k8s.io/cli-runtime/pkg/genericiooptions"
	"k8s.io/client-go/rest"
	"k8s.io/client-go/tools/clientcmd"
	clientcmdapi "k8s.io/client-go/tools/clientcmd/api"
	"k8s.io/kubectl/pkg/cmd/plugin"
	cmdutil "k8s.io/kubectl/pkg/cmd/util"
)

func testClientCertificatePEM(t *testing.T, from, until time.Time) []byte {
	t.Helper()
	cert, _ := testClientCertificate(t, from, until)
	return cert
}

func testClientCertificate(t *testing.T, from, until time.Time) ([]byte, []byte) {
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
	key, err := x509.MarshalPKCS8PrivateKey(private)
	if err != nil {
		t.Fatal(err)
	}
	return pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der}),
		pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: key})
}

func certificateWithPEMHeaders(t *testing.T, data []byte) []byte {
	t.Helper()
	block, _ := pem.Decode(data)
	if block == nil {
		t.Fatal("no PEM block")
	}
	block.Headers = map[string]string{"Comment": "client leaf"}
	return pem.EncodeToMemory(block)
}

func TestClientCertificateWarning(t *testing.T) {
	now := time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC)
	expired, expiredKey := testClientCertificate(t, now.Add(-2*time.Hour), now.Add(-time.Hour))
	future := testClientCertificatePEM(t, now.Add(time.Hour), now.Add(2*time.Hour))
	valid := testClientCertificatePEM(t, now.Add(-time.Hour), now.Add(time.Hour))
	malformedChain := append(append([]byte(nil), expired...), pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: []byte("invalid DER")})...)
	// TLS parses only the leaf during key-pair loading, so a malformed later
	// certificate does not prevent inspecting the configured leaf.
	if _, err := tls.X509KeyPair(malformedChain, expiredKey); err != nil {
		t.Fatalf("TLS did not accept the configured leaf: %v", err)
	}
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
		{"skip unrelated PEM block", rest.TLSClientConfig{CertData: append(pem.EncodeToMemory(&pem.Block{Type: "OTHER", Bytes: []byte("not certificate")}), expired...)}, "expired at 2026-01-02T02:04:05Z"},
		{"invalid later certificate", rest.TLSClientConfig{CertData: malformedChain}, "expired at 2026-01-02T02:04:05Z"},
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

func TestKubectlClientCertificateWarning(t *testing.T) {
	t.Setenv("KUBERC", "off")
	now := time.Now().UTC().Truncate(time.Second)
	from := now.Add(-2 * time.Hour)
	expired := now.Add(-time.Hour)
	expiryWarning := "Warning: The configured client certificate expired at " + expired.Format(time.RFC3339) + "\n"

	for _, tc := range []struct {
		name           string
		notAfter       time.Time
		source         string
		headers        bool
		chainNotAfter  time.Time
		serverWarning  bool
		unauthorized   bool
		wantStderr     string
		wantExecuteErr string
	}{
		{name: "valid", notAfter: now.Add(time.Hour)},
		{name: "expired", notAfter: expired, wantStderr: expiryWarning},
		{name: "expired regular file", notAfter: expired, source: "file", wantStderr: expiryWarning},
		{name: "expired regular certificate and key files", notAfter: expired, source: "files", wantStderr: expiryWarning},
		{name: "expired after ordinary certificate symlink rotation", notAfter: expired, source: "rotated-symlink", wantStderr: expiryWarning},
		{name: "expired leaf with PEM headers and valid chain", notAfter: expired, headers: true, chainNotAfter: now.Add(time.Hour), wantStderr: expiryWarning},
		{name: "valid leaf with PEM headers and expired chain", notAfter: now.Add(time.Hour), headers: true, chainNotAfter: expired},
		{name: "one-shot certificate file", notAfter: expired, source: "pipe"},
		{name: "no client certificate", source: "none"},
		{name: "exec client certificate", notAfter: expired, source: "exec"},
		{name: "expired with unauthorized response", notAfter: expired, unauthorized: true, wantStderr: expiryWarning},
		{name: "valid with unauthorized response", notAfter: now.Add(time.Hour), unauthorized: true},
		{
			name:           "expired with server warning",
			notAfter:       expired,
			serverWarning:  true,
			wantStderr:     expiryWarning + "Warning: Test API warning\n",
			wantExecuteErr: "1 warning received",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			const response = "ok\n"
			var cert, key []byte
			var leafDER []byte
			if tc.source != "none" {
				cert, key = testClientCertificate(t, from, tc.notAfter)
				block, _ := pem.Decode(cert)
				leafDER = block.Bytes
				if tc.headers {
					cert = certificateWithPEMHeaders(t, cert)
				}
				if !tc.chainNotAfter.IsZero() {
					cert = append(cert, testClientCertificatePEM(t, from, tc.chainNotAfter)...)
				}
			}
			server := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Method != http.MethodGet || r.URL.Path != "/readyz" {
					http.NotFound(w, r)
					return
				}
				if tc.source == "none" {
					if len(r.TLS.PeerCertificates) != 0 {
						t.Error("unexpected TLS client certificate")
					}
				} else if len(r.TLS.PeerCertificates) == 0 || !bytes.Equal(r.TLS.PeerCertificates[0].Raw, leafDER) {
					t.Error("request did not present the configured leaf certificate")
				}
				if tc.unauthorized {
					w.Header().Set("Content-Type", "application/json")
					w.WriteHeader(http.StatusUnauthorized)
					fmt.Fprint(w, `{"kind":"Status","apiVersion":"v1","status":"Failure","message":"client credentials rejected","reason":"Unauthorized","code":401}`)
					return
				}
				if tc.serverWarning {
					w.Header().Set("Warning", `299 - "Test API warning"`)
				}
				fmt.Fprint(w, response)
			}))
			server.TLS = &tls.Config{ClientAuth: tls.RequestClientCert}
			server.StartTLS()
			defer server.Close()

			config := clientcmdapi.NewConfig()
			config.Clusters["test"] = &clientcmdapi.Cluster{
				Server:                   server.URL,
				CertificateAuthorityData: pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: server.Certificate().Raw}),
			}
			auth := &clientcmdapi.AuthInfo{}
			switch tc.source {
			case "none":
				auth.Token = "test-token"
			case "file", "files", "rotated-symlink":
				certPath := filepath.Join(t.TempDir(), "client.crt")
				if err := os.WriteFile(certPath, cert, 0600); err != nil {
					t.Fatal(err)
				}
				auth.ClientCertificate = certPath
				if tc.source == "rotated-symlink" {
					if runtime.GOOS != "linux" {
						t.Skip("requires Unix-style atomic symlink replacement")
					}
					dir := t.TempDir()
					previous := filepath.Join(dir, "previous.crt")
					if err := os.WriteFile(previous, testClientCertificatePEM(t, from, now.Add(time.Hour)), 0600); err != nil {
						t.Fatal(err)
					}
					linkPath := filepath.Join(dir, "client.crt")
					if err := os.Symlink(previous, linkPath); err != nil {
						t.Fatal(err)
					}
					replacement := filepath.Join(dir, "replacement.crt")
					if err := os.Symlink(certPath, replacement); err != nil {
						t.Fatal(err)
					}
					if err := os.Rename(replacement, linkPath); err != nil {
						t.Fatal(err)
					}
					auth.ClientCertificate = linkPath
				}
				if tc.source == "files" {
					keyPath := filepath.Join(t.TempDir(), "client.key")
					if err := os.WriteFile(keyPath, key, 0600); err != nil {
						t.Fatal(err)
					}
					auth.ClientKey = keyPath
				} else {
					auth.ClientKeyData = key
				}
			case "pipe":
				if runtime.GOOS != "linux" {
					t.Skip("requires Linux /proc/self/fd")
				}
				reader, writer, err := os.Pipe()
				if err != nil {
					t.Fatal(err)
				}
				defer reader.Close()
				if _, err := writer.Write(cert); err != nil {
					writer.Close()
					t.Fatal(err)
				}
				if err := writer.Close(); err != nil {
					t.Fatal(err)
				}
				auth.ClientCertificate = fmt.Sprintf("/proc/self/fd/%d", reader.Fd())
				auth.ClientKeyData = key
			case "exec":
				executable, err := os.Executable()
				if err != nil {
					t.Fatal(err)
				}
				credential, err := json.Marshal(map[string]interface{}{
					"apiVersion": "client.authentication.k8s.io/v1",
					"kind":       "ExecCredential",
					"status": map[string]string{
						"clientCertificateData": string(cert),
						"clientKeyData":         string(key),
					},
				})
				if err != nil {
					t.Fatal(err)
				}
				auth.Exec = &clientcmdapi.ExecConfig{
					APIVersion:      "client.authentication.k8s.io/v1",
					Command:         executable,
					Args:            []string{"-test.run=^TestClientCertificateWarningExecCredential$"},
					InteractiveMode: clientcmdapi.NeverExecInteractiveMode,
					Env:             []clientcmdapi.ExecEnvVar{{Name: "KUBECTL_TEST_CLIENT_CERTIFICATE_CREDENTIAL", Value: string(credential)}},
				}
			default:
				auth.ClientCertificateData, auth.ClientKeyData = cert, key
			}
			config.AuthInfos["test"] = auth
			config.Contexts["test"] = &clientcmdapi.Context{Cluster: "test", AuthInfo: "test"}
			config.CurrentContext = "test"
			path := filepath.Join(t.TempDir(), "kubeconfig")
			if err := clientcmd.WriteToFile(*config, path); err != nil {
				t.Fatal(err)
			}

			streams, _, stdout, stderr := genericiooptions.NewTestIOStreams()
			t.Cleanup(func() { rest.SetDefaultWarningHandlerWithContext(rest.WarningLogger{}) })
			args := []string{"--kubeconfig", path, "--warnings-as-errors", "get", "--raw", "/readyz"}
			command := NewDefaultKubectlCommandWithArgs(KubectlOptions{
				PluginHandler: NewDefaultPluginHandler(plugin.ValidPluginFilenamePrefixes),
				Arguments:     append([]string{"kubectl"}, args...),
				ConfigFlags:   defaultConfigFlags().WithWarningPrinter(streams),
				IOStreams:     streams,
			})
			command.SilenceErrors = true
			command.SilenceUsage = true
			command.SetArgs(args)
			var fatalMessage string
			var fatalCode int
			cmdutil.BehaviorOnFatal(func(message string, code int) {
				fatalMessage, fatalCode = message, code
			})
			defer cmdutil.DefaultBehaviorOnFatal()
			err := command.Execute()
			if tc.unauthorized {
				if fatalCode != 1 || fatalMessage != "error: You must be logged in to the server (client credentials rejected)" {
					t.Errorf("fatal = (%q, %d), want unchanged unauthorized error and exit code 1", fatalMessage, fatalCode)
				}
			} else if fatalCode != 0 {
				t.Errorf("unexpected fatal = (%q, %d)", fatalMessage, fatalCode)
			}
			if tc.wantExecuteErr == "" && err != nil || tc.wantExecuteErr != "" && (err == nil || err.Error() != tc.wantExecuteErr) {
				t.Errorf("Execute() error = %v, want %q", err, tc.wantExecuteErr)
			}
			wantStdout := response
			if tc.unauthorized {
				wantStdout = ""
			}
			if got := stdout.String(); got != wantStdout {
				t.Errorf("stdout = %q, want %q", got, wantStdout)
			}
			if got := stderr.String(); got != tc.wantStderr {
				t.Errorf("stderr = %q, want %q", got, tc.wantStderr)
			}
		})
	}
}

// TestClientCertificateWarningExecCredential is run as an exec credential plugin
// by the kubectl command test.
func TestClientCertificateWarningExecCredential(t *testing.T) {
	if credential := os.Getenv("KUBECTL_TEST_CLIENT_CERTIFICATE_CREDENTIAL"); credential != "" {
		fmt.Fprint(os.Stdout, credential)
		os.Exit(0)
	}
}

// Model a pathname changing after the warning's preliminary regular-file check.
// The opener deliberately changes a regular certificate symlink to a real pipe
// before opening it, so the test does not depend on racing filesystem changes.
func TestClientCertificateWarningRejectsReplacedFile(t *testing.T) {
	if runtime.GOOS != "linux" {
		t.Skip("requires Linux /proc/self/fd")
	}
	for _, tc := range []struct {
		name string
		open func(string) (*os.File, error)
	}{
		{"platform opener", openClientCertificateFile},
		{"opened descriptor", os.Open},
	} {
		t.Run(tc.name, func(t *testing.T) {
			now := time.Now()
			cert := testClientCertificatePEM(t, now.Add(-2*time.Hour), now.Add(-time.Hour))
			dir := t.TempDir()
			regular := filepath.Join(dir, "original.crt")
			if err := os.WriteFile(regular, cert, 0600); err != nil {
				t.Fatal(err)
			}
			path := filepath.Join(dir, "client.crt")
			if err := os.Symlink(regular, path); err != nil {
				t.Fatal(err)
			}
			reader, writer, err := os.Pipe()
			if err != nil {
				t.Fatal(err)
			}
			defer reader.Close()
			if _, err := writer.Write(cert); err != nil {
				writer.Close()
				t.Fatal(err)
			}
			if err := writer.Close(); err != nil {
				t.Fatal(err)
			}
			data, err := readClientCertificateFile(path, func(name string) (*os.File, error) {
				replacement := filepath.Join(dir, "replacement.crt")
				if err := os.Symlink(fmt.Sprintf("/proc/self/fd/%d", reader.Fd()), replacement); err != nil {
					return nil, err
				}
				if err := os.Rename(replacement, name); err != nil {
					return nil, err
				}
				return tc.open(name)
			})
			if err != nil {
				t.Fatal(err)
			}
			if len(data) != 0 {
				t.Errorf("diagnostic read %d bytes from the replaced certificate stream", len(data))
			}
			got, err := io.ReadAll(reader)
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(got, cert) {
				t.Errorf("transport stream lost data: got %d bytes, want %d", len(got), len(cert))
			}
		})
	}
}
