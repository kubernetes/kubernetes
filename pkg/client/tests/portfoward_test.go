/*
Copyright 2015 The Kubernetes Authors.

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

package tests

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"k8s.io/apimachinery/pkg/util/proxy"
	apiserverproxy "k8s.io/apiserver/pkg/util/proxy"
	restclient "k8s.io/client-go/rest"
	. "k8s.io/client-go/tools/portforward"
	"k8s.io/client-go/transport/spdy"
	"k8s.io/cri-streaming/pkg/streaming/portforward"
	streamhttp "k8s.io/streaming/pkg/httpstream"
	"k8s.io/streaming/pkg/httpstream/wsstream"
)

// fakePortForwarder simulates port forwarding for testing. It implements
// portforward.PortForwarder.
type fakePortForwarder struct {
	lock sync.Mutex
	// stores data expected from the stream per port
	expected map[int32]string
	// stores data received from the stream per port
	received map[int32]string
	// data to be sent to the stream per port
	send map[int32]string
}

var _ portforward.PortForwarder = &fakePortForwarder{}

func (pf *fakePortForwarder) PortForward(_ context.Context, name string, uid string, port int32, stream io.ReadWriteCloser) error {
	defer stream.Close()

	// read from the client
	received := make([]byte, len(pf.expected[port]))
	n, err := stream.Read(received)
	if err != nil {
		return fmt.Errorf("error reading from client for port %d: %v", port, err)
	}
	if n != len(pf.expected[port]) {
		return fmt.Errorf("unexpected length read from client for port %d: got %d, expected %d. data=%q", port, n, len(pf.expected[port]), string(received))
	}

	// store the received content
	pf.lock.Lock()
	pf.received[port] = string(received)
	pf.lock.Unlock()

	// send the hardcoded data to the client
	io.Copy(stream, strings.NewReader(pf.send[port]))

	return nil
}

// fakePortForwardServer creates an HTTP server that can handle port forwarding
// requests.
func fakePortForwardServer(t *testing.T, testName string, serverSends, expectedFromClient map[int32]string) http.HandlerFunc {
	return http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		pf := &fakePortForwarder{
			expected: expectedFromClient,
			received: make(map[int32]string),
			send:     serverSends,
		}
		portforward.ServePortForward(w, req, pf, "pod", "uid", nil, 0, 10*time.Second, portforward.SupportedProtocols)

		for port, expected := range expectedFromClient {
			actual, ok := pf.received[port]
			if !ok {
				t.Errorf("%s: server didn't receive any data for port %d", testName, port)
				continue
			}

			if expected != actual {
				t.Errorf("%s: server expected to receive %q, got %q for port %d", testName, expected, actual, port)
			}
		}

		for port, actual := range pf.received {
			if _, ok := expectedFromClient[port]; !ok {
				t.Errorf("%s: server unexpectedly received %q for port %d", testName, actual, port)
			}
		}
	})
}

func TestForwardPorts(t *testing.T) {
	tests := map[string]struct {
		ports       []string
		clientSends map[int32]string
		serverSends map[int32]string
	}{
		"forward 1 port with no data either direction": {
			ports: []string{":5000"},
		},
		"forward 2 ports with bidirectional data": {
			ports: []string{":5001", ":6000"},
			clientSends: map[int32]string{
				5001: "abcd",
				6000: "ghij",
			},
			serverSends: map[int32]string{
				5001: "1234",
				6000: "5678",
			},
		},
	}

	for testName, test := range tests {
		t.Run(testName, func(t *testing.T) {
			server := httptest.NewServer(fakePortForwardServer(t, testName, test.serverSends, test.clientSends))
			defer server.Close()

			transport, upgrader, err := spdy.RoundTripperFor(&restclient.Config{})
			if err != nil {
				t.Fatal(err)
			}
			url, _ := url.Parse(server.URL)
			dialer := spdy.NewDialer(upgrader, &http.Client{Transport: transport}, "POST", url)

			stopChan := make(chan struct{}, 1)
			readyChan := make(chan struct{})

			pf, err := New(dialer, test.ports, stopChan, readyChan, os.Stdout, os.Stderr)
			if err != nil {
				t.Fatalf("%s: unexpected error calling New: %v", testName, err)
			}

			doneChan := make(chan error)
			go func() {
				doneChan <- pf.ForwardPorts()
			}()
			<-pf.Ready

			forwardedPorts, err := pf.GetPorts()
			if err != nil {
				t.Fatal(err)
			}

			remoteToLocalMap := map[int32]int32{}
			for _, forwardedPort := range forwardedPorts {
				remoteToLocalMap[int32(forwardedPort.Remote)] = int32(forwardedPort.Local)
			}

			clientSend := func(port int32, data string) error {
				clientConn, err := net.Dial("tcp", fmt.Sprintf("localhost:%d", remoteToLocalMap[port]))
				if err != nil {
					return fmt.Errorf("%s: error dialing %d: %s", testName, port, err)

				}
				defer clientConn.Close()

				n, err := clientConn.Write([]byte(data))
				if err != nil && err != io.EOF {
					return fmt.Errorf("%s: Error sending data '%s': %s", testName, data, err)
				}
				if n == 0 {
					return fmt.Errorf("%s: unexpected write of 0 bytes", testName)
				}
				b := make([]byte, 4)
				_, err = clientConn.Read(b)
				if err != nil && err != io.EOF {
					return fmt.Errorf("%s: Error reading data: %s", testName, err)
				}
				if !bytes.Equal([]byte(test.serverSends[port]), b) {
					return fmt.Errorf("%s: expected to read '%s', got '%s'", testName, test.serverSends[port], b)
				}
				return nil
			}
			for port, data := range test.clientSends {
				if err := clientSend(port, data); err != nil {
					t.Error(err)
				}
			}
			// tell r.ForwardPorts to stop
			close(stopChan)

			// wait for r.ForwardPorts to actually return
			err = <-doneChan
			if err != nil {
				t.Errorf("%s: unexpected error: %s", testName, err)
			}
		})
	}

}

func TestForwardPortsReturnsErrorWhenAllBindsFailed(t *testing.T) {
	server := httptest.NewServer(fakePortForwardServer(t, "allBindsFailed", nil, nil))
	defer server.Close()

	transport, upgrader, err := spdy.RoundTripperFor(&restclient.Config{})
	if err != nil {
		t.Fatal(err)
	}
	url, _ := url.Parse(server.URL)
	dialer := spdy.NewDialer(upgrader, &http.Client{Transport: transport}, "POST", url)

	stopChan1 := make(chan struct{}, 1)
	defer close(stopChan1)
	readyChan1 := make(chan struct{})

	pf1, err := New(dialer, []string{":5555"}, stopChan1, readyChan1, os.Stdout, os.Stderr)
	if err != nil {
		t.Fatalf("error creating pf1: %v", err)
	}
	go pf1.ForwardPorts()
	<-pf1.Ready

	forwardedPorts, err := pf1.GetPorts()
	if err != nil {
		t.Fatal(err)
	}
	if len(forwardedPorts) != 1 {
		t.Fatalf("expected 1 forwarded port, got %#v", forwardedPorts)
	}
	duplicateSpec := fmt.Sprintf("%d:%d", forwardedPorts[0].Local, forwardedPorts[0].Remote)

	stopChan2 := make(chan struct{}, 1)
	readyChan2 := make(chan struct{})
	pf2, err := New(dialer, []string{duplicateSpec}, stopChan2, readyChan2, os.Stdout, os.Stderr)
	if err != nil {
		t.Fatalf("error creating pf2: %v", err)
	}
	if err := pf2.ForwardPorts(); err == nil {
		t.Fatal("expected non-nil error for pf2.ForwardPorts")
	}
}

func TestForwardPortsWebSocketV4Framing(t *testing.T) {
	const testPort int32 = 5001
	const clientPayload = "abcd"
	const serverPayload = "1234"

	done := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		defer close(done)

		opts, err := portforward.NewV4Options(req)
		if err != nil {
			t.Errorf("failed to build v4 options: %v", err)
			return
		}

		pf := &fakePortForwarder{
			expected: map[int32]string{testPort: clientPayload},
			received: make(map[int32]string),
			send:     map[int32]string{testPort: serverPayload},
		}
		portforward.ServePortForward(w, req, pf, "pod", "uid", opts, 0, 10*time.Second, portforward.SupportedProtocols)

		got, ok := pf.received[testPort]
		if !ok {
			t.Errorf("server did not receive data for port %d", testPort)
			return
		}
		if got != clientPayload {
			t.Errorf("server expected %q, got %q for port %d", clientPayload, got, testPort)
		}
	}))
	defer server.Close()

	wsURL := strings.Replace(server.URL, "http://", "ws://", 1) + fmt.Sprintf("?port=%d", testPort)
	dialer := &websocket.Dialer{
		Subprotocols: []string{"v4." + wsstream.ChannelWebSocketProtocol},
	}
	conn, _, err := dialer.Dial(wsURL, nil)
	if err != nil {
		t.Fatalf("websocket dial failed: %v", err)
	}
	defer conn.Close()

	expectedPortBytes := make([]byte, 2)
	binary.LittleEndian.PutUint16(expectedPortBytes, uint16(testPort))

	seenDataPreamble := false
	seenErrorPreamble := false
	for !(seenDataPreamble && seenErrorPreamble) {
		_, frame, err := conn.ReadMessage()
		if err != nil {
			t.Fatalf("failed reading websocket preamble frame: %v", err)
		}
		if len(frame) == 0 {
			continue
		}
		channel := frame[0]
		payload := frame[1:]
		switch channel {
		case 0:
			if !bytes.Equal(expectedPortBytes, payload) {
				t.Fatalf("unexpected data-channel preamble payload: %q", payload)
			}
			seenDataPreamble = true
		case 1:
			if !bytes.Equal(expectedPortBytes, payload) {
				t.Fatalf("unexpected error-channel preamble payload: %q", payload)
			}
			seenErrorPreamble = true
		}
	}

	frame := append([]byte{0}, []byte(clientPayload)...)
	if err := conn.WriteMessage(websocket.BinaryMessage, frame); err != nil {
		t.Fatalf("failed writing data frame: %v", err)
	}

	gotServerPayload := false
	for !gotServerPayload {
		_, frame, err := conn.ReadMessage()
		if err != nil {
			t.Fatalf("failed reading websocket response frame: %v", err)
		}
		if len(frame) == 0 {
			continue
		}
		if frame[0] != 0 {
			continue
		}
		if bytes.Equal(frame[1:], []byte(serverPayload)) {
			gotServerPayload = true
		}
	}

	if err := conn.Close(); err != nil {
		t.Fatalf("failed closing websocket connection: %v", err)
	}

	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("timeout waiting for websocket portforward handler to complete")
	}
}

type callbackPortForwarder struct {
	fn func(ctx context.Context, name string, uid string, port int32, stream io.ReadWriteCloser) error
}

func (f *callbackPortForwarder) PortForward(ctx context.Context, name string, uid string, port int32, stream io.ReadWriteCloser) error {
	return f.fn(ctx, name, uid, port, stream)
}

func startPortForwarderForTest(t *testing.T, useWebSocketTunnel bool, pf portforward.PortForwarder) (*PortForwarder, uint16, chan struct{}, chan error) {
	t.Helper()

	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		portforward.ServePortForward(w, req, pf, "pod", "uid", nil, 0, 10*time.Second, portforward.SupportedProtocols)
	}))
	t.Cleanup(backend.Close)

	targetURL, err := url.Parse(backend.URL)
	if err != nil {
		t.Fatal(err)
	}

	var dialer streamhttp.Dialer
	if useWebSocketTunnel {
		upgradeHandler := proxy.NewUpgradeAwareHandler(targetURL, http.DefaultTransport, false, true, nil)
		tunnelServer := httptest.NewServer(apiserverproxy.NewTunnelingHandler(upgradeHandler))
		t.Cleanup(tunnelServer.Close)

		tunnelURL, err := url.Parse(tunnelServer.URL)
		if err != nil {
			t.Fatal(err)
		}
		dialer, err = NewSPDYOverWebsocketDialerForStreaming(tunnelURL, &restclient.Config{})
		if err != nil {
			t.Fatal(err)
		}
	} else {
		transport, upgrader, err := spdy.RoundTripperFor(&restclient.Config{})
		if err != nil {
			t.Fatal(err)
		}
		dialer = spdy.NewDialerForStreaming(upgrader, &http.Client{Transport: transport}, http.MethodPost, targetURL)
	}

	stopChan := make(chan struct{})
	readyChan := make(chan struct{})
	fw, err := NewForStreaming(dialer, []string{":8080"}, stopChan, readyChan, io.Discard, io.Discard)
	if err != nil {
		t.Fatal(err)
	}

	doneChan := make(chan error, 1)
	go func() {
		doneChan <- fw.ForwardPorts()
	}()
	select {
	case <-fw.Ready:
	case err := <-doneChan:
		t.Fatalf("ForwardPorts exited before ready: %v", err)
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for PortForwarder ready")
	}

	ports, err := fw.GetPorts()
	if err != nil || len(ports) != 1 {
		t.Fatalf("GetPorts failed: ports=%v err=%v", ports, err)
	}
	return fw, ports[0].Local, stopChan, doneChan
}

func TestPortForwardHalfCloseAndCancellation(t *testing.T) {
	for _, useWebSocketTunnel := range []bool{false, true} {
		mode := "spdy"
		if useWebSocketTunnel {
			mode = "websocket-tunnel"
		}
		t.Run(mode, func(t *testing.T) {
			t.Run("half-close delivers delayed reply", func(t *testing.T) {
				pf := &callbackPortForwarder{
					fn: func(ctx context.Context, name string, uid string, port int32, stream io.ReadWriteCloser) error {
						defer stream.Close()
						data, err := io.ReadAll(stream)
						if err != nil {
							return err
						}
						// Simulate a server that replies after observing client EOF.
						time.Sleep(50 * time.Millisecond)
						_, err = stream.Write(append([]byte("got "), data...))
						return err
					},
				}

				_, localPort, stopChan, doneChan := startPortForwarderForTest(t, useWebSocketTunnel, pf)
				defer func() {
					close(stopChan)
					if err := <-doneChan; err != nil {
						t.Errorf("ForwardPorts returned unexpected error: %v", err)
					}
				}()

				addr, err := net.ResolveTCPAddr("tcp", fmt.Sprintf("127.0.0.1:%d", localPort))
				if err != nil {
					t.Fatal(err)
				}
				conn, err := net.DialTCP("tcp", nil, addr)
				if err != nil {
					t.Fatal(err)
				}
				defer conn.Close()

				if _, err := conn.Write([]byte("hello")); err != nil {
					t.Fatal(err)
				}
				if err := conn.CloseWrite(); err != nil {
					t.Fatal(err)
				}

				reply, err := io.ReadAll(conn)
				if err != nil {
					t.Fatalf("ReadAll failed: %v", err)
				}
				if string(reply) != "got hello" {
					t.Fatalf("expected %q, got %q", "got hello", string(reply))
				}
			})

			t.Run("closed client stops writing server without killing port-forwarder", func(t *testing.T) {
				writingStopped := make(chan error, 1)
				pf := &callbackPortForwarder{
					fn: func(ctx context.Context, name string, uid string, port int32, stream io.ReadWriteCloser) error {
						defer stream.Close()
						data, err := io.ReadAll(stream)
						if err != nil {
							return err
						}
						if string(data) == "ping" {
							_, err = stream.Write([]byte("pong"))
							return err
						}

						deadline := time.Now().Add(5 * time.Second)
						for time.Now().Before(deadline) {
							if _, err := stream.Write([]byte("line\n")); err != nil {
								writingStopped <- err
								return err
							}
							select {
							case <-ctx.Done():
								writingStopped <- ctx.Err()
								return ctx.Err()
							case <-time.After(5 * time.Millisecond):
							}
						}
						err = fmt.Errorf("server kept writing after client closed")
						writingStopped <- err
						return err
					},
				}

				_, localPort, stopChan, doneChan := startPortForwarderForTest(t, useWebSocketTunnel, pf)
				defer func() {
					close(stopChan)
					if err := <-doneChan; err != nil {
						t.Errorf("ForwardPorts returned unexpected error: %v", err)
					}
				}()

				addr, err := net.ResolveTCPAddr("tcp", fmt.Sprintf("127.0.0.1:%d", localPort))
				if err != nil {
					t.Fatal(err)
				}
				conn, err := net.DialTCP("tcp", nil, addr)
				if err != nil {
					t.Fatal(err)
				}
				if _, err := conn.Write([]byte("stream")); err != nil {
					t.Fatal(err)
				}
				if err := conn.Close(); err != nil {
					t.Fatal(err)
				}

				select {
				case err := <-writingStopped:
					if err == nil {
						t.Fatal("expected writing server to stop with an error")
					}
				case <-time.After(5 * time.Second):
					t.Fatal("timed out waiting for writing server to stop after client closed")
				}

				// PortForwarder must remain healthy for subsequent connections.
				conn2, err := net.DialTCP("tcp", nil, addr)
				if err != nil {
					t.Fatalf("second dial failed: %v", err)
				}
				defer conn2.Close()
				if _, err := conn2.Write([]byte("ping")); err != nil {
					t.Fatal(err)
				}
				if err := conn2.CloseWrite(); err != nil {
					t.Fatal(err)
				}
				reply, err := io.ReadAll(conn2)
				if err != nil {
					t.Fatalf("second connection ReadAll failed: %v", err)
				}
				if string(reply) != "pong" {
					t.Fatalf("expected %q, got %q", "pong", string(reply))
				}
			})

			t.Run("closing port-forwarder cancels holding server context", func(t *testing.T) {
				holdingStarted := make(chan struct{})
				holdingCanceled := make(chan struct{})
				pf := &callbackPortForwarder{
					fn: func(ctx context.Context, name string, uid string, port int32, stream io.ReadWriteCloser) error {
						defer stream.Close()
						if _, err := io.ReadAll(stream); err != nil {
							return err
						}
						close(holdingStarted)
						<-ctx.Done()
						close(holdingCanceled)
						return ctx.Err()
					},
				}

				_, localPort, stopChan, doneChan := startPortForwarderForTest(t, useWebSocketTunnel, pf)

				conn, err := net.Dial("tcp", fmt.Sprintf("127.0.0.1:%d", localPort))
				if err != nil {
					t.Fatal(err)
				}
				if _, err := conn.Write([]byte("hold")); err != nil {
					t.Fatal(err)
				}
				if err := conn.Close(); err != nil {
					t.Fatal(err)
				}

				select {
				case <-holdingStarted:
				case <-time.After(5 * time.Second):
					t.Fatal("timed out waiting for holding server to observe EOF")
				}

				close(stopChan)
				select {
				case err := <-doneChan:
					if err != nil {
						t.Fatalf("ForwardPorts returned unexpected error: %v", err)
					}
				case <-time.After(5 * time.Second):
					t.Fatal("timed out waiting for ForwardPorts to stop")
				}

				select {
				case <-holdingCanceled:
				case <-time.After(5 * time.Second):
					t.Fatal("timed out waiting for holding server context cancellation")
				}
			})
		})
	}
}
