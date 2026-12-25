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

package portforward

import (
	"context"
	"encoding/binary"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"
	"time"

	"golang.org/x/net/websocket"
	"k8s.io/streaming/pkg/httpstream/wsstream"
)

func TestV4Options(t *testing.T) {
	tests := map[string]struct {
		url           string
		websocket     bool
		expectedOpts  *V4Options
		expectedError string
	}{
		"non-ws request": {
			url:          "http://example.com",
			expectedOpts: &V4Options{},
		},
		"missing port": {
			url:           "http://example.com",
			websocket:     true,
			expectedError: `query parameter "port" is required`,
		},
		"unable to parse port": {
			url:           "http://example.com?port=abc",
			websocket:     true,
			expectedError: `unable to parse "abc" as a port: strconv.ParseUint: parsing "abc": invalid syntax`,
		},
		"negative port": {
			url:           "http://example.com?port=-1",
			websocket:     true,
			expectedError: `unable to parse "-1" as a port: strconv.ParseUint: parsing "-1": invalid syntax`,
		},
		"one port": {
			url:       "http://example.com?port=80",
			websocket: true,
			expectedOpts: &V4Options{
				Ports: []int32{80},
			},
		},
		"multiple ports": {
			url:       "http://example.com?port=80,90,100",
			websocket: true,
			expectedOpts: &V4Options{
				Ports: []int32{80, 90, 100},
			},
		},
		"multiple port": {
			url:       "http://example.com?port=80&port=90",
			websocket: true,
			expectedOpts: &V4Options{
				Ports: []int32{80, 90},
			},
		},
	}
	for name, test := range tests {
		req, err := http.NewRequest(http.MethodGet, test.url, nil)
		if err != nil {
			t.Errorf("%s: invalid url %q err=%q", name, test.url, err)
			continue
		}
		if test.websocket {
			req.Header.Set("Connection", "Upgrade")
			req.Header.Set("Upgrade", "websocket")
		}
		opts, err := NewV4Options(req)
		if len(test.expectedError) > 0 {
			if err == nil {
				t.Errorf("%s: expected err=%q, but it was nil", name, test.expectedError)
			}
			if e, a := test.expectedError, err.Error(); e != a {
				t.Errorf("%s: expected err=%q, got %q", name, e, a)
			}
			continue
		}
		if err != nil {
			t.Errorf("%s: unexpected error %v", name, err)
			continue
		}
		if !reflect.DeepEqual(test.expectedOpts, opts) {
			t.Errorf("%s: expected options %#v, got %#v", name, test.expectedOpts, err)
		}
	}
}

func TestServeWebSocketPortForwardCancelsContextOnClose(t *testing.T) {
	pfStarted := make(chan struct{})
	ctxCanceled := make(chan struct{})
	forwarder := &funcPortForwarder{
		fn: func(ctx context.Context, name string, uid string, port int32, stream io.ReadWriteCloser) error {
			close(pfStarted)
			<-ctx.Done()
			close(ctxCanceled)
			return ctx.Err()
		},
	}

	serverDone := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		defer close(serverDone)
		opts, err := NewV4Options(req)
		if err != nil {
			t.Errorf("NewV4Options failed: %v", err)
			return
		}
		ServePortForward(w, req, forwarder, "pod", "uid", opts, 0, 10*time.Second, SupportedProtocols)
	}))
	defer server.Close()

	wsURL := strings.Replace(server.URL, "http://", "ws://", 1) + "?port=8080"
	cfg, err := websocket.NewConfig(wsURL, "http://127.0.0.1/")
	if err != nil {
		t.Fatal(err)
	}
	cfg.Protocol = []string{"v4." + wsstream.ChannelWebSocketProtocol}
	wsConn, err := websocket.DialConfig(cfg)
	if err != nil {
		t.Fatal(err)
	}

	// Drain the two 2-byte port preambles.
	for range 2 {
		var msg []byte
		if err := websocket.Message.Receive(wsConn, &msg); err != nil {
			t.Fatalf("failed reading preamble: %v", err)
		}
		if len(msg) < 3 || binary.LittleEndian.Uint16(msg[1:]) != 8080 {
			t.Fatalf("unexpected preamble: %v", msg)
		}
	}

	select {
	case <-pfStarted:
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for PortForward to start")
	}

	if err := wsConn.Close(); err != nil {
		t.Fatal(err)
	}

	select {
	case <-ctxCanceled:
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for WebSocket PortForward context cancellation")
	}

	select {
	case <-serverDone:
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for ServePortForward to return")
	}
}
