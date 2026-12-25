/*
Copyright 2020 The Kubernetes Authors.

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

package filters

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"net/http/httptrace"
	"net/textproto"
	"reflect"
	"testing"

	"k8s.io/apiserver/pkg/warning"
)

func Test_recorder_AddWarning(t *testing.T) {
	type args struct {
		agent string
		text  string
	}
	tests := []struct {
		name   string
		args   []args
		expect []string
	}{
		{
			name:   "empty",
			args:   []args{},
			expect: nil,
		},
		{
			name:   "empty values",
			args:   []args{{agent: "", text: ""}},
			expect: nil,
		},
		{
			name:   "empty agent",
			args:   []args{{agent: "", text: "mytext"}},
			expect: []string{`299 - "mytext"`},
		},
		{
			name:   "simple",
			args:   []args{{agent: "myagent", text: "mytext"}},
			expect: []string{`299 myagent "mytext"`},
		},
		{
			name: "duplicate text",
			args: []args{
				{agent: "myagent", text: "mytext"},
				{agent: "myagent2", text: "mytext"},
			},
			expect: []string{`299 myagent "mytext"`},
		},
		{
			name: "multiple",
			args: []args{
				{agent: "", text: "mytext1"},
				{agent: "", text: "mytext2"},
				{agent: "", text: "mytext3"},
			},
			expect: []string{
				`299 - "mytext1"`,
				`299 - "mytext2"`,
				`299 - "mytext3"`,
			},
		},

		{
			name:   "invalid agent",
			args:   []args{{agent: "my agent", text: "mytext"}},
			expect: nil,
		},
		{
			name:   "invalid text",
			args:   []args{{agent: "myagent", text: "my\ntext"}},
			expect: nil,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			responseRecorder := httptest.NewRecorder()
			warningRecorder := &recorder{}
			for _, arg := range tt.args {
				warningRecorder.AddWarning(arg.agent, arg.text)
			}
			warningRecorder.commit(responseRecorder)
			if !reflect.DeepEqual(tt.expect, responseRecorder.Header()["Warning"]) {
				t.Errorf("expected\n%#v\ngot\n%#v", tt.expect, responseRecorder.Header()["Warning"])
			}
		})
	}
}

func TestTruncation(t *testing.T) {
	originalTotalRunes, originalItemRunes := truncateAtTotalRunes, truncateItemRunes
	truncateAtTotalRunes, truncateItemRunes = 25, 5
	defer func() {
		truncateAtTotalRunes, truncateItemRunes = originalTotalRunes, originalItemRunes
	}()

	// add items longer than the individual length
	addItems := func(r *recorder) {
		r.AddWarning("", "aaaaaaaaaa")  // long item
		r.AddWarning("-", "aaaaaaaaaa") // duplicate item
		r.AddWarning("", "bb")          // short item
		r.AddWarning("", "ccc")         // short item
		r.AddWarning("", "Iñtërnâtiô")  // long item
	}
	// add an item that exceeds the length and triggers truncation, reducing existing items to 15 runes
	addTruncatingItems := func(r *recorder) {
		r.AddWarning("", "e")          // triggering item, 16 total
		r.AddWarning("", "ffffffffff") // long item to get truncated, 21 total
		r.AddWarning("", "ffffffffff") // duplicate item
		r.AddWarning("", "gggggggggg") // item to get truncated, 26 total
		r.AddWarning("", "h")          // item to get ignored since we're over our limit
	}
	tests := []struct {
		name   string
		add    []func(*recorder)
		expect []string
	}{
		{
			name:   "items are preserved",
			add:    []func(*recorder){addItems},
			expect: []string{`299 - "set by handler"`, `299 - "aaaaaaaaaa"`, `299 - "bb"`, `299 - "ccc"`, `299 - "Iñtërnâtiô"`},
		},
		{
			name:   "existing items are truncated and order preserved",
			add:    []func(*recorder){addItems, addTruncatingItems},
			expect: []string{`299 - "set by handler"`, `299 - "aaaaa"`, `299 - "bb"`, `299 - "ccc"`, `299 - "Iñtër"`, `299 - "e"`, `299 - "fffff"`, `299 - "ggggg"`},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			warningRecorder := &recorder{}
			for _, add := range tt.add {
				add(warningRecorder)
			}
			// truncation applies to recorded warnings, not to ones the handler set itself
			responseRecorder := httptest.NewRecorder()
			responseRecorder.Header().Set("Warning", `299 - "set by handler"`)
			warningRecorder.commit(responseRecorder)
			if e, a := tt.expect, responseRecorder.Header()["Warning"]; !reflect.DeepEqual(e, a) {
				t.Errorf("expected\n%#v\ngot\n%#v", e, a)
			}
		})
	}
}

// The optional interfaces of net/http's HTTP/2 and HTTP/1 response writers, on top of a recorder.
type http2Recorder struct{ *httptest.ResponseRecorder }

func (http2Recorder) CloseNotify() <-chan bool { return nil }

type http1Recorder struct{ http2Recorder }

func (http1Recorder) Hijack() (net.Conn, *bufio.ReadWriter, error) {
	return nil, nil, errors.New("not a real connection")
}

func TestWarningsCommitPoints(t *testing.T) {
	writers := []struct {
		name string
		wrap func(*httptest.ResponseRecorder) http.ResponseWriter
	}{
		{name: "http1", wrap: func(r *httptest.ResponseRecorder) http.ResponseWriter { return http1Recorder{http2Recorder{r}} }},
		{name: "other", wrap: func(r *httptest.ResponseRecorder) http.ResponseWriter { return r }},
	}
	tests := []struct {
		name        string
		handler     func(w http.ResponseWriter, req *http.Request)
		expect      []string
		expectPanic any
	}{
		{
			name: "WriteHeader",
			handler: func(w http.ResponseWriter, req *http.Request) {
				warning.AddWarning(req.Context(), "", "before")
				w.WriteHeader(http.StatusOK)
				warning.AddWarning(req.Context(), "", "after")
			},
			expect: []string{`299 - "before"`},
		},
		{
			name: "WriteHeader 101",
			handler: func(w http.ResponseWriter, req *http.Request) {
				warning.AddWarning(req.Context(), "", "before")
				w.WriteHeader(http.StatusSwitchingProtocols)
				warning.AddWarning(req.Context(), "", "after")
			},
			expect: []string{`299 - "before"`},
		},
		{
			name: "implicit 200 on Write",
			handler: func(w http.ResponseWriter, req *http.Request) {
				warning.AddWarning(req.Context(), "", "before")
				_, _ = w.Write([]byte("body"))
				warning.AddWarning(req.Context(), "", "after")
			},
			expect: []string{`299 - "before"`},
		},
		{
			name: "Flush before WriteHeader",
			handler: func(w http.ResponseWriter, req *http.Request) {
				warning.AddWarning(req.Context(), "", "before")
				w.(http.Flusher).Flush()
				warning.AddWarning(req.Context(), "", "after")
			},
			expect: []string{`299 - "before"`},
		},
		{
			name: "ResponseController Flush",
			handler: func(w http.ResponseWriter, req *http.Request) {
				warning.AddWarning(req.Context(), "", "before")
				if err := http.NewResponseController(w).Flush(); err != nil {
					t.Errorf("unexpected error: %v", err)
				}
				warning.AddWarning(req.Context(), "", "after")
			},
			expect: []string{`299 - "before"`},
		},
		{
			name: "handler returns without writing",
			handler: func(w http.ResponseWriter, req *http.Request) {
				warning.AddWarning(req.Context(), "", "before")
			},
			expect: []string{`299 - "before"`},
		},
		{
			name: "handler panics",
			handler: func(w http.ResponseWriter, req *http.Request) {
				warning.AddWarning(req.Context(), "", "before")
				panic(http.ErrAbortHandler)
			},
			expect:      []string{`299 - "before"`},
			expectPanic: http.ErrAbortHandler,
		},
		{
			name: "Warning header set by the handler",
			handler: func(w http.ResponseWriter, req *http.Request) {
				w.Header().Set("Warning", `299 - "set by handler"`)
				warning.AddWarning(req.Context(), "", "recorded")
				w.WriteHeader(http.StatusOK)
			},
			expect: []string{`299 - "set by handler"`, `299 - "recorded"`},
		},
	}
	for _, writer := range writers {
		for _, tt := range tests {
			t.Run(writer.name+"/"+tt.name, func(t *testing.T) {
				var reqCtx context.Context
				handler := WithWarningRecorder(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
					reqCtx = req.Context()
					tt.handler(w, req)
				}))
				responseRecorder := httptest.NewRecorder()
				func() {
					defer func() {
						if got := recover(); got != tt.expectPanic {
							t.Errorf("expected panic %v, got %v", tt.expectPanic, got)
						}
					}()
					handler.ServeHTTP(writer.wrap(responseRecorder), httptest.NewRequest(http.MethodGet, "/", nil))
				}()
				warning.AddWarning(reqCtx, "", "after the handler returned")

				// Result().Header is the snapshot taken when the response started
				if got := responseRecorder.Result().Header["Warning"]; !reflect.DeepEqual(tt.expect, got) {
					t.Errorf("expected\n%#v\ngot\n%#v", tt.expect, got)
				}
				if got := responseRecorder.Header()["Warning"]; !reflect.DeepEqual(tt.expect, got) {
					t.Errorf("expected no warnings added after the response started, got %#v", got)
				}
			})
		}
	}
}

func TestWarningWriterInterfaces(t *testing.T) {
	// WrapForHTTP1Or2 returns the decorator as is for writers that are neither HTTP/1 nor
	// HTTP/2 ones, so they always appear to be a Flusher and a Hijacker: each forwards if the
	// inner writer supports it, otherwise Flush does nothing and Hijack fails.
	tests := []struct {
		name          string
		writer        func(*httptest.ResponseRecorder) http.ResponseWriter
		closeNotifier bool
		hijacker      bool
		hijackable    bool
		flushes       bool
	}{
		{
			name:          "http1",
			writer:        func(r *httptest.ResponseRecorder) http.ResponseWriter { return http1Recorder{http2Recorder{r}} },
			closeNotifier: true, hijacker: true, hijackable: true, flushes: true,
		},
		{
			name:          "http2",
			writer:        func(r *httptest.ResponseRecorder) http.ResponseWriter { return http2Recorder{r} },
			closeNotifier: true, flushes: true,
		},
		{
			name:     "flusher",
			writer:   func(r *httptest.ResponseRecorder) http.ResponseWriter { return r },
			hijacker: true, flushes: true,
		},
		{
			name:     "bare",
			writer:   func(r *httptest.ResponseRecorder) http.ResponseWriter { return struct{ http.ResponseWriter }{r} },
			hijacker: true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			responseRecorder := httptest.NewRecorder()
			WithWarningRecorder(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
				//nolint:staticcheck // SA1019
				if _, ok := w.(http.CloseNotifier); ok != tt.closeNotifier {
					t.Errorf("expected CloseNotifier %t, got %t", tt.closeNotifier, ok)
				}
				hijacker, ok := w.(http.Hijacker)
				if ok != tt.hijacker {
					t.Errorf("expected Hijacker %t, got %t", tt.hijacker, ok)
				}
				if ok && !tt.hijackable {
					if _, _, err := hijacker.Hijack(); !errors.Is(err, http.ErrNotSupported) {
						t.Errorf("expected ErrNotSupported, got %v", err)
					}
				}
				flusher, ok := w.(http.Flusher)
				if !ok {
					t.Fatal("expected a Flusher")
				}
				flusher.Flush()
				if responseRecorder.Flushed != tt.flushes {
					t.Errorf("expected the inner writer flushed %t, got %t", tt.flushes, responseRecorder.Flushed)
				}
			})).ServeHTTP(tt.writer(responseRecorder), httptest.NewRequest(http.MethodGet, "/", nil))
		})
	}
}

func TestWarningsWithInformationalResponse(t *testing.T) {
	server := httptest.NewServer(WithWarningRecorder(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		warning.AddWarning(req.Context(), "", "before")
		w.WriteHeader(http.StatusEarlyHints)
		warning.AddWarning(req.Context(), "", "between")
		w.WriteHeader(http.StatusOK)
		warning.AddWarning(req.Context(), "", "after")
	})))
	defer server.Close()

	var interimCodes []int
	var interim []string
	trace := &httptrace.ClientTrace{
		Got1xxResponse: func(code int, header textproto.MIMEHeader) error {
			interimCodes = append(interimCodes, code)
			interim = append(interim, header.Values("Warning")...)
			return nil
		},
	}
	req, err := http.NewRequestWithContext(httptrace.WithClientTrace(context.Background(), trace), http.MethodGet, server.URL, nil)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	resp, err := server.Client().Do(req)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	defer func() { _ = resp.Body.Close() }()

	if e := []int{http.StatusEarlyHints}; !reflect.DeepEqual(e, interimCodes) {
		t.Errorf("expected interim responses %v, got %v", e, interimCodes)
	}
	if resp.StatusCode != http.StatusOK {
		t.Errorf("expected %d, got %d", http.StatusOK, resp.StatusCode)
	}
	if len(interim) != 0 {
		t.Errorf("expected no warnings on the interim response, got %#v", interim)
	}
	if e, a := []string{`299 - "before"`, `299 - "between"`}, resp.Header["Warning"]; !reflect.DeepEqual(e, a) {
		t.Errorf("expected\n%#v\ngot\n%#v", e, a)
	}
}

func TestWarningsWithHijackedResponse(t *testing.T) {
	server := httptest.NewServer(WithWarningRecorder(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		warning.AddWarning(req.Context(), "", "before")
		conn, rw, err := http.NewResponseController(w).Hijack()
		if err != nil {
			t.Errorf("unexpected error: %v", err)
			return
		}
		defer func() { _ = conn.Close() }()
		warning.AddWarning(req.Context(), "", "after")
		// send the response headers in the handshake, as httputil.ReverseProxy does for upgrades
		resp := &http.Response{StatusCode: http.StatusSwitchingProtocols, ProtoMajor: 1, ProtoMinor: 1, Header: w.Header()}
		resp.Header.Set("Connection", "Upgrade")
		resp.Header.Set("Upgrade", "test")
		if err := resp.Write(rw); err != nil {
			t.Errorf("unexpected error: %v", err)
		}
		if err := rw.Flush(); err != nil {
			t.Errorf("unexpected error: %v", err)
		}
	})))
	defer server.Close()

	conn, err := net.Dial("tcp", server.Listener.Addr().String())
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	defer func() { _ = conn.Close() }()
	if _, err := fmt.Fprint(conn, "GET / HTTP/1.1\r\nHost: test\r\nConnection: Upgrade\r\nUpgrade: test\r\n\r\n"); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	resp, err := http.ReadResponse(bufio.NewReader(conn), nil)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if resp.StatusCode != http.StatusSwitchingProtocols {
		t.Fatalf("expected %d, got %d", http.StatusSwitchingProtocols, resp.StatusCode)
	}
	if e, a := []string{`299 - "before"`}, resp.Header["Warning"]; !reflect.DeepEqual(e, a) {
		t.Errorf("expected\n%#v\ngot\n%#v", e, a)
	}
}
