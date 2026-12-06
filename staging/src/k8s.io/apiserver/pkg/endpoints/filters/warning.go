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
	"fmt"
	"net"
	"net/http"
	"sync"
	"sync/atomic"
	"unicode/utf8"

	utilnet "k8s.io/apimachinery/pkg/util/net"
	utilruntime "k8s.io/apimachinery/pkg/util/runtime"
	"k8s.io/apiserver/pkg/endpoints/responsewriter"
	"k8s.io/apiserver/pkg/warning"
)

// WithWarningRecorder attaches a deduplicating k8s.io/apiserver/pkg/warning#WarningRecorder to the request context.
//
// Warnings may be recorded from any goroutine, including ones that outlive the handler such as
// work abandoned by finisher.FinishRequest. The response headers are not safe for concurrent use,
// so the recorder buffers warnings and only the goroutine serving the request adds them to the
// headers, when the final response starts or the handler returns. Later warnings are dropped.
func WithWarningRecorder(handler http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		recorder := &recorder{}
		defer recorder.commit(w)
		req = req.WithContext(warning.WithWarningRecorder(req.Context(), recorder))
		handler.ServeHTTP(responsewriter.WrapForHTTP1Or2(&warningResponseWriter{ResponseWriter: w, recorder: recorder}), req)
	})
}

var _ http.ResponseWriter = &warningResponseWriter{}
var _ responsewriter.UserProvidedDecorator = &warningResponseWriter{}

// warningResponseWriter commits the recorded warnings when the final response starts.
type warningResponseWriter struct {
	http.ResponseWriter
	recorder *recorder
}

func (w *warningResponseWriter) Unwrap() http.ResponseWriter {
	return w.ResponseWriter
}

func (w *warningResponseWriter) WriteHeader(code int) {
	// 1xx responses other than 101 are interim; warnings go with the final response.
	if code >= http.StatusOK || code == http.StatusSwitchingProtocols {
		w.recorder.commit(w.ResponseWriter)
	}
	w.ResponseWriter.WriteHeader(code)
}

func (w *warningResponseWriter) Write(b []byte) (int, error) {
	w.recorder.commit(w.ResponseWriter)
	return w.ResponseWriter.Write(b)
}

// Flush and Hijack check the inner writer because WrapForHTTP1Or2 returns this decorator
// itself for writers that are neither HTTP/1 nor HTTP/2 response writers.
func (w *warningResponseWriter) Flush() {
	if flusher, ok := w.ResponseWriter.(http.Flusher); ok {
		w.recorder.commit(w.ResponseWriter)
		flusher.Flush()
	}
}

func (w *warningResponseWriter) Hijack() (net.Conn, *bufio.ReadWriter, error) {
	hijacker, ok := w.ResponseWriter.(http.Hijacker)
	if !ok {
		return nil, nil, http.ErrNotSupported
	}
	// an upgrade handshake written after Hijack may still send the headers
	w.recorder.commit(w.ResponseWriter)
	return hijacker.Hijack()
}

var (
	truncateAtTotalRunes = 4 * 1024
	truncateItemRunes    = 256
)

type recordedWarning struct {
	agent string
	text  string
}

type recorder struct {
	// lock guards calls to AddWarning from multiple threads
	lock sync.Mutex

	// recorded tracks whether AddWarning was already called with a given text
	recorded map[string]bool

	// ordered tracks warnings added so they can be replayed and truncated if needed
	ordered []recordedWarning

	// written tracks how many runes of text have been added as warning headers
	written int

	// truncating tracks if we have already exceeded truncateAtTotalRunes and are now truncating warning messages as we add them
	truncating bool

	// headers are the Warning header values to add to the response
	headers []string

	// committed is set once headers have been added to the response; later warnings are dropped.
	// It is atomic so that Write and Flush after the commit, for example on a watch, take no lock.
	committed atomic.Bool
}

// commit adds the recorded warnings to the response headers and stops recording.
// Only the goroutine serving the request calls it.
func (r *recorder) commit(w http.ResponseWriter) {
	if r.committed.Load() {
		return
	}
	r.lock.Lock()
	if r.committed.Load() {
		r.lock.Unlock()
		return
	}
	headers := r.headers
	r.headers, r.recorded, r.ordered = nil, nil, nil
	r.committed.Store(true)
	r.lock.Unlock()

	if len(headers) == 0 {
		return
	}
	h := w.Header()
	for _, header := range headers {
		h.Add("Warning", header)
	}
}

func (r *recorder) AddWarning(agent, text string) {
	// once the response has started, the warning can no longer reach the client
	if len(text) == 0 || r.committed.Load() {
		return
	}

	r.lock.Lock()
	defer r.lock.Unlock()

	if r.committed.Load() {
		return
	}

	// if we've already exceeded our limit and are already truncating, return early
	if r.written >= truncateAtTotalRunes && r.truncating {
		return
	}

	// init if needed
	if r.recorded == nil {
		r.recorded = map[string]bool{}
	}

	// dedupe if already warned
	if r.recorded[text] {
		return
	}
	r.recorded[text] = true
	r.ordered = append(r.ordered, recordedWarning{agent: agent, text: text})

	// truncate on a rune boundary, if needed
	textRuneLength := utf8.RuneCountInString(text)
	if r.truncating && textRuneLength > truncateItemRunes {
		text = string([]rune(text)[:truncateItemRunes])
		textRuneLength = truncateItemRunes
	}

	// compute the header
	header, err := utilnet.NewWarningHeader(299, agent, text)
	if err != nil {
		return
	}

	// if this fits within our limit, or we're already truncating, write and return
	if r.written+textRuneLength <= truncateAtTotalRunes || r.truncating {
		r.written += textRuneLength
		r.headers = append(r.headers, header)
		return
	}

	// otherwise, enable truncation, reset, and replay the existing items as truncated warnings
	r.truncating = true
	r.written = 0
	r.headers = nil
	utilruntime.HandleError(fmt.Errorf("exceeded max warning header size, truncating"))
	for _, w := range r.ordered {
		agent := w.agent
		text := w.text

		textRuneLength := utf8.RuneCountInString(text)
		if textRuneLength > truncateItemRunes {
			text = string([]rune(text)[:truncateItemRunes])
			textRuneLength = truncateItemRunes
		}
		if header, err := utilnet.NewWarningHeader(299, agent, text); err == nil {
			r.written += textRuneLength
			r.headers = append(r.headers, header)
		}
	}
}
