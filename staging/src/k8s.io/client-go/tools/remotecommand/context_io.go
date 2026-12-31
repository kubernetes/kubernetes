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

package remotecommand

import (
	"context"
	"io"
	"sync"
)

// contextWriter serializes WriteContext and lets the caller wait until an
// in-flight write has returned.
type contextWriter struct {
	ctx    context.Context
	writer ContextWriter
	mu     sync.Mutex
}

func (w *contextWriter) Write(p []byte) (int, error) {
	w.mu.Lock()
	defer w.mu.Unlock()

	if err := w.ctx.Err(); err != nil {
		return 0, err
	}
	return w.writer.WriteContext(w.ctx, p)
}

func (w *contextWriter) wait() {
	w.mu.Lock()
	w.mu.Unlock()
}

// prepareContextWriters wraps Stdout and Stderr if they implement ContextWriter.
func prepareContextWriters(ctx context.Context, options *StreamOptions) (cancel context.CancelFunc, wait func()) {
	streamCtx, cancel := context.WithCancel(ctx)
	stdout, waitStdout := wrapContextWriter(streamCtx, options.Stdout)
	stderr, waitStderr := wrapContextWriter(streamCtx, options.Stderr)

	options.Stdout = stdout
	options.Stderr = stderr

	return cancel, func() {
		waitStdout()
		waitStderr()
	}
}

// wrapContextWriter returns writer unchanged when it does not implement ContextWriter.
// The returned wait function is then a no-op.
func wrapContextWriter(ctx context.Context, writer io.Writer) (io.Writer, func()) {
	cw, ok := writer.(ContextWriter)
	if !ok {
		return writer, func() {}
	}

	wrapped := &contextWriter{ctx: ctx, writer: cw}
	return wrapped, wrapped.wait
}
