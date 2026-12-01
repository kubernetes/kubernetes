/*
Copyright 2022 The Kubernetes Authors.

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

package tracing

import (
	"bytes"
	"context"
	encodingjson "encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"regexp"
	"runtime"
	"slices"
	"strings"
	"sync"
	"testing"
	"testing/slogtest"
	"time"

	"github.com/go-logr/logr"
	"github.com/go-logr/zapr"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	oteltrace "go.opentelemetry.io/otel/trace"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	logsjson "k8s.io/component-base/logs/json"
	"k8s.io/klog/v2"
	"k8s.io/klog/v2/ktesting"
	"k8s.io/klog/v2/textlogger"
	utiltrace "k8s.io/utils/trace"
)

func init() {
	klog.InitFlags(flag.CommandLine)
	_ = flag.CommandLine.Lookup("logtostderr").Value.Set("false")
	_ = flag.CommandLine.Lookup("v").Value.Set("2")
}

func TestOpenTelemetryTracing(t *testing.T) {
	// Setup OpenTelemetry for testing
	fakeRecorder := tracetest.NewSpanRecorder()
	otelTracer := trace.NewTracerProvider(trace.WithSpanProcessor(fakeRecorder)).Tracer(instrumentationScope)

	func() {
		ctx := context.Background()
		// Create a parent OpenTelemetry span
		ctx, span := otelTracer.Start(ctx, "parent otel span")
		defer span.End()

		// Creates a child span
		_, tr := Start(ctx, "frobber", attribute.String("foo", "bar"))
		defer tr.End(10 * time.Second)

		time.Sleep(5 * time.Millisecond)
		// Add one event to the frobber span
		tr.AddEvent("reticulated splines", attribute.Bool("should I do it?", false)) // took 5ms
		time.Sleep(10 * time.Millisecond)

		// Add error event to the frobber span
		tr.RecordError(fmt.Errorf("something went wrong"))

		// Ensure setting context with span makes the next span a child
		ctx = ContextWithSpan(context.Background(), tr)

		// Add another event to the frobber span after getting the span from context
		SpanFromContext(ctx).AddEvent("sequenced particles", attribute.Int("inches in foot", 12)) // took 10ms

		// Creates a nested child span
		_, tr = Start(ctx, "nested child span")
		defer tr.End(10 * time.Second)
	}()

	output := fakeRecorder.Ended()
	if len(output) != 3 {
		t.Fatalf("got %d; expected len(output) == 3", len(output))
	}
	// Nested child span is ended first
	nestedChild := output[0]
	if nestedChild.Name() != "nested child span" {
		t.Fatalf("got %s; expected nestedChild.Name() == nested child span", nestedChild.Name())
	}
	// Child span is ended second
	child := output[1]
	if !nestedChild.Parent().Equal(child.SpanContext()) {
		t.Errorf("got child: %v, parent: %v; expected child.Parent() == parent.SpanContext()", nestedChild.Parent(), child.SpanContext())
	}
	if child.Name() != "frobber" {
		t.Errorf("got %s; expected child.Name() == frobber", child.Name())
	}
	if len(child.Attributes()) != 1 {
		t.Errorf("got attributes %v; expected one attribute in child.Attributes()", child.Attributes())
	}
	if len(child.Events()) != 3 {
		t.Errorf("got events %v; expected 2 events in child.Events()", child.Events())
	}
	if child.Events()[0].Name != "reticulated splines" {
		t.Errorf("got event %v; expected child.Events()[0].Name == reticulated splines", child.Events()[0])
	}
	if len(child.Events()[0].Attributes) != 1 {
		t.Errorf("got event %v; expected 1 attribute in child.Events()[0].Attributes", child.Events()[0])
	}
	if child.Events()[1].Name != "exception" {
		t.Errorf("got event %v; expected child.Events()[1].Name == something went wrong", child.Events()[1])
	}
	if len(child.Events()[1].Attributes) != 2 {
		t.Errorf("got event %#v; expected 2 attribute in child.Events()[1].Attributes", child.Events()[1])
	}
	if child.Events()[2].Name != "sequenced particles" {
		t.Errorf("got event %v; expected child.Events()[2].Name == sequenced particles", child.Events()[2])
	}
	if len(child.Events()[2].Attributes) != 1 {
		t.Errorf("got event %v; expected 1 attribute in child.Events()[2].Attributes", child.Events()[2])
	}
	// Parent span is ended last
	parent := output[2]
	if !child.Parent().Equal(parent.SpanContext()) {
		t.Fatalf("got child: %v, parent: %v; expected child.Parent() == parent.SpanContext()", child.Parent(), parent.SpanContext())
	}
	if parent.Name() != "parent otel span" {
		t.Fatalf("got %s; expected parent.Name() == parent otel span", parent.Name())
	}
	if len(parent.Attributes()) != 0 {
		t.Fatalf("got attributes %v; expected empty parent.Attributes()", parent.Attributes())
	}
}

func TestUtilTracing(t *testing.T) {
	var buf bytes.Buffer
	klog.SetOutput(&buf)

	ctx := context.Background()
	// Create a utiltracing span
	tr0 := utiltrace.New("parent utiltrace span")
	ctx = utiltrace.ContextWithTrace(ctx, tr0)

	// Creates a child span
	_, tr1 := Start(ctx, "frobber", attribute.String("foo", "bar"))

	time.Sleep(5 * time.Millisecond)
	// Add one event to the frobber span
	tr1.AddEvent("reticulated splines", attribute.Bool("should I do it?", false)) // took 5ms

	time.Sleep(10 * time.Millisecond)

	// Ensure setting context with span makes the next span a child
	ctx = ContextWithSpan(context.Background(), tr1)

	// Add another event to the frobber span after getting the span from context
	SpanFromContext(ctx).AddEvent("sequenced particles", attribute.Int("inches in foot", 12)) // took 10ms

	// Creates a nested child span
	_, tr2 := Start(ctx, "nested child span")
	// always log
	tr2.End(0 * time.Second)
	tr1.End(0 * time.Second)

	// Since all traces are nested, no logging should have occurred yet
	if buf.String() != "" {
		t.Errorf("child traces were printed out before the parent span completed: %v", buf.String())
	}

	// Now, end the parent span to cause logging to occur
	tr0.Log()

	expected := []string{
		`"frobber" foo:bar`,
		`---"reticulated splines" should I do it?:false`,
		`---"sequenced particles" inches in foot:12`,
		`"nested child span"`,
		`"parent utiltrace span"`,
	}
	for _, msg := range expected {
		if !strings.Contains(buf.String(), msg) {
			t.Errorf("\nMsg %q not found in log: \n%v\n", msg, buf.String())
		}
	}
}

func TestContextNoPanic(t *testing.T) {
	ctx := context.Background()
	// Make sure calling functions on spans from context doesn't panic
	SpanFromContext(ctx).AddEvent("foo")
	SpanFromContext(ctx).End(time.Minute)
	_ = ContextWithSpan(ctx, nil)
	_ = ContextWithSpanLogger(ctx, nil)
}

var logHeaderRe = regexp.MustCompile(`([IE])[[:digit:]]{4} [[:digit:]]{2}:[[:digit:]]{2}:[[:digit:]]{2}\.[[:digit:]]{6}\] `)

func TestContextualLoggingWithTracing(t *testing.T) {
	var buffer ktesting.BufferTL
	baseLogger, ctx := ktesting.NewTestContext(&buffer)

	// 1. Log without a span in context
	klog.FromContext(ctx).Info("no span")

	// 2. Log with an unsampled span
	unsampledTP := trace.NewTracerProvider(trace.WithSampler(trace.NeverSample()))
	unsampledCtx, unsampledSpan := unsampledTP.Tracer(instrumentationScope).Start(ctx, "unsampled parent")
	unsampledCtx = ContextWithSpanLogger(unsampledCtx, unsampledSpan)
	unsampledChildCtx, unsampledChild := Start(unsampledCtx, "unsampled child")
	klog.FromContext(unsampledChildCtx).Info("unsampled span")
	unsampledChild.End(10 * time.Second)
	unsampledSpan.End()

	// 3. Log with sampled HTTP handler and nested spans
	fakeRecorder := tracetest.NewSpanRecorder()
	sampledTP := trace.NewTracerProvider(
		trace.WithSampler(trace.AlwaysSample()),
		trace.WithSpanProcessor(fakeRecorder),
	)

	handler := WithTracing(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		reqCtx := r.Context()
		klog.FromContext(reqCtx).Info("in http handler")

		childCtx, childSpan := Start(reqCtx, "child operation")
		defer childSpan.End(10 * time.Second)
		klog.FromContext(childCtx).Info("in child span")

		// Verify ContextWithSpan also attaches the span logger to a fresh context with baseLogger
		transferredCtx := ContextWithSpan(klog.NewContext(context.Background(), baseLogger), childSpan)
		klog.FromContext(transferredCtx).Info("in transferred context")
	}), sampledTP, "http-request")

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, "http://example.com/api/v1/pods", nil)
	if err != nil {
		t.Fatalf("failed to create request: %v", err)
	}
	handler.ServeHTTP(httptest.NewRecorder(), req)

	ended := fakeRecorder.Ended()
	if len(ended) != 2 {
		t.Fatalf("expected 2 ended spans, got %d", len(ended))
	}
	childRecorded := ended[0]
	httpRecorded := ended[1]
	traceID := httpRecorded.SpanContext().TraceID().String()
	httpSpanID := httpRecorded.SpanContext().SpanID().String()
	childSpanID := childRecorded.SpanContext().SpanID().String()

	actual := logHeaderRe.ReplaceAllString(buffer.String(), "${1}xxx] ")
	expected := fmt.Sprintf(`Ixxx] no span
Ixxx] unsampled span
Ixxx] in http handler trace_id=%q span_id=%q
Ixxx] in child span trace_id=%q span_id=%q
Ixxx] in transferred context trace_id=%q span_id=%q
`, traceID, httpSpanID, traceID, childSpanID, traceID, childSpanID)

	if actual != expected {
		t.Errorf("unexpected log output:\ngot:\n%s\nwant:\n%s", actual, expected)
	}
}

func TestContextualLoggingNoopWithSampledTraceparent(t *testing.T) {
	var buffer ktesting.BufferTL
	_, ctx := ktesting.NewTestContext(&buffer)

	handler := WithTracing(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		klog.FromContext(r.Context()).Info("in noop handler")
		childCtx, childSpan := Start(r.Context(), "child")
		defer childSpan.End(10 * time.Second)
		klog.FromContext(childCtx).Info("in noop child")
	}), NewNoopTracerProvider(), "http-request")

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, "http://example.com/api/v1/pods", nil)
	if err != nil {
		t.Fatalf("failed to create request: %v", err)
	}
	req.Header.Set("traceparent", "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01")
	handler.ServeHTTP(httptest.NewRecorder(), req)

	output := buffer.String()
	if strings.Contains(output, "trace_id=") || strings.Contains(output, "span_id=") {
		t.Errorf("expected noop provider with sampled traceparent not to log trace_id or span_id, got:\n%s", output)
	}
	if !strings.Contains(output, "in noop handler") || !strings.Contains(output, "in noop child") {
		t.Errorf("expected handler and child log messages, got:\n%s", output)
	}
}

func TestContextualLoggingNestedAndTransition(t *testing.T) {
	sampledRecorder := tracetest.NewSpanRecorder()
	sampledTP := trace.NewTracerProvider(
		trace.WithSampler(trace.AlwaysSample()),
		trace.WithSpanProcessor(sampledRecorder),
	)
	unsampledTP := trace.NewTracerProvider(
		trace.WithSampler(trace.NeverSample()),
	)

	for _, format := range []string{"text", "json"} {
		t.Run(format, func(t *testing.T) {
			var buf bytes.Buffer
			var baseLogger klog.Logger
			if format == "text" {
				baseLogger = textlogger.NewLogger(textlogger.NewConfig(textlogger.Output(&buf)))
			} else {
				baseLogger, _ = logsjson.NewJSONLogger(0, zapcore.AddSync(&buf), nil, nil)
			}
			baseCtx := klog.NewContext(context.Background(), baseLogger)

			// Outer sampled span
			outerCtx, outerSpan := sampledTP.Tracer(instrumentationScope).Start(baseCtx, "outer")
			outerCtx = ContextWithSpanLogger(outerCtx, outerSpan)

			// Add intermediate contextual logger values and name after outer span
			enrichedCtx := klog.NewContext(outerCtx, klog.LoggerWithName(klog.LoggerWithValues(klog.FromContext(outerCtx), "req", "r1"), "sub"))

			// Inner sampled span (nested child)
			innerCtx, innerSpan := Start(enrichedCtx, "inner")
			_, _, infoLine, _ := runtime.Caller(0)
			klog.FromContext(innerCtx).Info("in inner span", "extra", "val")
			infoLine++

			_, _, errLine, _ := runtime.Caller(0)
			klog.FromContext(innerCtx).Error(errors.New("boom"), "error in inner span", "extra", "errval")
			errLine++

			// Transition from sampled -> unsampled (e.g. WithNewRoot unsampled span)
			unsampledCtx, unsampledSpan := unsampledTP.Tracer(instrumentationScope).Start(innerCtx, "unsampled-root", oteltrace.WithNewRoot())
			unsampledCtx = ContextWithSpanLogger(unsampledCtx, unsampledSpan)
			_, _, unsampledLine, _ := runtime.Caller(0)
			klog.FromContext(unsampledCtx).Info("in unsampled root")
			unsampledLine++
			klog.FromContext(unsampledCtx).Error(errors.New("unsampled-boom"), "error in unsampled root")

			// Transition back from unsampled -> sampled
			resumedCtx, resumedSpan := sampledTP.Tracer(instrumentationScope).Start(unsampledCtx, "resumed-root", oteltrace.WithNewRoot())
			resumedCtx = ContextWithSpanLogger(resumedCtx, resumedSpan)
			klog.FromContext(resumedCtx).Info("in resumed root")

			// Verify outerCtx was not mutated by inner/unsampled transitions
			klog.FromContext(outerCtx).Info("back in outer span")

			resumedSpan.End()
			unsampledSpan.End()
			innerSpan.End(10 * time.Second)
			outerSpan.End()

			lines := strings.Split(strings.TrimSpace(buf.String()), "\n")
			if len(lines) != 6 {
				t.Fatalf("expected 6 log lines, got %d:\n%s", len(lines), buf.String())
			}

			outerSC := outerSpan.SpanContext()
			innerSC := innerSpan.otelSpan.SpanContext()
			resumedSC := resumedSpan.SpanContext()

			if format == "json" {
				checkJSONLine := func(idx int, wantMsg string, wantCaller string, wantTraceID, wantSpanID string, wantEnriched bool) {
					t.Helper()
					line := lines[idx]
					wantCount := 0
					if wantTraceID != "" {
						wantCount = 1
					}
					if got := strings.Count(line, `"trace_id"`); got != wantCount {
						t.Errorf("line %d: expected %d trace_id occurrences, got %d: %s", idx, wantCount, got, line)
					}
					if got := strings.Count(line, `"span_id"`); got != wantCount {
						t.Errorf("line %d: expected %d span_id occurrences, got %d: %s", idx, wantCount, got, line)
					}
					var entry map[string]any
					if err := encodingjson.Unmarshal([]byte(line), &entry); err != nil {
						t.Fatalf("line %d: invalid JSON: %v\n%s", idx, err, line)
					}
					if entry["msg"] != wantMsg {
						t.Errorf("line %d: msg=%v, want %q", idx, entry["msg"], wantMsg)
					}
					if wantCaller != "" && !strings.HasSuffix(fmt.Sprint(entry["caller"]), wantCaller) {
						t.Errorf("line %d: caller=%v, want suffix %q", idx, entry["caller"], wantCaller)
					}
					if wantTraceID != "" {
						if entry["trace_id"] != wantTraceID || entry["span_id"] != wantSpanID {
							t.Errorf("line %d: got trace_id=%v span_id=%v, want %q / %q", idx, entry["trace_id"], entry["span_id"], wantTraceID, wantSpanID)
						}
					}
					if wantEnriched {
						if entry["req"] != "r1" || entry["logger"] != "sub" {
							t.Errorf("line %d: expected req=r1 and logger=sub to be preserved, got %s", idx, line)
						}
					}
				}
				checkJSONLine(0, "in inner span", fmt.Sprintf("tracing_test.go:%d", infoLine), innerSC.TraceID().String(), innerSC.SpanID().String(), true)
				checkJSONLine(1, "error in inner span", fmt.Sprintf("tracing_test.go:%d", errLine), innerSC.TraceID().String(), innerSC.SpanID().String(), true)
				checkJSONLine(2, "in unsampled root", fmt.Sprintf("tracing_test.go:%d", unsampledLine), "", "", true)
				checkJSONLine(3, "error in unsampled root", "", "", "", true)
				checkJSONLine(4, "in resumed root", "", resumedSC.TraceID().String(), resumedSC.SpanID().String(), true)
				checkJSONLine(5, "back in outer span", "", outerSC.TraceID().String(), outerSC.SpanID().String(), false)
			} else {
				checkTextLine := func(idx int, wantCaller string, wantTraceID, wantSpanID string, wantEnriched bool) {
					t.Helper()
					line := lines[idx]
					if wantCaller != "" && !strings.Contains(line, wantCaller) {
						t.Errorf("line %d: expected caller %q, got %s", idx, wantCaller, line)
					}
					if wantTraceID == "" {
						if strings.Contains(line, "trace_id=") || strings.Contains(line, "span_id=") {
							t.Errorf("line %d: expected no trace_id/span_id, got %s", idx, line)
						}
					} else {
						if strings.Count(line, "trace_id=") != 1 || strings.Count(line, "span_id=") != 1 {
							t.Errorf("line %d: expected 1 trace_id and 1 span_id, got %s", idx, line)
						}
						if !strings.Contains(line, fmt.Sprintf("trace_id=%q", wantTraceID)) || !strings.Contains(line, fmt.Sprintf("span_id=%q", wantSpanID)) {
							t.Errorf("line %d: expected trace_id=%q span_id=%q, got %s", idx, wantTraceID, wantSpanID, line)
						}
					}
					if wantEnriched {
						if !strings.Contains(line, `req="r1"`) || !strings.Contains(line, `logger="sub"`) {
							t.Errorf("line %d: expected req=\"r1\" and logger=\"sub\" to be preserved, got %s", idx, line)
						}
					}
				}
				checkTextLine(0, fmt.Sprintf("tracing_test.go:%d", infoLine), innerSC.TraceID().String(), innerSC.SpanID().String(), true)
				checkTextLine(1, fmt.Sprintf("tracing_test.go:%d", errLine), innerSC.TraceID().String(), innerSC.SpanID().String(), true)
				checkTextLine(2, fmt.Sprintf("tracing_test.go:%d", unsampledLine), "", "", true)
				checkTextLine(3, "", "", "", true)
				checkTextLine(4, "", resumedSC.TraceID().String(), resumedSC.SpanID().String(), true)
				checkTextLine(5, "", outerSC.TraceID().String(), outerSC.SpanID().String(), false)
			}
		})
	}
}

type recordOnlySampler struct{}

func (recordOnlySampler) ShouldSample(trace.SamplingParameters) trace.SamplingResult {
	return trace.SamplingResult{Decision: trace.RecordOnly}
}

func (recordOnlySampler) Description() string { return "recordOnlySampler" }

func TestSpanLogSinkEdgeCases(t *testing.T) {
	sampledTP := trace.NewTracerProvider(trace.WithSampler(trace.AlwaysSample()))

	t.Run("nil span clears active span logger", func(t *testing.T) {
		var buf bytes.Buffer
		baseCtx := klog.NewContext(context.Background(), textlogger.NewLogger(textlogger.NewConfig(textlogger.Output(&buf))))
		ctx, span := sampledTP.Tracer(instrumentationScope).Start(baseCtx, "outer")
		defer span.End()
		ctx = ContextWithSpanLogger(ctx, span)
		ctx = ContextWithSpanLogger(ctx, nil)
		klog.FromContext(ctx).Info("after nil span")
		if out := buf.String(); strings.Contains(out, "trace_id=") || strings.Contains(out, "span_id=") {
			t.Errorf("expected nil span to clear trace_id/span_id, got: %s", out)
		}
		if ContextWithSpanLogger(nil, nil) != nil { //nolint:staticcheck // intentionally verifying nil-ctx safety
			t.Errorf("expected nil context to return nil")
		}
	})

	t.Run("record-only span does not attach IDs", func(t *testing.T) {
		var buf bytes.Buffer
		baseCtx := klog.NewContext(context.Background(), textlogger.NewLogger(textlogger.NewConfig(textlogger.Output(&buf))))
		recordOnlyTP := trace.NewTracerProvider(trace.WithSampler(recordOnlySampler{}))
		ctx, span := recordOnlyTP.Tracer(instrumentationScope).Start(baseCtx, "record-only")
		defer span.End()
		if !span.IsRecording() || span.SpanContext().IsSampled() {
			t.Fatalf("expected recording=true sampled=false, got recording=%v sampled=%v", span.IsRecording(), span.SpanContext().IsSampled())
		}
		ctx = ContextWithSpanLogger(ctx, span)
		klog.FromContext(ctx).Info("record only")
		if out := buf.String(); strings.Contains(out, "trace_id=") || strings.Contains(out, "span_id=") {
			t.Errorf("expected record-only span not to log trace_id/span_id, got: %s", out)
		}
	})

	t.Run("discard logger with nil sink does not panic", func(t *testing.T) {
		discardCtx := klog.NewContext(context.Background(), logr.Discard())
		ctx, span := sampledTP.Tracer(instrumentationScope).Start(discardCtx, "discard")
		defer span.End()
		ctx = ContextWithSpanLogger(ctx, span)
		klog.FromContext(ctx).Info("discarded")
	})

	t.Run("vmodule and WithCallDepth/WithCallStackHelper preserve caller attribution", func(t *testing.T) {
		var buf bytes.Buffer
		cfg := textlogger.NewConfig(textlogger.Output(&buf))
		if err := cfg.VModule().Set("tracing_test=5"); err != nil {
			t.Fatalf("failed to set vmodule: %v", err)
		}
		baseCtx := klog.NewContext(context.Background(), textlogger.NewLogger(cfg))
		ctx, span := sampledTP.Tracer(instrumentationScope).Start(baseCtx, "vmodule")
		defer span.End()
		ctx = ContextWithSpanLogger(ctx, span)

		logViaHelper := func(l klog.Logger, msg string) {
			helper, l := l.WithCallStackHelper()
			helper()
			l.V(5).Info(msg)
		}
		_, _, callLine, _ := runtime.Caller(0)
		logViaHelper(klog.FromContext(ctx), "vmodule message")
		callLine++

		out := buf.String()
		wantCaller := fmt.Sprintf("tracing_test.go:%d", callLine)
		if !strings.Contains(out, "vmodule message") || !strings.Contains(out, wantCaller) {
			t.Errorf("expected vmodule message with caller %q, got:\n%s", wantCaller, out)
		}
		if !strings.Contains(out, fmt.Sprintf("trace_id=%q", span.SpanContext().TraceID().String())) {
			t.Errorf("expected trace_id in vmodule output, got:\n%s", out)
		}
	})

	t.Run("slog round-trip does not race or corrupt caller depth", func(t *testing.T) {
		for _, format := range []string{"text", "json"} {
			t.Run(format, func(t *testing.T) {
				var mu sync.Mutex
				var buf bytes.Buffer
				syncWriter := &lockedBuffer{mu: &mu, buf: &buf}
				var baseLogger klog.Logger
				if format == "text" {
					baseLogger = textlogger.NewLogger(textlogger.NewConfig(textlogger.Output(syncWriter)))
				} else {
					baseLogger, _ = logsjson.NewJSONLogger(0, zapcore.AddSync(syncWriter), nil, nil)
				}
				baseCtx := klog.NewContext(context.Background(), baseLogger)
				parentCtx, parentSpan := sampledTP.Tracer(instrumentationScope).Start(baseCtx, "parent")
				defer parentSpan.End()
				parentCtx = ContextWithSpanLogger(parentCtx, parentSpan)
				childCtx, childSpan := Start(parentCtx, "child")
				defer childSpan.End(10 * time.Second)

				var wg sync.WaitGroup
				wg.Add(2)
				go func() {
					defer wg.Done()
					for i := range 20 {
						klog.FromContext(parentCtx).Info("parent log", "i", i)
					}
				}()
				go func() {
					defer wg.Done()
					for i := range 20 {
						roundTripped := logr.FromSlogHandler(logr.ToSlogHandler(klog.FromContext(childCtx)))
						roundTripped.Info("round-tripped log", "i", i)
					}
				}()
				wg.Wait()

				_, _, checkLine, _ := runtime.Caller(0)
				klog.FromContext(parentCtx).Info("post-roundtrip check")
				checkLine++

				mu.Lock()
				out := buf.String()
				mu.Unlock()
				wantCaller := fmt.Sprintf("tracing_test.go:%d", checkLine)
				if !strings.Contains(out, wantCaller) {
					t.Errorf("expected caller %q after slog round-trip, got:\n%s", wantCaller, out)
				}
			})
		}
	})
}

type lockedBuffer struct {
	mu  *sync.Mutex
	buf *bytes.Buffer
}

func (l *lockedBuffer) Write(p []byte) (int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.buf.Write(p)
}

type ctxInspectSlogHandler struct {
	slog.Handler
	enabledCtxKey any
	handleCtxKey  any
	sawEnabledVal any
	sawHandleVal  any
}

func (h *ctxInspectSlogHandler) Enabled(ctx context.Context, level slog.Level) bool {
	if ctx != nil {
		h.sawEnabledVal = ctx.Value(h.enabledCtxKey)
	}
	return h.Handler.Enabled(ctx, level)
}

func (h *ctxInspectSlogHandler) Handle(ctx context.Context, r slog.Record) error {
	if ctx != nil {
		h.sawHandleVal = ctx.Value(h.handleCtxKey)
	}
	return h.Handler.Handle(ctx, r)
}

func (h *ctxInspectSlogHandler) WithAttrs(attrs []slog.Attr) slog.Handler {
	return &ctxInspectSlogHandler{
		Handler:       h.Handler.WithAttrs(attrs),
		enabledCtxKey: h.enabledCtxKey,
		handleCtxKey:  h.handleCtxKey,
	}
}

func (h *ctxInspectSlogHandler) WithGroup(name string) slog.Handler {
	return &ctxInspectSlogHandler{
		Handler:       h.Handler.WithGroup(name),
		enabledCtxKey: h.enabledCtxKey,
		handleCtxKey:  h.handleCtxKey,
	}
}

func TestSpanLogSinkSlogBehavior(t *testing.T) {
	sampledTP := trace.NewTracerProvider(trace.WithSampler(trace.AlwaysSample()))
	unsampledTP := trace.NewTracerProvider(trace.WithSampler(trace.NeverSample()))

	t.Run("native slog handler at LevelWarn preserves WARN, source, WithGroup, and context", func(t *testing.T) {
		for _, mode := range []string{"NewContextWithSlogLogger", "FromSlogHandler"} {
			t.Run(mode, func(t *testing.T) {
				var buf bytes.Buffer
				type ctxKey struct{}
				baseJSON := slog.NewJSONHandler(&buf, &slog.HandlerOptions{
					Level:     slog.LevelWarn,
					AddSource: true,
				})
				inspector := &ctxInspectSlogHandler{
					Handler:       baseJSON,
					enabledCtxKey: ctxKey{},
					handleCtxKey:  ctxKey{},
				}
				var baseCtx context.Context
				if mode == "NewContextWithSlogLogger" {
					baseCtx = logr.NewContextWithSlogLogger(context.Background(), slog.New(inspector))
				} else {
					baseCtx = klog.NewContext(context.Background(), logr.FromSlogHandler(inspector))
				}

				// Outer sampled span
				outerCtx, outerSpan := sampledTP.Tracer(instrumentationScope).Start(baseCtx, "outer")
				defer outerSpan.End()
				outerCtx = ContextWithSpanLogger(outerCtx, outerSpan)

				slogOuter := logr.FromContextAsSlogLogger(outerCtx)
				// INFO must remain filtered by LevelWarn
				slogOuter.Info("filtered info")

				reqCtx := context.WithValue(context.Background(), ctxKey{}, "marker")
				_, _, warnLine, _ := runtime.Caller(0)
				slogOuter.WarnContext(reqCtx, "outer warn", "k", "v")
				warnLine++

				if inspector.sawEnabledVal != "marker" || inspector.sawHandleVal != "marker" {
					t.Errorf("expected context value to propagate to Enabled and Handle, got enabled=%v handle=%v", inspector.sawEnabledVal, inspector.sawHandleVal)
				}

				// Grouped slog logger stored back in context, then nested sampled span + unsampled reset
				groupedCtx := logr.NewContextWithSlogLogger(outerCtx, slogOuter.WithGroup("req"))
				innerCtx, innerSpan := Start(groupedCtx, "inner")
				defer innerSpan.End(10 * time.Second)
				logr.FromContextAsSlogLogger(innerCtx).Warn("inner grouped warn", "code", 500)

				unsampledCtx, unsampledSpan := unsampledTP.Tracer(instrumentationScope).Start(innerCtx, "unsampled", oteltrace.WithNewRoot())
				defer unsampledSpan.End()
				unsampledCtx = ContextWithSpanLogger(unsampledCtx, unsampledSpan)
				logr.FromContextAsSlogLogger(unsampledCtx).Warn("unsampled grouped warn", "code", 503)

				// klog Error through native slog handler still carries trace_id/span_id and exact caller source
				_, _, klogErrLine, _ := runtime.Caller(0)
				klog.FromContext(outerCtx).Error(errors.New("boom"), "outer klog error")
				klogErrLine++

				// LoggerWithValues on native slog handler is preserved across nested spans
				enrichedCtx := klog.NewContext(outerCtx, klog.LoggerWithValues(klog.FromContext(outerCtx), "tenant", "t1"))
				enrichedInnerCtx, enrichedInnerSpan := Start(enrichedCtx, "enriched-inner")
				defer enrichedInnerSpan.End(10 * time.Second)
				logr.FromContextAsSlogLogger(enrichedInnerCtx).Warn("enriched inner warn")

				lines := strings.Split(strings.TrimSpace(buf.String()), "\n")
				if len(lines) != 5 {
					t.Fatalf("expected 5 log lines (info filtered out), got %d:\n%s", len(lines), buf.String())
				}

				outerSC := outerSpan.SpanContext()
				innerSC := innerSpan.otelSpan.SpanContext()
				enrichedInnerSC := enrichedInnerSpan.otelSpan.SpanContext()

				// Line 0: outer warn
				var entry map[string]any
				if err := encodingjson.Unmarshal([]byte(lines[0]), &entry); err != nil {
					t.Fatalf("line 0 invalid JSON: %v\n%s", err, lines[0])
				}
				if entry["level"] != "WARN" || entry["msg"] != "outer warn" {
					t.Errorf("line 0: got level=%v msg=%v, want WARN / outer warn", entry["level"], entry["msg"])
				}
				if entry["trace_id"] != outerSC.TraceID().String() || entry["span_id"] != outerSC.SpanID().String() {
					t.Errorf("line 0: unexpected trace/span IDs: %s", lines[0])
				}
				if src, ok := entry["source"].(map[string]any); !ok || !strings.HasSuffix(fmt.Sprint(src["file"]), "tracing_test.go") || int(src["line"].(float64)) != warnLine {
					t.Errorf("line 0: expected source tracing_test.go:%d, got %v", warnLine, entry["source"])
				}

				// Line 1: inner grouped warn (top-level trace_id/span_id, nested req.code, no duplicate keys)
				if strings.Count(lines[1], `"trace_id"`) != 1 || strings.Count(lines[1], `"span_id"`) != 1 {
					t.Errorf("line 1: expected single trace_id/span_id, got %s", lines[1])
				}
				entry = nil
				if err := encodingjson.Unmarshal([]byte(lines[1]), &entry); err != nil {
					t.Fatalf("line 1 invalid JSON: %v\n%s", err, lines[1])
				}
				if entry["level"] != "WARN" || entry["trace_id"] != innerSC.TraceID().String() || entry["span_id"] != innerSC.SpanID().String() {
					t.Errorf("line 1: expected top-level WARN + inner span IDs, got %s", lines[1])
				}
				if reqGroup, ok := entry["req"].(map[string]any); !ok || reqGroup["code"] != float64(500) || reqGroup["trace_id"] != nil {
					t.Errorf("line 1: expected nested req={code:500} without trace_id inside group, got %s", lines[1])
				}

				// Line 2: unsampled grouped warn (cleared trace_id/span_id, WARN and req.code still emitted)
				if strings.Contains(lines[2], `"trace_id"`) || strings.Contains(lines[2], `"span_id"`) {
					t.Errorf("line 2: expected trace_id/span_id to be cleared, got %s", lines[2])
				}
				entry = nil
				if err := encodingjson.Unmarshal([]byte(lines[2]), &entry); err != nil {
					t.Fatalf("line 2 invalid JSON: %v\n%s", err, lines[2])
				}
				if entry["level"] != "WARN" {
					t.Errorf("line 2: expected level=WARN, got %v", entry["level"])
				}
				if reqGroup, ok := entry["req"].(map[string]any); !ok || reqGroup["code"] != float64(503) {
					t.Errorf("line 2: expected nested req={code:503}, got %s", lines[2])
				}

				// Line 3: outer klog Error
				entry = nil
				if err := encodingjson.Unmarshal([]byte(lines[3]), &entry); err != nil {
					t.Fatalf("line 3 invalid JSON: %v\n%s", err, lines[3])
				}
				if entry["level"] != "ERROR" || entry["trace_id"] != outerSC.TraceID().String() || entry["span_id"] != outerSC.SpanID().String() {
					t.Errorf("line 3: expected ERROR with outer span IDs, got %s", lines[3])
				}
				if src, ok := entry["source"].(map[string]any); !ok || !strings.HasSuffix(fmt.Sprint(src["file"]), "tracing_test.go") || int(src["line"].(float64)) != klogErrLine {
					t.Errorf("line 3: expected source tracing_test.go:%d, got %v", klogErrLine, entry["source"])
				}

				// Line 4: enriched inner warn preserves tenant=t1 and replaces span IDs without duplicates
				if strings.Count(lines[4], `"trace_id"`) != 1 || strings.Count(lines[4], `"span_id"`) != 1 {
					t.Errorf("line 4: expected single trace_id/span_id, got %s", lines[4])
				}
				entry = nil
				if err := encodingjson.Unmarshal([]byte(lines[4]), &entry); err != nil {
					t.Fatalf("line 4 invalid JSON: %v\n%s", err, lines[4])
				}
				if entry["level"] != "WARN" || entry["tenant"] != "t1" || entry["trace_id"] != enrichedInnerSC.TraceID().String() || entry["span_id"] != enrichedInnerSC.SpanID().String() {
					t.Errorf("line 4: expected WARN with tenant=t1 and enriched inner span IDs, got %s", lines[4])
				}
			})
		}
	})

	t.Run("native slog handler preserves verbosity level and passes slogtest", func(t *testing.T) {
		var buf bytes.Buffer
		h := slog.NewJSONHandler(&buf, &slog.HandlerOptions{Level: slog.LevelDebug})
		baseCtx := klog.NewContext(context.Background(), logr.FromSlogHandler(h).V(2))
		ctx, span := sampledTP.Tracer(instrumentationScope).Start(baseCtx, "v2")
		defer span.End()
		ctx = ContextWithSpanLogger(ctx, span)
		if got := klog.FromContext(ctx).GetV(); got != 2 {
			t.Errorf("expected preserved V-level 2, got %d", got)
		}

		var slogtestBuf bytes.Buffer
		base := slog.NewJSONHandler(&slogtestBuf, nil)
		wrapped := &spanSlogHandler{
			base:    base,
			traceID: span.SpanContext().TraceID(),
			spanID:  span.SpanContext().SpanID(),
			hasSpan: true,
		}
		err := slogtest.TestHandler(wrapped, func() []map[string]any {
			var ms []map[string]any
			for _, line := range bytes.Split(bytes.TrimSpace(slogtestBuf.Bytes()), []byte{'\n'}) {
				if len(line) == 0 {
					continue
				}
				var m map[string]any
				if err := encodingjson.Unmarshal(line, &m); err != nil {
					t.Fatalf("slogtest invalid JSON: %v\n%s", err, line)
				}
				if m["trace_id"] != span.SpanContext().TraceID().String() || m["span_id"] != span.SpanContext().SpanID().String() {
					t.Errorf("slogtest line missing top-level trace/span IDs: %s", line)
				}
				delete(m, "trace_id")
				delete(m, "span_id")
				ms = append(ms, m)
			}
			return ms
		})
		if err != nil {
			t.Errorf("slogtest.TestHandler failed: %v", err)
		}
	})

	t.Run("SlogSink backends preserve WARN severity, Record.PC, and WithGroup", func(t *testing.T) {
		t.Run("textlogger", func(t *testing.T) {
			var buf bytes.Buffer
			baseCtx := klog.NewContext(context.Background(), textlogger.NewLogger(textlogger.NewConfig(textlogger.Output(&buf))))
			outerCtx, outerSpan := sampledTP.Tracer(instrumentationScope).Start(baseCtx, "outer")
			defer outerSpan.End()
			outerCtx = ContextWithSpanLogger(outerCtx, outerSpan)

			slogLogger := slog.New(logr.ToSlogHandler(klog.FromContext(outerCtx)))
			_, _, warnLine, _ := runtime.Caller(0)
			slogLogger.Warn("text warn", "k", "v")
			warnLine++

			groupedLogger := slogLogger.WithGroup("req")
			groupedLogger.Warn("text grouped warn", "code", 500)

			// Round-trip grouped handler back to logr, then transition to inner + unsampled span
			groupedCtx := klog.NewContext(outerCtx, logr.FromSlogHandler(groupedLogger.Handler()))
			innerCtx, innerSpan := Start(groupedCtx, "inner")
			defer innerSpan.End(10 * time.Second)
			slog.New(logr.ToSlogHandler(klog.FromContext(innerCtx))).Warn("inner text grouped warn", "code", 502)

			unsampledCtx, unsampledSpan := unsampledTP.Tracer(instrumentationScope).Start(innerCtx, "unsampled", oteltrace.WithNewRoot())
			defer unsampledSpan.End()
			unsampledCtx = ContextWithSpanLogger(unsampledCtx, unsampledSpan)
			slog.New(logr.ToSlogHandler(klog.FromContext(unsampledCtx))).Warn("unsampled text grouped warn", "code", 503)

			lines := strings.Split(strings.TrimSpace(buf.String()), "\n")
			if len(lines) != 4 {
				t.Fatalf("expected 4 lines, got %d:\n%s", len(lines), buf.String())
			}

			outerSC := outerSpan.SpanContext()
			innerSC := innerSpan.otelSpan.SpanContext()
			wantCaller := fmt.Sprintf("tracing_test.go:%d", warnLine)
			if !strings.HasPrefix(lines[0], "W") || !strings.Contains(lines[0], wantCaller) || !strings.Contains(lines[0], fmt.Sprintf("trace_id=%q", outerSC.TraceID().String())) {
				t.Errorf("line 0: expected W header with caller %q and outer trace_id, got: %s", wantCaller, lines[0])
			}
			if !strings.HasPrefix(lines[1], "W") || !strings.Contains(lines[1], fmt.Sprintf(" trace_id=%q", outerSC.TraceID().String())) || !strings.Contains(lines[1], "req.code=500") || strings.Contains(lines[1], "req.trace_id=") {
				t.Errorf("line 1: expected W header with top-level trace_id and req.code=500, got: %s", lines[1])
			}
			if !strings.HasPrefix(lines[2], "W") || strings.Count(lines[2], "trace_id=") != 1 || !strings.Contains(lines[2], fmt.Sprintf(" trace_id=%q", innerSC.TraceID().String())) || !strings.Contains(lines[2], "req.code=502") {
				t.Errorf("line 2: expected W header with inner top-level trace_id and req.code=502, got: %s", lines[2])
			}
			if !strings.HasPrefix(lines[3], "W") || strings.Contains(lines[3], "trace_id=") || !strings.Contains(lines[3], "req.code=503") {
				t.Errorf("line 3: expected W header without trace_id and with req.code=503, got: %s", lines[3])
			}
		})

		t.Run("zapr", func(t *testing.T) {
			var buf bytes.Buffer
			encCfg := zapcore.EncoderConfig{
				LevelKey:     "level",
				MessageKey:   "msg",
				CallerKey:    "caller",
				EncodeLevel:  zapcore.LowercaseLevelEncoder,
				EncodeCaller: zapcore.ShortCallerEncoder,
			}
			zl := zap.New(zapcore.NewCore(zapcore.NewJSONEncoder(encCfg), zapcore.AddSync(&buf), zapcore.DebugLevel), zap.WithCaller(true))
			baseCtx := klog.NewContext(context.Background(), zapr.NewLogger(zl))

			outerCtx, outerSpan := sampledTP.Tracer(instrumentationScope).Start(baseCtx, "outer")
			defer outerSpan.End()
			outerCtx = ContextWithSpanLogger(outerCtx, outerSpan)

			slogLogger := slog.New(logr.ToSlogHandler(klog.FromContext(outerCtx)))
			_, _, warnLine, _ := runtime.Caller(0)
			slogLogger.Warn("zapr warn", "k", "v")
			warnLine++

			groupedLogger := slogLogger.WithGroup("req")
			groupedLogger.Warn("zapr grouped warn", "code", 500)

			groupedCtx := klog.NewContext(outerCtx, logr.FromSlogHandler(groupedLogger.Handler()))
			innerCtx, innerSpan := Start(groupedCtx, "inner")
			defer innerSpan.End(10 * time.Second)
			slog.New(logr.ToSlogHandler(klog.FromContext(innerCtx))).Warn("inner zapr grouped warn", "code", 502)

			unsampledCtx, unsampledSpan := unsampledTP.Tracer(instrumentationScope).Start(innerCtx, "unsampled", oteltrace.WithNewRoot())
			defer unsampledSpan.End()
			unsampledCtx = ContextWithSpanLogger(unsampledCtx, unsampledSpan)
			slog.New(logr.ToSlogHandler(klog.FromContext(unsampledCtx))).Warn("unsampled zapr grouped warn", "code", 503)

			lines := strings.Split(strings.TrimSpace(buf.String()), "\n")
			if len(lines) != 4 {
				t.Fatalf("expected 4 lines, got %d:\n%s", len(lines), buf.String())
			}

			outerSC := outerSpan.SpanContext()
			innerSC := innerSpan.otelSpan.SpanContext()

			var entry map[string]any
			if err := encodingjson.Unmarshal([]byte(lines[0]), &entry); err != nil {
				t.Fatalf("line 0 invalid JSON: %v\n%s", err, lines[0])
			}
			wantCaller := fmt.Sprintf("tracing_test.go:%d", warnLine)
			if entry["level"] != "warn" || !strings.HasSuffix(fmt.Sprint(entry["caller"]), wantCaller) || entry["trace_id"] != outerSC.TraceID().String() {
				t.Errorf("line 0: expected level=warn, caller=%q, outer trace_id; got %s", wantCaller, lines[0])
			}

			entry = nil
			if err := encodingjson.Unmarshal([]byte(lines[1]), &entry); err != nil {
				t.Fatalf("line 1 invalid JSON: %v\n%s", err, lines[1])
			}
			if entry["level"] != "warn" || entry["trace_id"] != outerSC.TraceID().String() {
				t.Errorf("line 1: expected level=warn and top-level outer trace_id, got %s", lines[1])
			}
			if reqGroup, ok := entry["req"].(map[string]any); !ok || reqGroup["code"] != float64(500) || reqGroup["trace_id"] != nil {
				t.Errorf("line 1: expected nested req={code:500} without trace_id inside group, got %s", lines[1])
			}

			if strings.Count(lines[2], `"trace_id"`) != 1 {
				t.Errorf("line 2: expected single trace_id, got %s", lines[2])
			}
			entry = nil
			if err := encodingjson.Unmarshal([]byte(lines[2]), &entry); err != nil {
				t.Fatalf("line 2 invalid JSON: %v\n%s", err, lines[2])
			}
			if entry["level"] != "warn" || entry["trace_id"] != innerSC.TraceID().String() {
				t.Errorf("line 2: expected level=warn and inner trace_id, got %s", lines[2])
			}
			if reqGroup, ok := entry["req"].(map[string]any); !ok || reqGroup["code"] != float64(502) {
				t.Errorf("line 2: expected nested req={code:502}, got %s", lines[2])
			}

			if strings.Contains(lines[3], `"trace_id"`) || strings.Contains(lines[3], `"span_id"`) {
				t.Errorf("line 3: expected cleared trace_id/span_id, got %s", lines[3])
			}
			entry = nil
			if err := encodingjson.Unmarshal([]byte(lines[3]), &entry); err != nil {
				t.Fatalf("line 3 invalid JSON: %v\n%s", err, lines[3])
			}
			if entry["level"] != "warn" {
				t.Errorf("line 3: expected level=warn, got %s", lines[3])
			}
			if reqGroup, ok := entry["req"].(map[string]any); !ok || reqGroup["code"] != float64(503) {
				t.Errorf("line 3: expected nested req={code:503}, got %s", lines[3])
			}
		})

		t.Run("grouped SlogSink replays WithAttrs, WithValues, WithName, WithCallDepth across spans", func(t *testing.T) {
			var buf bytes.Buffer
			encCfg := zapcore.EncoderConfig{
				LevelKey:     "level",
				MessageKey:   "msg",
				CallerKey:    "caller",
				NameKey:      "logger",
				EncodeLevel:  zapcore.LowercaseLevelEncoder,
				EncodeCaller: zapcore.ShortCallerEncoder,
			}
			zl := zap.New(zapcore.NewCore(zapcore.NewJSONEncoder(encCfg), zapcore.AddSync(&buf), zapcore.DebugLevel), zap.WithCaller(true))
			baseCtx := klog.NewContext(context.Background(), zapr.NewLogger(zl))

			outerCtx, outerSpan := sampledTP.Tracer(instrumentationScope).Start(baseCtx, "outer")
			defer outerSpan.End()
			outerCtx = ContextWithSpanLogger(outerCtx, outerSpan)

			// Pre-group WithAttrs -> WithGroup -> post-group WithAttrs -> round-trip -> WithValues/WithName/WithCallDepth
			grouped := slog.New(logr.ToSlogHandler(klog.FromContext(outerCtx))).
				With("pre", "p1").
				WithGroup("req").
				With("post", "p2")
			rtLogger := logr.FromSlogHandler(grouped.Handler()).
				WithValues("vkey", "vval").
				WithName("sub").
				WithCallDepth(1)
			derivedCtx := klog.NewContext(outerCtx, rtLogger)

			innerCtx, innerSpan := Start(derivedCtx, "inner")
			defer innerSpan.End(10 * time.Second)

			logInfoHelper := func(ctx context.Context, msg string) {
				klog.FromContext(ctx).Info(msg, "extra", "e1")
			}
			logErrHelper := func(ctx context.Context, msg string) {
				klog.FromContext(ctx).Error(errors.New("boom"), msg, "extra", "e2")
			}
			_, _, infoLine, _ := runtime.Caller(0)
			logInfoHelper(innerCtx, "grouped info")
			infoLine++
			_, _, errLine, _ := runtime.Caller(0)
			logErrHelper(innerCtx, "grouped error")
			errLine++

			// Also verify unchanged-span fast path and unsampled clear on grouped SlogSink
			if ContextWithSpanLogger(innerCtx, innerSpan.otelSpan) != innerCtx {
				t.Errorf("expected unchanged span on grouped spanSlogSink to return same ctx")
			}
			unsampledCtx, unsampledSpan := unsampledTP.Tracer(instrumentationScope).Start(innerCtx, "unsampled", oteltrace.WithNewRoot())
			defer unsampledSpan.End()
			unsampledCtx = ContextWithSpanLogger(unsampledCtx, unsampledSpan)
			logInfoHelper(unsampledCtx, "grouped unsampled")

			lines := strings.Split(strings.TrimSpace(buf.String()), "\n")
			if len(lines) != 3 {
				t.Fatalf("expected 3 lines, got %d:\n%s", len(lines), buf.String())
			}
			innerSC := innerSpan.otelSpan.SpanContext()
			for idx, tc := range []struct {
				wantCaller  string
				wantTraceID string
				wantExtra   string
			}{
				{fmt.Sprintf("tracing_test.go:%d", infoLine), innerSC.TraceID().String(), "e1"},
				{fmt.Sprintf("tracing_test.go:%d", errLine), innerSC.TraceID().String(), "e2"},
				{"", "", "e1"},
			} {
				var entry map[string]any
				if err := encodingjson.Unmarshal([]byte(lines[idx]), &entry); err != nil {
					t.Fatalf("line %d invalid JSON: %v\n%s", idx, err, lines[idx])
				}
				if entry["pre"] != "p1" || entry["logger"] != "sub" {
					t.Errorf("line %d: expected pre=p1 and logger=sub, got %s", idx, lines[idx])
				}
				if tc.wantCaller != "" && !strings.HasSuffix(fmt.Sprint(entry["caller"]), tc.wantCaller) {
					t.Errorf("line %d: expected caller %q, got %v", idx, tc.wantCaller, entry["caller"])
				}
				if tc.wantTraceID != "" {
					if strings.Count(lines[idx], `"trace_id"`) != 1 || entry["trace_id"] != tc.wantTraceID {
						t.Errorf("line %d: expected single top-level trace_id=%q, got %s", idx, tc.wantTraceID, lines[idx])
					}
				} else if strings.Contains(lines[idx], `"trace_id"`) {
					t.Errorf("line %d: expected cleared trace_id, got %s", idx, lines[idx])
				}
				reqGroup, ok := entry["req"].(map[string]any)
				if !ok || reqGroup["post"] != "p2" || reqGroup["vkey"] != "vval" || reqGroup["trace_id"] != nil {
					t.Errorf("line %d: expected nested req with post=p2, vkey=vval and no trace_id, got %s", idx, lines[idx])
				}
			}
		})
	})

	t.Run("native slog edge paths and concurrent slice-mutating WithAttrs", func(t *testing.T) {
		// Nil underlying slog.Handler does not panic
		nilHandlerCtx := klog.NewContext(context.Background(), logr.FromSlogHandler(nil))
		ctx, span := sampledTP.Tracer(instrumentationScope).Start(nilHandlerCtx, "nil-handler")
		defer span.End()
		if got := ContextWithSpanLogger(ctx, span); got != ctx {
			t.Errorf("expected nil slog.Handler to be a no-op")
		}

		// Initial unsampled span on native slog.Handler is a no-op
		var buf bytes.Buffer
		var mu sync.Mutex
		mutatingBase := &mutatingAttrsSlogHandler{
			Handler: slog.NewJSONHandler(&lockedBuffer{mu: &mu, buf: &buf}, &slog.HandlerOptions{Level: slog.LevelWarn}),
		}
		baseCtx := logr.NewContextWithSlogLogger(context.Background(), slog.New(mutatingBase))
		unsampledCtx, unsampledSpan := unsampledTP.Tracer(instrumentationScope).Start(baseCtx, "init-unsampled")
		defer unsampledSpan.End()
		if got := ContextWithSpanLogger(unsampledCtx, unsampledSpan); got != unsampledCtx {
			t.Errorf("expected initial unsampled span on native slog.Handler to be a no-op")
		}

		// Sampled outer -> unchanged span no-op -> grouped + post-group WithAttrs -> concurrent child spans
		outerCtx, outerSpan := sampledTP.Tracer(instrumentationScope).Start(baseCtx, "outer")
		defer outerSpan.End()
		outerCtx = ContextWithSpanLogger(outerCtx, outerSpan)
		if got := ContextWithSpanLogger(outerCtx, outerSpan); got != outerCtx {
			t.Errorf("expected unchanged span on native slog.Handler to return same ctx")
		}

		groupedLogger := logr.FromContextAsSlogLogger(outerCtx).With("pre", "p1").WithGroup("req").With("post", "p2")
		groupedCtx := logr.NewContextWithSlogLogger(outerCtx, groupedLogger)

		var wg sync.WaitGroup
		for i := range 8 {
			wg.Add(1)
			go func(idx int) {
				defer wg.Done()
				childCtx, childSpan := Start(groupedCtx, fmt.Sprintf("child-%d", idx))
				defer childSpan.End(10 * time.Second)
				logr.FromContextAsSlogLogger(childCtx).Warn("concurrent warn", "idx", idx)
			}(i)
		}
		wg.Wait()

		mu.Lock()
		out := buf.String()
		mu.Unlock()
		lines := strings.Split(strings.TrimSpace(out), "\n")
		if len(lines) != 8 {
			t.Fatalf("expected 8 concurrent warn lines, got %d:\n%s", len(lines), out)
		}
		for i, line := range lines {
			var entry map[string]any
			if err := encodingjson.Unmarshal([]byte(line), &entry); err != nil {
				t.Fatalf("line %d invalid JSON: %v\n%s", i, err, line)
			}
			reqGroup, ok := entry["req"].(map[string]any)
			if !ok || reqGroup["post"] != "p2" || entry["pre"] != "p1" {
				t.Errorf("line %d: expected uncorrupted pre=p1 and req.post=p2, got %s", i, line)
			}
			if entry["trace_id"] == nil || entry["span_id"] == nil {
				t.Errorf("line %d: expected trace_id and span_id, got %s", i, line)
			}
		}
	})

	t.Run("non-SlogSink LogSink exercises spanLogSink Error, WithValues, WithName, and WithCallDepth", func(t *testing.T) {
		var buf bytes.Buffer
		inner := textlogger.NewLogger(textlogger.NewConfig(textlogger.Output(&buf))).GetSink()
		plain := &plainCallDepthSink{sink: inner}
		baseCtx := klog.NewContext(context.Background(), logr.New(plain))

		outerCtx, outerSpan := sampledTP.Tracer(instrumentationScope).Start(baseCtx, "outer")
		defer outerSpan.End()
		outerCtx = ContextWithSpanLogger(outerCtx, outerSpan)

		if _, ok := klog.FromContext(outerCtx).GetSink().(*spanLogSink); !ok {
			t.Fatalf("expected *spanLogSink for non-SlogSink backend, got %T", klog.FromContext(outerCtx).GetSink())
		}
		if got := ContextWithSpanLogger(outerCtx, outerSpan); got != outerCtx {
			t.Errorf("expected unchanged span on spanLogSink to return same ctx")
		}

		enrichedLogger := klog.FromContext(outerCtx).WithValues("req", "r1").WithName("sub").WithCallDepth(1)
		enrichedCtx := klog.NewContext(outerCtx, enrichedLogger)
		innerCtx, innerSpan := Start(enrichedCtx, "inner")
		defer innerSpan.End(10 * time.Second)

		logHelper := func(ctx context.Context) {
			klog.FromContext(ctx).Info("plain info", "k", "v")
			klog.FromContext(ctx).Error(errors.New("boom"), "plain error", "k", "ev")
		}
		_, _, callLine, _ := runtime.Caller(0)
		logHelper(innerCtx)
		callLine++

		unsampledCtx, unsampledSpan := unsampledTP.Tracer(instrumentationScope).Start(innerCtx, "unsampled", oteltrace.WithNewRoot())
		defer unsampledSpan.End()
		unsampledCtx = ContextWithSpanLogger(unsampledCtx, unsampledSpan)
		klog.FromContext(unsampledCtx).Error(errors.New("unsampled-boom"), "plain unsampled error")

		lines := strings.Split(strings.TrimSpace(buf.String()), "\n")
		if len(lines) != 3 {
			t.Fatalf("expected 3 lines, got %d:\n%s", len(lines), buf.String())
		}
		innerSC := innerSpan.otelSpan.SpanContext()
		wantCaller := fmt.Sprintf("tracing_test.go:%d", callLine)
		for idx := range 2 {
			if !strings.Contains(lines[idx], wantCaller) {
				t.Errorf("line %d: expected caller %q, got %s", idx, wantCaller, lines[idx])
			}
			if !strings.Contains(lines[idx], fmt.Sprintf("trace_id=%q", innerSC.TraceID().String())) ||
				!strings.Contains(lines[idx], `req="r1"`) ||
				!strings.Contains(lines[idx], `logger="sub"`) {
				t.Errorf("line %d: expected inner trace_id, req=r1, logger=sub, got %s", idx, lines[idx])
			}
		}
		if strings.Contains(lines[2], "trace_id=") || !strings.Contains(lines[2], `req="r1"`) || !strings.Contains(lines[2], `logger="sub"`) {
			t.Errorf("line 2: expected cleared trace_id with req=r1 and logger=sub preserved, got %s", lines[2])
		}
	})
}

type mutatingAttrsSlogHandler struct {
	slog.Handler
}

func (h *mutatingAttrsSlogHandler) WithAttrs(attrs []slog.Attr) slog.Handler {
	// Per slog.Handler contract, WithAttrs owns the attrs slice and may mutate it.
	// Pass a copy downstream and clobber the input slice so any uncloned replay fails deterministically.
	out := slices.Clone(attrs)
	if len(attrs) > 0 {
		attrs[0] = slog.String("mutated", "corrupted")
	}
	return &mutatingAttrsSlogHandler{Handler: h.Handler.WithAttrs(out)}
}

func (h *mutatingAttrsSlogHandler) WithGroup(name string) slog.Handler {
	return &mutatingAttrsSlogHandler{Handler: h.Handler.WithGroup(name)}
}

// plainCallDepthSink intentionally implements LogSink and CallDepthLogSink
// without implementing logr.SlogSink, exercising the spanLogSink fallback path.
type plainCallDepthSink struct {
	sink logr.LogSink
}

func (p *plainCallDepthSink) Init(info logr.RuntimeInfo) {
	if cd, ok := p.sink.(logr.CallDepthLogSink); ok {
		p.sink = cd.WithCallDepth(info.CallDepth)
	}
}
func (p *plainCallDepthSink) Enabled(level int) bool { return p.sink.Enabled(level) }
func (p *plainCallDepthSink) Info(level int, msg string, kvs ...any) {
	p.sink.Info(level, msg, kvs...)
}
func (p *plainCallDepthSink) Error(err error, msg string, kvs ...any) {
	p.sink.Error(err, msg, kvs...)
}
func (p *plainCallDepthSink) WithValues(kvs ...any) logr.LogSink {
	return &plainCallDepthSink{sink: p.sink.WithValues(kvs...)}
}
func (p *plainCallDepthSink) WithName(name string) logr.LogSink {
	return &plainCallDepthSink{sink: p.sink.WithName(name)}
}
func (p *plainCallDepthSink) WithCallDepth(depth int) logr.LogSink {
	if cd, ok := p.sink.(logr.CallDepthLogSink); ok {
		return &plainCallDepthSink{sink: cd.WithCallDepth(depth)}
	}
	return p
}

func BenchmarkTracingContextualLogging(b *testing.B) {
	noopTP := NewNoopTracerProvider()
	unsampledTP := trace.NewTracerProvider(trace.WithSampler(trace.NeverSample()))
	sampledTP := trace.NewTracerProvider(trace.WithSampler(trace.AlwaysSample()))

	for _, tc := range []struct {
		name string
		tp   oteltrace.TracerProvider
		log  bool
	}{
		{name: "noop_no_log", tp: noopTP, log: false},
		{name: "unsampled_no_log", tp: unsampledTP, log: false},
		{name: "sampled_no_log", tp: sampledTP, log: false},
		{name: "noop_with_log", tp: noopTP, log: true},
		{name: "unsampled_with_log", tp: unsampledTP, log: true},
		{name: "sampled_with_log", tp: sampledTP, log: true},
	} {
		b.Run(tc.name, func(b *testing.B) {
			cfg := textlogger.NewConfig(textlogger.Output(io.Discard))
			logger := textlogger.NewLogger(cfg)
			baseCtx := klog.NewContext(context.Background(), logger)
			tracer := tc.tp.Tracer(instrumentationScope)

			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				ctx, rootSpan := tracer.Start(baseCtx, "root")
				ctx = ContextWithSpanLogger(ctx, rootSpan)
				childCtx, childSpan := Start(ctx, "child")
				if tc.log {
					klog.FromContext(childCtx).Info("benchmark message", "iteration", i)
				} else {
					klog.FromContext(childCtx).V(5).Info("debug message", "iteration", i)
				}
				childSpan.End(time.Minute)
				rootSpan.End()
			}
		})
	}
}
