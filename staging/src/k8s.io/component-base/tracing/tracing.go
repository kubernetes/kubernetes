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
	"context"
	"log/slog"
	"slices"
	"time"

	"github.com/go-logr/logr"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"

	"k8s.io/klog/v2"
	utiltrace "k8s.io/utils/trace"
)

const instrumentationScope = "k8s.io/component-base/tracing"

// Start creates spans using both OpenTelemetry, and the k8s.io/utils/trace package.
// It only creates an OpenTelemetry span if the incoming context already includes a span.
func Start(ctx context.Context, name string, attributes ...attribute.KeyValue) (context.Context, *Span) {
	// If the incoming context already includes an OpenTelemetry span, create a child span with the provided name and attributes.
	// If the caller is not using OpenTelemetry, or has tracing disabled (e.g. with a component-specific feature flag), this is a noop.
	ctx, otelSpan := trace.SpanFromContext(ctx).TracerProvider().Tracer(instrumentationScope).Start(ctx, name, trace.WithAttributes(attributes...))
	// If there is already a utiltrace span in the context, use that as our parent span.
	utilSpan := utiltrace.FromContext(ctx).Nest(name, attributesToFields(attributes)...)
	// Set the trace as active in the context so that subsequent Start calls create nested spans.
	return ContextWithSpanLogger(utiltrace.ContextWithTrace(ctx, utilSpan), otelSpan), &Span{
		otelSpan: otelSpan,
		utilSpan: utilSpan,
	}
}

// Span is a component part of a trace. It represents a single named
// and timed operation of a workflow being observed.
// This Span is a combination of an OpenTelemetry and k8s.io/utils/trace span
// to facilitate the migration to OpenTelemetry.
type Span struct {
	otelSpan trace.Span
	utilSpan *utiltrace.Trace
}

// AddEvent adds a point-in-time event with a name and attributes.
func (s *Span) AddEvent(name string, attributes ...attribute.KeyValue) {
	s.otelSpan.AddEvent(name, trace.WithAttributes(attributes...))
	if s.utilSpan != nil {
		s.utilSpan.Step(name, attributesToFields(attributes)...)
	}
}

// End ends the span, and logs if the span duration is greater than the logThreshold.
func (s *Span) End(logThreshold time.Duration) {
	s.otelSpan.End()
	if s.utilSpan != nil {
		s.utilSpan.LogIfLong(logThreshold)
	}
}

// RecordError will record err as an exception span event for this span.
// If this span is not being recorded or err is nil then this method does nothing.
func (s *Span) RecordError(err error, attributes ...attribute.KeyValue) {
	s.otelSpan.RecordError(err, trace.WithAttributes(attributes...))
}

func attributesToFields(attributes []attribute.KeyValue) []utiltrace.Field {
	fields := make([]utiltrace.Field, len(attributes))
	for i := range attributes {
		attr := attributes[i]
		fields[i] = utiltrace.Field{Key: string(attr.Key), Value: attr.Value.AsInterface()}
	}
	return fields
}

// SpanFromContext returns the *Span from the current context. It is composed of the active
// OpenTelemetry and k8s.io/utils/trace spans.
func SpanFromContext(ctx context.Context) *Span {
	return &Span{
		otelSpan: trace.SpanFromContext(ctx),
		utilSpan: utiltrace.FromContext(ctx),
	}
}

// ContextWithSpan returns a context with the Span included in the context.
func ContextWithSpan(ctx context.Context, s *Span) context.Context {
	if s == nil {
		return ctx
	}
	return ContextWithSpanLogger(trace.ContextWithSpan(utiltrace.ContextWithTrace(ctx, s.utilSpan), s.otelSpan), s.otelSpan)
}

// ContextWithSpanLogger updates the logger in ctx with the span's trace_id and
// span_id when span is recording and sampled. If ctx already carries a span
// logger from an outer span, the previous trace_id and span_id are replaced
// (or cleared if span is nil, not recording, or not sampled) while preserving
// any other values or names added to the logger. For native slog.Handler-backed
// loggers (logr.FromSlogHandler, klog.SetSlogLogger, logr.NewContextWithSlogLogger),
// WithValues, WithAttrs, WithGroup, and verbosity are preserved; however,
// WithName and WithCallDepth applied on the logr.Logger wrapper cannot be
// preserved across re-wrapping because logr.Underlier only exposes slog.Handler.
func ContextWithSpanLogger(ctx context.Context, span trace.Span) context.Context {
	if ctx == nil {
		return nil
	}

	var traceID trace.TraceID
	var spanID trace.SpanID
	hasSpan := false
	if span != nil && span.IsRecording() {
		if spanCtx := span.SpanContext(); spanCtx.IsValid() && spanCtx.IsSampled() {
			traceID = spanCtx.TraceID()
			spanID = spanCtx.SpanID()
			hasSpan = true
		}
	}

	logger := klog.FromContext(ctx)
	sink := logger.GetSink()
	if sink == nil {
		return ctx
	}

	switch existing := sink.(type) {
	case *spanSlogSink:
		if existing.hasSpan == hasSpan && (!hasSpan || (existing.traceID == traceID && existing.spanID == spanID)) {
			return ctx
		}
		return klog.NewContext(ctx, logger.WithSink(existing.withSpan(traceID, spanID, hasSpan)))
	case *spanLogSink:
		if existing.hasSpan == hasSpan && (!hasSpan || (existing.traceID == traceID && existing.spanID == spanID)) {
			return ctx
		}
		return klog.NewContext(ctx, logger.WithSink(&spanLogSink{
			sink:    existing.sink,
			traceID: traceID,
			spanID:  spanID,
			hasSpan: hasSpan,
		}))
	}

	// Preserve native slog.Handler-backed loggers (from logr.FromSlogHandler,
	// klog.SetSlogLogger, or logr.NewContextWithSlogLogger) by wrapping the
	// underlying slog.Handler directly so logr.ToSlogHandler continues to
	// unwrap it without degrading level filtering (such as WARN) or Record.PC.
	// Note: logr.Underlier does not expose logr's internal slogSink name or
	// callDepth fields, so those are not carried across re-wrapping.
	if u, ok := sink.(logr.Underlier); ok {
		h := u.GetUnderlying()
		if h == nil {
			return ctx
		}
		if existing, ok := h.(*spanSlogHandler); ok {
			if existing.hasSpan == hasSpan && (!hasSpan || (existing.traceID == traceID && existing.spanID == spanID)) {
				return ctx
			}
			return klog.NewContext(ctx, logr.FromSlogHandler(existing.withSpan(traceID, spanID, hasSpan)).V(logger.GetV()))
		}
		if !hasSpan {
			return ctx
		}
		return klog.NewContext(ctx, logr.FromSlogHandler(&spanSlogHandler{
			base:    h,
			traceID: traceID,
			spanID:  spanID,
			hasSpan: true,
		}).V(logger.GetV()))
	}

	if !hasSpan {
		return ctx
	}

	if cd, ok := sink.(logr.CallDepthLogSink); ok {
		sink = cd.WithCallDepth(1)
	}
	return klog.NewContext(ctx, logger.WithSink(wrapSpanSink(sink, traceID, spanID, true)))
}

func wrapSpanSink(sink logr.LogSink, traceID trace.TraceID, spanID trace.SpanID, hasSpan bool) logr.LogSink {
	if ss, ok := sink.(logr.SlogSink); ok {
		return &spanSlogSink{
			sink:    ss,
			traceID: traceID,
			spanID:  spanID,
			hasSpan: hasSpan,
		}
	}
	return &spanLogSink{
		sink:    sink,
		traceID: traceID,
		spanID:  spanID,
		hasSpan: hasSpan,
	}
}

var (
	_ logr.LogSink                = (*spanLogSink)(nil)
	_ logr.CallDepthLogSink       = (*spanLogSink)(nil)
	_ logr.CallStackHelperLogSink = (*spanLogSink)(nil)

	_ logr.LogSink                = (*spanSlogSink)(nil)
	_ logr.CallDepthLogSink       = (*spanSlogSink)(nil)
	_ logr.CallStackHelperLogSink = (*spanSlogSink)(nil)
	_ logr.SlogSink               = (*spanSlogSink)(nil)

	_ slog.Handler = (*spanSlogHandler)(nil)
)

// spanLogSink wraps a logr.LogSink to inject the active span's trace_id and
// span_id at log time rather than via WithValues. This avoids emitting
// duplicate keys in loggers that do not deduplicate WithValues (such as zapr
// JSON logging) and allows nested spans to replace or clear the active IDs
// without losing other values or names added to the logger.
type spanLogSink struct {
	sink    logr.LogSink
	traceID trace.TraceID
	spanID  trace.SpanID
	hasSpan bool
}

func noopHelper() {}

// Init is a no-op because spanLogSink only wraps an already-initialized sink
// (with call depth adjusted once on wrap) that may be shared across derived
// contexts. Forwarding Init would both race with concurrent loggers and
// corrupt call depth when round-tripped through logr.New (e.g. via slog).
func (s *spanLogSink) Init(logr.RuntimeInfo) {}

func (s *spanLogSink) Enabled(level int) bool {
	return s.sink.Enabled(level)
}

func (s *spanLogSink) Info(level int, msg string, keysAndValues ...any) {
	if h, ok := s.sink.(logr.CallStackHelperLogSink); ok {
		h.GetCallStackHelper()()
	}
	if !s.hasSpan {
		s.sink.Info(level, msg, keysAndValues...)
		return
	}
	if len(keysAndValues) == 0 {
		s.sink.Info(level, msg, "trace_id", s.traceID, "span_id", s.spanID)
		return
	}
	s.sink.Info(level, msg, withSpanKVs(s.traceID, s.spanID, keysAndValues)...)
}

func (s *spanLogSink) Error(err error, msg string, keysAndValues ...any) {
	if h, ok := s.sink.(logr.CallStackHelperLogSink); ok {
		h.GetCallStackHelper()()
	}
	if !s.hasSpan {
		s.sink.Error(err, msg, keysAndValues...)
		return
	}
	if len(keysAndValues) == 0 {
		s.sink.Error(err, msg, "trace_id", s.traceID, "span_id", s.spanID)
		return
	}
	s.sink.Error(err, msg, withSpanKVs(s.traceID, s.spanID, keysAndValues)...)
}

func (s *spanLogSink) WithValues(keysAndValues ...any) logr.LogSink {
	return wrapSpanSink(s.sink.WithValues(keysAndValues...), s.traceID, s.spanID, s.hasSpan)
}

func (s *spanLogSink) WithName(name string) logr.LogSink {
	return wrapSpanSink(s.sink.WithName(name), s.traceID, s.spanID, s.hasSpan)
}

func (s *spanLogSink) WithCallDepth(depth int) logr.LogSink {
	if cd, ok := s.sink.(logr.CallDepthLogSink); ok {
		return wrapSpanSink(cd.WithCallDepth(depth), s.traceID, s.spanID, s.hasSpan)
	}
	return s
}

func (s *spanLogSink) GetCallStackHelper() func() {
	if h, ok := s.sink.(logr.CallStackHelperLogSink); ok {
		return h.GetCallStackHelper()
	}
	return noopHelper
}

func withSpanKVs(traceID trace.TraceID, spanID trace.SpanID, keysAndValues []any) []any {
	kvs := make([]any, 0, 4+len(keysAndValues))
	kvs = append(kvs, "trace_id", traceID, "span_id", spanID)
	kvs = append(kvs, keysAndValues...)
	return kvs
}

func spanSlogAttrs(traceID trace.TraceID, spanID trace.SpanID) []slog.Attr {
	return []slog.Attr{
		slog.String("trace_id", traceID.String()),
		slog.String("span_id", spanID.String()),
	}
}

func recordWithSpan(record slog.Record, traceID trace.TraceID, spanID trace.SpanID) slog.Record {
	r := slog.NewRecord(record.Time, record.Level, record.Message, record.PC)
	r.AddAttrs(
		slog.String("trace_id", traceID.String()),
		slog.String("span_id", spanID.String()),
	)
	record.Attrs(func(attr slog.Attr) bool {
		r.AddAttrs(attr)
		return true
	})
	return r
}

type slogSinkOpKind int

const (
	slogSinkOpGroup slogSinkOpKind = iota
	slogSinkOpAttrs
	slogSinkOpValues
	slogSinkOpName
	slogSinkOpCallDepth
)

type slogSinkOp struct {
	kind      slogSinkOpKind
	str       string
	attrs     []slog.Attr
	values    []any
	callDepth int
}

func appendSlogSinkOp(existing []slogSinkOp, op slogSinkOp) []slogSinkOp {
	ops := make([]slogSinkOp, len(existing)+1)
	copy(ops, existing)
	ops[len(existing)] = op
	return ops
}

// spanSlogSink wraps a logr.SlogSink (such as textlogger or zapr) to inject
// trace_id and span_id while preserving native logr.SlogSink behavior (WARN
// severity, record.PC caller attribution, and WithGroup; note that upstream
// klog/v2's fallback klogger.Handle ignores WithAttrs values, so grouped
// klogger calls inherit that upstream behavior). Methods call the underlying
// sink directly rather than embedding spanLogSink so the call depth offset
// remains exactly 1 frame.
type spanSlogSink struct {
	sink      logr.SlogSink
	ops       []slogSinkOp
	effective logr.SlogSink // non-nil only when len(ops) > 0
	traceID   trace.TraceID
	spanID    trace.SpanID
	hasSpan   bool
}

func (s *spanSlogSink) withSpan(traceID trace.TraceID, spanID trace.SpanID, hasSpan bool) *spanSlogSink {
	next := &spanSlogSink{
		sink:    s.sink,
		ops:     s.ops,
		traceID: traceID,
		spanID:  spanID,
		hasSpan: hasSpan,
	}
	if len(next.ops) > 0 {
		next.effective = next.buildEffective()
	}
	return next
}

func (s *spanSlogSink) buildEffective() logr.SlogSink {
	cur := s.sink
	if s.hasSpan {
		cur = cur.WithAttrs(spanSlogAttrs(s.traceID, s.spanID))
	}
	for _, op := range s.ops {
		switch op.kind {
		case slogSinkOpGroup:
			cur = cur.WithGroup(op.str)
		case slogSinkOpAttrs:
			cur = cur.WithAttrs(slices.Clone(op.attrs))
		case slogSinkOpValues:
			if ss, ok := cur.WithValues(slices.Clone(op.values)...).(logr.SlogSink); ok {
				cur = ss
			}
		case slogSinkOpName:
			if ss, ok := cur.WithName(op.str).(logr.SlogSink); ok {
				cur = ss
			}
		case slogSinkOpCallDepth:
			if cd, ok := cur.(logr.CallDepthLogSink); ok {
				if ss, ok := cd.WithCallDepth(op.callDepth).(logr.SlogSink); ok {
					cur = ss
				}
			}
		}
	}
	return cur
}

func (s *spanSlogSink) Init(logr.RuntimeInfo) {}

func (s *spanSlogSink) Enabled(level int) bool {
	if s.effective != nil {
		return s.effective.Enabled(level)
	}
	return s.sink.Enabled(level)
}

func (s *spanSlogSink) Info(level int, msg string, keysAndValues ...any) {
	if s.effective != nil {
		if h, ok := s.effective.(logr.CallStackHelperLogSink); ok {
			h.GetCallStackHelper()()
		}
		s.effective.Info(level, msg, keysAndValues...)
		return
	}
	if h, ok := s.sink.(logr.CallStackHelperLogSink); ok {
		h.GetCallStackHelper()()
	}
	if !s.hasSpan {
		s.sink.Info(level, msg, keysAndValues...)
		return
	}
	if len(keysAndValues) == 0 {
		s.sink.Info(level, msg, "trace_id", s.traceID, "span_id", s.spanID)
		return
	}
	s.sink.Info(level, msg, withSpanKVs(s.traceID, s.spanID, keysAndValues)...)
}

func (s *spanSlogSink) Error(err error, msg string, keysAndValues ...any) {
	if s.effective != nil {
		if h, ok := s.effective.(logr.CallStackHelperLogSink); ok {
			h.GetCallStackHelper()()
		}
		s.effective.Error(err, msg, keysAndValues...)
		return
	}
	if h, ok := s.sink.(logr.CallStackHelperLogSink); ok {
		h.GetCallStackHelper()()
	}
	if !s.hasSpan {
		s.sink.Error(err, msg, keysAndValues...)
		return
	}
	if len(keysAndValues) == 0 {
		s.sink.Error(err, msg, "trace_id", s.traceID, "span_id", s.spanID)
		return
	}
	s.sink.Error(err, msg, withSpanKVs(s.traceID, s.spanID, keysAndValues)...)
}

func (s *spanSlogSink) Handle(ctx context.Context, record slog.Record) error {
	if s.effective != nil {
		return s.effective.Handle(ctx, record)
	}
	if !s.hasSpan {
		return s.sink.Handle(ctx, record)
	}
	return s.sink.Handle(ctx, recordWithSpan(record, s.traceID, s.spanID))
}

func (s *spanSlogSink) WithAttrs(attrs []slog.Attr) logr.SlogSink {
	if len(attrs) == 0 {
		return s
	}
	if len(s.ops) == 0 {
		clone := *s
		clone.sink = s.sink.WithAttrs(attrs)
		return &clone
	}
	return &spanSlogSink{
		sink:      s.sink,
		ops:       appendSlogSinkOp(s.ops, slogSinkOp{kind: slogSinkOpAttrs, attrs: slices.Clone(attrs)}),
		effective: s.effective.WithAttrs(attrs),
		traceID:   s.traceID,
		spanID:    s.spanID,
		hasSpan:   s.hasSpan,
	}
}

func (s *spanSlogSink) WithGroup(name string) logr.SlogSink {
	if name == "" {
		return s
	}
	ops := appendSlogSinkOp(s.ops, slogSinkOp{kind: slogSinkOpGroup, str: name})
	next := &spanSlogSink{
		sink:    s.sink,
		ops:     ops,
		traceID: s.traceID,
		spanID:  s.spanID,
		hasSpan: s.hasSpan,
	}
	if s.effective != nil {
		next.effective = s.effective.WithGroup(name)
	} else {
		next.effective = next.buildEffective()
	}
	return next
}

func (s *spanSlogSink) WithValues(keysAndValues ...any) logr.LogSink {
	if len(keysAndValues) == 0 {
		return s
	}
	if len(s.ops) == 0 {
		return wrapSpanSink(s.sink.WithValues(keysAndValues...), s.traceID, s.spanID, s.hasSpan)
	}
	nextEff := s.effective.WithValues(keysAndValues...)
	if ss, ok := nextEff.(logr.SlogSink); ok {
		return &spanSlogSink{
			sink:      s.sink,
			ops:       appendSlogSinkOp(s.ops, slogSinkOp{kind: slogSinkOpValues, values: slices.Clone(keysAndValues)}),
			effective: ss,
			traceID:   s.traceID,
			spanID:    s.spanID,
			hasSpan:   s.hasSpan,
		}
	}
	return nextEff
}

func (s *spanSlogSink) WithName(name string) logr.LogSink {
	if len(s.ops) == 0 {
		return wrapSpanSink(s.sink.WithName(name), s.traceID, s.spanID, s.hasSpan)
	}
	nextEff := s.effective.WithName(name)
	if ss, ok := nextEff.(logr.SlogSink); ok {
		return &spanSlogSink{
			sink:      s.sink,
			ops:       appendSlogSinkOp(s.ops, slogSinkOp{kind: slogSinkOpName, str: name}),
			effective: ss,
			traceID:   s.traceID,
			spanID:    s.spanID,
			hasSpan:   s.hasSpan,
		}
	}
	return nextEff
}

func (s *spanSlogSink) WithCallDepth(depth int) logr.LogSink {
	if len(s.ops) == 0 {
		if cd, ok := s.sink.(logr.CallDepthLogSink); ok {
			return wrapSpanSink(cd.WithCallDepth(depth), s.traceID, s.spanID, s.hasSpan)
		}
		return s
	}
	if cd, ok := s.effective.(logr.CallDepthLogSink); ok {
		nextEff := cd.WithCallDepth(depth)
		if ss, ok := nextEff.(logr.SlogSink); ok {
			return &spanSlogSink{
				sink:      s.sink,
				ops:       appendSlogSinkOp(s.ops, slogSinkOp{kind: slogSinkOpCallDepth, callDepth: depth}),
				effective: ss,
				traceID:   s.traceID,
				spanID:    s.spanID,
				hasSpan:   s.hasSpan,
			}
		}
		return nextEff
	}
	return s
}

func (s *spanSlogSink) GetCallStackHelper() func() {
	target := s.sink
	if s.effective != nil {
		target = s.effective
	}
	if h, ok := target.(logr.CallStackHelperLogSink); ok {
		return h.GetCallStackHelper()
	}
	return noopHelper
}

type slogHandlerOp struct {
	group string
	attrs []slog.Attr
}

// spanSlogHandler wraps a native slog.Handler (from logr.FromSlogHandler,
// klog.SetSlogLogger, or logr.NewContextWithSlogLogger) so that
// logr.ToSlogHandler continues to unwrap it directly. This preserves native
// slog level filtering (e.g. WARN when configured at slog.LevelWarn),
// Record.PC, context propagation, and WithGroup behavior while avoiding
// duplicate trace_id/span_id keys across nested spans.
type spanSlogHandler struct {
	base      slog.Handler
	ops       []slogHandlerOp
	effective slog.Handler // non-nil only when len(ops) > 0
	traceID   trace.TraceID
	spanID    trace.SpanID
	hasSpan   bool
}

func (s *spanSlogHandler) withSpan(traceID trace.TraceID, spanID trace.SpanID, hasSpan bool) *spanSlogHandler {
	next := &spanSlogHandler{
		base:    s.base,
		ops:     s.ops,
		traceID: traceID,
		spanID:  spanID,
		hasSpan: hasSpan,
	}
	if len(next.ops) > 0 {
		next.effective = next.buildEffective()
	}
	return next
}

func (s *spanSlogHandler) buildEffective() slog.Handler {
	h := s.base
	if s.hasSpan {
		h = h.WithAttrs(spanSlogAttrs(s.traceID, s.spanID))
	}
	for _, op := range s.ops {
		if op.group != "" {
			h = h.WithGroup(op.group)
		} else if len(op.attrs) > 0 {
			h = h.WithAttrs(slices.Clone(op.attrs))
		}
	}
	return h
}

func (s *spanSlogHandler) Enabled(ctx context.Context, level slog.Level) bool {
	if s.effective != nil {
		return s.effective.Enabled(ctx, level)
	}
	return s.base.Enabled(ctx, level)
}

func (s *spanSlogHandler) Handle(ctx context.Context, record slog.Record) error {
	if s.effective != nil {
		return s.effective.Handle(ctx, record)
	}
	if !s.hasSpan {
		return s.base.Handle(ctx, record)
	}
	return s.base.Handle(ctx, recordWithSpan(record, s.traceID, s.spanID))
}

func (s *spanSlogHandler) WithAttrs(attrs []slog.Attr) slog.Handler {
	if len(attrs) == 0 {
		return s
	}
	if len(s.ops) == 0 {
		clone := *s
		clone.base = s.base.WithAttrs(attrs)
		return &clone
	}
	ops := make([]slogHandlerOp, len(s.ops)+1)
	copy(ops, s.ops)
	ops[len(s.ops)] = slogHandlerOp{attrs: slices.Clone(attrs)}
	return &spanSlogHandler{
		base:      s.base,
		ops:       ops,
		effective: s.effective.WithAttrs(attrs),
		traceID:   s.traceID,
		spanID:    s.spanID,
		hasSpan:   s.hasSpan,
	}
}

func (s *spanSlogHandler) WithGroup(name string) slog.Handler {
	if name == "" {
		return s
	}
	ops := make([]slogHandlerOp, len(s.ops)+1)
	copy(ops, s.ops)
	ops[len(s.ops)] = slogHandlerOp{group: name}
	next := &spanSlogHandler{
		base:    s.base,
		ops:     ops,
		traceID: s.traceID,
		spanID:  s.spanID,
		hasSpan: s.hasSpan,
	}
	if s.effective != nil {
		next.effective = s.effective.WithGroup(name)
	} else {
		next.effective = next.buildEffective()
	}
	return next
}
