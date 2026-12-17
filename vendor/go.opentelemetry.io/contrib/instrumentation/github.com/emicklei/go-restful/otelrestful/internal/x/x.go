// Copyright The OpenTelemetry Authors
// SPDX-License-Identifier: Apache-2.0

// Package x contains support for otelrestful experimental features.
//
// This package should only be used for features defined in the specification.
// It should not be used for experiments or new project ideas.
package x

import (
	"os"
	"strings"
)

// OptInMetrics defines which opt-in HTTP metrics are enabled via
// OTEL_GO_X_HTTP_METRICS_OPTIN.
var OptInMetrics = newListFeature("HTTP_METRICS_OPTIN")

// OptInSpanAttributes is an experimental feature flag that defines which
// opt-in HTTP span attributes should be recorded.
//
// To enable opt-in span attributes set the
// OTEL_GO_X_HTTP_SPAN_ATTRIBUTES_OPTIN environment variable to a
// comma-separated list of attribute names (e.g. "http.response.body.size").
var OptInSpanAttributes = newListFeature("HTTP_SPAN_ATTRIBUTES_OPTIN")

// ListFeature is an experimental feature control flag that holds a
// comma-separated list of enabled values.
type ListFeature struct {
	key string
}

func newListFeature(suffix string) ListFeature {
	const envKeyRoot = "OTEL_GO_X_"
	return ListFeature{key: envKeyRoot + suffix}
}

// Key returns the environment variable key that needs to be set to enable the
// feature.
func (f ListFeature) Key() string { return f.key }

// Enabled returns if value is listed in the feature.
func (f ListFeature) Enabled(value string) bool {
	if value == "" {
		return false
	}
	for v := range strings.SplitSeq(os.Getenv(f.key), ",") {
		if strings.TrimSpace(v) == value {
			return true
		}
	}
	return false
}
