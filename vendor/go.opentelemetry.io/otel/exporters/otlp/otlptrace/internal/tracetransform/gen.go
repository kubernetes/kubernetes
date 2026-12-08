// Copyright The OpenTelemetry Authors
// SPDX-License-Identifier: Apache-2.0

package tracetransform

//go:generate gotmpl --body=../../../../../internal/shared/otlp/transform/utf8.go.tmpl "--data={ \"pkg\": \"tracetransform\" }" --out=utf8.go
//go:generate gotmpl --body=../../../../../internal/shared/otlp/transform/utf8_test.go.tmpl "--data={ \"pkg\": \"tracetransform\" }" --out=utf8_test.go
