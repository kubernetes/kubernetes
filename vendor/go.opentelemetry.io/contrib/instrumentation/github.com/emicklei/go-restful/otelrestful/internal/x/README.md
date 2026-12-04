# Experimental Features

This package contains support for experimental features in `otelrestful`.
It should only be used for features defined in the OpenTelemetry specification.

## Body-Size Metrics

 HTTP server request and response body-size metrics remain enabled by default
 for backward compatibility. `OTEL_GO_X_HTTP_METRICS_OPTIN` does not control
 these metrics in `otelrestful`.

```sh
export OTEL_GO_X_HTTP_METRICS_OPTIN=http.server.request.body.size,http.server.response.body.size
```

# Feature Gates

The otelrestful package contains feature gates used to enable opt-in
development attributes of the [HTTP semantic conventions].

These attributes are still experimental in the semantic conventions, and may
change in backwards incompatible ways as feedback is applied.

## Features

- [Include Opt-In Span Attributes](#include-opt-in-span-attributes)

### Include Opt-In Span Attributes

To record [opt-in span attributes] of the HTTP span conventions, list them
comma-separated:

```console
export OTEL_GO_X_HTTP_SPAN_ATTRIBUTES_OPTIN=http.response.body.size
```

The supported attributes are:

- `http.response.body.size`, recorded on server spans produced by `OTelFilter`
  when the response has a positive content length.

Unknown names are ignored.

[opt-in span attributes]: https://github.com/open-telemetry/semantic-conventions/blob/main/docs/general/attribute-requirement-level.md#opt-in
[HTTP semantic conventions]: https://github.com/open-telemetry/semantic-conventions/blob/main/docs/http/http-spans.md
