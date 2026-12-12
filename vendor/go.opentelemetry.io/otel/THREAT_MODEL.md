# Threat model

See the
[OpenTelemetry Security Policy](https://github.com/open-telemetry/.github/blob/main/SECURITY.md)
for the security model, severity assessment, and private vulnerability reporting
process. It applies to all artifacts in this repository, except for the explicit
override below.

## What this project does and where untrusted input enters

- OpenTelemetry Go provides libraries for recording, processing, and exporting
  telemetry (traces, metrics, and logs) in Go applications, and for propagating
  trace context and baggage between services.
- Untrusted input can enter through telemetry data supplied by instrumented
  applications, including attributes and log bodies, through trace context and
  baggage extracted from incoming requests, and through responses from telemetry
  export destinations.

## Components that matter most / least

- All production packages in this repository are in scope. Prioritize context
  propagation and baggage parsing, SDK processing and resource management, and
  exporters that communicate over the network.
- The deprecated `bridge/opencensus`, `bridge/opentracing`, and `exporters/zipkin`
  modules have lower priority than active production modules.
- For OSS Scanner triage, set aside findings limited to development tools
  (`internal/tools`) or test-only code, as well as findings that require the
  attacker to already control operator-managed configuration, such as `OTEL_*`
  environment variables.
- Use tests, test helpers, and examples to exercise production code.

## How to exercise it

- Unit tests, integration tests, and executable examples are alongside the code
  in `*_test.go` files. Fuzz tests include those in `trace/trace_fuzz_test.go`.
- Run `make test` to test all modules. See [CONTRIBUTING.md](CONTRIBUTING.md) for
  development and verification instructions.
- See [.oss-scanner/README.md](.oss-scanner/README.md) for the prepared offline
  environment. The image includes the shared security policy at
  `/opt/oss-scanner/SECURITY.md`; this threat model's overrides still apply.

## How you rate severity

Follow the severity guidance and report requirements in the OpenTelemetry
Security Policy, assessing impact on both the SDK and the application using it.

### Availability override

For all artifacts in this repository, this threat model overrides the two
authenticated-client exclusions in the
[OpenTelemetry security model](https://github.com/open-telemetry/.github/blob/main/SECURITY.md#security-model).

Assess these reports for software weaknesses that can degrade availability
using the shared policy's
[availability criteria](https://github.com/open-telemetry/.github/blob/main/SECURITY.md#availability-assessment).

For example, a host application can pass baggage headers from an authenticated
caller to the core Go propagator. A flaw in the propagator could affect the host
application's availability.
