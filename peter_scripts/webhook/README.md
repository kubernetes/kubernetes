# header-dumping admission webhook

A minimal HTTPS admission webhook for inspecting what the kube-apiserver sends to
webhooks — specifically the `Authorization` header. The stock
`registry.k8s.io/e2e-test-images/agnhost:2.56` `webhook` subcommand only logs the
request *body*, never the headers, so it is useless for this purpose. netexec's
`/header` only echoes headers back in the HTTP *response*, not to stdout.

Instead, this deploys a ~40-line Python server (shipped via ConfigMap, run on the
stock `python:3.12-slim` image — no image build required) that dumps **every
request header and the full body to stdout** and then returns an "allow"
AdmissionReview. Read the captured headers with `kubectl logs`.

## Layout

| File | What it is |
|------|------------|
| `00-namespace.yml` | `Namespace/webhook-test` |
| `20-configmap-server.yml` | the Python webhook server |
| `30-deployment.yml` | runs the server on `python:3.12-slim`, port 8443 |
| `40-service.yml` | `webhook-server`, 443 -> 8443 |
| `50-validatingwebhookconfiguration.yml` | registers the webhook, caBundle injected by `apply.sh` |
| `gen-certs.sh` | makes a CA + serving cert for `webhook-server.webhook-test.svc` |
| `apply.sh` | gen-certs, create the TLS secret (`webhook-server-tls`), inject caBundle, `kubectl apply` everything |
| `cleanup.sh` | tear it all down |

## Usage

```console
./apply.sh
# trigger the webhook (configmaps labelled webhook=test are what it watches):
kubectl -n default create configmap probe --from-literal=x=y
kubectl -n default label configmap probe webhook=test --overwrite
# or just create one already labelled:
kubectl create -f - <<'EOF'
apiVersion: v1
kind: ConfigMap
metadata:
  name: probe
  namespace: default
  labels:
    webhook: test
EOF

# read what the apiserver sent, Authorization header included:
kubectl -n webhook-test logs deploy/webhook-server
```

To scope what triggers the webhook, edit the `rules` / `objectSelector` in
`50-validatingwebhookconfiguration.yml`. It is deliberately narrow (only
ConfigMaps labelled `webhook=test`) and `failurePolicy: Ignore` so it cannot lock
you out of the cluster while you iterate on the apiserver side.

## Notes

- Port 8443 (unprivileged), Service maps 443 -> 8443.
- `admissionReviewVersions: ["v1"]`, `sideEffects: None`.
- The committed webhook config has a `CA_BUNDLE_PLACEHOLDER`; `apply.sh`
  substitutes the real base64 CA at apply time so no machine-specific blob is
  committed.
