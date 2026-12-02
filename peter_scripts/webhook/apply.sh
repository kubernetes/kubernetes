#!/usr/bin/env bash
# Generate certs, create the TLS secret, inject the caBundle, and apply everything.
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

./gen-certs.sh

kubectl apply -f 00-namespace.yml
kubectl apply -f 15-webhook-auth-sa.yml
kubectl apply -f 16-webhook-auth-rbac.yml

kubectl -n webhook-test create secret tls webhook-server-tls \
  --cert=certs/tls.crt --key=certs/tls.key \
  --dry-run=client -o yaml | kubectl apply -f -

kubectl apply -f 20-configmap-server.yml
kubectl apply -f 30-deployment.yml
kubectl apply -f 40-service.yml

CA_BUNDLE="$(base64 -w0 < certs/ca.crt 2>/dev/null || base64 < certs/ca.crt | tr -d '\n')"
sed "s|CA_BUNDLE_PLACEHOLDER|${CA_BUNDLE}|" 50-validatingwebhookconfiguration.yml \
  | kubectl apply -f -

echo
echo "Applied. Trigger it, then read the headers:"
echo "  kubectl -n default create configmap probe --from-literal=x=y"
echo "  kubectl -n default label configmap probe webhook=test --overwrite"
echo "  kubectl -n webhook-test logs deploy/webhook-server"

# kubectl logs -n webhook-test -l webhook=test
# kubectl edit configmap probe
