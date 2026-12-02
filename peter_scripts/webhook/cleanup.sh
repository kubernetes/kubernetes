#!/usr/bin/env bash
set -euo pipefail

kubectl delete validatingwebhookconfiguration header-dumping-webhook --ignore-not-found
kubectl delete clusterrolebinding webhook-auth-attest --ignore-not-found
kubectl delete clusterrole webhook-auth-attest --ignore-not-found
kubectl -n kube-system delete serviceaccount webhook-auth --ignore-not-found
kubectl delete namespace webhook-test --ignore-not-found
