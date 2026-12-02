#!/usr/bin/env bash
# Generate a self-signed CA and a serving cert for the webhook Service.
# agnhost/python only does LoadX509KeyPair -- no client-cert verification -- so a
# plain serving cert signed by our own CA is all we need. The CA cert becomes the
# webhook config's caBundle.
set -euo pipefail

cd "$(dirname "$0")/certs"

SERVICE=webhook-server
NAMESPACE=webhook-test
CN="${SERVICE}.${NAMESPACE}.svc"

# CA
openssl genrsa -out ca.key 2048
openssl req -x509 -new -nodes -key ca.key -days 3650 \
  -subj "/CN=header-dumping-webhook-ca" -out ca.crt

# serving key + CSR
openssl genrsa -out tls.key 2048
cat > csr.conf <<EOF
[req]
req_extensions = v3_req
distinguished_name = dn
prompt = no
[dn]
CN = ${CN}
[v3_req]
keyUsage = keyEncipherment, digitalSignature
extendedKeyUsage = serverAuth
subjectAltName = @alt
[alt]
DNS.1 = ${CN}
DNS.2 = ${SERVICE}.${NAMESPACE}.svc.cluster.local
DNS.3 = ${SERVICE}.${NAMESPACE}
EOF
openssl req -new -key tls.key -subj "/CN=${CN}" -config csr.conf -out tls.csr

# sign
openssl x509 -req -in tls.csr -CA ca.crt -CAkey ca.key -CAcreateserial \
  -days 3650 -extensions v3_req -extfile csr.conf -out tls.crt

rm -f tls.csr csr.conf ca.srl
echo "certs written to $(pwd)"
