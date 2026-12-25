/*
Copyright The Kubernetes Authors.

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

package options

import (
	"crypto"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/mldsa"
	cryptorand "crypto/rand"
	"crypto/rsa"
	"fmt"
	"strings"
)

// The names match the kubelet's CertificateKeyAlgorithmType values so that
// components accept the same spelling.
const (
	keyAlgorithmECDSAP256 = "ECDSA-P256"
	keyAlgorithmECDSAP384 = "ECDSA-P384"
	keyAlgorithmRSA2048   = "RSA-2048"
	keyAlgorithmRSA3072   = "RSA-3072"
	keyAlgorithmRSA4096   = "RSA-4096"
	keyAlgorithmMLDSA44   = "ML-DSA-44"
	keyAlgorithmMLDSA65   = "ML-DSA-65"
	keyAlgorithmMLDSA87   = "ML-DSA-87"
)

var selfSignedKeyAlgorithms = []string{
	keyAlgorithmECDSAP256,
	keyAlgorithmECDSAP384,
	keyAlgorithmRSA2048,
	keyAlgorithmRSA3072,
	keyAlgorithmRSA4096,
	keyAlgorithmMLDSA44,
	keyAlgorithmMLDSA65,
	keyAlgorithmMLDSA87,
}

// selfSignedKeyGenerator returns the key generator for algorithm. An empty
// algorithm returns nil, which leaves certutil's default in place.
func selfSignedKeyGenerator(algorithm string) (func() (crypto.Signer, error), error) {
	switch algorithm {
	case "":
		return nil, nil
	case keyAlgorithmECDSAP256:
		return func() (crypto.Signer, error) { return ecdsa.GenerateKey(elliptic.P256(), cryptorand.Reader) }, nil
	case keyAlgorithmECDSAP384:
		return func() (crypto.Signer, error) { return ecdsa.GenerateKey(elliptic.P384(), cryptorand.Reader) }, nil
	case keyAlgorithmRSA2048:
		return func() (crypto.Signer, error) { return rsa.GenerateKey(cryptorand.Reader, 2048) }, nil
	case keyAlgorithmRSA3072:
		return func() (crypto.Signer, error) { return rsa.GenerateKey(cryptorand.Reader, 3072) }, nil
	case keyAlgorithmRSA4096:
		return func() (crypto.Signer, error) { return rsa.GenerateKey(cryptorand.Reader, 4096) }, nil
	case keyAlgorithmMLDSA44:
		return func() (crypto.Signer, error) { return mldsa.GenerateKey(mldsa.MLDSA44()) }, nil
	case keyAlgorithmMLDSA65:
		return func() (crypto.Signer, error) { return mldsa.GenerateKey(mldsa.MLDSA65()) }, nil
	case keyAlgorithmMLDSA87:
		return func() (crypto.Signer, error) { return mldsa.GenerateKey(mldsa.MLDSA87()) }, nil
	default:
		return nil, fmt.Errorf("unsupported key algorithm %q, must be one of: %s", algorithm, strings.Join(selfSignedKeyAlgorithms, ", "))
	}
}

// isMLDSAKeyAlgorithm reports whether algorithm is an ML-DSA variant. TLS only
// defines the ML-DSA signature schemes for TLS 1.3.
func isMLDSAKeyAlgorithm(algorithm string) bool {
	switch algorithm {
	case keyAlgorithmMLDSA44, keyAlgorithmMLDSA65, keyAlgorithmMLDSA87:
		return true
	}
	return false
}
