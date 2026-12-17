// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !go1.27 || fips140v1.0

package ssh

import (
	"crypto"
	"errors"
	"fmt"
	"io"
)

var mldsaKeyAlgos, mldsaCertAlgos []string

var errMLDSAUnsupported = fmt.Errorf("ssh: ML-DSA is not available in this build: %w",
	errors.ErrUnsupported)

var errNotMLDSAKey = errors.New("ssh: not an ML-DSA key")

func parseMLDSA(in []byte, algo string) (out PublicKey, rest []byte, err error) {
	return nil, nil, errMLDSAUnsupported
}

func parseComposite(in []byte, algo string) (out PublicKey, rest []byte, err error) {
	return nil, nil, errMLDSAUnsupported
}

func parseOpenSSHCompositePrivateKey(algo string, in []byte) (crypto.PrivateKey, error) {
	return nil, errMLDSAUnsupported
}

func marshalOpenSSHCompositePrivateKey(k *CompositePrivateKey, comment string) (keyType string, pubKey, rest []byte, err error) {
	return "", nil, nil, errMLDSAUnsupported
}

func newMLDSAPublicKey(key crypto.PublicKey) (PublicKey, error) {
	return nil, errNotMLDSAKey
}

func newSSHCompositePublicKey(key *CompositePublicKey) (PublicKey, error) {
	return nil, errMLDSAUnsupported
}

// CompositePrivateKey is a private key of a composite algorithm of
// [SSH-COMPOSITE-SIGS], such as [KeyAlgoMLDSA44Ed25519]. It implements
// [crypto.Signer].
//
// A CompositePrivateKey is safe for concurrent use.
type CompositePrivateKey struct {
	_ [0]func()
}

// CompositePublicKey is a public key of a composite algorithm of
// [SSH-COMPOSITE-SIGS].
//
// A CompositePublicKey is safe for concurrent use.
type CompositePublicKey struct {
	_ [0]func()
}

// GenerateCompositeKey generates a new private key for the composite
// algorithm algo, drawing random bytes from a secure source. The only
// supported algorithm is [KeyAlgoMLDSA44Ed25519].
//
// It returns an error wrapping [errors.ErrUnsupported] if algo is not a
// supported composite algorithm, before Go 1.27, or when using the FIPS 140-3
// Go Cryptographic Module v1.0.0.
func GenerateCompositeKey(algo string) (*CompositePrivateKey, error) {
	return nil, errMLDSAUnsupported
}

// NewCompositePrivateKey decodes a private key of the composite algorithm
// algo from its composite raw private key, defined in [SSH-COMPOSITE-SIGS],
// Section 4.1. For [KeyAlgoMLDSA44Ed25519], that is the 32-byte ML-DSA-44
// seed followed by the 32-byte Ed25519 seed. The component private keys must
// not be reused in a standalone key or in another composite key.
//
// It returns an error wrapping [errors.ErrUnsupported] if algo is not a
// supported composite algorithm, before Go 1.27, or when using the FIPS 140-3
// Go Cryptographic Module v1.0.0.
func NewCompositePrivateKey(algo string, key []byte) (*CompositePrivateKey, error) {
	return nil, errMLDSAUnsupported
}

// Algorithm returns the public key algorithm of k, such as
// [KeyAlgoMLDSA44Ed25519].
func (k *CompositePrivateKey) Algorithm() string {
	return ""
}

// Bytes returns the composite raw private key of k, as accepted by
// [NewCompositePrivateKey].
func (k *CompositePrivateKey) Bytes() []byte {
	return nil
}

// Public returns the corresponding [*CompositePublicKey].
func (k *CompositePrivateKey) Public() crypto.PublicKey {
	return &CompositePublicKey{}
}

// Equal reports whether k and x are the same key.
func (k *CompositePrivateKey) Equal(x crypto.PrivateKey) bool {
	return false
}

// Sign returns the composite signature of message with an empty context,
// defined in [SSH-COMPOSITE-SIGS], Section 4.2.2, not encoded in the SSH
// signature format. For [KeyAlgoMLDSA44Ed25519], that is the 2420-byte
// ML-DSA-44 signature followed by the 64-byte Ed25519 signature. The message
// is signed directly and must not be pre-hashed: opts.HashFunc must return
// zero. rand is ignored.
func (k *CompositePrivateKey) Sign(rand io.Reader, message []byte, opts crypto.SignerOpts) ([]byte, error) {
	return nil, errMLDSAUnsupported
}

// Algorithm returns the public key algorithm of k, such as
// [KeyAlgoMLDSA44Ed25519].
func (k *CompositePublicKey) Algorithm() string {
	return ""
}

// Equal reports whether k and x are the same key.
func (k *CompositePublicKey) Equal(x crypto.PublicKey) bool {
	return false
}
