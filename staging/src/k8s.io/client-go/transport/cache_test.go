/*
Copyright 2015 The Kubernetes Authors.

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

package transport

import (
	"context"
	"crypto/tls"
	"crypto/x509"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"reflect"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"
	"weak"

	utilnet "k8s.io/apimachinery/pkg/util/net"
	"k8s.io/apimachinery/pkg/util/wait"
	clientgofeaturegate "k8s.io/client-go/features"
	clientfeaturestesting "k8s.io/client-go/features/testing"
	"k8s.io/client-go/tools/metrics"
	testingclock "k8s.io/utils/clock/testing"
)

func TestTLSConfigKey(t *testing.T) {

	clientfeaturestesting.SetFeatureDuringTest(t, clientgofeaturegate.ClientsAllowCARotation, true)
	// Make sure config fields that don't affect the tls config don't affect the cache key
	identicalConfigurations := map[string]*Config{
		"empty":                {},
		"basic":                {Username: "bob", Password: "password"},
		"bearer":               {BearerToken: "token"},
		"user agent":           {UserAgent: "useragent"},
		"transport":            {Transport: http.DefaultTransport},
		"wrap transport":       {WrapTransport: func(http.RoundTripper) http.RoundTripper { return nil }},
		"connection pool of 1": {MinConnectionPoolSize: 1},
	}
	for nameA, valueA := range identicalConfigurations {
		for nameB, valueB := range identicalConfigurations {
			keyA, canCache, err := tlsConfigKey(valueA)
			if err != nil {
				t.Errorf("Unexpected error for %q: %v", nameA, err)
				continue
			}
			if !canCache {
				t.Errorf("Unexpected canCache=false")
				continue
			}
			keyB, canCache, err := tlsConfigKey(valueB)
			if err != nil {
				t.Errorf("Unexpected error for %q: %v", nameB, err)
				continue
			}
			if !canCache {
				t.Errorf("Unexpected canCache=false")
				continue
			}
			if keyA != keyB {
				t.Errorf("Expected identical cache keys for %q and %q, got:\n\t%s\n\t%s", nameA, nameB, keyA, keyB)
				continue
			}
			if keyA != (tlsCacheKey{}) {
				t.Errorf("Expected empty cache keys for %q and %q, got:\n\t%s\n\t%s", nameA, nameB, keyA, keyB)
				continue
			}
		}
	}

	// Make sure config fields that affect the tls config affect the cache key
	dialer := net.Dialer{}
	getCert := &GetCertHolder{GetCert: func() (*tls.Certificate, error) { return nil, nil }}
	caFile := writeCAFile(t, []byte(testCACert1))
	uniqueConfigurations := map[string]*Config{
		"proxy":                         {Proxy: func(request *http.Request) (*url.URL, error) { return nil, nil }},
		"no tls":                        {},
		"connection pool of 2":          {MinConnectionPoolSize: 2},
		"connection pool of 3":          {MinConnectionPoolSize: 3},
		"dialer":                        {DialHolder: &DialHolder{Dial: dialer.DialContext}},
		"dialer2":                       {DialHolder: &DialHolder{Dial: func(ctx context.Context, network, address string) (net.Conn, error) { return nil, nil }}},
		"insecure":                      {TLS: TLSConfig{Insecure: true}},
		"cadata 1":                      {TLS: TLSConfig{CAData: []byte{1}}},
		"cadata 2":                      {TLS: TLSConfig{CAData: []byte{2}}},
		"with only ca file":             {TLS: TLSConfig{CAFile: caFile}},
		"with both ca file and ca data": {TLS: TLSConfig{CAFile: caFile, CAData: []byte(testCACert1)}},
		"cert 1, key 1": {
			TLS: TLSConfig{
				CertData: []byte{1},
				KeyData:  []byte{1},
			},
		},
		"cert 1, key 1, servername 1": {
			TLS: TLSConfig{
				CertData:   []byte{1},
				KeyData:    []byte{1},
				ServerName: "1",
			},
		},
		"cert 1, key 1, servername 2": {
			TLS: TLSConfig{
				CertData:   []byte{1},
				KeyData:    []byte{1},
				ServerName: "2",
			},
		},
		"cert 1, key 2": {
			TLS: TLSConfig{
				CertData: []byte{1},
				KeyData:  []byte{2},
			},
		},
		"cert 2, key 1": {
			TLS: TLSConfig{
				CertData: []byte{2},
				KeyData:  []byte{1},
			},
		},
		"cert 2, key 2": {
			TLS: TLSConfig{
				CertData: []byte{2},
				KeyData:  []byte{2},
			},
		},
		"cadata 1, cert 1, key 1": {
			TLS: TLSConfig{
				CAData:   []byte{1},
				CertData: []byte{1},
				KeyData:  []byte{1},
			},
		},
		"getCert1": {
			TLS: TLSConfig{
				KeyData:       []byte{1},
				GetCertHolder: getCert,
			},
		},
		"getCert2": {
			TLS: TLSConfig{
				KeyData:       []byte{1},
				GetCertHolder: &GetCertHolder{GetCert: func() (*tls.Certificate, error) { return nil, nil }},
			},
		},
		"getCert1, key 2": {
			TLS: TLSConfig{
				KeyData:       []byte{2},
				GetCertHolder: getCert,
			},
		},
		"http2, http1.1": {TLS: TLSConfig{NextProtos: []string{"h2", "http/1.1"}}},
		"http1.1-only":   {TLS: TLSConfig{NextProtos: []string{"http/1.1"}}},
	}
	for nameA, valueA := range uniqueConfigurations {
		for nameB, valueB := range uniqueConfigurations {
			keyA, canCacheA, err := tlsConfigKey(valueA)
			if err != nil {
				t.Errorf("Unexpected error for %q: %v", nameA, err)
				continue
			}
			keyB, canCacheB, err := tlsConfigKey(valueB)
			if err != nil {
				t.Errorf("Unexpected error for %q: %v", nameB, err)
				continue
			}

			shouldCacheA := valueA.Proxy == nil
			if shouldCacheA != canCacheA {
				t.Error("Unexpected canCache=false for " + nameA)
			}

			configIsNotEmpty := !reflect.DeepEqual(*valueA, Config{})
			if keyA == (tlsCacheKey{}) && shouldCacheA && configIsNotEmpty {
				t.Errorf("Expected non-empty cache keys for %q and %q, got:\n\t%s\n\t%s", nameA, nameB, keyA, keyB)
				continue
			}

			// Make sure we get the same key on the same config
			if nameA == nameB {
				if keyA != keyB {
					t.Errorf("Expected identical cache keys for %q and %q, got:\n\t%s\n\t%s", nameA, nameB, keyA, keyB)
				}
				if canCacheA != canCacheB {
					t.Errorf("Expected identical canCache %q and %q, got:\n\t%v\n\t%v", nameA, nameB, canCacheA, canCacheB)
				}
				continue
			}

			if canCacheA && canCacheB {
				if keyA == keyB {
					t.Errorf("Expected unique cache keys for %q and %q, got:\n\t%s\n\t%s", nameA, nameB, keyA, keyB)
					continue
				}
			}
		}
	}
}

func TestTLSConfigKeyCARotationDisabled(t *testing.T) {
	clientfeaturestesting.SetFeatureDuringTest(t, clientgofeaturegate.ClientsAllowCARotation, false)

	caFile := writeCAFile(t, []byte(testCACert1))

	// When feature is disabled, CAFile-only config resolves CAData via
	// loadTLSFiles, so two configs with the same file content get the same key.
	config1 := &Config{TLS: TLSConfig{CAFile: caFile}}
	config2 := &Config{TLS: TLSConfig{CAData: []byte(testCACert1)}}

	if err := loadTLSFiles(config1); err != nil {
		t.Fatal(err)
	}
	if err := loadTLSFiles(config2); err != nil {
		t.Fatal(err)
	}

	key1, canCache1, err := tlsConfigKey(config1)
	if err != nil || !canCache1 {
		t.Fatalf("unexpected: err=%v, canCache=%v", err, canCache1)
	}

	key2, canCache2, err := tlsConfigKey(config2)
	if err != nil || !canCache2 {
		t.Fatalf("unexpected: err=%v, canCache=%v", err, canCache2)
	}

	if key1 != key2 {
		t.Error("Expected same cache key when feature is disabled (CAFile resolved to CAData)")
	}
	if config1.TLS.ReloadCAFiles {
		t.Error("Expected ReloadCAFiles=false when feature gate is disabled")
	}
}

// TestTLSTransportCacheCARotation tests transport cache behavior with CA rotation
func TestTLSTransportCacheCARotation(t *testing.T) {
	clientfeaturestesting.SetFeatureDuringTest(t, clientgofeaturegate.ClientsAllowCARotation, true)
	caFile := writeCAFile(t, []byte(testCACert1))
	testCases := []struct {
		name            string
		config          *Config
		expectWrapper   bool
		expectCacheable bool
	}{
		{
			name: "CA rotation should be enabled when only the CAFile is set",
			config: &Config{
				TLS: TLSConfig{
					CAFile: caFile,
				},
			},
			expectWrapper:   true,
			expectCacheable: true,
		},
		{
			name: "CA rotation should be disabled when both CAFile and CAData are set",
			config: &Config{
				TLS: TLSConfig{
					CAFile: caFile,
					CAData: []byte(testCACert1),
				},
			},
			expectWrapper:   false,
			expectCacheable: true,
		},
		{
			name: "CA rotation should be disabled when only the CAData is set",
			config: &Config{
				TLS: TLSConfig{
					CAData: []byte(testCACert1),
				},
			},
			expectWrapper:   false,
			expectCacheable: true,
		},
		{
			name: "no TLS config",
			config: &Config{
				TLS: TLSConfig{},
			},
			expectWrapper:   false,
			expectCacheable: false, // No TLS config means default transport
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			createCalls, _, _, _ := installFakeMetrics(t)
			tlsCaches := newTLSCache()

			rt, err := tlsCaches.get(tc.config)
			if err != nil {
				t.Fatalf("Unexpected error: %v", err)
			}

			if !tc.expectCacheable {
				// Should return default transport
				if rt != http.DefaultTransport {
					t.Errorf("Expected default transport, got %T", rt)
				}
				// canCache=true so getLocked fires "miss", but DefaultTransport
				// is returned before setLocked — the entry is never stored.
				if calls := createCalls.reset(); len(calls) != 1 || calls[0] != "miss" {
					t.Errorf("expected [miss], got %v", calls)
				}

				// A second call is also "miss" — nothing was stored.
				rt2, err := tlsCaches.get(tc.config)
				if err != nil {
					t.Fatal(err)
				}
				if rt2 != http.DefaultTransport {
					t.Errorf("second call: expected default transport, got %T", rt2)
				}
				if calls := createCalls.reset(); len(calls) != 1 || calls[0] != "miss" {
					t.Errorf("expected [miss] on second call (nothing stored), got %v", calls)
				}

				requireCacheLen(t, tlsCaches, 0)
				return
			}

			if calls := createCalls.reset(); len(calls) != 1 || calls[0] != "miss" {
				t.Errorf("expected [miss] on first get, got %v", calls)
			}

			if rt := rt.(*trackedTransport).rt; tc.expectWrapper {
				// Should be wrapped in atomicTransportHolder
				if _, ok := rt.(*atomicTransportHolder); !ok {
					t.Errorf("Expected atomicTransportHolder, got %T", rt)
				}
				if !tc.config.TLS.ReloadCAFiles {
					t.Errorf("Expected ReloadCAFiles to be true, got %v", tc.config.TLS.ReloadCAFiles)
				}
			} else {
				// Should be a regular http.Transport
				if _, ok := rt.(*http.Transport); !ok {
					t.Errorf("Expected *http.Transport, got %T", rt)
				}
			}

			// Test caching: second call should return the same instance
			rt2, err := tlsCaches.get(tc.config)
			if err != nil {
				t.Fatalf("Unexpected error on second call: %v", err)
			}
			if rt != rt2 {
				t.Error("Expected same transport instance from cache")
			}
			if calls := createCalls.reset(); len(calls) != 1 || calls[0] != "hit" {
				t.Errorf("expected [hit] on second get, got %v", calls)
			}

			requireCacheLen(t, tlsCaches, 1)
		})
	}
}

func TestTLSTransportCacheCARotationDisabled(t *testing.T) {
	clientfeaturestesting.SetFeatureDuringTest(t, clientgofeaturegate.ClientsAllowCARotation, false)

	caFile := writeCAFile(t, []byte(testCACert1))
	cache := newTLSCache()

	rt, err := cache.get(&Config{TLS: TLSConfig{CAFile: caFile}})
	if err != nil {
		t.Fatalf("Unexpected error: %v", err)
	}

	rt = rt.(*trackedTransport).rt
	if _, ok := rt.(*atomicTransportHolder); ok {
		t.Error("Expected plain *http.Transport when feature gate is disabled, got atomicTransportHolder")
	}
	if _, ok := rt.(*http.Transport); !ok {
		t.Errorf("Expected *http.Transport, got %T", rt)
	}
}

func TestEmptyCAFileRotationLifecycle(t *testing.T) {
	// Enable the feature gate for the duration of the test
	clientfeaturestesting.SetFeatureDuringTest(t, clientgofeaturegate.ClientsAllowCARotation, true)

	// Create a valid file path, but with empty cert data
	emptyFile := writeCAFile(t, []byte{})

	config := &Config{
		TLS: TLSConfig{
			CAFile: emptyFile,
		},
	}

	tlsCaches := newTLSCache()

	rt, err := tlsCaches.get(config)
	if err != nil {
		t.Fatalf("Unexpected error getting transport: %v", err)
	}

	// Verify newAtomicTransportHolder is successfully generated
	holder, ok := rt.(*trackedTransport).rt.(*atomicTransportHolder)
	if !ok {
		t.Fatalf("Expected atomicTransportHolder, got %T", rt)
	}

	// Verify the initial state: RootCAs should be non-nil but empty
	initialTransport := holder.getTransport(context.Background())

	if initialTransport.GetRootCAs() == nil {
		t.Fatal("Expected RootCAs to be non-nil for an empty CA file (should be an empty CertPool)")
	}
	emptyPool := x509.NewCertPool()
	if !initialTransport.GetRootCAs().Equal(emptyPool) {
		t.Fatal("Expected initially empty RootCAs")
	}

	// Write valid cert data into the CA file
	if err := os.WriteFile(emptyFile, []byte(testCACert1), 0644); err != nil {
		t.Fatalf("Failed to write to CA file: %v", err)
	}

	holder.mu.Lock()
	// Set last checked time far in the past to force a refresh on next getTransport call
	holder.transportLastChecked = time.Now().Add(-time.Hour)
	holder.mu.Unlock()

	refreshedTransport := holder.getTransport(context.Background())

	// Verify the refresh succeeded and the cert pool is now populated
	if refreshedTransport.GetRootCAs().Equal(emptyPool) {
		t.Fatal("Expected RootCAs to be populated after writing valid cert data and refreshing")
	}
}

// TestCacheHoldAfterCARotation verifies that holding the *atomicTransportHolder
// keeps the cache entry alive even after CA rotation swaps the inner transport.
func TestCacheHoldAfterCARotation(t *testing.T) {
	clientfeaturestesting.SetFeatureDuringTest(t, clientgofeaturegate.ClientsAllowTLSCacheGC, true)
	clientfeaturestesting.SetFeatureDuringTest(t, clientgofeaturegate.ClientsAllowCARotation, true)
	_, gcCalls, _, _ := installFakeMetrics(t)

	caFile := writeCAFile(t, []byte(testCACert1))

	cache := newTLSCache()

	rt, err := cache.get(&Config{TLS: TLSConfig{ServerName: "reload-test", CAFile: caFile}})
	if err != nil {
		t.Fatal(err)
	}
	requireCacheLen(t, cache, 1)

	holder := rt.(*trackedTransport).rt.(*atomicTransportHolder)

	originalInner := holder.getTransport(context.Background())
	if originalInner == nil {
		t.Fatal("expected non-nil transport")
	}

	// Simulate CA rotation.
	if err := os.WriteFile(caFile, []byte(testCACert2), 0644); err != nil {
		t.Fatal(err)
	}
	holder.mu.Lock()
	holder.transportLastChecked = time.Now().Add(-time.Hour)
	holder.mu.Unlock()

	newInner := holder.getTransport(context.Background())
	if newInner == nil {
		t.Fatal("expected non-nil transport after rotation")
	}
	if newInner == originalInner {
		t.Fatal("expected transport to change after CA rotation")
	}

	// Cache entry must survive because the holder is alive.
	for range 3 {
		runtime.GC()
	}
	requireCacheLen(t, cache, 1)
	runtime.KeepAlive(rt)

	pollCacheSizeWithGC(t, cache, 0)
	if calls := gcCalls.reset(); len(calls) != 1 || calls[0] != "deleted" {
		t.Errorf("expected [deleted] after eviction, got %v", calls)
	}
}

// TestCacheGCDisabledNoEviction verifies that with the GC feature gate disabled,
// cache entries are stored in strongTransports and never evicted.
func TestCacheGCDisabledNoEviction(t *testing.T) {
	clientfeaturestesting.SetFeatureDuringTest(t, clientgofeaturegate.ClientsAllowTLSCacheGC, false)
	createCalls, gcCalls, _, cacheEntries := installFakeMetrics(t)

	cache := newTLSCache()

	rt, err := cache.get(&Config{TLS: TLSConfig{ServerName: "gc-disabled-test"}})
	if err != nil {
		t.Fatal(err)
	}

	if calls := createCalls.reset(); len(calls) != 1 || calls[0] != "miss" {
		t.Errorf("expected [miss], got %v", calls)
	}

	if _, ok := rt.(*trackedTransport); ok {
		t.Error("expected plain transport, not *trackedTransport, when GC is disabled")
	}

	rt2, err := cache.get(&Config{TLS: TLSConfig{ServerName: "gc-disabled-test"}})
	if err != nil {
		t.Fatal(err)
	}
	if rt != rt2 {
		t.Error("expected cache hit to return same transport")
	}
	if calls := createCalls.reset(); len(calls) != 1 || calls[0] != "hit" {
		t.Errorf("expected [hit], got %v", calls)
	}

	requireCacheLen(t, cache, 1)

	runtime.KeepAlive(rt)
	for range 10 {
		runtime.GC()
	}
	requireCacheLen(t, cache, 1)

	if calls := gcCalls.reset(); len(calls) != 0 {
		t.Errorf("expected no GC cache calls when GC is disabled, got %v", calls)
	}

	// Both get() calls observe 1 — the defer evaluates lenLocked() after setLocked stores.
	if values := cacheEntries.reset(); len(values) != 2 || values[0] != 1 || values[1] != 1 {
		t.Errorf("expected cache entries observations [1 1], got %v", values)
	}
}

// TestCacheReviveAfterDrop verifies that when rt1 is still alive (via KeepAlive),
// a second get() for the same key is a deterministic cache hit.
func TestCacheReviveAfterDrop(t *testing.T) {
	clientfeaturestesting.SetFeatureDuringTest(t, clientgofeaturegate.ClientsAllowTLSCacheGC, true)
	createCalls, _, _, _ := installFakeMetrics(t)

	cache := newTLSCache()

	config := &Config{TLS: TLSConfig{ServerName: "keep-alive-test"}}

	rt1, err := cache.get(config)
	if err != nil {
		t.Fatal(err)
	}
	requireCacheLen(t, cache, 1)
	createCalls.reset()

	// rt1 is alive here, so the weak pointer must still resolve.
	rt2, err := cache.get(config)
	if err != nil {
		t.Fatal(err)
	}
	// rt1 and rt2 are the same object (cache hit).
	if rt1 != rt2 {
		t.Error("expected same transport (cache hit) since rt1 is still alive")
	}
	if calls := createCalls.reset(); len(calls) != 1 || calls[0] != "hit" {
		t.Errorf("expected [hit], got %v", calls)
	}
	requireCacheLen(t, cache, 1)

	runtime.KeepAlive(rt1)
	pollCacheSizeWithGC(t, cache, 0)
}

// TestUncacheableCertRotationLeak verifies that the cert rotation goroutine
// is stopped when an uncacheable transport is garbage collected.
func TestUncacheableCertRotationLeak(t *testing.T) {
	clientfeaturestesting.SetFeatureDuringTest(t, clientgofeaturegate.ClientsAllowTLSCacheGC, true)
	_, _, rotationGCCalls, _ := installFakeMetrics(t)

	certFile := writeCAFile(t, []byte(certData))
	keyFile := writeCAFile(t, []byte(keyData))

	cache := newTLSCache()

	baseline := runtime.NumGoroutine()

	rt, err := cache.get(&Config{
		TLS: TLSConfig{
			CertFile: certFile,
			KeyFile:  keyFile,
		},
		Proxy: func(*http.Request) (*url.URL, error) { return nil, nil }, // force uncacheable
	})
	if err != nil {
		t.Fatal(err)
	}

	requireCacheLen(t, cache, 0)

	afterCreate := runtime.NumGoroutine()
	if afterCreate <= baseline {
		t.Fatalf("expected goroutine count to increase after creating transport with cert rotation, got baseline=%d after=%d", baseline, afterCreate)
	}

	runtime.KeepAlive(rt)

	err = wait.PollUntilContextTimeout(t.Context(), 10*time.Millisecond, 10*time.Second, true, func(_ context.Context) (bool, error) {
		runtime.GC()
		return runtime.NumGoroutine() <= baseline, nil
	})
	if err != nil {
		t.Errorf("goroutine leak: cert rotation goroutine was not stopped for uncacheable transport (baseline=%d current=%d)", baseline, runtime.NumGoroutine())
	}

	if n := rotationGCCalls.count.Load(); n != 1 {
		t.Errorf("expected TransportCertRotationGCCalls=1, got %d", n)
	}
}

// TestCacheableCertRotationLeak verifies that the cert rotation goroutine
// is stopped when a cacheable transport with cert rotation is garbage collected.
// This exercises the canCache=true && cancel != nil path through setLocked.
func TestCacheableCertRotationLeak(t *testing.T) {
	clientfeaturestesting.SetFeatureDuringTest(t, clientgofeaturegate.ClientsAllowTLSCacheGC, true)
	_, gcCalls, rotationGCCalls, _ := installFakeMetrics(t)

	certFile := writeCAFile(t, []byte(certData))
	keyFile := writeCAFile(t, []byte(keyData))

	cache := newTLSCache()

	baseline := runtime.NumGoroutine()

	// CertFile+KeyFile triggers ReloadTLSFiles and the cert rotation goroutine.
	// No Proxy means canCache=true.
	rt, err := cache.get(&Config{
		TLS: TLSConfig{
			CertFile:   certFile,
			KeyFile:    keyFile,
			ServerName: "cacheable-cert-rotation-test",
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	requireCacheLen(t, cache, 1)

	afterCreate := runtime.NumGoroutine()
	if afterCreate <= baseline {
		t.Fatalf("expected goroutine count to increase after creating transport with cert rotation, got baseline=%d after=%d", baseline, afterCreate)
	}

	runtime.KeepAlive(rt)

	gcCalls.reset()
	pollCacheSizeWithGC(t, cache, 0)

	err = wait.PollUntilContextTimeout(t.Context(), 10*time.Millisecond, 10*time.Second, true, func(_ context.Context) (bool, error) {
		runtime.GC()
		return runtime.NumGoroutine() <= baseline, nil
	})
	if err != nil {
		t.Errorf("goroutine leak: cert rotation goroutine was not stopped for cacheable transport (baseline=%d current=%d)", baseline, runtime.NumGoroutine())
	}

	if n := rotationGCCalls.count.Load(); n != 1 {
		t.Errorf("expected TransportCertRotationGCCalls=1, got %d", n)
	}
	if calls := gcCalls.reset(); len(calls) != 1 || calls[0] != "deleted" {
		t.Errorf("expected [deleted], got %v", calls)
	}
}

// TestCacheGCDisabledCertRotationNoCancel verifies that with the GC feature gate
// disabled, the cert rotation goroutine is NOT stopped (pre-GC behavior).
func TestCacheGCDisabledCertRotationNoCancel(t *testing.T) {
	clientfeaturestesting.SetFeatureDuringTest(t, clientgofeaturegate.ClientsAllowTLSCacheGC, false)
	_, _, rotationGCCalls, _ := installFakeMetrics(t)

	certFile := writeCAFile(t, []byte(certData))
	keyFile := writeCAFile(t, []byte(keyData))

	cache := newTLSCache()

	baseline := runtime.NumGoroutine()

	rt, err := cache.get(&Config{
		TLS: TLSConfig{
			CertFile:   certFile,
			KeyFile:    keyFile,
			ServerName: "gc-disabled-cert-rotation",
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	afterCreate := runtime.NumGoroutine()
	if afterCreate <= baseline {
		t.Fatalf("expected cert rotation goroutine to start, got baseline=%d after=%d", baseline, afterCreate)
	}

	// Drop rt after this point
	// if GC cleanup were enabled, cancel would fire and the goroutine would stop.
	runtime.KeepAlive(rt)

	for range 10 {
		runtime.GC()
		runtime.Gosched()
	}
	time.Sleep(50 * time.Millisecond) // let any potential cleanup callbacks run

	if n := rotationGCCalls.count.Load(); n != 0 {
		t.Errorf("expected TransportCertRotationGCCalls=0 when GC disabled, got %d", n)
	}

	// Goroutine must still be running — cancel was intentionally discarded.
	if runtime.NumGoroutine() <= baseline {
		t.Error("cert rotation goroutine was stopped — it should run indefinitely when GC is disabled")
	}
}

// TestCacheStaleEvictionSkipped verifies that when a GC cleanup fires for an
// old entry after the map slot has been replaced, the deletion is skipped.
// We force this by replacing the map entry while the old trackedTransport
// is still alive, then dropping it so its cleanup fires against the new entry.
func TestCacheStaleEvictionSkipped(t *testing.T) {
	clientfeaturestesting.SetFeatureDuringTest(t, clientgofeaturegate.ClientsAllowTLSCacheGC, true)
	_, gcCalls, _, _ := installFakeMetrics(t)

	cache := newTLSCache()

	cfg := &Config{TLS: TLSConfig{ServerName: "stale-test"}}
	rt1, err := cache.get(cfg)
	if err != nil {
		t.Fatal(err)
	}
	requireCacheLen(t, cache, 1)

	// Replace the map entry while rt1 is still alive. This simulates a
	// concurrent get() that created a new entry for the same key.
	key, _, _ := tlsConfigKey(cfg)
	cache.mu.Lock()
	replacement := &trackedTransport{rt: &http.Transport{}}
	cache.transports[key] = weak.Make(replacement)
	cache.mu.Unlock()

	// Drop rt1 after this point. Its cleanup fires and sees c.transports[key] != wp -> "skipped".
	runtime.KeepAlive(rt1)
	gcCalls.reset()

	err = wait.PollUntilContextTimeout(t.Context(), 10*time.Millisecond, 10*time.Second, true, func(_ context.Context) (bool, error) {
		runtime.GC()
		gcCalls.mu.Lock()
		n := len(gcCalls.calls)
		gcCalls.mu.Unlock()
		return n > 0, nil
	})
	if err != nil {
		t.Fatal("timed out waiting for stale cleanup to fire")
	}

	calls := gcCalls.reset()
	if len(calls) != 1 || calls[0] != "skipped" {
		t.Errorf("expected [skipped], got %v", calls)
	}

	// The replacement entry must still be in the map because of the keep alive
	requireCacheLen(t, cache, 1)
	runtime.KeepAlive(replacement)
}

// TestCacheLeak does a black box test of TLS cache GC from New.
// It uses a large number of cache entries generated in parallel.
func TestCacheLeak(t *testing.T) {
	clientfeaturestesting.SetFeatureDuringTest(t, clientgofeaturegate.ClientsAllowTLSCacheGC, true)
	_, gcCalls, _, cacheEntries := installFakeMetrics(t)

	pollCacheSizeWithGC(t, tlsCache, 0) // clean start with global cache

	rt1, err := New(&Config{TLS: TLSConfig{ServerName: "1"}})
	if err != nil {
		t.Fatal(err)
	}
	rt2, err := New(&Config{TLS: TLSConfig{ServerName: "2"}})
	if err != nil {
		t.Fatal(err)
	}
	rt3, err := New(&Config{TLS: TLSConfig{ServerName: "1"}})
	if err != nil {
		t.Fatal(err)
	}

	requireCacheLen(t, tlsCache, 2) // rt1 and rt2 (rt3 is the same as rt1)

	var wg wait.Group
	var d net.Dialer
	var rts []http.RoundTripper
	var rtsLock sync.Mutex
	for i := range 1_000 { // outer loop forces cache miss via dialer
		dh := &DialHolder{Dial: d.DialContext}
		for range i%7 + 1 { // inner loop exercises each cache value having 1 to N references
			wg.Start(func() {
				rt, err := New(&Config{DialHolder: dh})
				if err != nil {
					panic(err)
				}
				rtsLock.Lock()
				rts = append(rts, rt) // keep a live reference to the round tripper
				rtsLock.Unlock()
			})
		}
	}
	wg.Wait()

	requireCacheLen(t, tlsCache, 1_000+2) // rts and rt1 and rt2 (rt3 is the same as rt1)

	runtime.KeepAlive(rts) // prevent round trippers from being GC'd too early

	// Reset before the eviction we want to measure.
	gcCalls.reset()
	cacheEntries.reset()

	pollCacheSizeWithGC(t, tlsCache, 2) // rt1 and rt2 (rt3 is the same as rt1)

	calls := gcCalls.reset()
	deletedCount := 0
	for _, c := range calls {
		if c == "deleted" {
			deletedCount++
		} else {
			t.Errorf("expected deleted call, got %s", c)
		}
	}
	if deletedCount != 1_000 {
		t.Errorf("expected 1000 deleted calls, got %d (total calls: %d)", deletedCount, len(calls))
	}

	// Each "deleted" cleanup calls Observe(lenLocked()). The last observation
	// should be 2 (rt1 and rt2 remain).
	evictionObservations := cacheEntries.reset()
	if len(evictionObservations) != 1000 {
		t.Errorf("expected exactly 1000 cache entries observations from GC cleanup, got %d", len(evictionObservations))
	} else if last := evictionObservations[len(evictionObservations)-1]; last != 2 {
		t.Errorf("expected last cache entries observation to be 2 (rt1+rt2 remain), got %d", last)
	}

	runtime.KeepAlive(rt1)
	runtime.KeepAlive(rt2)
	runtime.KeepAlive(rt3)

	pollCacheSizeWithGC(t, tlsCache, 0)

	calls = gcCalls.reset()
	if len(calls) != 2 || calls[0] != "deleted" || calls[1] != "deleted" {
		t.Errorf("expected 2 deleted calls for rt1/rt2, got %v", calls)
	}
}

func requireCacheLen(t *testing.T, c *tlsTransportCache, want int) {
	t.Helper()

	if cacheLen(t, c) != want {
		t.Fatalf("cache len %d, want %d", cacheLen(t, c), want)
	}
}

func cacheLen(t *testing.T, c *tlsTransportCache) int {
	t.Helper()

	c.mu.Lock()
	defer c.mu.Unlock()

	if !clientgofeaturegate.FeatureGates().Enabled(clientgofeaturegate.ClientsAllowTLSCacheGC) {
		if len(c.transports) != 0 {
			t.Fatalf("transports len %d must be 0", len(c.transports))
		}
		return len(c.strongTransports)
	}

	if len(c.strongTransports) != 0 {
		t.Fatalf("strongTransports len %d must be 0", len(c.strongTransports))
	}
	return len(c.transports)
}

func pollCacheSizeWithGC(t *testing.T, c *tlsTransportCache, want int) {
	t.Helper()

	if err := wait.PollUntilContextTimeout(t.Context(), 10*time.Millisecond, 10*time.Second, true, func(_ context.Context) (done bool, _ error) {
		runtime.GC() // run the garbage collector so the cleanups run
		return cacheLen(t, c) == want, nil
	}); err != nil {
		t.Fatalf("cache len %d, want %d: %v", cacheLen(t, c), want, err)
	}

	// make sure the cache size is stable even when more GC's happen
	// three times should be enough to make the test flake if the implementation is buggy
	for range 3 {
		runtime.GC()
	}
	requireCacheLen(t, c, want)
}

type recordingCreateCalls struct {
	mu    sync.Mutex
	calls []string
}

func (r *recordingCreateCalls) Increment(result string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.calls = append(r.calls, result)
}

func (r *recordingCreateCalls) reset() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	c := r.calls
	r.calls = nil
	return c
}

type recordingCacheGCCalls struct {
	mu    sync.Mutex
	calls []string
}

func (r *recordingCacheGCCalls) Increment(result string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.calls = append(r.calls, result)
}

func (r *recordingCacheGCCalls) reset() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	c := r.calls
	r.calls = nil
	return c
}

type recordingCertRotationGCCalls struct {
	count atomic.Int64
}

func (r *recordingCertRotationGCCalls) Increment() {
	r.count.Add(1)
}

type recordingCacheEntries struct {
	mu     sync.Mutex
	values []int
}

func (r *recordingCacheEntries) Observe(n int) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.values = append(r.values, n)
}

func (r *recordingCacheEntries) reset() []int {
	r.mu.Lock()
	defer r.mu.Unlock()
	v := r.values
	r.values = nil
	return v
}

func installFakeMetrics(t *testing.T) (*recordingCreateCalls, *recordingCacheGCCalls, *recordingCertRotationGCCalls, *recordingCacheEntries) {
	createCalls := &recordingCreateCalls{}
	gcCalls := &recordingCacheGCCalls{}
	rotationGCCalls := &recordingCertRotationGCCalls{}
	cacheEntries := &recordingCacheEntries{}

	origCreate := metrics.TransportCreateCalls
	origGC := metrics.TransportCacheGCCalls
	origRotationGC := metrics.TransportCertRotationGCCalls
	origEntries := metrics.TransportCacheEntries
	metrics.TransportCreateCalls = createCalls
	metrics.TransportCacheGCCalls = gcCalls
	metrics.TransportCertRotationGCCalls = rotationGCCalls
	metrics.TransportCacheEntries = cacheEntries
	t.Cleanup(func() {
		metrics.TransportCreateCalls = origCreate
		metrics.TransportCacheGCCalls = origGC
		metrics.TransportCertRotationGCCalls = origRotationGC
		metrics.TransportCacheEntries = origEntries
	})
	return createCalls, gcCalls, rotationGCCalls, cacheEntries
}

// TestConnectionPoolIsCached verifies that a connection pool is cached like any
// other transport, so that constructing clients repeatedly reuses the pool
// instead of creating new transports and connections.
func TestConnectionPoolIsCached(t *testing.T) {
	for name, config := range map[string]*Config{
		"tls":    {MinConnectionPoolSize: 3, TLS: TLSConfig{ServerName: "pool-test"}},
		"no tls": {MinConnectionPoolSize: 3},
	} {
		t.Run(name, func(t *testing.T) {
			createCalls, _, _, _ := installFakeMetrics(t)
			cache := newTLSCache()

			rt1, err := cache.get(config)
			if err != nil {
				t.Fatal(err)
			}
			rt2, err := cache.get(config)
			if err != nil {
				t.Fatal(err)
			}
			if rt1 != rt2 {
				t.Error("expected the same transport (cache hit)")
			}
			if calls := createCalls.reset(); !reflect.DeepEqual(calls, []string{"miss", "hit"}) {
				t.Errorf("expected [miss hit], got %v", calls)
			}
			requireCacheLen(t, cache, 1)

			pool := unwrapConnectionPool(t, rt1)
			if len(pool.members) != 3 {
				t.Fatalf("expected 3 members, got %d", len(pool.members))
			}
			seen := map[http.RoundTripper]bool{}
			for i, m := range pool.members {
				if _, ok := m.rt.(*rotatableCAHTTPTransport); !ok {
					t.Errorf("member %d: expected *rotatableCAHTTPTransport, got %T", i, m.rt)
				}
				if seen[m.rt] {
					t.Errorf("member %d: expected a separate transport", i)
				}
				seen[m.rt] = true
			}
		})
	}
}

// TestConnectionPoolFeatureGateDisabled verifies that with the
// ClientsAllowConnectionPool feature disabled, MinConnectionPoolSize is ignored:
// the config gets the same transport as the same config without a pool.
func TestConnectionPoolFeatureGateDisabled(t *testing.T) {
	clientfeaturestesting.SetFeatureDuringTest(t, clientgofeaturegate.ClientsAllowConnectionPool, false)

	for name, tc := range map[string]struct{ pooled, plain *Config }{
		"tls": {
			pooled: &Config{MinConnectionPoolSize: 3, TLS: TLSConfig{ServerName: "pool-test"}},
			plain:  &Config{TLS: TLSConfig{ServerName: "pool-test"}},
		},
		"no tls": {
			pooled: &Config{MinConnectionPoolSize: 3},
			plain:  &Config{},
		},
	} {
		t.Run(name, func(t *testing.T) {
			cache := newTLSCache()
			pooled, err := cache.get(tc.pooled)
			if err != nil {
				t.Fatal(err)
			}
			plain, err := cache.get(tc.plain)
			if err != nil {
				t.Fatal(err)
			}
			if pooled != plain {
				t.Errorf("expected the same transport as without a connection pool, got %T and %T", pooled, plain)
			}
		})
	}
}

// TestConnectionPoolCARotation verifies that with CA reloading, a single
// holder rotates the CAs of all pool members at once, and that a failed reload
// leaves all members on the old CAs.
func TestConnectionPoolCARotation(t *testing.T) {
	clientfeaturestesting.SetFeatureDuringTest(t, clientgofeaturegate.ClientsAllowCARotation, true)

	caFile := writeCAFile(t, []byte(testCACert1))
	rt, err := newTLSCache().get(&Config{MinConnectionPoolSize: 3, TLS: TLSConfig{CAFile: caFile}})
	if err != nil {
		t.Fatal(err)
	}
	holder, ok := rt.(*trackedTransport).rt.(*atomicTransportHolder)
	if !ok {
		t.Fatalf("expected a single atomicTransportHolder around the pool, got %T", rt.(*trackedTransport).rt)
	}
	clock := testingclock.NewFakeClock(time.Now())
	holder.clock = clock
	holder.transportLastChecked = clock.Now()

	requireMembersCAs := func(t *testing.T, pool *connectionPool, want []byte) {
		t.Helper()
		wantPool, err := rootCertPool(want)
		if err != nil {
			t.Fatal(err)
		}
		for i, m := range pool.members {
			if !m.rt.GetRootCAs().Equal(wantPool) {
				t.Errorf("member %d: unexpected root CAs", i)
			}
		}
	}
	initial := holder.getTransport(t.Context()).(*connectionPool)
	requireMembersCAs(t, initial, []byte(testCACert1))

	// A failed reload leaves all members on the old CAs.
	if err := os.WriteFile(caFile, nil, 0644); err != nil {
		t.Fatal(err)
	}
	clock.Step(holder.caRefreshDuration + time.Second)
	if got := holder.getTransport(t.Context()); got != initial {
		t.Fatal("expected the pool not to be replaced after a failed reload")
	}
	requireMembersCAs(t, initial, []byte(testCACert1))

	// A successful reload replaces the CAs of all members at once.
	_, _, newCA := generateServerCertAndCA(t)
	if err := os.WriteFile(caFile, newCA, 0644); err != nil {
		t.Fatal(err)
	}
	clock.Step(holder.caRefreshDuration + time.Second)
	rotated := holder.getTransport(t.Context()).(*connectionPool)
	if rotated == initial {
		t.Fatal("expected a new pool after the CA file changed")
	}
	if len(rotated.members) != 3 {
		t.Fatalf("expected 3 members, got %d", len(rotated.members))
	}
	requireMembersCAs(t, rotated, newCA)
	requireMembersCAs(t, initial, []byte(testCACert1))
}

// TestConnectionPoolCertRotationLeak verifies that a connection pool starts a
// single cert rotation goroutine, shared by all members, and that it is
// stopped when the pool is garbage collected.
func TestConnectionPoolCertRotationLeak(t *testing.T) {
	clientfeaturestesting.SetFeatureDuringTest(t, clientgofeaturegate.ClientsAllowTLSCacheGC, true)
	_, gcCalls, rotationGCCalls, _ := installFakeMetrics(t)

	certFile := writeCAFile(t, []byte(certData))
	keyFile := writeCAFile(t, []byte(keyData))

	cache := newTLSCache()

	baseline := runtime.NumGoroutine()

	rt, err := cache.get(&Config{
		MinConnectionPoolSize: 3,
		TLS: TLSConfig{
			CertFile:   certFile,
			KeyFile:    keyFile,
			ServerName: "pool-cert-rotation-test",
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	requireCacheLen(t, cache, 1)

	runtime.KeepAlive(rt)

	gcCalls.reset()
	pollCacheSizeWithGC(t, cache, 0)

	err = wait.PollUntilContextTimeout(t.Context(), 10*time.Millisecond, 10*time.Second, true, func(_ context.Context) (bool, error) {
		runtime.GC()
		return runtime.NumGoroutine() <= baseline, nil
	})
	if err != nil {
		t.Errorf("goroutine leak: cert rotation goroutine was not stopped for connection pool (baseline=%d current=%d)", baseline, runtime.NumGoroutine())
	}

	if n := rotationGCCalls.count.Load(); n != 1 {
		t.Errorf("expected TransportCertRotationGCCalls=1, got %d", n)
	}
	if calls := gcCalls.reset(); len(calls) != 1 || calls[0] != "deleted" {
		t.Errorf("expected [deleted], got %v", calls)
	}
}

// TestConnectionPoolConnections verifies that a connection pool of size N
// opens N connections to the server, and that constructing the client again
// for the same config reuses them.
func TestConnectionPoolConnections(t *testing.T) {
	t.Setenv("DISABLE_HTTP2", "")

	var mu sync.Mutex
	var conns map[string]bool
	server := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.ProtoMajor != 2 {
			t.Errorf("expected HTTP/2, got %s", r.Proto)
		}
		mu.Lock()
		defer mu.Unlock()
		conns[r.RemoteAddr] = true
	}))
	server.EnableHTTP2 = true
	server.StartTLS()
	defer server.Close()

	for _, tc := range []struct {
		poolSize  int
		wantConns int
	}{
		{poolSize: 0, wantConns: 1},
		{poolSize: 1, wantConns: 1},
		{poolSize: 4, wantConns: 4},
	} {
		t.Run(fmt.Sprintf("pool size %d", tc.poolSize), func(t *testing.T) {
			mu.Lock()
			conns = map[string]bool{}
			mu.Unlock()

			cache := newTLSCache()
			config := &Config{MinConnectionPoolSize: tc.poolSize, TLS: TLSConfig{Insecure: true}}

			// Construct the client a few times, like callers that rebuild their
			// clients, and send concurrent requests with each of them.
			var rts []http.RoundTripper
			for range 3 {
				rt, err := cache.get(config)
				if err != nil {
					t.Fatal(err)
				}
				rts = append(rts, rt)

				client := &http.Client{Transport: rt}
				var wg sync.WaitGroup
				for range 32 {
					wg.Go(func() {
						resp, err := client.Get(server.URL)
						if err != nil {
							t.Error(err)
							return
						}
						_, _ = io.Copy(io.Discard, resp.Body)
						_ = resp.Body.Close()
					})
				}
				wg.Wait()
			}
			for _, rt := range rts {
				if rt != rts[0] {
					t.Error("expected the same transport for the same config")
				}
			}
			utilnet.CloseIdleConnectionsFor(rts[0])

			mu.Lock()
			defer mu.Unlock()
			if len(conns) != tc.wantConns {
				t.Errorf("expected %d connections, got %d: %v", tc.wantConns, len(conns), conns)
			}
		})
	}
}

func unwrapConnectionPool(t *testing.T, rt http.RoundTripper) *connectionPool {
	t.Helper()
	for {
		switch v := rt.(type) {
		case *connectionPool:
			return v
		case utilnet.RoundTripperWrapper:
			rt = v.WrappedRoundTripper()
		default:
			t.Fatalf("expected a connection pool, got %T", rt)
			return nil
		}
	}
}

func TestDisableCompressionHonoredWithoutTLSSettings(t *testing.T) {
	var acceptEncoding string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		acceptEncoding = r.Header.Get("Accept-Encoding")
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, "{}")
	}))
	defer server.Close()

	testCases := []struct {
		name               string
		disableCompression bool
		expectEncoding     string
	}{
		{
			name:               "compression is requested by default",
			disableCompression: false,
			expectEncoding:     "gzip",
		},
		{
			name:               "compression is not requested when it is disabled",
			disableCompression: true,
			expectEncoding:     "",
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			cache := newTLSCache()
			config := &Config{DisableCompression: tc.disableCompression}

			rt, err := cache.get(config)
			if err != nil {
				t.Fatal(err)
			}
			if tc.disableCompression && rt == http.DefaultTransport {
				t.Error("expected a dedicated transport when compression is disabled, got http.DefaultTransport")
			}

			acceptEncoding = "unset"
			resp, err := (&http.Client{Transport: rt}).Get(server.URL)
			if err != nil {
				t.Fatal(err)
			}
			_, _ = io.Copy(io.Discard, resp.Body)
			_ = resp.Body.Close()

			if acceptEncoding != tc.expectEncoding {
				t.Errorf("expected Accept-Encoding %q, got %q", tc.expectEncoding, acceptEncoding)
			}
		})
	}
}
