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

package envelope

import (
	"bytes"
	"context"
	"crypto/cipher"
	"strings"
	"testing"
	"time"

	"k8s.io/apiserver/pkg/storage/value"
	aestransformer "k8s.io/apiserver/pkg/storage/value/encrypt/aes"
	"k8s.io/apiserver/pkg/storage/value/encrypt/envelope/metrics"
	"k8s.io/component-base/metrics/legacyregistry"
	"k8s.io/component-base/metrics/testutil"
)

func TestEnvelopeDekCacheMetrics(t *testing.T) {
	metrics.ResetDekCacheForTest()
	t.Cleanup(metrics.ResetDekCacheForTest)

	envelopeService := newTestEnvelopeService()
	cbcTransformer := func(block cipher.Block) (value.Transformer, error) {
		return aestransformer.NewCBCTransformer(block), nil
	}
	transformer := NewEnvelopeTransformer(envelopeService, 4, cbcTransformer)
	currentTime := time.Unix(1700000000, 0)
	transformer.(*envelopeTransformer).nowFunc = func() time.Time {
		return currentTime
	}

	ctx := context.Background()
	dataCtx := value.DefaultContext(testContextText)
	originalText := []byte(testText)

	transformedData1, err := transformer.TransformToStorage(ctx, originalText, dataCtx)
	if err != nil {
		t.Fatalf("envelopeTransformer: error while transforming first payload to storage: %v", err)
	}

	currentTime = currentTime.Add(90 * time.Second)
	transformedData2, err := transformer.TransformToStorage(ctx, originalText, dataCtx)
	if err != nil {
		t.Fatalf("envelopeTransformer: error while transforming second payload to storage: %v", err)
	}

	currentTime = currentTime.Add(10 * time.Second)
	untransformedData1, _, err := transformer.TransformFromStorage(ctx, transformedData1, dataCtx)
	if err != nil {
		t.Fatalf("envelopeTransformer: error while transforming first payload from storage: %v", err)
	}
	if !bytes.Equal(untransformedData1, originalText) {
		t.Fatalf("unexpected first decrypted payload: got %q, want %q", untransformedData1, originalText)
	}

	currentTime = currentTime.Add(150 * time.Second)
	untransformedData2, _, err := transformer.TransformFromStorage(ctx, transformedData2, dataCtx)
	if err != nil {
		t.Fatalf("envelopeTransformer: error while transforming second payload from storage: %v", err)
	}
	if !bytes.Equal(untransformedData2, originalText) {
		t.Fatalf("unexpected second decrypted payload: got %q, want %q", untransformedData2, originalText)
	}

	want := `
		# HELP apiserver_envelope_encryption_dek_cache_fill_percent [BETA] Percent of the cache slots currently occupied by cached DEKs.
		# TYPE apiserver_envelope_encryption_dek_cache_fill_percent gauge
		apiserver_envelope_encryption_dek_cache_fill_percent 0.5
		# HELP apiserver_envelope_encryption_dek_cache_inter_arrival_time_seconds [BETA] Time (in seconds) of inter arrival of transformation requests.
		# TYPE apiserver_envelope_encryption_dek_cache_inter_arrival_time_seconds histogram
		apiserver_envelope_encryption_dek_cache_inter_arrival_time_seconds_bucket{transformation_type="from_storage",le="60"} 1
		apiserver_envelope_encryption_dek_cache_inter_arrival_time_seconds_bucket{transformation_type="from_storage",le="120"} 1
		apiserver_envelope_encryption_dek_cache_inter_arrival_time_seconds_bucket{transformation_type="from_storage",le="240"} 2
		apiserver_envelope_encryption_dek_cache_inter_arrival_time_seconds_bucket{transformation_type="from_storage",le="480"} 2
		apiserver_envelope_encryption_dek_cache_inter_arrival_time_seconds_bucket{transformation_type="from_storage",le="960"} 2
		apiserver_envelope_encryption_dek_cache_inter_arrival_time_seconds_bucket{transformation_type="from_storage",le="1920"} 2
		apiserver_envelope_encryption_dek_cache_inter_arrival_time_seconds_bucket{transformation_type="from_storage",le="3840"} 2
		apiserver_envelope_encryption_dek_cache_inter_arrival_time_seconds_bucket{transformation_type="from_storage",le="7680"} 2
		apiserver_envelope_encryption_dek_cache_inter_arrival_time_seconds_bucket{transformation_type="from_storage",le="15360"} 2
		apiserver_envelope_encryption_dek_cache_inter_arrival_time_seconds_bucket{transformation_type="from_storage",le="30720"} 2
		apiserver_envelope_encryption_dek_cache_inter_arrival_time_seconds_bucket{transformation_type="from_storage",le="+Inf"} 2
		apiserver_envelope_encryption_dek_cache_inter_arrival_time_seconds_sum{transformation_type="from_storage"} 150
		apiserver_envelope_encryption_dek_cache_inter_arrival_time_seconds_count{transformation_type="from_storage"} 2
		apiserver_envelope_encryption_dek_cache_inter_arrival_time_seconds_bucket{transformation_type="to_storage",le="60"} 1
		apiserver_envelope_encryption_dek_cache_inter_arrival_time_seconds_bucket{transformation_type="to_storage",le="120"} 2
		apiserver_envelope_encryption_dek_cache_inter_arrival_time_seconds_bucket{transformation_type="to_storage",le="240"} 2
		apiserver_envelope_encryption_dek_cache_inter_arrival_time_seconds_bucket{transformation_type="to_storage",le="480"} 2
		apiserver_envelope_encryption_dek_cache_inter_arrival_time_seconds_bucket{transformation_type="to_storage",le="960"} 2
		apiserver_envelope_encryption_dek_cache_inter_arrival_time_seconds_bucket{transformation_type="to_storage",le="1920"} 2
		apiserver_envelope_encryption_dek_cache_inter_arrival_time_seconds_bucket{transformation_type="to_storage",le="3840"} 2
		apiserver_envelope_encryption_dek_cache_inter_arrival_time_seconds_bucket{transformation_type="to_storage",le="7680"} 2
		apiserver_envelope_encryption_dek_cache_inter_arrival_time_seconds_bucket{transformation_type="to_storage",le="15360"} 2
		apiserver_envelope_encryption_dek_cache_inter_arrival_time_seconds_bucket{transformation_type="to_storage",le="30720"} 2
		apiserver_envelope_encryption_dek_cache_inter_arrival_time_seconds_bucket{transformation_type="to_storage",le="+Inf"} 2
		apiserver_envelope_encryption_dek_cache_inter_arrival_time_seconds_sum{transformation_type="to_storage"} 90
		apiserver_envelope_encryption_dek_cache_inter_arrival_time_seconds_count{transformation_type="to_storage"} 2
	`
	if err := testutil.GatherAndCompare(
		legacyregistry.DefaultGatherer,
		strings.NewReader(want),
		"apiserver_envelope_encryption_dek_cache_fill_percent",
		"apiserver_envelope_encryption_dek_cache_inter_arrival_time_seconds",
	); err != nil {
		t.Fatal(err)
	}
}
