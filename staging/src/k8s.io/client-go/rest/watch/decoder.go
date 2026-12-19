/*
Copyright 2014 The Kubernetes Authors.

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

package watch

import (
	"bytes"
	"fmt"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/serializer/streaming"
	"k8s.io/apimachinery/pkg/watch"
)

// Decoder implements the watch.Decoder interface for io.ReadClosers that
// have contents which consist of a series of watchEvent objects encoded
// with the given streaming decoder. The internal objects will be then
// decoded by the embedded decoder.
type Decoder struct {
	decoder         streaming.Decoder
	embeddedDecoder runtime.Decoder
}

// NewDecoder creates an Decoder for the given writer and codec.
func NewDecoder(decoder streaming.Decoder, embeddedDecoder runtime.Decoder) *Decoder {
	return &Decoder{
		decoder:         decoder,
		embeddedDecoder: embeddedDecoder,
	}
}

// Decode blocks until it can return the next object in the reader. Returns an error
// if the reader is closed or an object can't be decoded.
func (d *Decoder) Decode() (watch.EventType, runtime.Object, error) {
	got, err := readEventZeroCopy(d.decoder)
	if err != nil {
		return "", nil, err
	}

	obj, err := decodeEventObject(d.embeddedDecoder, got.Object.Raw)
	if err != nil {
		return "", nil, fmt.Errorf("unable to decode watch event: %v", err)
	}
	return watch.EventType(got.Type), obj, nil
}

// decodeEventObject decodes raw, which may alias a reusable frame buffer, into an object that
// does not retain raw. Decoders that return *runtime.Unknown keep a reference to the input bytes,
// so those bytes are cloned defensively.
func decodeEventObject(decoder runtime.Decoder, raw []byte) (runtime.Object, error) {
	obj, err := runtime.Decode(decoder, raw)
	if err != nil {
		return nil, err
	}
	if u, ok := obj.(*runtime.Unknown); ok && u.Raw != nil {
		u.Raw = bytes.Clone(u.Raw)
	}
	return obj, nil
}

// Close closes the underlying r.
func (d *Decoder) Close() {
	d.decoder.Close()
}

func readEvent(decoder streaming.Decoder) (metav1.WatchEvent, error) {
	var got metav1.WatchEvent
	res, _, err := decoder.Decode(nil, &got)
	if err != nil {
		return metav1.WatchEvent{}, err
	}
	if res != &got {
		return metav1.WatchEvent{}, fmt.Errorf("unable to decode to metav1.WatchEvent")
	}
	return validateEvent(got)
}

// readEventZeroCopy reads the next event, allowing got.Object.Raw to alias the stream decoder's
// frame buffer when supported. The returned raw bytes are only valid until the next read from
// decoder, so callers must fully decode them before reading again.
func readEventZeroCopy(decoder streaming.Decoder) (metav1.WatchEvent, error) {
	zc, ok := decoder.(streaming.ZeroCopyStreamDecoder)
	if !ok {
		return readEvent(decoder)
	}
	var got metav1.WatchEvent
	res, _, err := zc.DecodeZeroCopy(nil, &got)
	if err != nil {
		return metav1.WatchEvent{}, err
	}
	if res != &got {
		return metav1.WatchEvent{}, fmt.Errorf("unable to decode to metav1.WatchEvent")
	}
	return validateEvent(got)
}

func validateEvent(got metav1.WatchEvent) (metav1.WatchEvent, error) {
	switch got.Type {
	case string(watch.Added), string(watch.Modified), string(watch.Deleted), string(watch.Error), string(watch.Bookmark):
	default:
		return metav1.WatchEvent{}, fmt.Errorf("got invalid watch event type: %v", got.Type)
	}
	return got, nil
}
