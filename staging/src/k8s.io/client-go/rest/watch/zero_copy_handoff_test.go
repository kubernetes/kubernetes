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

package watch

import (
	"bytes"
	"io"
	"strings"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/require"
	v1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/serializer/streaming"
	"k8s.io/apimachinery/pkg/util/framer"
	"k8s.io/apimachinery/pkg/watch"
)

func initialEventsEndBookmarkJSON(rv string) string {
	return `{"apiVersion":"v1","kind":"Pod","metadata":{"name":"` + rv + `","resourceVersion":"` + rv + `","annotations":{"k8s.io/initial-events-end":"true"}}}`
}

func TestConcurrentWatchEventDecoderInitialEventsEndHandoff(t *testing.T) {
	input := strings.Join([]string{
		watchEventJSON(watch.Added, podJSON("1")),
		watchEventJSON(watch.Bookmark, podJSON("2")),
		watchEventJSON(watch.Bookmark, initialEventsEndBookmarkJSON("3")),
		watchEventJSON(watch.Modified, podJSON("4")),
		watchEventJSON(watch.Deleted, podJSON("4")),
	}, "")
	stream := streaming.NewDecoder(framer.NewJSONFramedReader(io.NopCloser(strings.NewReader(input))), getDecoder())
	decoder := newConcurrentWatchEventDecoder(stream, getDecoder(), 1, 1, 2)
	t.Cleanup(decoder.Close)

	bookmarkEnd := watch.Event{
		Type: watch.Bookmark,
		Object: &v1.Pod{ObjectMeta: metav1.ObjectMeta{
			Name:            "3",
			ResourceVersion: "3",
			Annotations:     map[string]string{metav1.InitialEventsAnnotationKey: "true"},
		}},
	}
	want := []watch.Event{
		podEvent(watch.Added, "1"),
		podEvent(watch.Bookmark, "2"),
		bookmarkEnd,
		podEvent(watch.Modified, "4"),
		podEvent(watch.Deleted, "4"),
	}
	for i, w := range want {
		eventType, object, err := decoder.Decode()
		require.NoError(t, err, "event %d", i)
		require.Equal(t, w, watch.Event{Type: eventType, Object: object}, "event %d", i)
		if i < 3 {
			require.False(t, decoder.syncMode, "decoder should still be concurrent before handoff (event %d)", i)
		} else {
			require.True(t, decoder.syncMode, "decoder should be synchronous after handoff (event %d)", i)
		}
	}
	require.True(t, decoder.eventDecoder.handedOff.Load())

	// The pipeline channels are closed once the reader hands off the stream.
	_, ok := <-decoder.decodedResultsCh
	require.False(t, ok)

	_, _, err := decoder.Decode()
	require.ErrorIs(t, err, io.EOF)
}

func TestConcurrentWatchEventDecoderOrdinaryBookmarkNoHandoff(t *testing.T) {
	input := watchEventJSON(watch.Bookmark, podJSON("1")) + watchEventJSON(watch.Added, podJSON("2"))
	stream := streaming.NewDecoder(framer.NewJSONFramedReader(io.NopCloser(strings.NewReader(input))), getDecoder())
	decoder := newConcurrentWatchEventDecoder(stream, getDecoder(), 1, 1, 2)
	t.Cleanup(decoder.Close)

	for _, w := range []watch.Event{podEvent(watch.Bookmark, "1"), podEvent(watch.Added, "2")} {
		eventType, object, err := decoder.Decode()
		require.NoError(t, err)
		require.Equal(t, w, watch.Event{Type: eventType, Object: object})
	}
	_, _, err := decoder.Decode()
	require.ErrorIs(t, err, io.EOF)
	require.False(t, decoder.eventDecoder.handedOff.Load())
	require.False(t, decoder.syncMode)
}

func TestDecoderProtobufZeroCopy(t *testing.T) {
	ev := metav1.WatchEvent{Type: string(watch.Added), Object: runtime.RawExtension{Raw: []byte("object-bytes")}}
	data, err := ev.Marshal()
	require.NoError(t, err)

	var copied metav1.WatchEvent
	require.NoError(t, copied.Unmarshal(data))

	var got metav1.WatchEvent
	require.NoError(t, got.UnmarshalRawZeroCopy(data))
	require.Equal(t, copied, got)

	// Raw must alias the input buffer rather than being copied.
	start := uintptr(unsafe.Pointer(&data[0]))
	end := start + uintptr(len(data))
	rawPtr := uintptr(unsafe.Pointer(&got.Object.Raw[0]))
	require.True(t, rawPtr >= start && rawPtr < end, "expected Object.Raw to alias the input buffer")
	require.Equal(t, len(got.Object.Raw), cap(got.Object.Raw), "expected a capacity-limited subslice")
}

func TestDecodeEventObjectClonesUnknown(t *testing.T) {
	input := []byte("raw-unknown-bytes")
	aliasingDecoder := objectDecoderFunc(func(data []byte) (runtime.Object, error) {
		return &runtime.Unknown{Raw: data}, nil
	})
	obj, err := decodeEventObject(aliasingDecoder, input)
	require.NoError(t, err)
	for i := range input {
		input[i] = 'x'
	}
	unk, ok := obj.(*runtime.Unknown)
	require.True(t, ok)
	require.True(t, bytes.Equal([]byte("raw-unknown-bytes"), unk.Raw))
}
