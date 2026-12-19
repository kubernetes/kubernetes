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
	"fmt"
	"io"
	"sync"
	"sync/atomic"

	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/serializer/streaming"
	utilruntime "k8s.io/apimachinery/pkg/util/runtime"
	"k8s.io/apimachinery/pkg/watch"
)

type rawWatchEventResult struct {
	event *metav1.WatchEvent
	err   error
	// preDecoded is set for bookmark events, which are decoded by the reader goroutine to
	// detect the end of the initial events stream.
	preDecoded *decodedWatchEventResult
}

type decodedWatchEventResult struct {
	event *watch.Event
	err   error
}

const (
	defaultDecodedResultQueueSize = 100
	defaultRawResultQueueSize     = 100
	defaultDecodingConcurrency    = 10
)

// ConcurrentWatchEventDecoder decodes watch events concurrently while
// returning them in the order they were read.
//
// Concurrent decoding is only beneficial for the burst of initial events delivered by a
// WatchList request. Once the bookmark annotated with metav1.InitialEventsAnnotationKey
// is read, the reader stops, the decoding pipeline drains and exits, and subsequent
// events are decoded synchronously on the caller's goroutine.
type ConcurrentWatchEventDecoder struct {
	eventDecoder     *bufferedWatchEventDecoder
	objectDecoder    runtime.Decoder
	pendingResultsCh chan chan *decodedWatchEventResult
	decodedResultsCh chan *decodedWatchEventResult
	doneCh           chan struct{}
	closeOnce        sync.Once
	waitGroup        sync.WaitGroup

	// syncMode is only accessed by the Decode caller.
	syncMode bool
}

func NewConcurrentWatchEventDecoder(streamDecoder streaming.Decoder, objectDecoder runtime.Decoder) *ConcurrentWatchEventDecoder {
	return newConcurrentWatchEventDecoder(streamDecoder, objectDecoder, defaultRawResultQueueSize, defaultDecodedResultQueueSize, defaultDecodingConcurrency)
}

func newConcurrentWatchEventDecoder(streamDecoder streaming.Decoder, objectDecoder runtime.Decoder, rawResultQueueSize, decodedResultQueueSize, decodingConcurrency int) *ConcurrentWatchEventDecoder {
	d := &ConcurrentWatchEventDecoder{
		eventDecoder: &bufferedWatchEventDecoder{
			streamDecoder: streamDecoder,
			objectDecoder: objectDecoder,
			rawResultsCh:  make(chan rawWatchEventResult, rawResultQueueSize),
			doneCh:        make(chan struct{}),
		},
		objectDecoder:    objectDecoder,
		decodedResultsCh: make(chan *decodedWatchEventResult, decodedResultQueueSize),
		pendingResultsCh: make(chan chan *decodedWatchEventResult, decodingConcurrency-1),
		doneCh:           make(chan struct{}),
	}
	d.waitGroup.Add(3)
	go func() {
		defer utilruntime.HandleCrash()
		defer d.waitGroup.Done()
		d.eventDecoder.read()
	}()
	go func() {
		defer utilruntime.HandleCrash()
		defer d.waitGroup.Done()
		d.scheduleDecoding()
	}()
	go func() {
		defer utilruntime.HandleCrash()
		defer d.waitGroup.Done()
		d.collectResults()
	}()
	return d
}

func (d *ConcurrentWatchEventDecoder) Decode() (watch.EventType, runtime.Object, error) {
	if d.syncMode {
		return d.decodeSync()
	}
	select {
	case <-d.doneCh:
		return "", nil, io.EOF
	case result, ok := <-d.decodedResultsCh:
		if !ok {
			if !d.eventDecoder.handedOff.Load() {
				return "", nil, io.EOF
			}
			// The reader stopped after the initial-events-end bookmark. Wait for the
			// pipeline goroutines to exit before taking ownership of the stream.
			d.waitGroup.Wait()
			d.syncMode = true
			return d.decodeSync()
		}
		if result.err != nil {
			return "", nil, result.err
		}
		return result.event.Type, result.event.Object, nil
	}
}

// decodeSync reads and decodes the next event on the caller's goroutine. The raw object bytes
// may alias the stream decoder's frame buffer; they are fully decoded before returning.
func (d *ConcurrentWatchEventDecoder) decodeSync() (watch.EventType, runtime.Object, error) {
	select {
	case <-d.doneCh:
		return "", nil, io.EOF
	default:
	}
	got, err := readEventZeroCopy(d.eventDecoder.streamDecoder)
	if err != nil {
		select {
		case <-d.doneCh:
			return "", nil, io.EOF
		default:
		}
		return "", nil, err
	}
	obj, err := decodeEventObject(d.objectDecoder, got.Object.Raw)
	if err != nil {
		return "", nil, fmt.Errorf("unable to decode watch event: %w", err)
	}
	return watch.EventType(got.Type), obj, nil
}

func (d *ConcurrentWatchEventDecoder) Close() {
	d.closeOnce.Do(func() {
		close(d.doneCh)
		d.eventDecoder.close()
	})
	d.waitGroup.Wait()
}

func (d *ConcurrentWatchEventDecoder) collectResults() {
	defer close(d.decodedResultsCh)
	var resultCh chan *decodedWatchEventResult
	var ok bool

	for {
		select {
		case <-d.doneCh:
			return
		case resultCh, ok = <-d.pendingResultsCh:
			if !ok {
				return
			}
		}
		result := <-resultCh
		select {
		case <-d.doneCh:
			return
		case d.decodedResultsCh <- result:
		}
	}
}

func (d *ConcurrentWatchEventDecoder) scheduleDecoding() {
	defer close(d.pendingResultsCh)
	var eventResult rawWatchEventResult
	var ok bool

	for {
		select {
		case <-d.doneCh:
			return
		case eventResult, ok = <-d.eventDecoder.rawResultsCh:
			if !ok {
				return
			}
		}
		resultCh := make(chan *decodedWatchEventResult, 1)
		select {
		case <-d.doneCh:
			return
		case d.pendingResultsCh <- resultCh:
		}
		d.waitGroup.Add(1)
		go func(eventResult rawWatchEventResult) {
			defer d.waitGroup.Done()
			defer utilruntime.HandleCrash(func(r interface{}) {
				resultCh <- &decodedWatchEventResult{
					err: fmt.Errorf("panic decoding watch event object: %v", r),
				}
			})
			resultCh <- d.decodeEvent(eventResult)
		}(eventResult)
	}
}

func (d *ConcurrentWatchEventDecoder) decodeEvent(eventResult rawWatchEventResult) *decodedWatchEventResult {
	if eventResult.preDecoded != nil {
		return eventResult.preDecoded
	}
	if eventResult.err != nil {
		return &decodedWatchEventResult{err: eventResult.err}
	}
	obj, err := runtime.Decode(d.objectDecoder, eventResult.event.Object.Raw)
	if err != nil {
		return &decodedWatchEventResult{err: fmt.Errorf("unable to decode watch event: %w", err)}
	}
	return &decodedWatchEventResult{
		event: &watch.Event{Type: watch.EventType(eventResult.event.Type), Object: obj},
	}
}

type bufferedWatchEventDecoder struct {
	streamDecoder streaming.Decoder
	objectDecoder runtime.Decoder
	rawResultsCh  chan rawWatchEventResult
	doneCh        chan struct{}
	// handedOff is set when read() stops after delivering the initial-events-end bookmark,
	// leaving the stream open for synchronous decoding.
	handedOff atomic.Bool
}

func (d *bufferedWatchEventDecoder) close() {
	close(d.doneCh)
	if err := d.streamDecoder.Close(); err != nil {
		utilruntime.HandleError(fmt.Errorf("close watch event decoder: %w", err))
	}
}

func (d *bufferedWatchEventDecoder) read() {
	defer close(d.rawResultsCh)
	for {
		select {
		case <-d.doneCh:
			return
		default:
		}

		got, err := readEvent(d.streamDecoder)
		result := rawWatchEventResult{event: &got, err: err}
		initialEventsEnd := false
		if err == nil && got.Type == string(watch.Bookmark) {
			result.preDecoded = d.decodeBookmark(&got)
			if result.preDecoded.err == nil && isInitialEventsEndBookmark(result.preDecoded.event.Object) {
				initialEventsEnd = true
			}
		}
		if initialEventsEnd {
			// Mark the handoff before publishing the final result so the consumer observes it
			// once the pipeline drains and decodedResultsCh is closed.
			d.handedOff.Store(true)
		}
		select {
		case <-d.doneCh:
			return
		case d.rawResultsCh <- result:
		}
		if initialEventsEnd {
			return
		}
	}
}

// decodeBookmark decodes a bookmark event object on the reader goroutine. Bookmarks are rare and
// small, and decoding them here allows the reader to detect the end of the initial events.
func (d *bufferedWatchEventDecoder) decodeBookmark(got *metav1.WatchEvent) (result *decodedWatchEventResult) {
	defer func() {
		if r := recover(); r != nil {
			result = &decodedWatchEventResult{err: fmt.Errorf("panic decoding watch event object: %v", r)}
		}
	}()
	obj, err := runtime.Decode(d.objectDecoder, got.Object.Raw)
	if err != nil {
		return &decodedWatchEventResult{err: fmt.Errorf("unable to decode watch event: %w", err)}
	}
	return &decodedWatchEventResult{event: &watch.Event{Type: watch.EventType(got.Type), Object: obj}}
}

func isInitialEventsEndBookmark(obj runtime.Object) bool {
	if obj == nil {
		return false
	}
	accessor, err := meta.Accessor(obj)
	if err != nil {
		return false
	}
	return accessor.GetAnnotations()[metav1.InitialEventsAnnotationKey] == "true"
}
