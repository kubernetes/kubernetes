/*
Copyright 2017 The Kubernetes Authors.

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

package logs

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"time"

	"github.com/fsnotify/fsnotify"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	internalapi "k8s.io/cri-api/pkg/apis"
	runtimeapi "k8s.io/cri-api/pkg/apis/runtime/v1"
	"k8s.io/klog/v2"

	remote "k8s.io/cri-client/pkg"
)

// Notice that the current CRI logs implementation doesn't handle
// log rotation.
// * It will not retrieve logs in rotated log file.
// * If log rotation happens when following the log:
//   * If the rotation is using create mode, we'll still follow the old file.
//   * If the rotation is using copytruncate, we'll be reading at the original position and get nothing.

const (
	// RFC3339NanoFixed is the fixed width version of time.RFC3339Nano.
	RFC3339NanoFixed = "2006-01-02T15:04:05.000000000Z07:00"
	// RFC3339NanoLenient is the variable width RFC3339 time format for lenient parsing of strings into timestamps.
	RFC3339NanoLenient = "2006-01-02T15:04:05.999999999Z07:00"

	// timeFormatOut is the format for writing timestamps to output.
	timeFormatOut = RFC3339NanoFixed
	// timeFormatIn is the format for parsing timestamps from other logs.
	timeFormatIn = RFC3339NanoLenient

	// logForceCheckPeriod is the period to check for a new read
	logForceCheckPeriod = 1 * time.Second

	// maxPartialLineSize caps the bytes buffered per stream to join a
	// line split across records; beyond it the line is emitted in chunks
	// and is no longer isolated from the other stream.
	// shortcut: 256KB, raise if legitimate log lines this long appear.
	maxPartialLineSize = 256 * 1024

	// maxPartialLineAge is how long a fragment of an unfinished line may
	// stay buffered while following before it is emitted, so a line the
	// container never finishes does not withhold output.
	maxPartialLineAge = 4 * time.Second
)

var (
	// eol is the end-of-line sign in the log.
	eol = []byte{'\n'}
	// delimiter is the delimiter for timestamp and stream type in log line.
	delimiter = []byte{' '}
	// tagDelimiter is the delimiter for log tags.
	tagDelimiter = []byte(runtimeapi.LogTagDelimiter)
)

// logMessage is the CRI internal log type.
type logMessage struct {
	timestamp time.Time
	stream    runtimeapi.LogStreamType
	log       []byte
}

// reset resets the log to nil.
func (l *logMessage) reset() {
	l.timestamp = time.Time{}
	l.stream = ""
	l.log = nil
}

// LogOptions is the CRI internal type of all log options.
type LogOptions struct {
	// TailLines is the number of lines to show from the end of the logs.
	// If it is nil, it means all log lines will be shown.
	// If it is 0, no log lines will be shown.
	// This corresponds to the TailLines field in v1.PodLogOptions.
	TailLines *int64
	// LimitBytes is the maximum number of bytes to read from the logs.
	// If it is nil, it means all bytes will be read.
	// If it is 0, no bytes will be read.
	// This corresponds to the LimitBytes field in v1.PodLogOptions.
	LimitBytes *int64
	// Since is the absolute time from which to show logs.
	// Only logs with a timestamp after this time will be returned.
	// This can be derived from either SinceSeconds or SinceTime in v1.PodLogOptions.
	Since time.Time
	// Follow indicates whether the logs should be followed.
	// If true, the read will continue until the container is stopped or the context is cancelled.
	// This corresponds to the Follow field in v1.PodLogOptions.
	Follow bool
	// Timestamp indicates whether to include timestamps in the log output.
	// If true, each log line will be prefixed with its RFC3339 timestamp.
	// This corresponds to the Timestamps field in v1.PodLogOptions.
	Timestamp bool
}

// parseFunc is a function parsing one log line to the internal log type.
// Notice that the caller must make sure logMessage is not nil.
type parseFunc func([]byte, *logMessage) error

var parseFuncs = []parseFunc{
	parseCRILog,        // CRI log format parse function
	parseDockerJSONLog, // Docker JSON log format parse function
}

// parseCRILog parses logs in CRI log format. CRI Log format example:
//
//	2016-10-06T00:17:09.669794202Z stdout P log content 1
//	2016-10-06T00:17:09.669794203Z stderr F log content 2
func parseCRILog(log []byte, msg *logMessage) error {
	var err error
	// Parse timestamp
	idx := bytes.Index(log, delimiter)
	if idx < 0 {
		return fmt.Errorf("timestamp is not found")
	}
	msg.timestamp, err = time.Parse(timeFormatIn, string(log[:idx]))
	if err != nil {
		return fmt.Errorf("unexpected timestamp format %q: %v", timeFormatIn, err)
	}

	// Parse stream type
	log = log[idx+1:]
	idx = bytes.Index(log, delimiter)
	if idx < 0 {
		return fmt.Errorf("stream type is not found")
	}
	msg.stream = runtimeapi.LogStreamType(log[:idx])
	if msg.stream != runtimeapi.Stdout && msg.stream != runtimeapi.Stderr {
		return fmt.Errorf("unexpected stream type %q", msg.stream)
	}

	// Parse log tag
	log = log[idx+1:]
	idx = bytes.Index(log, delimiter)
	if idx < 0 {
		return fmt.Errorf("log tag is not found")
	}
	// Keep this forward compatible.
	tags := bytes.Split(log[:idx], tagDelimiter)
	partial := runtimeapi.LogTag(tags[0]) == runtimeapi.LogTagPartial
	// Trim the tailing new line if this is a partial line.
	if partial && len(log) > 0 && log[len(log)-1] == '\n' {
		log = log[:len(log)-1]
	}

	// Get log content
	msg.log = log[idx+1:]

	return nil
}

// jsonLog is a log message, typically a single entry from a given log stream.
// since the data structure is originally from docker, we should be careful to
// with any changes to jsonLog
type jsonLog struct {
	// Log is the log message
	Log string `json:"log,omitempty"`
	// Stream is the log source
	Stream string `json:"stream,omitempty"`
	// Created is the created timestamp of log
	Created time.Time `json:"time"`
}

// parseDockerJSONLog parses logs in Docker JSON log format. Docker JSON log format
// example:
//
//	{"log":"content 1","stream":"stdout","time":"2016-10-20T18:39:20.57606443Z"}
//	{"log":"content 2","stream":"stderr","time":"2016-10-20T18:39:20.57606444Z"}
func parseDockerJSONLog(log []byte, msg *logMessage) error {
	var l = &jsonLog{}

	// TODO: JSON decoding is fairly expensive, we should evaluate this.
	if err := json.Unmarshal(log, l); err != nil {
		return fmt.Errorf("failed with %v to unmarshal log %q", err, l)
	}
	msg.timestamp = l.Created
	msg.stream = runtimeapi.LogStreamType(l.Stream)
	msg.log = []byte(l.Log)
	return nil
}

// getParseFunc returns proper parse function based on the sample log line passed in.
func getParseFunc(log []byte) (parseFunc, error) {
	for _, p := range parseFuncs {
		if err := p(log, &logMessage{}); err == nil {
			return p, nil
		}
	}
	return nil, fmt.Errorf("unsupported log format: %q", log)
}

// partialLine is a fragment of a line split across several log records,
// buffered per stream until the line completes, hits the size cap, or
// expires.
type partialLine struct {
	msg       logMessage
	expiresAt time.Time
}

// logWriter controls the writing into the stream based on the log options.
type logWriter struct {
	stdout io.Writer
	stderr io.Writer
	opts   *LogOptions
	remain int64
	// partials buffers the fragments of lines split across several log
	// records, per stream, so that a record from the other stream is not
	// written into the middle of such a line.
	partials map[runtimeapi.LogStreamType]*partialLine
}

// errMaximumWrite is returned when all bytes have been written.
var errMaximumWrite = errors.New("maximum write")

// errShortWrite is returned when the message is not fully written.
var errShortWrite = errors.New("short write")

func newLogWriter(stdout io.Writer, stderr io.Writer, opts *LogOptions) *logWriter {
	w := &logWriter{
		stdout:   stdout,
		stderr:   stderr,
		opts:     opts,
		remain:   math.MaxInt64, // initialize it as infinity
		partials: map[runtimeapi.LogStreamType]*partialLine{},
	}
	if opts.LimitBytes != nil {
		w.remain = *opts.LimitBytes
	}
	return w
}

// streamFor returns the writer for the given stream type.
func (w *logWriter) streamFor(streamType runtimeapi.LogStreamType) (io.Writer, error) {
	switch streamType {
	case runtimeapi.Stdout:
		return w.stdout, nil
	case runtimeapi.Stderr:
		return w.stderr, nil
	default:
		return nil, fmt.Errorf("unexpected stream type %q", streamType)
	}
}

// write writes a log message into stdout or stderr.
// A record whose content does not end with a newline is a fragment of a
// line split across records (CRI P tag, or a runtime log buffer boundary);
// fragments are buffered per stream until the terminating record arrives,
// or until maxPartialLineSize bytes are buffered. The read loop flushes
// fragments held longer than maxPartialLineAge.
func (w *logWriter) write(msg *logMessage) error {
	if msg.timestamp.Before(w.opts.Since) {
		// Skip the line because it's older than since
		return nil
	}
	stream, err := w.streamFor(msg.stream)
	if err != nil {
		return err
	}
	// Since v1.32, either w.stdout or w.stderr may be nil if the stream is not requested.
	// In such case, we should neither count the bytes nor write to the stream.
	if stream == nil {
		return nil
	}
	complete := len(msg.log) > 0 && msg.log[len(msg.log)-1] == eol[0]
	if pending := w.partials[msg.stream]; pending != nil {
		pending.msg.log = append(pending.msg.log, msg.log...)
		msg = &pending.msg
		if !complete && len(msg.log) < maxPartialLineSize {
			return nil
		}
		delete(w.partials, msg.stream)
	} else if !complete {
		// Copy the fragment: msg.log may alias the log reader's buffer,
		// which is reused for the next record.
		w.partials[msg.stream] = &partialLine{
			msg: logMessage{
				timestamp: msg.timestamp,
				stream:    msg.stream,
				log:       bytes.Clone(msg.log),
			},
			expiresAt: time.Now().Add(maxPartialLineAge),
		}
		return nil
	}
	return w.emit(msg, stream)
}

// emit writes one complete log line to its stream.
func (w *logWriter) emit(msg *logMessage, stream io.Writer) error {
	line := msg.log
	if w.opts.Timestamp {
		prefix := append([]byte(msg.timestamp.Format(timeFormatOut)), delimiter[0])
		line = append(prefix, line...)
	}
	// If the line is longer than the remaining bytes, cut it.
	if int64(len(line)) > w.remain {
		line = line[:w.remain]
	}
	n, err := stream.Write(line)
	w.remain -= int64(n)
	if err != nil {
		return err
	}
	// If the line has not been fully written, return errShortWrite
	if n < len(line) {
		return errShortWrite
	}
	// If there are no more bytes left, return errMaximumWrite
	if w.remain <= 0 {
		return errMaximumWrite
	}
	return nil
}

// flush writes buffered line fragments that never saw a terminating
// record, so they are not lost when reading ends.
func (w *logWriter) flush() error {
	for _, streamType := range []runtimeapi.LogStreamType{runtimeapi.Stdout, runtimeapi.Stderr} {
		pending := w.partials[streamType]
		if pending == nil {
			continue
		}
		if err := w.emitPartial(streamType, pending); err != nil {
			return err
		}
	}
	return nil
}

// flushStale emits buffered line fragments held past their deadline, so
// a line the container never finishes does not withhold output while
// following.
func (w *logWriter) flushStale() error {
	if len(w.partials) == 0 {
		return nil
	}
	now := time.Now()
	for _, streamType := range []runtimeapi.LogStreamType{runtimeapi.Stdout, runtimeapi.Stderr} {
		pending := w.partials[streamType]
		if pending == nil || now.Before(pending.expiresAt) {
			continue
		}
		if err := w.emitPartial(streamType, pending); err != nil {
			return err
		}
	}
	return nil
}

// emitPartial emits one buffered fragment and stops buffering it. The
// remainder of its line, if any, is buffered anew. Hitting the byte
// limit is not an error.
func (w *logWriter) emitPartial(streamType runtimeapi.LogStreamType, pending *partialLine) error {
	delete(w.partials, streamType)
	stream, err := w.streamFor(streamType)
	if err != nil {
		return err
	}
	if err := w.emit(&pending.msg, stream); err != nil && !errors.Is(err, errMaximumWrite) {
		return err
	}
	return nil
}

// ReadLogs read the container log and redirect into stdout and stderr.
// Note that containerID is only needed when following the log, or else
// just pass in empty string "".
func ReadLogs(ctx context.Context, path, containerID string, opts *LogOptions, runtimeService internalapi.RuntimeService, stdout, stderr io.Writer) error {
	// fsnotify has different behavior for symlinks in different platform,
	// for example it follows symlink on Linux, but not on Windows,
	// so we explicitly resolve symlinks before reading the logs.
	// There shouldn't be a security issue because the container log
	// path is owned by kubelet and the container runtime.
	// On Windows, resolution is best-effort because filepath.EvalSymlinks
	// cannot traverse volume-mount points (e.g. when the log root C:\var is a
	// mount point onto a secondary disk), so the log file may be accessible
	// even if it cannot be resolved.
	evaluated, err := evalSymlinks(path)
	if err != nil {
		return fmt.Errorf("failed to resolve log path %q: %w", path, err)
	}
	path = evaluated
	f, err := openFileShareDelete(path)
	if err != nil {
		return fmt.Errorf("failed to open log file %q: %v", path, err)
	}
	defer f.Close()

	// Search start point based on tail line.
	var tail int64 = -1
	if opts.TailLines != nil {
		tail = *opts.TailLines
	}
	start, err := findTailLineStartIndex(f, tail)
	if err != nil {
		return fmt.Errorf("failed to tail %d lines of log file %q: %w", tail, path, err)
	}
	if _, err := f.Seek(start, io.SeekStart); err != nil {
		return fmt.Errorf("failed to seek %d in log file %q: %w", start, path, err)
	}

	limitedMode := (opts.TailLines != nil) && (!opts.Follow)
	limitedNum := tail
	// Start parsing the logs.
	r := bufio.NewReader(f)
	// Do not create watcher here because it is not needed if `Follow` is false.
	var watcher *fsnotify.Watcher
	var parse parseFunc
	var stop bool
	found := true
	writer := newLogWriter(stdout, stderr, opts)
	msg := &logMessage{}
	baseName := filepath.Base(path)
	dir := filepath.Dir(path)
	logger := klog.FromContext(ctx)

	for {
		if stop || (limitedMode && limitedNum == 0) {
			logger.V(2).Info("Finished parsing log file", "path", path)
			return writer.flush()
		}
		if opts.Follow {
			// Flush fragments held past their deadline so a line the
			// container never finishes does not withhold output.
			if err := writer.flushStale(); err != nil {
				return err
			}
		}
		l, err := r.ReadBytes(eol[0])
		if err != nil {
			if err != io.EOF { // This is an real error
				return fmt.Errorf("failed to read log file %q: %v", path, err)
			}
			if opts.Follow {
				// The container is not running, we got to the end of the log.
				if !found {
					return writer.flush()
				}
				// Reset seek so that if this is an incomplete line,
				// it will be read again.
				if _, err := f.Seek(-int64(len(l)), io.SeekCurrent); err != nil {
					return fmt.Errorf("failed to reset seek in log file %q: %v", path, err)
				}
				if watcher == nil {
					// Initialize the watcher if it has not been initialized yet.
					if watcher, err = fsnotify.NewWatcher(); err != nil {
						return fmt.Errorf("failed to create fsnotify watcher: %v", err)
					}
					defer watcher.Close()
					if err := watcher.Add(dir); err != nil {
						return fmt.Errorf("failed to watch directory %q: %w", dir, err)
					}
					// If we just created the watcher, try again to read as we might have missed
					// the event.
					continue
				}
				var recreated bool
				// Wait until the next log change.
				found, recreated, err = waitLogs(ctx, containerID, baseName, watcher, runtimeService)
				if err != nil {
					return err
				}
				if recreated {
					newF, err := openFileShareDelete(path)
					if err != nil {
						if os.IsNotExist(err) {
							continue
						}
						return fmt.Errorf("failed to open log file %q: %v", path, err)
					}
					defer newF.Close()
					f.Close()
					f = newF
					r = bufio.NewReader(f)
				}
				// If the container exited consume data until the next EOF
				continue
			}
			// Should stop after writing the remaining content.
			stop = true
			if len(l) == 0 {
				continue
			}
			logger.Info("Incomplete line in log file", "path", path, "line", l)
		}
		if parse == nil {
			// Initialize the log parsing function.
			parse, err = getParseFunc(l)
			if err != nil {
				return fmt.Errorf("failed to get parse function: %v", err)
			}
		}
		// Parse the log line.
		msg.reset()
		if err := parse(l, msg); err != nil {
			logger.Error(err, "Failed when parsing line in log file", "path", path, "line", l)
			continue
		}
		// Write the log line into the stream.
		if err := writer.write(msg); err != nil {
			if errors.Is(err, errMaximumWrite) {
				var bytes int64 = -1
				if opts.LimitBytes != nil {
					bytes = *opts.LimitBytes
				}
				logger.V(2).Info("Finished parsing log file, hit bytes limit", "path", path, "limit", bytes)
				return nil
			}
			logger.Error(err, "Failed when writing line to log file", "path", path, "line", msg)
			return err
		}
		if limitedMode {
			limitedNum--
		}
	}
}

func isContainerRunning(ctx context.Context, id string, r internalapi.RuntimeService) (bool, error) {
	resp, err := r.ContainerStatus(ctx, id, false)
	if err != nil {
		// Assume that the container is still running when the runtime is
		// unavailable. Most runtimes support that containers can be in running
		// state even if their CRI server is not available right now.
		if status.Code(err) == codes.Unavailable {
			return true, nil
		}

		return false, err
	}
	status := resp.GetStatus()
	if status == nil {
		return false, remote.ErrContainerStatusNil
	}
	logger := klog.FromContext(ctx)
	// Only keep following container log when it is running.
	if status.State != runtimeapi.ContainerState_CONTAINER_RUNNING {
		logger.V(5).Info("Container is not running", "containerId", id, "state", status.State)
		// Do not return error because it's normal that the container stops
		// during waiting.
		return false, nil
	}
	return true, nil
}

// waitLogs wait for the next log write. It returns two booleans and an error. The first boolean
// indicates whether a new log is found; the second boolean if the log file was recreated;
// the error is error happens during waiting new logs.
func waitLogs(ctx context.Context, id string, logName string, w *fsnotify.Watcher, runtimeService internalapi.RuntimeService) (bool, bool, error) {
	logger := klog.FromContext(ctx)
	// no need to wait if the pod is not running
	if running, err := isContainerRunning(ctx, id, runtimeService); !running {
		return false, false, err
	}
	errRetry := 5
	for {
		select {
		case <-ctx.Done():
			return false, false, fmt.Errorf("context cancelled")
		case e := <-w.Events:
			switch e.Op {
			case fsnotify.Write, fsnotify.Rename, fsnotify.Remove, fsnotify.Chmod:
				return true, false, nil
			case fsnotify.Create:
				return true, filepath.Base(e.Name) == logName, nil
			default:
				logger.Error(nil, "Received unexpected fsnotify event, retrying", "event", e)
			}
		case err := <-w.Errors:
			logger.Error(err, "Received fsnotify watch error, retrying unless no more retries left", "retries", errRetry)
			if errRetry == 0 {
				return false, false, err
			}
			errRetry--
		case <-time.After(logForceCheckPeriod):
			return true, false, nil
		}
	}
}
