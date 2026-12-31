/*
Copyright 2026 The Kubernetes Authors.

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

package cmd

import (
	"errors"
	"os"
	"path/filepath"
	"testing"

	"golang.org/x/sys/unix"
)

func TestClientCertificateWarningDoesNotOpenReplacedFIFO(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "client.crt")
	if err := os.WriteFile(path, []byte("original"), 0600); err != nil {
		t.Fatal(err)
	}
	fifo := filepath.Join(dir, "replacement")
	if err := unix.Mkfifo(fifo, 0600); err != nil {
		t.Fatal(err)
	}

	// Linux emits IN_OPEN for even a nonblocking FIFO reader. O_PATH does
	// not trigger this event or wake the FIFO's producer.
	watcher, err := unix.InotifyInit1(unix.IN_NONBLOCK | unix.IN_CLOEXEC)
	if err != nil {
		t.Fatal(err)
	}
	defer unix.Close(watcher)
	if _, err := unix.InotifyAddWatch(watcher, fifo, unix.IN_OPEN); err != nil {
		t.Fatal(err)
	}
	data, err := readClientCertificateFile(path, func(name string) (*os.File, error) {
		if err := os.Rename(fifo, name); err != nil {
			return nil, err
		}
		return openClientCertificateFile(name)
	})
	if err != nil || len(data) != 0 {
		t.Fatalf("read replaced FIFO: data=%q, err=%v", data, err)
	}
	buf := make([]byte, 4096)
	if n, err := unix.Read(watcher, buf); !errors.Is(err, unix.EAGAIN) {
		t.Fatalf("diagnostic opened FIFO endpoint: read %d event bytes, err=%v", n, err)
	}

	// Positive control: an ordinary nonblocking open does emit IN_OPEN.
	opened, err := os.OpenFile(path, os.O_RDONLY|unix.O_NONBLOCK, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer opened.Close()
	if n, err := unix.Read(watcher, buf); err != nil || n == 0 {
		t.Fatalf("ordinary FIFO open did not produce an event: %d bytes, err=%v", n, err)
	}
}
