// Copyright 2014 Google Inc. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//go:build linux

package vfs

import (
	"context"
	"sync"
	"syscall"
	"time"
)

// statfs and statfsTimeout are variables so that tests can simulate a hung filesystem.
var (
	statfs        = syscall.Statfs
	statfsTimeout = 2 * time.Second
)

// hung holds, per path, the statfs calls that timed out and have not returned.
// Each holds an OS thread, so later calls wait for them instead.
var (
	hungLock sync.Mutex
	hung     = make(map[string]*hungStatfs)
)

// hungStatfs counts the hung statfs calls on one path. done is closed when n drops to 0.
type hungStatfs struct {
	n    int
	done chan struct{}
}

// GetVfsStats returns filesystem statistics using the statfs syscall.
// It has a timeout to prevent hanging on unresponsive filesystems.
// If earlier statfs calls on path timed out and have not all returned,
// it waits for them first.
func GetVfsStats(path string) (total uint64, free uint64, avail uint64, inodes uint64, inodesFree uint64, err error) {
	ctx, cancel := context.WithTimeout(context.Background(), statfsTimeout)
	defer cancel()

	hungLock.Lock()
	earlier := hung[path]
	hungLock.Unlock()
	if earlier != nil {
		select {
		case <-ctx.Done():
			return 0, 0, 0, 0, 0, ctx.Err()
		case <-earlier.done:
		}
	}

	type result struct {
		total      uint64
		free       uint64
		avail      uint64
		inodes     uint64
		inodesFree uint64
		err        error
	}

	resultChan := make(chan result, 1)
	var timedOut, returned bool // guarded by hungLock

	// The goroutine may outlive the timeout below, so it must not touch the named return values.
	go func() {
		var s syscall.Statfs_t
		var res result
		if res.err = statfs(path, &s); res.err == nil {
			res.total = uint64(s.Frsize) * s.Blocks
			res.free = uint64(s.Frsize) * s.Bfree
			res.avail = uint64(s.Frsize) * s.Bavail
			res.inodes = uint64(s.Files)
			res.inodesFree = uint64(s.Ffree)
		}
		resultChan <- res

		hungLock.Lock()
		returned = true
		if timedOut {
			unmarkHung(path)
		}
		hungLock.Unlock()
	}()

	select {
	case <-ctx.Done():
		hungLock.Lock()
		if !returned {
			timedOut = true
			markHung(path)
		}
		hungLock.Unlock()
		return 0, 0, 0, 0, 0, ctx.Err()
	case res := <-resultChan:
		return res.total, res.free, res.avail, res.inodes, res.inodesFree, res.err
	}
}

// markHung counts one more hung statfs on path. The caller holds hungLock.
func markHung(path string) {
	h := hung[path]
	if h == nil {
		h = &hungStatfs{done: make(chan struct{})}
		hung[path] = h
	}
	h.n++
}

// unmarkHung counts one hung statfs on path as returned. The caller holds hungLock.
func unmarkHung(path string) {
	h := hung[path]
	h.n--
	if h.n == 0 {
		close(h.done)
		delete(hung, path)
	}
}
