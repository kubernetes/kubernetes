/*
Copyright 2024 The Kubernetes Authors.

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

package nfacct

import (
	"errors"
	"fmt"
)

// Counter represents a nfacct accounting object.
type Counter struct {
	Name    string
	Packets uint64
	Bytes   uint64
}

// Interface is an injectable interface for running nfacct commands.
type Interface interface {
	// Ensure checks the existence of a nfacct counter with the provided name and creates it if absent.
	Ensure(name string) error
	// Add creates a nfacct counter with the given name, returning an error if it already exists.
	Add(name string) error
	// Get retrieves the nfacct counter with the specified name, returning an error if it doesn't exist.
	Get(name string) (*Counter, error)
	// List retrieves nfacct counters, it could receive all counters or a subset of them with an unix.EINTR error.
	List() ([]*Counter, error)
}

// MaxLength represents the maximum length allowed for the name in a nfacct counter.
const MaxLength = 31

var ErrObjectNotFound = errors.New("object not found")
var ErrObjectAlreadyExists = errors.New("object already exists")
var ErrNameExceedsMaxLength = fmt.Errorf("object name exceeds the maximum allowed length of %d characters", MaxLength)
var ErrEmptyName = errors.New("object name cannot be empty")
var ErrUnexpected = errors.New("unexpected error")
var ErrNotSupported = errors.New("nfacct sub-system not available")

// Fake is a dummy implementation of Interface
type Fake struct {
	counters map[string]*Counter
}

func (f *Fake) Ensure(name string) error {
	if f.counters[name] == nil {
		f.counters[name] = &Counter{Name: name, Packets: 0, Bytes: 0}
	}
	return nil
}

func (f *Fake) Add(name string) error {
	if f.counters[name] != nil {
		return ErrObjectAlreadyExists
	}
	return f.Ensure(name)
}

func (f *Fake) Get(name string) (*Counter, error) {
	if counter := f.counters[name]; counter != nil {
		return counter, nil
	}
	return nil, ErrObjectNotFound
}

func (f *Fake) List() ([]*Counter, error) {
	counters := make([]*Counter, len(f.counters))
	for _, counter := range f.counters {
		counters = append(counters, counter)
	}
	return counters, nil
}

// NewFake creates a new dummy nfacct implementation
func NewFake() Interface {
	return &Fake{}
}
