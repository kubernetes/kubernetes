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

package framework

import (
	"testing"

	v1 "k8s.io/api/core/v1"
)

func TestSupportsReadWriteMany(t *testing.T) {
	testcases := map[string]struct {
		caps           map[Capability]bool
		wantFilesystem bool
		wantBlock      bool
	}{
		"no capabilities": {},
		"RWX": {
			caps:           map[Capability]bool{CapRWX: true},
			wantFilesystem: true,
			wantBlock:      true,
		},
		"RWXBlock": {
			caps:      map[Capability]bool{CapBlock: true, CapRWXBlock: true},
			wantBlock: true,
		},
		"RWXBlock without block": {
			caps:      map[Capability]bool{CapRWXBlock: true},
			wantBlock: true,
		},
		"RWXFilesystem": {
			caps:           map[Capability]bool{CapBlock: true, CapRWXFilesystem: true},
			wantFilesystem: true,
		},
		"RWXBlock and RWXFilesystem": {
			caps:           map[Capability]bool{CapBlock: true, CapRWXBlock: true, CapRWXFilesystem: true},
			wantFilesystem: true,
			wantBlock:      true,
		},
		"all disabled explicitly": {
			caps: map[Capability]bool{CapBlock: true, CapRWX: false, CapRWXBlock: false, CapRWXFilesystem: false},
		},
		"RWX disabled, RWXBlock enabled": {
			caps:      map[Capability]bool{CapBlock: true, CapRWX: false, CapRWXBlock: true},
			wantBlock: true,
		},
	}

	for name, tc := range testcases {
		t.Run(name, func(t *testing.T) {
			dInfo := &DriverInfo{Capabilities: tc.caps}
			for _, volMode := range []v1.PersistentVolumeMode{"", v1.PersistentVolumeFilesystem} {
				if got := SupportsReadWriteMany(dInfo, volMode); got != tc.wantFilesystem {
					t.Errorf("volume mode %q: expected %v, got %v", volMode, tc.wantFilesystem, got)
				}
			}
			if got := SupportsReadWriteMany(dInfo, v1.PersistentVolumeBlock); got != tc.wantBlock {
				t.Errorf("volume mode %q: expected %v, got %v", v1.PersistentVolumeBlock, tc.wantBlock, got)
			}
		})
	}
}
