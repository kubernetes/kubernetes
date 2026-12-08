/*
Copyright 2019 The Kubernetes Authors.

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

package external

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"k8s.io/apimachinery/pkg/util/sets"
	e2evolume "k8s.io/kubernetes/test/e2e/framework/volume"
	storageframework "k8s.io/kubernetes/test/e2e/storage/framework"
)

func TestDriverParameter(t *testing.T) {
	expected := &driverDefinition{
		DriverInfo: storageframework.DriverInfo{
			Name: "foo.example.com",
			SupportedFsType: sets.NewString(
				"", // Default fsType
			),
			SupportedSizeRange: e2evolume.SizeRange{
				Min: "10Gi",
			},
		},
	}
	withCapabilities := func(caps map[storageframework.Capability]bool) *driverDefinition {
		d := *expected
		d.DriverInfo.Capabilities = caps
		return &d
	}
	testcases := []struct {
		name     string
		filename string
		err      string
		expected *driverDefinition
	}{
		{
			name:     "no such file",
			filename: "no-such-file.yaml",
			err:      "open no-such-file.yaml: no such file or directory",
		},
		{
			name: "empty file name",
			err:  "missing file name",
		},
		{
			name:     "yaml",
			filename: "testdata/driver.yaml",
			expected: expected,
		},
		{
			name:     "json",
			filename: "testdata/driver.json",
			expected: expected,
		},
		{
			name:     "RWXBlock",
			filename: "testdata/driver-rwx-block.yaml",
			expected: withCapabilities(map[storageframework.Capability]bool{
				storageframework.CapBlock:    true,
				storageframework.CapRWXBlock: true,
			}),
		},
		{
			name:     "RWXFilesystem",
			filename: "testdata/driver-rwx-filesystem.yaml",
			expected: withCapabilities(map[storageframework.Capability]bool{
				storageframework.CapRWXFilesystem: true,
			}),
		},
		{
			name:     "RWXBlock and RWXFilesystem",
			filename: "testdata/driver-rwx-block-filesystem.yaml",
			expected: withCapabilities(map[storageframework.Capability]bool{
				storageframework.CapBlock:         true,
				storageframework.CapRWX:           false,
				storageframework.CapRWXBlock:      true,
				storageframework.CapRWXFilesystem: true,
			}),
		},
		{
			name:     "RWX with RWXBlock",
			filename: "testdata/driver-rwx-conflict.yaml",
			err:      `testdata/driver-rwx-conflict.yaml: capability "RWX" cannot be combined with "RWXBlock" or "RWXFilesystem": use "RWX" alone to test ReadWriteMany with all supported volume modes, or only "RWXBlock" and/or "RWXFilesystem"`,
		},
		{
			name:     "RWX with RWXFilesystem",
			filename: "testdata/driver-rwx-filesystem-conflict.yaml",
			err:      `testdata/driver-rwx-filesystem-conflict.yaml: capability "RWX" cannot be combined with "RWXBlock" or "RWXFilesystem": use "RWX" alone to test ReadWriteMany with all supported volume modes, or only "RWXBlock" and/or "RWXFilesystem"`,
		},
		{
			name:     "RWXBlock without block",
			filename: "testdata/driver-rwx-block-without-block.yaml",
			err:      `testdata/driver-rwx-block-without-block.yaml: capability "RWXBlock" requires capability "block": set "block: true" if the driver supports raw block volumes, otherwise remove "RWXBlock"`,
		},
	}

	for _, testcase := range testcases {
		actual, err := loadDriverDefinition(testcase.filename)
		if testcase.err == "" {
			require.NoError(t, err, testcase.name)
		} else {
			if assert.Error(t, err, testcase.name) {
				assert.Equal(t, testcase.err, err.Error())
			}
		}
		if err == nil {
			assert.Equal(t, testcase.expected, actual)
		}
	}
}
