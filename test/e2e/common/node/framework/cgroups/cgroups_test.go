/*
Copyright 2025 The Kubernetes Authors.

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

package cgroups

import (
	"context"
	"errors"
	"os"
	osexec "os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	"k8s.io/client-go/util/exec"
)

func TestIsPodOnCgroupv2Node(t *testing.T) {
	testCases := []struct {
		name   string
		output string
		wantV2 bool
	}{
		{
			name: "cgroup v1",
		},
		{
			name:   "cgroup v2",
			output: "cgroup2 on /sys/fs/cgroup type cgroup2 (ro,nosuid,nodev,noexec,relatime)",
			wantV2: true,
		},
		{
			name:   "hybrid host mount without container cgroup v2",
			output: "cgroup2 on " + cgroupMountPath + "/unified type cgroup2 (rw,nosuid,nodev,noexec,relatime)",
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			onCgroupV2, err := isPodOnCgroupv2Node(&sync.Map{}, "node-1", func() (string, string, error) {
				return tc.output, "", nil
			})
			require.NoError(t, err)
			assert.Equal(t, tc.wantV2, onCgroupV2)
		})
	}
}

func TestIsPodOnCgroupv2NodeCache(t *testing.T) {
	probeError := errors.New("connection reset by peer")
	v2Output := "cgroup2 on /sys/fs/cgroup type cgroup2 (ro,nosuid,nodev,noexec,relatime)"
	steps := []struct {
		name       string
		nodeName   string
		output     string
		stderr     string
		err        error
		wantV2     bool
		wantProbes int
	}{
		{
			name:       "failed probe with partial output is not cached",
			nodeName:   "node-a",
			output:     v2Output,
			stderr:     "probe did not complete",
			err:        probeError,
			wantProbes: 1,
		},
		{
			name:       "node-a probes again after the failure",
			nodeName:   "node-a",
			output:     v2Output,
			wantV2:     true,
			wantProbes: 2,
		},
		{
			name:       "node-a reuses the successful result",
			nodeName:   "node-a",
			wantV2:     true,
			wantProbes: 2,
		},
		{
			name:       "node-b probes independently",
			nodeName:   "node-b",
			wantProbes: 3,
		},
		{
			name:       "node-b reuses its own result",
			nodeName:   "node-b",
			output:     v2Output,
			wantProbes: 3,
		},
		{
			name:       "node-a result is unchanged by node-b",
			nodeName:   "node-a",
			wantV2:     true,
			wantProbes: 3,
		},
		{
			name:       "pod without a node name probes every time",
			output:     v2Output,
			wantV2:     true,
			wantProbes: 4,
		},
		{
			name:       "pod without a node name probes again",
			wantProbes: 5,
		},
	}
	cache := &sync.Map{}
	probeCount := 0
	for _, step := range steps {
		onCgroupV2, err := isPodOnCgroupv2Node(cache, step.nodeName, func() (string, string, error) {
			probeCount++
			return step.output, step.stderr, step.err
		})
		require.ErrorIs(t, err, step.err, step.name)
		if step.err != nil {
			require.ErrorContains(t, err, step.stderr, step.name)
		}
		assert.Equal(t, step.wantV2, onCgroupV2, step.name)
		assert.Equal(t, step.wantProbes, probeCount, "%s: probe count", step.name)
	}
}

func TestIsPodOnCgroupv2NodeWithRetry(t *testing.T) {
	v2Output := "cgroup2 on /sys/fs/cgroup type cgroup2 (ro,nosuid,nodev,noexec,relatime)"

	t.Run("retries transient exec errors and caches eventual success", func(t *testing.T) {
		cache := &sync.Map{}
		attempts := 0
		onCgroupV2, err := isPodOnCgroupv2NodeWithRetry(context.Background(), cache, "node-a", 5*time.Second, 10*time.Millisecond, func() (string, string, error) {
			attempts++
			if attempts < 3 {
				return "", "", errors.New("read: connection reset by peer")
			}
			return v2Output, "", nil
		})
		require.NoError(t, err)
		assert.True(t, onCgroupV2)
		assert.Equal(t, 3, attempts)

		cached, ok := cache.Load("node-a")
		require.True(t, ok)
		assert.Equal(t, true, cached)
	})

	t.Run("stops immediately on command exit error without caching", func(t *testing.T) {
		cache := &sync.Map{}
		attempts := 0
		_, err := isPodOnCgroupv2NodeWithRetry(context.Background(), cache, "node-b", 5*time.Second, 10*time.Millisecond, func() (string, string, error) {
			attempts++
			return "", "mount: not found", exec.CodeExitError{Err: errors.New("exit status 127"), Code: 127}
		})
		require.Error(t, err)
		assert.Equal(t, 1, attempts)
		_, ok := cache.Load("node-b")
		assert.False(t, ok)
	})

	t.Run("fails after timeout on persistent transient error without caching", func(t *testing.T) {
		cache := &sync.Map{}
		_, err := isPodOnCgroupv2NodeWithRetry(context.Background(), cache, "node-c", 50*time.Millisecond, 10*time.Millisecond, func() (string, string, error) {
			return "", "", errors.New("read: connection reset by peer")
		})
		require.Error(t, err)
		_, ok := cache.Load("node-c")
		assert.False(t, ok)
	})
}

func TestGetCPULimitCgroupExpectations(t *testing.T) {
	testCases := []struct {
		name              string
		cpuLimit          *resource.Quantity
		podOnCgroupv2Node bool
		expected          []string
	}{
		{
			name:              "rounding required, podOnCGroupv2Node=true",
			cpuLimit:          resource.NewMilliQuantity(15, resource.DecimalSI),
			podOnCgroupv2Node: true,
			expected:          []string{"1500 100000", "2000 100000"},
		},
		{
			name:              "rounding not required, podOnCGroupv2Node=true",
			cpuLimit:          resource.NewMilliQuantity(20, resource.DecimalSI),
			podOnCgroupv2Node: true,
			expected:          []string{"2000 100000"},
		},
		{
			name:              "rounding required, podOnCGroupv2Node=false",
			cpuLimit:          resource.NewMilliQuantity(15, resource.DecimalSI),
			podOnCgroupv2Node: false,
			expected:          []string{"1500", "2000"},
		},
		{
			name:              "rounding not required, podOnCGroupv2Node=false",
			cpuLimit:          resource.NewMilliQuantity(20, resource.DecimalSI),
			podOnCgroupv2Node: false,
			expected:          []string{"2000"},
		},
		{
			name:              "minimum quota, podOnCGroupv2Node=true",
			cpuLimit:          resource.NewMilliQuantity(5, resource.DecimalSI),
			podOnCgroupv2Node: true,
			expected:          []string{"1000 100000", "1000 100000"},
		},
		{
			name:              "cpuQuota=0, podOnCGroupv2Node=true",
			cpuLimit:          resource.NewMilliQuantity(0, resource.DecimalSI),
			podOnCgroupv2Node: true,
			expected:          []string{"max 100000"},
		},
		{
			name:              "cpuQuota=0, podOnCGroupv2Node=false",
			cpuLimit:          resource.NewMilliQuantity(0, resource.DecimalSI),
			podOnCgroupv2Node: false,
			expected:          []string{"-1"},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			actual := getCPULimitCgroupExpectations(tc.cpuLimit, tc.podOnCgroupv2Node)
			assert.Equal(t, tc.expected, actual)
		})
	}
}

func TestCgroupExpectationCheck(t *testing.T) {
	cpuLimit := cgroupExpectation{path: "cpu.max", values: []string{"1500 100000", "2000 100000"}}
	cpuWeight := cgroupExpectation{path: "cpu.weight"} // no values: an integer > 0
	for _, tc := range []struct {
		name    string
		c       cgroupExpectation
		value   string
		wantErr bool
	}{
		{name: "expected value", c: cpuLimit, value: "1500 100000"},
		{name: "rounded value", c: cpuLimit, value: "2000 100000"},
		{name: "wrong value", c: cpuLimit, value: "2500 100000", wantErr: true},
		{name: "empty value", c: cpuLimit, value: "", wantErr: true},
		{name: "positive weight", c: cpuWeight, value: "39"},
		{name: "zero weight", c: cpuWeight, value: "0", wantErr: true},
		{name: "non-integer weight", c: cpuWeight, value: "x", wantErr: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.c.check(tc.value, "c")
			assert.Equal(t, tc.wantErr, err != nil, "err=%v", err)
		})
	}
}

func TestCheckCgroupValues(t *testing.T) {
	checks := []cgroupExpectation{
		{path: "memory.max", values: []string{"100"}},
		{path: "cpu.max", values: []string{"10 100"}},
		{path: "cpu.weight"},
	}
	for _, tc := range []struct {
		name    string
		out     string
		wantErr []string
	}{
		{name: "all correct", out: "100\n10 100\n39"},
		{name: "every wrong value is reported", out: "200\n20 100\n0", wantErr: []string{`was "200"`, `was "20 100"`, "was 0"}},
		{name: "empty file", out: "100\n39", wantErr: []string{"expected a line"}},
		{name: "file without a trailing newline", out: "10010 100\n39", wantErr: []string{"expected a line"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			err := checkCgroupValues(tc.out, checks, "c")
			if len(tc.wantErr) == 0 {
				require.NoError(t, err)
			}
			for _, s := range tc.wantErr {
				require.ErrorContains(t, err, s)
			}
		})
	}
}

// TestReadCgroupScript runs readCgroupScript with the local /bin/sh.
func TestReadCgroupScript(t *testing.T) {
	if _, err := os.Stat("/bin/sh"); err != nil {
		t.Skip("no /bin/sh")
	}
	dir := t.TempDir()
	write := func(name, content string) string {
		p := filepath.Join(dir, name)
		require.NoError(t, os.WriteFile(p, []byte(content), 0o644))
		return p
	}
	run := func(paths ...string) (string, error) {
		out, err := osexec.CommandContext(t.Context(), "/bin/sh", append([]string{"-c", readCgroupScript, "sh"}, paths...)...).Output()
		return strings.TrimSpace(string(out)), err
	}
	memMax, cpuMax := write("memory.max", "200\n"), write("cpu.max", "max 100000\nsecond line\n")

	out, err := run(memMax, cpuMax)
	require.NoError(t, err)
	assert.Equal(t, "200\nmax 100000", out)

	out, err = run(memMax, write("empty", ""), cpuMax)
	require.NoError(t, err)
	assert.Equal(t, "200\nmax 100000", out, "an empty file prints no line")

	_, err = run(memMax, filepath.Join(dir, "missing"), cpuMax)
	require.Error(t, err)
}

func TestContainerCgroupExpectations(t *testing.T) {
	memMax := getCgroupMemLimitPath(cgroupFsPath, true)
	cpuMax := getCgroupCPULimitPath(cgroupFsPath, true)
	cpuWeight := getCgroupCPURequestPath(cgroupFsPath, true)
	limits := func(cpu, mem string) v1.ResourceList {
		l := v1.ResourceList{}
		if cpu != "" {
			l[v1.ResourceCPU] = resource.MustParse(cpu)
		}
		if mem != "" {
			l[v1.ResourceMemory] = resource.MustParse(mem)
		}
		return l
	}
	podWith := func(podLimits v1.ResourceList) *v1.Pod {
		pod := &v1.Pod{}
		if podLimits != nil {
			pod.Spec.Resources = &v1.ResourceRequirements{Limits: podLimits}
		}
		return pod
	}
	ctr := func(ctrLimits v1.ResourceList, cpuRequest string) *v1.Container {
		c := &v1.Container{Name: "c", Resources: v1.ResourceRequirements{Limits: ctrLimits}}
		if cpuRequest != "" {
			c.Resources.Requests = v1.ResourceList{v1.ResourceCPU: resource.MustParse(cpuRequest)}
		}
		return c
	}
	for _, tc := range []struct {
		name string
		pod  *v1.Pod
		ctr  *v1.Container
		want []cgroupExpectation
	}{
		{
			name: "container limits, no pod-level resources",
			pod:  podWith(nil),
			ctr:  ctr(limits("200m", "256Mi"), ""),
			want: []cgroupExpectation{{memMax, []string{"268435456"}}, {cpuMax, []string{"20000 100000"}}, {path: cpuWeight}},
		},
		{
			name: "pod-level limits only",
			pod:  podWith(limits("200m", "256Mi")),
			ctr:  ctr(nil, "100m"),
			want: []cgroupExpectation{{memMax, []string{"268435456"}}, {cpuMax, []string{"20000 100000"}}, {path: cpuWeight}},
		},
		{
			name: "container CPU limit, pod-level memory limit",
			pod:  podWith(limits("200m", "256Mi")),
			ctr:  ctr(limits("100m", ""), "100m"),
			want: []cgroupExpectation{{memMax, []string{"268435456"}}, {cpuMax, []string{"10000 100000"}}, {path: cpuWeight}},
		},
		{
			name: "container memory limit, pod-level CPU limit",
			pod:  podWith(limits("200m", "256Mi")),
			ctr:  ctr(limits("", "128Mi"), "100m"),
			want: []cgroupExpectation{{memMax, []string{"134217728"}}, {cpuMax, []string{"20000 100000"}}, {path: cpuWeight}},
		},
		{
			name: "container limits win over pod-level limits",
			pod:  podWith(limits("200m", "256Mi")),
			ctr:  ctr(limits("100m", "128Mi"), "100m"),
			want: []cgroupExpectation{{memMax, []string{"134217728"}}, {cpuMax, []string{"10000 100000"}}, {path: cpuWeight}},
		},
		{
			name: "no limits anywhere",
			pod:  podWith(nil),
			ctr:  ctr(nil, ""),
			want: []cgroupExpectation{{memMax, []string{"max"}}, {cpuMax, []string{"max 100000"}}, {path: cpuWeight}},
		},
		{
			name: "pod-level limits, no container CPU request: CPU weight is not checked",
			pod:  podWith(limits("200m", "256Mi")),
			ctr:  ctr(nil, ""),
			want: []cgroupExpectation{{memMax, []string{"268435456"}}, {cpuMax, []string{"20000 100000"}}},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			pod, ctr := tc.pod.DeepCopy(), tc.ctr.DeepCopy()
			assert.Equal(t, tc.want, containerCgroupExpectations(pod, ctr, true))
			assert.Equal(t, tc.pod, pod, "pod modified")
			assert.Equal(t, tc.ctr, ctr, "container modified")
		})
	}
}
