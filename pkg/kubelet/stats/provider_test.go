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

package stats

import (
	"context"
	"fmt"
	"runtime"
	"strings"
	"testing"
	"time"

	cadvisorapi "github.com/google/cadvisor/lib/model"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"sigs.k8s.io/randfill"

	v1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/ktesting"
	statsapi "k8s.io/kubelet/pkg/apis/stats/v1alpha1"
	"k8s.io/kubernetes/pkg/features"
	cadvisortest "k8s.io/kubernetes/pkg/kubelet/cadvisor/testing"
	kubecontainer "k8s.io/kubernetes/pkg/kubelet/container"
	kubepodtest "k8s.io/kubernetes/pkg/kubelet/pod/testing"
	serverstats "k8s.io/kubernetes/pkg/kubelet/server/stats"
	"k8s.io/kubernetes/pkg/volume"
	"k8s.io/utils/ptr"
)

const (
	// Offsets from seed value in generated container stats.
	offsetCPUUsageCores = iota
	offsetCPUUsageCoreSeconds
	offsetMemPageFaults
	offsetMemMajorPageFaults
	offsetMemUsageBytes
	offsetMemRSSBytes
	offsetMemWorkingSetBytes
	offsetNetRxBytes
	offsetNetRxErrors
	offsetNetRxDropped
	offsetNetTxBytes
	offsetNetTxErrors
	offsetNetTxDropped
	offsetFsCapacity
	offsetFsAvailable
	offsetFsUsage
	offsetFsInodes
	offsetFsInodesFree
	offsetFsTotalUsageBytes
	offsetFsBaseUsageBytes
	offsetFsInodeUsage
	offsetAcceleratorDutyCycle
	offsetMemSwapUsageBytes
	offsetPSIDataTotal
)

var (
	timestamp    = time.Now()
	creationTime = timestamp.Add(-5 * time.Minute)
)

func TestGetCgroupStats(t *testing.T) {
	const (
		cgroupName        = "test-cgroup-name"
		containerInfoSeed = 1000
		updateStats       = false
	)

	var (
		mockCadvisor   = cadvisortest.NewMockInterface(t)
		mockPodManager = new(kubepodtest.MockManager)

		assert  = assert.New(t)
		options = cadvisorapi.RequestOptions{IdType: cadvisorapi.TypeName, Count: 2, Recursive: false}

		containerInfo    = getTestContainerInfo(containerInfoSeed, "test-pod", "test-ns", "test-container")
		containerInfoMap = map[string]cadvisorapi.ContainerInfo{cgroupName: containerInfo}
	)

	mockCadvisor.EXPECT().ContainerInfoV2(cgroupName, options).Return(containerInfoMap, nil)

	provider := newStatsProvider(mockCadvisor, mockPodManager, fakeContainerStatsProvider{})
	tCtx := ktesting.Init(t)
	cs, ns, err := provider.GetCgroupStats(tCtx, cgroupName, updateStats)
	assert.NoError(err)

	checkCPUStats(t, "", containerInfoSeed, cs.CPU)
	checkMemoryStats(t, "", containerInfoSeed, containerInfo, cs.Memory)
	checkNetworkStats(t, "", containerInfoSeed, ns)
	checkSwapStats(t, "", containerInfoSeed, containerInfo, cs.Swap)

	assert.Equal(cgroupName, cs.Name)
	assert.Equal(metav1.NewTime(containerInfo.Spec.CreationTime), cs.StartTime)
}

func TestGetCgroupCPUAndMemoryStats(t *testing.T) {
	const (
		cgroupName        = "test-cgroup-name"
		containerInfoSeed = 1000
		updateStats       = false
	)

	var (
		mockCadvisor   = cadvisortest.NewMockInterface(t)
		mockPodManager = new(kubepodtest.MockManager)

		assert  = assert.New(t)
		options = cadvisorapi.RequestOptions{IdType: cadvisorapi.TypeName, Count: 2, Recursive: false}

		containerInfo    = getTestContainerInfo(containerInfoSeed, "test-pod", "test-ns", "test-container")
		containerInfoMap = map[string]cadvisorapi.ContainerInfo{cgroupName: containerInfo}
	)

	mockCadvisor.EXPECT().ContainerInfoV2(cgroupName, options).Return(containerInfoMap, nil)

	provider := newStatsProvider(mockCadvisor, mockPodManager, fakeContainerStatsProvider{})
	cs, err := provider.GetCgroupCPUAndMemoryStats(cgroupName, updateStats)
	assert.NoError(err)

	checkCPUStats(t, "", containerInfoSeed, cs.CPU)
	checkMemoryStats(t, "", containerInfoSeed, containerInfo, cs.Memory)

	assert.Equal(cgroupName, cs.Name)
	assert.Equal(metav1.NewTime(containerInfo.Spec.CreationTime), cs.StartTime)
}

func TestRootFsStats(t *testing.T) {
	const (
		rootFsInfoSeed    = 1000
		containerInfoSeed = 2000
	)

	var (
		mockCadvisor   = cadvisortest.NewMockInterface(t)
		mockPodManager = new(kubepodtest.MockManager)

		assert  = assert.New(t)
		options = cadvisorapi.RequestOptions{IdType: cadvisorapi.TypeName, Count: 2, Recursive: false}

		rootFsInfo       = getTestFsInfo(rootFsInfoSeed)
		containerInfo    = getTestContainerInfo(containerInfoSeed, "test-pod", "test-ns", "test-container")
		containerInfoMap = map[string]cadvisorapi.ContainerInfo{"/": containerInfo}
	)

	mockCadvisor.EXPECT().RootFsInfo().Return(rootFsInfo, nil)
	mockCadvisor.EXPECT().ContainerInfoV2("/", options).Return(containerInfoMap, nil)

	provider := newStatsProvider(mockCadvisor, mockPodManager, fakeContainerStatsProvider{})
	stats, err := provider.RootFsStats()
	assert.NoError(err)

	checkFsStats(t, "", rootFsInfoSeed, stats)

	assert.Equal(metav1.NewTime(containerInfo.Stats[0].Timestamp), stats.Time)
	assert.Equal(rootFsInfo.Usage, *stats.UsedBytes)
	assert.Equal(*rootFsInfo.Inodes-*rootFsInfo.InodesFree, *stats.InodesUsed)
}

func TestHasDedicatedImageFs(t *testing.T) {
	tCtx := ktesting.Init(t)
	imageStatsExpected := &statsapi.FsStats{AvailableBytes: ptr.To[uint64](1)}

	for desc, test := range map[string]struct {
		rootfsDevice     string
		imagefsDevice    string
		dedicated        bool
		imageFsStats     *statsapi.FsStats
		containerFsStats *statsapi.FsStats
	}{
		"dedicated device for image filesystem": {
			rootfsDevice:  "root/device",
			imagefsDevice: "image/device",
			dedicated:     true,
			imageFsStats:  imageStatsExpected,
		},
		"shared device for image filesystem": {
			rootfsDevice:     "share/device",
			imagefsDevice:    "share/device",
			dedicated:        false,
			imageFsStats:     imageStatsExpected,
			containerFsStats: imageStatsExpected,
		},
		"split filesystem for images": {
			rootfsDevice:     "root/device",
			imagefsDevice:    "root/device",
			dedicated:        true,
			imageFsStats:     &statsapi.FsStats{AvailableBytes: ptr.To[uint64](1)},
			containerFsStats: &statsapi.FsStats{AvailableBytes: ptr.To[uint64](2)},
		},
	} {
		t.Logf("TestCase %q", desc)
		var (
			mockCadvisor   = cadvisortest.NewMockInterface(t)
			mockPodManager = new(kubepodtest.MockManager)
		)
		mockCadvisor.EXPECT().RootFsInfo().Return(cadvisorapi.FsInfo{Device: test.rootfsDevice}, nil)
		provider := newStatsProvider(mockCadvisor, mockPodManager, fakeContainerStatsProvider{
			device:      test.imagefsDevice,
			imageFs:     test.imageFsStats,
			containerFs: test.containerFsStats,
		})

		dedicated, err := provider.HasDedicatedImageFs(tCtx)
		assert.NoError(t, err)
		assert.Equal(t, test.dedicated, dedicated)
	}
}

func getTerminatedContainerInfo(seed int, podName string, podNamespace string, containerName string) cadvisorapi.ContainerInfo {
	cinfo := getTestContainerInfo(seed, podName, podNamespace, containerName)
	cinfo.Stats[0].Memory.RSS = 0
	cinfo.Stats[0].CpuInst.Usage.Total = 0
	cinfo.Stats[0].Network = &cadvisorapi.NetworkStats{
		Interfaces: []cadvisorapi.InterfaceStats{{
			Name:     "eth0",
			RxBytes:  0,
			RxErrors: 0,
			TxBytes:  0,
			TxErrors: 0,
		}, {
			Name:     "cbr0",
			RxBytes:  0,
			RxErrors: 0,
			TxBytes:  0,
			TxErrors: 0,
		}},
	}
	return cinfo
}

func getContainerInfoWithZeroCPUMem(seed int, podName string, podNamespace string, containerName string) cadvisorapi.ContainerInfo {
	cinfo := getTestContainerInfo(seed, podName, podNamespace, containerName)
	cinfo.Stats[0].Memory.RSS = 0
	cinfo.Stats[0].CpuInst.Usage.Total = 0
	return cinfo
}

func getTestContainerInfo(seed int, podName string, podNamespace string, containerName string) cadvisorapi.ContainerInfo {
	labels := map[string]string{}
	if podName != "" {
		labels = map[string]string{
			"io.kubernetes.pod.name":       podName,
			"io.kubernetes.pod.uid":        "UID" + podName,
			"io.kubernetes.pod.namespace":  podNamespace,
			"io.kubernetes.container.name": containerName,
		}
	}
	// by default, kernel will set memory.limit_in_bytes to 1 << 63 if not bounded
	unlimitedMemory := uint64(1 << 63)
	spec := cadvisorapi.ContainerSpec{
		CreationTime: testTime(creationTime, seed),
		HasCpu:       true,
		HasMemory:    true,
		HasDiskIo:    true,
		HasNetwork:   true,
		Labels:       labels,
		Memory: cadvisorapi.MemorySpec{
			Limit:     unlimitedMemory,
			SwapLimit: unlimitedMemory,
		},
		CustomMetrics: generateCustomMetricSpec(),
	}

	totalUsageBytes := uint64(seed + offsetFsTotalUsageBytes)
	baseUsageBytes := uint64(seed + offsetFsBaseUsageBytes)
	inodeUsage := uint64(seed + offsetFsInodeUsage)

	stats := cadvisorapi.ContainerStats{
		Timestamp: testTime(timestamp, seed),
		Cpu: &cadvisorapi.CpuStats{
			PSI: getTestPSIStats(seed),
		},
		CpuInst: &cadvisorapi.CpuInstStats{},
		Memory: &cadvisorapi.MemoryStats{
			Usage:      uint64(seed + offsetMemUsageBytes),
			WorkingSet: uint64(seed + offsetMemWorkingSetBytes),
			RSS:        uint64(seed + offsetMemRSSBytes),
			ContainerData: cadvisorapi.MemoryStatsMemoryData{
				Pgfault:    uint64(seed + offsetMemPageFaults),
				Pgmajfault: uint64(seed + offsetMemMajorPageFaults),
			},
			Swap: uint64(seed + offsetMemSwapUsageBytes),
			PSI:  getTestPSIStats(seed),
		},
		Network: &cadvisorapi.NetworkStats{
			Interfaces: []cadvisorapi.InterfaceStats{{
				Name:      "eth0",
				RxBytes:   uint64(seed + offsetNetRxBytes),
				RxErrors:  uint64(seed + offsetNetRxErrors),
				RxDropped: uint64(seed + offsetNetRxDropped),
				TxBytes:   uint64(seed + offsetNetTxBytes),
				TxErrors:  uint64(seed + offsetNetTxErrors),
				TxDropped: uint64(seed + offsetNetTxDropped),
			}, {
				Name:      "cbr0",
				RxBytes:   100,
				RxErrors:  100,
				RxDropped: 100,
				TxBytes:   100,
				TxErrors:  100,
				TxDropped: 100,
			}},
		},
		CustomMetrics: generateCustomMetrics(spec.CustomMetrics),
		// model.ContainerStats.Filesystem is per-device ([]FsStats); the kubelet's
		// single-filesystem rollup (helper.go) reads index 0: Rootfs.UsedBytes from
		// BaseUsage, Logs.UsedBytes from Usage-BaseUsage, Rootfs.InodesUsed from Inodes.
		Filesystem: []cadvisorapi.FsStats{
			{
				Usage:     totalUsageBytes,
				BaseUsage: baseUsageBytes,
				Inodes:    inodeUsage,
			},
		},
		Accelerators: []cadvisorapi.AcceleratorStats{
			{
				Make:        "nvidia",
				Model:       "Tesla K80",
				ID:          "foobar",
				MemoryTotal: uint64(seed + offsetMemUsageBytes),
				MemoryUsed:  uint64(seed + offsetMemUsageBytes),
				DutyCycle:   uint64(seed + offsetAcceleratorDutyCycle),
			},
		},
		DiskIo: &cadvisorapi.DiskIoStats{
			PSI: getTestPSIStats(seed),
		},
	}
	stats.Cpu.Usage.Total = uint64(seed + offsetCPUUsageCoreSeconds)
	stats.CpuInst.Usage.Total = uint64(seed + offsetCPUUsageCores)
	return cadvisorapi.ContainerInfo{
		Spec:  spec,
		Stats: []*cadvisorapi.ContainerStats{&stats},
	}
}

func getTestPSIStats(seed int) cadvisorapi.PSIStats {
	return cadvisorapi.PSIStats{
		Full: getTestPSIData(seed),
		Some: getTestPSIData(seed),
	}
}

func getTestPSIData(seed int) cadvisorapi.PSIData {
	return cadvisorapi.PSIData{
		Total:  uint64(seed + offsetPSIDataTotal),
		Avg10:  float64(10),
		Avg60:  float64(10),
		Avg300: float64(10),
	}
}

func getTestFsInfo(seed int) cadvisorapi.FsInfo {
	var (
		inodes     = uint64(seed + offsetFsInodes)
		inodesFree = uint64(seed + offsetFsInodesFree)
	)
	return cadvisorapi.FsInfo{
		Timestamp:  time.Now(),
		Device:     "test-device",
		Mountpoint: "test-mount-point",
		Capacity:   uint64(seed + offsetFsCapacity),
		Available:  uint64(seed + offsetFsAvailable),
		Usage:      uint64(seed + offsetFsUsage),
		Inodes:     &inodes,
		InodesFree: &inodesFree,
	}
}

func getTestFsInfoWithDifferentMount(seed int, device string) cadvisorapi.FsInfo {
	var (
		inodes     = uint64(seed + offsetFsInodes)
		inodesFree = uint64(seed + offsetFsInodesFree)
	)
	return cadvisorapi.FsInfo{
		Timestamp:  time.Now(),
		Device:     device,
		Mountpoint: "test-mount-point",
		Capacity:   uint64(seed + offsetFsCapacity),
		Available:  uint64(seed + offsetFsAvailable),
		Usage:      uint64(seed + offsetFsUsage),
		Inodes:     &inodes,
		InodesFree: &inodesFree,
	}
}

func getPodVolumeStats(seed int, volumeName string) statsapi.VolumeStats {
	availableBytes := uint64(seed + offsetFsAvailable)
	capacityBytes := uint64(seed + offsetFsCapacity)
	usedBytes := uint64(seed + offsetFsUsage)
	inodes := uint64(seed + offsetFsInodes)
	inodesFree := uint64(seed + offsetFsInodesFree)
	inodesUsed := uint64(seed + offsetFsInodeUsage)
	fsStats := statsapi.FsStats{
		Time:           metav1.NewTime(time.Now()),
		AvailableBytes: &availableBytes,
		CapacityBytes:  &capacityBytes,
		UsedBytes:      &usedBytes,
		Inodes:         &inodes,
		InodesFree:     &inodesFree,
		InodesUsed:     &inodesUsed,
	}
	return statsapi.VolumeStats{
		FsStats: fsStats,
		Name:    volumeName,
	}
}

func generateCustomMetricSpec() []cadvisorapi.MetricSpec {
	f := randfill.New().NilChance(0).Funcs(
		func(e *cadvisorapi.MetricSpec, c randfill.Continue) {
			c.Fill(&e.Name)
			switch c.Intn(3) {
			case 0:
				e.Type = cadvisorapi.MetricGauge
			case 1:
				e.Type = cadvisorapi.MetricCumulative
			case 2:
				e.Type = cadvisorapi.MetricType("delta")
			}
			switch c.Intn(2) {
			case 0:
				e.Format = cadvisorapi.IntType
			case 1:
				e.Format = cadvisorapi.FloatType
			}
			c.Fill(&e.Units)
		})
	var ret []cadvisorapi.MetricSpec
	f.Fill(&ret)
	return ret
}

func generateCustomMetrics(spec []cadvisorapi.MetricSpec) map[string][]cadvisorapi.MetricVal {
	ret := map[string][]cadvisorapi.MetricVal{}
	for _, metricSpec := range spec {
		f := randfill.New().NilChance(0).Funcs(
			func(e *cadvisorapi.MetricVal, c randfill.Continue) {
				switch metricSpec.Format {
				case cadvisorapi.IntType:
					c.Fill(&e.IntValue)
				case cadvisorapi.FloatType:
					c.Fill(&e.FloatValue)
				}
			})

		var metrics []cadvisorapi.MetricVal
		f.Fill(&metrics)
		ret[metricSpec.Name] = metrics
	}
	return ret
}

func testTime(base time.Time, seed int) time.Time {
	return base.Add(time.Duration(seed) * time.Second)
}

func checkNetworkStats(t *testing.T, label string, seed int, stats *statsapi.NetworkStats) {
	assert.NotNil(t, stats)
	assert.EqualValues(t, testTime(timestamp, seed).Unix(), stats.Time.Time.Unix(), label+".Net.Time")
	assert.EqualValues(t, "eth0", stats.Name, "default interface name is not eth0")
	assert.EqualValues(t, seed+offsetNetRxBytes, *stats.RxBytes, label+".Net.RxBytes")
	assert.EqualValues(t, seed+offsetNetRxErrors, *stats.RxErrors, label+".Net.RxErrors")
	assert.EqualValues(t, seed+offsetNetRxDropped, *stats.RxDropped, label+".Net.RxDropped")
	assert.EqualValues(t, seed+offsetNetTxBytes, *stats.TxBytes, label+".Net.TxBytes")
	assert.EqualValues(t, seed+offsetNetTxErrors, *stats.TxErrors, label+".Net.TxErrors")
	assert.EqualValues(t, seed+offsetNetTxDropped, *stats.TxDropped, label+".Net.TxDropped")

	assert.Len(t, stats.Interfaces, 2, "network interfaces should contain 2 elements")

	assert.EqualValues(t, "eth0", stats.Interfaces[0].Name, "default interface name is not eth0")
	assert.EqualValues(t, seed+offsetNetRxBytes, *stats.Interfaces[0].RxBytes, label+".Net.RxBytes")
	assert.EqualValues(t, seed+offsetNetRxErrors, *stats.Interfaces[0].RxErrors, label+".Net.RxErrors")
	assert.EqualValues(t, seed+offsetNetRxDropped, *stats.Interfaces[0].RxDropped, label+".Net.RxDropped")
	assert.EqualValues(t, seed+offsetNetTxBytes, *stats.Interfaces[0].TxBytes, label+".Net.TxBytes")
	assert.EqualValues(t, seed+offsetNetTxErrors, *stats.Interfaces[0].TxErrors, label+".Net.TxErrors")
	assert.EqualValues(t, seed+offsetNetTxDropped, *stats.Interfaces[0].TxDropped, label+".Net.TxDropped")

	assert.EqualValues(t, "cbr0", stats.Interfaces[1].Name, "cbr0 interface name is not cbr0")
	assert.EqualValues(t, 100, *stats.Interfaces[1].RxBytes, label+".Net.RxBytes")
	assert.EqualValues(t, 100, *stats.Interfaces[1].RxErrors, label+".Net.RxErrors")
	assert.EqualValues(t, 100, *stats.Interfaces[1].RxDropped, label+".Net.RxDropped")
	assert.EqualValues(t, 100, *stats.Interfaces[1].TxBytes, label+".Net.TxBytes")
	assert.EqualValues(t, 100, *stats.Interfaces[1].TxErrors, label+".Net.TxErrors")
	assert.EqualValues(t, 100, *stats.Interfaces[1].TxDropped, label+".Net.TxDropped")

}

func checkCPUStats(t *testing.T, label string, seed int, stats *statsapi.CPUStats) {
	require.NotNil(t, stats.Time, label+".CPU.Time")
	require.NotNil(t, stats.UsageNanoCores, label+".CPU.UsageNanoCores")
	require.NotNil(t, stats.UsageNanoCores, label+".CPU.UsageCoreSeconds")
	assert.EqualValues(t, testTime(timestamp, seed).Unix(), stats.Time.Time.Unix(), label+".CPU.Time")
	assert.EqualValues(t, seed+offsetCPUUsageCores, *stats.UsageNanoCores, label+".CPU.UsageCores")
	assert.EqualValues(t, seed+offsetCPUUsageCoreSeconds, *stats.UsageCoreNanoSeconds, label+".CPU.UsageCoreSeconds")
	checkPSIStats(t, label+".CPU", seed, stats.PSI)
}

func checkMemoryStats(t *testing.T, label string, seed int, info cadvisorapi.ContainerInfo, stats *statsapi.MemoryStats) {
	assert.EqualValues(t, testTime(timestamp, seed).Unix(), stats.Time.Time.Unix(), label+".Mem.Time")
	assert.EqualValues(t, seed+offsetMemUsageBytes, *stats.UsageBytes, label+".Mem.UsageBytes")
	assert.EqualValues(t, seed+offsetMemWorkingSetBytes, *stats.WorkingSetBytes, label+".Mem.WorkingSetBytes")
	assert.EqualValues(t, seed+offsetMemRSSBytes, *stats.RSSBytes, label+".Mem.RSSBytes")
	assert.EqualValues(t, seed+offsetMemPageFaults, *stats.PageFaults, label+".Mem.PageFaults")
	assert.EqualValues(t, seed+offsetMemMajorPageFaults, *stats.MajorPageFaults, label+".Mem.MajorPageFaults")
	if !info.Spec.HasMemory || isMemoryUnlimited(info.Spec.Memory.Limit) {
		assert.Nil(t, stats.AvailableBytes, label+".Mem.AvailableBytes")
	} else {
		expected := info.Spec.Memory.Limit - *stats.WorkingSetBytes
		assert.EqualValues(t, expected, *stats.AvailableBytes, label+".Mem.AvailableBytes")
	}
	checkPSIStats(t, label+".Mem", seed, stats.PSI)
}

func checkIOStats(t *testing.T, label string, seed int, info cadvisorapi.ContainerInfo, stats *statsapi.IOStats) {
	if utilfeature.DefaultFeatureGate.Enabled(features.KubeletPSI) {
		assert.EqualValues(t, testTime(timestamp, seed).Unix(), stats.Time.Time.Unix(), label+".Mem.Time")
		checkPSIStats(t, label+".IO", seed, stats.PSI)
	}
}

func checkPSIStats(t *testing.T, label string, seed int, stats *statsapi.PSIStats) {
	if utilfeature.DefaultFeatureGate.Enabled(features.KubeletPSI) {
		require.NotNil(t, stats, label+".PSI")
		assert.EqualValues(t, seed+offsetPSIDataTotal, stats.Full.Total, label+".PSI.Full.Total")
		assert.InDelta(t, 10, stats.Full.Avg10, 0.01, label+".PSI.Full.Avg10")
		assert.InDelta(t, 10, stats.Full.Avg60, 0.01, label+".PSI.Full.Avg60")
		assert.InDelta(t, 10, stats.Full.Avg300, 0.01, label+".PSI.Full.Avg300")
		assert.EqualValues(t, seed+offsetPSIDataTotal, stats.Some.Total, label+".PSI.Some.Total")
		assert.InDelta(t, 10, stats.Some.Avg10, 0.01, label+".PSI.Some.Avg10")
		assert.InDelta(t, 10, stats.Some.Avg60, 0.01, label+".PSI.Some.Avg60")
		assert.InDelta(t, 10, stats.Some.Avg300, 0.01, label+".PSI.Some.Avg300")
	}
}

func checkSwapStats(t *testing.T, label string, seed int, info cadvisorapi.ContainerInfo, stats *statsapi.SwapStats) {
	label += ".Swap"

	assert.EqualValues(t, testTime(timestamp, seed).Unix(), stats.Time.Time.Unix(), label+".Time")
	assert.EqualValues(t, seed+offsetMemSwapUsageBytes, *stats.SwapUsageBytes, label+".SwapUsageBytes")

	if !info.Spec.HasMemory || isMemoryUnlimited(info.Spec.Memory.SwapLimit) {
		assert.Nil(t, stats.SwapAvailableBytes, label+".SwapAvailableBytes")
	} else {
		expected := info.Spec.Memory.Limit - *stats.SwapUsageBytes
		assert.EqualValues(t, expected, *stats.SwapAvailableBytes, label+".AvailableBytes")
	}
}

func checkFsStats(t *testing.T, label string, seed int, stats *statsapi.FsStats) {
	assert.EqualValues(t, seed+offsetFsCapacity, *stats.CapacityBytes, label+".CapacityBytes")
	assert.EqualValues(t, seed+offsetFsAvailable, *stats.AvailableBytes, label+".AvailableBytes")
	assert.EqualValues(t, seed+offsetFsInodes, *stats.Inodes, label+".Inodes")
	assert.EqualValues(t, seed+offsetFsInodesFree, *stats.InodesFree, label+".InodesFree")
}

func checkContainersSwapStats(t *testing.T, podStats statsapi.PodStats, containerStats ...cadvisorapi.ContainerInfo) {
	if runtime.GOOS != "linux" {
		return
	}

	podContainers := make(map[string]struct{}, len(podStats.Containers))
	for _, container := range podStats.Containers {
		podContainers[container.Name] = struct{}{}
	}

	for _, container := range containerStats {
		found := false
		containerName := container.Spec.Labels["io.kubernetes.container.name"]
		for _, containerPodStats := range podStats.Containers {
			if containerPodStats.Name == containerName {
				assert.Equal(t, container.Stats[0].Memory.Swap, *containerPodStats.Swap.SwapUsageBytes)
				found = true
			}
		}
		assert.True(t, found, "container %s not found in pod stats", container.Spec.Labels["io.kubernetes.container.name"])
		delete(podContainers, containerName)
	}

	var missingContainerNames []string
	for containerName := range podContainers {
		missingContainerNames = append(missingContainerNames, containerName)
	}
	assert.Emptyf(t, podContainers, "containers not found in pod stats: %v", strings.Join(missingContainerNames, " "))
	if len(missingContainerNames) > 0 {
		assert.FailNow(t, "containers not found in pod stats")
	}
}

func checkEphemeralStats(t *testing.T, label string, containerSeeds []int, volumeSeeds []int, containerLogStats []*volume.Metrics, stats *statsapi.FsStats) {
	var usedBytes, inodeUsage int
	for _, cseed := range containerSeeds {
		usedBytes += cseed + offsetFsBaseUsageBytes
		inodeUsage += cseed + offsetFsInodeUsage
		// If containerLogStats is nil, then the log stats calculated from cAdvisor
		// information is used. Since it's Total - Base, and these values are
		// set to the offset, we can use the calculated difference in the offset
		// to account for this.
		if containerLogStats == nil {
			usedBytes += offsetFsTotalUsageBytes - offsetFsBaseUsageBytes
		}
	}
	for _, vseed := range volumeSeeds {
		usedBytes += vseed + offsetFsUsage
		inodeUsage += vseed + offsetFsInodeUsage
	}
	for _, logStats := range containerLogStats {
		usedBytes += int(logStats.Used.Value())
		inodeUsage += int(logStats.InodesUsed.Value())
	}
	assert.EqualValues(t, usedBytes, int(*stats.UsedBytes), label+".UsedBytes")
	assert.EqualValues(t, inodeUsage, int(*stats.InodesUsed), label+".InodesUsed")
}

type fakeResourceAnalyzer struct {
	podVolumeStats serverstats.PodVolumeStats
}

func (o *fakeResourceAnalyzer) Start(context.Context)                                {}
func (o *fakeResourceAnalyzer) Get(context.Context, bool) (*statsapi.Summary, error) { return nil, nil }
func (o *fakeResourceAnalyzer) GetCPUAndMemoryStats(context.Context) (*statsapi.Summary, error) {
	return nil, nil
}
func (o *fakeResourceAnalyzer) GetPodVolumeStats(uid types.UID) (serverstats.PodVolumeStats, bool) {
	return o.podVolumeStats, true
}

type fakeContainerStatsProvider struct {
	device      string
	imageFs     *statsapi.FsStats
	containerFs *statsapi.FsStats
	podStats    *statsapi.PodStats
}

func (p fakeContainerStatsProvider) ListPodStats(context.Context) ([]statsapi.PodStats, error) {
	return nil, fmt.Errorf("not implemented")
}

func (p fakeContainerStatsProvider) ListPodStatsAndUpdateCPUNanoCoreUsage(context.Context) ([]statsapi.PodStats, error) {
	return nil, fmt.Errorf("not implemented")
}

func (p fakeContainerStatsProvider) PodCPUAndMemoryStats(context.Context, *v1.Pod, *kubecontainer.PodStatus) (*statsapi.PodStats, error) {
	if p.podStats != nil {
		return p.podStats, nil
	}
	return nil, fmt.Errorf("no podStats set")
}

func (p fakeContainerStatsProvider) PodSwapStats(ctx context.Context, pod *v1.Pod, podStatus *kubecontainer.PodStatus) (*statsapi.PodStats, error) {
	return p.PodCPUAndMemoryStats(ctx, pod, podStatus)
}

func (p fakeContainerStatsProvider) ListPodCPUAndMemoryStats(context.Context) ([]statsapi.PodStats, error) {
	return nil, fmt.Errorf("not implemented")
}

func (p fakeContainerStatsProvider) ImageFsStats(context.Context) (*statsapi.FsStats, *statsapi.FsStats, error) {
	return p.imageFs, p.containerFs, nil
}

func (p fakeContainerStatsProvider) ImageFsDevice(context.Context) (string, error) {
	return p.device, nil
}
