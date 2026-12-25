/*
Copyright 2021 The Kubernetes Authors.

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
	"reflect"
	"testing"
	"time"

	"github.com/Microsoft/hnslib"
	cadvisorapi "github.com/google/cadvisor/lib/model"
	"github.com/stretchr/testify/assert"
	"k8s.io/apimachinery/pkg/api/resource"
	v1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	runtimeapi "k8s.io/cri-api/pkg/apis/runtime/v1"
	"k8s.io/ktesting"
	statsapi "k8s.io/kubelet/pkg/apis/stats/v1alpha1"
	kubecontainertest "k8s.io/kubernetes/pkg/kubelet/container/testing"
	"k8s.io/kubernetes/pkg/kubelet/kuberuntime"
	"k8s.io/kubernetes/pkg/kubelet/winstats"
	"k8s.io/kubernetes/pkg/volume"
	testingclock "k8s.io/utils/clock/testing"
	"k8s.io/utils/ptr"
)

type fakeNetworkStatsProvider struct {
	containers []containerStats
}

// NetworkStats holds the network statistics for a container
type fakeNetworkStats struct {
	BytesReceived          uint64
	BytesSent              uint64
	PacketsReceived        uint64
	PacketsSent            uint64
	DroppedPacketsIncoming uint64
	DroppedPacketsOutgoing uint64
	EndpointId             string
	InstanceId             string
}

type fakeContainerProperties struct {
	ID string
}
type containerStats struct {
	container fakeContainerProperties
	hcsStats  []fakeNetworkStats
}

func (s fakeNetworkStatsProvider) GetHNSEndpointStats(endpointName string) (*hnslib.HNSEndpointStats, error) {
	eps := hnslib.HNSEndpointStats{}
	for _, c := range s.containers {
		for _, stat := range c.hcsStats {
			if endpointName == stat.InstanceId {
				eps = hnslib.HNSEndpointStats{
					EndpointID:      stat.EndpointId,
					BytesSent:       stat.BytesSent,
					BytesReceived:   stat.BytesReceived,
					PacketsReceived: stat.PacketsReceived,
					PacketsSent:     stat.PacketsSent,
				}
			}
		}
	}

	return &eps, nil
}

func (s fakeNetworkStatsProvider) HNSListEndpointRequest() ([]hnslib.HNSEndpoint, error) {
	uniqueEndpoints := map[string]*hnslib.HNSEndpoint{}

	for _, c := range s.containers {
		for _, stat := range c.hcsStats {
			e, found := uniqueEndpoints[stat.EndpointId]
			if found {
				// add the container
				e.SharedContainers = append(e.SharedContainers, c.container.ID)
				continue
			}

			uniqueEndpoints[stat.EndpointId] = &hnslib.HNSEndpoint{
				Name:             stat.EndpointId,
				Id:               stat.EndpointId,
				SharedContainers: []string{c.container.ID},
			}
		}
	}

	eps := []hnslib.HNSEndpoint{}
	for _, ep := range uniqueEndpoints {
		eps = append(eps, *ep)
	}

	return eps, nil
}

func Test_criStatsProvider_listContainerNetworkStats(t *testing.T) {
	fakeClock := testingclock.NewFakeClock(time.Time{})
	tests := []struct {
		name    string
		fields  fakeNetworkStatsProvider
		want    map[string]*statsapi.NetworkStats
		wantErr bool
		skipped bool
	}{
		{
			name: "basic example",
			fields: fakeNetworkStatsProvider{
				containers: []containerStats{
					{
						container: fakeContainerProperties{
							ID: "c1",
						}, hcsStats: []fakeNetworkStats{
							{
								BytesReceived: 1,
								BytesSent:     10,
								EndpointId:    "test",
								InstanceId:    "test",
							},
						},
					},
					{
						container: fakeContainerProperties{
							ID: "c2",
						}, hcsStats: []fakeNetworkStats{
							{
								BytesReceived: 2,
								BytesSent:     20,
								EndpointId:    "test2",
								InstanceId:    "test2",
							},
						},
					},
				},
			},
			want: map[string]*statsapi.NetworkStats{
				"c1": {
					Time: v1.NewTime(fakeClock.Now()),
					InterfaceStats: statsapi.InterfaceStats{
						Name:    "test",
						RxBytes: ptr.To[uint64](1),
						TxBytes: ptr.To[uint64](10),
					},
					Interfaces: []statsapi.InterfaceStats{
						{
							Name:    "test",
							RxBytes: ptr.To[uint64](1),

							TxBytes: ptr.To[uint64](10),
						},
					},
				},
				"c2": {
					Time: v1.Time{},
					InterfaceStats: statsapi.InterfaceStats{
						Name:    "test2",
						RxBytes: ptr.To[uint64](2),
						TxBytes: ptr.To[uint64](20),
					},
					Interfaces: []statsapi.InterfaceStats{
						{
							Name:    "test2",
							RxBytes: ptr.To[uint64](2),
							TxBytes: ptr.To[uint64](20),
						},
					},
				},
			},
			wantErr: false,
		},
		{
			name: "multiple containers same endpoint",
			fields: fakeNetworkStatsProvider{
				containers: []containerStats{
					{
						container: fakeContainerProperties{
							ID: "c1",
						}, hcsStats: []fakeNetworkStats{
							{
								BytesReceived: 1,
								BytesSent:     10,
								EndpointId:    "test",
								InstanceId:    "test",
							},
						},
					},
					{
						container: fakeContainerProperties{
							ID: "c2",
						}, hcsStats: []fakeNetworkStats{
							{
								BytesReceived: 2,
								BytesSent:     20,
								EndpointId:    "test2",
								InstanceId:    "test2",
							},
						},
					},
					{
						container: fakeContainerProperties{
							ID: "c3",
						}, hcsStats: []fakeNetworkStats{
							{
								BytesReceived: 3,
								BytesSent:     30,
								EndpointId:    "test2",
								InstanceId:    "test3",
							},
						},
					},
				},
			},
			want: map[string]*statsapi.NetworkStats{
				"c1": {
					Time: v1.NewTime(fakeClock.Now()),
					InterfaceStats: statsapi.InterfaceStats{
						Name:    "test",
						RxBytes: ptr.To[uint64](1),
						TxBytes: ptr.To[uint64](10),
					},
					Interfaces: []statsapi.InterfaceStats{
						{
							Name:    "test",
							RxBytes: ptr.To[uint64](1),

							TxBytes: ptr.To[uint64](10),
						},
					},
				},
				"c2": {
					Time: v1.Time{},
					InterfaceStats: statsapi.InterfaceStats{
						Name:    "test2",
						RxBytes: ptr.To[uint64](2),
						TxBytes: ptr.To[uint64](20),
					},
					Interfaces: []statsapi.InterfaceStats{
						{
							Name:    "test2",
							RxBytes: ptr.To[uint64](2),
							TxBytes: ptr.To[uint64](20),
						},
					},
				},
				"c3": {
					Time: v1.Time{},
					InterfaceStats: statsapi.InterfaceStats{
						Name:    "test2",
						RxBytes: ptr.To[uint64](2),
						TxBytes: ptr.To[uint64](20),
					},
					Interfaces: []statsapi.InterfaceStats{
						{
							Name:    "test2",
							RxBytes: ptr.To[uint64](2),
							TxBytes: ptr.To[uint64](20),
						},
					},
				},
			},
			wantErr: false,
		},
		{
			name: "multiple stats instances of same interface only picks up first",
			fields: fakeNetworkStatsProvider{
				containers: []containerStats{
					{
						container: fakeContainerProperties{
							ID: "c1",
						}, hcsStats: []fakeNetworkStats{
							{
								BytesReceived: 1,
								BytesSent:     10,
								EndpointId:    "test",
								InstanceId:    "test",
							},
							{
								BytesReceived: 3,
								BytesSent:     30,
								EndpointId:    "test",
								InstanceId:    "test3",
							},
						},
					},
					{
						container: fakeContainerProperties{
							ID: "c2",
						}, hcsStats: []fakeNetworkStats{
							{
								BytesReceived: 2,
								BytesSent:     20,
								EndpointId:    "test2",
								InstanceId:    "test2",
							},
						},
					},
				},
			},
			want: map[string]*statsapi.NetworkStats{
				"c1": {
					Time: v1.NewTime(fakeClock.Now()),
					InterfaceStats: statsapi.InterfaceStats{
						Name:    "test",
						RxBytes: ptr.To[uint64](1),
						TxBytes: ptr.To[uint64](10),
					},
					Interfaces: []statsapi.InterfaceStats{
						{
							Name:    "test",
							RxBytes: ptr.To[uint64](1),

							TxBytes: ptr.To[uint64](10),
						},
					},
				},
				"c2": {
					Time: v1.Time{},
					InterfaceStats: statsapi.InterfaceStats{
						Name:    "test2",
						RxBytes: ptr.To[uint64](2),
						TxBytes: ptr.To[uint64](20),
					},
					Interfaces: []statsapi.InterfaceStats{
						{
							Name:    "test2",
							RxBytes: ptr.To[uint64](2),
							TxBytes: ptr.To[uint64](20),
						},
					},
				},
			},
			wantErr: false,
		},
		{
			name: "multiple endpoints per container",
			fields: fakeNetworkStatsProvider{
				containers: []containerStats{
					{
						container: fakeContainerProperties{
							ID: "c1",
						}, hcsStats: []fakeNetworkStats{
							{
								BytesReceived: 1,
								BytesSent:     10,
								EndpointId:    "test",
								InstanceId:    "test",
							},
							{
								BytesReceived: 3,
								BytesSent:     30,
								EndpointId:    "test3",
								InstanceId:    "test3",
							},
						},
					},
					{
						container: fakeContainerProperties{
							ID: "c2",
						}, hcsStats: []fakeNetworkStats{
							{
								BytesReceived: 2,
								BytesSent:     20,
								EndpointId:    "test2",
								InstanceId:    "test2",
							},
						},
					},
				},
			},
			want: map[string]*statsapi.NetworkStats{
				"c1": {
					Time: v1.NewTime(fakeClock.Now()),
					InterfaceStats: statsapi.InterfaceStats{
						Name:    "test",
						RxBytes: ptr.To[uint64](1),
						TxBytes: ptr.To[uint64](10),
					},
					Interfaces: []statsapi.InterfaceStats{
						{
							Name:    "test",
							RxBytes: ptr.To[uint64](1),

							TxBytes: ptr.To[uint64](10),
						},
						{
							Name:    "test3",
							RxBytes: ptr.To[uint64](3),

							TxBytes: ptr.To[uint64](30),
						},
					},
				},
				"c2": {
					Time: v1.Time{},
					InterfaceStats: statsapi.InterfaceStats{
						Name:    "test2",
						RxBytes: ptr.To[uint64](2),
						TxBytes: ptr.To[uint64](20),
					},
					Interfaces: []statsapi.InterfaceStats{
						{
							Name:    "test2",
							RxBytes: ptr.To[uint64](2),
							TxBytes: ptr.To[uint64](20),
						},
					},
				},
			},
			wantErr: false,
			skipped: true,
		},
	}
	logger, _ := ktesting.NewTestContext(t)
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// TODO: Remove skip once https://github.com/kubernetes/kubernetes/issues/116692 is fixed.
			if tt.skipped {
				t.Skip("Test temporarily skipped.")
			}
			p := &criStatsProvider{
				windowsNetworkStatsProvider: fakeNetworkStatsProvider{
					containers: tt.fields.containers,
				},
				clock: fakeClock,
			}
			got, err := p.listContainerNetworkStats(logger)
			if (err != nil) != tt.wantErr {
				t.Errorf("listContainerNetworkStats() error = %v, wantErr %v", err, tt.wantErr)
				return
			}
			if !reflect.DeepEqual(got, tt.want) {
				t.Errorf("listContainerNetworkStats() got = %v, want %v", got, tt.want)
			}
		})
	}
}

func Test_criStatsProvider_makeWinContainerStats(t *testing.T) {
	fakeClock := testingclock.NewFakeClock(time.Time{})
	containerStartTime := fakeClock.Now()

	cpuUsageTimestamp := int64(555555)
	cpuUsageNanoSeconds := uint64(0x123456)
	cpuUsageNanoCores := uint64(0x4000)
	memoryUsageTimestamp := int64(666666)
	memoryUsageWorkingSetBytes := uint64(0x11223344)
	memoryUsageAvailableBytes := uint64(0x55667788)
	memoryCommitBytes := uint64(0x99AABBCC)
	memoryUsagePageFaults := uint64(200)
	logStatsUsed := uint64(5000)
	logStatsInodesUsed := uint64(5050)

	// getPodContainerLogStats is called during makeWindowsContainerStats to populate ContainerStats.Logs
	c0LogStats := &volume.Metrics{
		Used:       resource.NewQuantity(int64(logStatsUsed), resource.BinarySI),
		InodesUsed: resource.NewQuantity(int64(logStatsInodesUsed), resource.BinarySI),
	}
	fakeStats := map[string]*volume.Metrics{
		kuberuntime.BuildContainerLogsDirectory(testPodLogDirectory, "sb0-ns", "sb0-name", types.UID("sb0-uid"), "c0"): c0LogStats,
	}
	fakeOS := &kubecontainertest.FakeOS{}
	fakeHostStatsProvider := NewFakeHostStatsProviderWithData(fakeStats, fakeOS)

	p := &criStatsProvider{
		clock:             fakeClock,
		hostStatsProvider: fakeHostStatsProvider,
	}

	inputStats := &runtimeapi.WindowsContainerStats{
		Attributes: &runtimeapi.ContainerAttributes{
			Metadata: &runtimeapi.ContainerMetadata{
				Name: "c0",
			},
		},
		Cpu: &runtimeapi.WindowsCpuUsage{
			Timestamp: cpuUsageTimestamp,
			UsageCoreNanoSeconds: &runtimeapi.UInt64Value{
				Value: cpuUsageNanoSeconds,
			},
			UsageNanoCores: &runtimeapi.UInt64Value{
				Value: cpuUsageNanoCores,
			},
		},
		Memory: &runtimeapi.WindowsMemoryUsage{
			Timestamp: memoryUsageTimestamp,
			AvailableBytes: &runtimeapi.UInt64Value{
				Value: memoryUsageAvailableBytes,
			},
			WorkingSetBytes: &runtimeapi.UInt64Value{
				Value: memoryUsageWorkingSetBytes,
			},
			CommitMemoryBytes: &runtimeapi.UInt64Value{
				Value: memoryCommitBytes,
			},
			PageFaults: &runtimeapi.UInt64Value{
				Value: memoryUsagePageFaults,
			},
		},
	}

	inputContainer := &runtimeapi.Container{
		CreatedAt: containerStartTime.Unix(),
		Metadata: &runtimeapi.ContainerMetadata{
			Name: "c0",
		},
	}

	inputRootFsInfo := &cadvisorapi.FsInfo{}

	// Used by the getPodContainerLogStats() call in makeWinContainerStats()
	inputPodSandboxMetadata := &runtimeapi.PodSandboxMetadata{
		Namespace: "sb0-ns",
		Name:      "sb0-name",
		Uid:       "sb0-uid",
	}

	logger, _ := ktesting.NewTestContext(t)
	got, err := p.makeWinContainerStats(logger, inputStats, inputContainer, inputRootFsInfo, make(map[string]*cadvisorapi.FsInfo), inputPodSandboxMetadata)

	expected := &statsapi.ContainerStats{
		Name:      "c0",
		StartTime: v1.NewTime(time.Unix(0, containerStartTime.Unix())),
		CPU: &statsapi.CPUStats{
			Time:                 v1.NewTime(time.Unix(0, cpuUsageTimestamp)),
			UsageNanoCores:       ptr.To[uint64](cpuUsageNanoCores),
			UsageCoreNanoSeconds: ptr.To[uint64](cpuUsageNanoSeconds),
		},
		Memory: &statsapi.MemoryStats{
			Time:            v1.NewTime(time.Unix(0, memoryUsageTimestamp)),
			AvailableBytes:  ptr.To[uint64](memoryUsageAvailableBytes),
			UsageBytes:      ptr.To[uint64](memoryCommitBytes),
			WorkingSetBytes: ptr.To[uint64](memoryUsageWorkingSetBytes),
			PageFaults:      ptr.To[uint64](memoryUsagePageFaults),
		},
		Rootfs: &statsapi.FsStats{},
		Logs: &statsapi.FsStats{
			Time:       c0LogStats.Time,
			UsedBytes:  ptr.To[uint64](logStatsUsed),
			InodesUsed: ptr.To[uint64](logStatsInodesUsed),
		},
	}

	if err != nil {
		t.Fatalf("makeWinContainerStats() error = %v, expected no error", err)
	}

	if !reflect.DeepEqual(got.CPU, expected.CPU) {
		t.Errorf("makeWinContainerStats() CPU = %v, expected %v", got.CPU, expected.CPU)
	}

	if !reflect.DeepEqual(got.Memory, expected.Memory) {
		t.Errorf("makeWinContainerStats() Memory = %v, want %v", got.Memory, expected.Memory)
	}

	if !reflect.DeepEqual(got.Rootfs, expected.Rootfs) {
		t.Errorf("makeWinContainerStats() Rootfs = %v, want %v", got.Rootfs, expected.Rootfs)
	}

	// Log stats contain pointers to calculated resource values so we cannot use DeepEqual here
	assert.Equal(t, *got.Logs.UsedBytes, logStatsUsed, "Logs.UsedBytes does not match expected value")
	assert.Equal(t, *got.Logs.InodesUsed, logStatsInodesUsed, "Logs.InodesUsed does not match expected value")
}

func TestMakeWinContainerStatsCommittedMemory(t *testing.T) {
	tests := []struct {
		name           string
		memory         *runtimeapi.WindowsMemoryUsage
		wantUsageBytes *uint64
	}{
		{
			name: "committed memory differs from working set",
			memory: &runtimeapi.WindowsMemoryUsage{
				CommitMemoryBytes: &runtimeapi.UInt64Value{Value: 200},
				WorkingSetBytes:   &runtimeapi.UInt64Value{Value: 100},
			},
			wantUsageBytes: ptr.To[uint64](200),
		},
		{
			name: "missing committed memory",
			memory: &runtimeapi.WindowsMemoryUsage{
				WorkingSetBytes: &runtimeapi.UInt64Value{Value: 100},
			},
		},
		{
			name: "zero committed memory",
			memory: &runtimeapi.WindowsMemoryUsage{
				CommitMemoryBytes: &runtimeapi.UInt64Value{Value: 0},
				WorkingSetBytes:   &runtimeapi.UInt64Value{Value: 100},
			},
			wantUsageBytes: ptr.To[uint64](0),
		},
		{
			name: "missing memory stats",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			logStats := map[string]*volume.Metrics{
				kuberuntime.BuildContainerLogsDirectory(testPodLogDirectory, "namespace", "pod", types.UID("uid"), "container"): {
					Used:       resource.NewQuantity(0, resource.BinarySI),
					InodesUsed: resource.NewQuantity(0, resource.BinarySI),
				},
			}
			p := &criStatsProvider{
				hostStatsProvider: NewFakeHostStatsProviderWithData(logStats, &kubecontainertest.FakeOS{}),
			}
			stats := &runtimeapi.WindowsContainerStats{
				Attributes: &runtimeapi.ContainerAttributes{
					Metadata: &runtimeapi.ContainerMetadata{Name: "container"},
				},
				Memory: tc.memory,
			}
			t.Run("CPU and memory stats", func(t *testing.T) {
				got := p.makeWinContainerCPUAndMemoryStats(stats, time.Unix(123, 0))
				assert.Equal(t, tc.wantUsageBytes, got.Memory.UsageBytes)
			})
			t.Run("full stats", func(t *testing.T) {
				logger, _ := ktesting.NewTestContext(t)
				got, err := p.makeWinContainerStats(logger, stats,
					&runtimeapi.Container{Metadata: &runtimeapi.ContainerMetadata{Name: "container"}},
					&cadvisorapi.FsInfo{}, map[string]*cadvisorapi.FsInfo{},
					&runtimeapi.PodSandboxMetadata{Namespace: "namespace", Name: "pod", Uid: "uid"})
				if err != nil {
					t.Fatal(err)
				}
				assert.Equal(t, tc.wantUsageBytes, got.Memory.UsageBytes)
			})
		})
	}
}

func TestAddCRIPodNetworkStatsWindows(t *testing.T) {
	ts := time.Unix(1234, 0).UnixNano()
	eth0CRI := &runtimeapi.WindowsNetworkInterfaceUsage{
		Name:    "eth0",
		RxBytes: &runtimeapi.UInt64Value{Value: 100},
		TxBytes: &runtimeapi.UInt64Value{Value: 200},
	}
	eth0Summary := statsapi.InterfaceStats{
		Name:    "eth0",
		RxBytes: new(uint64(100)),
		TxBytes: new(uint64(200)),
	}
	net1CRI := &runtimeapi.WindowsNetworkInterfaceUsage{
		Name:    "net1",
		RxBytes: &runtimeapi.UInt64Value{Value: 300},
		TxBytes: &runtimeapi.UInt64Value{Value: 400},
	}
	net1Summary := statsapi.InterfaceStats{
		Name:    "net1",
		RxBytes: new(uint64(300)),
		TxBytes: new(uint64(400)),
	}

	assert.Equal(t, statsapi.InterfaceStats{}, criInterfaceToWinSummary(nil))

	tests := []struct {
		name  string
		stats *runtimeapi.PodSandboxStats
		want  *statsapi.NetworkStats
	}{
		{
			name:  "nil pod sandbox stats",
			stats: nil,
			want:  nil,
		},
		{
			name:  "nil windows stats",
			stats: &runtimeapi.PodSandboxStats{},
			want:  nil,
		},
		{
			name: "nil network stats",
			stats: &runtimeapi.PodSandboxStats{
				Windows: &runtimeapi.WindowsPodSandboxStats{},
			},
			want: nil,
		},
		{
			name: "nil default interface and empty interfaces",
			stats: &runtimeapi.PodSandboxStats{
				Windows: &runtimeapi.WindowsPodSandboxStats{
					Network: &runtimeapi.WindowsNetworkUsage{
						Timestamp: ts,
					},
				},
			},
			want: &statsapi.NetworkStats{
				Time:       v1.NewTime(time.Unix(0, ts)),
				Interfaces: []statsapi.InterfaceStats{},
			},
		},
		{
			name: "nil default interface with nil and populated interfaces",
			stats: &runtimeapi.PodSandboxStats{
				Windows: &runtimeapi.WindowsPodSandboxStats{
					Network: &runtimeapi.WindowsNetworkUsage{
						Timestamp:  ts,
						Interfaces: []*runtimeapi.WindowsNetworkInterfaceUsage{nil, net1CRI},
					},
				},
			},
			want: &statsapi.NetworkStats{
				Time:       v1.NewTime(time.Unix(0, ts)),
				Interfaces: []statsapi.InterfaceStats{net1Summary},
			},
		},
		{
			name: "populated default interface with nil and populated interfaces",
			stats: &runtimeapi.PodSandboxStats{
				Windows: &runtimeapi.WindowsPodSandboxStats{
					Network: &runtimeapi.WindowsNetworkUsage{
						Timestamp:        ts,
						DefaultInterface: eth0CRI,
						Interfaces:       []*runtimeapi.WindowsNetworkInterfaceUsage{eth0CRI, nil, net1CRI},
					},
				},
			},
			want: &statsapi.NetworkStats{
				Time:           v1.NewTime(time.Unix(0, ts)),
				InterfaceStats: eth0Summary,
				Interfaces:     []statsapi.InterfaceStats{eth0Summary, net1Summary},
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ps := &statsapi.PodStats{}
			addCRIPodNetworkStats(ps, tc.stats)
			assert.Equal(t, tc.want, ps.Network)
		})
	}
}

func Test_maxWindowsUsageNanoCores(t *testing.T) {
	want := uint64(winstats.ProcessorCount()) * uint64(time.Second/time.Nanosecond)
	if got := maxWindowsUsageNanoCores(); got != want {
		t.Errorf("maxWindowsUsageNanoCores() = %d, want %d", got, want)
	}

	orig := getWindowsProcessorCount
	defer func() { getWindowsProcessorCount = orig }()

	tests := []struct {
		name  string
		procs int
		want  uint64
	}{
		{name: "zero processors returns 0", procs: 0, want: 0},
		{name: "negative processors returns 0", procs: -1, want: 0},
		{name: "custom 4 processors", procs: 4, want: 4_000_000_000},
		{name: "multi-group 128 processors", procs: 128, want: 128_000_000_000},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			getWindowsProcessorCount = func() int { return tt.procs }
			if got := maxWindowsUsageNanoCores(); got != tt.want {
				t.Errorf("maxWindowsUsageNanoCores() with procs=%d = %d, want %d", tt.procs, got, tt.want)
			}
		})
	}
}

func Test_capWindowsUsageNanoCores(t *testing.T) {
	orig := getWindowsProcessorCount
	defer func() { getWindowsProcessorCount = orig }()

	tests := []struct {
		name  string
		procs int
		in    *uint64
		want  *uint64
	}{
		{name: "nil input is returned unchanged", procs: 4, in: nil, want: nil},
		{name: "usage under capacity is untouched", procs: 4, in: ptr.To[uint64](1), want: ptr.To[uint64](1)},
		{name: "usage exactly at capacity is untouched", procs: 4, in: ptr.To[uint64](4_000_000_000), want: ptr.To[uint64](4_000_000_000)},
		{name: "usage above capacity is capped to node capacity", procs: 4, in: ptr.To[uint64](5_000_000_000), want: ptr.To[uint64](4_000_000_000)},
		{name: "zero processor count leaves value unclamped", procs: 0, in: ptr.To[uint64](5_000_000_000), want: ptr.To[uint64](5_000_000_000)},
		{name: "negative processor count leaves value unclamped", procs: -1, in: ptr.To[uint64](5_000_000_000), want: ptr.To[uint64](5_000_000_000)},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			getWindowsProcessorCount = func() int { return tt.procs }
			got := capWindowsUsageNanoCores(tt.in)
			if !reflect.DeepEqual(got, tt.want) {
				t.Errorf("capWindowsUsageNanoCores(%v) with procs=%d = %v, want %v", tt.in, tt.procs, got, tt.want)
			}
		})
	}
}

// Test_criStatsProvider_makeWinContainerStats_capsUsageNanoCores verifies that an
// implausible usageNanoCores reported by the CRI runtime (larger than the node's total
// CPU capacity) is clamped before it reaches /stats/summary. See
// https://github.com/kubernetes/kubernetes/issues/134253.
func Test_criStatsProvider_makeWinContainerStats_capsUsageNanoCores(t *testing.T) {
	fakeOS := &kubecontainertest.FakeOS{}
	fakeHostStatsProvider := NewFakeHostStatsProviderWithData(map[string]*volume.Metrics{}, fakeOS)
	p := &criStatsProvider{
		clock:             testingclock.NewFakeClock(time.Time{}),
		hostStatsProvider: fakeHostStatsProvider,
	}

	capacity := maxWindowsUsageNanoCores()
	over := capacity + 1_000_000_000

	inputStats := &runtimeapi.WindowsContainerStats{
		Attributes: &runtimeapi.ContainerAttributes{
			Metadata: &runtimeapi.ContainerMetadata{Name: "c0"},
		},
		Cpu: &runtimeapi.WindowsCpuUsage{
			UsageNanoCores: &runtimeapi.UInt64Value{Value: over},
		},
		Memory: &runtimeapi.WindowsMemoryUsage{},
	}
	inputContainer := &runtimeapi.Container{
		CreatedAt: time.Now().Unix(),
		Metadata:  &runtimeapi.ContainerMetadata{Name: "c0"},
	}
	inputPodSandboxMetadata := &runtimeapi.PodSandboxMetadata{
		Namespace: "sb0-ns",
		Name:      "sb0-name",
		Uid:       "sb0-uid",
	}

	logger, _ := ktesting.NewTestContext(t)
	got, err := p.makeWinContainerStats(logger, inputStats, inputContainer, &cadvisorapi.FsInfo{}, make(map[string]*cadvisorapi.FsInfo), inputPodSandboxMetadata)
	if err != nil {
		t.Fatalf("makeWinContainerStats() error = %v, expected no error", err)
	}
	if got.CPU == nil || got.CPU.UsageNanoCores == nil {
		t.Fatalf("makeWinContainerStats() CPU.UsageNanoCores = nil, expected capped value")
	}
	if want := capacity; *got.CPU.UsageNanoCores != want {
		t.Errorf("makeWinContainerStats() CPU.UsageNanoCores = %d, want capped to %d", *got.CPU.UsageNanoCores, want)
	}
}

// Test_criStatsProvider_makeWinContainerCPUAndMemoryStats_capsUsageNanoCores verifies
// that the lightweight resource-metrics path also clamps an implausible
// usageNanoCores reported by the CRI runtime. See
// https://github.com/kubernetes/kubernetes/issues/134253.
func Test_criStatsProvider_makeWinContainerCPUAndMemoryStats_capsUsageNanoCores(t *testing.T) {
	capacity := maxWindowsUsageNanoCores()
	over := capacity + 1_000_000_000
	cs := &runtimeapi.WindowsContainerStats{
		Attributes: &runtimeapi.ContainerAttributes{
			Metadata: &runtimeapi.ContainerMetadata{Name: "c0"},
		},
		Cpu: &runtimeapi.WindowsCpuUsage{
			Timestamp:            int64(100),
			UsageCoreNanoSeconds: &runtimeapi.UInt64Value{Value: uint64(1000)},
			UsageNanoCores:       &runtimeapi.UInt64Value{Value: over},
		},
		Memory: &runtimeapi.WindowsMemoryUsage{},
	}
	got := (&criStatsProvider{clock: testingclock.NewFakeClock(time.Time{})}).makeWinContainerCPUAndMemoryStats(cs, time.Unix(0, 0))
	if got.CPU == nil || got.CPU.UsageNanoCores == nil {
		t.Fatalf("makeWinContainerCPUAndMemoryStats() CPU.UsageNanoCores = nil, expected capped value")
	}
	if *got.CPU.UsageNanoCores != capacity {
		t.Errorf("makeWinContainerCPUAndMemoryStats() CPU.UsageNanoCores = %d, want %d", *got.CPU.UsageNanoCores, capacity)
	}
}

// Test_criStatsProvider_addCRIPodCPUStats_capsUsageNanoCores verifies that pod-level CPU
// stats produced from the CRI pod sandbox stats also clamp an implausible
// usageNanoCores. See https://github.com/kubernetes/kubernetes/issues/134253.
func Test_criStatsProvider_addCRIPodCPUStats_capsUsageNanoCores(t *testing.T) {
	capacity := maxWindowsUsageNanoCores()
	over := capacity + 1_000_000_000
	criPodStat := &runtimeapi.PodSandboxStats{
		Windows: &runtimeapi.WindowsPodSandboxStats{
			Cpu: &runtimeapi.WindowsCpuUsage{
				Timestamp:      int64(100),
				UsageNanoCores: &runtimeapi.UInt64Value{Value: over},
			},
		},
	}
	ps := &statsapi.PodStats{}
	addCRIPodCPUStats(ps, criPodStat)
	if ps.CPU == nil || ps.CPU.UsageNanoCores == nil {
		t.Fatalf("addCRIPodCPUStats() CPU.UsageNanoCores = nil, expected capped value")
	}
	if *ps.CPU.UsageNanoCores != capacity {
		t.Errorf("addCRIPodCPUStats() CPU.UsageNanoCores = %d, want %d", *ps.CPU.UsageNanoCores, capacity)
	}
}

// Test_criStatsProvider_getContainerUsageNanoCores_capsUsageNanoCores verifies that
// the default (non-PodAndContainerStatsFromCRI) path clamps an implausible
// usageNanoCores. makeContainerStats routes the value through
// getContainerUsageNanoCores, so this closes the gap where the clamp previously
// only applied on the strict-CRI path.
func Test_criStatsProvider_getContainerUsageNanoCores_capsUsageNanoCores(t *testing.T) {
	p := &criStatsProvider{}
	capacity := maxWindowsUsageNanoCores()
	over := capacity + 1_000_000_000

	usage := p.getContainerUsageNanoCores(&runtimeapi.ContainerStats{
		Attributes: &runtimeapi.ContainerAttributes{
			Id:       "c0",
			Metadata: &runtimeapi.ContainerMetadata{Name: "c0"},
		},
		Cpu: &runtimeapi.CpuUsage{UsageNanoCores: &runtimeapi.UInt64Value{Value: over}},
	})
	if usage == nil {
		t.Fatal("getContainerUsageNanoCores() = nil, want capped value")
	}
	if *usage != capacity {
		t.Errorf("getContainerUsageNanoCores() = %d, want capped to %d", *usage, capacity)
	}
}

// Test_criStatsProvider_getAndUpdateContainerUsageNanoCores_capsUsageNanoCores verifies the
// fresh-update default path clamps too.
func Test_criStatsProvider_getAndUpdateContainerUsageNanoCores_capsUsageNanoCores(t *testing.T) {
	p := &criStatsProvider{}
	capacity := maxWindowsUsageNanoCores()
	over := capacity + 1_000_000_000

	logger, _ := ktesting.NewTestContext(t)
	usage := p.getAndUpdateContainerUsageNanoCores(logger, &runtimeapi.ContainerStats{
		Attributes: &runtimeapi.ContainerAttributes{
			Id:       "c0",
			Metadata: &runtimeapi.ContainerMetadata{Name: "c0"},
		},
		Cpu: &runtimeapi.CpuUsage{UsageNanoCores: &runtimeapi.UInt64Value{Value: over}},
	})
	if usage == nil {
		t.Fatal("getAndUpdateContainerUsageNanoCores() = nil, want capped value")
	}
	if *usage != capacity {
		t.Errorf("getAndUpdateContainerUsageNanoCores() = %d, want capped to %d", *usage, capacity)
	}
}

func Test_criStatsProvider_addPodCPUMemoryStats_capsUsageNanoCores(t *testing.T) {
	p := &criStatsProvider{}
	capacity := maxWindowsUsageNanoCores()
	halfPlus := capacity/2 + 500_000_000

	ps := &statsapi.PodStats{}
	c1 := &statsapi.ContainerStats{
		CPU: &statsapi.CPUStats{UsageNanoCores: ptr.To(halfPlus)},
	}
	c2 := &statsapi.ContainerStats{
		CPU: &statsapi.CPUStats{UsageNanoCores: ptr.To(halfPlus)},
	}
	p.addPodCPUMemoryStats(ps, "pod-uid", map[string]cadvisorapi.ContainerInfo{}, c1)
	p.addPodCPUMemoryStats(ps, "pod-uid", map[string]cadvisorapi.ContainerInfo{}, c2)

	if ps.CPU == nil || ps.CPU.UsageNanoCores == nil {
		t.Fatal("addPodCPUMemoryStats() CPU.UsageNanoCores = nil, want capped value")
	}
	if *ps.CPU.UsageNanoCores != capacity {
		t.Errorf("addPodCPUMemoryStats() CPU.UsageNanoCores = %d, want capped to %d", *ps.CPU.UsageNanoCores, capacity)
	}
}
