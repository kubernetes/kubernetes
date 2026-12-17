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

package collectors

import (
	"context"
	"fmt"
	"runtime"
	"strings"
	"testing"
	"time"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	"k8s.io/component-base/metrics/testutil"
	statsapi "k8s.io/kubelet/pkg/apis/stats/v1alpha1"
	"k8s.io/kubernetes/pkg/features"
	summaryprovidertest "k8s.io/kubernetes/pkg/kubelet/server/stats/testing"
	"k8s.io/utils/ptr"
)

func TestCollectResourceMetrics(t *testing.T) {
	// a static timestamp: 2021-06-23 05:11:18.302091597 +0800
	staticTimestamp := time.Unix(0, 1624396278302091597)
	swapTimestamp := staticTimestamp.Add(10 * time.Second)
	testTime := metav1.NewTime(staticTimestamp)
	swapTestTime := metav1.NewTime(swapTimestamp)
	interestedMetrics := []string{
		"scrape_error",
		"resource_scrape_error",
		"node_cpu_usage_seconds_total",
		"node_memory_working_set_bytes",
		"node_swap_usage_bytes",
		"container_cpu_usage_seconds_total",
		"container_memory_working_set_bytes",
		"container_swap_usage_bytes",
		"container_swap_limit_bytes",
		"container_ephemeral_storage_usage_bytes",
		"container_start_time_seconds",
		"pod_cpu_usage_seconds_total",
		"pod_memory_working_set_bytes",
		"pod_swap_usage_bytes",
		"pod_ephemeral_storage_usage_bytes",
	}

	tests := []struct {
		name                    string
		summary                 *statsapi.Summary
		summaryErr              error
		ephemeralStorageEnabled bool
		expectedMetrics         string
	}{
		{
			name:       "error getting summary",
			summary:    nil,
			summaryErr: fmt.Errorf("failed to get summary"),
			expectedMetrics: `
				# HELP scrape_error [ALPHA] 1 if there was an error while getting container metrics, 0 otherwise
				# TYPE scrape_error gauge
				scrape_error 1
				# HELP resource_scrape_error [STABLE] 1 if there was an error while getting container metrics, 0 otherwise
				# TYPE resource_scrape_error gauge
				resource_scrape_error 1
			`,
		},
		{
			name: "arbitrary node metrics",
			summary: &statsapi.Summary{
				Node: statsapi.NodeStats{
					CPU: &statsapi.CPUStats{
						Time:                 testTime,
						UsageCoreNanoSeconds: ptr.To[uint64](10000000000),
					},
					Memory: &statsapi.MemoryStats{
						Time:            testTime,
						UsageBytes:      ptr.To[uint64](1000),
						WorkingSetBytes: ptr.To[uint64](1000),
					},
					Swap: &statsapi.SwapStats{
						Time:           testTime,
						SwapUsageBytes: ptr.To[uint64](500),
					},
				},
			},
			summaryErr: nil,
			expectedMetrics: `
				# HELP node_cpu_usage_seconds_total [STABLE] Cumulative cpu time consumed by the node in core-seconds
				# TYPE node_cpu_usage_seconds_total counter
				node_cpu_usage_seconds_total 10 1624396278302
				# HELP node_memory_working_set_bytes [STABLE] Current memory usage of the node in bytes: committed memory on Windows, working set on other platforms
				# TYPE node_memory_working_set_bytes gauge
				node_memory_working_set_bytes 1000 1624396278302
				# HELP node_swap_usage_bytes [ALPHA] Current swap usage of the node in bytes. Reported only on non-windows systems
				# TYPE node_swap_usage_bytes gauge
				node_swap_usage_bytes 500 1624396278302
				# HELP scrape_error [ALPHA] 1 if there was an error while getting container metrics, 0 otherwise
				# TYPE scrape_error gauge
				scrape_error 0
				# HELP resource_scrape_error [STABLE] 1 if there was an error while getting container metrics, 0 otherwise
				# TYPE resource_scrape_error gauge
				resource_scrape_error 0
			`,
		},
		{
			name: "node metrics with different timestamps",
			summary: &statsapi.Summary{
				Node: statsapi.NodeStats{
					CPU: &statsapi.CPUStats{
						Time:                 testTime,
						UsageCoreNanoSeconds: ptr.To[uint64](10000000000),
					},
					Memory: &statsapi.MemoryStats{
						Time:            testTime,
						UsageBytes:      ptr.To[uint64](1000),
						WorkingSetBytes: ptr.To[uint64](1000),
					},
					Swap: &statsapi.SwapStats{
						Time:           swapTestTime,
						SwapUsageBytes: ptr.To[uint64](500),
					},
				},
			},
			summaryErr: nil,
			expectedMetrics: `
				# HELP node_cpu_usage_seconds_total [STABLE] Cumulative cpu time consumed by the node in core-seconds
				# TYPE node_cpu_usage_seconds_total counter
				node_cpu_usage_seconds_total 10 1624396278302
				# HELP node_memory_working_set_bytes [STABLE] Current memory usage of the node in bytes: committed memory on Windows, working set on other platforms
				# TYPE node_memory_working_set_bytes gauge
				node_memory_working_set_bytes 1000 1624396278302
				# HELP node_swap_usage_bytes [ALPHA] Current swap usage of the node in bytes. Reported only on non-windows systems
				# TYPE node_swap_usage_bytes gauge
				node_swap_usage_bytes 500 1624396288302
				# HELP scrape_error [ALPHA] 1 if there was an error while getting container metrics, 0 otherwise
				# TYPE scrape_error gauge
				scrape_error 0
				# HELP resource_scrape_error [STABLE] 1 if there was an error while getting container metrics, 0 otherwise
				# TYPE resource_scrape_error gauge
				resource_scrape_error 0
			`,
		},
		{
			name: "nil node metrics",
			summary: &statsapi.Summary{
				Node: statsapi.NodeStats{
					CPU: &statsapi.CPUStats{
						Time:                 testTime,
						UsageCoreNanoSeconds: nil,
					},
					Memory: &statsapi.MemoryStats{
						Time:            testTime,
						WorkingSetBytes: nil,
					},
				},
			},
			summaryErr: nil,
			expectedMetrics: `
				# HELP scrape_error [ALPHA] 1 if there was an error while getting container metrics, 0 otherwise
				# TYPE scrape_error gauge
				scrape_error 0
				# HELP resource_scrape_error [STABLE] 1 if there was an error while getting container metrics, 0 otherwise
				# TYPE resource_scrape_error gauge
				resource_scrape_error 0
			`,
		},
		{
			name: "arbitrary container metrics for different container, pods and namespaces",
			summary: &statsapi.Summary{
				Pods: []statsapi.PodStats{
					{
						PodRef: statsapi.PodReference{
							Name:      "pod_a",
							Namespace: "namespace_a",
						},
						Containers: []statsapi.ContainerStats{
							{
								Name:      "container_a",
								StartTime: metav1.NewTime(staticTimestamp.Add(-30 * time.Second)),
								CPU: &statsapi.CPUStats{
									Time:                 testTime,
									UsageCoreNanoSeconds: ptr.To[uint64](10000000000),
								},
								Memory: &statsapi.MemoryStats{
									Time:            testTime,
									UsageBytes:      ptr.To[uint64](1000),
									WorkingSetBytes: ptr.To[uint64](1000),
								},
								Swap: &statsapi.SwapStats{
									Time:               testTime,
									SwapUsageBytes:     ptr.To[uint64](1000),
									SwapAvailableBytes: ptr.To[uint64](9000),
								},
							},
							{
								Name:      "container_b",
								StartTime: metav1.NewTime(staticTimestamp.Add(-2 * time.Minute)),
								CPU: &statsapi.CPUStats{
									Time:                 testTime,
									UsageCoreNanoSeconds: ptr.To[uint64](10000000000),
								},
								Memory: &statsapi.MemoryStats{
									Time:            testTime,
									UsageBytes:      ptr.To[uint64](1000),
									WorkingSetBytes: ptr.To[uint64](1000),
								},
							},
						},
					},
					{
						PodRef: statsapi.PodReference{
							Name:      "pod_b",
							Namespace: "namespace_b",
						},
						Containers: []statsapi.ContainerStats{
							{
								Name:      "container_a",
								StartTime: metav1.NewTime(staticTimestamp.Add(-10 * time.Minute)),
								CPU: &statsapi.CPUStats{
									Time:                 testTime,
									UsageCoreNanoSeconds: ptr.To[uint64](10000000000),
								},
								Memory: &statsapi.MemoryStats{
									Time:            testTime,
									UsageBytes:      ptr.To[uint64](1000),
									WorkingSetBytes: ptr.To[uint64](1000),
								},
							},
						},
					},
				},
			},
			summaryErr: nil,
			expectedMetrics: `
				# HELP scrape_error [ALPHA] 1 if there was an error while getting container metrics, 0 otherwise
				# TYPE scrape_error gauge
				scrape_error 0
				# HELP resource_scrape_error [STABLE] 1 if there was an error while getting container metrics, 0 otherwise
				# TYPE resource_scrape_error gauge
				resource_scrape_error 0
				# HELP container_cpu_usage_seconds_total [STABLE] Cumulative cpu time consumed by the container in core-seconds
				# TYPE container_cpu_usage_seconds_total counter
				container_cpu_usage_seconds_total{container="container_a",namespace="namespace_a",pod="pod_a"} 10 1624396278302
				container_cpu_usage_seconds_total{container="container_a",namespace="namespace_b",pod="pod_b"} 10 1624396278302
				container_cpu_usage_seconds_total{container="container_b",namespace="namespace_a",pod="pod_a"} 10 1624396278302
				# HELP container_memory_working_set_bytes [STABLE] Current memory usage of the container in bytes: committed memory on Windows, working set on other platforms
				# TYPE container_memory_working_set_bytes gauge
				container_memory_working_set_bytes{container="container_a",namespace="namespace_a",pod="pod_a"} 1000 1624396278302
				container_memory_working_set_bytes{container="container_a",namespace="namespace_b",pod="pod_b"} 1000 1624396278302
				container_memory_working_set_bytes{container="container_b",namespace="namespace_a",pod="pod_a"} 1000 1624396278302
				# HELP container_start_time_seconds [STABLE] Start time of the container since unix epoch in seconds
				# TYPE container_start_time_seconds gauge
				container_start_time_seconds{container="container_a",namespace="namespace_a",pod="pod_a"} 1.6243962483020916e+09
				container_start_time_seconds{container="container_a",namespace="namespace_b",pod="pod_b"} 1.6243956783020916e+09
				container_start_time_seconds{container="container_b",namespace="namespace_a",pod="pod_a"} 1.6243961583020916e+09
				# HELP container_swap_limit_bytes [ALPHA] Current amount of the container swap limit in bytes. Reported only on non-windows systems
				# TYPE container_swap_limit_bytes gauge
				container_swap_limit_bytes{container="container_a",namespace="namespace_a",pod="pod_a"} 10000 1624396278302
        		# HELP container_swap_usage_bytes [ALPHA] Current amount of the container swap usage in bytes. Reported only on non-windows systems
        		# TYPE container_swap_usage_bytes gauge
        		container_swap_usage_bytes{container="container_a",namespace="namespace_a",pod="pod_a"} 1000 1624396278302
			`,
		},
		{
			name: "arbitrary container metrics for negative StartTime",
			summary: &statsapi.Summary{
				Pods: []statsapi.PodStats{
					{
						PodRef: statsapi.PodReference{
							Name:      "pod_a",
							Namespace: "namespace_a",
						},
						Containers: []statsapi.ContainerStats{
							{
								Name:      "container_a",
								StartTime: metav1.NewTime(time.Unix(0, -1624396278302091597)),
								CPU: &statsapi.CPUStats{
									Time:                 testTime,
									UsageCoreNanoSeconds: ptr.To[uint64](10000000000),
								},
								Memory: &statsapi.MemoryStats{
									Time:            testTime,
									UsageBytes:      ptr.To[uint64](1000),
									WorkingSetBytes: ptr.To[uint64](1000),
								},
							},
						},
					},
				},
			},
			summaryErr: nil,
			expectedMetrics: `
				# HELP scrape_error [ALPHA] 1 if there was an error while getting container metrics, 0 otherwise
				# TYPE scrape_error gauge
				scrape_error 0
				# HELP resource_scrape_error [STABLE] 1 if there was an error while getting container metrics, 0 otherwise
				# TYPE resource_scrape_error gauge
				resource_scrape_error 0
				# HELP container_cpu_usage_seconds_total [STABLE] Cumulative cpu time consumed by the container in core-seconds
				# TYPE container_cpu_usage_seconds_total counter
				container_cpu_usage_seconds_total{container="container_a",namespace="namespace_a",pod="pod_a"} 10 1624396278302
				# HELP container_memory_working_set_bytes [STABLE] Current memory usage of the container in bytes: committed memory on Windows, working set on other platforms
				# TYPE container_memory_working_set_bytes gauge
				container_memory_working_set_bytes{container="container_a",namespace="namespace_a",pod="pod_a"} 1000 1624396278302
			`,
		},
		{
			name: "nil container metrics",
			summary: &statsapi.Summary{
				Pods: []statsapi.PodStats{
					{
						PodRef: statsapi.PodReference{
							Name:      "pod_a",
							Namespace: "namespace_a",
						},
						Containers: []statsapi.ContainerStats{
							{
								Name:      "container_a",
								StartTime: metav1.NewTime(staticTimestamp.Add(-30 * time.Second)),
								CPU: &statsapi.CPUStats{
									Time:                 testTime,
									UsageCoreNanoSeconds: nil,
								},
								Memory: &statsapi.MemoryStats{
									Time:            testTime,
									WorkingSetBytes: nil,
								},
							},
						},
					},
					{
						PodRef: statsapi.PodReference{
							Name:      "pod_b",
							Namespace: "namespace_b",
						},
						Containers: []statsapi.ContainerStats{
							{
								Name:      "container_a",
								StartTime: metav1.NewTime(staticTimestamp.Add(-10 * time.Minute)),
								CPU: &statsapi.CPUStats{
									Time:                 testTime,
									UsageCoreNanoSeconds: ptr.To[uint64](10000000000),
								},
								Memory: &statsapi.MemoryStats{
									Time:            testTime,
									UsageBytes:      ptr.To[uint64](1000),
									WorkingSetBytes: ptr.To[uint64](1000),
								},
							},
						},
					},
				},
			},
			summaryErr: nil,
			expectedMetrics: `
				# HELP container_cpu_usage_seconds_total [STABLE] Cumulative cpu time consumed by the container in core-seconds
				# TYPE container_cpu_usage_seconds_total counter
				container_cpu_usage_seconds_total{container="container_a",namespace="namespace_b",pod="pod_b"} 10 1624396278302
				# HELP container_memory_working_set_bytes [STABLE] Current memory usage of the container in bytes: committed memory on Windows, working set on other platforms
				# TYPE container_memory_working_set_bytes gauge
				container_memory_working_set_bytes{container="container_a",namespace="namespace_b",pod="pod_b"} 1000 1624396278302
				# HELP container_start_time_seconds [STABLE] Start time of the container since unix epoch in seconds
				# TYPE container_start_time_seconds gauge
				container_start_time_seconds{container="container_a",namespace="namespace_a",pod="pod_a"} 1.6243962483020916e+09
				container_start_time_seconds{container="container_a",namespace="namespace_b",pod="pod_b"} 1.6243956783020916e+09
				# HELP scrape_error [ALPHA] 1 if there was an error while getting container metrics, 0 otherwise
				# TYPE scrape_error gauge
				scrape_error 0
				# HELP resource_scrape_error [STABLE] 1 if there was an error while getting container metrics, 0 otherwise
				# TYPE resource_scrape_error gauge
				resource_scrape_error 0
			`,
		},
		{
			name: "arbitrary pod metrics",
			summary: &statsapi.Summary{
				Pods: []statsapi.PodStats{
					{
						PodRef: statsapi.PodReference{
							Name:      "pod_a",
							Namespace: "namespace_a",
						},
						CPU: &statsapi.CPUStats{
							Time:                 testTime,
							UsageCoreNanoSeconds: ptr.To[uint64](10000000000),
						},
						Memory: &statsapi.MemoryStats{
							Time:            testTime,
							UsageBytes:      ptr.To[uint64](1000),
							WorkingSetBytes: ptr.To[uint64](1000),
						},
						Swap: &statsapi.SwapStats{
							Time:           testTime,
							SwapUsageBytes: ptr.To[uint64](5000),
						},
					},
				},
			},
			summaryErr: nil,
			expectedMetrics: `
				# HELP scrape_error [ALPHA] 1 if there was an error while getting container metrics, 0 otherwise
				# TYPE scrape_error gauge
				scrape_error 0
				# HELP resource_scrape_error [STABLE] 1 if there was an error while getting container metrics, 0 otherwise
				# TYPE resource_scrape_error gauge
				resource_scrape_error 0
				# HELP pod_cpu_usage_seconds_total [STABLE] Cumulative cpu time consumed by the pod in core-seconds
				# TYPE pod_cpu_usage_seconds_total counter
				pod_cpu_usage_seconds_total{namespace="namespace_a",pod="pod_a"} 10 1624396278302
				# HELP pod_memory_working_set_bytes [STABLE] Current memory usage of the pod in bytes: committed memory on Windows, working set on other platforms
				# TYPE pod_memory_working_set_bytes gauge
				pod_memory_working_set_bytes{namespace="namespace_a",pod="pod_a"} 1000 1624396278302
				# HELP pod_swap_usage_bytes [ALPHA] Current amount of the pod swap usage in bytes. Reported only on non-windows systems
				# TYPE pod_swap_usage_bytes gauge
				pod_swap_usage_bytes{namespace="namespace_a",pod="pod_a"} 5000 1624396278302
			`,
		},
		{
			name: "nil pod metrics",
			summary: &statsapi.Summary{
				Pods: []statsapi.PodStats{
					{
						PodRef: statsapi.PodReference{
							Name:      "pod_a",
							Namespace: "namespace_a",
						},
						CPU: &statsapi.CPUStats{
							Time:                 testTime,
							UsageCoreNanoSeconds: nil,
						},
						Memory: &statsapi.MemoryStats{
							Time:            testTime,
							WorkingSetBytes: nil,
						},
					},
				},
			},
			summaryErr: nil,
			expectedMetrics: `
				# HELP scrape_error [ALPHA] 1 if there was an error while getting container metrics, 0 otherwise
				# TYPE scrape_error gauge
				scrape_error 0
				# HELP resource_scrape_error [STABLE] 1 if there was an error while getting container metrics, 0 otherwise
				# TYPE resource_scrape_error gauge
				resource_scrape_error 0
			`,
		},
		{
			name:                    "ephemeral storage pod and container metrics",
			ephemeralStorageEnabled: true,
			summary: &statsapi.Summary{
				Pods: []statsapi.PodStats{
					{
						PodRef: statsapi.PodReference{Name: "pod_a", Namespace: "namespace_a"},
						EphemeralStorage: &statsapi.FsStats{
							Time:      testTime,
							UsedBytes: ptr.To[uint64](4096),
						},
						Containers: []statsapi.ContainerStats{
							{
								Name: "container_a",
								Rootfs: &statsapi.FsStats{
									Time:      testTime,
									UsedBytes: ptr.To[uint64](1024),
								},
								Logs: &statsapi.FsStats{
									Time:      swapTestTime,
									UsedBytes: ptr.To[uint64](512),
								},
							},
						},
					},
				},
			},
			expectedMetrics: `
				# HELP scrape_error [ALPHA] 1 if there was an error while getting container metrics, 0 otherwise
				# TYPE scrape_error gauge
				scrape_error 0
				# HELP resource_scrape_error [STABLE] 1 if there was an error while getting container metrics, 0 otherwise
				# TYPE resource_scrape_error gauge
				resource_scrape_error 0
				# HELP container_ephemeral_storage_usage_bytes [ALPHA] Current ephemeral-storage usage of the container in bytes: rootfs and logs
				# TYPE container_ephemeral_storage_usage_bytes gauge
				container_ephemeral_storage_usage_bytes{container="container_a",namespace="namespace_a",pod="pod_a"} 1536 1624396288302
				# HELP pod_ephemeral_storage_usage_bytes [ALPHA] Current ephemeral-storage usage of the pod in bytes: container rootfs and logs, emptyDir-backed volumes, pod logs and etc-hosts
				# TYPE pod_ephemeral_storage_usage_bytes gauge
				pod_ephemeral_storage_usage_bytes{namespace="namespace_a",pod="pod_a"} 4096 1624396278302
			`,
		},
		{
			name:                    "ephemeral storage without container logs",
			ephemeralStorageEnabled: true,
			summary: &statsapi.Summary{
				Pods: []statsapi.PodStats{
					{
						PodRef: statsapi.PodReference{Name: "pod_a", Namespace: "namespace_a"},
						Containers: []statsapi.ContainerStats{
							{
								Name:   "container_a",
								Rootfs: &statsapi.FsStats{Time: testTime, UsedBytes: ptr.To[uint64](1024)},
							},
						},
					},
				},
			},
			expectedMetrics: `
				# HELP scrape_error [ALPHA] 1 if there was an error while getting container metrics, 0 otherwise
				# TYPE scrape_error gauge
				scrape_error 0
				# HELP resource_scrape_error [STABLE] 1 if there was an error while getting container metrics, 0 otherwise
				# TYPE resource_scrape_error gauge
				resource_scrape_error 0
				# HELP container_ephemeral_storage_usage_bytes [ALPHA] Current ephemeral-storage usage of the container in bytes: rootfs and logs
				# TYPE container_ephemeral_storage_usage_bytes gauge
				container_ephemeral_storage_usage_bytes{container="container_a",namespace="namespace_a",pod="pod_a"} 1024 1624396278302
			`,
		},
		{
			name:                    "zero ephemeral storage usage",
			ephemeralStorageEnabled: true,
			summary: &statsapi.Summary{
				Pods: []statsapi.PodStats{
					{
						PodRef:           statsapi.PodReference{Name: "pod_a", Namespace: "namespace_a"},
						EphemeralStorage: &statsapi.FsStats{Time: testTime, UsedBytes: ptr.To[uint64](0)},
						Containers: []statsapi.ContainerStats{
							{
								Name:   "container_a",
								Rootfs: &statsapi.FsStats{Time: testTime, UsedBytes: ptr.To[uint64](0)},
							},
						},
					},
				},
			},
			expectedMetrics: `
				# HELP scrape_error [ALPHA] 1 if there was an error while getting container metrics, 0 otherwise
				# TYPE scrape_error gauge
				scrape_error 0
				# HELP resource_scrape_error [STABLE] 1 if there was an error while getting container metrics, 0 otherwise
				# TYPE resource_scrape_error gauge
				resource_scrape_error 0
				# HELP container_ephemeral_storage_usage_bytes [ALPHA] Current ephemeral-storage usage of the container in bytes: rootfs and logs
				# TYPE container_ephemeral_storage_usage_bytes gauge
				container_ephemeral_storage_usage_bytes{container="container_a",namespace="namespace_a",pod="pod_a"} 0 1624396278302
				# HELP pod_ephemeral_storage_usage_bytes [ALPHA] Current ephemeral-storage usage of the pod in bytes: container rootfs and logs, emptyDir-backed volumes, pod logs and etc-hosts
				# TYPE pod_ephemeral_storage_usage_bytes gauge
				pod_ephemeral_storage_usage_bytes{namespace="namespace_a",pod="pod_a"} 0 1624396278302
			`,
		},
		{
			name:                    "nil ephemeral storage stats",
			ephemeralStorageEnabled: true,
			summary: &statsapi.Summary{
				Pods: []statsapi.PodStats{
					{
						PodRef: statsapi.PodReference{Name: "pod_a", Namespace: "namespace_a"},
						Containers: []statsapi.ContainerStats{
							{Name: "container_a", Rootfs: &statsapi.FsStats{Time: testTime}},
						},
					},
				},
			},
			expectedMetrics: `
				# HELP scrape_error [ALPHA] 1 if there was an error while getting container metrics, 0 otherwise
				# TYPE scrape_error gauge
				scrape_error 0
				# HELP resource_scrape_error [STABLE] 1 if there was an error while getting container metrics, 0 otherwise
				# TYPE resource_scrape_error gauge
				resource_scrape_error 0
			`,
		},
		{
			name:                    "wrapped ephemeral storage sum is omitted",
			ephemeralStorageEnabled: true,
			summary: &statsapi.Summary{
				Pods: []statsapi.PodStats{
					{
						PodRef:           statsapi.PodReference{Name: "pod_a", Namespace: "namespace_a"},
						EphemeralStorage: &statsapi.FsStats{Time: testTime, UsedBytes: ptr.To[uint64](100)},
						Containers: []statsapi.ContainerStats{
							{
								Name:   "container_a",
								Rootfs: &statsapi.FsStats{Time: testTime, UsedBytes: ptr.To[uint64](^uint64(0))},
								Logs:   &statsapi.FsStats{Time: testTime, UsedBytes: ptr.To[uint64](1)},
							},
						},
					},
				},
			},
			expectedMetrics: `
				# HELP scrape_error [ALPHA] 1 if there was an error while getting container metrics, 0 otherwise
				# TYPE scrape_error gauge
				scrape_error 0
				# HELP resource_scrape_error [STABLE] 1 if there was an error while getting container metrics, 0 otherwise
				# TYPE resource_scrape_error gauge
				resource_scrape_error 0
				# HELP pod_ephemeral_storage_usage_bytes [ALPHA] Current ephemeral-storage usage of the pod in bytes: container rootfs and logs, emptyDir-backed volumes, pod logs and etc-hosts
				# TYPE pod_ephemeral_storage_usage_bytes gauge
				pod_ephemeral_storage_usage_bytes{namespace="namespace_a",pod="pod_a"} 100 1624396278302
			`,
		},
		{
			name:                    "error getting ephemeral storage summary",
			ephemeralStorageEnabled: true,
			summaryErr:              fmt.Errorf("failed to get summary"),
			expectedMetrics: `
				# HELP scrape_error [ALPHA] 1 if there was an error while getting container metrics, 0 otherwise
				# TYPE scrape_error gauge
				scrape_error 1
				# HELP resource_scrape_error [STABLE] 1 if there was an error while getting container metrics, 0 otherwise
				# TYPE resource_scrape_error gauge
				resource_scrape_error 1
			`,
		},
		{
			name: "feature disabled keeps cpu and memory stats only",
			summary: &statsapi.Summary{
				Node: statsapi.NodeStats{
					CPU: &statsapi.CPUStats{
						Time:                 testTime,
						UsageCoreNanoSeconds: ptr.To[uint64](10000000000),
					},
				},
				Pods: []statsapi.PodStats{
					{
						PodRef:           statsapi.PodReference{Name: "pod_a", Namespace: "namespace_a"},
						EphemeralStorage: &statsapi.FsStats{Time: testTime, UsedBytes: ptr.To[uint64](4096)},
						Containers: []statsapi.ContainerStats{
							{
								Name:   "container_a",
								Rootfs: &statsapi.FsStats{Time: testTime, UsedBytes: ptr.To[uint64](1024)},
							},
						},
					},
				},
			},
			expectedMetrics: `
				# HELP node_cpu_usage_seconds_total [STABLE] Cumulative cpu time consumed by the node in core-seconds
				# TYPE node_cpu_usage_seconds_total counter
				node_cpu_usage_seconds_total 10 1624396278302
				# HELP scrape_error [ALPHA] 1 if there was an error while getting container metrics, 0 otherwise
				# TYPE scrape_error gauge
				scrape_error 0
				# HELP resource_scrape_error [STABLE] 1 if there was an error while getting container metrics, 0 otherwise
				# TYPE resource_scrape_error gauge
				resource_scrape_error 0
			`,
		},
	}

	for _, test := range tests {
		tc := test
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.TODO()
			featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, features.KubeletEphemeralStorageResourceMetrics, tc.ephemeralStorageEnabled)
			provider := summaryprovidertest.NewMockSummaryProvider(t)
			if tc.ephemeralStorageEnabled {
				provider.EXPECT().Get(ctx, false).Return(tc.summary, tc.summaryErr).Maybe()
			} else {
				provider.EXPECT().GetCPUAndMemoryStats(ctx).Return(tc.summary, tc.summaryErr).Maybe()
			}
			collector := NewResourceMetricsCollector(provider)

			if err := testutil.CustomCollectAndCompare(collector, strings.NewReader(tc.expectedMetrics), interestedMetrics...); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestCollectResourceMemoryMetrics(t *testing.T) {
	tests := []struct {
		name           string
		memory         *statsapi.MemoryStats
		wantWindows    *uint64
		wantNonWindows *uint64
	}{
		{
			name: "different committed memory and working set",
			memory: &statsapi.MemoryStats{
				UsageBytes:      ptr.To[uint64](200),
				WorkingSetBytes: ptr.To[uint64](100),
			},
			wantWindows:    ptr.To[uint64](200),
			wantNonWindows: ptr.To[uint64](100),
		},
		{
			name: "missing committed memory",
			memory: &statsapi.MemoryStats{
				WorkingSetBytes: ptr.To[uint64](100),
			},
			wantNonWindows: ptr.To[uint64](100),
		},
		{
			name: "missing working set",
			memory: &statsapi.MemoryStats{
				UsageBytes: ptr.To[uint64](200),
			},
			wantWindows: ptr.To[uint64](200),
		},
		{
			name: "zero committed memory",
			memory: &statsapi.MemoryStats{
				UsageBytes:      ptr.To[uint64](0),
				WorkingSetBytes: ptr.To[uint64](100),
			},
			wantWindows:    ptr.To[uint64](0),
			wantNonWindows: ptr.To[uint64](100),
		},
		{
			name: "zero working set",
			memory: &statsapi.MemoryStats{
				UsageBytes:      ptr.To[uint64](200),
				WorkingSetBytes: ptr.To[uint64](0),
			},
			wantWindows:    ptr.To[uint64](200),
			wantNonWindows: ptr.To[uint64](0),
		},
		{
			name:   "missing memory values",
			memory: &statsapi.MemoryStats{},
		},
		{
			name: "missing memory stats",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if tc.memory != nil {
				tc.memory.Time = metav1.NewTime(time.Unix(123, 0))
			}
			summary := &statsapi.Summary{
				Node: statsapi.NodeStats{Memory: tc.memory},
				Pods: []statsapi.PodStats{{
					PodRef: statsapi.PodReference{Name: "pod", Namespace: "namespace"},
					Memory: tc.memory,
					Containers: []statsapi.ContainerStats{{
						Name: "container", Memory: tc.memory,
					}},
				}},
			}
			want := tc.wantNonWindows
			if runtime.GOOS == "windows" {
				want = tc.wantWindows
			}
			expected := ""
			if want != nil {
				expected = fmt.Sprintf(`
					# HELP node_memory_working_set_bytes [STABLE] Current memory usage of the node in bytes: committed memory on Windows, working set on other platforms
					# TYPE node_memory_working_set_bytes gauge
					node_memory_working_set_bytes %d 123000
					# HELP pod_memory_working_set_bytes [STABLE] Current memory usage of the pod in bytes: committed memory on Windows, working set on other platforms
					# TYPE pod_memory_working_set_bytes gauge
					pod_memory_working_set_bytes{namespace="namespace",pod="pod"} %d 123000
					# HELP container_memory_working_set_bytes [STABLE] Current memory usage of the container in bytes: committed memory on Windows, working set on other platforms
					# TYPE container_memory_working_set_bytes gauge
					container_memory_working_set_bytes{container="container",namespace="namespace",pod="pod"} %d 123000
				`, *want, *want, *want)
			}
			provider := summaryprovidertest.NewMockSummaryProvider(t)
			provider.EXPECT().GetCPUAndMemoryStats(context.TODO()).Return(summary, nil)
			collector := NewResourceMetricsCollector(provider)
			if err := testutil.CustomCollectAndCompare(collector, strings.NewReader(expected),
				"node_memory_working_set_bytes", "pod_memory_working_set_bytes", "container_memory_working_set_bytes"); err != nil {
				t.Fatal(err)
			}
		})
	}
}
