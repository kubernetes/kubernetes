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

package testing

import (
	"context"
	_ "embed"
	"fmt"
	"runtime/metrics"
	"slices"
	"strconv"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"k8s.io/utils/clock"
	"sigs.k8s.io/yaml"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/fields"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/runtime/serializer"
	"k8s.io/apimachinery/pkg/runtime/serializer/protobuf"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/rand"
	utilruntime "k8s.io/apimachinery/pkg/util/runtime"
	"k8s.io/apimachinery/pkg/watch"
	"k8s.io/apiserver/pkg/storage"
)

//go:embed testdata/exemplar_pod.yaml
var exemplarPodYAML []byte

type scope string

var (
	cluster   scope = "Cluster"
	node      scope = "Node"
	namespace scope = "Namespace"
)

const (
	loadNone               = "None"
	loadWatcher            = "Watcher"
	loadLister             = "Lister"
	loadListerExactRV      = "ListerExactRV"
	loadListerNotOlderThan = "ListerNotOlderThan"
	loadWatchList          = "WatchList"
	trafficDeleteCreate    = "DeleteCreate"
	trafficPatch           = "Patch"
)

var (
	scheme = runtime.NewScheme()
	codecs = serializer.NewCodecFactory(scheme)
)

func init() {
	metav1.AddToGroupVersion(scheme, metav1.SchemeGroupVersion)
	utilruntime.Must(corev1.AddToScheme(scheme))
	utilruntime.Must(metav1.AddMetaToScheme(scheme))
	scheme.AddUnversionedTypes(corev1.SchemeGroupVersion, &metav1.Status{})
	pb := protobuf.NewSerializer(scheme, scheme)
	corev1ProtoCodec = codecs.CodecForVersions(pb, pb, schema.GroupVersions{corev1.SchemeGroupVersion}, schema.GroupVersions{corev1.SchemeGroupVersion})
}

var (
	corev1ProtoCodec runtime.Codec
)

// StoreConfig is subset of Storage configuration that is shared between cacher and etcd3. Used to ensure consistent config for setting up a store for benchmarks.
type StoreConfig struct {
	Versioner      storage.Versioner
	GroupResource  schema.GroupResource
	ResourcePrefix string
	KeyFunc        func(runtime.Object) (string, error)
	GetAttrsFunc   func(runtime.Object) (label labels.Set, field fields.Set, err error)
	NewFunc        func() runtime.Object
	NewListFunc    func() runtime.Object
	Codec          runtime.Codec
}

func StoreConfigForBenchmarks() StoreConfig {
	prefix := "/pods/"
	return StoreConfig{
		Versioner:      storage.APIObjectVersioner{},
		GroupResource:  schema.GroupResource{Resource: "pods"},
		ResourcePrefix: prefix,
		KeyFunc:        func(obj runtime.Object) (string, error) { return storage.NamespaceKeyFunc(prefix, obj) },
		GetAttrsFunc:   getCorev1PodAttrs,
		NewFunc:        func() runtime.Object { return &corev1.Pod{} },
		NewListFunc:    func() runtime.Object { return &corev1.PodList{} },
		Codec:          corev1ProtoCodec,
	}
}

func getCorev1PodAttrs(obj runtime.Object) (labels.Set, fields.Set, error) {
	pod, ok := obj.(*corev1.Pod)
	if !ok {
		return nil, nil, fmt.Errorf("not a pod")
	}
	fs := fields.Set{
		"metadata.name":      pod.Name,
		"metadata.namespace": pod.Namespace,
		"spec.nodeName":      pod.Spec.NodeName,
		"spec.restartPolicy": string(pod.Spec.RestartPolicy),
		"status.phase":       string(pod.Status.Phase),
	}
	return labels.Set(pod.Labels), fs, nil
}

// BackgroundLoad defines an optional store-specific background workload (such
// as cache consistency checking or periodic maintenance) to run concurrently
// with write traffic in RunBenchmarkWriteThroughput.
type BackgroundLoad struct {
	Name       string
	MetricName string
	Run        func(ctx context.Context) error
}

func RunBenchmarkWriteThroughput(ctx context.Context, b *testing.B, store storage.Interface, data BenchmarkData, hasIndex bool, tracker *WatchLatencyTracker, extraLoads ...BackgroundLoad) {
	require.NoError(b, PrecreateBenchmarkPods(ctx, store, data))
	require.NoError(b, waitForConsistent(ctx, store))

	for _, trafficType := range []string{trafficDeleteCreate, trafficPatch} {
		b.Run(fmt.Sprintf("Traffic=%s", trafficType), func(b *testing.B) {
			for _, parallelism := range []int{25} {
				b.Run(fmt.Sprintf("Parallelism=%d", parallelism), func(b *testing.B) {
					for _, loadType := range []string{loadNone, loadWatcher, loadLister, loadListerExactRV, loadListerNotOlderThan, loadWatchList} {
						useIndexOptions := []bool{false}
						if hasIndex && loadType != loadNone {
							useIndexOptions = []bool{false, true}
						}
						for _, readIndexed := range useIndexOptions {
							b.Run(fmt.Sprintf("Background=%s/UseIndex=%v", loadType, readIndexed), func(b *testing.B) {
								b.SetParallelism(parallelism)
								if tracker != nil {
									tracker.Reset()
								}
								runBenchmarkWriteThroughput(ctx, b, store, data, trafficType, loadType, readIndexed, tracker, nil)
							})
						}
					}
					for _, extra := range extraLoads {
						b.Run(fmt.Sprintf("Background=%s", extra.Name), func(b *testing.B) {
							b.SetParallelism(parallelism)
							if tracker != nil {
								tracker.Reset()
							}
							runBenchmarkWriteThroughput(ctx, b, store, data, trafficType, extra.Name, false, tracker, &extra)
						})
					}
				})
			}
		})
	}
}

type runtimeMetricsSnapshot struct {
	allocBytes uint64
	gcCPU      float64
	mutexWait  float64
}

func readRuntimeMetrics() runtimeMetricsSnapshot {
	samples := []metrics.Sample{
		{Name: "/gc/heap/allocs:bytes"},
		{Name: "/cpu/classes/gc/total:cpu-seconds"},
		{Name: "/sync/mutex/wait/total:seconds"},
	}
	metrics.Read(samples)

	var snap runtimeMetricsSnapshot
	if samples[0].Value.Kind() == metrics.KindUint64 {
		snap.allocBytes = samples[0].Value.Uint64()
	}
	if samples[1].Value.Kind() == metrics.KindFloat64 {
		snap.gcCPU = samples[1].Value.Float64()
	}
	if samples[2].Value.Kind() == metrics.KindFloat64 {
		snap.mutexWait = samples[2].Value.Float64()
	}
	return snap
}

func startBackgroundCustomLoad(ctx context.Context, load *BackgroundLoad, wg *sync.WaitGroup, opCounter *atomic.Uint64, errCh chan<- error) {
	wg.Go(func() {
		for {
			if ctx.Err() != nil {
				return
			}
			if err := load.Run(ctx); err != nil {
				if ctx.Err() != nil {
					return
				}
				select {
				case errCh <- err:
				default:
				}
				return
			}
			opCounter.Add(1)
		}
	})
}

func runBenchmarkWriteThroughput(ctx context.Context, b *testing.B, store storage.Interface, data BenchmarkData, trafficType string, loadType string, readIndexed bool, tracker *WatchLatencyTracker, customLoad *BackgroundLoad) {
	bgCtx, cancelBg := context.WithCancel(ctx)
	stopBackgroundLoadCh := make(chan struct{})
	var workersWg sync.WaitGroup
	var stopOnce sync.Once
	stopBackgroundLoad := func() {
		stopOnce.Do(func() {
			cancelBg()
			close(stopBackgroundLoadCh)
			workersWg.Wait()
		})
	}
	defer stopBackgroundLoad()

	var writes atomic.Uint64
	var watchEvents atomic.Uint64
	var listCalls atomic.Uint64
	var listObjects atomic.Uint64
	var customOps atomic.Uint64
	var index atomic.Uint64
	var latestRV atomic.Pointer[string]
	initialRV := "0"
	latestRV.Store(&initialRV)
	bgErrCh := make(chan error, 1)

	if customLoad != nil {
		startBackgroundCustomLoad(bgCtx, customLoad, &workersWg, &customOps, bgErrCh)
	} else {
		switch loadType {
		case loadNone:
		case loadWatcher:
			startBackgroundWatchers(bgCtx, store, data, 10, readIndexed, &workersWg, stopBackgroundLoadCh, &watchEvents)
		case loadLister:
			startBackgroundListers(bgCtx, store, data, 1, readIndexed, &workersWg, stopBackgroundLoadCh, &listCalls, &listObjects, "", &latestRV)
		case loadListerExactRV:
			startBackgroundListers(bgCtx, store, data, 1, readIndexed, &workersWg, stopBackgroundLoadCh, &listCalls, &listObjects, metav1.ResourceVersionMatchExact, &latestRV)
		case loadListerNotOlderThan:
			startBackgroundListers(bgCtx, store, data, 1, readIndexed, &workersWg, stopBackgroundLoadCh, &listCalls, &listObjects, metav1.ResourceVersionMatchNotOlderThan, &latestRV)
		case loadWatchList:
			startBackgroundWatchListers(bgCtx, store, data, 1, readIndexed, &workersWg, stopBackgroundLoadCh, &listCalls, &listObjects)
		default:
			panic(fmt.Sprintf("Unknown load type: %s", loadType))
		}
	}
	writes.Store(0)
	watchEvents.Store(0)
	listCalls.Store(0)
	listObjects.Store(0)
	customOps.Store(0)
	startMetrics := readRuntimeMetrics()
	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		for pb.Next() {
			i := int(index.Add(1)) % len(data.PodKeys)
			writes.Add(runTraffic(ctx, b, store, data, trafficType, i, &latestRV, tracker))
		}
	})
	elapsedSeconds := b.Elapsed().Seconds()
	endMetrics := readRuntimeMetrics()
	require.NoError(b, waitForConsistent(ctx, store))
	b.ReportMetric(float64(writes.Load())/elapsedSeconds, "writes/s")
	if elapsedSeconds > 0 {
		if endMetrics.allocBytes >= startMetrics.allocBytes {
			b.ReportMetric(float64(endMetrics.allocBytes-startMetrics.allocBytes)/1e6/elapsedSeconds, "alloc-MB/s")
		}
		if endMetrics.gcCPU >= startMetrics.gcCPU {
			b.ReportMetric((endMetrics.gcCPU-startMetrics.gcCPU)/elapsedSeconds, "gc-cpu-s/s")
		}
		if endMetrics.mutexWait >= startMetrics.mutexWait {
			b.ReportMetric((endMetrics.mutexWait-startMetrics.mutexWait)/elapsedSeconds, "mutex-wait-s/s")
		}
	}

	stopBackgroundLoad()
	select {
	case err := <-bgErrCh:
		b.Fatalf("background load %q failed: %v", loadType, err)
	default:
	}

	if customLoad != nil {
		if customLoad.MetricName != "" {
			b.ReportMetric(float64(customOps.Load())/elapsedSeconds, customLoad.MetricName)
		}
	} else {
		switch loadType {
		case loadWatcher:
			b.ReportMetric(float64(watchEvents.Load())/elapsedSeconds, "watch-events/s")
		case loadLister, loadListerExactRV, loadListerNotOlderThan, loadWatchList:
			b.ReportMetric(float64(listCalls.Load())/elapsedSeconds, "list-calls/s")
			b.ReportMetric(float64(listObjects.Load())/elapsedSeconds, "list-objs/s")
		}
	}

	if tracker != nil {
		if p99 := tracker.GetP99Latency(); p99 > 0 {
			b.ReportMetric(p99.Seconds(), "watch-latency-p99-s")
		}
	}
}

func waitForConsistent(ctx context.Context, store storage.Interface) error {
	listOut := &corev1.PodList{}
	err := store.GetList(ctx, "/pods/", storage.ListOptions{
		Recursive: true,
		Predicate: storage.SelectionPredicate{
			Label: labels.Everything(),
			Field: fields.Everything(),
			Limit: 1,
		},
	}, listOut)
	if err != nil {
		return fmt.Errorf("unexpected error waiting for consistency: %w", err)
	}
	return nil
}

func runTraffic(ctx context.Context, b *testing.B, store storage.Interface, data BenchmarkData, trafficType string, index int, latestRV *atomic.Pointer[string], tracker *WatchLatencyTracker) (writes uint64) {
	var podOut *corev1.Pod
	switch trafficType {
	case trafficDeleteCreate:
		podOut = &corev1.Pod{}
		err := store.Delete(ctx, data.PodKeys[index], podOut, nil, storage.ValidateAllObjectFunc, nil, storage.DeleteOptions{})
		if err == nil {
			writes += 1
		} else if !storage.IsNotFound(err) {
			panic(fmt.Sprintf("Unexpected error on Delete %q: %v", data.PodKeys[index], err))
		}
		pod := data.Pods[index].DeepCopy()
		if tracker != nil {
			tracker.RecordWrite(pod)
		}
		podOut = &corev1.Pod{}
		err = store.Create(ctx, data.PodKeys[index], pod, podOut, 0)
		if err == nil {
			writes += 1
			latestRV.Store(&podOut.ResourceVersion)
		} else if !storage.IsExist(err) {
			panic(fmt.Sprintf("Unexpected error on Create %q: %v", data.PodKeys[index], err))
		}
	case trafficPatch:
		podOut = &corev1.Pod{}
		err := store.GuaranteedUpdate(ctx, data.PodKeys[index], podOut, false, nil, patchFunc(index, tracker), nil)
		if err != nil {
			panic(fmt.Sprintf("Unexpected error on Patch %q: %v", data.PodKeys[index], err))
		} else {
			writes += 1
			latestRV.Store(&podOut.ResourceVersion)
		}
	default:
		panic(fmt.Sprintf("Unknown traffic type: %s", trafficType))
	}
	return writes
}

func patchFunc(i int, tracker *WatchLatencyTracker) func(input runtime.Object, res storage.ResponseMeta) (runtime.Object, *uint64, error) {
	return func(input runtime.Object, res storage.ResponseMeta) (runtime.Object, *uint64, error) {
		curr := input.(*corev1.Pod)
		if curr.Annotations == nil {
			curr.Annotations = make(map[string]string)
		}
		curr.Annotations["updated-by-benchmark"] = strconv.Itoa(i)
		if tracker != nil {
			tracker.RecordWrite(curr)
		}
		return curr, nil, nil
	}
}

func startBackgroundWatchers(ctx context.Context, store storage.Interface, data BenchmarkData, count int, readIndexed bool, wg *sync.WaitGroup, stopCh <-chan struct{}, eventCounter *atomic.Uint64) {
	for i := range count {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			opts := storage.ListOptions{
				Recursive: true,
				Predicate: storage.Everything,
			}
			if readIndexed {
				nodeName := "default-node"
				if len(data.NodeNames) > 0 {
					nodeName = data.NodeNames[i%len(data.NodeNames)]
				}
				opts.Predicate.GetAttrs = podAttr
				opts.Predicate.IndexFields = []string{"spec.nodeName"}
				opts.Predicate.Field = fields.SelectorFromSet(fields.Set{"spec.nodeName": nodeName})
			}
			w, err := store.Watch(ctx, "/pods/", opts)
			if err != nil {
				return
			}
			defer w.Stop()
			for {
				select {
				case <-stopCh:
					return
				case <-ctx.Done():
					return
				case ev, ok := <-w.ResultChan():
					if !ok {
						return
					}
					eventCounter.Add(1)
					_ = ev
				}
			}
		}(i)
	}
}

func startBackgroundListers(ctx context.Context, store storage.Interface, data BenchmarkData, count int, readIndexed bool, wg *sync.WaitGroup, stopCh <-chan struct{}, listCounter *atomic.Uint64, objCounter *atomic.Uint64, rvMatch metav1.ResourceVersionMatch, latestRV *atomic.Pointer[string]) {
	for i := range count {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			listOut := &corev1.PodList{}
			ticker := time.NewTicker(10 * time.Millisecond)
			defer ticker.Stop()
			for {
				select {
				case <-stopCh:
					return
				case <-ctx.Done():
					return
				case <-ticker.C:
					opts := storage.ListOptions{
						Recursive:            true,
						ResourceVersionMatch: rvMatch,
						Predicate:            storage.Everything,
					}
					switch rvMatch {
					case metav1.ResourceVersionMatchExact, metav1.ResourceVersionMatchNotOlderThan:
						rv := *latestRV.Load()
						if rv == "0" || rv == "" {
							continue
						}
						opts.ResourceVersion = rv
					case "":
					default:
						panic(fmt.Sprintf("Unknown rvMatch: %s", rvMatch))
					}
					if readIndexed {
						nodeName := "default-node"
						if len(data.NodeNames) > 0 {
							nodeName = data.NodeNames[i%len(data.NodeNames)]
						}
						opts.Predicate.GetAttrs = podAttr
						opts.Predicate.IndexFields = []string{"spec.nodeName"}
						opts.Predicate.Field = fields.SelectorFromSet(fields.Set{"spec.nodeName": nodeName})
					}
					err := store.GetList(ctx, "/pods/", opts, listOut)
					if err == nil {
						listCounter.Add(1)
						objCounter.Add(uint64(len(listOut.Items)))
					}
				}
			}
		}(i)
	}
}

func startBackgroundWatchListers(ctx context.Context, store storage.Interface, data BenchmarkData, count int, readIndexed bool, wg *sync.WaitGroup, stopCh <-chan struct{}, listCounter *atomic.Uint64, objCounter *atomic.Uint64) {
	for i := range count {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			opts := storage.ListOptions{
				Recursive:         true,
				Predicate:         storage.Everything,
				SendInitialEvents: new(true),
			}
			opts.Predicate.AllowWatchBookmarks = true

			if readIndexed {
				nodeName := "default-node"
				if len(data.NodeNames) > 0 {
					nodeName = data.NodeNames[i%len(data.NodeNames)]
				}
				opts.Predicate.GetAttrs = podAttr
				opts.Predicate.IndexFields = []string{"spec.nodeName"}
				opts.Predicate.Field = fields.SelectorFromSet(fields.Set{"spec.nodeName": nodeName})
			}

			for {
				select {
				case <-stopCh:
					return
				case <-ctx.Done():
					return
				default:
				}

				w, err := store.Watch(ctx, "/pods/", opts)
				if err != nil {
					time.Sleep(10 * time.Millisecond)
					continue
				}

				initialFinished := false
				for !initialFinished {
					select {
					case <-stopCh:
						w.Stop()
						return
					case <-ctx.Done():
						w.Stop()
						return
					case ev, ok := <-w.ResultChan():
						if !ok {
							initialFinished = true
							break
						}
						switch ev.Type {
						case watch.Bookmark:
							pod, ok := ev.Object.(*corev1.Pod)
							if !ok {
								panic("Unexpected type in event")
							}
							if pod.Annotations != nil && pod.Annotations[metav1.InitialEventsAnnotationKey] == "true" {
								initialFinished = true
							}
						default:
							objCounter.Add(1)
						}
					}
				}
				w.Stop()
				listCounter.Add(1)
			}
		}(i)
	}
}

func RunBenchmarkStoreList(ctx context.Context, b *testing.B, store storage.Interface, data BenchmarkData, useIndex bool) {
	for _, rvm := range []metav1.ResourceVersionMatch{"", metav1.ResourceVersionMatchExact, metav1.ResourceVersionMatchNotOlderThan} {
		b.Run(fmt.Sprintf("RV=%s", rvm), func(b *testing.B) {
			for _, scope := range []scope{cluster, node, namespace} {
				b.Run(fmt.Sprintf("Scope=%s", scope), func(b *testing.B) {
					var expectedElements int
					switch scope {
					case namespace:
						expectedElements = len(data.Pods) / len(data.NamespaceNames)
					case node:
						expectedElements = len(data.Pods) / len(data.NodeNames)
					case cluster:
						expectedElements = len(data.Pods)
					}
					limitOptions := []int64{0}
					switch {
					case expectedElements > 1000:
						limitOptions = append(limitOptions, 1000)
					case expectedElements > 100:
						limitOptions = append(limitOptions, 100)
					}
					for _, limit := range limitOptions {
						b.Run(fmt.Sprintf("Paginate=%v", limit), func(b *testing.B) {
							runBenchmarkStoreList(ctx, b, store, limit, rvm, scope, data, useIndex)
						})
					}
				})
			}
		})
	}
}

func runBenchmarkStoreList(ctx context.Context, b *testing.B, store storage.Interface, limit int64, match metav1.ResourceVersionMatch, scope scope, data BenchmarkData, useIndex bool) {
	objectCount := atomic.Uint64{}
	listCount := atomic.Uint64{}
	var index atomic.Uint64

	b.SetParallelism(4)
	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		for pb.Next() {
			i := int(index.Add(1))
			resourceVersion := ""
			switch match {
			case metav1.ResourceVersionMatchExact, metav1.ResourceVersionMatchNotOlderThan:
				maxRevision := 1 + len(data.Pods)
				resourceVersion = fmt.Sprintf("%d", maxRevision-99+i%100)
			}
			nodeName := data.NodeNames[i%len(data.NodeNames)]
			namespaceName := data.NamespaceNames[i%len(data.NamespaceNames)]

			opts := storage.ListOptions{
				Recursive:            true,
				ResourceVersion:      resourceVersion,
				ResourceVersionMatch: match,
				Predicate: storage.SelectionPredicate{
					GetAttrs: podAttr,
					Label:    labels.Everything(),
					Field:    fields.Everything(),
					Limit:    limit,
				},
			}
			switch scope {
			case cluster:
				objects, lists := paginateList(ctx, store, "/pods/", opts)
				objectCount.Add(uint64(objects))
				listCount.Add(uint64(lists))
			case node:
				opts.Predicate.Field = fields.SelectorFromSet(fields.Set{"spec.nodeName": nodeName})
				if useIndex {
					opts.Predicate.IndexFields = []string{"spec.nodeName"}
				}
				objects, lists := paginateList(ctx, store, "/pods/", opts)
				if objects == 0 {
					b.Errorf("Scope=Node list for node %q returned no objects", nodeName)
				}
				objectCount.Add(uint64(objects))
				listCount.Add(uint64(lists))
			case namespace:
				objects, lists := paginateList(ctx, store, "/pods/"+namespaceName, opts)
				objectCount.Add(uint64(objects))
				listCount.Add(uint64(lists))
			}
		}
	})
	elapsedSeconds := b.Elapsed().Seconds()
	b.ReportMetric(float64(objectCount.Load())/elapsedSeconds, "list-objs/s")
	b.ReportMetric(float64(listCount.Load())/elapsedSeconds, "list-calls/s")
}

func paginateList(ctx context.Context, store storage.Interface, key string, opts storage.ListOptions) (objectCount int, listCount int) {
	listOut := &corev1.PodList{}
	err := store.GetList(ctx, key, opts, listOut)
	if err != nil {
		panic(fmt.Sprintf("Unexpected error %s", err))
	}
	opts.Predicate.Continue = listOut.Continue
	opts.ResourceVersion = ""
	opts.ResourceVersionMatch = ""
	listCount += 1
	objectCount += len(listOut.Items)
	for opts.Predicate.Continue != "" {
		listOut := &corev1.PodList{}
		err := store.GetList(ctx, key, opts, listOut)
		if err != nil {
			panic(fmt.Sprintf("Unexpected error %s", err))
		}
		opts.Predicate.Continue = listOut.Continue
		listCount += 1
		objectCount += len(listOut.Items)
	}
	return objectCount, listCount
}

func podAttr(obj runtime.Object) (labels.Set, fields.Set, error) {
	pod := obj.(*corev1.Pod)
	return nil, fields.Set{
		"spec.nodeName":      pod.Spec.NodeName,
		"metadata.namespace": pod.Namespace,
	}, nil
}

func PrepareBenchmarkData(namespaceCount, podPerNamespaceCount, nodeCount int) (data BenchmarkData) {
	exemplar := loadExemplarPod()
	data.NodeNames = make([]string, nodeCount)
	for i := 0; i < nodeCount; i++ {
		data.NodeNames[i] = rand.String(10)
	}
	data.NamespaceNames = make([]string, namespaceCount)
	for i := 0; i < namespaceCount; i++ {
		namespace := rand.String(10)
		data.NamespaceNames[i] = namespace
		for j := 0; j < podPerNamespaceCount; j++ {
			p := exemplar.DeepCopy()
			nodeIdx := (i*podPerNamespaceCount + j) % nodeCount
			randomizePod(p, namespace, data.NodeNames[nodeIdx])
			data.Pods = append(data.Pods, p)
			data.PodKeys = append(data.PodKeys, computePodKey(p))
		}
	}
	return data
}

func PrecreateBenchmarkPods(ctx context.Context, store storage.Interface, data BenchmarkData) error {
	podOut := &corev1.Pod{}
	for _, pod := range data.Pods {
		key := computePodKey(pod)
		err := store.Create(ctx, key, pod, podOut, 0)
		if err != nil && !storage.IsExist(err) {
			return fmt.Errorf("unexpected error pre-creating pod %q: %w", key, err)
		}
	}
	return nil
}

type BenchmarkData struct {
	Pods           []*corev1.Pod
	PodKeys        []string
	NamespaceNames []string
	NodeNames      []string
}

func loadExemplarPod() *corev1.Pod {
	var pod corev1.Pod
	if len(exemplarPodYAML) == 0 {
		panic("exemplar pod empty")
	}
	if err := yaml.UnmarshalStrict(exemplarPodYAML, &pod); err != nil {
		panic(fmt.Sprintf("decode exemplar pod: %v", err))
	}
	return &pod
}

func randomizePod(pod *corev1.Pod, ns string, nodeName string) {
	pod.Namespace = ns
	pod.Name = pod.GenerateName + rand.String(10)
	pod.UID = types.UID(rand.String(36))
	pod.ResourceVersion = ""
	pod.Spec.NodeName = nodeName
}

func RunBenchmarkStoreStats(ctx context.Context, b *testing.B, store storage.Interface) {
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, err := store.Stats(ctx)
		if err != nil {
			b.Fatal(err)
		}
	}
}

const latencyTimestampAnnotation = "watch-latency-timestamp"

type WatchLatencyTracker struct {
	clock     clock.Clock
	mu        sync.Mutex
	durations []time.Duration
}

func NewWatchLatencyTracker(clk clock.Clock) *WatchLatencyTracker {
	return &WatchLatencyTracker{
		clock: clk,
	}
}

func (t *WatchLatencyTracker) Reset() {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.durations = nil
}

func (t *WatchLatencyTracker) RecordWrite(obj interface{}) {
	metaObj, ok := obj.(metav1.Object)
	if !ok {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	annotations := metaObj.GetAnnotations()
	if annotations == nil {
		annotations = make(map[string]string)
	}
	annotations[latencyTimestampAnnotation] = serializeTimestamp(t.clock.Now())
	metaObj.SetAnnotations(annotations)
}

func (t *WatchLatencyTracker) HandleEvent(obj interface{}) {
	metaObj, ok := obj.(metav1.Object)
	if !ok {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	annotations := metaObj.GetAnnotations()
	if annotations == nil {
		return
	}
	tStr, ok := annotations[latencyTimestampAnnotation]
	if !ok {
		return
	}
	writeTime, err := parseTimestamp(tStr)
	if err != nil {
		return
	}
	delay := t.clock.Since(writeTime)
	t.durations = append(t.durations, delay)
}

func (t *WatchLatencyTracker) GetP99Latency() time.Duration {
	t.mu.Lock()
	defer t.mu.Unlock()
	if len(t.durations) < 100 {
		return 0
	}
	slices.Sort(t.durations)
	idx := len(t.durations)*99/100 - 1
	return t.durations[idx]
}

func serializeTimestamp(t time.Time) string {
	return strconv.FormatInt(t.UnixNano(), 10)
}

func parseTimestamp(s string) (time.Time, error) {
	tNano, err := strconv.ParseInt(s, 10, 64)
	if err != nil {
		return time.Time{}, err
	}
	return time.Unix(0, tNano), nil
}
