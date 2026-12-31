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

package storage

import (
	"context"
	"fmt"
	"math/rand"
	"os"
	"os/exec"
	"path"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/api/apitesting/fuzzer"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apiserver/pkg/registry/generic"
	genericregistry "k8s.io/apiserver/pkg/registry/generic/registry"
	apistorage "k8s.io/apiserver/pkg/storage"
	"k8s.io/apiserver/pkg/storage/cacher"
	"k8s.io/apiserver/pkg/storage/etcd3/testserver"
	"k8s.io/kubernetes/pkg/api/legacyscheme"
	apitesting "k8s.io/kubernetes/pkg/api/testing"
	"k8s.io/kubernetes/pkg/apis/core"
	"k8s.io/kubernetes/test/integration/framework"
)

const mutationReady = "mutation-ready "

func TestInternalResourceMutationSubprocess(t *testing.T) {
	child := os.Getenv("KUBE_MUTATION_TEST_CHILD") == "1"
	endpoint := os.Getenv("KUBE_INTEGRATION_ETCD_URL")
	if !child {
		endpoint = testserver.RunEtcd(t).Endpoints()[0]
	}

	types := legacyscheme.Scheme.KnownTypes(core.SchemeGroupVersion)
	count := 0
	for kind := range types {
		if _, ok := types[kind+"List"]; !ok {
			continue
		}
		count++
		for _, scope := range []struct{ name, namespace string }{
			{name: "cluster"},
			{name: "namespaced", namespace: "ns"},
		} {
			t.Run(kind+"/"+scope.name, func(t *testing.T) {
				if child {
					mutateCachedResource(t, kind, scope.namespace, endpoint)
					return
				}
				t.Parallel()
				checkMutationPanic(t, kind, scope.name, scope.namespace, endpoint)
			})
		}
	}
	require.Positive(t, count, "no core object and list pairs registered")
}

// The detector panics in a background goroutine, so each case runs in a subprocess.
func checkMutationPanic(t *testing.T, kind, scope, namespace, endpoint string) {
	t.Helper()
	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancel()
	// Run only this kind and scope in the child process.
	testName := fmt.Sprintf("^TestInternalResourceMutationSubprocess$/^%s$/^%s$", kind, scope)
	cmd := exec.CommandContext(ctx, os.Args[0], "-test.run="+testName)
	cmd.Env = append(cmd.Environ(),
		"KUBE_MUTATION_TEST_CHILD=1",
		"KUBE_INTEGRATION_ETCD_URL="+endpoint,
		"KUBE_CACHE_MUTATION_DETECTOR=true",
	)
	out, err := cmd.CombinedOutput()
	output := string(out)
	require.NoError(t, ctx.Err(), "child timed out: %s", output)
	require.Error(t, err, "child exited successfully: %s", output)
	var resourceVersion string
	for _, line := range strings.Split(output, "\n") {
		if value, found := strings.CutPrefix(line, mutationReady); found {
			resourceVersion = value
			break
		}
	}
	require.NotEmpty(t, resourceVersion, "child did not reach mutation: %s", output)
	want := fmt.Sprintf("\npanic: watch cache mutation detected for *core.%s %q, admitted at RV %q\n", kind, path.Join(namespace, "target"), resourceVersion)
	require.Contains(t, output, want, "unexpected panic: %s", output)
}

func mutateCachedResource(t *testing.T, kind, namespace, endpoint string) {
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()
	config := newMutationCacheConfig(t, kind, namespace, endpoint)

	obj := config.NewFunc()
	fuzzer.FuzzerFor(apitesting.FuzzerFuncs, rand.NewSource(42), legacyscheme.Codecs).Fill(obj)
	metadata := obj.(metav1.Object)
	metadata.SetName("target")
	metadata.SetNamespace(namespace)
	metadata.SetResourceVersion("")
	metadata.SetLabels(map[string]string{"team": "blue"})
	key, err := config.KeyFunc(obj)
	require.NoError(t, err)
	created := config.NewFunc()
	require.NoError(t, config.Storage.Create(ctx, key, obj, created, 0))
	rv := created.(metav1.Object).GetResourceVersion()

	cache, err := cacher.NewCacherFromConfig(config)
	require.NoError(t, err)
	defer cache.Stop()

	got := config.NewFunc()
	require.NoError(t, cache.Get(ctx, key, apistorage.GetOptions{ResourceVersion: rv}, got))
	labels := got.(metav1.Object).GetLabels()
	require.Equal(t, "blue", labels["team"])
	// GET shares the labels map with the cached object.
	labels["team"] = "red"
	fmt.Println(mutationReady + rv)
	<-ctx.Done()
	t.Fatal("mutation detector did not panic")
}

func newMutationCacheConfig(t *testing.T, kind, namespace, endpoint string) cacher.Config {
	t.Helper()
	object, err := legacyscheme.Scheme.New(core.SchemeGroupVersion.WithKind(kind))
	require.NoError(t, err)
	list, err := legacyscheme.Scheme.New(core.SchemeGroupVersion.WithKind(kind + "List"))
	require.NoError(t, err)
	newObject, newList := object.DeepCopyObject, list.DeepCopyObject
	resource := core.Resource(strings.ToLower(kind))
	prefix := "/" + resource.Resource
	etcdConfig := framework.SharedEtcd()
	etcdConfig.Transport.ServerList = []string{endpoint}
	storageCfg := newEtcdStorageForResource(t, etcdConfig, resource)

	keyFunc := apistorage.NoNamespaceKeyFunc
	reverseKeyFunc := genericregistry.NoNamespaceReverseKeyFunc
	getAttrs := apistorage.DefaultClusterScopedAttr
	if namespace != "" {
		keyFunc = apistorage.NamespaceKeyFunc
		reverseKeyFunc = genericregistry.NamespaceReverseKeyFunc
		getAttrs = apistorage.DefaultNamespaceScopedAttr
	}
	raw, destroy, err := generic.NewRawStorage(storageCfg, newObject, newList, reverseKeyFunc(prefix), prefix)
	require.NoError(t, err)
	t.Cleanup(destroy)

	return cacher.Config{
		Storage:             raw,
		Versioner:           raw.Versioner(),
		GroupResource:       storageCfg.GroupResource,
		EventsHistoryWindow: cacher.DefaultEventFreshDuration,
		ResourcePrefix:      prefix,
		KeyFunc:             func(obj runtime.Object) (string, error) { return keyFunc(prefix+"/", obj) },
		NewFunc:             newObject,
		NewListFunc:         newList,
		GetAttrsFunc:        getAttrs,
		Codec:               storageCfg.Codec,
	}
}
