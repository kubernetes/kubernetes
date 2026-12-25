/*
Copyright 2016 The Kubernetes Authors.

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
	"time"

	"k8s.io/apimachinery/pkg/types"
	"k8s.io/kubernetes/pkg/kubelet/container"
)

type fakeCache struct {
	runtime container.Runtime
}

func NewFakeCache(runtime container.Runtime) container.Cache {
	return &fakeCache{runtime: runtime}
}

func (c *fakeCache) Get(ctx context.Context, id types.UID) (*container.PodStatus, error) {
	pod, err := c.runtime.GetPod(ctx, id)
	if err != nil {
		pod = &container.Pod{ID: id}
	}
	return c.runtime.GetPodStatus(ctx, pod)
}

func (c *fakeCache) GetNewerThan(ctx context.Context, id types.UID, minTime time.Time) (*container.PodStatus, error) {
	return c.Get(ctx, id)
}

func (c *fakeCache) HasSynced() bool {
	return true
}

func (c *fakeCache) Set(id types.UID, status *container.PodStatus, err error, timestamp time.Time) (updated bool) {
	return true
}

func (c *fakeCache) Delete(id types.UID) {
}

func (c *fakeCache) UpdateTime(_ time.Time) {
}

func (c *fakeCache) SetObservedTime(id types.UID, timestamp time.Time) {
}
