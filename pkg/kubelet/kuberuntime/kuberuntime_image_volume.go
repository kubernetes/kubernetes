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

package kuberuntime

import (
	"sync"

	"k8s.io/apimachinery/pkg/types"
)

// pulledImageVolumes records the image volumes which have been successfully
// pulled for each pod, keyed by pod UID and volume name, together with the
// image reference which got pulled. Per KEP-4639, the image volume pullPolicy
// is a pod level construct, so this is used to pull image volumes with a
// pullPolicy of Always only once per pod. The records are kept in memory only,
// so a kubelet restart results in at most one additional pull per image volume.
type pulledImageVolumes struct {
	mu   sync.Mutex
	pods map[types.UID]map[string]string
}

// isPulled returns true if the image volume with the provided name has been
// successfully pulled for the pod using the provided image reference.
func (p *pulledImageVolumes) isPulled(podUID types.UID, volumeName, reference string) bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	pulledReference, ok := p.pods[podUID][volumeName]
	return ok && pulledReference == reference
}

// setPulled records that the image volume with the provided name has been
// successfully pulled for the pod using the provided image reference.
func (p *pulledImageVolumes) setPulled(podUID types.UID, volumeName, reference string) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.pods == nil {
		p.pods = make(map[types.UID]map[string]string)
	}
	if p.pods[podUID] == nil {
		p.pods[podUID] = make(map[string]string)
	}
	p.pods[podUID][volumeName] = reference
}

// removeIf removes the records of all pods for which shouldRemove returns true.
func (p *pulledImageVolumes) removeIf(shouldRemove func(types.UID) bool) {
	p.mu.Lock()
	defer p.mu.Unlock()
	for podUID := range p.pods {
		if shouldRemove(podUID) {
			delete(p.pods, podUID)
		}
	}
}
