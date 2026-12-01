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

package mutablecontainerprobes

import (
	v1 "k8s.io/api/core/v1"
	apiequality "k8s.io/apimachinery/pkg/api/equality"
	"k8s.io/apimachinery/pkg/util/version"
	"k8s.io/component-helpers/nodedeclaredfeatures/types"
)

// Feature declares support for changing probes on existing containers.
var Feature = mutableContainerProbesFeature{}

type mutableContainerProbesFeature struct{}

func (mutableContainerProbesFeature) Name() string {
	return "MutableContainerProbes"
}

func (f mutableContainerProbesFeature) Discover(cfg *types.NodeConfiguration) bool {
	return cfg.FeatureGates.Enabled(f.Name())
}

func (f mutableContainerProbesFeature) Requirements() *types.FeatureRequirements {
	return &types.FeatureRequirements{EnabledFeatureGates: []string{f.Name()}}
}

func (mutableContainerProbesFeature) InferForScheduling(*types.PodInfo) bool {
	// An existing probe can run on any node. Only an in-place change needs this feature.
	return false
}

func (mutableContainerProbesFeature) InferForUpdate(oldPod, newPod *types.PodInfo) bool {
	return probesChanged(oldPod.Spec.Containers, newPod.Spec.Containers) ||
		probesChanged(oldPod.Spec.InitContainers, newPod.Spec.InitContainers)
}

func probesChanged(oldContainers, newContainers []v1.Container) bool {
	oldByName := make(map[string]*v1.Container, len(oldContainers))
	for i := range oldContainers {
		oldByName[oldContainers[i].Name] = &oldContainers[i]
	}
	for i := range newContainers {
		c := &newContainers[i]
		old := oldByName[c.Name]
		if old == nil {
			continue
		}
		if !apiequality.Semantic.DeepEqual(old.LivenessProbe, c.LivenessProbe) ||
			!apiequality.Semantic.DeepEqual(old.ReadinessProbe, c.ReadinessProbe) ||
			!apiequality.Semantic.DeepEqual(old.StartupProbe, c.StartupProbe) {
			return true
		}
	}
	return false
}

func (mutableContainerProbesFeature) MaxVersion() *version.Version {
	return nil
}
