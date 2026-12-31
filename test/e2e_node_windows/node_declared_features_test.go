//go:build windows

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

package e2enodewindows

import (
	"context"
	"slices"

	"github.com/onsi/ginkgo/v2"
	"github.com/onsi/gomega"

	v1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/component-helpers/nodedeclaredfeatures/features/cgroupnamespaces"
	"k8s.io/component-helpers/nodedeclaredfeatures/features/cgroupoptions"
	"k8s.io/component-helpers/nodedeclaredfeatures/features/dranodeallocatableresources"
	"k8s.io/component-helpers/nodedeclaredfeatures/features/draoptionalnodeoperations"
	"k8s.io/component-helpers/nodedeclaredfeatures/features/dynamiccontainers"
	"k8s.io/component-helpers/nodedeclaredfeatures/features/extendwebsocketstokubelet"
	"k8s.io/component-helpers/nodedeclaredfeatures/features/inplacepodresize"
	"k8s.io/component-helpers/nodedeclaredfeatures/features/perpodpidlimit"
	"k8s.io/component-helpers/nodedeclaredfeatures/features/podcertificatesmldsa"
	"k8s.io/component-helpers/nodedeclaredfeatures/features/restartallcontainers"
	"k8s.io/component-helpers/nodedeclaredfeatures/features/securityprofileoci"
	"k8s.io/component-helpers/nodedeclaredfeatures/features/usernamespaceshostnetwork"
	"k8s.io/component-helpers/nodedeclaredfeatures/features/volumebindmountoptions"
	"k8s.io/kubernetes/pkg/features"
	"k8s.io/kubernetes/test/e2e/feature"
	"k8s.io/kubernetes/test/e2e/framework"
	admissionapi "k8s.io/pod-security-admission/api"
)

var _ = SIGWindowsDescribe(feature.Windows, func() {
	f := framework.NewDefaultFramework("node-declared-features-windows")
	f.NamespacePodSecurityLevel = admissionapi.LevelBaseline

	ginkgo.It("should report only Windows-supported features in node.status.declaredFeatures", func(ctx context.Context) {
		node, err := f.ClientSet.CoreV1().Nodes().Get(ctx, framework.TestContext.NodeName, metav1.GetOptions{})
		framework.ExpectNoError(err)
		gomega.Expect(node.Status.NodeInfo.OperatingSystem).To(gomega.Equal(string(v1.Windows)))

		declared := node.Status.DeclaredFeatures
		gomega.Expect(slices.IsSorted(declared)).To(gomega.BeTrueBecause("node.status.declaredFeatures must be sorted: %v", declared))

		deduped := slices.Clone(declared)
		deduped = slices.Compact(deduped)
		gomega.Expect(deduped).To(gomega.Equal(declared), "node.status.declaredFeatures must not contain duplicates")

		gomega.Expect(declared).To(gomega.ContainElement(extendwebsocketstokubelet.ExtendWebSocketsToKubeletFeatureGate))
		if utilfeature.DefaultFeatureGate.Enabled(features.RestartAllContainersOnContainerExits) {
			gomega.Expect(declared).To(gomega.ContainElement(restartallcontainers.RestartAllContainersOnContainerExits))
		}
		if utilfeature.DefaultFeatureGate.Enabled(features.PodCertificateMLDSA) {
			gomega.Expect(declared).To(gomega.ContainElement(podcertificatesmldsa.PodCertificateMLDSAFeature))
		}

		linuxOnlyFeatures := []string{
			inplacepodresize.PodLevelResourcesResizeFeature.Name(),
			inplacepodresize.NonSidecarInitContainerResizeFeature.Name(),
			inplacepodresize.MemoryBackedVolumesResizeFeature.Name(),
			dranodeallocatableresources.Feature.Name(),
			draoptionalnodeoperations.Feature.Name(),
			perpodpidlimit.Feature.Name(),
			dynamiccontainers.Feature.Name(),
			cgroupnamespaces.Feature.Name(),
			cgroupoptions.Feature.Name(),
			usernamespaceshostnetwork.Feature.Name(),
			securityprofileoci.Feature.Name(),
			volumebindmountoptions.Feature.Name(),
		}
		for _, unsupported := range linuxOnlyFeatures {
			gomega.Expect(declared).NotTo(gomega.ContainElement(unsupported), "Windows node must not declare Linux-only feature %q", unsupported)
		}
	})
})
