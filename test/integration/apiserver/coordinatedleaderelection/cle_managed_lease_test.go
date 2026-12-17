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

package leaderelection

import (
	"context"
	"fmt"
	"sync"
	"testing"
	"time"

	v1 "k8s.io/api/coordination/v1"
	v1beta1 "k8s.io/api/coordination/v1beta1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/util/version"
	"k8s.io/apimachinery/pkg/util/wait"
	genericfeatures "k8s.io/apiserver/pkg/features"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	kubernetes "k8s.io/client-go/kubernetes"
	"k8s.io/client-go/rest"
	"k8s.io/client-go/tools/leaderelection"
	"k8s.io/client-go/tools/leaderelection/resourcelock"
	featuregatetesting "k8s.io/component-base/featuregate/testing"
	"k8s.io/klog/v2"
	"k8s.io/ktesting"
	apiservertesting "k8s.io/kubernetes/cmd/kube-apiserver/app/testing"
	"k8s.io/kubernetes/pkg/controlplane/apiserver"
	"k8s.io/kubernetes/test/integration/framework"
	"k8s.io/utils/ptr"
)

func TestSingleLeaseCandidate(t *testing.T) {
	tests := []struct {
		name                   string
		preferredStrategy      v1.CoordinatedLeaseStrategy
		expectedHolderIdentity *string
	}{
		{
			name:                   "default strategy, has lease identity",
			preferredStrategy:      v1.OldestEmulationVersion,
			expectedHolderIdentity: ptr.To("foo1"),
		},
	}
	// v1beta1 LeaseCandidate is no longer served after 1.38.
	featuregatetesting.SetFeatureGateEmulationVersionDuringTest(t, utilfeature.DefaultFeatureGate, version.MajorMinor(1, 38))
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, genericfeatures.CoordinatedLeaderElection, true)

	flags := []string{fmt.Sprintf("--runtime-config=%s=true", v1beta1.SchemeGroupVersion)}
	server, err := apiservertesting.StartTestServer(t, apiservertesting.NewDefaultTestServerOptions(), flags, framework.SharedEtcd())
	if err != nil {
		t.Fatal(err)
	}
	defer server.TearDownFn()
	config := server.ClientConfig

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			tCtx := ktesting.Init(t)

			cletest := setupCLE(config, tCtx, t)
			defer cletest.cleanup()
			go cletest.createAndRunFakeController(tCtx.Logger(), "foo1", "default", "foo", "1.20.0", "1.20.0", tc.preferredStrategy)
			cletest.pollForLease(tCtx, "foo", "default", tc.expectedHolderIdentity)
		})
	}
}

func TestSingleLeaseCandidateUsingThirdPartyStrategy(t *testing.T) {
	tests := []struct {
		name                   string
		preferredStrategy      v1.CoordinatedLeaseStrategy
		expectedHolderIdentity *string
	}{
		{
			name:              "third party strategy, no holder identity",
			preferredStrategy: v1.CoordinatedLeaseStrategy("foo.com/bar"),
			// Because a third-party CoordinatedLeaseStrategy is in use,
			// the coordinated leader election controller doesn't manage
			// the lease's leader election and does not set the holder identity,
			// and leave it to some other controller. The lease will be created
			// with the strategy set but holderIdentity set to nil.
			expectedHolderIdentity: nil,
		},
	}
	// v1beta1 LeaseCandidate is no longer served after 1.38.
	featuregatetesting.SetFeatureGateEmulationVersionDuringTest(t, utilfeature.DefaultFeatureGate, version.MajorMinor(1, 38))
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, genericfeatures.CoordinatedLeaderElection, true)
	flags := []string{fmt.Sprintf("--runtime-config=%s=true", v1beta1.SchemeGroupVersion)}
	server, err := apiservertesting.StartTestServer(t, apiservertesting.NewDefaultTestServerOptions(), flags, framework.SharedEtcd())
	if err != nil {
		t.Fatal(err)
	}
	defer server.TearDownFn()
	config := server.ClientConfig

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			tCtx := ktesting.Init(t)

			cletest := setupCLE(config, tCtx, t)
			defer cletest.cleanup()
			go cletest.createAndRunFakeController(tCtx.Logger(), "foo1", "default", "foo", "1.20.0", "1.20.0", tc.preferredStrategy)
			cletest.pollForLease(tCtx, "foo", "default", tc.expectedHolderIdentity)
		})
	}
}

func TestMultipleLeaseCandidate(t *testing.T) {
	tests := []struct {
		name                   string
		preferredStrategy      v1.CoordinatedLeaseStrategy
		expectedHolderIdentity *string
	}{
		{
			name:              "default strategy, has lease identity",
			preferredStrategy: v1.OldestEmulationVersion,
			// Because the OldestEmulationVersion strategy is used here, the
			// the coordinated leader election controller will pick the candidate
			// with OldestEmulationVersion and OldestBinaryVersion.
			expectedHolderIdentity: ptr.To("baz3"),
		},
	}
	// v1beta1 LeaseCandidate is no longer served after 1.38.
	featuregatetesting.SetFeatureGateEmulationVersionDuringTest(t, utilfeature.DefaultFeatureGate, version.MajorMinor(1, 38))
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, genericfeatures.CoordinatedLeaderElection, true)

	flags := []string{fmt.Sprintf("--runtime-config=%s=true", v1beta1.SchemeGroupVersion)}
	server, err := apiservertesting.StartTestServer(t, apiservertesting.NewDefaultTestServerOptions(), flags, framework.SharedEtcd())
	if err != nil {
		t.Fatal(err)
	}
	defer server.TearDownFn()
	config := server.ClientConfig

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			tCtx := ktesting.Init(t)

			cletest := setupCLE(config, tCtx, t)
			defer cletest.cleanup()
			go cletest.createAndRunFakeController(tCtx.Logger().WithName("baz1"), "baz1", "default", "baz", "1.20.0", "1.20.0", tc.preferredStrategy)
			go cletest.createAndRunFakeController(tCtx.Logger().WithName("baz2"), "baz2", "default", "baz", "1.20.0", "1.19.0", tc.preferredStrategy)
			go cletest.createAndRunFakeController(tCtx.Logger().WithName("baz3"), "baz3", "default", "baz", "1.19.0", "1.19.0", tc.preferredStrategy)
			go cletest.createAndRunFakeController(tCtx.Logger().WithName("baz4"), "baz4", "default", "baz", "1.20.0", "1.19.0", tc.preferredStrategy)
			cletest.pollForLease(tCtx, "baz", "default", tc.expectedHolderIdentity)
		})
	}
}

func TestMultipleLeaseCandidateUsingThirdPartyStrategy(t *testing.T) {
	tests := []struct {
		name                   string
		preferredStrategy      v1.CoordinatedLeaseStrategy
		expectedHolderIdentity *string
	}{
		{
			name:              "third party strategy, no holder identity",
			preferredStrategy: v1.CoordinatedLeaseStrategy("foo.com/bar"),
			// Because a third-party CoordinatedLeaseStrategy is in use,
			// the coordinated leader election controller doesn't manage
			// the lease's leader election and does not set the holder identity,
			// and leave it to some other controller. The lease will be created
			// with the strategy set but holderIdentity set to nil.
			expectedHolderIdentity: nil,
		},
	}
	// v1beta1 LeaseCandidate is no longer served after 1.38.
	featuregatetesting.SetFeatureGateEmulationVersionDuringTest(t, utilfeature.DefaultFeatureGate, version.MajorMinor(1, 38))
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, genericfeatures.CoordinatedLeaderElection, true)
	flags := []string{fmt.Sprintf("--runtime-config=%s=true", v1beta1.SchemeGroupVersion)}

	server, err := apiservertesting.StartTestServer(t, apiservertesting.NewDefaultTestServerOptions(), flags, framework.SharedEtcd())
	if err != nil {
		t.Fatal(err)
	}
	defer server.TearDownFn()
	config := server.ClientConfig

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			tCtx := ktesting.Init(t)

			cletest := setupCLE(config, tCtx, t)
			defer cletest.cleanup()
			go cletest.createAndRunFakeController(tCtx.Logger().WithName("baz1"), "baz1", "default", "baz", "1.20.0", "1.20.0", tc.preferredStrategy)
			go cletest.createAndRunFakeController(tCtx.Logger().WithName("baz2"), "baz2", "default", "baz", "1.20.0", "1.19.0", tc.preferredStrategy)
			go cletest.createAndRunFakeController(tCtx.Logger().WithName("baz3"), "baz3", "default", "baz", "1.19.0", "1.19.0", tc.preferredStrategy)
			go cletest.createAndRunFakeController(tCtx.Logger().WithName("baz4"), "baz4", "default", "baz", "1.2.0", "1.19.0", tc.preferredStrategy)
			go cletest.createAndRunFakeController(tCtx.Logger().WithName("baz5"), "baz5", "default", "baz", "1.20.0", "1.19.0", tc.preferredStrategy)
			cletest.pollForLease(tCtx, "baz", "default", tc.expectedHolderIdentity)
		})
	}
}

func TestLeaseSwapIfBetterAvailable(t *testing.T) {
	tCtx := ktesting.Init(t)
	// v1beta1 LeaseCandidate is no longer served after 1.38.
	featuregatetesting.SetFeatureGateEmulationVersionDuringTest(t, utilfeature.DefaultFeatureGate, version.MajorMinor(1, 38))
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, genericfeatures.CoordinatedLeaderElection, true)

	flags := []string{fmt.Sprintf("--runtime-config=%s=true", v1beta1.SchemeGroupVersion)}
	server, err := apiservertesting.StartTestServer(t, apiservertesting.NewDefaultTestServerOptions(), flags, framework.SharedEtcd())
	if err != nil {
		t.Fatal(err)
	}
	defer server.TearDownFn()
	config := server.ClientConfig

	cletest := setupCLE(config, tCtx, t)
	defer cletest.cleanup()

	go cletest.createAndRunFakeController(tCtx.Logger().WithName("bar1"), "bar1", "default", "bar", "1.20.0", "1.20.0", v1.OldestEmulationVersion)
	cletest.pollForLease(tCtx, "bar", "default", new("bar1"))
	go cletest.createAndRunFakeController(tCtx.Logger().WithName("bar2"), "bar2", "default", "bar", "1.19.0", "1.19.0", v1.OldestEmulationVersion)
	cletest.pollForLease(tCtx, "bar", "default", new("bar2"))
}

// TestUpgradeSkew tests that a legacy client and a CLE aware client operating on the same lease do not cause errors
func TestUpgradeSkew(t *testing.T) {
	tCtx := ktesting.Init(t)
	// v1beta1 LeaseCandidate is no longer served after 1.38.
	featuregatetesting.SetFeatureGateEmulationVersionDuringTest(t, utilfeature.DefaultFeatureGate, version.MajorMinor(1, 38))
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, genericfeatures.CoordinatedLeaderElection, true)

	flags := []string{fmt.Sprintf("--runtime-config=%s=true", v1beta1.SchemeGroupVersion)}
	server, err := apiservertesting.StartTestServer(t, apiservertesting.NewDefaultTestServerOptions(), flags, framework.SharedEtcd())
	if err != nil {
		t.Fatal(err)
	}
	defer server.TearDownFn()
	config := server.ClientConfig

	cletest := setupCLE(config, tCtx, t)
	defer cletest.cleanup()

	go cletest.createAndRunFakeLegacyController("foo1-130", "default", "foobar")
	cletest.pollForLease(tCtx, "foobar", "default", new("foo1-130"))
	go cletest.createAndRunFakeController(tCtx.Logger().WithName("foo1-131"), "foo1-131", "default", "foobar", "1.31.0", "1.31.0", v1.OldestEmulationVersion)
	// running a new controller should not kick off old leader
	cletest.pollForLease(tCtx, "foobar", "default", new("foo1-130"))
	cletest.cancelController("foo1-130", "default")
	cletest.pollForLease(tCtx, "foobar", "default", new("foo1-131"))
}

func TestLeaseCandidateCleanup(t *testing.T) {
	// v1beta1 LeaseCandidate is no longer served after 1.38.
	featuregatetesting.SetFeatureGateEmulationVersionDuringTest(t, utilfeature.DefaultFeatureGate, version.MajorMinor(1, 38))
	featuregatetesting.SetFeatureGateDuringTest(t, utilfeature.DefaultFeatureGate, genericfeatures.CoordinatedLeaderElection, true)
	apiserver.LeaseCandidateGCPeriod = 500 * time.Millisecond

	defer func() {
		apiserver.LeaseCandidateGCPeriod = 30 * time.Minute
	}()

	flags := []string{
		fmt.Sprintf("--runtime-config=%s=true", v1beta1.SchemeGroupVersion),
		"--coordinated-leadership-lease-duration=5s",
		"--coordinated-leadership-renew-deadline=3s",
		"--coordinated-leadership-retry-period=1s",
	}
	server, err := apiservertesting.StartTestServer(t, apiservertesting.NewDefaultTestServerOptions(), flags, framework.SharedEtcd())
	if err != nil {
		t.Fatal(err)
	}
	defer server.TearDownFn()
	config := server.ClientConfig
	clientset, err := kubernetes.NewForConfig(config)
	if err != nil {
		t.Fatal(err)
	}
	expiredLC := &v1beta1.LeaseCandidate{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "expired",
			Namespace: "default",
		},
		Spec: v1beta1.LeaseCandidateSpec{
			LeaseName:        "foobaz",
			BinaryVersion:    "0.1.0",
			EmulationVersion: "0.1.0",
			Strategy:         v1.OldestEmulationVersion,
			RenewTime:        &metav1.MicroTime{Time: time.Now().Add(-2 * time.Hour)},
			PingTime:         &metav1.MicroTime{Time: time.Now().Add(-1 * time.Hour)},
		},
	}
	tCtx := ktesting.Init(t)
	_, err = clientset.CoordinationV1beta1().LeaseCandidates("default").Create(tCtx, expiredLC, metav1.CreateOptions{})
	if err != nil {
		t.Fatal(err)
	}

	err = wait.PollUntilContextTimeout(tCtx, 200*time.Millisecond, wait.ForeverTestTimeout, true, func(ctx context.Context) (done bool, err error) {
		_, err = clientset.CoordinationV1beta1().LeaseCandidates("default").Get(ctx, "expired", metav1.GetOptions{})
		if apierrors.IsNotFound(err) {
			return true, nil
		}
		return false, nil
	})
	if err != nil {
		t.Fatalf("Timeout waiting for leasecandidate gc: %v", err)
	}

}

type ctxCancelPair struct {
	ctx    context.Context
	cancel func()
}
type cleTest struct {
	config    *rest.Config
	clientset *kubernetes.Clientset
	t         *testing.T
	mu        sync.Mutex
	ctx       context.Context
	ctxList   map[string]ctxCancelPair
}

func (t *cleTest) createAndRunFakeLegacyController(name string, namespace string, targetLease string) {
	ctx, cancel := context.WithCancel(t.ctx)
	t.mu.Lock()
	defer t.mu.Unlock()
	t.ctxList[name+"/"+namespace] = ctxCancelPair{ctx, cancel}

	electionChecker := leaderelection.NewLeaderHealthzAdaptor(time.Second * 20)
	go leaderElectAndRunUncoordinated(ctx, t.config, name, electionChecker,
		namespace,
		"leases",
		targetLease,
		leaderelection.LeaderCallbacks{
			OnStartedLeading: func(ctx context.Context) {
				klog.Info("Elected leader, starting..")
			},
			OnStoppedLeading: func() {
				klog.Errorf("%s Lost leadership, stopping", name)
			},
		})

}
func (t *cleTest) createAndRunFakeController(logger klog.Logger, name string, namespace string, targetLease string, binaryVersion string, compatibilityVersion string, preferredStrategy v1.CoordinatedLeaseStrategy) {
	identityLease, _, err := leaderelection.NewCandidateWithConfig(leaderelection.CandidateConfig{
		Clientset:          t.clientset,
		CandidateNamespace: namespace,
		CandidateName:      name,
		TargetLease:        targetLease,
		BinaryVersion:      binaryVersion,
		EmulationVersion:   compatibilityVersion,
		Strategy:           preferredStrategy,
		Logger:             new(logger),
	})
	if err != nil {
		t.t.Error(err)
	}

	ctx, cancel := context.WithCancel(t.ctx)
	ctx = klog.NewContext(ctx, logger)
	t.mu.Lock()
	t.ctxList[name+"/"+namespace] = ctxCancelPair{ctx, cancel}
	t.mu.Unlock()
	go identityLease.Run(ctx)

	electionChecker := leaderelection.NewLeaderHealthzAdaptor(time.Second * 20)
	go leaderElectAndRunCoordinated(ctx, t.config, name, electionChecker,
		namespace,
		"leases",
		targetLease,
		leaderelection.LeaderCallbacks{
			OnStartedLeading: func(ctx context.Context) {
				klog.Info("Elected leader, starting..")
			},
			OnStoppedLeading: func() {
				klog.Errorf("%s Lost leadership, stopping", name)
				// klog.FlushAndExit(klog.ExitFlushTimeout, 1)
			},
		})
}

func leaderElectAndRunUncoordinated(ctx context.Context, kubeconfig *rest.Config, lockIdentity string, electionChecker *leaderelection.HealthzAdaptor, resourceNamespace, resourceLock, leaseName string, callbacks leaderelection.LeaderCallbacks) {
	leaderElectAndRun(ctx, kubeconfig, lockIdentity, electionChecker, resourceNamespace, resourceLock, leaseName, callbacks, false)
}

func leaderElectAndRunCoordinated(ctx context.Context, kubeconfig *rest.Config, lockIdentity string, electionChecker *leaderelection.HealthzAdaptor, resourceNamespace, resourceLock, leaseName string, callbacks leaderelection.LeaderCallbacks) {
	leaderElectAndRun(ctx, kubeconfig, lockIdentity, electionChecker, resourceNamespace, resourceLock, leaseName, callbacks, true)
}

func leaderElectAndRun(ctx context.Context, kubeconfig *rest.Config, lockIdentity string, electionChecker *leaderelection.HealthzAdaptor, resourceNamespace, resourceLock, leaseName string, callbacks leaderelection.LeaderCallbacks, coordinated bool) {
	logger := klog.FromContext(ctx)
	rl, err := resourcelock.NewFromKubeconfig(resourceLock,
		resourceNamespace,
		leaseName,
		resourcelock.ResourceLockConfig{
			Identity: lockIdentity,
		},
		kubeconfig,
		5*time.Second)
	if err != nil {
		logger.Error(err, "Error creating lock")
		klog.FlushAndExit(klog.ExitFlushTimeout, 1)
	}

	leaderelection.RunOrDie(ctx, leaderelection.LeaderElectionConfig{
		Lock:          rl,
		LeaseDuration: 5 * time.Second,
		RenewDeadline: 3 * time.Second,
		RetryPeriod:   2 * time.Second,
		Callbacks:     callbacks,
		WatchDog:      electionChecker,
		Name:          leaseName,
		Coordinated:   coordinated,
	})
}

func (t *cleTest) pollForLease(ctx context.Context, name, namespace string, holder *string) {
	err := wait.PollUntilContextTimeout(ctx, 1000*time.Millisecond, 25*time.Second, true, func(ctx context.Context) (done bool, err error) {
		lease, err := t.clientset.CoordinationV1().Leases(namespace).Get(ctx, name, metav1.GetOptions{})
		if err != nil {
			fmt.Println(err)
			return false, nil
		}
		if holder == nil {
			return lease.Spec.HolderIdentity == nil, nil
		}
		return lease.Spec.HolderIdentity != nil && *lease.Spec.HolderIdentity == *holder, nil
	})
	if err != nil {
		t.t.Fatalf("timeout waiting for Lease %s %s err: %v", name, namespace, err)
	}
}

func (t *cleTest) cancelController(name, namespace string) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.ctxList[name+"/"+namespace].cancel()
	delete(t.ctxList, name+"/"+namespace)
}

func (t *cleTest) cleanup() {
	err := t.clientset.CoordinationV1().Leases("kube-system").Delete(context.TODO(), "leader-election-controller", metav1.DeleteOptions{})
	if err != nil && !apierrors.IsNotFound(err) {
		t.t.Error(err)
	}
}

func setupCLE(config *rest.Config, ctx context.Context, t *testing.T) *cleTest {
	clientset, err := kubernetes.NewForConfig(config)
	if err != nil {
		t.Fatal(err)
	}

	return &cleTest{
		config:    config,
		clientset: clientset,
		ctx:       ctx,
		ctxList:   map[string]ctxCancelPair{},
		t:         t,
	}
}
