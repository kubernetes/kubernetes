/*
Copyright 2014 The Kubernetes Authors.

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

// Package app implements a server that runs a set of active
// components.  This includes replication controllers, service endpoints and
// nodes.
package app

import (
	"context"
	"errors"
	"fmt"
	"math/rand"
	"net/http"
	"os"
	"sync"
	"time"

	"github.com/blang/semver/v4"
	"github.com/spf13/cobra"

	coordinationv1 "k8s.io/api/coordination/v1"
	corev1 "k8s.io/api/core/v1"
	apiextensionsclientset "k8s.io/apiextensions-api/pkg/client/clientset/clientset"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/fields"
	"k8s.io/apimachinery/pkg/runtime/schema"
	utilerrors "k8s.io/apimachinery/pkg/util/errors"
	utilruntime "k8s.io/apimachinery/pkg/util/runtime"
	"k8s.io/apimachinery/pkg/util/sets"
	"k8s.io/apimachinery/pkg/util/uuid"
	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/apiserver/pkg/server/flagz"
	"k8s.io/apiserver/pkg/server/healthz"
	"k8s.io/apiserver/pkg/server/mux"
	"k8s.io/apiserver/pkg/server/signals"
	"k8s.io/apiserver/pkg/server/statusz"
	utilfeature "k8s.io/apiserver/pkg/util/feature"
	"k8s.io/client-go/discovery"
	cacheddiscovery "k8s.io/client-go/discovery/cached/memory"
	clientgofeaturegate "k8s.io/client-go/features"
	"k8s.io/client-go/informers"
	corev1informers "k8s.io/client-go/informers/core/v1"
	"k8s.io/client-go/kubernetes"
	v1core "k8s.io/client-go/kubernetes/typed/core/v1"
	"k8s.io/client-go/metadata/metadatainformer"
	restclient "k8s.io/client-go/rest"
	"k8s.io/client-go/restmapper"
	"k8s.io/client-go/tools/cache"
	"k8s.io/client-go/tools/leaderelection"
	"k8s.io/client-go/tools/leaderelection/resourcelock"
	"k8s.io/client-go/transport"
	certutil "k8s.io/client-go/util/cert"
	bootstrapapi "k8s.io/cluster-bootstrap/token/api"
	cliflag "k8s.io/component-base/cli/flag"
	"k8s.io/component-base/cli/globalflag"
	basecompatibility "k8s.io/component-base/compatibility"
	"k8s.io/component-base/configz"
	"k8s.io/component-base/featuregate"
	"k8s.io/component-base/logs"
	logsapi "k8s.io/component-base/logs/api/v1"
	metricsfeatures "k8s.io/component-base/metrics/features"
	controllersmetrics "k8s.io/component-base/metrics/prometheus/controllers"
	featuremetrics "k8s.io/component-base/metrics/prometheus/feature"
	"k8s.io/component-base/metrics/prometheus/slis"
	"k8s.io/component-base/term"
	utilversion "k8s.io/component-base/version"
	"k8s.io/component-base/version/verflag"
	zpagesfeatures "k8s.io/component-base/zpages/features"
	genericcontrollermanager "k8s.io/controller-manager/app"
	"k8s.io/controller-manager/controller"
	"k8s.io/controller-manager/pkg/clientbuilder"
	cmfeatures "k8s.io/controller-manager/pkg/features"
	controllerhealthz "k8s.io/controller-manager/pkg/healthz"
	"k8s.io/controller-manager/pkg/informerfactory"
	"k8s.io/controller-manager/pkg/leadermigration"
	"k8s.io/klog/v2"
	configv1alpha1 "k8s.io/kube-controller-manager/config/v1alpha1"
	"k8s.io/kubernetes/cmd/kube-controller-manager/app/config"
	"k8s.io/kubernetes/cmd/kube-controller-manager/app/options"
	"k8s.io/kubernetes/cmd/kube-controller-manager/names"
	kubectrlmgrconfig "k8s.io/kubernetes/pkg/controller/apis/config"
	configv1alpha1conversion "k8s.io/kubernetes/pkg/controller/apis/config/v1alpha1"
	"k8s.io/kubernetes/pkg/controller/certificates/rootcacertpublisher"
	garbagecollector "k8s.io/kubernetes/pkg/controller/garbagecollector"
	"k8s.io/kubernetes/pkg/controller/podautoscaler/metrics"
	kubefeatures "k8s.io/kubernetes/pkg/features"
	resourceclient "k8s.io/metrics/pkg/client/clientset/versioned/typed/metrics/v1beta1"
	"k8s.io/metrics/pkg/client/custom_metrics"
	"k8s.io/metrics/pkg/client/external_metrics"
)

func init() {
	utilruntime.Must(logsapi.AddFeatureGates(utilfeature.DefaultMutableFeatureGate))
	utilruntime.Must(metricsfeatures.AddFeatureGates(utilfeature.DefaultMutableFeatureGate))
}

const (
	// ControllerStartJitter is the Jitter used when starting controller managers
	ControllerStartJitter = 1.0
	// ConfigzName is the name used for register kube-controller manager /configz, same with GroupName.
	ConfigzName = "kubecontrollermanager.config.k8s.io"
	// kubeControllerManager defines variable used internally when referring to cloud-controller-manager component
	kubeControllerManager = "kube-controller-manager"
)

// NewControllerManagerCommand creates a *cobra.Command object with default parameters
func NewControllerManagerCommand() *cobra.Command {
	s, err := options.NewKubeControllerManagerOptions()
	if err != nil {
		klog.Background().Error(err, "Unable to initialize command options")
		klog.FlushAndExit(klog.ExitFlushTimeout, 1)
	}

	cmd := &cobra.Command{
		Use: kubeControllerManager,
		Long: `The Kubernetes controller manager is a daemon that embeds
the core control loops shipped with Kubernetes. In applications of robotics and
automation, a control loop is a non-terminating loop that regulates the state of
the system. In Kubernetes, a controller is a control loop that watches the shared
state of the cluster through the apiserver and makes changes attempting to move the
current state towards the desired state. Examples of controllers that ship with
Kubernetes today are the replication controller, endpoints controller, namespace
controller, and serviceaccounts controller.`,
		PersistentPreRunE: func(*cobra.Command, []string) error {
			// silence client-go warnings.
			// kube-controller-manager generically watches APIs (including deprecated ones),
			// and CI ensures it works properly against matching kube-apiserver versions.
			restclient.SetDefaultWarningHandler(restclient.NoWarnings{})
			// makes sure feature gates are set before RunE.
			return s.ComponentGlobalsRegistry.Set()
		},
		RunE: func(cmd *cobra.Command, args []string) error {
			verflag.PrintAndExitIfRequested()

			// Activate logging as soon as possible, after that
			// show flags with the final logging configuration.
			if err := logsapi.ValidateAndApply(s.Logs, utilfeature.DefaultFeatureGate); err != nil {
				return err
			}
			cliflag.PrintFlags(cmd.Flags())

			// We use context.Background() here still because using signals.SetupSignalContext() would cause
			// components like the event broadcaster to terminate on signal immediately, which is not what we want.
			// Termination for that case is being handled explicitly in Run() later on.
			ctx := context.Background()
			c, err := s.Config(ctx, KnownControllers(), ControllersDisabledByDefault(), ControllerAliases())
			if err != nil {
				return err
			}

			// add feature enablement metrics
			fg := s.ComponentGlobalsRegistry.FeatureGateFor(basecompatibility.DefaultKubeComponent)
			fg.(featuregate.MutableFeatureGate).AddMetrics(featuremetrics.RecordFeatureInfo)
			// add component version metrics
			s.ComponentGlobalsRegistry.AddMetrics()

			if utilfeature.DefaultFeatureGate.Enabled(cmfeatures.ControllerManagerReleaseLeaderElectionLockOnExit) {
				ctx = signals.SetupSignalContext()
			}
			return Run(ctx, c.Complete())
		},
		Args: func(cmd *cobra.Command, args []string) error {
			for _, arg := range args {
				if len(arg) > 0 {
					return fmt.Errorf("%q does not take any arguments, got %q", cmd.CommandPath(), args)
				}
			}
			return nil
		},
	}

	fs := cmd.Flags()
	namedFlagSets := s.Flags(KnownControllers(), ControllersDisabledByDefault(), ControllerAliases())
	s.ParsedFlags = &namedFlagSets
	verflag.AddFlags(namedFlagSets.FlagSet("global"))
	globalflag.AddGlobalFlags(namedFlagSets.FlagSet("global"), cmd.Name(), logs.SkipLoggingConfigurationFlags())
	for _, f := range namedFlagSets.FlagSets {
		fs.AddFlagSet(f)
	}

	cols, _, _ := term.TerminalSize(cmd.OutOrStdout())
	cliflag.SetUsageAndHelpFunc(cmd, namedFlagSets, cols)

	return cmd
}

// ResyncPeriod returns a function which generates a duration each time it is
// invoked; this is because that multiple controllers don't get into lock-step.
func ResyncPeriod(c *config.CompletedConfig) func() time.Duration {
	return func() time.Duration {
		factor := rand.Float64() + 1
		return time.Duration(float64(c.ComponentConfig.Generic.MinResyncPeriod.Nanoseconds()) * factor)
	}
}

// Run runs the KubeControllerManagerOptions.
func Run(ctx context.Context, c *config.CompletedConfig) error {
	logger := klog.FromContext(ctx)

	// To help debugging, immediately log version
	logger.Info("Starting", "version", utilversion.Get())

	logger.Info("Golang settings", "GOGC", os.Getenv("GOGC"), "GOMAXPROCS", os.Getenv("GOMAXPROCS"), "GOTRACEBACK", os.Getenv("GOTRACEBACK"))

	// Start events processing pipeline.
	c.EventBroadcaster.StartStructuredLogging(0)
	c.EventBroadcaster.StartRecordingToSink(&v1core.EventSinkImpl{Interface: c.Client.CoreV1().Events("")})
	defer c.EventBroadcaster.Shutdown()

	externalConfig := &configv1alpha1.KubeControllerManagerConfiguration{}
	if err := configv1alpha1conversion.Convert_config_KubeControllerManagerConfiguration_To_v1alpha1_KubeControllerManagerConfiguration(&c.ComponentConfig, externalConfig, nil); err != nil {
		return fmt.Errorf("unable to convert configz: %w", err)
	}
	externalConfig.SetGroupVersionKind(configv1alpha1.SchemeGroupVersion.WithKind("KubeControllerManagerConfiguration"))

	if cfgz, err := configz.New(ConfigzName); err != nil {
		return fmt.Errorf("unable to register configz: %w", err)
	} else if err := cfgz.Set(externalConfig); err != nil {
		return fmt.Errorf("unable to set configz: %w", err)
	}

	// Setup any healthz checks we will want to use.
	var checks []healthz.HealthChecker
	var electionChecker *leaderelection.HealthzAdaptor
	if c.ComponentConfig.Generic.LeaderElection.LeaderElect {
		electionChecker = leaderelection.NewLeaderHealthzAdaptor(time.Second * 20)
		checks = append(checks, electionChecker)
	}
	healthzHandler := controllerhealthz.NewMutableHealthzHandler(checks...)

	// Start the controller manager HTTP server
	// unsecuredMux is the handler for these controller *after* authn/authz filters have been applied
	var unsecuredMux *mux.PathRecorderMux
	if c.SecureServing != nil {
		unsecuredMux = genericcontrollermanager.NewBaseHandler(&c.ComponentConfig.Generic.Debugging, healthzHandler)
		slis.SLIMetricsWithReset{}.Install(unsecuredMux)
		if utilfeature.DefaultFeatureGate.Enabled(zpagesfeatures.ComponentFlagz) {
			if c.Flagz != nil {
				flagz.Install(unsecuredMux, kubeControllerManager, c.Flagz)
			}
		}

		if utilfeature.DefaultFeatureGate.Enabled(zpagesfeatures.ComponentStatusz) {
			statusz.Install(
				unsecuredMux,
				kubeControllerManager,
				statusz.NewRegistry(
					c.ComponentGlobalsRegistry.EffectiveVersionFor(basecompatibility.DefaultKubeComponent),
					statusz.WithListedPaths(unsecuredMux.ListedPaths()),
				),
			)
		}

		handler := genericcontrollermanager.BuildHandlerChain(unsecuredMux, &c.Authorization, &c.Authentication)
		// ctx.Done() is nil for context.Background(), so derive a channel that is closed when Run returns.
		servingCtx, cancelServingCtx := context.WithCancel(ctx)
		defer cancelServingCtx()
		// TODO: handle stoppedCh and listenerStoppedCh returned by c.SecureServing.Serve
		if _, _, err := c.SecureServing.Serve(handler, 0, servingCtx.Done()); err != nil {
			return err
		}
	}

	// recoveryEnabled is whether this controller manager keeps running after
	// losing its lease and lets the elector recover it, with controller
	// writes held back by the elector's write gate in the meantime.
	recoveryEnabled := leaderElectionRecoveryEnabled(logger)

	clientBuilder, rootClientBuilder := createClientBuilders(c, nil)

	saTokenControllerDescriptor := newServiceAccountTokenControllerDescriptor()

	// run builds and runs controllerDescriptors. election is the leader
	// election they run under, or nil without leader election.
	run := func(ctx context.Context, controllerDescriptors map[string]*ControllerDescriptor, election *electionRun) error {
		clientBuilder, rootClientBuilder := clientBuildersFor(c, clientBuilder, rootClientBuilder, election)
		controllerContext, err := CreateControllerContext(ctx, c, rootClientBuilder, clientBuilder)
		if err != nil {
			logger.Error(err, "Error building controller context")
			return err
		}
		if election != nil && recoveryEnabled {
			controllerContext.PausableRegistrar = election.elector
		}

		// Prepare all controllers in advance.
		controllers, err := BuildControllers(ctx, controllerContext, controllerDescriptors, unsecuredMux, healthzHandler)
		if err != nil {
			logger.Error(err, "Error building controllers")
			return err
		}

		// Start the informers.
		stopCh := ctx.Done()
		controllerContext.InformerFactory.StartWithContext(ctx)
		defer controllerContext.InformerFactory.Shutdown()
		shutdownFilteredInformers := controllerContext.startFilteredInformers(ctx)
		defer shutdownFilteredInformers()
		controllerContext.ObjectOrMetadataInformerFactory.Start(stopCh)
		close(controllerContext.InformersStarted)

		// Actually start the controllers.
		if len(controllers) > 0 {
			if !RunControllers(ctx, controllerContext, controllers, ControllerStartJitter, c.ControllerShutdownTimeout) {
				return errors.New("controller shutdown timeout reached")
			}
		} else {
			<-ctx.Done()
		}
		return nil
	}

	// No leader election, run directly
	if !c.ComponentConfig.Generic.LeaderElection.LeaderElect {
		controllerDescriptors := NewControllerDescriptors()
		controllerDescriptors[names.ServiceAccountTokenController] = saTokenControllerDescriptor
		return run(ctx, controllerDescriptors, nil)
	}

	id, err := os.Hostname()
	if err != nil {
		return err
	}

	// add a uniquifier so that two processes on the same host don't accidentally both become active
	id = id + "_" + string(uuid.NewUUID())

	// leaderMigrator will be non-nil if and only if Leader Migration is enabled.
	var leaderMigrator *leadermigration.LeaderMigrator = nil

	// If leader migration is enabled, create the LeaderMigrator and prepare for migration
	if leadermigration.Enabled(&c.ComponentConfig.Generic) {
		logger.Info("starting leader migration")

		leaderMigrator = leadermigration.NewLeaderMigrator(&c.ComponentConfig.Generic.LeaderMigration,
			kubeControllerManager)

		// startSATokenControllerInit is the original constructor.
		saTokenControllerInit := saTokenControllerDescriptor.GetControllerConstructor()

		// Wrap saTokenControllerDescriptor to signal readiness for migration after starting the controller.
		saTokenControllerDescriptor.constructor = func(ctx context.Context, controllerContext ControllerContext, controllerName string) (Controller, error) {
			ctrl, err := saTokenControllerInit(ctx, controllerContext, controllerName)
			if err != nil {
				return nil, err
			}

			// This wrapping is not exactly flawless as RunControllers uses type casting,
			// which is now not possible for the wrapped controller.
			// This fortunately doesn't matter for this particular controller.
			return newControllerLoop(func(ctx context.Context) {
				close(leaderMigrator.MigrationReady)
				ctrl.Run(ctx)
			}, controllerName), nil
		}
	}

	// Start the main lock. shutdownCtx is the controller manager's own context;
	// its cancellation is the only clean way for an election loop to end.
	shutdownCtx := ctx
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	if utilfeature.DefaultFeatureGate.Enabled(kubefeatures.CoordinatedLeaderElection) {
		binaryVersion, err := semver.ParseTolerant(c.ComponentGlobalsRegistry.EffectiveVersionFor(basecompatibility.DefaultKubeComponent).BinaryVersion().String())
		if err != nil {
			return err
		}
		emulationVersion, err := semver.ParseTolerant(c.ComponentGlobalsRegistry.EffectiveVersionFor(basecompatibility.DefaultKubeComponent).EmulationVersion().String())
		if err != nil {
			return err
		}

		// Start lease candidate controller for coordinated leader election
		leaseCandidate, waitForSync, err := leaderelection.NewCandidateWithConfig(leaderelection.CandidateConfig{
			Logger:             &logger,
			Clientset:          c.Client,
			CandidateNamespace: "kube-system",
			CandidateName:      id,
			TargetLease:        kubeControllerManager,
			BinaryVersion:      binaryVersion.FinalizeVersion(),
			EmulationVersion:   emulationVersion.FinalizeVersion(),
			Strategy:           coordinationv1.OldestEmulationVersion,
		})
		if err != nil {
			return err
		}
		healthzHandler.AddHealthChecker(healthz.NewInformerSyncHealthz(waitForSync))

		go func() {
			defer utilruntime.HandleCrashWithContext(ctx)
			leaseCandidate.Run(ctx)
		}()
	}

	// startedLeading must be used to wrap any OnStartedLeading leader election callback.
	var (
		errs     []error
		errsLock sync.Mutex
	)
	startedLeading := func(next func(context.Context) error) func(context.Context) {
		return func(ctx context.Context) {
			// It's more efficient to cancel the context at the end of OnStartedLeading to signal termination,
			// because OnStoppedLeading is only called once the LE lock is released.
			defer cancel()
			if err := next(ctx); err != nil && !errors.Is(err, context.Canceled) {
				errsLock.Lock()
				errs = append(errs, err)
				errsLock.Unlock()
			}
		}
	}

	var wg sync.WaitGroup
	wg.Go(func() {
		mainRun := &electionRun{shutdown: shutdownCtx}
		leaderElectAndRun(ctx, c, id, electionChecker,
			c.ComponentConfig.Generic.LeaderElection.ResourceLock,
			c.ComponentConfig.Generic.LeaderElection.ResourceName,
			leaderelection.LeaderCallbacks{
				OnStartedLeading: startedLeading(func(ctx context.Context) error {
					controllerDescriptors := NewControllerDescriptors()
					if leaderMigrator != nil {
						// If leader migration is enabled, we should start only non-migrated controllers
						//  for the main lock.
						controllerDescriptors = filteredControllerDescriptors(controllerDescriptors, leaderMigrator.FilterFunc, leadermigration.ControllerNonMigrated)
						logger.Info("leader migration: starting main controllers.")
					}
					controllerDescriptors[names.ServiceAccountTokenController] = saTokenControllerDescriptor
					return run(ctx, controllerDescriptors, mainRun)
				}),
				OnStoppedLeading: func() {
					logger.Error(nil, "leaderelection lost/stopped")
					if recoveryEnabled {
						// Keep running while the elector tries to recover the
						// lease. The write gate holds controller writes back
						// in the meantime, and leaderElectAndRun exits if the
						// elector gives up.
						return
					}
					if !utilfeature.DefaultFeatureGate.Enabled(cmfeatures.ControllerManagerReleaseLeaderElectionLockOnExit) {
						klog.FlushAndExit(klog.ExitFlushTimeout, 1)
					}
				},
			},
			recoveryEnabled, mainRun)
	})

	// If Leader Migration is enabled, proceed to attempt the migration lock.
	if leaderMigrator != nil {
		// Wait for Service Account Token Controller to start before acquiring the migration lock.
		// At this point, the main lock must have already been acquired, or the KCM process already exited.
		// We wait for the main lock before acquiring the migration lock to prevent the situation
		//  where KCM instance A holds the main lock while KCM instance B holds the migration lock.
		select {
		case <-leaderMigrator.MigrationReady:
			// Start the migration lock.
			wg.Go(func() {
				migrationRun := &electionRun{shutdown: shutdownCtx}
				leaderElectAndRun(ctx, c, id, electionChecker,
					c.ComponentConfig.Generic.LeaderMigration.ResourceLock,
					c.ComponentConfig.Generic.LeaderMigration.LeaderName,
					leaderelection.LeaderCallbacks{
						OnStartedLeading: startedLeading(func(ctx context.Context) error {
							logger.Info("leader migration: starting migrated controllers.")
							controllerDescriptors := NewControllerDescriptors()
							controllerDescriptors = filteredControllerDescriptors(controllerDescriptors, leaderMigrator.FilterFunc, leadermigration.ControllerMigrated)
							// DO NOT start saTokenController under migration lock
							delete(controllerDescriptors, names.ServiceAccountTokenController)
							return run(ctx, controllerDescriptors, migrationRun)
						}),
						OnStoppedLeading: func() {
							logger.Error(nil, "migration leaderelection lost/stopped")
							if recoveryEnabled {
								return
							}
							if !utilfeature.DefaultFeatureGate.Enabled(cmfeatures.ControllerManagerReleaseLeaderElectionLockOnExit) {
								klog.FlushAndExit(klog.ExitFlushTimeout, 1)
							}
						},
					},
					recoveryEnabled, migrationRun)
			})

		case <-ctx.Done():
		}
	}

	// Block until all leader elections are stopped.
	wg.Wait()
	// There is no need to hold errsLock since by this time all goroutines have terminated.
	return utilerrors.NewAggregate(errs)
}

// ControllerContext defines the context object for controller
type ControllerContext struct {
	// ClientBuilder will provide a client for this controller to use
	ClientBuilder clientbuilder.TypedClientBuilder

	// RootClientBuilder provides clients with the controller manager's own
	// credentials, for the few controllers that need them.
	RootClientBuilder clientbuilder.TypedClientBuilder

	// InformerFactory gives access to informers for the controller.
	InformerFactory informers.SharedInformerFactory

	// ObjectOrMetadataInformerFactory gives access to informers for typed resources
	// and dynamic resources by their metadata. All generic controllers currently use
	// object metadata - if a future controller needs access to the full object this
	// would become GenericInformerFactory and take a dynamic client.
	ObjectOrMetadataInformerFactory informerfactory.InformerFactory

	// ComponentConfig provides access to init options for a given controller
	ComponentConfig kubectrlmgrconfig.KubeControllerManagerConfiguration

	// DeferredDiscoveryRESTMapper is a RESTMapper that will defer
	// initialization of the RESTMapper until the first mapping is
	// requested.
	RESTMapper *restmapper.DeferredDiscoveryRESTMapper

	// InformersStarted is closed after all of the controllers have been initialized and are running.  After this point it is safe,
	// for an individual controller to start the shared informers. Before it is closed, they should not.
	InformersStarted chan struct{}

	// ResyncPeriod generates a duration each time it is invoked; this is so that
	// multiple controllers don't get into lock-step and all hammer the apiserver
	// with list requests simultaneously.
	ResyncPeriod func() time.Duration

	// ControllerManagerMetrics provides a proxy to set controller manager specific metrics.
	ControllerManagerMetrics *controllersmetrics.ControllerManagerMetrics

	// GraphBuilder gives an access to dependencyGraphBuilder which keeps tracks of resources in the cluster
	GraphBuilder *garbagecollector.GraphBuilder

	// KubeAPIServerCAData holds the PEM-encoded CA bundle from the controller
	// manager's kubeconfig. It is empty when the kubeconfig refers to the CA
	// by file (certificate-authority) rather than inline data.
	KubeAPIServerCAData []byte

	// PausableRegistrar receives the controllers BuildControllers builds that
	// implement leaderelection.Pausable, so that they are paused while the
	// controller manager is not leading and resumed once it leads again.
	// It is nil unless leader election recovery is enabled.
	PausableRegistrar PausableRegistrar

	// Filtered informer factories scope Secret and ConfigMap watches to the exact
	// subsets required by typed controllers so unrelated opaque payloads are never
	// transferred, unmarshaled, or retained in kube-controller-manager's cache.
	saTokenSecretInformerFactory          informers.SharedInformerFactory
	bootstrapTokenSecretInformerFactory   informers.SharedInformerFactory
	bootstrapClusterInfoCMInformerFactory informers.SharedInformerFactory
	rootCAConfigMapInformerFactory        informers.SharedInformerFactory
}

var metadataOnlyGVRs = map[schema.GroupVersionResource]struct{}{
	{Group: "", Version: "v1", Resource: "secrets"}:    {},
	{Group: "", Version: "v1", Resource: "configmaps"}: {},
}

// metadataPreferredInformerFactory routes selected payload-heavy resources
// (Secrets and ConfigMaps) directly to metadataInformers so metadata-only
// consumers (GarbageCollector, StorageVersionMigrator, ResourceQuota) do not
// instantiate full unfiltered typed informers.
type metadataPreferredInformerFactory struct {
	delegate        informerfactory.InformerFactory
	metadataFactory metadatainformer.SharedInformerFactory
	metadataOnly    map[schema.GroupVersionResource]struct{}
}

func (m *metadataPreferredInformerFactory) ForResource(resource schema.GroupVersionResource) (informers.GenericInformer, error) {
	if _, ok := m.metadataOnly[resource]; ok {
		return m.metadataFactory.ForResource(resource), nil
	}
	return m.delegate.ForResource(resource)
}

func (m *metadataPreferredInformerFactory) Start(stopCh <-chan struct{}) {
	m.delegate.Start(stopCh)
}

func (c ControllerContext) saTokenSecretInformer() corev1informers.SecretInformer {
	if c.saTokenSecretInformerFactory != nil {
		return c.saTokenSecretInformerFactory.Core().V1().Secrets()
	}
	return c.InformerFactory.Core().V1().Secrets()
}

func (c ControllerContext) bootstrapTokenSecretInformer() corev1informers.SecretInformer {
	if c.bootstrapTokenSecretInformerFactory != nil {
		return c.bootstrapTokenSecretInformerFactory.Core().V1().Secrets()
	}
	return c.InformerFactory.Core().V1().Secrets()
}

func (c ControllerContext) bootstrapClusterInfoConfigMapInformer() corev1informers.ConfigMapInformer {
	if c.bootstrapClusterInfoCMInformerFactory != nil {
		return c.bootstrapClusterInfoCMInformerFactory.Core().V1().ConfigMaps()
	}
	return c.InformerFactory.Core().V1().ConfigMaps()
}

func (c ControllerContext) rootCAConfigMapInformer() corev1informers.ConfigMapInformer {
	if c.rootCAConfigMapInformerFactory != nil {
		return c.rootCAConfigMapInformerFactory.Core().V1().ConfigMaps()
	}
	return c.InformerFactory.Core().V1().ConfigMaps()
}

func (c ControllerContext) startFilteredInformers(ctx context.Context) func() {
	factories := []informers.SharedInformerFactory{
		c.saTokenSecretInformerFactory,
		c.bootstrapTokenSecretInformerFactory,
		c.bootstrapClusterInfoCMInformerFactory,
		c.rootCAConfigMapInformerFactory,
	}
	for _, f := range factories {
		if f != nil {
			f.StartWithContext(ctx)
		}
	}
	return func() {
		for _, f := range factories {
			if f != nil {
				f.Shutdown()
			}
		}
	}
}

// PausableRegistrar is implemented by *leaderelection.LeaderElector, see
// ControllerContext.PausableRegistrar.
type PausableRegistrar interface {
	RegisterPausable(leaderelection.Pausable)
}

// IsControllerEnabled checks if the context's controllers enabled or not
func (c ControllerContext) IsControllerEnabled(controllerDescriptor *ControllerDescriptor) bool {
	controllersDisabledByDefault := sets.NewString()
	if controllerDescriptor.IsDisabledByDefault() {
		controllersDisabledByDefault.Insert(controllerDescriptor.Name())
	}
	return genericcontrollermanager.IsControllerEnabled(controllerDescriptor.Name(), controllersDisabledByDefault, c.ComponentConfig.Generic.Controllers)
}

// clientConfig returns the client config builder would use for name, for the
// client types the builder cannot construct itself (HPA metrics,
// apiextensions). The config is only ever used to construct a client.
func clientConfig(builder clientbuilder.TypedClientBuilder, name string) (*restclient.Config, error) {
	config, err := builder.Config(name) //nolint:forbidigo,staticcheck // deprecated on purpose, see above
	if err != nil {
		return nil, fmt.Errorf("failed to create Kubernetes client config for %q: %w", name, err)
	}
	return config, nil
}

// NewClient is a shortcut for ClientBuilder.Client. It wraps the error with an additional message.
func (c ControllerContext) NewClient(name string) (kubernetes.Interface, error) {
	client, err := c.ClientBuilder.Client(name)
	if err != nil {
		return nil, fmt.Errorf("failed to create Kubernetes client for %q: %w", name, err)
	}
	return client, nil
}

// NewApiextensionsClient creates an apiextensions clientset for the named
// controller from builder.
func NewApiextensionsClient(builder clientbuilder.TypedClientBuilder, name string) (apiextensionsclientset.Interface, error) {
	config, err := clientConfig(builder, name)
	if err != nil {
		return nil, err
	}
	return apiextensionsclientset.NewForConfig(config)
}

// NewMetricsClient creates a RESTMetricsClient for the named controller.
func (c ControllerContext) NewMetricsClient(name string, apiVersionsGetter custom_metrics.AvailableAPIsGetter) (metrics.MetricsClient, error) {
	clientConfig, err := clientConfig(c.ClientBuilder, name)
	if err != nil {
		return nil, err
	}
	resourceClient, err := resourceclient.NewForConfig(clientConfig)
	if err != nil {
		return nil, fmt.Errorf("failed to init the resource client for %s: %w", name, err)
	}
	externalMetricsClient, err := external_metrics.NewForConfig(clientConfig)
	if err != nil {
		return nil, fmt.Errorf("failed to init the external metrics client for %s: %w", name, err)
	}
	return metrics.NewRESTMetricsClient(
		resourceClient,
		custom_metrics.NewForConfig(clientConfig, c.RESTMapper, apiVersionsGetter),
		externalMetricsClient,
	), nil
}

// CreateControllerContext creates a context struct containing references to resources needed by the
// controllers such as the cloud provider and clientBuilder. rootClientBuilder is only used for
// the shared-informers client and token controller.
func CreateControllerContext(ctx context.Context, s *config.CompletedConfig, rootClientBuilder, clientBuilder clientbuilder.TypedClientBuilder) (ControllerContext, error) {
	// Informer transform to trim ManagedFields for memory efficiency. With
	// ManagedFieldsOptOutClient, the informer clients drop them instead.
	var trim cache.TransformFunc
	if !clientgofeaturegate.FeatureGates().Enabled(clientgofeaturegate.ManagedFieldsOptOutClient) {
		trim = func(obj interface{}) (interface{}, error) {
			if accessor, err := meta.Accessor(obj); err == nil {
				if accessor.GetManagedFields() != nil {
					accessor.SetManagedFields(nil)
				}
			}
			return obj, nil
		}
	}

	// Informer clients ask the server to omit managedFields, see trim above.
	informerClientBuilder := rootClientBuilder.WithDropManagedFields()
	versionedClient, err := informerClientBuilder.Client("shared-informers")
	if err != nil {
		return ControllerContext{}, fmt.Errorf("failed to create Kubernetes client for %q: %w", "shared-informers", err)
	}

	informerName, err := cache.NewInformerName("kube-controller-manager")
	if err != nil {
		return ControllerContext{}, fmt.Errorf("failed to create informer name: %w", err)
	}

	sharedInformers := informers.NewSharedInformerFactoryWithOptions(versionedClient, ResyncPeriod(s)(), informers.WithTransform(trim), informers.WithInformerName(informerName))

	saTokenSecretSelector := fields.OneTermEqualSelector("type", string(corev1.SecretTypeServiceAccountToken)).String()
	saTokenSecretInformerFactory := informers.NewSharedInformerFactoryWithOptions(
		versionedClient,
		ResyncPeriod(s)(),
		informers.WithTransform(trim),
		informers.WithTweakListOptions(func(opts *metav1.ListOptions) {
			opts.FieldSelector = saTokenSecretSelector
		}),
	)

	bootstrapTokenSecretSelector := fields.OneTermEqualSelector("type", string(bootstrapapi.SecretTypeBootstrapToken)).String()
	bootstrapTokenSecretInformerFactory := informers.NewSharedInformerFactoryWithOptions(
		versionedClient,
		ResyncPeriod(s)(),
		informers.WithNamespace(metav1.NamespaceSystem),
		informers.WithTransform(trim),
		informers.WithTweakListOptions(func(opts *metav1.ListOptions) {
			opts.FieldSelector = bootstrapTokenSecretSelector
		}),
	)

	bootstrapClusterInfoSelector := fields.OneTermEqualSelector("metadata.name", bootstrapapi.ConfigMapClusterInfo).String()
	bootstrapClusterInfoCMInformerFactory := informers.NewSharedInformerFactoryWithOptions(
		versionedClient,
		ResyncPeriod(s)(),
		informers.WithNamespace(metav1.NamespacePublic),
		informers.WithTransform(trim),
		informers.WithTweakListOptions(func(opts *metav1.ListOptions) {
			opts.FieldSelector = bootstrapClusterInfoSelector
		}),
	)

	rootCAConfigMapSelector := fields.OneTermEqualSelector("metadata.name", rootcacertpublisher.RootCACertConfigMapName).String()
	rootCAConfigMapInformerFactory := informers.NewSharedInformerFactoryWithOptions(
		versionedClient,
		ResyncPeriod(s)(),
		informers.WithTransform(trim),
		informers.WithTweakListOptions(func(opts *metav1.ListOptions) {
			opts.FieldSelector = rootCAConfigMapSelector
		}),
	)

	metadataClient, err := informerClientBuilder.MetadataClient("metadata-informers")
	if err != nil {
		return ControllerContext{}, fmt.Errorf("failed to create metadata client: %w", err)
	}

	metadataInformers := metadatainformer.NewSharedInformerFactoryWithOptions(metadataClient, ResyncPeriod(s)(), metadatainformer.WithTransform(trim))

	// If apiserver is not running we should wait for some time and fail only then. This is particularly
	// important when we start apiserver and controller manager at the same time.
	if err := genericcontrollermanager.WaitForAPIServer(versionedClient, 10*time.Second); err != nil {
		return ControllerContext{}, fmt.Errorf("failed to wait for apiserver being healthy: %w", err)
	}

	// Use a discovery client capable of being refreshed.
	discoveryClient, err := rootClientBuilder.DiscoveryClient("controller-discovery")
	if err != nil {
		return ControllerContext{}, fmt.Errorf("failed to create discovery client: %w", err)
	}

	cachedClient := cacheddiscovery.NewMemCacheClientWithContext(discovery.ToDiscoveryInterfaceWithContext(discoveryClient))
	restMapper := restmapper.NewDeferredDiscoveryRESTMapperWithContext(cachedClient)
	go wait.Until(func() {
		restMapper.Reset()
	}, 30*time.Second, ctx.Done())

	var kubeAPIServerCAData []byte
	if s.Kubeconfig != nil {
		kubeAPIServerCAData = s.Kubeconfig.CAData
	}

	objectOrMetadataInformerFactory := &metadataPreferredInformerFactory{
		delegate:        informerfactory.NewInformerFactory(sharedInformers, metadataInformers),
		metadataFactory: metadataInformers,
		metadataOnly:    metadataOnlyGVRs,
	}

	controllerContext := ControllerContext{
		ClientBuilder:                         clientBuilder,
		RootClientBuilder:                     rootClientBuilder,
		InformerFactory:                       sharedInformers,
		ObjectOrMetadataInformerFactory:       objectOrMetadataInformerFactory,
		ComponentConfig:                       s.ComponentConfig,
		RESTMapper:                            restMapper,
		InformersStarted:                      make(chan struct{}),
		ResyncPeriod:                          ResyncPeriod(s),
		ControllerManagerMetrics:              controllersmetrics.NewControllerManagerMetrics(kubeControllerManager),
		KubeAPIServerCAData:                   kubeAPIServerCAData,
		saTokenSecretInformerFactory:          saTokenSecretInformerFactory,
		bootstrapTokenSecretInformerFactory:   bootstrapTokenSecretInformerFactory,
		bootstrapClusterInfoCMInformerFactory: bootstrapClusterInfoCMInformerFactory,
		rootCAConfigMapInformerFactory:        rootCAConfigMapInformerFactory,
	}

	if controllerContext.ComponentConfig.GarbageCollectorController.EnableGarbageCollector &&
		controllerContext.IsControllerEnabled(NewControllerDescriptors()[names.GarbageCollectorController]) {
		ignoredResources := make(map[schema.GroupResource]struct{})
		for _, r := range controllerContext.ComponentConfig.GarbageCollectorController.GCIgnoredResources {
			ignoredResources[schema.GroupResource{Group: r.Group, Resource: r.Resource}] = struct{}{}
		}

		controllerContext.GraphBuilder = garbagecollector.NewDependencyGraphBuilder(
			ctx,
			metadataClient,
			controllerContext.RESTMapper,
			ignoredResources,
			controllerContext.ObjectOrMetadataInformerFactory,
			controllerContext.InformersStarted,
		)
	}

	controllersmetrics.Register()
	return controllerContext, nil
}

// HealthCheckAdder is an interface to represent a healthz handler.
// The extra level of indirection is useful for testing.
type HealthCheckAdder interface {
	AddHealthChecker(checks ...healthz.HealthChecker)
}

// BuildControllers builds all controllers in the given descriptor map. Disabled controllers are obviously skipped.
//
// A health check is registered for each controller using the controller name. The default check always passes.
// If the controller implements controller.HealthCheckable, though, the given check is used.
// The controller can also implement controller.Debuggable, in which case the debug handler is registered with the given mux.
func BuildControllers(ctx context.Context, controllerCtx ControllerContext, controllerDescriptors map[string]*ControllerDescriptor,
	unsecuredMux *mux.PathRecorderMux, healthzHandler HealthCheckAdder) ([]Controller, error) {
	logger := klog.FromContext(ctx)
	var (
		controllers []Controller
		checks      []healthz.HealthChecker
		notPausable []string
	)
	buildController := func(controllerDesc *ControllerDescriptor) error {
		controllerName := controllerDesc.Name()
		ctrl, err := controllerDesc.BuildController(ctx, controllerCtx)
		if err != nil {
			logger.Error(err, "Error initializing a controller", "controller", controllerName)
			return err
		}
		if ctrl == nil {
			logger.Info("Warning: skipping controller", "controller", controllerName)
			return nil
		}

		check := controllerhealthz.NamedPingChecker(controllerName)
		// check if the controller supports and requests a debugHandler,
		// and it needs the unsecuredMux to mount the handler onto.
		if debuggable, ok := ctrl.(controller.Debuggable); ok && unsecuredMux != nil {
			if debugHandler := debuggable.DebuggingHandler(); debugHandler != nil {
				basePath := "/debug/controllers/" + controllerName
				unsecuredMux.UnlistedHandle(basePath, http.StripPrefix(basePath, debugHandler))
				unsecuredMux.UnlistedHandlePrefix(basePath+"/", http.StripPrefix(basePath, debugHandler))
			}
		}
		if healthCheckable, ok := ctrl.(controller.HealthCheckable); ok {
			if realCheck := healthCheckable.HealthChecker(); realCheck != nil {
				check = controllerhealthz.NamedHealthChecker(controllerName, realCheck)
			}
		}
		// A controller that implements leaderelection.Pausable stops working
		// while the controller manager is not leading. Any other controller
		// keeps running and has its writes rejected by the write gate instead.
		if controllerCtx.PausableRegistrar != nil {
			if pausable, ok := ctrl.(leaderelection.Pausable); ok {
				controllerCtx.PausableRegistrar.RegisterPausable(pausable)
			} else {
				notPausable = append(notPausable, controllerName)
			}
		}

		controllers = append(controllers, ctrl)
		checks = append(checks, check)
		return nil
	}

	// Always start the SA token controller first using a full-power client, since it needs to mint tokens for the rest
	// If this fails, just return here and fail since other controllers won't be able to get credentials.
	if serviceAccountTokenControllerDescriptor, ok := controllerDescriptors[names.ServiceAccountTokenController]; ok {
		if err := buildController(serviceAccountTokenControllerDescriptor); err != nil {
			return nil, err
		}
	}

	// Each controller is passed a context where the logger has the name of
	// the controller set through WithName. That name then becomes the prefix of
	// all log messages emitted by that controller.
	//
	// In StartController, an explicit "controller" key is used instead, for two reasons:
	// - while contextual logging is alpha, klog.LoggerWithName is still a no-op,
	//   so we cannot rely on it yet to add the name
	// - it allows distinguishing between log entries emitted by the controller
	//   and those emitted for it - this is a bit debatable and could be revised.
	for _, controllerDesc := range controllerDescriptors {
		if controllerDesc.RequiresSpecialHandling() {
			continue
		}

		if !controllerCtx.IsControllerEnabled(controllerDesc) {
			logger.Info("Warning: controller is disabled", "controller", controllerDesc.Name())
			continue
		}

		if err := buildController(controllerDesc); err != nil {
			return nil, err
		}
	}

	if len(notPausable) > 0 {
		logger.Info("Controllers that keep running while the controller manager is not leading, with writes rejected by the write gate", "controllers", notPausable)
	}

	// Register the checks.
	if len(checks) > 0 {
		healthzHandler.AddHealthChecker(checks...)
	}
	return controllers, nil
}

// RunControllers runs all controllers concurrently and blocks until the context is cancelled and all controllers are terminated.
//
// Once the context is cancelled, RunControllers waits for shutdownTimeout for all controllers to terminate.
// When the timeout is reached, the function unblocks and returns false.
// Zero shutdown timeout means that there is no timeout.
func RunControllers(ctx context.Context, controllerCtx ControllerContext, controllers []Controller,
	controllerStartJitterMaxFactor float64, shutdownTimeout time.Duration) bool {
	logger := klog.FromContext(ctx)

	// We gather running controllers names for logging purposes.
	// When the context is cancelled, the controllers still running are logged periodically.
	runningControllers := sets.New[string]()
	var runningControllersLock sync.Mutex

	loggingCtx, cancelLoggingCtx := context.WithCancel(context.Background())
	defer cancelLoggingCtx()
	go func() {
		defer utilruntime.HandleCrashWithContext(ctx)

		// Only start logging when terminating.
		select {
		case <-ctx.Done():
		case <-loggingCtx.Done():
			return
		}

		// Regularly print the controllers that still haven't returned.
		logPeriod := shutdownTimeout / 3
		if logPeriod == 0 {
			logPeriod = 5 * time.Second
		}
		ticker := time.NewTicker(logPeriod)
		defer ticker.Stop()
		for {
			select {
			case <-ticker.C:
				runningControllersLock.Lock()
				running := sets.List(runningControllers)
				runningControllersLock.Unlock()

				logger.Info("Still waiting for some controllers to terminate...", "runningControllers", running)

			case <-loggingCtx.Done():
				return
			}
		}
	}()

	terminatedCh := make(chan struct{})
	go func() {
		defer utilruntime.HandleCrashWithContext(ctx)
		defer close(terminatedCh)
		var wg sync.WaitGroup
		wg.Add(len(controllers))
		for _, controller := range controllers {
			go func() {
				defer utilruntime.HandleCrashWithContext(ctx)
				defer wg.Done()

				// It would be better to unblock and return on context cancelled here,
				// but that makes tests more flaky regarding timing.
				time.Sleep(wait.Jitter(controllerCtx.ComponentConfig.Generic.ControllerStartInterval.Duration, controllerStartJitterMaxFactor))

				logger.V(1).Info("Controller starting...", "controller", controller.Name())

				runningControllersLock.Lock()
				runningControllers.Insert(controller.Name())
				runningControllersLock.Unlock()

				defer func() {
					logger.V(1).Info("Controller terminated", "controller", controller.Name())

					runningControllersLock.Lock()
					runningControllers.Delete(controller.Name())
					runningControllersLock.Unlock()
				}()
				controller.Run(ctx)
			}()
		}
		wg.Wait()
		logger.Info("All controllers terminated")
	}()

	// Wait for a signal to terminate.
	select {
	case <-ctx.Done():
	case <-terminatedCh:
		return true
	}

	// Wait for the shutdown timeout.
	var shutdownCh <-chan time.Time
	if shutdownTimeout > 0 {
		shutdownCh = time.After(shutdownTimeout)
	}
	select {
	case <-terminatedCh:
		return true
	case <-shutdownCh:
		runningControllersLock.Lock()
		running := sets.List(runningControllers)
		runningControllersLock.Unlock()
		logger.Info("Controller shutdown timeout reached", "timeout", shutdownTimeout, "runningControllers", running)
		return false
	}
}

func readCA(file string) ([]byte, error) {
	rootCA, err := os.ReadFile(file)
	if err != nil {
		return nil, err
	}
	if _, err := certutil.ParseCertsPEM(rootCA); err != nil {
		return nil, err
	}

	return rootCA, err
}

// createClientBuilders creates clientBuilder and rootClientBuilder from the given configuration.
// With a writeGate, every client they build goes through it.
func createClientBuilders(c *config.CompletedConfig, writeGate transport.WrapperFunc) (clientBuilder clientbuilder.TypedClientBuilder, rootClientBuilder clientbuilder.TypedClientBuilder) {
	rootConfig := c.Kubeconfig
	if writeGate != nil {
		rootConfig = restclient.CopyConfig(c.Kubeconfig)
		rootConfig.Wrap(writeGate)
	}
	rootClientBuilder = clientbuilder.SimpleControllerClientBuilder{
		ClientConfig: rootConfig,
	}
	if c.ComponentConfig.KubeCloudShared.UseServiceAccountCredentials {
		anonConfig := restclient.AnonymousClientConfig(c.Kubeconfig)
		if writeGate != nil {
			anonConfig.Wrap(writeGate)
		}
		// The core client stays ungated: the dynamic builder uses it to create
		// service accounts and refresh their tokens for the per-controller
		// clients, which must keep working while the gate is closed.
		clientBuilder = clientbuilder.NewDynamicClientBuilder(
			anonConfig,
			c.Client.CoreV1(),
			metav1.NamespaceSystem)
	} else {
		clientBuilder = rootClientBuilder
	}
	return
}

// clientBuildersFor returns the builders for the controllers run under
// election. Without recovery or without an election these are the controller
// manager's usual builders. With both, they are builders whose clients go
// through the election's write gate.
func clientBuildersFor(c *config.CompletedConfig, clientBuilder, rootClientBuilder clientbuilder.TypedClientBuilder, election *electionRun) (clientbuilder.TypedClientBuilder, clientbuilder.TypedClientBuilder) {
	if writeGate := election.writeGate(); writeGate != nil {
		return createClientBuilders(c, writeGate)
	}
	return clientBuilder, rootClientBuilder
}

// electionRun is the state of one leader election loop, shared between the
// code that starts it and its callbacks.
type electionRun struct {
	// shutdown is the controller manager's context. The election loop ending
	// while it is still live means leadership was lost.
	shutdown context.Context
	elector  *leaderelection.LeaderElector
}

// writeGate returns the elector's write gate for the controllers' clients, or
// nil if there is no election or it does not run in recovery mode, which is
// when it has no elector of its own.
func (r *electionRun) writeGate() transport.WrapperFunc {
	if r == nil || r.elector == nil {
		return nil
	}
	return r.elector.WriteGate()
}

// leaderElectionRecoveryEnabled reports whether the LeaderElectionRecovery
// feature gate applies. Recovery is not used with coordinated leader
// election, see KEP-6361.
func leaderElectionRecoveryEnabled(logger klog.Logger) bool {
	if !utilfeature.DefaultFeatureGate.Enabled(cmfeatures.LeaderElectionRecovery) {
		return false
	}
	if utilfeature.DefaultFeatureGate.Enabled(kubefeatures.CoordinatedLeaderElection) {
		logger.Info("LeaderElectionRecovery is ignored because CoordinatedLeaderElection is enabled")
		return false
	}
	return true
}

// recoveryConfigFor returns the elector's recovery config. A zero deadline
// means no limit.
func recoveryConfigFor(c *config.CompletedConfig) *leaderelection.RecoveryConfig {
	recoveryConfig := &leaderelection.RecoveryConfig{}
	if d := c.ComponentConfig.Generic.LeaderElectionRecoveryDeadline.Duration; d != 0 {
		recoveryConfig.RecoveryDeadline = &d
	}
	return recoveryConfig
}

// leaderElectAndRun runs the leader election, and runs the callbacks once the leader lease is acquired.
// TODO: extract this function into staging/controller-manager
func leaderElectAndRun(ctx context.Context, c *config.CompletedConfig, lockIdentity string, electionChecker *leaderelection.HealthzAdaptor, resourceLock string, leaseName string, callbacks leaderelection.LeaderCallbacks, recoveryEnabled bool, run *electionRun) {
	logger := klog.FromContext(ctx)
	rl, err := resourcelock.NewFromKubeconfig(resourceLock,
		c.ComponentConfig.Generic.LeaderElection.ResourceNamespace,
		leaseName,
		resourcelock.ResourceLockConfig{
			Identity:      lockIdentity,
			EventRecorder: c.EventRecorder,
		},
		c.Kubeconfig,
		c.ComponentConfig.Generic.LeaderElection.RenewDeadline.Duration)
	if err != nil {
		logger.Error(err, "Error creating lock")
		klog.FlushAndExit(klog.ExitFlushTimeout, 1)
	}

	lec := leaderelection.LeaderElectionConfig{
		Lock:            rl,
		LeaseDuration:   c.ComponentConfig.Generic.LeaderElection.LeaseDuration.Duration,
		RenewDeadline:   c.ComponentConfig.Generic.LeaderElection.RenewDeadline.Duration,
		RetryPeriod:     c.ComponentConfig.Generic.LeaderElection.RetryPeriod.Duration,
		Callbacks:       callbacks,
		WatchDog:        electionChecker,
		ReleaseOnCancel: utilfeature.DefaultFeatureGate.Enabled(cmfeatures.ControllerManagerReleaseLeaderElectionLockOnExit),
		Name:            leaseName,
		Coordinated:     utilfeature.DefaultFeatureGate.Enabled(kubefeatures.CoordinatedLeaderElection),
	}
	if !recoveryEnabled {
		leaderelection.RunOrDie(ctx, lec)
		return
	}

	// Recovery mode: the elector keeps renewing after a failed renew deadline
	// instead of returning, and the callbacks can reach it through run.
	lec.Recovery = recoveryConfigFor(c)
	le, err := leaderelection.NewLeaderElector(lec)
	if err != nil {
		logger.Error(err, "Error creating leader elector")
		klog.FlushAndExit(klog.ExitFlushTimeout, 1)
	}
	if electionChecker != nil {
		electionChecker.SetLeaderElection(le)
	}
	run.elector = le
	le.Run(ctx)
	// The loop ending while the controller manager is not shutting down means
	// leadership was lost for good. Exit as a lost lease always has.
	if run.shutdown.Err() == nil {
		logger.Error(nil, "leader election ended, exiting", "lease", leaseName)
		klog.FlushAndExit(klog.ExitFlushTimeout, 1)
	}
}

// filteredControllerDescriptors returns all controllerDescriptors after filtering through filterFunc.
func filteredControllerDescriptors(controllerDescriptors map[string]*ControllerDescriptor, filterFunc leadermigration.FilterFunc, expected leadermigration.FilterResult) map[string]*ControllerDescriptor {
	resultControllers := make(map[string]*ControllerDescriptor)
	for name, controllerDesc := range controllerDescriptors {
		if filterFunc(name) == expected {
			resultControllers[name] = controllerDesc
		}
	}
	return resultControllers
}
