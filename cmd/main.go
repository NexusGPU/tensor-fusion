/*
Copyright 2024.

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

package main

import (
	"context"
	"crypto/tls"
	"flag"
	"fmt"
	"os"
	"strconv"
	"strings"
	"time"

	// Embed tzdata so named timezones (e.g. "Asia/Shanghai") resolve
	// even on runtime images without /usr/share/zoneinfo.
	_ "time/tzdata"

	// Import all Kubernetes client auth plugins (e.g. Azure, GCP, OIDC, etc.)
	// to ensure that exec-entrypoint and run can make use of them.
	tfv1 "github.com/NexusGPU/tensor-fusion/api/v1"
	"github.com/NexusGPU/tensor-fusion/cmd/sched"
	"github.com/NexusGPU/tensor-fusion/internal/alert"
	"github.com/NexusGPU/tensor-fusion/internal/autoscaler"
	"github.com/NexusGPU/tensor-fusion/internal/cloudprovider/pricing"
	"github.com/NexusGPU/tensor-fusion/internal/config"
	"github.com/NexusGPU/tensor-fusion/internal/controller"
	"github.com/NexusGPU/tensor-fusion/internal/gang"
	"github.com/NexusGPU/tensor-fusion/internal/gpuallocator"
	"github.com/NexusGPU/tensor-fusion/internal/indexallocator"
	"github.com/NexusGPU/tensor-fusion/internal/metrics"
	"github.com/NexusGPU/tensor-fusion/internal/portallocator"
	"github.com/NexusGPU/tensor-fusion/internal/provider"
	"github.com/NexusGPU/tensor-fusion/internal/scheduler/expander"
	"github.com/NexusGPU/tensor-fusion/internal/scheduler/gpuresources"
	gpuTopoPlugin "github.com/NexusGPU/tensor-fusion/internal/scheduler/gputopo"
	"github.com/NexusGPU/tensor-fusion/internal/server"
	"github.com/NexusGPU/tensor-fusion/internal/server/router"
	"github.com/NexusGPU/tensor-fusion/internal/utils"
	"github.com/NexusGPU/tensor-fusion/internal/version"
	webhookcorev1 "github.com/NexusGPU/tensor-fusion/internal/webhook/v1"
	"github.com/NexusGPU/tensor-fusion/pkg/constants"
	v1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	utilruntime "k8s.io/apimachinery/pkg/util/runtime"
	k8sVer "k8s.io/apimachinery/pkg/util/version"
	"k8s.io/apiserver/pkg/util/feature"
	"k8s.io/client-go/kubernetes"
	clientgoscheme "k8s.io/client-go/kubernetes/scheme"
	_ "k8s.io/client-go/plugin/pkg/client/auth"
	"k8s.io/client-go/rest"
	"k8s.io/client-go/util/retry"
	"k8s.io/klog/v2"
	"k8s.io/kubernetes/cmd/kube-scheduler/app"
	"k8s.io/kubernetes/pkg/scheduler"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/controller/controllerutil"
	"sigs.k8s.io/controller-runtime/pkg/healthz"
	"sigs.k8s.io/controller-runtime/pkg/manager"
	"sigs.k8s.io/controller-runtime/pkg/metrics/filters"
	metricsserver "sigs.k8s.io/controller-runtime/pkg/metrics/server"
	schemeBuilder "sigs.k8s.io/controller-runtime/pkg/scheme"
	"sigs.k8s.io/controller-runtime/pkg/webhook"
	karpv1 "sigs.k8s.io/karpenter/pkg/apis/v1"
	"sigs.k8s.io/yaml"
	// +kubebuilder:scaffold:imports
)

var (
	scheme            = runtime.NewScheme()
	setupLog          = ctrl.Log.WithName("setup")
	alertCanBeEnabled = false
)

const LeaderElectionID = "85104305.tensor-fusion.ai"

var metricsAddr string
var enableLeaderElection bool
var probeAddr string
var secureMetrics bool
var enableHTTP2 bool
var tlsOpts []func(*tls.Config)
var gpuInfoConfig string
var metricsPath string
var nodeLevelPortRange string
var clusterLevelPortRange string
var enableAutoScale bool
var enableAlert bool
var alertManagerAddr string
var timeSeriesDB *metrics.TimeSeriesDB
var dynamicConfigPath string
var alertEvaluator *alert.AlertEvaluator
var schedulerConfigPath string
var isolationModePolicy string
var alertEvaluatorReady chan struct{}
var enableAutoExpander bool
var compatibleWithNvidiaContainerToolkit bool

func init() {
	utilruntime.Must(clientgoscheme.AddToScheme(scheme))
	utilruntime.Must(tfv1.AddToScheme(scheme))
	// +kubebuilder:scaffold:scheme

	//nolint:staticcheck // Karpenter's registration API still requires this builder.
	karpenterScheme := &schemeBuilder.Builder{
		GroupVersion: schema.GroupVersion{Group: "karpenter.sh", Version: "v1"},
	}
	karpenterScheme.Register(&karpv1.NodeClaim{}, &karpv1.NodeClaimList{})
	karpenterScheme.Register(&karpv1.NodePool{}, &karpv1.NodePoolList{})
	utilruntime.Must(karpenterScheme.AddToScheme(scheme))
}

//nolint:gocyclo
func main() {
	flag.StringVar(&metricsAddr, "metrics-bind-address", "0", "The address the metrics endpoint binds to. "+
		"Use :8443 for HTTPS or :8080 for HTTP, or leave as 0 to disable the metrics service.")
	flag.StringVar(&probeAddr, "health-probe-bind-address", ":8081", "The address the probe endpoint binds to.")
	flag.BoolVar(&enableLeaderElection, "leader-elect", false,
		"Enable leader election for controller manager. "+
			"Enabling this will ensure there is only one active controller manager.")
	flag.BoolVar(&secureMetrics, "metrics-secure", false,
		"If set, the metrics endpoint is served securely via HTTPS. Use --metrics-secure=false to use HTTP instead.")
	flag.BoolVar(&enableHTTP2, "enable-http2", false,
		"If set, HTTP/2 will be enabled for the metrics and webhook servers")
	flag.StringVar(&gpuInfoConfig, "gpu-info-config",
		"/etc/tensor-fusion/gpu-info.yaml", "specify the path to gpuInfoConfig file")
	flag.StringVar(&dynamicConfigPath, "dynamic-config",
		"/etc/tensor-fusion/config.yaml", "specify the path to dynamic config file")
	flag.StringVar(&schedulerConfigPath, "scheduler-config", "/etc/tensor-fusion/scheduler-config.yaml",
		"specify the path to TensorFusion scheduler config file")
	flag.StringVar(&metricsPath, "metrics-path", "/logs/metrics.log", "specify the path to metrics file")
	flag.StringVar(&nodeLevelPortRange, "host-port-range", "40000-42000",
		"specify the port range for assigning ports to pre-scheduled Pods such as vGPU workers")
	flag.StringVar(&clusterLevelPortRange, "cluster-host-port-range", "42000-62000",
		"specify the port range for assigning ports to random Pods"+
			" marked with `tensor-fusion.ai/host-port: auto` and `tensor-fusion.ai/port-name: ssh`")
	flag.BoolVar(&enableAlert, "enable-alert", false, "if turn on alert, "+
		"TensorFusion will generate alerts with built-in rules, alert rules are managed in"+
		" configMap `tensor-fusion-alert-rules` of TensorFusion system namespace")
	flag.BoolVar(&enableAutoScale, "enable-auto-scale", false, "if turn on auto scale, "+
		"TensorFusion will auto scale vGPU TFlops and VRAM based on the usage and traffic")
	flag.StringVar(&alertManagerAddr, "alert-manager-addr",
		"http://alert-manager.tensor-fusion-sys.svc.cluster.local:9093",
		"specify the alert manager address (must include scheme, e.g. http://). "+
			"TensorFusion will generate alerts with built-in rules if enabled alert, "+
			"you can configure routers and receivers in your own alertmanager config, "+
			"refer https://prometheus.io/docs/alerting/latest/configuration")
	flag.BoolVar(&enableAutoExpander, "enable-auto-expander", false, "if turn on auto expander, "+
		"TensorFusion will auto expand Nodes then Pending Pods which caused by insufficient GPU resources found")
	flag.BoolVar(&compatibleWithNvidiaContainerToolkit, "compatible-with-nvidia-container-toolkit", false,
		"if enabled, node discovery will wait for NVIDIA Container Toolkit toolkit-ready validation before starting")

	klog.InitFlags(nil)
	flag.Parse()
	resolvedIsolationModePolicy, err := resolveIsolationModePolicy(os.Getenv(constants.IsolationModePolicyEnv))
	if err != nil {
		setupLog.Error(err, "invalid isolation mode policy", "env", constants.IsolationModePolicyEnv)
		os.Exit(1)
	}
	isolationModePolicy = string(resolvedIsolationModePolicy)
	ctrl.SetLogger(klog.NewKlogr())
	ctx := context.Background()

	setupLog.Info(version.VersionInfo())

	disableHTTP2 := func(c *tls.Config) {
		setupLog.Info("disabling http/2")
		c.NextProtos = []string{"http/1.1"}
	}

	if !enableHTTP2 {
		tlsOpts = append(tlsOpts, disableHTTP2)
	}

	webhookServer := webhook.NewServer(webhook.Options{
		TLSOpts: tlsOpts,
	})

	// Initialize GPU info from ConfigMap for backward compatibility
	// ProviderConfig CRD takes precedence when available
	gpuPricingMap := make(map[string]float64)
	utils.InitServiceAccountConfig()

	metricsServerOptions := metricsserver.Options{
		BindAddress:   metricsAddr,
		SecureServing: secureMetrics,
		TLSOpts:       tlsOpts,
	}

	if secureMetrics {
		metricsServerOptions.FilterProvider = filters.WithAuthenticationAndAuthorization
	}

	utils.NormalizeKubeConfigEnv()
	kc := ctrl.GetConfigOrDie()
	mgr, err := ctrl.NewManager(kc, ctrl.Options{
		Scheme:                  scheme,
		Metrics:                 metricsServerOptions,
		WebhookServer:           webhookServer,
		HealthProbeBindAddress:  probeAddr,
		LeaderElection:          enableLeaderElection,
		LeaderElectionID:        LeaderElectionID,
		LeaderElectionNamespace: utils.CurrentNamespace(),
	})
	if err != nil {
		setupLog.Error(err, "unable to start manager")
		os.Exit(1)
	}

	k8sClient, err := kubernetes.NewForConfig(kc)
	if err != nil {
		setupLog.Error(err, "unable to create k8s client")
		os.Exit(1)
	}
	version, err := k8sClient.Discovery().ServerVersion()
	if err != nil {
		setupLog.Error(err, "unable to get k8s version")
		os.Exit(1)
	}
	// set env for feature gating, so that to be compatible with different k8s version
	setupLog.Info("detected API server version for feature gating", "version", version.String())
	_ = os.Setenv(constants.KubeApiVersionMajorEnv, version.Major)
	_ = os.Setenv(constants.KubeApiVersionMinorEnv, version.Minor)

	// TODO: there will still be risk after FeatureGate removed when the feature is stable for a long time
	// To be compatible with long-term k8s version, need to patch Kubernetes source code
	k8sVersion := k8sVer.MustParseSemantic(version.String())
	err = feature.DefaultMutableFeatureGate.SetEmulationVersion(k8sVersion)
	if err != nil {
		setupLog.Error(err, "unable to set k8s version for feature gating")
	}

	alertEvaluatorReady = make(chan struct{})
	setupTimeSeriesAndWatchGlobalConfigChanges(ctx, mgr)

	// Initialize Provider Manager for hardware vendor configurations
	providerManager := startProviderManager(ctx, mgr)

	// Pass the live ProviderManager so MetricsRecorder picks up pricing
	// changes from ProviderConfig updates without an operator restart. The
	// legacy ConfigMap pricing is still honored as a fallback.
	metricsRecorder := startMetricsRecorder(enableLeaderElection, mgr, gpuPricingMap, providerManager)

	// Initialize Index allocator for Device Plugin communication
	indexAllocator, err := indexallocator.NewIndexAllocator(ctx, mgr.GetClient())
	if err != nil {
		setupLog.Error(err, "unable to set up index allocator")
		os.Exit(1)
	}
	_ = indexAllocator.SetupWithManager(ctx, mgr)
	utils.SetWorkerPodIndexAllocator(func(podName string) (int, error) {
		if !indexAllocator.IsLeader {
			return 0, nil
		}
		return indexAllocator.AssignIndex(podName)
	})

	// Initialize GPU allocator and set up watches
	allocator, portAllocator := startTensorFusionAllocators(ctx, mgr, indexAllocator)

	ensureLeaderInfoConfigMap(mgr)

	startAutoScaler(ctx, mgr, allocator)

	// Create pricing provider for webhook
	pricingProvider := pricing.NewStaticPricingProvider()
	startWebhook(mgr, portAllocator, indexAllocator, pricingProvider)

	scheduler, nodeExpander := startScheduler(ctx, allocator, indexAllocator, mgr, k8sVersion)

	startCustomResourceController(ctx, mgr, metricsRecorder, allocator, portAllocator,
		indexAllocator, nodeExpander, scheduler, k8sClient)

	startHttpServerForTFClient(ctx, kc, portAllocator, indexAllocator, allocator, scheduler, nodeExpander, mgr.Elected())

	// +kubebuilder:scaffold:builder
	addHealthCheckAPI(mgr)

	addStopHandlers(mgr, allocator)

	setupLog.Info("starting tensor fusion controller manager")
	if err := mgr.Start(ctrl.SetupSignalHandler()); err != nil {
		setupLog.Error(err, "problem running manager")
		os.Exit(1)
	}
}

func resolveIsolationModePolicy(raw string) (tfv1.IsolationModePolicyType, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "", "static":
		return tfv1.IsolationModePolicyStatic, nil
	case "dynamic":
		return tfv1.IsolationModePolicyDynamic, nil
	default:
		return "", fmt.Errorf("%s must be static or dynamic, got %q", constants.IsolationModePolicyEnv, raw)
	}
}

func addHealthCheckAPI(mgr manager.Manager) {
	if err := mgr.AddHealthzCheck("healthz", healthz.Ping); err != nil {
		setupLog.Error(err, "unable to set up health check")
		os.Exit(1)
	}
	if err := mgr.AddReadyzCheck("readyz", healthz.Ping); err != nil {
		setupLog.Error(err, "unable to set up ready check")
		os.Exit(1)
	}
}

func startTensorFusionAllocators(
	ctx context.Context,
	mgr manager.Manager,
	indexAllocator *indexallocator.IndexAllocator,
) (*gpuallocator.GpuAllocator, *portallocator.PortAllocator) {
	allocator := gpuallocator.NewGpuAllocator(ctx, indexAllocator, mgr.GetClient(), 10*time.Second)
	allocator.SetIsolationPolicy(tfv1.IsolationModePolicyType(isolationModePolicy))
	if err := allocator.SetupWithManager(ctx, mgr); err != nil {
		setupLog.Error(err, "unable to set up GPU allocator watches")
		os.Exit(1)
	}

	// Initialize Port allocator and set up watches
	portAllocator, err := portallocator.NewPortAllocator(ctx, mgr.GetClient(), nodeLevelPortRange, clusterLevelPortRange)
	if err != nil {
		setupLog.Error(err, "unable to set up port allocator")
		os.Exit(1)
	}
	_ = portAllocator.SetupWithManager(ctx, mgr)
	return allocator, portAllocator
}

func startHttpServerForTFClient(
	ctx context.Context,
	kc *rest.Config,
	portAllocator *portallocator.PortAllocator,
	indexAllocator *indexallocator.IndexAllocator,
	allocator *gpuallocator.GpuAllocator,
	scheduler *scheduler.Scheduler,
	nodeExpander *expander.NodeExpander,
	leaderChan <-chan struct{},
) {
	client, err := client.NewWithWatch(kc, client.Options{Scheme: scheme})
	if err != nil {
		setupLog.Error(err, "failed to create client with watch")
		os.Exit(1)
	}
	connectionRouter, err := router.NewConnectionRouter(ctx, client)
	if err != nil {
		setupLog.Error(err, "failed to create connection router")
		os.Exit(1)
	}
	assignHostPortRouter, err := router.NewAssignHostPortRouter(ctx, portAllocator)
	if err != nil {
		setupLog.Error(err, "failed to create assign host port router")
		os.Exit(1)
	}
	assignIndexRouter, err := router.NewAssignIndexRouter(ctx, indexAllocator)
	if err != nil {
		setupLog.Error(err, "failed to create assign index router")
		os.Exit(1)
	}
	allocatorInfoRouter, err := router.NewAllocatorInfoRouter(ctx, allocator, scheduler)
	if err != nil {
		setupLog.Error(err, "failed to create allocator info router")
		os.Exit(1)
	}
	nodeScalerInfoRouter, err := router.NewNodeScalerInfoRouter(ctx, nodeExpander)
	if err != nil {
		setupLog.Error(err, "failed to create node scaler info router")
		os.Exit(1)
	}
	httpServer := server.NewHTTPServer(
		connectionRouter, assignHostPortRouter, assignIndexRouter, allocatorInfoRouter, nodeScalerInfoRouter, leaderChan,
	)
	go func() {
		// Port defaults to 8080, set with env var `PORT`
		err := httpServer.Run()
		if err != nil {
			setupLog.Error(err, "problem running HTTP server")
			os.Exit(1)
		}
	}()
}

func startProviderManager(ctx context.Context, mgr manager.Manager) *provider.Manager {
	// Initialize global Provider Manager
	providerManager := provider.InitGlobalManager(mgr.GetAPIReader())

	// Load all existing ProviderConfigs
	if err := providerManager.SetupWithManager(ctx, mgr); err != nil {
		setupLog.Error(err, "unable to setup provider manager, will use default configurations")
		// Not fatal - system can work with default configurations
	}

	// Also loads partition templates, and unblocks the static pricing provider:
	// without this call node provisioning waits forever for instance type data.
	gpuInfos := providerManager.GetAllGpuInfos()
	pricing.SetTflopsMapAndInitGPUPricingInfo(ctx, &gpuInfos)
	setupLog.Info("partition templates loaded from provider configs", "gpuInfoCount", len(gpuInfos))

	setupLog.Info("provider manager initialized", "providerCount", providerManager.ProviderCount())
	return providerManager
}

func startCustomResourceController(
	ctx context.Context,
	mgr manager.Manager,
	metricsRecorder metrics.MetricsRecorder,
	allocator *gpuallocator.GpuAllocator,
	portAllocator *portallocator.PortAllocator,
	indexAllocator *indexallocator.IndexAllocator,
	nodeExpander *expander.NodeExpander,
	sched *scheduler.Scheduler,
	kubeClient kubernetes.Interface,
) {
	if os.Getenv(constants.EnableCustomResourceControllerEnv) == constants.FalseStringValue {
		return
	}

	var err error

	// ProviderConfig controller for hot-reload of provider configurations
	if err = (&controller.ProviderConfigReconciler{
		Client:          mgr.GetClient(),
		Scheme:          mgr.GetScheme(),
		ProviderManager: provider.GetManager(),
	}).SetupWithManager(mgr); err != nil {
		setupLog.Error(err, "unable to create controller", "controller", "ProviderConfig")
		os.Exit(1)
	}

	if err = (&controller.TensorFusionConnectionReconciler{
		Client:   mgr.GetClient(),
		Scheme:   mgr.GetScheme(),
		Recorder: mgr.GetEventRecorder("TensorFusionConnection"),
	}).SetupWithManager(mgr); err != nil {
		setupLog.Error(err, "unable to create controller", "controller", "TensorFusionConnection")
		os.Exit(1)
	}

	if err = (&controller.GPUReconciler{
		Client: mgr.GetClient(),
		Scheme: mgr.GetScheme(),
	}).SetupWithManager(ctx, mgr); err != nil {
		setupLog.Error(err, "unable to create controller", "controller", "GPU")
		os.Exit(1)
	}

	if err = (&controller.TensorFusionClusterReconciler{
		Client:          mgr.GetClient(),
		Scheme:          mgr.GetScheme(),
		Recorder:        mgr.GetEventRecorder("TensorFusionCluster"),
		MetricsRecorder: &metricsRecorder,
	}).SetupWithManager(mgr, true); err != nil {
		setupLog.Error(err, "unable to create controller", "controller", "TensorFusionCluster")
		os.Exit(1)
	}

	GPUPoolReconciler := &controller.GPUPoolReconciler{
		Client:              mgr.GetClient(),
		Scheme:              mgr.GetScheme(),
		Recorder:            mgr.GetEventRecorder("GPUPool"),
		IsolationModePolicy: tfv1.IsolationModePolicyType(isolationModePolicy),
	}
	if err = GPUPoolReconciler.SetupWithManager(mgr, true); err != nil {
		setupLog.Error(err, "unable to create controller", "controller", "GPUPool")
		os.Exit(1)
	}

	if err = (&controller.GPUNodeReconciler{
		Client:                               mgr.GetClient(),
		Scheme:                               mgr.GetScheme(),
		Recorder:                             mgr.GetEventRecorder("GPUNode"),
		Allocator:                            allocator,
		Expander:                             nodeExpander,
		CompatibleWithNvidiaContainerToolkit: compatibleWithNvidiaContainerToolkit,
		IsolationModePolicy:                  tfv1.IsolationModePolicyType(isolationModePolicy),
	}).SetupWithManager(mgr); err != nil {
		setupLog.Error(err, "unable to create controller", "controller", "GPUNode")
		os.Exit(1)
	}
	if err = (&controller.GPUPoolCompactionReconciler{
		Client:     mgr.GetClient(),
		Scheme:     mgr.GetScheme(),
		Recorder:   mgr.GetEventRecorder("GPUPoolCompaction"),
		Allocator:  allocator,
		Scheduler:  sched,
		KubeClient: kubeClient,
		Expander:   nodeExpander,
	}).SetupWithManager(mgr); err != nil {
		setupLog.Error(err, "unable to create controller", "controller", "GPUPoolCompaction")
		os.Exit(1)
	}
	if err = (&controller.GPUNodeClassReconciler{
		Client: mgr.GetClient(),
		Scheme: mgr.GetScheme(),
	}).SetupWithManager(mgr); err != nil {
		setupLog.Error(err, "unable to create controller", "controller", "GPUNodeClass")
		os.Exit(1)
	}
	if err = (&controller.SchedulingConfigTemplateReconciler{
		Client: mgr.GetClient(),
		Scheme: mgr.GetScheme(),
	}).SetupWithManager(mgr); err != nil {
		setupLog.Error(err, "unable to create controller", "controller", "SchedulingConfigTemplate")
		os.Exit(1)
	}
	if err = (&controller.PodReconciler{
		Client:         mgr.GetClient(),
		Scheme:         mgr.GetScheme(),
		Allocator:      allocator,
		PortAllocator:  portAllocator,
		Expander:       nodeExpander,
		IndexAllocator: indexAllocator,
	}).SetupWithManager(mgr); err != nil {
		setupLog.Error(err, "unable to create controller", "controller", "Pod")
		os.Exit(1)
	}
	if err = (&controller.NodeReconciler{
		Client:   mgr.GetClient(),
		Scheme:   mgr.GetScheme(),
		Recorder: mgr.GetEventRecorder("Node"),
	}).SetupWithManager(mgr); err != nil {
		setupLog.Error(err, "unable to create controller", "controller", "Node")
		os.Exit(1)
	}

	if err = (&controller.WorkloadProfileReconciler{
		Client: mgr.GetClient(),
		Scheme: mgr.GetScheme(),
	}).SetupWithManager(mgr); err != nil {
		setupLog.Error(err, "unable to create controller", "controller", "WorkloadProfile")
		os.Exit(1)
	}
	if err = (&controller.TensorFusionWorkloadReconciler{
		Client:        mgr.GetClient(),
		Scheme:        mgr.GetScheme(),
		Recorder:      mgr.GetEventRecorder("tensorfusionworkload"),
		PortAllocator: portAllocator,
	}).SetupWithManager(mgr); err != nil {
		setupLog.Error(err, "unable to create controller", "controller", "TensorFusionWorkload")
		os.Exit(1)
	}
	if err = (&controller.GPUResourceQuotaReconciler{
		Client:   mgr.GetClient(),
		Scheme:   mgr.GetScheme(),
		Recorder: mgr.GetEventRecorder("GPUResourceQuota"),

		QuotaStore: allocator.GetQuotaStore(),
	}).SetupWithManager(mgr); err != nil {
		setupLog.Error(err, "unable to create controller", "controller", "GPUResourceQuota")
		os.Exit(1)
	}

	if err := (&controller.GPUNodeClaimReconciler{
		Client:   mgr.GetClient(),
		Scheme:   mgr.GetScheme(),
		Expander: nodeExpander,
		Recorder: mgr.GetEventRecorder("GPUNodeClaim"),
	}).SetupWithManager(mgr); err != nil {
		setupLog.Error(err, "unable to create controller", "controller", "GPUNodeClaim")
		os.Exit(1)
	}
}

func startWebhook(
	mgr manager.Manager,
	portAllocator *portallocator.PortAllocator,
	indexAllocator *indexallocator.IndexAllocator,
	pricingProvider pricing.PricingProvider,
) {
	if os.Getenv(constants.EnableWebhookEnv) == constants.FalseStringValue {
		return
	}
	if err := webhookcorev1.SetupPodWebhookWithManager(mgr, portAllocator, indexAllocator, pricingProvider); err != nil {
		setupLog.Error(err, "unable to create webhook", "webhook", "Pod")
		os.Exit(1)
	}
}

func startScheduler(
	ctx context.Context,
	allocator *gpuallocator.GpuAllocator,
	indexAllocator *indexallocator.IndexAllocator,
	mgr manager.Manager,
	k8sVersion *k8sVer.Version,
) (*scheduler.Scheduler, *expander.NodeExpander) {
	if os.Getenv(constants.EnableSchedulerEnv) == constants.FalseStringValue {
		return nil, nil
	}
	if schedulerConfigPath == "" {
		setupLog.Error(nil, "scheduler config path is empty, please and --scheduler-config in command line")
		os.Exit(1)
	}

	// Create gang scheduling manager
	gangManager := gang.NewManager(nil, mgr.GetEventRecorder("GangScheduler"), gpuresources.Name)
	// Let the allocator's assumed-allocation TTL sweep recognize legitimately
	// gang-waiting pods so they are not mistaken for orphans.
	allocator.SetGangWaitingProbe(func(podUID string) bool {
		return gangManager.IsPodWaiting(types.UID(podUID))
	})

	gpuResourceFitOpt := app.WithPlugin(
		gpuresources.Name,
		gpuresources.NewWithDeps(allocator, indexAllocator, gangManager, mgr.GetClient()),
	)
	gpuTopoOpt := app.WithPlugin(
		gpuTopoPlugin.Name,
		gpuTopoPlugin.New(),
	)

	cc, scheduler, nodeExpander, err := sched.SetupScheduler(
		ctx, mgr, schedulerConfigPath, false, k8sVersion,
		allocator, enableAutoExpander, gpuResourceFitOpt, gpuTopoOpt,
	)
	if err != nil {
		setupLog.Error(err, "unable to create tensor fusion scheduler")
		os.Exit(1)
	}

	if err := sched.RunScheduler(ctx, cc, scheduler, mgr); err != nil {
		setupLog.Error(err, "unable to run tensor fusion scheduler")
		os.Exit(1)
	}
	return scheduler, nodeExpander
}

func setupTimeSeriesAndWatchGlobalConfigChanges(ctx context.Context, mgr manager.Manager) {
	globalConfig := &config.GlobalConfig{}
	if err := utils.LoadConfigFromFile(dynamicConfigPath, globalConfig); err != nil {
		setupLog.Error(err, "unable to load global config file", "configPath", dynamicConfigPath)
		os.Exit(1)
	}
	config.SetGlobalConfig(globalConfig)
	// set env so scheduler default preemption reads effective preempt cluster-wide
	preemptVal := strconv.FormatBool(globalConfig.PreemptClusterWideFromEnv)
	if err := os.Setenv(constants.SchedulerPreemptClusterWideEnv, preemptVal); err != nil {
		setupLog.Error(err, "failed to set preempt cluster-wide env")
	}
	// get env PreemptClusterWideFromEnv
	preemptClusterWideFromEnv := os.Getenv(constants.SchedulerPreemptClusterWideEnv)
	setupLog.Info("preempt cluster-wide from env", "preemptClusterWideFromEnv", preemptClusterWideFromEnv)
	// only init TSDB and evaluator in leader
	needTSDB := enableAlert || enableAutoScale

	err := mgr.Add(manager.RunnableFunc(func(ctx context.Context) error {
		// Always close alertEvaluatorReady — even when neither alert nor
		// auto-scale is enabled — so config-watcher goroutines that block
		// on `<-alertEvaluatorReady` (see watchAndHandleConfigChanges) can
		// proceed instead of accumulating one zombie goroutine per
		// hot-reload of the dynamic config.
		defer close(alertEvaluatorReady)
		if !needTSDB {
			return nil
		}
		timeSeriesDB = setupTimeSeriesDB(ctx)
		alertEvaluator = alert.NewAlertEvaluator(ctx, timeSeriesDB, config.GetGlobalConfig().AlertRules, alertManagerAddr)
		alertCanBeEnabled = true
		setupLog.Info("time series db setup started, connecting in the background.")
		return nil
	}))
	if err != nil {
		setupLog.Error(err, "unable to add time series setup to manager")
		os.Exit(1)
	}
	go watchAndHandleConfigChanges(ctx, mgr, needTSDB)
}

func watchAndHandleConfigChanges(ctx context.Context, mgr manager.Manager, needTSDB bool) {
	ch, err := utils.WatchConfigFileChanges(ctx, dynamicConfigPath)
	if err != nil {
		ctrl.Log.Error(err, "unable to watch global config file, file may not exist",
			"configPath", dynamicConfigPath)
		os.Exit(1)
	}

	for data := range ch {
		ctrl.Log.Info("global config file loading")
		globalConfig := &config.GlobalConfig{}
		err := yaml.Unmarshal(data, globalConfig)
		if err != nil {
			ctrl.Log.Error(err, "unable to reload global config file, not valid config structure",
				"configPath", dynamicConfigPath)
			continue
		}
		// check if preemptClusterWideFromEnv is changed
		if globalConfig.PreemptClusterWideFromEnv != config.GetGlobalConfig().PreemptClusterWideFromEnv {
			preemptVal := strconv.FormatBool(globalConfig.PreemptClusterWideFromEnv)
			if err := os.Setenv(constants.SchedulerPreemptClusterWideEnv, preemptVal); err != nil {
				ctrl.Log.Error(err, "failed to set preempt cluster-wide env")
			}
			preemptClusterWideFromEnv := os.Getenv(constants.SchedulerPreemptClusterWideEnv)
			ctrl.Log.Info("preempt cluster-wide from env", "preemptClusterWideFromEnv", preemptClusterWideFromEnv)
		}
		config.SetGlobalConfig(globalConfig)
		// handle alert rules update — only when alert is actually enabled.
		// Spawning a goroutine here regardless used to leak: when
		// --enable-alert and --enable-auto-scale were both false, the TSDB
		// runnable returned early and never closed alertEvaluatorReady, so
		// the goroutine sat on `<-alertEvaluatorReady` forever. Each
		// config-file write leaked one zombie goroutine. The goroutine
		// only does meaningful work when both `alertCanBeEnabled` and
		// `enableAlert` are true, so move the gate up front and skip
		// spawning entirely otherwise.
		if enableAlert {
			go func() {
				<-alertEvaluatorReady
				if alertCanBeEnabled {
					if updateErr := alertEvaluator.UpdateAlertRules(globalConfig.AlertRules); updateErr != nil {
						ctrl.Log.Error(updateErr, "unable to update alert rules", "configPath", dynamicConfigPath)
					}
				}
			}()
		}

		// handle metrics ttl update
		if needTSDB {
			go func() {
				<-mgr.Elected()
				if ttlErr := timeSeriesDB.SetTableTTL(globalConfig.MetricsTTL); ttlErr != nil {
					ctrl.Log.Error(ttlErr, "unable to update metrics ttl", "ttl config", globalConfig.MetricsTTL)
				}
			}()
		}
	}
}

// nodeHourlyPrice is what a node of an instance type costs per hour when
// bought as the given capacity type ("on-demand", "spot" or "reserved"),
// according to the pricing tables. It has no answer for a node whose instance
// type or capacity type the tables do not know (an on-premises node, for
// example); the metrics recorder then prices the node by its GPUs.
//
// The second result says where the figure comes from, as one of the
// price_source values of the metrics recorder: "list" for a price listed in
// the pricing tables, "spot-estimate" for a spot rate the tables do not list
// and that is the on-demand price multiplied by an assumed factor.
func nodeHourlyPrice(instanceType, capacityType, region string) (float64, string, bool) {
	parsed, known := pricing.ParseCapacityType(capacityType)
	if !known {
		return 0, "", false
	}
	price, source, err := pricing.NewStaticPricingProvider().HourlyPriceWithSource(instanceType, parsed, region)
	if err != nil || price <= 0 {
		return 0, "", false
	}
	return price, string(source), true
}

func startMetricsRecorder(
	enableLeaderElection bool,
	mgr manager.Manager,
	gpuPricingMap map[string]float64,
	providerManager *provider.Manager,
) metrics.MetricsRecorder {
	metricsRecorder := metrics.MetricsRecorder{
		MetricsOutputPath: metricsPath,
		ProviderManager:   providerManager,
		ConfigMapPricing:  gpuPricingMap,

		// Worker level map will be updated by cluster reconcile
		// Key is poolName, second level key is QoS level
		WorkerUnitPriceMap: make(map[string]map[string]metrics.RawBillingPricing, 8),

		// A node bought as spot or reserved capacity is costed at the price of
		// that capacity type, not at the on-demand one.
		NodeHourlyPrice: nodeHourlyPrice,
	}
	if enableLeaderElection {
		go func() {
			<-mgr.Elected()
			metricsRecorder.Start()
		}()
	} else {
		go metricsRecorder.Start()
	}
	return metricsRecorder
}

func startAutoScaler(ctx context.Context, mgr manager.Manager, allocator *gpuallocator.GpuAllocator) {
	if enableAutoScale {
		setupLog.Info("auto scale enabled")
		// Setting up the auto scaler connects to the time series database, which
		// is usually still starting when the operator is installed. Exiting on
		// that error restarted the operator until the database was up. The set-up
		// is retried in the background instead, and the auto scaler is added to
		// the manager as soon as the database answers.
		go func() {
			if err := metrics.RetryUntilConnected(ctx, "auto scaler metrics database", metrics.ConnectBackoff{}, func() error {
				return autoscaler.SetupWithManager(mgr, allocator)
			}); err == nil {
				setupLog.Info("auto scaler set up")
			}
		}()
	}
}

// Setup GreptimeDB connection. The handle is returned at once and connects in
// the background: an unreachable database is not a reason to stop or to block
// the operator. Until the connection is there, alert rules yield nothing and
// the metrics TTL is not applied.
func setupTimeSeriesDB(ctx context.Context) *metrics.TimeSeriesDB {
	timeSeriesDB := &metrics.TimeSeriesDB{}
	connection := metrics.GreptimeDBConnection{
		Host:     utils.GetEnvOrDefault("TSDB_MYSQL_HOST", "127.0.0.1"),
		Port:     utils.GetEnvOrDefault("TSDB_MYSQL_PORT", "4002"),
		User:     utils.GetEnvOrDefault("TSDB_MYSQL_USER", "root"),
		Password: utils.GetEnvOrDefault("TSDB_MYSQL_PASSWORD", ""),
		Database: utils.GetEnvOrDefault("TSDB_MYSQL_DATABASE", "public"),
	}
	go func() {
		if err := timeSeriesDB.ConnectWithRetry(ctx, connection, metrics.ConnectBackoff{}); err != nil {
			return
		}
		setupLog.Info("time series db connected", "connection", connection.Host, "port",
			connection.Port, "user", connection.User, "database", connection.Database)
		// A TTL configured while the database was unreachable was skipped.
		if ttl := config.GetGlobalConfig().MetricsTTL; ttl != "" {
			if ttlErr := timeSeriesDB.SetTableTTL(ttl); ttlErr != nil {
				setupLog.Error(ttlErr, "unable to update metrics ttl", "ttl config", ttl)
			}
		}
	}()
	return timeSeriesDB
}

func addStopHandlers(mgr manager.Manager, allocator *gpuallocator.GpuAllocator) {
	err := mgr.Add(manager.RunnableFunc(func(ctx context.Context) error {
		// wait for the context to be done
		<-ctx.Done()
		setupLog.Info("stopping allocator")
		if allocator != nil {
			allocator.Stop()
		}
		return nil
	}))
	if err != nil {
		setupLog.Error(err, "unable to add allocator cleanup to manager")
		os.Exit(1)
	}
}

func ensureLeaderInfoConfigMap(mgr manager.Manager) {
	err := mgr.Add(manager.RunnableFunc(func(ctx context.Context) error {
		<-mgr.Elected()
		leaderInfo := &v1.ConfigMap{
			ObjectMeta: metav1.ObjectMeta{
				Name:      constants.LeaderInfoConfigMapName,
				Namespace: utils.CurrentNamespace(),
			},
		}
		err := retry.RetryOnConflict(retry.DefaultBackoff, func() error {
			_, err := controllerutil.CreateOrUpdate(ctx, mgr.GetClient(), leaderInfo, func() error {
				leaderInfo.Data = map[string]string{
					constants.LeaderInfoConfigMapLeaderIPKey: utils.CurrentIP(),
				}
				return nil
			})
			return err
		})
		if err != nil {
			setupLog.Error(err, "Failed to update leader IP info in ConfigMap")
		}
		return nil
	}))
	if err != nil {
		setupLog.Error(err, "unable to add leader info config map to manager")
		os.Exit(1)
	}
}
