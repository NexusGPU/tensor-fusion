package sched

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"
	"time"

	tfv1 "github.com/NexusGPU/tensor-fusion/api/v1"
	"github.com/NexusGPU/tensor-fusion/cmd/sched"
	"github.com/NexusGPU/tensor-fusion/internal/controller"
	"github.com/NexusGPU/tensor-fusion/internal/gpuallocator"
	"github.com/NexusGPU/tensor-fusion/internal/indexallocator"
	"github.com/NexusGPU/tensor-fusion/internal/scheduler/expander"
	gpuResourceFitPlugin "github.com/NexusGPU/tensor-fusion/internal/scheduler/gpuresources"
	gpuTopoPlugin "github.com/NexusGPU/tensor-fusion/internal/scheduler/gputopo"
	"github.com/NexusGPU/tensor-fusion/internal/utils"
	"github.com/NexusGPU/tensor-fusion/pkg/constants"
	"github.com/stretchr/testify/require"
	v1 "k8s.io/api/core/v1"
	policyv1 "k8s.io/api/policy/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/util/intstr"
	"k8s.io/apimachinery/pkg/util/version"
	"k8s.io/apiserver/pkg/util/feature"
	"k8s.io/client-go/discovery"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/kubernetes/scheme"
	"k8s.io/client-go/tools/events"
	"k8s.io/klog/v2"
	"k8s.io/kubernetes/cmd/kube-scheduler/app"
	"k8s.io/kubernetes/pkg/scheduler"
	st "k8s.io/kubernetes/pkg/scheduler/testing"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/envtest"
	karpv1 "sigs.k8s.io/karpenter/pkg/apis/v1"
)

// This file runs the reserved capacity preference end to end, as far as that
// is possible without a cloud account: a real API server (envtest, with the
// TensorFusion and Karpenter CRDs), the real kube-scheduler with its default
// plugins and the two TensorFusion plugins, the real GPU allocator, node
// expander and compaction controller. What is simulated is Karpenter with the
// AWS provider (fakeKarpenter below) and the kubelet.

const (
	rcNamespace  = "reserved-capacity-ns"
	rcPool       = "reserved-capacity-pool"
	rcNodePool   = "gpu"
	rcGPUsOnNode = 4

	awsReservationIDLabel = "karpenter.k8s.aws/capacity-reservation-id"
)

// ---- Karpenter with the AWS provider, reduced to what matters here --------

// fakeKarpenter stands in for Karpenter's NodeClaim lifecycle controller and
// the AWS provider. It launches a NodeClaim the way karpenter-provider-aws
// v1.8 does, as far as the capacity type goes:
//
//   - getCapacityType (pkg/providers/instance/instance.go): reserved if the
//     NodeClaim's requirements allow it and a compatible reservation has
//     capacity left, then spot, then on-demand.
//   - A reservation is only compatible if the NodeClaim's requirement on
//     karpenter.k8s.aws/capacity-reservation-id, when it has one, names it
//     (ReservedOfferingFilter, pkg/providers/instance/filter/filter.go).
//   - When nothing the NodeClaim allows can be launched, the launch fails with
//     an InsufficientCapacityError: the lifecycle controller publishes an event
//     with that reason and deletes the NodeClaim (Karpenter core,
//     pkg/controllers/nodeclaim/lifecycle/launch.go). No instance exists.
//
// Karpenter's own provisioner, which creates the NodeClaims of the first nodes
// here, narrows a NodeClaim it schedules into reserved capacity to
// capacity-type In [reserved] and the reservation IDs it counted on
// (FinalizeScheduling, pkg/controllers/provisioning/scheduling/nodeclaim.go).
type fakeKarpenter struct {
	t   *testing.T
	env *reservedCapacityEnv

	// reservations: capacity reservation ID -> instances left.
	reservations map[string]int
	// launched records what every NodeClaim turned into, in launch order.
	launched []launchRecord
}

type launchRecord struct {
	claim         string
	capacityType  string
	reservationID string
	node          string
}

// provision does what Karpenter's provisioner does for a Pod it schedules
// itself: it creates a NodeClaim of the NodePool and launches it.
func (k *fakeKarpenter) provision(name string) *v1.Node {
	k.t.Helper()
	ctx := k.env.ctx
	nodePool := &karpv1.NodePool{}
	require.NoError(k.t, k.env.client.Get(ctx, client.ObjectKey{Name: rcNodePool}, nodePool))

	requirements := append([]karpv1.NodeSelectorRequirementWithMinValues(nil), nodePool.Spec.Template.Spec.Requirements...)
	requirements = append(requirements, karpRequirement(v1.LabelInstanceTypeStable, "g5.12xlarge"))
	// FinalizeScheduling: a claim counted against reservations is narrowed.
	ids := k.reservationsWithCapacity(nil)
	if len(ids) > 0 && capacityTypeAllowed(requirements, karpv1.CapacityTypeReserved) {
		requirements = replaceRequirement(requirements,
			karpRequirement(karpv1.CapacityTypeLabelKey, karpv1.CapacityTypeReserved))
		requirements = append(requirements, karpRequirement(awsReservationIDLabel, ids[0]))
	}
	claim := &karpv1.NodeClaim{
		ObjectMeta: metav1.ObjectMeta{
			Name:   name,
			Labels: map[string]string{karpv1.NodePoolLabelKey: nodePool.Name},
			OwnerReferences: []metav1.OwnerReference{{
				APIVersion: "karpenter.sh/v1", Kind: "NodePool", Name: nodePool.Name, UID: nodePool.UID,
				BlockOwnerDeletion: ptr.To(true),
			}},
		},
		Spec: karpv1.NodeClaimSpec{
			Requirements: requirements,
			NodeClassRef: nodePool.Spec.Template.Spec.NodeClassRef,
		},
	}
	require.NoError(k.t, k.env.client.Create(ctx, claim))
	node := k.launch(claim.Name)
	require.NotNil(k.t, node, "Karpenter's own NodeClaim %s must launch", name)
	return node
}

// launch resolves a NodeClaim into a node, or fails it for lack of capacity
// and returns nil.
func (k *fakeKarpenter) launch(claimName string) *v1.Node {
	k.t.Helper()
	ctx := k.env.ctx
	claim := &karpv1.NodeClaim{}
	require.NoError(k.t, k.env.client.Get(ctx, client.ObjectKey{Name: claimName}, claim))

	capacityType, reservationID := "", ""
	switch {
	case capacityTypeAllowed(claim.Spec.Requirements, karpv1.CapacityTypeReserved) &&
		len(k.reservationsWithCapacity(claim.Spec.Requirements)) > 0:
		capacityType = karpv1.CapacityTypeReserved
		reservationID = k.reservationsWithCapacity(claim.Spec.Requirements)[0]
		k.reservations[reservationID]--
	case capacityTypeAllowed(claim.Spec.Requirements, karpv1.CapacityTypeSpot):
		capacityType = karpv1.CapacityTypeSpot
	case capacityTypeAllowed(claim.Spec.Requirements, karpv1.CapacityTypeOnDemand):
		capacityType = karpv1.CapacityTypeOnDemand
	default:
		// InsufficientCapacityError: event, then the NodeClaim is deleted.
		require.NoError(k.t, k.env.client.Create(ctx, &v1.Event{
			ObjectMeta: metav1.ObjectMeta{GenerateName: claim.Name + ".", Namespace: "default"},
			InvolvedObject: v1.ObjectReference{
				Kind: "NodeClaim", APIVersion: "karpenter.sh/v1", Name: claim.Name, UID: claim.UID,
			},
			Reason:  "InsufficientCapacityError",
			Message: "all requested instance types were unavailable during launch",
			Type:    v1.EventTypeWarning,
		}))
		require.NoError(k.t, k.env.client.Delete(ctx, claim))
		k.launched = append(k.launched, launchRecord{claim: claim.Name})
		return nil
	}

	nodeName := "node-" + claim.Name
	labels := map[string]string{
		constants.KubernetesHostNameLabel: nodeName,
		karpv1.NodePoolLabelKey:           claim.Labels[karpv1.NodePoolLabelKey],
		karpv1.CapacityTypeLabelKey:       capacityType,
		v1.LabelInstanceTypeStable:        "g5.12xlarge",
		v1.LabelTopologyZone:              "us-west-2a",
	}
	if reservationID != "" {
		labels[awsReservationIDLabel] = reservationID
	}
	// Karpenter copies the NodeClaim's labels and annotations to the Node.
	for key, value := range claim.Labels {
		if _, exists := labels[key]; !exists {
			labels[key] = value
		}
	}
	node := &v1.Node{
		ObjectMeta: metav1.ObjectMeta{
			Name:        nodeName,
			Labels:      labels,
			Annotations: claim.Annotations,
			OwnerReferences: []metav1.OwnerReference{{
				APIVersion: "karpenter.sh/v1", Kind: "NodeClaim", Name: claim.Name, UID: claim.UID,
				BlockOwnerDeletion: ptr.To(true),
			}},
		},
	}
	k.env.createNodeWithGPUs(node)

	// The provider writes the resolved labels back to the NodeClaim.
	if claim.Labels == nil {
		claim.Labels = map[string]string{}
	}
	claim.Labels[karpv1.CapacityTypeLabelKey] = capacityType
	if reservationID != "" {
		claim.Labels[awsReservationIDLabel] = reservationID
	}
	require.NoError(k.t, k.env.client.Update(ctx, claim))
	// The lifecycle controller records the node once it has registered.
	claim.Status.NodeName = nodeName
	require.NoError(k.t, k.env.client.Status().Update(ctx, claim))

	k.launched = append(k.launched, launchRecord{
		claim: claim.Name, capacityType: capacityType, reservationID: reservationID, node: nodeName,
	})
	return node
}

// reservationsWithCapacity lists the reservations that have instances left
// and that the requirements, if they name reservations, allow.
func (k *fakeKarpenter) reservationsWithCapacity(requirements []karpv1.NodeSelectorRequirementWithMinValues) []string {
	var allowed map[string]struct{}
	for _, requirement := range requirements {
		if requirement.Key == awsReservationIDLabel && requirement.Operator == v1.NodeSelectorOpIn {
			allowed = make(map[string]struct{}, len(requirement.Values))
			for _, id := range requirement.Values {
				allowed[id] = struct{}{}
			}
		}
	}
	var ids []string
	for id, left := range k.reservations {
		if left <= 0 {
			continue
		}
		if allowed != nil {
			if _, ok := allowed[id]; !ok {
				continue
			}
		}
		ids = append(ids, id)
	}
	sort.Strings(ids)
	return ids
}

func capacityTypeAllowed(requirements []karpv1.NodeSelectorRequirementWithMinValues, capacityType string) bool {
	for _, requirement := range requirements {
		if requirement.Key != karpv1.CapacityTypeLabelKey {
			continue
		}
		has := false
		for _, value := range requirement.Values {
			has = has || value == capacityType
		}
		switch requirement.Operator {
		case v1.NodeSelectorOpIn:
			if !has {
				return false
			}
		case v1.NodeSelectorOpNotIn:
			if has {
				return false
			}
		}
	}
	return true
}

func karpRequirement(key string, values ...string) karpv1.NodeSelectorRequirementWithMinValues {
	return karpv1.NodeSelectorRequirementWithMinValues{NodeSelectorRequirement: v1.NodeSelectorRequirement{
		Key: key, Operator: v1.NodeSelectorOpIn, Values: values,
	}}
}

func replaceRequirement(requirements []karpv1.NodeSelectorRequirementWithMinValues,
	replacement karpv1.NodeSelectorRequirementWithMinValues) []karpv1.NodeSelectorRequirementWithMinValues {
	out := make([]karpv1.NodeSelectorRequirementWithMinValues, 0, len(requirements)+1)
	for _, requirement := range requirements {
		if requirement.Key != replacement.Key {
			out = append(out, requirement)
		}
	}
	return append(out, replacement)
}

// ---- the environment ------------------------------------------------------

type reservedCapacityEnv struct {
	t      *testing.T
	ctx    context.Context
	client client.Client

	scheduler  *scheduler.Scheduler
	allocator  *gpuallocator.GpuAllocator
	expander   *expander.NodeExpander
	compaction *controller.GPUPoolCompactionReconciler
	karpenter  *fakeKarpenter
	pool       *tfv1.GPUPool
	nextIndex  int
}

// newReservedCapacityEnv starts the API server and the scheduler. The NodePool
// allows the given capacity types; preferReserved is the scheduler plugin's
// preferReservedCapacity argument.
func newReservedCapacityEnv(
	t *testing.T, preferReserved bool, nodePoolCapacityTypes []string, reservations map[string]int,
) *reservedCapacityEnv {
	t.Helper()
	if os.Getenv("KUBEBUILDER_ASSETS") == "" {
		t.Skip("KUBEBUILDER_ASSETS is not set; run through `make test` or `make ut-sched`")
	}
	require.NoError(t, tfv1.AddToScheme(scheme.Scheme))

	testEnvironment := &envtest.Environment{
		CRDDirectoryPaths: []string{
			filepath.Join("..", "..", "config", "crd", "bases"),
			filepath.Join("..", "..", "test", "crd"),
		},
		ErrorIfCRDPathMissing: true,
	}
	cfg, err := testEnvironment.Start()
	require.NoError(t, err)
	t.Cleanup(func() { _ = testEnvironment.Stop() })

	serverVersion, err := discovery.NewDiscoveryClientForConfigOrDie(cfg).ServerVersion()
	require.NoError(t, err)
	ver := version.MustParseGeneric(serverVersion.GitVersion)
	t.Setenv(constants.KubeApiVersionMajorEnv, fmt.Sprint(ver.Major()))
	t.Setenv(constants.KubeApiVersionMinorEnv, fmt.Sprint(ver.Minor()))
	ver = version.MajorMinor(ver.Major(), ver.Minor())
	_ = feature.DefaultMutableFeatureGate.SetEmulationVersion(ver)

	previousKubeconfig, hadKubeconfig := os.LookupEnv("KUBECONFIG")
	kubeconfigPath, err := writeKubeconfigToTempFileAndSetEnv(cfg)
	require.NoError(t, err)
	t.Cleanup(func() {
		_ = cleanupKubeconfigTempFile(kubeconfigPath)
		if hadKubeconfig {
			_ = os.Setenv("KUBECONFIG", previousKubeconfig)
		}
	})

	k8sClient, err := client.New(cfg, client.Options{Scheme: scheme.Scheme})
	require.NoError(t, err)

	ctx, cancel := context.WithTimeout(context.Background(), 4*time.Minute)
	t.Cleanup(cancel)
	ctx = klog.NewContext(ctx, klog.Background())

	env := &reservedCapacityEnv{t: t, ctx: ctx, client: k8sClient}
	env.karpenter = &fakeKarpenter{t: t, env: env, reservations: reservations}

	require.NoError(t, k8sClient.Create(ctx, &v1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: rcNamespace}}))
	require.NoError(t, k8sClient.Create(ctx, &karpv1.NodePool{
		ObjectMeta: metav1.ObjectMeta{Name: rcNodePool},
		Spec: karpv1.NodePoolSpec{Template: karpv1.NodeClaimTemplate{Spec: karpv1.NodeClaimTemplateSpec{
			Requirements: []karpv1.NodeSelectorRequirementWithMinValues{
				karpRequirement(karpv1.CapacityTypeLabelKey, nodePoolCapacityTypes...),
			},
			NodeClassRef: &karpv1.NodeClassReference{Group: "karpenter.k8s.aws", Kind: "EC2NodeClass", Name: "default"},
		}}},
	}))
	env.pool = &tfv1.GPUPool{
		ObjectMeta: metav1.ObjectMeta{Name: rcPool},
		Spec: tfv1.GPUPoolSpec{
			CapacityConfig: &tfv1.CapacityConfig{},
			NodeManagerConfig: &tfv1.NodeManagerConfig{
				ProvisioningMode: tfv1.ProvisioningModeAutoSelect,
				NodeCompaction: &tfv1.NodeCompaction{
					Period: "1m",
					Defrag: &tfv1.NodeDefragConfig{
						Enabled:  true,
						Schedule: "* * * * *",
						Timezone: "UTC",
						// Also the minimum age of a worker before defrag may
						// move it; Pods of this test are seconds old.
						MaxDuration:                 "1s",
						UtilizationThresholdPercent: 50,
					},
				},
			},
		},
	}
	require.NoError(t, k8sClient.Create(ctx, env.pool))

	env.allocator = gpuallocator.NewGpuAllocator(ctx, nil, k8sClient, time.Second)
	require.NoError(t, env.allocator.InitGPUAndQuotaStore())
	env.allocator.ReconcileAllocationState()
	env.allocator.SetAllocatorReady()
	indexAllocator, err := indexallocator.NewIndexAllocator(ctx, k8sClient)
	require.NoError(t, err)
	indexAllocator.SetReady()

	utils.SetProgressiveMigration(false)

	// The sample configuration is what local runs use; add the argument under
	// test to the GPUResourcesFit plugin.
	sample, err := os.ReadFile(filepath.Join("..", "..", "config", "samples", "scheduler-config.yaml"))
	require.NoError(t, err)
	const anchor = "      maxWorkerPerNode: 256\n"
	require.Contains(t, string(sample), anchor)
	configPath := filepath.Join(t.TempDir(), "scheduler-config.yaml")
	require.NoError(t, os.WriteFile(configPath, []byte(strings.Replace(string(sample), anchor,
		anchor+fmt.Sprintf("      preferReservedCapacity: %t\n", preferReserved), 1)), 0o600))

	cc, sched, _, err := sched.SetupScheduler(ctx, nil, configPath, true, ver, env.allocator, false,
		app.WithPlugin(gpuResourceFitPlugin.Name,
			gpuResourceFitPlugin.NewWithDeps(env.allocator, indexAllocator, nil, k8sClient)),
		app.WithPlugin(gpuTopoPlugin.Name, gpuTopoPlugin.New()),
	)
	require.NoError(t, err)
	env.scheduler = sched
	sched.SchedulingQueue.Run(klog.FromContext(ctx))
	if sched.APIDispatcher != nil {
		sched.APIDispatcher.Run(klog.FromContext(ctx))
	}
	cc.EventBroadcaster.StartRecordingToSink(ctx.Done())
	cc.InformerFactory.Start(ctx.Done())
	if cc.DynInformerFactory != nil {
		cc.DynInformerFactory.Start(ctx.Done())
	}
	cc.InformerFactory.WaitForCacheSync(ctx.Done())
	if cc.DynInformerFactory != nil {
		cc.DynInformerFactory.WaitForCacheSync(ctx.Done())
	}
	require.NoError(t, sched.WaitForHandlersSync(ctx))
	require.Equal(t, preferReserved, env.allocator.PreferReservedCapacity(),
		"the plugin argument must reach the allocator, which defrag and the expander read")

	env.expander = expander.NewNodeExpander(ctx, env.allocator, sched, k8sClient, &events.FakeRecorder{})
	env.compaction = &controller.GPUPoolCompactionReconciler{
		Client:     k8sClient,
		Scheme:     scheme.Scheme,
		Recorder:   &events.FakeRecorder{},
		Allocator:  env.allocator,
		Scheduler:  sched,
		KubeClient: kubernetes.NewForConfigOrDie(cfg),
	}
	return env
}

// createNodeWithGPUs registers a node the way the kubelet, the hypervisor and
// the node controller do together: Node with status, its GPUs, its GPUNode.
func (e *reservedCapacityEnv) createNodeWithGPUs(node *v1.Node) {
	e.t.Helper()
	capacity := v1.ResourceList{
		v1.ResourceCPU:    resource.MustParse("48"),
		v1.ResourceMemory: resource.MustParse("192Gi"),
		v1.ResourcePods:   resource.MustParse("110"),
	}
	// The hypervisor's device plugins advertise the index resources.
	for bucket := range constants.IndexKeyLength {
		key := fmt.Sprintf("%s%s%x", constants.PodIndexAnnotation, constants.PodIndexDelimiter, bucket)
		capacity[v1.ResourceName(key)] = *resource.NewQuantity(
			int64(constants.IndexModLength*(constants.IndexModLength+1)/2), resource.DecimalSI)
	}
	status := v1.NodeStatus{
		Capacity: capacity, Allocatable: capacity, Phase: v1.NodeRunning,
		Conditions: []v1.NodeCondition{{Type: v1.NodeReady, Status: v1.ConditionTrue}},
	}
	require.NoError(e.t, e.client.Create(e.ctx, node))
	// The API server taints a new Node as not ready; the node lifecycle
	// controller, which does not run here, removes the taint.
	node.Spec.Taints = nil
	require.NoError(e.t, e.client.Update(e.ctx, node))
	node.Status = status
	require.NoError(e.t, e.client.Status().Update(e.ctx, node))

	for i := 0; i < rcGPUsOnNode; i++ {
		gpuStatus := tfv1.GPUStatus{
			Phase:        tfv1.TensorFusionGPUPhaseRunning,
			NodeSelector: map[string]string{constants.KubernetesHostNameLabel: node.Name},
			UsedBy:       tfv1.UsedByTensorFusion,
			Capacity:     &tfv1.Resource{Tflops: resource.MustParse("100"), Vram: resource.MustParse("24Gi")},
			Available:    &tfv1.Resource{Tflops: resource.MustParse("100"), Vram: resource.MustParse("24Gi")},
		}
		gpu := &tfv1.GPU{ObjectMeta: metav1.ObjectMeta{
			Name:   fmt.Sprintf("%s-gpu-%d", node.Name, i),
			Labels: map[string]string{constants.GpuPoolKey: rcPool, constants.LabelKeyOwner: node.Name},
		}}
		require.NoError(e.t, e.client.Create(e.ctx, gpu))
		gpu.Status = gpuStatus
		require.NoError(e.t, e.client.Status().Update(e.ctx, gpu))
		e.allocator.UpsertGPUForTesting(e.ctx, gpu)
	}

	gpuNode := &tfv1.GPUNode{ObjectMeta: metav1.ObjectMeta{
		Name: node.Name,
		Labels: map[string]string{
			fmt.Sprintf(constants.GPUNodePoolIdentifierLabelFormat, rcPool): constants.TrueStringValue,
			// The node controller mirrors the capacity type of the Node.
			karpv1.CapacityTypeLabelKey: node.Labels[karpv1.CapacityTypeLabelKey],
		},
	}}
	require.NoError(e.t, e.client.Create(e.ctx, gpuNode))
	gpuNode.Status = tfv1.GPUNodeStatus{
		Phase:       tfv1.TensorFusionGPUNodePhaseRunning,
		TotalTFlops: resource.MustParse(fmt.Sprint(100 * rcGPUsOnNode)),
		TotalVRAM:   resource.MustParse(fmt.Sprintf("%dGi", 24*rcGPUsOnNode)),
		TotalGPUs:   rcGPUsOnNode,
	}
	require.NoError(e.t, e.client.Status().Update(e.ctx, gpuNode))

	// The scheduler learns of the node through its informer.
	require.Eventually(e.t, func() bool {
		if err := e.scheduler.UpdateNodeInfoSnapshot(e.ctx); err != nil {
			return false
		}
		_, err := e.scheduler.Profiles[constants.SchedulerName].SnapshotSharedLister().NodeInfos().Get(node.Name)
		return err == nil
	}, 10*time.Second, 50*time.Millisecond, "scheduler cache never saw node %s", node.Name)
}

// newWorker returns a TensorFusion worker Pod that takes one whole GPU.
func (e *reservedCapacityEnv) newWorker(name string) *v1.Pod {
	pod := st.MakePod().
		Namespace(rcNamespace).
		Name(name).
		SchedulerName(constants.SchedulerName).
		Res(map[v1.ResourceName]string{v1.ResourceCPU: "100m", v1.ResourceMemory: "256Mi"}).
		ZeroTerminationGracePeriod().Obj()
	pod.Labels = map[string]string{
		constants.LabelComponent:              constants.ComponentWorker,
		constants.WorkloadKey:                 "reserved-capacity-workload",
		constants.TensorFusionEnabledLabelKey: constants.TrueStringValue,
	}
	pod.Annotations = map[string]string{
		constants.GpuPoolKey:              rcPool,
		constants.TFLOPSRequestAnnotation: "100",
		constants.VRAMRequestAnnotation:   "24Gi",
		constants.TFLOPSLimitAnnotation:   "100",
		constants.VRAMLimitAnnotation:     "24Gi",
		constants.GpuCountAnnotation:      "1",
	}
	// The Pod webhook gives every worker a device index, encoded as an
	// extended resource limit (index_0..index_f with quantities 1..8).
	slot := e.nextIndex % (constants.IndexKeyLength * constants.IndexModLength)
	e.nextIndex++
	indexKey := fmt.Sprintf("%s%s%x",
		constants.PodIndexAnnotation, constants.PodIndexDelimiter, slot/constants.IndexModLength)
	pod.Spec.Containers[0].Resources.Limits = v1.ResourceList{
		v1.ResourceName(indexKey): *resource.NewQuantity(int64(slot%constants.IndexModLength)+1, resource.DecimalSI),
	}
	return pod
}

// schedule creates the Pod and runs scheduling cycles for it until it is bound
// or the scheduler reports it unschedulable. It returns the node, "" when the
// Pod does not fit anywhere.
func (e *reservedCapacityEnv) schedule(pod *v1.Pod) string {
	e.t.Helper()
	require.NoError(e.t, e.client.Create(e.ctx, pod))
	return e.runSchedulingCycle(pod)
}

// reschedule moves a Pod that was unschedulable back to the active queue, as a
// cluster event would, and runs a scheduling cycle.
func (e *reservedCapacityEnv) reschedule(pod *v1.Pod) string {
	e.t.Helper()
	require.Eventually(e.t, func() bool {
		e.scheduler.SchedulingQueue.Activate(klog.FromContext(e.ctx), map[string]*v1.Pod{pod.Name: pod})
		pending, _ := e.scheduler.SchedulingQueue.PendingPods()
		for _, p := range pending {
			if p.UID == pod.UID {
				return true
			}
		}
		return false
	}, 10*time.Second, 100*time.Millisecond)
	return e.runSchedulingCycle(pod)
}

func (e *reservedCapacityEnv) runSchedulingCycle(pod *v1.Pod) string {
	e.t.Helper()
	done := make(chan struct{})
	go func() {
		defer close(done)
		e.scheduler.ScheduleOne(e.ctx)
	}()
	select {
	case <-done:
	case <-time.After(30 * time.Second):
		e.t.Fatalf("scheduling cycle for %s did not finish", pod.Name)
	}

	// The scheduling cycle is over. The Pod is either on its way to a node
	// (the binding cycle runs on its own) or back in the scheduling queue.
	nodeName := ""
	require.Eventually(e.t, func() bool {
		current := &v1.Pod{}
		if err := e.client.Get(e.ctx, client.ObjectKeyFromObject(pod), current); err != nil {
			return false
		}
		if current.Spec.NodeName != "" {
			nodeName = current.Spec.NodeName
			*pod = *current
			return true
		}
		pending, _ := e.scheduler.SchedulingQueue.PendingPods()
		for _, queued := range pending {
			if queued.UID != current.UID {
				continue
			}
			for _, condition := range current.Status.Conditions {
				if condition.Type == v1.PodScheduled && condition.Status == v1.ConditionFalse {
					e.t.Logf("pod %s is unschedulable: %s", pod.Name, condition.Message)
					*pod = *current
					return true
				}
			}
		}
		return false
	}, 20*time.Second, 50*time.Millisecond, "pod %s was neither bound nor reported unschedulable", pod.Name)

	if nodeName != "" {
		// The kubelet would report the Pod running.
		pod.Status.Phase = v1.PodRunning
		require.NoError(e.t, e.client.Status().Update(e.ctx, pod))
		// PostBind commits the allocation asynchronously to the binding.
		require.Eventually(e.t, func() bool {
			return e.allocator.HasAllocation(client.ObjectKeyFromObject(pod))
		}, 10*time.Second, 50*time.Millisecond, "allocation of %s never committed", pod.Name)
	}
	return nodeName
}

// deletePods removes Pods as a scale-in does and lets the allocator release
// their GPUs, which the Pod controller does in production.
func (e *reservedCapacityEnv) deletePods(pods ...*v1.Pod) {
	e.t.Helper()
	for _, pod := range pods {
		require.NoError(e.t, client.IgnoreNotFound(e.client.Delete(e.ctx, pod, client.GracePeriodSeconds(0))))
	}
	e.waitPodsGone(pods...)
}

func (e *reservedCapacityEnv) waitPodsGone(pods ...*v1.Pod) {
	e.t.Helper()
	for _, pod := range pods {
		require.Eventually(e.t, func() bool {
			return apierrors.IsNotFound(e.client.Get(e.ctx, client.ObjectKeyFromObject(pod), &v1.Pod{}))
		}, 20*time.Second, 50*time.Millisecond, "pod %s was not deleted", pod.Name)
		e.allocator.DeallocByPodIdentifier(e.ctx, client.ObjectKeyFromObject(pod))
	}
	e.allocator.ReconcileAllocationStateForTesting()
}

func (e *reservedCapacityEnv) capacityTypeOf(nodeName string) string {
	e.t.Helper()
	node := &v1.Node{}
	require.NoError(e.t, e.client.Get(e.ctx, client.ObjectKey{Name: nodeName}, node))
	return node.Labels[karpv1.CapacityTypeLabelKey]
}

func (e *reservedCapacityEnv) nodeClaims() []karpv1.NodeClaim {
	e.t.Helper()
	list := &karpv1.NodeClaimList{}
	require.NoError(e.t, e.client.List(e.ctx, list))
	return list.Items
}

// expand runs the node expander for a Pod the scheduler could not place and
// returns the NodeClaim it created; nil when it created none.
func (e *reservedCapacityEnv) expand(pod *v1.Pod) *karpv1.NodeClaim {
	e.t.Helper()
	before := make(map[string]struct{})
	for _, claim := range e.nodeClaims() {
		before[claim.Name] = struct{}{}
	}
	require.NoError(e.t, e.expander.ProcessRejectedPodForTesting(e.ctx, pod.DeepCopy()))
	var created []karpv1.NodeClaim
	for _, claim := range e.nodeClaims() {
		if _, existed := before[claim.Name]; !existed {
			created = append(created, claim)
		}
	}
	require.LessOrEqual(e.t, len(created), 1, "one expansion must create at most one NodeClaim")
	if len(created) == 0 {
		return nil
	}
	return &created[0]
}

func requirementValues(claim *karpv1.NodeClaim, key string) ([]string, bool) {
	for _, requirement := range claim.Spec.Requirements {
		if requirement.Key == key {
			return requirement.Values, true
		}
	}
	return nil, false
}

// ---- the scenarios --------------------------------------------------------

// The whole life of a pool whose NodePool allows reserved and on-demand
// capacity, with two capacity reservations of one instance each.
func TestReservedCapacityEndToEnd(t *testing.T) {
	env := newReservedCapacityEnv(t, true,
		[]string{karpv1.CapacityTypeOnDemand, karpv1.CapacityTypeReserved},
		map[string]int{"cr-a": 1, "cr-b": 1})
	karp := env.karpenter

	// --- A reserved node is preferred to a busier on-demand node ----------
	//
	// The cluster starts with an on-demand node, launched before the
	// reservations existed, that already runs three workers.
	karp.reservations = map[string]int{}
	onDemand1 := karp.provision("claim-od-1")
	require.Equal(t, karpv1.CapacityTypeOnDemand, env.capacityTypeOf(onDemand1.Name))
	for i := 0; i < 3; i++ {
		require.Equal(t, onDemand1.Name, env.schedule(env.newWorker(fmt.Sprintf("a-%d", i))))
	}
	// The reservations are bought and Karpenter launches a node into cr-a.
	karp.reservations = map[string]int{"cr-a": 1, "cr-b": 1}
	reserved1 := karp.provision("claim-res-1")
	require.Equal(t, karpv1.CapacityTypeReserved, env.capacityTypeOf(reserved1.Name))

	// Compact placement alone would fill the on-demand node (3 of 4 GPUs in
	// use) and leave the reserved node empty.
	firstOnReserved := env.newWorker("b-0")
	require.Equal(t, reserved1.Name, env.schedule(firstOnReserved),
		"a worker that fits on reserved capacity must not go to the busier on-demand node")

	// --- On-demand is still used once the reserved node is full -----------
	reserved1Pods := []*v1.Pod{firstOnReserved}
	for i := 1; i < rcGPUsOnNode; i++ {
		pod := env.newWorker(fmt.Sprintf("b-%d", i))
		require.Equal(t, reserved1.Name, env.schedule(pod))
		reserved1Pods = append(reserved1Pods, pod)
	}
	require.Equal(t, onDemand1.Name, env.schedule(env.newWorker("a-3")),
		"with reserved capacity full the worker must fall back to the on-demand node")

	// --- Expansion: a second reservation is used, not on-demand -----------
	//
	// Every GPU is taken. The template of the new node is the reserved node,
	// whose own NodeClaim Karpenter pinned to reservation cr-a, which is full.
	// A copy of that NodeClaim would have to go on-demand although cr-b has
	// an instance left.
	pending := env.newWorker("c-0")
	require.Empty(t, env.schedule(pending), "no GPU is free, the worker must be unschedulable")
	claim := env.expand(pending)
	require.NotNil(t, claim, "the expander must request a node")
	capacityTypes, _ := requirementValues(claim, karpv1.CapacityTypeLabelKey)
	require.ElementsMatch(t, []string{karpv1.CapacityTypeOnDemand, karpv1.CapacityTypeReserved}, capacityTypes,
		"the new NodeClaim must keep both capacity types of the NodePool")
	_, pinned := requirementValues(claim, awsReservationIDLabel)
	require.False(t, pinned, "the new NodeClaim must not be pinned to the template's reservation")

	reserved2 := karp.launch(claim.Name)
	require.NotNil(t, reserved2)
	require.Equal(t, karpv1.CapacityTypeReserved, env.capacityTypeOf(reserved2.Name),
		"Karpenter must launch into the reservation that has capacity left")
	require.Equal(t, "cr-b", karp.launched[len(karp.launched)-1].reservationID)
	env.expander.CheckInFlightNodeClaimsForTesting()
	require.Equal(t, reserved2.Name, env.reschedule(pending))

	reserved2Pods := []*v1.Pod{pending}
	for i := 1; i < rcGPUsOnNode; i++ {
		pod := env.newWorker(fmt.Sprintf("c-%d", i))
		require.Equal(t, reserved2.Name, env.schedule(pod))
		reserved2Pods = append(reserved2Pods, pod)
	}

	// --- Expansion with every reservation full: on-demand, first attempt --
	//
	// The NodeClaim allows on-demand, so Karpenter falls back by itself. No
	// NodeClaim fails, nothing has to be retried.
	claimsBefore := len(env.nodeClaims())
	pending = env.newWorker("d-0")
	require.Empty(t, env.schedule(pending))
	claim = env.expand(pending)
	require.NotNil(t, claim)
	onDemand2 := karp.launch(claim.Name)
	require.NotNil(t, onDemand2, "with the reservations full the NodeClaim must still launch, as on-demand")
	require.Equal(t, karpv1.CapacityTypeOnDemand, env.capacityTypeOf(onDemand2.Name))
	env.expander.CheckInFlightNodeClaimsForTesting()
	require.Equal(t, onDemand2.Name, env.reschedule(pending))
	require.Len(t, env.nodeClaims(), claimsBefore+1, "one pending worker must cost exactly one NodeClaim")
	onDemand2Pods := []*v1.Pod{pending}
	second := env.newWorker("d-1")
	require.Equal(t, onDemand2.Name, env.schedule(second))
	onDemand2Pods = append(onDemand2Pods, second)

	// A worker that the in-flight or existing nodes can take must not cause
	// another NodeClaim.
	require.Nil(t, env.expand(env.newWorker("never-created")),
		"free GPUs exist on the new on-demand node, expansion must not request another node")

	// --- Defrag: workers move from the on-demand node to reserved capacity -
	//
	// The business scales in: three of the four workers on the second
	// reserved node go away. The on-demand node now runs two workers (50%),
	// the reserved node one (25%).
	env.deletePods(reserved2Pods[1:]...)
	require.NoError(t, env.client.Create(env.ctx, &policyv1.PodDisruptionBudget{
		ObjectMeta: metav1.ObjectMeta{Name: "workers", Namespace: rcNamespace},
		Spec: policyv1.PodDisruptionBudgetSpec{
			MaxUnavailable: ptr.To(intstr.FromInt32(1)),
			Selector: &metav1.LabelSelector{
				MatchLabels: map[string]string{constants.LabelComponent: constants.ComponentWorker},
			},
		},
	}))
	pdb := &policyv1.PodDisruptionBudget{}
	require.NoError(t, env.client.Get(env.ctx, client.ObjectKey{Namespace: rcNamespace, Name: "workers"}, pdb))
	// The disruption controller would compute the status.
	pdb.Status = policyv1.PodDisruptionBudgetStatus{
		ObservedGeneration: pdb.Generation, DisruptionsAllowed: 1, CurrentHealthy: 12, DesiredHealthy: 11, ExpectedPods: 12,
	}
	require.NoError(t, env.client.Status().Update(env.ctx, pdb))
	time.Sleep(1200 * time.Millisecond) // workers must be older than MaxDuration

	// Before the change this step did the opposite: the reserved node, being
	// the emptiest, was drained into the on-demand node.
	movedToReserved := 0
	for step := 0; step < 2; step++ {
		require.True(t, env.compaction.RunDefragStepForTesting(env.ctx, env.pool), "defrag step %d must evict a worker", step)
		var evicted *v1.Pod
		require.Eventually(t, func() bool {
			for _, pod := range onDemand2Pods {
				if apierrors.IsNotFound(env.client.Get(env.ctx, client.ObjectKeyFromObject(pod), &v1.Pod{})) {
					evicted = pod
					return true
				}
			}
			return false
		}, 20*time.Second, 50*time.Millisecond, "defrag must evict a worker of the on-demand node")
		env.waitPodsGone(evicted)
		for _, pod := range append(append([]*v1.Pod{}, reserved1Pods...), reserved2Pods[0]) {
			require.NoError(t, env.client.Get(env.ctx, client.ObjectKeyFromObject(pod), &v1.Pod{}),
				"defrag must not touch workers on reserved capacity (%s)", pod.Name)
		}
		remaining := onDemand2Pods[:0:0]
		for _, pod := range onDemand2Pods {
			if pod.Name != evicted.Name {
				remaining = append(remaining, pod)
			}
		}
		onDemand2Pods = remaining

		// The workload controller creates the replacement; the scheduler,
		// not defrag, decides where it goes.
		replacement := env.newWorker(evicted.Name + "-r")
		require.Equal(t, reserved2.Name, env.schedule(replacement),
			"the replacement of a worker evicted from on-demand must land on reserved capacity")
		reserved2Pods = append(reserved2Pods, replacement)
		movedToReserved++
		pdb := &policyv1.PodDisruptionBudget{}
		require.NoError(t, env.client.Get(env.ctx, client.ObjectKey{Namespace: rcNamespace, Name: "workers"}, pdb))
		pdb.Status.DisruptionsAllowed = 1
		require.NoError(t, env.client.Status().Update(env.ctx, pdb))
		time.Sleep(1200 * time.Millisecond)
	}
	require.Equal(t, 2, movedToReserved)
	require.Empty(t, env.allocator.GetNodeWorkerStoreSnapshot()[onDemand2.Name], "the on-demand node must be empty now")

	// Nothing is left to move: reserved workers stay where they are, and the
	// full on-demand node is above the utilization threshold.
	require.False(t, env.compaction.RunDefragStepForTesting(env.ctx, env.pool),
		"defrag must not move workers off reserved capacity")

	// --- Compaction: the on-demand node is given up, the reserved one kept -
	//
	// Scale-in empties the second reserved node as well. The pool keeps one
	// node's worth of GPUs warm, so only one of the two empty nodes can go.
	env.deletePods(reserved2Pods[1:]...)
	env.deletePods(reserved2Pods[0])
	require.Empty(t, env.allocator.GetNodeWorkerStoreSnapshot()[reserved2.Name])
	env.pool.Spec.CapacityConfig.WarmResources = &tfv1.GPUOrCPUResourceUnit{
		TFlops: resource.MustParse(fmt.Sprint(100 * rcGPUsOnNode)),
		VRAM:   resource.MustParse(fmt.Sprintf("%dGi", 24*rcGPUsOnNode)),
	}
	controller.SetTestModeCompactionPeriod()
	time.Sleep(1200 * time.Millisecond) // past the new node protection
	require.NoError(t, env.compaction.RunNodeCompactionForTesting(env.ctx, env.pool))

	marked := func(nodeName string) bool {
		node := &v1.Node{}
		require.NoError(t, env.client.Get(env.ctx, client.ObjectKey{Name: nodeName}, node))
		return node.Labels[constants.NodeDeletionMark] == constants.TrueStringValue
	}
	require.True(t, marked(onDemand2.Name), "the empty on-demand node must be reclaimed")
	require.False(t, marked(reserved2.Name), "the empty reserved node must be kept as the warm capacity")
	require.False(t, marked(onDemand1.Name), "a node with workers is never reclaimed")
	require.False(t, marked(reserved1.Name), "a node with workers is never reclaimed")

	// Across the whole run Karpenter was asked for exactly four nodes, and
	// every NodeClaim became a node.
	require.Len(t, karp.launched, 4)
	for _, record := range karp.launched {
		require.NotEmpty(t, record.node, "NodeClaim %s failed to launch", record.claim)
	}
}

// The control experiment for the first scenario: with preferReservedCapacity
// off the scheduler behaves as before the change and fills the busier
// on-demand node, which is what left reserved capacity idle.
func TestReservedCapacityPreferenceOff(t *testing.T) {
	env := newReservedCapacityEnv(t, false,
		[]string{karpv1.CapacityTypeOnDemand, karpv1.CapacityTypeReserved}, map[string]int{})
	karp := env.karpenter

	onDemand := karp.provision("claim-od-1")
	for i := 0; i < 3; i++ {
		require.Equal(t, onDemand.Name, env.schedule(env.newWorker(fmt.Sprintf("a-%d", i))))
	}
	karp.reservations = map[string]int{"cr-a": 1}
	reserved := karp.provision("claim-res-1")
	require.Equal(t, karpv1.CapacityTypeReserved, env.capacityTypeOf(reserved.Name))

	require.Equal(t, onDemand.Name, env.schedule(env.newWorker("b-0")),
		"with the preference off, compact placement fills the on-demand node")
}

// A NodePool that only allows reserved capacity, next to one that only allows
// on-demand. When the reservation is full the reserved NodePool cannot launch;
// the expansion must move on to the on-demand NodePool instead of asking the
// reserved one again and again, and it must not leave nodes behind.
func TestReservedOnlyNodePoolFallsBackToOnDemandNodePool(t *testing.T) {
	env := newReservedCapacityEnv(t, true, []string{karpv1.CapacityTypeReserved}, map[string]int{"cr-a": 1})
	karp := env.karpenter
	ctx := env.ctx

	// A second NodePool for on-demand capacity, with one node.
	const onDemandNodePool = "gpu-on-demand"
	require.NoError(t, env.client.Create(ctx, &karpv1.NodePool{
		ObjectMeta: metav1.ObjectMeta{Name: onDemandNodePool},
		Spec: karpv1.NodePoolSpec{Template: karpv1.NodeClaimTemplate{Spec: karpv1.NodeClaimTemplateSpec{
			Requirements: []karpv1.NodeSelectorRequirementWithMinValues{
				karpRequirement(karpv1.CapacityTypeLabelKey, karpv1.CapacityTypeOnDemand),
			},
			NodeClassRef: &karpv1.NodeClassReference{Group: "karpenter.k8s.aws", Kind: "EC2NodeClass", Name: "default"},
		}}},
	}))
	onDemandPool := &karpv1.NodePool{}
	require.NoError(t, env.client.Get(ctx, client.ObjectKey{Name: onDemandNodePool}, onDemandPool))
	onDemandClaim := &karpv1.NodeClaim{
		ObjectMeta: metav1.ObjectMeta{
			Name:   "claim-od-1",
			Labels: map[string]string{karpv1.NodePoolLabelKey: onDemandNodePool},
			OwnerReferences: []metav1.OwnerReference{{
				APIVersion: "karpenter.sh/v1", Kind: "NodePool", Name: onDemandNodePool, UID: onDemandPool.UID,
				BlockOwnerDeletion: ptr.To(true),
			}},
		},
		Spec: karpv1.NodeClaimSpec{
			Requirements: []karpv1.NodeSelectorRequirementWithMinValues{
				karpRequirement(karpv1.CapacityTypeLabelKey, karpv1.CapacityTypeOnDemand),
				karpRequirement(v1.LabelInstanceTypeStable, "g5.12xlarge"),
			},
			NodeClassRef: onDemandPool.Spec.Template.Spec.NodeClassRef,
		},
	}
	require.NoError(t, env.client.Create(ctx, onDemandClaim))
	onDemand := karp.launch(onDemandClaim.Name)
	require.NotNil(t, onDemand)
	reserved := karp.provision("claim-res-1") // takes the only instance of cr-a
	require.Equal(t, karpv1.CapacityTypeReserved, env.capacityTypeOf(reserved.Name))

	// Fill both nodes.
	for i := 0; i < 2*rcGPUsOnNode; i++ {
		require.NotEmpty(t, env.schedule(env.newWorker(fmt.Sprintf("fill-%d", i))))
	}

	pending := env.newWorker("pending")
	require.Empty(t, env.schedule(pending))

	// First attempt: the reserved NodePool is preferred. Its NodeClaim may
	// only be reserved (the expander never widens what a NodePool declares),
	// the reservation is full, Karpenter fails the launch.
	claim := env.expand(pending)
	require.NotNil(t, claim)
	require.Equal(t, rcNodePool, claim.Labels[karpv1.NodePoolLabelKey], "reserved capacity is asked first")
	capacityTypes, _ := requirementValues(claim, karpv1.CapacityTypeLabelKey)
	require.Equal(t, []string{karpv1.CapacityTypeReserved}, capacityTypes,
		"a NodeClaim must not ask for a capacity type its NodePool does not allow")
	require.Nil(t, karp.launch(claim.Name), "the reservation is full, the launch must fail")
	// The expander's periodic check sees the NodeClaim gone.
	env.expander.CheckInFlightNodeClaimsForTesting()

	// Second attempt: the NodePool that just failed is set back, the
	// on-demand NodePool gets the Pod its node.
	require.Empty(t, env.reschedule(pending))
	claim = env.expand(pending)
	require.NotNil(t, claim, "the expansion must not be stuck on the NodePool that cannot launch")
	require.Equal(t, onDemandNodePool, claim.Labels[karpv1.NodePoolLabelKey])
	newNode := karp.launch(claim.Name)
	require.NotNil(t, newNode)
	require.Equal(t, karpv1.CapacityTypeOnDemand, env.capacityTypeOf(newNode.Name))
	env.expander.CheckInFlightNodeClaimsForTesting()
	require.Equal(t, newNode.Name, env.reschedule(pending))

	// One node was added for one pending worker; the failed attempt left
	// neither a NodeClaim nor a node behind.
	require.Len(t, env.nodeClaims(), 3)
	nodes := &v1.NodeList{}
	require.NoError(t, env.client.List(ctx, nodes))
	require.Len(t, nodes.Items, 3)
}
