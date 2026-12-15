package gpuresources

import (
	"context"
	"encoding/json"
	"slices"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/samber/lo"
	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/informers"
	clientsetfake "k8s.io/client-go/kubernetes/fake"
	"k8s.io/client-go/kubernetes/scheme"
	"k8s.io/client-go/tools/events"
	"k8s.io/klog/v2"
	fwk "k8s.io/kube-scheduler/framework"
	framework "k8s.io/kubernetes/pkg/scheduler/framework"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/defaultbinder"
	"k8s.io/kubernetes/pkg/scheduler/framework/plugins/queuesort"
	frameworkruntime "k8s.io/kubernetes/pkg/scheduler/framework/runtime"
	"k8s.io/kubernetes/pkg/scheduler/metrics"
	st "k8s.io/kubernetes/pkg/scheduler/testing"
	tf "k8s.io/kubernetes/pkg/scheduler/testing/framework"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/client/interceptor"
	"sigs.k8s.io/controller-runtime/pkg/log"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"

	tfv1 "github.com/NexusGPU/tensor-fusion/api/v1"
	"github.com/NexusGPU/tensor-fusion/internal/gpuallocator"
	"github.com/NexusGPU/tensor-fusion/internal/indexallocator"
	"github.com/NexusGPU/tensor-fusion/internal/provider"
	"github.com/NexusGPU/tensor-fusion/internal/utils"
	"github.com/NexusGPU/tensor-fusion/pkg/constants"
	internalcache "k8s.io/kubernetes/pkg/scheduler/backend/cache"
	internalqueue "k8s.io/kubernetes/pkg/scheduler/backend/queue"
)

// The shared scheme is extended once, before any spec runs. Doing it in every
// BeforeEach writes to it while goroutines that earlier specs left behind (the
// index allocator's retry loop) still read it through their client.
var registerSchemeOnce sync.Once

var _ = Describe("GPUFit Plugin", func() {
	var (
		k8sClient      client.Client
		fwkInstance    framework.Framework
		allocator      *gpuallocator.GpuAllocator
		indexAllocator *indexallocator.IndexAllocator
		plugin         *GPUFit
		ctx            context.Context
		cancel         context.CancelFunc
	)

	providerMgr := provider.NewManager(nil)
	nvidiaProvider := &tfv1.ProviderConfig{
		ObjectMeta: metav1.ObjectMeta{
			Name: "nvidia-provider",
		},
		Spec: tfv1.ProviderConfigSpec{
			Vendor: "NVIDIA",
			Images: tfv1.ProviderImages{
				Middleware: "nvidia-hypervisor:latest",
			},
			InUseResourceNames: []string{"nvidia.com/gpu"},
		},
	}
	providerMgr.UpdateProvider(nvidiaProvider)
	provider.SetGlobalManagerForTesting(providerMgr)

	// Helper functions
	makeNonTensorFusionPod := func(name string, gpuCount int) *v1.Pod {
		log.FromContext(ctx).Info("Making pod", "name", name)
		pod := st.MakePod().
			Namespace("ns1").
			Name(name).
			UID(name).
			ZeroTerminationGracePeriod().Obj()
		pod.Spec.Containers = []v1.Container{
			{
				Name: "container-1",
				Resources: v1.ResourceRequirements{
					Requests: v1.ResourceList{
						v1.ResourceName("nvidia.com/gpu"): *resource.NewQuantity(int64(gpuCount), resource.DecimalSI),
					},
				},
			},
		}
		return pod
	}

	makePod := func(name string, annotations map[string]string) *v1.Pod {
		log.FromContext(ctx).Info("Making pod", "name", name)
		pod := st.MakePod().
			Namespace("ns1").
			Name(name).
			UID(name).
			ZeroTerminationGracePeriod().Obj()
		pod.Labels = map[string]string{
			constants.LabelComponent: constants.ComponentWorker,
			constants.WorkloadKey:    "workload-1",
		}
		pod.Annotations = annotations
		if pod.Annotations == nil {
			pod.Annotations = map[string]string{}
		}
		pod.Annotations[constants.GpuPoolKey] = "pool-a"
		if annotations[constants.TFLOPSLimitAnnotation] == "" {
			pod.Annotations[constants.TFLOPSLimitAnnotation] = pod.Annotations[constants.TFLOPSRequestAnnotation]
		}
		if annotations[constants.VRAMLimitAnnotation] == "" {
			pod.Annotations[constants.VRAMLimitAnnotation] = pod.Annotations[constants.VRAMRequestAnnotation]
		}
		if annotations[constants.GpuCountAnnotation] == "" {
			pod.Annotations[constants.GpuCountAnnotation] = "1"
		}
		indexResourceKey := v1.ResourceName(constants.PodIndexAnnotation + constants.PodIndexDelimiter + "0")
		pod.Spec.Containers = []v1.Container{
			{
				Name:  "worker",
				Image: "test-image",
				Resources: v1.ResourceRequirements{
					Limits: v1.ResourceList{
						indexResourceKey: *resource.NewQuantity(1, resource.DecimalSI),
					},
				},
			},
		}

		existingPod := &v1.Pod{}
		if err := k8sClient.Get(ctx, client.ObjectKey{Name: name, Namespace: "ns1"}, existingPod); err != nil {
			if errors.IsNotFound(err) {
				Expect(k8sClient.Create(ctx, pod)).To(Succeed())
			}
		}
		return pod
	}

	BeforeEach(func() {
		utils.SetProgressiveMigration(true)
		ctx, cancel = context.WithCancel(context.Background())
		log.FromContext(ctx).Info("Setting up test")
		registerSchemeOnce.Do(func() {
			Expect(tfv1.AddToScheme(scheme.Scheme)).To(Succeed())
		})

		pods := []*v1.Pod{
			{
				ObjectMeta: metav1.ObjectMeta{
					Name:      "worker-1",
					Namespace: "ns1",
					Labels: map[string]string{
						constants.LabelComponent: constants.ComponentWorker,
						constants.WorkloadKey:    "workload-1",
					},
					Annotations: map[string]string{
						constants.TFLOPSRequestAnnotation: "100",
						constants.VRAMRequestAnnotation:   "2Gi",
						constants.TFLOPSLimitAnnotation:   "100",
						constants.VRAMLimitAnnotation:     "4Gi",
						constants.GpuCountAnnotation:      "1",
						constants.GPUDeviceIDsAnnotation:  "gpu-1",
					},
				},
				Spec: v1.PodSpec{
					NodeName: "node-a",
				},
			},
		}
		nodes := []*v1.Node{
			{ObjectMeta: metav1.ObjectMeta{Name: "node-a"}},
			{ObjectMeta: metav1.ObjectMeta{Name: "node-b"}},
			{ObjectMeta: metav1.ObjectMeta{Name: "node-c"}},
		}
		gpus := []*tfv1.GPU{
			{
				ObjectMeta: metav1.ObjectMeta{Name: "gpu-1",
					Labels: map[string]string{
						constants.GpuPoolKey:    "pool-a",
						constants.LabelKeyOwner: "node-a",
					},
				},
				Status: tfv1.GPUStatus{
					Phase:        tfv1.TensorFusionGPUPhaseRunning,
					NodeSelector: map[string]string{constants.KubernetesHostNameLabel: "node-a"},
					UsedBy:       tfv1.UsedByTensorFusion,
					Capacity:     &tfv1.Resource{Tflops: resource.MustParse("1000"), Vram: resource.MustParse("20Gi")},
					Available:    &tfv1.Resource{Tflops: resource.MustParse("1000"), Vram: resource.MustParse("20Gi")},
				},
			},
			{
				ObjectMeta: metav1.ObjectMeta{Name: "gpu-2",
					Labels: map[string]string{
						constants.GpuPoolKey:    "pool-a",
						constants.LabelKeyOwner: "node-b",
					},
				},
				Status: tfv1.GPUStatus{
					Phase:        tfv1.TensorFusionGPUPhaseRunning,
					NodeSelector: map[string]string{constants.KubernetesHostNameLabel: "node-b"},
					UsedBy:       tfv1.UsedByTensorFusion,
					Capacity:     &tfv1.Resource{Tflops: resource.MustParse("1000"), Vram: resource.MustParse("20Gi")},
					Available:    &tfv1.Resource{Tflops: resource.MustParse("1000"), Vram: resource.MustParse("20Gi")},
				},
			},
			{
				ObjectMeta: metav1.ObjectMeta{Name: "gpu-3",
					Labels: map[string]string{
						constants.GpuPoolKey:    "pool-a",
						constants.LabelKeyOwner: "node-b",
					},
				},
				Status: tfv1.GPUStatus{
					Phase:        tfv1.TensorFusionGPUPhaseRunning,
					NodeSelector: map[string]string{constants.KubernetesHostNameLabel: "node-b"},
					UsedBy:       tfv1.UsedByTensorFusion,
					Capacity:     &tfv1.Resource{Tflops: resource.MustParse("2000"), Vram: resource.MustParse("40Gi")},
					Available:    &tfv1.Resource{Tflops: resource.MustParse("2000"), Vram: resource.MustParse("40Gi")},
				},
			},
			{
				ObjectMeta: metav1.ObjectMeta{Name: "gpu-4",
					Labels: map[string]string{
						constants.GpuPoolKey:    "pool-a",
						constants.LabelKeyOwner: "node-c",
					},
				},
				Status: tfv1.GPUStatus{
					Phase:        tfv1.TensorFusionGPUPhaseRunning,
					NodeSelector: map[string]string{constants.KubernetesHostNameLabel: "node-c"},
					UsedBy:       "nvidia-device-plugin",
					Capacity:     &tfv1.Resource{Tflops: resource.MustParse("2000"), Vram: resource.MustParse("40Gi")},
					Available:    &tfv1.Resource{Tflops: resource.MustParse("2000"), Vram: resource.MustParse("40Gi")},
				},
			},
		}
		objList := []runtime.Object{
			&tfv1.TensorFusionWorkload{
				ObjectMeta: metav1.ObjectMeta{Name: "workload-1", Namespace: "ns1"},
			},
			&tfv1.GPUResourceQuota{
				ObjectMeta: metav1.ObjectMeta{Name: "quota-ns1", Namespace: "ns1"},
				Spec: tfv1.GPUResourceQuotaSpec{
					Total: tfv1.GPUResourceQuotaTotal{
						Requests: &tfv1.Resource{Tflops: resource.MustParse("50000"), Vram: resource.MustParse("80Gi")},
						Limits:   &tfv1.Resource{Tflops: resource.MustParse("50000"), Vram: resource.MustParse("80Gi")},
					},
				},
			},
		}

		k8sClient = fake.NewClientBuilder().WithScheme(scheme.Scheme).
			WithRuntimeObjects(objList...).
			WithStatusSubresource(&tfv1.GPU{}, &tfv1.GPUNode{}, &tfv1.GPUResourceQuota{}, &tfv1.TensorFusionWorkload{}, &v1.Pod{}, &v1.Node{}).
			Build()

		k8sObjs := make([]runtime.Object, 0, len(pods)+len(nodes))
		for _, pod := range pods {
			Expect(k8sClient.Create(ctx, pod)).To(Succeed())
			k8sObjs = append(k8sObjs, pod)
		}
		for _, gpu := range gpus {
			Expect(k8sClient.Create(ctx, gpu)).To(Succeed())
		}
		for _, node := range nodes {
			Expect(k8sClient.Create(ctx, node)).To(Succeed())
			k8sObjs = append(k8sObjs, node)
		}

		registerPlugins := make([]tf.RegisterPluginFunc, 0, 2)
		registeredPlugins := append(
			registerPlugins,
			tf.RegisterQueueSortPlugin(queuesort.Name, queuesort.New),
			tf.RegisterBindPlugin(defaultbinder.Name, defaultbinder.New),
		)

		fakeClientSet := clientsetfake.NewClientset(k8sObjs...)
		informerFactory := informers.NewSharedInformerFactory(fakeClientSet, 0)
		metrics.Register()
		metricsRecorder := metrics.NewMetricsAsyncRecorder(1000, time.Second, ctx.Done())
		var err error
		fwkInstance, err = tf.NewFramework(
			ctx, registeredPlugins, "",
			frameworkruntime.WithPodNominator(internalqueue.NewSchedulingQueue(nil, informerFactory)),
			frameworkruntime.WithSnapshotSharedLister(internalcache.NewEmptySnapshot()),
			frameworkruntime.WithEventRecorder(&events.FakeRecorder{}),
			frameworkruntime.WithMetricsRecorder(metricsRecorder),
		)
		Expect(err).NotTo(HaveOccurred())

		allocator = gpuallocator.NewGpuAllocator(ctx, nil, k8sClient, time.Second)
		Expect(allocator.InitGPUAndQuotaStore()).To(Succeed())
		allocator.ReconcileAllocationState()
		allocator.SetAllocatorReady()

		indexAllocator, err = indexallocator.NewIndexAllocator(ctx, k8sClient)
		Expect(err).NotTo(HaveOccurred())
		indexAllocator.IsLeader = true
		indexAllocator.SetReady()

		pluginFactory := NewWithDeps(allocator, indexAllocator, nil, k8sClient)
		pluginConfig := &runtime.Unknown{
			Raw: []byte(`{"maxWorkerPerNode": 3, "vramWeight": 0.7, "tflopsWeight": 0.3}`),
		}
		p, err := pluginFactory(ctx, pluginConfig, fwkInstance)
		Expect(err).NotTo(HaveOccurred())
		plugin = p.(*GPUFit)
	})

	AfterEach(func() {
		log.FromContext(ctx).Info("Tearing down test")
		cancel()
	})

	Describe("PreFilter", func() {
		DescribeTable("filters nodes based on GPU requirements",
			func(annotations map[string]string, expectedStatus fwk.Code, expectedNodes string) {
				state := framework.NewCycleState()
				pod := makePod("p-test", annotations)
				res, status := plugin.PreFilter(ctx, state, pod, []fwk.NodeInfo{})
				Expect(status.Code()).To(Equal(expectedStatus), status.Message())
				if expectedStatus == fwk.Success {
					Expect(res).NotTo(BeNil())
					nodes := sort.StringSlice(getPreFilterResult(state))
					nodes.Sort()
					Expect(strings.Join(nodes, " ")).To(Equal(expectedNodes))
				}
			},
			Entry("pod requires 1 GPU, enough capacity", map[string]string{
				constants.GpuCountAnnotation:      "1",
				constants.TFLOPSRequestAnnotation: "100",
				constants.VRAMRequestAnnotation:   "10Gi",
			}, fwk.Success, "node-a node-b"),
			Entry("pod requires 1 GPU, enough tflops", map[string]string{
				constants.GpuCountAnnotation:      "1",
				constants.TFLOPSRequestAnnotation: "2000",
				constants.VRAMRequestAnnotation:   "10Gi",
			}, fwk.Success, "node-b"),
			Entry("pod requires 2 GPUs should be scheduled on node-b", map[string]string{
				constants.GpuCountAnnotation:      "2",
				constants.TFLOPSRequestAnnotation: "100",
				constants.VRAMRequestAnnotation:   "10Gi",
			}, fwk.Success, "node-b"),
			Entry("pod requires 1 GPU, not enough vram", map[string]string{
				constants.GpuCountAnnotation:      "1",
				constants.TFLOPSRequestAnnotation: "2000",
				constants.VRAMRequestAnnotation:   "80Gi",
			}, fwk.Unschedulable, ""),
			Entry("pod requires 3 GPUs, but at most 2 on existing nodes", map[string]string{
				constants.GpuCountAnnotation:      "3",
				constants.TFLOPSRequestAnnotation: "100",
				constants.VRAMRequestAnnotation:   "10Gi",
			}, fwk.Unschedulable, ""),
			// Gang+virtualization regression (no pool-slot pre-rejection) is
			// covered by TestPreFilterDoesNotPoolSlotRejectGangAcrossIsolationModes
			// in prefilter_gang_no_pool_slot_check_test.go, which wires a real
			// gang.Manager + populated podLister so the test actually exercises
			// the post-gang code path. Adding it here is no good because this
			// suite's plugin is built with gangManager=nil.
		)
	})

	Describe("PreFilter for non-TensorFusion pods", func() {
		DescribeTable("filters nodes for non-TF pods",
			func(gpuCount int, expectedStatus fwk.Code, expectedNodes string) {
				state := framework.NewCycleState()
				pod := makeNonTensorFusionPod("p-nontf", gpuCount)
				res, status := plugin.PreFilter(ctx, state, pod, []fwk.NodeInfo{})
				Expect(status.Code()).To(Equal(expectedStatus), status.Message())
				if expectedStatus == fwk.Success {
					Expect(res).NotTo(BeNil())
					nodes := sort.StringSlice(res.NodeNames.UnsortedList())
					nodes.Sort()
					Expect(strings.Join(nodes, " ")).To(Equal(expectedNodes))
				}
			},
			Entry("pod requires 1 GPU", 1, fwk.Success, "node-b node-c"),
			Entry("pod requires 2 GPU", 2, fwk.Success, "node-b node-c"),
		)
	})

	Describe("Filter", func() {
		It("should filter nodes correctly", func() {
			state := framework.NewCycleState()
			pod := makePod("p-filter", map[string]string{
				constants.GpuCountAnnotation:      "1",
				constants.TFLOPSRequestAnnotation: "100",
				constants.VRAMRequestAnnotation:   "10Gi",
				constants.TFLOPSLimitAnnotation:   "100",
				constants.VRAMLimitAnnotation:     "40Gi",
			})
			_, preFilterStatus := plugin.PreFilter(ctx, state, pod, []fwk.NodeInfo{})
			Expect(preFilterStatus.IsSuccess()).To(BeTrue())

			// Node with available GPU
			nodeInfo := &framework.NodeInfo{}
			nodeInfo.SetNode(&v1.Node{ObjectMeta: metav1.ObjectMeta{Name: "node-a"}})
			status := plugin.Filter(ctx, state, pod, nodeInfo)
			Expect(status.Code()).To(Equal(fwk.Success))

			// Node without available GPU
			nodeInfo = &framework.NodeInfo{}
			nodeInfo.SetNode(&v1.Node{ObjectMeta: metav1.ObjectMeta{Name: "node-c"}})
			status = plugin.Filter(ctx, state, pod, nodeInfo)
			Expect(status.Code()).To(Equal(fwk.Unschedulable))
		})
	})

	Describe("Score", func() {
		It("should score nodes correctly", func() {
			state := framework.NewCycleState()
			pod := makePod("p-score", map[string]string{
				constants.GpuCountAnnotation:      "1",
				constants.TFLOPSRequestAnnotation: "100",
				constants.VRAMRequestAnnotation:   "10Gi",
				constants.TFLOPSLimitAnnotation:   "100",
				constants.VRAMLimitAnnotation:     "40Gi",
			})
			_, preFilterStatus := plugin.PreFilter(ctx, state, pod, []fwk.NodeInfo{})
			Expect(preFilterStatus.IsSuccess()).To(BeTrue())

			// node-a has one worker consumed 10% GPU resources, score = 100 - 90 = 10
			nodeInfo := &framework.NodeInfo{}
			nodeInfo.SetNode(&v1.Node{ObjectMeta: metav1.ObjectMeta{Name: "node-a"}})
			score, status := plugin.Score(ctx, state, pod, nodeInfo)
			Expect(status.IsSuccess()).To(BeTrue())
			Expect(score).To(Equal(int64(10)))

			// node-b has no worker, score = 100 - 100 = 0
			nodeInfo = &framework.NodeInfo{}
			nodeInfo.SetNode(&v1.Node{ObjectMeta: metav1.ObjectMeta{Name: "node-b"}})
			score, status = plugin.Score(ctx, state, pod, nodeInfo)
			Expect(status.IsSuccess()).To(BeTrue())
			Expect(score).To(BeZero())
		})
	})

	Describe("Reserve and Unreserve", func() {
		It("should reserve and unreserve correctly", func() {
			state := framework.NewCycleState()
			pod := makePod("p-reserve", map[string]string{
				constants.GpuCountAnnotation:      "1",
				constants.TFLOPSRequestAnnotation: "100",
				constants.VRAMRequestAnnotation:   "10Gi",
				constants.TFLOPSLimitAnnotation:   "100",
				constants.VRAMLimitAnnotation:     "40Gi",
			})
			_, preFilterStatus := plugin.PreFilter(ctx, state, pod, []fwk.NodeInfo{})
			Expect(preFilterStatus.IsSuccess()).To(BeTrue())

			reserveStatus := plugin.Reserve(ctx, state, pod, "node-a")
			Expect(reserveStatus.IsSuccess()).To(BeTrue())

			plugin.allocator.SyncGPUsToK8s()

			gpu := &tfv1.GPU{}
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: "gpu-1"}, gpu)).To(Succeed())
			Expect(gpu.Status.Available.Tflops.String()).To(Equal("900"))
			Expect(gpu.Status.Available.Vram.String()).To(Equal("18Gi"))
			Expect(gpu.Status.RunningApps).To(HaveLen(1))
			Expect(gpu.Status.RunningApps[0].Name).To(Equal("workload-1"))
			Expect(gpu.Status.RunningApps[0].Count).To(Equal(1))

			plugin.Unreserve(ctx, state, pod, "node-a")
			plugin.allocator.SyncGPUsToK8s()

			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: "gpu-1"}, gpu)).To(Succeed())
			Expect(gpu.Status.Available.Tflops.String()).To(Equal("900"))
			Expect(gpu.Status.Available.Vram.String()).To(Equal("18Gi"))
			Expect(gpu.Status.RunningApps).To(HaveLen(1))
		})
	})

	Describe("PreBind", func() {
		DescribeTable("preserves the assumed pod and releases scheduler resources",
			func(bindSucceeds bool) {
				pod := makePod("p-prebind-cache", map[string]string{
					constants.TFLOPSRequestAnnotation: "100",
					constants.VRAMRequestAnnotation:   "1Gi",
				})
				pod.Spec.Containers[0].Resources.Requests = v1.ResourceList{
					v1.ResourceCPU:    resource.MustParse("1"),
					v1.ResourceMemory: resource.MustParse("32Gi"),
				}
				Expect(k8sClient.Update(ctx, pod)).To(Succeed())
				state := framework.NewCycleState()
				_, status := plugin.PreFilter(ctx, state, pod, nil)
				Expect(status.IsSuccess()).To(BeTrue())

				// Like scheduler.assumeAndReserve, cache and PreBind share this
				// object, while the API object stays unbound until Bind succeeds.
				assumedPod := pod.DeepCopy()
				assumedPod.Spec.NodeName = testGangNodeName
				before := assumedPod.DeepCopy()
				schedulerCache := internalcache.New(ctx, nil, false)
				logger := klog.FromContext(ctx)
				schedulerCache.AddNode(logger, &v1.Node{ObjectMeta: metav1.ObjectMeta{Name: testGangNodeName}})
				Expect(schedulerCache.AssumePod(logger, assumedPod)).To(Succeed())
				Expect(plugin.Reserve(ctx, state, assumedPod, testGangNodeName).IsSuccess()).To(BeTrue())
				Expect(plugin.PreBind(ctx, state, assumedPod, testGangNodeName).IsSuccess()).To(BeTrue())

				apiPod := &v1.Pod{}
				Expect(k8sClient.Get(ctx, client.ObjectKeyFromObject(pod), apiPod)).To(Succeed())
				Expect(apiPod.Spec.NodeName).To(BeEmpty())
				Expect(apiPod.Annotations[constants.GPUDeviceIDsAnnotation]).NotTo(BeEmpty())
				if bindSucceeds {
					apiPod.Spec.NodeName = testGangNodeName
					Expect(schedulerCache.AddPod(logger, apiPod)).To(Succeed())
					Expect(schedulerCache.RemovePod(logger, apiPod)).To(Succeed())
				} else {
					plugin.Unreserve(ctx, state, assumedPod, testGangNodeName)
					Expect(schedulerCache.ForgetPod(logger, assumedPod)).To(Succeed())
				}
				nodeInfo := schedulerCache.Dump().Nodes[testGangNodeName]
				Expect(nodeInfo.Requested.Memory).To(BeZero(), "deleted or forgotten pod must release its 32Gi reservation")
				Expect(nodeInfo.Requested.MilliCPU).To(BeZero())
				Expect(nodeInfo.Pods).To(BeEmpty())
				Expect(assumedPod).To(Equal(before), "PreBind must not mutate the scheduler cache's pod")
			},
			Entry("after bind and deletion", true),
			Entry("after a subsequent bind failure", false),
		)

		It("persists shared occupancy atomically and retries a lost patch response", func() {
			const sharedNode = "node-b"
			pod := makePod("shared-legacy", map[string]string{
				constants.IsolationModeAnnotation:  tfv1.IsolationModeShared,
				constants.ComputeRequestAnnotation: "0",
				constants.ComputeLimitAnnotation:   "0",
				constants.VRAMRequestAnnotation:    "0",
				constants.VRAMLimitAnnotation:      "0",
			})
			state := framework.NewCycleState()
			_, status := plugin.PreFilter(ctx, state, pod, nil)
			Expect(status.IsSuccess()).To(BeTrue(), status.Message())
			assumed := pod.DeepCopy()
			assumed.Spec.NodeName = sharedNode
			before := assumed.DeepCopy()
			status = plugin.Reserve(ctx, state, assumed, sharedNode)
			Expect(status.IsSuccess()).To(BeTrue(), status.Message())
			baseClient, ok := k8sClient.(client.WithWatch)
			Expect(ok).To(BeTrue())
			attempts := 0
			plugin.client = interceptor.NewClient(baseClient, interceptor.Funcs{
				Patch: func(ctx context.Context, c client.WithWatch, obj client.Object, patch client.Patch, opts ...client.PatchOption) error {
					if err := c.Patch(ctx, obj, patch, opts...); err != nil {
						return err
					}
					attempts++
					if attempts == 1 {
						return errors.NewServiceUnavailable("response lost after successful patch")
					}
					return nil
				},
			})
			status = plugin.PreBind(ctx, state, assumed, sharedNode)
			Expect(status.IsSuccess()).To(BeTrue(), status.Message())
			Expect(attempts).To(Equal(2))
			Expect(assumed).To(Equal(before))
			persisted := &v1.Pod{}
			Expect(k8sClient.Get(ctx, client.ObjectKeyFromObject(pod), persisted)).To(Succeed())
			gpu := &tfv1.GPU{}
			Expect(k8sClient.Get(ctx, client.ObjectKey{Name: persisted.Annotations[constants.GPUDeviceIDsAnnotation]}, gpu)).To(Succeed())
			Expect(persisted.Annotations[constants.TFLOPSRequestAnnotation]).To(Equal(gpu.Status.Capacity.Tflops.String()))
			Expect(persisted.Annotations[constants.VRAMRequestAnnotation]).To(Equal(gpu.Status.Capacity.Vram.String()))
			Expect(persisted.Annotations).NotTo(HaveKey(constants.ComputeRequestAnnotation))
			Expect(persisted.Annotations).NotTo(HaveKey(constants.ComputeLimitAnnotation))
			request, err := utils.GetGPUResource(persisted, true)
			Expect(err).NotTo(HaveOccurred())
			Expect(request.Tflops.IsZero()).To(BeTrue())
			Expect(request.Vram.IsZero()).To(BeTrue())
			plugin.Unreserve(ctx, state, assumed, sharedNode)
			Expect(plugin.allocator.IsCommitted(string(pod.UID))).To(BeFalse())
			// A failed Bind leaves an unbound Pod. Retrying from the API object
			// must use the original zero request, then reserve the whole GPU again.
			state = framework.NewCycleState()
			_, status = plugin.PreFilter(ctx, state, persisted, nil)
			Expect(status.IsSuccess()).To(BeTrue(), status.Message())
			status = plugin.Reserve(ctx, state, persisted, sharedNode)
			Expect(status.IsSuccess()).To(BeTrue(), status.Message())
			plugin.Unreserve(ctx, state, persisted, sharedNode)
		})

		It("should commit allocation and patch pod annotations", func() {
			state := framework.NewCycleState()
			pod := makePod("p-prebind", map[string]string{
				constants.GpuCountAnnotation:      "1",
				constants.IsolationModeAnnotation: string(tfv1.IsolationModeHard),
				constants.TFLOPSRequestAnnotation: "100",
				constants.VRAMRequestAnnotation:   "10Gi",
				constants.TFLOPSLimitAnnotation:   "100",
				constants.VRAMLimitAnnotation:     "40Gi",
			})
			_, preFilterStatus := plugin.PreFilter(ctx, state, pod, []fwk.NodeInfo{})
			Expect(preFilterStatus.IsSuccess()).To(BeTrue())

			reserveStatus := plugin.Reserve(ctx, state, pod, "node-a")
			Expect(reserveStatus.IsSuccess()).To(BeTrue())

			preBindStatus := plugin.PreBind(ctx, state, pod, "node-a")
			Expect(preBindStatus.IsSuccess()).To(BeTrue())
			plugin.allocator.SyncGPUsToK8s()

			updatedPod := &v1.Pod{}
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: "p-prebind", Namespace: "ns1"}, updatedPod)).To(Succeed())
			Expect(updatedPod.Annotations[constants.GPUDeviceIDsAnnotation]).To(Equal("gpu-1"))
			Expect(updatedPod.Annotations[constants.EffectiveHardSMPercentAnnotation]).To(Equal("10"))

			gpu := &tfv1.GPU{}
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: "gpu-1"}, gpu)).To(Succeed())
			Expect(gpu.Status.Available.Tflops.String()).To(Equal("800"))
			Expect(gpu.Status.Available.Vram.String()).To(Equal("8Gi"))
		})

		// Regression: the patch closure must propagate its error to retry.OnError.
		// If it returns nil, retry.OnError treats the first attempt as success and
		// never retries.
		It("should retry pod annotation patch on transient apiserver error", func() {
			state := framework.NewCycleState()
			pod := makePod("p-prebind-retry", map[string]string{
				constants.GpuCountAnnotation:      "1",
				constants.TFLOPSRequestAnnotation: "100",
				constants.VRAMRequestAnnotation:   "10Gi",
				constants.TFLOPSLimitAnnotation:   "100",
				constants.VRAMLimitAnnotation:     "40Gi",
			})
			_, preFilterStatus := plugin.PreFilter(ctx, state, pod, []fwk.NodeInfo{})
			Expect(preFilterStatus.IsSuccess()).To(BeTrue())
			reserveStatus := plugin.Reserve(ctx, state, pod, "node-a")
			Expect(reserveStatus.IsSuccess()).To(BeTrue())

			var patchAttempts int32
			baseClient, ok := k8sClient.(client.WithWatch)
			Expect(ok).To(BeTrue())
			plugin.client = interceptor.NewClient(baseClient, interceptor.Funcs{
				Patch: func(ctx context.Context, c client.WithWatch, obj client.Object, patch client.Patch, opts ...client.PatchOption) error {
					atomic.AddInt32(&patchAttempts, 1)
					return errors.NewServiceUnavailable("simulated apiserver flake")
				},
			})

			preBindStatus := plugin.PreBind(ctx, state, pod, "node-a")
			// PreBind must surface the patch failure to the framework so Unreserve
			// is called and the pod is requeued.
			Expect(preBindStatus.IsSuccess()).To(BeFalse())

			// retry.OnError is configured with Steps=3.
			Expect(atomic.LoadInt32(&patchAttempts)).To(Equal(int32(3)))

			// After a patch failure PreBind must roll back the committed allocation
			// so the allocator and the (annotation-less) pod stay in sync.
			Expect(plugin.allocator.IsCommitted(string(pod.UID))).To(BeFalse())
		})
	})

	Describe("NewWithDeps", func() {
		It("should create plugin with valid config", func() {
			pluginFactory := NewWithDeps(allocator, indexAllocator, nil, k8sClient)
			Expect(pluginFactory).NotTo(BeNil())

			pluginConfig := &runtime.Unknown{Raw: []byte(`{"maxWorkerPerNode": 10}`)}
			p, err := pluginFactory(ctx, pluginConfig, fwkInstance)
			Expect(err).NotTo(HaveOccurred())
			Expect(p).NotTo(BeNil())
			Expect(p.Name()).To(Equal(Name))
		})

		It("should return error with invalid config", func() {
			pluginFactory := NewWithDeps(allocator, indexAllocator, nil, k8sClient)
			invalidPluginConfig := &runtime.Unknown{Raw: []byte(`{"maxWorkerPerNode": "invalid"}`)}
			_, err := pluginFactory(ctx, invalidPluginConfig, fwkInstance)
			Expect(err).To(HaveOccurred())
		})
	})

	Describe("Plugin extensions", func() {
		It("should normalize scores through ScoreExtensions", func() {
			// NormalizeScore ranks reserved capacity first, see
			// reserved_capacity_score_test.go.
			Expect(plugin.ScoreExtensions()).To(BeIdenticalTo(plugin))
		})

		It("should return non-nil for PreFilterExtensions", func() {
			Expect(plugin.PreFilterExtensions()).NotTo(BeNil())
		})

		It("should return correct name", func() {
			Expect(plugin.Name()).To(Equal(Name))
		})
	})

	Describe("Error handling", func() {
		It("should handle Reserve error when state is empty", func() {
			state := framework.NewCycleState()
			pod := makePod("p-err1", map[string]string{
				constants.GpuCountAnnotation:      "1",
				constants.TFLOPSRequestAnnotation: "100",
				constants.VRAMRequestAnnotation:   "10Gi",
			})

			status := plugin.Reserve(ctx, state, pod, "node-a")
			Expect(status.AsError()).To(HaveOccurred())
			Expect(status.Code()).To(Equal(fwk.Error))
		})

		It("should handle Reserve error for non-existent node", func() {
			state := framework.NewCycleState()
			pod := makePod("p-err2", map[string]string{
				constants.GpuCountAnnotation:      "1",
				constants.TFLOPSRequestAnnotation: "100",
				constants.VRAMRequestAnnotation:   "10Gi",
			})
			_, preFilterStatus := plugin.PreFilter(ctx, state, pod, []fwk.NodeInfo{})
			Expect(preFilterStatus.IsSuccess()).To(BeTrue())

			status := plugin.Reserve(ctx, state, pod, "node-c-non-existent")
			Expect(status.Code()).To(Equal(fwk.Unschedulable))
		})

		It("should not panic on Unreserve with empty state", func() {
			state := framework.NewCycleState()
			pod := makePod("p-err3", map[string]string{
				constants.GpuCountAnnotation:      "1",
				constants.TFLOPSRequestAnnotation: "100",
				constants.VRAMRequestAnnotation:   "10Gi",
			})

			Expect(func() {
				plugin.Unreserve(ctx, state, pod, "node-a")
			}).NotTo(Panic())
		})

		It("should handle Filter error when state is empty", func() {
			state := framework.NewCycleState()
			pod := makePod("p-err4", nil)
			nodeInfo := &framework.NodeInfo{}
			nodeInfo.SetNode(&v1.Node{ObjectMeta: metav1.ObjectMeta{Name: "node-a"}})

			status := plugin.Filter(ctx, state, pod, nodeInfo)
			Expect(status.AsError()).To(HaveOccurred())
			Expect(status.Code()).To(Equal(fwk.Error))
		})

		It("should handle Score error when state is empty", func() {
			state := framework.NewCycleState()
			pod := makePod("p-err5", map[string]string{
				constants.TFLOPSRequestAnnotation: "100",
				constants.VRAMRequestAnnotation:   "10Gi",
			})

			nodeInfo := &framework.NodeInfo{}
			nodeInfo.SetNode(&v1.Node{ObjectMeta: metav1.ObjectMeta{Name: "node-a"}})
			_, status := plugin.Score(ctx, state, pod, nodeInfo)
			Expect(status.AsError()).To(HaveOccurred())
			Expect(status.Code()).To(Equal(fwk.Error))
		})
	})

	Describe("EventsToRegister", func() {
		It("should return correct events", func() {
			events, err := plugin.EventsToRegister(ctx)
			Expect(err).NotTo(HaveOccurred())
			Expect(events).To(HaveLen(3))
			Expect(events[0].Event.Resource).To(Equal(fwk.Pod))
			Expect(events[0].Event.ActionType).To(Equal(fwk.Add))
			Expect(events[0].QueueingHintFn).NotTo(BeNil())
			Expect(events[1].Event.Resource).To(Equal(fwk.EventResource("gpus.v1.tensor-fusion.ai")))
			Expect(events[1].Event.ActionType).To(Equal(fwk.Add | fwk.Update))
			Expect(events[1].QueueingHintFn).NotTo(BeNil())
			Expect(events[2].Event.Resource).To(Equal(fwk.Node))
			Expect(events[2].Event.ActionType).To(Equal(fwk.UpdateNodeAllocatable))
			Expect(events[2].QueueingHintFn).NotTo(BeNil())
		})
	})

	Describe("QueueingHint", func() {
		It("should skip when resources decrease", func() {
			pod := makePod("test-pod-hint", map[string]string{
				constants.TFLOPSRequestAnnotation: "100",
				constants.VRAMRequestAnnotation:   "10Gi",
				constants.GpuCountAnnotation:      "1",
			})

			oldGPU := &tfv1.GPU{
				Status: tfv1.GPUStatus{
					Available: &tfv1.Resource{Tflops: resource.MustParse("500"), Vram: resource.MustParse("10Gi")},
				},
			}
			newGPU := &tfv1.GPU{
				Status: tfv1.GPUStatus{
					Available: &tfv1.Resource{Tflops: resource.MustParse("400"), Vram: resource.MustParse("8Gi")},
				},
			}

			hint, err := plugin.queueingHint(*plugin.logger, pod, oldGPU, newGPU)
			Expect(err).NotTo(HaveOccurred())
			Expect(hint).To(Equal(fwk.QueueSkip))
		})

		It("should queue when resources increase sufficiently", func() {
			pendingPod := makePod("pending-pod-hint", map[string]string{
				constants.TFLOPSRequestAnnotation: "100",
				constants.VRAMRequestAnnotation:   "10Gi",
				constants.GpuCountAnnotation:      "1",
				constants.GpuPoolKey:              "pool-a",
			})
			pendingPod.Spec.NodeName = ""

			oldGPU := &tfv1.GPU{
				Status: tfv1.GPUStatus{
					Available: &tfv1.Resource{Tflops: resource.MustParse("50"), Vram: resource.MustParse("5Gi")},
				},
			}
			newGPU := &tfv1.GPU{
				Status: tfv1.GPUStatus{
					Available: &tfv1.Resource{Tflops: resource.MustParse("150"), Vram: resource.MustParse("15Gi")},
				},
			}

			hint, err := plugin.queueingHint(*plugin.logger, pendingPod, oldGPU, newGPU)
			Expect(err).NotTo(HaveOccurred())
			Expect(hint).To(Equal(fwk.Queue))
		})

		It("should skip for non-TensorFusion pod", func() {
			nonTFPod := &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{Name: "non-tf-pod", Namespace: "default"},
			}

			oldGPU := &tfv1.GPU{
				Status: tfv1.GPUStatus{
					Available: &tfv1.Resource{Tflops: resource.MustParse("50"), Vram: resource.MustParse("5Gi")},
				},
			}
			newGPU := &tfv1.GPU{
				Status: tfv1.GPUStatus{
					Available: &tfv1.Resource{Tflops: resource.MustParse("150"), Vram: resource.MustParse("15Gi")},
				},
			}

			hint, err := plugin.queueingHint(*plugin.logger, nonTFPod, oldGPU, newGPU)
			Expect(err).NotTo(HaveOccurred())
			Expect(hint).To(Equal(fwk.QueueSkip))
		})

		It("should queue on GPU add", func() {
			pendingPod := makePod("pending-pod-add", map[string]string{
				constants.TFLOPSRequestAnnotation: "50",
				constants.VRAMRequestAnnotation:   "5Gi",
				constants.GpuCountAnnotation:      "1",
				constants.GpuPoolKey:              "pool-a",
			})
			pendingPod.Spec.NodeName = ""

			newGPU := &tfv1.GPU{
				Status: tfv1.GPUStatus{
					Available: &tfv1.Resource{Tflops: resource.MustParse("100"), Vram: resource.MustParse("10Gi")},
				},
			}

			hint, err := plugin.queueingHint(*plugin.logger, pendingPod, nil, newGPU)
			Expect(err).NotTo(HaveOccurred())
			Expect(hint).To(Equal(fwk.Queue))
		})

		// A shared pod requests no TFLOPs or VRAM, so the request comparison
		// never fired for it and it waited for the 5-minute unschedulable flush.
		sharedPod := func() *v1.Pod {
			pod := makePod("shared-pod-hint", map[string]string{
				constants.IsolationModeAnnotation: string(tfv1.IsolationModeShared),
				constants.GpuCountAnnotation:      "2",
				constants.GpuPoolKey:              "pool-a",
			})
			pod.Spec.NodeName = ""
			return pod
		}
		gpuWithAvailable := func(tflops, vram string) *tfv1.GPU {
			return &tfv1.GPU{
				ObjectMeta: metav1.ObjectMeta{Name: "gpu-shared"},
				Status: tfv1.GPUStatus{
					Capacity:  &tfv1.Resource{Tflops: resource.MustParse("71"), Vram: resource.MustParse("24Gi")},
					Available: &tfv1.Resource{Tflops: resource.MustParse(tflops), Vram: resource.MustParse(vram)},
				},
			}
		}

		It("should queue a shared pod when a GPU becomes idle", func() {
			hint, err := plugin.queueingHint(*plugin.logger, sharedPod(), gpuWithAvailable("0", "0"), gpuWithAvailable("71", "24Gi"))
			Expect(err).NotTo(HaveOccurred())
			Expect(hint).To(Equal(fwk.Queue))
		})

		It("should skip a shared pod while the GPU is still partly used", func() {
			hint, err := plugin.queueingHint(*plugin.logger, sharedPod(), gpuWithAvailable("0", "0"), gpuWithAvailable("50", "20Gi"))
			Expect(err).NotTo(HaveOccurred())
			Expect(hint).To(Equal(fwk.QueueSkip))
		})

		It("should queue a VRAM-only pod when enough VRAM is freed", func() {
			vramOnly := makePod("vram-only-pod-hint", map[string]string{
				constants.VRAMRequestAnnotation: "8Gi",
				constants.GpuCountAnnotation:    "1",
				constants.GpuPoolKey:            "pool-a",
			})
			vramOnly.Spec.NodeName = ""
			hint, err := plugin.queueingHint(*plugin.logger, vramOnly, gpuWithAvailable("10", "4Gi"), gpuWithAvailable("20", "16Gi"))
			Expect(err).NotTo(HaveOccurred())
			Expect(hint).To(Equal(fwk.Queue))
		})

		It("should skip a compute-percent pod when the GPU capacity is unknown", func() {
			percentPod := makePod("percent-pod-hint", map[string]string{
				constants.ComputeRequestAnnotation: "50",
				constants.VRAMRequestAnnotation:    "1Gi",
				constants.GpuCountAnnotation:       "1",
				constants.GpuPoolKey:               "pool-a",
			})
			percentPod.Spec.NodeName = ""
			oldGPU := &tfv1.GPU{Status: tfv1.GPUStatus{Available: &tfv1.Resource{Tflops: resource.MustParse("10"), Vram: resource.MustParse("1Gi")}}}
			newGPU := &tfv1.GPU{Status: tfv1.GPUStatus{Available: &tfv1.Resource{Tflops: resource.MustParse("60"), Vram: resource.MustParse("10Gi")}}}
			hint, err := plugin.queueingHint(*plugin.logger, percentPod, oldGPU, newGPU)
			Expect(err).NotTo(HaveOccurred())
			Expect(hint).To(Equal(fwk.QueueSkip))
		})
	})

	Describe("ReconcileAllocationState", func() {
		It("should correctly handle compute-percent-request", func() {
			// Create a GPU with capacity 1000 TFLOPs
			gpu := &tfv1.GPU{
				ObjectMeta: metav1.ObjectMeta{
					Name: "gpu-test-percent",
					Labels: map[string]string{
						constants.GpuPoolKey:    "pool-a",
						constants.LabelKeyOwner: "node-a",
					},
				},
				Status: tfv1.GPUStatus{
					Phase:        tfv1.TensorFusionGPUPhaseRunning,
					NodeSelector: map[string]string{constants.KubernetesHostNameLabel: "node-a"},
					UsedBy:       tfv1.UsedByTensorFusion,
					Capacity: &tfv1.Resource{
						Tflops: resource.MustParse("1000"),
						Vram:   resource.MustParse("20Gi"),
					},
					Available: &tfv1.Resource{
						Tflops: resource.MustParse("1000"),
						Vram:   resource.MustParse("20Gi"),
					},
				},
			}
			Expect(k8sClient.Create(ctx, gpu)).To(Succeed())

			// Create a worker pod using compute-percent-request (10% = 100 TFLOPs)
			workerPod := &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					Name:      "worker-percent",
					Namespace: "ns1",
					UID:       "worker-percent-uid",
					Labels: map[string]string{
						constants.LabelComponent: constants.ComponentWorker,
						constants.WorkloadKey:    "workload-percent",
					},
					Annotations: map[string]string{
						constants.ComputeRequestAnnotation: "10", // 10% of 1000 = 100 TFLOPs
						constants.VRAMRequestAnnotation:    "2Gi",
						constants.ComputeLimitAnnotation:   "10",
						constants.VRAMLimitAnnotation:      "4Gi",
						constants.GpuCountAnnotation:       "1",
						constants.GPUDeviceIDsAnnotation:   "gpu-test-percent",
						constants.GpuPoolKey:               "pool-a",
					},
				},
				Spec: v1.PodSpec{
					NodeName: "node-a",
				},
			}
			Expect(k8sClient.Create(ctx, workerPod)).To(Succeed())

			// Manually add GPU to allocator store
			gpuCopy := gpu.DeepCopy()
			if gpuCopy.Status.Available == nil {
				gpuCopy.Status.Available = gpuCopy.Status.Capacity.DeepCopy()
			}
			allocator.UpsertGPUForTesting(ctx, gpuCopy)

			// Reconcile allocation state
			allocator.ReconcileAllocationStateForTesting()
			allocator.SyncGPUsToK8s()

			// Verify GPU available resources are correctly deducted
			updatedGPU := &tfv1.GPU{}
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: "gpu-test-percent"}, updatedGPU)).To(Succeed())

			// Expected: 1000 - 100 (10% of 1000) = 900 TFLOPs
			expectedTflops := resource.MustParse("900")
			Expect(updatedGPU.Status.Available.Tflops.Equal(expectedTflops)).To(BeTrue(),
				"Expected TFLOPs: %s, Got: %s", expectedTflops.String(), updatedGPU.Status.Available.Tflops.String())

			// Expected: 20Gi - 2Gi = 18Gi VRAM
			expectedVram := resource.MustParse("18Gi")
			Expect(updatedGPU.Status.Available.Vram.Equal(expectedVram)).To(BeTrue(),
				"Expected VRAM: %s, Got: %s", expectedVram.String(), updatedGPU.Status.Available.Vram.String())

			// Verify running apps
			Expect(updatedGPU.Status.RunningApps).To(HaveLen(1))
			Expect(updatedGPU.Status.RunningApps[0].Name).To(Equal("workload-percent"))
		})

		It("should correctly handle mixed TFLOPs and compute-percent requests", func() {
			// Create a GPU with capacity 2000 TFLOPs
			gpu := &tfv1.GPU{
				ObjectMeta: metav1.ObjectMeta{
					Name: "gpu-test-mixed",
					Labels: map[string]string{
						constants.GpuPoolKey:    "pool-a",
						constants.LabelKeyOwner: "node-a",
					},
				},
				Status: tfv1.GPUStatus{
					Phase:        tfv1.TensorFusionGPUPhaseRunning,
					NodeSelector: map[string]string{constants.KubernetesHostNameLabel: "node-a"},
					UsedBy:       tfv1.UsedByTensorFusion,
					Capacity: &tfv1.Resource{
						Tflops: resource.MustParse("2000"),
						Vram:   resource.MustParse("40Gi"),
					},
					Available: &tfv1.Resource{
						Tflops: resource.MustParse("2000"),
						Vram:   resource.MustParse("40Gi"),
					},
				},
			}
			Expect(k8sClient.Create(ctx, gpu)).To(Succeed())

			// Create first worker pod using TFLOPs directly (300 TFLOPs)
			workerPod1 := &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					Name:      "worker-tflops",
					Namespace: "ns1",
					UID:       "worker-tflops-uid",
					Labels: map[string]string{
						constants.LabelComponent: constants.ComponentWorker,
						constants.WorkloadKey:    "workload-tflops",
					},
					Annotations: map[string]string{
						constants.TFLOPSRequestAnnotation: "300",
						constants.VRAMRequestAnnotation:   "5Gi",
						constants.TFLOPSLimitAnnotation:   "300",
						constants.VRAMLimitAnnotation:     "10Gi",
						constants.GpuCountAnnotation:      "1",
						constants.GPUDeviceIDsAnnotation:  "gpu-test-mixed",
						constants.GpuPoolKey:              "pool-a",
					},
				},
				Spec: v1.PodSpec{
					NodeName: "node-a",
				},
			}
			Expect(k8sClient.Create(ctx, workerPod1)).To(Succeed())

			// Create second worker pod using compute-percent-request (15% = 300 TFLOPs)
			workerPod2 := &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					Name:      "worker-percent-mixed",
					Namespace: "ns1",
					UID:       "worker-percent-mixed-uid",
					Labels: map[string]string{
						constants.LabelComponent: constants.ComponentWorker,
						constants.WorkloadKey:    "workload-percent-mixed",
					},
					Annotations: map[string]string{
						constants.ComputeRequestAnnotation: "15", // 15% of 2000 = 300 TFLOPs
						constants.VRAMRequestAnnotation:    "3Gi",
						constants.ComputeLimitAnnotation:   "15",
						constants.VRAMLimitAnnotation:      "6Gi",
						constants.GpuCountAnnotation:       "1",
						constants.GPUDeviceIDsAnnotation:   "gpu-test-mixed",
						constants.GpuPoolKey:               "pool-a",
					},
				},
				Spec: v1.PodSpec{
					NodeName: "node-a",
				},
			}
			Expect(k8sClient.Create(ctx, workerPod2)).To(Succeed())

			// Manually add GPU to allocator store
			gpuCopy := gpu.DeepCopy()
			if gpuCopy.Status.Available == nil {
				gpuCopy.Status.Available = gpuCopy.Status.Capacity.DeepCopy()
			}
			allocator.UpsertGPUForTesting(ctx, gpuCopy)

			// Reconcile allocation state
			allocator.ReconcileAllocationStateForTesting()
			allocator.SyncGPUsToK8s()

			// Verify GPU available resources are correctly deducted
			updatedGPU := &tfv1.GPU{}
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: "gpu-test-mixed"}, updatedGPU)).To(Succeed())

			// Expected: 2000 - 300 (direct TFLOPs) - 300 (15% of 2000) = 1400 TFLOPs
			expectedTflops := resource.MustParse("1400")
			Expect(updatedGPU.Status.Available.Tflops.Equal(expectedTflops)).To(BeTrue(),
				"Expected TFLOPs: %s, Got: %s", expectedTflops.String(), updatedGPU.Status.Available.Tflops.String())

			// Expected: 40Gi - 5Gi - 3Gi = 32Gi VRAM
			expectedVram := resource.MustParse("32Gi")
			Expect(updatedGPU.Status.Available.Vram.Equal(expectedVram)).To(BeTrue(),
				"Expected VRAM: %s, Got: %s", expectedVram.String(), updatedGPU.Status.Available.Vram.String())

			// Verify running apps - should have both workloads
			Expect(updatedGPU.Status.RunningApps).To(HaveLen(2))

			// Check both workloads are present
			workloadNames := []string{
				updatedGPU.Status.RunningApps[0].Name,
				updatedGPU.Status.RunningApps[1].Name,
			}
			Expect(workloadNames).To(ContainElement("workload-tflops"))
			Expect(workloadNames).To(ContainElement("workload-percent-mixed"))
		})

		It("should correctly handle multiple GPUs with compute-percent requests", func() {
			// Create two GPUs with different capacities
			gpu1 := &tfv1.GPU{
				ObjectMeta: metav1.ObjectMeta{
					Name: "gpu-mixed-1",
					Labels: map[string]string{
						constants.GpuPoolKey:    "pool-a",
						constants.LabelKeyOwner: "node-a",
					},
				},
				Status: tfv1.GPUStatus{
					Phase:        tfv1.TensorFusionGPUPhaseRunning,
					NodeSelector: map[string]string{constants.KubernetesHostNameLabel: "node-a"},
					UsedBy:       tfv1.UsedByTensorFusion,
					Capacity: &tfv1.Resource{
						Tflops: resource.MustParse("1000"),
						Vram:   resource.MustParse("20Gi"),
					},
					Available: &tfv1.Resource{
						Tflops: resource.MustParse("1000"),
						Vram:   resource.MustParse("20Gi"),
					},
				},
			}
			Expect(k8sClient.Create(ctx, gpu1)).To(Succeed())

			gpu2 := &tfv1.GPU{
				ObjectMeta: metav1.ObjectMeta{
					Name: "gpu-mixed-2",
					Labels: map[string]string{
						constants.GpuPoolKey:    "pool-a",
						constants.LabelKeyOwner: "node-a",
					},
				},
				Status: tfv1.GPUStatus{
					Phase:        tfv1.TensorFusionGPUPhaseRunning,
					NodeSelector: map[string]string{constants.KubernetesHostNameLabel: "node-a"},
					UsedBy:       tfv1.UsedByTensorFusion,
					Capacity: &tfv1.Resource{
						Tflops: resource.MustParse("2000"),
						Vram:   resource.MustParse("40Gi"),
					},
					Available: &tfv1.Resource{
						Tflops: resource.MustParse("2000"),
						Vram:   resource.MustParse("40Gi"),
					},
				},
			}
			Expect(k8sClient.Create(ctx, gpu2)).To(Succeed())

			// Create worker pod 1 using compute-percent on GPU 1 (20% of 1000 = 200 TFLOPs)
			workerPod1 := &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					Name:      "worker-mixed-1",
					Namespace: "ns1",
					UID:       "worker-mixed-1-uid",
					Labels: map[string]string{
						constants.LabelComponent: constants.ComponentWorker,
						constants.WorkloadKey:    "workload-mixed-1",
					},
					Annotations: map[string]string{
						constants.ComputeRequestAnnotation: "20", // 20% of 1000 = 200 TFLOPs
						constants.VRAMRequestAnnotation:    "4Gi",
						constants.ComputeLimitAnnotation:   "20",
						constants.VRAMLimitAnnotation:      "8Gi",
						constants.GpuCountAnnotation:       "1",
						constants.GPUDeviceIDsAnnotation:   "gpu-mixed-1",
						constants.GpuPoolKey:               "pool-a",
					},
				},
				Spec: v1.PodSpec{
					NodeName: "node-a",
				},
			}
			Expect(k8sClient.Create(ctx, workerPod1)).To(Succeed())

			// Create worker pod 2 using compute-percent on GPU 2 (10% of 2000 = 200 TFLOPs)
			workerPod2 := &v1.Pod{
				ObjectMeta: metav1.ObjectMeta{
					Name:      "worker-mixed-2",
					Namespace: "ns1",
					UID:       "worker-mixed-2-uid",
					Labels: map[string]string{
						constants.LabelComponent: constants.ComponentWorker,
						constants.WorkloadKey:    "workload-mixed-2",
					},
					Annotations: map[string]string{
						constants.ComputeRequestAnnotation: "10", // 10% of 2000 = 200 TFLOPs
						constants.VRAMRequestAnnotation:    "6Gi",
						constants.ComputeLimitAnnotation:   "10",
						constants.VRAMLimitAnnotation:      "12Gi",
						constants.GpuCountAnnotation:       "1",
						constants.GPUDeviceIDsAnnotation:   "gpu-mixed-2",
						constants.GpuPoolKey:               "pool-a",
					},
				},
				Spec: v1.PodSpec{
					NodeName: "node-a",
				},
			}
			Expect(k8sClient.Create(ctx, workerPod2)).To(Succeed())

			// Manually add GPUs to allocator store
			gpuCopy1 := gpu1.DeepCopy()
			if gpuCopy1.Status.Available == nil {
				gpuCopy1.Status.Available = gpuCopy1.Status.Capacity.DeepCopy()
			}
			allocator.UpsertGPUForTesting(ctx, gpuCopy1)

			gpuCopy2 := gpu2.DeepCopy()
			if gpuCopy2.Status.Available == nil {
				gpuCopy2.Status.Available = gpuCopy2.Status.Capacity.DeepCopy()
			}
			allocator.UpsertGPUForTesting(ctx, gpuCopy2)

			// Reconcile allocation state
			allocator.ReconcileAllocationStateForTesting()
			allocator.SyncGPUsToK8s()

			// Verify GPU 1 available resources
			updatedGPU1 := &tfv1.GPU{}
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: "gpu-mixed-1"}, updatedGPU1)).To(Succeed())

			// Expected: 1000 - 200 (20% of 1000) = 800 TFLOPs
			expectedTflops1 := resource.MustParse("800")
			Expect(updatedGPU1.Status.Available.Tflops.Equal(expectedTflops1)).To(BeTrue(),
				"GPU1 Expected TFLOPs: %s, Got: %s", expectedTflops1.String(), updatedGPU1.Status.Available.Tflops.String())

			// Expected: 20Gi - 4Gi = 16Gi VRAM
			expectedVram1 := resource.MustParse("16Gi")
			Expect(updatedGPU1.Status.Available.Vram.Equal(expectedVram1)).To(BeTrue(),
				"GPU1 Expected VRAM: %s, Got: %s", expectedVram1.String(), updatedGPU1.Status.Available.Vram.String())

			// Verify GPU 2 available resources
			updatedGPU2 := &tfv1.GPU{}
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: "gpu-mixed-2"}, updatedGPU2)).To(Succeed())

			// Expected: 2000 - 200 (10% of 2000) = 1800 TFLOPs
			expectedTflops2 := resource.MustParse("1800")
			Expect(updatedGPU2.Status.Available.Tflops.Equal(expectedTflops2)).To(BeTrue(),
				"GPU2 Expected TFLOPs: %s, Got: %s", expectedTflops2.String(), updatedGPU2.Status.Available.Tflops.String())

			// Expected: 40Gi - 6Gi = 34Gi VRAM
			expectedVram2 := resource.MustParse("34Gi")
			Expect(updatedGPU2.Status.Available.Vram.Equal(expectedVram2)).To(BeTrue(),
				"GPU2 Expected VRAM: %s, Got: %s", expectedVram2.String(), updatedGPU2.Status.Available.Vram.String())
		})
	})

	Describe("CheckNominatedPodsGPUReservation", func() {
		It("should handle higher priority nominated pod reservation", func() {
			Skip("Skipping: requires real scheduler framework with PodNominator support")
			log.FromContext(ctx).Info("Running TestCheckNominatedPodsGPUReservation")

			const testNodeName = "node-a"

			// Create a higher priority nominated pod
			nominatedPod := makePod("nominated-pod", map[string]string{
				constants.TFLOPSRequestAnnotation: "500",
				constants.VRAMRequestAnnotation:   "10Gi",
				constants.TFLOPSLimitAnnotation:   "500",
				constants.VRAMLimitAnnotation:     "10Gi",
				constants.GpuCountAnnotation:      "1",
			})
			highPriority := int32(100)
			nominatedPod.Spec.Priority = &highPriority
			nominatedPod.Status.NominatedNodeName = testNodeName
			Expect(k8sClient.Update(ctx, nominatedPod)).To(Succeed())

			// Re-get the pod to ensure it has the latest state
			updatedNominatedPod := &v1.Pod{}
			Expect(k8sClient.Get(ctx, client.ObjectKey{Name: "nominated-pod", Namespace: "ns1"}, updatedNominatedPod)).To(Succeed())

			// Add nominated pod to framework's PodNominator
			podInfo, _ := framework.NewPodInfo(updatedNominatedPod)
			logger := klog.FromContext(ctx)
			fwkInstance.AddNominatedPod(logger, podInfo, &fwk.NominatingInfo{NominatedNodeName: testNodeName})

			// Create a lower priority pod trying to schedule on the same node
			lowerPriorityPod := makePod("lower-priority-pod", map[string]string{
				constants.TFLOPSRequestAnnotation: "600",
				constants.VRAMRequestAnnotation:   "12Gi",
				constants.TFLOPSLimitAnnotation:   "600",
				constants.VRAMLimitAnnotation:     "12Gi",
				constants.GpuCountAnnotation:      "1",
			})
			lowPriority := int32(50)
			lowerPriorityPod.Spec.Priority = &lowPriority
			Expect(k8sClient.Update(ctx, lowerPriorityPod)).To(Succeed())

			// Run PreFilter for both pods
			state := framework.NewCycleState()
			_, preFilterStatus := plugin.PreFilter(ctx, state, lowerPriorityPod, []fwk.NodeInfo{})
			Expect(preFilterStatus.IsSuccess()).To(BeTrue())

			// Get scheduling data
			data, err := state.Read(CycleStateGPUSchedulingResult)
			Expect(err).NotTo(HaveOccurred())
			schedulingData := data.(*GPUSchedulingStateData)

			// Verify nominated pod is added to framework
			nominatedPodInfos := fwkInstance.NominatedPodsForNode(testNodeName)
			Expect(nominatedPodInfos).NotTo(BeEmpty(), "nominated pod should be added to framework")

			// Verify nominated pod is a TensorFusion worker
			found := false
			for _, podInfo := range nominatedPodInfos {
				if podInfo.GetPod().Name == "nominated-pod" {
					Expect(utils.IsTensorFusionWorker(podInfo.GetPod())).To(BeTrue(), "nominated pod should be a TensorFusion worker")
					found = true
					break
				}
			}
			Expect(found).To(BeTrue(), "nominated pod should be found in NominatedPodsForNode")

			// Test checkNominatedPodsGPUReservation
			status := plugin.checkNominatedPodsGPUReservation(lowerPriorityPod, testNodeName, schedulingData)

			// Should be unschedulable because resources are reserved for higher priority nominated pod
			Expect(status.Code()).To(Equal(fwk.Unschedulable))
			Expect(status.Message()).To(ContainSubstring("reserved for higher priority nominated pods"))
		})

		It("should handle same priority nominated pod reservation", func() {
			Skip("Skipping: requires real scheduler framework with PodNominator support")
			const nominatedNode = "node-b"
			log.FromContext(ctx).Info("Running TestCheckNominatedPodsGPUReservation_SamePriority")

			// Create a nominated pod with priority 50
			nominatedPod := makePod("nominated-pod-same-pri", map[string]string{
				constants.TFLOPSRequestAnnotation: "400",
				constants.VRAMRequestAnnotation:   "8Gi",
				constants.TFLOPSLimitAnnotation:   "400",
				constants.VRAMLimitAnnotation:     "8Gi",
				constants.GpuCountAnnotation:      "1",
			})
			priority := int32(50)
			nominatedPod.Spec.Priority = &priority
			nominatedPod.Status.NominatedNodeName = nominatedNode
			Expect(k8sClient.Update(ctx, nominatedPod)).To(Succeed())

			// Re-get the pod to ensure it has the latest state
			updatedNominatedPod := &v1.Pod{}
			Expect(k8sClient.Get(ctx, client.ObjectKey{Name: "nominated-pod-same-pri", Namespace: "ns1"}, updatedNominatedPod)).To(Succeed())

			// Add nominated pod to framework's PodNominator
			podInfo, _ := framework.NewPodInfo(updatedNominatedPod)
			logger := klog.FromContext(ctx)
			fwkInstance.AddNominatedPod(logger, podInfo, &fwk.NominatingInfo{NominatedNodeName: nominatedNode})

			// Create another pod with same priority
			samePriorityPod := makePod("same-priority-pod", map[string]string{
				constants.TFLOPSRequestAnnotation: "500",
				constants.VRAMRequestAnnotation:   "10Gi",
				constants.TFLOPSLimitAnnotation:   "500",
				constants.VRAMLimitAnnotation:     "10Gi",
				constants.GpuCountAnnotation:      "1",
			})
			samePriorityPod.Spec.Priority = &priority
			Expect(k8sClient.Update(ctx, samePriorityPod)).To(Succeed())

			// Run PreFilter
			state := framework.NewCycleState()
			_, preFilterStatus := plugin.PreFilter(ctx, state, samePriorityPod, []fwk.NodeInfo{})
			Expect(preFilterStatus.IsSuccess()).To(BeTrue())

			// Get scheduling data
			data, err := state.Read(CycleStateGPUSchedulingResult)
			Expect(err).NotTo(HaveOccurred())
			schedulingData := data.(*GPUSchedulingStateData)

			// Test checkNominatedPodsGPUReservation
			status := plugin.checkNominatedPodsGPUReservation(samePriorityPod, nominatedNode, schedulingData)

			// Should reserve resources even for same priority pods (nominated pods have precedence)
			Expect(status.Code()).To(Equal(fwk.Unschedulable))
		})

		It("should succeed when there are sufficient resources after reservation", func() {
			log.FromContext(ctx).Info("Running TestCheckNominatedPodsGPUReservation_SufficientResources")

			// Create a nominated pod requesting small resources
			nominatedPod := makePod("nominated-pod-small", map[string]string{
				constants.TFLOPSRequestAnnotation: "100",
				constants.VRAMRequestAnnotation:   "2Gi",
				constants.TFLOPSLimitAnnotation:   "100",
				constants.VRAMLimitAnnotation:     "2Gi",
				constants.GpuCountAnnotation:      "1",
			})
			highPriority := int32(100)
			nominatedPod.Spec.Priority = &highPriority
			nominatedPod.Status.NominatedNodeName = "node-b"
			Expect(k8sClient.Update(ctx, nominatedPod)).To(Succeed())

			// Re-get the pod to ensure it has the latest state
			updatedNominatedPod := &v1.Pod{}
			Expect(k8sClient.Get(ctx, client.ObjectKey{Name: "nominated-pod-small", Namespace: "ns1"}, updatedNominatedPod)).To(Succeed())

			// Add nominated pod to framework's PodNominator
			podInfo, _ := framework.NewPodInfo(updatedNominatedPod)
			logger := klog.FromContext(ctx)
			fwkInstance.AddNominatedPod(logger, podInfo, &fwk.NominatingInfo{NominatedNodeName: "node-b"})

			// Create a lower priority pod requesting resources that fit after reservation
			lowerPriorityPod := makePod("lower-priority-pod-fit", map[string]string{
				constants.TFLOPSRequestAnnotation: "800",
				constants.VRAMRequestAnnotation:   "16Gi",
				constants.TFLOPSLimitAnnotation:   "800",
				constants.VRAMLimitAnnotation:     "16Gi",
				constants.GpuCountAnnotation:      "1",
			})
			lowPriority := int32(50)
			lowerPriorityPod.Spec.Priority = &lowPriority
			Expect(k8sClient.Update(ctx, lowerPriorityPod)).To(Succeed())

			// Run PreFilter
			state := framework.NewCycleState()
			_, preFilterStatus := plugin.PreFilter(ctx, state, lowerPriorityPod, []fwk.NodeInfo{})
			Expect(preFilterStatus.IsSuccess()).To(BeTrue())

			// Get scheduling data
			data, err := state.Read(CycleStateGPUSchedulingResult)
			Expect(err).NotTo(HaveOccurred())
			schedulingData := data.(*GPUSchedulingStateData)

			// Test checkNominatedPodsGPUReservation
			status := plugin.checkNominatedPodsGPUReservation(lowerPriorityPod, "node-b", schedulingData)

			// Should succeed because there are enough resources after reservation
			// node-b has gpu-2 (1000 TFLOPs, 20Gi) + gpu-3 (2000 TFLOPs, 40Gi) = 3000 TFLOPs, 60Gi
			// After reserving 100 TFLOPs, 2Gi for nominated pod, remaining is 2900 TFLOPs, 58Gi
			// Lower priority pod needs 800 TFLOPs, 16Gi, which fits
			Expect(status.Code()).To(Equal(fwk.Success))
		})

		// node-b holds gpu-2 and gpu-3, so one whole-GPU reservation leaves one GPU.
		nominateSharedPodOnNodeB := func(name string) {
			nominatedPod := makePod(name, map[string]string{
				constants.IsolationModeAnnotation: string(tfv1.IsolationModeShared),
				constants.GpuCountAnnotation:      "1",
			})
			highPriority := int32(100)
			nominatedPod.Spec.Priority = &highPriority
			nominatedPod.Status.NominatedNodeName = "node-b"
			Expect(k8sClient.Update(ctx, nominatedPod)).To(Succeed())

			// The test framework's nominator only tracks pods known to a running
			// pod informer, so serve the nominated pod from a handle stub instead.
			podInfo, err := framework.NewPodInfo(nominatedPod)
			Expect(err).NotTo(HaveOccurred())
			plugin.fh = &nominatedPodsHandle{Handle: plugin.fh, nominated: map[string][]fwk.PodInfo{"node-b": {podInfo}}}
		}

		makeLowPriorityPod := func(name string) *v1.Pod {
			pod := makePod(name, map[string]string{
				constants.TFLOPSRequestAnnotation: "100",
				constants.VRAMRequestAnnotation:   "2Gi",
				constants.GpuCountAnnotation:      "1",
			})
			lowPriority := int32(50)
			pod.Spec.Priority = &lowPriority
			Expect(k8sClient.Update(ctx, pod)).To(Succeed())
			return pod
		}

		makeNodeInfo := func(nodeName string) *framework.NodeInfo {
			nodeInfo := &framework.NodeInfo{}
			nodeInfo.SetNode(&v1.Node{ObjectMeta: metav1.ObjectMeta{Name: nodeName}})
			return nodeInfo
		}

		It("should reserve the same whole GPUs on every Filter pass of a node", func() {
			nominateSharedPodOnNodeB("nominated-shared-idempotent")
			pod := makeLowPriorityPod("low-priority-idempotent")

			state := framework.NewCycleState()
			_, preFilterStatus := plugin.PreFilter(ctx, state, pod, []fwk.NodeInfo{})
			Expect(preFilterStatus.IsSuccess()).To(BeTrue())

			// The framework runs Filter twice per node when nominated pods exist,
			// both times against the same plugin state.
			Expect(plugin.Filter(ctx, state, pod, makeNodeInfo("node-b")).Code()).To(Equal(fwk.Success))
			Expect(plugin.Filter(ctx, state, pod, makeNodeInfo("node-b")).Code()).To(Equal(fwk.Success))

			data, err := state.Read(CycleStateGPUSchedulingResult)
			Expect(err).NotTo(HaveOccurred())
			schedulingData := data.(*GPUSchedulingStateData)
			Expect(schedulingData.NodeGPUs["node-b"]).To(HaveLen(2), "PreFilter result must stay untouched")
			candidates, ok := schedulingData.candidateGPUs("node-b")
			Expect(ok).To(BeTrue())
			Expect(candidates).To(HaveLen(1))
		})

		It("should keep the reserved GPU out of Reserve even when the topology plan picked it", func() {
			nominateSharedPodOnNodeB("nominated-shared-topology")
			pod := makeLowPriorityPod("low-priority-topology")

			reserveWithTopologyChoice := func(topologyChoice string) []string {
				state := framework.NewCycleState()
				_, preFilterStatus := plugin.PreFilter(ctx, state, pod, []fwk.NodeInfo{})
				Expect(preFilterStatus.IsSuccess()).To(BeTrue())
				state.Write("gpuTopologyResult", &fakeTopologyState{best: map[string][]string{"node-b": {topologyChoice}}})

				Expect(plugin.Filter(ctx, state, pod, makeNodeInfo("node-b")).Code()).To(Equal(fwk.Success))
				Expect(plugin.Reserve(ctx, state, pod, "node-b").Code()).To(Equal(fwk.Success))
				data, err := state.Read(CycleStateGPUSchedulingResult)
				Expect(err).NotTo(HaveOccurred())
				finalGPUs := slices.Clone(data.(*GPUSchedulingStateData).FinalGPUs)
				plugin.Unreserve(ctx, state, pod, "node-b")
				return finalGPUs
			}

			// One of gpu-2/gpu-3 is reserved for the nominated pod, so the pod must
			// land on the other one whichever GPU the topology plan prefers.
			Expect(reserveWithTopologyChoice("gpu-2")).To(Equal(reserveWithTopologyChoice("gpu-3")))
		})

		It("should allow Filter to run for different nodes in parallel", func() {
			nominateSharedPodOnNodeB("nominated-shared-parallel")
			pod := makeLowPriorityPod("low-priority-parallel")

			state := framework.NewCycleState()
			_, preFilterStatus := plugin.PreFilter(ctx, state, pod, []fwk.NodeInfo{})
			Expect(preFilterStatus.IsSuccess()).To(BeTrue())

			nodeNames := []string{"node-a", "node-b"}
			var failures atomic.Int32
			var wg sync.WaitGroup
			for worker := range 8 {
				wg.Add(1)
				go func() {
					defer wg.Done()
					nodeInfo := makeNodeInfo(nodeNames[worker%len(nodeNames)])
					for range 200 {
						if !plugin.Filter(ctx, state, pod, nodeInfo).IsSuccess() {
							failures.Add(1)
						}
					}
				}()
			}
			wg.Wait()
			Expect(failures.Load()).To(BeZero())
		})
	})

	Describe("QueueingHint with nominated pods", func() {
		It("should immediately queue nominated pod when GPU resources are released on its nominated node", func() {
			log.FromContext(ctx).Info("Running TestQueueingHint_NominatedPodOptimization")

			// Create a nominated pod (pod that won preemption)
			nominatedPod := makePod("nominated-pod-queue", map[string]string{
				constants.TFLOPSRequestAnnotation: "100",
				constants.VRAMRequestAnnotation:   "10Gi",
				constants.GpuCountAnnotation:      "1",
				constants.GpuPoolKey:              "pool-a",
			})
			nominatedPod.Status.NominatedNodeName = "node-a"
			nominatedPod.Spec.NodeName = "" // Still pending
			Expect(k8sClient.Update(ctx, nominatedPod)).To(Succeed())

			// Simulate GPU resource release on the nominated node
			oldGPU := &tfv1.GPU{
				ObjectMeta: metav1.ObjectMeta{Name: "gpu-1"},
				Status: tfv1.GPUStatus{
					NodeSelector: map[string]string{constants.KubernetesHostNameLabel: "node-a"},
					Available: &tfv1.Resource{
						Tflops: resource.MustParse("50"),
						Vram:   resource.MustParse("5Gi"),
					},
				},
			}
			newGPU := &tfv1.GPU{
				ObjectMeta: metav1.ObjectMeta{Name: "gpu-1"},
				Status: tfv1.GPUStatus{
					NodeSelector: map[string]string{constants.KubernetesHostNameLabel: "node-a"},
					Available: &tfv1.Resource{
						Tflops: resource.MustParse("150"),  // Increase by 100
						Vram:   resource.MustParse("15Gi"), // Increase by 10Gi
					},
				},
			}

			// Test queueingHint - should immediately queue the nominated pod
			hint, err := plugin.queueingHint(*plugin.logger, nominatedPod, oldGPU, newGPU)
			Expect(err).NotTo(HaveOccurred())
			Expect(hint).To(Equal(fwk.Queue), "Nominated pod should be immediately queued when GPU resources are released on its nominated node")
		})

		It("should still queue as normal pod when resource is on different node", func() {
			log.FromContext(ctx).Info("Running TestQueueingHint_NominatedPodDifferentNode")

			// Create a nominated pod for node-a
			nominatedPod := makePod("nominated-pod-diff-node", map[string]string{
				constants.TFLOPSRequestAnnotation: "100",
				constants.VRAMRequestAnnotation:   "10Gi",
				constants.GpuCountAnnotation:      "1",
				constants.GpuPoolKey:              "pool-a",
			})
			nominatedPod.Status.NominatedNodeName = "node-a"
			nominatedPod.Spec.NodeName = ""
			Expect(k8sClient.Update(ctx, nominatedPod)).To(Succeed())

			// Simulate GPU resource release on a different node (node-b)
			oldGPU := &tfv1.GPU{
				ObjectMeta: metav1.ObjectMeta{Name: "gpu-2"},
				Status: tfv1.GPUStatus{
					NodeSelector: map[string]string{constants.KubernetesHostNameLabel: "node-b"},
					Available: &tfv1.Resource{
						Tflops: resource.MustParse("50"),
						Vram:   resource.MustParse("5Gi"),
					},
				},
			}
			newGPU := &tfv1.GPU{
				ObjectMeta: metav1.ObjectMeta{Name: "gpu-2"},
				Status: tfv1.GPUStatus{
					NodeSelector: map[string]string{constants.KubernetesHostNameLabel: "node-b"},
					Available: &tfv1.Resource{
						Tflops: resource.MustParse("150"),
						Vram:   resource.MustParse("15Gi"),
					},
				},
			}

			// Test queueingHint - should not queue because resource is on different node
			hint, err := plugin.queueingHint(*plugin.logger, nominatedPod, oldGPU, newGPU)
			Expect(err).NotTo(HaveOccurred())
			Expect(hint).To(Equal(fwk.Queue), "Should still queue as normal pod benefit from resource increase")
		})
	})
})

// nominatedPodsHandle overrides the nominated pods reported by the framework handle.
type nominatedPodsHandle struct {
	fwk.Handle
	nominated map[string][]fwk.PodInfo
}

func (h *nominatedPodsHandle) NominatedPodsForNode(nodeName string) []fwk.PodInfo {
	return h.nominated[nodeName]
}

// fakeTopologyState stands in for gputopo.GPUTopologyStateData in CycleState.
type fakeTopologyState struct {
	best map[string][]string
}

func (f *fakeTopologyState) Clone() fwk.StateData { return f }

func (f *fakeTopologyState) GetBestGPUIds(nodeName string) []string { return f.best[nodeName] }

func getPreFilterResult(state *framework.CycleState) []string {
	data, err := state.Read(CycleStateGPUSchedulingResult)
	if err != nil {
		return nil
	}
	return lo.Keys(data.(*GPUSchedulingStateData).NodeGPUs)
}

var _ = Describe("allocateGPUsToContainers", func() {
	var plugin *GPUFit
	var ctx context.Context

	BeforeEach(func() {
		ctx = context.Background()
		plugin = &GPUFit{
			logger: lo.ToPtr(klog.FromContext(ctx)),
		}
	})

	Context("when allocating GPUs to containers", func() {
		It("should allocate GPUs correctly for multiple containers", func() {
			containerGPUCountJSON := `{"container1": 2, "container2": 1}`
			finalGPUs := []string{"gpu-1", "gpu-2", "gpu-3"}

			result, err := plugin.allocateGPUsToContainers(containerGPUCountJSON, finalGPUs)
			Expect(err).ToNot(HaveOccurred())

			var containerGPUs map[string][]string
			err = json.Unmarshal([]byte(result), &containerGPUs)
			Expect(err).ToNot(HaveOccurred())

			Expect(containerGPUs["container1"]).To(HaveLen(2))
			Expect(containerGPUs["container2"]).To(HaveLen(1))
			Expect(containerGPUs["container1"]).To(Equal([]string{"gpu-1", "gpu-2"}))
			Expect(containerGPUs["container2"]).To(Equal([]string{"gpu-3"}))
		})

		It("should handle single container", func() {
			containerGPUCountJSON := `{"container1": 1}`
			finalGPUs := []string{"gpu-1"}

			result, err := plugin.allocateGPUsToContainers(containerGPUCountJSON, finalGPUs)
			Expect(err).ToNot(HaveOccurred())

			var containerGPUs map[string][]string
			err = json.Unmarshal([]byte(result), &containerGPUs)
			Expect(err).ToNot(HaveOccurred())

			Expect(containerGPUs["container1"]).To(Equal([]string{"gpu-1"}))
		})

		It("should handle container with zero GPU count", func() {
			containerGPUCountJSON := `{"container1": 2, "container2": 0}`
			finalGPUs := []string{"gpu-1", "gpu-2"}

			result, err := plugin.allocateGPUsToContainers(containerGPUCountJSON, finalGPUs)
			Expect(err).ToNot(HaveOccurred())

			var containerGPUs map[string][]string
			err = json.Unmarshal([]byte(result), &containerGPUs)
			Expect(err).ToNot(HaveOccurred())

			Expect(containerGPUs["container1"]).To(Equal([]string{"gpu-1", "gpu-2"}))
			Expect(containerGPUs["container2"]).To(BeEmpty())
		})

		It("should fail when requested GPU count exceeds available", func() {
			containerGPUCountJSON := `{"container1": 2, "container2": 2}`
			finalGPUs := []string{"gpu-1", "gpu-2"}

			_, err := plugin.allocateGPUsToContainers(containerGPUCountJSON, finalGPUs)
			Expect(err).To(HaveOccurred())
			Expect(err.Error()).To(ContainSubstring("not enough GPUs"))
		})

		It("should fail with invalid JSON", func() {
			containerGPUCountJSON := `invalid json`
			finalGPUs := []string{"gpu-1"}

			_, err := plugin.allocateGPUsToContainers(containerGPUCountJSON, finalGPUs)
			Expect(err).To(HaveOccurred())
			Expect(err.Error()).To(ContainSubstring("failed to parse"))
		})

		It("should fail with negative GPU count", func() {
			containerGPUCountJSON := `{"container1": -1}`
			finalGPUs := []string{"gpu-1"}

			_, err := plugin.allocateGPUsToContainers(containerGPUCountJSON, finalGPUs)
			Expect(err).To(HaveOccurred())
			Expect(err.Error()).To(ContainSubstring("invalid GPU count"))
		})

		It("should allocate all GPUs when total matches", func() {
			containerGPUCountJSON := `{"container1": 1, "container2": 1, "container3": 2}`
			finalGPUs := []string{"gpu-1", "gpu-2", "gpu-3", "gpu-4"}

			result, err := plugin.allocateGPUsToContainers(containerGPUCountJSON, finalGPUs)
			Expect(err).ToNot(HaveOccurred())

			var containerGPUs map[string][]string
			err = json.Unmarshal([]byte(result), &containerGPUs)
			Expect(err).ToNot(HaveOccurred())

			Expect(containerGPUs["container1"]).To(HaveLen(1))
			Expect(containerGPUs["container2"]).To(HaveLen(1))
			Expect(containerGPUs["container3"]).To(HaveLen(2))
		})
	})
})
