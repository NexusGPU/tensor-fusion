package gpuresources

import (
	"context"
	"sync"
	"testing"
	"time"

	tfv1 "github.com/NexusGPU/tensor-fusion/api/v1"
	"github.com/NexusGPU/tensor-fusion/internal/gpuallocator"
	"github.com/NexusGPU/tensor-fusion/internal/indexallocator"
	"github.com/NexusGPU/tensor-fusion/pkg/constants"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	v1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/tools/events"
	"k8s.io/klog/v2"
	fwk "k8s.io/kube-scheduler/framework"
	schedulerframework "k8s.io/kubernetes/pkg/scheduler/framework"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
)

type fakeWaitingPod struct {
	fwk.WaitingPod
	pod     *v1.Pod
	allowed chan string
}

func (w *fakeWaitingPod) GetPod() *v1.Pod                    { return w.pod }
func (w *fakeWaitingPod) GetPendingPlugins() []string        { return []string{Name} }
func (w *fakeWaitingPod) Allow(pluginName string)            { w.allowed <- pluginName }
func (w *fakeWaitingPod) Reject(pluginName, msg string) bool { return true }

type fakePermitHandle struct {
	fwk.Handle
	recorder events.EventRecorderLogger
	mu       sync.RWMutex
	waiting  map[types.UID]fwk.WaitingPod
}

func (h *fakePermitHandle) EventRecorder() events.EventRecorderLogger { return h.recorder }
func (h *fakePermitHandle) GetWaitingPod(uid types.UID) fwk.WaitingPod {
	h.mu.RLock()
	defer h.mu.RUnlock()
	return h.waiting[uid]
}
func (h *fakePermitHandle) setWaitingPod(uid types.UID, wp fwk.WaitingPod) {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.waiting[uid] = wp
}

func newIndexedWorkerPod(name, uid, nodeName string) *v1.Pod {
	idx0 := v1.ResourceName(constants.PodIndexAnnotation + constants.PodIndexDelimiter + "0")
	return &v1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      name,
			Namespace: "default",
			UID:       types.UID(uid),
			Labels: map[string]string{
				constants.LabelComponent: constants.ComponentWorker,
				constants.WorkloadKey:    name,
			},
			Annotations: map[string]string{
				constants.TFLOPSRequestAnnotation: "100",
				constants.VRAMRequestAnnotation:   "10Gi",
				constants.TFLOPSLimitAnnotation:   "100",
				constants.VRAMLimitAnnotation:     "10Gi",
				constants.IsolationModeAnnotation: string(tfv1.IsolationModeShared),
			},
		},
		Spec: v1.PodSpec{
			NodeName: nodeName,
			Containers: []v1.Container{{
				Name: "worker",
				Resources: v1.ResourceRequirements{
					Limits: v1.ResourceList{
						idx0: resource.MustParse("1"),
					},
				},
			}},
		},
		Status: v1.PodStatus{Phase: v1.PodPending},
	}
}

func TestPermitWaitsOnOccupiedNodeIndexAndWakesOnRelease(t *testing.T) {
	ctx := context.Background()
	scheme := runtime.NewScheme()
	require.NoError(t, v1.AddToScheme(scheme))

	podA := newIndexedWorkerPod("pod-a", "uid-a", "node-1")
	podB := newIndexedWorkerPod("pod-b", "uid-b", "node-1")
	k8sClient := fake.NewClientBuilder().WithScheme(scheme).WithObjects(podA, podB).Build()

	idxAlloc, err := indexallocator.NewIndexAllocator(ctx, k8sClient)
	require.NoError(t, err)
	idxAlloc.IsLeader = true
	idxAlloc.SetReady()
	require.True(t, idxAlloc.TryOccupyNodeIndex(podA, "node-1", 1))

	wpB := &fakeWaitingPod{pod: podB, allowed: make(chan string, 1)}
	fh := &fakePermitHandle{
		recorder: events.NewFakeRecorder(10),
		waiting:  map[types.UID]fwk.WaitingPod{podB.UID: wpB},
	}

	logger := klog.FromContext(ctx)
	plugin := &GPUFit{
		logger:         &logger,
		fh:             fh,
		client:         k8sClient,
		indexAllocator: idxAlloc,
		ctx:            ctx,
		indexWaiters:   make(map[nodeIndexKey][]types.UID),
	}
	idxAlloc.RegisterIndexReleaseCallback(plugin.onNodeIndexReleased)

	state := schedulerframework.NewCycleState()
	state.Write(CycleStateGPUSchedulingResult, &GPUSchedulingStateData{})

	status, waitDur := plugin.Permit(ctx, state, podB, "node-1")
	require.Equal(t, fwk.Wait, status.Code())
	assert.Equal(t, indexPermitWaitTimeout, waitDur)

	// Releasing Pod A's index occupancy must immediately wake Pod B.
	idxAlloc.RemoveNodeIndexQueueForPod(types.NamespacedName{Namespace: podA.Namespace, Name: podA.Name})
	select {
	case allowedBy := <-wpB.allowed:
		assert.Equal(t, Name, allowedBy)
	case <-time.After(time.Second):
		t.Fatal("expected waiting pod B to be allowed when pod A released index 1")
	}
}

func TestScorePenalizesNodeWithOccupiedPodIndex(t *testing.T) {
	ctx := context.Background()
	scheme := runtime.NewScheme()
	require.NoError(t, v1.AddToScheme(scheme))

	podA := newIndexedWorkerPod("pod-a", "uid-a", "node-busy")
	podB := newIndexedWorkerPod("pod-b", "uid-b", "")
	k8sClient := fake.NewClientBuilder().WithScheme(scheme).WithObjects(podA, podB).Build()

	idxAlloc, err := indexallocator.NewIndexAllocator(ctx, k8sClient)
	require.NoError(t, err)
	idxAlloc.SetReady()
	require.True(t, idxAlloc.TryOccupyNodeIndex(podA, "node-busy", 1))

	logger := klog.FromContext(ctx)
	plugin := &GPUFit{
		logger:         &logger,
		indexAllocator: idxAlloc,
		ctx:            ctx,
	}

	state := schedulerframework.NewCycleState()
	state.Write(CycleStateGPUSchedulingResult, &GPUSchedulingStateData{
		ValidNodeGPUScore: map[string]map[string]int{
			"node-busy": {"gpu-0": 80},
			"node-free": {"gpu-1": 80},
		},
	})

	busyNode := schedulerframework.NewNodeInfo()
	busyNode.SetNode(&v1.Node{ObjectMeta: metav1.ObjectMeta{Name: "node-busy"}})
	freeNode := schedulerframework.NewNodeInfo()
	freeNode.SetNode(&v1.Node{ObjectMeta: metav1.ObjectMeta{Name: "node-free"}})

	busyScore, st := plugin.Score(ctx, state, podB, busyNode)
	require.True(t, st.IsSuccess())
	freeScore, st := plugin.Score(ctx, state, podB, freeNode)
	require.True(t, st.IsSuccess())

	assert.Equal(t, int64(0), busyScore)
	assert.Equal(t, int64(80), freeScore)
}

func TestPreBindRejectsAndRollsBackWhenIndexOccupied(t *testing.T) {
	ctx := context.Background()
	scheme := runtime.NewScheme()
	require.NoError(t, v1.AddToScheme(scheme))
	require.NoError(t, tfv1.AddToScheme(scheme))

	podA := newIndexedWorkerPod("pod-a", "uid-a", "node-1")
	podB := newIndexedWorkerPod("pod-b", "uid-b", "node-1")
	k8sClient := fake.NewClientBuilder().WithScheme(scheme).WithObjects(podA, podB).Build()

	idxAlloc, err := indexallocator.NewIndexAllocator(ctx, k8sClient)
	require.NoError(t, err)

	gpuAlloc := gpuallocator.NewGpuAllocator(ctx, idxAlloc, k8sClient, time.Minute)
	gpu := &tfv1.GPU{
		ObjectMeta: metav1.ObjectMeta{
			Name:   "gpu-6",
			Labels: map[string]string{constants.LabelKeyOwner: "node-1", constants.GpuPoolKey: "pool-a"},
		},
		Status: tfv1.GPUStatus{
			Phase:  tfv1.TensorFusionGPUPhaseRunning,
			UsedBy: tfv1.UsedByTensorFusion,
			Capacity: &tfv1.Resource{
				Tflops: resource.MustParse("989"),
				Vram:   resource.MustParse("81559Mi"),
			},
			Available: &tfv1.Resource{
				Tflops: resource.MustParse("989"),
				Vram:   resource.MustParse("81559Mi"),
			},
			NodeSelector: map[string]string{constants.KubernetesHostNameLabel: "node-1"},
		},
	}
	require.NoError(t, k8sClient.Create(ctx, gpu))
	require.NoError(t, gpuAlloc.InitGPUAndQuotaStore())
	gpuAlloc.ReconcileAllocationState()
	gpuAlloc.SetAllocatorReady()
	gpuAlloc.UpsertGPUForTesting(ctx, gpu)
	require.True(t, idxAlloc.TryOccupyNodeIndex(podA, "node-1", 1))

	allocReq := &tfv1.AllocRequest{
		PoolName:              "pool-a",
		PodMeta:               podB.ObjectMeta,
		Count:                 1,
		Isolation:             tfv1.IsolationModeShared,
		Request:               tfv1.Resource{Tflops: resource.MustParse("100"), Vram: resource.MustParse("10Gi")},
		Limit:                 tfv1.Resource{Tflops: resource.MustParse("100"), Vram: resource.MustParse("10Gi")},
		WorkloadNameNamespace: tfv1.NameNamespace{Namespace: podB.Namespace, Name: podB.Name},
	}
	require.NoError(t, gpuAlloc.Assume([]string{"gpu-6"}, allocReq))

	logger := klog.FromContext(ctx)
	plugin := &GPUFit{
		logger:         &logger,
		fh:             &fakePermitHandle{recorder: events.NewFakeRecorder(10)},
		client:         k8sClient,
		allocator:      gpuAlloc,
		indexAllocator: idxAlloc,
		ctx:            ctx,
	}
	state := schedulerframework.NewCycleState()
	state.Write(CycleStateAllocateRequest, allocReq)
	state.Write(CycleStateGPUSchedulingResult, &GPUSchedulingStateData{FinalGPUs: []string{"gpu-6"}})

	status := plugin.PreBind(ctx, state, podB, "node-1")
	require.Equal(t, fwk.Error, status.Code(), "PreBind must refuse to Bind when index is occupied")

	// GPU allocation must have been rolled back and Pod B must not have gpu-ids patched.
	assert.False(t, gpuAlloc.HasAllocation(types.NamespacedName{Namespace: podB.Namespace, Name: podB.Name}))
	updatedB := &v1.Pod{}
	require.NoError(t, k8sClient.Get(ctx, types.NamespacedName{Namespace: podB.Namespace, Name: podB.Name}, updatedB))
	assert.Empty(t, updatedB.Annotations[constants.GPUDeviceIDsAnnotation])
	assert.Empty(t, updatedB.Annotations[constants.PodIndexAnnotation])
}

// Regression test for M1: an occupant that acquired the Permit lock has not yet
// been Bound (Spec.NodeName == "" in API/informer cache). A second Pod entering
// Permit for the same (node, index) must NOT treat the unbound occupant as stale.
func TestPermitDoesNotEvictUnboundOccupantHoldingIndexLock(t *testing.T) {
	ctx := context.Background()
	scheme := runtime.NewScheme()
	require.NoError(t, v1.AddToScheme(scheme))

	// Pod A is still unbound in API server (NodeName == "") while in PreBind/Bind.
	podA := newIndexedWorkerPod("pod-a", "uid-a", "")
	podB := newIndexedWorkerPod("pod-b", "uid-b", "")
	k8sClient := fake.NewClientBuilder().WithScheme(scheme).WithObjects(podA, podB).Build()

	idxAlloc, err := indexallocator.NewIndexAllocator(ctx, k8sClient)
	require.NoError(t, err)
	idxAlloc.IsLeader = true
	idxAlloc.SetReady()

	fh := &fakePermitHandle{
		recorder: events.NewFakeRecorder(10),
		waiting:  map[types.UID]fwk.WaitingPod{},
	}
	logger := klog.FromContext(ctx)
	plugin := &GPUFit{
		logger:         &logger,
		fh:             fh,
		client:         k8sClient,
		indexAllocator: idxAlloc,
		ctx:            ctx,
		indexWaiters:   make(map[nodeIndexKey][]types.UID),
	}

	stateA := schedulerframework.NewCycleState()
	stateA.Write(CycleStateGPUSchedulingResult, &GPUSchedulingStateData{})
	stA, _ := plugin.Permit(ctx, stateA, podA, "node-1")
	require.Equal(t, fwk.Success, stA.Code())

	// Pod B enters Permit for the same (node-1, index 1) while Pod A is still unbound.
	stateB := schedulerframework.NewCycleState()
	stateB.Write(CycleStateGPUSchedulingResult, &GPUSchedulingStateData{})
	stB, _ := plugin.Permit(ctx, stateB, podB, "node-1")
	require.Equal(t, fwk.Wait, stB.Code(), "unbound occupant holding Permit lock must not be treated as stale")
}

// Regression test for lost-wakeup window: index release occurs before the
// framework inserts waitingPod into GetWaitingPod; the bounded retry must still
// wake the waiting Pod once it appears.
func TestPermitWakesWaiterRegisteredAfterReleaseSignal(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	scheme := runtime.NewScheme()
	require.NoError(t, v1.AddToScheme(scheme))

	podA := newIndexedWorkerPod("pod-a", "uid-a", "node-1")
	podB := newIndexedWorkerPod("pod-b", "uid-b", "")
	k8sClient := fake.NewClientBuilder().WithScheme(scheme).WithObjects(podA, podB).Build()

	idxAlloc, err := indexallocator.NewIndexAllocator(ctx, k8sClient)
	require.NoError(t, err)
	idxAlloc.IsLeader = true
	idxAlloc.SetReady()
	require.True(t, idxAlloc.TryOccupyNodeIndex(podA, "node-1", 1))

	wpB := &fakeWaitingPod{pod: podB, allowed: make(chan string, 1)}
	fh := &fakePermitHandle{
		recorder: events.NewFakeRecorder(10),
		waiting:  map[types.UID]fwk.WaitingPod{}, // initially absent!
	}
	logger := klog.FromContext(ctx)
	plugin := &GPUFit{
		logger:         &logger,
		fh:             fh,
		client:         k8sClient,
		indexAllocator: idxAlloc,
		ctx:            ctx,
		indexWaiters:   make(map[nodeIndexKey][]types.UID),
	}
	idxAlloc.RegisterIndexReleaseCallback(plugin.onNodeIndexReleased)

	stateB := schedulerframework.NewCycleState()
	stateB.Write(CycleStateGPUSchedulingResult, &GPUSchedulingStateData{})
	stB, _ := plugin.Permit(ctx, stateB, podB, "node-1")
	require.Equal(t, fwk.Wait, stB.Code())

	// Release fires BEFORE framework registers wpB.
	idxAlloc.RemoveNodeIndexQueueForPod(types.NamespacedName{Namespace: podA.Namespace, Name: podA.Name})
	// Framework inserts wpB slightly later.
	time.Sleep(10 * time.Millisecond)
	fh.setWaitingPod(podB.UID, wpB)

	select {
	case allowedBy := <-wpB.allowed:
		assert.Equal(t, Name, allowedBy)
	case <-time.After(time.Second):
		t.Fatal("expected delayed retry to wake pod B after framework inserted waitingPod")
	}
}
